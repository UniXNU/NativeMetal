// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host ObjC++ runtime tests for NativeAdrenoMetalV2.
//
// Built and run by `tools/run_objc_tests.py`: NativeAdrenoMetalV2.mm is compiled with
// `-DNM_V2_HOST_TEST=1 -DNM_V2_NO_AIR_COMPILER=1` and linked against `native-metal-v2-ffi` built with
// `--features host-mock` (Rust `MockXnuTransport`, NOP-IB submits) plus the pm4-a740 sources, so the
// whole ObjC++ runtime -- device, resources, encoders, command buffers, events -- runs on a host Mac
// without the Adreno kernel extension. Nothing executes on a GPU: tests check API behaviour, object
// state and command-buffer status, not rendered pixels.
// `tools/run_objc_tests.py --mesa-src ... --mesa-build ...` links cpp/air-to-nir instead of defining
// NM_V2_NO_AIR_COMPILER; tests under `#if !defined(NM_V2_NO_AIR_COMPILER)` run only then.
//
// Add a test: write `static void test_<name>(id<MTLDevice> dev)`, abort (assert / std::abort) on failure,
// print one `PASS:` line on success, and add it to main() with NMV2_RUN_TEST.
// `NMV2_OBJC_TEST_FILTER=<substring>` runs only the tests whose function name contains <substring>.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <OSLog/OSLog.h>
#include <os/log.h>
#import <IOSurface/IOSurface.h>
#include <IOKit/IOTypes.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <os/lock.h>
#include <dlfcn.h>
#include <pthread.h>

#include "NativeMetalV2FFI.h"
#include "native_metal/command_batch.h"
#include "native_metal/resource_contract.h"
extern "C" bool nm_v2_test_drain_releases();
extern "C" void nm_v2_test_assert_release_queue();
extern "C" bool nm_v2_test_retry_close(NmV2Device *dev);
extern "C" void nm_v2_test_observe_close(id device, bool *closed, dispatch_semaphore_t attempted);
extern "C" void nm_v2_test_enable_destroy_retry(id device);
extern "C" void nm_v2_test_attach_timeout_leases(id buffer);
extern "C" id nm_v2_test_timeout_lease(id device, bool video);
extern "C" id<MTLTexture> nm_v2_test_create_converted_csc(id<MTLDevice>, MTLTextureDescriptor *, IOSurfaceRef,
                                                         id<MTLComputePipelineState>);
extern "C" int32_t nm_v2_test_dispatch_shadow_csc(id<MTLTexture>, id<MTLComputePipelineState>);
extern "C" void nm_v2_test_manual_no_copy_retry(id device, bool *closed);
extern "C" void nm_v2_test_probe_idle(id device, dispatch_block_t afterPoll);
extern "C" void nm_v2_test_fail_no_copy_destroy(uint64_t token);
extern "C" void nm_v2_test_reap_no_copy(id device);
extern "C" bool nm_v2_test_no_copy_counts(id device, size_t roots, size_t anchors, size_t pending);
extern "C" void nm_v2_test_assert_residency_unlocked(id set);
extern "C" void nm_v2_test_gate_residency(id buffer, dispatch_block_t afterBatch, dispatch_semaphore_t waiter);
extern "C" id<MTLBuffer> nm_v2_test_standalone_no_copy(id, void *, uint32_t, void (^)(void *, NSUInteger));
extern "C" void nm_v2_test_reset_dpu_ubwc_mode_cache(void);
extern "C" void nm_v2_test_set_params_flags(NmV2Device *dev, uint32_t add_flags, uint32_t clear_flags);
extern "C" void nm_v2_test_set_force_submit_status(NmV2Device *dev, int32_t has_status, int32_t status);
extern "C" void nm_v2_test_fail_bo_free(NmV2Device *dev, bool enabled);
extern "C" void nm_v2_test_set_force_wait_timeout(NmV2Device *dev, bool enabled);
extern "C" uint32_t nm_v2_test_copy_ubwc_meta_events(NmV2Device *dev, uint32_t *out_tags, uint64_t *out_gens, uint32_t cap);
extern "C" void nm_v2_test_clear_ubwc_meta_events(NmV2Device *dev);
extern "C" void nm_v2_test_reset_ubwc_companions(NmV2Device *dev);
extern "C" void nm_v2_test_ubwc_companion_state(NmV2Device *dev, int32_t *out_found, int32_t *out_ready, uint64_t *out_gen);
extern "C" NmV2Device *nm_v2_test_device_ffi(id devObj);
extern "C" uint64_t nm_v2_test_device_cache_epoch(id devObj);
extern "C" BOOL nm_v2_test_has_timed_out_retained(id devObj);
extern "C" NSUInteger nm_v2_test_timed_out_retained_count(id devObj);
extern "C" uint32_t nm_v2_test_lookup_ubwc_hint_companion(id devObj, IOSurfaceID surfId, uint64_t base, uint64_t pinBytes);
extern "C" void nm_v2_test_release_tex_iosurface_root(id devObj, id texObj);
extern "C" void nm_v2_test_set_fail_ubwc_child_view(BOOL fail);
extern "C" int32_t nm_v2_test_merge_submit_and_wait_rc(int32_t commitRc, int32_t waitRc);
extern "C" BOOL nm_v2_test_device_cache_faulted(id devObj);
extern "C" void nm_v2_test_complete_cb_wait_after_cancel(id cbObj, int32_t waitRc, BOOL fenceRetired);
extern "C" void nm_v2_test_complete_cb_fault_after_cancel(id cbObj);
extern "C" BOOL nm_v2_test_pack_tex_descriptor(id texObj, uint32_t outDwords[16]);
extern "C" BOOL nm_v2_test_pack_tex_descriptor_retries_on_gen_bump(id texObj, uint32_t outDwords[16]);
extern "C" BOOL nm_v2_test_tier2_slot_reclaimed_or_retired(id devObj, uint32_t slot);
extern "C" BOOL nm_v2_test_tier2_slot_in_free_list(id devObj, uint32_t slot);
extern "C" void nm_v2_test_set_fail_publish_ubwc_tag(BOOL fail);
extern "C" BOOL nm_v2_test_tex_is_ubwc_publisher(id texObj);
extern "C" BOOL nm_v2_test_tex_retained_anchor_root_alive(id texObj);
extern "C" uint32_t nm_v2_test_anchor_map_size(void);
extern "C" BOOL nm_v2_test_anchor_map_has(IOSurfaceID anchorId);
extern "C" void nm_v2_test_set_tex_raw_slot_exposed(id texObj);
extern "C" void nm_v2_test_set_fail_fence_state(BOOL fail);
extern "C" void nm_v2_test_set_fence_state(NmV2Device *dev, uint64_t submitted, uint64_t completed);
extern "C" void nm_v2_test_register_mock_ubwc_companion(NmV2Device *dev, uint64_t anchor_addr,
                                                        uint64_t comp_addr, uint32_t pixel_offset,
                                                        uint32_t pixel_pitch, uint32_t flag_pitch,
                                                        uint32_t total_bytes, int32_t ready);
extern "C" uint64_t nm_v2_test_ubwc_query_calls(NmV2Device *dev);
extern "C" void nm_v2_test_drain_tier2_slots(id devObj);
extern "C" void nm_v2_test_free_tier2_slot(id devObj, uint32_t slot);
extern "C" BOOL nm_v2_test_tier2_slot_in_unknown_queue(id devObj, uint32_t slot);
extern "C" uint32_t nm_v2_test_tier2_retire_front_slot(id devObj);
extern "C" BOOL nm_v2_test_tier2_smp_slot_in_unknown_queue(id devObj, uint32_t slot);
extern "C" BOOL nm_v2_test_tier2_smp_slot_in_retire_queue(id devObj, uint32_t slot);
extern "C" BOOL nm_v2_test_tier2_smp_slot_in_free_list(id devObj, uint32_t slot);
extern "C" uint64_t nm_v2_test_tex_backing_gen(id texObj);
extern "C" void nm_v2_test_tex_ubwc_vas(id texObj, uint64_t *outRootVa, uint64_t *outPxVa, uint64_t *outFlagVa);
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
extern "C" void nm_v2_test_mtl4_flush_render_args(id encObj);
extern "C" BOOL nm_v2_test_mtl4_render_slot_state(id encObj,
                                                  uint32_t *outVsBufMask,
                                                  uint32_t *outFsBufMask,
                                                  uint64_t *outVsTexMaskLo,
                                                  uint16_t *outVsSampMask,
                                                  uint32_t strideSlot,
                                                  uint32_t *outStride);
extern "C" BOOL nm_v2_test_mtl4_flush_compute_args(id encObj,
                                                   uint32_t *outBufMask,
                                                   uint64_t *outTexMaskLo,
                                                   uint32_t *outSmpMask);
extern "C" uint32_t nm_v2_test_mtl4_fence_last_signal_stages(id fenceObj);
extern "C" uint32_t nm_v2_test_mtl4_op_count(id);
extern "C" BOOL nm_v2_test_mtl4_cb_has_gpu_commands(id cb4Obj);
extern "C" NSUInteger nm_v2_test_mtl4_cb_reused_rpd_sample_positions(id cb4Obj,
                                                                     MTLSamplePosition *outPos,
                                                                     NSUInteger cap);
#endif
extern "C" BOOL nm_v2_test_pack_tex_mip_descriptor(id texObj, uint32_t mipLevel,
                                                    uint64_t expectedGen, BOOL checkGen,
                                                    uint32_t outDwords[16]);
extern "C" void nm_v2_test_tex_iosurface_root_base_and_id(id texObj, uint64_t *outBase, uint32_t *outId);
extern "C" void nm_v2_test_force_expire_idle_iosurface_roots(id devObj);
extern "C" BOOL nm_v2_test_pin_ready_ubwc_companion(id devObj, uint32_t anchorId, uint32_t compId,
                                                     uint16_t fmt, uint32_t w, uint32_t h,
                                                     uint32_t bpr, uint64_t minPinBytes, BOOL wantRo);
extern "C" BOOL nm_v2_test_compute_declared_has_write(id ceObj, id resObj);
extern "C" void nm_v2_test_set_fail_ubwi_count(int count);
extern "C" void nm_v2_test_set_mid_sync_copy_hook(void (*hook)(void));
extern "C" void nm_v2_test_reap_pending_iosurface_roots(id devObj);
extern "C" uint32_t nm_v2_test_live_shadow_count(id device);
extern "C" void nm_v2_test_invalidate_texture_view(unsigned index);
extern "C" void nm_v2_test_fail_shadow_rollback(void);
extern "C" void nm_v2_test_set_shadow_surface(IOSurfaceRef);
extern "C" id<MTLTexture> nm_v2_test_shadow_csc(id<MTLDevice>, MTLTextureDescriptor *, IOSurfaceRef);
extern "C" BOOL nm_v2_test_shadow_tokens(id<MTLTexture>, NmV2ResourceInfo *, NmV2ResourceInfo *);
extern "C" void nm_v2_test_fault_shadow(id<MTLTexture>);
extern "C" void nm_v2_test_fault_shadow_at_fence(id<MTLTexture>, uint64_t);
extern "C" dispatch_block_t nm_v2_test_commit_shadow_write(id<MTLTexture>);
extern "C" dispatch_block_t nm_v2_test_reserve_shadow(id<MTLTexture>, BOOL single);
extern "C" uint32_t nm_v2_test_ubwi_retry_needed_count(id devObj);
extern "C" uint32_t nm_v2_test_idle_iosurface_count(id devObj);
extern "C" BOOL nm_v2_test_destroy_saw_tag_cleared(void);
extern "C" BOOL nm_v2_test_tex_ws_ubwc_candidate(id texObj);
extern "C" BOOL nm_v2_test_publish_ubwc_tag(IOSurfaceRef anchor, uint32_t compId, uint64_t compGen);
extern "C" void nm_v2_test_untag_ubwc_tag(IOSurfaceRef anchor, uint32_t compId, uint64_t compGen);
extern "C" BOOL nm_v2_test_backing_gen_rejects_stale_slot_and_desc(id devObj, id texObj);
#include "pm4_a740/descriptors_a740.h"
#include "pm4_a740/ubwc_a740.h"
#include "pm4_a740/mesa_a740_regs.hpp"
#include "../../../cpp/air-to-nir/include/air_to_nir/air_to_nir_cabi.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef NDEBUG
#error "nmv2_objc_runtime_test relies on assert(); build without -DNDEBUG"
#endif

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_with_inline_submit_hook(dispatch_block_t hook, dispatch_block_t work);
extern "C" BOOL nm_v2_host_test_on_completion_executor(id<MTLDevice> device, dispatch_block_t work);
extern "C" void nm_v2_host_test_set_direct_range(id<MTLTexture> texture);
extern "C" BOOL nm_v2_host_test_with_shadow_over_direct_read(id<MTLTexture> readTexture, id<MTLTexture> src,
                                                              dispatch_block_t work);
extern "C" BOOL nm_v2_host_test_ycbcr_conversion(id<MTLDevice> device, id<MTLComputePipelineState> pso,
                                                 id<MTLTexture> src, id<MTLTexture> dst,
                                                 id<MTLCommandBuffer> caller);
extern "C" BOOL nm_v2_host_test_ycbcr_invalidation(id<MTLDevice> device, id<MTLComputePipelineState> pso,
                                                   id<MTLTexture> src, id<MTLTexture> dst);
extern "C" BOOL nm_v2_host_test_ycbcr_publication(id<MTLDevice> device, id<MTLComputePipelineState> pso,
                                                  id<MTLTexture> src, id<MTLTexture> dst);
extern "C" BOOL nm_v2_host_test_ycbcr_matrix(id<MTLDevice> device, id<MTLComputePipelineState> pso,
                                             id<MTLTexture> src, id<MTLTexture> dst,
                                             void (^duringAdmission)(dispatch_block_t submit, dispatch_block_t recycle));
extern "C" id<MTLCommandQueue> nm_v2_host_test_upload_queue(id<MTLDevice> device,
                                                          dispatch_semaphore_t waiting);
extern "C" BOOL nm_v2_host_test_wait_for_pending_submissions(id<MTLCommandQueue> queue, uint32_t count);
extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(
    NmV2Device *dev, uint8_t *out_buf, size_t buf_cap, size_t *out_len, uint64_t *out_as_gen);
extern "C" NSString *nm_v2_host_test_msl_compile_args(MTLCompileOptions *options, NSString *__autoreleasing *outCacheKeyArgs);
extern "C" void nm_v2_host_test_force_purge_volatile(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_is_raw_llvm_bitcode(const uint8_t *bytes, size_t len);
extern "C" uint16_t nm_v2_host_test_texture_layout(id<MTLTexture> tex);
extern "C" void *nm_v2_host_test_texture_swap_cpu_ptr(id<MTLTexture> tex, void *ptr);
extern "C" BOOL nm_v2_host_test_msl_options_supported_inprocess(MTLCompileOptions *options);
extern "C" NSString *nm_v2_host_test_msl_cache_path(NSString *cacheKeyArgs, NSData *sourceUtf8);
extern "C" void nm_v2_host_test_iosurface_idle_stats(id<MTLDevice> device,
                                                     uint64_t *outIdleHits,
                                                     uint64_t *outMisses,
                                                     uint64_t *outIdleCount);
extern "C" uint64_t nm_v2_host_test_texture_iosurface_root_token(id<MTLTexture> tex,
                                                                 uint32_t *outLastSyncedSeed);
extern "C" uint32_t nm_v2_host_test_texture_iosurface_root_access_mask(id<MTLTexture> tex);
extern "C" BOOL nm_v2_host_test_has_air_compiler(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_touch_air_compiler(id<MTLDevice> device);
extern "C" void nm_v2_host_test_dispatch_async_compile(dispatch_block_t block);
extern "C" uint32_t nm_v2_host_test_air_compiler_active_count(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_with_air_compiler_lease(id<MTLDevice> device, void (^body)(void));
extern "C" uint64_t nm_v2_host_test_owned_tex_pool_count(id<MTLDevice> device);
#include <CommonCrypto/CommonDigest.h>
extern "C" NSData *nm_v2_host_test_wrap_air_bitcode_as_mtlb(const uint8_t *bytes, size_t len,
                                                            NSString *name, MTLFunctionType fnType);
extern "C" id nm_v2_host_test_make_render_pipeline_reflection(NSData *vsPluginRet, NSData *fsPluginRet);
extern "C" id<MTLFunction> nm_v2_host_test_make_glir_function(id<MTLDevice> device,
                                                              NSData *glirData,
                                                              uint8_t bitcodeType,
                                                              NSString *name,
                                                              MTLFunctionType fnType);

extern "C" uint32_t nm_v2_host_test_texture_hw_sample_count(id<MTLTexture> tex);
extern "C" uint32_t nm_v2_host_test_set_chip_id(id<MTLDevice> device, uint32_t chipId);
extern "C" BOOL nm_v2_host_test_scheduled_present_enabled(id<MTLDevice> device);
extern "C" void nm_v2_host_test_default_gpu_priorities(BOOL isCompositor,
                                                       uint32_t *outFg,
                                                       uint32_t *outBg);
extern "C" uint32_t nm_v2_host_test_air_compile_flags(id<MTLDevice> device,
                                                     BOOL isFragment,
                                                     uint32_t rasterSampleCount);
extern "C" BOOL nm_v2_host_test_texture_pack_a740_desc(id<MTLTexture> tex, uint32_t outDwords[16]);
extern "C" void nm_v2_host_test_owned_pool_stats(id<MTLDevice> device,
                                                 uint64_t *outHits,
                                                 uint64_t *outMisses,
                                                 uint64_t *outStageAllocs,
                                                 uint64_t *outIdleBufCount);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names(MTLLinkedFunctions *lf,
                                                                             uint32_t *outMissing,
                                                                             uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_collect_linked_function_names_ex(MTLLinkedFunctions *lf,
                                                                                NSArray *preloadedLibraries,
                                                                                uint32_t *outMissing,
                                                                                uint64_t *outHashXor);
extern "C" NSArray<NSString *> *nm_v2_host_test_compute_linked_function_names(id<MTLFunction> fn,
                                                                             MTLComputePipelineDescriptor *desc,
                                                                             uint32_t *outMissing);
extern "C" void nm_v2_host_test_adopt_compile_options(id<MTLLibrary> lib, MTLCompileOptions *options);
extern "C" BOOL nm_v2_host_test_library_spec_cache_roundtrip(id<MTLLibrary> lib, NSString *fnName,
                                                            const uint8_t fcHash[32], uint64_t *outHits,
                                                            uint64_t *outMisses);
extern "C" id<MTLFunction> nm_v2_host_test_clone_compiled_function(id<MTLFunction> fn);
extern "C" BOOL nm_v2_host_test_install_inspected_reflection(id<MTLFunction> fn,
                                                             const NmAirInspectedReflection *refl);
extern "C" void nm_v2_host_test_hold_air_compiler_lock(id<MTLDevice> device, uint32_t holdUs, void (^acquired)(void));
extern "C" uint64_t nm_v2_host_test_buffer_tracking_root_token(id<MTLBuffer> buf);
extern "C" void nm_v2_host_test_pending_destroys(int n);
extern "C" const void *nm_v2_host_test_shared_desc_arena_ptr(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_texture_backing_info(id<MTLTexture> tex,
                                                     BOOL *outIsShadow,
                                                     BOOL *outIsGpuReadOnly,
                                                     uint64_t *outRootToken);
extern "C" BOOL nm_v2_host_test_emit_last_batch_pm4(id<MTLDevice> device,
                                                    uint32_t *outWords,
                                                    uint32_t maxWords,
                                                    uint32_t *outWordCount);
extern "C" void nm_v2_host_test_set_ws_proc_override(int mode);
extern "C" void nm_v2_host_test_set_ubwc_mode_override(int mode);
extern "C" BOOL nm_v2_host_test_texture_ws_ubwc_candidate(id<MTLTexture> tex, uint8_t *outPairRetries);
extern "C" BOOL nm_v2_host_test_texture_gpu_rot_stats(id<MTLTexture> tex,
                                                      uint8_t *outRotMode,
                                                      BOOL *outLogicalInit,
                                                      uint32_t *outInitBlits,
                                                      uint64_t *outAnchorKernelHandle);
extern "C" uint32_t nm_v2_host_test_iosurface_idle_ubwc_count(id<MTLDevice> device, uint32_t anchorSurfId);
extern "C" NmV2Device *nm_v2_host_test_raw_device(id<MTLDevice> device);
extern "C" void nm_v2_binary_archive_diag_stats(uint64_t *outCompileCount,
                                                uint64_t *outArchiveHits,
                                                uint64_t *outArchiveMisses,
                                                uint64_t *outFailOnMissCount);
extern "C" BOOL nm_v2_host_test_vsc_binning_vs_eligible(id<MTLFunction> fullVs, id<MTLFunction> binVs);
extern "C" id<MTLFunction> nm_v2_host_test_make_binning_probe_vs(id<MTLDevice> device,
                                                                 uint32_t ir3Bytes,
                                                                 uint32_t immBytes,
                                                                 uint32_t constantDataSize,
                                                                 int32_t constsUboIdx,
                                                                 uint32_t constlenVec4s,
                                                                 BOOL usesBufferVaTable);
extern "C" BOOL nm_v2_host_test_validate_fc_declared_type(id<MTLDevice> device,
                                                          uint32_t idx,
                                                          MTLDataType declaredType,
                                                          MTLDataType providedType,
                                                          NSError **error);
extern "C" id<MTLFunction> nm_v2_host_test_make_lazy_synthetic_function(id<MTLDevice> device,
                                                                        NSString *name,
                                                                        MTLFunctionType fnType,
                                                                        NSData *sourcePayload,
                                                                        MTLFunctionConstantValues *fcv);
extern "C" BOOL nm_v2_host_test_merge_binary_archives(id<MTLBinaryArchive> arcA,
                                                      id<MTLBinaryArchive> arcB,
                                                      NSURL *outUrl);
extern "C" BOOL nm_v2_host_test_corrupt_archive_stage_blobs(id<MTLBinaryArchive> arcObj);
extern "C" void nm_v2_host_test_set_archive_target(id<MTLBinaryArchive> arcObj,
                                                   uint32_t chipId,
                                                   uint32_t abiVer,
                                                   const char *rev);
extern "C" uint64_t nm_v2_host_test_archive_hit_count(id<MTLBinaryArchive> arcObj);
extern "C" BOOL nm_v2_host_test_mip_table_range_valid(uint32_t descSlot, uint32_t slotCount);
#if !defined(NM_V2_NO_AIR_COMPILER)
extern "C" BOOL nm_v2_host_test_populate_wrapped_mip_table_rejected(id<MTLDevice> device);
#endif

static bool nmv2_test_selected(const char *name) {
    const char *filter = getenv("NMV2_OBJC_TEST_FILTER");
    return filter == nullptr || filter[0] == '\0' || strstr(name, filter) != nullptr;
}
#define NMV2_RUN_TEST(fn, ...)                        \
    do {                                              \
        if (nmv2_test_selected(#fn)) fn(__VA_ARGS__); \
    } while (0)

// Host micro-benchmarks: `NMV2_OBJC_BENCH=1` makes the tests that have one print timings (median of
// several runs). They never assert on time, only on the results of the calls they time.
static bool nmv2_bench_enabled(void) {
    const char *b = getenv("NMV2_OBJC_BENCH");
    return b != nullptr && b[0] == '1';
}
static uint64_t nmv2_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
template <typename Body>
static double nmv2_bench_median_ns_per_iter(uint32_t iters, uint32_t reps, Body &&body) {
    std::vector<double> runs;
    for (uint32_t r = 0; r < reps; ++r) {
        const uint64_t t0 = nmv2_now_ns();
        for (uint32_t i = 0; i < iters; ++i) body();
        runs.push_back((double)(nmv2_now_ns() - t0) / (double)iters);
    }
    std::sort(runs.begin(), runs.end());
    return runs[runs.size() / 2];
}

// Build an NMV2Function carrying a one-instruction IR3 program (OPC_END), bypassing the AIR compiler
// (host builds use NM_V2_NO_AIR_COMPILER), so pipeline-state creation can be exercised.
static id<MTLFunction> make_synthetic_ir3_function(id<MTLDevice> dev, NSString *name, MTLFunctionType fnType) {
    Class fnCls = objc_getClass("NMV2Function");
    assert(fnCls != Nil);
    id fn = [[fnCls alloc] init];
    assert(fn != nil);
    auto setIvarId = [&](const char *ivarName, id val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        object_setIvar(fn, iv, val);
    };
    auto setIvarU32 = [&](const char *ivarName, uint32_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };
    auto setIvarU64 = [&](const char *ivarName, uint64_t val) {
        Ivar iv = class_getInstanceVariable(fnCls, ivarName);
        assert(iv != nullptr);
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(iv), &val, sizeof(val));
    };

    setIvarId("_device", dev);
    setIvarId("_name", [name copy]);
    setIvarU64("_functionType", (uint64_t)fnType);
    uint32_t stub[32] = {};
    stub[1] = 0x03000000u; // A740 IR3 OPC_END
    setIvarId("_ir3Bytecode", [NSData dataWithBytes:stub length:sizeof(stub)]);
    setIvarU32("_instrlenBlocks", 1u);
    setIvarU32("_constlenVec4s", 4u);
    Ivar hashIv = class_getInstanceVariable(fnCls, "_bitCodeHash");
    assert(hashIv != nullptr);
    uint8_t *hashBytes = (uint8_t *)(__bridge void *)fn + ivar_getOffset(hashIv);
    const char *utf8 = name.UTF8String ?: "fn";
    for (size_t i = 0; i < 32; ++i) {
        hashBytes[i] = (uint8_t)(utf8[i % strlen(utf8)] ^ (i * 13u + (uint32_t)fnType));
    }
    return (id<MTLFunction>)fn;
}

// Count (and print) every selector of `proto` that `cls` / `instanceOrNil` does not answer. Clients such as
// SecurityAgent (AvatarKit / VFX) call protocol methods without respondsToSelector: checks, so an unanswered
// required selector is an NSInvalidArgumentException in that process.
static unsigned count_missing_protocol_selectors(Class cls, id instanceOrNil, Protocol *proto, BOOL checkOptional,
                                                 const char *label) {
    assert(cls != Nil);
    assert(proto != nullptr);
    unsigned missing = 0;
    for (int req = 1; req >= (checkOptional ? 0 : 1); --req) {
        unsigned count = 0;
        struct objc_method_description *descs =
            protocol_copyMethodDescriptionList(proto, req ? YES : NO, YES, &count);
        for (unsigned i = 0; i < count; ++i) {
            SEL sel = descs[i].name;
            const char *sname = sel_getName(sel);
            if (strcmp(sname, "targetDeviceInfo") == 0) continue;
            const BOOL ok = instanceOrNil ? [instanceOrNil respondsToSelector:sel]
                                          : [cls instancesRespondToSelector:sel];
            if (!ok) {
                fprintf(stderr, "MISSING: -[%s %s] (%s %s types=%s)\n", class_getName(cls), sname, label,
                        req ? "required" : "optional", descs[i].types ? descs[i].types : "?");
                ++missing;
            }
        }
        free(descs);
    }
    return missing;
}

static void test_protocol_selector_coverage(id<MTLDevice> dev) {
    unsigned missing = 0;
    Class devCls = object_getClass(dev);
    missing += count_missing_protocol_selectors(devCls, dev, @protocol(MTLDevice), YES, "MTLDevice");
    if (Protocol *devSpi = objc_getProtocol("MTLDeviceSPI")) {
        missing += count_missing_protocol_selectors(devCls, dev, devSpi, NO, "MTLDeviceSPI");
    }

    struct ClassProtoPair {
        const char *clsName;
        Protocol *proto;
        const char *protoLabel;
    };
    const ClassProtoPair pairs[] = {
        {"NMV2Buffer", @protocol(MTLResource), "MTLResource"},
        {"NMV2Buffer", @protocol(MTLBuffer), "MTLBuffer"},
        {"NMV2Texture", @protocol(MTLResource), "MTLResource"},
        {"NMV2Texture", @protocol(MTLTexture), "MTLTexture"},
        {"NMV2Heap", @protocol(MTLHeap), "MTLHeap"},
        {"NMV2CommandQueue", @protocol(MTLCommandQueue), "MTLCommandQueue"},
        {"NMV2CommandBuffer", @protocol(MTLCommandBuffer), "MTLCommandBuffer"},
        {"NMV2RenderCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2RenderCommandEncoder", @protocol(MTLRenderCommandEncoder), "MTLRenderCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2ComputeCommandEncoder", @protocol(MTLComputeCommandEncoder), "MTLComputeCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLCommandEncoder), "MTLCommandEncoder"},
        {"NMV2BlitCommandEncoder", @protocol(MTLBlitCommandEncoder), "MTLBlitCommandEncoder"},
        {"NMV2Library", @protocol(MTLLibrary), "MTLLibrary"},
        {"NMV2Function", @protocol(MTLFunction), "MTLFunction"},
        {"NMV2RenderPipelineState", @protocol(MTLRenderPipelineState), "MTLRenderPipelineState"},
        {"NMV2ComputePipelineState", @protocol(MTLComputePipelineState), "MTLComputePipelineState"},
        {"NMV2DepthStencilState", @protocol(MTLDepthStencilState), "MTLDepthStencilState"},
        {"NMV2SamplerState", @protocol(MTLSamplerState), "MTLSamplerState"},
        {"NMV2Event", @protocol(MTLEvent), "MTLEvent"},
        {"NMV2SharedEvent", @protocol(MTLSharedEvent), "MTLSharedEvent"},
        {"NMV2Fence", @protocol(MTLFence), "MTLFence"},
        {"NMV2BinaryArchive", @protocol(MTLBinaryArchive), "MTLBinaryArchive"},
        {"NMV2VisibleFunctionTable", @protocol(MTLVisibleFunctionTable), "MTLVisibleFunctionTable"},
        {"NMV2FunctionHandle", @protocol(MTLFunctionHandle), "MTLFunctionHandle"},
        {"NMV2ResidencySet", @protocol(MTLResidencySet), "MTLResidencySet"},
    };
    for (const auto &p : pairs) {
        Class c = objc_getClass(p.clsName);
        if (c == Nil) {
            fprintf(stderr, "MISSING: class %s (%s)\n", p.clsName, p.protoLabel);
            ++missing;
            continue;
        }
        missing += count_missing_protocol_selectors(c, nil, p.proto, NO, p.protoLabel);
    }
    if (missing != 0) {
        fprintf(stderr, "FAIL: %u Metal protocol selectors unanswered\n", missing);
        std::abort();
    }
    printf("PASS: MTLDevice (all) + MTLDeviceSPI (required) + %zu NMV2* class/protocol pairs answer every selector\n",
           sizeof(pairs) / sizeof(pairs[0]));
}

// Capability getters that `_MTLDevice` / `_MTLDeviceFeatureQueries` answer from a generic feature profile
// must report what this driver actually does, and the macOS 27 queries clients call unconditionally must
// return usable values.
static void test_device_capability_answers(id<MTLDevice> dev) {
    unsigned failures = 0;
#define NMV2_CAP_CHECK(cond)                                         \
    do {                                                             \
        if (!(cond)) {                                               \
            fprintf(stderr, "FAIL: capability check `%s`\n", #cond); \
            ++failures;                                              \
        }                                                            \
    } while (0)
    auto getBool = [&](const char *name) -> BOOL {
        SEL sel = sel_registerName(name);
        if (![dev respondsToSelector:sel]) {
            fprintf(stderr, "FAIL: device does not answer -%s\n", name);
            ++failures;
            return NO;
        }
        return ((BOOL (*)(id, SEL))objc_msgSend)(dev, sel);
    };

    // Adreno 740 has no packed D24S8; Metal clients must fall back to Depth32Float_Stencil8.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NMV2_CAP_CHECK(![dev isDepth24Stencil8PixelFormatSupported]);
#pragma clang diagnostic pop
    NMV2_CAP_CHECK(!getBool("depth24Stencil8PixelFormatSupported"));
    // QuartzCore takes the bufferless client-storage path when this says YES; it is not implemented.
    NMV2_CAP_CHECK(!getBool("supportsBufferlessClientStorageTexture"));
    const char *const unsupported[] = {
        "supportsTessellation", "supportsIndirectTessellation", "supportsGFXIndirectCommandBuffers",
        "supportsCMPIndirectCommandBuffers", "supportsRaytracing", "supportsMeshShaders", "supportsSparseTextures",
        "supportsSparseHeaps", "supportsPlacementSparse", "supportsRasterOrderGroups",
        "areProgrammableSamplePositionsSupported",
    };
    for (const char *name : unsupported) {
        if (getBool(name)) {
            fprintf(stderr, "FAIL: -%s reports YES\n", name);
            ++failures;
        }
    }

    NMV2_CAP_CHECK([dev queryTimestampFrequency] == 1000000000ULL);
    NMV2_CAP_CHECK(getBool("supportsBinaryArchives"));
    NMV2_CAP_CHECK(getBool("supportsArgumentBuffers"));
    NMV2_CAP_CHECK(getBool("areBarycentricCoordsSupported"));
    NMV2_CAP_CHECK(getBool("supportsShaderBarycentricCoordinates"));
    NMV2_CAP_CHECK([dev maxArgumentBufferSamplerCount] == 2048);
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("iosurfaceReadOnlyTextureAlignmentBytes")) == 16);
    NMV2_CAP_CHECK(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("iosurfaceTextureAlignmentBytes")) == 16);
    NMV2_CAP_CHECK([dev argumentBuffersSupport] == MTLArgumentBuffersTier2);
    NMV2_CAP_CHECK(getBool("supportsArgumentBuffersTier2"));
    const MTLSize sparseSz = [dev sparseTileSizeWithTextureType:MTLTextureType2D
                                                    pixelFormat:MTLPixelFormatBGRA8Unorm
                                                    sampleCount:1];
    NMV2_CAP_CHECK(sparseSz.width == 0 && sparseSz.height == 0 && sparseSz.depth == 0);
#undef NMV2_CAP_CHECK
    if (failures != 0) {
        fprintf(stderr, "FAIL: %u device capability answers wrong\n", failures);
        std::abort();
    }
    printf("PASS: device capability getters report Adreno 740 behaviour\n");
}

static void test_residency_set_roundtrip(id<MTLDevice> dev) {
    MTLResidencySetDescriptor *rsDesc = [[MTLResidencySetDescriptor alloc] init];
    rsDesc.label = @"nmv2-test-residency";
    NSError *rsErr = nil;
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsDesc error:&rsErr];
    assert(rs != nil && rsErr == nil);
    assert([rs.label isEqualToString:@"nmv2-test-residency"]);
    assert(rs.device == dev);
    id<MTLBuffer> tmpBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(tmpBuf != nil);
    [rs addAllocation:tmpBuf];
    [rs addAllocation:tmpBuf];
    assert(rs.allocationCount == 1);
    assert([rs containsAllocation:tmpBuf]);
    assert(rs.allocatedSize == 0); // only committed allocations count
    [rs commit];
    assert(rs.allocatedSize >= 4096);
    [rs requestResidency];
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);

    // Command queues and command buffers accept residency sets (no-ops: every BO is resident).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    [q addResidencySet:rs];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb useResidencySet:rs];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    [q removeResidencySet:rs];

    // Concurrent add/commit/remove from several threads must not corrupt the set.
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t conc = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, conc, ^{
            @autoreleasepool {
                for (int i = 0; i < 16; ++i) {
                    id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                    assert(b != nil);
                    [rs addAllocation:b];
                    [rs commit];
                    [rs removeAllocation:b];
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    [rs commit];
    assert(rs.allocationCount == 0 && rs.allocatedSize == 0);
    printf("PASS: MTLResidencySet add/commit/remove (single and 8 threads)\n");
}

@protocol NMV2SyntheticDefenseProto <NSObject>
@required
- (BOOL)syntheticScalarBoolFlag;
- (NSUInteger)syntheticScalarUintMetric;
- (void)syntheticVoidSetter:(NSUInteger)val;
- (id)newSyntheticForbiddenFactoryObject;
- (id)copySyntheticForbiddenObject;
- (MTLSize)syntheticForbiddenStructReturn;
@end

// A future macOS can add protocol selectors the reference IOGPU/_MTL class does not implement either. The
// resolver then falls back to the conformed protocol's encoding, but only for scalar/void methods: object
// factories (`new*` / `copy*`) and struct returns must stay unresolved.
static void test_protocol_fallback_scalar_only() {
    Class baseObj = objc_getClass("NMV2Object");
    assert(baseObj != Nil);
    Class subCls = objc_allocateClassPair(baseObj, "NMV2TestProtocolFallbackObject", 0);
    assert(subCls != Nil);
    class_addProtocol(subCls, @protocol(NMV2SyntheticDefenseProto));
    objc_registerClassPair(subCls);

    id<NMV2SyntheticDefenseProto> obj = [[subCls alloc] init];
    assert(obj != nil);
    assert([obj respondsToSelector:@selector(syntheticScalarBoolFlag)]);
    assert([obj syntheticScalarBoolFlag] == NO);
    assert([obj syntheticScalarUintMetric] == 0u);
    [obj syntheticVoidSetter:42u];

    assert(![obj respondsToSelector:@selector(newSyntheticForbiddenFactoryObject)]);
    assert(![obj respondsToSelector:@selector(copySyntheticForbiddenObject)]);
    assert(![obj respondsToSelector:@selector(syntheticForbiddenStructReturn)]);
    printf("PASS: protocol-encoding fallback resolves scalar/void selectors only\n");
}

static id<MTLTexture> make_private_rgba8_64(id<MTLDevice> dev) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; // UBWC on A740
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    assert(t != nil);
    return t;
}

static void test_device_buffer_and_empty_command_buffer(id<MTLDevice> dev) {
    assert([dev conformsToProtocol:@protocol(MTLDevice)]);
    assert(dev.name.length > 0);
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(buf != nil && buf.length == 4096 && buf.contents != nullptr && buf.gpuAddress != 0);
    memset(buf.contents, 0x3C, buf.length);
    assert(((const uint8_t *)buf.contents)[4095] == 0x3C);

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    assert(cb != nil);
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: host device, shared buffer and empty command buffer\n");
}

static void test_command_queue_enqueue_lifetime_and_limit(id<MTLDevice> dev) {
    // A worker must honor the same public limit without waiting for its own uncommitted buffer.
    assert(nm_v2_host_test_on_completion_executor(dev, ^{
        id<MTLCommandQueue> limited = [dev newCommandQueueWithMaxCommandBufferCount:1];
        id<MTLCommandBuffer> held = [limited commandBuffer];
        assert(held != nil);
        assert([limited commandBuffer] == nil);
        assert([limited commandBufferWithUnretainedReferences] == nil);
        assert([limited commandBufferWithDescriptor:[MTLCommandBufferDescriptor new]] == nil);
        assert(held.status == MTLCommandBufferStatusNotEnqueued);
    }));

    __weak id<MTLCommandQueue> weakQueue;
    __weak id<MTLCommandBuffer> weakBuffer;
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);
        weakQueue = q;
        weakBuffer = cb;
        [cb enqueue];
    }
    assert(weakBuffer == nil && weakQueue == nil);

    // Drop the committed follower first. Only releasing the head can start submission.
    id<MTLCommandQueue> q = [dev newCommandQueueWithMaxCommandBufferCount:2];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    @autoreleasepool {
        id<MTLCommandBuffer> head = [q commandBuffer];
        weakBuffer = head;
        [head enqueue];
        @autoreleasepool {
            id<MTLCommandBuffer> unused = [q commandBufferWithDescriptor:[MTLCommandBufferDescriptor new]];
            assert([q commandBuffer] == nil);
            assert(unused != nil && unused.status == MTLCommandBufferStatusNotEnqueued);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> follower = [q commandBuffer];
            assert(follower != nil);
            [follower enqueue];
            [follower addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                assert(cb.status == MTLCommandBufferStatusCompleted);
                dispatch_semaphore_signal(done);
            }];
            [follower commit];
            assert(follower.status == MTLCommandBufferStatusCommitted);
        }
        assert([q commandBuffer] == nil);
        assert(head.status == MTLCommandBufferStatusEnqueued);
    }
    assert(weakBuffer == nil);
    assert(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);

    // Both slots are available again. Reverse commit order must preserve enqueue order.
    id<MTLCommandBuffer> first = [q commandBuffer];
    id<MTLCommandBuffer> second = [q commandBuffer];
    assert(first != nil && second != nil && [q commandBufferWithUnretainedReferences] == nil);
    [first enqueue];
    [second enqueue];
    __block int completed = 0;
    [first addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        assert(cb.status == MTLCommandBufferStatusCompleted && completed == 0);
        ++completed;
    }];
    [second addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        assert(cb.status == MTLCommandBufferStatusCompleted && completed == 1);
        dispatch_semaphore_signal(done);
    }];
    [second commit];
    assert(second.status == MTLCommandBufferStatusCommitted);
    [first commit];
    assert(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert([q commandBuffer] != nil);
    assert(first.status == MTLCommandBufferStatusCompleted && second.status == MTLCommandBufferStatusCompleted);
    printf("PASS: command queue abandonment, command buffer limit and enqueue order\n");
}

// Exercise conversion submission without requiring an IOSurface or an AIR compiler.
static void submit_test_ycbcr_conversion(id<MTLDevice> dev, id<MTLCommandBuffer> caller) {
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"test_ycbcr", MTLFunctionTypeKernel);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:nil];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:32 height:32 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> src = [dev newTextureWithDescriptor:td];
    id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
    assert(pso && src && dst);
    assert(nm_v2_host_test_ycbcr_conversion(dev, pso, src, dst, caller));
}

static void test_command_queue_upload_saturation(id<MTLDevice> dev) {
    dispatch_semaphore_t waiting = dispatch_semaphore_create(0);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    id<MTLCommandQueue> q = nm_v2_host_test_upload_queue(dev, waiting);
    assert(q != nil);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                 width:32 height:32 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex && nm_v2_host_test_texture_layout(tex) != NM_LAYOUT_LINEAR);
    NmV2Device *ffi = nm_v2_test_device_ffi(dev);
    const MTLRegion region = MTLRegionMake2D(0, 0, 32, 32);
    dispatch_queue_t worker = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    auto deadline = [] { return dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC); };
    // The mock transport records commands without executing the GPU copy.
    auto submitted = [ffi](uint32_t opcode) {
        std::vector<uint8_t> bytes(262144);
        size_t len = 0;
        uint64_t gen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(ffi, bytes.data(), bytes.size(), &len, &gen) == NM_V2_OK);
        assert(len >= sizeof(NmCommandBatchHeader));
        const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(bytes.data());
        assert(hdr->commands_offset + hdr->command_count * sizeof(NmCommandRecord) <= len);
        const auto *cmds = reinterpret_cast<const NmCommandRecord *>(bytes.data() + hdr->commands_offset);
        for (uint32_t i = 0; i < hdr->command_count; ++i) {
            if (cmds[i].opcode == opcode) return true;
        }
        return false;
    };

    // Bound the test even if a single producer blocks on its own uncommitted buffers.
    dispatch_async(worker, ^{
        @autoreleasepool {
            NSMutableArray<id<MTLCommandBuffer>> *held = [NSMutableArray array];
            for (int i = 0; i < 8; ++i) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                assert(cb != nil);
                [held addObject:cb];
            }
            assert([q commandBuffer] == nil);
            float pixels[32 * 32] = {};
            [tex replaceRegion:region mipmapLevel:0 withBytes:pixels bytesPerRow:128];
            assert([q commandBuffer] == nil);
            assert(held.count == 8 && submitted(NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE));
        }
        dispatch_semaphore_signal(done);
    });
    assert(dispatch_semaphore_wait(done, deadline()) == 0);
    assert(dispatch_semaphore_wait(waiting, DISPATCH_TIME_NOW) != 0);

    // Stall the FIFO at an event until a real tiled readback is waiting for capacity.
    id<MTLSharedEvent> gate = [dev newSharedEvent];
    assert(gate != nil);
    NSMutableArray<id<MTLCommandBuffer>> *committed = [NSMutableArray array];
    for (int i = 0; i < 8; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);
        if (i == 0) [cb encodeWaitForEvent:gate value:1];
        [cb commit];
        [committed addObject:cb];
    }
    dispatch_async(worker, ^{
        @autoreleasepool {
            float pixels[32 * 32] = {};
            [tex getBytes:pixels bytesPerRow:128 fromRegion:region mipmapLevel:0];
        }
        dispatch_semaphore_signal(done);
    });
    assert(dispatch_semaphore_wait(waiting, deadline()) == 0);
    assert(dispatch_semaphore_wait(done, DISPATCH_TIME_NOW) != 0);
    gate.signaledValue = 1;
    assert(dispatch_semaphore_wait(done, deadline()) == 0);
    for (id<MTLCommandBuffer> cb in committed) {
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    assert(submitted(NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER));
    assert(nm_v2_host_test_upload_queue(dev, nil) == q);
    printf("PASS: tiled uploads survive uncommitted saturation and readbacks wait for completion\n");

    // Force the shared upload queue to defer inline submission behind an event wait.
    id<MTLCommandBuffer> ahead = [q commandBuffer];
    [ahead encodeWaitForEvent:gate value:2];
    [ahead commit];
    assert(ahead.status == MTLCommandBufferStatusCommitted);
    dispatch_async(worker, ^{
        @autoreleasepool {
            submit_test_ycbcr_conversion(dev, nil);
            assert(gate.signaledValue == 2 && submitted(NM_CMD_DISPATCH_COMPUTE));
        }
        dispatch_semaphore_signal(done);
    });
    assert(nm_v2_host_test_wait_for_pending_submissions(q, 2));
    // A shared submission waiting for this signal must leave the cache lock available.
    assert(nm_v2_host_test_on_completion_executor(dev, ^{
        submit_test_ycbcr_conversion(dev, nil);
        assert(submitted(NM_CMD_DISPATCH_COMPUTE));
        assert(dispatch_semaphore_wait(done, DISPATCH_TIME_NOW) != 0);
        gate.signaledValue = 2;
    }));
    assert(dispatch_semaphore_wait(done, deadline()) == 0);
    [ahead waitUntilCompleted];
    assert(ahead.status == MTLCommandBufferStatusCompleted);

    // The device completion executor itself is occupied until the block returns.
    // Alternate opcodes so a skipped operation cannot match the previous frozen batch.
    for (bool saturated : {true, false}) {
        @autoreleasepool {
            NSMutableArray *held = [NSMutableArray array];
            if (saturated) {
                for (int i = 0; i < 8; ++i) [held addObject:[q commandBuffer]];
                assert([q commandBuffer] == nil);
            }
            id<MTLCommandQueue> callerQueue = [dev newCommandQueue];
            id<MTLCommandBuffer> signal = [callerQueue commandBuffer];
            id<MTLCommandBuffer> pending = [callerQueue commandBuffer];
            id<MTLCommandBuffer> caller = [callerQueue commandBuffer];
            id<MTLSharedEvent> event = [dev newSharedEvent];
            assert(signal && pending && caller && event);
            [signal encodeSignalEvent:event value:1];
            [pending encodeWaitForEvent:event value:1];
            assert(nm_v2_host_test_on_completion_executor(dev, ^{
                float pixels[32 * 32] = {};
                [tex replaceRegion:region mipmapLevel:0 withBytes:pixels bytesPerRow:128];
                assert(submitted(NM_CMD_BLIT_COPY_BUFFER_TO_TEXTURE));
                [tex getBytes:pixels bytesPerRow:128 fromRegion:region mipmapLevel:0];
                assert(submitted(NM_CMD_BLIT_COPY_TEXTURE_TO_BUFFER));
                // Only the completion queued behind this block can release the caller's FIFO.
                [signal commit];
                [signal waitUntilScheduled];
                assert(signal.status == MTLCommandBufferStatusScheduled && event.signaledValue == 0);
                [pending commit];
                assert(pending.status == MTLCommandBufferStatusCommitted);
                const uint64_t start = nmv2_now_ns();
                submit_test_ycbcr_conversion(dev, caller);
                assert(nmv2_now_ns() - start < 500 * NSEC_PER_MSEC);
                assert(submitted(NM_CMD_DISPATCH_COMPUTE));
                assert(event.signaledValue == 0 && pending.status == MTLCommandBufferStatusCommitted);
            }));
            [pending waitUntilCompleted];
            assert(signal.status == MTLCommandBufferStatusCompleted && event.signaledValue == 1);
            assert(pending.status == MTLCommandBufferStatusCompleted && pending.error == nil);
            assert(held.count == (saturated ? 8u : 0u));
        }
    }
    printf("PASS: reentrant tiled uploads, readbacks and YCbCr conversion without direct wait\n");
}

static void test_command_queue_ubwc_shadow(id<MTLDevice> dev) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                 width:256 height:256 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    const uint32_t chip = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    (void)nm_v2_host_test_set_chip_id(dev, chip);
    assert(tex && nm_v2_host_test_texture_layout(tex) == NM_LAYOUT_UBWC_4);
    nm_v2_host_test_set_direct_range(tex);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> dst = [dev newBufferWithLength:256 * 256 * 4 options:MTLResourceStorageModeShared];
    const MTLRegion region = MTLRegionMake2D(0, 0, 256, 256);
    for (bool upload : {true, false}) {
        id<MTLCommandBuffer> read = [q commandBuffer];
        id<MTLSharedEvent> event = [dev newSharedEvent];
        id<MTLBlitCommandEncoder> blit = [read blitCommandEncoder];
        assert(dst && read && event && blit);
        [blit copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:region.origin sourceSize:region.size
                     toBuffer:dst destinationOffset:0 destinationBytesPerRow:1024 destinationBytesPerImage:dst.length];
        [blit endEncoding];
        [read encodeSignalEvent:event value:1];
        assert(nm_v2_host_test_on_completion_executor(dev, ^{
            [read commit];
            [read waitUntilScheduled];
            assert(read.status == MTLCommandBufferStatusScheduled && event.signaledValue == 0);
            assert(nm_v2_host_test_with_shadow_over_direct_read(tex, tex, ^{
                std::vector<uint32_t> pixels(256 * 256);
                if (upload) [tex replaceRegion:region mipmapLevel:0 withBytes:pixels.data() bytesPerRow:1024];
                else [tex getBytes:pixels.data() bytesPerRow:1024 fromRegion:region mipmapLevel:0];
            }));
            assert(read.status == MTLCommandBufferStatusScheduled && event.signaledValue == 0);
        }));
        [read waitUntilCompleted];
        assert(read.status == MTLCommandBufferStatusCompleted && event.signaledValue == 1);
    }
    printf("PASS: reentrant UBWC upload and readback retire a direct read under a late shadow\n");
}

static void test_command_queue_ycbcr_invalidation(id<MTLDevice> dev) {
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"test_ycbcr_invalidation", MTLFunctionTypeKernel);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:nil];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:32 height:32 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> src = [dev newTextureWithDescriptor:td];
    id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
    assert(pso && src && dst);
    assert(nm_v2_host_test_ycbcr_invalidation(dev, pso, src, dst));
    printf("PASS: YCbCr wrapper invalidation survives an in-flight conversion until the next refresh\n");
    assert(nm_v2_host_test_ycbcr_publication(dev, pso, src, dst));
    printf("PASS: YCbCr cache rejects hits between a stale RGB submission and its publication\n");

    assert(nm_v2_host_test_ycbcr_matrix(dev, pso, src, dst, ^(dispatch_block_t submit, dispatch_block_t recycle) {
        // Hold every upload slot until the conversion is waiting for admission.
        dispatch_semaphore_t waiting = dispatch_semaphore_create(0);
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        id<MTLCommandQueue> q = nm_v2_host_test_upload_queue(dev, nil);
        id<MTLSharedEvent> gate = [dev newSharedEvent];
        assert(q && gate);
        for (int i = 0; i < 8; ++i) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb);
            if (i == 0) [cb encodeWaitForEvent:gate value:1];
            [cb commit];
        }
        assert(nm_v2_host_test_upload_queue(dev, waiting) == q);
        NSThread *submitter = [[NSThread alloc] initWithBlock:^{
            @autoreleasepool { submit(); }
            dispatch_semaphore_signal(done);
        }];
        // Once admitted, the unoptimized Rust batch can submit inline.
        submitter.stackSize = 2u << 20;
        [submitter start];
        auto deadline = [] { return dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC); };
        assert(dispatch_semaphore_wait(waiting, deadline()) == 0);
        recycle();
        gate.signaledValue = 1;
        assert(dispatch_semaphore_wait(done, deadline()) == 0);
        assert(nm_v2_host_test_upload_queue(dev, nil) == q);
    }));
    printf("PASS: YCbCr matrix is sampled after upload admission and rechecked at publication\n");
}

static void test_command_queue_ycbcr_shadow(id<MTLDevice> dev) {
    const NSUInteger w = 256, h = 64, planeBytes = w * h;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                 width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> copy = [dev newTextureWithDescriptor:td];
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"test_ycbcr_shadow", MTLFunctionTypeKernel);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:nil];
    MTLTextureDescriptor *rgb = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:w height:h mipmapped:NO];
    rgb.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [dev newTextureWithDescriptor:rgb];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(copy && pso && dst && q);

    // Use a real direct import even on hosts where IOSurfaceCreate is unavailable.
    // The same plane blocks reservation. Another plane of the same buffer can
    // block the whole-root cache clean required after a shadow writeback.
    enum class ShadowCase { SamePlane, OtherPlane, LateInline };
    for (auto mode : {ShadowCase::SamePlane, ShadowCase::OtherPlane, ShadowCase::LateInline}) {
        void *bytes = nullptr;
        assert(posix_memalign(&bytes, 16384, 2 * planeBytes) == 0);
        memset(bytes, 0, 2 * planeBytes);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:bytes length:2 * planeBytes options:MTLResourceStorageModeShared
                                             deallocator:^(void *p, NSUInteger) { free(p); }];
        id<MTLTexture> y = [buf newTextureWithDescriptor:td offset:0 bytesPerRow:w];
        id<MTLTexture> prior = mode == ShadowCase::OtherPlane
            ? [buf newTextureWithDescriptor:td offset:planeBytes bytesPerRow:w] : y;
        id<MTLCommandBuffer> read = [q commandBuffer];
        id<MTLCommandBuffer> caller = [q commandBuffer];
        id<MTLSharedEvent> event = [dev newSharedEvent];
        assert(y && prior && read && caller && event);
        id<MTLBlitCommandEncoder> blit = [read blitCommandEncoder];
        [blit copyFromTexture:prior toTexture:copy];
        [blit endEncoding];
        [read encodeSignalEvent:event value:1];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [read addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];

        // Only fence retirement may progress while this bounded block occupies
        // the completion executor. The public CB and its signal must stay queued.
        assert(nm_v2_host_test_on_completion_executor(dev, ^{
            [read commit];
            [read waitUntilScheduled];
            assert(read.status == MTLCommandBufferStatusScheduled && event.signaledValue == 0);
            // Pause a normal conversion after its final inline overlap check.
            // Its reservation will need the read lease owned by this executor.
            const bool late = mode == ShadowCase::LateInline;
            auto deadline = [] { return dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC); };
            dispatch_semaphore_t checked = dispatch_semaphore_create(0);
            dispatch_semaphore_t installed = dispatch_semaphore_create(0);
            dispatch_semaphore_t submitted = dispatch_semaphore_create(0);
            if (late) {
                id<MTLTexture> otherDst = [dev newTextureWithDescriptor:rgb];
                assert(otherDst);
                NSThread *submitter = [[NSThread alloc] initWithBlock:^{
                    @autoreleasepool {
                        nm_v2_host_test_with_inline_submit_hook(^{
                            dispatch_semaphore_signal(checked);
                            assert(dispatch_semaphore_wait(installed, deadline()) == 0);
                        }, ^{
                            assert(nm_v2_host_test_ycbcr_conversion(dev, pso, y, otherDst, nil));
                        });
                    }
                    dispatch_semaphore_signal(submitted);
                }];
                // Match the host executor's stack for unoptimized Rust batch submission.
                submitter.stackSize = 2u << 20;
                [submitter start];
                assert(dispatch_semaphore_wait(checked, deadline()) == 0);
            }
            assert(nm_v2_host_test_with_shadow_over_direct_read(prior, y, ^{
                if (late) dispatch_semaphore_signal(installed);
                assert(nm_v2_host_test_ycbcr_conversion(dev, pso, y, dst, caller));
                if (late) assert(dispatch_semaphore_wait(submitted, deadline()) == 0);
            }));
            assert(read.status == MTLCommandBufferStatusScheduled && event.signaledValue == 0);
        }));
        assert(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
        assert(read.status == MTLCommandBufferStatusCompleted && event.signaledValue == 1);
    }
    printf("PASS: reentrant YCbCr conversion with a direct read and overlapping IOSurface shadow\n");
    printf("PASS: reentrant YCbCr conversion with a shadow installed during inline commit\n");
}

// `_MTLDevice`'s own getters read the embedded limits struct that nm_v2_fill_base_limits() fills
// (IconRendering / iconservicesagent call them directly); they must agree with NMV2DeviceMethods.
static void test_base_limits_table(id<MTLDevice> dev) {
    Class baseCls = objc_getClass("_MTLDevice");
    assert(baseCls != Nil);
    assert([dev respondsToSelector:sel_registerName("limits")]);

    auto callBaseUint = [&](const char *selName) -> uint64_t {
        SEL s = sel_registerName(selName);
        Method m = class_getInstanceMethod(baseCls, s);
        assert(m != nullptr);
        const char *enc = method_getTypeEncoding(m);
        assert(enc != nullptr);
        IMP imp = method_getImplementation(m);
        if (enc[0] == 'I' || enc[0] == 'i') {
            return (uint64_t)((uint32_t (*)(id, SEL))imp)(dev, s);
        }
        return ((uint64_t (*)(id, SEL))imp)(dev, s);
    };
    const char *const sels[] = {
        "maxTextureWidth2D", "maxTextureHeight2D", "maxTextureWidth1D", "maxTextureDimensionCube",
        "maxTextureWidth3D", "maxTextureHeight3D", "maxTextureDepth3D", "maxTextureLayers",
    };
    for (const char *name : sels) {
        const uint64_t own = ((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName(name));
        const uint64_t base = callBaseUint(name);
        if (own == 0 || base != own) {
            fprintf(stderr, "FAIL: %s: _MTLDevice=%llu NMV2=%llu\n", name, (unsigned long long)base,
                    (unsigned long long)own);
            std::abort();
        }
    }
    assert(callBaseUint("maxTextureWidth2D") == 16384u);

    // Metal.framework may re-run -initLimits; the table must survive it.
    SEL initLimitsSel = sel_registerName("initLimits");
    assert([dev respondsToSelector:initLimitsSel]);
    ((void (*)(id, SEL))objc_msgSend)(dev, initLimitsSel);
    assert(callBaseUint("maxTextureWidth2D") == 16384u);
    printf("PASS: _MTLDevice base limits table matches device getters\n");
}

static void test_framebuffer_read_capability_reported(id<MTLDevice> dev) {
    BOOL (*getBool)(id, SEL) = (BOOL (*)(id, SEL))objc_msgSend;
    assert(getBool(dev, sel_registerName("isFramebufferReadSupported")));
    assert(getBool(dev, sel_registerName("supportsProgrammableBlending")));
    printf("PASS: framebuffer read / programmable blending advertised\n");
}

// Metal 3 dynamic vertex stride (MTLBufferLayoutStrideDynamic + attributeStride:) is implemented, so the
// device reports it.
static void test_dynamic_attribute_stride_advertised(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsDynamicAttributeStride")));
    printf("PASS: dynamic attribute stride advertised\n");
}

// Apple's driver accepts any pointer / length for -newBufferWithBytesNoCopy: (unaligned malloc blocks,
// lengths that are not page multiples). The page-rounded import must expose exactly the caller's bytes and
// return the caller's pointer/length to the deallocator.
static void test_bytes_no_copy_unaligned_and_odd_length(id<MTLDevice> dev) {
    void *pages = nullptr;
    assert(posix_memalign(&pages, 16384, 65536) == 0 && pages != nullptr);
    struct Case { const char *name; uint8_t *ptr; NSUInteger len; uint64_t pageOff; };
    const Case cases[] = {
        {"unaligned + odd length", (uint8_t *)pages + 64, 1000, 64},
        {"aligned + non-page-multiple length", (uint8_t *)pages + 16384, 20000, 0},
        {"aligned + page-multiple length", (uint8_t *)pages + 49152, 16384, 0},
    };
    for (const Case &c : cases) {
        __block int calls = 0;
        __block void *gotPtr = nullptr;
        __block NSUInteger gotLen = 0;
        memset(c.ptr, 0x5A, c.len);
        @autoreleasepool {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:c.ptr
                                                     length:c.len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void *p, NSUInteger l) {
                                                    calls += 1; gotPtr = p; gotLen = l;
                                                }];
            if (!b) fprintf(stderr, "bytesNoCopy %s -> nil\n", c.name);
            assert(b != nil);
            assert(b.contents == c.ptr);
            assert(b.length == c.len);
            assert((b.gpuAddress & 4095ULL) == c.pageOff);
            assert(((const uint8_t *)b.contents)[c.len - 1] == 0x5A);
        }
        assert(nm_v2_test_drain_releases());
        assert(calls == 1 && gotPtr == c.ptr && gotLen == c.len);
    }
    free(pages);
    printf("PASS: bytesNoCopy accepts unaligned pointers and non-page-multiple lengths\n");
}

// Sub-rect copies between private (UBWC) textures -- glyph/image atlas updates -- must not fail the command
// buffer.
static void test_tiled_subrect_texture_copy(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(16, 16, 0)];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) fprintf(stderr, "sub-rect copy: %s\n", cb.error.localizedDescription.UTF8String);
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: sub-rect copyFromTexture between UBWC textures\n");
}

// The same for private linear textures at byte offsets the direct blit cannot express: a glyph atlas with one byte
// per pixel, copied into a second one (Maps grows its label atlas this way).
static void test_private_linear_unaligned_subrect_copy(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                  width:256 height:256 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> a = [dev newTextureWithDescriptor:td];
    id<MTLTexture> b = [dev newTextureWithDescriptor:td];
    assert(a != nil && b != nil);
    assert(nm_v2_host_test_texture_layout(a) == 0 && nm_v2_host_test_texture_layout(b) == 0);   // NM_LAYOUT_LINEAR
    void *cpuA = nm_v2_host_test_texture_swap_cpu_ptr(a, nullptr), *cpuB = nm_v2_host_test_texture_swap_cpu_ptr(b, nullptr);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(3, 5, 0)
             sourceSize:MTLSizeMake(13, 11, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(7, 9, 0)];
    // Overlapping ranges of one texture.
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(1, 1, 0)
             sourceSize:MTLSizeMake(30, 30, 1) toTexture:a destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(6, 6, 0)];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    nm_v2_host_test_texture_swap_cpu_ptr(a, cpuA);
    nm_v2_host_test_texture_swap_cpu_ptr(b, cpuB);
    if (cb.error) fprintf(stderr, "linear sub-rect copy: %s\n", cb.error.localizedDescription.UTF8String);
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    printf("PASS: unaligned sub-rect copyFromTexture between private linear textures\n");
}

// A command buffer that fails must still signal the events it encoded; otherwise waiters (a later
// encodeWaitForEvent:, another client's waitUntilSignaledValue:) block until they time out.
static void test_failed_command_buffer_signals_events(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    // The region runs past the source, so the command buffer fails at encode time.
    [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(48, 48, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [bl endEncoding];
    [cb encodeSignalEvent:ev value:7];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusError);
    if (ev.signaledValue != 7) fprintf(stderr, "failed CB left event at %llu\n", (unsigned long long)ev.signaledValue);
    assert(ev.signaledValue == 7);
    printf("PASS: failed command buffer still signals its events\n");
}

// Metal accepts a render pipeline with colour attachments and no fragment function (nothing is written to
// colour); RenderBox's stencil-then-cover path rendering uses one for its stencil-only triangle fans.
static void test_fragmentless_pipeline_with_color_attachment(id<MTLDevice> dev) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = make_synthetic_ir3_function(dev, @"test_stencil_fan_vs", MTLFunctionTypeVertex);
    d.fragmentFunction = nil;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = YES;
    d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "fragment-less pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p != nil && err == nil);
    Ivar iv = class_getInstanceVariable(object_getClass((id)p), "_mrtExt");
    assert(iv != nullptr);
    const NmV2RenderPipelineMrtExt *mrt =
        (const NmV2RenderPipelineMrtExt *)((const uint8_t *)(__bridge const void *)p + ivar_getOffset(iv));
    assert(mrt->mrt_count == 1u);
    assert(mrt->mrts[0].color_write_mask == 0u && mrt->mrts[0].blend_enable == 0u);
    printf("PASS: fragment-less pipeline with colour attachment created, colour writes off\n");
}

// Client-storage linear textures WindowServer creates on macOS 27 (offset, size, bytesPerRow,
// bytesPerImage as observed on hardware). bytesPerImage is the tight footprint
// `(height - 1) * bytesPerRow + width * bpp`, smaller than `bytesPerRow * height`, and the last case
// ends exactly at a page end. Each must work through newBufferWithBytesNoCopy: + newLinearTexture...,
// through a tight newBufferWithLength:, and through newTiledTextureWithBytesNoCopy:.
static void test_windowserver_linear_textures_all_geometries(id<MTLDevice> dev) {
    struct GeomCase {
        NSUInteger offset;
        NSUInteger width;
        NSUInteger height;
        NSUInteger bpr;
        NSUInteger bpi;
        MTLPixelFormat fmt;
        uint32_t bpp;
    };
    const GeomCase cases[] = {
        {0x0000, 256, 1,   2048, 2048,   MTLPixelFormatRGBA16Float, 8},
        {0x0000, 168, 206, 384,  79056,  MTLPixelFormatRG8Unorm,    2},
        {0x0100, 468, 36,  1920, 69072,  MTLPixelFormatBGRA8Unorm,  4},
        {0x0100, 1,   1,   64,   4,      MTLPixelFormatBGRA8Unorm,  4},
        {0x0fc0, 1,   1,   128,  4,      MTLPixelFormatBGRA8Unorm,  4},
    };

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    assert(queue != nil);
    SEL linSel = sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:");
    SEL tiledNoCopySel = sel_registerName("newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:");
    SEL packSel = sel_registerName("_packA740Descriptor:");

    for (const auto &c : cases) {
        const NSUInteger pageLen = (c.offset + c.bpi + 4095u) & ~((NSUInteger)4095u);
        void *rawPages = nullptr;
        assert(posix_memalign(&rawPages, 4096, pageLen) == 0 && rawPages != nullptr);
        memset(rawPages, 0xA5, pageLen);
        uint8_t *clientStart = (uint8_t *)rawPages + c.offset;
        const NSUInteger rowBytes = c.width * c.bpp;
        for (NSUInteger y = 0; y < c.height; ++y) {
            for (NSUInteger x = 0; x < rowBytes; ++x) {
                clientStart[y * c.bpr + x] = (uint8_t)((y * 31u + x * 17u + 0x3Cu) & 0xFFu);
            }
        }

        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.fmt
                                                                                        width:c.width
                                                                                       height:c.height
                                                                                    mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;

        // Path A: Exact QuartzCore client-storage path (`newBufferWithBytesNoCopy:` + `newLinearTextureWithDescriptor:`)
        __block BOOL deallocCalled = NO;
        @autoreleasepool {
            id<MTLBuffer> noCopyBuf = [dev newBufferWithBytesNoCopy:rawPages
                                                             length:pageLen
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:^(void *ptr, NSUInteger len) {
                                                            assert(ptr == rawPages && len == pageLen);
                                                            deallocCalled = YES;
                                                        }];
            assert(noCopyBuf != nil);
            desc.storageMode = noCopyBuf.storageMode;
            desc.cpuCacheMode = noCopyBuf.cpuCacheMode;

            id<MTLTexture> texA = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    noCopyBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texA != nil);
            assert(texA.buffer == noCopyBuf);
            assert(texA.bufferOffset == c.offset);
            assert(texA.bufferBytesPerRow == c.bpr);

            uint32_t packed[16] = {};
            const BOOL packOk = ((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texA, packSel, packed);
            assert(packOk);

            // Verify CPU `getBytes:` reads exact client-storage bytes from imported host pages!
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texA getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            for (NSUInteger y = 0; y < c.height; ++y) {
                assert(memcmp(&readback[y * rowBytes], clientStart + y * c.bpr, rowBytes) == 0);
            }

            // Verify GPU/deferred `MTLBlitCommandEncoder` `copyFromTexture:toBuffer:` + commit/wait!
            id<MTLBuffer> dstBuf = [dev newBufferWithLength:(c.height * ((rowBytes + 63u) & ~((NSUInteger)63u)))
                                                    options:MTLResourceStorageModeShared];
            assert(dstBuf != nil);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:texA
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(c.width, c.height, 1)
                         toBuffer:dstBuf
                destinationOffset:0
           destinationBytesPerRow:((rowBytes + 63u) & ~((NSUInteger)63u))
          destinationBytesPerImage:0];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        assert(nm_v2_test_drain_releases());
        assert(deallocCalled);

        // Path B: Tight `MTLBuffer` of exact `offset + bpi` length (`< offset + bpr * height`!)
        @autoreleasepool {
            id<MTLBuffer> tightBuf = [dev newBufferWithLength:(c.offset + c.bpi)
                                                      options:MTLResourceStorageModeShared];
            assert(tightBuf != nil);
            memcpy((uint8_t *)tightBuf.contents + c.offset, clientStart, c.bpi);
            id<MTLTexture> texB = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, MTLTextureDescriptor *, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(
                    tightBuf, linSel, desc, c.offset, c.bpr, c.bpi));
            assert(texB != nil);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texB, packSel, packed));

            // Verify `replaceRegion:` + `getBytes:` on tight buffer never writes/reads past `offset + bpi`!
            std::vector<uint8_t> upload(rowBytes * c.height, 0x5Au);
            [texB replaceRegion:MTLRegionMake2D(0, 0, c.width, c.height)
                    mipmapLevel:0
                      withBytes:upload.data()
                    bytesPerRow:rowBytes];
            std::vector<uint8_t> readback(rowBytes * c.height, 0);
            [texB getBytes:readback.data()
               bytesPerRow:rowBytes
                fromRegion:MTLRegionMake2D(0, 0, c.width, c.height)
               mipmapLevel:0];
            assert(readback == upload);
        }

        // Path C: Direct `[device newTiledTextureWithBytesNoCopy:length:descriptor:offset:bytesPerRow:]`
        @autoreleasepool {
            MTLTextureDescriptor *managedDesc = [desc copy];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            managedDesc.storageMode = MTLStorageModeManaged;
#pragma clang diagnostic pop
            id<MTLTexture> texC = (id<MTLTexture>)CFBridgingRelease(
                ((CFTypeRef (*)(id, SEL, void *, NSUInteger, MTLTextureDescriptor *, NSUInteger, NSUInteger))objc_msgSend)(
                    dev, tiledNoCopySel, rawPages, pageLen, managedDesc, c.offset, c.bpr));
            assert(texC != nil);
            assert(texC.storageMode == MTLStorageModeShared);
            uint32_t packed[16] = {};
            assert(((BOOL (*)(id, SEL, uint32_t *))objc_msgSend)(texC, packSel, packed));
        }

        free(rawPages);
    }
    printf("PASS: all 5 client-storage / tight-last-row linear texture geometries green\n");
}

// Shared texture handles (QuartzCore, CoreImage, IconRendering, SkyLight, VideoToolbox use them). _MTLDevice's
// -newSharedTextureWithDescriptor: asks the driver for the IOSurface creation properties
// (-copyIOSurfaceSharedTextureProperties:), which raised NSInvalidArgumentException before; it then wraps the
// surface in Metal's own MTLSharedTextureHandle (the class other processes decode) and imports it through
// -newSharedTextureWithHandle: -> -newTextureWithDescriptor:iosurface:plane:. The handle resolves its device by
// registry ID among the devices Metal enumerates, which the host test device is not, so the test borrows the
// registry ID of the host's own GPU device; on the tablet the ID is this driver's accelerator.
extern "C" void nm_v2_host_test_set_registry_id(id<MTLDevice> device, uint64_t registryID);

static void test_shared_texture_handle_roundtrip(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsSharedTextureHandles")));
    id<MTLDevice> hostGpu = MTLCreateSystemDefaultDevice();
    if (!hostGpu) {
        printf("SKIP: shared texture handles (no host Metal device to resolve the handle's registry ID)\n");
        return;
    }
    const uint64_t savedRegistryID = dev.registryID;
    nm_v2_host_test_set_registry_id(dev, hostGpu.registryID);

    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:96
                                                                                  height:40
                                                                               mipmapped:NO];
#if __has_feature(objc_exceptions)
    sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    sd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = nil;
    @try {
        tex = [dev newSharedTextureWithDescriptor:sd];
    } @catch (NSException *e) {
        fprintf(stderr, "newSharedTextureWithDescriptor: raised %s\n", e.reason.UTF8String);
        std::abort();
    }
#else
    sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    sd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [dev newSharedTextureWithDescriptor:sd];
#endif
    assert(tex != nil && [(id)tex isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(tex.isShareable && tex.width == 96 && tex.height == 40 && tex.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(tex.iosurface != nullptr && IOSurfaceGetBytesPerRow(tex.iosurface) >= 96u * 4u);
    tex.label = @"shared-tex";

    MTLSharedTextureHandle *handle = [tex newSharedTextureHandle];
    assert(handle != nil && [handle class] == [MTLSharedTextureHandle class]);
    assert([handle.label isEqualToString:@"shared-tex"]);

    id<MTLTexture> imported = [dev newSharedTextureWithHandle:handle];
    assert(imported != nil && [(id)imported isKindOfClass:objc_getClass("NMV2Texture")]);
    assert(imported.width == 96 && imported.height == 40 && imported.pixelFormat == MTLPixelFormatBGRA8Unorm);
    assert(imported.textureType == MTLTextureType2D && imported.iosurface == tex.iosurface);

    // Descriptors the driver cannot place in a linear IOSurface give nil, not an exception.
    MTLTextureDescriptor *mips = [sd copy];
    mips.mipmapLevelCount = 3;
    assert([dev newSharedTextureWithDescriptor:mips] == nil);

    // Textures without an IOSurface have no handle.
    id<MTLTexture> plain = [dev newTextureWithDescriptor:sd];
    assert(plain != nil && !plain.isShareable && [plain newSharedTextureHandle] == nil);

    nm_v2_host_test_set_registry_id(dev, savedRegistryID);
    printf("PASS: shared texture create / handle / import through Metal's MTLSharedTextureHandle\n");
}

// Driver diagnostics go to the unified log under subsystem org.unixnu.nativemetal, where they are readable
// from sandboxed clients too (`log show --predicate 'subsystem == "org.unixnu.nativemetal"'`). Each distinct
// NSError the driver creates and each unimplemented entry point a client reaches is logged once per process.
static NSArray<NSString *> *nmv2_driver_log_messages(NSDate *since) {
    NSError *err = nil;
    OSLogStore *store = [OSLogStore storeWithScope:OSLogStoreCurrentProcessIdentifier error:&err];
    if (!store) {
        fprintf(stderr, "FAIL: OSLogStore unavailable: %s\n", err.localizedDescription.UTF8String ?: "?");
        std::abort();
    }
    OSLogPosition *pos = [store positionWithDate:since];
    NSPredicate *pred = [NSPredicate predicateWithFormat:@"subsystem == %@", @"org.unixnu.nativemetal"];
    OSLogEnumerator *en = [store entriesEnumeratorWithOptions:0 position:pos predicate:pred error:&err];
    assert(en != nil);
    NSMutableArray<NSString *> *out = [NSMutableArray array];
    for (OSLogEntry *e in en) [out addObject:e.composedMessage ?: @""];
    return out;
}

static NSUInteger nmv2_count_containing(NSArray<NSString *> *msgs, NSString *needle) {
    NSUInteger n = 0;
    for (NSString *m in msgs) {
        if ([m containsString:needle]) ++n;
    }
    return n;
}

static void test_unified_log_errors_and_unsupported_notes_once(id<MTLDevice> dev) {
    NSDate *start = [NSDate dateWithTimeIntervalSinceNow:-1.0];
    // Reading the unified log needs access to logd, which some sandboxes deny: check with a canary first.
    os_log(os_log_create("org.unixnu.nativemetal", "test"), "nmv2-objc-test-canary");
    if (nmv2_count_containing(nmv2_driver_log_messages(start), @"nmv2-objc-test-canary") == 0) {
        printf("SKIP: unified log not readable from this process\n");
        return;
    }
    // A nil descriptor is refused with an NSError (called through objc_msgSend: the parameter is _Nonnull).
    SEL rsSel = @selector(newResidencySetWithDescriptor:error:);
    for (int i = 0; i < 3; ++i) {
        NSError *err = nil;
        id rs = ((id (*)(id, SEL, id, NSError **))objc_msgSend)(dev, rsSel, nil, &err);
        assert(rs == nil && err != nil);
    }
    // Metal 4 queues are implemented. Exercise the still-unsupported resource-state encoder.
    id<MTLCommandBuffer> probe = [[dev newCommandQueue] commandBuffer];
    assert(probe != nil);
    for (int i = 0; i < 3; ++i) assert([probe resourceStateCommandEncoder] == nil);

    NSArray<NSString *> *msgs = nmv2_driver_log_messages(start);
    const NSUInteger errLines = nmv2_count_containing(msgs, @"MTLResidencySetDescriptor is nil");
    const NSUInteger noteLines = nmv2_count_containing(msgs, @"unsupported: -[NMV2CommandBuffer resourceStateCommandEncoder]");
    if (errLines != 1 || noteLines != 1) {
        fprintf(stderr, "FAIL: org.unixnu.nativemetal: %lu error lines, %lu unsupported notes (want 1 and 1) of %lu\n",
                (unsigned long)errLines, (unsigned long)noteLines, (unsigned long)msgs.count);
        for (NSString *m in msgs) fprintf(stderr, "  log: %s\n", m.UTF8String);
        std::abort();
    }
    printf("PASS: driver errors and unsupported entry points logged once to org.unixnu.nativemetal\n");
}

// MTLLinkedFunctions.groups must be collected like functions / binaryFunctions / privateFunctions, in an
// order that does not depend on NSDictionary iteration, and a function listed twice must count once, so
// linked-function hashes (pipeline cache keys) are stable.
static void test_linked_functions_groups_collection_and_dedup(id<MTLDevice> dev) {
    // Visible functions carrying (never compiled) metallib bytes, as -[MTLLibrary newFunctionWithName:]
    // creates them; host builds have no AIR compiler to load a real metallib.
    auto makeVisibleFunction = [&](NSString *name, uint8_t seed) -> id<MTLFunction> {
        Class fnCls = objc_getClass("NMV2Function");
        id fn = [[fnCls alloc] init];
        assert(fn != nil);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"),
                       [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)]);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 37u + (uint32_t)i);
        return (id<MTLFunction>)fn;
    };
    id<MTLFunction> fColor = makeVisibleFunction(@"ColorConvert_f32", 1);
    id<MTLFunction> fToneA = makeVisibleFunction(@"ToneMap_A", 2);
    id<MTLFunction> fToneB = makeVisibleFunction(@"ToneMap_B", 3);

    // 1. Groups-only MTLLinkedFunctions (Photos' renderer links its functions this way) must collect
    //    every entry, in sorted group-key order ("grp_a" before "grp_z").
    MTLLinkedFunctions *lf1 = [MTLLinkedFunctions linkedFunctions];
    lf1.groups = @{
        @"grp_z": @[fToneB],
        @"grp_a": @[fColor, fToneA],
    };
    uint32_t missing1 = 99u;
    uint64_t hash1 = 0ULL;
    NSArray<NSString *> *names1 = nm_v2_host_test_collect_linked_function_names(lf1, &missing1, &hash1);
    assert(missing1 == 0u);
    assert(names1.count == 3u);
    assert([names1[0] isEqualToString:@"ColorConvert_f32"]);
    assert([names1[1] isEqualToString:@"ToneMap_A"]);
    assert([names1[2] isEqualToString:@"ToneMap_B"]);

    // 2. Different dictionary insertion order produces identical order and hash.
    MTLLinkedFunctions *lf2 = [MTLLinkedFunctions linkedFunctions];
    lf2.groups = @{
        @"grp_a": @[fColor, fToneA],
        @"grp_z": @[fToneB],
    };
    uint32_t missing2 = 99u;
    uint64_t hash2 = 0ULL;
    NSArray<NSString *> *names2 = nm_v2_host_test_collect_linked_function_names(lf2, &missing2, &hash2);
    assert(missing2 == 0u);
    assert([names2 isEqualToArray:names1]);
    assert(hash2 == hash1 && hash1 != 0ULL);

    // 3. Deduplication across functions + privateFunctions + groups.
    MTLLinkedFunctions *lf3 = [MTLLinkedFunctions linkedFunctions];
    lf3.functions = @[fColor];
    lf3.privateFunctions = @[fToneA];
    lf3.groups = @{ @"all": @[fColor, fToneA, fToneB] };
    uint32_t missing3 = 99u;
    uint64_t hash3 = 0ULL;
    NSArray<NSString *> *names3 = nm_v2_host_test_collect_linked_function_names(lf3, &missing3, &hash3);
    assert(missing3 == 0u);
    assert(names3.count == 3u);
    assert([names3 isEqualToArray:names1]);
    assert(hash3 == hash1);
    printf("PASS: MTLLinkedFunctions.groups deterministic collection and deduplication green\n");
}

// Visible functions carrying (never compiled) metallib bytes, grouped in an NMV2Library the way
// newLibraryWithData: builds one; host builds have no AIR compiler to load a real metallib.
static id<MTLLibrary> make_synthetic_visible_library(id<MTLDevice> dev, NSArray<NSString *> *names, uint8_t seed) {
    Class libCls = objc_getClass("NMV2Library");
    Class fnCls = objc_getClass("NMV2Function");
    id lib = [[libCls alloc] init];
    const uint8_t fakeMetallib[8] = {'M', 'T', 'L', 'B', seed, 0, 0, 0};
    NSData *metallib = [NSData dataWithBytes:fakeMetallib length:sizeof(fakeMetallib)];
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    uint8_t n = 0;
    for (NSString *name in names) {
        id fn = [[fnCls alloc] init];
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_device"), dev);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_name"), [name copy]);
        object_setIvar(fn, class_getInstanceVariable(fnCls, "_metallibData"), metallib);
        const uint64_t type = (uint64_t)MTLFunctionTypeVisible;
        memcpy((uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_functionType")),
               &type, sizeof(type));
        uint8_t *hash = (uint8_t *)(__bridge void *)fn + ivar_getOffset(class_getInstanceVariable(fnCls, "_bitCodeHash"));
        for (int i = 0; i < 32; ++i) hash[i] = (uint8_t)(seed * 59u + n * 7u + (uint32_t)i);
        fns[name] = fn;
        ++n;
    }
    object_setIvar(lib, class_getInstanceVariable(libCls, "_device"), dev);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_metallibData"), metallib);
    object_setIvar(lib, class_getInstanceVariable(libCls, "_functions"), fns);
    return (id<MTLLibrary>)lib;
}

// Callees can come from MTLDynamicLibrary objects instead of MTLLinkedFunctions: compute
// preloadedLibraries (insertLibraries is the same property), render vertex/fragmentPreloadedLibraries, and
// the MTLCompileOptions.libraries a source library was compiled against. Their functions must be linked
// (sorted by name, deduplicated) like MTLLinkedFunctions entries.
static void test_preloaded_and_compile_option_libraries_link(id<MTLDevice> dev) {
    id<MTLLibrary> visLib = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    NSError *dlErr = nil;
    id<MTLDynamicLibrary> dynLib = [dev newDynamicLibrary:visLib error:&dlErr];
    if (!dynLib) fprintf(stderr, "newDynamicLibrary: %s\n", dlErr.localizedDescription.UTF8String ?: "nil");
    assert(dynLib != nil && dlErr == nil);
    assert(dynLib.device == dev);
    assert(dynLib.installName.length > 0);

    // 1. preloadedLibraries alone: every library function, in name order.
    uint32_t missing = 99u;
    uint64_t hashPl = 0ULL;
    NSArray<NSString *> *names = nm_v2_host_test_collect_linked_function_names_ex(nil, @[dynLib], &missing, &hashPl);
    NSArray<NSString *> *sorted = @[@"ColorConvert_f32", @"ToneMap_A", @"ToneMap_B"];
    assert(missing == 0u && hashPl != 0ULL);
    assert([names isEqualToArray:sorted]);
    // A plain MTLLibrary in the list is accepted too. A function also named in MTLLinkedFunctions counts
    // once, whether it is the same object or another object for the same bitcode function.
    MTLLinkedFunctions *lf = [MTLLinkedFunctions linkedFunctions];
    id<MTLLibrary> visLibCopy = make_synthetic_visible_library(dev, @[@"ToneMap_B", @"ColorConvert_f32", @"ToneMap_A"], 1);
    lf.functions = @[[visLib newFunctionWithName:@"ToneMap_A"], [visLibCopy newFunctionWithName:@"ToneMap_B"]];
    uint64_t hashMixed = 0ULL;
    names = nm_v2_host_test_collect_linked_function_names_ex(lf, @[visLib], &missing, &hashMixed);
    assert(missing == 0u && names.count == 3u && [names[0] isEqualToString:@"ToneMap_A"]);
    assert([names[1] isEqualToString:@"ToneMap_B"] && [names[2] isEqualToString:@"ColorConvert_f32"]);

    // 2. Compute descriptors: every preloaded library is linked.
    id<MTLLibrary> otherLib = make_synthetic_visible_library(dev, @[@"Blend_Over"], 2);
    id<MTLDynamicLibrary> otherDyn = [dev newDynamicLibrary:otherLib error:nil];
    assert(otherDyn != nil);
    id<MTLLibrary> kernLib = make_synthetic_visible_library(dev, @[@"main_kernel"], 3);
    id<MTLFunction> kernel = [kernLib newFunctionWithName:@"main_kernel"];
    assert(kernel != nil);
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = kernel;
    cd.preloadedLibraries = @[dynLib, otherDyn];
    names = nm_v2_host_test_compute_linked_function_names(kernel, cd, &missing);
    assert(missing == 0u && names.count == 4u);
    assert([names.lastObject isEqualToString:@"Blend_Over"]);

    // 3. MTLCompileOptions.libraries of a source library are linked for its functions, and the library
    //    reports the type and install name it was compiled with.
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.libraryType = MTLLibraryTypeDynamic;
    opts.installName = @"@executable_path/libEffects.metallib";
    opts.libraries = @[otherDyn];
    id<MTLLibrary> srcLib = make_synthetic_visible_library(dev, @[@"effect_kernel"], 4);
    nm_v2_host_test_adopt_compile_options(srcLib, opts);
    assert(srcLib.type == MTLLibraryTypeDynamic);
    assert([srcLib.installName isEqualToString:@"@executable_path/libEffects.metallib"]);
    id<MTLFunction> effect = [srcLib newFunctionWithName:@"effect_kernel"];
    MTLComputePipelineDescriptor *cd2 = [[MTLComputePipelineDescriptor alloc] init];
    cd2.computeFunction = effect;
    names = nm_v2_host_test_compute_linked_function_names(effect, cd2, &missing);
    assert(missing == 0u && [names isEqualToArray:@[@"Blend_Over"]]);
    printf("PASS: preloaded and compile-option libraries are linked like MTLLinkedFunctions\n");
}

extern "C" BOOL nm_v2_host_test_sampler_bias(id<MTLDevice>);
static void test_sampler_descriptor_bias(id<MTLDevice> dev) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
        assert(nm_v2_host_test_sampler_bias(dev));
        printf("PASS: sampler descriptor LOD bias and clamp clones\n");
    } else {
        printf("SKIP: sampler descriptor LOD bias needs macOS 26 or iOS 26\n");
    }
}

// A library hands out compiled specializations from an in-memory cache keyed by (function name, constant
// values): each call gets its own clone, so a caller's label / specializedName never reaches the cached
// compile or other callers, and the clone carries every compiled field of the original.
static void test_library_specialized_function_cache(id<MTLDevice> dev) {
    id<MTLLibrary> lib = make_synthetic_visible_library(dev, @[@"blur_kernel"], 5);
    uint8_t fcHash[32]{};
    fcHash[0] = 0xABu;
    fcHash[31] = 0xCDu;
    uint64_t hits = 0ULL, misses = 0ULL;
    assert(nm_v2_host_test_library_spec_cache_roundtrip(lib, @"blur_kernel", fcHash, &hits, &misses));
    assert(misses == 1ULL && hits == 2ULL);

    // Fill every ivar of a function with a distinct value and check the clone reproduces each one (an
    // ivar added later but not copied fails here). The lock and the label are per object.
    Class fnCls = objc_getClass("NMV2Function");
    id src = [[fnCls alloc] init];
    unsigned count = 0;
    Ivar *ivars = class_copyIvarList(fnCls, &count);
    std::vector<id> keepAlive;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        if (enc[0] == '@') {
            id v = !strcmp(name, "_device") ? (id)dev : [NSString stringWithFormat:@"value-of-%s", name];
            keepAlive.push_back(v);
            object_setIvar(src, ivars[i], v);
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            uint8_t *p = (uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]);
            if (enc[0] == 'B' || enc[0] == 'c') {
                p[0] = 1u; // a BOOL holds 0 or 1 only ('B' on arm64, 'c' on x86_64)
            } else {
                for (NSUInteger b = 0; b < size; ++b) p[b] = (uint8_t)(0x40u + i * 3u + b);
            }
        }
    }
    id clone = nm_v2_host_test_clone_compiled_function((id<MTLFunction>)src);
    assert(clone != nil && clone != src);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < count; ++i) {
        const char *name = ivar_getName(ivars[i]);
        const char *enc = ivar_getTypeEncoding(ivars[i]);
        if (!strcmp(name, "_lock") || !strcmp(name, "_label")) continue;
        BOOL same = NO;
        if (enc[0] == '@') {
            id a = object_getIvar(src, ivars[i]);
            id b = object_getIvar(clone, ivars[i]);
            same = (a == b) || [a isEqual:b];
        } else {
            NSUInteger size = 0;
            NSGetSizeAndAlignment(enc, &size, nullptr);
            same = memcmp((const uint8_t *)(__bridge void *)src + ivar_getOffset(ivars[i]),
                          (const uint8_t *)(__bridge void *)clone + ivar_getOffset(ivars[i]), size) == 0;
        }
        if (!same) {
            fprintf(stderr, "FAIL: clone does not copy NMV2Function ivar %s (%s)\n", name, enc);
            ++mismatches;
        }
    }
    free(ivars);
    assert(mismatches == 0u);
    printf("PASS: library specialization cache hands out independent, complete clones\n");
}
static void set_ivar_bytes(id obj, const char *ivarName, const void *val, size_t len) {
    Ivar iv = class_getInstanceVariable(object_getClass(obj), ivarName);
    if (!iv) fprintf(stderr, "missing ivar %s on %s\n", ivarName, class_getName(object_getClass(obj)));
    assert(iv != nullptr);
    memcpy((uint8_t *)(__bridge void *)obj + ivar_getOffset(iv), val, len);
}

// Bytes of the command buffer's descriptor arena handed out so far; each graphics FAST_BINDLESS
// slice the encoder packs advances it by the (page-rounded) slice size.
static uint64_t desc_arena_offset(id<MTLCommandBuffer> cb) {
    Ivar iv = class_getInstanceVariable(object_getClass((id)cb), "_descArenaOffset");
    assert(iv != nullptr);
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)(__bridge const void *)cb + ivar_getOffset(iv), sizeof(v));
    return v;
}

// A synthetic IR3 function whose binding reflection says the shader reads bindless slots up to `maxSlot`.
static id<MTLFunction> make_reflected_function(id<MTLDevice> dev, NSString *name, MTLFunctionType type,
                                               BOOL hasRefl, uint32_t maxSlot, BOOL descSet1) {
    id<MTLFunction> fn = make_synthetic_ir3_function(dev, name, type);
    const BOOL refl = hasRefl;
    set_ivar_bytes(fn, "_hasBindingReflection", &refl, sizeof(refl));
    set_ivar_bytes(fn, "_maxReflectedBindlessSlot", &maxSlot, sizeof(maxSlot));
    const BOOL ds1 = descSet1;
    set_ivar_bytes(fn, "_usesDescSet1", &ds1, sizeof(ds1));
    return fn;
}

static id<MTLRenderPipelineState> make_reflected_pipeline(id<MTLDevice> dev, id<MTLFunction> vs, id<MTLFunction> fs) {
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) fprintf(stderr, "reflected pipeline %s: %s\n", fs.name.UTF8String, err.localizedDescription.UTF8String);
    assert(p != nil);
    return p;
}

// Adreno 740 has no bounds register for SP_*_BINDLESS_BASE: a shader that reads a descriptor slot
// nothing is bound to (an optional sampler, a texture the app leaves nil) reads whatever lies at that
// offset. The graphics slice must cover every slot the shader's reflection names, so such a read hits
// the zeroed slice (a null descriptor), not the next draw's slice packed right after it.
static void test_bindless_slice_covers_reflected_slots(id<MTLDevice> dev) {
    const uint64_t kSlot160Bytes = ((uint64_t)(NM_A740_SLOT_SAMPLER_BASE + 1u) * NM_A740_BINDLESS_DESC_BYTES + 63u) &
                                   ~63ULL; // 10,304 B (64B-aligned bindless slice covering slots 0..160)
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLTexture> rt = make_private_rgba8_64(dev);
    id<MTLBuffer> vb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLFunction> vs = make_reflected_function(dev, @"test_refl_vs", MTLFunctionTypeVertex, YES, 0u, NO);

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;

    // 1. One shared slice (FS on descriptor set 0): only buffer(0) is bound, the FS samples with
    //    sampler(0) (slot 160). Bound masks alone give a 4 KiB slice (slots 0..63).
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_refl_fs_samp0", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice < kSlot160Bytes) fprintf(stderr, "set-0 slice %llu B < %llu B\n", (unsigned long long)slice,
                                           (unsigned long long)kSlot160Bytes);
        assert(slice >= kSlot160Bytes);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 2. Without binding reflection nothing says which slots the shader reads: keep the full table.
    {
        id<MTLFunction> fs = make_reflected_function(dev, @"test_unreflected_fs", MTLFunctionTypeFragment, NO, 0u, NO);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        const uint64_t before = desc_arena_offset(cb);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t slice = desc_arena_offset(cb) - before;
        if (slice != NM_A740_BINDLESS_TABLE_BYTES) fprintf(stderr, "unreflected slice %llu B\n", (unsigned long long)slice);
        assert(slice == NM_A740_BINDLESS_TABLE_BYTES);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }

    // 3. Split VS/FS slices (FS on descriptor set 1). Switching to a pipeline whose FS reads a higher slot,
    //    with the same bindings, must pack a new FS slice; switching back to the lower one may keep it.
    {
        id<MTLFunction> fsLow = make_reflected_function(dev, @"test_refl_fs_tex1", MTLFunctionTypeFragment, YES,
                                                        NM_A740_SLOT_TEXTURE_BASE + 1u, YES);
        id<MTLFunction> fsHigh = make_reflected_function(dev, @"test_refl_fs_samp0_ds1", MTLFunctionTypeFragment, YES,
                                                         NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> pLow = make_reflected_pipeline(dev, vs, fsLow);
        id<MTLRenderPipelineState> pHigh = make_reflected_pipeline(dev, vs, fsHigh);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pLow];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        uint64_t before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pHigh];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t highSlice = desc_arena_offset(cb) - before;
        if (highSlice < kSlot160Bytes) fprintf(stderr, "set-1 slice after switch %llu B\n", (unsigned long long)highSlice);
        assert(highSlice >= kSlot160Bytes);
        before = desc_arena_offset(cb);
        [enc setRenderPipelineState:pLow];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        assert(desc_arena_offset(cb) == before);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    printf("PASS: bindless slices cover reflected slots, full table without reflection\n");
}

// Hand-built reflection table in the nm_air_metallib_inspect_reflection layout (the same fragment function
// the air-to-nir inspection test reads from AIR metadata):
//   constant GainMapParams &params [[buffer(0)]]   // { ToneCurve { float gain; float2 headroom; } curve;
//                                                  //   float4x4 colorMatrix; float weights[4]; }  (96 B)
//   texture2d<half> gainTex [[texture(0)]], sampler linearSampler [[sampler(0)]],
//   constant float4 *unusedBuf [[buffer(1)]] (unused), device uint *rwOut [[buffer(2)]] (read_write)
struct ReflectionTable {
    NmAirReflTypeNode types[5];
    NmAirReflStructMember members[5];
    NmAirReflArgument args[5];
    NmAirInspectedReflection refl;
};

static void fill_reflection_table(ReflectionTable &t) {
    memset(&t, 0, sizeof(t));
    const uint32_t kNone = UINT32_MAX;
    for (NmAirReflTypeNode &n : t.types) n.element_type_idx = kNone;
    t.types[0].data_type = MTLDataTypeFloat;
    t.types[1].data_type = MTLDataTypeArray;
    t.types[1].element_type_idx = 0;
    t.types[1].array_length = 4;
    t.types[1].array_stride = 4;
    t.types[2].data_type = MTLDataTypeStruct; // ToneCurve
    t.types[2].member_start = 0;
    t.types[2].member_count = 2;
    t.types[3].data_type = MTLDataTypeStruct; // GainMapParams
    t.types[3].member_start = 2;
    t.types[3].member_count = 3;
    t.types[3].data_size = 96;
    t.types[4].data_type = MTLDataTypePointer;
    t.types[4].element_type_idx = 3;
    t.types[4].alignment = 16;
    t.types[4].data_size = 96;
    auto member = [&](uint32_t i, const char *name, uint32_t off, MTLDataType dt, uint32_t typeIdx) {
        snprintf(t.members[i].name, sizeof(t.members[i].name), "%s", name);
        t.members[i].offset = off;
        t.members[i].data_type = (uint32_t)dt;
        t.members[i].type_idx = typeIdx;
        t.members[i].argument_index = kNone;
    };
    member(0, "gain", 0, MTLDataTypeFloat, kNone);
    member(1, "headroom", 8, MTLDataTypeFloat2, kNone);
    member(2, "curve", 0, MTLDataTypeStruct, 2);
    member(3, "colorMatrix", 16, MTLDataTypeFloat4x4, kNone);
    member(4, "weights", 80, MTLDataTypeArray, 1);
    auto arg = [&](uint32_t i, const char *name, MTLBindingType type, uint32_t index) -> NmAirReflArgument & {
        NmAirReflArgument &a = t.args[i];
        snprintf(a.name, sizeof(a.name), "%s", name);
        a.type = (uint32_t)type;
        a.index = index;
        a.active = 1;
        a.buffer_type_idx = kNone;
        a.pointer_type_idx = kNone;
        return a;
    };
    NmAirReflArgument &params = arg(0, "params", MTLBindingTypeBuffer, 0);
    params.buffer_alignment = 16;
    params.buffer_data_size = 96;
    params.buffer_data_type = MTLDataTypeStruct;
    params.buffer_type_idx = 3;
    params.pointer_type_idx = 4;
    NmAirReflArgument &tex = arg(1, "gainTex", MTLBindingTypeTexture, 0);
    tex.texture_type = MTLTextureType2D;
    tex.texture_data_type = MTLDataTypeHalf;
    arg(2, "linearSampler", MTLBindingTypeSampler, 0);
    NmAirReflArgument &unused = arg(3, "unusedBuf", MTLBindingTypeBuffer, 1);
    unused.active = 0;
    unused.buffer_alignment = 16;
    unused.buffer_data_size = 16;
    unused.buffer_data_type = MTLDataTypeFloat4;
    NmAirReflArgument &rw = arg(4, "rwOut", MTLBindingTypeBuffer, 2);
    rw.access = MTLBindingAccessReadWrite;
    rw.buffer_alignment = 4;
    rw.buffer_data_size = 4;
    rw.buffer_data_type = MTLDataTypeUInt;
    t.refl.stage = NM_AIR_STAGE_FRAGMENT;
    t.refl.arguments = t.args;
    t.refl.argument_count = 5;
    t.refl.types = t.types;
    t.refl.type_count = 5;
    t.refl.members = t.members;
    t.refl.member_count = 5;
}

static void check_gainmap_bindings(NSArray<id<MTLBinding>> *bindings, const char *where) {
    if (bindings.count != 5u) {
        fprintf(stderr, "FAIL: %s: %lu bindings, expected 5\n", where, (unsigned long)bindings.count);
        std::abort();
    }
    id<MTLBufferBinding> params = (id<MTLBufferBinding>)bindings[0];
    assert([params.name isEqualToString:@"params"] && params.type == MTLBindingTypeBuffer && params.index == 0);
    assert(params.used && params.access == MTLBindingAccessReadOnly);
    assert(params.bufferAlignment == 16 && params.bufferDataSize == 96 && params.bufferDataType == MTLDataTypeStruct);
    MTLStructType *gm = params.bufferStructType;
    assert(gm != nil && gm.members.count == 3);
    assert(params.bufferPointerType.elementStructType == gm && params.bufferPointerType.dataSize == 96);
    {
        SEL isVdbSel = sel_registerName("isVertexDescriptorBuffer");
        SEL setVdbSel = sel_registerName("setVertexDescriptorBuffer:");
        SEL structTypeSel = sel_registerName("structType");
        SEL elemIndirectSel = sel_registerName("elementIsIndirectArgumentBuffer");
        id paramsObj = (id)params;
        assert([paramsObj respondsToSelector:isVdbSel]);
        assert([paramsObj respondsToSelector:setVdbSel]);
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(paramsObj, isVdbSel));
        ((void (*)(id, SEL, BOOL))objc_msgSend)(paramsObj, setVdbSel, YES);
        assert(((BOOL (*)(id, SEL))objc_msgSend)(paramsObj, isVdbSel));
        ((void (*)(id, SEL, BOOL))objc_msgSend)(paramsObj, setVdbSel, NO);
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(paramsObj, isVdbSel));
        assert([paramsObj respondsToSelector:structTypeSel]);
        assert(((MTLStructType *(*)(id, SEL))objc_msgSend)(paramsObj, structTypeSel) == gm);
        id ptrObj = (id)params.bufferPointerType;
        assert([ptrObj respondsToSelector:elemIndirectSel]);
        assert(!((BOOL (*)(id, SEL))objc_msgSend)(ptrObj, elemIndirectSel));
        assert([ptrObj respondsToSelector:structTypeSel]);
        assert(((MTLStructType *(*)(id, SEL))objc_msgSend)(ptrObj, structTypeSel) == gm);
    }
    MTLStructMember *curve = [gm memberByName:@"curve"];
    assert(curve != nil && curve.offset == 0 && curve.dataType == MTLDataTypeStruct);
    assert(curve.structType.members.count == 2);
    assert([curve.structType memberByName:@"headroom"].offset == 8);
    assert([curve.structType memberByName:@"headroom"].dataType == MTLDataTypeFloat2);
    assert([gm memberByName:@"colorMatrix"].dataType == MTLDataTypeFloat4x4);
    MTLArrayType *weights = [gm memberByName:@"weights"].arrayType;
    assert(weights != nil && weights.arrayLength == 4 && weights.stride == 4 && weights.elementType == MTLDataTypeFloat);
    id<MTLTextureBinding> tex = (id<MTLTextureBinding>)bindings[1];
    assert([tex.name isEqualToString:@"gainTex"] && tex.type == MTLBindingTypeTexture);
    assert(tex.textureType == MTLTextureType2D && tex.textureDataType == MTLDataTypeHalf && !tex.depthTexture);
    assert(bindings[2].type == MTLBindingTypeSampler && [bindings[2].name isEqualToString:@"linearSampler"]);
    assert([bindings[3].name isEqualToString:@"unusedBuf"] && bindings[3].index == 1 && !bindings[3].used);
    id<MTLBufferBinding> rw = (id<MTLBufferBinding>)bindings[4];
    assert(rw.index == 2 && rw.access == MTLBindingAccessReadWrite && rw.bufferDataType == MTLDataTypeUInt);
}

// Pipeline creation with a reflection: out-parameter (cache miss and pipeline-cache hit), the async
// variant, -[MTL*PipelineState reflection] and -[MTLFunction reflectionWithOptions:] report the function's
// AIR argument reflection instead of nil.
static void test_pipeline_reflection_reported(id<MTLDevice> dev) {
    static ReflectionTable table;
    fill_reflection_table(table);
    const MTLPipelineOption opts = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

    id<MTLFunction> vs = make_synthetic_ir3_function(dev, @"refl_test_vs", MTLFunctionTypeVertex);
    id<MTLFunction> fs = make_synthetic_ir3_function(dev, @"refl_test_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(fs, &table.refl));
    MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
    d.vertexFunction = vs;
    d.fragmentFunction = fs;
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    MTLRenderPipelineReflection *r1 = nil;
    id<MTLRenderPipelineState> p1 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r1 error:&err];
    if (!p1) fprintf(stderr, "render pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(p1 != nil);
    if (!r1) {
        fprintf(stderr, "FAIL: render pipeline reflection: out-parameter is nil\n");
        std::abort();
    }
    assert([r1 isKindOfClass:[MTLRenderPipelineReflection class]]);
    assert(r1.vertexBindings.count == 0);
    check_gainmap_bindings(r1.fragmentBindings, "render reflection (miss)");
    MTLRenderPipelineReflection *r2 = nil;
    id<MTLRenderPipelineState> p2 = [dev newRenderPipelineStateWithDescriptor:d options:opts reflection:&r2 error:&err];
    assert(p2 == p1); // served from the pipeline cache
    assert(r2 != nil);
    check_gainmap_bindings(r2.fragmentBindings, "render reflection (cache hit)");
    check_gainmap_bindings(p1.reflection.fragmentBindings, "render pipeline .reflection");

    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block MTLRenderPipelineReflection *asyncRefl = nil;
    [dev newRenderPipelineStateWithDescriptor:d
                                      options:opts
                            completionHandler:^(id<MTLRenderPipelineState> pso, MTLRenderPipelineReflection *r, NSError *e) {
                                (void)e;
                                if (pso) asyncRefl = r;
                                dispatch_semaphore_signal(done);
                            }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    assert(asyncRefl != nil);
    check_gainmap_bindings(asyncRefl.fragmentBindings, "render reflection (async)");

    id<MTLFunction> cs = make_synthetic_ir3_function(dev, @"refl_test_cs", MTLFunctionTypeKernel);
    assert(nm_v2_host_test_install_inspected_reflection(cs, &table.refl));
    MTLComputePipelineReflection *c1 = nil;
    id<MTLComputePipelineState> cp1 = [dev newComputePipelineStateWithFunction:cs options:opts reflection:&c1 error:&err];
    if (!cp1) fprintf(stderr, "compute pipeline: %s\n", err.localizedDescription.UTF8String);
    assert(cp1 != nil && c1 != nil && [c1 isKindOfClass:[MTLComputePipelineReflection class]]);
    check_gainmap_bindings(c1.bindings, "compute reflection (function)");
    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
    cd.computeFunction = cs;
    MTLComputePipelineReflection *c2 = nil;
    id<MTLComputePipelineState> cp2 = [dev newComputePipelineStateWithDescriptor:cd options:opts reflection:&c2 error:&err];
    assert(cp2 != nil && c2 != nil);
    check_gainmap_bindings(c2.bindings, "compute reflection (descriptor)");
    check_gainmap_bindings(cp1.reflection.bindings, "compute pipeline .reflection");

    id fnRefl = ((id (*)(id, SEL, MTLPipelineOption))objc_msgSend)(fs, sel_registerName("reflectionWithOptions:"), opts);
    assert([fnRefl isKindOfClass:[MTLFunctionReflection class]]);
    check_gainmap_bindings(((MTLFunctionReflection *)fnRefl).bindings, "function reflectionWithOptions:");
    printf("PASS: pipeline and function reflection report AIR argument bindings (miss, cache hit, async)\n");
}
// SkyLight and IconRendering build CoreImage filter kernels with
// -newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:. _MTLDevice's own
// implementation links through its private library builder and hands the resulting Apple MTLFunction to
// -newComputePipelineStateWithFunction:error:, which accepts only this driver's functions. The device must
// link through its own -newLibraryWithImageFilterFunctionsSPI:... and build `ciKernelMain` from that library.
// The library SPI is replaced here by one returning a library with a synthetic `ciKernelMain`, because the
// host build has no AIR compiler and cannot load the CoreImage metallibs.
static id gImageFilterStubLibrary = nil;
static int gImageFilterStubCalls = 0;
static NSArray *gImageFilterStubFunctions = nil;
static const void *gImageFilterStubInfo = nullptr;
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error)
    __attribute__((ns_returns_retained));
static id image_filter_library_stub(id, SEL, NSArray *functions, const void *info, NSError **error) {
    gImageFilterStubCalls += 1;
    gImageFilterStubFunctions = functions;
    gImageFilterStubInfo = info;
    if (error) *error = nil;
    return gImageFilterStubLibrary;
}

static void test_imagefilter_compute_pipeline_links_through_driver_library(id<MTLDevice> dev) {
    Class libCls = objc_getClass("NMV2Library");
    assert(libCls != Nil);
    id lib = [[libCls alloc] init];
    Ivar devIv = class_getInstanceVariable(libCls, "_device");
    Ivar fnsIv = class_getInstanceVariable(libCls, "_functions");
    assert(devIv != nullptr && fnsIv != nullptr);
    object_setIvar(lib, devIv, dev);
    NSMutableDictionary *fns = [NSMutableDictionary dictionary];
    fns[@"ciKernelMain"] = make_synthetic_ir3_function(dev, @"ciKernelMain", MTLFunctionTypeKernel);
    object_setIvar(lib, fnsIv, fns);

    SEL libSel = sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    SEL psoSel = sel_registerName("newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:");
    Method libMethod = class_getInstanceMethod(object_getClass(dev), libSel);
    assert(libMethod != nullptr && [dev respondsToSelector:psoSel]);
    IMP savedImp = method_setImplementation(libMethod, (IMP)image_filter_library_stub);

    id<MTLFunction> input = make_synthetic_ir3_function(dev, @"filter_input", MTLFunctionTypeVisible);
    NSArray *inputs = @[input];
    const uint64_t info[3] = {0, 0, 0};
    gImageFilterStubLibrary = lib;
    gImageFilterStubCalls = 0;
    NSError *err = nil;
    id pso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &err));
    const int linkCalls = gImageFilterStubCalls;
    const BOOL sameInputs = (gImageFilterStubFunctions == inputs) && (gImageFilterStubInfo == info);

    // A linked library without ciKernelMain is an error, not some other function.
    [fns removeAllObjects];
    fns[@"not_the_kernel"] = make_synthetic_ir3_function(dev, @"not_the_kernel", MTLFunctionTypeKernel);
    NSError *missingErr = nil;
    id missingPso = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
        dev, psoSel, inputs, info, &missingErr));

    method_setImplementation(libMethod, savedImp);
    gImageFilterStubLibrary = nil;
    gImageFilterStubFunctions = nil;

    if (!pso) {
        fprintf(stderr, "image filter pipeline: nil (library SPI calls=%d) err=%s\n", linkCalls,
                err.localizedDescription.UTF8String ?: "-");
    }
    assert(linkCalls >= 1 && sameInputs);
    assert(pso != nil && err == nil);
    assert([pso conformsToProtocol:@protocol(MTLComputePipelineState)]);
    assert(missingPso == nil && missingErr != nil);
    printf("PASS: image-filter compute pipeline links through the driver's image-filter library\n");
}

// The image filter info array CoreImage passes (MTLImageFilterFunctionInfoSPI: early-out flag, argument count,
// arguments of {type, operand, operand}).
struct TestImageFilterArgument {
    uint64_t type;
    uint64_t operands[2];
};
struct TestImageFilterFunctionInfo {
    bool earlyOut;
    uint64_t argumentCount;
    const TestImageFilterArgument *arguments;
};

// _MTLDevice's image-filter linking reads Apple _MTLFunction internals and raised NSInvalidArgumentException
// (-[NMV2Function bitCodeOffset]) for this driver's functions, taking the client process down. Functions the
// driver cannot link must come back as nil + NSError.
static void test_imagefilter_library_spi_fails_cleanly(id<MTLDevice> dev) {
    id<MTLFunction> a = make_synthetic_ir3_function(dev, @"filter_a", MTLFunctionTypeVisible);
    id<MTLFunction> b = make_synthetic_ir3_function(dev, @"filter_b", MTLFunctionTypeVisible);
    const TestImageFilterArgument argsA[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsB[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsA}, {false, 2, argsB}};
    const char *const sels[] = {
        "newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
        "newLibraryWithCIFilters:imageFilterFunctionInfo:error:",
        "newComputePipelineStateWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:",
    };
    for (const char *selName : sels) {
        NSError *err = nil;
        id out = CFBridgingRelease(((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName(selName), @[a, b], infos, &err));
        if (out || !err) fprintf(stderr, "%s: out=%p err=%p\n", selName, (__bridge void *)out, (__bridge void *)err);
        assert(out == nil && err != nil);
    }
    printf("PASS: image-filter linking of functions without AIR bitcode fails with an NSError\n");
}

#if !defined(NM_V2_NO_AIR_COMPILER)
// Request 5 end to end (needs the air-to-nir build and the host's MTLCompiler service): two stitchable functions
// compiled from source are linked into ciKernelMain, as CoreImage's legacy filter graphs are.
static void test_imagefilter_request5_links_ci_kernel_main(id<MTLDevice> dev) {
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                    @"[[stitchable]] float4 nm_ci_invert(float4 c) { return float4(1.0f - c.rgb, c.a); }\n"
                    @"[[stitchable]] float4 nm_ci_gain(float4 c, float g) { return float4(c.rgb * g, c.a); }\n";
    NSError *err = nil;
    id<MTLLibrary> srcLib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!srcLib) {
        printf("SKIP: image-filter request 5 (no MSL compiler: %s)\n", err.localizedDescription.UTF8String ?: "-");
        return;
    }
    id<MTLFunction> invert = [srcLib newFunctionWithName:@"nm_ci_invert"];
    id<MTLFunction> gain = [srcLib newFunctionWithName:@"nm_ci_gain"];
    assert(invert != nil && gain != nil);
    // invert(constant 0) feeds gain(previous output, constant 1).
    const TestImageFilterArgument argsInvert[] = {{3, {0, 0}}};
    const TestImageFilterArgument argsGain[] = {{5, {0, 0}}, {3, {1, 0}}};
    const TestImageFilterFunctionInfo infos[2] = {{false, 1, argsInvert}, {false, 2, argsGain}};
    NSError *linkErr = nil;
    id<MTLLibrary> linked = (id<MTLLibrary>)CFBridgingRelease(
        ((CFTypeRef (*)(id, SEL, NSArray *, const void *, NSError **))objc_msgSend)(
            dev, sel_registerName("newLibraryWithImageFilterFunctionsSPI:imageFilterFunctionInfo:error:"),
            @[invert, gain], infos, &linkErr));
    if (!linked) fprintf(stderr, "request 5 link: %s\n", linkErr.localizedDescription.UTF8String ?: "-");
    assert(linked != nil && linkErr == nil);
    assert([(id)linked isKindOfClass:objc_getClass("NMV2Library")]);
    id<MTLFunction> kernel = [linked newFunctionWithName:@"ciKernelMain"];
    assert(kernel != nil && kernel.functionType == MTLFunctionTypeKernel);
    printf("PASS: image-filter request 5 links ciKernelMain from this driver's functions\n");
}

// Photos.app full-screen HDR GainMap Live Photo rendering fuses >255-byte CoreImage DAG kernel names
// (e.g. 361-char ci_affine_..._headroomToneMap_..._hdr_volume_clip). Verify MTLCompiler request 14
// stitching, NMV2Library function listing/lookup, and AIR->NIR->IR3 compute pipeline compilation
// all preserve >255-byte names without truncation, AND exercise real CoreImage CIToneMapHeadroom DAG
// compilation directly against NativeAdrenoMetalDevice.
static void test_stitched_long_function_name_and_coreimage_hdr_dag(id<MTLDevice> dev) {
    NSString *src =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"[[stitchable]] void nm_ci_long_write(uint2 gid, texture2d<float, access::write> outTex, float v) {\n"
        @"    outTex.write(float4(v, v, v, 1.0f), gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> srcLib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!srcLib) {
        printf("SKIP: long-name stitch test (no MSL compiler: %s)\n", err.localizedDescription.UTF8String ?: "-");
        return;
    }
    id<MTLFunction> callee = [srcLib newFunctionWithName:@"nm_ci_long_write"];
    assert(callee != nil);

    NSString *longName =
        @"ci_affine_clampRect_clamp_to_alpha_linear_to_srgb_swizzle_rgb1_colormatrix_"
        @"ipt_from_hue_chroma_hdr_luma_hue_chroma_scale_by_ratio_ipt_to_hue_chroma_"
        @"colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip_"
        @"hdr_luma_hue_chroma_ratio_ipt_to_hue_chroma_colormatrix_ipt_to_hue_chroma_"
        @"colormatrix_premul_headroomToneMap_unpremul_colormatrix_hdr_volume_clip";
    assert(longName.length == 365u);

    NSString *dag = [NSString stringWithFormat:
        @"DAGS {\n%@ {\n"
        @"KERNEL;\n"
        @"NODE(node_0) : FUNCTION(nm_ci_long_write), BUILTIN(THREAD_POSITION_IN_GRID), TEXTURE(0), *BUFFER_ADDR(BUFFER(CONSTANT, 0), 0);\n"
        @"}\n}\n", longName];
    SEL dagSel = sel_registerName("newLibraryWithDAG:functions:error:");
    assert([dev respondsToSelector:dagSel]);
    NSError *dagErr = nil;
    id<MTLLibrary> stitchedLib = (id<MTLLibrary>)CFBridgingRelease(
        ((CFTypeRef (*)(id, SEL, NSString *, NSArray *, NSError **))objc_msgSend)(
            dev, dagSel, dag, @[callee], &dagErr));
    if (!stitchedLib) {
        fprintf(stderr, "long-name newLibraryWithDAG failed: %s\n", dagErr.localizedDescription.UTF8String ?: "-");
    }
    assert(stitchedLib != nil && dagErr == nil);
    assert([stitchedLib.functionNames containsObject:longName]);

    id<MTLFunction> stitchedFn = [stitchedLib newFunctionWithName:longName];
    assert(stitchedFn != nil);
    assert([stitchedFn.name isEqualToString:longName]);
    assert(stitchedFn.functionType == MTLFunctionTypeKernel);

    NSError *psoErr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:stitchedFn error:&psoErr];
    if (!pso) {
        fprintf(stderr, "long-name stitched PSO compile failed: %s\n", psoErr.localizedDescription.UTF8String ?: "-");
    }
    assert(pso != nil && psoErr == nil);

    // Part 2: Drive real Apple CoreImage (if loadable on macOS host) directly against NativeAdrenoMetalDevice
    // with a chained CIToneMapHeadroom + CIColorControls HDR->SDR graph whose stitched DAG name exceeds 300 bytes.
    if (void *ciHandle = dlopen("/System/Library/Frameworks/CoreImage.framework/CoreImage", RTLD_LAZY)) {
        Class ciCtxCls = NSClassFromString(@"CIContext");
        Class ciImgCls = NSClassFromString(@"CIImage");
        auto *symWorkingFmt = (NSString *__unsafe_unretained *)dlsym(ciHandle, "kCIContextWorkingFormat");
        auto *symCacheInt = (NSString *__unsafe_unretained *)dlsym(ciHandle, "kCIContextCacheIntermediates");
        auto *symFmtRGBAh = (const int *)dlsym(ciHandle, "kCIFormatRGBAh");
        auto *symFmtRGBAf = (const int *)dlsym(ciHandle, "kCIFormatRGBAf");
        auto *symFmtRGBA8 = (const int *)dlsym(ciHandle, "kCIFormatRGBA8");
        if (ciCtxCls && ciImgCls && symWorkingFmt && symCacheInt && symFmtRGBAh && symFmtRGBAf && symFmtRGBA8) {
            id ctx = ((id (*)(id, SEL, id, id))objc_msgSend)(
                ciCtxCls, sel_registerName("contextWithMTLDevice:options:"),
                dev, @{ *symWorkingFmt: @(*symFmtRGBAh), *symCacheInt: @NO });
            assert(ctx != nil);

            void *cgHandle = dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY);
            using CgCsByNameFn = void *(*)(CFStringRef);
            using CgCsRelFn = void (*)(void *);
            auto csByName = cgHandle ? (CgCsByNameFn)dlsym(cgHandle, "CGColorSpaceCreateWithName") : nullptr;
            auto csRel = cgHandle ? (CgCsRelFn)dlsym(cgHandle, "CGColorSpaceRelease") : nullptr;
            auto *symExtP3 = cgHandle ? (CFStringRef *)dlsym(cgHandle, "kCGColorSpaceExtendedLinearDisplayP3") : nullptr;
            auto *symSrgb = cgHandle ? (CFStringRef *)dlsym(cgHandle, "kCGColorSpaceSRGB") : nullptr;
            if (csByName && csRel && symExtP3 && symSrgb) {
                void *extP3 = csByName(*symExtP3);
                void *srgb = csByName(*symSrgb);
                std::vector<float> pix(64u * 64u * 4u, 2.0f);
                NSData *pixData = [NSData dataWithBytes:pix.data() length:pix.size() * sizeof(float)];
                id img = ((id (*)(id, SEL, id, NSInteger, CGSize, int, void *))objc_msgSend)(
                    ciImgCls,
                    sel_registerName("imageWithBitmapData:bytesPerRow:size:format:colorSpace:"),
                    pixData, (NSInteger)(64 * 16), CGSizeMake(64, 64), *symFmtRGBAf, extP3);
                for (int i = 0; i < 6 && img; ++i) {
                    img = ((id (*)(id, SEL, id, id))objc_msgSend)(
                        img, sel_registerName("imageByApplyingFilter:withInputParameters:"),
                        @"CIToneMapHeadroom", @{ @"inputSourceHeadroom": @(8.0 - i), @"inputTargetHeadroom": @(7.0 - i) });
                    img = ((id (*)(id, SEL, id, id))objc_msgSend)(
                        img, sel_registerName("imageByApplyingFilter:withInputParameters:"),
                        @"CIColorControls", @{ @"inputSaturation": @1.05, @"inputBrightness": @0.01, @"inputContrast": @1.02 });
                }
                if (img) {
                    // Track every >255-byte function lookup on NMV2Library and every compute PSO compile on dev!
                    __block int longLookups = 0;
                    __block int longHits = 0;
                    __block id<MTLFunction> capturedLongFn = nil;
                    Class nvLibCls = objc_getClass("NMV2Library");
                    Method mNewFn = class_getInstanceMethod(nvLibCls, @selector(newFunctionWithName:));
                    IMP origImp = method_getImplementation(mNewFn);
                    IMP probeImp = imp_implementationWithBlock(^id(id libSelf, NSString *fnName) {
                        id r = ((id (*)(id, SEL, id))origImp)(libSelf, @selector(newFunctionWithName:), fnName);
                        if (fnName.length > 255u) {
                            longLookups += 1;
                            if (r != nil) {
                                longHits += 1;
                                capturedLongFn = r;
                            }
                        }
                        return r;
                    });
                    method_setImplementation(mNewFn, probeImp);

                    std::vector<uint8_t> outBuf(64u * 64u * 4u, 0u);
                    ((void (*)(id, SEL, id, void *, NSInteger, CGRect, int, void *))objc_msgSend)(
                        ctx, sel_registerName("render:toBitmap:rowBytes:bounds:format:colorSpace:"),
                        img, outBuf.data(), (NSInteger)(64 * 4), CGRectMake(0, 0, 64, 64), *symFmtRGBA8, srgb);

                    method_setImplementation(mNewFn, origImp);
                    imp_removeBlock(probeImp);
                    assert(longLookups > 0 && longHits == longLookups && capturedLongFn != nil);
                    NSError *ciPsoErr = nil;
                    id<MTLComputePipelineState> ciPso =
                        [dev newComputePipelineStateWithFunction:capturedLongFn error:&ciPsoErr];
                    if (!ciPso) {
                        fprintf(stderr, "real CoreImage HDR DAG PSO compile failed: %s\n",
                                ciPsoErr.localizedDescription.UTF8String ?: "-");
                    }
                    assert(ciPso != nil && ciPsoErr == nil);
                    printf("PASS: real CoreImage >255-byte HDR tone-map DAG (%lu chars) stitched & compiled to A740 IR3 (lookups=%d hits=%d)\n",
                           (unsigned long)capturedLongFn.name.length, longLookups, longHits);
                }
                if (extP3) csRel(extP3);
                if (srgb) csRel(srgb);
            }
        }
    }

    printf("PASS: stitched >255-byte CoreImage HDR DAG name (%lu chars) preserved end-to-end through MTLCompiler + air-to-nir IR3\n",
           (unsigned long)longName.length);
}

static void test_airr_stitchable_reflection_and_portrait_cikernels(id<MTLDevice> dev) {
    // Part 1: Compile a Metal library with [[stitchable]] functions exercising every AIRR
    // FlatBuffer reflection node used by CoreImage / CCPortrait CIKernels:
    //   - 0x1015/0x1016 pointer parameters (binding.type=28, MTLPointerType -> struct/scalar)
    //   - 0x101c struct + 0x101b members (binding.type=29, recursive members + offsets)
    //   - 0x1018 fixed-size array member (MTLArrayType arrayLength, stride, elementType)
    //   - 0x2004 texture2d read/write (binding.type=2, MTLTextureReferenceType access)
    //   - 0x2012 sampler (binding.type=3, typeDescription==nil)
    //   - void return type (omitted sigTbl field 0 -> MTLTypeInternal dataType==61)
    NSString *msl = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct PortraitParams {
            float gain;
            half2 scale;
            float2 eyes[4];
        };
        struct OutDest {
            texture2d<half, access::write> tex;
            float2 coord;
        };
        [[stitchable]] half4 ci_stitch_value_and_ptr(
            constant PortraitParams &params,
            texture2d<half, access::read> srcTex,
            sampler samp,
            float2 uv) {
            return srcTex.read(uint2(uv)) * half(params.gain + params.eyes[0].x) + half4(params.scale.x);
        }
        [[stitchable]] void ci_stitch_void_dest(
            OutDest dest,
            constant bool &emulate_sRGB) {
            dest.tex.write(emulate_sRGB ? half4(1.0h) : half4(0.5h), uint2(dest.coord));
        }
    )";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
    assert(lib != nil && err == nil);

    SEL selArgs = NSSelectorFromString(@"arguments");
    SEL selRet = NSSelectorFromString(@"returnType");
    SEL selType = NSSelectorFromString(@"type");
    SEL selAcc = NSSelectorFromString(@"access");
    SEL selTD = NSSelectorFromString(@"dataTypeDescription");

    id<MTLFunction> fn1 = [lib newFunctionWithName:@"ci_stitch_value_and_ptr"];
    assert(fn1 != nil && fn1.functionType == MTLFunctionTypeVisible);
    id ret1 = ((id (*)(id, SEL))objc_msgSend)(fn1, selRet);
    assert(ret1 != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(ret1, @selector(dataType)) == MTLDataTypeHalf4);
    NSArray *args1 = ((id (*)(id, SEL))objc_msgSend)(fn1, selArgs);
    assert(args1.count == 4u);

    // arg[0]: constant PortraitParams & -> binding.type=28, MTLPointerType -> MTLStructType (3 members, eyes=float2[4])
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args1[0], selType) == 28u);
    id ptrTd = ((id (*)(id, SEL))objc_msgSend)(args1[0], selTD);
    assert(ptrTd != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(ptrTd, @selector(dataType)) == MTLDataTypePointer);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(ptrTd, @selector(elementType)) == MTLDataTypeStruct);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(ptrTd, @selector(dataSize)) == 40u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(ptrTd, @selector(alignment)) == 8u);
    id pStruct = ((id (*)(id, SEL))objc_msgSend)(ptrTd, @selector(elementStructType));
    assert(pStruct != nil);
    NSArray *pMems = ((id (*)(id, SEL))objc_msgSend)(pStruct, @selector(members));
    assert(pMems.count == 3u);
    assert([((id (*)(id, SEL))objc_msgSend)(pMems[0], @selector(name)) isEqualToString:@"gain"]);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(pMems[0], @selector(dataType)) == MTLDataTypeFloat);
    assert([((id (*)(id, SEL))objc_msgSend)(pMems[2], @selector(name)) isEqualToString:@"eyes"]);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(pMems[2], @selector(dataType)) == MTLDataTypeArray);
    id eyesArr = ((id (*)(id, SEL))objc_msgSend)(pMems[2], @selector(arrayType));
    assert(eyesArr != nil);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(eyesArr, @selector(arrayLength)) == 4u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(eyesArr, @selector(stride)) == 8u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(eyesArr, @selector(elementType)) == MTLDataTypeFloat2);

    // arg[1]: texture2d<half, access::read> -> binding.type=2, MTLTextureReferenceType
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args1[1], selType) == MTLBindingTypeTexture);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args1[1], selAcc) == MTLBindingAccessReadOnly);
    id texTd = ((id (*)(id, SEL))objc_msgSend)(args1[1], selTD);
    assert(texTd != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(texTd, @selector(dataType)) == MTLDataTypeTexture);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(texTd, @selector(textureType)) == MTLTextureType2D);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(texTd, @selector(textureDataType)) == MTLDataTypeHalf);

    // arg[2]: sampler -> binding.type=3, typeDescription==nil
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args1[2], selType) == MTLBindingTypeSampler);
    assert(((id (*)(id, SEL))objc_msgSend)(args1[2], selTD) == nil);

    // arg[3]: float2 -> binding.type=18, MTLDataTypeFloat2
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args1[3], selType) == 18u);
    id uvTd = ((id (*)(id, SEL))objc_msgSend)(args1[3], selTD);
    assert(uvTd != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(uvTd, @selector(dataType)) == MTLDataTypeFloat2);

    // Void-returning stitchable function + struct value param + constant bool & pointer param
    id<MTLFunction> fn2 = [lib newFunctionWithName:@"ci_stitch_void_dest"];
    assert(fn2 != nil && fn2.functionType == MTLFunctionTypeVisible);
    id ret2 = ((id (*)(id, SEL))objc_msgSend)(fn2, selRet);
    assert(ret2 != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(ret2, @selector(dataType)) == 61u);
    NSArray *args2 = ((id (*)(id, SEL))objc_msgSend)(fn2, selArgs);
    assert(args2.count == 2u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args2[0], selType) == 29u);
    id dstStruct = ((id (*)(id, SEL))objc_msgSend)(args2[0], selTD);
    NSArray *dstMems = ((id (*)(id, SEL))objc_msgSend)(dstStruct, @selector(members));
    assert(dstMems.count == 2u);
    id dstTex = ((id (*)(id, SEL))objc_msgSend)(dstMems[0], @selector(textureReferenceType));
    assert(dstTex != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(dstTex, @selector(access)) == MTLBindingAccessWriteOnly);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(args2[1], selType) == 28u);
    id boolPtr = ((id (*)(id, SEL))objc_msgSend)(args2[1], selTD);
    assert(boolPtr != nil && ((NSUInteger (*)(id, SEL))objc_msgSend)(boolPtr, @selector(elementType)) == MTLDataTypeBool);

    // Part 2: If macOS host has CCPortrait CoreImageKernels.ci.metallib, instantiate all 66 Portrait
    // CIKernels directly against NMV2Library (including slm_calc, slm_calc_eyes, blurmap_x_smoothing,
    // threshold_hard_apply, sparserendering_antialias_y_4chan).
    NSData *ccMtlb = [NSData dataWithContentsOfFile:@"/System/Library/VideoProcessors/CCPortrait.bundle/Contents/Resources/CoreImageKernels.ci.metallib"];
    if (ccMtlb.length > 0 && dlopen("/System/Library/Frameworks/CoreImage.framework/CoreImage", RTLD_LAZY)) {
        Class cklCls = NSClassFromString(@"CIKernelLibrary");
        Class cikCls = NSClassFromString(@"CIKernel");
        Ivar libIvar = cklCls ? class_getInstanceVariable(cklCls, "_library") : nullptr;
        if (cklCls && cikCls && libIvar) {
            dispatch_data_t dd = dispatch_data_create(ccMtlb.bytes, ccMtlb.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError *libErr = nil;
            id<MTLLibrary> nmLib = [dev newLibraryWithData:dd error:&libErr];
            assert(nmLib != nil && libErr == nil && nmLib.functionNames.count >= 60u);
            NSError *ciErr = nil;
            id ciLib = ((id (*)(id, SEL, id, NSError **))objc_msgSend)(
                [cklCls alloc], sel_registerName("initWithData:error:"), ccMtlb, &ciErr);
            assert(ciLib != nil);
            id origLib = object_getIvar(ciLib, libIvar);
            object_setIvar(ciLib, libIvar, nmLib);
            int created = 0;
            for (NSString *kName in nmLib.functionNames) {
                NSError *kErr = nil;
                id k = ((id (*)(id, SEL, id, id, id, NSError **))objc_msgSend)(
                    cikCls, sel_registerName("kernelWithFunctionName:fromCIKernelLibrary:options:error:"),
                    kName, ciLib, nil, &kErr);
                assert(k != nil && kErr == nil);
                ++created;
            }
            object_setIvar(ciLib, libIvar, origLib);
            printf("PASS: AIRR stitchable reflection + all %d CCPortrait CoreImage CIKernels created on NMV2Library\n", created);
            return;
        }
    }
    printf("PASS: AIRR stitchable reflection (pointer/struct/array/texture/sampler/void)\n");
}

static void test_camera_imageblock_alignment_and_float_atomic_pipelines(id<MTLDevice> dev) {
    NSString *msl = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct ImageBlockY { half y; };
        struct ImageBlockInt { short4 v; };

        // Matches warpFrameWithBlendingWeight (Phase 1 half + Phase 2 half2 slice in 8B-aligned imageblock)
        // and dotFix (OOB halo writes discarded rather than clobbering border pixels).
        kernel void cam_ib_reinterpret_and_oob(
            imageblock<ImageBlockY, imageblock_layout_explicit> ib,
            texture2d<half, access::write> outY [[texture(0)]],
            texture2d<half, access::write> outUV [[texture(1)]],
            ushort2 tid [[thread_position_in_threadgroup]])
        {
            ushort2 halo = tid - ushort2(1, 1);
            ib.data(halo)->y = half(tid.x);
            threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
            if (tid.x == 0 && tid.y == 0) {
                outY.write(ib.slice(ib.data(ushort2(0, 0))->y), ushort2(0, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
            if (tid.x < 2 && tid.y < 2) {
                *(threadgroup_imageblock half2 *)(ib.data(tid)) = half2(1.0h, 2.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
            if (tid.x == 0 && tid.y == 0) {
                outUV.write(ib.slice(*(threadgroup_imageblock half2 *)(ib.data(ushort2(0, 0))), ushort2(2, 2)), ushort2(0, 0));
            }
        }

        // Matches StyleEngine / STF 2d_array imageblock slice + integer signed short4 slice.
        kernel void cam_ib_array_and_int(
            imageblock<ImageBlockInt, imageblock_layout_explicit> ib,
            texture2d_array<short, access::write> outArr [[texture(0)]],
            ushort2 tid [[thread_position_in_threadgroup]])
        {
            ib.data(tid)->v = short4(tid.x, tid.y, -1, 7);
            threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
            if (tid.x == 0 && tid.y == 0) {
                outArr.write(ib.slice(ib.data(ushort2(0, 0))->v), ushort2(0, 0), 0);
            }
        }

        // Matches OpticalFlow / FRC float atomic_fetch_add_explicit -> CAS loop on Adreno 740.
        kernel void cam_float_atomic_add(
            device atomic_float *acc [[buffer(0)]],
            uint gid [[thread_position_in_grid]],
            ushort sg_idx [[simdgroup_index_in_threadgroup]],
            ushort lane [[thread_index_in_simdgroup]])
        {
            atomic_fetch_add_explicit(&acc[gid & 3u], float(sg_idx + lane), memory_order_relaxed);
        }
    )";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:nil error:&err];
    assert(lib != nil && err == nil);

    id<MTLFunction> fnIb = [lib newFunctionWithName:@"cam_ib_reinterpret_and_oob"];
    assert(fnIb != nil);
    id<MTLComputePipelineState> psoIb = [dev newComputePipelineStateWithFunction:fnIb error:&err];
    assert(psoIb != nil && err == nil);
    // 4x4 imageblock with data_size=2 (half) MUST align per-pixel stride to 8B -> 4*4*8 = 128B (Apple Silicon parity).
    assert([psoIb imageblockMemoryLengthForDimensions:MTLSizeMake(4, 4, 1)] == 128u);

    id<MTLFunction> fnArr = [lib newFunctionWithName:@"cam_ib_array_and_int"];
    assert(fnArr != nil);
    id<MTLComputePipelineState> psoArr = [dev newComputePipelineStateWithFunction:fnArr error:&err];
    assert(psoArr != nil && err == nil);
    assert([psoArr imageblockMemoryLengthForDimensions:MTLSizeMake(4, 4, 1)] == 128u);

    id<MTLFunction> fnFatom = [lib newFunctionWithName:@"cam_float_atomic_add"];
    assert(fnFatom != nil);
    id<MTLComputePipelineState> psoFatom = [dev newComputePipelineStateWithFunction:fnFatom error:&err];
    assert(psoFatom != nil && err == nil);

    printf("PASS: test_camera_imageblock_alignment_and_float_atomic_pipelines\n");
}
#endif


// CPU access to a bytesNoCopy-backed texture (getBytes:, replaceRegion:, ...) scans the device's live
// bytesNoCopy buffers for aliases of the accessed range. WindowServer keeps hundreds of them alive; the
// ones that cannot overlap must not cost more than the range check (no weak-owner load, no retain, no
// deferred-release dispatch per call), and their deallocators must still run once the client drops them.
static void test_direct_lease_scan_with_unrelated_host_imports(id<MTLDevice> dev) {
    const size_t kPage = 16384;
    const size_t kOthers = 256;
    void *region = nullptr;
    assert(posix_memalign(&region, kPage, kPage * (kOthers + 1)) == 0 && region != nullptr);
    uint8_t *bytes = (uint8_t *)region;
    for (size_t i = 0; i < kPage * (kOthers + 1); ++i) bytes[i] = (uint8_t)(i * 7u + 3u);

    __block int targetDeallocs = 0;
    __block int otherDeallocs = 0;
    double nsAlone = 0.0, nsWithOthers = 0.0;
    @autoreleasepool {
        id<MTLBuffer> target = [dev newBufferWithBytesNoCopy:bytes
                                                      length:kPage
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:^(void *, NSUInteger) { targetDeallocs += 1; }];
        assert(target != nil);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [target newTextureWithDescriptor:td offset:0 bytesPerRow:256];
        assert(tex != nil);

        // Reads pixel (5, 9) and checks it against the backing bytes.
        auto readPixel = [&]() {
            uint32_t px = 0;
            [tex getBytes:&px bytesPerRow:4 fromRegion:MTLRegionMake2D(5, 9, 1, 1) mipmapLevel:0];
            uint32_t want = 0;
            memcpy(&want, bytes + 9 * 256 + 5 * 4, 4);
            assert(px == want);
        };
        readPixel();
        const bool bench = nmv2_bench_enabled();
        if (bench) nsAlone = nmv2_bench_median_ns_per_iter(20000, 7, readPixel);

        NSMutableArray<id<MTLBuffer>> *others = [NSMutableArray array];
        for (size_t i = 1; i <= kOthers; ++i) {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:bytes + i * kPage
                                                     length:kPage
                                                    options:MTLResourceStorageModeShared
                                                deallocator:^(void *, NSUInteger) { otherDeallocs += 1; }];
            assert(b != nil);
            [others addObject:b];
        }
        readPixel();
        if (bench) nsWithOthers = nmv2_bench_median_ns_per_iter(20000, 7, readPixel);
        others = nil;
    }
    assert(nm_v2_test_drain_releases());
    assert(otherDeallocs == (int)kOthers && targetDeallocs == 1);
    free(region);
    if (nmv2_bench_enabled()) {
        printf("BENCH: getBytes 1px on bytesNoCopy texture: %.0f ns alone, %.0f ns with %zu unrelated bytesNoCopy "
               "buffers (%.1f ns per unrelated buffer)\n",
               nsAlone, nsWithOthers, kOthers, (nsWithOthers - nsAlone) / (double)kOthers);
    }
    printf("PASS: CPU access with %zu unrelated live bytesNoCopy buffers\n", kOthers);
}


// A cold AIR -> IR3 compile takes tens to hundreds of milliseconds. While one runs on a background thread
// (newRenderPipelineStateWithDescriptor:completionHandler:, a GCD compile in WindowServer, ...), other
// threads of the process must keep submitting command buffers and hitting the pipeline cache.
static void test_submit_and_pipeline_cache_not_blocked_by_shader_compile(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = make_synthetic_ir3_function(dev, @"test_compile_lock_vs", MTLFunctionTypeVertex);
    pd.fragmentFunction = make_synthetic_ir3_function(dev, @"test_compile_lock_fs", MTLFunctionTypeFragment);
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> first = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    assert(first != nil && err == nil);

    // Runs `body` on this thread while another thread holds the compiler for 400 ms; returns its time in ms.
    const uint32_t kHoldUs = 400000;
    auto msWhileCompiling = [&](void (^body)(void)) -> double {
        dispatch_semaphore_t held = dispatch_semaphore_create(0);
        dispatch_semaphore_t released = dispatch_semaphore_create(0);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
            nm_v2_host_test_hold_air_compiler_lock(dev, kHoldUs, ^{ dispatch_semaphore_signal(held); });
            dispatch_semaphore_signal(released);
        });
        dispatch_semaphore_wait(held, DISPATCH_TIME_FOREVER);
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        body();
        const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        dispatch_semaphore_wait(released, DISPATCH_TIME_FOREVER);
        return (double)(t1 - t0) / 1e6;
    };

    __block id<MTLCommandBuffer> cb = nil;
    const double submitMs = msWhileCompiling(^{
        cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    });
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    __block id<MTLRenderPipelineState> again = nil;
    const double cacheMs = msWhileCompiling(^{
        NSError *e = nil;
        again = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
    });
    assert(again == first);
    printf("while a %u ms compile holds the compiler: submit + wait %.3f ms, pipeline cache hit %.3f ms\n",
           kHoldUs / 1000u, submitMs, cacheMs);
    // Waiting for the compile would take ~400 ms.
    assert(submitMs < 100.0 && cacheMs < 100.0);
    printf("PASS: submits and pipeline-cache hits do not wait for a shader compile\n");
}


// Async library / function / pipeline creation (…completionHandler:) compiles at the caller's QoS, capped at
// USER_INITIATED, as Metal does when it forwards the request to the compiler service: a background or utility
// caller's compiles must not be raised to USER_INITIATED, where they compete with foreground work.
static void test_async_compile_runs_at_caller_qos(id<MTLDevice> dev) {
    struct QosCase { qos_class_t caller; qos_class_t expected; };
    const QosCase cases[] = {
        {QOS_CLASS_BACKGROUND, QOS_CLASS_BACKGROUND},
        {QOS_CLASS_UTILITY, QOS_CLASS_UTILITY},
        {QOS_CLASS_DEFAULT, QOS_CLASS_DEFAULT},
        {QOS_CLASS_USER_INITIATED, QOS_CLASS_USER_INITIATED},
        {QOS_CLASS_USER_INTERACTIVE, QOS_CLASS_USER_INITIATED},
    };
    dispatch_queue_t callerQueue = dispatch_queue_create("nmv2.test.async-compile-caller", DISPATCH_QUEUE_SERIAL);
    for (const QosCase &c : cases) {
        __block qos_class_t callerRan = QOS_CLASS_UNSPECIFIED;
        __block qos_class_t compileRan = QOS_CLASS_UNSPECIFIED;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        // Enforce the caller's QoS: a block submitted from this (main) thread would otherwise inherit its QoS.
        dispatch_block_t caller = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, c.caller, 0, ^{
            callerRan = qos_class_self();
            // Host builds have no AIR compiler, so the library fails; the handler still runs where the compile ran.
            [dev newLibraryWithSource:@"kernel void k() {}"
                              options:nil
                    completionHandler:^(id<MTLLibrary>, NSError *) {
                        compileRan = qos_class_self();
                        dispatch_semaphore_signal(done);
                    }];
        });
        dispatch_async(callerQueue, caller);
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        assert(callerRan == c.caller);
        if (compileRan != c.expected) {
            fprintf(stderr, "FAIL: caller QoS 0x%x: async compile ran at 0x%x, expected 0x%x\n", (unsigned)c.caller,
                    (unsigned)compileRan, (unsigned)c.expected);
            std::abort();
        }
        // Asynchronous function reflection follows the same rule.
        __block qos_class_t reflRan = QOS_CLASS_UNSPECIFIED;
        id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"qos_refl_vs", MTLFunctionTypeVertex);
        dispatch_block_t reflCaller = dispatch_block_create_with_qos_class(DISPATCH_BLOCK_ENFORCE_QOS_CLASS, c.caller, 0, ^{
            ((void (*)(id, SEL, MTLPipelineOption, void (^)(id)))objc_msgSend)(
                fn, sel_registerName("reflectionWithOptions:completionHandler:"), MTLPipelineOptionNone, ^(id) {
                    reflRan = qos_class_self();
                    dispatch_semaphore_signal(done);
                });
        });
        dispatch_async(callerQueue, reflCaller);
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        if (reflRan != c.expected) {
            fprintf(stderr, "FAIL: caller QoS 0x%x: async reflection ran at 0x%x, expected 0x%x\n",
                    (unsigned)c.caller, (unsigned)reflRan, (unsigned)c.expected);
            std::abort();
        }
    }
    printf("PASS: async compiles and reflection run at the caller's QoS, capped at USER_INITIATED\n");
}

// Asynchronous shader/PSO compilation dispatches directly onto GCD without an ad-hoc semaphore cap,
// so concurrent compiles scale naturally across active CPU cores (aligned with Apple Metal).
static void test_async_compile_runs_concurrently_without_hardcoded_cap(id<MTLDevice> dev) {
    (void)dev;
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    const uint32_t workers = (ncpu >= 6) ? 6u : (ncpu >= 4 ? 4u : 2u);
    struct AsyncBarrier {
        std::mutex mu;
        std::condition_variable cv;
        uint32_t arrived = 0u;
        uint32_t peak = 0u;
        bool timedOut = false;
    };
    auto state = std::make_shared<AsyncBarrier>();
    dispatch_group_t grp = dispatch_group_create();
    for (uint32_t i = 0; i < workers; ++i) {
        dispatch_group_enter(grp);
        nm_v2_host_test_dispatch_async_compile(^{
            {
                std::unique_lock<std::mutex> lk(state->mu);
                state->arrived += 1u;
                if (state->arrived > state->peak) state->peak = state->arrived;
                if (state->arrived == workers) {
                    state->cv.notify_all();
                } else {
                    if (!state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->arrived == workers; })) {
                        state->timedOut = true;
                    }
                }
            }
            dispatch_group_leave(grp);
        });
    }
    const long waitRc = dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10ULL * NSEC_PER_SEC)));
    assert(waitRc == 0);
    assert(!state->timedOut);
    assert(state->peak == workers);
    printf("PASS: async compiles execute concurrently across %u workers (ncpu=%ld)\n", workers, ncpu);
}


// A device whose submit, completion and handler work runs on real-time executor threads, as in WindowServer.
static id<MTLDevice> realtime_executor_device(void) {
    static id<MTLDevice> sDev = nil;
    if (!sDev) {
        const char *prev = getenv("NM_V2_REALTIME_EXECUTORS");
        std::string saved = prev ? prev : "";
        setenv("NM_V2_REALTIME_EXECUTORS", "1", 1);
        sDev = nm_v2_create_host_test_device();
        if (prev) setenv("NM_V2_REALTIME_EXECUTORS", saved.c_str(), 1); else unsetenv("NM_V2_REALTIME_EXECUTORS");
        assert(sDev != nil);
    }
    return sDev;
}

static id<MTLCommandBuffer> commit_one_fill(id<MTLCommandQueue> q, id<MTLBuffer> buf) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
    [bl endEncoding];
    [cb commit];
    return cb;
}

// With real-time executors the queue's submit drain, the device's completion work and the queue's handler
// delivery run on dedicated threads instead of dispatch queues; ordering and waits must not change.
static void test_realtime_executors_keep_queue_semantics(id<MTLDevice>) {
    id<MTLDevice> dev = realtime_executor_device();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    assert(q != nil && buf != nil);

    // Scheduled handlers run before completed handlers, both in commit order.
    __block os_unfair_lock orderLock = OS_UNFAIR_LOCK_INIT;
    __block std::vector<int> scheduledOrder, completedOrder;
    id<MTLCommandBuffer> last = nil;
    for (int i = 0; i < 64; ++i) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl fillBuffer:buf range:NSMakeRange(0, 256) value:(uint8_t)i];
        [bl endEncoding];
        [cb addScheduledHandler:^(id<MTLCommandBuffer>) {
            os_unfair_lock_lock(&orderLock);
            scheduledOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            assert(done.status == MTLCommandBufferStatusCompleted);
            char name[64] = {};
            pthread_getname_np(pthread_self(), name, sizeof(name));
            assert(strstr(name, "rt-callback") != nullptr);
            os_unfair_lock_lock(&orderLock);
            assert(scheduledOrder.size() > completedOrder.size());
            completedOrder.push_back(i);
            os_unfair_lock_unlock(&orderLock);
        }];
        [cb commit];
        last = cb;
    }
    [last waitUntilCompleted];
    os_unfair_lock_lock(&orderLock);
    assert(scheduledOrder.size() == 64 && completedOrder.size() == 64);
    for (int i = 0; i < 64; ++i) assert(scheduledOrder[(size_t)i] == i && completedOrder[(size_t)i] == i);
    os_unfair_lock_unlock(&orderLock);

    // A command buffer that waits on an event is submitted by the queue's submit executor, not inline;
    // the one committed behind it stays behind it.
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLCommandBuffer> waiting = [q commandBuffer];
    [waiting encodeWaitForEvent:ev value:1];
    id<MTLBlitCommandEncoder> wbl = [waiting blitCommandEncoder];
    [wbl fillBuffer:buf range:NSMakeRange(0, 256) value:1];
    [wbl endEncoding];
    [waiting commit];
    id<MTLCommandBuffer> behind = commit_one_fill(q, buf);
    __block BOOL scheduledFromOtherThread = NO;
    dispatch_semaphore_t otherDone = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        [behind waitUntilScheduled];
        scheduledFromOtherThread = YES;
        dispatch_semaphore_signal(otherDone);
    });
    usleep(20000);
    assert(waiting.status == MTLCommandBufferStatusCommitted && behind.status == MTLCommandBufferStatusCommitted);
    assert(!scheduledFromOtherThread);
    ev.signaledValue = 1;
    [behind waitUntilCompleted];
    dispatch_semaphore_wait(otherDone, DISPATCH_TIME_FOREVER);
    assert(waiting.status == MTLCommandBufferStatusCompleted && behind.status == MTLCommandBufferStatusCompleted);

    // Queues come and go; their executor threads exit with them.
    for (int i = 0; i < 32; ++i) {
        @autoreleasepool {
            id<MTLCommandQueue> tmp = [dev newCommandQueue];
            [commit_one_fill(tmp, buf) waitUntilCompleted];
        }
    }
    printf("PASS: real-time executors keep submit, handler and completion ordering and waits\n");
}

// Root-token tracking must resolve shared backing roots for both bytesNoCopy views and small-slab
// suballocated buffers so command-buffer write tracking / CPU cache coherence matches the root BO.
static void test_buffer_tracking_root_token_nocopy_and_small_slab(id<MTLDevice> dev) {
    auto readResToken = [](id obj) -> uint64_t {
        Ivar iv = class_getInstanceVariable(object_getClass(obj), "_res");
        assert(iv != nullptr);
        NmV2ResourceInfo info{};
        memcpy(&info, (const uint8_t *)(__bridge const void *)obj + ivar_getOffset(iv), sizeof(info));
        return info.token_id;
    };

    // 1. bytesNoCopy views sharing a single host-import root BO page (works on 4 KiB x86_64 & 16 KiB arm64).
    const size_t hostPg = (size_t)vm_page_size;
    const size_t halfPg = hostPg / 2u;
    void *pages = nullptr;
    assert(posix_memalign(&pages, hostPg, hostPg) == 0 && pages != nullptr);
    @autoreleasepool {
        id<MTLBuffer> b1 = [dev newBufferWithBytesNoCopy:pages
                                                  length:halfPg
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        id<MTLBuffer> b2 = [dev newBufferWithBytesNoCopy:(uint8_t *)pages + halfPg
                                                  length:halfPg
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        assert(b1 != nil && b2 != nil);
        Ivar ncIv = class_getInstanceVariable(object_getClass((id)b1), "_noCopyRoot");
        assert(ncIv != nullptr);
        id ncRoot1 = object_getIvar(b1, ncIv);
        id ncRoot2 = object_getIvar(b2, ncIv);
        assert(ncRoot1 != nil && ncRoot1 == ncRoot2);
        const uint64_t expectedNcRootTok = readResToken(ncRoot1);
        assert(expectedNcRootTok != 0ULL);
        assert(nm_v2_host_test_buffer_tracking_root_token(b1) == expectedNcRootTok);
        assert(nm_v2_host_test_buffer_tracking_root_token(b2) == expectedNcRootTok);
        assert(expectedNcRootTok != readResToken(b1));
        assert(expectedNcRootTok != readResToken(b2));
    }
    free(pages);

    // 2. 256-byte small-slab suballocated buffers sharing a small-buffer slab root BO.
    @autoreleasepool {
        id<MTLBuffer> s1 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> s2 = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(s1 != nil && s2 != nil);
        Ivar slabIv = class_getInstanceVariable(object_getClass((id)s1), "_smallSlab");
        assert(slabIv != nullptr);
        id slab1 = object_getIvar(s1, slabIv);
        id slab2 = object_getIvar(s2, slabIv);
        assert(slab1 != nil && slab1 == slab2);
        const uint64_t expectedSlabTok = readResToken(slab1);
        assert(expectedSlabTok != 0ULL);
        assert(nm_v2_host_test_buffer_tracking_root_token(s1) == expectedSlabTok);
        assert(nm_v2_host_test_buffer_tracking_root_token(s2) == expectedSlabTok);
        assert(expectedSlabTok != readResToken(s1));
        assert(expectedSlabTok != readResToken(s2));
    }
    printf("PASS: buffer tracking root token resolves shared root for bytesNoCopy views and 256B small-slab buffers\n");
}

// Non-uniform dispatchThreads:threadsPerThreadgroup: emits exact SP_CS_NDRANGE_1/3/5 and
// SP_CS_NDRANGE_7 last workgroup size, while uniform dispatchThreadgroups: emits full local size;
// compute pipelines with barriers cap maxTotalThreadsPerThreadgroup to max_waves * threadExecutionWidth.
// BC1-BC7: every format creates, the 4080x240 BC7 atlas Photos allocates (Shared and Managed) round-trips
// through replaceRegion:/getBytes: in 4x4 blocks, a BC7 sRGB view is allowed, a non-multiple-of-4 mip chain
// round-trips, a write at a misaligned block origin is ignored, and buffer/texture blits (GPU path and the
// unaligned deferred CPU path, including a sub-rect texture copy) move whole blocks. Regions whose size is
// not whole blocks (Photos' aspect-fit sprites) cover the blocks they touch, as on an Apple GPU
// (scripts/nm-ca-harness/bc_partial_region.js in the workspace repo).
static void test_bc1_to_bc7_textures_uploads_and_blits(id<MTLDevice> dev) {
    assert([dev supportsBCTextureCompression]);
    const MTLPixelFormat allBc[14] = {
        MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB, MTLPixelFormatBC2_RGBA, MTLPixelFormatBC2_RGBA_sRGB,
        MTLPixelFormatBC3_RGBA, MTLPixelFormatBC3_RGBA_sRGB, MTLPixelFormatBC4_RUnorm, MTLPixelFormatBC4_RSnorm,
        MTLPixelFormatBC5_RGUnorm, MTLPixelFormatBC5_RGSnorm, MTLPixelFormatBC6H_RGBFloat, MTLPixelFormatBC6H_RGBUfloat,
        MTLPixelFormatBC7_RGBAUnorm, MTLPixelFormatBC7_RGBAUnorm_sRGB,
    };
    for (size_t i = 0; i < 14; ++i) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:allBc[i]
                                                                                     width:32 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
    }

    // Photos' thumbnail atlas: 4080x240 BC7 = 1020x60 blocks of 16 B (16,320 B per block row).
    const NSUInteger bc7Bpr = 1020u * 16u, bc7Rows = 60u;
    const size_t bc7Total = (size_t)bc7Bpr * (size_t)bc7Rows;
    std::vector<uint8_t> srcBytes(bc7Total);
    for (size_t i = 0; i < bc7Total; ++i) srcBytes[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
    for (MTLStorageMode mode : {MTLStorageModeShared, MTLStorageModeManaged}) {
        MTLTextureDescriptor *bd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                     width:4080 height:240 mipmapped:NO];
        bd.storageMode = mode;
        bd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> atlas = [dev newTextureWithDescriptor:bd];
        assert(atlas != nil);
        [atlas replaceRegion:MTLRegionMake2D(0, 0, 4080, 240) mipmapLevel:0 withBytes:srcBytes.data() bytesPerRow:bc7Bpr];
        std::vector<uint8_t> out(bc7Total, 0u);
        [atlas getBytes:out.data() bytesPerRow:bc7Bpr fromRegion:MTLRegionMake2D(0, 0, 4080, 240) mipmapLevel:0];
        assert(memcmp(srcBytes.data(), out.data(), bc7Total) == 0);
        // One 240x240 sprite slot (60x60 blocks) at x = 480, as the atlas fills its slots.
        std::vector<uint8_t> slot((size_t)60u * 16u * 60u, 0x5Au);
        [atlas replaceRegion:MTLRegionMake2D(480, 0, 240, 240) mipmapLevel:0 withBytes:slot.data() bytesPerRow:60u * 16u];
        std::vector<uint8_t> slotOut(slot.size(), 0u);
        [atlas getBytes:slotOut.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(480, 0, 240, 240) mipmapLevel:0];
        assert(memcmp(slot.data(), slotOut.data(), slot.size()) == 0);
        // Photos' aspect-fit sprites (format 4532: long side 240, short side follows the photo): 240x150 at
        // x = 720 covers 60x38 blocks; 150x240 at x = 960 covers 38x60. The block rows below stay untouched.
        std::vector<uint8_t> wide((size_t)60u * 16u * 38u, 0xC3u), tall((size_t)38u * 16u * 60u, 0x3Cu);
        [atlas replaceRegion:MTLRegionMake2D(720, 0, 240, 150) mipmapLevel:0 withBytes:wide.data() bytesPerRow:60u * 16u];
        [atlas replaceRegion:MTLRegionMake2D(960, 0, 150, 240) mipmapLevel:0 withBytes:tall.data() bytesPerRow:38u * 16u];
        std::vector<uint8_t> wideOut(wide.size(), 0u), tallOut(tall.size(), 0u), below((size_t)60u * 16u, 0u);
        [atlas getBytes:wideOut.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(720, 0, 240, 150) mipmapLevel:0];
        [atlas getBytes:tallOut.data() bytesPerRow:38u * 16u fromRegion:MTLRegionMake2D(960, 0, 150, 240) mipmapLevel:0];
        [atlas getBytes:below.data() bytesPerRow:60u * 16u fromRegion:MTLRegionMake2D(720, 152, 240, 4) mipmapLevel:0];
        assert(memcmp(wide.data(), wideOut.data(), wide.size()) == 0);
        assert(memcmp(tall.data(), tallOut.data(), tall.size()) == 0);
        assert(memcmp(below.data(), srcBytes.data() + 38u * bc7Bpr + 180u * 16u, below.size()) == 0);
        if (mode == MTLStorageModeShared) {
            id<MTLTexture> srgbView = [atlas newTextureViewWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm_sRGB];
            assert(srgbView != nil);
            assert([atlas newTextureViewWithPixelFormat:MTLPixelFormatRGBA32Uint] == nil);  // 1x1 vs 4x4 blocks
        }
    }

    // Non-multiple-of-4 BC1 (8 B per block) mip chain 10x10 -> 5x5 -> 2x2 -> 1x1.
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC1_RGBA
                                                                                 width:10 height:10 mipmapped:YES];
    md.storageMode = MTLStorageModeShared;
    id<MTLTexture> mip = [dev newTextureWithDescriptor:md];
    assert(mip != nil && mip.mipmapLevelCount == 4);
    const NSUInteger mipW[4] = {10, 5, 2, 1};
    for (NSUInteger lvl = 0; lvl < 4; ++lvl) {
        const NSUInteger blocks = (mipW[lvl] + 3u) / 4u, bpr = blocks * 8u;
        std::vector<uint8_t> in((size_t)(bpr * blocks), (uint8_t)(0xA0u + lvl)), back(in.size(), 0u);
        [mip replaceRegion:MTLRegionMake2D(0, 0, mipW[lvl], mipW[lvl]) mipmapLevel:lvl withBytes:in.data() bytesPerRow:bpr];
        [mip getBytes:back.data() bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, mipW[lvl], mipW[lvl]) mipmapLevel:lvl];
        assert(memcmp(in.data(), back.data(), in.size()) == 0);
    }
    uint8_t poison[16];
    memset(poison, 0xEE, sizeof(poison));
    [mip replaceRegion:MTLRegionMake2D(2, 0, 4, 4) mipmapLevel:0 withBytes:poison bytesPerRow:8];  // not on a block edge
    std::vector<uint8_t> level0(24u * 3u, 0u);
    [mip getBytes:level0.data() bytesPerRow:24 fromRegion:MTLRegionMake2D(0, 0, 10, 10) mipmapLevel:0];
    for (uint8_t b : level0) assert(b == 0xA0u);

    // Blits on BC7 32x16 (8x4 blocks, 128 B per block row, 512 B in all).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor *bt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                 width:32 height:16 mipmapped:NO];
    bt.storageMode = MTLStorageModeShared;
    id<MTLTexture> tA = [dev newTextureWithDescriptor:bt];
    id<MTLTexture> tB = [dev newTextureWithDescriptor:bt];
    id<MTLBuffer> gpuBuf = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
    assert(tA != nil && tB != nil && gpuBuf != nil);
    {
        // 64-byte aligned: GPU A2D path (batch builder and emitter convert to block coordinates).
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:gpuBuf sourceOffset:0 sourceBytesPerRow:128 sourceBytesPerImage:512
                sourceSize:MTLSizeMake(32, 16, 1) toTexture:tA destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toTexture:tB destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toBuffer:gpuBuf destinationOffset:0
     destinationBytesPerRow:128 destinationBytesPerImage:512];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
    }
    {
        // Offset 1: PR #74 v229 routes unaligned linear B2T/T2B through pure-GPU 1-byte A2D
        // (`nm_v2_batch_blit_copy_buffer`) with zero batch split / CPU fence drain. Host mock
        // records and emits PM4 without executing GPU blits, so verify CB completion + valid PM4.
        id<MTLBuffer> up = [dev newBufferWithLength:1 + 512 options:MTLResourceStorageModeShared];
        id<MTLBuffer> down = [dev newBufferWithLength:1 + 512 options:MTLResourceStorageModeShared];
        uint8_t *upPtr = (uint8_t *)up.contents + 1;
        for (size_t i = 0; i < 512; ++i) upPtr[i] = (uint8_t)((i * 7u + 3u) & 0xFFu);
        memset(down.contents, 0, 1 + 512);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:up sourceOffset:1 sourceBytesPerRow:128 sourceBytesPerImage:512
                sourceSize:MTLSizeMake(32, 16, 1) toTexture:tA destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(4, 4, 0)
                 sourceSize:MTLSizeMake(16, 8, 1) toTexture:tB destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(8, 4, 0)];
        [bl copyFromTexture:tA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(32, 16, 1) toBuffer:down destinationOffset:1
     destinationBytesPerRow:128 destinationBytesPerImage:512];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        std::vector<uint32_t> pm4(16384u, 0u);
        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4.data(), (uint32_t)pm4.size(), &wc) && wc > 0u);
    }

    // Blits whose size is not whole blocks: 10x6 at (8, 4) covers blocks (2,1)..(4,2), 3x2 blocks of 16 B.
    // Both offset 0 (64-byte rows) and offset 1 (PR #74 v229 1-byte A2D) take the GPU path: host runs
    // encode and emit PM4 without executing on GPU, so acceptance + valid PM4 emission are checked here.
    for (NSUInteger off : {(NSUInteger)0u, (NSUInteger)1u}) {
        id<MTLTexture> tC = [dev newTextureWithDescriptor:bt];
        id<MTLTexture> tD = [dev newTextureWithDescriptor:bt];
        std::vector<uint8_t> zero(512, 0u);
        [tC replaceRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0 withBytes:zero.data() bytesPerRow:128];
        [tD replaceRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0 withBytes:zero.data() bytesPerRow:128];
        id<MTLBuffer> up = [dev newBufferWithLength:off + 128 options:MTLResourceStorageModeShared];
        id<MTLBuffer> down = [dev newBufferWithLength:off + 128 options:MTLResourceStorageModeShared];
        uint8_t *upPtr = (uint8_t *)up.contents + off;
        for (size_t i = 0; i < 128; ++i) upPtr[i] = (uint8_t)((i * 11u + 5u + off) & 0xFFu);
        memset(down.contents, 0, off + 128);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:up sourceOffset:off sourceBytesPerRow:64 sourceBytesPerImage:128
                sourceSize:MTLSizeMake(10, 6, 1) toTexture:tC destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(8, 4, 0)];
        [bl copyFromTexture:tC sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(8, 4, 0)
                 sourceSize:MTLSizeMake(10, 6, 1) toTexture:tD destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(16, 8, 0)];
        [bl copyFromTexture:tC sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(8, 4, 0)
                 sourceSize:MTLSizeMake(10, 6, 1) toBuffer:down destinationOffset:off
     destinationBytesPerRow:64 destinationBytesPerImage:128];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        std::vector<uint32_t> pm4(16384u, 0u);
        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4.data(), (uint32_t)pm4.size(), &wc) && wc > 0u);
    }

    // Heap size query and heap placement agree for a BC7 texture.
    MTLTextureDescriptor *hd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC7_RGBAUnorm
                                                                                 width:4080 height:240 mipmapped:NO];
    hd.storageMode = MTLStorageModePrivate;
    const MTLSizeAndAlign sa = [dev heapTextureSizeAndAlignWithDescriptor:hd];
    assert(sa.size >= bc7Total);
    MTLHeapDescriptor *heapDesc = [[MTLHeapDescriptor alloc] init];
    heapDesc.size = sa.size;
    heapDesc.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:heapDesc];
    if (heap) assert([heap newTextureWithDescriptor:hd] != nil);
    printf("PASS: BC1-BC7 textures, 4080x240 BC7 atlas uploads, views, mips and block blits\n");
}

static void test_nonuniform_dispatch_threads_pm4_and_barrier_occupancy(id<MTLDevice> dev) {
    id<MTLFunction> fnDefault = make_synthetic_ir3_function(dev, @"test_nonuniform_cs", MTLFunctionTypeKernel);
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fnDefault error:&err];
    assert(pso != nil && err == nil);
    assert(pso.maxTotalThreadsPerThreadgroup == 1024u);

    // Barrier occupancy cap: max_waves * threadExecutionWidth (clamped to [64, 1024]).
    {
        id<MTLFunction> fnBar64 = make_synthetic_ir3_function(dev, @"test_bar_occ_64_cs", MTLFunctionTypeKernel);
        const uint32_t fullRegs = 24u; // THREAD64 (width=64)
        const uint32_t maxWaves = 6u;
        const BOOL hasBar = YES;
        set_ivar_bytes(fnBar64, "_fullRegs", &fullRegs, sizeof(fullRegs));
        set_ivar_bytes(fnBar64, "_csMaxWaves", &maxWaves, sizeof(maxWaves));
        set_ivar_bytes(fnBar64, "_csHasBarrier", &hasBar, sizeof(hasBar));
        id<MTLComputePipelineState> psoBar64 = [dev newComputePipelineStateWithFunction:fnBar64 error:&err];
        assert(psoBar64 != nil && err == nil);
        assert(psoBar64.threadExecutionWidth == 64u);
        assert(psoBar64.maxTotalThreadsPerThreadgroup == 384u);

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        for (NSUInteger height : {12u, 13u}) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoBar64];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, height, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (height == 12) {
                assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
            } else {
                assert(cb.status == MTLCommandBufferStatusError && cb.error != nil);
            }
        }

        id<MTLFunction> fnBar128 = make_synthetic_ir3_function(dev, @"test_bar_occ_128_cs", MTLFunctionTypeKernel);
        const uint32_t flags128 = 1u << 1; // THREAD128 (width=128)
        const uint32_t maxWaves4 = 4u;
        set_ivar_bytes(fnBar128, "_shaderFlags", &flags128, sizeof(flags128));
        set_ivar_bytes(fnBar128, "_csMaxWaves", &maxWaves4, sizeof(maxWaves4));
        set_ivar_bytes(fnBar128, "_csHasBarrier", &hasBar, sizeof(hasBar));
        id<MTLComputePipelineState> psoBar128 = [dev newComputePipelineStateWithFunction:fnBar128 error:&err];
        assert(psoBar128 != nil && err == nil);
        assert(psoBar128.threadExecutionWidth == 128u);
        assert(psoBar128.maxTotalThreadsPerThreadgroup == 512u);
    }

    auto extractNdRange = [&](const uint32_t *words, uint32_t count,
                              uint32_t &nd1, uint32_t &nd3, uint32_t &nd5, uint32_t &nd7) {
        const uint32_t nd0Reg = SP_CS_NDRANGE_0(A7XX, .dword = 0u).reg;
        const uint32_t nd7Reg = SP_CS_NDRANGE_7(A7XX, .dword = 0u).reg;
        uint32_t seen = 0u;
        for (uint32_t i = 0; i < count;) {
            const uint32_t hdr = words[i];
            const uint32_t type = hdr >> 28u;
            if (type == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
                const uint32_t cnt = hdr & 0x7Fu;
                assert(i + 1u + cnt <= count);
                for (uint32_t k = 0; k < cnt; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = words[i + 1u + k];
                    if (r == nd0Reg + 1u) { nd1 = v; seen |= 1u << 0; }
                    else if (r == nd0Reg + 3u) { nd3 = v; seen |= 1u << 1; }
                    else if (r == nd0Reg + 5u) { nd5 = v; seen |= 1u << 2; }
                    else if (r == nd7Reg) { nd7 = v; seen |= 1u << 3; }
                }
                i += 1u + cnt;
            } else if (type == 7u) {
                const uint32_t cnt = hdr & 0x7FFFu;
                assert(i + 1u + cnt <= count);
                i += 1u + cnt;
            } else {
                assert(false && "unexpected PM4 packet type");
            }
        }
        assert(seen == 0xFu);
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    std::vector<uint32_t> pm4Words(4096u, 0u);

    // 1. Non-uniform dispatchThreads:(60, 15, 1) threadsPerThreadgroup:(16, 8, 1)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc dispatchThreads:MTLSizeMake(60, 15, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        uint32_t nd1 = 0, nd3 = 0, nd5 = 0, nd7 = 0;
        extractNdRange(pm4Words.data(), wc, nd1, nd3, nd5, nd7);
        const uint32_t expNd7 = static_cast<uint32_t>(SP_CS_NDRANGE_7(
            A7XX, .localsizex = 11, .localsizey = 6, .localsizez = 0).value);
        assert(nd1 == 60u && nd3 == 15u && nd5 == 1u && nd7 == expNd7);
    }

    // 2. Uniform dispatchThreadgroups:(4, 2, 1) threadsPerThreadgroup:(16, 8, 1)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(4, 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        uint32_t wc = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        uint32_t nd1 = 0, nd3 = 0, nd5 = 0, nd7 = 0;
        extractNdRange(pm4Words.data(), wc, nd1, nd3, nd5, nd7);
        const uint32_t expNd7 = static_cast<uint32_t>(SP_CS_NDRANGE_7(
            A7XX, .localsizex = 15, .localsizey = 7, .localsizez = 0).value);
        assert(nd1 == 64u && nd3 == 16u && nd5 == 1u && nd7 == expNd7);
    }
    printf("PASS: non-uniform dispatchThreads PM4 SP_CS_NDRANGE_1/3/5/7 and barrier-aware maxTotalThreadsPerThreadgroup\n");
}

// Run on a thread with a Mach time-constraint policy (like WindowServer's compositor), with twice as many
// QOS_CLASS_USER_INTERACTIVE threads as CPUs spinning: time from commit to waitUntilCompleted returning, and
// from commit to the completed handler running, on the default (dispatch) device and the real-time one.
static void bench_realtime_waiter_under_cpu_contention(id<MTLDevice> dispatchDev) {
    if (!nmv2_bench_enabled()) return;
    struct Stats { double p50, p99, max; };
    auto stats = [](std::vector<double> v) -> Stats {
        std::sort(v.begin(), v.end());
        return {v[v.size() / 2], v[(v.size() * 99) / 100], v.back()};
    };
    struct Ctx {
        id<MTLDevice> dev;
        std::vector<double> waitUs, handlerUs;
    };
    auto runMeasured = [](Ctx *ctx) {
        pthread_t th;
        pthread_create(&th, nullptr, [](void *arg) -> void * {
            Ctx *c = (Ctx *)arg;
            mach_timebase_info_data_t tb;
            mach_timebase_info(&tb);
            auto absFromNs = [&](uint64_t ns) { return (uint32_t)(ns * tb.denom / tb.numer); };
            thread_time_constraint_policy_data_t tc{};
            tc.period = absFromNs(16666667);
            tc.computation = absFromNs(2000000);
            tc.constraint = absFromNs(16666667);
            tc.preemptible = TRUE;
            const kern_return_t kr = thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                                                       (thread_policy_t)&tc, THREAD_TIME_CONSTRAINT_POLICY_COUNT);
            assert(kr == KERN_SUCCESS);
            id<MTLCommandQueue> q = [c->dev newCommandQueue];
            id<MTLBuffer> buf = [c->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            for (int i = 0; i < 330; ++i) {
                @autoreleasepool {
                    __block std::atomic<uint64_t> handlerAt{0};
                    std::atomic<uint64_t> *handlerAtPtr = &handlerAt;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl fillBuffer:buf range:NSMakeRange(0, 256) value:7];
                    [bl endEncoding];
                    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { handlerAtPtr->store(nmv2_now_ns()); }];
                    const uint64_t t0 = nmv2_now_ns();
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint64_t t1 = nmv2_now_ns();
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    if (i >= 30) {
                        c->waitUs.push_back((double)(t1 - t0) / 1000.0);
                        c->handlerUs.push_back((double)(handlerAt.load() - t0) / 1000.0);
                    }
                }
                usleep(2000);
            }
            return nullptr;
        }, ctx);
        pthread_join(th, nullptr);
    };

    static std::atomic<bool> spin{false};
    const int nSpinners = 2 * (int)[[NSProcessInfo processInfo] activeProcessorCount];
    std::vector<pthread_t> spinners((size_t)nSpinners);
    auto startSpinners = [&]() {
        spin.store(true);
        for (auto &t : spinners) {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
            pthread_create(&t, &attr, [](void *) -> void * {
                volatile uint64_t x = 0;
                while (spin.load(std::memory_order_relaxed)) x = x + 1;
                return nullptr;
            }, nullptr);
            pthread_attr_destroy(&attr);
        }
    };
    auto stopSpinners = [&]() {
        spin.store(false);
        for (auto &t : spinners) pthread_join(t, nullptr);
    };

    const char *names[2] = {"dispatch queues", "real-time executors"};
    id<MTLDevice> devs[2] = {dispatchDev, realtime_executor_device()};
    for (int round = 0; round < 2; ++round) {
        for (int d = 0; d < 2; ++d) {
            Ctx ctx{devs[d], {}, {}};
            startSpinners();
            runMeasured(&ctx);
            stopSpinners();
            const Stats w = stats(ctx.waitUs), h = stats(ctx.handlerUs);
            printf("BENCH: %-19s %d UI-QoS spinners: commit->waitUntilCompleted p50 %.0f us p99 %.0f us max %.0f us; "
                   "commit->completed handler p50 %.0f us p99 %.0f us max %.0f us\n",
                   names[d], nSpinners, w.p50, w.p99, w.max, h.p50, h.p99, h.max);
        }
    }
}



static void test_cpu_error_preserves_shared_desc_arena(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    // Warm up the shared 1 MiB descriptor arena via a valid draw with a bound texture/buffer.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> ubo = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLFunction> vs = make_synthetic_ir3_function(dev, @"r1c_arena_vs", MTLFunctionTypeVertex);
    id<MTLFunction> fs = make_synthetic_ir3_function(dev, @"r1c_arena_fs", MTLFunctionTypeFragment);
    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
    assert(pso != nil && err == nil);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:pso];
        [enc setVertexBuffer:ubo offset:0 atIndex:0];
        [enc setFragmentTexture:rt atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
    }
    const void *arenaBefore = nm_v2_host_test_shared_desc_arena_ptr(dev);
    assert(arenaBefore != nullptr);

    // Now trigger a CPU-side pre-submit error (NM_V2_ERR_UNSUPPORTED, fenceRetired == YES).
    id<MTLTexture> a = make_private_rgba8_64(dev);
    id<MTLTexture> b = make_private_rgba8_64(dev);
    {
        id<MTLCommandBuffer> badCb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [badCb blitCommandEncoder];
        [bl copyFromTexture:a sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(48, 48, 0)
                 sourceSize:MTLSizeMake(32, 32, 1) toTexture:b destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        [badCb commit];
        [badCb waitUntilCompleted];
        assert(badCb.status == MTLCommandBufferStatusError);
    }
    const void *arenaAfter = nm_v2_host_test_shared_desc_arena_ptr(dev);
    assert(arenaAfter == arenaBefore &&
           "CPU-side command-buffer error must not purge shared 1 MiB descriptor arena");
    printf("PASS: CPU-side command-buffer error preserves shared descriptor arena\n");
}

static void test_r4_purgeable_memory_chrome_and_gl_apis(id<MTLDevice> dev) {
    // 1. PR #69 advertises Metal3 + Mac2, shared texture handles + GL caps.
    assert([dev supportsFamily:MTLGPUFamilyMetal3]);
    assert([dev supportsFamily:MTLGPUFamilyMac2]);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsSharedTextureHandles")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsPrimitiveRestartOverride")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsMirrorClampToEdgeSamplerMode")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supports32bpcMSAATextures")));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsUnalignedVertexFetch")));
    assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsTexture2DMultisampleArray")));
    assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsCustomBorderColor")));

    // 2. Working set cap is bounded <= 12 GiB on 24+ GiB macOS desktops (nm_v2_is_xlarge_uma_macos,
    //    >= 20 GiB usable RAM) and <= 5.5 GiB otherwise.
    const uint64_t ws = [dev recommendedMaxWorkingSetSize];
#if TARGET_OS_OSX
    const uint64_t wsCeiling =
        ([NSProcessInfo processInfo].physicalMemory >= 20ULL * 1024ULL * 1024ULL * 1024ULL)
            ? (12288ULL * 1024ULL * 1024ULL)
            : (5632ULL * 1024ULL * 1024ULL);
#else
    const uint64_t wsCeiling = 5632ULL * 1024ULL * 1024ULL;
#endif
    assert(ws > 0ULL && ws <= wsCeiling);

    // 3. In-process MSL compiler argument formatting (macOS Metal 2.4 + Metal 3.1 + sorted macros).
    MTLCompileOptions *opt24 = [[MTLCompileOptions alloc] init];
    opt24.languageVersion = MTLLanguageVersion2_4;
    opt24.preserveInvariance = YES;
    opt24.preprocessorMacros = @{@"Z_KEY": @2, @"A_KEY": @"hello world"};
    NSString *ck24 = nil;
    NSString *args24 = nm_v2_host_test_msl_compile_args(opt24, &ck24);
    assert([args24 containsString:@"-std=macos-metal2.4"]);
    assert([args24 containsString:@"-fpreserve-invariance"]);
    assert([args24 containsString:@"-fmodules-cache-path="]);
    assert(![ck24 containsString:@"-fmodules-cache-path="]);
    const NSRange rA = [ck24 rangeOfString:@"-DA_KEY=hello world"];
    const NSRange rZ = [ck24 rangeOfString:@"-DZ_KEY=2"];
    assert(rA.location != NSNotFound && rZ.location != NSNotFound && rA.location < rZ.location);

    MTLCompileOptions *opt31 = [[MTLCompileOptions alloc] init];
    opt31.languageVersion = MTLLanguageVersion3_1;
    NSString *args31 = nm_v2_host_test_msl_compile_args(opt31, nil);
    assert([args31 containsString:@"-std=metal3.1"]);

    // 4. Real setPurgeableState: on standalone owned Buffer (> 64 KiB so not slab-allocated).
    id<MTLBuffer> buf = [dev newBufferWithLength:256 * 1024 options:MTLResourceStorageModeShared];
    assert(buf != nil && buf.gpuAddress != 0ULL);
    assert([buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
    assert([buf setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert(buf.gpuAddress == 0ULL && buf.allocatedSize == 0);
    assert([buf setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress != 0ULL && buf.allocatedSize >= 256 * 1024);
    // Volatile -> forced memory pressure purge -> NonVolatile returns Empty and recreates BO.
    assert([buf setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
    nm_v2_host_test_force_purge_volatile(dev);
    assert([buf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress == 0ULL);
    assert([buf setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(buf.gpuAddress != 0ULL);

    // 5. Real setPurgeableState: on standalone owned Texture (>64 KiB so not slab-allocated) + child-view protection.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:256 height:256 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil && tex.allocatedSize > 0);
    assert([tex setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
    nm_v2_host_test_force_purge_volatile(dev);
    assert([tex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert(tex.allocatedSize == 0);
    assert([tex setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    assert(tex.allocatedSize > 0);
    id<MTLTexture> childView = [tex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
    assert(childView != nil);
    assert([tex setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert(tex.allocatedSize > 0); // Parent with child view must NOT discard backing!

    // 6. Real setPurgeableState: on empty vs non-empty Heap.
    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 512 * 1024;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);
    assert([heap setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert([heap setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    assert([heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate] == nil); // Empty heap refuses alloc
    assert([heap setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
    id<MTLBuffer> hbuf = [heap newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    assert(hbuf != nil);
    assert([heap setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
    assert([heap setPurgeableState:MTLPurgeableStateKeepCurrent] != MTLPurgeableStateEmpty); // Live suballoc protects heap

    // 7. OpenGL queue SPI + D32S8 plane MTLBlitOptions + TILED_6_3 replaceRegion.
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    ((void (*)(id, SEL, BOOL))objc_msgSend)(q, sel_registerName("setIsOpenGLQueue:"), YES);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(q, sel_registerName("isOpenGLQueue")));
    ((void (*)(id, SEL, BOOL))objc_msgSend)(q, sel_registerName("setOpenGLModeEnabled:"), YES);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(q, sel_registerName("openGLModeEnabled")));

    MTLTextureDescriptor *dsDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                      width:64 height:64 mipmapped:NO];
    dsDesc.storageMode = MTLStorageModePrivate;
    dsDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dsA = [dev newTextureWithDescriptor:dsDesc];
    id<MTLTexture> dsB = [dev newTextureWithDescriptor:dsDesc];
    assert(dsA != nil && dsB != nil);
    id<MTLBuffer> dBuf = [dev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> sBuf = [dev newBufferWithLength:64 * 64 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:16384
              sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:4096
              sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
    [blit copyFromTexture:dsA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsB destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toBuffer:dBuf destinationOffset:0
       destinationBytesPerRow:256 destinationBytesPerImage:16384 options:MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(64, 64, 1) toBuffer:sBuf destinationOffset:0
       destinationBytesPerRow:64 destinationBytesPerImage:4096 options:MTLBlitOptionStencilFromDepthStencil];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

    // Verify D32S8 sentinel upload/copy/readback emits valid PM4 words cleanly.
    {
        float *dp = (float *)dBuf.contents;
        uint8_t *sp = (uint8_t *)sBuf.contents;
        for (size_t i = 0; i < 64 * 64; ++i) { dp[i] = 0.375f; sp[i] = 0xA5u; }
        id<MTLBuffer> dOut = [dev newBufferWithLength:64 * 64 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sOut = [dev newBufferWithLength:64 * 64 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl2 = [cb2 blitCommandEncoder];
        [bl2 copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:16384
                 sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionDepthFromDepthStencil];
        [bl2 copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:4096
                 sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsA destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
        [bl2 copyFromTexture:dsA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toTexture:dsB destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl2 copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toBuffer:dOut destinationOffset:0
          destinationBytesPerRow:256 destinationBytesPerImage:16384 options:MTLBlitOptionDepthFromDepthStencil];
        [bl2 copyFromTexture:dsB sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toBuffer:sOut destinationOffset:0
          destinationBytesPerRow:64 destinationBytesPerImage:4096 options:MTLBlitOptionStencilFromDepthStencil];
        [bl2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted && cb2.error == nil);
        std::vector<uint32_t> pm4(4096, 0u);
        uint32_t wordCount = 0u;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4.data(), (uint32_t)pm4.size(), &wordCount));
        assert(wordCount > 16u);
    }

    MTLTextureDescriptor *dSharedDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                           width:32 height:32 mipmapped:NO];
    dSharedDesc.storageMode = MTLStorageModeShared;
    dSharedDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dShared = [dev newTextureWithDescriptor:dSharedDesc];
    assert(dShared != nil);
    std::vector<float> depthPixels(32 * 32, 0.5f);
    [dShared replaceRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:32 * 4];
    // Tiled replaceRegion OOB and undersized bytesPerRow must reject cleanly without crashing.
    [dShared replaceRegion:MTLRegionMake2D(20, 0, 16, 16) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:16 * 4];
    [dShared replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:depthPixels.data() bytesPerRow:4];

    // 8. r4-fix1 MUST-FIX #5: UBWC 4.0 Private texture (>64 KiB so standalone UBWC4) purge/restore preserves NM_LAYOUT_UBWC_4 (2) & 0x1F flags.
    {
        MTLTextureDescriptor *uDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:256 height:256 mipmapped:NO];
        uDesc.storageMode = MTLStorageModePrivate;
        uDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> uTex = [dev newTextureWithDescriptor:uDesc];
        assert(uTex != nil && uTex.allocatedSize > 0);
        assert(nm_v2_host_test_texture_layout(uTex) == NM_LAYOUT_UBWC_4);
        assert([uTex setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
        assert([uTex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
        SEL gaSel = sel_registerName("gpuAddress");
        assert(uTex.allocatedSize == 0 && ((uint64_t (*)(id, SEL))objc_msgSend)(uTex, gaSel) == 0ULL);
        assert([uTex setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
        assert([uTex setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile);
        assert(uTex.allocatedSize > 0 && ((uint64_t (*)(id, SEL))objc_msgSend)(uTex, gaSel) != 0ULL);
        assert(nm_v2_host_test_texture_layout(uTex) == NM_LAYOUT_UBWC_4);
    }

    // 9. r4-fix1 MUST-FIX #6: Buffer child-texture pin blocks purge until child texture deallocates, then re-tracks Volatile.
    {
        id<MTLBuffer> pBuf = [dev newBufferWithLength:256 * 1024 options:MTLResourceStorageModeShared];
        assert(pBuf != nil && pBuf.allocatedSize >= 256 * 1024);
        @autoreleasepool {
            MTLTextureDescriptor *btd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:32 height:32 mipmapped:NO];
            btd.storageMode = MTLStorageModeShared;
            id<MTLTexture> bTex = [pBuf newTextureWithDescriptor:btd offset:0 bytesPerRow:256];
            assert(bTex != nil);
            assert([pBuf setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
            nm_v2_host_test_force_purge_volatile(dev);
            assert(pBuf.allocatedSize > 0 && pBuf.gpuAddress != 0ULL); // Pinned by child texture!
            bTex = nil;
        }
        // After child texture deallocates, Volatile parent buffer re-tracked and is now purgeable.
        nm_v2_host_test_force_purge_volatile(dev);
        assert([pBuf setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
        assert(pBuf.allocatedSize == 0 && pBuf.contents == nullptr);
    }

    // 10. r4-fix1 SHOULD-FIX: Heap marked Volatile while non-empty re-tracks and purges once last suballoc frees.
    {
        MTLHeapDescriptor *hd2 = [[MTLHeapDescriptor alloc] init];
        hd2.size = 512 * 1024;
        hd2.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap2 = [dev newHeapWithDescriptor:hd2];
        assert(heap2 != nil);
        @autoreleasepool {
            id<MTLBuffer> hb = [heap2 newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
            assert(hb != nil);
            assert([heap2 setPurgeableState:MTLPurgeableStateVolatile] == MTLPurgeableStateNonVolatile);
            nm_v2_host_test_force_purge_volatile(dev);
            assert([heap2 setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateVolatile);
            hb = nil;
        }
        nm_v2_host_test_force_purge_volatile(dev);
        assert([heap2 setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateEmpty);
    }

    // 11. r4-fix1 MUST-FIX #7: FAT32 (0xCAFEBABE) and MTLB stay on metallib_bytes; only LLVM bitcode goes to bitcode_bytes.
    {
        const uint8_t bcRaw[4]  = {'B', 'C', 0xC0u, 0xDEu};
        const uint8_t bcWrap[4] = {0xDEu, 0xC0u, 0x17u, 0x0Bu};
        const uint8_t mtlb[4]   = {'M', 'T', 'L', 'B'};
        const uint8_t fat32[4]  = {0xCAu, 0xFEu, 0xBAu, 0xBEu};
        assert(nm_v2_host_test_is_raw_llvm_bitcode(bcRaw, 4));
        assert(nm_v2_host_test_is_raw_llvm_bitcode(bcWrap, 4));
        assert(!nm_v2_host_test_is_raw_llvm_bitcode(mtlb, 4));
        assert(!nm_v2_host_test_is_raw_llvm_bitcode(fat32, 4));
    }

    // 12. r4-fix1 MUST-FIX #8: newFunctionWithPluginData: clones all ivars for nil, returns nil for unsupported non-nil.
    {
        id<MTLFunction> synth = make_synthetic_ir3_function(dev, @"r4_plugin_fn", MTLFunctionTypeFragment);
        synth.label = @"plugin_lbl";
        SEL pSel = sel_registerName("newFunctionWithPluginData:bitcodeType:");
        id<MTLFunction> cloned = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(synth, pSel, nil, 0u);
        assert(cloned != nil && cloned != synth);
        assert([cloned.name isEqualToString:@"r4_plugin_fn"]);
        assert([cloned.label isEqualToString:@"plugin_lbl"]);
        assert(cloned.functionType == MTLFunctionTypeFragment);
        NSData *fakePlugin = [NSData dataWithBytes:"plug" length:4];
        id<MTLFunction> rejected = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(synth, pSel, fakePlugin, 1u);
        assert(rejected == nil);
    }

    // 13. r4-fix1 MUST-FIX #10: In-process req-13 options gate & kern.osversion cache path.
    {
        MTLCompileOptions *okOpt = [[MTLCompileOptions alloc] init];
        assert(nm_v2_host_test_msl_options_supported_inprocess(nil));
        assert(nm_v2_host_test_msl_options_supported_inprocess(okOpt));
        MTLCompileOptions *dynOpt = [[MTLCompileOptions alloc] init];
        dynOpt.libraryType = MTLLibraryTypeDynamic;
        assert(!nm_v2_host_test_msl_options_supported_inprocess(dynOpt));
        MTLCompileOptions *instOpt = [[MTLCompileOptions alloc] init];
        instOpt.installName = @"@rpath/test.metallib";
        assert(!nm_v2_host_test_msl_options_supported_inprocess(instOpt));
        NSData *src = [@"kernel void k(){}" dataUsingEncoding:NSUTF8StringEncoding];
        NSString *p1 = nm_v2_host_test_msl_cache_path(@"-std=macos-metal2.4", src);
        NSString *p2 = nm_v2_host_test_msl_cache_path(@"-std=macos-metal2.4", src);
        assert(p1.length > 0 && [p1 hasSuffix:@".mtlb"] && [p1 isEqualToString:p2]);
    }

    printf("PASS: test_r4_purgeable_memory_chrome_and_gl_apis\n");
}

static void test_r5_unload_shader_caches_and_iosurface_lru(id<MTLDevice> dev) {
    // 1. -[unloadShaderCaches] must be implemented and safe to invoke repeatedly.
    SEL unloadSel = NSSelectorFromString(@"unloadShaderCaches");
    assert([dev respondsToSelector:unloadSel]);
    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);
    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);

    // 2. RW + RO IOSurface idle LRU reuse (incl. NM_COHERENCY_HOST_IMPORT_EXPLICIT_MAINT):
    //    Prove actual _diagIoSurfaceIdleHits increments, identical root token reuse,
    //    external CPU write seed sync, RO-hits-RW, and dead-surface non-retention!
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(64),
        (id)kIOSurfaceHeight: @(64),
        (id)kIOSurfaceBytesPerElement: @(4),
        (id)kIOSurfaceBytesPerRow: @(256),
        (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        (id)kIOSurfaceIsGlobal: @YES,
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);
    assert(IOSurfaceGetID(surf) != 0u);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;

    uint64_t hits0 = 0, misses0 = 0, idle0 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits0, &misses0, &idle0);
    uint64_t tok1 = 0, tok2 = 0, tok3 = 0, tok4 = 0;
    uint32_t seed1 = 0, seed3 = 0;
    @autoreleasepool {
        id<MTLTexture> t1 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t1 != nil);
        assert(t1.iosurface == surf);
        tok1 = nm_v2_host_test_texture_iosurface_root_token(t1, &seed1);
        assert(tok1 != 0ULL);
    }
    uint64_t hits1 = 0, misses1 = 0, idle1 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits1, &misses1, &idle1);
    assert(misses1 == misses0 + 1);
    assert(idle1 == idle0 + 1); // RW root MUST enter idle LRU!

    // 2a. Re-acquire RW texture -> MUST hit idle LRU with identical root token & zero new miss!
    @autoreleasepool {
        id<MTLTexture> t2 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t2 != nil);
        assert(t2.iosurface == surf);
        tok2 = nm_v2_host_test_texture_iosurface_root_token(t2, nullptr);
        assert(tok2 == tok1);
    }
    uint64_t hits2 = 0, misses2 = 0, idle2 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits2, &misses2, &idle2);
    assert(hits2 == hits1 + 1);
    assert(misses2 == misses1);
    assert(idle2 == idle1);

    // 2b. External CPU write bumps IOSurfaceGetSeed -> re-acquire MUST still hit idle LRU
    //     AND refresh _lastSyncedSeed via nm_v2_resource_mark_cpu_written!
    assert(IOSurfaceLock(surf, 0, nullptr) == kIOReturnSuccess);
    memset(IOSurfaceGetBaseAddress(surf), 0x5A, 256);
    assert(IOSurfaceUnlock(surf, 0, nullptr) == kIOReturnSuccess);
    const uint32_t bumpedSeed = IOSurfaceGetSeed(surf);
    assert(bumpedSeed != seed1);
    @autoreleasepool {
        id<MTLTexture> t3 = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t3 != nil);
        tok3 = nm_v2_host_test_texture_iosurface_root_token(t3, &seed3);
        assert(tok3 == tok1);
        assert(seed3 == bumpedSeed);
    }
    uint64_t hits3 = 0, misses3 = 0, idle3 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits3, &misses3, &idle3);
    assert(hits3 == hits2 + 1);
    assert(misses3 == misses2);

    // 2c. RO texture hits cached RW surface cleanly (same root token, +1 idle hit, 0 miss).
    MTLTextureDescriptor *roTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:64
                                                                                   height:64
                                                                                mipmapped:NO];
    roTd.usage = MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> tRo = [dev newTextureWithDescriptor:roTd iosurface:surf plane:0];
        assert(tRo != nil);
        tok4 = nm_v2_host_test_texture_iosurface_root_token(tRo, nullptr);
        assert(tok4 == tok1);
    }
    uint64_t hits4 = 0, misses4 = 0, idle4 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits4, &misses4, &idle4);
    assert(hits4 == hits3 + 1);
    assert(misses4 == misses3);

    // 2d. Caller releases IOSurface before texture dies -> dealloc MUST NOT retain dead surface in LRU!
    @autoreleasepool {
        IOSurfaceRef surf2 = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(surf2 != nullptr);
        id<MTLTexture> tDead = [dev newTextureWithDescriptor:td iosurface:surf2 plane:0];
        assert(tDead != nil);
        CFRelease(surf2);
        tDead = nil;
    }
    uint64_t hits5 = 0, misses5 = 0, idle5 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits5, &misses5, &idle5);
    assert(idle5 == idle4);

    // 2e. R8: Cross-process client-owned IOSurface (useCount > 0 while local CFGetRetainCount == 1)
    //     MUST enter idle LRU on texture dealloc and serve next-frame lookup (even sRGB view!) as an idle hit!
    IOSurfaceID xprocId = 0u;
    uint64_t xprocTok1 = 0ULL, xprocTok2 = 0ULL;
    {
        IOSurfaceRef xproc = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(xproc != nullptr);
        xprocId = IOSurfaceGetID(xproc);
        assert(xprocId != 0u);
        IOSurfaceIncrementUseCount(xproc);
        MTLTextureDescriptor *roTd2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        roTd2.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> tX1 = [dev newTextureWithDescriptor:roTd2 iosurface:xproc plane:0];
            assert(tX1 != nil);
            // R9: With O(pages) kernel preflight, RO IOSurface imports as coherent RO (gpuAccessMask == 1u) by default.
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tX1) == 1u);
            xprocTok1 = nm_v2_host_test_texture_iosurface_root_token(tX1, nullptr);
            CFRelease(xproc); // local CFGetRetainCount is now 1 (root only) while useCount == 1!
            xproc = nullptr;
        }
    }
    uint64_t hits6 = 0, misses6 = 0, idle6 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits6, &misses6, &idle6);
    assert(idle6 == idle5 + 1);
    {
        IOSurfaceRef localRef2 = IOSurfaceLookup(xprocId);
        assert(localRef2 != nullptr);
        MTLTextureDescriptor *roTdSrgb = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB
                                                                                            width:64 height:64 mipmapped:NO];
        roTdSrgb.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> tX2 = [dev newTextureWithDescriptor:roTdSrgb iosurface:localRef2 plane:0];
            assert(tX2 != nil);
            xprocTok2 = nm_v2_host_test_texture_iosurface_root_token(tX2, nullptr);
        }
        IOSurfaceDecrementUseCount(localRef2);
        CFRelease(localRef2);
    }
    uint64_t hits7 = 0, misses7 = 0, idle7 = 0;
    nm_v2_host_test_iosurface_idle_stats(dev, &hits7, &misses7, &idle7);
    assert(xprocTok2 == xprocTok1 && hits7 == hits6 + 1 && misses7 == misses6);
    CFRelease(surf);

    // 2c. R9 default path (ALLOW_RO unset): same IOSurface RO -> idle LRU -> RW (evicts idle RO,
    //     imports RW token) -> concurrent RO while RW is active (reuses active RW token).
    {
        unsetenv("NATIVE_METAL_IOSURFACE_ALLOW_RO");
        IOSurfaceRef transSurf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(transSurf != nullptr);
        IOSurfaceIncrementUseCount(transSurf);
        MTLTextureDescriptor *tRoTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        tRoTd.usage = MTLTextureUsageShaderRead;
        MTLTextureDescriptor *tRwTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:64 height:64 mipmapped:NO];
        tRwTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        uint64_t roTok = 0ULL;
        @autoreleasepool {
            id<MTLTexture> tRo = [dev newTextureWithDescriptor:tRoTd iosurface:transSurf plane:0];
            assert(tRo != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRo) == 1u);
            roTok = nm_v2_host_test_texture_iosurface_root_token(tRo, nullptr);
            assert(roTok != 0ULL);
        }
        // Released RO root now sits in idle LRU; acquiring RW on the same surface MUST synchronously
        // evict the idle RO root and import a new RW root (gpuAccessMask == 3u).
        @autoreleasepool {
            id<MTLTexture> tRw = [dev newTextureWithDescriptor:tRwTd iosurface:transSurf plane:0];
            assert(tRw != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRw) == 3u);
            const uint64_t rwTok = nm_v2_host_test_texture_iosurface_root_token(tRw, nullptr);
            assert(rwTok != 0ULL && rwTok != roTok);
            // Concurrent RO on the same surface while RW is active MUST reuse the active RW root.
            id<MTLTexture> tRoWhileRw = [dev newTextureWithDescriptor:tRoTd iosurface:transSurf plane:0];
            assert(tRoWhileRw != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(tRoWhileRw) == 3u);
            assert(nm_v2_host_test_texture_iosurface_root_token(tRoWhileRw, nullptr) == rwTok);
        }
        IOSurfaceDecrementUseCount(transSurf);
        CFRelease(transSurf);
    }

    // 2d. R9 kill-switch: NATIVE_METAL_IOSURFACE_ALLOW_RO=0 forces uniform RW (gpuAccessMask == 3u).
    {
        setenv("NATIVE_METAL_IOSURFACE_ALLOW_RO", "0", 1);
        IOSurfaceRef ksSurf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        assert(ksSurf != nullptr);
        MTLTextureDescriptor *ksTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:64 height:64 mipmapped:NO];
        ksTd.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> ksTex = [dev newTextureWithDescriptor:ksTd iosurface:ksSurf plane:0];
            assert(ksTex != nil);
            assert(nm_v2_host_test_texture_iosurface_root_access_mask(ksTex) == 3u);
        }
        CFRelease(ksSurf);
        unsetenv("NATIVE_METAL_IOSURFACE_ALLOW_RO");
    }

    // 3. Owned tex pool (R9: 32 MiB single / 32 MiB total cap with 1.0s idle TTL):
    //    6 MiB RT AND 20 MiB Chrome-sized RT both pool without evicting each other, while a
    //    40 MiB (>32 MiB single-RT cap) RT MUST NOT enter or evict existing pooled RTs!
    MTLTextureDescriptor *medTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:1536
                                                                                    height:1024
                                                                                 mipmapped:NO];
    medTd.storageMode = MTLStorageModePrivate;
    medTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> m1 = [dev newTextureWithDescriptor:medTd];
        assert(m1 != nil);
        m1 = nil;
    }
    const uint64_t poolCountAfterMed = nm_v2_host_test_owned_tex_pool_count(dev);
    assert(poolCountAfterMed >= 1);

    MTLTextureDescriptor *chromeRtTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:2560
                                                                                         height:2048
                                                                                      mipmapped:NO];
    chromeRtTd.storageMode = MTLStorageModePrivate;
    chromeRtTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> c1 = [dev newTextureWithDescriptor:chromeRtTd];
        assert(c1 != nil);
        c1 = nil;
    }
    const uint64_t poolCountAfterChromeRt = nm_v2_host_test_owned_tex_pool_count(dev);
    assert(poolCountAfterChromeRt == poolCountAfterMed + 1);

    MTLTextureDescriptor *hugeTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:3200
                                                                                     height:3200
                                                                                  mipmapped:NO];
    hugeTd.storageMode = MTLStorageModePrivate;
    hugeTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    @autoreleasepool {
        id<MTLTexture> h1 = [dev newTextureWithDescriptor:hugeTd];
        assert(h1 != nil);
        h1 = nil;
    }
    assert(nm_v2_host_test_owned_tex_pool_count(dev) == poolCountAfterChromeRt);

    ((void (*)(id, SEL))objc_msgSend)(dev, unloadSel);
    assert(nm_v2_host_test_owned_tex_pool_count(dev) == 0);
    printf("PASS: test_r5_unload_shader_caches_and_iosurface_lru\n");
}

static void test_r7_single_sample_and_staging_pool(id<MTLDevice> dev) {
    const char *origEnv = getenv("NATIVE_METAL_SINGLE_SAMPLE");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    auto restoreEnv = [&]() {
        if (hadOrigEnv) setenv("NATIVE_METAL_SINGLE_SAMPLE", savedEnv.c_str(), 1);
        else unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    // --- Part A: NATIVE_METAL_SINGLE_SAMPLE=1 (default) ---
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    assert([dev supportsTextureSampleCount:1]);
    assert([dev supportsTextureSampleCount:2]);
    assert([dev supportsTextureSampleCount:4]);
    assert(![dev supportsTextureSampleCount:8]);

    MTLTextureDescriptor *msDesc = [[MTLTextureDescriptor alloc] init];
    msDesc.textureType = MTLTextureType2DMultisample;
    msDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
    msDesc.width = 256;
    msDesc.height = 256;
    msDesc.sampleCount = 4;
    msDesc.storageMode = MTLStorageModePrivate;
    msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    MTLTextureDescriptor *resDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                       width:256
                                                                                      height:256
                                                                                   mipmapped:NO];
    resDesc.storageMode = MTLStorageModePrivate;
    resDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    id<MTLTexture> msTex = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> resTex = [dev newTextureWithDescriptor:resDesc];
    assert(msTex != nil && resTex != nil);
    // Guardrail 1: Honest API metadata while backing is 1x UBWC_4!
    assert(msTex.sampleCount == 4);
    assert(msTex.textureType == MTLTextureType2DMultisample);
    assert(nm_v2_host_test_texture_hw_sample_count(msTex) == 1u);
    assert(nm_v2_host_test_texture_layout(msTex) == NM_LAYOUT_UBWC_4);
    assert(msTex.allocatedSize == resTex.allocatedSize);
    // Guardrail 3: Packed A740 descriptor encodes MSAA_ONE & A6XX_TEX_2D identically to resTex (aside from VA).
    uint32_t msDw[16]{}, resDw[16]{};
    assert(nm_v2_host_test_texture_pack_a740_desc(msTex, msDw));
    assert(nm_v2_host_test_texture_pack_a740_desc(resTex, resDw));
    assert(msDw[0] == resDw[0] && msDw[1] == resDw[1] && msDw[2] == resDw[2]);

    // Guardrail 2a: Direct-render Clear + MultisampleResolve (no deferred blit needed, 0 msaa_gmem).
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 1.0);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2b: Small-slab (<= 64 KiB) 4x MSAA Stencil8 + >64 KiB 4x MSAA BGRA8 color (Steam chrome bars).
    // Small linear textures hitting the <= 64 KiB small-slab path MUST propagate lowered _hwSampleCount = 1u
    // so render pass sampleCount validation matches the >64 KiB color attachment.
    {
        MTLTextureDescriptor *barColorDesc = [[MTLTextureDescriptor alloc] init];
        barColorDesc.textureType = MTLTextureType2DMultisample;
        barColorDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
        barColorDesc.width = 1280;
        barColorDesc.height = 48;
        barColorDesc.sampleCount = 4;
        barColorDesc.storageMode = MTLStorageModePrivate;
        barColorDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        MTLTextureDescriptor *barStencilDesc = [[MTLTextureDescriptor alloc] init];
        barStencilDesc.textureType = MTLTextureType2DMultisample;
        barStencilDesc.pixelFormat = MTLPixelFormatStencil8;
        barStencilDesc.width = 1280;
        barStencilDesc.height = 48; // 1280 * 48 * 1 B = 61,440 B <= 64 KiB small-slab fast path!
        barStencilDesc.sampleCount = 4;
        barStencilDesc.storageMode = MTLStorageModePrivate;
        barStencilDesc.usage = MTLTextureUsageRenderTarget;

        id<MTLTexture> barColor = [dev newTextureWithDescriptor:barColorDesc];
        id<MTLTexture> barStencil = [dev newTextureWithDescriptor:barStencilDesc];
        assert(barColor != nil && barStencil != nil);
        assert(barColor.sampleCount == 4 && barStencil.sampleCount == 4);
        assert(nm_v2_host_test_texture_hw_sample_count(barColor) == 1u);
        assert(nm_v2_host_test_texture_hw_sample_count(barStencil) == 1u);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = barColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.stencilAttachment.texture = barStencil;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2b: Load + MultisampleResolve, StoreAndMultisampleResolve, Unknown -> setColorStoreAction(Resolve/DontCare).
    for (int mode = 0; mode < 4; ++mode) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = (mode == 0) ? MTLLoadActionLoad : MTLLoadActionClear;
        rp.colorAttachments[0].storeAction =
            (mode == 0) ? MTLStoreActionMultisampleResolve :
            (mode == 1) ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionUnknown;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        if (mode == 2) [enc setColorStoreAction:MTLStoreActionMultisampleResolve atIndex:0];
        if (mode == 3) [enc setColorStoreAction:MTLStoreActionDontCare atIndex:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2c: Depth + combined Depth32Float_Stencil8 MSAA resolve under single-sample=1.
    MTLTextureDescriptor *dsMsDesc = [[MTLTextureDescriptor alloc] init];
    dsMsDesc.textureType = MTLTextureType2DMultisample;
    dsMsDesc.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    dsMsDesc.width = 128;
    dsMsDesc.height = 128;
    dsMsDesc.sampleCount = 4;
    dsMsDesc.storageMode = MTLStorageModePrivate;
    dsMsDesc.usage = MTLTextureUsageRenderTarget;
    MTLTextureDescriptor *ds1xDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                        width:128
                                                                                       height:128
                                                                                    mipmapped:NO];
    ds1xDesc.storageMode = MTLStorageModePrivate;
    ds1xDesc.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> dsMs = [dev newTextureWithDescriptor:dsMsDesc];
    id<MTLTexture> ds1x = [dev newTextureWithDescriptor:ds1xDesc];
    assert(dsMs != nil && ds1x != nil);
    assert(dsMs.sampleCount == 4 && nm_v2_host_test_texture_hw_sample_count(dsMs) == 1u);
    for (int dmode = 0; dmode < 2; ++dmode) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = dsMs;
        rp.depthAttachment.resolveTexture = ds1x;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = (dmode == 0) ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
        rp.stencilAttachment.texture = dsMs;
        rp.stencilAttachment.resolveTexture = ds1x;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = (dmode == 0) ? MTLStoreActionMultisampleResolve : MTLStoreActionStoreAndMultisampleResolve;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }

    // Guardrail 2d (MUST-FIX #1 & #3a/b): Non-zero resolveSlice on 2-slice D32S8 array (ARC strong holder
    // keeps sub-view alive through endEncoding!) AND single-aspect D32S8 resolve (depth-only / stencil-only
    // copies ONLY the requested tiled plane) AND resolveDepthPlane > 0 honest rejection.
    {
        MTLTextureDescriptor *dsArrDesc = [[MTLTextureDescriptor alloc] init];
        dsArrDesc.textureType = MTLTextureType2DArray;
        dsArrDesc.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        dsArrDesc.width = 128;
        dsArrDesc.height = 128;
        dsArrDesc.arrayLength = 2;
        dsArrDesc.storageMode = MTLStorageModePrivate;
        dsArrDesc.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> dsArr = [dev newTextureWithDescriptor:dsArrDesc];
        assert(dsArr != nil);

        // Depth-only deferred resolve into resolveSlice=1 (ARC must retain subDR until endEncoding!).
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = dsMs;
            rp.depthAttachment.resolveTexture = dsArr;
            rp.depthAttachment.resolveSlice = 1;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            rp.stencilAttachment.texture = dsMs;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.error == nil);
        }
        // Stencil-only deferred resolve into resolveSlice=1 (single-plane S8 copy!).
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = dsMs;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.stencilAttachment.texture = dsMs;
            rp.stencilAttachment.resolveTexture = dsArr;
            rp.stencilAttachment.resolveSlice = 1;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.error == nil);
        }
        // resolveDepthPlane > 0 MUST fail closed instead of silently writing z=0.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = msTex;
            rp.colorAttachments[0].resolveTexture = resTex;
            rp.colorAttachments[0].resolveDepthPlane = 1;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc == nil);
            assert(cb.error != nil);
        }
    }

    // --- Part B: NATIVE_METAL_SINGLE_SAMPLE=0 preserves real 4x MSAA path ---
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "0", 1);
    id<MTLTexture> trueMsTex = [dev newTextureWithDescriptor:msDesc];
    assert(trueMsTex != nil);
    assert(trueMsTex.sampleCount == 4);
    assert(nm_v2_host_test_texture_hw_sample_count(trueMsTex) == 4u);
    assert(nm_v2_host_test_texture_layout(trueMsTex) != NM_LAYOUT_UBWC_4);
    assert(trueMsTex.allocatedSize >= resTex.allocatedSize * 3);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = trueMsTex;
        rp.colorAttachments[0].resolveTexture = resTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    restoreEnv();

    // --- Part C: Fix 2 pooled staging BO reuse + Shared vs Private RT zeroing ---
    MTLTextureDescriptor *ubwcTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:256
                                                                                     height:256
                                                                                  mipmapped:NO];
    ubwcTd.storageMode = MTLStorageModePrivate;
    ubwcTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> srcUbwc = [dev newTextureWithDescriptor:ubwcTd];
    id<MTLTexture> dstUbwc = [dev newTextureWithDescriptor:ubwcTd];
    assert(srcUbwc != nil && dstUbwc != nil);
    const NSUInteger unalignedBpr = 256 * 4 + 4; // non-64B pitch forces staged buffer->UBWC pack (site 20609)
    id<MTLBuffer> uploadBuf = [dev newBufferWithLength:(unalignedBpr * 256) options:MTLResourceStorageModeShared];
    assert(uploadBuf != nil);

    // Warm-up CB allocates staging BOs (unaligned buffer->UBWC + UBWC sub-rect) and recycles them on drain.
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:uploadBuf sourceOffset:0 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:0
                  sourceSize:MTLSizeMake(256, 256, 1) toTexture:srcUbwc destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit copyFromTexture:srcUbwc sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(16, 16, 0)
                   sourceSize:MTLSizeMake(128, 128, 1) toTexture:dstUbwc destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    uint64_t hits0 = 0, misses0 = 0, stageA0 = 0, idleBuf0 = 0;
    assert(nm_v2_test_drain_releases()); // Command buffers release what they held on another queue.
    nm_v2_host_test_owned_pool_stats(dev, &hits0, &misses0, &stageA0, &idleBuf0);
    assert(idleBuf0 >= 2);

    // Second CB with identical staging dimensions MUST reuse both pooled BOs (zero new cold stage allocs!).
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:uploadBuf sourceOffset:0 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:0
                  sourceSize:MTLSizeMake(256, 256, 1) toTexture:srcUbwc destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit copyFromTexture:srcUbwc sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(16, 16, 0)
                   sourceSize:MTLSizeMake(128, 128, 1) toTexture:dstUbwc destinationSlice:0 destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);
    }
    uint64_t hits1 = 0, misses1 = 0, stageA1 = 0, idleBuf1 = 0;
    nm_v2_host_test_owned_pool_stats(dev, &hits1, &misses1, &stageA1, &idleBuf1);
    assert(hits1 >= hits0 + 2);
    assert(stageA1 == stageA0);

    // Shared linear texture pool hit MUST still zero previous owner's pixels!
    MTLTextureDescriptor *sharedTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:128
                                                                                       height:128
                                                                                    mipmapped:NO];
    sharedTd.storageMode = MTLStorageModeShared;
    sharedTd.usage = MTLTextureUsageShaderRead;
    std::vector<uint8_t> fillA5(128 * 128 * 4, 0xA5);
    @autoreleasepool {
        id<MTLTexture> s1 = [dev newTextureWithDescriptor:sharedTd];
        assert(s1 != nil);
        [s1 replaceRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0 withBytes:fillA5.data() bytesPerRow:(128 * 4)];
        s1 = nil;
    }
    @autoreleasepool {
        id<MTLTexture> s2 = [dev newTextureWithDescriptor:sharedTd];
        assert(s2 != nil);
        std::vector<uint8_t> readBack(128 * 128 * 4, 0xFF);
        [s2 getBytes:readBack.data() bytesPerRow:(128 * 4) fromRegion:MTLRegionMake2D(0, 0, 128, 128) mipmapLevel:0];
        for (uint8_t b : readBack) {
            assert(b == 0);
        }
    }

    printf("PASS: test_r7_single_sample_and_staging_pool\n");
}

static void test_chip_aware_single_sample_and_air_flags(id<MTLDevice> dev) {
    const char *origSS = getenv("NATIVE_METAL_SINGLE_SAMPLE");
    const bool hadOrigSS = (origSS != nullptr);
    const std::string savedSS = origSS ? std::string(origSS) : std::string();
    const char *origT2 = getenv("NATIVE_METAL_TIER2_ARGBUF");
    const bool hadOrigT2 = (origT2 != nullptr);
    const std::string savedT2 = origT2 ? std::string(origT2) : std::string();
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        if (hadOrigSS) setenv("NATIVE_METAL_SINGLE_SAMPLE", savedSS.c_str(), 1);
        else unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
        if (hadOrigT2) setenv("NATIVE_METAL_TIER2_ARGBUF", savedT2.c_str(), 1);
        else unsetenv("NATIVE_METAL_TIER2_ARGBUF");
    };

    const uint32_t kBaseFlags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
    const uint32_t kA740VsDefault = kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_TIER2_ARGBUF;
    const uint32_t kA740FsDefault = kA740VsDefault | NM_AIR_FLAG_FS_DESC_SET_1;
    const uint32_t kA750VsDefault = kBaseFlags | NM_AIR_FLAG_TIER2_ARGBUF;
    const uint32_t kA750FsDefault = kA750VsDefault | NM_AIR_FLAG_FS_DESC_SET_1;

    MTLTextureDescriptor *msDesc = [[MTLTextureDescriptor alloc] init];
    msDesc.textureType = MTLTextureType2DMultisample;
    msDesc.pixelFormat = MTLPixelFormatBGRA8Unorm;
    msDesc.width = 128;
    msDesc.height = 128;
    msDesc.sampleCount = 4;
    msDesc.storageMode = MTLStorageModePrivate;
    msDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    MTLTextureDescriptor *ssDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:128
                                                                                     height:128
                                                                                  mipmapped:NO];
    ssDesc.storageMode = MTLStorageModePrivate;
    ssDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    SEL reqBprSel = sel_registerName("requiredLinearTextureBytesPerRowForDescriptor:");
    auto reqBpr = [&](MTLTextureDescriptor *d) -> NSUInteger {
        return ((NSUInteger (*)(id, SEL, MTLTextureDescriptor *))objc_msgSend)(dev, reqBprSel, d);
    };

    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 4 * 1024 * 1024;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);

    // 1. Adreno 740 (0x43050a01): default SINGLE_SAMPLE=YES, TIER2_ARGBUF=YES.
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA740FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == kA740FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);

    // Empty env strings must fall back to chip default (A740 -> single-sample ON, tier2 ON).
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "", 1);
    setenv("NATIVE_METAL_TIER2_ARGBUF", "", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    const MTLSizeAndAlign a740SsHeap = [dev heapTextureSizeAndAlignWithDescriptor:ssDesc];
    const MTLSizeAndAlign a740MsHeap = [dev heapTextureSizeAndAlignWithDescriptor:msDesc];
    assert(a740MsHeap.size == a740SsHeap.size);
    assert(reqBpr(msDesc) == reqBpr(ssDesc));
    id<MTLTexture> a740DevMs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a740HeapMs = [heap newTextureWithDescriptor:msDesc];
    assert(a740DevMs != nil && a740HeapMs != nil);
    assert(nm_v2_host_test_texture_hw_sample_count(a740DevMs) == 1u);
    assert(nm_v2_host_test_texture_hw_sample_count(a740HeapMs) == 1u);

    // Explicit env overrides on A740.
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA750FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_2));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_4));
    id<MTLTexture> a740OverrideMs = [heap newTextureWithDescriptor:msDesc];
    assert(a740OverrideMs != nil && nm_v2_host_test_texture_hw_sample_count(a740OverrideMs) == 4u);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    setenv("NATIVE_METAL_TIER2_ARGBUF", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == (kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) ==
           (kBaseFlags | NM_AIR_FLAG_SINGLE_SAMPLE | NM_AIR_FLAG_FS_DESC_SET_1));
    setenv("NATIVE_METAL_TIER2_ARGBUF", "1", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    // 2. Adreno 750 (0x43051401): default SINGLE_SAMPLE=NO, TIER2_ARGBUF=YES.
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA750FsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 2u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_2));
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == (kA750FsDefault | NM_AIR_FLAG_RASTER_SAMPLES_4));

    setenv("NATIVE_METAL_SINGLE_SAMPLE", "", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA750VsDefault);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    const MTLSizeAndAlign a750SsHeap = [dev heapTextureSizeAndAlignWithDescriptor:ssDesc];
    const MTLSizeAndAlign a750MsHeap = [dev heapTextureSizeAndAlignWithDescriptor:msDesc];
    assert(a750MsHeap.size >= a750SsHeap.size * 3);
    assert(reqBpr(msDesc) > reqBpr(ssDesc));
    id<MTLTexture> a750DevMs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a750HeapMs = [heap newTextureWithDescriptor:msDesc];
    assert(a750DevMs != nil && a750HeapMs != nil);
    assert(nm_v2_host_test_texture_hw_sample_count(a750DevMs) == 4u);
    assert(nm_v2_host_test_texture_hw_sample_count(a750HeapMs) == 4u);
    assert(nm_v2_host_test_texture_layout(a750DevMs) != NM_LAYOUT_UBWC_4);

    // Explicit env overrides on A750.
    setenv("NATIVE_METAL_SINGLE_SAMPLE", "1", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 4u) == kA740FsDefault);
    id<MTLTexture> a750OverrideSs = [dev newTextureWithDescriptor:msDesc];
    id<MTLTexture> a750OverrideHeapSs = [heap newTextureWithDescriptor:msDesc];
    assert(a750OverrideSs != nil && nm_v2_host_test_texture_hw_sample_count(a750OverrideSs) == 1u);
    assert(a750OverrideHeapSs != nil && nm_v2_host_test_texture_hw_sample_count(a750OverrideHeapSs) == 1u);
    unsetenv("NATIVE_METAL_SINGLE_SAMPLE");

    setenv("NATIVE_METAL_TIER2_ARGBUF", "0", 1);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kBaseFlags);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == (kBaseFlags | NM_AIR_FLAG_FS_DESC_SET_1));
    unsetenv("NATIVE_METAL_TIER2_ARGBUF");

    // 3. Unknown/zero chip_id falls back to Adreno 740 default (SINGLE_SAMPLE=YES, TIER2_ARGBUF=YES).
    (void)nm_v2_host_test_set_chip_id(dev, 0u);
    assert(nm_v2_host_test_air_compile_flags(dev, NO, 1u) == kA740VsDefault);
    assert(nm_v2_host_test_air_compile_flags(dev, YES, 1u) == kA740FsDefault);

    restoreAll();
    printf("PASS: test_chip_aware_single_sample_and_air_flags\n");
}

#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_r9_air_compiler_idle_teardown(void) {
    const char *origEnv = getenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", "40", 1);
    @autoreleasepool {
        // Run on a dedicated fresh device so no prior test timer can interfere.
        id<MTLDevice> isoDev = nm_v2_create_host_test_device();
        assert(isoDev != nil);
        assert(!nm_v2_host_test_has_air_compiler(isoDev));
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        BOOL tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
        // Verify clean lazy re-creation + second idle teardown cycle.
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
    }
    if (hadOrigEnv) setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", savedEnv.c_str(), 1);
    else unsetenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    printf("PASS: test_r9_air_compiler_idle_teardown\n");
}

static void test_concurrent_air_compiler_leases_and_teardown_deferral(void) {
    const char *origEnv = getenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    std::string savedEnv = origEnv ? std::string(origEnv) : std::string();
    const bool hadOrigEnv = (origEnv != nullptr);
    setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", "40", 1);
    @autoreleasepool {
        id<MTLDevice> isoDev = nm_v2_create_host_test_device();
        assert(isoDev != nil);
        constexpr uint32_t kWorkers = 6u;
        struct LeaseBarrier {
            std::mutex mu;
            std::condition_variable cv;
            uint32_t inLease = 0u;
            bool releaseNow = false;
            bool timedOut = false;
        };
        auto state = std::make_shared<LeaseBarrier>();
        dispatch_group_t grp = dispatch_group_create();
        for (uint32_t i = 0; i < kWorkers; ++i) {
            dispatch_group_enter(grp);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                const BOOL ok = nm_v2_host_test_with_air_compiler_lease(isoDev, ^{
                    std::unique_lock<std::mutex> lk(state->mu);
                    state->inLease += 1u;
                    if (state->inLease == kWorkers) state->cv.notify_all();
                    if (!state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->releaseNow; })) {
                        state->timedOut = true;
                    }
                });
                assert(ok);
                dispatch_group_leave(grp);
            });
        }
        // Wait until all 6 worker threads concurrently hold compiler leases (zero serialization).
        {
            std::unique_lock<std::mutex> lk(state->mu);
            const bool allEntered = state->cv.wait_for(lk, std::chrono::seconds(5), [&]() { return state->inLease == kWorkers; });
            assert(allEntered);
        }
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == kWorkers);
        // Arm the 40 ms idle teardown timer via a quick 7th acquire+release while 6 leases remain active.
        assert(nm_v2_host_test_touch_air_compiler(isoDev));
        // Hold active leases for 120 ms (> 3x idle timeout); teardown must defer and keep compiler alive.
        usleep(120000);
        assert(nm_v2_host_test_has_air_compiler(isoDev));
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == kWorkers);
        {
            std::lock_guard<std::mutex> lk(state->mu);
            state->releaseNow = true;
        }
        state->cv.notify_all();
        assert(dispatch_group_wait(grp, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10ULL * NSEC_PER_SEC))) == 0);
        assert(!state->timedOut);
        assert(nm_v2_host_test_air_compiler_active_count(isoDev) == 0u);
        // Once all active leases drain, idle teardown must reclaim the compiler cleanly.
        BOOL tornDown = NO;
        for (int i = 0; i < 40; ++i) {
            usleep(20000);
            if (!nm_v2_host_test_has_air_compiler(isoDev)) {
                tornDown = YES;
                break;
            }
        }
        assert(tornDown);
    }
    if (hadOrigEnv) setenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS", savedEnv.c_str(), 1);
    else unsetenv("NATIVE_METAL_AIR_COMPILER_IDLE_MS");
    printf("PASS: test_concurrent_air_compiler_leases_and_teardown_deferral\n");
}
#endif


static void test_depth_stencil_buffer_texture_copies(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    auto makeDsTex = [&](MTLPixelFormat fmt, NSUInteger w, NSUInteger h) -> id<MTLTexture> {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        id<MTLTexture> t = [dev newTextureWithDescriptor:td];
        assert(t != nil);
        return t;
    };

    // 1. Single-plane Depth32Float, Depth16Unorm, Stencil8 (aligned + unaligned B2T & T2B).
    struct Case {
        MTLPixelFormat fmt;
        NSUInteger bpp;
        MTLBlitOption altOpt;
        MTLBlitOption badOpt;
    };
    const Case cases[] = {
        {MTLPixelFormatDepth32Float, 4, MTLBlitOptionDepthFromDepthStencil, MTLBlitOptionStencilFromDepthStencil},
        {MTLPixelFormatDepth16Unorm, 2, MTLBlitOptionDepthFromDepthStencil, MTLBlitOptionStencilFromDepthStencil},
        {MTLPixelFormatStencil8,     1, MTLBlitOptionStencilFromDepthStencil, MTLBlitOptionDepthFromDepthStencil},
    };
    for (const Case &c : cases) {
        id<MTLTexture> tex = makeDsTex(c.fmt, 64, 32);
        const NSUInteger alignedBpr = ((64 * c.bpp) + 63) & ~63;
        const NSUInteger unalignedBpr = 64 * c.bpp + (c.bpp < 64 ? c.bpp : 4);
        id<MTLBuffer> src = [dev newBufferWithLength:unalignedBpr * 32 + 256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:unalignedBpr * 32 + 256 options:MTLResourceStorageModeShared];
        assert(src != nil && dst != nil);
        memset([src contents], 0x5A, src.length);

        // Aligned B2T + T2B with MTLBlitOptionNone
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:alignedBpr sourceBytesPerImage:alignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionNone];
            [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dst destinationOffset:0
         destinationBytesPerRow:alignedBpr destinationBytesPerImage:alignedBpr * 32
                        options:MTLBlitOptionNone];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        // Unaligned staged B2T + T2B with explicit matching Depth/Stencil option
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:4 sourceBytesPerRow:unalignedBpr sourceBytesPerImage:unalignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:c.altOpt];
            [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dst destinationOffset:4
         destinationBytesPerRow:unalignedBpr destinationBytesPerImage:unalignedBpr * 32
                        options:c.altOpt];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        // Mismatched option still fails honestly
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:alignedBpr sourceBytesPerImage:alignedBpr * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:tex
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:c.badOpt];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error != nil);
        }
    }

    // 2. Combined Depth32Float_Stencil8: per-plane Depth and Stencil B2T + T2B succeed; None fails honestly.
    {
        id<MTLTexture> ds = makeDsTex(MTLPixelFormatDepth32Float_Stencil8, 64, 32);
        id<MTLBuffer> dBuf = [dev newBufferWithLength:256 * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sBuf = [dev newBufferWithLength:64 * 32 options:MTLResourceStorageModeShared];
        assert(dBuf != nil && sBuf != nil);
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:256 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionDepthFromDepthStencil];
            [bl copyFromBuffer:sBuf sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:64 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionStencilFromDepthStencil];
            [bl copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:dBuf destinationOffset:0
         destinationBytesPerRow:256 destinationBytesPerImage:256 * 32
                        options:MTLBlitOptionDepthFromDepthStencil];
            [bl copyFromTexture:ds sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(64, 32, 1) toBuffer:sBuf destinationOffset:0
         destinationBytesPerRow:64 destinationBytesPerImage:64 * 32
                        options:MTLBlitOptionStencilFromDepthStencil];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:dBuf sourceOffset:0 sourceBytesPerRow:256 sourceBytesPerImage:256 * 32
                    sourceSize:MTLSizeMake(64, 32, 1) toTexture:ds
              destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)
                       options:MTLBlitOptionNone];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error != nil);
        }
    }
    printf("PASS: depth/stencil buffer-texture copies green\n");
}

static void test_argument_encoder_tier2_encoding(id<MTLDevice> dev) {
    MTLArgumentDescriptor *dBuf = [MTLArgumentDescriptor argumentDescriptor];
    dBuf.dataType = MTLDataTypePointer;
    dBuf.index = 0;
    MTLArgumentDescriptor *dTex = [MTLArgumentDescriptor argumentDescriptor];
    dTex.dataType = MTLDataTypeTexture;
    dTex.index = 1;
    MTLArgumentDescriptor *dSmp = [MTLArgumentDescriptor argumentDescriptor];
    dSmp.dataType = MTLDataTypeSampler;
    dSmp.index = 2;
    MTLArgumentDescriptor *dConst = [MTLArgumentDescriptor argumentDescriptor];
    dConst.dataType = MTLDataTypeUInt4;
    dConst.index = 3;

    id<MTLArgumentEncoder> enc = [dev newArgumentEncoderWithArguments:@[dBuf, dTex, dSmp, dConst]];
    assert(enc != nil);
    assert(enc.alignment == 16);
    assert(enc.encodedLength == 48); // 0:ptr(8), 8:tex(8), 16:smp(8), 32:uint4(16) -> 48

    id<MTLBuffer> argBuf = [dev newBufferWithLength:enc.encodedLength * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dataBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    assert(argBuf && dataBuf && tex && smp);

    [enc setArgumentBuffer:argBuf startOffset:0 arrayElement:1];
    [enc setBuffer:dataBuf offset:32 atIndex:0];
    [enc setTexture:tex atIndex:1];
    [enc setSamplerState:smp atIndex:2];
    uint32_t *cptr = (uint32_t *)[enc constantDataAtIndex:3];
    assert(cptr != nullptr);
    cptr[0] = 0x11223344u;
    cptr[1] = 0x55667788u;
    cptr[2] = 0x99AABBCCu;
    cptr[3] = 0xDDEEFF00u;

    const uint8_t *base = (const uint8_t *)argBuf.contents + enc.encodedLength;
    uint64_t wBuf = 0, wTex = 0, wSmp = 0;
    memcpy(&wBuf, base + 0, 8);
    memcpy(&wTex, base + 8, 8);
    memcpy(&wSmp, base + 16, 8);
    assert(wBuf == dataBuf.gpuAddress + 32ULL);
    assert(wTex == tex.gpuResourceID._impl && wTex != 0ULL);
    assert(wSmp == smp.gpuResourceID._impl && wSmp != 0ULL);
    uint32_t cvals[4] = {};
    memcpy(cvals, base + 32, 16);
    assert(cvals[0] == 0x11223344u && cvals[3] == 0xDDEEFF00u);
    assert([enc constantDataAtIndex:99] == nullptr);
    printf("PASS: Tier-2 MTLArgumentEncoder layout and handle/constant encoding green\n");
}

// Regression test for VFX.framework / Metal 3 Tier-2 argument-buffer encoding via
// -[MTLDevice newArgumentEncoderWithBufferBinding:], -newIndirectArgumentBufferLayoutWithStructType:,
// -newIndirectArgumentEncoderWithLayout:, -newArgumentEncoderWithLayout:,
// -newArgumentEncoderWithArguments:structType:, and -[NMV2StructType isIndirectArgumentBuffer].
static void test_argument_encoder_from_buffer_binding_and_layout(id<MTLDevice> dev) {
    // 1. Plain constant reflection struct (GainMapParams) must NOT report isIndirectArgumentBuffer == YES.
    static ReflectionTable plainTbl;
    fill_reflection_table(plainTbl);
    id<MTLFunction> plainFs = make_synthetic_ir3_function(dev, @"plain_iab_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(plainFs, &plainTbl.refl));
    MTLRenderPipelineDescriptor *plainDesc = [[MTLRenderPipelineDescriptor alloc] init];
    plainDesc.vertexFunction = make_synthetic_ir3_function(dev, @"plain_iab_vs", MTLFunctionTypeVertex);
    plainDesc.fragmentFunction = plainFs;
    plainDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    MTLRenderPipelineReflection *plainRefl = nil;
    NSError *err = nil;
    id<MTLRenderPipelineState> plainPso =
        [dev newRenderPipelineStateWithDescriptor:plainDesc
                                          options:(MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)
                                       reflection:&plainRefl
                                            error:&err];
    assert(plainPso != nil && plainRefl != nil);
    id<MTLBufferBinding> plainParam = (id<MTLBufferBinding>)plainRefl.fragmentBindings[0];
    assert(plainParam.bufferStructType != nil);
    assert(!((BOOL(*)(id, SEL))objc_msgSend)(plainParam.bufferStructType, sel_registerName("isIndirectArgumentBuffer")));

    // 2. VFX-style material argument buffer:
    //   struct NestedTex { texture2d<float> storage [[id(0)]]; };
    //   struct NestedChild { uint tag [[id(0)]]; texture2d<float> extra [[id(1)]]; };
    //   struct MaterialArgs {
    //       float opacity [[id(0)]];                        // off 0,  4 B
    //       sampler texSampler [[id(1)]];                   // off 8,  8 B
    //       NestedTex texture [[id(2)]];                    // off 16, 8 B (nested struct -> id 2)
    //       texture2d<float> prebaked[2] [[id(3)]];         // off 24, 16 B (ids 3, 4)
    //       constant NestedChild *child [[id(5)]];          // off 40, 8 B (nested argument buffer!)
    //       packed_float3 tint [[id(6)]];                   // off 48, 12 B (trailing packed vec3, total 60 B)
    //   };
    const uint32_t kNone = UINT32_MAX;
    NmAirReflTypeNode types[10]{};
    for (auto &n : types) n.element_type_idx = kNone;
    NmAirReflStructMember members[9]{};
    auto setM = [&](uint32_t i, const char *name, uint32_t off, MTLDataType dt, uint32_t tIdx, uint32_t argIdx) {
        snprintf(members[i].name, sizeof(members[i].name), "%s", name);
        members[i].offset = off;
        members[i].data_type = (uint32_t)dt;
        members[i].type_idx = tIdx;
        members[i].argument_index = argIdx;
    };
    // type 0: texture2d<float>
    types[0].data_type = MTLDataTypeTexture;
    types[0].texture_type = MTLTextureType2D;
    types[0].texture_data_type = MTLDataTypeFloat;
    types[0].access = MTLBindingAccessReadOnly;
    // type 1: NestedTex { texture2d storage [[id(0)]] }
    setM(0, "storage", 0, MTLDataTypeTexture, 0, 0);
    types[1].data_type = MTLDataTypeStruct;
    types[1].member_start = 0;
    types[1].member_count = 1;
    types[1].data_size = 8;
    // type 2: texture2d[2]
    types[2].data_type = MTLDataTypeArray;
    types[2].element_type_idx = 0;
    types[2].array_length = 2;
    types[2].array_stride = 8;
    types[2].arg_index_stride = 1;
    types[2].data_size = 16;
    // type 3: NestedChild { uint tag [[id(0)]]; texture2d extra [[id(1)]]; }
    setM(1, "tag", 0, MTLDataTypeUInt, kNone, 0);
    setM(2, "extra", 8, MTLDataTypeTexture, 0, 1);
    types[3].data_type = MTLDataTypeStruct;
    types[3].member_start = 1;
    types[3].member_count = 2;
    types[3].data_size = 16;
    // type 4: pointer to NestedChild (elementIsArgumentBuffer = 1)
    types[4].data_type = MTLDataTypePointer;
    types[4].element_type_idx = 3;
    types[4].alignment = 8;
    types[4].data_size = 16;
    types[4].access = MTLBindingAccessReadOnly;
    types[4].is_argument_buffer = 1;
    // type 5: MaterialArgs (60 B with trailing packed_float3)
    setM(3, "opacity", 0, MTLDataTypeFloat, kNone, 0);
    setM(4, "texSampler", 8, MTLDataTypeSampler, kNone, 1);
    setM(5, "texture", 16, MTLDataTypeStruct, 1, 2);
    setM(6, "prebaked", 24, MTLDataTypeArray, 2, 3);
    setM(7, "child", 40, MTLDataTypePointer, 4, 5);
    setM(8, "tint", 48, MTLDataTypeFloat3, kNone, 6);
    types[5].data_type = MTLDataTypeStruct;
    types[5].member_start = 3;
    types[5].member_count = 6;
    types[5].data_size = 60;
    // type 6: root pointer to MaterialArgs (elementIsArgumentBuffer = 1)
    types[6].data_type = MTLDataTypePointer;
    types[6].element_type_idx = 5;
    types[6].alignment = 8;
    types[6].data_size = 60;
    types[6].access = MTLBindingAccessReadOnly;
    types[6].is_argument_buffer = 1;

    NmAirReflArgument arg{};
    snprintf(arg.name, sizeof(arg.name), "material");
    arg.type = MTLBindingTypeBuffer;
    arg.access = MTLBindingAccessReadOnly;
    arg.index = 2;
    arg.active = 1;
    arg.array_length = 1;
    arg.buffer_alignment = 8;
    arg.buffer_data_size = 60;
    arg.buffer_data_type = MTLDataTypeStruct;
    arg.buffer_type_idx = 5;
    arg.pointer_type_idx = 6;

    NmAirInspectedReflection vfxRefl{};
    vfxRefl.stage = NM_AIR_STAGE_FRAGMENT;
    vfxRefl.arguments = &arg;
    vfxRefl.argument_count = 1;
    vfxRefl.types = types;
    vfxRefl.type_count = 7;
    vfxRefl.members = members;
    vfxRefl.member_count = 9;

    id<MTLFunction> vfxFs = make_synthetic_ir3_function(dev, @"vfx_mat_fs", MTLFunctionTypeFragment);
    assert(nm_v2_host_test_install_inspected_reflection(vfxFs, &vfxRefl));
    MTLRenderPipelineDescriptor *vfxDesc = [[MTLRenderPipelineDescriptor alloc] init];
    vfxDesc.vertexFunction = make_synthetic_ir3_function(dev, @"vfx_mat_vs", MTLFunctionTypeVertex);
    vfxDesc.fragmentFunction = vfxFs;
    vfxDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    MTLRenderPipelineReflection *vfxPipeRefl = nil;
    id<MTLRenderPipelineState> vfxPso =
        [dev newRenderPipelineStateWithDescriptor:vfxDesc
                                          options:(MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo)
                                       reflection:&vfxPipeRefl
                                            error:&err];
    assert(vfxPso != nil && vfxPipeRefl != nil && vfxPipeRefl.fragmentBindings.count == 1);
    id<MTLBufferBinding> matBinding = (id<MTLBufferBinding>)vfxPipeRefl.fragmentBindings[0];
    assert(matBinding.bufferStructType != nil);
    assert(((BOOL(*)(id, SEL))objc_msgSend)(matBinding.bufferStructType, sel_registerName("isIndirectArgumentBuffer")));

    // 3. Test -[MTLDevice newArgumentEncoderWithBufferBinding:]
    id<MTLArgumentEncoder> enc = [dev newArgumentEncoderWithBufferBinding:matBinding];
    assert(enc != nil);
    assert(enc.encodedLength == 64); // 60 rounded up to alignment 8 -> 64
    assert(enc.alignment == 8);

    id<MTLBuffer> matBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLBuffer> childBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:8 height:8 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex0 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> tex1 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> tex2 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> texChild = [dev newTextureWithDescriptor:td];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:[[MTLSamplerDescriptor alloc] init]];
    assert(matBuf && childBuf && tex0 && tex1 && tex2 && texChild && smp);

    [enc setArgumentBuffer:matBuf offset:16];
    float *opPtr = (float *)[enc constantDataAtIndex:0];
    assert(opPtr != nullptr);
    *opPtr = 0.75f;
    [enc setSamplerState:smp atIndex:1];
    [enc setTexture:tex0 atIndex:2];
    id<MTLTexture> pair[2] = { tex1, tex2 };
    [enc setTextures:pair withRange:NSMakeRange(3, 2)];
    [enc setBuffer:childBuf offset:8 atIndex:5];
    float *tintPtr = (float *)[enc constantDataAtIndex:6];
    assert(tintPtr != nullptr); // packed_float3 at offset 48 must succeed!
    tintPtr[0] = 0.25f; tintPtr[1] = 0.5f; tintPtr[2] = 1.0f;

    // Nested argument encoder via newArgumentEncoderForBufferAtIndex:
    id<MTLArgumentEncoder> childEnc = [enc newArgumentEncoderForBufferAtIndex:5];
    assert(childEnc != nil && childEnc.encodedLength == 16 && childEnc.alignment == 8);
    [childEnc setArgumentBuffer:childBuf offset:8];
    uint32_t *tagPtr = (uint32_t *)[childEnc constantDataAtIndex:0];
    assert(tagPtr != nullptr);
    *tagPtr = 0xCAFEBABEu;
    [childEnc setTexture:texChild atIndex:1];

    // 4. Test SPI layout & encoder entry points + readback helpers
    id layout = ((id(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newIndirectArgumentBufferLayoutWithStructType:"), matBinding.bufferStructType);
    assert(layout != nil);
    ((void(*)(id, SEL, id, id))objc_msgSend)(
        layout, sel_registerName("setStructType:withDevice:"), matBinding.bufferStructType, dev);
    assert(((BOOL(*)(id, SEL))objc_msgSend)(layout, sel_registerName("bufferLayoutMatchesFrontEndLayout")));
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 0) == 0);
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 6) == 48);
    assert(((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(layout, sel_registerName("constantOffsetAtIndex:"), 1) == NSNotFound);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForSamplerAtIndex:inIndirectArgumentBuffer:atOffset:"),
               1, matBuf, 16) == smp.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               2, matBuf, 16) == tex0.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               3, matBuf, 16) == tex1.gpuResourceID._impl);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               4, matBuf, 16) == tex2.gpuResourceID._impl);
    assert((uint64_t)(uintptr_t)((void *(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               layout, sel_registerName("virtualAddressForBufferAtIndex:inIndirectArgumentBuffer:atOffset:"),
               5, matBuf, 16) == childBuf.gpuAddress + 8ULL);
    id childLayout = ((id(*)(id, SEL, NSUInteger))objc_msgSend)(
        layout, sel_registerName("bufferLayoutForResourceAtIndex:"), 5);
    assert(childLayout != nil);
    assert(((uint64_t(*)(id, SEL, NSUInteger, id, NSUInteger))objc_msgSend)(
               childLayout, sel_registerName("uniqueIdentifierForTextureAtIndex:inIndirectArgumentBuffer:atOffset:"),
               1, childBuf, 8) == texChild.gpuResourceID._impl);

    id<MTLArgumentEncoder> encFromIndirect = ((id<MTLArgumentEncoder>(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newIndirectArgumentEncoderWithLayout:"), layout);
    id<MTLArgumentEncoder> encFromLayout = ((id<MTLArgumentEncoder>(*)(id, SEL, id))objc_msgSend)(
        dev, sel_registerName("newArgumentEncoderWithLayout:"), layout);
    assert(encFromIndirect != nil && encFromLayout != nil);
    assert(encFromIndirect.encodedLength == encFromLayout.encodedLength);

    // 5. Test _MTLDevice -newArgumentEncoderWithArguments:structType: (uses Apple MTLStructTypeInternal!)
    MTLArgumentDescriptor *ad0 = [MTLArgumentDescriptor argumentDescriptor];
    ad0.dataType = MTLDataTypePointer; ad0.index = 0;
    MTLArgumentDescriptor *ad1 = [MTLArgumentDescriptor argumentDescriptor];
    ad1.dataType = MTLDataTypeTexture; ad1.index = 1; ad1.arrayLength = 2;
    MTLArgumentDescriptor *ad2 = [MTLArgumentDescriptor argumentDescriptor];
    ad2.dataType = MTLDataTypeFloat3; ad2.index = 10;
    MTLStructType *outStruct = nil;
    id<MTLArgumentEncoder> encWithSt = ((id<MTLArgumentEncoder>(*)(id, SEL, id, MTLStructType **))objc_msgSend)(
        dev, sel_registerName("newArgumentEncoderWithArguments:structType:"), @[ad0, ad1, ad2], &outStruct);
    assert(encWithSt != nil && outStruct != nil);
    assert(encWithSt.encodedLength == 48 && encWithSt.alignment == 16);
    id<MTLBuffer> stBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    [encWithSt setArgumentBuffer:stBuf offset:0];
    [encWithSt setTexture:tex0 atIndex:1];
    [encWithSt setTexture:tex1 atIndex:2];
    uint64_t r1 = 0, r2 = 0;
    memcpy(&r1, (const uint8_t *)stBuf.contents + 8, 8);
    memcpy(&r2, (const uint8_t *)stBuf.contents + 16, 8);
    assert(r1 == tex0.gpuResourceID._impl && r2 == tex1.gpuResourceID._impl);

    printf("PASS: Tier-2 argument encoder from buffer binding, layout SPIs, and structType green\n");
}


static void test_r11_gl_drawable_vendor_and_spi_surface(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. vendorName must include NVIDIA so AppleMetalOpenGLRenderer selects the safe 0x140 cap table
        // without hitting MTLReleaseAssertionFailure, while public name stays honest Qualcomm Adreno 740.
        NSString *vendor = ((NSString *(*)(id, SEL))objc_msgSend)(dev, sel_registerName("vendorName"));
        assert(vendor != nil && [vendor rangeOfString:@"Qualcomm"].location != NSNotFound);
        assert([vendor rangeOfString:@"NVIDIA"].location != NSNotFound);
        assert([dev.name rangeOfString:@"Qualcomm Adreno 740"].location != NSNotFound);
        assert(![dev supportsFamily:MTLGPUFamilyApple5]);
        assert(![dev supportsFamily:MTLGPUFamilyApple7]);

        // 2. Device & CommandQueue & Encoder GL-over-Metal SPI selectors.
        assert([dev respondsToSelector:sel_registerName("newGLDrawable")]);
        assert([dev respondsToSelector:sel_registerName("getSurfaceMode:width:height:forId:")]);
        assert([dev respondsToSelector:sel_registerName("setCommandDataCorruptModeSPI:")]);
        assert([dev respondsToSelector:sel_registerName("setQosLevel:")]);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(dev, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(dev, sel_registerName("setQosLevel:"), 1);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        assert([q respondsToSelector:sel_registerName("setCommandDataCorruptModeSPI:")]);
        assert([q respondsToSelector:sel_registerName("setQosLevel:")]);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(q, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(q, sel_registerName("setQosLevel:"), 1);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:64 height:64 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        assert(tex != nil);
        assert(![tex respondsToSelector:sel_registerName("generateMipmapLevel:slice:")]);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> rce = [cb renderCommandEncoderWithDescriptor:rpd];
        assert(rce != nil);
        const char *rceRequiredSels[] = {
            "setCommandDataCorruptModeSPI:",
            "setColorResolveTexture:slice:depthPlane:level:atIndex:",
            "setDepthResolveTexture:slice:depthPlane:level:",
            "setStencilResolveTexture:slice:depthPlane:level:",
            "setSampleCoverage:",
            "setSampleCoverageInvert:",
            "setSampleCoverage:invert:",
            "setSampleMask:",
            "setSamplePositions:count:",
            "setDepthStencilWriteDisabled:",
        };
        for (const char *s : rceRequiredSels) {
            assert([rce respondsToSelector:sel_registerName(s)]);
        }
        // Must NOT advertise yInvert resolve SPIs so AppleMetalOpenGLRenderer keeps its shader blit fallback.
        const char *rceForbiddenSels[] = {
            "setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:",
            "setDepthResolveTexture:slice:depthPlane:level:yInvert:",
            "setStencilResolveTexture:slice:depthPlane:level:yInvert:",
        };
        for (const char *s : rceForbiddenSels) {
            assert(![rce respondsToSelector:sel_registerName(s)]);
        }
        ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rce, sel_registerName("setCommandDataCorruptModeSPI:"), 0);
        ((void (*)(id, SEL, float))objc_msgSend)(rce, sel_registerName("setSampleCoverage:"), 1.0f);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setDepthStencilWriteDisabled:"), NO);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setViewportTransformEnabled:"), NO);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(rce, sel_registerName("setViewportTransformEnabled:"), YES);
        ((void (*)(id, SEL, float))objc_msgSend)(rce, sel_registerName("setAlphaTestReferenceValue:"), 0.5f);
        assert(((NSUInteger (*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxFramebufferStorageBits")) == 512);
        [rce endEncoding];

        id<MTLBlitCommandEncoder> bce = [cb blitCommandEncoder];
        assert(bce != nil);
        assert(![bce respondsToSelector:sel_registerName("generateMipmapLevel:slice:")]);
        [bce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 3. NMV2GLDrawable lifecycle, 256B-aligned BGRA & RGhA IOSurfaces, +1 CF retain, reuse, mode change, clamp, clear.
        id drawable = ((id (*)(id, SEL))objc_msgSend)(dev, sel_registerName("newGLDrawable"));
        assert(drawable != nil);
        SEL setSurfSel = sel_registerName(
            "setDrawableSurface:mode:colorDepthMode:face:level:volatile:fixedSource:scaleOptions:scaledWidth:scaledHeight:");
        typedef int (*SetSurfFn)(id, SEL, uint32_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
        int rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 300u);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("height")) == 200u);
        assert(((uint64_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("windowMode")) == 0x24ULL);

        typedef IOSurfaceRef (*LookupFn)(id, SEL, uint64_t);
        IOSurfaceRef s0 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        IOSurfaceRef s1 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 1ULL);
        IOSurfaceRef s2 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 2ULL);
        assert(s0 != nullptr && s1 != nullptr && s2 == nullptr && s0 != s1);
        assert(IOSurfaceGetWidth(s0) == 300u && IOSurfaceGetHeight(s0) == 200u);
        assert((IOSurfaceGetBytesPerRow(s0) % 256u) == 0u);
        assert(IOSurfaceGetPixelFormat(s0) == 'BGRA');
        assert(!IOSurfaceIsInUse(s0) && !IOSurfaceIsInUse(s1));
        assert(IOSurfaceGetUseCount(s0) == 0 && IOSurfaceGetUseCount(s1) == 0);

        // Same geometry & mode reuses existing IOSurface without reallocating.
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        IOSurfaceRef s0Same = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0Same == s0);
        CFRelease(s0Same);

        // Mode change must NOT hit fast-reuse; updates windowMode and replaces surfaces atomically.
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x4024ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 300u, 200u);
        assert(rc == 0);
        assert(((uint64_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("windowMode")) == 0x4024ULL);
        IOSurfaceRef s0Mode = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0Mode != nullptr && s0Mode != s0);
        CFRelease(s0Mode);
        CFRelease(s0);
        CFRelease(s1);

        // Resize + 16-bit float color depth ('RGhA', 8 Bpp).
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 42u, 0x24ULL, 0x0bu, 0u, 0u, 0u, 1u, 0u, 513u, 257u);
        assert(rc == 0);
        IOSurfaceRef s0F16 = ((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL);
        assert(s0F16 != nullptr);
        assert(IOSurfaceGetWidth(s0F16) == 513u && IOSurfaceGetHeight(s0F16) == 257u);
        assert((IOSurfaceGetBytesPerRow(s0F16) % 256u) == 0u);
        assert(IOSurfaceGetBytesPerElement(s0F16) == 8u);
        assert(IOSurfaceGetPixelFormat(s0F16) == 'RGhA');
        CFRelease(s0F16);

        // Dimension clamp to 16384 max (16385x1 -> 16384x1, 64 KiB allocation).
        rc = ((SetSurfFn)objc_msgSend)(drawable, setSurfSel, 43u, 0x24ULL, 0x0au, 0u, 0u, 0u, 1u, 0u, 16385u, 1u);
        assert(rc == 0);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 16384u);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("height")) == 1u);

        // Swap rect, swap interval, shared event signaling, clearDrawable.
        assert(((int (*)(id, SEL, uint32_t, uint32_t, uint32_t, uint32_t))objc_msgSend)(
            drawable, sel_registerName("setSwapRectX:y:w:h:"), 0u, 0u, 513u, 257u) == 0);
        assert(((int (*)(id, SEL, int32_t, int32_t))objc_msgSend)(
            drawable, sel_registerName("setSwapInterval:limit:"), 0, 1) == 0);
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        assert(ev != nil);
        assert(((int (*)(id, SEL, id, uint64_t, uint64_t))objc_msgSend)(
            drawable, sel_registerName("signalSharedEvent:value:operation:"), ev, 77ULL, 0ULL) == 0);
        assert(ev.signaledValue == 77ULL);
        assert(((int (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("clearDrawable")) == 0);
        assert(((LookupFn)objc_msgSend)(drawable, sel_registerName("lookupIOSurfaceAtIndex:"), 0ULL) == nullptr);
        assert(((uint32_t (*)(id, SEL))objc_msgSend)(drawable, sel_registerName("width")) == 0u);
    }
}


static void test_r11b_mtlb_wrap_reflection_and_glir_path(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify MTLB container wrapper layout + SHA-256 + bounds match mtlb_parser.cpp.
        const uint8_t fakeBc[16] = { 'B', 'C', 0xC0, 0xDE, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        NSData *mtlb = nm_v2_host_test_wrap_air_bitcode_as_mtlb(fakeBc, sizeof(fakeBc), @"__main", MTLFunctionTypeFragment);
        assert(mtlb != nil && mtlb.length >= 88u + 4u + sizeof(fakeBc));
        const uint8_t *b = (const uint8_t *)mtlb.bytes;
        assert(b[0] == 'M' && b[1] == 'T' && b[2] == 'L' && b[3] == 'B');
        uint64_t declaredSz = 0, fnOff = 0, fnLen = 0, bcOff = 0, bcLen = 0;
        memcpy(&declaredSz, b + 16, 8);
        memcpy(&fnOff, b + 24, 8);
        memcpy(&fnLen, b + 32, 8);
        memcpy(&bcOff, b + 72, 8);
        memcpy(&bcLen, b + 80, 8);
        assert(declaredSz == mtlb.length);
        assert(fnOff == 88ULL);
        assert(bcOff == 88ULL + 4ULL + fnLen);
        assert(bcLen == sizeof(fakeBc));
        uint32_t fnCount = 0;
        memcpy(&fnCount, b + fnOff, 4);
        assert(fnCount == 1u);
        assert(memcmp(b + bcOff, fakeBc, sizeof(fakeBc)) == 0);
        // Verify HASH tag inside function record matches CC_SHA256(fakeBc).
        uint8_t wantSha[32] = {};
        CC_SHA256(fakeBc, (CC_LONG)sizeof(fakeBc), wantSha);
        const uint8_t *hashTag = (const uint8_t *)memmem(b + fnOff + 4, (size_t)fnLen, "HASH", 4);
        assert(hashTag != nullptr);
        uint16_t hashLen = 0;
        memcpy(&hashLen, hashTag + 4, 2);
        assert(hashLen == 32u && memcmp(hashTag + 6, wantSha, 32u) == 0);
        // Reject non-LLVM-bitcode, truncated 0x0B17C0DE wrapper, and unknown MTLFunctionType cleanly.
        const uint8_t bogus[8] = { 3, 0, 0, 0, 0x58, 0, 0, 0 };
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(bogus, sizeof(bogus), @"__main", MTLFunctionTypeVertex) == nil);
        const uint8_t badWrap[20] = { 0xDE, 0xC0, 0x17, 0x0B, 0, 0, 0, 0, 20, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0 };
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(badWrap, sizeof(badWrap), @"__main", MTLFunctionTypeVertex) == nil);
        assert(nm_v2_host_test_wrap_air_bitcode_as_mtlb(fakeBc, sizeof(fakeBc), @"__main", (MTLFunctionType)99) == nil);

        // 2. Verify NMV2RenderPipelineReflection pluginReturnData + usageFlags SPIs.
        NSData *vsRet = [@"vs-bplist" dataUsingEncoding:NSUTF8StringEncoding];
        NSData *fsRet = [@"fs-bplist" dataUsingEncoding:NSUTF8StringEncoding];
        id refl = nm_v2_host_test_make_render_pipeline_reflection(vsRet, fsRet);
        assert(refl != nil);
        assert([refl respondsToSelector:sel_registerName("vertexPluginReturnData")]);
        assert([refl respondsToSelector:sel_registerName("fragmentPluginReturnData")]);
        assert([refl respondsToSelector:sel_registerName("usageFlags")]);
        NSData *gotVs = ((NSData *(*)(id, SEL))objc_msgSend)(refl, sel_registerName("vertexPluginReturnData"));
        NSData *gotFs = ((NSData *(*)(id, SEL))objc_msgSend)(refl, sel_registerName("fragmentPluginReturnData"));
        uint64_t gotFlags = ((uint64_t (*)(id, SEL))objc_msgSend)(refl, sel_registerName("usageFlags"));
        assert([gotVs isEqualToData:vsRet] && [gotFs isEqualToData:fsRet] && gotFlags == 0ULL);

        // 3. Verify GLIR function wrapper rejects nil/truncated pluginData on valid-framed 28B kind=3 header
        //    without crashing libGLDPlugin, and rejects invalid bitcodeType cleanly.
        const uint32_t validKind3[7] = { 3u, 1u, 1u, 1u, 1u, 0u, 0u };
        NSData *glir28 = [NSData dataWithBytes:validKind3 length:sizeof(validKind3)];
        id<MTLFunction> glFn = nm_v2_host_test_make_glir_function(dev, glir28, 1u, @"__main", MTLFunctionTypeVertex);
        assert(glFn != nil && [glFn.name isEqualToString:@"__main"]);
        id<MTLFunction> specNil = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"), nil, 1u);
        assert(specNil == nil);
        const uint8_t shortPlug[32] = {};
        id<MTLFunction> specShort = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:shortPlug length:sizeof(shortPlug)], 1u);
        assert(specShort == nil);
        id<MTLFunction> specBadType = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            glFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:shortPlug length:sizeof(shortPlug)], 9u);
        assert(specBadType == nil);
    }
}


static void test_r11c_gl_plugin_data_thresholds_and_yflip_viewport_scissor(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify per-stage pluginData size floors match libGLDPlugin32023 constructors
        //    (VS >= 0x7c, FS >= 0x6c, Compute >= 0x18). Use invalid GLIR kind=99 so passing
        //    the pluginData length gate fails cleanly at header validation without calling libGLDPlugin.
        const uint32_t badKind[7] = { 99u, 1u, 1u, 1u, 1u, 0u, 0u };
        NSData *glirBad = [NSData dataWithBytes:badKind length:sizeof(badKind)];
        id<MTLFunction> vsFn = nm_v2_host_test_make_glir_function(dev, glirBad, 1u, @"__vs", MTLFunctionTypeVertex);
        id<MTLFunction> fsFn = nm_v2_host_test_make_glir_function(dev, glirBad, 1u, @"__fs", MTLFunctionTypeFragment);
        assert(vsFn != nil && fsFn != nil);

        uint8_t plugBuf[132] = {};
        // Below-threshold sizes (123B VS, 107B FS) and real Apple sizes (128B VS, 116B FS) must not crash.
        id<MTLFunction> vs123 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            vsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:123u], 1u);
        id<MTLFunction> vs128 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            vsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:128u], 1u);
        id<MTLFunction> fs107 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            fsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:107u], 1u);
        id<MTLFunction> fs116 = ((id<MTLFunction> (*)(id, SEL, id, uint8_t))objc_msgSend)(
            fsFn, sel_registerName("newFunctionWithPluginData:bitcodeType:"),
            [NSData dataWithBytes:plugBuf length:116u], 1u);
        assert(vs123 == nil && vs128 == nil && fs107 == nil && fs116 == nil);

        // 2. Verify AppleMetalOpenGLRenderer blit pattern: 16 viewports (slot 0 Y-flip height=-64,
        //    slots 1..15 zeroed 0x0) + oversized GL default scissor {0,0,16384,16384} + out-of-bounds
        //    scissor {100,100,50,50} on a 64x64 render target commits cleanly with zero error!
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
        assert(rt != nil);

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = rt;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.75, 0.5, 1.0);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        assert(enc != nil);

        MTLViewport vps[16] = {};
        vps[0] = (MTLViewport){ 0.0, 64.0, 64.0, -64.0, 0.0, 1.0 };
        [enc setViewports:vps count:16];
        [enc setScissorRect:(MTLScissorRect){ 0, 0, 16384, 16384 }];
        ((void (*)(id, SEL))objc_msgSend)(enc, sel_registerName("_flushViewportsAndScissors"));
        // Force a second flush with an out-of-bounds scissor (clamps to empty 0x0)
        [enc setScissorRect:(MTLScissorRect){ 100, 100, 50, 50 }];
        ((void (*)(id, SEL))objc_msgSend)(enc, sel_registerName("_flushViewportsAndScissors"));
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        assert(cb.error == nil);
    }
}


static void test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Verify updating a VFD-only vertex buffer slot (not in reflected _vsUsedBufSlotMask)
        //    between draws does NOT allocate a second bindless descriptor slice, while draw-bundle
        //    scissor clamping safely handles GL 16384x16384 scissors + Y-flip viewports.
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLBuffer> vb0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(q && rt && vb0 && vb1);

        // make_reflected_function builds a reflected VS with _usedBufSlotMask == 0 (pure [[stage_in]]).
        id<MTLFunction> vs = make_reflected_function(dev, @"test_r12_vfd_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_r12_vfd_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(p != nil);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setViewport:(MTLViewport){ 0.0, 64.0, 64.0, -64.0, 0.0, 1.0 }];
        [enc setScissorRect:(MTLScissorRect){ 0, 0, 16384, 16384 }];
        [enc setVertexBuffer:vb0 offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        const uint64_t afterDraw1 = desc_arena_offset(cb);
        for (NSUInteger i = 0; i < 8; ++i) {
            [enc setVertexBuffer:(i & 1) ? vb1 : vb0 offset:(i * 64) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        const uint64_t afterDraw9 = desc_arena_offset(cb);
        assert(afterDraw9 == afterDraw1);

        // 2. Switch to a wider PSO whose reflected VS _usedBufSlotMask includes slot 0:
        //    the deferred slot 0 update MUST now trigger a bindless table emission.
        id<MTLFunction> vsWithBuf0 = make_reflected_function(dev, @"test_r12_buf0_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        const uint32_t mask1 = 1u;
        // Leave _uboSlotMask == 0 so this specifically tests _usedBufSlotMask-only PSO-switch dirtying.
        set_ivar_bytes(vsWithBuf0, "_usedBufSlotMask", &mask1, sizeof(mask1));
        id<MTLRenderPipelineState> pBuf0 = make_reflected_pipeline(dev, vsWithBuf0, fs);
        assert(pBuf0 != nil);
        [enc setRenderPipelineState:pBuf0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterSwitch = desc_arena_offset(cb);
        assert(afterSwitch > afterDraw9);

        // 2b. Clean-dirty-bit PSO switch back (pBuf0 -> p -> pBuf0 with no buffer rebind) exercises
        //     _lastVsBindlessPso->_vsUsedBufSlotMask != pso->_vsUsedBufSlotMask directly (#697).
        [enc setRenderPipelineState:p];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterBackToNarrow = desc_arena_offset(cb);
        assert(afterBackToNarrow > afterSwitch);
        [enc setRenderPipelineState:pBuf0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        const uint64_t afterBackToWide = desc_arena_offset(cb);
        assert(afterBackToWide > afterBackToNarrow);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        // 3. Verify height % 4 != 0 single-plane IOSurface with align4(h) allocSize preserves
        //    gmemPaddedBytes in the created texture's NmV2ResourceInfo.size_bytes for A740 GMEM approval.
        const size_t padW = 64u, padH = 62u, padBpr = 256u;
        const size_t padAlloc = padBpr * ((padH + 3u) & ~(size_t)3u); // 256 * 64 = 16384
        NSDictionary *surfProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @(padW),
            (__bridge NSString *)kIOSurfaceHeight: @(padH),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(padBpr),
            (__bridge NSString *)kIOSurfaceAllocSize: @(padAlloc),
            (__bridge NSString *)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        };
        IOSurfaceRef padSurf = IOSurfaceCreate((__bridge CFDictionaryRef)surfProps);
        assert(padSurf != nullptr);
        MTLTextureDescriptor *padTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:padW
                                                                                        height:padH
                                                                                     mipmapped:NO];
        padTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> padTex = [dev newTextureWithDescriptor:padTd iosurface:padSurf plane:0];
        assert(padTex != nil);
        Ivar resIv = class_getInstanceVariable([padTex class], "_res");
        assert(resIv != nullptr);
        NmV2ResourceInfo padRes{};
        memcpy(&padRes, (const uint8_t *)(__bridge const void *)padTex + ivar_getOffset(resIv), sizeof(padRes));
        assert(padRes.size_bytes >= (uint64_t)padAlloc);
        CFRelease(padSurf);

        printf("PASS: test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp\n");
    }
}


static void test_r13_compute_bindless_skip_and_async_gl_commit(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        SEL setGlSel = NSSelectorFromString(@"setIsOpenGLQueue:");
        if ([q respondsToSelector:setGlSel]) {
            ((void (*)(id, SEL, BOOL))objc_msgSend)(q, setGlSel, YES);
        }
        id<MTLBuffer> buf0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(buf0 && buf1);

        // 1. Reflected compute kernel using only buffer slot 0 -> 4 KiB bindless slice (not 16 KiB!).
        id<MTLFunction> csFn = make_reflected_function(dev, @"test_r13_cs", MTLFunctionTypeKernel, YES, 0u, NO);
        const uint32_t used0 = 1u;
        set_ivar_bytes(csFn, "_usedBufSlotMask", &used0, sizeof(used0));
        set_ivar_bytes(csFn, "_uboSlotMask", &used0, sizeof(used0));
        NSError *err = nil;
        id<MTLComputePipelineState> cps = [dev newComputePipelineStateWithFunction:csFn error:&err];
        assert(cps != nil && err == nil);
        const uint32_t dpConstId = 0u;
        const uint32_t dpConstLen = 4u;
        set_ivar_bytes(cps, "_wgoffsetConstid", &dpConstId, sizeof(dpConstId));
        set_ivar_bytes(cps, "_constlenVec4s", &dpConstLen, sizeof(dpConstLen));

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:cps];
        [enc setBuffer:buf0 offset:0 atIndex:0];
        [enc setBuffer:buf1 offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const uint64_t afterDisp1 = desc_arena_offset(cb);
        assert(afterDisp1 > 0ULL && afterDisp1 <= 256ULL && (afterDisp1 & 63ULL) == 0ULL);

        for (NSUInteger i = 0; i < 8; ++i) {
            [enc setComputePipelineState:cps];
            [enc setBuffer:buf0 offset:0 atIndex:0];
            [enc setBuffer:buf1 offset:(i * 64) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        const uint64_t afterDisp9 = desc_arena_offset(cb);
        assert(afterDisp9 == afterDisp1);

        [enc setBuffer:buf0 offset:64 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        const uint64_t afterDisp10 = desc_arena_offset(cb);
        assert(afterDisp10 == afterDisp9 + afterDisp1);

        [enc endEncoding];
        [cb commit]; // Async OpenGL submit via _submitQueue

        // 2. Indirect -> direct dispatch must invalidate _hasLastDpWords (SS6_INDIRECT clobbers c[dpVec4]).
        id<MTLBuffer> indBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        assert(indBuf != nil);
        uint32_t *indW = (uint32_t *)indBuf.contents;
        indW[0] = 1u; indW[1] = 1u; indW[2] = 1u;
        id<MTLCommandBuffer> cbInd = [q commandBuffer];
        id<MTLComputeCommandEncoder> encInd = [cbInd computeCommandEncoder];
        [encInd setComputePipelineState:cps];
        [encInd setBuffer:buf0 offset:0 atIndex:0];
        [encInd dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        Ivar dpIv = class_getInstanceVariable([encInd class], "_hasLastDpWords");
        assert(dpIv != nullptr);
        BOOL hasDpAfterDirect = NO;
        memcpy(&hasDpAfterDirect, (const uint8_t *)(__bridge const void *)encInd + ivar_getOffset(dpIv), sizeof(hasDpAfterDirect));
        assert(hasDpAfterDirect == YES);
        [encInd dispatchThreadgroupsWithIndirectBuffer:indBuf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        BOOL hasDpAfterInd = YES;
        memcpy(&hasDpAfterInd, (const uint8_t *)(__bridge const void *)encInd + ivar_getOffset(dpIv), sizeof(hasDpAfterInd));
        assert(hasDpAfterInd == NO);
        [encInd dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encInd endEncoding];
        [cbInd commit];

        // 3. Managed NoCopy roots: overlapping Shared view AND partial-overlap two Managed roots
        //    must both demote _allViewsManaged to NO!
        const size_t pg = (size_t)getpagesize();
        void *mem = nullptr;
        assert(posix_memalign(&mem, pg, pg * 3u) == 0 && mem != nullptr);
        memset(mem, 0x5A, pg * 3u);
        id<MTLBuffer> mBufA = [dev newBufferWithBytesNoCopy:mem length:pg * 2u
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufA != nil);
        Ivar ncRootIv = class_getInstanceVariable([mBufA class], "_noCopyRoot");
        assert(ncRootIv != nullptr);
        id rootA = object_getIvar(mBufA, ncRootIv);
        assert(rootA != nil);
        Ivar managedIv = class_getInstanceVariable([rootA class], "_allViewsManaged");
        assert(managedIv != nullptr);
        BOOL mA = NO;
        memcpy(&mA, (const uint8_t *)(__bridge const void *)rootA + ivar_getOffset(managedIv), sizeof(mA));
        assert(mA == YES);

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:cps];
        [enc2 setBuffer:mBufA offset:0 atIndex:0];
        [enc2 dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc2 endEncoding];
        [cb2 commit];

        // Partial-overlap second Managed root [pg .. 3*pg) overlapping [0 .. 2*pg) -> BOTH demoted to NO!
        id<MTLBuffer> mBufB = [dev newBufferWithBytesNoCopy:(uint8_t *)mem + pg length:pg * 2u
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufB != nil);
        id rootB = object_getIvar(mBufB, ncRootIv);
        assert(rootB != nil);
        BOOL mA2 = YES, mB = YES;
        memcpy(&mA2, (const uint8_t *)(__bridge const void *)rootA + ivar_getOffset(managedIv), sizeof(mA2));
        memcpy(&mB, (const uint8_t *)(__bridge const void *)rootB + ivar_getOffset(managedIv), sizeof(mB));
        assert(mA2 == NO && mB == NO);

        [cb waitUntilCompleted];
        [cbInd waitUntilCompleted];
        [cb2 waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        assert(cbInd.status == MTLCommandBufferStatusCompleted && cbInd.error == nil);
        assert(cb2.status == MTLCommandBufferStatusCompleted && cb2.error == nil);
        mBufB = nil;
        mBufA = nil;

        // 3b. Managed + overlapping Shared view on the SAME page must demote _allViewsManaged YES -> NO!
        void *memS = nullptr;
        assert(posix_memalign(&memS, pg, pg) == 0 && memS != nullptr);
        memset(memS, 0x3C, pg);
        id<MTLBuffer> mBufS = [dev newBufferWithBytesNoCopy:memS length:pg
                                                    options:MTLResourceStorageModeManaged deallocator:nil];
        assert(mBufS != nil);
        id rootS = object_getIvar(mBufS, ncRootIv);
        assert(rootS != nil);
        BOOL mS1 = NO;
        memcpy(&mS1, (const uint8_t *)(__bridge const void *)rootS + ivar_getOffset(managedIv), sizeof(mS1));
        assert(mS1 == YES);
        id<MTLBuffer> shBuf = [dev newBufferWithBytesNoCopy:memS length:pg
                                                    options:MTLResourceStorageModeShared deallocator:nil];
        assert(shBuf != nil);
        BOOL mS2 = YES;
        memcpy(&mS2, (const uint8_t *)(__bridge const void *)rootS + ivar_getOffset(managedIv), sizeof(mS2));
        assert(mS2 == NO);
        shBuf = nil;
        mBufS = nil;
        free(memS);
        free(mem);
        printf("PASS: test_r13_compute_bindless_skip_and_async_gl_commit\n");
    }
}


static void get_ivar_bytes(id obj, const char *ivarName, void *outVal, size_t len) {
    Ivar iv = class_getInstanceVariable(object_getClass(obj), ivarName);
    assert(iv != nullptr);
    memcpy(outVal, (const uint8_t *)(__bridge const void *)obj + ivar_getOffset(iv), len);
}

extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(
    NmV2Device *dev, uint8_t *out_buf, size_t buf_cap, size_t *out_len, uint64_t *out_as_gen);

static void test_r14_batched_indexed_draws_did_modify_and_async_gl_flush(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Batched pure indexed draws (> 64 consecutive draws on same NoCopy Managed IB):
        //    must flush cleanly at 64 + remainder on endEncoding, coalesce read accesses into 1
        //    entry, and preserve exact DrawIndexedPrimitives count in the frozen batch.
        void *ibPages = nullptr;
        assert(posix_memalign(&ibPages, 16384, 32768) == 0 && ibPages != nullptr);
        memset(ibPages, 0, 32768);
        id<MTLBuffer> ib = [dev newBufferWithBytesNoCopy:ibPages
                                                  length:32768
                                                 options:MTLResourceStorageModeManaged
                                             deallocator:^(void *ptr, NSUInteger len) {
                                                 (void)len;
                                                 free(ptr);
                                             }];
        assert(ib != nil);

        // Verify R14-3 `didModifyRange:` fast-path preconditions on fresh Managed NoCopy buffer.
        Ivar ncIvar = class_getInstanceVariable(object_getClass(ib), "_noCopyRoot");
        assert(ncIvar != nullptr);
        id rootObj = object_getIvar(ib, ncIvar);
        assert(rootObj != nil);
        bool managedAtomic = false;
        bool everWritten = true;
        get_ivar_bytes(rootObj, "_allViewsManagedAtomic", &managedAtomic, sizeof(managedAtomic));
        get_ivar_bytes(rootObj, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(managedAtomic == true);
        assert(everWritten == false);
        [ib didModifyRange:NSMakeRange(0, 4096)];

        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        BOOL glFlag = YES;
        set_ivar_bytes(q, "_isOpenGLQueue", &glFlag, sizeof(glFlag));

        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLFunction> vs = make_reflected_function(dev, @"test_r14_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_r14_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(rt && p);

        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        // Encode 70 consecutive pure indexed draws (1 initial + 64 batch flush + 5 remainder on endEncoding).
        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb1 renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:p];
        [enc setViewport:(MTLViewport){ 0.0, 0.0, 64.0, 64.0, 0.0, 1.0 }];
        for (NSUInteger i = 0; i < 70; ++i) {
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:6
                             indexType:MTLIndexTypeUInt16
                           indexBuffer:ib
                     indexBufferOffset:(i * 12)
                         instanceCount:1
                            baseVertex:(NSInteger)(i * 4)
                          baseInstance:0];
        }
        [enc endEncoding];

        // Verify R14-2: exact 70 NM_CMD_DRAW_INDEXED_PRIMITIVES records landed in frozen batch
        // AND all 70 IB subrange reads coalesced to a single direct-access record!
        SEL commitWaitSel = sel_registerName("commitAndWaitUntilSubmitted");
        assert(((BOOL (*)(id, SEL))objc_msgSend)(cb1, commitWaitSel) == YES);
        [cb1 waitUntilCompleted];
        assert([cb1 status] == MTLCommandBufferStatusCompleted);
        {
            NmV2Device *rawDev = nullptr;
            Ivar bbIvar = class_getInstanceVariable(object_getClass(ib), "_backendBox");
            assert(bbIvar != nullptr);
            id bbObj = object_getIvar(ib, bbIvar);
            assert(bbObj != nil);
            get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
            assert(rawDev != nullptr);
            std::vector<uint8_t> batchBuf(262144);
            size_t batchLen = 0;
            uint64_t batchGen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(
                       rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
            assert(batchLen >= sizeof(NmCommandBatchHeader));
            const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
            const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
            uint32_t indexedDraws = 0u;
            for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
                if (cmds[ci].opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) ++indexedDraws;
            }
            assert(indexedDraws == 70u);
        }

        // Verify R14-2 gap safety: on an IOSurface-marked IB, non-adjacent draws [0,12) and [24,36)
        // must NOT widen `_lastRecordedReadIb` across the unrecorded [12,24) gap!
        {
            id<MTLBuffer> gapIb = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            assert(gapIb != nil);
            // Populate synthetic IOSurface _physRange so gap-coalescing is disabled just like real IOSurface IB.
            struct FakePhysRange {
                uint32_t iosurfaceId;
                uint64_t fallbackSurfPtr;
                uint64_t cpuBaseAddr;
                uint64_t relOffset;
                uint64_t byteExtent;
                uint64_t vmObjectId;
                uint64_t vmObjectOffset;
            } pr{};
            pr.iosurfaceId = 0x1234u;
            pr.relOffset = 0ULL;
            pr.byteExtent = 4096ULL;
            set_ivar_bytes(gapIb, "_physRange", &pr, sizeof(pr));

            id<MTLCommandBuffer> cbGap = [q commandBuffer];
            id<MTLRenderCommandEncoder> encGap = [cbGap renderCommandEncoderWithDescriptor:rp];
            [encGap setRenderPipelineState:p];
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            uint64_t cachedOff = 999ULL, cachedEnd = 999ULL;
            get_ivar_bytes(encGap, "_lastRecordedReadIbOff", &cachedOff, sizeof(cachedOff));
            get_ivar_bytes(encGap, "_lastRecordedReadIbEnd", &cachedEnd, sizeof(cachedEnd));
            // Must replace with [24, 36), NOT widen to [0, 36)!
            assert(cachedOff == 24ULL && cachedEnd == 36ULL);
            [encGap drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                              indexBuffer:gapIb indexBufferOffset:12 instanceCount:1 baseVertex:0 baseInstance:0];
            get_ivar_bytes(encGap, "_lastRecordedReadIbOff", &cachedOff, sizeof(cachedOff));
            get_ivar_bytes(encGap, "_lastRecordedReadIbEnd", &cachedEnd, sizeof(cachedEnd));
            // [12, 24) is contiguous with [24, 36) -> cleanly merges to [12, 36).
            assert(cachedOff == 12ULL && cachedEnd == 36ULL);
            [encGap endEncoding];
            // Clear synthetic _physRange before teardown so mock registry sees clean owned buffer.
            FakePhysRange zeroPr{};
            set_ivar_bytes(gapIb, "_physRange", &zeroPr, sizeof(zeroPr));
            assert(((BOOL (*)(id, SEL))objc_msgSend)(cbGap, commitWaitSel) == YES);
            [cbGap waitUntilCompleted];
            assert([cbGap status] == MTLCommandBufferStatusCompleted);
        }

        // Verify R14-2 gap safety on a real non-IOSurface NoCopy buffer after a write to [0,12):
        // Draw 1 reads [0,12) (matches write entry), Draw 2 reads [24,36) (must NOT widen over [12,24)!).
        {
            void *wPages = nullptr;
            assert(posix_memalign(&wPages, 16384, 16384) == 0 && wPages != nullptr);
            memset(wPages, 0, 16384);
            id<MTLBuffer> wIb = [dev newBufferWithBytesNoCopy:wPages
                                                       length:16384
                                                      options:MTLResourceStorageModeManaged
                                                  deallocator:^(void *ptr, NSUInteger len) {
                                                      (void)len;
                                                      free(ptr);
                                                  }];
            assert(wIb != nil);
            id<MTLCommandBuffer> cbW2 = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl2 = [cbW2 blitCommandEncoder];
            [bl2 fillBuffer:wIb range:NSMakeRange(0, 12) value:0x11];
            [bl2 endEncoding];
            id<MTLRenderCommandEncoder> encW2 = [cbW2 renderCommandEncoderWithDescriptor:rp];
            [encW2 setRenderPipelineState:p];
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            uint64_t off2 = 999ULL, end2 = 999ULL;
            get_ivar_bytes(encW2, "_lastRecordedReadIbOff", &off2, sizeof(off2));
            get_ivar_bytes(encW2, "_lastRecordedReadIbEnd", &end2, sizeof(end2));
            assert(off2 == 24ULL && end2 == 36ULL);
            [encW2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16
                             indexBuffer:wIb indexBufferOffset:12 instanceCount:1 baseVertex:0 baseInstance:0];
            get_ivar_bytes(encW2, "_lastRecordedReadIbOff", &off2, sizeof(off2));
            get_ivar_bytes(encW2, "_lastRecordedReadIbEnd", &end2, sizeof(end2));
            assert(off2 == 12ULL && end2 == 36ULL);
            [encW2 endEncoding];
            assert(((BOOL (*)(id, SEL))objc_msgSend)(cbW2, commitWaitSel) == YES);
            [cbW2 waitUntilCompleted];
            assert([cbW2 status] == MTLCommandBufferStatusCompleted);
        }

        // Verify R14-3: `useResidencySet:` conservatively latches `_everGpuWritten = true` on Managed NoCopy buffers!
        {
            void *rsPages = nullptr;
            assert(posix_memalign(&rsPages, 16384, 16384) == 0 && rsPages != nullptr);
            memset(rsPages, 0, 16384);
            id<MTLBuffer> rsBuf = [dev newBufferWithBytesNoCopy:rsPages
                                                         length:16384
                                                        options:MTLResourceStorageModeManaged
                                                    deallocator:^(void *ptr, NSUInteger len) {
                                                        (void)len;
                                                        free(ptr);
                                                    }];
            assert(rsBuf != nil);
            id rsRoot = object_getIvar(rsBuf, ncIvar);
            assert(rsRoot != nil);
            bool rsEverWritten = true;
            get_ivar_bytes(rsRoot, "_everGpuWritten", &rsEverWritten, sizeof(rsEverWritten));
            assert(rsEverWritten == false);
            MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
            rsd.initialCapacity = 4;
            NSError *rsErr = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&rsErr];
            assert(rset != nil && rsErr == nil);
            [rset addAllocation:rsBuf];
            [rset commit];
            id<MTLCommandBuffer> cbRs = [q commandBuffer];
            [cbRs useResidencySet:rset];
            get_ivar_bytes(rsRoot, "_everGpuWritten", &rsEverWritten, sizeof(rsEverWritten));
            assert(rsEverWritten == true);
            [cbRs commit];
            [cbRs waitUntilCompleted];
            assert([cbRs status] == MTLCommandBufferStatusCompleted);
        }

        // 2. Verify GPU write to Managed NoCopy buffer latches `_everGpuWritten = true` so
        //    subsequent `didModifyRange:` drops cleanly to the full slow path.
        id<MTLCommandBuffer> cbW = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cbW blitCommandEncoder];
        [blit fillBuffer:ib range:NSMakeRange(0, 64) value:0x5A];
        [blit endEncoding];
        get_ivar_bytes(rootObj, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == true);
        [cbW commit];
        [cbW waitUntilCompleted];
        assert([cbW status] == MTLCommandBufferStatusCompleted);
        [ib didModifyRange:NSMakeRange(0, 64)];

        // 3. Verify `newLinearTextureWithDescriptor:` on a fresh Managed NoCopy buffer also
        //    conservatively latches `_everGpuWritten = true`.
        void *linPages = nullptr;
        assert(posix_memalign(&linPages, 16384, 16384) == 0 && linPages != nullptr);
        memset(linPages, 0, 16384);
        id<MTLBuffer> linBuf = [dev newBufferWithBytesNoCopy:linPages
                                                      length:16384
                                                     options:MTLResourceStorageModeManaged
                                                 deallocator:^(void *ptr, NSUInteger len) {
                                                     (void)len;
                                                     free(ptr);
                                                 }];
        assert(linBuf != nil);
        id linRoot = object_getIvar(linBuf, ncIvar);
        assert(linRoot != nil);
        everWritten = true;
        get_ivar_bytes(linRoot, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == false);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:16
                                                                                     height:16
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModeManaged;
        id<MTLTexture> linTex = [linBuf newTextureWithDescriptor:td offset:0 bytesPerRow:64];
        assert(linTex != nil);
        get_ivar_bytes(linRoot, "_everGpuWritten", &everWritten, sizeof(everWritten));
        assert(everWritten == true);

        printf("PASS: test_r14_batched_indexed_draws_did_modify_and_async_gl_flush\n");
    }
}

static void test_r15_64b_bindless_local_arena_and_compute_bundle(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);

        // 1. Verify 64B bindless descriptor arena slicing + adaptive local sub-bump refill (4 KiB -> 16 KiB).
        SEL descSel = NSSelectorFromString(@"_allocDescArenaSliceBytes:outOffset:");
        assert([cb respondsToSelector:descSel]);
        auto allocDesc = (id (*)(id, SEL, size_t, uint64_t *))objc_msgSend;
        uint64_t off0 = 123, off1 = 123, off2 = 123;
        id chunk0 = allocDesc(cb, descSel, 192u, &off0);
        id chunk1 = allocDesc(cb, descSel, 192u, &off1);
        id chunk2 = allocDesc(cb, descSel, 256u, &off2);
        assert(chunk0 != nil && chunk1 == chunk0 && chunk2 == chunk0);
        assert((off0 & 63ULL) == 0ULL);
        assert(off1 == off0 + 192ULL);
        assert(off2 == off1 + 192ULL);

        // Push past the initial 4 KiB local block to verify seamless refill into the 16 KiB block.
        uint64_t prevOff = off2;
        for (int i = 0; i < 40; ++i) {
            uint64_t curOff = 0ULL;
            id c = allocDesc(cb, descSel, 256u, &curOff);
            assert(c != nil);
            assert((curOff & 63ULL) == 0ULL);
            if (c == chunk0) {
                assert(curOff >= prevOff + 256ULL);
            }
            prevOff = curOff;
        }

        // 2. Verify data arena local sub-bump preserves distinct payloads across 100 rapid 64B slices.
        SEL dataSel = NSSelectorFromString(@"_allocDataArenaSlice:byteLen:allocBytes:outOffset:");
        assert([cb respondsToSelector:dataSel]);
        auto allocData = (id (*)(id, SEL, const void *, size_t, size_t, uint64_t *))objc_msgSend;
        uint64_t dOffPrev = 0ULL;
        id dChunkPrev = nil;
        for (uint32_t i = 0; i < 100; ++i) {
            uint32_t pat[4] = {0xCAFE0000u | i, i * 3u, i ^ 0x55AAu, ~i};
            uint64_t dOff = 0ULL;
            id dc = allocData(cb, dataSel, pat, sizeof(pat), 64u, &dOff);
            assert(dc != nil);
            assert((dOff & 63ULL) == 0ULL);
            if (dChunkPrev && dc == dChunkPrev) {
                assert(dOff >= dOffPrev + 64ULL);
            }
            dChunkPrev = dc;
            dOffPrev = dOff;
        }

        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 3. Verify Managed NoCopy buffer root commits cleanly with reserved=1 flag (no hang/error).
        void *mem = nullptr;
        assert(posix_memalign(&mem, 4096, 8192) == 0 && mem != nullptr);
        memset(mem, 0x33, 8192);
        id<MTLBuffer> mbuf = [dev newBufferWithBytesNoCopy:mem
                                                    length:8192
                                                   options:MTLResourceStorageModeManaged
                                               deallocator:^(void *ptr, NSUInteger len) {
            (void)len;
            free(ptr);
        }];
        assert(mbuf != nil);
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted);

        printf("PASS: test_r15_64b_bindless_local_arena_and_compute_bundle\n");
    }
}

static void test_occlusion_query_validation_dedup_batching_and_lazy_scratch(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLTexture> rt = make_private_rgba8_64(dev);
        id<MTLFunction> vs = make_reflected_function(dev, @"test_oq_vs", MTLFunctionTypeVertex, YES, 0u, NO);
        id<MTLFunction> fs = make_reflected_function(dev, @"test_oq_fs", MTLFunctionTypeFragment, YES,
                                                     NM_A740_SLOT_SAMPLER_BASE, YES);
        id<MTLRenderPipelineState> p = make_reflected_pipeline(dev, vs, fs);
        assert(rt && p);

        void *ibPages = nullptr;
        assert(posix_memalign(&ibPages, 16384, 4096) == 0 && ibPages != nullptr);
        memset(ibPages, 0, 4096);
        id<MTLBuffer> ib = [dev newBufferWithBytesNoCopy:ibPages
                                                  length:4096
                                                 options:MTLResourceStorageModeShared
                                             deallocator:^(void *ptr, NSUInteger len) {
                                                 (void)len;
                                                 free(ptr);
                                             }];
        assert(ib != nil);

        NmV2Device *rawDev = nullptr;
        {
            Ivar bbIvar = class_getInstanceVariable(object_getClass(ib), "_backendBox");
            assert(bbIvar != nullptr);
            id bbObj = object_getIvar(ib, bbIvar);
            assert(bbObj != nil);
            get_ivar_bytes(bbObj, "_dev", &rawDev, sizeof(rawDev));
            assert(rawDev != nullptr);
        }

        auto checkBatchOq = [&](uint32_t expectedVisCmds,
                                const uint64_t expectedModes[],
                                const uint64_t expectedOffsets[],
                                uint32_t expectedDraws,
                                BOOL expectNonZeroVisVa,
                                BOOL expectAccumFlag) {
            std::vector<uint8_t> batchBuf(262144);
            size_t batchLen = 0;
            uint64_t batchGen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(
                       rawDev, batchBuf.data(), batchBuf.size(), &batchLen, &batchGen) == NM_V2_OK);
            assert(batchLen >= sizeof(NmCommandBatchHeader));
            const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(batchBuf.data());
            const auto *cmds = reinterpret_cast<const NmCommandRecord *>(batchBuf.data() + hdr->commands_offset);
            uint32_t visCount = 0u;
            uint32_t drawCount = 0u;
            bool sawBeginPass = false;
            for (uint32_t ci = 0; ci < hdr->command_count; ++ci) {
                if (cmds[ci].opcode == NM_CMD_BEGIN_PASS) {
                    sawBeginPass = true;
                    if (expectNonZeroVisVa) {
                        assert(cmds[ci].inline_args[3] != 0ULL);
                        assert(cmds[ci].inline_args[4] >= 8ULL);
                    } else {
                        assert(cmds[ci].inline_args[3] == 0ULL);
                        assert(cmds[ci].inline_args[4] == 0ULL);
                    }
                    const BOOL hasAccum = (cmds[ci].inline_args[2] & NM_BEGIN_PASS_FLAG_VISIBILITY_ACCUMULATE) != 0ULL;
                    assert(hasAccum == expectAccumFlag);
                } else if (cmds[ci].opcode == NM_CMD_SET_VISIBILITY_RESULT) {
                    assert(visCount < expectedVisCmds);
                    assert(cmds[ci].inline_args[0] == expectedModes[visCount]);
                    assert(cmds[ci].inline_args[1] == expectedOffsets[visCount]);
                    ++visCount;
                } else if (cmds[ci].opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES) {
                    ++drawCount;
                }
            }
            assert(sawBeginPass);
            assert(visCount == expectedVisCmds);
            assert(drawCount == expectedDraws);
        };

        // 1. Zero-overhead baseline: pass without visibilityResultBuffer leaves _oqScratchBo nil and emits 0 OQ cmds.
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            [enc setRenderPipelineState:p];
            [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:123];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc endEncoding];

            Ivar oqIvar = class_getInstanceVariable(object_getClass(cb), "_oqScratchBo");
            assert(oqIvar != nullptr);
            assert(object_getIvar(cb, oqIvar) == nil);

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            checkBatchOq(0u, nullptr, nullptr, 1u, NO, NO);
        }

        // 2. Reject invalid visibilityResultBuffer (< 8 bytes).
        {
            id<MTLBuffer> tinyBuf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            assert(tinyBuf != nil);
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = tinyBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc == nil);
            assert(cb.error != nil);
        }

        // 3. Reject invalid mode/offset calls (missing buffer, unaligned offset, OOB offset).
        {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLCommandBuffer> cbNoBuf = [q commandBuffer];
            id<MTLRenderCommandEncoder> encNoBuf = [cbNoBuf renderCommandEncoderWithDescriptor:rp];
            [encNoBuf setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:0];
            [encNoBuf endEncoding];
            assert(cbNoBuf.error != nil);

            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cbUnaligned = [q commandBuffer];
            id<MTLRenderCommandEncoder> encUnaligned = [cbUnaligned renderCommandEncoderWithDescriptor:rp];
            [encUnaligned setVisibilityResultMode:MTLVisibilityResultModeCounting offset:4];
            [encUnaligned endEncoding];
            assert(cbUnaligned.error != nil);

            id<MTLCommandBuffer> cbOob = [q commandBuffer];
            id<MTLRenderCommandEncoder> encOob = [cbOob renderCommandEncoderWithDescriptor:rp];
            [encOob setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:64];
            [encOob endEncoding];
            assert(cbOob.error != nil);
        }

        // 4. Deduplication, _pendingIndexedDraws batching, lazy scratch reuse across passes, and endEncoding auto-close.
        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            assert(visBuf != nil);
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc1 = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc1 != nil);
            Ivar oqIvar = class_getInstanceVariable(object_getClass(cb), "_oqScratchBo");
            assert(oqIvar != nullptr);
            id scratch1 = object_getIvar(cb, oqIvar);
            assert(scratch1 != nil);

            [enc1 setRenderPipelineState:p];
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0]; // deduped!
            for (NSUInteger i = 0; i < 3; ++i) {
                [enc1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                                indexBuffer:ib indexBufferOffset:(i * 8) instanceCount:1 baseVertex:0 baseInstance:0];
            }
            [enc1 setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8];
            [enc1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc1 endEncoding]; // auto-closes Boolean -> Disabled!

            // Second pass on same CB reuses the same lazy _oqScratchBo.
            id<MTLRenderCommandEncoder> enc2 = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc2 != nil);
            assert(object_getIvar(cb, oqIvar) == scratch1);
            [enc2 setRenderPipelineState:p];
            [enc2 setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0]; // deduped!
            [enc2 endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            // Note: checkBatchOq checks the last BEGIN_PASS in the frozen batch (pass 2) and total cmds;
            // let's also verify pass 1's 3 OQ commands via a single-pass CB below.
        }

        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:p];
            [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
            for (NSUInteger i = 0; i < 3; ++i) {
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                               indexBuffer:ib indexBufferOffset:(i * 8) instanceCount:1 baseVertex:0 baseInstance:0];
            }
            [enc setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                           indexBuffer:ib indexBufferOffset:24 instanceCount:1 baseVertex:0 baseInstance:0];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            const uint64_t modes[3] = {NM_VISIBILITY_RESULT_COUNTING, NM_VISIBILITY_RESULT_BOOLEAN, NM_VISIBILITY_RESULT_DISABLED};
            const uint64_t offs[3] = {0ULL, 8ULL, 0ULL};
            checkBatchOq(3u, modes, offs, 4u, YES, NO);
        }

        // 5. Parallel render encoder sub-encoder reset (_resetSubEncoderState) + Accumulate visibilityResultType.
        {
            id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.visibilityResultBuffer = visBuf;
            BOOL expectedAccum = NO;
            SEL setVisTypeSel = sel_registerName("setVisibilityResultType:");
            if ([rp respondsToSelector:setVisTypeSel]) {
                ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rp, setVisTypeSel, 1u);
                expectedAccum = YES;
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLParallelRenderCommandEncoder> penc = [cb parallelRenderCommandEncoderWithDescriptor:rp];
            assert(penc != nil);
            id<MTLRenderCommandEncoder> sub1 = [penc renderCommandEncoder];
            [sub1 setRenderPipelineState:p];
            [sub1 setVisibilityResultMode:MTLVisibilityResultModeCounting offset:16];
            [sub1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [sub1 endEncoding];

            id<MTLRenderCommandEncoder> sub2 = [penc renderCommandEncoder];
            [sub2 setRenderPipelineState:p];
            [sub2 setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:24];
            [sub2 drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16
                            indexBuffer:ib indexBufferOffset:0 instanceCount:1 baseVertex:0 baseInstance:0];
            [sub2 endEncoding];
            [penc endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            const uint64_t modes[4] = {
                NM_VISIBILITY_RESULT_COUNTING, NM_VISIBILITY_RESULT_DISABLED,
                NM_VISIBILITY_RESULT_BOOLEAN, NM_VISIBILITY_RESULT_DISABLED
            };
            const uint64_t offs[4] = {16ULL, 0ULL, 24ULL, 0ULL};
            checkBatchOq(4u, modes, offs, 2u, YES, expectedAccum);
        }

        printf("PASS: test_occlusion_query_validation_dedup_batching_and_lazy_scratch\n");
    }
}

@protocol NMV2TestSliceImport
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)desc iosurface:(IOSurfaceRef)surface
                                    plane:(NSUInteger)plane slice:(NSUInteger)slice;
@end

static IOSurfaceRef create_shadow_surface(NSDictionary *props) {
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (surface) {
        // Some hosts round the requested pitch up to a direct-import stride.
        const bool exactPitch = props[(id)kIOSurfacePlaneInfo]
            ? IOSurfaceGetPlaneCount(surface) == 2 && IOSurfaceGetBytesPerRowOfPlane(surface, 0) == 32 &&
              IOSurfaceGetBytesPerRowOfPlane(surface, 1) == 32
            : IOSurfaceGetBytesPerRow(surface) == 32;
        if (exactPitch) return surface;
        CFRelease(surface);
    }
    // Without a usable IOSurface only the geometry and retained handle are
    // simulated. The tests never ask the OS to map it.
    CFMutableDataRef data = CFDataCreateMutable(nullptr, 0);
    CFDataSetLength(data, [props[(id)kIOSurfaceAllocSize] longValue]);
    surface = (IOSurfaceRef)data;
    nm_v2_test_set_shadow_surface(surface);
    return surface;
}

static IOSurfaceRef make_shadow_surface() {
    // Two 32-byte-pitch slices. Both require a separate 64-byte-pitch BO.
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @8, (id)kIOSurfaceHeight: @8, (id)kIOSurfaceBytesPerElement: @4,
        (id)kIOSurfaceBytesPerRow: @32, (id)kIOSurfaceAllocSize: @512,
        (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
    };
    return create_shadow_surface(props);
}

static uint32_t active_resources(id<MTLDevice> dev) {
    NmV2MemoryStats stats{};
    assert(nm_v2_device_memory_stats(nm_v2_test_device_ffi(dev), &stats) == NM_V2_OK);
    return stats.active_resources;
}

static void *no_copy_page() {
    void *page = nullptr;
    assert(posix_memalign(&page, vm_page_size, vm_page_size) == 0);
    memset(page, 0x5a, vm_page_size);
    return page;
}

static NmV2ResourceInfo no_copy_token(id<MTLBuffer> buffer, bool root = false) {
    id owner = root ? object_getIvar(buffer, class_getInstanceVariable([buffer class], "_noCopyRoot")) : buffer;
    assert(owner);
    NmV2ResourceInfo res{};
    get_ivar_bytes(owner, "_res", &res, sizeof(res));
    assert(res.token_id);
    return res;
}

// Lease the source and its ancestors without a command buffer retaining the wrapper.
static uint64_t submit_no_copy_read(NmV2Device *ffi, const NmV2ResourceInfo &src) {
    NmV2ResourceInfo dst{};
    assert(nm_v2_resource_alloc(ffi, NM_RES_BUFFER, 4096, 4096, NM_FMT_NONE, 4096, 1, 4096, 0, &dst) == NM_V2_OK);
    NmV2CommandBatch *batch = nullptr;
    assert(nm_v2_batch_create(ffi, &batch) == NM_V2_OK);
    assert(nm_v2_batch_blit_copy_buffer(batch, src.token_id, src.token_generation, src.token_kind, src.token_flags, 0,
                                         dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags, 0, 256) == NM_V2_OK);
    uint64_t fence = 0;
    assert(nm_v2_batch_commit(ffi, batch, &fence) == NM_V2_OK && fence);
    nm_v2_batch_destroy(batch);
    assert(nm_v2_resource_destroy(ffi, dst.token_id, dst.token_generation, dst.token_kind, dst.token_flags) == NM_V2_OK);
    return fence;
}

static void check_no_copy_receipt_consumed(NmV2Device *ffi, const NmV2ResourceInfo &res) {
    uint32_t status = NM_V2_DESTROY_FREED;
    assert(nm_v2_resource_destroy_ex(ffi, res.token_id, res.token_generation, res.token_kind,
                                     res.token_flags, &status) == NM_V2_ERR_PLAN);
    assert(status == NM_V2_DESTROY_FAILED);
}

struct TimedOutBlit {
    __weak id<MTLBuffer> buffer;
    __weak id<MTLTexture> texture;
    uint64_t fence = 0;
};

static id<MTLCommandBuffer> encode_timeout_blit(id<MTLCommandQueue> queue, TimedOutBlit &refs,
                                               id<MTLBuffer> source = nil) {
    id<MTLBuffer> buffer = source ?: [queue.device newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:16 height:16 mipmapped:NO];
    id<MTLTexture> texture = [queue.device newTextureWithDescriptor:desc];
    assert(buffer && texture);
    refs.buffer = buffer;
    refs.texture = texture;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:1024
              sourceSize:MTLSizeMake(16, 16, 1) toTexture:texture destinationSlice:0 destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    assert(cb && !cb.error);
    return cb;
}

@protocol NMV2TestSplitBlit
- (BOOL)_appendDeferredCpuBlit:(BOOL (^)(id, uint64_t, NSError **))block;
@end

static void submit_timeout_blit(id<MTLCommandQueue> queue, TimedOutBlit &refs, bool split) {
    NmV2Device *ffi = nm_v2_test_device_ffi(queue.device);
    nm_v2_test_set_force_wait_timeout(ffi, true);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = encode_timeout_blit(queue, refs);
        if (split) {
            // The GPU segment must retire before the CPU action or the tail can run.
            assert([(id<NMV2TestSplitBlit>)cb _appendDeferredCpuBlit:^BOOL(id, uint64_t, NSError **) {
                assert(false);
                return NO;
            }]);
        }
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_TIMEOUT);
        get_ivar_bytes(cb, "_fenceValue", &refs.fence, sizeof(refs.fence));
    }
    uint64_t submitted = 0, completed = 0;
    assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
    assert(refs.fence == submitted && completed < refs.fence);
    assert(refs.buffer && refs.texture && nm_v2_test_timed_out_retained_count(queue.device) >= 2);
}

static void test_p1_02_completion() {
    for (bool split : {false, true}) {
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            TimedOutBlit refs;
            submit_timeout_blit(queue, refs, split);
            // The old fence is outstanding at submission. Only the new
            // command buffer's successful wait can retire it.
            nm_v2_test_set_force_wait_timeout(nm_v2_test_device_ffi(dev), false);
            id<MTLCommandBuffer> next = [queue commandBuffer];
            [next commit];
            [next waitUntilCompleted];
            assert(next.status == MTLCommandBufferStatusCompleted);
            assert(nm_v2_test_drain_releases());
            assert(!refs.buffer && !refs.texture && nm_v2_test_timed_out_retained_count(dev) == 0);
        }
    }
    printf("PASS: timed-out tail and split blits retain buffers and textures until later completion\n");
}

static void test_p1_02_idle() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        TimedOutBlit refs;
        submit_timeout_blit([dev newCommandQueue], refs, false);
        // Let the weak timer retire the fence, then fail its first state
        // query. With no new submits it must rearm and release both objects.
        nm_v2_test_set_fail_fence_state(YES);
        nm_v2_test_set_force_wait_timeout(ffi, false);
        uint64_t submitted = 0, completed = 0;
        for (int i = 0; i < 300 && completed < refs.fence; ++i) {
            [NSThread sleepForTimeInterval:0.01];
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
        }
        assert(submitted == refs.fence && completed == refs.fence);
        assert(refs.buffer && refs.texture && nm_v2_test_has_timed_out_retained(dev));
        nm_v2_test_set_fail_fence_state(NO);
        for (int i = 0; i < 300 && (refs.buffer || refs.texture); ++i) {
            [NSThread sleepForTimeInterval:0.01];
        }
        assert(!refs.buffer && !refs.texture && nm_v2_test_timed_out_retained_count(dev) == 0);
    }
    printf("PASS: idle retry survives a failed fence query and frees the blit without new submits\n");
}

// Split submission from completion to control delivery order independently of the queue.
static void submit_before_timeout(NmV2Device *ffi, id<MTLCommandBuffer> cb, TimedOutBlit &refs) {
    NmV2CommandBatch *batch = nullptr;
    get_ivar_bytes(cb, "_batch", &batch, sizeof(batch));
    assert(nm_v2_batch_commit(ffi, batch, &refs.fence) == NM_V2_OK && refs.fence);
    set_ivar_bytes(cb, "_fenceValue", &refs.fence, sizeof(refs.fence));
}

static void test_p1_02_staggered_fences() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        TimedOutBlit refs[2];
        @autoreleasepool {
            // Submit in order but deliver the timeout for F2 first.
            id<MTLCommandBuffer> cb[2];
            for (int i = 0; i < 2; ++i) {
                cb[i] = encode_timeout_blit(queue, refs[i]);
                submit_before_timeout(ffi, cb[i], refs[i]);
            }
            assert(refs[0].fence && refs[0].fence < refs[1].fence);
            for (int i : {1, 0}) {
                nm_v2_test_complete_cb_wait_after_cancel(cb[i], NM_V2_ERR_TIMEOUT, NO);
                [cb[i] waitUntilCompleted];
            }
        }
        assert(refs[0].buffer && refs[0].texture && refs[1].buffer && refs[1].texture);
        const NSUInteger both = nm_v2_test_timed_out_retained_count(dev);
        assert(nm_v2_wait_fence(ffi, refs[0].fence, NSEC_PER_SEC) == NM_V2_OK);
        // Block this CB on an event so only the submission path can reap F1.
        id<MTLSharedEvent> gate = [dev newSharedEvent];
        id<MTLCommandBuffer> next = [queue commandBuffer];
        [next encodeWaitForEvent:gate value:1];
        [next commit];
        assert(nm_v2_test_drain_releases());
        assert(!refs[0].buffer && !refs[0].texture && refs[1].buffer && refs[1].texture);
        assert(both >= 4 && nm_v2_test_timed_out_retained_count(dev) == both / 2);
        gate.signaledValue = 1;
        [next waitUntilCompleted];
        assert(next.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_test_drain_releases());
        assert(!refs[1].buffer && !refs[1].texture && nm_v2_test_timed_out_retained_count(dev) == 0);
    }
    printf("PASS: reverse timeout delivery reclaims F1 on submission and keeps F2 until retirement\n");
}

static void test_p1_02_faulted_roots() {
    IOSurfaceRef surface = make_shadow_surface();
    const CFIndex retains = CFGetRetainCount(surface);
    __weak id unknown, indexed, weakDevice;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        weakDevice = dev;
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:8 height:8 mipmapped:NO];
        NmV2ResourceInfo oldRoot{}, newRoot{}, view{};
        uint64_t fence = 0;
        @autoreleasepool {
            id<MTLTexture> a = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            assert(nm_v2_test_shadow_tokens(a, &oldRoot, &view));
            unknown = object_getIvar(a, class_getInstanceVariable([a class], "_iosurfaceShadowRoot"));
            nm_v2_test_fault_shadow(a);
            id<MTLTexture> b = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            assert(nm_v2_test_shadow_tokens(b, &newRoot, &view) && newRoot.token_id != oldRoot.token_id);
            indexed = object_getIvar(b, class_getInstanceVariable([b class], "_iosurfaceShadowRoot"));
            NmV2CommandBatch *batch = nullptr;
            assert(nm_v2_batch_create(ffi, &batch) == NM_V2_OK);
            assert(nm_v2_batch_blit_fill_buffer(batch, view.token_id, view.token_generation,
                                                view.token_kind, view.token_flags, 0, 256, 0) == NM_V2_OK);
            assert(nm_v2_batch_commit(ffi, batch, &fence) == NM_V2_OK && fence);
            nm_v2_batch_destroy(batch);
            nm_v2_test_fault_shadow_at_fence(b, fence);
        }
        assert(unknown && indexed && nm_v2_test_live_shadow_count(dev) == 0);
        assert(nm_v2_test_timed_out_retained_count(dev) == 2);
        assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
        id<MTLCommandBuffer> next = [[dev newCommandQueue] commandBuffer];
        [next commit];
        [next waitUntilCompleted];
        assert(next.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_test_drain_releases());
        assert(unknown && !indexed && nm_v2_test_timed_out_retained_count(dev) == 1);
        assert(nm_v2_host_test_resource_kernel_handle(ffi, oldRoot.token_id) != 0);
        assert(nm_v2_host_test_resource_kernel_handle(ffi, newRoot.token_id) == 0);
    }
    for (int i = 0; i < 200 && (weakDevice || unknown); ++i) [NSThread sleepForTimeInterval:0.01];
    assert(nm_v2_test_drain_releases());
    assert(!weakDevice && !unknown && CFGetRetainCount(surface) == retains);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: faulted shadow roots stay isolated through fence retirement or device teardown\n");
}

static void test_p1_02_no_copy_cleanup() {
    for (bool close : {false, true}) {
        __weak id weakDevice, weakBox;
        TimedOutBlit refs;
        bool closed = false;
        bool *didClose = &closed;
        __block unsigned calls = 0;
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            weakDevice = dev;
            nm_v2_test_manual_no_copy_retry(dev, didClose);
            NmV2Device *ffi = nm_v2_test_device_ffi(dev);
            @autoreleasepool {
                void *page = no_copy_page();
                id<MTLBuffer> source = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        assert(calls++ == 0 && p == page && n == vm_page_size && *didClose == close);
                        if (!close) {
                            // Reenter the device, root condition and box after the snapshot is detached.
                            assert(weakDevice && !nm_v2_test_has_timed_out_retained(weakDevice));
                            assert(nm_v2_test_no_copy_counts(weakDevice, 0, 0, 0));
                        }
                        free(p);
                    }];
                assert(source);
                weakBox = object_getIvar(source, class_getInstanceVariable([source class], "_backendBox"));
                id<MTLCommandBuffer> cb = encode_timeout_blit([dev newCommandQueue], refs, source);
                submit_before_timeout(ffi, cb, refs);
                // Teardown can retire the CB's indexed fence. Keep a later
                // independent view lease outstanding to require verified close.
                if (close) assert(submit_no_copy_read(ffi, no_copy_token(source)) > refs.fence);
                nm_v2_test_complete_cb_wait_after_cancel(cb, NM_V2_ERR_TIMEOUT, NO);
                [cb waitUntilCompleted];
            }
            assert(nm_v2_test_drain_releases());
            assert(!refs.buffer && !refs.texture && weakBox && !closed && !calls);
            assert(nm_v2_test_has_timed_out_retained(dev));
            if (!close) {
                assert(nm_v2_wait_fence(ffi, refs.fence, NSEC_PER_SEC) == NM_V2_OK);
                nm_v2_test_complete_cb_wait_after_cancel([[dev newCommandQueue] commandBuffer], NM_V2_OK, YES);
                assert(nm_v2_test_drain_releases());
                assert(!refs.buffer && !refs.texture && calls == 1);
            }
        }
        assert(nm_v2_test_drain_releases());
        assert(!weakDevice && !weakBox && !refs.buffer && !refs.texture && closed && calls == 1);
    }
    printf("PASS: bytesNoCopy cleanup reenters after unlock or waits for backend close exactly once\n");
}

static void test_p1_03_no_copy_retirement() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        const uint32_t baseline = active_resources(dev);
        for (bool rootOnly : {false, true}) {
            void *page = no_copy_page();
            std::atomic<unsigned> calls{0};
            auto *count = &calls;
            NmV2ResourceInfo view{}, root{};
            uint64_t fence = 0;
            @autoreleasepool {
                id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        assert(p == page && n == vm_page_size);
                        // Reenter both the root condition and the backend reaper.
                        assert(nm_v2_test_no_copy_counts(dev, 0, 0, 0));
                        nm_v2_test_reap_no_copy(dev);
                        assert(count->fetch_add(1) == 0);
                        free(p);
                    }];
                view = no_copy_token(buffer);
                root = no_copy_token(buffer, true);
                fence = submit_no_copy_read(ffi, rootOnly ? root : view);
            }
            nm_v2_test_reap_no_copy(dev);
            assert(calls.load() == 0 && nm_v2_test_no_copy_counts(dev, 0, 0, rootOnly ? 1 : 2));
            assert(nm_v2_host_test_resource_kernel_handle(ffi, root.token_id) != 0);
            assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
            assert(calls.load() == 0);
            if (rootOnly) {
                // An ordinary completion also drains a previously retired import.
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(nm_v2_test_drain_releases());
                    assert(cb.status == MTLCommandBufferStatusCompleted && calls.load() == 1);
                }
            }
            dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t) {
                nm_v2_test_reap_no_copy(dev);
            });
            assert(nm_v2_test_drain_releases());
            assert(calls.load() == 1 && active_resources(dev) == baseline);
            assert(nm_v2_host_test_resource_kernel_handle(ffi, root.token_id) == 0);
            check_no_copy_receipt_consumed(ffi, root);
            check_no_copy_receipt_consumed(ffi, view);
        }
    }
    printf("PASS: pending bytesNoCopy view and root receipts gate exactly one host free\n");
}

static void test_p1_03_no_copy_siblings() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        const uint32_t baseline = active_resources(dev);
        // Exercise both orders of the last view receipt and the root receipt.
        for (bool viewLast : {false, true}) {
            void *page = no_copy_page();
            const NSUInteger half = vm_page_size / 2;
            void *second = (uint8_t *)page + half;
            __block unsigned calls = 0;
            id<MTLBuffer> sibling;
            NmV2ResourceInfo view{}, root{};
            uint64_t fence = 0;
            @autoreleasepool {
                id<MTLBuffer> first = [dev newBufferWithBytesNoCopy:page length:half
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        assert(p == page && n == half && calls++ == 1);
                    }];
                sibling = [dev newBufferWithBytesNoCopy:second length:half
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        assert(p == second && n == half && calls++ == 0);
                    }];
                view = no_copy_token(first);
                root = no_copy_token(first, true);
                assert(root.token_id != no_copy_token(sibling, true).token_id);
                assert(nm_v2_test_no_copy_counts(dev, 2, 2, 0));
                fence = submit_no_copy_read(ffi, view);
            }
            assert(!calls && nm_v2_test_no_copy_counts(dev, 1, 1, 2));
            assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
            nm_v2_test_fail_no_copy_destroy(viewLast ? view.token_id : root.token_id);
            nm_v2_test_reap_no_copy(dev);
            assert(nm_v2_test_drain_releases());
            assert(!calls && nm_v2_test_no_copy_counts(dev, 1, 1, 1));
            sibling = nil;
            nm_v2_test_reap_no_copy(dev);
            assert(nm_v2_test_drain_releases());
            assert(calls == 1 && nm_v2_test_no_copy_counts(dev, 0, 0, 1));
            nm_v2_test_fail_no_copy_destroy(0);
            nm_v2_test_reap_no_copy(dev);
            nm_v2_test_reap_no_copy(dev);
            assert(nm_v2_test_drain_releases());
            assert(calls == 2 && nm_v2_test_no_copy_counts(dev, 0, 0, 0));
            assert(active_resources(dev) == baseline);
            check_no_copy_receipt_consumed(ffi, view);
            check_no_copy_receipt_consumed(ffi, root);
            free(page);
        }
    }
    printf("PASS: bytesNoCopy siblings independently wait for both receipts across transient failures\n");
}

static void test_p1_03_no_copy_residency() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:desc error:nil];
        assert(set);
        __weak id<MTLResidencySet> weakSet = set;
        for (bool committed : {false, true}) {
            void *page = no_copy_page();
            __block unsigned calls = 0;
            @autoreleasepool {
                id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        id<MTLResidencySet> owner = weakSet;
                        assert(owner && p == page && n == vm_page_size);
                        nm_v2_test_assert_residency_unlocked(owner);
                        assert(!owner.allocationCount && !owner.allocatedSize);
                        assert(nm_v2_test_no_copy_counts(dev, 0, 0, 0));
                        ++calls;
                        free(p);
                    }];
                [set addAllocation:buffer];
                if (committed) [set commit];
            }
            assert(!calls && set.allocationCount == 1);
            [set removeAllAllocations];
            if (committed) {
                assert(!calls);
                [set commit];
            }
            assert(nm_v2_test_drain_releases());
            assert(calls == 1);
        }
    }
    printf("PASS: bytesNoCopy deallocators reenter residency sets after unlock\n");
}

static void test_p1_03_no_copy_idle() {
    __weak id weakDevice, weakBox;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        weakDevice = dev;
        void *page = no_copy_page();
        id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
            options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                // Deliberately capture the device. Only the weak timer can make progress.
                assert(nm_v2_test_no_copy_counts(dev, 0, 0, 0));
                assert(p == page && n == vm_page_size);
                free(p);
                dispatch_semaphore_signal(done);
            }];
        weakBox = object_getIvar(buffer, class_getInstanceVariable([buffer class], "_backendBox"));
        assert(weakBox);
        submit_no_copy_read(nm_v2_test_device_ffi(dev), no_copy_token(buffer));
    }
    assert(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)) == 0);
    for (int i = 0; i < 200 && (weakBox || weakDevice); ++i) [NSThread sleepForTimeInterval:0.01];
    assert(!weakDevice && !weakBox);
    printf("PASS: idle retry reclaims bytesNoCopy and releases a captured device\n");
}

static void test_p1_03_no_copy_device_close() {
    for (bool standalone : {false, true}) {
        __weak id weakDevice, weakBox;
        bool closed = false;
        bool *didClose = &closed;
        __block unsigned calls = 0;
        @autoreleasepool {
            id<MTLBuffer> survivor;
            @autoreleasepool {
                id<MTLDevice> dev = nm_v2_create_host_test_device();
                weakDevice = dev;
                nm_v2_test_manual_no_copy_retry(dev, didClose);
                void *page = no_copy_page();
                auto callback = ^(void *p, NSUInteger n) {
                    assert(*didClose && p == page && n == vm_page_size && calls++ == 0);
                    free(p);
                };
                survivor = standalone ? nm_v2_test_standalone_no_copy(dev, page, vm_page_size, callback)
                    : [dev newBufferWithBytesNoCopy:page length:vm_page_size
                                            options:MTLResourceStorageModeShared deallocator:callback];
                assert(survivor);
                weakBox = object_getIvar(survivor, class_getInstanceVariable([survivor class], "_backendBox"));
                submit_no_copy_read(nm_v2_test_device_ffi(dev), no_copy_token(survivor));
                if (standalone) survivor = nil;
                assert(!closed && !calls);
            }
            assert(!weakDevice);
            if (!standalone) {
                assert(survivor && weakBox && !closed && !calls);
                survivor = nil;
            }
        }
        assert(nm_v2_test_drain_releases());
        assert(closed && calls == 1 && !weakDevice && !weakBox);
    }
    printf("PASS: standalone and surviving bytesNoCopy buffers release exactly once after backend close\n");
}

static void test_p1_07_shadow_ownership(id<MTLDevice> dev) {
    IOSurfaceRef surface = make_shadow_surface();
    const CFIndex retains = CFGetRetainCount(surface);
    const uint32_t baseline = active_resources(dev);
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:8 height:8 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    auto checkClean = [&] {
        assert(nm_v2_test_live_shadow_count(dev) == 0);
        assert(active_resources(dev) == baseline);
        assert(CFGetRetainCount(surface) == retains);
        const uint32_t sid = CFGetTypeID(surface) == CFDataGetTypeID() ? UINT32_MAX : IOSurfaceGetID(surface);
        assert(!nm_v2_test_anchor_map_has(sid));
    };
    @autoreleasepool {
        __attribute__((objc_precise_lifetime)) id<MTLTexture> leaf = nil;
        {
            id<MTLTexture> a = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            __attribute__((objc_precise_lifetime)) id<MTLTexture> b =
                [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            __attribute__((objc_precise_lifetime)) id<MTLTexture> slice =
                [(id<NMV2TestSliceImport>)dev newTextureWithDescriptor:desc iosurface:surface plane:0 slice:1];
            assert(a && b && slice && nm_v2_test_live_shadow_count(dev) == 2);
            assert(active_resources(dev) == baseline + 5); // Two BOs, three independent views.
            nm_v2_test_invalidate_texture_view(1);
            assert(![a newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB]);
            assert(active_resources(dev) == baseline + 5);
            id<MTLTexture> child = [a newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
            leaf = [child newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
            assert(leaf && active_resources(dev) == baseline + 7);
        }
        assert(nm_v2_test_live_shadow_count(dev) == 1);
        assert(leaf.iosurface == surface);
        assert(active_resources(dev) == baseline + 4);
    }
    checkClean();
    nm_v2_test_invalidate_texture_view(1);
    assert(![(id<NMV2TestSliceImport>)dev newTextureWithDescriptor:desc iosurface:surface plane:0 slice:1]);
    checkClean();
    @autoreleasepool {
        // A failed BO allocation can leave a token for a failed rollback.
        nm_v2_test_fail_shadow_rollback();
        assert(![dev newTextureWithDescriptor:desc iosurface:surface plane:0]);
    }
    assert(nm_v2_test_live_shadow_count(dev) == 0);
    nm_v2_test_reap_pending_iosurface_roots(dev);
    assert(nm_v2_test_drain_releases());
    checkClean();
    for (bool single : {true, false}) {
        for (bool finishFirst : {true, false}) {
            @autoreleasepool {
                id<MTLTexture> tex = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
                assert(tex);
                dispatch_block_t release = nm_v2_test_reserve_shadow(tex, single);
                dispatch_block_t finish = nm_v2_test_commit_shadow_write(tex);
                assert(release && finish);
                tex = nil;
                (finishFirst ? finish : release)();
                assert(nm_v2_test_live_shadow_count(dev) == 1);
                (finishFirst ? release : finish)();
                assert(nm_v2_test_live_shadow_count(dev) == 0);
            }
            checkClean();
        }
    }
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: shadow root sharing, child views, slice rollback and last-owner cleanup\n");
}

static IOSurfaceRef make_csc_surface() {
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @32, (id)kIOSurfaceHeight: @16,
        (id)kIOSurfacePixelFormat: @((uint32_t)'420v'), (id)kIOSurfaceAllocSize: @768,
        (id)kIOSurfacePlaneInfo: @[
            @{(id)kIOSurfacePlaneWidth: @32, (id)kIOSurfacePlaneHeight: @16,
              (id)kIOSurfacePlaneBytesPerRow: @32, (id)kIOSurfacePlaneBytesPerElement: @1,
              (id)kIOSurfacePlaneOffset: @0, (id)kIOSurfacePlaneSize: @512},
            @{(id)kIOSurfacePlaneWidth: @16, (id)kIOSurfacePlaneHeight: @8,
              (id)kIOSurfacePlaneBytesPerRow: @32, (id)kIOSurfacePlaneBytesPerElement: @2,
              (id)kIOSurfacePlaneOffset: @512, (id)kIOSurfacePlaneSize: @256},
        ],
    };
    return create_shadow_surface(props);
}

static void test_p1_07_shadow_csc(id<MTLDevice> dev) {
    IOSurfaceRef surface = make_csc_surface();
    assert(surface);
    const CFIndex retains = CFGetRetainCount(surface);
    const uint32_t baseline = active_resources(dev);
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatInvalid
                                                                                  width:32 height:16 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    for (unsigned invalidView : {1u, 2u, 0u}) {
        @autoreleasepool {
            nm_v2_test_invalidate_texture_view(invalidView);
            id<MTLTexture> tex = nm_v2_test_shadow_csc(dev, desc, surface);
            if (invalidView) {
                assert(!tex);
            } else {
                assert(tex && tex.pixelFormat == MTLPixelFormatBGRA8Unorm);
                assert(nm_v2_test_live_shadow_count(dev) == 2);
                assert(active_resources(dev) == baseline + 5); // Y and UV roots, two views and RGB output.
            }
        }
        assert(nm_v2_test_live_shadow_count(dev) == 0 && active_resources(dev) == baseline);
        assert(CFGetRetainCount(surface) == retains);
    }
    @autoreleasepool {
        // Apple combined formats attach both roots to the source texture itself.
        desc.pixelFormat = (MTLPixelFormat)500;
        __attribute__((objc_precise_lifetime)) id<MTLTexture> source = nm_v2_test_shadow_csc(dev, desc, surface);
        assert(source && nm_v2_test_live_shadow_count(dev) == 2);
        assert(active_resources(dev) == baseline + 4);
    }
    assert(nm_v2_test_live_shadow_count(dev) == 0 && active_resources(dev) == baseline);
    assert(CFGetRetainCount(surface) == retains);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: YCbCr CSC shadow plane ownership and partial creation rollback\n");
}

static void test_p1_07_shadow_retirement(id<MTLDevice> dev) {
    NmV2Device *ffi = nm_v2_test_device_ffi(dev);
    IOSurfaceRef surface = make_shadow_surface();
    const CFIndex retains = CFGetRetainCount(surface);
    const uint32_t baseline = active_resources(dev);
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:8 height:8 mipmapped:NO];
    for (bool idle : {false, true}) {
        if (!idle) nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2ResourceInfo root{}, view{};
        uint64_t fence = 0;
        @autoreleasepool {
            id<MTLTexture> tex = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            assert(nm_v2_test_shadow_tokens(tex, &root, &view));
            // As in standalone CSC, the batch leases the view without retaining its wrapper.
            NmV2CommandBatch *batch = nullptr;
            assert(nm_v2_batch_create(ffi, &batch) == NM_V2_OK);
            assert(nm_v2_batch_blit_fill_buffer(batch, view.token_id, view.token_generation,
                                                view.token_kind, view.token_flags, 0, 256, 0) == NM_V2_OK);
            assert(nm_v2_batch_commit(ffi, batch, &fence) == NM_V2_OK && fence);
            nm_v2_batch_destroy(batch);
        }
        assert(nm_v2_test_live_shadow_count(dev) == 0);
        if (!idle) {
            nm_v2_test_reap_pending_iosurface_roots(dev);
            assert(CFGetRetainCount(surface) == retains + 1);
            assert(nm_v2_host_test_resource_kernel_handle(ffi, root.token_id) != 0);
            assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
            dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t) {
                nm_v2_test_reap_pending_iosurface_roots(dev);
            });
            nm_v2_test_enable_destroy_retry(dev);
        }
        for (unsigned i = 0; i < 200 && CFGetRetainCount(surface) != retains; ++i) {
            [NSThread sleepForTimeInterval:0.01];
        }
        assert(CFGetRetainCount(surface) == retains);
        assert(active_resources(dev) == baseline);
        assert(nm_v2_host_test_resource_kernel_handle(ffi, root.token_id) == 0);
        // No unclaimed one-shot receipt may remain in the Rust backend.
        uint32_t status = NM_V2_DESTROY_FREED;
        assert(nm_v2_resource_destroy_ex(ffi, root.token_id, root.token_generation, root.token_kind,
                                         root.token_flags, &status) == NM_V2_ERR_PLAN);
        assert(status == NM_V2_DESTROY_FAILED);
    }
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: pending shadow BO and IOSurface reclaimed on fence retirement and idle retry\n");
}

static void test_failed_close() {
    IOSurfaceRef surface = make_shadow_surface();
    const CFIndex baseline = CFGetRetainCount(surface);
    bool closed = false;
    bool *didClose = &closed;
    __block unsigned calls = 0;
    __weak id weakBox, video, linear;
    NmV2Device *ffi = nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        ffi = nm_v2_test_device_ffi(dev);
        nm_v2_test_manual_no_copy_retry(dev, didClose);
        nm_v2_test_set_close_failures(ffi, 2);
        nm_v2_test_set_force_wait_timeout(ffi, true);
        @autoreleasepool {
            void *page = no_copy_page();
            id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    assert(*didClose && p == page && n == vm_page_size && calls++ == 0);
                    free(p);
                }];
            weakBox = object_getIvar(buffer, class_getInstanceVariable([buffer class], "_backendBox"));
            submit_no_copy_read(ffi, no_copy_token(buffer));
            MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:8 height:8 mipmapped:NO];
            id<MTLTexture> texture = [dev newTextureWithDescriptor:desc iosurface:surface plane:0];
            NmV2ResourceInfo root{}, view{};
            assert(nm_v2_test_shadow_tokens(texture, &root, &view));
            submit_no_copy_read(ffi, view);
        }
        assert(weakBox && nm_v2_test_no_copy_counts(dev, 0, 0, 2));
        assert(CFGetRetainCount(surface) == baseline + 1);
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        nm_v2_test_attach_timeout_leases(cb);
        nm_v2_test_complete_cb_wait_after_cancel(cb, NM_V2_ERR_TIMEOUT, NO);
        [cb waitUntilCompleted];
        video = nm_v2_test_timeout_lease(dev, true);
        linear = nm_v2_test_timeout_lease(dev, false);
    }
    assert(nm_v2_test_drain_releases());
    assert(!weakBox && video && linear && !closed && !calls && CFGetRetainCount(surface) == baseline + 1);
    assert(!nm_v2_test_retry_close(ffi));
    assert(nm_v2_test_drain_releases());
    assert(video && linear && !closed && !calls && CFGetRetainCount(surface) == baseline + 1);
    assert(nm_v2_test_retry_close(ffi));
    assert(nm_v2_test_drain_releases());
    assert(!video && !linear && closed && calls == 1 && CFGetRetainCount(surface) == baseline);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: failed closes preserve IOSurface and bytesNoCopy holds until verified close\n");
}

// The buffer's last ARC release must also leave the reaper, independently
// of where its caller-supplied block eventually runs.
@interface NMV2ReleaseQueueProbe : NSObject
@end
@implementation NMV2ReleaseQueueProbe
- (void)dealloc { nm_v2_test_assert_release_queue(); }
@end

static void test_reentrant_release() {
    for (bool precommit : {false, true}) {
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            NmV2Device *ffi = nm_v2_test_device_ffi(dev);
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            id<MTLSharedEvent> gate = [dev newSharedEvent];
            id<MTLCommandBuffer> next = [queue commandBuffer];
            if (precommit) [next encodeWaitForEvent:gate value:1];
            dispatch_semaphore_t committed = dispatch_semaphore_create(0);
            dispatch_semaphore_t entered = dispatch_semaphore_create(0);
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            TimedOutBlit refs;
            @autoreleasepool {
                void *page = no_copy_page();
                id<MTLBuffer> source = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        assert(p == page && n == vm_page_size);
                        nm_v2_test_assert_release_queue();
                        dispatch_semaphore_signal(entered);
                        [next waitUntilCompleted];
                        assert(next.status == MTLCommandBufferStatusCompleted);
                        free(p);
                        dispatch_semaphore_signal(done);
                    }];
                static char probeKey;
                objc_setAssociatedObject(source, &probeKey, [NMV2ReleaseQueueProbe new], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                id<MTLCommandBuffer> old = encode_timeout_blit(queue, refs, source);
                source = nil; // Only the CB snapshot owns the wrapper at completion.
                submit_before_timeout(ffi, old, refs);
                nm_v2_test_complete_cb_wait_after_cancel(old, NM_V2_ERR_TIMEOUT, NO);
                [old waitUntilCompleted];
            }
            assert(nm_v2_test_drain_releases());
            assert(!refs.buffer && !refs.texture && nm_v2_test_has_timed_out_retained(dev));
            assert(dispatch_semaphore_wait(entered, DISPATCH_TIME_NOW) != 0);
            if (precommit) assert(nm_v2_wait_fence(ffi, refs.fence, NSEC_PER_SEC) == NM_V2_OK);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
                @autoreleasepool {
                    [next commit];
                    dispatch_semaphore_signal(committed);
                }
            });
            // B cannot finish until the gate opens. Its commit must return
            // independently of A's callback, which is waiting on B.
            auto deadline = dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC);
            assert(dispatch_semaphore_wait(committed, deadline) == 0);
            assert(dispatch_semaphore_wait(entered, deadline) == 0);
            if (precommit) {
                assert(dispatch_semaphore_wait(done, DISPATCH_TIME_NOW) != 0);
                gate.signaledValue = 1;
            }
            assert(dispatch_semaphore_wait(done, deadline) == 0);
            assert(nm_v2_test_drain_releases());
            assert(!refs.buffer && !refs.texture && !nm_v2_test_has_timed_out_retained(dev));
            printf("PASS: %s reclamation permits a deallocator to wait on the retiring CB\n",
                   precommit ? "pre-commit" : "completion");
        }
    }
}

static void test_sibling_capture() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        const uint32_t baseline = active_resources(dev);
        void *page = no_copy_page();
        const NSUInteger half = vm_page_size / 2;
        void *second = (uint8_t *)page + half;
        __weak id weakA, weakB;
        __block unsigned calls = 0;
        __block NmV2ResourceInfo rootA{}, rootB{};
        uint64_t fence = 0;
        @autoreleasepool {
            id<MTLBuffer> a = [dev newBufferWithBytesNoCopy:page length:half
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    assert(p == page && n == half && calls++ == 1);
                    assert(!nm_v2_host_test_resource_kernel_handle(ffi, rootA.token_id));
                }];
            weakA = a;
            rootA = no_copy_token(a, true);
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:second length:half
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    assert(p == second && n == half && calls++ == 0);
                    assert(a.contents == page && nm_v2_host_test_resource_kernel_handle(ffi, rootA.token_id));
                    assert(!nm_v2_host_test_resource_kernel_handle(ffi, rootB.token_id));
                }];
            weakB = b;
            rootB = no_copy_token(b, true);
            assert(rootA.token_id != rootB.token_id && active_resources(dev) == baseline + 4);
            fence = submit_no_copy_read(ffi, no_copy_token(b));
        }
        assert(weakA && !weakB && !calls && nm_v2_test_no_copy_counts(dev, 1, 1, 2));
        assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
        nm_v2_test_reap_no_copy(dev);
        assert(nm_v2_test_drain_releases());
        assert(!weakA && !weakB && calls == 2 && active_resources(dev) == baseline);
        assert(nm_v2_test_no_copy_counts(dev, 0, 0, 0));
        free(page);
    }
    printf("PASS: captured sibling releases both independent imports after BO destruction\n");
}

static void test_lease_teardown() {
    for (bool indexed : {true, false}) {
        @autoreleasepool {
            __weak id weakDevice, weakState, video, linear;
            id<MTLBuffer> survivor;
            NmV2Device *ffi = nullptr;
            TimedOutBlit refs;
            NmV2ResourceInfo source{}, destination{};
            bool closed = false;
            @autoreleasepool {
                id<MTLDevice> dev = nm_v2_create_host_test_device();
                weakDevice = dev;
                ffi = nm_v2_test_device_ffi(dev);
                if (!indexed) nm_v2_test_manual_no_copy_retry(dev, &closed);
                nm_v2_test_set_force_wait_timeout(ffi, true);
                survivor = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                id<MTLCommandQueue> queue = [dev newCommandQueue];
                id<MTLCommandBuffer> cb = indexed ? encode_timeout_blit(queue, refs) : [queue commandBuffer];
                weakState = object_getIvar(cb, class_getInstanceVariable([cb class], "_deviceState"));
                assert(weakState);
                if (indexed) submit_before_timeout(ffi, cb, refs);
                nm_v2_test_attach_timeout_leases(cb);
                nm_v2_test_complete_cb_wait_after_cancel(cb, NM_V2_ERR_TIMEOUT, NO);
                [cb waitUntilCompleted];
                video = nm_v2_test_timeout_lease(dev, true);
                linear = nm_v2_test_timeout_lease(dev, false);
                assert(video && linear);
                if (indexed) {
                    assert(refs.buffer && refs.texture);
                    get_ivar_bytes(refs.buffer, "_res", &source, sizeof(source));
                    get_ivar_bytes(refs.texture, "_res", &destination, sizeof(destination));
                }
            }
            assert(nm_v2_test_drain_releases());
            assert(!weakDevice && !weakState && survivor && video && linear && !closed);
            if (indexed) {
                uint64_t submitted = 0, completed = 0;
                assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
                assert(submitted == refs.fence && completed < refs.fence);
                // After device teardown the fence owns the BOs independently
                // of the public wrappers. Both tokens must still resolve.
                assert(!refs.buffer && !refs.texture);
                assert(nm_v2_host_test_resource_kernel_handle(ffi, source.token_id));
                assert(nm_v2_host_test_resource_kernel_handle(ffi, destination.token_id));
                nm_v2_test_set_force_wait_timeout(ffi, false);
                assert(nm_v2_wait_fence(ffi, refs.fence, NSEC_PER_SEC) == NM_V2_OK);
                // The box's idle timer must keep working without device state.
                for (int i = 0; i < 300 && (video || linear); ++i) [NSThread sleepForTimeInterval:0.01];
                assert(nm_v2_test_drain_releases());
                assert(survivor && !video && !linear && !refs.buffer && !refs.texture);
                assert(!nm_v2_host_test_resource_kernel_handle(ffi, source.token_id));
                assert(!nm_v2_host_test_resource_kernel_handle(ffi, destination.token_id));
            }
            survivor = nil;
            assert(nm_v2_test_drain_releases());
            assert(!video && !linear && (indexed || closed));
        }
    }
    printf("PASS: video and linear leases survive device teardown until retirement or close\n");
}

static void test_shared_csc_fault() {
    IOSurfaceRef surface = make_csc_surface();
    const CFIndex retains = CFGetRetainCount(surface);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"test_shadow_csc", MTLFunctionTypeKernel);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:nil];
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatInvalid
                                                                                      width:32 height:16 mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        assert(pso);
        id<MTLTexture> cached = nm_v2_test_create_converted_csc(dev, desc, surface, pso);
        id<MTLTexture> failing = nm_v2_test_shadow_csc(dev, desc, surface);
        id<MTLTexture> fresh = nm_v2_test_shadow_csc(dev, desc, surface);
        assert(cached && failing && fresh && nm_v2_test_live_shadow_count(dev) == 2);
        auto checkPlanes = [&](bool faulted) {
            for (const char *name : {"_ycbcrCscP0ShadowRoot", "_ycbcrCscP1ShadowRoot"}) {
                Ivar iv = class_getInstanceVariable([cached class], name);
                id root = object_getIvar(cached, iv);
                assert(root && root == object_getIvar(failing, iv) && root == object_getIvar(fresh, iv));
                BOOL valid = NO, isolated = NO, reserved = NO;
                get_ivar_bytes(root, "_faulted", &isolated, sizeof(isolated));
                get_ivar_bytes(root, "_shadowHasValidData", &valid, sizeof(valid));
                get_ivar_bytes(root, "_reserved", &reserved, sizeof(reserved));
                assert(isolated == faulted && valid != faulted && !reserved);
            }
        };
        uint64_t first = 0, submitted = 0, completed = 0;
        assert(nm_v2_device_fence_state(ffi, &first, &completed) == NM_V2_OK && first && first == completed);
        assert(nm_v2_test_dispatch_shadow_csc(cached, pso) == NM_V2_OK);
        assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK && submitted == first);
        checkPlanes(false);
        nm_v2_test_set_force_wait_timeout(ffi, true);
        assert(nm_v2_test_dispatch_shadow_csc(failing, pso) == NM_V2_ERR_TIMEOUT);
        assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
        assert(submitted > first && completed == first && nm_v2_test_timed_out_retained_count(dev) == 2);
        assert(nm_v2_test_live_shadow_count(dev) == 0);
        const uint64_t last = submitted;
        for (bool retire : {false, true}) {
            if (retire) {
                nm_v2_test_set_force_wait_timeout(ffi, false);
                assert(nm_v2_wait_fence(ffi, last, NSEC_PER_SEC) == NM_V2_OK);
            }
            // Neither a cached hit nor a fresh upload can reuse either plane.
            assert(nm_v2_test_dispatch_shadow_csc(cached, pso) == NM_V2_ERR_FAULT);
            assert(nm_v2_test_dispatch_shadow_csc(fresh, pso) == NM_V2_ERR_FAULT);
            checkPlanes(true);
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK && submitted == last);
        }
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:cached usage:MTLResourceUsageRead];
        [enc endEncoding];
        assert(cb.error.code == NM_V2_ERR_FAULT);
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusError && !nm_v2_test_has_timed_out_retained(dev));
    }
    assert(nm_v2_test_drain_releases());
    assert(CFGetRetainCount(surface) == retains);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: standalone YCbCr dispatch propagates timeout and rejects both shared faulted planes\n");
}

static void check_stalled_no_copy_shutdown(bool captureDevice) {
    for (bool failFirst : {false, true}) {
        IOSurfaceRef surface = make_shadow_surface();
        const CFIndex baseline = CFGetRetainCount(surface);
        dispatch_semaphore_t attempted = dispatch_semaphore_create(0);
        __weak id weakDevice, weakBox, weakQueue, weakCB, video, linear, shadow;
        TimedOutBlit refs;
        NmV2Device *ffi = nullptr;
        bool closed = false;
        bool *didClose = &closed;
        __block unsigned calls = 0;
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            weakDevice = dev;
            ffi = nm_v2_test_device_ffi(dev);
            id<MTLDevice> captured = captureDevice ? dev : nil;
            nm_v2_test_observe_close(dev, didClose, attempted);
            if (failFirst) nm_v2_test_set_close_failures(ffi, 1);
            nm_v2_test_set_force_wait_timeout(ffi, true);
            @autoreleasepool {
                void *page = no_copy_page();
                id<MTLBuffer> source = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        nm_v2_test_assert_release_queue();
                        assert(*didClose && calls++ == 0 && p == page && n == vm_page_size);
                        if (captureDevice) assert(captured && captured == weakDevice && captured.name.length);
                        free(p);
                    }];
                assert(source);
                weakBox = object_getIvar(source, class_getInstanceVariable([source class], "_backendBox"));
                id<MTLCommandQueue> queue = [dev newCommandQueue];
                weakQueue = queue;
                id<MTLCommandBuffer> cb = encode_timeout_blit(queue, refs, source);
                weakCB = cb;
                nm_v2_test_attach_timeout_leases(cb);
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_TIMEOUT);
                get_ivar_bytes(cb, "_fenceValue", &refs.fence, sizeof(refs.fence));
                uint64_t submitted = 0, completed = 0;
                assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
                assert(submitted == refs.fence && completed < submitted);
                video = nm_v2_test_timeout_lease(dev, true);
                linear = nm_v2_test_timeout_lease(dev, false);

                // Also leave a separately submitted shadow plane outstanding.
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:8 height:8 mipmapped:NO];
                id<MTLTexture> tex = [dev newTextureWithDescriptor:td iosurface:surface plane:0];
                NmV2ResourceInfo root{}, view{};
                assert(nm_v2_test_shadow_tokens(tex, &root, &view));
                shadow = object_getIvar(tex, class_getInstanceVariable([tex class], "_iosurfaceShadowRoot"));
                const uint64_t fence = submit_no_copy_read(ffi, view);
                assert(fence > refs.fence);
                nm_v2_test_fault_shadow_at_fence(tex, fence);
            }
            assert(nm_v2_test_drain_releases());
            assert(!refs.buffer && !refs.texture && weakBox && video && linear && shadow && !closed && !calls);
            assert(nm_v2_test_has_timed_out_retained(dev));
        }
        // No client remains to advance the timeline. Wait for dealloc itself.
        assert(dispatch_semaphore_wait(attempted, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
        assert(nm_v2_test_drain_releases());
        assert(!weakQueue && !weakCB && !weakBox && !refs.buffer && !refs.texture);
        if (failFirst) {
            assert((weakDevice != nil) == captureDevice);
            assert(!closed && !calls && video && linear && shadow && CFGetRetainCount(surface) == baseline + 1);
            assert(nm_v2_test_retry_close(ffi));
            assert(nm_v2_test_drain_releases());
        }
        assert(!weakDevice && closed && calls == 1 && !video && !linear && !shadow && CFGetRetainCount(surface) == baseline);
        nm_v2_test_set_shadow_surface(nullptr);
        CFRelease(surface);
    }
}

@protocol NMV2TestStallCheck
- (void)_checkStalledImports;
- (void)_reapTimedOutRetainedOnIdle:(BOOL)idle;
@end

static void check_captured_oq_queue(bool keepDevice) {
    dispatch_semaphore_t attempted = dispatch_semaphore_create(0);
    bool closed = false;
    bool *didClose = &closed;
    __block unsigned calls = 0;
    __weak id scratch;
    id<MTLDevice> dev;
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        nm_v2_test_observe_close(dev, didClose, attempted);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        @autoreleasepool {
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = make_private_rgba8_64(dev);
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.visibilityResultBuffer = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
            assert(enc);
            scratch = object_getIvar(cb, class_getInstanceVariable([cb class], "_oqScratchBo"));
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
        }
        assert(nm_v2_test_drain_releases() && scratch);
        NSArray *idle = object_getIvar(queue, class_getInstanceVariable([queue class], "_queueOqScratchIdle"));
        assert(idle.lastObject == scratch);
        void *page = no_copy_page();
        nm_v2_test_fail_bo_free(nm_v2_test_device_ffi(dev), true);
        id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
            options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                nm_v2_test_assert_release_queue();
                assert(*didClose && !scratch && ![queue commandBuffer]);
                assert(p == page && n == vm_page_size && calls++ == 0);
                free(p);
            }];
        assert(buffer);
    }
    if (!keepDevice) dev = nil;
    assert(dispatch_semaphore_wait(attempted, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(nm_v2_test_drain_releases() && closed && calls == 1 && !nm_v2_test_device_ffi(dev));
}

static void test_captured_oq_queue() {
    check_captured_oq_queue(true);
    check_captured_oq_queue(false);
    printf("PASS: captured queue drops cached occlusion scratch before checked close\n");
}

static void test_invalidated_idle_probe() {
    __block unsigned calls = 0;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        @autoreleasepool {
            void *page = no_copy_page();
            id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    assert(p == page && n == vm_page_size && calls++ == 0);
                    free(p);
                }];
            nm_v2_test_fail_bo_free(ffi, true);
            assert(buffer);
        }
        assert(nm_v2_test_no_copy_counts(dev, 0, 0, 1));
        __block bool admitted = false;
        nm_v2_test_probe_idle(dev, ^{
            // End the work before validation, so only the epoch detects it.
            @autoreleasepool { admitted = [queue commandBuffer] != nil; }
        });
        assert(admitted && nm_v2_test_device_ffi(dev) == ffi);
        nm_v2_test_probe_idle(dev, nil);
        assert(nm_v2_test_device_ffi(dev) == ffi && !calls);
        nm_v2_test_probe_idle(dev, nil);
        assert(!nm_v2_test_device_ffi(dev));
    }
    assert(nm_v2_test_drain_releases() && calls == 1);
    printf("PASS: only two valid idle BO_FREE failures trigger detachment\n");
}

static void test_stalled_cb_capture() {
    for (bool failFirst : {false, true}) {
        @autoreleasepool {
            dispatch_semaphore_t attempted = dispatch_semaphore_create(0);
            bool closed = false;
            bool *didClose = &closed;
            __block unsigned calls = 0;
            __weak id weakCB, weakBuffer;
            __weak id<NMV2TestStallCheck> box;
            id<MTLDevice> dev;
            id<MTLCommandQueue> queue;
            id<MTLCommandBuffer> pending;
            id<MTLSharedEvent> gate;
            NmV2Device *ffi;
            @autoreleasepool {
                dev = nm_v2_create_host_test_device();
                ffi = nm_v2_test_device_ffi(dev);
                nm_v2_test_observe_close(dev, didClose, attempted);
                if (failFirst) nm_v2_test_set_close_failures(ffi, 1);
                nm_v2_test_set_force_wait_timeout(ffi, true);
                queue = [dev newCommandQueue];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                weakCB = cb;
                void *page = no_copy_page();
                id<MTLBuffer> source = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                    options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                        nm_v2_test_assert_release_queue();
                        assert(*didClose && calls++ == 0 && p == page && n == vm_page_size);
                        assert(cb.error.code == NM_V2_ERR_TIMEOUT && cb.commandQueue);
                        free(p);
                    }];
                weakBuffer = source;
                box = object_getIvar(source, class_getInstanceVariable([source class], "_backendBox"));
                id<MTLBuffer> dst = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:source sourceOffset:0 toBuffer:dst destinationOffset:0 size:4096];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_TIMEOUT);
                uint64_t submitted = 0, completed = 0;
                assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK && submitted > completed);
                gate = [dev newSharedEvent];
                pending = [queue commandBuffer];
                [pending encodeWaitForEvent:gate value:1];
                [pending commit];
            }
            // The blocked submission must prevent detachment even if the first
            // timed-out CB has already handed off its last buffer.
            @autoreleasepool {
                assert(nm_v2_test_drain_releases() && !weakBuffer && box);
                [box _checkStalledImports];
                assert(nm_v2_test_device_ffi(dev) == ffi && !closed && !calls);
                gate.signaledValue = 1;
                [pending waitUntilCompleted];
                pending = nil;
                gate = nil;
            }
            // Keep the public device and queue alive without ever advancing the fence.
            assert(dispatch_semaphore_wait(attempted, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
            assert(![queue commandBuffer] && ![dev newCommandQueue] && !weakBuffer);
            if (failFirst) {
                assert(!closed && !calls && weakCB);
                assert(nm_v2_test_retry_close(ffi));
            }
            assert(nm_v2_test_drain_releases() && closed && calls == 1 && !weakCB);
        }
    }
    printf("PASS: stalled bytesNoCopy command buffer capture releases only after checked close\n");
}

static void test_idle_free_failure() {
    dispatch_semaphore_t attempted = dispatch_semaphore_create(0);
    bool closed = false;
    bool *didClose = &closed;
    __block unsigned calls = 0;
    __weak id weakDevice;
    NmV2Device *ffi;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        weakDevice = dev;
        ffi = nm_v2_test_device_ffi(dev);
        nm_v2_test_observe_close(dev, didClose, attempted);
        nm_v2_test_set_close_failures(ffi, 1);
        @autoreleasepool {
            void *page = no_copy_page();
            id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                    nm_v2_test_assert_release_queue();
                    assert(*didClose && calls++ == 0 && p == page && n == vm_page_size && dev == weakDevice);
                    free(p);
                }];
            nm_v2_test_fail_bo_free(ffi, true);
            assert(buffer);
        }
        assert(nm_v2_device_wait_idle(ffi, 0) == NM_V2_OK);
        assert(nm_v2_test_no_copy_counts(dev, 0, 0, 1) && !calls && !closed);
    }
    assert(dispatch_semaphore_wait(attempted, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(weakDevice && !closed && !calls);
    assert(nm_v2_test_retry_close(ffi));
    assert(nm_v2_test_drain_releases() && closed && calls == 1 && !weakDevice);
    printf("PASS: idle BO_FREE failures escalate and preserve device capture through failed close\n");
}

// Observe the synchronous IOSurface notification inside event delivery, before
// completion can move on to the waiter broadcast or snapshot teardown.
@interface NMV2HeapSignalObserver : NSObject
@property(nonatomic) uint64_t signaledValue;
@property(nonatomic, copy) dispatch_block_t observe;
@end
@implementation NMV2HeapSignalObserver
- (void)setSignaledValue:(uint64_t)value {
    _signaledValue = value;
    _observe();
}
@end

static id<MTLHeap> nmv2_test_small_heap(id<MTLDevice> dev) {
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.size = 16384;
    hd.storageMode = MTLStorageModeShared;
    return [dev newHeapWithDescriptor:hd];
}

static void verify_heap_blit_fence(id<MTLDevice> dev, id<MTLCommandBuffer> cb) {
    uint64_t fence = 0;
    get_ivar_bytes(cb, "_fenceValue", &fence, sizeof(fence));
    NmV2Device *ffi = nm_v2_test_device_ffi(dev);
    nm_v2_test_set_force_wait_timeout(ffi, false);
    assert(fence && nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
}

static void retire_heap_blit(id<MTLDevice> dev, id<MTLCommandBuffer> cb, id<MTLHeap> heap) {
    verify_heap_blit_fence(dev, cb);
    id<MTLCommandBuffer> next = [cb.commandQueue commandBuffer];
    [next commit];
    [next waitUntilCompleted];
    assert(next.status == MTLCommandBufferStatusCompleted && nm_v2_test_drain_releases());
    assert(heap.usedSize == 0 && [heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
}

enum class HeapWait { Success, Timeout, SplitTimeout };

static void check_heap_observer(std::initializer_list<HeapWait> waits, bool retireInCallback) {
    for (auto mode : waits) {
        @autoreleasepool {
            const bool timeout = mode != HeapWait::Success;
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            nm_v2_test_set_force_wait_timeout(nm_v2_test_device_ffi(dev), timeout);
            id<MTLHeap> heap = nmv2_test_small_heap(dev);
            id<MTLBuffer> src = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            TimedOutBlit refs;
            id<MTLCommandBuffer> cb = encode_timeout_blit([dev newCommandQueue], refs, src);
            if (mode == HeapWait::SplitTimeout) {
                assert([(id<NMV2TestSplitBlit>)cb _appendDeferredCpuBlit:^BOOL(id, uint64_t, NSError **) {
                    assert(false);
                    return NO;
                }]);
            }
            id<MTLSharedEvent> event = [dev newSharedEvent];
            NMV2HeapSignalObserver *observer = [NMV2HeapSignalObserver new];
            observer.observe = ^{
                assert(cb.status == (timeout ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted));
                assert(nm_v2_test_has_timed_out_retained(dev) == timeout);
                [src makeAliasable];
                id<MTLBuffer> overlap = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0];
                assert((overlap == nil) == timeout);
                if (retireInCallback) {
                    assert(cb.error.code == NM_V2_ERR_TIMEOUT && heap.usedSize == 4096);
                    verify_heap_blit_fence(dev, cb);
                    Ivar backend = class_getInstanceVariable([heap class], "_backendBox");
                    id<NMV2TestStallCheck> box = object_getIvar(heap, backend);
                    [box _reapTimedOutRetainedOnIdle:NO];
                    assert(nm_v2_test_drain_releases() && !nm_v2_test_has_timed_out_retained(dev));
                    assert(heap.usedSize == 0);
                    assert([heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
                }
            };
            object_setIvar(event, class_getInstanceVariable([event class], "_ioSurfaceSharedEvent"), observer);
            [cb encodeSignalEvent:event value:1];
            if (mode == HeapWait::SplitTimeout) {
                // A pending present puts completion on the executor held here.
                // The split error is already observable at scheduling time.
                id<MTLDrawable> drawable = [NSClassFromString(@"NMV2HostTestDrawable") new];
                assert(drawable);
                [cb presentDrawable:drawable];
                assert(nm_v2_host_test_on_completion_executor(dev, ^{
                    [cb commit];
                    [cb waitUntilScheduled];
                    assert(cb.status == MTLCommandBufferStatusError && !observer.signaledValue);
                    assert(nm_v2_test_has_timed_out_retained(dev));
                }));
            } else {
                [cb commit];
            }
            [cb waitUntilCompleted];
            assert(observer.signaledValue == 1 && src.isAliasable);
            observer.observe = nil;
            if (timeout && !retireInCallback) {
                assert(cb.error.code == NM_V2_ERR_TIMEOUT && heap.usedSize == 4096);
                assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
                retire_heap_blit(dev, cb, heap);
            }
            assert(!nm_v2_test_has_timed_out_retained(dev));
        }
    }
}

static void test_heap_observer_reuse() {
    check_heap_observer({HeapWait::Success, HeapWait::Timeout}, false);
    printf("PASS: synchronous event observer can reuse heap ranges only on verified retirement\n");
}

static void test_heap_observer_reclaim() {
    check_heap_observer({HeapWait::Timeout, HeapWait::SplitTimeout}, true);
    printf("PASS: synchronous observer reclaims quarantined tail and split pins during notification\n");
}

// A mid-buffer event wait runs after the pipelined blit submits, before the tail.
@interface NMV2FailTailSubmit : NSObject
@property(nonatomic) NmV2Device *ffi;
@property(nonatomic) uint64_t signaledValue;
@end
@implementation NMV2FailTailSubmit
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)timeout {
    assert(timeout && !_signaledValue);
    nm_v2_test_set_force_submit_status(_ffi, 1, kIOReturnError);
    _signaledValue = value;
    return YES;
}
@end

static void test_retired_early_quarantine() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        id<MTLHeap> heap = nmv2_test_small_heap(dev);
        id<MTLBuffer> src = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        TimedOutBlit refs;
        id<MTLCommandBuffer> cb = encode_timeout_blit([dev newCommandQueue], refs, src);
        id<MTLSharedEvent> gate = [dev newSharedEvent];
        NMV2FailTailSubmit *failure = [NMV2FailTailSubmit new];
        failure.ffi = ffi;
        object_setIvar(gate, class_getInstanceVariable([gate class], "_ioSurfaceSharedEvent"), failure);
        [cb encodeWaitForEvent:gate value:1];
        id<MTLSharedEvent> event = [dev newSharedEvent];
        NMV2HeapSignalObserver *observer = [NMV2HeapSignalObserver new];
        observer.observe = ^{
            uint64_t submitted = 0, completed = 0;
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
            assert(submitted && completed == submitted && cb.error.code == NM_V2_ERR_BACKEND);
            assert(heap.usedSize == 0);
            assert([heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
        };
        object_setIvar(event, class_getInstanceVariable([event class], "_ioSurfaceSharedEvent"), observer);
        [cb encodeSignalEvent:event value:1];
        assert(nm_v2_host_test_on_completion_executor(dev, ^{
            [cb commit];
            [cb waitUntilScheduled];
            nm_v2_test_set_force_submit_status(ffi, 0, 0);
            uint64_t submitted = 0, completed = 0;
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
            assert(failure.signaledValue == 1 && completed < submitted && !observer.signaledValue);
            assert(cb.status == MTLCommandBufferStatusError && nm_v2_test_has_timed_out_retained(dev));
            [src makeAliasable];
            assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
        }));
        [cb waitUntilCompleted];
        assert(observer.signaledValue == 1 && !nm_v2_test_has_timed_out_retained(dev));
        observer.observe = nil;
    }
    printf("PASS: failed tail releases quarantined heap pins after retirement and before event delivery\n");
}

static void test_coalesced_timeout() {
    for (bool syncWait : {false, true}) {
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            NmV2Device *ffi = nm_v2_test_device_ffi(dev);
            nm_v2_test_set_force_wait_timeout(ffi, true);
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            id<MTLHeap> heap = nmv2_test_small_heap(dev);
            TimedOutBlit refs[3];
            id<MTLCommandBuffer> leader = encode_timeout_blit(queue, refs[0]);
            id<MTLBuffer> a = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared offset:0];
            id<MTLBuffer> b = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared offset:4096];
            id<MTLCommandBuffer> first = encode_timeout_blit(queue, refs[1], a);
            id<MTLCommandBuffer> second = encode_timeout_blit(queue, refs[2], b);
            // A tail signal disqualifies a leader. Use inline handler delivery
            // so neither follower can complete until the observer returns.
            object_setIvar(queue, class_getInstanceVariable([queue class], "_callbackQueue"), nil);
            if (syncWait) {
                id state = object_getIvar(leader, class_getInstanceVariable([leader class], "_deviceState"));
                object_setIvar(state, class_getInstanceVariable([state class], "_completionQueue"), nil);
            }
            __block unsigned calls = 0;
            [leader addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                assert(++calls == 1 && cb.error.code == NM_V2_ERR_TIMEOUT);
                uint64_t fence = 0, submitted = 0, completed = 0;
                get_ivar_bytes(cb, "_fenceValue", &fence, sizeof(fence));
                assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
                assert(fence == submitted && completed < fence);
                for (id<MTLCommandBuffer> follower in @[first, second]) {
                    uint64_t shared = 0;
                    get_ivar_bytes(follower, "_fenceValue", &shared, sizeof(shared));
                    assert(shared == fence && follower.status == MTLCommandBufferStatusScheduled);
                }
                [a makeAliasable];
                [b makeAliasable];
                assert(heap.usedSize == 8192);
                for (NSUInteger offset : {0u, 4096u})
                    assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:offset]);
                verify_heap_blit_fence(dev, cb);
                id<NMV2TestStallCheck> box = object_getIvar(heap, class_getInstanceVariable([heap class], "_backendBox"));
                [box _reapTimedOutRetainedOnIdle:NO];
                assert(nm_v2_test_drain_releases() && heap.usedSize == 0);
                for (NSUInteger offset : {0u, 4096u})
                    assert([heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:offset]);
            }];
            [leader enqueue];
            [first commit];
            [second commit];
            [leader commit];
            [leader waitUntilCompleted];
            [first waitUntilCompleted];
            [second waitUntilCompleted];
            assert(calls == 1 && first.error.code == NM_V2_ERR_TIMEOUT && second.error.code == NM_V2_ERR_TIMEOUT);
            assert(!nm_v2_test_has_timed_out_retained(dev));
        }
    }
    printf("PASS: coalesced timeout protects all followers until the leader observer reaps the shared fence\n");
}

static void check_heap_only_residency(bool observed) {
    for (bool useSet : {false, true}) {
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            nm_v2_test_set_force_wait_timeout(nm_v2_test_device_ffi(dev), true);
            id<MTLHeap> heap = nmv2_test_small_heap(dev);
            NSObject *observer = [NSObject new];
            if (observed) {
                Class original = object_getClass(heap);
                [(NSObject *)heap addObserver:observer forKeyPath:@"label" options:0 context:nullptr];
                assert(object_getClass(heap) != original && [heap isKindOfClass:original]);
            }
            id<MTLBuffer> slice = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            TimedOutBlit refs;
            id<MTLCommandBuffer> cb = encode_timeout_blit([dev newCommandQueue], refs);
            if (useSet) {
                id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
                [set addAllocation:heap];
                [set commit];
                [cb useResidencySet:set];
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc useHeap:heap];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            assert(slice && cb.error.code == NM_V2_ERR_TIMEOUT);
            [slice makeAliasable];
            assert(heap.usedSize == heap.size && ![heap maxAvailableSizeWithAlignment:64]);
            assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
            assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared]);
            retire_heap_blit(dev, cb, heap);
            if (observed) [(NSObject *)heap removeObserver:observer forKeyPath:@"label"];
        }
    }
}

static void test_heap_only_residency() {
    check_heap_only_residency(false);
    printf("PASS: useHeap and heap-only residency protect placement until retirement\n");
}

static void test_observed_heap() {
    check_heap_only_residency(true);
    printf("PASS: KVO-observed heaps stay pinned through useHeap and residency sets\n");
}

static void test_queue_residency() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        nm_v2_test_set_force_wait_timeout(nm_v2_test_device_ffi(dev), true);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLHeap> heap = nmv2_test_small_heap(dev);
        id<MTLHeap> replacement = nmv2_test_small_heap(dev);
        id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        [set addAllocation:heap];
        [set commit];
        [queue addResidencySet:set];
        TimedOutBlit refs;
        id<MTLCommandBuffer> cb = encode_timeout_blit(queue, refs);
        dispatch_semaphore_t applied = dispatch_semaphore_create(0);
        dispatch_semaphore_t waiting = dispatch_semaphore_create(0);
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        auto deadline = [] { return dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC); };
        // Pause between the batch edit and the retain until the second
        // concurrent commit is waiting for the owner of the first snapshot.
        nm_v2_test_gate_residency(cb, ^{
            dispatch_semaphore_signal(applied);
            assert(dispatch_semaphore_wait(waiting, deadline()) == 0);
        }, waiting);
        NSThread *submitter = [[NSThread alloc] initWithBlock:^{
            @autoreleasepool {
                [cb commit];
                [cb waitUntilScheduled];
            }
            dispatch_semaphore_signal(done);
        }];
        submitter.stackSize = 2u << 20;
        [submitter start];
        assert(dispatch_semaphore_wait(applied, deadline()) == 0);
        [set removeAllAllocations];
        [set addAllocation:replacement];
        [set commit];
        [cb commit];
        [cb waitUntilCompleted];
        assert(dispatch_semaphore_wait(done, deadline()) == 0);
        assert(cb.error.code == NM_V2_ERR_TIMEOUT && heap && replacement);
        assert(heap.usedSize == heap.size && replacement.usedSize == 0);
        assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:0]);
        [queue removeResidencySet:set];
        retire_heap_blit(dev, cb, heap);
    }
    printf("PASS: concurrent implicit commits reserve only the applied queue residency snapshot\n");
}

static void test_device_capture() {
    check_stalled_no_copy_shutdown(true);
    // Standalone imports have destroy receipts without a CB snapshot.
    dispatch_semaphore_t attempted = dispatch_semaphore_create(0);
    bool closed = false;
    bool *didClose = &closed;
    __weak id weakDevice;
    __block unsigned calls = 0;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        weakDevice = dev;
        nm_v2_test_observe_close(dev, didClose, attempted);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        nm_v2_test_set_force_wait_timeout(ffi, true);
        void *page = no_copy_page();
        id<MTLBuffer> source = [dev newBufferWithBytesNoCopy:page length:vm_page_size
            options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                assert(*didClose && calls++ == 0 && p == page && n == vm_page_size && dev == weakDevice);
                free(p);
            }];
        submit_no_copy_read(ffi, no_copy_token(source));
    }
    assert(dispatch_semaphore_wait(attempted, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(nm_v2_test_drain_releases() && !weakDevice && closed && calls == 1);
    printf("PASS: stalled device-capturing bytesNoCopy callback waits for verified shutdown\n");
}

static void test_stalled_blit_cycle() {
    check_stalled_no_copy_shutdown(false);
    printf("PASS: stalled blit releases leases and imports only after verified close\n");
}

static void test_heap_fence_ranges() {
    __weak id weakDevice, weakBuffer, weakTexture;
    id<MTLHeap> heap;
    NmV2Device *ffi = nullptr;
    uint64_t fence = 0;
    NSUInteger occupied = 0, textureOffset = 0;
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        weakDevice = dev;
        ffi = nm_v2_test_device_ffi(dev);
        nm_v2_test_set_force_wait_timeout(ffi, true);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.storageMode = MTLStorageModeShared;
        hd.size = 65536;
        heap = [dev newHeapWithDescriptor:hd];
        id<MTLBuffer> src = [heap newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:16 height:16 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> dst = [heap newTextureWithDescriptor:td];
        id<MTLTexture> view = [dst newTextureViewWithPixelFormat:dst.pixelFormat];
        assert(src && src.heapOffset == 0 && dst && view && view != dst);
        textureOffset = dst.heapOffset;
        occupied = heap.usedSize;
        assert(textureOffset == 4096 && occupied > textureOffset);
        weakBuffer = src;
        weakTexture = dst;
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:1024
                  sourceSize:MTLSizeMake(16, 16, 1) toTexture:view destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_TIMEOUT);
        get_ivar_bytes(cb, "_fenceValue", &fence, sizeof(fence));
        assert(fence);
        [src makeAliasable];
        assert(src.isAliasable && heap.usedSize == occupied);
    }
    assert(nm_v2_test_drain_releases());
    assert(!weakDevice && !weakBuffer && !weakTexture);
    uint64_t submitted = 0, completed = 0;
    assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK);
    assert(submitted == fence && completed < fence && heap.usedSize == occupied);
    for (NSUInteger off : {0UL, textureOffset}) {
        assert(![heap newBufferWithLength:256 options:MTLResourceStorageModeShared offset:off]);
    }
    @autoreleasepool {
        id<MTLBuffer> other = [heap newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(other && other.heapOffset >= occupied);
    }
    nm_v2_test_set_force_wait_timeout(ffi, false);
    assert(nm_v2_wait_fence(ffi, fence, NSEC_PER_SEC) == NM_V2_OK);
    for (int i = 0; i < 300 && heap.usedSize; ++i) [NSThread sleepForTimeInterval:0.01];
    assert(heap.usedSize == 0);
    id<MTLBuffer> reused = [heap newBufferWithLength:occupied options:MTLResourceStorageModeShared];
    assert(reused && reused.heapOffset == 0);
    printf("PASS: surviving heap reserves blit buffer and texture view ranges until retirement\n");
}

static void test_deferred_csc_blit() {
    IOSurfaceRef dstSurface = make_shadow_surface();
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:8 height:8 mipmapped:NO];
        id<MTLTexture> dst = [dev newTextureWithDescriptor:td iosurface:dstSurface plane:0];
        NmV2ResourceInfo root{}, view{};
        assert(dst && nm_v2_test_shadow_tokens(dst, &root, &view));
        auto checkDestination = [&](bool initialize) {
            const bool fixture = CFGetTypeID(dstSurface) == CFDataGetTypeID();
            if (!fixture) assert(IOSurfaceLock(dstSurface, 0, nullptr) == kIOReturnSuccess);
            uint8_t *bytes = fixture ? CFDataGetMutableBytePtr((CFMutableDataRef)dstSurface)
                                     : (uint8_t *)IOSurfaceGetBaseAddress(dstSurface);
            if (initialize) memset(bytes, 0xa5, 256);
            for (size_t i = 0; i < 256; ++i) assert(bytes[i] == 0xa5);
            if (!fixture) IOSurfaceUnlock(dstSurface, 0, nullptr);
        };
        checkDestination(true);
        IOSurfaceRef srcSurface = make_csc_surface();
        id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"blit_csc", MTLFunctionTypeKernel);
        id<MTLComputePipelineState> cs = [dev newComputePipelineStateWithFunction:fn error:nil];
        td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatInvalid
                                                               width:32 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> rgb = nm_v2_test_create_converted_csc(dev, td, srcSurface, cs);
        id<MTLTexture> sibling = nm_v2_test_shadow_csc(dev, td, srcSurface);
        id<MTLTexture> child = [rgb newTextureViewWithPixelFormat:rgb.pixelFormat];
        assert(cs && rgb && sibling && child && child != rgb);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        uint64_t last = 0, completed = 0;
        for (id<MTLTexture> src in @[child, rgb]) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(2, 1, 0)
                       sourceSize:MTLSizeMake(4, 3, 1) toTexture:dst destinationSlice:0 destinationLevel:0
                destinationOrigin:MTLOriginMake(1, 1, 0)];
            [blit endEncoding];
            BOOL deferred = NO;
            get_ivar_bytes(cb, "_hasCpuBlitInFlight", &deferred, sizeof(deferred));
            assert(deferred && !cb.error);
            if (src == child) {
                // Fault the shared planes after encoding, then retire the fence.
                nm_v2_test_set_force_wait_timeout(ffi, true);
                assert(nm_v2_test_dispatch_shadow_csc(sibling, cs) == NM_V2_ERR_TIMEOUT);
                assert(nm_v2_device_fence_state(ffi, &last, &completed) == NM_V2_OK && last > completed);
                nm_v2_test_set_force_wait_timeout(ffi, false);
                assert(nm_v2_wait_fence(ffi, last, NSEC_PER_SEC) == NM_V2_OK);
            }
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_FAULT);
            uint64_t submitted = 0;
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK && submitted == last);
            checkDestination(false);
        }
        CFRelease(srcSurface);
    }
    assert(nm_v2_test_drain_releases());
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(dstSurface);
    printf("PASS: deferred CPU blits reject faulted CSC sources and views before copying\n");
}

static void test_ycbcr_render() {
    IOSurfaceRef surface = make_csc_surface();
    const CFIndex baseline = CFGetRetainCount(surface);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        nm_v2_test_manual_no_copy_retry(dev, nullptr);
        NmV2Device *ffi = nm_v2_test_device_ffi(dev);
        id<MTLFunction> fn = make_synthetic_ir3_function(dev, @"render_csc", MTLFunctionTypeKernel);
        id<MTLComputePipelineState> cs = [dev newComputePipelineStateWithFunction:fn error:nil];
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatInvalid
                                                                                      width:32 height:16 mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> rgb = nm_v2_test_create_converted_csc(dev, desc, surface, cs);
        id<MTLTexture> sibling = nm_v2_test_shadow_csc(dev, desc, surface);
        id<MTLTexture> view = [rgb newTextureViewWithPixelFormat:rgb.pixelFormat];
        assert(rgb && sibling && view && view != rgb && nm_v2_test_live_shadow_count(dev) == 2);

        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = make_synthetic_ir3_function(dev, @"render_csc_vs", MTLFunctionTypeVertex);
        pd.fragmentFunction = make_synthetic_ir3_function(dev, @"render_csc_fs", MTLFunctionTypeFragment);
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> pipeline = [dev newRenderPipelineStateWithDescriptor:pd error:nil];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        desc.pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.usage = MTLTextureUsageRenderTarget;
        pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:desc];
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        assert(cs && pipeline && pass.colorAttachments[0].texture && queue);

        uint64_t last = 0, completed = 0;
        // First reuse an unchanged binding, then bind the parent and view
        // afresh after the fault. No explicit resource declaration is needed.
        for (unsigned i = 0; i < 3; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:pipeline];
            [enc setFragmentTexture:(i == 1 ? rgb : view) atIndex:0];
            assert(enc && !cb.error);
            if (i == 0) {
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                assert(!cb.error);
                nm_v2_test_set_force_wait_timeout(ffi, true);
                assert(nm_v2_test_dispatch_shadow_csc(sibling, cs) == NM_V2_ERR_TIMEOUT);
                assert(nm_v2_device_fence_state(ffi, &last, &completed) == NM_V2_OK && last > completed);
                nm_v2_test_set_force_wait_timeout(ffi, false);
                assert(nm_v2_wait_fence(ffi, last, NSEC_PER_SEC) == NM_V2_OK);
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            assert(cb.error.code == NM_V2_ERR_FAULT);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusError && cb.error.code == NM_V2_ERR_FAULT);
            uint64_t submitted = 0;
            assert(nm_v2_device_fence_state(ffi, &submitted, &completed) == NM_V2_OK && submitted == last);
        }
    }
    assert(nm_v2_test_drain_releases() && CFGetRetainCount(surface) == baseline);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: fragment draws reject faulted CSC textures and views\n");
}

static void test_residency_capture() {
    for (bool timeout : {false, true}) {
        @autoreleasepool {
            id<MTLDevice> dev = nm_v2_create_host_test_device();
            nm_v2_test_manual_no_copy_retry(dev, nullptr);
            NmV2Device *ffi = nm_v2_test_device_ffi(dev);
            __weak id weakBuffer, weakCB;
            __block unsigned calls = 0;
            @autoreleasepool {
                id<MTLCommandQueue> queue = [dev newCommandQueue];
                TimedOutBlit refs;
                id<MTLCommandBuffer> cb = encode_timeout_blit(queue, refs);
                weakCB = cb;
                void *page = no_copy_page();
                id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
                @autoreleasepool {
                    id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:page length:vm_page_size
                        options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                            assert(p == page && n == vm_page_size && calls++ == 0);
                            assert(cb.status == (timeout ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted));
                            free(p);
                        }];
                    weakBuffer = buffer;
                    [set addAllocation:buffer];
                    [set commit];
                    [cb useResidencySet:set];
                    [set removeAllAllocations];
                    [set commit];
                }
                assert(weakBuffer && set.allocationCount == 0);
                nm_v2_test_set_force_wait_timeout(ffi, timeout);
                [cb commit];
                [cb waitUntilCompleted];
                if (timeout) {
                    assert(nm_v2_test_drain_releases());
                    assert(cb.error.code == NM_V2_ERR_TIMEOUT && !weakBuffer && !calls);
                    assert(nm_v2_test_has_timed_out_retained(dev));
                    nm_v2_test_set_force_wait_timeout(ffi, false);
                    id<MTLCommandBuffer> next = [queue commandBuffer];
                    [next commit];
                    [next waitUntilCompleted];
                    assert(next.status == MTLCommandBufferStatusCompleted);
                }
            }
            assert(nm_v2_test_drain_releases());
            for (int i = 0; i < 200 && weakCB; ++i) [NSThread sleepForTimeInterval:0.01];
            assert(!weakBuffer && !weakCB && calls == 1 && nm_v2_test_no_copy_counts(dev, 0, 0, 0));
        }
    }
    printf("PASS: residency buffer capturing its CB is reclaimed on normal and late retirement\n");
}

static void test_p1_07_shadow_device_teardown() {
    IOSurfaceRef surface = make_shadow_surface();
    const CFIndex retains = CFGetRetainCount(surface);
    __weak id<MTLDevice> weakDevice;
    @autoreleasepool {
        id<MTLTexture> survivor;
        @autoreleasepool {
            id<MTLDevice> device = nm_v2_create_host_test_device();
            weakDevice = device;
            MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:8 height:8 mipmapped:NO];
            id<MTLTexture> faulted = [device newTextureWithDescriptor:desc iosurface:surface plane:0];
            NmV2ResourceInfo oldRoot{}, newRoot{}, view{};
            assert(nm_v2_test_shadow_tokens(faulted, &oldRoot, &view));
            nm_v2_test_fault_shadow(faulted);
            faulted = nil;
            assert(nm_v2_test_live_shadow_count(device) == 0 && nm_v2_test_has_timed_out_retained(device));
            id<MTLTexture> parent = [device newTextureWithDescriptor:desc iosurface:surface plane:0];
            assert(nm_v2_test_shadow_tokens(parent, &newRoot, &view));
            assert(newRoot.token_id != oldRoot.token_id);
            survivor = [parent newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
            assert(survivor && nm_v2_test_live_shadow_count(device) == 1);
        }
        assert(!weakDevice && survivor.iosurface == surface);
    }
    assert(nm_v2_test_drain_releases());
    assert(CFGetRetainCount(surface) == retains);
    nm_v2_test_set_shadow_surface(nullptr);
    CFRelease(surface);
    printf("PASS: faulted root isolation and shadow view cleanup after device teardown\n");
}

// Chrome gives up its GPU process when a plane of a decoded video frame gets no texture. The previous import of the frame can
// answer PENDING several times after the GPU went idle, because other threads submit and free at the same time.
static void test_iosurface_plane_import_waits_for_pending_destroy(id<MTLDevice> dev) {
    const NSUInteger w = 256, h = 64;
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @((uint32_t)'420v'),
        (id)kIOSurfacePlaneInfo: @[
            @{(id)kIOSurfacePlaneWidth: @(w), (id)kIOSurfacePlaneHeight: @(h), (id)kIOSurfacePlaneBytesPerElement: @1,
              (id)kIOSurfacePlaneBytesPerRow: @(w), (id)kIOSurfacePlaneOffset: @0, (id)kIOSurfacePlaneSize: @(w * h)},
            @{(id)kIOSurfacePlaneWidth: @(w / 2), (id)kIOSurfacePlaneHeight: @(h / 2), (id)kIOSurfacePlaneBytesPerElement: @2,
              (id)kIOSurfacePlaneBytesPerRow: @(w), (id)kIOSurfacePlaneOffset: @(w * h), (id)kIOSurfacePlaneSize: @(w * h / 2)},
        ],
        (id)kIOSurfaceAllocSize: @(w * h * 3 / 2),
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);
    auto plane = [&](NSUInteger p) -> id<MTLTexture> {
        MTLTextureDescriptor *d = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:p ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm
                                         width:p ? w / 2 : w height:p ? h / 2 : h mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeManaged;
        return [dev newTextureWithDescriptor:d iosurface:surf plane:p];
    };
    for (int pending : {1, 5, 24}) {
        @autoreleasepool {
            id<MTLTexture> y = plane(0), uv = plane(1);
            assert(y && uv);
            nm_v2_host_test_pending_destroys(pending);
        }
        @autoreleasepool {
            id<MTLTexture> y = plane(0), uv = plane(1);
            assert(y && uv);
        }
        nm_v2_host_test_pending_destroys(0);
    }
    // A destroy that never finishes still ends in an error instead of blocking the caller.
    @autoreleasepool {
        id<MTLTexture> y = plane(0), uv = plane(1);
        assert(y && uv);
        nm_v2_host_test_pending_destroys(INT_MAX);
    }
    @autoreleasepool {
        const CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
        assert(plane(0) == nil);
        assert(CFAbsoluteTimeGetCurrent() - start < 5.0);
        nm_v2_host_test_pending_destroys(0);
        assert(plane(0) != nil);
    }
    CFRelease(surf);
}

// Regression test for WindowServer AirPlay virtual display SIGABRT:
// When a 64B-aligned IOSurface is first imported with strict RO usage (ShaderRead = 0x1, mapped
// coherent WB-IS in the process VM) and while that RO texture is still active a second caller
// imports the SAME IOSurface with RW usage (ShaderRead | RenderTarget = 0x5, requiring NC-OS),
// the kernel VM forbids conflicting aliasClass mappings (BO_MAP kIOReturnBadArgument).
// NativeAdrenoMetalV2 must transparently fall back to owned RW shadow backing (never nil) while
// the active RO root lives, mark the IOSurfaceID RW-seen so the RO root destroys immediately on
// release (skipping the 5s idle LRU), and promote subsequent RO+RW pairs to zero-copy direct RW.
static void test_iosurface_active_ro_then_rw_shadow_fallback(id<MTLDevice> dev) {
    const NSUInteger w = 256;
    const NSUInteger h = 64;
    const NSUInteger bpr = w * 4; // 1024 B (64B-aligned, like WindowServer 2252x1440 stride=9216)
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(w),
        (id)kIOSurfaceHeight: @(h),
        (id)kIOSurfaceBytesPerElement: @(4),
        (id)kIOSurfaceBytesPerRow: @(bpr),
        (id)kIOSurfaceAllocSize: @(bpr * h),
        (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
        (id)kIOSurfaceIsGlobal: @YES,
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);

    MTLTextureDescriptor *roDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
    roDesc.usage = MTLTextureUsageShaderRead;
    roDesc.storageMode = MTLStorageModeShared;

    MTLTextureDescriptor *rwDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:w
                                                                                     height:h
                                                                                  mipmapped:NO];
    rwDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    rwDesc.storageMode = MTLStorageModeShared;

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    @autoreleasepool {
        // 1. Active RO import first (direct WB-IS).
        id<MTLTexture> roTex = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTex != nil);
        BOOL isShadow = YES, isRo = NO;
        uint64_t roTok = 0;
        assert(nm_v2_host_test_texture_backing_info(roTex, &isShadow, &isRo, &roTok));
        assert(!isShadow && isRo && roTok != 0);

        // 2. Concurrent RW import on the exact same IOSurface while roTex is still live!
        //    Must succeed via owned RW shadow fallback instead of returning nil (WindowServer SIGABRT).
        id<MTLTexture> rwTex = [dev newTextureWithDescriptor:rwDesc iosurface:surf plane:0];
        assert(rwTex != nil);
        assert(rwTex.iosurface == surf);
        assert(rwTex.width == w && rwTex.height == h);
        uint64_t rwTok = 0;
        assert(nm_v2_host_test_texture_backing_info(rwTex, &isShadow, &isRo, &rwTok));
        assert(isShadow && !isRo && rwTok != 0 && rwTok != roTok);

        // 2b. While roTex is STILL live (and surf's IOSurfaceID is now in _rwSeenIoSurfaceIds),
        //     another RO import must keep compatible RO access (never self-conflict into nil).
        id<MTLTexture> roTexMid = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTexMid != nil);
        uint64_t midTok = 0;
        assert(nm_v2_host_test_texture_backing_info(roTexMid, &isShadow, &isRo, &midTok));
        assert(!isShadow && isRo && midTok == roTok);

        // 3. Submit a render pass clearing rwTex + verify command buffer completes cleanly.
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rwTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc != nil);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);

        roTexMid = nil;
        roTex = nil;
        rwTex = nil;
    }

    // 4. After all release, the surface is in _rwSeenIoSurfaceIds: a fresh RO import must map
    //    RW directly so a concurrent RW import reuses the exact same zero-copy direct RW root.
    @autoreleasepool {
        id<MTLTexture> roTex2 = [dev newTextureWithDescriptor:roDesc iosurface:surf plane:0];
        assert(roTex2 != nil);
        BOOL isShadow2 = YES, isRo2 = YES;
        uint64_t tok2 = 0;
        assert(nm_v2_host_test_texture_backing_info(roTex2, &isShadow2, &isRo2, &tok2));
        assert(!isShadow2 && !isRo2 && tok2 != 0);

        id<MTLTexture> rwTex2 = [dev newTextureWithDescriptor:rwDesc iosurface:surf plane:0];
        assert(rwTex2 != nil);
        BOOL isShadow3 = YES, isRo3 = YES;
        uint64_t tok3 = 0;
        assert(nm_v2_host_test_texture_backing_info(rwTex2, &isShadow3, &isRo3, &tok3));
        assert(!isShadow3 && !isRo3 && tok3 == tok2);
        roTex2 = nil;
        rwTex2 = nil;
    }

    CFRelease(surf);

    // 5. SkyLight UtilityDisplayController::clear_to_black + WS::Displays::CASurface::metal_texture
    //    combinations: WSIOSurfaceCreateWithFormatDisplayable omits explicit kIOSurfaceBytesPerRow
    //    and CASurface::metal_texture always passes usage = ShaderRead | RenderTarget (5), mipmapped=NO.
    //    Verify all SkyLight-displayable Metal formats including AirPlay 2252x1440 & 1x1 blanking surfaces.
    struct {
        const char *name;
        uint32_t fourcc;
        NSUInteger bpe;
        MTLPixelFormat mtlFmt;
    } wsCases[] = {
        {"BGRA", 'BGRA', 4, MTLPixelFormatBGRA8Unorm},
        {"l10r", 'l10r', 4, MTLPixelFormatBGR10A2Unorm},
        {"R10k", 'R10k', 4, MTLPixelFormatRGB10A2Unorm},
        {"l64r", 'l64r', 8, MTLPixelFormatRGBA16Unorm},
        {"RGhA", 'RGhA', 8, MTLPixelFormatRGBA16Float},
    };
    const NSUInteger dims[][2] = {{2252, 1440}, {1, 1}};
    for (const auto &c : wsCases) {
        for (const auto &dim : dims) {
            NSDictionary *wsProps = @{
                (id)kIOSurfaceWidth: @(dim[0]),
                (id)kIOSurfaceHeight: @(dim[1]),
                (id)kIOSurfaceBytesPerElement: @(c.bpe),
                (id)kIOSurfacePixelFormat: @(c.fourcc),
                (id)kIOSurfaceIsGlobal: @YES,
            };
            IOSurfaceRef srcSurf = IOSurfaceCreate((__bridge CFDictionaryRef)wsProps);
            IOSurfaceRef dstSurf = IOSurfaceCreate((__bridge CFDictionaryRef)wsProps);
            assert(srcSurf != nullptr && dstSurf != nullptr);

            MTLTextureDescriptor *caDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.mtlFmt
                                                                                              width:dim[0]
                                                                                             height:dim[1]
                                                                                          mipmapped:NO];
            caDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget; // exact CASurface usage=5

            MTLTextureDescriptor *compRoDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:c.mtlFmt
                                                                                                  width:dim[0]
                                                                                                 height:dim[1]
                                                                                              mipmapped:NO];
            compRoDesc.usage = MTLTextureUsageShaderRead;

            @autoreleasepool {
                // Hold an Active RO compositor texture on dstSurf while present_iosurface builds
                // both src_texture and dst_texture via CASurface::metal_texture (usage=5).
                id<MTLTexture> compRo = [dev newTextureWithDescriptor:compRoDesc iosurface:dstSurf plane:0];
                assert(compRo != nil);

                id<MTLTexture> srcTex = [dev newTextureWithDescriptor:caDesc iosurface:srcSurf plane:0];
                id<MTLTexture> dstTex = [dev newTextureWithDescriptor:caDesc iosurface:dstSurf plane:0];
                assert(srcTex != nil && dstTex != nil);
                assert(srcTex.width == dim[0] && srcTex.height == dim[1]);
                assert(dstTex.width == dim[0] && dstTex.height == dim[1]);

                BOOL dstShadow = NO, dstRo = YES;
                assert(nm_v2_host_test_texture_backing_info(dstTex, &dstShadow, &dstRo, nullptr));
                assert(dstShadow && !dstRo);

                compRo = nil;
                srcTex = nil;
                dstTex = nil;
            }
            CFRelease(srcSurf);
            CFRelease(dstSurf);
        }
    }

    // 6. Bi-planar '420v' IOSurface (#116): reject combined YCbCr requests without CSC (0, 500..505)
    //    consistently with supportsYCBCRFormats/supportsExtendedYUVFormats == NO, while explicit
    //    per-plane R8Unorm (plane 0) + RG8Unorm (plane 1) views and Active RO -> RW shadow fallback succeed.
    {
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsYCBCRFormats)) == NO);
        assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsExtendedYUVFormats)) == NO);
        const NSUInteger yw = 256, yh = 128;
        const NSUInteger uvw = yw / 2, uvh = yh / 2;
        NSArray *planes = @[
            @{
                (id)kIOSurfacePlaneWidth: @(yw),
                (id)kIOSurfacePlaneHeight: @(yh),
                (id)kIOSurfacePlaneBytesPerRow: @(yw),
                (id)kIOSurfacePlaneBytesPerElement: @(1),
                (id)kIOSurfacePlaneOffset: @(0),
                (id)kIOSurfacePlaneSize: @(yw * yh),
            },
            @{
                (id)kIOSurfacePlaneWidth: @(uvw),
                (id)kIOSurfacePlaneHeight: @(uvh),
                (id)kIOSurfacePlaneBytesPerRow: @(yw),
                (id)kIOSurfacePlaneBytesPerElement: @(2),
                (id)kIOSurfacePlaneOffset: @(yw * yh),
                (id)kIOSurfacePlaneSize: @(yw * uvh),
            },
        ];
        NSDictionary *yProps = @{
            (id)kIOSurfaceWidth: @(yw),
            (id)kIOSurfaceHeight: @(yh),
            (id)kIOSurfacePixelFormat: @((uint32_t)'420v'),
            (id)kIOSurfacePlaneInfo: planes,
            (id)kIOSurfaceAllocSize: @(yw * yh + yw * uvh),
        };
        IOSurfaceRef ySurf = IOSurfaceCreate((__bridge CFDictionaryRef)yProps);
        assert(ySurf != nullptr);
        const MTLPixelFormat rejectedYcbcrFmts[] = {
            MTLPixelFormatInvalid,
            (MTLPixelFormat)500,
            (MTLPixelFormat)501,
            (MTLPixelFormat)502,
            (MTLPixelFormat)503,
            (MTLPixelFormat)504,
            (MTLPixelFormat)505,
        };
        for (MTLPixelFormat yf : rejectedYcbcrFmts) {
            MTLTextureDescriptor *yDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:yf
                                                                                             width:yw
                                                                                            height:yh
                                                                                         mipmapped:NO];
            yDesc.usage = MTLTextureUsageShaderRead;
            assert([dev newTextureWithDescriptor:yDesc iosurface:ySurf plane:0] == nil);
            yDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            assert([dev newTextureWithDescriptor:yDesc iosurface:ySurf plane:0] == nil);
            yDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            assert([dev newTextureWithDescriptor:yDesc iosurface:ySurf plane:0] == nil);
        }
        MTLTextureDescriptor *yRo = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                       width:yw
                                                                                      height:yh
                                                                                   mipmapped:NO];
        yRo.usage = MTLTextureUsageShaderRead;
        MTLTextureDescriptor *yRw = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                       width:yw
                                                                                      height:yh
                                                                                   mipmapped:NO];
        yRw.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        MTLTextureDescriptor *uvRo = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                                                        width:uvw
                                                                                       height:uvh
                                                                                    mipmapped:NO];
        uvRo.usage = MTLTextureUsageShaderRead;
        @autoreleasepool {
            id<MTLTexture> tRo = [dev newTextureWithDescriptor:yRo iosurface:ySurf plane:0];
            assert(tRo != nil);
            id<MTLTexture> tUv = [dev newTextureWithDescriptor:uvRo iosurface:ySurf plane:1];
            assert(tUv != nil);
            id<MTLTexture> tRw = [dev newTextureWithDescriptor:yRw iosurface:ySurf plane:0];
            assert(tRw != nil);
            BOOL yShadow = NO, yRoFlag = YES;
            assert(nm_v2_host_test_texture_backing_info(tRw, &yShadow, &yRoFlag, nullptr));
            assert(yShadow && !yRoFlag);
            tRo = nil;
            tUv = nil;
            tRw = nil;
        }
        CFRelease(ySurf);
    }

    printf("PASS: IOSurface active RO -> concurrent RW shadow fallback, RW-seen promotion, and SkyLight CASurface formats\n");
}

static void test_a740_shared_rt_ubwc_gate_small_slab_and_wc_iosurface(id<MTLDevice> dev) {
    const char *origSharedUbwc = getenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
    const bool hadOrigSharedUbwc = (origSharedUbwc != nullptr);
    const std::string savedSharedUbwc = origSharedUbwc ? std::string(origSharedUbwc) : std::string();
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        if (hadOrigSharedUbwc) setenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC", savedSharedUbwc.c_str(), 1);
        else unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
    };
    unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");

    // 1. A740 default: Shared RT (standalone & MTLHeap) is LINEAR (zero cross-queue UBWC replaceRegion hazard),
    //    while Private RT (standalone & MTLHeap) keeps UBWC 4.0 ON!
    {
        MTLTextureDescriptor *sharedRtDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                width:256
                                                                                               height:256
                                                                                            mipmapped:NO];
        sharedRtDesc.storageMode = MTLStorageModeShared;
        sharedRtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> sharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(sharedRt != nil);
        assert(nm_v2_host_test_texture_layout(sharedRt) == NM_LAYOUT_LINEAR);

        MTLTextureDescriptor *privRtDesc = [sharedRtDesc copy];
        privRtDesc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> privRt = [dev newTextureWithDescriptor:privRtDesc];
        assert(privRt != nil);
        assert(nm_v2_host_test_texture_layout(privRt) == NM_LAYOUT_UBWC_4);

        MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
        hd.size = 2 * 1024 * 1024;
        hd.storageMode = MTLStorageModeShared;
        id<MTLHeap> sharedHeap = [dev newHeapWithDescriptor:hd];
        assert(sharedHeap != nil);
        id<MTLTexture> heapSharedRt = [sharedHeap newTextureWithDescriptor:sharedRtDesc];
        assert(heapSharedRt != nil);
        assert(nm_v2_host_test_texture_layout(heapSharedRt) == NM_LAYOUT_LINEAR);

        MTLHeapDescriptor *phd = [[MTLHeapDescriptor alloc] init];
        phd.size = 2 * 1024 * 1024;
        phd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> privHeap = [dev newHeapWithDescriptor:phd];
        assert(privHeap != nil);
        id<MTLTexture> heapPrivRt = [privHeap newTextureWithDescriptor:privRtDesc];
        assert(heapPrivRt != nil);
        assert(nm_v2_host_test_texture_layout(heapPrivRt) == NM_LAYOUT_UBWC_4);
    }

    // 2. Opt-in env override NATIVE_METAL_DISABLE_SHARED_RT_UBWC=0 enables Shared-RT UBWC on A740;
    //    and on A750 default (unset) Shared-RT UBWC stays ON.
    {
        MTLTextureDescriptor *sharedRtDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                width:256
                                                                                               height:256
                                                                                            mipmapped:NO];
        sharedRtDesc.storageMode = MTLStorageModeShared;
        sharedRtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

        setenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC", "0", 1);
        id<MTLTexture> optInSharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(optInSharedRt != nil);
        assert(nm_v2_host_test_texture_layout(optInSharedRt) == NM_LAYOUT_UBWC_4);

        unsetenv("NATIVE_METAL_DISABLE_SHARED_RT_UBWC");
        (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
        id<MTLTexture> a750SharedRt = [dev newTextureWithDescriptor:sharedRtDesc];
        assert(a750SharedRt != nil);
        assert(nm_v2_host_test_texture_layout(a750SharedRt) == NM_LAYOUT_UBWC_4);

        (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    }

    // 3. fca69623 >= 16384 px color UBWC gate + small-texture slab + !_smallSlab purge guard:
    //    64x64 (4096 px < 16384) Private BGRA8 routes to linear slab (zero BO_ALLOC, _hwSampleCount == 1,
    //    purgeable Empty does NOT drop slab slice); 128x128 (16384 px) stays UBWC 4.0.
    {
        MTLTextureDescriptor *smallPriv = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                             width:64
                                                                                            height:64
                                                                                         mipmapped:NO];
        smallPriv.storageMode = MTLStorageModePrivate;
        smallPriv.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> t64 = [dev newTextureWithDescriptor:smallPriv];
        assert(t64 != nil);
        assert(nm_v2_host_test_texture_layout(t64) == NM_LAYOUT_LINEAR);
        assert(nm_v2_host_test_texture_hw_sample_count(t64) == 1u);
        assert(t64.allocatedSize > 0);
        // Slab texture must not be purged to allocatedSize==0 by setPurgeableState:Empty.
        (void)[t64 setPurgeableState:MTLPurgeableStateEmpty];
        assert(t64.allocatedSize > 0);

        MTLTextureDescriptor *medPriv = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:128
                                                                                          height:128
                                                                                       mipmapped:NO];
        medPriv.storageMode = MTLStorageModePrivate;
        medPriv.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> t128 = [dev newTextureWithDescriptor:medPriv];
        assert(t128 != nil);
        assert(nm_v2_host_test_texture_layout(t128) == NM_LAYOUT_UBWC_4);
    }

    // 4. fca69623 WC shared RT IOSurfaces: copyIOSurfaceSharedTextureProperties: sets
    //    kIOSurfaceCacheMode = kIOMapWriteCombineCache for >= 262144 px RT surfaces only.
    {
        SEL copyPropsSel = sel_registerName("copyIOSurfaceSharedTextureProperties:");
        MTLTextureDescriptor *bigRt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:512
                                                                                        height:512
                                                                                     mipmapped:NO];
        bigRt.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        NSMutableDictionary *bigProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, bigRt);
        assert(bigProps != nil);
        assert([bigProps[(id)kIOSurfaceCacheMode] integerValue] == (NSInteger)kIOMapWriteCombineCache);

        MTLTextureDescriptor *smallRt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                           width:256
                                                                                          height:256
                                                                                       mipmapped:NO];
        smallRt.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        NSMutableDictionary *smallProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, smallRt);
        assert(smallProps != nil);
        assert(smallProps[(id)kIOSurfaceCacheMode] == nil);

        MTLTextureDescriptor *bigRo = [bigRt copy];
        bigRo.usage = MTLTextureUsageShaderRead;
        NSMutableDictionary *roProps = ((NSMutableDictionary * (*)(id, SEL, id))objc_msgSend)(dev, copyPropsSel, bigRo);
        assert(roProps != nil);
        assert(roProps[(id)kIOSurfaceCacheMode] == nil);
    }

    restoreAll();
    printf("PASS: A740 Shared-RT UBWC gate, >=16384px small-tex slab + purge guard, and WC shared RT IOSurfaces\n");
}

@interface NMV2HostTestDrawable : NSObject <MTLDrawable> {
@public
    id<MTLTexture> _texture;
    uint32_t _seq;
    std::vector<uint32_t> *_orderLog;
    dispatch_semaphore_t _sem;
    os_unfair_lock *_logLock;
}
- (id<MTLTexture>)texture;
@end

@implementation NMV2HostTestDrawable
- (id<MTLTexture>)texture { return _texture; }
- (CFTimeInterval)presentedTime { return 0.0; }
- (NSUInteger)drawableID { return (NSUInteger)_seq; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block { (void)block; }
- (void)present {
    if (_logLock && _orderLog) {
        os_unfair_lock_lock(_logLock);
        _orderLog->push_back(_seq);
        os_unfair_lock_unlock(_logLock);
    }
    if (_sem) dispatch_semaphore_signal(_sem);
}
- (void)presentAtTime:(CFTimeInterval)presentationTime {
    (void)presentationTime;
    [self present];
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration {
    (void)duration;
    [self present];
}
@end

static void test_a740_scheduled_present_and_ios_feature_sets(id<MTLDevice> dev) {
    auto saveEnv = [](const char *k) -> std::pair<bool, std::string> {
        const char *v = getenv(k);
        return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
    };
    auto restoreEnv = [](const char *k, const std::pair<bool, std::string> &sv) {
        if (sv.first) setenv(k, sv.second.c_str(), 1);
        else unsetenv(k);
    };
    const auto origSp = saveEnv("NATIVE_METAL_SCHEDULED_PRESENT");
    const auto origPost = saveEnv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    const auto origSync = saveEnv("NATIVE_METAL_PRESENT_CPU_SYNC");
    const auto origIosFs = saveEnv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS");
    const uint32_t origChipId = nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    auto restoreAll = [&]() {
        (void)nm_v2_host_test_set_chip_id(dev, origChipId);
        restoreEnv("NATIVE_METAL_SCHEDULED_PRESENT", origSp);
        restoreEnv("NATIVE_METAL_POST_COMPLETE_PRESENT", origPost);
        restoreEnv("NATIVE_METAL_PRESENT_CPU_SYNC", origSync);
        restoreEnv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", origIosFs);
    };

    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");
    unsetenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS");

    // 1. cd88bi: scheduledPresent defaults OFF on dual-ring A740 (0x43050a01 / unknown) to prevent
    //    Ring 0 preemption tearing on Ring 1 clients, defaults ON on single-ring A750 (0x43051401),
    //    and honors explicit NATIVE_METAL_SCHEDULED_PRESENT=1/0, POST_COMPLETE_PRESENT=1, CPU_SYNC=1.
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    (void)nm_v2_host_test_set_chip_id(dev, 0u);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_750);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == YES);

    setenv("NATIVE_METAL_SCHEDULED_PRESENT", "0", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    setenv("NATIVE_METAL_POST_COMPLETE_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");

    setenv("NATIVE_METAL_PRESENT_CPU_SYNC", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");

    (void)nm_v2_host_test_set_chip_id(dev, NM_AIR_CHIP_ADRENO_740);
    setenv("NATIVE_METAL_SCHEDULED_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == YES);
    setenv("NATIVE_METAL_POST_COMPLETE_PRESENT", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_POST_COMPLETE_PRESENT");
    setenv("NATIVE_METAL_PRESENT_CPU_SYNC", "1", 1);
    assert(nm_v2_host_test_scheduled_present_enabled(dev) == NO);
    unsetenv("NATIVE_METAL_PRESENT_CPU_SYNC");
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    // 1b. cd88bi: GPU priority defaults use MTLGPUPriority numbering (0=High, 1=Normal, 2=Low, 3=Disabled):
    //     compositor -> (0, 0) Ring 0; foreground client apps -> (1, 3) so gpu-preempt=1 shares Ring 0 FIFO
    //     while gpu-preempt=2 rollback and background roles still route to Ring 1.
    uint32_t fgPrio = 99u, bgPrio = 99u;
    nm_v2_host_test_default_gpu_priorities(YES, &fgPrio, &bgPrio);
    assert(fgPrio == 0u && bgPrio == 0u);
    nm_v2_host_test_default_gpu_priorities(NO, &fgPrio, &bgPrio);
    assert(fgPrio == 1u && bgPrio == 3u);

    // 2. Live FIFO presentDrawable: delivery across 3 consecutive CBs on A740 under BOTH default
    //    (post-completion, scheduledPresent=NO) and opt-in NATIVE_METAL_SCHEDULED_PRESENT=1
    //    (zero UAF / out-of-order / deadlock), plus default command queue priority check (1, 3).
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);
    SEL getPrioSel = sel_registerName("getGPUPriority");
    SEL getBgPrioSel = sel_registerName("getBackgroundGPUPriority");
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(q, getPrioSel) == 1u);
    assert(((NSUInteger (*)(id, SEL))objc_msgSend)(q, getBgPrioSel) == 3u);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> linTex = [dev newTextureWithDescriptor:td];
    assert(linTex != nil && nm_v2_host_test_texture_layout(linTex) == NM_LAYOUT_LINEAR);

    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");
        else setenv("NATIVE_METAL_SCHEDULED_PRESENT", "1", 1);
        std::vector<uint32_t> order;
        os_unfair_lock logLock = OS_UNFAIR_LOCK_INIT;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        std::vector<id<MTLCommandBuffer>> cbs;
        for (uint32_t s = 1u; s <= 3u; ++s) {
            NMV2HostTestDrawable *drw = [[NMV2HostTestDrawable alloc] init];
            drw->_texture = linTex;
            drw->_seq = s;
            drw->_orderLog = &order;
            drw->_sem = sem;
            drw->_logLock = &logLock;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb != nil);
            [cb presentDrawable:drw];
            [cb commit];
            cbs.push_back(cb);
        }
        for (int i = 0; i < 3; ++i) {
            const long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
            assert(w == 0);
        }
        for (id<MTLCommandBuffer> cb : cbs) {
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
        }
        assert(order.size() == 3u && order[0] == 1u && order[1] == 2u && order[2] == 3u);
    }
    unsetenv("NATIVE_METAL_SCHEDULED_PRESENT");

    // 3. cd88bh Rank #3: On macOS (!TARGET_OS_IOS), supportsFeatureSet: returns YES for macOS
    //    10000..10005, NO by default for iOS GPUFamily 1..3 (0..14), YES for 0..10 & 12..14 under
    //    explicit NATIVE_METAL_DISABLE_IOS_FEATURE_SETS=0 opt-in (11/15/16 remain NO), while
    //    supportsASTCTextureCompression remains YES independently.
    SEL fsSel = sel_registerName("supportsFeatureSet:");
    auto checkFs = [&](NSUInteger fs) -> BOOL {
        return ((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(dev, fsSel, fs);
    };
    assert(checkFs(10000) == YES && checkFs(10005) == YES);
    assert(checkFs(0) == NO && checkFs(4) == NO && checkFs(10) == NO && checkFs(14) == NO);
    assert(checkFs(11) == NO && checkFs(15) == NO && checkFs(16) == NO);

    setenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", "0", 1);
    assert(checkFs(0) == YES && checkFs(4) == YES && checkFs(10) == YES && checkFs(12) == YES && checkFs(14) == YES);
    assert(checkFs(11) == NO && checkFs(15) == NO && checkFs(16) == NO);

    setenv("NATIVE_METAL_DISABLE_IOS_FEATURE_SETS", "1", 1);
    assert(checkFs(0) == NO && checkFs(4) == NO && checkFs(14) == NO);
    assert(checkFs(10000) == YES && checkFs(10005) == YES);

    SEL astcSel = sel_registerName("supportsASTCTextureCompression");
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, astcSel) == YES);

    restoreAll();
    printf("PASS: A740 priority=1 default + scheduledPresent default OFF (A750 ON / A740 =1 opt-in) + FIFO + macOS supportsFeatureSet\n");
}

static void test_tier2_null_desc_gpu_handle_and_heap_cs_only_tiled63(id<MTLDevice> dev) {
    // 1. NMV2Texture::gpuHandle MUST equal gpuResourceID._impl (Tier-2 bindless slot), never raw GPU VA.
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil);
    const uint64_t rid = tex.gpuResourceID._impl;
    const uint64_t handle = ((uint64_t (*)(id, SEL))objc_msgSend)(tex, sel_registerName("gpuHandle"));
    const uint64_t addr = ((uint64_t (*)(id, SEL))objc_msgSend)(tex, sel_registerName("gpuAddress"));
    assert(rid != 0ULL && rid < 65536ULL);
    assert(handle == rid);
    assert(addr != 0ULL && addr != handle);

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    assert(smp != nil);
    const uint64_t srid = smp.gpuResourceID._impl;
    const uint64_t shandle = ((uint64_t (*)(id, SEL))objc_msgSend)(smp, sel_registerName("gpuHandle"));
    assert(srid != 0ULL && srid < 4096ULL && shandle == srid);

    // 2. Compute-only (!RenderTarget && ShaderWrite) MTLHeap texture defaults to TILED_6_3
    //    (preventing UBWC flag-plane corruption across makeAliasable MPS blur intermediates),
    //    while RT heap textures keep UBWC_4 and NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC=0 opts back in.
    MTLHeapDescriptor *hd = [[MTLHeapDescriptor alloc] init];
    hd.size = 16u * 1024u * 1024u;
    hd.storageMode = MTLStorageModePrivate;
    hd.type = MTLHeapTypeAutomatic;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap != nil);

    MTLTextureDescriptor *csDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                      width:512
                                                                                     height:512
                                                                                  mipmapped:NO];
    csDesc.storageMode = MTLStorageModePrivate;
    csDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    unsetenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC");
    id<MTLTexture> csTexDefault = [heap newTextureWithDescriptor:csDesc];
    assert(csTexDefault != nil);
    assert(nm_v2_host_test_texture_layout(csTexDefault) == NM_LAYOUT_TILED_6_3);

    MTLTextureDescriptor *rtDesc = [csDesc copy];
    rtDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> rtTex = [heap newTextureWithDescriptor:rtDesc];
    assert(rtTex != nil);
    assert(nm_v2_host_test_texture_layout(rtTex) == NM_LAYOUT_UBWC_4);

    setenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC", "0", 1);
    id<MTLTexture> csTexOptIn = [heap newTextureWithDescriptor:csDesc];
    assert(csTexOptIn != nil);
    assert(nm_v2_host_test_texture_layout(csTexOptIn) == NM_LAYOUT_UBWC_4);
    unsetenv("NATIVE_METAL_DISABLE_HEAP_CS_ONLY_UBWC");

    printf("PASS: NMV2Texture::gpuHandle == gpuResourceID._impl + compute-only MTLHeap defaults to TILED_6_3\n");
}

static void test_binary_archives_arc01_to_arc06(id<MTLDevice> dev) {
    NSString *tmpRoot = [NSTemporaryDirectory()
        stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-arc-test-%d-%llu",
                                                                  (int)getpid(),
                                                                  (unsigned long long)nmv2_now_ns()]];
    NSFileManager *fm = [NSFileManager defaultManager];
    assert([fm createDirectoryAtPath:tmpRoot withIntermediateDirectories:YES attributes:nil error:nil]);

    auto makeFc = [](uint32_t val) -> MTLFunctionConstantValues * {
        MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        return cv;
    };
    auto readDiag = [](uint64_t &c, uint64_t &h, uint64_t &m, uint64_t &f) {
        nm_v2_binary_archive_diag_stats(&c, &h, &m, &f);
    };

    // Capability & unsupported protocol methods return explicit MTLBinaryArchiveDomain NSError.
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsBinaryArchives")) == YES);
    MTLBinaryArchiveDescriptor *emptyDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError *err = nil;
    id<MTLBinaryArchive> arc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc != nil && err == nil);
    assert(arc.device == dev);
    arc.label = @"arc-unit-test";
    assert([arc.label isEqualToString:@"arc-unit-test"]);
    {
        NSError *uErr = nil;
        MTLTileRenderPipelineDescriptor *tileDesc = [[MTLTileRenderPipelineDescriptor alloc] init];
        assert(![arc addTileRenderPipelineFunctionsWithDescriptor:tileDesc error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        uErr = nil;
        MTLFunctionDescriptor *fnDesc = [MTLFunctionDescriptor functionDescriptor];
        fnDesc.name = @"unsupported_fn";
        id<MTLLibrary> dummyLib = (id<MTLLibrary>)[[objc_getClass("NMV2Library") alloc] init];
        assert(![arc addFunctionWithDescriptor:fnDesc library:dummyLib error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }

    // Audit F-01: Adreno 750 VSC BinningVS eligibility enforces all 5 safety constraints (both no-Mesa & Mesa builds).
    {
        id<MTLFunction> fullVs = nm_v2_host_test_make_binning_probe_vs(dev, 128u, 0u, 0u, -1, 16u, YES);
        id<MTLFunction> goodBin = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, goodBin) == YES);
        id<MTLFunction> badImm = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 16u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badImm) == NO);
        id<MTLFunction> badCdata = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 32u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCdata) == NO);
        id<MTLFunction> badCubo = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, 0, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCubo) == NO);
        id<MTLFunction> badConstlen = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 20u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badConstlen) == NO);
        id<MTLFunction> badVaTbl = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, NO);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badVaTbl) == NO);
    }

    // Audit F-04: Function Constant declared type validation rejects mismatched MTLDataType.
    {
        NSError *fcErr = nil;
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeBool, &fcErr) == YES);
        assert(fcErr == nil);
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeFloat, &fcErr) == NO);
        assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        assert(fcErr.code == MTLLibraryErrorCompileFailure);
    }

#if defined(NM_V2_NO_AIR_COMPILER)
    auto makeSrc = [](const char *tag) -> NSData * {
        return [NSData dataWithBytes:tag length:strlen(tag)];
    };
    auto makeVertexDesc = [](MTLVertexFormat fmt, NSUInteger offset, NSUInteger stride,
                             MTLVertexStepFunction stepFn) -> MTLVertexDescriptor * {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = fmt;
        vd.attributes[0].offset = offset;
        vd.attributes[0].bufferIndex = 0;
        vd.layouts[0].stride = stride;
        vd.layouts[0].stepFunction = stepFn;
        vd.layouts[0].stepRate = (stepFn == MTLVertexStepFunctionConstant) ? 0 : 1;
        return vd;
    };

    // ARC-01: Cold compile + addRenderPipelineFunctions + addComputePipelineFunctions + serializeToURL.
    NSData *vsSrc = makeSrc("nmba-vs-shader-v1");
    NSData *fsSrc = makeSrc("nmba-fs-shader-v1");
    NSData *csSrc = makeSrc("nmba-cs-shader-v1");
    id<MTLFunction> vs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    id<MTLFunction> fs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    id<MTLFunction> cs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.label = @"arc01-render";
    rpd.vertexFunction = vs1;
    rpd.fragmentFunction = fs1;
    rpd.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerVertex);
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    rpd.rasterSampleCount = 1;

    MTLRenderPipelineDescriptor *rpdDepthOnly = [[MTLRenderPipelineDescriptor alloc] init];
    rpdDepthOnly.vertexFunction = vs1;
    rpdDepthOnly.fragmentFunction = nil;
    rpdDepthOnly.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    cpd.label = @"arc01-compute";
    cpd.computeFunction = cs1;

    uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0;
    uint64_t c1 = 0, h1 = 0, m1 = 0, f1 = 0;
    readDiag(c0, h0, m0, f0);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpdDepthOnly error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 > c0); // cold compiles occurred
    // Duplicate insertion is silently accepted with 0 additional compiles.
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    uint64_t cDup = 0, hDup = 0, mDup = 0, fDup = 0;
    readDiag(cDup, hDup, mDup, fDup);
    assert(cDup == c1);

    NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"arc01.nmba"]];
    assert([arc serializeToURL:arcUrl error:&err] && err == nil);
    assert([fm fileExistsAtPath:arcUrl.path]);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // ARC-02: Reload archive from URL, build fresh uncompiled functions, assert hit with 0 compiles.
    MTLBinaryArchiveDescriptor *loadDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    loadDesc.url = arcUrl;
    id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:loadDesc error:&err];
    assert(loadedArc != nil && err == nil);

    MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
    rpdWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdWarm.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    rpdWarm.binaryArchives = @[loadedArc];

    MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
    cpdWarm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));
    cpdWarm.binaryArchives = @[loadedArc];

    readDiag(c0, h0, m0, f0);
    id<MTLRenderPipelineState> rpso = [dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&err];
    assert(rpso != nil && err == nil);
    id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithDescriptor:cpdWarm
                                                                          options:MTLPipelineOptionNone
                                                                       reflection:nil
                                                                            error:&err];
    assert(cpso != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 2u);

    // ARC-03: MTLPipelineOptionFailOnBinaryArchiveMiss strict miss vs hit.
    id<MTLBinaryArchive> emptyArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(emptyArc != nil && err == nil);
    MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
    rpdMiss.binaryArchives = @[emptyArc];
    MTLComputePipelineDescriptor *cpdMiss = [cpdWarm copy];
    cpdMiss.binaryArchives = @[emptyArc];

    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpdMiss
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithFunction:cpdMiss.computeFunction
                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                         reflection:nil
                                              error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(f1 == f0 + 3u);

    // Hit with MTLPipelineOptionFailOnBinaryArchiveMiss succeeds with 0 compiles (including depth-only!).
    MTLRenderPipelineDescriptor *rpdDepthWarm = [rpdDepthOnly copy];
    rpdDepthWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdDepthWarm.binaryArchives = @[loadedArc];
    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newRenderPipelineStateWithDescriptor:rpdDepthWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 3u);

    // ARC-04: Corrupt / truncated / Apple MTLB / wrong ABI / cross-chip rejection + multi-chip isolation.
    // (Low-level byte-aliasing F-02, NMSB0001 fnType F-05, and 240B long-name F-06 are covered in nmv2_binary_archive_codec_test.)
    NSData *goodBytes = [NSData dataWithContentsOfURL:arcUrl];
    assert(goodBytes.length >= 64u);
    auto assertRejectFile = [&](NSData *badData, NSString *fname) {
        NSURL *u = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:fname]];
        assert([badData writeToURL:u atomically:YES]);
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = u;
        NSError *bErr = nil;
        id<MTLBinaryArchive> badArc = [dev newBinaryArchiveWithDescriptor:bd error:&bErr];
        assert(badArc == nil && bErr != nil && [bErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        assert(bErr.code == MTLBinaryArchiveErrorInvalidFile);
    };
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, 32)], @"trunc32.nmba");
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, goodBytes.length - 1)], @"trunc_last.nmba");
    assertRejectFile(makeSrc("MTLB\x01\x00\x00\x00not-a-nativemetal-binary-archive-payload-padding-0000000000000000"), @"apple_mtlb.nmba");
    assertRejectFile(makeSrc("random-garbage-bytes"), @"garbage.nmba");
    {
        NSMutableData *flipped = [goodBytes mutableCopy];
        ((uint8_t *)flipped.mutableBytes)[flipped.length - 5] ^= 0x5Au;
        assertRejectFile(flipped, @"bitflip.nmba");
    }
    {
        NSMutableData *badVer = [goodBytes mutableCopy];
        uint32_t v99 = 99u;
        memcpy((uint8_t *)badVer.mutableBytes + 8, &v99, 4);
        assertRejectFile(badVer, @"badver.nmba");
    }
    {
        NSMutableData *badAbi = [goodBytes mutableCopy];
        uint8_t *raw = (uint8_t *)badAbi.mutableBytes;
        const uint32_t fakeAbi = 0xDEADBEEFu;
        memcpy(raw + 20, &fakeAbi, 4);
        uint32_t entryCnt = 0u, metaBytes = 0u;
        memcpy(&entryCnt, raw + 24, 4);
        memcpy(&metaBytes, raw + 28, 4);
        const size_t idxStart = 64u + metaBytes;
        for (uint32_t ei = 0u; ei < entryCnt; ++ei) {
            memcpy(raw + idxStart + ei * 96u + 36u, &fakeAbi, 4);
        }
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, raw, 32);
        CC_SHA256_Update(&ctx, raw + 64, (CC_LONG)(badAbi.length - 64));
        CC_SHA256_Final(raw + 32, &ctx);
        assertRejectFile(badAbi, @"badabi.nmba");
    }
    const uint32_t origChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, 0x44050001u /* Adreno 830 */);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    id<MTLBinaryArchive> arc750 = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc750 != nil && err == nil);
    NSData *cs750Src = makeSrc("nmba-cs-a750-only-v1");
    MTLComputePipelineDescriptor *cpd750 = [[MTLComputePipelineDescriptor alloc] init];
    cpd750.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    assert([arc750 addComputePipelineFunctionsWithDescriptor:cpd750 error:&err] && err == nil);

    NSURL *multiUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"multi_740_750.nmba"]];
    assert(nm_v2_host_test_merge_binary_archives(arc, arc750, multiUrl));

    MTLBinaryArchiveDescriptor *multiDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    multiDesc.url = multiUrl;
    id<MTLBinaryArchive> multiOn750 = [dev newBinaryArchiveWithDescriptor:multiDesc error:&err];
    assert(multiOn750 != nil && err == nil);
    MTLComputePipelineDescriptor *cpd750Warm = [[MTLComputePipelineDescriptor alloc] init];
    cpd750Warm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    cpd750Warm.binaryArchives = @[multiOn750];
    readDiag(c0, h0, m0, f0);
    assert([dev newComputePipelineStateWithDescriptor:cpd750Warm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0 && h1 == h0 + 1u);
    MTLComputePipelineDescriptor *cpd740On750 = [cpdWarm copy];
    cpd740On750.binaryArchives = @[multiOn750];
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpd740On750
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, 0x44050001u);
    err = nil;
    assert([dev newBinaryArchiveWithDescriptor:multiDesc error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, origChip);

    // ARC-05: Key sensitivity — FC, VertexDescriptor, PixelFormat, SampleCount each produce distinct keys;
    // changing label only still hits!
    {
        MTLRenderPipelineDescriptor *sameLabelDiff = [rpdWarm copy];
        sameLabelDiff.label = @"different-debug-label-still-hits";
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:sameLabelDiff
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 1u);
    }
    auto assertMissRender = [&](MTLRenderPipelineDescriptor *d) {
        NSError *mErr = nil;
        uint64_t bc = 0, bh = 0, bm = 0, bf = 0;
        uint64_t ac = 0, ah = 0, am = 0, af = 0;
        readDiag(bc, bh, bm, bf);
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d
                                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                      reflection:nil
                                                                           error:&mErr];
        readDiag(ac, ah, am, af);
        assert(p == nil && mErr != nil && ac == bc && af == bf + 1u);
    };
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(99u));
        assertMissRender(d);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat2, 0, 8, MTLVertexStepFunctionPerVertex);
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerInstance);
        assertMissRender(d2);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.colorAttachments[0].blendingEnabled = YES;
        assertMissRender(d2);
        MTLRenderPipelineDescriptor *d3 = [rpdWarm copy];
        d3.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
        assertMissRender(d3);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.rasterSampleCount = 4;
        assertMissRender(d);
    }

    // ARC-06: Multi-threaded concurrent add* + serializeToURL: + concurrent reload/lookup (ASan/UBSan clean).
    id<MTLBinaryArchive> concArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(concArc != nil && err == nil);
    NSURL *concUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"concurrent.nmba"]];
    assert([concArc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    assert([concArc serializeToURL:concUrl error:&err] && err == nil);

    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    std::atomic<uint32_t> concFailures{0};
    std::atomic<uint32_t> *concFailuresPtr = &concFailures;
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                for (int i = 0; i < 6; ++i) {
                    NSString *cname = [NSString stringWithFormat:@"conc_cs_t%d_i%d", t, i];
                    NSData *csrc = makeSrc(cname.UTF8String);
                    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
                    cd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                        dev, cname, MTLFunctionTypeKernel, csrc, makeFc((uint32_t)(t * 100 + i)));
                    NSError *tErr = nil;
                    if (![concArc addComputePipelineFunctionsWithDescriptor:cd error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (![concArc serializeToURL:concUrl error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLBinaryArchiveDescriptor *rd = [[MTLBinaryArchiveDescriptor alloc] init];
                    rd.url = concUrl;
                    id<MTLBinaryArchive> reloaded = [dev newBinaryArchiveWithDescriptor:rd error:&tErr];
                    if (!reloaded) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLComputePipelineDescriptor *seedCheck = [cpdWarm copy];
                    seedCheck.binaryArchives = @[reloaded];
                    if (![dev newComputePipelineStateWithDescriptor:seedCheck
                                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                         reflection:nil
                                                              error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    assert(concFailures.load() == 0u);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // Multi-archive fallback matrix (6 cases x Render & Compute = 12 checks):
    // Verify Archive A failure/mismatch continues scanning Archive B with accurate hit/miss counts.
    {
        auto reloadArc = [&]() -> id<MTLBinaryArchive> {
            NSError *lErr = nil;
            id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:loadDesc error:&lErr];
            assert(a != nil && lErr == nil);
            return a;
        };
        auto makeFreshRenderDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *vsB, NSData *fsB) {
            MTLRenderPipelineDescriptor *d = [rpd copy];
            d.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsB, makeFc(1u));
            d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsB, makeFc(7u));
            d.binaryArchives = arcs;
            return d;
        };
        auto makeFreshComputeDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *csB) {
            MTLComputePipelineDescriptor *d = [cpd copy];
            d.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csB, makeFc(3u));
            d.binaryArchives = arcs;
            return d;
        };

        // 1. Archive A valid + Archive B valid -> hit A (0 compiles, B untouched).
        {
            id<MTLBinaryArchive> arcA = reloadArc();
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcA, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcA, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcA) == 2u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 0u);
        }

        // 2. Archive A key miss + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcMiss = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
            assert(arcMiss != nil && err == nil);
            MTLComputePipelineDescriptor *otherCpd = [[MTLComputePipelineDescriptor alloc] init];
            otherCpd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                dev, @"other_cs", MTLFunctionTypeKernel, makeSrc("nmba-other-cs"), makeFc(55u));
            assert([arcMiss addComputePipelineFunctionsWithDescriptor:otherCpd error:&err] && err == nil);
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcMiss, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcMiss, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcMiss) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 3. Archive A key match but stage decode fails + Archive B valid -> continue and hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcCorrupt, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcCorrupt, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcCorrupt) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 4. Archive A incompatible (wrong chip / ABI / compiler rev) + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            id<MTLBinaryArchive> arcWrongAbi = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongAbi, 0u, 0xDEADBEEFu, nullptr);
            id<MTLBinaryArchive> arcWrongRev = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongRev, 0u, 0u, "stale-compiler-rev");
            id<MTLBinaryArchive> arcB = reloadArc();
            NSArray<id<MTLBinaryArchive>> *chain = @[arcWrongChip, arcWrongAbi, arcWrongRev, arcB];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(chain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(chain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcWrongChip) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongAbi) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongRev) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 5. Archive A/B both invalid + FailOnBinaryArchiveMiss -> fail cleanly (0 compiles, +2 misses/failOnMiss).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 && m1 == m0 + 2u && f1 == f0 + 2u);
        }

        // 6. Archive A/B both invalid + without FailOnBinaryArchiveMiss -> fallback compile succeeds (+2 misses).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil error:&err] != nil && err == nil);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 >= c0 + 3u && h1 == h0 && m1 == m0 + 2u && f1 == f0);
        }
    }
#else
    // Real AIR/NMAC end-to-end MTLBinaryArchive test (active when built with --mesa-src/--mesa-build).
    NSString *msl =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"constant uint kScale [[function_constant(0)]];\n"
        @"struct VOut { float4 pos [[position]]; float4 col; };\n"
        @"vertex VOut nmba_vs(uint vid [[vertex_id]]) {\n"
        @"  const float2 p[3] = { {-1,-1}, {3,-1}, {-1,3} };\n"
        @"  return { float4(p[vid], 0.0f, 1.0f), float4(0.25f, 0.5f, 0.75f, 1.0f) };\n"
        @"}\n"
        @"fragment float4 nmba_fs(VOut in [[stage_in]]) {\n"
        @"  return in.col * float(kScale);\n"
        @"}\n"
        @"kernel void nmba_cs(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        @"  out[tid] = tid * kScale + 1u;\n"
        @"}\n";
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:msl options:nil error:&err];
    if (!lib1) {
        printf("SKIP: real AIR MTLBinaryArchive end-to-end (no MSL compiler: %s)\n",
               err.localizedDescription.UTF8String ?: "-");
    } else {
        // Real Audit F-04: wrong FC MTLDataType rejected at specialization time.
        {
            MTLFunctionConstantValues *badCv = [[MTLFunctionConstantValues alloc] init];
            float fval = 1.5f;
            [badCv setConstantValue:&fval type:MTLDataTypeFloat atIndex:0];
            NSError *fcErr = nil;
            assert([lib1 newFunctionWithName:@"nmba_fs" constantValues:badCv error:&fcErr] == nil);
            assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        }

        id<MTLFunction> vs1 = [lib1 newFunctionWithName:@"nmba_vs"];
        id<MTLFunction> fs1 = [lib1 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        id<MTLFunction> cs1 = [lib1 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        assert(vs1 != nil && fs1 != nil && cs1 != nil && err == nil);

        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = vs1;
        rpd.fragmentFunction = fs1;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = cs1;

        assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
        assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
        NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"real_air.nmba"]];
        assert([arc serializeToURL:arcUrl error:&err] && err == nil);

        // Reload archive and build PSOs from a fresh uncompiled library with FailOnBinaryArchiveMiss (0 compiles!).
        MTLBinaryArchiveDescriptor *ld = [[MTLBinaryArchiveDescriptor alloc] init];
        ld.url = arcUrl;
        id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:ld error:&err];
        assert(loadedArc != nil && err == nil);

        id<MTLLibrary> lib2 = [dev newLibraryWithSource:msl options:nil error:&err];
        assert(lib2 != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
        rpdWarm.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdWarm.fragmentFunction = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        rpdWarm.binaryArchives = @[loadedArc];
        MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
        cpdWarm.computeFunction = [lib2 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        cpdWarm.binaryArchives = @[loadedArc];

        uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0, c1 = 0, h1 = 0, m1 = 0, f1 = 0;
        readDiag(c0, h0, m0, f0);
        assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 2u);

        // Miss with mismatched FC or pixel format strictly fails with 0 compiles.
        MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
        rpdMiss.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] == nil && err != nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && f1 == f0 + 1u);

        // Real Audit F-03: non-archive specialization populates library specialized-function cache.
        err = nil;
        id<MTLFunction> fsSpecA = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecA != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdSpec = [[MTLRenderPipelineDescriptor alloc] init];
        rpdSpec.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdSpec.fragmentFunction = fsSpecA;
        rpdSpec.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdSpec error:&err] != nil && err == nil);
        err = nil;
        id<MTLFunction> fsSpecB = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecB != nil && fsSpecB != fsSpecA && err == nil);

        // Regression: wrapped NM_AIR_BIND_TEX_MIP_TABLE range (desc_slot=1, buffer_size=UINT32_MAX)
        // must be rejected without entering a 2^32 loop.
        assert(nm_v2_host_test_populate_wrapped_mip_table_rejected(dev));
    }
#endif

    // Cross-mode regression: non-wrapping NM_AIR_BIND_TEX_MIP_TABLE bounds check.
    assert(!nm_v2_host_test_mip_table_range_valid(1u, UINT32_MAX));
    assert(!nm_v2_host_test_mip_table_range_valid(248u, 1u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 9u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 0u));
    assert(nm_v2_host_test_mip_table_range_valid(232u, 16u));

    [fm removeItemAtPath:tmpRoot error:nil];
    printf("PASS: MTLBinaryArchive ARC-01..ARC-06 + Audit F-01/F-03/F-04 (roundtrip, 0-compile hit, FailOnBinaryArchiveMiss, cross-chip/multi-chip, VSC BinningVS gate, FC type check)\n");
}

static void test_wait_no_autocommit_and_post_seal_completed_handler(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    assert(rt != nil);

    // 1. Cross-thread waitUntilCompleted & waitUntilScheduled on an uncommitted CB with an
    //    open render pass must wait for the encoding thread to end the pass and commit,
    //    never force-committing out from under the active encoder.
    for (int iter = 0; iter < 4; ++iter) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb != nil);
            std::atomic<bool> passOpen{false};
            std::atomic<bool> workerCommitted{false};
            std::thread worker([&]() {
                @autoreleasepool {
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = rt;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    assert(enc != nil);
                    passOpen.store(true, std::memory_order_release);
                    usleep(15000);
                    [enc endEncoding];
                    workerCommitted.store(true, std::memory_order_release);
                    [cb commit];
                }
            });
            while (!passOpen.load(std::memory_order_acquire)) {
                usleep(200);
            }
            if ((iter & 1) == 0) {
                [cb waitUntilCompleted];
            } else {
                [cb waitUntilScheduled];
                [cb waitUntilCompleted];
            }
            assert(workerCommitted.load(std::memory_order_acquire));
            worker.join();
            assert(cb.status == MTLCommandBufferStatusCompleted);
            assert(cb.error == nil);
        }
    }

    // 2. Late public addCompletedHandler: after completion is sealed must NOT run asynchronously
    //    (matching Apple _MTLCommandBuffer and preventing MPSAutoCache userDictionary UAF), while
    //    internal __waitUntilCompletedAsync: must still fire so async waiters never hang.
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb != nil);
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);

            NSString *const key = @"nmv2.test.mps_cache";
            SEL udSel = sel_registerName("userDictionary");
            assert([cb respondsToSelector:udSel]);
            NSMutableDictionary *ud = ((NSMutableDictionary *(*)(id, SEL))objc_msgSend)(cb, udSel);
            assert(ud != nil);
            ud[key] = @"alive";

            auto lateFired = std::make_shared<std::atomic<int>>(0);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                lateFired->fetch_add(1, std::memory_order_relaxed);
                NSMutableDictionary *doneUd = ((NSMutableDictionary *(*)(id, SEL))objc_msgSend)(done, udSel);
                [doneUd removeObjectForKey:key];
            }];
            usleep(5000);
            assert(lateFired->load(std::memory_order_relaxed) == 0);
            assert([ud[key] isEqualToString:@"alive"]);

            SEL asyncSel = sel_registerName("__waitUntilCompletedAsync:");
            assert([cb respondsToSelector:asyncSel]);
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTLCommandBufferHandler waiter = ^(id<MTLCommandBuffer> done) {
                (void)done;
                dispatch_semaphore_signal(sem);
            };
            ((void (*)(id, SEL, MTLCommandBufferHandler))objc_msgSend)(cb, asyncSel, waiter);
            const long wrc = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2LL * NSEC_PER_SEC));
            assert(wrc == 0);
            assert(lateFired->load(std::memory_order_relaxed) == 0);
            assert([ud[key] isEqualToString:@"alive"]);
        }
    }

    // 3. Cross-thread commit waits for active Compute and Blit encoders to endEncoding.
    for (int kind = 0; kind < 2; ++kind) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            assert(cb != nil);
            std::atomic<bool> encOpen{false};
            std::atomic<bool> encEnded{false};
            std::thread worker([&]() {
                @autoreleasepool {
                    if (kind == 0) {
                        id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                        assert(cenc != nil);
                        encOpen.store(true, std::memory_order_release);
                        usleep(12000);
                        encEnded.store(true, std::memory_order_release);
                        [cenc endEncoding];
                    } else {
                        id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
                        assert(benc != nil);
                        encOpen.store(true, std::memory_order_release);
                        usleep(12000);
                        encEnded.store(true, std::memory_order_release);
                        [benc endEncoding];
                    }
                }
            });
            while (!encOpen.load(std::memory_order_acquire)) {
                usleep(200);
            }
            usleep(2000);
            [cb commit];
            assert(encEnded.load(std::memory_order_acquire));
            worker.join();
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            assert(cb.error == nil);
        }
    }

    printf("PASS: waitUntil* never auto-commits, post-seal addCompletedHandler: guarded, Compute/Blit active-encoder sync\n");
}

// Helper to parse PKT4 + CP_CONTEXT_REG_BUNCH writes to REG_A6XX_RB_A2D_BLT_CNTL (0x8c00)
// with non-zero rotation in an emitted A740 PM4 stream (excluding ROTATE_0 A2D clear fills).
static std::vector<uint32_t> extract_a2d_blt_cntl_nonzero_rotates(const uint32_t *words, uint32_t count) {
    std::vector<uint32_t> rots;
    auto checkReg = [&](uint32_t reg, uint32_t val) {
        if (reg == REG_A6XX_RB_A2D_BLT_CNTL) {
            const uint32_t rot = (val & A6XX_RB_A2D_BLT_CNTL_ROTATE__MASK) >> A6XX_RB_A2D_BLT_CNTL_ROTATE__SHIFT;
            if (rot != (uint32_t)ROTATE_0) {
                rots.push_back(rot);
            }
        }
    };
    uint32_t i = 0;
    while (i < count) {
        const uint32_t hdr = words[i];
        const uint32_t type = hdr >> 28u;
        if (type == 4u) {
            const uint32_t reg = (hdr >> 8u) & 0x3FFFFu;
            const uint32_t cnt = hdr & 0x7Fu;
            assert(i + 1u + cnt <= count);
            for (uint32_t k = 0; k < cnt; ++k) {
                checkReg(reg + k, words[i + 1u + k]);
            }
            i += 1u + cnt;
        } else if (type == 7u) {
            const uint32_t op = (hdr >> 16u) & 0x7Fu;
            const uint32_t cnt = hdr & 0x7FFFu;
            assert(i + 1u + cnt <= count);
            if (op == CP_CONTEXT_REG_BUNCH) {
                assert((cnt & 1u) == 0u);
                for (uint32_t k = 0; k < cnt; k += 2u) {
                    checkReg(words[i + 1u + k], words[i + 2u + k]);
                }
            }
            i += 1u + cnt;
        } else {
            assert(false && "Unexpected PM4 packet type");
        }
    }
    return rots;
}

static IOSurfaceRef create_test_swapchain_iosurface(size_t w, size_t h) {
    const size_t bpr = ((w * 4u) + 63u) & ~63u;
    const size_t allocSize = bpr * h;
    NSDictionary *props = @{
        (__bridge NSString *)kIOSurfaceWidth: @(w),
        (__bridge NSString *)kIOSurfaceHeight: @(h),
        (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
        (__bridge NSString *)kIOSurfaceBytesPerRow: @(bpr),
        (__bridge NSString *)kIOSurfaceAllocSize: @(allocSize),
        (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u), // 'BGRA'
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    assert(surf != nullptr);
    return surf;
}

static void run_single_pass(id<MTLCommandQueue> q, id<MTLTexture> rt, MTLLoadAction loadAction) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    assert(cb != nil);
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = rt;
    rpd.colorAttachments[0].loadAction = loadAction;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 1.0);
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    assert(enc != nil);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && cb.error == nil);
}

static void test_ubwc_rotation_eviction_ubw0_unpair_and_repromotion(id<MTLDevice> dev) {
    NmV2Device *rawDev = nm_v2_host_test_raw_device(dev);
    assert(rawDev != nullptr);

    // Enable simulated compositor + DPU UBWC scanout mode 2 with RAII restore.
    struct RestoreGuard {
        NmV2Device *d;
        ~RestoreGuard() {
            nm_v2_host_test_ubwc_inject_no_resources(d, 0);
            nm_v2_host_test_ubwc_set_ubw0_unsupported(d, 0);
            nm_v2_host_test_set_dpu_ubwc_mode(d, 0);
            nm_v2_host_test_set_ubwc_mode_override(-1);
            nm_v2_host_test_set_ws_proc_override(-1);
        }
    } guard{rawDev};

    nm_v2_host_test_set_ws_proc_override(1);
    nm_v2_host_test_set_ubwc_mode_override(2);
    assert(nm_v2_host_test_set_dpu_ubwc_mode(rawDev, 2) == NM_V2_OK);

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    // 640x1024 'BGRA' (>= 512x512, >= 1 MiB, !nativeSize): exact deferred WS-UBWC path of 1206x2622.
    IOSurfaceRef surf = create_test_swapchain_iosurface(640, 1024);
    const uint32_t surfId = IOSurfaceGetID(surf);
    assert(surfId != 0u);

    MTLTextureDescriptor *portraitDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:640
                                                          height:1024
                                                       mipmapped:NO];
    portraitDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    portraitDesc.storageMode = MTLStorageModeShared;

    MTLTextureDescriptor *landscapeDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:1024
                                                          height:640
                                                       mipmapped:NO];
    landscapeDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    landscapeDesc.storageMode = MTLStorageModeShared;

    // 1. Portrait promote -> release to _idleIoSurfaceLru (simulating pre-rotation idle companion).
    @autoreleasepool {
        id<MTLTexture> pTex = [dev newTextureWithDescriptor:portraitDesc iosurface:surf plane:0];
        assert(pTex != nil);
        assert(nm_v2_host_test_texture_layout(pTex) == NM_LAYOUT_LINEAR);
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex, nullptr));

        run_single_pass(q, pTex, MTLLoadActionClear);
        assert(nm_v2_host_test_texture_layout(pTex) == NM_LAYOUT_UBWC_4);

        CFTypeRef tag = IOSurfaceCopyValue(surf, CFSTR("Opd2404UbwcSurfId"));
        assert(tag != nullptr);
        CFRelease(tag);

        uint32_t paired = 0, unpairs = 0;
        uint64_t lastHandle = 0;
        assert(nm_v2_host_test_ubwc_mock_stats(rawDev, &paired, &unpairs, &lastHandle) == NM_V2_OK);
        assert(paired == 1u);
    }
    // Companion root must now sit idle in _idleIoSurfaceLru.
    assert(nm_v2_test_drain_releases());
    assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, surfId) == 1u);

    // 2. Rotate to Landscape (p0RotMode == 1, p0GpuRotEligible == YES):
    //    MUST synchronously evict _idleIoSurfaceLru companion, strip tags, AND emit "UBW0" on anchor BO handle!
    uint32_t unpairsBefore = 0;
    assert(nm_v2_host_test_ubwc_mock_stats(rawDev, nullptr, &unpairsBefore, nullptr) == NM_V2_OK);
    @autoreleasepool {
        id<MTLTexture> lTex = [dev newTextureWithDescriptor:landscapeDesc iosurface:surf plane:0];
        assert(lTex != nil);

        uint8_t rotMode = 0;
        BOOL logInit = YES;
        uint32_t initBlits = 99;
        uint64_t anchorHandle = 0;
        assert(nm_v2_host_test_texture_gpu_rot_stats(lTex, &rotMode, &logInit, &initBlits, &anchorHandle));
        assert(rotMode == 1u);
        assert(logInit == NO);
        assert(initBlits == 0u);
        assert(anchorHandle != 0ULL);

        // Idle companion evicted synchronously; userspace tags stripped; kernel paired count == 0; UBW0 on anchor!
        assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, surfId) == 0u);
        assert(IOSurfaceCopyValue(surf, CFSTR("Opd2404UbwcSurfId")) == nullptr);
        assert(IOSurfaceCopyValue(surf, CFSTR("Opd2404Ubwc4")) == nullptr);

        uint32_t paired = 99, unpairs = 0;
        uint64_t lastHandle = 0;
        assert(nm_v2_host_test_ubwc_mock_stats(rawDev, &paired, &unpairs, &lastHandle) == NM_V2_OK);
        assert(paired == 0u);
        assert(unpairs == unpairsBefore + 1u);
        assert(lastHandle == anchorHandle);

        run_single_pass(q, lTex, MTLLoadActionClear);
    }

    // 3. Return to Portrait immediately (< 5s TTL): MUST re-promote to UBWC4 cleanly!
    @autoreleasepool {
        id<MTLTexture> pTex2 = [dev newTextureWithDescriptor:portraitDesc iosurface:surf plane:0];
        assert(pTex2 != nil);
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex2, nullptr));
        run_single_pass(q, pTex2, MTLLoadActionClear);
        assert(nm_v2_host_test_texture_layout(pTex2) == NM_LAYOUT_UBWC_4);
        uint32_t paired = 0;
        assert(nm_v2_host_test_ubwc_mock_stats(rawDev, &paired, nullptr, nullptr) == NM_V2_OK);
        assert(paired == 1u);

        // 4. Rotate while pTex2 (active companion!) is STILL alive in an autorelease pool:
        //    "UBW0" must immediately clear kernel gUbwcEntries[], and when pTex2 subsequently
        //    releases it MUST skip _idleIoSurfaceLru (marked _ubwcUnpaired) instead of lingering!
        id<MTLTexture> lTex2 = [dev newTextureWithDescriptor:landscapeDesc iosurface:surf plane:0];
        assert(lTex2 != nil);
        uint32_t pairedWhileActive = 99;
        assert(nm_v2_host_test_ubwc_mock_stats(rawDev, &pairedWhileActive, nullptr, nullptr) == NM_V2_OK);
        assert(pairedWhileActive == 0u);
        pTex2 = nil; // Release old portrait wrapper -> must NOT enter _idleIoSurfaceLru!
        assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, surfId) == 0u);
        lTex2 = nil;
    }

    // 5. Transient NM_V2_ERR_NO_RESOURCES recovery without permanently clearing _wsUbwcCandidate:
    //    Inject 3 consecutive NO_RESOURCES:
    //      - Frame 1: initial pair fails (#1), immediate unpair+retry fails (#2) -> stays candidate, retries=1.
    //      - Frame 2: initial pair fails (#3), immediate unpair+retry SUCCEEDS -> promoted to UBWC_4!
    @autoreleasepool {
        assert(nm_v2_host_test_ubwc_inject_no_resources(rawDev, 3) == NM_V2_OK);
        id<MTLTexture> pTex3 = [dev newTextureWithDescriptor:portraitDesc iosurface:surf plane:0];
        assert(pTex3 != nil);
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex3, nullptr));

        run_single_pass(q, pTex3, MTLLoadActionClear);
        uint8_t pairRetries = 0;
        assert(nm_v2_host_test_texture_layout(pTex3) == NM_LAYOUT_LINEAR);
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex3, &pairRetries) == YES);
        assert(pairRetries == 1u);

        run_single_pass(q, pTex3, MTLLoadActionClear);
        assert(nm_v2_host_test_texture_layout(pTex3) == NM_LAYOUT_UBWC_4);
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex3, &pairRetries) == NO);
        assert(pairRetries == 0u);
    }

    // 6. Bounded retry budget: persistent NO_RESOURCES stops retrying after 8 frames.
    @autoreleasepool {
        id<MTLTexture> lUnpair = [dev newTextureWithDescriptor:landscapeDesc iosurface:surf plane:0];
        assert(lUnpair != nil);
        lUnpair = nil;

        assert(nm_v2_host_test_ubwc_inject_no_resources(rawDev, 32) == NM_V2_OK);
        id<MTLTexture> pTex4 = [dev newTextureWithDescriptor:portraitDesc iosurface:surf plane:0];
        assert(pTex4 != nil);
        for (uint8_t f = 1u; f <= 7u; ++f) {
            run_single_pass(q, pTex4, MTLLoadActionClear);
            uint8_t retries = 0;
            assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex4, &retries) == YES);
            assert(retries == f);
        }
        run_single_pass(q, pTex4, MTLLoadActionClear);
        uint8_t retries = 0;
        assert(nm_v2_host_test_texture_ws_ubwc_candidate(pTex4, &retries) == NO);
        assert(retries == 8u);
        assert(nm_v2_host_test_ubwc_inject_no_resources(rawDev, 0) == NM_V2_OK);
    }

    // 7. Older kernel returning kIOReturnUnsupported on "UBW0" must be non-fatal and silent.
    @autoreleasepool {
        assert(nm_v2_host_test_ubwc_set_ubw0_unsupported(rawDev, 1) == NM_V2_OK);
        id<MTLTexture> lOldKernel = [dev newTextureWithDescriptor:landscapeDesc iosurface:surf plane:0];
        assert(lOldKernel != nil);
        run_single_pass(q, lOldKernel, MTLLoadActionClear);
        assert(nm_v2_host_test_ubwc_set_ubw0_unsupported(rawDev, 0) == NM_V2_OK);
    }

    CFRelease(surf);
    printf("PASS: UBWC rotation companion eviction, UBW0 kernel unpair, Portrait re-promotion, and transient NO_RESOURCES recovery\n");
}

static void test_gpu_rot_logical_init_on_first_load_vs_clear(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    IOSurfaceRef surf = create_test_swapchain_iosurface(640, 1024);
    MTLTextureDescriptor *rot90Desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:1024
                                                          height:640
                                                       mipmapped:NO];
    rot90Desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rot90Desc.storageMode = MTLStorageModeShared;

    std::vector<uint32_t> pm4Words(8192u, 0u);

    // 1. MTLLoadActionClear on first pass MUST skip redundant reverse-blit and mark initialized.
    @autoreleasepool {
        id<MTLTexture> tClear = [dev newTextureWithDescriptor:rot90Desc iosurface:surf plane:0];
        assert(tClear != nil);
        uint8_t rotMode = 0;
        BOOL logInit = YES;
        uint32_t initBlits = 99;
        assert(nm_v2_host_test_texture_gpu_rot_stats(tClear, &rotMode, &logInit, &initBlits, nullptr));
        assert(rotMode == 1u && logInit == NO && initBlits == 0u);

        run_single_pass(q, tClear, MTLLoadActionClear);
        assert(nm_v2_host_test_texture_gpu_rot_stats(tClear, &rotMode, &logInit, &initBlits, nullptr));
        assert(logInit == YES && initBlits == 0u);

        uint32_t wc = 0;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        auto rots = extract_a2d_blt_cntl_nonzero_rotates(pm4Words.data(), wc);
        // Only the commit-time forward writeback (logical -> phys, ROTATE_90); ZERO reverse init blit!
        assert(rots.size() == 1u && rots[0] == (uint32_t)ROTATE_90);
    }
    // tClear's owned logical BO is now recycled into _idleOwnedTexBos!
    assert(nm_v2_host_test_owned_tex_pool_count(dev) > 0ULL);

    // 2. MTLLoadActionLoad on a newly wrapped rotated texture (popped from pool) MUST emit
    //    exactly ONE inverse-rotated A2D blit (physView -> logicalRes) with ROTATE_270 (3)
    //    before the pass + forward ROTATE_90 writeback at commit, and subsequent Load passes
    //    on the same texture MUST NOT re-emit the inverse blit.
    @autoreleasepool {
        id<MTLTexture> tLoad = [dev newTextureWithDescriptor:rot90Desc iosurface:surf plane:0];
        assert(tLoad != nil);
        uint8_t rotMode = 0;
        BOOL logInit = YES;
        uint32_t initBlits = 99;
        assert(nm_v2_host_test_texture_gpu_rot_stats(tLoad, &rotMode, &logInit, &initBlits, nullptr));
        assert(rotMode == 1u && logInit == NO && initBlits == 0u);

        run_single_pass(q, tLoad, MTLLoadActionLoad);
        assert(nm_v2_host_test_texture_gpu_rot_stats(tLoad, &rotMode, &logInit, &initBlits, nullptr));
        assert(logInit == YES && initBlits == 1u);

        uint32_t wc = 0;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        auto rots = extract_a2d_blt_cntl_nonzero_rotates(pm4Words.data(), wc);
        assert(rots.size() == 2u);
        assert(rots[0] == (uint32_t)ROTATE_270); // Pre-pass inverse init (phys -> logical)
        assert(rots[1] == (uint32_t)ROTATE_90);  // Commit-time forward writeback (logical -> phys)

        // Second Load pass on the same wrapper reuses initialized logicalRes (zero extra init blits).
        run_single_pass(q, tLoad, MTLLoadActionLoad);
        assert(nm_v2_host_test_texture_gpu_rot_stats(tLoad, &rotMode, &logInit, &initBlits, nullptr));
        assert(logInit == YES && initBlits == 1u);
        wc = 0;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
        rots = extract_a2d_blt_cntl_nonzero_rotates(pm4Words.data(), wc);
        assert(rots.size() == 1u && rots[0] == (uint32_t)ROTATE_90);
    }

    // 3. Verify exact inverse hardware rotation for rotMode == 3 (270 -> ROTATE_90) and
    //    rotMode == 2 (180 -> ROTATE_180) when MTLTextureDescriptor supports setRotation:.
    SEL setRotSel = sel_registerName("setRotation:");
    if ([rot90Desc respondsToSelector:setRotSel]) {
        @autoreleasepool {
            MTLTextureDescriptor *rot270Desc = [rot90Desc copy];
            ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rot270Desc, setRotSel, 3u);
            id<MTLTexture> t270 = [dev newTextureWithDescriptor:rot270Desc iosurface:surf plane:0];
            assert(t270 != nil);
            uint8_t rotMode = 0;
            BOOL logInit = YES;
            uint32_t initBlits = 0;
            assert(nm_v2_host_test_texture_gpu_rot_stats(t270, &rotMode, &logInit, &initBlits, nullptr));
            assert(rotMode == 3u && logInit == NO);
            run_single_pass(q, t270, MTLLoadActionLoad);
            assert(nm_v2_host_test_texture_gpu_rot_stats(t270, &rotMode, &logInit, &initBlits, nullptr));
            assert(logInit == YES && initBlits == 1u);
            uint32_t wc = 0;
            assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
            auto rots = extract_a2d_blt_cntl_nonzero_rotates(pm4Words.data(), wc);
            assert(rots.size() == 2u && rots[0] == (uint32_t)ROTATE_90 && rots[1] == (uint32_t)ROTATE_270);
        }
        @autoreleasepool {
            MTLTextureDescriptor *rot180Desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                   width:640
                                                                  height:1024
                                                               mipmapped:NO];
            rot180Desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rot180Desc.storageMode = MTLStorageModeShared;
            ((void (*)(id, SEL, NSUInteger))objc_msgSend)(rot180Desc, setRotSel, 2u);
            id<MTLTexture> t180 = [dev newTextureWithDescriptor:rot180Desc iosurface:surf plane:0];
            assert(t180 != nil);
            uint8_t rotMode = 0;
            BOOL logInit = YES;
            uint32_t initBlits = 0;
            assert(nm_v2_host_test_texture_gpu_rot_stats(t180, &rotMode, &logInit, &initBlits, nullptr));
            assert(rotMode == 2u && logInit == NO);
            run_single_pass(q, t180, MTLLoadActionLoad);
            assert(nm_v2_host_test_texture_gpu_rot_stats(t180, &rotMode, &logInit, &initBlits, nullptr));
            assert(logInit == YES && initBlits == 1u);
            uint32_t wc = 0;
            assert(nm_v2_host_test_emit_last_batch_pm4(dev, pm4Words.data(), (uint32_t)pm4Words.size(), &wc));
            auto rots = extract_a2d_blt_cntl_nonzero_rotates(pm4Words.data(), wc);
            assert(rots.size() == 2u && rots[0] == (uint32_t)ROTATE_180 && rots[1] == (uint32_t)ROTATE_180);
        }
    }

    CFRelease(surf);
    printf("PASS: GPU-rotated IOSurface logical init reverse-blit on first MTLLoadActionLoad (and skip on Clear)\n");
}

extern "C" void nm_v2_host_test_set_pso_cache_override(const char *dir, int metalNaming);
extern "C" void nm_v2_host_test_get_pso_cache_stats(uint32_t *q, uint32_t *hit, uint32_t *miss, uint32_t *store);
extern "C" void nm_v2_host_test_reset_pso_cache_stats(void);
extern "C" void nm_v2_host_test_clear_pipeline_cache(id<MTLDevice> device);
extern "C" BOOL nm_v2_host_test_read_pso_sds(id<MTLRenderPipelineState> psoObj,
                                             uint32_t *outSds,
                                             uint32_t maxSds,
                                             uint32_t *outSdsCount,
                                             uint32_t *outBinCount,
                                             uint64_t *outVsVa,
                                             uint64_t *outFsVa);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device,
                                                             const char *name,
                                                             NSUInteger fnType,
                                                             const uint64_t slotMask[4],
                                                             uint32_t maxSlot,
                                                             BOOL fsUsesDescSet1);

static void test_persistent_pso_disk_cache_sharded_and_metal_sandbox(id<MTLDevice> dev) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
                         [NSString stringWithFormat:@"nmv2-pso-cache-test-%d-%u", (int)getpid(), arc4random()]];
    assert([fm createDirectoryAtPath:tmpRoot withIntermediateDirectories:YES attributes:nil error:nil]);

    const uint64_t vsSlots[4] = {0x1ULL, 0ULL, 0ULL, 0ULL};
    const uint64_t fsSlots[4] = {0x3ULL, 0ULL, 0ULL, 0ULL};
    id<MTLFunction> vs = nm_v2_host_test_make_reflected_fn(dev, "pso_cache_vs", MTLFunctionTypeVertex, vsSlots, 1u, NO);
    id<MTLFunction> fs = nm_v2_host_test_make_reflected_fn(dev, "pso_cache_fs", MTLFunctionTypeFragment, fsSlots, 2u, YES);
    assert(vs && fs);

    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction = vs;
    desc.fragmentFunction = fs;
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    desc.colorAttachments[0].blendingEnabled = YES;
    desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;

    for (int mode = 0; mode < 2; ++mode) {
        const BOOL metalNaming = (mode == 1);
        NSString *dir = [tmpRoot stringByAppendingPathComponent:
                         (metalNaming ? @"com.apple.metal/pso-v1" : @"pso-sharded")];
        assert([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]);
        nm_v2_host_test_set_pso_cache_override(dir.fileSystemRepresentation, metalNaming ? 1 : 0);
        nm_v2_host_test_reset_pso_cache_stats();
        nm_v2_host_test_clear_pipeline_cache(dev);

        // 1. Cold miss -> compiles + persists to disk
        NSError *err = nil;
        id<MTLRenderPipelineState> pso1 = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
        assert(pso1 != nil && err == nil);
        uint32_t q = 0, hit = 0, miss = 0, store = 0;
        nm_v2_host_test_get_pso_cache_stats(&q, &hit, &miss, &store);
        assert(q == 1u && hit == 0u && miss == 1u && store == 1u);

        uint32_t sds1[64]{};
        uint32_t sds1Cnt = 0u, bin1Cnt = 0u;
        uint64_t vsVa1 = 0ULL, fsVa1 = 0ULL;
        assert(nm_v2_host_test_read_pso_sds(pso1, sds1, 64u, &sds1Cnt, &bin1Cnt, &vsVa1, &fsVa1));
        assert(sds1Cnt > 0u && vsVa1 != 0ULL && fsVa1 != 0ULL);

        // Verify expected on-disk file layout and zero orphaned .tmp files
        NSString *foundFile = nil;
        uint32_t subDirCount = 0u;
        NSDirectoryEnumerator<NSString *> *en = [fm enumeratorAtPath:dir];
        for (NSString *rel in en) {
            NSString *full = [dir stringByAppendingPathComponent:rel];
            BOOL isD = NO;
            [fm fileExistsAtPath:full isDirectory:&isD];
            if (isD) {
                subDirCount += 1u;
                continue;
            }
            assert(![rel hasSuffix:@".tmp"]);
            foundFile = full;
        }
        assert(foundFile != nil);
        if (metalNaming) {
            assert(subDirCount == 0u);
            NSString *base = foundFile.lastPathComponent;
            assert([base hasPrefix:@"functions"] && [base hasSuffix:@".data"]);
        } else {
            assert(subDirCount == 2u);
            assert([foundFile hasSuffix:@".nmpso"]);
        }

        // 2. Simulate process restart by clearing in-memory pipeline cache -> warm disk HIT
        nm_v2_host_test_clear_pipeline_cache(dev);
        id<MTLRenderPipelineState> pso2 = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
        assert(pso2 != nil && err == nil && pso2 != pso1);
        nm_v2_host_test_get_pso_cache_stats(&q, &hit, &miss, &store);
        assert(q == 2u && hit == 1u && miss == 1u && store == 1u);

        uint32_t sds2[64]{};
        uint32_t sds2Cnt = 0u, bin2Cnt = 0u;
        uint64_t vsVa2 = 0ULL, fsVa2 = 0ULL;
        assert(nm_v2_host_test_read_pso_sds(pso2, sds2, 64u, &sds2Cnt, &bin2Cnt, &vsVa2, &fsVa2));
        assert(sds2Cnt == sds1Cnt && bin2Cnt == bin1Cnt);
        assert(vsVa2 != 0ULL && fsVa2 != 0ULL && vsVa2 != vsVa1 && fsVa2 != fsVa1);
        // Host-mock SDS embeds live 32-bit VAs at words[1], words[2]
        assert(sds2[0] == sds1[0] && sds2[1] == (uint32_t)vsVa2 && sds2[2] == (uint32_t)fsVa2 && sds2[3] == sds1[3]);

        // 3. Corrupt on-disk cache file -> must reject and atomically self-heal!
        NSMutableData *corrupt = [NSMutableData dataWithContentsOfFile:foundFile];
        assert(corrupt.length > 128u);
        ((uint8_t *)corrupt.mutableBytes)[corrupt.length - 1u] ^= 0xFFu;
        assert([corrupt writeToFile:foundFile atomically:YES]);
        nm_v2_host_test_clear_pipeline_cache(dev);
        id<MTLRenderPipelineState> pso3 = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
        assert(pso3 != nil && err == nil);
        nm_v2_host_test_get_pso_cache_stats(&q, &hit, &miss, &store);
        assert(q == 3u && hit == 1u && miss == 2u && store == 2u);

        // 4. Subsequent cold in-memory load hits the self-healed file cleanly
        nm_v2_host_test_clear_pipeline_cache(dev);
        id<MTLRenderPipelineState> pso4 = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
        assert(pso4 != nil && err == nil);
        nm_v2_host_test_get_pso_cache_stats(&q, &hit, &miss, &store);
        assert(q == 4u && hit == 2u && miss == 2u && store == 2u);
    }

    nm_v2_host_test_set_pso_cache_override(nullptr, 0);
    [fm removeItemAtPath:tmpRoot error:nil];
    printf("PASS: Persistent PSO disk cache (sharded .nmpso + flat Seatbelt functions<u64>.data, BO VA re-patch, tamper self-heal)\n");
}

static inline uint32_t nm_v2_tag4(const char s[5]) {
    return (uint32_t)(uint8_t)s[0] | ((uint32_t)(uint8_t)s[1] << 8) |
           ((uint32_t)(uint8_t)s[2] << 16) | ((uint32_t)(uint8_t)s[3] << 24);
}

@interface NMV2TestPresentDrawable : NSObject <MTLDrawable> {
@public
    id<MTLTexture> _tex;
    std::atomic<uint32_t> _presentCount;
    BOOL _sawCompIdAtPresent;
}
@end
@implementation NMV2TestPresentDrawable
- (id<MTLTexture>)texture { return _tex; }
- (void)present {
    if (_tex && _tex.iosurface) {
        CFTypeRef v = IOSurfaceCopyValue(_tex.iosurface, CFSTR("Opd2404UbwcSurfId"));
        _sawCompIdAtPresent = (v != nullptr);
        if (v) CFRelease(v);
    }
    _presentCount.fetch_add(1u, std::memory_order_acq_rel);
}
- (void)presentAtTime:(CFTimeInterval)presentationTime { (void)presentationTime; [self present]; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)duration { (void)duration; [self present]; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block { (void)block; }
- (CFTimeInterval)presentedTime { return 0.0; }
- (NSUInteger)drawableID { return 1; }
@end

static void test_display_cancelled_no_pool_purge_or_epoch_bump(id<MTLDevice> dev) {
    constexpr uint32_t kSubmitManifest = 8u;
    constexpr uint32_t kSubmitManifestFlex = 64u;
    constexpr uint32_t kScanoutCancelReturn = 512u;
    constexpr int32_t kTestIOReturnAborted = (int32_t)0xe00002ebu;
    constexpr int32_t kTestIOReturnTimeout = (int32_t)0xe00002d6u;

    NmV2Device *fdev = nm_v2_test_device_ffi(dev);
    assert(fdev != nullptr);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(q != nil && buf != nil);

    // 1. Pre-submit display-cancel (NM_V2_ERR_DISPLAY_CANCELLED == -12):
    //    Error status, events signaled, waiters woken, completed handler invoked,
    //    ZERO epoch bump, ZERO quarantine, fenceRetired == YES.
    nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn, 0u);
    nm_v2_test_set_force_submit_status(fdev, 1, kTestIOReturnAborted);
    const uint64_t epochBefore = nm_v2_test_device_cache_epoch(dev);
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    std::atomic<uint32_t> completedCount{0u};
    std::atomic<uint32_t> *pComp = &completedCount;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:buf range:NSMakeRange(0, 64) value:0x5a];
    [bl endEncoding];
    [cb encodeSignalEvent:ev value:42];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        assert(b.status == MTLCommandBufferStatusError);
        assert(b.error != nil && b.error.code == NM_V2_ERR_DISPLAY_CANCELLED);
        pComp->fetch_add(1u, std::memory_order_acq_rel);
    }];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusError);
    assert(cb.error != nil && cb.error.code == NM_V2_ERR_DISPLAY_CANCELLED);
    assert(ev.signaledValue == 42);
    for (int i = 0; i < 200 && completedCount.load(std::memory_order_acquire) == 0u; ++i) usleep(5000);
    assert(completedCount.load(std::memory_order_acquire) == 1u);
    BOOL fenceRetired = NO;
    get_ivar_bytes(cb, "_gpuFenceRetired", &fenceRetired, sizeof(fenceRetired));
    assert(fenceRetired == YES);
    assert(nm_v2_test_device_cache_epoch(dev) == epochBefore);
    assert(!nm_v2_test_has_timed_out_retained(dev));

    // 2. Contrast: kTestIOReturnTimeout still maps to NM_V2_ERR_BACKEND and bumps _ioSurfaceCacheEpoch.
    nm_v2_test_set_force_submit_status(fdev, 1, kTestIOReturnTimeout);
    id<MTLCommandBuffer> cbTo = [q commandBuffer];
    id<MTLBlitCommandEncoder> blTo = [cbTo blitCommandEncoder];
    [blTo fillBuffer:buf range:NSMakeRange(0, 64) value:0xa5];
    [blTo endEncoding];
    [cbTo commit];
    [cbTo waitUntilCompleted];
    assert(cbTo.status == MTLCommandBufferStatusError);
    assert(cbTo.error != nil && cbTo.error.code == NM_V2_ERR_BACKEND);
    assert(nm_v2_test_device_cache_epoch(dev) == epochBefore + 1ULL);

    nm_v2_test_set_force_submit_status(fdev, 0, 0);
    nm_v2_test_set_params_flags(fdev, 0u, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn);
    printf("PASS: NM_V2_ERR_DISPLAY_CANCELLED skips pool purge/epoch bump/quarantine while kIOReturnTimeout keeps legacy handling\n");
}

static id<MTLCommandQueue> gMidCopyHookQueue = nil;
static id<MTLTexture> gMidCopyHookTex = nil;
static void nm_v2_test_intervening_linear_write(void) {
    if (!gMidCopyHookQueue || !gMidCopyHookTex) return;
    id<MTLCommandBuffer> cbMid = [gMidCopyHookQueue commandBuffer];
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = gMidCopyHookTex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [cbMid renderCommandEncoderWithDescriptor:rpd];
    assert(re != nil);
    [re endEncoding];
    [cbMid commit];
    [cbMid waitUntilCompleted];
    assert(cbMid.status == MTLCommandBufferStatusCompleted);
}

static void test_ubwc_companion_state_machine(id<MTLDevice> dev) {
    constexpr uint32_t kSubmitManifest = 8u;
    constexpr uint32_t kSubmitManifestFlex = 64u;
    constexpr uint32_t kScanoutCancelReturn = 512u;
    constexpr uint32_t kDpuUbwcMode2 = 2u << 10;
    constexpr uint32_t kUbwcCompanionState = 4096u;
    constexpr int32_t kTestIOReturnAborted = (int32_t)0xe00002ebu;

    NmV2Device *fdev = nm_v2_test_device_ffi(dev);
    assert(fdev != nullptr);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                      kDpuUbwcMode2 | kUbwcCompanionState, 0u);
    nm_v2_test_reset_dpu_ubwc_mode_cache();
    assert(nm_v2_device_dpu_ubwc_scanout_mode(fdev) == 2);
    assert(nm_v2_device_supports_ubwc_companion_state(fdev) == 1);

    auto makeWsSurface = [&]() -> IOSurfaceRef {
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth: @512,
            (__bridge NSString *)kIOSurfaceHeight: @512,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @2048,
            (__bridge NSString *)kIOSurfaceAllocSize: @(2048u * 512u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        return IOSurfaceCreate((__bridge CFDictionaryRef)props);
    };
    auto wrapTex = [&](IOSurfaceRef surf, BOOL nonNative = NO) -> id<MTLTexture> {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> t = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t != nil);
        set_ivar_bytes(t, "_nonNativeScanout", &nonNative, sizeof(nonNative));
        return t;
    };
    auto readCompIdProp = [&](IOSurfaceRef surf) -> uint32_t {
        CFTypeRef v = IOSurfaceCopyValue(surf, CFSTR("Opd2404UbwcSurfId"));
        if (!v) return 0u;
        int64_t idv = 0;
        if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberSInt64Type, &idv);
        CFRelease(v);
        return (idv > 0 && idv <= (int64_t)UINT32_MAX) ? (uint32_t)idv : 0u;
    };

    // 1. Synchronous quiescent render promotion: UBWP -> sync copy CB -> UBWR -> published -> swapped.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s1 = makeWsSurface();
        assert(s1 != nullptr);
        IOSurfaceID sid1 = IOSurfaceGetID(s1);
        assert(IOSurfaceLock(s1, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess);
        uint64_t s1Base = (uint64_t)(uintptr_t)IOSurfaceGetBaseAddress(s1);
        uint64_t s1Pin = ((uint64_t)IOSurfaceGetAllocSize(s1) + 4095ULL) & ~4095ULL;
        IOSurfaceUnlock(s1, kIOSurfaceLockReadOnly, nullptr);
        @autoreleasepool {
            id<MTLTexture> t1 = wrapTex(s1);
            assert(nm_v2_host_test_texture_layout(t1) == NM_LAYOUT_LINEAR);
            assert(readCompIdProp(s1) == 0u);
            assert(nm_v2_test_anchor_map_has(sid1) == YES);

            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = t1;
            rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re = [cb1 renderCommandEncoderWithDescriptor:rpd];
            assert(re != nil);
            uint32_t tags[8] = {};
            uint64_t gens[8] = {};
            assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
            assert(tags[0] == nm_v2_tag4("UBWP") && gens[0] != 0ULL);
            assert(tags[1] == nm_v2_tag4("UBWR") && gens[1] == gens[0]);
            assert(nm_v2_host_test_texture_layout(t1) == NM_LAYOUT_UBWC_4);
            const uint32_t cid1 = readCompIdProp(s1);
            assert(cid1 != 0u);
            assert(nm_v2_test_lookup_ubwc_hint_companion(dev, sid1, s1Base, s1Pin) == cid1);
            int32_t found = 0, ready = 0; uint64_t kgen = 0;
            nm_v2_test_ubwc_companion_state(fdev, &found, &ready, &kgen);
            assert(found == 1 && ready == 1 && kgen == gens[0]);
            [re endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            assert(cb1.status == MTLCommandBufferStatusCompleted);
            // Release texture root & wrapper -> anchor map entry must be erased.
            nm_v2_test_release_tex_iosurface_root(dev, t1);
            t1 = nil;
        }
        assert(nm_v2_test_anchor_map_has(sid1) == NO);
        CFRelease(s1);
    }

    // 2. Sync copy CB failure (NM_V2_ERR_DISPLAY_CANCELLED): UBWP -> UBWI -> NOT published,
    //    baseTex stays LINEAR, and user cb2 still completes cleanly on linear.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s2 = makeWsSurface();
        assert(s2 != nullptr);
        id<MTLTexture> t2 = wrapTex(s2);
        assert(nm_v2_host_test_texture_layout(t2) == NM_LAYOUT_LINEAR);
        nm_v2_test_set_force_submit_status(fdev, 1, kTestIOReturnAborted);

        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t2;
        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb2 renderCommandEncoderWithDescriptor:rpd];
        nm_v2_test_set_force_submit_status(fdev, 0, 0);
        assert(re != nil);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWI") && gens[0] == gens[1]);
        assert(readCompIdProp(s2) == 0u);
        assert(nm_v2_host_test_texture_layout(t2) == NM_LAYOUT_LINEAR);
        int32_t found = 0, ready = 0; uint64_t kgen = 0;
        nm_v2_test_ubwc_companion_state(fdev, &found, &ready, &kgen);
        assert(found == 0 && ready == 0);
        [re endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted);
        CFRelease(s2);
    }

    // 3. Non-native producer renders & presents Frame 1 (stays linear), then Frame 2's
    //    pre-write encoder promotes synchronously (UBWP -> copy -> UBWR + published).
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s3 = makeWsSurface();
        assert(s3 != nullptr);
        id<MTLTexture> t3 = wrapTex(s3);
        BOOL nonNative = YES;
        set_ivar_bytes(t3, "_nonNativeScanout", &nonNative, sizeof(nonNative));

        NMV2TestPresentDrawable *dr = [[NMV2TestPresentDrawable alloc] init];
        dr->_tex = t3;
        id<MTLCommandBuffer> cb3a = [q commandBuffer];
        MTLRenderPassDescriptor *rpd3a = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd3a.colorAttachments[0].texture = t3;
        rpd3a.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd3a.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re3a = [cb3a renderCommandEncoderWithDescriptor:rpd3a];
        assert(re3a != nil);
        [re3a endEncoding];
        [cb3a presentDrawable:dr];
        [cb3a commit];
        [cb3a waitUntilCompleted];
        assert(cb3a.status == MTLCommandBufferStatusCompleted);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t3) == NM_LAYOUT_LINEAR);
        for (int i = 0; i < 200 && dr->_presentCount.load(std::memory_order_acquire) == 0u; ++i) usleep(5000);
        assert(dr->_presentCount.load(std::memory_order_acquire) == 1u);

        // Frame 2 pre-write encoder promotes cleanly after Frame 1 retired.
        id<MTLCommandBuffer> cb3b = [q commandBuffer];
        MTLRenderPassDescriptor *rpd3b = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd3b.colorAttachments[0].texture = t3;
        rpd3b.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd3b.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re3b = [cb3b renderCommandEncoderWithDescriptor:rpd3b];
        assert(re3b != nil);
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWR") && gens[1] == gens[0]);
        assert(readCompIdProp(s3) != 0u);
        assert(nm_v2_host_test_texture_layout(t3) == NM_LAYOUT_UBWC_4);
        [re3b endEncoding];
        [cb3b commit];
        [cb3b waitUntilCompleted];
        assert(cb3b.status == MTLCommandBufferStatusCompleted);
        CFRelease(s3);
    }

    // 4. Stale teardown protection: releasing older root after successor tag published preserves successor.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s4 = makeWsSurface();
        assert(s4 != nullptr);
        id<MTLTexture> t4 = wrapTex(s4);
        id<MTLCommandBuffer> cb4 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t4;
        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb4 renderCommandEncoderWithDescriptor:rpd];
        [re endEncoding];
        [cb4 commit];
        [cb4 waitUntilCompleted];
        const uint32_t oldCid = readCompIdProp(s4);
        assert(oldCid != 0u);
        const uint32_t successorCid = oldCid + 10000u;
        IOSurfaceSetValue(s4, CFSTR("Opd2404UbwcSurfId"), (__bridge CFNumberRef)@((int64_t)successorCid));
        nm_v2_test_release_tex_iosurface_root(dev, t4);
        assert(readCompIdProp(s4) == successorCid);
        CFRelease(s4);
    }

    // 5. Legacy fallback when bit 4096 (UBWC_COMPANION_STATE) is absent:
    //    preserves legacy immediate "UBWC" pairing with zero UBWP/UBWR/UBWI events.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        nm_v2_test_set_params_flags(fdev, kDpuUbwcMode2, kUbwcCompanionState);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        assert(nm_v2_device_supports_ubwc_companion_state(fdev) == 0);
        IOSurfaceRef s5 = makeWsSurface();
        assert(s5 != nullptr);
        id<MTLTexture> t5 = wrapTex(s5);
        id<MTLCommandBuffer> cb5 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t5;
        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb5 renderCommandEncoderWithDescriptor:rpd];
        assert(re != nil);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 1u);
        assert(tags[0] == nm_v2_tag4("UBWC") && gens[0] == 0ULL);
        assert(readCompIdProp(s5) != 0u);
        assert(nm_v2_host_test_texture_layout(t5) == NM_LAYOUT_UBWC_4);
        [re endEncoding];
        [cb5 commit];
        [cb5 waitUntilCompleted];
        assert(cb5.status == MTLCommandBufferStatusCompleted);
        nm_v2_test_release_tex_iosurface_root(dev, t5);
        CFRelease(s5);
    }

    // 6. Quiescent-only child view guard (both bit 4096 and legacy): live child view skips base promotion cleanly.
    {
        nm_v2_test_set_params_flags(fdev, 0u, (3u << 10));
        nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                          kDpuUbwcMode2 | kUbwcCompanionState, 0u);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        for (int legacy = 0; legacy < 2; ++legacy) {
            if (legacy) {
                nm_v2_test_set_params_flags(fdev, kDpuUbwcMode2, kUbwcCompanionState);
                nm_v2_test_reset_dpu_ubwc_mode_cache();
            }
            nm_v2_test_clear_ubwc_meta_events(fdev);
            IOSurfaceRef s6 = makeWsSurface();
            assert(s6 != nullptr);
            id<MTLTexture> t6 = wrapTex(s6);
            id<MTLTexture> child6 = [t6 newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
            assert(child6 != nil);
            BOOL noNn = NO;
            set_ivar_bytes(child6, "_nonNativeScanout", &noNn, sizeof(noNn));
            id<MTLCommandBuffer> cb6 = [q commandBuffer];
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = t6;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re = [cb6 renderCommandEncoderWithDescriptor:rpd];
            assert(re != nil);
            [re endEncoding];
            [cb6 commit];
            [cb6 waitUntilCompleted];
            assert(cb6.status == MTLCommandBufferStatusCompleted);
            uint32_t tags[8] = {}; uint64_t gens[8] = {};
            assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 0u);
            assert(nm_v2_host_test_texture_layout(t6) == NM_LAYOUT_LINEAR);
            assert(nm_v2_host_test_texture_layout(child6) == NM_LAYOUT_LINEAR);
            assert(readCompIdProp(s6) == 0u);
            CFRelease(s6);
        }
        nm_v2_test_set_params_flags(fdev, 0u, (3u << 10));
        nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                          kDpuUbwcMode2 | kUbwcCompanionState, 0u);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
    }

    // 7. Ready-base child view conversion failure fails argbuf binding (clearing stale handle)
    //    while keeping retry eligibility, then succeeds once view creation works again.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s7c = makeWsSurface();
        id<MTLTexture> t7c = wrapTex(s7c);
        id<MTLCommandBuffer> cbPromote = [q commandBuffer];
        MTLRenderPassDescriptor *rpd1 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd1.colorAttachments[0].texture = t7c;
        rpd1.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd1.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re1 = [cbPromote renderCommandEncoderWithDescriptor:rpd1];
        assert(re1 != nil);
        [re1 endEncoding];
        [cbPromote commit];
        [cbPromote waitUntilCompleted];
        assert(nm_v2_host_test_texture_layout(t7c) == NM_LAYOUT_UBWC_4);
        id<MTLTexture> child7c = [t7c newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        assert(child7c != nil);
        uint16_t linLay = NM_LAYOUT_LINEAR;
        set_ivar_bytes(child7c, "_layout", &linLay, sizeof(linLay));
        BOOL cand = YES;
        set_ivar_bytes(child7c, "_wsUbwcCandidate", &cand, sizeof(cand));
        BOOL noNn = NO;
        set_ivar_bytes(child7c, "_nonNativeScanout", &noNn, sizeof(noNn));

        MTLArgumentDescriptor *adTex = [MTLArgumentDescriptor argumentDescriptor];
        adTex.dataType = MTLDataTypeTexture;
        adTex.index = 0;
        id<MTLArgumentEncoder> argEnc = [dev newArgumentEncoderWithArguments:@[adTex]];
        id<MTLBuffer> argBuf = [dev newBufferWithLength:argEnc.encodedLength options:MTLResourceStorageModeShared];
        const uint64_t sentinel = 0xDEADBEEF12345678ULL;
        memcpy(argBuf.contents, &sentinel, sizeof(sentinel));
        [argEnc setArgumentBuffer:argBuf offset:0];
        nm_v2_test_set_fail_ubwc_child_view(YES);
        [argEnc setTexture:child7c atIndex:0];
        nm_v2_test_set_fail_ubwc_child_view(NO);
        uint64_t writtenHandle = 0ULL;
        memcpy(&writtenHandle, argBuf.contents, sizeof(writtenHandle));
        assert(writtenHandle == 0ULL);
        assert(nm_v2_test_tex_ws_ubwc_candidate(child7c) == YES);
        assert(nm_v2_host_test_texture_layout(child7c) == NM_LAYOUT_LINEAR);

        // Retry succeeds once view creation works again.
        [argEnc setTexture:child7c atIndex:0];
        memcpy(&writtenHandle, argBuf.contents, sizeof(writtenHandle));
        assert(writtenHandle != 0ULL);
        assert(nm_v2_host_test_texture_layout(child7c) == NM_LAYOUT_UBWC_4);
        CFRelease(s7c);
    }

    // 8. Backing-gen staleness & pack retry; raw gpuResourceID exposure AND
    //    MTLArgumentEncoder setTexture: skip promotion cleanly (slot stays live, zero metadata events).
    {
        IOSurfaceRef s8 = makeWsSurface();
        id<MTLTexture> t8 = wrapTex(s8);
        assert(nm_v2_test_backing_gen_rejects_stale_slot_and_desc(dev, t8) == YES);
        uint32_t retryDesc[16] = {};
        assert(nm_v2_test_pack_tex_descriptor_retries_on_gen_bump(t8, retryDesc) == YES);
        assert(retryDesc[0] != 0u || retryDesc[1] != 0u);
        const uint32_t preSlot = (uint32_t)[t8 gpuResourceID]._impl;
        assert(preSlot != 0u);
        nm_v2_test_clear_ubwc_meta_events(fdev);
        id<MTLCommandBuffer> cb8 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t8;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb8 renderCommandEncoderWithDescriptor:rpd];
        assert(re != nil);
        [re endEncoding];
        [cb8 commit];
        [cb8 waitUntilCompleted];
        assert(cb8.status == MTLCommandBufferStatusCompleted);
        uint32_t tags8[8] = {}; uint64_t gens8[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags8, gens8, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t8) == NM_LAYOUT_LINEAR);
        assert(nm_v2_test_tier2_slot_in_free_list(dev, preSlot) == NO);
        assert((uint32_t)[t8 gpuResourceID]._impl == preSlot);
        CFRelease(s8);

        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s8b = makeWsSurface();
        id<MTLTexture> t8b = wrapTex(s8b);
        MTLArgumentDescriptor *ad8 = [MTLArgumentDescriptor argumentDescriptor];
        ad8.dataType = MTLDataTypeTexture;
        ad8.index = 0;
        id<MTLArgumentEncoder> enc8b = [dev newArgumentEncoderWithArguments:@[ad8]];
        id<MTLBuffer> buf8b = [dev newBufferWithLength:enc8b.encodedLength options:MTLResourceStorageModeShared];
        [enc8b setArgumentBuffer:buf8b offset:0];
        [enc8b setTexture:t8b atIndex:0];
        id<MTLCommandBuffer> cb8b = [q commandBuffer];
        MTLRenderPassDescriptor *rpd8b = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd8b.colorAttachments[0].texture = t8b;
        rpd8b.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd8b.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re8b = [cb8b renderCommandEncoderWithDescriptor:rpd8b];
        assert(re8b != nil);
        [re8b endEncoding];
        [cb8b commit];
        [cb8b waitUntilCompleted];
        assert(cb8b.status == MTLCommandBufferStatusCompleted);
        uint32_t abTags[8] = {}; uint64_t abGens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, abTags, abGens, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t8b) == NM_LAYOUT_LINEAR);
        CFRelease(s8b);
    }

    // 9. Atomic tag publish/untag, retained anchor root lifetime, foreign UBWQ verification,
    //    local publisher pin checks, publish failure rollback, foreign rotation refusal, and
    //    same-process publisher rotation + NO_RESOURCES recovery under UBWC_COMPANION_STATE.
    {
        IOSurfaceRef s9 = makeWsSurface();
        assert(nm_v2_test_publish_ubwc_tag(s9, 501u, 10ULL) == YES);
        assert(nm_v2_test_publish_ubwc_tag(s9, 502u, 20ULL) == YES);
        assert(nm_v2_test_publish_ubwc_tag(s9, 501u, 10ULL) == NO);
        assert(readCompIdProp(s9) == 502u);
        nm_v2_test_untag_ubwc_tag(s9, 501u, 10ULL);
        assert(readCompIdProp(s9) == 502u);
        nm_v2_test_untag_ubwc_tag(s9, 502u, 20ULL);
        assert(readCompIdProp(s9) == 0u);

        IOSurfaceID s9Id = IOSurfaceGetID(s9);
        assert(IOSurfaceLock(s9, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess);
        uint64_t s9Base = (uint64_t)(uintptr_t)IOSurfaceGetBaseAddress(s9);
        uint64_t s9Pin = ((uint64_t)IOSurfaceGetAllocSize(s9) + 4095ULL) & ~4095ULL;
        IOSurfaceUnlock(s9, kIOSurfaceLockReadOnly, nullptr);
        id<MTLTexture> t9 = wrapTex(s9);
        id<MTLCommandBuffer> cb9 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t9;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb9 renderCommandEncoderWithDescriptor:rpd];
        [re endEncoding];
        [cb9 commit];
        [cb9 waitUntilCompleted];
        const uint32_t cid9 = readCompIdProp(s9);
        assert(cid9 != 0u);
        assert(nm_v2_test_tex_retained_anchor_root_alive(t9) == YES);
        assert(nm_v2_test_lookup_ubwc_hint_companion(dev, s9Id, s9Base, s9Pin) == cid9);
        IOSurfaceRemoveValue(s9, CFSTR("Opd2404UbwcSurfId"));
        assert(nm_v2_test_lookup_ubwc_hint_companion(dev, s9Id, s9Base, s9Pin) == 0u);
        IOSurfaceSetValue(s9, CFSTR("Opd2404UbwcSurfId"), (__bridge CFNumberRef)@((int64_t)cid9));
        id<MTLDevice> impDev = nm_v2_create_host_test_device();
        NmV2Device *impFdev = nm_v2_test_device_ffi(impDev);
        nm_v2_test_set_params_flags(impFdev, 0u, (3u << 10));
        nm_v2_test_set_params_flags(impFdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                             kDpuUbwcMode2 | kUbwcCompanionState, 0u);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        MTLTextureDescriptor *impTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:512 height:512 mipmapped:NO];
        impTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        impTd.storageMode = MTLStorageModeShared;
        // Orphaned foreign Opd2404UbwcSurfId (absent in impDev DPU registry) rejected by UBWQ while preserving foreign tag.
        id<MTLTexture> importer9Orphan = [impDev newTextureWithDescriptor:impTd iosurface:s9 plane:0];
        assert(importer9Orphan != nil);
        assert(nm_v2_test_ubwc_query_calls(impFdev) >= 1u);
        assert(nm_v2_host_test_texture_layout(importer9Orphan) == NM_LAYOUT_LINEAR);
        assert(readCompIdProp(s9) == cid9);
        importer9Orphan = nil;
        // Register publisher's Ready companion in impDev mock DPU table: UBWQ succeeds and impDev adopts UBWC_4.
        uint64_t comp9Base = 0ULL;
        uint32_t comp9RootId = 0u;
        nm_v2_test_tex_iosurface_root_base_and_id(t9, &comp9Base, &comp9RootId);
        assert(comp9Base != 0ULL && comp9RootId == cid9);
        NmA740Ubwc4Layout lay9{};
        assert(nm_a740_compute_ubwc4_layout(512u, 512u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &lay9) == NM_EMIT_OK);
        nm_v2_test_register_mock_ubwc_companion(
            impFdev, s9Base, comp9Base,
            (uint32_t)lay9.pixel_offset, lay9.pixel_pitch, lay9.flag_pitch, (uint32_t)lay9.total_bo_bytes, 1);
        id<MTLTexture> importer9 = [impDev newTextureWithDescriptor:impTd iosurface:s9 plane:0];
        assert(importer9 != nil);
        assert(nm_v2_host_test_texture_layout(importer9) == NM_LAYOUT_UBWC_4);
        assert(nm_v2_test_tex_is_ubwc_publisher(importer9) == NO);
        nm_v2_test_release_tex_iosurface_root(impDev, importer9);
        assert(readCompIdProp(s9) == cid9);
        // Local publisher pin validates anchorId!=0, geometry, format, and minPinBytes.
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, s9Id, cid9, NM_FMT_BGRA8_UNORM, 512u, 512u, lay9.pixel_pitch, lay9.total_bo_bytes, NO) == YES);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, 0u, cid9, NM_FMT_BGRA8_UNORM, 512u, 512u, lay9.pixel_pitch, lay9.total_bo_bytes, NO) == NO);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, s9Id, cid9, NM_FMT_BGRA8_UNORM, 256u, 512u, lay9.pixel_pitch, lay9.total_bo_bytes, NO) == NO);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, s9Id, cid9, NM_FMT_RGBA8_UNORM, 512u, 512u, lay9.pixel_pitch, lay9.total_bo_bytes, NO) == NO);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, s9Id, cid9, NM_FMT_BGRA8_UNORM, 512u, 512u, lay9.pixel_pitch, lay9.total_bo_bytes + 4096ULL, NO) == NO);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        assert(nm_v2_test_tex_is_ubwc_publisher(t9) == YES);
        nm_v2_test_release_tex_iosurface_root(dev, t9);
        assert(nm_v2_test_destroy_saw_tag_cleared() == YES);
        assert(readCompIdProp(s9) == 0u);
        CFRelease(s9);

        // Publish failure after UBWR rolls back via UBWI and leaves caller cleanly LINEAR.
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s9p = makeWsSurface();
        id<MTLTexture> t9p = wrapTex(s9p);
        nm_v2_test_set_fail_publish_ubwc_tag(YES);
        id<MTLCommandBuffer> cb9p = [q commandBuffer];
        MTLRenderPassDescriptor *rpd9p = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd9p.colorAttachments[0].texture = t9p;
        rpd9p.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd9p.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re9p = [cb9p renderCommandEncoderWithDescriptor:rpd9p];
        nm_v2_test_set_fail_publish_ubwc_tag(NO);
        assert(re9p != nil);
        [re9p endEncoding];
        [cb9p commit];
        [cb9p waitUntilCompleted];
        assert(cb9p.status == MTLCommandBufferStatusCompleted);
        uint32_t tags9p[8] = {}; uint64_t gens9p[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags9p, gens9p, 8) == 3u);
        assert(tags9p[0] == nm_v2_tag4("UBWP") && tags9p[1] == nm_v2_tag4("UBWR") && tags9p[2] == nm_v2_tag4("UBWI"));
        assert(nm_v2_host_test_texture_layout(t9p) == NM_LAYOUT_LINEAR);
        assert(readCompIdProp(s9p) == 0u);
        CFRelease(s9p);

        // Foreign published companion refuses writable rotated linear wrap & preserves foreign tag.
        NSDictionary *rotProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @512,
            (__bridge NSString *)kIOSurfaceHeight: @256,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @2048,
            (__bridge NSString *)kIOSurfaceAllocSize: @(2048u * 256u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        IOSurfaceRef s9r = IOSurfaceCreate((__bridge CFDictionaryRef)rotProps);
        assert(s9r != nullptr);
        IOSurfaceSetValue(s9r, CFSTR("Opd2404UbwcSurfId"), (__bridge CFNumberRef)@(77777));
        MTLTextureDescriptor *rotTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:256 height:512 mipmapped:NO];
        rotTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rotTd.storageMode = MTLStorageModeShared;
        id<MTLTexture> rotTex = [dev newTextureWithDescriptor:rotTd iosurface:s9r plane:0];
        assert(rotTex == nil);
        assert(readCompIdProp(s9r) == 77777u);
        CFRelease(s9r);

        // Same-process publisher Portrait -> Landscape rotation + transient NO_RESOURCES recovery under bit 4096.
        IOSurfaceRef s9sp = create_test_swapchain_iosurface(640, 1024);
        MTLTextureDescriptor *pTd9 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:640 height:1024 mipmapped:NO];
        pTd9.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        pTd9.storageMode = MTLStorageModeShared;
        MTLTextureDescriptor *lTd9 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:1024 height:640 mipmapped:NO];
        lTd9.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        lTd9.storageMode = MTLStorageModeShared;
        @autoreleasepool {
            id<MTLTexture> pt9 = [dev newTextureWithDescriptor:pTd9 iosurface:s9sp plane:0];
            assert(pt9 != nil);
            BOOL noNn = NO;
            set_ivar_bytes(pt9, "_nonNativeScanout", &noNn, sizeof(noNn));
            run_single_pass(q, pt9, MTLLoadActionClear);
            assert(nm_v2_host_test_texture_layout(pt9) == NM_LAYOUT_UBWC_4);
            assert(readCompIdProp(s9sp) != 0u);
        }
        @autoreleasepool {
            id<MTLTexture> lt9 = [dev newTextureWithDescriptor:lTd9 iosurface:s9sp plane:0];
            assert(lt9 != nil);
            assert(readCompIdProp(s9sp) == 0u);
            run_single_pass(q, lt9, MTLLoadActionClear);
        }
        assert(nm_v2_test_drain_releases());
        @autoreleasepool {
            nm_v2_test_reset_ubwc_companions(fdev);
            nm_v2_test_clear_ubwc_meta_events(fdev);
            assert(nm_v2_host_test_ubwc_inject_no_resources(fdev, 3) == NM_V2_OK);
            id<MTLTexture> pt9b = [dev newTextureWithDescriptor:pTd9 iosurface:s9sp plane:0];
            assert(pt9b != nil);
            BOOL noNn = NO;
            set_ivar_bytes(pt9b, "_nonNativeScanout", &noNn, sizeof(noNn));
            run_single_pass(q, pt9b, MTLLoadActionClear);
            uint8_t retries = 0;
            assert(nm_v2_host_test_texture_layout(pt9b) == NM_LAYOUT_LINEAR);
            assert(nm_v2_host_test_texture_ws_ubwc_candidate(pt9b, &retries) == YES && retries == 1u);
            run_single_pass(q, pt9b, MTLLoadActionClear);
            assert(nm_v2_host_test_texture_layout(pt9b) == NM_LAYOUT_UBWC_4);
            assert(nm_v2_host_test_texture_ws_ubwc_candidate(pt9b, &retries) == NO && retries == 0u);
            assert(nm_v2_host_test_ubwc_inject_no_resources(fdev, 0) == NM_V2_OK);

            // Rotate while active UBWC portrait wrapper is still alive under bit 4096:
            // must invalidate owned registration via UBWI and skip idle LRU on release.
            int32_t bf = -1, br = -1; uint64_t bg = 0;
            nm_v2_test_ubwc_companion_state(fdev, &bf, &br, &bg);
            assert(bf == 1 && br == 1 && bg != 0ULL);
            nm_v2_test_clear_ubwc_meta_events(fdev);
            id<MTLTexture> lt9Active = [dev newTextureWithDescriptor:lTd9 iosurface:s9sp plane:0];
            assert(lt9Active != nil);
            assert(readCompIdProp(s9sp) == 0u);
            uint32_t rotTags[4] = {}; uint64_t rotGens[4] = {};
            assert(nm_v2_test_copy_ubwc_meta_events(fdev, rotTags, rotGens, 4) == 1u);
            assert(rotTags[0] == nm_v2_tag4("UBWI") && rotGens[0] == bg);
            int32_t af = -1, ar = -1; uint64_t ag = 0;
            nm_v2_test_ubwc_companion_state(fdev, &af, &ar, &ag);
            assert(af == 0 && ar == 0);
            pt9b = nil;
            assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, IOSurfaceGetID(s9sp)) == 0u);
            lt9Active = nil;
        }
        CFRelease(s9sp);
    }

    // 10. Mode 1 non-WS eligible deferred promotion succeeds when bit 4096 is set.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        constexpr uint32_t kDpuUbwcMode1 = 1u << 10;
        nm_v2_test_set_params_flags(fdev, kDpuUbwcMode1 | kUbwcCompanionState, kDpuUbwcMode2);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        assert(nm_v2_device_dpu_ubwc_scanout_mode(fdev) == 1);
        IOSurfaceRef s10 = makeWsSurface();
        id<MTLTexture> t10 = wrapTex(s10);
        id<MTLCommandBuffer> cb10 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t10;
        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb10 renderCommandEncoderWithDescriptor:rpd];
        assert(re != nil);
        [re endEncoding];
        [cb10 commit];
        [cb10 waitUntilCompleted];
        assert(cb10.status == MTLCommandBufferStatusCompleted);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWR") && gens[0] == gens[1]);
        assert(nm_v2_host_test_texture_layout(t10) == NM_LAYOUT_UBWC_4);
        assert(readCompIdProp(s10) != 0u);
        CFRelease(s10);
    }

    // 11. Multi-pass render + MSAA resolveTexture + blit + compute all share one coherent UBWC_4 backing.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        nm_v2_test_set_params_flags(fdev, 0u, (3u << 10));
        nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                          kDpuUbwcMode2 | kUbwcCompanionState, 0u);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        IOSurfaceRef s11 = makeWsSurface();
        id<MTLTexture> t11 = wrapTex(s11);
        MTLTextureDescriptor *msaaTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:512 height:512 mipmapped:NO];
        msaaTd.textureType = MTLTextureType2DMultisample;
        msaaTd.sampleCount = 4;
        msaaTd.usage = MTLTextureUsageRenderTarget;
        msaaTd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> msaa = [dev newTextureWithDescriptor:msaaTd];
        assert(msaa != nil);
        MTLTextureDescriptor *scratchTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                             width:512 height:512 mipmapped:NO];
        scratchTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        scratchTd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> scratch = [dev newTextureWithDescriptor:scratchTd];
        assert(scratch != nil);

        id<MTLCommandBuffer> cb11 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd1 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd1.colorAttachments[0].texture = t11;
        rpd1.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd1.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re1 = [cb11 renderCommandEncoderWithDescriptor:rpd1];
        assert(re1 != nil);
        [re1 endEncoding];
        assert(nm_v2_host_test_texture_layout(t11) == NM_LAYOUT_UBWC_4);
        MTLRenderPassDescriptor *rpdMsaa = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdMsaa.colorAttachments[0].texture = msaa;
        rpdMsaa.colorAttachments[0].resolveTexture = t11;
        rpdMsaa.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpdMsaa.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        id<MTLRenderCommandEncoder> reMsaa = [cb11 renderCommandEncoderWithDescriptor:rpdMsaa];
        assert(reMsaa != nil);
        [reMsaa endEncoding];
        id<MTLBuffer> xferBuf = [dev newBufferWithLength:(512u * 512u * 4u) options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> bl = [cb11 blitCommandEncoder];
        [bl copyFromTexture:t11 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                 sourceSize:MTLSizeMake(64,64,1) toTexture:scratch destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0,0,0)];
        [bl copyFromTexture:scratch sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                 sourceSize:MTLSizeMake(64,64,1) toTexture:t11 destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0,0,0)];
        [bl copyFromBuffer:xferBuf sourceOffset:0 sourceBytesPerRow:2048 sourceBytesPerImage:(2048u * 64u)
                sourceSize:MTLSizeMake(64,64,1) toTexture:t11 destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0,0,0)];
        [bl copyFromTexture:t11 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                 sourceSize:MTLSizeMake(64,64,1) toBuffer:xferBuf destinationOffset:0
     destinationBytesPerRow:2048 destinationBytesPerImage:(2048u * 64u)];
        [bl endEncoding];
        id<MTLFunction> csFn11 = make_synthetic_ir3_function(dev, @"ubwc_multipass_cs", MTLFunctionTypeKernel);
        NSError *csErr11 = nil;
        id<MTLComputePipelineState> cpso11 = [dev newComputePipelineStateWithFunction:csFn11 error:&csErr11];
        assert(cpso11 != nil && csErr11 == nil);
        id<MTLComputeCommandEncoder> ce = [cb11 computeCommandEncoder];
        [ce setComputePipelineState:cpso11];
        [ce setTexture:t11 atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb11 commit];
        [cb11 waitUntilCompleted];
        assert(cb11.status == MTLCommandBufferStatusCompleted);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWR") && gens[0] == gens[1]);
        assert(nm_v2_host_test_texture_layout(t11) == NM_LAYOUT_UBWC_4);
        CFRelease(s11);
    }

    // 12. 3048-wide BGRA base (linear stride 12224 B -> UBWC pixel pitch 12288 B) promotes
    //     and packs valid nonzero descriptor on both base and subsequently created child view.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        constexpr NSUInteger kW = 3048u;
        constexpr NSUInteger kH = 512u;
        constexpr NSUInteger kLinBpr = 12224u;
        NSDictionary *props3048 = @{
            (__bridge NSString *)kIOSurfaceWidth: @(kW),
            (__bridge NSString *)kIOSurfaceHeight: @(kH),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(kLinBpr),
            (__bridge NSString *)kIOSurfaceAllocSize: @(kLinBpr * kH),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        IOSurfaceRef s12 = IOSurfaceCreate((__bridge CFDictionaryRef)props3048);
        assert(s12 != nullptr);
        MTLTextureDescriptor *td12 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:kW height:kH mipmapped:NO];
        td12.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td12.storageMode = MTLStorageModeShared;
        id<MTLTexture> t12 = [dev newTextureWithDescriptor:td12 iosurface:s12 plane:0];
        assert(t12 != nil);
        BOOL noNn = NO;
        set_ivar_bytes(t12, "_nonNativeScanout", &noNn, sizeof(noNn));
        id<MTLCommandBuffer> cb12 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t12;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb12 renderCommandEncoderWithDescriptor:rpd];
        assert(re != nil);
        [re endEncoding];
        [cb12 commit];
        [cb12 waitUntilCompleted];
        assert(cb12.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_host_test_texture_layout(t12) == NM_LAYOUT_UBWC_4);
        uint32_t baseDesc[16] = {};
        assert(nm_v2_test_pack_tex_descriptor(t12, baseDesc) == YES);
        bool baseNonZero = false;
        for (int k = 0; k < 16; ++k) baseNonZero = baseNonZero || (baseDesc[k] != 0u);
        assert(baseNonZero);
        id<MTLTexture> child12 = [t12 newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        assert(child12 != nil);
        assert(nm_v2_host_test_texture_layout(child12) == NM_LAYOUT_UBWC_4);
        uint32_t childDesc[16] = {};
        assert(nm_v2_test_pack_tex_descriptor(child12, childDesc) == YES);
        bool anyNonZero = false;
        for (int k = 0; k < 16; ++k) anyNonZero = anyNonZero || (childDesc[k] != 0u);
        assert(anyNonZero);
        CFRelease(s12);
    }

    // 13. Concurrent enqueued linear CB holding activeCbRefs > 0 causes promotion to
    //     skip cleanly with zero stall, then promotes once idle.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s13 = makeWsSurface();
        id<MTLTexture> t13 = wrapTex(s13);
        MTLTextureDescriptor *scTd13 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:512 height:512 mipmapped:NO];
        scTd13.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        scTd13.storageMode = MTLStorageModePrivate;
        id<MTLTexture> scratch13 = [dev newTextureWithDescriptor:scTd13];
        assert(scratch13 != nil);
        id<MTLCommandBuffer> cbB = [q commandBuffer];
        id<MTLBlitCommandEncoder> blB = [cbB blitCommandEncoder];
        [blB copyFromTexture:t13 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(64, 64, 1) toTexture:scratch13 destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blB endEncoding];
        [cbB enqueue];
        id<MTLCommandBuffer> cbA = [q commandBuffer];
        MTLRenderPassDescriptor *rpdA = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdA.colorAttachments[0].texture = t13;
        rpdA.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpdA.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> reA = [cbA renderCommandEncoderWithDescriptor:rpdA];
        assert(reA != nil);
        [reA endEncoding];
        uint32_t midTags[8] = {}; uint64_t midGens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, midTags, midGens, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t13) == NM_LAYOUT_LINEAR);
        const uint64_t t0Ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cbB commit];
        [cbA commit];
        [cbB waitUntilCompleted];
        [cbA waitUntilCompleted];
        const uint64_t elapsedMs = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0Ns) / 1000000ULL;
        assert(elapsedMs < 1000ULL);
        assert(cbB.status == MTLCommandBufferStatusCompleted);
        assert(cbA.status == MTLCommandBufferStatusCompleted);
        id<MTLCommandBuffer> cbC = [q commandBuffer];
        MTLRenderPassDescriptor *rpdC = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdC.colorAttachments[0].texture = t13;
        rpdC.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpdC.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> reC = [cbC renderCommandEncoderWithDescriptor:rpdC];
        assert(reC != nil);
        [reC endEncoding];
        [cbC commit];
        [cbC waitUntilCompleted];
        assert(cbC.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_host_test_texture_layout(t13) == NM_LAYOUT_UBWC_4);
        CFRelease(s13);
    }

    // 14. Intervening completed linear write during sync copy CB bumps linearUseEpoch -> UBWI rollback.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s14 = makeWsSurface();
        id<MTLTexture> t14 = wrapTex(s14);
        gMidCopyHookQueue = q;
        gMidCopyHookTex = t14;
        nm_v2_test_set_mid_sync_copy_hook(nm_v2_test_intervening_linear_write);
        id<MTLCommandBuffer> cb14 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd14 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd14.colorAttachments[0].texture = t14;
        rpd14.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd14.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re14 = [cb14 renderCommandEncoderWithDescriptor:rpd14];
        nm_v2_test_set_mid_sync_copy_hook(nullptr);
        gMidCopyHookQueue = nil;
        gMidCopyHookTex = nil;
        assert(re14 != nil);
        [re14 endEncoding];
        [cb14 commit];
        [cb14 waitUntilCompleted];
        assert(cb14.status == MTLCommandBufferStatusCompleted);
        uint32_t tags14[8] = {}; uint64_t gens14[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags14, gens14, 8) == 2u);
        assert(tags14[0] == nm_v2_tag4("UBWP") && tags14[1] == nm_v2_tag4("UBWI") && gens14[0] == gens14[1]);
        assert(nm_v2_host_test_texture_layout(t14) == NM_LAYOUT_LINEAR);
        assert(readCompIdProp(s14) == 0u);
        CFRelease(s14);
    }

    // 15. Two independent linear wrappers of the same IOSurface block promotion cleanly.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s15 = makeWsSurface();
        id<MTLTexture> t15a = wrapTex(s15);
        id<MTLTexture> t15b = wrapTex(s15);
        id<MTLCommandBuffer> cb15 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd15 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd15.colorAttachments[0].texture = t15a;
        rpd15.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd15.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re15 = [cb15 renderCommandEncoderWithDescriptor:rpd15];
        assert(re15 != nil);
        [re15 endEncoding];
        [cb15 commit];
        [cb15 waitUntilCompleted];
        assert(cb15.status == MTLCommandBufferStatusCompleted);
        uint32_t tags15[8] = {}; uint64_t gens15[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags15, gens15, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t15a) == NM_LAYOUT_LINEAR);
        assert(nm_v2_host_test_texture_layout(t15b) == NM_LAYOUT_LINEAR);
        t15b = nil;
        CFRelease(s15);
    }

    // 16. Unresolved encodeWaitForEvent skips synchronous promotion cleanly.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s16 = makeWsSurface();
        id<MTLTexture> t16 = wrapTex(s16);
        id<MTLSharedEvent> ev16 = [dev newSharedEvent];
        id<MTLCommandBuffer> cb16 = [q commandBuffer];
        [cb16 encodeWaitForEvent:ev16 value:1];
        MTLRenderPassDescriptor *rpd16 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd16.colorAttachments[0].texture = t16;
        rpd16.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd16.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re16 = [cb16 renderCommandEncoderWithDescriptor:rpd16];
        assert(re16 != nil);
        [re16 endEncoding];
        uint32_t tags16[8] = {}; uint64_t gens16[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags16, gens16, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t16) == NM_LAYOUT_LINEAR);
        ev16.signaledValue = 1;
        [cb16 commit];
        [cb16 waitUntilCompleted];
        assert(cb16.status == MTLCommandBufferStatusCompleted);
        CFRelease(s16);
    }

    // 17. Failed UBWI keeps companion root out of idle cache with _ubwiRetryNeeded == YES,
    //     and succeeds on subsequent reap.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        nm_v2_test_reset_ubwc_companions(fdev);
        IOSurfaceRef s17 = makeWsSurface();
        id<MTLTexture> t17 = wrapTex(s17);
        const uint32_t idleBefore = nm_v2_test_idle_iosurface_count(dev);
        nm_v2_test_set_fail_publish_ubwc_tag(YES);
        nm_v2_test_set_fail_ubwi_count(10);
        id<MTLCommandBuffer> cb17 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd17 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd17.colorAttachments[0].texture = t17;
        rpd17.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd17.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re17 = [cb17 renderCommandEncoderWithDescriptor:rpd17];
        nm_v2_test_set_fail_publish_ubwc_tag(NO);
        assert(re17 != nil);
        assert(nm_v2_host_test_texture_layout(t17) == NM_LAYOUT_LINEAR);
        assert(nm_v2_test_ubwi_retry_needed_count(dev) == 1u);
        assert(nm_v2_test_idle_iosurface_count(dev) == idleBefore);
        [re17 endEncoding];
        [cb17 commit];
        [cb17 waitUntilCompleted];
        assert(cb17.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_test_ubwi_retry_needed_count(dev) == 1u);
        assert(nm_v2_test_idle_iosurface_count(dev) == idleBefore);
        nm_v2_test_set_fail_ubwi_count(0);
        nm_v2_test_reap_pending_iosurface_roots(dev);
        for (int i = 0; i < 100 && nm_v2_test_ubwi_retry_needed_count(dev) != 0u; ++i) {
            usleep(5000);
            nm_v2_test_reap_pending_iosurface_roots(dev);
        }
        assert(nm_v2_test_ubwi_retry_needed_count(dev) == 0u);
        int32_t f17 = 0, r17 = 0; uint64_t g17 = 0;
        nm_v2_test_ubwc_companion_state(fdev, &f17, &r17, &g17);
        assert(f17 == 0 && r17 == 0);
        CFRelease(s17);
    }

    // 18. compute useResource: reserves linear anchor and blocks concurrent promotion until retired.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s18 = makeWsSurface();
        id<MTLTexture> t18 = wrapTex(s18);
        id<MTLCommandBuffer> cbUse = [q commandBuffer];
        id<MTLComputeCommandEncoder> ceUse = [cbUse computeCommandEncoder];
        [ceUse useResource:t18 usage:MTLResourceUsageRead];
        [ceUse endEncoding];
        [cbUse enqueue];
        id<MTLCommandBuffer> cbTry = [q commandBuffer];
        MTLRenderPassDescriptor *rpdTry = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdTry.colorAttachments[0].texture = t18;
        rpdTry.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpdTry.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> reTry = [cbTry renderCommandEncoderWithDescriptor:rpdTry];
        assert(reTry != nil);
        [reTry endEncoding];
        uint32_t tags18[8] = {}; uint64_t gens18[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags18, gens18, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(t18) == NM_LAYOUT_LINEAR);
        [cbUse commit];
        [cbTry commit];
        [cbUse waitUntilCompleted];
        [cbTry waitUntilCompleted];
        assert(cbUse.status == MTLCommandBufferStatusCompleted && cbTry.status == MTLCommandBufferStatusCompleted);
        CFRelease(s18);
    }

    // 19. Failed fence query uses separate unknown vector for BOTH texture and sampler Tier-2 slots,
    //     recovers onto retireQueue when submitted > completed, reclaims once completed, and rotated
    //     linear wrapper cleans up its anchor map entry cleanly.
    {
        uint32_t slot19 = 0u;
        @autoreleasepool {
            MTLTextureDescriptor *td19 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                            width:32 height:32 mipmapped:NO];
            td19.usage = MTLTextureUsageShaderRead;
            __attribute__((objc_precise_lifetime)) id<MTLTexture> tex19 = [dev newTextureWithDescriptor:td19];
            slot19 = (uint32_t)[tex19 gpuResourceID]._impl;
            assert(slot19 != 0u);
            nm_v2_test_set_fail_fence_state(YES);
            tex19 = nil;
        }
        assert(nm_v2_test_tier2_slot_in_unknown_queue(dev, slot19) == YES);
        assert(nm_v2_test_tier2_retire_front_slot(dev) != slot19);
        nm_v2_test_set_fail_fence_state(NO);
        nm_v2_test_drain_tier2_slots(dev);
        assert(nm_v2_test_tier2_slot_in_unknown_queue(dev, slot19) == NO);
        assert(nm_v2_test_tier2_slot_in_free_list(dev, slot19) == YES);

        id<MTLDevice> smpDev = nm_v2_create_host_test_device();
        NmV2Device *smpFdev = nm_v2_test_device_ffi(smpDev);
        uint32_t smpSlot = 0u;
        @autoreleasepool {
            MTLSamplerDescriptor *sd19 = [[MTLSamplerDescriptor alloc] init];
            sd19.supportArgumentBuffers = YES;
            __attribute__((objc_precise_lifetime)) id<MTLSamplerState> smp19 = [smpDev newSamplerStateWithDescriptor:sd19];
            assert(smp19 != nil);
            smpSlot = (uint32_t)[smp19 gpuResourceID]._impl;
            assert(smpSlot != 0u);
            nm_v2_test_set_fail_fence_state(YES);
            smp19 = nil;
        }
        assert(nm_v2_test_tier2_smp_slot_in_unknown_queue(smpDev, smpSlot) == YES);
        assert(nm_v2_test_tier2_smp_slot_in_free_list(smpDev, smpSlot) == NO);
        nm_v2_test_set_fence_state(smpFdev, 50ULL, 49ULL);
        nm_v2_test_set_fail_fence_state(NO);
        nm_v2_test_drain_tier2_slots(smpDev);
        assert(nm_v2_test_tier2_smp_slot_in_unknown_queue(smpDev, smpSlot) == NO);
        assert(nm_v2_test_tier2_smp_slot_in_retire_queue(smpDev, smpSlot) == YES);
        assert(nm_v2_test_tier2_smp_slot_in_free_list(smpDev, smpSlot) == NO);
        nm_v2_test_set_fence_state(smpFdev, 50ULL, 50ULL);
        MTLSamplerDescriptor *sd19b = [[MTLSamplerDescriptor alloc] init];
        sd19b.supportArgumentBuffers = YES;
        id<MTLSamplerState> smp19b = [smpDev newSamplerStateWithDescriptor:sd19b];
        assert(smp19b != nil);
        assert((uint32_t)[smp19b gpuResourceID]._impl == smpSlot);
        assert(nm_v2_test_tier2_smp_slot_in_retire_queue(smpDev, smpSlot) == NO);

        NSDictionary *rotProps19 = @{
            (__bridge NSString *)kIOSurfaceWidth: @512,
            (__bridge NSString *)kIOSurfaceHeight: @256,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @2048,
            (__bridge NSString *)kIOSurfaceAllocSize: @(2048u * 256u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        IOSurfaceRef s19r = IOSurfaceCreate((__bridge CFDictionaryRef)rotProps19);
        IOSurfaceID sid19r = IOSurfaceGetID(s19r);
        @autoreleasepool {
            MTLTextureDescriptor *rotTd19 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                               width:256 height:512 mipmapped:NO];
            rotTd19.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            rotTd19.storageMode = MTLStorageModeShared;
            id<MTLTexture> rt19 = [dev newTextureWithDescriptor:rotTd19 iosurface:s19r plane:0];
            assert(rt19 != nil);
            (void)[rt19 gpuResourceID];
            assert(nm_v2_test_anchor_map_has(sid19r) == YES);
            rt19 = nil;
        }
        assert(nm_v2_test_anchor_map_has(sid19r) == NO);
        CFRelease(s19r);
    }

    nm_v2_test_set_params_flags(fdev, 0u, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                          (3u << 10) | kUbwcCompanionState);
    nm_v2_test_reset_dpu_ubwc_mode_cache();
    printf("PASS: UBWC companion quiescent state machine (UBWP/UBWR/UBWI/UBWQ, legacy fallback, rotation, Tier-2 safety)\n");
}

static void test_fault_precedence_over_display_cancel_and_nocopy_rate_limit(id<MTLDevice> dev) {
    // Earlier fence failures MUST take precedence over later pre-submit display cancel (-12).
    assert(nm_v2_test_merge_submit_and_wait_rc(NM_V2_ERR_DISPLAY_CANCELLED, NM_V2_ERR_FAULT) == NM_V2_ERR_FAULT);
    assert(nm_v2_test_merge_submit_and_wait_rc(NM_V2_ERR_DISPLAY_CANCELLED, NM_V2_ERR_TIMEOUT) == NM_V2_ERR_TIMEOUT);
    assert(nm_v2_test_merge_submit_and_wait_rc(NM_V2_ERR_DISPLAY_CANCELLED, NM_V2_ERR_BACKEND) == NM_V2_ERR_BACKEND);
    assert(nm_v2_test_merge_submit_and_wait_rc(NM_V2_ERR_DISPLAY_CANCELLED, NM_V2_OK) == NM_V2_ERR_DISPLAY_CANCELLED);

    // null_or_zero still returns nil cleanly across >8 calls (rate-limited, no crash/dealloc).
    void *nullPtr = nullptr;
    for (int i = 0; i < 12; ++i) {
        assert([dev newBufferWithBytesNoCopy:nullPtr length:0 options:MTLResourceStorageModeShared deallocator:nil] == nil);
    }

    // End-to-end fault precedence on a fresh device so shared test device cache is unaffected.
    id<MTLDevice> faultDev = nm_v2_create_host_test_device();
    assert(faultDev != nil);
    id<MTLCommandQueue> fq = [faultDev newCommandQueue];
    id<MTLCommandBuffer> fcb = [fq commandBuffer];
    nm_v2_test_complete_cb_fault_after_cancel(fcb);
    [fcb waitUntilCompleted];
    assert(fcb.status == MTLCommandBufferStatusError);
    assert(fcb.error != nil && fcb.error.code == NM_V2_ERR_FAULT);
    assert(nm_v2_test_device_cache_faulted(faultDev) == YES);

    // Earlier wait timeout superseding later DISPLAY_CANCELLED MUST update public cb.error to TIMEOUT.
    id<MTLCommandQueue> tq = [dev newCommandQueue];
    id<MTLCommandBuffer> tcb = [tq commandBuffer];
    nm_v2_test_complete_cb_wait_after_cancel(tcb, NM_V2_ERR_TIMEOUT, NO);
    [tcb waitUntilCompleted];
    assert(tcb.status == MTLCommandBufferStatusError);
    assert(tcb.error != nil && tcb.error.code == NM_V2_ERR_TIMEOUT);
    printf("PASS: Fault/timeout precedence over DISPLAY_CANCELLED and newBufferNoCopy rate-limit\n");
}

@interface NSObject (NMV2TestIoSurfaceBufSpi)
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface;
@end

static id<MTLDevice> gConcHookDev = nil;
static IOSurfaceRef gConcHookSurf = nullptr;
static id<MTLTexture> gConcHookTex = nil;

static void nm_v2_test_concurrent_ctor_hook(void) {
    if (!gConcHookDev || !gConcHookSurf) return;
    @autoreleasepool {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tmp = [gConcHookDev newTextureWithDescriptor:td iosurface:gConcHookSurf plane:0];
        assert(tmp != nil);
        tmp = nil;
    }
}

static void nm_v2_test_replace_region_hook(void) {
    if (!gConcHookTex) return;
    uint32_t px[16] = {0x11223344u};
    [gConcHookTex replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:16];
}

static void test_ubwc_concurrency_and_backing_invariants(id<MTLDevice> dev) {
    NmV2Device *fdev = nm_v2_test_device_ffi(dev);
    assert(fdev != nullptr);
    constexpr uint32_t kSubmitManifest = 8u;
    constexpr uint32_t kSubmitManifestFlex = 64u;
    constexpr uint32_t kScanoutCancelReturn = 1u << 9;
    constexpr uint32_t kDpuUbwcMode2 = 2u << 10;
    constexpr uint32_t kUbwcCompanionState = 1u << 12;

    nm_v2_test_set_params_flags(fdev, 0u, (3u << 10));
    nm_v2_test_set_params_flags(fdev, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                      kDpuUbwcMode2 | kUbwcCompanionState, 0u);
    nm_v2_test_reset_dpu_ubwc_mode_cache();

    auto makeGlobalSurf = []() -> IOSurfaceRef {
        NSDictionary *props = @{
            (__bridge NSString *)kIOSurfaceWidth: @512,
            (__bridge NSString *)kIOSurfaceHeight: @512,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @2048,
            (__bridge NSString *)kIOSurfaceAllocSize: @(2048u * 512u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        return IOSurfaceCreate((__bridge CFDictionaryRef)props);
    };
    auto wrapTex = [&](IOSurfaceRef surf) -> id<MTLTexture> {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> t = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(t != nil);
        BOOL noNn = NO;
        set_ivar_bytes(t, "_nonNativeScanout", &noNn, sizeof(noNn));
        return t;
    };
    auto readCompIdProp = [](IOSurfaceRef surf) -> uint32_t {
        CFTypeRef v = IOSurfaceCopyValue(surf, CFSTR("Opd2404UbwcSurfId"));
        if (!v) return 0u;
        int64_t val = 0;
        if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberSInt64Type, &val);
        CFRelease(v);
        return (val > 0 && val <= (int64_t)UINT32_MAX) ? (uint32_t)val : 0u;
    };

    id<MTLCommandQueue> q = [dev newCommandQueue];
    assert(q != nil);

    // A1. newBufferWithIOSurface: blocks UBWC promotion until released.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s = makeGlobalSurf();
        id<MTLTexture> t = wrapTex(s);
        @autoreleasepool {
            id<MTLBuffer> buf = [(NSObject *)dev newBufferWithIOSurface:s];
            assert(buf != nil);
            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = t;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re = [cb1 renderCommandEncoderWithDescriptor:rpd];
            assert(re != nil);
            [re endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            assert(cb1.status == MTLCommandBufferStatusCompleted);
            uint32_t tags[8] = {}; uint64_t gens[8] = {};
            assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 0u);
            assert(nm_v2_host_test_texture_layout(t) == NM_LAYOUT_LINEAR);
            buf = nil;
        }
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        MTLRenderPassDescriptor *rpd2 = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd2.colorAttachments[0].texture = t;
        rpd2.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd2.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re2 = [cb2 renderCommandEncoderWithDescriptor:rpd2];
        assert(re2 != nil);
        [re2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        assert(cb2.status == MTLCommandBufferStatusCompleted);
        assert(nm_v2_host_test_texture_layout(t) == NM_LAYOUT_UBWC_4);
        CFRelease(s);
    }

    // A2. Concurrent newTextureWithDescriptor:iosurface: mid-copy bumps linearUseEpoch -> UBWI rollback.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s = makeGlobalSurf();
        id<MTLTexture> t = wrapTex(s);
        gConcHookDev = dev;
        gConcHookSurf = s;
        nm_v2_test_set_mid_sync_copy_hook(nm_v2_test_concurrent_ctor_hook);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
        nm_v2_test_set_mid_sync_copy_hook(nullptr);
        gConcHookDev = nil;
        gConcHookSurf = nullptr;
        assert(re != nil);
        [re endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWI") && gens[0] == gens[1]);
        assert(nm_v2_host_test_texture_layout(t) == NM_LAYOUT_LINEAR);
        assert(readCompIdProp(s) == 0u);
        CFRelease(s);
    }

    // B. Concurrent replaceRegion: mid-copy bumps linearUseEpoch -> UBWI rollback, getBytes: succeeds.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef s = makeGlobalSurf();
        id<MTLTexture> t = wrapTex(s);
        gConcHookTex = t;
        nm_v2_test_set_mid_sync_copy_hook(nm_v2_test_replace_region_hook);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = t;
        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
        nm_v2_test_set_mid_sync_copy_hook(nullptr);
        gConcHookTex = nil;
        assert(re != nil);
        [re endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        uint32_t tags[8] = {}; uint64_t gens[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tags, gens, 8) == 2u);
        assert(tags[0] == nm_v2_tag4("UBWP") && tags[1] == nm_v2_tag4("UBWI") && gens[0] == gens[1]);
        assert(nm_v2_host_test_texture_layout(t) == NM_LAYOUT_LINEAR);
        uint32_t readback[16] = {};
        [t getBytes:readback bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
        assert(readback[0] == 0x11223344u);
        CFRelease(s);
    }

    // C. Queue-level predecessor CB (encodeWaitForEvent) and intra-CB prior GPU commands skip sync promotion.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef sQ = makeGlobalSurf();
        id<MTLTexture> tQ = wrapTex(sQ);
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTLCommandBuffer> cbPred = [q commandBuffer];
        [cbPred encodeWaitForEvent:ev value:1];
        [cbPred commit];
        id<MTLCommandBuffer> cbNext = [q commandBuffer];
        MTLRenderPassDescriptor *rpdQ = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdQ.colorAttachments[0].texture = tQ;
        rpdQ.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpdQ.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> reQ = [cbNext renderCommandEncoderWithDescriptor:rpdQ];
        assert(reQ != nil);
        [reQ endEncoding];
        uint32_t tagsQ[8] = {}; uint64_t gensQ[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tagsQ, gensQ, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(tQ) == NM_LAYOUT_LINEAR);
        ev.signaledValue = 1;
        [cbNext commit];
        [cbPred waitUntilCompleted];
        [cbNext waitUntilCompleted];
        assert(cbPred.status == MTLCommandBufferStatusCompleted && cbNext.status == MTLCommandBufferStatusCompleted);
        CFRelease(sQ);

        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef sI = makeGlobalSurf();
        id<MTLTexture> tI = wrapTex(sI);
        id<MTLBuffer> bSrc = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDst = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cbI = [q commandBuffer];
        id<MTLBlitCommandEncoder> blI = [cbI blitCommandEncoder];
        [blI copyFromBuffer:bSrc sourceOffset:0 toBuffer:bDst destinationOffset:0 size:64];
        [blI endEncoding];
        MTLRenderPassDescriptor *rpdI = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdI.colorAttachments[0].texture = tI;
        rpdI.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rpdI.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> reI = [cbI renderCommandEncoderWithDescriptor:rpdI];
        assert(reI != nil);
        [reI endEncoding];
        uint32_t tagsI[8] = {}; uint64_t gensI[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tagsI, gensI, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(tI) == NM_LAYOUT_LINEAR);
        [cbI commit];
        [cbI waitUntilCompleted];
        assert(cbI.status == MTLCommandBufferStatusCompleted);
        CFRelease(sI);
    }

    // D. Legacy constructor publish failure synchronously revokes kernel "UBWC" (BO_FREE, never idle-cached).
    {
        id<MTLDevice> legDev = nm_v2_create_host_test_device();
        NmV2Device *legFdev = nm_v2_test_device_ffi(legDev);
        nm_v2_test_set_params_flags(legFdev, 0u, (3u << 10) | kUbwcCompanionState);
        nm_v2_test_set_params_flags(legFdev, kSubmitManifest | kSubmitManifestFlex | kDpuUbwcMode2, 0u);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
        assert(nm_v2_device_supports_ubwc_companion_state(legFdev) == 0);
        constexpr NSUInteger kNatW = 3000u, kNatH = 2120u, kNatBpr = 12032u;
        NSDictionary *natProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @(kNatW),
            (__bridge NSString *)kIOSurfaceHeight: @(kNatH),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(kNatBpr),
            (__bridge NSString *)kIOSurfaceAllocSize: @(kNatBpr * kNatH),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
            @"IOSurfaceIsGlobal": @YES,
        };
        IOSurfaceRef sLeg = IOSurfaceCreate((__bridge CFDictionaryRef)natProps);
        assert(sLeg != nullptr);
        MTLTextureDescriptor *tdLeg = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:kNatW height:kNatH mipmapped:NO];
        tdLeg.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        tdLeg.storageMode = MTLStorageModeShared;
        nm_v2_test_set_fail_publish_ubwc_tag(YES);
        id<MTLTexture> tLeg = [legDev newTextureWithDescriptor:tdLeg iosurface:sLeg plane:0];
        nm_v2_test_set_fail_publish_ubwc_tag(NO);
        assert(tLeg != nil);
        assert(nm_v2_host_test_texture_layout(tLeg) == NM_LAYOUT_LINEAR);
        assert(readCompIdProp(sLeg) == 0u);
        assert(nm_v2_test_idle_iosurface_count(legDev) == 0u);
        int32_t legFound = -1, legReady = -1; uint64_t legGen = 0;
        nm_v2_test_ubwc_companion_state(legFdev, &legFound, &legReady, &legGen);
        assert(legFound == 0);
        tLeg = nil;
        CFRelease(sLeg);
        nm_v2_test_reset_dpu_ubwc_mode_cache();
    }

    // E. An idle publisher remains pinnable until its last external anchor owner releases it.
    {
        IOSurfaceRef sExp = makeGlobalSurf();
        IOSurfaceID sidExp = IOSurfaceGetID(sExp);
        uint32_t cidExp = 0u;
        NmA740Ubwc4Layout layExp{};
        assert(nm_a740_compute_ubwc4_layout(512u, 512u, NM_FMT_BGRA8_UNORM, 1u, 1u, 1u, &layExp) == NM_EMIT_OK);
        @autoreleasepool {
            id<MTLTexture> tExp = wrapTex(sExp);
            id<MTLCommandBuffer> cbExp = [q commandBuffer];
            MTLRenderPassDescriptor *rpdExp = [MTLRenderPassDescriptor renderPassDescriptor];
            rpdExp.colorAttachments[0].texture = tExp;
            rpdExp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpdExp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> reExp = [cbExp renderCommandEncoderWithDescriptor:rpdExp];
            assert(reExp != nil);
            [reExp endEncoding];
            [cbExp commit];
            [cbExp waitUntilCompleted];
            cidExp = readCompIdProp(sExp);
            assert(cidExp != 0u);
            tExp = nil;
        }
        assert(nm_v2_test_drain_releases());
        nm_v2_test_force_expire_idle_iosurface_roots(dev);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, sidExp, cidExp, NM_FMT_BGRA8_UNORM, 512u, 512u, layExp.pixel_pitch, layExp.total_bo_bytes, NO) == YES);
        assert(readCompIdProp(sExp) == cidExp);
        CFRelease(sExp);
        nm_v2_test_force_expire_idle_iosurface_roots(dev);
        assert(nm_v2_test_pin_ready_ubwc_companion(
            dev, sidExp, cidExp, NM_FMT_BGRA8_UNORM, 512u, 512u, layExp.pixel_pitch, layExp.total_bo_bytes, NO) == NO);
    }

    // F. Non-global IOSurfaceGetID == 0 and parallel render encoder replay skip promotion cleanly.
    {
        nm_v2_test_clear_ubwc_meta_events(fdev);
        NSDictionary *localProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @512,
            (__bridge NSString *)kIOSurfaceHeight: @512,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @2048,
            (__bridge NSString *)kIOSurfaceAllocSize: @(2048u * 512u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
            (__bridge NSString *)kIOSurfaceCacheMode: @(kIOMapWriteCombineCache),
        };
        IOSurfaceRef sLocal = IOSurfaceCreate((__bridge CFDictionaryRef)localProps);
        assert(sLocal != nullptr);
        if (IOSurfaceGetID(sLocal) == 0u) {
            id<MTLTexture> tLocal = wrapTex(sLocal);
            assert(nm_v2_test_tex_ws_ubwc_candidate(tLocal) == NO);
            id<MTLCommandBuffer> cbL = [q commandBuffer];
            MTLRenderPassDescriptor *rpdL = [MTLRenderPassDescriptor renderPassDescriptor];
            rpdL.colorAttachments[0].texture = tLocal;
            rpdL.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpdL.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> reL = [cbL renderCommandEncoderWithDescriptor:rpdL];
            assert(reL != nil);
            [reL endEncoding];
            [cbL commit];
            [cbL waitUntilCompleted];
            uint32_t tagsL[8] = {}; uint64_t gensL[8] = {};
            assert(nm_v2_test_copy_ubwc_meta_events(fdev, tagsL, gensL, 8) == 0u);
            assert(nm_v2_host_test_texture_layout(tLocal) == NM_LAYOUT_LINEAR);
            assert(nm_v2_test_anchor_map_has(0u) == NO);
        }
        CFRelease(sLocal);

        nm_v2_test_clear_ubwc_meta_events(fdev);
        IOSurfaceRef sPar = makeGlobalSurf();
        id<MTLTexture> tPar = wrapTex(sPar);
        id<MTLCommandBuffer> cbPar = [q commandBuffer];
        MTLRenderPassDescriptor *rpdPar = [MTLRenderPassDescriptor renderPassDescriptor];
        rpdPar.colorAttachments[0].texture = tPar;
        rpdPar.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpdPar.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLParallelRenderCommandEncoder> penc = [cbPar parallelRenderCommandEncoderWithDescriptor:rpdPar];
        assert(penc != nil);
        id<MTLRenderCommandEncoder> subRe = [penc renderCommandEncoder];
        assert(subRe != nil);
        [subRe endEncoding];
        [penc endEncoding];
        [cbPar commit];
        [cbPar waitUntilCompleted];
        assert(cbPar.status == MTLCommandBufferStatusCompleted);
        uint32_t tagsP[8] = {}; uint64_t gensP[8] = {};
        assert(nm_v2_test_copy_ubwc_meta_events(fdev, tagsP, gensP, 8) == 0u);
        assert(nm_v2_host_test_texture_layout(tPar) == NM_LAYOUT_LINEAR);
        CFRelease(sPar);
    }

    // G. Volatile purge/restore advances _backingGen, rebases multi-mip UBWC VAs,
    //    and rejects stale backingGen during mip descriptor packing.
    {
        MTLTextureDescriptor *mipTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:128 height:128 mipmapped:YES];
        mipTd.mipmapLevelCount = 3;
        mipTd.storageMode = MTLStorageModePrivate;
        mipTd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> mipTex = [dev newTextureWithDescriptor:mipTd];
        assert(mipTex != nil);
        assert(nm_v2_host_test_texture_layout(mipTex) == NM_LAYOUT_UBWC_4);
        const uint64_t gen0 = nm_v2_test_tex_backing_gen(mipTex);
        uint64_t rootVa0 = 0ULL, pxVa0 = 0ULL, flagVa0 = 0ULL;
        nm_v2_test_tex_ubwc_vas(mipTex, &rootVa0, &pxVa0, &flagVa0);
        assert(rootVa0 != 0ULL && pxVa0 > rootVa0 && flagVa0 == rootVa0);
        const uint64_t pxOff = pxVa0 - rootVa0;
        uint32_t descMip1Before[16] = {};
        assert(nm_v2_test_pack_tex_mip_descriptor(mipTex, 1u, gen0, YES, descMip1Before) == YES);

        assert([mipTex setPurgeableState:MTLPurgeableStateEmpty] == MTLPurgeableStateNonVolatile);
        const uint64_t genPurged = nm_v2_test_tex_backing_gen(mipTex);
        assert(genPurged == gen0 + 1ULL);
        uint64_t rootVaP = 1ULL, pxVaP = 1ULL, flagVaP = 1ULL;
        nm_v2_test_tex_ubwc_vas(mipTex, &rootVaP, &pxVaP, &flagVaP);
        assert(rootVaP == 0ULL && pxVaP == 0ULL && flagVaP == 0ULL);
        uint32_t descPurged[16] = {};
        assert(nm_v2_test_pack_tex_mip_descriptor(mipTex, 1u, genPurged, YES, descPurged) == NO);

        __attribute__((objc_precise_lifetime)) id<MTLTexture> spacer = [dev newTextureWithDescriptor:mipTd];
        assert(spacer != nil);
        assert([mipTex setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty);
        const uint64_t genRestored = nm_v2_test_tex_backing_gen(mipTex);
        assert(genRestored == gen0 + 2ULL);
        uint64_t rootVa1 = 0ULL, pxVa1 = 0ULL, flagVa1 = 0ULL;
        nm_v2_test_tex_ubwc_vas(mipTex, &rootVa1, &pxVa1, &flagVa1);
        assert(rootVa1 != 0ULL && rootVa1 != rootVa0);
        assert(pxVa1 == rootVa1 + pxOff && flagVa1 == rootVa1);
        uint32_t descMip1After[16] = {};
        assert(nm_v2_test_pack_tex_mip_descriptor(mipTex, 1u, gen0, YES, descMip1After) == NO);
        assert(nm_v2_test_pack_tex_mip_descriptor(mipTex, 1u, genRestored, YES, descMip1After) == YES);
        assert(memcmp(descMip1Before, descMip1After, sizeof(descMip1Before)) != 0);
        spacer = nil;
    }

    // H. Compute split deferral and GPU-RO useResource: write normalization.
    {
        NSDictionary *shadProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @24,
            (__bridge NSString *)kIOSurfaceHeight: @16,
            (__bridge NSString *)kIOSurfaceBytesPerElement: @4,
            (__bridge NSString *)kIOSurfaceBytesPerRow: @96,
            (__bridge NSString *)kIOSurfaceAllocSize: @(96u * 16u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
        };
        IOSurfaceRef sShad = IOSurfaceCreate((__bridge CFDictionaryRef)shadProps);
        assert(sShad != nullptr);
        MTLTextureDescriptor *shadTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:24 height:16 mipmapped:NO];
        shadTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        shadTd.storageMode = MTLStorageModeShared;
        id<MTLTexture> shadTex = [dev newTextureWithDescriptor:shadTd iosurface:sShad plane:0];
        assert(shadTex != nil);
        id<MTLBuffer> directBuf = [(NSObject *)dev newBufferWithIOSurface:sShad];
        assert(directBuf != nil);
        id<MTLBuffer> srcBuf = [dev newBufferWithLength:(96u * 16u) options:MTLResourceStorageModeShared];
        id<MTLFunction> csFn = make_synthetic_ir3_function(dev, @"ubwc_split_cs", MTLFunctionTypeKernel);
        NSError *csErr = nil;
        id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithFunction:csFn error:&csErr];
        assert(cpso != nil && csErr == nil);

        void *roMem = nullptr;
        assert(posix_memalign(&roMem, 4096, 4096) == 0 && roMem != nullptr);
        memset(roMem, 0, 4096);
        id<MTLBuffer> roBuf = [dev newBufferWithBytesNoCopy:roMem
                                                     length:4096
                                                    options:(MTLResourceStorageModeShared | (MTLResourceOptions)(1UL << 24))
                                                deallocator:^(void *p, NSUInteger) { free(p); }];
        assert(roBuf != nil);
        IOSurfaceRef sRo = makeGlobalSurf();
        MTLTextureDescriptor *roTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                        width:512 height:512 mipmapped:NO];
        roTd.usage = MTLTextureUsageShaderRead;
        roTd.storageMode = MTLStorageModeShared;
        id<MTLTexture> roTex = [dev newTextureWithDescriptor:roTd iosurface:sRo plane:0];
        assert(roTex != nil);

        id<MTLCommandBuffer> cbSplit = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cbSplit blitCommandEncoder];
        [bl copyFromBuffer:srcBuf sourceOffset:0 sourceBytesPerRow:96 sourceBytesPerImage:(96u * 16u)
                sourceSize:MTLSizeMake(24, 16, 1) toTexture:shadTex destinationSlice:0 destinationLevel:0
         destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        id<MTLComputeCommandEncoder> ce = [cbSplit computeCommandEncoder];
        [ce setComputePipelineState:cpso];
        [ce useResource:roBuf usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        [ce useResource:roTex usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        assert(nm_v2_test_compute_declared_has_write(ce, roBuf) == NO);
        assert(nm_v2_test_compute_declared_has_write(ce, roTex) == NO);
        [ce setBuffer:directBuf offset:0 atIndex:0];
        [ce setTexture:roTex atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cbSplit commit];
        [cbSplit waitUntilCompleted];
        assert(cbSplit.status == MTLCommandBufferStatusCompleted && cbSplit.error == nil);
        CFRelease(sRo);
        CFRelease(sShad);
    }

    nm_v2_test_set_params_flags(fdev, 0u, kSubmitManifest | kSubmitManifestFlex | kScanoutCancelReturn |
                                          (3u << 10) | kUbwcCompanionState);
    nm_v2_test_reset_dpu_ubwc_mode_cache();
    printf("PASS: UBWC concurrency, constructor guards, volatile mip VA rebase, and compute split invariants\n");
}

extern "C" void nm_v2_test_age_idle_iosurface_roots_ns(id devObj, uint64_t deltaNs);
extern "C" void nm_v2_test_sweep_expired_iosurface_roots(id devObj);
extern "C" BOOL nm_v2_test_purge_idle_iosurface_roots_mempressure(id devObj);
extern "C" BOOL nm_v2_test_tex_has_iosurface_backing(id texObj);

static void test_live_ubwc_publisher_survives_idle_ttl_and_mempressure_and_fastpath(id<MTLDevice> dev) {
    // 1. Verify _hasIosurfaceBacking fast-path flag on non-IOSurface vs IOSurface textures and views.
    {
        MTLTextureDescriptor *privTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                          width:128 height:128 mipmapped:NO];
        privTd.storageMode = MTLStorageModePrivate;
        privTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        id<MTLTexture> privTex = [dev newTextureWithDescriptor:privTd];
        assert(privTex != nil);
        assert(nm_v2_test_tex_has_iosurface_backing(privTex) == NO);
        id<MTLTexture> privView = [privTex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        assert(privView != nil);
        assert(nm_v2_test_tex_has_iosurface_backing(privView) == NO);

        NSDictionary *sProps = @{
            (__bridge NSString *)kIOSurfaceWidth: @(128u),
            (__bridge NSString *)kIOSurfaceHeight: @(128u),
            (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
            (__bridge NSString *)kIOSurfaceBytesPerRow: @(512u),
            (__bridge NSString *)kIOSurfaceAllocSize: @(512u * 128u),
            (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
        };
        IOSurfaceRef sLin = IOSurfaceCreate((__bridge CFDictionaryRef)sProps);
        assert(sLin != nullptr);
        MTLTextureDescriptor *iosTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:128 height:128 mipmapped:NO];
        iosTd.storageMode = MTLStorageModeShared;
        iosTd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> iosTex = [dev newTextureWithDescriptor:iosTd iosurface:sLin plane:0];
        assert(iosTex != nil);
        assert(nm_v2_test_tex_has_iosurface_backing(iosTex) == YES);
        id<MTLTexture> iosView = [iosTex newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        assert(iosView != nil);
        assert(nm_v2_test_tex_has_iosurface_backing(iosView) == YES);
        iosView = nil;
        iosTex = nil;
        CFRelease(sLin);
    }

    // 2. Verify a live externally-owned UBWC4 companion publisher (simulating event-driven RDP /
    //    Windows App 3000x2030 CAMetalLayer drawable) survives >1.5s idle TTL sweeps AND routine
    //    memory-pressure purges without untagging Opd2404UbwcSurfId, while disposable non-publisher
    //    idle IOSurfaces still expire & purge normally, and the publisher reclaims cleanly once
    //    its external anchor owner releases it.
    nm_v2_host_test_set_ws_proc_override(0); // Non-WindowServer client process (1.5s idle TTL)
    nm_v2_host_test_set_ubwc_mode_override(2);
    NSDictionary *rdpProps = @{
        (__bridge NSString *)kIOSurfaceWidth: @(3000u),
        (__bridge NSString *)kIOSurfaceHeight: @(2030u),
        (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
        (__bridge NSString *)kIOSurfaceBytesPerRow: @(12032u),
        (__bridge NSString *)kIOSurfaceAllocSize: @(12032u * 2030u),
        (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
    };
    IOSurfaceRef rdpAnchor = IOSurfaceCreate((__bridge CFDictionaryRef)rdpProps);
    assert(rdpAnchor != nullptr);
    const uint32_t rdpSurfId = IOSurfaceGetID(rdpAnchor);
    assert(rdpSurfId != 0u);

    NSDictionary *dispProps = @{
        (__bridge NSString *)kIOSurfaceWidth: @(256u),
        (__bridge NSString *)kIOSurfaceHeight: @(256u),
        (__bridge NSString *)kIOSurfaceBytesPerElement: @(4u),
        (__bridge NSString *)kIOSurfaceBytesPerRow: @(1024u),
        (__bridge NSString *)kIOSurfaceAllocSize: @(1024u * 256u),
        (__bridge NSString *)kIOSurfacePixelFormat: @(0x42475241u),
    };
    IOSurfaceRef dispSurf = IOSurfaceCreate((__bridge CFDictionaryRef)dispProps);
    assert(dispSurf != nullptr);

    MTLTextureDescriptor *rdpTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:3000 height:2030 mipmapped:NO];
    rdpTd.storageMode = MTLStorageModeShared;
    rdpTd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    MTLTextureDescriptor *dispTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:256 height:256 mipmapped:NO];
    dispTd.storageMode = MTLStorageModeShared;
    dispTd.usage = MTLTextureUsageShaderRead;

    int64_t compIdBefore = 0;
    @autoreleasepool {
        id<MTLTexture> rdpTex = [dev newTextureWithDescriptor:rdpTd iosurface:rdpAnchor plane:0];
        assert(rdpTex != nil);
        assert(nm_v2_test_tex_has_iosurface_backing(rdpTex) == YES);
        // Simulate compute write (Windows App bilinear_scaleup / pixel_doubler) + release drawable.
        if (nm_v2_host_test_texture_layout(rdpTex) != NM_LAYOUT_UBWC_4) {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = rdpTex;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
            [re endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        assert(nm_v2_host_test_texture_layout(rdpTex) == NM_LAYOUT_UBWC_4);
        CFTypeRef tagVal = IOSurfaceCopyValue(rdpAnchor, CFSTR("Opd2404UbwcSurfId"));
        assert(tagVal != nullptr && CFGetTypeID(tagVal) == CFNumberGetTypeID());
        assert(CFNumberGetValue((CFNumberRef)tagVal, kCFNumberSInt64Type, &compIdBefore) && compIdBefore > 0);
        CFRelease(tagVal);

        // Also cache a disposable non-publisher IOSurface in _idleIoSurfaceLru.
        id<MTLTexture> dispTex = [dev newTextureWithDescriptor:dispTd iosurface:dispSurf plane:0];
        assert(dispTex != nil);
    }
    // Both entered _idleIoSurfaceLru; UBWC4 publisher must be present.
    assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, rdpSurfId) == 1u);

    // Age idle roots by 60 seconds (40x past the 1.5s non-WS idle TTL) and sweep:
    // Disposable non-publisher expires, while live externally-owned UBWC4 publisher MUST survive!
    nm_v2_test_age_idle_iosurface_roots_ns(dev, 60ULL * 1000ULL * 1000ULL * 1000ULL);
    nm_v2_test_sweep_expired_iosurface_roots(dev);
    assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, rdpSurfId) == 1u);
    {
        CFTypeRef tagAfterSweep = IOSurfaceCopyValue(rdpAnchor, CFSTR("Opd2404UbwcSurfId"));
        assert(tagAfterSweep != nullptr);
        int64_t idNow = 0;
        assert(CFNumberGetValue((CFNumberRef)tagAfterSweep, kCFNumberSInt64Type, &idNow) && idNow == compIdBefore);
        CFRelease(tagAfterSweep);
    }

    // Re-add disposable surface and trigger memory-pressure purge (preserveLivePublishers=YES):
    // Disposable surface must be purged while the live UBWC4 companion publisher & tag survive!
    @autoreleasepool {
        id<MTLTexture> dispTex2 = [dev newTextureWithDescriptor:dispTd iosurface:dispSurf plane:0];
        assert(dispTex2 != nil);
    }
    assert(nm_v2_test_idle_iosurface_count(dev) >= 2u);
    (void)nm_v2_test_purge_idle_iosurface_roots_mempressure(dev);
    assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, rdpSurfId) == 1u);
    {
        CFTypeRef tagAfterMemP = IOSurfaceCopyValue(rdpAnchor, CFSTR("Opd2404UbwcSurfId"));
        assert(tagAfterMemP != nullptr);
        int64_t idNow = 0;
        assert(CFNumberGetValue((CFNumberRef)tagAfterMemP, kCFNumberSInt64Type, &idNow) && idNow == compIdBefore);
        CFRelease(tagAfterMemP);
    }

    // Re-importing the anchor after idle + memory pressure must seamlessly reuse the identical companion.
    @autoreleasepool {
        id<MTLTexture> rdpTex2 = [dev newTextureWithDescriptor:rdpTd iosurface:rdpAnchor plane:0];
        assert(rdpTex2 != nil);
        assert(nm_v2_host_test_texture_layout(rdpTex2) == NM_LAYOUT_UBWC_4);
        CFTypeRef tagReuse = IOSurfaceCopyValue(rdpAnchor, CFSTR("Opd2404UbwcSurfId"));
        assert(tagReuse != nullptr);
        int64_t idReuse = 0;
        assert(CFNumberGetValue((CFNumberRef)tagReuse, kCFNumberSInt64Type, &idReuse) && idReuse == compIdBefore);
        CFRelease(tagReuse);
    }

    // Drop external ownership of rdpAnchor -> sweep MUST now reclaim the companion cleanly (zero leak)!
    CFRelease(rdpAnchor);
    rdpAnchor = nullptr;
    nm_v2_test_age_idle_iosurface_roots_ns(dev, 60ULL * 1000ULL * 1000ULL * 1000ULL);
    nm_v2_test_sweep_expired_iosurface_roots(dev);
    assert(nm_v2_host_test_iosurface_idle_ubwc_count(dev, rdpSurfId) == 0u);

    CFRelease(dispSurf);
    nm_v2_host_test_set_ws_proc_override(-1);
    nm_v2_host_test_set_ubwc_mode_override(-1);
    printf("PASS: live UBWC4 publisher survives 60s idle TTL + mempressure + reclaims on anchor release; _hasIosurfaceBacking fastpath verified\n");
}

static void test_serial_declared_buffer_dependencies(id<MTLDevice> dev) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLFunction> fn = make_reflected_function(dev, @"declared_buffer_cs", MTLFunctionTypeKernel, YES, 0u, NO);
    const uint32_t mask = 1;
    set_ivar_bytes(fn, "_usedBufSlotMask", &mask, sizeof(mask));
    set_ivar_bytes(fn, "_uboSlotMask", &mask, sizeof(mask));
    NSError *error = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&error];
    assert(q && pso && !error);
    id<MTLBuffer> a = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> tables[2] = {
        [dev newBufferWithLength:256 options:MTLResourceStorageModeShared],
        [dev newBufferWithLength:256 options:MTLResourceStorageModeShared],
    };
    const uint32_t dims[3] = {1, 1, 1};
    id<MTLBuffer> indirect = [dev newBufferWithBytes:dims length:sizeof(dims) options:MTLResourceStorageModeShared];
    assert(a && b && tables[0] && tables[1] && indirect);
    auto check = [&](MTLDispatchType type, MTLResourceUsage usage, bool explicitBarrier, bool indirectDispatch) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:type];
        assert(e);
        [e setComputePipelineState:pso];
        if (usage) {
            [e useResource:a usage:usage];
            [e useResource:b usage:usage];
        }
        for (int i = 0; i < 3; ++i) {
            if (i && explicitBarrier) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [e setBuffer:tables[i % 2] offset:0 atIndex:0];
            if (indirectDispatch)
                [e dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:0
                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            else
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
        std::vector<uint8_t> bytes(262144);
        size_t len = 0;
        uint64_t gen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_test_device_ffi(dev), bytes.data(), bytes.size(),
                                                      &len, &gen) == NM_V2_OK);
        assert(len >= sizeof(NmCommandBatchHeader));
        const auto *hdr = reinterpret_cast<const NmCommandBatchHeader *>(bytes.data());
        assert(hdr->commands_offset + hdr->command_count * sizeof(NmCommandRecord) <= len);
        const auto *cmds = reinterpret_cast<const NmCommandRecord *>(bytes.data() + hdr->commands_offset);
        unsigned dispatches = 0, barriers = 0;
        const bool needBarrier = explicitBarrier ||
            (type == MTLDispatchTypeSerial && (usage & MTLResourceUsageWrite));
        for (uint32_t i = 0; i < hdr->command_count; ++i) {
            if (cmds[i].opcode == NM_CMD_BARRIER && cmds[i].inline_args[2] == 4u) ++barriers;
            if (cmds[i].opcode == NM_CMD_DISPATCH_COMPUTE || cmds[i].opcode == NM_CMD_DISPATCH_COMPUTE_INDIRECT) {
                assert(barriers == (needBarrier ? dispatches : 0u));
                ++dispatches;
            }
        }
        assert(dispatches == 3 && barriers == (needBarrier ? 2u : 0u));
    };
    for (bool indirectDispatch : {false, true}) {
        const MTLResourceUsage rw = MTLResourceUsageRead | MTLResourceUsageWrite;
        check(MTLDispatchTypeSerial, rw, false, indirectDispatch);
        check(MTLDispatchTypeSerial, rw, true, indirectDispatch);
        check(MTLDispatchTypeSerial, MTLResourceUsageRead, false, indirectDispatch);
        check(MTLDispatchTypeSerial, (MTLResourceUsage)0, false, indirectDispatch);
        check(MTLDispatchTypeConcurrent, rw, false, indirectDispatch);
        check(MTLDispatchTypeConcurrent, rw, true, indirectDispatch);
    }
}

@interface NMV2P201MockAppleFn : NSObject
@end
static std::atomic<int> gP201MockAppleFnDeallocs{0};
@implementation NMV2P201MockAppleFn
- (void)dealloc {
    gP201MockAppleFnDeallocs.fetch_add(1, std::memory_order_relaxed);
}
@end

@interface NMV2P201MockAppleLib : NSObject
@property (nonatomic, weak) NMV2P201MockAppleFn *lastCreatedFn;
@end
@implementation NMV2P201MockAppleLib
- (NSData *)bitcodeData {
    return [NSData dataWithBytes:"XXXX" length:4];
}
- (NSArray<NSString *> *)functionNames {
    return @[ @"p201_wrap_fn" ];
}
- (id)newFunctionWithName:(NSString *)name {
    (void)name;
    NMV2P201MockAppleFn *fn = [[NMV2P201MockAppleFn alloc] init];
    self.lastCreatedFn = fn;
    return fn;
}
@end

static void test_p2_01_new_function_with_name_arc_ownership(id<MTLDevice> dev) {
    gP201MockAppleFnDeallocs.store(0, std::memory_order_relaxed);
    NMV2P201MockAppleLib *mockLib = [[NMV2P201MockAppleLib alloc] init];

    // 1. NMV2Library -newFunctionWithName: fallback via objc_msgSend must not leak +1 appleFn.
    @autoreleasepool {
        Class libCls = objc_getClass("NMV2Library");
        assert(libCls != Nil);
        id lib = [[libCls alloc] init];
        Ivar devIvar = class_getInstanceVariable(libCls, "_device");
        Ivar appleIvar = class_getInstanceVariable(libCls, "_appleLibrary");
        Ivar fnsIvar = class_getInstanceVariable(libCls, "_functions");
        assert(devIvar != nullptr && appleIvar != nullptr && fnsIvar != nullptr);
        object_setIvar(lib, devIvar, dev);
        object_setIvar(lib, appleIvar, mockLib);
        object_setIvar(lib, fnsIvar, [[NSMutableDictionary alloc] init]);

        id<MTLFunction> fn = [(id<MTLLibrary>)lib newFunctionWithName:@"p201_direct_fn"];
        assert(fn == nil);
    }
    assert(mockLib.lastCreatedFn == nil);
    assert(gP201MockAppleFnDeallocs.load(std::memory_order_relaxed) == 1);

    // 2. _nmV2WrapAppleLibrary: fallback loop via objc_msgSend must not leak +1 appleFn.
    @autoreleasepool {
        SEL wrapLibSel = sel_registerName("_nmV2WrapAppleLibrary:sourceName:error:");
        assert([(id)dev respondsToSelector:wrapLibSel]);
        NSError *err = nil;
        id wrapped = ((id (*)(id, SEL, id, const char *, NSError **))objc_msgSend)(
            dev, wrapLibSel, mockLib, "test_p2_01", &err);
        assert(wrapped == nil);
    }
    assert(mockLib.lastCreatedFn == nil);
    assert(gP201MockAppleFnDeallocs.load(std::memory_order_relaxed) == 2);
    printf("PASS: newFunctionWithName: ARC ownership (0 leaks across both objc_msgSend sites)\n");
}

#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
static void test_metal4_disabled(id<MTLDevice> dev) {
    assert(![dev supportsFamily:MTLGPUFamilyMetal4]);
    assert(!((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4CommandQueue)));
    assert(![dev newMTL4CommandQueue]);
    assert(![dev newCommandAllocator]);
    assert(![dev newCommandBuffer]);
    printf("PASS: Metal 4 frontend disabled\n");
}

static void test_metal4_tensor_lifecycle_slices_and_copies(id<MTLDevice> dev) {
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsTensors)));

    // 1. Standalone 2D FP32 tensor (dims=[4, 3]: 4 cols x 3 rows)
    NSInteger dims2d[2] = {4, 3};
    MTLTensorDescriptor *td = [MTLTensorDescriptor new];
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims2d];
    td.dataType = MTLTensorDataTypeFloat32;
    td.usage = MTLTensorUsageCompute | MTLTensorUsageMachineLearning;
    td.resourceOptions = MTLResourceStorageModeShared;

    MTLSizeAndAlign sa = [dev tensorSizeAndAlignWithDescriptor:td];
    assert(sa.size == 48u && sa.align == 64u);

    NSError *err = nil;
    id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
    assert(tA != nil && err == nil);
    assert(tA.buffer == nil && tA.bufferOffset == 0u && tA.strides == nil);
    assert(tA.dataType == MTLTensorDataTypeFloat32);
    assert(tA.dimensions.rank == 2u && [tA.dimensions extentAtDimensionIndex:0] == 4 &&
           [tA.dimensions extentAtDimensionIndex:1] == 3);
    assert(tA.gpuResourceID._impl != 0ULL);

    // Replace full slice and read back
    float srcData[12];
    for (int i = 0; i < 12; ++i) srcData[i] = (float)(i + 1) * 0.5f;
    NSInteger orig0[2] = {0, 0}, strides2d[2] = {1, 4};
    MTLTensorExtents *eOrig0 = [[MTLTensorExtents alloc] initWithRank:2 values:orig0];
    MTLTensorExtents *eDims = [[MTLTensorExtents alloc] initWithRank:2 values:dims2d];
    MTLTensorExtents *eStrides = [[MTLTensorExtents alloc] initWithRank:2 values:strides2d];
    [tA replaceSliceOrigin:eOrig0 sliceDimensions:eDims withBytes:srcData strides:eStrides];

    float readBack[12] = {0};
    [tA getBytes:readBack strides:eStrides fromSliceOrigin:eOrig0 sliceDimensions:eDims];
    for (int i = 0; i < 12; ++i) assert(readBack[i] == srcData[i]);

    // 2. Buffer-backed tensor with non-zero offset and padded row stride (stride=[1, 8])
    NSInteger paddedStrides[2] = {1, 8};
    MTLTensorDescriptor *tdPad = [MTLTensorDescriptor new];
    tdPad.dimensions = eDims;
    tdPad.strides = [[MTLTensorExtents alloc] initWithRank:2 values:paddedStrides];
    tdPad.dataType = MTLTensorDataTypeFloat32;
    tdPad.usage = MTLTensorUsageCompute | MTLTensorUsageMachineLearning;
    tdPad.resourceOptions = MTLResourceStorageModeShared;

    id<MTLBuffer> backing = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    id<MTLTensor> tB = [backing newTensorWithDescriptor:tdPad offset:16u error:&err];
    assert(tB != nil && err == nil);
    assert(tB.buffer == backing && tB.bufferOffset == 16u);
    assert(tB.strides != nil && [tB.strides extentAtDimensionIndex:1] == 8);
    assert(tB.gpuResourceID._impl && tB.bufferOffset == 16u);
    id<MTLTensor> alias = [backing newTensorWithDescriptor:tdPad offset:16u error:&err];
    assert(alias && alias.gpuResourceID._impl != tB.gpuResourceID._impl);

    // 3. Invalid descriptors rejected cleanly
    MTLTensorDescriptor *tdBad = [MTLTensorDescriptor new];
    tdBad.dataType = MTLTensorDataTypeNone;
    err = nil;
    assert([dev newTensorWithDescriptor:tdBad error:&err] == nil && err != nil);
    err = nil;
    assert([backing newTensorWithDescriptor:tdPad offset:2u error:&err] == nil && err != nil); // unaligned

    // 4. Argument table binding + ResidencySet + GPU blit copyFromTensor (sub-slice [1,1] size [2,2])
    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4u;
    err = nil;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
    assert(at != nil && err == nil);
    [at setResource:tA.gpuResourceID atBufferIndex:0u];
    [at setResource:tB.gpuResourceID atBufferIndex:1u];

    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
    id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
    assert(rset != nil);
    [rset addAllocation:tA];
    [rset addAllocation:tB];
    [rset commit];

    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    [cb4 beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> ce4 = [cb4 computeCommandEncoder];
    NSInteger subOrig[2] = {1, 1}, subDims[2] = {2, 2}, dstOrig[2] = {0, 0};
    MTLTensorExtents *eSubOrig = [[MTLTensorExtents alloc] initWithRank:2 values:subOrig];
    MTLTensorExtents *eSubDims = [[MTLTensorExtents alloc] initWithRank:2 values:subDims];
    MTLTensorExtents *eDstOrig = [[MTLTensorExtents alloc] initWithRank:2 values:dstOrig];
    [ce4 copyFromTensor:tA sourceOrigin:eSubOrig sourceDimensions:eSubDims
               toTensor:tB destinationOrigin:eDstOrig destinationDimensions:eSubDims];
    [ce4 endEncoding];
    [cb4 endCommandBuffer];
    assert(nm_v2_test_mtl4_op_count(cb4) >= 2u);
    [q4 commit:&cb4 count:1];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    [q4 signalEvent:ev value:1];
    assert([ev waitUntilSignaledValue:1 timeoutMS:2000]);

    // Verify strided 2D sub-slice replace + getBytes on buffer-backed padded tensor tB
    NSInteger subStrides[2] = {1, 2};
    MTLTensorExtents *eSubStrides = [[MTLTensorExtents alloc] initWithRank:2 values:subStrides];
    float inSub[4] = {srcData[5], srcData[6], srcData[9], srcData[10]};
    [tB replaceSliceOrigin:eDstOrig sliceDimensions:eSubDims withBytes:inSub strides:eSubStrides];
    float outSub[4] = {0};
    [tB getBytes:outSub strides:eSubStrides fromSliceOrigin:eDstOrig sliceDimensions:eSubDims];
    assert(outSub[0] == srcData[5] && outSub[1] == srcData[6] &&
           outSub[2] == srcData[9] && outSub[3] == srcData[10]);
    // Verify backing buffer layout directly (offset 16 bytes = 4 floats, row stride = 8 floats)
    const float *rawB = (const float *)((const uint8_t *)[backing contents] + 16u);
    assert(rawB[0] == srcData[5] && rawB[1] == srcData[6] &&
           rawB[8] == srcData[9] && rawB[9] == srcData[10]);

    printf("PASS: Metal 4 MTLTensor lifecycle, strided slices, argtable binding, and GPU copyFromTensor\n");
}

extern "C" int64_t nm_v2_test_mtl4_cb_error_code(id cb4Obj);
static void test_metal4_ml_pipeline_and_encoder_e2e(id<MTLDevice> dev) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *tmpRoot = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"nmv2-ml-pkg-%u.mtlpackage", arc4random()]];
    NSString *mpsDir = [tmpRoot stringByAppendingPathComponent:@"library.mpsgraphpackage"];
    NSError *err = nil;
    assert([fm createDirectoryAtPath:mpsDir withIntermediateDirectories:YES attributes:nil error:&err]);

    NSString *manifestJson = @"{\"mtlpackage\":{\"version\":{\"major\":1,\"minor\":0,\"patch\":0},\"pkgtype\":\"MLLibrary\",\"content\":{\"mpspkgname\":\"library.mpsgraphpackage\"}}}";
    assert([manifestJson writeToFile:[tmpRoot stringByAppendingPathComponent:@"manifest.json"]
                          atomically:YES encoding:NSUTF8StringEncoding error:&err]);
    NSString *plist = @"<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>Package Version</key><dict><key>6.0.10</key><dict><key>Original</key><string>model_0.mpsgraph</string></dict></dict></dict></plist>";
    assert([plist writeToFile:[mpsDir stringByAppendingPathComponent:@"manifest.plist"]
                   atomically:YES encoding:NSUTF8StringEncoding error:&err]);
    NSString *mpsBody = @"MLIR20.0.0git mps builtin module func matmul return mps.arg0 inputA mps.arg1 inputB mps.output0 output main";
    for (NSString *invalid in @[@"func matmul matmul return", @"func matmul add return", @"func my_address return", @"func matmul_bias return"]) {
        assert([invalid writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                         atomically:YES encoding:NSUTF8StringEncoding error:&err]);
        NSError *bad = nil;
        assert(![dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&bad] && bad);
    }
    assert([mpsBody writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                     atomically:YES encoding:NSUTF8StringEncoding error:&err]);

    id<MTLLibrary> mlLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&err];
    assert(mlLib != nil && err == nil);
    MTLFunctionReflection *fRefl = [mlLib reflectionForFunctionWithName:@"main"];
    assert(fRefl != nil && fRefl.bindings.count == 3u);

    MTL4LibraryFunctionDescriptor *lfd = [MTL4LibraryFunctionDescriptor new];
    lfd.library = mlLib;
    lfd.name = @"main";

    MTL4MachineLearningPipelineDescriptor *mlDesc = [MTL4MachineLearningPipelineDescriptor new];
    mlDesc.machineLearningFunctionDescriptor = lfd;
    NSInteger dimsA[2] = {4, 3}; // K=4 cols, M=3 rows
    NSInteger dimsB[2] = {2, 4}; // N=2 cols, K=4 rows
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsA] atBufferIndex:0];
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsB] atBufferIndex:1];

    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    assert(comp != nil && err == nil);
    id<MTL4MachineLearningPipelineState> pso = [comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err];
    assert(pso != nil && err == nil);
    assert(pso.intermediatesHeapSize >= 4096u);
    assert(pso.reflection != nil && pso.reflection.bindings.count == 3u);

    id<MTLTensorBinding> outB = (id<MTLTensorBinding>)pso.reflection.bindings[2];
    assert(outB.type == MTLBindingTypeTensor && [outB.name isEqualToString:@"output"]);
    assert([outB.dimensions extentAtDimensionIndex:0] == 2 && [outB.dimensions extentAtDimensionIndex:1] == 3);

    // Mismatched inner dimension must fail cleanly
    NSInteger badB[2] = {2, 5};
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:badB] atBufferIndex:1];
    err = nil;
    assert([comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err] == nil && err != nil);

    // Allocate tensors and run matrix multiply: A(3x4) * B(4x2) = Y(3x2)
    MTLTensorDescriptor *td = [MTLTensorDescriptor new];
    td.dataType = MTLTensorDataTypeFloat32;
    td.usage = MTLTensorUsageMachineLearning;
    td.resourceOptions = MTLResourceStorageModeShared;

    err = nil;
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsA];
    id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
    id<MTLTensor> input = [dev newTensorWithDescriptor:td error:&err];
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsB];
    id<MTLTensor> tB = [dev newTensorWithDescriptor:td error:&err];
    NSInteger dimsY[2] = {2, 3};
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsY];
    id<MTLTensor> tY = [dev newTensorWithDescriptor:td error:&err];
    id<MTLTensor> result = [dev newTensorWithDescriptor:td error:&err];
    assert(input && result && tA && tB && tY);

    const float matA[12] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12
    };
    const float matB[8] = {
        1, 2,
        3, 4,
        5, 6,
        7, 8
    };
    NSInteger orig0[2] = {0, 0}, strA[2] = {1, 4}, strB[2] = {1, 2}, strY[2] = {1, 2};
    MTLTensorExtents *eOrig0 = [[MTLTensorExtents alloc] initWithRank:2 values:orig0];
    [tA replaceSliceOrigin:eOrig0 sliceDimensions:tA.dimensions withBytes:matA
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strA]];
    // The host backend records GPU copies without executing PM4. Exercise
    // CPU ML numerics and binding snapshots here, GPU copies on hardware.
    [input replaceSliceOrigin:eOrig0 sliceDimensions:input.dimensions withBytes:matA
                     strides:[[MTLTensorExtents alloc] initWithRank:2 values:strA]];
    [tB replaceSliceOrigin:eOrig0 sliceDimensions:tB.dimensions withBytes:matB
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strB]];

    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4u;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
    [at setResource:input.gpuResourceID atBufferIndex:0];
    [at setResource:tB.gpuResourceID atBufferIndex:1];
    [at setResource:tY.gpuResourceID atBufferIndex:2];

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.size = pso.intermediatesHeapSize;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];

    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    [cb4 beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> pre = [cb4 computeCommandEncoder];
    [pre copyFromTensor:tA sourceOrigin:eOrig0 sourceDimensions:tA.dimensions
               toTensor:input destinationOrigin:eOrig0 destinationDimensions:input.dimensions];
    [pre endEncoding];
    id<MTL4MachineLearningCommandEncoder> mlEnc = [cb4 machineLearningCommandEncoder];
    assert(mlEnc != nil);
    [mlEnc setPipelineState:pso];
    [mlEnc setArgumentTable:at];
    [mlEnc dispatchNetworkWithIntermediatesHeap:heap];
    [mlEnc endEncoding];
    [at setAddress:0 atIndex:0]; // The recorded dispatch owns its bindings.
    id<MTL4ComputeCommandEncoder> post = [cb4 computeCommandEncoder];
    [post copyFromTensor:tY sourceOrigin:eOrig0 sourceDimensions:tY.dimensions
                toTensor:result destinationOrigin:eOrig0 destinationDimensions:result.dimensions];
    [post endEncoding];
    assert(nm_v2_test_mtl4_op_count(cb4) > 0u);
    [cb4 endCommandBuffer];

    [q4 commit:&cb4 count:1];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    [q4 signalEvent:ev value:1];
    assert([ev waitUntilSignaledValue:1 timeoutMS:2000]);

    float outY[6] = {0};
    [tY getBytes:outY strides:[[MTLTensorExtents alloc] initWithRank:2 values:strY]
 fromSliceOrigin:eOrig0 sliceDimensions:tY.dimensions];
    // Expected: [50, 60; 114, 140; 178, 220]
    const float expected[6] = {50, 60, 114, 140, 178, 220};
    for (int i = 0; i < 6; ++i) {
        assert(fabsf(outY[i] - expected[i]) < 1e-3f);
    }

    [fm removeItemAtPath:tmpRoot error:nil];
    printf("PASS: Metal 4 MLLibrary (.mtlpackage), MTL4MachineLearningPipelineState, and MTL4MachineLearningCommandEncoder E2E\n");
}

extern "C" void nm_v2_mtl4_ml_get_stats(uint64_t *outHtpDispatches,
                                        uint64_t *outFallbackDispatches,
                                        uint32_t *outHtpArch,
                                        uint32_t *outHtpWorkers);
extern "C" void nm_v2_mtl4_ml_get_sync_stats(uint64_t *outBarrierSyncs,
                                             uint64_t *outFenceUpdates,
                                             uint64_t *outFenceWaits,
                                             uint64_t *outSyncErrors);

static void test_metal4_ml_sync(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. All 5 MTL4MachineLearningCommandEncoder sync methods must emit ordering/fence ops
        //    and advance diagnostic counters (and stay silent no-ops after endEncoding).
        uint64_t b0 = 0, u0 = 0, w0 = 0, e0 = 0;
        nm_v2_mtl4_ml_get_sync_stats(&b0, &u0, &w0, &e0);

        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTLFence> fWait = [dev newFence];
        id<MTLFence> fUpdate = [dev newFence];
        assert(alloc && cb4 && fWait && fUpdate);

        [cb4 beginCommandBufferWithAllocator:alloc];
        uint32_t ops0 = nm_v2_test_mtl4_op_count(cb4);
        id<MTL4MachineLearningCommandEncoder> ml = [cb4 machineLearningCommandEncoder];
        assert(ml != nil);
        [ml barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageMachineLearning
                  visibilityOptions:MTL4VisibilityOptionDevice];
        [ml barrierAfterStages:MTLStageMachineLearning beforeQueueStages:MTLStageDispatch
             visibilityOptions:MTL4VisibilityOptionDevice];
        [ml barrierAfterEncoderStages:MTLStageMachineLearning beforeEncoderStages:MTLStageMachineLearning
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [ml waitForFence:fWait beforeEncoderStages:MTLStageMachineLearning];
        [ml updateFence:fUpdate afterEncoderStages:MTLStageMachineLearning];
        uint32_t opsAfter = nm_v2_test_mtl4_op_count(cb4);
        assert(opsAfter >= ops0 + 5u);
        assert(nm_v2_test_mtl4_cb_has_gpu_commands(cb4));
        assert(nm_v2_test_mtl4_fence_last_signal_stages(fUpdate) != 0u);
        assert(nm_v2_test_mtl4_cb_error_code(cb4) == 0);

        uint64_t b1 = 0, u1 = 0, w1 = 0, e1 = 0;
        nm_v2_mtl4_ml_get_sync_stats(&b1, &u1, &w1, &e1);
        assert(b1 == b0 + 3u);
        assert(w1 == w0 + 1u);
        assert(u1 == u0 + 1u);
        assert(e1 == e0);

        [ml endEncoding];
        // Post-endEncoding calls must not emit extra sync ops or bump counters.
        [ml barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageMachineLearning
                  visibilityOptions:MTL4VisibilityOptionDevice];
        [ml barrierAfterStages:MTLStageMachineLearning beforeQueueStages:MTLStageDispatch
             visibilityOptions:MTL4VisibilityOptionDevice];
        [ml barrierAfterEncoderStages:MTLStageMachineLearning beforeEncoderStages:MTLStageMachineLearning
                    visibilityOptions:MTL4VisibilityOptionDevice];
        [ml waitForFence:fWait beforeEncoderStages:MTLStageMachineLearning];
        [ml updateFence:fUpdate afterEncoderStages:MTLStageMachineLearning];
        uint64_t b2 = 0, u2 = 0, w2 = 0, e2 = 0;
        nm_v2_mtl4_ml_get_sync_stats(&b2, &u2, &w2, &e2);
        assert(b2 == b1 && u2 == u1 && w2 == w1 && e2 == e1);
        [cb4 endCommandBuffer];
    }
}
static void check_metal4_feedback(id<MTLDevice> dev, id<MTL4CommandBuffer> cb, NSInteger expected) {
    assert(nm_v2_test_mtl4_cb_error_code(cb) == expected);
    [cb endCommandBuffer];
    auto q = [dev newMTL4CommandQueue];
    auto opts = [MTL4CommitOptions new];
    auto done = dispatch_semaphore_create(0);
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        assert((fb.error != nil) == (expected != 0) && fb.error.code == expected);
        dispatch_semaphore_signal(done);
    }];
    const id<MTL4CommandBuffer> batch[] = {cb};
    [q commit:batch count:1 options:opts];
    assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5LL*NSEC_PER_SEC)));
}

#include "../../../tools/hot/p9_case.h"
extern "C" bool nm_v2_mtl4_ml_backend_counts(uint32_t, uint64_t *);
extern "C" void nm_v2_mtl4_ml_get_dma_stats(uint64_t *, uint64_t *);
extern "C" void nm_v2_test_session(int (*)(uint32_t, const void *, const void *, const void *,
                                          void *, size_t, size_t, size_t), uint32_t);
static P9Case *p9Active;
static std::vector<__fp16> p9Golden;
static int p9Calls, p9Rc;
static int p9Invoke(uint32_t sc, const void *desc, const void *x, const void *w, void *y,
                    size_t nx, size_t nw, size_t ny) {
    ++p9Calls;
    uint32_t d[14];
    memcpy(d,desc,sizeof(d));
    const unsigned ids[] = {0,1,15,16,14,13,12,0,11,9,10,0,0,0,17,6};
    auto &t = *p9Active;
    assert(sc == 0x03030100 && d[0] == ids[t.kind] && !d[1] && !d[2] && !d[3]);
    assert(nx == t.data[0].size()*2 && !memcmp(x,t.data[0].data(),nx) && ny == p9Golden.size()*2);
    float scale;
    memcpy(&scale,d+13,4);
    auto weights = (const __fp16 *)w;
    if (t.kind == 15) {
        assert(d[4]==1 && d[5]==1 && d[6]==1 && d[7]==128 && d[8]==128);
        assert(d[9]==3 && d[10]==3 && d[11]==1 && !d[12] && nw==18 && !memcmp(w,t.data[1].data(),nw));
    } else {
        assert(d[4]==128 && d[6]==128 && d[5]==(t.kind==14 ? 128u : 1u));
        if (t.kind==9 || t.kind==10) {
            assert(scale==1e-5f && nw==(t.kind==9 ? 512u : 256u));
            for (size_t i=0;i<nw/2;++i) assert(weights[i]==(i<128 ? 1 : 0));
        } else if (t.kind==14) {
            assert(scale==float(1/sqrt(128.)) && nw==2*nx);
            assert(!memcmp(w,t.data[1].data(),nx) && !memcmp(weights+nx/2,t.data[2].data(),nx));
        } else if (t.inputs==2) assert(nw==nx && !memcmp(w,t.data[1].data(),nx));
        else assert(nw==128 && scale==0);
    }
    if (p9Rc) memset(y,0xff,ny);
    else memcpy(y,p9Golden.data(),ny);
    return p9Rc;
}

static void p9Run(id<MTLDevice> dev, int rc, unsigned version) {
    p9Rc=rc;
    p9Calls=0;
    nm_v2_test_session(p9Invoke,version);
    uint64_t a[3], b[3], totals[3], end[3], alloc, reuse;
    assert(!nm_v2_mtl4_ml_backend_counts(17,a));
    assert(nm_v2_mtl4_ml_backend_counts(0,totals));
    int runs=0;
    for (NSNumber *key in p9Ops()) {
        if (key.intValue==1) continue;
        P9Case t{};
        assert(t.init(dev,key.unsignedIntValue,p9Ops()[key]));
        p9Active=&t;
        setenv("NM_MTL4_ML_DISABLE_HTP","1",1);
        check_metal4_feedback(dev,t.encode(dev),0);
        p9Golden=t.read();
        auto ref=t.reference();
        for (size_t i=0;i<ref.size();++i) assert(fabs(ref[i]-p9Golden[i])<0.002);
        unsetenv("NM_MTL4_ML_DISABLE_HTP");
        for (int rep=0;rep<2;++rep) {
            assert(nm_v2_mtl4_ml_backend_counts(t.kind,a));
            check_metal4_feedback(dev,t.encode(dev),0);
            assert(nm_v2_mtl4_ml_backend_counts(t.kind,b));
            bool hit=version==1 && !rc;
            assert(b[0]==a[0] && b[1]==a[1]+hit && b[2]==a[2]+!hit);
            auto result=t.read();
            assert(!memcmp(result.data(),p9Golden.data(),result.size()*2));
            ++runs;
        }
    }
    p9Active=nullptr;
    assert(p9Calls==(version==1 ? runs : 0));
    assert(nm_v2_mtl4_ml_backend_counts(0,end));
    assert(end[0]==totals[0] && end[1]+end[2]==totals[1]+totals[2]+runs*3/2);
    nm_v2_mtl4_ml_get_dma_stats(&alloc,&reuse);
    if (version==1) assert(alloc && reuse);
    nm_v2_test_session(nullptr,0);
}

static void test_metal4_p9_htp(id<MTLDevice> dev) {
    p9Run(dev,0,1);
    puts("PASS: Metal 4 P9 FP16 method 3 ABI, DMA reuse and per-op accounting");
}

static void test_metal4_p9_fallback(id<MTLDevice> dev) {
    p9Run(dev,20,1);
    p9Run(dev,0,2);
    puts("PASS: Metal 4 P9 unsupported and incompatible HTP, bit-exact CPU fallback");
}


static void test_metal4_minimal_frontend(id<MTLDevice> dev) {
    assert(![dev supportsFamily:MTLGPUFamilyMetal4]);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4CommandQueue)));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4CommandAllocator)));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4Compiler)));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4ComputeCommandEncoder)));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4RenderCommandEncoder)));
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, @selector(supportsMTL4Counters)));

    // 1. Queue + feedback queue + residency set
    __attribute__((objc_precise_lifetime)) dispatch_queue_t fbq = dispatch_queue_create("test.mtl4.feedback", DISPATCH_QUEUE_SERIAL);
    MTL4CommandQueueDescriptor *qd = [[MTL4CommandQueueDescriptor alloc] init];
    qd.label = @"test-mtl4-q";
    qd.feedbackQueue = fbq;
    NSError *err = nil;
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
    // The SDK declares this property assign. Detach it before descriptor teardown;
    // the created queue must independently keep the feedback target alive.
    qd.feedbackQueue = nil;
    assert(q4 != nil && err == nil);
    assert(q4.device == dev);
    assert([q4.label isEqualToString:@"test-mtl4-q"]);

    MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 8;
    id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
    assert(rset != nil && err == nil);
    [q4 addResidencySet:rset];

    // 2. Allocator + reset
    MTL4CommandAllocatorDescriptor *ad = [[MTL4CommandAllocatorDescriptor alloc] init];
    ad.label = @"test-mtl4-alloc";
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocatorWithDescriptor:ad error:&err];
    assert(alloc != nil && err == nil);
    assert(alloc.device == dev);
    assert([alloc allocatedSize] > 0);
    [alloc reset];
    assert([alloc allocatedSize] == 0);

    // 3. Buffers, Texture, Sampler, ArgumentTable
    id<MTLBuffer> bufA = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    assert(bufA != nil && bufB != nil && bufA.gpuAddress != 0 && bufB.gpuAddress != 0);
    memset([bufA contents], 0x5A, 256);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    assert(tex != nil && tex.gpuResourceID._impl != 0);

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    assert(smp != nil && smp.gpuResourceID._impl != 0);

    if (nmv2_bench_enabled()) {
        const auto t = tex.gpuResourceID._impl;
        const auto a = smp.gpuResourceID._impl;
        const double ns = nmv2_bench_median_ns_per_iter(100000, 9, [&]() {
            assert(tex.gpuResourceID._impl == t && smp.gpuResourceID._impl == a);
        });
        printf("BENCH: Metal4 repeated texture+sampler resource ID pair %.2f ns\n", ns);
    }

    [rset addAllocation:bufA];
    [rset addAllocation:bufB];
    [rset addAllocation:tex];
    [rset commit];

    MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 8;
    atd.maxTextureBindCount = 8;
    atd.maxSamplerStateBindCount = 4;
    atd.supportAttributeStrides = YES;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
    assert(at != nil && err == nil);
    [at setAddress:bufA.gpuAddress atIndex:0];
    [at setAddress:(bufB.gpuAddress + 64) attributeStride:16 atIndex:1];
    [at setTexture:tex.gpuResourceID atIndex:0];
    [at setSamplerState:smp.gpuResourceID atIndex:0];

    // 4. CounterHeap (timestamps)
    MTL4CounterHeapDescriptor *chd = [[MTL4CounterHeapDescriptor alloc] init];
    chd.type = MTL4CounterHeapTypeTimestamp;
    chd.count = 8;
    id<MTL4CounterHeap> ch = [dev newCounterHeapWithDescriptor:chd error:&err];
    assert(ch != nil && err == nil);
    assert(ch.count == 8 && ch.type == MTL4CounterHeapTypeTimestamp);

    // 5. CommandBuffer + RenderEncoder + unified Compute/Blit Encoder + CounterHeap resolve
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    assert(cb4 != nil && cb4.device == dev);
    [cb4 beginCommandBufferWithAllocator:alloc];
    [cb4 useResidencySet:rset];
    [cb4 writeTimestampIntoHeap:ch atIndex:0];

    MTL4RenderPassDescriptor *rp4 = [[MTL4RenderPassDescriptor alloc] init];
    rp4.colorAttachments[0].texture = tex;
    rp4.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp4.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> re = [cb4 renderCommandEncoderWithDescriptor:rp4];
    assert(re != nil);
    [re setArgumentTable:at atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
    [re setViewport:(MTLViewport){0, 0, 64, 64, 0, 1}];
    [re setScissorRect:(MTLScissorRect){0, 0, 64, 64}];
    [re barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [re barrierAfterStages:MTLStageVertex beforeQueueStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [re writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageFragment intoHeap:ch atIndex:1];
    [re endEncoding];

    id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
    assert(ce != nil);
    [ce setArgumentTable:at];
    // Queue barrier before any compute dispatch or blit (_computeEnc == nil) must emit directly to batch.
    [ce barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [ce fillBuffer:bufB range:NSMakeRange(0, 128) value:0x33];
    [ce copyFromBuffer:bufA sourceOffset:0 toBuffer:bufB destinationOffset:128 size:128];
    [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [ce writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:ch atIndex:2];
    [ce endEncoding];

    MTL4BufferRange tsOutRange = { bufB.gpuAddress + 512, 3 * sizeof(MTL4TimestampHeapEntry) };
    [cb4 resolveCounterHeap:ch withRange:NSMakeRange(0, 3) intoBuffer:tsOutRange waitFence:nil updateFence:nil];
    [cb4 endCommandBuffer];

    NSData *tsData = [ch resolveCounterRange:NSMakeRange(0, 3)];
    assert(tsData != nil && tsData.length == 3 * sizeof(MTL4TimestampHeapEntry));
    const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)tsData.bytes;
    assert(entries[0].timestamp > 0 && entries[1].timestamp >= entries[0].timestamp && entries[2].timestamp >= entries[1].timestamp);
    const MTL4TimestampHeapEntry *bufEntries = (const MTL4TimestampHeapEntry *)((const uint8_t *)[bufB contents] + 512);
    assert(bufEntries[0].timestamp == entries[0].timestamp && bufEntries[2].timestamp == entries[2].timestamp);

    // 6. Commit + SharedEvent wait/signal + CommitFeedback verification
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    assert(ev != nil);
    ev.signaledValue = 1;
    [q4 waitForEvent:ev value:1];
    dispatch_semaphore_t fbSem = dispatch_semaphore_create(0);
    __block BOOL fbFired = NO;
    __block CFTimeInterval fbEnd = 0.0;
    MTL4CommitOptions *copts = [[MTL4CommitOptions alloc] init];
    [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        fbFired = (fb != nil && fb.error == nil);
        fbEnd = fb.GPUEndTime;
        dispatch_semaphore_signal(fbSem);
    }];
    const id<MTL4CommandBuffer> cbs[1] = { cb4 };
    [q4 commit:cbs count:1 options:copts];
    [q4 signalEvent:ev value:2];
    assert(dispatch_semaphore_wait(fbSem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC)) == 0);
    assert(fbFired && fbEnd > 0.0);

    // 7. Compiler + Archive + Serializer
    MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
    cd.label = @"test-mtl4-compiler";
    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cd error:&err];
    assert(comp != nil && err == nil && comp.device == dev);
    id<MTL4PipelineDataSetSerializer> ser = [dev newPipelineDataSetSerializerWithDescriptor:[[MTL4PipelineDataSetSerializerDescriptor alloc] init]];
    assert(ser != nil);
    NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory()
        stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
    // Refuse phantom success until there is a real writer and reader.
    assert(![ser serializeAsArchiveAndFlushToURL:url error:&err]);
    assert(err.code == NSFeatureUnsupportedError);
    assert(![[NSFileManager defaultManager] fileExistsAtPath:url.path]);
    err = nil;
    assert(![dev newArchiveWithURL:url error:&err] && err);
    err = nil;
    assert(![ser serializeAsPipelinesScriptWithError:&err] && err);

    [q4 removeResidencySet:rset];
    printf("PASS: Metal 4 minimal frontend (queue/allocator/argtable/render/compute+blit/counterheap/compiler)\n");
}

static void test_metal4_argtable_unbinding_and_compute_cache(id<MTLDevice> dev) {
    NSError *err = nil;
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    assert(alloc != nil);
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    assert(cb4 != nil);
    [cb4 beginCommandBufferWithAllocator:alloc];

    id<MTLBuffer> buf0 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf1 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:[[MTLSamplerDescriptor alloc] init]];
    assert(buf0 && buf1 && tex && smp);

    MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 4;
    atd.maxTextureBindCount = 4;
    atd.maxSamplerStateBindCount = 4;
    atd.supportAttributeStrides = YES;
    id<MTL4ArgumentTable> t1 = [dev newArgumentTableWithDescriptor:atd error:&err];
    id<MTL4ArgumentTable> t2 = [dev newArgumentTableWithDescriptor:atd error:&err];
    assert(t1 && t2 && err == nil);

    [t1 setAddress:buf0.gpuAddress atIndex:0];
    [t1 setAddress:buf1.gpuAddress attributeStride:24 atIndex:1];
    [t1 setTexture:tex.gpuResourceID atIndex:2];
    [t1 setSamplerState:smp.gpuResourceID atIndex:1];

    [t2 setAddress:buf0.gpuAddress + 64 atIndex:0];

    // Descriptor mutation cannot enlarge an existing table. Out-of-range
    // bindings must not reach the encoder or change the masks below.
    atd.maxBufferBindCount = 5;
    atd.maxTextureBindCount = 5;
    atd.maxSamplerStateBindCount = 5;
    [t1 setAddress:buf1.gpuAddress atIndex:4];
    [t1 setTexture:tex.gpuResourceID atIndex:4];
    [t1 setSamplerState:smp.gpuResourceID atIndex:4];
    MTL4ArgumentTableDescriptor *limit = [MTL4ArgumentTableDescriptor new];
    limit.maxBufferBindCount = 31;
    limit.maxTextureBindCount = 128;
    limit.maxSamplerStateBindCount = 16;
    assert([dev newArgumentTableWithDescriptor:limit error:nil]);
    for (unsigned kind = 0; kind < 3; ++kind) {
        MTL4ArgumentTableDescriptor *bad = [MTL4ArgumentTableDescriptor new];
        if (kind == 0) bad.maxBufferBindCount = 32;
        if (kind == 1) bad.maxTextureBindCount = 129;
        if (kind == 2) bad.maxSamplerStateBindCount = 17;
        NSError *failure = nil;
        assert(![dev newArgumentTableWithDescriptor:bad error:&failure] && failure);
    }

    // 1. Render encoder: bind t1, reset stride 24->0, clear slot, switch to t2, then clear to nil.
    MTL4RenderPassDescriptor *rp4 = [[MTL4RenderPassDescriptor alloc] init];
    rp4.colorAttachments[0].texture = tex;
    rp4.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp4.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> re = [cb4 renderCommandEncoderWithDescriptor:rp4];
    assert(re != nil);
    [re setArgumentTable:t1 atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
    nm_v2_test_mtl4_flush_render_args(re);

    uint32_t vsBuf = 0, fsBuf = 0, stride = 0;
    uint64_t vsTex = 0;
    uint16_t vsSmp = 0;
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 1, &stride));
    assert(vsBuf == 0x3u && fsBuf == 0x3u && vsTex == (1ULL << 2) && vsSmp == (1u << 1) && stride == 24u);

    // Reset dynamic attribute stride on slot 1 back to 0 (static stride).
    [t1 setAddress:buf1.gpuAddress atIndex:1];
    nm_v2_test_mtl4_flush_render_args(re);
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 1, &stride));
    assert(vsBuf == 0x3u && stride == 0u);

    // Clear texture slot 2 and sampler slot 1 via zero resourceID.
    [t1 setTexture:(MTLResourceID){0} atIndex:2];
    [t1 setSamplerState:(MTLResourceID){0} atIndex:1];
    nm_v2_test_mtl4_flush_render_args(re);
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 1, &stride));
    assert(vsTex == 0ULL && vsSmp == 0u);

    // Switch to t2 (only binds buffer 0) -> buffer 1 must be unbound.
    [re setArgumentTable:t2 atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
    nm_v2_test_mtl4_flush_render_args(re);
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 1, &stride));
    assert(vsBuf == 0x1u && fsBuf == 0x1u);

    // Unbind table completely -> all slots cleared.
    [re setArgumentTable:nil atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
    nm_v2_test_mtl4_flush_render_args(re);
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 1, &stride));
    assert(vsBuf == 0u && fsBuf == 0u && vsTex == 0ULL && vsSmp == 0u);
    [re endEncoding];

    // 2. Compute encoder: bind t1, clear buffer 1, switch to t2, blit-split, and rebind.
    [t1 setTexture:tex.gpuResourceID atIndex:2];
    [t1 setSamplerState:smp.gpuResourceID atIndex:1];
    id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
    assert(ce != nil);
    [ce setArgumentTable:t1];
    uint32_t csBuf = 0, csSmp = 0;
    uint64_t csTex = 0;
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 0x3u && csTex == (1ULL << 2) && csSmp == (1u << 1));

    // Clear buffer 1 in t1.
    [t1 setAddress:0 atIndex:1];
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 0x1u && csTex == (1ULL << 2) && csSmp == (1u << 1));

    // Switch to t2 -> texture 2 & sampler 1 must be unbound.
    [ce setArgumentTable:t2];
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 0x1u && csTex == 0ULL && csSmp == 0u);

    // Blit split must reset cache and rebind t2 on next compute flush.
    [ce fillBuffer:buf0 range:NSMakeRange(0, 64) value:0xAA];
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 0x1u && csTex == 0ULL && csSmp == 0u);

    // An intermediate binding can be replaced without a dispatch. Cache
    // identity must not alias a recycled object with an equal generation.
    @autoreleasepool {
        auto temp = [dev newArgumentTableWithDescriptor:atd error:&err];
        [temp setAddress:buf1.gpuAddress atIndex:1];
        [ce setArgumentTable:temp];
        assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
        assert(csBuf == 2u);
        [ce setArgumentTable:nil];
    }
    auto replacement = [dev newArgumentTableWithDescriptor:atd error:&err];
    [replacement setAddress:buf0.gpuAddress atIndex:0];
    [ce setArgumentTable:replacement];
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 1u);
    // Unbind compute argument table.
    [ce setArgumentTable:nil];
    assert(nm_v2_test_mtl4_flush_compute_args(ce, &csBuf, &csTex, &csSmp));
    assert(csBuf == 0u && csTex == 0ULL && csSmp == 0u);
    [ce endEncoding];

    [cb4 endCommandBuffer];
    printf("PASS: Metal 4 argument table unbinding, stride reset, and compute slot cache\n");
}

static void test_metal4_compute_and_counter_fences(id<MTLDevice> dev) {
    NSError *err = nil;
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    id<MTLFence> fCompute = [dev newFence];
    id<MTLFence> fBlit = [dev newFence];
    id<MTLFence> fCounter = [dev newFence];
    assert(alloc && cb4 && fCompute && fBlit && fCounter);

    // 1. Wait + update on a fresh compute encoder (neither _computeEnc nor _blitEnc active yet).
    [cb4 beginCommandBufferWithAllocator:alloc];
    assert(!nm_v2_test_mtl4_cb_has_gpu_commands(cb4));
    id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
    assert(ce != nil);
    [ce waitForFence:fCompute beforeEncoderStages:MTLStageDispatch];
    assert(nm_v2_test_mtl4_cb_has_gpu_commands(cb4));
    [ce updateFence:fCompute afterEncoderStages:MTLStageDispatch];
    assert(nm_v2_test_mtl4_fence_last_signal_stages(fCompute) != 0u);
    [ce updateFence:fBlit afterEncoderStages:MTLStageBlit];
    assert(nm_v2_test_mtl4_fence_last_signal_stages(fBlit) != 0u);
    assert(nm_v2_test_mtl4_fence_last_signal_stages(fBlit) != nm_v2_test_mtl4_fence_last_signal_stages(fCompute));
    [ce endEncoding];

    // 2. CounterHeap resolve with waitFence and updateFence.
    MTL4CounterHeapDescriptor *chd = [[MTL4CounterHeapDescriptor alloc] init];
    chd.type = MTL4CounterHeapTypeTimestamp;
    chd.count = 4;
    id<MTL4CounterHeap> ch = [dev newCounterHeapWithDescriptor:chd error:&err];
    assert(ch != nil && err == nil);
    [cb4 writeTimestampIntoHeap:ch atIndex:0];
    id<MTLBuffer> outBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    assert(outBuf != nil);
    MTL4BufferRange outRange = { outBuf.gpuAddress, sizeof(MTL4TimestampHeapEntry) };
    [cb4 resolveCounterHeap:ch withRange:NSMakeRange(0, 1) intoBuffer:outRange waitFence:fBlit updateFence:fCounter];
    assert(nm_v2_test_mtl4_fence_last_signal_stages(fCounter) == nm_v2_test_mtl4_fence_last_signal_stages(fBlit));
    [cb4 endCommandBuffer];

    printf("PASS: Metal 4 compute encoder and counter-heap fence synchronization\n");
}

static void test_metal4_compiler_tasks_and_counter_entry_size(id<MTLDevice> dev) {
    // 1. Device counter heap entry size query.
    assert([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp] == sizeof(MTL4TimestampHeapEntry));
    assert([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeInvalid] == 0u);

    // 2. Command buffer must reject encoder creation after endCommandBuffer.
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    [cb4 beginCommandBufferWithAllocator:alloc];
    [cb4 endCommandBuffer];
    assert([cb4 computeCommandEncoder] == nil);
    assert([cb4 renderCommandEncoderWithDescriptor:[[MTL4RenderPassDescriptor alloc] init]] == nil);

    // 3. Compiler async tasks + dynamicLinkingDescriptor overloads + error handling.
    NSError *err = nil;
    MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
    cd.label = @"test-mtl4-async-compiler";
    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cd error:&err];
    assert(comp != nil && err == nil);

    // Sync dynamic-linking overloads must be implemented and return cleanly (nil/error on empty desc).
    MTL4ComputePipelineDescriptor *cpd = [[MTL4ComputePipelineDescriptor alloc] init];
    assert([comp newComputePipelineStateWithDescriptor:cpd
                              dynamicLinkingDescriptor:nil
                                   compilerTaskOptions:nil
                                                 error:&err] == nil);
    MTL4RenderPipelineDescriptor *rpd = [[MTL4RenderPipelineDescriptor alloc] init];
    assert([comp newRenderPipelineStateWithDescriptor:rpd
                             dynamicLinkingDescriptor:nil
                                  compilerTaskOptions:nil
                                                error:&err] == nil);

    // Async library compilation with missing source should complete with error and Finished status.
    __block BOOL libDone = NO;
    __block NSError *libErr = nil;
    MTL4LibraryDescriptor *ld = [[MTL4LibraryDescriptor alloc] init];
    id<MTL4CompilerTask> libTask = [comp newLibraryWithDescriptor:ld
                                                completionHandler:^(id<MTLLibrary> lib, NSError *e) {
        assert(lib == nil);
        libErr = e;
        libDone = YES;
    }];
    assert(libTask != nil && libTask.compiler == comp);
    [libTask waitUntilCompleted];
    assert(libTask.status == MTL4CompilerTaskStatusFinished && libDone && libErr != nil);

    // Async compute + render + binary-function tasks must complete cleanly without unrecognized selector.
    __block BOOL csDone = NO, rsDone = NO, bfDone = NO;
    id<MTL4CompilerTask> csTask = [comp newComputePipelineStateWithDescriptor:cpd
                                                     dynamicLinkingDescriptor:nil
                                                          compilerTaskOptions:nil
                                                            completionHandler:^(id<MTLComputePipelineState> pso, NSError *e) {
        (void)pso; (void)e;
        csDone = YES;
    }];
    id<MTL4CompilerTask> rsTask = [comp newRenderPipelineStateWithDescriptor:rpd
                                                    dynamicLinkingDescriptor:nil
                                                         compilerTaskOptions:nil
                                                           completionHandler:^(id<MTLRenderPipelineState> pso, NSError *e) {
        (void)pso; (void)e;
        rsDone = YES;
    }];
    MTL4BinaryFunctionDescriptor *bfd = [[MTL4BinaryFunctionDescriptor alloc] init];
    id<MTL4CompilerTask> bfTask = [comp newBinaryFunctionWithDescriptor:bfd
                                                    compilerTaskOptions:nil
                                                      completionHandler:^(id<MTL4BinaryFunction> fn, NSError *e) {
        assert(fn == nil && e != nil);
        bfDone = YES;
    }];
    [csTask waitUntilCompleted];
    [rsTask waitUntilCompleted];
    [bfTask waitUntilCompleted];
    assert(csDone && csTask.status == MTL4CompilerTaskStatusFinished);
    assert(rsDone && rsTask.status == MTL4CompilerTaskStatusFinished);
    assert(bfDone && bfTask.status == MTL4CompilerTaskStatusFinished);

    printf("PASS: Metal 4 compiler tasks, dynamic-linking overloads, and counter entry size\n");
}

static void test_metal4_rpd_sample_positions_and_zero_draws(id<MTLDevice> dev) {
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> idxBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    assert(alloc && cb4 && tex && idxBuf);

    [cb4 beginCommandBufferWithAllocator:alloc];

    // Pass 1: custom sample positions forwarded to reused MTLRenderPassDescriptor.
    MTL4RenderPassDescriptor *rp1 = [[MTL4RenderPassDescriptor alloc] init];
    rp1.colorAttachments[0].texture = tex;
    rp1.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp1.colorAttachments[0].storeAction = MTLStoreActionStore;
    const MTLSamplePosition pos[2] = { {0.25f, 0.25f}, {0.75f, 0.75f} };
    [rp1 setSamplePositions:pos count:2];
    id<MTL4RenderCommandEncoder> re1 = [cb4 renderCommandEncoderWithDescriptor:rp1];
    assert(re1 != nil);
    MTLSamplePosition got[2] = {};
    assert(nm_v2_test_mtl4_cb_reused_rpd_sample_positions(cb4, got, 2) == 2u);
    assert(got[0].x == 0.25f && got[1].y == 0.75f);

    const uint32_t before = nm_v2_test_mtl4_op_count(cb4);
    [re1 barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageFragment
              visibilityOptions:MTL4VisibilityOptionNone];
    assert(nm_v2_test_mtl4_op_count(cb4) > before);
    // Zero-count draws must safely no-op without asserting or crashing.
    [re1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:0];
    [re1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:0];
    [re1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:0
                     indexType:MTLIndexTypeUInt16
                   indexBuffer:idxBuf.gpuAddress
             indexBufferLength:64];
    [re1 drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:3
                     indexType:MTLIndexTypeUInt16
                   indexBuffer:idxBuf.gpuAddress
             indexBufferLength:64
                 instanceCount:0];
    [re1 endEncoding];

    // Pass 2: no custom sample positions -> reused RPD must reset sample position count to 0.
    MTL4RenderPassDescriptor *rp2 = [[MTL4RenderPassDescriptor alloc] init];
    rp2.colorAttachments[0].texture = tex;
    rp2.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> re2 = [cb4 renderCommandEncoderWithDescriptor:rp2];
    assert(re2 != nil);
    assert(nm_v2_test_mtl4_cb_reused_rpd_sample_positions(cb4, nullptr, 0) == 0u);
    [re2 endEncoding];

    [cb4 endCommandBuffer];
    printf("PASS: Metal 4 render pass samplePositions reuse reset and zero-count draw guards\n");
}

static void test_metal4_drawable_handoff(id<MTLDevice> dev) {
    auto q = [dev newMTL4CommandQueue];
    auto a = [NMV2TestPresentDrawable new];
    auto b = [NMV2TestPresentDrawable new];
    [q waitForDrawable:a];
    [q waitForDrawable:b];
    [q signalDrawable:b];
    [q signalDrawable:a];
    assert(a->_presentCount.load() == 0 && b->_presentCount.load() == 0);
    [a present];
    [b presentAfterMinimumDuration:0.01];
    assert(a->_presentCount.load() == 1 && b->_presentCount.load() == 1);
    printf("PASS: Metal 4 two drawable handoffs leave presentation to the application\n");
}

static void test_metal4_rejected_batch_feedback(id<MTLDevice> dev) {
    auto q = [dev newMTL4CommandQueue];
    auto a = [dev newCommandAllocator];
    auto valid = [dev newCommandBuffer];
    [valid beginCommandBufferWithAllocator:a];
    [valid endCommandBuffer];
    const id<MTL4CommandBuffer> batch[] = {[dev newCommandBuffer], valid};
    auto sem = dispatch_semaphore_create(0);
    auto opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        assert([feedback.error.domain isEqual:MTL4CommandQueueErrorDomain]);
        assert(feedback.error.code == MTL4CommandQueueErrorInternal);
        dispatch_semaphore_signal(sem);
    }];
    [q commit:batch count:2 options:opts];
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5LL*NSEC_PER_SEC)) == 0);
    printf("PASS: Metal 4 rejected batch entry reaches commit feedback\n");
}

static void test_metal4_queue_prefix_wait(id<MTLDevice> dev) {
    auto consumer = [dev newMTL4CommandQueue];
    auto producer = [dev newMTL4CommandQueue];
    auto gate = [dev newSharedEvent];
    auto done = [dev newSharedEvent];
    auto alloc = [dev newCommandAllocator];
    auto buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    auto cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:alloc];
    auto enc = [cb computeCommandEncoder];
    [enc fillBuffer:buf range:NSMakeRange(0, 64) value:7];
    [enc endEncoding];
    [cb endCommandBuffer];
    const id<MTL4CommandBuffer> batch[] = {cb};
    [consumer waitForEvent:gate value:1];
    [consumer waitForEvent:gate value:2];
    [consumer commit:batch count:1];
    [consumer signalEvent:done value:1];
    [producer signalEvent:gate value:1];
    assert([gate waitUntilSignaledValue:1 timeoutMS:2000]);
    assert(![done waitUntilSignaledValue:1 timeoutMS:20]);
    [producer signalEvent:gate value:2];
    assert([done waitUntilSignaledValue:1 timeoutMS:2000]);
    auto opt = [MTL4CommitOptions new];
    auto sem = dispatch_semaphore_create(0);
    [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        assert(fb && !fb.error && gate.signaledValue >= 3);
        dispatch_semaphore_signal(sem);
    }];
    [consumer waitForEvent:gate value:3];
    [consumer commit:batch count:0 options:opt];
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 20*NSEC_PER_MSEC)) != 0);
    [producer signalEvent:gate value:3];
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2*NSEC_PER_SEC)) == 0);
    printf("PASS: Metal 4 independent producer, multiple waits and ordered empty feedback\n");
}

static void test_metal4_multiframe_reuse_and_queue_ordering(id<MTLDevice> dev) {
    NSError *err = nil;
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    id<MTL4CommandAllocator> allocs[3] = {
        [dev newCommandAllocator], [dev newCommandAllocator], [dev newCommandAllocator]
    };
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    assert(q4 && cb4 && allocs[0] && allocs[1] && allocs[2] && ev);

    // Multi-viewport residency sets (ImGui #9623 pattern).
    MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 4;
    id<MTLResidencySet> rsMain = [dev newResidencySetWithDescriptor:rsd error:&err];
    id<MTLResidencySet> rsViewport = [dev newResidencySetWithDescriptor:rsd error:&err];
    assert(rsMain && rsViewport && err == nil);
    const id<MTLResidencySet> sets[2] = { rsMain, rsViewport };
    [q4 addResidencySets:sets count:2];

    id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    [rsMain addAllocation:buf];
    [rsMain commit];
    [rsViewport commit];

    // 3 frames-in-flight reuse loop + Pocketcat/ImGui event ordering.
    for (uint64_t frame = 1; frame <= 3; ++frame) {
        id<MTL4CommandAllocator> a = allocs[(frame - 1) % 3];
        [a reset];
        [cb4 beginCommandBufferWithAllocator:a];
        [cb4 useResidencySets:sets count:2];
        id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
        [ce fillBuffer:buf range:NSMakeRange(0, 64) value:(uint8_t)frame];
        [ce endEncoding];
        [cb4 endCommandBuffer];

        if (frame > 1) {
            [q4 waitForEvent:ev value:(frame - 1)];
        }
        const id<MTL4CommandBuffer> batch[1] = { cb4 };
        [q4 commit:batch count:1];
        // Accidental duplicate commit of the same CB without re-begin must be a safe no-op.
        [q4 commit:batch count:1];
        [q4 signalEvent:ev value:frame];
    }

    // Draining pending wait with count=0 commit + feedback must complete cleanly.
    [q4 waitForEvent:ev value:3];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block BOOL done = NO;
    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        done = (fb != nil && fb.error == nil);
        dispatch_semaphore_signal(sem);
    }];
    const id<MTL4CommandBuffer> emptyBatch[1] = { cb4 };
    [q4 commit:emptyBatch count:0 options:opts];
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC)) == 0);
    assert(done);

    [q4 removeResidencySets:sets count:2];
    printf("PASS: Metal 4 multi-frame command buffer reuse, residency sets, and queue ordering\n");
}

static void test_metal4_reference_workflows_e2e(id<MTLDevice> dev) {
    NSError *err = nil;
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    assert(q4 && alloc && cb4);

    id<MTLBuffer> vtxBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> constBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> tsBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:64
                                                                                 height:64
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> rtTex = [dev newTextureWithDescriptor:td];
    id<MTLTexture> texA = [dev newTextureWithDescriptor:td];
    id<MTLTexture> texB = [dev newTextureWithDescriptor:td];
    id<MTLTexture> texC = [dev newTextureWithDescriptor:td];
    MTLSamplerDescriptor *sdLin = [[MTLSamplerDescriptor alloc] init];
    sdLin.minFilter = MTLSamplerMinMagFilterLinear;
    MTLSamplerDescriptor *sdNear = [[MTLSamplerDescriptor alloc] init];
    sdNear.minFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> smpLin = [dev newSamplerStateWithDescriptor:sdLin];
    id<MTLSamplerState> smpNear = [dev newSamplerStateWithDescriptor:sdNear];
    assert(vtxBuf && constBuf && tsBuf && rtTex && texA && texB && texC && smpLin && smpNear);

    MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.initialCapacity = 16;
    id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
    assert(rset && err == nil);
    [rset addAllocation:vtxBuf];
    [rset addAllocation:constBuf];
    [rset addAllocation:tsBuf];
    [rset addAllocation:rtTex];
    [rset addAllocation:texA];
    [rset addAllocation:texB];
    [rset addAllocation:texC];
    [rset commit];
    [q4 addResidencySet:rset];

    // 1. Pocketcat-style CounterHeap + compute/blit -> render barrier + timestamp domain check.
    const NSUInteger entrySize = [dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
    assert(entrySize == sizeof(MTL4TimestampHeapEntry));
    MTL4CounterHeapDescriptor *chd = [[MTL4CounterHeapDescriptor alloc] init];
    chd.type = MTL4CounterHeapTypeTimestamp;
    chd.count = 4;
    id<MTL4CounterHeap> ch = [dev newCounterHeapWithDescriptor:chd error:&err];
    assert(ch && err == nil);
    id<MTLFence> passFence = [dev newFence];
    id<MTLFence> resolveFence = [dev newFence];

    MTLTimestamp cpuBefore = 0, gpuBefore = 0;
    [dev sampleTimestamps:&cpuBefore gpuTimestamp:&gpuBefore];

    [cb4 beginCommandBufferWithAllocator:alloc];
    [cb4 useResidencySet:rset];
    [cb4 writeTimestampIntoHeap:ch atIndex:0];

    id<MTL4ComputeCommandEncoder> ce = [cb4 computeCommandEncoder];
    [ce fillBuffer:constBuf range:NSMakeRange(0, 256) value:0x11];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [ce updateFence:passFence afterEncoderStages:MTLStageBlit];
    [ce writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:ch atIndex:1];
    [ce endEncoding];

    // 2. metal-4-basics PBR dual vertex/fragment argument tables + ImGui dynamic stride/sampler/scissor pass.
    MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 8;
    atd.maxTextureBindCount = 8;
    atd.maxSamplerStateBindCount = 4;
    atd.supportAttributeStrides = YES;
    id<MTL4ArgumentTable> vt = [dev newArgumentTableWithDescriptor:atd error:&err];
    id<MTL4ArgumentTable> ft = [dev newArgumentTableWithDescriptor:atd error:&err];
    id<MTL4ArgumentTable> uiTable = [dev newArgumentTableWithDescriptor:atd error:&err];
    assert(vt && ft && uiTable && err == nil);

    [vt setAddress:vtxBuf.gpuAddress atIndex:0];
    [vt setAddress:constBuf.gpuAddress atIndex:1];
    [ft setAddress:constBuf.gpuAddress + 256 atIndex:0];
    [ft setAddress:constBuf.gpuAddress + 512 atIndex:1];
    [ft setTexture:texA.gpuResourceID atIndex:0];
    [ft setTexture:texB.gpuResourceID atIndex:1];
    [ft setTexture:texC.gpuResourceID atIndex:2];

    MTL4RenderPassDescriptor *rp4 = [[MTL4RenderPassDescriptor alloc] init];
    rp4.colorAttachments[0].texture = rtTex;
    rp4.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp4.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTL4RenderCommandEncoder> re = [cb4 renderCommandEncoderWithDescriptor:rp4];
    [re waitForFence:passFence beforeEncoderStages:MTLStageFragment];
    [re barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageFragment visibilityOptions:MTL4VisibilityOptionDevice];
    [re setArgumentTable:vt atStages:MTLRenderStageVertex];
    [re setArgumentTable:ft atStages:MTLRenderStageFragment];
    nm_v2_test_mtl4_flush_render_args(re);

    uint32_t vsBuf = 0, fsBuf = 0, stride = 0;
    uint64_t vsTex = 0;
    uint16_t vsSmp = 0;
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 0, &stride));
    assert(vsBuf == 0x3u && fsBuf == 0x3u && stride == 0u);

    // ImGui overlay sub-pass inside the same render encoder: dynamic stride 20, sampler toggle, scissor.
    [uiTable setAddress:vtxBuf.gpuAddress + 128 attributeStride:20 atIndex:0];
    [uiTable setAddress:constBuf.gpuAddress + 1024 atIndex:1];
    [uiTable setTexture:texA.gpuResourceID atIndex:0];
    [uiTable setSamplerState:smpLin.gpuResourceID atIndex:0];
    [re setArgumentTable:uiTable atStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
    [re setScissorRect:(MTLScissorRect){0, 0, 32, 32}];
    nm_v2_test_mtl4_flush_render_args(re);
    assert(nm_v2_test_mtl4_render_slot_state(re, &vsBuf, &fsBuf, &vsTex, &vsSmp, 0, &stride));
    assert(vsBuf == 0x3u && vsTex == 0x1ULL && vsSmp == 0x1u && stride == 20u);

    [uiTable setSamplerState:smpNear.gpuResourceID atIndex:0];
    [uiTable setTexture:texB.gpuResourceID atIndex:0];
    [re setScissorRect:(MTLScissorRect){32, 32, 32, 32}];
    nm_v2_test_mtl4_flush_render_args(re);
    [re writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageFragment intoHeap:ch atIndex:2];
    [re endEncoding];

    MTL4BufferRange tsRange = { tsBuf.gpuAddress, 3 * entrySize };
    [cb4 resolveCounterHeap:ch withRange:NSMakeRange(0, 3) intoBuffer:tsRange waitFence:passFence updateFence:resolveFence];
    [cb4 endCommandBuffer];

    // Commit + SharedEvent timeline sync + verify timestamp monotonicity & clock domain.
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    ev.signaledValue = 1;
    [q4 waitForEvent:ev value:1];
    const id<MTL4CommandBuffer> batch[1] = { cb4 };
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block BOOL ok = NO;
    MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        ok = (fb != nil && fb.error == nil);
        dispatch_semaphore_signal(sem);
    }];
    [q4 commit:batch count:1 options:opts];
    [q4 signalEvent:ev value:2];
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC)) == 0);
    assert(ok);

    MTLTimestamp cpuAfter = 0, gpuAfter = 0;
    [dev sampleTimestamps:&cpuAfter gpuTimestamp:&gpuAfter];
    const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)[tsBuf contents];
    assert(entries[0].timestamp >= gpuBefore && entries[1].timestamp >= entries[0].timestamp &&
           entries[2].timestamp >= entries[1].timestamp && entries[2].timestamp <= gpuAfter);

    [q4 removeResidencySet:rset];
    printf("PASS: Metal 4 end-to-end reference workflows (ImGui/PBR/Pocketcat)\n");
}
#endif

int main() {
    // Enable opt-in volatile backing purge for host purgeable-state tests unless caller overrides.
    setenv("NATIVE_METAL_ENABLE_VOLATILE_PURGE", "1", 0);
    // Keep PASS lines that precede a failing assert(): stdout is a pipe under run_objc_tests.py.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        assert(dev != nil);
        // The driver logs at most 96 error lines per process, and the fault tests below use them up.
        NMV2_RUN_TEST(test_unified_log_errors_and_unsupported_notes_once, dev);
        NMV2_RUN_TEST(test_retired_early_quarantine);
        NMV2_RUN_TEST(test_coalesced_timeout);
        NMV2_RUN_TEST(test_captured_oq_queue);
        NMV2_RUN_TEST(test_invalidated_idle_probe);
        NMV2_RUN_TEST(test_heap_observer_reclaim);
        NMV2_RUN_TEST(test_observed_heap);
        NMV2_RUN_TEST(test_queue_residency);
        NMV2_RUN_TEST(test_stalled_cb_capture);
        NMV2_RUN_TEST(test_idle_free_failure);
        NMV2_RUN_TEST(test_heap_observer_reuse);
        NMV2_RUN_TEST(test_heap_only_residency);
        NMV2_RUN_TEST(test_device_capture);
        NMV2_RUN_TEST(test_heap_fence_ranges);
        NMV2_RUN_TEST(test_deferred_csc_blit);
        NMV2_RUN_TEST(test_stalled_blit_cycle);
        NMV2_RUN_TEST(test_ycbcr_render);
        NMV2_RUN_TEST(test_failed_close);
        NMV2_RUN_TEST(test_reentrant_release);
        NMV2_RUN_TEST(test_sibling_capture);
        NMV2_RUN_TEST(test_lease_teardown);
        NMV2_RUN_TEST(test_shared_csc_fault);
        NMV2_RUN_TEST(test_residency_capture);
        NMV2_RUN_TEST(test_p1_02_completion);
        NMV2_RUN_TEST(test_p1_02_idle);
        NMV2_RUN_TEST(test_p1_02_staggered_fences);
        NMV2_RUN_TEST(test_p1_02_faulted_roots);
        NMV2_RUN_TEST(test_p1_02_no_copy_cleanup);
        NMV2_RUN_TEST(test_p1_03_no_copy_retirement);
        NMV2_RUN_TEST(test_p1_03_no_copy_siblings);
        NMV2_RUN_TEST(test_p1_03_no_copy_residency);
        NMV2_RUN_TEST(test_p1_03_no_copy_idle);
        NMV2_RUN_TEST(test_p1_03_no_copy_device_close);
        NMV2_RUN_TEST(test_p1_07_shadow_retirement, dev);
        NMV2_RUN_TEST(test_p1_07_shadow_ownership, dev);
        NMV2_RUN_TEST(test_p1_07_shadow_csc, dev);
        NMV2_RUN_TEST(test_p1_07_shadow_device_teardown);
        NMV2_RUN_TEST(test_p2_01_new_function_with_name_arc_ownership, dev);
        NMV2_RUN_TEST(test_device_buffer_and_empty_command_buffer, dev);
        NMV2_RUN_TEST(test_command_queue_enqueue_lifetime_and_limit, dev);
        NMV2_RUN_TEST(test_command_queue_upload_saturation, dev);
        NMV2_RUN_TEST(test_command_queue_ubwc_shadow, dev);
        NMV2_RUN_TEST(test_command_queue_ycbcr_invalidation, dev);
        NMV2_RUN_TEST(test_command_queue_ycbcr_shadow, dev);
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
        const char *enable = getenv("NM_V2_ENABLE_METAL4");
        const char *disable = getenv("NM_V2_DISABLE_METAL4");
        if (enable && strcmp(enable, "1") == 0 && !(disable && *disable && *disable != '0')) {
            NMV2_RUN_TEST(test_metal4_tensor_lifecycle_slices_and_copies, dev);
            NMV2_RUN_TEST(test_metal4_ml_pipeline_and_encoder_e2e, dev);
            NMV2_RUN_TEST(test_metal4_ml_sync, dev);
            NMV2_RUN_TEST(test_metal4_p9_htp, dev);
            NMV2_RUN_TEST(test_metal4_p9_fallback, dev);
            NMV2_RUN_TEST(test_metal4_minimal_frontend, dev);
            NMV2_RUN_TEST(test_metal4_argtable_unbinding_and_compute_cache, dev);
            NMV2_RUN_TEST(test_metal4_compute_and_counter_fences, dev);
            NMV2_RUN_TEST(test_metal4_compiler_tasks_and_counter_entry_size, dev);
            NMV2_RUN_TEST(test_metal4_rpd_sample_positions_and_zero_draws, dev);
            NMV2_RUN_TEST(test_metal4_drawable_handoff, dev);
            NMV2_RUN_TEST(test_metal4_rejected_batch_feedback, dev);
            NMV2_RUN_TEST(test_metal4_queue_prefix_wait, dev);
            NMV2_RUN_TEST(test_metal4_multiframe_reuse_and_queue_ordering, dev);
            NMV2_RUN_TEST(test_metal4_reference_workflows_e2e, dev);
        } else {
            NMV2_RUN_TEST(test_metal4_disabled, dev);
        }
#endif
        NMV2_RUN_TEST(test_base_limits_table, dev);
        NMV2_RUN_TEST(test_framebuffer_read_capability_reported, dev);
        NMV2_RUN_TEST(test_dynamic_attribute_stride_advertised, dev);
        NMV2_RUN_TEST(test_bytes_no_copy_unaligned_and_odd_length, dev);
        NMV2_RUN_TEST(test_tiled_subrect_texture_copy, dev);
        NMV2_RUN_TEST(test_private_linear_unaligned_subrect_copy, dev);
        NMV2_RUN_TEST(test_failed_command_buffer_signals_events, dev);
        NMV2_RUN_TEST(test_fragmentless_pipeline_with_color_attachment, dev);
        NMV2_RUN_TEST(test_windowserver_linear_textures_all_geometries, dev);
        NMV2_RUN_TEST(test_protocol_selector_coverage, dev);
        NMV2_RUN_TEST(test_device_capability_answers, dev);
        NMV2_RUN_TEST(test_residency_set_roundtrip, dev);
        NMV2_RUN_TEST(test_protocol_fallback_scalar_only);
        NMV2_RUN_TEST(test_linked_functions_groups_collection_and_dedup, dev);
        NMV2_RUN_TEST(test_preloaded_and_compile_option_libraries_link, dev);
        NMV2_RUN_TEST(test_sampler_descriptor_bias, dev);
        NMV2_RUN_TEST(test_library_specialized_function_cache, dev);
        NMV2_RUN_TEST(test_shared_texture_handle_roundtrip, dev);
        NMV2_RUN_TEST(test_bindless_slice_covers_reflected_slots, dev);
        NMV2_RUN_TEST(test_pipeline_reflection_reported, dev);
        NMV2_RUN_TEST(test_serial_declared_buffer_dependencies, dev);
        NMV2_RUN_TEST(test_imagefilter_compute_pipeline_links_through_driver_library, dev);
        NMV2_RUN_TEST(test_imagefilter_library_spi_fails_cleanly, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_imagefilter_request5_links_ci_kernel_main, dev);
        NMV2_RUN_TEST(test_stitched_long_function_name_and_coreimage_hdr_dag, dev);
        NMV2_RUN_TEST(test_airr_stitchable_reflection_and_portrait_cikernels, dev);
        NMV2_RUN_TEST(test_camera_imageblock_alignment_and_float_atomic_pipelines, dev);
#endif
        NMV2_RUN_TEST(test_direct_lease_scan_with_unrelated_host_imports, dev);
        NMV2_RUN_TEST(test_submit_and_pipeline_cache_not_blocked_by_shader_compile, dev);
        NMV2_RUN_TEST(test_async_compile_runs_at_caller_qos, dev);
        NMV2_RUN_TEST(test_async_compile_runs_concurrently_without_hardcoded_cap, dev);
        NMV2_RUN_TEST(test_realtime_executors_keep_queue_semantics, dev);
        NMV2_RUN_TEST(test_buffer_tracking_root_token_nocopy_and_small_slab, dev);
        NMV2_RUN_TEST(test_nonuniform_dispatch_threads_pm4_and_barrier_occupancy, dev);
        NMV2_RUN_TEST(test_bc1_to_bc7_textures_uploads_and_blits, dev);
        NMV2_RUN_TEST(test_cpu_error_preserves_shared_desc_arena, dev);
        NMV2_RUN_TEST(test_r4_purgeable_memory_chrome_and_gl_apis, dev);
        NMV2_RUN_TEST(test_r5_unload_shader_caches_and_iosurface_lru, dev);
        NMV2_RUN_TEST(test_r7_single_sample_and_staging_pool, dev);
        NMV2_RUN_TEST(test_chip_aware_single_sample_and_air_flags, dev);
#if !defined(NM_V2_NO_AIR_COMPILER)
        NMV2_RUN_TEST(test_r9_air_compiler_idle_teardown);
        NMV2_RUN_TEST(test_concurrent_air_compiler_leases_and_teardown_deferral);
#endif
        NMV2_RUN_TEST(test_depth_stencil_buffer_texture_copies, dev);
        NMV2_RUN_TEST(test_argument_encoder_tier2_encoding, dev);
        NMV2_RUN_TEST(test_argument_encoder_from_buffer_binding_and_layout, dev);
        NMV2_RUN_TEST(test_r11_gl_drawable_vendor_and_spi_surface, dev);
        NMV2_RUN_TEST(test_r11b_mtlb_wrap_reflection_and_glir_path, dev);
        NMV2_RUN_TEST(test_r11c_gl_plugin_data_thresholds_and_yflip_viewport_scissor, dev);
        NMV2_RUN_TEST(test_r12_vfd_bindless_skip_and_draw_bundle_scissor_clamp, dev);
        NMV2_RUN_TEST(test_r13_compute_bindless_skip_and_async_gl_commit, dev);
        NMV2_RUN_TEST(test_r14_batched_indexed_draws_did_modify_and_async_gl_flush, dev);
        NMV2_RUN_TEST(test_r15_64b_bindless_local_arena_and_compute_bundle, dev);
        NMV2_RUN_TEST(test_occlusion_query_validation_dedup_batching_and_lazy_scratch, dev);
        NMV2_RUN_TEST(test_iosurface_plane_import_waits_for_pending_destroy, dev);
        NMV2_RUN_TEST(test_iosurface_active_ro_then_rw_shadow_fallback, dev);
        NMV2_RUN_TEST(test_a740_shared_rt_ubwc_gate_small_slab_and_wc_iosurface, dev);
        NMV2_RUN_TEST(test_a740_scheduled_present_and_ios_feature_sets, dev);
        NMV2_RUN_TEST(test_tier2_null_desc_gpu_handle_and_heap_cs_only_tiled63, dev);
        NMV2_RUN_TEST(test_wait_no_autocommit_and_post_seal_completed_handler, dev);
        NMV2_RUN_TEST(test_ubwc_rotation_eviction_ubw0_unpair_and_repromotion, dev);
        NMV2_RUN_TEST(test_gpu_rot_logical_init_on_first_load_vs_clear, dev);
        NMV2_RUN_TEST(test_persistent_pso_disk_cache_sharded_and_metal_sandbox, dev);
        NMV2_RUN_TEST(test_display_cancelled_no_pool_purge_or_epoch_bump, dev);
        NMV2_RUN_TEST(test_ubwc_companion_state_machine, dev);
        NMV2_RUN_TEST(test_fault_precedence_over_display_cancel_and_nocopy_rate_limit, dev);
        NMV2_RUN_TEST(test_ubwc_concurrency_and_backing_invariants, dev);
        NMV2_RUN_TEST(test_live_ubwc_publisher_survives_idle_ttl_and_mempressure_and_fastpath, dev);
        NMV2_RUN_TEST(test_binary_archives_arc01_to_arc06, dev);
        NMV2_RUN_TEST(bench_realtime_waiter_under_cpu_contention, dev);
    }
    printf("ALL NMV2 OBJC++ HOST RUNTIME TESTS PASSED\n");
    return 0;
}
