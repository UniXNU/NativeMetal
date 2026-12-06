#include <vector>
#import <Foundation/Foundation.h>
#include "NativeMetalV2FFI.h"
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>

extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(void *, uint8_t *, size_t, size_t *, uint64_t *) { return -1; }
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_owned_pool_stats(id<MTLDevice> device,
                                                 uint64_t *outHits,
                                                 uint64_t *outMisses,
                                                 uint64_t *outStageAllocs,
                                                 uint64_t *outIdleBufCount);

static void test_commit_wait_submitted_fastpath(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        dispatch_queue_t slowQ = dispatch_queue_create("nmv2.r2.slow_sched_cb", DISPATCH_QUEUE_SERIAL);
        SEL setCompQ = sel_registerName("setCompletionQueue:");
        if ([q respondsToSelector:setCompQ]) {
            ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(q, setCompQ, slowQ);
        }

        // 1. commitAndWaitUntilSubmitted returns immediately after kernel submit without blocking
        // on a slow addScheduledHandler:, while waitUntilScheduled still strictly waits for it.
        dispatch_semaphore_t holdSem = dispatch_semaphore_create(0);
        dispatch_semaphore_t enteredSem = dispatch_semaphore_create(0);
        auto schedDone = std::make_shared<std::atomic<bool>>(false);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);
        [cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
            (void)b;
            dispatch_semaphore_signal(enteredSem);
            dispatch_semaphore_wait(holdSem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
            schedDone->store(true, std::memory_order_release);
        }];
        SEL commitWaitSel = sel_registerName("commitAndWaitUntilSubmitted");
        assert([cb respondsToSelector:commitWaitSel]);
        assert(((BOOL (*)(id, SEL))objc_msgSend)(cb, commitWaitSel) == YES);
        assert(!schedDone->load(std::memory_order_acquire));

        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_MSEC),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            (void)dispatch_semaphore_wait(enteredSem, dispatch_time(DISPATCH_TIME_NOW, 2LL * NSEC_PER_SEC));
            dispatch_semaphore_signal(holdSem);
        });
        [cb waitUntilScheduled];
        assert(schedDone->load(std::memory_order_acquire));
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        // 2. Rapid burst of 64 commitAndWaitUntilSubmitted calls with zero waiters & completion wait.
        for (int i = 0; i < 64; ++i) {
            id<MTLCommandBuffer> burst = [q commandBuffer];
            assert(((BOOL (*)(id, SEL))objc_msgSend)(burst, commitWaitSel) == YES);
            if (i == 63) {
                [burst waitUntilCompleted];
                assert(burst.status == MTLCommandBufferStatusCompleted);
            }
        }
        printf("PASS: test_commit_wait_submitted_fastpath\n");
    }
}

static void test_queue_oq_scratch_reuse_and_detach(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q1 = [dev newCommandQueue];
        id<MTLCommandQueue> q2 = [dev newCommandQueue];
        assert(q1 != nil && q2 != nil);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:16
                                                                                     height:16
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
        id<MTLBuffer> visBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        assert(rt != nil && visBuf != nil);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.visibilityResultBuffer = visBuf;

        id<MTLCommandBuffer> firstCb = [q1 commandBuffer];
        Ivar oqIvar = class_getInstanceVariable(object_getClass(firstCb), "_oqScratchBo");
        assert(oqIvar != nullptr);

        uint64_t hits0 = 0, misses0 = 0, stage0 = 0, idle0 = 0;
        nm_v2_host_test_owned_pool_stats(dev, &hits0, &misses0, &stage0, &idle0);

        id<MTLRenderCommandEncoder> enc0 = [firstCb renderCommandEncoderWithDescriptor:rp];
        assert(enc0 != nil);
        id oqBo0 = object_getIvar(firstCb, oqIvar);
        assert(oqBo0 != nil);
        [enc0 endEncoding];
        [firstCb commit];
        [firstCb waitUntilCompleted];

        // 16 subsequent CBs on q1 reuse the exact same persistent per-queue OQ scratch BO with zero pool churn.
        for (int i = 0; i < 16; ++i) {
            id<MTLCommandBuffer> cb = [q1 commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc != nil);
            id oqBo = object_getIvar(cb, oqIvar);
            assert(oqBo == oqBo0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        uint64_t hits1 = 0, misses1 = 0, stage1 = 0, idle1 = 0;
        nm_v2_host_test_owned_pool_stats(dev, &hits1, &misses1, &stage1, &idle1);
        assert(hits1 == hits0 && misses1 == misses0 && stage1 == stage0);

        // Separate queue q2 gets its own distinct OQ scratch BO (preemption-safe).
        id<MTLCommandBuffer> cbQ2 = [q2 commandBuffer];
        id<MTLRenderCommandEncoder> encQ2 = [cbQ2 renderCommandEncoderWithDescriptor:rp];
        assert(encQ2 != nil);
        id oqBoQ2 = object_getIvar(cbQ2, oqIvar);
        assert(oqBoQ2 != nil && oqBoQ2 != oqBo0);
        [encQ2 endEncoding];
        [cbQ2 commit];
        [cbQ2 waitUntilCompleted];

        // Concurrent CBs A and B encoded on q1 before A retires MUST own distinct OQ scratch BOs
        // so a timeout/quarantine on A can never alias or poison B.
        id<MTLCommandBuffer> cbA = [q1 commandBuffer];
        id<MTLRenderCommandEncoder> encA = [cbA renderCommandEncoderWithDescriptor:rp];
        assert(encA != nil);
        id oqBoA = object_getIvar(cbA, oqIvar);
        assert(oqBoA == oqBo0); // popped idle BO from previous retired CBs
        [encA endEncoding];

        id<MTLCommandBuffer> cbB = [q1 commandBuffer];
        id<MTLRenderCommandEncoder> encB = [cbB renderCommandEncoderWithDescriptor:rp];
        assert(encB != nil);
        id oqBoB = object_getIvar(cbB, oqIvar);
        assert(oqBoB != nil && oqBoB != oqBoA); // distinct exclusive BO while A is unretired!
        [encB endEncoding];

        // Inject unretired timeout/fault on A: A quarantines oqBoA and does NOT return it to q1.
        SEL finishSel = sel_registerName("_deliverPresentsAndFinishCompletion:shouldPresent:waitCode:fenceRetired:deviceState:");
        assert([cbA respondsToSelector:finishSel]);
        ((void (*)(id, SEL, id, BOOL, int32_t, BOOL, id))objc_msgSend)(
            cbA, finishSel, nil, NO, (int32_t)NM_V2_ERR_FAULT, NO, nil);
        assert(object_getIvar(cbA, oqIvar) == nil);

        // Submit and cleanly retire B: B uses its own distinct oqBoB and returns oqBoB to q1 idle list.
        [cbB commit];
        [cbB waitUntilCompleted];
        assert(cbB.status == MTLCommandBufferStatusCompleted);

        // Next CB C reuses cleanly retired oqBoB and NEVER receives quarantined oqBoA.
        id<MTLCommandBuffer> cbC = [q1 commandBuffer];
        id<MTLRenderCommandEncoder> encC = [cbC renderCommandEncoderWithDescriptor:rp];
        assert(encC != nil);
        id oqBoC = object_getIvar(cbC, oqIvar);
        assert(oqBoC == oqBoB && oqBoC != oqBoA);
        [encC endEncoding];
        [cbC commit];
        [cbC waitUntilCompleted];

        // Unrelated queue q2 still holds its own BO untouched.
        id<MTLCommandBuffer> cbQ2Again = [q2 commandBuffer];
        id<MTLRenderCommandEncoder> encQ2Again = [cbQ2Again renderCommandEncoderWithDescriptor:rp];
        assert(encQ2Again != nil);
        assert(object_getIvar(cbQ2Again, oqIvar) == oqBoQ2);
        [encQ2Again endEncoding];
        [cbQ2Again commit];
        [cbQ2Again waitUntilCompleted];

        printf("PASS: test_queue_oq_scratch_reuse_and_detach\n");
    }
}

static void test_compute_encoder_buffer_and_bytes_fastpath(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> b1 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b2 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        assert(q != nil && b1 != nil && b2 != nil);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        assert(enc != nil);
        uint32_t data[4] = {1u, 2u, 3u, 4u};
        [enc setBuffer:b1 offset:0 atIndex:0];
        [enc setBuffer:b1 offset:64 atIndex:0]; // same buffer, updated offset fast-path
        [enc setBuffer:b1 offset:64 atIndex:0]; // identical no-op fast-path
        [enc setBuffer:b2 offset:128 atIndex:0]; // switch buffer
        [enc setBytes:data length:sizeof(data) atIndex:1]; // nil->setBytes fast-path
        [enc setBytes:data length:sizeof(data) atIndex:1]; // setBytes->setBytes without nil ARC store
        [enc setBytes:data length:sizeof(data) atIndex:0]; // clear b2 -> setBytes
        [enc setBuffer:nil offset:0 atIndex:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);

        printf("PASS: test_compute_encoder_buffer_and_bytes_fastpath\n");
    }
}

static void test_opengl_queue_inline_commit_no_cvwait(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        SEL setGlSel = sel_registerName("setIsOpenGLQueue:");
        assert([q respondsToSelector:setGlSel]);
        ((void (*)(id, SEL, BOOL))objc_msgSend)(q, setGlSel, YES);

        id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(buf != nil);

        // Emulate AppleMetalOpenGLRenderer::flushContext(): [preCB commit] followed immediately
        // by [mainCB commitAndWaitUntilSubmitted]. Both must run inline on caller thread so
        // `_submitDoneAtomic` is already true when commit returns and mainCB never stalls on `_submitQueue`.
        SEL commitWaitSel = sel_registerName("commitAndWaitUntilSubmitted");
        for (int i = 0; i < 32; ++i) {
            id<MTLCommandBuffer> preCb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit = [preCb blitCommandEncoder];
            [blit fillBuffer:buf range:NSMakeRange(0, 64) value:(uint8_t)(i & 0xff)];
            [blit endEncoding];
            [preCb commit];
            assert(preCb.status >= MTLCommandBufferStatusScheduled);

            id<MTLCommandBuffer> mainCb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit2 = [mainCb blitCommandEncoder];
            [blit2 fillBuffer:buf range:NSMakeRange(64, 64) value:(uint8_t)((i + 1) & 0xff)];
            [blit2 endEncoding];
            assert(((BOOL (*)(id, SEL))objc_msgSend)(mainCb, commitWaitSel) == YES);
            assert(mainCb.status >= MTLCommandBufferStatusScheduled);
            if (i == 31) {
                [mainCb waitUntilCompleted];
                assert(mainCb.status == MTLCommandBufferStatusCompleted);
            }
        }
        printf("PASS: test_opengl_queue_inline_commit_no_cvwait\n");
    }
}

static void test_r4_completed_handlers_and_non_rt_executor(id<MTLDevice> dev) {
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        assert(q != nil);
        id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(buf != nil);

        // 1. Verify multi-handler burst (> 16 reserve threshold), exact FIFO order,
        //    re-entrant addCompletedHandler from inside a handler, and late addCompletedHandler after seal.
        id<MTLCommandBuffer> cb = [q commandBuffer];
        assert(cb != nil);
        __block std::vector<int> seen;
        seen.reserve(32);
        __block bool reentrantRan = false;
        for (int i = 0; i < 24; ++i) {
            const int idx = i;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
                assert(completed == cb);
                seen.push_back(idx);
                if (idx == 5) {
                    [completed addCompletedHandler:^(id<MTLCommandBuffer> c2) {
                        assert(c2 == cb);
                        reentrantRan = true;
                        seen.push_back(99);
                    }];
                }
            }];
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, 256) value:0x5a];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        assert(reentrantRan);
        assert(seen.size() == 25);
        for (int i = 0; i < 24; ++i) {
            assert(seen[(size_t)i] == i);
        }
        assert(seen[24] == 99);

        // Late handler registered after completion seal must still fire cleanly!
        dispatch_semaphore_t lateSem = dispatch_semaphore_create(0);
        __block bool lateRan = false;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            assert(completed == cb);
            lateRan = true;
            dispatch_semaphore_signal(lateSem);
        }];
        assert(dispatch_semaphore_wait(lateSem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC)) == 0);
        assert(lateRan);

        // 2. Verify dedicated non-RT completion executor handles 64 back-to-back CBs in FIFO order
        //    with batched arena dirty-BO marking (> 1 MiB data arena) and zero stalls.
        std::vector<uint8_t> bigBytes(4096, 0x3c);
        __block int fifoNext = 0;
        for (int i = 0; i < 64; ++i) {
            const int seq = i;
            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [bcb computeCommandEncoder];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBytes:bigBytes.data() length:bigBytes.size() atIndex:1];
            [enc endEncoding];
            [bcb addCompletedHandler:^(id<MTLCommandBuffer> doneCb) {
                assert(doneCb.status == MTLCommandBufferStatusCompleted);
                assert(fifoNext == seq);
                fifoNext += 1;
            }];
            [bcb commit];
            if (i == 63) {
                [bcb waitUntilCompleted];
            }
        }
        assert(fifoNext == 64);

        // 3. Cross the 1 MiB client data arena chunk boundary in a single CB (> 1.2 MiB) so
        //    `nm_v2_resources_mark_cpu_written_batch` exercises multi-BO batching under ASan/UBSan.
        {
            id<MTLCommandBuffer> bigCb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [bigCb computeCommandEncoder];
            [enc setBuffer:buf offset:0 atIndex:0];
            for (int k = 0; k < 300; ++k) {
                [enc setBytes:bigBytes.data() length:bigBytes.size() atIndex:1];
            }
            [enc endEncoding];
            [bigCb commit];
            [bigCb waitUntilCompleted];
            assert(bigCb.status == MTLCommandBufferStatusCompleted);
        }

        // 4. Mid-CB split-segment `encodeSignalEvent:` MUST execute strictly FIFO on the same
        //    completion executor before end-of-CB completion (`waitUntilCompleted`)!
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        assert(ev != nil);
        for (uint64_t iter = 1; iter <= 16; ++iter) {
            id<MTLCommandBuffer> ecb = [q commandBuffer];
            id<MTLBlitCommandEncoder> b1 = [ecb blitCommandEncoder];
            [b1 fillBuffer:buf range:NSMakeRange(0, 64) value:(uint8_t)iter];
            [b1 endEncoding];
            [ecb encodeSignalEvent:ev value:iter];
            id<MTLBlitCommandEncoder> b2 = [ecb blitCommandEncoder];
            [b2 fillBuffer:buf range:NSMakeRange(64, 64) value:(uint8_t)iter];
            [b2 endEncoding];
            [ecb commit];
            [ecb waitUntilCompleted];
            assert(ecb.status == MTLCommandBufferStatusCompleted);
            assert(ev.signaledValue >= iter);
        }
        printf("PASS: test_r4_completed_handlers_and_non_rt_executor\n");
    }
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        assert(dev != nil);
        test_commit_wait_submitted_fastpath(dev);
        test_opengl_queue_inline_commit_no_cvwait(dev);
        test_queue_oq_scratch_reuse_and_detach(dev);
        test_compute_encoder_buffer_and_bytes_fastpath(dev);
        test_r4_completed_handlers_and_non_rt_executor(dev);
    }
    printf("ALL ROUND-4 NATIVEMETAL ASAN/UBSAN HOST TESTS PASSED\n");
    return 0;
}
