// SPDX-License-Identifier: BSD-2-Clause-Patent
// Local Metal I/O for CPU-visible destinations. A reservation can precede
// commit, so defer scheduling instead of blocking a worker on an empty slot.
#include <unistd.h>
#include <sys/stat.h>
#include <compression.h>
// MTLIO uses a header followed by 24-byte records (compressed, offset, size).
// Bound both the index and the decoder output before reading an individual chunk.
static bool nm_io_lzfse(int fd, NSUInteger pos, NSUInteger n, uint8_t *dst) {
    static auto decode = [] {
        void *lib = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY | RTLD_LOCAL);
        return lib ? (decltype(&compression_decode_buffer))dlsym(lib, "compression_decode_buffer") : nullptr;
    }();
    struct stat st{};
    if (!decode || fstat(fd, &st) || st.st_size < 24)
        return false;
    const uint64_t size = st.st_size;
    auto read = [&](void *p, uint64_t off, uint64_t len) {
        if (off > size || len > size - off)
            return false;
        for (uint64_t i = 0; i < len;) {
            auto k = pread(fd, (char *)p + i, len - i, off + i);
            if (k < 0 && errno == EINTR)
                continue;
            if (k <= 0)
                return false;
            i += k;
        }
        return true;
    };
    uint64_t h[3];
    if (!read(h, 0, 24) || h[0] != 0xbadc0fee || !h[1] || h[1] > (64u << 20) || h[2] > (size - 24) / 24)
        return false;
    NSMutableData *tmp = [NSMutableData dataWithLength:h[1] + 1];
    if (!tmp)
        return false;
    while (n) {
        uint64_t i = pos / h[1], start = pos % h[1], e[3];
        if (i >= h[2] || !read(e, 24 + 24 * i, 24) || e[0] > 1 || e[1] < 24 + 24 * h[2] || !e[2] ||
            e[2] > h[1] + 65536)
            return false;
        auto data = [NSMutableData dataWithLength:e[2]];
        if (!data || !read(data.mutableBytes, e[1], e[2]))
            return false;
        auto raw = (const uint8_t *)data.bytes;
        size_t got = e[2];
        if (e[0]) {
            got = decode((uint8_t *)tmp.mutableBytes, tmp.length, raw, got, nullptr, COMPRESSION_LZFSE);
            raw = (const uint8_t *)tmp.bytes;
        }
        auto take = std::min<uint64_t>(n, h[1] - start);
        if (got > h[1] || (i + 1 < h[2] && got != h[1]) || start + take > got)
            return false;
        memcpy(dst, raw + start, take);
        n -= take;
        pos += take;
        dst += take;
    }
    return true;
}
@interface NMIOFile : NSObject <MTLIOFileHandle>
@property(nonatomic, strong) NSFileHandle *file;
@property(nonatomic) BOOL lzfse;
@property(copy) NSString *label;
@end
@implementation NMIOFile
@end

@interface NMIOReservation : NSObject
@property(copy) dispatch_block_t work;
@property(nonatomic) BOOL barrier;
@end
@implementation NMIOReservation
@end

@interface NMIOQueue : NSObject <MTLIOCommandQueue> {
  @public
    dispatch_queue_t _worker;
    NMV2Lock _lock;
    NSMutableArray<NMIOReservation *> *_ordered;
}
@property(copy) NSString *label;
- (NMIOReservation *)reserveSlot;
- (void)publish:(NMIOReservation *)slot work:(dispatch_block_t)work;
@end

@interface NMIOBuffer : NSObject <MTLIOCommandBuffer> {
  @public
    NMIOQueue *_owner;
    NMIOReservation *_slot;
    NMV2Lock _lock;
    dispatch_group_t _done;
    NSMutableArray *_ops, *_handlers, *_copies;
    BOOL _committed, _cancelled, _enqueued;
    MTLIOStatus _status;
}
@property(copy) NSString *label;
@property(readonly) MTLIOStatus status;
@property(strong) NSError *error;
@end
@implementation NMIOBuffer
- (instancetype)init {
    if ((self = [super init])) {
        _ops = [NSMutableArray new];
        _handlers = [NSMutableArray new];
        _copies = [NSMutableArray new];
        _done = dispatch_group_create();
    }
    return self;
}
- (MTLIOStatus)status {
    NMV2_LOCK(self) { return _status; }
}
- (void)dealloc {
    if (_enqueued && !_committed) {
        [_owner publish:_slot
                   work:^{
                   }];
        dispatch_group_leave(_done);
    }
}
- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    NMV2_LOCK(self) {
        if (_status == MTLIOStatusPending) {
            [_handlers addObject:[block copy]];
            return;
        }
    }
    block(self);
}
- (void)read:(id<MTLIOFileHandle>)src
          at:(NSUInteger)pos
       bytes:(NSUInteger)n
      buffer:(id<MTLBuffer>)buf
      offset:(NSUInteger)off
     pointer:(void *)dst {
    [_ops addObject:[^NSError * {
            void *ptr = dst;
            if (buf && buf.storageMode == MTLStorageModeShared && buf.contents && off <= buf.length &&
                n <= buf.length - off)
                ptr = (char *)buf.contents + off;
            if (!ptr || ![src isKindOfClass:NMIOFile.class] || pos > INT64_MAX || n > INT64_MAX - pos)
                return nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid I/O file or destination range");
            int fd = ((NMIOFile *)src).file.fileDescriptor;
            if (((NMIOFile *)src).lzfse)
                return nm_io_lzfse(fd, pos, n, (uint8_t *)ptr)
                           ? nil
                           : nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid compressed I/O range");
            for (NSUInteger i = 0; i < n;) {
                ssize_t got = pread(fd, (char *)ptr + i, MIN(n - i, 1048576u), pos + i);
                if (got < 0 && errno == EINTR)
                    continue;
                if (got <= 0)
                    return [NSError errorWithDomain:NSPOSIXErrorDomain code:got ? errno : EIO userInfo:nil];
                i += got;
            }
            return nil;
          } copy]];
}
- (void)loadBuffer:(id<MTLBuffer>)buf
                offset:(NSUInteger)off
                  size:(NSUInteger)n
          sourceHandle:(id<MTLIOFileHandle>)src
    sourceHandleOffset:(NSUInteger)pos {
    [self read:src at:pos bytes:n buffer:buf offset:off pointer:nullptr];
}
- (void)loadBytes:(void *)dst
                  size:(NSUInteger)n
          sourceHandle:(id<MTLIOFileHandle>)src
    sourceHandleOffset:(NSUInteger)pos {
    [self read:src at:pos bytes:n buffer:nil offset:0 pointer:dst];
}
- (void)loadTexture:(id<MTLTexture>)tex
                  slice:(NSUInteger)s
                  level:(NSUInteger)level
                   size:(MTLSize)size
      sourceBytesPerRow:(NSUInteger)row
    sourceBytesPerImage:(NSUInteger)image
      destinationOrigin:(MTLOrigin)o
           sourceHandle:(id<MTLIOFileHandle>)src
     sourceHandleOffset:(NSUInteger)pos {
    self.error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Texture I/O requires a staging path");
}
- (void)copyStatusToBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
    if (!buf || buf.storageMode != MTLStorageModeShared || !buf.contents || offset > buf.length ||
        buf.length - offset < sizeof(uint32_t)) {
        self.error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid status buffer");
        return;
    }
    [_copies addObject:[^(uint32_t value) {
               memcpy((char *)buf.contents + offset, &value, sizeof(value));
             } copy]];
}
- (void)enqueue {
    NMV2_LOCK(self) {
        if (_enqueued)
            return;
        _slot = [_owner reserveSlot];
        _enqueued = YES;
        dispatch_group_enter(_done);
    }
}
- (void)commit {
    [self enqueue];
    NMV2_LOCK(self) {
        if (_committed)
            return;
        _committed = YES;
    }
    [_owner publish:_slot
               work:^{
                 @autoreleasepool {
                     for (NSError * (^op)(void)in self->_ops) {
                         NMV2_LOCK(self) {
                             if (self->_cancelled)
                                 break;
                         }
                         if (self.error)
                             break;
                         self.error = op();
                     }
                     NSArray *handlers;
                     NMV2_LOCK(self) {
                         self->_status = self.error
                                             ? MTLIOStatusError
                                             : (self->_cancelled ? MTLIOStatusCancelled : MTLIOStatusComplete);
                         for (void (^copy)(uint32_t) in self->_copies)
                             copy(self->_status);
                         handlers = self->_handlers;
                         self->_handlers = nil;
                     }
                     self->_ops = nil;
                     self->_copies = nil;
                     dispatch_group_leave(self->_done);
                     for (MTLIOCommandBufferHandler handler in handlers)
                         handler(self);
                 }
               }];
}
- (void)waitUntilCompleted {
    dispatch_group_wait(_done, DISPATCH_TIME_FOREVER);
}
- (void)tryCancel {
    BOOL publish = NO;
    NMV2_LOCK(self) {
        _cancelled = YES;
        publish = _enqueued && !_committed;
    }
    if (publish)
        [self commit];
}
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    __weak NMIOBuffer *owner = self;
    [_ops addObject:[^NSError * {
            NMIOBuffer *buffer = owner;
            while (![event waitUntilSignaledValue:value timeoutMS:100]) {
                NMV2_LOCK(buffer) {
                    if (buffer->_cancelled)
                        return nil;
                }
            }
            return nil;
          } copy]];
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [_ops addObject:[^NSError * {
            event.signaledValue = value;
            return nil;
          } copy]];
}
- (void)addBarrier {
} // Operations within this command buffer are serial.
- (void)pushDebugGroup:(NSString *)label {
}
- (void)popDebugGroup {
}
@end
@implementation NMIOQueue
- (NMIOReservation *)reserveSlot {
    NMIOReservation *slot = [NMIOReservation new];
    NMV2_LOCK(self) {
        if (!_ordered)
            _ordered = [NSMutableArray new];
        [_ordered addObject:slot];
    }
    return slot;
}
- (void)publish:(NMIOReservation *)slot work:(dispatch_block_t)work {
    NMV2_LOCK(self) {
        slot.work = work;
        NSUInteger ready = 0;
        for (NMIOReservation *item in _ordered) {
            dispatch_block_t block = item.work;
            if (!block)
                break;
            item.work = nil;
            if (item.barrier)
                dispatch_barrier_async(_worker, block);
            else
                dispatch_async(_worker, block);
            ++ready;
        }
        if (ready)
            [_ordered removeObjectsInRange:NSMakeRange(0, ready)];
    }
}
- (id<MTLIOCommandBuffer>)commandBuffer {
    NMIOBuffer *buffer = [NMIOBuffer new];
    buffer->_owner = self;
    return buffer;
}
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences {
    return [self commandBuffer];
}
- (void)enqueueBarrier {
    NMIOReservation *slot = [self reserveSlot];
    slot.barrier = YES;
    [self publish:slot
             work:^{
             }];
}
@end
