// SPDX-License-Identifier: BSD-2-Clause-Patent
// NativeAdrenoMetalV2_MTL4_Tensor.inc
// Metal 4 MTLTensor resource implementation backed by NMV2Buffer.
// Included inside NativeAdrenoMetalV2_MTL4.inc under #if defined(__MAC_26_0) || defined(__IPHONE_26_0).

#if defined(__MAC_26_0) || defined(__IPHONE_26_0)

static inline NSUInteger nm_v2_tensor_elem_size(MTLTensorDataType dt) {
    switch (dt) {
        case MTLTensorDataTypeFloat32:
        case MTLTensorDataTypeInt32:
        case MTLTensorDataTypeUInt32:
            return 4u;
        case MTLTensorDataTypeFloat16:
        case MTLTensorDataTypeBFloat16:
        case MTLTensorDataTypeInt16:
        case MTLTensorDataTypeUInt16:
            return 2u;
        case MTLTensorDataTypeInt8:
        case MTLTensorDataTypeUInt8:
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
        case MTLTensorDataTypeMetalFloat8E5M2:
        case MTLTensorDataTypeMetalFloat8E4M3:
#endif
            return 1u;
        default:
            return 0u;
    }
}

static inline NSError *nm_v2_tensor_error(MTLTensorError code, NSString *msg) {
    NSDictionary *ui = msg ? @{ NSLocalizedDescriptionKey: msg } : nil;
    return [NSError errorWithDomain:MTLTensorDomain code:code userInfo:ui];
}

static BOOL nm_v2_tensor_validate_and_layout(MTLTensorDescriptor *desc,
                                             BOOL bufferBacked,
                                             NSUInteger *outElemSize,
                                             NSUInteger *outByteSize,
                                             NSUInteger *outAlign,
                                             NSInteger outDims[MTL_TENSOR_MAX_RANK],
                                             NSInteger outStrides[MTL_TENSOR_MAX_RANK],
                                             NSUInteger *outRank,
                                             NSError **error) {
    if (!desc) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorDescriptor is nil");
        return NO;
    }
    const NSUInteger elemSize = nm_v2_tensor_elem_size(desc.dataType);
    if (elemSize == 0u) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Unsupported MTLTensorDataType");
        return NO;
    }
    MTLTensorExtents *dims = desc.dimensions;
    if (!dims) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorDescriptor.dimensions is nil");
        return NO;
    }
    const NSUInteger rank = dims.rank;
    if (rank > MTL_TENSOR_MAX_RANK) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor rank exceeds MTL_TENSOR_MAX_RANK");
        return NO;
    }
    for (NSUInteger i = 0u; i < rank; ++i) {
        const NSInteger d = [dims extentAtDimensionIndex:i];
        if (d <= 0) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor dimension extent must be > 0");
            return NO;
        }
        outDims[i] = d;
    }

    MTLTensorExtents *userStrides = desc.strides;
    if (userStrides) {
        if (!bufferBacked) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Explicit strides require a buffer-backed tensor");
            return NO;
        }
        if (userStrides.rank != rank) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor strides rank must match dimensions rank");
            return NO;
        }
        for (NSUInteger i = 0u; i < rank; ++i) {
            const NSInteger s = [userStrides extentAtDimensionIndex:i];
            if (i == 0u) {
                if (s != 1) {
                    if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Innermost tensor stride must be 1");
                    return NO;
                }
            } else {
                uint64_t minStride;
                if (s <= 0 || __builtin_mul_overflow((uint64_t)outStrides[i - 1u],
                                                     (uint64_t)outDims[i - 1u], &minStride) ||
                    (uint64_t)s < minStride) {
                    if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor strides must be monotonically non-decreasing");
                    return NO;
                }
            }
            outStrides[i] = s;
        }
    } else {
        uint64_t s = 1ULL;
        for (NSUInteger i = 0u; i < rank; ++i) {
            outStrides[i] = (NSInteger)s;
            if ((uint64_t)outDims[i] > (uint64_t)NSIntegerMax / s) {
                if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor stride overflow");
                return NO;
            }
            s *= (uint64_t)outDims[i];
        }
    }

    uint64_t maxElem = 0ULL;
    for (NSUInteger i = 0u; i < rank; ++i) {
        uint64_t span;
        if (__builtin_mul_overflow((uint64_t)(outDims[i] - 1), (uint64_t)outStrides[i], &span) ||
            span >= UINT64_MAX - maxElem) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor byte size overflow");
            return NO;
        }
        maxElem += span;
    }
    const uint64_t totalElems = maxElem + 1ULL;
    if (totalElems > (uint64_t)NSIntegerMax / (uint64_t)elemSize) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor byte size overflow");
        return NO;
    }
    const uint64_t byteSize = totalElems * (uint64_t)elemSize;
    const NSUInteger align = 64u;

    if (outElemSize) *outElemSize = elemSize;
    if (outByteSize) *outByteSize = (NSUInteger)byteSize;
    if (outAlign) *outAlign = align;
    if (outRank) *outRank = rank;
    return YES;
}

static void nm_v2_tensor_strided_copy_bytes(uint8_t *dstBase,
                                            const NSInteger *dstStrides,
                                            const NSInteger *dstOrigin,
                                            const uint8_t *srcBase,
                                            const NSInteger *srcStrides,
                                            const NSInteger *srcOrigin,
                                            const NSInteger *sliceDims,
                                            NSUInteger rank,
                                            NSUInteger elemSize) {
    if (rank == 0u) {
        memcpy(dstBase, srcBase, elemSize);
        return;
    }
    for (NSUInteger i = 0u; i < rank; ++i) {
        if (sliceDims[i] <= 0) return;
    }

    // Check if fully contiguous in both source and destination.
    BOOL dstContig = (dstStrides[0] == 1);
    BOOL srcContig = (srcStrides[0] == 1);
    uint64_t expected = (uint64_t)sliceDims[0];
    for (NSUInteger i = 1u; i < rank; ++i) {
        if ((uint64_t)dstStrides[i] != expected) dstContig = NO;
        if ((uint64_t)srcStrides[i] != expected) srcContig = NO;
        expected *= (uint64_t)sliceDims[i];
    }

    uint64_t dstOff0 = 0ULL, srcOff0 = 0ULL;
    for (NSUInteger i = 0u; i < rank; ++i) {
        dstOff0 += (uint64_t)dstOrigin[i] * (uint64_t)dstStrides[i];
        srcOff0 += (uint64_t)srcOrigin[i] * (uint64_t)srcStrides[i];
    }

    if (dstContig && srcContig) {
        memcpy(dstBase + dstOff0 * elemSize, srcBase + srcOff0 * elemSize, (size_t)(expected * elemSize));
        return;
    }

    const BOOL innerContig = (dstStrides[0] == 1 && srcStrides[0] == 1);
    const NSUInteger outerStart = innerContig ? 1u : 0u;
    const size_t rowBytes = innerContig ? ((size_t)sliceDims[0] * elemSize) : elemSize;

    NSInteger coords[MTL_TENSOR_MAX_RANK] = {0};
    for (;;) {
        uint64_t dOff = dstOff0;
        uint64_t sOff = srcOff0;
        for (NSUInteger i = outerStart; i < rank; ++i) {
            dOff += (uint64_t)coords[i] * (uint64_t)dstStrides[i];
            sOff += (uint64_t)coords[i] * (uint64_t)srcStrides[i];
        }
        memcpy(dstBase + dOff * elemSize, srcBase + sOff * elemSize, rowBytes);

        NSUInteger dim = outerStart;
        while (dim < rank) {
            coords[dim] += 1;
            if (coords[dim] < sliceDims[dim]) break;
            coords[dim] = 0;
            ++dim;
        }
        if (dim >= rank) break;
    }
}

@class NMV2Tensor;

@interface NMV2Tensor : NMV2Object <MTLTensor> {
@public
    __weak id<MTLDevice> _device;
    __strong NMV2Buffer *_backingBuffer;
    __strong NMV2Buffer *_airDescriptor;
    __strong id<MTLBuffer> _wrappedBuffer; // non-nil only when buffer-backed
    NSUInteger _bufferOffset;
    NSUInteger _byteSize;
    NSUInteger _elemSize;
    NSUInteger _rank;
    NSInteger _dims[MTL_TENSOR_MAX_RANK];
    NSInteger _strides[MTL_TENSOR_MAX_RANK];
    __strong MTLTensorExtents *_dimensionsObj;
    __strong MTLTensorExtents *_stridesObj;
    MTLTensorDataType _dataType;
    MTLTensorUsage _usage;
    uint64_t _gpuRid;
    NSString *_label;
}
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                          wrappedBuffer:(nullable id<MTLBuffer>)wrappedBuffer
                                 offset:(NSUInteger)offset
                                  error:(NSError **)error;
@end

@implementation NMV2Tensor

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTLTensorDescriptor *)descriptor
                          wrappedBuffer:(nullable id<MTLBuffer>)wrappedBuffer
                                 offset:(NSUInteger)offset
                                  error:(NSError **)error {
    self = [super init];
    if (!self) return nil;

    NSUInteger elemSize = 0u, byteSize = 0u, align = 0u, rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger strides[MTL_TENSOR_MAX_RANK] = {0};
    const BOOL bufferBacked = (wrappedBuffer != nil);
    if (!nm_v2_tensor_validate_and_layout(descriptor, bufferBacked, &elemSize, &byteSize, &align,
                                          dims, strides, &rank, error)) {
        return nil;
    }

    NMV2Buffer *backing = nil;
    if (bufferBacked) {
        if (![wrappedBuffer isKindOfClass:[NMV2Buffer class]] || wrappedBuffer.device != device) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Expected a backing buffer from the tensor device");
            return nil;
        }
        if ((offset % elemSize) != 0u) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Buffer offset must be aligned to element size");
            return nil;
        }
        if (offset > wrappedBuffer.length || byteSize > wrappedBuffer.length - offset) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor exceeds backing buffer length");
            return nil;
        }
        backing = (NMV2Buffer *)wrappedBuffer;
    } else {
        const NSUInteger allocSize = (byteSize < 64u) ? 64u : ((byteSize + 63u) & ~(NSUInteger)63u);
        id<MTLBuffer> b = [device newBufferWithLength:allocSize options:descriptor.resourceOptions];
        if (!b || ![b isKindOfClass:[NMV2Buffer class]]) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Failed to allocate backing buffer for MTLTensor");
            return nil;
        }
        backing = (NMV2Buffer *)b;
        offset = 0u;
    }

    _device = device;
    _backingBuffer = backing;
    _wrappedBuffer = wrappedBuffer;
    _bufferOffset = offset;
    _byteSize = byteSize;
    _elemSize = elemSize;
    _rank = rank;
    memcpy(_dims, dims, sizeof(_dims));
    memcpy(_strides, strides, sizeof(_strides));
    _dimensionsObj = [[MTLTensorExtents alloc] initWithRank:rank values:(rank > 0u ? _dims : nil)];
    _stridesObj = bufferBacked
        ? [[MTLTensorExtents alloc] initWithRank:rank values:(rank > 0u ? _strides : nil)]
        : nil;
    _dataType = descriptor.dataType;
    _usage = descriptor.usage;
    // A view needs its own identity even if another view shares its VA.
    // Words 0..1 hold the base GPU address, words 2..9 the byte strides.
    if (rank > 8 || byteSize > UINT32_MAX) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Unsupported AIR tensor span");
        return nil;
    }
    _airDescriptor = (NMV2Buffer *)[device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    uint32_t *words = (uint32_t *)_airDescriptor.contents;
    if (!words || !backing.gpuAddress || !_airDescriptor.gpuAddress) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Tensor descriptor allocation failed");
        return nil;
    }
    const uint64_t dataVA = backing.gpuAddress + offset;
    memset(words, 0, 64);
    memcpy(words, &dataVA, sizeof(dataVA));
    for (NSUInteger i = 0; i < rank; ++i) {
        if ((NSUInteger)strides[i] > UINT32_MAX / elemSize) {
            if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Tensor stride overflow");
            return nil;
        }
        words[2+i] = (uint32_t)(strides[i] * elemSize);
        // Rank-two matrix operands need bounds for K and partial edge tiles.
        if (rank == 2) words[10+i] = (uint32_t)dims[i];
    }
    _gpuRid = _airDescriptor.gpuAddress;
    nmTensors.bind(_gpuRid, self);
    return self;
}

- (void)dealloc {
    nmTensors.remove(self);
}

// MTLAllocation / MTLResource
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (!_wrappedBuffer && _backingBuffer) _backingBuffer.label = _label;
}
- (MTLCPUCacheMode)cpuCacheMode { return _backingBuffer.cpuCacheMode; }
- (MTLStorageMode)storageMode { return _backingBuffer.storageMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _backingBuffer.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _backingBuffer.resourceOptions; }
- (id<MTLHeap>)heap { return _backingBuffer.heap; }
- (NSUInteger)heapOffset { return _backingBuffer.heapOffset; }
- (NSUInteger)allocatedSize { return _wrappedBuffer ? _byteSize : _backingBuffer.allocatedSize; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { return [_backingBuffer setPurgeableState:state]; }
- (void)makeAliasable { if (!_wrappedBuffer) [_backingBuffer makeAliasable]; }
- (BOOL)isAliasable { return [_backingBuffer isAliasable]; }
- (int)setOwnerWithIdentity:(task_id_token_t)task_id_token { return [_backingBuffer setOwnerWithIdentity:task_id_token]; }

// MTLTensor
- (MTLResourceID)gpuResourceID { return MTLResourceID{_gpuRid}; }
- (nullable id<MTLBuffer>)buffer { return _wrappedBuffer; }
- (NSUInteger)bufferOffset { return _wrappedBuffer ? _bufferOffset : 0u; }
- (nullable MTLTensorExtents *)strides { return _stridesObj; }
- (MTLTensorExtents *)dimensions { return _dimensionsObj; }
- (MTLTensorDataType)dataType { return _dataType; }
- (MTLTensorUsage)usage { return _usage; }
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (NSArray<id<MTLTensorAuxiliaryPlane>> *)auxiliaryPlanes { return @[]; }
#endif

- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    if (!bytes || !sliceOrigin || !sliceDimensions || !strides) return;
    if (sliceOrigin.rank != _rank || sliceDimensions.rank != _rank || strides.rank != _rank) return;
    uint8_t *base = (uint8_t *)[_backingBuffer contents];
    if (!base) return;
    base += _bufferOffset;

    NSInteger dstOrigin[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger sDims[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger srcStrides[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger zeroOrigin[MTL_TENSOR_MAX_RANK] = {0};
    for (NSUInteger i = 0u; i < _rank; ++i) {
        dstOrigin[i] = [sliceOrigin extentAtDimensionIndex:i];
        sDims[i] = [sliceDimensions extentAtDimensionIndex:i];
        srcStrides[i] = [strides extentAtDimensionIndex:i];
        if (dstOrigin[i] < 0 || sDims[i] <= 0 || sDims[i] > _dims[i] - dstOrigin[i] || srcStrides[i] <= 0) return;
    }
    nm_v2_tensor_strided_copy_bytes(base, _strides, dstOrigin,
                                    (const uint8_t *)bytes, srcStrides, zeroOrigin,
                                    sDims, _rank, _elemSize);
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions {
    if (!bytes || !sliceOrigin || !sliceDimensions || !strides) return;
    if (sliceOrigin.rank != _rank || sliceDimensions.rank != _rank || strides.rank != _rank) return;
    const uint8_t *base = (const uint8_t *)[_backingBuffer contents];
    if (!base) return;
    base += _bufferOffset;

    NSInteger srcOrigin[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger sDims[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger dstStrides[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger zeroOrigin[MTL_TENSOR_MAX_RANK] = {0};
    for (NSUInteger i = 0u; i < _rank; ++i) {
        srcOrigin[i] = [sliceOrigin extentAtDimensionIndex:i];
        sDims[i] = [sliceDimensions extentAtDimensionIndex:i];
        dstStrides[i] = [strides extentAtDimensionIndex:i];
        if (srcOrigin[i] < 0 || sDims[i] <= 0 || sDims[i] > _dims[i] - srcOrigin[i] || dstStrides[i] <= 0) return;
    }
    nm_v2_tensor_strided_copy_bytes((uint8_t *)bytes, dstStrides, zeroOrigin,
                                    base, _strides, srcOrigin,
                                    sDims, _rank, _elemSize);
}

#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (void)replaceSliceOrigin:(MTLTensorExtents *)sliceOrigin
           sliceDimensions:(MTLTensorExtents *)sliceDimensions
                     plane:(MTLTensorPlaneType)plane
                 withBytes:(const void *)bytes
                   strides:(MTLTensorExtents *)strides {
    if (plane != MTLTensorPlaneTypeData) return;
    [self replaceSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions withBytes:bytes strides:strides];
}

- (void)getBytes:(void *)bytes
         strides:(MTLTensorExtents *)strides
 fromSliceOrigin:(MTLTensorExtents *)sliceOrigin
 sliceDimensions:(MTLTensorExtents *)sliceDimensions
           plane:(MTLTensorPlaneType)plane {
    if (plane != MTLTensorPlaneTypeData) return;
    [self getBytes:bytes strides:strides fromSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}
#endif

@end

// Helper called from NMV2MTL4ComputeCommandEncoder::copyFromTensor:...
static void nm_v2_mtl4_encode_copy_tensor(id<MTLBlitCommandEncoder> be,
                                          id<MTLTensor> sourceTensor,
                                          MTLTensorExtents *sourceOrigin,
                                          MTLTensorExtents *sourceDimensions,
                                          id<MTLTensor> destinationTensor,
                                          MTLTensorExtents *destinationOrigin,
                                          MTLTensorExtents *destinationDimensions) {
    if (!be || ![sourceTensor isKindOfClass:[NMV2Tensor class]] ||
        ![destinationTensor isKindOfClass:[NMV2Tensor class]]) return;
    NMV2Tensor *src = (NMV2Tensor *)sourceTensor;
    NMV2Tensor *dst = (NMV2Tensor *)destinationTensor;
    if (src->_rank != dst->_rank || src->_elemSize != dst->_elemSize) return;
    const NSUInteger rank = src->_rank;
    const NSUInteger elemSize = src->_elemSize;
    if (!sourceOrigin || !sourceDimensions || !destinationOrigin || !destinationDimensions) return;
    if (sourceOrigin.rank != rank || sourceDimensions.rank != rank ||
        destinationOrigin.rank != rank || destinationDimensions.rank != rank) return;

    if (rank == 0u) {
        [be copyFromBuffer:src->_backingBuffer sourceOffset:src->_bufferOffset
                  toBuffer:dst->_backingBuffer destinationOffset:dst->_bufferOffset
                      size:elemSize];
        return;
    }

    NSInteger sOrig[MTL_TENSOR_MAX_RANK] = {0}, dOrig[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger sDims[MTL_TENSOR_MAX_RANK] = {0};
    for (NSUInteger i = 0u; i < rank; ++i) {
        sOrig[i] = [sourceOrigin extentAtDimensionIndex:i];
        dOrig[i] = [destinationOrigin extentAtDimensionIndex:i];
        sDims[i] = [sourceDimensions extentAtDimensionIndex:i];
        const NSInteger dDim = [destinationDimensions extentAtDimensionIndex:i];
        if (sDims[i] != dDim || sDims[i] <= 0) return;
        if (sOrig[i] < 0 || sDims[i] > src->_dims[i] - sOrig[i]) return;
        if (dOrig[i] < 0 || sDims[i] > dst->_dims[i] - dOrig[i]) return;
    }

    // Check full contiguity for single GPU blit.
    BOOL srcContig = (src->_strides[0] == 1);
    BOOL dstContig = (dst->_strides[0] == 1);
    uint64_t totalElems = (uint64_t)sDims[0];
    for (NSUInteger i = 1u; i < rank; ++i) {
        if ((uint64_t)src->_strides[i] != totalElems) srcContig = NO;
        if ((uint64_t)dst->_strides[i] != totalElems) dstContig = NO;
        totalElems *= (uint64_t)sDims[i];
    }
    uint64_t sBaseOff = 0ULL, dBaseOff = 0ULL;
    for (NSUInteger i = 0u; i < rank; ++i) {
        sBaseOff += (uint64_t)sOrig[i] * (uint64_t)src->_strides[i];
        dBaseOff += (uint64_t)dOrig[i] * (uint64_t)dst->_strides[i];
    }
    if (srcContig && dstContig) {
        [be copyFromBuffer:src->_backingBuffer sourceOffset:src->_bufferOffset + (NSUInteger)(sBaseOff * elemSize)
                  toBuffer:dst->_backingBuffer destinationOffset:dst->_bufferOffset + (NSUInteger)(dBaseOff * elemSize)
                      size:(NSUInteger)(totalElems * elemSize)];
        return;
    }

    // Row-by-row GPU blit for strided / sub-slice copies.
    const BOOL innerContig = (src->_strides[0] == 1 && dst->_strides[0] == 1);
    const NSUInteger outerStart = innerContig ? 1u : 0u;
    const NSUInteger rowBytes = innerContig ? ((NSUInteger)sDims[0] * elemSize) : elemSize;
    NSInteger coords[MTL_TENSOR_MAX_RANK] = {0};
    for (;;) {
        uint64_t sOff = sBaseOff, dOff = dBaseOff;
        for (NSUInteger i = outerStart; i < rank; ++i) {
            sOff += (uint64_t)coords[i] * (uint64_t)src->_strides[i];
            dOff += (uint64_t)coords[i] * (uint64_t)dst->_strides[i];
        }
        [be copyFromBuffer:src->_backingBuffer sourceOffset:src->_bufferOffset + (NSUInteger)(sOff * elemSize)
                  toBuffer:dst->_backingBuffer destinationOffset:dst->_bufferOffset + (NSUInteger)(dOff * elemSize)
                      size:rowBytes];
        NSUInteger dim = outerStart;
        while (dim < rank) {
            coords[dim] += 1;
            if (coords[dim] < sDims[dim]) break;
            coords[dim] = 0;
            ++dim;
        }
        if (dim >= rank) break;
    }
}

@implementation NMV2Buffer (NMV2Metal4Tensor)

- (nullable id<MTLTensor>)_nmv2NewTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                                offset:(NSUInteger)offset
                                                 error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Metal 4 is disabled");
        return nil;
    }
    return [[NMV2Tensor alloc] initWithDevice:_device
                                   descriptor:descriptor
                                wrappedBuffer:self
                                       offset:offset
                                        error:error];
}

@end

@implementation NMV2DeviceMethods (NMV2Metal4Tensor)

- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor *)descriptor {
    NSUInteger elemSize = 0u, byteSize = 0u, align = 0u, rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] = {0}, strides[MTL_TENSOR_MAX_RANK] = {0};
    if (!nm_v2_tensor_validate_and_layout(descriptor, descriptor.strides != nil,
                                          &elemSize, &byteSize, &align, dims, strides, &rank, nil)) {
        return MTLSizeAndAlign{0u, 0u};
    }
    return MTLSizeAndAlign{byteSize, align};
}

- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                            error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Metal 4 is disabled");
        return nil;
    }
    return [[NMV2Tensor alloc] initWithDevice:(id<MTLDevice>)self
                                   descriptor:descriptor
                                wrappedBuffer:nil
                                       offset:0u
                                        error:error];
}

#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                      attachments:(MTLTensorBufferAttachments *)attachments
                                            error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Metal 4 is disabled");
        return nil;
    }
    if (!attachments) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorBufferAttachments is nil");
        return nil;
    }
    id<MTLBuffer> dataBuf = [attachments bufferForPlane:MTLTensorPlaneTypeData];
    if (!dataBuf) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Missing data plane buffer attachment");
        return nil;
    }
    const NSUInteger offset = [attachments offsetForPlane:MTLTensorPlaneTypeData];
    return [[NMV2Tensor alloc] initWithDevice:(id<MTLDevice>)self
                                   descriptor:descriptor
                                wrappedBuffer:dataBuf
                                       offset:offset
                                        error:error];
}
#endif

@end

#endif // defined(__MAC_26_0) || defined(__IPHONE_26_0)
