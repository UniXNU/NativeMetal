// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers: records of ready PM4 in GPU memory, see native_metal/icb_layout.h.

static inline NMV2IndirectCommandBuffer *nm_v2_as_icb(id obj) {
    return [obj isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)obj : nil;
}

@interface NMV2IndirectRenderCommand : NSObject <MTLIndirectRenderCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    uint32_t *_rec, *_desc;
}
@end

@interface NMV2IndirectComputeCommand : NSObject <MTLIndirectComputeCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    uint32_t *_rec;
}
@end

@implementation NMV2IndirectCommandBuffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIndirectCommandBuffer"; }
- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return (MTLStorageMode)((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (NSUInteger)allocatedSize { return _buf.allocatedSize; }
- (NSUInteger)size { return _count; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (BOOL)isAliasable { return NO; }
- (void)makeAliasable {}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { (void)state; return MTLPurgeableStateNonVolatile; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)token { (void)token; return KERN_SUCCESS; }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_buf->_res.gpu_va}; }

- (NmIcbHeader *)_header { return (NmIcbHeader *)[_buf contents]; }
- (uint32_t *)_record:(NSUInteger)i {
    return (uint32_t *)((uint8_t *)[_buf contents] + sizeof(NmIcbHeader) + i * (NSUInteger)_stride);
}
- (uint32_t *)_descriptors:(NSUInteger)i { return [self _record:_count] + i * ([self _header]->desc_stride / 4u); }

+ (instancetype)_withDevice:(NMV2DeviceMethods *)dev
                 descriptor:(MTLIndirectCommandBufferDescriptor *)d
                      count:(NSUInteger)count
                    options:(MTLResourceOptions)options {
    const MTLIndirectCommandType draws = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    const MTLIndirectCommandType kernels =
        MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
    if (!d || count == 0 || (d.commandTypes & ~(draws | kernels)) != 0) return nil;
    const BOOL compute = (d.commandTypes & kernels) != 0;
    if (compute && (d.commandTypes & draws) != 0) return nil;
    NmIcbHeader h{};
    auto record = [&](uint64_t va, uint64_t descVa, uint32_t *words, uint32_t *desc) {
        return compute ? nm_pm4_a740_icb_compute_record(&h, !d.inheritPipelineState, va, words)
                       : nm_pm4_a740_icb_render_record(&h, va, descVa, words, desc);
    };
    if (!d.inheritBuffers) {
        h.vs_count = (uint32_t)MIN(compute ? d.maxKernelBufferBindCount : d.maxVertexBufferBindCount, 31u);
        h.fs_count = compute ? 0u : (uint32_t)MIN(d.maxFragmentBufferBindCount, 31u);
    }
    if (record(0ULL, 0ULL, nullptr, nullptr) != NM_EMIT_OK) return nil;
    NMV2IndirectCommandBuffer *c = [[NMV2IndirectCommandBuffer alloc] init];
    c->_device = (id<MTLDevice>)dev;
    c->_options = options;
    c->_count = count;
    c->_stride = h.stride;
    c->_inheritBuffers = d.inheritBuffers;
    c->_inheritPipeline = d.inheritPipelineState;
    c->_pipelines = [NSMutableSet set];
    c->_buf = nm_v2_as_buffer([(id<MTLDevice>)dev newBufferWithLength:sizeof(h) + count * (h.stride + h.desc_stride)
                                                              options:MTLResourceStorageModeShared]);
    if (!c->_buf || ![c->_buf contents]) return nil;
    const uint64_t va = c->_buf->_res.gpu_va + sizeof(h);
    h.records_lo = (uint32_t)va;
    h.records_hi = (uint32_t)(va >> 32);
    const uint64_t descVa = va + count * h.stride;
    h.desc_lo = (uint32_t)descVa;
    h.desc_hi = (uint32_t)(descVa >> 32);
    *[c _header] = h;
    for (NSUInteger i = 0; i < count; ++i) {
        if (record(va + i * h.stride, descVa + i * h.desc_stride, [c _record:i], [c _descriptors:i]) != NM_EMIT_OK) return nil;
    }
    return c;
}

- (void)resetWithRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return;
    for (NSUInteger i = 0; i < range.length; ++i) [self _record:range.location + i][0] = NM_ICB_NOP(_stride / 4u - 1u);
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)index {
    if (index >= _count || [self _header]->compute_off) return nil;
    NMV2IndirectRenderCommand *r = [[NMV2IndirectRenderCommand alloc] init];
    r->_icb = self;
    r->_rec = [self _record:index];
    r->_desc = [self _descriptors:index];
    return r;
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)index {
    if (index >= _count || ![self _header]->compute_off) return nil;
    NMV2IndirectComputeCommand *r = [[NMV2IndirectComputeCommand alloc] init];
    r->_icb = self;
    r->_rec = [self _record:index];
    return r;
}
@end

@implementation NMV2IndirectRenderCommand
static void nm_v2_icb_set_descriptor(uint32_t *desc, NSUInteger slot, uint64_t va) {
    desc += 16u * slot;
    desc[2] = NM_ICB_D2 | NM_ICB_D2_OFFSET((uint32_t)va);
    desc[4] = (uint32_t)va & ~63u;
    desc[5] = (uint32_t)(va >> 32);
}
static void nm_v2_icb_set_vertex_buffer(const NmIcbHeader *h, uint32_t *rec, uint32_t *desc, NSUInteger i, uint64_t va) {
    if (i >= h->vs_count) return;
    uint32_t *vfd = rec + h->vfd_off + 4u * i, *entry = rec + h->vs_table_off + 2u * i;
    vfd[1] = entry[0] = (uint32_t)va;
    vfd[2] = entry[1] = (uint32_t)(va >> 32);
    nm_v2_icb_set_descriptor(desc, NM_ICB_BUFFER_SLOT(i, 0), va);
}
static void nm_v2_icb_set_fragment_buffer(const NmIcbHeader *h, uint32_t *rec, uint32_t *desc, NSUInteger i, uint64_t va) {
    if (i >= h->fs_count) return;
    uint32_t *entry = rec + h->fs_table_off + 2u * i;
    entry[0] = (uint32_t)va;
    entry[1] = (uint32_t)(va >> 32);
    nm_v2_icb_set_descriptor(desc, NM_ICB_BUFFER_SLOT(i, 1), va);
}
static uint64_t nm_v2_icb_buffer_va(id<MTLBuffer> buffer, NSUInteger offset) {
    NMV2Buffer *b = nm_v2_as_buffer(buffer);
    return b ? b->_res.gpu_va + offset : 0ULL;
}
static void nm_v2_icb_set_pipeline(uint32_t *rec, uint64_t handle) {
    rec[NM_ICB_R_PSO] = (uint32_t)(handle >> 48) | NM_ICB_PSO_GROUP;
    rec[NM_ICB_R_PSO + 1] = (uint32_t)handle;
    rec[NM_ICB_R_PSO + 2] = (uint32_t)(handle >> 32) & 0xFFFFu;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    NMV2RenderPipelineState *p = nm_v2_as_render_pso(pipelineState);
    if (!p || !p->_icbPso) return;
    nm_v2_icb_set_pipeline(_rec, p->_icbPso->_icbHandle);
    NMV2_LOCK_RAW(_icb->_lock) { [_icb->_pipelines addObject:p->_icbPso]; }
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    nm_v2_icb_set_vertex_buffer([_icb _header], _rec, _desc, index, nm_v2_icb_buffer_va(buffer, offset));
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    (void)stride;
    [self setVertexBuffer:buffer offset:offset atIndex:index];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    nm_v2_icb_set_fragment_buffer([_icb _header], _rec, _desc, index, nm_v2_icb_buffer_va(buffer, offset));
}

- (void)_draw:(MTLPrimitiveType)prim
         flags:(uint32_t)flags
         count:(NSUInteger)count
     instances:(NSUInteger)instances
    baseVertex:(NSInteger)baseVertex
  baseInstance:(NSUInteger)baseInstance
       indices:(uint64_t)indices {
    uint32_t *d = _rec + [_icb _header]->draw_off;
    d[1] = ((NM_ICB_PRIM_TYPES >> (4u * ((uint32_t)prim & 7u))) & 15u) | flags;
    d[2] = (uint32_t)instances;
    d[3] = (uint32_t)count;
    if (indices) {
        d[0] = NM_ICB_DRAW_HDR7;
        d[4] = 0u;
        d[5] = (uint32_t)indices;
        d[6] = (uint32_t)(indices >> 32);
        d[7] = (uint32_t)count;
    } else {
        d[0] = NM_ICB_DRAW_HDR3;
        d[4] = NM_ICB_NOP(3u);
    }
    _rec[NM_ICB_R_PC_CNTL] = indices ? 1u : 0u;
    _rec[NM_ICB_R_INDEX_OFFSET] = _rec[NM_ICB_R_VS_PARAMS + 1] = (uint32_t)baseVertex;
    _rec[NM_ICB_R_INSTANCE_OFFSET] = _rec[NM_ICB_R_VS_PARAMS + 2] = (uint32_t)baseInstance;
    _rec[0] = (count && instances) ? NM_ICB_NOP(0u) : NM_ICB_NOP(_icb->_stride / 4u - 1u);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    [self _draw:primitiveType flags:0x180u count:vertexCount instances:instanceCount
     baseVertex:(NSInteger)vertexStart baseInstance:baseInstance indices:0ULL];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    const uint64_t va = nm_v2_icb_buffer_va(indexBuffer, indexBufferOffset);
    if (!va) return;
    const BOOL wide = indexType == MTLIndexTypeUInt32;
    _rec[NM_ICB_R_RESTART_INDEX] = wide ? 0xFFFFFFFFu : 0xFFFFu;
    [self _draw:primitiveType flags:wide ? 0x900u : 0x500u count:indexCount instances:instanceCount
     baseVertex:baseVertex baseInstance:baseInstance indices:va];
}
- (void)setBarrier {}
- (void)clearBarrier {}
- (void)reset { _rec[0] = NM_ICB_NOP(_icb->_stride / 4u - 1u); }
@end

@implementation NMV2IndirectComputeCommand
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    NMV2ComputePipelineState *p = [(id)pipelineState isKindOfClass:[NMV2ComputePipelineState class]]
                                      ? (NMV2ComputePipelineState *)pipelineState : nil;
    if (!p || !p->_icbPso || [_icb _header]->compute_off == NM_ICB_C_PSO) return;
    memcpy(_rec + NM_ICB_C_PSO, p->_icbPso->_icbWords.contents, NM_ICB_C_PSO_WORDS * 4u);
    NMV2_LOCK_RAW(_icb->_lock) { [_icb->_pipelines addObject:p->_icbPso]; }
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    const NmIcbHeader *h = [_icb _header];
    if (index >= h->vs_count) return;
    const uint64_t va = nm_v2_icb_buffer_va(buffer, offset);
    uint32_t *entry = _rec + h->vs_table_off + 2u * index;
    entry[0] = (uint32_t)va;
    entry[1] = (uint32_t)(va >> 32);
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    (void)stride;
    [self setKernelBuffer:buffer offset:offset atIndex:index];
}
- (void)_dispatch:(MTLSize)groups threads:(MTLSize)threads size:(MTLSize)size local:(MTLSize)l {
    uint32_t *c = _rec + [_icb _header]->compute_off;
    const uint32_t params[12] = {
        (uint32_t)groups.width, (uint32_t)groups.height, (uint32_t)groups.depth, 3u,
        (uint32_t)threads.width, (uint32_t)threads.height, (uint32_t)threads.depth, 64u,
        (uint32_t)l.width, (uint32_t)l.height, (uint32_t)l.depth, 6u};
    memcpy(c + NM_ICB_C_PARAMS, params, sizeof(params));
    const uint32_t range[7] = {3u | (uint32_t)(l.width - 1u) << 2 | (uint32_t)(l.height - 1u) << 12 | (uint32_t)(l.depth - 1u) << 22,
                               (uint32_t)size.width, 0u, (uint32_t)size.height, 0u, (uint32_t)size.depth, 0u};
    memcpy(c + NM_ICB_C_NDRANGE, range, sizeof(range));
    memcpy(c + NM_ICB_C_GROUPS, params, 12u);
    _rec[0] = groups.width && groups.height && groups.depth ? NM_ICB_NOP(0u) : NM_ICB_NOP(_icb->_stride / 4u - 1u);
}
- (void)concurrentDispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)l {
    [self _dispatch:g threads:MTLSizeMake(0, 0, 0)
               size:MTLSizeMake(g.width * l.width, g.height * l.height, g.depth * l.depth) local:l];
}
- (void)concurrentDispatchThreads:(MTLSize)t threadsPerThreadgroup:(MTLSize)l {
    if (!l.width || !l.height || !l.depth) return;
    [self _dispatch:MTLSizeMake((t.width + l.width - 1u) / l.width, (t.height + l.height - 1u) / l.height,
                                (t.depth + l.depth - 1u) / l.depth)
            threads:t size:t local:l];
}
- (void)setBarrier { _rec[NM_ICB_C_BARRIER] = NM_ICB_WFI; }
- (void)clearBarrier { _rec[NM_ICB_C_BARRIER] = NM_ICB_NOP(0u); }
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)setStageInRegion:(MTLRegion)region { (void)region; }
- (void)reset { _rec[0] = NM_ICB_NOP(_icb->_stride / 4u - 1u); }
@end

// The commands that run a range which the GPU wrote, see nm_pm4_a740_icb_indirect_range.
static NMV2TransientBO *nm_v2_icb_indirect_range(NMV2CommandBuffer *cb, NMV2IndirectCommandBuffer *c, NMV2Buffer *r,
                                                 NSUInteger offset, uint32_t *setup, uint32_t *parts) {
    if ((offset & 3u) || offset + 8u > r->_length ||
        nm_pm4_a740_icb_indirect_range([c _header], (uint32_t)c->_count, 0ULL, 0ULL, nullptr, setup, parts) != NM_EMIT_OK) {
        return nil;
    }
    NMV2DeviceState *st = nm_v2_cb_device_state(cb);
    NMV2TransientBO *bo = nm_v2_alloc_pooled_staging_bo_state(st, nullptr, 0, 4u * (*setup + 16u * *parts), NO);
    if (!bo || !bo->_res.cpu_ptr ||
        nm_pm4_a740_icb_indirect_range([c _header], (uint32_t)c->_count, r->_res.gpu_va + offset, bo->_res.gpu_va,
                                       (uint32_t *)bo->_res.cpu_ptr, setup, parts) != NM_EMIT_OK) {
        NMV2_LOCK(cb) { cb->_error = nm_make_error(NM_V2_ERR_BACKEND, @"indirect command range failed"); }
        return nil;
    }
    nm_v2_resource_mark_cpu_written(st->_dev, bo->_res.token_id, bo->_res.token_generation, bo->_res.token_kind, bo->_res.token_flags);
    nm_v2_cb_retain_fast(cb, bo);
    nm_v2_cb_retain_fast(cb, r);
    for (const NmV2ResourceInfo &x : {r->_res, c->_buf->_res}) { // 0x1000: read by the CP
        nm_v2_batch_use_resource(cb->_batch, x.token_id, x.token_generation, x.token_kind, x.token_flags, 0x1000u);
    }
    return bo;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation" // categories only to keep this in its own file
@implementation NMV2ComputeCommandEncoder (IndirectCommands)
- (BOOL)_runRecordsIn:(const NmV2ResourceInfo &)res offset:(uint64_t)offset bytes:(uint64_t)bytes {
    const uint64_t maxBytes = 1ULL << 21;
    for (uint64_t at = 0; at < bytes; at += maxBytes) {
        const int32_t rc = nm_v2_batch_dispatch_compute_indirect_ex2(
            _cmdBuf->_batch, res.token_id, res.token_generation, res.token_kind, res.token_flags, offset + at,
            (uint32_t)(MIN(bytes - at, maxBytes) / 4u), 0u, 0u, 0xFCu,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, nullptr, 0u, 0u, 0u, 0u, 0u, 0u);
        if (rc != NM_V2_OK) {
            NMV2_LOCK(_cmdBuf) { _cmdBuf->_error = nm_make_error(rc, @"indirect commands failed"); }
            return NO;
        }
    }
    return YES;
}

// What the commands inherit goes in as one more record in front of them, which dispatches nothing.
- (BOOL)_runInheritedState:(NMV2IndirectCommandBuffer *)c pipeline:(NMV2ComputePipelineState *)p {
    NmIcbHeader h{};
    h.vs_count = c->_inheritBuffers ? 31u : 0u;
    if (nm_pm4_a740_icb_compute_record(&h, true, 0ULL, nullptr) != NM_EMIT_OK) return NO;
    NMV2DeviceState *st = nm_v2_cb_device_state(_cmdBuf);
    NMV2TransientBO *bo = nm_v2_alloc_pooled_staging_bo_state(st, nullptr, 0, h.stride, NO);
    if (!bo || !bo->_res.cpu_ptr) return NO;
    nm_v2_cb_retain_fast(_cmdBuf, bo);
    uint32_t *rec = (uint32_t *)bo->_res.cpu_ptr;
    if (nm_pm4_a740_icb_compute_record(&h, true, bo->_res.gpu_va, rec) != NM_EMIT_OK) return NO;
    if (p) memcpy(rec + NM_ICB_C_PSO, p->_icbWords.contents, NM_ICB_C_PSO_WORDS * 4u);
    for (uint32_t i = 0; i < h.vs_count; ++i) {
        const NmV2ResourceInfo *r = _boundBuffers[i] ? &_boundBuffers[i]->_res
                                  : _boundTransientBuffers[i] ? &_boundTransientBuffers[i]->_res : nullptr;
        if (!r) continue;
        nm_v2_batch_use_resource(_cmdBuf->_batch, r->token_id, r->token_generation, r->token_kind, r->token_flags,
                                 1u | nm_v2_compute_use_res_flag());
        const uint64_t va = r->gpu_va + _boundOffsets[i];
        rec[h.vs_table_off + 2u * i] = (uint32_t)va;
        rec[h.vs_table_off + 2u * i + 1u] = (uint32_t)(va >> 32);
    }
    rec[0] = NM_ICB_NOP(0u);
    rec[h.compute_off + NM_ICB_C_GROUPS - 2u] = NM_ICB_NOP(4u);
    nm_v2_resource_mark_cpu_written(st->_dev, bo->_res.token_id, bo->_res.token_generation, bo->_res.token_kind, bo->_res.token_flags);
    return [self _runRecordsIn:bo->_res offset:0 bytes:h.stride];
}

- (void)_execute:(NMV2IndirectCommandBuffer *)c commands:(BOOL (^)(void))commands {
    NMV2ComputePipelineState *p = _pipeline ? _pipeline->_icbPso : nil;
    if ((c->_inheritPipeline && !p) || ![c _header]->compute_off) {
        NMV2_LOCK(_cmdBuf) {
            _cmdBuf->_error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"no compute pipeline that supports indirect command buffers");
        }
        return;
    }
    if (p) nm_v2_cb_retain_fast(_cmdBuf, p);
    nm_v2_cb_retain_fast(_cmdBuf, c);
    nm_v2_cb_retain_fast(_cmdBuf, c->_buf);
    // What the commands touch is known to nobody here.
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    if ((!c->_inheritBuffers && !c->_inheritPipeline) || [self _runInheritedState:c pipeline:c->_inheritPipeline ? p : nil]) {
        (void)commands();
    }
    [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    _cmdBuf->_hasGpuCommands = YES;
    _computePipelineDirty = _csBindlessDirty = YES;
    _csHasEmittedBindless = _hasLastDpWords = NO;
    _lastCsBindlessPso = nil;
    _csDirtyBufMask = ~0u;
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    NMV2IndirectCommandBuffer *c = nm_v2_as_icb(indirectCommandBuffer);
    if (!_cmdBuf || !_cmdBuf->_batch || !c || range.length == 0 || range.location > c->_count ||
        range.length > c->_count - range.location) {
        return;
    }
    [self _execute:c commands:^{
        return [self _runRecordsIn:c->_buf->_res offset:sizeof(NmIcbHeader) + range.location * (uint64_t)c->_stride
                             bytes:range.length * (uint64_t)c->_stride];
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)offset {
    NMV2IndirectCommandBuffer *c = nm_v2_as_icb(indirectCommandBuffer);
    NMV2Buffer *r = nm_v2_as_buffer(indirectRangeBuffer);
    if (!_cmdBuf || !_cmdBuf->_batch || !c || !r) return;
    uint32_t setup = 0u, parts = 0u;
    NMV2TransientBO *bo = nm_v2_icb_indirect_range(_cmdBuf, c, r, offset, &setup, &parts);
    if (!bo) return;
    [self _execute:c commands:^{
        BOOL ok = [self _runRecordsIn:bo->_res offset:64u * parts bytes:4u * setup];
        for (uint32_t i = 0; ok && i < parts; ++i) ok = [self _runRecordsIn:bo->_res offset:64u * i bytes:64u];
        return ok;
    }];
}
@end

@implementation NMV2RenderCommandEncoder (IndirectCommands)
// Nothing the emitter or this encoder tracks survives a range of indirect commands, or a change of `_pipeline`
// behind the setters' back.
- (void)_forgetEmittedState {
    _pipelineStateDirty = _viewportScissorDirty = _depthBiasDirty = _depthStencilDirty = _blendColorDirty = YES;
    _vertexBuffersDirty = _vsBindlessDirty = _fsBindlessDirty = YES;
    _hasEmittedVsBindless = _hasEmittedFsBindless = _tier2HeapsBound = NO;
    _vsDirtyBufMask = _vsDirectUboDirtyBufMask = _vsDirtyVbSlotMask = ~0u;
    _fsDirtyBufMask = _fsDirectUboDirtyBufMask = ~0u;
}

- (BOOL)_runRecordsIn:(const NmV2ResourceInfo &)res offset:(uint64_t)offset bytes:(uint64_t)bytes prim:(uint32_t)prim {
    const uint64_t maxBytes = 1ULL << 21;
    for (uint64_t at = 0; at < bytes; at += maxBytes) {
        const int32_t rc = nm_v2_batch_draw_primitives_indirect(
            _cmdBuf->_batch, at + maxBytes < bytes ? NM_ICB_PRIM_KEEP_STATE : prim, res.token_id, res.token_generation, res.token_kind, res.token_flags,
            offset + at, (uint32_t)(MIN(bytes - at, maxBytes) / NM_ICB_STRIDE), NM_ICB_STRIDE);
        if (rc != NM_V2_OK) {
            [self _recordError:rc message:@"indirect commands failed"];
            return NO;
        }
    }
    return YES;
}

// What the commands inherit goes in as one more record in front of them: its draw is left out.
- (BOOL)_runInheritedState:(NMV2IndirectCommandBuffer *)c pipeline:(NMV2RenderPipelineState *)p {
    NmIcbHeader h{};
    h.vs_count = h.fs_count = c->_inheritBuffers ? 31u : 0u;
    if (nm_pm4_a740_icb_render_record(&h, 0ULL, 0ULL, nullptr, nullptr) != NM_EMIT_OK) return NO;
    NMV2TransientBO *bo = nm_v2_alloc_pooled_staging_bo_state(nm_v2_cb_device_state(_cmdBuf), nullptr, 0,
                                                              h.stride + h.desc_stride, NO);
    if (!bo || !bo->_res.cpu_ptr) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"indirect command state allocation failed"];
        return NO;
    }
    nm_v2_cb_retain_fast(_cmdBuf, bo);
    uint32_t *rec = (uint32_t *)bo->_res.cpu_ptr, *desc = rec + h.stride / 4u;
    if (nm_pm4_a740_icb_render_record(&h, bo->_res.gpu_va, bo->_res.gpu_va + h.stride, rec, desc) != NM_EMIT_OK) return NO;
    auto lease = [&](const NmV2ResourceInfo &r) {
        nm_v2_batch_use_resource(_cmdBuf->_batch, r.token_id, r.token_generation, r.token_kind, r.token_flags, 0x300u);
        return r.gpu_va;
    };
    for (uint32_t i = 0; i < h.vs_count; ++i) {
        if (_slots->vertexBuffers[i]) {
            nm_v2_icb_set_vertex_buffer(&h, rec, desc, i, lease(_slots->vertexBuffers[i]->_res) + _slots->vertexOffsets[i]);
        } else if (_slots->vertexTransientBuffers[i]) {
            nm_v2_icb_set_vertex_buffer(&h, rec, desc, i, lease(_slots->vertexTransientBuffers[i]->_res) + _slots->vertexOffsets[i]);
        }
        if (_slots->fragmentBuffers[i]) {
            nm_v2_icb_set_fragment_buffer(&h, rec, desc, i, lease(_slots->fragmentBuffers[i]->_res) + _slots->fragmentOffsets[i]);
        } else if (_slots->fragmentTransientBuffers[i]) {
            nm_v2_icb_set_fragment_buffer(&h, rec, desc, i, lease(_slots->fragmentTransientBuffers[i]->_res) + _slots->fragmentOffsets[i]);
        }
    }
    if (c->_inheritPipeline) {
        nm_v2_icb_set_pipeline(rec, (p->_icbHandle & 0xFFFFFFFFFFFFULL) | ((uint64_t)p->_icbInheritedWords << 48));
    }
    rec[0] = NM_ICB_NOP(0u);
    rec[h.draw_off] = NM_ICB_NOP(7u);
    nm_v2_resource_mark_cpu_written(nm_v2_cb_device_state(_cmdBuf)->_dev, bo->_res.token_id, bo->_res.token_generation,
                                    bo->_res.token_kind, bo->_res.token_flags);
    return [self _runRecordsIn:bo->_res offset:0 bytes:h.stride prim:NM_ICB_PRIM_KEEP_STATE];
}

// Runs `commands` with everything around them that the commands do not bring themselves.
- (void)_execute:(NMV2IndirectCommandBuffer *)c commands:(BOOL (^)(void))commands {
    // A pipeline of the right kind has to be bound for the rest of the state, even if every command brings its own.
    __unsafe_unretained NMV2RenderPipelineState *own = _pipeline;
    NMV2RenderPipelineState *p = own ? own->_icbPso : nil;
    if (!p && !c->_inheritPipeline) p = nm_v2_cb_device_state(_cmdBuf)->_lastIcbPso;
    if (!p) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"no pipeline that supports indirect command buffers"];
        return;
    }
    nm_v2_cb_retain_fast(_cmdBuf, p);
    nm_v2_cb_retain_fast(_cmdBuf, c);
    nm_v2_cb_retain_fast(_cmdBuf, c->_buf);
    if (_pendingIndexedDrawCount > 0u && ![self _flushPendingIndexedDraws]) return;
    _pipeline = p;
    [self _forgetEmittedState];
    if ([self _flushDrawState] &&
        ((!c->_inheritBuffers && !c->_inheritPipeline) || [self _runInheritedState:c pipeline:p]) && commands()) {
        _hasDrawnInPass = YES;
        _cmdBuf->_diagDrawCount += 1u;
        _cmdBuf->_hasGpuCommands = YES;
    }
    _pipeline = own;
    [self _forgetEmittedState];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range {
    NMV2IndirectCommandBuffer *c = nm_v2_as_icb(indirectCommandBuffer);
    if (_ended || !_slots || !_cmdBuf || !_cmdBuf->_batch || !c || range.length == 0) return;
    if (range.location > c->_count || range.length > c->_count - range.location) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"indirect command range out of bounds"];
        return;
    }
    [self _execute:c commands:^{
        return [self _runRecordsIn:c->_buf->_res offset:sizeof(NmIcbHeader) + range.location * (uint64_t)c->_stride
                             bytes:range.length * (uint64_t)c->_stride prim:NM_PRIM_TRIANGLE_LIST];
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)offset {
    NMV2IndirectCommandBuffer *c = nm_v2_as_icb(indirectCommandBuffer);
    NMV2Buffer *r = nm_v2_as_buffer(indirectRangeBuffer);
    if (_ended || !_slots || !_cmdBuf || !_cmdBuf->_batch || !c || !r) return;
    uint32_t setup = 0u, parts = 0u;
    NMV2TransientBO *bo = nm_v2_icb_indirect_range(_cmdBuf, c, r, offset, &setup, &parts);
    if (!bo) return;
    [self _execute:c commands:^{
        BOOL ok = [self _runRecordsIn:bo->_res offset:64u * parts bytes:4u * setup prim:NM_ICB_PRIM_KEEP_STATE];
        for (uint32_t i = 0; ok && i < parts; ++i) {
            ok = [self _runRecordsIn:bo->_res offset:64u * i bytes:64u
                                prim:i + 1u < parts ? NM_ICB_PRIM_KEEP_STATE : NM_PRIM_TRIANGLE_LIST];
        }
        return ok;
    }];
}
@end

@implementation NMV2BlitCommandEncoder (IndirectCommands)
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    NMV2IndirectCommandBuffer *c = nm_v2_as_icb(buffer);
    if (!c || range.location > c->_count || range.length > c->_count - range.location) return;
    const uint32_t skip = NM_ICB_NOP(c->_stride / 4u - 1u);
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self fillBuffer:c->_buf range:NSMakeRange(sizeof(NmIcbHeader) + (range.location + i) * c->_stride, 4) pattern4:skip];
    }
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    (void)buffer; (void)range;
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)range
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)index {
    NMV2IndirectCommandBuffer *s = nm_v2_as_icb(source), *d = nm_v2_as_icb(destination);
    if (!s || !d || s->_stride != d->_stride || range.location > s->_count || range.length > s->_count - range.location ||
        index > d->_count || range.length > d->_count - index) {
        return;
    }
    NMV2_LOCK_RAW(d->_lock) { [d->_pipelines unionSet:s->_pipelines]; }
    // Everything but the addresses that point into the record itself.
    const NmIcbHeader *h = [s _header];
    const uint32_t pso = s->_inheritPipeline ? 1u : NM_ICB_R_PARAMS, table = h->vs_table_off;
    const uint32_t kernel[][2] = {{0u, h->compute_off}, {h->compute_off + 8u, NM_ICB_C_END - 8u}, {table, 2u * h->vs_count}};
    const uint32_t render[][2] = {{0u, pso},
                                 {NM_ICB_R_RESTART_INDEX, h->draw_off + 8u - NM_ICB_R_RESTART_INDEX},
                                 {h->vs_table_off, h->fs_table_off - h->vs_table_off + 2u * h->fs_count}};
    for (NSUInteger i = 0; i < range.length; ++i) {
        const NSUInteger from = sizeof(NmIcbHeader) + (range.location + i) * s->_stride;
        const NSUInteger to = sizeof(NmIcbHeader) + (index + i) * d->_stride;
        for (const auto &p : h->compute_off ? kernel : render) {
            if (p[1]) [self copyFromBuffer:s->_buf sourceOffset:from + p[0] * 4u toBuffer:d->_buf destinationOffset:to + p[0] * 4u size:p[1] * 4u];
        }
        if (h->desc_stride) {
            const NSUInteger own = 64u * NM_ICB_BUFFER_SLOT(0u, 0), n = h->desc_stride;
            [self copyFromBuffer:s->_buf sourceOffset:sizeof(NmIcbHeader) + s->_count * s->_stride + (range.location + i) * n + own
                        toBuffer:d->_buf destinationOffset:sizeof(NmIcbHeader) + d->_count * d->_stride + (index + i) * n + own
                            size:n - own];
        }
    }
}
@end
#pragma clang diagnostic pop
