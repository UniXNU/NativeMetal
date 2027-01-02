// SPDX-License-Identifier: BSD-2-Clause-Patent
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)

#include <dlfcn.h>
#include <math.h>
#include <atomic>
#include <vector>
#include <array>
struct NMV2HtpRuntime {
    enum Backend { GPU, HTP, CPU };
    // Row zero is the aggregate. Count accepted primary dispatches once.
    std::atomic<uint64_t> counts[17][3]{};
    void record(uint32_t kind, Backend backend) {
        if (!kind || kind >= 17) return;
        counts[kind][backend].fetch_add(1, std::memory_order_relaxed);
        counts[0][backend].fetch_add(1, std::memory_order_relaxed);
        if (getenv("NM_MTL4_ML_LOG"))
            fprintf(stderr, "[NM-V2 MTL4-ML] op=%u backend=%s gpu_dispatches=%llu htp_dispatches=%llu fallback_dispatches=%llu\n",
                    kind, backend == GPU ? "gpu" : backend == HTP ? "htp" : "cpu",
                    (unsigned long long)counts[0][GPU].load(), (unsigned long long)counts[0][HTP].load(),
                    (unsigned long long)counts[0][CPU].load());
    }
    std::atomic<uint64_t> dmaAllocs{0};
    std::atomic<uint64_t> dmaReuses{0};
    std::atomic<uint64_t> mlBarrierSyncs{0};
    std::atomic<uint64_t> mlFenceUpdates{0};
    std::atomic<uint64_t> mlFenceWaits{0};
    std::atomic<uint64_t> mlSyncErrors{0};
};
static NMV2HtpRuntime &nm_v2_mtl4_htp_runtime() {
    static NMV2HtpRuntime counters;
    return counters;
}
static inline uint16_t nm_v2_f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float nm_v2_f16_to_f32(uint16_t bits) {
    __fp16 h = 0;
    memcpy(&h, &bits, sizeof(bits));
    return (float)h;
}

// ---------------------------------------------------------------------------
// Tensor binding & reflection classes for MLLibrary and MTL4MachineLearningPipeline
// ---------------------------------------------------------------------------

@interface NMV2TensorBinding : NSObject <MTLTensorBinding> {
@public
    NSString *_name;
    MTLBindingAccess _access;
    NSUInteger _index;
    MTLTensorDataType _tensorDataType;
    __strong MTLTensorExtents *_dimensions;
}
- (instancetype)initWithName:(NSString *)name
                       index:(NSUInteger)index
                      access:(MTLBindingAccess)access
                    dataType:(MTLTensorDataType)dataType
                  dimensions:(nullable MTLTensorExtents *)dimensions;
@end

@implementation NMV2TensorBinding
- (instancetype)initWithName:(NSString *)name
                       index:(NSUInteger)index
                      access:(MTLBindingAccess)access
                    dataType:(MTLTensorDataType)dataType
                  dimensions:(nullable MTLTensorExtents *)dimensions {
    self = [super init];
    if (!self) return nil;
    _name = [name copy];
    _index = index;
    _access = access;
    _tensorDataType = dataType;
    _dimensions = [dimensions copy];
    return self;
}
- (NSString *)name { return _name; }
- (MTLBindingType)type { return MTLBindingTypeTensor; }
- (MTLBindingAccess)access { return _access; }
- (NSUInteger)index { return _index; }
- (BOOL)isUsed { return YES; }
- (BOOL)isArgument { return YES; }
- (MTLTensorDataType)tensorDataType { return _tensorDataType; }
- (MTLDataType)indexType { return MTLDataTypeUInt; }
- (nullable MTLTensorExtents *)dimensions { return _dimensions; }
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (NSArray<MTLTensorAuxiliaryPlaneType *> *)auxiliaryPlanes { return @[]; }
#endif
@end

@interface NMV2MTL4MLFunctionReflection : MTLFunctionReflection {
@public
    __strong NSArray<id<MTLBinding>> *_bindings;
}
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>> *)bindings;
@end

@implementation NMV2MTL4MLFunctionReflection
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>> *)bindings {
    self = [super init];
    if (!self) return nil;
    _bindings = [bindings copy] ?: @[];
    return self;
}
- (NSArray<id<MTLBinding>> *)bindings { return _bindings; }
@end

@interface NMV2MTL4MLPipelineReflection : MTL4MachineLearningPipelineReflection {
@public
    __strong NSArray<id<MTLBinding>> *_bindings;
}
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>> *)bindings;
@end

@implementation NMV2MTL4MLPipelineReflection
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>> *)bindings {
    self = [super init];
    if (!self) return nil;
    _bindings = [bindings copy] ?: @[];
    return self;
}
- (NSArray<id<MTLBinding>> *)bindings { return _bindings; }
@end

// ---------------------------------------------------------------------------
// MLLibrary parsed from .mtlpackage (pkgtype == "MLLibrary")
// ---------------------------------------------------------------------------

enum NMV2MLOpKind : uint32_t {
    NM_V2_ML_OP_UNKNOWN   = 0u,
    NM_V2_ML_OP_MATMUL    = 1u,
    NM_V2_ML_OP_ADD       = 2u,
    NM_V2_ML_OP_MUL       = 3u,
    NM_V2_ML_OP_RELU      = 4u,
    NM_V2_ML_OP_GELU      = 5u,
    NM_V2_ML_OP_SILU      = 6u,
    NM_V2_ML_OP_TANH      = 7u,
    NM_V2_ML_OP_SOFTMAX   = 8u,
    NM_V2_ML_OP_LAYERNORM = 9u,
    NM_V2_ML_OP_RMSNORM   = 10u,
    NM_V2_ML_OP_SUB       = 11u,
    NM_V2_ML_OP_DIV       = 12u,
    NM_V2_ML_OP_SIGMOID   = 13u,
    NM_V2_ML_OP_SDPA      = 14u,
    NM_V2_ML_OP_CONV2D    = 15u,
    NM_V2_ML_OP_CHAIN,
    NM_V2_ML_OP_EMIT,
};

static inline bool nm_v2_ml_is_unary_op(NMV2MLOpKind k) {
    switch (k) {
        case NM_V2_ML_OP_RELU:
        case NM_V2_ML_OP_GELU:
        case NM_V2_ML_OP_SILU:
        case NM_V2_ML_OP_TANH:
        case NM_V2_ML_OP_SIGMOID:
        case NM_V2_ML_OP_SOFTMAX:
        case NM_V2_ML_OP_LAYERNORM:
        case NM_V2_ML_OP_RMSNORM:
            return true;
        default:
            return false;
    }
}

static bool nm_v2_ml_apply_unary_in_place(NMV2MLOpKind op,
                                          uint8_t *base,
                                          size_t cols,
                                          size_t rows,
                                          bool fp16) {
    if (!base || cols == 0 || rows == 0 || !nm_v2_ml_is_unary_op(op)) return false;
    const size_t elemSz = fp16 ? sizeof(uint16_t) : sizeof(float);
    if (rows > SIZE_MAX / elemSz / cols) return false;

    uint16_t *const data16 = fp16 ? reinterpret_cast<uint16_t *>(base) : nullptr;
    float *const data32 = fp16 ? nullptr : reinterpret_cast<float *>(base);
    const auto load = [=](size_t i) -> float {
        return fp16 ? nm_v2_f16_to_f32(data16[i]) : data32[i];
    };
    const auto store = [=](size_t i, float value) {
        if (fp16) data16[i] = nm_v2_f32_to_f16(value);
        else data32[i] = value;
    };
    const double count = static_cast<double>(cols);

    for (size_t r = 0; r < rows; ++r) {
        const size_t offset = r * cols;
        if (op == NM_V2_ML_OP_SOFTMAX) {
            float maxVal = load(offset);
            double sum = 1.0;
            for (size_t c = 1; c < cols; ++c) {
                const float x = load(offset + c);
                if (x > maxVal) {
                    sum = sum * static_cast<double>(expf(maxVal - x)) + 1.0;
                    maxVal = x;
                } else {
                    sum += static_cast<double>(expf(x - maxVal));
                }
            }
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = offset + c;
                store(i, static_cast<float>(static_cast<double>(expf(load(i) - maxVal)) / sum));
            }
            continue;
        }
        if (op == NM_V2_ML_OP_LAYERNORM) {
            double sum = 0.0, sumSq = 0.0;
            for (size_t c = 0; c < cols; ++c) {
                const double x = static_cast<double>(load(offset + c));
                sum += x;
                sumSq += x * x;
            }
            const double mean64 = sum / count;
            const double var64 = sumSq / count - mean64 * mean64;
            const float mean = static_cast<float>(mean64);
            const float var = static_cast<float>(var64 < 0.0 ? 0.0 : var64);
            const float denom = sqrtf(var + 1e-5f);
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = offset + c;
                store(i, (load(i) - mean) / denom);
            }
            continue;
        }
        if (op == NM_V2_ML_OP_RMSNORM) {
            double sumSq = 0.0;
            for (size_t c = 0; c < cols; ++c) {
                const double x = static_cast<double>(load(offset + c));
                sumSq += x * x;
            }
            const float denom = sqrtf(static_cast<float>(sumSq / count) + 1e-5f);
            for (size_t c = 0; c < cols; ++c) {
                const size_t i = offset + c;
                store(i, load(i) / denom);
            }
            continue;
        }
        for (size_t c = 0; c < cols; ++c) {
            const size_t i = offset + c;
            const float x = load(i);
            float y;
            switch (op) {
                case NM_V2_ML_OP_RELU:    y = x > 0.0f ? x : 0.0f; break;
                case NM_V2_ML_OP_GELU:    y = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); break;
                case NM_V2_ML_OP_SILU:    y = x / (1.0f + expf(-x)); break;
                case NM_V2_ML_OP_TANH:    y = tanhf(x); break;
                case NM_V2_ML_OP_SIGMOID: y = 1.0f / (1.0f + expf(-x)); break;
                default: return false;
            }
            store(i, y);
        }
    }
    return true;
}

static bool nm_v2_ml_apply_post_ops(const std::vector<NMV2MLOpKind> &postOps, NMV2Tensor *outTensor, NMV2Buffer *scratch) {
    if (postOps.empty()) return true;
    if (!outTensor || !outTensor->_backingBuffer) return false;
    const bool fp16 = outTensor->_dataType == MTLTensorDataTypeFloat16;
    if (!fp16 && outTensor->_dataType != MTLTensorDataTypeFloat32) return false;
    size_t cols = 0, rows = 0;
    if (outTensor->_rank == 2 && outTensor->_dims[0] > 0 && outTensor->_dims[1] > 0) {
        cols = static_cast<size_t>(outTensor->_dims[0]);
        rows = static_cast<size_t>(outTensor->_dims[1]);
    } else if (outTensor->_rank == 4 &&
               outTensor->_dims[0] > 0 && outTensor->_dims[1] > 0 &&
               outTensor->_dims[2] > 0 && outTensor->_dims[3] > 0) {
        cols = static_cast<size_t>(outTensor->_dims[0]) * static_cast<size_t>(outTensor->_dims[1]);
        rows = static_cast<size_t>(outTensor->_dims[2]) * static_cast<size_t>(outTensor->_dims[3]);
    } else {
        return false;
    }
    const size_t elemSz = fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t offset = static_cast<size_t>(outTensor->_bufferOffset);
    const size_t length = static_cast<size_t>([outTensor->_backingBuffer length]);
    if (offset > length || rows > (length - offset) / elemSz / cols) return false;
    uint8_t *const contents = static_cast<uint8_t *>([outTensor->_backingBuffer contents]);
    if (!contents) return false;
    uint8_t *const base = contents + offset;
    const size_t alignment = fp16 ? alignof(uint16_t) : alignof(float);
    if (reinterpret_cast<uintptr_t>(base) % alignment != 0) return false;
    for (const NMV2MLOpKind op : postOps) {
        if (!nm_v2_ml_is_unary_op(op)) return false;
        if (outTensor->_rank == 4 &&
            (op == NM_V2_ML_OP_SOFTMAX || op == NM_V2_ML_OP_LAYERNORM || op == NM_V2_ML_OP_RMSNORM))
            return false;
    }
    if (scratch) {
        // Row-local unary operators share one workspace across the entire chain.
        auto *row = (uint8_t *)scratch->_res.cpu_ptr;
        const size_t bytes = cols * elemSz;
        if (!row || bytes > scratch.length) return false;
        for (size_t r = 0; r < rows; ++r) {
            memcpy(row, base + r * bytes, bytes);
            for (auto op : postOps)
                if (!nm_v2_ml_apply_unary_in_place(op, row, cols, 1, fp16)) return false;
            memcpy(base + r * bytes, row, bytes);
        }
        return true;
    }
    for (const NMV2MLOpKind op : postOps) {
        if (!nm_v2_ml_apply_unary_in_place(op, base, cols, rows, fp16)) return false;
    }
    return true;
}

struct NMV2MLBindingSpec {
    std::string name;
    NSUInteger index = 0u;
    BOOL isOutput = NO;
    MTLTensorDataType dataType = MTLTensorDataTypeFloat32;
    NSUInteger rank = 2u;
};

@interface NMV2MLLibrary : NMV2Object <MTLLibrary> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    NSString *_entryName;
    NMV2MLOpKind _opKind;
    std::vector<NMV2MLOpKind> _postOps;
    std::vector<NMV2MLBindingSpec> _bindingSpecs;
    __strong NMV2MTL4MLFunctionReflection *_reflection;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                     entryName:(NSString *)entryName
                        opKind:(NMV2MLOpKind)opKind
                         specs:(std::vector<NMV2MLBindingSpec>)specs;
@end

@implementation NMV2MLLibrary
- (instancetype)initWithDevice:(id<MTLDevice>)device
                     entryName:(NSString *)entryName
                        opKind:(NMV2MLOpKind)opKind
                         specs:(std::vector<NMV2MLBindingSpec>)specs {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _entryName = [entryName copy] ?: @"main";
    _opKind = opKind;
    _bindingSpecs = std::move(specs);

    NSMutableArray<id<MTLBinding>> *bindings = [NSMutableArray arrayWithCapacity:_bindingSpecs.size()];
    for (const auto &sp : _bindingSpecs) {
        NSInteger dynDims[MTL_TENSOR_MAX_RANK];
        for (NSUInteger i = 0u; i < sp.rank && i < MTL_TENSOR_MAX_RANK; ++i) dynDims[i] = -1;
        MTLTensorExtents *ext = [[MTLTensorExtents alloc] initWithRank:sp.rank values:dynDims];
        NSString *bName = [NSString stringWithUTF8String:sp.name.c_str()];
        MTLBindingAccess acc = sp.isOutput ? MTLBindingAccessWriteOnly : MTLBindingAccessReadOnly;
        [bindings addObject:[[NMV2TensorBinding alloc] initWithName:bName
                                                              index:sp.index
                                                             access:acc
                                                           dataType:sp.dataType
                                                         dimensions:ext]];
    }
    _reflection = [[NMV2MTL4MLFunctionReflection alloc] initWithBindings:bindings];
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSArray<NSString *> *)functionNames { return @[_entryName]; }
- (MTLLibraryType)type { return MTLLibraryTypeExecutable; }
- (NSString *)installName { return nil; }
- (nullable id<MTLFunction>)newFunctionWithName:(NSString *)functionName { (void)functionName; return nil; }
- (nullable MTLFunctionReflection *)reflectionForFunctionWithName:(NSString *)functionName {
    if (!functionName || ![functionName isEqualToString:_entryName]) return nil;
    return _reflection;
}
@end

static BOOL nm_v2_bytes_contains(NSData *data, const char *needle) {
    if (!data || !needle) return NO;
    const size_t nlen = strlen(needle);
    if (nlen == 0u || data.length < nlen) return NO;
    const uint8_t *p = (const uint8_t *)data.bytes;
    const size_t limit = data.length - nlen;
    for (size_t i = 0u; i <= limit; ++i) {
        if (memcmp(p + i, needle, nlen) == 0) return YES;
    }
    return NO;
}

static id<MTLLibrary> nm_v2_mtl4_new_ml_library_from_package(id<MTLDevice> device,
                                                             NSURL *url,
                                                             NSError **error) {
    if (!url || !url.isFileURL) return nil;
    NSFileManager *fm = [NSFileManager defaultManager];
    BOOL isDir = NO;
    if (![fm fileExistsAtPath:url.path isDirectory:&isDir] || !isDir) return nil;

    NSURL *manifestURL = [url URLByAppendingPathComponent:@"manifest.json"];
    NSData *manifestData = [NSData dataWithContentsOfURL:manifestURL];
    if (!manifestData) return nil;

    id jsonObj = [NSJSONSerialization JSONObjectWithData:manifestData options:0 error:nil];
    if (![jsonObj isKindOfClass:[NSDictionary class]]) return nil;
    NSDictionary *pkg = jsonObj[@"mtlpackage"];
    if (![pkg isKindOfClass:[NSDictionary class]]) return nil;
    if (![pkg[@"pkgtype"] isEqual:@"MLLibrary"] ||
        ![pkg[@"content"] isKindOfClass:[NSDictionary class]] ||
        ![pkg[@"version"] isKindOfClass:[NSDictionary class]] ||
        ![pkg[@"version"][@"major"] isEqual:@1]) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unknown ML package type or version");
        return nil;
    }

    NSString *mpsPkgName = pkg[@"content"][@"mpspkgname"];
    if (![mpsPkgName isKindOfClass:[NSString class]] || ![mpsPkgName.pathExtension isEqual:@"mpsgraphpackage"] ||
        ![mpsPkgName.lastPathComponent isEqual:mpsPkgName]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"MLLibrary manifest missing mpspkgname");
        return nil;
    }
    NSURL *mpsDir = [url URLByAppendingPathComponent:mpsPkgName];
    if (![mpsDir.URLByResolvingSymlinksInPath.path isEqual:
          [url.URLByResolvingSymlinksInPath.path stringByAppendingPathComponent:mpsPkgName]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid ML package directory");
        return nil;
    }
    NSURL *plistURL = [mpsDir URLByAppendingPathComponent:@"manifest.plist"];
    NSDictionary *plist = [NSDictionary dictionaryWithContentsOfURL:plistURL];
    NSString *modelFile = @"model_0.mpsgraph";
    if ([plist isKindOfClass:[NSDictionary class]]) {
        NSDictionary *pv = plist[@"Package Version"];
        if ([pv isKindOfClass:[NSDictionary class]]) {
            for (id verKey in pv) {
                NSDictionary *entry = pv[verKey];
                if ([entry isKindOfClass:[NSDictionary class]] &&
                    [entry[@"Original"] isKindOfClass:[NSString class]]) {
                    modelFile = entry[@"Original"];
                    break;
                }
            }
        }
    }

    if (![modelFile.pathExtension isEqual:@"mpsgraph"] || ![modelFile.lastPathComponent isEqual:modelFile]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid MPSGraph model filename");
        return nil;
    }
    NSURL *modelURL = [mpsDir URLByAppendingPathComponent:modelFile];
    if (![modelURL.URLByResolvingSymlinksInPath.path.stringByDeletingLastPathComponent
          isEqual:[url.URLByResolvingSymlinksInPath.path stringByAppendingPathComponent:mpsPkgName]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Unexpected ML package model location");
        return nil;
    }
    NSData *modelData = [NSData dataWithContentsOfURL:modelURL];
    if (!modelData || modelData.length == 0u) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"MLLibrary missing .mpsgraph payload");
        return nil;
    }

    NMV2MLOpKind opKind = NM_V2_ML_OP_UNKNOWN;
    std::vector<NMV2MLOpKind> postOps;
    // Match complete operation names in the MLIR string table. Substrings
    // such as "mul" in "matmul" or "add" in an argument name are ambiguous.
    const auto *bytes = static_cast<const uint8_t *>(modelData.bytes);
    auto isName = [](uint8_t c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    // Explicit linear program for NativeMetal packages. Never infer extra
    // inputs or observable outputs from unordered MLIR string tables.
    constexpr char header[] = "nmv2_chain_f32 ";
    const bool chain = modelData.length >= sizeof(header)-1 &&
                       !memcmp(bytes, header, sizeof(header)-1);
    std::vector<NMV2MLOpKind> seqOps;
    for (size_t i = chain ? sizeof(header)-1 : 0; i < modelData.length;) {
        if (chain && !isName(bytes[i]) && !isspace(bytes[i])) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid ML chain token");
            return nil;
        }
        if (!isName(bytes[i])) { ++i; continue; }
        size_t start = i++;
        while (i < modelData.length && isName(bytes[i])) ++i;
        auto matches = [&](const char *name) {
            return i - start == strlen(name) && !memcmp(bytes + start, name, i - start);
        };
        NMV2MLOpKind found = NM_V2_ML_OP_UNKNOWN;
        if (matches("matmul")) found = NM_V2_ML_OP_MATMUL;
        else if (matches("relu")) found = NM_V2_ML_OP_RELU;
        else if (matches("gelu")) found = NM_V2_ML_OP_GELU;
        else if (matches("silu")) found = NM_V2_ML_OP_SILU;
        else if (matches("tanh")) found = NM_V2_ML_OP_TANH;
        else if (matches("softmax")) found = NM_V2_ML_OP_SOFTMAX;
        else if (matches("layer_norm") || matches("layernorm")) found = NM_V2_ML_OP_LAYERNORM;
        else if (matches("rms_norm") || matches("rmsnorm")) found = NM_V2_ML_OP_RMSNORM;
        else if (matches("add")) found = NM_V2_ML_OP_ADD;
        else if (matches("mul")) found = NM_V2_ML_OP_MUL;
        else if (matches("sub")) found = NM_V2_ML_OP_SUB;
        else if (matches("div")) found = NM_V2_ML_OP_DIV;
        else if (matches("sigmoid")) found = NM_V2_ML_OP_SIGMOID;
        else if (matches("scaled_dot_product_attention") || matches("sdpa") || matches("attention")) found = NM_V2_ML_OP_SDPA;
        else if (matches("conv2d") || matches("convolution_2d")) found = NM_V2_ML_OP_CONV2D;
        else if (chain && matches("emit")) found = NM_V2_ML_OP_EMIT;
        else if (!chain) continue;
        seqOps.push_back(found);
    }
    if (chain) {
        // Start with input 0. Binary ops consume one more input, unary
        // ops update the accumulator and emit snapshots it to the next output.
        size_t inputs = 1, outputs = 0;
        bool valid = !seqOps.empty() && seqOps.back() == NM_V2_ML_OP_EMIT;
        for (auto op : seqOps) {
            if (op == NM_V2_ML_OP_EMIT) ++outputs;
            else if (op == NM_V2_ML_OP_ADD || op == NM_V2_ML_OP_MUL ||
                     op == NM_V2_ML_OP_SUB || op == NM_V2_ML_OP_DIV) ++inputs;
            else if (!nm_v2_ml_is_unary_op(op)) valid = false;
        }
        if (!valid || inputs + outputs > kNmV2Mtl4MaxBufs) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid ML chain or too many bindings");
            return nil;
        }
        std::vector<NMV2MLBindingSpec> layout;
        for (size_t i = 0; i < inputs + outputs; ++i) {
            bool output = i >= inputs;
            layout.push_back({(output ? "output" : "input") + std::to_string(output ? i-inputs : i),
                              i, (BOOL)output, MTLTensorDataTypeFloat32, 2u});
        }
        auto *lib = [[NMV2MLLibrary alloc] initWithDevice:device entryName:@"main"
                                                   opKind:NM_V2_ML_OP_CHAIN specs:std::move(layout)];
        lib->_postOps = std::move(seqOps);
        lib.label = url.lastPathComponent;
        return lib;
    }
    if (!seqOps.empty()) {
        bool validChain = true;
        for (size_t k = 1; k < seqOps.size(); ++k) {
            if (!nm_v2_ml_is_unary_op(seqOps[k])) {
                validChain = false;
                break;
            }
        }
        if (validChain) {
            opKind = seqOps[0];
            postOps.assign(seqOps.begin() + 1, seqOps.end());
        }
    }

    if (opKind == NM_V2_ML_OP_UNKNOWN) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unsupported MPSGraph op in MLLibrary package");
        return nil;
    }

    const MTLTensorDataType dt = nm_v2_bytes_contains(modelData, "f16")
        ? MTLTensorDataTypeFloat16 : MTLTensorDataTypeFloat32;

    std::vector<NMV2MLBindingSpec> specs;
    if (opKind == NM_V2_ML_OP_MATMUL || opKind == NM_V2_ML_OP_ADD || opKind == NM_V2_ML_OP_MUL ||
        opKind == NM_V2_ML_OP_SUB || opKind == NM_V2_ML_OP_DIV) {
        std::string n0 = nm_v2_bytes_contains(modelData, "inputA") ? "inputA" : "input0";
        std::string n1 = nm_v2_bytes_contains(modelData, "inputB") ? "inputB" : "input1";
        std::string n2 = nm_v2_bytes_contains(modelData, "output") ? "output" : "output0";
        specs.push_back({n0, 0u, NO,  dt, 2u});
        specs.push_back({n1, 1u, NO,  dt, 2u});
        specs.push_back({n2, 2u, YES, dt, 2u});
    } else if (opKind == NM_V2_ML_OP_CONV2D) {
        std::string n0 = nm_v2_bytes_contains(modelData, "inputA") ? "inputA" : "input0";
        std::string n1 = nm_v2_bytes_contains(modelData, "weight") ? "weight" : "input1";
        std::string n2 = nm_v2_bytes_contains(modelData, "output") ? "output" : "output0";
        specs.push_back({n0, 0u, NO,  dt, 4u});
        specs.push_back({n1, 1u, NO,  dt, 4u});
        specs.push_back({n2, 2u, YES, dt, 4u});
    } else if (opKind == NM_V2_ML_OP_SDPA) {
        std::string n0 = nm_v2_bytes_contains(modelData, "query") ? "query" : "input0";
        std::string n1 = nm_v2_bytes_contains(modelData, "key") ? "key" : "input1";
        std::string n2 = nm_v2_bytes_contains(modelData, "value") ? "value" : "input2";
        std::string n3 = nm_v2_bytes_contains(modelData, "output") ? "output" : "output0";
        specs.push_back({n0, 0u, NO,  dt, 2u});
        specs.push_back({n1, 1u, NO,  dt, 2u});
        specs.push_back({n2, 2u, NO,  dt, 2u});
        specs.push_back({n3, 3u, YES, dt, 2u});
    } else if (opKind == NM_V2_ML_OP_RELU ||
               opKind == NM_V2_ML_OP_GELU ||
               opKind == NM_V2_ML_OP_SILU ||
               opKind == NM_V2_ML_OP_TANH ||
               opKind == NM_V2_ML_OP_SIGMOID ||
               opKind == NM_V2_ML_OP_SOFTMAX ||
               opKind == NM_V2_ML_OP_LAYERNORM ||
               opKind == NM_V2_ML_OP_RMSNORM) {
        std::string n0 = nm_v2_bytes_contains(modelData, "inputA") ? "inputA" : "input0";
        std::string n1 = nm_v2_bytes_contains(modelData, "output") ? "output" : "output0";
        specs.push_back({n0, 0u, NO,  dt, 2u});
        specs.push_back({n1, 1u, YES, dt, 2u});
    }

    NMV2MLLibrary *lib = [[NMV2MLLibrary alloc] initWithDevice:device
                                                     entryName:@"main"
                                                        opKind:opKind
                                                         specs:std::move(specs)];
    lib->_postOps = std::move(postOps);
    lib.label = url.lastPathComponent;
    return lib;
}

// ---------------------------------------------------------------------------
// NMV2MTL4MachineLearningPipelineState
// ---------------------------------------------------------------------------

struct NMV2MLConcreteBinding {
    std::string name;
    NSUInteger index = 0u;
    BOOL isOutput = NO;
    MTLTensorDataType dataType = MTLTensorDataTypeFloat32;
    NSUInteger rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] = {0};
};

@interface NMV2MTL4MachineLearningPipelineState : NMV2Object <MTL4MachineLearningPipelineState> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    NMV2MLOpKind _opKind;
    std::vector<NMV2MLOpKind> _postOps;
    std::vector<NMV2MLConcreteBinding> _bindings;
    __strong NMV2MTL4MLPipelineReflection *_reflection;
    NSUInteger _intermediatesHeapSize;
}
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                  error:(NSError **)error;
@end

@implementation NMV2MTL4MachineLearningPipelineState
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                             descriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                  error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    if (!descriptor || ![descriptor.machineLearningFunctionDescriptor isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported userInfo:nil];
        return nil;
    }
    MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)descriptor.machineLearningFunctionDescriptor;
    if (![lfd.library isKindOfClass:[NMV2MLLibrary class]]) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported userInfo:nil];
        return nil;
    }
    NMV2MLLibrary *mlLib = (NMV2MLLibrary *)lfd.library;
    if (lfd.name && ![lfd.name isEqualToString:mlLib->_entryName]) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound userInfo:nil];
        return nil;
    }

    _device = device;
    _label = [descriptor.label copy] ?: mlLib->_entryName;
    _opKind = mlLib->_opKind;
    _postOps = mlLib->_postOps;

    // Resolve input shapes from descriptor
    for (const auto &sp : mlLib->_bindingSpecs) {
        NMV2MLConcreteBinding cb;
        cb.name = sp.name;
        cb.index = sp.index;
        cb.isOutput = sp.isOutput;
        cb.dataType = sp.dataType;
        cb.rank = sp.rank;
        if (!sp.isOutput) {
            MTLTensorExtents *ext = [descriptor inputDimensionsAtBufferIndex:(NSInteger)sp.index];
            if (!ext || ext.rank != sp.rank) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Missing or mismatched ML input tensor dimensions");
                return nil;
            }
            for (NSUInteger i = 0u; i < sp.rank; ++i) {
                cb.dims[i] = [ext extentAtDimensionIndex:i];
                if (cb.dims[i] <= 0 || cb.dims[i] > UINT32_MAX) {
                    if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"ML input tensor dimensions must be static and > 0");
                    return nil;
                }
            }
        }
        if (!sp.isOutput && sp.rank == 2 && cb.dims[0] > (INT32_MAX - 4095) / 4 / cb.dims[1]) {
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"ML input exceeds RPC allocation limit");
            return nil;
        }
        _bindings.push_back(cb);
    }

    // Infer output shapes (Metal tensor extents are innermost-first: [cols, rows])
    if (_opKind == NM_V2_ML_OP_CHAIN) {
        const auto &first = _bindings.front();
        for (auto &b : _bindings) {
            if (!b.isOutput && (b.dims[0] != first.dims[0] || b.dims[1] != first.dims[1])) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"ML chain requires matching input shapes");
                return nil;
            }
            b.dims[0] = first.dims[0];
            b.dims[1] = first.dims[1];
        }
        _intermediatesHeapSize = first.dims[0] * first.dims[1] * sizeof(float);
    } else if (_opKind == NM_V2_ML_OP_MATMUL && _bindings.size() == 3u) {
        const auto &a = _bindings[0]; // [K, M]
        const auto &b = _bindings[1]; // [N, K]
        auto &out = _bindings[2];
        if (a.dims[0] != b.dims[1]) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Matmul inner dimensions do not match (A.cols != B.rows)");
            return nil;
        }
        out.dims[0] = b.dims[0]; // N (columns)
        out.dims[1] = a.dims[1]; // M (rows)
        if (out.dims[0] > (INT32_MAX - 4095) / 4 / out.dims[1]) {
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"ML output exceeds RPC allocation limit");
            return nil;
        }
        const NSUInteger elemSz = nm_v2_tensor_elem_size(out.dataType);
        _intermediatesHeapSize = std::max<NSUInteger>(4096u, (NSUInteger)(out.dims[0] * out.dims[1] * (NSInteger)elemSz));
    } else if ((_opKind == NM_V2_ML_OP_ADD || _opKind == NM_V2_ML_OP_MUL ||
                _opKind == NM_V2_ML_OP_SUB || _opKind == NM_V2_ML_OP_DIV) && _bindings.size() == 3u) {
        const auto &a = _bindings[0];
        const auto &b = _bindings[1];
        auto &out = _bindings[2];
        if (a.dims[0] != b.dims[0] || a.dims[1] != b.dims[1]) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Elementwise ML input dimensions must match");
            return nil;
        }
        out.dims[0] = a.dims[0];
        out.dims[1] = a.dims[1];
        _intermediatesHeapSize = 4096u;
    } else if (_opKind == NM_V2_ML_OP_CONV2D && _bindings.size() == 3u) {
        const auto &x = _bindings[0]; // [W_in, H_in, C_in, N]
        const auto &w = _bindings[1]; // [kW, kH, C_in, C_out]
        auto &out = _bindings[2];     // [W_out, H_out, C_out, N]
        if (x.dims[0] < w.dims[0] || x.dims[1] < w.dims[1] || x.dims[2] != w.dims[2]) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Conv2D input/weight dimensions mismatch");
            return nil;
        }
        out.dims[0] = x.dims[0] - w.dims[0] + 1;
        out.dims[1] = x.dims[1] - w.dims[1] + 1;
        out.dims[2] = w.dims[3];
        out.dims[3] = x.dims[3];
        _intermediatesHeapSize = 4096u;
    } else if (_opKind == NM_V2_ML_OP_SDPA && _bindings.size() == 4u) {
        const auto &q = _bindings[0]; // [d_k, seq_q]
        const auto &k = _bindings[1]; // [d_k, seq_k]
        const auto &v = _bindings[2]; // [d_v, seq_k]
        auto &out = _bindings[3];     // [d_v, seq_q]
        if (q.dims[0] != k.dims[0] || k.dims[1] != v.dims[1]) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"SDPA Q/K/V dimensions mismatch");
            return nil;
        }
        out.dims[0] = v.dims[0];
        out.dims[1] = q.dims[1];
        _intermediatesHeapSize = std::max<NSUInteger>(4096u, (NSUInteger)(k.dims[1] * (NSInteger)sizeof(double)));
    } else if ((_opKind == NM_V2_ML_OP_RELU ||
                _opKind == NM_V2_ML_OP_GELU ||
                _opKind == NM_V2_ML_OP_SILU ||
                _opKind == NM_V2_ML_OP_TANH ||
                _opKind == NM_V2_ML_OP_SIGMOID ||
                _opKind == NM_V2_ML_OP_SOFTMAX ||
                _opKind == NM_V2_ML_OP_LAYERNORM ||
                _opKind == NM_V2_ML_OP_RMSNORM) &&
               _bindings.size() == 2u) {
        _bindings[1].dims[0] = _bindings[0].dims[0];
        _bindings[1].dims[1] = _bindings[0].dims[1];
        _intermediatesHeapSize = 4096u;
    } else {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unsupported ML pipeline binding layout");
        return nil;
    }

    if (!_postOps.empty() && _opKind != NM_V2_ML_OP_CHAIN) {
        const auto &out = _bindings.back();
        NSUInteger row = out.dataType == MTLTensorDataTypeFloat16 ? 2 : 4;
        for (unsigned i = 0; i < (out.rank == 4 ? 2u : 1u); ++i) {
            if (__builtin_mul_overflow(row, (NSUInteger)out.dims[i], &row)) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"ML scratch size overflow");
                return nil;
            }
        }
        _intermediatesHeapSize = std::max(_intermediatesHeapSize, row);
    }
    if (_intermediatesHeapSize > UINT32_MAX - 63u) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"ML scratch exceeds heap buffer limit");
        return nil;
    }
    _intermediatesHeapSize = (_intermediatesHeapSize + 63u) & ~NSUInteger(63);
    NSMutableArray<id<MTLBinding>> *reflBindings = [NSMutableArray arrayWithCapacity:_bindings.size()];
    for (const auto &cb : _bindings) {
        MTLTensorExtents *ext = [[MTLTensorExtents alloc] initWithRank:cb.rank values:cb.dims];
        NSString *bName = [NSString stringWithUTF8String:cb.name.c_str()];
        MTLBindingAccess acc = cb.isOutput ? MTLBindingAccessWriteOnly : MTLBindingAccessReadOnly;
        [reflBindings addObject:[[NMV2TensorBinding alloc] initWithName:bName
                                                                  index:cb.index
                                                                 access:acc
                                                               dataType:cb.dataType
                                                             dimensions:ext]];
    }
    _reflection = [[NMV2MTL4MLPipelineReflection alloc] initWithBindings:reflBindings];
    return self;
}

- (nullable NSString *)label { return _label; }
- (id<MTLDevice>)device { return _device; }
- (nullable MTL4MachineLearningPipelineReflection *)reflection { return _reflection; }
- (NSUInteger)intermediatesHeapSize { return _intermediatesHeapSize; }
- (NSUInteger)allocatedSize { return _intermediatesHeapSize; }
@end

// ---------------------------------------------------------------------------
// ML Dispatch execution (Hexagon v73 HTP primary + exact CPU fallback)
// ---------------------------------------------------------------------------

struct NMV2MTL4MLDispatch {
    __strong NMV2MTL4MachineLearningPipelineState *pso;
    std::vector<NMV2Tensor *> tensors;
    __strong NMV2Buffer *scratch = nil;
};

static bool nm_v2_mtl4_valid_bindings(const NMV2MTL4MLDispatch &d) {
    if (!d.pso || d.tensors.size() < 2 || d.tensors.size() > kNmV2Mtl4MaxBufs ||
        d.tensors.size() != d.pso->_bindings.size()) return false;
    for (size_t i = 0; i < d.tensors.size(); ++i) {
        const auto &spec = d.pso->_bindings[i];
        auto *t = d.tensors[i];
        if (!t || !t->_backingBuffer || !t->_elemSize || t->_dataType != spec.dataType ||
            t->_rank != spec.rank || (spec.rank != 2 && spec.rank != 4)) return false;
        NSUInteger elements = 1, bytes;
        for (unsigned axis = 0; axis < spec.rank; ++axis) {
            if (!spec.dims[axis] || t->_dims[axis] != spec.dims[axis] ||
                (NSUInteger)t->_strides[axis] != elements ||
                __builtin_mul_overflow(elements, spec.dims[axis], &elements)) return false;
        }
        if (__builtin_mul_overflow(elements, t->_elemSize, &bytes) || bytes != t->_byteSize ||
            t->_bufferOffset % t->_elemSize || t->_bufferOffset > t->_backingBuffer.length ||
            bytes > t->_backingBuffer.length - t->_bufferOffset) return false;
        for (size_t j = 0; j < i; ++j) {
            auto *u = d.tensors[j];
            if ((spec.isOutput || d.pso->_bindings[j].isOutput) &&
                u->_backingBuffer == t->_backingBuffer &&
                u->_bufferOffset < t->_bufferOffset + bytes &&
                t->_bufferOffset < u->_bufferOffset + u->_byteSize) return false;
        }
    }
    return true;
}

static bool nm_v2_mtl4_execute_ml_dispatch_impl(const NMV2MTL4MLDispatch &d) {
    if (!nm_v2_mtl4_valid_bindings(d)) return false;
    auto *pso = d.pso;
    if (pso->_opKind == NM_V2_ML_OP_CHAIN) {
        size_t cols = pso->_bindings[0].dims[0], rows = pso->_bindings[0].dims[1];
        const size_t count = cols * rows, bytes = count * sizeof(float);
        std::vector<float *> data;
        size_t input = 1, output = 0;
        for (auto *t : d.tensors) {
            auto *ptr = (uint8_t *)t->_backingBuffer.contents;
            if (!ptr || t->_bufferOffset % alignof(float) ||
                t->_bufferOffset > t->_backingBuffer.length ||
                bytes > t->_backingBuffer.length - t->_bufferOffset) return false;
            if (!pso->_bindings[data.size()].isOutput) ++output;
            data.push_back((float *)(ptr + t->_bufferOffset));
        }
        std::vector<float> fallback;
        if (!d.scratch) fallback.resize(count);
        float *acc = d.scratch ? (float *)d.scratch->_res.cpu_ptr : fallback.data();
        memcpy(acc, data[0], bytes);
        for (auto op : pso->_postOps) {
            if (op == NM_V2_ML_OP_EMIT) {
                memcpy(data[output++], acc, bytes);
            } else if (nm_v2_ml_is_unary_op(op)) {
                if (!nm_v2_ml_apply_unary_in_place(op, (uint8_t *)acc, cols, rows, false)) return false;
            } else {
                const float *rhs = data[input++];
                for (size_t i = 0; i < count; ++i) {
                    switch (op) {
                        case NM_V2_ML_OP_ADD: acc[i] += rhs[i]; break;
                        case NM_V2_ML_OP_SUB: acc[i] -= rhs[i]; break;
                        case NM_V2_ML_OP_MUL: acc[i] *= rhs[i]; break;
                        case NM_V2_ML_OP_DIV: acc[i] /= rhs[i]; break;
                        default: return false;
                    }
                }
            }
        }
        nm_v2_mtl4_htp_runtime().record(pso->_opKind, NMV2HtpRuntime::CPU);
        return true;
    }
    auto &htp = nm_v2_mtl4_htp_runtime();

    if (pso->_opKind == NM_V2_ML_OP_CONV2D) {
        if (d.tensors.size() != 3u) return false;
        auto tX = d.tensors[0];
        auto tW = d.tensors[1];
        auto tY = d.tensors[2];
        if (!tX || !tW || !tY || !tX->_backingBuffer || !tW->_backingBuffer || !tY->_backingBuffer)
            return false;
        const auto dtype = tX->_dataType;
        if (tW->_dataType != dtype || tY->_dataType != dtype ||
            (dtype != MTLTensorDataTypeFloat32 && dtype != MTLTensorDataTypeFloat16))
            return false;
        for (size_t i = 0; i < 4u; ++i) {
            if (tX->_dims[i] <= 0 || tW->_dims[i] <= 0 || tY->_dims[i] <= 0) return false;
        }
        const size_t W = static_cast<size_t>(tX->_dims[0]);
        const size_t H = static_cast<size_t>(tX->_dims[1]);
        const size_t Cin = static_cast<size_t>(tX->_dims[2]);
        const size_t N = static_cast<size_t>(tX->_dims[3]);
        const size_t kW = static_cast<size_t>(tW->_dims[0]);
        const size_t kH = static_cast<size_t>(tW->_dims[1]);
        const size_t Cout = static_cast<size_t>(tW->_dims[3]);
        if (W < kW || H < kH || static_cast<size_t>(tW->_dims[2]) != Cin) return false;
        const size_t Wo = W - kW + 1u;
        const size_t Ho = H - kH + 1u;
        if (static_cast<size_t>(tY->_dims[0]) != Wo || static_cast<size_t>(tY->_dims[1]) != Ho ||
            static_cast<size_t>(tY->_dims[2]) != Cout || static_cast<size_t>(tY->_dims[3]) != N)
            return false;
        const bool fp16 = dtype == MTLTensorDataTypeFloat16;
        const size_t elemSize = fp16 ? sizeof(uint16_t) : sizeof(float);
        const auto getBytes = [elemSize](auto t) -> uint8_t * {
            const size_t length = static_cast<size_t>([t->_backingBuffer length]);
            const size_t offset = static_cast<size_t>(t->_bufferOffset);
            if (offset > length) return nullptr;
            size_t available = (length - offset) / elemSize;
            for (size_t i = 0; i < 4u; ++i) {
                const size_t extent = static_cast<size_t>(t->_dims[i]);
                if (extent > available) return nullptr;
                available /= extent;
            }
            auto *base = static_cast<uint8_t *>([t->_backingBuffer contents]);
            return base ? base + offset : nullptr;
        };
        const uint8_t *X = getBytes(tX);
        const uint8_t *F = getBytes(tW);
        uint8_t *Y = getBytes(tY);
        if (!X || !F || !Y) return false;
        // Metal is NCHW/OIHW, DSP is HWC/OHWI. Only this subset
        // has identical byte order on all three ports.
        const auto load = [fp16](const uint8_t *base, size_t i) -> double {
            if (fp16) {
                uint16_t value;
                __builtin_memcpy(&value, base + i * sizeof(value), sizeof(value));
                return static_cast<double>(nm_v2_f16_to_f32(value));
            }
            float value;
            __builtin_memcpy(&value, base + i * sizeof(value), sizeof(value));
            return static_cast<double>(value);
        };
        const auto store = [fp16, Y](size_t i, double sum) {
            const float value = static_cast<float>(sum);
            if (fp16) {
                const uint16_t bits = nm_v2_f32_to_f16(value);
                __builtin_memcpy(Y + i * sizeof(bits), &bits, sizeof(bits));
            } else {
                __builtin_memcpy(Y + i * sizeof(value), &value, sizeof(value));
            }
        };
        for (size_t n = 0; n < N; ++n) {
            for (size_t oc = 0; oc < Cout; ++oc) {
                for (size_t oy = 0; oy < Ho; ++oy) {
                    for (size_t ox = 0; ox < Wo; ++ox) {
                        double sum = 0.0;
                        for (size_t ic = 0; ic < Cin; ++ic) {
                            for (size_t ky = 0; ky < kH; ++ky) {
                                const size_t xi = ((n * Cin + ic) * H + oy + ky) * W + ox;
                                const size_t wi = ((oc * Cin + ic) * kH + ky) * kW;
                                for (size_t kx = 0; kx < kW; ++kx)
                                    sum += load(X, xi + kx) * load(F, wi + kx);
                            }
                        }
                        store(((n * Cout + oc) * Ho + oy) * Wo + ox, sum);
                    }
                }
            }
        }
        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);
        return true;
    }

    if (pso->_opKind == NM_V2_ML_OP_MATMUL && d.tensors.size() >= 3u &&
        d.tensors[0] && d.tensors[1] && d.tensors[2]) {
        NMV2Tensor *tA = d.tensors[0];
        NMV2Tensor *tB = d.tensors[1];
        NMV2Tensor *tY = d.tensors[2];
        const uint32_t K = (uint32_t)pso->_bindings[0].dims[0];
        const uint32_t M = (uint32_t)pso->_bindings[0].dims[1];
        const uint32_t N = (uint32_t)pso->_bindings[1].dims[0];
        uint8_t *pA = (uint8_t *)[tA->_backingBuffer contents];
        uint8_t *pB = (uint8_t *)[tB->_backingBuffer contents];
        uint8_t *pY = (uint8_t *)[tY->_backingBuffer contents];
        if (!pA || !pB || !pY) return false;
        pA += tA->_bufferOffset;
        pB += tB->_bufferOffset;
        pY += tY->_bufferOffset;

        const bool isF32 = (tA->_dataType == MTLTensorDataTypeFloat32 && tY->_dataType == MTLTensorDataTypeFloat32);
        const bool isF16 = (tA->_dataType == MTLTensorDataTypeFloat16 && tY->_dataType == MTLTensorDataTypeFloat16);
        // Reference CPU fallback (when libcdsprpc.dylib is absent or HTP busy)
        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);
        if (isF32) {
            const float *fa = (const float *)pA;
            const float *fb = (const float *)pB;
            float *fy = (float *)pY;
            // Work across contiguous columns. Preserve each dot product's
            // accumulation order and avoid the old K-strided reads of B.
            for (uint32_t r = 0; r < M; ++r) {
                float *row = fy + (size_t)r * N;
                std::fill_n(row, N, 0.0f);
                for (uint32_t k = 0; k < K; ++k) {
                    const float av = fa[(size_t)r * K + k];
                    const float *rhs = fb + (size_t)k * N;
                    for (uint32_t c = 0; c < N; ++c) row[c] += av * rhs[c];
                }
            }
        } else if (isF16) {
            const uint16_t *ha = (const uint16_t *)pA;
            const uint16_t *hb = (const uint16_t *)pB;
            uint16_t *hy = (uint16_t *)pY;
            std::vector<float> rowAcc(N, 0.0f);
            for (uint32_t r = 0u; r < M; ++r) {
                std::fill_n(rowAcc.data(), N, 0.0f);
                for (uint32_t k = 0u; k < K; ++k) {
                    const float av = nm_v2_f16_to_f32(ha[(size_t)r * K + k]);
                    const uint16_t *rhs = hb + (size_t)k * N;
                    for (uint32_t c = 0u; c < N; ++c) {
                        rowAcc[c] += av * nm_v2_f16_to_f32(rhs[c]);
                    }
                }
                uint16_t *dst = hy + (size_t)r * N;
                for (uint32_t c = 0u; c < N; ++c) dst[c] = nm_v2_f32_to_f16(rowAcc[c]);
            }
        }
        return true;
    }

    // Elementwise ADD / MUL / RELU (FP16 natively on Hexagon HTP, FP32 fallback)
    if ((pso->_opKind == NM_V2_ML_OP_ADD || pso->_opKind == NM_V2_ML_OP_MUL || pso->_opKind == NM_V2_ML_OP_RELU)) {
        const bool unary = (pso->_opKind == NM_V2_ML_OP_RELU);
        if (d.tensors.size() < (unary ? 2u : 3u)) return false;
        NMV2Tensor *tX = d.tensors[0];
        NMV2Tensor *tW = unary ? nil : d.tensors[1];
        NMV2Tensor *tY = d.tensors[unary ? 1u : 2u];
        if (!tX || !tY || (!unary && !tW)) return false;
        const uint32_t count = (uint32_t)(pso->_bindings[0].dims[0] * pso->_bindings[0].dims[1]);
        uint8_t *pX = (uint8_t *)[tX->_backingBuffer contents];
        uint8_t *pW = tW ? (uint8_t *)[tW->_backingBuffer contents] : nullptr;
        uint8_t *pY = (uint8_t *)[tY->_backingBuffer contents];
        if (!pX || !pY || (!unary && !pW)) return false;
        pX += tX->_bufferOffset;
        if (pW) pW += tW->_bufferOffset;
        pY += tY->_bufferOffset;


        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);
        if (tX->_dataType == MTLTensorDataTypeFloat32) {
            const float *fx = (const float *)pX, *fw = (const float *)pW;
            float *fy = (float *)pY;
            for (uint32_t i = 0u; i < count; ++i) {
                if (pso->_opKind == NM_V2_ML_OP_ADD) fy[i] = fx[i] + fw[i];
                else if (pso->_opKind == NM_V2_ML_OP_MUL) fy[i] = fx[i] * fw[i];
                else fy[i] = fx[i] > 0.0f ? fx[i] : 0.0f;
            }
        } else if (tX->_dataType == MTLTensorDataTypeFloat16) {
            const uint16_t *hx = (const uint16_t *)pX, *hw = (const uint16_t *)pW;
            uint16_t *hy = (uint16_t *)pY;
            for (uint32_t i = 0u; i < count; ++i) {
                float vx = nm_v2_f16_to_f32(hx[i]);
                float r = (pso->_opKind == NM_V2_ML_OP_ADD) ? (vx + nm_v2_f16_to_f32(hw[i]))
                        : (pso->_opKind == NM_V2_ML_OP_MUL) ? (vx * nm_v2_f16_to_f32(hw[i]))
                        : (vx > 0.0f ? vx : 0.0f);
                hy[i] = nm_v2_f32_to_f16(r);
            }
        }
        return true;
    }
    if (pso->_opKind == NM_V2_ML_OP_SUB || pso->_opKind == NM_V2_ML_OP_DIV) {
        if (d.tensors.size() < 3u || pso->_bindings[0].dims[0] <= 0 || pso->_bindings[0].dims[1] <= 0)
            return false;
        NMV2Tensor *tX = d.tensors[0];
        NMV2Tensor *tW = d.tensors[1];
        NMV2Tensor *tY = d.tensors[2];
        if (!tX || !tW || !tY || !tX->_backingBuffer || !tW->_backingBuffer || !tY->_backingBuffer)
            return false;
        if (tX->_dataType != tW->_dataType || tX->_dataType != tY->_dataType)
            return false;
        const bool fp16 = tX->_dataType == MTLTensorDataTypeFloat16;
        if (!fp16 && tX->_dataType != MTLTensorDataTypeFloat32) return false;
        const size_t elemSz = fp16 ? sizeof(uint16_t) : sizeof(float);
        const size_t cols = static_cast<size_t>(pso->_bindings[0].dims[0]);
        const size_t rows = static_cast<size_t>(pso->_bindings[0].dims[1]);
        const size_t xLen = [tX->_backingBuffer length], wLen = [tW->_backingBuffer length], yLen = [tY->_backingBuffer length];
        if (tX->_bufferOffset > xLen || tW->_bufferOffset > wLen || tY->_bufferOffset > yLen) return false;
        if (rows > (xLen - tX->_bufferOffset) / elemSz / cols ||
            rows > (wLen - tW->_bufferOffset) / elemSz / cols ||
            rows > (yLen - tY->_bufferOffset) / elemSz / cols) return false;
        const uint8_t *pX = static_cast<const uint8_t *>([tX->_backingBuffer contents]);
        const uint8_t *pW = static_cast<const uint8_t *>([tW->_backingBuffer contents]);
        uint8_t *pY = static_cast<uint8_t *>([tY->_backingBuffer contents]);
        if (!pX || !pW || !pY) return false;
        pX += tX->_bufferOffset; pW += tW->_bufferOffset; pY += tY->_bufferOffset;
        const size_t count = cols * rows;
        const bool subtract = pso->_opKind == NM_V2_ML_OP_SUB;
        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);
        for (size_t i = 0; i < count; ++i) {
            const float a = fp16 ? nm_v2_f16_to_f32(reinterpret_cast<const uint16_t *>(pX)[i])
                                 : reinterpret_cast<const float *>(pX)[i];
            const float b = fp16 ? nm_v2_f16_to_f32(reinterpret_cast<const uint16_t *>(pW)[i])
                                 : reinterpret_cast<const float *>(pW)[i];
            const float r = subtract ? (a - b) : (a / b);
            if (fp16) reinterpret_cast<uint16_t *>(pY)[i] = nm_v2_f32_to_f16(r);
            else reinterpret_cast<float *>(pY)[i] = r;
        }
        return true;
    }
    if (pso->_opKind == NM_V2_ML_OP_SDPA) {
        if (d.tensors.size() < 4u) return false;
        NMV2Tensor *tQ = d.tensors[0], *tK = d.tensors[1], *tV = d.tensors[2], *tO = d.tensors[3];
        if (!tQ || !tK || !tV || !tO ||
            !tQ->_backingBuffer || !tK->_backingBuffer || !tV->_backingBuffer || !tO->_backingBuffer)
            return false;
        const MTLTensorDataType dt = tQ->_dataType;
        if (tK->_dataType != dt || tV->_dataType != dt || tO->_dataType != dt) return false;
        const bool fp16 = dt == MTLTensorDataTypeFloat16;
        if (!fp16 && dt != MTLTensorDataTypeFloat32) return false;
        const size_t elemSz = fp16 ? sizeof(uint16_t) : sizeof(float);
        const auto &qb = pso->_bindings[0].dims;
        const auto &kb = pso->_bindings[1].dims;
        const auto &vb = pso->_bindings[2].dims;
        const auto &ob = pso->_bindings[3].dims;
        if (qb[0] <= 0 || qb[1] <= 0 || kb[1] <= 0 || vb[0] <= 0 ||
            qb[0] != kb[0] || kb[1] != vb[1] || ob[0] != vb[0] || ob[1] != qb[1])
            return false;
        const size_t d_k = static_cast<size_t>(qb[0]);
        const size_t seq_q = static_cast<size_t>(qb[1]);
        const size_t seq_k = static_cast<size_t>(kb[1]);
        const size_t d_v = static_cast<size_t>(vb[0]);
        auto checked = [&](NMV2Tensor *t, size_t cols, size_t rows) -> uint8_t * {
            const size_t len = [t->_backingBuffer length];
            if (t->_bufferOffset > len || rows > (len - t->_bufferOffset) / elemSz / cols) return nullptr;
            uint8_t *base = static_cast<uint8_t *>([t->_backingBuffer contents]);
            return base ? (base + t->_bufferOffset) : nullptr;
        };
        const uint8_t *pQ = checked(tQ, d_k, seq_q);
        const uint8_t *pK = checked(tK, d_k, seq_k);
        const uint8_t *pV = checked(tV, d_v, seq_k);
        uint8_t *pO = checked(tO, d_v, seq_q);
        if (!pQ || !pK || !pV || !pO) return false;
        auto load = [&](const uint8_t *base, size_t i) -> double {
            return fp16 ? static_cast<double>(nm_v2_f16_to_f32(reinterpret_cast<const uint16_t *>(base)[i]))
                        : static_cast<double>(reinterpret_cast<const float *>(base)[i]);
        };
        auto store = [&](uint8_t *base, size_t i, double v) {
            if (fp16) reinterpret_cast<uint16_t *>(base)[i] = nm_v2_f32_to_f16(static_cast<float>(v));
            else reinterpret_cast<float *>(base)[i] = static_cast<float>(v);
        };
        const double scale = 1.0 / sqrt(static_cast<double>(d_k));
        std::vector<double> fallback;
        if (!d.scratch) fallback.resize(seq_k);
        double *scores = d.scratch ? (double *)d.scratch->_res.cpu_ptr : fallback.data();
        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);
        for (size_t i = 0; i < seq_q; ++i) {
            double maxScore = -INFINITY;
            for (size_t j = 0; j < seq_k; ++j) {
                double dot = 0.0;
                for (size_t dIdx = 0; dIdx < d_k; ++dIdx)
                    dot += load(pQ, i * d_k + dIdx) * load(pK, j * d_k + dIdx);
                scores[j] = dot * scale;
                if (scores[j] > maxScore) maxScore = scores[j];
            }
            double wSum = 0.0;
            for (size_t j = 0; j < seq_k; ++j) {
                scores[j] = exp(scores[j] - maxScore);
                wSum += scores[j];
            }
            for (size_t c = 0; c < d_v; ++c) {
                double acc = 0.0;
                for (size_t j = 0; j < seq_k; ++j)
                    acc += (scores[j] / wSum) * load(pV, j * d_v + c);
                store(pO, i * d_v + c, acc);
            }
        }
        return true;
    }
    if (pso->_opKind == NM_V2_ML_OP_GELU ||
        pso->_opKind == NM_V2_ML_OP_SILU ||
        pso->_opKind == NM_V2_ML_OP_TANH ||
        pso->_opKind == NM_V2_ML_OP_SIGMOID ||
        pso->_opKind == NM_V2_ML_OP_SOFTMAX ||
        pso->_opKind == NM_V2_ML_OP_LAYERNORM ||
        pso->_opKind == NM_V2_ML_OP_RMSNORM) {
        if (d.tensors.size() < 2u || pso->_bindings[0].dims[0] <= 0 || pso->_bindings[0].dims[1] <= 0)
            return false;
        NMV2Tensor *tX = d.tensors[0];
        NMV2Tensor *tY = d.tensors[1];
        const size_t cols = static_cast<size_t>(pso->_bindings[0].dims[0]);
        const size_t rows = static_cast<size_t>(pso->_bindings[0].dims[1]);
        if (!tX || !tY || !tX->_backingBuffer || !tY->_backingBuffer)
            return false;
        if (tX->_dataType != tY->_dataType)
            return false;

        const bool fp16 = tX->_dataType == MTLTensorDataTypeFloat16;
        if (!fp16 && tX->_dataType != MTLTensorDataTypeFloat32)
            return false;

        const size_t elemSize = fp16 ? sizeof(uint16_t) : sizeof(float);
        const size_t xLength = [tX->_backingBuffer length];
        const size_t yLength = [tY->_backingBuffer length];
        if (tX->_bufferOffset > xLength || tY->_bufferOffset > yLength)
            return false;
        if (rows > (xLength - tX->_bufferOffset) / elemSize / cols ||
            rows > (yLength - tY->_bufferOffset) / elemSize / cols)
            return false;

        const uint8_t *xBase =
            static_cast<const uint8_t *>([tX->_backingBuffer contents]);
        uint8_t *yBase =
            static_cast<uint8_t *>([tY->_backingBuffer contents]);
        if (!xBase || !yBase)
            return false;

        xBase += tX->_bufferOffset;
        yBase += tY->_bufferOffset;

        const auto loadX = [=](size_t i) -> float {
            if (fp16)
                return nm_v2_f16_to_f32(
                    reinterpret_cast<const uint16_t *>(xBase)[i]);
            return reinterpret_cast<const float *>(xBase)[i];
        };

        const auto storeY = [=](size_t i, float v) {
            if (fp16)
                reinterpret_cast<uint16_t *>(yBase)[i] =
                    nm_v2_f32_to_f16(v);
            else
                reinterpret_cast<float *>(yBase)[i] = v;
        };

        htp.record(pso->_opKind, NMV2HtpRuntime::CPU);

        for (size_t r = 0; r < rows; ++r) {
            const size_t base = r * cols;

            switch (pso->_opKind) {
                case NM_V2_ML_OP_GELU: {
                    for (size_t c = 0; c < cols; ++c) {
                        const float x = loadX(base + c);
                        storeY(base + c, 0.5f * x *
                            (1.0f + erff(x * 0.70710678118654752440f)));
                    }
                    break;
                }

                case NM_V2_ML_OP_SILU: {
                    for (size_t c = 0; c < cols; ++c) {
                        const float x = loadX(base + c);
                        storeY(base + c, x / (1.0f + expf(-x)));
                    }
                    break;
                }

                case NM_V2_ML_OP_TANH: {
                    for (size_t c = 0; c < cols; ++c) {
                        const float x = loadX(base + c);
                        storeY(base + c, tanhf(x));
                    }
                    break;
                }

                case NM_V2_ML_OP_SIGMOID: {
                    for (size_t c = 0; c < cols; ++c) {
                        const float x = loadX(base + c);
                        storeY(base + c, 1.0f / (1.0f + expf(-x)));
                    }
                    break;
                }

                case NM_V2_ML_OP_SOFTMAX: {
                    float maxVal = loadX(base);
                    for (size_t c = 1; c < cols; ++c) {
                        const float x = loadX(base + c);
                        if (x > maxVal)
                            maxVal = x;
                    }

                    double sum = 0.0;
                    for (size_t c = 0; c < cols; ++c)
                        sum += expf(loadX(base + c) - maxVal);

                    for (size_t c = 0; c < cols; ++c) {
                        const float e = expf(loadX(base + c) - maxVal);
                        storeY(base + c, static_cast<float>(e / sum));
                    }
                    break;
                }

                case NM_V2_ML_OP_LAYERNORM: {
                    double sum = 0.0;
                    for (size_t c = 0; c < cols; ++c)
                        sum += loadX(base + c);

                    const double mean = sum / static_cast<double>(cols);
                    double sumSq = 0.0;
                    for (size_t c = 0; c < cols; ++c) {
                        const double diff = loadX(base + c) - mean;
                        sumSq += diff * diff;
                    }

                    const float var = static_cast<float>(
                        sumSq / static_cast<double>(cols));
                    const float denom = sqrtf(var + 1e-5f);

                    for (size_t c = 0; c < cols; ++c) {
                        const float diff = static_cast<float>(
                            loadX(base + c) - mean);
                        storeY(base + c, diff / denom);
                    }
                    break;
                }

                case NM_V2_ML_OP_RMSNORM: {
                    double sumSq = 0.0;
                    for (size_t c = 0; c < cols; ++c) {
                        const double x = loadX(base + c);
                        sumSq += x * x;
                    }

                    const float meanSq = static_cast<float>(
                        sumSq / static_cast<double>(cols));
                    const float denom = sqrtf(meanSq + 1e-5f);

                    for (size_t c = 0; c < cols; ++c)
                        storeY(base + c, loadX(base + c) / denom);
                    break;
                }

                default:
                    return false;
            }
        }
        return true;
    }
    return false;
}

static bool nm_v2_mtl4_execute_ml_dispatch(const NMV2MTL4MLDispatch &d) {
    if (!nm_v2_mtl4_execute_ml_dispatch_impl(d)) return false;
    if (!d.pso || d.pso->_opKind == NM_V2_ML_OP_CHAIN || d.pso->_postOps.empty()) return true;
    if (d.tensors.size() == 0u || d.tensors.size() > kNmV2Mtl4MaxBufs) return false;
    return nm_v2_ml_apply_post_ops(d.pso->_postOps, d.tensors.back(), d.scratch);
}

// ---------------------------------------------------------------------------
// NMV2MTL4MachineLearningCommandEncoder
// ---------------------------------------------------------------------------

@class NMV2MTL4CommandBuffer;
@interface NMV2MTL4MachineLearningCommandEncoder : NMV2Object <MTL4MachineLearningCommandEncoder> {
@public
    __weak id<MTLDevice> _device;
    __weak NMV2MTL4CommandBuffer *_cb4;
    __strong NMV2MTL4MachineLearningPipelineState *_pso;
    __strong NMV2MTL4ArgumentTable *_argTable;
    NSString *_label;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device commandBuffer:(NMV2MTL4CommandBuffer *)cb4;
@end

// Forward declaration for the ordered ML segment helper (defined after NMV2MTL4CommandBuffer)
static void nm_v2_mtl4_cb_append_ml_dispatch(NMV2MTL4CommandBuffer *cb4, NMV2MTL4MLDispatch &&d, id<MTLHeap> heap);

static void nm_v2_ml_sync(NMV2MTL4CommandBuffer *cb4, id<MTLFence> fence, BOOL update);

@implementation NMV2MTL4MachineLearningCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device commandBuffer:(NMV2MTL4CommandBuffer *)cb4 {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _cb4 = cb4;
    _ended = NO;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_cb4; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)barrierAfterQueueStages:(MTLStages)afterStages beforeStages:(MTLStages)beforeStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    if (!_ended && afterStages && beforeStages) nm_v2_ml_sync(_cb4, nil, NO);
}
- (void)barrierAfterStages:(MTLStages)afterStages beforeQueueStages:(MTLStages)beforeStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    if (!_ended && afterStages && beforeStages) nm_v2_ml_sync(_cb4, nil, NO);
}
- (void)barrierAfterEncoderStages:(MTLStages)afterStages beforeEncoderStages:(MTLStages)beforeStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    (void)visibilityOptions;
    if (!_ended && afterStages && beforeStages) nm_v2_ml_sync(_cb4, nil, NO);
}
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    if (!_ended && fence && stages) nm_v2_ml_sync(_cb4, fence, YES);
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    if (!_ended && fence && stages) nm_v2_ml_sync(_cb4, fence, NO);
}

- (void)setPipelineState:(id<MTL4MachineLearningPipelineState>)pipelineState {
    if (_ended) return;
    _pso = [pipelineState isKindOfClass:[NMV2MTL4MachineLearningPipelineState class]]
        ? (NMV2MTL4MachineLearningPipelineState *)pipelineState : nil;
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable {
    if (_ended) return;
    _argTable = [argumentTable isKindOfClass:[NMV2MTL4ArgumentTable class]]
        ? (NMV2MTL4ArgumentTable *)argumentTable : nil;
}

- (void)dispatchNetworkWithIntermediatesHeap:(id<MTLHeap>)heap {
    if (_ended || !_cb4) return;
    if (!_pso || !_argTable) {
        nm_v2_mtl4_cb_append_ml_dispatch(_cb4, NMV2MTL4MLDispatch{}, nil);
        return;
    }
    NMV2MTL4MLDispatch d;
    d.pso = _pso;
    const size_t n = _pso->_bindings.size();
    d.tensors.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        const NSUInteger idx = _pso->_bindings[i].index;
        if (idx < _argTable->_bufCount && _argTable->_device == _device) {
            // setResource already resolved and retained this RID under the registry lock.
            d.tensors.push_back(_argTable->_buffers[idx].tensor);
        }
    }
    nm_v2_mtl4_cb_append_ml_dispatch(_cb4, std::move(d), heap);
}

- (void)endEncoding {
    _ended = YES;
}
@end

// Diagnostics / test helper for verifying Hexagon HTP vs CPU fallback execution
static_assert(NM_V2_ML_OP_CHAIN == 16);
extern "C" bool nm_v2_mtl4_ml_backend_counts(uint32_t kind, uint64_t out[3]) {
    if (!out || kind > NM_V2_ML_OP_CHAIN) return false;
    auto &runtime = nm_v2_mtl4_htp_runtime();
    for (int i = 0; i < 3; ++i) out[i] = runtime.counts[kind][i].load(std::memory_order_relaxed);
    return true;
}

extern "C" void nm_v2_mtl4_ml_get_stats(uint64_t *outHtpDispatches,
                                        uint64_t *outFallbackDispatches,
                                        uint32_t *outHtpArch,
                                        uint32_t *outHtpWorkers) {
    auto &htp = nm_v2_mtl4_htp_runtime();
    if (outHtpDispatches) *outHtpDispatches = htp.counts[0][NMV2HtpRuntime::HTP].load(std::memory_order_relaxed);
    if (outFallbackDispatches) *outFallbackDispatches = htp.counts[0][NMV2HtpRuntime::CPU].load(std::memory_order_relaxed);
    if (outHtpArch) *outHtpArch = 0;
    if (outHtpWorkers) *outHtpWorkers = 0;
}

extern "C" void nm_v2_mtl4_ml_get_dma_stats(uint64_t *outDmaAllocs,
                                            uint64_t *outDmaReuses) {
    auto &htp = nm_v2_mtl4_htp_runtime();
    if (outDmaAllocs) *outDmaAllocs = htp.dmaAllocs.load(std::memory_order_relaxed);
    if (outDmaReuses) *outDmaReuses = htp.dmaReuses.load(std::memory_order_relaxed);
}

extern "C" void nm_v2_mtl4_ml_get_sync_stats(uint64_t *outBarrierSyncs,
                                             uint64_t *outFenceUpdates,
                                             uint64_t *outFenceWaits,
                                             uint64_t *outSyncErrors) {
    auto &htp = nm_v2_mtl4_htp_runtime();
    if (outBarrierSyncs) *outBarrierSyncs = htp.mlBarrierSyncs.load(std::memory_order_relaxed);
    if (outFenceUpdates) *outFenceUpdates = htp.mlFenceUpdates.load(std::memory_order_relaxed);
    if (outFenceWaits) *outFenceWaits = htp.mlFenceWaits.load(std::memory_order_relaxed);
    if (outSyncErrors) *outSyncErrors = htp.mlSyncErrors.load(std::memory_order_relaxed);
}

#endif // defined(__MAC_26_0) || defined(__IPHONE_26_0)
