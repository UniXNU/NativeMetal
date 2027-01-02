// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

struct P9Case {
    unsigned kind, inputs;
    NSString *name;
    // All matrix ports are 128x128. Convolution uses a single 3x3 filter.
    static constexpr int n = 128;
    std::vector<__fp16> data[4];
    id<MTL4MachineLearningPipelineState> pipeline;
    id<MTL4ArgumentTable> table;
    id<MTLTensor> tensors[4];
    MTLTensorExtents *origin, *shape, *stride;

    bool init(id<MTLDevice> dev, unsigned op, NSString *token) {
        kind = op;
        name = token;
        inputs = op == 14 ? 3 : (op <= 3 || op == 15) ? 2 : 1;
        NSError *error = nil;
        NSString *program = [NSString stringWithFormat:
            @"MLIR20.0.0git f16 mps builtin module func %@ return %@ mps.output0 output main",
            token, op == 14 ? @"mps.arg0 query mps.arg1 key mps.arg2 value" :
            inputs == 1 ? @"mps.arg0 inputA" : @"mps.arg0 inputA mps.arg1 inputB"];
        auto fm = NSFileManager.defaultManager;
        auto root = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
        auto package = [root stringByAppendingPathComponent:@"library.mpsgraphpackage"];
        if (![fm createDirectoryAtPath:package withIntermediateDirectories:YES attributes:nil error:&error]) return false;
        id<MTLLibrary> lib;
        @try {
            NSDictionary *manifest = @{@"mtlpackage":@{@"version":@{@"major":@1, @"minor":@0, @"patch":@0},
                @"pkgtype":@"MLLibrary", @"content":@{@"mpspkgname":@"library.mpsgraphpackage"}}};
            auto json = [NSJSONSerialization dataWithJSONObject:manifest options:0 error:&error];
            if (![json writeToFile:[root stringByAppendingPathComponent:@"manifest.json"] atomically:YES]) return false;
            NSDictionary *plist = @{@"Package Version":@{@"6.0.10":@{@"Original":@"model.mpsgraph"}}};
            if (![plist writeToFile:[package stringByAppendingPathComponent:@"manifest.plist"] atomically:YES]) return false;
            if (![program writeToFile:[package stringByAppendingPathComponent:@"model.mpsgraph"]
                           atomically:YES encoding:NSUTF8StringEncoding error:&error]) return false;
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:root isDirectory:YES] error:&error];
        } @finally {
            [fm removeItemAtPath:root error:NULL];
        }
        if (!lib) return false;
        auto fn = [MTL4LibraryFunctionDescriptor new];
        fn.library = lib;
        fn.name = @"main";
        auto pd = [MTL4MachineLearningPipelineDescriptor new];
        pd.machineLearningFunctionDescriptor = fn;
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = inputs+1;
        table = [dev newArgumentTableWithDescriptor:ad error:&error];
        if (!table) return false;
        for (unsigned i=0; i<=inputs; ++i) {
            NSInteger width = op != 15 || !i ? n : i == 1 ? 3 : n-2;
            NSInteger dims[] = {width,width,1,1}, zeros[4]{}, steps[] = {1,width,width*width,width*width};
            auto ext = [&](NSInteger *v) {
                return [[MTLTensorExtents alloc] initWithRank:op == 15 ? 4 : 2 values:v];
            };
            shape = ext(dims);
            stride = ext(steps);
            origin = ext(zeros);
            if (i<inputs) [pd setInputDimensions:shape atBufferIndex:i];
            auto td = [MTLTensorDescriptor new];
            td.dimensions = shape;
            td.dataType = MTLTensorDataTypeFloat16;
            td.resourceOptions = MTLResourceStorageModeShared;
            td.usage = MTLTensorUsageMachineLearning;
            tensors[i] = [dev newTensorWithDescriptor:td error:&error];
            if (!tensors[i]) return false;
            data[i].resize(width*width);
            for (int j=0; j<width*width; ++j)
                data[i][j] = i == inputs ? NAN : (int((j*17+j/13+i*11)%47)-23)/32.f;
            [tensors[i] replaceSliceOrigin:origin sliceDimensions:shape withBytes:data[i].data() strides:stride];
            [table setResource:tensors[i].gpuResourceID atBufferIndex:i];
        }
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&error];
        pipeline = [compiler newMachineLearningPipelineStateWithDescriptor:pd error:&error];
        if (!pipeline) NSLog(@"%@ %@", name, error);
        return pipeline && pipeline.reflection.bindings.count == inputs+1;
    }

    id<MTL4CommandBuffer> encode(id<MTLDevice> dev) {
        auto cb = [dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:[dev newCommandAllocator]];
        auto enc = [cb machineLearningCommandEncoder];
        [enc setPipelineState:pipeline];
        [enc setArgumentTable:table];
        id<MTLHeap> heap = nil;
        [enc dispatchNetworkWithIntermediatesHeap:heap];
        [enc endEncoding];
        return cb;
    }

    std::vector<__fp16> read() {
        auto out = data[inputs];
        [tensors[inputs] getBytes:out.data() strides:stride fromSliceOrigin:origin sliceDimensions:shape];
        return out;
    }

    std::vector<double> reference() const {
        auto &a=data[0], &b=data[1], &v=data[2];
        std::vector<double> y(data[inputs].size());
        int width = kind == 15 ? n-2 : n;
        for (int r=0; r<width; ++r) {
            double sum=0, sq=0, denom=0, scores[n]{};
            for (int j=0; j<n; ++j) {
                double x=a[r*n+j];
                sum+=x;
                sq+=x*x;
                if (kind == 14) {
                    for (int k=0; k<n; ++k) scores[j]+=double(a[r*n+k])*b[j*n+k];
                    scores[j]=exp(scores[j]/sqrt(double(n)));
                } else scores[j]=exp(x);
                denom+=scores[j];
            }
            double mean=sum/n;
            for (int c=0; c<width; ++c) {
                int i=r*width+c;
                double x=a[i], z=0;
                switch (kind) {
                    case 1: for (int k=0;k<n;++k) z+=double(a[r*n+k])*b[k*n+c]; break;
                    case 2: z=x+b[i]; break;
                    case 3: z=x*b[i]; break;
                    case 4: z=std::max(0.,x); break;
                    case 5: z=x*erfc(-x/sqrt(2.))/2; break;
                    case 6: z=x/(1+exp(-x)); break;
                    case 8: z=scores[c]/denom; break;
                    case 9: z=(x-mean)/sqrt(sq/n-mean*mean+1e-5); break;
                    case 10: z=x/sqrt(sq/n+1e-5); break;
                    case 14: for (int k=0;k<n;++k) z+=scores[k]*v[k*n+c]/denom; break;
                    case 15: for (int k=0;k<9;++k) z+=double(a[(r+k/3)*n+c+k%3])*b[k]; break;
                    default: z=NAN;
                }
                y[i]=z;
            }
        }
        return y;
    }
};

static inline NSDictionary<NSNumber *,NSString *> *p9Ops() {
    return @{@1:@"matmul", @2:@"add", @3:@"mul", @4:@"relu", @5:@"gelu", @6:@"silu",
             @8:@"softmax", @9:@"layer_norm", @10:@"rms_norm", @14:@"sdpa", @15:@"conv2d"};
}
