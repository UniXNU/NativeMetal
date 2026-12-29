// CMCapture gives its intermediate buffers Apple's compressed pixel formats ('|xv0', '-8f0' and others). Only
// Apple GPUs read and write those, and CoreVideo has no description for them on this device, so the pools of the
// video stabilizer and of the photo pipeline fail with -6680. CMCapture asks two functions whether the chip
// supports them: one for the lossy level (chips from A15 on) and one for universal compression (from A14 on).
// For older chips both answer no and every buffer stays uncompressed. The GPU driver knows the answer for this
// GPU, so it sets the two flags in the processes that run the capture pipelines.
//
// The flags have no symbols. Two methods call the functions, each of which is a dispatch_once followed by a load
// of its flag; the addresses come from these instructions and nothing is written unless every one of them matches
// (iOS 27.0.1 24A446: 0x1b045bf64 calls 0x1b0457840, 0x1b04cd5a8 calls 0x1b047f648).
#pragma once

#include <cstdint>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <ptrauth.h>
#include <stdlib.h>
#include <string.h>

namespace nm_v2_camera_compression {

inline const uint32_t *branchTarget(const uint32_t *pc) {
    if ((*pc & 0xfc000000u) != 0x94000000u) return nullptr; // bl
    return pc + (static_cast<int32_t>(*pc << 6) >> 6);
}

// The flag that the function called at code[call] returns.
inline uint8_t *flagAddress(const uint32_t *code, unsigned call) {
    if (code[0] != 0xd503237fu) return nullptr; // pacibsp
    const uint32_t *fn = branchTarget(code + call);
    if (!fn) return nullptr;
    const bool match = (fn[0] & 0x9f00001fu) == 0x90000008u    // adrp x8, <once>
                    && (fn[1] & 0xffc003ffu) == 0xf9400108u    // ldr x8, [x8, #once]
                    && fn[2] == 0xb100051fu                    // cmn x8, #1
                    && (fn[3] & 0xff00001fu) == 0x54000001u    // b.ne
                    && (fn[4] & 0x9f00001fu) == 0x90000008u    // adrp x8, <flag>
                    && (fn[5] & 0xffc003ffu) == 0x39400100u    // ldrb w0, [x8, #flag]
                    && fn[6] == 0xd65f03c0u;                   // ret
    if (!match) return nullptr;
    const int64_t pages = (static_cast<int64_t>(static_cast<int32_t>(fn[4] << 8) >> 13) << 2) | ((fn[4] >> 29) & 3u);
    const uintptr_t page = (reinterpret_cast<uintptr_t>(fn + 4) & ~uintptr_t(0xfff)) + static_cast<uintptr_t>(pages << 12);
    return reinterpret_cast<uint8_t *>(page + ((fn[5] >> 10) & 0xfffu));
}

inline const uint32_t *codeOf(Method method) {
    return reinterpret_cast<const uint32_t *>(
        ptrauth_strip(reinterpret_cast<void *>(method_getImplementation(method)), ptrauth_key_function_pointer));
}

// Returns 1 when the flags are clear, 0 in other processes, a negative step number otherwise.
inline int disable() {
    if (strcmp(getprogname(), "cameracaptured") != 0 && strcmp(getprogname(), "deferredmediad") != 0) return 0;
    unsigned count = 0;
    const char **names = objc_copyClassNamesForImage("/System/Library/PrivateFrameworks/CMCapture.framework/CMCapture", &count);
    if (!names) return -1;
    const SEL level = sel_registerName("previewMaxLossyCompressionLevel");
    const SEL movie = sel_registerName("movieFileMaxLossyCompressionLevelForPixelFormat:");
    const SEL direction = sel_registerName("allowedBufferCompressionDirectionForExecutionTarget:");
    Method levelMethod = nullptr, directionMethod = nullptr;
    for (unsigned i = 0; i < count && !(levelMethod && directionMethod); ++i) {
        Class cls = objc_getClass(names[i]);
        if (!cls) continue;
        if (!levelMethod && class_getInstanceMethod(cls, movie)) levelMethod = class_getInstanceMethod(cls, level);
        if (!directionMethod) directionMethod = class_getInstanceMethod(cls, direction) ?: class_getClassMethod(cls, direction);
    }
    free(names);
    if (!levelMethod || !directionMethod) return -2;
    uint8_t *lossy = flagAddress(codeOf(levelMethod), 8);
    uint8_t *universal = flagAddress(codeOf(directionMethod), 11);
    if (!lossy || !universal) return -3;
    // This method reads only the chip flags, not its receiver. It runs the dispatch_once that sets both.
    (void)reinterpret_cast<int (*)(id, SEL)>(method_getImplementation(levelMethod))(nil, level);
    if (*lossy > 1u || *universal > 1u) return -4;
    *lossy = 0u;
    *universal = 0u;
    return 1;
}

} // namespace nm_v2_camera_compression
