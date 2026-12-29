// CMCapture gives its intermediate buffers Apple's compressed pixel formats ('|xv0', '-8f0' and others) on
// chips from A15 on. Only Apple GPUs read and write those, and CoreVideo has no description for them on this
// device, so the pools of the video stabilizer and of the photo pipeline fail with -6680. CMCapture asks one
// function whether the chip supports them; for older chips it answers no and every buffer stays uncompressed.
// The GPU driver knows the answer for this GPU, so it sets that one flag in cameracaptured.
//
// The flag has no symbol. -previewMaxLossyCompressionLevel calls the function, which is a dispatch_once
// followed by a load of the flag; the address comes from these instructions and nothing is written unless
// every one of them matches (iOS 27.0.1 24A446: 0x1b045bf64 and 0x1b0457840).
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

inline uint8_t *flagAddress(const uint32_t *code) {
    // pacibsp, then the second bl of the method
    if (code[0] != 0xd503237fu || !branchTarget(code + 4)) return nullptr;
    const uint32_t *fn = branchTarget(code + 8);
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

// Returns 1 when the flag was cleared or already clear, 0 outside of cameracaptured, a negative step number otherwise.
inline int disable() {
    if (strcmp(getprogname(), "cameracaptured") != 0) return 0;
    unsigned count = 0;
    const char **names = objc_copyClassNamesForImage("/System/Library/PrivateFrameworks/CMCapture.framework/CMCapture", &count);
    if (!names) return -1;
    const SEL level = sel_registerName("previewMaxLossyCompressionLevel");
    const SEL movie = sel_registerName("movieFileMaxLossyCompressionLevelForPixelFormat:");
    Method method = nullptr;
    for (unsigned i = 0; i < count && !method; ++i) {
        Class cls = objc_getClass(names[i]);
        if (cls && class_getInstanceMethod(cls, movie)) method = class_getInstanceMethod(cls, level);
    }
    free(names);
    if (!method) return -2;
    IMP imp = method_getImplementation(method);
    uint8_t *flag = flagAddress(reinterpret_cast<const uint32_t *>(ptrauth_strip(reinterpret_cast<void *>(imp), ptrauth_key_function_pointer)));
    if (!flag) return -3;
    // The method reads only the chip flags, not its receiver. This runs the dispatch_once first.
    (void)reinterpret_cast<int (*)(id, SEL)>(imp)(nil, level);
    if (*flag > 1u) return -4;
    *flag = 0u;
    return 1;
}

} // namespace nm_v2_camera_compression
