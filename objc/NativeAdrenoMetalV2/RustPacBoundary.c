// SPDX-License-Identifier: BSD-2-Clause-Patent
// Zero-Vulkan arm64e PAC boundary between NativeMetal Rust core and macOS 27.3 ObjC++ / system libs.
// Matches PATCH/gpu-debug/NATIVE_METAL_V2_LINK_CONTRACT.md Section 4.
#include <ptrauth.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unwind.h>
#include <mach-o/dyld.h>

// NOTE: Rust objects are compiled for `aarch64-apple-darwin` (unsigned function pointers),
// while macOS 27.3 arm64e ObjC++/libsystem expects `IA` key discriminator 0 signed pointers.
// Using `ptrauth_auth_and_resign` on unsigned Rust pointers would fault immediately, so
// strip-then-sign is required at this explicit non-PAC -> PAC boundary.
#define NMB_STRIP(f) ptrauth_strip((void *)(f), ptrauth_key_function_pointer)
#define NMB_SIGN(f) ptrauth_sign_unauthenticated(NMB_STRIP(f), ptrauth_key_function_pointer, 0)

// ---- Rust -> C: indirect branch stripping trampolines (used by scripts/rust-pac-rewrite.py) ----
// D2-P0.1: Copy into AAPCS64 intra-procedure scratch register x16 (IP0) before `xpaci` so we
// NEVER mutate callee-saved x19..x29 (or any caller-retained signed pointer register) in place!
#define NMB_CALL(n)                                                                           \
    __attribute__((naked, used, visibility("default"))) void nmb_pac_call_x##n(void) {        \
        __asm__ volatile("mov x16, x" #n "\n\txpaci x16\n\tbr x16");                          \
    }
#define NMB_CALL_X16                                                                          \
    __attribute__((naked, used, visibility("default"))) void nmb_pac_call_x16(void) {         \
        __asm__ volatile("xpaci x16\n\tbr x16");                                              \
    }
NMB_CALL(0)  NMB_CALL(1)  NMB_CALL(2)  NMB_CALL(3)  NMB_CALL(4)  NMB_CALL(5)  NMB_CALL(6)  NMB_CALL(7)  NMB_CALL(8)  NMB_CALL(9)
NMB_CALL(10) NMB_CALL(11) NMB_CALL(12) NMB_CALL(13) NMB_CALL(14) NMB_CALL(15) NMB_CALL_X16 NMB_CALL(17) NMB_CALL(18) NMB_CALL(19)
NMB_CALL(20) NMB_CALL(21) NMB_CALL(22) NMB_CALL(23) NMB_CALL(24) NMB_CALL(25) NMB_CALL(26) NMB_CALL(27) NMB_CALL(28) NMB_CALL(29)

// ---- Explicit helper for ObjC++ -> Rust completion / retirement callbacks (Contract 4) ----
void *nmb_pac_sign_fn(void *fn) {
    return fn ? NMB_SIGN(fn) : NULL;
}

// ---- C -> Rust: standard C runtime imports renamed via llvm-objcopy ----
int nmb_pac_pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *start, void *arg) {
    return pthread_create(thread, attr, (void *(*)(void *))NMB_SIGN(start), arg);
}
void nmb_pac_tlv_atexit(void *destructor, void *object) {
    _tlv_atexit((void (*)(void *))NMB_SIGN(destructor), object);
}
int nmb_pac_atexit(void *function) {
    return atexit((void (*)(void))NMB_SIGN(function));
}
extern int __cxa_atexit(void (*function)(void *), void *argument, void *shared_object);
int nmb_pac_cxa_atexit(void *function, void *argument, void *shared_object) {
    return __cxa_atexit((void (*)(void *))NMB_SIGN(function), argument, shared_object);
}
void nmb_pac_dyld_register_func_for_add_image(void *function) {
    _dyld_register_func_for_add_image((void (*)(const struct mach_header *, intptr_t))NMB_SIGN(function));
}
_Unwind_Reason_Code nmb_pac_Unwind_Backtrace(void *trace, void *context) {
    return _Unwind_Backtrace((_Unwind_Trace_Fn)NMB_SIGN(trace), context);
}
void *nmb_pac_dlsym(void *handle, const char *name) {
    // Defense-in-depth: refuse any Vulkan/Turnip loader lookup in NativeAdrenoMetalV2.
    if (name && (!strcmp(name, "vkGetInstanceProcAddr") || !strcmp(name, "vk_icdGetInstanceProcAddr"))) {
        return NULL;
    }
    return dlsym(handle, name);
}
