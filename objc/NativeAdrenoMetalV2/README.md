# `objc/NativeAdrenoMetalV2` — Thin macOS arm64e Metal Frontend

Thin Objective-C++ `IOGPUMetalDevice` subclass bundle for macOS 27 (`arm64e`) with:
- Arena-buffered per-encoder `CommandPlan` batching (zero per-draw Rust FFI).
- Completion-driven `ResourceLease` / `FenceToken` retirement via `metal-plan` + `backend-xnu-adreno`.
- General `RustPacBoundary.c` (`nmb_pac_call_x0..x29` + `pthread`/`atexit`/`dyld`/`unwind` PAC wrappers) + `rust-pac-rewrite.py`, with **zero** `m2v` or Vulkan/Turnip runtime linkage.
