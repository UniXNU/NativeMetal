# `cpp/compiler-shim` — Thin Mesa Shader Compiler C ABI Shim

Wraps Mesa `AIR -> SPIR-V -> NIR -> IR3` behind a thin opaque C ABI (`nm_compiler_*`) returning raw IR3 bytecode + reflection metadata to Rust (`metal-plan`).

Zero Turnip/Vulkan runtime linkage; cache keys, concurrent publication, and timeouts are owned by Rust.
