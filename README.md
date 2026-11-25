# NativeMetal (`sheng` — Adreno 740 Native Metal Driver)

Standalone native `Metal -> Adreno 740` driver for `sheng` (Xiaomi Pad 6S Pro, SM8550, `chip_id = 0x43050a01`, `3048x2032@120Hz`) with **zero** `metal2vulkan` (`m2v`) or Vulkan/Turnip runtime dependency.

## Repository Layout

- `schema/`: Authoritative cross-language contracts (`command_batch.schema`, `resource_contract.schema`, `fence_contract.schema`, `rpc_protocol.schema`) and generated/verified C/C++ + Rust ABI headers.
- `manifests/`: Reproducible hardware/capture/toolchain manifests (`rd_170_manifest.json`, `xnu_mesa_audit.json`, `mesa_pin.json`).
- `rust/metal-plan/`: Pure platform-agnostic Metal execution planner, resource/residency/aliasing/fence/retirement state machine (zero Linux/XNU/Mesa/ObjC/C++ dependencies).
- `rust/backend-linux-msm/`: Linux `/dev/dri/renderD128` (`drm/msm`) backend + `devfreq`/OPP/thermal/perf-counter reader.
- `rust/backend-xnu-adreno/`: macOS/XNU `NativeAdrenoABI v2` (`AGXAccelerator` `0x4147` tunnel) + `GopFramebuffer` (`NativeGOPWire`) backend.
- `rust/runner-tablet/`: Static `musl` BusyBox tablet executor (`pm4-runner`).
- `rust/harness-host/`: Automated host harness driving Tier 1/2/3 regression and 3-way baselines.
- `cpp/pm4-a740/`: C++ Adreno 740 PM4 emitter directly including pinned upstream Mesa XML headers (`85fda3b36405bcaea8bffc64aa4f2651dc90770d`) + bounds-checked auto-segmenting `IbWriter`.
- `cpp/compiler-shim/`: Thin C ABI shim wrapping Mesa `AIR -> SPIR-V -> NIR -> IR3` shader compilation.
- `objc/NativeAdrenoMetalV2/`: Thin macOS `arm64e` Objective-C++ Metal frontend bundle + `RustPacBoundary.c` (zero Vulkan/m2v).
- `tools/`: Offline manifest generators, schema/ABI checkers, and verification helpers.
- `linux-busybox/`: Owned by `@linux-lab` (BusyBox initramfs, `/init`, firmware verification, USB gadget, isolated `/opt/turnip`).

## Core Invariants

1. Zero `m2v` or Turnip runtime dependency in any `NativeMetal` runtime crate, library, or bundle.
2. Zero raw pointers across Rust <-> C++ or Host <-> Tablet boundaries; all tables use checked relative offsets and generation-tagged GPU addresses/fences.
3. Honest Contract 7 accounting: `unsupported`, `missing`, `not_tested`, `requires_fixture`, `fault`, and `hang` are never reported as `pass`.
