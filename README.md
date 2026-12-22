# NativeMetal

Mainline native **Metal -> Adreno 740/750/830** GPU driver for UniXNU on macOS 27 and iOS/iPadOS 27, with zero `metal2vulkan`, Vulkan/Turnip, or `libLLVM` dependency.

- **Pipeline**: `objc/NativeAdrenoMetalV2` -> `cpp/air-to-nir` (direct AIR 2.9 -> NIR -> IR3 + atomic v3 disk cache) -> `rust/metal-plan` -> `cpp/pm4-a740` (Gen7 A740/A750 + Gen8 A830 emitters/descriptors/UBWC) -> `rust/backend-xnu-adreno` -> `UniXNU/Adreno740` (`Sm8750Gpu` Direct ABI on SM8750).
- **Adreno 740/750 (Gen7)**: Hybrid 16 KiB/4 KiB CPU + 4 KiB GPU IOVA (2 MiB / 64 KiB aligned), Method 21 `SubmitManifestFlex`, UBWC 4.0 direct/companion DPU scanout, 120 Hz async WindowServer/backboardd pacing, and `tools/rust_arm64e_pac.cpp` for arm64e builds.
- **Adreno 830 (Gen8 / SM8750)**: Dedicated A830 PM4/descriptor/GMEM backend with 12 MiB GMEM binning, UBWC 5.0 offscreen textures (`HBB=16`, `macrotile_mode=1`), and in-place DPU 12.0 UBWC 5.0 direct scanout with runtime Linear fallback (`Sm8750Gpu` capability query + `Sm8750Dpu` per-flip switching).

Build and interface details: [documentation](https://unixnu.com/drivers/native-metal). Component sources and dependencies: [catalog](https://unixnu.com/reference/components).
