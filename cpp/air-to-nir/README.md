# `cpp/air-to-nir` — Zero-`m2v` Apple AIR → Mesa NIR → Adreno 740 IR3 Compiler

Self-contained C++20 compiler frontend and Adreno 740 (`chip_id=0x43050a01`) IR3 backend for `NativeMetal` (`sheng`, macOS 27.3 `26C5035r`).

## Hard Architectural Guarantees

- **Zero `metal2vulkan` / `m2v` / Turnip / Vulkan runtime dependency** — links only against Mesa's pinned compiler static archives (`85fda3b36405bcaea8bffc64aa4f2651dc90770d`: `libnir.a`, `libfreedreno_ir3.a`, `libir3encode.a`, `libir3decode.a`, `libisaspec.a`, `libcompiler.a`, `libfreedreno_common.a`, `libmesa_util*.a`, `libblake3.a`) and system `libz`/`libc++`/`libSystem`.
- **Zero `libLLVM` dependency** — macOS VM ships only `x86_64` `libLLVM` (no `arm64e` slice). `bitcode_reader.cpp` implements a self-contained C++20 LLVM Bitstream/Bitcode reader tailored to Apple AIR 2.4–2.9 (`MODULE_CODE_VERSION=2`, `STRTAB_BLOCK=23`, 100% typed pointers `TYPE_CODE_POINTER=8`, FP16 `half`, full metadata graphs).
- **Native FP16 Preservation (Milestone 0B)** — preserves IEEE FP16 (`half` → 16-bit NIR SSA, `air.fma.*f16`/`llvm.fmuladd.*f16` → 16-bit `nir_fmad`) so Mesa's A740 `ir3` backend emits hardware `mad.f16` on merged `hr*` half registers with zero FP32 promotion (`mad.f16=16, mad.f32=0` verified via `ir3-disasm -c 43050a01`).
- **Contract 7 Honesty** — never silently drops unsupported `air.*` intrinsics, unsupported stages/arguments (e.g. Apple TBDR imageblocks `arg 0 (block)`), missing required function constants, or unresolved external/visible linked functions. Every failure returns a structured `NmAirStatus` code plus explicit `error_detail_utf8`.

## Pipeline Architecture

```
MTLB / FAT32 (.metallib)
  └─ mtlb_parser.cpp       : Direct MTLB + FAT32 (0xcafebabe) slice selection, FIPS 180-4 SHA-256 verification, 0x0b17c0de wrapper unwrap
  └─ bitcode_reader.cpp    : Self-contained zero-libLLVM LLVM bitcode parser (types, globals, constants, functions, CFG, metadata)
  └─ air_metadata.cpp      : !air.vertex / !air.fragment / !air.kernel / !air.visible / !air.function_constants / !air.sampler_states /
                             !air.indirect_buffer + !air.struct_type_info / !air.visible_function_table / air.render_target / interp metadata
  └─ air_to_nir.cpp        : Apple AIR → Mesa NIR frontend:
                             - air.static_init constructor execution + compile-time FC shadow constant folding & DAG dead-branch pruning
                             - Native FP16 ALU + nir_fmad (→ A740 mad.f16)
                             - Acyclic DAG depth-1 flat-if emitter (collapses 754-block QuartzCore & RenderBox uber-shaders cleanly)
                             - Cyclic CFG nir_loop + balanced binary-tree PC dispatch + per-block live PHI/spill sets
                             - Pointer PHIs, cross-BB aggregate/pointer spilling, guarded PtrKind::Selected pointer selects
                             - Buffers (SSBO/UBO/threadgroup/Argument Buffers), textures (1D/2D/2DMS/3D/Cube/Array/FB-fetch,
                               texel offset, min_lod_clamp, gather component, explicit grad, sample_compare), atomics, barriers,
                               derivatives, discard, full WebGL/WebGPU subgroup & quad ops (simd_prefix_*_sum/product,
                               simd_shuffle*, simd_broadcast*, simd_all/any/ballot/is_first, quad_*),
                               MTLLinkedFunctions (*.MTL_VISIBLE_FN_REF) & MTLVisibleFunctionTable cross-module inlining & dispatch
  └─ ir3_pipeline.cpp      : Mesa NIR canonicalization + ir3_finalize_nir + ir3_shader_from_nir + ir3_shader_get_variant(0x43050a01)
                             (opts.storage_16bit=true matching A740 Turnip FMT6_16_UINT SSBO descriptors)
                             + full A740 hardware reflection (cs_wgid_constid=r48.x, sampler_prefetch[], consts_ubo_idx,
                               ir3_shader_branchstack_hw, imm_words, SP_REG_PROG_ID_0..3, SP_PS_CNTL_1 sysval_regs_count,
                               fs_mrt_regid[0..7], fs_varmask[0..3], inline constexpr sampler decoding, nm_air_link_vs_fs)
  └─ air_to_nir_cabi.cpp   : Pure C ABI v2 (`include/air_to_nir/air_to_nir_cabi.h`) + `nm_air_link_vs_fs()`
                             + `NmAirLinkedFunction` / `NmAirVisibleFunctionTable` + opt-in `NM_AIR_FLAG_FS_DESC_SET_1`
  └─ air_cache.cpp         : Atomic POSIX Binary Pipeline Cache v2 (`include/air_to_nir/air_cache_cabi.h`):
                             canonical SHA-256 keys (chip_id + compiler rev + AIR bitcode SHA-256 + semantic flags
                             + sorted FCs/linked funcs/VFTs/sibling MTLB functions), sharded `<dir>/<h01>/<h23>/<sha256>.nmir3`,
                             128B LE header + full SHA-256(header[0..96) || payload) authentication,
                             temp + fsync/F_FULLFSYNC + atomic rename
```

## Deterministic A740 Bindless Descriptor Slot Map (`desc_set = 0`, or `desc_set = 1` for FS with `NM_AIR_FLAG_FS_DESC_SET_1`)

| Descriptor Slot Range | Metal Resource |
| --- | --- |
| `0 .. 31` | Direct `[[buffer(0..31)]]` (`device` SSBO / `constant` UBO / argument-buffer POD UBO) |
| `32 .. 159` | Direct `[[texture(0..127)]]` |
| `160 .. 175` | Direct `[[sampler(0..15)]]` |
| `176 .. 191` | Inline `constexpr sampler` states (`!air.sampler_states`) |
| `192 .. 199` | Framebuffer fetch `[[color(0..7)]]` inputs (`NM_AIR_BIND_FRAMEBUFFER_FETCH`) |
| `256 + B*32 + F` | Argument buffer `[[buffer(B)]]` resource field `[[id(F)]]` (device/constant buffer, texture, sampler, VFT) |

## macOS 27.3 `26C5035r` Corpus Audit & Phase 4 Precompile Coverage

- **Static corpus (`02_shaders/static_metallibs/`)**: 308 unique blobs → 269/269 `MTLB` slices parsed (`0` errors; 243 direct + 26 FAT32 AIR slices alongside AGX Mach-O) → **45,832 functions** (43,900 bitcode, 1,932 symbol-only).
- **Phase 4 Full-OS Offline Precompile (`tools/precompile_corpus.py`, all 308 unique blobs, `0` crashes, `0` exceptions)**:
  - **267 valid MTLB blobs completed** (`40` non-MTLB archives, `1` per-blob timeout on giant `GESS/mlx.metallib`):
  - **15,638 entry shaders** (`15,375` visible helpers, `1,932` symbol-only) → **`11,353` PASS (`72.6%`)** / `4,285` strict Contract-7 rejections (`patchCoord` tessellation, LLVM `bfloat16` type code 23, raytracing `acceleration_structure`, MPS required function constants > 63, Apple TBDR `imageblock`, unbound VFTs).
  - **`86.22 MiB` Adreno 740 IR3 emitted** (`4,798` native FP16 shaders, `882` subgroup shaders, `3,646` inline-sampler shaders).
  - **Atomic Pipeline Cache v2 (`fc=0` real runtime keys)**: compiles first with `func_constant_count=0` so cached keys match real `NativeAdrenoMetalV2` runtime calls (retries with synthetic zero FCs only on `NM_AIR_ERR_MISSING_REQUIRED_FC` without polluting the cache, reporting `pass_fc0` vs `pass_synthetic_fc` separately). Across the 5 core desktop frameworks (`SkyLight`, `QuartzCore`, `RenderBox`, `CoreImage`, `MediaCoreUI`): **531 / 531 (`100.0%`) warm runtime `fc=0` cache hits**, `0` stores, `0` `.tmp` orphans (`344` unique deduplicated `.nmir3` v2 entries).
- **Core Desktop, Dynamic Intercept & Browser/ANGLE/Dawn Frameworks (ASan + UBSan + `ir3-disasm -c 43050a01`, `0` crashes, `0` UB)**:
  - `SkyLight` (`SkyLightShaders.air64.metallib`): **33 / 33 (`100.0%`)**
  - `MediaCoreUI` (`default.metallib`): **12 / 12 (`100.0%`)**
  - `SpriteKit` (`default.metallib`): **19 / 19 (`100.0%`)** (via `VARYING_SLOT_PNTC` point-sprite lowering)
  - `CoreImage` (`default.metallib`): **60 / 60 (`100.0%`)**
  - `VideoToolbox` (`default.metallib`, `WallpaperAerialsExtension`): **5 / 5 (`100.0%`)** non-ProRes-RAW shaders (incl. `air.pack.unorm.rgb10a2.v4f16`, up to `3.31 MiB` IR3; remaining `7` strictly require ProRes FC `index=241`)
  - `RenderBox` + `IconRendering` (`com.apple.dock.extra` / `NotificationCenter`): **74 / 74 (`100.0%`)** standard + VFT-gated shaders + verified cross-module `MTLLinkedFunctions` linking (`custom_effect_fragment` + `clampToEdges_v1`, `primitive_custom_fragment` + `glassHighlight_v1`)
  - `QuartzCore` (`WindowServer` / `TextEdit` / `Terminal`): **194 / 194 (`100.0%`)** of non-imageblock shaders including `downsample_blur_vert_lph`, `downsample_8_frag_lph`, `narrow_blur_15_frag_lph`, `buffer_image_blit_*`, 754-block `fixed_frag_lph_cph` & `fixed_vert_lph_spc` (`46` honestly rejected as Apple TBDR `imageblock` tile shaders)
  - **Browser / ANGLE-Metal / Dawn-Metal (`--browser-metallib`)**: verified `texture2d_array`, `depth2d`/`depth2d_array`/`depth2d_ms` (`sample`/`sample_compare`/`gather_compare`/`read`/`get_*`), `texturecube_array`/`depthcube_array`, `texture_buffer` (`getbuf`/`isam`/`stib.b.typed.1d`), dynamic `workgroup_size_variable` (`IR3_DP_CS(local_group_size_x..z)` `c2.xyz`) + exact non-uniform `[[threads_per_grid]]` (`IR3_DP_CS(base_group_x..z)` `c1.xyz != 0 ? c1.xyz : c0.xyz * c2.xyz`), `[[sample_id]]`, `[[sample_mask]]` in/out (`air.sample_mask_in` + `FRAG_RESULT_SAMPLE_MASK`), dense `[[depth(any)]]` (`FRAG_RESULT_DEPTH`), and `[[render_target_array_index]]`/`[[viewport_array_index]]` VS+FS (`VARYING_SLOT_LAYER`/`VARYING_SLOT_VIEWPORT`).

## Critical Mesa ABI Note (`HAVE_FUNC_ATTRIBUTE_PACKED`)

Mesa `85fda3b36405` release builds of `libnir.a` compile with `-DHAVE_FUNC_ATTRIBUTE_PACKED -DNDEBUG`. Any C/C++ translation unit including `compiler/nir/nir.h` **must** define `HAVE_FUNC_ATTRIBUTE_PACKED=1` before including Mesa headers (enforced in `src/air_to_nir_internal.hpp` via `static_assert(sizeof(nir_instr_type) == 1)`), otherwise `ENUM_PACKED` expands empty and `sizeof(nir_instr_type)` silently mismatches (`4` vs `1`), corrupting NIR structs at runtime.

## Build & Verification

### 1. Linux Host (ASan/UBSan + Live `ir3-disasm -c 43050a01` + Atomic Cache Tests)
```bash
python3 cpp/air-to-nir/tools/run_air_tests.py \
  --mesa-src /tmp/mesa-host-85fda3b36405/src \
  --mesa-build /tmp/mesa-host-85fda3b36405/build \
  --boundary-metallib <path/to/boundary.metallib> \
  --suite-metallib <path/to/tier1_suite.metallib> \
  --stage2-metallib <path/to/stage2_probe.metallib> \
  --wgpu-metallib <path/to/wgpu_probe.metallib>
```

### 2. macOS Build VM (`arm64e-apple-macos27.0` + Real `MH_BUNDLE` Link & `otool -L`/`nm -u` Hygiene)
```bash
python3 cpp/air-to-nir/tools/check_arm64e_vm.py
```

### 3. Phase 4 Offline Corpus Precompiler & Atomic Cache Builder
```bash
python3 cpp/air-to-nir/tools/precompile_corpus.py \
  --cache-dir <output_cache_dir> \
  --report-json <output_report.json>
```
