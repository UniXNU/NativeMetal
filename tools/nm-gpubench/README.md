# nm-gpubench

Native ObjC++ Metal benchmark with Obs5Bench-style scenarios, for comparing GPU stacks (NativeMetal vs m2v) on the tablet with the same binary. It is rebuilt from a written description of the scenarios, not from the Obs5Bench source, so the numbers are comparable with each other but not with published Obs5Bench results.

Shaders are compiled once at startup (`newLibraryWithSource:`, safe math mode). Every pipeline, depth state, texture and buffer is created before the first timed loop. A timed iteration is one command buffer: create, encode, commit, `waitUntilCompleted`. Correctness readback happens outside the timed region.

## Build and run

```sh
tools/nm-gpubench/build.sh                  # arm64e (tablet), ad-hoc signed, 4 KiB pages
ARCH=arm64 tools/nm-gpubench/build.sh       # plain arm64
tools/nm-gpubench/out/nm-gpubench [--iters N] [--warmup N] [--only a,b] [--json out.json] [--bundle PATH]
NM_GPU_TIMESTAMPS=1 tools/nm-gpubench/out/nm-gpubench --json nm.json   # NativeMetal real GPU timestamps
```

`--bundle PATH` runs on the device of the Metal plugin bundle at `PATH` instead of the system's default device.
The program loads the bundle into its own process, finds the `IOAccelerator` service and passes its port to the
bundle's principal class (`-initWithAcceleratorPort:`), which is what Metal's discovery does with an installed plugin.
The system's plugin stays the one every other process uses, so one binary can compare NativeMetal with the installed
stack without touching the system volume. For NativeAdrenoMetal it sets `NATIVE_ADRENO_METAL_FORCE_PUBLISH=1`, because
the plugin publishes no device from outside a GPU bundles directory otherwise.

```sh
nm-gpubench --json m2v.json                                               # installed stack (e.g. metal2vulkan + Turnip)
nm-gpubench --bundle ~/nmtest/NativeAdrenoMetal.bundle --json nm.json     # NativeMetal, same process setup
```

Defaults: `--iters 60`, `--warmup 5`. Run it where the process can open a Metal device: inside some sandboxes `MTLCreateSystemDefaultDevice` returns nil. Exit status: 0 all checks pass, 1 a check failed or errored, 2 usage error, 3 no Metal device.

## Scenarios

| name | timed | what it does | correctness |
|---|---|---|---|
| `pass_fusion_plain_1k` | yes | 1024×1024 BGRA8 private target; 4 render passes in one command buffer (Clear+Store, then Load+Store ×3); each pass draws one full-screen triangle with fixed-function blend `dst = 0.5·dst + 0.5·c_k` | every pixel against the CPU value, tolerance 2/255 |
| `fetch_blend_heavy` | yes | 1280×720 BGRA8 private target pre-filled with a gradient/checker pattern; one Load+Store pass, 64 full-screen draws; the fragment shader reads `[[color(0)]]` and writes a per-draw, per-channel affine map mod 256 of it (`v·mul_i + add_i`, odd `mul_i`) | re-seed, one extra iteration, all pixels against the CPU result, tolerance 3/255 (also reports exact mismatches) |
| `blur_chain_offscreen` | yes | two 3048×2032 RGBA8 private textures ping-pong; 7 passes per command buffer of a separable box blur, alternating H/V, radius 1,1,2,2,3,3,4, nearest + clamp-to-edge | re-seed, one chain; a 64×64 interior crop and the 64×64 bottom-right corner crop against a CPU chain on crop + 18 px margin, tolerance 3/255 |
| `pass_fusion_matrix` | no | 64×64 BGRA8; 8 combos of depth (Depth32Float, cleared to 1.0, LessEqual) × separate command buffers × linear (buffer-backed, shared) target; pass 1 Clear+Store, pass 2 Load+Store, with the render area limited to 31×29 at the origin by `renderTargetWidth/Height` and a 31×29 viewport and scissor | inside: blended colour (tolerance 2). Pixels beyond the 32×32 tile halo: the sentinel exactly. Halo pixels: the sentinel or the clear colour exactly |
| `optc_boundary_sentinel` | no | 61×57 linear BGRA8 target in a buffer with padded rows (≥40 B per row), 256 B (aligned) before and 256 B after, all filled with canary bytes; a full pass, then scissored odd strips at the right and bottom edges, a 2×2 corner, a viewport touching the right and bottom edges, and an 11×11 blit into the bottom-right corner | canary bytes untouched (`corrupted/total`); image pixels against the CPU value, tolerance 2 |
| `optc_rt_sentinel` | no | same layout; clear-only pass, full blend, framebuffer-fetch passes, and opaque writes to the top row and the last column | same |
| `fetch_blend_order` | no | 512×512 BGRA8; one pass, ONE draw of 256 large overlapping right triangles, programmable blend `out = fb·0.5 + c_tri·0.5` with a flat per-triangle colour | all pixels against the triangles applied in submission order, tolerance 2; 5 repetitions, worst one reported |

Notes on the references:

- Blend constants sit half-way between 8-bit codes (`(k+0.5)/255`). That keeps every rounding away from a tie, so the CPU reference is exact; Apple GPUs give `max_abs_err 0` everywhere.
- In `fetch_blend_order`, vertices are on integer (pixel-corner) coordinates and exactly one leg of each right triangle has odd length, so no edge passes through a pixel centre. Coverage therefore does not depend on a tie-breaking rule. The CPU reference aborts if it ever meets a pixel centre on an edge.
- In `pass_fusion_matrix`, Apple GPUs apply Clear and Store to the whole 32×32 tile the render area touches, so the 125 pixels between 31×29 and 32×32 end up with the clear colour. Metal does not promise pixel-exact load and store for `renderTargetWidth/Height`. The halo therefore allows the sentinel or the clear colour (the count is reported as `halo_clear`), and any other value is wrong.
- For linear targets (`pass_fusion_matrix` linear combos, `optc_*`), the program reads the backing `MTLBuffer` directly instead of blitting.

## Output

stderr carries a header (device, OS, the `NM_GPU_TIMESTAMPS` value echoed as is), a timing table (gpu and wall p50/p95/p99, encode p50, how many samples have `gpu_ms > 0`), and a PASS/FAIL line per scenario.

stdout, or the `--json` path, carries one JSON document:

```
{ tool, schema_version, device{name, has_unified_memory, min_linear_texture_alignment_bgra8},
  os, env{NM_GPU_TIMESTAMPS}, config{iters, warmup, only, percentiles}, all_pass,
  scenarios: [ { name, description, timed,
                 n, gpu_ms{n,p50,p95,p99,mean,min,max}, wall_ms{...}, encode_ms{...},   # timed only
                 gpu_ms_positive_fraction, gpu_ms_null_samples,
                 samples{gpu_ms[], wall_ms[], encode_ms[]},
                 pass, error, correctness{...scenario specific...} } ] }
```

Timing per iteration:

- `encode_ms`: from command buffer creation to just before `commit`.
- `wall_ms`: from `commit` until `waitUntilCompleted` returns, measured with `mach_absolute_time`.
- `gpu_ms`: `(GPUEndTime - GPUStartTime) * 1000`. It is `null` when either timestamp is 0.

Percentiles are nearest-rank over all samples. With fewer than 100 samples, p99 is the maximum.
