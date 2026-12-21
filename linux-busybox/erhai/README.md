# erhai RAM lab (OnePlus Pad 2 Pro / SM8750 / Adreno 830)

The `linux-busybox` hardware lab, ported to erhai for the A8XX pm4 bring-up. It is a
`fastboot boot` image only: nothing on the tablet's storage is mounted or written, and a reboot
returns to whatever is installed.

The platform comes from [onepluspad-2pro-macos](https://github.com/yzddmr6/onepluspad-2pro-macos)
v0.13.1. Its RAM installer image (`tools/installer-build`) already boots this tablet with
`fastboot boot`, brings up USB gadget mode and pets the Gunyah watchdog. The lab reuses from it:

* the Linux 7.4.0-rc2 kernel and DTB. drm/msm with a8xx, `DRM_MSM_GPU_STATE`, `DEV_COREDUMP`,
  `USB_CONFIGFS_{NCM,ACM}` and `GUNYAH_WATCHDOG` are all built in (a8xx GPU hangs still write
  no devcoredump, see below);
* the boot header (load addresses and the OS version ABL checks), the command line
  (`erhai.installer=1` becomes `erhai.nmlab=1`), and the AVB footer sized to boot_a;
* `bin/busybox` and `bin/reboot-bootloader` from the installer's own initramfs;
* the Adreno 830 firmware (`gen80000_{sqe,aqe,gmu}`, `sm8750/erhai/gen80000_zap.mbn`).

`manifest.json` pins every input by sha256, and `build-erhai-lab.py` refuses anything else.

## Build (on the build VM)

```sh
# static runner-tablet (rustup target add aarch64-unknown-linux-musl, once; .cargo/config.toml
# links it with aarch64-linux-gnu-gcc)
cargo build --release -p runner-tablet --target aarch64-unknown-linux-musl

python3 -I linux-busybox/erhai/build-erhai-lab.py \
    --onepluspad ~/onepluspad-2pro-macos \
    --installer-img ~/build-v0131/ram-installer/installer.img \
    --pm4-runner target/aarch64-unknown-linux-musl/release/pm4-runner \
    --out out/boot-erhai-nmlab.img
```

Use `runner-tablet`, which executes submits on the GPU. The `linux-busybox/src/pm4_runner_bringup.rs`
runner is enough for the boot checks but cannot run the harness suites.

The output is reproducible. `out/boot-erhai-nmlab.json` records its hashes.

## On the tablet

Only with the tablet owner's go-ahead, and from fastboot:

```sh
fastboot -s <serial> boot out/boot-erhai-nmlab.img
NM_LAB_HOST_MAC=02:4e:4d:4c:41:01 linux-busybox/scripts/host-usb-net.sh   # host 10.42.74.1
```

* The USB device is `1d6b:0104` with CDC-NCM and CDC-ACM functions, the same ids as the RAM
  installer, so existing VM passthrough filters pick it up.
* NMRP v1 RPC runs on `10.42.74.2:7400`; drive it with an `NM_PM4_ENABLE_A8XX=1` build of
  `nm-harness`. Its HELLO reports the live `MSM_PARAM_CHIP_ID` (0x44050001).
* A root shell is available on the ACM serial port (host `/dev/ttyACM*`) and on telnet
  `10.42.74.2:2323`. The framebuffer console shows the same log.
* Boot records are written to `/run`: `boot-selftest.json`, `drm-probe.json`, `gpu-boot.log`,
  `firmware-check.log` and `nmlab.log`.
* `nm-harness --rpc-hang` hangs the GPU on purpose (a CP_WAIT_REG_MEM that never completes).
  The kernel's hangcheck recovers it in about 4.5 s, and later submits run normally. This kernel's
  drm/msm has no GPU state snapshot for a8xx (debugfs `dri/0/gpu` opens with ENODEV), so a hang
  writes no devcoredump. The hangcheck report in dmesg is the record, and each CAPTURE_DEV_COREDUMP
  bundle under `/run/devcoredumps/` keeps a copy of dmesg.
* The tablet returns to fastboot after 30 minutes with no RPC or telnet session. To keep it up,
  `touch /run/nmlab.keepalive`, or run `echo off > /run/nmlab.idle` to disable the timer. From
  a shell, `reboot-bootloader` returns to fastboot right away.

## NativeMetal / Turnip A/B

The lab can run Mesa's Turnip on the same kernel, so NativeMetal's PM4 can be timed against it on
identical scenes. Each scene clears a BGRA8 target and issues COUNT fullscreen-triangle draws.
Every draw binds the next of three solid-colour pipelines and sets viewport, scissor and 16 B of
vertex constants. `draws` walks 64x64 cells, and `fill` covers the whole target. Both sides check
the image against the same CPU reference (FNV-1a).

GPU time is measured the same way on both sides, the way `vkCmdWriteTimestamp` does it:
`CP_REG_TO_MEM` of the 19.2 MHz always-on counter before the pass, and another one after a
`CP_WAIT_FOR_IDLE`.

Turnip comes from Alpine edge aarch64 packages, unpacked into RAM as `/opt/turnip`. Nothing in
the boot image changes. `turnip/lock.txt` pins the versions used below: Mesa 26.3.2 and Vulkan
loader 1.4.372.

NativeMetal binds each scene's pipelines in two ways (`--scene ...:sds`, both by default):

* `inline` re-emits the whole program state into the IB at every bind.
* `sds` compiles each pipeline's immutable state once into a BO and binds it as
  `CP_SET_DRAW_STATE` group 0. The macOS runtime does this for every pipeline it creates, and
  Turnip does the same with its pipeline draw states.

```sh
# build VM: fetch, stage /opt/turnip, build turnip-runner + nm-emit-bench + nm-harness (aarch64 musl)
python3 -I linux-busybox/erhai/turnip/alpine-fetch.py WORK mesa-vulkan-freedreno vulkan-loader \
    vulkan-tools -musl-dev -vulkan-loader-dev -vulkan-headers -libstdc++-dev
sh linux-busybox/erhai/turnip/stage.sh WORK        # WORK/opt-turnip.tar.gz -> tablet /opt/turnip
sh linux-busybox/erhai/turnip/build.sh WORK .      # WORK/{turnip-runner,nm-emit-bench,nm-harness}

# tablet: NativeMetal on the tablet CPU next to pm4-runner (pins the GPU clock through the runner);
# NM_BENCH_BATCH_DIR=DIR also writes each scene's frozen batch to DIR/<scene>.nmbatch
/tmp/nm-harness --rpc-bench 127.0.0.1:7400 --freq 734000000
# Turnip on the same scenes (TU_DEBUG=sysmem|gmem forces the mode)
TU_DEBUG=sysmem /opt/turnip/run.sh /opt/turnip/bin/turnip-runner --bench-ab draws 1024 1024 3000 --linear
# the emitter alone over the dumped batches (its ib_fnv1a must equal the harness's)
/opt/turnip/bin/nm-emit-bench --iters 50 DIR/*.nmbatch
```

Run `nm-harness` on the tablet. Driven from the build VM (`--rpc-bench 10.42.74.2:7400`), two lab
effects distort its timings:

* drm/msm runtime-suspends the GPU 66 ms after its last job (`autosuspend_delay_ms`). Resuming
  it adds about 7 ms to the next submit's fence wait. Turnip shows the same cost with
  `--gap-us 100000`: the wait goes from 150 µs to 7.1 ms.
* The USB NCM link has a round-trip time of about 45 ms. One `--rpc-bench` iteration is three
  RPCs, about 138 ms, so the GPU suspends between submits. `echo on >
  /sys/class/devfreq/3d00000.gpu/device/power/control` prevents that. Restore `auto` afterwards,
  together with `simple_ondemand` and the 160 MHz–1.1 GHz limits.

Over loopback an iteration takes about 250 µs, and a submit's GPU time still depends on how long
the GPU idled before it. That is why `turnip-runner --gap-us` exists: compare small scenes at the
same spacing. `NM_RUNNER_SUBMIT_TIMING=1` makes `pm4-runner` log the submit / wait / retire split
of every SUBMIT_IB.

### Results (2026-12-21, GPU pinned at 734 MHz)

NativeMetal ran on the tablet (`nm-harness` over loopback, runtime PM on `auto`) with both linear
and `:ubwc` targets (`b4da76b`; `:ubwc` scenes decompress via A2D `UBWC_4 -> LINEAR` after timing to
hash the pixels). "Turnip best" is Turnip's fastest mode with an optimal (UBWC) image. Every run
matched the CPU reference with zero GPU faults.

GPU time in µs, the median of 15 submits. Turnip's draws x1 is shown at a 250 µs gap, NativeMetal's
spacing, with back to back in brackets:

| scene | NM inline linear (sys / gmem) | NM sds linear (sys / gmem) | NM sds UBWC (sys / gmem) | Turnip linear (sys / gmem) | Turnip best |
|---|---:|---:|---:|---:|---:|
| draws 256x256 x1 | 16.8 / 17.3 | 16.9 / 18.1 | **11.7 / 13.0** | 17.5 / 23.2 (10.1 / 14.7) | 13.6 (6.7) |
| draws 1024x1024 x3000 | 2286 / 3000 | 2733 / 2239 | **2199 / 2163** | 4103 / 3509 | 3430 |
| fill 2048x2048 x32 | 13770 / 4261 | 13732 / 4264 | **3953 / 3952** | 13397 / 4232 | 3911 |

CPU time in µs on the tablet CPU (median). The kernel has no cpufreq driver, so both sides run
at the boot clocks.

* **NM freeze path** (initial `--rpc-bench` path): fresh `CommandPlan` + `freeze_to_batch` +
  `nm-emit-bench` (copying IBs out).
* **NM runtime path (`--cpu-bench`, `b4da76b`)**: what the macOS runtime actually runs — pooled
  `CommandPlan::reset_for_reuse`, `prepare_inprocess_in_place_with_scratch` (with wire pipeline
  dedup), `serialize_inprocess_into`, and `nm_pm4_a740_emit_batch_inprocess_borrowed` (with
  `RUNTIME_EMIT_FLAGS`, 8-slot raw-PM4 SDS dynamic cache, zero-copy validate, and 1-viewport /
  no-zero-fill constant fast paths).
* Turnip's figure is its whole `vkBeginCommandBuffer`…`vkEndCommandBuffer` record (excluding
  metal2vulkan translation).

| scene (sds) | NM freeze path (plan + emit) | NM runtime path (`b4da76b`, sys / gmem) | Turnip record (sys / gmem) |
|---|---:|---:|---:|
| draws 256x256 x1 | ~74 / ~84 | **8.3 / 16.3** | 5.9 / 7.4 |
| draws 1024x1024 x3000 | ~35,000 / ~37,000 | **1646 / 2807** (`272 rec + 266 prep + 52 ser + 1056 emit` sys) | 4976 / 4968 |
| fill 2048x2048 x32 | ~465 / ~470 | **33.4** (linear) / **36.2** (UBWC) | 48 / 50 |

* On the GPU, NativeMetal with UBWC beats or matches Turnip across all three scenes:
  * **Draw-heavy (`draws 1024x1024 x3000`)**: **2.16–2.20 ms** vs Turnip's best **3.43 ms** (**1.56–1.59× faster**).
  * **Single draw (`draws 256x256 x1`)**: **11.7 µs** (sysmem UBWC) / **13.0 µs** (GMEM UBWC) vs Turnip best **13.6 µs** at the same 250 µs spacing.
  * **Fill-bound (`fill 2048x2048 x32`)**: **3.95 ms** with UBWC (3.47× faster than 13.73 ms linear sysmem, beating 4.26 ms linear GMEM) vs Turnip's best **3.91 ms** (within 1%).
* On the CPU, the runtime path + `df00055`/`b4da76b` optimizations flipped a 7× deficit on the old
  freeze path into a clear lead: **1.65 ms (sysmem) / 2.81 ms (GMEM)** for 3000 draws vs Turnip's
  **4.97 ms** Vulkan record (**1.77–3.02× faster** before even counting metal2vulkan translation).
* `pm4-runner` allocates a fresh GEM BO for every IB of every submit and receives the IB over the
  RPC socket. For 3000 draws its submit + wait takes 5.2 ms inline and 3.1–3.6 ms sds. Moving the
  IB over loopback adds about 38 ms (3.7 MB) and 12 ms (1.2 MB) to each iteration. These are lab
  costs and say nothing about the macOS path.
