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

```sh
# build VM: fetch, stage /opt/turnip, build turnip-runner + nm-emit-bench (aarch64 musl)
python3 -I linux-busybox/erhai/turnip/alpine-fetch.py WORK mesa-vulkan-freedreno vulkan-loader \
    vulkan-tools -musl-dev -vulkan-loader-dev -vulkan-headers -libstdc++-dev
sh linux-busybox/erhai/turnip/stage.sh WORK        # WORK/opt-turnip.tar.gz -> tablet /opt/turnip
sh linux-busybox/erhai/turnip/build.sh WORK .      # WORK/turnip-runner, WORK/nm-emit-bench

# NativeMetal: pins the GPU clock (userspace governor) and runs every scene in sysmem and gmem.
# NM_BENCH_BATCH_DIR=DIR also writes each scene's frozen batch to DIR/<scene>.nmbatch.
nm-harness --rpc-bench 10.42.74.2:7400 --freq 734000000
# tablet: Turnip on the same scenes (TU_DEBUG=sysmem|gmem forces the mode), then the emitter on
# the tablet CPU over the dumped batches (its ib_fnv1a must equal the harness's)
TU_DEBUG=sysmem /opt/turnip/run.sh /opt/turnip/bin/turnip-runner --bench-ab draws 1024 1024 3000 --linear
/opt/turnip/bin/nm-emit-bench --iters 50 DIR/*.nmbatch
```

Two lab effects distort submit timings unless they are handled.

* drm/msm runtime-suspends the GPU 66 ms after its last job (`autosuspend_delay_ms`). Resuming
  it adds about 7 ms to the next submit's fence wait. Turnip shows the same cost with
  `--gap-us 100000`: the wait goes from 150 µs to 7.1 ms.
* The USB NCM link through the build VM has a round-trip time of about 45 ms. One
  `--rpc-bench` iteration is three RPCs, about 138 ms, so the GPU suspends between every pair of
  NativeMetal submits.

  To avoid this, run
  `echo on > /sys/class/devfreq/3d00000.gpu/device/power/control` before benching. Restore
  `auto` afterwards, together with `simple_ondemand` and the 160 MHz–1.1 GHz limits.
  `NM_RUNNER_SUBMIT_TIMING=1` makes `pm4-runner` log the submit / wait / retire split of every
  SUBMIT_IB.

### Results (2026-12-21, GPU pinned at 734 MHz, NativeMetal with `power/control=on`)

NativeMetal renders to a linear target; A8XX UBWC is not ported yet. "Turnip best" is
the fastest mode with an optimal (UBWC) image. Every run matched the CPU reference.

GPU time in µs (median of 15):

| scene | NM sysmem | NM gmem | Turnip sysmem linear | Turnip gmem linear | Turnip best |
|---|---:|---:|---:|---:|---:|
| draws 256x256 x1 | 24.8 | 28.4 | 10.1 | 14.9 | 6.7 |
| draws 1024x1024 x3000 | 2133 | 2992 | 4103 | 3509 | 3430 |
| fill 2048x2048 x32 | 13889 | 4266 | 13397 | 4232 | 3911 |

CPU time in µs on the tablet (median). For NativeMetal this is PM4 emit only. Turnip's figure
is the whole `vkBeginCommandBuffer`…`vkEndCommandBuffer` record. The kernel has no cpufreq
driver, so both run at the boot clocks.

| scene | NM emit sysmem / gmem | Turnip record sysmem / gmem | NM IB dwords (sysmem) |
|---|---:|---:|---:|
| draws 256x256 x1 | 17.0 / 23.7 | 5.9 / 7.4 | 1004 |
| draws 1024x1024 x3000 | 15046 / 17165 | 4976 / 4968 | 924696 |
| fill 2048x2048 x32 | 163 / 176 | 48 / 50 | 9622 |

* Draw-heavy work runs faster on the GPU with NativeMetal. Its sysmem pass takes 2.13 ms against
  Turnip's best of 3.43 ms.
* Fill-bound work is even on a linear target. Turnip pulls ahead only with UBWC, which NativeMetal
  does not have on A830 yet.
* A single draw costs about 8 µs more per submit. Turnip needs 17 µs once its submits are spaced
  out the way the RPC loop spaces NativeMetal's.
* On the CPU, emit costs 3x Turnip's whole record: 308 dwords per draw, because every pipeline bind
  re-emits the full program state inline. Turnip binds prebuilt `CP_SET_DRAW_STATE` groups
  instead.
* The plan build, measured on the build VM, adds about as much again.
* `pm4-runner` allocates a fresh GEM BO for every IB of every submit. Its submit and retire times
  (1.7 ms and 0.4 ms for the 3.7 MB draws IB) are lab costs and say nothing about the macOS path.
