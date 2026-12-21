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
