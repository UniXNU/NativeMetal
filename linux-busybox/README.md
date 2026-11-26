# `linux-busybox`: Minimal Linux Hardware Lab for `sheng` (SM8550 / Adreno 740)

Minimal BusyBox initramfs + mainline Linux 7.3.4 (`ianchb/sm8550-mainline`) `fastboot boot` image for Xiaomi Pad 6S Pro (`sheng`, `chip_id = 0x43050a01`), implementing Blueprint **Contracts 5 & 6** and speaking the frozen `schema/rpc_protocol.schema` (ABI v1.0).

## Transport & Protocol Alignment (`schema/rpc_protocol.schema`)
- **Primary USB Gadget**: `CDC-ECM` (with `CDC-NCM` and `RNDIS` fallback chain via `configfs`), static IP **`10.42.74.2/24`** (host **`10.42.74.1/24`**), MTU `1500`.
- **Rescue Channels**: `CDC-ACM` USB serial console (`/dev/ttyGS0` <-> host `/dev/ttyACM0`) in the same composite gadget, plus framebuffer console on `/dev/tty0`.
- **Binary RPC Server**: `/bin/pm4-runner` listens on **`10.42.74.2:7400`** (`NM_RPC_DEFAULT_TCP_PORT`), speaking `NmRpcFrameHeader` (32 B, magic `0x4e4d5250`, v1, IEEE CRC32), enforcing Contract 5 quotas, disconnect BO cleanup, and fault/hang `poisoned` isolation (`CAPTURE_DEV_COREDUMP` persisted before GPU context reset & `address_space_generation` increment).

## Key Hardware & Isolation Guarantees
- **Mainline Kernel (`7.3.4-sm8550`)**: All required subsystems built-in (`=y`): `DRM_MSM`, `DRM_MSM_GPU_STATE`, `SM_GPUCC_8550`, `ARM_SMMU`, `PM_DEVFREQ`, `DEVFREQ_GOV_USERSPACE`, `DEV_COREDUMP`, `DEBUG_FS`, `QCOM_SCM`, `QCOM_MDT_LOADER`, `USB_GADGET`, `USB_DWC3_QCOM`, `USB_CONFIGFS_{ECM,NCM,RNDIS,ACM}`, `DRM_PANEL_NOVATEK_NT36532E`, `FRAMEBUFFER_CONSOLE`.
- **DTB USB Peripheral Patch (`repack-bootimg.py`)**: Stock `sm8550-xiaomi-sheng.dtb` sets `usb-role-switch` on `/soc@0/usb@a600000` (which relies on `pmic-glink` -> ADSP `CONFIG_QCOM_Q6V5_PAS=m`). Patching out `usb-role-switch` and setting `dr_mode = "peripheral"` + `maximum-speed = "high-speed"` guarantees orientation-independent 480 Mbps USB Gadget bringup without loading ADSP.
- **`sheng`-Signed A740 Firmware (`manifest.json`)**:
  - `/lib/firmware/qcom/a740_sqe.fw` (`6d380466...`)
  - `/lib/firmware/qcom/gmu_gen70200.bin` (`1a2a419c...`)
  - `/lib/firmware/qcom/sm8550/sheng/a740_zap.mbn` (`4fd56fef...`, `sheng`-signed TZ zap matching DTB `&gpu_zap_shader`)
- **Strict Process & Library Isolation**:
  - `/bin/pm4-runner`: Pure static `aarch64-unknown-linux-musl` binary (0 `INTERP`, 0 `NEEDED`).
  - `/opt/turnip/`: Self-contained upstream Mesa Turnip (`libvulkan_freedreno.so` 26.3.1, Vulkan 1.4.363) + `ld-musl-aarch64.so.1` + minimal 25-lib closure + `turnip-runner` + `vulkaninfo`. Zero Vulkan/Mesa/DRM `.so` files in `/lib` or `/usr/lib`. Executed strictly as an isolated child process via `/opt/turnip/run-turnip.sh`.

## Build, Offline Test & Hardware Boot
```bash
# Build boot-sheng-busybox.img + run qemu-aarch64 smoke checks
./build-initramfs.sh

# Run full offline Contract 5 & 6 test suite (firmware negative cases, devcoredump, binary RPC, hang/poison/reset)
./test-offline.sh

# Non-destructive RAM boot on sheng in Fastboot
fastboot -s 29d9c0be boot out/boot-sheng-busybox.img

# Bring up host USB Ethernet interface (10.42.74.1/24 -> 10.42.74.2)
./scripts/host-usb-net.sh
```
