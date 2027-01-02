<p align="center">
  <a href="https://github.com/UniXNU/UniXNU">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/UniXNU/UniXNU/main/assets/logo-dark.svg">
      <img alt="UniXNU" src="https://raw.githubusercontent.com/UniXNU/UniXNU/main/assets/logo-light.svg" width="160">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://unixnu.com"><img alt="Documentation" src="https://img.shields.io/badge/docs-unixnu.com-2A5BD7?logo=readthedocs&logoColor=white"></a>
  <a href="https://t.me/unixnu"><img alt="Telegram" src="https://img.shields.io/badge/Telegram-@unixnu-26A5E4?logo=telegram&logoColor=white"></a>
  <a href="https://discord.gg/n6qdhfYPnP"><img alt="Discord" src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white"></a>
  <a href="https://github.com/UniXNU/UniXNU"><img alt="Start here" src="https://img.shields.io/badge/start%20here-UniXNU%2FUniXNU-111111?logo=github&logoColor=white"></a>
</p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

# NativeMetal

Runs Metal on Adreno GPUs. The home screen, apps, games and browsers of iOS and macOS draw on the GPU of the chip through this driver.

Part of [UniXNU](https://github.com/UniXNU/UniXNU). To build a system for a device, start there.

## Hardware

| Chip | System | Device |
| --- | --- | --- |
| Adreno 740 (SM8550) | iOS 27.0.1 | fuxi (Xiaomi 13) |
| Adreno 740 (SM8550) | macOS 27.3 | sheng (Xiaomi Pad 6S Pro) |

The sources also have settings for the Adreno 750.

## What works

- Rendering, compute and copies, with the shaders that Apple compiled into apps and into the system.
- GPU families Common 1 to 3 and Metal 3, and on macOS Mac 1 and 2.
- Render targets in compressed form (UBWC), which the display controller reads without a copy.
- BC, ETC2 and ASTC textures, multisampling, argument buffers, binary archives.
- A disk cache of compiled shaders. A build can put a prepared cache into the image.

## How it works

| Step | Part |
| --- | --- |
| Metal calls of an app become a list of commands | `objc/NativeAdrenoMetalV2` |
| A shader becomes machine code: Apple's AIR, then NIR and IR3 of Mesa | `cpp/air-to-nir` |
| The list becomes GPU packets | `rust/metal-plan`, `cpp/pm4-a740` |
| The packets go to the kernel driver [Adreno740](https://github.com/UniXNU/Adreno740) | `rust/backend-xnu-adreno` |

The driver is one bundle, `NativeAdrenoMetal.bundle`, that every process with Metal loads.

## Use in a build

```xml
<project name="NativeMetal" path="external/drivers/NativeMetal" remote="unixnu" revision="<commit>" />
```

In the tables `package` and `package.runtime` of `products.toml`:

```toml
gpu_backend = "native"
```

`m package` builds the bundle with `scripts/build-native-metal-plugin.py` of UniXNU and packs it into the image. The build needs Rust, Meson and Ninja, and downloads Mesa.

## Options

Environment variables of a process, for finding errors:

| Name | Effect of `1` |
| --- | --- |
| `NATIVE_METAL_DISABLE_DISK_CACHE` | No shader cache on disk |
| `NATIVE_METAL_DISABLE_UBWC` | No compressed render targets |
| `NATIVE_METAL_DISABLE_LRZ` | No early depth test at low resolution |
| `NATIVE_METAL_LOG_ALL_SUBMITS` | A log line for each submission |
| `NATIVE_METAL_PROFILE_CTRS` | GPU counters for each submission |

## Source

| Directory | Contents |
| --- | --- |
| `objc/`, `cpp/`, `rust/` | The parts in the table above |
| `schema/` | Data layouts that the three languages share |
| `manifests/` | The Mesa commit and the recorded command streams of the tests |
| `linux-busybox/` | A small Linux system that runs the same packets on the device, for comparison |
| `tools/` | Test runners and measuring programs |

## Checks

```sh
python3 tools/verify_schemas.py
python3 tools/verify_mesa_pin.py
python3 tools/run_cpp_tests.py
cargo test --workspace
```

`python3 tools/run_objc_tests.py` runs the tests of the Metal part on macOS.

## Limits

- No ray tracing, function pointers or tile shaders. The driver reports this to apps.
- The Adreno 740 is the tested GPU. Other generations need their own registers and compiler settings.

## License

BSD-2-Clause-Patent. Code from Mesa keeps its own license, named in each file.
