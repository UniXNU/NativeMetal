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

<p align="center"><a href="README.md">English</a> | 简体中文</p>

# NativeMetal

在 Adreno GPU 上运行 Metal。iOS 与 macOS 的主屏幕、应用、游戏和浏览器通过本驱动使用芯片的 GPU 绘图。

本仓库属于 [UniXNU](https://github.com/UniXNU/UniXNU)。要为设备构建系统，请从那里开始。

## 硬件

| 芯片 | 系统 | 设备 |
| --- | --- | --- |
| Adreno 740（SM8550） | iOS 27.0.1 | fuxi（小米 13） |
| Adreno 740（SM8550） | macOS 27.3 | sheng（小米平板 6S Pro） |

源码另含 Adreno 750 的设置。

## 功能

- 渲染、计算与复制，直接使用应用和系统中由 Apple 预编译的着色器。
- GPU 系列 Common 1 至 3 与 Metal 3，macOS 上另有 Mac 1 与 2。
- 压缩格式（UBWC）的渲染目标，显示控制器无需复制即可读取。
- BC、ETC2 与 ASTC 纹理，多重采样，参数缓冲区，二进制归档。
- 着色器编译结果的磁盘缓存，构建时可将预先生成的缓存放入镜像。

## 工作方式

| 步骤 | 部分 |
| --- | --- |
| 应用的 Metal 调用转为命令列表 | `objc/NativeAdrenoMetalV2` |
| 着色器转为机器码：从 Apple 的 AIR 到 Mesa 的 NIR 与 IR3 | `cpp/air-to-nir` |
| 命令列表转为 GPU 数据包 | `rust/metal-plan`、`cpp/pm4-a740` |
| 数据包交给内核驱动 [Adreno740](https://github.com/UniXNU/Adreno740) | `rust/backend-xnu-adreno` |

驱动是一个 bundle，即 `NativeAdrenoMetal.bundle`，由每个使用 Metal 的进程加载。

## 在构建中使用

```xml
<project name="NativeMetal" path="external/drivers/NativeMetal" remote="unixnu" revision="<commit>" />
```

在 `products.toml` 的 `package` 与 `package.runtime` 表中：

```toml
gpu_backend = "native"
```

`m package` 使用 UniXNU 的 `scripts/build-native-metal-plugin.py` 编译该 bundle 并放入镜像。构建需要 Rust、Meson 与 Ninja，并会下载 Mesa。

## 选项

用于定位错误的进程环境变量：

| 名称 | 设为 `1` 的作用 |
| --- | --- |
| `NATIVE_METAL_DISABLE_DISK_CACHE` | 不使用磁盘着色器缓存 |
| `NATIVE_METAL_DISABLE_UBWC` | 不使用压缩渲染目标 |
| `NATIVE_METAL_DISABLE_LRZ` | 不使用低分辨率提前深度测试 |
| `NATIVE_METAL_LOG_ALL_SUBMITS` | 每次提交输出一行日志 |
| `NATIVE_METAL_PROFILE_CTRS` | 为每次提交记录 GPU 计数器 |

## 源码

| 目录 | 内容 |
| --- | --- |
| `objc/`、`cpp/`、`rust/` | 上表中的各部分 |
| `schema/` | 三种语言共用的数据布局 |
| `manifests/` | Mesa 的提交号，以及测试用的命令流记录 |
| `linux-busybox/` | 在设备上运行相同数据包的小型 Linux 系统，用于对照 |
| `tools/` | 测试运行脚本与测量程序 |

## 检查

```sh
python3 tools/verify_schemas.py
python3 tools/verify_mesa_pin.py
python3 tools/run_cpp_tests.py
cargo test --workspace
```

`python3 tools/run_objc_tests.py` 在 macOS 上运行 Metal 部分的测试。

## 限制

- 不支持光线追踪、函数指针与 tile 着色器，驱动会如实告知应用。
- 经过测试的 GPU 为 Adreno 740。其他代次需要各自的寄存器与编译器设置。

## 许可证

BSD-2-Clause-Patent。来自 Mesa 的代码保留其原许可证，见各文件。
