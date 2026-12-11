#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Reproducible builder for sheng (Xiaomi Pad 6S Pro / SM8550 / Adreno 740)
# BusyBox initramfs + mainline Linux 7.3.4 boot image (Contract 5 & Contract 6).
#
# Usage:
#   ./build-initramfs.sh [--cache-dir DIR] [--pm4-runner PATH] [--usb-mode ecm|ncm|rndis]
#
# Output (gitignored):
#   out/initramfs.cpio.gz
#   out/sm8550-xiaomi-sheng-patched.dtb
#   out/boot-sheng-busybox.img
#   out/build-verification.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE_DIR="${CACHE_DIR:-$SCRIPT_DIR/cache}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/out}"
WORK_DIR="${WORK_DIR:-$SCRIPT_DIR/work}"
CLANG_BIN="${CLANG_BIN:-/home/rinnrei/Project/23-Temp/toolchains/clang-r614150/bin/clang}"
EXTERNAL_PM4_RUNNER="${EXTERNAL_PM4_RUNNER:-}"
USB_MODE="${USB_MODE:-ecm}"
USB_SPEED="${USB_SPEED:-high-speed}"
TABLET_IP_CIDR="${TABLET_IP_CIDR:-10.42.74.2/24}"
RPC_PORT="${RPC_PORT:-7400}"

while [ $# -gt 0 ]; do
    case "$1" in
        --pm4-runner) EXTERNAL_PM4_RUNNER="$2"; shift 2 ;;
        --cache-dir)  CACHE_DIR="$2"; shift 2 ;;
        --out-dir)    OUT_DIR="$2"; shift 2 ;;
        --usb-mode)   USB_MODE="$2"; shift 2 ;;
        --usb-speed)  USB_SPEED="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$CACHE_DIR"/{kernel,firmware/qcom/sm8550/sheng,apks} "$OUT_DIR"
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR"/{rootfs,bin}

echo "=== [1/6] Fetch & SHA256-verify pinned upstream assets ==="
python3 - "$SCRIPT_DIR/manifest.json" "$CACHE_DIR" <<'PYEOF'
import hashlib, json, sys, urllib.request
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
cache = Path(sys.argv[2])

def ensure_file(dest: Path, url: str, expected_sha: str, expected_bytes: int):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"  downloading {dest.name} ...")
        data = urllib.request.urlopen(url, timeout=60).read()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    data = dest.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if expected_bytes and len(data) != expected_bytes:
        raise SystemExit(f"Size mismatch for {dest}: got {len(data)}, expected {expected_bytes}")
    if expected_sha and sha != expected_sha:
        raise SystemExit(f"SHA256 mismatch for {dest}: got {sha}, expected {expected_sha}")
    print(f"  OK {dest.name} ({len(data)} B, sha256={sha[:12]}...)")

k = manifest["kernel"]
ensure_file(cache / "kernel" / k["bootimg_filename"], k["bootimg_url"], k["bootimg_sha256"], k["bootimg_bytes"])

for rel_path, meta in manifest["firmware"]["files"].items():
    ensure_file(cache / "firmware" / rel_path, meta["url"], meta["sha256"], meta["bytes"])

for name, meta in sorted(manifest["alpine"]["packages"].items()):
    fn = f"{name}-{meta['version']}.apk"
    ensure_file(cache / "apks" / fn, meta["url"], meta["sha256"], meta["bytes"])
PYEOF

echo "=== [2/6] Extract Alpine aarch64 busybox-static, Turnip runtime & musl sysroot ==="
BB_STAGE="$WORK_DIR/busybox_root"
TU_STAGE="$WORK_DIR/turnip_root"
SYSROOT="$WORK_DIR/musl_sysroot"
mkdir -p "$BB_STAGE" "$TU_STAGE" "$SYSROOT"

python3 - "$SCRIPT_DIR/manifest.json" "$CACHE_DIR/apks" "$BB_STAGE" "$TU_STAGE" "$SYSROOT" <<'PYEOF'
import json, subprocess, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
apks = Path(sys.argv[2])
bb_stage, tu_stage, sysroot = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])

def extract(apk_path: Path, dest: Path):
    subprocess.run(
        ["tar", "-xzf", str(apk_path), "-C", str(dest), "--warning=no-unknown-keyword"],
        check=False,
        stderr=subprocess.DEVNULL,
    )

for name, meta in manifest["alpine"]["packages"].items():
    apk_path = apks / f"{name}-{meta['version']}.apk"
    role = meta["role"]
    if role == "busybox":
        extract(apk_path, bb_stage)
    elif role == "turnip_runtime":
        extract(apk_path, tu_stage)
        extract(apk_path, sysroot)
    elif role == "turnip_dev":
        extract(apk_path, sysroot)
PYEOF

echo "=== [3/6] Build pure-static musl pm4-runner & isolated /opt/turnip/bin/turnip-runner ==="
PM4_BIN="$WORK_DIR/bin/pm4-runner"
if [ -n "$EXTERNAL_PM4_RUNNER" ]; then
    cp "$EXTERNAL_PM4_RUNNER" "$PM4_BIN"
    chmod 0755 "$PM4_BIN"
    echo "  Using external pm4-runner: $EXTERNAL_PM4_RUNNER"
else
    rustc --edition=2024 --target aarch64-unknown-linux-musl \
        -C linker=aarch64-linux-gnu-gcc \
        -C target-feature=+crt-static \
        -C opt-level=2 \
        -C strip=symbols \
        "$SCRIPT_DIR/src/pm4_runner_bringup.rs" \
        -o "$PM4_BIN"
    echo "  Compiled pure-static musl pm4-runner: $(ls -lh "$PM4_BIN" | awk '{print $5}')"
fi

if aarch64-linux-gnu-readelf -l "$PM4_BIN" | grep -qE "INTERP|DYNAMIC"; then
    echo "ERROR: pm4-runner is NOT statically linked!" >&2
    exit 1
fi

TURNIP_BIN="$WORK_DIR/bin/turnip-runner"
SHADER_GEN_DIR="$WORK_DIR/shaders"
mkdir -p "$SHADER_GEN_DIR"
python3 "$SCRIPT_DIR/shaders/compile-shaders.py" \
    --shader-dir "$SCRIPT_DIR/shaders" \
    --out-header "$SHADER_GEN_DIR/turnip_shaders.h"
"$CLANG_BIN" --target=aarch64-linux-musl --sysroot="$SYSROOT" -fuse-ld=lld -O2 -fPIE -pie \
    -Wall -Wextra -Werror \
    -nostartfiles -nodefaultlibs \
    -I"$SHADER_GEN_DIR" -I"$SYSROOT/usr/include" -L"$SYSROOT/usr/lib" -L"$SYSROOT/lib" \
    -Wl,-dynamic-linker,/opt/turnip/lib/ld-musl-aarch64.so.1 \
    -Wl,-rpath,/opt/turnip/lib \
    "$SYSROOT/usr/lib/Scrt1.o" "$SYSROOT/usr/lib/crti.o" \
    "$SCRIPT_DIR/src/turnip_runner.c" \
    -lvulkan -lc "$SYSROOT/usr/lib/libgcc_s.so.1" "$SYSROOT/usr/lib/crtn.o" \
    -o "$TURNIP_BIN"
echo "  Compiled isolated turnip-runner (with 6 Milestone 0A/0B SPIR-V shaders): $(ls -lh "$TURNIP_BIN" | awk '{print $5}')"

echo "=== [4/6] Assemble BusyBox initramfs rootfs ==="
ROOTFS="$WORK_DIR/rootfs"
mkdir -p \
    "$ROOTFS"/{bin,sbin,usr/bin,usr/sbin,usr/libexec,etc,proc,sys,dev,tmp,run,var/run} \
    "$ROOTFS"/lib/firmware/qcom/sm8550/sheng \
    "$ROOTFS"/opt/turnip/{bin,lib,icd,share,etc}

cp "$BB_STAGE/bin/busybox.static" "$ROOTFS/bin/busybox"
chmod 0755 "$ROOTFS/bin/busybox"
APPLETS="$(qemu-aarch64 "$ROOTFS/bin/busybox" --list)"
for app in $APPLETS; do
    [ "$app" = "busybox" ] && continue
    [ "$app" = "init" ] && continue
    ln -sf busybox "$ROOTFS/bin/$app"
done
echo "  Linked $(echo "$APPLETS" | wc -w) BusyBox aarch64 applets"

cp "$PM4_BIN" "$ROOTFS/bin/pm4-runner"
chmod 0755 "$ROOTFS/bin/pm4-runner"

cat <<'EOF' > "$ROOTFS/etc/passwd"
root:x:0:0:root:/root:/bin/sh
EOF
cat <<'EOF' > "$ROOTFS/etc/group"
root:x:0:
EOF
echo "sheng-lab" > "$ROOTFS/etc/hostname"

# Stage optional kernel modules (e.g. nvmem-reboot-mode.ko for clean Fastboot return)
if [ -d "$CACHE_DIR/kernel/modules" ]; then
    mkdir -p "$ROOTFS/lib/modules"
    for ko in "$CACHE_DIR/kernel/modules"/*.ko; do
        [ -f "$ko" ] || continue
        cp -f "$ko" "$ROOTFS/lib/modules/"
        echo "  Staged kernel module: /lib/modules/$(basename "$ko")"
    done
fi

python3 - "$SCRIPT_DIR/manifest.json" "$CACHE_DIR/firmware" "$ROOTFS" <<'PYEOF'
import hashlib, json, shutil, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
fw_cache = Path(sys.argv[2])
rootfs = Path(sys.argv[3])
lines = []
for rel, meta in manifest["firmware"]["files"].items():
    src = fw_cache / rel
    dst = rootfs / "lib/firmware" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    dst.chmod(0o644)
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    assert sha == meta["sha256"], f"Firmware copy SHA mismatch: {rel}"
    lines.append(f"{sha}  /lib/firmware/{rel}\n")
(rootfs / "etc/firmware.sha256").write_text("".join(lines))
print(f"  Installed {len(lines)} SHA-verified A740 firmware files under /lib/firmware/")
PYEOF

python3 - "$TU_STAGE" "$TURNIP_BIN" "$ROOTFS/opt/turnip" <<'PYEOF'
import os, shutil, subprocess, sys
from pathlib import Path

tu_root = Path(sys.argv[1])
turnip_runner = Path(sys.argv[2])
opt_turnip = Path(sys.argv[3])
search_dirs = [tu_root / "lib", tu_root / "usr/lib"]

def needed(p: Path):
    out = subprocess.check_output(
        ["aarch64-linux-gnu-readelf", "-d", str(p)], text=True, stderr=subprocess.DEVNULL
    )
    return [l.split("[", 1)[1].split("]", 1)[0] for l in out.splitlines() if "(NEEDED)" in l and "[" in l]

def find_lib(soname: str):
    for d in search_dirs:
        p = d / soname
        if p.exists() or p.is_symlink():
            return p
    return None

shutil.copy2(os.path.realpath(tu_root / "usr/lib/libvulkan_freedreno.so"), opt_turnip / "lib/libvulkan_freedreno.so")
shutil.copy2(os.path.realpath(tu_root / "usr/lib/libvulkan.so.1"), opt_turnip / "lib/libvulkan.so.1")
shutil.copy2(os.path.realpath(tu_root / "lib/ld-musl-aarch64.so.1"), opt_turnip / "lib/ld-musl-aarch64.so.1")
shutil.copy2(os.path.realpath(tu_root / "usr/bin/vulkaninfo"), opt_turnip / "bin/vulkaninfo")
shutil.copy2(turnip_runner, opt_turnip / "bin/turnip-runner")
(opt_turnip / "bin/turnip-runner").chmod(0o755)
(opt_turnip / "bin/vulkaninfo").chmod(0o755)
(opt_turnip / "lib/ld-musl-aarch64.so.1").chmod(0o755)

seeds = [
    opt_turnip / "lib/libvulkan_freedreno.so",
    opt_turnip / "lib/libvulkan.so.1",
    opt_turnip / "bin/vulkaninfo",
    opt_turnip / "bin/turnip-runner",
]
seen = set()
q = list(seeds)
count = 0
while q:
    cur = q.pop(0)
    if cur in seen:
        continue
    seen.add(cur)
    for soname in needed(cur):
        dst = opt_turnip / "lib" / soname
        if dst.exists() or dst.is_symlink():
            continue
        src = find_lib(soname)
        if not src:
            raise SystemExit(f"Unresolved DT_NEEDED library in /opt/turnip: {soname}")
        real = Path(os.path.realpath(src))
        real_dst = opt_turnip / "lib" / real.name
        if not real_dst.exists():
            shutil.copy2(real, real_dst)
            count += 1
        if real.name != soname and not (dst.exists() or dst.is_symlink()):
            os.symlink(real.name, dst)
        q.append(real_dst)

(opt_turnip / "icd/freedreno_icd.aarch64.json").write_text(
    '{\n'
    '    "file_format_version": "1.0.1",\n'
    '    "ICD": {\n'
    '        "library_path": "/opt/turnip/lib/libvulkan_freedreno.so",\n'
    '        "api_version": "1.4.363",\n'
    '        "library_arch": "64"\n'
    '    }\n'
    '}\n'
)
print(f"  Installed isolated /opt/turnip ({count} runtime libs, 0 unresolved, 0 in /lib)")
PYEOF

cp "$SCRIPT_DIR/init" "$ROOTFS/init"
cp "$SCRIPT_DIR/scripts/usb-gadget.sh" "$ROOTFS/usr/libexec/usb-gadget.sh"
cp "$SCRIPT_DIR/scripts/selftest.sh" "$ROOTFS/usr/libexec/selftest.sh"
cp "$SCRIPT_DIR/scripts/devfreq-thermal.sh" "$ROOTFS/usr/libexec/devfreq-thermal.sh"
cp "$SCRIPT_DIR/scripts/capture-devcoredump.sh" "$ROOTFS/usr/libexec/capture-devcoredump.sh"
cp "$SCRIPT_DIR/scripts/run-turnip.sh" "$ROOTFS/opt/turnip/run-turnip.sh"
chmod 0755 \
    "$ROOTFS/init" \
    "$ROOTFS/usr/libexec/usb-gadget.sh" \
    "$ROOTFS/usr/libexec/selftest.sh" \
    "$ROOTFS/usr/libexec/devfreq-thermal.sh" \
    "$ROOTFS/usr/libexec/capture-devcoredump.sh" \
    "$ROOTFS/opt/turnip/run-turnip.sh"

if find "$ROOTFS/lib" "$ROOTFS/usr/lib" -maxdepth 2 \( -name '*vulkan*' -o -name '*mesa*' -o -name '*drm*' \) 2>/dev/null | grep -q .; then
    echo "ERROR: Mesa/Vulkan/DRM libraries leaked outside /opt/turnip!" >&2
    exit 1
fi

echo "=== [5/6] Pack initramfs.cpio.gz and repack boot-sheng-busybox.img ==="
INITRAMFS_OUT="$OUT_DIR/initramfs.cpio.gz"
(
    cd "$ROOTFS"
    find . -print0 | LC_ALL=C sort -z | cpio --null -ov --format=newc --owner=0:0 2>/dev/null | gzip -9 > "$INITRAMFS_OUT"
)
echo "  initramfs.cpio.gz: $(ls -lh "$INITRAMFS_OUT" | awk '{print $5}')"

BOOTIMG_OUT="$OUT_DIR/boot-sheng-busybox.img"
DTB_OUT="$OUT_DIR/sm8550-xiaomi-sheng-patched.dtb"
CMDLINE="rdinit=/init console=tty0 udmabuf.size_limit_mb=256 msm.separate_gpu_kms=1 sheng.usb_mode=${USB_MODE} sheng.ip=${TABLET_IP_CIDR} sheng.mtu=1500 sheng.rpc_port=${RPC_PORT}"

python3 "$SCRIPT_DIR/repack-bootimg.py" \
    --base-bootimg "$CACHE_DIR/kernel/boot_sheng_singleboot.img" \
    --ramdisk "$INITRAMFS_OUT" \
    --output "$BOOTIMG_OUT" \
    --cmdline "$CMDLINE" \
    --usb-speed "$USB_SPEED" \
    --dump-dtb "$DTB_OUT"

echo "=== [6/6] Offline verification suite (qemu-aarch64 + shell syntax + isolation) ==="
for s in \
    "$ROOTFS/init" \
    "$ROOTFS/usr/libexec/usb-gadget.sh" \
    "$ROOTFS/usr/libexec/selftest.sh" \
    "$ROOTFS/usr/libexec/devfreq-thermal.sh" \
    "$ROOTFS/usr/libexec/capture-devcoredump.sh" \
    "$ROOTFS/opt/turnip/run-turnip.sh"; do
    qemu-aarch64 "$ROOTFS/bin/busybox" ash -n "$s"
    echo "  PASS ash -n: $(basename "$s")"
done

PM4_CHECK="$(qemu-aarch64 "$ROOTFS/bin/pm4-runner" --self-check)"
echo "  PASS pm4-runner --self-check: $PM4_CHECK"
PM4_CHECK_JSON="$(python3 -c 'import json,sys; s=sys.argv[1].strip(); print(s if s.startswith("{") else json.dumps(s))' "$PM4_CHECK")"

HOST_ICD="$WORK_DIR/host_freedreno_icd.json"
sed "s|/opt/turnip|$ROOTFS/opt/turnip|g" "$ROOTFS/opt/turnip/icd/freedreno_icd.aarch64.json" > "$HOST_ICD"
TURNIP_CHECK="$(
    TURNIP_ROOT="$ROOTFS/opt/turnip" TURNIP_ICD_JSON="$HOST_ICD" \
    VK_ICD_FILENAMES="$HOST_ICD" VK_DRIVER_FILES="$HOST_ICD" VK_LOADER_LAYERS_DISABLE="~all~" \
    qemu-aarch64 "$ROOTFS/opt/turnip/lib/ld-musl-aarch64.so.1" \
        --library-path "$ROOTFS/opt/turnip/lib" \
        "$ROOTFS/opt/turnip/bin/turnip-runner" --self-check
)"
echo "  PASS turnip-runner --self-check: $TURNIP_CHECK"

VK_LOAD_LOG="$(
    VK_LOADER_DEBUG=driver VK_ICD_FILENAMES="$HOST_ICD" VK_DRIVER_FILES="$HOST_ICD" \
    VK_LOADER_LAYERS_DISABLE="~all~" XDG_DATA_DIRS="$ROOTFS/opt/turnip/share" \
    qemu-aarch64 "$ROOTFS/opt/turnip/lib/ld-musl-aarch64.so.1" \
        --library-path "$ROOTFS/opt/turnip/lib" \
        "$ROOTFS/opt/turnip/bin/vulkaninfo" --summary 2>&1 || true
)"
if ! printf '%s' "$VK_LOAD_LOG" | grep -q "Searching for ICD drivers named .*/libvulkan_freedreno.so"; then
    echo "ERROR: Vulkan loader did not discover libvulkan_freedreno.so!" >&2
    printf '%s\n' "$VK_LOAD_LOG" >&2
    exit 1
fi
if printf '%s' "$VK_LOAD_LOG" | grep -qiE "Symbol not found|Error relocating|cannot open shared object"; then
    echo "ERROR: Dynamic link error loading libvulkan_freedreno.so!" >&2
    printf '%s\n' "$VK_LOAD_LOG" >&2
    exit 1
fi
echo "  PASS vulkaninfo dlopen(libvulkan_freedreno.so) under qemu-aarch64 (0 symbol errors)"

BOOT_SHA="$(sha256sum "$BOOTIMG_OUT" | awk '{print $1}')"
BOOT_BYTES="$(wc -c < "$BOOTIMG_OUT" | tr -d ' ')"
INITRD_SHA="$(sha256sum "$INITRAMFS_OUT" | awk '{print $1}')"
INITRD_BYTES="$(wc -c < "$INITRAMFS_OUT" | tr -d ' ')"
cat <<EOF > "$OUT_DIR/build-verification.json"
{
  "overall_pass": true,
  "boot_image": "$BOOTIMG_OUT",
  "boot_image_bytes": $BOOT_BYTES,
  "boot_image_sha256": "$BOOT_SHA",
  "initramfs_bytes": $INITRD_BYTES,
  "initramfs_sha256": "$INITRD_SHA",
  "cmdline": "$CMDLINE",
  "usb_mode": "$USB_MODE",
  "usb_speed": "$USB_SPEED",
  "tablet_ip": "${TABLET_IP_CIDR%/*}",
  "rpc_port": $RPC_PORT,
  "pm4_runner_static_verified": true,
  "pm4_runner_self_check": $PM4_CHECK_JSON,
  "turnip_isolated_verified": true,
  "turnip_runner_self_check": $TURNIP_CHECK
}
EOF

echo "=== BUILD & VERIFICATION COMPLETE ==="
cat "$OUT_DIR/build-verification.json"
