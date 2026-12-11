#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Unpack ianchb/sm8550-mainline boot_sheng_singleboot.img, patch the appended
sm8550-xiaomi-sheng.dtb for reliable headless USB Gadget bringup, and pack an
ABL-compatible Android bootimg v0 with a BusyBox initramfs.
"""

import argparse
import hashlib
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

BOOT_MAGIC = b"ANDROID!"
BOOT_MAGIC_SIZE = 8
BOOT_NAME_SIZE = 16
BOOT_ARGS_SIZE = 512
BOOT_EXTRA_ARGS_SIZE = 1024

DEFAULT_PAGE_SIZE = 4096
DEFAULT_KERNEL_ADDR = 0x00008000
DEFAULT_RAMDISK_ADDR = 0x01000000
DEFAULT_SECOND_ADDR = 0x00000000
DEFAULT_TAGS_ADDR = 0x01E00000

DEFAULT_CMDLINE = (
    "rdinit=/init console=tty0 udmabuf.size_limit_mb=256 "
    "msm.separate_gpu_kms=1 "
    "sheng.usb_mode=ecm sheng.ip=10.42.74.2/24 sheng.mtu=1500 sheng.rpc_port=7400"
)

USB_NODE = "/soc@0/usb@a600000"
DP_NODE = "/soc@0/display-subsystem@ae00000/displayport-controller@ae90000"
GPU_NODE = "/soc@0/gpu@3d00000"
ZAP_NODE = "/soc@0/gpu@3d00000/zap-shader"
EXPECTED_ZAP_FW = "qcom/sm8550/sheng/a740_zap.mbn"
EXPECTED_GPU_COMPAT = "qcom,adreno-43050a01"


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def split_kernel_and_dtb(boot_img: Path):
    data = boot_img.read_bytes()
    if data[:BOOT_MAGIC_SIZE] != BOOT_MAGIC:
        raise ValueError(f"{boot_img}: missing ANDROID! magic")
    ksize, kaddr, rsize, raddr, ssize, saddr, tags, psize, hver, osver = struct.unpack(
        "<10I", data[8:48]
    )
    if hver != 0:
        raise ValueError(f"{boot_img}: expected bootimg header v0, got v{hver}")
    kblob = data[psize : psize + ksize]
    if kblob[:2] != b"\x1f\x8b":
        raise ValueError(f"{boot_img}: kernel payload is not gzip (magic={kblob[:4].hex()})")

    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    decomp.decompress(kblob)
    tail = decomp.unused_data
    if len(tail) < 8 or tail[:4] != b"\xd0\x0d\xfe\xed":
        raise ValueError(f"{boot_img}: appended FDT not found after Image.gz")
    fdt_totalsize = struct.unpack(">I", tail[4:8])[0]
    if fdt_totalsize > len(tail):
        raise ValueError(
            f"{boot_img}: truncated FDT (header={fdt_totalsize}, tail={len(tail)})"
        )
    image_gz = kblob[: len(kblob) - len(tail)]
    dtb = tail[:fdt_totalsize]
    return image_gz, dtb, {
        "page_size": psize,
        "kernel_addr": kaddr,
        "tags_addr": tags,
        "os_version": osver,
    }


def patch_dtb(dtb_bytes: bytes, usb_speed: str, keep_role_switch: bool) -> bytes:
    fdtget = shutil.which("fdtget")
    fdtput = shutil.which("fdtput")
    if not fdtget or not fdtput:
        raise RuntimeError("fdtget/fdtput (device-tree-compiler) not found on PATH")

    with tempfile.TemporaryDirectory(prefix="sheng-dtb-") as td:
        dtb_path = Path(td) / "sheng.dtb"
        dtb_path.write_bytes(dtb_bytes)

        gpu_compat = subprocess.check_output(
            [fdtget, "-t", "s", str(dtb_path), GPU_NODE, "compatible"], text=True
        ).split()
        if EXPECTED_GPU_COMPAT not in gpu_compat:
            raise RuntimeError(
                f"DTB {GPU_NODE} compatible={gpu_compat} missing {EXPECTED_GPU_COMPAT}"
            )
        zap_fw = subprocess.check_output(
            [fdtget, "-t", "s", str(dtb_path), ZAP_NODE, "firmware-name"], text=True
        ).strip()
        if zap_fw != EXPECTED_ZAP_FW:
            raise RuntimeError(
                f"DTB {ZAP_NODE} firmware-name={zap_fw!r}, expected {EXPECTED_ZAP_FW!r}"
            )

        if not keep_role_switch:
            props = subprocess.check_output(
                [fdtget, "-p", str(dtb_path), USB_NODE], text=True
            ).splitlines()
            if "usb-role-switch" in props:
                subprocess.run(
                    [fdtput, "-d", str(dtb_path), USB_NODE, "usb-role-switch"],
                    check=True,
                )
            subprocess.run(
                [fdtput, "-t", "s", str(dtb_path), USB_NODE, "dr_mode", "peripheral"],
                check=True,
            )
            if usb_speed != "default":
                subprocess.run(
                    [fdtput, "-t", "s", str(dtb_path), USB_NODE, "maximum-speed", usb_speed],
                    check=True,
                )

            props_after = subprocess.check_output(
                [fdtget, "-p", str(dtb_path), USB_NODE], text=True
            ).splitlines()
            if "usb-role-switch" in props_after:
                raise RuntimeError("Failed to delete usb-role-switch from DTB")
            dr_mode = subprocess.check_output(
                [fdtget, "-t", "s", str(dtb_path), USB_NODE, "dr_mode"], text=True
            ).strip()
            if dr_mode != "peripheral":
                raise RuntimeError(f"DTB dr_mode verification failed: {dr_mode!r}")

            # Disable USB-C DisplayPort controller so drm/msm aggregate master does NOT
            # defer indefinitely waiting for pmic-glink / typec_qcom_pmic (=m) / ADSP.
            subprocess.run(
                [fdtput, "-t", "s", str(dtb_path), DP_NODE, "status", "disabled"],
                check=True,
            )
            dp_status = subprocess.check_output(
                [fdtget, "-t", "s", str(dtb_path), DP_NODE, "status"], text=True
            ).strip()
            if dp_status != "disabled":
                raise RuntimeError(f"DTB DP disable verification failed: {dp_status!r}")

        return dtb_path.read_bytes()


def pack_bootimg_v0(
    kernel_blob: bytes,
    ramdisk_blob: bytes,
    cmdline: str,
    page_size: int = DEFAULT_PAGE_SIZE,
    kernel_addr: int = DEFAULT_KERNEL_ADDR,
    ramdisk_addr: int = DEFAULT_RAMDISK_ADDR,
    tags_addr: int = DEFAULT_TAGS_ADDR,
    os_version: int = 0,
    board_name: str = "sheng-busybox",
) -> bytes:
    cmdline_bytes = cmdline.encode("ascii")
    if len(cmdline_bytes) >= BOOT_ARGS_SIZE + BOOT_EXTRA_ARGS_SIZE:
        raise ValueError(f"cmdline too long ({len(cmdline_bytes)} bytes)")
    args_primary = cmdline_bytes[: BOOT_ARGS_SIZE - 1]
    args_extra = cmdline_bytes[BOOT_ARGS_SIZE - 1 :]
    name_bytes = board_name.encode("ascii")[: BOOT_NAME_SIZE - 1]

    sha = hashlib.sha1()
    sha.update(kernel_blob)
    sha.update(struct.pack("<I", len(kernel_blob)))
    sha.update(ramdisk_blob)
    sha.update(struct.pack("<I", len(ramdisk_blob)))
    sha.update(b"")
    sha.update(struct.pack("<I", 0))
    boot_id = sha.digest() + b"\x00" * 12

    header = bytearray(page_size)
    struct.pack_into(
        "<8s10I16s512s32s1024s",
        header,
        0,
        BOOT_MAGIC,
        len(kernel_blob),
        kernel_addr,
        len(ramdisk_blob),
        ramdisk_addr,
        0,
        DEFAULT_SECOND_ADDR,
        tags_addr,
        page_size,
        0,
        os_version,
        name_bytes,
        args_primary,
        boot_id,
        args_extra,
    )

    k_padded = kernel_blob + b"\x00" * (align_up(len(kernel_blob), page_size) - len(kernel_blob))
    r_padded = ramdisk_blob + b"\x00" * (align_up(len(ramdisk_blob), page_size) - len(ramdisk_blob))
    return bytes(header) + k_padded + r_padded


def verify_bootimg(path: Path, expect_peripheral: bool = True):
    data = path.read_bytes()
    assert data[:8] == BOOT_MAGIC, "Bad ANDROID! magic"
    ksize, kaddr, rsize, raddr, ssize, saddr, tags, psize, hver, osver = struct.unpack(
        "<10I", data[8:48]
    )
    assert hver == 0, f"Unexpected header version {hver}"
    assert psize == 4096, f"Unexpected page_size {psize}"
    assert ksize > 0 and rsize > 0, f"Empty kernel ({ksize}) or ramdisk ({rsize})"
    cmdline = data[64:576].split(b"\x00", 1)[0].decode("ascii")
    image_gz, dtb, _ = split_kernel_and_dtb(path)
    ramdisk_off = psize + align_up(ksize, psize)
    ramdisk = data[ramdisk_off : ramdisk_off + rsize]
    assert ramdisk[:2] == b"\x1f\x8b", f"Ramdisk is not gzip ({ramdisk[:4].hex()})"

    fdtget = shutil.which("fdtget")
    with tempfile.TemporaryDirectory(prefix="sheng-verify-") as td:
        dtb_p = Path(td) / "verify.dtb"
        dtb_p.write_bytes(dtb)
        zap_fw = subprocess.check_output(
            [fdtget, "-t", "s", str(dtb_p), ZAP_NODE, "firmware-name"], text=True
        ).strip()
        assert zap_fw == EXPECTED_ZAP_FW, f"zap_fw mismatch: {zap_fw}"
        props = subprocess.check_output(
            [fdtget, "-p", str(dtb_p), USB_NODE], text=True
        ).splitlines()
        if expect_peripheral:
            assert "usb-role-switch" not in props, "usb-role-switch still present!"
            dr_mode = subprocess.check_output(
                [fdtget, "-t", "s", str(dtb_p), USB_NODE, "dr_mode"], text=True
            ).strip()
            assert dr_mode == "peripheral", f"dr_mode={dr_mode!r}"
            max_spd = subprocess.check_output(
                [fdtget, "-t", "s", str(dtb_p), USB_NODE, "maximum-speed"], text=True
            ).strip()
            dp_st = subprocess.check_output(
                [fdtget, "-t", "s", str(dtb_p), DP_NODE, "status"], text=True
            ).strip()
            assert dp_st == "disabled", f"DP status={dp_st!r}"
        else:
            dr_mode = "role-switch"
            max_spd = "default"

    print(
        f"VERIFY PASS: {path.name} ({len(data)/1024/1024:.2f} MiB) | "
        f"v0 psize={psize} k={ksize} (Image.gz={len(image_gz)} + dtb={len(dtb)}) "
        f"r={rsize} @ {hex(raddr)} | zap={zap_fw} | usb={dr_mode}/{max_spd} | cmdline={cmdline!r}"
    )


def main():
    ap = argparse.ArgumentParser(description="Repack sheng mainline boot.img with BusyBox initramfs")
    ap.add_argument("--base-bootimg", type=Path, required=True)
    ap.add_argument("--ramdisk", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cmdline", default=DEFAULT_CMDLINE)
    ap.add_argument(
        "--usb-speed",
        default="high-speed",
        choices=["high-speed", "super-speed", "default"],
    )
    ap.add_argument("--keep-role-switch", action="store_true")
    ap.add_argument("--dump-dtb", type=Path, default=None)
    args = ap.parse_args()

    image_gz, raw_dtb, meta = split_kernel_and_dtb(args.base_bootimg)
    patched_dtb = patch_dtb(raw_dtb, args.usb_speed, args.keep_role_switch)
    if args.dump_dtb:
        args.dump_dtb.parent.mkdir(parents=True, exist_ok=True)
        args.dump_dtb.write_bytes(patched_dtb)

    out_bytes = pack_bootimg_v0(
        kernel_blob=image_gz + patched_dtb,
        ramdisk_blob=args.ramdisk.read_bytes(),
        cmdline=args.cmdline,
        page_size=meta["page_size"],
        kernel_addr=meta["kernel_addr"],
        ramdisk_addr=DEFAULT_RAMDISK_ADDR,
        tags_addr=meta["tags_addr"],
        os_version=meta["os_version"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(out_bytes)
    verify_bootimg(args.output, expect_peripheral=not args.keep_role_switch)


if __name__ == "__main__":
    main()
