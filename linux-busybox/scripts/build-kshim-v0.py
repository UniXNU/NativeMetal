#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Wrap mainline Linux Image + DP-disabled/USB-peripheral sheng.dtb + BusyBox
initramfs.cpio.gz in kShimC4sheng (hardware-verified on sheng) + stock KalamaP
DTBs from boot-abl-compat.img into an ABL-v0 fastboot-bootable image that leaves
slot-A stock dtbo_a / boot_a 100% untouched.
"""

import argparse
import gzip
import hashlib
import importlib.util
import struct
import subprocess
import sys
import zlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True, help="linux-busybox-cache containing kernel/boot_sheng_singleboot.img and kShimC4sheng/")
    ap.add_argument("--abl-compat", type=Path, default=Path("/home/rinnrei/Project/23-Temp/boot-abl-compat.img"))
    ap.add_argument("--initramfs", type=Path, default=root / "out/initramfs.cpio.gz")
    ap.add_argument("--output", type=Path, default=root / "out/boot-sheng-kshim-v0.img")
    ap.add_argument("--timeout-ms", type=int, default=1000)
    ap.add_argument("--watchdog-sec", type=int, default=600)
    args = ap.parse_args()

    kshim = args.cache_dir / "kShimC4sheng"
    packer = kshim / "build/packer/MultiBootKernelPatcher"
    runtime = kshim / "prebuilt/sheng-runtime.bin"
    singleboot = args.cache_dir / "kernel/boot_sheng_singleboot.img"
    for p in (packer, runtime, singleboot, args.abl_compat, args.initramfs):
        if not p.is_file():
            raise SystemExit(f"Missing required input: {p}")

    spec = importlib.util.spec_from_file_location("rb", root / "repack-bootimg.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)

    work = root / "work/kshim-stage"
    work.mkdir(parents=True, exist_ok=True)

    image_gz, raw_dtb, _ = rb.split_kernel_and_dtb(singleboot)
    linux_image = zlib.decompress(image_gz, 16 + zlib.MAX_WBITS)
    patched_dtb = rb.patch_dtb(raw_dtb, "high-speed", False)
    (work / "Image").write_bytes(linux_image)
    (work / "sheng.dtb").write_bytes(patched_dtb)

    sys.path.insert(0, str(kshim / "packer"))
    import fdt

    bootargs = f"{rb.DEFAULT_CMDLINE} sheng.watchdog_sec={args.watchdog_sec}"
    tree = fdt.Fdt.parse(patched_dtb)
    tree.set("/chosen", "bootargs", bootargs.encode("utf-8") + b"\0")
    tree.set("/chosen", "kshim,initrd-entry", (3).to_bytes(4, "big"))
    for prop in ("linux,initrd-start", "linux,initrd-end"):
        tree.delete("/chosen", prop)
    dtb_kshim = work / "sheng-kshim.dtb"
    tree.write(str(dtb_kshim))

    dummy = bytearray(65536)
    struct.pack_into("<IIQQQQQQ4sI", dummy, 0, 0x14000010, 0, 0, len(dummy), 0x0A, 0, 0, 0, b"ARM\x64", 0)
    dummy_path = work / "dummy-base.img"
    dummy_path.write_bytes(dummy)

    packed_path = work / "kshim-packed.img"
    cfg_path = work / "kshim.ini"
    cfg_path.write_text("\n".join([
        "[Pack]",
        f"Shim = {runtime}",
        f"Output = {packed_path}",
        "Default = Image-01",
        f"Timeout = {args.timeout_ms}",
        "",
        "[Image-00]",
        "Name = Dummy",
        f"Path = {dummy_path}",
        "Type = Linux",
        "BaseImage = true",
        "Align = 21",
        "",
        "[Image-01]",
        "Name = Linux",
        f"Path = {work / 'Image'}",
        "Type = Linux",
        "BaseImage = false",
        "Align = 21",
        "DeviceTreeBlob = Image-02",
        "",
        "[Image-02]",
        "Name = sheng-dtb",
        f"Path = {dtb_kshim}",
        "Type = DTB",
        "BaseImage = false",
        "Align = 3",
        "",
        "[Image-03]",
        "Name = initrd",
        f"Path = {args.initramfs}",
        "Type = Blob",
        "BaseImage = false",
        "Align = 12",
        "",
        "[Manifest]",
        "Type = Manifest",
        "",
    ]))
    subprocess.run([str(packer), str(cfg_path)], check=True)
    packed = packed_path.read_bytes()

    abl_blob = args.abl_compat.read_bytes()
    abl_ksize = struct.unpack_from("<I", abl_blob, 8)[0]
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    decomp.decompress(abl_blob[4096 : 4096 + abl_ksize])
    stock_dtbs = decomp.unused_data
    assert stock_dtbs[:4] == b"\xd0\x0d\xfe\xed", "Missing stock KalamaP DTBs"

    kshim_gz = gzip.compress(packed, compresslevel=6, mtime=0)
    kernel_blob = kshim_gz + stock_dtbs
    page = 4096
    align = lambda n: (n + page - 1) // page * page
    header = bytearray(abl_blob[:page])
    struct.pack_into("<IIII", header, 8, len(kernel_blob), 0x00008000, 0, 0)
    sha = hashlib.sha1()
    for sec in (kernel_blob, b"", b""):
        sha.update(sec)
        sha.update(struct.pack("<I", len(sec)))
    header[576:608] = sha.digest() + b"\x00" * 12

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = bytes(header) + kernel_blob + b"\x00" * (align(len(kernel_blob)) - len(kernel_blob))
    args.output.write_bytes(out_bytes)
    print(
        f"READY {args.output}: {len(out_bytes)} B ({len(out_bytes)/1048576:.2f} MiB) "
        f"| kshim_raw={len(packed)} B | sha256={hashlib.sha256(out_bytes).hexdigest()}"
    )


if __name__ == "__main__":
    main()
