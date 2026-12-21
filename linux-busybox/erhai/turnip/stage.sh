#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# stage.sh WORK: unpack WORK/apks/*.apk (from alpine-fetch.py) into WORK/root, the sysroot that
# build.sh compiles against, and stage WORK/opt-turnip.tar.gz for the tablet's /opt/turnip:
# Turnip, the Vulkan loader and vulkaninfo with only their shared-library closure (readelf NEEDED),
# musl's loader, an ICD json that points at /opt/turnip, and run.sh. Needs readelf and python3.
set -e
W=${1:?usage: stage.sh WORK}
cd "$W"
rm -rf root opt-turnip
mkdir -p root opt-turnip/lib opt-turnip/bin opt-turnip/icd
for a in apks/*.apk; do tar -xzf "$a" -C root 2>/dev/null || :; done
python3 -I - <<'PY'
import os, shutil, subprocess
from pathlib import Path
root = Path("root")
dirs = [root / "lib", root / "usr/lib"]
def find(n):
    for d in dirs:
        p = d / n
        if p.exists():
            return p
    return None
def needed(p):
    out = subprocess.run(["readelf", "-d", str(p)], capture_output=True, text=True).stdout
    return [l.split("[")[1].split("]")[0] for l in out.splitlines() if "(NEEDED)" in l]
start = [root / "usr/lib/libvulkan_freedreno.so", find("libvulkan.so.1"), root / "usr/bin/vulkaninfo"]
seen, todo = {}, list(start)
while todo:
    p = todo.pop()
    for n in needed(p):
        if n in seen:
            continue
        q = find(n)
        seen[n] = q
        if q is None:
            print("MISSING", n)
        else:
            todo.append(q)
dst = Path("opt-turnip")
for n, q in sorted(seen.items()):
    if q:
        shutil.copy2(os.path.realpath(q), dst / "lib" / n)
shutil.copy2(os.path.realpath(start[0]), dst / "lib/libvulkan_freedreno.so")
shutil.copy2(os.path.realpath(start[1]), dst / "lib/libvulkan.so.1")
shutil.copy2(os.path.realpath(start[2]), dst / "bin/vulkaninfo")
shutil.copy2(os.path.realpath(root / "lib/ld-musl-aarch64.so.1"), dst / "lib/ld-musl-aarch64.so.1")
print("libs:", " ".join(sorted(seen)))
PY
sed 's#"library_path": *"[^"]*"#"library_path": "/opt/turnip/lib/libvulkan_freedreno.so"#' \
    root/usr/share/vulkan/icd.d/freedreno_icd.*.json > opt-turnip/icd/freedreno_icd.json
cat > opt-turnip/run.sh <<'EOF'
#!/bin/sh
# /opt/turnip/run.sh PROGRAM ARGS...: run a musl program against the staged Turnip.
export VK_DRIVER_FILES=/opt/turnip/icd/freedreno_icd.json
export LD_LIBRARY_PATH=/opt/turnip/lib
exec /opt/turnip/lib/ld-musl-aarch64.so.1 --library-path /opt/turnip/lib "$@"
EOF
chmod +x opt-turnip/run.sh
tar -czf opt-turnip.tar.gz opt-turnip
du -sh opt-turnip opt-turnip.tar.gz
