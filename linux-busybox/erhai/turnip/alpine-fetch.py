# SPDX-License-Identifier: BSD-2-Clause-Patent
"""alpine-fetch.py OUT_DIR PKG... : resolve Alpine edge aarch64 packages (main + community) with
their runtime dependencies from APKINDEX and download them into OUT_DIR/apks. Writes
`name version repo sha256` per package to OUT_DIR/lock.txt (compare with this directory's
lock.txt; edge moves on, so a later fetch can resolve newer versions). Packages prefixed with '-'
are only the package itself (no deps), for -dev / headers."""
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://dl-cdn.alpinelinux.org/alpine/edge"
REPOS = ("main", "community")
ARCH = "aarch64"
UA = {"User-Agent": "apk-fetch/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def load_index():
    pkgs, provides = {}, {}
    for repo in REPOS:
        raw = get(f"{BASE}/{repo}/{ARCH}/APKINDEX.tar.gz")
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as t:
            text = t.extractfile("APKINDEX").read().decode()
        for block in text.split("\n\n"):
            f = {}
            for line in block.splitlines():
                if len(line) > 2 and line[1] == ":":
                    f.setdefault(line[0], line[2:])
            if "P" not in f:
                continue
            name = f["P"]
            ent = {"name": name, "ver": f["V"], "repo": repo,
                   "deps": f.get("D", "").split(), "prov": f.get("p", "").split()}
            pkgs.setdefault(name, ent)
            for p in ent["prov"]:
                provides.setdefault(p.split("=")[0], name)
    return pkgs, provides


def resolve(want, pkgs, provides):
    out, todo = {}, list(want)
    while todo:
        n = todo.pop()
        only = n.startswith("-")
        n = n.lstrip("-")
        if n.startswith("!"):
            continue
        key = n.split("=")[0].split(">")[0].split("<")[0].split("~")[0]
        name = key if key in pkgs else provides.get(key)
        if name is None:
            print("  unresolved:", n, file=sys.stderr)
            continue
        if name in out:
            continue
        out[name] = pkgs[name]
        if not only:
            todo.extend(d for d in pkgs[name]["deps"] if not d.startswith("!"))
    return out


def main():
    out_dir = Path(sys.argv[1])
    (out_dir / "apks").mkdir(parents=True, exist_ok=True)
    pkgs, provides = load_index()
    sel = resolve(sys.argv[2:], pkgs, provides)
    lock = []
    for name in sorted(sel):
        e = sel[name]
        fn = f"{name}-{e['ver']}.apk"
        dst = out_dir / "apks" / fn
        if not dst.exists():
            dst.write_bytes(get(f"{BASE}/{e['repo']}/{ARCH}/{fn}"))
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        lock.append(f"{name} {e['ver']} {e['repo']} {sha}")
    (out_dir / "lock.txt").write_text("\n".join(lock) + "\n")
    print("\n".join(lock))


main()
