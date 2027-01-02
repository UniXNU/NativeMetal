#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compile real float/half/int/uint vertex AIR and check cold/warm input reflection."""
import argparse
import concurrent.futures
from pathlib import Path
import subprocess
import tempfile


def run(cmd):
    subprocess.run([str(x) for x in cmd], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesa-src', required=True, type=Path)
    parser.add_argument('--mesa-build', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    mesa, build = args.mesa_src.resolve(), args.mesa_build.resolve()
    archives = [
        'src/freedreno/ir3/libfreedreno_ir3.a', 'src/freedreno/isa/libir3encode.a',
        'src/freedreno/isa/libir3decode.a',
        'src/freedreno/common/libfreedreno_common.a', 'src/compiler/nir/libnir.a',
        'src/compiler/isaspec/libisaspec.a', 'src/compiler/libcompiler.a',
        'src/util/libmesa_util.a', 'src/c11/impl/libmesa_util_c11.a',
        'src/util/libmesa_util_simd.a', 'src/util/blake3/libblake3.a',
    ]
    flags = ['xcrun', 'clang++', '-std=c++20', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
             '-fsanitize=address,undefined', '-DNM_AIR_HAS_MESA=1', '-DNDEBUG',
             '-DHAVE_FUNC_ATTRIBUTE_PACKED=1', '-DUTIL_ARCH_LITTLE_ENDIAN=1',
             '-DUTIL_ARCH_BIG_ENDIAN=0', '-DHAVE_PTHREAD=1', '-DHAVE_TIMESPEC_GET=1',
             '-DHAVE_STRUCT_TIMESPEC=1', '-I', root / 'include', '-I', root / 'src']
    for base, paths in ((mesa, ['include', 'src', 'src/compiler', 'src/compiler/nir',
                                'src/freedreno', 'src/freedreno/common', 'src/freedreno/ir3']),
                        (build, ['src', 'src/compiler', 'src/compiler/nir',
                                 'src/freedreno/ir3', 'src/freedreno/isa'])):
        for path in paths:
            flags.extend(['-isystem', base / path])
    with tempfile.TemporaryDirectory(prefix='nm-vertex-input-') as folder:
        out = Path(folder)
        sources = sorted((root / 'src').glob('*.cpp'))
        def compile_one(source):
            obj = out / (source.stem + '.o')
            run(flags + ['-c', source, '-o', obj])
            return obj
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            objects = list(pool.map(compile_one, sources))
        run(['xcrun', '-sdk', 'macosx', 'metal', '-c', root / 'tests/vertex_input_class.metal',
             '-o', out / 'vertex.air'])
        run(['xcrun', '-sdk', 'macosx', 'metallib', out / 'vertex.air', '-o', out / 'vertex.metallib'])
        binary = out / 'test_vertex_input_class'
        run(flags + [root / 'tests/test_vertex_input_class.cpp', *objects,
                     *[build / a for a in archives], '-lpthread', '-lz', '-o', binary])
        run([binary, out / 'vertex.metallib', out / 'cache'])


if __name__ == '__main__':
    main()
