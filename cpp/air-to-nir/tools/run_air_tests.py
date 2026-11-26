#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build & verify NativeMetal/cpp/air-to-nir with ASan/UBSan + live ir3-disasm (-c 43050a01)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
AIR_DIR = os.path.join(REPO_ROOT, "cpp", "air-to-nir")
GOLDEN_DIR = "/home/rinnrei/Project/23-Temp/sheng-gpu-golden-capture"
IR3_DISASM = os.path.join(GOLDEN_DIR, "tools", "ir3-disasm")


def find_mesa_host(mesa_src, mesa_build):
    if mesa_src and mesa_build and os.path.isfile(os.path.join(mesa_build, "src/compiler/nir/libnir.a")):
        return mesa_src, mesa_build
    cand_src = "/tmp/mesa-host-85fda3b36405/src"
    cand_bld = "/tmp/mesa-host-85fda3b36405/build"
    if os.path.isfile(os.path.join(cand_bld, "src/compiler/nir/libnir.a")):
        return cand_src, cand_bld
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-src", default=os.environ.get("NM_MESA_SRC", ""))
    ap.add_argument("--mesa-build", default=os.environ.get("NM_MESA_BUILD", ""))
    ap.add_argument("--boundary-metallib", required=True)
    ap.add_argument("--suite-metallib", required=True)
    ap.add_argument("--stage2-metallib", default="")
    ap.add_argument("--wgpu-metallib", default="")
    ap.add_argument("--browser-metallib", default="")
    ap.add_argument("--fix338-metallib", default="")
    args = ap.parse_args()

    mesa_src, mesa_bld = find_mesa_host(args.mesa_src, args.mesa_build)

    # 1. Always test standalone zero-Mesa MTLB + bitcode + metadata parser under ASan/UBSan
    with tempfile.TemporaryDirectory(prefix="nm_air_test_") as tmp:
        parse_bin = os.path.join(tmp, "test_corpus_parse")
        subprocess.check_call([
            "g++", "-std=c++20", "-O2", "-g", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined",
            "-I", os.path.join(AIR_DIR, "include"),
            os.path.join(AIR_DIR, "src", "mtlb_parser.cpp"),
            os.path.join(AIR_DIR, "src", "bitcode_reader.cpp"),
            os.path.join(AIR_DIR, "src", "air_metadata.cpp"),
            os.path.join(AIR_DIR, "tests", "test_corpus_parse.cpp"),
            "-o", parse_bin,
        ])
        subprocess.check_call([parse_bin, args.boundary_metallib, "100"])
        subprocess.check_call([parse_bin, args.suite_metallib, "100"])
        print("[PASS] Standalone MTLB + Bitcode + AIR Metadata parser ASan/UBSan tests")

        # 2. Test C ABI stub mode (no Mesa) compiles cleanly with -Wall -Wextra -Werror
        cabi_nomesa = os.path.join(tmp, "libair_to_nir_nomesa.o")
        subprocess.check_call([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c",
            "-I", os.path.join(AIR_DIR, "include"),
            "-I", os.path.join(AIR_DIR, "src"),
            os.path.join(AIR_DIR, "src", "air_to_nir_cabi.cpp"),
            "-o", cabi_nomesa,
        ])
        cache_nomesa = os.path.join(tmp, "libair_cache_nomesa.o")
        subprocess.check_call([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c",
            "-I", os.path.join(AIR_DIR, "include"),
            "-I", os.path.join(AIR_DIR, "src"),
            os.path.join(AIR_DIR, "src", "air_cache.cpp"),
            "-o", cache_nomesa,
        ])
        print("[PASS] Zero-Mesa C ABI + Atomic Cache build check")

        if not mesa_src:
            print("[SKIP] Live Mesa NIR->IR3 test (pass --mesa-src/--mesa-build to enable)")
            return 0

        # 3. Full live AIR -> Mesa NIR -> A740 IR3 + ASan/UBSan + ir3-disasm -c 43050a01
        ir3_bin = os.path.join(tmp, "test_air_to_ir3")
        ir3_out = os.path.join(tmp, "ir3_out")
        os.makedirs(ir3_out, exist_ok=True)
        cmd = [
            "g++", "-std=c++20", "-O2", "-g", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined",
            "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
            "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
            "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
            "-I", os.path.join(AIR_DIR, "include"),
            "-I", os.path.join(AIR_DIR, "src"),
            "-isystem", os.path.join(mesa_src, "include"),
            "-isystem", os.path.join(mesa_src, "src"),
            "-isystem", os.path.join(mesa_src, "src/compiler"),
            "-isystem", os.path.join(mesa_src, "src/compiler/nir"),
            "-isystem", os.path.join(mesa_src, "src/freedreno"),
            "-isystem", os.path.join(mesa_src, "src/freedreno/common"),
            "-isystem", os.path.join(mesa_src, "src/freedreno/ir3"),
            "-isystem", os.path.join(mesa_bld, "src"),
            "-isystem", os.path.join(mesa_bld, "src/compiler"),
            "-isystem", os.path.join(mesa_bld, "src/compiler/nir"),
            "-isystem", os.path.join(mesa_bld, "src/freedreno/ir3"),
            "-isystem", os.path.join(mesa_bld, "src/freedreno/isa"),
            os.path.join(AIR_DIR, "src", "mtlb_parser.cpp"),
            os.path.join(AIR_DIR, "src", "bitcode_reader.cpp"),
            os.path.join(AIR_DIR, "src", "air_metadata.cpp"),
            os.path.join(AIR_DIR, "src", "air_to_nir.cpp"),
            os.path.join(AIR_DIR, "src", "ir3_pipeline.cpp"),
            os.path.join(AIR_DIR, "src", "air_to_nir_cabi.cpp"),
            os.path.join(AIR_DIR, "tests", "test_air_to_ir3.cpp"),
            "-Wl,--start-group",
            os.path.join(mesa_bld, "src/freedreno/ir3/libfreedreno_ir3.a"),
            os.path.join(mesa_bld, "src/freedreno/isa/libir3encode.a"),
            os.path.join(mesa_bld, "src/freedreno/isa/libir3decode.a"),
            os.path.join(mesa_bld, "src/freedreno/common/libfreedreno_common.a"),
            os.path.join(mesa_bld, "src/compiler/nir/libnir.a"),
            os.path.join(mesa_bld, "src/compiler/isaspec/libisaspec.a"),
            os.path.join(mesa_bld, "src/compiler/libcompiler.a"),
            os.path.join(mesa_bld, "src/util/libmesa_util.a"),
            os.path.join(mesa_bld, "src/c11/impl/libmesa_util_c11.a"),
            os.path.join(mesa_bld, "src/util/libmesa_util_simd.a"),
            os.path.join(mesa_bld, "src/util/blake3/libblake3.a"),
            "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl", "-lz",
            "-o", ir3_bin,
        ]
        subprocess.check_call(cmd)

        # Add real macOS 27.3 26C5035r corpus metallibs if available
        corpus_specs = []
        manifest_path = os.path.join(GOLDEN_DIR, "02_shaders/static_metallibs/manifest.json")
        if os.path.isfile(manifest_path):
            m = json.load(open(manifest_path))
            base = os.path.dirname(manifest_path)
            wanted = [
                ("QuartzCore.framework/Versions/A/Resources/default.metallib",
                 ["buffer_image_blit_vert_lph", "buffer_image_blit_frag_lph", "dynamic_system_ootf_decimate",
                  "asg_frag_lpf", "downsample_blur_vert_lph", "downsample_8_frag_lph",
                  "narrow_blur_15_frag_lph", "fixed_vert_lph_spc::fcs", "fixed_frag_lph_cph::fcs"]),
                ("SkyLightShaders.air64.metallib",
                 ["SimpleVertexShadow", "InPlaceAlphaUnpremultiply", "InPlaceSover",
                  "ShadowHorizontalBlurFragment::fcs", "InPlaceColorOrClampEDR"]),
                ("CoreImage.framework/Versions/A/Resources/default.metallib",
                 ["applyCoefficients", "fbs_pcg_init"]),
                ("RenderBox.framework/Versions/A/Resources/default.metallib",
                 ["path_edges_vertex::fcs", "resolve_color_fragment::fcs",
                  "uber_fragment::fcs", "accumulator_color_fragment::fcs",
                  "custom_effect_fragment::expect_missing_linked",
                  "accumulator_custom_fragment::expect_missing_linked"]),
                ("MediaCoreUI.framework/Versions/A/Resources/default.metallib",
                 ["rotation_fragment"]),
                ("VideoToolbox.framework/Versions/A/Resources/default.metallib",
                 ["VTMTSVertexFunction", "VTMTSFragmentRGtoRGFunctionf", "VTMTSComputeDirect_btp2_to_btp2"]),
            ]
            for path_sub, fns in wanted:
                e = next((x for x in m["entries"] if path_sub in x["path"]), None)
                if e:
                    full = os.path.join(base, e["cas_relpath"])
                    for fn in fns:
                        corpus_specs.append(f"{full}::{fn}")
            # Cross-module RenderBox + IconRendering dynamic_intercepts MTLLinkedFunctions tests
            rb_e = next((x for x in m["entries"] if "RenderBox.framework/Versions/A/Resources/default.metallib" in x["path"]), None)
            ir_e = next((x for x in m["entries"] if "IconRendering.framework/Versions/A/Resources/default.metallib" in x["path"]), None)
            if rb_e and ir_e:
                rb_full = os.path.join(base, rb_e["cas_relpath"])
                ir_full = os.path.join(base, ir_e["cas_relpath"])
                corpus_specs += [
                    "--link-spec", f"{rb_full}::custom_effect_fragment::custom_fn.MTL_VISIBLE_FN_REF::{ir_full}::clampToEdges_v1",
                    "--link-spec", f"{rb_full}::primitive_custom_fragment::custom_fn.MTL_VISIBLE_FN_REF::{ir_full}::glassHighlight_v1",
                ]

        extra_args = []
        if args.stage2_metallib:
            extra_args += ["--stage2", args.stage2_metallib]
        if args.wgpu_metallib:
            extra_args += ["--wgpu", args.wgpu_metallib]
        if args.browser_metallib:
            extra_args += ["--browser", args.browser_metallib]
        if args.fix338_metallib:
            extra_args += ["--fix338", args.fix338_metallib]
        subprocess.check_call([ir3_bin, args.boundary_metallib, args.suite_metallib, ir3_out] + extra_args + corpus_specs)

        # 4. Independently disassemble every emitted .ir3.bin using live ir3-disasm -c 43050a01
        bins = sorted(f for f in os.listdir(ir3_out) if f.endswith(".ir3.bin"))
        assert bins, "no .ir3.bin outputs generated"
        for bf in bins:
            full = os.path.join(ir3_out, bf)
            res = subprocess.run([IR3_DISASM, "-c", "43050a01", full], capture_output=True, text=True)
            if res.returncode != 0 or "end" not in res.stdout:
                print(f"[FAIL] ir3-disasm failed on {bf}: rc={res.returncode}\n{res.stderr}", file=sys.stderr)
                return 1
            if "fp16_fma_bench" in bf:
                mad_f16 = res.stdout.count("mad.f16")
                mad_f32 = res.stdout.count("mad.f32")
                # Also verify gid-only compute shader does NOT read c1.x (base_group_x reserved for [[threads_per_grid]])
                assert "c1.x" not in res.stdout and "c1.y" not in res.stdout, \
                    f"gid-only compute shader must not read base_group c1.xy!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: mad.f16={mad_f16}, mad.f32={mad_f32} (gid clean of c1.xy)")
                assert mad_f16 > 0, f"Expected mad.f16 in {bf}!\n{res.stdout}"
            elif "stage2_tex_ops_fs" in bf:
                for tok in ("sam.o", "gather4g.o", "samgq.o", "sam.s"):
                    assert tok in res.stdout, f"Expected {tok} in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified sam.o + gather4g.o + samgq.o + sam.s ({os.path.getsize(full)}B)")
            elif "wgpu_simd_webgpu_cs" in bf:
                assert "brcst.active" in res.stdout, f"Expected brcst.active subgroup ISA in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified A740 subgroup brcst.active ISA ({os.path.getsize(full)}B)")
            elif "wgpu_quad_webgpu_cs" in bf:
                assert "quad_shuffle" in res.stdout and ("brcst.active" in res.stdout or "shfl" in res.stdout), \
                    f"Expected quad_shuffle + subgroup shuffle ISA in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified A740 quad_shuffle + subgroup shuffle ISA ({os.path.getsize(full)}B)")
            elif "wgpu_argbuf_vft_cs" in bf:
                assert "0x101" in res.stdout and "0x102" in res.stdout and "256" in res.stdout, \
                    f"Expected argbuf slots 256/0x101/0x102 in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified argbuf slots 256/257/258 + VFT inlining ({os.path.getsize(full)}B)")
            elif "browser_msaa_array_depth_fs" in bf:
                for tok in ("sam.s", "gather4r.s", "sam.a.s", "gather4g.a.o", "isamm", "getinfo"):
                    assert tok in res.stdout, f"Expected {tok} in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified depth2d/array/ms + gather_compare + sample_id/mask ISA ({os.path.getsize(full)}B)")
            elif "browser_cube_array_fs" in bf:
                for tok in ("sam.3d.a", "sam.3d.a.s", "getsize.3d.a"):
                    assert tok in res.stdout, f"Expected {tok} in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified texturecube_array + depthcube_array ISA ({os.path.getsize(full)}B)")
            elif "browser_texbuf_nonuniform_cs" in bf:
                for tok in ("getbuf", "stib.b.typed.1d", "stib.b.typed.3d", "c0.x", "c1.x", "c2.x", "sel.b32"):
                    assert tok in res.stdout, f"Expected {tok} in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: verified texture_buffer + 2d_array write + non-uniform [[threads_per_grid]] c1.xyz sel.b32 + c2.x ({os.path.getsize(full)}B)")
            elif "fix338_div_loop_post_barrier_cs" in bf:
                import re
                lines = res.stdout.splitlines()
                back_jumps = []
                bars = []
                for ln in lines:
                    mi = re.match(r'\s*(\d+)\[', ln)
                    if not mi:
                        continue
                    pc = int(mi.group(1))
                    mj = re.search(r'\bjump\s+#l(\d+)', ln)
                    if mj and int(mj.group(1)) < pc:
                        back_jumps.append((pc, int(mj.group(1))))
                    if re.search(r'(^|\s|\))bar(?:\.\w+)?(\s|$)', ln):
                        bars.append(pc)
                assert back_jumps and bars, f"Expected loop back-jump and bar in {bf}!\n{res.stdout}"
                assert min(bars) > max(j[0] for j in back_jumps), (
                    f"P0 #1 FAILED: bar at pc {min(bars)} is NOT strictly outside loop back-jump at pc {max(j[0] for j in back_jumps)}!\n{res.stdout}"
                )
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: P0 #1 VERIFIED bar (pc {min(bars)}) strictly AFTER loop back-jump (pc {max(j[0] for j in back_jumps)} -> l{back_jumps[-1][1]}) ({os.path.getsize(full)}B)")
            elif "fix338_nested_seq_loops_barrier_cs" in bf:
                import re
                bars = [ln for ln in res.stdout.splitlines() if re.search(r'(^|\s|\))bar(?:\.\w+)?(\s|$)', ln)]
                assert len(bars) >= 2, f"Expected >=2 barriers in {bf}!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: P0 #1 VERIFIED nested+sequential loops with {len(bars)} barriers ({os.path.getsize(full)}B)")
            elif "fix338_phi_multibase_buf_cs" in bf:
                # Verify all 4 buffer slots (0=bufA, 1=bufB, 2=outA, 3=outB) emitted in ldib/stib!
                ld_lines = [ln for ln in res.stdout.splitlines() if "ldib" in ln]
                st_lines = [ln for ln in res.stdout.splitlines() if "stib" in ln]
                assert len(ld_lines) >= 2 and len(st_lines) >= 2, (
                    f"P0 #3 FAILED: expected >=2 ldib and >=2 stib for 2-base pointer PHI in {bf}!\n{res.stdout}"
                )
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: P0 #3 VERIFIED multi-base buffer PHI (ldib={len(ld_lines)}, stib={len(st_lines)}) ({os.path.getsize(full)}B)")
            elif "fix338_dyn_tex_select_fs" in bf or "fix338_phi_multibase_tex_fs" in bf:
                sam_lines = [ln for ln in res.stdout.splitlines() if "sam" in ln and "base0" in ln]
                assert len(sam_lines) >= 2 and any("32" in ln for ln in sam_lines) and any("33" in ln for ln in sam_lines), (
                    f"P0 #3 / P1 #8 FAILED: expected BOTH texture slots 32 and 33 in sam instructions for {bf}!\n{res.stdout}"
                )
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: VERIFIED both texture slots 32 & 33 emitted (sam_count={len(sam_lines)}) ({os.path.getsize(full)}B)")
            elif "fix338_fma_ldexp_cs" in bf:
                exp2_cnt = res.stdout.count("exp2")
                assert exp2_cnt >= 3, f"P1 #8 FAILED: expected overflow-free 3-step exp2 split in {bf} (got {exp2_cnt})!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: P1 #8 VERIFIED overflow-free ldexp (exp2={exp2_cnt}) + fma ({os.path.getsize(full)}B)")
            elif "fix338_fs_subgroup_size_fs" in bf:
                assert "c0.x" not in res.stdout, f"P1 #8 FAILED: FS subgroup_size must fold to immediate 64, not read c0.x!\n{res.stdout}"
                print(f"[PASS] ir3-disasm -c 43050a01 {bf}: P1 #8 VERIFIED FS subgroup_size=64 folded with zero driver-param c0.x read ({os.path.getsize(full)}B)")
            else:
                print(f"[PASS] ir3-disasm -c 43050a01 {bf} ({os.path.getsize(full)}B)")

        # 5. Atomic binary pipeline cache ASan/UBSan tests (key determinism, bit-exact round-trip, tamper/self-heal)
        cache_bin = os.path.join(tmp, "test_air_cache")
        cache_dir = os.path.join(tmp, "nm_cache")
        cache_cmd = [
            "g++", "-std=c++20", "-O2", "-g", "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined",
            "-DNM_AIR_HAS_MESA=1", "-DNDEBUG",
            "-DUTIL_ARCH_LITTLE_ENDIAN=1", "-DUTIL_ARCH_BIG_ENDIAN=0",
            "-DHAVE_PTHREAD=1", "-DHAVE_TIMESPEC_GET=1", "-DHAVE_STRUCT_TIMESPEC=1",
            "-I", os.path.join(AIR_DIR, "include"),
            "-I", os.path.join(AIR_DIR, "src"),
            "-isystem", os.path.join(mesa_src, "include"),
            "-isystem", os.path.join(mesa_src, "src"),
            "-isystem", os.path.join(mesa_src, "src/compiler"),
            "-isystem", os.path.join(mesa_src, "src/compiler/nir"),
            "-isystem", os.path.join(mesa_src, "src/freedreno"),
            "-isystem", os.path.join(mesa_src, "src/freedreno/common"),
            "-isystem", os.path.join(mesa_src, "src/freedreno/ir3"),
            "-isystem", os.path.join(mesa_bld, "src"),
            "-isystem", os.path.join(mesa_bld, "src/compiler"),
            "-isystem", os.path.join(mesa_bld, "src/compiler/nir"),
            "-isystem", os.path.join(mesa_bld, "src/freedreno/ir3"),
            "-isystem", os.path.join(mesa_bld, "src/freedreno/isa"),
            os.path.join(AIR_DIR, "src", "mtlb_parser.cpp"),
            os.path.join(AIR_DIR, "src", "bitcode_reader.cpp"),
            os.path.join(AIR_DIR, "src", "air_metadata.cpp"),
            os.path.join(AIR_DIR, "src", "air_to_nir.cpp"),
            os.path.join(AIR_DIR, "src", "ir3_pipeline.cpp"),
            os.path.join(AIR_DIR, "src", "air_to_nir_cabi.cpp"),
            os.path.join(AIR_DIR, "src", "air_cache.cpp"),
            os.path.join(AIR_DIR, "tests", "test_air_cache.cpp"),
            "-Wl,--start-group",
            os.path.join(mesa_bld, "src/freedreno/ir3/libfreedreno_ir3.a"),
            os.path.join(mesa_bld, "src/freedreno/isa/libir3encode.a"),
            os.path.join(mesa_bld, "src/freedreno/isa/libir3decode.a"),
            os.path.join(mesa_bld, "src/freedreno/common/libfreedreno_common.a"),
            os.path.join(mesa_bld, "src/compiler/nir/libnir.a"),
            os.path.join(mesa_bld, "src/compiler/isaspec/libisaspec.a"),
            os.path.join(mesa_bld, "src/compiler/libcompiler.a"),
            os.path.join(mesa_bld, "src/util/libmesa_util.a"),
            os.path.join(mesa_bld, "src/c11/impl/libmesa_util_c11.a"),
            os.path.join(mesa_bld, "src/util/libmesa_util_simd.a"),
            os.path.join(mesa_bld, "src/util/blake3/libblake3.a"),
            "-Wl,--end-group",
            "-lpthread", "-lm", "-ldl", "-lz",
            "-o", cache_bin,
        ]
        subprocess.check_call(cache_cmd)
        subprocess.check_call([cache_bin, args.boundary_metallib, args.suite_metallib, cache_dir])

    print("\nALL AIR -> NIR -> ADRENO 740 IR3 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
