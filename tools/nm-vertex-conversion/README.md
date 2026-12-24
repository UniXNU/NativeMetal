# Legacy GL vertex conversion probe

This probe tests numeric vertex input conversion without Skia, fonts or textures.
It prints the actual renderer and checks all 16 output pixels for each draw.

Build on macOS:

```sh
clang++ -std=c++17 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  main.cpp -framework OpenGL -o vertex-conversion
./vertex-conversion
./vertex-conversion software
```

Both runs must pass all six cases: unsigned short, float, signed short with a
negative value, unsigned int, normalized unsigned short, and unsigned short again.
The first, second, fourth and sixth cases must read RG=(41,42), the negative case
RG=(23,106), and the normalized case RG=(0,255), with at most one byte of rounding.
All GL errors must be zero. Run with the original and candidate driver on Adreno;
a pass on an Apple GPU only validates the probe's reference behavior.

The candidate preserves AIR float/half input classification in reflection and
sets VFD FLOAT for integer storage consumed by floating-point inputs. Integer
shader inputs keep the original VFD mode. Shader cache format 13 / AIR C ABI 7
prevent old entries from supplying reflection without this classification.
`NM_TRACE_VERTEX_CONVERSION=1` enables a bounded pipeline-creation diagnostic
showing the Metal attribute, format, packed destination and float-input flag.
Binning shaders receive their own reflection-derived flag.

Host compiler/cache regression (from the NativeMetal repository):

```sh
python3 cpp/air-to-nir/tools/run_vertex_input_tests.py \
  --mesa-src "$NM_MESA_SRC" --mesa-build "$NM_MESA_BUILD"
```

Set these two variables to the pinned Mesa source and host compiler build.
The test requires Xcode's Metal Toolchain. It checks real float, half, uint and
int stage inputs at attribute 3 through AIR-to-IR3 compilation and a warm disk
cache under ASan/UBSan. PM4 emission tests also cover both input classes with
signed and unsigned 8-, 16- and 32-bit storage.
