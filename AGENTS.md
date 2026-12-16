# AGENTS.md

CUDA panorama stitcher (course project, see `requirements.pdf`). Build with `./build.sh`; binary is `build/stitch`.

## C++ style

- C++20. No C++23 features (Colab's GCC 13 lacks `<print>`); print with the local `println(FILE*, fmt, ...)` helper built on `std::format`.
- Use `auto` whenever possible, including trailing return types: `auto f(int32_t x) -> uint8_t`, `auto main(int argc, char** argv) -> int`, `using Fn = auto (*)(T) -> R;`.
- Initialize structs with designated initializers: `auto img = GrayImage{.width = w, .height = h, .buffer = ...};`
- Non-owning string parameters are `std::string_view`. Use `const char*` only when the value is passed to a C API that needs a null-terminated string (stb, `fopen`).
- Use `std::string_view` members (`starts_with`, `ends_with`, `==`) instead of `strcmp`/`strlen`.
- Owning buffers are `std::unique_ptr<T[]>`; allocate with `std::make_unique_for_overwrite` when every element is written next, `std::make_unique` when zeroing is needed.
- Use explicitly sized integers (`uint8_t`, `uint32_t`, `uint64_t`, `int32_t`, ...) instead of `size_t`, `unsigned`, `int`, `long`, except where an external signature requires them (`main`, stb).
- Compute buffer offsets in `uint64_t` to avoid 32-bit overflow on 4K images.
- Cast primitives C-style, `(T)x`, not `T(x)` or `T{x}`. Typed literals stay `T{0}`.
- Cast only when an implicit conversion isn't enough: to set an `auto` variable's type, to widen before arithmetic that could overflow, in braced initializers (narrowing is an error), or to avoid a warning such as signed/unsigned comparison.
- Internal helpers go in an anonymous namespace; headers expose only the public entry point (`geometry.h` is the exception: shared `inline` functions).
- Code must compile without warnings under `build.sh` flags with both `clang++` and `g++`.

## Project structure

- `src/common.h`: shared types (`Image<Storage>`, `ImageView`, `OwnedImage`, `GrayImage`, `StitchFn`) and every algorithm parameter.
- `src/geometry.h`: the floating-point part of stages 5 and 6, shared by every version so their results match bit for bit. `STITCH_HD` functions also run in CUDA kernels: only `+ - * /` and `sqrt` there, never `hypot`, `sin`, `pow`... Stages 1-4 are integer and each version has its own.
- Each version `vN` lives in `src/vN.{h,cpp}` (or `.cu`) and exposes exactly `auto stitch_vN(ImageView images[2]) -> std::optional<OwnedImage>` (empty when no panorama can be made). Register it in `kVersions` in `src/versions.h`.
- `src/cpu_stages.h`: stages 3 to 5 on the CPU, used by V0 and by any version that hasn't moved them to the GPU.
- `src/cuda_util.h`: every CUDA allocation, copy and launch goes through its helpers, which report to a `Probe`; otherwise profilers miss it. Kernels run on the default stream; a copy on another stream goes through `upload_async` so its events are recorded there. Setting `probe.pool` makes a run take its buffers from a `MemoryPool` (V3, V4). Kernels are declared `__global__ void` (no trailing return type).
- `tools/verify.cpp` compares every version with V0. Run it on every pair after changing any version.
- `src/gpu_stages.h`: V1's kernels for stages 1, 2 and 6b, the prefix sum and the radix sort. `src/gpu_features.h`: V2's for stages 3 and 4. A version that replaces one of them defines its own; don't change what these do, or earlier versions change too.
- V3 has no kernels: it runs `stitch_v2` with a memory pool. Timing loops must drop the previous panorama before the next run, outside the timer, so its page-locked memory can be reused.
- Programs call `place_inputs` (`versions.h`) after loading, untimed, and pass its `views` to the version. A version that wants its inputs in other memory sets `place_input` in `kVersions`.
- GPU versions also expose `stitch_vN(images, probe)` for `tools/profile_gpu.cu`; add new ones to its `kProbedVersions`, and to `VERSIONS` in `notebooks/profile.ipynb`.
- `tools/analyze_profile.py` parses the output of `profile_v0` and `profile_gpu` and groups kernels by the names given to `launch`, so change them together.
- `notebooks/report.ipynb` is the final report. Text in it must not state a measured number unless an output cell shows it; cells marked "TO FILL IN" wait for a Colab run. It shows excerpts of the source by their first and last lines (`show_code`), so re-run it after changing those.
- `vendor/` holds stb headers, pinned to commit `c16853e` (newer master breaks `stbi_write_*`). Don't update them from master. They are included with `-isystem`, so don't fix their warnings.
- `generated/brief_pattern.h` (gitignored) is written on every build by `tools/gen_brief_pattern.cpp`, which `build.sh` compiles and runs. Its output depends only on `kBriefSeed` in `common.h`; never edit it by hand.
- `src/rng.h` (`Generator`) is the one seeded RNG for the app and tools. Anything random (pattern, RANSAC sampling) draws from it with a seed in `common.h`, never from `rand()` or `<random>`.
- `tools/render_stages.cpp` includes `src/v0.cpp` to draw the report's per-stage illustrations; the report runs it. When a V0 stage changes, check that it still builds and draws the right thing. `test-images/demo-stages/projection.svg` is drawn by hand and used by the report.
- `README.md` covers only how to build and run. Explanations and results belong in the report.
- `tools/profile_v0.cpp` also includes `src/v0.cpp` and repeats `stitch_v0`'s stage sequence with a timer per stage. When `stitch_v0` changes, update it to match; its end-to-end check shows any drift.
- Keep `.clangd` flags in sync with `build.sh`.

## Algorithm rules

- Every version uses the same methods and parameters. Parameters live in `common.h` only, never as literals in a version.
- Prefer integer / fixed-point arithmetic so GPU versions match V0 byte for byte; verify new stages against V0 (or an independent reference) by exact comparison.
- Images are interleaved 8-bit RGB (`kChannels = 3`); grayscale images are one byte per pixel.
- Test data is in `test-images/{small,medium,large}/imgN.jpg`; pairs are (1,2), (3,4), (5,6), odd = left/A. Keep `test-images/SOURCES.md` (license attribution).
