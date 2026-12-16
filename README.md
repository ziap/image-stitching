# Panorama Stitching

CSC14120 Parallel Programming, final project. Stitches two overlapping photos taken from the same spot into one panorama, on the CPU (V0) or with CUDA (V1 to V4).

The algorithm, the optimizations and the results are in the report, [`notebooks/report.ipynb`](notebooks/report.ipynb).

**Presentation video:** *link to be added*

## Requirements

- **OS:** Linux.
- **Compiler:** `g++` 13+ or `clang++` 16+ (C++20 with `<format>`).
- **CUDA versions:** `nvcc` from CUDA 12 or newer, and an NVIDIA GPU of the Turing generation or newer. Tested on a Tesla T4 with CUDA 13.0. 4K images need about 400 MB of GPU memory.
- **Libraries:** none to install. stb_image and stb_image_write are in `vendor/`.

Without `nvcc`, only V0 is built. A Google Colab T4 runtime has everything.

## Build

```sh
git clone https://github.com/ziap/image-stitching
cd image-stitching
./build.sh
```

To choose the compilers: `CXX=clang++ NVCC=/path/to/nvcc ./build.sh`.

The programs are written to `build/`:

| Program | Purpose |
|---|---|
| `stitch` | stitches a pair |
| `verify` | compares every version's panorama with V0's |
| `profile_v0` | times V0's stages |
| `profile_gpu` | times a CUDA version's stages, kernels and copies (only with `nvcc`) |
| `render_stages` | draws what each stage does |

## Run

```sh
./build/stitch <left_image> <right_image> <output_image> --version <0|1|2|3|4> [--runs N]
```

- **Images:** the right image is warped onto the left one's frame. The output can be `.png`, `.jpg` or `.bmp`.
- **`--runs N`:** repeats the stitching N times and reports the average and minimum (default 5), after one untimed warm-up. Loading and saving are excluded.

| Version | |
|---|---|
| 0 | sequential C++ |
| 1 | basic CUDA |
| 2 | description and matching on the GPU too |
| 3 | reused, page-locked memory |
| 4 | fewer launches, overlapped uploads |

### Example

```sh
./build/stitch test-images/small/img5.jpg test-images/small/img6.jpg pano.jpg --version 4
```

Expected output: `pano.jpg`, 1667×742, the same for every version, and one line with the times, which depend on the machine:

```
version 4: 1280x720 + 1280x720 -> 1667x742, avg ... ms, min ... ms over 5 runs
```

If the photos don't overlap enough, it prints `no panorama` and exits with 1.

`test-images/` has three pairs (`img1`+`img2`, `img3`+`img4`, `img5`+`img6`; the odd one is the left image) in `small`, `medium` and `large`. Credits are in [`test-images/SOURCES.md`](test-images/SOURCES.md).

## Verify

```sh
./build/verify <left_image> <right_image>
```

Every line should say `OK` with 0 bytes different. It exits with 1 otherwise.

## Profile

```sh
./build/profile_v0 <left_image> <right_image> [--runs N]
./build/profile_gpu <left_image> <right_image> --version N [--runs N] [--csv PREFIX]
nsys profile --trace=cuda,nvtx -o trace ./build/profile_gpu <left_image> <right_image> --version N --nsys
```

## Notebooks

Open them in Google Colab, choose a T4 GPU runtime, then *Runtime → Run all*. They clone, build and download the photos themselves.

- [`notebooks/report.ipynb`](notebooks/report.ipynb): the project report.
- [`notebooks/profile.ipynb`](notebooks/profile.ipynb): measures every version and packs the results into `profile_report.zip`.
