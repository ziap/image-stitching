# Panorama Stitching

CSC14120 Parallel Programming, final project. Two overlapping photos taken
from the same spot go in; one stitched panorama comes out.

```
image A ─┐ 1 preprocess → 2 detect → 3 describe ─┐
         │                                       ├─ 4 match → 5 RANSAC → 6 warp + blend → panorama
image B ─┘ 1 preprocess → 2 detect → 3 describe ─┘
```

Stages 1–3 run on each image independently; stages 4–6 need both. Every
version of the program implements the same methods with the same parameters
(all in [`src/common.h`](src/common.h)), so their timings are comparable.

| Version | Status |
|---|---|
| V0, sequential C++ (reference) | done |
| V1, basic CUDA | stages 1, 2 and 6b on the GPU; 3 to 5 still on the CPU |
| V2, description and matching on the GPU | done: only RANSAC and the warp setup are left on the CPU |
| V3, reused memory | done: V2 with device buffers and the panorama's host memory kept between runs, and page-locked input images |
| V4, fewer launches | done: V3 with one sort for every level of both images, and overlapped uploads |
| V5, less work in detection | done: V4 with Harris scores and local maxima computed for FAST corners only |

## Walkthrough on the indoor pair

Every image below is produced by the V0 code itself
([`tools/render_stages.cpp`](tools/render_stages.cpp) calls V0's stage
functions) on [`test-images/small/img5.jpg`](test-images/small/img5.jpg) and
[`img6.jpg`](test-images/small/img6.jpg), 1280×720 each.

![Input pair](test-images/demo-stages/00_input.jpg)

### 1. Preprocessing

- **Grayscale:** BT.601 luma in 8-bit fixed point, `(77·R + 150·G + 29·B + 128) >> 8`.
- **Blur:** 11-tap binomial filter `[1 10 45 120 210 252 210 120 45 10 1] / 1024` (σ ≈ 1.58), applied as a horizontal pass, then a vertical pass, each rounded back to 8 bits. Pixels beyond the edge repeat the edge pixel.
- **Scale pyramid:** 8 levels, each the previous (unblurred) level shrunk by 5/4, down to 1/4.77 of the original. 5/4 is the one ratio near ORB's usual 1.2 with exact integer bilinear weights. Every 5 source pixels become 4, and output pixel `4k + j` samples between source pixels `5k + j` and `5k + j + 1` with weights `(7 − 2j, 1 + 2j) / 8`, which keeps pixel centers aligned. In 2D the weights sum to 64, so each pixel is `(Σ w·p + 32) >> 6`, rounded once.
- **Both are kept, on every level:** the unblurred image feeds keypoint detection; the blurred one feeds the descriptors.

All arithmetic is integer, so GPU versions can match V0 byte for byte.

![Grayscale vs blurred, 3× zoom](test-images/demo-stages/01_preprocess.jpg)
*A 3× zoomed crop of image A: grayscale (left), blurred (right).*

### 2. Keypoint detection

1. **FAST-9:** a pixel is a candidate if 9 contiguous pixels on the radius-3 circle around it are all brighter or all darker than it by more than 12. Checking the 4 compass points first rejects most pixels early.
2. **Harris score:** Sobel gradients summed over a 7×7 window; k = 1/25 exactly, so the score is the integer `25·(A·B − C²) − (A + B)²`. Only positive scores (corners, not edges) are kept.
3. **Non-maximum suppression:** keep a candidate only if it beats every other corner in its 9×9 window. Ties are broken by raster order. A window wider than 3×3 stops dense clusters from taking a level's whole share, and the matches that spread out keep H accurate far from the overlap.
4. **Top-K per level:** each level keeps its best candidates, ordered by (score desc, y, x) so every version gets the same list. Level shares follow level area (ratio 16/25 per level, as in ORB): 740, 474, 303, 194, 124, 79, 50 and 36 of the 2000. A level that has fewer candidates than its share passes the rest on to the next level.

All of this runs on every pyramid level. Keypoints stay at least 32 px from their level's border, and are mapped back to full-size coordinates, `(x + 0.5)·1.25^l − 0.5`, only for RANSAC. Since the windows are fixed in pixels, a keypoint on level l uses a window that covers 1.25^l times more of the scene. Without that, a 4K image's windows see only a quarter of the scene they see at 1080p, which isn't enough on the night scene. This pair yields 2000 and 2000 keypoints.

![Keypoints](test-images/demo-stages/02_keypoints.jpg)
*Circle size grows with the pyramid level the keypoint was found on.*

### 3. Description (ORB)

- **Orientation:** the intensity centroid over a radius-15 disc, `atan2(Σ y·I, Σ x·I)`. It's rounded to one of 30 bins of 12°, using integer cross products against precomputed bin boundaries (no `atan2`).
- **Rotated BRIEF:** 256 point-pair tests `I(p) < I(q)` on the blurred image, with the pattern rotated to the keypoint's bin. Each descriptor is 32 bytes.
- **Per level:** both run on the blurred image of the keypoint's own pyramid level.
- **The pattern:** Gaussian point pairs (BRIEF's "G II" layout, σ = 31/5) inside the radius-15 circle, drawn from a seeded generator ([`src/rng.h`](src/rng.h), seed `kBriefSeed`).
  - All 30 rotated copies are generated at build time by [`tools/gen_brief_pattern.cpp`](tools/gen_brief_pattern.cpp) into `generated/brief_pattern.h`.
  - Rotations round symmetrically, so rotating an image by 180° gives exactly the same descriptors.

![Orientation per keypoint](test-images/demo-stages/03_orientation.jpg)
*Image A's keypoints with their orientation (red tick), drawn at full-size scale.*

![BRIEF tests of one keypoint](test-images/demo-stages/03_brief_pattern.jpg)
*The strongest keypoint's patch, 12× enlarged, with its first 64 of 256 tests:
green sets the bit (`I(p) < I(q)`), red clears it.*

### 4. Matching

- **Distance:** brute-force nearest neighbor by Hamming distance (`popcount(a ^ b)` over 8 words), both A→B and B→A.
- **A match must pass all three:**
  - Lowe's ratio test, best < 0.8 × second best, computed in integers as `best·5 < second·4`;
  - best ≤ 64 bits;
  - cross-check: B's nearest neighbor is the same point in A.

433 matches here.

![Matches](test-images/demo-stages/04_matches.jpg)

### 5. Homography (RANSAC)

- **Samples:** 2000 hypotheses, each from 4 distinct matches. All samples are drawn up front from the seeded generator (`kRansacSeed`), so every version tests the same hypotheses.
- **Fit:** DLT with h₃₃ = 1 in Hartley-normalized coordinates, solved by Householder QR in single precision. The same solver handles both the exact 4-point case and the least-squares refit.
- **Scoring:** a match is an inlier within 3 px. The hypothesis with the most inliers wins (the earliest on a tie). It's then refit on all its inliers. Fewer than 12 inliers means no panorama.

358 of the 433 matches are inliers (green); the outliers are red.

![RANSAC inliers and outliers](test-images/demo-stages/05_ransac.jpg)

### 6. Warping and blending

#### Planar vs. cylindrical projection

The homography H maps B into A's image plane. That plane is the obvious canvas
(**planar** projection), but straight-ahead rays and rays toward the edge hit
it unevenly: a ray at angle θ lands at `x = f·tan θ`, so content stretches more
and more toward the sides. A **cylinder** around the camera spaces equal
angles equally (`u = f·θ`), which keeps the scale constant across the
panorama.

![Planar vs cylindrical surfaces](test-images/demo-stages/projection.svg)

Going cylindrical needs the camera, not just H. For a camera that only
rotates, `H = T_A · K · R · K⁻¹ · T_B⁻¹`, where `K = diag(f, f, 1)` and `T` moves
the origin to the image center:

1. **Focal length:** `M = K⁻¹ H' K` must be a scaled rotation, so its first two columns, and its first two rows, are orthogonal and of equal length. Each pair of constraints gives f² in closed form (Shum & Szeliski; OpenCV's `focalsFromHomography` uses the same formulas). f must give a horizontal field of view between about 11° and 120°.
2. **Rotation:** `R = K⁻¹ H' K`, scaled to det 1 and orthonormalized.
3. **Model check:** the camera model must reproduce H. For each of B's corners, the ray H implies and the ray the camera implies (R times B's own ray) may differ by at most 5% of the image width, measured as f times the angle between them. An angle doesn't grow with perspective the way a distance in A's image plane does, so large rotations aren't penalized. Otherwise, for example when the two shots used different zoom, the panorama falls back to planar.
4. **Mapping:** canvas pixel `(u, v)` is the ray `d = (sin(u/f), v/f, cos(u/f))` in A's camera frame. It lands in A at `f·(dₓ, d_y)/d_z + c_A`, and in B at `H⁻¹` applied to that point. B goes through H rather than through `R`: the camera model only approximates H (step 3 allows a few percent), and using it to place B visibly doubled the overlap.

For this pair, f = 1302 px (a 52.3° horizontal field of view), and the model
check passes.

The same images with a 64 px grid drawn on them (yellow on A, cyan on B), warped both ways:

![Planar mapping of a grid](test-images/demo-stages/06_grid_planar.jpg)
*Planar: A is unchanged and B becomes a trapezoid that flares out to the right.*

![Cylindrical mapping of a grid](test-images/demo-stages/06_grid_cylindrical.jpg)
*Cylindrical: vertical lines stay vertical, horizontal lines bend gently, and
B keeps its scale.*

On this pair, black padding drops from 17.4% of the canvas (planar) to 5.9%
(cylindrical). OpenCV's spherical stitcher also leaves 5.3%.

#### Sampling and blending

- **Sampling:** every canvas pixel is pulled back into A and into B (a gather, so there are no holes) and sampled bilinearly.
- **Blending:** where both images cover a pixel, B's weight is `smoothstep(d_B / (d_A + d_B))`, where d_X is the distance (+1) to image X's own border. Each image fades out toward its edges, with zero slope at both ends of the overlap. That also hides the two photos' exposure difference.
- **Safety cap:** a canvas larger than 4× A's area means a broken homography.

![Coverage and blend weights](test-images/demo-stages/06_weights_cylindrical.jpg)
*Blue: A only. Orange: B only. Blended in between, by B's weight.*

![Cylindrical panorama](test-images/demo-stages/07_panorama.jpg)
*Final panorama (cylindrical), 1667×742.*

![Planar panorama](test-images/demo-stages/07_panorama_planar.jpg)
*The same pair with the planar fallback, for comparison, 2042×942.*

## Building

Requirements:
- Linux.
- `clang++` 16+ or `g++` 13+ (C++20, including `<format>`).
- No other dependencies: stb_image and stb_image_write are vendored in `vendor/`.
- For the GPU versions: an NVIDIA GPU (Turing or newer, so at least a T4) and `nvcc` from CUDA 12 or newer. Without `nvcc`, `build.sh` builds V0 only. Set `NVCC` if it isn't on the `PATH`.

```sh
./build.sh              # c++ by default (g++ on Ubuntu and Colab)
CXX=clang++ ./build.sh  # or clang++
```

`build.sh` does this, in order:
1. Compiles and runs `tools/gen_brief_pattern.cpp`, which writes `generated/brief_pattern.h`.
2. Builds `build/stitch` and `build/verify`, with the CUDA versions if there's an `nvcc`.
3. Builds `build/render_stages`, `build/profile_v0` and, with `nvcc`, `build/profile_gpu`.

## Running

```sh
./build/stitch <left_image> <right_image> <output_image> --version <0..> [--runs N]
```

- **Images:** image B (right) is warped onto image A's frame.
- **Output format:** set by the extension: `.png`, `.jpg` or `.bmp`.
- **Timing:** one untimed warm-up run, then the average and minimum over `--runs` runs (default 5). Loading and saving are excluded.

```sh
$ ./build/stitch test-images/small/img5.jpg test-images/small/img6.jpg pano.jpg --version 0
version 0: 1280x720 + 1280x720 -> 1667x742, avg 137.507 ms, min 136.691 ms over 5 runs
```

To regenerate this README's illustrations:

```sh
./build/render_stages test-images/small/img5.jpg test-images/small/img6.jpg test-images/demo-stages
```

## Profiling V0

```sh
./build/profile_v0 <image_a> <image_b> [--runs N] [--plan 1,2,3,4,5,6b]
```

It runs `stitch_v0`'s stages one by one: one untimed warm-up, then the average and minimum time per stage over `--runs` runs (default 5), timed with `std::chrono::high_resolution_clock`. Image loading is excluded. It prints a Markdown table, ready to paste, plus `stitch_v0`'s own end-to-end time as a check that the stages cover everything.

- **Stage 6 is split:** 6a is the host-side setup (camera estimate, canvas bounds, sin/cos tables) and 6b the per-pixel warp and blend.
- **Amdahl estimate:** `--plan` lists the stages you intend to accelerate (default: all but 6a). Their share p of V0's time gives the bound 1 / (1 − p) on end-to-end speedup.

Run it once per resolution:

```sh
for sz in small medium large; do ./build/profile_v0 test-images/$sz/img5.jpg test-images/$sz/img6.jpg; done
```

## V1: basic CUDA

One kernel per step, one thread per pixel or candidate, everything in global memory. It covers the three stages that take 94–98% of V0's time: preprocessing, detection, and warp + blend. Description, matching and RANSAC still run V0's CPU code ([`src/cpu_stages.h`](src/cpu_stages.h)), so V1 copies the keypoints and the blurred pyramid back to the host. The kernels are in [`src/gpu_stages.h`](src/gpu_stages.h), which later versions reuse.

- **Prefix sum:** a single launch. Each block scans a 2048-element chunk in shared memory, publishes its sum, then looks back over earlier chunks for the sum of everything before it (decoupled look-back). Blocks take their chunk from an atomic counter, so the chunks they wait for have always started.
- **Collecting keypoints:** local maxima are flagged, the prefix sum turns flags into output positions, and each flagged pixel writes itself there. The list comes out in raster order.
- **Top-K:** a binary radix sort, one bit per pass. The prefix sum of a bit's flags gives every key's new position: keys with the bit set go first. The sort is stable and its input is in raster order, so sorting by score alone reproduces V0's (score, y, x) order. 56 passes cover the largest possible score.
- **Same result as V0, byte for byte:** stages 1 and 2 are integer. Warping runs the same source as V0 ([`src/geometry.h`](src/geometry.h)), compiled with `-fmad=false`.

```sh
./build/verify <image_a> <image_b>   # compares every version with V0
```

## V2: description and matching on the GPU

**Why:** on a Tesla T4, V1 spent 48 ms, 70 ms and 58 ms (small, medium, large) describing and matching on the CPU, out of 79, 101 and 153 ms, plus up to 12 ms copying the blurred pyramids to the host for it.

- **Description:** one thread per keypoint finds its orientation, and a second kernel runs its 256 tests on its level's blurred image.
- **Matching:** one thread per descriptor compares it with all of the other image's, counting bits with `__popc`, in both directions. One thread per descriptor of A then applies the distance limit, ratio test and cross-check, and V1's prefix sum packs the matches in order.
- **Still on the CPU:** RANSAC, which needs only the keypoints and the matches (about 100 kB), and the warp setup.

Everything is integer, so the result still equals V0's byte for byte.

## V3: reused memory

**Why:** on a Tesla T4, V2 spent 8.5 ms, 12.7 ms and 46.4 ms (small, medium, large) allocating device memory and copying the images, out of 30, 37 and 83 ms. All its kernels together took 21 ms at large.

- **Device memory:** V2 makes and frees 79 buffers per run. V3 takes them from a pool that keeps every block for the next request of the same size, so from the second run on it allocates nothing.
- **Panorama:** V2 copies it into newly allocated host memory. At large, panoramas of up to 32 MB took 7–8 ms and bigger ones 22–32 ms. 32 MiB is where `malloc` starts getting fresh pages from the system every time, so the likely cost is mapping those pages during the copy. V3 copies into page-locked memory, which returns to the pool when the caller drops the panorama.
- **Input images:** they are copied into page-locked memory after loading, so the GPU reads them directly. From ordinary memory, uploading the 4K pair took 11 ms (4.5 GB/s); the page-locked panorama already downloads at 13 GB/s.
- **That copy isn't timed:** it belongs to loading, which the benchmark excludes. `profile_gpu` prints what it costs. It only pays off if the images are stitched more than once, or could be decoded straight into page-locked memory.
- **Only repeated runs gain:** the first run of a process still allocates everything, and page-locked memory is slower to allocate. The benchmark excludes it as the warm-up.

The kernels are V2's.

## V4: fewer launches, overlapped uploads

**Why:** on a Tesla T4, V3's top-K sort took 8.2 ms, 9.3 ms and 10.3 ms (small, medium, large) out of 18, 23 and 45 ms. It made 3,600 of the 3,756 launches, most lasting a few microseconds. The CPU also waited for the GPU at each of the 16 levels to learn how many candidates to sort.

- **One sort:** each level of each image puts its candidates in its own slot. One download then gives all 16 counts, a kernel packs the candidates together, and they are sorted at once, with the level above the score in the key.
- **One launch per pass instead of four:** packing also counts, for every bit, the keys that have it set. A pass then knows where the zeros start, so the flags, their prefix sum and the move to the new positions fit in one kernel (the idea of Onesweep, with 1-bit digits). One clear covers every pass.
- **Fewer passes:** bits above the largest score found are skipped.
- **Overlapped uploads:** both images are uploaded on a second stream. The GPU preprocesses A while B is still arriving, and events make each image's kernels wait only for its own upload.

## V5: detection on FAST corners only

**Why:** on a Tesla T4, V4's detection kernels without the sort took 1.7 ms, 3.6 ms and 13.7 ms (small, medium, large) out of 8.5, 12.4 and 28.9 ms, the largest cost at large. Five kernels visited every pixel of every level, passing maps of 4 to 8 bytes per pixel between them, but only FAST corners can become keypoints.

- **Corner list:** the FAST kernel also runs the prefix sum and writes the corners' positions, in raster order. Most pixels are rejected after 4 of the circle's 16 pixels: an arc of 9 contains one of every two opposite ones.
- **Harris and local maxima on the list:** one thread scores a corner, then a kernel tests each corner against neighboring corners and packs the maxima, again with the prefix sum inside.
- **Cost:** the CPU waits for the numbers of corners before launching the second part, and the lists need memory for the case where every pixel is a corner.

## Profiling the GPU versions

```sh
./build/profile_gpu <image_a> <image_b> --version N [--runs N] [--csv PREFIX]
nsys profile --trace=cuda,nvtx -o v2 ./build/profile_gpu <image_a> <image_b> --version 2 --nsys
```

It reports time per stage, per kernel, for copies and for allocation. Timers disturb what they measure, so end-to-end, per-stage and per-kernel times come from separate runs; the header of [`tools/profile_gpu.cu`](tools/profile_gpu.cu) has the details.

[`notebooks/profile.ipynb`](notebooks/profile.ipynb) does it all on Colab: builds, verifies, profiles every version on the team's photos, and packs the results into `profile_report.zip`.

## Results so far (V0)

The indoor pair, end to end. Single thread, AMD Ryzen 5 5600G, clang 21,
`-O3`, average of 5 runs:

| Input | Panorama | V0 time |
|---|---|---|
| 1280×720 | 1667×742 | 138 ms |
| 1920×1080 | 2493×1111 | 280 ms |
| 3840×2160 | 4971×2220 | 1086 ms |

Per-stage timings and the CUDA versions are next.

## Test images

[`test-images/`](test-images/) holds three pairs (beach, Quebec City,
indoor), each at 1280×720, 1920×1080 and 3840×2160. Pairs are `img1`+`img2`,
`img3`+`img4` and `img5`+`img6`; the odd image is A.
- **Licenses:** sources, authors and licenses are in [`test-images/SOURCES.md`](test-images/SOURCES.md). Most are CC BY-SA 3.0, which requires crediting the author.
- **Beach pair:** its two photos were taken at different zoom (18 mm and 24 mm), so the camera-model check rejects the cylindrical projection and it stitches planar.

## Project layout

```
src/common.h          shared types and every algorithm parameter
src/geometry.h        homography, projection and blending math shared by every version
src/rng.h             seeded generator shared by the app and the tools
src/cpu_stages.h      stages 3 to 5 on the CPU, used by V0 and V1
src/cuda_util.h       CUDA buffers, copies, launches and profiling hooks
src/v0.{h,cpp}        V0: sequential reference implementation
src/gpu_stages.h      V1's kernels for stages 1, 2 and 6b, prefix sum and radix sort
src/gpu_features.h    V2's kernels for stages 3 and 4
src/gpu_batched.h     V4's sort, overlapped uploads and pipeline
src/v1.{h,cu}         V1: basic CUDA
src/v2.{h,cu}         V2: V1 plus description and matching on the GPU
src/v3.{h,cu}         V3: V2 with memory reused between runs and page-locked inputs
src/v4.{h,cu}         V4: V3 with one sort for both images and overlapped uploads
src/v5.{h,cu}         V5: V4 with detection on FAST corners only
src/versions.h        table of every version
src/main.cpp          command line, image I/O, version dispatch, timing
tools/                BRIEF pattern generator, README stage renderer, verifier, profilers
notebooks/            Colab profiling notebook
generated/            build output: brief_pattern.h (gitignored)
vendor/               stb_image, stb_image_write (pinned)
test-images/          test pairs, sources, README illustrations
```

## References

- E. Rosten, T. Drummond. *Machine learning for high-speed corner detection.* ECCV 2006. (FAST)
- C. Harris, M. Stephens. *A combined corner and edge detector.* Alvey Vision Conference 1988.
- M. Calonder, V. Lepetit, C. Strecha, P. Fua. *BRIEF: Binary Robust Independent Elementary Features.* ECCV 2010.
- E. Rublee, V. Rabaud, K. Konolige, G. Bradski. *ORB: An efficient alternative to SIFT or SURF.* ICCV 2011.
- D. Lowe. *Distinctive image features from scale-invariant keypoints.* IJCV 2004. (ratio test)
- M. Fischler, R. Bolles. *Random sample consensus.* CACM 1981. (RANSAC)
- R. Hartley. *In defense of the eight-point algorithm.* PAMI 1997. (coordinate normalization)
- G. Golub, C. Van Loan. *Matrix Computations*, 4th ed., §5.3. (Householder QR; the same scheme as mpmath's `linalg.householder`)
- H.-Y. Shum, R. Szeliski. *Construction of panoramic image mosaics with global and local alignment.* IJCV 2000. (focal length from a homography)
- R. Szeliski. *Computer Vision: Algorithms and Applications*, 2nd ed., 2022.
- A. Adinets, D. Merrill. *Onesweep: A faster least significant digit radix sort for GPUs.* arXiv:2206.01784, 2022.
- D. Merrill, M. Garland. *Single-pass parallel prefix scan with decoupled look-back.* NVIDIA NVR-2016-002, 2016.
- W. D. Hillis, G. L. Steele. *Data parallel algorithms.* CACM 1986. (scan within a block)
- G. Blelloch. *Prefix sums and their applications.* CMU-CS-90-190, 1990. (compaction, radix sort split)
- OpenCV, `cv::detail::focalsFromHomography` and `cv::Stitcher`, used for comparison.
- S. Barrett, [stb](https://github.com/nothings/stb) image libraries (public domain).
