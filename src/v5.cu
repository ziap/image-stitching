// Panorama stitcher, CSC14120 Parallel Programming final project.
// V5: V4 with detection on FAST corners only. V4's detection ran five kernels
// over every pixel of every level, passing maps of 4 to 8 bytes per pixel between
// them, although only FAST corners can become keypoints.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The tests themselves and the prefix sum: V1's (src/gpu_stages.h). Everything after the
//     candidates are found, and the uploads: V4's (src/gpu_batched.h).
//   - E. Rosten, T. Drummond. Machine learning for high-speed corner detection. ECCV 2006.
//     (rejecting most pixels after a few of the circle's)

#include "v5.h"

#include <algorithm>
#include <array>
#include <optional>

#include "cuda_util.h"
#include "gpu_batched.h"
#include "gpu_stages.h"

namespace {

// Whether the pixel could pass is_fast_corner, from 4 of the circle's 16
// pixels. An arc of 8 or more contains one of every two opposite pixels.
__device__ auto may_be_corner(const GrayView& img, const Tables* tables, int32_t x, int32_t y) -> bool {
  static_assert(kFastArc >= 8);
  const auto center = at(img, x, y);
  auto brighter = true, darker = true;
  for (auto k = int32_t{0}; k < 8; k += 4) {
    const auto* p = tables->fast_circle[k];
    const auto* q = tables->fast_circle[k + 8];
    const auto v = at(img, x + p[0], y + p[1]), w = at(img, x + q[0], y + q[1]);
    brighter = brighter && (v > center + kFastThreshold || w > center + kFastThreshold);
    darker = darker && (v < center - kFastThreshold || w < center - kFastThreshold);
  }
  return brighter || darker;
}

// FAST, the prefix sum of its result and the packing in one launch: lists the
// corners' positions in raster order and counts them. `is_corner` maps every
// pixel. `scratch` must be zeroed.
__global__ void list_corners_kernel(uint32_t n, GrayView img, const Tables* tables, uint8_t* is_corner,
                                    uint32_t* corners, uint32_t* count, uint32_t* scratch) {
  const auto chunk = take_chunk(scratch);
  const auto first = chunk * kScanChunk + threadIdx.x * kScanPerThread;
  auto found = uint32_t{0};  // bit k: pixel first + k is a corner
  auto sum = uint32_t{0};
  for (auto k = uint32_t{0}; k < kScanPerThread && first + k < n; ++k) {
    const auto i = first + k;
    const auto x = (int32_t)(i % img.width), y = (int32_t)(i / img.width);
    const auto corner =
        in_detection_area(img, x, y) && may_be_corner(img, tables, x, y) && is_fast_corner(img, tables, x, y);
    is_corner[i] = corner;
    found |= (uint32_t)corner << k;
    sum += corner;
  }

  auto to = sum_before(chunk, sum, scratch);
  for (auto k = uint32_t{0}; k < kScanPerThread; ++k)
    if (found >> k & 1) corners[to++] = first + k;
  if (first < n && n - first <= kScanPerThread) *count = to;  // this thread has the last pixel
}

// Writes the score of every listed corner to its pixel; other pixels keep
// whatever they held.
__global__ void corner_scores_kernel(uint32_t n, GrayView img, const uint32_t* corners, int64_t* scores) {
  const auto i = item_index();
  if (i >= n) return;
  const auto pixel = corners[i];
  scores[pixel] = harris_score(img, (int32_t)(pixel % img.width), (int32_t)(pixel / img.width));
}

// V1's local_maxima test for a corner. Only corners have a score to lose to.
__device__ auto is_local_maximum(uint32_t pixel, uint32_t width, const uint8_t* is_corner, const int64_t* scores)
    -> bool {
  const auto s = scores[pixel];
  if (s <= 0) return false;
  for (auto dy = -kNmsRadius; dy <= kNmsRadius; ++dy) {
    for (auto dx = -kNmsRadius; dx <= kNmsRadius; ++dx) {
      const auto other = (int64_t)pixel + (int64_t)dy * width + dx;
      if (!is_corner[other]) continue;
      const auto before = dy < 0 || (dy == 0 && dx < 0);
      const auto after = dy > 0 || (dy == 0 && dx > 0);
      if ((before && scores[other] >= s) || (after && scores[other] > s)) return false;
    }
  }
  return true;
}

// Packs the corners that are local maxima, still in raster order, dropping
// those past `capacity`. `scratch` must be zeroed.
__global__ void list_maxima_kernel(uint32_t n, uint32_t width, const uint32_t* corners, const uint8_t* is_corner,
                                   const int64_t* scores, uint32_t capacity, uint64_t* out_scores,
                                   uint32_t* out_pixels, SegmentStats* stats, uint32_t* scratch) {
  const auto chunk = take_chunk(scratch);
  const auto first = chunk * kScanChunk + threadIdx.x * kScanPerThread;
  auto found = uint32_t{0};  // bit k: corner first + k is a maximum
  auto sum = uint32_t{0};
  for (auto k = uint32_t{0}; k < kScanPerThread && first + k < n; ++k) {
    const auto is_max = is_local_maximum(corners[first + k], width, is_corner, scores);
    found |= (uint32_t)is_max << k;
    sum += is_max;
  }

  auto to = sum_before(chunk, sum, scratch);
  auto max_score = uint64_t{0};
  for (auto k = uint32_t{0}; k < kScanPerThread; ++k) {
    if (!(found >> k & 1)) continue;
    if (to < capacity) {
      const auto pixel = corners[first + k];
      out_scores[to] = (uint64_t)scores[pixel];
      out_pixels[to] = pixel;
      max_score = max(max_score, (uint64_t)scores[pixel]);
    }
    ++to;
  }
  if (max_score > 0) atomicMax((unsigned long long*)&stats->max_score, (unsigned long long)max_score);
  if (first < n && n - first <= kScanPerThread) stats->found = to;  // this thread has the last corner
}

// The same candidates as V4's. Waits for the GPU once, for the numbers of corners.
auto find_candidates(Probe& probe, const std::array<DevicePyramid, 2>& pyramids, const Tables* tables) -> Candidates {
  auto out = make_candidates(probe, pyramids);

  // Every level's map and list must last until the wait, so they get a part each
  // of one buffer. Any pixel could be a corner.
  auto pixel_start = std::array<uint32_t, kSegments + 1>{};
  auto scratch_start = std::array<uint32_t, kSegments + 1>{};
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    const auto n = gray_of(pyramids, s).pixels();
    pixel_start[s + 1] = pixel_start[s] + n;
    scratch_start[s + 1] = scratch_start[s] + scan_scratch_size(n);
  }
  const auto is_corner = DeviceBuffer<uint8_t>(probe, pixel_start[kSegments]);
  const auto corners = DeviceBuffer<uint32_t>(probe, pixel_start[kSegments]);
  const auto counts = DeviceBuffer<uint32_t>(probe, kSegments);
  const auto scratch = DeviceBuffer<uint32_t>(probe, scratch_start[kSegments]);
  clear(probe, "scan_clear", scratch.get(), scratch_start[kSegments]);
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    const auto& gray = gray_of(pyramids, s);
    launch(probe, "fast_corners_scan", list_corners_kernel, scan_chunks(gray.pixels()), kScanThreads, gray.pixels(),
           gray.view(), tables, is_corner.get() + pixel_start[s], corners.get() + pixel_start[s], counts.get() + s,
           scratch.get() + scratch_start[s]);
  }
  auto corner_count = std::array<uint32_t, kSegments>{};
  download(probe, "corner_count", corner_count.data(), counts.get(), kSegments);

  // A level is done with its scores before the next one starts.
  const auto max_pixels = std::max(gray_of(pyramids, 0).pixels(), gray_of(pyramids, kPyramidLevels).pixels());
  const auto scores = DeviceBuffer<int64_t>(probe, max_pixels);
  clear(probe, "scan_clear", scratch.get(), scratch_start[kSegments]);
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    const auto n = corner_count[s];
    if (n == 0) continue;
    const auto img = gray_of(pyramids, s).view();
    const auto* list = corners.get() + pixel_start[s];
    launch_per_item(probe, "harris_scores", kKeypointThreadsPerBlock, corner_scores_kernel, n, img, list, scores.get());
    launch(probe, "local_maxima_scan", list_maxima_kernel, scan_chunks(n), kScanThreads, n, img.width, list,
           is_corner.get() + pixel_start[s], scores.get(), out.capacity(s), out.scores.get() + out.slots.start[s],
           out.pixels.get() + out.slots.start[s], out.stats.get() + s, scratch.get() + scratch_start[s]);
  }
  return out;
}

}  // namespace

auto stitch_v5(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = run_batched(images[0], images[1], probe, find_candidates);
  probe.end_stages();
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v5(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v5(images, probe);
}
