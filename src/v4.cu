// Panorama stitcher, CSC14120 Parallel Programming final project.
// V4: V3 with one sort for every level of both images, and overlapped uploads.
// V3 sorted each of the 16 levels by itself, with 4 launches per bit: 3,600
// launches of a few microseconds each, mostly spent starting them, and a wait
// for the GPU at every level.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - The prefix sum inside the sort, stages 1 and 6b: V1's (src/gpu_stages.h). Stages 3 and 4:
//     V2's (src/gpu_features.h).
//   - The sort, the uploads and their references: src/gpu_batched.h.

#include "v4.h"

#include <algorithm>
#include <array>
#include <optional>

#include "cuda_util.h"
#include "gpu_batched.h"
#include "gpu_stages.h"

namespace {

// Packs the flagged pixels and their scores, in raster order, dropping those
// past `capacity`.
__global__ void gather_segment_kernel(uint32_t n, const uint32_t* is_max, const uint32_t* offsets,
                                      const int64_t* scores, uint32_t capacity, uint64_t* out_scores,
                                      uint32_t* out_pixels, SegmentStats* stats) {
  const auto i = item_index();
  if (i >= n) return;
  if (i == n - 1) stats->found = offsets[n];
  if (!is_max[i] || offsets[i] >= capacity) return;
  const auto k = offsets[i];
  out_scores[k] = (uint64_t)scores[i];
  out_pixels[k] = i;
  atomicMax((unsigned long long*)&stats->max_score, (unsigned long long)scores[i]);
}

// V1's steps on every level, without waiting for the GPU in between.
auto find_candidates(Probe& probe, const std::array<DevicePyramid, 2>& pyramids, const Tables* tables) -> Candidates {
  auto out = make_candidates(probe, pyramids);
  const auto max_pixels = std::max(gray_of(pyramids, 0).pixels(), gray_of(pyramids, kPyramidLevels).pixels());
  const auto is_corner = DeviceBuffer<uint8_t>(probe, max_pixels);
  const auto score_map = DeviceBuffer<int64_t>(probe, max_pixels);
  const auto is_max = DeviceBuffer<uint32_t>(probe, max_pixels);
  const auto offsets = DeviceBuffer<uint32_t>(probe, (uint64_t)max_pixels + 1);
  const auto scratch = DeviceBuffer<uint32_t>(probe, scan_scratch_size(max_pixels));
  for (auto s = uint32_t{0}; s < kSegments; ++s) {
    const auto img = gray_of(pyramids, s).view();
    const auto n = gray_of(pyramids, s).pixels();
    launch_per_item(probe, "fast_corners", fast_corners_kernel, n, img, tables, is_corner.get());
    launch_per_item(probe, "harris_scores", harris_scores_kernel, n, img, is_corner.get(), score_map.get());
    launch_per_item(probe, "local_maxima", local_maxima_kernel, n, img.width, score_map.get(), is_max.get());
    exclusive_scan(probe, "candidate_scan", n, is_max.get(), offsets.get(), scratch.get());
    launch_per_item(probe, "gather_candidates", gather_segment_kernel, n, is_max.get(), offsets.get(), score_map.get(),
                    out.capacity(s), out.scores.get() + out.slots.start[s], out.pixels.get() + out.slots.start[s],
                    out.stats.get() + s);
  }
  return out;
}

}  // namespace

auto stitch_v4(ImageView images[2], Probe& probe) -> std::optional<OwnedImage> {
  probe.pool = &memory_pool();
  auto panorama = run_batched(images[0], images[1], probe, find_candidates);
  probe.end_stages();
  probe.pool = nullptr;
  return panorama;
}

auto stitch_v4(ImageView images[2]) -> std::optional<OwnedImage> {
  auto probe = Probe{};
  return stitch_v4(images, probe);
}
