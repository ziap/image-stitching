// Panorama stitcher, CSC14120 Parallel Programming final project.
// V0: the sequential reference implementation of all six stages.
//
// Authors: Bui Huy Giap, Tran Ly Nhat Hao
// Sources and references:
//   - ITU-R BT.601 luma weights. (grayscale)
//   - E. Rosten, T. Drummond. Machine learning for high-speed corner detection. ECCV 2006. (FAST)
//   - C. Harris, M. Stephens. A combined corner and edge detector. Alvey Vision Conference 1988.
//   - M. Calonder, V. Lepetit, C. Strecha, P. Fua. BRIEF: Binary Robust Independent Elementary
//     Features. ECCV 2010.
//   - E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: An efficient alternative to SIFT or SURF.
//     ICCV 2011.
//   - D. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 2004. (ratio test)
//   - M. Fischler, R. Bolles. Random sample consensus. CACM 1981.
//   - Homography fitting, projection and blending: see src/geometry.h.

#include "v0.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <utility>

#include "geometry.h"

namespace {

struct Level {
  GrayImage gray;     // unblurred, for keypoint detection and the next level
  GrayImage blurred;  // for descriptors
};

// Level 0 is the full-size image; see kPyramidLevels.
using Pyramid = std::array<Level, kPyramidLevels>;

auto make_gray(uint32_t width, uint32_t height) -> GrayImage {
  return GrayImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique_for_overwrite<uint8_t[]>((uint64_t)width * height),
  };
}

// ---- Stage 1: preprocessing ------------------------------------------------

auto to_gray(const ImageView& src) -> GrayImage {
  auto dst = make_gray(src.width, src.height);
  const auto n = (uint64_t)src.width * src.height;
  for (auto i = uint64_t{0}; i < n; ++i) {
    const auto* px = &src.buffer[i * kChannels];
    const auto y = kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2];
    dst.buffer[i] = (y + (uint32_t{1} << (kGrayShift - 1))) >> kGrayShift;
  }
  return dst;
}

auto round_blur(uint32_t sum) -> uint8_t {
  return (sum + (uint32_t{1} << (kBlurShift - 1))) >> kBlurShift;
}

auto blur_horizontal(const GrayImage& src) -> GrayImage {
  auto dst = make_gray(src.width, src.height);
  const auto w = (int32_t)src.width, h = (int32_t)src.height;
  for (auto y = int32_t{0}; y < h; ++y) {
    const auto* in = &src.buffer[(uint64_t)y * src.width];
    auto* out = &dst.buffer[(uint64_t)y * dst.width];
    for (auto x = int32_t{0}; x < w; ++x) {
      auto sum = uint32_t{0};
      for (auto k = -kBlurRadius; k <= kBlurRadius; ++k)
        sum += kBlurKernel[k + kBlurRadius] * in[std::clamp(x + k, int32_t{0}, w - 1)];
      out[x] = round_blur(sum);
    }
  }
  return dst;
}

auto blur_vertical(const GrayImage& src) -> GrayImage {
  auto dst = make_gray(src.width, src.height);
  const auto w = (int32_t)src.width, h = (int32_t)src.height;
  for (auto y = int32_t{0}; y < h; ++y) {
    auto* out = &dst.buffer[(uint64_t)y * dst.width];
    for (auto x = int32_t{0}; x < w; ++x) {
      auto sum = uint32_t{0};
      for (auto k = -kBlurRadius; k <= kBlurRadius; ++k) {
        const auto row = (uint64_t)std::clamp(y + k, int32_t{0}, h - 1);
        sum += kBlurKernel[k + kBlurRadius] * src.buffer[row * src.width + x];
      }
      out[x] = round_blur(sum);
    }
  }
  return dst;
}

// The next pyramid level: each kPyramidIn x kPyramidIn block becomes
// kPyramidOut x kPyramidOut by bilinear sampling with the weights in
// kPyramidWeights, both directions at once and rounded once. Output pixel
// 4k + j reads source pixels 5k + j and 5k + j + 1, which exist for every
// output pixel since the size is rounded down.
auto downscale(const GrayImage& src) -> GrayImage {
  auto dst = make_gray(src.width * kPyramidOut / kPyramidIn, src.height * kPyramidOut / kPyramidIn);
  for (auto y = uint32_t{0}; y < dst.height; ++y) {
    const auto sy = y / kPyramidOut * kPyramidIn + y % kPyramidOut;
    const auto* wy = kPyramidWeights[y % kPyramidOut];
    const auto* row0 = &src.buffer[(uint64_t)sy * src.width];
    const auto* row1 = row0 + src.width;
    auto* out = &dst.buffer[(uint64_t)y * dst.width];
    for (auto x = uint32_t{0}; x < dst.width; ++x) {
      const auto sx = x / kPyramidOut * kPyramidIn + x % kPyramidOut;
      const auto* wx = kPyramidWeights[x % kPyramidOut];
      const auto top = wx[0] * row0[sx] + wx[1] * row0[sx + 1];
      const auto bottom = wx[0] * row1[sx] + wx[1] * row1[sx + 1];
      out[x] = (wy[0] * top + wy[1] * bottom + (uint32_t{1} << (kPyramidShift - 1))) >> kPyramidShift;
    }
  }
  return dst;
}

auto blurred(const GrayImage& gray) -> GrayImage {
  return blur_vertical(blur_horizontal(gray));
}

// Grayscale, the pyramid of shrunk grayscale levels, and each level blurred.
auto preprocess(const ImageView& src) -> Pyramid {
  auto pyramid = Pyramid{};
  pyramid[0].gray = to_gray(src);
  for (auto l = int32_t{1}; l < kPyramidLevels; ++l) pyramid[l].gray = downscale(pyramid[l - 1].gray);
  for (auto& level : pyramid) level.blurred = blurred(level.gray);
  return pyramid;
}

// ---- Stage 2: keypoint detection --------------------------------------------

using CandidateList = BoundedList<Keypoint, kMaxCandidates>;

// Marks pixels that are not FAST corners in the score map.
constexpr auto kNoScore = std::numeric_limits<int64_t>::min();

auto at(const GrayImage& img, int32_t x, int32_t y) -> int32_t {
  return img.buffer[(uint64_t)y * img.width + x];
}

// The 16 circle pixels around (x, y): +1 brighter, -1 darker, 0 similar.
auto circle_states(const GrayImage& img, int32_t x, int32_t y) -> std::array<int32_t, 16> {
  const auto center = at(img, x, y);
  auto state = std::array<int32_t, 16>{};
  for (auto i = int32_t{0}; i < 16; ++i) {
    const auto v = at(img, x + kFastCircle[i][0], y + kFastCircle[i][1]);
    state[i] = v > center + kFastThreshold ? 1 : v < center - kFastThreshold ? -1 : 0;
  }
  return state;
}

// Whether kFastArc contiguous states are equal and non-zero, wrapping around
// the circle.
auto has_arc(const std::array<int32_t, 16>& state) -> bool {
  auto run = int32_t{0};
  for (auto i = int32_t{0}; i < 16 + kFastArc - 1; ++i) {
    const auto s = state[i % 16];
    const auto prev = state[(i + 15) % 16];
    run = s == 0 ? 0 : (i > 0 && s == prev) ? run + 1 : 1;
    if (run >= kFastArc) return true;
  }
  return false;
}

auto is_fast_corner(const GrayImage& img, int32_t x, int32_t y) -> bool {
  const auto state = circle_states(img, x, y);
  // Any arc of 9 covers at least 2 of the 4 compass points.
  auto brighter = int32_t{0}, darker = int32_t{0};
  for (auto i = int32_t{0}; i < 16; i += 4) {
    brighter += state[i] == 1;
    darker += state[i] == -1;
  }
  if (brighter < 2 && darker < 2) return false;
  return has_arc(state);
}

auto harris_score(const GrayImage& img, int32_t x, int32_t y) -> int64_t {
  auto a = int64_t{0}, b = int64_t{0}, c = int64_t{0};
  for (auto wy = y - kHarrisRadius; wy <= y + kHarrisRadius; ++wy) {
    for (auto wx = x - kHarrisRadius; wx <= x + kHarrisRadius; ++wx) {
      // Sobel 3x3.
      const auto ix = (at(img, wx + 1, wy - 1) + 2 * at(img, wx + 1, wy) + at(img, wx + 1, wy + 1)) -
                      (at(img, wx - 1, wy - 1) + 2 * at(img, wx - 1, wy) + at(img, wx - 1, wy + 1));
      const auto iy = (at(img, wx - 1, wy + 1) + 2 * at(img, wx, wy + 1) + at(img, wx + 1, wy + 1)) -
                      (at(img, wx - 1, wy - 1) + 2 * at(img, wx, wy - 1) + at(img, wx + 1, wy - 1));
      a += ix * ix;
      b += iy * iy;
      c += ix * iy;
    }
  }
  return kHarrisKInv * (a * b - c * c) - (a + b) * (a + b);
}

// Keeps a candidate only if its score beats every neighbor within kNmsRadius.
// Ties are broken by raster order: strictly greater than every neighbor
// before it, at least equal to every neighbor after it, so exactly one of two
// equal neighbors survives. `center` points into a score map whose rows are
// `width` long.
auto is_local_max(const int64_t* center, uint32_t width) -> bool {
  const auto s = center[0];
  for (auto dy = -kNmsRadius; dy <= kNmsRadius; ++dy) {
    for (auto dx = -kNmsRadius; dx <= kNmsRadius; ++dx) {
      const auto neighbor = center[(int64_t)dy * width + dx];
      const auto before = dy < 0 || (dy == 0 && dx < 0);
      const auto after = dy > 0 || (dy == 0 && dx > 0);
      if ((before && neighbor >= s) || (after && neighbor > s)) return false;
    }
  }
  return true;
}

// FAST + Harris into a dense map: the Harris score of each FAST corner,
// kNoScore everywhere else.
auto score_map(const GrayImage& img) -> std::unique_ptr<int64_t[]> {
  const auto w = (int32_t)img.width, h = (int32_t)img.height;
  const auto n = (uint64_t)img.width * img.height;
  auto scores = std::make_unique_for_overwrite<int64_t[]>(n);
  std::fill_n(scores.get(), n, kNoScore);
  for (auto y = kBorder; y < h - kBorder; ++y)
    for (auto x = kBorder; x < w - kBorder; ++x)
      if (is_fast_corner(img, x, y)) scores[(uint64_t)y * img.width + x] = harris_score(img, x, y);
  return scores;
}

// Local maxima among positive (corner) scores, in raster order. kNoScore is
// negative, so it is skipped too.
auto local_maxima(const int64_t* scores, const GrayImage& img, int32_t level) -> std::unique_ptr<CandidateList> {
  const auto w = (int32_t)img.width, h = (int32_t)img.height;
  auto candidates = make_list<CandidateList>();
  for (auto y = kBorder; y < h - kBorder; ++y) {
    for (auto x = kBorder; x < w - kBorder; ++x) {
      const auto* center = &scores[(uint64_t)y * img.width + x];
      if (*center > 0 && is_local_max(center, img.width))
        candidates->push(Keypoint{.x = x, .y = y, .level = level, .score = *center});
    }
  }
  return candidates;
}

// Appends the `count` best candidates by (score desc, y asc, x asc) to `out`:
// a total order, so every version keeps the same ones whatever order
// compaction produced. Reorders `candidates`. Returns how many were appended.
auto append_strongest(CandidateList& candidates, uint32_t count, KeypointList& out) -> uint32_t {
  const auto k = std::min(candidates.len, count);
  auto* first = candidates.data;
  std::partial_sort(first, first + k, first + candidates.len, [](const Keypoint& p, const Keypoint& q) {
    if (p.score != q.score) return p.score > q.score;
    if (p.y != q.y) return p.y < q.y;
    return p.x < q.x;
  });
  std::copy_n(first, k, out.data + out.len);
  out.len += k;
  return k;
}

// Up to kMaxKeypoints keypoints, level by level (see kLevelKeypoints), each
// level in the order `append_strongest` gives.
auto detect(const Pyramid& pyramid) -> std::unique_ptr<KeypointList> {
  auto out = make_list<KeypointList>();
  auto budget = uint32_t{0};
  for (auto l = int32_t{0}; l < kPyramidLevels; ++l) {
    const auto& img = pyramid[l].gray;
    budget += kLevelKeypoints[l];
    const auto scores = score_map(img);
    const auto candidates = local_maxima(scores.get(), img, l);
    budget -= append_strongest(*candidates, budget, *out);
  }
  return out;
}

// ---- Stage 3: description (ORB) -----------------------------------------------

// Sector of the intensity centroid direction, in [0, kAngleBins). Bin k holds
// directions from boundary k (inclusive) to boundary k+1 (exclusive). A flat
// patch has no direction and gets bin 0.
auto orientation_bin(const GrayImage& img, int32_t x, int32_t y) -> int32_t {
  auto m10 = int64_t{0}, m01 = int64_t{0};
  for (auto dy = -kPatchRadius; dy <= kPatchRadius; ++dy) {
    for (auto dx = -kPatchRadius; dx <= kPatchRadius; ++dx) {
      if (dx * dx + dy * dy > kPatchRadius * kPatchRadius) continue;
      const auto v = at(img, x + dx, y + dy);
      m10 += dx * v;
      m01 += dy * v;
    }
  }

  // Sign of the cross product boundary x m: >= 0 means m is at or past it.
  const auto past = [&](int32_t k) {
    const auto* b = kAngleBoundaries[k % kAngleBins];
    return b[0] * m01 - b[1] * m10 >= 0;
  };
  for (auto k = int32_t{0}; k < kAngleBins; ++k)
    if (past(k) && !past(k + 1)) return k;
  return 0;
}

auto describe_one(const Pyramid& pyramid, const Keypoint& kp) -> Descriptor {
  const auto& img = pyramid[kp.level].blurred;
  const auto& pattern = kBriefPatterns[orientation_bin(img, kp.x, kp.y)];
  auto d = Descriptor{};
  for (auto i = int32_t{0}; i < kDescriptorBits; ++i) {
    const auto* t = pattern[i];
    if (at(img, kp.x + t[0], kp.y + t[1]) < at(img, kp.x + t[2], kp.y + t[3]))
      d.bits[i / 32] |= uint32_t{1} << (i % 32);
  }
  return d;
}

// One descriptor per keypoint, in the same order, each on its level's blurred
// image.
auto describe(const Pyramid& pyramid, const KeypointList& keypoints) -> std::unique_ptr<DescriptorList> {
  auto out = make_list<DescriptorList>();
  for (auto i = uint32_t{0}; i < keypoints.len; ++i) out->push(describe_one(pyramid, keypoints.data[i]));
  return out;
}

// ---- Stage 4: matching ------------------------------------------------------

struct Nearest {
  uint32_t index;   // nearest descriptor, lowest index on ties
  uint32_t best;    // its Hamming distance
  uint32_t second;  // second smallest distance (equals best on a tie)
};

using NearestList = BoundedList<Nearest, kMaxKeypoints>;

auto hamming(const Descriptor& p, const Descriptor& q) -> uint32_t {
  auto distance = uint32_t{0};
  for (auto w = int32_t{0}; w < kDescriptorWords; ++w) distance += std::popcount(p.bits[w] ^ q.bits[w]);
  return distance;
}

// For every descriptor in `from`, its nearest and second-nearest in `to`.
auto nearest_neighbors(const DescriptorList& from, const DescriptorList& to) -> std::unique_ptr<NearestList> {
  constexpr auto kNone = std::numeric_limits<uint32_t>::max();
  auto out = make_list<NearestList>();
  for (auto i = uint32_t{0}; i < from.len; ++i) {
    auto n = Nearest{.index = kNone, .best = kNone, .second = kNone};
    for (auto j = uint32_t{0}; j < to.len; ++j) {
      const auto d = hamming(from.data[i], to.data[j]);
      if (d < n.best) {
        n = Nearest{.index = j, .best = d, .second = n.best};
      } else if (d < n.second) {
        n.second = d;
      }
    }
    out->push(n);
  }
  return out;
}

auto match(const DescriptorList& a, const DescriptorList& b) -> std::unique_ptr<MatchList> {
  const auto forward = nearest_neighbors(a, b);
  const auto backward = nearest_neighbors(b, a);
  auto out = make_list<MatchList>();
  for (auto i = uint32_t{0}; i < forward->len; ++i) {
    const auto& n = forward->data[i];
    // With fewer than two candidates, second stays kNone and the ratio test
    // passes; kMaxMatchDistance and the cross-check still apply.
    const auto unambiguous = (uint64_t)n.best * kRatioDen < (uint64_t)n.second * kRatioNum;
    if (n.best <= kMaxMatchDistance && unambiguous && backward->data[n.index].index == i)
      out->push(Match{.a = i, .b = n.index, .distance = n.best});
  }
  return out;
}

// ---- Stage 5: homography (RANSAC) -------------------------------------------
// Single precision throughout: it is what GPU versions can afford, and with
// normalized coordinates and Householder QR it matches double to well under a
// pixel on the test pairs.

auto correspondences(const KeypointList& kps_a, const KeypointList& kps_b, const MatchList& matches)
    -> std::unique_ptr<CorrespondenceList> {
  auto cs = make_list<CorrespondenceList>();
  for (auto i = uint32_t{0}; i < matches.len; ++i) {
    const auto& ka = kps_a.data[matches.data[i].a];
    const auto& kb = kps_b.data[matches.data[i].b];
    cs->push(Correspondence{.a = base_position(ka), .b = base_position(kb)});
  }
  return cs;
}

// The 4-point hypothesis with the most inliers, earliest on a tie. Needs at
// least 4 correspondences.
auto best_hypothesis(const CorrespondenceList& cs) -> RansacResult {
  const auto samples = draw_samples(cs.len);
  auto sample_rows = std::array<EquationRow, 8>{};
  auto best = RansacResult{.h = Homography{}, .inliers = 0};
  for (auto k = uint32_t{0}; k < samples->len; ++k) {
    const auto& s = samples->data[k];
    const auto sample = std::array{cs.data[s[0]], cs.data[s[1]], cs.data[s[2]], cs.data[s[3]]};
    const auto h = fit_homography(sample.data(), 4, sample_rows.data());
    if (!h) continue;
    const auto inliers = count_inliers(*h, cs.data, cs.len);
    if (inliers > best.inliers) best = RansacResult{.h = *h, .inliers = inliers};
  }
  return best;
}

// Least-squares refit of h on all its inliers; h itself if that degenerates.
auto refine(const Homography& h, const CorrespondenceList& cs) -> Homography {
  auto inlier_set = make_list<CorrespondenceList>();
  for (auto i = uint32_t{0}; i < cs.len; ++i)
    if (is_inlier(h, cs.data[i])) inlier_set->push(cs.data[i]);
  auto rows = make_list<EquationList>();
  return fit_homography(inlier_set->data, inlier_set->len, rows->data).value_or(h);
}

// Best of kRansacIterations 4-point hypotheses, refit on all its inliers.
// Empty when there are too few matches or inliers for a reliable homography.
auto ransac(const CorrespondenceList& cs) -> std::optional<RansacResult> {
  // draw_samples needs 4 distinct indices.
  if (cs.len < 4) return std::nullopt;
  const auto best = best_hypothesis(cs);
  if (best.inliers < kMinInliers) return std::nullopt;

  const auto refined = refine(best.h, cs);
  // The refit can lose inliers.
  const auto inliers = count_inliers(refined, cs.data, cs.len);
  if (inliers < kMinInliers) return std::nullopt;
  return RansacResult{.h = refined, .inliers = inliers};
}

// ---- Stage 6: warping and blending ------------------------------------------

// Pulls every canvas pixel from A and B through `mapping` and feathers the
// overlap. Pixels covered by neither image stay black.
template <class Mapping>
auto warp_blend(const ImageView& a, const ImageView& b, const Mapping& mapping) -> OwnedImage {
  const auto& canvas = mapping.canvas;
  auto out = OwnedImage{
      .width = canvas.width,
      .height = canvas.height,
      .buffer = std::make_unique<uint8_t[]>((uint64_t)canvas.width * canvas.height * kChannels),  // black
  };
  for (auto cy = uint32_t{0}; cy < canvas.height; ++cy)
    for (auto cx = uint32_t{0}; cx < canvas.width; ++cx)
      blend_pixel(a, b, mapping, cx, cy, &out.buffer[((uint64_t)cy * out.width + cx) * kChannels]);
  return out;
}

}  // namespace

auto stitch_v0(ImageView images[2]) -> std::optional<OwnedImage> {
  const auto pre = std::array{preprocess(images[0]), preprocess(images[1])};
  const auto keypoints = std::array{detect(pre[0]), detect(pre[1])};
  const auto descriptors = std::array{describe(pre[0], *keypoints[0]), describe(pre[1], *keypoints[1])};
  const auto matches = match(*descriptors[0], *descriptors[1]);
  const auto homography = ransac(*correspondences(*keypoints[0], *keypoints[1], *matches));
  if (!homography) return std::nullopt;

  // Cylindrical when the camera can be recovered from H, planar otherwise.
  if (const auto camera = camera_from_homography(homography->h, images[0], images[1])) {
    if (const auto cylinder = cylindrical_mapping(images[0], images[1], homography->h, camera->f))
      return warp_blend(images[0], images[1], cylinder->mapping);
  }
  if (const auto mapping = planar_mapping(images[0], images[1], homography->h))
    return warp_blend(images[0], images[1], *mapping);
  return std::nullopt;
}
