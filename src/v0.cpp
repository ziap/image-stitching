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
//   - R. Hartley. In defense of the eight-point algorithm. PAMI 1997. (coordinate normalization)
//   - G. Golub, C. Van Loan. Matrix Computations, 4th ed., sec. 5.3 (Householder QR); same scheme
//     as mpmath's linalg.householder.
//   - D. Lemire. Fast random integer generation in an interval. ACM TOMACS 2019. (multiply-shift
//     range reduction)
//   - H.-Y. Shum, R. Szeliski. Construction of panoramic image mosaics with global and local
//     alignment. IJCV 2000; OpenCV cv::detail::focalsFromHomography. (focal length from a
//     homography)
//   - R. Szeliski. Computer Vision: Algorithms and Applications, 2nd ed., 2022. (cylindrical
//     warping, inverse mapping, feathering)

#include "v0.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#include "rng.h"

namespace {

struct Level {
  GrayImage gray;     // unblurred, for keypoint detection and the next level
  GrayImage blurred;  // for descriptors
};

// Level 0 is the full-size image; see kPyramidLevels.
using Pyramid = std::array<Level, kPyramidLevels>;

struct Point2 {
  float x;
  float y;
};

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

// A level-l pixel's position in level 0 (pixel centers aligned).
auto base_position(const Keypoint& k) -> Point2 {
  const auto s = kLevelScale[k.level];
  return Point2{.x = ((float)k.x + 0.5f) * s - 0.5f, .y = ((float)k.y + 0.5f) * s - 0.5f};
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

// One match as a point pair: `b` in image B maps to `a` in image A.
struct Correspondence {
  Point2 a;
  Point2 b;
};

using CorrespondenceList = BoundedList<Correspondence, kMaxKeypoints>;
using Sample = std::array<uint32_t, 4>;
using SampleList = BoundedList<Sample, kRansacIterations>;

// Uniform integer in [0, n) (Lemire's multiply-shift; bias < n / 2^64).
auto uniform_below(Generator& rng, uint32_t n) -> uint32_t {
  return ((__uint128_t)rng.next() * n) >> 64;
}

// kRansacIterations groups of 4 distinct indices in [0, n), drawn in order.
auto draw_samples(uint32_t n) -> std::unique_ptr<SampleList> {
  auto rng = Generator::from_seed(kRansacSeed);
  auto out = make_list<SampleList>();
  for (auto k = uint32_t{0}; k < kRansacIterations; ++k) {
    auto s = Sample{};
    for (auto i = uint32_t{0}; i < 4; ++i) {
      do {
        s[i] = uniform_below(rng, n);
      } while (std::find(s.begin(), s.begin() + i, s[i]) != s.begin() + i);
    }
    out->push(s);
  }
  return out;
}

// Applies H to p. Returns false when the point maps behind the camera
// (w <= 0), which can't be a valid correspondence.
auto project(const Homography& h, Point2 p, Point2& out) -> bool {
  const auto* m = h.m;
  const auto w = m[6] * p.x + m[7] * p.y + m[8];
  if (w <= kMinDepth) return false;
  out = Point2{.x = (m[0] * p.x + m[1] * p.y + m[2]) / w, .y = (m[3] * p.x + m[4] * p.y + m[5]) / w};
  return true;
}

auto is_inlier(const Homography& h, const Correspondence& c) -> bool {
  auto p = Point2{};
  if (!project(h, c.b, p)) return false;
  const auto dx = p.x - c.a.x, dy = p.y - c.a.y;
  return dx * dx + dy * dy <= kInlierThreshold * kInlierThreshold;
}

// Similarity (scale s, then translate) that moves the points' centroid to the
// origin and their mean distance from it to sqrt(2) (Hartley normalization).
struct Normalization {
  float s;
  float tx;
  float ty;

  auto apply(Point2 p) const -> Point2 { return {.x = s * p.x + tx, .y = s * p.y + ty}; }
};

// Of one side (a or b) of the n correspondences.
auto normalization(const Correspondence* cs, uint32_t n, Point2 Correspondence::*side) -> Normalization {
  auto cx = 0.0f, cy = 0.0f;
  for (auto i = uint32_t{0}; i < n; ++i) {
    cx += (cs[i].*side).x;
    cy += (cs[i].*side).y;
  }
  cx /= n;
  cy /= n;
  auto mean = 0.0f;
  for (auto i = uint32_t{0}; i < n; ++i) mean += std::hypot((cs[i].*side).x - cx, (cs[i].*side).y - cy);
  mean /= n;
  const auto s = mean > kSingularTolerance ? std::numbers::sqrt2_v<float> / mean : 1.0f;
  return Normalization{.s = s, .tx = -s * cx, .ty = -s * cy};
}

// Row-major 3x3 matrix.
using Mat3 = std::array<float, 9>;

auto mul3(const Mat3& p, const Mat3& q) -> Mat3 {
  auto r = Mat3{};
  for (auto i = int32_t{0}; i < 3; ++i)
    for (auto j = int32_t{0}; j < 3; ++j)
      for (auto k = int32_t{0}; k < 3; ++k) r[i * 3 + j] += p[i * 3 + k] * q[k * 3 + j];
  return r;
}

// One DLT equation: 8 coefficients of (h0..h7) and the right-hand side.
using EquationRow = std::array<float, 9>;
// Two equations per correspondence, for the refit on up to every match.
using EquationList = BoundedList<EquationRow, 2 * kMaxKeypoints>;

// Least-squares solution of the m >= 8 equations rows * x = rhs by Householder
// QR (Golub & Van Loan, Matrix Computations, 4th ed., sec. 5.3; same scheme as
// mpmath's linalg.householder). For m == 8 it is the exact solution. Works on
// rows in place. Empty if the system is (near) rank-deficient.
auto solve_least_squares(EquationRow* rows, uint32_t m) -> std::optional<std::array<float, 8>> {
  for (auto k = uint32_t{0}; k < 8; ++k) {
    // Reflect column k (rows k..m) onto e_k: v = column - alpha * e_k.
    auto s = 0.0f;
    for (auto i = k; i < m; ++i) s += rows[i][k] * rows[i][k];
    const auto norm = std::sqrt(s);
    if (norm < kSingularTolerance) return std::nullopt;
    const auto alpha = rows[k][k] > 0 ? -norm : norm;  // sign avoids cancellation
    const auto kappa = 1 / (s - alpha * rows[k][k]);    // 2 / (v^T v)
    rows[k][k] -= alpha;                                // column k now holds v
    // Apply I - 2 v v^T / (v^T v) to the later columns, right-hand side included.
    for (auto c = k + 1; c < 9; ++c) {
      auto dot = 0.0f;
      for (auto i = k; i < m; ++i) dot += rows[i][k] * rows[i][c];
      const auto f = dot * kappa;
      for (auto i = k; i < m; ++i) rows[i][c] -= f * rows[i][k];
    }
    rows[k][k] = alpha;  // R's diagonal entry
  }
  // Back-substitute R x = (Q^T rhs)[0..8).
  auto x = std::array<float, 8>{};
  for (auto r = int32_t{7}; r >= 0; --r) {
    auto v = rows[r][8];
    for (auto c = r + 1; c < 8; ++c) v -= rows[r][c] * x[c];
    x[r] = v / rows[r][r];
  }
  return x;
}

// DLT with h33 = 1 in Hartley-normalized coordinates on n >= 4
// correspondences, solved by least squares (exact for n == 4). `rows` must
// hold 2n equations. Empty if the correspondences are degenerate.
auto fit_homography(const Correspondence* cs, uint32_t n, EquationRow* rows) -> std::optional<Homography> {
  const auto na = normalization(cs, n, &Correspondence::a);
  const auto nb = normalization(cs, n, &Correspondence::b);

  for (auto i = uint32_t{0}; i < n; ++i) {
    const auto a = na.apply(cs[i].a), b = nb.apply(cs[i].b);
    rows[2 * i] = EquationRow{b.x, b.y, 1, 0, 0, 0, -a.x * b.x, -a.x * b.y, a.x};
    rows[2 * i + 1] = EquationRow{0, 0, 0, b.x, b.y, 1, -a.y * b.x, -a.y * b.y, a.y};
  }
  const auto solution = solve_least_squares(rows, 2 * n);
  if (!solution) return std::nullopt;
  const auto& h = *solution;

  // Undo the normalizations: H = Na^-1 * Hn * Nb.
  const auto hn = Mat3{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1};
  const auto nb_m = Mat3{nb.s, 0, nb.tx, 0, nb.s, nb.ty, 0, 0, 1};
  const auto na_inv = Mat3{1 / na.s, 0, -na.tx / na.s, 0, 1 / na.s, -na.ty / na.s, 0, 0, 1};
  const auto full = mul3(na_inv, mul3(hn, nb_m));
  if (std::abs(full[8]) < kSingularTolerance) return std::nullopt;
  auto out = Homography{};
  for (auto i = int32_t{0}; i < 9; ++i) out.m[i] = full[i] / full[8];
  return out;
}

auto count_inliers(const Homography& h, const CorrespondenceList& cs) -> uint32_t {
  auto count = uint32_t{0};
  for (auto i = uint32_t{0}; i < cs.len; ++i) count += is_inlier(h, cs.data[i]);
  return count;
}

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
    const auto inliers = count_inliers(*h, cs);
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
  const auto inliers = count_inliers(refined, cs);
  if (inliers < kMinInliers) return std::nullopt;
  return RansacResult{.h = refined, .inliers = inliers};
}

// ---- Stage 6: warping and blending ------------------------------------------

// Exact inverse (adjugate / determinant). Not rescaled, so w keeps its sign.
auto invert(const Homography& h) -> std::optional<Homography> {
  const auto* m = h.m;
  const auto c0 = m[4] * m[8] - m[5] * m[7];
  const auto c1 = m[5] * m[6] - m[3] * m[8];
  const auto c2 = m[3] * m[7] - m[4] * m[6];
  const auto det = m[0] * c0 + m[1] * c1 + m[2] * c2;
  if (std::abs(det) < kMinDeterminant) return std::nullopt;
  const auto adj = std::array<float, 9>{
      c0, m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
      c1, m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
      c2, m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3],
  };
  auto out = Homography{};
  for (auto i = int32_t{0}; i < 9; ++i) out.m[i] = adj[i] / det;
  return out;
}

auto center_of(const ImageView& img) -> Point2 {
  return {.x = (float)(img.width - 1) / 2, .y = (float)(img.height - 1) / 2};
}

// Pixel centers of the four corners: top left, top right, bottom left, bottom right.
auto corners_of(const ImageView& img) -> std::array<Point2, 4> {
  const auto w = (float)(img.width - 1), h = (float)(img.height - 1);
  return {Point2{0, 0}, Point2{w, 0}, Point2{0, h}, Point2{w, h}};
}

struct Ray {
  float x;
  float y;
  float z;
};

// M * d for a row-major 3x3 matrix. With a rotation, d in another camera's
// frame; with a homography, d = (x, y, 1) to a homogeneous point.
auto transform(const float* m, Ray d) -> Ray {
  return {
      .x = m[0] * d.x + m[1] * d.y + m[2] * d.z,
      .y = m[3] * d.x + m[4] * d.y + m[5] * d.z,
      .z = m[6] * d.x + m[7] * d.y + m[8] * d.z,
  };
}

// H' = T_A^-1 * H * T_B, normalized to H'[8] == 1: H with both origins moved
// to the image centers.
auto centered(const Homography& h, Point2 ca, Point2 cb) -> std::optional<Mat3> {
  const auto ta_inv = Mat3{1, 0, -ca.x, 0, 1, -ca.y, 0, 0, 1};
  const auto tb = Mat3{1, 0, cb.x, 0, 1, cb.y, 0, 0, 1};
  auto hc = mul3(ta_inv, mul3(Mat3{h.m[0], h.m[1], h.m[2], h.m[3], h.m[4], h.m[5], h.m[6], h.m[7], h.m[8]}, tb));
  if (std::abs(hc[8]) < kSingularTolerance) return std::nullopt;
  for (auto& v : hc) v /= hc[8];
  return hc;
}

// Focal length from the centered H'. M = K^-1 H' K must be a scaled rotation:
// its first two columns, and its first two rows, are orthogonal and of equal
// length. Each pair of constraints gives f^2; keep the better-conditioned one
// (larger denominator) if positive. Returns 0 when there is no estimate.
auto focal_from_centered(const Mat3& m) -> float {
  const auto pick = [](float num1, float den1, float num2, float den2) -> float {
    const auto v1 = std::abs(den1) > kMinFocalDenominator ? num1 / den1 : -1.0f;
    const auto v2 = std::abs(den2) > kMinFocalDenominator ? num2 / den2 : -1.0f;
    const auto first = std::abs(den1) >= std::abs(den2);
    const auto best = first ? v1 : v2, other = first ? v2 : v1;
    return best > 0 ? best : other;  // <= 0 means no estimate
  };
  const auto f2_cols = pick(-(m[0] * m[1] + m[3] * m[4]), m[6] * m[7],
                            m[0] * m[0] + m[3] * m[3] - m[1] * m[1] - m[4] * m[4], m[7] * m[7] - m[6] * m[6]);
  // The row constraints are linear in 1/f^2: num / den = 1/f^2.
  const auto inv_f2_rows = pick(-(m[0] * m[3] + m[1] * m[4]), m[2] * m[5],
                                m[0] * m[0] + m[1] * m[1] - m[3] * m[3] - m[4] * m[4], m[5] * m[5] - m[2] * m[2]);
  if (f2_cols > 0 && inv_f2_rows > 0) return std::sqrt(std::sqrt(f2_cols / inv_f2_rows));  // geometric mean
  if (f2_cols > 0) return std::sqrt(f2_cols);
  if (inv_f2_rows > 0) return 1 / std::sqrt(inv_f2_rows);
  return 0;
}

// R = K^-1 H' K, scaled to det 1, then made orthonormal by Gram-Schmidt on its
// rows (r2 = r0 x r1 keeps it a proper rotation). Empty if det <= 0.
auto rotation_from_centered(const Mat3& m, float f) -> std::optional<Mat3> {
  auto r = Mat3{m[0], m[1], m[2] / f, m[3], m[4], m[5] / f, f * m[6], f * m[7], m[8]};
  const auto det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) +
                   r[2] * (r[3] * r[7] - r[4] * r[6]);
  if (det <= 0) return std::nullopt;
  const auto scale = std::cbrt(det);
  for (auto& v : r) v /= scale;
  const auto dot = [&](int32_t i, int32_t j) { return r[i * 3] * r[j * 3] + r[i * 3 + 1] * r[j * 3 + 1] + r[i * 3 + 2] * r[j * 3 + 2]; };
  const auto normalize = [&](int32_t i) {
    const auto n = std::sqrt(dot(i, i));
    for (auto k = int32_t{0}; k < 3; ++k) r[i * 3 + k] /= n;
  };
  normalize(0);
  const auto d01 = dot(0, 1);
  for (auto k = int32_t{0}; k < 3; ++k) r[3 + k] -= d01 * r[k];
  normalize(1);
  r[6] = r[1] * r[5] - r[2] * r[4];
  r[7] = r[2] * r[3] - r[0] * r[5];
  r[8] = r[0] * r[4] - r[1] * r[3];
  return r;
}

// Ray through pixel p of an image centered at c, in that camera's frame.
auto ray_through(Point2 p, Point2 c, float f) -> Ray {
  return {.x = (p.x - c.x) / f, .y = (p.y - c.y) / f, .z = 1};
}

auto angle_between(Ray d, Ray e) -> float {
  const auto dot = d.x * e.x + d.y * e.y + d.z * e.z;
  const auto norms = std::sqrt((d.x * d.x + d.y * d.y + d.z * d.z) * (e.x * e.x + e.y * e.y + e.z * e.z));
  return std::acos(std::min(1.0f, dot / norms));
}

// Whether the camera reproduces h: for each of B's corners, the ray h implies
// in A's frame and the ray the camera implies (R times B's ray) differ by at
// most max_error px, measured as f times their angle. An angle, unlike a
// distance in A's image plane, isn't inflated by perspective for corners far
// off A's axis.
auto reproduces(const Homography& h, const Camera& camera, const ImageView& a, const ImageView& b, float max_error)
    -> bool {
  const auto ca = center_of(a), cb = center_of(b);
  for (const auto corner : corners_of(b)) {
    auto p = Point2{};
    if (!project(h, corner, p)) return false;
    const auto by_h = ray_through(p, ca, camera.f);
    const auto by_camera = transform(camera.r, ray_through(corner, cb, camera.f));
    if (!(camera.f * angle_between(by_h, by_camera) <= max_error)) return false;
  }
  return true;
}

// Focal length and rotation from H, assuming a camera that only rotates
// (see common.h). Empty if no plausible camera reproduces H.
auto camera_from_homography(const Homography& h, const ImageView& a, const ImageView& b) -> std::optional<Camera> {
  const auto ca = center_of(a), cb = center_of(b);
  const auto m = centered(h, ca, cb);
  if (!m) return std::nullopt;
  const auto f = focal_from_centered(*m);
  const auto width = (float)a.width;
  if (!(f >= kMinFocalScale * width && f <= kMaxFocalScale * width)) return std::nullopt;
  const auto r = rotation_from_centered(*m, f);
  if (!r) return std::nullopt;

  auto camera = Camera{.f = f, .r = {}};
  std::copy(r->begin(), r->end(), camera.r);
  if (!reproduces(h, camera, a, b, kMaxCameraModelError * width)) return std::nullopt;
  return camera;
}

// Pixel where the ray hits an image centered at c with focal length f. False
// if the ray points away from the image plane.
auto project_ray(Ray d, float f, Point2 c, Point2& out) -> bool {
  if (d.z <= kMinDepth) return false;
  out = Point2{.x = f * d.x / d.z + c.x, .y = f * d.y / d.z + c.y};
  return true;
}

// Canvas pixel (0, 0) sits at (x0, y0) in panorama coordinates.
struct Canvas {
  int32_t x0;
  int32_t y0;
  uint32_t width;
  uint32_t height;

  // Panorama coordinates of canvas column cx, row cy, and pixel (cx, cy).
  auto x(uint32_t cx) const -> float { return (float)((int32_t)cx + x0); }
  auto y(uint32_t cy) const -> float { return (float)((int32_t)cy + y0); }
  auto point(uint32_t cx, uint32_t cy) const -> Point2 { return {.x = x(cx), .y = y(cy)}; }
};

// Bounding box of panorama-coordinate points, in whole pixels.
struct Bounds {
  float min_x = std::numeric_limits<float>::max();
  float min_y = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float max_y = std::numeric_limits<float>::lowest();

  auto add(Point2 p) -> void {
    min_x = std::min(min_x, p.x);
    min_y = std::min(min_y, p.y);
    max_x = std::max(max_x, p.x);
    max_y = std::max(max_y, p.y);
  }

  // Empty if the canvas would exceed kMaxCanvasScale times A's area. Checked
  // in float first, so wild coordinates can't overflow the integer sizes.
  auto canvas(const ImageView& a) const -> std::optional<Canvas> {
    const auto area = (max_x - min_x + 1) * (max_y - min_y + 1);
    if (!(area <= kMaxCanvasScale * (float)a.width * (float)a.height)) return std::nullopt;
    const auto x0 = (int32_t)std::floor(min_x), y0 = (int32_t)std::floor(min_y);
    return Canvas{
        .x0 = x0,
        .y0 = y0,
        .width = (uint32_t)((int32_t)std::ceil(max_x) - x0 + 1),
        .height = (uint32_t)((int32_t)std::ceil(max_y) - y0 + 1),
    };
  }
};

// Calls visit(x, y) for points along the image border, every
// kBorderSampleStep px, corners included.
template <class Visit>
auto for_each_border_point(const ImageView& img, Visit visit) -> void {
  const auto w = img.width - 1, h = img.height - 1;
  for (auto x = uint32_t{0};; x = std::min(x + kBorderSampleStep, w)) {
    visit((float)x, 0.0f);
    visit((float)x, (float)h);
    if (x == w) break;
  }
  for (auto y = uint32_t{0};; y = std::min(y + kBorderSampleStep, h)) {
    visit(0.0f, (float)y);
    visit((float)w, (float)y);
    if (y == h) break;
  }
}

// Planar panorama: A's frame, extended. A's pixels map to themselves.
struct PlanarMapping {
  static constexpr auto kExactA = true;  // to_a always lands on a whole pixel

  Homography h_inv;  // panorama (A's frame) -> B
  Canvas canvas;

  auto to_a(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    p = canvas.point(cx, cy);
    return true;
  }
  auto to_b(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    return project(h_inv, canvas.point(cx, cy), p);
  }
};

auto planar_mapping(const ImageView& a, const ImageView& b, const Homography& h) -> std::optional<PlanarMapping> {
  const auto h_inv = invert(h);
  if (!h_inv) return std::nullopt;
  auto bounds = Bounds{};
  bounds.add({0, 0});
  bounds.add({(float)(a.width - 1), (float)(a.height - 1)});
  for (const auto corner : corners_of(b)) {
    auto p = Point2{};
    if (!project(h, corner, p)) return std::nullopt;
    bounds.add(p);
  }
  const auto canvas = bounds.canvas(a);
  if (!canvas) return std::nullopt;
  return PlanarMapping{.h_inv = *h_inv, .canvas = *canvas};
}

// Cylindrical panorama around A's vertical axis: canvas pixel (u, v) is the
// ray (sin t, v / f, cos t) with t = u / f, in A's camera frame. The camera only
// shapes the canvas: B is reached through H itself, so the overlap is aligned as
// well as H aligns it, not as well as the camera model approximates H.
struct CylindricalMapping {
  static constexpr auto kExactA = false;

  float f;
  Point2 center_a;
  Mat3 ray_to_b;  // ray in A's frame -> homogeneous pixel of B: H^-1 * K_A
  Canvas canvas;
  std::unique_ptr<float[]> sin_t;  // per canvas column
  std::unique_ptr<float[]> cos_t;

  auto ray(uint32_t cx, uint32_t cy) const -> Ray {
    return {.x = sin_t[cx], .y = canvas.y(cy) / f, .z = cos_t[cx]};
  }
  auto to_a(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    return project_ray(ray(cx, cy), f, center_a, p);
  }
  auto to_b(uint32_t cx, uint32_t cy, Point2& p) const -> bool {
    const auto q = transform(ray_to_b.data(), ray(cx, cy));
    if (q.z <= kMinDepth) return false;
    p = Point2{.x = q.x / q.z, .y = q.y / q.z};
    return true;
  }
};

// Cylinder of radius f (the camera's focal length) showing A and B mapped by h.
auto cylindrical_mapping(const ImageView& a, const ImageView& b, const Homography& h, float f)
    -> std::optional<CylindricalMapping> {
  const auto h_inv = invert(h);
  if (!h_inv) return std::nullopt;
  const auto ca = center_of(a);
  // Border points of each image, as rays in A's frame, onto the cylinder.
  auto bounds = Bounds{};
  const auto add_ray = [&](Ray d) {
    bounds.add({.x = f * std::atan2(d.x, d.z), .y = f * d.y / std::hypot(d.x, d.z)});
  };
  for_each_border_point(a, [&](float x, float y) { add_ray({.x = (x - ca.x) / f, .y = (y - ca.y) / f, .z = 1}); });
  for_each_border_point(b, [&](float x, float y) {
    const auto q = transform(h.m, {.x = x, .y = y, .z = 1});  // homogeneous pixel of A
    add_ray({.x = (q.x - ca.x * q.z) / f, .y = (q.y - ca.y * q.z) / f, .z = q.z});
  });
  const auto canvas = bounds.canvas(a);
  if (!canvas) return std::nullopt;

  const auto k_a = Mat3{f, 0, ca.x, 0, f, ca.y, 0, 0, 1};
  auto mapping = CylindricalMapping{
      .f = f,
      .center_a = ca,
      .ray_to_b = mul3(std::to_array(h_inv->m), k_a),
      .canvas = *canvas,
      .sin_t = std::make_unique_for_overwrite<float[]>(canvas->width),
      .cos_t = std::make_unique_for_overwrite<float[]>(canvas->width),
  };
  for (auto cx = uint32_t{0}; cx < canvas->width; ++cx) {
    const auto t = canvas->x(cx) / f;
    mapping.sin_t[cx] = std::sin(t);
    mapping.cos_t[cx] = std::cos(t);
  }
  return mapping;
}

auto smoothstep(float t) -> float {
  return t * t * (3 - 2 * t);
}

// Distance (+1) from p to the border of img.
auto edge_distance(const ImageView& img, Point2 p) -> float {
  return std::min(std::min(p.x, p.y), std::min((float)(img.width - 1) - p.x, (float)(img.height - 1) - p.y)) + 1;
}

// Feathering weight of B where A (at qa) and B (at qb) both cover a pixel:
// each image fades out toward its own border (see common.h).
auto overlap_weight_b(const ImageView& a, Point2 qa, const ImageView& b, Point2 qb) -> float {
  const auto da = edge_distance(a, qa), db = edge_distance(b, qb);
  return smoothstep(db / (da + db));
}

auto inside(const ImageView& img, Point2 p) -> bool {
  return p.x >= 0 && p.y >= 0 && p.x <= (float)(img.width - 1) && p.y <= (float)(img.height - 1);
}

// Bilinear sample of all channels at q, which must lie inside the image.
auto sample_bilinear(const ImageView& img, Point2 q, std::array<float, kChannels>& out) -> void {
  const auto x0 = (uint32_t)q.x, y0 = (uint32_t)q.y;  // q >= 0, so truncation is floor
  const auto x1 = std::min(x0 + 1, img.width - 1), y1 = std::min(y0 + 1, img.height - 1);
  const auto fx = q.x - (float)x0, fy = q.y - (float)y0;
  const auto* p00 = &img.buffer[((uint64_t)y0 * img.width + x0) * kChannels];
  const auto* p10 = &img.buffer[((uint64_t)y0 * img.width + x1) * kChannels];
  const auto* p01 = &img.buffer[((uint64_t)y1 * img.width + x0) * kChannels];
  const auto* p11 = &img.buffer[((uint64_t)y1 * img.width + x1) * kChannels];
  for (auto c = uint32_t{0}; c < kChannels; ++c) {
    const auto top = p00[c] + fx * (p10[c] - p00[c]);
    const auto bottom = p01[c] + fx * (p11[c] - p01[c]);
    out[c] = top + fy * (bottom - top);
  }
}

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
  for (auto cy = uint32_t{0}; cy < canvas.height; ++cy) {
    for (auto cx = uint32_t{0}; cx < canvas.width; ++cx) {
      auto qa = Point2{}, qb = Point2{};
      const auto in_a = mapping.to_a(cx, cy, qa) && inside(a, qa);
      const auto in_b = mapping.to_b(cx, cy, qb) && inside(b, qb);
      if (!in_a && !in_b) continue;

      auto pa = std::array<float, kChannels>{}, pb = std::array<float, kChannels>{};
      if (in_a) {
        if constexpr (Mapping::kExactA) {
          const auto* src = &a.buffer[((uint64_t)qa.y * a.width + (uint64_t)qa.x) * kChannels];
          std::copy_n(src, kChannels, pa.begin());
        } else {
          sample_bilinear(a, qa, pa);
        }
      }
      if (in_b) sample_bilinear(b, qb, pb);
      const auto weight_b = !in_a ? 1.0f : !in_b ? 0.0f : overlap_weight_b(a, qa, b, qb);

      auto* dst = &out.buffer[((uint64_t)cy * out.width + cx) * kChannels];
      for (auto c = uint32_t{0}; c < kChannels; ++c) {
        const auto v = pa[c] + weight_b * (pb[c] - pa[c]);
        dst[c] = std::clamp(v + 0.5f, 0.0f, 255.0f);
      }
    }
  }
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
    if (const auto mapping = cylindrical_mapping(images[0], images[1], homography->h, camera->f))
      return warp_blend(images[0], images[1], *mapping);
  }
  if (const auto mapping = planar_mapping(images[0], images[1], homography->h))
    return warp_blend(images[0], images[1], *mapping);
  return std::nullopt;
}
