#include "v0.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>

namespace {

struct Preprocessed {
  GrayImage gray;     // unblurred, for keypoint detection
  GrayImage blurred;  // for descriptors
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

auto blur_horizontal(const GrayImage& src, GrayImage& dst) -> void {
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
}

auto blur_vertical(const GrayImage& src, GrayImage& dst) -> void {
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
}

auto preprocess(const ImageView& src) -> Preprocessed {
  auto out = Preprocessed{
      .gray = to_gray(src),
      .blurred = make_gray(src.width, src.height),
  };
  auto tmp = make_gray(src.width, src.height);
  blur_horizontal(out.gray, tmp);
  blur_vertical(tmp, out.blurred);
  return out;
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

// Keeps a candidate only if its score beats its 8 neighbors. Ties are broken
// by raster order: strictly greater than the 4 neighbors before it, at least
// equal to the 4 after it, so exactly one of two equal neighbors survives.
// `center` points into a score map whose rows are `width` long.
auto is_local_max(const int64_t* center, uint32_t width) -> bool {
  const auto s = center[0];
  return s > center[-(int64_t)width - 1] && s > center[-(int64_t)width] && s > center[-(int64_t)width + 1] &&
         s > center[-1] && s >= center[1] && s >= center[width - 1] && s >= center[width] && s >= center[width + 1];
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
auto local_maxima(const int64_t* scores, const GrayImage& img) -> std::unique_ptr<CandidateList> {
  const auto w = (int32_t)img.width, h = (int32_t)img.height;
  auto candidates = make_list<CandidateList>();
  for (auto y = kBorder; y < h - kBorder; ++y) {
    for (auto x = kBorder; x < w - kBorder; ++x) {
      const auto* center = &scores[(uint64_t)y * img.width + x];
      if (*center > 0 && is_local_max(center, img.width)) candidates->push(Keypoint{.x = x, .y = y, .score = *center});
    }
  }
  return candidates;
}

// The kMaxKeypoints best candidates by (score desc, y asc, x asc): a total
// order, so every version returns the same list whatever order compaction
// produced. Reorders `candidates`.
auto strongest(CandidateList& candidates) -> std::unique_ptr<KeypointList> {
  const auto k = std::min(candidates.len, kMaxKeypoints);
  auto* first = candidates.data;
  std::partial_sort(first, first + k, first + candidates.len, [](const Keypoint& p, const Keypoint& q) {
    if (p.score != q.score) return p.score > q.score;
    if (p.y != q.y) return p.y < q.y;
    return p.x < q.x;
  });
  auto out = make_list<KeypointList>();
  std::copy_n(first, k, out->data);
  out->len = k;
  return out;
}

// Returns up to kMaxKeypoints keypoints, sorted by (score desc, y asc, x asc).
auto detect(const GrayImage& img) -> std::unique_ptr<KeypointList> {
  const auto scores = score_map(img);
  const auto candidates = local_maxima(scores.get(), img);
  return strongest(*candidates);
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

auto describe_one(const GrayImage& img, const Keypoint& kp) -> Descriptor {
  const auto& pattern = kBriefPatterns[orientation_bin(img, kp.x, kp.y)];
  auto d = Descriptor{};
  for (auto i = int32_t{0}; i < kDescriptorBits; ++i) {
    const auto* t = pattern[i];
    if (at(img, kp.x + t[0], kp.y + t[1]) < at(img, kp.x + t[2], kp.y + t[3]))
      d.bits[i / 32] |= uint32_t{1} << (i % 32);
  }
  return d;
}

// One descriptor per keypoint, in the same order. `img` is the blurred image.
auto describe(const GrayImage& img, const KeypointList& keypoints) -> std::unique_ptr<DescriptorList> {
  auto out = make_list<DescriptorList>();
  for (auto i = uint32_t{0}; i < keypoints.len; ++i) out->push(describe_one(img, keypoints.data[i]));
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

// Placeholder output until stage 6 exists: A and B side by side, top-aligned,
// with black padding if the heights differ.
auto side_by_side(const ImageView& a, const ImageView& b) -> OwnedImage {
  const auto width = a.width + b.width;
  const auto height = std::max(a.height, b.height);
  const auto out_stride = (uint64_t)width * kChannels;
  auto out = OwnedImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique<uint8_t[]>(out_stride * height),  // zeroed
  };

  const auto a_stride = (uint64_t)a.width * kChannels;
  const auto b_stride = (uint64_t)b.width * kChannels;
  for (auto y = uint64_t{0}; y < a.height; ++y)
    std::memcpy(&out.buffer[y * out_stride], &a.buffer[y * a_stride], a_stride);
  for (auto y = uint64_t{0}; y < b.height; ++y)
    std::memcpy(&out.buffer[y * out_stride + a_stride], &b.buffer[y * b_stride], b_stride);
  return out;
}

}  // namespace

auto stitch_v0(ImageView images[2]) -> OwnedImage {
  const auto pre = std::array{preprocess(images[0]), preprocess(images[1])};
  const auto keypoints = std::array{detect(pre[0].gray), detect(pre[1].gray)};
  const auto descriptors = std::array{
      describe(pre[0].blurred, *keypoints[0]),
      describe(pre[1].blurred, *keypoints[1]),
  };
  [[maybe_unused]] const auto matches = match(*descriptors[0], *descriptors[1]);

  // TODO: stages 5-6.
  return side_by_side(images[0], images[1]);
}
