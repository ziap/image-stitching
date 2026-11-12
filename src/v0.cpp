#include "v0.h"

#include <algorithm>
#include <array>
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
auto is_local_max(const int64_t* scores, uint32_t width, int32_t x, int32_t y) -> bool {
  const auto* row = &scores[(uint64_t)y * width + x];
  const auto s = row[0];
  return s > row[-(int64_t)width - 1] && s > row[-(int64_t)width] && s > row[-(int64_t)width + 1] &&
         s > row[-1] && s >= row[1] && s >= row[width - 1] && s >= row[width] && s >= row[width + 1];
}

// Returns up to kMaxKeypoints keypoints, sorted by (score desc, y asc, x asc).
auto detect(const GrayImage& img) -> std::unique_ptr<KeypointList> {
  const auto w = (int32_t)img.width, h = (int32_t)img.height;
  const auto n = (uint64_t)img.width * img.height;

  // FAST + Harris into a dense score map.
  auto scores = std::make_unique_for_overwrite<int64_t[]>(n);
  std::fill_n(scores.get(), n, kNoScore);
  for (auto y = kBorder; y < h - kBorder; ++y)
    for (auto x = kBorder; x < w - kBorder; ++x)
      if (is_fast_corner(img, x, y)) scores[(uint64_t)y * img.width + x] = harris_score(img, x, y);

  // Non-maximum suppression over positive (corner) scores, compacted into a
  // list in raster order. kNoScore is negative, so it is skipped too.
  auto candidates = make_list<CandidateList>();
  for (auto y = kBorder; y < h - kBorder; ++y) {
    for (auto x = kBorder; x < w - kBorder; ++x) {
      const auto s = scores[(uint64_t)y * img.width + x];
      if (s > 0 && is_local_max(scores.get(), img.width, x, y))
        candidates->push(Keypoint{.x = x, .y = y, .score = s});
    }
  }

  // Top-K by (score desc, y asc, x asc): a total order, so every version
  // returns the same list whatever order compaction produced.
  const auto k = std::min(candidates->len, kMaxKeypoints);
  auto* first = candidates->data;
  std::partial_sort(first, first + k, first + candidates->len, [](const Keypoint& p, const Keypoint& q) {
    if (p.score != q.score) return p.score > q.score;
    if (p.y != q.y) return p.y < q.y;
    return p.x < q.x;
  });

  auto out = make_list<KeypointList>();
  std::copy_n(first, k, out->data);
  out->len = k;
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
  [[maybe_unused]] const auto keypoints = std::array{detect(pre[0].gray), detect(pre[1].gray)};

  // TODO: stages 3-6.
  return side_by_side(images[0], images[1]);
}
