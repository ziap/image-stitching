#include "v0.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace {

struct Preprocessed {
  GrayImage gray;     // unblurred, for keypoint detection
  GrayImage blurred;  // for descriptors
};

auto make_gray(uint32_t width, uint32_t height) -> GrayImage {
  return GrayImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique_for_overwrite<uint8_t[]>(uint64_t{width} * height),
  };
}

// ---- Stage 1: preprocessing ------------------------------------------------

auto to_gray(const ImageView& src) -> GrayImage {
  auto dst = make_gray(src.width, src.height);
  const auto n = uint64_t{src.width} * src.height;
  for (auto i = uint64_t{0}; i < n; ++i) {
    const auto* px = &src.buffer[i * kChannels];
    const auto y = kGrayR * px[0] + kGrayG * px[1] + kGrayB * px[2];
    dst.buffer[i] = uint8_t((y + (uint32_t{1} << (kGrayShift - 1))) >> kGrayShift);
  }
  return dst;
}

auto round_blur(uint32_t sum) -> uint8_t {
  return uint8_t((sum + (uint32_t{1} << (kBlurShift - 1))) >> kBlurShift);
}

auto blur_horizontal(const GrayImage& src, GrayImage& dst) -> void {
  const auto w = int32_t(src.width), h = int32_t(src.height);
  for (auto y = int32_t{0}; y < h; ++y) {
    const auto* in = &src.buffer[uint64_t(y) * src.width];
    auto* out = &dst.buffer[uint64_t(y) * dst.width];
    for (auto x = int32_t{0}; x < w; ++x) {
      auto sum = uint32_t{0};
      for (auto k = -kBlurRadius; k <= kBlurRadius; ++k)
        sum += kBlurKernel[k + kBlurRadius] * in[std::clamp(x + k, int32_t{0}, w - 1)];
      out[x] = round_blur(sum);
    }
  }
}

auto blur_vertical(const GrayImage& src, GrayImage& dst) -> void {
  const auto w = int32_t(src.width), h = int32_t(src.height);
  for (auto y = int32_t{0}; y < h; ++y) {
    auto* out = &dst.buffer[uint64_t(y) * dst.width];
    for (auto x = int32_t{0}; x < w; ++x) {
      auto sum = uint32_t{0};
      for (auto k = -kBlurRadius; k <= kBlurRadius; ++k) {
        const auto row = uint64_t(std::clamp(y + k, int32_t{0}, h - 1));
        sum += kBlurKernel[k + kBlurRadius] * src.buffer[row * src.width + uint64_t(x)];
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

// Placeholder output until stages 2-6 exist: A and B side by side, top-aligned,
// with black padding if the heights differ.
auto side_by_side(const ImageView& a, const ImageView& b) -> OwnedImage {
  const auto width = a.width + b.width;
  const auto height = std::max(a.height, b.height);
  const auto out_stride = uint64_t{width} * kChannels;
  auto out = OwnedImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique<uint8_t[]>(out_stride * height),  // zeroed
  };

  const auto a_stride = uint64_t{a.width} * kChannels;
  const auto b_stride = uint64_t{b.width} * kChannels;
  for (auto y = uint64_t{0}; y < a.height; ++y)
    std::memcpy(&out.buffer[y * out_stride], &a.buffer[y * a_stride], a_stride);
  for (auto y = uint64_t{0}; y < b.height; ++y)
    std::memcpy(&out.buffer[y * out_stride + a_stride], &b.buffer[y * b_stride], b_stride);
  return out;
}

}  // namespace

auto stitch_v0(ImageView images[2]) -> OwnedImage {
  [[maybe_unused]] const auto pre = std::array{preprocess(images[0]), preprocess(images[1])};

  // TODO: stages 2-6.
  return side_by_side(images[0], images[1]);
}
