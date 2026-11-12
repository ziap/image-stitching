#pragma once

#include <cstdint>
#include <memory>

// All images are interleaved RGB, 8 bits per channel.
inline constexpr auto kChannels = uint32_t{3};

template <class Storage>
struct Image {
  uint32_t width;
  uint32_t height;
  Storage buffer;
};

using ImageView = Image<uint8_t*>;
using OwnedImage = Image<std::unique_ptr<uint8_t[]>>;
// Single-channel 8-bit image: same layout as OwnedImage, one byte per pixel.
using GrayImage = Image<std::unique_ptr<uint8_t[]>>;

// ---- Stage 1: preprocessing parameters, shared by every version ----------
// All arithmetic is integer, so CPU and GPU versions produce identical bytes.

// Grayscale: BT.601 luma in 8-bit fixed point. Weights sum to 256.
inline constexpr auto kGrayR = uint32_t{77}, kGrayG = uint32_t{150}, kGrayB = uint32_t{29};
inline constexpr auto kGrayShift = uint32_t{8};
static_assert(kGrayR + kGrayG + kGrayB == uint32_t{1} << kGrayShift);

// Blur: 11-tap binomial (row 10 of Pascal's triangle), sigma = sqrt(10)/2 ~ 1.58.
// Applied separably (horizontal pass, then vertical), each pass rounded back to
// 8 bits. Pixels outside the image take the value of the nearest edge pixel.
inline constexpr auto kBlurRadius = int32_t{5};
inline constexpr uint32_t kBlurKernel[2 * kBlurRadius + 1] = {1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1};
inline constexpr auto kBlurShift = uint32_t{10};
static_assert([] {
  auto sum = uint32_t{0};
  for (const auto k : kBlurKernel) sum += k;
  return sum == uint32_t{1} << kBlurShift;
}());

// images[0] is the left image (A), images[1] is the right image (B),
// which gets warped onto A's frame.
using StitchFn = auto (*)(ImageView images[2]) -> OwnedImage;
