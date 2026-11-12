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

// ---- Stage 2: keypoint detection parameters --------------------------------

// FAST-9: a pixel is a corner candidate if at least kFastArc contiguous pixels
// on the radius-3 circle are all brighter than center + kFastThreshold, or all
// darker than center - kFastThreshold.
inline constexpr auto kFastThreshold = int32_t{12};
inline constexpr auto kFastArc = int32_t{9};
// Circle offsets {dx, dy}, clockwise from the top. Indices 0, 4, 8, 12 are the
// compass points used for early rejection.
inline constexpr int32_t kFastCircle[16][2] = {
    {0, -3}, {1, -3}, {2, -2}, {3, -1}, {3, 0}, {3, 1}, {2, 2}, {1, 3},
    {0, 3}, {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3},
};

// Harris score on Sobel gradients summed over a (2r+1)^2 window, with
// k = 1/kHarrisKInv = 0.04. Ranked by the integer
//   kHarrisKInv * (A*B - C^2) - (A + B)^2,
// which orders corners exactly like det - k * trace^2. Only positive scores
// (corners, not edges or flat regions) become keypoints.
inline constexpr auto kHarrisRadius = int32_t{3};
inline constexpr auto kHarrisKInv = int64_t{25};

// No keypoint closer than this to the image edge, so every later window
// (Harris, orientation circle, rotated BRIEF pattern) stays inside the image.
inline constexpr auto kBorder = int32_t{32};

// Capacity for corners surviving non-maximum suppression, and the number kept
// after ranking by (score desc, y asc, x asc).
inline constexpr auto kMaxCandidates = uint32_t{1} << 19;
inline constexpr auto kMaxKeypoints = uint32_t{2000};

// ---- Stage 3: description parameters (ORB) ---------------------------------
// Both orientation and BRIEF tests run on the blurred image.

// Orientation: intensity centroid (m10, m01) over the disc of this radius,
// quantized to kAngleBins sectors of 12 degrees by integer cross products
// against kAngleBoundaries (no atan2, so every version picks the same bin).
inline constexpr auto kPatchRadius = int32_t{15};
inline constexpr auto kAngleBins = int32_t{30};

// Rotated BRIEF: bit i is set when I(p_i) < I(q_i), with the pair taken from
// kBriefPatterns[bin]. Points lie within kPatchRadius of the keypoint.
inline constexpr auto kDescriptorBits = int32_t{256};
inline constexpr auto kDescriptorWords = kDescriptorBits / 32;

// Seed for the BRIEF point pairs. build.sh runs tools/gen_brief_pattern.cpp
// with it to produce generated/brief_pattern.h (kBriefPatterns and
// kAngleBoundaries). Changing it changes every descriptor.
inline constexpr uint64_t kBriefSeed[4] = {
    0xadcb38503b2b8d12, 0x631a3907b784974b, 0x5bb76dbb5e5cd456, 0x5760363a8f38a396,
};

// The generator includes this file to read the parameters above, before the
// header it produces exists.
#ifndef GEN_BRIEF_PATTERN
#include "brief_pattern.h"
#endif

static_assert(kPatchRadius + 1 < kBorder, "rotated pattern must stay inside the image");

// ---- Stage 4: matching parameters -------------------------------------------

// Brute-force nearest neighbor by Hamming distance, A -> B and B -> A. Ties go
// to the lowest index. A pair (a, b) is a match when:
//   - lowe's ratio test: best < (kRatioNum / kRatioDen) * second best,
//     checked as best * kRatioDen < second * kRatioNum (0.8, in integers);
//   - best <= kMaxMatchDistance (of kDescriptorBits);
//   - cross-check: b's nearest neighbor in A is a.
inline constexpr auto kRatioNum = uint32_t{4};
inline constexpr auto kRatioDen = uint32_t{5};
inline constexpr auto kMaxMatchDistance = uint32_t{64};

// ---- Shared containers ------------------------------------------------------

// Fixed-capacity list. Large instances live on the heap behind a unique_ptr.
template <class T, uint32_t N>
struct BoundedList {
  uint32_t len;
  T data[N];

  // Appends x. Returns false and drops x when the list is full.
  auto push(const T& x) -> bool {
    if (len == N) return false;
    data[len++] = x;
    return true;
  }
};

// Heap-allocates an empty list without zeroing its storage.
template <class List>
auto make_list() -> std::unique_ptr<List> {
  auto list = std::make_unique_for_overwrite<List>();
  list->len = 0;
  return list;
}

struct Keypoint {
  int32_t x;
  int32_t y;
  int64_t score;  // Harris score, see kHarrisKInv
};

using KeypointList = BoundedList<Keypoint, kMaxKeypoints>;

struct Descriptor {
  uint32_t bits[kDescriptorWords];  // bit i lives in bits[i / 32], position i % 32
};

// descriptors->data[i] describes keypoints->data[i].
using DescriptorList = BoundedList<Descriptor, kMaxKeypoints>;

struct Match {
  uint32_t a;         // index into image A's keypoints/descriptors
  uint32_t b;         // index into image B's keypoints/descriptors
  uint32_t distance;  // Hamming distance between the two descriptors
};

// Sorted by a ascending; each a and each b appears at most once.
using MatchList = BoundedList<Match, kMaxKeypoints>;

// images[0] is the left image (A), images[1] is the right image (B),
// which gets warped onto A's frame.
using StitchFn = auto (*)(ImageView images[2]) -> OwnedImage;
