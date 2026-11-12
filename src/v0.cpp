#include "v0.h"

#include <algorithm>
#include <cstring>

// Placeholder: concatenates A and B side by side, top-aligned, with black
// padding if the heights differ. Replace with the real pipeline.
OwnedImage stitch_v0(ImageView images[2]) {
  const ImageView& a = images[0];
  const ImageView& b = images[1];

  OwnedImage out;
  out.width = a.width + b.width;
  out.height = std::max(a.height, b.height);
  const size_t out_stride = size_t(out.width) * kChannels;
  out.buffer = std::make_unique<uint8_t[]>(out_stride * out.height);  // zeroed

  const size_t a_stride = size_t(a.width) * kChannels;
  const size_t b_stride = size_t(b.width) * kChannels;
  for (uint32_t y = 0; y < a.height; ++y)
    std::memcpy(&out.buffer[y * out_stride], &a.buffer[y * a_stride], a_stride);
  for (uint32_t y = 0; y < b.height; ++y)
    std::memcpy(&out.buffer[y * out_stride + a_stride], &b.buffer[y * b_stride], b_stride);

  return out;
}
