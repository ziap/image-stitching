#pragma once

#include <cstdint>
#include <memory>

// All images are interleaved RGB, 8 bits per channel.
constexpr uint32_t kChannels = 3;

template <class Storage>
struct Image {
  uint32_t width;
  uint32_t height;
  Storage buffer;
};

using ImageView = Image<uint8_t*>;
using OwnedImage = Image<std::unique_ptr<uint8_t[]>>;

// images[0] is the left image (A), images[1] is the right image (B),
// which gets warped onto A's frame.
using StitchFn = OwnedImage (*)(ImageView images[2]);
