#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "common.h"
#include "v0.h"

// Stand-in for C++23 std::println, whose <print> header needs GCC 14+
// (newer than Colab's default compiler).
template <class... Args>
static auto println(std::FILE* out, std::format_string<Args...> fmt, Args&&... args) -> void {
  auto line = std::format(fmt, std::forward<Args>(args)...);
  line += '\n';
  std::fputs(line.c_str(), out);
}

static constexpr StitchFn kVersions[] = {
    stitch_v0,
};
static constexpr auto kVersionCount = int32_t(std::size(kVersions));

[[noreturn]] static auto usage(std::string_view prog) -> void {
  println(stderr,
          "usage: {} <left_image> <right_image> <output_image> "
          "--version <0..{}> [--runs N]",
          prog, kVersionCount - 1);
  std::exit(1);
}

static auto load(const char* path) -> ImageView {
  auto w = int{0}, h = int{0}, n = int{0};  // int: required by stbi_load
  auto* data = stbi_load(path, &w, &h, &n, int(kChannels));
  if (!data) {
    println(stderr, "failed to load {}: {}", path, stbi_failure_reason());
    std::exit(1);
  }
  return ImageView{.width = uint32_t(w), .height = uint32_t(h), .buffer = data};
}

static auto save(const char* path, const OwnedImage& img) -> bool {
  const auto p = std::string_view{path};
  // int: required by stbi_write_*
  const auto w = int(img.width), h = int(img.height), c = int(kChannels);
  const auto* data = img.buffer.get();
  if (p.ends_with(".png")) return stbi_write_png(path, w, h, c, data, w * c);
  if (p.ends_with(".jpg") || p.ends_with(".jpeg")) return stbi_write_jpg(path, w, h, c, data, 95);
  if (p.ends_with(".bmp")) return stbi_write_bmp(path, w, h, c, data);
  println(stderr, "unsupported output format: {} (use .png, .jpg or .bmp)", path);
  return false;
}

auto main(int argc, char** argv) -> int {
  auto positional = std::array<const char*, 3>{};
  auto npos = int32_t{0};
  auto version = int32_t{-1};
  auto runs = int32_t{5};

  for (auto i = int{1}; i < argc; ++i) {
    const auto arg = std::string_view{argv[i]};
    if (arg == "--version" && i + 1 < argc) {
      version = std::atoi(argv[++i]);
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (!arg.starts_with('-') && npos < int32_t(positional.size())) {
      positional[npos++] = argv[i];
    } else {
      usage(argv[0]);
    }
  }
  if (npos != int32_t(positional.size()) || version < 0 || version >= kVersionCount || runs < 1) usage(argv[0]);

  auto images = std::array{load(positional[0]), load(positional[1])};
  const auto stitch = kVersions[version];

  // Warm-up run, excluded from timing.
  auto result = stitch(images.data());

  using clock = std::chrono::high_resolution_clock;
  auto total_ms = 0.0;
  auto min_ms = std::numeric_limits<double>::infinity();
  for (auto r = int32_t{0}; r < runs; ++r) {
    const auto t0 = clock::now();
    result = stitch(images.data());
    const auto t1 = clock::now();
    const auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    min_ms = std::min(min_ms, ms);
  }
  println(stdout, "version {}: {}x{} + {}x{} -> {}x{}, avg {:.3f} ms, min {:.3f} ms over {} runs",
          version, images[0].width, images[0].height, images[1].width, images[1].height,
          result.width, result.height, total_ms / runs, min_ms, runs);

  const auto ok = save(positional[2], result);
  stbi_image_free(images[0].buffer);
  stbi_image_free(images[1].buffer);
  if (!ok) {
    println(stderr, "failed to write {}", positional[2]);
    return 1;
  }
  return 0;
}
