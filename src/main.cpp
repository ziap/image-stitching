#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "common.h"
#include "v0.h"

// Stand-in for C++23 std::println, whose <print> header needs GCC 14+
// (newer than Colab's default compiler).
template <class... Args>
static void println(std::FILE* out, std::format_string<Args...> fmt, Args&&... args) {
  std::string line = std::format(fmt, std::forward<Args>(args)...);
  line += '\n';
  std::fputs(line.c_str(), out);
}

static constexpr StitchFn kVersions[] = {
    stitch_v0,
};
static constexpr int kVersionCount = sizeof(kVersions) / sizeof(kVersions[0]);

static void usage(std::string_view prog) {
  println(stderr,
          "usage: {} <left_image> <right_image> <output_image> "
          "--version <0..{}> [--runs N]",
          prog, kVersionCount - 1);
  std::exit(1);
}

static ImageView load(const char* path) {
  int w, h, n;
  uint8_t* data = stbi_load(path, &w, &h, &n, kChannels);
  if (!data) {
    println(stderr, "failed to load {}: {}", path, stbi_failure_reason());
    std::exit(1);
  }
  return {uint32_t(w), uint32_t(h), data};
}

static bool save(const char* path, const OwnedImage& img) {
  std::string_view p(path);
  int w = int(img.width), h = int(img.height);
  const uint8_t* data = img.buffer.get();
  if (p.ends_with(".png")) return stbi_write_png(path, w, h, kChannels, data, w * kChannels);
  if (p.ends_with(".jpg") || p.ends_with(".jpeg")) return stbi_write_jpg(path, w, h, kChannels, data, 95);
  if (p.ends_with(".bmp")) return stbi_write_bmp(path, w, h, kChannels, data);
  println(stderr, "unsupported output format: {} (use .png, .jpg or .bmp)", path);
  return false;
}

int main(int argc, char** argv) {
  const char* positional[3];
  int npos = 0;
  int version = -1;
  int runs = 5;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--version" && i + 1 < argc) {
      version = std::atoi(argv[++i]);
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::atoi(argv[++i]);
    } else if (!arg.starts_with('-') && npos < 3) {
      positional[npos++] = argv[i];
    } else {
      usage(argv[0]);
    }
  }
  if (npos != 3 || version < 0 || version >= kVersionCount || runs < 1) usage(argv[0]);

  ImageView images[2] = {load(positional[0]), load(positional[1])};
  StitchFn stitch = kVersions[version];

  // Warm-up run, excluded from timing.
  OwnedImage result = stitch(images);

  using clock = std::chrono::high_resolution_clock;
  double total_ms = 0, min_ms = 1e300;
  for (int r = 0; r < runs; ++r) {
    auto t0 = clock::now();
    result = stitch(images);
    auto t1 = clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    if (ms < min_ms) min_ms = ms;
  }
  println(stdout, "version {}: {}x{} + {}x{} -> {}x{}, avg {:.3f} ms, min {:.3f} ms over {} runs",
          version, images[0].width, images[0].height, images[1].width, images[1].height,
          result.width, result.height, total_ms / runs, min_ms, runs);

  bool ok = save(positional[2], result);
  stbi_image_free(images[0].buffer);
  stbi_image_free(images[1].buffer);
  if (!ok) {
    println(stderr, "failed to write {}", positional[2]);
    return 1;
  }
  return 0;
}
