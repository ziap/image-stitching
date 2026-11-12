// Renders one illustration per pipeline stage for README.md, using V0's own
// stage functions (it includes v0.cpp to reach them).
//   build/render_stages <image_a> <image_b> <output_dir>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cmath>
#include <cstdio>
#include <string>

#include "print.h"
#include "v0.cpp"

namespace {

struct Rgb {
  uint8_t r;
  uint8_t g;
  uint8_t b;
};

auto view(const OwnedImage& img) -> ImageView {
  return ImageView{.width = img.width, .height = img.height, .buffer = img.buffer.get()};
}

// RGB image whose pixels the caller will all overwrite.
auto make_rgb(uint32_t width, uint32_t height) -> OwnedImage {
  return OwnedImage{
      .width = width,
      .height = height,
      .buffer = std::make_unique_for_overwrite<uint8_t[]>((uint64_t)width * height * kChannels),
  };
}

auto copy_of(const ImageView& src) -> OwnedImage {
  auto out = make_rgb(src.width, src.height);
  std::copy_n(src.buffer, (uint64_t)src.width * src.height * kChannels, out.buffer.get());
  return out;
}

auto gray_to_rgb(const GrayImage& g) -> OwnedImage {
  const auto n = (uint64_t)g.width * g.height;
  auto out = make_rgb(g.width, g.height);
  for (auto i = uint64_t{0}; i < n; ++i) std::fill_n(&out.buffer[i * kChannels], kChannels, g.buffer[i]);
  return out;
}

struct Rect {
  uint32_t x0;
  uint32_t y0;
  uint32_t width;
  uint32_t height;
};

// Nearest-neighbor crop and enlarge, so single pixels stay visible.
auto crop_zoom(const OwnedImage& src, Rect r, uint32_t zoom) -> OwnedImage {
  auto out = make_rgb(r.width * zoom, r.height * zoom);
  for (auto y = uint32_t{0}; y < out.height; ++y)
    for (auto x = uint32_t{0}; x < out.width; ++x)
      std::copy_n(&src.buffer[((uint64_t)(r.y0 + y / zoom) * src.width + r.x0 + x / zoom) * kChannels], kChannels,
                  &out.buffer[((uint64_t)y * out.width + x) * kChannels]);
  return out;
}

auto put(OwnedImage& img, int32_t x, int32_t y, Rgb c) -> void {
  if (x < 0 || y < 0 || x >= (int32_t)img.width || y >= (int32_t)img.height) return;
  auto* p = &img.buffer[((uint64_t)y * img.width + x) * kChannels];
  p[0] = c.r;
  p[1] = c.g;
  p[2] = c.b;
}

auto line(OwnedImage& img, Point2 p, Point2 q, Rgb c, int32_t thickness = 1) -> void {
  const auto steps = (int32_t)std::ceil(std::max(std::abs(q.x - p.x), std::abs(q.y - p.y))) + 1;
  const auto lo = -(thickness - 1) / 2, hi = thickness / 2;
  for (auto i = int32_t{0}; i <= steps; ++i) {
    const auto t = (float)i / (float)steps;
    const auto x = (int32_t)std::lround(p.x + t * (q.x - p.x)), y = (int32_t)std::lround(p.y + t * (q.y - p.y));
    for (auto dy = lo; dy <= hi; ++dy)
      for (auto dx = lo; dx <= hi; ++dx) put(img, x + dx, y + dy, c);
  }
}

auto circle(OwnedImage& img, Point2 center, float radius, Rgb c, int32_t thickness = 1) -> void {
  const auto steps = std::max(int32_t{16}, (int32_t)(8 * radius));
  for (auto i = int32_t{0}; i < steps; ++i) {
    const auto a0 = 2 * std::numbers::pi_v<float> * (float)i / (float)steps;
    const auto a1 = 2 * std::numbers::pi_v<float> * (float)(i + 1) / (float)steps;
    line(img, {center.x + radius * std::cos(a0), center.y + radius * std::sin(a0)},
         {center.x + radius * std::cos(a1), center.y + radius * std::sin(a1)}, c, thickness);
  }
}

auto grid(OwnedImage& img, uint32_t spacing, Rgb c) -> void {
  const auto w = (float)(img.width - 1), h = (float)(img.height - 1);
  for (auto x = uint32_t{0}; x < img.width; x += spacing) line(img, {(float)x, 0}, {(float)x, h}, c, 2);
  for (auto y = uint32_t{0}; y < img.height; y += spacing) line(img, {0, (float)y}, {w, (float)y}, c, 2);
  line(img, {w, 0}, {w, h}, c, 3);
  line(img, {0, h}, {w, h}, c, 3);
}

// Distinct, stable color per index.
auto palette(uint32_t i) -> Rgb {
  const auto hue = (float)((i * 0.618034f) - std::floor(i * 0.618034f)) * 6;
  const auto x = 1 - std::abs(std::fmod(hue, 2.0f) - 1);
  const auto rgb = hue < 1 ? std::array{1.0f, x, 0.0f}
                 : hue < 2 ? std::array{x, 1.0f, 0.0f}
                 : hue < 3 ? std::array{0.0f, 1.0f, x}
                 : hue < 4 ? std::array{0.0f, x, 1.0f}
                 : hue < 5 ? std::array{x, 0.0f, 1.0f}
                           : std::array{1.0f, 0.0f, x};
  return {(uint8_t)(55 + 200 * rgb[0]), (uint8_t)(55 + 200 * rgb[1]), (uint8_t)(55 + 200 * rgb[2])};
}

// Which image covers each canvas pixel, and B's feathering weight where both do.
template <class Mapping>
auto coverage(const ImageView& a, const ImageView& b, const Mapping& mapping) -> OwnedImage {
  constexpr auto kNone = Rgb{40, 40, 40}, kA = Rgb{40, 110, 220}, kB = Rgb{240, 140, 30};
  const auto& canvas = mapping.canvas;
  auto out = make_rgb(canvas.width, canvas.height);
  for (auto cy = uint32_t{0}; cy < canvas.height; ++cy) {
    for (auto cx = uint32_t{0}; cx < canvas.width; ++cx) {
      auto qa = Point2{}, qb = Point2{};
      const auto in_a = mapping.to_a(cx, cy, qa) && inside(a, qa);
      const auto in_b = mapping.to_b(cx, cy, qb) && inside(b, qb);
      auto c = kNone;
      if (in_a && in_b) {
        const auto w = overlap_weight_b(a, qa, b, qb);
        c = Rgb{(uint8_t)(kA.r + w * (kB.r - kA.r)), (uint8_t)(kA.g + w * (kB.g - kA.g)), (uint8_t)(kA.b + w * (kB.b - kA.b))};
      } else if (in_a) {
        c = kA;
      } else if (in_b) {
        c = kB;
      }
      put(out, (int32_t)cx, (int32_t)cy, c);
    }
  }
  return out;
}

auto save(const std::string& dir, const char* name, const OwnedImage& img) -> void {
  const auto path = dir + "/" + name;
  if (!stbi_write_jpg(path.c_str(), (int)img.width, (int)img.height, (int)kChannels, img.buffer.get(), 90)) {
    println(stderr, "failed to write {}", path);
    std::exit(1);
  }
  println(stdout, "wrote {} ({}x{})", path, img.width, img.height);
}

auto load(const char* path) -> ImageView {
  auto w = int{0}, h = int{0}, n = int{0};
  auto* data = stbi_load(path, &w, &h, &n, kChannels);
  if (!data) {
    println(stderr, "failed to load {}", path);
    std::exit(1);
  }
  return ImageView{.width = (uint32_t)w, .height = (uint32_t)h, .buffer = data};
}

}  // namespace

auto main(int argc, char** argv) -> int {
  if (argc != 4) {
    println(stderr, "usage: {} <image_a> <image_b> <output_dir>", argv[0]);
    return 1;
  }
  const auto dir = std::string{argv[3]};
  const auto a = load(argv[1]), b = load(argv[2]);
  constexpr auto kGreen = Rgb{60, 230, 60}, kRed = Rgb{240, 50, 50}, kYellow = Rgb{255, 220, 0}, kCyan = Rgb{0, 220, 255};

  save(dir, "00_input.jpg", side_by_side(a, b));

  // Stage 1: a zoomed crop of A, grayscale next to blurred.
  const auto pre = std::array{preprocess(a), preprocess(b)};
  {
    const auto crop = Rect{
        .x0 = a.width * 7 / 20,
        .y0 = a.height * 5 / 18,
        .width = a.width / 4,
        .height = a.height / 4,
    };
    const auto gray = crop_zoom(gray_to_rgb(pre[0].gray), crop, 3);
    const auto blurred = crop_zoom(gray_to_rgb(pre[0].blurred), crop, 3);
    save(dir, "01_preprocess.jpg", side_by_side(view(gray), view(blurred)));
  }

  // Stage 2: keypoints on the grayscale images.
  const auto keypoints = std::array{detect(pre[0].gray), detect(pre[1].gray)};
  {
    auto img = side_by_side(view(gray_to_rgb(pre[0].gray)), view(gray_to_rgb(pre[1].gray)));
    for (auto s = 0; s < 2; ++s)
      for (auto i = uint32_t{0}; i < keypoints[s]->len; ++i) {
        const auto& k = keypoints[s]->data[i];
        circle(img, {(float)k.x + (float)(s * a.width), (float)k.y}, 4, kGreen, 2);
      }
    save(dir, "02_keypoints.jpg", img);
  }

  // Stage 3: orientation of every keypoint in A, and one BRIEF pattern.
  const auto descriptors = std::array{describe(pre[0].blurred, *keypoints[0]), describe(pre[1].blurred, *keypoints[1])};
  {
    auto img = gray_to_rgb(pre[0].blurred);
    for (auto i = uint32_t{0}; i < keypoints[0]->len; ++i) {
      const auto& k = keypoints[0]->data[i];
      const auto angle = 2 * std::numbers::pi_v<float> * (float)orientation_bin(pre[0].blurred, k.x, k.y) / kAngleBins;
      const auto p = Point2{(float)k.x, (float)k.y};
      circle(img, p, 5, kYellow, 1);
      line(img, p, {p.x + 12 * std::cos(angle), p.y + 12 * std::sin(angle)}, kRed, 2);
    }
    save(dir, "03_orientation.jpg", img);

    // The strongest keypoint's patch, enlarged, with its first 64 BRIEF tests
    // (green: bit set, I(p) < I(q); red: bit clear).
    constexpr auto kZoom = uint32_t{12};
    constexpr auto kHalf = (uint32_t)kPatchRadius + 5;
    const auto& k = keypoints[0]->data[0];
    const auto around = Rect{
        .x0 = (uint32_t)k.x - kHalf,
        .y0 = (uint32_t)k.y - kHalf,
        .width = 2 * kHalf + 1,
        .height = 2 * kHalf + 1,
    };
    auto patch = crop_zoom(gray_to_rgb(pre[0].blurred), around, kZoom);
    const auto to_patch = [&](int32_t dx, int32_t dy) {
      return Point2{(float)((int32_t)kHalf + dx) * kZoom + kZoom / 2.0f, (float)((int32_t)kHalf + dy) * kZoom + kZoom / 2.0f};
    };
    circle(patch, to_patch(0, 0), (float)kPatchRadius * kZoom, kYellow, 2);
    const auto& pattern = kBriefPatterns[orientation_bin(pre[0].blurred, k.x, k.y)];
    for (auto i = int32_t{0}; i < 64; ++i) {
      const auto* t = pattern[i];
      const auto set = (descriptors[0]->data[0].bits[i / 32] >> (i % 32)) & 1;
      line(patch, to_patch(t[0], t[1]), to_patch(t[2], t[3]), set ? kGreen : kRed, 2);
    }
    save(dir, "03_brief_pattern.jpg", patch);
  }

  // Stage 4: matches, one color each.
  const auto matches = match(*descriptors[0], *descriptors[1]);
  const auto cs = correspondences(*keypoints[0], *keypoints[1], *matches);
  {
    auto img = side_by_side(a, b);
    for (auto i = uint32_t{0}; i < cs->len; ++i) {
      const auto& c = cs->data[i];
      line(img, c.a, {c.b.x + (float)a.width, c.b.y}, palette(i), 1);
    }
    save(dir, "04_matches.jpg", img);
  }

  // Stage 5: RANSAC inliers (green) and outliers (red).
  const auto ransac_result = ransac(*cs);
  if (!ransac_result) {
    println(stderr, "no homography found");
    return 1;
  }
  const auto& h = ransac_result->h;
  {
    auto img = side_by_side(a, b);
    for (auto i = uint32_t{0}; i < cs->len; ++i) {
      const auto& c = cs->data[i];
      line(img, c.a, {c.b.x + (float)a.width, c.b.y}, is_inlier(h, c) ? kGreen : kRed, 1);
    }
    save(dir, "05_ransac.jpg", img);
  }

  // Stage 6: planar and cylindrical mappings of the same images with a grid
  // drawn on them, their coverage and blend weights, and both panoramas.
  const auto planar = planar_mapping(a, b, h);
  const auto camera = camera_from_homography(h, a, b);
  const auto cylindrical = camera ? cylindrical_mapping(a, b, *camera) : std::nullopt;
  if (!planar || !cylindrical) {
    println(stderr, "this pair has no planar or no cylindrical mapping; pick a pair taken at one zoom");
    return 1;
  }
  auto grid_a = copy_of(a), grid_b = copy_of(b);
  grid(grid_a, 64, kYellow);
  grid(grid_b, 64, kCyan);
  save(dir, "06_grid_planar.jpg", warp_blend(view(grid_a), view(grid_b), *planar));
  save(dir, "06_grid_cylindrical.jpg", warp_blend(view(grid_a), view(grid_b), *cylindrical));
  save(dir, "06_weights_cylindrical.jpg", coverage(a, b, *cylindrical));
  save(dir, "07_panorama_planar.jpg", warp_blend(a, b, *planar));
  save(dir, "07_panorama.jpg", warp_blend(a, b, *cylindrical));

  println(stdout, "keypoints {} / {}, matches {}, inliers {}, f {:.1f} px", keypoints[0]->len, keypoints[1]->len,
          matches->len, ransac_result->inliers, camera->f);
  stbi_image_free(a.buffer);
  stbi_image_free(b.buffer);
  return 0;
}
