// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "screen_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "screen_rules.h"
#endif

#include <bit>
#include <cmath>
#include <cstdio>
#include <random>

namespace screen = mcla::gpu::screen;

static bool Check(uint32_t view, uint32_t width, uint32_t height, uint32_t missing, int32_t bias,
                  bool flag, float a, float b, float c, float d) {
#ifdef LARECOMP_BLOOD
  const uint32_t needs = la_screen_view_needs(view);
  const uint32_t edge = la_screen_colour_post_edge(width, flag);
  const uint32_t levels = la_screen_colour_post_level_count(width, height, flag);
  const uint32_t partner = la_screen_judge_colour_partner(flag, missing);
  const float exposure = la_screen_exposure_of(bias, flag);
  const float depth = la_screen_strip_marks(a);
  const float minimum = la_screen_min4(a, b, c, d);
#else
  constexpr uint32_t masks[] = {0, 1, 4, 5, 8, 1, 32, 64};
  const uint32_t needs = view < 8 ? masks[view] : 0;
  const uint32_t edge = flag ? (width + 1) >> 1 : width;
  const uint32_t smaller = std::min(width, height);
  const uint32_t levels = !flag || smaller <= 1 ? 1 : smaller == UINT32_MAX ? 2 :
                          1 + std::min(4u, uint32_t(std::bit_width(smaller - 1)));
  const uint32_t partner = flag ? 0 : missing <= 300 ? 1 : 2;
  const float exposure = std::ldexp(1.0f, flag ? std::clamp(bias, -24, 24) : 0);
  const float depth = std::bit_cast<float>(std::bit_cast<uint32_t>(a) & ~7u);
  const float left = b < a ? b : a;
  const float right = d < c ? d : c;
  const float minimum = right < left ? right : left;
#endif
  const auto bits = [](float value) { return std::bit_cast<uint32_t>(value); };
  if (needs == screen::ViewNeeds(screen::View(view)) && edge == screen::ColourPostEdge(width, flag) &&
      levels == screen::ColourPostLevelCount(width, height, flag) &&
      partner == uint32_t(screen::JudgeColourPartner(flag, missing)) &&
      bits(exposure) == bits(screen::ExposureOf(bias, flag)) && bits(depth) == bits(screen::StripMarks(a)) &&
      bits(minimum) == bits(screen::Min4(a, b, c, d))) return true;
  std::fprintf(stderr, "view=%u size=%ux%u missing=%u bias=%d flag=%d samples=%08x,%08x,%08x,%08x\n",
               view, width, height, missing, bias, flag, bits(a), bits(b), bits(c), bits(d));
  return false;
}

int main() {
  constexpr uint32_t edges[] = {0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 1080, 1081, UINT32_MAX - 1, UINT32_MAX};
  constexpr uint32_t samples[] = {0, 0x80000000, 7, 0x3f800007, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00001, 0xffc00002};
  constexpr int32_t biases[] = {INT32_MIN, -25, -24, -1, 0, 4, 24, 25, INT32_MAX};
  for (uint32_t view = 0; view < 256; ++view) {
    for (uint32_t width : edges) {
      for (uint32_t height : edges) {
        for (bool flag : {false, true}) {
          if (!Check(view, width, height, 299 + view % 3, biases[view % 9], flag, 1, 2, 3, 4)) return 1;
        }
      }
    }
  }
  for (uint32_t a : samples) {
    for (uint32_t b : samples) {
      for (uint32_t c : samples) {
        for (uint32_t d : samples) {
          if (!Check(3, 5, 9, 0, 0, true, std::bit_cast<float>(a), std::bit_cast<float>(b),
                     std::bit_cast<float>(c), std::bit_cast<float>(d))) return 1;
        }
      }
    }
  }
  std::mt19937 rng(0x5343524e);
  const auto sample = [&]() { return std::bit_cast<float>(uint32_t(rng())); };
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t view = rng() % 10;
    const uint32_t width = rng(), height = rng(), missing = rng();
    const int32_t bias = i & 1 ? int32_t(rng() % 61) - 30 : int32_t(rng());
    const bool flag = rng() & 1;
    const float a = sample(), b = sample(), c = sample(), d = sample();
    if (!Check(view, width, height, missing, bias, flag, a, b, c, d)) return 1;
  }
  std::printf("screen: 100352 product, 6561 Hi-Z and 50000 randomized cases passed\n");
}
