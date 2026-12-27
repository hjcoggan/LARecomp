// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "hdr_tonemap_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "hdr_tonemap_rules.h"
#endif

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace hdr = mcla::gpu::hdr_tonemap_rules;

static bool Check(uint64_t shader, uint32_t word, double white, double brightness) {
  double grey = -1.0, expected = -1.0;
#ifdef LARECOMP_BLOOD
  const uint32_t view = la_hdr_tone_view_index(shader);
  const bool mapped = la_hdr_tone_map_view(shader, word);
  const bool valid = la_hdr_game_curve_mid_grey(white, brightness, &grey);
#else
  constexpr uint64_t shaders[] = {hdr::kNormalToneMap, hdr::kFogToneMap, hdr::kPoliceToneMap};
  uint32_t view = 0;
  while (view < 3 && shaders[view] != shader) ++view;
  const bool mapped = view == 0 || view == 3 || (word & 0x40000u);
  bool valid = white > 0 && brightness > 0 && std::isfinite(white) && std::isfinite(brightness);
  if (valid) {
    const double input = 0.18 * brightness;
    const double value = input * (1.0 + input / white) / (1.0 + input);
    valid = std::isfinite(value);
    if (valid) grey = value;
  }
#endif
  const bool calibrated = hdr::GameCurveMidGrey(white, &expected, brightness);
  if (view == hdr::ToneViewIndex(shader) && mapped == hdr::HdrToneMapView(shader, word) &&
      valid == calibrated && std::bit_cast<uint64_t>(grey) == std::bit_cast<uint64_t>(expected)) return true;
  std::fprintf(stderr, "shader=%016llx word=%08x white=%a brightness=%a grey=%a expected=%a\n",
               static_cast<unsigned long long>(shader), word, white, brightness, grey, expected);
  return false;
}

int main() {
  using Limits = std::numeric_limits<double>;
  constexpr uint64_t shaders[] = {hdr::kNormalToneMap, hdr::kFogToneMap, hdr::kPoliceToneMap, 0, UINT64_MAX};
  constexpr uint32_t words[] = {0, 1, 0x20000, 0x40000, 0x40001, 0x80000, ~0x40000u, UINT32_MAX};
  constexpr double samples[] = {0.0, -0.0, -1.0, 1.0, 0.18, 4.0, Limits::denorm_min(), Limits::min(),
                                Limits::max(), Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()};
  for (uint64_t shader : shaders) {
    for (uint32_t word : words) {
      for (double white : samples) {
        for (double brightness : samples) {
          if (!Check(shader, word, white, brightness)) return 1;
        }
      }
    }
  }
  std::mt19937_64 rng(0x484452);
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint64_t shader = i % 4 == 3 ? rng() : shaders[i % 4];
    const uint32_t word = uint32_t(rng());
    const double white = std::bit_cast<double>(uint64_t(rng()));
    const double brightness = std::bit_cast<double>(uint64_t(rng()));
    if (!Check(shader, word, white, brightness)) return 1;
  }
  std::printf("HDR tonemap: 5760 edge and 50000 randomized cases passed\n");
}
