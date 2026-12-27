// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "color_clear_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "color_clear_rules.h"
#endif

#include <bit>
#include <cstdio>
#include <random>

namespace clear = mcla::gpu::color_clear;
using Float = std::numeric_limits<float>;

#ifndef LARECOMP_BLOOD
// Exercise the standalone C++ fallback against the target ranges.
static float Expected(uint32_t format, int32_t bias, float value, uint32_t component) {
  float scale = std::scalbn(1.0f, bias);
  if (format == 4 || format == 5) scale /= 32.0f;
  float out = value * scale;
  if (format == 3 || format == 12) {
    if (std::isnan(out) || out <= 0.0f) return 0.0f;
    return std::fmin(out, component < 3 ? 31.875f : Float::max());
  }
  if (format == 1 && out < 0.0f) return 0.0f;
  if (format == 1 && out > 1.0f) return 1.0f;
  return out;
}
#endif

static bool Check(uint32_t format, int32_t bias, float value, uint32_t component) {
#ifdef LARECOMP_BLOOD
  const bool is_7e3 = la_color_clear_is_7e3(format);
  const float actual = la_color_clear_encode_component(format, bias, value, component);
  const float expected = clear::EncodeComponent(format, bias, value, component);
#else
  const bool is_7e3 = format == 3 || format == 12;
  const float actual = clear::EncodeComponent(format, bias, value, component);
  const float expected = Expected(format, bias, value, component);
#endif
  if (is_7e3 == clear::Is7e3(format) &&
      (std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected) ||
       (std::isnan(actual) && std::isnan(expected)))) return true;
  std::fprintf(stderr, "format=%u bias=%d value=%a component=%u 7e3=%d/%d actual=%a expected=%a\n",
               format, bias, value, component, is_7e3, clear::Is7e3(format), actual, expected);
  return false;
}

int main() {
  constexpr float values[] = {Float::quiet_NaN(), Float::signaling_NaN(), -0.0f, 0.0f,
                              -Float::infinity(), Float::infinity(), -Float::denorm_min(),
                              Float::denorm_min(), Float::min(), -Float::max(), Float::max(),
                              -32.0f, -0.5f, 0.25f, 1.0f, 31.875f, 32.0f};
  for (uint32_t format = 0; format < 16; ++format) {
    for (uint32_t component = 0; component < 4; ++component) {
      for (float value : values) {
        for (int bias = -150; bias <= 128; ++bias) {
          if (!Check(format, bias, value, component)) return 1;
        }
        if (!Check(format, INT32_MIN, value, component) ||
            !Check(format, INT32_MAX, value, component)) return 1;
      }
    }
  }
  std::mt19937 rng(0x7e3);
  for (int i = 0; i < 50000; ++i) {
    const uint32_t format = i % 8 ? rng() % 16 : rng();
    const int32_t bias = i % 7 ? int32_t(rng() % 279) - 150 : std::bit_cast<int32_t>(uint32_t(rng()));
    const float value = std::bit_cast<float>(uint32_t(rng()));
    if (!Check(format, bias, value, rng() % 4)) return 1;
  }
  std::puts("color clear: 305728 edge cases and 50000 random cases passed");
}
