// Keep the oracle's multiply and add separately rounded, as in Blood.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "depth_offset_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "depth_offset_rules.h"
#endif

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace depth = mcla::gpu::depth_offset;
using Float = std::numeric_limits<float>;

static bool Same(float actual, float expected) {
  return std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected) ||
         (std::isnan(actual) && std::isnan(expected));
}

static bool Check(bool float24, float offset, float lo, float hi, float shift) {
#ifdef LARECOMP_BLOOD
  const bool large = la_depth_offset_is_large(float24, offset);
  const float range = la_depth_offset_range_shift(offset);
  const float shifted = la_depth_offset_shifted_min_depth(lo, hi, shift);
#else
  const bool large = float24 && offset >= 0.015625f;
  const float range = std::fmin(offset * 0.125f / 0.90625f, 0.5f);
  const float shifted = (hi - lo) * shift + lo;
#endif
  const bool expected_large = depth::IsLarge(float24, offset);
  const float expected_range = depth::RangeShift(offset);
  const float expected_shifted = depth::ShiftedMinDepth(lo, hi, shift);
  if (large == expected_large && Same(range, expected_range) && Same(shifted, expected_shifted))
    return true;
  std::fprintf(stderr, "float24=%d offset=%a lo=%a hi=%a shift=%a large=%d/%d range=%a/%a shifted=%a/%a\n",
               float24, offset, lo, hi, shift, large, expected_large, range, expected_range,
               shifted, expected_shifted);
  return false;
}

int main() {
  constexpr float values[] = {Float::quiet_NaN(), Float::signaling_NaN(), -0.0f, 0.0f,
                              -Float::infinity(), Float::infinity(), -Float::denorm_min(),
                              Float::denorm_min(), Float::min(), -Float::max(), Float::max(),
                              -0.275f, 0.275f, 0.09375f, 0.5f, 1.0f,
                              0x1.fffffep-7f, 0x1p-6f, 0x1.000002p-6f,
                              0x1.cffffep+1f, 3.625f, 0x1.d00002p+1f};
  int cases = 0;
  for (bool float24 : {false, true}) {
    for (float offset : values) {
      for (float lo : values) {
        for (float hi : values) {
          if (!Check(float24, offset, lo, hi, offset) ||
              !Check(float24, offset, lo, hi, depth::RangeShift(offset))) return 1;
          cases += 2;
        }
      }
    }
  }
  std::mt19937 rng(0x2464);
  auto random_float = [&] { return std::bit_cast<float>(uint32_t(rng())); };
  for (int i = 0; i < 50000; ++i) {
    const float offset = random_float();
    const float lo = random_float();
    const float hi = random_float();
    const float shift = i % 2 ? random_float() : depth::RangeShift(offset);
    if (!Check(rng() % 2, offset, lo, hi, shift)) return 1;
  }
  std::printf("depth offset: %d edge cases and 50000 random cases passed\n", cases);
}
