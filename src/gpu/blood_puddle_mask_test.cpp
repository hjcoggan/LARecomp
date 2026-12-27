#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "puddle_mask_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "puddle_mask_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>

namespace pm = mcla::gpu::puddle_mask;

static uint64_t Threshold(uint64_t texels) {
  return (texels / 5) * 3 + ((texels % 5) * 3 + 4) / 5;
}

static bool Check(uint64_t texels, uint64_t high, bool valid) {
  bool got;
#ifdef LARECOMP_BLOOD
  got = la_puddle_census_selected(texels, high, valid ? 1u : 0u);
#else
  got = valid && texels != 0 && high >= Threshold(texels);
#endif
  const pm::Census census{texels, high, valid};
  if (got != census.Selected()) {
    std::fprintf(stderr, "texels=%llu high=%llu valid=%d\n",
                 (unsigned long long)texels, (unsigned long long)high, int(valid));
    return false;
  }
  return true;
}

int main() {
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  // Boundary texels: zero, multiples of 5 +/- 1, small values, and extremes.
  const uint64_t texels_list[] = {0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 14, 15, 16, 19, 20, 21,
                                 100, 101, UINT64_C(1) << 32, UINT64_C(1) << 63,
                                 max - 1, max};
  for (uint64_t texels : texels_list) {
    const uint64_t t = Threshold(texels);
    for (uint64_t high : {uint64_t{0}, uint64_t{1}, t > 0 ? t - 1 : uint64_t{0}, t, t + 1, max}) {
      if (!Check(texels, high, true) || !Check(texels, high, false)) return 1;
    }
  }
  // Explicit overflow cases around UINT64_MAX.
  if (!Check(max, max, true) || !Check(max, Threshold(max), true) ||
      !Check(max, Threshold(max) - 1, true) || !Check(max, 0, true) ||
      !Check(max - 1, Threshold(max - 1), true) || !Check(max - 1, Threshold(max - 1) - 1, true))
    return 1;

  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
  constexpr unsigned trials = 50000;
  for (unsigned i = 0; i < trials; ++i) {
    uint64_t texels;
    switch (i % 4) {
      case 0: texels = rng() % 32; break;                       // small, near thresholds
      case 1: texels = (rng() % 1000000) * 5 + rng() % 5; break;  // multiples of 5 +/- 1
      case 2: texels = rng(); break;                            // full range
      default: texels = max - (rng() % 1000); break;            // near overflow
    }
    uint64_t high;
    switch (i % 3) {
      case 0: high = rng(); break;
      case 1: {
        const uint64_t t = Threshold(texels);
        high = t > 0 && (rng() & 1) ? t - 1 : t + (rng() & 1);
        break;
      }
      default: high = rng() % 100; break;
    }
    if (!Check(texels, high, (i & 1) != 0)) {
      std::fprintf(stderr, "trial %u\n", i);
      return 1;
    }
  }
  std::printf("puddle mask: boundaries and %u random trials passed\n", trials);
  return 0;
}
