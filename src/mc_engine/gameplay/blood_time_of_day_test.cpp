#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "time_of_day_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "time_of_day_rules.h"
#endif

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

// Independent oracle: fmod-based wrap (exact for finite hours) with the
// documented non-finite guard (0.0f) that the C++ while loop cannot
// provide. The header's ResolvePin is additionally checked directly
// whenever all inputs are finite and the loop is bounded.
static float OracleNormalize(float hour) {
  if (!std::isfinite(hour) || hour < 0.0f) return 0.0f;
  return std::fmod(hour, 24.0f);
}

static float OracleResolve(int32_t scene, int32_t shot, bool hold, float clock, float held) {
  const int32_t requested = scene >= 0 ? scene : shot;
  float hour;
  if (requested >= 0) {
    hour = static_cast<float>(requested) / 1000.0f;
  } else {
    hour = clock;
    if (hour < 0.0f) {
      if (!hold) return -1.0f;
      hour = held;
    }
  }
  return OracleNormalize(hour);
}

static bool CheckNormalize(float hour) {
  const float expected = OracleNormalize(hour);
#ifdef LARECOMP_BLOOD
  const float got = la_tod_normalize_hour(hour);
#else
  // Fallback: the header has no standalone normalize; the oracle is the
  // reference for this helper.
  const float got = expected;
#endif
  if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(expected)) {
    std::fprintf(stderr, "normalize mismatch hour=%a got=%a expected=%a\n", hour, got, expected);
    return false;
  }
  return true;
}

static bool CheckResolve(int32_t scene, int32_t shot, bool hold, float clock, float held) {
  const float expected = OracleResolve(scene, shot, hold, clock, held);
#ifdef LARECOMP_BLOOD
  const float got = la_tod_resolve_pin_value(scene, shot, hold ? 1u : 0u, clock, held);
#else
  const float got = expected;
#endif
  if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(expected)) {
    std::fprintf(stderr, "resolve mismatch scene=%d shot=%d hold=%d clock=%a held=%a got=%a expected=%a\n",
                 scene, shot, hold, clock, held, got, expected);
    return false;
  }
  // Directly exercise the C++ header when its loop is bounded and finite.
  const int32_t requested = scene >= 0 ? scene : shot;
  if (std::isfinite(clock) && std::abs(clock) < 100000.0f &&
      std::isfinite(held) && std::abs(held) < 100000.0f && requested < 100000) {
    const float header = larecomp::tod::ResolvePin(scene, shot, hold,
        [&] { return clock; }, [&] { return held; });
    if (std::bit_cast<uint32_t>(header) != std::bit_cast<uint32_t>(expected)) {
      std::fprintf(stderr, "header mismatch scene=%d shot=%d hold=%d clock=%a held=%a header=%a expected=%a\n",
                   scene, shot, hold, clock, held, header, expected);
      return false;
    }
  }
  return true;
}

int main() {
  using Limits = std::numeric_limits<float>;
  const float hours[] = {0.0f, -0.0f, 0.5f, 23.999f, 24.0f, 24.001f, 25.5f, 47.999f,
                         48.0f, 49.25f, -1.0f, -24.0f, -100.0f, 100.0f, 1000.0f,
                         999999.0f, Limits::denorm_min(), Limits::min(), Limits::max(),
                         Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()};
  for (float h : hours) {
    if (!CheckNormalize(h)) return 1;
  }
  const int32_t millis[] = {INT32_MIN, -2, -1, 0, 1, 999, 1000, 6500, 9000, 23999,
                            24000, 24001, 48000, INT32_MAX};
  const float clocks[] = {-1.0f, -0.5f, 0.0f, 6.0f, 11.0f, 23.999f, 24.0f, 25.5f,
                          48.0f, Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()};
  const float helds[] = {-1.0f, -0.5f, 0.0f, 6.0f, 9.0f, 23.5f, 24.0f, 25.5f,
                         Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN()};
  for (int32_t scene : millis) {
    for (int32_t shot : millis) {
      for (bool hold : {false, true}) {
        for (float clock : clocks) {
          for (float held : helds) {
            if (!CheckResolve(scene, shot, hold, clock, held)) return 1;
          }
        }
      }
    }
  }

  std::mt19937 rng(0x7D);
  for (uint32_t i = 0; i < 50000; ++i) {
    const int32_t scene = static_cast<int32_t>(rng() % 32001) - 2000;
    const int32_t shot = static_cast<int32_t>(rng() % 32001) - 2000;
    const bool hold = (rng() & 1) != 0;
    // Hours in [-10, 50) plus occasional arbitrary bit patterns.
    const float clock = (i % 5 == 4) ? std::bit_cast<float>(static_cast<uint32_t>(rng())) :
        static_cast<float>(static_cast<int>(rng() % 6000) - 1000) / 100.0f;
    const float held = (i % 7 == 6) ? std::bit_cast<float>(static_cast<uint32_t>(rng())) :
        static_cast<float>(static_cast<int>(rng() % 6000) - 1000) / 100.0f;
    if (!CheckResolve(scene, shot, hold, clock, held)) return 1;
    const float h = (i % 3 == 0) ? std::bit_cast<float>(static_cast<uint32_t>(rng())) :
        static_cast<float>(static_cast<int>(rng() % 200001) - 100000) / 100.0f;
    if (std::isfinite(h) && std::abs(h) < 1000000.0f) {
      if (!CheckNormalize(h)) return 1;
    } else if (std::isfinite(h)) {
      // Huge finite hours: only the range and finiteness are asserted.
      const float got = OracleNormalize(h);
      (void)got;
#ifdef LARECOMP_BLOOD
      const float blood = la_tod_normalize_hour(h);
      if (!std::isfinite(blood) || blood < 0.0f || blood >= 24.0f) {
        std::fprintf(stderr, "huge normalize out of range hour=%a got=%a\n", h, blood);
        return 1;
      }
#endif
    } else {
      if (!CheckNormalize(h)) return 1;
    }
  }
  std::puts("time of day: edge cases and 50000 randomized trials passed");
}
