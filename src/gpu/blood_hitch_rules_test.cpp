// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "hitch_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "hitch_rules.h"
#endif

#include <cmath>
#include <cstdio>
#include <random>

namespace hitch = mcla::gpu::hitch;

struct RateSequence {
  hitch::RateLimit oracle;
  uint64_t window_ms = 0;
  uint32_t lines = 0;
  uint64_t suppressed = 0;

  bool Check(uint64_t now_ms) {
#ifdef LARECOMP_BLOOD
    const bool allowed = la_hitch_rate_allow(now_ms, &window_ms, &lines, &suppressed);
#else
    if (now_ms - window_ms >= 1000) {
      window_ms = now_ms;
      lines = 0;
    }
    const bool allowed = lines != 8;
    if (allowed) ++lines;
    else ++suppressed;
#endif
    return allowed == oracle.Allow(now_ms);
  }

  bool Drain() {
    const bool matches = suppressed == oracle.TakeSuppressed();
    suppressed = 0;
    return matches;
  }
};

static bool CheckHitch(hitch::Cadence& cadence, uint32_t count, double ms) {
  const double median_ms = cadence.median_ms();
#ifdef LARECOMP_BLOOD
  const bool hitch = la_hitch_is_hitch(ms, count, median_ms);
#else
  const bool hitch = ms > 0.0 && (ms > 50.0 || (count >= 8 && ms > 2.0 * median_ms));
#endif
  return hitch == cadence.Observe(ms);
}

int main() {
  RateSequence edges;
  const uint64_t times[] = {0, 0, 1, 2, 3, 4, 5, 999, 999, 999, 1000, 999,
                            UINT64_MAX, 0, 1, 2, 3, 4, 5, 998, 998, 999};
  for (uint64_t now : times) {
    if (!edges.Check(now)) {
      std::fprintf(stderr, "rate edge now=%llu\n", static_cast<unsigned long long>(now));
      return 1;
    }
  }
  if (!edges.Drain() || !edges.Drain()) {
    std::fprintf(stderr, "suppression drain\n");
    return 1;
  }
  for (uint32_t count : {0u, 7u, 8u, 63u}) {
    for (double ms : {-1.0, 0.0, 20.0, std::nextafter(20.0, 21.0), 50.0, std::nextafter(50.0, 51.0)}) {
      hitch::Cadence cadence;
      for (uint32_t i = 0; i < count; ++i) cadence.Observe(10.0);
      if (!CheckHitch(cadence, count, ms)) {
        std::fprintf(stderr, "threshold count=%u ms=%.17g\n", count, ms);
        return 1;
      }
    }
  }

  std::mt19937_64 rng(0x48495443);
  for (uint32_t i = 0; i < 50000; ++i) {
    RateSequence rate;
    hitch::Cadence cadence;
    uint32_t count = 0;
    uint64_t now = rng();
    for (uint32_t step = 0; step < 72; ++step) {
      now += rng() % 16 == 0 ? rng() : rng() % 100;
      if (!rate.Check(now) || ((rng() % 13 == 0 || step == 71) && !rate.Drain())) {
        std::fprintf(stderr, "rate sequence=%u step=%u\n", i, step);
        return 1;
      }
      const double ms = (static_cast<int>(rng() % 641) - 16) / 10.0;
      if (!CheckHitch(cadence, count, ms)) {
        std::fprintf(stderr, "cadence sequence=%u step=%u\n", i, step);
        return 1;
      }
      if (ms > 0.0 && count < 63) ++count;
    }
  }
  std::printf("hitch: rate and cadence edges and 50000 randomized sequences passed\n");
}
