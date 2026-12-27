// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "display_refresh_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "display_refresh_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <random>

namespace gpu = mcla::gpu;

static uint32_t OracleSelect(bool metal, uint32_t window_hz, uint32_t swap_chain_hz) {
  return metal ? swap_chain_hz : window_hz;
}

static bool OracleNeedsPoll(bool valid, uint64_t prev_monitor, uint32_t prev_hz,
                            uint64_t new_monitor, uint32_t new_hz) {
  return !valid || prev_monitor != new_monitor || prev_hz != new_hz;
}

int main() {
  // Exhaustive flag combinations for select: bit 0 is metal, other bits ignored.
  for (uint32_t flags = 0; flags < 16; ++flags) {
    for (uint32_t window_hz : {0u, 1u, 60u, 120u, 240u, 0xffffffffu}) {
      for (uint32_t swap_hz : {0u, 1u, 60u, 120u, 240u, 0xffffffffu}) {
#ifdef LARECOMP_BLOOD
        const uint32_t got = la_disp_refresh_select(flags, window_hz, swap_hz);
#else
        const uint32_t got = gpu::FrameGenerationRefresh(
            (flags & 1u) != 0, [&] { return window_hz; }, [&] { return swap_hz; });
#endif
        if (got != OracleSelect((flags & 1u) != 0, window_hz, swap_hz)) {
          std::fprintf(stderr, "select flags=%u window=%u swap=%u got=%u\n",
                       flags, window_hz, swap_hz, got);
          return 1;
        }
      }
    }
  }

  // Exhaustive valid flag and snapshot-change combinations for needs_poll.
  const uint64_t monitors[] = {0ull, 1ull, 2ull, UINT64_MAX, 0x8000000000000001ull};
  const uint32_t hzs[] = {0u, 1u, 60u, 61u, 240u, 0xffffffffu};
  for (uint32_t flags = 0; flags < 4; ++flags) {
    for (uint64_t prev_m : monitors) {
      for (uint64_t new_m : monitors) {
        for (uint32_t prev_h : hzs) {
          for (uint32_t new_h : hzs) {
#ifdef LARECOMP_BLOOD
            const bool got = la_disp_refresh_needs_poll(flags, prev_m, prev_h, new_m, new_h);
#else
            const bool got = OracleNeedsPoll((flags & 1u) != 0, prev_m, prev_h, new_m, new_h);
#endif
            if (got != OracleNeedsPoll((flags & 1u) != 0, prev_m, prev_h, new_m, new_h)) {
              std::fprintf(stderr, "needs_poll flags=%u prev=(%llu,%u) new=(%llu,%u) got=%d\n",
                           flags, static_cast<unsigned long long>(prev_m), prev_h,
                           static_cast<unsigned long long>(new_m), new_h, static_cast<int>(got));
              return 1;
            }
          }
        }
      }
    }
  }

  // needs_poll must predict exactly when DisplayRefreshCache::Poll re-reads the rate.
  {
    gpu::DisplayRefreshCache cache;
    uint32_t reads = 0;
    bool valid = false;
    uint64_t prev_monitor = 0;
    uint32_t prev_hz = 0;
    const gpu::DisplayRefreshSnapshot snaps[] = {
        {0, 60}, {0, 60}, {1, 60}, {1, 60}, {1, 120}, {1, 120}, {0, 120}, {0, 60}, {0, 60}};
    for (const auto& snap : snaps) {
#ifdef LARECOMP_BLOOD
      const bool predicted = la_disp_refresh_needs_poll(valid ? 1u : 0u, prev_monitor, prev_hz,
                                                       static_cast<uint64_t>(snap.monitor), snap.hz);
#else
      const bool predicted = OracleNeedsPoll(valid, prev_monitor, prev_hz,
                                             static_cast<uint64_t>(snap.monitor), snap.hz);
#endif
      const uint32_t before = reads;
      cache.Poll(snap, [&] { ++reads; return gpu::DisplayRefreshRate{1000u + reads, 1}; });
      if ((reads != before) != predicted) {
        std::fprintf(stderr, "cache prediction monitor=%llu hz=%u predicted=%d\n",
                     static_cast<unsigned long long>(snap.monitor), snap.hz,
                     static_cast<int>(predicted));
        return 1;
      }
      valid = true;
      prev_monitor = static_cast<uint64_t>(snap.monitor);
      prev_hz = snap.hz;
    }
  }

  std::mt19937_64 rng(0xD15C);
  const auto next32 = [&]() { return static_cast<uint32_t>(rng()); };
  const auto next64 = [&]() { return rng(); };
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t flags = next32();
    const uint32_t window_hz = next32();
    const uint32_t swap_hz = next32();
#ifdef LARECOMP_BLOOD
    const uint32_t got = la_disp_refresh_select(flags, window_hz, swap_hz);
#else
    const uint32_t got = gpu::FrameGenerationRefresh((flags & 1u) != 0,
        [&] { return window_hz; }, [&] { return swap_hz; });
#endif
    if (got != OracleSelect((flags & 1u) != 0, window_hz, swap_hz)) {
      std::fprintf(stderr, "random select i=%u flags=%u window=%u swap=%u got=%u\n",
                   i, flags, window_hz, swap_hz, got);
      return 1;
    }
    const uint64_t prev_m = next64();
    const uint64_t new_m = next64();
    const uint32_t prev_h = next32();
    const uint32_t new_h = next32();
#ifdef LARECOMP_BLOOD
    const bool got_poll = la_disp_refresh_needs_poll(flags, prev_m, prev_h, new_m, new_h);
#else
    const bool got_poll = OracleNeedsPoll((flags & 1u) != 0, prev_m, prev_h, new_m, new_h);
#endif
    if (got_poll != OracleNeedsPoll((flags & 1u) != 0, prev_m, prev_h, new_m, new_h)) {
      std::fprintf(stderr, "random needs_poll i=%u flags=%u prev=(%llu,%u) new=(%llu,%u)\n",
                   i, flags, static_cast<unsigned long long>(prev_m), prev_h,
                   static_cast<unsigned long long>(new_m), new_h);
      return 1;
    }
  }
  std::printf("display_refresh: exhaustive flags/snapshots and 50000 randomized trials passed\n");
  return 0;
}
