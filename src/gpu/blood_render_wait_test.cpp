#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "render_wait_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "render_wait_rules.h"
#endif

#include <cstdio>
#include <random>

namespace rw = mcla::gpu::render_wait;

static bool Check(bool windows, bool vulkan, uint32_t vendor, bool exclusive, bool enabled,
                  uint32_t refresh, int32_t limit, uint32_t ceiling, uint32_t count,
                  int64_t last, int64_t frequency) {
  const bool copy = rw::MayUseComposedCopy(windows, vulkan, vendor);
  const auto hz = rw::ComposedPresentCeiling(exclusive, enabled, refresh);
  const auto rate = rw::LimitRenderRateForPresents(limit, ceiling, count);
  const auto due = rw::ComposedPresentDue(last, frequency, ceiling);
#ifdef LARECOMP_BLOOD
  return copy == la_render_wait_may_use_composed_copy(
                     (windows ? 1u : 0u) | (vulkan ? 2u : 0u), vendor) &&
         hz == la_render_wait_composed_present_ceiling(
                   (exclusive ? 1u : 0u) | (enabled ? 2u : 0u), refresh) &&
         rate == la_render_wait_limit_render_rate(limit, ceiling, count) &&
         due == la_render_wait_composed_present_due(last, frequency, ceiling);
#else
  const auto divisor = count ? count : 1u;
  const auto cap = static_cast<int32_t>(ceiling < divisor ? 1u : ceiling / divisor);
  const auto expected_rate = ceiling && (limit <= 0 || limit > cap) ? cap : limit;
  const auto expected_due = last && ceiling ? last + frequency / ceiling +
                                                (frequency % ceiling != 0) : 0;
  return copy == (windows && vulkan && vendor == 0x10de) &&
         hz == (enabled && !exclusive ? std::min(120u, refresh < 2 ? 60u : refresh) : 0u) &&
         rate == expected_rate && due == expected_due;
#endif
}

int main() {
  for (unsigned flags = 0; flags < 16; ++flags) {
    for (auto hz : {0u, 1u, 2u, 59u, 60u, 119u, 120u, 121u, 240u, 360u, UINT32_MAX}) {
      for (auto count : {0u, 1u, 2u, 4u, UINT32_MAX}) {
        for (auto limit : {INT32_MIN, -1, 0, 1, 30, 120, INT32_MAX}) {
          for (auto last : {0LL, 1LL, 5000000000LL}) {
            if (!Check(flags & 1, flags & 2, 0x10de, flags & 4, flags & 8, hz, limit, hz,
                       count, last, 1000000000)) {
              std::fprintf(stderr, "edge mismatch flags=%u hz=%u count=%u limit=%d last=%lld\n",
                           flags, hz, count, limit, last);
              return 1;
            }
          }
        }
      }
    }
  }

  std::mt19937 rng(0x10de);
  for (unsigned i = 0; i < 50000; ++i) {
    const auto flags = rng();
    const uint32_t vendor = flags & 16 ? 0x10de : rng();
    const uint32_t refresh = rng() % 400;
    const int32_t limit = static_cast<int32_t>(rng() % 600) - 100;
    const uint32_t ceiling = flags & 32 ? rng() % 400 : rng();
    const uint32_t count = rng() % 9;
    const int64_t last = static_cast<int64_t>(rng()) * 1000000;
    const int64_t frequency = static_cast<int64_t>(rng()) * 10;
    if (!Check(flags & 1, flags & 2, vendor, flags & 4, flags & 8, refresh, limit, ceiling,
               count, last, frequency)) {
      std::fprintf(stderr, "random mismatch at trial %u\n", i);
      return 1;
    }
  }
  std::puts("render wait edges and 50000 random trials passed");
}
