// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "cpu_affinity_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "cpu_affinity_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <random>

namespace os = larecomp::os;

struct Result {
  uint32_t count = 0;
  uint64_t lo = 0;
  uint64_t hi = 0;
};

static Result Oracle(uint32_t requested, uint32_t slots, uint64_t allowed_lo, uint64_t allowed_hi) {
  // The template's allowed callback is only defined for CPUs 0..127; clamp
  // slots the same way the Blood port does before calling it.
  const uint32_t eff_slots = slots < 128 ? slots : 128;
  Result r;
  r.count = os::SelectFirstLogicalProcessors(
      requested, eff_slots,
      [&](unsigned cpu) {
        return cpu < 64 ? ((allowed_lo >> cpu) & 1ull) != 0
                        : ((allowed_hi >> (cpu - 64)) & 1ull) != 0;
      },
      [&](unsigned cpu) {
        if (cpu < 64) r.lo |= 1ull << cpu;
        else r.hi |= 1ull << (cpu - 64);
      });
  return r;
}

static bool Check(uint32_t requested, uint32_t slots, uint64_t allowed_lo, uint64_t allowed_hi) {
  const Result want = Oracle(requested, slots, allowed_lo, allowed_hi);
#ifdef LARECOMP_BLOOD
  uint64_t lo = 0xdeadbeefdeadbeefull;
  uint64_t hi = 0xcafebabecafebabeull;
  const uint32_t got_count = la_cpu_select_first_mask(requested, slots, allowed_lo, allowed_hi, &lo, &hi);
  if (got_count != want.count || lo != want.lo || hi != want.hi) {
    std::fprintf(stderr,
        "cpu requested=%u slots=%u allowed=(%llu,%llu) got=(%u,%llu,%llu) want=(%u,%llu,%llu)\n",
        requested, slots, static_cast<unsigned long long>(allowed_lo),
        static_cast<unsigned long long>(allowed_hi), got_count,
        static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
        want.count, static_cast<unsigned long long>(want.lo),
        static_cast<unsigned long long>(want.hi));
    return false;
  }
#else
  // Fallback: verify the template oracle against an independent brute-force loop.
  Result brute;
  const uint32_t limit = slots < 128 ? slots : 128;
  for (uint32_t cpu = 0; cpu < limit && brute.count < requested; ++cpu) {
    const bool allowed = cpu < 64 ? ((allowed_lo >> cpu) & 1ull) != 0
                                  : ((allowed_hi >> (cpu - 64)) & 1ull) != 0;
    if (allowed) {
      if (cpu < 64) brute.lo |= 1ull << cpu;
      else brute.hi |= 1ull << (cpu - 64);
      ++brute.count;
    }
  }
  if (brute.count != want.count || brute.lo != want.lo || brute.hi != want.hi) {
    std::fprintf(stderr, "fallback oracle mismatch requested=%u slots=%u\n", requested, slots);
    return false;
  }
#endif
  return true;
}

int main() {
  const uint32_t requested_values[] = {0u, 1u, 2u, 3u, 63u, 64u, 65u, 127u, 128u, 129u, 0xffffffffu};
  const uint32_t slot_values[] = {0u, 1u, 2u, 63u, 64u, 65u, 127u, 128u, 129u, 200u, 0xffffffffu};
  const uint64_t masks[] = {0ull, 1ull, 0b101ull, 0x8000000000000000ull, 0xffffffffffffffffull,
                           0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull, 0x8000000000000001ull};
  for (uint32_t requested : requested_values) {
    for (uint32_t slots : slot_values) {
      for (uint64_t lo : masks) {
        for (uint64_t hi : masks) {
          if (!Check(requested, slots, lo, hi)) return 1;
        }
      }
    }
  }

  // Sparse single-bit masks at every boundary bit.
  for (uint32_t cpu = 0; cpu < 128; ++cpu) {
    const uint64_t lo = cpu < 64 ? (1ull << cpu) : 0ull;
    const uint64_t hi = cpu < 64 ? 0ull : (1ull << (cpu - 64));
    for (uint32_t requested : {0u, 1u, 2u, 128u}) {
      for (uint32_t slots : {1u, 64u, 65u, 127u, 128u, 129u}) {
        if (!Check(requested, slots, lo, hi)) return 1;
      }
    }
  }

  // Two-bit sparse masks straddling the 64-bit boundary.
  for (uint32_t a : {0u, 1u, 63u, 64u, 127u}) {
    for (uint32_t b : {0u, 1u, 63u, 64u, 127u}) {
      if (a == b) continue;
      const uint64_t lo = (a < 64 ? (1ull << a) : 0ull) | (b < 64 ? (1ull << b) : 0ull);
      const uint64_t hi = (a < 64 ? 0ull : (1ull << (a - 64))) | (b < 64 ? 0ull : (1ull << (b - 64)));
      for (uint32_t requested : {1u, 2u, 3u}) {
        if (!Check(requested, 128, lo, hi)) return 1;
      }
    }
  }

  std::mt19937_64 rng(0xC9AFF);
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t requested = static_cast<uint32_t>(rng() % 140);
    const uint32_t slots = static_cast<uint32_t>(rng() % 140);
    const uint64_t lo = rng();
    const uint64_t hi = rng();
    if (!Check(requested, slots, lo, hi)) {
      std::fprintf(stderr, "random trial %u\n", i);
      return 1;
    }
  }
  std::printf("cpu_affinity: exhaustive boundaries/sparse masks and 50000 randomized trials passed\n");
  return 0;
}
