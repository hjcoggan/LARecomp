// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "guest_timing_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "guest_timing_rules.h"
#endif

#include <cstdio>
#include <random>

namespace timing = mc::guest_timing;

static bool CheckPhase(uint32_t phase) {
#ifdef LARECOMP_BLOOD
  const uint32_t section = la_guest_timing_phase_section(phase);
#else
  uint32_t section = 23;
  if (phase == 2) section = 19;
  else if (phase == 4 || phase == 8) section = 20;
  else if (phase >= 32 && phase <= 256 && !(phase & (phase - 1))) section = 21;
  else if (phase == (1u << 24)) section = 22;
#endif
  const uint32_t expected = uint32_t(timing::PhaseSection(phase));
  if (section == expected) return true;
  std::fprintf(stderr, "phase=%x section=%u/%u\n", phase, section, expected);
  return false;
}

static bool CheckElapsed(uint64_t begin, uint64_t end) {
#ifdef LARECOMP_BLOOD
  const uint64_t elapsed = la_guest_timing_elapsed(begin, end);
#else
  const uint64_t elapsed = std::max(begin, end) - begin;
#endif
  const uint64_t expected = timing::Elapsed(begin, end);
  if (elapsed == expected) return true;
  std::fprintf(stderr, "begin=%llu end=%llu elapsed=%llu/%llu\n",
               static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end),
               static_cast<unsigned long long>(elapsed), static_cast<unsigned long long>(expected));
  return false;
}

int main() {
  for (uint32_t bit = 0; bit < 32; ++bit) {
    if (!CheckPhase(1u << bit)) return 1;
  }
  constexpr uint32_t phases[] = {0, 3, 6, 0xC, 0x60, 0x120, 0x1E0, 0x1000002, UINT32_MAX};
  for (uint32_t phase : phases) {
    if (!CheckPhase(phase)) return 1;
  }
  constexpr uint64_t ticks[] = {0, 1, UINT32_MAX, 1ull << 32, (1ull << 63) - 1, 1ull << 63, UINT64_MAX};
  for (uint64_t begin : ticks) {
    for (uint64_t end : ticks) {
      if (!CheckElapsed(begin, end)) return 1;
    }
  }
  std::mt19937_64 random(0x4755455354ull);
  for (int i = 0; i < 50000; ++i) {
    const uint32_t phase = uint32_t(random());
    const uint64_t begin = random();
    if (!CheckPhase(phase) || !CheckElapsed(begin, random())) return 1;
  }
  std::printf("guest timing: 41 phases, 49 tick pairs and 50000 randomized cases passed\n");
}
