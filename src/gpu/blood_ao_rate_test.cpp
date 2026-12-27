#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "ao_rate_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "ao_rate_rules.h"
#endif

#include <cstdio>
#include <random>

namespace ao = mcla::gpu::ao_rate;

static bool Check(bool cheap, bool low, bool ray_traced, bool external_depth,
                   bool rotating, bool contact, bool contact_full, uint32_t phase) {
  const uint32_t rot_flags = (cheap ? 1u : 0u) | (low ? 2u : 0u) |
                            (ray_traced ? 4u : 0u) | (external_depth ? 8u : 0u);
  const uint32_t sep_flags = (rotating ? 1u : 0u) | (contact ? 2u : 0u) |
                             (contact_full ? 4u : 0u);
#ifdef LARECOMP_BLOOD
  const bool blood_rot = la_ao_rate_rotating_grid(rot_flags);
  const bool blood_sep = la_ao_rate_separate_contact_depth(sep_flags);
  const uint32_t blood_grid = la_ao_rate_grid_flags(phase);
#else
  const bool blood_rot = cheap && low && !ray_traced && !external_depth;
  const bool blood_sep = rotating && contact && !contact_full;
  const uint32_t blood_grid = ao::kGrid | (phase << ao::kPhaseShift);
#endif
  if (blood_rot != ao::RotatingGrid(cheap, low, ray_traced, external_depth) ||
      blood_sep != ao::SeparateContactDepth(rotating, contact, contact_full) ||
      blood_grid != ao::GridFlags(phase)) {
    std::fprintf(stderr,
                 "mismatch cheap=%d low=%d rt=%d ext=%d rot=%d contact=%d full=%d phase=%u\n",
                 cheap, low, ray_traced, external_depth, rotating, contact,
                 contact_full, phase);
    return false;
  }
  return true;
}

int main() {
  const uint32_t phases[] = {0u, 1u, 2u, 3u, 4u, 7u, 8u, 15u, 16u, 0x10000000u,
                            0x80000000u, 0xFFFFFFFFu};
  for (unsigned i = 0; i < 16; ++i) {
    for (unsigned j = 0; j < 8; ++j) {
      for (uint32_t phase : phases) {
        if (!Check(i & 1, i & 2, i & 4, i & 8, j & 1, j & 2, j & 4, phase))
          return 1;
      }
    }
  }
  std::mt19937 rng(0xA0);
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t a = rng(), b = rng();
    if (!Check(a & 1, a & 2, a & 4, a & 8, b & 1, b & 2, b & 4, rng()))
      return 1;
  }
  std::puts("AO rate: all flag combinations, phase edges and 50000 random trials passed");
}
