#pragma once

#include <cstdint>
#include <type_traits>

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

namespace mcla::gpu::ao_rate {
using uint = uint32_t;
#include "hlsl/ao_rate_rules.hlsli"

constexpr uint32_t kFilter = 1u << 23;
constexpr uint32_t kTraceGuide = 1u << 24;
constexpr uint32_t kThinApply = 1u << 31;
constexpr uint32_t kGrid = 1u << 26;
constexpr uint32_t kPhaseShift = 27;
constexpr uint32_t kPreviousPhaseShift = 29;
constexpr uint32_t kMaxAge = kAoAgeRadix - 1;

// Decide which depth sample grid the screen-space AO uses this frame.
constexpr bool RotatingGrid(bool cheap, bool low, bool ray_traced, bool external_depth) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_ao_rate_rotating_grid(uint32_t(cheap) | (uint32_t(low) << 1) |
                                    (uint32_t(ray_traced) << 2) | (uint32_t(external_depth) << 3));
  }
#endif
  return cheap && low && !ray_traced && !external_depth;
}

// A half-size contact pass needs centred depth even while AO rotates its samples.
constexpr bool SeparateContactDepth(bool rotating, bool contact, bool contact_full) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_ao_rate_separate_contact_depth(uint32_t(rotating) | (uint32_t(contact) << 1) |
                                             (uint32_t(contact_full) << 2));
  }
#endif
  return rotating && contact && !contact_full;
}

constexpr uint32_t GridFlags(uint32_t phase) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_ao_rate_grid_flags(phase);
  }
#endif
  return kGrid | (phase << kPhaseShift);
}
}  // namespace mcla::gpu::ao_rate
