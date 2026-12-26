#pragma once
#include <cstddef>
#include <cstdint>
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

namespace mcla::gpu::compact_sets {
// Host passes bind the very same heap four times for float, uint and
// multisample views. The array index still selects the actual image.
constexpr uint32_t Physical(uint32_t logical) {
  return logical < 4 ? 0 : logical - 3;
}

// DXC emits literal OpDecorate DescriptorSet. Leave bindings, other
// decorations and the disk cache untouched. Reject malformed instructions.
inline bool Remap(uint32_t* code, size_t words) {
#ifdef LARECOMP_BLOOD
  return la_compact_remap(code, words);
#else
  if (words < 5 || code[0] != 0x07230203) return false;
  for (size_t i = 5; i < words;) {
    const uint32_t count = code[i] >> 16;
    if (!count || count > words - i) return false;
    if ((code[i] & 0xffff) == 71 && count == 4 && code[i + 2] == 34) {
      code[i + 3] = Physical(code[i + 3]);
    }
    i += count;
  }
  return true;
#endif
}
}  // namespace mcla::gpu::compact_sets
