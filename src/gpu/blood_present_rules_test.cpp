// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "present_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "present_rules.h"
#endif

#include <cstdio>

namespace gpu = mcla::gpu;

static bool CheckPath(uint32_t topology, uint32_t flags) {
  const gpu::PresentPolicy policy{bool(flags & 1),  bool(flags & 2),  bool(flags & 4),  bool(flags & 8),
                                  bool(flags & 16), bool(flags & 32), bool(flags & 64), bool(flags & 128)};
#ifdef LARECOMP_BLOOD
  const uint32_t path = la_present_choose_path(topology, flags);
#else
  const bool cross = topology == 2 && (flags & 14) == 2;
  uint32_t path = 0;
  if (!(flags & 16)) {
    if ((flags & 129) == 129) path = 3;
    else if ((flags & 1) && ((flags & 64) || cross)) path = 1;
    else if (!(flags & 33) && cross) path = 2;
  }
#endif
  const uint32_t expected = uint32_t(gpu::ChoosePresentPath(gpu::PresentTopology(topology), policy));
  if (path == expected) return true;
  std::fprintf(stderr, "topology=%u flags=%x path=%u/%u\n", topology, flags, path, expected);
  return false;
}

int main() {
  for (uint32_t flags = 0; flags < 64; ++flags) {
#ifdef LARECOMP_BLOOD
    const bool schedule = la_present_can_schedule(flags);
#else
    const bool schedule = flags == 33;
#endif
    if (schedule != gpu::CanSchedulePresents(flags & 1, flags & 2, flags & 4, flags & 8,
                                              flags & 16, flags & 32)) {
      std::fprintf(stderr, "schedule flags=%x\n", flags);
      return 1;
    }
  }
  for (uint32_t flags = 0; flags < 8; ++flags) {
#ifdef LARECOMP_BLOOD
    const bool wait = la_present_wait_for_xell(flags);
#else
    const bool wait = flags != 0;
#endif
    if (wait != gpu::WaitForXellBeforeGeneration(flags & 1, flags & 2, flags & 4)) {
      std::fprintf(stderr, "XeLL wait flags=%x\n", flags);
      return 1;
    }
  }
  for (uint32_t vsync = 0; vsync < 2; ++vsync) {
#ifdef LARECOMP_BLOOD
    const uint32_t interval = la_present_xell_interval(vsync);
#else
    const uint32_t interval = vsync;
#endif
    if (interval != gpu::XellPresentInterval(vsync)) {
      std::fprintf(stderr, "XeLL interval vsync=%u\n", vsync);
      return 1;
    }
  }
  constexpr uint64_t luids[] = {0, 1, UINT32_MAX, 1ull << 32, 1ull << 63, (1ull << 63) | 1, UINT64_MAX};
  for (uint64_t render : luids) {
    for (uint64_t output : luids) {
#ifdef LARECOMP_BLOOD
      const uint32_t topology = la_present_classify_topology(render, output);
#else
      const uint32_t topology = !render || !output ? 0 : render == output ? 1 : 2;
#endif
      if (topology != uint32_t(gpu::ClassifyPresentTopology(render, output))) {
        std::fprintf(stderr, "render=%llx output=%llx topology=%u\n",
                     static_cast<unsigned long long>(render), static_cast<unsigned long long>(output), topology);
        return 1;
      }
    }
  }
  for (uint32_t topology = 0; topology < 3; ++topology) {
    for (uint32_t flags = 0; flags < 256; ++flags) {
      if (!CheckPath(topology, flags)) return 1;
    }
  }
  std::printf("present: 64 schedule, 8 XeLL wait, 2 interval, 49 LUID and 768 path cases passed\n");
}
