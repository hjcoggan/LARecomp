#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "shutdown_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "shutdown_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <random>

namespace gpu = mcla::gpu;

static bool Fail(const char* what, uint32_t a, uint32_t b) {
  std::fprintf(stderr, "%s a=%u b=%u\n", what, a, b);
  return false;
}

int main() {
  // ReleasesDeviceAtExit: all 8 flag combinations.
  for (uint32_t flags = 0; flags < 8; ++flags) {
    bool got;
#ifdef LARECOMP_BLOOD
    got = la_shutdown_releases_device_at_exit(flags);
#else
    got = !(flags & 1 && flags & 2 && !(flags & 4));
#endif
    if (got != gpu::ReleasesDeviceAtExit(flags & 1, flags & 2, flags & 4)) return Fail("releases", flags, 0);
  }
  // PlanDeviceTeardown: all 16 flag combinations.
  for (uint32_t flags = 0; flags < 16; ++flags) {
    uint32_t got;
#ifdef LARECOMP_BLOOD
    got = static_cast<uint32_t>(la_shutdown_plan_device_teardown(flags));
#else
    got = (flags & 1) ? 2u : (gpu::ReleasesDeviceAtExit(flags & 2, flags & 4, flags & 8) ? 0u : 1u);
#endif
    if (got != static_cast<uint32_t>(gpu::PlanDeviceTeardown(flags & 1, flags & 2, flags & 4, flags & 8)))
      return Fail("plan_teardown", flags, got);
  }
  // RetainRendererAtExit: all flag combos x admitted boundaries.
  for (uint32_t flags = 0; flags < 4; ++flags) {
    for (uint32_t admitted : {0u, 1u, 2u, UINT32_MAX}) {
      bool got;
#ifdef LARECOMP_BLOOD
      got = la_shutdown_retain_renderer_at_exit(flags, admitted);
#else
      got = (flags & 1) || admitted != 0 || (flags & 2);
#endif
      if (got != gpu::RetainRendererAtExit(flags & 1, admitted, flags & 2)) return Fail("retain", flags, admitted);
    }
  }
  // PipelineAutosaveFor / CanSaveGuestRecordsAtExit.
  for (uint32_t flags = 0; flags < 4; ++flags) {
    uint32_t got;
#ifdef LARECOMP_BLOOD
    got = static_cast<uint32_t>(la_shutdown_pipeline_autosave_for(flags));
#else
    got = (flags & 1) ? 2u : 1u;
#endif
    if (got != static_cast<uint32_t>(gpu::PipelineAutosaveFor(flags & 1))) return Fail("autosave_for", flags, got);
  }
  for (uint32_t autosave = 0; autosave < 4; ++autosave) {
    bool got;
#ifdef LARECOMP_BLOOD
    got = la_shutdown_can_save_guest_records(autosave);
#else
    got = autosave != 2;
#endif
    if (got != gpu::CanSaveGuestRecordsAtExit(gpu::PipelineAutosave(autosave))) return Fail("can_save", autosave, 0);
  }
  // PlanRetainedWindowTeardown: all 16 flag combinations.
  for (uint32_t flags = 0; flags < 16; ++flags) {
    uint32_t got;
#ifdef LARECOMP_BLOOD
    got = static_cast<uint32_t>(la_shutdown_plan_retained_window(flags));
#else
    const bool native = (flags & 4) && !(flags & 8);
    const bool detach = (flags & 2) && ((flags & 1) || (flags & 4));
    const bool drain = (flags & 2) && !(flags & 1) && native;
    got = (detach ? 1u : 0u) | (drain ? 2u : 0u) | (native ? 4u : 0u);
#endif
    const auto plan = gpu::PlanRetainedWindowTeardown(flags & 1, flags & 2, flags & 4, flags & 8);
    const uint32_t want = (plan.detach_latency ? 1u : 0u) | (plan.drain_queues ? 2u : 0u) |
                         (plan.native_surface ? 4u : 0u);
    if (got != want) return Fail("plan_retained", flags, got);
  }
  // CanReleaseSwapChain: all plan x flag combinations.
  for (uint32_t plan = 0; plan < 8; ++plan) {
    for (uint32_t flags = 0; flags < 4; ++flags) {
      bool got;
#ifdef LARECOMP_BLOOD
      got = la_shutdown_can_release_swap_chain(plan, flags);
#else
      got = (plan & 1) && (plan & 4) && (flags & 1) && (!(plan & 2) || (flags & 2));
#endif
      const gpu::RetainedWindowTeardown t{bool(plan & 1), bool(plan & 2), bool(plan & 4)};
      if (got != t.CanReleaseSwapChain(bool(flags & 1), bool(flags & 2))) return Fail("release", plan, flags);
    }
  }

  std::mt19937 rng(0x5d07);
  constexpr unsigned trials = 50000;
  for (unsigned i = 0; i < trials; ++i) {
    const uint32_t flags = rng();
    const uint32_t admitted = rng();
    const uint32_t plan = rng() & 7;
    const uint32_t rflags = rng() & 3;
    const uint32_t autosave = rng() & 3;
#ifdef LARECOMP_BLOOD
    if (la_shutdown_releases_device_at_exit(flags & 7) !=
        gpu::ReleasesDeviceAtExit(flags & 1, flags & 2, flags & 4))
      return Fail("rand releases", flags, i);
    if (static_cast<uint32_t>(la_shutdown_plan_device_teardown(flags & 15)) !=
        static_cast<uint32_t>(gpu::PlanDeviceTeardown(flags & 1, flags & 2, flags & 4, flags & 8)))
      return Fail("rand plan", flags, i);
    if (la_shutdown_retain_renderer_at_exit(flags & 3, admitted) !=
        gpu::RetainRendererAtExit(flags & 1, admitted, flags & 2))
      return Fail("rand retain", flags, admitted);
    if (static_cast<uint32_t>(la_shutdown_pipeline_autosave_for(flags & 1)) !=
        static_cast<uint32_t>(gpu::PipelineAutosaveFor(flags & 1)))
      return Fail("rand autosave", flags, i);
    if (la_shutdown_can_save_guest_records(autosave) !=
        gpu::CanSaveGuestRecordsAtExit(gpu::PipelineAutosave(autosave)))
      return Fail("rand can_save", autosave, i);
    if (static_cast<uint32_t>(la_shutdown_plan_retained_window(flags & 15)) !=
        ((gpu::PlanRetainedWindowTeardown(flags & 1, flags & 2, flags & 4, flags & 8).detach_latency ? 1u : 0u) |
         (gpu::PlanRetainedWindowTeardown(flags & 1, flags & 2, flags & 4, flags & 8).drain_queues ? 2u : 0u) |
         (gpu::PlanRetainedWindowTeardown(flags & 1, flags & 2, flags & 4, flags & 8).native_surface ? 4u : 0u)))
      return Fail("rand retained", flags, i);
    {
      const gpu::RetainedWindowTeardown t{bool(plan & 1), bool(plan & 2), bool(plan & 4)};
      if (la_shutdown_can_release_swap_chain(plan, rflags) != t.CanReleaseSwapChain(bool(rflags & 1), bool(rflags & 2)))
        return Fail("rand release", plan, rflags);
    }
#else
    (void)plan; (void)rflags; (void)autosave;
    if (gpu::ReleasesDeviceAtExit(flags & 1, flags & 2, flags & 4) != !(flags & 1 && flags & 2 && !(flags & 4)))
      return Fail("rand releases", flags, i);
    if (gpu::RetainRendererAtExit(flags & 1, admitted, flags & 2) !=
        (bool(flags & 1) || admitted != 0 || bool(flags & 2)))
      return Fail("rand retain", flags, admitted);
#endif
  }
  std::printf("shutdown rules: exhaustive flag combinations and %u random trials passed\n", trials);
  return 0;
}
