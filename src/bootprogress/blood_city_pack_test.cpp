// Differential test: Blood exports vs the oracle in city_pack_rules.h.
// Fallback mode re-implements the same flag packing directly against the
// oracle; Blood mode calls the generated la_cpack_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "bootprogress/city_pack_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "bootprogress/city_pack_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string_view>

namespace cp = larecomp::citypackbuild;
namespace crt = mcla::gpu::city_rt;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool FailStr(const char* what, const char* got, std::string_view want) {
  std::fprintf(stderr, "%s: got='%s' expected='%.*s'\n", what, got,
               static_cast<int>(want.size()), want.data());
  return false;
}

static bool CheckState(uint32_t flags) {
  cp::Facts f;
  f.source_exists = (flags & 1) != 0;
  f.pack_exists = (flags & 2) != 0;
  f.current = (flags & 4) != 0;
  f.building = (flags & 8) != 0;
  f.failed = (flags & 16) != 0;
  const uint32_t want = static_cast<uint32_t>(cp::StateFor(f));
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpack_state_for(flags);
#else
  uint32_t got = 0;
  if (f.current) got = 0;
  else if (f.building) got = 1;
  else if (f.failed) got = 5;
  else if (!f.source_exists) got = 4;
  else got = f.pack_exists ? 3 : 2;
#endif
  return got == want || Fail("state_for", got, want);
}

static bool CheckShouldStart(uint32_t state, uint32_t flags) {
  const bool want = cp::ShouldStartBackgroundBuild(static_cast<crt::PackState>(state), (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_cpack_should_start_background_build(state, flags);
#else
  const bool got = (state == 2 || state == 3) && (flags & 1) == 0;
#endif
  return got == want || Fail("should_start", got, want);
}

static bool CheckWorkers(uint32_t ht) {
  const uint32_t want = cp::BackgroundWorkers(ht);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpack_background_workers(ht);
#else
  uint32_t got = ht / 4;
  if (got < 1) got = 1;
  if (got > 4) got = 4;
#endif
  return got == want || Fail("background_workers", got, want);
}

static bool CheckStatusName(uint32_t status) {
  const std::string_view want = cp::StatusName(static_cast<cp::Status>(status));
#ifdef LARECOMP_BLOOD
  const char* got = la_cpack_status_name(status);
  return std::string_view(got) == want || FailStr("status_name", got, want);
#else
  const char* got = status == 0 ? "ok" : status == 1 ? "up to date" : status == 2 ? "not needed"
      : status == 3 ? "cancelled" : status == 5 ? "no archive" : status == 6 ? "no pack"
      : status == 7 ? "not current" : "failed";
  return std::string_view(got) == want || FailStr("status_name", got, want);
#endif
}

static bool CheckExitCode(uint32_t status) {
  const int want = cp::ExitCodeFor(static_cast<cp::Status>(status));
#ifdef LARECOMP_BLOOD
  const int got = la_cpack_exit_code_for(status);
#else
  const int got = (status == 0 || status == 1 || status == 2) ? 0 : 1;
#endif
  return got == want || Fail("exit_code", static_cast<uint64_t>(got), static_cast<uint64_t>(want));
}

static bool CheckPlanFirst(uint32_t flags) {
  cp::ActionFlags a;
  a.shader_packs = (flags & 1) != 0;
  a.precache = (flags & 2) != 0;
  a.city_pack = (flags & 4) != 0;
  a.city_hit = (flags & 8) != 0;
  a.check_city_hit = (flags & 16) != 0;
  const uint32_t want = static_cast<uint32_t>(cp::PlanActions(a).first);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpack_plan_first(flags);
#else
  uint32_t got = 0;
  if (a.shader_packs) got = 1;
  else if (a.precache) got = 2;
  else if (a.city_pack) got = 3;
  else if (a.city_hit) got = 4;
  else if (a.check_city_hit) got = 5;
#endif
  return got == want || Fail("plan_first", got, want);
}

static bool CheckPlanThen(uint32_t flags) {
  cp::ActionFlags a;
  a.shader_packs = (flags & 1) != 0;
  a.precache = (flags & 2) != 0;
  a.city_pack = (flags & 4) != 0;
  a.city_hit = (flags & 8) != 0;
  a.check_city_hit = (flags & 16) != 0;
  const cp::ActionPlan plan = cp::PlanActions(a);
  const uint32_t want = (plan.then_city_pack ? 1u : 0u) | (plan.then_city_hit ? 2u : 0u) |
                        (plan.then_check_city_hit ? 4u : 0u);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpack_plan_then(flags);
#else
  uint32_t first = 0;
  if (a.shader_packs) first = 1;
  else if (a.precache) first = 2;
  else if (a.city_pack) first = 3;
  else if (a.city_hit) first = 4;
  else if (a.check_city_hit) first = 5;
  uint32_t got = 0;
  if (a.city_pack && first != 3) got |= 1;
  if (a.city_hit && first != 4) got |= 2;
  if (a.check_city_hit && first != 5) got |= 4;
#endif
  return got == want || Fail("plan_then", got, want);
}

static bool CheckPlanAny(uint32_t flags) {
  cp::ActionFlags a;
  a.shader_packs = (flags & 1) != 0;
  a.precache = (flags & 2) != 0;
  a.city_pack = (flags & 4) != 0;
  a.city_hit = (flags & 8) != 0;
  a.check_city_hit = (flags & 16) != 0;
  const bool want = cp::PlanActions(a).any();
#ifdef LARECOMP_BLOOD
  const bool got = la_cpack_plan_any(flags);
#else
  const bool got = (flags & 31) != 0;
#endif
  return got == want || Fail("plan_any", got, want);
}

int main() {
  for (uint32_t flags = 0; flags < 32; ++flags) {
    if (!CheckState(flags) || !CheckPlanFirst(flags) || !CheckPlanThen(flags) ||
        !CheckPlanAny(flags)) return 1;
  }
  // High bits must be ignored.
  for (uint32_t flags : {32u, 64u, 0x80000000u, 0xFFFFFFFFu}) {
    if (!CheckState(flags) || !CheckPlanFirst(flags) || !CheckPlanThen(flags) ||
        !CheckPlanAny(flags)) return 1;
  }
  for (uint32_t state = 0; state < 10; ++state) {
    for (uint32_t flags = 0; flags < 4; ++flags) {
      if (!CheckShouldStart(state, flags)) return 1;
    }
  }
  for (uint32_t ht = 0; ht <= 64; ++ht) {
    if (!CheckWorkers(ht)) return 1;
  }
  for (uint32_t ht : {0u, 1u, 3u, 4u, 7u, 8u, 11u, 12u, 15u, 16u, 17u, 100u, 0xFFFFFFFFu}) {
    if (!CheckWorkers(ht)) return 1;
  }
  for (uint32_t status = 0; status < 10; ++status) {
    if (!CheckStatusName(status) || !CheckExitCode(status)) return 1;
  }
  if (!CheckStatusName(0xFFFFFFFFu) || !CheckExitCode(0xFFFFFFFFu)) return 1;

  std::mt19937_64 rng(0xC0FFEE);
  const uint32_t edge_ht[] = {0u, 1u, 3u, 4u, 7u, 8u, 15u, 16u, 17u, 0xFFFFFFFFu};
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t flags = (rng() % 4 == 0) ? static_cast<uint32_t>(rng()) : static_cast<uint32_t>(rng() % 32);
    if (!CheckState(flags) || !CheckPlanFirst(flags) || !CheckPlanThen(flags) ||
        !CheckPlanAny(flags)) return 1;
    if (!CheckShouldStart(static_cast<uint32_t>(rng() % 10), static_cast<uint32_t>(rng() % 4))) return 1;
    const uint32_t ht = (rng() % 3 == 0) ? edge_ht[rng() % 10] : static_cast<uint32_t>(rng());
    if (!CheckWorkers(ht)) return 1;
    const uint32_t status = static_cast<uint32_t>(rng() % 10);
    if (!CheckStatusName(status) || !CheckExitCode(status)) return 1;
  }
  std::printf("city_pack: exhaustive flags/states/statuses, boundaries and 50000 randomized trials passed\n");
  return 0;
}
