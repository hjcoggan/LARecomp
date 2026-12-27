// Differential test: Blood exports vs the oracle in ao_light_rules.h.
// Fallback mode re-implements the same flag packing directly against the
// oracle; Blood mode calls the generated la_aolight_* functions.
// Table/Votes/Held/Pick are templated stateful structs: the tests drive
// them with Raw=uint64_t and compare their observable decisions against
// the scalar Blood decision helpers.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "ao_light_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "ao_light_rules.h"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>

namespace ao = mcla::gpu::ao_light;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool CheckVehicle(uint32_t ids) {
  const bool want = ao::VehicleId(ids);
#ifdef LARECOMP_BLOOD
  const bool got = la_aolight_vehicle_id(ids);
#else
  const bool got = (ids & ~1u) != 0;
#endif
  return got == want || Fail("vehicle_id", got, want);
}

static bool CheckDirection(float c0, float c1, float c2) {
  float c[3] = {c0, c1, c2};
  const bool want = ao::IsDirection(c);
#ifdef LARECOMP_BLOOD
  const bool got = la_aolight_is_direction(c0, c1, c2);
#else
  const float len = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
  const bool got = std::fabs(len - 1.0f) <= 0.01f;
#endif
  return got == want || Fail("is_direction", got, want);
}

static bool CheckWorlds(uint32_t ids, float c0, float c1, float c2) {
  float c[3] = {c0, c1, c2};
  const bool want = ao::WorldsDraw(ids, c);
#ifdef LARECOMP_BLOOD
  const bool got = la_aolight_worlds_draw(ids, c0, c1, c2);
#else
  const bool got = !(ids & ~1u) && std::fabs(std::sqrt(c0 * c0 + c1 * c1 + c2 * c2) - 1.0f) <= 0.01f;
#endif
  return got == want || Fail("worlds_draw", got, want);
}

static bool CheckScene(uint64_t jumps, uint32_t flags) {
  const uint64_t want = ao::SceneOf(jumps, (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const uint64_t got = la_aolight_scene_of(jumps, flags);
#else
  const uint64_t got = (jumps << 1) | ((flags & 1) ? 1u : 0u);
#endif
  return got == want || Fail("scene_of", got, want);
}

static bool CheckKind(uint32_t ids, float c0, float c1, float c2) {
  float c[3] = {c0, c1, c2};
  // Oracle: Votes::Note increments kinds at this index.
  ao::Votes<uint64_t> v;
  v.Note(42, ids, c);
  const uint32_t want = v.kinds[0] + 2 * v.kinds[1] + 3 * 0;  // placeholder, replaced below
  (void)want;
  const uint32_t want_idx = (ao::VehicleId(ids) ? 2u : 0u) + (ao::IsDirection(c) ? 1u : 0u);
  // Verify the oracle actually incremented that slot.
  if (v.kinds[want_idx] != 1) return Fail("kind_oracle", v.kinds[want_idx], 1);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_aolight_kind_index(ids, c0, c1, c2);
#else
  const uint32_t got = ((ids & ~1u) ? 2u : 0u) + (std::fabs(std::sqrt(c0 * c0 + c1 * c1 + c2 * c2) - 1.0f) <= 0.01f ? 1u : 0u);
#endif
  return got == want_idx || Fail("kind_index", got, want_idx);
}

static bool CheckCommonest(const std::array<uint32_t, 8>& counts, uint32_t count) {
  ao::Table<uint64_t> t;
  // Rebuild a table whose seen[i].draws == counts[i] (distinct raws).
  for (uint32_t i = 0; i < count; ++i) {
    t.seen[i] = {static_cast<uint64_t>(i) + 1, counts[i]};
  }
  t.count = count;
  const ao::Table<uint64_t>::Seen* want_ptr = t.Commonest();
  const int64_t want = want_ptr ? static_cast<int64_t>(want_ptr - t.seen.data()) : -1;
#ifdef LARECOMP_BLOOD
  const int64_t got = la_aolight_commonest_index(counts.data(), counts.size(), count);
#else
  int64_t got = -1;
  for (uint32_t i = 0; i < count; ++i)
    if (got == -1 || counts[i] >= counts[size_t(got)]) got = static_cast<int64_t>(i);
#endif
  return got == want || Fail("commonest", static_cast<uint64_t>(got), static_cast<uint64_t>(want));
}

static bool CheckNoteAction(int64_t found, uint32_t count) {
  // Oracle: Note on a table with `count` entries, raw present iff found>=0.
  ao::Table<uint64_t> t;
  t.count = count;
  for (uint32_t i = 0; i < count; ++i) t.seen[i] = {static_cast<uint64_t>(i) + 1, 1};
  const uint32_t before_draws = t.draws, before_overflow = t.overflow, before_count = t.count;
  t.Note(found >= 0 ? static_cast<uint64_t>(found) + 1 : 9999);
  const bool dup = found >= 0 && found < static_cast<int64_t>(before_count);
  const uint32_t want = dup ? 0 : (before_count < ao::kSlots ? 1 : 2);
  if (t.draws != before_draws + 1) return Fail("note_draws", t.draws, before_draws + 1);
  if (dup && t.seen[size_t(found)].draws != 2) return Fail("note_dup", t.seen[size_t(found)].draws, 2);
  if (!dup && before_count < ao::kSlots && t.count != before_count + 1) return Fail("note_insert", t.count, before_count + 1);
  if (!dup && before_count >= ao::kSlots && t.overflow != before_overflow + 1) return Fail("note_overflow", t.overflow, before_overflow + 1);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_aolight_note_action(found, count);
#else
  const uint32_t got = (found >= 0 && found < static_cast<int64_t>(count)) ? 0 : (count < 8 ? 1 : 2);
#endif
  return got == want || Fail("note_action", got, want);
}

static bool CheckHeldKeep(uint32_t flags) {
  // Oracle: Held::Keep with a world table present iff flags&1, garage iff flags&2.
  ao::Votes<uint64_t> v;
  if (flags & 1) v.world.Note(7);
  ao::Held<uint64_t> held;
  held.Keep(v, 42, (flags & 2) != 0);
  const bool want = held.valid;
#ifdef LARECOMP_BLOOD
  const bool got = la_aolight_held_keep(flags);
#else
  const bool got = (flags & 1) && !(flags & 2);
#endif
  return got == want || Fail("held_keep", got, want);
}

static bool CheckPick(uint32_t flags, uint64_t scene, uint64_t held_scene,
                     uint32_t all_draws, uint32_t world_draws) {
  // Build oracle votes: all commonest has all_draws draws, world commonest
  // has world_draws draws (only when flags&2), held valid iff flags&8.
  ao::Votes<uint64_t> v;
  if (flags & 1) {
    v.all.Note(11);
    for (uint32_t i = 1; i < all_draws; ++i) v.all.Note(11);
    if (flags & 2) {
      v.world.Note(22);
      for (uint32_t i = 1; i < world_draws; ++i) v.world.Note(22);
    }
  }
  ao::Held<uint64_t> held;
  if (flags & 8) { held.raw = 33; held.scene = held_scene; held.valid = true; }
  uint64_t out = 0;
  uint32_t draws = 999;
  const bool ok = ao::Pick(v, held, scene, (flags & 4) != 0, &out, &draws);
  uint32_t want_code;
  uint32_t want_draws;
  if (!ok) { want_code = 0; want_draws = 999; }
  else if ((flags & 2) && !(flags & 4)) { want_code = 1; want_draws = world_draws; }
  else if (!(flags & 4) && (flags & 8) && held_scene == scene) { want_code = 2; want_draws = 0; }
  else { want_code = 3; want_draws = all_draws; }
  if (!ok && want_code != 0) return Fail("pick_oracle_ok", ok, 1);
  if (ok && draws != want_draws) return Fail("pick_oracle_draws", draws, want_draws);
  if (ok && want_code == 1 && out != 22) return Fail("pick_oracle_world", out, 22);
  if (ok && want_code == 2 && out != 33) return Fail("pick_oracle_held", out, 33);
  if (ok && want_code == 3 && out != 11) return Fail("pick_oracle_all", out, 11);
#ifdef LARECOMP_BLOOD
  uint32_t got_draws = 999;
  const uint32_t got = la_aolight_pick_decision(flags, scene, held_scene, all_draws, world_draws, &got_draws);
#else
  uint32_t got_draws = 999;
  uint32_t got;
  if (!(flags & 1)) got = 0;
  else if ((flags & 2) && !(flags & 4)) { got = 1; got_draws = world_draws; }
  else if (!(flags & 4) && (flags & 8) && held_scene == scene) { got = 2; got_draws = 0; }
  else { got = 3; got_draws = all_draws; }
#endif
  return got == want_code && got_draws == want_draws || Fail("pick", got, want_code);
}

int main() {
#ifdef LARECOMP_BLOOD
  if (la_aolight_slots() != 8) return 1;
#else
  if (ao::kSlots != 8) return 1;
#endif
  for (uint32_t ids : {0u, 1u, 2u, 3u, 0xFFFFFFFEu, 0xFFFFFFFFu}) if (!CheckVehicle(ids)) return 1;

  const float cs[] = {-1.0f, -0.99f, -0.98f, 0.0f, 0.98f, 0.99f, 1.0f, 1.01f, 1.02f,
                     std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                     -std::numeric_limits<float>::infinity(), -0.0f, 100.0f};
  for (float a : cs) for (float b : {0.0f, 0.5f, 1.0f}) for (float c : {0.0f, 0.5f})
    if (!CheckDirection(a, b, c) || !CheckWorlds(1, a, b, c) || !CheckWorlds(2, a, b, c)) return 1;

  for (uint64_t jumps : {uint64_t(0), uint64_t(1), uint64_t(3), uint64_t(UINT64_MAX)}) for (uint32_t flags : {0u, 1u, 2u})
    if (!CheckScene(jumps, flags)) return 1;

  for (uint32_t ids : {0u, 1u, 2u, 5u}) for (float a : {0.0f, 1.0f, 0.5f})
    if (!CheckKind(ids, a, 0.0f, 0.0f)) return 1;

  const std::array<uint32_t, 8> counts = {1, 3, 3, 2, 0, 5, 5, 1};
  for (uint32_t count = 0; count <= 8; ++count) if (!CheckCommonest(counts, count)) return 1;
  const std::array<uint32_t, 8> zeros = {};
  if (!CheckCommonest(zeros, 8)) return 1;

  for (int64_t found : {-1, 0, 3, 7}) for (uint32_t count : {0u, 1u, 7u, 8u})
    if (!CheckNoteAction(found, count)) return 1;

  for (uint32_t flags = 0; flags < 4; ++flags) if (!CheckHeldKeep(flags)) return 1;

  for (uint32_t flags = 0; flags < 16; ++flags)
    for (uint64_t scene : {0ull, 4ull, 5ull}) for (uint64_t held_scene : {0ull, 4ull, 5ull})
      if (!CheckPick(flags, scene, held_scene, 5, 9)) return 1;

  std::mt19937_64 rng(0xA01);
  auto rndf = [&](float lo, float hi) { return lo + (hi - lo) * float(rng() % 1000000) / 1000000.0f; };
  for (uint32_t i = 0; i < 50000; ++i) {
    if (!CheckVehicle(static_cast<uint32_t>(rng()))) return 1;
    if (!CheckDirection(rndf(-2, 2), rndf(-2, 2), rndf(-2, 2))) return 1;
    if (!CheckWorlds(static_cast<uint32_t>(rng() % 4), rndf(-2, 2), rndf(-2, 2), rndf(-2, 2))) return 1;
    if (!CheckScene(rng() % 100, uint32_t(rng() % 2))) return 1;
    if (!CheckKind(uint32_t(rng() % 4), rndf(-2, 2), 0.0f, 0.0f)) return 1;
    std::array<uint32_t, 8> rc{};
    for (auto& v : rc) v = static_cast<uint32_t>(rng() % 6);
    if (!CheckCommonest(rc, uint32_t(rng() % 9))) return 1;
    if (!CheckNoteAction(int64_t(rng() % 9) - 1, uint32_t(rng() % 9))) return 1;
    if (!CheckHeldKeep(uint32_t(rng() % 4))) return 1;
    if (!CheckPick(uint32_t(rng() % 16), rng() % 10, rng() % 10, uint32_t(rng() % 6) + 1, uint32_t(rng() % 6) + 1)) return 1;
  }
  std::printf("ao_light: exhaustive boundaries, edge cases and 50000 randomized trials passed\n");
  return 0;
}
