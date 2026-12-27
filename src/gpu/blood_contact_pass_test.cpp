// Differential test: Blood exports vs the oracle in contact_pass_rules.h.
// Fallback mode re-implements the flag packing directly against the oracle;
// Blood mode calls the generated la_cpass_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "contact_pass_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "contact_pass_rules.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

namespace cp = mcla::gpu::contact_pass;
namespace gc = mcla::gpu::gpu_class;
namespace ts = mcla::gpu::traffic_shadow;
namespace ct = mcla::gpu::contact_trace;

static bool Fail(const char* what, double got, double want) {
  std::fprintf(stderr, "%s: got=%a expected=%a\n", what, got, want);
  return false;
}
static bool FailU(const char* what, uint64_t got, uint64_t want) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
  return false;
}
static bool SameF(float a, float b) {
  return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}

static const char* PlayerWord(uint32_t code) {
  switch (code) { case 0: return "off"; case 1: return "high"; case 2: return "ultra"; default: return "auto"; }
}
static const char* TrafficWord(uint32_t code) {
  switch (code) { case 0: return "off"; case 1: return "near"; default: return "all"; }
}
static const char* CityWord(uint32_t code) {
  switch (code) { case 0: return "auto"; case 1: return "off"; case 2: return "high"; default: return "ultra"; }
}
static const char* CarRtWord(uint32_t code) {
  switch (code) { case 0: return "off"; case 1: return "ao"; case 2: return "contact"; case 3: return "both"; default: return "auto"; }
}
static const char* PresetWord(uint32_t code) {
  switch (code) { case 0: return "vanilla"; case 1: return "enhanced"; case 2: return "enhanced_rt"; default: return "custom"; }
}

static bool CheckMax(uint32_t a, uint32_t b) {
  const auto want = cp::Max(static_cast<cp::Level>(a), static_cast<cp::Level>(b));
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpass_max_level(a, b);
#else
  const uint32_t got = a < b ? b : a;
#endif
  return got == static_cast<uint32_t>(want) || FailU("max", got, static_cast<uint32_t>(want));
}
static bool CheckKeepMap(uint32_t active, uint32_t map_level, uint32_t flags) {
  const auto want = cp::KeepMapLevelDuringDrain(static_cast<cp::Level>(active),
                                                static_cast<cp::Level>(map_level), (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpass_keep_map_level_during_drain(active, map_level, flags);
#else
  const uint32_t got = std::max(active, (flags & 1) ? map_level : 0u);
#endif
  return got == static_cast<uint32_t>(want) || FailU("keep_map", got, static_cast<uint32_t>(want));
}
static bool CheckNeeds(uint32_t flags) {
  cp::Decision d; d.under_vehicle = (flags & 1) != 0;
  const bool want = cp::NeedsPlayerIdentity(d);
#ifdef LARECOMP_BLOOD
  const bool got = la_cpass_needs_player_identity(flags);
#else
  const bool got = (flags & 1) != 0;
#endif
  return got == want || Fail("needs_player_identity", got, want);
}
static bool CheckPlayerLevel(uint32_t code) {
  const auto want = mcla::gpu::car_shadow_map::Resolve(static_cast<gc::GpuClass>(0), PlayerWord(code)).level;
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpass_player_level(code);
#else
  const uint32_t got = code == 0 ? 0 : code == 1 ? 1 : 2;
#endif
  return got == static_cast<uint32_t>(want) || FailU("player_level", got, static_cast<uint32_t>(want));
}
static bool CheckCityLevel(uint32_t cls, uint32_t tier, uint32_t choice) {
  const auto want = mcla::gpu::city_rt::LevelForRung(static_cast<gc::GpuClass>(cls),
      static_cast<gc::RtTier>(tier), static_cast<mcla::gpu::city_rt::Choice>(choice));
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpass_city_level(cls, tier, choice);
#else
  uint32_t got = 0;
  if (tier != 0 && (choice == 2 || choice == 3)) got = choice - 1;
#endif
  return got == static_cast<uint32_t>(want) || FailU("city_level", got, static_cast<uint32_t>(want));
}
static bool CheckCarSetting(uint32_t car_code, uint32_t preset, uint32_t flags) {
  // Oracle path: resolve "auto" through preset, then SettingOf.
  std::string text = CarRtWord(car_code);
  if (text == "auto") {
    mcla::gpu::gfx_preset::Preset p = mcla::gpu::gfx_preset::Preset::kCustom;
    mcla::gpu::gfx_preset::Parse(PresetWord(preset), &p);
    text = std::string(mcla::gpu::gfx_preset::CarAoAuto(p, (flags & 1) != 0));
  }
  const auto want = mcla::gpu::car_rt_ao::SettingOf(text);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cpass_car_setting(car_code, preset, flags);
#else
  uint32_t got;
  if (car_code != 4) got = car_code;
  else if (preset == 2) got = 3;
  else if (preset >= 3) got = (flags & 1) ? 3 : 0;
  else got = 0;
#endif
  return got == static_cast<uint32_t>(want) || FailU("car_setting", got, static_cast<uint32_t>(want));
}
static bool CheckWanted(uint32_t flags, uint32_t blockers) {
  const bool want = ct::ContactPassWanted((flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0,
                                          (flags & 8) != 0, static_cast<ct::Blockers>(blockers));
#ifdef LARECOMP_BLOOD
  const bool got = la_cpass_contact_pass_wanted(flags, blockers);
#else
  const bool got = (flags & 15) != 0 || blockers != 0;
#endif
  return got == want || Fail("contact_pass_wanted", got, want);
}
static bool CheckUnderCast(float radius) {
  const float want = ct::UnderCastDistance(radius);
#ifdef LARECOMP_BLOOD
  const float got = la_cpass_under_cast_distance(radius);
#else
  const float got = std::isnan(radius) ? radius : (radius < 12.0f ? 12.0f : radius);
#endif
  return SameF(got, want) || Fail("under_cast_distance", got, want);
}
static bool CheckTrafficLimits(uint32_t mode, double radius, int cars, int cascades) {
  const ts::Limits want = ts::LimitsFor(static_cast<ts::Mode>(mode), radius, cars, cascades);
  float r; uint32_t c, casc;
#ifdef LARECOMP_BLOOD
  la_cpass_traffic_limits(mode, radius, cars, cascades, &r, &c, &casc);
#else
  r = 0.0f; c = 0; casc = 4;
  if (mode != 0) {
    r = mode == 1 ? 40.0f : 150.0f;
    c = mode == 1 ? 4u : 16u;
    if (radius > 0.0) r = static_cast<float>(std::min(radius, 1000.0));
    if (cars > 0) c = static_cast<uint32_t>(std::min(cars, 24));
    if (cascades >= 1 && cascades <= 4) casc = static_cast<uint32_t>(cascades);
  }
#endif
  if (!SameF(r, want.radius)) return Fail("traffic_limits_radius", r, want.radius);
  if (c != want.cars) return FailU("traffic_limits_cars", c, want.cars);
  if (casc != want.cascades) return FailU("traffic_limits_cascades", casc, want.cascades);
  return true;
}
static bool CheckUnderWeight(uint32_t flags) {
  cp::Decision d; d.under_vehicle = (flags & 1) != 0;
  const float want = cp::UnderVehicleWeight(d, (flags & 2) != 0, (flags & 4) != 0);
#ifdef LARECOMP_BLOOD
  const float got = la_cpass_under_vehicle_weight(flags);
#else
  const float got = ((flags & 1) && (flags & 2) && (flags & 4)) ? 1.0f : 0.0f;
#endif
  return SameF(got, want) || Fail("under_vehicle_weight", got, want);
}
static bool CheckDepthTag(uint32_t player_id, uint32_t mask, uint32_t flags) {
  const bool want = cp::PlayerDepthTagReady((flags & 1) != 0, player_id, mask);
#ifdef LARECOMP_BLOOD
  const bool got = la_cpass_player_depth_tag_ready(player_id, mask, flags);
#else
  const bool got = (flags & 1) && player_id > 0 && player_id < 24 && (mask & (1u << player_id)) != 0;
#endif
  return got == want || Fail("player_depth_tag_ready", got, want);
}
static bool CheckShouldLog(uint64_t frame, float cutoff, uint32_t flags, bool already) {
  cp::Decision d; d.under_vehicle = (flags & 1) != 0;
  ts::FrameSelection sel; sel.frame = frame; sel.cutoff = cutoff;
  const ts::FrameSelection* ptr = (flags & 4) ? &sel : nullptr;
  bool logged = already;
  const bool want = cp::ShouldLogRadiusFallback(d, ptr, (flags & 2) != 0, logged);
  bool got_logged = already;
  bool got;
#ifdef LARECOMP_BLOOD
  got = la_cpass_should_log_radius_fallback(frame, cutoff, flags, &got_logged);
#else
  const bool usable = ptr && ptr->frame != 0 && std::isfinite(ptr->cutoff) && ptr->cutoff >= 0.0f;
  if (usable) { got_logged = false; got = false; }
  else if (got_logged || !d.under_vehicle || !(flags & 2)) got = false;
  else { got_logged = true; got = true; }
#endif
  if (got != want) return Fail("should_log", got, want);
  if (got_logged != logged) return Fail("should_log_state", got_logged, logged);
  return true;
}

static bool CheckDecide(uint32_t player, uint32_t traffic, uint32_t city, uint32_t cls, uint32_t tier,
                       uint32_t car, uint32_t preset, uint32_t blockers, double radius, int cars, int cascades,
                       float cutoff, uint32_t flags) {
  cp::Rows rows;
  rows.player_shadows = PlayerWord(player);
  rows.traffic_shadows = TrafficWord(traffic);
  rows.city_sun = CityWord(city);
  rows.cls = static_cast<gc::GpuClass>(cls);
  rows.rt_tier = static_cast<gc::RtTier>(tier);
  rows.car_rt = CarRtWord(car);
  rows.preset = PresetWord(preset);
  rows.ambient_occlusion = (flags & 1) ? "rt" : "off";
  rows.blockers = static_cast<ct::Blockers>(blockers);
  rows.traffic_radius = radius;
  rows.traffic_cars = cars;
  rows.traffic_cascades = cascades;
  rows.traffic_cutoff = cutoff;
  const cp::Decision want = cp::Decide(rows);
  uint32_t level, out_flags; float aside;
#ifdef LARECOMP_BLOOD
  la_cpass_decide(player, traffic, city, cls, tier, car, preset, blockers, radius, cars, cascades,
                  cutoff, flags, &level, &out_flags, &aside);
#else
  // Fallback: re-implement Decide from the same rules.
  const uint32_t player_level = player == 0 ? 0 : player == 1 ? 1 : 2;
  const bool map = player_level != 0;
  const bool traffic_on = traffic != 0;
  ts::Limits lim;
  if (traffic_on) {
    lim.radius = traffic == 1 ? 40.0f : 150.0f;
    lim.cars = traffic == 1 ? 4u : 16u;
    if (radius > 0.0) lim.radius = static_cast<float>(std::min(radius, 1000.0));
    if (cars > 0) lim.cars = static_cast<uint32_t>(std::min(cars, 24));
    if (cascades >= 1 && cascades <= 4) lim.cascades = static_cast<uint32_t>(cascades);
  }
  const uint32_t city_level = (tier != 0 && city >= 2) ? city - 1 : 0;
  uint32_t setting;
  if (car != 4) setting = car;
  else if (preset == 2) setting = 3;
  else if (preset == 3) setting = (flags & 1) ? 3 : 0;
  else setting = 0;
  const bool car_sun = tier != 0 && (setting == 2 || setting == 3);
  aside = traffic_on ? (std::isfinite(cutoff) && cutoff >= 0.0f ? cutoff
                       : std::max(std::max(lim.radius, 12.0f), 15.0f)) : 0.0f;
  const bool wanted = map || city_level != 0 || car_sun || traffic_on || blockers != 0;
  level = 0;
  if (map) level = std::max(level, 1u);
  if (traffic_on) level = std::max(level, 1u);
  if (city_level != 0 || car_sun) level = std::max(level, 2u);
  if (blockers != 0) level = std::max(level, 1u);
  out_flags = (map ? 1u : 0u) | (city_level ? 2u : 0u) | (car_sun ? 4u : 0u) |
              (traffic_on ? 8u : 0u) | (wanted ? 16u : 0u);
#endif
  if (level != static_cast<uint32_t>(want.level)) return FailU("decide_level", level, static_cast<uint32_t>(want.level));
  const uint32_t want_flags = (want.map ? 1u : 0u) | (want.city_sun ? 2u : 0u) | (want.car_sun ? 4u : 0u) |
                             (want.under_vehicle ? 8u : 0u) | (want.wanted ? 16u : 0u);
  if (out_flags != want_flags) return FailU("decide_flags", out_flags, want_flags);
  if (!SameF(aside, want.under_vehicle_stand_aside)) return Fail("decide_stand_aside", aside, want.under_vehicle_stand_aside);
  return true;
}

int main() {
  for (uint32_t a = 0; a < 4; ++a) for (uint32_t b = 0; b < 4; ++b) if (!CheckMax(a, b)) return 1;
  for (uint32_t a = 0; a < 3; ++a) for (uint32_t m = 0; m < 3; ++m) for (uint32_t f = 0; f < 2; ++f)
    if (!CheckKeepMap(a, m, f)) return 1;
  for (uint32_t f = 0; f < 2; ++f) if (!CheckNeeds(f)) return 1;
  for (uint32_t c = 0; c < 5; ++c) if (!CheckPlayerLevel(c)) return 1;
  for (uint32_t cls = 0; cls < 3; ++cls) for (uint32_t t = 0; t < 3; ++t) for (uint32_t ch = 0; ch < 5; ++ch)
    if (!CheckCityLevel(cls, t, ch)) return 1;
  for (uint32_t car = 0; car < 5; ++car) for (uint32_t p = 0; p < 5; ++p) for (uint32_t f = 0; f < 2; ++f)
    if (!CheckCarSetting(car, p, f)) return 1;
  for (uint32_t f = 0; f < 16; ++f) for (uint32_t b = 0; b < 4; ++b) if (!CheckWanted(f, b)) return 1;
  for (float r : {0.0f, -0.0f, 11.9f, 12.0f, 12.1f, 100.0f, -1.0f,
                  std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity()})
    if (!CheckUnderCast(r)) return 1;
  for (uint32_t mode = 0; mode < 4; ++mode)
    for (double r : {-1.0, 0.0, 1.0, 1000.0, 1000.1, 2000.0, std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()})
      for (int cars : {-1, 0, 1, 4, 24, 25, 100})
        for (int casc : {-1, 0, 1, 2, 4, 5})
          if (!CheckTrafficLimits(mode, r, cars, casc)) return 1;
  for (uint32_t f = 0; f < 8; ++f) if (!CheckUnderWeight(f)) return 1;
  for (uint32_t id : {0u, 1u, 2u, 23u, 24u, 31u, 0xFFFFFFFFu})
    for (uint32_t mask : {0u, 1u, 2u, 0x8000000u, 0xFFFFFFFFu})
      for (uint32_t f = 0; f < 2; ++f) if (!CheckDepthTag(id, mask, f)) return 1;
  for (uint64_t frame : {0ull, 1ull, 2ull})
    for (float cutoff : {-1.0f, 0.0f, 5.0f, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()})
      for (uint32_t f = 0; f < 8; ++f)
        for (bool already : {false, true})
          if (!CheckShouldLog(frame, cutoff, f, already)) return 1;

  // Decide: exhaustive codes, boundary overrides and cutoffs.
  const float cutoffs[] = {-1.0f, -0.0f, 0.0f, 7.5f, 15.0f, 100.0f,
                           std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()};
  for (uint32_t player = 0; player < 4; ++player)
    for (uint32_t traffic = 0; traffic < 3; ++traffic)
      for (uint32_t city = 0; city < 4; ++city)
        for (uint32_t tier = 0; tier < 3; ++tier)
          for (uint32_t car = 0; car < 5; ++car)
            for (uint32_t preset = 0; preset < 4; ++preset)
              for (uint32_t f = 0; f < 2; ++f)
                if (!CheckDecide(player, traffic, city, 2, tier, car, preset, 0, 0.0, 0, 0, -1.0f, f)) return 1;
  for (uint32_t traffic = 0; traffic < 3; ++traffic)
    for (float cutoff : cutoffs)
      for (double radius : {0.0, 10.0, 1000.0, 2000.0})
        if (!CheckDecide(0, traffic, 1, 2, 2, 0, 3, 0, radius, 0, 0, cutoff, 0)) return 1;
  for (uint32_t blockers = 0; blockers < 3; ++blockers)
    if (!CheckDecide(0, 0, 1, 0, 0, 0, 3, blockers, 0.0, 0, 0, -1.0f, 0)) return 1;

  std::mt19937_64 rng(0xCA55);
  const float edge_cutoff[] = {-1.0f, 0.0f, 7.5f, 15.0f, std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()};
  for (uint32_t i = 0; i < 50000; ++i) {
    if (!CheckMax(static_cast<uint32_t>(rng() % 3), static_cast<uint32_t>(rng() % 3)) ||
        !CheckPlayerLevel(static_cast<uint32_t>(rng() % 5)) ||
        !CheckCityLevel(static_cast<uint32_t>(rng() % 3), static_cast<uint32_t>(rng() % 3),
                        static_cast<uint32_t>(rng() % 4)) ||
        !CheckCarSetting(static_cast<uint32_t>(rng() % 5), static_cast<uint32_t>(rng() % 4),
                         static_cast<uint32_t>(rng() % 2)) ||
        !CheckUnderWeight(static_cast<uint32_t>(rng() % 8)) ||
        !CheckDepthTag(static_cast<uint32_t>(rng() % 26), static_cast<uint32_t>(rng()),
                       static_cast<uint32_t>(rng() % 2)) ||
        !CheckShouldLog(static_cast<uint64_t>(rng() % 3), edge_cutoff[rng() % 6],
                        static_cast<uint32_t>(rng() % 8), (rng() & 1) != 0)) return 1;
    if (!CheckDecide(static_cast<uint32_t>(rng() % 4), static_cast<uint32_t>(rng() % 3),
                     static_cast<uint32_t>(rng() % 4), static_cast<uint32_t>(rng() % 3),
                     static_cast<uint32_t>(rng() % 3), static_cast<uint32_t>(rng() % 5),
                     static_cast<uint32_t>(rng() % 4), static_cast<uint32_t>(rng() % 3),
                     static_cast<double>(static_cast<int>(rng() % 2001) - 1000),
                     static_cast<int>(rng() % 30) - 5, static_cast<int>(rng() % 7) - 1,
                     edge_cutoff[rng() % 6], static_cast<uint32_t>(rng() % 2))) return 1;
  }
  std::printf("contact_pass: exhaustive codes/flags, boundaries, NaN/Inf and 50000 randomized trials passed\n");
  return 0;
}
