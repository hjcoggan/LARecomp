// Differential test: Blood exports vs the oracle in headlight_pass_rules.h.
// Fallback mode re-implements the flag packing directly against the oracle;
// Blood mode calls the generated la_hlpass_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "headlight_pass_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "headlight_pass_rules.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace hl = larecomp::gpu::headlight_pass;

static bool Fail(const char* what, double got, double want) {
  std::fprintf(stderr, "%s: got=%a expected=%a\n", what, got, want);
  return false;
}
static bool FailU(const char* what, uint64_t got, uint64_t want) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
  return false;
}
static bool SameD(double a, double b) {
  return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}
static bool SameF(float a, float b) {
  return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}

static uint32_t WordCode(const char* w) {
  if (std::string_view(w) == "pass") return 1;
  if (std::string_view(w) == "both") return 2;
  return 0;
}

static bool CheckRouteForRt(uint32_t route, uint32_t flags) {
  const auto want = hl::RouteForRtLights(static_cast<hl::Route>(route), (flags & 1) != 0);
  uint32_t got;
#ifdef LARECOMP_BLOOD
  got = la_hlpass_route_for_rt(route, flags);
#else
  got = ((flags & 1) && route == 0) ? 1 : route;
#endif
  return got == static_cast<uint32_t>(want) || FailU("route_for_rt", got, static_cast<uint32_t>(want));
}
static bool CheckParse(const char* word) {
  const auto want = hl::ParseRoute(word);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_hlpass_parse_route(WordCode(word));
#else
  const uint32_t got = (std::string_view(word) == "pass") ? 1 : (std::string_view(word) == "both") ? 2 : 0;
#endif
  return got == static_cast<uint32_t>(want) || FailU("parse_route", got, static_cast<uint32_t>(want));
}
static bool CheckRouteName(uint32_t route) {
  const char* want_name = hl::RouteName(static_cast<hl::Route>(route));
  uint32_t got;
#ifdef LARECOMP_BLOOD
  got = la_hlpass_route_name(route);
#else
  got = (std::string_view(want_name) == "pass") ? 1 : (std::string_view(want_name) == "both") ? 2 : 0;
#endif
  const uint32_t want = (std::string_view(want_name) == "pass") ? 1 : (std::string_view(want_name) == "both") ? 2 : 0;
  return got == want || FailU("route_name", got, want);
}
static bool CheckForwardStage(uint32_t route, uint32_t flags) {
  const bool want = hl::ForwardStageOn(static_cast<hl::Route>(route), (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_forward_stage_on(route, flags);
#else
  const bool got = route != 1 || (flags & 1) != 0;
#endif
  return got == want || Fail("forward_stage_on", got, want);
}
static bool CheckPassLights(uint32_t route) {
  const bool want = hl::PassLightsHeadlights(static_cast<hl::Route>(route));
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_pass_lights_headlights(route);
#else
  const bool got = route != 0;
#endif
  return got == want || Fail("pass_lights_headlights", got, want);
}
static bool CheckSources(uint32_t route, uint32_t sources) {
  const uint32_t want = hl::SourcesFor(static_cast<hl::Route>(route), sources);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_hlpass_sources_for(route, sources);
#else
  const uint32_t got = route != 0 ? (sources | larecomp::gpu::local_lights::kSourceFrame) : sources;
#endif
  return got == want || FailU("sources_for", got, want);
}
static bool CheckPassOn(uint32_t route, uint32_t flags) {
  const bool want = hl::PassOn(static_cast<hl::Route>(route), (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_pass_on(route, flags);
#else
  const bool got = (flags & 1) || route != 0;
#endif
  return got == want || Fail("pass_on", got, want);
}
static bool CheckPassLightsDraw(uint32_t carry, uint32_t flags) {
  hl::DrawCover c;
  c.carry = static_cast<hl::Carry>(carry);
  c.planes_ready = (flags & 1) != 0;
  c.shader_lit = (flags & 2) != 0;
  const bool want = hl::PassLightsDraw(c);
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_pass_lights_draw(carry, flags);
#else
  const bool got = c.planes_ready && c.shader_lit && (carry == 3 || carry == 2);
#endif
  return got == want || Fail("pass_lights_draw", got, want);
}
static bool CheckDrops(uint32_t route, uint32_t carry, uint32_t flags) {
  hl::DrawCover c;
  c.carry = static_cast<hl::Carry>(carry);
  c.planes_ready = (flags & 1) != 0;
  c.shader_lit = (flags & 2) != 0;
  const bool want = hl::DropsForwardStage(static_cast<hl::Route>(route), c);
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_drops_forward_stage(route, carry, flags);
#else
  const bool got = route == 1 && c.planes_ready && c.shader_lit && (carry == 3 || carry == 2);
#endif
  return got == want || Fail("drops_forward_stage", got, want);
}
static bool CheckConstants() {
#ifdef LARECOMP_BLOOD
  if (la_hlpass_lit_shaders() != hl::kLitShaders) return FailU("lit_shaders", la_hlpass_lit_shaders(), hl::kLitShaders);
  if (la_hlpass_forward_edited() != hl::kForwardEdited) return FailU("forward_edited", la_hlpass_forward_edited(), hl::kForwardEdited);
  if (la_hlpass_left_out_no_grid() != hl::kLeftOutNoGrid) return FailU("left_out_no_grid", la_hlpass_left_out_no_grid(), hl::kLeftOutNoGrid);
  if (la_hlpass_left_out_ambient() != hl::kLeftOutAmbient) return FailU("left_out_ambient", la_hlpass_left_out_ambient(), hl::kLeftOutAmbient);
  if (la_hlpass_forward_left_out() != hl::kForwardLeftOut) return FailU("forward_left_out", la_hlpass_forward_left_out(), hl::kForwardLeftOut);
  if (!SameD(la_hlpass_ratio_low(), hl::kRatioLow)) return Fail("ratio_low", la_hlpass_ratio_low(), hl::kRatioLow);
  if (!SameD(la_hlpass_ratio_high(), hl::kRatioHigh)) return Fail("ratio_high", la_hlpass_ratio_high(), hl::kRatioHigh);
  if (!SameD(la_hlpass_pixel_tolerance(), hl::kPixelTolerance)) return Fail("pixel_tolerance", la_hlpass_pixel_tolerance(), hl::kPixelTolerance);
  if (!SameD(la_hlpass_same_share_min(), hl::kSameShareMin)) return Fail("same_share_min", la_hlpass_same_share_min(), hl::kSameShareMin);
  if (!SameD(la_hlpass_floor_of_same_luma(), hl::kFloorOfSameLuma)) return Fail("floor_of_same_luma", la_hlpass_floor_of_same_luma(), hl::kFloorOfSameLuma);
  if (la_hlpass_min_both_pixels() != hl::kMinBothPixels) return FailU("min_both_pixels", la_hlpass_min_both_pixels(), hl::kMinBothPixels);
  if (!SameD(la_hlpass_ao_share_low(), hl::kAoShareLow)) return Fail("ao_share_low", la_hlpass_ao_share_low(), hl::kAoShareLow);
  if (!SameD(la_hlpass_ao_share_high(), hl::kAoShareHigh)) return Fail("ao_share_high", la_hlpass_ao_share_high(), hl::kAoShareHigh);
  if (!SameD(la_hlpass_ao_brighter_max(), hl::kAoBrighterMax)) return Fail("ao_brighter_max", la_hlpass_ao_brighter_max(), hl::kAoBrighterMax);
  if (!SameD(la_hlpass_forward_only_share_max(), hl::kForwardOnlyShareMax)) return Fail("forward_only_share_max", la_hlpass_forward_only_share_max(), hl::kForwardOnlyShareMax);
  if (!SameD(la_hlpass_cost_over_4k_ms(), hl::kCostOver4kMs)) return Fail("cost_over_4k", la_hlpass_cost_over_4k_ms(), hl::kCostOver4kMs);
  if (!SameD(la_hlpass_cost_over_1080_ms(), hl::kCostOver1080Ms)) return Fail("cost_over_1080", la_hlpass_cost_over_1080_ms(), hl::kCostOver1080Ms);
#endif
  return true;
}

static bool CheckJudge(const std::vector<float>& f, const std::vector<float>& p, float lit_floor) {
  const hl::IdentityVerdict want = hl::JudgeIdentity(f.data(), p.data(), f.size(), lit_floor);
  uint64_t pixels, fl, pl, both, fo, po;
  double ratio, share;
  uint32_t flags;
#ifdef LARECOMP_BLOOD
  la_hlpass_judge_identity(f.data(), f.size(), p.data(), p.size(), static_cast<uint32_t>(f.size()), lit_floor,
                           &pixels, &fl, &pl, &both, &fo, &po, &ratio, &share, &flags);
#else
  pixels = f.size(); fl = 0; pl = 0; both = 0; fo = 0; po = 0;
  double sf = 0, sp = 0; uint64_t same = 0;
  for (size_t i = 0; i < f.size(); ++i) {
    const bool a = f[i] > lit_floor, b = p[i] > lit_floor;
    fl += a; pl += b;
    if (a && b) {
      ++both; sf += f[i]; sp += p[i];
      same += std::fabs(double(p[i]) - double(f[i])) <= double(hl::kPixelTolerance) * std::max(double(f[i]), double(hl::kFloorOfSameLuma));
    } else if (a) ++fo; else if (b) ++po;
  }
  ratio = both ? (sf > 0 ? sp / sf : 0.0) : 0.0;
  share = both ? double(same) / double(both) : 0.0;
  flags = (both >= hl::kMinBothPixels ? 1u : 0u) | (both >= hl::kMinBothPixels && ratio >= double(hl::kRatioLow) && ratio <= double(hl::kRatioHigh) && share >= double(hl::kSameShareMin) ? 2u : 0u);
#endif
  if (pixels != want.pixels || fl != want.forward_lit || pl != want.pass_lit || both != want.both ||
      fo != want.forward_only || po != want.pass_only) return FailU("judge_counts", both, want.both);
  if (!SameD(ratio, want.ratio)) return Fail("judge_ratio", ratio, want.ratio);
  if (!SameD(share, want.same_share)) return Fail("judge_same_share", share, want.same_share);
  if (flags != ((want.enough ? 1u : 0u) | (want.ok ? 2u : 0u))) return FailU("judge_flags", flags, want.enough | (want.ok << 1));
  return true;
}

static bool CheckClassify(double ratio, double same_share, uint32_t flags, double ratio_ao_off) {
  hl::IdentityVerdict v;
  v.enough = (flags & 1) != 0;
  v.ok = (flags & 2) != 0;
  v.ratio = ratio;
  v.same_share = same_share;
  const auto want = hl::ClassifyIdentity(v, (flags & 4) != 0, ratio_ao_off);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_hlpass_classify_identity(ratio, flags, ratio_ao_off);
#else
  uint32_t got;
  if (!v.enough) got = 0;
  else if (v.ok) got = 1;
  else if ((flags & 4)) got = 4;
  else if (ratio_ao_off > 0.0) {
    const double s = ratio / ratio_ao_off;
    got = (s >= hl::kAoShareLow && s <= hl::kAoShareHigh) ? 2 : 4;
  } else got = (ratio >= double(hl::kRatioLow) && ratio <= hl::kAoBrighterMax) ? 3 : 4;
#endif
  return got == static_cast<uint32_t>(want) || FailU("classify_identity", got, static_cast<uint32_t>(want));
}

static bool CheckMayRetire(uint32_t scenes, uint32_t identical, double share, double c4, double c1080, uint32_t flags) {
  hl::GateInputs in;
  in.scenes = scenes; in.scenes_identical = identical;
  in.forward_only_share = share; in.cost_over_4k_ms = c4; in.cost_over_1080_ms = c1080;
  in.owner_saw = (flags & 1) != 0;
  const bool want = hl::MayRetire(in);
#ifdef LARECOMP_BLOOD
  const bool got = la_hlpass_may_retire(scenes, identical, share, c4, c1080, flags);
#else
  const bool got = scenes != 0 && identical == scenes && share <= hl::kForwardOnlyShareMax && c4 <= hl::kCostOver4kMs && c1080 <= hl::kCostOver1080Ms && (flags & 1);
#endif
  return got == want || Fail("may_retire", got, want);
}

int main() {
  if (!CheckConstants()) return 1;
  const char* words[] = {"forward", "pass", "both", "", "Pass", "PASS", "both ", "forward ", "unknown", "0"};
  for (const char* w : words) if (!CheckParse(w)) return 1;
  for (uint32_t r = 0; r < 6; ++r) {
    if (!CheckRouteName(r)) return 1;
    for (uint32_t flags = 0; flags < 2; ++flags) {
      if (!CheckRouteForRt(r, flags) || !CheckForwardStage(r, flags) || !CheckPassOn(r, flags)) return 1;
    }
    if (!CheckPassLights(r)) return 1;
    for (uint32_t s : {0u, 1u, 2u, 0xFFFFFFFFu}) if (!CheckSources(r, s)) return 1;
  }
  for (uint32_t carry = 0; carry < 6; ++carry)
    for (uint32_t flags = 0; flags < 4; ++flags) {
      if (!CheckPassLightsDraw(carry, flags)) return 1;
      for (uint32_t r = 0; r < 4; ++r) if (!CheckDrops(r, carry, flags)) return 1;
    }

  // JudgeIdentity: empty, boundaries of lit_floor, NaN/Inf, min-both boundary.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float vals[] = {0.0f, -0.0f, 0.01f, 0.0100001f, 0.5f, 1.0f, -1.0f, nan, inf, -inf, 1e30f};
  for (float a : vals) for (float b : vals) {
    if (!CheckJudge({a}, {b}, 0.01f) || !CheckJudge({a}, {b}, 0.0f)) return 1;
  }
  for (size_t n : {0u, 1u, 199u, 200u, 201u}) {
    std::vector<float> f(n, 0.5f), p(n, 0.5f);
    if (!CheckJudge(f, p, 0.01f)) return 1;
    for (auto& v : f) v = 0.0f;
    if (!CheckJudge(f, p, 0.01f)) return 1;
    for (auto& v : p) v = 0.0f;
    if (!CheckJudge(f, p, 0.01f)) return 1;
  }
  // Ratio / same-share boundaries: 200 both pixels, pass = k*forward.
  for (double k : {0.94, 0.95, 1.0, 1.05, 1.06, 0.5, 2.0}) {
    std::vector<float> f(200, 0.5f), p(200, static_cast<float>(0.5 * k));
    if (!CheckJudge(f, p, 0.01f)) return 1;
  }
  // Floor-of-same-luma: tiny forward, pass within 10% of floor.
  {
    std::vector<float> f(200, 0.001f), p(200, 0.001f + 0.001f);
    if (!CheckJudge(f, p, 0.0005f)) return 1;
  }

  for (uint32_t flags = 0; flags < 8; ++flags)
    for (double ratio : {0.0, 0.94, 0.95, 1.0, 1.25, 1.26, 2.2, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
      for (double ao : {0.0, -1.0, 0.5, 1.0, 1.25, 2.0}) {
        if (!CheckClassify(ratio, 0.9, flags, ao)) return 1;
      }
  for (uint32_t flags = 0; flags < 2; ++flags)
    for (uint32_t scenes : {0u, 1u, 2u})
      for (uint32_t ident : {0u, 1u, 2u, 3u})
        for (double share : {0.0, 0.02, 0.021, -0.1, std::numeric_limits<double>::quiet_NaN()})
          for (double c4 : {0.0, 0.3, 0.31, -1.0})
            for (double c1080 : {0.0, 0.15, 0.16, -1.0})
              if (!CheckMayRetire(scenes, ident, share, c4, c1080, flags)) return 1;

  std::mt19937_64 rng(0xB10D);
  const float edge[] = {0.0f, -0.0f, 0.01f, 0.5f, 1.0f, nan, inf, -inf};
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t route = static_cast<uint32_t>(rng() % 4);
    if (!CheckRouteForRt(route, static_cast<uint32_t>(rng() % 2)) ||
        !CheckForwardStage(route, static_cast<uint32_t>(rng() % 2)) ||
        !CheckPassLights(route) || !CheckPassOn(route, static_cast<uint32_t>(rng() % 2)) ||
        !CheckSources(route, static_cast<uint32_t>(rng())) ||
        !CheckDrops(route, static_cast<uint32_t>(rng() % 5), static_cast<uint32_t>(rng() % 4))) return 1;
    const size_t n = static_cast<size_t>(rng() % 12);
    std::vector<float> f(n), p(n);
    for (size_t j = 0; j < n; ++j) {
      f[j] = (rng() % 3 == 0) ? edge[rng() % 8] : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f;
      p[j] = (rng() % 3 == 0) ? edge[rng() % 8] : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.0f;
    }
    const float floor = (rng() % 2) ? 0.01f : 0.0f;
    if (!CheckJudge(f, p, floor)) return 1;
    if (!CheckClassify(static_cast<double>(static_cast<int>(rng() % 4001) - 2000) / 1000.0,
                       static_cast<double>(rng() % 101) / 100.0,
                       static_cast<uint32_t>(rng() % 8),
                       static_cast<double>(static_cast<int>(rng() % 4001) - 2000) / 1000.0)) return 1;
    if (!CheckMayRetire(static_cast<uint32_t>(rng() % 4), static_cast<uint32_t>(rng() % 4),
                        static_cast<double>(static_cast<int>(rng() % 101) - 50) / 1000.0,
                        static_cast<double>(static_cast<int>(rng() % 101) - 50) / 1000.0,
                        static_cast<double>(static_cast<int>(rng() % 101) - 50) / 1000.0,
                        static_cast<uint32_t>(rng() % 2))) return 1;
  }
  std::printf("headlight_pass: exhaustive enums/flags, boundaries, NaN/Inf and 50000 randomized trials passed\n");
  return 0;
}
