// Differential checks against the renderer-independent C++ rules.
// Blood rounds each product before addition. Keep the oracle on the same path.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#undef LARECOMP_BLOOD
#define TEST_BLOOD
#endif
#include "car_chrome_rules.h"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace c = mcla::gpu::car_chrome;

static void Check(float actual, float expected, int line) {
  if (actual == expected || (std::isnan(actual) && std::isnan(expected))) return;
  std::fprintf(stderr, "line %d: got %a, expected %a\n", line, actual, expected);
  std::exit(1);
}
#define CHECK(a, b) Check((a), (b), __LINE__)

int main() {
#ifdef TEST_BLOOD
  CHECK(la_cchrome_reflect_length(), c::kReflectLength);
  CHECK(la_cchrome_sky_length(), c::kSkyLength);
  CHECK(la_cchrome_reflect_steps(), c::kReflectSteps);
  CHECK(la_cchrome_sky_steps(), c::kSkySteps);
  CHECK(la_cchrome_start_min(), c::kStartMin);
  CHECK(la_cchrome_dark(), c::kDark);
  CHECK(la_cchrome_full(), c::kFull);
  CHECK(la_cchrome_normal_min(), c::kNormalMin);
  CHECK(la_cchrome_approach_span(), c::kApproachSpan);
  CHECK(la_cchrome_silhouette_taps(), c::kSilhouetteTaps);
  for (int i = -1; i <= c::kSilhouetteTaps; ++i) {
    int x, y;
    const bool valid = i >= 0 && i < c::kSilhouetteTaps;
    CHECK(la_cchrome_silhouette_offset(i, &x, &y), valid);
    if (valid) {
      CHECK(x, c::kSilhouetteOffsets[i][0]);
      CHECK(y, c::kSilhouetteOffsets[i][1]);
    }
  }
#endif
  std::mt19937 rng(724);
  std::uniform_real_distribution<float> sample(-1.f, 2.f);
  const float edges[] = {NAN, INFINITY, -INFINITY, -0.f, 0.f, .001f, .1f, .2f, 1.f, -1.f};
  for (int trial = 0; trial < 60080; ++trial) {
    float v[8];
    for (auto& value : v) value = sample(rng);
    v[0] = std::abs(v[0]) * 20;
    v[1] *= .03f;
    v[2] = v[0] + sample(rng) * .1f;
    if (trial < 80) v[trial % 8] = edges[trial / 8];
    auto [depth, slack, stored, nv, focal, height, weight, strength] = v;
    float taps[c::kSilhouetteTaps]{};
    taps[rng() % c::kSilhouetteTaps] = stored;
    const auto w = c::MakeWindowShape(depth, height, slack);
    const auto d = c::SkyDirection(nv, focal, height);
#ifdef TEST_BLOOD
    const int steps = trial % 15;
    const int index = int(rng() % 16) - 2;
    CHECK(la_cchrome_ray_distance(index, steps, depth), c::RayDistance(index, steps, depth));
    CHECK(la_cchrome_thickness(depth), c::Thickness(depth));
    CHECK(la_cchrome_surface_slack(depth, height, focal, nv), c::SurfaceSlack(depth, height, focal, nv));
    float a, b, f, t;
    la_cchrome_make_window_shape(depth, height, slack, &a, &b, &f, &t);
    CHECK(a, w.bias);
    CHECK(b, w.ramp);
    CHECK(f, w.fall);
    CHECK(t, w.thickness);
    CHECK(la_cchrome_agreement_tolerance(depth, slack), c::AgreementTolerance(depth, slack));
    CHECK(la_cchrome_agreement(stored, depth, slack), c::Agreement(stored, depth, slack));
    CHECK(la_cchrome_texel_agreement(stored, depth, slack), c::TexelAgreement(stored, depth, slack));
    CHECK(la_cchrome_silhouette_agreement(weight, taps, c::kSilhouetteTaps, depth, slack),
          c::SilhouetteAgreement(weight, taps, depth, slack));
    la_cchrome_sky_direction(nv, focal, height, &a, &b, &f);
    CHECK(a, d.x);
    CHECK(b, d.y);
    CHECK(f, d.z);
    CHECK(la_cchrome_occlude(depth, weight, strength), c::Occlude(depth, weight, strength));
    CHECK(la_cchrome_chrome_colour(depth, slack, stored, nv, focal, height, weight, strength),
          c::ChromeColour(depth, slack, stored, nv, focal, height, weight, strength));
#else
    CHECK(w.fall, height * .5f);
    CHECK(c::SilhouetteAgreement(weight, taps, depth, slack),
          std::max(weight, c::TexelAgreement(stored, depth, slack)));
    CHECK(c::Occlude(depth, 0, strength), depth * (1 - c::kDark * std::clamp(0.f * strength, 0.f, 1.f)));
    if (std::isfinite(d.x)) CHECK(std::abs(d.x) <= 1, true);
#endif
  }
  std::puts("car chrome: 60080 trials passed");
}
