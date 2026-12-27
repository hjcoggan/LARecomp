// Match Blood's separately rounded IEEE-754 products and sums at the thresholds.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "view_hold_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "view_hold_rules.h"
#endif

#include <cstdio>
#include <limits>
#include <random>

namespace vh = mcla::gpu::view_hold;

static bool Check(const vh::Camera& camera, float cosine, int64_t now, int64_t previous,
                  vh::Decision decision) {
  const auto& p = camera.position;
  const auto& a = camera.forward;
  const auto& b = camera.up;
  vh::MapSample sample;
  sample.time_ns = now;
#ifdef LARECOMP_BLOOD
  const bool positioned = la_view_hold_positioned(p[0], p[1], p[2], a[0], a[1], a[2], b[0], b[1], b[2]);
  const bool turned = la_view_hold_turned(a[0], a[1], a[2], b[0], b[1], b[2], cosine);
  const auto deadline = la_view_hold_map_deadline(now, previous, uint32_t(decision));
#else
  const auto dot = [](const auto& x, const auto& y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const bool positioned = std::abs(p[0]) <= 1e6f && std::abs(p[1]) <= 1e6f && std::abs(p[2]) <= 1e6f &&
                          dot(a, a) >= 0.9f && dot(a, a) <= 1.1f && dot(b, b) >= 0.9f &&
                          dot(b, b) <= 1.1f && std::abs(dot(a, b)) < 0.1f;
  const bool turned = dot(a, b) < cosine * std::sqrt(dot(a, a) * dot(b, b));
  const auto deadline = (decision == vh::Decision::kAge && now < previous + 33333333
                             ? previous : now) + 33333333;
#endif
  if (positioned == vh::Positioned(camera) && turned == vh::Turned(a, b, cosine) &&
      deadline == vh::MapDeadline(sample, previous, decision)) return true;
  std::fprintf(stderr, "positioned=%d/%d turned=%d/%d deadline=%lld/%lld\n",
               positioned, vh::Positioned(camera), turned, vh::Turned(a, b, cosine),
               (long long)deadline, (long long)vh::MapDeadline(sample, previous, decision));
  return false;
}

int main() {
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr vh::Camera base{{-1e6f, 0, 1e6f}, {1, 0, 0}, {0, 1, 0}};
  for (float x : {nan, inf, -inf, 0.f, -1.f, 1.f, 0.1f, std::nextafter(0.1f, 0.f),
                  std::sqrt(0.9f), std::sqrt(1.1f), std::nextafter(1e6f, inf)}) {
    for (unsigned j = 0; j < 9; ++j) {
      auto camera = base;
      (j < 3 ? camera.position : j < 6 ? camera.forward : camera.up)[j % 3] = x;
      if (!Check(camera, x, 10 + vh::kMapPeriodNs - 1, 10, vh::Decision::kAge)) return 1;
    }
  }
  for (int offset : {-1, 0, 1}) {
    if (!Check(base, 0, 10 + vh::kMapPeriodNs + offset, 10, vh::Decision::kAge)) return 1;
  }

  std::mt19937 rng(0x71e4);
  std::uniform_real_distribution<float> coord(-1.f, 1.f);
  constexpr unsigned trials = 50000;
  for (unsigned i = 0; i < trials; ++i) {
    vh::Camera camera{{coord(rng) * 1.1e6f, coord(rng) * 1.1e6f, coord(rng) * 1.1e6f},
                      {coord(rng), coord(rng), coord(rng)}, {coord(rng), coord(rng), coord(rng)}};
    if (i % 2) {
      camera.forward = {1.f + coord(rng) * 0.06f, coord(rng) * 0.1f, coord(rng) * 0.1f};
      camera.up = {coord(rng) * 0.1f, 1.f + coord(rng) * 0.06f, coord(rng) * 0.1f};
    }
    const auto& a = camera.forward;
    const auto& b = camera.up;
    const float cosine = i % 3 ? coord(rng) : vh::Dot(a, b) / std::sqrt(vh::Dot(a, a) * vh::Dot(b, b));
    const int64_t previous = int64_t(rng()) * 1000;
    const int64_t now = previous + int64_t(rng() % 100000000) - vh::kMapPeriodNs;
    if (!Check(camera, cosine, now, previous, vh::Decision(rng() % 8))) {
      std::fprintf(stderr, "trial %u\n", i);
      return 1;
    }
  }
  std::printf("%u view hold trials matched across all three rules\n", trials);
}
