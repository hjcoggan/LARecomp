// Differential checks for the packed settings, bounds and coverage ABI.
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
#include "car_body_shadow_rules.h"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace b = mcla::gpu::car_body_shadow;

static void Check(bool ok, int line, int trial) {
  if (ok) return;
  std::fprintf(stderr, "line %d failed at trial %d\n", line, trial);
  std::exit(1);
}
#define CHECK(expr) Check((expr), __LINE__, trial)

int main() {
  std::mt19937 rng(918);
  std::uniform_real_distribution<float> sample(-2.f, 2.f);
  const float edges[] = {NAN, INFINITY, -INFINITY, -0.f, 0.f, .45f, 1.f, 2.f};
  for (int trial = 0; trial < 60080; ++trial) {
    const unsigned flags = trial % 32;
    auto settings = b::SelectSettings(flags & 1, flags & 2, flags & 4, flags & 8, flags & 16);
    const unsigned packed = settings.player | settings.other << 1 | settings.skip << 2;
#ifdef TEST_BLOOD
    CHECK(la_cbshadow_distance() == b::kDistance);
    CHECK(la_cbshadow_select_settings(flags) == packed);
    CHECK(la_cbshadow_active(packed) == settings.Active());
#else
    CHECK(packed == ((flags & 8) ? 4 : (flags & 20) == 4 ? flags & 3 : 0));
#endif
    b::TraceBounds combined{};
    float bounds[6]{};
    for (int pass = 0; pass < 2; ++pass) {
      std::array<b::Vec3, 4> world{};
      float matrix[12], part[6];
      for (int i = 0; i < 12; ++i) matrix[i] = sample(rng);
      for (auto& value : part) value = sample(rng);
      if (trial < 48) part[trial % 6] = edges[trial / 6];
      for (int i = 0; i < 12; ++i) world[i / 3][i % 3] = matrix[i];
      combined.Include(world, part, part + 3);
#ifdef TEST_BLOOD
      CHECK(la_cbshadow_include(bounds, 6, pass != 0, matrix, 12, part, 6));
      for (int i = 0; i < 6; ++i) {
        float expected = i < 3 ? combined.low[i] : combined.high[i - 3];
        CHECK(bounds[i] == expected || (std::isnan(bounds[i]) && std::isnan(expected)));
      }
      CHECK(la_cbshadow_dot(matrix[0], matrix[1], matrix[2], matrix[3], matrix[4], matrix[5]) ==
            b::Dot(world[0], world[1]));
#else
      CHECK(combined.valid);
      (void)bounds;
#endif
    }

    const float angle = sample(rng);
    const float c = std::cos(angle), s = std::sin(angle);
    b::Box box{{}, {{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}}, {1, .5f, 2}};
    const uint32_t owner = rng() % 4;
    const size_t count = rng() % 7;
    std::array<b::TraceBounds, 6> traces{};
    std::array<b::DecalCoverage, 6> coverage{};
    uint32_t key = 0;
    for (size_t i = 0; i < count; ++i) {
      auto& trace = traces[i];
      trace.owner = rng() % 4;
      trace.valid = rng() % 4 != 0;
      for (int j = 0; j < 3; ++j) {
        const float center = sample(rng) * .25f, half = std::abs(sample(rng));
        trace.low[j] = center - half;
        trace.high[j] = center + half;
      }
      if (trial < 80) trace.low[trial % 3] = edges[trial % 8];
      if (i && trial % 5 == 0) trace = traces[0];
      key += rng() % 3;
      coverage[i] = {key, bool(rng() & 1), bool(rng() & 1)};
    }
    const uint32_t query = rng() % 10;
    const bool applied = rng() & 1;
    const auto match = b::MatchTraceBounds(box, owner, std::span(traces).first(count));
    const auto handoff = b::Handoff(std::span(coverage).first(count), query, applied);
#ifdef TEST_BLOOD
    float body[15]{}, spans[36]{};
    uint32_t meta[12]{}, records[12]{};
    std::copy_n(box.center.begin(), 3, body);
    for (int j = 0; j < 3; ++j) std::copy_n(box.axis[j].begin(), 3, body + 3 + 3 * j);
    std::copy_n(box.half.begin(), 3, body + 12);
    for (size_t i = 0; i < count; ++i) {
      std::copy_n(traces[i].low.begin(), 3, spans + 6 * i);
      std::copy_n(traces[i].high.begin(), 3, spans + 6 * i + 3);
      meta[2 * i] = traces[i].valid;
      meta[2 * i + 1] = traces[i].owner;
      records[2 * i] = coverage[i].key;
      records[2 * i + 1] = coverage[i].owned | coverage[i].submitted << 1;
    }
    CHECK(la_cbshadow_match_trace_bounds(body, 15, owner, spans, 6 * count, meta, 2 * count) == match);
    CHECK(la_cbshadow_handoff(records, 2 * count, query, applied) == static_cast<uint32_t>(handoff));
#else
    CHECK(match == b::kNoTraceMatch || (match < count && traces[match].valid));
    CHECK((handoff == b::DecalHandoff::kNoKey) == (query == 0));
    CHECK(applied || handoff != b::DecalHandoff::kApplied);
#endif
  }
  std::puts("car body shadow: 60080 trials passed");
}
