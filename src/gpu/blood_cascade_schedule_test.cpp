#include "cascade_schedule_rules.h"

#include <cstdio>
#include <random>

namespace cs = mcla::gpu::cascade_schedule;

int main() {
  for (unsigned c = 0; c < 256; ++c) {
    if (cs::Period(c) != cs::ReferencePeriod(c) || la_cascade_tile_bit(c) != cs::TileBit(c)) return 1;
  }
  if (la_cascade_tile_bit(UINT32_MAX) != 0) return 1;

  std::mt19937 rng(0xc45cade);
  std::uniform_real_distribution<float> coord(-100.f, 100.f);
  constexpr unsigned trials = 30000;
  std::array<unsigned, unsigned(cs::Reason::kCount)> hits{};
  for (unsigned i = 0; i < trials; ++i) {
    const uint8_t c = 3 + rng() % 2;
    const uint64_t age = i % 41 == 0 ? UINT64_MAX : rng() % 5;
    cs::View a;
    a.valid = true;
    a.eye = {coord(rng), coord(rng), coord(rng)};
    a.forward = a.heading = {0, 0, 1};
    a.up = a.sun = {0, 1, 0};
    a.stable_far = rng() % 2 ? 0.f : 1.f + std::abs(coord(rng));
    for (auto& x : a.fit) x = coord(rng);
    cs::View b = a;
    cs::Casters old;
    const unsigned count = rng() % 33;
    for (unsigned j = 0; j < count; ++j) {
      old.Add({uint32_t(rng()), {coord(rng), coord(rng), coord(rng)}, uint8_t(1 + rng() % 4)});
    }
    auto now = old;
    std::shuffle(now.items.begin(), now.items.begin() + now.count, rng);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    switch (rng() % 22) {
      case 0: b.valid = false; break;
      case 1: ++b.cut; ++b.hour_jump; break;
      case 2: ++b.hour_jump; break;
      case 3: ++b.weather; break;
      case 4: b.sun[0] = coord(rng) * 0.0001f; break;
      case 5: a.sun[1] = 0.989f; b.sun[1] = 0.991f; break;
      case 6: b.fit[rng() % 8] = nan; break;
      case 7: ++b.stable_far; break;
      case 8: b.eye[0] += coord(rng) * 0.05f; break;
      case 9: b.heading[2] = 0.99f; break;
      case 10: b.forward[2] -= std::abs(coord(rng)) * 0.0002f; break;
      case 11: b.up[1] = 0.98f; break;
      case 12: now.incomplete = true; break;
      case 13: if (now.count) --now.count; break;
      case 14: now.Add({0, {}, 4}); break;
      case 15: if (now.count) now.items[0].position[0] = nan; break;
      case 16: if (now.count) now.items[0].position[1] += coord(rng) * 0.003f; break;
      case 17: if (now.count) now.items[0].last_cascade = 4; break;
      case 18: b.eye[1] = nan; break;
      case 19: b.forward[2] = nan; break;
      case 20: b.sun[1] = nan; break;
    }
    const auto expected = cs::ReferenceDecide(c, age, a, b, old, now);
    const auto actual = cs::Decide(c, age, a, b, old, now);
    if (actual != expected) {
      std::fprintf(stderr, "trial %u cascade %u expected %d got %d\n", i, c, int(expected), int(actual));
      return 1;
    }
    ++hits[unsigned(actual)];
  }
  for (unsigned n : hits) if (!n) return 1;
  std::printf("%u cascade decisions matched across all %zu reasons\n", trials, hits.size());
}
