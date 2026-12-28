// Keep the C++ oracle aligned with Blood's separate multiply and add.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "gi_cabin_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "gi_cabin_rules.h"
#endif

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

namespace rules = mcla::gpu::gi_cabin;

static void Check(const char* name, float got, float expected) {
  if (std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(expected) ||
      (std::isnan(got) && std::isnan(expected))) return;
  std::fprintf(stderr, "%s got %a expected %a\n", name, got, expected);
  std::exit(1);
}

int main() {
  constexpr float edges[] = {NAN, INFINITY, -INFINITY, 0.f, -0.f, 1.f, -1.f, 0.001f, 0.04f, 0.05f,
                             0.14f, 0.25f, 0.55f, 0.75f, std::numeric_limits<float>::denorm_min(),
                             std::numeric_limits<float>::max()};

  std::mt19937 rng(8019);
  std::uniform_real_distribution<float> value(-0.2f, 1.2f);
  auto trial = [&](float a, float b, float c, bool edge) {
    const uint32_t flags = rng(), cls = rng(), slot = rng() % 100000;
    const float eye[] = {0.5f, a, 0.5f};
    const double lo[] = {0, 0, 0}, hi[] = {1, edge ? double(b) : 1.00000001, 1};
    const float pos[] = {b, value(rng), value(rng)};
    const auto expected = rules::MakeRows(flags & 1, eye, flags & 2, lo, hi, c);
#ifdef LARECOMP_BLOOD
    Check("saturate", la_gicabin_saturate(a), rules::Saturate(a));
    Check("smooth", la_gicabin_smooth_step(a, b, c), rules::SmoothStep(a, b, c));
    Check("interior", la_gicabin_interior_weight(eye, 3, lo, 3, hi, 3), rules::InteriorWeight(eye, lo, hi));
    Check("share", la_gicabin_cabin_share(a, c), rules::CabinShare(a, c));
    rules::Rows rows;
    rows.fill(-1.f);
    la_gicabin_off_rows(rows.data(), rows.size());
    for (int i = 0; i < 8; ++i) Check("off", rows[i], rules::OffRows()[i]);
    la_gicabin_make_rows(flags, eye, 3, lo, 3, hi, 3, c, rows.data(), rows.size());
    for (int i = 0; i < 8; ++i) Check("rows", rows[i], expected[i]);
    rows = {0, 0, 0, a, 1, edge ? b : 1.f, 1, c};
    Check("edge", la_gicabin_edge_weight(pos, 3, rows.data(), 3, rows.data() + 4, 3, c),
          rules::EdgeWeight(pos, rows.data(), rows.data() + 4, c));
    Check("surface", la_gicabin_is_cabin_surface(cls, flags), rules::IsCabinSurface(cls, flags));
    Check("term", la_gicabin_term(rows.data(), 8, pos, 3), rules::Term(rows, pos));
    Check("pixel", la_gicabin_share_for(rows.data(), 8, pos, 3, cls, flags), rules::ShareFor(rows, pos, cls, flags));
    const auto packed = la_gicabin_pack_material_slot(flags, slot);
#else
    Check("pixel", rules::ShareFor(expected, pos, cls, flags),
          rules::IsCabinSurface(cls, flags) ? rules::Term(expected, pos) : 1.f);
    const auto packed = (flags & 65535u) | (std::min(slot, 65535u) << 16);
#endif
    if (packed != rules::PackMaterialSlot(flags, slot)) {
      std::fprintf(stderr, "material slot mismatch\n");
      std::exit(1);
    }
  };
  for (float a : edges)
    for (float b : edges)
      for (float c : edges) trial(a, b, c, true);
  for (int i = 0; i < 60000; ++i) trial(value(rng), value(rng), value(rng), false);
  std::puts("GI cabin passed 60000 random and 4096 edge trials");
}
