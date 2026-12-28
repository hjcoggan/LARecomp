#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "vpl_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "vpl_rules.h"
#endif

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

namespace rules = mcla::gpu::vpl;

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

  std::mt19937 rng(7347);
  std::uniform_real_distribution<float> value(-2.f, 8.f);
  auto trial = [&](float a, float b, float c, double seconds) {
    const uint32_t index = rng() % 32, receiver = rng() % 8, source = rng() % 8, flags = rng();
    larecomp::gpu::Light light{};
    light.law = static_cast<larecomp::gpu::LightLaw>(rng() % 4);
    light.flags = rng();
    const larecomp::gpu::light_laws::SurfaceBeam surface(flags & 8, int(rng() % 9) - 1);
    rules::Beam beam{};
    rules::PackBeamMeta(beam, surface, light, index, flags & 1, source, flags & 2, flags & 4);
    const auto packed = surface.Pack(light).packed0;
#ifdef LARECOMP_BLOOD
    Check("history", la_vpl_history_weight(seconds), rules::HistoryWeight(seconds));
    Check("ground", la_vpl_ground_distance(a, b, c), rules::GroundDistance(a, b, c));
    Check("step", la_vpl_step_distance(a, index), rules::StepDistance(a, index));
    Check("depth", la_vpl_within_depth_thickness(a, b), rules::WithinDepthThickness(a, b));
    Check("energy", la_vpl_energy(a, b, c), rules::Energy(a, b, c));
    Check("falloff", la_vpl_falloff(a, b), rules::Falloff(a, b));
    Check("receiver", la_vpl_receiver_share(receiver, source, flags & 1),
          rules::ReceiverShare(receiver, source, flags & 1));
    std::array<uint32_t, 4> meta{};
    la_vpl_pack_beam_meta(packed, uint32_t(light.law), index, source, flags, meta.data(), meta.size());
#else
    Check("receiver", rules::ReceiverShare(receiver, source, flags & 1),
          (flags & 1) || (receiver && receiver == source) ? 0.f : receiver ? 0.35f : 1.f);
    const std::array<uint32_t, 4> meta{index, flags & 1, source,
        uint32_t(light.law) | ((flags & 6) << 1) | ((packed >> 16) & 0x70)};
#endif
    if (meta != beam.meta) {
      std::fprintf(stderr, "beam metadata mismatch\n");
      std::exit(1);
    }
  };
  for (float a : edges)
    for (float b : edges)
      for (float c : edges) trial(a, b, c, a);
  std::uniform_real_distribution<double> time(-0.01, 0.26);
  for (int i = 0; i < 60000; ++i) trial(value(rng), value(rng), value(rng), time(rng));
  std::puts("VPL passed 60000 random and 4096 edge trials");
}
