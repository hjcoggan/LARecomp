// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "aniso_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "aniso_rules.h"
#endif

#include <bit>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <random>

namespace aniso = mcla::gpu::aniso;
using Float = std::numeric_limits<float>;

constexpr uint64_t kPost[] = {
    0xF43F1D5258D0F6EFull, 0x2B02DF417CD9A6C5ull, 0x3CEC0BB4CCD2BBBEull, 0xDBC24CB4570716CEull,
    0x6E8A8DC8F30D9F3Cull, 0x58CFC48EC906D6E7ull, 0xC59DD1CDC115B6A8ull, 0xBF2ABD24C5329903ull,
    0x80ED62377E87264Aull, 0x45966E8850FF24B3ull};

static bool Check(uint64_t ps, uint32_t mask, uint32_t flags, int32_t setting, bool eligible,
                  uint32_t level, int32_t guest, int32_t extra, float limit, float key_input) {
#ifdef LARECOMP_BLOOD
  const bool post = la_aniso_is_post_ps(ps);
  const uint32_t fetch = la_aniso_surface_fetch_mask(mask, flags);
  const uint32_t effective = la_aniso_effective(setting, eligible, level);
  const uint32_t maximum = la_aniso_max_anisotropy(level);
  const int32_t units = la_aniso_lod_bias_units(guest, extra);
  const float bias = la_aniso_effective_lod_bias(units, limit);
  const uint32_t key = la_aniso_lod_bias_key(key_input);
#else
  const bool post = std::find(std::begin(kPost), std::end(kPost), ps) != std::end(kPost);
  const uint32_t fetch = (flags & 7) == 1 ? mask : 0;
  const uint32_t effective = !eligible || setting < 0 ? level : uint32_t(setting);
  const uint32_t maximum = 1u << (std::max(level, 1u) - 1);
  const int32_t units = guest + std::min(127, std::max(-128, extra));
  const float value = float(units) / 32.0f;
  const float bias = value > limit ? limit : value < -limit ? -limit : value;
  const uint32_t key = std::bit_cast<uint32_t>(key_input);
#endif
  const int32_t expected_units = aniso::LodBiasUnits(guest, extra);
  const float expected_bias = aniso::EffectiveLodBias(expected_units, limit);
  if (post == aniso::IsPostPixelShader(ps) &&
      fetch == aniso::SurfaceFetchMask(mask, flags & 1, flags & 2, flags & 4) &&
      effective == aniso::Effective(setting, eligible, level) && maximum == aniso::MaxAnisotropy(level) &&
      units == expected_units && aniso::LodBiasKey(bias) == aniso::LodBiasKey(expected_bias) &&
      key == aniso::LodBiasKey(key_input)) return true;
  std::fprintf(stderr, "ps=%llx mask=%x flags=%x setting=%d eligible=%d level=%u guest=%d extra=%d "
                       "limit=%a bias=%a/%a key=%x/%x\n",
               static_cast<unsigned long long>(ps), mask, flags, setting, eligible, level, guest, extra,
               limit, bias, expected_bias, key, aniso::LodBiasKey(key_input));
  return false;
}

int main() {
  constexpr float limits[] = {0.0f, -0.0f, Float::denorm_min(), 0.03125f, 1.01f, 16.0f, Float::infinity()};
  constexpr int32_t extras[] = {INT32_MIN, -129, -128, -1, 0, 1, 127, 128, INT32_MAX};
  int cases = 0;
  for (uint64_t ps : kPost) {
    for (uint32_t flags = 0; flags < 8; ++flags) {
      for (int32_t extra : extras) {
        for (float limit : limits) {
          if (!Check(ps, UINT32_MAX, flags, int32_t(flags) - 1, true, flags, 0, extra, limit, -0.0f) ||
              !Check(ps ^ 1, 1, flags, INT32_MAX, false, 32, -1, extra, limit, Float::quiet_NaN())) return 1;
          cases += 2;
        }
      }
    }
  }
  std::mt19937 rng(0x2464);
  auto random_float = [&] { return std::bit_cast<float>(uint32_t(rng())); };
  for (int i = 0; i < 50000; ++i) {
    const uint64_t ps = uint64_t(rng()) << 32 | rng();
    const float limit = std::fabs(random_float());
    // Leave headroom for the signed scene bias and keep the oracle's shift defined.
    const int32_t guest = int32_t(rng()) / 2;
    const int32_t extra = i % 2 ? int32_t(rng()) : int32_t(rng() % 257) - 128;
    if (!Check(ps, rng(), rng(), int32_t(rng()), rng() % 2, rng() % 33, guest, extra,
               std::isnan(limit) ? 1.0f : limit, random_float())) return 1;
  }
  std::printf("aniso: %d edge cases and 50000 random cases passed\n", cases);
}
