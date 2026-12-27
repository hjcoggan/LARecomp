// Keep the C++ oracle's multiply and add separately rounded, as in Blood.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "env_fallback_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "env_fallback_rules.h"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace env = mcla::gpu::env_fallback;
using Float = std::numeric_limits<float>;

static bool SameF(float actual, float expected) {
  return std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected) ||
         (std::isnan(actual) && std::isnan(expected));
}

// Blood's exp2 is an approximation (1-2 ulps normally, more in the
// subnormal range): allow a small relative error there, while the fallback
// oracle (std::exp2 on both sides) must match bitwise.
static bool RelClose(float actual, float expected) {
  if (SameF(actual, expected)) return true;
  if (!std::isfinite(actual) || !std::isfinite(expected)) return false;
  if (expected == 0.0f) return std::fabs(actual) <= 1e-30f;
  return std::fabs(actual - expected) <= std::fabs(expected) * 1e-6f;
}

static bool CheckPackMapWord(uint32_t slot, uint32_t hemisphere_size) {
#ifdef LARECOMP_BLOOD
  const uint32_t actual = la_env_pack_map_word(slot, hemisphere_size);
#else
  const uint32_t actual = slot > 0xffffu || hemisphere_size == 0 || hemisphere_size > 0xffffu
                             ? 0u
                             : (hemisphere_size << 16) | slot;
#endif
  const uint32_t expected = env::PackMapWord(slot, hemisphere_size);
  if (actual == expected) return true;
  std::fprintf(stderr, "pack_map_word slot=%u hemisphere_size=%u actual=%u expected=%u\n",
               slot, hemisphere_size, actual, expected);
  return false;
}

static bool CheckLevelMatches(uint64_t written, uint64_t level_write, bool complete) {
#ifdef LARECOMP_BLOOD
  const bool actual = la_env_level_matches(written, level_write, complete);
#else
  const bool actual = written != 0 && level_write == written && complete;
#endif
  const bool expected = env::LevelMatches(written, level_write, complete);
  if (actual == expected) return true;
  std::fprintf(stderr, "level_matches written=%llu level_write=%llu complete=%d actual=%d expected=%d\n",
               static_cast<unsigned long long>(written), static_cast<unsigned long long>(level_write),
               int(complete), int(actual), int(expected));
  return false;
}

static bool CheckMip(float perceptual_roughness) {
#ifdef LARECOMP_BLOOD
  const float actual = la_env_mip(perceptual_roughness);
#else
  const float actual = std::clamp(perceptual_roughness, 0.0f, 1.0f) * 3.0f;
#endif
  const float expected = env::Mip(perceptual_roughness);
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "mip roughness=%a actual=%a expected=%a\n", perceptual_roughness, actual, expected);
  return false;
}

static bool CheckSmooth(float lo, float hi, float value) {
#ifdef LARECOMP_BLOOD
  const float actual = la_env_smooth(lo, hi, value);
#else
  const float t = std::clamp((value - lo) / (hi - lo), 0.0f, 1.0f);
  const float actual = t * t * (3.0f - 2.0f * t);
#endif
  const float expected = env::Smooth(lo, hi, value);
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "smooth lo=%a hi=%a value=%a actual=%a expected=%a\n", lo, hi, value, actual, expected);
  return false;
}

static bool CheckDot3(float ax, float ay, float az, float bx, float by, float bz) {
#ifdef LARECOMP_BLOOD
  const float actual = la_env_dot3(ax, ay, az, bx, by, bz);
#else
  const float actual = ax * bx + ay * by + az * bz;
#endif
  const float expected = env::Dot({ax, ay, az}, {bx, by, bz});
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "dot3 a=%a,%a,%a b=%a,%a,%a actual=%a expected=%a\n",
               ax, ay, az, bx, by, bz, actual, expected);
  return false;
}

static bool CheckRimInset(float mip, float hemisphere_size) {
#ifdef LARECOMP_BLOOD
  const float actual = la_env_rim_inset(mip, hemisphere_size);
#else
  const float actual = 4.0f * std::exp2(mip) / hemisphere_size;
#endif
  const float expected = env::RimInset(mip, hemisphere_size);
#ifdef LARECOMP_BLOOD
  if (RelClose(actual, expected)) return true;
#else
  if (SameF(actual, expected)) return true;
#endif
  std::fprintf(stderr, "rim_inset mip=%a hemisphere_size=%a actual=%a expected=%a\n",
               mip, hemisphere_size, actual, expected);
  return false;
}

static bool CheckRightWeight(float z, float inset) {
#ifdef LARECOMP_BLOOD
  const float actual = la_env_right_weight(z, inset);
#else
  const float t = std::clamp((z - (-inset)) / (inset - (-inset)), 0.0f, 1.0f);
  const float actual = t * t * (3.0f - 2.0f * t);
#endif
  const float expected = env::RightWeight(z, inset);
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "right_weight z=%a inset=%a actual=%a expected=%a\n", z, inset, actual, expected);
  return false;
}

static bool CheckDirection(env::Vec3 probe, env::Vec3 ray, bool ground_receiver) {
  env::Vec3 actual{};
#ifdef LARECOMP_BLOOD
  float ox = 0.0f, oy = 0.0f, oz = 0.0f;
  la_env_direction(probe.x, probe.y, probe.z, ray.x, ray.y, ray.z, ground_receiver, &ox, &oy, &oz);
  actual = {ox, oy, oz};
#else
  const auto smooth = [](float lo, float hi, float value) {
    const float t = std::clamp((value - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };
  const auto dot = [](env::Vec3 a, env::Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
  if (!ground_receiver || ray.y >= 0.35f) {
    actual = ray;
  } else {
    const env::Vec3 q{probe.x / 40.0f, probe.y / 40.0f, probe.z / 40.0f};
    const float d2 = dot(q, q);
    if (!(d2 < 1.0f)) {
      actual = ray;
    } else {
      const float b = dot(q, ray);
      const float exit = std::sqrt(b * b + (1.0f - d2)) - b;
      const float weight = (1.0f - smooth(0.5625f, 1.0f, d2)) * (1.0f - smooth(0.0f, 0.35f, ray.y));
      const float along = 1.0f + weight * (exit - 1.0f);
      const env::Vec3 corrected{q.x * weight + ray.x * along, q.y * weight + ray.y * along,
                                q.z * weight + ray.z * along};
      const float length = std::sqrt(dot(corrected, corrected));
      actual = {corrected.x / length, corrected.y / length, corrected.z / length};
    }
  }
#endif
  const env::Vec3 expected = env::Direction(probe, ray, ground_receiver);
  if (SameF(actual.x, expected.x) && SameF(actual.y, expected.y) && SameF(actual.z, expected.z)) return true;
  std::fprintf(stderr,
               "direction probe=%a,%a,%a ray=%a,%a,%a ground=%d actual=%a,%a,%a expected=%a,%a,%a\n",
               probe.x, probe.y, probe.z, ray.x, ray.y, ray.z, int(ground_receiver), actual.x, actual.y,
               actual.z, expected.x, expected.y, expected.z);
  return false;
}

int main() {
  const float fpool[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 0.35f, 0.5625f, 0.75f, 40.0f, -40.0f,
                        2.0f, -2.0f, Float::denorm_min(), -Float::denorm_min(), Float::min(),
                        Float::max(), -Float::max(), Float::infinity(), -Float::infinity(),
                        Float::quiet_NaN()};
  const uint32_t upool[] = {0, 1, 2, 0xfffe, 0xffff, 0x10000, 0x10001, UINT32_MAX};
  int cases = 0;

  for (uint32_t slot : upool) {
    for (uint32_t size : upool) {
      if (!CheckPackMapWord(slot, size)) return 1;
      ++cases;
    }
  }
  const uint64_t uvalues[] = {0, 1, 2, std::numeric_limits<uint64_t>::max()};
  for (uint64_t written : uvalues) {
    for (uint64_t level_write : uvalues) {
      for (bool complete : {false, true}) {
        if (!CheckLevelMatches(written, level_write, complete)) return 1;
        ++cases;
      }
    }
  }
  for (float value : fpool) {
    if (!CheckMip(value)) return 1;
    ++cases;
  }
  for (float lo : fpool) {
    for (float hi : fpool) {
      for (float value : fpool) {
        if (!CheckSmooth(lo, hi, value)) return 1;
        ++cases;
      }
    }
  }
  for (float ax : fpool) {
    for (float ay : fpool) {
      for (float az : fpool) {
        if (!CheckDot3(ax, ay, az, 1.0f, 2.0f, 3.0f) || !CheckDot3(ax, ay, az, ax, ay, az)) return 1;
        cases += 2;
      }
    }
  }
  for (float mip : fpool) {
    for (float size : fpool) {
      if (!CheckRimInset(mip, size)) return 1;
      ++cases;
    }
  }
  for (float z : fpool) {
    for (float inset : fpool) {
      if (!CheckRightWeight(z, inset)) return 1;
      ++cases;
    }
  }
  // Direction: radius / sky-fade boundaries, zero and max slot hemispheres via inset.
  const float ppool[] = {-40.0f, -20.0f, 0.0f, 20.0f, 39.0f, 40.0f, 41.0f, Float::denorm_min(),
                         Float::infinity(), Float::quiet_NaN()};
  const env::Vec3 rays[] = {{0, 0, 1}, {0, 0.35f, 1}, {0, 0.349f, 1}, {1, 0, 0}, {0, -1, 0},
                           {0, 0.35f, 0}, {1, 1, 1}};
  for (float px : ppool) {
    for (float py : ppool) {
      for (float pz : ppool) {
        for (const env::Vec3& ray : rays) {
          for (bool ground : {false, true}) {
            if (!CheckDirection({px, py, pz}, ray, ground)) return 1;
            ++cases;
          }
        }
      }
    }
  }
  for (float inset : {0.0f, -0.0f, 0.25f, 1.0f, Float::quiet_NaN()}) {
    for (float z : {-1.0f, 0.0f, 1.0f, Float::quiet_NaN()}) {
      if (!CheckRightWeight(z, inset)) return 1;
      ++cases;
    }
  }

  std::mt19937 rng(0xE17F);
  const auto raw_f = [&] { return std::bit_cast<float>(uint32_t(rng())); };
  const auto pick_f = [&] { return rng() % 3 == 0 ? raw_f() : fpool[rng() % 20]; };
  for (uint32_t i = 0; i < 50000; ++i) {
    if (!CheckPackMapWord(rng() % 4 == 0 ? upool[rng() % 8] : rng(), rng() % 4 == 0 ? upool[rng() % 8] : rng()))
      return 1;
    if (!CheckLevelMatches(rng() % 4 == 0 ? rng() % 3 : rng(), rng() % 4 == 0 ? rng() % 3 : rng(),
                           rng() & 1))
      return 1;
    if (!CheckMip(pick_f())) return 1;
    if (!CheckSmooth(pick_f(), pick_f(), pick_f())) return 1;
    if (!CheckDot3(pick_f(), pick_f(), pick_f(), pick_f(), pick_f(), pick_f())) return 1;
    if (!CheckRimInset(pick_f(), pick_f())) return 1;
    if (!CheckRightWeight(pick_f(), pick_f())) return 1;
    // Structured probes/rays so the proxy-radius and sky-fade branches are hit.
    const env::Vec3 probe = rng() % 2 ? env::Vec3{pick_f(), pick_f(), pick_f()}
                                     : env::Vec3{ppool[rng() % 10], ppool[rng() % 10], ppool[rng() % 10]};
    const env::Vec3 ray = rng() % 2 ? rays[rng() % 7] : env::Vec3{pick_f(), pick_f(), pick_f()};
    if (!CheckDirection(probe, ray, rng() & 1)) return 1;
  }
  std::printf("env fallback: %d edge cases and 50000 randomized trials passed\n", cases);
  return 0;
}
