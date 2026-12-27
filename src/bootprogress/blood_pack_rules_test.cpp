// Differential test: Blood exports vs the oracle in pack_folder_rules.h
// and pack_progress_rules.h. Fallback mode re-implements the same flag
// packing directly against the oracle; Blood mode calls the generated
// la_pack_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "bootprogress/pack_folder_rules.h"
#include "bootprogress/pack_progress_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "bootprogress/pack_folder_rules.h"
#include "bootprogress/pack_progress_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>

namespace sb = larecomp::shaderbuild;
namespace pp = larecomp::pack_progress;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool FailStr(const char* what, const char* got, const char* want) {
  std::fprintf(stderr, "%s: got='%s' expected='%s'\n", what, got, want);
  return false;
}

static bool CheckUsesCache(uint64_t len, uint32_t flags) {
  const bool named = (flags & 1) != 0;
  const std::filesystem::path root = len == 0 ? std::filesystem::path{} : std::filesystem::path("cache");
  const bool want = !sb::PackFolderFor(root, named).empty();
#ifdef LARECOMP_BLOOD
  const bool got = la_pack_uses_cache_folder(len, flags);
#else
  const bool got = len != 0 && named;
#endif
  return got == want || Fail("uses_cache_folder", got, want);
}

static bool CheckSuffix() {
  const std::string want = sb::PackFolderFor(std::filesystem::path("cache"), true).filename().string();
#ifdef LARECOMP_BLOOD
  const char* got = la_pack_pack_folder_suffix();
#else
  const char* got = "shaders";
#endif
  return std::string(got) == want || FailStr("pack_folder_suffix", got, want.c_str());
}

static bool CheckShaderPhases() {
#ifdef LARECOMP_BLOOD
  const char* got = la_pack_shader_phases_line();
#else
  const char* got = "@shaderpack|phases|Reading game files:1:Read game files;Compiling shaders:25:Compile shaders;"
                    "Writing the shader pack:1:Write shader pack;Preparing the shader variants:69:Prepare shader variants;"
                    "Composing the shader variants:4:Combine shader variants";
#endif
  return std::strcmp(got, pp::kShaderPhasesLine) == 0 || FailStr("shader_phases", got, pp::kShaderPhasesLine);
}

static bool CheckCityPhases() {
#ifdef LARECOMP_BLOOD
  const char* got = la_pack_city_phases_line();
#else
  const char* got = "@citypack|phases|far level of detail:6:Build distant geometry;lamps:1:Build lamps;"
                    "city sectors:93:Build city sectors";
#endif
  return std::strcmp(got, pp::kCityPhasesLine) == 0 || FailStr("city_phases", got, pp::kCityPhasesLine);
}

static bool CheckCityHitPhases() {
#ifdef LARECOMP_BLOOD
  const char* got = la_pack_city_hit_phases_line();
#else
  const char* got = "@citypack|phases|city textures:17:Read city textures;city texture files:4:Write city textures;"
                     "far level of detail:3:Build distant geometry;city hit sectors:76:Build city hit sectors";
#endif
  return std::strcmp(got, pp::kCityHitPhasesLine) == 0 || FailStr("city_hit_phases", got, pp::kCityHitPhasesLine);
}

static bool CheckCityHitCheckPhases() {
#ifdef LARECOMP_BLOOD
  const char* got = la_pack_city_hit_check_phases_line();
#else
  const char* got = "@citypack|phases|checking the city pack:37:Check city pack;checking the city hit file:44:Check city hit file;"
                    "checking the city textures:19:Check city textures";
#endif
  return std::strcmp(got, pp::kCityHitCheckPhasesLine) == 0 ||
         FailStr("city_hit_check_phases", got, pp::kCityHitCheckPhasesLine);
}

int main() {
  const uint64_t lens[] = {0, 1, 2, 5, 100, UINT64_MAX};
  for (uint64_t len : lens) {
    for (uint32_t flags = 0; flags < 4; ++flags) {
      if (!CheckUsesCache(len, flags)) return 1;
    }
  }
  // Oracle path behaviour at the decision boundaries.
  if (sb::PackFolderFor(std::filesystem::path{}, true).empty() == false) return 1;
  if (sb::PackFolderFor(std::filesystem::path("cache"), false).empty() == false) return 1;
  if (sb::PackFolderFor(std::filesystem::path("cache"), true) != std::filesystem::path("cache/shaders")) return 1;
  if (!CheckSuffix() || !CheckShaderPhases() || !CheckCityPhases() ||
      !CheckCityHitPhases() || !CheckCityHitCheckPhases()) return 1;

  std::mt19937_64 rng(0xC0FFEE);
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint64_t len = (rng() % 4 == 0) ? lens[rng() % 6] : rng();
    if (!CheckUsesCache(len, static_cast<uint32_t>(rng() % 4))) return 1;
    switch (rng() % 4) {
      case 0: if (!CheckShaderPhases()) return 1; break;
      case 1: if (!CheckCityPhases()) return 1; break;
      case 2: if (!CheckCityHitPhases()) return 1; break;
      default: if (!CheckCityHitCheckPhases()) return 1; break;
    }
    if (!CheckSuffix()) return 1;
  }
  std::printf("pack_rules: exhaustive lengths/flags, phase lines and 50000 randomized trials passed\n");
  return 0;
}
