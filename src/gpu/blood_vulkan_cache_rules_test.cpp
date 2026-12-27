// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "vulkan_pipeline_cache_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "vulkan_pipeline_cache_rules.h"
#endif

#include <cstdio>
#include <random>

namespace cache = mcla::gpu::vulkan_pipeline_cache;

static bool CheckRules(uint64_t size, bool lost, uint64_t created, uint64_t saved) {
#ifdef LARECOMP_BLOOD
  const bool valid = la_vkcache_valid_size(size);
  const bool save = la_vkcache_should_save(lost, created, saved);
  const bool warm = la_vkcache_warm(size);
#else
  const bool valid = size >= 32 && size <= 134217728;
  const bool save = !lost && created > saved;
  const bool warm = size > 32;
#endif
  if (valid == cache::ValidSize(size) && save == cache::ShouldSave(lost, created, saved) &&
      warm == cache::Warm(size)) return true;
  std::fprintf(stderr, "size=%llu lost=%d created=%llu saved=%llu\n",
               static_cast<unsigned long long>(size), lost, static_cast<unsigned long long>(created),
               static_cast<unsigned long long>(saved));
  return false;
}

static bool CheckHeader(std::span<const uint8_t> hdr) {
  const auto expected = cache::ReadIdentity(hdr);
  uint32_t vendor = 7, device = 9;
#ifdef LARECOMP_BLOOD
  const bool ok = la_vkcache_parse_header_ok(hdr.data(), hdr.size(), &vendor, &device);
#else
  constexpr uint8_t prefix[] = {32, 0, 0, 0, 1, 0, 0, 0};
  const bool ok = hdr.size() >= 32 && std::ranges::equal(hdr.first(8), prefix);
  if (ok) {
    vendor = device = 0;
    for (int i = 3; i >= 0; --i) {
      vendor = (vendor << 8) | hdr[8 + i];
      device = (device << 8) | hdr[12 + i];
    }
  }
#endif
  if (ok == expected.has_value() && vendor == (expected ? expected->vendor_id : 7) &&
      device == (expected ? expected->device_id : 9)) return true;
  std::fprintf(stderr, "header size=%zu ok=%d vendor=%x device=%x\n", hdr.size(), ok, vendor, device);
  return false;
}

int main() {
  constexpr uint64_t edges[] = {0, 1, 31, 32, 33, cache::kMaxBytes - 1, cache::kMaxBytes,
                                cache::kMaxBytes + 1, UINT32_MAX, 1ull << 32, 1ull << 63, UINT64_MAX};
  for (uint64_t created : edges) {
    for (uint64_t saved : edges) {
      for (bool lost : {false, true}) {
        if (!CheckRules(created, lost, created, saved)) return 1;
      }
    }
  }
  std::array<uint8_t, 64> hdr{32, 0, 0, 0, 1};
  for (size_t len = 0; len <= hdr.size(); ++len) {
    if (!CheckHeader(std::span(hdr).first(len))) return 1;
  }
  for (size_t i = 0; i < 8; ++i) {
    hdr[i] ^= 128;
    if (!CheckHeader(hdr)) return 1;
    hdr[i] ^= 128;
  }
  std::mt19937_64 rng(0x564B);
  for (int i = 0; i < 50000; ++i) {
    const uint64_t size = i % 2 ? rng() : rng() % (2 * cache::kMaxBytes);
    const uint64_t created = rng(), saved = rng();
    const bool lost = rng() & 1;
    for (auto& byte : hdr) byte = uint8_t(rng());
    if (i % 3) {
      std::fill_n(hdr.begin(), 8, 0);
      hdr[0] = 32;
      hdr[4] = 1;
    }
    if (!CheckRules(size, lost, created, saved) || !CheckHeader(std::span(hdr).first(rng() % 65))) {
      std::fprintf(stderr, "random case=%d\n", i);
      return 1;
    }
  }
  std::printf("vulkan cache: edges and 50000 randomized cases passed\n");
}
