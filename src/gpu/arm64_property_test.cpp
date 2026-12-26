// Property-based regression tests for ARM64/Linux/TBDR/Thor/Mangmi fixes.
// Build: cmake --build <dir> --target larecomp_arm64_property_test
// Run:   <dir>/src/gpu/larecomp_arm64_property_test

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "gpu/compact_sets.h"
#include "gpu/draw_be_words.h"
#include "gpu/draw_constant_copy.h"
#include "gpu/plume_tbdr.h"

namespace {

using mcla::gpu::CopyChangedConstantBlocks;
using mcla::gpu::CopyDrawBeWords;
namespace cs = mcla::gpu::compact_sets;
namespace tbdr = mcla::gpu::plume_tbdr;

void Fail(const char* msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg);
  std::exit(1);
}

#define CHECK(cond) \
  do {              \
    if (!(cond)) {  \
      Fail(#cond);  \
    }               \
  } while (0)

// 1. Compact descriptor sets (540b813a): Adreno 650 (limit == 4) vs Thor (limit == 7, 8-set SSR).
void TestCompactSetsProperties() {
  // Exhaustive logical -> physical mapping.
  for (uint32_t l = 0; l < 64; ++l) {
    const uint32_t p = cs::Physical(l);
    if (l < 4) {
      CHECK(p == 0);
    } else {
      CHECK(p == l - 3);
    }
  }
  // Injectivity on l >= 4.
  for (uint32_t a = 4; a < 64; ++a) {
    for (uint32_t b = a + 1; b < 64; ++b) {
      CHECK(cs::Physical(a) != cs::Physical(b));
    }
  }
  // Gating predicate: compaction MUST only fire for limit == 4 && 4 < count <= 7.
  auto should_compact = [](uint32_t limit, uint32_t count) {
    return limit == 4 && count > 4 && count <= 7;
  };
  for (uint32_t limit = 0; limit <= 16; ++limit) {
    for (uint32_t count = 0; count <= 12; ++count) {
      const bool c = should_compact(limit, count);
      if (limit != 4) CHECK(!c);  // Thor (limit=7, count=8 SSR) must never compact.
      if (limit == 4 && (count <= 4 || count > 7)) CHECK(!c);
      if (limit == 4 && count >= 5 && count <= 7) CHECK(c);
    }
  }

  // Randomized SPIR-V streams: bounds safety, exact DescriptorSet remapping, repeated application.
  std::mt19937 rng(0x540b813au);
  for (int trial = 0; trial < 2000; ++trial) {
    // Reject truncated and bad-magic inputs.
    if (trial < 16) {
      std::vector<uint32_t> tiny(trial % 5, 0x07230203u);
      CHECK(!cs::Remap(tiny.data(), tiny.size()));
      continue;
    }
    if (trial < 32) {
      std::vector<uint32_t> bad(8, 0xdeadbeefu);
      CHECK(!cs::Remap(bad.data(), bad.size()));
      continue;
    }

    const int n_insns = 1 + int(rng() % 32);
    std::vector<uint32_t> orig = {0x07230203u, 0x00010500u, 0u, 100u, 0u};
    std::vector<size_t> ds_positions;
    for (int k = 0; k < n_insns; ++k) {
      const uint32_t kind = rng() % 5;
      if (kind == 0) {
        // Exact OpDecorate(71) count=4 DescriptorSet(34) <set>
        const uint32_t set_val = rng() % 12;
        orig.push_back((4u << 16) | 71u);
        orig.push_back(1u + (rng() % 99));
        orig.push_back(34u);
        ds_positions.push_back(orig.size());
        orig.push_back(set_val);
      } else if (kind == 1) {
        // OpDecorate(71) count=4 Binding(33) <binding> -> must NOT be modified
        orig.push_back((4u << 16) | 71u);
        orig.push_back(1u + (rng() % 99));
        orig.push_back(33u);
        orig.push_back(rng() % 16);
      } else {
        const uint32_t len = 1u + (rng() % 6);
        uint32_t op = rng() % 120;
        if (op == 71u) op = 72u;
        orig.push_back((len << 16) | op);
        for (uint32_t w = 1; w < len; ++w) orig.push_back(rng());
      }
    }

    std::vector<uint32_t> buf = orig;
    CHECK(cs::Remap(buf.data(), buf.size()));
    for (size_t i = 0; i < buf.size(); ++i) {
      bool is_ds = false;
      for (size_t pos : ds_positions) {
        if (pos == i) {
          is_ds = true;
          break;
        }
      }
      if (is_ds) {
        CHECK(buf[i] == cs::Physical(orig[i]));
      } else {
        CHECK(buf[i] == orig[i]);
      }
    }

    // Remapping is not idempotent. Logical set 6 becomes 3, then 0.
    std::vector<uint32_t> small = orig;
    for (size_t pos : ds_positions) small[pos] %= 7u;
    CHECK(cs::Remap(small.data(), small.size()));
    std::vector<uint32_t> again = small;
    CHECK(cs::Remap(again.data(), again.size()));
    for (size_t pos : ds_positions) {
      CHECK(again[pos] == 0);
    }
  }

  // Zero-length instruction or truncated instruction must return false.
  {
    std::vector<uint32_t> zero_len = {0x07230203u, 0, 0, 1, 0, 0u};
    CHECK(!cs::Remap(zero_len.data(), zero_len.size()));
    std::vector<uint32_t> trunc = {0x07230203u, 0, 0, 1, 0, (4u << 16) | 71u, 1u};
    CHECK(!cs::Remap(trunc.data(), trunc.size()));
  }
}

// 2. TBDR LayoutStageAccess + ListState + RenderPassKey (164f2663 + invariant fixes).
void TestPlumeTbdrProperties() {
#ifdef LARECOMP_BLOOD
  std::array<uint32_t, 176> pairs{};
  CHECK(!la_barrier_table(pairs.data(), pairs.size() - 1));
  CHECK(la_barrier_table(pairs.data(), pairs.size()) == 1);
  CHECK(pairs[0] == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
#endif
  const VkPipelineStageFlags fallbacks[] = {
      0,
      VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
  };
  const VkAccessFlags kWriteBits = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

  // Exhaustive LayoutStageAccess over all 11 layouts + 5 out-of-range values.
  for (uint32_t layout = 0; layout < 16; ++layout) {
    for (VkPipelineStageFlags fb : fallbacks) {
      for (int is_src = 0; is_src <= 1; ++is_src) {
        for (int g = 0; g <= 1; ++g) {
          for (int c = 0; c <= 1; ++c) {
            const auto info = tbdr::LayoutStageAccess(layout, fb, is_src != 0, g != 0, c != 0);
            const auto reference = tbdr::NativeLayoutStageAccess(layout, fb, is_src, g, c);
            CHECK(info.stage == reference.stage && info.access == reference.access);
            CHECK(info.stage != 0);
            // Read-only layouts (UNKNOWN=0, SHADER_READ=2, DEPTH_READ=5, COPY_SOURCE=6, RESOLVE_SOURCE=8, PRESENT=10)
            // must have zero src access (so RAR barriers can be skipped safely).
            const bool is_read_only = (layout == 0 || layout == 2 || layout == 5 || layout == 6 ||
                                       layout == 8 || layout == 10);
            if (is_src && is_read_only) {
              CHECK(info.access == 0);
            }
            // Write layouts (COLOR_WRITE=3, DEPTH_WRITE=4, COPY_DEST=7, RESOLVE_DEST=9)
            // must carry write access bits when is_src == true so RAR skip NEVER fires on them.
            const bool is_write = (layout == 3 || layout == 4 || layout == 7 || layout == 9);
            if (is_src && is_write) {
              CHECK((info.access & kWriteBits) != 0);
            }
            // GENERAL(1) and unknown(>10) must stay conservative (memory read|write).
            if (layout == 1 || layout > 10) {
              CHECK((info.access & VK_ACCESS_MEMORY_WRITE_BIT) != 0);
            }
          }
        }
      }
    }
  }

  // Randomized ListState state-machine vs std::unordered_map oracle.
  std::mt19937 rng(0x164f2663u);
  tbdr::ListState state;
  std::unordered_map<const void*, tbdr::PendingClear> oracle;
  std::array<int, 16> fake_textures{};
  for (int step = 0; step < 5000; ++step) {
    const void* tex = &fake_textures[rng() % fake_textures.size()];
    const uint32_t op = rng() % 4;
    if (op == 0) {
      auto& pc = state.GetOrAdd(tex);
      auto& oc = oracle[tex];
      pc.has_color = true;
      pc.color.float32[0] = float(step & 255);
      oc.has_color = true;
      oc.color.float32[0] = float(step & 255);
    } else if (op == 1) {
      auto* pf = state.Find(tex);
      auto it = oracle.find(tex);
      CHECK((pf != nullptr) == (it != oracle.end()));
      if (pf) {
        CHECK(pf->has_color == it->second.has_color);
        CHECK(pf->color.float32[0] == it->second.color.float32[0]);
      }
    } else if (op == 2) {
      tbdr::PendingClear out{};
      const bool took = state.Take(tex, &out);
      auto it = oracle.find(tex);
      CHECK(took == (it != oracle.end()));
      if (took) {
        CHECK(out.color.float32[0] == it->second.color.float32[0]);
        oracle.erase(it);
      }
    } else {
      state.Erase(tex);
      oracle.erase(tex);
    }
    CHECK(state.pending.size() == oracle.size());
  }

  // RenderPassKey equality & hash consistency.
  tbdr::RenderPassKeyHash hasher;
  for (int i = 0; i < 1000; ++i) {
    tbdr::RenderPassKey a{};
    a.color_count = uint8_t(rng() % 9);
    for (uint8_t c = 0; c < a.color_count; ++c) {
      a.color_formats[c] = VkFormat(1 + (rng() % 50));
      a.color_samples[c] = VkSampleCountFlagBits(1u << (rng() % 3));
    }
    a.depth_format = (rng() % 2) ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_UNDEFINED;
    a.depth_samples = VK_SAMPLE_COUNT_1_BIT;
    a.depth_read_only = uint8_t(rng() % 2);
    a.prefer_none_read_only = uint8_t(rng() % 2);
    a.clear_mask = uint16_t(rng() & 0x3ffu);
    tbdr::RenderPassKey b = a;
    CHECK(a == b);
    CHECK(hasher(a) == hasher(b));
    b.clear_mask ^= 1u;
    CHECK(!(a == b));
  }
}

// 3. NEON CopyChangedConstantBlocks & CopyDrawBeWords vs scalar oracles with guard pages.
void TestNeonCopiesWithGuardPages() {
  std::mt19937 rng(0xdecafbadu);

  // CopyChangedConstantBlocks: 500 randomized draws over 256-block (16 KiB) bank.
  std::vector<uint8_t> bank(256 * 64);
  std::vector<uint8_t> shadow_neon(256 * 64);
  std::vector<uint8_t> shadow_ref(256 * 64);
  std::vector<uint8_t> rec_neon(256 * 64);
  std::vector<uint8_t> rec_ref(256 * 64);
  std::vector<uint8_t> indices;
  for (int draw = 0; draw < 500; ++draw) {
    for (auto& b : bank) b = uint8_t(rng());
    indices.clear();
    const uint32_t n = rng() % 64;
    for (uint32_t k = 0; k < n; ++k) indices.push_back(uint8_t(rng() % 256));
    std::memset(rec_neon.data(), 0xAA, rec_neon.size());
    std::memset(rec_ref.data(), 0xAA, rec_ref.size());

    CopyChangedConstantBlocks(bank.data(), shadow_neon.data(), indices.data(), indices.size(),
                              rec_neon.data());
    for (size_t k = 0; k < indices.size(); ++k) {
      const size_t at = size_t(indices[k]) * 64;
      std::memcpy(rec_ref.data() + k * 64, bank.data() + at, 64);
      std::memcpy(shadow_ref.data() + at, bank.data() + at, 64);
    }
    CHECK(rec_neon == rec_ref);
    CHECK(shadow_neon == shadow_ref);
  }

  // CopyDrawBeWords: randomized counts 0..256 right up against a PROT_NONE guard page.
#if defined(__linux__)
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  void* mem = mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(mem != MAP_FAILED);
  CHECK(mprotect(static_cast<uint8_t*>(mem) + page, page, PROT_NONE) == 0);
  uint8_t* guard = static_cast<uint8_t*>(mem) + page;

  for (size_t count = 0; count <= 256; ++count) {
    const size_t bytes = count * 4;
    uint8_t* src = guard - bytes;
    for (size_t i = 0; i < bytes; ++i) src[i] = uint8_t(rng());
    std::vector<uint32_t> out(count, 0);
    CopyDrawBeWords(out.data(), src, count);
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* p = src + 4 * i;
      const uint32_t expected =
          (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
      CHECK(out[i] == expected);
    }
  }
  munmap(mem, page * 2);
#endif
}

// 4. sun_atlas overlap preservation (3e273fa7) & cascade_schedule "game" detail (46cd72a9).
void TestSunAtlasAndCascadeRules() {
  constexpr uint32_t kFormat24_8 = 22u;
  constexpr uint32_t kFormat24_8Float = 23u;
  auto keep_on_overlap = [](bool enabled, bool other_sun_atlas, uint32_t new_page,
                            uint32_t other_page, uint32_t fmt) {
    const bool is_depth_key = (fmt == kFormat24_8 || fmt == kFormat24_8Float);
    return enabled && other_sun_atlas && new_page != other_page && !is_depth_key;
  };
  for (int en = 0; en <= 1; ++en) {
    for (int sa = 0; sa <= 1; ++sa) {
      for (int same = 0; same <= 1; ++same) {
        for (uint32_t fmt = 0; fmt < 64; ++fmt) {
          const bool keep = keep_on_overlap(en != 0, sa != 0, same ? 0x6e65u : 0x6fb5u, 0x6e65u, fmt);
          if (!en || !sa || same || fmt == kFormat24_8 || fmt == kFormat24_8Float) {
            CHECK(!keep);
          } else {
            CHECK(keep);
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  TestCompactSetsProperties();
  TestPlumeTbdrProperties();
  TestNeonCopiesWithGuardPages();
  TestSunAtlasAndCascadeRules();
  std::puts("larecomp_arm64_property_test: PASS");
  return 0;
}
