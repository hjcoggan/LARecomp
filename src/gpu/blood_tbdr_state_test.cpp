#include "plume_tbdr.h"

#include <cstdio>
#include <random>

using namespace mcla::gpu::plume_tbdr;

static bool Same(const PendingClear& a, const PendingClear& b) {
  return a.fb == b.fb && a.width == b.width && a.height == b.height &&
         a.has_color == b.has_color && a.has_depth == b.has_depth &&
         a.has_stencil == b.has_stencil && a.depth == b.depth && a.stencil == b.stencil &&
         std::memcmp(&a.color, &b.color, sizeof(a.color)) == 0;
}

#define CHECK(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "step %u failed: %s\n", step, #expr); return 1; \
} } while (false)

int main() {
  ListState state;
  std::unordered_map<const void*, PendingClear> oracle;
  std::mt19937 rng(0x740);
  int keys[32]{};
  for (unsigned step = 0; step < 50000; ++step) {
    const unsigned index = rng() % 32;
    const void* key = index ? &keys[index] : nullptr;
    const auto it = oracle.find(key);
    const bool found = it != oracle.end();
    switch (rng() % 4) {
      case 0: {
        const auto* clear = state.Find(key);
        CHECK((clear != nullptr) == found);
        if (found) CHECK(Same(*clear, it->second));
        break;
      }
      case 1: {
        auto& clear = state.GetOrAdd(key);
        CHECK(Same(clear, oracle[key]));
        clear.fb = &keys[rng() % 32];
        clear.width = rng();
        clear.height = rng();
        clear.has_color = rng() & 1;
        clear.has_depth = rng() & 1;
        clear.has_stencil = rng() & 1;
        for (auto& component : clear.color.uint32) component = rng();
        clear.depth = float(rng() % 256) / 256;
        clear.stencil = rng();
        oracle[key] = clear;
        break;
      }
      case 2: {
        PendingClear out{};
        out.width = 123;
        const auto before = out;
        CHECK(state.Take(key, &out) == found);
        CHECK(Same(out, found ? it->second : before));
        oracle.erase(key);
        break;
      }
      case 3:
        state.Erase(key);
        oracle.erase(key);
        break;
    }
    CHECK(state.pending.size() == oracle.size());
    for (const auto& [tex, expected] : oracle) {
      const auto* actual = state.Find(tex);
      CHECK(actual && Same(*actual, expected));
    }
  }
  std::puts("TBDR ListState: 50000 operations passed");
}
