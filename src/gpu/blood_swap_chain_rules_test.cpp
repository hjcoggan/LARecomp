// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "swap_chain_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "swap_chain_rules.h"
#endif

#include <cstdio>
#include <random>

namespace gpu = mcla::gpu;

static bool CheckRebuild(const gpu::SwapChainState& cur, const gpu::SwapChainState& req, bool recovery) {
#ifdef LARECOMP_BLOOD
  const bool rebuild = la_swap_chain_should_rebuild(
      cur.width, cur.height, cur.format, cur.color_space, cur.buffer_count, cur.present_mode, cur.flags,
      req.width, req.height, req.format, req.color_space, req.buffer_count, req.present_mode, req.flags, recovery);
#else
  const bool rebuild = recovery || cur.width != req.width || cur.height != req.height ||
                       cur.format != req.format || cur.color_space != req.color_space ||
                       cur.buffer_count != req.buffer_count || cur.present_mode != req.present_mode ||
                       cur.flags != req.flags;
#endif
  return rebuild == gpu::ShouldRebuildSwapChain(cur, req, recovery);
}

int main() {
  for (uint32_t flags = 0; flags < 8; ++flags) {
#ifdef LARECOMP_BLOOD
    const bool unusable = la_swap_chain_unusable(flags);
#else
    const bool unusable = flags == 3 || flags == 5 || flags == 7;
#endif
    if (unusable != gpu::SwapChainUnusable(flags & 1, flags & 2, flags & 4)) {
      std::fprintf(stderr, "unusable flags=%x\n", flags);
      return 1;
    }
  }
  for (uint32_t flags = 0; flags < 4; ++flags) {
#ifdef LARECOMP_BLOOD
    const bool boundary = la_swap_chain_starts_boundary_at_present(flags);
#else
    const bool boundary = flags == 2;
#endif
    if (boundary != gpu::StartsSwapChainBoundaryAtPresent(flags & 1, flags & 2)) {
      std::fprintf(stderr, "boundary flags=%x\n", flags);
      return 1;
    }
  }
  std::mt19937 rng(0x53434142);
  const auto next = [&]() { return uint32_t(rng()); };
  const auto state = [&]() {
    return gpu::SwapChainState{next(), next(), next(), next(), next(), next(), next()};
  };
  // Include equal states and isolate each field so earlier differences cannot mask omissions.
  for (uint32_t i = 0; i < 50000; ++i) {
    const auto cur = state();
    auto req = cur;
    switch (i % 9) {
      case 0: break;
      case 1: req.width ^= 1u << 31; break;
      case 2: req.height ^= 1u << 31; break;
      case 3: req.format ^= 1u << 31; break;
      case 4: req.color_space ^= 1u << 31; break;
      case 5: req.buffer_count ^= 1u << 31; break;
      case 6: req.present_mode ^= 1u << 31; break;
      case 7: req.flags ^= 1u << 31; break;
      default: req = state(); break;
    }
    if (!CheckRebuild(cur, req, false) || !CheckRebuild(cur, req, true)) {
      std::fprintf(stderr, "rebuild pair=%u\n", i);
      return 1;
    }
  }
  std::printf("swap chain: 8 usability, 4 boundary and 50000 state pairs with both recovery values passed\n");
}
