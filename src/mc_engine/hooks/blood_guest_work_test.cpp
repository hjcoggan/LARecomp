// Differential test: Blood exports vs the oracle in guest_work_rules.h.
// ZoneLookup stores State* pointers; the Blood port represents a slot as a
// u64 (0xffffffffffffffff = empty, otherwise the canonical address).
// MirrorCarLookup is generic over CarState; the Blood port takes the
// extracted `item` values as a u32 slice. Fallback mode re-implements
// the same logic directly; Blood mode calls the generated la_gwork_*.
// Skipped: ZoneLookup::At(address) (identity), the std::map state store,
// and Reset's map clear (only the slot array is ported).
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "guest_work_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "guest_work_rules.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>

namespace gw = mc::guest_work;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool CheckU(const char* what, uint64_t got, uint64_t want) {
  return got == want || Fail(what, got, want);
}

static bool CheckB(const char* what, bool got, bool want) {
  return got == want || Fail(what, got ? 1 : 0, want ? 1 : 0);
}

constexpr uint64_t kEmptySlot = 0xffffffffffffffffull;

// ZoneLookup<uint32_t, 4>: the oracle returns a State& into its map, so
// the ported decision is pointer identity: indexed lookups must return
// the state stored on first use, unindexed lookups return the address's
// own state. `slots` mirrors the oracle's slot array (empty = kEmptySlot).
static bool CheckZoneResolve(uint32_t address, uint32_t index, uint32_t flags,
                             std::array<uint64_t, 4>& slots,
                             gw::ZoneLookup<uint32_t, 4>& oracle) {
  const bool indexed = (flags & 1) != 0;
  const uint64_t before = index < slots.size() ? slots[index] : kEmptySlot;
  const uint32_t want = (indexed && before != kEmptySlot) ? static_cast<uint32_t>(before) : address;
  // Out-of-range indexes are undefined in the header; only the guard is
  // checked there.
  const uint32_t* p = nullptr;
  if (index < slots.size()) p = &oracle.At(address, index, indexed);
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_gwork_zone_resolve(address, index, flags, slots.data(), slots.size());
#else
  uint32_t got = address;
  if (indexed && index < slots.size()) {
    if (slots[index] != kEmptySlot) {
      got = static_cast<uint32_t>(slots[index]);
    } else {
      slots[index] = address;
    }
  }
#endif
  if (!CheckU("zone_resolve", got, want)) return false;
  if (indexed && index < slots.size() && slots[index] != got) {
    std::fprintf(stderr, "zone_resolve slot[%u] not updated\n", index);
    return false;
  }
  // Pointer identity: a second lookup with a different address must hit
  // the same state when indexed, and a different state when not.
  if (index < slots.size()) {
    const uint32_t other = address == 999 ? address + 1 : 999;
    const uint32_t* p2 = &oracle.At(other, index, indexed);
    if (indexed) {
      if (p2 != p) {
        std::fprintf(stderr, "zone indexed lookup did not reuse stored state\n");
        return false;
      }
    } else if (p2 == p) {
      std::fprintf(stderr, "zone unindexed lookup aliased distinct addresses\n");
      return false;
    }
  }
  return true;
}

static bool CheckZoneReset(std::array<uint64_t, 4>& slots) {
  gw::ZoneLookup<uint32_t, 4> oracle;
  (void)oracle.At(42, 0, true);
  (void)oracle.At(99, 1, true);
  oracle.Reset();
  // After Reset, an indexed lookup must store the new address again.
  const uint32_t* p1 = &oracle.At(7, 0, true);
  const uint32_t* p2 = &oracle.At(99, 0, true);
  if (p1 != p2) {
    std::fprintf(stderr, "oracle did not reuse slot after Reset\n");
    return false;
  }
#ifdef LARECOMP_BLOOD
  la_gwork_zone_reset(slots.data(), slots.size());
  for (uint64_t s : slots) {
    if (s != kEmptySlot) return Fail("zone_reset slot", s, kEmptySlot);
  }
  const uint32_t got = la_gwork_zone_resolve(7, 0, 1, slots.data(), slots.size());
  if (got != 7 || slots[0] != 7) return Fail("zone_reset resolve", got, 7);
#else
  for (auto& s : slots) s = kEmptySlot;
#endif
  return true;
}

struct Car {
  uint32_t item = 0;
};

static bool CheckMirrorBuild(const std::array<uint32_t, 5>& items, uint32_t count,
                             uint32_t flags, std::array<uint32_t, 5>& index) {
  std::array<Car, 5> cars{};
  for (size_t i = 0; i < items.size(); ++i) cars[i].item = items[i];
  gw::MirrorCarLookup<5> oracle;
  oracle.Build(cars, count, (flags & 1) != 0);
  std::array<uint32_t, 5> want = index;
  if ((flags & 1) != 0) {
    const size_t n = std::min<size_t>(count, items.size());
    std::copy_n(items.begin(), n, want.begin());
    std::sort(want.begin(), want.begin() + n);
  }
#ifdef LARECOMP_BLOOD
  la_gwork_mirror_build_index(items.data(), items.size(), count, flags, index.data(), index.size());
#else
  if ((flags & 1) != 0) {
    const size_t n = std::min<size_t>(count, items.size());
    std::copy_n(items.begin(), n, index.begin());
    std::sort(index.begin(), index.begin() + n);
  }
#endif
  for (size_t i = 0; i < index.size(); ++i) {
    if (!CheckU("mirror_build index", index[i], want[i])) return false;
  }
  return true;
}

static bool CheckMirrorContains(const std::array<uint32_t, 5>& items,
                                const std::array<uint32_t, 5>& index, uint32_t count,
                                uint32_t item, uint32_t flags) {
  std::array<Car, 5> cars{};
  for (size_t i = 0; i < items.size(); ++i) cars[i].item = items[i];
  gw::MirrorCarLookup<5> oracle;
  oracle.Build(cars, count, (flags & 1) != 0);
  const bool want = oracle.Contains(cars, count, item);
#ifdef LARECOMP_BLOOD
  const bool got = la_gwork_mirror_contains(items.data(), items.size(), count, item, flags,
                                            index.data(), index.size());
#else
  bool got = false;
  if ((flags & 1) != 0) {
    got = std::binary_search(index.begin(), index.begin() + std::min<size_t>(count, index.size()), item);
  } else {
    got = std::any_of(items.begin(), items.begin() + std::min<size_t>(count, items.size()),
                      [item](uint32_t v) { return v == item; });
  }
#endif
  if (got != want) {
    std::fprintf(stderr, "mirror_contains items=[%u %u %u %u %u] index=[%u %u %u %u %u] "
                         "count=%u item=%u flags=%u got=%d want=%d\n",
                 items[0], items[1], items[2], items[3], items[4],
                 index[0], index[1], index[2], index[3], index[4], count, item, flags,
                 int(got), int(want));
    return false;
  }
  return true;
}

static bool CheckMirrorContainsIndexed(const std::array<uint32_t, 5>& index, uint32_t count,
                                       uint32_t item) {
#ifdef LARECOMP_BLOOD
  const bool got = la_gwork_mirror_contains_indexed(index.data(), index.size(), count, item);
#else
  const bool got = std::binary_search(index.begin(), index.begin() + std::min<size_t>(count, index.size()), item);
#endif
  const bool want = std::binary_search(index.begin(), index.begin() + std::min<size_t>(count, index.size()), item);
  return CheckB("mirror_contains_indexed", got, want);
}

static bool CheckMirrorContainsLinear(const std::array<uint32_t, 5>& items, uint32_t count,
                                     uint32_t item) {
#ifdef LARECOMP_BLOOD
  const bool got = la_gwork_mirror_contains_linear(items.data(), items.size(), count, item);
#else
  const bool got = std::any_of(items.begin(), items.begin() + std::min<size_t>(count, items.size()),
                              [item](uint32_t v) { return v == item; });
#endif
  const bool want = std::any_of(items.begin(), items.begin() + std::min<size_t>(count, items.size()),
                               [item](uint32_t v) { return v == item; });
  return CheckB("mirror_contains_linear", got, want);
}

int main() {
  // ZoneLookup: unindexed, first store, reuse, address 0, out-of-range.
  {
    std::array<uint64_t, 4> slots{};
    slots.fill(kEmptySlot);
    gw::ZoneLookup<uint32_t, 4> oracle;
    if (!CheckZoneResolve(42, 0, 0, slots, oracle)) return 1;
    if (slots[0] != kEmptySlot) return Fail("zone unindexed mutated slot", slots[0], kEmptySlot);
    if (!CheckZoneResolve(42, 1, 1, slots, oracle)) return 1;
    if (!CheckZoneResolve(99, 1, 1, slots, oracle)) return 1;  // must return 42
    if (!CheckZoneResolve(0, 2, 1, slots, oracle)) return 1;
    if (!CheckZoneResolve(7, 2, 1, slots, oracle)) return 1;  // must return 0
    if (!CheckZoneResolve(7, 99, 1, slots, oracle)) return 1;  // guard: no mutation
    if (!CheckZoneReset(slots)) return 1;
  }

  // MirrorCarLookup: build sorts only when indexed; contains dispatches.
  const std::array<uint32_t, 5> items = {30, 10, 20, 40, 50};
  for (uint32_t count : {0u, 1u, 3u, 4u, 5u}) {
    std::array<uint32_t, 5> index{};
    if (!CheckMirrorBuild(items, count, 1, index)) return 1;
    // `index` now holds the sorted first `count` items, as the oracle's
    // internal index does; unindexed builds leave it untouched.
    if (!CheckMirrorBuild(items, count, 0, index)) return 1;
    for (uint32_t item : {0u, 10u, 20u, 30u, 40u, 50u, 60u, 0xFFFFFFFFu}) {
      if (!CheckMirrorContains(items, index, count, item, 1)) return 1;
      if (!CheckMirrorContains(items, index, count, item, 0)) return 1;
      if (!CheckMirrorContainsIndexed(index, count, item)) return 1;
      if (!CheckMirrorContainsLinear(items, count, item)) return 1;
    }
  }

  // 50,000 randomized trials.
  std::mt19937_64 rng(0x6A11);
  for (uint32_t i = 0; i < 50000; ++i) {
    std::array<uint64_t, 4> slots{};
    slots.fill(kEmptySlot);
    for (uint32_t k = 0; k < 4; ++k) {
      if ((rng() & 1) != 0) slots[k] = static_cast<uint32_t>(rng() % 1000);
    }
    gw::ZoneLookup<uint32_t, 4> oracle;
    if (!CheckZoneResolve(static_cast<uint32_t>(rng() % 1000),
                           static_cast<uint32_t>(rng() % 5), rng() & 1, slots, oracle)) return 1;
    std::array<uint32_t, 5> ritems{};
    for (size_t k = 0; k < ritems.size(); ++k) ritems[k] = static_cast<uint32_t>(rng() % 1000);
    const uint32_t count = static_cast<uint32_t>(rng() % 6);
    const uint32_t flag = rng() & 1;
    std::array<uint32_t, 5> index{};
    if (!CheckMirrorBuild(ritems, count, flag, index)) return 1;
    const uint32_t item = static_cast<uint32_t>(rng() % 1000);
    if (!CheckMirrorContains(ritems, index, count, item, flag)) return 1;
    if (!CheckMirrorContainsIndexed(index, count, item)) return 1;
    if (!CheckMirrorContainsLinear(ritems, count, item)) return 1;
  }
  std::printf("guest_work: exhaustive boundaries and 50000 randomized trials passed\n");
  return 0;
}
