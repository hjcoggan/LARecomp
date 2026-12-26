#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#ifdef LARECOMP_BLOOD
#include <la_blood.h>
#endif

namespace {

constexpr uint32_t kPageCount = 131072;
constexpr uint32_t kL1Words = kPageCount / 64;
constexpr uint32_t kL2Words = kL1Words / 64;
constexpr uint32_t kBitsetOverlap = 0xFFFFFFFEu;
constexpr uint32_t kBitsetOverflow = 0xFFFFFFFFu;
constexpr uint8_t kNewer = 1u << 1;

struct PageSpan {
  uint32_t first = 0;
  uint32_t last = 0;
};

#ifndef LARECOMP_BLOOD
inline uint64_t BitsetRangeMask(uint32_t lo, uint32_t hi) {
  return (~uint64_t(0) << lo) & (~uint64_t(0) >> (63u - hi));
}
#endif

inline bool BitsetAny(const uint64_t* l1, const uint64_t* l2, uint32_t first, uint32_t last) {
#ifdef LARECOMP_BLOOD
  return la_bitset_any(l1, kL1Words, l2, kL2Words, first, last);
#else
  if (first > last || first >= kPageCount) {
    return false;
  }
  const uint32_t end = last >= kPageCount ? kPageCount - 1 : last;
  const uint32_t w0 = first >> 6;
  const uint32_t w1 = end >> 6;
  const uint32_t b0 = first & 63u;
  const uint32_t b1 = end & 63u;
  if (w0 == w1) {
    return (l1[w0] & BitsetRangeMask(b0, b1)) != 0;
  }
  if ((l1[w0] & (~uint64_t(0) << b0)) != 0) {
    return true;
  }
  if ((l1[w1] & (~uint64_t(0) >> (63u - b1))) != 0) {
    return true;
  }
  if (w0 + 1 < w1) {
    const uint32_t m0 = w0 + 1;
    const uint32_t m1 = w1 - 1;
    const uint32_t g0 = m0 >> 6;
    const uint32_t g1 = m1 >> 6;
    const uint32_t gb0 = m0 & 63u;
    const uint32_t gb1 = m1 & 63u;
    if (g0 == g1) {
      return (l2[g0] & BitsetRangeMask(gb0, gb1)) != 0;
    }
    if ((l2[g0] & (~uint64_t(0) << gb0)) != 0) {
      return true;
    }
    if ((l2[g1] & (~uint64_t(0) >> (63u - gb1))) != 0) {
      return true;
    }
    for (uint32_t g = g0 + 1; g < g1; ++g) {
      if (l2[g] != 0) {
        return true;
      }
    }
  }
  return false;
#endif
}

inline bool BitsetSet(uint64_t* l1, uint64_t* l2, uint32_t page) {
#ifdef LARECOMP_BLOOD
  return la_bitset_set(l1, kL1Words, l2, kL2Words, page);
#else
  if (page >= kPageCount) {
    return false;
  }
  const uint32_t w = page >> 6;
  const uint32_t b = page & 63u;
  if (l1[w] == 0) {
    l2[w >> 6] |= uint64_t(1) << (w & 63u);
  }
  l1[w] |= uint64_t(1) << b;
  return true;
#endif
}

inline bool BitsetClear(uint64_t* l1, uint64_t* l2, uint32_t page) {
#ifdef LARECOMP_BLOOD
  return la_bitset_clear(l1, kL1Words, l2, kL2Words, page);
#else
  if (page >= kPageCount) {
    return false;
  }
  const uint32_t w = page >> 6;
  const uint32_t b = page & 63u;
  const uint64_t updated = l1[w] & ~(uint64_t(1) << b);
  l1[w] = updated;
  if (updated == 0) {
    l2[w >> 6] &= ~(uint64_t(1) << (w & 63u));
  }
  return true;
#endif
}

inline uint32_t BitsetSetRangeTouched(uint64_t* l1, uint64_t* l2, uint32_t* touched,
                                      uint32_t touched_count, uint32_t max_touched,
                                      uint32_t first, uint32_t last) {
#ifdef LARECOMP_BLOOD
  return la_bitset_set_range_touched(l1, kL1Words, l2, kL2Words, touched, max_touched,
                                     touched_count, max_touched, first, last);
#else
  if (touched_count > max_touched) {
    return kBitsetOverflow;
  }
  if (first > last || first >= kPageCount) {
    return touched_count;
  }
  const uint32_t end = last >= kPageCount ? kPageCount - 1 : last;
  const uint32_t w0 = first >> 6;
  const uint32_t w1 = end >> 6;
  const uint32_t b0 = first & 63u;
  const uint32_t b1 = end & 63u;
  const uint32_t span_words = w1 - w0 + 1;
  if (span_words > max_touched - touched_count) {
    uint32_t needed = 0;
    for (uint32_t scan = w0; scan <= w1; ++scan) {
      if (l1[scan] == 0) {
        ++needed;
      }
    }
    if (needed > max_touched - touched_count) {
      return kBitsetOverflow;
    }
  }
  uint32_t count = touched_count;
  if (w0 == w1) {
    if (l1[w0] == 0) {
      touched[count++] = w0;
      l2[w0 >> 6] |= uint64_t(1) << (w0 & 63u);
    }
    l1[w0] |= BitsetRangeMask(b0, b1);
    return count;
  }
  if (l1[w0] == 0) {
    touched[count++] = w0;
    l2[w0 >> 6] |= uint64_t(1) << (w0 & 63u);
  }
  l1[w0] |= ~uint64_t(0) << b0;
  for (uint32_t w = w0 + 1; w < w1; ++w) {
    if (l1[w] == 0) {
      touched[count++] = w;
      l2[w >> 6] |= uint64_t(1) << (w & 63u);
    }
    l1[w] = ~uint64_t(0);
  }
  if (l1[w1] == 0) {
    touched[count++] = w1;
    l2[w1 >> 6] |= uint64_t(1) << (w1 & 63u);
  }
  l1[w1] |= ~uint64_t(0) >> (63u - b1);
  return count;
#endif
}

inline uint32_t BitsetAnyAndSetTouched(uint64_t* l1, uint64_t* l2, uint32_t* touched,
                                         uint32_t touched_count, uint32_t max_touched,
                                         uint32_t first, uint32_t last) {
#ifdef LARECOMP_BLOOD
  return la_bitset_any_and_set_touched(l1, kL1Words, l2, kL2Words, touched, max_touched,
                                       touched_count, max_touched, first, last);
#else
  if (BitsetAny(l1, l2, first, last)) {
    return kBitsetOverlap;
  }
  return BitsetSetRangeTouched(l1, l2, touched, touched_count, max_touched, first, last);
#endif
}

inline void BitsetClearTouched(uint64_t* l1, uint64_t* l2, const uint32_t* touched,
                               uint32_t touched_len, uint32_t touched_count) {
#ifdef LARECOMP_BLOOD
  if (!la_bitset_clear_touched(l1, kL1Words, l2, kL2Words, touched, touched_len, touched_count)) {
    std::fprintf(stderr, "la_bitset_clear_touched trapped: %s\n", blood_last_trap_msg());
  }
#else
  const uint32_t n = std::min(touched_count, touched_len);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t w = touched[i];
    if (w < kL1Words) {
      l1[w] = 0;
      l2[w >> 6] &= ~(uint64_t(1) << (w & 63u));
    }
  }
#endif
}

bool CheckL2Invariant(const uint64_t* l1, const uint64_t* l2) {
  for (uint32_t g = 0; g < kL2Words; ++g) {
    uint64_t expected = 0;
    for (uint32_t b = 0; b < 64; ++b) {
      if (l1[g * 64 + b] != 0) {
        expected |= uint64_t(1) << b;
      }
    }
    if (l2[g] != expected) {
      std::fprintf(stderr, "L2 invariant mismatch at group %u: got %#" PRIx64 ", expected %#" PRIx64
                           "\n",
                   g, l2[g], expected);
      return false;
    }
  }
  return true;
}

bool ByteScanAny(const uint8_t* flags, uint32_t first, uint32_t last) {
  if (first > last || first >= kPageCount) {
    return false;
  }
  const uint32_t end = std::min(last, kPageCount - 1);
  for (uint32_t page = first; page <= end; ++page) {
    if (flags[page] & kNewer) {
      return true;
    }
  }
  return false;
}

// Reference O(P^2) Record wave splitting: returns number of waves/barriers.
uint64_t RefRecordWaves(const std::vector<PageSpan>& spans) {
  std::vector<std::pair<uint32_t, uint32_t>> wave;
  uint64_t barriers = 0;
  for (const PageSpan& p : spans) {
    bool overlaps = false;
    for (const auto& r : wave) {
      if (p.first <= p.last && p.first <= r.second && r.first <= p.last) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) {
      wave.clear();
      ++barriers;
    }
    if (p.first <= p.last) {
      wave.emplace_back(p.first, p.last);
    }
  }
  return barriers;
}

uint64_t BitsetRecordWaves(const std::vector<PageSpan>& spans,
                           std::array<uint64_t, kL1Words>& l1,
                           std::array<uint64_t, kL2Words>& l2,
                           std::array<uint32_t, kL1Words>& touched,
                           std::vector<PageSpan>& overflow) {
  uint32_t touched_count = 0;
  overflow.clear();
  uint64_t barriers = 0;
  for (const PageSpan& p : spans) {
    bool overlaps = false;
    bool inserted = false;
    if (p.first <= p.last) {
      if (p.last < kPageCount) {
        const uint32_t res = BitsetAnyAndSetTouched(
            l1.data(), l2.data(), touched.data(), touched_count, kL1Words, p.first, p.last);
        if (res == kBitsetOverlap) {
          overlaps = true;
        } else if (res != kBitsetOverflow) {
          touched_count = res;
          inserted = true;
        }
      } else {
        overlaps = BitsetAny(l1.data(), l2.data(), p.first, p.last);
        if (!overlaps && !overflow.empty()) {
          for (const PageSpan& r : overflow) {
            if (p.first <= r.last && r.first <= p.last) {
              overlaps = true;
              break;
            }
          }
        }
      }
    }
    if (overlaps) {
      BitsetClearTouched(l1.data(), l2.data(), touched.data(), kL1Words, touched_count);
      touched_count = 0;
      overflow.clear();
      ++barriers;
    }
    if (!inserted && p.first <= p.last) {
      if (p.first < kPageCount) {
        const uint32_t updated = BitsetSetRangeTouched(
            l1.data(), l2.data(), touched.data(), touched_count, kL1Words, p.first, p.last);
        if (updated != kBitsetOverflow) {
          touched_count = updated;
        }
      }
      if (p.last >= kPageCount) {
        overflow.push_back(p);
      }
    }
  }
  BitsetClearTouched(l1.data(), l2.data(), touched.data(), kL1Words, touched_count);
  overflow.clear();
  return barriers;
}

template <typename Seed>
uint64_t RefChooseClosure(const std::vector<PageSpan>& spans, Seed&& seed) {
  std::vector<PageSpan> chosen_spans;
  uint64_t hash = 0;
  for (size_t i = spans.size(); i-- > 0;) {
    const PageSpan& p = spans[i];
    bool pick = seed(i, p);
    for (size_t s = 0; !pick && p.first <= p.last && s < chosen_spans.size(); ++s) {
      pick = p.first <= chosen_spans[s].last && chosen_spans[s].first <= p.last;
    }
    if (pick) {
      hash = hash * 1315423911u + (uint64_t(i) + 1);
      chosen_spans.push_back(p);
    }
  }
  return hash;
}

template <typename Seed>
uint64_t BitsetChooseClosure(const std::vector<PageSpan>& spans, Seed&& seed,
                             std::array<uint64_t, kL1Words>& l1,
                             std::array<uint64_t, kL2Words>& l2,
                             std::array<uint32_t, kL1Words>& touched,
                             std::vector<PageSpan>& overflow) {
  uint32_t touched_count = 0;
  overflow.clear();
  uint64_t hash = 0;
  for (size_t i = spans.size(); i-- > 0;) {
    const PageSpan& p = spans[i];
    bool pick = seed(i, p);
    if (!pick && p.first <= p.last) {
      pick = BitsetAny(l1.data(), l2.data(), p.first, p.last);
      if (!pick && !overflow.empty()) {
        for (const PageSpan& s : overflow) {
          if (p.first <= s.last && s.first <= p.last) {
            pick = true;
            break;
          }
        }
      }
    }
    if (pick) {
      hash = hash * 1315423911u + (uint64_t(i) + 1);
      if (p.first <= p.last) {
        if (p.first < kPageCount) {
          const uint32_t updated = BitsetSetRangeTouched(
              l1.data(), l2.data(), touched.data(), touched_count, kL1Words, p.first, p.last);
          if (updated != kBitsetOverflow) {
            touched_count = updated;
          }
        }
        if (p.last >= kPageCount) {
          overflow.push_back(p);
        }
      }
    }
  }
  BitsetClearTouched(l1.data(), l2.data(), touched.data(), kL1Words, touched_count);
  overflow.clear();
  return hash;
}

bool RunParityTests() {
  std::vector<uint8_t> flags(kPageCount, 0);
  std::array<uint64_t, kL1Words> l1{};
  std::array<uint64_t, kL2Words> l2{};
  std::array<uint32_t, kL1Words> touched{};
  std::vector<PageSpan> overflow;

  // Boundary & single-page checks.
  constexpr uint32_t kEdges[] = {0, 1, 63, 64, 65, 4095, 4096, 4097, 8191, 8192, 131070, 131071};
  for (uint32_t p : kEdges) {
    if (!BitsetSet(l1.data(), l2.data(), p)) {
      std::fprintf(stderr, "BitsetSet failed for %u\n", p);
      return false;
    }
    flags[p] |= kNewer;
    if (!CheckL2Invariant(l1.data(), l2.data())) return false;
    if (BitsetAny(l1.data(), l2.data(), p, p) != ByteScanAny(flags.data(), p, p)) return false;
    if (p > 0 && BitsetAny(l1.data(), l2.data(), p - 1, p) != ByteScanAny(flags.data(), p - 1, p))
      return false;
    if (p + 1 < kPageCount &&
        BitsetAny(l1.data(), l2.data(), p, p + 1) != ByteScanAny(flags.data(), p, p + 1))
      return false;
    BitsetClear(l1.data(), l2.data(), p);
    flags[p] &= uint8_t(~kNewer);
    if (!CheckL2Invariant(l1.data(), l2.data())) return false;
  }

  // Out-of-range page checks.
  if (BitsetSet(l1.data(), l2.data(), kPageCount) ||
      BitsetClear(l1.data(), l2.data(), kPageCount) ||
      BitsetAny(l1.data(), l2.data(), kPageCount, kPageCount + 10) ||
      BitsetAny(l1.data(), l2.data(), 100, 99) ||
      BitsetAny(l1.data(), l2.data(), UINT32_MAX, UINT32_MAX)) {
    std::fprintf(stderr, "Out-of-range bitset check failed\n");
    return false;
  }

  // Two disjoint spans in the same L2 group (0..63 and 64..127 both in group 0).
  uint32_t tc = 0;
  tc = BitsetSetRangeTouched(l1.data(), l2.data(), touched.data(), tc, kL1Words, 5, 10);
  tc = BitsetSetRangeTouched(l1.data(), l2.data(), touched.data(), tc, kL1Words, 70, 80);
  if (tc != 2 || !CheckL2Invariant(l1.data(), l2.data())) {
    std::fprintf(stderr, "Disjoint same-L2-group test failed (tc=%u)\n", tc);
    return false;
  }
  // Clear only word 0 via partial clear_touched; word 1 must remain set in l1 and l2.
  uint32_t only_zero[1] = {0};
  BitsetClearTouched(l1.data(), l2.data(), only_zero, 1, 1);
  if (!CheckL2Invariant(l1.data(), l2.data()) || BitsetAny(l1.data(), l2.data(), 0, 63) ||
      !BitsetAny(l1.data(), l2.data(), 70, 80)) {
    std::fprintf(stderr, "Stale L2 bit invariant failed on sibling word\n");
    return false;
  }
  BitsetClearTouched(l1.data(), l2.data(), touched.data(), kL1Words, tc);
  if (!CheckL2Invariant(l1.data(), l2.data()) || BitsetAny(l1.data(), l2.data(), 0, kPageCount - 1)) {
    std::fprintf(stderr, "ClearTouched did not leave bitset empty\n");
    return false;
  }

  // Overflow guard on set_range_touched leaves state unchanged.
  std::array<uint32_t, 2> small_touched{};
  const uint32_t c1 =
      BitsetSetRangeTouched(l1.data(), l2.data(), small_touched.data(), 0, 2, 10, 20);
  const uint32_t c2 =
      BitsetSetRangeTouched(l1.data(), l2.data(), small_touched.data(), c1, 2, 1000, 1300);
  if (c1 != 1 || c2 != kBitsetOverflow || BitsetAny(l1.data(), l2.data(), 1000, 1300) ||
      !CheckL2Invariant(l1.data(), l2.data())) {
    std::fprintf(stderr, "set_range_touched overflow guard failed\n");
    return false;
  }
  BitsetClearTouched(l1.data(), l2.data(), small_touched.data(), 2, c1);

  // Randomized 10,000-op parity test against byte-scan reference.
  std::mt19937 rng(0xB175E7u);
  for (uint32_t i = 0; i < 10000; ++i) {
    const uint32_t op = rng() % 5;
    if (op < 2) {
      const uint32_t p = rng() % kPageCount;
      BitsetSet(l1.data(), l2.data(), p);
      flags[p] |= kNewer;
    } else if (op == 2) {
      const uint32_t p = rng() % kPageCount;
      BitsetClear(l1.data(), l2.data(), p);
      flags[p] &= uint8_t(~kNewer);
    } else {
      const uint32_t a = rng() % kPageCount;
      const uint32_t len = (rng() % 5000);
      const uint32_t b = std::min(a + len, kPageCount + 10);
      const bool got = BitsetAny(l1.data(), l2.data(), a, b);
      const bool exp = ByteScanAny(flags.data(), a, b);
      if (got != exp) {
        std::fprintf(stderr, "Parity mismatch at iter %u [%u, %u]: got %d, exp %d\n", i, a, b,
                     int(got), int(exp));
        return false;
      }
    }
    if ((i & 255) == 255 && !CheckL2Invariant(l1.data(), l2.data())) {
      return false;
    }
  }
  if (!CheckL2Invariant(l1.data(), l2.data())) return false;
  l1.fill(0);
  l2.fill(0);

  // Bad-condition wave/choose tests (boundary overlap, alternating, out-of-range).
  const std::vector<PageSpan> bad_spans = {
      {0, 0}, {1, 63}, {63, 64}, {4095, 4096}, {4096, 4096}, {10, 20}, {70, 80},
      {131070, 131071}, {131071, 140000}, {135000, 136000}, {136000, 136000},
      {UINT32_MAX, 0},
  };
  if (RefRecordWaves(bad_spans) != BitsetRecordWaves(bad_spans, l1, l2, touched, overflow)) {
    std::fprintf(stderr, "Record wave mismatch on bad_spans\n");
    return false;
  }
  if (!CheckL2Invariant(l1.data(), l2.data())) return false;
  auto match_span = [](const PageSpan& s) {
    return [s](size_t, const PageSpan& p) {
      return p.first <= p.last && p.first <= s.last && s.first <= p.last;
    };
  };
  if (RefChooseClosure(bad_spans, match_span({63, 63})) !=
      BitsetChooseClosure(bad_spans, match_span({63, 63}), l1, l2, touched, overflow)) {
    std::fprintf(stderr, "Choose closure mismatch on bad_spans (seed 63)\n");
    return false;
  }
  if (RefChooseClosure(bad_spans, match_span({136000, 136000})) !=
      BitsetChooseClosure(bad_spans, match_span({136000, 136000}), l1, l2, touched, overflow)) {
    std::fprintf(stderr, "Choose closure mismatch on bad_spans (seed 136000)\n");
    return false;
  }

  // Randomized 200-trial differential test for Record and Choose.
  for (uint32_t t = 0; t < 200; ++t) {
    const uint32_t n = 16 + (rng() % 200);
    std::vector<PageSpan> spans;
    spans.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t a = rng() % (kPageCount + 32);
      const uint32_t w = rng() % 512;
      spans.push_back({a, a + w});
    }
    const uint64_t r_waves = RefRecordWaves(spans);
    const uint64_t b_waves = BitsetRecordWaves(spans, l1, l2, touched, overflow);
    if (r_waves != b_waves) {
      std::fprintf(stderr, "Record wave mismatch on trial %u: ref=%" PRIu64 ", got=%" PRIu64 "\n",
                   t, r_waves, b_waves);
      return false;
    }
    const PageSpan seed = spans[rng() % n];
    const uint64_t r_choose = RefChooseClosure(spans, match_span(seed));
    const uint64_t b_choose = BitsetChooseClosure(spans, match_span(seed), l1, l2, touched, overflow);
    if (r_choose != b_choose) {
      std::fprintf(stderr, "Choose mismatch on trial %u: ref=%" PRIu64 ", got=%" PRIu64 "\n", t,
                   r_choose, b_choose);
      return false;
    }
    if (!CheckL2Invariant(l1.data(), l2.data())) return false;
  }
  return true;
}

template <typename Fn>
double BenchNs(uint32_t iters, uint64_t* checksum, Fn&& fn) {
  uint64_t sum = 0;
  const auto start = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < iters; ++i) {
    sum += fn(i);
  }
  const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
  *checksum = sum;
  return elapsed.count() / double(iters);
}

void RunBenchmarks() {
#ifdef LARECOMP_BLOOD
  const char* impl = "Blood";
#else
  const char* impl = "C++ fallback";
#endif
  std::printf("=== Holds/HoldsRange miss (byte-scan vs %s 2-level bitset) ===\n", impl);
  std::vector<uint8_t> flags(kPageCount, 0);
  std::array<uint64_t, kL1Words> l1{};
  std::array<uint64_t, kL2Words> l2{};
  std::array<uint32_t, kL1Words> touched{};
  std::vector<PageSpan> overflow;

  for (const uint32_t pages : {16u, 256u, 1024u, 4096u, 16384u}) {
    const uint32_t iters = std::max(2000u, 2000000u / pages);
    uint64_t c_ref = 0, c_new = 0;
    const double ns_ref = BenchNs(iters, &c_ref, [&](uint32_t i) {
      const uint32_t first = (i * 97u) % (kPageCount - pages);
      return uint64_t(ByteScanAny(flags.data(), first, first + pages - 1));
    });
    const double ns_new = BenchNs(iters, &c_new, [&](uint32_t i) {
      const uint32_t first = (i * 97u) % (kPageCount - pages);
      return uint64_t(BitsetAny(l1.data(), l2.data(), first, first + pages - 1));
    });
    std::printf("%5u pages (%5u KiB): scan %7.1f ns, %s %5.1f ns (%6.1fx), ok=%d\n", pages,
                pages * 4u, ns_ref, impl, ns_new, ns_ref / ns_new, int(c_ref == c_new));
  }

  std::printf("=== Record disjoint spans (O(P^2) vs %s 2-level touched-word bitset) ===\n", impl);
  for (const uint32_t p : {56u, 256u, 512u, 1024u, 2048u}) {
    std::vector<PageSpan> spans;
    spans.reserve(p);
    const uint32_t stride = kPageCount / p;
    for (uint32_t i = 0; i < p; ++i) {
      const uint32_t first = i * stride;
      spans.push_back({first, first + std::min(7u, stride - 1)});
    }
    const uint32_t iters = std::max(20u, 200000u / (p * p / 32u + 1u));
    uint64_t c_ref = 0, c_new = 0;
    const double ns_ref = BenchNs(iters, &c_ref, [&](uint32_t) { return RefRecordWaves(spans); });
    const double ns_new = BenchNs(iters, &c_new, [&](uint32_t) {
      return BitsetRecordWaves(spans, l1, l2, touched, overflow);
    });
    std::printf("P=%4u: O(P^2) %9.1f ns, %s %7.1f ns (%6.1fx), ok=%d\n", p, ns_ref, impl, ns_new,
                ns_ref / ns_new, int(c_ref == c_new));
  }

  std::printf("=== Choose disjoint spans, half seeded alternating (O(P^2) vs %s 2-level touched-word bitset) ===\n", impl);
  for (const uint32_t p : {56u, 256u, 512u, 1024u, 2048u}) {
    std::vector<PageSpan> spans;
    spans.reserve(p);
    const uint32_t stride = kPageCount / p;
    for (uint32_t i = 0; i < p; ++i) {
      const uint32_t first = i * stride;
      spans.push_back({first, first + std::min(7u, stride - 1)});
    }
    auto half_seed = [](size_t i, const PageSpan&) { return (i & 1u) == 0; };
    const uint32_t iters = std::max(20u, 200000u / (p * p / 32u + 1u));
    uint64_t c_ref = 0, c_new = 0;
    const double ns_ref =
        BenchNs(iters, &c_ref, [&](uint32_t) { return RefChooseClosure(spans, half_seed); });
    const double ns_new = BenchNs(iters, &c_new, [&](uint32_t) {
      return BitsetChooseClosure(spans, half_seed, l1, l2, touched, overflow);
    });
    std::printf("P=%4u (half seeded): O(P^2) %9.1f ns, %s %7.1f ns (%6.1fx), ok=%d\n", p, ns_ref,
                impl, ns_new, ns_ref / ns_new, int(c_ref == c_new));
  }

  std::printf("=== Bad conditions (%s) ===\n", impl);
  {
    const uint32_t iters = 200000;
    uint64_t c_ref = 0, c_new = 0;
    auto bench_cond = [&](const char* name, auto ref_fn, auto new_fn) {
      const double ns_r = BenchNs(iters, &c_ref, ref_fn);
      const double ns_n = BenchNs(iters, &c_new, new_fn);
      std::printf("%-34s: ref %7.1f ns, %s %6.1f ns (%5.2fx), ok=%d\n", name, ns_r, impl, ns_n,
                  ns_r / ns_n, int(c_ref == c_new));
    };

    bench_cond("first == last (page 0)",
               [&](uint32_t) { return uint64_t(ByteScanAny(flags.data(), 0, 0)); },
               [&](uint32_t) { return uint64_t(BitsetAny(l1.data(), l2.data(), 0, 0)); });
    bench_cond("first == last (kPageCount-1)",
               [&](uint32_t) { return uint64_t(ByteScanAny(flags.data(), kPageCount - 1, kPageCount - 1)); },
               [&](uint32_t) { return uint64_t(BitsetAny(l1.data(), l2.data(), kPageCount - 1, kPageCount - 1)); });
    bench_cond("64-page boundary [63, 64]",
               [&](uint32_t) { return uint64_t(ByteScanAny(flags.data(), 63, 64)); },
               [&](uint32_t) { return uint64_t(BitsetAny(l1.data(), l2.data(), 63, 64)); });
    bench_cond("4096-page boundary [4095, 4096]",
               [&](uint32_t) { return uint64_t(ByteScanAny(flags.data(), 4095, 4096)); },
               [&](uint32_t) { return uint64_t(BitsetAny(l1.data(), l2.data(), 4095, 4096)); });
    bench_cond("out-of-range [131072, 200000]",
               [&](uint32_t) { return uint64_t(ByteScanAny(flags.data(), 131072, 200000)); },
               [&](uint32_t) { return uint64_t(BitsetAny(l1.data(), l2.data(), 131072, 200000)); });

    const std::vector<PageSpan> alt_spans = {
        {0, 10}, {10, 20}, {100, 110}, {110, 120}, {200, 210}, {210, 220}, {300, 310}, {310, 320},
    };
    bench_cond("alternating overlap/disjoint (8)",
               [&](uint32_t) { return RefRecordWaves(alt_spans); },
               [&](uint32_t) { return BitsetRecordWaves(alt_spans, l1, l2, touched, overflow); });

    const std::vector<PageSpan> same_l2 = {{10, 20}, {70, 80}};
    bench_cond("disjoint same l2 group (2)",
               [&](uint32_t) { return RefRecordWaves(same_l2); },
               [&](uint32_t) { return BitsetRecordWaves(same_l2, l1, l2, touched, overflow); });
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
  if (argc != 1 && !bench) {
    std::fprintf(stderr, "Usage: %s [--bench]\n", argv[0]);
    return 2;
  }
  if (!RunParityTests()) {
    return 1;
  }
  std::puts("Two-level page summary bitset matches reference on all parity and edge checks");
  if (bench) {
    RunBenchmarks();
  }
  return 0;
}
