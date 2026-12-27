#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <map>
#include <random>
#include <utility>
#include <vector>

#include "region_index.h"

#ifdef LARECOMP_BLOOD
#include <la_blood.h>
#endif

namespace {

using mcla::gpu::RegionIndex;

constexpr uint32_t kMax = UINT32_MAX;
constexpr uint32_t kEdgeStarts[] = {
    0u,          1u,          0x100u,     0x1000u,    0x7fffffffu,
    0x80000000u, 0xffff0000u, 0xfffffffeu, 0xffffffffu,
};
constexpr uint32_t kEdgeLengths[] = {0u, 1u, 2u, 0x10u, 0x100u, 0x10000u, 0xffffffffu};

uint32_t RefEndInc(uint32_t start, uint32_t length) {
  const uint32_t rem = kMax - start;
  return (length - 1 <= rem) ? (start + (length - 1)) : kMax;
}

#ifdef LARECOMP_BLOOD
bool RefKeyLess(uint32_t a_start, uint32_t a_id, uint32_t b_start, uint32_t b_id) {
  return a_start < b_start || (a_start == b_start && a_id < b_id);
}
#endif

bool RefOverlapsInc(uint32_t r_start, uint32_t r_end_inc, uint32_t q_start, uint32_t q_end_inc) {
  return r_start <= q_end_inc && r_end_inc >= q_start;
}

uint64_t RangeKey(uint32_t start, uint32_t length) {
  return (uint64_t(start) << 32) | length;
}

// RegionIndex's exact table reserves the two keys that require a range to wrap
// past 2^32; valid regions fit in the 32-bit address space (zero-length
// regions are allowed and ignored by the overlap tree).
bool IsValidRegion(uint32_t start, uint32_t length) {
  return length == 0 || (uint64_t(start) + uint64_t(length)) <= (uint64_t(1) << 32);
}

struct LiveRegion {
  uint32_t start = 0;
  uint32_t length = 0;
};

void PickRange(std::mt19937& rng, uint32_t* start, uint32_t* length) {
  const uint32_t mode = rng() % 8;
  if (mode < 3) {
    *start = kEdgeStarts[rng() % std::size(kEdgeStarts)];
    *length = kEdgeLengths[rng() % std::size(kEdgeLengths)];
    return;
  }
  *start = rng();
  switch (rng() % 4) {
    case 0:
      *length = 0;
      break;
    case 1:
      *length = 1;
      break;
    case 2:
      *length = rng() % 0x10000u;
      break;
    default:
      *length = rng();
      break;
  }
}

std::vector<RegionIndex::Id> ExpectedOverlaps(const std::map<RegionIndex::Id, LiveRegion>& live,
                                              uint32_t start, uint32_t length) {
  std::vector<RegionIndex::Id> out;
  if (length == 0) {
    return out;
  }
  const uint32_t q_end_inc = RefEndInc(start, length);
  for (const auto& [id, r] : live) {
    if (r.length == 0) {
      continue;
    }
    if (RefOverlapsInc(r.start, RefEndInc(r.start, r.length), start, q_end_inc)) {
      out.push_back(id);
    }
  }
  return out;
}

bool RunBloodPrimitiveTests() {
#ifdef LARECOMP_BLOOD
  for (uint32_t start : kEdgeStarts) {
    for (uint32_t length : kEdgeLengths) {
      if (length == 0) {
        continue;
      }
      const uint32_t got = la_itree_end_inc(start, length);
      const uint32_t exp = RefEndInc(start, length);
      if (got != exp) {
        std::fprintf(stderr, "la_itree_end_inc(%" PRIu32 ", %" PRIu32 ") = %" PRIu32
                             ", expected %" PRIu32 "\n",
                     start, length, got, exp);
        return false;
      }
    }
  }

  const uint32_t ids[] = {0u, 1u, 0xfffffffeu, 0xffffffffu};
  for (uint32_t as : kEdgeStarts) {
    for (uint32_t ai : ids) {
      for (uint32_t bs : kEdgeStarts) {
        for (uint32_t bi : ids) {
          const bool got = la_itree_key_less(as, ai, bs, bi);
          const bool exp = RefKeyLess(as, ai, bs, bi);
          if (got != exp) {
            std::fprintf(stderr, "la_itree_key_less mismatch\n");
            return false;
          }
        }
      }
    }
  }

  constexpr uint32_t kEnds[] = {0u, 1u, 0xfffffffeu, 0xffffffffu};
  for (uint32_t rs : kEdgeStarts) {
    for (uint32_t re : kEnds) {
      for (uint32_t qs : kEdgeStarts) {
        for (uint32_t qe : kEnds) {
          const bool got = la_itree_overlaps_inc(rs, re, qs, qe);
          const bool exp = RefOverlapsInc(rs, re, qs, qe);
          if (got != exp) {
            std::fprintf(stderr, "la_itree_overlaps_inc mismatch\n");
            return false;
          }
        }
      }
    }
  }

  const std::array<uint32_t, 5> ends = {0x10u, 0xffffffffu, 0x20u, 0u, 0x80000000u};
  for (uint32_t count = 0; count <= ends.size(); ++count) {
    uint32_t exp = 0;
    if (count > 0) {
      exp = ends[0];
      for (uint32_t i = 1; i < count; ++i) {
        if (ends[i] > exp) {
          exp = ends[i];
        }
      }
    }
    const uint32_t got = la_itree_recompute_max_end(ends.data(), ends.size(), count);
    if (got != exp) {
      std::fprintf(stderr, "la_itree_recompute_max_end count=%" PRIu32 ": got %" PRIu32
                           ", expected %" PRIu32 "\n",
                   count, got, exp);
      return false;
    }
  }
  if (la_itree_recompute_max_end(ends.data(), 3, 4) != 0) {
    std::fprintf(stderr, "la_itree_recompute_max_end accepted count past slice len\n");
    return false;
  }
#else
  (void)kEdgeStarts;
  (void)kEdgeLengths;
#endif
  return true;
}

bool RunBoundaryTests() {
  RegionIndex index;
  const RegionIndex::Id a = index.Insert(0u, 0xffffffffu);
  const RegionIndex::Id b = index.Insert(0xffffff00u, 0x100u);
  const RegionIndex::Id c = index.Insert(0xffff0000u, 0x10000u);
  const RegionIndex::Id d = index.Insert(0xffffffffu, 1u);
  const RegionIndex::Id z = index.Insert(0xffffffffu, 0u);
  if (a == RegionIndex::kNone || b == RegionIndex::kNone || c == RegionIndex::kNone ||
      d == RegionIndex::kNone || z == RegionIndex::kNone) {
    std::fprintf(stderr, "boundary insert returned kNone\n");
    return false;
  }
  if (index.size() != 5 || index.id_bound() != 5) {
    std::fprintf(stderr, "boundary size/id_bound mismatch: size=%zu bound=%zu\n", index.size(),
                 index.id_bound());
    return false;
  }

  auto overlaps = [&](uint32_t start, uint32_t length, std::vector<RegionIndex::Id> expected) {
    std::vector<RegionIndex::Id> got;
    index.ForEachOverlap(start, length, [&](RegionIndex::Id id) { got.push_back(id); });
    std::sort(got.begin(), got.end());
    std::sort(expected.begin(), expected.end());
    if (got != expected) {
      std::fprintf(stderr, "boundary overlap query mismatch start=%" PRIu32 " length=%" PRIu32
                           "\n",
                   start, length);
      return false;
    }
    return true;
  };

  // The last byte at 0xffffffff is covered by the three ranges ending there,
  // never by the zero-length region and never by [0, 0xffffffff) which stops
  // at 0xfffffffe.
  if (!overlaps(0xffffffffu, 1u, {b, c, d})) return false;
  if (!overlaps(0u, 0xffffffffu, {a, b, c})) return false;
  if (!overlaps(0x80000000u, 0xffffffffu, {a, b, c, d})) return false;
  if (!overlaps(0xffffffffu, 0u, {})) return false;
  if (!overlaps(0u, 0u, {})) return false;

  if (index.Find(0u, 0xffffffffu) != a || index.Find(0xffffffffu, 1u) != d ||
      index.Find(0xffffffffu, 0u) != z || index.Find(0x80000000u, 0xffffffffu) !=
                                             RegionIndex::kNone) {
    std::fprintf(stderr, "boundary Find mismatch\n");
    return false;
  }
  if (index.region(z).start != 0xffffffffu || index.region(z).length != 0u ||
      index.region(b).start != 0xffffff00u || index.region(b).length != 0x100u) {
    std::fprintf(stderr, "boundary region() mismatch\n");
    return false;
  }

  index.Remove(d);
  index.Remove(d);  // redundant remove must be inert
  if (index.Find(0xffffffffu, 1u) != RegionIndex::kNone || !overlaps(0xffffffffu, 1u, {b, c})) {
    std::fprintf(stderr, "boundary remove mismatch\n");
    return false;
  }
  index.Remove(a);
  if (!overlaps(0u, 0xffffffffu, {b, c}) || index.size() != 3) {
    std::fprintf(stderr, "boundary remove [0, 0xffffffff) mismatch\n");
    return false;
  }
  return true;
}

bool RunRandomizedOracle() {
  std::mt19937 rng(0x1A7E2BEEu);
  RegionIndex index;
  std::map<RegionIndex::Id, LiveRegion> live;
  std::map<uint64_t, RegionIndex::Id> exact;
  size_t id_bound = 0;

  auto verify_index = [&](uint32_t iter) {
    if (index.size() != live.size()) {
      std::fprintf(stderr, "iter %" PRIu32 ": size %zu, expected %zu\n", iter, index.size(),
                   live.size());
      return false;
    }
    if (index.id_bound() != id_bound) {
      std::fprintf(stderr, "iter %" PRIu32 ": id_bound %zu, expected %zu\n", iter, index.id_bound(),
                   id_bound);
      return false;
    }
    if (exact.size() != live.size()) {
      std::fprintf(stderr, "iter %" PRIu32 ": exact map size mismatch\n", iter);
      return false;
    }
    for (const auto& [id, r] : live) {
      if (index.Find(r.start, r.length) != id) {
        std::fprintf(stderr, "iter %" PRIu32 ": Find(%" PRIu32 ", %" PRIu32 ") missed id %" PRIu32
                             "\n",
                     iter, r.start, r.length, id);
        return false;
      }
      const RegionIndex::Region& got = index.region(id);
      if (got.start != r.start || got.length != r.length) {
        std::fprintf(stderr, "iter %" PRIu32 ": region(%" PRIu32 ") mismatch\n", iter, id);
        return false;
      }
    }
    return true;
  };

  for (uint32_t iter = 0; iter < 12000; ++iter) {
    const uint32_t op = rng() % 10;
    if (op < 4) {
      uint32_t start = 0;
      uint32_t length = 0;
      bool picked = false;
      for (int attempt = 0; attempt < 64; ++attempt) {
        PickRange(rng, &start, &length);
        if (IsValidRegion(start, length) &&
            exact.find(RangeKey(start, length)) == exact.end()) {
          picked = true;
          break;
        }
      }
      if (!picked) {
        continue;
      }
      const RegionIndex::Id id = index.Insert(start, length);
      if (id == RegionIndex::kNone || live.find(id) != live.end()) {
        std::fprintf(stderr, "iter %" PRIu32 ": invalid inserted id %" PRIu32 "\n", iter, id);
        return false;
      }
      live[id] = LiveRegion{start, length};
      exact[RangeKey(start, length)] = id;
      if (id >= id_bound) {
        id_bound = size_t(id) + 1;
      }
    } else if (op < 7) {
      if (!live.empty() && (rng() % 8) != 0) {
        auto it = live.begin();
        std::advance(it, rng() % live.size());
        const RegionIndex::Id id = it->first;
        const LiveRegion r = it->second;
        index.Remove(id);
        live.erase(it);
        exact.erase(RangeKey(r.start, r.length));
        if (index.Find(r.start, r.length) != RegionIndex::kNone) {
          std::fprintf(stderr, "iter %" PRIu32 ": removed region still found\n", iter);
          return false;
        }
        // A repeated remove of the just-freed id must not change anything.
        index.Remove(id);
      } else {
        // Out-of-range id is ignored.
        index.Remove(RegionIndex::kNone);
      }
    } else {
      uint32_t start = 0;
      uint32_t length = 0;
      PickRange(rng, &start, &length);
      std::vector<RegionIndex::Id> got;
      index.ForEachOverlap(start, length, [&](RegionIndex::Id id) { got.push_back(id); });
      std::vector<RegionIndex::Id> want = ExpectedOverlaps(live, start, length);
      std::sort(got.begin(), got.end());
      std::sort(want.begin(), want.end());
      if (got != want) {
        std::fprintf(stderr, "iter %" PRIu32 ": overlap mismatch for [%" PRIu32 ", len %" PRIu32
                             "): got %zu ids, expected %zu\n",
                     iter, start, length, got.size(), want.size());
        return false;
      }
    }

    // Periodically probe Find on arbitrary ranges, including absent ones.
    if ((iter & 15) == 0) {
      uint32_t start = 0;
      uint32_t length = 0;
      PickRange(rng, &start, &length);
      const auto it = exact.find(RangeKey(start, length));
      const RegionIndex::Id want = it == exact.end() ? RegionIndex::kNone : it->second;
      if (index.Find(start, length) != want) {
        std::fprintf(stderr, "iter %" PRIu32 ": Find mismatch for (%" PRIu32 ", %" PRIu32 ")\n",
                     iter, start, length);
        return false;
      }
    }
    if (!verify_index(iter)) {
      return false;
    }
  }

  // Clear drops the table, tree and id space; the next insert restarts at id 0.
  index.Clear();
  if (index.size() != 0 || index.id_bound() != 0 || index.Find(0u, 1u) != RegionIndex::kNone) {
    std::fprintf(stderr, "Clear did not reset RegionIndex\n");
    return false;
  }
  std::vector<RegionIndex::Id> after_clear;
  index.ForEachOverlap(0u, 0xffffffffu,
                       [&](RegionIndex::Id id) { after_clear.push_back(id); });
  if (!after_clear.empty()) {
    std::fprintf(stderr, "Clear left overlapping regions\n");
    return false;
  }
  const RegionIndex::Id first = index.Insert(0x1000u, 0x100u);
  if (first != 0 || index.id_bound() != 1 || index.Find(0x1000u, 0x100u) != first) {
    std::fprintf(stderr, "Insert after Clear mismatch\n");
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 1) {
    std::fprintf(stderr, "Usage: %s\n", argv[0]);
    return 2;
  }
  if (!RunBloodPrimitiveTests() || !RunBoundaryTests() || !RunRandomizedOracle()) {
    return 1;
  }
  std::puts("RegionIndex augmented interval tree matches reference on all randomized, boundary and "
            "parity checks");
  return 0;
}
