#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#ifdef LARECOMP_BLOOD
#include <la_blood.h>
#endif

namespace {

constexpr uint32_t kNumBuckets = 32;
constexpr uint32_t kInvalidNode = 0xFFFFFFFFu;
constexpr uint64_t kAlignment = 256;

// ---------------------------------------------------------------------------
// Wrappers over the Blood FFI (or exact C++ fallbacks without LARECOMP_BLOOD).
// ---------------------------------------------------------------------------

inline uint64_t SegAlignUp256(uint64_t size) {
#ifdef LARECOMP_BLOOD
  return la_seg_align_up_256(size);
#else
  if (size > 0xffffffffffffff00ull) {
    return 0;
  }
  return (size + 255) & ~uint64_t(255);
#endif
}

inline uint32_t SegBucketForSize(uint64_t size) {
#ifdef LARECOMP_BLOOD
  return la_seg_bucket_for_size(size);
#else
  const uint64_t units = size >> 8;
  if (units == 0) {
    return 0;
  }
  const uint32_t b = 63u - uint32_t(std::countl_zero(units));
  return b < kNumBuckets ? b : (kNumBuckets - 1);
#endif
}

inline uint32_t SegStartBucketForAlloc(uint64_t aligned_size) {
#ifdef LARECOMP_BLOOD
  return la_seg_start_bucket_for_alloc(aligned_size);
#else
  const uint32_t b = SegBucketForSize(aligned_size);
  const bool is_pow2 = aligned_size > 0 && (aligned_size & (aligned_size - 1)) == 0;
  if (is_pow2) {
    return b;
  }
  return b < kNumBuckets - 1 ? b + 1 : kNumBuckets - 1;
#endif
}

inline uint32_t SegPickBucket(uint32_t non_empty_mask, uint32_t start_bucket) {
#ifdef LARECOMP_BLOOD
  return la_seg_pick_bucket(non_empty_mask, start_bucket);
#else
  if (start_bucket >= kNumBuckets) {
    return kInvalidNode;
  }
  const uint32_t avail = non_empty_mask >> start_bucket;
  if (avail == 0) {
    return kInvalidNode;
  }
  return start_bucket + uint32_t(std::countr_zero(avail));
#endif
}

inline uint32_t SegLinkNode(uint32_t* heads, size_t heads_len, uint32_t* prevs, size_t prevs_len,
                            uint32_t* nexts, size_t nexts_len, uint32_t* buckets,
                            size_t buckets_len, uint32_t mask, uint32_t node_id, uint32_t b) {
#ifdef LARECOMP_BLOOD
  return la_seg_link_node(heads, heads_len, prevs, prevs_len, nexts, nexts_len, buckets,
                          buckets_len, mask, node_id, b);
#else
  if (heads_len < kNumBuckets || b >= kNumBuckets || node_id == kInvalidNode) {
    return mask;
  }
  const uint64_t idx = node_id;
  if (idx >= prevs_len || idx >= nexts_len || idx >= buckets_len) {
    return mask;
  }
  const uint32_t head = heads[b];
  if (head != kInvalidNode &&
      (uint64_t(head) >= prevs_len || uint64_t(head) >= nexts_len ||
       uint64_t(head) >= buckets_len)) {
    return mask;
  }
  buckets[idx] = b;
  prevs[idx] = kInvalidNode;
  nexts[idx] = head;
  if (head != kInvalidNode) {
    prevs[head] = node_id;
  }
  heads[b] = node_id;
  return mask | (1u << b);
#endif
}

inline uint32_t SegUnlinkNode(uint32_t* heads, size_t heads_len, uint32_t* prevs, size_t prevs_len,
                              uint32_t* nexts, size_t nexts_len, const uint32_t* buckets,
                              size_t buckets_len, uint32_t mask, uint32_t node_id) {
#ifdef LARECOMP_BLOOD
  return la_seg_unlink_node(heads, heads_len, prevs, prevs_len, nexts, nexts_len, buckets,
                            buckets_len, mask, node_id);
#else
  if (heads_len < kNumBuckets || node_id == kInvalidNode) {
    return mask;
  }
  const uint64_t idx = node_id;
  if (idx >= prevs_len || idx >= nexts_len || idx >= buckets_len) {
    return mask;
  }
  const uint32_t b = buckets[idx];
  if (b >= kNumBuckets) {
    return mask;
  }
  const uint32_t p = prevs[idx];
  const uint32_t n = nexts[idx];
  if (p != kInvalidNode && uint64_t(p) >= nexts_len) {
    return mask;
  }
  if (n != kInvalidNode && uint64_t(n) >= prevs_len) {
    return mask;
  }
  if (p != kInvalidNode) {
    nexts[p] = n;
  } else {
    heads[b] = n;
    if (n == kInvalidNode) {
      mask &= ~(1u << b);
    }
  }
  if (n != kInvalidNode) {
    prevs[n] = p;
  }
  prevs[idx] = kInvalidNode;
  nexts[idx] = kInvalidNode;
  return mask;
#endif
}

// ---------------------------------------------------------------------------
// Independent scalar oracle.
// ---------------------------------------------------------------------------

uint64_t RefAlignUp256(uint64_t size) {
  const uint64_t rem = size & 255u;
  if (rem == 0) {
    return size;
  }
  if (size > 0xffffffffffffff00ull) {
    return 0;
  }
  return size + (kAlignment - rem);
}

uint32_t RefBucketForSize(uint64_t size) {
  const uint64_t units = size >> 8;
  if (units == 0) {
    return 0;
  }
  uint32_t highest = 0;
  for (uint32_t bit = 0; bit < 64; ++bit) {
    if ((units & (uint64_t(1) << bit)) != 0) {
      highest = bit;
    }
  }
  return std::min(highest, kNumBuckets - 1);
}

uint32_t RefStartBucketForAlloc(uint64_t aligned_size) {
  const uint32_t b = RefBucketForSize(aligned_size);
  const bool is_pow2 = aligned_size > 0 && (aligned_size & (aligned_size - 1)) == 0;
  if (is_pow2) {
    return b;
  }
  return b < kNumBuckets - 1 ? b + 1 : kNumBuckets - 1;
}

uint32_t RefPickBucket(uint32_t mask, uint32_t start_bucket) {
  for (uint32_t b = start_bucket; b < kNumBuckets; ++b) {
    if ((mask & (1u << b)) != 0) {
      return b;
    }
  }
  return kInvalidNode;
}

// Independent doubly-linked-list oracle: each bucket is an explicit vector
// with the head at index 0. It derives prev/next instead of storing them.
struct RefBuckets {
  std::array<std::vector<uint32_t>, kNumBuckets> lists;
  std::vector<uint32_t> bucket_of;
  std::vector<uint8_t> linked;

  void EnsureNode(uint32_t id) {
    if (bucket_of.size() <= id) {
      bucket_of.resize(id + 1, 0);
      linked.resize(id + 1, 0);
    }
  }

  void Link(uint32_t id, uint32_t b) {
    EnsureNode(id);
    assert(!linked[id]);
    linked[id] = 1;
    bucket_of[id] = b;
    lists[b].insert(lists[b].begin(), id);
  }

  void Unlink(uint32_t id) {
    assert(id < linked.size() && linked[id]);
    const uint32_t b = bucket_of[id];
    auto& list = lists[b];
    auto it = std::find(list.begin(), list.end(), id);
    assert(it != list.end());
    list.erase(it);
    linked[id] = 0;
  }

  bool IsLinked(uint32_t id) const { return id < linked.size() && linked[id] != 0; }
  uint32_t NodeBucket(uint32_t id) const { return bucket_of[id]; }

  uint32_t Head(uint32_t b) const {
    return lists[b].empty() ? kInvalidNode : lists[b].front();
  }

  uint32_t Prev(uint32_t id) const {
    if (!IsLinked(id)) {
      return kInvalidNode;
    }
    const auto& list = lists[bucket_of[id]];
    for (size_t i = 0; i < list.size(); ++i) {
      if (list[i] == id) {
        return i == 0 ? kInvalidNode : list[i - 1];
      }
    }
    return kInvalidNode;
  }

  uint32_t Next(uint32_t id) const {
    if (!IsLinked(id)) {
      return kInvalidNode;
    }
    const auto& list = lists[bucket_of[id]];
    for (size_t i = 0; i < list.size(); ++i) {
      if (list[i] == id) {
        return i + 1 == list.size() ? kInvalidNode : list[i + 1];
      }
    }
    return kInvalidNode;
  }

  uint32_t Mask() const {
    uint32_t mask = 0;
    for (uint32_t b = 0; b < kNumBuckets; ++b) {
      if (!lists[b].empty()) {
        mask |= 1u << b;
      }
    }
    return mask;
  }
};

bool VerifyBucketState(const RefBuckets& ref, const uint32_t* heads, size_t heads_len,
                       const uint32_t* prevs, size_t prevs_len, const uint32_t* nexts,
                       size_t nexts_len, const uint32_t* buckets, size_t buckets_len,
                       uint32_t mask, size_t node_count, const char* what) {
  if (heads_len < kNumBuckets) {
    std::fprintf(stderr, "%s: heads slice too short\n", what);
    return false;
  }
  if (mask != ref.Mask()) {
    std::fprintf(stderr, "%s: mask %#x != oracle %#x\n", what, mask, ref.Mask());
    return false;
  }
  for (uint32_t b = 0; b < kNumBuckets; ++b) {
    if (heads[b] != ref.Head(b)) {
      std::fprintf(stderr, "%s: head[%u] %u != oracle %u\n", what, b, heads[b], ref.Head(b));
      return false;
    }
  }
  for (uint32_t id = 0; id < node_count; ++id) {
    if (id >= prevs_len || id >= nexts_len || id >= buckets_len) {
      std::fprintf(stderr, "%s: node %u slices too short\n", what, id);
      return false;
    }
    if (ref.IsLinked(id)) {
      if (buckets[id] != ref.NodeBucket(id) || prevs[id] != ref.Prev(id) ||
          nexts[id] != ref.Next(id)) {
        std::fprintf(stderr,
                     "%s: node %u state (bucket=%u prev=%u next=%u) != oracle "
                     "(bucket=%u prev=%u next=%u)\n",
                     what, id, buckets[id], prevs[id], nexts[id], ref.NodeBucket(id),
                     ref.Prev(id), ref.Next(id));
        return false;
      }
    } else if (prevs[id] != kInvalidNode || nexts[id] != kInvalidNode) {
      std::fprintf(stderr, "%s: unlinked node %u has prev=%u next=%u\n", what, id, prevs[id],
                   nexts[id]);
      return false;
    }
  }
  return true;
}

bool TestScalars(std::mt19937& rng) {
  const uint64_t edges[] = {
      0,
      1,
      255,
      256,
      257,
      511,
      512,
      513,
      768,
      1024,
      uint64_t(1) << 20,
      uint64_t(1) << 39,
      0xfffffffffffffeffull,
      0xffffffffffffff00ull,
      0xffffffffffffff01ull,
      0xffffffffffffffffull,
  };
  for (uint64_t v : edges) {
    if (SegAlignUp256(v) != RefAlignUp256(v)) {
      std::fprintf(stderr, "align_up_256 mismatch for %#" PRIx64 ": got %#" PRIx64
                           ", expected %#" PRIx64 "\n",
                   v, SegAlignUp256(v), RefAlignUp256(v));
      return false;
    }
    if (SegBucketForSize(v) != RefBucketForSize(v)) {
      std::fprintf(stderr, "bucket_for_size mismatch for %#" PRIx64 "\n", v);
      return false;
    }
    if (SegStartBucketForAlloc(v) != RefStartBucketForAlloc(v)) {
      std::fprintf(stderr, "start_bucket_for_alloc mismatch for %#" PRIx64 "\n", v);
      return false;
    }
  }
  for (uint32_t i = 0; i < 20000; ++i) {
    const uint64_t v = (uint64_t(rng()) << 32) | rng();
    if (SegAlignUp256(v) != RefAlignUp256(v) || SegBucketForSize(v) != RefBucketForSize(v) ||
        SegStartBucketForAlloc(v) != RefStartBucketForAlloc(v)) {
      std::fprintf(stderr, "scalar mismatch for %#" PRIx64 "\n", v);
      return false;
    }
    const uint32_t mask = rng();
    const uint32_t start = rng() % (kNumBuckets + 4);
    if (SegPickBucket(mask, start) != RefPickBucket(mask, start)) {
      std::fprintf(stderr, "pick_bucket mismatch mask=%#x start=%u\n", mask, start);
      return false;
    }
  }
  return true;
}

bool TestListBounds() {
  std::array<uint32_t, kNumBuckets> heads;
  heads.fill(kInvalidNode);
  std::array<uint32_t, 2> prevs;
  prevs.fill(kInvalidNode);
  std::array<uint32_t, 2> nexts;
  nexts.fill(kInvalidNode);
  std::array<uint32_t, 2> buckets{};
  std::array<uint32_t, kNumBuckets - 1> short_heads;
  short_heads.fill(kInvalidNode);

  if (SegLinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                  nexts.size(), buckets.data(), buckets.size(), 0, 0, kNumBuckets) != 0 ||
      SegLinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                  nexts.size(), buckets.data(), buckets.size(), 0, 2, 0) != 0 ||
      SegLinkNode(short_heads.data(), short_heads.size(), prevs.data(), prevs.size(),
                  nexts.data(), nexts.size(), buckets.data(), buckets.size(), 0, 0, 0) != 0 ||
      SegUnlinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                    nexts.size(), buckets.data(), buckets.size(), 0, 2) != 0) {
    std::fprintf(stderr, "invalid link/unlink arguments were accepted\n");
    return false;
  }
  for (uint32_t b = 0; b < kNumBuckets; ++b) {
    if (heads[b] != kInvalidNode) {
      std::fprintf(stderr, "invalid link mutated heads[%u]\n", b);
      return false;
    }
  }
  if (prevs[0] != kInvalidNode || prevs[1] != kInvalidNode || nexts[0] != kInvalidNode ||
      nexts[1] != kInvalidNode) {
    std::fprintf(stderr, "invalid link/unlink mutated node arrays\n");
    return false;
  }

  const uint32_t m1 =
      SegLinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                  nexts.size(), buckets.data(), buckets.size(), 0, 0, 8);
  if (m1 != (1u << 8) || heads[8] != 0 || buckets[0] != 8 || prevs[0] != kInvalidNode ||
      nexts[0] != kInvalidNode) {
    std::fprintf(stderr, "link of first node failed\n");
    return false;
  }
  const uint32_t m2 =
      SegLinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                  nexts.size(), buckets.data(), buckets.size(), m1, 1, 8);
  if (m2 != (1u << 8) || heads[8] != 1 || nexts[1] != 0 || prevs[0] != 1) {
    std::fprintf(stderr, "link of second node failed\n");
    return false;
  }
  // Corrupt bucket value on a node: unlink must refuse without mutation.
  buckets[0] = kNumBuckets;
  if (SegUnlinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                    nexts.size(), buckets.data(), buckets.size(), m2, 0) != m2 ||
      heads[8] != 1 || prevs[0] != 1) {
    std::fprintf(stderr, "unlink accepted out-of-range bucket\n");
    return false;
  }
  buckets[0] = 8;
  const uint32_t m3 =
      SegUnlinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                    nexts.size(), buckets.data(), buckets.size(), m2, 0);
  if (m3 != (1u << 8) || heads[8] != 1 || prevs[1] != kInvalidNode || nexts[1] != kInvalidNode) {
    std::fprintf(stderr, "unlink of tail failed\n");
    return false;
  }
  const uint32_t m4 =
      SegUnlinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                    nexts.size(), buckets.data(), buckets.size(), m3, 1);
  if (m4 != 0 || heads[8] != kInvalidNode) {
    std::fprintf(stderr, "unlink of last node did not clear bucket bit\n");
    return false;
  }
  return true;
}

bool TestRandomizedLists(std::mt19937& rng) {
  constexpr uint32_t kNodeCount = 64;
  std::array<uint32_t, kNumBuckets> heads;
  heads.fill(kInvalidNode);
  std::vector<uint32_t> prevs(kNodeCount, kInvalidNode);
  std::vector<uint32_t> nexts(kNodeCount, kInvalidNode);
  std::vector<uint32_t> buckets(kNodeCount, 0);
  std::vector<uint32_t> list_of(kNodeCount, kInvalidNode);
  std::vector<uint32_t> pos_of(kNodeCount, kInvalidNode);
  RefBuckets ref;
  uint32_t mask = 0;
  uint32_t linked_count = 0;

  auto link_node = [&](uint32_t id, uint32_t b) {
    mask = SegLinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                       nexts.size(), buckets.data(), buckets.size(), mask, id, b);
    ref.Link(id, b);
    list_of[id] = b;
    ++linked_count;
  };
  auto unlink_node = [&](uint32_t id) {
    mask = SegUnlinkNode(heads.data(), heads.size(), prevs.data(), prevs.size(), nexts.data(),
                         nexts.size(), buckets.data(), buckets.size(), mask, id);
    ref.Unlink(id);
    list_of[id] = kInvalidNode;
    --linked_count;
  };

  for (uint32_t iter = 0; iter < 10000; ++iter) {
    const bool do_link = linked_count == 0 || (linked_count < kNodeCount && (rng() & 1) != 0);
    if (do_link) {
      uint32_t id = rng() % kNodeCount;
      while (list_of[id] != kInvalidNode) {
        id = (id + 1) % kNodeCount;
      }
      const uint32_t b = rng() % kNumBuckets;
      link_node(id, b);
    } else {
      uint32_t id = rng() % kNodeCount;
      while (list_of[id] == kInvalidNode) {
        id = (id + 1) % kNodeCount;
      }
      unlink_node(id);
    }

    if (!VerifyBucketState(ref, heads.data(), heads.size(), prevs.data(), prevs.size(),
                           nexts.data(), nexts.size(), buckets.data(), buckets.size(), mask,
                           kNodeCount, "randomized list")) {
      std::fprintf(stderr, "at iteration %u\n", iter);
      return false;
    }
    const uint32_t start = rng() % (kNumBuckets + 4);
    const uint32_t picked = SegPickBucket(mask, start);
    if (picked != RefPickBucket(mask, start)) {
      std::fprintf(stderr, "pick_bucket mismatch at iteration %u\n", iter);
      return false;
    }
    if (picked != kInvalidNode && heads[picked] != ref.Head(picked)) {
      std::fprintf(stderr, "pick_bucket head mismatch at iteration %u\n", iter);
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Randomized alloc/free/coalesce simulation against an exact oracle heap.
// ---------------------------------------------------------------------------

struct SimAllocation {
  bool valid = false;
  bool dedicated = false;
  uint64_t offset = 0;
  uint64_t length = 0;  // aligned length
  uint64_t size = 0;    // requested size
};

struct SimNode {
  uint64_t offset = 0;
  uint64_t length = 0;
};

// Actual implementation: uses the Blood FFI (or fallback) directly for every
// bucket/list operation, mirroring src/gpu/buffer_heap.cpp.
class SegSimHeap {
 public:
  explicit SegSimHeap(uint64_t page_size) : page_size_(page_size) {
    heads_.fill(kInvalidNode);
  }

  void Init() {
    const uint32_t id = AllocNode(0, page_size_);
    Link(id);
    free_by_start_[0] = id;
    free_by_end_[page_size_] = id;
  }

  SimAllocation Allocate(uint64_t size) {
    SimAllocation a;
    if (size == 0) {
      return a;
    }
    const uint64_t length = SegAlignUp256(size);
    if (length > page_size_) {
      a.valid = true;
      a.dedicated = true;
      a.offset = 0;
      a.length = length;
      a.size = size;
      return a;
    }
    const uint32_t id = FindFitNode(length);
    if (id == kInvalidNode) {
      return a;
    }
    const uint64_t offset = nodes_[id].offset;
    const uint64_t remaining = nodes_[id].length - length;
    Unlink(id);
    free_by_start_.erase(offset);
    if (remaining > 0) {
      nodes_[id].offset = offset + length;
      nodes_[id].length = remaining;
      Link(id);
      free_by_start_[nodes_[id].offset] = id;
    } else {
      free_by_end_.erase(offset + length);
      ReleaseNode(id);
    }
    a.valid = true;
    a.dedicated = false;
    a.offset = offset;
    a.length = length;
    a.size = size;
    return a;
  }

  void Free(const SimAllocation& a) {
    if (!a.valid || a.dedicated) {
      return;
    }
    const uint64_t start = a.offset;
    const uint64_t end = a.offset + a.length;
    uint32_t left_id = kInvalidNode;
    uint32_t right_id = kInvalidNode;
    if (auto it = free_by_end_.find(start); it != free_by_end_.end()) {
      left_id = it->second;
    }
    if (auto it = free_by_start_.find(end); it != free_by_start_.end()) {
      right_id = it->second;
    }

    if (left_id != kInvalidNode && right_id != kInvalidNode) {
      const uint64_t right_end = nodes_[right_id].offset + nodes_[right_id].length;
      Unlink(left_id);
      Unlink(right_id);
      free_by_end_.erase(start);
      free_by_start_.erase(end);
      nodes_[left_id].length = right_end - nodes_[left_id].offset;
      free_by_end_[right_end] = left_id;
      ReleaseNode(right_id);
      Link(left_id);
      return;
    }
    if (left_id != kInvalidNode) {
      Unlink(left_id);
      free_by_end_.erase(start);
      nodes_[left_id].length = end - nodes_[left_id].offset;
      free_by_end_[end] = left_id;
      Link(left_id);
      return;
    }
    if (right_id != kInvalidNode) {
      const uint64_t right_end = nodes_[right_id].offset + nodes_[right_id].length;
      Unlink(right_id);
      free_by_start_.erase(end);
      nodes_[right_id].offset = start;
      nodes_[right_id].length = right_end - start;
      free_by_start_[start] = right_id;
      Link(right_id);
      return;
    }
    const uint32_t id = AllocNode(start, a.length);
    Link(id);
    free_by_start_[start] = id;
    free_by_end_[end] = id;
  }

  uint32_t mask() const { return mask_; }
  const std::array<uint32_t, kNumBuckets>& heads() const { return heads_; }
  const std::vector<uint32_t>& prevs() const { return prevs_; }
  const std::vector<uint32_t>& nexts() const { return nexts_; }
  const std::vector<uint32_t>& buckets() const { return buckets_; }
  const std::vector<SimNode>& nodes() const { return nodes_; }
  const std::map<uint64_t, uint32_t>& free_by_start() const { return free_by_start_; }
  const std::map<uint64_t, uint32_t>& free_by_end() const { return free_by_end_; }
  uint64_t page_size() const { return page_size_; }

 private:
  uint32_t AllocNode(uint64_t offset, uint64_t length) {
    uint32_t id;
    if (!free_node_ids_.empty()) {
      id = free_node_ids_.back();
      free_node_ids_.pop_back();
    } else {
      id = uint32_t(nodes_.size());
      nodes_.push_back(SimNode{});
      prevs_.push_back(kInvalidNode);
      nexts_.push_back(kInvalidNode);
      buckets_.push_back(0);
    }
    nodes_[id].offset = offset;
    nodes_[id].length = length;
    prevs_[id] = kInvalidNode;
    nexts_[id] = kInvalidNode;
    buckets_[id] = SegBucketForSize(length);
    return id;
  }

  void ReleaseNode(uint32_t id) { free_node_ids_.push_back(id); }

  void Link(uint32_t id) {
    const uint32_t b = SegBucketForSize(nodes_[id].length);
    mask_ = SegLinkNode(heads_.data(), heads_.size(), prevs_.data(), prevs_.size(),
                        nexts_.data(), nexts_.size(), buckets_.data(), buckets_.size(), mask_, id,
                        b);
  }

  void Unlink(uint32_t id) {
    mask_ = SegUnlinkNode(heads_.data(), heads_.size(), prevs_.data(), prevs_.size(),
                          nexts_.data(), nexts_.size(), buckets_.data(), buckets_.size(), mask_,
                          id);
  }

  uint32_t FindFitNode(uint64_t length) const {
    const uint32_t b = SegBucketForSize(length);
    const bool exact_pow2 = (length & (length - 1)) == 0;
    const uint32_t start_b = SegStartBucketForAlloc(length);
    const uint32_t picked = SegPickBucket(mask_, start_b);
    if (picked != kInvalidNode) {
      return heads_[picked];
    }
    if (!exact_pow2 && (mask_ & (1u << b)) != 0) {
      for (uint32_t id = heads_[b]; id != kInvalidNode; id = nexts_[id]) {
        if (nodes_[id].length >= length) {
          return id;
        }
      }
    }
    return kInvalidNode;
  }

  uint64_t page_size_;
  std::array<uint32_t, kNumBuckets> heads_;
  std::vector<uint32_t> prevs_;
  std::vector<uint32_t> nexts_;
  std::vector<uint32_t> buckets_;
  std::vector<SimNode> nodes_;
  std::vector<uint32_t> free_node_ids_;
  std::map<uint64_t, uint32_t> free_by_start_;
  std::map<uint64_t, uint32_t> free_by_end_;
  uint32_t mask_ = 0;
};

// Oracle implementation: same allocator policy over explicit vector lists and
// independent scalar formulas.
class RefSimHeap {
 public:
  explicit RefSimHeap(uint64_t page_size) : page_size_(page_size) {}

  void Init() {
    const uint32_t id = AllocNode(0, page_size_);
    Link(id);
    free_by_start_[0] = id;
    free_by_end_[page_size_] = id;
  }

  SimAllocation Allocate(uint64_t size) {
    SimAllocation a;
    if (size == 0) {
      return a;
    }
    const uint64_t length = RefAlignUp256(size);
    if (length > page_size_) {
      a.valid = true;
      a.dedicated = true;
      a.offset = 0;
      a.length = length;
      a.size = size;
      return a;
    }
    const uint32_t id = FindFitNode(length);
    if (id == kInvalidNode) {
      return a;
    }
    const uint64_t offset = nodes_[id].offset;
    const uint64_t remaining = nodes_[id].length - length;
    Unlink(id);
    free_by_start_.erase(offset);
    if (remaining > 0) {
      nodes_[id].offset = offset + length;
      nodes_[id].length = remaining;
      Link(id);
      free_by_start_[nodes_[id].offset] = id;
    } else {
      free_by_end_.erase(offset + length);
      ReleaseNode(id);
    }
    a.valid = true;
    a.dedicated = false;
    a.offset = offset;
    a.length = length;
    a.size = size;
    return a;
  }

  void Free(const SimAllocation& a) {
    if (!a.valid || a.dedicated) {
      return;
    }
    const uint64_t start = a.offset;
    const uint64_t end = a.offset + a.length;
    uint32_t left_id = kInvalidNode;
    uint32_t right_id = kInvalidNode;
    if (auto it = free_by_end_.find(start); it != free_by_end_.end()) {
      left_id = it->second;
    }
    if (auto it = free_by_start_.find(end); it != free_by_start_.end()) {
      right_id = it->second;
    }
    if (left_id != kInvalidNode && right_id != kInvalidNode) {
      const uint64_t right_end = nodes_[right_id].offset + nodes_[right_id].length;
      Unlink(left_id);
      Unlink(right_id);
      free_by_end_.erase(start);
      free_by_start_.erase(end);
      nodes_[left_id].length = right_end - nodes_[left_id].offset;
      free_by_end_[right_end] = left_id;
      ReleaseNode(right_id);
      Link(left_id);
      return;
    }
    if (left_id != kInvalidNode) {
      Unlink(left_id);
      free_by_end_.erase(start);
      nodes_[left_id].length = end - nodes_[left_id].offset;
      free_by_end_[end] = left_id;
      Link(left_id);
      return;
    }
    if (right_id != kInvalidNode) {
      const uint64_t right_end = nodes_[right_id].offset + nodes_[right_id].length;
      Unlink(right_id);
      free_by_start_.erase(end);
      nodes_[right_id].offset = start;
      nodes_[right_id].length = right_end - start;
      free_by_start_[start] = right_id;
      Link(right_id);
      return;
    }
    const uint32_t id = AllocNode(start, a.length);
    Link(id);
    free_by_start_[start] = id;
    free_by_end_[end] = id;
  }

  const RefBuckets& buckets_ref() const { return ref_; }
  const std::vector<SimNode>& nodes() const { return nodes_; }
  const std::map<uint64_t, uint32_t>& free_by_start() const { return free_by_start_; }
  const std::map<uint64_t, uint32_t>& free_by_end() const { return free_by_end_; }

 private:
  uint32_t AllocNode(uint64_t offset, uint64_t length) {
    uint32_t id;
    if (!free_node_ids_.empty()) {
      id = free_node_ids_.back();
      free_node_ids_.pop_back();
    } else {
      id = uint32_t(nodes_.size());
      nodes_.push_back(SimNode{});
    }
    ref_.EnsureNode(id);
    nodes_[id].offset = offset;
    nodes_[id].length = length;
    return id;
  }

  void ReleaseNode(uint32_t id) { free_node_ids_.push_back(id); }

  void Link(uint32_t id) { ref_.Link(id, RefBucketForSize(nodes_[id].length)); }
  void Unlink(uint32_t id) { ref_.Unlink(id); }

  uint32_t FindFitNode(uint64_t length) const {
    const uint32_t b = RefBucketForSize(length);
    const bool exact_pow2 = (length & (length - 1)) == 0;
    const uint32_t start_b = RefStartBucketForAlloc(length);
    const uint32_t mask = ref_.Mask();
    const uint32_t picked = RefPickBucket(mask, start_b);
    if (picked != kInvalidNode) {
      return ref_.Head(picked);
    }
    if (!exact_pow2 && (mask & (1u << b)) != 0) {
      for (uint32_t id = ref_.Head(b); id != kInvalidNode; id = ref_.Next(id)) {
        if (nodes_[id].length >= length) {
          return id;
        }
      }
    }
    return kInvalidNode;
  }

  uint64_t page_size_;
  RefBuckets ref_;
  std::vector<SimNode> nodes_;
  std::vector<uint32_t> free_node_ids_;
  std::map<uint64_t, uint32_t> free_by_start_;
  std::map<uint64_t, uint32_t> free_by_end_;
};

// Independent structural invariants on the actual heap: no overlapping live
// allocations and fully coalesced free intervals summing to the page size.
bool VerifyHeapInvariants(const SegSimHeap& heap,
                          const std::vector<std::pair<uint64_t, uint64_t>>& live,
                          const char* what) {
  const uint64_t page_size = heap.page_size();
  std::vector<std::pair<uint64_t, uint64_t>> live_sorted = live;
  std::sort(live_sorted.begin(), live_sorted.end());
  uint64_t live_bytes = 0;
  uint64_t cursor = 0;
  for (const auto& [offset, length] : live_sorted) {
    if (length == 0 || offset % kAlignment != 0 || length % kAlignment != 0 ||
        offset > page_size || length > page_size - offset) {
      std::fprintf(stderr, "%s: invalid live range offset=%" PRIu64 " length=%" PRIu64 "\n", what,
                   offset, length);
      return false;
    }
    if (offset < cursor) {
      std::fprintf(stderr, "%s: overlapping live ranges at %" PRIu64 "\n", what, offset);
      return false;
    }
    cursor = offset + length;
    live_bytes += length;
  }

  std::vector<std::pair<uint64_t, uint64_t>> free_ranges;
  const auto& nodes = heap.nodes();
  const auto& prevs = heap.prevs();
  const auto& nexts = heap.nexts();
  const auto& buckets = heap.buckets();
  for (uint32_t b = 0; b < kNumBuckets; ++b) {
    uint32_t prev = kInvalidNode;
    uint32_t id = heap.heads()[b];
    while (id != kInvalidNode) {
      if (id >= nodes.size()) {
        std::fprintf(stderr, "%s: bucket %u has out-of-range node %u\n", what, b, id);
        return false;
      }
      if (prevs[id] != prev) {
        std::fprintf(stderr, "%s: bucket %u node %u prev mismatch\n", what, b, id);
        return false;
      }
      if (nexts[id] != kInvalidNode && nexts[id] >= nodes.size()) {
        std::fprintf(stderr, "%s: bucket %u node %u next out of range\n", what, b, id);
        return false;
      }
      if (buckets[id] != b) {
        std::fprintf(stderr, "%s: bucket %u node %u stored bucket %u\n", what, b, id, buckets[id]);
        return false;
      }
      const auto& n = nodes[id];
      if (n.length == 0 || n.offset % kAlignment != 0 || n.length % kAlignment != 0 ||
          n.offset > page_size || n.length > page_size - n.offset) {
        std::fprintf(stderr, "%s: invalid free node %u offset=%" PRIu64 " length=%" PRIu64 "\n",
                     what, id, n.offset, n.length);
        return false;
      }
      if (RefBucketForSize(n.length) != b) {
        std::fprintf(stderr, "%s: free node %u wrong bucket %u\n", what, id, b);
        return false;
      }
      free_ranges.emplace_back(n.offset, n.length);
      prev = id;
      id = nexts[id];
    }
  }

  const uint32_t expected_mask = [&] {
    uint32_t m = 0;
    for (uint32_t b = 0; b < kNumBuckets; ++b) {
      if (heap.heads()[b] != kInvalidNode) {
        m |= 1u << b;
      }
    }
    return m;
  }();
  if (heap.mask() != expected_mask) {
    std::fprintf(stderr, "%s: mask %#x != heads mask %#x\n", what, heap.mask(), expected_mask);
    return false;
  }

  std::sort(free_ranges.begin(), free_ranges.end());
  uint64_t free_bytes = 0;
  for (size_t i = 0; i < free_ranges.size(); ++i) {
    if (i > 0 && free_ranges[i].first <= free_ranges[i - 1].first + free_ranges[i - 1].second) {
      std::fprintf(stderr, "%s: adjacent or overlapping free ranges at %" PRIu64 "\n", what,
                   free_ranges[i].first);
      return false;
    }
    free_bytes += free_ranges[i].second;
  }
  if (free_bytes + live_bytes != page_size) {
    std::fprintf(stderr, "%s: free %" PRIu64 " + live %" PRIu64 " != page %" PRIu64 "\n", what,
                 free_bytes, live_bytes, page_size);
    return false;
  }
  if (heap.free_by_start().size() != free_ranges.size() ||
      heap.free_by_end().size() != free_ranges.size()) {
    std::fprintf(stderr, "%s: boundary map sizes [%" PRIu64 ", %" PRIu64 "] != free count %zu\n",
                 what, uint64_t(heap.free_by_start().size()), uint64_t(heap.free_by_end().size()),
                 free_ranges.size());
    return false;
  }
  for (const auto& [offset, length] : free_ranges) {
    auto it_start = heap.free_by_start().find(offset);
    auto it_end = heap.free_by_end().find(offset + length);
    if (it_start == heap.free_by_start().end() || it_end == heap.free_by_end().end() ||
        it_start->second != it_end->second) {
      std::fprintf(stderr, "%s: missing or mismatched boundary map entry at %" PRIu64 "\n", what,
                   offset);
      return false;
    }
  }
  return true;
}

bool VerifyHeapAgainstRef(const SegSimHeap& heap, const RefSimHeap& ref, const char* what) {
  if (!VerifyBucketState(ref.buckets_ref(), heap.heads().data(), heap.heads().size(),
                         heap.prevs().data(), heap.prevs().size(), heap.nexts().data(),
                         heap.nexts().size(), heap.buckets().data(), heap.buckets().size(),
                         heap.mask(), heap.nodes().size(), what)) {
    return false;
  }
  if (heap.nodes().size() != ref.nodes().size()) {
    std::fprintf(stderr, "%s: node count %zu != oracle %zu\n", what, heap.nodes().size(),
                 ref.nodes().size());
    return false;
  }
  for (uint32_t id = 0; id < ref.nodes().size(); ++id) {
    if (ref.buckets_ref().IsLinked(id)) {
      if (heap.nodes()[id].offset != ref.nodes()[id].offset ||
          heap.nodes()[id].length != ref.nodes()[id].length) {
        std::fprintf(stderr, "%s: free node %u range mismatch\n", what, id);
        return false;
      }
    }
  }
  if (heap.free_by_start() != ref.free_by_start() || heap.free_by_end() != ref.free_by_end()) {
    std::fprintf(stderr, "%s: boundary maps differ from oracle\n", what);
    return false;
  }
  return true;
}

bool TestRandomizedHeap(std::mt19937& rng, uint64_t page_size, uint32_t operations,
                        uint32_t reset_period) {
  SegSimHeap heap(page_size);
  RefSimHeap ref(page_size);
  heap.Init();
  ref.Init();
  std::vector<SimAllocation> live;
  std::vector<std::pair<uint64_t, uint64_t>> live_ranges;

  if (!VerifyHeapInvariants(heap, live_ranges, "heap init") ||
      !VerifyHeapAgainstRef(heap, ref, "heap init")) {
    return false;
  }

  auto free_all = [&]() -> bool {
    while (!live.empty()) {
      const SimAllocation a = live.back();
      live.pop_back();
      heap.Free(a);
      ref.Free(a);
      if (!a.dedicated) {
        auto it = std::find(live_ranges.begin(), live_ranges.end(),
                            std::make_pair(a.offset, a.length));
        if (it == live_ranges.end()) {
          std::fprintf(stderr, "live range tracking lost offset %" PRIu64 "\n", a.offset);
          return false;
        }
        live_ranges.erase(it);
      }
      if (!VerifyHeapInvariants(heap, live_ranges, "heap free-all") ||
          !VerifyHeapAgainstRef(heap, ref, "heap free-all")) {
        return false;
      }
    }
    if (heap.mask() != (1u << SegBucketForSize(page_size)) || heap.heads()[SegBucketForSize(page_size)] == kInvalidNode) {
      std::fprintf(stderr, "page did not coalesce to one full-page free block\n");
      return false;
    }
    const uint32_t id = heap.heads()[SegBucketForSize(page_size)];
    if (heap.nodes()[id].offset != 0 || heap.nodes()[id].length != page_size) {
      std::fprintf(stderr, "coalesced block offset=%" PRIu64 " length=%" PRIu64 " != full page\n",
                   heap.nodes()[id].offset, heap.nodes()[id].length);
      return false;
    }
    return true;
  };

  for (uint32_t op = 0; op < operations; ++op) {
    if (reset_period != 0 && op != 0 && op % reset_period == 0) {
      if (!free_all()) {
        std::fprintf(stderr, "reset failed at op %u\n", op);
        return false;
      }
      continue;
    }
    const bool do_alloc = live.empty() || (rng() % 100) < 62;
    if (do_alloc) {
      uint64_t size;
      const uint32_t kind = rng() % 100;
      if (kind < 40) {
        size = 1 + (rng() % 4096);
      } else if (kind < 70) {
        size = 1 + (rng() % 65536);
      } else if (kind < 90) {
        size = 1 + (rng() % (page_size / 4));
      } else if (kind < 97) {
        size = 1 + (rng() % page_size);
      } else {
        size = page_size + 1 + (rng() % (page_size));
      }
      const SimAllocation got = heap.Allocate(size);
      const SimAllocation exp = ref.Allocate(size);
      if (got.valid != exp.valid || got.dedicated != exp.dedicated ||
          got.offset != exp.offset || got.length != exp.length || got.size != exp.size) {
        std::fprintf(stderr,
                     "allocate(%" PRIu64 ") mismatch at op %u: got(valid=%d ded=%d off=%" PRIu64
                     " len=%" PRIu64 ") exp(valid=%d ded=%d off=%" PRIu64 " len=%" PRIu64 ")\n",
                     size, op, int(got.valid), int(got.dedicated), got.offset, got.length,
                     int(exp.valid), int(exp.dedicated), exp.offset, exp.length);
        return false;
      }
      if (got.valid) {
        live.push_back(got);
        if (!got.dedicated) {
          live_ranges.emplace_back(got.offset, got.length);
        }
      }
    } else {
      const size_t idx = rng() % live.size();
      const SimAllocation a = live[idx];
      live.erase(live.begin() + idx);
      heap.Free(a);
      ref.Free(a);
      if (!a.dedicated) {
        auto it = std::find(live_ranges.begin(), live_ranges.end(),
                            std::make_pair(a.offset, a.length));
        if (it == live_ranges.end()) {
          std::fprintf(stderr, "live range tracking lost offset %" PRIu64 " at op %u\n", a.offset,
                       op);
          return false;
        }
        live_ranges.erase(it);
      }
    }
    if (!VerifyHeapInvariants(heap, live_ranges, "heap op") ||
        !VerifyHeapAgainstRef(heap, ref, "heap op")) {
      std::fprintf(stderr, "at op %u (live=%zu)\n", op, live.size());
      return false;
    }
  }
  return free_all();
}

bool TestDeterministicCoalesce() {
  constexpr uint64_t kPage = 4096;
  SegSimHeap heap(kPage);
  RefSimHeap ref(kPage);
  heap.Init();
  ref.Init();

  auto alloc = [&](uint64_t size) {
    const SimAllocation a = heap.Allocate(size);
    const SimAllocation b = ref.Allocate(size);
    if (a.valid != b.valid || a.offset != b.offset || a.length != b.length) {
      std::fprintf(stderr, "deterministic allocate mismatch\n");
      return SimAllocation{};
    }
    return a;
  };
  auto free_alloc = [&](const SimAllocation& a) {
    heap.Free(a);
    ref.Free(a);
  };

  // Split the 4096-byte page into four 1024-byte allocations.
  const SimAllocation a0 = alloc(1024);
  const SimAllocation a1 = alloc(1024);
  const SimAllocation a2 = alloc(1024);
  const SimAllocation a3 = alloc(1024);
  if (!a0.valid || !a1.valid || !a2.valid || !a3.valid || a0.offset != 0 ||
      a1.offset != 1024 || a2.offset != 2048 || a3.offset != 3072) {
    std::fprintf(stderr, "page split offsets wrong\n");
    return false;
  }
  // Free middle pair in opposite orders: right-only, left-only, then both
  // coalesce back to a single contiguous free range.
  free_alloc(a2);
  free_alloc(a1);
  free_alloc(a3);
  // Freeing a0 restores the full page as a single free block.
  free_alloc(a0);
  if (heap.mask() != (1u << SegBucketForSize(kPage)) ||
      heap.heads()[SegBucketForSize(kPage)] == kInvalidNode) {
    std::fprintf(stderr, "deterministic coalesce did not restore full page\n");
    return false;
  }
  const uint32_t id = heap.heads()[SegBucketForSize(kPage)];
  if (heap.nodes()[id].offset != 0 || heap.nodes()[id].length != kPage) {
    std::fprintf(stderr, "deterministic coalesce range wrong\n");
    return false;
  }
  // Alignment: request 1 byte returns 256 bytes aligned.
  const SimAllocation aligned = alloc(1);
  if (!aligned.valid || aligned.offset != 0 || aligned.length != 256) {
    std::fprintf(stderr, "1-byte allocation was not aligned to 256 bytes\n");
    return false;
  }
  return VerifyHeapInvariants(heap, {{aligned.offset, aligned.length}}, "det coalesce") &&
         VerifyHeapAgainstRef(heap, ref, "det coalesce");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 1) {
    std::fprintf(stderr, "Usage: %s\n", argv[0]);
    return 2;
  }
  std::mt19937 rng(0x5E6A110Cu);
  if (!TestScalars(rng)) {
    return 1;
  }
  if (!TestListBounds()) {
    return 1;
  }
  if (!TestRandomizedLists(rng)) {
    return 1;
  }
  if (!TestDeterministicCoalesce()) {
    return 1;
  }
  if (!TestRandomizedHeap(rng, 1ull << 20, 6000, 512)) {
    return 1;
  }
  if (!TestRandomizedHeap(rng, 4ull << 20, 4000, 400)) {
    return 1;
  }
#ifdef LARECOMP_BLOOD
  const char* impl = "Blood";
#else
  const char* impl = "C++ fallback";
#endif
  std::printf("Segregated allocator %s matches reference on all scalar, list, alignment, "
              "coalescing and randomized checks\n",
              impl);
  return 0;
}
