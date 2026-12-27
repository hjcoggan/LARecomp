#pragma once
// ===========================================================================
// MCLA GPU renderer -- index of guest memory regions
// ===========================================================================
// The regions of guest physical memory a cache holds copies of, found by exact
// range and by overlap with a written range. Regions may overlap each other --
// one vertex buffer seen through two fetch extents, several index ranges of one
// buffer -- so the overlap search uses a flat contiguous augmented B+ tree
// keyed by (start, id) with exact inclusive max_end = max(start + length - 1)
// maintained on both Insert and Remove. This keeps giant regions (live or
// evicted) from widening overlap scans and avoids 32-bit wraparound at 4 GiB.
//
// Ids are small integers, reused after Remove, so a cache can keep its own
// per-region state in a plain vector indexed by id.
//
// The exact index is an open-addressing table (linear probing, power-of-two
// size, at most half full): a lookup on the draw path costs one cache line. A
// region never wraps the 32-bit space (start + length <= 2^32, length > 0), so
// the two keys the table reserves (start 0xFFFFFFFF with length 0xFFFFFFFF or
// 0xFFFFFFFE) never name one. Zero-length regions are still safe for Find and
// Remove and never report overlaps.
//
// Threading: one thread (the render thread).
// ===========================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

namespace mcla::gpu {

class RegionIndex {
 public:
  using Id = uint32_t;
  static constexpr Id kNone = UINT32_MAX;

  struct Region {
    uint32_t start = 0;
    uint32_t length = 0;
  };

  Id Find(uint32_t start, uint32_t length) const;
  // A region with this exact range must not exist yet.
  Id Insert(uint32_t start, uint32_t length);
  void Remove(Id id);
  void Clear();

  const Region& region(Id id) const { return regions_[id]; }
  size_t size() const { return exact_count_; }
  // One past the largest id ever handed out: the size a per-id vector needs.
  size_t id_bound() const { return regions_.size(); }

  // Calls fn(id) for every region that shares at least one byte with
  // [start, start + length).
  template <typename Fn>
  void ForEachOverlap(uint32_t start, uint32_t length, Fn&& fn) const {
    if (length == 0 || height_ == 0) {
      return;
    }
    const uint32_t q_end_inc = EndInc(start, length);
    if (height_ == 1) {
      ScanLeaf(root_, start, q_end_inc, fn);
      return;
    }
    if (height_ == 2) {
      ScanLevel2(root_, start, q_end_inc, fn);
      return;
    }
    if (height_ == 3) {
      const InternalNode& root = internals_[root_];
      const uint32_t count = root.count;
      const uint32_t* ms = root.min_start;
      const uint32_t* me = root.max_end;
      const uint32_t* ch = root.child;
      for (uint32_t i = 0; i < count; ++i) {
        if (ms[i] > q_end_inc) {
          break;
        }
        if (OverlapsInc(ms[i], me[i], start, q_end_inc)) {
          ScanLevel2(ch[i], start, q_end_inc, fn);
        }
      }
      return;
    }
    VisitInternal(root_, height_, start, q_end_inc, fn);
  }

 private:
  static constexpr uint32_t kBranch = 32;
  static constexpr uint32_t kMinBranch = 16;

  struct LeafNode {
    uint32_t start[kBranch];
    uint32_t end_inc[kBranch];
    uint32_t id[kBranch];
    uint32_t count = 0;
  };

  struct InternalNode {
    uint32_t min_start[kBranch];
    uint32_t max_end[kBranch];
    uint32_t child[kBranch];
    uint32_t min_id[kBranch];
    uint32_t count = 0;
  };

  static uint32_t ChildPosition(const InternalNode& node, uint32_t start, Id id);

  struct ChildSummary {
    uint32_t min_start = 0;
    uint32_t min_id = 0;
    uint32_t max_end = 0;
  };

  struct InsertResult {
    bool split = false;
    uint32_t right_node = kNone;
    ChildSummary left_summary;
    ChildSummary right_summary;
  };

  template <typename Fn>
  void ScanLeaf(uint32_t leaf_idx, uint32_t q_start, uint32_t q_end_inc, Fn&& fn) const {
    const LeafNode& leaf = leaves_[leaf_idx];
    const uint32_t count = leaf.count;
    const uint32_t* s = leaf.start;
    const uint32_t* e = leaf.end_inc;
    const uint32_t* ids = leaf.id;
    for (uint32_t i = 0; i < count; ++i) {
      if (s[i] > q_end_inc) {
        break;
      }
      if (OverlapsInc(s[i], e[i], q_start, q_end_inc)) {
        fn(ids[i]);
      }
    }
  }

  template <typename Fn>
  void ScanLevel2(uint32_t node_idx, uint32_t q_start, uint32_t q_end_inc, Fn&& fn) const {
    const InternalNode& node = internals_[node_idx];
    const uint32_t count = node.count;
    const uint32_t* ms = node.min_start;
    const uint32_t* me = node.max_end;
    const uint32_t* ch = node.child;
    for (uint32_t i = 0; i < count; ++i) {
      if (ms[i] > q_end_inc) {
        break;
      }
      if (OverlapsInc(ms[i], me[i], q_start, q_end_inc)) {
        ScanLeaf(ch[i], q_start, q_end_inc, fn);
      }
    }
  }

  template <typename Fn>
  void VisitInternal(uint32_t root_idx, uint32_t root_height, uint32_t q_start,
                     uint32_t q_end_inc, Fn&& fn) const {
    struct Frame {
      uint32_t node;
      uint32_t height;
      uint32_t idx;
    };
    Frame stack[12];
    int sp = 0;
    stack[sp++] = Frame{root_idx, root_height, 0};
    while (sp > 0) {
      Frame& top = stack[sp - 1];
      const InternalNode& node = internals_[top.node];
      if (top.idx >= node.count || node.min_start[top.idx] > q_end_inc) {
        --sp;
        continue;
      }
      const uint32_t i = top.idx++;
      if (OverlapsInc(node.min_start[i], node.max_end[i], q_start, q_end_inc)) {
        if (top.height == 2) {
          ScanLeaf(node.child[i], q_start, q_end_inc, fn);
        } else {
          stack[sp++] = Frame{node.child[i], top.height - 1, 0};
        }
      }
    }
  }

  static uint64_t Key(uint32_t start, uint32_t length) {
    return (uint64_t(start) << 32) | length;
  }

  static bool KeyLess(uint32_t a_start, uint32_t a_id, uint32_t b_start, uint32_t b_id) {
#ifdef LARECOMP_BLOOD
    return la_itree_key_less(a_start, a_id, b_start, b_id);
#else
    return a_start < b_start || (a_start == b_start && a_id < b_id);
#endif
  }

  static uint32_t EndInc(uint32_t start, uint32_t length) {
#ifdef LARECOMP_BLOOD
    return length == 0 ? UINT32_MAX : la_itree_end_inc(start, length);
#else
    const uint32_t rem = UINT32_MAX - start;
    return (length - 1 <= rem) ? (start + (length - 1)) : UINT32_MAX;
#endif
  }

  static bool OverlapsInc(uint32_t r_start, uint32_t r_end_inc, uint32_t q_start,
                          uint32_t q_end_inc) {
#ifdef LARECOMP_BLOOD
    // Sorted scans already checked the start. Reject expired ranges before
    // crossing the Blood ABI, especially for sparse invalidations.
    if (r_end_inc < q_start) {
      return false;
    }
    return la_itree_overlaps_inc(r_start, r_end_inc, q_start, q_end_inc);
#else
    return r_start <= q_end_inc && r_end_inc >= q_start;
#endif
  }

  struct Slot {
    uint64_t key;
    Id id;
  };
  static constexpr uint64_t kEmptyKey = ~0ull;
  static constexpr uint64_t kTombstoneKey = ~0ull - 1;
  // Fibonacci hashing: the top bits of key * 2^64/phi.
  size_t Home(uint64_t key) const { return size_t((key * 0x9E3779B97F4A7C15ull) >> shift_); }
  // The slot holding `key`, or SIZE_MAX.
  size_t FindSlot(uint64_t key) const;
  void Rehash(size_t capacity);

  uint32_t AllocLeaf();
  void FreeLeaf(uint32_t idx);
  uint32_t AllocInternal();
  void FreeInternal(uint32_t idx);
  ChildSummary SummarizeLeaf(uint32_t idx) const;
  ChildSummary SummarizeInternal(uint32_t idx) const;
  void TreeInsert(uint32_t start, uint32_t end_inc, Id id);
  InsertResult InsertNode(uint32_t node_idx, uint32_t height, uint32_t start, uint32_t end_inc,
                          Id id, uint32_t old_max_end);
  void TreeRemove(uint32_t start, Id id);
  bool RemoveNode(uint32_t node_idx, uint32_t height, uint32_t start, Id id,
                  ChildSummary* out_summary);
  void FixUnderflow(InternalNode& parent, uint32_t child_pos, uint32_t child_height);

  std::vector<Region> regions_;
  std::vector<Id> free_;
  std::vector<Slot> slots_;  // empty until the first Insert
  uint32_t shift_ = 64;      // 64 - log2(slots_.size())
  size_t exact_count_ = 0;
  size_t tombstones_ = 0;

  std::vector<LeafNode> leaves_;
  std::vector<uint32_t> free_leaves_;
  std::vector<InternalNode> internals_;
  std::vector<uint32_t> free_internals_;
  uint32_t root_ = kNone;
  uint32_t height_ = 0;
};

}  // namespace mcla::gpu
