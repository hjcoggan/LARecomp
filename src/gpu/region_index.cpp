// MCLA GPU renderer -- index of guest memory regions. See region_index.h.

#include "region_index.h"

#include <algorithm>
#include <bit>
#include <cassert>

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

namespace mcla::gpu {

size_t RegionIndex::FindSlot(uint64_t key) const {
  if (slots_.empty()) {
    return SIZE_MAX;
  }
  const size_t mask = slots_.size() - 1;
  // At most half full, tombstones included: the probe always meets an empty slot.
  for (size_t i = Home(key);; i = (i + 1) & mask) {
    const Slot& s = slots_[i];
    if (s.key == key) {
      return i;
    }
    if (s.key == kEmptyKey) {
      return SIZE_MAX;
    }
  }
}

void RegionIndex::Rehash(size_t capacity) {
  std::vector<Slot> old = std::move(slots_);
  slots_.assign(capacity, Slot{kEmptyKey, kNone});
  shift_ = uint32_t(64 - std::countr_zero(capacity));
  tombstones_ = 0;
  const size_t mask = capacity - 1;
  for (const Slot& s : old) {
    if (s.key == kEmptyKey || s.key == kTombstoneKey) {
      continue;
    }
    size_t i = Home(s.key);
    while (slots_[i].key != kEmptyKey) {
      i = (i + 1) & mask;
    }
    slots_[i] = s;
  }
}

uint32_t RegionIndex::AllocLeaf() {
  if (!free_leaves_.empty()) {
    const uint32_t idx = free_leaves_.back();
    free_leaves_.pop_back();
    leaves_[idx].count = 0;
    return idx;
  }
  const uint32_t idx = uint32_t(leaves_.size());
  leaves_.emplace_back();
  return idx;
}

void RegionIndex::FreeLeaf(uint32_t idx) {
  free_leaves_.push_back(idx);
}

uint32_t RegionIndex::AllocInternal() {
  if (!free_internals_.empty()) {
    const uint32_t idx = free_internals_.back();
    free_internals_.pop_back();
    internals_[idx].count = 0;
    return idx;
  }
  const uint32_t idx = uint32_t(internals_.size());
  internals_.emplace_back();
  return idx;
}

void RegionIndex::FreeInternal(uint32_t idx) {
  free_internals_.push_back(idx);
}

RegionIndex::ChildSummary RegionIndex::SummarizeLeaf(uint32_t idx) const {
  const LeafNode& leaf = leaves_[idx];
  ChildSummary s;
  if (leaf.count == 0) {
    return s;
  }
  s.min_start = leaf.start[0];
  s.min_id = leaf.id[0];
#ifdef LARECOMP_BLOOD
  s.max_end = la_itree_recompute_max_end(leaf.end_inc, kBranch, leaf.count);
#else
  uint32_t mx = leaf.end_inc[0];
  for (uint32_t i = 1; i < leaf.count; ++i) {
    if (leaf.end_inc[i] > mx) {
      mx = leaf.end_inc[i];
    }
  }
  s.max_end = mx;
#endif
  return s;
}

RegionIndex::ChildSummary RegionIndex::SummarizeInternal(uint32_t idx) const {
  const InternalNode& node = internals_[idx];
  ChildSummary s;
  if (node.count == 0) {
    return s;
  }
  s.min_start = node.min_start[0];
  s.min_id = node.min_id[0];
#ifdef LARECOMP_BLOOD
  s.max_end = la_itree_recompute_max_end(node.max_end, kBranch, node.count);
#else
  uint32_t mx = node.max_end[0];
  for (uint32_t i = 1; i < node.count; ++i) {
    if (node.max_end[i] > mx) {
      mx = node.max_end[i];
    }
  }
  s.max_end = mx;
#endif
  return s;
}

void RegionIndex::TreeInsert(uint32_t start, uint32_t end_inc, Id id) {
  if (height_ == 0) {
    const uint32_t leaf_idx = AllocLeaf();
    LeafNode& leaf = leaves_[leaf_idx];
    leaf.start[0] = start;
    leaf.end_inc[0] = end_inc;
    leaf.id[0] = id;
    leaf.count = 1;
    root_ = leaf_idx;
    height_ = 1;
    return;
  }
  const InsertResult res = InsertNode(root_, height_, start, end_inc, id, 0);
  if (res.split) {
    const uint32_t new_root_idx = AllocInternal();
    InternalNode& new_root = internals_[new_root_idx];
    new_root.count = 2;
    new_root.min_start[0] = res.left_summary.min_start;
    new_root.min_id[0] = res.left_summary.min_id;
    new_root.max_end[0] = res.left_summary.max_end;
    new_root.child[0] = root_;
    new_root.min_start[1] = res.right_summary.min_start;
    new_root.min_id[1] = res.right_summary.min_id;
    new_root.max_end[1] = res.right_summary.max_end;
    new_root.child[1] = res.right_node;
    root_ = new_root_idx;
    ++height_;
  }
}

uint32_t RegionIndex::ChildPosition(const InternalNode& node, uint32_t start, Id id) {
  // Upper bound among separators 1..count-1. Child 0 also covers keys
  // preceding the first minimum.
  uint32_t lo = 1;
  uint32_t hi = node.count;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) / 2;
    if (KeyLess(start, id, node.min_start[mid], node.min_id[mid])) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo - 1;
}

RegionIndex::InsertResult RegionIndex::InsertNode(uint32_t node_idx, uint32_t height,
                                                  uint32_t start, uint32_t end_inc, Id id,
                                                  uint32_t old_max_end) {
  InsertResult res;
  if (height == 1) {
    LeafNode& leaf = leaves_[node_idx];
    uint32_t pos = 0;
    uint32_t hi = leaf.count;
    while (pos < hi) {
      const uint32_t mid = (pos + hi) / 2;
      if (KeyLess(leaf.start[mid], leaf.id[mid], start, id)) {
        pos = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (leaf.count < kBranch) {
      for (uint32_t i = leaf.count; i > pos; --i) {
        leaf.start[i] = leaf.start[i - 1];
        leaf.end_inc[i] = leaf.end_inc[i - 1];
        leaf.id[i] = leaf.id[i - 1];
      }
      leaf.start[pos] = start;
      leaf.end_inc[pos] = end_inc;
      leaf.id[pos] = id;
      ++leaf.count;
      // Only the inserted interval can raise an unsplit node's maximum.
      // The root has no cached maximum and its unsplit summary is unused.
      res.left_summary = {leaf.start[0], leaf.id[0], std::max(old_max_end, end_inc)};
      return res;
    }
    // Split full leaf (kBranch + 1 entries -> kMinBranch + 1 left, kMinBranch right).
    uint32_t tmp_start[kBranch + 1];
    uint32_t tmp_end[kBranch + 1];
    uint32_t tmp_id[kBranch + 1];
    for (uint32_t i = 0; i < pos; ++i) {
      tmp_start[i] = leaf.start[i];
      tmp_end[i] = leaf.end_inc[i];
      tmp_id[i] = leaf.id[i];
    }
    tmp_start[pos] = start;
    tmp_end[pos] = end_inc;
    tmp_id[pos] = id;
    for (uint32_t i = pos; i < kBranch; ++i) {
      tmp_start[i + 1] = leaf.start[i];
      tmp_end[i + 1] = leaf.end_inc[i];
      tmp_id[i + 1] = leaf.id[i];
    }
    const uint32_t left_count = kMinBranch + 1;
    const uint32_t right_count = kBranch + 1 - left_count;
    // Allocate right before writing if vector could reallocate (ref safety).
    const uint32_t right_idx = AllocLeaf();
    LeafNode& left = leaves_[node_idx];
    LeafNode& right = leaves_[right_idx];
    left.count = left_count;
    right.count = right_count;
    for (uint32_t i = 0; i < left_count; ++i) {
      left.start[i] = tmp_start[i];
      left.end_inc[i] = tmp_end[i];
      left.id[i] = tmp_id[i];
    }
    for (uint32_t i = 0; i < right_count; ++i) {
      right.start[i] = tmp_start[left_count + i];
      right.end_inc[i] = tmp_end[left_count + i];
      right.id[i] = tmp_id[left_count + i];
    }
    res.split = true;
    res.right_node = right_idx;
    res.left_summary = SummarizeLeaf(node_idx);
    res.right_summary = SummarizeLeaf(right_idx);
    return res;
  }

  const uint32_t child_pos = ChildPosition(internals_[node_idx], start, id);
  const uint32_t child_idx = internals_[node_idx].child[child_pos];

  const InsertResult sub = InsertNode(child_idx, height - 1, start, end_inc, id,
                                      internals_[node_idx].max_end[child_pos]);
  // Re-fetch node reference after potential vector reallocation inside InsertNode.
  if (!sub.split) {
    InternalNode& node = internals_[node_idx];
    node.min_start[child_pos] = sub.left_summary.min_start;
    node.min_id[child_pos] = sub.left_summary.min_id;
    node.max_end[child_pos] = sub.left_summary.max_end;
    res.left_summary = {node.min_start[0], node.min_id[0], std::max(old_max_end, end_inc)};
    return res;
  }

  InternalNode& cur = internals_[node_idx];
  cur.min_start[child_pos] = sub.left_summary.min_start;
  cur.min_id[child_pos] = sub.left_summary.min_id;
  cur.max_end[child_pos] = sub.left_summary.max_end;
  const uint32_t insert_pos = child_pos + 1;
  if (cur.count < kBranch) {
    for (uint32_t i = cur.count; i > insert_pos; --i) {
      cur.min_start[i] = cur.min_start[i - 1];
      cur.min_id[i] = cur.min_id[i - 1];
      cur.max_end[i] = cur.max_end[i - 1];
      cur.child[i] = cur.child[i - 1];
    }
    cur.min_start[insert_pos] = sub.right_summary.min_start;
    cur.min_id[insert_pos] = sub.right_summary.min_id;
    cur.max_end[insert_pos] = sub.right_summary.max_end;
    cur.child[insert_pos] = sub.right_node;
    ++cur.count;
    res.left_summary = {cur.min_start[0], cur.min_id[0], std::max(old_max_end, end_inc)};
    return res;
  }

  // Split full internal node.
  uint32_t tmp_ms[kBranch + 1];
  uint32_t tmp_mi[kBranch + 1];
  uint32_t tmp_me[kBranch + 1];
  uint32_t tmp_ch[kBranch + 1];
  for (uint32_t i = 0; i < insert_pos; ++i) {
    tmp_ms[i] = cur.min_start[i];
    tmp_mi[i] = cur.min_id[i];
    tmp_me[i] = cur.max_end[i];
    tmp_ch[i] = cur.child[i];
  }
  tmp_ms[insert_pos] = sub.right_summary.min_start;
  tmp_mi[insert_pos] = sub.right_summary.min_id;
  tmp_me[insert_pos] = sub.right_summary.max_end;
  tmp_ch[insert_pos] = sub.right_node;
  for (uint32_t i = insert_pos; i < kBranch; ++i) {
    tmp_ms[i + 1] = cur.min_start[i];
    tmp_mi[i + 1] = cur.min_id[i];
    tmp_me[i + 1] = cur.max_end[i];
    tmp_ch[i + 1] = cur.child[i];
  }
  const uint32_t left_count = kMinBranch + 1;
  const uint32_t right_count = kBranch + 1 - left_count;
  const uint32_t right_idx = AllocInternal();
  InternalNode& left = internals_[node_idx];
  InternalNode& right = internals_[right_idx];
  left.count = left_count;
  right.count = right_count;
  for (uint32_t i = 0; i < left_count; ++i) {
    left.min_start[i] = tmp_ms[i];
    left.min_id[i] = tmp_mi[i];
    left.max_end[i] = tmp_me[i];
    left.child[i] = tmp_ch[i];
  }
  for (uint32_t i = 0; i < right_count; ++i) {
    right.min_start[i] = tmp_ms[left_count + i];
    right.min_id[i] = tmp_mi[left_count + i];
    right.max_end[i] = tmp_me[left_count + i];
    right.child[i] = tmp_ch[left_count + i];
  }
  res.split = true;
  res.right_node = right_idx;
  res.left_summary = SummarizeInternal(node_idx);
  res.right_summary = SummarizeInternal(right_idx);
  return res;
}

void RegionIndex::TreeRemove(uint32_t start, Id id) {
  if (height_ == 0) {
    return;
  }
  RemoveNode(root_, height_, start, id, nullptr);
  if (height_ == 1) {
    if (leaves_[root_].count == 0) {
      FreeLeaf(root_);
      root_ = kNone;
      height_ = 0;
    }
    return;
  }
  if (internals_[root_].count == 1) {
    const uint32_t old_root = root_;
    root_ = internals_[old_root].child[0];
    --height_;
    FreeInternal(old_root);
  }
}

void RegionIndex::FixUnderflow(InternalNode& parent, uint32_t child_pos, uint32_t child_height) {
  const uint32_t child_idx = parent.child[child_pos];
  if (child_height == 1) {
    LeafNode& child = leaves_[child_idx];
    // Borrow from left sibling.
    if (child_pos > 0 && leaves_[parent.child[child_pos - 1]].count > kMinBranch) {
      const uint32_t left_idx = parent.child[child_pos - 1];
      LeafNode& left = leaves_[left_idx];
      for (uint32_t i = child.count; i > 0; --i) {
        child.start[i] = child.start[i - 1];
        child.end_inc[i] = child.end_inc[i - 1];
        child.id[i] = child.id[i - 1];
      }
      const uint32_t src = left.count - 1;
      child.start[0] = left.start[src];
      child.end_inc[0] = left.end_inc[src];
      child.id[0] = left.id[src];
      --left.count;
      ++child.count;
      const ChildSummary ls = SummarizeLeaf(left_idx);
      const ChildSummary cs = SummarizeLeaf(child_idx);
      parent.min_start[child_pos - 1] = ls.min_start;
      parent.min_id[child_pos - 1] = ls.min_id;
      parent.max_end[child_pos - 1] = ls.max_end;
      parent.min_start[child_pos] = cs.min_start;
      parent.min_id[child_pos] = cs.min_id;
      parent.max_end[child_pos] = cs.max_end;
      return;
    }
    // Borrow from right sibling.
    if (child_pos + 1 < parent.count && leaves_[parent.child[child_pos + 1]].count > kMinBranch) {
      const uint32_t right_idx = parent.child[child_pos + 1];
      LeafNode& right = leaves_[right_idx];
      child.start[child.count] = right.start[0];
      child.end_inc[child.count] = right.end_inc[0];
      child.id[child.count] = right.id[0];
      ++child.count;
      for (uint32_t i = 1; i < right.count; ++i) {
        right.start[i - 1] = right.start[i];
        right.end_inc[i - 1] = right.end_inc[i];
        right.id[i - 1] = right.id[i];
      }
      --right.count;
      const ChildSummary cs = SummarizeLeaf(child_idx);
      const ChildSummary rs = SummarizeLeaf(right_idx);
      parent.min_start[child_pos] = cs.min_start;
      parent.min_id[child_pos] = cs.min_id;
      parent.max_end[child_pos] = cs.max_end;
      parent.min_start[child_pos + 1] = rs.min_start;
      parent.min_id[child_pos + 1] = rs.min_id;
      parent.max_end[child_pos + 1] = rs.max_end;
      return;
    }
    // Merge with a sibling.
    const uint32_t left_pos = (child_pos > 0) ? (child_pos - 1) : child_pos;
    const uint32_t right_pos = left_pos + 1;
    const uint32_t left_idx = parent.child[left_pos];
    const uint32_t right_idx = parent.child[right_pos];
    LeafNode& left = leaves_[left_idx];
    const LeafNode& right = leaves_[right_idx];
    for (uint32_t i = 0; i < right.count; ++i) {
      left.start[left.count + i] = right.start[i];
      left.end_inc[left.count + i] = right.end_inc[i];
      left.id[left.count + i] = right.id[i];
    }
    left.count += right.count;
    FreeLeaf(right_idx);
    const ChildSummary ls = SummarizeLeaf(left_idx);
    parent.min_start[left_pos] = ls.min_start;
    parent.min_id[left_pos] = ls.min_id;
    parent.max_end[left_pos] = ls.max_end;
    for (uint32_t i = right_pos + 1; i < parent.count; ++i) {
      parent.min_start[i - 1] = parent.min_start[i];
      parent.min_id[i - 1] = parent.min_id[i];
      parent.max_end[i - 1] = parent.max_end[i];
      parent.child[i - 1] = parent.child[i];
    }
    --parent.count;
    return;
  }

  // Internal child underflow.
  InternalNode& child = internals_[child_idx];
  if (child_pos > 0 && internals_[parent.child[child_pos - 1]].count > kMinBranch) {
    const uint32_t left_idx = parent.child[child_pos - 1];
    InternalNode& left = internals_[left_idx];
    for (uint32_t i = child.count; i > 0; --i) {
      child.min_start[i] = child.min_start[i - 1];
      child.min_id[i] = child.min_id[i - 1];
      child.max_end[i] = child.max_end[i - 1];
      child.child[i] = child.child[i - 1];
    }
    const uint32_t src = left.count - 1;
    child.min_start[0] = left.min_start[src];
    child.min_id[0] = left.min_id[src];
    child.max_end[0] = left.max_end[src];
    child.child[0] = left.child[src];
    --left.count;
    ++child.count;
    const ChildSummary ls = SummarizeInternal(left_idx);
    const ChildSummary cs = SummarizeInternal(child_idx);
    parent.min_start[child_pos - 1] = ls.min_start;
    parent.min_id[child_pos - 1] = ls.min_id;
    parent.max_end[child_pos - 1] = ls.max_end;
    parent.min_start[child_pos] = cs.min_start;
    parent.min_id[child_pos] = cs.min_id;
    parent.max_end[child_pos] = cs.max_end;
    return;
  }
  if (child_pos + 1 < parent.count && internals_[parent.child[child_pos + 1]].count > kMinBranch) {
    const uint32_t right_idx = parent.child[child_pos + 1];
    InternalNode& right = internals_[right_idx];
    child.min_start[child.count] = right.min_start[0];
    child.min_id[child.count] = right.min_id[0];
    child.max_end[child.count] = right.max_end[0];
    child.child[child.count] = right.child[0];
    ++child.count;
    for (uint32_t i = 1; i < right.count; ++i) {
      right.min_start[i - 1] = right.min_start[i];
      right.min_id[i - 1] = right.min_id[i];
      right.max_end[i - 1] = right.max_end[i];
      right.child[i - 1] = right.child[i];
    }
    --right.count;
    const ChildSummary cs = SummarizeInternal(child_idx);
    const ChildSummary rs = SummarizeInternal(right_idx);
    parent.min_start[child_pos] = cs.min_start;
    parent.min_id[child_pos] = cs.min_id;
    parent.max_end[child_pos] = cs.max_end;
    parent.min_start[child_pos + 1] = rs.min_start;
    parent.min_id[child_pos + 1] = rs.min_id;
    parent.max_end[child_pos + 1] = rs.max_end;
    return;
  }
  const uint32_t left_pos = (child_pos > 0) ? (child_pos - 1) : child_pos;
  const uint32_t right_pos = left_pos + 1;
  const uint32_t left_idx = parent.child[left_pos];
  const uint32_t right_idx = parent.child[right_pos];
  InternalNode& left = internals_[left_idx];
  const InternalNode& right = internals_[right_idx];
  for (uint32_t i = 0; i < right.count; ++i) {
    left.min_start[left.count + i] = right.min_start[i];
    left.min_id[left.count + i] = right.min_id[i];
    left.max_end[left.count + i] = right.max_end[i];
    left.child[left.count + i] = right.child[i];
  }
  left.count += right.count;
  FreeInternal(right_idx);
  const ChildSummary ls = SummarizeInternal(left_idx);
  parent.min_start[left_pos] = ls.min_start;
  parent.min_id[left_pos] = ls.min_id;
  parent.max_end[left_pos] = ls.max_end;
  for (uint32_t i = right_pos + 1; i < parent.count; ++i) {
    parent.min_start[i - 1] = parent.min_start[i];
    parent.min_id[i - 1] = parent.min_id[i];
    parent.max_end[i - 1] = parent.max_end[i];
    parent.child[i - 1] = parent.child[i];
  }
  --parent.count;
}

bool RegionIndex::RemoveNode(uint32_t node_idx, uint32_t height, uint32_t start, Id id,
                             ChildSummary* out_summary) {
  if (height == 1) {
    LeafNode& leaf = leaves_[node_idx];
    for (uint32_t i = 0; i < leaf.count; ++i) {
      if (leaf.start[i] == start && leaf.id[i] == id) {
        for (uint32_t j = i + 1; j < leaf.count; ++j) {
          leaf.start[j - 1] = leaf.start[j];
          leaf.end_inc[j - 1] = leaf.end_inc[j];
          leaf.id[j - 1] = leaf.id[j];
        }
        --leaf.count;
        if (out_summary && leaf.count >= kMinBranch) {
          *out_summary = SummarizeLeaf(node_idx);
        }
        return leaf.count < kMinBranch;
      }
    }
    if (out_summary) {
      *out_summary = SummarizeLeaf(node_idx);
    }
    return false;
  }

  InternalNode& node = internals_[node_idx];
  const uint32_t child_pos = ChildPosition(node, start, id);
  ChildSummary child_summary;
  const bool underflow =
      RemoveNode(node.child[child_pos], height - 1, start, id, &child_summary);
  // Borrow and merge both rebuild the affected child summaries.
  if (underflow) {
    FixUnderflow(node, child_pos, height - 1);
  } else {
    node.min_start[child_pos] = child_summary.min_start;
    node.min_id[child_pos] = child_summary.min_id;
    node.max_end[child_pos] = child_summary.max_end;
  }
  if (out_summary && node.count >= kMinBranch) {
    *out_summary = SummarizeInternal(node_idx);
  }
  return node.count < kMinBranch;
}

RegionIndex::Id RegionIndex::Find(uint32_t start, uint32_t length) const {
  const size_t slot = FindSlot(Key(start, length));
  return slot == SIZE_MAX ? kNone : slots_[slot].id;
}

RegionIndex::Id RegionIndex::Insert(uint32_t start, uint32_t length) {
  assert(Find(start, length) == kNone);
  Id id;
  if (!free_.empty()) {
    id = free_.back();
    free_.pop_back();
    regions_[id] = Region{start, length};
  } else {
    id = Id(regions_.size());
    regions_.push_back(Region{start, length});
  }
  // Grow (or sweep the tombstones) before the table passes half full.
  if ((exact_count_ + tombstones_ + 1) * 2 > slots_.size()) {
    size_t capacity = slots_.empty() ? 64 : slots_.size();
    while ((exact_count_ + 1) * 4 > capacity) {  // a quarter full after the rehash, at most
      capacity *= 2;
    }
    Rehash(capacity);
  }
  const uint64_t key = Key(start, length);
  assert(key != kEmptyKey && key != kTombstoneKey);
  const size_t mask = slots_.size() - 1;
  size_t i = Home(key);
  while (slots_[i].key != kEmptyKey && slots_[i].key != kTombstoneKey) {
    i = (i + 1) & mask;
  }
  if (slots_[i].key == kTombstoneKey) {
    --tombstones_;
  }
  slots_[i] = Slot{key, id};
  ++exact_count_;
  if (length > 0) {
    TreeInsert(start, EndInc(start, length), id);
  }
  return id;
}

void RegionIndex::Remove(Id id) {
  if (id >= regions_.size()) {
    return;
  }
  const Region r = regions_[id];
  const size_t slot = FindSlot(Key(r.start, r.length));
  if (slot == SIZE_MAX || slots_[slot].id != id) {
    return;
  }
  slots_[slot] = Slot{kTombstoneKey, kNone};
  --exact_count_;
  ++tombstones_;
  if (r.length > 0) {
    TreeRemove(r.start, id);
  }
  free_.push_back(id);
}

void RegionIndex::Clear() {
  regions_.clear();
  free_.clear();
  slots_.clear();
  shift_ = 64;
  exact_count_ = 0;
  tombstones_ = 0;
  leaves_.clear();
  free_leaves_.clear();
  internals_.clear();
  free_internals_.clear();
  root_ = kNone;
  height_ = 0;
}

}  // namespace mcla::gpu
