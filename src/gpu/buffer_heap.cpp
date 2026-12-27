// MCLA GPU renderer -- device-local buffer memory. See buffer_heap.h.

#include "buffer_heap.h"

#include <bit>
#include <cassert>

#include <rex/logging/log_category.h>

#ifdef LARECOMP_BLOOD
#include <la_blood.h>
#endif

#include "device.h"
#include "frame.h"

namespace mcla::gpu {

namespace {

uint64_t AlignUp256(uint64_t value) {
#ifdef LARECOMP_BLOOD
  return la_seg_align_up_256(value);
#else
  return (value + BufferHeap::kAlignment - 1) & ~(BufferHeap::kAlignment - 1);
#endif
}

}  // namespace

uint32_t BufferHeap::BucketForSize(uint64_t size) {
#ifdef LARECOMP_BLOOD
  return la_seg_bucket_for_size(size);
#else
  const uint64_t units = size >> 8;
  if (units == 0) {
    return 0;
  }
  const uint32_t b = 63u - static_cast<uint32_t>(std::countl_zero(units));
  return b < kNumBuckets ? b : (kNumBuckets - 1);
#endif
}

void BufferHeap::BoundaryMap::Clear() {
  slots.clear();
  shift = 64;
  count = 0;
  tombstones = 0;
}

void BufferHeap::BoundaryMap::Rehash(size_t capacity) {
  std::vector<Slot> old = std::move(slots);
  slots.assign(capacity, Slot{kEmpty, kInvalidNode});
  shift = uint32_t(64 - std::countr_zero(capacity));
  tombstones = 0;
  const size_t mask = capacity - 1;
  for (const Slot& s : old) {
    if (s.key == kEmpty || s.key == kTombstone) {
      continue;
    }
    size_t i = Home(s.key);
    while (slots[i].key != kEmpty) {
      i = (i + 1) & mask;
    }
    slots[i] = s;
  }
}

uint32_t BufferHeap::BoundaryMap::Find(uint64_t key) const {
  if (slots.empty()) {
    return kInvalidNode;
  }
  const size_t mask = slots.size() - 1;
  for (size_t i = Home(key);; i = (i + 1) & mask) {
    const Slot& s = slots[i];
    if (s.key == key) {
      return s.value;
    }
    if (s.key == kEmpty) {
      return kInvalidNode;
    }
  }
}

void BufferHeap::BoundaryMap::Insert(uint64_t key, uint32_t value) {
  if ((count + tombstones + 1) * 2 > slots.size()) {
    size_t capacity = slots.empty() ? 64 : slots.size();
    while ((count + 1) * 4 > capacity) {
      capacity *= 2;
    }
    Rehash(capacity);
  }
  const size_t mask = slots.size() - 1;
  size_t i = Home(key);
  while (slots[i].key != kEmpty && slots[i].key != kTombstone) {
    i = (i + 1) & mask;
  }
  if (slots[i].key == kTombstone) {
    --tombstones;
  }
  slots[i] = Slot{key, value};
  ++count;
}

void BufferHeap::BoundaryMap::SetExisting(uint64_t key, uint32_t value) {
  assert(!slots.empty());
  const size_t mask = slots.size() - 1;
  for (size_t i = Home(key);; i = (i + 1) & mask) {
    if (slots[i].key == key) {
      slots[i].value = value;
      return;
    }
    assert(slots[i].key != kEmpty);
  }
}

void BufferHeap::BoundaryMap::Erase(uint64_t key) {
  if (slots.empty()) {
    return;
  }
  const size_t mask = slots.size() - 1;
  for (size_t i = Home(key);; i = (i + 1) & mask) {
    Slot& s = slots[i];
    if (s.key == key) {
      s = Slot{kTombstone, kInvalidNode};
      --count;
      ++tombstones;
      return;
    }
    if (s.key == kEmpty) {
      return;
    }
  }
}

uint32_t BufferHeap::AllocNode(uint32_t page, uint64_t offset, uint64_t length) {
  uint32_t id;
  if (!free_nodes_.empty()) {
    id = free_nodes_.back();
    free_nodes_.pop_back();
  } else {
    id = uint32_t(nodes_.size());
    nodes_.emplace_back();
    node_prevs_.push_back(kInvalidNode);
    node_nexts_.push_back(kInvalidNode);
    node_buckets_.push_back(0);
  }
  // LinkBucket initializes both links and the bucket before the node is used.
  nodes_[id] = FreeNode{offset, length, page};
  return id;
}

void BufferHeap::ReleaseNode(uint32_t id) {
  free_nodes_.push_back(id);
}

void BufferHeap::LinkBucket(uint32_t id) {
#ifdef LARECOMP_BLOOD
  non_empty_mask_ = la_seg_link_node(
      bucket_heads_.data(), bucket_heads_.size(),
      node_prevs_.data(), node_prevs_.size(),
      node_nexts_.data(), node_nexts_.size(),
      node_buckets_.data(), node_buckets_.size(),
      non_empty_mask_, id, BucketForSize(nodes_[id].length));
#else
  const uint32_t b = BucketForSize(nodes_[id].length);
  node_buckets_[id] = b;
  const uint32_t head = bucket_heads_[b];
  node_prevs_[id] = kInvalidNode;
  node_nexts_[id] = head;
  if (head != kInvalidNode) {
    node_prevs_[head] = id;
  }
  bucket_heads_[b] = id;
  non_empty_mask_ |= (1u << b);
#endif
}

void BufferHeap::UnlinkBucket(uint32_t id) {
#ifdef LARECOMP_BLOOD
  non_empty_mask_ = la_seg_unlink_node(
      bucket_heads_.data(), bucket_heads_.size(),
      node_prevs_.data(), node_prevs_.size(),
      node_nexts_.data(), node_nexts_.size(),
      node_buckets_.data(), node_buckets_.size(),
      non_empty_mask_, id);
#else
  const uint32_t b = node_buckets_[id];
  const uint32_t prev = node_prevs_[id];
  const uint32_t next = node_nexts_[id];
  if (prev != kInvalidNode) {
    node_nexts_[prev] = next;
  } else {
    bucket_heads_[b] = next;
    if (next == kInvalidNode) {
      non_empty_mask_ &= ~(1u << b);
    }
  }
  if (next != kInvalidNode) {
    node_prevs_[next] = prev;
  }
  node_prevs_[id] = kInvalidNode;
  node_nexts_[id] = kInvalidNode;
#endif
}

uint32_t BufferHeap::FindFitNode(uint64_t length) const {
  const bool exact_pow2 = (length & (length - 1)) == 0;
#ifdef LARECOMP_BLOOD
  const uint32_t start_b = la_seg_start_bucket_for_alloc(length);
  const uint32_t picked = la_seg_pick_bucket(non_empty_mask_, start_b);
  // Page-sized or smaller requests never reach the bucket clamp.
  static_assert(kPageSize < (kAlignment << (kNumBuckets - 1)));
  const uint32_t b = start_b - uint32_t(!exact_pow2);
  // Every block in buckets >= start_b is guaranteed >= length (O(1) via ctz).
  if (picked != kInvalidNode) {
    return bucket_heads_[picked];
  }
#else
  const uint32_t b = BucketForSize(length);
  const uint32_t start_b = exact_pow2 ? b : (b < kNumBuckets - 1 ? b + 1 : kNumBuckets - 1);
  // Every block in buckets >= start_b is guaranteed >= length (O(1) via ctz).
  const uint32_t avail = non_empty_mask_ >> start_b;
  if (avail != 0) {
    const uint32_t picked = start_b + uint32_t(std::countr_zero(avail));
    return bucket_heads_[picked];
  }
#endif
  // If no strictly larger bucket is available, inspect same bucket before growing a page.
  if (!exact_pow2 && (non_empty_mask_ & (1u << b)) != 0) {
    for (uint32_t id = bucket_heads_[b]; id != kInvalidNode; id = node_nexts_[id]) {
      if (nodes_[id].length >= length) {
        return id;
      }
    }
  }
  return kInvalidNode;
}

BufferHeap::~BufferHeap() {
  Shutdown();
}

void BufferHeap::Initialize(Device& device, FrameRing& frames, plume::RenderBufferFlags flags,
                            const char* name) {
  device_ = &device;
  frames_ = &frames;
  flags_ = flags;
  name_ = name;
}

void BufferHeap::Shutdown() {
  pages_.clear();
  empty_slots_.clear();
  nodes_.clear();
  node_prevs_.clear();
  node_nexts_.clear();
  node_buckets_.clear();
  free_nodes_.clear();
  bucket_heads_.fill(kInvalidNode);
  non_empty_mask_ = 0;
  free_by_start_.Clear();
  free_by_end_.Clear();
  stats_ = Stats{};
  device_ = nullptr;
  frames_ = nullptr;
}

bool BufferHeap::AddPage(uint64_t size, bool dedicated, uint32_t* page_index) {
  std::unique_ptr<plume::RenderBuffer> buffer =
      device_->CreateBuffer(plume::RenderBufferDesc::DefaultBuffer(size, flags_), name_);
  if (!buffer) {
    if (!reported_failure_) {
      reported_failure_ = true;
      REXLOG_ERROR("[gpu] {}: could not create a {} MiB buffer (reported once)", name_,
                   size >> 20);
    }
    return false;
  }
  Page page;
  page.buffer = std::move(buffer);
  page.size = size;
  page.dedicated = dedicated;
  uint32_t index;
  if (!empty_slots_.empty()) {
    index = empty_slots_.back();
    empty_slots_.pop_back();
    pages_[index] = std::move(page);
  } else {
    index = uint32_t(pages_.size());
    pages_.push_back(std::move(page));
  }
  if (!dedicated) {
    const uint32_t node_id = AllocNode(index, 0, size);
    LinkBucket(node_id);
    free_by_start_.Insert(BoundaryMap::MakeKey(index, 0), node_id);
    free_by_end_.Insert(BoundaryMap::MakeKey(index, size), node_id);
  }
  ++(dedicated ? stats_.dedicated : stats_.pages);
  stats_.reserved_bytes += size;
  *page_index = index;
  return true;
}

BufferHeap::Allocation BufferHeap::Allocate(uint64_t size) {
  Allocation a;
  if (size == 0 || !device_) {
    return a;
  }
  if (size > UINT64_MAX - (kAlignment - 1)) {
    return a;
  }
  const uint64_t length = AlignUp256(size);
  if (length > kPageSize) {
    uint32_t index;
    if (!AddPage(length, /*dedicated=*/true, &index)) {
      return a;
    }
    a.buffer = pages_[index].buffer.get();
    a.offset = 0;
    a.size = size;
    a.page = index;
    stats_.used_bytes += length;
    return a;
  }
  uint32_t node_id = FindFitNode(length);
  if (node_id == kInvalidNode) {
    uint32_t added;
    if (!AddPage(kPageSize, /*dedicated=*/false, &added)) {
      return a;
    }
    node_id = FindFitNode(length);
    if (node_id == kInvalidNode) {
      return a;
    }
  }
  FreeNode& node = nodes_[node_id];
  const uint32_t page_index = node.page;
  const uint64_t offset = node.offset;
  const uint64_t remaining = node.length - length;
  UnlinkBucket(node_id);
  free_by_start_.Erase(BoundaryMap::MakeKey(page_index, offset));
  if (remaining > 0) {
    node.offset = offset + length;
    node.length = remaining;
    LinkBucket(node_id);
    free_by_start_.Insert(BoundaryMap::MakeKey(page_index, node.offset), node_id);
    // free_by_end_ for (page_index, offset + length + remaining) remains valid.
  } else {
    free_by_end_.Erase(BoundaryMap::MakeKey(page_index, offset + length));
    ReleaseNode(node_id);
  }
  a.buffer = pages_[page_index].buffer.get();
  a.offset = offset;
  a.size = size;
  a.page = page_index;
  stats_.used_bytes += length;
  return a;
}

void BufferHeap::Release(uint32_t page_index, uint64_t offset, uint64_t length) {
  if (page_index >= pages_.size() || !pages_[page_index].buffer) {
    return;
  }
  Page& page = pages_[page_index];
  stats_.used_bytes -= length;
  if (page.dedicated) {
    // The GPU is done with it (this runs from a retirement): destroy directly.
    stats_.reserved_bytes -= page.size;
    --stats_.dedicated;
    page = Page{};
    empty_slots_.push_back(page_index);
    return;
  }
  const uint64_t start = offset;
  const uint64_t end = offset + length;
  const uint32_t left_id = free_by_end_.Find(BoundaryMap::MakeKey(page_index, start));
  const uint32_t right_id = free_by_start_.Find(BoundaryMap::MakeKey(page_index, end));

  if (left_id != kInvalidNode && right_id != kInvalidNode) {
    FreeNode& left = nodes_[left_id];
    const FreeNode& right = nodes_[right_id];
    const uint64_t right_end = right.offset + right.length;
    UnlinkBucket(left_id);
    UnlinkBucket(right_id);
    free_by_end_.Erase(BoundaryMap::MakeKey(page_index, start));
    free_by_start_.Erase(BoundaryMap::MakeKey(page_index, end));
    left.length = right_end - left.offset;
    free_by_end_.SetExisting(BoundaryMap::MakeKey(page_index, right_end), left_id);
    ReleaseNode(right_id);
    LinkBucket(left_id);
    return;
  }
  if (left_id != kInvalidNode) {
    FreeNode& left = nodes_[left_id];
    UnlinkBucket(left_id);
    free_by_end_.Erase(BoundaryMap::MakeKey(page_index, start));
    left.length = end - left.offset;
    free_by_end_.Insert(BoundaryMap::MakeKey(page_index, end), left_id);
    LinkBucket(left_id);
    return;
  }
  if (right_id != kInvalidNode) {
    FreeNode& right = nodes_[right_id];
    const uint64_t right_end = right.offset + right.length;
    UnlinkBucket(right_id);
    free_by_start_.Erase(BoundaryMap::MakeKey(page_index, end));
    right.offset = start;
    right.length = right_end - start;
    free_by_start_.Insert(BoundaryMap::MakeKey(page_index, start), right_id);
    LinkBucket(right_id);
    return;
  }
  const uint32_t id = AllocNode(page_index, start, length);
  LinkBucket(id);
  free_by_start_.Insert(BoundaryMap::MakeKey(page_index, start), id);
  free_by_end_.Insert(BoundaryMap::MakeKey(page_index, end), id);
}

void BufferHeap::Free(const Allocation& allocation) {
  if (!allocation || !frames_) {
    return;
  }
  const uint32_t page = allocation.page;
  const uint64_t offset = allocation.offset;
  const uint64_t length = AlignUp256(allocation.size);
  frames_->RetireAction([this, page, offset, length] { Release(page, offset, length); });
}

}  // namespace mcla::gpu
