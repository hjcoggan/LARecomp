#pragma once
// ===========================================================================
// MCLA GPU renderer -- device-local buffer memory for the guest's geometry
// ===========================================================================
// Ranges of DEFAULT-heap buffers the geometry cache copies vertex and index
// data into (from the upload ring, at the end of a frame). One heap per use,
// because a D3D12 buffer has one read state at a time and Plume derives it from
// the buffer's flags: a VERTEX buffer reads as VERTEX_AND_CONSTANT_BUFFER, an
// INDEX buffer as INDEX_BUFFER (plume_d3d12.cpp toBufferState) -- one buffer
// holding both could not be in the right state for both.
//
// Pages of kPageSize, kAlignment-aligned ranges managed by 32 segregated
// size-class free lists (bucket = 63 - clz(size >> 8), clamped 0..31) with a
// 32-bit non-empty bitmask and intrusive doubly-linked lists indexed by node id
// for O(1) unlink on neighbor coalescing via boundary-tag open-addressing maps
// (zero stale bucket buildup). A request larger than a page gets a dedicated
// buffer. Free() is deferred by the FrameRing's serial rule: the range becomes
// reusable only once every use recorded so far has completed on the GPU.
// Pages are kept for the life of the renderer.
//
// Threading: render thread only, after Initialize.
// ===========================================================================

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <plume_render_interface.h>

namespace mcla::gpu {

class Device;
class FrameRing;

class BufferHeap {
 public:
  static constexpr uint64_t kPageSize = 16ull << 20;
  static constexpr uint64_t kAlignment = 256;
  static constexpr uint32_t kNumBuckets = 32;

  struct Allocation {
    plume::RenderBuffer* buffer = nullptr;
    uint64_t offset = 0;
    uint64_t size = 0;      // as requested
    uint32_t page = UINT32_MAX;
    explicit operator bool() const { return buffer != nullptr; }
    plume::RenderBufferReference reference() const { return {buffer, offset}; }
  };

  struct Stats {
    uint32_t pages = 0;
    uint32_t dedicated = 0;
    uint64_t reserved_bytes = 0;  // all pages
    uint64_t used_bytes = 0;      // allocated, including ranges waiting for their release
  };

  BufferHeap() = default;
  ~BufferHeap();
  BufferHeap(const BufferHeap&) = delete;
  BufferHeap& operator=(const BufferHeap&) = delete;

  // `flags`: plume::RenderBufferFlag::VERTEX or INDEX. `name` names the pages.
  void Initialize(Device& device, FrameRing& frames, plume::RenderBufferFlags flags,
                  const char* name);
  // The GPU must be idle and the FrameRing drained (pending releases name
  // this heap).
  void Shutdown();

  // Null (logged) when the memory cannot be had.
  Allocation Allocate(uint64_t size);
  // Deferred until the GPU is done with every use recorded so far.
  void Free(const Allocation& allocation);

  // The buffers of the pages, for barriers over everything written this frame.
  plume::RenderBuffer* page_buffer(uint32_t page) const { return pages_[page].buffer.get(); }
  const Stats& stats() const { return stats_; }

  static constexpr uint32_t BucketForSize(uint64_t size) {
    const uint64_t units = size >> 8;
    if (units == 0) {
      return 0;
    }
    const uint32_t b = 63u - static_cast<uint32_t>(std::countl_zero(units));
    return b < kNumBuckets ? b : (kNumBuckets - 1);
  }

 private:
  static constexpr uint32_t kInvalidNode = UINT32_MAX;

  struct Page {
    std::unique_ptr<plume::RenderBuffer> buffer;
    uint64_t size = 0;
    bool dedicated = false;
  };

  struct FreeNode {
    uint64_t offset = 0;
    uint64_t length = 0;
    uint32_t page = 0;
    uint32_t prev = kInvalidNode;
    uint32_t next = kInvalidNode;
    uint32_t bucket = 0;
  };

  // Flat open-addressing map from (page << 32) | offset -> FreeNode id.
  struct BoundaryMap {
    struct Slot {
      uint64_t key;
      uint32_t value;
    };
    static constexpr uint64_t kEmpty = ~0ull;
    static constexpr uint64_t kTombstone = ~0ull - 1;

    std::vector<Slot> slots;
    uint32_t shift = 64;
    size_t count = 0;
    size_t tombstones = 0;

    static uint64_t MakeKey(uint32_t page, uint64_t offset) {
      return (uint64_t(page) << 32) | uint32_t(offset);
    }
    size_t Home(uint64_t key) const { return size_t((key * 0x9E3779B97F4A7C15ull) >> shift); }
    void Clear();
    void Rehash(size_t capacity);
    uint32_t Find(uint64_t key) const;
    void Insert(uint64_t key, uint32_t value);
    void SetExisting(uint64_t key, uint32_t value);
    void Erase(uint64_t key);
  };

  uint32_t AllocNode(uint32_t page, uint64_t offset, uint64_t length);
  void ReleaseNode(uint32_t id);
  void LinkBucket(uint32_t id);
  void UnlinkBucket(uint32_t id);
  uint32_t FindFitNode(uint64_t length) const;
  bool AddPage(uint64_t size, bool dedicated, uint32_t* page_index);
  void Release(uint32_t page, uint64_t offset, uint64_t length);

  Device* device_ = nullptr;
  FrameRing* frames_ = nullptr;
  plume::RenderBufferFlags flags_ = 0;
  const char* name_ = "";
  std::vector<Page> pages_;
  std::vector<uint32_t> empty_slots_;  // released dedicated pages, reusable indices
  std::vector<FreeNode> nodes_;
  std::vector<uint32_t> free_nodes_;
  std::array<uint32_t, kNumBuckets> bucket_heads_ = [] {
    std::array<uint32_t, kNumBuckets> a{};
    a.fill(kInvalidNode);
    return a;
  }();
  uint32_t non_empty_mask_ = 0;
  BoundaryMap free_by_start_;
  BoundaryMap free_by_end_;
  Stats stats_;
  bool reported_failure_ = false;
};

}  // namespace mcla::gpu
