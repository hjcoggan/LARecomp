#pragma once
// ===========================================================================
// Plume Vulkan Adreno/TBDR optimizations (build-time patch helper)
// ===========================================================================
// Two Vulkan-spec-exact optimizations for tile-based mobile GPUs (Adreno 740):
//
// 1. Exact per-layout image barriers (replacing Plume's TODO
//    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT + VK_ACCESS_MEMORY_READ|WRITE_BIT),
//    skipping read-after-read no-op barriers, and dropping BOTTOM_OF_PIPE from
//    non-present destinations. On Turnip/Adreno this avoids unnecessary full
//    WFI/CCU/UBWC flush-and-invalidate stalls at every target transition.
//
// 2. Lazy fused LOAD_OP_CLEAR render passes: full-attachment clearColor /
//    clearDepthStencil calls made outside an active render pass are recorded
//    as pending clears instead of opening a standalone LOAD_OP_LOAD ->
//    vkCmdClearAttachments -> STORE_OP_STORE render pass. The next render pass
//    touching the attachment (or the barrier/copy/resolve/end flush point)
//    executes the clear directly via LOAD_OP_CLEAR in a compatible cached
//    VkRenderPass (zero DRAM load, zero pipeline recompilation).
//
// Runtime switches for A/B testing on the same binary:
//   LARECOMP_NO_TBDR=1         disables both optimizations
//   LARECOMP_NO_TBDR_BARRIER=1 disables exact per-layout barriers only
//   LARECOMP_NO_TBDR_CLEAR=1   disables lazy LOAD_OP_CLEAR fusion only
// ===========================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>
#ifdef LARECOMP_BLOOD
#include <cstddef>
#include <type_traits>
#include "la_blood.h"
#endif

namespace mcla::gpu::plume_tbdr {

inline bool EnvIsOne(const char* name) {
  const char* value = std::getenv(name);
  return value && value[0] == '1' && value[1] == '\0';
}

inline bool BarriersEnabled() {
  static const bool enabled = !EnvIsOne("LARECOMP_NO_TBDR") && !EnvIsOne("LARECOMP_NO_TBDR_BARRIER");
  return enabled;
}

inline bool ClearsEnabled() {
  static const bool enabled = !EnvIsOne("LARECOMP_NO_TBDR") && !EnvIsOne("LARECOMP_NO_TBDR_CLEAR");
  return enabled;
}

struct StageAccess {
  VkPipelineStageFlags stage = 0;
  VkAccessFlags access = 0;
};

// Map a Plume RenderTextureLayout value (as uint32_t to keep this header free
// of Plume headers) to exact Vulkan pipeline stage and access masks.
// Enum order from plume_render_interface_types.h:
//   0 UNKNOWN, 1 GENERAL, 2 SHADER_READ, 3 COLOR_WRITE, 4 DEPTH_WRITE,
//   5 DEPTH_READ, 6 COPY_SOURCE, 7 COPY_DEST, 8 RESOLVE_SOURCE,
//   9 RESOLVE_DEST, 10 PRESENT.
inline StageAccess NativeLayoutStageAccess(uint32_t layout, VkPipelineStageFlags fallback_stages,
                                           bool is_src, bool graphics_bit, bool compute_bit) {
  const VkPipelineStageFlags shader_read_stages =
      (graphics_bit ? (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                    : 0) |
      (compute_bit ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0);
  const VkPipelineStageFlags safe_read_stages =
      shader_read_stages ? shader_read_stages
                         : (fallback_stages ? fallback_stages : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
  switch (layout) {
    case 0:  // UNKNOWN
      return is_src ? StageAccess{VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0}
                    : StageAccess{VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0};
    case 1:  // GENERAL (storage / compute / mixed; stay conservative)
      return {fallback_stages ? fallback_stages : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    case 2:  // SHADER_READ
      return {safe_read_stages, is_src ? 0u : VK_ACCESS_SHADER_READ_BIT};
    case 3:  // COLOR_WRITE
      return {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
              is_src ? VkAccessFlags(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                     : VkAccessFlags(VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)};
    case 4:  // DEPTH_WRITE
      return {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
              is_src ? VkAccessFlags(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                     : VkAccessFlags(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)};
    case 5:  // DEPTH_READ
      return {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
              is_src ? 0u : (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT)};
    case 6:  // COPY_SOURCE
    case 8:  // RESOLVE_SOURCE
      return {VK_PIPELINE_STAGE_TRANSFER_BIT, is_src ? 0u : VK_ACCESS_TRANSFER_READ_BIT};
    case 7:  // COPY_DEST
    case 9:  // RESOLVE_DEST
      return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    case 10:  // PRESENT
      return {VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0};
    default:
      return {fallback_stages ? fallback_stages : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  }
}

inline StageAccess LayoutStageAccess(uint32_t layout, VkPipelineStageFlags fallback_stages,
                                     bool is_src, bool graphics_bit, bool compute_bit) {
#ifdef LARECOMP_BLOOD
  static const auto table = [] {
    std::array<uint32_t, 11 * 8 * 2> pairs{};
    if (!la_barrier_table(pairs.data(), pairs.size())) pairs.fill(0);
    return pairs;
  }();
  // UNKNOWN always maps to TOP_OF_PIPE. Zero means initialization failed.
  if (table[0]) {
    const unsigned flags = unsigned(is_src) | (unsigned(graphics_bit) << 1) | (unsigned(compute_bit) << 2);
    const unsigned index = 2 * ((layout <= 10 ? layout : 1) * 8 + flags);
    StageAccess result{table[index], table[index + 1]};
    if (!result.stage) {
      result.stage = fallback_stages ? fallback_stages :
          (layout == 2 ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    return result;
  }
#endif
  return NativeLayoutStageAccess(layout, fallback_stages, is_src, graphics_bit, compute_bit);
}

struct PendingClear {
  const void* fb = nullptr;  // VulkanFramebuffer* for standalone flush
  uint32_t width = 0;
  uint32_t height = 0;
  bool has_color = false;
  bool has_depth = false;
  bool has_stencil = false;
  VkClearColorValue color = {};
  float depth = 0.0f;
  uint32_t stencil = 0;
};

struct ClearStats {
  uint64_t deferred = 0;
  uint64_t fused = 0;
  uint64_t standalone_flushed = 0;
  uint64_t barriers_skipped = 0;
};

struct ListState {
  // Small linear vector: typically 0-4 pending clears at once (far faster than unordered_map).
  struct Entry {
    const void* tex = nullptr;
    PendingClear clear;
  };
  std::vector<Entry> pending;
  ClearStats stats;

#ifdef LARECOMP_BLOOD
  // Blood reads the leading pointer as a little-endian key and swaps whole records.
  static_assert(sizeof(const void*) == sizeof(uint64_t) && offsetof(Entry, tex) == 0);
  static_assert(std::is_standard_layout_v<Entry> && std::is_trivially_copyable_v<Entry>);
#if defined(__BYTE_ORDER__)
  static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
#endif
#endif

  // Scan typical lists inline to avoid Blood FFI and byte-wise record swaps.
  static constexpr size_t kInlineClearCount = 4;

  PendingClear* Find(const void* tex) {
#ifdef LARECOMP_BLOOD
    if (pending.empty()) return nullptr;
    if (pending.size() > kInlineClearCount) {
      const auto slot = la_tbdr_find_idx(reinterpret_cast<const uint8_t*>(pending.data()),
                                         pending.size() * sizeof(Entry), sizeof(Entry),
                                         reinterpret_cast<uintptr_t>(tex));
      return slot < pending.size() ? &pending[slot].clear : nullptr;
    }
#endif
    for (auto& e : pending) {
      if (e.tex == tex) return &e.clear;
    }
    return nullptr;
  }

  PendingClear& GetOrAdd(const void* tex) {
    if (auto* existing = Find(tex)) return *existing;
    pending.push_back(Entry{tex, PendingClear{}});
    return pending.back().clear;
  }

  bool Take(const void* tex, PendingClear* out) {
#ifdef LARECOMP_BLOOD
    if (pending.empty()) return false;
    if (pending.size() > kInlineClearCount) {
      if (!la_tbdr_take_swap(reinterpret_cast<uint8_t*>(pending.data()),
                             pending.size() * sizeof(Entry), sizeof(Entry),
                             reinterpret_cast<uintptr_t>(tex))) {
        return false;
      }
      if (out) *out = pending.back().clear;
      pending.pop_back();
      return true;
    }
#endif
    for (size_t i = 0; i < pending.size(); ++i) {
      if (pending[i].tex == tex) {
        if (out) *out = pending[i].clear;
        pending[i] = pending.back();
        pending.pop_back();
        return true;
      }
    }
    return false;
  }

  void Erase(const void* tex) { Take(tex, nullptr); }
};

inline std::mutex& ListsMutex() {
  static std::mutex m;
  return m;
}

inline std::unordered_map<const void*, ListState*>& ListsMap() {
  static std::unordered_map<const void*, ListState*> map;
  return map;
}

inline std::atomic<uint64_t>& ListsGeneration() {
  static std::atomic<uint64_t> gen{1};
  return gen;
}

inline ListState& GetListState(const void* list) {
  thread_local uint64_t cached_gen = 0;
  thread_local const void* cached_key = nullptr;
  thread_local ListState* cached_state = nullptr;
  const uint64_t gen = ListsGeneration().load(std::memory_order_acquire);
  if (cached_gen == gen && cached_key == list && cached_state) {
    return *cached_state;
  }
  std::lock_guard<std::mutex> lock(ListsMutex());
  auto& map = ListsMap();
  auto it = map.find(list);
  ListState* state = nullptr;
  if (it == map.end()) {
    state = new ListState();
    map.emplace(list, state);
  } else {
    state = it->second;
  }
  cached_gen = ListsGeneration().load(std::memory_order_relaxed);
  cached_key = list;
  cached_state = state;
  return *state;
}

inline void DestroyListState(const void* list) {
  ListState* state = nullptr;
  {
    std::lock_guard<std::mutex> lock(ListsMutex());
    auto& map = ListsMap();
    auto it = map.find(list);
    if (it != map.end()) {
      state = it->second;
      map.erase(it);
    }
    ListsGeneration().fetch_add(1, std::memory_order_release);
  }
  delete state;
}

struct FbMeta {
  uint32_t color_count = 0;
  std::array<VkFormat, 8> color_formats = {};
  std::array<VkSampleCountFlagBits, 8> color_samples = {};
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits depth_samples = VK_SAMPLE_COUNT_1_BIT;
  bool safe_for_clear = true;  // false if >8 color attachments or mip/slice subresource view
};

inline std::mutex& FbMetaMutex() {
  static std::mutex m;
  return m;
}

inline std::unordered_map<const void*, FbMeta>& FbMetaMap() {
  static std::unordered_map<const void*, FbMeta> map;
  return map;
}

inline std::atomic<uint64_t>& FbMetaGeneration() {
  static std::atomic<uint64_t> gen{1};
  return gen;
}

inline void SetFbMeta(const void* fb, const FbMeta& meta) {
  std::lock_guard<std::mutex> lock(FbMetaMutex());
  FbMetaMap()[fb] = meta;
  FbMetaGeneration().fetch_add(1, std::memory_order_release);
}

inline bool GetFbMeta(const void* fb, FbMeta* out) {
  thread_local uint64_t cached_gen = 0;
  thread_local const void* cached_key = nullptr;
  thread_local bool cached_found = false;
  thread_local FbMeta cached_meta;
  const uint64_t gen = FbMetaGeneration().load(std::memory_order_acquire);
  if (cached_found && cached_gen == gen && cached_key == fb) {
    *out = cached_meta;
    return true;
  }
  std::lock_guard<std::mutex> lock(FbMetaMutex());
  auto& map = FbMetaMap();
  auto it = map.find(fb);
  if (it == map.end()) return false;
  *out = it->second;
  cached_gen = FbMetaGeneration().load(std::memory_order_relaxed);
  cached_key = fb;
  cached_found = true;
  cached_meta = it->second;
  return true;
}

inline void EraseFbMeta(const void* fb) {
  std::lock_guard<std::mutex> lock(FbMetaMutex());
  FbMetaMap().erase(fb);
  FbMetaGeneration().fetch_add(1, std::memory_order_release);
}

// Compatible VkRenderPass cache keyed by attachment formats, sample counts,
// depth-read-only flag, and loadOp=CLEAR mask (bits 0..7 color, 8 depth, 9 stencil).
// Per the Vulkan spec, loadOp/storeOp do not affect render-pass compatibility,
// so existing VulkanGraphicsPipeline objects remain valid without recompilation.
struct RenderPassKey {
  VkDevice device = VK_NULL_HANDLE;
  uint32_t color_count = 0;
  std::array<VkFormat, 8> color_formats = {};
  std::array<VkSampleCountFlagBits, 8> color_samples = {};
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits depth_samples = VK_SAMPLE_COUNT_1_BIT;
  uint8_t depth_read_only = 0;
  uint8_t prefer_none_read_only = 0;
  // Only standalone passes have no draws. NONE preserves untouched attachments.
  bool skip_untouched = false;
  uint16_t clear_mask = 0;

  bool operator==(const RenderPassKey& o) const {
    return device == o.device && color_count == o.color_count &&
           color_formats == o.color_formats && color_samples == o.color_samples &&
           depth_format == o.depth_format && depth_samples == o.depth_samples &&
           depth_read_only == o.depth_read_only && skip_untouched == o.skip_untouched &&
           prefer_none_read_only == o.prefer_none_read_only && clear_mask == o.clear_mask;
  }
};

struct RenderPassKeyHash {
  size_t operator()(const RenderPassKey& k) const {
    uint64_t h = uint64_t(reinterpret_cast<uintptr_t>(k.device)) ^
                 (uint64_t(k.color_count) << 1) ^ (uint64_t(k.clear_mask) << 8) ^
                 (uint64_t(k.depth_format) << 24) ^ (uint64_t(k.depth_samples) << 40) ^
                 (uint64_t(k.depth_read_only) << 48) ^ (uint64_t(k.prefer_none_read_only) << 49) ^
                 (uint64_t(k.skip_untouched) << 50);
    for (uint32_t i = 0; i < k.color_count; ++i) {
      h ^= uint64_t(k.color_formats[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      h ^= uint64_t(k.color_samples[i]) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    }
    return size_t(h);
  }
};

inline std::mutex& PassCacheMutex() {
  static std::mutex m;
  return m;
}

inline std::unordered_map<RenderPassKey, VkRenderPass, RenderPassKeyHash>& PassCache() {
  static std::unordered_map<RenderPassKey, VkRenderPass, RenderPassKeyHash> cache;
  return cache;
}

inline VkRenderPass GetOrCreateClearRenderPass(const RenderPassKey& key) {
  std::lock_guard<std::mutex> lock(PassCacheMutex());
  auto& cache = PassCache();
  if (auto it = cache.find(key); it != cache.end()) {
    return it->second;
  }
  VkAttachmentDescription attachments[9] = {};
  VkAttachmentReference color_refs[8] = {};
  uint32_t att_count = 0;
  for (uint32_t i = 0; i < key.color_count; ++i) {
    color_refs[i].attachment = att_count;
    color_refs[i].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    auto& att = attachments[att_count++];
    att.format = key.color_formats[i];
    att.samples = key.color_samples[i];
    att.loadOp = (key.clear_mask & (1u << i)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (key.skip_untouched && att.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) {
      att.loadOp = VK_ATTACHMENT_LOAD_OP_NONE_EXT;
      att.storeOp = VK_ATTACHMENT_STORE_OP_NONE_EXT;
    }
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  }
  VkAttachmentReference depth_ref = {};
  const bool has_depth = key.depth_format != VK_FORMAT_UNDEFINED;
  if (has_depth) {
    depth_ref.attachment = att_count;
    depth_ref.layout = key.depth_read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                           : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    auto& att = attachments[att_count++];
    att.format = key.depth_format;
    att.samples = key.depth_samples;
    // Keep combined depth/stencil together if either aspect is cleared.
    if (key.skip_untouched && !(key.clear_mask & (3u << 8))) {
      att.loadOp = att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_NONE_EXT;
      att.storeOp = att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_NONE_EXT;
    } else if (key.depth_read_only) {
      att.loadOp = key.prefer_none_read_only ? VK_ATTACHMENT_LOAD_OP_NONE_EXT : VK_ATTACHMENT_LOAD_OP_LOAD;
      att.storeOp = key.prefer_none_read_only ? VK_ATTACHMENT_STORE_OP_NONE_EXT : VK_ATTACHMENT_STORE_OP_STORE;
      att.stencilLoadOp = att.loadOp;
      att.stencilStoreOp = att.storeOp;
    } else {
      att.loadOp = (key.clear_mask & (1u << 8)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      att.stencilLoadOp = (key.clear_mask & (1u << 9)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
      att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    att.initialLayout = depth_ref.layout;
    att.finalLayout = depth_ref.layout;
  }
  VkSubpassDescription subpass = {};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = key.color_count;
  subpass.pColorAttachments = key.color_count ? color_refs : nullptr;
  subpass.pDepthStencilAttachment = has_depth ? &depth_ref : nullptr;

  VkRenderPassCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  info.attachmentCount = att_count;
  info.pAttachments = attachments;
  info.subpassCount = 1;
  info.pSubpasses = &subpass;

  VkRenderPass rp = VK_NULL_HANDLE;
  if (vkCreateRenderPass(key.device, &info, nullptr, &rp) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  cache.emplace(key, rp);
  return rp;
}

inline void DestroyDeviceRenderPasses(VkDevice device) {
  std::lock_guard<std::mutex> lock(PassCacheMutex());
  auto& cache = PassCache();
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->first.device == device) {
      vkDestroyRenderPass(device, it->second, nullptr);
      it = cache.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace mcla::gpu::plume_tbdr
