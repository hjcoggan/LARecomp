#pragma once

#include <atomic>
#include <cstdint>
#include <type_traits>

#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

namespace mcla::gpu {

// Probe the driver only when a process exit can leave the device for OS cleanup.
template <typename ProbeDeviceLoss>
constexpr bool ShouldSkipDeviceTeardown(bool enabled, bool fast_exit, bool diagnostics,
                                        ProbeDeviceLoss probe_device_loss) {
  return enabled && fast_exit && !diagnostics && !probe_device_loss();
}

// Predict teardown when the device is created, using the exit settings and assuming a healthy device.
constexpr bool ReleasesDeviceAtExit(bool skip_enabled, bool fast_exit, bool diagnostics) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_shutdown_releases_device_at_exit(
        uint32_t(skip_enabled) | (uint32_t(fast_exit) << 1) | (uint32_t(diagnostics) << 2));
  }
#endif
  return !ShouldSkipDeviceTeardown(skip_enabled, fast_exit, diagnostics, [] { return false; });
}

enum class DeviceTeardown { kOrderly, kLeaveFinalObjects, kRetainLostDevice };

constexpr DeviceTeardown PlanDeviceTeardown(bool device_lost, bool skip_enabled, bool fast_exit,
                                            bool diagnostics) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return DeviceTeardown(la_shutdown_plan_device_teardown(
        uint32_t(device_lost) | (uint32_t(skip_enabled) << 1) | (uint32_t(fast_exit) << 2) |
        (uint32_t(diagnostics) << 3)));
  }
#endif
  if (device_lost) return DeviceTeardown::kRetainLostDevice;
  return ReleasesDeviceAtExit(skip_enabled, fast_exit, diagnostics)
             ? DeviceTeardown::kOrderly : DeviceTeardown::kLeaveFinalObjects;
}

// Use the count from closing the admission gate. If it is zero, no worker
// can enter another driver build or vendor operation while shutdown joins it.
constexpr bool RetainRendererAtExit(bool device_lost, uint32_t admitted_work, bool autosaving) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_shutdown_retain_renderer_at_exit(
        uint32_t(device_lost) | (uint32_t(autosaving) << 1), admitted_work);
  }
#endif
  return device_lost || admitted_work != 0 || autosaving;
}

// A stuck render thread keeps its resources even if the device still answers.
// Probe on this path so a removal that stopped it can still be reported.
template <typename Probe>
bool RetainRendererOnStopTimeout(bool stopped, Probe probe_loss) {
  if (stopped) return false;
  probe_loss();
  return true;
}

template <typename RetainIfLost, typename Join>
bool JoinUnlessDeviceLost(const char* checkpoint, RetainIfLost retain_if_lost, Join join) {
  if (retain_if_lost(checkpoint)) return false;
  join();
  return true;
}

enum class PipelineAutosave { kIdle, kDriverCache, kGuestRecords };

constexpr PipelineAutosave PipelineAutosaveFor(bool writes_guest_records) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return PipelineAutosave(la_shutdown_pipeline_autosave_for(uint32_t(writes_guest_records)));
  }
#endif
  return writes_guest_records ? PipelineAutosave::kGuestRecords : PipelineAutosave::kDriverCache;
}

constexpr bool CanSaveGuestRecordsAtExit(PipelineAutosave autosave) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    return la_shutdown_can_save_guest_records(uint32_t(autosave));
  }
#endif
  return autosave != PipelineAutosave::kGuestRecords;
}

struct RetainedWindowTeardown {
  bool detach_latency;
  bool drain_queues;
  bool native_surface;

  constexpr bool CanReleaseSwapChain(bool latency_detached, bool queues_drained) const {
#ifdef LARECOMP_BLOOD
    if (!std::is_constant_evaluated()) {
      const uint32_t plan = uint32_t(detach_latency) | (uint32_t(drain_queues) << 1) |
                            (uint32_t(native_surface) << 2);
      return la_shutdown_can_release_swap_chain(
          plan, uint32_t(latency_detached) | (uint32_t(queues_drained) << 1));
    }
#endif
    return detach_latency && native_surface && latency_detached && (!drain_queues || queues_drained);
  }
};

constexpr RetainedWindowTeardown PlanRetainedWindowTeardown(
    bool device_lost, bool presentation_stopped, bool vulkan, bool interposed) {
#ifdef LARECOMP_BLOOD
  if (!std::is_constant_evaluated()) {
    const uint32_t plan = la_shutdown_plan_retained_window(
        uint32_t(device_lost) | (uint32_t(presentation_stopped) << 1) | (uint32_t(vulkan) << 2) |
        (uint32_t(interposed) << 3));
    return {(plan & 1u) != 0, (plan & 2u) != 0, (plan & 4u) != 0};
  }
#endif
  const bool native_surface = vulkan && !interposed;
  return {presentation_stopped && (device_lost || vulkan),
          presentation_stopped && !device_lost && native_surface, native_surface};
}

// Close and build admission use the same atomic word. Once Close sees zero
// active builds, nobody can enter a driver compile while shutdown joins them.
class PipelineBuildGate {
 public:
  class Attempt {
   public:
    explicit Attempt(PipelineBuildGate& gate) {
      uint32_t state = gate.state_.load();
      while (!(state & kClosed)) {
        if (gate.state_.compare_exchange_weak(state, state + 1)) {
          gate_ = &gate;
          break;
        }
      }
    }
    ~Attempt() {
      if (gate_) gate_->state_.fetch_sub(1);
    }
    Attempt(const Attempt&) = delete;
    Attempt& operator=(const Attempt&) = delete;
    explicit operator bool() const { return gate_ != nullptr; }

   private:
    PipelineBuildGate* gate_ = nullptr;
  };

  uint32_t Close() { return state_.fetch_or(kClosed) & ~kClosed; }
  bool Closed() const { return (state_.load() & kClosed) != 0; }

 private:
  static constexpr uint32_t kClosed = uint32_t{1} << 31;
  std::atomic<uint32_t> state_{0};
};

}  // namespace mcla::gpu
