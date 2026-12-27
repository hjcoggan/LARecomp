// Keep the C++ oracle's multiply and add separately rounded, as in Blood.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

// Differential test: Blood exports vs the oracle in frame_pacing_rules.h.
// Fallback mode re-implements the same logic directly against the oracle;
// Blood mode calls the generated la_fpacing_* functions.
// Skipped: Update itself (template with feed_reports/read_period callbacks);
// la_fpacing_update_from_period ports its pure body with period and ages
// supplied. Measure with count 0 reads uninitialized storage in the header,
// so both sides define 0.0/0.0 there.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "frame_pacing_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "frame_pacing_rules.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>

namespace fp = mc::pacing::rules;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool SameD(double a, double b) {
  return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b) ||
         (std::isnan(a) && std::isnan(b));
}

static bool CheckD(const char* what, double got, double want) {
  if (SameD(got, want)) return true;
  std::fprintf(stderr, "%s: got=%a expected=%a\n", what, got, want);
  return false;
}

static bool CheckI(const char* what, int64_t got, int64_t want) {
  return got == want || Fail(what, static_cast<uint64_t>(got), static_cast<uint64_t>(want));
}

static bool CheckU(const char* what, uint64_t got, uint64_t want) {
  return got == want || Fail(what, got, want);
}

static bool CheckB(const char* what, bool got, bool want) {
  return got == want || Fail(what, got ? 1 : 0, want ? 1 : 0);
}

static bool CheckWanted(uint32_t flags) {
  const bool want = fp::Wanted((flags & 1) != 0, (flags & 2) != 0, (flags & 4) != 0,
                              (flags & 8) != 0, (flags & 16) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_fpacing_wanted(flags);
#else
  const bool got = (flags & 1) != 0 && (flags & 2) != 0 && (flags & 4) == 0 &&
                  (flags & 8) != 0 && (flags & 16) == 0;
#endif
  return CheckB("wanted", got, want);
}

static bool CheckConstants() {
#ifdef LARECOMP_BLOOD
  return CheckD("latency_start", la_fpacing_latency_start_ms(), fp::kLatencyStartMs) &&
         CheckD("latency_min", la_fpacing_latency_min_ms(), fp::kLatencyMinMs) &&
         CheckD("latency_max", la_fpacing_latency_max_ms(), fp::kLatencyMaxMs) &&
         CheckD("need_margin", la_fpacing_need_margin_ms(), fp::kNeedMarginMs) &&
         CheckD("coupling_margin", la_fpacing_coupling_margin_ms(), fp::kCouplingMarginMs) &&
         CheckD("rise", la_fpacing_rise_ms_per_frame(), fp::kRiseMsPerFrame) &&
         CheckD("fall", la_fpacing_fall_ms_per_frame(), fp::kFallMsPerFrame) &&
         CheckD("step_average", la_fpacing_step_average(), fp::kStepAverage) &&
         CheckU("latency_samples", la_fpacing_latency_samples(), fp::kLatencySamples) &&
         CheckU("samples_to_decide", la_fpacing_latency_samples_to_decide(),
                fp::kLatencySamplesToDecide) &&
         CheckD("gpu_late_decay", la_fpacing_gpu_late_decay(), fp::kGpuLateDecay);
#else
  return true;  // Constants are compile-time values in the header itself.
#endif
}

static bool CheckStartOf(const std::array<int64_t, 64>& targets,
                         const std::array<int64_t, 64>& starts, int64_t target) {
  fp::Plan plan;
  for (size_t i = 0; i < 64; ++i) {
    plan.planned[i].target = targets[i];
    plan.planned[i].start = starts[i];
  }
  const int64_t want = fp::StartOf(plan, target);
#ifdef LARECOMP_BLOOD
  const int64_t got = la_fpacing_start_of(targets.data(), targets.size(), starts.data(),
                                          starts.size(), target);
#else
  int64_t got = 0;
  for (size_t i = 0; i < targets.size(); ++i) {
    if (targets[i] == target) { got = starts[i]; break; }
  }
#endif
  return CheckI("start_of", got, want);
}

static bool CheckNoteReadyFull(double age, uint32_t next0, uint32_t count0) {
  fp::Plan oracle;
  oracle.sample_next = next0;
  oracle.sample_count = count0;
  oracle.samples[0] = 1.0f;
  const bool want = fp::NoteReady(oracle, age);
  std::array<float, 128> samples{};
  samples[0] = 1.0f;
  uint32_t next = next0, count = count0;
  bool got = false;
#ifdef LARECOMP_BLOOD
  got = la_fpacing_note_ready(samples.data(), samples.size(), &next, &count, age);
#else
  got = !(age <= 0.0 || age > 250.0);
  if (got) {
    samples[next0] = static_cast<float>(age);
    next = (next0 + 1) % 128;
    count = count0 < 128 ? count0 + 1 : count0;
  }
#endif
  if (!CheckB("note_ready", got, want)) return false;
  if (got != want) return false;
  if (got) {
    if (!CheckU("note_ready next", next, oracle.sample_next) ||
        !CheckU("note_ready count", count, oracle.sample_count)) return false;
    if (std::bit_cast<uint32_t>(samples[next0]) != std::bit_cast<uint32_t>(oracle.samples[next0])) {
      std::fprintf(stderr, "note_ready sample mismatch\n");
      return false;
    }
  }
  return true;
}

static bool CheckNoteScreen(double gpu_late0, double late) {
  fp::Plan oracle;
  oracle.gpu_late_ms = gpu_late0;
  const bool want = fp::NoteScreen(oracle, late);
#ifdef LARECOMP_BLOOD
  double got_late = gpu_late0;
  const bool got = la_fpacing_note_screen(&got_late, late);
#else
  const bool got = !(late <= 0.5 || late >= 20.0);
  double got_late = gpu_late0;
  if (got) got_late = std::max(gpu_late0, late);
#endif
  return CheckB("note_screen", got, want) && CheckD("note_screen late", got_late, oracle.gpu_late_ms);
}

static bool CheckMeasure(const std::array<float, 128>& samples, uint32_t count) {
  fp::Plan plan;
  for (size_t i = 0; i < 128; ++i) plan.samples[i] = samples[i];
  plan.sample_count = count;
  double want_p50 = 0.0, want_p98 = 0.0;
  if (count > 0) {
    const fp::Ages want = fp::Measure(plan);
    want_p50 = want.p50;
    want_p98 = want.p98;
  }
#ifdef LARECOMP_BLOOD
  double got_p50 = 0.0, got_p98 = 0.0;
  la_fpacing_measure(samples.data(), samples.size(), count, &got_p50, &got_p98);
#else
  double got_p50 = 0.0, got_p98 = 0.0;
  if (count > 0) {
    std::array<float, 128> sorted{};
    std::copy_n(samples.begin(), std::min<uint32_t>(count, 128), sorted.begin());
    std::sort(sorted.begin(), sorted.begin() + std::min<uint32_t>(count, 128));
    got_p50 = sorted[count / 2];
    got_p98 = sorted[(count * 98) / 100];
  }
#endif
  return CheckD("measure p50", got_p50, want_p50) && CheckD("measure p98", got_p98, want_p98);
}

static bool CheckChooseLatency(double latency, double step, double gpu_late, double p50,
                              double p98, double ticks) {
  fp::Plan oracle;
  oracle.latency = latency;
  oracle.step = step;
  oracle.gpu_late_ms = gpu_late;
  fp::ChooseLatency(oracle, fp::Ages{p50, p98}, ticks);
#ifdef LARECOMP_BLOOD
  double got_latency = latency, got_need = 0.0, got_bound = 0.0;
  la_fpacing_choose_latency(latency, step, gpu_late, p50, p98, ticks, &got_latency,
                            &got_need, &got_bound);
#else
  const double need = p98 + fp::kNeedMarginMs + gpu_late;
  double bound = fp::kLatencyMaxMs;
  if (step > 0.0) bound = std::min(bound, p50 + step / ticks - fp::kCouplingMarginMs);
  const double wanted = std::clamp(std::min(need, bound), fp::kLatencyMinMs, fp::kLatencyMaxMs) * ticks;
  double got_latency = latency + std::clamp(wanted - latency, -fp::kFallMsPerFrame * ticks,
                                            fp::kRiseMsPerFrame * ticks);
  const double got_need = need, got_bound = bound;
#endif
  return CheckD("choose_latency latency", got_latency, oracle.latency) &&
         CheckD("choose_latency need", got_need, oracle.need_ms) &&
         CheckD("choose_latency bound", got_bound, oracle.bound_ms);
}

static bool PlansEqual(const fp::Plan& a, const fp::Plan& b, const char* what) {
  auto eq_i = [&](int64_t x, int64_t y) { return x == y; };
  if (a.active != b.active || !eq_i(a.refresh_period, b.refresh_period) ||
      !eq_i(a.refresh_mode, b.refresh_mode) || !eq_i(a.ideal_target, b.ideal_target) ||
      a.refresh_phase_known != b.refresh_phase_known || a.skipped_refresh != b.skipped_refresh ||
      !eq_i(a.target, b.target) || !SameD(a.latency, b.latency) || !SameD(a.step, b.step) ||
      a.planned_next != b.planned_next || a.sample_count != b.sample_count ||
      a.sample_next != b.sample_next || !SameD(a.gpu_late_ms, b.gpu_late_ms) ||
      !SameD(a.need_ms, b.need_ms) || !SameD(a.bound_ms, b.bound_ms) ||
      !eq_i(a.last_log, b.last_log) || a.reanchors != b.reanchors) {
    std::fprintf(stderr,
                 "%s: scalar mismatch active %d/%d period %lld/%lld mode %lld/%lld ideal %lld/%lld "
                 "phase_known %d/%d skipped %d/%d target %lld/%lld latency %a/%a step %a/%a "
                 "next %u/%u count %u/%u next_s %u/%u gpu %a/%a need %a/%a bound %a/%a log %lld/%lld "
                 "reanchors %llu/%llu\n",
                 what, int(a.active), int(b.active), (long long)a.refresh_period,
                 (long long)b.refresh_period, (long long)a.refresh_mode, (long long)b.refresh_mode,
                 (long long)a.ideal_target, (long long)b.ideal_target, int(a.refresh_phase_known),
                 int(b.refresh_phase_known), int(a.skipped_refresh), int(b.skipped_refresh),
                 (long long)a.target, (long long)b.target, a.latency, b.latency, a.step, b.step,
                 a.planned_next, b.planned_next, a.sample_count, b.sample_count, a.sample_next,
                 b.sample_next, a.gpu_late_ms, b.gpu_late_ms, a.need_ms, b.need_ms, a.bound_ms,
                 b.bound_ms, (long long)a.last_log, (long long)b.last_log,
                 (unsigned long long)a.reanchors, (unsigned long long)b.reanchors);
    return false;
  }
  for (size_t i = 0; i < 64; ++i) {
    if (a.planned[i].target != b.planned[i].target || a.planned[i].start != b.planned[i].start) {
      std::fprintf(stderr, "%s: planned[%zu] mismatch\n", what, i);
      return false;
    }
  }
  for (size_t i = 0; i < 128; ++i) {
    if (std::bit_cast<uint32_t>(a.samples[i]) != std::bit_cast<uint32_t>(b.samples[i])) {
      std::fprintf(stderr, "%s: samples[%zu] mismatch\n", what, i);
      return false;
    }
  }
  return true;
}

static int64_t ApplyAdvanceFallback(fp::Plan& plan, int64_t now, int64_t period, double ticks) {
  int64_t target = now + static_cast<int64_t>(plan.latency);
  int64_t step = 0;
  if (plan.active) {
    target = std::max(target, plan.target + period);
    step = target - plan.target;
    if (step < 250.0 * ticks) {
      plan.step = plan.step > 0.0 ? plan.step + fp::kStepAverage * (step - plan.step) : step;
    }
  }
  plan.target = target;
  plan.active = true;
  plan.planned[plan.planned_next] = {target, now};
  plan.planned_next = (plan.planned_next + 1) % 64;
  return step;
}

static bool CheckAdvance(const fp::Plan& base, int64_t now, int64_t period, double ticks) {
  fp::Plan oracle = base;
  const int64_t want = fp::Advance(oracle, now, period, ticks);
  fp::Plan test = base;
#ifdef LARECOMP_BLOOD
  std::array<int64_t, 64> targets, starts;
  for (size_t i = 0; i < 64; ++i) { targets[i] = base.planned[i].target; starts[i] = base.planned[i].start; }
  uint32_t out_active = base.active ? 1u : 0u;
  int64_t out_target = base.target;
  double out_step = base.step;
  uint32_t out_next = base.planned_next;
  const int64_t got = la_fpacing_advance(base.active ? 1u : 0u, now, period, ticks, base.latency,
                                         base.target, base.step, base.planned_next,
                                         targets.data(), targets.size(), starts.data(), starts.size(),
                                         &out_active, &out_target, &out_step, &out_next);
  test.active = out_active != 0;
  test.target = out_target;
  test.step = out_step;
  test.planned_next = out_next;
  for (size_t i = 0; i < 64; ++i) { test.planned[i].target = targets[i]; test.planned[i].start = starts[i]; }
#else
  const int64_t got = ApplyAdvanceFallback(test, now, period, ticks);
#endif
  if (!CheckI("advance return", got, want)) return false;
  return PlansEqual(test, oracle, "advance");
}

static void ApplyAdvanceRefreshFallback(fp::Plan& plan, int64_t now, int64_t period,
                                        double ticks, int64_t refresh, int64_t phase, int64_t mode) {
  plan.skipped_refresh = false;
  const bool phase_known = phase > 0;
  const int64_t mode_key = mode ? mode : refresh;
  if (plan.refresh_mode != mode_key || (refresh > 0 && phase_known != plan.refresh_phase_known)) {
    plan.active = false;
    plan.refresh_mode = mode_key;
  }
  plan.refresh_period = refresh;
  plan.refresh_phase_known = phase_known;
  if (refresh <= 0 || !phase_known) {
    ApplyAdvanceFallback(plan, now, std::max(period, refresh), ticks);
    return;
  }
  const int64_t earliest = now + static_cast<int64_t>(plan.latency);
  auto boundary = [phase, refresh](int64_t t) {
    const int64_t delta = t - phase;
    return phase + (delta > 0 ? (delta + refresh - 1) / refresh : delta / refresh) * refresh;
  };
  if (!plan.active) {
    plan.ideal_target = earliest;
    plan.target = boundary(earliest);
    plan.active = true;
    plan.planned[plan.planned_next] = {plan.target, now};
    plan.planned_next = (plan.planned_next + 1) % 64;
    return;
  }
  const int64_t ideal = plan.ideal_target + std::max(period, refresh);
  const int64_t scheduled = std::max(boundary(ideal), boundary(plan.target + refresh / 2));
  plan.ideal_target = std::max(ideal, earliest);
  const int64_t next = earliest > scheduled ? boundary(earliest) : scheduled;
  const int64_t step = next - plan.target;
  plan.target = next;
  if (step < 250.0 * ticks) {
    plan.step = plan.step > 0.0 ? plan.step + fp::kStepAverage * (step - plan.step) : step;
  }
  plan.skipped_refresh = next > scheduled && plan.step <= 1.25 * refresh &&
                         plan.latency + refresh / 2.0 >= fp::kLatencyMaxMs * ticks;
  plan.planned[plan.planned_next] = {plan.target, now};
  plan.planned_next = (plan.planned_next + 1) % 64;
}

static bool CheckAdvanceRefresh(const fp::Plan& base, int64_t now, int64_t period, double ticks,
                                int64_t refresh, int64_t phase, int64_t mode) {
  fp::Plan oracle = base;
  const int64_t want = fp::AdvanceRefresh(oracle, now, period, ticks, refresh, phase, mode);
  fp::Plan test = base;
#ifdef LARECOMP_BLOOD
  std::array<int64_t, 64> targets, starts;
  for (size_t i = 0; i < 64; ++i) { targets[i] = base.planned[i].target; starts[i] = base.planned[i].start; }
  uint32_t out_active = base.active ? 1u : 0u;
  int64_t out_refresh_period = base.refresh_period;
  int64_t out_refresh_mode = base.refresh_mode;
  int64_t out_ideal = base.ideal_target;
  uint32_t out_phase_known = base.refresh_phase_known ? 1u : 0u;
  uint32_t out_skipped = base.skipped_refresh ? 1u : 0u;
  int64_t out_target = base.target;
  double out_step = base.step;
  uint32_t out_next = base.planned_next;
  const int64_t got = la_fpacing_advance_refresh(
      base.active ? 1u : 0u, base.refresh_period, base.refresh_mode, base.ideal_target,
      base.refresh_phase_known ? 1u : 0u, base.target, base.latency, base.step, base.planned_next,
      now, period, ticks, refresh, phase, mode, targets.data(), targets.size(), starts.data(),
      starts.size(), &out_active, &out_refresh_period, &out_refresh_mode, &out_ideal,
      &out_phase_known, &out_skipped, &out_target, &out_step, &out_next);
  test.active = out_active != 0;
  test.refresh_period = out_refresh_period;
  test.refresh_mode = out_refresh_mode;
  test.ideal_target = out_ideal;
  test.refresh_phase_known = out_phase_known != 0;
  test.skipped_refresh = out_skipped != 0;
  test.target = out_target;
  test.step = out_step;
  test.planned_next = out_next;
  for (size_t i = 0; i < 64; ++i) { test.planned[i].target = targets[i]; test.planned[i].start = starts[i]; }
  if (!CheckI("advance_refresh return", got, want)) return false;
  return PlansEqual(test, oracle, "advance_refresh");
#else
  ApplyAdvanceRefreshFallback(test, now, period, ticks, refresh, phase, mode);
  return PlansEqual(test, oracle, "advance_refresh");
#endif
}

static bool CheckUpdateFromPeriod(const fp::Plan& base, int64_t now, double ticks, int64_t period,
                                  int64_t refresh, int64_t phase, int64_t mode) {
  fp::Plan oracle = base;
  const int64_t want = fp::Update(oracle, now, ticks, [] {}, [&] { return period; },
                                  refresh, phase, mode);
  fp::Plan test = base;
#ifdef LARECOMP_BLOOD
  double p50 = 0.0, p98 = 0.0;
  if (base.sample_count >= fp::kLatencySamplesToDecide && base.sample_count > 0) {
    const fp::Ages ages = fp::Measure(base);
    p50 = ages.p50;
    p98 = ages.p98;
  }
  std::array<int64_t, 64> targets, starts;
  for (size_t i = 0; i < 64; ++i) { targets[i] = base.planned[i].target; starts[i] = base.planned[i].start; }
  uint32_t out_active = base.active ? 1u : 0u;
  int64_t out_refresh_period = base.refresh_period;
  int64_t out_refresh_mode = base.refresh_mode;
  int64_t out_ideal = base.ideal_target;
  uint32_t out_phase_known = base.refresh_phase_known ? 1u : 0u;
  uint32_t out_skipped = base.skipped_refresh ? 1u : 0u;
  int64_t out_target = base.target;
  double out_latency = base.latency;
  double out_step = base.step;
  uint32_t out_next = base.planned_next;
  double out_gpu_late = base.gpu_late_ms;
  double out_need = base.need_ms;
  double out_bound = base.bound_ms;
  uint64_t out_reanchors = base.reanchors;
  const int64_t got = la_fpacing_update_from_period(
      base.active ? 1u : 0u, base.refresh_period, base.refresh_mode, base.ideal_target,
      base.refresh_phase_known ? 1u : 0u, base.target, base.latency, base.step, base.planned_next,
      base.sample_count, base.gpu_late_ms, base.need_ms, base.bound_ms, base.reanchors, p50, p98,
      now, ticks, period, refresh, phase, mode, targets.data(), targets.size(), starts.data(),
      starts.size(), &out_active, &out_refresh_period, &out_refresh_mode, &out_ideal,
      &out_phase_known, &out_skipped, &out_target, &out_latency, &out_step, &out_next,
      &out_gpu_late, &out_need, &out_bound, &out_reanchors);
  test.active = out_active != 0;
  test.refresh_period = out_refresh_period;
  test.refresh_mode = out_refresh_mode;
  test.ideal_target = out_ideal;
  test.refresh_phase_known = out_phase_known != 0;
  test.skipped_refresh = out_skipped != 0;
  test.target = out_target;
  test.latency = out_latency;
  test.step = out_step;
  test.planned_next = out_next;
  test.gpu_late_ms = out_gpu_late;
  test.need_ms = out_need;
  test.bound_ms = out_bound;
  test.reanchors = out_reanchors;
  for (size_t i = 0; i < 64; ++i) { test.planned[i].target = targets[i]; test.planned[i].start = starts[i]; }
  if (!CheckI("update_from_period return", got, want)) return false;
  return PlansEqual(test, oracle, "update_from_period");
#else
  // Fallback: replay the pure body of Update directly.
  if (test.latency <= 0.0) test.latency = fp::kLatencyStartMs * ticks;
  test.gpu_late_ms *= fp::kGpuLateDecay;
  if (test.sample_count >= fp::kLatencySamplesToDecide && test.sample_count > 0) {
    fp::ChooseLatency(test, fp::Measure(test), ticks);
  }
  const int64_t horizon = std::max(static_cast<int64_t>(100.0 * ticks),
                                   2 * std::max(period, refresh) + refresh +
                                       static_cast<int64_t>(test.latency));
  if (test.active && test.target > now && test.target - now > horizon) {
    test.active = false;
    ++test.reanchors;
  }
  ApplyAdvanceRefreshFallback(test, now, period, ticks, refresh, phase, mode);
  return PlansEqual(test, oracle, "update_from_period");
#endif
}

static fp::Plan RandomPlan(std::mt19937_64& rng) {
  fp::Plan plan;
  plan.active = (rng() & 1) != 0;
  plan.refresh_period = static_cast<int64_t>(rng() % 2001) - 100;
  plan.refresh_mode = static_cast<int64_t>(rng() % 11) - 5;
  plan.ideal_target = static_cast<int64_t>(rng() % 200001) - 100000;
  plan.refresh_phase_known = (rng() & 1) != 0;
  plan.skipped_refresh = (rng() & 1) != 0;
  plan.target = static_cast<int64_t>(rng() % 200001) - 100000;
  plan.latency = static_cast<double>(static_cast<int64_t>(rng() % 10001) - 500);
  plan.step = static_cast<double>(static_cast<int64_t>(rng() % 5001) - 100);
  plan.planned_next = static_cast<uint32_t>(rng() % 64);
  plan.sample_count = static_cast<uint32_t>(rng() % 129);
  plan.sample_next = static_cast<uint32_t>(rng() % 128);
  plan.gpu_late_ms = static_cast<double>(static_cast<int64_t>(rng() % 4001) - 1000) / 100.0;
  plan.need_ms = static_cast<double>(rng() % 1000) / 10.0;
  plan.bound_ms = static_cast<double>(rng() % 1000) / 10.0;
  plan.last_log = static_cast<int64_t>(rng() % 1000);
  plan.reanchors = rng() % 10;
  for (size_t i = 0; i < 64; ++i) {
    plan.planned[i].target = static_cast<int64_t>(rng() % 200001) - 100000;
    plan.planned[i].start = static_cast<int64_t>(rng() % 200001) - 100000;
  }
  for (size_t i = 0; i < 128; ++i) {
    plan.samples[i] = static_cast<float>(static_cast<int64_t>(rng() % 301) - 10);
  }
  return plan;
}

int main() {
  if (!CheckConstants()) return 1;
  for (uint32_t flags = 0; flags < 32; ++flags) {
    if (!CheckWanted(flags)) return 1;
  }
  if (!CheckWanted(0xFFFFFFFFu)) return 1;

  // StartOf: duplicates, absent, first and last slots.
  {
    std::array<int64_t, 64> targets{};
    std::array<int64_t, 64> starts{};
    for (size_t i = 0; i < 64; ++i) { targets[i] = static_cast<int64_t>(i * 10); starts[i] = static_cast<int64_t>(i); }
    targets[5] = 50;
    targets[9] = 50;
    for (int64_t t : {0, 50, 630, 999, -1}) {
      if (!CheckStartOf(targets, starts, t)) return 1;
    }
  }

  // NoteReady / NoteScreen boundaries, including NaN and infinities.
  const double ages[] = {-1.0, -0.0, 0.0, 0.5, 1.0, 250.0, 250.0001, 251.0,
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()};
  for (double age : ages) {
    for (uint32_t next : {0u, 1u, 127u}) {
      for (uint32_t count : {0u, 1u, 127u, 128u}) {
        if (!CheckNoteReadyFull(age, next, count)) return 1;
      }
    }
  }
  const double lates[] = {-1.0, 0.5, 0.5001, 10.0, 19.999, 20.0, 21.0,
                          std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()};
  for (double gpu : {0.0, 5.0, 19.999}) {
    for (double late : lates) {
      if (!CheckNoteScreen(gpu, late)) return 1;
    }
  }

  // Measure: empty, single, unsorted, full, duplicate values.
  {
    std::array<float, 128> samples{};
    for (size_t i = 0; i < 128; ++i) samples[i] = static_cast<float>(128 - i);
    for (uint32_t count : {0u, 1u, 2u, 3u, 16u, 64u, 127u, 128u}) {
      if (!CheckMeasure(samples, count)) return 1;
    }
    std::array<float, 128> dup{};
    dup.fill(7.5f);
    if (!CheckMeasure(dup, 128)) return 1;
  }

  // ChooseLatency boundaries and non-finite inputs.
  const double dpool[] = {-100.0, -0.0, 0.0, 4.0, 10.0, 45.0, 100.0, 1000.0,
                          std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()};
  for (double latency : dpool) {
    for (double step : {0.0, 1.0, 100.0, -1.0}) {
      for (double ticks : {0.5, 1.0, 10.0, 100.0}) {
        if (!CheckChooseLatency(latency, step, 5.0, 10.0, 20.0, ticks)) return 1;
        if (!CheckChooseLatency(latency, step, 0.0, 0.0, 0.0, ticks)) return 1;
      }
    }
  }
  if (!CheckChooseLatency(100.0, 100.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 10.0, 10.0)) return 1;
  if (!CheckChooseLatency(100.0, 100.0, 0.0, 10.0, std::numeric_limits<double>::quiet_NaN(), 10.0)) return 1;

  // Helpers.
  for (double latency : {-1.0, 0.0, 5.0, 100.0}) {
#ifdef LARECOMP_BLOOD
    const double got_init = la_fpacing_initial_latency(latency, 10.0);
    const double got_decay = la_fpacing_decay_gpu_late(latency);
#else
    const double got_init = latency <= 0.0 ? fp::kLatencyStartMs * 10.0 : latency;
    const double got_decay = latency * fp::kGpuLateDecay;
#endif
    if (!CheckD("initial_latency", got_init,
                latency <= 0.0 ? fp::kLatencyStartMs * 10.0 : latency)) return 1;
    if (!CheckD("decay", got_decay, latency * fp::kGpuLateDecay)) return 1;
  }
  for (int64_t period : {-100, 0, 50, 1000}) {
    for (int64_t refresh : {-100, 0, 100, 2000}) {
      for (double latency : {0.0, 200.0, 5000.0}) {
#ifdef LARECOMP_BLOOD
        const int64_t got = la_fpacing_update_horizon(period, refresh, latency, 10.0);
#else
        const int64_t got = std::max(static_cast<int64_t>(100.0 * 10.0),
                                     2 * std::max(period, refresh) + refresh +
                                         static_cast<int64_t>(latency));
#endif
        const int64_t want = std::max(static_cast<int64_t>(100.0 * 10.0),
                                      2 * std::max(period, refresh) + refresh +
                                          static_cast<int64_t>(latency));
        if (!CheckI("horizon", got, want)) return 1;
      }
    }
  }
  for (uint32_t active : {0u, 1u}) {
    for (int64_t target : {0, 1000, 2000}) {
      for (int64_t now : {0, 1000}) {
        for (int64_t horizon : {0, 999, 1000}) {
#ifdef LARECOMP_BLOOD
          const bool got = la_fpacing_should_reanchor(active, target, now, horizon);
#else
          const bool got = active != 0 && target > now && target - now > horizon;
#endif
          const bool want = active != 0 && target > now && target - now > horizon;
          if (!CheckB("should_reanchor", got, want)) return 1;
        }
      }
    }
  }

  // Advance / AdvanceRefresh / UpdateFromPeriod on hand-built plans.
  {
    fp::Plan base;
    base.active = true;
    base.target = 1000;
    base.latency = 200.0;
    base.step = 10.0;
    base.planned_next = 63;
    if (!CheckAdvance(base, 500, 100, 10.0)) return 1;
    if (!CheckAdvanceRefresh(base, 500, 100, 10.0, 0, 0, 0)) return 1;
    if (!CheckAdvanceRefresh(base, 500, 100, 10.0, 100, 50, 0)) return 1;
    if (!CheckAdvanceRefresh(base, 500, 100, 10.0, 100, 50, 7)) return 1;
    fp::Plan empty;
    empty.sample_count = 16;
    for (size_t i = 0; i < 128; ++i) empty.samples[i] = 10.0f;
    if (!CheckUpdateFromPeriod(empty, 1000, 10.0, 100, 100, 50, 0)) return 1;
    if (!CheckUpdateFromPeriod(empty, 1000, 10.0, 100, 0, 0, 0)) return 1;
  }

  // 50,000 randomized trials.
  std::mt19937_64 rng(0xF00D);
  const double fticks[] = {0.5, 1.0, 10.0, 100.0};
  for (uint32_t i = 0; i < 50000; ++i) {
    const fp::Plan base = RandomPlan(rng);
    const int64_t now = static_cast<int64_t>(rng() % 200001) - 100000;
    const int64_t period = static_cast<int64_t>(rng() % 2001) - 100;
    const int64_t refresh = static_cast<int64_t>(rng() % 2001) - 100;
    const int64_t phase = static_cast<int64_t>(rng() % 2001) - 100;
    const int64_t mode = static_cast<int64_t>(rng() % 11) - 5;
    const double ticks = fticks[rng() % 4];
    if (!CheckAdvance(base, now, period, ticks)) return 1;
    if (!CheckAdvanceRefresh(base, now, period, ticks, refresh, phase, mode)) return 1;
    if (!CheckUpdateFromPeriod(base, now, ticks, period, refresh, phase, mode)) return 1;
    std::array<float, 128> samples{};
    for (size_t k = 0; k < 128; ++k) samples[k] = static_cast<float>(static_cast<int64_t>(rng() % 301) - 10);
    if (!CheckMeasure(samples, static_cast<uint32_t>(rng() % 129))) return 1;
    if (!CheckChooseLatency(base.latency, base.step, base.gpu_late_ms,
                            static_cast<double>(rng() % 1001) / 10.0,
                            static_cast<double>(rng() % 1001) / 10.0, ticks)) return 1;
    if (!CheckNoteReadyFull(static_cast<double>(static_cast<int64_t>(rng() % 301) - 10),
                            static_cast<uint32_t>(rng() % 128), static_cast<uint32_t>(rng() % 129))) return 1;
    if (!CheckNoteScreen(base.gpu_late_ms,
                         static_cast<double>(static_cast<int64_t>(rng() % 4001) - 1000) / 100.0)) return 1;
  }
  std::printf("frame_pacing: exhaustive boundaries and 50000 randomized trials passed\n");
  return 0;
}
