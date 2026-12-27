// Keep the C++ oracle's multiply and add separately rounded, as in Blood.
#ifdef __clang__
#pragma clang fp contract(off)
#endif

// Keep the C++ oracle independent when the production header dispatches to Blood.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "cascade_fit_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "cascade_fit_rules.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace cfit = mcla::gpu::cascade_fit;
using Double = std::numeric_limits<double>;
using Float = std::numeric_limits<float>;

static bool SameD(double actual, double expected) {
  return std::bit_cast<uint64_t>(actual) == std::bit_cast<uint64_t>(expected) ||
         (std::isnan(actual) && std::isnan(expected));
}
static bool SameF(float actual, float expected) {
  return std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected) ||
         (std::isnan(actual) && std::isnan(expected));
}

static bool CheckMotionBound(double travel, double cosine, double lever) {
#ifdef LARECOMP_BLOOD
  const double actual = la_cfit_motion_bound(travel, cosine, lever);
#else
  const double actual = travel + lever * std::sqrt(std::max(0.0, 2.0 - 2.0 * cosine));
#endif
  const double expected = cfit::MotionBound(travel, cosine, lever);
  if (SameD(actual, expected)) return true;
  std::fprintf(stderr, "motion_bound travel=%a cosine=%a lever=%a actual=%a expected=%a\n",
               travel, cosine, lever, actual, expected);
  return false;
}

static bool CheckFitMargin(double lever) {
#ifdef LARECOMP_BLOOD
  const double actual = la_cfit_fit_margin(lever);
#else
  const double actual = 3.0 + 0.070 * lever;
#endif
  const double expected = cfit::FitMargin(lever);
  if (SameD(actual, expected)) return true;
  std::fprintf(stderr, "fit_margin lever=%a actual=%a expected=%a\n", lever, actual, expected);
  return false;
}

static bool CheckHoldCovers(double travel, double cosine, double lever) {
#ifdef LARECOMP_BLOOD
  const bool actual = la_cfit_hold_covers(travel, cosine, lever);
#else
  const bool actual = travel + lever * std::sqrt(std::max(0.0, 2.0 - 2.0 * cosine)) <= 3.0 + 0.070 * lever;
#endif
  const bool expected = cfit::HoldCovers(travel, cosine, lever);
  if (actual == expected) return true;
  std::fprintf(stderr, "hold_covers travel=%a cosine=%a lever=%a actual=%d expected=%d\n",
               travel, cosine, lever, int(actual), int(expected));
  return false;
}

static bool CheckPadPlane(double nx, double ny, double nz, float w, double margin) {
#ifdef LARECOMP_BLOOD
  const float actual = la_cfit_pad_plane(nx, ny, nz, w, margin);
#else
  const float actual = float(double(w) + std::sqrt(nx * nx + ny * ny + nz * nz) * margin);
#endif
  const float expected = cfit::PadPlane({nx, ny, nz}, w, margin);
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "pad_plane n=%a,%a,%a w=%a margin=%a actual=%a expected=%a\n",
               nx, ny, nz, w, margin, actual, expected);
  return false;
}

static bool CheckSelectFar(float stock, float inner, double required, float previous) {
#ifdef LARECOMP_BLOOD
  const float actual = la_cfit_select_far(stock, inner, required, previous);
#else
  float actual;
  if (required >= double(stock)) {
    actual = stock;
  } else {
    const double minimum = double(inner) + 8.0;
    const double target = required < minimum ? minimum : required;
    const double rounded = std::ceil(target / 8.0) * 8.0;
    const float band = rounded < double(stock) ? float(rounded) : stock;
    actual = previous >= band && previous <= stock && previous - band <= 8.0 ? previous : band;
  }
#endif
  const float expected = cfit::SelectFar(stock, inner, required, previous);
  if (SameF(actual, expected)) return true;
  std::fprintf(stderr, "select_far stock=%a inner=%a required=%a previous=%a actual=%a expected=%a\n",
               stock, inner, required, previous, actual, expected);
  return false;
}

static bool CheckLinearDepth(float stored, double l0, double l1, double l2, double l3) {
#ifdef LARECOMP_BLOOD
  const double actual = la_cfit_linear_depth(stored, l0, l1, l2, l3);
#else
  double actual = 0.0;
  if (stored > 0.0f && stored <= 1.0f) {
    const double ndc = 1.0 - double(stored);
    const double den = l0 - ndc * l1;
    if (den != 0.0) {
      const double depth = (l2 - ndc * l3) / den;
      if (std::isfinite(depth) && depth > 0.0) actual = depth;
    }
  }
#endif
  const double expected = cfit::LinearDepth(stored, {l0, l1, l2, l3});
  if (SameD(actual, expected)) return true;
  std::fprintf(stderr, "linear_depth stored=%a lens=%a,%a,%a,%a actual=%a expected=%a\n",
               stored, l0, l1, l2, l3, actual, expected);
  return false;
}

static bool CheckVisibleFar(const cfit::Pose& sample, const cfit::Pose& current, double depth,
                            double stock_far) {
#ifdef LARECOMP_BLOOD
  const double actual = la_cfit_visible_far(
      sample.eye[0], sample.eye[1], sample.eye[2], sample.forward[0], sample.forward[1],
      sample.forward[2], sample.up[0], sample.up[1], sample.up[2], current.eye[0], current.eye[1],
      current.eye[2], current.forward[0], current.forward[1], current.forward[2], current.up[0],
      current.up[1], current.up[2], depth, stock_far);
#else
  const double dx = sample.eye[0] - current.eye[0];
  const double dy = sample.eye[1] - current.eye[1];
  const double dz = sample.eye[2] - current.eye[2];
  const double travel = std::sqrt(dx * dx + dy * dy + dz * dz);
  const double forward = sample.forward[0] * current.forward[0] + sample.forward[1] * current.forward[1] +
                         sample.forward[2] * current.forward[2];
  const double up = sample.up[0] * current.up[0] + sample.up[1] * current.up[1] + sample.up[2] * current.up[2];
  const double cosine = std::min(forward, up);
  double actual = stock_far;
  if (depth > 0.0 && depth < stock_far && travel <= 8.0 && cosine >= 0.998629535) {
    actual = std::min(stock_far, depth + 12.0 + 3.0 + travel +
                                     stock_far * std::sqrt(std::max(0.0, 2.0 - 2.0 * cosine)));
  }
#endif
  const double expected = cfit::VisibleFar(sample, current, depth, stock_far);
  if (SameD(actual, expected)) return true;
  std::fprintf(stderr,
               "visible_far sample eye=%a,%a,%a fwd=%a,%a,%a up=%a,%a,%a current eye=%a,%a,%a "
               "fwd=%a,%a,%a up=%a,%a,%a depth=%a stock=%a actual=%a expected=%a\n",
               sample.eye[0], sample.eye[1], sample.eye[2], sample.forward[0], sample.forward[1],
               sample.forward[2], sample.up[0], sample.up[1], sample.up[2], current.eye[0],
               current.eye[1], current.eye[2], current.forward[0], current.forward[1],
               current.forward[2], current.up[0], current.up[1], current.up[2], depth, stock_far,
               actual, expected);
  return false;
}

int main() {
  const double dpool[] = {0.0, -0.0, 1.0, -1.0, 2.0, 0.5, -0.5, 3.0, 8.0, -8.0, 12.0, 100.0,
                          0.998629535, std::nextafter(0.998629535, 1.0), std::nextafter(0.998629535, 0.0),
                          Double::denorm_min(), -Double::denorm_min(), Double::min(), -Double::min(),
                          Double::max(), -Double::max(), Double::infinity(), -Double::infinity(),
                          Double::quiet_NaN(), 1e-300, -1e-300, 1e300};
  const float fpool[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 8.0f, 16.0f, 100.0f, Float::denorm_min(),
                         -Float::denorm_min(), Float::min(), Float::max(), Float::infinity(),
                         -Float::infinity(), Float::quiet_NaN()};
  int cases = 0;

  for (double lever : dpool) {
    if (!CheckFitMargin(lever)) return 1;
    ++cases;
  }
  for (double travel : dpool) {
    for (double cosine : dpool) {
      for (double lever : {0.0, 1.0, 4.0, -1.0, Double::denorm_min(), Double::infinity(),
                           Double::quiet_NaN()}) {
        if (!CheckMotionBound(travel, cosine, lever) || !CheckHoldCovers(travel, cosine, lever))
          return 1;
        cases += 2;
      }
    }
  }
  // PadPlane: axis-aligned and 3-4-5 normals, plus specials in each slot.
  const double npool[] = {0.0, -0.0, 1.0, -1.0, 3.0, 4.0, -3.0, -4.0, Double::denorm_min(),
                          Double::infinity(), Double::quiet_NaN()};
  for (double nx : npool) {
    for (double ny : npool) {
      for (double nz : npool) {
        if (!CheckPadPlane(nx, ny, nz, 1.0f, 2.0) || !CheckPadPlane(nx, ny, nz, -1.0f, -0.5)) return 1;
        cases += 2;
      }
    }
  }
  for (float w : fpool) {
    for (double margin : {0.0, -0.0, 1.0, -1.0, 2.0, Double::denorm_min(), Double::infinity(),
                         Double::quiet_NaN()}) {
      if (!CheckPadPlane(3.0, 4.0, 0.0, w, margin)) return 1;
      ++cases;
    }
  }
  for (float stock : fpool) {
    for (float inner : fpool) {
      for (double required : {0.0, -0.0, 8.0, 16.0, 16.1, 24.0, 100.0, -1.0, Double::denorm_min(),
                              Double::infinity(), -Double::infinity(), Double::quiet_NaN()}) {
        for (float previous : {0.0f, 16.0f, 24.0f, 32.0f, 40.0f, 100.0f, Float::quiet_NaN()}) {
          if (!CheckSelectFar(stock, inner, required, previous)) return 1;
          ++cases;
        }
      }
    }
  }
  const double lens_pool[] = {0.0, -0.0, 1.0, 2.0, 5.0, -1.0, Double::denorm_min(),
                              Double::infinity(), Double::quiet_NaN()};
  for (float stored : fpool) {
    for (double l0 : lens_pool) {
      for (double l1 : lens_pool) {
        for (double l2 : lens_pool) {
          for (double l3 : lens_pool) {
            if (!CheckLinearDepth(stored, l0, l1, l2, l3)) return 1;
            ++cases;
          }
        }
      }
    }
  }
  // VisibleFar: axis poses, travel exactly 8, cosine exactly at the gate.
  const cfit::Vec axes[] = {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
  const cfit::Vec eyes[] = {{0, 0, 0}, {8, 0, 0}, {9, 0, 0}, {-8, 0, 0}, {0, 8, 0}, {0, 0, 8}};
  for (const cfit::Vec& seye : eyes) {
    for (const cfit::Vec& sfwd : axes) {
      for (const cfit::Vec& sup : axes) {
        for (const cfit::Vec& cfwd : axes) {
          for (const cfit::Vec& cup : axes) {
            for (double depth : {0.0, 10.0, 100.0, -1.0, Double::infinity(), Double::quiet_NaN()}) {
              for (double stock : {100.0, 10.0, 0.0, Double::infinity(), Double::quiet_NaN()}) {
                if (!CheckVisibleFar({seye, sfwd, sup}, {{0, 0, 0}, cfwd, cup}, depth, stock)) return 1;
                ++cases;
              }
            }
          }
        }
      }
    }
  }
  // Boundary cosine: forward tilted so dot with (0,0,1) is exactly the gate.
  for (double cosine : {0.998629535, std::nextafter(0.998629535, 1.0),
                        std::nextafter(0.998629535, 0.0), 1.0, 0.999, 0.998}) {
    const double s = std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
    if (!CheckVisibleFar({{0, 0, 0}, {s, 0, cosine}, {0, 1, 0}}, {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}},
                         10.0, 100.0))
      return 1;
    if (!CheckVisibleFar({{8, 0, 0}, {s, 0, cosine}, {0, 1, 0}}, {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}},
                         10.0, 100.0))
      return 1;
    cases += 2;
  }

  std::mt19937_64 rng(0xC417);
  const auto raw_d = [&] { return std::bit_cast<double>(rng()); };
  const auto raw_f = [&] { return std::bit_cast<float>(uint32_t(rng())); };
  const auto pick_d = [&] { return rng() % 3 == 0 ? raw_d() : dpool[rng() % 26]; };
  const auto pick_f = [&] { return rng() % 3 == 0 ? raw_f() : fpool[rng() % 15]; };
  for (uint32_t i = 0; i < 50000; ++i) {
    const double travel = pick_d(), cosine = pick_d(), lever = pick_d();
    if (!CheckMotionBound(travel, cosine, lever) || !CheckFitMargin(lever) ||
        !CheckHoldCovers(travel, cosine, lever))
      return 1;
    if (!CheckPadPlane(pick_d(), pick_d(), pick_d(), pick_f(), pick_d())) return 1;
    if (!CheckSelectFar(pick_f(), pick_f(), pick_d(), pick_f())) return 1;
    if (!CheckLinearDepth(pick_f(), pick_d(), pick_d(), pick_d(), pick_d())) return 1;
    // Structured poses so the VisibleFar gate is exercised, not just raw bits.
    const cfit::Vec seye = {pick_d(), pick_d(), pick_d()};
    const cfit::Vec sfwd = axes[rng() % 4];
    const cfit::Vec sup = axes[rng() % 4];
    const cfit::Vec cfwd = axes[rng() % 4];
    const cfit::Vec cup = axes[rng() % 4];
    if (!CheckVisibleFar({seye, sfwd, sup}, {{0, 0, 0}, cfwd, cup}, pick_d(), pick_d())) return 1;
  }
  std::printf("cascade fit: %d edge cases and 50000 randomized trials passed\n", cases);
  return 0;
}
