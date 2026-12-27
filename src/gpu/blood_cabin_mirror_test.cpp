// Differential test: Blood exports vs the oracle in cabin_mirror_rules.h.
// Fallback mode re-implements the same flag packing directly against the
// oracle; Blood mode calls the generated la_cmirror_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "cabin_mirror_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "cabin_mirror_rules.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace cm = mcla::gpu::cabin_mirror;
namespace mv = mcla::gpu::mirror_view;
namespace temporal_ns = mcla::gpu::temporal;
namespace car = mcla::gpu::car_mirror;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}
static bool Close(const char* what, double got, double want) {
  if (std::isnan(want)) return std::isnan(got) || Fail(what, 0, 1);
  if (std::isnan(got)) return Fail(what, 1, 0);
  const double tol = 1e-12 * std::max(1.0, std::fabs(want));
  return std::fabs(got - want) <= tol || Fail(what, 0, 1);
}
static bool EqV3(const char* what, mv::V3 got, mv::V3 want) {
  return Close(what, got.x, want.x) && Close(what, got.y, want.y) && Close(what, got.z, want.z);
}

static bool CheckCross(mv::V3 a, mv::V3 b) {
  const mv::V3 want = cm::Cross(a, b);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_cross(a.x, a.y, a.z, b.x, b.y, b.z, &x, &y, &z);
  return EqV3("cross", {x, y, z}, want);
#else
  return EqV3("cross", {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}, want);
#endif
}

static temporal_ns::Mat4 MatFrom(const std::array<double, 16>& v) {
  temporal_ns::Mat4 m{};
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) m.m[i][j] = v[size_t(i * 4 + j)];
  return m;
}

static bool CheckVector(mv::V3 p, const std::array<double, 16>& mv16) {
  const temporal_ns::Mat4 m = MatFrom(mv16);
  const mv::V3 want = cm::Vector(p, m);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_vector(p.x, p.y, p.z, mv16[0], mv16[1], mv16[2], mv16[3], mv16[4], mv16[5], mv16[6], mv16[7],
                     mv16[8], mv16[9], mv16[10], mv16[11], mv16[12], mv16[13], mv16[14], mv16[15], &x, &y, &z);
  return EqV3("vector", {x, y, z}, want);
#else
  return EqV3("vector", {p.x * m.m[0][0] + p.y * m.m[1][0] + p.z * m.m[2][0],
                         p.x * m.m[0][1] + p.y * m.m[1][1] + p.z * m.m[2][1],
                         p.x * m.m[0][2] + p.y * m.m[1][2] + p.z * m.m[2][2]}, want);
#endif
}

static bool CheckPoint(mv::V3 p, const std::array<double, 16>& mv16) {
  const temporal_ns::Mat4 m = MatFrom(mv16);
  const mv::V3 want = cm::Point(p, m);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_point(p.x, p.y, p.z, mv16[0], mv16[1], mv16[2], mv16[3], mv16[4], mv16[5], mv16[6], mv16[7],
                   mv16[8], mv16[9], mv16[10], mv16[11], mv16[12], mv16[13], mv16[14], mv16[15], &x, &y, &z);
  return EqV3("point", {x, y, z}, want);
#else
  return EqV3("point", {p.x * m.m[0][0] + p.y * m.m[1][0] + p.z * m.m[2][0] + m.m[3][0],
                         p.x * m.m[0][1] + p.y * m.m[1][1] + p.z * m.m[2][1] + m.m[3][1],
                         p.x * m.m[0][2] + p.y * m.m[1][2] + p.z * m.m[2][2] + m.m[3][2]}, want);
#endif
}

static bool CheckClass(uint32_t cls) {
  const bool want = cm::ClassMayBeCabin(static_cast<uint8_t>(cls));
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_class_may_be_cabin(cls);
#else
  const bool got = cls == 2 || cls == 4 || cls == 6 || cls == 7 || cls == 0;
#endif
  return got == want || Fail("class", got, want);
}

static bool CheckShape(uint32_t flags, uint32_t tri, float area, float flat, float extent) {
  car::PatchStats s;
  s.valid = (flags & 1) != 0; s.triangles = tri; s.area = area; s.flat = flat; s.extent = extent;
  const bool want = cm::ShapeMayBeCabin(s);
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_shape_may_be_cabin(flags, tri, area, flat, extent);
#else
  const bool got = (flags & 1) && tri >= 2 && tri <= 60 && area >= 0.004f && area <= 0.06f && flat >= 0.95f && extent <= 0.40f;
#endif
  return got == want || Fail("shape", got, want);
}

static bool CheckCandidate(uint32_t flags, uint32_t tri, float area, float flat, float extent,
                          double left, double right, double bottom, double top, uint32_t cls) {
  car::PatchStats s;
  s.valid = (flags & 1) != 0; s.triangles = tri; s.area = area; s.flat = flat; s.extent = extent;
  cm::Aperture a; a.left = left; a.right = right; a.bottom = bottom; a.top = top;
  const bool want = cm::IsCabinCandidate(s, a, static_cast<uint8_t>(cls));
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_is_cabin_candidate(flags, tri, area, flat, extent, left, right, bottom, top, cls);
#else
  const bool got = (flags & 1) && tri >= 2 && tri <= 60 && area >= 0.004f && area <= 0.06f && flat >= 0.95f && extent <= 0.40f &&
                   (top - bottom) > 0.0 && (right - left) >= 2.0 * (top - bottom) && (right - left) <= 0.40 &&
                   (cls == 2 || cls == 4 || cls == 6 || cls == 7 || cls == 0);
#endif
  return got == want || Fail("candidate", got, want);
}

static bool CheckScore(mv::V3 c, mv::V3 n, mv::V3 e) {
  const double want = cm::Score(c, n, e);
#ifdef LARECOMP_BLOOD
  const double got = la_cmirror_score(c.x, c.y, c.z, n.x, n.y, n.z, e.x, e.y, e.z);
#else
  const double lateral = std::fabs(c.x), above = c.y - e.y, ahead = e.z - c.z;
  const double got = (lateral > 0.08 || above < 0.015 || above > 0.75 || ahead < 0.04 || ahead > 1.5 || n.z < 0.85 || std::fabs(n.y) > 0.50)
      ? -1.0 : (1.0 - lateral / 0.08) + n.z;
#endif
  return Close("score", got, want);
}

static bool CheckPrefer(uint32_t flags, double score, double prev) {
  const bool want = cm::PreferPatch((flags & 1) != 0, score, (flags & 2) != 0, prev);
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_prefer_patch(flags, score, prev);
#else
  const bool got = ((flags & 1) != 0) != ((flags & 2) != 0) ? ((flags & 1) != 0) : score > prev;
#endif
  return got == want || Fail("prefer", got, want);
}

static bool CheckAim(mv::V3 eye, mv::V3 centre, mv::V3 rear) {
  const mv::V3 want = cm::AimNormal(eye, centre, rear);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_aim_normal(eye.x, eye.y, eye.z, centre.x, centre.y, centre.z, rear.x, rear.y, rear.z, &x, &y, &z);
  return EqV3("aim", {x, y, z}, want);
#else
  auto norm = [](mv::V3 v) { const double l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); return l > 1e-12 ? mv::V3{v.x / l, v.y / l, v.z / l} : mv::V3{}; };
  const mv::V3 s = norm(eye - centre) + norm(rear);
  return EqV3("aim", norm(s), want);
#endif
}

static bool CheckVirtual(mv::V3 eye, mv::V3 centre, mv::V3 n) {
  const mv::V3 want = cm::VirtualOffset(eye, centre, n);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_virtual_offset(eye.x, eye.y, eye.z, centre.x, centre.y, centre.z, n.x, n.y, n.z, &x, &y, &z);
  return EqV3("virtual", {x, y, z}, want);
#else
  const double s = 2.0 * mv::Dot(centre - eye, n);
  return EqV3("virtual", {n.x * s, n.y * s, n.z * s}, want);
#endif
}

static bool CheckPack(double x, double y, double z) {
  const uint32_t want = cm::PackOffset({x, y, z});
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_cmirror_pack_offset(x, y, z);
#else
  auto fits = [](double v) { return std::isfinite(v) && v >= -4.0 && v <= 4.0; };
  uint32_t got = 0;
  if (fits(x) && fits(y) && fits(z) && z > 0.0) {
    auto pack = [](double v) { return uint32_t(int32_t(std::lround(v * 125.0))) & 1023u; };
    got = (1u << 30) | pack(x) | (pack(y) << 10) | (pack(z) << 20);
  }
#endif
  return got == want || Fail("pack", got, want);
}

static bool CheckUnpack(uint32_t tag) {
  const mv::V3 want = cm::UnpackOffset(tag);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_unpack_offset(tag, &x, &y, &z);
  return EqV3("unpack", {x, y, z}, want);
#else
  mv::V3 got{};
  if (tag & (1u << 30)) {
    auto un = [](uint32_t v) { return double(int32_t((v & 1023u) ^ 512u) - 512) / 125.0; };
    got = {un(tag), un(tag >> 10), un(tag >> 20)};
  }
  return EqV3("unpack", got, want);
#endif
}

static bool CheckRear(mv::V3 off, mv::V3 right, mv::V3 up, mv::V3 back) {
  const mv::V3 want = cm::OffsetInRearAxes(off, right, up, back);
#ifdef LARECOMP_BLOOD
  double x = 0, y = 0, z = 0;
  la_cmirror_offset_in_rear_axes(off.x, off.y, off.z, right.x, right.y, right.z, up.x, up.y, up.z, back.x, back.y, back.z, &x, &y, &z);
  return EqV3("rear", {x, y, z}, want);
#else
  return EqV3("rear", {up.x * off.y - right.x * off.x + back.x * off.z,
                       up.y * off.y - right.y * off.x + back.y * off.z,
                       up.z * off.y - right.z * off.x + back.z * off.z}, want);
#endif
}

static bool CheckBlocker(uint64_t ps, uint32_t cls, uint32_t flags) {
  const bool want = cm::IsBlocker(ps, static_cast<uint8_t>(cls), (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_is_blocker(ps, cls, flags);
#else
  const bool got = !car::IsSeeThroughShader(ps) && cls != 3 && cls != 5 && ((flags & 1) || cls == 6);
#endif
  return got == want || Fail("blocker", got, want);
}

static bool CheckRefresh(uint32_t flags, double motion, int64_t elapsed) {
  const bool want = cm::Refresh((flags & 1) != 0, (flags & 2) != 0, motion, elapsed);
#ifdef LARECOMP_BLOOD
  const bool got = la_cmirror_refresh(flags, motion, elapsed);
#else
  const bool got = !(flags & 1) || (flags & 2) || motion >= 0.08 || (motion >= 0.005 && elapsed >= 500);
#endif
  return got == want || Fail("refresh", got, want);
}

static bool CheckMeasure(const car::PatchStats& stats, const std::vector<float>& positions, const std::vector<uint32_t>& indices) {
  const cm::Aperture want = cm::Measure(stats, positions, indices);
#ifdef LARECOMP_BLOOD
  double ax = 0, ay = 0, az = 0, ux = 0, uy = 0, uz = 0, l = 0, r = 0, b = 0, t = 0;
  la_cmirror_measure((stats.valid ? 1u : 0u), stats.triangles, stats.area, stats.flat, stats.extent,
                     stats.normal[0], stats.normal[1], stats.normal[2],
                     stats.centroid[0], stats.centroid[1], stats.centroid[2],
                     positions.data(), positions.size(), indices.data(), indices.size(),
                     &ax, &ay, &az, &ux, &uy, &uz, &l, &r, &b, &t);
  return Close("measure_ax", ax, want.across.x) && Close("measure_ay", ay, want.across.y) && Close("measure_az", az, want.across.z) &&
         Close("measure_ux", ux, want.up.x) && Close("measure_uy", uy, want.up.y) && Close("measure_uz", uz, want.up.z) &&
         Close("measure_left", l, want.left) && Close("measure_right", r, want.right) &&
         Close("measure_bottom", b, want.bottom) && Close("measure_top", t, want.top);
#else
  // Independent re-implementation of Measure (same algorithm, written from the header).
  if (!cm::ShapeMayBeCabin(stats) || indices.size() > 180) return true;  // both zero
  mv::V3 n{stats.normal[0], stats.normal[1], stats.normal[2]};
  mv::V3 centre{stats.centroid[0], stats.centroid[1], stats.centroid[2]};
  mv::V3 x = mv::Normalize(cm::Cross(std::fabs(n.y) < 0.9 ? mv::V3{0, 1, 0} : mv::V3{1, 0, 0}, n));
  mv::V3 y = cm::Cross(n, x);
  std::vector<uint32_t> uniq = indices;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  auto rel = [&](uint32_t i) { return mv::V3{positions[size_t(i) * 3], positions[size_t(i) * 3 + 1], positions[size_t(i) * 3 + 2]} - centre; };
  double xx = 0, xy = 0, yy = 0;
  for (uint32_t i : uniq) { const mv::V3 p = rel(i); const double u = mv::Dot(p, x), v = mv::Dot(p, y); xx += u * u; xy += u * v; yy += v * v; }
  const double angle = 0.5 * std::atan2(2.0 * xy, xx - yy);
  mv::V3 across = x * std::cos(angle) + y * std::sin(angle);
  mv::V3 up = cm::Cross(n, across);
  cm::Aperture got; got.across = across; got.up = up;
  for (uint32_t i : indices) { const mv::V3 p = rel(i); const double u = mv::Dot(p, across), v = mv::Dot(p, up);
    got.left = std::min(got.left, u); got.right = std::max(got.right, u);
    got.bottom = std::min(got.bottom, v); got.top = std::max(got.top, v); }
  return Close("measure_ax", got.across.x, want.across.x) && Close("measure_ay", got.across.y, want.across.y) &&
         Close("measure_az", got.across.z, want.across.z) && Close("measure_ux", got.up.x, want.up.x) &&
         Close("measure_uy", got.up.y, want.up.y) && Close("measure_uz", got.up.z, want.up.z) &&
         Close("measure_left", got.left, want.left) && Close("measure_right", got.right, want.right) &&
         Close("measure_bottom", got.bottom, want.bottom) && Close("measure_top", got.top, want.top);
#endif
}

static bool CheckMask(const cm::Aperture& a, mv::V3 centre, mv::V3 on, mv::V3 eye) {
  const temporal_ns::Mat4 want = cm::MaskProjection(a, centre, on, eye);
#ifdef LARECOMP_BLOOD
  double m[16];
  la_cmirror_mask_projection(a.across.x, a.across.y, a.across.z, a.up.x, a.up.y, a.up.z,
                              a.left, a.right, a.bottom, a.top, centre.x, centre.y, centre.z,
                              on.x, on.y, on.z, eye.x, eye.y, eye.z,
                              &m[0], &m[1], &m[2], &m[3], &m[4], &m[5], &m[6], &m[7],
                              &m[8], &m[9], &m[10], &m[11], &m[12], &m[13], &m[14], &m[15]);
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
    if (!Close("mask", m[i * 4 + j], want.m[i][j])) return false;
  return true;
#else
  // Independent re-implementation.
  temporal_ns::Mat4 got{};
  mv::V3 across = mv::Reflect(a.across, on), up = mv::Reflect(a.up, on);
  mv::V3 normal = mv::Normalize(cm::Cross(across, up));
  if (mv::Dot(normal, on) < 0.0) normal = normal * -1.0;
  const double distance = mv::Dot(centre - eye, normal);
  const double width = a.right - a.left, height = a.top - a.bottom;
  mv::V3 delta = centre - eye;
  mv::V3 w = normal * (1.0 / distance);
  mv::V3 x = across * (2.0 / width) - w * ((a.left + a.right + 2.0 * mv::Dot(delta, across)) / width);
  mv::V3 y = up * (2.0 / height) - w * ((a.bottom + a.top + 2.0 * mv::Dot(delta, up)) / height);
  auto put = [&](int col, mv::V3 axis, double constant) {
    got.m[0][col] = axis.x; got.m[1][col] = axis.y; got.m[2][col] = axis.z; got.m[3][col] = constant - mv::Dot(eye, axis);
  };
  put(0, x, 0.0); put(1, y, 0.0); put(2, w, -1.0 - 0.005 / distance); put(3, w, 0.0);
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
    if (!Close("mask", got.m[i][j], want.m[i][j])) return false;
  return true;
#endif
}

int main() {
#ifdef LARECOMP_BLOOD
  if (la_cmirror_reader() != 4 || la_cmirror_glass_index() != 2 || la_cmirror_mask_width() != 256 ||
      la_cmirror_mask_height() != 64 || la_cmirror_refresh_ms() != 500) return 1;
#else
  if (!(cm::kReader == 4 && cm::kGlassIndex == 2 && cm::kMaskWidth == 256 && cm::kMaskHeight == 64 && cm::kRefreshMs == 500)) return 1;
#endif
  for (uint32_t cls = 0; cls < 10; ++cls) if (!CheckClass(cls)) return 1;
  if (!CheckClass(0xFFFFFFFFu)) return 1;

  const float areas[] = {0.0039f, 0.004f, 0.017f, 0.06f, 0.0601f, 0.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -0.0f};
  const float flats[] = {0.949f, 0.95f, 1.0f, std::numeric_limits<float>::quiet_NaN()};
  const float exts[] = {0.39f, 0.40f, 0.41f, std::numeric_limits<float>::quiet_NaN()};
  for (uint32_t flags : {0u, 1u}) for (uint32_t tri : {0u, 1u, 2u, 17u, 60u, 61u})
    for (float a : areas) for (float f : flats) for (float e : exts) if (!CheckShape(flags, tri, a, f, e)) return 1;

  const double bounds[] = {-0.08, 0.08, -0.04, 0.04, 0.0, 0.40, 0.41};
  for (double l : bounds) for (double r : bounds) for (double b : bounds) for (double t : bounds)
    for (uint32_t cls : {0u, 1u, 2u, 4u, 6u, 7u, 8u})
      if (!CheckCandidate(1, 17, 0.017f, 0.99f, 0.1f, l, r, b, t, cls)) return 1;

  const double vals[] = {-1.0, -0.08, 0.0, 0.08, 0.09, 0.015, 0.75, 0.04, 1.5, 0.85, 0.5, 1.0, 2.0};
  for (double cx : vals) for (double cy : {0.0, 0.1, 0.75}) for (double cz : {0.0, 1.0})
    for (double nz : {0.84, 0.85, 1.0}) for (double ny : {-0.51, 0.0, 0.5})
      if (!CheckScore({cx, cy, cz}, {0.0, ny, nz}, {0.0, 0.0, 1.0})) return 1;

  for (uint32_t flags = 0; flags < 4; ++flags)
    for (double s : {-1.0, 0.0, 0.5, 0.9}) for (double p : {-1.0, 0.0, 0.5, 0.9})
      if (!CheckPrefer(flags, s, p)) return 1;

  const double offs[] = {-4.0, -3.999, -0.008, -0.004, 0.0, 0.004, 0.008, 1.0, 3.999, 4.0, 4.01,
                         std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(), -0.0};
  for (double x : offs) for (double y : offs) for (double z : {-1.0, 0.0, 0.008, 1.0, 4.0})
    if (!CheckPack(x, y, z)) return 1;
  for (uint32_t tag : {0u, 1u, 1023u, 1u << 30, (1u << 30) | 512u, (1u << 30) | (512u << 10) | (512u << 20),
                       0x40000000u, 0xFFFFFFFFu, (1u << 30) | (1023u << 20) | (1023u << 10) | 1023u})
    if (!CheckUnpack(tag)) return 1;

  for (uint64_t ps : {0ull, 1ull, 0x4594B239C3B63D42ull, 0xFD705246ABE541BCull, 0x4ECA6B7EB23F204Cull})
    for (uint32_t cls : {0u, 2u, 3u, 5u, 6u, 7u}) for (uint32_t flags : {0u, 1u})
      if (!CheckBlocker(ps, cls, flags)) return 1;

  for (uint32_t flags : {0u, 1u, 2u, 3u})
    for (double m : {0.004, 0.005, 0.079, 0.08, 0.1, std::numeric_limits<double>::quiet_NaN()})
      for (int64_t e : {-1, 0, 499, 500, 1000}) if (!CheckRefresh(flags, m, e)) return 1;

  // Measure: a small flat quad, plus invalid-shape and >180-index cases.
  {
    car::PatchStats s; s.valid = true; s.triangles = 2; s.area = 0.017f; s.flat = 0.99f; s.extent = 0.1f;
    s.normal[0]=0.0f; s.normal[1]=0.0f; s.normal[2]=1.0f; s.centroid[0]=0.0f; s.centroid[1]=0.0f; s.centroid[2]=0.0f;
    std::vector<float> pos = {0, 0, 0, 0.1f, 0, 0, 0.1f, 0.1f, 0, 0, 0.1f, 0.1f, 0};
    std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
    if (!CheckMeasure(s, pos, idx)) return 1;
    s.normal[0]=0.0f; s.normal[1]=1.0f; s.normal[2]=0.0f;
    if (!CheckMeasure(s, pos, idx)) return 1;
    s.valid = false;
    if (!CheckMeasure(s, pos, idx)) return 1;
    std::vector<uint32_t> many(181, 0);
    if (!CheckMeasure(s, pos, many)) return 1;
  }
  // MaskProjection: unit aperture, eye below centre.
  {
    cm::Aperture a; a.across = {1, 0, 0}; a.up = {0, 1, 0}; a.left = -0.08; a.right = 0.08; a.bottom = -0.04; a.top = 0.04;
    if (!CheckMask(a, {0, 0, 0}, {0, 0, 1}, {0, 0, -1})) return 1;
  }

  std::mt19937_64 rng(0xC0FFEE);
  auto rnd = [&](double lo, double hi) { return lo + (hi - lo) * (double(rng() % 1000000) / 1000000.0); };
  for (uint32_t i = 0; i < 50000; ++i) {
    mv::V3 a{rnd(-2, 2), rnd(-2, 2), rnd(-2, 2)}, b{rnd(-2, 2), rnd(-2, 2), rnd(-2, 2)};
    if (!CheckCross(a, b)) return 1;
    std::array<double, 16> m{};
    for (auto& v : m) v = rnd(-2, 2);
    if (!CheckVector(a, m) || !CheckPoint(a, m)) return 1;
    if (!CheckClass(uint32_t(rng() % 9))) return 1;
    if (!CheckShape(uint32_t(rng() % 2), uint32_t(rng() % 70), float(rnd(-0.01, 0.08)), float(rnd(0.8, 1.1)), float(rnd(-0.1, 0.5)))) return 1;
    if (!CheckScore({rnd(-0.2, 0.2), rnd(-0.2, 1.0), rnd(-1, 1)}, {0, rnd(-1, 1), rnd(0.7, 1.1)}, {0, 0, 1})) return 1;
    if (!CheckPrefer(uint32_t(rng() % 4), rnd(-1, 2), rnd(-1, 2))) return 1;
    if (!CheckAim({rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)}, {rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)}, {rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)})) return 1;
    if (!CheckVirtual({rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)}, {rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)}, {rnd(-1, 1), rnd(-1, 1), rnd(-1, 1)})) return 1;
    if (!CheckPack(rnd(-4.5, 4.5), rnd(-4.5, 4.5), rnd(-1, 4.5))) return 1;
    if (!CheckUnpack(static_cast<uint32_t>(rng()))) return 1;
    if (!CheckRear({rnd(-2, 2), rnd(-2, 2), rnd(-2, 2)}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1})) return 1;
    if (!CheckBlocker(rng() % 4 == 0 ? 0x4594B239C3B63D42ull : rng(), uint32_t(rng() % 8), uint32_t(rng() % 2))) return 1;
    if (!CheckRefresh(uint32_t(rng() % 4), rnd(0, 0.1), int64_t(rng() % 1000))) return 1;
  }
  std::printf("cabin_mirror: exhaustive boundaries, edge cases and 50000 randomized trials passed\n");
  return 0;
}
