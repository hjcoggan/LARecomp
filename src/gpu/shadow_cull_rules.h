#pragma once
// ===========================================================================
// MCLA GPU renderer -- host-side shadow-draw culling rules that need no renderer
// ===========================================================================
// Pure prototype rules for culling depth-only sun-cascade draws on the host:
//   - the gate: off, count-only, or cull (a debug env setting for measurement);
//   - object-space AABB accumulation from a vertex stream's float3 POSITIONs;
//   - a conservative clip-space test against the draw's gWorldViewProj (VS c8-c11);
//   - counters for measuring tested/culled/kept and bail reasons.
//
// No renderer, ReXGlue or game files are needed: shadow_cull_rules_test.cpp
// builds on its own. The test keeps a draw unless every corner is clearly
// outside one clip plane (D3D clip: -w <= x,y <= w, 0 <= z <= w), so a wrong
// or unusual matrix, non-finite vertex, skinning/unknown layout, or a corner
// with w <= 0 fails closed (keeps the draw).
// ===========================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace mcla::gpu::shadow_cull {

enum class Mode : uint8_t { kOff, kCountOnly, kCull };

inline Mode ParseMode(std::string_view text) {
  if (text == "1" || text == "count" || text == "count-only") return Mode::kCountOnly;
  if (text == "2" || text == "cull") return Mode::kCull;
  return Mode::kOff;
}

inline bool ShouldCull(Mode mode, bool outside) {
  return mode == Mode::kCull && outside;
}

struct Aabb {
  float lo[3] = {};
  float hi[3] = {};
  bool valid = false;
};

struct Mat4 {
  double m[4][4] = {};
};

inline Mat4 Identity() {
  Mat4 out;
  for (int i = 0; i < 4; ++i) out.m[i][i] = 1.0;
  return out;
}

inline bool Finite(const Mat4& m) {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      if (!std::isfinite(m.m[r][c])) return false;
    }
  }
  return true;
}

inline uint32_t LoadBe32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline uint32_t LoadLe32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline float FloatFromBits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// A draw's gWorldViewProj from a raw VS constant bank (big-endian registers,
// c8-c11 as the guest stored them). Row-vector convention: clip = v * M.
inline Mat4 BankWvp(const uint8_t* bank, uint32_t first_register = 8) {
  Mat4 out;
  if (!bank) return out;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out.m[r][c] = double(FloatFromBits(LoadBe32(bank + (first_register + r) * 16 + c * 4)));
    }
  }
  return out;
}

inline void Include(Aabb& box, float x, float y, float z) {
  if (!box.valid) {
    box.lo[0] = box.hi[0] = x;
    box.lo[1] = box.hi[1] = y;
    box.lo[2] = box.hi[2] = z;
    box.valid = true;
    return;
  }
  box.lo[0] = std::min(box.lo[0], x);
  box.hi[0] = std::max(box.hi[0], x);
  box.lo[1] = std::min(box.lo[1], y);
  box.hi[1] = std::max(box.hi[1], y);
  box.lo[2] = std::min(box.lo[2], z);
  box.hi[2] = std::max(box.hi[2], z);
}

// Object-space AABB of vertices [first, first + count) of one stream. The
// bytes are the guest's stream (big-endian floats) or host order; a stride of
// 0, a missing POSITION offset, an out-of-range read or a non-finite position
// returns an invalid box (the caller keeps the draw).
inline Aabb BoundsFromPositions(const uint8_t* data, uint64_t size, uint32_t stride,
                                int32_t position_offset, uint32_t first, uint32_t count,
                                bool big_endian = true) {
  Aabb box;
  if (!data || stride == 0 || position_offset < 0 || count == 0) return box;
  const uint64_t offset = uint64_t(position_offset);
  if (offset + 12 > stride) return box;
  const uint64_t start = uint64_t(first) * stride;
  const uint64_t end = start + uint64_t(count) * stride;
  if (start > end || end > size) return box;
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* at = data + start + uint64_t(i) * stride + offset;
    const uint32_t bx = big_endian ? LoadBe32(at) : LoadLe32(at);
    const uint32_t by = big_endian ? LoadBe32(at + 4) : LoadLe32(at + 4);
    const uint32_t bz = big_endian ? LoadBe32(at + 8) : LoadLe32(at + 8);
    const float x = FloatFromBits(bx), y = FloatFromBits(by), z = FloatFromBits(bz);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      return Aabb{};
    }
    Include(box, x, y, z);
  }
  return box;
}

// True when every one of the box's eight corners is strictly outside one clip
// plane by more than `margin_ndc` (in clip units per unit w). D3D clip space:
// x,y in [-w, w], z in [0, w]. Any non-finite matrix/corner, a corner with
// w <= 0, or an invalid box returns false (keep the draw).
inline bool OutsideFrustum(const Mat4& clip_from_object, const Aabb& box, float margin_ndc = 0.0f) {
  if (!box.valid || !Finite(clip_from_object) || !(margin_ndc >= 0.0f) ||
      !std::isfinite(margin_ndc)) {
    return false;
  }
  // Plane coefficients over clip (x, y, z, w): n.x*x + n.y*y + n.z*z + n.w*w >= 0.
  constexpr double kPlanes[6][4] = {
      {1, 0, 0, 1},   // x + w
      {-1, 0, 0, 1},  // w - x
      {0, 1, 0, 1},   // y + w
      {0, -1, 0, 1},  // w - y
      {0, 0, 1, 0},   // z
      {0, 0, -1, 1},  // w - z
  };
  std::array<std::array<double, 4>, 8> corners{};
  uint32_t k = 0;
  for (uint32_t c = 0; c < 8; ++c) {
    const double x = (c & 1) ? box.hi[0] : box.lo[0];
    const double y = (c & 2) ? box.hi[1] : box.lo[1];
    const double z = (c & 4) ? box.hi[2] : box.lo[2];
    for (int j = 0; j < 4; ++j) {
      corners[k][j] = x * clip_from_object.m[0][j] + y * clip_from_object.m[1][j] +
                      z * clip_from_object.m[2][j] + clip_from_object.m[3][j];
    }
    if (!std::isfinite(corners[k][0]) || !std::isfinite(corners[k][1]) ||
        !std::isfinite(corners[k][2]) || !std::isfinite(corners[k][3]) ||
        corners[k][3] <= 0.0) {
      return false;
    }
    ++k;
  }
  for (const auto& plane : kPlanes) {
    bool all_out = true;
    for (const auto& c : corners) {
      const double value = plane[0] * c[0] + plane[1] * c[1] + plane[2] * c[2] + plane[3] * c[3];
      if (!(value < -double(margin_ndc) * c[3])) {
        all_out = false;
        break;
      }
    }
    if (all_out) return true;
  }
  return false;
}

// Measurement counters for the prototype. `bail_*` reasons are reported once
// per culled-eligible draw only in the integration layer; the rules count the
// decisions they make.
struct Stats {
  uint64_t tested = 0;
  uint64_t culled = 0;
  uint64_t kept = 0;
  uint64_t outside = 0;
  uint64_t bail_bounds = 0;
  uint64_t bail_matrix = 0;
};

inline void NoteDecision(Stats& stats, Mode mode, bool outside, bool bounds_valid, bool matrix_finite) {
  if (mode == Mode::kOff) return;
  ++stats.tested;
  if (!bounds_valid) {
    ++stats.bail_bounds;
    ++stats.kept;
    return;
  }
  if (!matrix_finite) {
    ++stats.bail_matrix;
    ++stats.kept;
    return;
  }
  if (outside) ++stats.outside;
  if (ShouldCull(mode, outside)) ++stats.culled;
  else ++stats.kept;
}

}  // namespace mcla::gpu::shadow_cull
