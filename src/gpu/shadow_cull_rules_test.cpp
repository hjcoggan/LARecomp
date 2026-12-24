// Check of the host-side shadow-draw culling rules (shadow_cull_rules.h). A
// program of its own: it needs no renderer, ReXGlue or GPU, and exits 0 when
// every check holds.
//
//   cmake --build <build dir> --target larecomp_shadow_cull_rules_test
//   <build dir>/src/gpu/larecomp_shadow_cull_rules_test

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

#include "shadow_cull_rules.h"

namespace sc = mcla::gpu::shadow_cull;

namespace {
int g_checks = 0;
int g_failed = 0;

void Check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) {
    ++g_failed;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

void PutBeFloat(uint8_t* at, float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  at[0] = uint8_t(bits >> 24);
  at[1] = uint8_t(bits >> 16);
  at[2] = uint8_t(bits >> 8);
  at[3] = uint8_t(bits);
}

void PutLeFloat(uint8_t* at, float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  at[0] = uint8_t(bits);
  at[1] = uint8_t(bits >> 8);
  at[2] = uint8_t(bits >> 16);
  at[3] = uint8_t(bits >> 24);
}

void TestGate() {
  Check(sc::ParseMode("") == sc::Mode::kOff, "empty is off");
  Check(sc::ParseMode("0") == sc::Mode::kOff, "0 is off");
  Check(sc::ParseMode("off") == sc::Mode::kOff, "off is off");
  Check(sc::ParseMode("1") == sc::Mode::kCountOnly, "1 is count-only");
  Check(sc::ParseMode("count") == sc::Mode::kCountOnly, "count is count-only");
  Check(sc::ParseMode("2") == sc::Mode::kCull, "2 is cull");
  Check(sc::ParseMode("cull") == sc::Mode::kCull, "cull is cull");
  Check(sc::ParseMode("CULL") == sc::Mode::kOff, "unknown is off");
  Check(sc::ShouldCull(sc::Mode::kOff, true) == false, "off never culls");
  Check(sc::ShouldCull(sc::Mode::kCountOnly, true) == false, "count-only never culls");
  Check(sc::ShouldCull(sc::Mode::kCull, true), "cull skips outside boxes");
  Check(sc::ShouldCull(sc::Mode::kCull, false) == false, "cull keeps inside boxes");
}

void TestBounds() {
  // Big-endian guest stream: stride 16, POSITION at +4, 3 vertices, starting at 1.
  uint8_t buf[64] = {};
  for (uint32_t i = 0; i < 4; ++i) {
    uint8_t* at = buf + i * 16;
    PutBeFloat(at + 0, 99.0f);
    PutBeFloat(at + 4, float(i));
    PutBeFloat(at + 8, float(i) * -2.0f);
    PutBeFloat(at + 12, 0.5f);
  }
  const sc::Aabb b = sc::BoundsFromPositions(buf, sizeof(buf), 16, 4, 1, 3, true);
  Check(b.valid, "big-endian bounds valid");
  Check(b.lo[0] == 1.0f && b.hi[0] == 3.0f, "x range from vertices 1..3");
  Check(b.lo[1] == -6.0f && b.hi[1] == -2.0f, "y range from vertices 1..3");
  Check(b.lo[2] == 0.5f && b.hi[2] == 0.5f, "z constant");

  // Little-endian host order, stride 12, position at 0.
  uint8_t le[36] = {};
  PutLeFloat(le + 0, -1.0f); PutLeFloat(le + 4, 2.0f); PutLeFloat(le + 8, 3.0f);
  PutLeFloat(le + 12, 4.0f); PutLeFloat(le + 16, -5.0f); PutLeFloat(le + 20, 6.0f);
  const sc::Aabb hb = sc::BoundsFromPositions(le, sizeof(le), 12, 0, 0, 2, false);
  Check(hb.valid && hb.lo[0] == -1.0f && hb.hi[0] == 4.0f && hb.lo[1] == -5.0f && hb.hi[1] == 2.0f && hb.lo[2] == 3.0f && hb.hi[2] == 6.0f, "little-endian bounds");

  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 0, 4, 0, 1, true).valid, "stride 0 bails");
  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 16, -1, 0, 1, true).valid, "negative position offset bails");
  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 16, 8, 0, 1, true).valid, "position running past stride bails");
  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 16, 4, 3, 2, true).valid, "read past end bails");
  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 16, 4, 0, 0, true).valid, "zero vertices bails");
  PutBeFloat(buf + 16 + 4, std::numeric_limits<float>::quiet_NaN());
  Check(!sc::BoundsFromPositions(buf, sizeof(buf), 16, 4, 1, 1, true).valid, "non-finite position bails");
}

void TestFrustum() {
  // Identity projection: clip = object (w = 1), D3D box x,y in [-1,1], z in [0,1].
  const sc::Mat4 id = sc::Identity();
  auto box = [](float lx, float ly, float lz, float hx, float hy, float hz) {
    sc::Aabb b;
    sc::Include(b, lx, ly, lz);
    sc::Include(b, hx, hy, hz);
    return b;
  };
  Check(!sc::OutsideFrustum(id, box(-0.5f, -0.5f, 0.2f, 0.5f, 0.5f, 0.8f)), "inside box kept");
  Check(sc::OutsideFrustum(id, box(-3.0f, -0.5f, 0.2f, -2.0f, 0.5f, 0.8f)), "outside -x culled");
  Check(sc::OutsideFrustum(id, box(2.0f, -0.5f, 0.2f, 3.0f, 0.5f, 0.8f)), "outside +x culled");
  Check(sc::OutsideFrustum(id, box(-0.5f, -3.0f, 0.2f, 0.5f, -2.0f, 0.8f)), "outside -y culled");
  Check(sc::OutsideFrustum(id, box(-0.5f, 2.0f, 0.2f, 0.5f, 3.0f, 0.8f)), "outside +y culled");
  Check(sc::OutsideFrustum(id, box(-0.5f, -0.5f, -2.0f, 0.5f, 0.5f, -1.0f)), "outside near z culled");
  Check(sc::OutsideFrustum(id, box(-0.5f, -0.5f, 2.0f, 0.5f, 0.5f, 3.0f)), "outside far z culled");
  Check(!sc::OutsideFrustum(id, box(-2.0f, -0.5f, 0.2f, 0.5f, 0.5f, 0.8f)), "straddling -x kept");
  Check(!sc::OutsideFrustum(id, box(-3.0f, -0.5f, 0.2f, -2.0f, 0.5f, 0.8f), 2.5f), "margin can keep an outside box");
  Check(!sc::OutsideFrustum(id, sc::Aabb{}), "invalid box kept");
  sc::Mat4 bad = id;
  bad.m[0][0] = std::numeric_limits<double>::quiet_NaN();
  Check(!sc::OutsideFrustum(bad, box(2.0f, -0.5f, 0.2f, 3.0f, 0.5f, 0.8f)), "non-finite matrix kept");
  // A point behind the eye (w <= 0) cannot be culled safely.
  sc::Mat4 behind;
  behind.m[3][3] = -1.0;
  Check(!sc::OutsideFrustum(behind, box(-0.5f, -0.5f, 0.2f, 0.5f, 0.5f, 0.8f)), "w <= 0 kept");
}

void TestBankAndStats() {
  uint8_t bank[16 * 16] = {};
  // c8 identity rows in big-endian bank bytes.
  for (int i = 0; i < 4; ++i) PutBeFloat(bank + 8 * 16 + i * 16 + i * 4, 1.0f);
  const sc::Mat4 m = sc::BankWvp(bank, 8);
  Check(m.m[0][0] == 1.0 && m.m[1][1] == 1.0 && m.m[2][2] == 1.0 && m.m[3][3] == 1.0, "BankWvp reads big-endian c8-c11");
  Check(m.m[0][1] == 0.0 && m.m[3][0] == 0.0, "BankWvp off-diagonals are zero");

  sc::Stats stats;
  sc::NoteDecision(stats, sc::Mode::kOff, true, true, true);
  Check(stats.tested == 0, "off counts nothing");
  sc::NoteDecision(stats, sc::Mode::kCountOnly, true, true, true);
  Check(stats.tested == 1 && stats.outside == 1 && stats.culled == 0 && stats.kept == 1, "count-only counts outside but keeps");
  sc::NoteDecision(stats, sc::Mode::kCull, true, true, true);
  Check(stats.tested == 2 && stats.culled == 1 && stats.kept == 1, "cull skips outside");
  sc::NoteDecision(stats, sc::Mode::kCull, true, false, true);
  Check(stats.bail_bounds == 1 && stats.culled == 1, "invalid bounds bail to keep");
  sc::NoteDecision(stats, sc::Mode::kCull, true, true, false);
  Check(stats.bail_matrix == 1 && stats.culled == 1, "non-finite matrix bails to keep");
}
}  // namespace

int main() {
  TestGate();
  TestBounds();
  TestFrustum();
  TestBankAndStats();
  if (g_failed != 0) {
    std::printf("%d of %d checks failed\n", g_failed, g_checks);
    return 1;
  }
  std::printf("ok: %d checks\n", g_checks);
  return 0;
}
