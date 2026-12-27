// Differential test: Blood exports vs the oracle in mirror_view_rules.h.
// Fallback mode re-implements the same flag packing directly against the
// oracle; Blood mode calls the generated la_mview_* functions.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "mirror_view_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "mirror_view_rules.h"
#endif

#include <cstdint>
#include <cstdio>
#include <random>

namespace mv = mcla::gpu::mirror_view;

static bool Fail(const char* what, uint64_t a, uint64_t b) {
  std::fprintf(stderr, "%s: got=%llu expected=%llu\n", what,
               static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return false;
}

static bool CheckMaxWidth(uint32_t cls) {
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_mview_max_width(cls);
#else
  const uint32_t got = cls == 0 ? 384 : cls == 1 ? 512 : cls == 3 ? 1280 : cls == 4 ? 2560 : 768;
#endif
  const uint32_t want = mv::MaxWidth(static_cast<mv::Class>(cls));
  return got == want || Fail("max_width", got, want);
}

static bool CheckCadence(uint32_t cls) {
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_mview_cadence(cls);
#else
  const uint32_t got = cls == 2 ? 1 : 2;
#endif
  const uint32_t want = mv::Cadence(static_cast<mv::Class>(cls));
  return got == want || Fail("cadence", got, want);
}

static bool CheckAuto(uint32_t cls) {
#ifdef LARECOMP_BLOOD
  const bool got = la_mview_auto_wanted(cls);
#else
  const bool got = cls != 0;
#endif
  const bool want = mv::AutoWanted(static_cast<mv::Class>(cls));
  return got == want || Fail("auto_wanted", got, want);
}

static bool CheckHeld(uint32_t w, uint32_t h, uint32_t samples, uint32_t color,
                      uint32_t depth, uint32_t flags) {
  const mv::Plan p{w, h, 0.0, 0.0, 1};
  const uint64_t want = mv::HeldBytes(p, samples, color, depth, (flags & 1) != 0);
#ifdef LARECOMP_BLOOD
  const uint64_t got = la_mview_held_bytes(w, h, samples, color, depth, flags);
#else
  uint64_t got = 0;
  if (w != 0 && h != 0) {
    const uint64_t px = static_cast<uint64_t>(w) * h;
    got = px * samples * (static_cast<uint64_t>(color) + depth);
    if (samples > 1) got += px * color;
    if (flags & 1) got += px * 4;
  }
#endif
  return got == want || Fail("held_bytes", got, want);
}

static bool CheckRoute(uint32_t phase, uint32_t color_count, uint32_t color_fmt,
                        uint32_t depth_fmt, uint32_t samples, uint32_t view_color,
                        uint32_t view_depth, uint32_t view_samples, uint32_t flags) {
  const mv::DrawFacts f{color_count, (flags & 1) != 0, (flags & 2) != 0, color_fmt, depth_fmt, samples};
  const mv::ViewFormats v{(flags & 4) != 0, view_color, view_depth, view_samples};
  const uint32_t want = static_cast<uint32_t>(mv::RouteDraw(static_cast<mv::PhaseState>(phase), f, v));
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_mview_route_draw(phase, color_count, color_fmt, depth_fmt, samples,
                                           view_color, view_depth, view_samples, flags);
#else
  uint32_t got = 0;
  if (phase == 1) {
    if (color_count != 1 || (flags & 1) == 0 || (flags & 2) != 0) got = 2;
    else if ((flags & 4) && (view_color != color_fmt || view_depth != depth_fmt || view_samples != samples)) got = 2;
    else got = 1;
  }
#endif
  return got == want || Fail("route_draw", got, want);
}

static bool CheckPicture(uint32_t ms, uint64_t frames, uint32_t flags) {
  const bool want = mv::PictureAge(ms, frames, (flags & 1) != 0).Current();
#ifdef LARECOMP_BLOOD
  const bool got = la_mview_picture_current(ms, frames, flags);
#else
  const bool got = (flags & 1) || ms <= 100 || frames <= 7;
#endif
  return got == want || Fail("picture_current", got, want);
}

static bool CheckHud(uint32_t ms, uint64_t frames, uint32_t flags) {
  const uint32_t want = static_cast<uint32_t>(mv::HudStampFor((flags & 1) != 0,
      mv::PictureAge(ms, frames, (flags & 2) != 0), (flags & 4) != 0, (flags & 8) != 0));
#ifdef LARECOMP_BLOOD
  const uint32_t got = la_mview_hud_stamp_for(ms, frames, flags);
#else
  uint32_t got = 0;
  if ((flags & 4) && (flags & 8)) {
    const bool current = (flags & 2) || ms <= 100 || frames <= 7;
    got = ((flags & 1) && current) ? 1 : 2;
  }
#endif
  return got == want || Fail("hud_stamp", got, want);
}

static bool CheckDrop(int64_t now, int64_t last, uint32_t flags) {
  mv::Lifetime life;
  life.held = (flags & 1) != 0;
  life.ever_wanted = (flags & 2) != 0;
  life.last_wanted_ms = last;
  const bool want = life.ShouldDrop(now, (flags & 4) != 0);
#ifdef LARECOMP_BLOOD
  const bool got = la_mview_should_drop(now, last, flags);
#else
  const bool got = !(flags & 4) && (flags & 1) && ((flags & 2) == 0 || now - last > 3000);
#endif
  return got == want || Fail("should_drop", got, want);
}

int main() {
  // Class / cadence / auto: all enum values plus out-of-range defaults.
  for (uint32_t cls = 0; cls < 10; ++cls) {
    if (!CheckMaxWidth(cls) || !CheckCadence(cls) || !CheckAuto(cls)) return 1;
  }
  if (!CheckMaxWidth(0xFFFFFFFFu) || !CheckCadence(0xFFFFFFFFu) || !CheckAuto(0xFFFFFFFFu)) return 1;

  // HeldBytes: zero dimensions, samples 0/1/2/4, resolved depth, overflow widths.
  const uint32_t dims[][2] = {{0, 44}, {229, 0}, {0, 0}, {229, 44}, {1, 1}, {384, 100},
                             {2560, 1280}, {0xFFFFFFFFu, 1}, {1, 0xFFFFFFFFu}, {65536, 65536}};
  for (const auto& d : dims) {
    for (uint32_t samples : {0u, 1u, 2u, 4u, 8u}) {
      for (uint32_t color : {0u, 1u, 4u, 8u}) {
        for (uint32_t depth : {0u, 4u, 8u}) {
          for (uint32_t flags : {0u, 1u, 2u, 3u}) {
            if (!CheckHeld(d[0], d[1], samples, color, depth, flags)) return 1;
          }
        }
      }
    }
  }

  // RouteDraw: every phase, shape, flag and format/sample mismatch combination.
  const uint32_t fmts[] = {0u, 10u, 20u, 0xFFFFFFFFu};
  for (uint32_t phase = 0; phase < 6; ++phase) {
    for (uint32_t color_count : {0u, 1u, 2u, 3u}) {
      for (uint32_t flags = 0; flags < 8; ++flags) {
        for (uint32_t cf : fmts) {
          for (uint32_t df : fmts) {
            for (uint32_t s : {1u, 2u, 4u}) {
              if (!CheckRoute(phase, color_count, cf, df, s, cf, df, s, flags)) return 1;
              if (!CheckRoute(phase, color_count, cf, df, s, cf + 1, df, s, flags)) return 1;
              if (!CheckRoute(phase, color_count, cf, df, s, cf, df + 1, s, flags)) return 1;
              if (!CheckRoute(phase, color_count, cf, df, s, cf, df, s + 1, flags)) return 1;
            }
          }
        }
      }
    }
  }

  // PictureCurrent / HudStamp: boundaries 100/101 ms and 7/8 frames.
  const uint32_t mss[] = {0u, 99u, 100u, 101u, 102u, 0xFFFFFFFFu};
  const uint64_t frs[] = {0, 6, 7, 8, 9, UINT64_MAX};
  for (uint32_t ms : mss) {
    for (uint64_t fr : frs) {
      for (uint32_t flags = 0; flags < 2; ++flags) {
        if (!CheckPicture(ms, fr, flags)) return 1;
      }
      for (uint32_t flags = 0; flags < 16; ++flags) {
        if (!CheckHud(ms, fr, flags)) return 1;
      }
    }
  }

  // ShouldDrop: boundary 3000/3001, negative and wrapped differences.
  const int64_t times[] = {-3001, -3000, -1, 0, 1, 2999, 3000, 3001, 6001, INT64_MAX};
  for (int64_t now : times) {
    for (int64_t last : times) {
      for (uint32_t flags = 0; flags < 8; ++flags) {
        if (!CheckDrop(now, last, flags)) return 1;
      }
    }
  }

  // 50,000 randomized trials across all functions.
  std::mt19937_64 rng(0xC0FFEE);
  const uint32_t edge_ms[] = {0u, 100u, 101u, 3000u, 3001u, 0xFFFFFFFFu};
  const uint64_t edge_fr[] = {0, 7, 8, UINT64_MAX};
  for (uint32_t i = 0; i < 50000; ++i) {
    const uint32_t cls = static_cast<uint32_t>(rng() % 8);
    if (!CheckMaxWidth(cls) || !CheckCadence(cls) || !CheckAuto(cls)) return 1;
    const uint32_t w = (rng() % 4 == 0) ? edge_ms[rng() % 6] : static_cast<uint32_t>(rng());
    const uint32_t h = (rng() % 4 == 0) ? edge_ms[rng() % 6] : static_cast<uint32_t>(rng());
    if (!CheckHeld(w, h, static_cast<uint32_t>(rng() % 9), static_cast<uint32_t>(rng() % 9),
                    static_cast<uint32_t>(rng() % 9), static_cast<uint32_t>(rng() % 4))) return 1;
    if (!CheckRoute(static_cast<uint32_t>(rng() % 6), static_cast<uint32_t>(rng() % 4),
                    static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()),
                    static_cast<uint32_t>(rng() % 5), static_cast<uint32_t>(rng()),
                    static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng() % 5),
                    static_cast<uint32_t>(rng() % 8))) return 1;
    const uint32_t ms = (rng() % 3 == 0) ? edge_ms[rng() % 6] : static_cast<uint32_t>(rng());
    const uint64_t fr = (rng() % 3 == 0) ? edge_fr[rng() % 4] : rng();
    if (!CheckPicture(ms, fr, static_cast<uint32_t>(rng() % 2))) return 1;
    if (!CheckHud(ms, fr, static_cast<uint32_t>(rng() % 16))) return 1;
    const int64_t now = static_cast<int64_t>(rng() % 10001) - 5000;
    const int64_t last = static_cast<int64_t>(rng() % 10001) - 5000;
    if (!CheckDrop(now, last, static_cast<uint32_t>(rng() % 8))) return 1;
  }
  std::printf("mirror_view: exhaustive enums/flags, boundaries and 50000 randomized trials passed\n");
  return 0;
}
