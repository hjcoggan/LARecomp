#pragma once

#include <algorithm>
#include <array>
#if defined(LARECOMP_BLOOD)
#include <bit>
#include <type_traits>
#include "la_blood.h"
#endif
#include <cmath>
#include <cstdint>

#include "cascade_fit_rules.h"

namespace mcla::gpu::cascade_schedule {

constexpr uint32_t kCascadeMask = 0x1e0;
constexpr uint8_t Cascade(uint32_t phase) {
  switch (phase) {
    case 0x20: return 1;
    case 0x40: return 2;
    case 0x80: return 3;
    case 0x100: return 4;
    default: return 0;
  }
}
constexpr uint32_t ReferencePeriod(uint8_t cascade) {
  return cascade == 4 ? 4 : cascade == 3 ? 2 : 1;
}
constexpr uint32_t Period(uint8_t cascade) {
#if defined(LARECOMP_BLOOD)
  if (!std::is_constant_evaluated()) return la_cascade_period(cascade);
#endif
  return ReferencePeriod(cascade);
}
// Keep the per-draw mask inline. Tile address lookup uses the Blood export.
constexpr unsigned TileBit(uint32_t cascade) {
  return cascade >= 1 && cascade <= 4 ? 1u << (cascade - 1) : 0u;
}
constexpr uint32_t TableEntry(uint32_t table, uint8_t cascade) {
  return table + 4u * (cascade - 1);
}
constexpr bool GuestPointer(uint32_t address) {
  return address >= 0x10000 && address < 0xdffff000;
}
struct TileAddresses {
  uint32_t viewport = 0;
  uint32_t tile = 0;
  bool Valid() const { return GuestPointer(viewport) && GuestPointer(tile); }
  bool operator==(const TileAddresses&) const = default;
};
template <typename ReadU32>
TileAddresses ReadTileAddresses(uint32_t manager, uint8_t cascade, ReadU32 read) {
#if defined(LARECOMP_BLOOD)
  if (!GuestPointer(manager) || !la_cascade_tile_bit(cascade)) return {};
#else
  if (!GuestPointer(manager) || !TileBit(cascade)) return {};
#endif
  const uint32_t viewports = read(manager + 16);
  const uint32_t tiles = read(manager + 24);
  if (!GuestPointer(viewports) || !GuestPointer(tiles)) return {};
  return {read(TableEntry(viewports, cascade)), read(TableEntry(tiles, cascade))};
}

using Vec = std::array<float, 3>;
inline float Dot(const Vec& a, const Vec& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline float DeltaSquared(const Vec& a, const Vec& b) {
  const Vec delta = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  return Dot(delta, delta);
}
inline bool Normalize(Vec& v) {
  const float length = std::sqrt(Dot(v, v));
  if (!std::isfinite(length) || length < 0.0001f) return false;
  for (float& x : v) x /= length;
  return true;
}

struct View {
  Vec eye{};
  Vec forward{};
  Vec heading{};  // horizontal projection, Y is up
  Vec sun{};
  std::array<float, 8> fit{};  // far, FOV and bias scales, viewport FOV and aspect inputs
  Vec up{};
  float stable_far = 0.0f;
  uint32_t cut = 0;
  uint32_t hour_jump = 0;
  int weather = -1;
  bool valid = false;
};

struct Caster {
  uint32_t id = 0;
  Vec position{};
  uint8_t last_cascade = 0;
};
struct Casters {
  std::array<Caster, 32> items{};  // the traffic selector caps its combined count at 24
  unsigned count = 0;
  bool incomplete = false;

  void Add(const Caster& caster) {
    for (unsigned i = 0; i < count; ++i) {
      if (items[i].id == caster.id) {
        items[i] = caster;
        return;
      }
    }
    if (count < items.size()) items[count++] = caster;
    else incomplete = true;
  }
};

// Width of the narrow side of the measured day boxes (SHADOW-ARCH 4.1).
// Base the motion budget on guest texels so the same content gets the same
// schedule at every host scale, including when a device changes scale.
constexpr float Width(uint8_t cascade) { return cascade == 3 ? 47.6f : 95.2f; }

inline bool CasterChanged(uint8_t cascade, const Casters& old, const Casters& now) {
  if (old.incomplete || now.incomplete) return true;
  const float texel = Width(cascade) / 640.0f;
  unsigned old_count = 0;
  unsigned new_count = 0;
  for (unsigned i = 0; i < old.count; ++i) {
    old_count += old.items[i].last_cascade >= cascade;
  }
  for (unsigned i = 0; i < now.count; ++i) {
    const Caster& a = now.items[i];
    if (a.last_cascade < cascade) continue;
    ++new_count;
    bool match = false;
    for (unsigned j = 0; j < old.count; ++j) {
      const Caster& b = old.items[j];
      if (b.id == a.id && b.last_cascade >= cascade) {
        match = DeltaSquared(a.position, b.position) <= texel * texel;
        break;
      }
    }
    if (!match) return true;
  }
  return new_count != old_count;
}

enum class Reason { kHold, kCold, kCadence, kTravel, kTurn, kLight, kCut, kFit, kCaster, kCount };

inline Reason ReferenceDecide(uint8_t cascade, uint64_t age, const View& old, const View& now,
                     const Casters& old_casters, const Casters& casters) {
  if (!old.valid || !now.valid) return Reason::kCold;
  if (old.cut != now.cut) return Reason::kCut;
  // 3 degrees for the heading frame and the full forward cone. A sun rotation
  // of 0.25 degrees spans about three guest texels across the box.
  if (old.hour_jump != now.hour_jump || old.weather != now.weather ||
      DeltaSquared(old.sun, now.sun) > 0.00001903856f) return Reason::kLight;
  if (old.fit != now.fit || old.stable_far != now.stable_far) return Reason::kFit;
  if (now.stable_far > 0.0f) {
    if ((std::abs(old.sun[1]) < 0.99f) != (std::abs(now.sun[1]) < 0.99f)) return Reason::kLight;
    const double travel = std::sqrt(DeltaSquared(old.eye, now.eye));
    if (travel > cascade_fit::kOneFrameTravel) return Reason::kTravel;
    // In a world-aligned frame a turn can hold while the padded box still
    // encloses the new cone. Include both pitch and roll in the angle bound.
    const float cosine = std::min(Dot(old.forward, now.forward), Dot(old.up, now.up));
    if (!cascade_fit::HoldCovers(travel, cosine, now.stable_far)) return Reason::kTurn;
  } else {
    const float travel = Width(cascade) / 64.0f;
    if (DeltaSquared(old.eye, now.eye) > travel * travel) return Reason::kTravel;
    if (Dot(old.heading, now.heading) < 0.998629535f ||
        Dot(old.forward, now.forward) < 0.998629535f) return Reason::kTurn;
  }
  if (CasterChanged(cascade, old_casters, casters)) return Reason::kCaster;
  if (age >= ReferencePeriod(cascade)) return Reason::kCadence;
  return Reason::kHold;
}

#if defined(LARECOMP_BLOOD)
// Match cascade_schedule.blood without relying on host padding or aliasing.
inline std::array<float, 24> PackView(const View& v) {
  std::array<float, 24> data;
  std::copy_n(v.eye.begin(), 3, data.begin());
  std::copy_n(v.forward.begin(), 3, data.begin() + 3);
  std::copy_n(v.heading.begin(), 3, data.begin() + 6);
  std::copy_n(v.sun.begin(), 3, data.begin() + 9);
  std::copy_n(v.fit.begin(), 8, data.begin() + 12);
  std::copy_n(v.up.begin(), 3, data.begin() + 20);
  data[23] = v.stable_far;
  return data;
}

struct PackedCasters {
  uint32_t words[5 * std::tuple_size_v<decltype(Casters::items)>];
  size_t size = 0;

  explicit PackedCasters(const Casters& casters) {
    for (unsigned i = 0; i < casters.count; ++i) {
      const auto& caster = casters.items[i];
      words[size++] = caster.id;
      words[size++] = caster.last_cascade;
      for (float x : caster.position) words[size++] = std::bit_cast<uint32_t>(x);
    }
  }
};
#endif

inline Reason Decide(uint8_t cascade, uint64_t age, const View& old, const View& now,
                     const Casters& old_casters, const Casters& casters) {
#if defined(LARECOMP_BLOOD)
  const auto a = PackView(old), b = PackView(now);
  const uint32_t flags[] = {old.valid, old.cut, old.hour_jump, uint32_t(old.weather), old_casters.incomplete,
                            now.valid, now.cut, now.hour_jump, uint32_t(now.weather), casters.incomplete};
  const PackedCasters before(old_casters), after(casters);
  return static_cast<Reason>(la_cascade_decide(cascade, age, a.data(), a.size(), b.data(), b.size(),
                                               flags, std::size(flags), before.words, before.size,
                                               after.words, after.size));
#else
  return ReferenceDecide(cascade, age, old, now, old_casters, casters);
#endif
}

inline constexpr std::array kDrawLabels = {
    "sun cascade 1 draws", "sun cascade 2 draws", "sun cascade 3 draws", "sun cascade 4 draws"};
inline constexpr std::array kResolveLabels = {
    "sun cascade 1 resolve", "sun cascade 2 resolve", "sun cascade 3 resolve", "sun cascade 4 resolve"};

}  // namespace mcla::gpu::cascade_schedule
