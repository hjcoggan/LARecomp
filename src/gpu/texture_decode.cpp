// MCLA GPU renderer -- guest texture levels decoded on the CPU. See
// texture_decode.h.
//
// The DXT decompression is Xenia's arithmetic (src/xenia/gpu/shaders/
// pixel_formats.xesli: XeDXTColorEndpointsToBGR8In10, XeDXTHighColorWeights,
// XeDXTOpaqueRowToRGB8, XeDXT1TransRowToRGBA8, XeDXT58StepRowToA8,
// XeDXT56StepRowToA8, the 4-bit DXT3 alpha replication), written per texel.
// Copyright 2022 Ben Vanik and the Xenia authors, BSD-3-Clause.

#include "texture_decode.h"
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <vector>

// SSSE3 (pshufb) for the byte swaps. The renderer's objects are built with -msse4.1 on x86-64
// (rexglue_apply_target_settings in src/gpu/CMakeLists.txt), which includes SSSE3, and the SDK
// the game runs on needs the same. AArch64 has NEON. Other targets use integer operations.
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__SSSE3__) || (defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64))
#include <tmmintrin.h>
#define MCLA_TEXTURE_DECODE_SSSE3 1
#else
#define MCLA_TEXTURE_DECODE_SSSE3 0
#endif

#include <rex/xenos/texture.h>
#include <rex/xenos/format.h>

namespace mcla::gpu::texture_decode {

namespace xe = rex::xenos;

namespace {

uint32_t Log2(uint32_t bytes_per_block) {
  uint32_t log2 = 0;
  while ((1u << (log2 + 1)) <= bytes_per_block) {
    ++log2;
  }
  return log2;
}

uint32_t SwapUnit(uint32_t endian) {
  switch (xe::Endian(endian)) {
    case xe::Endian::k8in16: return 2;
    case xe::Endian::k8in32:
    case xe::Endian::k16in32: return 4;
    default: return 1;
  }
}

// Undoes the fetch's endian swap over `length` bytes (a multiple of the unit).
void Swap(uint8_t* data, uint32_t length, uint32_t endian) {
  switch (xe::Endian(endian)) {
    case xe::Endian::k8in16:
      for (uint32_t i = 0; i + 1 < length; i += 2) {
        std::swap(data[i], data[i + 1]);
      }
      break;
    case xe::Endian::k8in32:
      for (uint32_t i = 0; i + 3 < length; i += 4) {
        std::swap(data[i], data[i + 3]);
        std::swap(data[i + 1], data[i + 2]);
      }
      break;
    case xe::Endian::k16in32:
      for (uint32_t i = 0; i + 3 < length; i += 4) {
        std::swap(data[i], data[i + 2]);
        std::swap(data[i + 1], data[i + 3]);
      }
      break;
    default:
      break;
  }
}

uint16_t LoadLe16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
uint32_t LoadLe32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

// Reads the block at `offset` into `out` (bytes_per_block bytes) with the
// endian swap undone. A block smaller than the swap unit is cut out of its
// swapped unit, as the GPU sees memory in aligned units. False (zeros) when
// any byte needed lies beyond `readable`.
bool ReadBlock(const Source& s, uint32_t offset, uint8_t* out) {
  const uint32_t bpb = s.bytes_per_block;
  const uint32_t unit = SwapUnit(s.endian);
  if (bpb >= unit) {
    if (uint64_t(offset) + bpb > s.readable) {
      std::memset(out, 0, bpb);
      return false;
    }
    std::memcpy(out, s.data + offset, bpb);
    Swap(out, bpb, s.endian);
    return true;
  }
  const uint32_t aligned = offset & ~(unit - 1);
  if (uint64_t(aligned) + unit > s.readable) {
    std::memset(out, 0, bpb);
    return false;
  }
  uint8_t word[4];
  std::memcpy(word, s.data + aligned, unit);
  Swap(word, unit, s.endian);
  std::memcpy(out, word + (offset - aligned), bpb);
  return true;
}

// --- DXT (Xenia's arithmetic, see the top of the file) ----------------------

// One endpoint of a 5:6:5 color as 8-bit components with bit replication.
struct Rgb8 {
  uint32_t r, g, b;
};
Rgb8 Endpoint(uint16_t c) {
  const uint32_t r5 = (c >> 11) & 31, g6 = (c >> 5) & 63, b5 = c & 31;
  return Rgb8{(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)};
}

// Exact integer division by 3, 5, 7 over the full DXT interpolation domains
// (matching blood/dxt_decode.blood):
//   Div3: exact for x in [0, 2047] (DXT max 3 * 255 = 765)
//   Div5: exact for x in [0, 2733] (DXT5 6-step max 5 * 255 = 1275)
//   Div7: exact for x in [0, 5465] (DXT5 8-step max 7 * 255 = 1785)
constexpr uint32_t Div3(uint32_t x) { return (x * 683u) >> 11; }
constexpr uint32_t Div5(uint32_t x) { return (x * 1639u) >> 13; }
constexpr uint32_t Div7(uint32_t x) { return (x * 2341u) >> 14; }

// Builds the 4-entry RGBA8 palette for a DXT color block with only two
// interpolated colors (zero per-texel divisions).
template <bool kPunchthrough>
inline void BuildColorPalette(const uint8_t* block, uint32_t alpha_mask, uint32_t pal[4]) {
  const uint16_t c0 = LoadLe16(block);
  const uint16_t c1 = LoadLe16(block + 2);
  const Rgb8 e0 = Endpoint(c0), e1 = Endpoint(c1);
  pal[0] = e0.r | (e0.g << 8) | (e0.b << 16) | alpha_mask;
  pal[1] = e1.r | (e1.g << 8) | (e1.b << 16) | alpha_mask;
  if constexpr (kPunchthrough) {
    // Branchless selection avoids a 50% mispredict penalty when c0 <= c1 varies per block.
    // 3-color mode: 00 = color0, 01 = color1, 10 = (color0 + color1) >> 1, 11 = transparent black
    // (XeDXT1TransRowToRGBA8). 4-color mode: exact integer division by 3 (XeDXTOpaqueRowToRGB8).
    const bool three_color = c0 <= c1;
    const uint32_t r2 = three_color ? ((e0.r + e1.r) >> 1) : Div3(2u * e0.r + e1.r);
    const uint32_t g2 = three_color ? ((e0.g + e1.g) >> 1) : Div3(2u * e0.g + e1.g);
    const uint32_t b2 = three_color ? ((e0.b + e1.b) >> 1) : Div3(2u * e0.b + e1.b);
    const uint32_t p3 = Div3(e0.r + 2u * e1.r) | (Div3(e0.g + 2u * e1.g) << 8) |
                        (Div3(e0.b + 2u * e1.b) << 16) | alpha_mask;
    pal[2] = r2 | (g2 << 8) | (b2 << 16) | alpha_mask;
    pal[3] = three_color ? 0u : p3;
    return;
  }
  // Weights of (color0, color1): 00 = 3:0, 01 = 0:3, 10 = 2:1, 11 = 1:2,
  // exact integer division by 3 (XeDXTOpaqueRowToRGB8).
  pal[2] = Div3(2u * e0.r + e1.r) | (Div3(2u * e0.g + e1.g) << 8) |
           (Div3(2u * e0.b + e1.b) << 16) | alpha_mask;
  pal[3] = Div3(e0.r + 2u * e1.r) | (Div3(e0.g + 2u * e1.g) << 8) |
           (Div3(e0.b + 2u * e1.b) << 16) | alpha_mask;
}

// Builds the 8-entry A8 palette for a DXT4/5 interpolated alpha block with only
// 6 interpolated values (zero per-texel divisions, branchless).
inline void BuildAlphaPalette(const uint8_t* block, uint8_t apal[8]) {
  const uint32_t a0 = block[0], a1 = block[1];
  const bool eight = a0 > a1;
  apal[0] = uint8_t(a0);
  apal[1] = uint8_t(a1);
  // 8-step (a0 > a1): Div7 with weights (6,1)..(1,6) (XeDXT58StepRowToA8).
  // 6-step (a0 <= a1): Div5 with weights (4,1)..(1,4), 110 = 0, 111 = 255 (XeDXT56StepRowToA8).
  const uint32_t base_w0 = eight ? 6u : 4u;
  const uint32_t mul = eight ? 2341u : 1639u;
  const uint32_t sh = eight ? 14u : 13u;
  apal[2] = uint8_t((((base_w0 - 0u) * a0 + 1u * a1) * mul) >> sh);
  apal[3] = uint8_t((((base_w0 - 1u) * a0 + 2u * a1) * mul) >> sh);
  apal[4] = uint8_t((((base_w0 - 2u) * a0 + 3u * a1) * mul) >> sh);
  apal[5] = uint8_t((((base_w0 - 3u) * a0 + 4u * a1) * mul) >> sh);
  apal[6] = uint8_t(eight ? Div7(2u * a0 + 5u * a1) : 0u);
  apal[7] = uint8_t(eight ? Div7(1u * a0 + 6u * a1) : 255u);
}

// 16 RGBA8 texels (row-major, R in the low byte) of a DXT color block (8
// bytes, PC layout after the endian swap). `punchthrough`: the DXT1 rule that
// color0 <= color1 selects three colors and transparent black; DXT3/DXT5 color
// blocks are always four-color.
void DecodeColorBlock(const uint8_t* block, bool punchthrough, uint32_t texels[16]) {
  uint32_t pal[4];
  if (punchthrough) {
    BuildColorPalette<true>(block, 0xFF000000u, pal);
  } else {
    BuildColorPalette<false>(block, 0xFF000000u, pal);
  }
  const uint32_t codes = LoadLe32(block + 4);
  for (uint32_t i = 0; i < 16; ++i) {
    texels[i] = pal[(codes >> (2 * i)) & 3u];
  }
}

// DXT3 explicit alpha: 4 bits per texel, replicated to 8 (a4 * 17).
void ApplyExplicitAlpha(const uint8_t* block, uint32_t texels[16]) {
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t a4 = (block[i >> 1] >> ((i & 1) * 4)) & 0xF;
    texels[i] = (texels[i] & 0x00FFFFFFu) | ((a4 * 17u) << 24);
  }
}

// DXT5 interpolated alpha: alpha0 > alpha1 interpolates 8 steps by integer
// division by 7; otherwise 6 steps by 5, with 110 = 0 and 111 = 255
// (XeDXT58StepRowToA8, XeDXT56StepRowToA8).
void ApplyInterpolatedAlpha(const uint8_t* block, uint32_t texels[16]) {
  uint8_t apal[8];
  BuildAlphaPalette(block, apal);
  const uint64_t codes = uint64_t(LoadLe32(block + 2)) | (uint64_t(LoadLe16(block + 6)) << 32);
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t a = apal[(codes >> (3 * i)) & 7u];
    texels[i] = (texels[i] & 0x00FFFFFFu) | (a << 24);
  }
}

#if defined(__aarch64__)
// 256-entry row shuffle LUT for vqtbl1q_u8: maps a row's 4 packed 2-bit color
// codes (one byte) to the 16 byte indices selecting RGBA8 texels from a 4-color
// palette held in one uint8x16_t.
struct alignas(16) DxtRowLut {
  uint8_t idx[256][16];
};
constexpr DxtRowLut MakeDxtRowLut() {
  DxtRowLut t{};
  for (uint32_t row = 0; row < 256; ++row) {
    for (uint32_t tx = 0; tx < 4; ++tx) {
      const uint8_t base = uint8_t(((row >> (2 * tx)) & 3u) * 4u);
      t.idx[row][tx * 4 + 0] = base + 0;
      t.idx[row][tx * 4 + 1] = base + 1;
      t.idx[row][tx * 4 + 2] = base + 2;
      t.idx[row][tx * 4 + 3] = base + 3;
    }
  }
  return t;
}
inline constexpr DxtRowLut kDxtRowLut = MakeDxtRowLut();

// 64-entry LUT mapping two 3-bit DXT5 alpha codes to an 8-byte vqtbl1q_u8
// index mask that places the two alpha bytes at offsets 3 and 7 and zeros RGB
// lanes (0xFF is out of range for vqtbl1q_u8).
struct alignas(16) Dxt5AlphaPairLut {
  uint64_t idx[64];
};
constexpr Dxt5AlphaPairLut MakeDxt5AlphaPairLut() {
  Dxt5AlphaPairLut t{};
  for (uint32_t p = 0; p < 64; ++p) {
    const uint64_t a0 = p & 7u;
    const uint64_t a1 = (p >> 3) & 7u;
    t.idx[p] = 0x00FFFFFF00FFFFFFull | (a0 << 24) | (a1 << 56);
  }
  return t;
}
inline constexpr Dxt5AlphaPairLut kDxt5AlphaPairLut = MakeDxt5AlphaPairLut();

// 256-entry LUT mapping one DXT3 alpha byte (two 4-bit nibbles) to two RGBA8
// alpha-only texels (a4 * 17 in bytes 3 and 7).
struct alignas(16) Dxt3AlphaPairLut {
  uint64_t alpha[256];
};
constexpr Dxt3AlphaPairLut MakeDxt3AlphaPairLut() {
  Dxt3AlphaPairLut t{};
  for (uint32_t b = 0; b < 256; ++b) {
    const uint64_t a0 = (b & 0xFu) * 17u;
    const uint64_t a1 = (b >> 4) * 17u;
    t.alpha[b] = (a0 << 24) | (a1 << 56);
  }
  return t;
}
inline constexpr Dxt3AlphaPairLut kDxt3AlphaPairLut = MakeDxt3AlphaPairLut();

// Builds a 4-entry RGBA8 palette directly in a NEON uint8x16_t with zero branches
// and zero GPR<->NEON ping-pong. Uses sqdmulh.8h (vqdmulhq_n_s16) with multiplier
// 10923, which computes exact floor(x / 3) for all x in [0, 765].
template <bool kPunchthrough>
inline uint8x16_t BuildColorPaletteNeon(const uint8_t* block, int16_t alpha_val) {
  const uint16_t c0 = LoadLe16(block);
  const uint16_t c1 = LoadLe16(block + 2);
  const uint32_t r0 = (c0 >> 11) & 31u, g0 = (c0 >> 5) & 63u, b0 = c0 & 31u;
  const uint32_t r1 = (c1 >> 11) & 31u, g1 = (c1 >> 5) & 63u, b1 = c1 & 31u;
  const int16x4_t e0 = {int16_t((r0 << 3) | (r0 >> 2)), int16_t((g0 << 2) | (g0 >> 4)),
                        int16_t((b0 << 3) | (b0 >> 2)), alpha_val};
  const int16x4_t e1 = {int16_t((r1 << 3) | (r1 >> 2)), int16_t((g1 << 2) | (g1 >> 4)),
                        int16_t((b1 << 3) | (b1 >> 2)), alpha_val};
  const int16x8_t e01 = vcombine_s16(e0, e1);
  const int16x8_t e10 = vcombine_s16(e1, e0);
  // Low 4 lanes: 2*e0 + e1; high 4 lanes: e0 + 2*e1. Alpha lane stays alpha_val (0 or 255).
  const int16x8_t sum3 = vaddq_s16(vaddq_s16(e01, e01), e10);
  int16x8_t p23 = vqdmulhq_n_s16(sum3, 10923);
  if constexpr (kPunchthrough) {
    const uint16x8_t three_mask = vdupq_n_u16(c0 <= c1 ? 0xFFFFu : 0u);
    const int16x4_t mid = vshrn_n_s32(vaddl_s16(e0, e1), 1);
    const int16x8_t p23_3 = vcombine_s16(mid, vdup_n_s16(0));
    p23 = vbslq_s16(three_mask, p23_3, p23);
  }
  return vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(e01)), vmovn_u16(vreinterpretq_u16_s16(p23)));
}

// Builds the 8-entry DXT5 A8 palette in the low 8 bytes of a NEON uint8x16_t
// (upper 8 bytes zeroed) with zero branches using sqdmulh.8h:
//   8-step (a0 > a1): exact floor(x / 7) via 4682 on x in [0, 1785].
//   6-step (a0 <= a1): exact floor(x / 5) via 6554 on x in [0, 1275], with
//                      lane 6 = 0 and lane 7 = 5 * 255 = 1275 -> 255.
inline uint8x16_t BuildAlphaPaletteNeon(const uint8_t* block) {
  static constexpr int16_t kW0_8[8] = {7, 0, 6, 5, 4, 3, 2, 1};
  static constexpr int16_t kW1_8[8] = {0, 7, 1, 2, 3, 4, 5, 6};
  static constexpr int16_t kW0_6[8] = {5, 0, 4, 3, 2, 1, 0, 0};
  static constexpr int16_t kW1_6[8] = {0, 5, 1, 2, 3, 4, 0, 0};
  static constexpr int16_t kBias6[8] = {0, 0, 0, 0, 0, 0, 0, 1275};
  const int16_t a0 = int16_t(block[0]);
  const int16_t a1 = int16_t(block[1]);
  const uint16x8_t m8 = vdupq_n_u16(a0 > a1 ? 0xFFFFu : 0u);
  const int16x8_t w0 = vbslq_s16(m8, vld1q_s16(kW0_8), vld1q_s16(kW0_6));
  const int16x8_t w1 = vbslq_s16(m8, vld1q_s16(kW1_8), vld1q_s16(kW1_6));
  const int16x8_t bias = vbicq_s16(vld1q_s16(kBias6), vreinterpretq_s16_u16(m8));
  const int16x8_t mul = vbslq_s16(m8, vdupq_n_s16(4682), vdupq_n_s16(6554));
  const int16x8_t sum = vaddq_s16(vmlaq_n_s16(vmulq_n_s16(w0, a0), w1, a1), bias);
  const int16x8_t res = vqdmulhq_s16(sum, mul);
  return vcombine_u8(vmovn_u16(vreinterpretq_u16_s16(res)), vdup_n_u8(0));
}

template <format::TextureDecompress kFmt>
void DecodeDxtInteriorNeon(const uint8_t* src_base, uint32_t src_pitch, uint32_t full_bx,
                           uint32_t full_by, uint8_t* out, uint32_t out_pitch) {
  constexpr uint32_t kBpb = (kFmt == format::TextureDecompress::kDXT1) ? 8u : 16u;
  for (uint32_t by = 0; by < full_by; ++by) {
    const uint8_t* block = src_base + size_t(by) * src_pitch;
    uint8_t* d0 = out + uint64_t(by * 4) * out_pitch;
    uint8_t* d1 = d0 + out_pitch;
    uint8_t* d2 = d1 + out_pitch;
    uint8_t* d3 = d2 + out_pitch;
    for (uint32_t bx = 0; bx < full_bx; ++bx, block += kBpb, d0 += 16, d1 += 16, d2 += 16, d3 += 16) {
      if constexpr (kFmt == format::TextureDecompress::kDXT1) {
        const uint8x16_t pal_v = BuildColorPaletteNeon<true>(block, 0xFF);
        vst1q_u8(d0, vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[4]])));
        vst1q_u8(d1, vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[5]])));
        vst1q_u8(d2, vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[6]])));
        vst1q_u8(d3, vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[7]])));
      } else if constexpr (kFmt == format::TextureDecompress::kDXT2_3) {
        const uint8x16_t pal_v = BuildColorPaletteNeon<false>(block + 8, 0);
        const uint8x16_t r0 = vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[12]]));
        const uint8x16_t r1 = vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[13]]));
        const uint8x16_t r2 = vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[14]]));
        const uint8x16_t r3 = vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[15]]));
        vst1q_u8(d0, vorrq_u8(r0, vreinterpretq_u8_u64(vcombine_u64(
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[0]]),
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[1]])))));
        vst1q_u8(d1, vorrq_u8(r1, vreinterpretq_u8_u64(vcombine_u64(
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[2]]),
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[3]])))));
        vst1q_u8(d2, vorrq_u8(r2, vreinterpretq_u8_u64(vcombine_u64(
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[4]]),
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[5]])))));
        vst1q_u8(d3, vorrq_u8(r3, vreinterpretq_u8_u64(vcombine_u64(
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[6]]),
                                     vld1_u64(&kDxt3AlphaPairLut.alpha[block[7]])))));
      } else {
        const uint8x16_t apal_v = BuildAlphaPaletteNeon(block);
        const uint64_t acodes =
            uint64_t(LoadLe32(block + 2)) | (uint64_t(LoadLe16(block + 6)) << 32);
        const uint8x16_t pal_v = BuildColorPaletteNeon<false>(block + 8, 0);
        const auto emit = [&](uint8_t* dst, uint32_t ty) {
          const uint8x16_t rgb = vqtbl1q_u8(pal_v, vld1q_u8(kDxtRowLut.idx[block[12 + ty]]));
          const uint32_t rb = uint32_t(acodes >> (12 * ty)) & 0xFFFu;
          const uint8x16_t aidx = vreinterpretq_u8_u64(
              vcombine_u64(vld1_u64(&kDxt5AlphaPairLut.idx[rb & 63u]),
                           vld1_u64(&kDxt5AlphaPairLut.idx[rb >> 6])));
          vst1q_u8(dst, vorrq_u8(rgb, vqtbl1q_u8(apal_v, aidx)));
        };
        emit(d0, 0);
        emit(d1, 1);
        emit(d2, 2);
        emit(d3, 3);
      }
    }
  }
}
#endif

template <format::TextureDecompress kFmt>
inline void DecodeDxtBlockScalar(const uint8_t* block, uint32_t texels[16]) {
  if constexpr (kFmt == format::TextureDecompress::kDXT1) {
    DecodeColorBlock(block, /*punchthrough=*/true, texels);
  } else if constexpr (kFmt == format::TextureDecompress::kDXT2_3) {
    DecodeColorBlock(block + 8, false, texels);
    ApplyExplicitAlpha(block, texels);
  } else {
    DecodeColorBlock(block + 8, false, texels);
    ApplyInterpolatedAlpha(block, texels);
  }
}

template <format::TextureDecompress kFmt>
void DecodeDxtImage(const uint8_t* src_base, uint32_t src_pitch, uint32_t width_blocks,
                    uint32_t height_blocks, uint32_t width, uint32_t height, uint8_t* out,
                    uint32_t out_pitch, bool simd) {
  constexpr uint32_t kBpb = (kFmt == format::TextureDecompress::kDXT1) ? 8u : 16u;
  const uint32_t full_bx = std::min(width_blocks, width >> 2);
  const uint32_t full_by = std::min(height_blocks, height >> 2);
  uint32_t texels[16];

#if defined(__aarch64__)
  if (simd) {
    DecodeDxtInteriorNeon<kFmt>(src_base, src_pitch, full_bx, full_by, out, out_pitch);
  } else
#endif
  {
    (void)simd;
    for (uint32_t by = 0; by < full_by; ++by) {
      const uint8_t* block = src_base + size_t(by) * src_pitch;
      uint8_t* d0 = out + uint64_t(by * 4) * out_pitch;
      uint8_t* d1 = d0 + out_pitch;
      uint8_t* d2 = d1 + out_pitch;
      uint8_t* d3 = d2 + out_pitch;
      for (uint32_t bx = 0; bx < full_bx;
           ++bx, block += kBpb, d0 += 16, d1 += 16, d2 += 16, d3 += 16) {
        DecodeDxtBlockScalar<kFmt>(block, texels);
        std::memcpy(d0, &texels[0], 16);
        std::memcpy(d1, &texels[4], 16);
        std::memcpy(d2, &texels[8], 16);
        std::memcpy(d3, &texels[12], 16);
      }
    }
  }

  // Right-edge partial blocks for interior block rows (all 4 texel rows valid).
  if (full_bx < width_blocks) {
    for (uint32_t by = 0; by < full_by; ++by) {
      const uint8_t* row_src = src_base + size_t(by) * src_pitch;
      for (uint32_t bx = full_bx; bx < width_blocks; ++bx) {
        const uint32_t x0 = bx * 4;
        if (x0 >= width) {
          break;
        }
        DecodeDxtBlockScalar<kFmt>(row_src + size_t(bx) * kBpb, texels);
        const uint32_t cols = std::min(4u, width - x0);
        for (uint32_t ty = 0; ty < 4; ++ty) {
          std::memcpy(out + uint64_t(by * 4 + ty) * out_pitch + x0 * 4, &texels[ty * 4], cols * 4);
        }
      }
    }
  }

  // Bottom-edge partial block rows.
  for (uint32_t by = full_by; by < height_blocks; ++by) {
    const uint32_t y0 = by * 4;
    if (y0 >= height) {
      break;
    }
    const uint32_t rows = std::min(4u, height - y0);
    const uint8_t* row_src = src_base + size_t(by) * src_pitch;
    for (uint32_t bx = 0; bx < width_blocks; ++bx) {
      const uint32_t x0 = bx * 4;
      if (x0 >= width) {
        break;
      }
      DecodeDxtBlockScalar<kFmt>(row_src + size_t(bx) * kBpb, texels);
      const uint32_t cols = std::min(4u, width - x0);
      for (uint32_t ty = 0; ty < rows; ++ty) {
        std::memcpy(out + uint64_t(y0 + ty) * out_pitch + x0 * 4, &texels[ty * 4], cols * 4);
      }
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// The fast decoder
// ---------------------------------------------------------------------------
// Decode() below gives the bytes DecodeReference() gives (the per-block decoder this file started
// with, kept as the reference and as the fallback). What it does differently:
//
// - The Xenos 2D tiling address of a block is the origin of its 32x32-block macro tile plus an
//   offset inside the tile that depends on neither the pitch nor the tile:
//   inner(x, y) = X[x & 31] ^ Y[y & 31] (tables per block size, built once from the SDK's own
//   GetTiledOffset2D and checked against it there), and the origin of tile (tx, ty) is
//   GetTiledOffset2D(32 tx, 32 ty). Both are verified for every block size and several pitches by
//   the self-test; the origin is one SDK call per tile instead of one per block.
// - In a tile, blocks that are neighbours in a row are neighbours in memory for a run of 8 blocks
//   (1 and 2 byte blocks), 4 (4 byte), 2 (8 byte) or 1 (16 byte): 8 or 16 bytes. A run is one
//   load, one byte swap and one store (SSSE3 pshufb, or two 64-bit swaps without it). Runs are at
//   most 16 bytes, so wider vectors would need gathers and buy nothing here.
// - The fetch's endian swap is a permutation inside aligned 2 or 4 byte units, so it commutes
//   with taking a block out of memory: swapping the bytes of every unit of the source and then
//   reading blocks is what ReadBlock does, also for blocks smaller than the unit.
// - Everything the reference reads is checked once for the whole level (the full tile bound,
//   then exact tiled reach with Blood if needed). A level that does not pass, which is the
//   rare one at the end of committed memory, and any case outside the tables (a block size that is
//   not 1, 2, 4, 8 or 16; a load that does not match the block size; a linear pitch that is not a
//   multiple of the block) is decoded by the reference, so incomplete levels, zero fill and the
//   return value stay what they were.
// - The loads that change the texels (1:5:5:5, depth, DXT decompression) run over the rows the
//   copy made, in place or from a temporary buffer.
//
// A Python model compared the decoder's output
// against the per-block decoder over 4000 random levels (all block sizes and
// endians, tiled and linear sources, offsets, pitches and unreadable tails).
//
// Address decomposition was checked for every block size and several pitches
// against the SDK formula. The C++ equality checks are mcla_gpu_texture_decode_selftest and
// _verify are for. The speed-up (expected 5-10x on the decode itself, from about 0.65 GB/s to a few
// GB/s per core) is an estimate from the instruction count per 16 bytes, not a measurement.
// When the build does not define __SSSE3__,
// the 64-bit scalar loops produce the same bytes.
//
// Threading: pure functions; the tables are built once (a function-local static); the temporary
// row buffer is per thread.

namespace {

// The self-test sets it to false to run the scalar loops as well.
std::atomic<bool> g_simd{true};
// Decodes the fast path made, and the ones it handed to DecodeReference (the self-test reports
// both: a pass that was all fallbacks would prove nothing).
std::atomic<uint64_t> g_fast_decodes{0};
std::atomic<uint64_t> g_fallback_decodes{0};

enum SwapMode : uint32_t { kSwapNone = 0, kSwap8in16 = 1, kSwap8in32 = 2, kSwap16in32 = 3 };

// xenos::Endian: 0 none, 1 8in16, 2 8in32, 3 16in32; anything else is no swap (SwapUnit).
constexpr uint32_t ModeOf(uint32_t endian) { return endian <= 3 ? endian : 0u; }

// Blocks that are neighbours in memory inside a tile row, by log2 of the block size.
constexpr uint32_t RunBlocks(uint32_t bpb_log2) { return bpb_log2 <= 1 ? 8u : (16u >> bpb_log2); }

constexpr uint64_t AlignUp64(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

struct TileTables {
  uint32_t x[5][32];      // GetTiledOffset2D(x, 0, 32, b)
  uint32_t y[5][32];      // GetTiledOffset2D(0, y, 32, b)
  uint32_t max_inner[5];  // the largest x ^ y: how far from its origin a tile's block can lie
  bool ok;                // the tables reproduce the SDK's function; false: use the reference
};

TileTables BuildTileTables() {
  TileTables t{};
  t.ok = true;
  for (uint32_t b = 0; b < 5; ++b) {
    const uint32_t bpb = 1u << b;
    const uint32_t run = RunBlocks(b);
    for (uint32_t i = 0; i < 32; ++i) {
      t.x[b][i] = uint32_t(xe::GetTiledOffset2D(int32_t(i), 0, 32, b));
      t.y[b][i] = uint32_t(xe::GetTiledOffset2D(0, int32_t(i), 32, b));
    }
    uint32_t max_inner = 0;
    for (uint32_t yl = 0; yl < 32; ++yl) {
      for (uint32_t xl = 0; xl < 32; ++xl) {
        const uint32_t inner = t.x[b][xl] ^ t.y[b][yl];
        if (inner != uint32_t(xe::GetTiledOffset2D(int32_t(xl), int32_t(yl), 32, b))) {
          t.ok = false;
        }
        // Inside a run each block follows the one before it.
        if ((xl & (run - 1)) != 0 && inner != (t.x[b][xl - 1] ^ t.y[b][yl]) + bpb) {
          t.ok = false;
        }
        max_inner = std::max(max_inner, inner);
      }
    }
    t.max_inner[b] = max_inner;
    // Origin + inner holds at another pitch too, in the neighbouring tiles.
    for (uint32_t y = 0; y < 64; ++y) {
      for (uint32_t x = 0; x < 64; ++x) {
        const uint32_t origin =
            uint32_t(xe::GetTiledOffset2D(int32_t(x & ~31u), int32_t(y & ~31u), 96, b));
        if (uint32_t(xe::GetTiledOffset2D(int32_t(x), int32_t(y), 96, b)) !=
            origin + (t.x[b][x & 31] ^ t.y[b][y & 31])) {
          t.ok = false;
        }
      }
    }
  }
  return t;
}

const TileTables& Tables() {
  static const TileTables tables = BuildTileTables();
  return tables;
}

// --- byte swaps ------------------------------------------------------------

template <uint32_t kMode>
inline uint32_t Swap32(uint32_t v) {
  if constexpr (kMode == kSwap8in16) {
    return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
  } else if constexpr (kMode == kSwap8in32) {
    return __builtin_bswap32(v);
  } else if constexpr (kMode == kSwap16in32) {
    return (v << 16) | (v >> 16);
  } else {
    return v;
  }
}

template <uint32_t kMode>
inline uint64_t Swap64(uint64_t v) {
  if constexpr (kMode == kSwap8in16) {
    return ((v & 0x00FF00FF00FF00FFull) << 8) | ((v >> 8) & 0x00FF00FF00FF00FFull);
  } else if constexpr (kMode == kSwap8in32) {
    const uint64_t r = __builtin_bswap64(v);  // all eight bytes reversed, then the halves back
    return (r << 32) | (r >> 32);
  } else if constexpr (kMode == kSwap16in32) {
    return ((v & 0x0000FFFF0000FFFFull) << 16) | ((v >> 16) & 0x0000FFFF0000FFFFull);
  } else {
    return v;
  }
}

#if MCLA_TEXTURE_DECODE_SSSE3
// pshufb control: result byte i is source byte mask[i].
template <uint32_t kMode>
inline __m128i SwapMask() {
  if constexpr (kMode == kSwap8in16) {
    return _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
  } else if constexpr (kMode == kSwap8in32) {
    return _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  } else {
    return _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
  }
}
#endif

// One run of 8 or 16 bytes at a source offset that is a multiple of the run's size (so whole
// swap units).
template <uint32_t kRunBytes, uint32_t kMode, bool kSimd>
inline void CopyRun(uint8_t* dst, const uint8_t* src) {
#if defined(__aarch64__)
  if constexpr (kSimd) {
    static_assert(kRunBytes == 8 || kRunBytes == 16);
    // A tiled run can end at the last readable byte. Never widen an 8-byte load.
    if constexpr (kRunBytes == 16) {
      auto v = vld1q_u8(src);
      if constexpr (kMode == kSwap8in16) v = vrev16q_u8(v);
      if constexpr (kMode == kSwap8in32) v = vrev32q_u8(v);
      if constexpr (kMode == kSwap16in32) v = vreinterpretq_u8_u16(vrev32q_u16(vreinterpretq_u16_u8(v)));
      vst1q_u8(dst, v);
    } else {
      auto v = vld1_u8(src);
      if constexpr (kMode == kSwap8in16) v = vrev16_u8(v);
      if constexpr (kMode == kSwap8in32) v = vrev32_u8(v);
      if constexpr (kMode == kSwap16in32) v = vreinterpret_u8_u16(vrev32_u16(vreinterpret_u16_u8(v)));
      vst1_u8(dst, v);
    }
    return;
  }
#elif MCLA_TEXTURE_DECODE_SSSE3
  if constexpr (kSimd) {
    __m128i v;
    if constexpr (kRunBytes == 16) {
      v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    } else {
      v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src));
    }
    if constexpr (kMode != kSwapNone) {
      v = _mm_shuffle_epi8(v, SwapMask<kMode>());
    }
    if constexpr (kRunBytes == 16) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), v);
    } else {
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), v);
    }
    return;
  }
#endif
  uint64_t a;
  std::memcpy(&a, src, 8);
  a = Swap64<kMode>(a);
  std::memcpy(dst, &a, 8);
  if constexpr (kRunBytes == 16) {
    uint64_t b;
    std::memcpy(&b, src + 8, 8);
    b = Swap64<kMode>(b);
    std::memcpy(dst + 8, &b, 8);
  }
}

// `bytes` bytes at `offset` from the origin `data`, swapped by unit as memory is: the byte at
// offset o comes from (o & ~(unit - 1)) + ((o & (unit - 1)) ^ flip). Slow and exact; for the edges
// of a level (the blocks of a partial run) and for the odd cases.
template <uint32_t kMode>
inline void CopyBytes(uint8_t* dst, const uint8_t* data, uint32_t offset, uint32_t bytes) {
  constexpr uint32_t kUnitMask = kMode == kSwapNone ? 0u : (kMode == kSwap8in16 ? 1u : 3u);
  constexpr uint32_t kFlip =
      kMode == kSwapNone ? 0u : (kMode == kSwap8in16 ? 1u : (kMode == kSwap8in32 ? 3u : 2u));
  for (uint32_t i = 0; i < bytes; ++i) {
    const uint32_t o = offset + i;
    dst[i] = data[(o & ~kUnitMask) + ((o & kUnitMask) ^ kFlip)];
  }
}

// --- tiled -----------------------------------------------------------------

struct UntileArgs {
  const uint8_t* data;
  uint32_t pitch_blocks;  // row pitch in blocks (GetTiledOffset2D aligns it to 32)
  uint32_t offset_x;      // blocks: where the level starts in its storage
  uint32_t offset_y;
  uint32_t width;         // blocks of the level
  uint32_t height;
  uint8_t* out;
  uint32_t out_pitch;
};

// Tile by tile (a tile's 1-16 KB are read in one go, the rows written 32 at a time), row by row
// in the tile, run by run in the row. Partial runs (the first or last blocks of a row when the
// level does not start or end on a run) go block by block.
template <uint32_t kB, uint32_t kMode, bool kSimd>
void UntileKernel(const UntileArgs& a) {
  constexpr uint32_t kBpb = 1u << kB;
  constexpr uint32_t kRun = RunBlocks(kB);
  constexpr uint32_t kRunBytes = kRun * kBpb;
  const TileTables& t = Tables();
  const uint32_t* xin = t.x[kB];
  const uint32_t* yin = t.y[kB];
  const uint32_t x_end = a.offset_x + a.width;
  const uint32_t y_end = a.offset_y + a.height;
  const uint32_t ty_last = (y_end - 1) >> 5;
  const uint32_t tx_last = (x_end - 1) >> 5;
  for (uint32_t ty = a.offset_y >> 5; ty <= ty_last; ++ty) {
    const uint32_t y_lo = std::max(a.offset_y, ty << 5);
    const uint32_t y_hi = std::min(y_end, (ty + 1) << 5);
    for (uint32_t tx = a.offset_x >> 5; tx <= tx_last; ++tx) {
      const uint32_t x_lo = std::max(a.offset_x, tx << 5);
      const uint32_t x_hi = std::min(x_end, (tx + 1) << 5);
      const uint8_t* tile =
          a.data + uint32_t(xe::GetTiledOffset2D(int32_t(tx << 5), int32_t(ty << 5), a.pitch_blocks,
                                                 kB));
      for (uint32_t y = y_lo; y < y_hi; ++y) {
        const uint32_t row_inner = yin[y & 31];
        uint8_t* dst = a.out + uint64_t(y - a.offset_y) * a.out_pitch +
                       uint64_t(x_lo - a.offset_x) * kBpb;
        // A complete tile row has a fixed number of aligned runs. Give the compiler
        // constant table indices and let it schedule independent loads together.
        if (x_hi - x_lo == 32) {
          for (uint32_t i = 0; i < 32; i += kRun) {
            CopyRun<kRunBytes, kMode, kSimd>(dst + i * kBpb, tile + (xin[i] ^ row_inner));
          }
          continue;
        }
        uint32_t x = x_lo;
        if constexpr (kRun > 1) {
          for (; x < x_hi && (x & (kRun - 1)) != 0; ++x, dst += kBpb) {
            CopyBytes<kMode>(dst, tile, xin[x & 31] ^ row_inner, kBpb);
          }
        }
        for (; x + kRun <= x_hi; x += kRun, dst += kRunBytes) {
          CopyRun<kRunBytes, kMode, kSimd>(dst, tile + (xin[x & 31] ^ row_inner));
        }
        for (; x < x_hi; ++x, dst += kBpb) {
          CopyBytes<kMode>(dst, tile, xin[x & 31] ^ row_inner, kBpb);
        }
      }
    }
  }
}

using UntileFn = void (*)(const UntileArgs&);

template <uint32_t kB, uint32_t kMode>
UntileFn PickUntileSimd(bool simd) {
  return simd ? &UntileKernel<kB, kMode, true> : &UntileKernel<kB, kMode, false>;
}

template <uint32_t kB>
UntileFn PickUntileMode(uint32_t mode, bool simd) {
  switch (mode) {
    case kSwap8in16: return PickUntileSimd<kB, kSwap8in16>(simd);
    case kSwap8in32: return PickUntileSimd<kB, kSwap8in32>(simd);
    case kSwap16in32: return PickUntileSimd<kB, kSwap16in32>(simd);
    default: return PickUntileSimd<kB, kSwapNone>(simd);
  }
}

UntileFn PickUntile(uint32_t bpb_log2, uint32_t mode, bool simd) {
  switch (bpb_log2) {
    case 0: return PickUntileMode<0>(mode, simd);
    case 1: return PickUntileMode<1>(mode, simd);
    case 2: return PickUntileMode<2>(mode, simd);
    case 3: return PickUntileMode<3>(mode, simd);
    case 4: return PickUntileMode<4>(mode, simd);
    default: return nullptr;
  }
}

// --- linear ----------------------------------------------------------------

// `bytes` at `offset` from the origin, the swap done by unit. The vector and word forms swap
// whole units, so they need the offset on a unit (4 bytes cover every mode).
template <uint32_t kMode, bool kSimd>
inline void SwapCopyRow(uint8_t* dst, const uint8_t* data, uint32_t offset, uint32_t bytes) {
  const uint8_t* src = data + offset;
  if constexpr (kMode == kSwapNone) {
    std::memcpy(dst, src, bytes);
  } else {
    uint32_t i = 0;
#if defined(__aarch64__)
    if constexpr (kSimd) {
      // Swaps are relative to the storage origin. Peel a partial word so
      // packed rows can use the same NEON loop as word-aligned rows.
      if ((offset & 3u) != 0) {
        if (bytes > UINT32_MAX - offset) {
          CopyBytes<kMode>(dst, data, offset, bytes);
          return;
        }
        i = std::min(bytes, 4u - (offset & 3u));
        CopyBytes<kMode>(dst, data, offset, i);
      }
    }
#endif
    if (((offset + i) & 3u) == 0) {
#if defined(__aarch64__)
      if constexpr (kSimd) {
        for (; bytes - i >= 64; i += 64) {
          for (uint32_t j = 0; j < 64; j += 16) {
            CopyRun<16, kMode, true>(dst + i + j, src + i + j);
          }
        }
        for (; bytes - i >= 16; i += 16) CopyRun<16, kMode, true>(dst + i, src + i);
      }
#elif MCLA_TEXTURE_DECODE_SSSE3
      if constexpr (kSimd) {
        const __m128i mask = SwapMask<kMode>();
        for (; i + 16 <= bytes; i += 16) {
          const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_shuffle_epi8(v, mask));
        }
      }
#endif
      for (; bytes - i >= 8; i += 8) {
        uint64_t v;
        std::memcpy(&v, src + i, 8);
        v = Swap64<kMode>(v);
        std::memcpy(dst + i, &v, 8);
      }
      for (; bytes - i >= 4; i += 4) {
        uint32_t v;
        std::memcpy(&v, src + i, 4);
        v = Swap32<kMode>(v);
        std::memcpy(dst + i, &v, 4);
      }
    }
    if (i < bytes) {
      CopyBytes<kMode>(dst + i, data, offset + i, bytes - i);
    }
  }
}

struct LinearArgs {
  const uint8_t* data;
  uint32_t row_pitch_bytes;
  uint32_t bytes_per_block;
  uint32_t offset_x;
  uint32_t offset_y;
  uint32_t width;  // blocks
  uint32_t height;
  uint8_t* out;
  uint32_t out_pitch;
};

template <uint32_t kMode, bool kSimd>
void LinearKernel(const LinearArgs& a) {
  const uint32_t row_bytes = a.width * a.bytes_per_block;
  for (uint32_t y = 0; y < a.height; ++y) {
    const uint32_t offset = (a.offset_y + y) * a.row_pitch_bytes + a.offset_x * a.bytes_per_block;
    SwapCopyRow<kMode, kSimd>(a.out + uint64_t(y) * a.out_pitch, a.data, offset, row_bytes);
  }
}

using LinearFn = void (*)(const LinearArgs&);

template <uint32_t kMode>
LinearFn PickLinearSimd(bool simd) {
  return simd ? &LinearKernel<kMode, true> : &LinearKernel<kMode, false>;
}

LinearFn PickLinear(uint32_t mode, bool simd) {
  switch (mode) {
    case kSwap8in16: return PickLinearSimd<kSwap8in16>(simd);
    case kSwap8in32: return PickLinearSimd<kSwap8in32>(simd);
    case kSwap16in32: return PickLinearSimd<kSwap16in32>(simd);
    default: return PickLinearSimd<kSwapNone>(simd);
  }
}

// Writes the blocks [0, width_blocks) x [0, height_blocks) of the level into `out` (rows
// out_pitch apart, bytes_per_block each) with the endian swap undone: what ReadBlock gives each of
// them. False when the reference has to do it (see the top of this section); nothing is written
// then.
bool CopyBlocks(const Source& s, uint32_t width_blocks, uint32_t height_blocks, uint8_t* out,
                uint32_t out_pitch) {
  const uint32_t bpb = s.bytes_per_block;
  if (bpb == 0 || bpb > 16 || (bpb & (bpb - 1)) != 0 || s.data == nullptr || width_blocks == 0 ||
      height_blocks == 0) {
    return false;
  }
  const uint32_t log2 = Log2(bpb);
  const uint32_t mode = ModeOf(s.endian);
  const uint32_t unit = SwapUnit(s.endian);
  const bool simd = g_simd.load(std::memory_order_relaxed);
  if (s.tiled) {
    const TileTables& t = Tables();
    if (!t.ok) {
      return false;
    }
    const uint32_t pitch_blocks = s.row_pitch_bytes / bpb;
    // The origin of tile (tx, ty) grows with tx + ty * the pitch in tiles, so the last tile's
    // origin plus the largest inner offset (and a whole swap unit) bounds every byte the level
    // reads.
    const uint32_t last_tx = (s.offset_x + width_blocks - 1) >> 5;
    const uint32_t last_ty = (s.offset_y + height_blocks - 1) >> 5;
    const uint64_t last_origin = uint32_t(
        xe::GetTiledOffset2D(int32_t(last_tx << 5), int32_t(last_ty << 5), pitch_blocks, log2));
    const uint32_t read_unit = std::max(bpb, unit);
    if (last_origin + t.max_inner[log2] + read_unit > s.readable) {
#ifdef LARECOMP_BLOOD
      // Padding after a partial tile may be uncommitted. CopyRun loads only complete
      // runs (exactly 8 or 16 bytes), and CopyBytes stays within the aligned swap
      // unit. The same bound as ReadBlock therefore covers both kinds of loads.
      const auto end = la_tiled_reach(s.offset_x, s.offset_y, width_blocks, height_blocks,
                                      pitch_blocks, log2, read_unit);
      if (!end || end > s.readable) return false;
#else
      return false;
#endif
    }
    const UntileFn fn = PickUntile(log2, mode, simd);
    if (!fn) {
      return false;
    }
    fn(UntileArgs{s.data, pitch_blocks, s.offset_x, s.offset_y, width_blocks, height_blocks, out,
                  out_pitch});
    return true;
  }
  if (s.row_pitch_bytes % bpb != 0) {
    return false;
  }
  const uint64_t end = uint64_t(s.offset_y + height_blocks - 1) * s.row_pitch_bytes +
                       uint64_t(s.offset_x + width_blocks) * bpb;
  if (AlignUp64(end, unit) > s.readable) {
    return false;
  }
  PickLinear(mode, simd)(LinearArgs{s.data, s.row_pitch_bytes, bpb, s.offset_x, s.offset_y,
                                    width_blocks, height_blocks, out, out_pitch});
  return true;
}

// The load of a request that is not a copy, over the rows CopyBlocks wrote.
void ConvertLoad(const Request& r, uint8_t* out, uint32_t out_pitch) {
  for (uint32_t y = 0; y < r.height_blocks; ++y) {
    uint8_t* row = out + uint64_t(y) * out_pitch;
    switch (r.load) {
      case format::TextureLoad::kCopy:
        return;
      case format::TextureLoad::kR5G5B5A1ToB5G5R5A1:
        for (uint32_t x = 0; x < r.width_blocks; ++x) {
          const uint16_t v = LoadLe16(row + x * 2);
          const uint16_t swapped =
              uint16_t((v & 0x83E0u) | ((v & 0x1Fu) << 10) | ((v >> 10) & 0x1Fu));
          std::memcpy(row + x * 2, &swapped, 2);
        }
        break;
      case format::TextureLoad::kDepthUnorm24:
        for (uint32_t x = 0; x < r.width_blocks; ++x) {
          const float f = xe::UNorm24To32(LoadLe32(row + x * 4) >> 8);
          std::memcpy(row + x * 4, &f, 4);
        }
        break;
      case format::TextureLoad::kDepthFloat20e4:
        for (uint32_t x = 0; x < r.width_blocks; ++x) {
          const float f = xe::Float20e4To32(LoadLe32(row + x * 4) >> 8);
          std::memcpy(row + x * 4, &f, 4);
        }
        break;
    }
  }
}

}  // namespace

uint32_t BlockOffset(const Source& s, uint32_t x, uint32_t y) {
  if (s.tiled) {
    const uint32_t pitch_blocks = s.row_pitch_bytes / s.bytes_per_block;
    return uint32_t(xe::GetTiledOffset2D(int32_t(x), int32_t(y), pitch_blocks,
                                         Log2(s.bytes_per_block)));
  }
  return y * s.row_pitch_bytes + x * s.bytes_per_block;
}

uint64_t Reach(const Source& s, uint32_t width_blocks, uint32_t height_blocks) {
  if (width_blocks == 0 || height_blocks == 0 || s.bytes_per_block == 0) {
    return 0;
  }
  const uint32_t unit = std::max(SwapUnit(s.endian), s.bytes_per_block);
  uint64_t reach = 0;
  if (!s.tiled) {
    const uint32_t last = BlockOffset(s, s.offset_x + width_blocks - 1, s.offset_y + height_blocks - 1);
    return ((uint64_t(last) & ~uint64_t(unit - 1)) + unit);
  }
#ifdef LARECOMP_BLOOD
  // Small levels can cost less to scan than to enter the Blood runtime.
  if (uint64_t(width_blocks) * height_blocks >= 16 && s.bytes_per_block <= 16 &&
      (s.bytes_per_block & (s.bytes_per_block - 1)) == 0) {
    const auto end = la_tiled_reach(s.offset_x, s.offset_y, width_blocks, height_blocks,
                                    s.row_pitch_bytes / s.bytes_per_block, Log2(s.bytes_per_block), unit);
    if (end) return end;
  }
#endif
  for (uint32_t y = 0; y < height_blocks; ++y) {
    for (uint32_t x = 0; x < width_blocks; ++x) {
      const uint64_t end =
          (uint64_t(BlockOffset(s, s.offset_x + x, s.offset_y + y)) & ~uint64_t(unit - 1)) + unit;
      reach = std::max(reach, end);
    }
  }
  return reach;
}

uint32_t HostRowBytes(const Request& r) {
  if (r.decompress != format::TextureDecompress::kNone) {
    return r.width * 4;
  }
  return r.width_blocks * r.source.bytes_per_block;
}

uint32_t HostRows(const Request& r) {
  return r.decompress != format::TextureDecompress::kNone ? r.height : r.height_blocks;
}

bool DecodeReference(const Request& r, uint8_t* out, uint32_t out_pitch) {
  const Source& s = r.source;
  const uint32_t bpb = s.bytes_per_block;
  bool complete = true;
  uint8_t block[16];
  if (r.decompress == format::TextureDecompress::kNone) {
    for (uint32_t y = 0; y < r.height_blocks; ++y) {
      uint8_t* row = out + uint64_t(y) * out_pitch;
      for (uint32_t x = 0; x < r.width_blocks; ++x) {
        const uint32_t offset = BlockOffset(s, s.offset_x + x, s.offset_y + y);
        complete &= ReadBlock(s, offset, block);
        uint8_t* dst = row + x * bpb;
        switch (r.load) {
          case format::TextureLoad::kCopy:
            std::memcpy(dst, block, bpb);
            break;
          case format::TextureLoad::kR5G5B5A1ToB5G5R5A1: {
            const uint16_t v = LoadLe16(block);
            const uint16_t swapped =
                uint16_t((v & 0x83E0u) | ((v & 0x1Fu) << 10) | ((v >> 10) & 0x1Fu));
            std::memcpy(dst, &swapped, 2);
            break;
          }
          case format::TextureLoad::kDepthUnorm24: {
            const float f = xe::UNorm24To32(LoadLe32(block) >> 8);
            std::memcpy(dst, &f, 4);
            break;
          }
          case format::TextureLoad::kDepthFloat20e4: {
            const float f = xe::Float20e4To32(LoadLe32(block) >> 8);
            std::memcpy(dst, &f, 4);
            break;
          }
        }
      }
    }
    return complete;
  }
  // Decompression: 4x4 texels per block, cut at the level's edge.
  uint32_t texels[16];
  for (uint32_t by = 0; by < r.height_blocks; ++by) {
    for (uint32_t bx = 0; bx < r.width_blocks; ++bx) {
      const uint32_t offset = BlockOffset(s, s.offset_x + bx, s.offset_y + by);
      complete &= ReadBlock(s, offset, block);
      switch (r.decompress) {
        case format::TextureDecompress::kDXT1:
          DecodeColorBlock(block, /*punchthrough=*/true, texels);
          break;
        case format::TextureDecompress::kDXT2_3:
          DecodeColorBlock(block + 8, false, texels);
          ApplyExplicitAlpha(block, texels);
          break;
        case format::TextureDecompress::kDXT4_5:
          DecodeColorBlock(block + 8, false, texels);
          ApplyInterpolatedAlpha(block, texels);
          break;
        case format::TextureDecompress::kNone:
          break;
      }
      for (uint32_t ty = 0; ty < 4; ++ty) {
        const uint32_t y = by * 4 + ty;
        if (y >= r.height) {
          break;
        }
        uint8_t* row = out + uint64_t(y) * out_pitch;
        for (uint32_t tx = 0; tx < 4; ++tx) {
          const uint32_t x = bx * 4 + tx;
          if (x >= r.width) {
            break;
          }
          std::memcpy(row + x * 4, &texels[ty * 4 + tx], 4);
        }
      }
    }
  }
  return complete;
}

namespace {

bool Fallback(const Request& r, uint8_t* out, uint32_t out_pitch) {
  g_fallback_decodes.fetch_add(1, std::memory_order_relaxed);
  return DecodeReference(r, out, out_pitch);
}

}  // namespace

bool Decode(const Request& r, uint8_t* out, uint32_t out_pitch) {
  const Source& s = r.source;
  const uint32_t bpb = s.bytes_per_block;
  if (r.width_blocks == 0 || r.height_blocks == 0 || bpb == 0) {
    return Fallback(r, out, out_pitch);
  }
  if (r.decompress == format::TextureDecompress::kNone) {
    // A load other than the copy reads the first bytes of a block as a 16 or 32 bit value: the
    // block size has to be the value's (the reference does what it does with any other).
    if ((r.load == format::TextureLoad::kR5G5B5A1ToB5G5R5A1 && bpb != 2) ||
        ((r.load == format::TextureLoad::kDepthUnorm24 ||
          r.load == format::TextureLoad::kDepthFloat20e4) &&
         bpb != 4)) {
      return Fallback(r, out, out_pitch);
    }
    if (!CopyBlocks(s, r.width_blocks, r.height_blocks, out, out_pitch)) {
      return Fallback(r, out, out_pitch);
    }
    ConvertLoad(r, out, out_pitch);
    g_fast_decodes.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  // Decompression: when the source is already linear and unswapped, decode directly from guest
  // memory (skipping the intermediate `raw` copy); otherwise untile/unswap into `raw` first.
  const bool dxt1 = r.decompress == format::TextureDecompress::kDXT1;
  if ((dxt1 && bpb != 8) || (!dxt1 && bpb != 16)) {
    return Fallback(r, out, out_pitch);
  }
  const uint8_t* src_base = nullptr;
  uint32_t src_pitch = 0;
  if (!s.tiled && ModeOf(s.endian) == kSwapNone) {
    if (s.data == nullptr || s.row_pitch_bytes % bpb != 0) {
      return Fallback(r, out, out_pitch);
    }
    const uint64_t end = uint64_t(s.offset_y + r.height_blocks - 1) * s.row_pitch_bytes +
                         uint64_t(s.offset_x + r.width_blocks) * bpb;
    if (AlignUp64(end, SwapUnit(s.endian)) > s.readable) {
      return Fallback(r, out, out_pitch);
    }
    src_base = s.data + uint64_t(s.offset_y) * s.row_pitch_bytes + uint64_t(s.offset_x) * bpb;
    src_pitch = s.row_pitch_bytes;
  } else {
    thread_local std::vector<uint8_t> raw;
    src_pitch = r.width_blocks * bpb;
    raw.resize(size_t(src_pitch) * r.height_blocks);
    if (!CopyBlocks(s, r.width_blocks, r.height_blocks, raw.data(), src_pitch)) {
      return Fallback(r, out, out_pitch);
    }
    src_base = raw.data();
  }
  const bool simd = g_simd.load(std::memory_order_relaxed);
  switch (r.decompress) {
    case format::TextureDecompress::kDXT1:
      DecodeDxtImage<format::TextureDecompress::kDXT1>(
          src_base, src_pitch, r.width_blocks, r.height_blocks, r.width, r.height, out, out_pitch,
          simd);
      break;
    case format::TextureDecompress::kDXT2_3:
      DecodeDxtImage<format::TextureDecompress::kDXT2_3>(
          src_base, src_pitch, r.width_blocks, r.height_blocks, r.width, r.height, out, out_pitch,
          simd);
      break;
    case format::TextureDecompress::kDXT4_5:
      DecodeDxtImage<format::TextureDecompress::kDXT4_5>(
          src_base, src_pitch, r.width_blocks, r.height_blocks, r.width, r.height, out, out_pitch,
          simd);
      break;
    case format::TextureDecompress::kNone:
      break;
  }
  g_fast_decodes.fetch_add(1, std::memory_order_relaxed);
  return true;
}

namespace {

// True when the rows (HostRowBytes each, out_pitch apart; the padding is not looked at) differ.
bool RowsDiffer(const Request& r, const uint8_t* a, const uint8_t* b, uint32_t out_pitch,
                uint64_t* first_byte) {
  const uint32_t row_bytes = HostRowBytes(r);
  const uint32_t rows = HostRows(r);
  for (uint32_t y = 0; y < rows; ++y) {
    const uint8_t* ra = a + uint64_t(y) * out_pitch;
    const uint8_t* rb = b + uint64_t(y) * out_pitch;
    if (std::memcmp(ra, rb, row_bytes) != 0) {
      if (first_byte) {
        uint32_t x = 0;
        while (ra[x] == rb[x]) {
          ++x;
        }
        *first_byte = uint64_t(y) * out_pitch + x;
      }
      return true;
    }
  }
  return false;
}

}  // namespace

bool DecodeVerified(const Request& r, uint8_t* out, uint32_t out_pitch, bool* mismatch) {
  const bool complete = Decode(r, out, out_pitch);
  thread_local std::vector<uint8_t> reference;
  reference.assign(size_t(out_pitch) * HostRows(r), 0);
  const bool reference_complete = DecodeReference(r, reference.data(), out_pitch);
  if (mismatch) {
    *mismatch = complete != reference_complete || RowsDiffer(r, out, reference.data(), out_pitch, nullptr);
  }
  return complete;
}

SelfTestResult SelfTest(uint32_t case_count) {
  SelfTestResult result;
  uint64_t rng = 0x243F6A8885A308D3ull;
  const auto next = [&rng]() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  const auto pick = [&next](uint32_t n) { return uint32_t(next() % n); };
  static constexpr uint32_t kBlockSizes[] = {1, 2, 4, 8, 16};
  static constexpr uint32_t kExtents[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 64, 65, 100};
  static constexpr uint32_t kOffsets[] = {1, 2, 3, 5, 8, 16, 31};
  std::vector<uint8_t> guest, fast, slow;
  const bool simd_was = g_simd.load();
  const uint64_t fast_before = g_fast_decodes.load();
  const uint64_t fallback_before = g_fallback_decodes.load();
  result.tables_ok = Tables().ok;
  for (uint32_t c = 0; c < case_count; ++c) {
    Request r;
    Source& s = r.source;
    s.bytes_per_block = kBlockSizes[pick(5)];
    s.endian = pick(4);
    s.tiled = pick(3) != 0;
    if (pick(4) == 0) {  // a level inside a packed tail
      s.offset_x = kOffsets[pick(7)];
      s.offset_y = kOffsets[pick(7)];
    }
    r.width_blocks = kExtents[pick(18)];
    r.height_blocks = kExtents[pick(18)];
    r.width = r.width_blocks;
    r.height = r.height_blocks;
    if (s.bytes_per_block == 2 && pick(3) == 0) {
      r.load = format::TextureLoad::kR5G5B5A1ToB5G5R5A1;
    } else if (s.bytes_per_block == 4 && pick(3) == 0) {
      r.load = pick(2) ? format::TextureLoad::kDepthUnorm24 : format::TextureLoad::kDepthFloat20e4;
    } else if ((s.bytes_per_block == 8 || s.bytes_per_block == 16) && pick(2) == 0) {
      r.decompress = s.bytes_per_block == 8
                         ? format::TextureDecompress::kDXT1
                         : (pick(2) ? format::TextureDecompress::kDXT2_3
                                    : format::TextureDecompress::kDXT4_5);
      r.width = r.width_blocks * 4 - pick(4);  // cut at the level's edge
      r.height = r.height_blocks * 4 - pick(4);
    }
    uint32_t pitch_blocks;
    if (s.tiled) {
      pitch_blocks = uint32_t(AlignUp64(s.offset_x + r.width_blocks, 32)) + (pick(4) == 0 ? 32 : 0);
      if (pick(8) == 0) {
        pitch_blocks += 5;  // GetTiledOffset2D aligns it
      }
    } else {
      pitch_blocks = s.offset_x + r.width_blocks + pick(8);
    }
    s.row_pitch_bytes = pitch_blocks * s.bytes_per_block;
    const uint64_t reach = Reach(s, r.width_blocks, r.height_blocks);
    // 0: all of it readable, with room behind; 1: exactly the reach; 2: short of it (zero fill).
    const uint32_t variant = pick(4) == 0 ? 1 + pick(2) : 0;
    const uint64_t size = variant == 0 ? reach + 0x4000 + 64 : reach;
    guest.resize(size_t(size));
    for (uint64_t i = 0; i + 8 <= size; i += 8) {
      const uint64_t v = next();
      std::memcpy(guest.data() + i, &v, 8);
    }
    for (uint64_t i = size & ~7ull; i < size; ++i) {
      guest[size_t(i)] = uint8_t(next());
    }
    s.data = guest.data();
    s.readable = variant == 2 ? (reach > 20 ? reach - 1 - pick(16) : reach / 2) : size;
    const uint32_t row_bytes = HostRowBytes(r);
    const uint32_t rows = HostRows(r);
    const uint32_t out_pitch = pick(2) ? uint32_t(AlignUp64(row_bytes, 256)) : row_bytes;
    const size_t out_size = size_t(out_pitch) * rows;
    slow.assign(out_size, 0xCD);
    const bool slow_complete = DecodeReference(r, slow.data(), out_pitch);
    for (uint32_t pass = 0; pass < 2; ++pass) {
      g_simd.store(pass == 0, std::memory_order_relaxed);
      fast.assign(out_size, 0xCD);
      const bool fast_complete = Decode(r, fast.data(), out_pitch);
      uint64_t at = 0;
      const bool differ = fast_complete != slow_complete || std::memcmp(fast.data(), slow.data(), out_size) != 0;
      if (differ) {
        ++result.mismatches;
        if (result.first.empty()) {
          for (at = 0; at < out_size && fast[size_t(at)] == slow[size_t(at)]; ++at) {
          }
          result.first = std::format(
              "bpb {} endian {} {} offset {},{} size {}x{} blocks pitch {} load {} decompress {} "
              "readable {}/{} ({}) {} out pitch {}: complete {} vs {}, first byte {}",
              s.bytes_per_block, s.endian, s.tiled ? "tiled" : "linear", s.offset_x, s.offset_y,
              r.width_blocks, r.height_blocks, pitch_blocks, uint32_t(r.load),
              uint32_t(r.decompress), s.readable, reach, variant, pass == 0 ? "simd" : "scalar",
              out_pitch, fast_complete, slow_complete, at);
        }
      }
      ++result.runs;
    }
  }
  g_simd.store(simd_was, std::memory_order_relaxed);
  result.cases = case_count;
  result.fast = uint32_t(g_fast_decodes.load() - fast_before);
  result.fallback = uint32_t(g_fallback_decodes.load() - fallback_before);
  return result;
}

}  // namespace mcla::gpu::texture_decode
