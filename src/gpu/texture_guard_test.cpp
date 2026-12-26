// Place the last readable byte immediately before a guard page, including when
// an 8-byte untile run or a partial endian swap unit ends the level.
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <vector>

#include "texture_decode.h"

namespace {
using namespace mcla::gpu::texture_decode;
using mcla::gpu::format::TextureDecompress;
using mcla::gpu::format::TextureLoad;

bool Check(Request r) {
  auto& s = r.source;
  const size_t end = Reach(s, r.width_blocks, r.height_blocks);
  const size_t page = sysconf(_SC_PAGESIZE);
  const size_t size = (end + page - 1) / page * page;
  auto* mem = static_cast<uint8_t*>(
      mmap(nullptr, size + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (mem == MAP_FAILED || mprotect(mem + size, page, PROT_NONE)) {
    std::perror("guard page");
    return false;
  }
  for (size_t i = 0; i < size; ++i) mem[i] = uint8_t(i * 13 ^ (i >> 8));
  const uint32_t pitch = HostRowBytes(r) + 12;
  bool ok = true;
  for (size_t readable : {end, end - 1}) {
    s.data = mem + size - readable;
    s.readable = readable;
    std::vector<uint8_t> expected(pitch * HostRows(r), 0xcd);
    auto actual = expected;
    const bool complete = DecodeReference(r, expected.data(), pitch);
    if (complete != (readable == end) || Decode(r, actual.data(), pitch) != complete ||
        actual != expected) {
      std::fprintf(stderr, "Mismatch at %u,%u %ux%u bpb=%u endian=%u readable=%zu/%zu\n",
                   s.offset_x, s.offset_y, r.width_blocks, r.height_blocks, s.bytes_per_block,
                   s.endian, readable, end);
      ok = false;
    }
  }
  munmap(mem, size + page);
  return ok;
}
}  // namespace

int main() {
  struct Rect {
    uint32_t x, y, w, h, pitch;
  };
  constexpr Rect cases[] = {
      {0, 0, 8, 1, 32},   {3, 5, 1, 1, 32},      {7, 7, 9, 2, 32},
      {0, 0, 32, 16, 32}, {31, 31, 34, 35, 97},  {5, 3, 63, 29, 96},
      {0, 0, 32, 32, 32}, {8184, 0, 8, 1, 8192}, {0, 0, 17, 3, 8193}};  // unsupported Blood pitch
  for (auto [x, y, w, h, pitch] : cases) {
    for (uint32_t b : {1, 2, 4, 8, 16}) {
      for (uint32_t endian = 0; endian < 4; ++endian) {
        Request r;
        r.source = {nullptr, 0, pitch * b, b, x, y, true, endian};
        r.width = r.width_blocks = w;
        r.height = r.height_blocks = h;
        if (!Check(r)) return 1;
        if (b == 2) {
          r.load = TextureLoad::kR5G5B5A1ToB5G5R5A1;
          if (!Check(r)) return 1;
        }
        if (b == 4) {
          r.load = TextureLoad::kDepthUnorm24;
          if (!Check(r)) return 1;
          r.load = TextureLoad::kDepthFloat20e4;
          if (!Check(r)) return 1;
        }
        if (b >= 8) {
          r.width = w * 4 - 1;
          r.height = h * 4 - 2;
          r.decompress = b == 8 ? TextureDecompress::kDXT1 : TextureDecompress::kDXT2_3;
          if (!Check(r)) return 1;
          if (b == 16) {
            r.decompress = TextureDecompress::kDXT4_5;
            if (!Check(r)) return 1;
          }
        }
      }
    }
  }
  const auto result = SelfTest(4000);
  std::printf("%u runs, %u fast, %u fallback, %u mismatches %s\n", result.runs, result.fast,
              result.fallback, result.mismatches, result.first.c_str());
  return !result.tables_ok || result.mismatches != 0;
}
