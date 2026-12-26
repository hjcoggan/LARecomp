#include <la_blood.h>
#include <rex/xenos/texture.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string_view>

namespace {

constexpr uint32_t kLimit = 8192;

struct ReachCase {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
  uint32_t pitch;
  uint32_t log_bytes = 0;
  uint32_t endian = 0;
};

uint32_t ReadUnit(const ReachCase& c) {
  // None, 8-in-16, 8-in-32, and 16-in-32, respectively.
  constexpr uint32_t kSwapBytes[] = {1, 2, 4, 4};
  return std::max(1u << c.log_bytes, kSwapBytes[c.endian]);
}

uint64_t ScanReach(const ReachCase& c) {
  const uint64_t unit = ReadUnit(c);
  uint64_t reach = 0;
  for (uint32_t y = c.y; y < c.y + c.height; ++y) {
    for (uint32_t x = c.x; x < c.x + c.width; ++x) {
      const uint64_t offset = static_cast<uint32_t>(
          rex::xenos::GetTiledOffset2D(int32_t(x), int32_t(y), c.pitch, c.log_bytes));
      reach = std::max(reach, (offset & ~(unit - 1)) + unit);
    }
  }
  return reach;
}

uint64_t BloodReach(const ReachCase& c) {
  return la_tiled_reach(c.x, c.y, c.width, c.height, c.pitch, c.log_bytes, ReadUnit(c));
}

bool Check(const ReachCase& c) {
  const uint64_t expected = ScanReach(c);
  const uint64_t actual = BloodReach(c);
  if (expected == actual) {
    return true;
  }

  std::fprintf(stderr,
               "Reach mismatch at (%u, %u), %ux%u, pitch %u, %u bytes per block, endian %u: "
               "scan=%" PRIu64 ", Blood=%" PRIu64 "\n",
               c.x, c.y, c.width, c.height, c.pitch, 1u << c.log_bytes, c.endian, expected,
               actual);
  return false;
}

bool RunChecks() {
  constexpr ReachCase kEdges[] = {
      {0, 0, 0, 1, 1},
      {0, 0, 1, 0, 1},
      {8192, 8192, 0, 0, 8192},
      {0, 0, 1, 1, 1},
      {1, 0, 1, 1, 32},
      {7, 7, 2, 2, 32},
      {15, 15, 2, 2, 32},
      {31, 31, 2, 2, 33},
      {32, 32, 32, 32, 64},
      {1, 1, 31, 31, 32},
      {1, 1, 30, 30, 31},
      {17, 21, 90, 95, 1},
      {17, 21, 90, 95, 32},
      {17, 21, 90, 95, 33},
      {0, 0, 128, 128, 128},
      {0, 0, 129, 129, 129},
      {13, 29, 78, 113, 8191},
      {8191, 8191, 1, 1, 8192},
      {8159, 8159, 33, 33, 8191},
      {8159, 8159, 33, 33, 1},
      {0, 8191, 8192, 1, 8192},
      {8191, 0, 1, 8192, 8192},
  };
  for (uint32_t log_bytes = 0; log_bytes <= 4; ++log_bytes) {
    for (uint32_t endian = 0; endian < 4; ++endian) {
      for (ReachCase c : kEdges) {
        c.log_bytes = log_bytes;
        c.endian = endian;
        if (!Check(c)) {
          return false;
        }
      }
    }
  }

  std::mt19937 random(0x2d5eedu);
  const auto below = [&random](uint32_t limit) { return uint32_t(random() % limit); };
  for (uint32_t i = 0; i < 4096; ++i) {
    const uint32_t x = below(kLimit);
    const uint32_t y = below(kLimit);
    const uint32_t width = 1 + below(std::min(96u, kLimit - x));
    const uint32_t height = 1 + below(std::min(96u, kLimit - y));
    const uint32_t end_x = x + width;
    const uint32_t pitch = i % 2 == 0 ? end_x + below(kLimit + 1 - end_x) : 1 + below(kLimit);
    if (!Check({x, y, width, height, pitch, below(5), below(4)})) {
      return false;
    }
  }
  return true;
}

struct Timing {
  double ns_per_call;
  uint64_t checksum;
};

Timing Measure(const std::array<ReachCase, 16>& cases, uint32_t passes,
               uint64_t (*reach)(const ReachCase&)) {
  const auto start = std::chrono::steady_clock::now();
  uint64_t sum = 0;
  for (uint32_t pass = 0; pass < passes; ++pass) {
    for (const ReachCase& c : cases) {
      sum += reach(c);
    }
  }
  const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
  return {elapsed.count() / (passes * cases.size()), sum};
}

bool RunBenchmarks() {
  constexpr uint32_t kBloodPasses = 256;
  for (const uint32_t size : {4u, 8u, 16u, 32u, 64u, 256u, 1024u}) {
    std::array<ReachCase, 16> cases;
    for (uint32_t i = 0; i < cases.size(); ++i) {
      cases[i] = {i, 31 - i, size, size, size + 16 + i, i % 5, i % 4};
    }
    const uint32_t scan_passes = std::max(1u, 65536u / (size * size));
    const Timing scan = Measure(cases, scan_passes, ScanReach);
    const Timing blood = Measure(cases, kBloodPasses, BloodReach);
    if (scan.checksum * kBloodPasses != blood.checksum * scan_passes) {
      std::fprintf(stderr, "Benchmark reach checksums differ for %ux%u blocks\n", size, size);
      return false;
    }
    std::printf("%ux%u blocks: scan %.1f ns, Blood %.1f ns per call (%.1fx), checksum=%" PRIu64
                "\n",
                size, size, scan.ns_per_call, blood.ns_per_call,
                scan.ns_per_call / blood.ns_per_call, scan.checksum);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
  if (argc != 1 && !bench) {
    std::fprintf(stderr, "Usage: %s [--bench]\n", argv[0]);
    return 2;
  }
  if (!RunChecks()) {
    return 1;
  }
  std::puts("Tiled reach matches the Xenos full scan");
  return bench && !RunBenchmarks() ? 1 : 0;
}
