#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace mc::modloader {

inline constexpr std::uintmax_t kMaxRawFileSize = 0x3FFFFFFFull;

// Empty resources are invalid, so an empty result always means failure.
inline std::vector<std::uint8_t> ReadModResource(const std::filesystem::path& path,
                                                 std::uintmax_t size) {
    if (size == 0 || size > kMaxRawFileSize) return {};

    // The source may have changed since the header probe. Check the open file
    // before allocating, then reject short reads and any trailing bytes.
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(size)) return {};
    if (!input.seekg(0)) return {};

    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size)))
        return {};
    if (input.peek() != std::char_traits<char>::eof() || input.bad()) return {};
    return bytes;
}

}  // namespace mc::modloader
