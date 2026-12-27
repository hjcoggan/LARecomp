// Differential test: Blood vehicle_sort_rules vs vehicle_sort_rules.h.
// With LARECOMP_BLOOD the la_vsort_* calls come from the generated header;
// otherwise the header itself is the implementation under test and the
// independent oracles below are checked against it. Exit 0 = passed.
#ifdef LARECOMP_BLOOD
#include "la_blood.h"
#pragma push_macro("LARECOMP_BLOOD")
#undef LARECOMP_BLOOD
#include "vehicle_sort_rules.h"
#pragma pop_macro("LARECOMP_BLOOD")
#else
#include "vehicle_sort_rules.h"
#endif

#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace vs = vehicle_sort;

namespace {

int g_failed = 0;
int g_checked = 0;

void Check(bool ok, const char* what) {
    ++g_checked;
    if (!ok) {
        ++g_failed;
        std::printf("FAILED: %s\n", what);
    }
}

// Independent oracles (mirror the header, but written separately).
int32_t ExpectedModeFromValue(int32_t v) { return v > 0 && v < 7 ? v : 0; }

// Euclidean modulo: Next is only defined by the header for valid modes
// 0..6; out-of-range inputs are extended to 0..6 here (documented in
// vehicle_sort_rules.blood) instead of C++'s negative truncated %.
int32_t ExpectedNext(int32_t mode) {
    int64_t r = (static_cast<int64_t>(mode) + 1) % 7;
    if (r < 0) r += 7;
    return static_cast<int32_t>(r);
}

float ExpectedRating(float r) { return r == r ? r : 0.0f; }

int ExpectedCompareNames(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const int ca = std::toupper(static_cast<unsigned char>(a[i]));
        const int cb = std::toupper(static_cast<unsigned char>(b[i]));
        if (ca != cb) return ca < cb ? -1 : 1;
    }
    return a.size() == b.size() ? 0 : a.size() < b.size() ? -1 : 1;
}

uint32_t ExpectedSlotOfRow(const std::vector<uint32_t>& order, uint32_t row) {
    return row < order.size() ? order[row] : row;
}

uint32_t ExpectedRowOfSlot(const std::vector<uint32_t>& order, uint32_t slot) {
    for (uint32_t row = 0; row < order.size(); ++row)
        if (order[row] == slot) return row;
    return slot;
}

bool CheckModeFromValue(int32_t v) {
#ifdef LARECOMP_BLOOD
    const int32_t got = la_vsort_mode_from_value(v);
#else
    const int32_t got = static_cast<int32_t>(vs::ModeFromValue(v));
#endif
    const bool ok = got == ExpectedModeFromValue(v) &&
                    got == static_cast<int32_t>(vs::ModeFromValue(v));
    if (!ok) std::fprintf(stderr, "mode_from_value(%d) got=%d expected=%d\n", v, got,
                          ExpectedModeFromValue(v));
    return ok;
}

bool CheckNext(int32_t mode) {
#ifdef LARECOMP_BLOOD
    const int32_t got = la_vsort_next_mode(mode);
#else
    const int32_t got = ExpectedNext(mode);
#endif
    bool ok = got == ExpectedNext(mode);
    if (mode >= 0 && mode < 7)  // header Next is only defined for valid modes
        ok = ok && got == static_cast<int32_t>(vs::Next(vs::Mode(mode)));
    if (!ok) std::fprintf(stderr, "next_mode(%d) got=%d expected=%d\n", mode, got, ExpectedNext(mode));
    return ok;
}

bool CheckRating(float r) {
#ifdef LARECOMP_BLOOD
    const float got = la_vsort_rating(r);
#else
    const float got = vs::Rating(r);
#endif
    const bool ok = std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(ExpectedRating(r)) &&
                    std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(vs::Rating(r));
    if (!ok)
        std::fprintf(stderr, "rating bits=%08x got=%08x expected=%08x\n",
                     std::bit_cast<uint32_t>(r), std::bit_cast<uint32_t>(got),
                     std::bit_cast<uint32_t>(ExpectedRating(r)));
    return ok;
}

bool CheckCompareNames(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
#ifdef LARECOMP_BLOOD
    const int32_t got = la_vsort_compare_names(a.data(), a.size(), b.data(), b.size());
#else
    const int32_t got = vs::CompareNames(std::string(a.begin(), a.end()),
                                         std::string(b.begin(), b.end()));
#endif
    const int32_t expected = ExpectedCompareNames(a, b);
    const int32_t header = vs::CompareNames(std::string(a.begin(), a.end()),
                                            std::string(b.begin(), b.end()));
    const bool ok = got == expected && got == header;
    if (!ok)
        std::fprintf(stderr, "compare_names a_len=%zu b_len=%zu got=%d expected=%d header=%d\n",
                     a.size(), b.size(), got, expected, header);
    return ok;
}

bool CheckSlotOfRow(const std::vector<uint32_t>& order, uint32_t row) {
#ifdef LARECOMP_BLOOD
    const uint32_t got = la_vsort_slot_of_row(order.data(), order.size(), row);
#else
    const uint32_t got = vs::SlotOfRow(order, row);
#endif
    const bool ok = got == ExpectedSlotOfRow(order, row) && got == vs::SlotOfRow(order, row);
    if (!ok) std::fprintf(stderr, "slot_of_row len=%zu row=%u got=%u expected=%u\n",
                          order.size(), row, got, ExpectedSlotOfRow(order, row));
    return ok;
}

bool CheckRowOfSlot(const std::vector<uint32_t>& order, uint32_t slot) {
#ifdef LARECOMP_BLOOD
    const uint32_t got = la_vsort_row_of_slot(order.data(), order.size(), slot);
#else
    const uint32_t got = vs::RowOfSlot(order, slot);
#endif
    const bool ok = got == ExpectedRowOfSlot(order, slot) && got == vs::RowOfSlot(order, slot);
    if (!ok) std::fprintf(stderr, "row_of_slot len=%zu slot=%u got=%u expected=%u\n",
                          order.size(), slot, got, ExpectedRowOfSlot(order, slot));
    return ok;
}

std::vector<uint8_t> Bytes(const char* s) {
    return std::vector<uint8_t>(s, s + std::string(s).size());
}

}  // namespace

int main() {
    using Limits = std::numeric_limits<float>;

    // Modes: valid, boundary, out-of-range and extremes.
    for (int32_t v : {-100, -8, -2, -1, 0, 1, 2, 5, 6, 7, 8, 99, 100,
                       INT32_MIN, INT32_MAX}) {
        Check(CheckModeFromValue(v), "mode_from_value edge");
        Check(CheckNext(v), "next_mode edge");
    }

    // Ratings: NaN, -0, infinities, denormals, extremes.
    const float ratings[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f,
                            Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN(),
                            Limits::denorm_min(), -Limits::denorm_min(), Limits::min(),
                            Limits::max(), -Limits::max(), 3.4028235e38f};
    for (float r : ratings) Check(CheckRating(r), "rating edge");

    // Names: empty, equal, prefix, mixed case, digits, high bytes.
    const std::vector<std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> pairs = {
        {{}, {}}, {{}, Bytes("a")}, {Bytes("a"), {}},
        {Bytes("abc"), Bytes("abc")}, {Bytes("abc"), Bytes("ABC")},
        {Bytes("AbC"), Bytes("aBc")}, {Bytes("ab"), Bytes("abc")},
        {Bytes("abc"), Bytes("ab")}, {Bytes("abc"), Bytes("abd")},
        {Bytes("abd"), Bytes("abc")}, {Bytes("z"), Bytes("Z")},
        {Bytes("95 RX7"), Bytes("2008 R8")}, {Bytes("07 db9"), Bytes("07 DB9")},
        {{0xff}, {0x80}}, {{0x80}, {0xff}}, {{0x00}, {0x01}}, {{0x00}, {0x00}},
        {Bytes("a"), {0xff}}, {{0xff}, Bytes("a")},
    };
    for (const auto& p : pairs) Check(CheckCompareNames(p.first, p.second), "compare_names edge");

    // Orders: empty, identity, reversed, duplicates, out-of-range indices.
    const std::vector<std::vector<uint32_t>> orders = {
        {}, {0}, {0, 1, 2, 3}, {3, 2, 1, 0}, {1, 1, 2}, {5, 0, 5}, {0xffffffffu, 0},
    };
    for (const auto& order : orders) {
        for (uint32_t idx : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 99u, 0xffffffffu}) {
            Check(CheckSlotOfRow(order, idx), "slot_of_row edge");
            Check(CheckRowOfSlot(order, idx), "row_of_slot edge");
        }
    }

    // Randomized: 50,000 trials covering every function.
    std::mt19937_64 rng(0x5649534f);
    const uint8_t alphabet[] = {'a', 'A', 'b', 'B', 'z', 'Z', '0', '9', ' ', '-', 0x80, 0xff, 0x00};
    const float special[] = {0.0f, -0.0f, 1.0f, -1.0f, Limits::infinity(), -Limits::infinity(),
                            Limits::quiet_NaN(), Limits::denorm_min(), Limits::max()};
    for (int i = 0; i < 50000; ++i) {
        const int32_t mode = static_cast<int32_t>(rng() % 21) - 10;
        const float r = (i % 3 == 0) ? special[rng() % 9] : std::bit_cast<float>(uint32_t(rng()));
        const size_t la = rng() % 9, lb = rng() % 9;
        std::vector<uint8_t> a(la), b(lb);
        for (auto& c : a) c = alphabet[rng() % 13];
        for (auto& c : b) c = alphabet[rng() % 13];
        const size_t len = rng() % 9;
        std::vector<uint32_t> order(len);
        for (auto& v : order) v = uint32_t(rng() % 10);
        const uint32_t idx = uint32_t(rng() % 11);
        if (!CheckModeFromValue(mode) || !CheckNext(mode) || !CheckRating(r) ||
            !CheckCompareNames(a, b) || !CheckSlotOfRow(order, idx) || !CheckRowOfSlot(order, idx)) {
            std::fprintf(stderr, "random case=%d\n", i);
            return 1;
        }
    }

    std::printf("vehicle_sort: %d checks, %d failed (50000 randomized trials)\n", g_checked, g_failed);
    return g_failed ? 1 : 0;
}
