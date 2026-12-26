#include "aes256.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#ifndef HWCAP_AES
#define HWCAP_AES (1UL << 3)
#endif
#endif
#if defined(__clang__)
#define MC_AES256_TARGET_AES __attribute__((target("crypto")))
#elif defined(__GNUC__)
#define MC_AES256_TARGET_AES __attribute__((target("+crypto")))
#else
#define MC_AES256_TARGET_AES
#endif
#endif

namespace mc::modloader {

const uint8_t kRpfKey[32] = {
    0xAF, 0x7C, 0xD2, 0xE9, 0xFA, 0xAA, 0x45, 0xFD, 0x97, 0x28, 0xAC,
    0x24, 0x7D, 0xD0, 0xCE, 0x5E, 0xD6, 0xE4, 0xA1, 0x82, 0xFF, 0xE2,
    0x41, 0xDB, 0x8F, 0xF0, 0x70, 0x3B, 0x62, 0x9C, 0x47, 0x85,
};

namespace {

constexpr uint8_t kSbox[256] = {
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
};

constexpr uint8_t XTime(uint8_t x) {
    return static_cast<uint8_t>((x << 1) ^ ((x & 0x80) ? 0x1B : 0x00));
}

constexpr uint8_t GfMul(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    while (b) {
        if (b & 1) r = static_cast<uint8_t>(r ^ a);
        a = XTime(a);
        b = static_cast<uint8_t>(b >> 1);
    }
    return r;
}

struct Tables {
    uint8_t isbox[256];
    // Te0[x] = { 02, 01, 01, 03 } * Sbox[x], MSB first; Te1..Te3 are rotations right by 8/16/24.
    uint32_t te0[256];
    uint32_t te1[256];
    uint32_t te2[256];
    uint32_t te3[256];
    // Td0[x] = { 0e, 09, 0d, 0b } * InvSbox[x], MSB first; Td1..Td3 are rotations right by 8/16/24.
    uint32_t td0[256];
    uint32_t td1[256];
    uint32_t td2[256];
    uint32_t td3[256];
};

constexpr uint32_t RorConst(uint32_t v, int n) {
    return (v >> n) | (v << (32 - n));
}

constexpr Tables MakeTables() {
    Tables t{};
    for (int i = 0; i < 256; ++i) {
        t.isbox[kSbox[i]] = static_cast<uint8_t>(i);
    }
    for (int i = 0; i < 256; ++i) {
        const uint8_t s = kSbox[i];
        const uint32_t e = (uint32_t(XTime(s)) << 24) | (uint32_t(s) << 16) |
                           (uint32_t(s) << 8) | uint32_t(XTime(s) ^ s);
        t.te0[i] = e;
        t.te1[i] = RorConst(e, 8);
        t.te2[i] = RorConst(e, 16);
        t.te3[i] = RorConst(e, 24);
        const uint8_t si = t.isbox[i];
        const uint32_t d = (uint32_t(GfMul(si, 0x0E)) << 24) | (uint32_t(GfMul(si, 0x09)) << 16) |
                           (uint32_t(GfMul(si, 0x0D)) << 8) | uint32_t(GfMul(si, 0x0B));
        t.td0[i] = d;
        t.td1[i] = RorConst(d, 8);
        t.td2[i] = RorConst(d, 16);
        t.td3[i] = RorConst(d, 24);
    }
    return t;
}

constexpr Tables kTables = MakeTables();
static_assert(kTables.isbox[0x00] == 0x52 && kTables.isbox[0x63] == 0x00 && kTables.isbox[0x16] == 0xFF);
static_assert(kTables.te0[0] == 0xC66363A5u && kTables.td0[0] == 0x51F4A750u && kTables.td0[255] == 0xD0B85742u);

inline uint32_t LoadBe32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline void StoreBe32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v >> 24);
    p[1] = static_cast<uint8_t>(v >> 16);
    p[2] = static_cast<uint8_t>(v >> 8);
    p[3] = static_cast<uint8_t>(v);
}

// AES-256: 14 rounds, 60-word expanded key (encryption order).
void ExpandKey(const uint8_t key[32], uint8_t round_keys[240]) {
    std::memcpy(round_keys, key, 32);

    uint8_t rcon = 1;
    for (int i = 8; i < 60; ++i) {
        uint8_t t[4];
        std::memcpy(t, round_keys + (i - 1) * 4, 4);

        if (i % 8 == 0) {
            const uint8_t tmp = t[0];
            t[0] = static_cast<uint8_t>(kSbox[t[1]] ^ rcon);
            t[1] = kSbox[t[2]];
            t[2] = kSbox[t[3]];
            t[3] = kSbox[tmp];
            rcon = XTime(rcon);
        } else if (i % 8 == 4) {
            for (int j = 0; j < 4; ++j) t[j] = kSbox[t[j]];
        }

        for (int j = 0; j < 4; ++j) {
            round_keys[i * 4 + j] = static_cast<uint8_t>(round_keys[(i - 8) * 4 + j] ^ t[j]);
        }
    }
}

void MakeDecryptSchedule(const uint8_t enc_keys[240], uint32_t drk[60]) {
    constexpr int kNr = 14;
    for (int i = 0; i <= kNr; ++i) {
        const uint8_t* src = enc_keys + (kNr - i) * 16;
        if (i == 0 || i == kNr) {
            for (int c = 0; c < 4; ++c) drk[4 * i + c] = LoadBe32(src + 4 * c);
            continue;
        }
        for (int c = 0; c < 4; ++c) {
            const uint8_t a0 = src[4 * c + 0];
            const uint8_t a1 = src[4 * c + 1];
            const uint8_t a2 = src[4 * c + 2];
            const uint8_t a3 = src[4 * c + 3];
            const uint8_t b0 = static_cast<uint8_t>(GfMul(a0, 14) ^ GfMul(a1, 11) ^ GfMul(a2, 13) ^ GfMul(a3, 9));
            const uint8_t b1 = static_cast<uint8_t>(GfMul(a0, 9) ^ GfMul(a1, 14) ^ GfMul(a2, 11) ^ GfMul(a3, 13));
            const uint8_t b2 = static_cast<uint8_t>(GfMul(a0, 13) ^ GfMul(a1, 9) ^ GfMul(a2, 14) ^ GfMul(a3, 11));
            const uint8_t b3 = static_cast<uint8_t>(GfMul(a0, 11) ^ GfMul(a1, 13) ^ GfMul(a2, 9) ^ GfMul(a3, 14));
            drk[4 * i + c] = (uint32_t(b0) << 24) | (uint32_t(b1) << 16) | (uint32_t(b2) << 8) | uint32_t(b3);
        }
    }
}

void EncryptPortableTTable(uint8_t* data, size_t blocks, const uint8_t round_keys[240], int rounds) {
    uint32_t rk[60];
    for (int i = 0; i < 60; ++i) rk[i] = LoadBe32(round_keys + 4 * i);
    const uint32_t* te0 = kTables.te0;
    const uint32_t* te1 = kTables.te1;
    const uint32_t* te2 = kTables.te2;
    const uint32_t* te3 = kTables.te3;
    const uint8_t* sb = kSbox;

    size_t b = 0;
    for (; b + 2 <= blocks; b += 2) {
        uint8_t* blk0 = data + b * 16;
        uint8_t* blk1 = blk0 + 16;
        uint32_t s0[2] = {LoadBe32(blk0), LoadBe32(blk1)};
        uint32_t s1[2] = {LoadBe32(blk0 + 4), LoadBe32(blk1 + 4)};
        uint32_t s2[2] = {LoadBe32(blk0 + 8), LoadBe32(blk1 + 8)};
        uint32_t s3[2] = {LoadBe32(blk0 + 12), LoadBe32(blk1 + 12)};

        for (int pass = 0; pass < rounds; ++pass) {
            uint32_t x0[2] = {s0[0] ^ rk[0], s0[1] ^ rk[0]};
            uint32_t x1[2] = {s1[0] ^ rk[1], s1[1] ^ rk[1]};
            uint32_t x2[2] = {s2[0] ^ rk[2], s2[1] ^ rk[2]};
            uint32_t x3[2] = {s3[0] ^ rk[3], s3[1] ^ rk[3]};
            for (int r = 1; r < 14; ++r) {
                const uint32_t* k = rk + 4 * r;
                for (int l = 0; l < 2; ++l) {
                    const uint32_t a0 = x0[l], a1 = x1[l], a2 = x2[l], a3 = x3[l];
                    x0[l] = te0[a0 >> 24] ^ te1[(a1 >> 16) & 0xFF] ^ te2[(a2 >> 8) & 0xFF] ^ te3[a3 & 0xFF] ^ k[0];
                    x1[l] = te0[a1 >> 24] ^ te1[(a2 >> 16) & 0xFF] ^ te2[(a3 >> 8) & 0xFF] ^ te3[a0 & 0xFF] ^ k[1];
                    x2[l] = te0[a2 >> 24] ^ te1[(a3 >> 16) & 0xFF] ^ te2[(a0 >> 8) & 0xFF] ^ te3[a1 & 0xFF] ^ k[2];
                    x3[l] = te0[a3 >> 24] ^ te1[(a0 >> 16) & 0xFF] ^ te2[(a1 >> 8) & 0xFF] ^ te3[a2 & 0xFF] ^ k[3];
                }
            }
            const uint32_t* k = rk + 56;
            for (int l = 0; l < 2; ++l) {
                s0[l] = (uint32_t(sb[x0[l] >> 24]) << 24) ^ (uint32_t(sb[(x1[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(sb[(x2[l] >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x3[l] & 0xFF]) ^ k[0];
                s1[l] = (uint32_t(sb[x1[l] >> 24]) << 24) ^ (uint32_t(sb[(x2[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(sb[(x3[l] >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x0[l] & 0xFF]) ^ k[1];
                s2[l] = (uint32_t(sb[x2[l] >> 24]) << 24) ^ (uint32_t(sb[(x3[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(sb[(x0[l] >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x1[l] & 0xFF]) ^ k[2];
                s3[l] = (uint32_t(sb[x3[l] >> 24]) << 24) ^ (uint32_t(sb[(x0[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(sb[(x1[l] >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x2[l] & 0xFF]) ^ k[3];
            }
        }

        StoreBe32(blk0, s0[0]);
        StoreBe32(blk0 + 4, s1[0]);
        StoreBe32(blk0 + 8, s2[0]);
        StoreBe32(blk0 + 12, s3[0]);
        StoreBe32(blk1, s0[1]);
        StoreBe32(blk1 + 4, s1[1]);
        StoreBe32(blk1 + 8, s2[1]);
        StoreBe32(blk1 + 12, s3[1]);
    }

    for (; b < blocks; ++b) {
        uint8_t* blk = data + b * 16;
        uint32_t s0 = LoadBe32(blk);
        uint32_t s1 = LoadBe32(blk + 4);
        uint32_t s2 = LoadBe32(blk + 8);
        uint32_t s3 = LoadBe32(blk + 12);

        for (int pass = 0; pass < rounds; ++pass) {
            uint32_t x0 = s0 ^ rk[0];
            uint32_t x1 = s1 ^ rk[1];
            uint32_t x2 = s2 ^ rk[2];
            uint32_t x3 = s3 ^ rk[3];
            for (int r = 1; r < 14; ++r) {
                const uint32_t* k = rk + 4 * r;
                const uint32_t t0 = te0[x0 >> 24] ^ te1[(x1 >> 16) & 0xFF] ^ te2[(x2 >> 8) & 0xFF] ^ te3[x3 & 0xFF] ^ k[0];
                const uint32_t t1 = te0[x1 >> 24] ^ te1[(x2 >> 16) & 0xFF] ^ te2[(x3 >> 8) & 0xFF] ^ te3[x0 & 0xFF] ^ k[1];
                const uint32_t t2 = te0[x2 >> 24] ^ te1[(x3 >> 16) & 0xFF] ^ te2[(x0 >> 8) & 0xFF] ^ te3[x1 & 0xFF] ^ k[2];
                const uint32_t t3 = te0[x3 >> 24] ^ te1[(x0 >> 16) & 0xFF] ^ te2[(x1 >> 8) & 0xFF] ^ te3[x2 & 0xFF] ^ k[3];
                x0 = t0;
                x1 = t1;
                x2 = t2;
                x3 = t3;
            }
            const uint32_t* k = rk + 56;
            s0 = (uint32_t(sb[x0 >> 24]) << 24) ^ (uint32_t(sb[(x1 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(sb[(x2 >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x3 & 0xFF]) ^ k[0];
            s1 = (uint32_t(sb[x1 >> 24]) << 24) ^ (uint32_t(sb[(x2 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(sb[(x3 >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x0 & 0xFF]) ^ k[1];
            s2 = (uint32_t(sb[x2 >> 24]) << 24) ^ (uint32_t(sb[(x3 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(sb[(x0 >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x1 & 0xFF]) ^ k[2];
            s3 = (uint32_t(sb[x3 >> 24]) << 24) ^ (uint32_t(sb[(x0 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(sb[(x1 >> 8) & 0xFF]) << 8) ^ uint32_t(sb[x2 & 0xFF]) ^ k[3];
        }

        StoreBe32(blk, s0);
        StoreBe32(blk + 4, s1);
        StoreBe32(blk + 8, s2);
        StoreBe32(blk + 12, s3);
    }
}

void DecryptPortableTTable(uint8_t* data, size_t blocks, const uint8_t round_keys[240], int rounds) {
    uint32_t rk[60];
    MakeDecryptSchedule(round_keys, rk);
    const uint32_t* td0 = kTables.td0;
    const uint32_t* td1 = kTables.td1;
    const uint32_t* td2 = kTables.td2;
    const uint32_t* td3 = kTables.td3;
    const uint8_t* si = kTables.isbox;

    size_t b = 0;
    for (; b + 2 <= blocks; b += 2) {
        uint8_t* blk0 = data + b * 16;
        uint8_t* blk1 = blk0 + 16;
        uint32_t s0[2] = {LoadBe32(blk0), LoadBe32(blk1)};
        uint32_t s1[2] = {LoadBe32(blk0 + 4), LoadBe32(blk1 + 4)};
        uint32_t s2[2] = {LoadBe32(blk0 + 8), LoadBe32(blk1 + 8)};
        uint32_t s3[2] = {LoadBe32(blk0 + 12), LoadBe32(blk1 + 12)};

        for (int pass = 0; pass < rounds; ++pass) {
            uint32_t x0[2] = {s0[0] ^ rk[0], s0[1] ^ rk[0]};
            uint32_t x1[2] = {s1[0] ^ rk[1], s1[1] ^ rk[1]};
            uint32_t x2[2] = {s2[0] ^ rk[2], s2[1] ^ rk[2]};
            uint32_t x3[2] = {s3[0] ^ rk[3], s3[1] ^ rk[3]};
            for (int r = 1; r < 14; ++r) {
                const uint32_t* k = rk + 4 * r;
                for (int l = 0; l < 2; ++l) {
                    const uint32_t a0 = x0[l], a1 = x1[l], a2 = x2[l], a3 = x3[l];
                    x0[l] = td0[a0 >> 24] ^ td1[(a3 >> 16) & 0xFF] ^ td2[(a2 >> 8) & 0xFF] ^ td3[a1 & 0xFF] ^ k[0];
                    x1[l] = td0[a1 >> 24] ^ td1[(a0 >> 16) & 0xFF] ^ td2[(a3 >> 8) & 0xFF] ^ td3[a2 & 0xFF] ^ k[1];
                    x2[l] = td0[a2 >> 24] ^ td1[(a1 >> 16) & 0xFF] ^ td2[(a0 >> 8) & 0xFF] ^ td3[a3 & 0xFF] ^ k[2];
                    x3[l] = td0[a3 >> 24] ^ td1[(a2 >> 16) & 0xFF] ^ td2[(a1 >> 8) & 0xFF] ^ td3[a0 & 0xFF] ^ k[3];
                }
            }
            const uint32_t* k = rk + 56;
            for (int l = 0; l < 2; ++l) {
                s0[l] = (uint32_t(si[x0[l] >> 24]) << 24) ^ (uint32_t(si[(x3[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(si[(x2[l] >> 8) & 0xFF]) << 8) ^ uint32_t(si[x1[l] & 0xFF]) ^ k[0];
                s1[l] = (uint32_t(si[x1[l] >> 24]) << 24) ^ (uint32_t(si[(x0[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(si[(x3[l] >> 8) & 0xFF]) << 8) ^ uint32_t(si[x2[l] & 0xFF]) ^ k[1];
                s2[l] = (uint32_t(si[x2[l] >> 24]) << 24) ^ (uint32_t(si[(x1[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(si[(x0[l] >> 8) & 0xFF]) << 8) ^ uint32_t(si[x3[l] & 0xFF]) ^ k[2];
                s3[l] = (uint32_t(si[x3[l] >> 24]) << 24) ^ (uint32_t(si[(x2[l] >> 16) & 0xFF]) << 16) ^
                        (uint32_t(si[(x1[l] >> 8) & 0xFF]) << 8) ^ uint32_t(si[x0[l] & 0xFF]) ^ k[3];
            }
        }

        StoreBe32(blk0, s0[0]);
        StoreBe32(blk0 + 4, s1[0]);
        StoreBe32(blk0 + 8, s2[0]);
        StoreBe32(blk0 + 12, s3[0]);
        StoreBe32(blk1, s0[1]);
        StoreBe32(blk1 + 4, s1[1]);
        StoreBe32(blk1 + 8, s2[1]);
        StoreBe32(blk1 + 12, s3[1]);
    }

    for (; b < blocks; ++b) {
        uint8_t* blk = data + b * 16;
        uint32_t s0 = LoadBe32(blk);
        uint32_t s1 = LoadBe32(blk + 4);
        uint32_t s2 = LoadBe32(blk + 8);
        uint32_t s3 = LoadBe32(blk + 12);

        for (int pass = 0; pass < rounds; ++pass) {
            uint32_t x0 = s0 ^ rk[0];
            uint32_t x1 = s1 ^ rk[1];
            uint32_t x2 = s2 ^ rk[2];
            uint32_t x3 = s3 ^ rk[3];
            for (int r = 1; r < 14; ++r) {
                const uint32_t* k = rk + 4 * r;
                const uint32_t t0 = td0[x0 >> 24] ^ td1[(x3 >> 16) & 0xFF] ^ td2[(x2 >> 8) & 0xFF] ^ td3[x1 & 0xFF] ^ k[0];
                const uint32_t t1 = td0[x1 >> 24] ^ td1[(x0 >> 16) & 0xFF] ^ td2[(x3 >> 8) & 0xFF] ^ td3[x2 & 0xFF] ^ k[1];
                const uint32_t t2 = td0[x2 >> 24] ^ td1[(x1 >> 16) & 0xFF] ^ td2[(x0 >> 8) & 0xFF] ^ td3[x3 & 0xFF] ^ k[2];
                const uint32_t t3 = td0[x3 >> 24] ^ td1[(x2 >> 16) & 0xFF] ^ td2[(x1 >> 8) & 0xFF] ^ td3[x0 & 0xFF] ^ k[3];
                x0 = t0;
                x1 = t1;
                x2 = t2;
                x3 = t3;
            }
            const uint32_t* k = rk + 56;
            s0 = (uint32_t(si[x0 >> 24]) << 24) ^ (uint32_t(si[(x3 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(si[(x2 >> 8) & 0xFF]) << 8) ^ uint32_t(si[x1 & 0xFF]) ^ k[0];
            s1 = (uint32_t(si[x1 >> 24]) << 24) ^ (uint32_t(si[(x0 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(si[(x3 >> 8) & 0xFF]) << 8) ^ uint32_t(si[x2 & 0xFF]) ^ k[1];
            s2 = (uint32_t(si[x2 >> 24]) << 24) ^ (uint32_t(si[(x1 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(si[(x0 >> 8) & 0xFF]) << 8) ^ uint32_t(si[x3 & 0xFF]) ^ k[2];
            s3 = (uint32_t(si[x3 >> 24]) << 24) ^ (uint32_t(si[(x2 >> 16) & 0xFF]) << 16) ^
                 (uint32_t(si[(x1 >> 8) & 0xFF]) << 8) ^ uint32_t(si[x0 & 0xFF]) ^ k[3];
        }

        StoreBe32(blk, s0);
        StoreBe32(blk + 4, s1);
        StoreBe32(blk + 8, s2);
        StoreBe32(blk + 12, s3);
    }
}

#if defined(__aarch64__)

inline bool CpuHasArm64Aes() {
#if defined(__linux__) || defined(__ANDROID__)
    static const bool has_aes = (getauxval(AT_HWCAP) & HWCAP_AES) != 0;
    return has_aes;
#elif defined(__APPLE__)
    return true;
#else
    return false;
#endif
}

MC_AES256_TARGET_AES void EncryptArm64Crypto(uint8_t* data, size_t blocks, const uint8_t round_keys[240], int rounds) {
    uint8x16_t rk[15];
    for (int i = 0; i < 15; ++i) {
        rk[i] = vld1q_u8(round_keys + i * 16);
    }
    const uint8x16_t rk_mid = veorq_u8(rk[14], rk[0]);

    constexpr int kLanes = 8;
    size_t b = 0;
    for (; b + kLanes <= blocks; b += kLanes) {
        uint8x16_t s[kLanes];
        for (int k = 0; k < kLanes; ++k) s[k] = vld1q_u8(data + 16 * (b + k));

        for (int k = 0; k < kLanes; ++k) s[k] = vaesmcq_u8(vaeseq_u8(s[k], rk[0]));
        for (int r = 1; r < 13; ++r) {
            const uint8x16_t kr = rk[r];
            for (int k = 0; k < kLanes; ++k) s[k] = vaesmcq_u8(vaeseq_u8(s[k], kr));
        }
        for (int k = 0; k < kLanes; ++k) s[k] = vaeseq_u8(s[k], rk[13]);

        for (int pass = 1; pass < rounds; ++pass) {
            for (int k = 0; k < kLanes; ++k) s[k] = vaesmcq_u8(vaeseq_u8(s[k], rk_mid));
            for (int r = 1; r < 13; ++r) {
                const uint8x16_t kr = rk[r];
                for (int k = 0; k < kLanes; ++k) s[k] = vaesmcq_u8(vaeseq_u8(s[k], kr));
            }
            for (int k = 0; k < kLanes; ++k) s[k] = vaeseq_u8(s[k], rk[13]);
        }

        for (int k = 0; k < kLanes; ++k) vst1q_u8(data + 16 * (b + k), veorq_u8(s[k], rk[14]));
    }

    for (; b < blocks; ++b) {
        uint8x16_t s = vld1q_u8(data + 16 * b);
        for (int r = 0; r < 13; ++r) s = vaesmcq_u8(vaeseq_u8(s, rk[r]));
        s = vaeseq_u8(s, rk[13]);
        for (int pass = 1; pass < rounds; ++pass) {
            s = vaesmcq_u8(vaeseq_u8(s, rk_mid));
            for (int r = 1; r < 13; ++r) s = vaesmcq_u8(vaeseq_u8(s, rk[r]));
            s = vaeseq_u8(s, rk[13]);
        }
        vst1q_u8(data + 16 * b, veorq_u8(s, rk[14]));
    }
}

MC_AES256_TARGET_AES void DecryptArm64Crypto(uint8_t* data, size_t blocks, const uint8_t round_keys[240], int rounds) {
    uint8x16_t drk[15];
    drk[0] = vld1q_u8(round_keys + 14 * 16);
    for (int i = 1; i < 14; ++i) {
        drk[i] = vaesimcq_u8(vld1q_u8(round_keys + (14 - i) * 16));
    }
    drk[14] = vld1q_u8(round_keys);
    const uint8x16_t drk_mid = veorq_u8(drk[14], drk[0]);

    constexpr int kLanes = 8;
    size_t b = 0;
    for (; b + kLanes <= blocks; b += kLanes) {
        uint8x16_t s[kLanes];
        for (int k = 0; k < kLanes; ++k) s[k] = vld1q_u8(data + 16 * (b + k));

        for (int k = 0; k < kLanes; ++k) s[k] = vaesimcq_u8(vaesdq_u8(s[k], drk[0]));
        for (int r = 1; r < 13; ++r) {
            const uint8x16_t kr = drk[r];
            for (int k = 0; k < kLanes; ++k) s[k] = vaesimcq_u8(vaesdq_u8(s[k], kr));
        }
        for (int k = 0; k < kLanes; ++k) s[k] = vaesdq_u8(s[k], drk[13]);

        for (int pass = 1; pass < rounds; ++pass) {
            for (int k = 0; k < kLanes; ++k) s[k] = vaesimcq_u8(vaesdq_u8(s[k], drk_mid));
            for (int r = 1; r < 13; ++r) {
                const uint8x16_t kr = drk[r];
                for (int k = 0; k < kLanes; ++k) s[k] = vaesimcq_u8(vaesdq_u8(s[k], kr));
            }
            for (int k = 0; k < kLanes; ++k) s[k] = vaesdq_u8(s[k], drk[13]);
        }

        for (int k = 0; k < kLanes; ++k) vst1q_u8(data + 16 * (b + k), veorq_u8(s[k], drk[14]));
    }

    for (; b < blocks; ++b) {
        uint8x16_t s = vld1q_u8(data + 16 * b);
        for (int r = 0; r < 13; ++r) s = vaesimcq_u8(vaesdq_u8(s, drk[r]));
        s = vaesdq_u8(s, drk[13]);
        for (int pass = 1; pass < rounds; ++pass) {
            s = vaesimcq_u8(vaesdq_u8(s, drk_mid));
            for (int r = 1; r < 13; ++r) s = vaesimcq_u8(vaesdq_u8(s, drk[r]));
            s = vaesdq_u8(s, drk[13]);
        }
        vst1q_u8(data + 16 * b, veorq_u8(s, drk[14]));
    }
}

#endif  // __aarch64__

}  // namespace

void Aes256EcbEncrypt(uint8_t* data, size_t len, const uint8_t key[32], int rounds) {
    if (!data || !key || rounds <= 0) return;
    const size_t blocks = (len & ~static_cast<size_t>(0xF)) / 16;
    if (blocks == 0) return;

    uint8_t round_keys[240];
    ExpandKey(key, round_keys);

#if defined(__aarch64__)
    if (CpuHasArm64Aes()) {
        EncryptArm64Crypto(data, blocks, round_keys, rounds);
        return;
    }
#endif
    EncryptPortableTTable(data, blocks, round_keys, rounds);
}

void Aes256EcbDecrypt(uint8_t* data, size_t len, const uint8_t key[32], int rounds) {
    if (!data || !key || rounds <= 0) return;
    const size_t blocks = (len & ~static_cast<size_t>(0xF)) / 16;
    if (blocks == 0) return;

    uint8_t round_keys[240];
    ExpandKey(key, round_keys);

#if defined(__aarch64__)
    if (CpuHasArm64Aes()) {
        DecryptArm64Crypto(data, blocks, round_keys, rounds);
        return;
    }
#endif
    DecryptPortableTTable(data, blocks, round_keys, rounds);
}

}  // namespace mc::modloader
