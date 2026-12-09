#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef MVDB_FIXED24_SCALE
#define MVDB_FIXED24_SCALE 1000000
#endif
#ifndef MVDB_FIXED24_SIMD
#define MVDB_FIXED24_SIMD 1
#endif

namespace fixed24 {

constexpr unsigned format = 6;
constexpr size_t header_size = 4;

inline unsigned scale_code() {
    static_assert(MVDB_FIXED24_SCALE == 100000 || MVDB_FIXED24_SCALE == 1000000 ||
                  MVDB_FIXED24_SCALE == 10000000);
    return MVDB_FIXED24_SCALE == 100000 ? 0 : MVDB_FIXED24_SCALE == 1000000 ? 1 : 2;
}

inline double inverse(unsigned code) {
    constexpr double reciprocal[] = {1.0 / 100000, 1.0 / 1000000, 1.0 / 10000000};
    return reciprocal[code];
}

inline bool encode(float value, int32_t& code) {
    const double wide = double(value) * MVDB_FIXED24_SCALE;
    if (!(wide >= -8388608 && wide <= 8388607)) return false;
    code = static_cast<int32_t>(wide + (wide < 0 ? -0.5 : 0.5));
    const float exact = static_cast<float>(double(code) * inverse(scale_code()));
    return std::bit_cast<uint32_t>(exact) == std::bit_cast<uint32_t>(value);
}

inline bool append(std::string& out, const std::vector<float>& vector) {
    const size_t n = vector.size();
    if (n < 32 || n > 128) return false;
    for (size_t i = 0; i < 4; ++i) {
        int32_t code;
        if (!encode(vector[i * n / 4], code)) return false;
    }

    alignas(16) char payload[3 * 128];
    for (size_t i = 0; i < n; ++i) {
        int32_t code;
        if (!encode(vector[i], code)) return false;
        const auto bits = static_cast<uint32_t>(code);
        payload[3 * i] = static_cast<char>(bits);
        payload[3 * i + 1] = static_cast<char>(bits >> 8);
        payload[3 * i + 2] = static_cast<char>(bits >> 16);
    }
    const uint16_t size = header_size + 3 * n;
    out.append(reinterpret_cast<const char*>(&size), sizeof(size));
    out.push_back(static_cast<char>(scale_code()));
    out.push_back(static_cast<char>(format));
    out.append(payload, 3 * n);
    return true;
}

inline bool valid(const char* data, size_t row_size, size_t dim) {
    uint16_t payload_size;
    std::memcpy(&payload_size, data, sizeof(payload_size));
    return 32 <= dim && dim <= 128 && payload_size == header_size + 3 * dim &&
           payload_size <= row_size && static_cast<unsigned char>(data[2]) < 3;
}

inline int32_t word(const char* p) {
    const auto bits = uint32_t(static_cast<uint8_t>(p[0])) | (uint32_t(static_cast<uint8_t>(p[1])) << 8) |
                      (uint32_t(static_cast<uint8_t>(p[2])) << 16);
    return static_cast<int32_t>(bits) - ((bits & 0x800000u) ? 1 << 24 : 0);
}

#if defined(__x86_64__) && MVDB_FIXED24_SIMD
[[gnu::target("avx2")]]
inline size_t decode_simd(const char* payload, size_t n, double multiplier, float* result) {
    constexpr size_t lanes = 4;
    const auto scale = _mm256_set1_pd(multiplier);
    const auto expand = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    size_t i = 0;
    for (; i + lanes <= n; i += lanes) {
        __m128i packed{};
        // Read exactly 12 bytes so a WAL row at EOF has no over-read.
        std::memcpy(&packed, payload + 3 * i, 3 * lanes);
        const auto lo = _mm_shuffle_epi8(packed, expand);
        const auto codes = _mm_srai_epi32(_mm_slli_epi32(lo, 8), 8);
        const auto actual = _mm256_mul_pd(_mm256_cvtepi32_pd(codes), scale);
        _mm_storeu_ps(result + i, _mm256_cvtpd_ps(actual));
    }
    return i;
}
#endif

inline void decode(const char* data, size_t n, float* result) {
    const auto scale = inverse(static_cast<uint8_t>(data[2]));
    const auto* payload = data + header_size;
    size_t i = 0;
#if defined(__x86_64__) && MVDB_FIXED24_SIMD
    if (__builtin_cpu_supports("avx2")) i = decode_simd(payload, n, scale, result);
#endif
    for (; i < n; ++i) result[i] = static_cast<float>(word(payload + 3 * i) * scale);
}

}
