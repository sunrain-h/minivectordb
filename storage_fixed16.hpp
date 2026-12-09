#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#ifndef MVDB_WAL_FIXED_SIMD
#define MVDB_WAL_FIXED_SIMD 0
#endif

#if MVDB_WAL_FIXED_SIMD && defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef MVDB_FIXED_PATCH_ESCAPES
#define MVDB_FIXED_PATCH_ESCAPES 1
#endif
#ifndef MVDB_FIXED_RECIPROCAL
#define MVDB_FIXED_RECIPROCAL 1
#endif

namespace fixed16 {

inline double reciprocal(int scale) {
    switch (scale) {
        case 100: return 1.0 / 100;
        case 1000: return 1.0 / 1000;
        case 10000: return 1.0 / 10000;
        default: return 0.0;
    }
}

inline float exact_decode(int16_t code, int scale) {
    // The three supported scales have bit-identical float32 results for
    // double division and reciprocal multiplication at every int16 input.
    if constexpr (MVDB_FIXED_RECIPROCAL) return static_cast<float>(code * reciprocal(scale));
    return static_cast<float>(double(code) / scale);
}


inline constexpr size_t max_dimension = 128;
inline constexpr size_t header_bytes = 4;
using Packed = std::array<std::byte, max_dimension * sizeof(float)>;

struct Config {
    int scale;
    size_t escape_budget;
    size_t probe_count;
};

inline bool supported_scale(int scale) {
    return scale == 100 || scale == 1000 || scale == 10000;
}

inline bool try_encode(float value, int scale, int16_t& code) {
    const double scaled = double(value) * scale;
    if (!(scaled >= -32768 && scaled <= 32767)) return false;
    const auto rounded = static_cast<int>(scaled < 0 ? scaled - 0.5 : scaled + 0.5);
    const float decoded = exact_decode(static_cast<int16_t>(rounded), scale);
    if (std::bit_cast<uint32_t>(value) != std::bit_cast<uint32_t>(decoded)) return false;
    code = static_cast<int16_t>(rounded);
    return true;
}

// A zero size selects the original float32 row. Packed rows start with a
// scale and exception count, followed by int16 codes. An exception bitmap and
// full float32 escape values are present only when the count is nonzero.
inline size_t encode(std::span<const float> values, Config config, Packed& packed) {
    if (!supported_scale(config.scale) || values.size() < 8 || values.size() > max_dimension) return 0;
    const size_t count = values.size();
    if (config.probe_count) {
        size_t misses = 0;
        int16_t ignored;
        const size_t probes = std::min(count, config.probe_count);
        for (size_t i = 0; i < probes; ++i) {
            const size_t at = i * count / probes;
            misses += !try_encode(values[at], config.scale, ignored);
            if (misses * count > config.escape_budget * probes) return 0;
        }
    }

    std::array<int16_t, max_dimension> codes;
    std::array<std::byte, (max_dimension + 7) / 8> bitmap{};
    std::array<float, max_dimension> exceptions;
    size_t misses = 0;
    for (size_t i = 0; i < count; ++i) {
        if (try_encode(values[i], config.scale, codes[i])) continue;
        if (misses == config.escape_budget) return 0;
        codes[i] = 0;
        bitmap[i / 8] |= std::byte(1U << (i % 8));
        std::memcpy(&exceptions[misses++], &values[i], sizeof(float));
    }

    const size_t bitmap_size = misses ? (count + 7) / 8 : 0;
    const size_t size = header_bytes + 2 * count + bitmap_size + 4 * misses;
    if (size >= count * sizeof(float)) return 0;
    const auto scale = static_cast<uint16_t>(config.scale);
    const auto literals = static_cast<uint16_t>(misses);
    std::memcpy(packed.data(), &scale, sizeof(scale));
    std::memcpy(packed.data() + 2, &literals, sizeof(literals));
    std::memcpy(packed.data() + header_bytes, codes.data(), 2 * count);
    if (misses) {
        std::memcpy(packed.data() + header_bytes + 2 * count, bitmap.data(), bitmap_size);
        std::memcpy(packed.data() + header_bytes + 2 * count + bitmap_size, exceptions.data(), 4 * misses);
    }
    return size;
}

#if MVDB_WAL_FIXED_SIMD && defined(__x86_64__)
[[gnu::target("avx2")]] inline size_t decode_blocks(const std::byte* codes, size_t count,
                                                    double scale, float* output) {
    size_t i = 0;
    const auto divisor = _mm256_set1_pd(MVDB_FIXED_RECIPROCAL ? reciprocal(static_cast<int>(scale)) : scale);
    for (; i + 4 <= count; i += 4) {
        const auto packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + 2 * i));
        const auto wide = _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(packed));
        const auto decoded = MVDB_FIXED_RECIPROCAL ? _mm256_mul_pd(wide, divisor) : _mm256_div_pd(wide, divisor);
        _mm_storeu_ps(output + i, _mm256_cvtpd_ps(decoded));
    }
    return i;
}
#endif

inline bool decode(std::span<const std::byte> encoded, std::span<float> output) {
    const size_t count = output.size();
    const size_t prefix = header_bytes + 2 * count;
    if (count < 8 || count > max_dimension || encoded.size() < prefix) return false;
    uint16_t scale, literals;
    std::memcpy(&scale, encoded.data(), sizeof(scale));
    std::memcpy(&literals, encoded.data() + 2, sizeof(literals));
    if (!supported_scale(scale) || literals > count) return false;
    const size_t bitmap_size = literals ? (count + 7) / 8 : 0;
    if (encoded.size() != prefix + bitmap_size + 4 * literals || encoded.size() >= 4 * count) return false;

    const auto* bitmap = encoded.data() + prefix;
    const auto* exceptions = bitmap + bitmap_size;
    size_t consumed = 0;
    size_t i = 0;
#if MVDB_WAL_FIXED_SIMD && defined(__x86_64__)
    if ((!literals || MVDB_FIXED_PATCH_ESCAPES) && __builtin_cpu_supports("avx2")) {
        i = decode_blocks(encoded.data() + header_bytes, count, scale, output.data());
    }
#endif
    if constexpr (MVDB_FIXED_PATCH_ESCAPES) {
        if (literals && i != 0) {
            const size_t decoded = i;
            for (size_t offset = 0; offset < count; offset += 8) {
                unsigned mask = std::to_integer<unsigned>(bitmap[offset / 8]);
                if (count - offset < 8 && (mask >> (count - offset))) return false;
                while (mask) {
                    const unsigned lane = std::countr_zero(mask);
                    if (consumed == literals) return false;
                    std::memcpy(&output[offset + lane], exceptions + 4 * consumed++, sizeof(float));
                    mask &= mask - 1;
                }
            }
            for (size_t at = decoded; at < count; ++at) {
                if (std::to_integer<unsigned>(bitmap[at / 8]) & (1u << (at % 8))) continue;
                int16_t word;
                std::memcpy(&word, encoded.data() + header_bytes + 2 * at, sizeof(word));
                output[at] = exact_decode(word, scale);
            }
            return consumed == literals;
        }
    }
    for (; i < count; ++i) {
        if (literals && (bitmap[i / 8] & std::byte(1U << (i % 8))) != std::byte{}) {
            if (consumed == literals) return false;
            std::memcpy(&output[i], exceptions + 4 * consumed++, sizeof(float));
        } else {
            int16_t code;
            std::memcpy(&code, encoded.data() + header_bytes + 2 * i, sizeof(code));
            output[i] = exact_decode(code, scale);
        }
    }
    return consumed == literals;
}

}  // namespace fixed16
