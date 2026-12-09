#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifndef MVDB_NARROW_FORMATS
#define MVDB_NARROW_FORMATS 3
#endif
#ifndef MVDB_NARROW_SIMD
#define MVDB_NARROW_SIMD 1
#endif

namespace fixed_narrow {
constexpr uint8_t format = 7;
constexpr size_t header_size = 4;
constexpr size_t cap = 128;
constexpr std::array<int, 2> scales = {100000, 1000000};
constexpr std::array<double, 2> inverse = {1.0/100000, 1.0/1000000};
constexpr std::array<unsigned, 2> high_bits = {2, 5};

inline size_t payload_size(size_t dim, unsigned mode) {
    return 2 * dim + ((dim + 7) / 8) * high_bits[mode];
}

inline bool encode(float value, unsigned mode, int32_t& code) {
    const double scaled = double(value) * scales[mode];
    const auto bound = int32_t{1} << (15 + high_bits[mode]);
    if (!(scaled >= -bound && scaled <= bound - 1)) return false;
    code = static_cast<int32_t>(scaled + (scaled < 0 ? -0.5 : 0.5));
    const float actual = static_cast<float>(double(code) * inverse[mode]);
    return std::bit_cast<uint32_t>(value) == std::bit_cast<uint32_t>(actual);
}

inline bool append_mode(std::string& out, std::span<const float> row, unsigned mode) {
    int32_t codes[cap];
    for (size_t i = 0; i < row.size(); ++i)
        if (!encode(row[i], mode, codes[i])) return false;
    const size_t dim = row.size();
    const unsigned width = high_bits[mode];
    const size_t start = out.size();
    const auto size = static_cast<uint16_t>(header_size + payload_size(dim, mode));
    out.resize(start + size);
    auto* const data = out.data() + start;
    std::memcpy(data, &size, sizeof(size));
    data[2] = static_cast<char>(mode);
    data[3] = static_cast<char>(format);
    auto* const low = data + header_size;
    auto* const high = low + 2 * dim;
    const uint32_t mask = (1u << width) - 1;
    for (size_t i = 0; i < dim; i += 8) {
        uint64_t upper = 0;
        for (size_t lane = 0; lane < 8 && i + lane < dim; ++lane) {
            const uint32_t code = codes[i + lane];
            const auto lower = static_cast<uint16_t>(code);
            std::memcpy(low + 2 * (i + lane), &lower, sizeof(lower));
            upper |= uint64_t((code >> 16) & mask) << (lane * width);
        }
        std::memcpy(high + (i / 8) * width, &upper, width);
    }
    return true;
}

inline bool append(std::string& out, std::span<const float> row) {
    if (row.size() < 32 || row.size() > cap) return false;
    if ((MVDB_NARROW_FORMATS & 1) && append_mode(out, row, 0)) return true;
    if ((MVDB_NARROW_FORMATS & 2) && append_mode(out, row, 1)) return true;
    return false;
}

inline bool valid(const char* data, size_t row_size, size_t dim) {
    if (row_size < header_size || dim < 32 || dim > cap) return false;
    const auto mode = static_cast<unsigned char>(data[2]);
    uint16_t size;
    std::memcpy(&size, data, sizeof(size));
    return mode < 2 && size <= row_size && size == header_size + payload_size(dim, mode);
}

template<unsigned Width>
inline uint64_t load_high(const char* high, size_t i) {
    const auto* data = high + (i / 8) * Width;
    if constexpr (Width == 2) {
        uint16_t value;
        std::memcpy(&value, data, sizeof(value));
        return value;
    } else {
        static_assert(Width == 5);
        uint32_t value;
        std::memcpy(&value, data, sizeof(value));
        return value | (uint64_t(static_cast<unsigned char>(data[4])) << 32);
    }
}

template<unsigned Width>
inline int32_t code_at(const char* low, const char* high, size_t i) {
    uint16_t lo;
    std::memcpy(&lo, low + 2 * i, sizeof(lo));
    const auto hi = load_high<Width>(high, i);
    constexpr uint32_t upper_mask = (1u << Width) - 1;
    constexpr int32_t sign = 1u << (15 + Width);
    const auto bits = lo | (static_cast<uint32_t>(hi >> ((i % 8) * Width)) & upper_mask) << 16;
    return static_cast<int32_t>(bits ^ sign) - sign;
}

#if defined(__x86_64__)
template<unsigned Width>
[[gnu::target("avx2"), gnu::always_inline]]
inline __m256i load_codes(const char* low, const char* high, size_t pos) {
    const auto upper = load_high<Width>(high, pos);
    const auto first = _mm_set1_epi32(static_cast<uint32_t>(upper));
    const auto second = _mm_set1_epi32(static_cast<uint32_t>(upper >> (4 * Width)));
    const auto together = _mm256_set_m128i(second, first);
    const auto shifts = _mm256_setr_epi32(0, Width, 2*Width, 3*Width, 0, Width, 2*Width, 3*Width);
    const auto bits = _mm256_and_si256(_mm256_srlv_epi32(together, shifts), _mm256_set1_epi32((1u<<Width)-1));
    const auto sign_extended = _mm256_srai_epi32(_mm256_slli_epi32(bits, 32-Width), 16-Width);
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(low + 2 * pos));
    return _mm256_or_si256(sign_extended, _mm256_cvtepu16_epi32(bytes));
}

template<unsigned Width>
[[gnu::target("avx2")]]
inline size_t decode_simd(const char* low, const char* high, size_t dim, double reciprocal, float* out) {
    const auto factor = _mm256_set1_pd(reciprocal);
    size_t pos = 0;
    for (; pos + 8 <= dim; pos += 8) {
        const auto words = load_codes<Width>(low, high, pos);
        const auto a = _mm256_cvtepi32_pd(_mm256_castsi256_si128(words));
        const auto b = _mm256_cvtepi32_pd(_mm256_extracti128_si256(words, 1));
        _mm_storeu_ps(out + pos, _mm256_cvtpd_ps(_mm256_mul_pd(a, factor)));
        _mm_storeu_ps(out + pos + 4, _mm256_cvtpd_ps(_mm256_mul_pd(b, factor)));
    }
    return pos;
}
#endif

template<unsigned Mode>
inline void decode_mode(const char* data, size_t dim, float* out) {
    const auto* const low = data + header_size;
    const auto* const high = low + 2*dim;
    size_t i = 0;
#if defined(__x86_64__) && MVDB_NARROW_SIMD
    if (__builtin_cpu_supports("avx2")) i = decode_simd<high_bits[Mode]>(low, high, dim, inverse[Mode], out);
#endif
    for (; i < dim; ++i) out[i] = static_cast<float>(double(code_at<high_bits[Mode]>(low, high, i)) * inverse[Mode]);
}

inline void decode(const char* data, size_t dim, float* out) {
    if (data[2] == 0) decode_mode<0>(data, dim, out);
    else decode_mode<1>(data, dim, out);
}

class Query {
public:
    void prepare(std::span<const float> target) {
        dim_ = 0;
        previous_.fill(-1);
#if defined(__x86_64__)
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
            target.size() < 32 || target.size() > cap) return;
        dim_ = target.size();
        for (unsigned mode = 0; mode < 2; ++mode) {
            allowed_[mode] = false;
            if (!(MVDB_NARROW_FORMATS & (1u << mode))) continue;
            allowed_[mode] = true;
            for (size_t i = 0; i < target.size(); ++i) {
                const double x = double(target[i]) * scales[mode];
                if (!(std::abs(x) <= 2097152)) {
                    allowed_[mode] = false;
                    break;
                }
                target_[mode][i] = static_cast<float>(x);
            }
        }
#endif
    }

    bool applicable(const char* data) const {
        return dim_ && static_cast<unsigned char>(data[3]) == format &&
            static_cast<unsigned char>(data[2]) < 2 && allowed_[static_cast<unsigned char>(data[2])];
    }

    bool rejects(const char* data, double radius_squared) {
#if defined(__x86_64__)
        const unsigned mode = static_cast<unsigned char>(data[2]);
        if (previous_[mode] != radius_squared) {
            previous_[mode] = radius_squared;
            // The scaled query rounding of at most half a float32 ULP
            // and the exact reverse-conversion displacement of the row's
            // signed 18/21-bit code sum to below 0.5 code units/coordinate.
            // Add strict upward distance tolerance for the approximate sum.
            const double norm = std::sqrt(radius_squared) * scales[mode] + 0.5 * std::sqrt(double(dim_));
            const double slack = 1 + 8 * std::numeric_limits<float>::epsilon() * double(dim_+1);
            cutoff_[mode] = norm * norm * slack;
        }
        const auto* low = data + header_size;
        const auto* high = low + 2 * dim_;
        const float d = mode == 0
            ? approx<high_bits[0]>(low, high, target_[0].data(), dim_)
            : approx<high_bits[1]>(low, high, target_[1].data(), dim_);
        return std::isfinite(d) && d > cutoff_[mode];
#else
        return false;
#endif
    }

private:
#if defined(__x86_64__)
    template<unsigned Width>
    [[gnu::target("avx2,fma")]]
    static float approx(const char* low, const char* high, const float* q, size_t dim) {
        const auto residual = [&](size_t pos) __attribute__((target("avx2"))) {
            return _mm256_sub_ps(_mm256_cvtepi32_ps(load_codes<Width>(low, high, pos)), _mm256_loadu_ps(q + pos));
        };
        auto a = _mm256_setzero_ps(), b = a, c = a, d = a;
        size_t pos = 0;
        for (; pos + 32 <= dim; pos += 32) {
            const auto w = residual(pos), x = residual(pos+8), y = residual(pos+16), z = residual(pos+24);
            a = _mm256_fmadd_ps(w, w, a);
            b = _mm256_fmadd_ps(x, x, b);
            c = _mm256_fmadd_ps(y, y, c);
            d = _mm256_fmadd_ps(z, z, d);
        }
        a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
        for (; pos + 8 <= dim; pos += 8) {
            const auto x = residual(pos);
            a = _mm256_fmadd_ps(x, x, a);
        }
        const auto both = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        const auto pair = _mm_add_ps(both, _mm_movehl_ps(both, both));
        float sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
        for (; pos < dim; ++pos) {
            const float x = code_at<Width>(low, high, pos) - q[pos];
            sum += x*x;
        }
        return sum;
    }
#endif
    size_t dim_ = 0;
    std::array<std::array<float, cap>,2> target_;
    std::array<bool,2> allowed_{};
    std::array<double,2> previous_ = {-1, -1};
    std::array<double,2> cutoff_;
};
}
