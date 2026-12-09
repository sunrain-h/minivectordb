#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define MVDB_X86_DISPATCH 1
#endif

#ifndef MVDB_SIMD_ACCUMULATORS
#define MVDB_SIMD_ACCUMULATORS 4
#endif

#ifndef MVDB_FMA_SCREENING
#define MVDB_FMA_SCREENING 1
#endif

inline double scalar_distance(const char* data, const float* target, size_t size) {
    double sum = 0;
    for (size_t i = 0; i < size; ++i) {
        float value;
        std::memcpy(&value, data + i * sizeof(float), sizeof(float));
        const double delta = static_cast<double>(value) - target[i];
        sum += delta * delta;
    }
    return sum;
}

#if defined(MVDB_X86_DISPATCH) && MVDB_SIMD_ACCUMULATORS > 0
#ifndef MVDB_FIXED128
#define MVDB_FIXED128 1
#endif

template <size_t FixedSize>
__attribute__((target("avx")))
inline double avx_impl(const char* data, const float* target, size_t size) {
    constexpr size_t lanes = 4;
    constexpr size_t count = MVDB_SIMD_ACCUMULATORS;
    __m256d sums[count];
    for (auto& sum : sums) sum = _mm256_setzero_pd();
    if constexpr (FixedSize) size = FixedSize;
    size_t i = 0;
    for (; size - i >= lanes * count; i += lanes * count) {
        for (size_t block = 0; block < count; ++block) {
            const size_t position = i + block * lanes;
            __m128 values;
            std::memcpy(&values, data + position * sizeof(float), sizeof(values));
            const auto a = _mm256_cvtps_pd(values);
            const auto b = _mm256_cvtps_pd(_mm_loadu_ps(target + position));
            const auto delta = _mm256_sub_pd(a, b);
            sums[block] = _mm256_add_pd(sums[block], _mm256_mul_pd(delta, delta));
        }
    }
    for (size_t block = 1; block < count; ++block) sums[0] = _mm256_add_pd(sums[0], sums[block]);
    double result[lanes];
    _mm256_storeu_pd(result, sums[0]);
    return (result[0] + result[1]) + (result[2] + result[3]) +
           scalar_distance(data + i * sizeof(float), target + i, size - i);
}

inline double avx_distance(const char* data, const float* target, size_t size) {
#if MVDB_FIXED128
    if (size == 128) return avx_impl<128>(data, target, size);
#endif
    return avx_impl<0>(data, target, size);
}
#endif

using DistanceKernel = double (*)(const char*, const float*, size_t);

inline DistanceKernel choose_distance_kernel() {
#if defined(MVDB_X86_DISPATCH) && MVDB_SIMD_ACCUMULATORS > 0
    if (__builtin_cpu_supports("avx")) return avx_distance;
#endif
    return scalar_distance;
}

// A binary32 value is an integer times 2^-149. Squared distances
// therefore share an exact 2^-298 unit. Even UINT32_MAX dimensions of
// the largest finite deltas fit in 588 bits.
class ExactSquaredDistance {
public:
    void accumulate(float left, float right) {
        if (left == right) return;
        const auto a = decode(left);
        const auto b = decode(right);
        add(uint64_t(a.significand) * a.significand, 2 * a.shift, false);
        add(uint64_t(b.significand) * b.significand, 2 * b.shift, false);
        add(2 * uint64_t(a.significand) * b.significand, a.shift + b.shift,
            a.negative == b.negative);
    }

    int compare(const ExactSquaredDistance& other) const {
        for (size_t i = words_.size(); i-- > 0;) {
            if (words_[i] != other.words_[i]) return words_[i] < other.words_[i] ? -1 : 1;
        }
        return 0;
    }

private:
    struct Component {
        uint32_t significand;
        unsigned shift;
        bool negative;
    };

    static Component decode(float value) {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        const unsigned exponent = (bits >> 23) & 255;
        return {(bits & 0x7fffff) | (exponent ? 0x800000 : 0),
                exponent ? exponent - 1 : 0, (bits >> 31) != 0};
    }

    void word(size_t index, uint64_t value, bool subtract) {
        while (value && index < words_.size()) {
            const uint64_t old = words_[index];
            words_[index] = subtract ? old - value : old + value;
            value = subtract ? old < value : words_[index] < old;
            ++index;
        }
    }

    void add(uint64_t value, unsigned shift, bool subtract) {
        const unsigned bits = shift % 64;
        word(shift / 64, value << bits, subtract);
        if (bits) word(shift / 64 + 1, value >> (64 - bits), subtract);
    }

    std::array<uint64_t, 10> words_{};
};

[[gnu::noinline]] inline int compare_exact_distances(const char* left_row, const char* right_row,
                                                     const float* query, size_t dim) {
    if (std::memcmp(left_row, right_row, dim * sizeof(float)) == 0) return 0;
    ExactSquaredDistance exact_left;
    ExactSquaredDistance exact_right;
    for (size_t i = 0; i < dim; ++i) {
        float a, b;
        std::memcpy(&a, left_row + i * sizeof(float), sizeof(float));
        std::memcpy(&b, right_row + i * sizeof(float), sizeof(float));
        exact_left.accumulate(a, query[i]);
        exact_right.accumulate(b, query[i]);
    }
    return exact_left.compare(exact_right);
}

inline int compare_distances(double left, double right, const char* left_row,
                             const char* right_row, const float* query, size_t dim) {
    const double scale = left > right ? left : right;
    // Bound rounding from subtraction, squaring and summing up to dim terms.
    const double error = 8 * std::numeric_limits<double>::epsilon() * dim * scale;
    if (std::abs(left - right) > error) return (left > right) - (left < right);
    if (scale == 0) return 0;
    return compare_exact_distances(left_row, right_row, query, dim);
}

// A lower-cost candidate bound. Actual heap distances use the double kernel.
using FastDistanceKernel = float (*)(const char*, const float*, size_t);

#if defined(MVDB_X86_DISPATCH) && MVDB_SIMD_ACCUMULATORS > 0
__attribute__((target("avx")))
inline float avx_float_distance(const char* data, const float* target, size_t dim) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; dim - i >= 32; i += 32) {
        __m256 v0, v1, v2, v3;
        std::memcpy(&v0, data + i * sizeof(float), sizeof(v0));
        std::memcpy(&v1, data + (i + 8) * sizeof(float), sizeof(v1));
        std::memcpy(&v2, data + (i + 16) * sizeof(float), sizeof(v2));
        std::memcpy(&v3, data + (i + 24) * sizeof(float), sizeof(v3));
        const auto d0 = _mm256_sub_ps(v0, _mm256_loadu_ps(target + i));
        const auto d1 = _mm256_sub_ps(v1, _mm256_loadu_ps(target + i + 8));
        const auto d2 = _mm256_sub_ps(v2, _mm256_loadu_ps(target + i + 16));
        const auto d3 = _mm256_sub_ps(v3, _mm256_loadu_ps(target + i + 24));
        s0 = _mm256_add_ps(s0, _mm256_mul_ps(d0, d0));
        s1 = _mm256_add_ps(s1, _mm256_mul_ps(d1, d1));
        s2 = _mm256_add_ps(s2, _mm256_mul_ps(d2, d2));
        s3 = _mm256_add_ps(s3, _mm256_mul_ps(d3, d3));
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    float lanes[8];
    _mm256_storeu_ps(lanes, s0);
    float sum = 0;
    for (float value : lanes) sum += value;
    for (; i < dim; ++i) {
        float value;
        std::memcpy(&value, data + i * sizeof(float), sizeof(value));
        const float delta = value - target[i];
        sum += delta * delta;
    }
    return sum;
}

#if MVDB_FMA_SCREENING
__attribute__((target("avx,fma")))
inline float fma_float_distance(const char* data, const float* target, size_t dim) {
    __m256 a = _mm256_setzero_ps();
    __m256 b = _mm256_setzero_ps();
    __m256 c = _mm256_setzero_ps();
    __m256 d = _mm256_setzero_ps();
    size_t i = 0;
    for (; dim - i >= 32; i += 32) {
        __m256 x0, x1, x2, x3;
        std::memcpy(&x0, data + i * sizeof(float), sizeof(x0));
        std::memcpy(&x1, data + (i + 8) * sizeof(float), sizeof(x1));
        std::memcpy(&x2, data + (i + 16) * sizeof(float), sizeof(x2));
        std::memcpy(&x3, data + (i + 24) * sizeof(float), sizeof(x3));
        const auto d0 = _mm256_sub_ps(x0, _mm256_loadu_ps(target + i));
        const auto d1 = _mm256_sub_ps(x1, _mm256_loadu_ps(target + i + 8));
        const auto d2 = _mm256_sub_ps(x2, _mm256_loadu_ps(target + i + 16));
        const auto d3 = _mm256_sub_ps(x3, _mm256_loadu_ps(target + i + 24));
        a = _mm256_fmadd_ps(d0, d0, a);
        b = _mm256_fmadd_ps(d1, d1, b);
        c = _mm256_fmadd_ps(d2, d2, c);
        d = _mm256_fmadd_ps(d3, d3, d);
    }
    a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    for (; dim - i >= 8; i += 8) {
        __m256 x;
        std::memcpy(&x, data + i * sizeof(float), sizeof(x));
        const auto delta = _mm256_sub_ps(x, _mm256_loadu_ps(target + i));
        a = _mm256_fmadd_ps(delta, delta, a);
    }
    __m128 sums = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    sums = _mm_add_ps(sums, _mm_movehl_ps(sums, sums));
    float total = _mm_cvtss_f32(_mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 0x55)));
    for (; i < dim; ++i) {
        float x;
        std::memcpy(&x, data + i * sizeof(float), sizeof(x));
        const float delta = x - target[i];
        total += delta * delta;
    }
    return total;
}
#endif
#endif

inline FastDistanceKernel choose_fast_distance_kernel() {
#if defined(MVDB_X86_DISPATCH) && MVDB_SIMD_ACCUMULATORS > 0
#if MVDB_FMA_SCREENING
    if (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma")) return fma_float_distance;
#endif
    if (__builtin_cpu_supports("avx")) return avx_float_distance;
#endif
    return nullptr;
}
