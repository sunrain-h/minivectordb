#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "compact_vector.hpp"
#include "distance.hpp"

#ifndef MVDB_DISK_DISTANCE
#define MVDB_DISK_DISTANCE 0
#endif

#ifndef MVDB_DISK_NO_DUPLICATE
#define MVDB_DISK_NO_DUPLICATE 0
#endif

#ifndef MVDB_DISK_ESCAPE_DISTANCE
#define MVDB_DISK_ESCAPE_DISTANCE 0
#endif

namespace disk_distance {

class Query {
public:
    void prepare(const std::vector<float>& vector) {
#if MVDB_DISK_DISTANCE && MVDB_WAL_FIXED_SCALE && defined(MVDB_X86_DISPATCH)
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
            vector.size() > compact_vector::max_dimensions)
            return;
        const double scale = MVDB_WAL_FIXED_SCALE;
        for (size_t i = 0; i < vector.size(); ++i) {
            const double value = double(vector[i]) * scale;
            // Scaled query has absolute rounding error below 0.002.
            // Use the original path outside that range to bound error uniformly.
            if (std::abs(value) > 32768) return;
            scaled_[i] = static_cast<float>(value);
        }
        dimension_ = vector.size();
#endif
    }

    bool applicable(compact_vector::Row row) const {
        return dimension_ && row.packed && compact_vector::byte(row.data + 3) == compact_vector::fixed16_tag &&
               read16(row.data + 4) == MVDB_WAL_FIXED_SCALE && (MVDB_DISK_ESCAPE_DISTANCE || read16(row.data + 6) == 0);
    }

    bool rejects(compact_vector::Row row, double original_squared) {
#if MVDB_DISK_DISTANCE && MVDB_WAL_FIXED_SCALE && defined(MVDB_X86_DISPATCH)
        if (previous_ != original_squared) {
            previous_ = original_squared;
            // The two rounded components differ from their originals by less
            // than 0.004 scaled units/coordinate combined. A strict comparison
            // with a rounded-up radius and positive sum slack is conservative.
            constexpr double epsilon = std::numeric_limits<float>::epsilon();
            const double norm = std::sqrt(original_squared) * MVDB_WAL_FIXED_SCALE + 0.005 * std::sqrt(double(dimension_));
            cutoff_ = norm * norm * (1 + 8 * epsilon * (dimension_ + 1));
        }
        const char* codes = row.data + 8;
        if constexpr (MVDB_DISK_ESCAPE_DISTANCE) {
            if (read16(row.data + 6)) {
                const char* bitmap = codes + 2 * dimension_;
                const double partial = kernel<true>(codes, bitmap, scaled_.data(), dimension_);
                if (partial > cutoff_) return true;
                if constexpr (MVDB_DISK_ESCAPE_DISTANCE == 2) {
                    const char* literals = bitmap + (dimension_ + 7) / 8;
                    double sum = partial;
                    for (size_t i = 0; i < dimension_; i += 8) {
                        unsigned mask = compact_vector::byte(bitmap + i / 8);
                        while (mask) {
                            const unsigned lane = std::countr_zero(mask);
                            float literal;
                            std::memcpy(&literal, literals, sizeof(literal));
                            literals += sizeof(literal);
                            const double delta = double(literal) * MVDB_WAL_FIXED_SCALE - scaled_[i + lane];
                            sum += delta * delta;
                            mask &= mask - 1;
                        }
                    }
                    return sum > cutoff_;
                }
                return false;
            }
        }
        return kernel<false>(codes, nullptr, scaled_.data(), dimension_) > cutoff_;
#else
        return false;
#endif
    }

private:
    static uint16_t read16(const char* p) {
        uint16_t value;
        std::memcpy(&value, p, sizeof(value));
        return value;
    }

#if MVDB_DISK_DISTANCE && MVDB_WAL_FIXED_SCALE && defined(MVDB_X86_DISPATCH)
    template<bool masked>
    __attribute__((target("avx2,fma")))
    static float kernel(const char* codes, const char* bitmap, const float* target, size_t dim) {
        auto a = _mm256_setzero_ps(), b = a, c = a, d = a;
        const auto delta = [&](size_t at) __attribute__((target("avx2"))) {
            const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 2 * at));
            const auto floats = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(words));
            const auto difference = _mm256_sub_ps(floats, _mm256_loadu_ps(target + at));
            if constexpr (masked) {
                const auto lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                const auto bits = _mm256_set1_epi32(compact_vector::byte(bitmap + at / 8));
                const auto eligible = _mm256_cmpeq_epi32(_mm256_and_si256(bits, lanes), _mm256_setzero_si256());
                return _mm256_and_ps(difference, _mm256_castsi256_ps(eligible));
            }
            return difference;
        };
        size_t i = 0;
        for (; i + 32 <= dim; i += 32) {
            const auto w = delta(i), x = delta(i + 8), y = delta(i + 16), z = delta(i + 24);
            a = _mm256_fmadd_ps(w, w, a);
            b = _mm256_fmadd_ps(x, x, b);
            c = _mm256_fmadd_ps(y, y, c);
            d = _mm256_fmadd_ps(z, z, d);
        }
        a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
        for (; i + 8 <= dim; i += 8) {
            const auto x = delta(i);
            a = _mm256_fmadd_ps(x, x, a);
        }
        alignas(32) float output[8];
        _mm256_store_ps(output, a);
        float sum = 0;
        for (float x : output) sum += x;
        for (; i < dim; ++i) {
            if constexpr (masked) {
                if (compact_vector::byte(bitmap + i / 8) & (1u << (i % 8))) continue;
            }
            int16_t word;
            std::memcpy(&word, codes + 2*i, sizeof(word));
            const float x = word - target[i];
            sum += x*x;
        }
        return sum;
    }
#endif

    std::array<float, compact_vector::max_dimensions> scaled_;
    size_t dimension_ = 0;
    double previous_ = -1;
    double cutoff_ = std::numeric_limits<double>::infinity();
};

} // namespace disk_distance
