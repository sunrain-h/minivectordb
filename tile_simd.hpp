#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#if defined(__x86_64__)
#include <immintrin.h>

namespace tile_simd {

inline bool enabled() {
    static const bool use = [] {
        const char* setting = std::getenv("MVDB_TILE_FAST_DECODE");
        return (!setting || *setting != '0') && __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("fma");
    }();
    return use;
}

template<unsigned Width>
[[gnu::target("avx2,fma"),gnu::always_inline]]
inline __m256i spread(uint64_t bits) {
    const auto a = _mm_set1_epi32(static_cast<uint32_t>(bits));
    const auto b = _mm_set1_epi32(static_cast<uint32_t>(bits>>(4*Width)));
    const auto bits_by_lane = _mm256_set_m128i(b,a);
    const auto shifts = _mm256_setr_epi32(0,Width,2*Width,3*Width,0,Width,2*Width,3*Width);
    return _mm256_and_si256(_mm256_srlv_epi32(bits_by_lane,shifts),_mm256_set1_epi32((1u<<Width)-1));
}

template<unsigned Mode>
[[gnu::target("avx2,fma")]]
inline void decode(const char* codes,const char* low,const char* upper,float* out) {
    constexpr unsigned width = Mode==0 ? 7 : Mode==1 ? 2 : 5;
    constexpr unsigned shift = Mode==0 ? 7 : Mode==1 ? 10 : 13;
    constexpr double inv = 1.0 / (Mode==0 ? 10000 : Mode==1 ? 100000 : 1000000);
    const auto high = _mm256_set1_ps(static_cast<float>(inv));
    const auto tail = _mm256_set1_ps(static_cast<float>(inv-double(static_cast<float>(inv))));
    const auto bias = _mm256_set1_epi32(1u<<(shift-1));
    for (size_t i=0;i<128;i+=8) {
        uint32_t first,second;
        std::memcpy(&first,codes+8*i,sizeof(first));
        std::memcpy(&second,codes+8*i+32,sizeof(second));
        const uint64_t bytes = uint64_t(first) | (uint64_t(second)<<32);
        const auto coarse = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::bit_cast<int64_t>(bytes)));
        uint64_t packed = 0;
        __m256i payload;
        if constexpr (Mode == 0) {
            std::memcpy(&packed,low+(i/8)*7,7);
            payload = spread<7>(packed);
        } else {
            uint64_t lo;
            std::memcpy(&lo,low+i,sizeof(lo));
            std::memcpy(&packed,upper+(i/8)*width,width);
            payload = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(std::bit_cast<int64_t>(lo))),
                                      _mm256_slli_epi32(spread<width>(packed),8));
        }
        const auto n = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(coarse,shift),payload),bias);
        const auto f = _mm256_cvtepi32_ps(n);
        _mm256_storeu_ps(out+i,_mm256_fmadd_ps(f,high,_mm256_mul_ps(f,tail)));
    }
}
}  // namespace tile_simd
#endif
