#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace batch_delta {

inline constexpr uint8_t tag = 8;
inline constexpr uint8_t split_tag = 10;
inline constexpr size_t header = 9;
inline constexpr size_t split_header = 8;
inline constexpr size_t maximum = 128;
inline constexpr unsigned max_escapes = 16;

template<class T>
inline T read(const char* data) {
    T word;
    std::memcpy(&word, data, sizeof(word));
    return word;
}

inline bool is_delta(const char* vector) {
    const auto format = static_cast<uint8_t>(vector[3]);
    return format == tag || format == split_tag;
}

inline bool can_split(size_t dim, unsigned group) {
    return (group == 4 || group == 8 || group == 16) &&
           dim >= 32 && dim <= maximum && dim % group == 0;
}

inline bool fits(uint32_t value, unsigned bits) {
    const uint32_t midpoint = uint32_t{1} << (bits - 1);
    return value + midpoint < 2 * midpoint;
}

class Basis {
public:
    void record(std::span<const float> row, size_t offset) {
        if (row.size() < 32 || row.size() > maximum) return;
        for (size_t i = 0; i < row.size(); ++i) anchor_[i] = std::bit_cast<uint32_t>(row[i]);
        offset_ = offset;
        dim_ = row.size();
    }

    void relocated() {
        if (offset_) ++offset_;
    }

    bool append(std::string& packed, std::span<const float> row, unsigned width, unsigned budget) const {
        if (!offset_ || row.size() != dim_ || (width != 2 && width != 3) || budget > max_escapes) return false;
        const uint32_t sign = 1u << (8 * width - 1);
        const uint32_t mask = 2 * sign - 1;
        std::array<char, 3*maximum> code;
        std::array<char, maximum/8> escaped{};
        std::array<uint32_t, max_escapes> literal;
        unsigned misses = 0;
        for (size_t i = 0; i < row.size(); ++i) {
            const uint32_t original = std::bit_cast<uint32_t>(row[i]);
            uint32_t delta = original - anchor_[i];
            if ((delta + sign) > mask) {
                if (misses == budget) return false;
                escaped[i/8] |= 1u << (i%8);
                literal[misses++] = original;
                delta = 0;
            }
            std::memcpy(code.data() + width * i, &delta, width);
        }
        const size_t bitmap = misses ? (row.size() + 7) / 8 : 0;
        const auto size = static_cast<uint16_t>(header + width * row.size() + bitmap + 4 * misses);
        if (size + 24 > 4 * row.size()) return false;
        packed.append(reinterpret_cast<const char*>(&size), sizeof(size));
        packed.push_back(static_cast<char>(width));
        packed.push_back(static_cast<char>(tag));
        packed.append(4, '\0');
        packed.push_back(static_cast<char>(misses));
        packed.append(code.data(), width * row.size());
        if (misses) {
            packed.append(escaped.data(), bitmap);
            packed.append(reinterpret_cast<const char*>(literal.data()), 4 * misses);
        }
        return true;
    }

    bool append_split(std::string& packed, std::span<const float> row, unsigned group) const {
        if (!offset_ || row.size() != dim_ || !can_split(dim_, group)) return false;
        const size_t blocks = dim_ / group;
        const size_t map_bytes = (blocks + 3) / 4;
        std::array<uint8_t, maximum / 16> widths{};
        std::array<uint32_t, maximum> values;
        size_t payload = 0;
        for (size_t block = 0; block < blocks; ++block) {
            const size_t start = block * group;
            unsigned width = 1;
            for (size_t i = start; i < start + group; ++i) {
                const uint32_t delta = std::bit_cast<uint32_t>(row[i]) - anchor_[i];
                values[i] = delta;
                width = std::max(width, fits(delta, 8) ? 1U : fits(delta, 16) ? 2U : fits(delta, 24) ? 3U : 4U);
            }
            widths[block / 4] |= (width - 1) << (2 * (block % 4));
            payload += width * group;
        }
        const size_t length = split_header + map_bytes + payload;
        if (length + 24 > 4 * dim_ || length + 8 > header + 3 * dim_) return false;
        const auto size = static_cast<uint16_t>(length);
        packed.append(reinterpret_cast<const char*>(&size), sizeof(size));
        packed.push_back(static_cast<char>(group));
        packed.push_back(static_cast<char>(split_tag));
        packed.append(4, '\0');
        packed.append(reinterpret_cast<const char*>(widths.data()), map_bytes);
        const size_t start = packed.size();
        packed.resize(start + payload);
        char* write = packed.data() + start;
        for (size_t block = 0; block < blocks; ++block) {
            const unsigned width = 1 + ((widths[block / 4] >> (2 * (block % 4))) & 3);
            for (size_t i = block * group; i < (block+1) * group; ++i) {
                std::memcpy(write, values.data() + i, width);
                write += width;
            }
        }
        return true;
    }

    bool point(std::string& packed, size_t current) const {
        if (current <= offset_ || current - offset_ > UINT32_MAX) return false;
        const auto distance = static_cast<uint32_t>(current - offset_);
        std::memcpy(packed.data() + 4, &distance, sizeof(distance));
        return true;
    }

private:
    size_t offset_ = 0;
    size_t dim_ = 0;
    std::array<uint32_t, maximum> anchor_;
};

#if defined(__x86_64__)
inline const bool avx2 = __builtin_cpu_supports("avx2");

template<unsigned Width>
[[gnu::target("avx2")]]
inline size_t decode_avx2(const char* anchor, const char* code, size_t dim, float* dest) {
    const auto shuffle = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,1,2,2,3,4,5,5,6,7,8,8,9,10,11,11));
    size_t i = 0;
    for (; i + (Width == 3 ? 10 : 8) <= dim; i += 8) {
        __m256i delta;
        if constexpr (Width == 2) {
            delta = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code + 2 * i)));
        } else {
            const char* at = code + 3*i;
            const auto halves = _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at + 12)),
                                               _mm_loadu_si128(reinterpret_cast<const __m128i*>(at)));
            delta = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_shuffle_epi8(halves, shuffle), 8), 8);
        }
        const auto origin = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(anchor+4*i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest+i), _mm256_add_epi32(origin, delta));
    }
    return i;
}
#endif

template<unsigned Width>
inline bool decode(const char* data, size_t dim, float* dest, bool use_simd = true) {
    const size_t distance = read<uint32_t>(data+4);
    const char* anchor = data - distance;
    const char* code = data + header;
    const unsigned outliers = static_cast<uint8_t>(data[8]);
    size_t i = 0;
#if defined(__x86_64__)
    if (use_simd && avx2) i = decode_avx2<Width>(anchor, code, dim, dest);
#endif
    const uint32_t sign = 1u << (8*Width-1);
    for (; i < dim; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, code + Width*i, Width);
        const uint32_t delta = (bits ^ sign) - sign;
        dest[i] = std::bit_cast<float>(read<uint32_t>(anchor+4*i) + delta);
    }
    if (!outliers) return true;
    const char* bitmap = code + Width * dim;
    const char* literals = bitmap + (dim+7)/8;
    unsigned used = 0;
    for (size_t offset = 0; offset < dim; offset += 8) {
        unsigned bits = static_cast<uint8_t>(bitmap[offset/8]);
        if (dim-offset < 8 && bits >> (dim-offset)) return false;
        while (bits) {
            const unsigned lane = std::countr_zero(bits);
            if (used == outliers) return false;
            std::memcpy(&dest[offset+lane], literals + 4 * used++, sizeof(float));
            bits &= bits - 1;
        }
    }
    return used == outliers;
}

inline bool restore(const char* data, size_t dim, float* out, bool use_simd = true) {
    return data[2] == 2 ? decode<2>(data, dim, out, use_simd)
                        : decode<3>(data, dim, out, use_simd);
}

inline unsigned split_width(const char* map, size_t block) {
    return 1 + ((static_cast<uint8_t>(map[block / 4]) >> (2 * (block % 4))) & 3);
}

template<unsigned Width>
inline void split_scalar(const char* anchor, const char* code, unsigned group, float* dest) {
    for (unsigned i = 0; i < group; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, code + Width * i, Width);
        constexpr uint32_t sign = uint32_t{1} << (8 * Width - 1);
        dest[i] = std::bit_cast<float>(read<uint32_t>(anchor + 4 * i) + ((bits ^ sign) - sign));
    }
}

#if defined(__x86_64__)
template<unsigned Width>
[[gnu::target("avx2")]]
inline void split_avx2(const char* anchor, const char* code, unsigned group, float* dest) {
    const auto shuffle24 = _mm256_set_m128i(
        _mm_setr_epi8(4,5,6,6, 7,8,9,9, 10,11,12,12, 13,14,15,15),
        _mm_setr_epi8(0,1,2,2, 3,4,5,5, 6,7,8,8, 9,10,11,11));
    for (unsigned i = 0; i < group; i += 8) {
        const char* at = code + Width * i;
        __m256i delta;
        if constexpr (Width == 1) {
            delta = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(at)));
        } else if constexpr (Width == 2) {
            delta = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at)));
        } else if constexpr (Width == 3) {
            // Two overlapping loads stay within the 24-byte payload.
            const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(at));
            const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(at + 8));
            const auto packed = _mm256_shuffle_epi8(_mm256_set_m128i(high, low), shuffle24);
            delta = _mm256_srai_epi32(_mm256_slli_epi32(packed, 8), 8);
        } else {
            delta = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at));
        }
        const auto base = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(anchor + 4 * i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + i), _mm256_add_epi32(base, delta));
    }
}
#endif

template<unsigned Width>
inline void split_block(const char* anchor, const char* code, unsigned group, float* dest, bool simd) {
#if defined(__x86_64__)
    if (simd && group >= 8 && avx2) {
        split_avx2<Width>(anchor, code, group, dest);
        return;
    }
#endif
    split_scalar<Width>(anchor, code, group, dest);
}

inline void restore_split(const char* data, size_t dim, float* dest, bool use_simd = true) {
    const auto group = static_cast<uint8_t>(data[2]);
    const auto* anchor = data - read<uint32_t>(data + 4);
    const auto* map = data + split_header;
    const auto* code = map + (dim / group + 3) / 4;
    for (size_t i = 0; i < dim; i += group) {
        const auto width = split_width(map, i / group);
        const char* base = anchor + 4 * i;
        switch (width) {
            case 1: split_block<1>(base, code, group, dest + i, use_simd); break;
            case 2: split_block<2>(base, code, group, dest + i, use_simd); break;
            case 3: split_block<3>(base, code, group, dest + i, use_simd); break;
            case 4: split_block<4>(base, code, group, dest + i, use_simd); break;
        }
        code += group * width;
    }
}

inline bool valid_anchor(const char* data, size_t dim, const char* first) {
    return first && first < data && static_cast<size_t>(data - first) >= 4 * dim &&
           static_cast<size_t>(data - first) == read<uint32_t>(data + 4);
}

inline bool valid_split(const char* data, size_t row_size, size_t dim, const char* first) {
    if (row_size < split_header || !valid_anchor(data, dim, first)) return false;
    const auto group = static_cast<uint8_t>(data[2]);
    if (!can_split(dim, group)) return false;
    const size_t blocks = dim / group;
    size_t size = split_header + (blocks + 3) / 4;
    const auto recorded = read<uint16_t>(data);
    if (size > recorded || recorded > row_size) return false;
    for (size_t block = 0; block < blocks; ++block)
        size += group * split_width(data + split_header, block);
    if (size != recorded) return false;
    std::array<float, maximum> values;
    restore_split(data, dim, values.data());
    for (size_t i = 0; i < dim; ++i) if (!std::isfinite(values[i])) return false;
    return true;
}

inline bool valid(const char* data, size_t row_size, size_t dim, const char* first) {
    if (row_size < header || dim < 32 || dim > maximum || !valid_anchor(data, dim, first)) return false;
    const auto width = static_cast<uint8_t>(data[2]);
    const auto n = static_cast<uint8_t>(data[8]);
    const auto size = read<uint16_t>(data);
    const size_t expected = header + width*dim + (n ? (dim+7)/8 + 4*n : 0);
    if ((width != 2 && width != 3) || n > max_escapes || size != expected || size > row_size)
        return false;
    std::array<float, maximum> values;
    if (!restore(data, dim, values.data())) return false;
    for (size_t i = 0; i < dim; ++i) if (!std::isfinite(values[i])) return false;
    return true;
}

}  // namespace batch_delta
