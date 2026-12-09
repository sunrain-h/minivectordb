#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MVDB_WAL_PACK_SIMD
#define MVDB_WAL_PACK_SIMD 1
#endif

#if defined(__x86_64__) && MVDB_WAL_PACK_SIMD
#include <immintrin.h>
#endif

#ifndef MVDB_WAL_PACK_BITS
#define MVDB_WAL_PACK_BITS 2
#endif

#ifndef MVDB_WAL_PACK_MIN_SAVE
#define MVDB_WAL_PACK_MIN_SAVE 24
#endif

#include "storage_fixed16.hpp"
#include "fixed24.hpp"
#include "fixed_narrow.hpp"
#include "packed_tile.hpp"
#include "batch_delta.hpp"
#include "column_for.hpp"

#ifndef MVDB_WAL_FIXED_SCALE
#define MVDB_WAL_FIXED_SCALE 10000
#endif
#ifndef MVDB_WAL_FIXED_ESCAPES
#define MVDB_WAL_FIXED_ESCAPES 8
#endif
#ifndef MVDB_WAL_FIXED_PROBE
#define MVDB_WAL_FIXED_PROBE 0
#endif

namespace compact_vector {

inline constexpr unsigned fixed16_tag = 5;


inline constexpr uint64_t tag = uint64_t{1} << 63;
inline constexpr size_t max_dimensions = 128;
inline constexpr size_t min_dimensions = 32;
inline constexpr size_t header_bytes = 4;
using Scratch = std::array<float, max_dimensions>;

struct Row {
    const char* data;
    bool packed;
};

inline Row from_offset(const char* base, uint64_t offset) {
    return {base + (offset & ~tag), (offset & tag) != 0};
}

inline uint8_t byte(const char* data) { return static_cast<uint8_t>(*data); }

inline size_t packed_size(const char* data) {
    uint16_t size;
    std::memcpy(&size, data, sizeof(size));
    return size;
}

inline size_t stored_size(Row row, size_t dim) {
    return row.packed ? packed_size(row.data) : dim * sizeof(float);
}

inline bool can_pack(size_t dim) {
    return dim >= min_dimensions && dim <= max_dimensions;
}

inline unsigned extract_code(const char* codes, unsigned width, size_t i) {
    const size_t bit = i * width;
    const unsigned shift = bit % 8;
    unsigned value = byte(codes + bit / 8) >> shift;
    if (shift + width > 8) value |= unsigned(byte(codes + bit / 8 + 1)) << (8 - shift);
    return value & ((1u << width) - 1);
}

// A row stores the float sign and mantissa as 24 bits, followed by a
// fixed-width exponent-delta array and literal exponents for escaped codes.
// No numerical conversion is performed by either the encoder or decoder.
template<unsigned Width>
inline bool append_exponent(std::string& out, const std::vector<float>& vector) {
    static_assert(Width > 0 && Width <= 4);
    const size_t dim = vector.size();
    if (!can_pack(dim)) return false;
    unsigned base = 0;
    for (float v : vector) base = std::max(base, (std::bit_cast<uint32_t>(v) >> 23) & 255u);
    if (base == 255) return false;
    constexpr unsigned width = Width;
    constexpr unsigned escape = (1u << width) - 1;
    const size_t code_bytes = (dim * width + 7) / 8;
    size_t literals = 0;
    bool uniform = true;
    for (float v : vector) {
        const unsigned delta = base - ((std::bit_cast<uint32_t>(v) >> 23) & 255u);
        literals += delta >= escape;
        uniform &= delta == 0;
    }
    const size_t size = header_bytes + 3 * dim + (uniform ? 0 : code_bytes + literals);
    if (size >= dim * sizeof(float) || size + MVDB_WAL_PACK_MIN_SAVE > dim * sizeof(float)) return false;

    const size_t start = out.size();
    out.resize(start + size);
    char* const buffer = out.data() + start;
    const auto encoded_size = static_cast<uint16_t>(size);
    std::memcpy(buffer, &encoded_size, sizeof(encoded_size));
    buffer[2] = static_cast<char>(base);
    buffer[3] = static_cast<char>(uniform ? 0 : width);
    char* mantissas = buffer + header_bytes;
    char* const codes = mantissas + dim * 3;
    char* literal = codes + (uniform ? 0 : code_bytes);
    for (size_t i = 0; i < dim; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(vector[i]);
        const uint32_t sign_mantissa = (bits & 0x7fffff) | ((bits >> 8) & 0x800000);
        mantissas[0] = static_cast<char>(sign_mantissa);
        mantissas[1] = static_cast<char>(sign_mantissa >> 8);
        mantissas[2] = static_cast<char>(sign_mantissa >> 16);
        mantissas += 3;
        if (uniform) continue;
        const unsigned exponent = (bits >> 23) & 255u;
        const unsigned delta = base - exponent;
        const unsigned code = std::min(delta, escape);
        if (code == escape) *literal++ = static_cast<char>(exponent);
        const size_t bit = i * width;
        const unsigned shift = bit % 8;
        codes[bit / 8] = static_cast<char>(byte(codes + bit / 8) | (code << shift));
        if (shift + width > 8) codes[bit / 8 + 1] = static_cast<char>(code >> (8 - shift));
    }
    return true;
}

inline bool append_packed(std::string& out, const std::vector<float>& vector) {
    static_assert(MVDB_WAL_PACK_BITS >= 0 && MVDB_WAL_PACK_BITS <= 4);
    const size_t dim = vector.size();
    if (!can_pack(dim)) return false;

#if MVDB_WAL_FIXED_SCALE
    fixed16::Packed packed;
    const auto packed_size = fixed16::encode(vector, {MVDB_WAL_FIXED_SCALE, MVDB_WAL_FIXED_ESCAPES,
                                                      MVDB_WAL_FIXED_PROBE}, packed);
    if (packed_size && packed_size + header_bytes + MVDB_WAL_PACK_MIN_SAVE < dim * sizeof(float)) {
        const auto size = static_cast<uint16_t>(packed_size + header_bytes);
        out.append(reinterpret_cast<const char*>(&size), sizeof(size));
        out.push_back(0);
        out.push_back(static_cast<char>(fixed16_tag));
        out.append(reinterpret_cast<const char*>(packed.data()), packed_size);
        return true;
    }
#endif
    if (fixed_narrow::append(out, vector)) return true;
#if MVDB_WAL_PACK_BITS
    return append_exponent<MVDB_WAL_PACK_BITS>(out, vector);
#else
    return false;
#endif
}

inline bool append(std::string& out, const std::vector<float>& vector) {
    if (append_packed(out, vector)) return true;
    out.append(reinterpret_cast<const char*>(vector.data()), vector.size() * sizeof(float));
    return false;
}

inline bool valid(const char* data, size_t row_size, size_t dim,const char* first=nullptr) {
    if (dim < min_dimensions || dim > max_dimensions || row_size < header_bytes) return false;
    const size_t size = packed_size(data);
    const unsigned base = byte(data + 2);
    const unsigned width = byte(data + 3);
    if (base == 255 || size < header_bytes || size > row_size || size >= dim * sizeof(float)) return false;
    if (width == fixed16_tag) {
        Scratch scratch;
        const auto* payload = reinterpret_cast<const std::byte*>(data + header_bytes);
        return fixed16::decode({payload, size - header_bytes}, {scratch.data(), dim});
    }
    if (width == fixed24::format) return fixed24::valid(data, row_size, dim);
    if (width == fixed_narrow::format) return fixed_narrow::valid(data, row_size, dim);
    if (width == batch_delta::tag) return batch_delta::valid(data,row_size,dim,first);
    if (width == batch_delta::split_tag) return batch_delta::valid_split(data,row_size,dim,first);
    if (width > 4) return false;
    const size_t prefix = header_bytes + 3 * dim + (dim * width + 7) / 8;
    if (size < prefix) return false;
    if (width == 0) return size == prefix;
    const unsigned escape = (1u << width) - 1;
    const char* const codes = data + header_bytes + 3 * dim;
    const char* literal = data + prefix;
    for (size_t i = 0; i < dim; ++i) {
        const unsigned code = extract_code(codes, width, i);
        if (code == escape) {
            if (literal == data + size || byte(literal++) == 255) return false;
        } else if (code > base) return false;
    }
    return literal == data + size;
}

template <unsigned Width>
inline void decode(const char* data, size_t dim, unsigned base, Scratch& scratch,
                   size_t first = 0, const char* literal = nullptr) {
    const char* mantissas = data + header_bytes + 3 * first;
    const char* const codes = data + header_bytes + 3 * dim;
    if (!literal) literal = codes + (dim * Width + 7) / 8;
    constexpr unsigned escape = (1u << Width) - 1;
    for (size_t i = first; i < dim; ++i) {
        const uint32_t sign_mantissa = uint32_t(byte(mantissas)) |
            (uint32_t(byte(mantissas + 1)) << 8) | (uint32_t(byte(mantissas + 2)) << 16);
        mantissas += 3;
        unsigned exponent = base;
        if constexpr (Width > 0) {
            const unsigned code = extract_code(codes, Width, i);
            exponent = code == escape ? byte(literal++) : base - code;
        }
        const uint32_t bits = ((sign_mantissa & 0x800000) << 8) |
            (exponent << 23) | (sign_mantissa & 0x7fffff);
        scratch[i] = std::bit_cast<float>(bits);
    }
}

#if defined(__x86_64__) && MVDB_WAL_PACK_SIMD
inline const bool avx2_decoder = __builtin_cpu_supports("avx2");

template <unsigned Width>
__attribute__((target("avx2")))
inline void decode_avx2(const char* data, size_t dim, unsigned base, Scratch& scratch) {
    static_assert(Width >= 1 && Width <= 4);
    const char* const mantissas = data + header_bytes;
    const char* const codes = mantissas + 3 * dim;
    const char* literal = codes + (dim * Width + 7) / 8;
    const auto unpack = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    const auto shuffle = _mm256_broadcastsi128_si256(unpack);
    const auto shifts = _mm256_setr_epi32(0, Width, 2 * Width, 3 * Width,
                                         4 * Width, 5 * Width, 6 * Width, 7 * Width);
    const auto escape = _mm256_set1_epi32((1u << Width) - 1);
    const auto base_exp = _mm256_set1_epi32(base);
    const auto sign_mask = _mm256_set1_epi32(0x800000);
    const auto fraction_mask = _mm256_set1_epi32(0x7fffff);
    const auto exponent_mask = _mm256_set1_epi32(255);
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        uint32_t code_word = 0;
        std::memcpy(&code_word, codes + (i / 8) * Width, Width);
        const auto deltas = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32(code_word), shifts), escape);
        const auto exponents = _mm256_and_si256(_mm256_sub_epi32(base_exp, deltas), exponent_mask);
        // The four unused load bytes lie in the remaining mantissas or
        // exponent code array, which has at least four bytes for a packed row.
        const char* begin = mantissas + 3 * i;
        const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(begin));
        const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(begin + 12));
        const auto fields = _mm256_shuffle_epi8(_mm256_set_m128i(high, low), shuffle);
        const auto sign = _mm256_slli_epi32(_mm256_and_si256(fields, sign_mask), 8);
        const auto fraction = _mm256_and_si256(fields, fraction_mask);
        const auto raw = _mm256_or_si256(_mm256_or_si256(sign, fraction), _mm256_slli_epi32(exponents, 23));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(scratch.data() + i), raw);
        auto escaped = static_cast<unsigned>(_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_cmpeq_epi32(deltas, escape))));
        while (escaped) {
            const unsigned lane = std::countr_zero(escaped);
            escaped &= escaped - 1;
            const auto bits = (std::bit_cast<uint32_t>(scratch[i + lane]) & ~0x7f800000u) |
                              (uint32_t(byte(literal++)) << 23);
            scratch[i + lane] = std::bit_cast<float>(bits);
        }
    }
    if (i < dim) decode<Width>(data, dim, base, scratch, i, literal);
}
#endif

template <unsigned Width>
inline void decode_dispatch(const char* data, size_t dim, unsigned base, Scratch& scratch) {
#if defined(__x86_64__) && MVDB_WAL_PACK_SIMD
    if constexpr (Width > 0) {
        if (avx2_decoder) {
            decode_avx2<Width>(data, dim, base, scratch);
            return;
        }
    }
#endif
    decode<Width>(data, dim, base, scratch);
}

inline const char* vector_data(Row row, size_t dim, Scratch& scratch) {
    if (!row.packed) return row.data;
    const unsigned base = byte(row.data + 2);
    switch (byte(row.data + 3)) {
        case 0: decode_dispatch<0>(row.data, dim, base, scratch); break;
        case 1: decode_dispatch<1>(row.data, dim, base, scratch); break;
        case 2: decode_dispatch<2>(row.data, dim, base, scratch); break;
        case 3: decode_dispatch<3>(row.data, dim, base, scratch); break;
        case 4: decode_dispatch<4>(row.data, dim, base, scratch); break;
        case fixed16_tag: {
            const auto* payload = reinterpret_cast<const std::byte*>(row.data + header_bytes);
            if (!fixed16::decode({payload, packed_size(row.data) - header_bytes}, {scratch.data(), dim}))
                throw std::runtime_error("bad fixed-point vector");
            break;
        }
        case fixed24::format:
            fixed24::decode(row.data, dim, scratch.data());
            break;
        case fixed_narrow::format:
            fixed_narrow::decode(row.data, dim, scratch.data());
            break;
        case batch_delta::tag:
            if (!batch_delta::restore(row.data,dim,scratch.data()))
                throw std::runtime_error("bad batch-delta vector");
            break;
        case batch_delta::split_tag:
            batch_delta::restore_split(row.data, dim, scratch.data());
            break;
        case column_for::tag:
            column_for::decode(row.data, dim, scratch.data());
            break;
        case packed_tile::tag:
            packed_tile::decode(row.data,scratch.data());
            break;
        default: throw std::runtime_error("bad packed vector width");
    }
    return reinterpret_cast<const char*>(scratch.data());
}

}  // namespace compact_vector
