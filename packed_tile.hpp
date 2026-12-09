#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <stdexcept>

#include "fixed_narrow.hpp"
#include "tile_simd.hpp"
#include <cmath>
#include <limits>

namespace packed_tile {

inline constexpr size_t dimension = 128;
inline constexpr size_t lanes = 8;
inline constexpr uint8_t tag = 9;
inline constexpr size_t reference_bytes = 9;
inline constexpr size_t norm_bytes = 64;
inline constexpr unsigned tuned_flag = 128;
inline constexpr size_t previous_norm_bytes = lanes*sizeof(int32_t);
inline constexpr size_t code_norm_at = lanes * sizeof(int32_t);
inline constexpr size_t error_at = code_norm_at+lanes*sizeof(uint16_t);
inline constexpr size_t code_bytes = lanes * dimension;
inline constexpr std::array<int,3> scales{10000,100000,1000000};
inline constexpr std::array<int,3> steps{128,1024,8192};
inline constexpr std::array<unsigned,3> extra_bits{0,2,5};
inline constexpr unsigned invalid_mode = scales.size();
using Numerators = std::array<int32_t,dimension>;

template<class T>
inline T read(const char* data) {
    T value;
    std::memcpy(&value,data,sizeof(value));
    return value;
}

inline size_t remainder_bytes(unsigned mode) {
    if (mode == 0) return dimension*7/8;
    return dimension + (dimension / 8)*extra_bits[mode];
}

inline bool valid_mode(unsigned mode) {
    return (mode & ~tuned_flag) < invalid_mode;
}

inline size_t prefix_bytes(unsigned mode) {
    return mode & tuned_flag ? norm_bytes : previous_norm_bytes;
}

inline size_t block_bytes(unsigned mode) {
    return prefix_bytes(mode) + code_bytes + lanes*remainder_bytes(mode & ~tuned_flag);
}

inline bool is_tiled(const char* data) {
    return static_cast<uint8_t>(data[3]) == tag;
}

inline unsigned mode(const char* data) { return static_cast<uint8_t>(data[2]); }
inline unsigned lane(const char* data) { return static_cast<uint8_t>(data[8]); }
inline const char* block(const char* data) { return data - read<uint32_t>(data + 4); }

inline unsigned identify(const char* encoded) {
    const auto format = static_cast<uint8_t>(encoded[3]);
    if (format == 5 && read<uint16_t>(encoded + 4) == scales[0] &&
        read<uint16_t>(encoded + 6) == 0) return 0;
    if (format == fixed_narrow::format && mode(encoded) < 2)
        return 1+mode(encoded);
    return invalid_mode;
}

inline void read_numerators(const char* data, unsigned mode, Numerators& result) {
    if (mode == 0) {
        for (size_t d=0; d<dimension; ++d) result[d] = read<int16_t>(data+8+2*d);
    } else {
        const auto* low = data + fixed_narrow::header_size;
        const auto* hi = low + 2 * dimension;
        if (mode == 1) {
            for (size_t d=0; d<dimension;++d) result[d] = fixed_narrow::code_at<2>(low,hi,d);
        } else {
            for (size_t d=0; d<dimension;++d) result[d] = fixed_narrow::code_at<5>(low,hi,d);
        }
    }
}

inline bool pack(char* tile, unsigned mode, unsigned lane, const Numerators& integers) {
    const int step = steps[mode];
    const unsigned bits = extra_bits[mode];
    auto* const hot = tile + norm_bytes;
    auto* const low = hot + code_bytes + lane*remainder_bytes(mode);
    auto* const hi = low + (mode ? dimension : dimension*7/8);
    int32_t sum = 0;
    int32_t norm = 0;
    int64_t ideal_norm = 0;
    int64_t ideal_error = 0;
    for (size_t start=0;start<dimension;start+=8) {
        uint64_t high_bits = 0;
        for (size_t k=0;k<8;++k) {
            const auto pos = start+k;
            const int x = integers[pos]+step/2;
            const unsigned r = static_cast<uint32_t>(x) & (step-1);
            const int coarse = (x-static_cast<int>(r))/step;
            if (coarse < -127 || coarse > 127) return false;
            hot[(pos/4)*(4*lanes) + lane*4 + pos%4] = static_cast<char>(coarse);
            if (mode) {
                low[pos] = static_cast<char>(r);
                high_bits |= (uint64_t(r)>>8) << (bits*k);
            } else {
                high_bits |= uint64_t(r) << (7*k);
            }
            norm += coarse*coarse;
            sum += coarse;
            ideal_norm += int64_t(integers[pos])*integers[pos];
            const auto error = int32_t(r)-step/2;
            ideal_error += int64_t(error)*error;
        }
        if (bits) std::memcpy(hi+(start/8)*bits,&high_bits,bits);
        else std::memcpy(low+(start/8)*7,&high_bits,7);
    }
    // Sum of exact ideal squares fits in binary64. Scale and round
    // the ideal norm downward. Two whole units cover binary32 conversion
    // for all supported normalized coordinates (absolute value <= 128).
    const auto adjusted = static_cast<int32_t>(ideal_norm/(step*step))-2+256*sum;
    const auto code_norm = static_cast<uint16_t>(std::ceil(std::sqrt(double(norm))));
    constexpr double slack=256*std::numeric_limits<float>::epsilon();
    const auto error_upper = static_cast<uint8_t>(
        std::ceil(16*(std::sqrt(double(ideal_error))/step+std::sqrt(double(dimension))*slack)));
    std::memcpy(tile+lane*sizeof(adjusted),&adjusted,sizeof(adjusted));
    std::memcpy(tile+code_norm_at+lane*sizeof(code_norm),&code_norm,sizeof(code_norm));
    tile[error_at+lane] = static_cast<char>(error_upper);
    return true;
}

inline void link(std::string& output, size_t block_offset, unsigned mode, unsigned lane) {
    const auto reference = static_cast<uint32_t>(output.size()-block_offset);
    const uint16_t len = reference_bytes;
    output.append(reinterpret_cast<const char*>(&len),sizeof(len));
    output.push_back(static_cast<char>(mode));
    output.push_back(static_cast<char>(tag));
    output.append(reinterpret_cast<const char*>(&reference),sizeof(reference));
    output.push_back(static_cast<char>(lane));
}

inline bool valid(const char* row, size_t length, unsigned expected_mode, const char* begin, const char* end) {
    if (length < reference_bytes || read<uint16_t>(row) != reference_bytes || !is_tiled(row)
        || mode(row) != expected_mode || lane(row) >= lanes) return false;
    const size_t back = read<uint32_t>(row+4);
    const auto bytes = block_bytes(expected_mode);
    if (back > static_cast<size_t>(row-begin) || back < static_cast<size_t>(row-end) + bytes)
        return false;
    return static_cast<size_t>(block(row)-begin) % bytes == 0;
}

template<unsigned Mode>
inline void unpack(const char* data,float* out) {
    const auto* hot = block(data)+prefix_bytes(mode(data));
    const unsigned row = lane(data);
    const auto* low = hot+code_bytes+row*remainder_bytes(Mode);
    const auto* high = low+(Mode ? dimension : dimension*7/8);
#if defined(__x86_64__)
    if (tile_simd::enabled()) {
        tile_simd::decode<Mode>(hot+row*4,low,high,out);
        return;
    }
#endif
    const double reciprocal = 1.0/scales[Mode];
    constexpr unsigned bits = extra_bits[Mode];
    constexpr int step = steps[Mode];
    for (size_t start=0;start<dimension;start+=8) {
        uint64_t upper = 0;
        if constexpr (bits > 0) std::memcpy(&upper,high+start/8*bits,bits);
        else std::memcpy(&upper,low+start/8*7,7);
        for (size_t k=0;k<8;++k) {
            const auto pos = start+k;
            const int c = static_cast<int8_t>(hot[(pos/4)*(4*lanes)+4*row+pos%4]);
            const auto r = [&] {
                if constexpr (!Mode) return unsigned((upper>>(7*k)) & 127u);
                return static_cast<uint8_t>(low[pos]) + unsigned((upper >> (k*bits)) & ((1u<<bits)-1))*256;
            }();
            out[pos] = static_cast<float>(double(c*step + static_cast<int>(r) - step/2)*reciprocal);
        }
    }
}

inline void decode(const char* vector,float* output) {
    switch (mode(vector) & ~tuned_flag) {
        case 0: unpack<0>(vector,output); break;
        case 1: unpack<1>(vector,output); break;
        case 2: unpack<2>(vector,output); break;
        default: throw std::runtime_error("invalid tile encoding");
    }
}

}  // namespace packed_tile
