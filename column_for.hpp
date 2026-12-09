#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace column_for {

inline constexpr uint8_t tag = 11;
inline constexpr size_t maximum = 128;
inline constexpr size_t row_header = 8;
// A 32-bit refill can read at most three bytes beyond the last live bit.
inline constexpr size_t padding = 3;

inline bool supported(size_t dim) { return dim >= 32 && dim <= maximum; }

template<typename T>
inline T read(const char* bytes) {
    T result;
    std::memcpy(&result, bytes, sizeof(result));
    return result;
}

inline uint32_t ordered(uint32_t bits) {
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

inline uint32_t original(uint32_t key) {
    return key & 0x80000000u ? key ^ 0x80000000u : ~key;
}

inline size_t descriptor_bytes(size_t dim) { return 5 * dim; }

class Plan {
public:
    Plan(size_t dim, unsigned group) : dim_(dim), group_(group) {
        std::fill_n(lower_.begin(), dim_, UINT32_MAX);
        std::fill_n(upper_.begin(), dim_, 0);
    }

    void observe(const char* vector) {
        for (size_t dim = 0; dim < dim_; ++dim) {
            const uint32_t key = ordered(read<uint32_t>(vector + 4 * dim));
            lower_[dim] = std::min(lower_[dim], key);
            upper_[dim] = std::max(upper_[dim], key);
        }
    }

    size_t row_bytes() {
        unsigned bits = 0;
        for (size_t from = 0; from < dim_; from += group_) {
            const size_t to = std::min(dim_, from + group_);
            unsigned width = 0;
            for (size_t dim = from; dim < to; ++dim)
                width = std::max(width, static_cast<unsigned>(std::bit_width(upper_[dim] - lower_[dim])));
            std::fill(widths_.begin() + from, widths_.begin() + to, width);
            bits += width * (to - from);
        }
        return row_size_ = row_header + (bits + 7) / 8 + padding;
    }

    void append_descriptor(std::string& out) const {
        out.append(reinterpret_cast<const char*>(widths_.data()), dim_);
        out.append(reinterpret_cast<const char*>(lower_.data()), 4 * dim_);
    }

    void append_row(std::string& out, size_t descriptor, const char* vector) const {
        const size_t at = out.size();
        const auto distance = static_cast<uint32_t>(at - descriptor);
        const auto size = static_cast<uint16_t>(row_size_);
        out.resize(at + size, '\0');
        char* row = out.data() + at;
        std::memcpy(row, &size, sizeof(size));
        row[3] = static_cast<char>(tag);
        std::memcpy(row + 4, &distance, sizeof(distance));
        char* next = row + row_header;
        uint64_t scratch = 0;
        unsigned used = 0;
        for (size_t dim = 0; dim < dim_; ++dim) {
            const uint32_t key = ordered(read<uint32_t>(vector + 4 * dim));
            scratch |= uint64_t(key - lower_[dim]) << used;
            used += widths_[dim];
            if (used >= 32) {
                const auto word = static_cast<uint32_t>(scratch);
                std::memcpy(next, &word, sizeof(word));
                next += sizeof(word);
                scratch >>= 32;
                used -= 32;
            }
        }
        std::memcpy(next, &scratch, (used + 7) / 8);
    }

private:
    size_t dim_;
    unsigned group_;
    size_t row_size_ = 0;
    std::array<uint32_t, maximum> lower_;
    std::array<uint32_t, maximum> upper_;
    std::array<uint8_t, maximum> widths_;
};

inline size_t reference_size(const char* descriptor, size_t dim) {
    unsigned bits = 0;
    for (size_t i = 0; i < dim; ++i) {
        const auto width = static_cast<uint8_t>(descriptor[i]);
        if (width > 32) return 0;
        bits += width;
    }
    const size_t size = row_header + (bits + 7) / 8 + padding;
    return size < dim * sizeof(float) ? size : 0;
}

inline void decode(const char* row, size_t dim, float* out) {
    const char* widths = row - read<uint32_t>(row + 4);
    const char* lower = widths + dim;
    const char* next = row + row_header;
    uint64_t scratch = 0;
    unsigned filled = 0;
    for (size_t i = 0; i < dim; ++i) {
        const auto width = static_cast<uint8_t>(widths[i]);
        if (filled < width) {
            scratch |= uint64_t(read<uint32_t>(next)) << filled;
            next += sizeof(uint32_t);
            filled += 32;
        }
        const auto mask = static_cast<uint32_t>((uint64_t{1} << width) - 1);
        const uint32_t word = read<uint32_t>(lower + 4 * i) + (static_cast<uint32_t>(scratch) & mask);
        out[i] = std::bit_cast<float>(original(word));
        scratch >>= width;
        filled -= width;
    }
}

inline bool valid(const char* row, size_t bytes, size_t dim, size_t expected, const char* descriptor, bool replaying) {
    if (bytes < expected || row[2] != 0 || static_cast<uint8_t>(row[3]) != tag ||
        read<uint16_t>(row) != expected || static_cast<size_t>(row - descriptor) != read<uint32_t>(row + 4))
        return false;
    if (replaying) {
        std::array<float, maximum> values;
        decode(row, dim, values.data());
        for (size_t i = 0; i < dim; ++i) if (!std::isfinite(values[i])) return false;
    }
    return true;
}

}  // namespace column_for
