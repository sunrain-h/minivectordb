#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "compact_vector.hpp"

namespace disk_gate {

inline constexpr unsigned max_samples = 16;

struct Settings {
    unsigned samples;
    unsigned minimum_percent;
    unsigned delta_width;
    unsigned delta_escapes;
    unsigned delta_group;
    unsigned exponent_bits;
};

inline unsigned read_parameter(const char* name, unsigned fallback, unsigned hi) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    const std::string_view text(value);
    unsigned parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    return error == std::errc{} && end == text.data() + text.size() ? std::min(parsed, hi) : fallback;
}

inline Settings settings() {
    static const Settings result{
        read_parameter("MVDB_LAB_DISK_GATE_SAMPLES", 4, max_samples),
        std::max(1U, read_parameter("MVDB_LAB_DISK_GATE_MIN", 50, 100)),
        read_parameter("MVDB_LAB_DELTA_WIDTH", 0, 3),
        read_parameter("MVDB_LAB_DELTA_ESCAPES", 8, batch_delta::max_escapes),
        read_parameter("MVDB_LAB_DELTA_GROUP", 0, 16),
        read_parameter("MVDB_LAB_EXPONENT_BITS", 0, 4)};
    return result;
}

// INSERT uses the old on-disk raw format until observing an actual packed row.
// The only relayout is an overlapping backward move of the prefix of at most
// samples uncompressed rows. After the trial, homogeneous full precision input
// skips all remaining codec work. Only INSERT batching is affected.
class InsertCodec {
public:
    explicit InsertCodec(size_t dimensions)
        : options_(settings()), enabled_(compact_vector::can_pack(dimensions) && options_.samples) {}

    size_t encode(const std::vector<float>& vector, std::string& output, const batch_delta::Basis& basis) {
        if (!enabled_) return 0;
        output.clear();
        bool packed = false;
        if (options_.delta_width == 1 || options_.delta_width == 2)
            packed = basis.append(output, vector, 2, options_.delta_escapes);
        if (!packed) packed = compact_vector::append_packed(output, vector);
        if (!packed && options_.delta_group)
            packed = basis.append_split(output, vector, options_.delta_group);
        if (!packed && (options_.delta_width == 1 || options_.delta_width == 3))
            packed = basis.append(output, vector, 3, options_.delta_escapes);
        // Keep the first row raw when it may provide a reference for this frame.
        if (!packed && (!use_delta() || tested_ != 0)) {
            if (options_.exponent_bits == 3) packed = compact_vector::append_exponent<3>(output, vector);
            if (options_.exponent_bits == 4) packed = compact_vector::append_exponent<4>(output, vector);
        }
        if (tested_ < options_.samples) {
            ++tested_;
            wins_ += packed;
            if (tested_ == options_.samples)
                enabled_ = wins_ * 100 >= tested_ * options_.minimum_percent;
        }
        return packed ? output.size() : 0;
    }

    void prepare(std::string& bytes) {
        if (mixed_) return;
        mixed_ = true;
        if (!offset_count_) return;

        const size_t end = bytes.size();
        bytes.resize(end + offset_count_);
        auto* data = bytes.data();
        size_t next = end;
        for (size_t i = offset_count_; i != 0; --i) {
            const size_t id = offsets_[i - 1];
            const size_t length = id + sizeof(int64_t);
            std::memmove(data + length + i, data + length, next - length);
            data[length + i - 1] = 0;
            if (i > 1) std::memmove(data + id + i - 1, data + id, sizeof(int64_t));
            next = id;
        }
    }

    void note_row(size_t offset) {
        if (enabled_ && !mixed_ && offset_count_ < options_.samples)
            offsets_[offset_count_++] = offset;
    }

    bool mixed() const { return mixed_; }
    bool use_delta() const { return options_.delta_width != 0 || options_.delta_group != 0; }

private:
    Settings options_;
    bool enabled_;
    bool mixed_ = false;
    unsigned tested_ = 0;
    unsigned wins_ = 0;
    unsigned offset_count_ = 0;
    std::array<size_t, max_samples> offsets_;
};

}  // namespace disk_gate

