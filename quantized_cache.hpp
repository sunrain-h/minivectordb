#pragma once

#include <new>
#include <string>
#include <variant>

#include "distance.hpp"
#include "compact_vector.hpp"
#include "row_index.hpp"
#include "memory_budget.hpp"

#ifndef MVDB_QUANT_PREFIX
#define MVDB_QUANT_PREFIX 128
#endif

#ifndef MVDB_QUANT_VNNI
#define MVDB_QUANT_VNNI 1
#endif

#ifndef MVDB_QUANT_WARMUP
#define MVDB_QUANT_WARMUP 4
#endif

#ifndef MVDB_QUANT_ACCUMULATORS
#define MVDB_QUANT_ACCUMULATORS 2
#endif

#ifndef MVDB_QUANT_VNNI_ACCUMULATORS
#define MVDB_QUANT_VNNI_ACCUMULATORS 4
#endif

#ifndef MVDB_QUANT_PAIR
#define MVDB_QUANT_PAIR 2
#endif

#ifndef MVDB_QUANT_MEASURE_ERROR
#define MVDB_QUANT_MEASURE_ERROR 1
#endif

#ifndef MVDB_QUANT_PERCENTILE
#define MVDB_QUANT_PERCENTILE 99
#endif

#ifndef MVDB_QUANT_GROUPS
#define MVDB_QUANT_GROUPS 64
#endif

#ifndef MVDB_QUANT_SPLIT_ROWS
#define MVDB_QUANT_SPLIT_ROWS 0
#endif

#ifndef MVDB_QUANT_OUTER_DISPATCH
#define MVDB_QUANT_OUTER_DISPATCH 0
#endif

#ifndef MVDB_QUANT_REFRESH
#define MVDB_QUANT_REFRESH 0
#endif

#ifndef MVDB_QUANT_LATE_GROUP
#define MVDB_QUANT_LATE_GROUP 0
#endif

#ifndef MVDB_ROUTE_WIDTH_MIB
#define MVDB_ROUTE_WIDTH_MIB 12
#endif

#ifndef MVDB_ROUTE_WIDTH_MIN_ROWS
#define MVDB_ROUTE_WIDTH_MIN_ROWS 512
#endif

#ifndef MVDB_ROUTE_WIDTH_MAX_DIM
#define MVDB_ROUTE_WIDTH_MAX_DIM 128
#endif

#ifndef MVDB_ROUTE_FIT_MIN
#define MVDB_ROUTE_FIT_MIN 96
#endif

#ifndef MVDB_QUANT_CENTER
#define MVDB_QUANT_CENTER 0
#endif

#ifndef MVDB_QUANT_CENTER_ROWS
#define MVDB_QUANT_CENTER_ROWS 256
#endif

#ifndef MVDB_QUANT_CENTER_GAIN
#define MVDB_QUANT_CENTER_GAIN 4
#endif

#ifndef MVDB_ASYM_QUERY_PRECISION
#define MVDB_ASYM_QUERY_PRECISION 1
#endif

#ifndef MVDB_ASYM_ROW_PRECISION
#define MVDB_ASYM_ROW_PRECISION 1
#endif

#ifndef MVDB_ASYM_MAXIMUM
#define MVDB_ASYM_MAXIMUM 0
#endif

#ifndef MVDB_ASYM_SIGNED_AVX2
#define MVDB_ASYM_SIGNED_AVX2 0
#endif

#ifndef MVDB_ASYM_AUTO_128
#define MVDB_ASYM_AUTO_128 0
#endif

#ifndef MVDB_ASYM_FORCE_AVX2
#define MVDB_ASYM_FORCE_AVX2 0
#endif

#ifndef MVDB_ASYM_SAMPLE
#define MVDB_ASYM_SAMPLE 0
#endif

#ifndef MVDB_ASYM_SAMPLE_DIVISOR
#define MVDB_ASYM_SAMPLE_DIVISOR 8
#endif

#ifndef MVDB_ASYM_EARLY
#define MVDB_ASYM_EARLY 96
#endif

using EqualityKey = std::variant<int64_t, std::string>;
struct EqualityGroup {
    std::vector<std::pair<int64_t, uint64_t>> rows;
    size_t index;
};
using EqualityGroups = std::map<EqualityKey, EqualityGroup>;

#if defined(MVDB_X86_DISPATCH) && MVDB_SIMD_ACCUMULATORS > 0 && MVDB_QUANT_PREFIX > 0

template <size_t Prefix, size_t Early,
          bool SignedAvx2 = MVDB_ASYM_SIGNED_AVX2, bool MaxError = MVDB_ASYM_MAXIMUM>
class QuantizedLayout {
    static constexpr size_t dimensions = Prefix;
    static constexpr size_t early_dimensions = Early;
    static constexpr size_t accumulators = MVDB_QUANT_ACCUMULATORS;
    static constexpr size_t vnni_accumulators = MVDB_QUANT_VNNI_ACCUMULATORS;
    static constexpr size_t pairs_per_sum = MVDB_QUANT_PAIR;
    static_assert(dimensions >= 32 && dimensions <= 128 && dimensions % (8 * accumulators) == 0);
    static_assert(dimensions % (4 * vnni_accumulators) == 0);
    static_assert(early_dimensions < dimensions && early_dimensions % (4 * accumulators * pairs_per_sum) == 0);
    static_assert(early_dimensions % (4 * vnni_accumulators) == 0);
    static_assert(pairs_per_sum == 1 || pairs_per_sum == 2);
    static_assert(MVDB_QUANT_PERCENTILE >= 1 && MVDB_QUANT_PERCENTILE <= 100);
    static constexpr size_t lanes = 8;

    static_assert(MVDB_QUANT_CENTER >= 0 && MVDB_QUANT_CENTER <= 3);
    static_assert(MVDB_QUANT_CENTER_ROWS > 0 && MVDB_QUANT_CENTER_ROWS <= 1024);
    static_assert(MVDB_QUANT_CENTER == 0 || MVDB_QUANT_MEASURE_ERROR);

    struct Row {
        int64_t id = 0;
        uint64_t offset = 0;
    };

    struct Block {
#if !MVDB_QUANT_SPLIT_ROWS
        std::array<Row, lanes> rows{};
#endif
        alignas(32) std::array<int32_t, lanes> adjusted_norm{};
        alignas(32) std::array<int32_t, Early ? lanes : 0> early_norm{};
        alignas(32) std::array<std::array<int8_t, 4 * lanes>, dimensions / 4> codes{};
        unsigned direct = 0;
    };

    static constexpr size_t block_bytes = sizeof(Block) + (MVDB_QUANT_SPLIT_ROWS ? sizeof(Row) * lanes : 0);

    struct Query {
        std::array<uint32_t, dimensions / 4> biased_codes{};
        int32_t norm = 0;
        int32_t early_norm = 0;
    };

    struct BlockRange {
        size_t begin;
        size_t end;
    };

    static constexpr int query_precision = MVDB_ASYM_QUERY_PRECISION;
    static constexpr int row_precision = MVDB_ASYM_ROW_PRECISION;
    static constexpr int dot_scale = query_precision * row_precision;
    static constexpr int bias = query_precision == 1 ? 64 : 128;
    static_assert(!SignedAvx2 || dot_scale == 4);
    static_assert(query_precision == 1 || query_precision == 2);
    static_assert(row_precision == 1 || row_precision == 2);
    static_assert(dot_scale == 1 || pairs_per_sum == 1);

    using Kernel = unsigned (*)(const Block&, const Query&, int32_t);

public:
    static bool fits(size_t rows) {
        return block_count(rows) <= memory_budget::quantized() / block_bytes;
    }

    void invalidate() {
        source_ = nullptr;
        hits_ = 0;
        unavailable_ = false;
        grouped_generation_ = 0;
#if MVDB_QUANT_LATE_GROUP > 0
        promotion_hits_ = 0;
#endif
        std::vector<Block>{}.swap(blocks_);
#if MVDB_QUANT_SPLIT_ROWS
        std::vector<Row>{}.swap(rows_);
#endif
        ranges_.clear();
    }

    template <class Visitor, class Worst>
    bool scan(const RowIndex& rows, const char* base, const std::vector<float>& target,
              const EqualityGroups* groups, uint64_t generation, const EqualityGroup* group,
              Visitor visit, Worst worst, double cutoff_scale = 1) {
        if (!kernel_ || target.size() < dimensions || target.size() > MVDB_ROUTE_WIDTH_MAX_DIM ||
            rows.size() < MVDB_ROUTE_WIDTH_MIN_ROWS || !fits(rows.size())) return false;
        if (source_ != &rows) {
            invalidate();
            source_ = &rows;
        }
        if (unavailable_) return false;
        if (blocks_.empty()) {
            if (++hits_ < MVDB_QUANT_WARMUP) return false;
            if (!build(rows, base, groups, generation, target.size())) {
                unavailable_ = true;
                return false;
            }
        }
#if MVDB_QUANT_LATE_GROUP > 0
        if (group && !grouped_generation_ && groups &&
            ++promotion_hits_ >= MVDB_QUANT_LATE_GROUP && grouped_block_count(groups)) {
            // Release the flat blocks before building grouped ones to retain the byte budget.
            invalidate();
            source_ = &rows;
            if (!build(rows, base, groups, generation, target.size())) {
                unavailable_ = true;
                return false;
            }
        }
#endif
        BlockRange range{0, blocks_.size()};
        if (group) {
            if (!grouped_generation_ || grouped_generation_ != generation) return false;
            range = ranges_[group->index];
        }
        Query query;
        double query_error = 0;
        double true_query_norm = 0;
        const auto encode_target = [&]<bool UseCenter>() {
            for (size_t i = 0; i < dimensions; ++i) {
                const double scaled = centered<UseCenter>(target[i], i) * scale_;
                if (std::abs(scaled) > 64) return false;
                const double wide = scaled * query_precision;
                const int rounded = static_cast<int>(wide + (wide < 0 ? -0.5 : 0.5));
                const int code = std::clamp(rounded, 1 - bias, bias - 1);
                constexpr int offset = SignedAvx2 ? 0 : bias;
                query.biased_codes[i / 4] |= uint32_t(static_cast<uint8_t>(code + offset)) << (8 * (i % 4));
                true_query_norm += scaled * scaled;
                const double error = scaled - double(code) / query_precision;
                query_error += error * error;
                if constexpr (Early > 0) {
                    if (i + 1 == early_dimensions) query.early_norm = downward_norm(true_query_norm);
                }
            }
            return true;
        };
        if (!(center_active_ ? encode_target.template operator()<true>()
                            : encode_target.template operator()<false>())) return false;
        query.norm = downward_norm(true_query_norm);
        const double query_error_radius = std::sqrt(query_error);
        // The uncertainty in the dot is bounded by Cauchy-Schwarz. With
        // x=c+e and q=d+f, x.q - c.d = e.q + c.f. Using the absolute
        // error sums can tighten this for small or sparse query magnitudes.
        double uncertainty = std::sqrt(table_error_ * true_query_norm) +
                             std::sqrt(table_code_norm_) * query_error_radius;
        if constexpr (MaxError) {
            double sum = 0;
            for (size_t i = 0; i < dimensions; ++i) sum += std::abs(center_active_
                ? centered<true>(target[i], i) * scale_ : centered<false>(target[i], i) * scale_);
            uncertainty = std::min(uncertainty, table_max_error_ * sum +
                                               std::sqrt(table_code_norm_) * query_error_radius);
        }
        // Float32 centering, power-of-two scaling and double reductions
        // happen at bounded magnitudes (64). Two scaled integer units cover
        // all intermediate double rounding and the upward conversion.
        const int residual = static_cast<int>(std::ceil(2 * dot_scale * uncertainty)) + 2;

#if MVDB_QUANT_OUTER_DISPATCH
#if MVDB_QUANT_VNNI
        if (kernel_ == vnni)
            scan_vnni(range, base, query, target.size(), residual, visit, worst, cutoff_scale);
        else
#endif
            scan_avx2(range, base, query, target.size(), residual, visit, worst, cutoff_scale);
#else
        scan_blocks<nullptr>(range, base, query, target.size(), residual, visit, worst, cutoff_scale);
#endif
        return true;
    }

private:
    template <Kernel Selected, class Visitor, class Worst>
    __attribute__((always_inline)) inline
    void scan_blocks(BlockRange range, const char* base, const Query& query, size_t full_size,
                     int residual, Visitor& visit, Worst& worst, double cutoff_scale) {
        double previous = -1;
        int32_t cutoff = INT32_MAX;
        const auto refresh = [&] {
            const double bound = worst();
            if (bound != previous) {
                previous = bound;
                cutoff = squared_cutoff(bound * cutoff_scale, full_size, residual);
            }
        };
        unsigned accepted_blocks = 0;
        unsigned sampled = 0;
        unsigned early_rejections = 0;
        bool use_early = true;
        if constexpr (MVDB_QUANT_REFRESH > 0) refresh();
        for (size_t i = range.begin; i < range.end; ++i) {
            const auto& block = blocks_[i];
            if constexpr (MVDB_QUANT_REFRESH == 0) refresh();
            unsigned kept = 255;
            if (cutoff != INT32_MAX) {
#if MVDB_QUANT_OUTER_DISPATCH
#if MVDB_QUANT_VNNI
                if constexpr (Selected == vnni && Early == 64 && dimensions == 128 && MVDB_ASYM_SAMPLE > 0) {
                    unsigned rejected;
                    if (sampled < MVDB_ASYM_SAMPLE) {
                        bool early = false;
                        rejected = vnni_scan<true>(block, query, cutoff, &early);
                        early_rejections += early;
                        if (++sampled == MVDB_ASYM_SAMPLE)
                            use_early = early_rejections * MVDB_ASYM_SAMPLE_DIVISOR >= MVDB_ASYM_SAMPLE;
                    } else if (use_early) {
                        rejected = vnni_scan<true>(block, query, cutoff);
                    } else {
                        rejected = vnni_scan<false>(block, query, cutoff);
                    }
                    kept = (255 ^ rejected) | block.direct;
                } else
#endif
                    kept = (255 ^ Selected(block, query, cutoff)) | block.direct;
#else
                kept = (255 ^ kernel_(block, query, cutoff)) | block.direct;
#endif
            }
            if constexpr (MVDB_QUANT_REFRESH > 0)
                if (!kept) continue;
            while (kept) {
                const unsigned lane = std::countr_zero(kept);
                kept &= kept - 1;
                const auto& row = locate(i, lane);
                if (row.offset) visit(row.id, compact_vector::from_offset(base, row.offset));
            }
            if constexpr (MVDB_QUANT_REFRESH > 0) {
                // Without a visit the heap is unchanged. A stale cutoff is an upper bound.
                if (MVDB_QUANT_REFRESH == 1 || cutoff == INT32_MAX || ++accepted_blocks == MVDB_QUANT_REFRESH) {
                    refresh();
                    accepted_blocks = 0;
                }
            }
        }
    }

#if MVDB_QUANT_OUTER_DISPATCH
    template <class Visitor, class Worst>
    __attribute__((target("avx2")))
    void scan_avx2(BlockRange range, const char* base, const Query& query, size_t full_size,
                   int residual, Visitor& visit, Worst& worst, double cutoff_scale) {
        scan_blocks<avx2>(range, base, query, full_size, residual, visit, worst, cutoff_scale);
    }

#if MVDB_QUANT_VNNI
    template <class Visitor, class Worst>
    __attribute__((target("avx2,avxvnni")))
    void scan_vnni(BlockRange range, const char* base, const Query& query, size_t full_size,
                   int residual, Visitor& visit, Worst& worst, double cutoff_scale) {
        scan_blocks<vnni>(range, base, query, full_size, residual, visit, worst, cutoff_scale);
    }
#endif
#endif

    static int encode(double scaled) {
        const double wide = scaled * row_precision;
        const double rounded = wide + (wide < 0 ? -0.5 : 0.5);
        constexpr int bound = row_precision * 64 - 1;
        return std::clamp(static_cast<int>(rounded), -bound, bound);
    }

    static int downward_norm(double sum) {
        // The sum is computed in double from at most 128 numbers bounded
        // by 64. One scaled unit dominates the absolute rounding error.
        return static_cast<int>(sum * dot_scale) - 1;
    }

    static size_t block_count(size_t row_count) { return (row_count + lanes - 1) / lanes; }

    static size_t grouped_block_count(const EqualityGroups* groups) {
        if (!groups || groups->size() > MVDB_QUANT_GROUPS) return 0;
        size_t count = 0;
        for (const auto& [key, group] : *groups) count += block_count(group.rows.size());
        return count <= memory_budget::quantized() / block_bytes ? count : 0;
    }

    Row& locate(size_t block, size_t lane) {
#if MVDB_QUANT_SPLIT_ROWS
        return rows_[block * lanes + lane];
#else
        return blocks_[block].rows[lane];
#endif
    }

    template <bool UseCenter> double centered(double value, size_t dim) const {
#if MVDB_QUANT_CENTER > 0
        if constexpr (UseCenter) return value - centers_[dim];
        else return value;
#else
        (void)dim;
        return value;
#endif
    }

#if MVDB_QUANT_CENTER > 0
    bool train_centers(const RowIndex& rows, const char* base, size_t vector_dim) {
        static_assert(MVDB_QUANT_CENTER == 2);
        static_assert(MVDB_QUANT_CENTER_GAIN >= 2);
        const size_t samples = std::min<size_t>(rows.size(), MVDB_QUANT_CENTER_ROWS);
        std::array<uint64_t, MVDB_QUANT_CENTER_ROWS> offsets{};
        size_t ordinal = 0;
        size_t used = 0;
        rows.each([&](int64_t, uint64_t offset) {
            const size_t sample = (used * rows.size() + rows.size() / 2) / samples;
            if (ordinal++ != sample) return true;
            offsets[used++] = offset;
            return used < samples;
        }, INT64_MIN, INT64_MAX, false);

        std::array<float, dimensions> min_values, max_values;
        compact_vector::Scratch sample_scratch;
        const auto first = compact_vector::from_offset(base, offsets[0]);
        std::memcpy(min_values.data(), compact_vector::vector_data(first, vector_dim, sample_scratch), sizeof(float) * dimensions);
        max_values = min_values;
        for (size_t i = 1; i < samples; ++i) {
            const auto* vector = compact_vector::vector_data(compact_vector::from_offset(base, offsets[i]), vector_dim, sample_scratch);
            for (size_t dim = 0; dim < dimensions; ++dim) {
                float value;
                std::memcpy(&value, vector + dim * sizeof(float), sizeof(value));
                min_values[dim] = std::min(min_values[dim], value);
                max_values[dim] = std::max(max_values[dim], value);
            }
        }
        // The first pass found the exact sampled extrema of each coordinate,
        // which also give the global maxima before and after centering.
        double raw_peak = 0;
        double centered_peak = 0;
        for (size_t dim = 0; dim < dimensions; ++dim) {
            const double lo = min_values[dim];
            const double hi = max_values[dim];
            const float center = static_cast<float>((lo + hi) * 0.5);
            centers_[dim] = center;
            raw_peak = std::max(raw_peak, std::max(std::abs(lo), std::abs(hi)));
            centered_peak = std::max(centered_peak, std::max(hi - center, center - lo));
        }
        return raw_peak > 0 && raw_peak >= MVDB_QUANT_CENTER_GAIN * centered_peak;
    }

    void centered_scale(const RowIndex& rows, const char* base, size_t vector_dim) {
        // Subtracting two float32 values in double puts every nonzero
        // magnitude between 2^-149 and 2^129. Reserve bucket zero for 0.
        std::array<size_t, 280> counts{};
        rows.each([&](int64_t, uint64_t offset) {
            compact_vector::Scratch scratch;
            const auto* vector = compact_vector::vector_data(compact_vector::from_offset(base, offset), vector_dim, scratch);
            double maximum = 0;
            for (size_t dim = 0; dim < dimensions; ++dim) {
                float value;
                std::memcpy(&value, vector + dim * sizeof(float), sizeof(value));
                maximum = std::max(maximum, std::abs(centered<true>(value, dim)));
            }
            const size_t bucket = maximum == 0 ? 0 :
                (std::bit_cast<uint64_t>(maximum) >> 52) - 873;
            ++counts[bucket];
            return true;
        }, INT64_MIN, INT64_MAX, false);
        const size_t wanted = rows.size() - rows.size() * (100 - MVDB_QUANT_PERCENTILE) / 100;
        size_t covered = 0;
        size_t bucket = 0;
        for (; covered + counts[bucket] < wanted; ++bucket) covered += counts[bucket];
        if (bucket == 0) {
            // Constant rows can still use code zero and safely rerank any query.
            scale_ = 1;
        } else {
            scale_ = std::ldexp(1.0, 155 - static_cast<int>(bucket));
        }
    }
#endif

    bool build(const RowIndex& rows, const char* base, const EqualityGroups* groups,
               uint64_t generation, size_t vector_dim) {
#if MVDB_QUANT_CENTER > 0
        center_active_ = train_centers(rows, base, vector_dim);
        if (center_active_) centered_scale(rows, base, vector_dim);
        else
#endif
        {
        std::array<size_t, 256> counts{};
        std::array<uint32_t, 256> maxima{};
        rows.each([&](int64_t, uint64_t offset) {
            compact_vector::Scratch scratch;
            const auto* vector = compact_vector::vector_data(compact_vector::from_offset(base, offset), vector_dim, scratch);
            uint32_t maximum = 0;
            for (size_t i = 0; i < dimensions; ++i) {
                uint32_t bits;
                std::memcpy(&bits, vector + i * sizeof(float), sizeof(bits));
                maximum = std::max(maximum, bits & 0x7fffffff);
            }
            const unsigned exponent = maximum >> 23;
            ++counts[exponent];
            maxima[exponent] = std::max(maxima[exponent], maximum);
            return true;
        }, INT64_MIN, INT64_MAX, false);

        // Pick the exponent covering the requested fraction of row maxima.
        // Rare extreme rows remain on the direct path and do not shrink the
        // quantization range used by the rest of the table.
        const size_t wanted = rows.size() - rows.size() * (100 - MVDB_QUANT_PERCENTILE) / 100;
        size_t covered = 0;
        size_t exponent = 0;
        for (; covered + counts[exponent] < wanted; ++exponent)
            covered += counts[exponent];
        const uint32_t maximum = maxima[exponent];
        if (!maximum || maximum >= 0x7f800000) return false;

        // A power-of-two scale is exact for float32 in double. Coordinates
        // inside the selected range lose at most one unit in the integer code.
        scale_ = std::ldexp(1.0, 5 - std::ilogb(std::bit_cast<float>(maximum)));
        }
        const size_t grouped_count = grouped_block_count(groups);
        if (!grouped_count) groups = nullptr;
        const size_t count = groups ? grouped_count : block_count(rows.size());
        try {
            if (groups) ranges_.resize(groups->size());
            blocks_.resize(count);
#if MVDB_QUANT_SPLIT_ROWS
            rows_.resize(count * lanes);
#endif
        } catch (const std::bad_alloc&) {
            std::vector<Block>{}.swap(blocks_);
#if MVDB_QUANT_SPLIT_ROWS
            std::vector<Row>{}.swap(rows_);
#endif
            ranges_.clear();
            return false;
        }
        const auto encode_rows = [&]<bool UseCenter>() {
            size_t ordinal = 0;
            table_error_ = 0;
            table_code_norm_ = 0;
            table_max_error_ = 0;
            const auto add = [&](int64_t id, uint64_t offset) {
                const auto index = ordinal / lanes;
                auto& block = blocks_[index];
                const auto lane = ordinal++ % lanes;
                locate(index, lane) = {id, offset};
                compact_vector::Scratch scratch;
            const auto* vector = compact_vector::vector_data(compact_vector::from_offset(base, offset), vector_dim, scratch);
                double row_error = 0;
                double row_max_error = 0;
                double true_row_norm = 0;
                int row_bias = 0;
                int code_norm = 0;
                for (size_t i = 0; i < dimensions; ++i) {
                    float value;
                    std::memcpy(&value, vector + i * sizeof(float), sizeof(value));
                    const double scaled = centered<UseCenter>(value, i) * scale_;
                    if (std::abs(scaled) > 64) {
                        block.direct |= 1U << lane;
                        break;
                    }
                    const int code = encode(scaled);
                    block.codes[i / 4][lane * 4 + i % 4] = static_cast<int8_t>(code);
                    // Compensate for the unsigned query's dot-product bias.
                    if constexpr (!SignedAvx2) row_bias += 2 * bias * code;
                    code_norm += code * code;
                    true_row_norm += scaled * scaled;
                    const double error = scaled - double(code) / row_precision;
                    row_error += error * error;
                    if constexpr (MaxError)
                        row_max_error = std::max(row_max_error, std::abs(error));
                    if constexpr (Early > 0) {
                        if (i + 1 == early_dimensions) block.early_norm[lane] = downward_norm(true_row_norm) + row_bias;
                    }
                }
                block.adjusted_norm[lane] = downward_norm(true_row_norm) + row_bias;
                if (!(block.direct & (1U << lane))) {
                    table_error_ = std::max(table_error_, row_error);
                    table_code_norm_ = std::max(table_code_norm_, double(code_norm) / (row_precision * row_precision));
                    table_max_error_ = std::max(table_max_error_, row_max_error);
                }
                return true;
            };
            if (groups) {
                size_t next_block = 0;
                for (const auto& [key, group] : *groups) {
                    ordinal = next_block * lanes;
                    const size_t begin = next_block;
                    for (const auto& [id, offset] : group.rows) add(id, offset);
                    next_block += block_count(group.rows.size());
                    ranges_[group.index] = {begin, next_block};
                }
                grouped_generation_ = generation;
            } else rows.each(add, INT64_MIN, INT64_MAX, false);
        };
        if (center_active_) encode_rows.template operator()<true>();
        else encode_rows.template operator()<false>();
        return true;
    }

    int32_t squared_cutoff(double worst, size_t full_size, int residual) const {
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double upper = ((worst * scale_) * scale_) * (dot_scale * (1 + 16 * epsilon * full_size));
        if (!(upper < INT32_MAX - residual - 2)) return INT32_MAX;
        return static_cast<int>(std::ceil(upper)) + residual;
    }

    __attribute__((target("avx2")))
    static unsigned compare(const int32_t* norms, int32_t query_norm, __m256i dot, int32_t cutoff) {
        const auto norm = _mm256_load_si256(reinterpret_cast<const __m256i*>(norms));
        const auto sum = _mm256_add_epi32(norm, _mm256_set1_epi32(query_norm));
        const auto squared = _mm256_sub_epi32(sum, _mm256_add_epi32(dot, dot));
        const auto reject = _mm256_cmpgt_epi32(squared, _mm256_set1_epi32(cutoff));
        return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(reject)));
    }

    __attribute__((target("avx2")))
    static __m256i partial_dot(const Block& block, const Query& query, size_t index) {
        const auto a = _mm256_set1_epi32(std::bit_cast<int32_t>(query.biased_codes[index]));
        const auto b = _mm256_load_si256(reinterpret_cast<const __m256i*>(block.codes[index].data()));
        if constexpr (SignedAvx2)
            return _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(b, a));
        return _mm256_maddubs_epi16(a, b);
    }

    template <size_t Count>
    __attribute__((target("avx2"), always_inline))
    static inline __m256i combine(const __m256i (&dot)[Count]) {
        auto result = dot[0];
        for (size_t i = 1; i < Count; ++i) result = _mm256_add_epi32(result, dot[i]);
        return result;
    }

    template <size_t Begin, size_t End>
    __attribute__((target("avx2"), always_inline))
    static inline void accumulate_avx2(__m256i (&dot)[accumulators], const Block& block, const Query& query) {
        const auto ones = _mm256_set1_epi16(1);
        for (size_t i = Begin; i < End; i += accumulators * pairs_per_sum) {
            for (size_t lane = 0; lane < accumulators; ++lane) {
                const size_t pos = i + lane * pairs_per_sum;
                if constexpr (row_precision == 2 && query_precision == 2 && !SignedAvx2) {
                    const auto a = _mm256_set1_epi32(std::bit_cast<int32_t>(query.biased_codes[pos]));
                    const auto b = _mm256_load_si256(reinterpret_cast<const __m256i*>(block.codes[pos].data()));
                    // VPMADDUBSW saturates. Splitting each unsigned query
                    // byte at bit 7 keeps both partial pairs within int16.
                    const auto high = _mm256_set1_epi8(static_cast<char>(0x80));
                    const auto lower = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_andnot_si256(high, a), b), ones);
                    const auto upper = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(high, a), b), ones);
                    dot[lane] = _mm256_add_epi32(dot[lane], _mm256_add_epi32(lower, upper));
                } else {
                    auto pairs = partial_dot(block, query, pos);
                    // A pair fits in int16. Only the 7-by-7 path combines two pairs in int16.
                    if constexpr (pairs_per_sum == 2)
                        pairs = _mm256_add_epi16(pairs, partial_dot(block, query, pos + 1));
                    dot[lane] = _mm256_add_epi32(dot[lane], _mm256_madd_epi16(pairs, ones));
                }
            }
        }
    }

    __attribute__((target("avx2")))
    static inline unsigned avx2(const Block& block, const Query& query, int32_t cutoff) {
        __m256i dot[accumulators];
        for (auto& sum : dot) sum = _mm256_setzero_si256();
        if constexpr (Early > 0) {
            accumulate_avx2<0, early_dimensions / 4>(dot, block, query);
            const unsigned rejected = compare(block.early_norm.data(), query.early_norm, combine(dot), cutoff);
            if ((rejected | block.direct) == 255) return rejected;
        }
        accumulate_avx2<early_dimensions / 4, dimensions / 4>(dot, block, query);
        return compare(block.adjusted_norm.data(), query.norm, combine(dot), cutoff);
    }

#if MVDB_QUANT_VNNI
    template <size_t Begin, size_t End>
    __attribute__((target("avx2,avxvnni"), always_inline))
    static inline void accumulate_vnni(__m256i (&dot)[vnni_accumulators], const Block& block, const Query& query) {
        for (size_t i = Begin; i < End; i += vnni_accumulators) {
            for (size_t lane = 0; lane < vnni_accumulators; ++lane) {
                const size_t pos = i + lane;
                const auto a = _mm256_set1_epi32(std::bit_cast<int32_t>(query.biased_codes[pos]));
                const auto b = _mm256_load_si256(reinterpret_cast<const __m256i*>(block.codes[pos].data()));
                dot[lane] = _mm256_dpbusd_avx_epi32(dot[lane], a, b);
            }
        }
    }

    template <bool UseEarly>
    __attribute__((target("avx2,avxvnni")))
    static inline unsigned vnni_scan(const Block& block, const Query& query, int32_t cutoff, bool* early = nullptr) {
        __m256i dot[vnni_accumulators];
        for (auto& sum : dot) sum = _mm256_setzero_si256();
        if constexpr (UseEarly && Early > 0) {
            accumulate_vnni<0, early_dimensions / 4>(dot, block, query);
            const unsigned rejected = compare(block.early_norm.data(), query.early_norm, combine(dot), cutoff);
            if ((rejected | block.direct) == 255) {
                if (early) *early = true;
                return rejected;
            }
        }
        accumulate_vnni<UseEarly ? early_dimensions / 4 : 0, dimensions / 4>(dot, block, query);
        return compare(block.adjusted_norm.data(), query.norm, combine(dot), cutoff);
    }

    __attribute__((target("avx2,avxvnni")))
    static inline unsigned vnni(const Block& block, const Query& query, int32_t cutoff) {
        return vnni_scan<true>(block, query, cutoff);
    }
#endif

    static Kernel choose_kernel() {
        if (!__builtin_cpu_supports("avx2")) return nullptr;
#if MVDB_QUANT_VNNI
        if constexpr (!SignedAvx2 && !MVDB_ASYM_FORCE_AVX2)
            if (__builtin_cpu_supports("avxvnni")) return vnni;
#endif
        return avx2;
    }

    Kernel kernel_ = choose_kernel();
    const RowIndex* source_ = nullptr;
    std::vector<Block> blocks_;
#if MVDB_QUANT_SPLIT_ROWS
    std::vector<Row> rows_;
#endif
    std::vector<BlockRange> ranges_;
    uint64_t grouped_generation_ = 0;
#if MVDB_QUANT_CENTER > 0
    std::array<float, dimensions> centers_{};
#endif
    bool center_active_ = false;
    double scale_ = 1;
    double table_error_ = 0;
    double table_code_norm_ = 0;
    double table_max_error_ = 0;
    size_t hits_ = 0;
#if MVDB_QUANT_LATE_GROUP > 0
    size_t promotion_hits_ = 0;
#endif
    bool unavailable_ = false;
};

class QuantizedCache {
    // Keep a single transposed layout for the last eligible table.
    using Layout32 = QuantizedLayout<32, 0>;
    using Layout64 = QuantizedLayout<64, 32>;
    using Layout96 = QuantizedLayout<96, 64>;
    using Layout128 = QuantizedLayout<128, MVDB_ASYM_EARLY>;
#if MVDB_ASYM_AUTO_128
    using Layout128Avx2 = QuantizedLayout<128, 96, true, true>;
    static inline const bool use_vnni_ = !MVDB_ASYM_FORCE_AVX2 && __builtin_cpu_supports("avxvnni");
#endif

public:
    void invalidate() { layouts_.template emplace<std::monostate>(); }

    template <class Visitor, class Worst>
    bool scan(const RowIndex& rows, const char* base, const std::vector<float>& target,
              const EqualityGroups* groups, uint64_t generation, const EqualityGroup* group,
              Visitor visit, Worst worst, double cutoff_scale = 1) {
        if (target.size() < 32 || target.size() > MVDB_ROUTE_WIDTH_MAX_DIM ||
            rows.size() < MVDB_ROUTE_WIDTH_MIN_ROWS) return false;
        const auto scan_layout = [&]<class Layout>() {
            auto* layout = std::get_if<Layout>(&layouts_);
            if (!layout) layout = &layouts_.template emplace<Layout>();
            return layout->scan(rows, base, target, groups, generation, group, visit, worst, cutoff_scale);
        };
        // Wider prefixes prune more strongly. When a wide vector must use a
        // shorter prefix, avoid layouts that the budget would make too weak.
        const size_t count = rows.size();
        if (target.size() >= 128 && Layout128::fits(count)) {
#if MVDB_ASYM_AUTO_128
            if (!use_vnni_) return scan_layout.template operator()<Layout128Avx2>();
#endif
            return scan_layout.template operator()<Layout128>();
        }
        if (target.size() >= 96 && Layout96::fits(count)) return scan_layout.template operator()<Layout96>();
        if ((target.size() < 96 || MVDB_ROUTE_FIT_MIN <= 64) &&
            target.size() >= 64 && Layout64::fits(count)) return scan_layout.template operator()<Layout64>();
        if ((target.size() < 64 || MVDB_ROUTE_FIT_MIN <= 32) && Layout32::fits(count))
            return scan_layout.template operator()<Layout32>();
        return false;
    }

private:
    std::variant<std::monostate, Layout32, Layout64, Layout96, Layout128
#if MVDB_ASYM_AUTO_128
                 , Layout128Avx2
#endif
                 > layouts_;
};

#else

class QuantizedCache {
public:
    void invalidate() {}

    template <class Visitor, class Worst>
    bool scan(const RowIndex&, const char*, const std::vector<float>&,
              const EqualityGroups*, uint64_t, const EqualityGroup*, Visitor, Worst, double = 1) {
        return false;
    }
};

#endif
