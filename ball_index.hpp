#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#include "distance.hpp"
#include "compact_vector.hpp"
#include "row_index.hpp"

#ifndef MVDB_BALL_CLUSTERS
#define MVDB_BALL_CLUSTERS 16
#endif
#ifndef MVDB_BALL_TRAIN_ROWS
#define MVDB_BALL_TRAIN_ROWS 384
#endif
#ifndef MVDB_BALL_ROUTE_DIM
#define MVDB_BALL_ROUTE_DIM 128
#endif
#ifndef MVDB_BALL_MAX_SCAN_PCT
#define MVDB_BALL_MAX_SCAN_PCT 35
#endif

class BallIndex {
    static constexpr size_t cells = MVDB_BALL_CLUSTERS;
    static constexpr size_t max_dimension = MVDB_BALL_ROUTE_DIM;
    static constexpr size_t training_rows = MVDB_BALL_TRAIN_ROWS;
    static constexpr size_t max_scan_percent = MVDB_BALL_MAX_SCAN_PCT;
    static constexpr size_t max_limit = 16;
    static constexpr size_t min_rows = 2048;
    static constexpr size_t max_rows = 32768;
    static_assert(cells >= 4 && cells <= 64 && max_dimension >= 32 && max_dimension <= 128);
    static_assert(training_rows >= 4 * cells && training_rows > max_limit && training_rows <= 1024);
    static_assert(max_scan_percent > 0 && max_scan_percent < 100);

    struct Row {
        int64_t id;
        uint64_t offset;
    };
    struct Probe {
        double lower;
        size_t cell;
    };
    using Sizes = std::array<size_t, cells>;
    using Radii = std::array<double, cells>;

public:
    bool active(const RowIndex& index) const { return source_ == &index && !rows_.empty(); }

    void invalidate() {
        source_ = nullptr;
        discard();
    }

    template <class Visitor, class Worst>
    bool scan(const RowIndex& index, const char* base, const std::vector<float>& target,
              size_t limit, Visitor visit, Worst worst) {
        if (!limit || limit > max_limit || target.size() < 32 ||
            index.size() < min_rows || index.size() > max_rows) return false;
        if (source_ != &index) {
            invalidate();
            source_ = &index;
            try {
                if (!build(index, base, target.size())) discard();
            } catch (const std::bad_alloc&) {
                discard();
            }
        }
        if (rows_.empty()) return false;

        std::array<Probe, cells> probes;
        size_t count = 0;
        for (size_t cell = 0; cell < cells; ++cell) {
            if (boundaries_[cell] == boundaries_[cell + 1]) continue;
            const double lower = lower_bound(cell, target.data(), radii_[cell]);
            probes[count++] = {lower, cell};
        }
        std::sort(probes.begin(), probes.begin() + count, [](const Probe& a, const Probe& b) {
            return a.lower < b.lower;
        });
        const double full_slack = rounding_slack(target.size());
        for (size_t i = 0; i < count; ++i) {
            // The heap stores full squared distances calculated in binary64.
            // Use an upper bound and a strict comparison to preserve ties.
            if (probes[i].lower > std::sqrt(worst()) * (1 + full_slack)) break;
            const size_t cell = probes[i].cell;
            for (size_t j = boundaries_[cell]; j < boundaries_[cell + 1]; ++j) {
                const auto& row = rows_[j];
                if (!visit(row.id, compact_vector::from_offset(base, row.offset))) return true;
            }
        }
        return true;
    }

private:
    static uint64_t mix(uint64_t n) {
        n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
        n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
        return n ^ (n >> 31);
    }

    // Finite binary32 coordinates and their nonzero squared deltas are well
    // inside the normal range of binary64. This margin covers subtraction,
    // squares, summation, sqrt, and rounding the bound itself.
    static double rounding_slack(size_t dimensions) {
        return 8 * std::numeric_limits<double>::epsilon() * (dimensions + 1);
    }

    const char* center_bytes(size_t cell) const {
        return reinterpret_cast<const char*>(centers_.data() + cell * dimension_);
    }

    double lower_bound(size_t cell, const float* query, double radius_upper) const {
        const double center_lower = std::sqrt(precise_(center_bytes(cell), query, dimension_)) * (1 - slack_);
        return std::max(0.0, center_lower - radius_upper) * (1 - slack_);
    }

    void discard() {
        std::vector<Row>{}.swap(rows_);
        std::vector<float>{}.swap(centers_);
    }

    size_t closest(const float* point) const {
        double best = std::numeric_limits<double>::infinity();
        size_t cell = 0;
        for (size_t i = 0; i < cells; ++i) {
            double distance = fast_ ? fast_(center_bytes(i), point, dimension_) :
                                      precise_(center_bytes(i), point, dimension_);
            if (!std::isfinite(distance)) distance = precise_(center_bytes(i), point, dimension_);
            if (distance < best) {
                best = distance;
                cell = i;
            }
        }
        return cell;
    }

    template <class Sample>
    void train(const Sample& sample) {
        const size_t n = sample.size() / dimension_;
        const auto point = [&](size_t index) { return sample.data() + index * dimension_; };
        centers_.resize(cells * dimension_);
        std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
        size_t seed = n / 2;
        for (size_t cell = 0; cell < cells; ++cell) {
            std::copy_n(point(seed), dimension_, centers_.data() + cell * dimension_);
            for (size_t i = 0; i < n; ++i) {
                nearest[i] = std::min(nearest[i], precise_(center_bytes(cell), point(i), dimension_));
            }
            seed = std::max_element(nearest.begin(), nearest.end()) - nearest.begin();
        }
        std::vector<double> sums(centers_.size());
        for (unsigned round = 0; round < 2; ++round) {
            Sizes counts{};
            std::fill(sums.begin(), sums.end(), 0.0);
            for (size_t i = 0; i < n; ++i) {
                const size_t cell = closest(point(i));
                ++counts[cell];
                for (size_t j = 0; j < dimension_; ++j) sums[cell * dimension_ + j] += point(i)[j];
            }
            for (size_t cell = 0; cell < cells; ++cell) {
                if (!counts[cell]) continue;
                for (size_t j = 0; j < dimension_; ++j) {
                    const size_t slot = cell * dimension_ + j;
                    centers_[slot] = static_cast<float>(sums[slot] / counts[cell]);
                }
            }
        }
    }

    bool worth_indexing(const std::vector<float>& sample, const Sizes& counts, const Radii& radii) const {
        constexpr size_t trials = 16;
        const size_t n = sample.size() / dimension_;
        std::vector<double> distances(n - 1);
        size_t scanned = 0;
        size_t total = 0;
        for (const auto count : counts) total += count;
        for (size_t trial = 0; trial < trials; ++trial) {
            const size_t i = (2 * trial + 1) * n / (2 * trials);
            const float* query = sample.data() + i * dimension_;
            size_t pos = 0;
            for (size_t j = 0; j < n; ++j) {
                if (j == i) continue;
                const auto point = reinterpret_cast<const char*>(sample.data() + j * dimension_);
                distances[pos++] = precise_(point, query, dimension_);
            }
            // Estimate route selectivity at the largest supported LIMIT. The
            // gate affects performance, while the runtime bound proves which
            // cells can safely be skipped.
            std::nth_element(distances.begin(), distances.begin() + max_limit - 1, distances.end());
            const double search_radius = std::sqrt(distances[max_limit - 1]) * (1 + slack_);
            for (size_t cell = 0; cell < cells; ++cell) {
                if (counts[cell] && lower_bound(cell, query, radii[cell]) <= search_radius) scanned += counts[cell];
            }
        }
        return scanned * 100 <= total * trials * max_scan_percent;
    }

    bool build(const RowIndex& index, const char* base, size_t full_dim) {
        const size_t dimension = std::min(full_dim, max_dimension);
        dimension_ = dimension;
        slack_ = rounding_slack(dimension);
        const size_t count = index.size();
        std::vector<float> sample(training_rows * dimension);
        size_t ordinal = 0;
        size_t slot = 0;
        const auto sample_position = [&](size_t i) {
            const size_t begin = i * count / training_rows;
            const size_t end = (i + 1) * count / training_rows;
            return begin + mix(i + 0x9e3779b97f4a7c15ULL) % (end - begin);
        };
        size_t next = sample_position(0);
        index.each([&](int64_t, uint64_t offset) {
            if (ordinal++ != next) return true;
            compact_vector::Scratch scratch;
            const auto* vector = compact_vector::vector_data(
                compact_vector::from_offset(base, offset), full_dim, scratch);
            std::memcpy(sample.data() + slot * dimension, vector, dimension * sizeof(float));
            if (++slot == training_rows) return false;
            next = sample_position(slot);
            return true;
        }, INT64_MIN, INT64_MAX, false);
        if (slot != training_rows) return false;
        train(sample);

        Sizes sample_counts{};
        Radii sample_radii{};
        const auto add = [&](const float* point, const char* bytes, Sizes& sizes, Radii& radii) {
            const size_t cell = closest(point);
            ++sizes[cell];
            const double radius = std::sqrt(precise_(bytes, centers_.data() + cell * dimension, dimension));
            radii[cell] = std::max(radii[cell], radius * (1 + slack_));
            return cell;
        };
        for (size_t i = 0; i < training_rows; ++i) {
            const auto point = sample.data() + i * dimension;
            add(point, reinterpret_cast<const char*>(point), sample_counts, sample_radii);
        }
        if (!worth_indexing(sample, sample_counts, sample_radii)) return false;

        Sizes counts{};
        radii_.fill(0.0);
        std::vector<uint8_t> assignments;
        assignments.reserve(count);
        index.each([&](int64_t, uint64_t offset) {
            std::array<float, max_dimension> point;
            compact_vector::Scratch scratch;
            const auto* vector = compact_vector::vector_data(
                compact_vector::from_offset(base, offset), full_dim, scratch);
            std::memcpy(point.data(), vector, dimension * sizeof(float));
            assignments.push_back(static_cast<uint8_t>(add(point.data(), vector, counts, radii_)));
            return true;
        }, INT64_MIN, INT64_MAX, false);
        if (!worth_indexing(sample, counts, radii_)) return false;
        boundaries_[0] = 0;
        for (size_t cell = 0; cell < cells; ++cell) boundaries_[cell + 1] = boundaries_[cell] + counts[cell];
        auto next_row = boundaries_;
        rows_.resize(count);
        ordinal = 0;
        index.each([&](int64_t id, uint64_t offset) {
            rows_[next_row[assignments[ordinal++]]++] = {id, offset};
            return true;
        }, INT64_MIN, INT64_MAX, false);
        return true;
    }

    const RowIndex* source_ = nullptr;
    DistanceKernel precise_ = choose_distance_kernel();
    FastDistanceKernel fast_ = choose_fast_distance_kernel();
    size_t dimension_ = 0;
    double slack_ = 0;
    std::vector<Row> rows_;
    std::vector<float> centers_;
    Radii radii_{};
    std::array<size_t, cells + 1> boundaries_{};
};
