#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <vector>

#ifndef MVDB_ROW_BLOCK
#define MVDB_ROW_BLOCK 512
#endif

class RowIndex {
public:
    size_t size() const { return size_; }

    uint64_t lookup(int64_t id) const {
#if MVDB_ROW_BLOCK > 0
        const auto block = blocks_.lower_bound(id);
        if (block == blocks_.end()) return 0;
        const auto row = position(block->second, id);
        return row != block->second.end() && row->id == id ? row->offset : 0;
#else
        const auto row = rows_.find(id);
        return row == rows_.end() ? 0 : row->second;
#endif
    }

    void set(int64_t id, uint64_t offset) {
#if MVDB_ROW_BLOCK > 0
        if (blocks_.empty()) blocks_.try_emplace(std::numeric_limits<int64_t>::max());
        auto& rows = blocks_.lower_bound(id)->second;
        auto row = position(rows, id);
        if (row != rows.end() && row->id == id) {
            row->offset = offset;
            return;
        }
        rows.insert(row, {id, offset});
        ++size_;
        if (rows.size() <= MVDB_ROW_BLOCK) return;
        const auto split = rows.begin() + rows.size() / 2;
        // Upper bounds are retained on delete. An absent key can still be
        // routed to the same block after the original pivot was removed.
        blocks_.emplace(std::prev(split)->id, std::vector<Row>(rows.begin(), split));
        rows.erase(rows.begin(), split);
#else
        if (rows_.insert_or_assign(id, offset).second) ++size_;
#endif
    }

    void erase(int64_t id) {
#if MVDB_ROW_BLOCK > 0
        const auto block = blocks_.lower_bound(id);
        if (block == blocks_.end()) return;
        auto& rows = block->second;
        const auto row = position(rows, id);
        if (row == rows.end() || row->id != id) return;
        rows.erase(row);
        --size_;
        if (rows.empty() && block->first != std::numeric_limits<int64_t>::max()) blocks_.erase(block);
#else
        size_ -= rows_.erase(id);
#endif
    }

    template <class Visitor>
    void each(Visitor visit, int64_t low, int64_t high, bool reverse) const {
#if MVDB_ROW_BLOCK > 0
        const auto first = blocks_.lower_bound(low);
        const auto last_block = blocks_.lower_bound(high);
        const auto last = last_block == blocks_.end() ? last_block : std::next(last_block);
        const auto block_range = [&](auto block) {
            const auto& rows = block->second;
            const auto begin = block == first && low != INT64_MIN ? position(rows, low) : rows.begin();
            const auto end = block == last_block && high != INT64_MAX
                ? std::upper_bound(begin, rows.end(), high,
                    [](int64_t key, const Row& row) { return key < row.id; })
                : rows.end();
            return std::pair{begin, end};
        };
        if (!reverse) {
            for (auto block = first; block != last; ++block) {
                auto [row, end] = block_range(block);
                for (; row != end; ++row)
                    if (!visit(row->id, row->offset)) return;
            }
        } else {
            for (auto block = last; block != first;) {
                auto [begin, row] = block_range(--block);
                while (row != begin) {
                    --row;
                    if (!visit(row->id, row->offset)) return;
                }
            }
        }
#else
        const auto first = rows_.lower_bound(low);
        const auto last = rows_.upper_bound(high);
        if (!reverse) {
            for (auto row = first; row != last; ++row)
                if (!visit(row->first, row->second)) return;
        } else {
            for (auto row = last; row != first;) {
                --row;
                if (!visit(row->first, row->second)) return;
            }
        }
#endif
    }

private:
#if MVDB_ROW_BLOCK > 0
    static_assert(MVDB_ROW_BLOCK >= 2);
    struct Row {
        int64_t id;
        uint64_t offset;
    };

    template <class Rows>
    static auto position(Rows& rows, int64_t id) -> decltype(rows.begin()) {
        return std::lower_bound(rows.begin(), rows.end(), id,
                               [](const Row& row, int64_t key) { return row.id < key; });
    }

    std::map<int64_t, std::vector<Row>> blocks_;
#else
    std::map<int64_t, uint64_t> rows_;
#endif
    size_t size_ = 0;
};
