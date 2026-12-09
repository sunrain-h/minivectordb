#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "compact_vector.hpp"
#include "quantized_cache.hpp"

#if defined(MVDB_X86_DISPATCH)
class TiledScan {
    using Ref = std::pair<int64_t,uint64_t>;
    static constexpr size_t lanes = packed_tile::lanes;
    static constexpr size_t dim = packed_tile::dimension;

    struct Block {
        uint64_t offset = 0;
        std::array<Ref,lanes> rows{};
        unsigned live = 0;
    };
    struct Mask {
        uint32_t index;
        uint32_t lanes;
    };
    struct Handle {
        uint64_t block;
        unsigned lane;
        Ref row;
    };
    struct Query {
        std::array<uint32_t,dim/4> biased{};
        int norm = 0;
        double factor = 0;
        int query_norm_sixteenths = 0;
        int error_sixteenths = 0;
    };

public:
    void invalidate() {
        source_ = nullptr;
        mode_ = packed_tile::invalid_mode;
        std::vector<Block>{}.swap(blocks_);
        std::vector<std::vector<Mask>>{}.swap(postings_);
        generation_ = 0;
    }

    template<class Visitor, class Worst>
    bool scan(const RowIndex& rows, const char* base, const std::vector<float>& target,
              const EqualityGroups* groups, uint64_t generation, const EqualityGroup* group,
              Visitor& visit, Worst& worst) {
        if (!supported_ || !enabled_ || target.size()!=dim || rows.size()<512 || rows.size()>memory_budget::group_rows() ||
            rows.size()>memory_budget::quantized()/sizeof(Handle))
            return false;
        if (source_ != &rows) {
            invalidate();
            source_ = &rows;
            build(rows,base);
        }
        if (mode_ == packed_tile::invalid_mode) return false;
        const std::vector<Mask>* masks = nullptr;
        if (group) {
            if (!groups || !groups_enabled_) return false;
            if (generation_ != generation) build_postings(groups,generation,base);
            if (group->index >= postings_.size()) return false;
            masks = &postings_[group->index];
        }
        Query query;
        if (!prepare(query,target,mode_)) return false;
        scan_vnni(base,query,masks,visit,worst);
        return true;
    }

private:
    static bool option(const char* key) {
        const char* val = std::getenv(key);
        return !val || *val != '0';
    }

    bool build(const RowIndex& rows, const char* base) {
        std::vector<Handle> handles;
        handles.reserve(rows.size());
        unsigned mode = packed_tile::invalid_mode;
        rows.each([&](int64_t pk,uint64_t offset) {
            const auto row = compact_vector::from_offset(base,offset);
            if (!row.packed || !packed_tile::is_tiled(row.data)) return false;
            const unsigned stored = packed_tile::mode(row.data);
            if (!(stored & packed_tile::tuned_flag)) return false;
            const unsigned actual = stored & ~packed_tile::tuned_flag;
            if (mode == packed_tile::invalid_mode) mode = actual;
            if (mode != actual) return false;
            const auto addr = static_cast<uint64_t>(packed_tile::block(row.data)-base);
            handles.push_back({addr,packed_tile::lane(row.data),{pk,offset}});
            return true;
        },INT64_MIN,INT64_MAX,false);
        if (handles.size() != rows.size() || mode>=packed_tile::invalid_mode) return false;
        std::sort(handles.begin(),handles.end(),[](const auto& a,const auto& b){return a.block<b.block;});
        blocks_.reserve((handles.size()+lanes-1)/lanes + 32);
        for (const auto& handle : handles) {
            if (blocks_.empty() || blocks_.back().offset!=handle.block)
                blocks_.push_back({handle.block,{},0});
            auto& block = blocks_.back();
            const unsigned bit = 1u << handle.lane;
            if (block.live & bit) return false;
            block.rows[handle.lane] = handle.row;
            block.live |= bit;
        }
        mode_ = mode;
        return true;
    }

    void build_postings(const EqualityGroups* groups,uint64_t generation,const char* base) {
        generation_ = generation;
        postings_.clear();
        postings_.resize(groups->size());
        for (const auto& [key,group] : *groups) {
            auto& list = postings_[group.index];
            for (const auto& [pk,off] : group.rows) {
                const auto row = compact_vector::from_offset(base,off);
                const auto offset = static_cast<uint64_t>(packed_tile::block(row.data)-base);
                const auto hit = std::lower_bound(blocks_.begin(),blocks_.end(),offset,
                    [](const Block& block,uint64_t key){return block.offset<key;});
                const auto index = static_cast<uint32_t>(hit-blocks_.begin());
                list.push_back({index,1u << packed_tile::lane(row.data)});
            }
            std::sort(list.begin(),list.end(),[](const Mask& a,const Mask& b){return a.index<b.index;});
            size_t end = 0;
            for (const auto item : list) {
                if (end && list[end-1].index==item.index) list[end-1].lanes |= item.lanes;
                else list[end++] = item;
            }
            list.resize(end);
        }
    }

    static bool prepare(Query& query,const std::vector<float>& target,unsigned mode) {
        query.factor = double(packed_tile::scales[mode])/packed_tile::steps[mode];
        double residual = 0;
        double true_norm = 0;
        for (size_t i=0;i<dim;++i) {
            const double scaled = target[i]*query.factor;
            if (!(std::abs(scaled)<=127)) return false;
            const int code = static_cast<int>(scaled+(scaled<0 ? -0.5 : 0.5));
            query.biased[i/4] |= uint32_t(code+128) << (8*(i%4));
            true_norm += scaled*scaled;
            const double diff = scaled-code;
            residual += diff*diff;
        }
        query.norm = static_cast<int>(true_norm)-1;
        query.query_norm_sixteenths = static_cast<int>(std::ceil(std::sqrt(true_norm)*16+1e-8));
        query.error_sixteenths = static_cast<int>(std::ceil(std::sqrt(residual)*16+1e-8));
        return true;
    }

    static int cutoff(const Query& query,double squared) {
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        if (!std::isfinite(squared)) return INT32_MAX;
        const double radius = std::sqrt(squared*(1+16*epsilon*dim))*query.factor;
        const double estimate = radius*radius+2;
        return estimate >= INT32_MAX ? INT32_MAX : static_cast<int>(estimate);
    }

    [[gnu::target("avx2,avxvnni"),gnu::always_inline]]
    static inline unsigned accepted(const char* source,const Query& query,const __m256i* rounded,int bound) {
        __m256i dots[4]{};
        for (size_t d=0;d<dim/4;d+=4) {
            for (size_t j=0;j<4;++j) {
                const auto* next = source+packed_tile::norm_bytes+(d+j)*4*lanes;
                auto codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(next));
                dots[j] = _mm256_dpbusd_avx_epi32(dots[j],rounded[d+j],codes);
            }
        }
        const auto cross = _mm256_add_epi32(_mm256_add_epi32(dots[0],dots[1]),
                                            _mm256_add_epi32(dots[2],dots[3]));
        const auto norm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source));
        const auto dist = _mm256_sub_epi32(_mm256_add_epi32(norm,_mm256_set1_epi32(query.norm)),
                                          _mm256_add_epi32(cross,cross));
        // For originals x,q and codes a,b, x.q-a.b=(x-a).q+a.(q-b).
        // Bound the two dot errors by Cauchy--Schwarz, rounding upward.
        const auto row_norm = _mm256_cvtepu16_epi32(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(source+packed_tile::code_norm_at)));
        const auto row_error = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(source+packed_tile::error_at)));
        const auto e1 = _mm256_mullo_epi32(row_error,_mm256_set1_epi32(query.query_norm_sixteenths));
        const auto e2 = _mm256_mullo_epi32(row_norm,_mm256_set1_epi32(query.error_sixteenths*16));
        const auto radius = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(e1,e2),_mm256_set1_epi32(127)),7);
        const auto lower = _mm256_sub_epi32(dist,radius);
        const auto reject = _mm256_cmpgt_epi32(lower,_mm256_set1_epi32(bound));
        return unsigned(~_mm256_movemask_ps(_mm256_castsi256_ps(reject))) & 255u;
    }

    template<class Visitor,class Worst>
    [[gnu::target("avx2,avxvnni")]]
    void scan_vnni(const char* base,const Query& query,const std::vector<Mask>* masks,
                   Visitor& visit,Worst& worst) const {
        alignas(32) __m256i rounded[dim/4];
        for (size_t i=0;i<dim/4;++i) rounded[i] = _mm256_set1_epi32(static_cast<int>(query.biased[i]));
        int bound = cutoff(query,worst());
        const size_t count = masks ? masks->size() : blocks_.size();
        for (size_t i=0;i<count;++i) {
            const auto& block = blocks_[masks ? (*masks)[i].index : i];
            auto remaining = accepted(base+block.offset,query,rounded,bound) &
                (masks ? (*masks)[i].lanes : block.live);
            if (!remaining) continue;
            while (remaining) {
                const auto [id,offset] = block.rows[std::countr_zero(remaining)];
                remaining &= remaining-1;
                if (!visit(id,compact_vector::from_offset(base,offset))) return;
            }
            bound = cutoff(query,worst());
        }
    }

    const bool supported_ = __builtin_cpu_supports("avxvnni");
    const bool enabled_ = option("MVDB_TILE_SCAN");
    const bool groups_enabled_ = option("MVDB_TILE_FILTER");
    const RowIndex* source_ = nullptr;
    unsigned mode_ = packed_tile::invalid_mode;
    uint64_t generation_ = 0;
    std::vector<Block> blocks_;
    std::vector<std::vector<Mask>> postings_;
};
#else
class TiledScan {
public:
    void invalidate() {}
    template<class Visitor,class Worst>
    bool scan(const RowIndex&,const char*,const std::vector<float>&,const EqualityGroups*,uint64_t,
              const EqualityGroup*,Visitor&,Worst&) { return false; }
};
#endif
