#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace memory_budget {

inline size_t parameter(const char* name, size_t fallback, size_t cap) {
    const char* value=std::getenv(name);
    if (!value) return fallback;
    size_t parsed;
    const std::string_view text(value);
    const auto [at,error]=std::from_chars(text.data(),text.data()+text.size(),parsed);
    return error==std::errc{} && at==text.data()+text.size() ? std::min(cap,parsed) : fallback;
}

inline size_t maximum() {
    static const size_t actual=[] {
        size_t limit=std::numeric_limits<size_t>::max();
        std::ifstream member("/proc/self/cgroup");
        std::string path;
        while (std::getline(member,path) && !path.starts_with("0::/")) {}
        if (!path.starts_with("0::/")) return limit;
        path.erase(0,3);
        for (;;) {
            std::string value;
            std::ifstream ceiling("/sys/fs/cgroup"+path+"/memory.max");
            if (ceiling>>value) {
                size_t bound;
                const auto [at,error]=std::from_chars(value.data(),value.data()+value.size(),bound);
                if (error==std::errc{} && at==value.data()+value.size()) limit=std::min(limit,bound);
            }
            if (path=="/") break;
            const auto split=path.find_last_of('/');
            path=split==0 ? "/" : path.substr(0,split);
        }
        return limit;
    }();
    return actual;
}

inline size_t quantized() {
    static const size_t cap=std::min(parameter("MVDB_WIDE_CACHE_MIB",12,64)<<20,maximum()/8);
    return cap;
}

inline size_t groups() {
    static const size_t cap=std::min(parameter("MVDB_WIDE_FILTER_MIB",2,16)<<20,maximum()/16);
    return cap;
}

inline size_t group_rows() {
    static const size_t cap=parameter("MVDB_WIDE_FILTER_ROWS",65536,262144);
    return cap;
}

}  // namespace memory_budget
