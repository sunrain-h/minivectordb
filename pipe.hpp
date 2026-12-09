#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

class BoundedPipeRead {
public:
    explicit BoundedPipeRead(int fd) : fd_(fd),
        query_window_(read_window("MVDB_PIPE_SPIN_US")), write_window_(read_window("MVDB_PIPE_WRITE_US")) {
        struct stat info {};
        if ((!query_window_ && !write_window_) || fstat(fd_, &info) || !(S_ISFIFO(info.st_mode) || S_ISSOCK(info.st_mode)) ||
            !has_budget()) return;
        int previous = fcntl(fd_, F_GETFL);
        if (previous < 0 || fcntl(fd_, F_SETFL, previous | O_NONBLOCK) < 0) return;
        flags_ = previous;
    }

    BoundedPipeRead(const BoundedPipeRead&) = delete;
    BoundedPipeRead& operator=(const BoundedPipeRead&) = delete;
    ~BoundedPipeRead() {
        if (flags_ >= 0) (void)fcntl(fd_, F_SETFL, flags_);
    }

    ssize_t read(char* data, size_t size, unsigned after) {
        auto count = read_once(data, size);
        if (count >= 0 || errno != EAGAIN || flags_ < 0) return count;
        const unsigned window = after == 1 ? query_window_ : after == 2 ? write_window_ : 0u;
        if (window) {
            const auto end = Clock::now() + std::chrono::microseconds(window);
            do {
                for (unsigned i = 0; i < 16; ++i) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                    count = read_once(data, size);
                    if (count >= 0 || errno != EAGAIN) return count;
                }
            } while (Clock::now() < end);
        }
        struct pollfd relation {fd_, POLLIN, 0};
        while (true) {
            int ready;
            do { ready = poll(&relation, 1, -1); } while (ready < 0 && errno == EINTR);
            if (ready < 0) return -1;
            count = read_once(data, size);
            if (count >= 0 || errno != EAGAIN) return count;
        }
    }

private:
    using Clock = std::chrono::steady_clock;

    static unsigned read_window(const char* key) {
        const char* raw = std::getenv(key);
        if (!raw) return 0;
        const std::string_view str(raw);
        unsigned value;
        const auto [end, error] = std::from_chars(str.data(), str.data() + str.size(), value);
        return error == std::errc{} && end == str.data() + str.size() ? std::min(value, 2000u) : 0;
    }

    static bool has_budget() {
        cpu_set_t affinity;
        if (sched_getaffinity(0, sizeof(affinity), &affinity) || CPU_COUNT(&affinity) == 0) return false;
        std::ifstream membership("/proc/self/cgroup");
        std::string path;
        while (std::getline(membership, path) && !path.starts_with("0::/")) {}
        if (!path.starts_with("0::/")) return false;
        path.erase(0, 3);
        for (;;) {
            std::ifstream budget("/sys/fs/cgroup" + path + "/cpu.max");
            std::string quota;
            unsigned long period;
            if (budget >> quota >> period && quota != "max") {
                unsigned long allowed;
                const auto parsed = std::from_chars(quota.data(), quota.data() + quota.size(), allowed);
                if (parsed.ec != std::errc{} || parsed.ptr != quota.data() + quota.size() ||
                    !period || allowed < period) return false;
            }
            const auto slash = path.find_last_of('/');
            if (!slash) {
                if (path.empty() || path == "/") break;
                path = "/";
            } else path.resize(slash);
        }
        return true;
    }

    ssize_t read_once(char* data, size_t size) const {
        ssize_t count;
        do { count = ::read(fd_, data, size); } while (count < 0 && errno == EINTR);
        return count;
    }

    const int fd_;
    const unsigned query_window_;
    const unsigned write_window_;
    int flags_ = -1;
};
