#pragma once

#include "pipe.hpp"

#include <array>
#include <cerrno>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

class FdLines {
public:
    explicit FdLines(int fd) : source_(fd) {}

    bool next(std::string_view& line, unsigned after) {
        spill_.clear();
        for (;;) {
            if (position_ == size_) {
                if (eof_) {
                    line = spill_;
                    return !line.empty();
                }
                refill(spill_.empty() ? after : 0u);
                after = 0;
                continue;
            }

            const char* begin = chunk_.data() + position_;
            const auto* newline = static_cast<const char*>(std::memchr(begin, '\n', size_ - position_));
            if (!newline) {
                append(begin, size_ - position_);
                position_ = size_;
                continue;
            }

            const size_t length = newline - begin;
            position_ += length + 1;
            // Request views are consumed before the next call changes the chunk.
            if (MVDB_STDIN_BORROW && spill_.empty()) line = {begin, length};
            else {
                append(begin, length);
                line = spill_;
            }
            return true;
        }
    }

private:
    void refill(unsigned after) {
        const auto count = source_.read(chunk_.data(), chunk_.size(), after);
        if (count < 0) throw std::runtime_error("stdin read failed");
        position_ = 0;
        size_ = static_cast<size_t>(count);
        eof_ = count == 0;
    }

    void append(const char* data, size_t count) {
        try {
            spill_.append(data, count);
        } catch (const std::bad_alloc&) {
            throw std::runtime_error("stdin read failed");
        } catch (const std::length_error&) {
            throw std::runtime_error("stdin read failed");
        }
    }

    BoundedPipeRead source_;
    std::array<char, MVDB_STDIN_READ_KIB * 1024> chunk_;
    size_t position_ = 0;
    size_t size_ = 0;
    bool eof_ = false;
    std::string spill_;
};
