#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

class Log {
public:
    explicit Log(const std::filesystem::path& directory) {
        std::filesystem::create_directories(directory);
        const auto path = directory / "records.log";
        file_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        check(file_ >= 0);
        try {
            struct stat st {};
            check(fstat(file_, &st) == 0);
            size_ = st.st_size;
            physical_size_ = allocated_ = size_;
            const int parent = open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            check(parent >= 0);
            const int rc = fsync(parent);
            const int saved = errno;
            close(parent);
            errno = saved;
            check(rc == 0);
            read_configuration(path);
        } catch (...) {
            close(file_);
            throw;
        }
    }

    Log(const Log&) = delete;
    Log& operator=(const Log&) = delete;

    ~Log() {
        unmap();
        if (sync_file_ >= 0) close(sync_file_);
        close(file_);
    }

    uint64_t size() const { return size_; }
    size_t frame_alignment() const { return alignment_; }

    const char* bytes() {
        if (mapped_size_ != size_) {
            unmap();
            const auto view = mmap(nullptr, size_, PROT_READ, MAP_SHARED, file_, 0);
            check(view != MAP_FAILED);
            mapped_ = static_cast<const char*>(view);
            mapped_size_ = size_;
        }
        return mapped_;
    }

    void append(const char* data, size_t length) { write_at(size_, data, length); }

    void append_synced(const char* data, size_t length) {
        reserve(size_ + length);
        if (sync_mode_ != Sync::normal && length && length <= 1U << 30) {
            ssize_t count;
            do {
                if (sync_mode_ == Sync::range) {
                    struct iovec span{const_cast<char*>(data), length};
                    count = pwritev2(file_, &span, 1, size_, RWF_DSYNC);
                } else count = pwrite(sync_file_, data, length, size_);
            } while (count < 0 && errno == EINTR);
            if (count < 0) {
                check(unsupported(errno));
                sync_mode_ = Sync::normal;
            } else {
                wrote(size_ + count);
                if (static_cast<size_t>(count) == length) return;
                length -= count;
                data += count;
            }
        }
        append(data, length);
        sync();
    }

    void write_at(uint64_t offset, const char* data, size_t length) {
        reserve(offset + length);
        while (length) {
            const auto count = write_chunk(file_, data, length, offset);
            offset += count;
            wrote(offset);
            data += count;
            length -= count;
        }
    }

    void truncate(uint64_t length) {
        unmap();
        check(ftruncate(file_, length) == 0);
        size_ = physical_size_ = allocated_ = length;
    }

    void trim_reserve() {
        if (physical_size_ > size_) {
            truncate(size_);
            sync();
        }
    }

    void sync() {
        int rc;
        do { rc = fdatasync(file_); } while (rc < 0 && errno == EINTR);
        check(rc == 0);
    }

private:
    enum class Reserve { grow, keep, allocate, sparse, zero };
    enum class Sync { normal, range, open };

    static std::string_view env(const char* name) {
        const auto value = std::getenv(name);
        return value ? std::string_view(value) : std::string_view{};
    }

    void read_configuration(const std::filesystem::path& path) {
        const auto mode = env("MVDB_LAB_WAL_EXTENT");
        const auto chunk = env("MVDB_LAB_WAL_KIB");
        const auto method = env("MVDB_LAB_WAL_SYNC");
        if (mode == "keep") reserve_mode_ = Reserve::keep;
        else if (mode == "allocate") reserve_mode_ = Reserve::allocate;
        else if (mode == "sparse") reserve_mode_ = Reserve::sparse;
        else if (mode == "zero") reserve_mode_ = Reserve::zero;
        if (chunk == "256") chunk_bytes_ = 256U << 10;
        else if (chunk == "1024") chunk_bytes_ = 1U << 20;
        else if (chunk == "4096") chunk_bytes_ = 4U << 20;
        else reserve_mode_ = Reserve::grow;
        if (env("MVDB_LAB_WAL_ALIGN") == "4096") alignment_ = 4096;
        if (method == "range") sync_mode_ = Sync::range;
        else if (method == "open") {
            do { sync_file_ = open(path.c_str(), O_RDWR | O_CLOEXEC | O_DSYNC); }
            while (sync_file_ < 0 && errno == EINTR);
            if (sync_file_ >= 0) sync_mode_ = Sync::open;
        }
    }

    static bool unsupported(int error) {
        return error == EINVAL || error == EOPNOTSUPP || error == ENOSYS || error == EPERM;
    }

    static size_t write_chunk(int fd, const char* data, size_t length, uint64_t offset) {
        ssize_t count;
        const auto chunk = std::min<size_t>(length, 1U << 30);
        do { count = pwrite(fd, data, chunk, offset); } while (count < 0 && errno == EINTR);
        check(count > 0);
        return static_cast<size_t>(count);
    }

    void wrote(uint64_t end) {
        size_ = std::max(size_, end);
        physical_size_ = std::max(physical_size_, end);
        allocated_ = std::max(allocated_, end);
    }

    void reserve(uint64_t end) {
        if (reserve_mode_ == Reserve::grow || end <= allocated_) return;
        const uint64_t limit = (end + chunk_bytes_ - 1) & ~(chunk_bytes_ - 1);
        if (reserve_mode_ == Reserve::keep || reserve_mode_ == Reserve::allocate) {
            const int flags = reserve_mode_ == Reserve::keep ? FALLOC_FL_KEEP_SIZE : 0;
            int rc;
            do { rc = fallocate(file_, flags, allocated_, limit - allocated_); }
            while (rc < 0 && errno == EINTR);
            if (rc < 0) {
                check(unsupported(errno));
                reserve_mode_ = Reserve::grow;
                return;
            }
            if (reserve_mode_ == Reserve::allocate) physical_size_ = limit;
        } else if (reserve_mode_ == Reserve::sparse) {
            int rc;
            do { rc = ftruncate(file_, limit); } while (rc < 0 && errno == EINTR);
            check(rc == 0);
            physical_size_ = limit;
        } else {
            // Initialize and synchronize the extent before its first data frame.
            // The logical tail advances only for actual WAL data.
            static const std::array<char, 65536> zeros{};
            while (physical_size_ < limit) {
                const auto count = std::min<uint64_t>(zeros.size(), limit - physical_size_);
                physical_size_ += write_chunk(file_, zeros.data(), count, physical_size_);
            }
            sync();
        }
        allocated_ = limit;
    }

    void unmap() {
        if (!mapped_) return;
        munmap(const_cast<char*>(mapped_), mapped_size_);
        mapped_ = nullptr;
        mapped_size_ = 0;
    }

    static void check(bool success) {
        if (!success) throw std::system_error(errno, std::generic_category(), "records.log");
    }

    int file_;
    int sync_file_ = -1;
    const char* mapped_ = nullptr;
    uint64_t mapped_size_ = 0;
    uint64_t size_ = 0;
    uint64_t physical_size_ = 0;
    uint64_t allocated_ = 0;
    uint64_t chunk_bytes_ = 0;
    size_t alignment_ = 0;
    Reserve reserve_mode_ = Reserve::grow;
    Sync sync_mode_ = Sync::normal;
};
