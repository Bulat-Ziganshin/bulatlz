// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "console.hpp"
#include "fs.hpp"
#include "signals.hpp"

namespace blz {
namespace cli {

// Uninitialized RAII byte buffer that avoids zero-filling or pre-faulting large allocations.
class RawBuffer {
public:
    RawBuffer() noexcept = default;
    ~RawBuffer() noexcept { reset(); }

    RawBuffer(const RawBuffer&)            = delete;
    RawBuffer& operator=(const RawBuffer&) = delete;

    RawBuffer(RawBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.size_ = 0u;
        other.cap_  = 0u;
    }

    RawBuffer& operator=(RawBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_       = other.data_;
            size_       = other.size_;
            cap_        = other.cap_;
            other.data_ = nullptr;
            other.size_ = 0u;
            other.cap_  = 0u;
        }
        return *this;
    }

    void reset() noexcept {
        std::free(data_);
        data_ = nullptr;
        size_ = 0u;
        cap_  = 0u;
    }

    void clear() noexcept { size_ = 0u; }

    void reserve_uninit(size_t new_cap, bool preserve = false) {
        if (new_cap <= cap_) {
            return;
        }
        if (preserve && size_ > 0u) {
            void* const p = std::realloc(data_, new_cap);
            if (p == nullptr) {
                throw std::bad_alloc();
            }
            data_ = static_cast<uint8_t*>(p);
            cap_  = new_cap;
        } else {
            // Free first so peak memory does not double during reallocation.
            reset();
            void* const p = std::malloc(new_cap);
            if (p == nullptr) {
                throw std::bad_alloc();
            }
            data_ = static_cast<uint8_t*>(p);
            cap_  = new_cap;
        }
    }

    // Set logical size without zero-initializing bytes; discards old contents if reallocation is needed.
    void resize_discard(size_t new_size) {
        if (new_size > cap_) {
            reserve_uninit(new_size, false);
        }
        size_ = new_size;
    }

    // Set logical size preserving existing [0..min(size_, new_size)) bytes (exponential growth).
    void resize_uninit(size_t new_size) {
        if (new_size > cap_) {
            size_t grown = (cap_ > 0u) ? cap_ : (size_t{256} << 10);
            while (grown < new_size) {
                if (grown > std::numeric_limits<size_t>::max() / 2u) {
                    grown = new_size;
                    break;
                }
                grown *= 2u;
            }
            reserve_uninit(grown, true);
        }
        size_ = new_size;
    }

    uint8_t*       data() noexcept { return data_; }
    const uint8_t* data() const noexcept { return data_; }
    size_t         size() const noexcept { return size_; }
    size_t         capacity() const noexcept { return cap_; }
    bool           empty() const noexcept { return size_ == 0u; }

    uint8_t&       operator[](size_t i) noexcept { return data_[i]; }
    const uint8_t& operator[](size_t i) const noexcept { return data_[i]; }

private:
    uint8_t* data_ = nullptr;
    size_t   size_ = 0u;
    size_t   cap_  = 0u;
};

inline void buf_resize_discard(std::vector<uint8_t>& buf, size_t n) { buf.resize(n); }
inline void buf_resize_discard(RawBuffer& buf, size_t n) { buf.resize_discard(n); }
inline void buf_resize_preserve(std::vector<uint8_t>& buf, size_t n) { buf.resize(n); }
inline void buf_resize_preserve(RawBuffer& buf, size_t n) { buf.resize_uninit(n); }

struct FileMetadata {
    bool valid = false;
#ifdef _WIN32
    FILETIME mtime{};
    bool     has_mtime = false;
#elif defined(__unix__) || defined(__APPLE__)
    mode_t          mode      = 0;
    bool            has_mode  = false;
    struct timespec mtime{};
    bool            has_mtime = false;
#endif

    bool restrict_initial_mode() const noexcept {
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        return valid && has_mode;
#else
        return false;
#endif
    }
};

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
inline void populate_posix_file_metadata(const struct stat& st, FileMetadata& meta) noexcept {
    meta.mode     = st.st_mode & static_cast<mode_t>(0777);
    meta.has_mode = true;
#if defined(__APPLE__)
    meta.mtime     = st.st_mtimespec;
    meta.has_mtime = true;
#elif defined(st_mtime) || (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200809L) \
    || (defined(_XOPEN_SOURCE) && _XOPEN_SOURCE >= 700)                            \
    || (defined(__linux__)                                                         \
        && (defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE)                       \
            || defined(_BSD_SOURCE) || defined(_SVID_SOURCE)))
    meta.mtime     = st.st_mtim;
    meta.has_mtime = true;
#endif
    meta.valid = meta.has_mode || meta.has_mtime;
}
#endif

inline bool write_all(std::FILE* fp, const uint8_t* data, size_t size, std::string& err, const char* label) {
    constexpr size_t kChunk = size_t{64} << 20;
    size_t           offset = 0u;
    while (offset < size) {
        if (interrupt_requested()) {
            err = "interrupted";
            return false;
        }
        const size_t want = std::min(kChunk, size - offset);
        errno             = 0;
        const size_t done = std::fwrite(data + offset, 1u, want, fp);
        if (done != want) {
            const int ec = errno;
            if (ec == EINTR) {
                if (interrupt_requested()) {
                    err = "interrupted";
                    return false;
                }
                std::clearerr(fp);
                offset += done;
                continue;
            }
            err = std::string("failed to write output '") + label + "'" + format_errno_suffix(ec);
            return false;
        }
        offset += done;
    }
    return true;
}

// Best-effort metadata propagation on an open, already-flushed regular output file.
inline void apply_output_metadata(std::FILE*          fp,
                                  const std::string&  path,
                                  const FileMetadata& meta) noexcept {
    if (fp == nullptr || !meta.valid || is_null_device_path(path)) {
        return;
    }
#ifdef _WIN32
    if (meta.has_mtime) {
        const int      fd  = _fileno(fp);
        const intptr_t raw = (fd >= 0) ? _get_osfhandle(fd) : -1;
        const HANDLE   h   = (raw != -1) ? reinterpret_cast<HANDLE>(raw) : INVALID_HANDLE_VALUE;
        if (h != INVALID_HANDLE_VALUE && GetFileType(h) == FILE_TYPE_DISK) {
            (void)SetFileTime(h, nullptr, nullptr, &meta.mtime);
        }
    }
#elif defined(__unix__) || defined(__APPLE__)
    const int fd = ::fileno(fp);
    if (fd >= 0) {
        struct stat st{};
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if (meta.has_mode) {
                (void)::fchmod(fd, meta.mode & static_cast<mode_t>(0777));
            }
#if defined(UTIME_NOW)
            if (meta.has_mtime) {
                struct timespec times[2];
                times[0].tv_sec  = 0;
                times[0].tv_nsec = UTIME_NOW;
                times[1]         = meta.mtime;
                (void)::futimens(fd, times);
            }
#endif
        }
    }
#endif
}

inline bool open_output_file(const std::string& path,
                             bool               force,
                             std::FILE*&        out_fp,
                             std::string&       err,
                             bool               restrict_mode  = false,
                             bool*              out_is_regular = nullptr) {
    out_fp = nullptr;
    if (out_is_regular != nullptr) {
        *out_is_regular = false;
    }
    if (path.empty()) {
        err = "cannot open output file ''";
        return false;
    }
    if (path_is_directory(path)) {
        err = "output path '" + path + "' is a directory";
        return false;
    }
    const bool is_null = is_null_device_path(path);
#ifdef _WIN32
    (void)restrict_mode;
    std::wstring wpath;
    if (!utf8_to_wide(path, wpath)) {
        err = "invalid UTF-8 output path '" + path + "'";
        return false;
    }
    if (is_null) {
        out_fp = _wfopen(wpath.c_str(), L"wb");
        if (out_fp == nullptr) {
            err = "cannot open output file '" + path + "': " + std::strerror(errno);
            return false;
        }
        return true;
    }
    if (!force) {
        // Guard dangling symlinks explicitly: Win32 CREATE_NEW (_O_CREAT | _O_EXCL)
        // follows a dangling symlink and would create its missing target.
        if (path_is_symlink(path)) {
            err = "'" + path + "' already exists; use -f to overwrite";
            return false;
        }
    } else {
        // Delete existing regular file or file symlink (live or dangling) before creating
        // a new file with _O_EXCL so -f replaces the link itself instead of truncating its target.
        const DWORD attr = GetFileAttributesW(wpath.c_str());
        if (attr != INVALID_FILE_ATTRIBUTES) {
            if ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
                err = "output path '" + path + "' is a directory";
                return false;
            }
            if (DeleteFileW(wpath.c_str()) == 0) {
                const DWORD gle = GetLastError();
                if (gle != ERROR_FILE_NOT_FOUND) {
                    err = "cannot replace output file '" + path + "'" + format_win32_error_suffix(gle);
                    return false;
                }
            }
        }
    }
    const int flags = _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY;
    const int fd    = _wopen(wpath.c_str(), flags, _S_IREAD | _S_IWRITE);
    if (fd < 0) {
        const int ec = errno;
        if (!force && ec == EEXIST) {
            err = "'" + path + "' already exists; use -f to overwrite";
        } else if (path_is_directory(path)) {
            err = "output path '" + path + "' is a directory";
        } else {
            err = "cannot open output file '" + path + "': " + std::strerror(ec);
        }
        return false;
    }
    bool           is_regular = false;
    const intptr_t raw        = _get_osfhandle(fd);
    if (raw != -1) {
        is_regular = (GetFileType(reinterpret_cast<HANDLE>(raw)) == FILE_TYPE_DISK);
    }
    out_fp = _fdopen(fd, "wb");
    if (out_fp == nullptr) {
        const int ec = errno;
        (void)_close(fd);
        err = "cannot open output file '" + path + "': " + std::strerror(ec);
        return false;
    }
    if (out_is_regular != nullptr) {
        *out_is_regular = is_regular;
    }
    return true;
#elif defined(__unix__) || defined(__APPLE__)
    int base_flags = O_WRONLY;
#ifdef O_CLOEXEC
    base_flags |= O_CLOEXEC;
#endif
    int fd = -1;
    if (is_null) {
        fd = ::open(path.c_str(), base_flags);
    } else {
        int nofollow_flag = 0;
#ifdef O_NOFOLLOW
        nofollow_flag = O_NOFOLLOW;
#endif
        const mode_t mode = restrict_mode ? static_cast<mode_t>(0600) : static_cast<mode_t>(0666);
        if (!force) {
            fd = ::open(path.c_str(), base_flags | O_CREAT | O_EXCL | nofollow_flag, mode);
        } else {
            // Unlink existing regular files and symlinks (including dangling ones) before
            // recreating with O_CREAT | O_EXCL | O_NOFOLLOW so `-f` never follows a symlink
            // to overwrite its target; leave special files (/dev/full, FIFOs) in place.
            bool        open_special = false;
            struct stat lst{};
            if (::lstat(path.c_str(), &lst) == 0) {
                if (S_ISDIR(lst.st_mode)) {
                    err = "output path '" + path + "' is a directory";
                    return false;
                }
                if (S_ISREG(lst.st_mode) || S_ISLNK(lst.st_mode)) {
                    if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
                        err = "cannot replace output file '" + path + "': " + std::strerror(errno);
                        return false;
                    }
                } else {
                    open_special = true;
                }
            } else if (errno != ENOENT) {
                err = "cannot open output file '" + path + "': " + std::strerror(errno);
                return false;
            }

            if (open_special) {
                fd = ::open(path.c_str(), base_flags | nofollow_flag);
                if (fd >= 0) {
                    struct stat fst{};
                    if (::fstat(fd, &fst) != 0 || S_ISREG(fst.st_mode)) {
                        (void)::close(fd);
                        fd    = -1;
                        errno = EEXIST;
                    }
                }
            } else {
                fd = ::open(path.c_str(), base_flags | O_CREAT | O_EXCL | nofollow_flag, mode);
            }
        }
    }
    if (fd < 0) {
        const int ec = errno;
        if (!force && ec == EEXIST) {
            err = "'" + path + "' already exists; use -f to overwrite";
        } else if (ec == EISDIR) {
            err = "output path '" + path + "' is a directory";
        } else {
            err = "cannot open output file '" + path + "': " + std::strerror(ec);
        }
        return false;
    }
    bool is_regular = false;
    if (!is_null) {
        struct stat fst{};
        if (::fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode)) {
            is_regular = true;
        }
    }
    out_fp = ::fdopen(fd, "wb");
    if (out_fp == nullptr) {
        const int ec = errno;
        (void)::close(fd);
        err = "cannot open output file '" + path + "': " + std::strerror(ec);
        return false;
    }
    if (out_is_regular != nullptr) {
        *out_is_regular = is_regular;
    }
    return true;
#else
    (void)restrict_mode;
    if (!force && !is_null && path_exists(path)) {
        err = "'" + path + "' already exists; use -f to overwrite";
        return false;
    }
    out_fp = std::fopen(path.c_str(), "wb");
    if (out_fp == nullptr) {
        err = "cannot open output file '" + path + "': " + std::strerror(errno);
        return false;
    }
    if (out_is_regular != nullptr) {
        *out_is_regular = !is_null;
    }
    return true;
#endif
}

inline bool close_output_file(std::FILE*&         fp,
                              const std::string&  label,
                              std::string&        err,
                              const FileMetadata* meta = nullptr) {
    if (fp == nullptr) {
        return true;
    }
    std::FILE* const handle = fp;
    fp                      = nullptr;
    errno                   = 0;
    const bool flush_ok     = (std::fflush(handle) == 0);
    const int  flush_ec     = flush_ok ? 0 : errno;
    if (flush_ok && meta != nullptr && meta->valid) {
        apply_output_metadata(handle, label, *meta);
    }
    errno               = 0;
    const bool close_ok = (std::fclose(handle) == 0);
    const int  close_ec = close_ok ? 0 : errno;
    if (!flush_ok || !close_ok) {
        const int ec = !flush_ok ? flush_ec : close_ec;
        err = "failed to finalize output file '" + label + "'" + format_errno_suffix(ec);
        return false;
    }
    return true;
}

// Close an aborted/interrupted output FILE* without blocking on unflushed POSIX pipe/FIFO buffers.
inline void discard_output_file(std::FILE*& fp) noexcept {
    if (fp == nullptr) {
        return;
    }
    std::FILE* const handle = fp;
    fp                      = nullptr;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    const int fd = ::fileno(handle);
    if (fd >= 0) {
        const int fl = ::fcntl(fd, F_GETFL);
        if (fl >= 0 && (fl & O_NONBLOCK) == 0) {
            (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
    }
#endif
    (void)std::fclose(handle);
}

// Flush and close `fp`; if either the prior write or close failed, remove the incomplete file.
inline bool finalize_output_file(std::FILE*&         fp,
                                 const std::string&  path,
                                 bool                write_ok,
                                 const std::string&  write_err,
                                 std::string&        out_err,
                                 const FileMetadata* meta       = nullptr,
                                 bool                is_regular = true) {
    if (!write_ok) {
        discard_output_file(fp);
        if (is_regular) {
            (void)remove_file(path);
        }
        out_err = write_err;
        return false;
    }
    std::string close_err;
    const bool  close_ok = close_output_file(fp, path, close_err, meta);
    if (!close_ok) {
        if (is_regular) {
            (void)remove_file(path);
        }
        out_err = close_err;
        return false;
    }
    return true;
}

} // namespace cli
} // namespace blz
