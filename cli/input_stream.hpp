// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "console.hpp"
#include "fs.hpp"
#include "io.hpp"
#include "signals.hpp"

namespace blz {
namespace cli {

/*
 * Cross-platform RAII sequential input stream with 1-byte lookahead/carry:
 *   - Supports regular files of arbitrary 64-bit size (> 4 GiB), stdin,
 *     Windows pipes/char devices, and POSIX FIFOs / non-TTY character streams.
 *   - Reports `out_eof` accurately on the final chunk so encoders never need
 *     a trailing 0-byte final block.
 *   - Detects regular-file truncation or growth mid-compression.
 */
class InputStream {
public:
    InputStream() noexcept = default;
    ~InputStream() noexcept { close(); }

    InputStream(const InputStream&)            = delete;
    InputStream& operator=(const InputStream&) = delete;

    InputStream(InputStream&& other) noexcept
        : fp_(other.fp_),
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
          fd_(other.fd_),
#endif
          owns_handle_(other.owns_handle_),
          is_stdin_(other.is_stdin_),
          known_size_(other.known_size_),
          expected_size_(other.expected_size_),
          total_delivered_(other.total_delivered_),
          has_carry_(other.has_carry_),
          carry_byte_(other.carry_byte_),
          eof_reached_(other.eof_reached_),
          meta_(other.meta_),
          label_(std::move(other.label_)) {
        other.fp_ = nullptr;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        other.fd_ = -1;
#endif
        other.owns_handle_     = false;
        other.is_stdin_        = false;
        other.known_size_      = false;
        other.expected_size_   = 0u;
        other.total_delivered_ = 0u;
        other.has_carry_       = false;
        other.carry_byte_      = 0u;
        other.eof_reached_     = false;
        other.meta_            = FileMetadata{};
    }

    InputStream& operator=(InputStream&& other) noexcept {
        if (this != &other) {
            close();
            fp_ = other.fp_;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
            fd_ = other.fd_;
#endif
            owns_handle_     = other.owns_handle_;
            is_stdin_        = other.is_stdin_;
            known_size_      = other.known_size_;
            expected_size_   = other.expected_size_;
            total_delivered_ = other.total_delivered_;
            has_carry_       = other.has_carry_;
            carry_byte_      = other.carry_byte_;
            eof_reached_     = other.eof_reached_;
            meta_            = other.meta_;
            label_           = std::move(other.label_);

            other.fp_ = nullptr;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
            other.fd_ = -1;
#endif
            other.owns_handle_     = false;
            other.is_stdin_        = false;
            other.known_size_      = false;
            other.expected_size_   = 0u;
            other.total_delivered_ = 0u;
            other.has_carry_       = false;
            other.carry_byte_      = 0u;
            other.eof_reached_     = false;
            other.meta_            = FileMetadata{};
        }
        return *this;
    }

    bool open_file(const std::string& path, std::string& err) {
        close();
        if (path.empty()) {
            err = "cannot open input file ''";
            return false;
        }

#ifdef _WIN32
        if (path_is_directory(path)) {
            err = "cannot compress directory '" + path + "'";
            return false;
        }
        std::wstring wpath;
        if (!utf8_to_wide(path, wpath)) {
            err = "invalid UTF-8 input path '" + path + "'";
            return false;
        }
        std::FILE* const fp = _wfopen(wpath.c_str(), L"rb");
        if (fp == nullptr) {
            const int ec = errno;
            err = "cannot open input file '" + path + "'" + format_errno_suffix(ec);
            return false;
        }
        const int      fd  = _fileno(fp);
        const intptr_t raw = (fd >= 0) ? _get_osfhandle(fd) : -1;
        const HANDLE   h   = (raw != -1) ? reinterpret_cast<HANDLE>(raw) : INVALID_HANDLE_VALUE;
        if (h == INVALID_HANDLE_VALUE) {
            (void)std::fclose(fp);
            err = "cannot determine size of '" + path + "'";
            return false;
        }
        const DWORD ftype = GetFileType(h);
        if (ftype == FILE_TYPE_DISK) {
            LARGE_INTEGER li{};
            if (GetFileSizeEx(h, &li) == 0 || li.QuadPart < 0) {
                const DWORD gle = GetLastError();
                (void)std::fclose(fp);
                err = "cannot determine size of '" + path + "'" + format_win32_error_suffix(gle);
                return false;
            }
            known_size_    = true;
            expected_size_ = static_cast<uint64_t>(li.QuadPart);
            FILETIME ft_write{};
            if (GetFileTime(h, nullptr, nullptr, &ft_write) != 0) {
                meta_.mtime     = ft_write;
                meta_.has_mtime = true;
                meta_.valid     = true;
            }
        } else if (ftype == FILE_TYPE_PIPE) {
            known_size_    = false;
            expected_size_ = 0u;
            meta_          = FileMetadata{};
        } else if (ftype == FILE_TYPE_CHAR) {
            DWORD mode = 0u;
            if (GetConsoleMode(h, &mode) == 0) {
                known_size_    = false;
                expected_size_ = 0u;
                meta_          = FileMetadata{};
            } else {
                (void)std::fclose(fp);
                err = "cannot determine size of '" + path + "'";
                return false;
            }
        } else {
            (void)std::fclose(fp);
            err = "cannot determine size of '" + path + "'";
            return false;
        }
        fp_          = fp;
        owns_handle_ = true;
        is_stdin_    = false;
        label_       = path;
        return true;
#elif defined(__unix__) || defined(__APPLE__)
        int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
        open_flags |= O_CLOEXEC;
#endif
        const int fd = ::open(path.c_str(), open_flags);
        if (fd < 0) {
            const int ec = errno;
            if (ec == EISDIR) {
                err = "cannot compress directory '" + path + "'";
            } else {
                err = "cannot open input file '" + path + "'" + format_errno_suffix(ec);
            }
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int ec = errno;
            (void)::close(fd);
            err = "cannot determine size of '" + path + "'" + format_errno_suffix(ec);
            return false;
        }
        if (S_ISDIR(st.st_mode)) {
            (void)::close(fd);
            err = "cannot compress directory '" + path + "'";
            return false;
        }
        if (S_ISFIFO(st.st_mode) || (S_ISCHR(st.st_mode) && ::isatty(fd) == 0)) {
            known_size_    = false;
            expected_size_ = 0u;
            meta_          = FileMetadata{};
        } else if (S_ISREG(st.st_mode) && st.st_size >= 0) {
            if (st.st_size == 0) {
                // Probe 1 byte so Linux /proc and /sys pseudo-files (S_ISREG with st_size == 0
                // that generate data on read) stream as unknown-size inputs without changing
                // the fast path for genuine empty files.
                uint8_t probe = 0u;
                ssize_t n     = 0;
                for (;;) {
                    if (interrupt_requested()) {
                        (void)::close(fd);
                        err = "interrupted";
                        return false;
                    }
                    n = ::read(fd, &probe, 1u);
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    break;
                }
                if (n < 0) {
                    const int ec = errno;
                    (void)::close(fd);
                    err = "failed to read input file '" + path + "'" + format_errno_suffix(ec);
                    return false;
                }
                if (n > 0) {
                    known_size_    = false;
                    expected_size_ = 0u;
                    has_carry_     = true;
                    carry_byte_    = probe;
                    meta_          = FileMetadata{};
                } else {
                    known_size_    = true;
                    expected_size_ = 0u;
                    populate_posix_file_metadata(st, meta_);
                }
            } else {
                known_size_    = true;
                expected_size_ = static_cast<uint64_t>(st.st_size);
                populate_posix_file_metadata(st, meta_);
            }
        } else {
            (void)::close(fd);
            err = "cannot compress non-regular file '" + path + "'";
            return false;
        }
        fd_          = fd;
        owns_handle_ = true;
        is_stdin_    = false;
        label_       = path;
        return true;
#else
        if (path_is_directory(path)) {
            err = "cannot compress directory '" + path + "'";
            return false;
        }
        std::FILE* const fp = std::fopen(path.c_str(), "rb");
        if (fp == nullptr) {
            const int ec = errno;
            err = "cannot open input file '" + path + "'" + format_errno_suffix(ec);
            return false;
        }
        uint64_t filesize = 0u;
        if (!get_file_size(path, filesize)) {
            (void)std::fclose(fp);
            err = "cannot determine size of '" + path + "'";
            return false;
        }
        fp_            = fp;
        owns_handle_   = true;
        is_stdin_      = false;
        known_size_    = true;
        expected_size_ = filesize;
        label_         = path;
        return true;
#endif
    }

    // Bind an open C FILE* as an unknown-size stream (e.g., stdin or pipe).
    bool open_cfile_stream(std::FILE* fp, const std::string& label, bool take_ownership = false) {
        close();
        if (fp == nullptr) {
            return false;
        }
        fp_            = fp;
        owns_handle_   = take_ownership;
        is_stdin_      = (fp == stdin);
        known_size_    = false;
        expected_size_ = 0u;
        meta_          = FileMetadata{};
        label_         = label;
        return true;
    }

    bool open_stdin() {
        return open_cfile_stream(stdin, "stdin", false);
    }

    void close() noexcept {
        if (owns_handle_) {
            if (fp_ != nullptr) {
                (void)std::fclose(fp_);
            }
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
            if (fd_ >= 0) {
                (void)::close(fd_);
            }
#endif
        }
        fp_ = nullptr;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        fd_ = -1;
#endif
        owns_handle_     = false;
        is_stdin_        = false;
        known_size_      = false;
        expected_size_   = 0u;
        total_delivered_ = 0u;
        has_carry_       = false;
        carry_byte_      = 0u;
        eof_reached_     = false;
        meta_            = FileMetadata{};
        label_.clear();
    }

    bool is_open() const noexcept {
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        return fp_ != nullptr || fd_ >= 0;
#else
        return fp_ != nullptr;
#endif
    }

    bool                is_stdin() const noexcept { return is_stdin_; }
    bool                known_size() const noexcept { return known_size_; }
    uint64_t            expected_size() const noexcept { return expected_size_; }
    uint64_t            total_delivered() const noexcept { return total_delivered_; }
    const FileMetadata& meta() const noexcept { return meta_; }
    const std::string&  label() const noexcept { return label_; }

    bool read_chunk(uint8_t*     dst,
                    size_t       max_bytes,
                    size_t&      out_got,
                    bool&        out_eof,
                    std::string& err) {
        out_got = 0u;
        out_eof = false;
        if (!is_open()) {
            err = "input stream is not open";
            return false;
        }
        if (max_bytes == 0u) {
            err = "read_chunk max_bytes must be > 0";
            return false;
        }
        if (eof_reached_) {
            out_eof = true;
            return true;
        }

        if (known_size_) {
            const uint64_t remaining = expected_size_ - total_delivered_;
            const size_t   want      = static_cast<size_t>(std::min<uint64_t>(max_bytes, remaining));
            size_t         got       = 0u;
            bool           hit_eof   = false;
            if (want > 0u) {
                if (dst == nullptr) {
                    err = "read_chunk destination buffer is null";
                    return false;
                }
                if (!read_raw(dst, want, got, hit_eof, err)) {
                    return false;
                }
                if (got < want) {
                    err = "input file '" + label_ + "' changed size while reading";
                    return false;
                }
            }
            total_delivered_ += static_cast<uint64_t>(got);
            out_got           = got;

            if (total_delivered_ == expected_size_) {
                uint8_t probe = 0u;
                size_t  pgot  = 0u;
                bool    peof  = false;
                if (!read_raw(&probe, 1u, pgot, peof, err)) {
                    return false;
                }
                if (pgot > 0u) {
                    err = "input file '" + label_ + "' changed size while reading";
                    return false;
                }
                eof_reached_ = true;
                out_eof      = true;
            } else {
                out_eof = false;
            }
            return true;
        }

        if (dst == nullptr) {
            err = "read_chunk destination buffer is null";
            return false;
        }

        size_t got = 0u;
        if (has_carry_) {
            dst[0]     = carry_byte_;
            has_carry_ = false;
            got        = 1u;
        }

        bool hit_eof = false;
        if (got < max_bytes) {
            size_t more = 0u;
            if (!read_raw(dst + got, max_bytes - got, more, hit_eof, err)) {
                return false;
            }
            got += more;
        }

        if (hit_eof) {
            eof_reached_ = true;
            out_eof      = true;
        } else {
            uint8_t probe = 0u;
            size_t  pgot  = 0u;
            bool    peof  = false;
            if (!read_raw(&probe, 1u, pgot, peof, err)) {
                return false;
            }
            if (pgot == 0u) {
                eof_reached_ = true;
                out_eof      = true;
            } else {
                carry_byte_ = probe;
                has_carry_  = true;
                out_eof     = false;
            }
        }

        total_delivered_ += static_cast<uint64_t>(got);
        out_got           = got;
        return true;
    }

private:
    bool read_raw(uint8_t*     dst,
                  size_t       want,
                  size_t&      out_got,
                  bool&        out_hit_eof,
                  std::string& err) {
        out_got     = 0u;
        out_hit_eof = false;
        constexpr size_t kMaxStep = size_t{64} << 20;

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        if (fd_ >= 0) {
            while (out_got < want) {
                if (interrupt_requested()) {
                    err = "interrupted";
                    return false;
                }
                const size_t  step = std::min(kMaxStep, want - out_got);
                const ssize_t n    = ::read(fd_, dst + out_got, step);
                if (n < 0) {
                    const int ec = errno;
                    if (ec == EINTR) {
                        if (interrupt_requested()) {
                            err = "interrupted";
                            return false;
                        }
                        continue;
                    }
                    err = "failed to read input file '" + label_ + "'" + format_errno_suffix(ec);
                    return false;
                }
                if (n == 0) {
                    out_hit_eof = true;
                    return true;
                }
                out_got += static_cast<size_t>(n);
            }
            return true;
        }
#endif

        while (out_got < want) {
            if (interrupt_requested()) {
                err = "interrupted";
                return false;
            }
            const size_t step = std::min(kMaxStep, want - out_got);
            errno             = 0;
            const size_t n    = std::fread(dst + out_got, 1u, step, fp_);
            out_got += n;
            if (n < step) {
                if (std::ferror(fp_)) {
                    const int ec = errno;
                    if (ec == EINTR) {
                        if (interrupt_requested()) {
                            err = "interrupted";
                            return false;
                        }
                        std::clearerr(fp_);
                        continue;
                    }
                    err = (is_stdin_ ? std::string("failed to read from stdin")
                                     : ("failed to read input file '" + label_ + "'"))
                        + format_errno_suffix(ec);
                    return false;
                }
                out_hit_eof = true;
                return true;
            }
        }
        return true;
    }

    std::FILE* fp_ = nullptr;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    int fd_ = -1;
#endif
    bool         owns_handle_     = false;
    bool         is_stdin_        = false;
    bool         known_size_      = false;
    uint64_t     expected_size_   = 0u;
    uint64_t     total_delivered_ = 0u;
    bool         has_carry_       = false;
    uint8_t      carry_byte_      = 0u;
    bool         eof_reached_     = false;
    FileMetadata meta_;
    std::string  label_;
};

static constexpr uint64_t kUnlimitedInput = std::numeric_limits<uint64_t>::max();

inline uint64_t effective_input_limit(uint64_t requested_max) noexcept {
    const uint64_t size_t_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (requested_max == kUnlimitedInput) {
        return size_t_max;
    }
    const uint64_t u32_max  = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1u;
    const uint64_t hard_max = std::min<uint64_t>(size_t_max, u32_max);
    return (requested_max > 0u && requested_max < hard_max) ? requested_max : hard_max;
}

inline const char* effective_limit_desc(const char* limit_desc) noexcept {
    return (limit_desc != nullptr && limit_desc[0] != '\0') ? limit_desc : "4 GiB one-shot limit";
}

/*
 * Drain an open InputStream into `buf`, enforcing `max_input_size`.
 * Known-size regular files allocate once upfront; unknown-size streams grow in 256 KiB steps.
 */
template <typename ByteBuf>
inline bool read_stream_all(InputStream& stream,
                            ByteBuf&     buf,
                            size_t&      out_size,
                            std::string& err,
                            uint64_t     max_input_size = 0u,
                            const char*  limit_desc     = nullptr) {
    out_size = 0u;
    buf.clear();

    const uint64_t max_size = effective_input_limit(max_input_size);
    const char*    desc     = effective_limit_desc(limit_desc);

    auto make_exceed_err = [&]() -> std::string {
        return stream.is_stdin()
                   ? (std::string("stdin input exceeds ") + desc)
                   : ("input file '" + stream.label() + "' exceeds " + desc);
    };

    if (stream.known_size()) {
        const uint64_t expected = stream.expected_size();
        if (expected > max_size) {
            err = make_exceed_err();
            return false;
        }
        const size_t total = static_cast<size_t>(expected);
        buf_resize_discard(buf, total);
        if (total == 0u) {
            out_size = 0u;
            return true;
        }
        size_t got = 0u;
        bool   eof = false;
        if (!stream.read_chunk(buf.data(), total, got, eof, err)) {
            buf.clear();
            return false;
        }
        out_size = got;
        return true;
    }

    constexpr size_t kChunk = size_t{256} << 10;
    for (;;) {
        const size_t cur = buf.size();
        if (static_cast<uint64_t>(cur) >= max_size) {
            uint8_t probe = 0u;
            size_t  pgot  = 0u;
            bool    peof  = false;
            if (!stream.read_chunk(&probe, 1u, pgot, peof, err)) {
                buf.clear();
                return false;
            }
            if (pgot > 0u) {
                buf.clear();
                err = make_exceed_err();
                return false;
            }
            break;
        }

        const size_t room = static_cast<size_t>(std::min<uint64_t>(kChunk, max_size - cur));
        buf_resize_preserve(buf, cur + room);
        size_t got = 0u;
        bool   eof = false;
        if (!stream.read_chunk(buf.data() + cur, room, got, eof, err)) {
            buf.clear();
            return false;
        }
        buf_resize_preserve(buf, cur + got);
        if (eof) {
            break;
        }
        if (static_cast<uint64_t>(buf.size()) >= max_size) {
            buf.clear();
            err = make_exceed_err();
            return false;
        }
    }

    out_size = buf.size();
    return true;
}

/*
 * Read an entire file into `buf` via InputStream.
 * When `out_meta != nullptr` and the source is a regular file, captures mtime (and POSIX mode).
 */
template <typename ByteBuf>
inline bool read_file(const std::string& path,
                      ByteBuf&           buf,
                      size_t&            out_size,
                      std::string&       err,
                      uint64_t           max_input_size = 0u,
                      const char*        limit_desc     = nullptr,
                      FileMetadata*      out_meta       = nullptr) {
    out_size = 0u;
    buf.clear();
    if (out_meta != nullptr) {
        *out_meta = FileMetadata{};
    }
    InputStream stream;
    if (!stream.open_file(path, err)) {
        return false;
    }
    if (!read_stream_all(stream, buf, out_size, err, max_input_size, limit_desc)) {
        return false;
    }
    if (out_meta != nullptr) {
        *out_meta = stream.meta();
    }
    return true;
}

/*
 * Read all bytes from stdin into `buf` via InputStream.
 */
template <typename ByteBuf>
inline bool read_stdin(ByteBuf&     buf,
                       size_t&      out_size,
                       std::string& err,
                       uint64_t     max_input_size = 0u,
                       const char*  limit_desc     = nullptr) {
    out_size = 0u;
    buf.clear();
    InputStream stream;
    if (!stream.open_stdin()) {
        err = "failed to open stdin";
        return false;
    }
    return read_stream_all(stream, buf, out_size, err, max_input_size, limit_desc);
}

} // namespace cli
} // namespace blz
