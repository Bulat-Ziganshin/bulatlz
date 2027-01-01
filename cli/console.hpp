// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cerrno>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <limits>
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
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#ifdef __MINGW_PRINTF_FORMAT
#define BLZ_PRINTF_ATTR(fmt_idx, arg_idx) \
    __attribute__((format(__MINGW_PRINTF_FORMAT, fmt_idx, arg_idx)))
#else
#define BLZ_PRINTF_ATTR(fmt_idx, arg_idx) \
    __attribute__((format(printf, fmt_idx, arg_idx)))
#endif
#else
#define BLZ_PRINTF_ATTR(fmt_idx, arg_idx)
#endif

namespace blz {
namespace cli {

inline void set_binary_stdio() noexcept {
#ifdef _WIN32
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
}

inline std::string format_errno_suffix(int ec) {
    if (ec == 0) {
        return std::string();
    }
    const char* const msg = std::strerror(ec);
    if (msg == nullptr || msg[0] == '\0') {
        return std::string();
    }
    return std::string(": ") + msg;
}

#ifdef _WIN32
inline bool get_win32_console_handle(std::FILE* stream, HANDLE& out_handle) noexcept {
    out_handle = INVALID_HANDLE_VALUE;
    if (stream == nullptr) {
        return false;
    }
    const int fd = _fileno(stream);
    if (fd < 0) {
        return false;
    }
    const intptr_t raw = _get_osfhandle(fd);
    if (raw == -1) {
        return false;
    }
    const HANDLE h = reinterpret_cast<HANDLE>(raw);
    if (h == INVALID_HANDLE_VALUE || h == nullptr) {
        return false;
    }
    DWORD mode = 0u;
    if (GetConsoleMode(h, &mode) == 0) {
        return false;
    }
    out_handle = h;
    return true;
}
#endif

inline bool is_stdin_tty() noexcept {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    return get_win32_console_handle(stdin, h);
#else
    return isatty(STDIN_FILENO) != 0;
#endif
}

inline bool is_stdout_tty() noexcept {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    return get_win32_console_handle(stdout, h);
#else
    return isatty(STDOUT_FILENO) != 0;
#endif
}

namespace utf8_detail {

inline uint32_t codepoint_display_cols(uint32_t cp) noexcept {
    if (cp < 0x20u || (cp >= 0x7Fu && cp < 0xA0u)) {
        return 0u;
    }
    // Combining marks and variation selectors (zero terminal columns).
    if ((cp >= 0x0300u && cp <= 0x036Fu)
        || (cp >= 0x1AB0u && cp <= 0x1AFFu)
        || (cp >= 0x1DC0u && cp <= 0x1DFFu)
        || (cp >= 0x20D0u && cp <= 0x20FFu)
        || (cp >= 0xFE00u && cp <= 0xFE0Fu)
        || (cp >= 0xFE20u && cp <= 0xFE2Fu)) {
        return 0u;
    }
    // East Asian Wide / Fullwidth and common Emoji ranges (2 terminal columns).
    if (cp >= 0x1100u
        && (cp <= 0x115Fu || cp == 0x2329u || cp == 0x232Au
            || (cp >= 0x2E80u && cp <= 0xA4CFu && cp != 0x303Fu)
            || (cp >= 0xAC00u && cp <= 0xD7A3u)
            || (cp >= 0xF900u && cp <= 0xFAFFu)
            || (cp >= 0xFE10u && cp <= 0xFE19u)
            || (cp >= 0xFE30u && cp <= 0xFE6Fu)
            || (cp >= 0xFF00u && cp <= 0xFF60u)
            || (cp >= 0xFFE0u && cp <= 0xFFE6u)
            || (cp >= 0x1F300u && cp <= 0x1F64Fu)
            || (cp >= 0x1F900u && cp <= 0x1F9FFu)
            || (cp >= 0x20000u && cp <= 0x3FFFDu))) {
        return 2u;
    }
    return 1u;
}

inline void decode_next(const std::string& s,
                        size_t             pos,
                        size_t&            next_pos,
                        uint32_t&          out_cols) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        next_pos = pos + 1u;
        out_cols = (b0 >= 0x20u && b0 != 0x7Fu) ? 1u : 0u;
        return;
    }
    if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && pos + 1u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x1Fu) << 6)
                              | (static_cast<uint32_t>(b1) & 0x3Fu);
            next_pos = pos + 2u;
            out_cols = codepoint_display_cols(cp);
            return;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u
            && (b0 != 0xE0u || b1 >= 0xA0u)
            && (b0 != 0xEDu || b1 < 0xA0u)) {
            const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x0Fu) << 12)
                              | ((static_cast<uint32_t>(b1) & 0x3Fu) << 6)
                              | (static_cast<uint32_t>(b2) & 0x3Fu);
            next_pos = pos + 3u;
            out_cols = codepoint_display_cols(cp);
            return;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && pos + 3u < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u
            && (b0 != 0xF0u || b1 >= 0x90u)
            && (b0 != 0xF4u || b1 < 0x90u)) {
            const uint32_t cp = ((static_cast<uint32_t>(b0) & 0x07u) << 18)
                              | ((static_cast<uint32_t>(b1) & 0x3Fu) << 12)
                              | ((static_cast<uint32_t>(b2) & 0x3Fu) << 6)
                              | (static_cast<uint32_t>(b3) & 0x3Fu);
            next_pos = pos + 4u;
            out_cols = codepoint_display_cols(cp);
            return;
        }
    }
    next_pos = pos + 1u;
    out_cols = 1u;
}

} // namespace utf8_detail

// Estimate terminal column width of a UTF-8 string without locale dependencies.
inline size_t utf8_display_width(const std::string& s) noexcept {
    size_t total = 0u;
    size_t pos   = 0u;
    while (pos < s.size()) {
        size_t   next = pos + 1u;
        uint32_t cols = 1u;
        utf8_detail::decode_next(s, pos, next, cols);
        total += cols;
        pos = next;
    }
    return total;
}

/*
 * Keep the trailing suffix of `s` that fits within `target_cols` display columns
 * without ever splitting a UTF-8 codepoint or detaching combining marks, then
 * right-pad with spaces to `target_cols` columns.
 */
inline std::string utf8_tail_padded(const std::string& s, size_t target_cols) {
    struct ClusterSpan {
        size_t pos;
        size_t cols;
    };
    std::vector<ClusterSpan> spans;
    spans.reserve(s.size());

    size_t pos = 0u;
    while (pos < s.size()) {
        size_t   next = pos + 1u;
        uint32_t cols = 1u;
        utf8_detail::decode_next(s, pos, next, cols);
        if (cols == 0u && !spans.empty()) {
            // Keep zero-width combining marks attached to their base cluster.
        } else {
            ClusterSpan sp;
            sp.pos  = pos;
            sp.cols = cols;
            spans.push_back(sp);
        }
        pos = next;
    }

    size_t start_pos = s.size();
    size_t used_cols = 0u;
    size_t idx       = spans.size();
    while (idx > 0u) {
        const ClusterSpan& sp = spans[idx - 1u];
        if (used_cols + sp.cols > target_cols) {
            break;
        }
        used_cols += sp.cols;
        start_pos = sp.pos;
        --idx;
    }

    std::string out = s.substr(start_pos);
    if (used_cols < target_cols) {
        out.append(target_cols - used_cols, ' ');
    }
    return out;
}

#ifdef _WIN32

inline bool utf8_to_wide(const std::string& utf8, std::wstring& out) {
    out.clear();
    if (utf8.empty()) {
        return true;
    }
    if (utf8.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int wlen = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        nullptr, 0);
    if (wlen <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(wlen));
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        &out[0], wlen);
    if (written != wlen) {
        out.clear();
        return false;
    }
    return true;
}

// Lossy UTF-8 -> UTF-16 conversion for console diagnostics (replaces invalid bytes with U+FFFD).
inline bool utf8_to_wide_display(const char* utf8, size_t len, std::wstring& out) {
    out.clear();
    if (utf8 == nullptr || len == 0u) {
        return true;
    }
    if (len > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int wlen = MultiByteToWideChar(
        CP_UTF8, 0, utf8, static_cast<int>(len), nullptr, 0);
    if (wlen <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(wlen));
    const int written = MultiByteToWideChar(
        CP_UTF8, 0, utf8, static_cast<int>(len), &out[0], wlen);
    if (written != wlen) {
        out.clear();
        return false;
    }
    return true;
}

inline bool wide_to_utf8(const wchar_t* wide, std::string& out) {
    out.clear();
    if (wide == nullptr || wide[0] == L'\0') {
        return true;
    }
    const size_t wlen_sz = std::wcslen(wide);
    if (wlen_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int wlen = static_cast<int>(wlen_sz);
    const int ulen = WideCharToMultiByte(
        CP_UTF8, 0, wide, wlen, nullptr, 0, nullptr, nullptr);
    if (ulen <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(ulen));
    const int written = WideCharToMultiByte(
        CP_UTF8, 0, wide, wlen, &out[0], ulen, nullptr, nullptr);
    if (written != ulen) {
        out.clear();
        return false;
    }
    return true;
}

inline std::string format_win32_error_suffix(DWORD gle) {
    if (gle == ERROR_SUCCESS) {
        return std::string();
    }
    switch (gle) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
            return format_errno_suffix(ENOENT);
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION:
            return format_errno_suffix(EACCES);
        case ERROR_DISK_FULL:
            return format_errno_suffix(ENOSPC);
        case ERROR_WRITE_PROTECT:
            return format_errno_suffix(EROFS);
        default:
            break;
    }
    wchar_t*    wide_buf = nullptr;
    const DWORD flags    = FORMAT_MESSAGE_ALLOCATE_BUFFER
                         | FORMAT_MESSAGE_FROM_SYSTEM
                         | FORMAT_MESSAGE_IGNORE_INSERTS;
    DWORD n = FormatMessageW(
        flags, nullptr, gle, MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US),
        reinterpret_cast<LPWSTR>(&wide_buf), 0u, nullptr);
    if (n == 0u || wide_buf == nullptr) {
        n = FormatMessageW(
            flags, nullptr, gle, 0u,
            reinterpret_cast<LPWSTR>(&wide_buf), 0u, nullptr);
    }
    if (n == 0u || wide_buf == nullptr) {
        return ": error " + std::to_string(static_cast<unsigned long>(gle));
    }
    std::string utf8;
    const bool  ok = wide_to_utf8(wide_buf, utf8);
    LocalFree(wide_buf);
    if (!ok) {
        return ": error " + std::to_string(static_cast<unsigned long>(gle));
    }
    while (!utf8.empty() && (utf8.back() == '\r' || utf8.back() == '\n' || utf8.back() == ' ')) {
        utf8.pop_back();
    }
    return utf8.empty() ? std::string() : (": " + utf8);
}

inline bool collect_utf8_args(std::vector<std::string>& storage,
                              std::vector<char*>&       argv_out) {
    int       wargc = 0;
    wchar_t** wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv == nullptr || wargc <= 0) {
        if (wargv != nullptr) {
            LocalFree(wargv);
        }
        return false;
    }

    storage.clear();
    storage.reserve(static_cast<size_t>(wargc));
    for (int i = 0; i < wargc; ++i) {
        std::string utf8;
        if (!wide_to_utf8(wargv[i], utf8)) {
            LocalFree(wargv);
            storage.clear();
            return false;
        }
        storage.push_back(utf8);
    }
    LocalFree(wargv);

    argv_out.clear();
    argv_out.reserve(storage.size() + 1u);
    for (size_t i = 0u; i < storage.size(); ++i) {
        argv_out.push_back(&storage[i][0]);
    }
    argv_out.push_back(nullptr);
    return true;
}

#endif // _WIN32

inline void utf8_vfprintf(std::FILE* stream, const char* fmt, va_list ap) {
#ifdef _WIN32
    HANDLE con = INVALID_HANDLE_VALUE;
    if (get_win32_console_handle(stream, con)) {
        char    stack_buf[512];
        va_list ap_copy;
        va_copy(ap_copy, ap);
        const int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap_copy);
        va_end(ap_copy);
        if (n <= 0) {
            return;
        }
        std::string heap_buf;
        const char* utf8_ptr = stack_buf;
        size_t      utf8_len = static_cast<size_t>(n);
        if (utf8_len >= sizeof(stack_buf)) {
            heap_buf.resize(utf8_len + 1u);
            va_list ap_copy2;
            va_copy(ap_copy2, ap);
            const int n2 = std::vsnprintf(&heap_buf[0], heap_buf.size(), fmt, ap_copy2);
            va_end(ap_copy2);
            if (n2 <= 0) {
                return;
            }
            utf8_len = static_cast<size_t>(n2);
            utf8_ptr = heap_buf.data();
        }
        std::fflush(stream);
        std::wstring wide;
        if (!utf8_to_wide_display(utf8_ptr, utf8_len, wide) || wide.empty()) {
            return;
        }
        constexpr DWORD kMaxConChunk = 16384u;
        size_t          offset       = 0u;
        while (offset < wide.size()) {
            const size_t rem   = wide.size() - offset;
            const DWORD  chunk = (rem > kMaxConChunk) ? kMaxConChunk : static_cast<DWORD>(rem);
            DWORD        wrote = 0u;
            if (WriteConsoleW(con, wide.data() + offset, chunk, &wrote, nullptr) == 0 || wrote == 0u) {
                break;
            }
            offset += static_cast<size_t>(wrote);
        }
        return;
    }
#endif
    (void)std::vfprintf(stream, fmt, ap);
}

BLZ_PRINTF_ATTR(2, 3)
inline void utf8_fprintf(std::FILE* stream, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    utf8_vfprintf(stream, fmt, ap);
    va_end(ap);
}

BLZ_PRINTF_ATTR(1, 2)
inline void utf8_printf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    utf8_vfprintf(stdout, fmt, ap);
    va_end(ap);
}

} // namespace cli
} // namespace blz
