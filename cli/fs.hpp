// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "console.hpp"

namespace blz {
namespace cli {

// ASCII case-insensitive equality against a lowercase literal.
inline bool ascii_iequals(const std::string& s, const char* lower_lit) noexcept {
    size_t i = 0u;
    while (i < s.size() && lower_lit[i] != '\0') {
        const char a  = s[i];
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + ('a' - 'A')) : a;
        if (la != lower_lit[i]) {
            return false;
        }
        ++i;
    }
    return i == s.size() && lower_lit[i] == '\0';
}

// Return true if `path` denotes the platform null sink (NUL on Windows, /dev/null on POSIX).
inline bool is_null_device_path(const std::string& path) noexcept {
#ifdef _WIN32
    return ascii_iequals(path, "nul")
        || ascii_iequals(path, "\\\\.\\nul")
        || ascii_iequals(path, "//./nul");
#else
    if (path == "/dev/null") {
        return true;
    }
#if defined(__unix__) || defined(__APPLE__)
    struct stat st{};
    struct stat devnull{};
    if (!path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISCHR(st.st_mode)
        && ::stat("/dev/null", &devnull) == 0) {
        return st.st_dev == devnull.st_dev && st.st_ino == devnull.st_ino;
    }
#endif
    return false;
#endif
}

inline std::string display_basename(const std::string& path) {
    const size_t sep = path.find_last_of("/\\");
    if (sep == std::string::npos || sep + 1u >= path.size()) {
        return path;
    }
    return path.substr(sep + 1u);
}

// Return true if the basename of `path` has a non-empty stem followed by `ext`
// (ASCII case-insensitive match; dotfiles named exactly `ext` return false).
inline bool has_file_extension_icase(const std::string& path, const char* ext) noexcept {
    if (ext == nullptr || ext[0] == '\0') {
        return false;
    }
    const size_t ext_len  = std::strlen(ext);
    const size_t sep      = path.find_last_of("/\\");
    const size_t base_pos = (sep == std::string::npos) ? 0u : (sep + 1u);
    const size_t base_len = path.size() - base_pos;
    if (base_len <= ext_len) {
        return false;
    }
    const size_t start = path.size() - ext_len;
    for (size_t i = 0u; i < ext_len; ++i) {
        const char a  = path[start + i];
        const char b  = ext[i];
        const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + ('a' - 'A')) : a;
        const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b + ('a' - 'A')) : b;
        if (la != lb) {
            return false;
        }
    }
    return true;
}

enum class RemoveStatus : uint8_t {
    removed = 0u,
    skipped_non_regular,
    failed
};

#ifdef _WIN32

inline bool is_name_surrogate_reparse_point(DWORD attr, DWORD reparse_tag) noexcept {
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0u) {
        return false;
    }
#ifdef IsReparseTagNameSurrogate
    return IsReparseTagNameSurrogate(reparse_tag) != 0;
#else
    return (reparse_tag & 0x20000000u) != 0u;
#endif
}

inline bool path_entry_exists(const std::string& path) {
    std::wstring wpath;
    if (path.empty() || !utf8_to_wide(path, wpath)) {
        return false;
    }
    return GetFileAttributesW(wpath.c_str()) != INVALID_FILE_ATTRIBUTES;
}

inline bool path_is_symlink(const std::string& path) {
    std::wstring wpath;
    if (path.empty() || !utf8_to_wide(path, wpath)) {
        return false;
    }
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES || (attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0u) {
        return false;
    }
    // Strip trailing slashes so FindFirstFileW queries the link entry itself (preserving drive roots).
    while (wpath.size() > 1u && (wpath.back() == L'\\' || wpath.back() == L'/')) {
        if (wpath.size() == 3u && wpath[1] == L':') {
            break;
        }
        wpath.pop_back();
    }
    WIN32_FIND_DATAW fd{};
    const HANDLE     h = FindFirstFileW(wpath.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const bool is_link = is_name_surrogate_reparse_point(fd.dwFileAttributes, fd.dwReserved0);
    FindClose(h);
    return is_link;
}

inline bool path_exists(const std::string& path) {
    std::wstring wpath;
    if (path.empty() || !utf8_to_wide(path, wpath)) {
        return false;
    }
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        return false;
    }
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0u || !path_is_symlink(path)) {
        return true;
    }
    const HANDLE h = CreateFileW(
        wpath.c_str(), 0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        CloseHandle(h);
        return true;
    }
    const DWORD gle = GetLastError();
    if (gle == ERROR_FILE_NOT_FOUND
        || gle == ERROR_PATH_NOT_FOUND
        || gle == ERROR_CANT_RESOLVE_FILENAME
        || gle == ERROR_BAD_NETPATH
        || gle == ERROR_INVALID_NAME) {
        return false;
    }
    return true;
}

inline bool path_is_nonstream_symlink(const std::string& path) {
    return path_is_symlink(path);
}

inline bool path_is_directory(const std::string& path) {
    std::wstring wpath;
    if (path.empty() || !utf8_to_wide(path, wpath)) {
        return false;
    }
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0u;
}

inline bool get_file_size(const std::string& path, uint64_t& out_size) {
    out_size = 0u;
    std::wstring wpath;
    if (path.empty() || !utf8_to_wide(path, wpath)) {
        return false;
    }
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (GetFileAttributesExW(wpath.c_str(), GetFileExInfoStandard, &fad) == 0) {
        return false;
    }
    if ((fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
        return false;
    }
    if ((fad.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        const HANDLE h = CreateFileW(
            wpath.c_str(), 0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        BY_HANDLE_FILE_INFORMATION info{};
        const BOOL ok = GetFileInformationByHandle(h, &info);
        CloseHandle(h);
        if (ok == 0 || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
            return false;
        }
        out_size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32)
                 | static_cast<uint64_t>(info.nFileSizeLow);
        return true;
    }
    out_size = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32)
             | static_cast<uint64_t>(fad.nFileSizeLow);
    return true;
}

inline bool paths_refer_to_same_file(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) {
        return false;
    }
    if (a == b) {
        return true;
    }
    std::wstring wa;
    std::wstring wb;
    if (!utf8_to_wide(a, wa) || !utf8_to_wide(b, wb)) {
        return false;
    }

    const HANDLE ha = CreateFileW(
        wa.c_str(), 0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (ha == INVALID_HANDLE_VALUE) {
        return false;
    }
    const HANDLE hb = CreateFileW(
        wb.c_str(), 0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (hb == INVALID_HANDLE_VALUE) {
        CloseHandle(ha);
        return false;
    }

#if defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0602)
    FILE_ID_INFO ida{};
    FILE_ID_INFO idb{};
    if (GetFileInformationByHandleEx(ha, FileIdInfo, &ida, sizeof(ida)) != 0
        && GetFileInformationByHandleEx(hb, FileIdInfo, &idb, sizeof(idb)) != 0) {
        bool any_nz = false;
        for (size_t i = 0u; i < sizeof(ida.FileId.Identifier); ++i) {
            if (ida.FileId.Identifier[i] != 0u || idb.FileId.Identifier[i] != 0u) {
                any_nz = true;
                break;
            }
        }
        if (ida.VolumeSerialNumber != 0u && any_nz) {
            CloseHandle(ha);
            CloseHandle(hb);
            return ida.VolumeSerialNumber == idb.VolumeSerialNumber
                && std::memcmp(&ida.FileId, &idb.FileId, sizeof(ida.FileId)) == 0;
        }
    }
#endif

    BY_HANDLE_FILE_INFORMATION ia{};
    BY_HANDLE_FILE_INFORMATION ib{};
    const BOOL oka = GetFileInformationByHandle(ha, &ia);
    const BOOL okb = GetFileInformationByHandle(hb, &ib);
    CloseHandle(ha);
    CloseHandle(hb);
    if (oka != 0 && okb != 0
        && ia.dwVolumeSerialNumber != 0u
        && (ia.nFileIndexHigh != 0u || ia.nFileIndexLow != 0u)) {
        return ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber
            && ia.nFileIndexHigh == ib.nFileIndexHigh
            && ia.nFileIndexLow == ib.nFileIndexLow;
    }
    return false;
}

inline RemoveStatus remove_file_status(const std::string& path,
                                       bool               allow_symlink = false,
                                       std::string*       out_err       = nullptr) {
    if (out_err != nullptr) {
        out_err->clear();
    }
    if (path.empty()) {
        return RemoveStatus::failed;
    }
    if (is_null_device_path(path)) {
        return RemoveStatus::skipped_non_regular;
    }
    if (!allow_symlink && path_is_symlink(path)) {
        if (out_err != nullptr) {
            *out_err = ": symbolic link";
        }
        return RemoveStatus::failed;
    }
    std::wstring wpath;
    if (!utf8_to_wide(path, wpath)) {
        if (out_err != nullptr) {
            *out_err = ": invalid UTF-8 path";
        }
        return RemoveStatus::failed;
    }
    const DWORD attr = GetFileAttributesW(wpath.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0u) {
        if (out_err != nullptr) {
            *out_err = ": not a regular file";
        }
        return RemoveStatus::skipped_non_regular;
    }
    if (DeleteFileW(wpath.c_str()) == 0) {
        if (out_err != nullptr) {
            *out_err = format_win32_error_suffix(GetLastError());
        }
        return RemoveStatus::failed;
    }
    return RemoveStatus::removed;
}

#else

#if defined(__unix__) || defined(__APPLE__)

inline bool path_exists(const std::string& path) noexcept {
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

inline bool path_entry_exists(const std::string& path) noexcept {
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    return ::lstat(path.c_str(), &st) == 0;
}

inline bool path_is_symlink(const std::string& path) noexcept {
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    return ::lstat(path.c_str(), &st) == 0 && S_ISLNK(st.st_mode);
}

// True for symlinks other than stream links (e.g. /dev/fd/N process substitution FIFOs or char devices).
inline bool path_is_nonstream_symlink(const std::string& path) noexcept {
    if (!path_is_symlink(path)) {
        return false;
    }
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && (S_ISFIFO(st.st_mode) || S_ISCHR(st.st_mode))) {
        return false;
    }
    return true;
}

inline bool path_is_directory(const std::string& path) noexcept {
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline bool get_file_size(const std::string& path, uint64_t& out_size) noexcept {
    out_size = 0u;
    if (path.empty()) {
        return false;
    }
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return false;
    }
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
}

inline bool paths_refer_to_same_file(const std::string& a, const std::string& b) noexcept {
    if (a.empty() || b.empty()) {
        return false;
    }
    if (a == b) {
        return true;
    }
    struct stat sa{};
    struct stat sb{};
    if (::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0) {
        return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
    }
    return false;
}

inline RemoveStatus remove_file_status(const std::string& path,
                                       bool               allow_symlink = false,
                                       std::string*       out_err       = nullptr) {
    if (out_err != nullptr) {
        out_err->clear();
    }
    if (path.empty()) {
        return RemoveStatus::failed;
    }
    if (is_null_device_path(path)) {
        return RemoveStatus::skipped_non_regular;
    }
    struct stat lst{};
    if (::lstat(path.c_str(), &lst) != 0) {
        if (out_err != nullptr) {
            *out_err = format_errno_suffix(errno);
        }
        return RemoveStatus::failed;
    }
    if (S_ISLNK(lst.st_mode)) {
        if (!allow_symlink) {
            if (out_err != nullptr) {
                *out_err = ": symbolic link";
            }
            return RemoveStatus::failed;
        }
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0 && (S_ISFIFO(st.st_mode) || S_ISCHR(st.st_mode))) {
            if (out_err != nullptr) {
                *out_err = ": not a regular file";
            }
            return RemoveStatus::skipped_non_regular;
        }
    } else if (!S_ISREG(lst.st_mode)) {
        if (out_err != nullptr) {
            *out_err = ": not a regular file";
        }
        return RemoveStatus::skipped_non_regular;
    }
    if (::unlink(path.c_str()) != 0) {
        if (out_err != nullptr) {
            *out_err = format_errno_suffix(errno);
        }
        return RemoveStatus::failed;
    }
    return RemoveStatus::removed;
}

#else

inline bool path_exists(const std::string& path) noexcept {
    if (path.empty()) {
        return false;
    }
    std::FILE* const fp = std::fopen(path.c_str(), "rb");
    if (fp != nullptr) {
        std::fclose(fp);
        return true;
    }
    return false;
}

inline bool path_entry_exists(const std::string& path) noexcept {
    return path_exists(path);
}

inline bool path_is_symlink(const std::string& /*path*/) noexcept {
    return false;
}

inline bool path_is_nonstream_symlink(const std::string& /*path*/) noexcept {
    return false;
}

inline bool path_is_directory(const std::string& /*path*/) noexcept {
    return false;
}

inline bool get_file_size(const std::string& path, uint64_t& out_size) noexcept {
    out_size = 0u;
    if (path.empty()) {
        return false;
    }
    std::FILE* const fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return false;
    }
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long pos = std::ftell(fp);
    std::fclose(fp);
    if (pos < 0) {
        return false;
    }
    out_size = static_cast<uint64_t>(pos);
    return true;
}

inline bool paths_refer_to_same_file(const std::string& a, const std::string& b) noexcept {
    return !a.empty() && a == b;
}

inline RemoveStatus remove_file_status(const std::string& path,
                                       bool               allow_symlink = false,
                                       std::string*       out_err       = nullptr) {
    (void)allow_symlink;
    if (out_err != nullptr) {
        out_err->clear();
    }
    if (path.empty()) {
        return RemoveStatus::failed;
    }
    if (is_null_device_path(path)) {
        return RemoveStatus::skipped_non_regular;
    }
    if (std::remove(path.c_str()) != 0) {
        if (out_err != nullptr) {
            *out_err = format_errno_suffix(errno);
        }
        return RemoveStatus::failed;
    }
    return RemoveStatus::removed;
}

#endif

#endif // _WIN32

inline bool remove_file(const std::string& path,
                        bool               allow_symlink = false,
                        std::string*       out_err       = nullptr) {
    return remove_file_status(path, allow_symlink, out_err) == RemoveStatus::removed;
}

} // namespace cli
} // namespace blz
