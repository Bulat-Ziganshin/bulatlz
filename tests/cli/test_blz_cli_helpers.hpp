// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Shared helpers for the blz CLI test targets:
//   - test-blz-cli-unit
//   - test-blz-cli-mt
//   - test-blz-cli-mt-stream
//   - test-blz-cli-stream
//   - test-blz-cli-e2e
//   - test-blz-cli-bench-parity

#ifndef BULATLZ_TEST_BLZ_CLI_HELPERS_HPP
#define BULATLZ_TEST_BLZ_CLI_HELPERS_HPP

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  if defined(__unix__) || defined(__APPLE__)
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#  endif
#  include <sys/wait.h>
#endif

#ifdef BULATLZ_HAS_ZLIB
#include <zlib.h>
#endif

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
#include <zstd.h>
#endif

namespace blz_test {

namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path dir;

    explicit TempDirGuard(const std::string& prefix) {
        static std::atomic<uint64_t> seq{0u};
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#elif defined(__unix__) || defined(__APPLE__)
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#else
        const unsigned long pid = 0ul;
#endif
        const auto     stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t id    = seq.fetch_add(1u, std::memory_order_relaxed);
        dir = fs::temp_directory_path()
            / (prefix + std::to_string(pid) + "-" + std::to_string(id) + "-" + std::to_string(stamp));
        fs::create_directories(dir);
    }

    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    TempDirGuard(const TempDirGuard&)            = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value)
        : name_(name) {
        const char* prev = std::getenv(name);
        if (prev != nullptr) {
            had_prev_ = true;
            prev_val_ = prev;
        }
        apply(value);
    }

    ~ScopedEnvVar() {
        apply(had_prev_ ? prev_val_.c_str() : nullptr);
    }

    ScopedEnvVar(const ScopedEnvVar&)            = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    void apply(const char* value) noexcept {
#ifdef _WIN32
        (void)_putenv_s(name_.c_str(), (value != nullptr) ? value : "");
#else
        if (value != nullptr) {
            (void)::setenv(name_.c_str(), value, 1);
        } else {
            (void)::unsetenv(name_.c_str());
        }
#endif
    }

    std::string name_;
    bool        had_prev_ = false;
    std::string prev_val_;
};

struct XorShift64 {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    uint8_t byte() noexcept { return static_cast<uint8_t>(next()); }
};

inline std::vector<uint8_t> make_text_like(size_t n, uint64_t seed) {
    static const char* kPhrases[] = {
        "the quick brown fox jumps over the lazy dog; ",
        "bulatlz cli zstd deflate avx2 optimal parser ",
        "repeating pattern 1234567890 abcdefghijklmnopqrstuvwxyz ",
        "block boundary adaptive frequency feedback payload\n"
    };
    XorShift64           rng(seed);
    std::vector<uint8_t> out;
    out.reserve(n);
    while (out.size() < n) {
        if ((rng.next() & 7u) == 0u) {
            out.push_back(rng.byte());
        } else {
            const char*  p    = kPhrases[rng.next() & 3u];
            const size_t len  = std::strlen(p);
            const size_t take = (out.size() + len <= n) ? len : (n - out.size());
            out.insert(out.end(), reinterpret_cast<const uint8_t*>(p),
                       reinterpret_cast<const uint8_t*>(p) + take);
        }
    }
    return out;
}

inline std::vector<uint8_t> make_random(size_t n, uint64_t seed) {
    XorShift64           rng(seed);
    std::vector<uint8_t> out(n);
    for (size_t i = 0u; i < n; ++i) {
        out[i] = rng.byte();
    }
    return out;
}

inline void write_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary);
    assert(ofs.good());
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    ofs.flush();
    assert(ofs.good());
}

inline std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    assert(ifs.good());
    const std::streampos pos = ifs.tellg();
    assert(pos >= 0);
    std::vector<uint8_t> buf(static_cast<size_t>(pos));
    ifs.seekg(0, std::ios::beg);
    if (!buf.empty()) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        assert(ifs.good());
    }
    return buf;
}

inline std::string read_text(const fs::path& p) {
    const std::vector<uint8_t> b = read_bytes(p);
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

inline bool is_valid_utf8(const std::string& s) {
    size_t i = 0u;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= s.size() || (static_cast<uint8_t>(s[i + 1u]) & 0xC0u) != 0x80u) {
                return false;
            }
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= s.size()) {
                return false;
            }
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
                return false;
            }
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) {
                return false;
            }
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= s.size()) {
                return false;
            }
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) {
                return false;
            }
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

inline std::string quote_arg(const std::string& s) {
#ifdef _WIN32
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') {
            out += "\\\"";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
#endif
}

struct CmdResult {
    int                  exit_code = -1;
    std::vector<uint8_t> stdout_bytes;
    std::string          stderr_text;

    std::string stdout_text() const {
        return std::string(reinterpret_cast<const char*>(stdout_bytes.data()), stdout_bytes.size());
    }
};

inline CmdResult run_blz(const fs::path&                 blz_exe,
                         const fs::path&                 tmp_dir,
                         const std::vector<std::string>& args,
                         const fs::path*                 stdin_file = nullptr) {
    const fs::path out_file = tmp_dir / "_cmd_stdout.bin";
    const fs::path err_file = tmp_dir / "_cmd_stderr.txt";

    std::string inner = quote_arg(blz_exe.string());
    for (const std::string& a : args) {
        inner.push_back(' ');
        inner += quote_arg(a);
    }
    if (stdin_file != nullptr) {
        inner += " < " + quote_arg(stdin_file->string());
    }
    inner += " > " + quote_arg(out_file.string()) + " 2> " + quote_arg(err_file.string());

#ifdef _WIN32
    // Wrap the whole command in an outer pair of quotes so cmd.exe /c preserves inner quotes.
    const std::string cmd = "\"" + inner + "\"";
    const int         raw = std::system(cmd.c_str());
    const int         rc  = raw;
#else
    const int raw = std::system(inner.c_str());
    const int rc  = (raw >= 0 && WIFEXITED(raw)) ? WEXITSTATUS(raw) : -1;
#endif

    CmdResult res;
    res.exit_code    = rc;
    res.stdout_bytes = read_bytes(out_file);
    res.stderr_text  = read_text(err_file);
    return res;
}

#ifdef _WIN32
inline std::wstring utf8_to_wide_test(const std::string& utf8) {
    if (utf8.empty()) {
        return std::wstring();
    }
    const int wlen = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        nullptr, 0);
    assert(wlen > 0);
    std::wstring w(static_cast<size_t>(wlen), L'\0');
    const int written = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        &w[0], wlen);
    assert(written == wlen);
    return w;
}

inline std::wstring quote_arg_wide(const std::wstring& s) {
    std::wstring out = L"\"";
    size_t       bs  = 0u;
    for (wchar_t c : s) {
        if (c == L'\\') {
            ++bs;
        } else if (c == L'"') {
            out.append(bs * 2u + 1u, L'\\');
            out.push_back(L'"');
            bs = 0u;
        } else {
            out.append(bs, L'\\');
            out.push_back(c);
            bs = 0u;
        }
    }
    out.append(bs * 2u, L'\\');
    out.push_back(L'"');
    return out;
}

inline fs::path path_from_utf8(const std::string& utf8) {
    return fs::path(utf8_to_wide_test(utf8));
}

inline std::string path_to_utf8(const fs::path& p) {
    const std::wstring w = p.wstring();
    if (w.empty()) {
        return std::string();
    }
    const int ulen = WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
        nullptr, 0, nullptr, nullptr);
    assert(ulen > 0);
    std::string u(static_cast<size_t>(ulen), '\0');
    const int written = WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
        &u[0], ulen, nullptr, nullptr);
    assert(written == ulen);
    return u;
}

inline CmdResult run_blz_utf8(const fs::path&                 blz_exe,
                              const fs::path&                 tmp_dir,
                              const std::vector<std::string>& utf8_args) {
    const fs::path out_file = tmp_dir / L"_cmd_stdout_u.bin";
    const fs::path err_file = tmp_dir / L"_cmd_stderr_u.txt";

    std::wstring cmdline = quote_arg_wide(blz_exe.wstring());
    for (const std::string& a : utf8_args) {
        cmdline.push_back(L' ');
        cmdline += quote_arg_wide(utf8_to_wide_test(a));
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    const HANDLE h_in = CreateFileW(
        L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
        &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    const HANDLE h_out = CreateFileW(
        out_file.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
        &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    const HANDLE h_err = CreateFileW(
        err_file.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
        &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    assert(h_in != INVALID_HANDLE_VALUE);
    assert(h_out != INVALID_HANDLE_VALUE);
    assert(h_err != INVALID_HANDLE_VALUE);

    STARTUPINFOW si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdInput  = h_in;
    si.hStdOutput = h_out;
    si.hStdError  = h_err;

    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(
        blz_exe.c_str(), &cmdline[0],
        nullptr, nullptr, TRUE, 0,
        nullptr, tmp_dir.c_str(), &si, &pi);
    assert(ok != 0);

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1u;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(h_in);
    CloseHandle(h_out);
    CloseHandle(h_err);

    CmdResult res;
    res.exit_code    = static_cast<int>(exit_code);
    res.stdout_bytes = read_bytes(out_file);
    res.stderr_text  = read_text(err_file);
    return res;
}
#else
inline fs::path path_from_utf8(const std::string& utf8) {
    return fs::path(utf8);
}

inline std::string path_to_utf8(const fs::path& p) {
    return p.string();
}

inline CmdResult run_blz_utf8(const fs::path&                 blz_exe,
                              const fs::path&                 tmp_dir,
                              const std::vector<std::string>& utf8_args) {
    return run_blz(blz_exe, tmp_dir, utf8_args);
}
#endif

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
inline void verify_zstd_single_frame(const std::vector<uint8_t>& compressed,
                                     const std::vector<uint8_t>& expected) {
    const unsigned long long fcs = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
    assert(fcs == expected.size());
    std::vector<uint8_t> decoded(expected.size() + 64u);
    const size_t dec_sz = ZSTD_decompress(decoded.data(), decoded.size(),
                                          compressed.data(), compressed.size());
    assert(!ZSTD_isError(dec_sz));
    assert(dec_sz == expected.size());
    if (!expected.empty()) {
        assert(std::memcmp(decoded.data(), expected.data(), expected.size()) == 0);
    }
}

inline void verify_zstd_concatenated(const std::vector<uint8_t>& compressed,
                                     const std::vector<uint8_t>& expected) {
    ZSTD_DStream* const ds = ZSTD_createDStream();
    assert(ds != nullptr);
    const size_t init_ret = ZSTD_initDStream(ds);
    assert(!ZSTD_isError(init_ret));

    ZSTD_inBuffer        in{compressed.data(), compressed.size(), 0u};
    std::vector<uint8_t> decoded;
    std::vector<uint8_t> chunk(65536u);

    while (in.pos < in.size) {
        ZSTD_outBuffer out{chunk.data(), chunk.size(), 0u};
        const size_t   ret = ZSTD_decompressStream(ds, &out, &in);
        assert(!ZSTD_isError(ret));
        decoded.insert(decoded.end(), chunk.begin(),
                       chunk.begin() + static_cast<ptrdiff_t>(out.pos));
    }
    ZSTD_freeDStream(ds);

    assert(decoded.size() == expected.size());
    if (!expected.empty()) {
        assert(std::memcmp(decoded.data(), expected.data(), expected.size()) == 0);
    }
}
#endif

#ifdef BULATLZ_HAS_ZLIB
inline void verify_deflate_raw(const std::vector<uint8_t>& compressed,
                               const std::vector<uint8_t>& expected) {
    z_stream zs{};
    int      ret = inflateInit2(&zs, -15);
    assert(ret == Z_OK);

    std::vector<uint8_t> decoded(expected.size() + 64u);
    zs.next_in   = const_cast<Bytef*>(compressed.data());
    zs.avail_in  = static_cast<uInt>(compressed.size());
    zs.next_out  = decoded.data();
    zs.avail_out = static_cast<uInt>(decoded.size());

    ret = inflate(&zs, Z_FINISH);
    assert(ret == Z_STREAM_END);
    assert(zs.avail_in == 0u);
    assert(zs.total_out == expected.size());
    if (!expected.empty()) {
        assert(std::memcmp(decoded.data(), expected.data(), expected.size()) == 0);
    }
    inflateEnd(&zs);
}

inline void verify_deflate_raw_chunk_standalone(const uint8_t* compressed,
                                                size_t         compressed_size,
                                                const uint8_t* expected,
                                                size_t         expected_size,
                                                bool           is_final) {
    if (!is_final) {
        // Non-final Z_FULL_FLUSH chunk must end on a byte boundary with RFC 1951 empty Stored block 00 00 FF FF.
        assert(compressed_size >= 5u);
        assert(compressed[compressed_size - 4u] == 0x00u);
        assert(compressed[compressed_size - 3u] == 0x00u);
        assert(compressed[compressed_size - 2u] == 0xFFu);
        assert(compressed[compressed_size - 1u] == 0xFFu);
    }

    z_stream zs{};
    int      ret = inflateInit2(&zs, -15);
    assert(ret == Z_OK);

    std::vector<uint8_t> decoded(expected_size + 64u);
    zs.next_in   = const_cast<Bytef*>(compressed);
    zs.avail_in  = static_cast<uInt>(compressed_size);
    zs.next_out  = decoded.data();
    zs.avail_out = static_cast<uInt>(decoded.size());

    if (is_final) {
        ret = inflate(&zs, Z_FINISH);
        assert(ret == Z_STREAM_END);
    } else {
        ret = inflate(&zs, Z_SYNC_FLUSH);
        assert(ret == Z_OK);
    }
    assert(zs.avail_in == 0u);
    assert(zs.total_out == expected_size);
    if (expected_size > 0u) {
        assert(std::memcmp(decoded.data(), expected, expected_size) == 0);
    }

    if (!is_final) {
        // Appending RFC 1951 empty final Fixed-Huffman block (BFINAL=1, BTYPE=01, EOB=0 -> 03 00)
        // must cleanly terminate the isolated chunk stream.
        uint8_t eof_blk[2] = {0x03u, 0x00u};
        zs.next_in         = eof_blk;
        zs.avail_in        = 2u;
        zs.next_out        = decoded.data() + expected_size;
        zs.avail_out       = static_cast<uInt>(decoded.size() - expected_size);
        ret                = inflate(&zs, Z_FINISH);
        assert(ret == Z_STREAM_END);
        assert(zs.avail_in == 0u);
        assert(zs.total_out == expected_size);
    }
    inflateEnd(&zs);
}
#endif

} // namespace blz_test

#endif // BULATLZ_TEST_BLZ_CLI_HELPERS_HPP
