// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <bulatlz.hpp>

#include "console.hpp"
#include "levels.hpp"

namespace blz {
namespace cli {

enum class Action {
    compress,
    benchmark,
    help_short,
    help_full,
    version,
    show_cparams
};

struct Options {
    Action         action    = Action::compress;
    bulatlz::Codec codec     = BULATLZ_CODEC_ZSTD;
    int            level     = kDefaultLevel;
    ParamOverrides overrides;

    bool     has_level         = false;
    bool     has_bench_end     = false;
    int      bench_end_level   = 0;
    bool     has_bench_seconds = false;
    uint32_t bench_seconds     = 3u;
    bool     has_split         = false;
    uint64_t split_size        = 0u;
    bool     separate_files    = false;
    bool     realtime_priority = false;
    bool        has_threads       = false;
    uint64_t    threads           = 1u;
    AutoThreads auto_threads      = AutoThreads::physical;

    bool        force      = false;
    bool        remove_src = false;
    bool        to_stdout  = false;
    int         verbosity  = 1; // -1: -qq (no errors), 0: -q, 1: default, 2: -v, 3+: -vv
    std::string output_path;
    std::vector<std::string> input_paths;
};

namespace detail {

inline std::string cli_version_label() {
    return std::string("blz v") + bulatlz::version_string();
}

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

inline std::string to_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(ascii_lower(c));
    }
    return out;
}

inline bool parse_u64_strict(const std::string& str,
                             const char*        opt_name,
                             uint64_t&          out,
                             std::string&       err,
                             uint64_t           min_val = 0u,
                             uint64_t           max_val = std::numeric_limits<uint64_t>::max()) {
    if (str.empty()) {
        err = std::string("missing value for ") + opt_name;
        return false;
    }
    uint64_t val = 0u;
    for (char c : str) {
        if (c < '0' || c > '9') {
            err = std::string("invalid integer for ") + opt_name + ": '" + str + "'";
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            err = std::string("integer overflow for ") + opt_name + ": '" + str + "'";
            return false;
        }
        val = val * 10u + digit;
    }
    if (val < min_val || val > max_val) {
        err = std::string("value out of range for ") + opt_name + ": '" + str
            + "' (expected " + std::to_string(min_val) + ".." + std::to_string(max_val) + ")";
        return false;
    }
    out = val;
    return true;
}

/*
 * Parse a byte size with optional case-insensitive suffix:
 *   (none), b           -> * 1
 *   k, ki, kb, kib      -> * 1024
 *   m, mi, mb, mib      -> * 1024^2
 *   g, gi, gb, gib      -> * 1024^3
 *   ^                   -> 1ULL << N  (0 <= N < 64)
 */
inline bool parse_byte_size(const std::string& str,
                            const char*        opt_name,
                            uint64_t&          out,
                            std::string&       err,
                            uint64_t           min_val = 1u) {
    if (str.empty() || str[0] < '0' || str[0] > '9') {
        err = std::string("invalid byte size for ") + opt_name + ": '" + str + "'";
        return false;
    }

    size_t   pos = 0u;
    uint64_t val = 0u;
    while (pos < str.size() && str[pos] >= '0' && str[pos] <= '9') {
        const uint64_t digit = static_cast<uint64_t>(str[pos] - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            err = std::string("byte size overflow for ") + opt_name + ": '" + str + "'";
            return false;
        }
        val = val * 10u + digit;
        ++pos;
    }

    const std::string suffix = to_lower(str.substr(pos));
    uint64_t          bytes  = 0u;
    if (suffix.empty() || suffix == "b") {
        bytes = val;
    } else if (suffix == "^") {
        if (val >= 64u) {
            err = std::string("power-of-2 exponent too large for ") + opt_name + ": '" + str + "'";
            return false;
        }
        bytes = uint64_t{1} << val;
    } else if (suffix == "k" || suffix == "ki" || suffix == "kb" || suffix == "kib") {
        if (val > (std::numeric_limits<uint64_t>::max() >> 10)) {
            err = std::string("byte size overflow for ") + opt_name + ": '" + str + "'";
            return false;
        }
        bytes = val << 10;
    } else if (suffix == "m" || suffix == "mi" || suffix == "mb" || suffix == "mib") {
        if (val > (std::numeric_limits<uint64_t>::max() >> 20)) {
            err = std::string("byte size overflow for ") + opt_name + ": '" + str + "'";
            return false;
        }
        bytes = val << 20;
    } else if (suffix == "g" || suffix == "gi" || suffix == "gb" || suffix == "gib") {
        if (val > (std::numeric_limits<uint64_t>::max() >> 30)) {
            err = std::string("byte size overflow for ") + opt_name + ": '" + str + "'";
            return false;
        }
        bytes = val << 30;
    } else {
        err = std::string("invalid byte-size suffix for ") + opt_name + ": '" + str + "'";
        return false;
    }

    if (bytes < min_val) {
        err = std::string("value too small for ") + opt_name + " (minimum "
            + std::to_string(min_val) + " bytes)";
        return false;
    }
    out = bytes;
    return true;
}

inline bool parse_job_size_value(const std::string& str,
                                 const char*        opt_name,
                                 uint64_t&          out,
                                 std::string&       err) {
    uint64_t bytes = 0u;
    if (!parse_byte_size(str, opt_name, bytes, err, 0u)) {
        return false;
    }
    if (bytes > 0u && bytes < kMinUserJobSize) {
        err = std::string(opt_name) + " must be 0 (auto) or >= "
            + std::to_string(kMinUserJobSize) + " bytes";
        return false;
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        err = std::string(opt_name) + " exceeds 4 GiB limit";
        return false;
    }
    out = bytes;
    return true;
}

inline bool parse_auto_threads_value(const std::string& val, AutoThreads& out, std::string& err) {
    const std::string low = to_lower(val);
    if (low == "physical") {
        out = AutoThreads::physical;
        return true;
    }
    if (low == "logical") {
        out = AutoThreads::logical;
        return true;
    }
    err = "unsupported value for --auto-threads: '" + val + "' (supported: physical, logical)";
    return false;
}

inline bool parse_param_list(const std::string& list,
                             const char*        opt_name,
                             ParamOverrides&    ov,
                             std::string&       err) {
    if (list.empty()) {
        err = std::string("empty parameter list for ") + opt_name;
        return false;
    }

    size_t start = 0u;
    while (start <= list.size()) {
        const size_t      comma = list.find(',', start);
        const std::string item  = (comma == std::string::npos)
                                      ? list.substr(start)
                                      : list.substr(start, comma - start);
        if (item.empty()) {
            err = std::string("empty entry in ") + opt_name + " parameter list";
            return false;
        }

        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0u || eq + 1u >= item.size()) {
            err = std::string("expected key=value in ") + opt_name + ", got '" + item + "'";
            return false;
        }

        const std::string key = item.substr(0u, eq);
        const std::string val = item.substr(eq + 1u);

        // Disambiguate uppercase 'M' (fast_match_len) from lowercase 'm' (max_match_len).
        if (key == "M") {
            uint64_t v = 0u;
            if (!parse_u64_strict(val, "M (fastMatch)", v, err, 32u, 64u)) {
                return false;
            }
            if (v != 32u && v != 64u) {
                err = "fastMatch (M) must be 32 or 64";
                return false;
            }
            ov.has_fast_match = true;
            ov.fast_match_len = static_cast<uint32_t>(v);
        } else {
            const std::string klow = to_lower(key);
            if (klow == "windowlog" || klow == "wlog") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "windowLog", v, err, kMinWindowLog, kMaxWindowLog)) {
                    return false;
                }
                ov.has_dict   = true;
                ov.dict_bytes = uint64_t{1} << v;
            } else if (klow == "dict" || klow == "d") {
                uint64_t bytes = 0u;
                if (!parse_byte_size(val, "dict", bytes, err, 1u)) {
                    return false;
                }
                ov.has_dict   = true;
                ov.dict_bytes = bytes;
            } else if (klow == "hashlog" || klow == "hlog") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "hashLog", v, err, 1u, 32u)) {
                    return false;
                }
                ov.hash_kind  = HashOverrideKind::slot_log;
                ov.hash_value = v;
            } else if (klow == "hash" || klow == "h") {
                uint64_t bytes = 0u;
                if (!parse_byte_size(val, "hash", bytes, err, 1u)) {
                    return false;
                }
                ov.hash_kind  = HashOverrideKind::bytes;
                ov.hash_value = bytes;
            } else if (klow == "hashbits" || klow == "hb") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "hashBits", v, err, 1u, 29u)) {
                    return false;
                }
                ov.hash_kind  = HashOverrideKind::row_bits;
                ov.hash_value = v;
            } else if (klow == "ht3") {
                uint64_t bytes = 0u;
                if (!parse_byte_size(val, "ht3", bytes, err, 1u)) {
                    return false;
                }
                ov.ht3_kind  = Ht3OverrideKind::bytes;
                ov.ht3_value = bytes;
            } else if (klow == "ht3log" || klow == "ht3bits") {
                uint64_t v = 0u;
                const char* const name = (klow == "ht3bits") ? "ht3Bits" : "ht3Log";
                if (!parse_u64_strict(val, name, v, err, kMinHt3Bits, kMaxHt3Bits)) {
                    return false;
                }
                ov.ht3_kind  = Ht3OverrideKind::bits;
                ov.ht3_value = v;
            } else if (klow == "searchlog" || klow == "slog") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "searchLog", v, err, 3u, 5u)) {
                    return false;
                }
                ov.has_chain = true;
                ov.chain_len = uint32_t{1} << v;
            } else if (klow == "chain" || klow == "w") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "chain", v, err, 8u, 32u)) {
                    return false;
                }
                if (v != 8u && v != 16u && v != 32u) {
                    err = "chain (w) must be 8, 16, or 32";
                    return false;
                }
                ov.has_chain = true;
                ov.chain_len = static_cast<uint32_t>(v);
            } else if (klow == "minmatch" || klow == "mml" || klow == "n") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "minMatch", v, err, 3u, 5u)) {
                    return false;
                }
                ov.has_min_match = true;
                ov.min_match_len = static_cast<uint32_t>(v);
            } else if (klow == "maxmatch" || klow == "m") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "maxMatch", v, err, 1u,
                                      std::numeric_limits<uint32_t>::max())) {
                    return false;
                }
                ov.has_max_match = true;
                ov.max_match_len = static_cast<uint32_t>(v);
            } else if (klow == "blocksize" || klow == "block" || klow == "b") {
                uint64_t bytes = 0u;
                if (!parse_byte_size(val, "blockSize", bytes, err, 1u)) {
                    return false;
                }
                if (bytes > std::numeric_limits<uint32_t>::max()) {
                    err = "blockSize exceeds 32-bit range";
                    return false;
                }
                ov.has_block  = true;
                ov.block_size = static_cast<uint32_t>(bytes);
            } else if (klow == "fastmatch" || klow == "x") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "fastMatch", v, err, 32u, 64u)) {
                    return false;
                }
                if (v != 32u && v != 64u) {
                    err = "fastMatch (M/x) must be 32 or 64";
                    return false;
                }
                ov.has_fast_match = true;
                ov.fast_match_len = static_cast<uint32_t>(v);
            } else if (klow == "parserk" || klow == "k") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "parserK", v, err, 2u, 5u)) {
                    return false;
                }
                ov.has_parser_k = true;
                ov.parser_k     = static_cast<uint32_t>(v);
            } else if (klow == "overlaplog" || klow == "ovlog") {
                uint64_t v = 0u;
                if (!parse_u64_strict(val, "overlapLog", v, err, 0u, 9u)) {
                    return false;
                }
                if (v == 0u) {
                    ov.overlap_mode  = OverlapMode::auto_full;
                    ov.overlap_log   = 0u;
                    ov.overlap_bytes = 0u;
                } else {
                    ov.overlap_mode  = OverlapMode::log_scale;
                    ov.overlap_log   = static_cast<uint32_t>(v);
                    ov.overlap_bytes = 0u;
                }
            } else if (klow == "overlap") {
                uint64_t bytes = 0u;
                if (!parse_byte_size(val, "overlap", bytes, err, 0u)) {
                    return false;
                }
                ov.overlap_mode  = OverlapMode::exact_bytes;
                ov.overlap_log   = 0u;
                ov.overlap_bytes = bytes;
            } else if (klow == "jobsize" || klow == "job") {
                uint64_t bytes = 0u;
                if (!parse_job_size_value(val, "jobSize", bytes, err)) {
                    return false;
                }
                ov.has_job_size = true;
                ov.job_size     = bytes;
            } else {
                err = std::string("unknown parameter '") + key + "' in " + opt_name;
                return false;
            }
        }

        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1u;
    }
    return true;
}

inline bool parse_format_value(const std::string& fmt, bulatlz::Codec& codec, std::string& err) {
    const std::string low = to_lower(fmt);
    if (low == "zstd") {
        codec = BULATLZ_CODEC_ZSTD;
        return true;
    }
    if (low == "deflate") {
        codec = BULATLZ_CODEC_DEFLATE;
        return true;
    }
    err = "unsupported format '" + fmt + "' (supported: zstd, deflate)";
    return false;
}

inline bool parse_priority_value(const std::string& val, bool& out_rt, std::string& err) {
    const std::string low = to_lower(val);
    if (low == "rt") {
        out_rt = true;
        return true;
    }
    err = "unsupported value for --priority: '" + val + "' (supported: rt)";
    return false;
}

inline bool parse_split_value(const std::string& str, const char* opt_name, uint64_t& out, std::string& err) {
    uint64_t bytes = 0u;
    if (!parse_byte_size(str, opt_name, bytes, err, 0u)) {
        return false;
    }
    if (bytes > 0u && bytes < 32u) {
        err = std::string(opt_name) + " chunk size must be 0 (disabled) or >= 32 bytes";
        return false;
    }
    if (bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        err = std::string(opt_name) + " chunk size exceeds 4 GiB limit";
        return false;
    }
    out = bytes;
    return true;
}

// Parse contiguous decimal digits after a short option (e.g. -e15, -b8e15i2) or from argv[++i].
inline bool consume_short_u64(const char*&       p,
                              int&               i,
                              int                argc,
                              const char* const* argv,
                              const char*        opt_name,
                              uint64_t&          out,
                              std::string&       err,
                              uint64_t           min_val = 0u,
                              uint64_t           max_val = std::numeric_limits<uint64_t>::max()) {
    std::string token;
    if (*p != '\0') {
        if (*p >= '0' && *p <= '9') {
            while (*p >= '0' && *p <= '9') {
                token.push_back(*p++);
            }
        } else {
            token = p;
            p     = "";
        }
    } else if (i + 1 < argc) {
        token = argv[++i];
    } else {
        err = std::string("missing value for ") + opt_name;
        return false;
    }
    return parse_u64_strict(token, opt_name, out, err, min_val, max_val);
}

} // namespace detail

inline bool parse_args(int argc, const char* const* argv, Options& opts, std::string& err) {
    opts = Options{};
    err.clear();

    bool        end_of_opts     = false;
    bool        bench_mode      = false;
    bool        show_cparams    = false;
    bool        has_info_action = false;
    Action      info_action     = Action::compress;
    uint64_t    raw_level       = static_cast<uint64_t>(kDefaultLevel);
    std::string raw_lvl_str;
    uint64_t    raw_end_lvl     = 0u;
    std::string raw_end_str;

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (end_of_opts || arg[0] != '-' || arg[1] == '\0') {
            opts.input_paths.emplace_back(arg);
            continue;
        }

        // Long options (--...)
        if (arg[1] == '-') {
            if (arg[2] == '\0') {
                end_of_opts = true;
                continue;
            }
            if (std::strcmp(arg, "--help") == 0) {
                has_info_action = true;
                info_action     = Action::help_full;
                continue;
            }
            if (std::strcmp(arg, "--version") == 0) {
                has_info_action = true;
                info_action     = Action::version;
                continue;
            }
            if (std::strcmp(arg, "--compress") == 0) {
                continue;
            }
            if (std::strcmp(arg, "--deflate") == 0) {
                opts.codec = BULATLZ_CODEC_DEFLATE;
                continue;
            }
            if (std::strcmp(arg, "--zstd") == 0) {
                opts.codec = BULATLZ_CODEC_ZSTD;
                continue;
            }
            if (std::strncmp(arg, "--zstd=", 7u) == 0) {
                if (!detail::parse_param_list(arg + 7u, "--zstd", opts.overrides, err)) {
                    return false;
                }
                continue;
            }
            if (std::strncmp(arg, "--blz=", 6u) == 0) {
                if (!detail::parse_param_list(arg + 6u, "--blz", opts.overrides, err)) {
                    return false;
                }
                continue;
            }
            if (std::strcmp(arg, "--format") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --format";
                    return false;
                }
                if (!detail::parse_format_value(argv[++i], opts.codec, err)) {
                    return false;
                }
                continue;
            }
            if (std::strncmp(arg, "--format=", 9u) == 0) {
                if (!detail::parse_format_value(arg + 9u, opts.codec, err)) {
                    return false;
                }
                continue;
            }
            if (std::strcmp(arg, "--priority") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --priority";
                    return false;
                }
                if (!detail::parse_priority_value(argv[++i], opts.realtime_priority, err)) {
                    return false;
                }
                continue;
            }
            if (std::strncmp(arg, "--priority=", 11u) == 0) {
                if (!detail::parse_priority_value(arg + 11u, opts.realtime_priority, err)) {
                    return false;
                }
                continue;
            }
            if (std::strcmp(arg, "--split") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --split";
                    return false;
                }
                if (!detail::parse_split_value(argv[++i], "--split", opts.split_size, err)) {
                    return false;
                }
                opts.has_split = true;
                continue;
            }
            if (std::strncmp(arg, "--split=", 8u) == 0) {
                if (!detail::parse_split_value(arg + 8u, "--split", opts.split_size, err)) {
                    return false;
                }
                opts.has_split = true;
                continue;
            }
            if (std::strcmp(arg, "--single-thread") == 0) {
                opts.has_threads = true;
                opts.threads     = 1u;
                continue;
            }
            if (std::strcmp(arg, "--threads") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --threads";
                    return false;
                }
                uint64_t t = 0u;
                if (!detail::parse_u64_strict(argv[++i], "--threads", t, err)) {
                    return false;
                }
                opts.has_threads = true;
                opts.threads     = t;
                continue;
            }
            if (std::strncmp(arg, "--threads=", 10u) == 0) {
                uint64_t t = 0u;
                if (!detail::parse_u64_strict(arg + 10u, "--threads", t, err)) {
                    return false;
                }
                opts.has_threads = true;
                opts.threads     = t;
                continue;
            }
            if (std::strcmp(arg, "--auto-threads") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --auto-threads";
                    return false;
                }
                if (!detail::parse_auto_threads_value(argv[++i], opts.auto_threads, err)) {
                    return false;
                }
                continue;
            }
            if (std::strncmp(arg, "--auto-threads=", 15u) == 0) {
                if (!detail::parse_auto_threads_value(arg + 15u, opts.auto_threads, err)) {
                    return false;
                }
                continue;
            }
            if (std::strcmp(arg, "--jobsize") == 0) {
                if (i + 1 >= argc) {
                    err = "missing value for --jobsize";
                    return false;
                }
                uint64_t bytes = 0u;
                if (!detail::parse_job_size_value(argv[++i], "--jobsize", bytes, err)) {
                    return false;
                }
                opts.overrides.has_job_size = true;
                opts.overrides.job_size     = bytes;
                continue;
            }
            if (std::strncmp(arg, "--jobsize=", 10u) == 0) {
                uint64_t bytes = 0u;
                if (!detail::parse_job_size_value(arg + 10u, "--jobsize", bytes, err)) {
                    return false;
                }
                opts.overrides.has_job_size = true;
                opts.overrides.job_size     = bytes;
                continue;
            }
            if (std::strcmp(arg, "--ultra") == 0) {
                // Accepted and ignored in all modes: blz allows dictionaries up to 2 GiB without --ultra.
                continue;
            }
            if (std::strcmp(arg, "--no-check") == 0) {
                opts.overrides.checksum = ChecksumMode::disabled;
                continue;
            }
            if (std::strcmp(arg, "--check") == 0) {
                opts.overrides.checksum = ChecksumMode::enabled;
                continue;
            }
            if (std::strcmp(arg, "--long") == 0 || std::strncmp(arg, "--long=", 7u) == 0) {
                err = std::string("'") + arg
                    + "' (long distance matching) is not supported yet in "
                    + detail::cli_version_label()
                    + "; use '--zstd=wlog=N' or '--zstd=d=SIZE' to change dictionary size";
                return false;
            }
            if (std::strcmp(arg, "--stdout") == 0) {
                opts.to_stdout = true;
                opts.output_path.clear();
                continue;
            }
            if (std::strcmp(arg, "--force") == 0) {
                opts.force = true;
                continue;
            }
            if (std::strcmp(arg, "--keep") == 0) {
                opts.remove_src = false;
                continue;
            }
            if (std::strcmp(arg, "--rm") == 0) {
                opts.remove_src = true;
                continue;
            }
            if (std::strcmp(arg, "--quiet") == 0) {
                --opts.verbosity;
                continue;
            }
            if (std::strcmp(arg, "--verbose") == 0) {
                ++opts.verbosity;
                continue;
            }
            if (std::strcmp(arg, "--show-default-cparams") == 0) {
                show_cparams = true;
                continue;
            }
            if (std::strcmp(arg, "--decompress") == 0 || std::strcmp(arg, "--uncompress") == 0
                || std::strcmp(arg, "--test") == 0 || std::strcmp(arg, "--list") == 0) {
                err = std::string("'") + arg
                    + "' is not supported in " + detail::cli_version_label()
                    + " (compression only; use 'zstd -d' to decompress .zst streams)";
                return false;
            }
            if (std::strcmp(arg, "--fast") == 0 || std::strncmp(arg, "--fast=", 7u) == 0) {
                err = std::string("'") + arg
                    + "' is not supported; " + detail::cli_version_label()
                    + " supports compression levels -8..-15";
                return false;
            }

            err = std::string("unknown option '") + arg + "'";
            return false;
        }

        // Short options (supports clustering such as -fk12, -b8e15i2, -cf, -qV, -Vq, -vV, -oout.zst)
        const char* p = arg + 1;
        while (*p != '\0') {
            const char c = *p++;
            if (c >= '0' && c <= '9') {
                std::string digits(1u, c);
                while (*p >= '0' && *p <= '9') {
                    digits.push_back(*p++);
                }
                uint64_t lvl = 0u;
                if (!detail::parse_u64_strict(digits, "compression level", lvl, err)) {
                    return false;
                }
                opts.has_level = true;
                raw_level      = lvl;
                raw_lvl_str    = digits;
                continue;
            }

            switch (c) {
                case 'h':
                    has_info_action = true;
                    info_action     = Action::help_short;
                    break;
                case 'H':
                    has_info_action = true;
                    info_action     = Action::help_full;
                    break;
                case 'V':
                    has_info_action = true;
                    info_action     = Action::version;
                    break;
                case 'z':
                    break;
                case 'f':
                    opts.force = true;
                    break;
                case 'k':
                    opts.remove_src = false;
                    break;
                case 'c':
                    opts.to_stdout = true;
                    opts.output_path.clear();
                    break;
                case 'q':
                    --opts.verbosity;
                    break;
                case 'v':
                    ++opts.verbosity;
                    break;
                case 'o': {
                    const char* path = nullptr;
                    if (*p != '\0') {
                        path = p;
                        p    = "";
                    } else if (i + 1 < argc) {
                        path = argv[++i];
                    } else {
                        err = "missing output filename for -o";
                        return false;
                    }
                    if (path[0] == '\0') {
                        err = "output filename for -o cannot be empty";
                        return false;
                    }
                    opts.output_path = path;
                    opts.to_stdout   = false;
                    break;
                }
                case 'b':
                    bench_mode = true;
                    break;
                case 'e': {
                    uint64_t end_lvl = 0u;
                    if (!detail::consume_short_u64(p, i, argc, argv, "-e", end_lvl, err)) {
                        return false;
                    }
                    opts.has_bench_end = true;
                    raw_end_lvl        = end_lvl;
                    raw_end_str        = std::to_string(end_lvl);
                    break;
                }
                case 'i': {
                    uint64_t secs = 0u;
                    if (!detail::consume_short_u64(p, i, argc, argv, "-i", secs, err, 0u, 86400u)) {
                        return false;
                    }
                    opts.has_bench_seconds = true;
                    opts.bench_seconds     = static_cast<uint32_t>(secs);
                    break;
                }
                case 'B': {
                    const char* val = nullptr;
                    if (*p != '\0') {
                        val = p;
                        p   = "";
                    } else if (i + 1 < argc) {
                        val = argv[++i];
                    } else {
                        err = "missing value for -B";
                        return false;
                    }
                    if (!detail::parse_split_value(val, "-B", opts.split_size, err)) {
                        return false;
                    }
                    opts.has_split = true;
                    break;
                }
                case 'S':
                    opts.separate_files = true;
                    break;
                case 'T': {
                    uint64_t t = 0u;
                    if (*p >= '0' && *p <= '9') {
                        std::string digits;
                        while (*p >= '0' && *p <= '9') {
                            digits.push_back(*p++);
                        }
                        if (!detail::parse_u64_strict(digits, "-T", t, err)) {
                            return false;
                        }
                    }
                    opts.has_threads = true;
                    opts.threads     = t;
                    break;
                }
                case 'C':
                    opts.overrides.checksum = ChecksumMode::enabled;
                    break;
                case 'd':
                case 't':
                case 'l':
                    err = std::string("'-") + c
                        + "' is not supported in " + detail::cli_version_label()
                        + " (compression only; use 'zstd -d' to decompress .zst streams)";
                    return false;
                default:
                    err = std::string("unknown option '-") + c + "'";
                    return false;
            }
        }
    }

    if (has_info_action) {
        opts.action = info_action;
        return true;
    }

    size_t stdin_count = 0u;
    for (const std::string& p : opts.input_paths) {
        if (p == "-") {
            ++stdin_count;
        }
    }
    if (stdin_count > 1u) {
        err = "standard input ('-') cannot be specified more than once";
        return false;
    }

    if (opts.codec == BULATLZ_CODEC_DEFLATE && opts.overrides.checksum == ChecksumMode::enabled) {
        err = "content checksums (-C / --check) are not supported with raw --deflate streams";
        return false;
    }

    if (bench_mode && show_cparams) {
        err = "--show-default-cparams cannot be combined with benchmark mode (-b)";
        return false;
    }

    if (bench_mode) {
        opts.action = Action::benchmark;
        if (!opts.output_path.empty() || opts.to_stdout || opts.remove_src) {
            err = "-o, -c/--stdout, and --rm cannot be used in benchmark mode (-b)";
            return false;
        }
        if (opts.has_level) {
            if (raw_level < static_cast<uint64_t>(kBenchMinLevel)
                || raw_level > static_cast<uint64_t>(kBenchMaxLevel)) {
                err = "benchmark level -" + raw_lvl_str + " out of range (-"
                    + std::to_string(kBenchMinLevel) + "..-" + std::to_string(kBenchMaxLevel)
                    + "; blz supports -" + std::to_string(kMinLevel)
                    + "..-" + std::to_string(kMaxLevel) + ")";
                return false;
            }
            opts.level = static_cast<int>(raw_level);
        }
        if (opts.has_bench_end) {
            if (raw_end_lvl < static_cast<uint64_t>(kBenchMinLevel)
                || raw_end_lvl > static_cast<uint64_t>(kBenchMaxLevel)) {
                err = "benchmark end level -e" + raw_end_str + " out of range ("
                    + std::to_string(kBenchMinLevel) + ".." + std::to_string(kBenchMaxLevel)
                    + "; blz supports " + std::to_string(kMinLevel)
                    + ".." + std::to_string(kMaxLevel) + ")";
                return false;
            }
            opts.bench_end_level = static_cast<int>(raw_end_lvl);
        }
        if (opts.has_level && opts.has_bench_end && opts.level > opts.bench_end_level) {
            err = "invalid benchmark level range: -" + std::to_string(opts.level)
                + "..-" + std::to_string(opts.bench_end_level)
                + " (start level exceeds -e end level)";
            return false;
        }
    } else {
        opts.action = show_cparams ? Action::show_cparams : Action::compress;
        if (opts.has_bench_end || opts.has_bench_seconds || opts.separate_files) {
            err = "benchmark options (-e, -i, -S) require benchmark mode (-b)";
            return false;
        }
        if (opts.has_level) {
            if (raw_level < static_cast<uint64_t>(kMinLevel)
                || raw_level > static_cast<uint64_t>(kMaxLevel)) {
                err = "compression level -" + raw_lvl_str + " out of supported range (-"
                    + std::to_string(kMinLevel) + "..-" + std::to_string(kMaxLevel) + ")";
                return false;
            }
            opts.level = static_cast<int>(raw_level);
        }
    }

    return true;
}

inline void print_version(int verbosity) {
    const char* const ver = bulatlz::version_string();
    if (verbosity <= 0) {
        utf8_printf("%s\n", ver);
        return;
    }
    utf8_printf("BulatLZ CLI (blz) v%s\n", ver);
    if (verbosity >= 2) {
        const bulatlz::Isa isa = bulatlz::detect_isa();
        const char* isa_str    = (isa == BULATLZ_ISA_X86_64_V3) ? "x86-64-v3 (AVX2/BMI2)" : "none";
        utf8_printf("ISA: %s\n", isa_str);
        utf8_printf("Codecs: zstd (RFC 8878), deflate (raw RFC 1951)\n");
    }
}

inline void print_short_help(const char* prog) {
    utf8_printf(
        "Compress INPUT file(s) using BulatLZ (default: Zstandard .zst at level -%d).\n"
        "Reads from STDIN if INPUT is '-' or omitted.\n\n"
        "Usage: %s [OPTIONS...] [INPUT... | -] [-o OUTPUT]\n\n"
        "Options:\n"
        "  -#                      Compression level %d..%d [default: -%d]\n"
        "  -o OUTPUT               Write compressed output to OUTPUT\n"
        "  -c, --stdout            Write compressed output to STDOUT; keep input file(s)\n"
        "  -k, --keep              Preserve input file(s) [default]\n"
        "  --rm                    Remove input file(s) after successful compression\n"
        "  -f, --force             Overwrite existing output; allow terminal stdin/stdout\n"
        "  -T[#], --threads=#      Worker threads (0 or bare -T = auto; default: auto physical, 1 in -b)\n"
        "  -B#, --split=#          Split input into independent chunks of # bytes (or synth in -b)\n"
        "  -C, --[no-]check        Write 32-bit XXH64 checksum in .zst frames [default: on; off in -b]\n"
        "  --deflate               Compress to raw RFC 1951 DEFLATE (.deflate) instead of .zst\n"
        "  --zstd=OPT[,OPT...]     Override parameters (alias: --blz=...)\n"
        "  -b[#] [-e#] [-i#]       In-memory compression benchmark (levels 1..22; skips outside %d..%d)\n"
        "  --priority=rt           Raise CPU priority (also disables lowered worker priority)\n"
        "  -q, --quiet             Suppress output (-qq also suppresses errors)\n"
        "  -v, --verbose           Show resolved parameters and compression throughput\n"
        "  -h                      Display short usage and exit\n"
        "  -H, --help              Display full help and exit\n"
        "  -V, --version           Display version and exit (-qV: number only, -vV: details)\n",
        kDefaultLevel, prog, kMinLevel, kMaxLevel, kDefaultLevel, kMinLevel, kMaxLevel);
}

inline void print_full_help(const char* prog) {
    utf8_printf(
        "*** BulatLZ CLI (blz) v%s ***\n\n"
        "Compress INPUT file(s) to RFC 8878 Zstandard (.zst) or raw RFC 1951 DEFLATE (.deflate).\n"
        "Reads from STDIN if INPUT is '-' or omitted.\n\n"
        "Usage: %s [OPTIONS...] [INPUT... | -] [-o OUTPUT]\n\n"
        "Common options:\n"
        "  -#                      Compression level %d..%d [default: -%d]\n"
        "  -z, --compress          Compress (default; accepted for zstd compatibility)\n"
        "  -o OUTPUT               Write output to OUTPUT (overrides -c)\n"
        "  -c, --stdout            Write to STDOUT and keep input file(s) (overrides -o)\n"
        "  -k, --keep              Preserve input file(s) [default]\n"
        "  --rm                    Remove input file(s) after successful compression\n"
        "  -f, --force             Overwrite existing output, follow symlinks, and allow terminal I/O\n"
        "  -T[#], --threads=#      Worker threads (0 or bare -T = auto; default: auto physical, 1 in -b)\n"
        "  --single-thread         Force single-threaded execution (equivalent to -T1)\n"
        "  --auto-threads=MODE     Core detection for auto-MT / -T0: physical or logical [default: physical]\n"
        "  --jobsize=#             MT job size in bytes (0 = auto max(2 MiB, 4*dict))\n"
        "  -B#, --split=#          Split input into independent chunks of # bytes (0 = disabled;\n"
        "                          in -b without input files: synthetic buffer size)\n"
        "  --ultra                 Accepted and ignored (dictionaries up to 2 GiB always allowed)\n"
        "  -C, --check             Write 32-bit XXH64 content checksum in .zst frames [default; off in -b]\n"
        "  --no-check              Omit content checksum from .zst frames [default in -b]\n"
        "  -q, --quiet             Suppress summary/warnings (-qq also suppresses errors)\n"
        "  -v, --verbose           Display resolved parameters, table size, and speed\n"
        "  -h / -H, --help         Display short / full help and exit\n"
        "  -V, --version           Display version (-qV: bare version, -vV: ISA & codecs)\n"
        "  --                      Treat remaining arguments as filenames\n\n"
        "Benchmark options:\n"
        "  -b[#]                   In-memory compression benchmark at level # (1..22; skips outside %d..%d)\n"
        "  -e#                     Benchmark all distinct levels from -b# up to # (1..22; default start: %d)\n"
        "  -i#                     Minimum evaluation time per level in seconds [default: 3; 0 = 1 run]\n"
        "  -S                      Output one benchmark result per input file [default: consolidated]\n"
        "  --priority=rt           Set process CPU priority to real-time (disables lowered worker priority)\n\n"
        "Format & advanced parameters:\n"
        "  --deflate               Switch output format to raw RFC 1951 DEFLATE (.deflate)\n"
        "  --format=zstd|deflate   Select output format explicitly [default: zstd]\n"
        "  --zstd=OPT[,OPT...]     Comma-separated advanced parameter overrides\n"
        "  --blz=OPT[,OPT...]      Alias for --zstd=...\n"
        "  --show-default-cparams  Print resolved parameters and exit without compressing\n\n"
        "Keys accepted by --zstd= / --blz=:\n"
        "  windowLog=N, wlog=N     Dictionary window = 2^N bytes (10..31)\n"
        "  dict=S, d=S             Dictionary window in bytes (Zstd <= 2 GiB, DEFLATE <= 32 KiB)\n"
        "  hashLog=N, hlog=N       Log2 of total hash-table slots (8 * 2^N bytes, up to 32 GiB)\n"
        "  hash=S, h=S             Hash-table budget in bytes (rounded up to 2^k rows, <= 32 GiB)\n"
        "  hashBits=N, hb=N        Direct log2 of hash-table rows (1..29/28/27 for W=8/16/32)\n"
        "  ht3=S                   Pass 3 short-match table budget in bytes (rounded up to 2^k, <= 128 MiB)\n"
        "  ht3Log=N, ht3Bits=N     Pass 3 short-match table log2 entries (1..24 -> 16 B..128 MiB; default: 14 Zstd, 13 DEFLATE)\n"
        "  searchLog=N, slog=N     Log2 of chain width W (3..5 -> W=8, 16, 32)\n"
        "  chain=W, w=W            Hash-table row width W (8, 16, or 32)\n"
        "  minMatch=N, mml=N, n=N  Minimum match length N (3, 4, or 5)\n"
        "  maxMatch=N, m=N         Maximum match length (>= max(N, M))\n"
        "  blockSize=S, block=S, b=S  Parser/codec block size (Zstd <= 128 KiB)\n"
        "  fastMatch=M, x=M, M=M   Pass 2 SIMD compare width (32 or 64)\n"
        "  parserK=K, k=K, K=K     Pass 3 inline matches per position (2..5; default: 2 for Zstd W=8, 3 otherwise)\n"
        "  overlapLog=N, ovlog=N   MT job overlap log (0=auto 100%%, 1=none, 2..9=dict>>(9-N))\n"
        "  overlap=S               MT job overlap in bytes (clamped to dict_size)\n"
        "  jobSize=S, job=S        MT job size in bytes (0=auto; same as --jobsize)\n\n"
        "Environment variables:\n"
        "  BLZ_NBTHREADS           Default worker thread count when -T/--threads/--single-thread is omitted\n\n"
        "Byte-size suffixes (case-insensitive): b, k/Ki/KB/KiB, m/Mi/MB/MiB, g/Gi/GB/GiB, ^ (2^N).\n"
        "Bare numbers in dict/hash/ht3/block/overlap/jobSize mean bytes.\n\n"
        "Built-in Zstandard levels (N=3, ht3=128 KiB, block=128 KiB; K=2 for W=8, K=3 for W>=16; auto-downsized for small files):\n"
        "  -8   dict=2 MiB   hash= 4 MiB   W= 8   (hlog=19, hash_bits=16)\n"
        "  -9   dict=4 MiB   hash= 8 MiB   W= 8   (hlog=20, hash_bits=17)\n"
        "  -10  dict=4 MiB   hash=16 MiB   W= 8   (hlog=21, hash_bits=18)\n"
        "  -11  dict=4 MiB   hash=16 MiB   W=16   (hlog=21, hash_bits=17)\n"
        "  -12  dict=4 MiB   hash=32 MiB   W=16   (hlog=22, hash_bits=18)\n"
        "  -13  dict=4 MiB   hash=32 MiB   W=16   (hlog=22, hash_bits=18)\n"
        "  -14  dict=4 MiB   hash=32 MiB   W=32   (hlog=22, hash_bits=17)\n"
        "  -15  dict=4 MiB   hash=64 MiB   W=32   (hlog=23, hash_bits=18)  [default]\n\n"
        "Built-in raw DEFLATE levels (--deflate; dict=32 KiB, N=3, ht3=64 KiB, block=128 KiB; auto-downsized for small files):\n"
        "  -8, -9    hash=128 KiB   W= 8   (hlog=14, hash_bits=11)\n"
        "  -10       hash=256 KiB   W= 8   (hlog=15, hash_bits=12)\n"
        "  -11, -12  hash=256 KiB   W=16   (hlog=15, hash_bits=11)\n"
        "  -13       hash=512 KiB   W=16   (hlog=16, hash_bits=12)\n"
        "  -14, -15  hash=512 KiB   W=32   (hlog=16, hash_bits=11)\n",
        bulatlz::version_string(),
        prog, kMinLevel, kMaxLevel, kDefaultLevel, kMinLevel, kMaxLevel, kMinLevel);
}

} // namespace cli
} // namespace blz
