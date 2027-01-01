// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "engine/bits.hpp"
#include "utils.hpp"

namespace lz::cli {

enum class ParseStatus { ok, error };

inline constexpr size_t MAX_MF_LAYERS = 3;

struct LayerSpec {
    lz::engine::MatchFinderConfig cfg;
    uint64_t dict_bytes      = 1024ULL << 20; // -d in bytes (default 1 GiB)
    uint64_t hashtable_bytes = 0;             // -h in bytes (0 = auto: uses dict_bytes)

    bool has_max = false;
    bool has_d   = false;
    bool has_h   = false;
    bool has_w   = false;
    bool has_t   = false;
    bool has_s   = false;
    bool has_i   = false;
    bool has_bt  = false;
};

struct Options {
    const char* filename = nullptr;
    LayerSpec free_layer;                 // Free CLI options (applied to the last layer as fallback)
    LayerSpec specs[MAX_MF_LAYERS];       // Explicit -l layer specs (0 when -l was not specified)
    size_t num_specs = 0;

    lz::engine::MatchFinderConfig layers[MAX_MF_LAYERS];
    size_t num_layers = 0;                // Resolved active pipeline depth (1..3)

    uint32_t optblock_bytes = 128u << 10; // -b in bytes (default 128 KiB)
    double   freq_divisor   = 2.0;        // -f (optimal parser frequency decay divisor)
    uint32_t max_overrun    = lz::engine::overrun_for(256);
    uint32_t asm_pass       = 0;          // -pass<N> (0=off, 1=Pass1, 2=Pass1..2, 3=Pass1..3, 4=full encode)
    uint32_t pass2_fast_len       = 32;         // -x (ASM Pass 2 fast compare width: 32 or 64)
    uint32_t opt_parser_k         = 0;          // -k (ASM Pass 3 inline matches per position: 2..5; 0 = auto)
    uint64_t opt_parser_ht3_bytes = 0;          // -ht3 (ASM Pass 3 short-match table bytes; 0 = default: 128 KiB Zstd, 64 KiB DEFLATE)
    bool     deflate_codec  = false;      // enabled implicitly by -o without -zstd (real raw RFC 1951 DEFLATE)
    bool     zstd_codec     = false;      // -zstd: use Zstd price model (and libzstd encoder with -o)
    const char* output_filename = nullptr; // -o<file> (output raw DEFLATE or .zst stream file)
};

inline void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options] <file>\n"
        "Options (byte sizes accept b/k/m/g/^ suffixes):\n"
        "  -d<S>  dictsize (default: 1g; bare number N means 2^N, clamped to file size)\n"
        "  -h<S>  hash table size, rounded to 2^N (default: dictsize; bare N means 2^N)\n"
        "  -w<N>  match search depth W (default: 8)\n"
        "  -l<L>  layer spec: up to 3 comma-separated layers [bt]<min>[-<max>][:opts]\n"
        "         where opts are m/d/h/w/t/s/s-/i/i- (default: 3,4,5; -bt default: bt3)\n"
        "  -m<N>  max match length (default: 256)\n"
        "  -t<N>  tag size in bytes, 0..8 (default: 4)\n"
        "  -s<N>  skip threshold: after a match of length >= N, skip the matched\n"
        "         span (default: same as -m; -s- disables skipping)\n"
        "  -i     insert skipped positions into the hash table without searching\n"
        "         them (default; -i- drops them instead)\n"
        "  -bt    use binary tree match finder on the last layer (-bt- disables)\n"
        "  -b<S>  optimal parser block size (default: 128k; bare N means N KiB)\n"
        "  -f<N>  optimal parser frequency decay divisor, >= 1.0 (default: 2.0)\n"
        "  -pass0     run reference encoder (default)\n"
        "  -pass1     run ASM Pass 1 (2D hash-table candidate generator)\n"
        "  -pass2     add ASM Pass 2 (match length extension & Pareto filter)\n"
        "  -pass3     add ASM Pass 3 (AVX2 optimal parser forward DP)\n"
        "  -pass4     add Pass 4 (traceback, codec encoding & adaptive price updates)\n"
        "  -deflate   preset: equivalent to -d32k -h128k -l4\n"
        "  -deflate64 preset: equivalent to -d64k -h256k -l4\n"
        "  -zstd      use Zstd RFC 8878 model (-pass0 estimator / -o .zst, or ASM -pass1..-pass4)\n"
        "  -o<file>   write compressed stream to <file> (DEFLATE by default, or .zst with -zstd)\n"
        "  -x<N>      ASM Pass 2 fast compare width M: 32 or 64 (default: 32)\n"
        "  -k<N>      ASM Pass 3 inline matches per position K: 2..5 (default: auto; 2 for Zstd W=8, 3 otherwise)\n"
        "  -ht3<S>    ASM Pass 3 short-match table size (N=3), rounded to 2^N (default: 128k Zstd / 64k DEFLATE, max: 128m; bare N means 2^N)\n"
        , prog);
}

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

inline bool parse_u64_prefix(const char*& p, const char* opt_name, uint64_t& out, uint64_t min_val = 1) {
    if (*p < '0' || *p > '9') {
        std::fprintf(stderr, "Error: invalid value for %s: '%s'\n", opt_name, p);
        return false;
    }
    uint64_t val = 0;
    while (*p >= '0' && *p <= '9') {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            std::fprintf(stderr, "Error: invalid value for %s: overflow\n", opt_name);
            return false;
        }
        val = val * 10u + digit;
        ++p;
    }
    if (val < min_val) {
        std::fprintf(stderr, "Error: invalid value for %s (minimum %llu)\n",
                     opt_name, static_cast<unsigned long long>(min_val));
        return false;
    }
    out = val;
    return true;
}

inline bool parse_u64(const char* str, const char* opt_name, uint64_t& out, uint64_t min_val = 1) {
    const char* p = str;
    if (!parse_u64_prefix(p, opt_name, out, min_val)) {
        return false;
    }
    if (*p != '\0') {
        std::fprintf(stderr, "Error: invalid value for %s: '%s'\n", opt_name, str);
        return false;
    }
    return true;
}

inline bool parse_byte_size(const char*& p, const char* opt_name, uint64_t& out,
                            char default_suffix, uint64_t min_val, bool allow_trailing) {
    uint64_t val = 0;
    if (!parse_u64_prefix(p, opt_name, val, 0)) {
        return false;
    }

    char suffix = default_suffix;
    const char next = ascii_lower(*p);
    if (next == 'b' || next == 'k' || next == 'm' || next == 'g' || next == '^') {
        suffix = next;
        ++p;
    }
    if (!allow_trailing && *p != '\0') {
        std::fprintf(stderr, "Error: invalid suffix for %s: '%s'\n", opt_name, p);
        return false;
    }

    uint64_t bytes = 0;
    switch (suffix) {
        case '^':
            if (val >= 64) {
                std::fprintf(stderr, "Error: power-of-2 exponent too large for %s\n", opt_name);
                return false;
            }
            bytes = uint64_t{1} << val;
            break;
        case 'b':
            bytes = val;
            break;
        case 'k':
            if (val > (std::numeric_limits<uint64_t>::max() >> 10)) {
                std::fprintf(stderr, "Error: value overflow for %s\n", opt_name);
                return false;
            }
            bytes = val << 10;
            break;
        case 'm':
            if (val > (std::numeric_limits<uint64_t>::max() >> 20)) {
                std::fprintf(stderr, "Error: value overflow for %s\n", opt_name);
                return false;
            }
            bytes = val << 20;
            break;
        case 'g':
            if (val > (std::numeric_limits<uint64_t>::max() >> 30)) {
                std::fprintf(stderr, "Error: value overflow for %s\n", opt_name);
                return false;
            }
            bytes = val << 30;
            break;
        default:
            return false;
    }

    if (bytes < min_val) {
        std::fprintf(stderr, "Error: invalid value for %s (minimum %llu bytes)\n",
                     opt_name, static_cast<unsigned long long>(min_val));
        return false;
    }
    out = bytes;
    return true;
}

inline bool parse_double(const char* str, const char* opt_name, double& out) {
    char* end = nullptr;
    const double val = std::strtod(str, &end);
    if (str[0] == '\0' || (end && *end != '\0') || !std::isfinite(val) || val < 1.0) {
        std::fprintf(stderr, "Error: invalid value for %s: '%s'\n", opt_name, str);
        return false;
    }
    out = val;
    return true;
}

// Parse -l<spec>: up to MAX_MF_LAYERS comma-separated layers, each with optional bt prefix,
// required min_match_len, and per-layer options (m/-, d, h, w, t, s/s-, i/i-) optionally separated by ':'.
inline bool parse_l_spec(const char* str, Options& opts) {
    opts.num_specs = 0;
    const char* p = str;
    if (*p == '\0') {
        std::fprintf(stderr, "Error: empty specification for -l\n");
        return false;
    }

    for (;;) {
        if (opts.num_specs >= MAX_MF_LAYERS) {
            std::fprintf(stderr, "Error: too many layers in -l (maximum %zu)\n", MAX_MF_LAYERS);
            return false;
        }
        LayerSpec spec;
        while (*p == ':') {
            ++p;
        }
        if (ascii_lower(p[0]) == 'b' && ascii_lower(p[1]) == 't') {
            p += 2;
            spec.cfg.binary_tree = true;
            spec.has_bt          = true;
        }

        uint64_t min_len = 0;
        if (!parse_u64_prefix(p, "-l", min_len, 1)) {
            return false;
        }
        if (min_len > lz::engine::WORD_BYTES) {
            std::fprintf(stderr, "Error: invalid min_match_len in -l: %llu\n",
                         static_cast<unsigned long long>(min_len));
            return false;
        }
        spec.cfg.min_match_len = static_cast<uint32_t>(min_len);

        while (*p != '\0' && *p != ',') {
            while (*p == ':') {
                ++p;
            }
            if (*p == '\0' || *p == ',') {
                break;
            }
            const char opt = *p++;
            const char low = ascii_lower(opt);
            if (opt == '-' || low == 'm') {
                uint64_t max_len = 0;
                if (!parse_u64_prefix(p, "-l(max_len)", max_len, 1)) {
                    return false;
                }
                if (max_len > std::numeric_limits<uint32_t>::max() - lz::engine::WORD_BYTES) {
                    std::fprintf(stderr, "Error: max_match_len overflow in -l\n");
                    return false;
                }
                spec.cfg.max_match_len = static_cast<uint32_t>(max_len);
                spec.has_max           = true;
            } else if (low == 'd') {
                if (!parse_byte_size(p, "-l(d)", spec.dict_bytes, '^', 1, true)) {
                    return false;
                }
                spec.has_d = true;
            } else if (low == 'h') {
                if (!parse_byte_size(p, "-l(h)", spec.hashtable_bytes, '^', 1, true)) {
                    return false;
                }
                spec.has_h = true;
            } else if (low == 'w') {
                uint64_t w = 0;
                if (!parse_u64_prefix(p, "-l(w)", w, 0)) {
                    return false;
                }
                if (w > std::numeric_limits<uint32_t>::max()) {
                    std::fprintf(stderr, "Error: W overflow in -l\n");
                    return false;
                }
                spec.cfg.max_chain_len = static_cast<uint32_t>(w);
                spec.has_w             = true;
            } else if (low == 't') {
                uint64_t t = 0;
                if (!parse_u64_prefix(p, "-l(t)", t, 0)) {
                    return false;
                }
                if (t > lz::engine::WORD_BYTES) {
                    std::fprintf(stderr, "Error: invalid tag_size in -l: %llu\n",
                                 static_cast<unsigned long long>(t));
                    return false;
                }
                spec.cfg.tag_size = static_cast<uint32_t>(t);
                spec.has_t        = true;
            } else if (low == 's') {
                if (*p == '-') {
                    ++p;
                    spec.cfg.skip_match_len = std::numeric_limits<uint32_t>::max();
                } else {
                    uint64_t s = 0;
                    if (!parse_u64_prefix(p, "-l(s)", s, 1)) {
                        return false;
                    }
                    if (s > std::numeric_limits<uint32_t>::max()) {
                        std::fprintf(stderr, "Error: skip_match_len overflow in -l\n");
                        return false;
                    }
                    spec.cfg.skip_match_len = static_cast<uint32_t>(s);
                }
                spec.has_s = true;
            } else if (low == 'i') {
                if (*p == '-') {
                    ++p;
                    spec.cfg.skip_insert = false;
                } else {
                    spec.cfg.skip_insert = true;
                }
                spec.has_i = true;
            } else {
                std::fprintf(stderr, "Error: unknown layer option '%c' in -l '%s'\n", opt, str);
                return false;
            }
        }

        if (spec.has_max && spec.cfg.min_match_len > spec.cfg.max_match_len) {
            std::fprintf(stderr, "Error: invalid length range in -l (%u > %u)\n",
                         spec.cfg.min_match_len, spec.cfg.max_match_len);
            return false;
        }

        opts.specs[opts.num_specs++] = spec;
        if (*p == '\0') {
            break;
        }
        // Must be ','
        ++p;
        if (*p == '\0') {
            std::fprintf(stderr, "Error: trailing ',' in -l '%s'\n", str);
            return false;
        }
    }

    for (size_t i = 0; i + 1 < opts.num_specs; ++i) {
        if (opts.specs[i].cfg.binary_tree) {
            std::fprintf(stderr, "Error: bt is only allowed on the last layer in -l '%s'\n", str);
            return false;
        }
        if (opts.specs[i + 1].cfg.min_match_len <= opts.specs[i].cfg.min_match_len) {
            std::fprintf(stderr, "Error: layer min_match_len must be strictly increasing in -l '%s'\n", str);
            return false;
        }
    }
    return true;
}

// Parse command line arguments in any order
inline ParseStatus parse(int argc, char** argv, Options& opts) {
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (arg[0] == '-' && arg[1] != '\0') {
            const char opt = arg[1];
            // Bare flags: -i enables skip insertion, -i- disables it
            if (opt == 'i' && arg[2] == '\0') {
                opts.free_layer.cfg.skip_insert = true;
                opts.free_layer.has_i           = true;
                continue;
            }
            if (opt == 'i' && arg[2] == '-' && arg[3] == '\0') {
                opts.free_layer.cfg.skip_insert = false;
                opts.free_layer.has_i           = true;
                continue;
            }
            if (std::strcmp(arg, "-bt") == 0) {
                opts.free_layer.cfg.binary_tree = true;
                opts.free_layer.has_bt          = true;
                continue;
            }
            if (std::strcmp(arg, "-bt-") == 0) {
                opts.free_layer.cfg.binary_tree = false;
                opts.free_layer.has_bt          = true;
                continue;
            }
            if (std::strncmp(arg, "-pass", 5) == 0) {
                const char* pass_str = arg + 5;
                if (*pass_str == '\0' && i + 1 < argc) {
                    pass_str = argv[++i];
                }
                uint64_t pass_val = 0;
                if (!parse_u64(pass_str, "-pass", pass_val, 0)) {
                    return ParseStatus::error;
                }
                if (pass_val > 4u) {
                    std::fprintf(stderr, "Error: invalid value for -pass: '%s' (expected 0..4)\n", pass_str);
                    return ParseStatus::error;
                }
                opts.asm_pass = static_cast<uint32_t>(pass_val);
                continue;
            }
            if (std::strcmp(arg, "-deflate") == 0) {
                opts.free_layer.dict_bytes      = 32ULL << 10;
                opts.free_layer.has_d           = true;
                opts.free_layer.hashtable_bytes = 128ULL << 10;
                opts.free_layer.has_h           = true;
                if (!parse_l_spec("4", opts)) {
                    return ParseStatus::error;
                }
                continue;
            }
            if (std::strcmp(arg, "-deflate64") == 0) {
                opts.free_layer.dict_bytes      = 64ULL << 10;
                opts.free_layer.has_d           = true;
                opts.free_layer.hashtable_bytes = 256ULL << 10;
                opts.free_layer.has_h           = true;
                if (!parse_l_spec("4", opts)) {
                    return ParseStatus::error;
                }
                continue;
            }
            if (std::strcmp(arg, "-zstd") == 0) {
                opts.zstd_codec = true;
                continue;
            }
            if (std::strncmp(arg, "-ht3", 4) == 0) {
                const char* ht3_str = arg + 4;
                if (*ht3_str == '\0' && i + 1 < argc) {
                    ht3_str = argv[++i];
                }
                const char* p = ht3_str;
                uint64_t bytes = 0;
                if (!parse_byte_size(p, "-ht3", bytes, '^', 1, false)) {
                    return ParseStatus::error;
                }
                if (bytes > (128ULL << 20)) {
                    std::fprintf(stderr, "Error: invalid value for -ht3: '%s' (maximum 128 MiB)\n", ht3_str);
                    return ParseStatus::error;
                }
                opts.opt_parser_ht3_bytes = bytes;
                continue;
            }
            const char* val_str = arg + 2;
            if (*val_str == '\0' && i + 1 < argc) {
                val_str = argv[++i]; // Also allow space-separated value
            }
            if (opt == 'o') {
                if (*val_str == '\0') {
                    std::fprintf(stderr, "Error: missing output filename for -o\n");
                    return ParseStatus::error;
                }
                opts.output_filename = val_str;
                continue;
            }
            if (opt == 'l') {
                if (!parse_l_spec(val_str, opts)) {
                    return ParseStatus::error;
                }
                continue;
            }
            if (opt == 's' && std::strcmp(val_str, "-") == 0) {
                // -s- disables the skip mechanism with a deliberately large threshold
                opts.free_layer.cfg.skip_match_len = std::numeric_limits<uint32_t>::max();
                opts.free_layer.has_s              = true;
                continue;
            }
            if (opt == 'f') {
                double val = 0.0;
                if (!parse_double(val_str, arg, val)) {
                    return ParseStatus::error;
                }
                opts.freq_divisor = val;
                continue;
            }
            if (opt == 'd' || opt == 'h' || opt == 'b') {
                const char* p = val_str;
                const char def_suffix = (opt == 'b') ? 'k' : '^';
                uint64_t bytes = 0;
                if (!parse_byte_size(p, arg, bytes, def_suffix, 1, false)) {
                    return ParseStatus::error;
                }
                if (opt == 'd') {
                    opts.free_layer.dict_bytes = bytes;
                    opts.free_layer.has_d      = true;
                } else if (opt == 'h') {
                    opts.free_layer.hashtable_bytes = bytes;
                    opts.free_layer.has_h           = true;
                } else {
                    if (bytes > std::numeric_limits<uint32_t>::max()) {
                        std::fprintf(stderr, "Error: invalid value for %s: '%s'\n", arg, val_str);
                        return ParseStatus::error;
                    }
                    opts.optblock_bytes = static_cast<uint32_t>(bytes);
                }
                continue;
            }

            const uint64_t min_val = (opt == 'w' || opt == 't') ? 0 : 1;
            uint64_t val = 0;
            if (!parse_u64(val_str, arg, val, min_val)) {
                return ParseStatus::error;
            }
            if (val > std::numeric_limits<uint32_t>::max()) {
                std::fprintf(stderr, "Error: invalid value for %s: '%s'\n", arg, val_str);
                return ParseStatus::error;
            }
            switch (opt) {
                case 'w': opts.free_layer.cfg.max_chain_len = static_cast<uint32_t>(val); opts.free_layer.has_w = true; break;
                case 'm': opts.free_layer.cfg.max_match_len = static_cast<uint32_t>(val); opts.free_layer.has_max = true; break;
                case 't': opts.free_layer.cfg.tag_size      = static_cast<uint32_t>(val); opts.free_layer.has_t = true; break;
                case 's': opts.free_layer.cfg.skip_match_len = static_cast<uint32_t>(val); opts.free_layer.has_s = true; break;
                case 'x':
                    if (val != 32 && val != 64) {
                        std::fprintf(stderr, "Error: invalid value for %s: '%s' (expected 32 or 64)\n", arg, val_str);
                        return ParseStatus::error;
                    }
                    opts.pass2_fast_len = static_cast<uint32_t>(val);
                    break;
                case 'k':
                    if (val < 2 || val > 5) {
                        std::fprintf(stderr, "Error: invalid value for %s: '%s' (expected 2, 3, 4, or 5)\n", arg, val_str);
                        return ParseStatus::error;
                    }
                    opts.opt_parser_k = static_cast<uint32_t>(val);
                    break;
                default:
                    std::fprintf(stderr, "Error: unknown option '%s'\n", arg);
                    print_usage(argv[0]);
                    return ParseStatus::error;
            }
        } else if (!opts.filename) {
            opts.filename = arg;
        } else {
            std::fprintf(stderr, "Error: multiple input files specified ('%s' and '%s')\n", opts.filename, arg);
            return ParseStatus::error;
        }
    }

    if (!opts.filename) {
        print_usage(argv[0]);
        return ParseStatus::error;
    }

    opts.deflate_codec = (opts.output_filename != nullptr) && !opts.zstd_codec;

    const bool deflate_defaults = opts.deflate_codec || (opts.asm_pass == 4u && !opts.zstd_codec);
    if (deflate_defaults && !opts.free_layer.has_max) {
        opts.free_layer.cfg.max_match_len = 258u;
    }

    // Validate free_layer and compute max_overrun across all parsed layers
    uint32_t max_len = opts.free_layer.cfg.max_match_len;
    if (opts.free_layer.cfg.max_match_len > std::numeric_limits<uint32_t>::max() - lz::engine::WORD_BYTES ||
        opts.free_layer.cfg.tag_size > lz::engine::WORD_BYTES) {
        std::fprintf(stderr, "Error: invalid length/tag parameters (m=%u, t=%u)\n",
                     opts.free_layer.cfg.max_match_len, opts.free_layer.cfg.tag_size);
        return ParseStatus::error;
    }
    if (opts.num_specs == 0) {
        const uint32_t min_len = opts.free_layer.cfg.binary_tree
                                     ? 3u
                                     : ((deflate_defaults || opts.asm_pass == 4u) ? 4u : 5u);
        if (min_len > opts.free_layer.cfg.max_match_len) {
            std::fprintf(stderr, "Error: invalid length/tag parameters (l=%u, m=%u, t=%u)\n",
                         min_len, opts.free_layer.cfg.max_match_len, opts.free_layer.cfg.tag_size);
            return ParseStatus::error;
        }
    } else {
        max_len = 0;
        for (size_t i = 0; i + 1 < opts.num_specs; ++i) {
            const LayerSpec& s = opts.specs[i];
            const uint32_t layer_max = s.has_max ? s.cfg.max_match_len : s.cfg.min_match_len;
            max_len = std::max(max_len, layer_max);
        }
        const LayerSpec& last = opts.specs[opts.num_specs - 1];
        const uint32_t last_max = last.has_max ? last.cfg.max_match_len : opts.free_layer.cfg.max_match_len;
        if (last.cfg.min_match_len > last_max) {
            std::fprintf(stderr, "Error: invalid length/tag parameters (l=%u, m=%u)\n",
                         last.cfg.min_match_len, last_max);
            return ParseStatus::error;
        }
        max_len = std::max(max_len, last_max);
    }

    opts.max_overrun = lz::engine::overrun_for(max_len);
    if (opts.asm_pass != 0u) {
        opts.max_overrun = std::max(opts.max_overrun, 128u);
    }
    return ParseStatus::ok;
}

// Resolve an auxiliary (non-last) layer: l<=3 uses 64 KiB defaults, l>=4 uses 1 MiB defaults
inline lz::engine::MatchFinderConfig resolve_auxiliary_layer(const LayerSpec& spec, size_t filesize,
                                                 bool deflate_codec = false) {
    uint64_t default_bytes = (spec.cfg.min_match_len <= 3) ? (64ULL << 10) : (1ULL << 20);
    if (deflate_codec) {
        default_bytes = 32ULL << 10;
    }
    const uint64_t dict_bytes = spec.has_d ? spec.dict_bytes : default_bytes;
    const uint64_t hash_bytes = spec.has_h ? spec.hashtable_bytes : dict_bytes;

    lz::engine::MatchFinderConfig cfg;
    cfg.min_match_len  = spec.cfg.min_match_len;
    cfg.max_match_len  = spec.has_max ? spec.cfg.max_match_len : spec.cfg.min_match_len;
    cfg.tag_size       = spec.has_t ? spec.cfg.tag_size : 1u;
    cfg.dictsize       = static_cast<uint32_t>(std::min<uint64_t>(dict_bytes, std::max<size_t>(1, filesize)));
    cfg.max_chain_len  = spec.has_w ? spec.cfg.max_chain_len : 8u;
    cfg.hash_bits      = (cfg.max_chain_len > 0)
                             ? std::clamp<uint32_t>(lz::engine::ctz64(lz::engine::next_pow2(hash_bytes / sizeof(uint32_t))), 1u, 32u)
                             : 0u;
    cfg.skip_match_len = spec.has_s ? spec.cfg.skip_match_len : cfg.max_match_len;
    cfg.skip_insert    = spec.has_i ? spec.cfg.skip_insert : true;
    cfg.binary_tree    = false;
    return cfg;
}

// Resolve the last (or single) layer: -l settings take priority over free CLI options
inline lz::engine::MatchFinderConfig resolve_last_layer(const LayerSpec& spec, const LayerSpec& free_layer, size_t filesize) {
    lz::engine::MatchFinderConfig cfg;
    cfg.min_match_len  = spec.cfg.min_match_len;
    cfg.max_match_len  = spec.has_max ? spec.cfg.max_match_len : free_layer.cfg.max_match_len;
    cfg.tag_size       = spec.has_t ? spec.cfg.tag_size : free_layer.cfg.tag_size;
    cfg.max_chain_len  = spec.has_w ? spec.cfg.max_chain_len : free_layer.cfg.max_chain_len;
    cfg.skip_match_len = spec.has_s ? spec.cfg.skip_match_len : free_layer.cfg.skip_match_len;
    cfg.skip_insert    = spec.has_i ? spec.cfg.skip_insert : free_layer.cfg.skip_insert;
    cfg.binary_tree    = spec.has_bt ? spec.cfg.binary_tree : free_layer.cfg.binary_tree;

    uint64_t dict_bytes = spec.has_d ? spec.dict_bytes : free_layer.dict_bytes;
    dict_bytes          = std::min<uint64_t>(dict_bytes, std::max<size_t>(1, filesize));
    cfg.dictsize        = static_cast<uint32_t>(dict_bytes);

    if (cfg.max_chain_len > 0) {
        const uint64_t opt_hash       = spec.has_h ? spec.hashtable_bytes : free_layer.hashtable_bytes;
        const uint64_t hashtable_size = opt_hash ? opt_hash : dict_bytes;
        const uint64_t bucket_bytes   = cfg.binary_tree
                                            ? sizeof(uint32_t)
                                            : static_cast<uint64_t>(cfg.max_chain_len) * lz::engine::WORD_BYTES;
        const uint64_t actual_hash_size = lz::engine::next_pow2(hashtable_size / bucket_bytes);
        cfg.hash_bits = std::clamp<uint32_t>(lz::engine::ctz64(actual_hash_size), 1u, 32u);
    } else {
        cfg.hash_bits = 0;
    }

    if (cfg.binary_tree) {
        cfg.tag_size = 0;
    }
    if (cfg.skip_match_len == 0) {
        cfg.skip_match_len = cfg.max_match_len;
    }
    return cfg;
}

// Resolve defaults that depend on the input size and validate the parameters
inline bool resolve(Options& opts, size_t filesize) {
    if (opts.zstd_codec) {
        opts.deflate_codec = false;
    }
    const bool is_pass4 = (opts.asm_pass == 4u);
    if (opts.output_filename != nullptr && opts.asm_pass != 0u && !is_pass4) {
        std::fprintf(stderr, "Error: -o cannot be combined with -pass1..-pass3\n");
        return false;
    }
    const bool deflate_output = opts.deflate_codec || (is_pass4 && !opts.zstd_codec);
    if (deflate_output) {
        if (!opts.free_layer.has_d) {
            opts.free_layer.dict_bytes = 32ULL << 10;
        }
        if (!opts.free_layer.has_h) {
            opts.free_layer.hashtable_bytes = 128ULL << 10;
        }
        if (!opts.free_layer.has_max) {
            opts.free_layer.cfg.max_match_len = 258u;
        }
    }

    if (opts.asm_pass != 0u) {
        LayerSpec asm_spec;
        if (opts.num_specs == 0) {
            asm_spec.cfg.min_match_len = is_pass4 ? 4u : 5u;
        } else {
            asm_spec = opts.specs[opts.num_specs - 1];
        }
        asm_spec.cfg.binary_tree = false;
        asm_spec.has_bt          = true;
        opts.num_layers = 1;
        opts.layers[0]  = resolve_last_layer(asm_spec, opts.free_layer, filesize);
    } else if (opts.num_specs == 0) {
        if (opts.free_layer.cfg.binary_tree) {
            LayerSpec bt_spec;
            bt_spec.cfg.min_match_len = 3;
            opts.num_layers = 1;
            opts.layers[0]  = resolve_last_layer(bt_spec, opts.free_layer, filesize);
        } else if (opts.deflate_codec) {
            LayerSpec l4;
            l4.cfg.min_match_len = 4;
            opts.num_layers = 1;
            opts.layers[0]  = resolve_last_layer(l4, opts.free_layer, filesize);
        } else {
            LayerSpec l3, l4, l5;
            l3.cfg.min_match_len = 3;
            l4.cfg.min_match_len = 4;
            l5.cfg.min_match_len = 5;
            opts.num_layers = 3;
            opts.layers[0]  = resolve_auxiliary_layer(l3, filesize, opts.deflate_codec);
            opts.layers[1]  = resolve_auxiliary_layer(l4, filesize, opts.deflate_codec);
            opts.layers[2]  = resolve_last_layer(l5, opts.free_layer, filesize);
        }
    } else {
        opts.num_layers = opts.num_specs;
        for (size_t i = 0; i + 1 < opts.num_layers; ++i) {
            if (opts.specs[i].cfg.binary_tree) {
                std::fprintf(stderr, "Error: bt is only allowed on the last layer\n");
                return false;
            }
            if (opts.specs[i + 1].cfg.min_match_len <= opts.specs[i].cfg.min_match_len) {
                std::fprintf(stderr, "Error: layer min_match_len must be strictly increasing\n");
                return false;
            }
            opts.layers[i] = resolve_auxiliary_layer(opts.specs[i], filesize, opts.deflate_codec);
        }
        opts.layers[opts.num_layers - 1] =
            resolve_last_layer(opts.specs[opts.num_layers - 1], opts.free_layer, filesize);
    }

    uint32_t max_len = 0;
    for (size_t i = 0; i < opts.num_layers; ++i) {
        const lz::engine::MatchFinderConfig& cfg = opts.layers[i];
        if (cfg.min_match_len < 1 || cfg.min_match_len > lz::engine::WORD_BYTES ||
            cfg.max_match_len > std::numeric_limits<uint32_t>::max() - lz::engine::WORD_BYTES ||
            cfg.min_match_len > cfg.max_match_len || cfg.tag_size > lz::engine::WORD_BYTES) {
            std::fprintf(stderr, "Error: invalid length/tag parameters (l=%u, m=%u, t=%u)\n",
                         cfg.min_match_len, cfg.max_match_len, cfg.tag_size);
            return false;
        }
        if (is_pass4 && !opts.zstd_codec && (cfg.dictsize > 32768u || cfg.min_match_len < 3u)) {
            std::fprintf(stderr,
                         "Error: DEFLATE -pass4 requires dictsize <= 32768 and min_match_len >= 3 "
                         "(got d=%u, l=%u)\n",
                         cfg.dictsize, cfg.min_match_len);
            return false;
        }
        if (opts.deflate_codec && !is_pass4 &&
            (cfg.dictsize > 32768u || cfg.min_match_len < 3u || cfg.max_match_len > 258u)) {
            std::fprintf(stderr,
                         "Error: DEFLATE output requires dictsize <= 32768 and match length in 3..258 "
                         "(got d=%u, l=%u, m=%u)\n",
                         cfg.dictsize, cfg.min_match_len, cfg.max_match_len);
            return false;
        }
        if (opts.zstd_codec && (cfg.dictsize > (1u << 31) || cfg.min_match_len < 3u)) {
            std::fprintf(stderr,
                         "Error: Zstd mode requires dictsize <= 2 GiB and min_match_len >= 3 "
                         "(got d=%u, l=%u)\n",
                         cfg.dictsize, cfg.min_match_len);
            return false;
        }
        max_len = std::max(max_len, cfg.max_match_len);
    }

    opts.max_overrun = lz::engine::overrun_for(max_len);
    if (opts.asm_pass != 0u) {
        opts.max_overrun = std::max(opts.max_overrun, 128u);
    }
    if (opts.zstd_codec && opts.optblock_bytes > 131072u) {
        std::fprintf(stderr, "Error: Zstd block size too large (%u bytes, maximum 131072)\n",
                     opts.optblock_bytes);
        return false;
    }
    if (deflate_output) {
        constexpr uint32_t kMaxDeflateBlock = (1u << 22) - 2u;
        constexpr uint32_t kMaxLitrunMask   = (1u << 23) - 1u;
        if (opts.optblock_bytes > kMaxDeflateBlock ||
            opts.optblock_bytes > kMaxLitrunMask - opts.max_overrun) {
            std::fprintf(stderr, "Error: DEFLATE block size too large (%u bytes)\n",
                         opts.optblock_bytes);
            return false;
        }
    }
    if (filesize > std::numeric_limits<uint32_t>::max() - opts.max_overrun) {
        std::fprintf(stderr, "Error: file too large (%zu bytes)\n", filesize);
        return false;
    }
    for (size_t i = 0; i < opts.num_layers; ++i) {
        opts.layers[i].overrun = opts.max_overrun;
    }
    return true;
}

} // namespace lz::cli
