// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include <bulatlz.hpp>

namespace blz {
namespace cli {

static constexpr int kMinLevel      = BULATLZ_MIN_LEVEL;
static constexpr int kMaxLevel      = BULATLZ_MAX_LEVEL;
static constexpr int kDefaultLevel  = BULATLZ_DEFAULT_LEVEL;
static constexpr int kBenchMinLevel = 1;
static constexpr int kBenchMaxLevel = 22;

static constexpr uint64_t kMaxHashTableBytes = uint64_t{32} << 30; // 32 GiB Pass 1 limit
static constexpr uint32_t kMinHt3Bits        = 1u;
static constexpr uint32_t kMaxHt3Bits        = 24u;
static constexpr uint64_t kMaxHt3Bytes       = uint64_t{128} << 20; // 128 MiB (2^24 x 8 B)
static constexpr uint32_t kMaxZstdBlockBytes = 131072u;
static constexpr uint32_t kMaxDeflateBlock   = (1u << 22) - 2u;
static constexpr uint32_t kMaxDeflateDict    = 32768u;
static constexpr uint32_t kMaxZstdDict       = uint32_t{1} << 31; // 2 GiB
static constexpr uint32_t kMinWindowLog      = 10u;
static constexpr uint32_t kMaxWindowLog      = 31u;
static constexpr uint64_t kMinUserJobSize    = 32u;

template <typename T>
inline constexpr T clamp_val(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((hi < v) ? hi : v);
}

enum class HashOverrideKind {
    none,
    bytes,    // h / hash: total hash table budget in bytes
    slot_log, // hlog / hashLog: log2 of total hash table slots (rows * W)
    row_bits  // hb / hashBits: direct bulatlz_params.hash_bits (log2 of rows)
};

enum class Ht3OverrideKind {
    none,
    bytes, // ht3: Pass 3 3-byte hash table budget in bytes
    bits   // ht3Log / ht3Bits: direct bulatlz_params.ht3_bits (log2 of entries)
};

enum class ChecksumMode {
    auto_default, // Zstd: enabled (1), DEFLATE: disabled (0)
    enabled,      // Explicit -C / --check
    disabled      // Explicit --no-check
};

enum class AutoThreads {
    physical, // Physical CPU cores (default, matching zstd)
    logical   // Logical CPU threads (SMT / Hyper-Threading)
};

enum class OverlapMode {
    auto_full,  // 100% of dict_size (default)
    log_scale,  // overlapLog 1..9 (1 = 0 B, 2..9 = dict_size >> (9 - log))
    exact_bytes // Explicit overlap byte count clamped to dict_size
};

struct ParamOverrides {
    bool             has_dict       = false;
    uint64_t         dict_bytes     = 0u;
    HashOverrideKind hash_kind      = HashOverrideKind::none;
    uint64_t         hash_value     = 0u;
    Ht3OverrideKind  ht3_kind       = Ht3OverrideKind::none;
    uint64_t         ht3_value      = 0u;
    bool             has_chain      = false;
    uint32_t         chain_len      = 0u;
    bool             has_min_match  = false;
    uint32_t         min_match_len  = 0u;
    bool             has_max_match  = false;
    uint32_t         max_match_len  = 0u;
    bool             has_block      = false;
    uint32_t         block_size     = 0u;
    bool             has_fast_match = false;
    uint32_t         fast_match_len = 0u;
    bool             has_parser_k   = false;
    uint32_t         parser_k       = 0u;
    ChecksumMode     checksum       = ChecksumMode::auto_default;
    OverlapMode      overlap_mode   = OverlapMode::auto_full;
    uint32_t         overlap_log    = 0u; // 1..9 when overlap_mode == log_scale
    uint64_t         overlap_bytes  = 0u; // bytes when overlap_mode == exact_bytes
    bool             has_job_size   = false;
    uint64_t         job_size       = 0u; // 0 = auto max(2 MiB, 4 * dict_size)
};

// Smallest power of two >= v (clamped to 2^63 to avoid shift UB).
inline uint64_t next_pow2(uint64_t v) noexcept {
    if (v <= 1u) {
        return 1u;
    }
    if (v > (uint64_t{1} << 63)) {
        return uint64_t{1} << 63;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1u;
}

// Floor base-2 logarithm for v >= 1 (returns 0 for v <= 1).
inline uint32_t log2_floor(uint64_t v) noexcept {
    uint32_t r = 0u;
    while (v > 1u) {
        v >>= 1u;
        ++r;
    }
    return r;
}

// Effective Zstd-style windowLog in [kMinWindowLog..kMaxWindowLog] for a dictionary size.
inline uint32_t dict_window_log(uint32_t dict_size) noexcept {
    return clamp_val<uint32_t>(log2_floor(next_pow2(dict_size)), kMinWindowLog, kMaxWindowLog);
}

// Effective windowLog in [kMinWindowLog..kMaxWindowLog].
// For Zstd, matches the RFC 8878 frame header windowLog computed from max(eff_dict, eff_block).
inline uint32_t effective_window_log(const bulatlz::Params& p,
                                     uint64_t               file_size,
                                     bool                   known_size) noexcept {
    const uint64_t eff_dict = known_size
                                  ? std::min<uint64_t>(p.dict_size, file_size)
                                  : static_cast<uint64_t>(p.dict_size);
    uint64_t need = eff_dict;
    if (p.codec == BULATLZ_CODEC_ZSTD) {
        const uint64_t eff_block = known_size
                                       ? std::min<uint64_t>(p.block_size, file_size)
                                       : static_cast<uint64_t>(p.block_size);
        if (eff_block > need) {
            need = eff_block;
        }
    }
    return dict_window_log(static_cast<uint32_t>(need));
}

// Format a decimal integer with comma thousands separators (e.g. 147492 -> "147,492").
inline std::string format_u64(uint64_t value) {
    const std::string digits      = std::to_string(value);
    const size_t      first_group = (digits.size() - 1u) % 3u + 1u;
    std::string       out;
    out.reserve(digits.size() + digits.size() / 3u);
    out.append(digits, 0u, first_group);
    for (size_t i = first_group; i < digits.size(); i += 3u) {
        out.push_back(',');
        out.append(digits, i, 3u);
    }
    return out;
}

// Format an exact binary byte size concisely (e.g. "64 MiB", "128 KiB", "500 B").
inline std::string format_bytes_human(uint64_t bytes) {
    char buf[48];
    if (bytes >= (uint64_t{1} << 30) && (bytes & ((uint64_t{1} << 30) - 1u)) == 0u) {
        std::snprintf(buf, sizeof(buf), "%llu GiB", static_cast<unsigned long long>(bytes >> 30));
    } else if (bytes >= (uint64_t{1} << 20) && (bytes & ((uint64_t{1} << 20) - 1u)) == 0u) {
        std::snprintf(buf, sizeof(buf), "%llu MiB", static_cast<unsigned long long>(bytes >> 20));
    } else if (bytes >= (uint64_t{1} << 10) && (bytes & ((uint64_t{1} << 10) - 1u)) == 0u) {
        std::snprintf(buf, sizeof(buf), "%llu KiB", static_cast<unsigned long long>(bytes >> 10));
    } else {
        std::snprintf(buf, sizeof(buf), "%s B", format_u64(bytes).c_str());
    }
    return std::string(buf);
}

inline uint32_t chain_log2(uint32_t chain_len) noexcept {
    if (chain_len == 32u) {
        return 5u;
    }
    if (chain_len == 16u) {
        return 4u;
    }
    return 3u;
}

inline uint32_t max_hash_bits_for_chain(uint32_t chain_len) noexcept {
    if (chain_len == 32u) {
        return 27u;
    }
    if (chain_len == 16u) {
        return 28u;
    }
    return 29u;
}

inline uint64_t hash_table_bytes(uint32_t hash_bits, uint32_t chain_len) noexcept {
    return (uint64_t{1} << hash_bits) * static_cast<uint64_t>(chain_len) * 8u;
}

inline uint64_t ht3_table_bytes(uint32_t ht3_bits) noexcept {
    return (ht3_bits > 0u) ? (uint64_t{8} << ht3_bits) : 0u;
}

inline const char* codec_name(uint32_t codec) noexcept {
    return (codec == BULATLZ_CODEC_DEFLATE) ? "deflate" : "zstd";
}

inline const char* default_extension(bulatlz::Codec codec) noexcept {
    return (codec == BULATLZ_CODEC_DEFLATE) ? ".deflate" : ".zst";
}

inline bool hash_bytes_to_bits(uint64_t     table_bytes,
                               uint32_t     chain_len,
                               uint32_t&    out_bits,
                               std::string& err) {
    if (table_bytes > kMaxHashTableBytes) {
        err = "hash table size exceeds 32 GiB limit";
        return false;
    }
    const uint64_t bucket_bytes = static_cast<uint64_t>(chain_len) * 8u;
    const uint64_t raw_rows     = std::max<uint64_t>(table_bytes / bucket_bytes, 2u);
    const uint64_t rows         = next_pow2(raw_rows);
    const uint32_t max_hb       = max_hash_bits_for_chain(chain_len);
    const uint32_t hb           = log2_floor(rows);
    if (hb < 1u || hb > max_hb) {
        err = "hash table size exceeds 32 GiB limit";
        return false;
    }
    out_bits = hb;
    return true;
}

inline bool ht3_bytes_to_bits(uint64_t table_bytes, uint32_t& out_bits, std::string& err) {
    if (table_bytes > kMaxHt3Bytes) {
        err = "ht3 table size exceeds 128 MiB limit";
        return false;
    }
    const uint64_t raw_entries = std::max<uint64_t>(table_bytes / 8u, 2u);
    const uint64_t entries     = next_pow2(raw_entries);
    const uint32_t bits        = log2_floor(entries);
    if (bits < kMinHt3Bits || bits > kMaxHt3Bits) {
        err = "ht3 table size exceeds 128 MiB limit";
        return false;
    }
    out_bits = bits;
    return true;
}

/*
 * Resolve compression level preset (via libbulatlz), small-file downsizing,
 * and CLI parameter overrides into a validated `bulatlz::Params` structure.
 */
inline bool resolve_params(bulatlz::Codec        codec,
                           int                   level,
                           const ParamOverrides& ov,
                           uint64_t              input_size,
                           bool                  known_input_size,
                           bulatlz::Params&      out,
                           std::string&          err,
                           bool                  default_checksum = true) {
    if (codec != BULATLZ_CODEC_ZSTD && codec != BULATLZ_CODEC_DEFLATE) {
        err = "unsupported codec";
        return false;
    }
    if (level < kMinLevel || level > kMaxLevel) {
        err = "compression level " + std::to_string(level)
            + " out of supported range (" + std::to_string(kMinLevel)
            + ".." + std::to_string(kMaxLevel) + ")";
        return false;
    }

    const uint64_t size_hint = known_input_size
                                   ? std::min<uint64_t>(input_size, BULATLZ_CONTENTSIZE_UNKNOWN - 1u)
                                   : BULATLZ_CONTENTSIZE_UNKNOWN;

    bulatlz::Params base{};
    if (bulatlz::init_level_params(base, codec, level, size_hint) != BULATLZ_OK) {
        err = "failed to resolve compression level preset";
        return false;
    }

    // Resolve chain_len (W) first because hlog/h depend on W.
    const uint32_t chain_len = ov.has_chain ? ov.chain_len : base.chain_len;
    if (chain_len != 8u && chain_len != 16u && chain_len != 32u) {
        err = "chain_len (w) must be 8, 16, or 32";
        return false;
    }

    const uint32_t min_match = ov.has_min_match ? ov.min_match_len : base.min_match_len;
    if (codec == BULATLZ_CODEC_ZSTD) {
        if (min_match != 3u && min_match != 4u && min_match != 5u) {
            err = "Zstd min_match_len (mml/n) must be 3, 4, or 5";
            return false;
        }
    } else if (min_match != 4u && min_match != 5u) {
        err = "DEFLATE min_match_len (mml/n) must be 4 or 5";
        return false;
    }

    const uint32_t fast_match = ov.has_fast_match ? ov.fast_match_len : base.fast_match_len;
    if (fast_match != 32u && fast_match != 64u) {
        err = "fast_match_len (M/x) must be 32 or 64";
        return false;
    }

    const uint32_t default_k = (codec == BULATLZ_CODEC_ZSTD && chain_len == 8u) ? 2u : 3u;
    const uint32_t parser_k  = ov.has_parser_k ? ov.parser_k : default_k;
    if (parser_k < 2u || parser_k > 5u) {
        err = "parser_k (k/K) must be 2, 3, 4, or 5";
        return false;
    }

    const uint32_t max_match = ov.has_max_match ? ov.max_match_len : base.max_match_len;
    if (max_match < min_match) {
        err = "max_match_len must be >= min_match_len";
        return false;
    }
    if (max_match < fast_match) {
        err = "max_match_len must be >= fast_match_len (" + std::to_string(fast_match) + ")";
        return false;
    }

    const uint32_t max_block  = (codec == BULATLZ_CODEC_ZSTD) ? kMaxZstdBlockBytes : kMaxDeflateBlock;
    const uint32_t block_size = ov.has_block ? ov.block_size : base.block_size;
    if (block_size < 1u || block_size > max_block) {
        err = std::string(codec_name(codec)) + " block_size must be in 1.."
            + format_u64(max_block) + " bytes";
        return false;
    }

    const uint64_t max_dict = (codec == BULATLZ_CODEC_ZSTD)
                                  ? static_cast<uint64_t>(kMaxZstdDict)
                                  : static_cast<uint64_t>(kMaxDeflateDict);
    uint64_t dict_bytes = base.dict_size;
    if (ov.has_dict) {
        if (ov.dict_bytes < 1u || ov.dict_bytes > max_dict) {
            err = std::string(codec_name(codec)) + " dict_size must be in 1.."
                + format_bytes_human(max_dict);
            return false;
        }
        dict_bytes = ov.dict_bytes;
    }

    uint32_t       hash_bits = 0u;
    const uint32_t log_w     = chain_log2(chain_len);
    const uint32_t max_hb    = max_hash_bits_for_chain(chain_len);

    switch (ov.hash_kind) {
        case HashOverrideKind::row_bits:
            if (ov.hash_value < 1u || ov.hash_value > max_hb) {
                err = "hashBits (hb) for W=" + std::to_string(chain_len)
                    + " must be in 1.." + std::to_string(max_hb);
                return false;
            }
            hash_bits = static_cast<uint32_t>(ov.hash_value);
            break;

        case HashOverrideKind::slot_log: {
            const uint32_t min_hlog = log_w + 1u;
            const uint32_t max_hlog = log_w + max_hb; // 32 (32 GiB)
            if (ov.hash_value < min_hlog || ov.hash_value > max_hlog) {
                err = "hashLog (hlog) for W=" + std::to_string(chain_len)
                    + " must be in " + std::to_string(min_hlog) + ".." + std::to_string(max_hlog);
                return false;
            }
            hash_bits = static_cast<uint32_t>(ov.hash_value) - log_w;
            break;
        }

        case HashOverrideKind::bytes:
            if (!hash_bytes_to_bits(ov.hash_value, chain_len, hash_bits, err)) {
                return false;
            }
            break;

        case HashOverrideKind::none:
            if ((known_input_size && input_size == 0u) || chain_len == base.chain_len) {
                hash_bits = base.hash_bits;
            } else {
                const uint64_t target = hash_table_bytes(base.hash_bits, base.chain_len);
                if (!hash_bytes_to_bits(target, chain_len, hash_bits, err)) {
                    return false;
                }
            }
            break;
    }

    uint32_t ht3_bits = 0u;
    if (codec == BULATLZ_CODEC_DEFLATE) {
        if (ov.ht3_kind != Ht3OverrideKind::none) {
            err = "ht3 / ht3Log / ht3Bits are only supported for Zstd";
            return false;
        }
        ht3_bits = 0u;
    } else {
        switch (ov.ht3_kind) {
            case Ht3OverrideKind::bits:
                if (ov.ht3_value < kMinHt3Bits || ov.ht3_value > kMaxHt3Bits) {
                    err = "ht3Log / ht3Bits must be in " + std::to_string(kMinHt3Bits)
                        + ".." + std::to_string(kMaxHt3Bits);
                    return false;
                }
                ht3_bits = static_cast<uint32_t>(ov.ht3_value);
                break;

            case Ht3OverrideKind::bytes:
                if (!ht3_bytes_to_bits(ov.ht3_value, ht3_bits, err)) {
                    return false;
                }
                break;

            case Ht3OverrideKind::none:
                ht3_bits = base.ht3_bits;
                break;
        }
    }

    if (codec == BULATLZ_CODEC_DEFLATE && ov.checksum == ChecksumMode::enabled) {
        err = "content checksums (-C / --check) are not supported with raw --deflate streams";
        return false;
    }

    out                  = base;
    out.pass             = BULATLZ_PASS_ENCODE;
    out.isa              = BULATLZ_ISA_AUTO;
    out.dict_size        = static_cast<uint32_t>(dict_bytes);
    out.hash_bits        = hash_bits;
    out.block_size       = block_size;
    out.min_match_len    = min_match;
    out.max_match_len    = max_match;
    out.chain_len        = chain_len;
    out.fast_match_len   = fast_match;
    out.parser_k         = parser_k;
    const bool want_checksum = (ov.checksum == ChecksumMode::enabled)
                            || (ov.checksum == ChecksumMode::auto_default && default_checksum);
    out.content_checksum = (codec == BULATLZ_CODEC_ZSTD && want_checksum) ? 1u : 0u;
    out.ht3_bits         = ht3_bits;
    return true;
}

inline bool params_equal(const bulatlz::Params& a, const bulatlz::Params& b) noexcept {
    return a.codec == b.codec
        && a.pass == b.pass
        && a.isa == b.isa
        && a.dict_size == b.dict_size
        && a.hash_bits == b.hash_bits
        && a.block_size == b.block_size
        && a.min_match_len == b.min_match_len
        && a.max_match_len == b.max_match_len
        && a.chain_len == b.chain_len
        && a.fast_match_len == b.fast_match_len
        && a.parser_k == b.parser_k
        && a.content_checksum == b.content_checksum
        && a.ht3_bits == b.ht3_bits;
}

/*
 * Maximum logical span (prefix + src_size) accepted by libbulatlz per call:
 *   - min_match_len == 4 (Pass 1 N=4): 2 GiB (0x80000000)
 *   - min_match_len == 3 or 5 (Pass 1 N=5): UINT32_MAX - 1 (0xFFFFFFFE)
 */
inline uint64_t max_input_size_for_params(const bulatlz::Params& p) noexcept {
    if (p.min_match_len == 4u) {
        return uint64_t{1} << 31;
    }
    return static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1u;
}

inline const char* input_size_limit_description(const bulatlz::Params& p) noexcept {
    return (p.min_match_len == 4u)
               ? "2 GiB one-shot limit for minMatch=4"
               : "4 GiB one-shot limit";
}

} // namespace cli
} // namespace blz
