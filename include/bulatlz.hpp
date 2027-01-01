// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#ifndef BULATLZ_HPP
#define BULATLZ_HPP

#include <cstddef>
#include <cstdint>
#include <memory>

#include "bulatlz.h"

#if (defined(__cplusplus) && __cplusplus >= 201703L) || \
    (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L)
#  define BULATLZ_NODISCARD_        [[nodiscard]]
#  define BULATLZ_INLINE_CONSTEXPR_ inline constexpr
#else
#  define BULATLZ_NODISCARD_
#  define BULATLZ_INLINE_CONSTEXPR_ constexpr
#endif

namespace bulatlz {

using Codec       = bulatlz_codec;
using Pass        = bulatlz_pass;
using Isa         = bulatlz_isa;
using Status      = bulatlz_status;
using StreamFlags = bulatlz_stream_flags;
using EndOp       = bulatlz_end_op;
using Params      = bulatlz_params;
using CctxInfo    = bulatlz_cctx_info;
using Stats       = bulatlz_stats;
using Xxh64State  = bulatlz_xxh64;

BULATLZ_INLINE_CONSTEXPR_ std::uint64_t kContentSizeUnknown = BULATLZ_CONTENTSIZE_UNKNOWN;
BULATLZ_INLINE_CONSTEXPR_ std::uint32_t kStreamDefault      = BULATLZ_STREAM_DEFAULT;
BULATLZ_INLINE_CONSTEXPR_ std::uint32_t kStreamRawBlocks    = BULATLZ_STREAM_RAW_BLOCKS;
BULATLZ_INLINE_CONSTEXPR_ std::size_t   kZstdFrameHeaderMax = BULATLZ_ZSTD_FRAME_HEADER_MAX;
BULATLZ_INLINE_CONSTEXPR_ std::size_t   kZstdChecksumSize   = BULATLZ_ZSTD_CHECKSUM_SIZE;

inline std::uint32_t version_number() noexcept {
    return bulatlz_version_number();
}

inline const char* version_string() noexcept {
    return bulatlz_version_string();
}

inline int min_level() noexcept {
    return bulatlz_min_level();
}

inline int max_level() noexcept {
    return bulatlz_max_level();
}

inline int default_level() noexcept {
    return bulatlz_default_level();
}

inline Isa detect_isa() noexcept {
    return bulatlz_detect_isa();
}

inline Params default_params(Codec codec) noexcept {
    Params p{};
    static_cast<void>(bulatlz_params_init_default(&p, codec));
    return p;
}

BULATLZ_NODISCARD_ inline Status init_default_params(Params& params, Codec codec) noexcept {
    return bulatlz_params_init_default(&params, codec);
}

inline Params level_params(Codec         codec,
                           int           level    = BULATLZ_DEFAULT_LEVEL,
                           std::uint64_t src_size = BULATLZ_CONTENTSIZE_UNKNOWN) noexcept {
    Params p{};
    static_cast<void>(bulatlz_params_init_level(&p, codec, level, src_size));
    return p;
}

BULATLZ_NODISCARD_ inline Status init_level_params(Params&       params,
                                                   Codec         codec,
                                                   int           level    = BULATLZ_DEFAULT_LEVEL,
                                                   std::uint64_t src_size = BULATLZ_CONTENTSIZE_UNKNOWN) noexcept {
    return bulatlz_params_init_level(&params, codec, level, src_size);
}

inline const char* status_string(Status status) noexcept {
    return bulatlz_status_string(status);
}

inline std::size_t recommended_input_overrun(const Params& params) noexcept {
    return bulatlz_recommended_input_overrun(&params);
}

inline std::size_t compress_bound(const Params& params, std::size_t src_size) noexcept {
    return bulatlz_compress_bound(&params, src_size);
}

BULATLZ_NODISCARD_ inline Status zstd_write_frame_header(const Params& params,
                                                         std::uint64_t pledged_src_size,
                                                         void*         dst,
                                                         std::size_t   dst_cap,
                                                         std::size_t&  out_size) noexcept {
    return bulatlz_zstd_write_frame_header(&params, pledged_src_size, dst, dst_cap, &out_size);
}

/* Lightweight stack-allocatable incremental XXH64 hasher (seed 0) for MT Zstd checksums. */
class Xxh64 {
public:
    Xxh64() noexcept { reset(); }

    void reset() noexcept { bulatlz_xxh64_init(&state_); }

    void update(const void* src, std::size_t src_size) noexcept {
        bulatlz_xxh64_update(&state_, src, src_size);
    }

    std::uint64_t digest() const noexcept { return bulatlz_xxh64_digest(&state_); }

    std::uint32_t zstd_checksum() const noexcept { return static_cast<std::uint32_t>(digest()); }

    void write_zstd_checksum(std::uint8_t dst[BULATLZ_ZSTD_CHECKSUM_SIZE]) const noexcept {
        if (dst == nullptr) {
            return;
        }
        const std::uint32_t c = zstd_checksum();
        dst[0]                = static_cast<std::uint8_t>(c);
        dst[1]                = static_cast<std::uint8_t>(c >> 8);
        dst[2]                = static_cast<std::uint8_t>(c >> 16);
        dst[3]                = static_cast<std::uint8_t>(c >> 24);
    }

    Xxh64State*       raw() noexcept { return &state_; }
    const Xxh64State* raw() const noexcept { return &state_; }

private:
    Xxh64State state_;
};

/*
 * Thin RAII C++11 wrapper over the reusable C compression context `bulatlz_cctx`.
 * Non-copyable, movable, exception-free (all errors are reported via Status).
 */
class Compressor {
public:
    Compressor() noexcept
        : cctx_(bulatlz_cctx_create()) {}

    bool valid() const noexcept { return cctx_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    void reset() noexcept { bulatlz_cctx_reset(cctx_.get()); }

    BULATLZ_NODISCARD_ Status prepare(const Params& params, std::size_t max_src_size = 0u) noexcept {
        if (!cctx_) {
            return BULATLZ_ERR_NOMEM;
        }
        return bulatlz_cctx_prepare(cctx_.get(), &params, max_src_size);
    }

    BULATLZ_NODISCARD_ Status get_info(CctxInfo& out_info) const noexcept {
        if (!cctx_) {
            out_info = CctxInfo{};
            return BULATLZ_ERR_NOMEM;
        }
        return bulatlz_cctx_get_info(cctx_.get(), &out_info);
    }

    BULATLZ_NODISCARD_ Status compress(const Params& params,
                                       const void*   src,
                                       std::size_t   src_size,
                                       std::size_t   src_overrun,
                                       void*         dst,
                                       std::size_t   dst_cap,
                                       std::size_t&  out_size,
                                       Stats*        out_stats = nullptr) noexcept {
        if (!cctx_) {
            out_size = 0u;
            if (out_stats != nullptr) {
                *out_stats = Stats{};
            }
            return BULATLZ_ERR_NOMEM;
        }
        return bulatlz_compress(cctx_.get(), &params, src, src_size, src_overrun, dst, dst_cap, &out_size, out_stats);
    }

    BULATLZ_NODISCARD_ Status compress(const Params& params,
                                       const void*   src,
                                       std::size_t   src_size,
                                       void*         dst,
                                       std::size_t   dst_cap,
                                       std::size_t&  out_size,
                                       Stats*        out_stats = nullptr) noexcept {
        return compress(params, src, src_size, 0u, dst, dst_cap, out_size, out_stats);
    }

    BULATLZ_NODISCARD_ Status compress_begin(const Params& params,
                                             std::uint64_t pledged_src_size = BULATLZ_CONTENTSIZE_UNKNOWN,
                                             std::uint32_t flags            = BULATLZ_STREAM_DEFAULT) noexcept {
        if (!cctx_) {
            return BULATLZ_ERR_NOMEM;
        }
        return bulatlz_compress_begin(cctx_.get(), &params, pledged_src_size, flags);
    }

    BULATLZ_NODISCARD_ Status compress_chunk(const void*  buf,
                                             std::size_t  prefix_size,
                                             std::size_t  src_size,
                                             std::size_t  src_overrun,
                                             void*        dst,
                                             std::size_t  dst_cap,
                                             std::size_t& out_size,
                                             EndOp        end_op    = BULATLZ_END_CONTINUE,
                                             Stats*       out_stats = nullptr) noexcept {
        if (!cctx_) {
            out_size = 0u;
            if (out_stats != nullptr) {
                *out_stats = Stats{};
            }
            return BULATLZ_ERR_NOMEM;
        }
        return bulatlz_compress_chunk(cctx_.get(), buf, prefix_size, src_size, src_overrun,
                                      dst, dst_cap, &out_size, end_op, out_stats);
    }

    BULATLZ_NODISCARD_ Status compress_chunk(const void*  buf,
                                             std::size_t  prefix_size,
                                             std::size_t  src_size,
                                             void*        dst,
                                             std::size_t  dst_cap,
                                             std::size_t& out_size,
                                             EndOp        end_op    = BULATLZ_END_CONTINUE,
                                             Stats*       out_stats = nullptr) noexcept {
        return compress_chunk(buf, prefix_size, src_size, 0u, dst, dst_cap, out_size, end_op, out_stats);
    }

    const char* error_message() const noexcept {
        if (!cctx_) {
            return bulatlz_status_string(BULATLZ_ERR_NOMEM);
        }
        return bulatlz_cctx_error_message(cctx_.get());
    }

    bulatlz_cctx*       raw() noexcept { return cctx_.get(); }
    const bulatlz_cctx* raw() const noexcept { return cctx_.get(); }

private:
    struct CctxDeleter {
        void operator()(bulatlz_cctx* p) const noexcept {
            bulatlz_cctx_destroy(p);
        }
    };

    std::unique_ptr<bulatlz_cctx, CctxDeleter> cctx_;
};

} // namespace bulatlz

#undef BULATLZ_NODISCARD_
#undef BULATLZ_INLINE_CONSTEXPR_

#endif // BULATLZ_HPP
