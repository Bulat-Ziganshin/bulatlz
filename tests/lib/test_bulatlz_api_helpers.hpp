// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Shared C++11 test helpers for the strictly isolated public API test targets
// (test-bulatlz-api-contracts, test-bulatlz-api-roundtrip, test-bulatlz-api-multistep,
// test-bulatlz-api-safety).
// Must depend only on standard C++11 headers, public <bulatlz.h>/<bulatlz.hpp>,
// and optional external reference decoders (zlib / libzstd).

#ifndef BULATLZ_TEST_API_HELPERS_HPP
#define BULATLZ_TEST_API_HELPERS_HPP

#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <bulatlz.h>
#include <bulatlz.hpp>

#ifdef BULATLZ_HAS_ZLIB
#include <zlib.h>
#endif

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
#include <zstd.h>
#endif

namespace bulatlz_test {

struct StartGate {
    std::mutex              mtx;
    std::condition_variable cv;
    unsigned                waiting = 0u;
    bool                    go      = false;

    void wait_for_all(unsigned total) {
        std::unique_lock<std::mutex> lock(mtx);
        ++waiting;
        if (waiting == total) {
            go = true;
            cv.notify_all();
        } else {
            while (!go) {
                cv.wait(lock);
            }
        }
    }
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

inline std::vector<uint8_t> make_padded(const std::vector<uint8_t>& data, const bulatlz::Params& params) {
    const size_t         overrun = bulatlz::recommended_input_overrun(params);
    std::vector<uint8_t> buf(data.size() + overrun);
    if (!data.empty()) {
        std::memcpy(buf.data(), data.data(), data.size());
    }
    for (size_t i = data.size(); i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>(i * 37u);
    }
    return buf;
}

inline std::vector<uint8_t> make_text_like(size_t n, uint64_t seed) {
    static const char* kPhrases[] = {
        "the quick brown fox jumps over the lazy dog; ",
        "bulatlz optimal parser deflate avx2 pipeline ",
        "repeating pattern 1234567890 abcdefghijklmnopqrstuvwxyz ",
        "block boundary huffman feedback test payload\n"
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

#ifdef BULATLZ_HAS_ZLIB
inline void verify_inflate_with_dict(const uint8_t* compressed, size_t compressed_size,
                                     const uint8_t* dict, size_t dict_size,
                                     const std::vector<uint8_t>& expected) {
    z_stream zs{};
    int      ret = inflateInit2(&zs, -15);
    assert(ret == Z_OK);

    if (dict != nullptr && dict_size > 0u) {
        const size_t   max_dict = 32768u;
        const size_t   use_len  = (dict_size > max_dict) ? max_dict : dict_size;
        const uint8_t* tail     = dict + (dict_size - use_len);
        ret                     = inflateSetDictionary(&zs, tail, static_cast<uInt>(use_len));
        assert(ret == Z_OK);
    }

    std::vector<uint8_t> decoded(expected.size() + 64u);
    zs.next_in   = const_cast<Bytef*>(compressed);
    zs.avail_in  = static_cast<uInt>(compressed_size);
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

inline void verify_inflate(const uint8_t* compressed, size_t compressed_size,
                           const std::vector<uint8_t>& expected) {
    verify_inflate_with_dict(compressed, compressed_size, nullptr, 0u, expected);
}
#endif

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
inline void verify_zstd_decompress_ex(const uint8_t* compressed, size_t compressed_size,
                                      const uint8_t* prefix, size_t prefix_size,
                                      const std::vector<uint8_t>& expected,
                                      bool expect_known_fcs) {
    const unsigned long long fcs = ZSTD_getFrameContentSize(compressed, compressed_size);
    if (expect_known_fcs) {
        assert(fcs == expected.size());
    } else {
        assert(fcs == ZSTD_CONTENTSIZE_UNKNOWN);
    }

    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    assert(dctx != nullptr);

    // 1. One-shot ZSTD_decompressDCtx with referenced raw prefix
    {
        if (prefix != nullptr && prefix_size > 0u) {
            assert(!ZSTD_isError(ZSTD_DCtx_refPrefix(dctx, prefix, prefix_size)));
        }
        std::vector<uint8_t> decoded(expected.size() + 64u);
        const size_t dec_sz = ZSTD_decompressDCtx(dctx, decoded.data(), decoded.size(), compressed, compressed_size);
        assert(!ZSTD_isError(dec_sz));
        assert(dec_sz == expected.size());
        if (!expected.empty()) {
            assert(std::memcmp(decoded.data(), expected.data(), expected.size()) == 0);
        }
    }

    // 2. Streaming chunked ZSTD_decompressStream with referenced raw prefix
    {
        assert(!ZSTD_isError(ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only)));
        if (prefix != nullptr && prefix_size > 0u) {
            assert(!ZSTD_isError(ZSTD_DCtx_refPrefix(dctx, prefix, prefix_size)));
        }
        std::vector<uint8_t> streamed;
        streamed.reserve(expected.size());
        uint8_t out_chunk[19];
        size_t  in_pos   = 0u;
        size_t  last_ret = 1u;
        while (in_pos < compressed_size || last_ret != 0u) {
            const size_t  step = (compressed_size - in_pos > 17u) ? 17u : (compressed_size - in_pos);
            ZSTD_inBuffer ib   = {compressed + in_pos, step, 0u};
            do {
                ZSTD_outBuffer ob = {out_chunk, sizeof(out_chunk), 0u};
                last_ret          = ZSTD_decompressStream(dctx, &ob, &ib);
                assert(!ZSTD_isError(last_ret));
                if (ob.pos > 0u) {
                    streamed.insert(streamed.end(), out_chunk, out_chunk + ob.pos);
                }
            } while (ib.pos < ib.size || (last_ret != 0u && in_pos + step == compressed_size && ib.pos == ib.size));
            in_pos += step;
            if (in_pos == compressed_size && last_ret == 0u) {
                break;
            }
        }
        assert(last_ret == 0u);
        assert(streamed.size() == expected.size());
        if (!expected.empty()) {
            assert(std::memcmp(streamed.data(), expected.data(), expected.size()) == 0);
        }
    }

    ZSTD_freeDCtx(dctx);
}

inline void verify_zstd_decompress_with_prefix(const uint8_t* compressed, size_t compressed_size,
                                               const uint8_t* prefix, size_t prefix_size,
                                               const std::vector<uint8_t>& expected) {
    verify_zstd_decompress_ex(compressed, compressed_size, prefix, prefix_size, expected, true);
}

inline void verify_zstd_decompress(const uint8_t* compressed, size_t compressed_size,
                                   const std::vector<uint8_t>& expected) {
    const unsigned long long fcs = ZSTD_getFrameContentSize(compressed, compressed_size);
    assert(fcs == expected.size());
    std::vector<uint8_t> decoded(expected.size() + 64u);
    const size_t dec_sz = ZSTD_decompress(decoded.data(), decoded.size(), compressed, compressed_size);
    assert(!ZSTD_isError(dec_sz));
    assert(dec_sz == expected.size());
    if (!expected.empty()) {
        assert(std::memcmp(decoded.data(), expected.data(), expected.size()) == 0);
    }
}
#endif

} // namespace bulatlz_test

#endif // BULATLZ_TEST_API_HELPERS_HPP
