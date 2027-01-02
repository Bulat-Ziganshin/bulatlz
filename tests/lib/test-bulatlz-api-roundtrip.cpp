// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Public C++11 API round-trip, context reuse, level preset, and checksum tests (strictly isolated to include/).
// Test index:
//   - test_deflate_roundtrip_and_matrix        : empty, M=32/64 boundary sizes, block=1/16, RLE/random, N*W*M*K matrix
//   - test_zstd_roundtrip_and_matrix           : empty (9 B frame), short sizes, dict<block, RLE/random, N*W*M*K parity,
//                                                stretch-4096 boundaries, Variant B crossing matches, lit-continuation, 12,552-match early flush,
//                                                and long matches (>34 up to 131072, tiny/boundary blocks 34..4097, M=32/64 parity, -m34 path)
//   - test_zstd_content_checksum               : XXH64 checksum frame layout, corruption detection, tight dst_cap
//   - test_zero_init_defaults_and_level_roundtrip: zero-init resolution, 512 B/16 B empty-level tables, levels 8..15 & ht3 downsizing round-trip
//   - test_cctx_reuse_and_error_recovery       : DEFLATE & Zstd reuse, mid-stream/tail DST_TOO_SMALL recovery,
//                                                cross-codec workspace reuse (incl. DEFLATE->Zstd->DEFLATE 4K/128K), incremental hashtable & ht3 lifecycle
//   - test_overrun_parity_and_short_matches    : bit-exact parity across src_overrun 0..128/SIZE_MAX and padding fills,
//                                                C++ no-overrun overloads, short-buffer (7..64 B) match finding,
//                                                Zstd & DEFLATE N=3 inline 3/4-byte short-match (incl. ht3_bits 1/10/18 tail parity) vs N=4/5, dict=1

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "test_bulatlz_api_helpers.hpp"

namespace {

using namespace bulatlz_test;

#ifdef BULATLZ_HAS_ASM
void test_deflate_roundtrip_and_matrix() {
    bulatlz::Compressor cctx;
    assert(cctx.valid());

    // 1. Empty input (src == nullptr, src_overrun == 0 allowed)
    {
        const bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        std::vector<uint8_t>  dst(bulatlz::compress_bound(p, 0u));
        size_t                out_size = 0u;
        bulatlz::Stats        stats{};
        assert(cctx.compress(p, nullptr, 0u, 0u, dst.data(), dst.size(), out_size, &stats) == BULATLZ_OK);
        assert(out_size == 2u);
        assert(stats.compressed_size == 2u);
        assert(stats.blocks == 1u);
        assert(stats.positions == 0u);
#ifdef BULATLZ_HAS_ZLIB
        verify_inflate(dst.data(), out_size, {});
#endif
    }

    // 2. Short inputs around M = 32 / 64 boundaries
    const std::vector<size_t> short_sizes = {1u, 3u, 15u, 31u, 32u, 33u, 63u, 64u, 65u, 257u};
    for (size_t sz : short_sizes) {
        std::vector<uint8_t> payload = make_text_like(sz, 100u + sz);
        for (uint32_t M : {32u, 64u}) {
            bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
            p.fast_match_len  = M;
            auto                 padded = make_padded(payload, p);
            std::vector<uint8_t> dst(bulatlz::compress_bound(p, sz));
            size_t               out_size = 0u;
            assert(cctx.compress(p, padded.data(), sz, padded.size() - sz, dst.data(), dst.size(), out_size)
                   == BULATLZ_OK);
            assert(out_size > 0u);
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dst.data(), out_size, payload);
#endif
        }
    }

    // 3. Extreme block_size = 1 and block_size = 16
    {
        std::vector<uint8_t> payload = make_text_like(128u, 777u);
        for (uint32_t blk : {1u, 16u}) {
            bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
            p.block_size      = blk;
            auto                 padded = make_padded(payload, p);
            std::vector<uint8_t> dst(bulatlz::compress_bound(p, payload.size()));
            size_t               out_size = 0u;
            bulatlz::Stats       stats{};
            assert(cctx.compress(p, padded.data(), payload.size(), padded.size() - payload.size(),
                                 dst.data(), dst.size(), out_size, &stats)
                   == BULATLZ_OK);
            assert(stats.blocks == (payload.size() + blk - 1u) / blk);
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dst.data(), out_size, payload);
#endif
        }
    }

    // 4. Repetitive ('A' * 4096) and incompressible random (Stored block fallback)
    {
        std::vector<uint8_t> aaa(4096u, static_cast<uint8_t>('A'));
        std::vector<uint8_t> rnd = make_random(40000u, 42u);
        bulatlz::Params      p   = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        p.block_size             = 16384u;

        for (const auto& payload : {aaa, rnd}) {
            auto                 padded = make_padded(payload, p);
            std::vector<uint8_t> dst(bulatlz::compress_bound(p, payload.size()));
            size_t               out_size = 0u;
            assert(cctx.compress(p, padded.data(), payload.size(), padded.size() - payload.size(),
                                 dst.data(), dst.size(), out_size)
                   == BULATLZ_OK);
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dst.data(), out_size, payload);
#endif
        }
    }

    // 5. Parameter matrix: N in {3, 4, 5}, W in {8, 16, 32}, M in {32, 64}, K in {0(auto), 2, 3, 4, 5} (all K bit-identical)
    {
        std::vector<uint8_t> payload = make_text_like(96u * 1024u, 2026u);
        for (uint32_t N : {3u, 4u, 5u}) {
            for (uint32_t W : {8u, 16u, 32u}) {
                for (uint32_t M : {32u, 64u}) {
                    std::vector<uint8_t> ref_stream;
                    for (uint32_t K : {0u, 2u, 3u, 4u, 5u}) {
                        bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
                        p.min_match_len   = N;
                        p.chain_len       = W;
                        p.fast_match_len  = M;
                        p.parser_k        = K;
                        p.block_size      = 32768u;
                        auto                 padded = make_padded(payload, p);
                        std::vector<uint8_t> dst(bulatlz::compress_bound(p, payload.size()));
                        size_t               out_size = 0u;
                        assert(cctx.compress(p, padded.data(), payload.size(), padded.size() - payload.size(),
                                             dst.data(), dst.size(), out_size)
                               == BULATLZ_OK);
                        if (K == 0u) {
                            ref_stream.assign(dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_size));
                        } else {
                            assert(out_size == ref_stream.size() &&
                                   std::memcmp(dst.data(), ref_stream.data(), out_size) == 0);
                        }
#ifdef BULATLZ_HAS_ZLIB
                        verify_inflate(dst.data(), out_size, payload);
#endif
                    }
                }
            }
        }
    }
}

void test_zstd_roundtrip_and_matrix() {
    bulatlz::Compressor cctx;
    assert(cctx.valid());

    // 1. Empty input (src == nullptr, src_overrun == 0) -> valid 9-byte RFC 8878 empty frame
    {
        bulatlz::Params      zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        std::vector<uint8_t> dst(bulatlz::compress_bound(zp, 0u));
        size_t               out_size = 0u;
        bulatlz::Stats       stats{};
        assert(cctx.compress(zp, nullptr, 0u, 0u, dst.data(), dst.size(), out_size, &stats) == BULATLZ_OK);
        assert(out_size == 9u);
        assert(stats.compressed_size == 9u);
        assert(stats.blocks == 1u);
        assert(stats.positions == 0u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_decompress(dst.data(), out_size, {});
#endif
    }

    // 2. Short inputs around M = 32 / 64 boundaries
    const std::vector<size_t> short_sizes = {1u, 3u, 15u, 31u, 32u, 33u, 63u, 64u, 65u, 257u};
    for (size_t sz : short_sizes) {
        std::vector<uint8_t> payload = make_text_like(sz, 300u + sz);
        for (uint32_t M : {32u, 64u}) {
            bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            zp.fast_match_len  = M;
            auto                 padded = make_padded(payload, zp);
            std::vector<uint8_t> dst(bulatlz::compress_bound(zp, sz));
            size_t               out_size = 0u;
            assert(cctx.compress(zp, padded.data(), sz, padded.size() - sz, dst.data(), dst.size(), out_size)
                   == BULATLZ_OK);
            assert(out_size > 0u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst.data(), out_size, payload);
#endif
        }
    }

    // 3. Extreme block_size = 1, 16, and dict_size < block_size (RFC 8878 windowLog edge case)
    {
        std::vector<uint8_t> payload = make_text_like(128u, 888u);
        for (uint32_t blk : {1u, 16u}) {
            bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            zp.block_size      = blk;
            auto                 padded = make_padded(payload, zp);
            std::vector<uint8_t> dst(bulatlz::compress_bound(zp, payload.size()));
            size_t               out_size = 0u;
            bulatlz::Stats       stats{};
            assert(cctx.compress(zp, padded.data(), payload.size(), padded.size() - payload.size(),
                                 dst.data(), dst.size(), out_size, &stats)
                   == BULATLZ_OK);
            assert(stats.blocks == (payload.size() + blk - 1u) / blk);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst.data(), out_size, payload);
#endif
        }

        std::vector<uint8_t> big = make_text_like(100000u, 889u);
        bulatlz::Params      zp  = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        zp.dict_size             = 512u;
        zp.block_size            = 131072u;
        auto                 padded = make_padded(big, zp);
        std::vector<uint8_t> dst(bulatlz::compress_bound(zp, big.size()));
        size_t               out_size = 0u;
        assert(cctx.compress(zp, padded.data(), big.size(), padded.size() - big.size(),
                             dst.data(), dst.size(), out_size)
               == BULATLZ_OK);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_decompress(dst.data(), out_size, big);
#endif
    }

    // 4. Repetitive RLE ('A'*4096, multi-block 'A'*200000) and incompressible random (Raw fallback)
    {
        std::vector<uint8_t> aaa4k(4096u, static_cast<uint8_t>('A'));
        std::vector<uint8_t> aaa200k(200000u, static_cast<uint8_t>('A'));
        std::vector<uint8_t> rnd = make_random(40000u, 43u);
        bulatlz::Params      zp  = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        zp.block_size            = 16384u;

        for (const auto& payload : {aaa4k, aaa200k, rnd}) {
            auto                 padded = make_padded(payload, zp);
            std::vector<uint8_t> dst(bulatlz::compress_bound(zp, payload.size()));
            size_t               out_size = 0u;
            assert(cctx.compress(zp, padded.data(), payload.size(), padded.size() - payload.size(),
                                 dst.data(), dst.size(), out_size)
                   == BULATLZ_OK);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst.data(), out_size, payload);
#endif
        }
    }

    // 5. Parameter matrix: N in {3, 4, 5}, W in {8, 16, 32}, M in {32, 64}, K in {0(auto), 2, 3, 4, 5} (all K bit-identical)
    {
        std::vector<uint8_t> payload = make_text_like(96u * 1024u, 2027u);
        for (uint32_t N : {3u, 4u, 5u}) {
            for (uint32_t W : {8u, 16u, 32u}) {
                for (uint32_t M : {32u, 64u}) {
                    std::vector<uint8_t> ref_frame;
                    for (uint32_t K : {0u, 2u, 3u, 4u, 5u}) {
                        bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                        zp.dict_size       = 65536u;
                        zp.min_match_len   = N;
                        zp.chain_len       = W;
                        zp.fast_match_len  = M;
                        zp.parser_k        = K;
                        zp.block_size      = 32768u;
                        auto                 padded = make_padded(payload, zp);
                        std::vector<uint8_t> dst(bulatlz::compress_bound(zp, payload.size()));
                        size_t               out_size = 0u;
                        assert(cctx.compress(zp, padded.data(), payload.size(), padded.size() - payload.size(),
                                             dst.data(), dst.size(), out_size)
                               == BULATLZ_OK);
                        if (K == 0u) {
                            ref_frame.assign(dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_size));
                        } else {
                            assert(out_size == ref_frame.size() &&
                                   std::memcmp(dst.data(), ref_frame.data(), out_size) == 0);
                        }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                        verify_zstd_decompress(dst.data(), out_size, payload);
#endif
                    }
                }
            }
        }
    }

    // 6. Zstd stretch-4096 boundaries, Variant B crossing matches (q>end, q==next_block_end, q>limit),
    //    multi-stretch literal continuation (best_flags[0]=0x80), and 12,552-match early flush
    {
        // 6a. Stretch/block boundary sizes across N in {3, 4, 5} & block_size in {1, 4096, 4097, 131072}
        const std::vector<uint8_t> text200k = make_text_like(200000u, 0x8201ULL);
        for (size_t sz : {4095u, 4096u, 4097u, 4100u, 4130u, 8192u, 8193u, 16384u, 131072u, 200000u}) {
            const std::vector<uint8_t> sub(text200k.begin(), text200k.begin() + static_cast<ptrdiff_t>(sz));
            for (uint32_t N : {3u, 4u, 5u}) {
                if (sz >= 131072u && N == 4u) {
                    continue;
                }
                const uint32_t blks[3] = {4096u, 4097u, 131072u};
                const size_t   nblks   = (sz <= 16384u || sz == 200000u) ? 3u : 1u;
                for (size_t bi = 0u; bi < nblks; ++bi) {
                    bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                    zp.min_match_len   = N;
                    zp.block_size      = (nblks == 1u) ? 131072u : blks[bi];
                    zp.hash_bits       = 10u;
                    std::vector<uint8_t> dst(bulatlz::compress_bound(zp, sz));
                    size_t               osz = 0u;
                    bulatlz::Stats       st{};
                    assert(cctx.compress(zp, sub.data(), sz, dst.data(), dst.size(), osz, &st) == BULATLZ_OK);
                    assert(st.blocks == (sz + zp.block_size - 1u) / zp.block_size);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(dst.data(), osz, sub);
#endif
                }
            }
        }
        // block_size == 1 crossing 4096 bytes
        {
            const std::vector<uint8_t> sub(text200k.begin(), text200k.begin() + 4100);
            bulatlz::Params            zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            zp.block_size                 = 1u;
            zp.hash_bits                  = 8u;
            std::vector<uint8_t> dst(bulatlz::compress_bound(zp, sub.size()));
            size_t               osz = 0u;
            bulatlz::Stats       st{};
            assert(cctx.compress(zp, sub.data(), sub.size(), dst.data(), dst.size(), osz, &st) == BULATLZ_OK);
            assert(st.blocks == sub.size());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst.data(), osz, sub);
#endif
        }

        // 6b. Variant B crossing match at pos 4090..4122 (q>4096, q==next_block_end=4100, q>runner.limit)
        //     plus skip_insert & ht3 warmup catch-up verification inside skipped [4096..4122)
        {
            std::vector<uint8_t> base = make_random(8200u, 0x8202ULL);
            static const uint8_t kCross[32] = {
                'Z','S','T','D','_','C','R','O','S','S','_','M','A','T','C','H',
                0xD1u, 0xD2u, 0xD3u, 0xD4u, 'S','K','I','P','I','N','S','_','0','1','2','3'
            };
            // Place original at 16 (expires under dict_size=4096 by pos 4128) and crossing copy at 4090..4122
            std::memcpy(base.data() + 16u, kCross, 32u);
            std::memcpy(base.data() + 4090u, kCross, 32u);
            // 4-byte repeat of kCross[16..20) (at 4106 inside skipped [4096..4122)) placed at 4130 -> ht3 catch-up!
            std::memcpy(base.data() + 4130u, kCross + 16u, 4u);
            // 8-byte repeat of kCross[20..28) (at 4110 inside skipped [4096..4122)) placed at 4144 -> skip_insert!
            std::memcpy(base.data() + 4144u, kCross + 20u, 8u);

            const struct { size_t len; uint32_t blk; } cases[3] = {
                {8200u, 131072u}, // q = 4122 > 4096 inside single block
                {8200u, 4100u},   // q == next_block_end (4100)
                {4104u, 131072u}, // q = 4104 > runner.limit (4100 for N=5)
            };
            for (size_t ci = 0u; ci < 3u; ++ci) {
                const std::vector<uint8_t> pay(base.begin(), base.begin() + static_cast<ptrdiff_t>(cases[ci].len));
                for (uint32_t N : {3u, 4u, 5u}) {
                    bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                    zp.min_match_len   = N;
                    zp.dict_size       = 4096u;
                    zp.block_size      = cases[ci].blk;
                    zp.hash_bits       = 10u;
                    auto                 padded = make_padded(pay, zp);
                    const size_t         bound  = bulatlz::compress_bound(zp, pay.size());
                    std::vector<uint8_t> d0(bound), d128(bound);
                    size_t               s0 = 0u, s128 = 0u;
                    bulatlz::Stats       st0{};
                    assert(cctx.compress(zp, pay.data(), pay.size(), d0.data(), d0.size(), s0, &st0) == BULATLZ_OK);
                    assert(cctx.compress(zp, padded.data(), pay.size(), padded.size() - pay.size(),
                                         d128.data(), d128.size(), s128) == BULATLZ_OK);
                    assert(s0 == s128 && std::memcmp(d0.data(), d128.data(), s0) == 0);
                    if (ci == 0u) {
                        // Crossing match + post-crossing 8B skip_insert match (plus 4B ht3 match for N=3)
                        assert(st0.match_tokens >= ((N == 3u) ? 3u : 2u));
                    }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(d0.data(), s0, pay);
#endif
                }
            }
        }

        // 6c. Multi-stretch literal continuation (>8192 B incompressible) + match at relative pos 0 & pos 17
        {
            std::vector<uint8_t> pay = make_random(12288u + 32u + 8192u + 17u + 32u + 8192u, 0x8203ULL);
            // Match immediately at offset 12288 (relative pos 0 of stretch 3 after 3 all-literal stretches!)
            std::memcpy(pay.data() + 12288u, pay.data() + 64u, 32u);
            // Match at relative pos 17 after 2 more all-literal stretches
            std::memcpy(pay.data() + 12288u + 32u + 8192u + 17u, pay.data() + 128u, 32u);
            for (uint32_t N : {3u, 4u, 5u}) {
                bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                zp.min_match_len   = N;
                zp.dict_size       = 65536u;
                zp.block_size      = 131072u;
                zp.hash_bits       = 12u;
                std::vector<uint8_t> dst(bulatlz::compress_bound(zp, pay.size()));
                size_t               osz = 0u;
                bulatlz::Stats       st{};
                assert(cctx.compress(zp, pay.data(), pay.size(), dst.data(), dst.size(), osz, &st) == BULATLZ_OK);
                assert(st.blocks == 1u && st.match_tokens >= 2u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(dst.data(), osz, pay);
#endif
            }
        }

        // 6d. Pathological match-dense staircase triggering BULATLZ_STRETCH_MATCH_FLUSH_LIMIT (12,552 matches)
        {
            // 6 distinct 256 B motifs; for each, emit 31 decreasing prefixes L=256,248,...,16 so querying
            // each full 256 B motif yields ~4000 Pareto matches (~24,000 matches inside 1,536 positions!).
            std::vector<std::vector<uint8_t> > motifs(6u);
            std::vector<uint8_t>               dense;
            dense.reserve(28000u);
            for (size_t b = 0u; b < 6u; ++b) {
                motifs[b] = make_random(256u, 0x8210ULL + b);
                for (size_t L = 256u; L >= 16u; L -= 8u) {
                    dense.insert(dense.end(), motifs[b].begin(), motifs[b].begin() + static_cast<ptrdiff_t>(L));
                    const uint8_t sep = (L < 256u) ? static_cast<uint8_t>(motifs[b][L] ^ 0xFFu)
                                                   : static_cast<uint8_t>(0xA5u ^ b);
                    dense.push_back(sep);
                }
            }
            const size_t pref_len = dense.size();
            for (size_t b = 0u; b < 6u; ++b) {
                dense.insert(dense.end(), motifs[b].begin(), motifs[b].end());
            }
            const size_t query_len = dense.size() - pref_len;
            assert(pref_len < 65536u && query_len == 1536u);
            const std::vector<uint8_t> query(dense.begin() + static_cast<ptrdiff_t>(pref_len), dense.end());

            for (uint32_t N : {3u, 5u}) {
                bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                zp.min_match_len   = N;
                zp.chain_len       = 32u;
                zp.fast_match_len  = 64u;
                zp.max_match_len   = 256u;
                zp.dict_size       = 65536u;
                zp.block_size      = 131072u;
                zp.hash_bits       = 15u;

                // Single-shot over full buffer
                auto                 padded = make_padded(dense, zp);
                std::vector<uint8_t> sdst(bulatlz::compress_bound(zp, dense.size()));
                size_t               sosz = 0u;
                assert(cctx.compress(zp, padded.data(), dense.size(), padded.size() - dense.size(),
                                     sdst.data(), sdst.size(), sosz) == BULATLZ_OK);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(sdst.data(), sosz, dense);
#endif

                // Prefix-warmed 1,536-byte chunk (< 4096 pos): stats.matches > 14000 proves early flush > 12,552!
                std::vector<uint8_t> cdst0(bulatlz::compress_bound(zp, query_len));
                std::vector<uint8_t> cdst128(cdst0.size());
                size_t               cosz0 = 0u, cosz128 = 0u;
                bulatlz::Stats       cst0{}, cst128{}, cst_p3{};
                assert(cctx.compress_begin(zp, query_len, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(cctx.compress_chunk(dense.data(), pref_len, query_len,
                                           cdst0.data(), cdst0.size(), cosz0, BULATLZ_END_FINISH, &cst0) == BULATLZ_OK);
                assert(cst0.matches > 14000u && cst0.blocks == 1u);
                assert(cctx.compress_begin(zp, query_len, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(cctx.compress_chunk(padded.data(), pref_len, query_len, padded.size() - dense.size(),
                                           cdst128.data(), cdst128.size(), cosz128, BULATLZ_END_FINISH, &cst128)
                       == BULATLZ_OK);
                assert(cosz0 == cosz128 && std::memcmp(cdst0.data(), cdst128.data(), cosz0) == 0);
                assert(cst0.matches == cst128.matches && cst0.estimated_cost == cst128.estimated_cost);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress_with_prefix(cdst0.data(), cosz0, dense.data(), pref_len, query);
#endif

                // Diagnostic Pass 3 on the same dense flush window must match Pass 4 cost & match count
                bulatlz::Params zp3 = zp;
                zp3.pass            = BULATLZ_PASS_PARSE;
                assert(cctx.compress_begin(zp3, query_len, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(bulatlz_compress_chunk(cctx.raw(), dense.data(), pref_len, query_len, 0u,
                                              nullptr, 0u, nullptr, BULATLZ_END_FINISH, &cst_p3) == BULATLZ_OK);
                assert(cst_p3.matches == cst0.matches && cst_p3.estimated_cost == cst0.estimated_cost);
            }
        }

        // 6e. Zstd long matches (> 34 bytes, up to 131072): crossing batch / 4096 stretch / 128 KiB block boundaries,
        //     tiny & boundary block sizes (34/35/36/64/4096/4097), N=3/4/5, M=32/64 parity, Pass 3/4 parity, and -m34 path
        {
            // Build a 180 KiB payload with:
            //   - 500 B repeat crossing batch boundary + 4 B ht3 tail repeat right after
            //   - 5,000 B repeat crossing 4096 stretch boundary (starts at 4090 -> ends at 9090 > 4096)
            //   - 65,536 B repeat crossing the 128 KiB block boundary (starts at 100,000 -> crosses 131,072)
            std::vector<uint8_t> pay = make_random(180000u, 0x8301ULL);
            std::memcpy(pay.data() + 3000u, pay.data() + 200u, 500u);
            std::memcpy(pay.data() + 3504u, pay.data() + 3470u, 4u); // 4 B inside trailing 64 B of [3000..3500)
            std::memcpy(pay.data() + 4090u, pay.data() + 10000u, 5000u);
            // Reverse copy order so match at 10000..15000 references 4090..9090 AND place a 5000 B repeat at 12280..17280 (crossing stretch 3!)
            std::memcpy(pay.data() + 12280u, pay.data() + 4090u, 5000u);
            std::memcpy(pay.data() + 100000u, pay.data() + 20000u, 65536u);

            for (uint32_t N : {3u, 4u, 5u}) {
                size_t   sz_m34 = 0u, sz_m256 = 0u, sz_m128k = 0u;
                uint64_t tok_m34 = 0u, tok_m256 = 0u, tok_m128k = 0u;
                for (uint32_t max_l : {34u, 35u, 256u, 4096u, 65536u, 131072u, UINT32_MAX}) {
                    std::vector<uint8_t> ref_m32;
                    for (uint32_t M : {32u, 64u}) {
                        if (M == 64u && max_l != 256u && max_l != 4096u && max_l != 131072u) {
                            continue;
                        }
                        bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                        zp.min_match_len   = N;
                        zp.fast_match_len  = M;
                        zp.max_match_len   = max_l;
                        zp.dict_size       = 131072u;
                        zp.block_size      = 131072u;
                        zp.hash_bits       = 12u;
                        auto                 padded = make_padded(pay, zp);
                        const size_t         bound  = bulatlz::compress_bound(zp, pay.size());
                        std::vector<uint8_t> d0(bound), d128(bound);
                        size_t               s0 = 0u, s128 = 0u;
                        bulatlz::Stats       st0{}, st128{}, st_p3{};
                        assert(cctx.compress(zp, pay.data(), pay.size(), d0.data(), d0.size(), s0, &st0) == BULATLZ_OK);
                        assert(cctx.compress(zp, padded.data(), pay.size(), padded.size() - pay.size(),
                                             d128.data(), d128.size(), s128, &st128) == BULATLZ_OK);
                        assert(s0 == s128 && std::memcmp(d0.data(), d128.data(), s0) == 0);
                        assert(st0.estimated_cost == st128.estimated_cost
                               && st0.match_tokens == st128.match_tokens && st0.literals == st128.literals);
                        if (max_l == 34u) {
                            assert(st0.candidates == st128.candidates && st0.matches == st128.matches);
                        }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                        verify_zstd_decompress(d0.data(), s0, pay);
#endif
                        if (M == 32u) {
                            ref_m32.assign(d0.begin(), d0.begin() + static_cast<ptrdiff_t>(s0));
                            // Pass 3 vs Pass 4 exact cost/match parity on single-block slice (no inter-block adaptive update)
                            // and Pass 3 overrun parity on the full multi-block payload.
                            if (max_l == 256u || max_l == 131072u) {
                                bulatlz::Params zp3 = zp;
                                zp3.pass            = BULATLZ_PASS_PARSE;
                                size_t         dummy = 0u;
                                bulatlz::Stats st_p3_ov{};
                                assert(cctx.compress(zp3, pay.data(), pay.size(), nullptr, 0u, dummy, &st_p3)
                                       == BULATLZ_OK);
                                assert(cctx.compress(zp3, padded.data(), pay.size(), padded.size() - pay.size(),
                                                     nullptr, 0u, dummy, &st_p3_ov)
                                       == BULATLZ_OK);
                                assert(st_p3.estimated_cost == st_p3_ov.estimated_cost);

                                const size_t   sb_len = 131072u;
                                size_t         sb_sz  = 0u;
                                bulatlz::Stats sb_p4{}, sb_p3{};
                                assert(cctx.compress(zp, pay.data(), sb_len, d0.data(), d0.size(), sb_sz, &sb_p4)
                                       == BULATLZ_OK);
                                assert(cctx.compress(zp3, pay.data(), sb_len, nullptr, 0u, dummy, &sb_p3)
                                       == BULATLZ_OK);
                                assert(sb_p3.estimated_cost == sb_p4.estimated_cost
                                       && sb_p3.matches == sb_p4.matches && sb_p3.candidates == sb_p4.candidates);
                            }
                            if (max_l == 34u) { sz_m34 = s0; tok_m34 = st0.match_tokens; }
                            if (max_l == 256u) { sz_m256 = s0; tok_m256 = st0.match_tokens; }
                            if (max_l == 131072u) { sz_m128k = s0; tok_m128k = st0.match_tokens; }
                        } else {
                            // M=32 and M=64 must produce bit-identical Zstd frames even with long matches!
                            assert(s0 == ref_m32.size() && std::memcmp(d0.data(), ref_m32.data(), s0) == 0);
                        }
                    }
                }
                assert(sz_m256 < sz_m34 && tok_m256 < tok_m34);
                assert(sz_m128k < sz_m256 && tok_m128k < tok_m256);
            }

            // Tiny & boundary block sizes (34, 35, 36, 64, 4096, 4097) on long-repeat payloads (non-final tail clamp!)
            std::vector<uint8_t> aaa5k(5000u, static_cast<uint8_t>('A'));
            std::vector<uint8_t> pat5k = make_text_like(5000u, 0x8302ULL);
            for (const std::vector<uint8_t>* ppay : {&aaa5k, &pat5k}) {
                for (uint32_t blk : {34u, 35u, 36u, 64u, 4096u, 4097u}) {
                    for (uint32_t N : {3u, 4u, 5u}) {
                        bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                        zp.min_match_len   = N;
                        zp.max_match_len   = 131072u;
                        zp.block_size      = blk;
                        zp.hash_bits       = 9u;
                        std::vector<uint8_t> dst(bulatlz::compress_bound(zp, ppay->size()));
                        size_t               osz = 0u;
                        bulatlz::Stats       st{};
                        assert(cctx.compress(zp, ppay->data(), ppay->size(), dst.data(), dst.size(), osz, &st)
                               == BULATLZ_OK);
                        assert(st.blocks == (ppay->size() + blk - 1u) / blk);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                        verify_zstd_decompress(dst.data(), osz, *ppay);
#endif
                    }
                }
            }
        }
    }
}

void test_zstd_content_checksum() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // Round-trip & bit-flip corruption detection across empty, tiny (3 B), and multi-block (200 KiB)
    const std::vector<std::vector<uint8_t> > inputs = {
        {},
        {'A', 'B', 'C'},
        make_text_like(200000u, 31415u),
    };

    for (const std::vector<uint8_t>& payload : inputs) {
        bulatlz::Params p_no = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 8, payload.size());
        p_no.block_size      = 65536u;
        assert(p_no.content_checksum == 0u);

        bulatlz::Params p_cs  = p_no;
        p_cs.content_checksum = 1u;

        const size_t         ov = bulatlz::recommended_input_overrun(p_no);
        std::vector<uint8_t> src(payload.size() + ov, 0u);
        if (!payload.empty()) {
            std::memcpy(src.data(), payload.data(), payload.size());
        }
        const void*  src_ptr = payload.empty() ? nullptr : static_cast<const void*>(src.data());
        const size_t src_ov  = payload.empty() ? 0u : ov;

        const size_t         bound = bulatlz::compress_bound(p_cs, payload.size());
        std::vector<uint8_t> dst_no(bound);
        std::vector<uint8_t> dst_cs(bound);
        size_t               sz_no = 0u, sz_cs = 0u;

        assert(comp.compress(p_no, src_ptr, payload.size(), src_ov, dst_no.data(), dst_no.size(), sz_no)
               == BULATLZ_OK);
        assert(comp.compress(p_cs, src_ptr, payload.size(), src_ov, dst_cs.data(), dst_cs.size(), sz_cs)
               == BULATLZ_OK);

        assert(sz_cs == sz_no + 4u);
        assert(((dst_no[4] >> 2) & 1u) == 0u);
        assert(((dst_cs[4] >> 2) & 1u) == 1u);
        assert(std::memcmp(dst_no.data() + 5u, dst_cs.data() + 5u, sz_no - 5u) == 0);

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_decompress(dst_no.data(), sz_no, payload);
        verify_zstd_decompress(dst_cs.data(), sz_cs, payload);

        // Flip a bit in the trailing XXH64 checksum and verify libzstd detects corruption
        dst_cs[sz_cs - 1u] ^= 0x01u;
        std::vector<uint8_t> bad_dec(payload.size() + 64u);
        assert(ZSTD_isError(ZSTD_decompress(bad_dec.data(), bad_dec.size(), dst_cs.data(), sz_cs)));
#endif

        // Exact tight dst_cap = sz_cs - 1 must fail cleanly and leave context reusable
        size_t tight_out = 99u;
        assert(comp.compress(p_cs, src_ptr, payload.size(), src_ov, dst_cs.data(), sz_cs - 1u, tight_out)
               == BULATLZ_ERR_DST_TOO_SMALL);
        assert(tight_out == 0u);
    }
}

void test_zero_init_defaults_and_level_roundtrip() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // 1. Zero-initialized params resolve to N=3 (Pass 1 N=5, D=64/32, ht3=128 KiB) for Zstd
    //    and N=3 (Pass 1 N=4, D=2, ht3=64 KiB) for DEFLATE
    {
        bulatlz::CctxInfo info{};

        bulatlz::Params zzero{};
        zzero.codec = BULATLZ_CODEC_ZSTD;
        assert(comp.prepare(zzero, 4096u) == BULATLZ_OK);
        assert(comp.get_info(info) == BULATLZ_OK);
        assert(info.pass1_prefetch == 64u);
        assert(info.hash_table_bytes == (1u << 20));
        assert(info.ht3_bits == 14u && info.ht3_table_bytes == 131072u);

        bulatlz::Params z4m = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        z4m.dict_size       = 4u << 20;
        assert(comp.prepare(z4m, 4096u) == BULATLZ_OK);
        assert(comp.get_info(info) == BULATLZ_OK);
        assert(info.pass1_prefetch == 64u);
        assert(info.hash_table_bytes == (4u << 20));
        assert(info.ht3_bits == 14u && info.ht3_table_bytes == 131072u);

        zzero.chain_len = 32u;
        assert(comp.prepare(zzero, 4096u) == BULATLZ_OK);
        assert(comp.get_info(info) == BULATLZ_OK);
        assert(info.pass1_prefetch == 32u);

        bulatlz::Params dzero{};
        dzero.codec = BULATLZ_CODEC_DEFLATE;
        assert(comp.prepare(dzero, 4096u) == BULATLZ_OK);
        assert(comp.get_info(info) == BULATLZ_OK);
        assert(info.pass1_prefetch == 2u);
        assert(info.hash_table_bytes == 131072u);
        assert(info.ht3_bits == 13u && info.ht3_table_bytes == 65536u);
    }

    // 2. Empty input via level_params uses minimal 512 B table (not 64 MiB), and a fresh
    //    context compressing empty input first still initializes scratch lazily on non-empty follow-up.
    for (bulatlz_codec codec : {BULATLZ_CODEC_ZSTD, BULATLZ_CODEC_DEFLATE}) {
        bulatlz::Compressor   fresh;
        assert(fresh.valid());
        const bulatlz::Params p = bulatlz::level_params(codec, 15, 0u);
        std::vector<uint8_t>  dst(bulatlz::compress_bound(p, 0u));
        size_t                out_size = 0u;
        assert(fresh.compress(p, nullptr, 0u, 0u, dst.data(), dst.size(), out_size) == BULATLZ_OK);
        bulatlz::CctxInfo info{};
        assert(fresh.get_info(info) == BULATLZ_OK);
        assert(info.hash_bits == 1u);
        assert(info.hash_table_bytes == 512u); // 2 rows * 32 * 8
        if (codec == BULATLZ_CODEC_ZSTD) {
            assert(info.pass1_prefetch == 32u);
            assert(info.ht3_bits == 1u && info.ht3_table_bytes == 16u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst.data(), out_size, {});
#endif
        } else {
            assert(info.pass1_prefetch == 2u);
            assert(info.ht3_bits == 1u && info.ht3_table_bytes == 16u);
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dst.data(), out_size, {});
#endif
        }

        // Follow-up non-empty compression on the same context after skipping scratch on empty input
        const std::vector<uint8_t> payload = make_text_like(8192u, 444u);
        const bulatlz::Params      p_next  = bulatlz::level_params(codec, 8, payload.size());
        const std::vector<uint8_t> padded  = make_padded(payload, p_next);
        std::vector<uint8_t>       dst2(bulatlz::compress_bound(p_next, payload.size()));
        size_t                     out2 = 0u;
        assert(fresh.compress(p_next, padded.data(), payload.size(), padded.size() - payload.size(),
                              dst2.data(), dst2.size(), out2)
               == BULATLZ_OK);
        if (codec == BULATLZ_CODEC_ZSTD) {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst2.data(), out2, payload);
#endif
        } else {
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dst2.data(), out2, payload);
#endif
        }
    }

    // 3. Round-trip compression via level_params across tiny (4 KiB), small, and medium buffers
    const std::vector<uint8_t> tiny_data  = make_text_like(4096u, 2020u);
    const std::vector<uint8_t> small_data = make_text_like(10240u, 3030u);
    const std::vector<uint8_t> med_data   = make_text_like(96u * 1024u, 4040u);

    for (const std::vector<uint8_t>& payload : {tiny_data, small_data, med_data}) {
        for (int lvl : {8, 10, 11, 14, 15}) {
            for (bulatlz_codec codec : {BULATLZ_CODEC_ZSTD, BULATLZ_CODEC_DEFLATE}) {
                const bulatlz::Params p      = bulatlz::level_params(codec, lvl, payload.size());
                auto                  padded = make_padded(payload, p);
                std::vector<uint8_t>  dst(bulatlz::compress_bound(p, payload.size()));
                size_t                out_sz = 0u;
                assert(comp.compress(p, padded.data(), payload.size(), padded.size() - payload.size(),
                                     dst.data(), dst.size(), out_sz)
                       == BULATLZ_OK);
                assert(out_sz > 0u);
                bulatlz::CctxInfo info{};
                assert(comp.get_info(info) == BULATLZ_OK);
                assert(info.hash_bits == p.hash_bits);
                if (codec == BULATLZ_CODEC_ZSTD) {
                    assert(info.pass1_prefetch == ((p.chain_len == 32u) ? 32u : 64u));
                    assert(info.ht3_bits == p.ht3_bits && info.ht3_table_bytes == (uint64_t{8} << p.ht3_bits));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(dst.data(), out_sz, payload);
#endif
                } else {
                    assert(info.pass1_prefetch == 2u);
                    assert(info.ht3_bits == p.ht3_bits && info.ht3_table_bytes == (uint64_t{8} << p.ht3_bits));
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(dst.data(), out_sz, payload);
#endif
                }
            }
        }
    }
}

void test_cctx_reuse_and_error_recovery() {
    // 1. DEFLATE auto hash_bits / prefetch metadata for W=16 and W=32
    {
        bulatlz::Params p32 = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        p32.chain_len       = 32u;
        bulatlz::Compressor c32;
        assert(c32.prepare(p32, 90000u) == BULATLZ_OK);
        bulatlz::CctxInfo info32{};
        assert(c32.get_info(info32) == BULATLZ_OK);
        assert(info32.hash_bits == 9u);
        assert(info32.hash_table_rows == 512u);
        assert(info32.hash_table_bytes == 131072u);
        assert(info32.pass1_prefetch == 2u);

        p32.min_match_len = 5u;
        assert(c32.prepare(p32, 90000u) == BULATLZ_OK);
        assert(c32.get_info(info32) == BULATLZ_OK);
        assert(info32.pass1_prefetch == 32u);
    }

    // 2. Both codecs: explicit X86_64_V3 parity, UNSUPPORTED / mid-stream & tail DST_TOO_SMALL recovery
    {
        const std::vector<uint8_t> payload = make_text_like(96u * 1024u, 6060u);
        bulatlz::Params            dp1     = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        dp1.block_size                     = 16384u; // 6 blocks
        bulatlz::Params dp2                = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        dp2.block_size                     = 65536u;
        dp2.min_match_len                  = 5u;
        dp2.chain_len                      = 16u;
        dp2.fast_match_len                 = 64u;
        dp2.parser_k                       = 5u;
        bulatlz::Params zp                 = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        zp.block_size                      = 16384u;
        zp.dict_size                       = 65536u;

        const bulatlz::Params configs[3] = {dp1, dp2, zp};
        bulatlz::Compressor   reused;

        for (size_t i = 0u; i < 3u; ++i) {
            const bulatlz::Params& p      = configs[i];
            auto                   padded = make_padded(payload, p);
            const size_t           ov     = padded.size() - payload.size();
            const size_t           bound  = bulatlz::compress_bound(p, payload.size());

            // Golden reference from a fresh context
            std::vector<uint8_t> ref(bound);
            size_t               ref_sz = 0u;
            {
                bulatlz::Compressor fresh;
                assert(fresh.compress(p, padded.data(), payload.size(), ov, ref.data(), ref.size(), ref_sz)
                       == BULATLZ_OK);
                assert(ref_sz > 32u);
            }

            assert(reused.prepare(p, payload.size()) == BULATLZ_OK);
            if (i == 1u) {
                bulatlz::CctxInfo info{};
                assert(reused.get_info(info) == BULATLZ_OK);
                assert(info.pass1_prefetch == 64u);
                assert(info.hash_bits == 10u); // 128 KiB auto with W=16
                assert(info.hash_table_bytes == 131072u);
            }

            std::vector<uint8_t> out(bound);
            size_t               out_sz = 123u;

            // Trigger UNSUPPORTED (ISA_NONE), mid-stream DST_TOO_SMALL (ref_sz/3), and tail (ref_sz-1)
            bulatlz::Params p_none = p;
            p_none.isa             = BULATLZ_ISA_NONE;
            assert(reused.compress(p_none, padded.data(), payload.size(), ov, out.data(), out.size(), out_sz)
                   == BULATLZ_ERR_UNSUPPORTED);
            assert(out_sz == 0u);

            for (size_t bad_cap : {ref_sz / 3u, ref_sz - 1u}) {
                bulatlz::Stats err_st{};
                out_sz = 777u;
                assert(reused.compress(p, padded.data(), payload.size(), ov, out.data(), bad_cap, out_sz, &err_st)
                       == BULATLZ_ERR_DST_TOO_SMALL);
                assert(out_sz == 0u);
                assert(err_st.compressed_size == 0u);
                assert(std::strlen(reused.error_message()) > 0u);
            }

            // Immediate recovery (AUTO and explicit X86_64_V3) must match fresh reference bit-for-bit
            assert(reused.compress(p, padded.data(), payload.size(), ov, out.data(), out.size(), out_sz)
                   == BULATLZ_OK);
            assert(out_sz == ref_sz && std::memcmp(out.data(), ref.data(), ref_sz) == 0);

            bulatlz::Params p_v3 = p;
            p_v3.isa             = BULATLZ_ISA_X86_64_V3;
            assert(reused.compress(p_v3, padded.data(), payload.size(), ov, out.data(), out.size(), out_sz)
                   == BULATLZ_OK);
            assert(out_sz == ref_sz && std::memcmp(out.data(), ref.data(), ref_sz) == 0);
        }
    }

    // 3. Cross-codec shared workspace reuse & incremental hash-table zeroing (Zstd 1 MiB -> DEFLATE 128 KiB -> Zstd 1 MiB)
    {
        std::vector<uint8_t> payload = make_text_like(96u * 1024u, 7777u);
        bulatlz::Params      zp      = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        zp.block_size                = 32768u;
        bulatlz::Params dp           = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        dp.block_size                = 32768u;

        // Pad to satisfy the larger overrun requirement (DEFLATE 258 + 64)
        auto         padded = make_padded(payload, dp);
        const size_t ov     = padded.size() - payload.size();

        std::vector<uint8_t> zref(bulatlz::compress_bound(zp, payload.size()));
        std::vector<uint8_t> dref(bulatlz::compress_bound(dp, payload.size()));
        size_t               zref_sz = 0u, dref_sz = 0u;
        {
            bulatlz::Compressor fresh_z;
            assert(fresh_z.compress(zp, padded.data(), payload.size(), ov, zref.data(), zref.size(), zref_sz)
                   == BULATLZ_OK);
            bulatlz::Compressor fresh_d;
            assert(fresh_d.compress(dp, padded.data(), payload.size(), ov, dref.data(), dref.size(), dref_sz)
                   == BULATLZ_OK);
        }

        bulatlz::Compressor  shared;
        std::vector<uint8_t> zout(zref.size());
        std::vector<uint8_t> dout(dref.size());
        size_t               zout_sz = 0u, dout_sz = 0u;

        // 1) Zstd with 1 MiB hash table marks shared table dirty
        assert(shared.compress(zp, padded.data(), payload.size(), ov, zout.data(), zout.size(), zout_sz) == BULATLZ_OK);
        assert(zout_sz == zref_sz && std::memcmp(zout.data(), zref.data(), zref_sz) == 0);

        // 2) DEFLATE prepare() zeroes only the first 128 KiB (table_zeroed_bytes = 128 KiB, dirty = false)
        assert(shared.prepare(dp, payload.size()) == BULATLZ_OK);
        bulatlz::CctxInfo info_after_df{};
        assert(shared.get_info(info_after_df) == BULATLZ_OK);
        assert(info_after_df.hash_table_bytes == 131072u);

        // 3) Invalid prepare() must not corrupt previously committed get_info()
        bulatlz::Params bad_zp = zp;
        bad_zp.block_size      = 131073u;
        assert(shared.prepare(bad_zp, payload.size()) == BULATLZ_ERR_INVALID_PARAM);
        bulatlz::CctxInfo info_after_err{};
        assert(shared.get_info(info_after_err) == BULATLZ_OK);
        assert(info_after_err.hash_table_bytes == 131072u);

        // 4) Zstd compress() must incrementally zero [128 KiB .. 1 MiB) and remain bit-exact
        assert(shared.compress(zp, padded.data(), payload.size(), ov, zout.data(), zout.size(), zout_sz) == BULATLZ_OK);
        assert(zout_sz == zref_sz && std::memcmp(zout.data(), zref.data(), zref_sz) == 0);
        bulatlz::CctxInfo info_after_z{};
        assert(shared.get_info(info_after_z) == BULATLZ_OK);
        assert(info_after_z.hash_table_bytes == (1u << 20));

        // 5) DEFLATE compress() after Zstd on the same context must also remain bit-exact
        assert(shared.compress(dp, padded.data(), payload.size(), ov, dout.data(), dout.size(), dout_sz) == BULATLZ_OK);
        assert(dout_sz == dref_sz && std::memcmp(dout.data(), dref.data(), dref_sz) == 0);

        // 6) Fresh context: DEFLATE(4K, best_dp_cap=4097) -> Zstd(4K, needs 4131) -> Zstd(128K, stretch 4K)
        //    -> DEFLATE(128K, needs 131073 + blk_matches) -> Zstd(128K) buffer-growth & reuse parity
        {
            const std::vector<uint8_t> big = make_text_like(140000u, 7778u);
            bulatlz::Params d4  = bulatlz::default_params(BULATLZ_CODEC_DEFLATE); d4.block_size = 4096u;   d4.hash_bits = 10u;
            bulatlz::Params z4  = bulatlz::default_params(BULATLZ_CODEC_ZSTD);    z4.block_size = 4096u;   z4.hash_bits = 10u;
            bulatlz::Params z12 = bulatlz::default_params(BULATLZ_CODEC_ZSTD);    z12.block_size = 131072u; z12.hash_bits = 10u;
            bulatlz::Params d12 = bulatlz::default_params(BULATLZ_CODEC_DEFLATE); d12.block_size = 131072u; d12.hash_bits = 10u;

            auto run_fresh = [&](const bulatlz::Params& q) {
                bulatlz::Compressor  fc;
                std::vector<uint8_t> out(bulatlz::compress_bound(q, big.size()));
                size_t               sz = 0u;
                assert(fc.compress(q, big.data(), big.size(), out.data(), out.size(), sz) == BULATLZ_OK);
                out.resize(sz);
                return out;
            };
            const std::vector<uint8_t> rd4  = run_fresh(d4);
            const std::vector<uint8_t> rz4  = run_fresh(z4);
            const std::vector<uint8_t> rz12 = run_fresh(z12);
            const std::vector<uint8_t> rd12 = run_fresh(d12);

            bulatlz::Compressor sw;
            const bulatlz::Params seq_p[5] = {d4, z4, z12, d12, z12};
            const std::vector<uint8_t>* seq_r[5] = {&rd4, &rz4, &rz12, &rd12, &rz12};
            for (size_t si = 0u; si < 5u; ++si) {
                std::vector<uint8_t> out(bulatlz::compress_bound(seq_p[si], big.size()));
                size_t               sz = 0u;
                assert(sw.compress(seq_p[si], big.data(), big.size(), out.data(), out.size(), sz) == BULATLZ_OK);
                assert(sz == seq_r[si]->size() && std::memcmp(out.data(), seq_r[si]->data(), sz) == 0);
                if (seq_p[si].codec == BULATLZ_CODEC_ZSTD) {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(out.data(), sz, big);
#endif
                } else {
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(out.data(), sz, big);
#endif
                }
            }
        }
    }

    // 4. Dynamic ht3 lifecycle: grow/shrink/incremental zeroing, 10->empty(18) no-overflow, N=3<->N=5 & DEFLATE switches, ht3_bits=24
    {
        const std::vector<uint8_t> payload = make_text_like(65536u, 8181u);
        bulatlz::Params            base    = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        base.dict_size                     = 65536u;
        base.block_size                    = 16384u;
        base.hash_bits                     = 10u;
        const std::vector<uint8_t> padded  = make_padded(payload, base);
        const size_t               ov      = padded.size() - payload.size();
        const size_t               bound   = bulatlz::compress_bound(base, payload.size());

        auto make_zp = [&](uint32_t bits) {
            bulatlz::Params q = base;
            q.ht3_bits        = bits;
            return q;
        };
        auto fresh_compress = [&](uint32_t bits) {
            bulatlz::Compressor  fc;
            std::vector<uint8_t> out(bound);
            size_t               sz = 0u;
            assert(fc.compress(make_zp(bits), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            out.resize(sz);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(out.data(), out.size(), payload);
#endif
            return out;
        };
        const std::vector<uint8_t> ref1  = fresh_compress(1u);
        const std::vector<uint8_t> ref10 = fresh_compress(10u);
        const std::vector<uint8_t> ref14 = fresh_compress(14u);
        const std::vector<uint8_t> ref18 = fresh_compress(18u);
        assert(ref1 != ref18);

        bulatlz::Compressor  c;
        std::vector<uint8_t> out(bound);
        size_t               sz = 0u;
        bulatlz::CctxInfo    inf{};
        auto assert_eq = [&](const bulatlz::Params& qp, const std::vector<uint8_t>& ref) {
            assert(c.compress(qp, padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == ref.size() && std::memcmp(out.data(), ref.data(), sz) == 0);
        };

        // 18 -> 14 -> 18 and 18 -> prepare(14) -> 18 (incremental tail zeroing [128 KiB..2 MiB))
        assert_eq(make_zp(18u), ref18);
        assert_eq(make_zp(14u), ref14);
        assert_eq(make_zp(18u), ref18);
        assert(c.prepare(make_zp(14u), payload.size()) == BULATLZ_OK);
        assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 14u && inf.ht3_table_bytes == 131072u);
        assert(c.prepare(make_zp(25u), payload.size()) == BULATLZ_ERR_INVALID_PARAM);
        assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 14u && inf.ht3_table_bytes == 131072u);
        assert_eq(make_zp(18u), ref18);

        // prepare(14) -> prepare(18) -> compress(18) on both fresh and dirty contexts
        {
            bulatlz::Compressor c2;
            assert(c2.prepare(make_zp(14u), payload.size()) == BULATLZ_OK);
            assert(c2.prepare(make_zp(18u), payload.size()) == BULATLZ_OK);
            assert(c2.compress(make_zp(18u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == ref18.size() && std::memcmp(out.data(), ref18.data(), sz) == 0);
            assert(c2.prepare(make_zp(14u), payload.size()) == BULATLZ_OK);
            assert(c2.prepare(make_zp(18u), payload.size()) == BULATLZ_OK);
            assert(c2.compress(make_zp(18u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == ref18.size() && std::memcmp(out.data(), ref18.data(), sz) == 0);
        }

        // ASan overflow trap: dirty 8 KiB (ht3_bits=10) -> empty src_size=0 with ht3_bits=18 -> non-empty ht3_bits=18
        {
            bulatlz::Compressor c3;
            assert(c3.compress(make_zp(10u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == ref10.size() && std::memcmp(out.data(), ref10.data(), sz) == 0);
            assert(c3.compress(make_zp(18u), nullptr, 0u, 0u, out.data(), out.size(), sz) == BULATLZ_OK && sz == 9u);
            assert(c3.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 18u && inf.ht3_table_bytes == (2ULL << 20));
            assert(c3.compress_begin(make_zp(18u), 0u, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
            assert(c3.compress_chunk(nullptr, 0u, 0u, 0u, out.data(), out.size(), sz, BULATLZ_END_FINISH) == BULATLZ_OK && sz == 9u);
            assert(c3.compress(make_zp(18u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == ref18.size() && std::memcmp(out.data(), ref18.data(), sz) == 0);
        }

        // N=3 (ht3_bits=18) -> N=5 (ht3_bits=18) -> N=3 (ht3_bits=18) and N=3 -> DEFLATE N=4/N=3 -> N=3
        bulatlz::Params zp5 = make_zp(18u);
        zp5.min_match_len   = 5u;
        assert(c.compress(zp5, padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
        assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 0u && inf.ht3_table_bytes == 0u);
        assert_eq(make_zp(18u), ref18);

        bulatlz::Params dfp4 = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        dfp4.hash_bits       = 10u;
        dfp4.min_match_len   = 4u;
        assert(c.compress(dfp4, padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
        assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 0u && inf.ht3_table_bytes == 0u);
        assert_eq(make_zp(18u), ref18);

        // Partial ht3 zeroing (prepare 14) -> DEFLATE N=4 on shared workspace -> Zstd 18 must zero tail [128 KiB..2 MiB)
        assert(c.prepare(make_zp(14u), payload.size()) == BULATLZ_OK);
        assert(c.compress(dfp4, padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
        assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 0u && inf.ht3_table_bytes == 0u);
        assert_eq(make_zp(18u), ref18);

        // Cross-codec active ht3 sharing: Zstd (ht3_bits=18) <-> DEFLATE N=3 (ht3_bits=13/16/18) + DEFLATE ht3_bits=24
        {
            bulatlz::Params dfp3 = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
            dfp3.hash_bits       = 10u;
            dfp3.block_size      = 16384u;
            auto make_dp = [&](uint32_t bits) {
                bulatlz::Params q = dfp3;
                q.ht3_bits        = bits;
                return q;
            };
            auto fresh_def = [&](uint32_t bits) {
                bulatlz::Compressor  fc;
                std::vector<uint8_t> dout(bulatlz::compress_bound(dfp3, payload.size()));
                size_t               dsz = 0u;
                assert(fc.compress(make_dp(bits), padded.data(), payload.size(), ov, dout.data(), dout.size(), dsz)
                       == BULATLZ_OK);
                dout.resize(dsz);
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(dout.data(), dout.size(), payload);
#endif
                return dout;
            };
            const std::vector<uint8_t> dref1  = fresh_def(1u);
            const std::vector<uint8_t> dref13 = fresh_def(13u);
            const std::vector<uint8_t> dref18 = fresh_def(18u);
            assert(dref1 != dref18);

            assert(c.compress(make_dp(13u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 13u && inf.ht3_table_bytes == 65536u);
            assert(sz == dref13.size() && std::memcmp(out.data(), dref13.data(), sz) == 0);
            assert_eq(make_zp(18u), ref18);
            assert(c.compress(make_dp(18u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(c.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 18u && inf.ht3_table_bytes == (2ULL << 20));
            assert(sz == dref18.size() && std::memcmp(out.data(), dref18.data(), sz) == 0);
            assert(c.compress(make_dp(1u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == dref1.size() && std::memcmp(out.data(), dref1.data(), sz) == 0);
            assert(c.compress(make_dp(18u), nullptr, 0u, 0u, out.data(), out.size(), sz) == BULATLZ_OK && sz == 2u);
            assert(c.compress(make_dp(18u), padded.data(), payload.size(), ov, out.data(), out.size(), sz) == BULATLZ_OK);
            assert(sz == dref18.size() && std::memcmp(out.data(), dref18.data(), sz) == 0);
            assert_eq(make_zp(18u), ref18);

            const std::vector<uint8_t> slice(payload.begin(), payload.begin() + 8192);
            bulatlz::Compressor        cd24;
            std::vector<uint8_t>       dd24(bulatlz::compress_bound(dfp3, slice.size()));
            size_t                     dsz24 = 0u;
            assert(cd24.compress(make_dp(24u), slice.data(), slice.size(), dd24.data(), dd24.size(), dsz24) == BULATLZ_OK);
            assert(cd24.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 24u && inf.ht3_table_bytes == (128ULL << 20));
#ifdef BULATLZ_HAS_ZLIB
            verify_inflate(dd24.data(), dsz24, slice);
#endif
        }

        // Max public API ht3_bits=24 (128 MiB) round-trip on 8 KiB slice
        {
            const std::vector<uint8_t> slice(payload.begin(), payload.begin() + 8192);
            bulatlz::Compressor        c24;
            std::vector<uint8_t>       d24(bulatlz::compress_bound(base, slice.size()));
            size_t                     sz24 = 0u;
            assert(c24.compress(make_zp(24u), slice.data(), slice.size(), d24.data(), d24.size(), sz24) == BULATLZ_OK);
            assert(c24.get_info(inf) == BULATLZ_OK && inf.ht3_bits == 24u && inf.ht3_table_bytes == (128ULL << 20));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(d24.data(), sz24, slice);
#endif
        }
    }
}

void test_overrun_parity_and_short_matches() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // 1. Bit-exact parity & padding-garbage independence across src_overrun in {0, 1, ..., 128, SIZE_MAX}
    //    and diverse padding fills (0x00, 0xFF, 0xAA, 'A'), across both codecs, Pass 1..4, and N x W x M.
    {
        const std::vector<uint8_t> payload = make_text_like(12000u, 0x51525354ULL);
        const size_t               overruns[] = {0u, 1u, 5u, 6u, 7u, 31u, 32u, 38u, 39u, 63u, 64u, 70u, 71u, 128u};
        const uint8_t              fills[4]   = {0x00u, 0xFFu, 0xAAu, static_cast<uint8_t>('A')};
        const bulatlz_codec        codecs[2]  = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};

        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (uint32_t N : {3u, 4u, 5u}) {
                for (uint32_t W : {8u, 16u, 32u}) {
                    for (uint32_t M : {32u, 64u}) {
                        bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                        p.min_match_len   = N;
                        p.chain_len       = W;
                        p.fast_match_len  = M;
                        p.block_size      = 4096u;
                        p.hash_bits       = 9u;

                        const size_t         bound = bulatlz::compress_bound(p, payload.size());
                        std::vector<uint8_t> ref_out(bound);
                        size_t               ref_sz = 0u;
                        bulatlz::Stats       ref_st{};

                        // Reference via C++ no-overrun overload (src_overrun == 0)
                        assert(comp.compress(p, payload.data(), payload.size(),
                                             ref_out.data(), ref_out.size(), ref_sz, &ref_st)
                               == BULATLZ_OK);
                        assert(ref_sz > 0u);
                        if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                            verify_inflate(ref_out.data(), ref_sz, payload);
#endif
                        } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                            verify_zstd_decompress(ref_out.data(), ref_sz, payload);
#endif
                        }

                        // Sweep overrun sizes & garbage fills; verify bit-identical output & deterministic stats
                        std::vector<uint8_t> src_buf(payload.size() + 256u);
                        std::memcpy(src_buf.data(), payload.data(), payload.size());
                        std::vector<uint8_t> dst(bound);
                        uint64_t             ov128_cand = 0u, ov128_mat = 0u;
                        for (size_t oi = 0u; oi < sizeof(overruns) / sizeof(overruns[0]); ++oi) {
                            const size_t ov = overruns[oi];
                            // Full fill sweep for W=8, single varying fill for W=16/32 to keep runtime snappy
                            const size_t nfills = (W == 8u) ? 4u : 1u;
                            uint64_t     fill0_cand = 0u, fill0_mat = 0u;
                            for (size_t fi = 0u; fi < nfills; ++fi) {
                                const uint8_t fill = fills[(fi + oi) & 3u];
                                std::memset(src_buf.data() + payload.size(), fill, 256u);
                                size_t         out_sz = 0u;
                                bulatlz::Stats st{};
                                assert(comp.compress(p, src_buf.data(), payload.size(), ov,
                                                     dst.data(), dst.size(), out_sz, &st)
                                       == BULATLZ_OK);
                                assert(out_sz == ref_sz);
                                assert(std::memcmp(dst.data(), ref_out.data(), ref_sz) == 0);
                                if (fi == 0u) {
                                    fill0_cand = st.candidates;
                                    fill0_mat  = st.matches;
                                } else {
                                    // Padding bytes must never affect even Pass 1/2 skip telemetry at fixed src_overrun
                                    assert(st.candidates == fill0_cand && st.matches == fill0_mat);
                                }
                                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
                                    assert(st.candidates == ref_st.candidates);
                                    assert(st.matches == ref_st.matches);
                                }
                                assert(st.estimated_cost == ref_st.estimated_cost);
                                assert(st.literals == ref_st.literals);
                                assert(st.match_tokens == ref_st.match_tokens);
                                assert(st.compressed_size == ref_st.compressed_size);
                            }
                            if (ov == 128u) {
                                ov128_cand = fill0_cand;
                                ov128_mat  = fill0_mat;
                            }
                        }

                        // Clamp check for oversized src_overrun == SIZE_MAX (with real >= 128 B padding present)
                        {
                            std::memset(src_buf.data() + payload.size(), 0x5Au, 256u);
                            size_t         out_sz = 0u;
                            bulatlz::Stats st{};
                            assert(comp.compress(p, src_buf.data(), payload.size(), SIZE_MAX,
                                                 dst.data(), dst.size(), out_sz, &st)
                                   == BULATLZ_OK);
                            assert(out_sz == ref_sz && std::memcmp(dst.data(), ref_out.data(), ref_sz) == 0);
                            assert(st.estimated_cost == ref_st.estimated_cost);
                            assert(st.candidates == ov128_cand && st.matches == ov128_mat);
                            if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
                                assert(st.candidates == ref_st.candidates && st.matches == ref_st.matches);
                            }
                        }

                        // Diagnostic Pass 1..3 parity between src_overrun == 0 and src_overrun == 128
                        if (W == 8u && M == 32u) {
                            const bulatlz_pass dpasses[3] = {
                                BULATLZ_PASS_CANDIDATES,
                                BULATLZ_PASS_MATCHES,
                                BULATLZ_PASS_PARSE
                            };
                            for (size_t pi = 0u; pi < 3u; ++pi) {
                                bulatlz::Params dp = p;
                                dp.pass            = dpasses[pi];
                                bulatlz::Stats s0{}, s128{};
                                size_t         dummy_out = 0u;
                                assert(comp.compress(dp, payload.data(), payload.size(),
                                                     nullptr, 0u, dummy_out, &s0)
                                       == BULATLZ_OK);
                                assert(comp.compress(dp, src_buf.data(), payload.size(), 128u,
                                                     nullptr, 0u, dummy_out, &s128)
                                       == BULATLZ_OK);
                                assert(s0.positions == s128.positions);
                                if (codecs[ci] == BULATLZ_CODEC_DEFLATE || dpasses[pi] != BULATLZ_PASS_PARSE) {
                                    assert(s0.candidates == s128.candidates);
                                    assert(s0.matches == s128.matches);
                                }
                                assert(s0.estimated_cost == s128.estimated_cost);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Short buffers (7..64 B with repeats): verify matches are actually found and round-trip cleanly
    {
        const std::vector<std::vector<uint8_t> > short_cases = {
            std::vector<uint8_t>(10u, static_cast<uint8_t>('A')),
            std::vector<uint8_t>(16u, static_cast<uint8_t>('B')),
            std::vector<uint8_t>(31u, static_cast<uint8_t>('C')),
            std::vector<uint8_t>(32u, static_cast<uint8_t>('D')),
            std::vector<uint8_t>(64u, static_cast<uint8_t>('E')),
            {'X', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'a', 'b', 'c', 'd', 'e', 'f', 'g'},
            {'0', '1', '2', '3', '4', '5', '1', '2', '3', '4', '5'}
        };
        const bulatlz_codec codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
        for (size_t ci = 0u; ci < 2u; ++ci) {
            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
            p.fast_match_len  = 64u;
            p.max_match_len   = 256u;
            for (size_t si = 0u; si < short_cases.size(); ++si) {
                const std::vector<uint8_t>& payload = short_cases[si];
                std::vector<uint8_t>        padded  = make_padded(payload, p);
                const size_t                bound   = bulatlz::compress_bound(p, payload.size());
                std::vector<uint8_t>        d0(bound), d128(bound);
                size_t                      sz0 = 0u, sz128 = 0u;
                bulatlz::Stats              st0{}, st128{};

                assert(comp.compress(p, payload.data(), payload.size(), d0.data(), d0.size(), sz0, &st0)
                       == BULATLZ_OK);
                assert(comp.compress(p, padded.data(), payload.size(), 128u, d128.data(), d128.size(), sz128, &st128)
                       == BULATLZ_OK);
                assert(sz0 == sz128 && std::memcmp(d0.data(), d128.data(), sz0) == 0);
                assert(st0.matches > 0u && st0.match_tokens > 0u);
                assert(st0.match_tokens == st128.match_tokens && st0.estimated_cost == st128.estimated_cost);
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
                    assert(st0.matches == st128.matches);
                }
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(d0.data(), sz0, payload);
#endif
                } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(d0.data(), sz0, payload);
#endif
                }
            }
        }
    }

    // 3. Zstd Pass 3 dispatch: N=3 uses inline ht3 (3/4-byte matches on Pass 1 N=5),
    //    while N=4 and N=5 use the pure Pass 3 parser without ht3 (plus cctx reuse across N=3/4/5).
    {
        // Collect unique separator bytes disjoint from {'A','B','C','D','X','Y','Z'}.
        // Every non-separator run is <= 4 bytes, so every 5-byte window contains a unique
        // separator byte that occurs only once -> mathematically zero >= 5-byte repeats.
        std::vector<uint8_t> seps;
        seps.reserve(249u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (b != static_cast<uint32_t>('A') && b != static_cast<uint32_t>('B') &&
                b != static_cast<uint32_t>('C') && b != static_cast<uint32_t>('D') &&
                b != static_cast<uint32_t>('X') && b != static_cast<uint32_t>('Y') &&
                b != static_cast<uint32_t>('Z')) {
                seps.push_back(static_cast<uint8_t>(b));
            }
        }
        assert(seps.size() == 249u);

        // Combined 4-byte + 3-byte repeat payload (zero >= 5-byte repeats)
        std::vector<uint8_t> payload_34;
        payload_34.reserve(150u * 5u + 90u * 4u);
        for (size_t i = 0u; i < 150u; ++i) {
            payload_34.push_back(seps[i]);
            payload_34.push_back(static_cast<uint8_t>('A'));
            payload_34.push_back(static_cast<uint8_t>('B'));
            payload_34.push_back(static_cast<uint8_t>('C'));
            payload_34.push_back(static_cast<uint8_t>('D'));
        }
        for (size_t i = 0u; i < 90u; ++i) {
            payload_34.push_back(seps[150u + i]);
            payload_34.push_back(static_cast<uint8_t>('X'));
            payload_34.push_back(static_cast<uint8_t>('Y'));
            payload_34.push_back(static_cast<uint8_t>('Z'));
        }

        // Pure 3-byte repeat payload (zero >= 4-byte repeats)
        std::vector<uint8_t> payload_3only;
        payload_3only.reserve(180u * 4u);
        for (size_t i = 0u; i < 180u; ++i) {
            payload_3only.push_back(seps[i]);
            payload_3only.push_back(static_cast<uint8_t>('X'));
            payload_3only.push_back(static_cast<uint8_t>('Y'));
            payload_3only.push_back(static_cast<uint8_t>('Z'));
        }

        const std::vector<uint8_t>* short_payloads[2] = {&payload_34, &payload_3only};
        const uint8_t               pad_fills[3]      = {0x00u, 0xFFu, static_cast<uint8_t>('A')};

        for (size_t pi = 0u; pi < 2u; ++pi) {
            const std::vector<uint8_t>& payload = *short_payloads[pi];
            bulatlz::Params             zp      = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            assert(zp.min_match_len == 3u);

            const size_t         bound = bulatlz::compress_bound(zp, payload.size());
            std::vector<uint8_t> dst0(bound);
            size_t               sz0 = 0u;
            bulatlz::Stats       st0{};
            assert(comp.compress(zp, payload.data(), payload.size(), dst0.data(), dst0.size(), sz0, &st0)
                   == BULATLZ_OK);
            assert(st0.matches == 0u);
            assert(st0.match_tokens > 0u);
            assert(sz0 < payload.size());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst0.data(), sz0, payload);
#endif

            // Bit-exact parity between src_overrun == 0 and src_overrun == 128 across distinct padding fills
            std::vector<uint8_t> padded(payload.size() + 128u);
            std::memcpy(padded.data(), payload.data(), payload.size());
            std::vector<uint8_t> dst128(bound);
            for (size_t fi = 0u; fi < 3u; ++fi) {
                std::memset(padded.data() + payload.size(), pad_fills[fi], 128u);
                size_t         sz128 = 0u;
                bulatlz::Stats st128{};
                assert(comp.compress(zp, padded.data(), payload.size(), 128u,
                                     dst128.data(), dst128.size(), sz128, &st128)
                       == BULATLZ_OK);
                assert(sz128 == sz0);
                assert(std::memcmp(dst128.data(), dst0.data(), sz0) == 0);
                assert(st128.matches == 0u);
                assert(st128.match_tokens == st0.match_tokens);
            }

            // N=5 uses pure Pass 3 without ht3: zero >= 5-byte repeats -> zero matches & zero match tokens
            {
                bulatlz::Params      zp5 = zp;
                zp5.min_match_len        = 5u;
                std::vector<uint8_t> dst5(bound);
                size_t               sz5 = 0u;
                bulatlz::Stats       st5{};
                assert(comp.compress(zp5, payload.data(), payload.size(), dst5.data(), dst5.size(), sz5, &st5)
                       == BULATLZ_OK);
                assert(st5.matches == 0u);
                assert(st5.match_tokens == 0u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(dst5.data(), sz5, payload);
#endif
            }

            // N=4 uses Pass 1 (N=4) + pure Pass 3 without ht3: finds 4-byte repeats, zero on 3-byte-only payload
            {
                bulatlz::Params      zp4 = zp;
                zp4.min_match_len        = 4u;
                std::vector<uint8_t> dst4(bound);
                size_t               sz4 = 0u;
                bulatlz::Stats       st4{};
                assert(comp.compress(zp4, payload.data(), payload.size(), dst4.data(), dst4.size(), sz4, &st4)
                       == BULATLZ_OK);
                if (pi == 0u) {
                    assert(st4.matches > 0u && st4.match_tokens > 0u && sz4 < payload.size());
                } else {
                    assert(st4.matches == 0u && st4.match_tokens == 0u);
                }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(dst4.data(), sz4, payload);
#endif
            }

            // Switching back from N=4/5 to N=3 on the same cctx re-zeroes dirty ht3 and stays bit-exact
            {
                std::vector<uint8_t> dst_again(bound);
                size_t               sz_again = 0u;
                assert(comp.compress(zp, payload.data(), payload.size(),
                                     dst_again.data(), dst_again.size(), sz_again)
                       == BULATLZ_OK);
                assert(sz_again == sz0 && std::memcmp(dst_again.data(), dst0.data(), sz0) == 0);
            }

            // Dynamic ht3_bits {1, 10, 18} parity between src_overrun==0 (scalar tail) and src_overrun==128 (AVX2)
            for (uint32_t hb3 : {1u, 10u, 18u}) {
                bulatlz::Params zh = zp;
                zh.ht3_bits        = hb3;
                std::vector<uint8_t> d0(bound), d128(bound);
                size_t               s0 = 0u, s128 = 0u;
                assert(comp.compress(zh, payload.data(), payload.size(), d0.data(), d0.size(), s0) == BULATLZ_OK);
                assert(comp.compress(zh, padded.data(), payload.size(), 128u, d128.data(), d128.size(), s128) == BULATLZ_OK);
                assert(s0 == s128 && std::memcmp(d0.data(), d128.data(), s0) == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(d0.data(), s0, payload);
#endif
            }

            // dict_size > 512 MiB (1 GiB & 2 GiB) clamps short_max_dist to 0x1FFFFFFF (512 MiB - 1) cleanly
            for (uint32_t big_d : {1u << 30, 1u << 31}) {
                bulatlz::Params zp_big = zp;
                zp_big.dict_size       = big_d;
                zp_big.hash_bits       = 8u;
                std::vector<uint8_t> dst_big(bulatlz::compress_bound(zp_big, payload.size()));
                size_t               sz_big = 0u;
                bulatlz::Stats       st_big{};
                assert(comp.compress(zp_big, payload.data(), payload.size(), dst_big.data(), dst_big.size(), sz_big, &st_big)
                       == BULATLZ_OK);
                assert(st_big.matches == 0u && st_big.match_tokens == st0.match_tokens && sz_big == sz0);
                assert(std::memcmp(dst_big.data(), dst0.data(), sz0) == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(dst_big.data(), sz_big, payload);
#endif
            }

            // dict_size == 1 disables both Pass 1 and ht3 short matches (short_max_dist == 0)
            bulatlz::Params zp_d1 = zp;
            zp_d1.dict_size       = 1u;
            std::vector<uint8_t> dst_d1(bulatlz::compress_bound(zp_d1, payload.size()));
            size_t               sz_d1 = 0u;
            bulatlz::Stats       st_d1{};
            assert(comp.compress(zp_d1, payload.data(), payload.size(), dst_d1.data(), dst_d1.size(), sz_d1, &st_d1)
                   == BULATLZ_OK);
            assert(st_d1.matches == 0u);
            assert(st_d1.match_tokens == 0u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_decompress(dst_d1.data(), sz_d1, payload);
#endif

            // DEFLATE Pass 3 dispatch: N=3 uses Pass 1 (N=4) + inline ht3 (3/4B), while N=4/N=5 use pure Pass 3
            {
                bulatlz::Params dp = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
                assert(dp.min_match_len == 3u && dp.ht3_bits == 13u);
                const size_t         dbound = bulatlz::compress_bound(dp, payload.size());
                std::vector<uint8_t> d0(dbound), d128(dbound), d4(dbound), d5(dbound), dd1(dbound);
                size_t               dsz0 = 0u, dsz4 = 0u, dsz5 = 0u, dsz1 = 0u;
                bulatlz::Stats       dst0{}, dst4{}, dst5{}, dst1{};

                assert(comp.compress(dp, payload.data(), payload.size(), d0.data(), d0.size(), dsz0, &dst0) == BULATLZ_OK);
                assert(dst0.match_tokens > 0u && dsz0 < payload.size());
                if (pi == 0u) {
                    assert(dst0.matches > 0u); // Pass 1 N=4 finds 4-byte repeats
                } else {
                    assert(dst0.matches == 0u); // Pure 3-byte repeats come strictly from ht3
                }
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(d0.data(), dsz0, payload);
#endif
                // Bit-exact parity between src_overrun == 0 and 128 across padding fills
                for (size_t fi = 0u; fi < 3u; ++fi) {
                    std::memset(padded.data() + payload.size(), pad_fills[fi], 128u);
                    size_t         dsz128 = 0u;
                    bulatlz::Stats dst128{};
                    assert(comp.compress(dp, padded.data(), payload.size(), 128u, d128.data(), d128.size(), dsz128, &dst128)
                           == BULATLZ_OK);
                    assert(dsz128 == dsz0 && std::memcmp(d128.data(), d0.data(), dsz0) == 0);
                    assert(dst128.matches == dst0.matches && dst128.match_tokens == dst0.match_tokens);
                }
                // N=4 uses Pass 1 (N=4) + pure Pass 3: finds 4B repeats on payload_34, zero on payload_3only
                bulatlz::Params dp4 = dp;
                dp4.min_match_len   = 4u;
                assert(comp.compress(dp4, payload.data(), payload.size(), d4.data(), d4.size(), dsz4, &dst4) == BULATLZ_OK);
                if (pi == 0u) {
                    assert(dst4.matches == dst0.matches && dst4.match_tokens > 0u && dst0.match_tokens > dst4.match_tokens);
                    assert(dsz0 < dsz4);
                } else {
                    assert(dst4.matches == 0u && dst4.match_tokens == 0u);
                }
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(d4.data(), dsz4, payload);
#endif
                // N=5: zero >= 5-byte repeats
                bulatlz::Params dp5 = dp;
                dp5.min_match_len   = 5u;
                assert(comp.compress(dp5, payload.data(), payload.size(), d5.data(), d5.size(), dsz5, &dst5) == BULATLZ_OK);
                assert(dst5.matches == 0u && dst5.match_tokens == 0u);
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(d5.data(), dsz5, payload);
#endif
                // Switching back to DEFLATE N=3 stays bit-exact; dynamic ht3_bits {1, 10, 18} ov=0 == ov=128
                for (uint32_t hb3 : {1u, 10u, 13u, 18u}) {
                    bulatlz::Params dh = dp;
                    dh.ht3_bits        = hb3;
                    size_t s0 = 0u, s128 = 0u;
                    assert(comp.compress(dh, payload.data(), payload.size(), d4.data(), d4.size(), s0) == BULATLZ_OK);
                    assert(comp.compress(dh, padded.data(), payload.size(), 128u, d128.data(), d128.size(), s128) == BULATLZ_OK);
                    assert(s0 == s128 && std::memcmp(d4.data(), d128.data(), s0) == 0);
                    if (hb3 == 13u) {
                        assert(s0 == dsz0 && std::memcmp(d4.data(), d0.data(), dsz0) == 0);
                    }
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(d4.data(), s0, payload);
#endif
                }
                // dict_size == 1 disables both Pass 1 and ht3 short matches
                bulatlz::Params dp1 = dp;
                dp1.dict_size       = 1u;
                assert(comp.compress(dp1, payload.data(), payload.size(), dd1.data(), dd1.size(), dsz1, &dst1) == BULATLZ_OK);
                assert(dst1.matches == 0u && dst1.match_tokens == 0u);
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(dd1.data(), dsz1, payload);
#endif
            }
        }
    }
}

#endif

} // namespace

int main() {
#ifdef BULATLZ_HAS_ASM
    if (bulatlz::detect_isa() != BULATLZ_ISA_X86_64_V3) {
        std::printf("test-bulatlz-api-roundtrip: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }
    test_deflate_roundtrip_and_matrix();
    test_zstd_roundtrip_and_matrix();
    test_zstd_content_checksum();
    test_zero_init_defaults_and_level_roundtrip();
    test_cctx_reuse_and_error_recovery();
    test_overrun_parity_and_short_matches();
    std::printf("test-bulatlz-api-roundtrip: ALL PASSED\n");
    return 0;
#else
    std::printf("test-bulatlz-api-roundtrip: SKIPPED (ASM disabled)\n");
    return 77;
#endif
}
