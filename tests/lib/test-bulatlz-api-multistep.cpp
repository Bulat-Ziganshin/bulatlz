// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Public C++11 API multi-step streaming, automatic aging, external raw-prefix,
// and external multi-threaded single-stream / single-frame assembly tests
// (strictly isolated to include/).
// Test index:
//   - test_single_thread_streaming       : DEFLATE & Zstd sliding-buffer streaming across all valid (N, W) & ht3_bits {1,10,18},
//                                          1-chunk bit-exact parity, tiny/non-block chunks (incl. ov==0 chain & parity),
//                                          stdin 0-byte FINISH, empty stream, known vs UNKNOWN size, checksum, dict_size=1 & <M
//   - test_forced_aging_and_prefix_shifts: mid-stream shrunk prefix (AVX2 aging W=8/16/32 & Zstd ht3_bits {1,14,18}), zero prefix,
//                                          restored larger prefix, and post-aging match retention proof
//   - test_oneshot_external_prefix       : begin(DEFAULT) + 1x chunk(prefix, src, FINISH) across all valid (N, W) & ht3_bits {1,18},
//                                          overlong trimming, boundary sizes (ZSTD_DCtx_refPrefix / inflateSetDictionary)
//   - test_external_mt_assembly          : parallel std::thread workers assembling single Zstd frame
//                                          (RAW_BLOCKS + zstd_write_frame_header + Xxh64, checksum 0/1,
//                                          known/UNKNOWN size, ratio > independent frames, cross-codec
//                                          RAW_BLOCKS -> DEFLATE -> Zstd default empty FINISH reuse) and
//                                          single raw DEFLATE stream (Z_SYNC_FLUSH + FINISH, direct concatenation)

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "test_bulatlz_api_helpers.hpp"

namespace {

using namespace bulatlz_test;

#ifdef BULATLZ_HAS_ASM

void verify_decoded_stream(bulatlz_codec codec,
                           const uint8_t* compressed, size_t compressed_size,
                           const uint8_t* hist, size_t hist_size,
                           const std::vector<uint8_t>& expected,
                           bool expect_known_fcs) {
    (void)compressed;
    (void)compressed_size;
    (void)hist;
    (void)hist_size;
    (void)expected;
    (void)expect_known_fcs;
    if (codec == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
        verify_inflate_with_dict(compressed, compressed_size, hist, hist_size, expected);
#endif
    } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_decompress_ex(compressed, compressed_size, hist, hist_size, expected, expect_known_fcs);
#endif
    }
}

std::vector<uint8_t> run_sliding_stream(bulatlz::Compressor& comp,
                                        const bulatlz::Params& p,
                                        const std::vector<uint8_t>& data,
                                        const std::vector<size_t>& chunk_sizes,
                                        uint64_t pledged_src_size,
                                        bool finish_with_empty_chunk,
                                        bool use_flush_mid_chunks) {
    const size_t dict_sz = p.dict_size;
    const size_t ov      = bulatlz::recommended_input_overrun(p);
    size_t       max_chk = 1u;
    for (size_t i = 0u; i < chunk_sizes.size(); ++i) {
        if (chunk_sizes[i] > max_chk) {
            max_chk = chunk_sizes[i];
        }
    }

    std::vector<uint8_t> win(dict_sz + max_chk + ov, 0x5Au);
    std::vector<uint8_t> out_buf(bulatlz::compress_bound(p, max_chk));
    std::vector<uint8_t> stream;

    assert(comp.compress_begin(p, pledged_src_size, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);

    size_t offset      = 0u;
    size_t prefix_size = 0u;
    for (size_t ci = 0u; ci < chunk_sizes.size(); ++ci) {
        const size_t n = std::min(chunk_sizes[ci], data.size() - offset);
        if (n == 0u && offset == data.size()) {
            break;
        }
        const bool is_last_data = (offset + n == data.size());
        const bulatlz::EndOp end_op =
            (is_last_data && !finish_with_empty_chunk)
                ? BULATLZ_END_FINISH
                : (use_flush_mid_chunks ? BULATLZ_END_FLUSH : BULATLZ_END_CONTINUE);

        if (n > 0u) {
            std::memcpy(win.data() + prefix_size, data.data() + offset, n);
        }
        std::memset(win.data() + prefix_size + n, 0x3Cu, ov);

        size_t         out_sz = 0u;
        bulatlz::Stats st{};
        assert(comp.compress_chunk(win.data(), prefix_size, n, ov,
                                   out_buf.data(), out_buf.size(), out_sz, end_op, &st)
               == BULATLZ_OK);
        assert(st.positions == n);
        assert(st.compressed_size == out_sz);
        stream.insert(stream.end(), out_buf.begin(), out_buf.begin() + static_cast<ptrdiff_t>(out_sz));

        offset += n;
        const size_t keep = std::min(prefix_size + n, dict_sz);
        if (keep > 0u) {
            std::memmove(win.data(), win.data() + (prefix_size + n - keep), keep);
        }
        prefix_size = keep;
    }

    if (finish_with_empty_chunk || data.empty()) {
        // Simulates stdin EOF: caller still passes current prefix_size and buf, with src_size == 0
        size_t         out_sz = 0u;
        bulatlz::Stats st{};
        assert(comp.compress_chunk(win.data(), prefix_size, 0u, ov,
                                   out_buf.data(), out_buf.size(), out_sz, BULATLZ_END_FINISH, &st)
               == BULATLZ_OK);
        assert(out_sz > 0u && st.compressed_size == out_sz && st.blocks == 1u);
        stream.insert(stream.end(), out_buf.begin(), out_buf.begin() + static_cast<ptrdiff_t>(out_sz));
    }

    return stream;
}

void test_single_thread_streaming() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    const bulatlz_codec codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
    const uint32_t      ns[3]     = {3u, 4u, 5u};
    const uint32_t      ws[3]     = {8u, 16u, 32u};

    // 1. Both codecs x all valid (N, W) pairs: 1-chunk bit-exact equivalence + multi-chunk sliding-buffer parity
    {
        const std::vector<uint8_t> payload = make_text_like(48u * 1024u, 0xA1B2C3D4ULL);
        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (size_t ni = 0u; ni < 3u; ++ni) {
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                    continue;
                }
                for (size_t wi = 0u; wi < 3u; ++wi) {
                    bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                    p.min_match_len   = ns[ni];
                    p.chain_len       = ws[wi];
                    p.dict_size       = 16384u;
                    p.block_size      = 8192u;
                    p.hash_bits       = 10u;
                    const size_t ov   = bulatlz::recommended_input_overrun(p);

                    std::vector<uint8_t> padded = make_padded(payload, p);
                    std::vector<uint8_t> ref_dst(bulatlz::compress_bound(p, payload.size()));
                    size_t               ref_sz = 0u;
                    assert(comp.compress(p, padded.data(), payload.size(), ov,
                                         ref_dst.data(), ref_dst.size(), ref_sz)
                           == BULATLZ_OK);

                    // 1-chunk begin + chunk(FINISH) must be bit-exact with single-shot bulatlz_compress()
                    std::vector<uint8_t> one_dst(bulatlz::compress_bound(p, payload.size()));
                    size_t               one_sz = 0u;
                    assert(comp.compress_begin(p, payload.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                    assert(comp.compress_chunk(padded.data(), 0u, payload.size(), ov,
                                               one_dst.data(), one_dst.size(), one_sz, BULATLZ_END_FINISH)
                           == BULATLZ_OK);
                    assert(one_sz == ref_sz && std::memcmp(one_dst.data(), ref_dst.data(), ref_sz) == 0);

                    // Sliding-buffer streaming across unequal / non-block-multiple / tiny (< 32 B) chunks
                    const std::vector<size_t> plan = {
                        1u, 3u, 15u, 31u, 32u, 65u, 4097u, 8192u, 12345u, 10000u, 16384u
                    };
                    const std::vector<uint8_t> streamed = run_sliding_stream(
                        comp, p, payload, plan, payload.size(), false, false);
                    verify_decoded_stream(codecs[ci], streamed.data(), streamed.size(),
                                          nullptr, 0u, payload, true);
                    // Ratio stays close to single-shot (within 5% + small overhead for tiny chunks)
                    assert(streamed.size() <= ref_sz + (ref_sz / 20u) + 512u);
                }
            }
        }
        // Explicit 1-chunk & sliding-buffer streaming parity across Zstd N=3 ht3_bits {1, 10, 18}
        for (uint32_t hb3 : {1u, 10u, 18u}) {
            bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            p.dict_size       = 16384u;
            p.block_size      = 8192u;
            p.hash_bits       = 10u;
            p.ht3_bits        = hb3;
            const size_t ov   = bulatlz::recommended_input_overrun(p);
            std::vector<uint8_t> padded = make_padded(payload, p);
            std::vector<uint8_t> ref_dst(bulatlz::compress_bound(p, payload.size()));
            std::vector<uint8_t> one_dst(ref_dst.size());
            size_t               ref_sz = 0u, one_sz = 0u;
            assert(comp.compress(p, padded.data(), payload.size(), ov, ref_dst.data(), ref_dst.size(), ref_sz) == BULATLZ_OK);
            assert(comp.compress_begin(p, payload.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
            assert(comp.compress_chunk(padded.data(), 0u, payload.size(), ov, one_dst.data(), one_dst.size(), one_sz,
                                       BULATLZ_END_FINISH) == BULATLZ_OK);
            assert(one_sz == ref_sz && std::memcmp(one_dst.data(), ref_dst.data(), ref_sz) == 0);
            const std::vector<uint8_t> s = run_sliding_stream(
                comp, p, payload, {1u, 7u, 65u, 8192u, 16384u, 24503u}, payload.size(), false, false);
            verify_decoded_stream(BULATLZ_CODEC_ZSTD, s.data(), s.size(), nullptr, 0u, payload, true);
        }
    }

    // 2. Empty stream (0 bytes), stdin-style 0-byte FINISH after non-empty chunks, FLUSH mid-stream,
    //    Zstd known vs BULATLZ_CONTENTSIZE_UNKNOWN, and content_checksum = 0 / 1.
    {
        const std::vector<uint8_t> empty;
        const std::vector<uint8_t> payload = make_text_like(25000u, 0x55443322ULL);
        const std::vector<size_t>  chunks  = {7000u, 5000u, 13000u};

        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (int cs = 0; cs <= 1; ++cs) {
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE && cs == 1) {
                    continue;
                }
                bulatlz::Params p  = bulatlz::default_params(codecs[ci]);
                p.dict_size        = 8192u;
                p.block_size       = 4096u;
                p.hash_bits        = 9u;
                p.content_checksum = static_cast<uint32_t>(cs);

                // Empty stream with known size = 0 and UNKNOWN size
                for (int known = 0; known <= 1; ++known) {
                    const uint64_t pledged = (known != 0) ? 0u : BULATLZ_CONTENTSIZE_UNKNOWN;
                    std::vector<uint8_t> dst(bulatlz::compress_bound(p, 0u));
                    size_t               out_sz = 0u;
                    assert(comp.compress_begin(p, pledged, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                    assert(comp.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst.size(),
                                               out_sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
                    assert(out_sz == 0u);
                    assert(comp.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst.size(),
                                               out_sz, BULATLZ_END_FINISH) == BULATLZ_OK);
                    assert(out_sz > 0u);
                    verify_decoded_stream(codecs[ci], dst.data(), out_sz, nullptr, 0u, empty, known != 0);
                }

                // Non-empty stream: stdin-style 0-byte FINISH + mid-chunk FLUSH + known/UNKNOWN pledged size
                for (int known = 0; known <= 1; ++known) {
                    const uint64_t pledged = (known != 0) ? payload.size() : BULATLZ_CONTENTSIZE_UNKNOWN;
                    const std::vector<uint8_t> s_eof = run_sliding_stream(
                        comp, p, payload, chunks, pledged, /*finish_with_empty_chunk=*/true, false);
                    verify_decoded_stream(codecs[ci], s_eof.data(), s_eof.size(),
                                          nullptr, 0u, payload, known != 0);

                    const std::vector<uint8_t> s_fl = run_sliding_stream(
                        comp, p, payload, chunks, pledged, /*finish_with_empty_chunk=*/false, true);
                    verify_decoded_stream(codecs[ci], s_fl.data(), s_fl.size(),
                                          nullptr, 0u, payload, known != 0);
                }
            }
        }
    }

    // 3. Edge dict_size == 1 and dict_size < fast_match_len (dict_size = 16, M = 32 / 64)
    {
        const std::vector<uint8_t> payload = make_text_like(4096u, 0x11223344ULL);
        const std::vector<size_t>  chunks  = {100u, 17u, 500u, 3479u};
        const uint32_t             dicts[2] = {1u, 16u};
        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (size_t di = 0u; di < 2u; ++di) {
                bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                p.dict_size       = dicts[di];
                p.fast_match_len  = 64u;
                p.block_size      = 1024u;
                p.hash_bits       = 6u;
                const std::vector<uint8_t> s = run_sliding_stream(
                    comp, p, payload, chunks, payload.size(), false, false);
                verify_decoded_stream(codecs[ci], s.data(), s.size(), nullptr, 0u, payload, true);
            }
        }
    }

    // 4. Tiny-chunk streaming chain (1, 2, 3, 5, 6, 7, 100, 1, 4, 2, 7, 64, ...) with src_overrun == 0
    //    (C++ no-overrun compress_chunk overload) vs src_overrun == 128 with garbage padding:
    //    verifies prev_hashed_end tracking (no skipped/duplicated positions) and bit-exact parity.
    {
        const std::vector<uint8_t> payload = make_text_like(2048u, 0xCAFE5678ULL);
        const std::vector<size_t>  tiny_plan = {
            1u, 2u, 3u, 5u, 6u, 7u, 100u, 1u, 4u, 2u, 7u, 64u, 3u, 5u, 6u, 7u, 32u, 71u, 1u, 2u, 1730u
        };
        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (size_t ni = 0u; ni < 3u; ++ni) {
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                    continue;
                }
                for (size_t wi = 0u; wi < 3u; ++wi) {
                    bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                    p.min_match_len   = ns[ni];
                    p.chain_len       = ws[wi];
                    p.dict_size       = 4096u;
                    p.block_size      = 512u;
                    p.hash_bits       = 8u;
                    if (codecs[ci] == BULATLZ_CODEC_ZSTD && ns[ni] == 3u) {
                        static const uint32_t kHt3Bits[3] = {1u, 10u, 18u};
                        p.ht3_bits                        = kHt3Bits[wi];
                    }

                    const std::vector<uint8_t> s_padded = run_sliding_stream(
                        comp, p, payload, tiny_plan, payload.size(), false, false);

                    // Same chunk sequence using exact unpadded slices & C++ overload without src_overrun
                    std::vector<uint8_t> out_buf(bulatlz::compress_bound(p, payload.size()));
                    std::vector<uint8_t> s_zero;
                    assert(comp.compress_begin(p, payload.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                    size_t off = 0u;
                    for (size_t k = 0u; k < tiny_plan.size() && off < payload.size(); ++k) {
                        const size_t n   = std::min(tiny_plan[k], payload.size() - off);
                        const size_t pfx = std::min<size_t>(off, p.dict_size);
                        std::vector<uint8_t> exact(payload.begin() + static_cast<ptrdiff_t>(off - pfx),
                                                   payload.begin() + static_cast<ptrdiff_t>(off + n));
                        const bulatlz::EndOp op = (off + n == payload.size())
                                                      ? BULATLZ_END_FINISH
                                                      : BULATLZ_END_CONTINUE;
                        size_t osz = 0u;
                        assert(comp.compress_chunk(exact.data(), pfx, n, out_buf.data(), out_buf.size(), osz, op)
                               == BULATLZ_OK);
                        s_zero.insert(s_zero.end(), out_buf.begin(), out_buf.begin() + static_cast<ptrdiff_t>(osz));
                        off += n;
                    }
                    assert(off == payload.size());
                    assert(s_zero == s_padded);
                    verify_decoded_stream(codecs[ci], s_zero.data(), s_zero.size(), nullptr, 0u, payload, true);
                }
            }
        }
    }
}

void test_forced_aging_and_prefix_shifts() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // Exercise Case B AVX2 table aging (shrunk prefix_size < dict_size), prefix_size == 0 (table zero),
    // and restored prefix_size > prev_logical_end across both codecs and all W in {8, 16, 32}.
    const bulatlz_codec codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
    const uint32_t      ws[3]     = {8u, 16u, 32u};

    const size_t               kChunk = 8192u;
    const std::vector<uint8_t> rnd0   = make_random(kChunk, 0x9001ULL);
    const std::vector<uint8_t> rnd1   = make_random(kChunk, 0x9002ULL);
    // Chunk 2 repeats the trailing 4096 B of rnd1 twice -> proves AVX2 aging preserved live entries!
    std::vector<uint8_t> chunk2;
    chunk2.insert(chunk2.end(), rnd1.end() - 4096, rnd1.end());
    chunk2.insert(chunk2.end(), rnd1.end() - 4096, rnd1.end());
    const std::vector<uint8_t> chunk3 = make_random(2048u, 0x9003ULL);
    // Chunk 4 repeats trailing 4096 B of [rnd1 | chunk2 | chunk3] after chunk 3 dropped prefix to 0!
    std::vector<uint8_t> full;
    full.insert(full.end(), rnd0.begin(), rnd0.end());
    full.insert(full.end(), rnd1.begin(), rnd1.end());
    full.insert(full.end(), chunk2.begin(), chunk2.end());
    full.insert(full.end(), chunk3.begin(), chunk3.end());
    const std::vector<uint8_t> chunk4(full.end() - 4096, full.end());
    full.insert(full.end(), chunk4.begin(), chunk4.end());

    for (size_t ci = 0u; ci < 2u; ++ci) {
        for (size_t wi = 0u; wi < 3u; ++wi) {
            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
            p.dict_size       = 16384u;
            p.chain_len       = ws[wi];
            p.block_size      = 8192u;
            p.hash_bits       = 9u;
            if (codecs[ci] == BULATLZ_CODEC_ZSTD) {
                static const uint32_t kHt3Bits[3] = {1u, 14u, 18u};
                p.ht3_bits                        = kHt3Bits[wi];
                p.content_checksum                = 1u;
            }
            const size_t ov = bulatlz::recommended_input_overrun(p);

            std::vector<uint8_t> padded = make_padded(full, p);
            std::vector<uint8_t> dst(bulatlz::compress_bound(p, kChunk));
            std::vector<uint8_t> stream;

            assert(comp.compress_begin(p, full.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);

            size_t out_sz = 0u;
            size_t off    = 0u;

            // Chunk 0 (8 KiB, prefix=0): initial chunk
            assert(comp.compress_chunk(padded.data(), 0u, kChunk, ov,
                                       dst.data(), dst.size(), out_sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
            stream.insert(stream.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_sz));
            off += kChunk;

            // Chunk 1 (8 KiB, prefix=8 KiB == prev_logical_end): Case A virtual base shift
            assert(comp.compress_chunk(padded.data() + (off - kChunk), kChunk, kChunk, ov,
                                       dst.data(), dst.size(), out_sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
            stream.insert(stream.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_sz));
            off += kChunk;

            // Chunk 2 (8 KiB, shrunk prefix=4 KiB < dict_size=16 KiB): triggers AVX2 aging kernel!
            size_t aged_chunk2_sz = 0u;
            assert(comp.compress_chunk(padded.data() + (off - 4096u), 4096u, kChunk, ov,
                                       dst.data(), dst.size(), aged_chunk2_sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
            // Random payload matching the retained 4 KiB aged prefix must compress strongly (< 25%)!
            assert(aged_chunk2_sz * 4u < kChunk);
            stream.insert(stream.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(aged_chunk2_sz));
            off += kChunk;

            // Chunk 3 (2 KiB, prefix=0): triggers table zeroing (prev_logical_end resets to 2048)
            assert(comp.compress_chunk(padded.data() + off, 0u, chunk3.size(), ov,
                                       dst.data(), dst.size(), out_sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
            stream.insert(stream.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_sz));
            off += chunk3.size();

            // Chunk 4 (4 KiB, restored prefix=8 KiB > prev_logical_end=2048): triggers Case B re-zero + insert warmup!
            size_t restored_sz = 0u;
            assert(comp.compress_chunk(padded.data() + (off - 8192u), 8192u, chunk4.size(), ov,
                                       dst.data(), dst.size(), restored_sz, BULATLZ_END_FINISH) == BULATLZ_OK);
            assert(restored_sz * 4u < chunk4.size());
            stream.insert(stream.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(restored_sz));
            off += chunk4.size();
            assert(off == full.size());

            verify_decoded_stream(codecs[ci], stream.data(), stream.size(), nullptr, 0u, full, true);
        }
    }
}

void test_oneshot_external_prefix() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    const bulatlz_codec codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
    const uint32_t      ns[3]     = {3u, 4u, 5u};
    const uint32_t      ws[3]     = {8u, 16u, 32u};

    // 1. Both codecs x all valid (N, W): ratio gain + ZSTD_DCtx_refPrefix / inflateSetDictionary round-trip
    {
        const size_t               pref_sz = 16384u;
        const std::vector<uint8_t> pref    = make_random(pref_sz, 0xCAFE1234ULL);
        std::vector<uint8_t>       src_vec = pref;
        for (size_t i = 0u; i < src_vec.size(); i += 1024u) {
            src_vec[i] ^= 0x5Au;
        }

        for (size_t ci = 0u; ci < 2u; ++ci) {
            for (size_t ni = 0u; ni < 3u; ++ni) {
                if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                    continue;
                }
                for (size_t wi = 0u; wi < 3u; ++wi) {
                    bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                    p.min_match_len   = ns[ni];
                    p.chain_len       = ws[wi];
                    p.dict_size       = 32768u;
                    p.block_size      = 8192u;
                    if (codecs[ci] == BULATLZ_CODEC_ZSTD && ns[ni] == 3u) {
                        static const uint32_t kHt3Bits[3] = {1u, 14u, 18u};
                        p.ht3_bits                        = kHt3Bits[wi];
                    }
                    const size_t ov   = bulatlz::recommended_input_overrun(p);

                    std::vector<uint8_t> shared(pref_sz + src_vec.size() + ov, 0x33u);
                    std::memcpy(shared.data(), pref.data(), pref_sz);
                    std::memcpy(shared.data() + pref_sz, src_vec.data(), src_vec.size());

                    const size_t         bound = bulatlz::compress_bound(p, src_vec.size());
                    std::vector<uint8_t> dst_np(bound);
                    std::vector<uint8_t> dst_wp(bound);
                    size_t               sz_np = 0u;
                    size_t               sz_wp = 0u;

                    assert(comp.compress(p, shared.data() + pref_sz, src_vec.size(), ov,
                                         dst_np.data(), dst_np.size(), sz_np) == BULATLZ_OK);
                    assert(comp.compress_begin(p, src_vec.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                    assert(comp.compress_chunk(shared.data(), pref_sz, src_vec.size(), ov,
                                               dst_wp.data(), dst_wp.size(), sz_wp, BULATLZ_END_FINISH)
                           == BULATLZ_OK);

                    assert(sz_wp * 5u < sz_np);
                    verify_decoded_stream(codecs[ci], dst_wp.data(), sz_wp, shared.data(), pref_sz, src_vec, true);
                }
            }
        }
    }

    // 2. Overlong external prefix trimming (prefix_size > dict_size) & prefix_size > src_size boundary sizes
    {
        const uint32_t dict_sz      = 8192u;
        const size_t   long_pref_sz = static_cast<size_t>(dict_sz) * 2u + 123u;
        std::vector<uint8_t> long_pref = make_random(long_pref_sz, 0x123456ULL);
        std::vector<uint8_t> tail_src(long_pref.end() - 2048, long_pref.end());

        for (size_t ci = 0u; ci < 2u; ++ci) {
            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
            p.dict_size       = dict_sz;
            p.hash_bits       = 10u;
            p.block_size      = 4096u;
            if (codecs[ci] == BULATLZ_CODEC_ZSTD) {
                p.ht3_bits         = 18u;
                p.content_checksum = 1u;
            }
            const size_t ov = bulatlz::recommended_input_overrun(p);

            std::vector<uint8_t> shared(long_pref_sz + tail_src.size() + ov, 0x22u);
            std::memcpy(shared.data(), long_pref.data(), long_pref_sz);
            std::memcpy(shared.data() + long_pref_sz, tail_src.data(), tail_src.size());

            std::vector<uint8_t> dst(bulatlz::compress_bound(p, tail_src.size()));
            size_t               out_sz = 0u;
            assert(comp.compress_begin(p, tail_src.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
            assert(comp.compress_chunk(shared.data(), long_pref_sz, tail_src.size(), ov,
                                       dst.data(), dst.size(), out_sz, BULATLZ_END_FINISH) == BULATLZ_OK);
            assert(out_sz * 4u < tail_src.size());
            verify_decoded_stream(codecs[ci], dst.data(), out_sz, shared.data(), long_pref_sz, tail_src, true);
            verify_decoded_stream(codecs[ci], dst.data(), out_sz,
                                  shared.data() + (long_pref_sz - dict_sz), dict_sz, tail_src, true);

            // prefix_size (4096) > tiny src_size (1, 15, 32, 65, 257) with block_size = 1 / 16
            const size_t tiny_sizes[5] = {1u, 15u, 32u, 65u, 257u};
            for (size_t si = 0u; si < 5u; ++si) {
                const size_t ssz = tiny_sizes[si];
                bulatlz::Params tp = p;
                tp.block_size      = (ssz <= 32u) ? 1u : 16u;
                const size_t tov   = bulatlz::recommended_input_overrun(tp);
                std::vector<uint8_t> tsrc(long_pref.begin(), long_pref.begin() + static_cast<ptrdiff_t>(ssz));
                std::vector<uint8_t> tbuf(4096u + ssz + tov, 0x55u);
                std::memcpy(tbuf.data(), long_pref.data(), 4096u);
                std::memcpy(tbuf.data() + 4096u, tsrc.data(), ssz);

                std::vector<uint8_t> tdst(bulatlz::compress_bound(tp, ssz));
                size_t               tout = 0u;
                assert(comp.compress_begin(tp, ssz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(comp.compress_chunk(tbuf.data(), 4096u, ssz, tov,
                                           tdst.data(), tdst.size(), tout, BULATLZ_END_FINISH) == BULATLZ_OK);
                verify_decoded_stream(codecs[ci], tdst.data(), tout, tbuf.data(), 4096u, tsrc, true);
            }
        }
    }
}

void test_external_mt_assembly() {
    // Construct a 4-job payload where every job shares random history from the preceding job,
    // proving cross-worker overlap compresses strictly better than independent frames/streams.
    const size_t kNumJobs = 4u;
    const size_t kJobSize = 24u * 1024u;
    std::vector<uint8_t> payload;
    payload.reserve(kNumJobs * kJobSize);
    const std::vector<uint8_t> seed_block = make_random(kJobSize, 0x77770000ULL);
    for (size_t j = 0u; j < kNumJobs; ++j) {
        std::vector<uint8_t> part = seed_block;
        // Slightly perturb each job so it's distinct while preserving cross-job matches
        for (size_t k = 0u; k < part.size(); k += 512u) {
            part[k] ^= static_cast<uint8_t>(j * 37u + 11u);
        }
        payload.insert(payload.end(), part.begin(), part.end());
    }

    // 1. Zstandard: real std::thread workers -> single RFC 8878 frame (checksum 0/1, known/UNKNOWN size)
    {
        for (int cs = 0; cs <= 1; ++cs) {
            for (int known = 0; known <= 1; ++known) {
                bulatlz::Params p  = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                p.dict_size        = 65536u;
                p.block_size       = 16384u;
                p.hash_bits        = 14u;
                p.content_checksum = static_cast<uint32_t>(cs);
                const size_t   ov      = bulatlz::recommended_input_overrun(p);
                const uint64_t pledged = (known != 0) ? payload.size() : BULATLZ_CONTENTSIZE_UNKNOWN;

                std::vector<std::vector<uint8_t> > worker_out(kNumJobs);
                std::vector<std::thread>           threads;
                threads.reserve(kNumJobs);
                StartGate gate;

                for (size_t j = 0u; j < kNumJobs; ++j) {
                    threads.emplace_back([&, j]() {
                        const size_t offset  = j * kJobSize;
                        const size_t prefix  = std::min<size_t>(p.dict_size, offset);
                        const bool   is_last = (j + 1u == kNumJobs);

                        std::vector<uint8_t> slice(prefix + kJobSize + ov, 0x42u);
                        std::memcpy(slice.data(), payload.data() + (offset - prefix), prefix + kJobSize);
                        worker_out[j].resize(bulatlz::compress_bound(p, kJobSize));

                        bulatlz::Compressor comp;
                        assert(comp.valid());
                        gate.wait_for_all(static_cast<unsigned>(kNumJobs));

                        size_t out_sz = 0u;
                        const bulatlz::EndOp non_last_op =
                            (known != 0) ? BULATLZ_END_CONTINUE : BULATLZ_END_FLUSH;
                        assert(comp.compress_begin(p, pledged, BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
                        assert(comp.compress_chunk(slice.data(), prefix, kJobSize, ov,
                                                   worker_out[j].data(), worker_out[j].size(), out_sz,
                                                   is_last ? BULATLZ_END_FINISH : non_last_op)
                               == BULATLZ_OK);
                        assert(out_sz > 0u);
                        worker_out[j].resize(out_sz);
                    });
                }

                bulatlz::Xxh64 xxh;
                if (cs != 0) {
                    xxh.update(payload.data(), payload.size());
                }
                for (size_t j = 0u; j < kNumJobs; ++j) {
                    threads[j].join();
                }

                // Assemble single frame: header + worker buffers + optional 4-byte XXH64 trailer
                std::vector<uint8_t> frame(BULATLZ_ZSTD_FRAME_HEADER_MAX);
                size_t               hdr_sz = 0u;
                assert(bulatlz::zstd_write_frame_header(p, pledged, frame.data(), frame.size(), hdr_sz)
                       == BULATLZ_OK);
                frame.resize(hdr_sz);
                for (size_t j = 0u; j < kNumJobs; ++j) {
                    frame.insert(frame.end(), worker_out[j].begin(), worker_out[j].end());
                }
                if (cs != 0) {
                    uint8_t cksum[BULATLZ_ZSTD_CHECKSUM_SIZE]{};
                    xxh.write_zstd_checksum(cksum);
                    frame.insert(frame.end(), cksum, cksum + BULATLZ_ZSTD_CHECKSUM_SIZE);
                }

                verify_decoded_stream(BULATLZ_CODEC_ZSTD, frame.data(), frame.size(),
                                      nullptr, 0u, payload, known != 0);

                // Verify cross-worker ratio beats independent single-shot concatenated frames!
                if (cs == 0 && known == 1) {
                    bulatlz::Compressor indep_comp;
                    size_t              indep_total = 0u;
                    for (size_t j = 0u; j < kNumJobs; ++j) {
                        std::vector<uint8_t> slice(kJobSize + ov, 0u);
                        std::memcpy(slice.data(), payload.data() + j * kJobSize, kJobSize);
                        std::vector<uint8_t> idst(bulatlz::compress_bound(p, kJobSize));
                        size_t               isz = 0u;
                        assert(indep_comp.compress(p, slice.data(), kJobSize, ov, idst.data(), idst.size(), isz)
                               == BULATLZ_OK);
                        indep_total += isz;
                    }
                    // Jobs 1..3 match job 0 via prefix -> single MT frame must be < 50% of independent frames!
                    assert(frame.size() * 2u < indep_total);
                }
            }
        }
    }

    // 2. DEFLATE: real std::thread workers -> single raw RFC 1951 stream (FLUSH + FINISH, direct concatenation)
    {
        bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
        p.dict_size       = 32768u;
        p.block_size      = 16384u;
        p.hash_bits       = 13u;
        const size_t ov   = bulatlz::recommended_input_overrun(p);

        std::vector<std::vector<uint8_t> > worker_out(kNumJobs);
        std::vector<std::thread>           threads;
        threads.reserve(kNumJobs);
        StartGate gate;

        for (size_t j = 0u; j < kNumJobs; ++j) {
            threads.emplace_back([&, j]() {
                const size_t offset  = j * kJobSize;
                const size_t prefix  = std::min<size_t>(p.dict_size, offset);
                const bool   is_last = (j + 1u == kNumJobs);

                std::vector<uint8_t> slice(prefix + kJobSize + ov, 0x24u);
                std::memcpy(slice.data(), payload.data() + (offset - prefix), prefix + kJobSize);
                worker_out[j].resize(bulatlz::compress_bound(p, kJobSize));

                bulatlz::Compressor comp;
                assert(comp.valid());
                gate.wait_for_all(static_cast<unsigned>(kNumJobs));

                size_t out_sz = 0u;
                assert(comp.compress_begin(p, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(comp.compress_chunk(slice.data(), prefix, kJobSize, ov,
                                           worker_out[j].data(), worker_out[j].size(), out_sz,
                                           is_last ? BULATLZ_END_FINISH : BULATLZ_END_FLUSH)
                       == BULATLZ_OK);
                assert(out_sz > 0u);
                worker_out[j].resize(out_sz);
            });
        }

        for (size_t j = 0u; j < kNumJobs; ++j) {
            threads[j].join();
        }

        // Direct byte concatenation with zero bit-shifting -> single valid RFC 1951 stream!
        std::vector<uint8_t> stream;
        for (size_t j = 0u; j < kNumJobs; ++j) {
            stream.insert(stream.end(), worker_out[j].begin(), worker_out[j].end());
        }
        verify_decoded_stream(BULATLZ_CODEC_DEFLATE, stream.data(), stream.size(), nullptr, 0u, payload, true);

        // Ratio proof: cross-worker 32 KiB overlap compresses payload to < 50% of uncompressed size
        assert(stream.size() * 2u < payload.size());
    }

    // 3. Zstandard RAW_BLOCKS: empty final block via src_size == 0 + BULATLZ_END_FINISH
    //    (both standalone empty frame and closing a non-empty RAW_BLOCKS sequence)
    {
        bulatlz::Params p  = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
        p.dict_size        = 16384u;
        p.block_size       = 8192u;
        p.hash_bits        = 10u;
        p.content_checksum = 1u;
        const size_t ov    = bulatlz::recommended_input_overrun(p);

        bulatlz::Compressor comp;
        assert(comp.valid());

        // 3a) Empty frame: standalone header(0) + RAW_BLOCKS(0, FINISH) + XXH64("")
        {
            std::vector<uint8_t> frame(BULATLZ_ZSTD_FRAME_HEADER_MAX);
            size_t               hdr_sz = 0u;
            assert(bulatlz::zstd_write_frame_header(p, 0u, frame.data(), frame.size(), hdr_sz) == BULATLZ_OK);
            frame.resize(hdr_sz);

            uint8_t blk[16]{};
            size_t  blk_sz = 0u;
            assert(comp.compress_begin(p, 0u, BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
            assert(comp.compress_chunk(nullptr, 0u, 0u, 0u, blk, sizeof(blk), blk_sz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            assert(blk_sz == 3u && blk[0] == 0x01u && blk[1] == 0x00u && blk[2] == 0x00u);
            frame.insert(frame.end(), blk, blk + blk_sz);

            bulatlz::Xxh64 xxh;
            uint8_t        cksum[BULATLZ_ZSTD_CHECKSUM_SIZE]{};
            xxh.write_zstd_checksum(cksum);
            frame.insert(frame.end(), cksum, cksum + BULATLZ_ZSTD_CHECKSUM_SIZE);

            verify_decoded_stream(BULATLZ_CODEC_ZSTD, frame.data(), frame.size(),
                                  nullptr, 0u, std::vector<uint8_t>(), true);
        }

        // 3b) Non-empty RAW_BLOCKS closed by 0-byte FINISH (after BULATLZ_END_FLUSH)
        {
            const std::vector<uint8_t> part = make_text_like(4096u, 0x334455ULL);
            std::vector<uint8_t>       buf  = make_padded(part, p);
            std::vector<uint8_t>       out(bulatlz::compress_bound(p, part.size()));
            size_t                     out_sz = 0u;

            std::vector<uint8_t> frame(BULATLZ_ZSTD_FRAME_HEADER_MAX);
            size_t               hdr_sz = 0u;
            assert(bulatlz::zstd_write_frame_header(p, part.size(), frame.data(), frame.size(), hdr_sz) == BULATLZ_OK);
            frame.resize(hdr_sz);

            assert(comp.compress_begin(p, part.size(), BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
            assert(comp.compress_chunk(buf.data(), 0u, part.size(), ov,
                                       out.data(), out.size(), out_sz, BULATLZ_END_FLUSH) == BULATLZ_OK);
            frame.insert(frame.end(), out.begin(), out.begin() + static_cast<ptrdiff_t>(out_sz));

            uint8_t end_blk[16]{};
            size_t  end_sz = 0u;
            assert(comp.compress_chunk(nullptr, 0u, 0u, 0u, end_blk, sizeof(end_blk), end_sz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            assert(end_sz == 3u && end_blk[0] == 0x01u && end_blk[1] == 0x00u && end_blk[2] == 0x00u);
            frame.insert(frame.end(), end_blk, end_blk + end_sz);

            bulatlz::Xxh64 xxh;
            xxh.update(part.data(), part.size());
            uint8_t cksum[BULATLZ_ZSTD_CHECKSUM_SIZE]{};
            xxh.write_zstd_checksum(cksum);
            frame.insert(frame.end(), cksum, cksum + BULATLZ_ZSTD_CHECKSUM_SIZE);

            verify_decoded_stream(BULATLZ_CODEC_ZSTD, frame.data(), frame.size(), nullptr, 0u, part, true);
        }

        // 3c) Cross-codec reuse after RAW_BLOCKS (Zstd RAW_BLOCKS -> DEFLATE -> Zstd DEFAULT empty FINISH)
        //     verifies zstd.frame_started resets cleanly and emits a valid empty .zst frame with header.
        {
            bulatlz::Params            dp   = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
            dp.hash_bits                    = 8u;
            const std::vector<uint8_t> dsrc = make_text_like(128u, 0x667788ULL);
            std::vector<uint8_t>       dbuf = make_padded(dsrc, dp);
            std::vector<uint8_t>       ddst(bulatlz::compress_bound(dp, dsrc.size()));
            size_t                     dsz = 0u;
            assert(comp.compress_begin(dp, dsrc.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
            assert(comp.compress_chunk(dbuf.data(), 0u, dsrc.size(), bulatlz::recommended_input_overrun(dp),
                                       ddst.data(), ddst.size(), dsz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            verify_decoded_stream(BULATLZ_CODEC_DEFLATE, ddst.data(), dsz, nullptr, 0u, dsrc, true);

            bulatlz::Params zp0  = p;
            zp0.content_checksum = 0u;
            uint8_t zempty[32]{};
            size_t  zsz = 0u;
            assert(comp.compress_begin(zp0, 0u, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
            assert(comp.compress_chunk(nullptr, 0u, 0u, 0u, zempty, sizeof(zempty), zsz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            assert(zsz == 9u && zempty[0] == 0x28u && zempty[1] == 0xB5u &&
                   zempty[2] == 0x2Fu && zempty[3] == 0xFDu);
            verify_decoded_stream(BULATLZ_CODEC_ZSTD, zempty, zsz, nullptr, 0u, std::vector<uint8_t>(), true);
        }
    }
}

#endif // BULATLZ_HAS_ASM

} // namespace

int main() {
#ifdef BULATLZ_HAS_ASM
    if (bulatlz::detect_isa() != BULATLZ_ISA_X86_64_V3) {
        std::printf("test-bulatlz-api-multistep: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }
    test_single_thread_streaming();
    test_forced_aging_and_prefix_shifts();
    test_oneshot_external_prefix();
    test_external_mt_assembly();
    std::printf("test-bulatlz-api-multistep: ALL PASSED\n");
    return 0;
#else
    std::printf("test-bulatlz-api-multistep: SKIPPED (ASM disabled)\n");
    return 77;
#endif
}
