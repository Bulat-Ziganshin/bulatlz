// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Public C++11 / C11 API contract tests (strictly isolated to include/).
// Test index:
//   - test_concurrent_detect_isa          : cold-cache multi-threaded bulatlz_detect_isa() consistency
//   - test_status_and_defaults            : ABI struct layout asserts, C++ aliases/constants, version, status strings,
//                                           default/level presets (incl. >4 GiB, unknown sentinel & ht3_bits downsizing),
//                                           compress_bound, recommended_input_overrun, frame_header & Xxh64
//   - test_error_codes                    : NULL/moved-from cctx (incl. get_info zeroing), unprepared get_info INVALID_STATE,
//                                           invalid params/codec/ISA/checksum/ht3_bits/flags, SRC_TOO_LARGE, pointer overflow,
//                                           dst errors, multi-step lifecycle (reset, auto-reset, pledged size, prefix_size,
//                                           0-byte FLUSH dst_cap=0, recoverable vs fatal errors, single-shot isolation)
//   - test_diagnostic_passes_and_telemetry: Pass 1..4 stats & get_info telemetry (incl. ht3_bits/ht3_table_bytes, 0-byte)

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include "test_bulatlz_api_helpers.hpp"

namespace {

using namespace bulatlz_test;

bulatlz_isa test_concurrent_detect_isa() {
    static const unsigned kThreads = 4u;
    static const unsigned kIters   = 64u;

    StartGate                gate;
    std::vector<bulatlz_isa> observed(kThreads, BULATLZ_ISA_NONE);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (unsigned t = 0u; t < kThreads; ++t) {
        threads.emplace_back([t, &gate, &observed]() {
            gate.wait_for_all(kThreads);
            const bulatlz_isa first = bulatlz_detect_isa();
            for (unsigned i = 0u; i < kIters; ++i) {
                assert(bulatlz_detect_isa() == first);
                assert(bulatlz::detect_isa() == first);
            }
            observed[t] = first;
        });
    }
    for (unsigned t = 0u; t < kThreads; ++t) {
        threads[t].join();
    }

    const bulatlz_isa isa = observed[0];
#ifdef BULATLZ_HAS_ASM
    assert(isa == BULATLZ_ISA_X86_64_V3 || isa == BULATLZ_ISA_NONE);
#else
    assert(isa == BULATLZ_ISA_NONE);
#endif
    for (unsigned t = 1u; t < kThreads; ++t) {
        assert(observed[t] == isa);
    }
    return isa;
}

void test_status_and_defaults() {
    assert(bulatlz::version_number() == static_cast<uint32_t>(BULATLZ_VERSION_NUMBER));
    assert(std::strcmp(bulatlz::version_string(), BULATLZ_VERSION_STRING) == 0);
    assert(std::strlen(bulatlz::version_string()) > 0u);

    assert(std::strcmp(bulatlz::status_string(BULATLZ_OK), "ok") == 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_INVALID_ARG)) > 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_INVALID_PARAM)) > 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_SRC_TOO_LARGE)) > 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_DST_TOO_SMALL)) > 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_NOMEM)) > 0);
    assert(std::strlen(bulatlz::status_string(BULATLZ_ERR_UNSUPPORTED)) > 0);
    assert(BULATLZ_ERR_INVALID_STATE == 7);
    assert(std::strcmp(bulatlz::status_string(BULATLZ_ERR_INVALID_STATE), "invalid context state") == 0);

    assert(bulatlz_params_init_default(nullptr, BULATLZ_CODEC_DEFLATE) == BULATLZ_ERR_INVALID_ARG);
    {
        bulatlz::Params invalid_p{};
        invalid_p.max_match_len = 512u;
        assert(bulatlz_params_init_default(&invalid_p, static_cast<bulatlz_codec>(0)) == BULATLZ_ERR_INVALID_PARAM);
        assert(invalid_p.codec == 0u);
        assert(invalid_p.max_match_len == 0u);
        invalid_p.max_match_len = 512u;
        assert(bulatlz_params_init_default(&invalid_p, static_cast<bulatlz_codec>(3)) == BULATLZ_ERR_INVALID_PARAM);
        assert(invalid_p.codec == 0u);
        assert(invalid_p.max_match_len == 0u);

        const bulatlz::Params zero_from_cpp = bulatlz::default_params(static_cast<bulatlz_codec>(3));
        assert(zero_from_cpp.codec == 0u);
        assert(zero_from_cpp.max_match_len == 0u);

        invalid_p.max_match_len = 512u;
        assert(bulatlz::init_default_params(invalid_p, static_cast<bulatlz_codec>(3)) == BULATLZ_ERR_INVALID_PARAM);
        assert(invalid_p.codec == 0u);
        assert(invalid_p.max_match_len == 0u);
    }
    static_assert(BULATLZ_CONTENTSIZE_UNKNOWN == UINT64_MAX &&
                  bulatlz::kContentSizeUnknown == BULATLZ_CONTENTSIZE_UNKNOWN &&
                  bulatlz::kStreamDefault == BULATLZ_STREAM_DEFAULT &&
                  bulatlz::kStreamRawBlocks == BULATLZ_STREAM_RAW_BLOCKS &&
                  bulatlz::kZstdFrameHeaderMax == BULATLZ_ZSTD_FRAME_HEADER_MAX &&
                  bulatlz::kZstdChecksumSize == BULATLZ_ZSTD_CHECKSUM_SIZE,
                  "public sentinel/flag/header constants mismatch");

    // Public ABI struct layout checks (fixed-width uint32_t/uint64_t fields, no internal holes)
    static_assert(sizeof(bulatlz_params) == 52u &&
                  offsetof(bulatlz_params, codec) == 0u && offsetof(bulatlz_params, pass) == 4u &&
                  offsetof(bulatlz_params, isa) == 8u && offsetof(bulatlz_params, dict_size) == 12u &&
                  offsetof(bulatlz_params, hash_bits) == 16u && offsetof(bulatlz_params, block_size) == 20u &&
                  offsetof(bulatlz_params, min_match_len) == 24u && offsetof(bulatlz_params, max_match_len) == 28u &&
                  offsetof(bulatlz_params, chain_len) == 32u && offsetof(bulatlz_params, fast_match_len) == 36u &&
                  offsetof(bulatlz_params, parser_k) == 40u && offsetof(bulatlz_params, content_checksum) == 44u &&
                  offsetof(bulatlz_params, ht3_bits) == 48u,
                  "bulatlz_params ABI layout mismatch");
    static_assert(sizeof(bulatlz_cctx_info) == 40u &&
                  offsetof(bulatlz_cctx_info, hash_table_bytes) == 0u &&
                  offsetof(bulatlz_cctx_info, hash_table_rows) == 8u &&
                  offsetof(bulatlz_cctx_info, hash_bits) == 16u &&
                  offsetof(bulatlz_cctx_info, pass1_prefetch) == 20u &&
                  offsetof(bulatlz_cctx_info, batch_cand_cap) == 24u &&
                  offsetof(bulatlz_cctx_info, ht3_bits) == 28u &&
                  offsetof(bulatlz_cctx_info, ht3_table_bytes) == 32u,
                  "bulatlz_cctx_info ABI layout mismatch");
    static_assert(sizeof(bulatlz_stats) == ((alignof(uint64_t) == 8u) ? 80u : 76u) &&
                  offsetof(bulatlz_stats, positions) == 0u && offsetof(bulatlz_stats, batches) == 8u &&
                  offsetof(bulatlz_stats, candidates) == 16u && offsetof(bulatlz_stats, matches) == 24u &&
                  offsetof(bulatlz_stats, blocks) == 32u && offsetof(bulatlz_stats, literals) == 40u &&
                  offsetof(bulatlz_stats, match_tokens) == 48u && offsetof(bulatlz_stats, estimated_cost) == 56u &&
                  offsetof(bulatlz_stats, compressed_size) == 64u && offsetof(bulatlz_stats, cost_bit_scale) == 72u,
                  "bulatlz_stats ABI layout mismatch");
    static_assert(sizeof(bulatlz_xxh64) == 88u, "bulatlz_xxh64 size must be 88 bytes");
    static_assert(sizeof(bulatlz::Compressor) == sizeof(bulatlz_cctx*),
                  "bulatlz::Compressor must use a stateless deleter");
    {
        const bulatlz::StreamFlags sf = BULATLZ_STREAM_RAW_BLOCKS;
        assert(sf == bulatlz::kStreamRawBlocks);
    }
    bulatlz_cctx_destroy(nullptr);
    bulatlz_cctx_reset(nullptr);
    assert(std::strcmp(bulatlz_cctx_error_message(nullptr), "") == 0);

    const bulatlz::Params def = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
    {
        bulatlz::Params def_via_init{};
        assert(bulatlz::init_default_params(def_via_init, BULATLZ_CODEC_DEFLATE) == BULATLZ_OK);
        assert(std::memcmp(&def_via_init, &def, sizeof(bulatlz::Params)) == 0);
    }
    assert(def.codec == BULATLZ_CODEC_DEFLATE);
    assert(def.pass == BULATLZ_PASS_ENCODE);
    assert(def.isa == BULATLZ_ISA_AUTO);
    assert(def.dict_size == 32768u);
    assert(def.block_size == 131072u);
    assert(def.min_match_len == 3u);
    assert(def.max_match_len == 258u);
    assert(def.chain_len == 8u);
    assert(def.fast_match_len == 32u);
    assert(def.parser_k == 3u);
    assert(def.content_checksum == 0u);
    assert(def.ht3_bits == 13u);

    const bulatlz::Params zdef = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
    {
        bulatlz::Params zdef_via_init{};
        assert(bulatlz::init_default_params(zdef_via_init, BULATLZ_CODEC_ZSTD) == BULATLZ_OK);
        assert(std::memcmp(&zdef_via_init, &zdef, sizeof(bulatlz::Params)) == 0);
    }
    assert(zdef.codec == BULATLZ_CODEC_ZSTD);
    assert(zdef.pass == BULATLZ_PASS_ENCODE);
    assert(zdef.isa == BULATLZ_ISA_AUTO);
    assert(zdef.dict_size == (1u << 20));
    assert(zdef.block_size == 131072u);
    assert(zdef.min_match_len == 3u);
    assert(zdef.max_match_len == 256u);
    assert(zdef.chain_len == 8u);
    assert(zdef.fast_match_len == 32u);
    assert(zdef.parser_k == 2u);
    assert(zdef.content_checksum == 0u);
    assert(zdef.ht3_bits == 14u);

    // Level bounds and bulatlz_params_init_level() / bulatlz::level_params()
    assert(bulatlz_min_level() == BULATLZ_MIN_LEVEL && BULATLZ_MIN_LEVEL == 8);
    assert(bulatlz_max_level() == BULATLZ_MAX_LEVEL && BULATLZ_MAX_LEVEL == 15);
    assert(bulatlz_default_level() == BULATLZ_DEFAULT_LEVEL && BULATLZ_DEFAULT_LEVEL == 15);
    assert(bulatlz::min_level() == BULATLZ_MIN_LEVEL);
    assert(bulatlz::max_level() == BULATLZ_MAX_LEVEL);
    assert(bulatlz::default_level() == BULATLZ_DEFAULT_LEVEL);

    assert(bulatlz_params_init_level(nullptr, BULATLZ_CODEC_ZSTD, 10, BULATLZ_CONTENTSIZE_UNKNOWN)
           == BULATLZ_ERR_INVALID_ARG);
    {
        bulatlz::Params lp{};
        lp.max_match_len = 512u;
        assert(bulatlz_params_init_level(&lp, static_cast<bulatlz_codec>(0), 10, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_PARAM);
        assert(lp.codec == 0u && lp.max_match_len == 0u);

        lp.max_match_len = 512u;
        assert(bulatlz_params_init_level(&lp, static_cast<bulatlz_codec>(3), 10, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_PARAM);
        assert(lp.codec == 0u && lp.max_match_len == 0u);

        for (int bad_lvl : {-1, 1, 7, 16, 22, 99}) {
            lp.max_match_len = 512u;
            assert(bulatlz::init_level_params(lp, BULATLZ_CODEC_ZSTD, bad_lvl) == BULATLZ_ERR_INVALID_PARAM);
            assert(lp.codec == 0u && lp.max_match_len == 0u);
            const bulatlz::Params zero_lp = bulatlz::level_params(BULATLZ_CODEC_ZSTD, bad_lvl);
            assert(zero_lp.codec == 0u && zero_lp.max_match_len == 0u);
        }
    }

    // level == 0 resolves to BULATLZ_DEFAULT_LEVEL (15); 64-bit sizes >= 4 GiB do not truncate to 0
    for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
        const bulatlz::Params p_unk_c = bulatlz::level_params(codec, BULATLZ_DEFAULT_LEVEL, BULATLZ_CONTENTSIZE_UNKNOWN);
        const bulatlz::Params p_unk_k = bulatlz::level_params(codec, BULATLZ_DEFAULT_LEVEL, bulatlz::kContentSizeUnknown);
        assert(std::memcmp(&p_unk_c, &p_unk_k, sizeof(bulatlz::Params)) == 0);
        for (uint64_t big_sz : {uint64_t{1} << 32, (uint64_t{5} << 30) + 123u, UINT64_MAX - 1u}) {
            const bulatlz::Params p_big = bulatlz::level_params(codec, BULATLZ_DEFAULT_LEVEL, big_sz);
            assert(std::memcmp(&p_big, &p_unk_c, sizeof(bulatlz::Params)) == 0);
            assert(p_big.dict_size > 1u && p_big.hash_bits > 1u);
        }
        for (uint64_t sz : {uint64_t{0u}, uint64_t{10240u}, uint64_t{1} << 32, BULATLZ_CONTENTSIZE_UNKNOWN}) {
            const bulatlz::Params p0  = bulatlz::level_params(codec, 0, sz);
            const bulatlz::Params p15 = bulatlz::level_params(codec, BULATLZ_DEFAULT_LEVEL, sz);
            assert(std::memcmp(&p0, &p15, sizeof(bulatlz::Params)) == 0);
        }
    }

    // Full calibrated level tables 8..15 for Zstd and DEFLATE
    {
        struct ExpectedLevel {
            int      level;
            uint32_t dict;
            uint32_t chain;
            uint32_t hash_bits;
            uint64_t table_bytes;
        };
        const ExpectedLevel zstd_levels[8] = {
            { 8, 2u << 20,  8u, 16u,  4ULL << 20},
            { 9, 4u << 20,  8u, 17u,  8ULL << 20},
            {10, 4u << 20,  8u, 18u, 16ULL << 20},
            {11, 4u << 20, 16u, 17u, 16ULL << 20},
            {12, 4u << 20, 16u, 18u, 32ULL << 20},
            {13, 4u << 20, 16u, 18u, 32ULL << 20},
            {14, 4u << 20, 32u, 17u, 32ULL << 20},
            {15, 4u << 20, 32u, 18u, 64ULL << 20},
        };
        for (const ExpectedLevel& e : zstd_levels) {
            for (uint64_t sz : {BULATLZ_CONTENTSIZE_UNKNOWN, uint64_t{100u << 20}, uint64_t{1} << 32}) {
                bulatlz::Params p{};
                assert(bulatlz::init_level_params(p, BULATLZ_CODEC_ZSTD, e.level, sz) == BULATLZ_OK);
                assert(p.codec == BULATLZ_CODEC_ZSTD);
                assert(p.pass == BULATLZ_PASS_ENCODE);
                assert(p.isa == BULATLZ_ISA_AUTO);
                assert(p.dict_size == e.dict);
                assert(p.chain_len == e.chain);
                assert(p.hash_bits == e.hash_bits);
                assert(((uint64_t{1} << p.hash_bits) * p.chain_len * 8u) == e.table_bytes);
                assert(p.min_match_len == 3u);
                assert(p.max_match_len == 256u);
                assert(p.block_size == 131072u);
                assert(p.fast_match_len == 32u);
                assert(p.parser_k == ((e.chain == 8u) ? 2u : 3u));
                assert(p.content_checksum == 0u);
                assert(p.ht3_bits == 14u);
            }
        }

        const ExpectedLevel def_levels[8] = {
            { 8, 32768u,  8u, 11u, 128ULL << 10},
            { 9, 32768u,  8u, 11u, 128ULL << 10},
            {10, 32768u,  8u, 12u, 256ULL << 10},
            {11, 32768u, 16u, 11u, 256ULL << 10},
            {12, 32768u, 16u, 11u, 256ULL << 10},
            {13, 32768u, 16u, 12u, 512ULL << 10},
            {14, 32768u, 32u, 11u, 512ULL << 10},
            {15, 32768u, 32u, 11u, 512ULL << 10},
        };
        for (const ExpectedLevel& e : def_levels) {
            for (uint64_t sz : {BULATLZ_CONTENTSIZE_UNKNOWN, uint64_t{100000u}, uint64_t{1} << 32}) {
                bulatlz::Params p{};
                assert(bulatlz::init_level_params(p, BULATLZ_CODEC_DEFLATE, e.level, sz) == BULATLZ_OK);
                assert(p.codec == BULATLZ_CODEC_DEFLATE);
                assert(p.pass == BULATLZ_PASS_ENCODE);
                assert(p.isa == BULATLZ_ISA_AUTO);
                assert(p.dict_size == e.dict);
                assert(p.chain_len == e.chain);
                assert(p.hash_bits == e.hash_bits);
                assert(((uint64_t{1} << p.hash_bits) * p.chain_len * 8u) == e.table_bytes);
                assert(p.min_match_len == 3u);
                assert(p.max_match_len == 258u);
                assert(p.block_size == 131072u);
                assert(p.fast_match_len == 32u);
                assert(p.parser_k == 3u);
                assert(p.content_checksum == 0u);
                assert(p.ht3_bits == 13u);
            }
        }
    }

    // Small-input downsizing in bulatlz::level_params() (incl. Zstd ht3_bits thresholds)
    {
        const bulatlz::Params z0 = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, 0u);
        assert(z0.dict_size == 1u && z0.hash_bits == 1u && z0.ht3_bits == 1u);

        const bulatlz::Params z1 = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, 1u);
        assert(z1.dict_size == 1u && z1.hash_bits == 6u && z1.ht3_bits == 10u);

        const bulatlz::Params z10k = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, 10240u);
        assert(z10k.dict_size == 10240u && z10k.hash_bits == 10u && z10k.ht3_bits == 14u);

        const bulatlz::Params z1m = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, 1u << 20);
        assert(z1m.dict_size == (1u << 20) && z1m.hash_bits == 16u && z1m.ht3_bits == 14u);

        const bulatlz::Params z4m = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, 4u << 20);
        assert(z4m.dict_size == (4u << 20) && z4m.hash_bits == 18u && z4m.ht3_bits == 14u);

        const bulatlz::Params z8_100 = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 8, 100u);
        assert(z8_100.dict_size == 100u && z8_100.hash_bits == 5u && z8_100.ht3_bits == 10u);

        const bulatlz::Params z8_2m = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 8, 2u << 20);
        assert(z8_2m.dict_size == (2u << 20) && z8_2m.hash_bits == 16u && z8_2m.ht3_bits == 14u);

        struct Ht3Threshold { uint64_t sz; uint32_t exp_zstd; uint32_t exp_deflate; };
        const Ht3Threshold ht3_cases[] = {
            {0u, 1u, 1u}, {1u, 10u, 10u}, {1024u, 10u, 10u}, {1025u, 11u, 11u}, {2048u, 11u, 11u},
            {2049u, 12u, 12u}, {4096u, 12u, 12u}, {4097u, 13u, 13u}, {8192u, 13u, 13u},
            {8193u, 14u, 13u}, {16383u, 14u, 13u}, {16384u, 14u, 13u}, {100000u, 14u, 13u},
            {BULATLZ_CONTENTSIZE_UNKNOWN, 14u, 13u},
        };
        for (size_t i = 0u; i < sizeof(ht3_cases) / sizeof(ht3_cases[0]); ++i) {
            assert(bulatlz::level_params(BULATLZ_CODEC_ZSTD, 8, ht3_cases[i].sz).ht3_bits == ht3_cases[i].exp_zstd);
            assert(bulatlz::level_params(BULATLZ_CODEC_ZSTD, 15, ht3_cases[i].sz).ht3_bits == ht3_cases[i].exp_zstd);
            assert(bulatlz::level_params(BULATLZ_CODEC_DEFLATE, 8, ht3_cases[i].sz).ht3_bits == ht3_cases[i].exp_deflate);
            assert(bulatlz::level_params(BULATLZ_CODEC_DEFLATE, 15, ht3_cases[i].sz).ht3_bits == ht3_cases[i].exp_deflate);
        }

        const bulatlz::Params d0 = bulatlz::level_params(BULATLZ_CODEC_DEFLATE, 15, 0u);
        assert(d0.dict_size == 1u && d0.hash_bits == 1u && d0.ht3_bits == 1u);

        const bulatlz::Params d4k = bulatlz::level_params(BULATLZ_CODEC_DEFLATE, 15, 4096u);
        assert(d4k.dict_size == 4096u && d4k.hash_bits == 8u && d4k.ht3_bits == 12u);

        const bulatlz::Params d32k = bulatlz::level_params(BULATLZ_CODEC_DEFLATE, 15, 32768u);
        assert(d32k.dict_size == 32768u && d32k.hash_bits == 11u && d32k.ht3_bits == 13u);
    }

    // compress_bound() and overflow guards
    assert(bulatlz_compress_bound(nullptr, 1024u) == 0u);
    {
        bulatlz::Params dp{};
        dp.codec = BULATLZ_CODEC_DEFLATE;
        assert(bulatlz::compress_bound(dp, 0u) > 0u);
        assert(bulatlz::compress_bound(dp, 1024u) == bulatlz::compress_bound(def, 1024u));
        dp.block_size = 16u;
        assert(bulatlz::compress_bound(dp, 1024u) > 1024u);
        dp.pass = BULATLZ_PASS_CANDIDATES;
        assert(bulatlz::compress_bound(dp, 1024u) > 1024u);
        dp.block_size = (1u << 22) - 2u;
        assert(bulatlz::compress_bound(dp, 1024u) > 0u);
        dp.block_size = (1u << 22) - 1u;
        assert(bulatlz::compress_bound(dp, 1024u) == 0u);
        dp.block_size = UINT32_MAX;
        assert(bulatlz::compress_bound(dp, 1024u) == 0u);

        bulatlz::Params zp{};
        zp.codec = BULATLZ_CODEC_ZSTD;
        assert(bulatlz::compress_bound(zp, 0u) > 0u);
        assert(bulatlz::compress_bound(zp, 1024u) == bulatlz::compress_bound(zdef, 1024u));
        zp.block_size = 16u;
        assert(bulatlz::compress_bound(zp, 1024u) > 1024u);
        zp.pass = BULATLZ_PASS_CANDIDATES;
        assert(bulatlz::compress_bound(zp, 1024u) > 1024u);
        zp.block_size = 131072u;
        assert(bulatlz::compress_bound(zp, 1024u) > 0u);
        zp.block_size = 131073u;
        assert(bulatlz::compress_bound(zp, 1024u) == 0u);
        zp.block_size = UINT32_MAX;
        assert(bulatlz::compress_bound(zp, 1024u) == 0u);

        bulatlz::Params bad_p{};
        assert(bulatlz::compress_bound(bad_p, 1024u) == 0u);
        bad_p.codec = 3u;
        assert(bulatlz::compress_bound(bad_p, 1024u) == 0u);

        bulatlz::Params d_ovf{};
        d_ovf.codec = BULATLZ_CODEC_DEFLATE;
        assert(bulatlz::compress_bound(d_ovf, SIZE_MAX) == 0u);
        d_ovf.block_size = 1u;
        assert(bulatlz::compress_bound(d_ovf, SIZE_MAX - 1u) == 0u);
        assert(bulatlz::compress_bound(d_ovf, (SIZE_MAX / 4u) + 1u) == 0u);

        bulatlz::Params z_ovf{};
        z_ovf.codec = BULATLZ_CODEC_ZSTD;
        assert(bulatlz::compress_bound(z_ovf, SIZE_MAX) == 0u);
        z_ovf.block_size = 1u;
        assert(bulatlz::compress_bound(z_ovf, SIZE_MAX - 1u) == 0u);
        assert(bulatlz::compress_bound(z_ovf, (SIZE_MAX / 4u) + 1u) == 0u);
    }

    // recommended_input_overrun() contracts
    assert(bulatlz_recommended_input_overrun(nullptr) == 0u);
    {
        bulatlz::Params zero_p{};
        assert(bulatlz::recommended_input_overrun(zero_p) == 0u);
        zero_p.max_match_len = 512u;
        assert(bulatlz::recommended_input_overrun(zero_p) == 0u);
        bulatlz::Params bad_p = def;
        bad_p.codec           = 3u;
        assert(bulatlz::recommended_input_overrun(bad_p) == 0u);
    }
    assert(bulatlz::recommended_input_overrun(def) == 128u);
    assert(bulatlz::recommended_input_overrun(zdef) == 128u);
    {
        bulatlz::Params max_p = zdef;
        max_p.max_match_len   = UINT32_MAX;
        assert(bulatlz::recommended_input_overrun(max_p) == 128u);
    }

    // Stateless bulatlz_zstd_write_frame_header() contracts (ISA-independent; works even when ASM=OFF)
    {
        uint8_t hdr[BULATLZ_ZSTD_FRAME_HEADER_MAX]{};
        size_t  hdr_sz = 99u;

        assert(bulatlz_zstd_write_frame_header(nullptr, 0u, hdr, sizeof(hdr), &hdr_sz) == BULATLZ_ERR_INVALID_ARG);
        assert(hdr_sz == 0u);
        assert(bulatlz_zstd_write_frame_header(&zdef, 0u, hdr, sizeof(hdr), nullptr) == BULATLZ_ERR_INVALID_ARG);
        hdr_sz = 99u;
        assert(bulatlz_zstd_write_frame_header(&zdef, 0u, nullptr, 8u, &hdr_sz) == BULATLZ_ERR_INVALID_ARG);
        assert(hdr_sz == 0u);

        assert(bulatlz::zstd_write_frame_header(def, 1024u, hdr, sizeof(hdr), hdr_sz) == BULATLZ_ERR_INVALID_PARAM);
        bulatlz::Params bad = zdef;
        bad.dict_size       = (1u << 31) + 1u;
        assert(bulatlz::zstd_write_frame_header(bad, 1024u, hdr, sizeof(hdr), hdr_sz) == BULATLZ_ERR_INVALID_PARAM);
        bad                 = zdef;
        bad.block_size      = 131073u;
        assert(bulatlz::zstd_write_frame_header(bad, 1024u, hdr, sizeof(hdr), hdr_sz) == BULATLZ_ERR_INVALID_PARAM);
        bad                 = zdef;
        bad.content_checksum = 2u;
        assert(bulatlz::zstd_write_frame_header(bad, 1024u, hdr, sizeof(hdr), hdr_sz) == BULATLZ_ERR_INVALID_PARAM);

        // Tight capacity & valid sizes across 0, 100, 1000, 100000, >4 GiB, and UNKNOWN
        assert(bulatlz::zstd_write_frame_header(zdef, 0u, hdr, 0u, hdr_sz) == BULATLZ_ERR_DST_TOO_SMALL);
        assert(bulatlz::zstd_write_frame_header(zdef, 0u, hdr, 5u, hdr_sz) == BULATLZ_ERR_DST_TOO_SMALL);
        assert(bulatlz::zstd_write_frame_header(zdef, 0u, hdr, 6u, hdr_sz) == BULATLZ_OK && hdr_sz == 6u);
        assert(bulatlz::zstd_write_frame_header(zdef, BULATLZ_CONTENTSIZE_UNKNOWN, hdr, sizeof(hdr), hdr_sz)
               == BULATLZ_OK && hdr_sz == 6u);
        const uint64_t big5g = (uint64_t{5u} << 30) + 123u;
        assert(bulatlz::zstd_write_frame_header(zdef, big5g, hdr, 13u, hdr_sz) == BULATLZ_ERR_DST_TOO_SMALL);
        assert(bulatlz::zstd_write_frame_header(zdef, big5g, hdr, sizeof(hdr), hdr_sz) == BULATLZ_OK && hdr_sz == 14u);
        assert(hdr[0] == 0x28u && hdr[1] == 0xB5u && hdr[2] == 0x2Fu && hdr[3] == 0xFDu);
    }

    // Incremental XXH64 contracts (NULL safety, empty vector, streaming == one-shot, non-destructive digest)
    {
        bulatlz_xxh64_init(nullptr);
        bulatlz_xxh64_update(nullptr, "abc", 3u);
        assert(bulatlz_xxh64_digest(nullptr) == 0u);

        bulatlz::Xxh64 h0;
        // Official XXH64("", 0, seed=0) = 0xEF46DB3751D8E999ULL
        assert(h0.digest() == 0xEF46DB3751D8E999ULL);
        assert(h0.digest() == 0xEF46DB3751D8E999ULL); // non-destructive
        h0.update(nullptr, 0u);
        assert(h0.digest() == 0xEF46DB3751D8E999ULL);

        const std::vector<uint8_t> msg = make_text_like(10000u, 0x99887766ULL);
        bulatlz::Xxh64             one_shot;
        one_shot.update(msg.data(), msg.size());

        bulatlz::Xxh64 streamed;
        size_t         pos = 0u;
        size_t         step = 1u;
        while (pos < msg.size()) {
            const size_t take = (msg.size() - pos > step) ? step : (msg.size() - pos);
            streamed.update(msg.data() + pos, take);
            (void)streamed.digest(); // intermediate digest must not corrupt state
            pos += take;
            step = (step * 7u) % 257u + 1u;
        }
        assert(streamed.digest() == one_shot.digest());
        uint8_t cksum[BULATLZ_ZSTD_CHECKSUM_SIZE]{};
        streamed.write_zstd_checksum(cksum);
        const uint32_t le = static_cast<uint32_t>(cksum[0]) |
                            (static_cast<uint32_t>(cksum[1]) << 8) |
                            (static_cast<uint32_t>(cksum[2]) << 16) |
                            (static_cast<uint32_t>(cksum[3]) << 24);
        assert(le == one_shot.zstd_checksum());
        streamed.write_zstd_checksum(nullptr); // safe no-op
        streamed.reset();
        assert(streamed.digest() == 0xEF46DB3751D8E999ULL);
    }

#ifdef BULATLZ_HAS_ASM
    const bulatlz_isa detected_isa = bulatlz::detect_isa();
    assert(detected_isa == BULATLZ_ISA_X86_64_V3 || detected_isa == BULATLZ_ISA_NONE);
#else
    assert(bulatlz::detect_isa() == BULATLZ_ISA_NONE);
#endif
}

void test_error_codes(bool has_v3) {
    size_t  out_size  = 123u;
    uint8_t dummy[16]{};

    assert(bulatlz_cctx_prepare(nullptr, nullptr, 0u) == BULATLZ_ERR_INVALID_ARG);
    assert(bulatlz_compress_begin(nullptr, nullptr, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
           == BULATLZ_ERR_INVALID_ARG);
    assert(bulatlz_compress_chunk(nullptr, dummy, 0u, 0u, 0u, dummy, sizeof(dummy), &out_size,
                                  BULATLZ_END_CONTINUE, nullptr)
           == BULATLZ_ERR_INVALID_ARG);
    assert(out_size == 0u);
    out_size = 123u;
    assert(bulatlz_compress(nullptr, nullptr, dummy, 0u, 0u, dummy, sizeof(dummy), &out_size, nullptr)
           == BULATLZ_ERR_INVALID_ARG);
    assert(out_size == 0u);

    bulatlz::Compressor cctx;
    assert(cctx.valid());

    // Calling compress_chunk on an IDLE context returns BULATLZ_ERR_INVALID_STATE
    {
        out_size = 55u;
        bulatlz::Stats st{};
        st.compressed_size = 77u;
        assert(cctx.compress_chunk(dummy, 0u, 0u, 0u, dummy, sizeof(dummy), out_size, BULATLZ_END_CONTINUE, &st)
               == BULATLZ_ERR_INVALID_STATE);
        assert(out_size == 0u && st.compressed_size == 0u);
        assert(std::strlen(cctx.error_message()) > 0u);
        cctx.reset();
        assert(std::strcmp(cctx.error_message(), "") == 0);
    }

    // Moved-from / null-cctx Compressor reports BULATLZ_ERR_NOMEM cleanly
    {
        bulatlz::Compressor src_comp;
        assert(src_comp.valid());
        bulatlz::Compressor moved_to(std::move(src_comp));
        assert(moved_to.valid());
        assert(!src_comp.valid());
        assert(!static_cast<bool>(src_comp));
        src_comp.reset(); // safe no-op
        bulatlz::CctxInfo empty_info{};
        std::memset(&empty_info, 0xA5, sizeof(empty_info));
        size_t            oom_out = 777u;
        bulatlz::Stats    oom_stats{};
        oom_stats.compressed_size = 999u;
        assert(src_comp.prepare(bulatlz::default_params(BULATLZ_CODEC_DEFLATE)) == BULATLZ_ERR_NOMEM);
        assert(src_comp.compress_begin(bulatlz::default_params(BULATLZ_CODEC_DEFLATE)) == BULATLZ_ERR_NOMEM);
        assert(src_comp.compress_chunk(dummy, 0u, 0u, 0u, dummy, sizeof(dummy), oom_out,
                                       BULATLZ_END_CONTINUE, &oom_stats)
               == BULATLZ_ERR_NOMEM);
        assert(oom_out == 0u && oom_stats.compressed_size == 0u);
        assert(src_comp.get_info(empty_info) == BULATLZ_ERR_NOMEM);
        assert(empty_info.hash_table_bytes == 0u && empty_info.hash_table_rows == 0u &&
               empty_info.hash_bits == 0u && empty_info.pass1_prefetch == 0u &&
               empty_info.batch_cand_cap == 0u && empty_info.ht3_bits == 0u &&
               empty_info.ht3_table_bytes == 0u);
        oom_out                   = 777u;
        oom_stats.compressed_size = 999u;
        assert(src_comp.compress(bulatlz::default_params(BULATLZ_CODEC_DEFLATE), dummy, 0u, 0u, dummy, sizeof(dummy),
                                 oom_out, &oom_stats)
               == BULATLZ_ERR_NOMEM);
        assert(oom_out == 0u);
        assert(oom_stats.compressed_size == 0u);
        oom_out = 888u;
        assert(src_comp.compress(bulatlz::default_params(BULATLZ_CODEC_ZSTD), dummy, 0u, 0u, dummy, sizeof(dummy),
                                 oom_out)
               == BULATLZ_ERR_NOMEM);
        assert(oom_out == 0u);
        assert(std::strlen(src_comp.error_message()) > 0u);
    }

    // Query info before prepare/begin/compress -> INVALID_STATE (zeroes out_info); NULL out_info -> INVALID_ARG
    bulatlz::CctxInfo info{};
    std::memset(&info, 0xA5, sizeof(info));
    assert(cctx.get_info(info) == BULATLZ_ERR_INVALID_STATE);
    assert(info.hash_table_bytes == 0u && info.hash_table_rows == 0u && info.hash_bits == 0u &&
           info.pass1_prefetch == 0u && info.batch_cand_cap == 0u &&
           info.ht3_bits == 0u && info.ht3_table_bytes == 0u);
    assert(bulatlz_cctx_get_info(cctx.raw(), nullptr) == BULATLZ_ERR_INVALID_ARG);

    // NULL params -> INVALID_ARG
    {
        bulatlz::Stats null_stats{};
        null_stats.compressed_size = 77u;
        out_size                   = 99u;
        assert(bulatlz_cctx_prepare(cctx.raw(), nullptr, 0u) == BULATLZ_ERR_INVALID_ARG);
        assert(std::strlen(cctx.error_message()) > 0u);
        assert(bulatlz_compress_begin(cctx.raw(), nullptr, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_INVALID_ARG);
        assert(std::strlen(cctx.error_message()) > 0u);
        assert(bulatlz_compress(cctx.raw(), nullptr, dummy, 0u, 0u, dummy, sizeof(dummy), &out_size, &null_stats)
               == BULATLZ_ERR_INVALID_ARG);
        assert(out_size == 0u);
        assert(null_stats.compressed_size == 0u);
        assert(std::strlen(cctx.error_message()) > 0u);
    }

    // Zero-initialized params (codec == 0), unknown codec, unknown flags, and RAW_BLOCKS on DEFLATE
    bulatlz::Params zero_params{};
    assert(cctx.prepare(zero_params) == BULATLZ_ERR_INVALID_PARAM);
    assert(std::strlen(cctx.error_message()) > 0u);
    assert(cctx.compress_begin(zero_params) == BULATLZ_ERR_INVALID_PARAM);
    assert(std::strlen(cctx.error_message()) > 0u);
    assert(cctx.compress(zero_params, dummy, 0u, 0u, dummy, sizeof(dummy), out_size) == BULATLZ_ERR_INVALID_PARAM);
    assert(std::strlen(cctx.error_message()) > 0u);

    bulatlz::Params bad_codec = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
    bad_codec.codec           = 3u;
    assert(cctx.prepare(bad_codec) == BULATLZ_ERR_INVALID_PARAM);
    assert(cctx.compress_begin(bad_codec) == BULATLZ_ERR_INVALID_PARAM);
    assert(cctx.compress(bad_codec, dummy, 0u, 0u, dummy, sizeof(dummy), out_size) == BULATLZ_ERR_INVALID_PARAM);
    bad_codec.codec = UINT32_MAX;
    assert(cctx.prepare(bad_codec) == BULATLZ_ERR_INVALID_PARAM);

    assert(cctx.compress_begin(bulatlz::default_params(BULATLZ_CODEC_DEFLATE),
                               BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_RAW_BLOCKS)
           == BULATLZ_ERR_INVALID_PARAM);
    assert(cctx.compress_begin(bulatlz::default_params(BULATLZ_CODEC_ZSTD),
                               BULATLZ_CONTENTSIZE_UNKNOWN, 1u << 1)
           == BULATLZ_ERR_INVALID_PARAM);
    assert(cctx.compress_begin(bulatlz::default_params(BULATLZ_CODEC_ZSTD),
                               BULATLZ_CONTENTSIZE_UNKNOWN, 0xFFFFFFFFu)
           == BULATLZ_ERR_INVALID_PARAM);

    // Explicit ISA validation (works identically in ASM=ON and ASM=OFF builds)
    for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
        bulatlz::Params p_none = bulatlz::default_params(codec);
        p_none.isa             = BULATLZ_ISA_NONE;
        assert(cctx.prepare(p_none) == BULATLZ_ERR_UNSUPPORTED);
        assert(std::strlen(cctx.error_message()) > 0);
        assert(cctx.compress_begin(p_none) == BULATLZ_ERR_UNSUPPORTED);
        assert(std::strlen(cctx.error_message()) > 0);
        assert(cctx.compress(p_none, nullptr, 0u, 0u, dummy, sizeof(dummy), out_size)
               == BULATLZ_ERR_UNSUPPORTED);
        assert(std::strlen(cctx.error_message()) > 0);

        bulatlz::Params p_bad_isa = bulatlz::default_params(codec);
        p_bad_isa.isa             = 3u;
        assert(cctx.prepare(p_bad_isa) == BULATLZ_ERR_INVALID_PARAM);
        assert(std::strlen(cctx.error_message()) > 0);
        assert(cctx.compress_begin(p_bad_isa) == BULATLZ_ERR_INVALID_PARAM);
        assert(std::strlen(cctx.error_message()) > 0);
        assert(cctx.compress(p_bad_isa, nullptr, 0u, 0u, dummy, sizeof(dummy), out_size)
               == BULATLZ_ERR_INVALID_PARAM);
        assert(std::strlen(cctx.error_message()) > 0);
        p_bad_isa.isa = UINT32_MAX;
        assert(cctx.prepare(p_bad_isa) == BULATLZ_ERR_INVALID_PARAM);
    }

    if (has_v3) {
        // Invalid parameter values (DEFLATE & ZSTD)
        auto expect_invalid_param = [&](bulatlz_codec codec, void (*mutate)(bulatlz::Params&)) {
            bulatlz::Params p = bulatlz::default_params(codec);
            mutate(p);
            assert(cctx.prepare(p, 1024u) == BULATLZ_ERR_INVALID_PARAM);
            assert(std::strlen(cctx.error_message()) > 0u);
        };
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.block_size = 131073u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.dict_size = (1u << 31) + 1u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.min_match_len = 2u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.min_match_len = 6u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.content_checksum = 2u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.chain_len = 32u; p.hash_bits = 28u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.parser_k = 1u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.parser_k = 6u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.ht3_bits = UINT32_MAX; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.min_match_len = 4u; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.min_match_len = 5u; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.pass = BULATLZ_PASS_CANDIDATES; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_ZSTD,    [](bulatlz::Params& p) { p.pass = BULATLZ_PASS_MATCHES; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.content_checksum = 1u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.ht3_bits = UINT32_MAX; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.min_match_len = 4u; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.min_match_len = 5u; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.pass = BULATLZ_PASS_CANDIDATES; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.pass = BULATLZ_PASS_MATCHES; p.ht3_bits = 25u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.pass = 5u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.pass = UINT32_MAX; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.min_match_len = 2u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.min_match_len = 6u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.chain_len = 12u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.fast_match_len = 48u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.parser_k = 1u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.parser_k = 6u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.hash_bits = 30u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.chain_len = 16u; p.hash_bits = 29u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.chain_len = 32u; p.hash_bits = 28u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.fast_match_len = 64u; p.max_match_len = 32u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.dict_size = 65536u; });
        expect_invalid_param(BULATLZ_CODEC_DEFLATE, [](bulatlz::Params& p) { p.block_size = 1u << 23; });

        // BULATLZ_ERR_SRC_TOO_LARGE limits and UINT32_MAX max_match_len (via prepare() with minimal hash_bits)
        {
            bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            zp.hash_bits       = 1u;
            zp.max_match_len   = UINT32_MAX;
            const size_t z_max = static_cast<size_t>(UINT32_MAX) - 1u;
            assert(cctx.prepare(zp, z_max) == BULATLZ_OK);
            assert(cctx.prepare(zp, z_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);
            assert(std::strlen(cctx.error_message()) > 0u);
            assert(cctx.prepare(zp, SIZE_MAX) == BULATLZ_ERR_SRC_TOO_LARGE);
            assert(std::strlen(cctx.error_message()) > 0u);

            zp.min_match_len = 5u;
            assert(cctx.prepare(zp, z_max) == BULATLZ_OK);
            assert(cctx.prepare(zp, z_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);

            const size_t d_max = size_t{1u} << 31;
            zp.min_match_len   = 4u;
            assert(cctx.prepare(zp, d_max) == BULATLZ_OK);
            assert(cctx.prepare(zp, d_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);

            bulatlz::Params dp = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
            dp.hash_bits       = 1u;
            dp.max_match_len   = UINT32_MAX;
            // DEFLATE N=3 uses Pass 1 N=4 (2 GiB limit)
            assert(dp.min_match_len == 3u);
            assert(cctx.prepare(dp, d_max) == BULATLZ_OK);
            assert(cctx.prepare(dp, d_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);
            assert(std::strlen(cctx.error_message()) > 0u);

            dp.min_match_len = 4u;
            assert(cctx.prepare(dp, d_max) == BULATLZ_OK);
            assert(cctx.prepare(dp, d_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);

            dp.min_match_len = 5u;
            assert(cctx.prepare(dp, z_max) == BULATLZ_OK);
            assert(cctx.prepare(dp, z_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);

            dp.min_match_len  = 3u;
            dp.fast_match_len = 64u;
            assert(cctx.prepare(dp, d_max) == BULATLZ_OK);
            assert(cctx.prepare(dp, d_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);

            dp.pass = BULATLZ_PASS_CANDIDATES;
            assert(cctx.prepare(dp, d_max) == BULATLZ_OK);
            assert(cctx.prepare(dp, d_max + 1u) == BULATLZ_ERR_SRC_TOO_LARGE);
            assert(std::strlen(cctx.error_message()) > 0u);
        }

        // Invalid arguments, optional src_overrun == 0, and tight dst_cap on compress() (both codecs)
        for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
            bulatlz::Params p      = bulatlz::default_params(codec);
            const size_t    rec_ov = bulatlz::recommended_input_overrun(p);
            assert(rec_ov == 128u);
            assert(cctx.compress(p, nullptr, 16u, rec_ov, dummy, sizeof(dummy), out_size)
                   == BULATLZ_ERR_INVALID_ARG);
            assert(cctx.compress(p, nullptr, 16u, dummy, sizeof(dummy), out_size)
                   == BULATLZ_ERR_INVALID_ARG);
            {
                std::vector<uint8_t> small_dst(bulatlz::compress_bound(p, sizeof(dummy)));
                size_t               small_out = 0u;
                assert(cctx.compress(p, dummy, sizeof(dummy), 0u, small_dst.data(), small_dst.size(), small_out)
                       == BULATLZ_OK);
                assert(small_out > 0u);
                size_t small_out2 = 0u;
                assert(cctx.compress(p, dummy, sizeof(dummy), small_dst.data(), small_dst.size(), small_out2)
                       == BULATLZ_OK);
                assert(small_out2 == small_out);
            }
            assert(bulatlz_compress(cctx.raw(), &p, nullptr, 0u, 0u, dummy, sizeof(dummy), nullptr, nullptr)
                   == BULATLZ_ERR_INVALID_ARG);
            assert(cctx.compress(p, nullptr, 0u, 0u, nullptr, sizeof(dummy), out_size) == BULATLZ_ERR_INVALID_ARG);
            assert(cctx.compress(p, nullptr, 0u, 0u, dummy, 0u, out_size) == BULATLZ_ERR_DST_TOO_SMALL);
            if (codec == BULATLZ_CODEC_ZSTD) {
                assert(cctx.compress(p, nullptr, 0u, 0u, dummy, 4u, out_size) == BULATLZ_ERR_DST_TOO_SMALL);
            }
            assert(out_size == 0u);

            // Single-shot pointer address-space overflow is rejected before hash-table allocation
            // (verify on a fresh Compressor with hash_bits = 24 that get_info() stays INVALID_STATE).
            {
                bulatlz::Compressor fresh_ovf;
                bulatlz::Params     ovf_p = bulatlz::default_params(codec);
                ovf_p.hash_bits           = 24u;
                const uint8_t* const hi   = reinterpret_cast<const uint8_t*>(
                    std::numeric_limits<uintptr_t>::max() - uintptr_t{16u});
                size_t         ovf_out = 99u;
                bulatlz::Stats ovf_st{};
                ovf_st.compressed_size = 77u;
                assert(fresh_ovf.compress(ovf_p, hi, 64u, 0u, dummy, sizeof(dummy), ovf_out, &ovf_st)
                       == BULATLZ_ERR_INVALID_ARG);
                assert(ovf_out == 0u && ovf_st.compressed_size == 0u);
                assert(std::strlen(fresh_ovf.error_message()) > 0u);
                bulatlz::CctxInfo ovf_info{};
                assert(fresh_ovf.get_info(ovf_info) == BULATLZ_ERR_INVALID_STATE);
            }
        }

        // Multi-step lifecycle & error contracts: IDLE/ACTIVE, reset, auto-reset, pledged_src_size,
        // prefix_size > total_history, recoverable pre-exec vs fatal mid-exec errors, single-shot isolation.
        for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
            bulatlz::Params p = bulatlz::default_params(codec);
            p.hash_bits       = 10u;
            const size_t ov   = bulatlz::recommended_input_overrun(p);

            const std::vector<uint8_t> data = make_text_like(4096u, (codec == BULATLZ_CODEC_ZSTD) ? 551u : 552u);
            std::vector<uint8_t>       buf(data.size() + ov, 0xAAu);
            std::memcpy(buf.data(), data.data(), data.size());

            const size_t         dst_cap = bulatlz::compress_bound(p, data.size());
            std::vector<uint8_t> dst(dst_cap);
            std::vector<uint8_t> ref_single(dst_cap);
            size_t               ref_sz = 0u;
            size_t               sz     = 0u;

            bulatlz::Compressor mctx;
            assert(mctx.compress(p, buf.data(), data.size(), ov, ref_single.data(), dst_cap, ref_sz) == BULATLZ_OK);

            // 1) Start session with exact pledged_src_size = 4096, verify all recoverable pre-execution errors
            //    keep the session ACTIVE and allow clean completion.
            assert(mctx.compress_begin(p, data.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);

            // Invalid end_op (3 stays within C++ enum representable range [0..3], avoiding UBSan enum UB)
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, dst.data(), dst_cap, sz,
                                       static_cast<bulatlz_end_op>(3))
                   == BULATLZ_ERR_INVALID_ARG);
            // NULL buf with non-zero src_size and address-space overflow (recoverable, keeps ACTIVE)
            assert(mctx.compress_chunk(nullptr, 0u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_ARG);
            assert(mctx.compress_chunk(buf.data(), SIZE_MAX - 16u, 64u, 0u, dst.data(), dst_cap, sz,
                                       BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_ARG);
            assert(mctx.compress_chunk(reinterpret_cast<const uint8_t*>(
                                           std::numeric_limits<uintptr_t>::max() - uintptr_t{16u}),
                                       0u, 64u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_ARG);
            // NULL out_size on Pass 4
            assert(bulatlz_compress_chunk(mctx.raw(), buf.data(), 0u, 2048u, ov, dst.data(), dst_cap, nullptr,
                                          BULATLZ_END_CONTINUE, nullptr)
                   == BULATLZ_ERR_INVALID_ARG);
            // NULL dst with non-zero dst_cap
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, nullptr, dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_ARG);
            // dst_cap == 0 when output is required -> recoverable DST_TOO_SMALL
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, dst.data(), 0u, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_DST_TOO_SMALL);
            // pledged_src_size mismatch: FINISH too early (2048 != 4096) or overflow (> 4096)
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_INVALID_STATE);
            assert(mctx.compress_chunk(buf.data(), 0u, 4097u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_INVALID_STATE);

            // Emit chunk 0 (2048 B, CONTINUE) - session is still intact after all errors above!
            std::vector<uint8_t> streamed;
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_OK);
            streamed.insert(streamed.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(sz));

            // Chunk 1: prefix_size > total_history (2049 > 2048) -> INVALID_ARG, session stays ACTIVE
            assert(mctx.compress_chunk(buf.data(), 2049u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_INVALID_ARG);
            // Chunk 1: pledged_src_size overflow (2048 + 2049 > 4096) or underflow on FINISH (2048 + 1000 != 4096)
            assert(mctx.compress_chunk(buf.data(), 2048u, 2049u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);
            assert(mctx.compress_chunk(buf.data(), 2048u, 1000u, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_INVALID_STATE);
            // Chunk 1: 0-byte CONTINUE is a clean no-op even with NULL dst / 0 dst_cap
            sz = 99u;
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, nullptr, 0u, sz, BULATLZ_END_CONTINUE) == BULATLZ_OK);
            assert(sz == 0u);
            // Chunk 1: 0-byte FLUSH with dst_cap == 0 -> DST_TOO_SMALL (recoverable) on DEFLATE, OK on Zstd
            sz = 99u;
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, nullptr, 0u, sz, BULATLZ_END_FLUSH)
                   == ((codec == BULATLZ_CODEC_DEFLATE) ? BULATLZ_ERR_DST_TOO_SMALL : BULATLZ_OK));
            assert(sz == 0u);
            if (codec == BULATLZ_CODEC_DEFLATE) {
                assert(std::strlen(mctx.error_message()) > 0u);
            }

            // Finish chunk 1 cleanly -> transitions ACTIVE -> IDLE
            assert(mctx.compress_chunk(buf.data(), 2048u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            streamed.insert(streamed.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(sz));
            assert(!streamed.empty());

            // Calling compress_chunk after FINISH returns BULATLZ_ERR_INVALID_STATE
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            // 2) Explicit reset() transitions ACTIVE -> IDLE
            assert(mctx.compress_begin(p) == BULATLZ_OK);
            mctx.reset();
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            // 3) Auto-reset on failing prepare(), failing compress_begin(), and single-shot compress() isolation
            bulatlz::Params bad_p = p;
            bad_p.parser_k        = 9u;

            assert(mctx.compress_begin(p) == BULATLZ_OK);
            assert(mctx.prepare(bad_p) == BULATLZ_ERR_INVALID_PARAM);
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            assert(mctx.compress_begin(p) == BULATLZ_OK);
            assert(mctx.compress_begin(bad_p) == BULATLZ_ERR_INVALID_PARAM);
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            // Abandoned ACTIVE session with dirty state -> single-shot compress() is bit-exact and leaves IDLE
            assert(mctx.compress_begin(p) == BULATLZ_OK);
            assert(mctx.compress_chunk(buf.data(), 0u, 2048u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_OK);
            assert(mctx.compress(p, buf.data(), data.size(), ov, dst.data(), dst_cap, sz) == BULATLZ_OK);
            assert(sz == ref_sz && std::memcmp(dst.data(), ref_single.data(), ref_sz) == 0);
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            // 4) Fatal mid-execution DST_TOO_SMALL (non-zero tight cap) transitions ACTIVE -> IDLE
            assert(mctx.compress_begin(p) == BULATLZ_OK);
            assert(mctx.compress_chunk(buf.data(), 0u, data.size(), ov, dst.data(), 1u, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_DST_TOO_SMALL);
            assert(sz == 0u);
            assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                   == BULATLZ_ERR_INVALID_STATE);

            // 5) SRC_TOO_LARGE on a single chunk preserves ACTIVE session intact
            assert(mctx.compress_begin(p) == BULATLZ_OK);
            const bool   uses_p1_n4  = (p.min_match_len == 4u)
                                    || (codec == BULATLZ_CODEC_DEFLATE && p.min_match_len == 3u);
            const size_t too_big_src = uses_p1_n4
                                           ? ((size_t{1u} << 31) + 1u)
                                           : static_cast<size_t>(UINT32_MAX);
            assert(mctx.compress_chunk(buf.data(), 0u, too_big_src, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_ERR_SRC_TOO_LARGE);
            // Session is still ACTIVE: finish cleanly!
            assert(mctx.compress_chunk(buf.data(), 0u, data.size(), ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                   == BULATLZ_OK);
            assert(sz > 0u);

            // 6) Zstd BULATLZ_STREAM_RAW_BLOCKS enforces pledged_src_size upper bound (recoverable)
            //    while still allowing a worker slice < pledged_src_size on FINISH.
            if (codec == BULATLZ_CODEC_ZSTD) {
                assert(mctx.compress_begin(p, 512u, BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
                assert(mctx.compress_chunk(buf.data(), 0u, 513u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                       == BULATLZ_ERR_INVALID_STATE);
                assert(mctx.compress_chunk(buf.data(), 0u, 2000u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                       == BULATLZ_ERR_INVALID_STATE);
                assert(mctx.compress_chunk(buf.data(), 0u, 300u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                       == BULATLZ_OK);
                assert(sz > 0u);
                assert(mctx.compress_chunk(buf.data(), 300u, 213u, ov, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                       == BULATLZ_ERR_INVALID_STATE);
                assert(mctx.compress_chunk(buf.data(), 300u, 100u, ov, dst.data(), dst_cap, sz, BULATLZ_END_FINISH)
                       == BULATLZ_OK);
                assert(sz > 0u);
                assert(mctx.compress_chunk(nullptr, 0u, 0u, 0u, dst.data(), dst_cap, sz, BULATLZ_END_CONTINUE)
                       == BULATLZ_ERR_INVALID_STATE);
            }
        }
    } else {
        for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
            const bulatlz::Params def_p = bulatlz::default_params(codec);
            assert(cctx.prepare(def_p) == BULATLZ_ERR_UNSUPPORTED);
            assert(std::strlen(cctx.error_message()) > 0);
            assert(cctx.compress_begin(def_p) == BULATLZ_ERR_UNSUPPORTED);
            assert(std::strlen(cctx.error_message()) > 0);
            assert(cctx.compress(def_p, nullptr, 0u, 0u, dummy, sizeof(dummy), out_size) == BULATLZ_ERR_UNSUPPORTED);

            bulatlz::Params v3_p = def_p;
            v3_p.isa             = BULATLZ_ISA_X86_64_V3;
            assert(cctx.prepare(v3_p) == BULATLZ_ERR_UNSUPPORTED);
            assert(cctx.compress_begin(v3_p) == BULATLZ_ERR_UNSUPPORTED);
            assert(cctx.compress(v3_p, nullptr, 0u, 0u, dummy, sizeof(dummy), out_size) == BULATLZ_ERR_UNSUPPORTED);
        }
    }
}

#ifdef BULATLZ_HAS_ASM
void test_diagnostic_passes_and_telemetry() {
    std::vector<uint8_t> payload = make_text_like(65536u, 999u);
    bulatlz::Params      p       = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
    p.block_size                 = 16384u;
    auto         padded          = make_padded(payload, p);
    const size_t ov              = padded.size() - payload.size();

    bulatlz::Compressor cctx;
    bulatlz::Stats      s1{}, s2{}, s3{}, s4{};

    // Pass 1 (dst == nullptr, out_size == nullptr allowed; DEFLATE N=3 uses Pass 1 N=4, D=2)
    p.pass = BULATLZ_PASS_CANDIDATES;
    assert(bulatlz_compress(cctx.raw(), &p, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &s1)
           == BULATLZ_OK);
    assert(s1.positions == payload.size() - 4u);
    assert(s1.batches > 0u);
    assert(s1.candidates > 0u);
    assert(s1.matches == 0u);
    assert(s1.blocks == 0u);
    {
        bulatlz::CctxInfo dinfo{};
        assert(cctx.get_info(dinfo) == BULATLZ_OK);
        assert(dinfo.pass1_prefetch == 2u && dinfo.ht3_bits == 0u && dinfo.ht3_table_bytes == 0u);
    }

    // Pass 2 (positions and candidates match Pass 1 exactly)
    p.pass = BULATLZ_PASS_MATCHES;
    assert(bulatlz_compress(cctx.raw(), &p, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &s2)
           == BULATLZ_OK);
    assert(s2.positions == s1.positions);
    assert(s2.candidates == s1.candidates);
    assert(s2.matches > 0u);
    assert(s2.blocks == 0u);
    {
        bulatlz::CctxInfo dinfo{};
        assert(cctx.get_info(dinfo) == BULATLZ_OK);
        assert(dinfo.pass1_prefetch == 2u && dinfo.ht3_bits == 0u && dinfo.ht3_table_bytes == 0u);
    }

    // DEFLATE N=4 shares identical Pass 1/2 output with DEFLATE N=3; N=5 switches to Pass 1 N=5 (D=64)
    {
        bulatlz::Params dp4 = p;
        dp4.min_match_len   = 4u;
        bulatlz::Stats ds2_n4{};
        assert(bulatlz_compress(cctx.raw(), &dp4, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &ds2_n4)
               == BULATLZ_OK);
        assert(ds2_n4.positions == s2.positions);
        assert(ds2_n4.candidates == s2.candidates);
        assert(ds2_n4.matches == s2.matches);

        bulatlz::Params dp5 = p;
        dp5.min_match_len   = 5u;
        bulatlz::Stats ds2_n5{};
        assert(bulatlz_compress(cctx.raw(), &dp5, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &ds2_n5)
               == BULATLZ_OK);
        assert(ds2_n5.positions == payload.size() - 5u);
        bulatlz::CctxInfo dinfo{};
        assert(cctx.get_info(dinfo) == BULATLZ_OK && dinfo.pass1_prefetch == 64u);
    }

    // Pass 3 (large dict > 32 KiB allowed in pass 1..3; ht3_bits=13 = 64 KiB active)
    p.pass      = BULATLZ_PASS_PARSE;
    p.dict_size = 65536u;
    assert(bulatlz_compress(cctx.raw(), &p, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &s3)
           == BULATLZ_OK);
    assert(s3.positions == payload.size());
    assert(s3.matches > 0u);
    assert(s3.blocks == 4u);
    assert(s3.estimated_cost > 0u);
    assert(s3.cost_bit_scale == 256u);
    assert(s3.compressed_size == 0u);
    {
        bulatlz::CctxInfo dinfo{};
        assert(cctx.get_info(dinfo) == BULATLZ_OK);
        assert(dinfo.pass1_prefetch == 2u && dinfo.ht3_bits == 13u && dinfo.ht3_table_bytes == 65536u);
    }

    // Pass 4 with telemetry
    p.pass      = BULATLZ_PASS_ENCODE;
    p.dict_size = 32768u;
    std::vector<uint8_t> dst(bulatlz::compress_bound(p, payload.size()));
    size_t               out_size = 0u;
    assert(cctx.compress(p, padded.data(), payload.size(), ov, dst.data(), dst.size(), out_size, &s4)
           == BULATLZ_OK);
    assert(s4.positions == payload.size());
    assert(s4.blocks == 4u);
    assert(s4.literals + s4.match_tokens > 0u);
    assert(s4.compressed_size == out_size);
    assert(s4.estimated_cost > 0u);
    assert(s4.cost_bit_scale == 256u);
    {
        bulatlz::CctxInfo dinfo{};
        assert(cctx.get_info(dinfo) == BULATLZ_OK);
        assert(dinfo.pass1_prefetch == 2u && dinfo.ht3_bits == 13u && dinfo.ht3_table_bytes == 65536u);
    }

    // Zstd Pass 1..4 on the same reused cctx (incl. ht3_bits/ht3_table_bytes telemetry across passes & N=3/4/5)
    bulatlz::Params zp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
    zp.block_size      = 16384u;
    zp.dict_size       = 65536u;
    zp.pass            = BULATLZ_PASS_PARSE;
    assert(cctx.prepare(zp, payload.size()) == BULATLZ_OK);
    bulatlz::CctxInfo zinfo{};
    assert(cctx.get_info(zinfo) == BULATLZ_OK);
    assert(zinfo.hash_table_bytes > 0u);
    assert(zinfo.pass1_prefetch == 64u);
    assert(zinfo.ht3_bits == 14u && zinfo.ht3_table_bytes == 131072u);

    // Zero-init ht3_bits resolves to 14 (128 KiB); explicit ht3_bits=16 reports 512 KiB;
    // parser_k in {0, 2..5} accepted on both codecs; inactive (N=4/5 or pass<3) accepts 24 and reports 0
    {
        for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
            for (uint32_t k : {0u, 2u, 3u, 4u, 5u}) {
                bulatlz::Params kp = bulatlz::default_params(codec);
                kp.hash_bits       = 8u;
                kp.parser_k        = k;
                assert(cctx.prepare(kp, payload.size()) == BULATLZ_OK);
            }
        }
        // Zero-init ht3_bits resolves to 14 (128 KiB Zstd) / 13 (64 KiB DEFLATE); explicit ht3_bits=16 reports 512 KiB;
        // inactive (N=4/5 or pass<3) accepts 24 and reports 0 for both codecs
        for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
            const uint32_t exp_def = (codec == BULATLZ_CODEC_ZSTD) ? 14u : 13u;
            bulatlz::Params ccustom = (codec == BULATLZ_CODEC_ZSTD) ? zp : p;
            ccustom.pass            = BULATLZ_PASS_PARSE;
            ccustom.ht3_bits        = 0u;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == exp_def
                   && zinfo.ht3_table_bytes == (uint64_t{8} << exp_def));

            ccustom.ht3_bits = 16u;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 16u && zinfo.ht3_table_bytes == 524288u);

            ccustom.ht3_bits = 24u;
            ccustom.pass     = BULATLZ_PASS_CANDIDATES;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);

            ccustom.pass = BULATLZ_PASS_MATCHES;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);

            ccustom.pass          = BULATLZ_PASS_ENCODE;
            ccustom.min_match_len = 4u;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);

            ccustom.min_match_len = 5u;
            assert(cctx.prepare(ccustom, payload.size()) == BULATLZ_OK);
            assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);
        }
    }

    bulatlz::Stats zs1{}, zs2{}, zs3{}, zs4{};
    zp.pass = BULATLZ_PASS_CANDIDATES;
    assert(bulatlz_compress(cctx.raw(), &zp, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &zs1)
           == BULATLZ_OK);
    assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);
    assert(zs1.positions == payload.size() - 5u);
    assert(zs1.candidates > 0u);

    zp.pass = BULATLZ_PASS_MATCHES;
    assert(bulatlz_compress(cctx.raw(), &zp, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &zs2)
           == BULATLZ_OK);
    assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.ht3_bits == 0u && zinfo.ht3_table_bytes == 0u);
    assert(zs2.positions == zs1.positions);
    assert(zs2.candidates == zs1.candidates);
    assert(zs2.matches > 0u);

    // Zstd N=5 shares identical Pass 1/2 output with Zstd N=3; N=4 switches to Pass 1 D=2
    {
        bulatlz::Params zp5 = zp;
        zp5.min_match_len   = 5u;
        bulatlz::Stats zs2_n5{};
        assert(bulatlz_compress(cctx.raw(), &zp5, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &zs2_n5)
               == BULATLZ_OK);
        assert(zs2_n5.positions == zs2.positions);
        assert(zs2_n5.candidates == zs2.candidates);
        assert(zs2_n5.matches == zs2.matches);

        bulatlz::Params zp4 = zp;
        zp4.min_match_len   = 4u;
        bulatlz::Stats zs2_n4{};
        assert(bulatlz_compress(cctx.raw(), &zp4, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &zs2_n4)
               == BULATLZ_OK);
        assert(zs2_n4.positions == payload.size() - 4u);
        assert(cctx.get_info(zinfo) == BULATLZ_OK && zinfo.pass1_prefetch == 2u);
    }

    zp.pass = BULATLZ_PASS_PARSE;
    assert(bulatlz_compress(cctx.raw(), &zp, padded.data(), payload.size(), ov, nullptr, 0u, nullptr, &zs3)
           == BULATLZ_OK);
    assert(zs3.positions == payload.size());
    assert(zs3.matches > 0u);
    assert(zs3.blocks == 4u);
    assert(zs3.estimated_cost > 0u);
    assert(zs3.cost_bit_scale == 256u);
    assert(zs3.compressed_size == 0u);

    zp.pass = BULATLZ_PASS_ENCODE;
    std::vector<uint8_t> zdst(bulatlz::compress_bound(zp, payload.size()));
    size_t               zout_size = 0u;
    assert(cctx.compress(zp, padded.data(), payload.size(), ov, zdst.data(), zdst.size(), zout_size, &zs4)
           == BULATLZ_OK);
    assert(zs4.positions == payload.size());
    assert(zs4.blocks == 4u);
    assert(zs4.literals + zs4.match_tokens > 0u);
    assert(zs4.compressed_size == zout_size);
    assert(zs4.estimated_cost > 0u);
    assert(zs4.cost_bit_scale == 256u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    verify_zstd_decompress(zdst.data(), zout_size, payload);
#endif

    // Zstd Pass 3 stretch-grid parity: on a single-block multi-stretch input (16 KiB = 4 x 4096 stretches),
    // Pass 3 runs the exact same stretch-4096 DP & Variant B frontier as Pass 4 (identical estimated_cost & matches)
    {
        const std::vector<uint8_t> txt16 = make_text_like(16384u, 8231u);
        const std::vector<uint8_t> rnd16 = make_random(16384u, 8232u);
        for (uint32_t N : {3u, 4u, 5u}) {
            bulatlz::Params sp = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
            sp.min_match_len   = N;
            sp.block_size      = 131072u;
            sp.hash_bits       = 10u;

            bulatlz::Stats t3{}, t4{}, r3{}, r4{};
            std::vector<uint8_t> td(bulatlz::compress_bound(sp, txt16.size()));
            std::vector<uint8_t> rd(bulatlz::compress_bound(sp, rnd16.size()));
            size_t tsz = 0u, rsz = 0u;

            sp.pass = BULATLZ_PASS_PARSE;
            assert(bulatlz_compress(cctx.raw(), &sp, txt16.data(), txt16.size(), 0u, nullptr, 0u, nullptr, &t3) == BULATLZ_OK);
            assert(bulatlz_compress(cctx.raw(), &sp, rnd16.data(), rnd16.size(), 0u, nullptr, 0u, nullptr, &r3) == BULATLZ_OK);

            sp.pass = BULATLZ_PASS_ENCODE;
            assert(cctx.compress(sp, txt16.data(), txt16.size(), td.data(), td.size(), tsz, &t4) == BULATLZ_OK);
            assert(cctx.compress(sp, rnd16.data(), rnd16.size(), rd.data(), rd.size(), rsz, &r4) == BULATLZ_OK);

            assert(t3.blocks == 1u && t3.positions == txt16.size() && t3.compressed_size == 0u);
            assert(t3.literals == 0u && t3.match_tokens == 0u && t3.estimated_cost > 0u);
            assert(t3.estimated_cost == t4.estimated_cost && t3.matches == t4.matches && t3.candidates == t4.candidates);
            assert(r3.blocks == 1u && r3.positions == rnd16.size() && r3.estimated_cost == r4.estimated_cost);
            assert(t3.estimated_cost < r3.estimated_cost && r3.estimated_cost <= rnd16.size() * 10u * 256u);
        }
    }

    // Switching back to DEFLATE Pass 4 on the same cctx remains bit-exact
    std::vector<uint8_t> dst2(dst.size());
    size_t               out_size2 = 0u;
    assert(cctx.compress(p, padded.data(), payload.size(), ov, dst2.data(), dst2.size(), out_size2)
           == BULATLZ_OK);
    assert(out_size2 == out_size && std::memcmp(dst.data(), dst2.data(), out_size) == 0);

    // Diagnostic telemetry in multi-step chunk mode with external prefix (Pass 1..3)
    for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
        bulatlz::Params pp   = bulatlz::default_params(codec);
        pp.block_size        = 16384u;
        const size_t pref_sz = 4096u;
        const size_t src_sz  = 16384u;
        const size_t rec_ov  = bulatlz::recommended_input_overrun(pp);
        std::vector<uint8_t> buf = make_text_like(pref_sz + src_sz, (codec == BULATLZ_CODEC_ZSTD) ? 1111u : 2222u);
        buf.resize(pref_sz + src_sz + rec_ov, 0x55u);

        const uint32_t pass1_n = (pp.min_match_len == 3u)
                                     ? ((codec == BULATLZ_CODEC_ZSTD) ? 5u : 4u)
                                     : pp.min_match_len;
        bulatlz::Stats ps1{}, ps2{}, ps3{};
        pp.pass = BULATLZ_PASS_CANDIDATES;
        assert(cctx.compress_begin(pp, src_sz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
        assert(bulatlz_compress_chunk(cctx.raw(), buf.data(), pref_sz, src_sz, rec_ov, nullptr, 0u, nullptr,
                                      BULATLZ_END_FINISH, &ps1)
               == BULATLZ_OK);
        assert(ps1.positions == src_sz - (pass1_n - 1u));
        assert(ps1.candidates > 0u);

        pp.pass = BULATLZ_PASS_MATCHES;
        assert(cctx.compress_begin(pp, src_sz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
        assert(bulatlz_compress_chunk(cctx.raw(), buf.data(), pref_sz, src_sz, rec_ov, nullptr, 0u, nullptr,
                                      BULATLZ_END_FINISH, &ps2)
               == BULATLZ_OK);
        assert(ps2.positions == ps1.positions);
        assert(ps2.candidates == ps1.candidates);
        assert(ps2.matches > 0u);

        pp.pass = BULATLZ_PASS_PARSE;
        assert(cctx.compress_begin(pp, src_sz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
        assert(bulatlz_compress_chunk(cctx.raw(), buf.data(), pref_sz, src_sz, rec_ov, nullptr, 0u, nullptr,
                                      BULATLZ_END_FINISH, &ps3)
               == BULATLZ_OK);
        assert(ps3.positions == src_sz);
        assert(ps3.blocks == 1u);
        assert(ps3.estimated_cost > 0u);
    }

    // 0-byte streams skip workspace allocation lazily, while get_info() still commits
    // the resolved geometry (invariant: hash_table_bytes == hash_table_rows * chain_len * 8).
    for (bulatlz_codec codec : {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD}) {
        bulatlz::Compressor   empty_ctx;
        const bulatlz::Params fp = bulatlz::level_params(codec, BULATLZ_DEFAULT_LEVEL, BULATLZ_CONTENTSIZE_UNKNOWN);
        assert(empty_ctx.compress_begin(fp, 0u, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
        bulatlz::CctxInfo fi{};
        assert(empty_ctx.get_info(fi) == BULATLZ_OK);
        assert(fi.hash_bits == fp.hash_bits);
        assert(fi.hash_table_rows == (uint64_t{1} << fp.hash_bits));
        assert(fi.hash_table_bytes == fi.hash_table_rows * static_cast<uint64_t>(fp.chain_len) * 8u);
        assert(fi.ht3_bits == fp.ht3_bits && fi.ht3_table_bytes == (uint64_t{8} << fp.ht3_bits));
        std::vector<uint8_t> edst(bulatlz::compress_bound(fp, 0u));
        size_t               eout = 0u;
        assert(empty_ctx.compress_chunk(nullptr, 0u, 0u, 0u, edst.data(), edst.size(), eout, BULATLZ_END_FINISH)
               == BULATLZ_OK);
        assert(eout > 0u);
    }
}
#endif

} // namespace

int main() {
    // Run concurrent ISA detection first so worker threads exercise cold-cache initialization too.
    const bulatlz_isa detected_isa = test_concurrent_detect_isa();
    assert(bulatlz::detect_isa() == detected_isa);
    const bool has_v3 = (detected_isa == BULATLZ_ISA_X86_64_V3);
    test_status_and_defaults();
    test_error_codes(has_v3);
#ifdef BULATLZ_HAS_ASM
    if (has_v3) {
        test_diagnostic_passes_and_telemetry();
    } else {
        std::printf("test-bulatlz-api-contracts: SKIPPED AVX2 pass telemetry (CPU does not support x86-64-v3)\n");
    }
#endif
    std::printf("test-bulatlz-api-contracts: ALL PASSED\n");
    return 0;
}
