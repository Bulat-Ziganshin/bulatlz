// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// RFC 8878 Zstd incremental block encoder (lib/3rd-party/libzstd/zstd_backend_c.c) round-trip tests.
// Verified against system libzstd ZSTD_decompress() when BULATLZ_HAS_LIBZSTD_DECODER is defined.
// Test index:
//   - test_01_empty_and_tiny                   : empty 9 B frame and tiny inputs
//   - test_02_repetitive_and_rle               : RLE blocks and long repetitive runs
//   - test_03_incompressible_random            : Raw block fallback on random data
//   - test_04_multiblock_and_cross_block_history: multi-block history & windowLog boundaries
//   - test_05_min_and_long_matches             : min-length and long match encoding
//   - test_06_topologies_and_estimator_parity  : Zstd block topologies vs cost estimator parity
//   - test_07_long_seqdef_lengths              : literal/match lengths > 65535 (uint16 overflow guard)
//   - test_08_streaming_reused_buffers         : multi-frame encoder context reuse
//   - test_09_errors_and_validation            : invalid args, tight dst overflow, error recovery
//   - test_10_content_checksum                 : XXH64 content checksum frame layout & corruption detection
//   - test_11_raw_blocks_and_empty_finish      : bzs_write_frame_header_standalone, bzs_begin_raw_blocks,
//                                                bzs_finish_empty_block (empty & non-empty), bzs_xxh64_*

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
#include <zstd.h>
#endif

#include "lib/common/cpu_features.h"
#include "research/config.hpp"
#include "research/engine/opt-mf.hpp"
#include "research/engine/opt-parser.hpp"
#include "research/engine/zstd_backend_model.hpp"
#include "research/stats.hpp"

namespace {

using namespace lz::engine;

// Independent RFC 8878 Zstd frame verifier using system libzstd ZSTD_decompressDCtx.
// Verifies:
//   1. Frame magic number (0xFD2FB528) and exact single-frame boundary.
//   2. Frame_Content_Size matches expected_size (or ZSTD_CONTENTSIZE_UNKNOWN when streaming).
//   3. Decompressed bytes match expected bit-for-bit.
void verify_zstd_roundtrip(const uint8_t* compressed, size_t csize,
                           const uint8_t* expected, size_t expected_size,
                           const char* label,
                           bool expect_known_fcs = true) {
    assert(csize >= 9u);
    assert(compressed[0] == 0x28u && compressed[1] == 0xB5u &&
           compressed[2] == 0x2Fu && compressed[3] == 0xFDu);

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    const unsigned long long fcs = ZSTD_getFrameContentSize(compressed, csize);
    if (expect_known_fcs) {
        if (fcs != expected_size) {
            std::fprintf(stderr, "FAIL [%s]: frame content size=%llu (expected %zu)\n",
                         label, fcs, expected_size);
            std::abort();
        }
    } else {
        if (fcs != ZSTD_CONTENTSIZE_UNKNOWN) {
            std::fprintf(stderr, "FAIL [%s]: frame content size=%llu (expected UNKNOWN)\n",
                         label, fcs);
            std::abort();
        }
    }

    const size_t frame_csize = ZSTD_findFrameCompressedSize(compressed, csize);
    if (ZSTD_isError(frame_csize) || frame_csize != csize) {
        std::fprintf(stderr, "FAIL [%s]: frame compressed size=%zu (expected %zu)\n",
                     label, frame_csize, csize);
        std::abort();
    }

    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
    assert(dctx != nullptr);
    const size_t p_rc = ZSTD_DCtx_setParameter(dctx.get(), ZSTD_d_windowLogMax, BZS_MAX_WINDOW_LOG);
    assert(!ZSTD_isError(p_rc));

    std::vector<uint8_t> out(expected_size + 16u);
    const size_t dsize = ZSTD_decompressDCtx(dctx.get(), out.data(), out.size(), compressed, csize);
    if (ZSTD_isError(dsize) || dsize != expected_size ||
        (expected_size > 0 && std::memcmp(out.data(), expected, expected_size) != 0)) {
        std::fprintf(stderr, "FAIL [%s]: decompress=%zu (%s), expected=%zu\n",
                     label, dsize, ZSTD_isError(dsize) ? ZSTD_getErrorName(dsize) : "mismatch",
                     expected_size);
        std::abort();
    }
#else
    (void)expected;
    (void)expected_size;
    (void)label;
    (void)expect_known_fcs;
#endif
}

std::vector<uint8_t> make_text_corpus(size_t n, uint32_t seed = 12345u) {
    static const char kWords[] =
        "The quick brown fox jumps over the lazy dog. "
        "RFC 8878 Zstandard Compression and the application/zstd Media Type. "
        "Optimal parsing with FSE sequences and Huffman literals! "
        "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz\n";
    const size_t wlen = sizeof(kWords) - 1u;
    std::vector<uint8_t> data;
    data.reserve(n);
    std::mt19937 rng(seed);
    while (data.size() < n) {
        const size_t off = rng() % (wlen - 16u);
        const size_t len = std::min<size_t>(16u + (rng() % 48u), std::min(wlen - off, n - data.size()));
        data.insert(data.end(), kWords + off, kWords + off + len);
    }
    return data;
}

std::vector<uint8_t> make_random_data(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> data(n);
    for (size_t i = 0; i < n; ++i) {
        data[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    return data;
}

std::vector<uint8_t> pad_with_overrun(const std::vector<uint8_t>& src, uint32_t overrun) {
    std::vector<uint8_t> buf = src;
    buf.resize(src.size() + overrun);
    for (size_t i = src.size(); i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>(i * 37u);
    }
    return buf;
}

template <class MF>
size_t run_single_layer_zstd(const std::vector<uint8_t>& raw,
                             const lz::engine::MatchFinderConfig& mf_cfg,
                             const lz::engine::OptimalParserConfig& pcfg,
                             std::vector<uint8_t>& out,
                             const char* label) {
    std::vector<uint8_t> buf = pad_with_overrun(raw, pcfg.overrun);
    out.resize(ZstdBackendModel::compress_bound(raw.size(), pcfg.block_size));

    const uint32_t wlog = ZstdBackendModel::window_log_for_dict(
        mf_cfg.dictsize, static_cast<uint32_t>(std::min<size_t>(raw.size(), pcfg.block_size)));

    MF mf;
    mf.init_parser(buf.data(), raw.size(), pcfg);
    const bool ok = mf.model().init_stream(
        pcfg.block_size, wlog, pcfg.min_match_len,
        static_cast<uint64_t>(raw.size()), out.data(), out.size(),
        /*validate_sequences=*/true);
    assert(ok);

    mf.init(mf_cfg);
    lz::engine::find_matches_reference(mf);

    const size_t csize = mf.model().finish();
    if (mf.model().has_error() || csize == 0) {
        std::fprintf(stderr, "FAIL [%s]: ZstdBackendModel failed: %s\n",
                     label, mf.model().error_message());
        std::abort();
    }
    verify_zstd_roundtrip(out.data(), csize, raw.data(), raw.size(), label);
    return csize;
}

// ============================================================================
// Test 1: Empty input (0 bytes) and tiny inputs (1, 2, 3, 4, 7 bytes)
// ============================================================================
void test_01_empty_and_tiny() {
    lz::engine::MatchFinderConfig mf_cfg;
    mf_cfg.min_match_len = 3;
    mf_cfg.max_match_len = 256;
    mf_cfg.dictsize      = 32768;
    mf_cfg.hash_bits     = 12;
    mf_cfg.max_chain_len = 8;
    mf_cfg.overrun       = lz::engine::overrun_for(256);

    lz::engine::OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = 256;
    pcfg.block_size    = 128u << 10;
    pcfg.overrun       = mf_cfg.overrun;

    using Parser = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
    using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

    const size_t sizes[] = {0u, 1u, 2u, 3u, 4u, 6u, 7u, 8u};
    std::vector<uint8_t> out;
    for (size_t sz : sizes) {
        std::vector<uint8_t> raw(sz);
        for (size_t i = 0; i < sz; ++i) {
            raw[i] = static_cast<uint8_t>('A' + i);
        }
        char label[32];
        std::snprintf(label, sizeof(label), "tiny_%zu", sz);
        run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, label);
    }
}

// ============================================================================
// Test 2: Repetitive inputs ('A'*4096 and 'A'*200000 crossing 128 KiB boundary)
// ============================================================================
void test_02_repetitive_and_rle() {
    lz::engine::MatchFinderConfig mf_cfg;
    mf_cfg.min_match_len = 3;
    mf_cfg.max_match_len = 256;
    mf_cfg.dictsize      = 65536;
    mf_cfg.hash_bits     = 12;
    mf_cfg.max_chain_len = 8;
    mf_cfg.overrun       = lz::engine::overrun_for(256);

    lz::engine::OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = 256;
    pcfg.block_size    = 128u << 10;
    pcfg.overrun       = mf_cfg.overrun;

    using Parser = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
    using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

    std::vector<uint8_t> out;
    {
        std::vector<uint8_t> raw(4096, 'A');
        const size_t csize = run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, "a4096");
        assert(csize < 64u);
    }
    {
        std::vector<uint8_t> raw(200000, 'A');
        const size_t csize = run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, "a200k");
        // Without repcodes and with max_match_len == 256, ~782 matches carry 9 extra bits each (~900 B)
        assert(csize < 1200u);
    }
}

// ============================================================================
// Test 3: Incompressible random data (raw block / raw literals fallback)
// ============================================================================
void test_03_incompressible_random() {
    lz::engine::MatchFinderConfig mf_cfg;
    mf_cfg.min_match_len = 3;
    mf_cfg.max_match_len = 256;
    mf_cfg.dictsize      = 65536;
    mf_cfg.hash_bits     = 12;
    mf_cfg.max_chain_len = 8;
    mf_cfg.overrun       = lz::engine::overrun_for(256);

    lz::engine::OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = 256;
    pcfg.block_size    = 32768;
    pcfg.overrun       = mf_cfg.overrun;

    using Parser = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
    using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

    std::vector<uint8_t> raw = make_random_data(100000, 999);
    std::vector<uint8_t> out;
    const size_t csize = run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, "random_100k");
    assert(csize <= raw.size() + 64u);
}

// ============================================================================
// Test 4: Multi-block text corpus, cross-block history, and tiny blocks (-b256b)
// ============================================================================
void test_04_multiblock_and_cross_block_history() {
    // Construct input where block 2 repeats block 0 with offset > block_size
    std::vector<uint8_t> raw = make_text_corpus(32768);
    std::vector<uint8_t> mid = make_random_data(16384, 77);
    raw.insert(raw.end(), mid.begin(), mid.end());
    raw.insert(raw.end(), raw.begin(), raw.begin() + 32768); // distance = 49152 > 16384

    const uint32_t block_sizes[] = {256u, 4096u, 16384u, 131072u};
    for (uint32_t bsz : block_sizes) {
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 256;
        mf_cfg.dictsize      = 131072; // covers cross-block offset 49152
        mf_cfg.hash_bits     = 14;
        mf_cfg.max_chain_len = 16;
        mf_cfg.overrun       = lz::engine::overrun_for(256);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 256;
        pcfg.block_size    = bsz;
        pcfg.overrun       = mf_cfg.overrun;

        using Parser = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
        using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        std::vector<uint8_t> out;
        char label[32];
        std::snprintf(label, sizeof(label), "multiblock_b%u", bsz);
        const size_t csize = run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, label);
        assert(csize < raw.size() * 60 / 100);
    }
}

// ============================================================================
// Test 5: min_match_len = 3, 4, 5 and long matches (max_match_len = 2048)
// ============================================================================
void test_05_min_and_long_matches() {
    std::vector<uint8_t> raw = make_text_corpus(65536);
    raw.insert(raw.end(), raw.begin() + 1000, raw.begin() + 2500);

    const uint32_t min_lens[] = {3u, 4u, 5u};
    for (uint32_t ml : min_lens) {
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = ml;
        mf_cfg.max_match_len = 2048;
        mf_cfg.dictsize      = 131072;
        mf_cfg.hash_bits     = 14;
        mf_cfg.max_chain_len = 16;
        mf_cfg.overrun       = lz::engine::overrun_for(2048);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = ml;
        pcfg.max_match_len = 2048;
        pcfg.block_size    = 65536;
        pcfg.overrun       = mf_cfg.overrun;

        using Parser = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
        using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        std::vector<uint8_t> out;
        char label[32];
        std::snprintf(label, sizeof(label), "minlen_%u_m2048", ml);
        run_single_layer_zstd<Hc1>(raw, mf_cfg, pcfg, out, label);
    }
}

// ============================================================================
// Test 6: All 6 pipeline topologies (HC1..3, BT1..3) + parity with ZstdPriceModel
// ============================================================================
void test_06_topologies_and_estimator_parity() {
    const std::vector<uint8_t> raw = make_text_corpus(80000);
    const uint32_t overrun         = lz::engine::overrun_for(256);
    const std::vector<uint8_t> buf = pad_with_overrun(raw, overrun);

    lz::engine::OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = 256;
    pcfg.block_size    = 32768;
    pcfg.freq_divisor  = 2.0;
    pcfg.overrun       = overrun;

    lz::engine::MatchFinderConfig c3;
    c3.min_match_len = 3; c3.max_match_len = 3; c3.dictsize = 65536;
    c3.hash_bits = 12; c3.max_chain_len = 8; c3.tag_size = 1;
    c3.skip_match_len = 3; c3.overrun = overrun;

    lz::engine::MatchFinderConfig c4;
    c4.min_match_len = 4; c4.max_match_len = 4; c4.dictsize = 65536;
    c4.hash_bits = 12; c4.max_chain_len = 8; c4.tag_size = 1;
    c4.skip_match_len = 4; c4.overrun = overrun;

    lz::engine::MatchFinderConfig c5;
    c5.min_match_len = 5; c5.max_match_len = 256; c5.dictsize = 131072;
    c5.hash_bits = 13; c5.max_chain_len = 8; c5.tag_size = 4;
    c5.skip_match_len = 256; c5.overrun = overrun;

    lz::engine::MatchFinderConfig bt3 = c5;
    bt3.min_match_len = 3; bt3.binary_tree = true; bt3.tag_size = 0;

    lz::engine::MatchFinderConfig bt5 = c5;
    bt5.binary_tree = true; bt5.tag_size = 0;

    std::vector<uint8_t> out(ZstdBackendModel::compress_bound(raw.size(), pcfg.block_size));
    const uint32_t wlog = ZstdBackendModel::window_log_for_dict(131072, pcfg.block_size);

    // HC3: ZstdBackendModel vs pure ZstdPriceModel must match 1:1 on tokens and total_price
    {
        using BackP = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::ParserMatchStats>;
        using Back1 = lz::engine::MatchFinder<BackP, lz::cli::MatchFinderStats>;
        using Back2 = lz::engine::MatchFinder<Back1, lz::cli::MatchFinderStats>;
        using Back3 = lz::engine::MatchFinder<Back2, lz::cli::MatchFinderStats>;

        using EstP = lz::engine::OptimalParser<lz::engine::ZstdPriceModel, lz::cli::ParserMatchStats>;
        using Est1 = lz::engine::MatchFinder<EstP, lz::cli::MatchFinderStats>;
        using Est2 = lz::engine::MatchFinder<Est1, lz::cli::MatchFinderStats>;
        using Est3 = lz::engine::MatchFinder<Est2, lz::cli::MatchFinderStats>;

        Back3 bmf;
        bmf.init_parser(buf.data(), raw.size(), pcfg);
        assert(bmf.model().init_stream(pcfg.block_size, wlog, 3u, raw.size(), out.data(), out.size(), true));
        bmf.init(c5);
        bmf.next_layer().init(c4);
        bmf.next_layer().next_layer().init(c3);
        lz::engine::find_matches_reference(bmf);
        const size_t csize = bmf.model().finish();
        assert(!bmf.model().has_error() && csize > 0);
        verify_zstd_roundtrip(out.data(), csize, raw.data(), raw.size(), "hc3_parity");

        Est3 emf;
        emf.init_parser(buf.data(), raw.size(), pcfg);
        emf.init(c5);
        emf.next_layer().init(c4);
        emf.next_layer().next_layer().init(c3);
        lz::engine::find_matches_reference(emf);

        assert(bmf.model().total_literals() == emf.model().total_literals());
        assert(bmf.model().total_matches()  == emf.model().total_matches());
        assert(bmf.model().total_blocks()   == emf.model().total_blocks());
        assert(bmf.model().total_price()    == emf.model().total_price());
    }

    // BT1 (bt3..256)
    {
        using BackP = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
        using Bt1   = lz::engine::BinaryTreeMF<BackP, lz::cli::MatchFinderStats>;
        Bt1 mf;
        mf.init_parser(buf.data(), raw.size(), pcfg);
        assert(mf.model().init_stream(pcfg.block_size, wlog, 3u, raw.size(), out.data(), out.size(), true));
        mf.init(bt3);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();
        assert(!mf.model().has_error() && csize > 0);
        verify_zstd_roundtrip(out.data(), csize, raw.data(), raw.size(), "bt1");
    }

    // BT3 (3,4,bt5)
    {
        using BackP = lz::engine::OptimalParser<ZstdBackendModel, lz::cli::GlobalStats>;
        using Hc1   = lz::engine::MatchFinder<BackP, lz::cli::MatchFinderStats>;
        using Hc2   = lz::engine::MatchFinder<Hc1, lz::cli::MatchFinderStats>;
        using Bt3   = lz::engine::BinaryTreeMF<Hc2, lz::cli::MatchFinderStats>;
        Bt3 mf;
        mf.init_parser(buf.data(), raw.size(), pcfg);
        assert(mf.model().init_stream(pcfg.block_size, wlog, 3u, raw.size(), out.data(), out.size(), true));
        mf.init(bt5);
        mf.next_layer().init(c4);
        mf.next_layer().next_layer().init(c3);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();
        assert(!mf.model().has_error() && csize > 0);
        verify_zstd_roundtrip(out.data(), csize, raw.data(), raw.size(), "bt3");
    }
}

// ============================================================================
// Test 7: Long SeqDef lengths (>= 65536) for both litLength and matchLength
// ============================================================================
void test_07_long_seqdef_lengths() {
    ZstdBlockEncoder enc;
    std::vector<uint8_t> out(bzs_compress_bound(262144u, BZS_MAX_BLOCK_SIZE));

    // 7a. Long literalLength: 70,000 literals + 1 match (len=32, off=50000) + trailing literals
    {
        std::vector<uint8_t> block = make_text_corpus(BZS_MAX_BLOCK_SIZE, 42u);
        // Force exact 32-byte match at offset 50000 starting at pos 70000
        std::memcpy(block.data() + 70000u, block.data() + 20000u, 32u);

        const bzs_sequence seq{70000u, 32u, 50000u};
        const uint32_t last_lits = BZS_MAX_BLOCK_SIZE - 70032u;

        assert(enc.init_frame(17u, 3u, block.size(), /*validate=*/true));
        const size_t csize = enc.encode_block_to(
            out.data(), out.size(), block.data(), BZS_MAX_BLOCK_SIZE,
            &seq, 1u, last_lits, /*is_final=*/true);
        assert(!enc.has_error() && csize > 0);
        verify_zstd_roundtrip(out.data(), csize, block.data(), block.size(), "long_litlen_70k");
    }

    // 7b. Long matchLength: 1 literal + 131,071-byte match (mlBase = 131068 > 65535)
    {
        std::vector<uint8_t> block(BZS_MAX_BLOCK_SIZE, 'Z');
        const bzs_sequence seq{1u, BZS_MAX_BLOCK_SIZE - 1u, 1u};

        assert(enc.init_frame(17u, 3u, block.size(), /*validate=*/true));
        const size_t csize = enc.encode_block_to(
            out.data(), out.size(), block.data(), BZS_MAX_BLOCK_SIZE,
            &seq, 1u, /*last_lit_len=*/0u, /*is_final=*/true);
        assert(!enc.has_error() && csize > 0 && csize < 64u);
        verify_zstd_roundtrip(out.data(), csize, block.data(), block.size(), "long_matchlen_128k");
    }

    // 7c. Multi-block with 128 KiB cross-block match on block 1 (triggers RLE block!)
    {
        std::vector<uint8_t> raw(2u * BZS_MAX_BLOCK_SIZE, 'Q');
        const bzs_sequence seq0{1u, BZS_MAX_BLOCK_SIZE - 1u, 1u};
        const bzs_sequence seq1{0u, BZS_MAX_BLOCK_SIZE, 1u};

        assert(enc.init_frame(18u, 3u, raw.size(), /*validate=*/true));
        const size_t c0 = enc.encode_block_to(
            out.data(), out.size(), raw.data(), BZS_MAX_BLOCK_SIZE,
            &seq0, 1u, 0u, /*is_final=*/false);
        assert(!enc.has_error() && c0 > 0);
        const size_t c1 = enc.encode_block_to(
            out.data() + c0, out.size() - c0, raw.data() + BZS_MAX_BLOCK_SIZE, BZS_MAX_BLOCK_SIZE,
            &seq1, 1u, 0u, /*is_final=*/true);
        assert(!enc.has_error() && c1 == 4u); // 3-byte RLE header + 1 literal byte
        verify_zstd_roundtrip(out.data(), c0 + c1, raw.data(), raw.size(), "long_matchlen_rle_blk1");
    }
}

// ============================================================================
// Test 8: True zero-full-file streaming with reused 128 KiB input/output buffers
// ============================================================================
void test_08_streaming_reused_buffers() {
    // Ground-truth 400 KiB payload:
    //   Block 0 (128 KiB): text corpus
    //   Block 1 (128 KiB): incompressible random data
    //   Block 2 (128 KiB): exact repeat of Block 0 (cross-block offset = 256 KiB!)
    //   Block 3 ( 16 KiB): 1 KiB literals + 15 KiB repeat of Block 0 (offset = 384 KiB!)
    const std::vector<uint8_t> blk0 = make_text_corpus(BZS_MAX_BLOCK_SIZE, 101u);
    const std::vector<uint8_t> blk1 = make_random_data(BZS_MAX_BLOCK_SIZE, 202u);
    const std::vector<uint8_t> blk2 = blk0;
    std::vector<uint8_t> blk3(16384u);
    {
        const std::vector<uint8_t> head = make_random_data(1024u, 303u);
        std::memcpy(blk3.data(), head.data(), 1024u);
        std::memcpy(blk3.data() + 1024u, blk0.data() + 1024u, 15360u);
    }

    std::vector<uint8_t> expected;
    expected.reserve(3u * BZS_MAX_BLOCK_SIZE + 16384u);
    expected.insert(expected.end(), blk0.begin(), blk0.end());
    expected.insert(expected.end(), blk1.begin(), blk1.end());
    expected.insert(expected.end(), blk2.begin(), blk2.end());
    expected.insert(expected.end(), blk3.begin(), blk3.end());

    // Single reused 128 KiB input buffer (NO history before it!) and single reusable output chunk
    std::vector<uint8_t> reused_in(BZS_MAX_BLOCK_SIZE);
    std::vector<uint8_t> reused_out(bzs_block_bound(BZS_MAX_BLOCK_SIZE));
    std::vector<uint8_t> stream_frame;

    ZstdBlockEncoder enc;
    // windowLog = 19 (512 KiB) covers 384 KiB cross-block offset; pledged size UNKNOWN!
    assert(enc.init_frame(/*window_log=*/19u, /*min_match=*/3u,
                          BZS_CONTENT_SIZE_UNKNOWN, /*validate=*/true));

    // Block 0: all literals (compressed via Huffman)
    std::memcpy(reused_in.data(), blk0.data(), BZS_MAX_BLOCK_SIZE);
    size_t w = enc.encode_block_to(reused_out.data(), reused_out.size(),
                                   reused_in.data(), BZS_MAX_BLOCK_SIZE,
                                   nullptr, 0u, BZS_MAX_BLOCK_SIZE, /*is_final=*/false);
    assert(!enc.has_error() && w > 0);
    stream_frame.insert(stream_frame.end(), reused_out.data(), reused_out.data() + w);

    // Block 1: overwrite reused_in with random data (Block 0 is gone from reused_in!)
    std::memcpy(reused_in.data(), blk1.data(), BZS_MAX_BLOCK_SIZE);
    w = enc.encode_block_to(reused_out.data(), reused_out.size(),
                            reused_in.data(), BZS_MAX_BLOCK_SIZE,
                            nullptr, 0u, BZS_MAX_BLOCK_SIZE, /*is_final=*/false);
    assert(!enc.has_error() && w > 0);
    stream_frame.insert(stream_frame.end(), reused_out.data(), reused_out.data() + w);

    // Block 2: overwrite reused_in with blk2, emit 2 matches of 64 KiB at cross-block offset 256 KiB
    std::memcpy(reused_in.data(), blk2.data(), BZS_MAX_BLOCK_SIZE);
    const bzs_sequence seqs2[2] = {
        {0u, 65536u, 262144u},
        {0u, 65536u, 262144u}
    };
    w = enc.encode_block_to(reused_out.data(), reused_out.size(),
                            reused_in.data(), BZS_MAX_BLOCK_SIZE,
                            seqs2, 2u, 0u, /*is_final=*/false);
    assert(!enc.has_error() && w > 0 && w < 64u);
    stream_frame.insert(stream_frame.end(), reused_out.data(), reused_out.data() + w);

    // Block 3 (final): overwrite reused_in with 16 KiB blk3, match at cross-block offset 384 KiB
    std::fill(reused_in.begin(), reused_in.end(), uint8_t{0xCC});
    std::memcpy(reused_in.data(), blk3.data(), blk3.size());
    const bzs_sequence seq3{1024u, 15360u, 393216u};
    w = enc.encode_block_to(reused_out.data(), reused_out.size(),
                            reused_in.data(), static_cast<uint32_t>(blk3.size()),
                            &seq3, 1u, 0u, /*is_final=*/true);
    assert(!enc.has_error() && w > 0);
    stream_frame.insert(stream_frame.end(), reused_out.data(), reused_out.data() + w);

    verify_zstd_roundtrip(stream_frame.data(), stream_frame.size(),
                          expected.data(), expected.size(),
                          "streaming_reused_128k_buffers",
                          /*expect_known_fcs=*/false);
}

// ============================================================================
// Test 9: Error handling, tight dst_cap bounds, and sequence validation
// ============================================================================
void test_09_errors_and_validation() {
    const std::vector<uint8_t> block = make_text_corpus(4096u, 555u);
    ZstdBlockEncoder enc;

    // 9a. Determine exact compressed size first
    std::vector<uint8_t> ref_out(bzs_block_bound(4096u));
    assert(enc.init_frame(16u, 3u, block.size(), /*validate=*/true));
    const size_t exact_sz = enc.encode_block_to(
        ref_out.data(), ref_out.size(), block.data(), 4096u, nullptr, 0u, 4096u, true);
    assert(!enc.has_error() && exact_sz > 10u);
    verify_zstd_roundtrip(ref_out.data(), exact_sz, block.data(), block.size(), "tight_ref");

    // Tight dst_cap with BIT_CStream 8-byte flush headroom succeeds without touching canary bytes
    {
        const size_t tight_cap = exact_sz + 16u;
        std::vector<uint8_t> tight(tight_cap + 16u, 0xA5u);
        assert(enc.init_frame(16u, 3u, block.size(), true));
        const size_t w = enc.encode_block_to(
            tight.data(), tight_cap, block.data(), 4096u, nullptr, 0u, 4096u, true);
        assert(!enc.has_error() && w == exact_sz);
        for (size_t i = tight_cap; i < tight.size(); ++i) {
            assert(tight[i] == 0xA5u);
        }
        verify_zstd_roundtrip(tight.data(), w, block.data(), block.size(), "tight_headroom");
    }

    // Tight raw-block fallback on incompressible 4096 B (frame header 7 B + block header 3 B + 4096 B)
    {
        const std::vector<uint8_t> rnd = make_random_data(4096u, 888u);
        const size_t raw_cap = 7u + BZS_BLOCK_HEADER_SZ + rnd.size();
        std::vector<uint8_t> tight(raw_cap + 16u, 0xA5u);
        assert(enc.init_frame(16u, 3u, rnd.size(), true));
        const size_t w = enc.encode_block_to(
            tight.data(), raw_cap, rnd.data(), 4096u, nullptr, 0u, 4096u, true);
        assert(!enc.has_error() && w == raw_cap);
        for (size_t i = raw_cap; i < tight.size(); ++i) {
            assert(tight[i] == 0xA5u);
        }
        verify_zstd_roundtrip(tight.data(), w, rnd.data(), rnd.size(), "tight_raw_fallback");
    }

    // Undersized dst_cap (0, 4, exact_sz - 1) cleanly errors without OOB writes
    const size_t small_caps[] = {0u, 4u, exact_sz - 1u};
    for (size_t cap : small_caps) {
        std::vector<uint8_t> tight(cap + 16u, 0x5Au);
        assert(enc.init_frame(16u, 3u, block.size(), true));
        const size_t w = enc.encode_block_to(
            (cap == 0u) ? nullptr : tight.data(), cap,
            block.data(), 4096u, nullptr, 0u, 4096u, true);
        assert(w == 0u && enc.has_error());
        for (size_t i = cap; i < tight.size(); ++i) {
            assert(tight[i] == 0x5Au);
        }
    }

    // 9b. Invalid sequence validation checks
    std::vector<uint8_t> out(bzs_block_bound(4096u));
    // offset > cumulative position in block 0
    {
        const bzs_sequence bad{10u, 4u, 11u};
        assert(enc.init_frame(16u, 3u, block.size(), true));
        assert(enc.encode_block_to(out.data(), out.size(), block.data(), 4096u, &bad, 1u, 4082u, true) == 0u);
        assert(enc.has_error());
    }
    // match_len < min_match
    {
        const bzs_sequence bad{10u, 3u, 5u};
        assert(enc.init_frame(16u, /*min_match=*/4u, block.size(), true));
        assert(enc.encode_block_to(out.data(), out.size(), block.data(), 4096u, &bad, 1u, 4083u, true) == 0u);
        assert(enc.has_error());
    }
    // sum(ll + ml) + last_lit != block_len
    {
        const bzs_sequence bad{10u, 4u, 5u};
        assert(enc.init_frame(16u, 3u, block.size(), true));
        assert(enc.encode_block_to(out.data(), out.size(), block.data(), 4096u, &bad, 1u, 4000u, true) == 0u);
        assert(enc.has_error());
    }
    // pledged_src_size mismatch on final block
    {
        assert(enc.init_frame(16u, 3u, /*pledged=*/8192u, true));
        assert(enc.encode_block_to(out.data(), out.size(), block.data(), 4096u, nullptr, 0u, 4096u, true) == 0u);
        assert(enc.has_error());
    }
    // bzs_compress_bound overflow safety
    {
        assert(bzs_compress_bound(0u, 0u) > 0u);
        assert(bzs_compress_bound(SIZE_MAX, 0u) == 0u);
        assert(bzs_compress_bound(SIZE_MAX - 1u, 1u) == 0u);
        assert(bzs_compress_bound((SIZE_MAX / 4u) + 1u, 1u) == 0u);
    }
}

void test_10_content_checksum() {
    ZstdBlockEncoder enc;
    assert(enc.valid());

    // 10a. Empty frame with and without XXH64 content checksum
    {
        std::vector<uint8_t> out_no(bzs_compress_bound(0u, BZS_MAX_BLOCK_SIZE));
        std::vector<uint8_t> out_cs(bzs_compress_bound(0u, BZS_MAX_BLOCK_SIZE));

        assert(enc.init(BZS_MAX_BLOCK_SIZE, 16u, 3u, 0u, out_no.data(), out_no.size(), true, BZS_DEFAULT_STRATEGY, false));
        const size_t sz_no = enc.encode_empty_frame();
        assert(!enc.has_error() && sz_no > 0u);
        assert(((out_no[4] >> 2) & 1u) == 0u);
        verify_zstd_roundtrip(out_no.data(), sz_no, nullptr, 0u, "empty_no_checksum");

        assert(enc.init(BZS_MAX_BLOCK_SIZE, 16u, 3u, 0u, out_cs.data(), out_cs.size(), true, BZS_DEFAULT_STRATEGY, true));
        const size_t sz_cs = enc.encode_empty_frame();
        assert(!enc.has_error() && sz_cs == sz_no + BZS_CHECKSUM_SZ);
        assert(((out_cs[4] >> 2) & 1u) == 1u);
        verify_zstd_roundtrip(out_cs.data(), sz_cs, nullptr, 0u, "empty_with_checksum");

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        // Flip a bit in the 4-byte XXH64 checksum and verify libzstd rejects it
        out_cs[sz_cs - 1u] ^= 0x01u;
        uint8_t dummy = 0u;
        assert(ZSTD_isError(ZSTD_decompress(&dummy, sizeof(dummy), out_cs.data(), sz_cs)));
#endif

        // Tight dst_cap boundary: 1 byte short of checksum must fail cleanly
        std::vector<uint8_t> tight(sz_cs - 1u, 0x5Au);
        assert(enc.init(BZS_MAX_BLOCK_SIZE, 16u, 3u, 0u, tight.data(), tight.size(), true, BZS_DEFAULT_STRATEGY, true));
        assert(enc.encode_empty_frame() == 0u);
        assert(enc.has_error());
    }

    // 10b. Tiny block (< 7 bytes) with content checksum + tight dst_cap boundary
    {
        const uint8_t tiny[5] = {'H', 'e', 'l', 'l', 'o'};
        std::vector<uint8_t> out_no(bzs_compress_bound(sizeof(tiny), BZS_MAX_BLOCK_SIZE));
        std::vector<uint8_t> out_cs(bzs_compress_bound(sizeof(tiny), BZS_MAX_BLOCK_SIZE));

        assert(enc.init_frame(16u, 3u, sizeof(tiny), true, BZS_DEFAULT_STRATEGY, false));
        const size_t sz_no = enc.encode_block_to(out_no.data(), out_no.size(), tiny, sizeof(tiny), nullptr, 0u, sizeof(tiny), true);
        assert(!enc.has_error() && sz_no > 0u);
        assert(((out_no[4] >> 2) & 1u) == 0u);

        assert(enc.init_frame(16u, 3u, sizeof(tiny), true, BZS_DEFAULT_STRATEGY, true));
        const size_t sz_cs = enc.encode_block_to(out_cs.data(), out_cs.size(), tiny, sizeof(tiny), nullptr, 0u, sizeof(tiny), true);
        assert(!enc.has_error() && sz_cs == sz_no + BZS_CHECKSUM_SZ);
        assert(((out_cs[4] >> 2) & 1u) == 1u);
        verify_zstd_roundtrip(out_cs.data(), sz_cs, tiny, sizeof(tiny), "tiny_with_checksum");

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        out_cs[sz_cs - 2u] ^= 0x80u;
        uint8_t dec[16];
        assert(ZSTD_isError(ZSTD_decompress(dec, sizeof(dec), out_cs.data(), sz_cs)));
#endif

        std::vector<uint8_t> tight(sz_cs - 1u, 0xA5u);
        assert(enc.init_frame(16u, 3u, sizeof(tiny), true, BZS_DEFAULT_STRATEGY, true));
        assert(enc.encode_block_to(tight.data(), tight.size(), tiny, sizeof(tiny), nullptr, 0u, sizeof(tiny), true) == 0u);
        assert(enc.has_error());
    }

    // 10c. Multi-block streaming frame (compressed + RLE + incompressible raw fallback) with checksum
    {
        const uint32_t kBlk = 4096u;
        std::vector<uint8_t> b0 = make_text_corpus(kBlk, 777u);
        std::vector<uint8_t> b1(kBlk, static_cast<uint8_t>('Q')); // RLE-eligible (not first block)
        std::vector<uint8_t> b2(kBlk);
        std::mt19937 rng(999u);
        for (uint8_t& c : b2) {
            c = static_cast<uint8_t>(rng());
        }

        std::vector<uint8_t> full;
        full.insert(full.end(), b0.begin(), b0.end());
        full.insert(full.end(), b1.begin(), b1.end());
        full.insert(full.end(), b2.begin(), b2.end());

        auto encode_stream = [&](bool with_checksum) {
            std::vector<uint8_t> stream;
            std::vector<uint8_t> scratch(bzs_block_bound(kBlk));
            assert(enc.init_frame(16u, 3u, BZS_CONTENT_SIZE_UNKNOWN, true, BZS_DEFAULT_STRATEGY, with_checksum));

            const std::vector<uint8_t>* blocks[3] = {&b0, &b1, &b2};
            for (int bi = 0; bi < 3; ++bi) {
                const size_t w = enc.encode_block_to(
                    scratch.data(), scratch.size(),
                    blocks[bi]->data(), kBlk,
                    nullptr, 0u, kBlk, bi == 2);
                assert(!enc.has_error() && w > 0u);
                stream.insert(stream.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(w));
            }
            return stream;
        };

        const std::vector<uint8_t> s_no = encode_stream(false);
        std::vector<uint8_t>       s_cs = encode_stream(true);
        assert(((s_no[4] >> 2) & 1u) == 0u);
        assert(((s_cs[4] >> 2) & 1u) == 1u);
        assert(s_cs.size() == s_no.size() + BZS_CHECKSUM_SZ);
        assert(std::memcmp(s_cs.data() + 5u, s_no.data() + 5u, s_no.size() - 5u) == 0);
        verify_zstd_roundtrip(s_cs.data(), s_cs.size(), full.data(), full.size(),
                              "multiblock_streaming_checksum", /*expect_known_fcs=*/false);

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        s_cs.back() ^= 0x40u;
        std::vector<uint8_t> dec(full.size() + 16u);
        assert(ZSTD_isError(ZSTD_decompress(dec.data(), dec.size(), s_cs.data(), s_cs.size())));
#endif

        // Reuse encoder back to checksum=false to verify clean state reset
        const std::vector<uint8_t> s_no2 = encode_stream(false);
        assert(s_no2 == s_no);
    }
}

void test_11_raw_blocks_and_empty_finish() {
    struct bzs_state* st = bzs_state_create();
    assert(st != nullptr);

    const std::vector<uint8_t> b0 = make_text_corpus(4096u, 1111u);
    const std::vector<uint8_t> b1 = make_text_corpus(4096u, 2222u);
    std::vector<uint8_t> full;
    full.insert(full.end(), b0.begin(), b0.end());
    full.insert(full.end(), b1.begin(), b1.end());

    // 11a. Standalone frame header + RAW_BLOCKS worker assembly + bzs_xxh64_*
    {
        uint8_t hdr[BZS_FRAME_HEADER_MAX];
        assert(bzs_write_frame_header_standalone(9u, full.size(), true, hdr, sizeof(hdr)) == 0u);
        assert(bzs_write_frame_header_standalone(32u, full.size(), true, hdr, sizeof(hdr)) == 0u);
        assert(bzs_write_frame_header_standalone(16u, full.size(), true, hdr, 3u) == 0u);
        const size_t hlen = bzs_write_frame_header_standalone(16u, full.size(), true, hdr, sizeof(hdr));
        assert(hlen >= 6u);

        std::vector<uint8_t> w0(bzs_block_bound(4096u));
        std::vector<uint8_t> w1(bzs_block_bound(4096u));
        assert(bzs_begin_raw_blocks(st, 16u, BZS_DEFAULT_STRATEGY) == 0);
        const size_t s0 = bzs_encode_block(st, w0.data(), w0.size(), b0.data(), 4096u, nullptr, 0u, 4096u, 3u, false, false);
        assert(s0 > 0u && !bzs_has_error(st));

        assert(bzs_begin_raw_blocks(st, 16u, BZS_DEFAULT_STRATEGY) == 0);
        const size_t s1 = bzs_encode_block(st, w1.data(), w1.size(), b1.data(), 4096u, nullptr, 0u, 4096u, 3u, true, false);
        assert(s1 > 0u && !bzs_has_error(st));

        uint64_t xxh[11];
        bzs_xxh64_init(xxh);
        bzs_xxh64_update(xxh, b0.data(), b0.size());
        bzs_xxh64_update(xxh, b1.data(), b1.size());
        const uint32_t cksum = static_cast<uint32_t>(bzs_xxh64_digest(xxh));

        std::vector<uint8_t> frame(hdr, hdr + hlen);
        frame.insert(frame.end(), w0.begin(), w0.begin() + static_cast<ptrdiff_t>(s0));
        frame.insert(frame.end(), w1.begin(), w1.begin() + static_cast<ptrdiff_t>(s1));
        frame.push_back(static_cast<uint8_t>(cksum));
        frame.push_back(static_cast<uint8_t>(cksum >> 8));
        frame.push_back(static_cast<uint8_t>(cksum >> 16));
        frame.push_back(static_cast<uint8_t>(cksum >> 24));
        verify_zstd_roundtrip(frame.data(), frame.size(), full.data(), full.size(), "raw_blocks_mt_frame");
    }

    // 11b. bzs_finish_empty_block() on non-empty stream (stdin EOF) and on RAW_BLOCKS (3-byte 01 00 00)
    {
        std::vector<uint8_t> scratch(bzs_block_bound(4096u));
        std::vector<uint8_t> stream;

        assert(bzs_begin_frame(st, 16u, BZS_CONTENT_SIZE_UNKNOWN, BZS_DEFAULT_STRATEGY, true) == 0);
        const size_t s0 = bzs_encode_block(st, scratch.data(), scratch.size(), b0.data(), 4096u,
                                           nullptr, 0u, 4096u, 3u, false, true);
        assert(s0 > 0u);
        stream.insert(stream.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(s0));

        const size_t sfin = bzs_finish_empty_block(st, scratch.data(), scratch.size());
        assert(sfin == BZS_BLOCK_HEADER_SZ + BZS_CHECKSUM_SZ);
        assert(scratch[0] == 0x01u && scratch[1] == 0x00u && scratch[2] == 0x00u);
        stream.insert(stream.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(sfin));
        verify_zstd_roundtrip(stream.data(), stream.size(), b0.data(), b0.size(),
                              "finish_empty_block_nonempty", /*expect_known_fcs=*/false);

        // RAW_BLOCKS empty finish emits exact 3 bytes (01 00 00)
        assert(bzs_begin_raw_blocks(st, 16u, BZS_DEFAULT_STRATEGY) == 0);
        const size_t rfin = bzs_finish_empty_block(st, scratch.data(), scratch.size());
        assert(rfin == 3u && scratch[0] == 0x01u && scratch[1] == 0x00u && scratch[2] == 0x00u);
    }

    bzs_state_destroy(st);
}

} // namespace

int main() {
#ifdef BULATLZ_ZSTD_BACKEND_REQUIRES_AVX2
    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("test-zstd-backend: SKIPPED (MSVC AVX2 zstd backend requires x86-64-v3)\n");
        return 77;
    }
#endif
    test_01_empty_and_tiny();
    test_02_repetitive_and_rle();
    test_03_incompressible_random();
    test_04_multiblock_and_cross_block_history();
    test_05_min_and_long_matches();
    test_06_topologies_and_estimator_parity();
    test_07_long_seqdef_lengths();
    test_08_streaming_reused_buffers();
    test_09_errors_and_validation();
    test_10_content_checksum();
    test_11_raw_blocks_and_empty_finish();

    std::printf("All Zstd incremental backend round-trip tests passed (11/11).\n");
    return 0;
}
