// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// RFC 1951 DEFLATE incremental block encoder (lib/deflate/deflate_block_encoder.h,
// lib/3rd-party/libdeflate/deflate_backend_c.c) round-trip tests.
// Verified against system zlib inflate(-15) when BULATLZ_HAS_ZLIB is defined.
// Test index:
//   - test_01_empty_input                 : 0-byte final block
//   - test_02_tiny_inputs                 : 1..15 B inputs
//   - test_03_literal_only_block          : literal-only Huffman block
//   - test_04_long_rle                    : long RLE runs (degenerate 1-symbol trees)
//   - test_05_exact_32768_offset          : max 32 KiB DEFLATE distance boundary
//   - test_06_all_length_and_offset_slots : complete RFC 1951 length/distance slot coverage
//   - test_07_incompressible_stored_blocks: Stored block fallback on random data
//   - test_08_multiblock_heterogeneous    : mixed compressible/random multi-block stream
//   - test_09_batch_api_equivalence       : streaming vs batch encoder bit-exact parity
//   - test_10_output_buffer_overflow      : tight dst buffer overflow detection
//   - test_11_full_pipeline_integration   : reference MatchFinder + OptimalParser -> DEFLATE round-trip
//   - test_12_bit_carry_and_sync_flush    : bdf_bitstream_reset_dst bit carry-over (0..7 bits) & Z_SYNC_FLUSH

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef BULATLZ_HAS_ZLIB
#include <zlib.h>
#endif

#include "lib/deflate/deflate_block_encoder.h"
#include "research/config.hpp"
#include "research/engine/deflate_backend_model.hpp"
#include "research/engine/opt-mf.hpp"
#include "research/engine/opt-parser.hpp"
#include "research/stats.hpp"

namespace {

using namespace lz::engine;

// Independent RFC 1951 raw DEFLATE decoder (zlib inflateInit2(..., -15)).
// Verifies:
//   1. Z_STREAM_END reached cleanly.
//   2. 100% of compressed bytes consumed (avail_in == 0, no trailing garbage).
//   3. Exact byte-for-byte match against expected original data.
void verify_raw_deflate_roundtrip(const uint8_t* compressed, size_t csize,
                                  const uint8_t* expected, size_t expected_size,
                                  const char* label) {
    assert(compressed != nullptr);
    assert(csize > 0);
#ifdef BULATLZ_HAS_ZLIB
    z_stream zs{};
    const int init_rc = inflateInit2(&zs, -15);
    assert(init_rc == Z_OK);

    std::vector<uint8_t> out(expected_size + 64u);
    zs.next_in  = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(compressed));
    zs.avail_in = static_cast<uInt>(csize);
    zs.next_out = reinterpret_cast<Bytef*>(out.data());
    zs.avail_out = static_cast<uInt>(out.size());

    const int rc = inflate(&zs, Z_FINISH);
    const uInt leftover_in = zs.avail_in;
    const size_t produced = out.size() - zs.avail_out;
    inflateEnd(&zs);

    if (rc != Z_STREAM_END || leftover_in != 0 || produced != expected_size ||
        (expected_size > 0 && std::memcmp(out.data(), expected, expected_size) != 0)) {
        std::fprintf(stderr,
                     "FAIL [%s]: rc=%d (expected %d), leftover_in=%u, produced=%zu (expected %zu)\n",
                     label, rc, Z_STREAM_END, leftover_in, produced, expected_size);
        std::abort();
    }
#else
    (void)expected;
    (void)expected_size;
    (void)label;
#endif
}

std::vector<uint8_t> make_text_corpus(size_t n) {
    static const char kWords[] =
        "The quick brown fox jumps over the lazy dog. "
        "RFC 1951 DEFLATE compressed data format specification version 1.3. "
        "Optimal parsing with canonical length-limited Huffman coding! "
        "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz\n";
    const size_t wlen = sizeof(kWords) - 1u;
    std::vector<uint8_t> data;
    data.reserve(n);
    std::mt19937 rng(42);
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

// Reference RFC 1951 offset slot calculation for table validation
uint16_t ref_offset_slot(uint32_t offset) {
    assert(offset >= 1u && offset <= 32768u);
    const uint32_t d = offset - 1u;
    if (d < 4u) {
        return static_cast<uint16_t>(d);
    }
    uint32_t msb = 0;
    uint32_t tmp = d;
    while (tmp >>= 1) {
        ++msb;
    }
    const uint32_t ebits = msb - 1u;
    return static_cast<uint16_t>((ebits << 1) + ((d >> ebits) & 1u) + 2u);
}

// ============================================================================
// Test 1: Empty input (0 bytes)
// ============================================================================
void test_01_empty_input() {
    // Verify compress_bound overflow safety
    assert(bdf_compress_bound(0u) > 0u);
    assert(bdf_compress_bound(SIZE_MAX) == 0u);
    assert(bdf_compress_bound(SIZE_MAX - 10u) == 0u);
    assert(DeflateBackendModel::compress_bound(0u, 1u) > 0u);
    assert(DeflateBackendModel::compress_bound(SIZE_MAX, 1u) == 0u);
    assert(DeflateBackendModel::compress_bound(SIZE_MAX / 6u + 1u, 1u) == 0u);
    assert(DeflateBackendModel::compress_bound(1000u, 1u) >= bdf_compress_bound(1000u) + 6000u);

    // 1a. Direct DeflateBlockEncoder
    {
        std::vector<uint8_t> out(bdf_compress_bound(0));
        DeflateBlockEncoder enc;
        enc.init(32768u);
        enc.begin_stream(out.data(), out.size());
        enc.encode_empty_final_block();
        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        assert(csize > 0);
        verify_raw_deflate_roundtrip(out.data(), csize, nullptr, 0, "empty_encoder");
    }

    // 1b. Through OptimalParser<DeflateBackendModel>
    {
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 258;
        mf_cfg.dictsize      = 32768;
        mf_cfg.overrun       = lz::engine::overrun_for(258);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 258;
        pcfg.block_size    = 32768;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> buf(mf_cfg.overrun, 0);
        std::vector<uint8_t> out(bdf_compress_bound(0));

        using Parser   = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::GlobalStats>;
        using Pipeline = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Pipeline mf;
        mf.init_parser(buf.data(), 0, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(mf_cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0);
        assert(mf.model().total_blocks() == 1);
        verify_raw_deflate_roundtrip(out.data(), csize, nullptr, 0, "empty_parser");
    }
    std::printf("[PASS] test_01_empty_input\n");
}

// ============================================================================
// Test 2: Tiny inputs (1, 2, 3, 4, 7 bytes)
// ============================================================================
void test_02_tiny_inputs() {
    const std::vector<std::vector<uint8_t>> inputs = {
        {0x41},
        {0x41, 0x42},
        {0x41, 0x41, 0x41},
        {0x00, 0xFF, 0x00, 0xFF},
        {'h', 'e', 'l', 'l', 'o', '!', '\n'},
    };

    for (const auto& in : inputs) {
        std::vector<uint8_t> out(bdf_compress_bound(in.size()));
        DeflateBlockEncoder enc;
        enc.init(32768u);
        enc.begin_stream(out.data(), out.size());
        enc.begin_block(in.data(), static_cast<uint32_t>(in.size()));
        for (uint8_t b : in) {
            enc.emit_literal(b);
        }
        (void)enc.end_block(true);
        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        assert(csize > 0);
        verify_raw_deflate_roundtrip(out.data(), csize, in.data(), in.size(), "tiny_encoder");

        // Also test through OptimalParser
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 258;
        mf_cfg.dictsize      = 32768;
        mf_cfg.overrun       = lz::engine::overrun_for(258);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 258;
        pcfg.block_size    = 32768;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> padded = in;
        padded.resize(in.size() + mf_cfg.overrun, 0);
        std::vector<uint8_t> out2(bdf_compress_bound(in.size()));

        using Parser   = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::GlobalStats>;
        using Pipeline = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Pipeline mf;
        mf.init_parser(padded.data(), in.size(), pcfg);
        mf.model().init(pcfg.block_size, out2.data(), out2.size());
        mf.init(mf_cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize2 = mf.model().finish();
        assert(!mf.model().overflow());
        assert(csize2 > 0);
        verify_raw_deflate_roundtrip(out2.data(), csize2, in.data(), in.size(), "tiny_parser");
    }
    std::printf("[PASS] test_02_tiny_inputs\n");
}

// ============================================================================
// Test 3: Literal-only block (0 matches) - degenerate offset Huffman tree
// ============================================================================
void test_03_literal_only_block() {
    // Heavily skewed 4-symbol alphabet of 8000 bytes guarantees Dynamic Huffman wins
    // with 0 matches (all freqs.offset[] == 0), exercising degenerate offset tree code.
    std::mt19937 rng(123);
    std::vector<uint8_t> in(8000);
    for (size_t i = 0; i < in.size(); ++i) {
        const uint32_t r = rng() % 100u;
        in[i] = (r < 60u) ? 'a' : (r < 85u ? 'b' : (r < 95u ? 'c' : 'd'));
    }

    std::vector<uint8_t> out(bdf_compress_bound(in.size()));
    DeflateBlockEncoder enc;
    enc.init(static_cast<uint32_t>(in.size()));
    enc.begin_stream(out.data(), out.size());
    enc.begin_block(in.data(), static_cast<uint32_t>(in.size()));
    for (uint8_t b : in) {
        enc.emit_literal(b);
    }
    const bdf_lens& lens = enc.end_block(true);
    const size_t csize = enc.finish_stream();

    assert(!enc.overflow());
    assert(csize > 0);
    assert(csize < in.size() / 2u); // Dynamic Huffman must compress 4-symbol data well
    // Offset code must have valid non-zero degenerate lengths (symbols 0 and 1)
    assert(lens.offset[0] == 1u && lens.offset[1] == 1u);
    verify_raw_deflate_roundtrip(out.data(), csize, in.data(), in.size(), "literal_only");
    std::printf("[PASS] test_03_literal_only_block\n");
}

// ============================================================================
// Test 4: Long RLE ('A' * 100000) - len == 258 (slot 28, 0 extra bits)
// ============================================================================
void test_04_long_rle() {
    const size_t n = 100000u;
    std::vector<uint8_t> in(n, 'A');

    // 4a. Direct encoder with explicit len == 258 matches across 3 blocks
    {
        const uint32_t block_size = 32768u;
        std::vector<uint8_t> out(bdf_compress_bound(n));
        DeflateBlockEncoder enc;
        enc.init(block_size);
        enc.begin_stream(out.data(), out.size());

        size_t pos = 0;
        while (pos < n) {
            const uint32_t blen = static_cast<uint32_t>(std::min<size_t>(block_size, n - pos));
            const bool is_final = (pos + blen == n);
            enc.begin_block(in.data() + pos, blen);

            uint32_t i = 0;
            if (pos == 0) {
                enc.emit_literal('A');
                i = 1;
            }
            while (i + 3u <= blen) {
                const uint32_t mlen = std::min<uint32_t>(BDF_MAX_MATCH_LEN, blen - i);
                enc.emit_match(mlen, 1u);
                i += mlen;
            }
            while (i < blen) {
                enc.emit_literal('A');
                ++i;
            }
            (void)enc.end_block(is_final);
            pos += blen;
        }
        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        assert(csize > 0 && csize < 500u);
        verify_raw_deflate_roundtrip(out.data(), csize, in.data(), n, "long_rle_encoder");
    }

    // 4b. Full MatchFinder + OptimalParser<DeflateBackendModel>
    {
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 258;
        mf_cfg.dictsize      = 32768;
        mf_cfg.overrun       = lz::engine::overrun_for(258);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 258;
        pcfg.block_size    = 32768;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> padded = in;
        padded.resize(n + mf_cfg.overrun, 0);
        std::vector<uint8_t> out(bdf_compress_bound(n));

        using Parser   = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::GlobalStats>;
        using Pipeline = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Pipeline mf;
        mf.init_parser(padded.data(), n, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(mf_cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0 && csize < 500u);
        assert(mf.model().total_blocks() == 4);
        verify_raw_deflate_roundtrip(out.data(), csize, in.data(), n, "long_rle_parser");
    }
    std::printf("[PASS] test_04_long_rle\n");
}

// ============================================================================
// Test 5: Exact 32768 offset boundary
// ============================================================================
void test_05_exact_32768_offset() {
    // Build a buffer with a unique 16-byte pattern at pos=0 and repeated at pos=32768
    const size_t n = 32768u + 32u;
    std::vector<uint8_t> in = make_random_data(n, 777);
    const char pat[17] = "BOUNDARY_32768!!";
    std::memcpy(in.data(), pat, 16);
    std::memcpy(in.data() + 32768u, pat, 16);

    // 5a. Direct encoder emits exact offset == 32768 (slot 29)
    {
        std::vector<uint8_t> out(bdf_compress_bound(n));
        DeflateBlockEncoder enc;
        enc.init(static_cast<uint32_t>(n));
        enc.begin_stream(out.data(), out.size());
        enc.begin_block(in.data(), static_cast<uint32_t>(n));
        for (size_t i = 0; i < 32768u; ++i) {
            enc.emit_literal(in[i]);
        }
        assert(bdf_get_offset_slot(32768u) == 29u);
        enc.emit_match(16u, 32768u);
        for (size_t i = 32768u + 16u; i < n; ++i) {
            enc.emit_literal(in[i]);
        }
        (void)enc.end_block(true);
        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        assert(csize > 0);
        verify_raw_deflate_roundtrip(out.data(), csize, in.data(), n, "offset_32768_direct");
    }

    // 5b. MatchFinder with dictsize=32768: pattern at 32768 IS matched; pattern at 32769 is NOT
    {
        const size_t n2 = 32769u + 32u;
        std::vector<uint8_t> in2 = make_random_data(n2, 888);
        std::memcpy(in2.data(), pat, 16);
        std::memcpy(in2.data() + 32769u, pat, 16);

        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 5;
        mf_cfg.max_match_len = 258;
        mf_cfg.dictsize      = 32768;
        mf_cfg.hash_bits     = 15;
        mf_cfg.overrun       = lz::engine::overrun_for(258);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 5;
        pcfg.max_match_len = 258;
        pcfg.block_size    = 65536;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> padded = in2;
        padded.resize(n2 + mf_cfg.overrun, 0);
        std::vector<uint8_t> out(bdf_compress_bound(n2));

        using Parser   = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::GlobalStats>;
        using Pipeline = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Pipeline mf;
        mf.init_parser(padded.data(), n2, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(mf_cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        // If offset 32769 had been emitted, DeflateBackendModel::dist_price/emit_match assert would fire
        assert(!mf.model().overflow());
        assert(csize > 0);
        verify_raw_deflate_roundtrip(out.data(), csize, in2.data(), n2, "offset_32769_excluded");
    }
    std::printf("[PASS] test_05_exact_32768_offset\n");
}

// ============================================================================
// Test 6: All length slots (3..258) & all offset slots (1..32768)
// ============================================================================
void test_06_all_length_and_offset_slots() {
    // 6a. Exhaustive verification of bdf_get_offset_slot(1..32768)
    for (uint32_t d = 1u; d <= 32768u; ++d) {
        assert(bdf_get_offset_slot(d) == ref_offset_slot(d));
    }
    assert(bdf_length_slot[3] == 0u);
    assert(bdf_length_slot[257] == 27u);
    assert(bdf_length_slot[258] == 28u);
    assert(bdf_extra_length_bits[28] == 0u);

    // 6b. Synthetic stream containing one match of EVERY length 3..258 and
    // representative offsets covering EVERY offset slot 0..29 (min and max of each slot).
    std::vector<uint8_t> data = make_random_data(32768u, 2026);
    std::vector<Sequence> seqs;
    seqs.push_back(Sequence{32768u, 0u, 0u}); // prefix literals (will be merged cleanly below)
    seqs.clear();

    uint32_t pending_lits = 32768u;
    auto append_match = [&](uint32_t len, uint32_t offset) {
        assert(offset >= 1u && offset <= data.size());
        const size_t start = data.size();
        for (uint32_t k = 0; k < len; ++k) {
            data.push_back(data[start - offset + k]);
        }
        seqs.push_back(Sequence{pending_lits, static_cast<uint16_t>(len), static_cast<uint16_t>(offset)});
        pending_lits = 0u;
    };

    // Every length 3..258
    for (uint32_t len = 3u; len <= 258u; ++len) {
        const uint32_t offset = 1u + ((len * 97u) % 32768u);
        append_match(len, offset);
    }

    // Every offset slot 0..29 (both lower and upper boundary of each slot)
    static const uint32_t kSlotBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    for (uint32_t s = 0; s < 30u; ++s) {
        const uint32_t lo = kSlotBase[s];
        const uint32_t hi = (s + 1u < 30u) ? (kSlotBase[s + 1u] - 1u) : 32768u;
        assert(bdf_get_offset_slot(lo) == s);
        assert(bdf_get_offset_slot(hi) == s);
        append_match(5u + (s % 13u), lo);
        if (hi != lo) {
            append_match(7u + (s % 17u), hi);
        }
    }

    // Encode in one block (total length ~70 KiB)
    std::vector<uint8_t> out(bdf_compress_bound(data.size()));
    DeflateBlockEncoder enc;
    enc.init(static_cast<uint32_t>(data.size()));
    enc.begin_stream(out.data(), out.size());
    (void)enc.encode_block(data.data(), static_cast<uint32_t>(data.size()),
                           seqs.data(), seqs.size(), true);
    const size_t csize = enc.finish_stream();
    assert(!enc.overflow());
    assert(csize > 0);
    verify_raw_deflate_roundtrip(out.data(), csize, data.data(), data.size(), "all_len_and_offset_slots");
    std::printf("[PASS] test_06_all_length_and_offset_slots\n");
}

// ============================================================================
// Test 7: Incompressible random data (128 KiB) -> Stored block splitting (>65535)
// ============================================================================
void test_07_incompressible_stored_blocks() {
    const size_t n = 131072u; // 128 KiB > 65535 -> splits into 65535 + 65535 + 2
    std::vector<uint8_t> rnd = make_random_data(n, 9999);

    // 7a. Standalone 128 KiB random block
    {
        std::vector<uint8_t> out(bdf_compress_bound(n));
        DeflateBlockEncoder enc;
        enc.init(static_cast<uint32_t>(n));
        enc.begin_stream(out.data(), out.size());
        enc.begin_block(rnd.data(), static_cast<uint32_t>(n));
        for (uint8_t b : rnd) {
            enc.emit_literal(b);
        }
        (void)enc.end_block(true);
        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        // 3 stored blocks: 5 bytes header each -> exact size = 131072 + 15 = 131087
        assert(csize == n + 15u);
        verify_raw_deflate_roundtrip(out.data(), csize, rnd.data(), n, "stored_128k");
    }

    // 7b. Preceded by small static blocks of varying lengths (1..16) to exercise all bitcount (0..7)
    //     alignments before the Stored block header (including bitcount > 5).
    for (uint32_t prefix_len = 1u; prefix_len <= 16u; ++prefix_len) {
        std::vector<uint8_t> combined;
        combined.reserve(prefix_len + n);
        for (uint32_t k = 0; k < prefix_len; ++k) {
            combined.push_back(static_cast<uint8_t>('A' + (k & 3u)));
        }
        combined.insert(combined.end(), rnd.begin(), rnd.end());

        std::vector<uint8_t> out(bdf_compress_bound(combined.size()));
        DeflateBlockEncoder enc;
        enc.init(static_cast<uint32_t>(n));
        enc.begin_stream(out.data(), out.size());

        // Block 0: tiny non-final prefix block (leaves arbitrary bitcount in 0..7)
        enc.begin_block(combined.data(), prefix_len);
        for (uint32_t k = 0; k < prefix_len; ++k) {
            enc.emit_literal(combined[k]);
        }
        (void)enc.end_block(false);

        // Block 1: 128 KiB incompressible stored final block
        enc.begin_block(combined.data() + prefix_len, static_cast<uint32_t>(n));
        for (size_t k = 0; k < n; ++k) {
            enc.emit_literal(rnd[k]);
        }
        (void)enc.end_block(true);

        const size_t csize = enc.finish_stream();
        assert(!enc.overflow());
        assert(csize > 0);
        verify_raw_deflate_roundtrip(out.data(), csize, combined.data(), combined.size(),
                                     "stored_after_non_aligned");
    }
    std::printf("[PASS] test_07_incompressible_stored_blocks\n");
}

// ============================================================================
// Test 8: Multi-block heterogeneous stream (5 blocks mixing random, ASCII, RLE, binary)
// ============================================================================
void test_08_multiblock_heterogeneous() {
    const uint32_t block_size = 32768u;
    std::vector<uint8_t> stream;
    stream.reserve(block_size * 5u);

    auto blk0 = make_random_data(block_size, 101);           // Stored
    auto blk1 = make_text_corpus(block_size);                // Dynamic ASCII text
    std::vector<uint8_t> blk2(block_size, 'X');              // Extreme RLE
    auto blk3 = make_text_corpus(block_size);                // Text again
    std::vector<uint8_t> blk4(block_size / 2u);              // Partial final skewed binary block
    for (size_t i = 0; i < blk4.size(); ++i) {
        blk4[i] = static_cast<uint8_t>((i * 13u) & 0x0Fu);
    }

    stream.insert(stream.end(), blk0.begin(), blk0.end());
    stream.insert(stream.end(), blk1.begin(), blk1.end());
    stream.insert(stream.end(), blk2.begin(), blk2.end());
    stream.insert(stream.end(), blk3.begin(), blk3.end());
    stream.insert(stream.end(), blk4.begin(), blk4.end());

    const size_t n = stream.size();

    for (uint32_t skip_len : {64u, 258u, std::numeric_limits<uint32_t>::max()}) {
        lz::engine::MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len  = 3;
        mf_cfg.max_match_len  = 258;
        mf_cfg.dictsize       = 32768;
        mf_cfg.hash_bits      = 15;
        mf_cfg.skip_match_len = skip_len;
        mf_cfg.overrun        = lz::engine::overrun_for(258);

        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 258;
        pcfg.block_size    = block_size;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> padded = stream;
        padded.resize(n + mf_cfg.overrun, 0);
        std::vector<uint8_t> out(bdf_compress_bound(n));

        using Parser   = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::GlobalStats>;
        using Pipeline = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Pipeline mf;
        mf.init_parser(padded.data(), n, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(mf_cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0);
        assert(mf.model().total_blocks() == 5);
        verify_raw_deflate_roundtrip(out.data(), csize, stream.data(), n, "multiblock_heterogeneous");
    }
    std::printf("[PASS] test_08_multiblock_heterogeneous\n");
}

// ============================================================================
// Test 9: Batch API (Mode B Sequence[]) matches Mode A (emit_literal/emit_match)
// ============================================================================
void test_09_batch_api_equivalence() {
    // Construct a buffer with known literal runs, matches, and trailing literals
    std::vector<uint8_t> data = {
        'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',  // 8 literals
        'a', 'b', 'c', 'd', 'e', 'f',            // match len=6, offset=8
        'X', 'Y',                                // 2 literals
        'b', 'c', 'd', 'e',                      // match len=4, offset=15
        '1', '2', '3', '4', '5'                  // 5 trailing literals
    };
    const std::vector<Sequence> seqs = {
        Sequence{8u, 6u, 8u},
        Sequence{2u, 4u, 15u},
        Sequence{5u, 0u, 0u},
    };

    // Mode A
    std::vector<uint8_t> out_a(bdf_compress_bound(data.size()));
    size_t csize_a = 0;
    {
        DeflateBlockEncoder enc;
        enc.init(1024u);
        enc.begin_stream(out_a.data(), out_a.size());
        enc.begin_block(data.data(), static_cast<uint32_t>(data.size()));
        size_t p = 0;
        for (const Sequence& s : seqs) {
            for (uint32_t k = 0; k < s.lit_len; ++k) {
                enc.emit_literal(data[p++]);
            }
            if (s.match_len != 0) {
                enc.emit_match(s.match_len, s.offset);
                p += s.match_len;
            }
        }
        assert(p == data.size());
        (void)enc.end_block(true);
        csize_a = enc.finish_stream();
        assert(!enc.overflow());
    }

    // Mode B
    std::vector<uint8_t> out_b(bdf_compress_bound(data.size()));
    size_t csize_b = 0;
    {
        DeflateBlockEncoder enc;
        enc.init(1024u);
        enc.begin_stream(out_b.data(), out_b.size());
        (void)enc.encode_block(data.data(), static_cast<uint32_t>(data.size()),
                               seqs.data(), seqs.size(), true);
        csize_b = enc.finish_stream();
        assert(!enc.overflow());
    }

    assert(csize_a == csize_b);
    assert(std::memcmp(out_a.data(), out_b.data(), csize_a) == 0);
    verify_raw_deflate_roundtrip(out_a.data(), csize_a, data.data(), data.size(), "batch_mode_a");
    verify_raw_deflate_roundtrip(out_b.data(), csize_b, data.data(), data.size(), "batch_mode_b");
    std::printf("[PASS] test_09_batch_api_equivalence\n");
}

// ============================================================================
// Test 10: Output buffer overflow handling (with canary guard bytes)
// ============================================================================
void test_10_output_buffer_overflow() {
    auto in = make_text_corpus(16384u);

    // Measure exact compressed size first
    std::vector<uint8_t> full_out(bdf_compress_bound(in.size()));
    size_t expected_size = 0;
    {
        DeflateBlockEncoder enc;
        enc.init(static_cast<uint32_t>(in.size()));
        enc.begin_stream(full_out.data(), full_out.size());
        enc.begin_block(in.data(), static_cast<uint32_t>(in.size()));
        for (uint8_t b : in) {
            enc.emit_literal(b);
        }
        (void)enc.end_block(true);
        expected_size = enc.finish_stream();
        assert(!enc.overflow());
        assert(expected_size > 16u);
    }

    const size_t kCanary = 64u;
    const uint8_t kMagic = 0xCDu;

    auto run_with_cap = [&](size_t cap, bool expect_overflow) {
        std::vector<uint8_t> guarded(kCanary + cap + kCanary, kMagic);
        uint8_t* dst = guarded.data() + kCanary;

        DeflateBlockEncoder enc;
        enc.init(static_cast<uint32_t>(in.size()));
        enc.begin_stream(dst, cap);
        enc.begin_block(in.data(), static_cast<uint32_t>(in.size()));
        for (uint8_t b : in) {
            enc.emit_literal(b);
        }
        (void)enc.end_block(true);
        const size_t csize = enc.finish_stream();

        if (expect_overflow) {
            assert(enc.overflow());
            assert(csize == 0);
        } else {
            assert(!enc.overflow());
            assert(csize == expected_size);
            verify_raw_deflate_roundtrip(dst, csize, in.data(), in.size(), "overflow_exact_fit");
        }

        // Verify zero out-of-bounds writes into pre- and post-canaries
        for (size_t i = 0; i < kCanary; ++i) {
            assert(guarded[i] == kMagic);
            assert(guarded[kCanary + cap + i] == kMagic);
        }
    };

    run_with_cap(0u, true);
    run_with_cap(4u, true);
    run_with_cap(expected_size - 1u, true);
    run_with_cap(expected_size, false);
    std::printf("[PASS] test_10_output_buffer_overflow\n");
}

// ============================================================================
// Test 11: Full MatchFinder (1-layer HC, 3-layer HC, BT) + OptimalParser integration
// ============================================================================
void test_11_full_pipeline_integration() {
    auto text = make_text_corpus(96000u);
    // Append a binary section with short & long repeating patterns
    std::vector<uint8_t> corpus = text;
    for (size_t i = 0; i < 16384u; ++i) {
        corpus.push_back(static_cast<uint8_t>((i * 7u + (i >> 5)) & 0xFFu));
    }
    const size_t n = corpus.size();
    const uint32_t overrun = lz::engine::overrun_for(258);
    std::vector<uint8_t> padded = corpus;
    padded.resize(n + overrun, 0);

    lz::engine::OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = 258;
    pcfg.block_size    = 32768;
    pcfg.overrun       = overrun;

    // 11a. Single-layer HC (4..258)
    {
        lz::engine::MatchFinderConfig cfg;
        cfg.min_match_len = 4;
        cfg.max_match_len = 258;
        cfg.dictsize      = 32768;
        cfg.hash_bits     = 15;
        cfg.max_chain_len = 16;
        cfg.overrun       = overrun;

        lz::engine::OptimalParserConfig pcfg4 = pcfg;
        pcfg4.min_match_len = 4;

        std::vector<uint8_t> out(bdf_compress_bound(n));
        using Parser = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::ParserMatchStats>;
        using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;

        Hc1 mf;
        mf.init_parser(padded.data(), n, pcfg4);
        mf.model().init(pcfg4.block_size, out.data(), out.size());
        mf.init(cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0 && csize < n);
        verify_raw_deflate_roundtrip(out.data(), csize, corpus.data(), n, "pipeline_hc1");
    }

    // 11b. Three-layer HC (3..3 + 4..4 + 5..258)
    {
        lz::engine::MatchFinderConfig c3, c4, c5;
        c3.min_match_len = 3; c3.max_match_len = 3;   c3.tag_size = 1; c3.dictsize = 32768; c3.hash_bits = 14; c3.overrun = overrun;
        c4.min_match_len = 4; c4.max_match_len = 4;   c4.tag_size = 1; c4.dictsize = 32768; c4.hash_bits = 15; c4.overrun = overrun;
        c5.min_match_len = 5; c5.max_match_len = 258; c5.tag_size = 4; c5.dictsize = 32768; c5.hash_bits = 14; c5.overrun = overrun;

        std::vector<uint8_t> out(bdf_compress_bound(n));
        using Parser = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::ParserMatchStats>;
        using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;
        using Hc2    = lz::engine::MatchFinder<Hc1, lz::cli::MatchFinderStats>;
        using Hc3    = lz::engine::MatchFinder<Hc2, lz::cli::MatchFinderStats>;

        Hc3 mf;
        mf.init_parser(padded.data(), n, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(c5);
        mf.next_layer().init(c4);
        mf.next_layer().next_layer().init(c3);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0 && csize < n);
        verify_raw_deflate_roundtrip(out.data(), csize, corpus.data(), n, "pipeline_hc3");
    }

    // 11c. BinaryTreeMF (bt3..258)
    {
        lz::engine::MatchFinderConfig cfg;
        cfg.min_match_len = 3;
        cfg.max_match_len = 258;
        cfg.tag_size      = 0;
        cfg.dictsize      = 32768;
        cfg.hash_bits     = 15;
        cfg.max_chain_len = 32;
        cfg.binary_tree   = true;
        cfg.overrun       = overrun;

        std::vector<uint8_t> out(bdf_compress_bound(n));
        using Parser = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::ParserMatchStats>;
        using Bt1    = lz::engine::BinaryTreeMF<Parser, lz::cli::MatchFinderStats>;

        Bt1 mf;
        mf.init_parser(padded.data(), n, pcfg);
        mf.model().init(pcfg.block_size, out.data(), out.size());
        mf.init(cfg);
        lz::engine::find_matches_reference(mf);
        const size_t csize = mf.model().finish();

        assert(!mf.model().overflow());
        assert(csize > 0 && csize < n);
        verify_raw_deflate_roundtrip(out.data(), csize, corpus.data(), n, "pipeline_bt1");
    }

    // 11c2. Extremely small blocks (-b1b, -b8b) on incompressible random data
    {
        const std::vector<uint8_t> rnd = make_random_data(2048u, 112233u);
        std::vector<uint8_t> rnd_pad = rnd;
        rnd_pad.resize(rnd.size() + overrun, 0);
        lz::engine::MatchFinderConfig cfg;
        cfg.min_match_len = 4; cfg.max_match_len = 258; cfg.dictsize = 2048;
        cfg.hash_bits = 10; cfg.max_chain_len = 8; cfg.overrun = overrun;
        using Parser = lz::engine::OptimalParser<DeflateBackendModel, lz::cli::ParserMatchStats>;
        using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;
        for (uint32_t bsz : {1u, 8u}) {
            lz::engine::OptimalParserConfig pcfg_tiny = pcfg;
            pcfg_tiny.min_match_len = 4;
            pcfg_tiny.block_size    = bsz;
            const size_t bound = DeflateBackendModel::compress_bound(rnd.size(), bsz);
            assert(bound > bdf_compress_bound(rnd.size()));
            std::vector<uint8_t> out(bound);
            Hc1 mf;
            mf.init_parser(rnd_pad.data(), rnd.size(), pcfg_tiny);
            mf.model().init(pcfg_tiny.block_size, out.data(), out.size());
            mf.init(cfg);
            lz::engine::find_matches_reference(mf);
            const size_t csize = mf.model().finish();
            assert(!mf.model().overflow() && csize > 0 && csize <= bound);
            verify_raw_deflate_roundtrip(out.data(), csize, rnd.data(), rnd.size(), "pipeline_tiny_block");
        }
    }

    // 11d. CLI -o option parsing (implicitly enables DEFLATE with -deflate defaults) & RFC 1951 validation
    {
        char arg0[] = "lz";
        char arg1[] = "-oout.raw";
        char arg2[] = "dummy.bin";
        char* argv[] = {arg0, arg1, arg2};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.deflate_codec);
        assert(std::strcmp(opts.output_filename, "out.raw") == 0);
        assert(lz::cli::resolve(opts, 1000000u));
        assert(opts.num_layers == 1);
        assert(opts.layers[0].dictsize == 32768u);
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].max_match_len == 258u);
        assert(opts.layers[0].hash_bits == 11u); // 128 KiB / (8 * 8) = 2048 = 2^11
    }
    {
        // Reject dictsize > 32768 with -o
        char arg0[] = "lz";
        char arg1[] = "-o";
        char arg2[] = "out.raw";
        char arg3[] = "-d64k";
        char arg4[] = "dummy.bin";
        char* argv[] = {arg0, arg1, arg2, arg3, arg4};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(!lz::cli::resolve(opts, 1000000u));
    }
    {
        // Separate --deflate flag must be rejected
        char arg0[] = "lz";
        char arg1[] = "--deflate";
        char arg2[] = "dummy.bin";
        char* argv[] = {arg0, arg1, arg2};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
    }

    std::printf("[PASS] test_11_full_pipeline_integration\n");
}

// Test 12: Multi-chunk bit carry-over (bdf_bitstream_reset_dst) & Z_SYNC_FLUSH
void test_12_bit_carry_and_sync_flush() {
    bulatlz_deflate_block_encoder enc;
    assert(bulatlz_deflate_block_encoder_init(&enc));
    assert(bulatlz_deflate_block_encoder_prepare_block_cap(&enc, 4096u));
    std::vector<uint8_t> scratch(4096u);
    // 12a. Multi-chunk bit carry-over across all 8 bit alignments (0..7) vs single-buffer stream
    {
        // Byte 0xA0 has a 9-bit Fixed Huffman code; {2, 16, 1} emits 3+18+8+5+7 = 41 bits (1 mod 8).
        const std::vector<uint8_t> blk(18u, 0xA0u);
        const std::vector<uint8_t> expected(9u * 18u, 0xA0u);
        std::vector<uint8_t>       single(4096u);
        bulatlz_deflate_block_encoder_begin_stream(&enc, single.data(), single.size());
        for (uint32_t b = 0u; b < 9u; ++b) {
            const bulatlz_deflate_seq s{2u, 16u, 1u};
            bulatlz_deflate_block_encoder_encode_block(&enc, blk.data(), 18u, &s, 1u, b == 8u);
        }
        const size_t single_sz = bulatlz_deflate_block_encoder_finish_stream(&enc);
        assert(!bulatlz_deflate_block_encoder_overflow(&enc) && single_sz > 0u);

        uint32_t carried_bits = 0u;
        std::vector<uint8_t> chunked;
        bulatlz_deflate_block_encoder_reset_stream(&enc);
        for (uint32_t b = 0u; b < 9u; ++b) {
            const bulatlz_deflate_seq s{2u, 16u, 1u};
            bulatlz_deflate_block_encoder_begin_chunk(&enc, scratch.data(), scratch.size());
            bulatlz_deflate_block_encoder_encode_block(&enc, blk.data(), 18u, &s, 1u, b == 8u);
            if (b < 8u) {
                carried_bits |= (1u << enc.os.bitcount);
            }
            const size_t w = (b == 8u) ? bulatlz_deflate_block_encoder_finish_stream(&enc)
                                       : bulatlz_deflate_block_encoder_bytes_written(&enc);
            assert(!bulatlz_deflate_block_encoder_overflow(&enc));
            chunked.insert(chunked.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(w));
        }
        assert(carried_bits == 0xFFu);
        assert(chunked.size() == single_sz && std::memcmp(chunked.data(), single.data(), single_sz) == 0);
        verify_raw_deflate_roundtrip(chunked.data(), chunked.size(), expected.data(), expected.size(), "bit_carry");
    }

    // 12b. Z_SYNC_FLUSH across all 8 bit alignments (0..7) + tight overflow boundary
    {
        uint32_t seen_bitcounts = 0u;
        std::vector<uint8_t> stream, expected;
        bulatlz_deflate_block_encoder_reset_stream(&enc);
        for (uint32_t k = 1u; k <= 8u; ++k) {
            // 9-bit literal 0xA0 repeated k times + match(16, 1) -> (23 + 9*k) mod 8 covers 0..7
            const std::vector<uint8_t> blk(k + 16u, 0xA0u);
            const bulatlz_deflate_seq  s{k, 16u, 1u};
            bulatlz_deflate_block_encoder_begin_chunk(&enc, scratch.data(), scratch.size());
            bulatlz_deflate_block_encoder_encode_block(&enc, blk.data(), k + 16u, &s, 1u, false);
            seen_bitcounts |= (1u << enc.os.bitcount);
            bulatlz_deflate_block_encoder_emit_sync_flush(&enc);
            assert(!bulatlz_deflate_block_encoder_overflow(&enc));
            assert(enc.os.bitcount == 0u && enc.os.bitbuf == 0u);
            const size_t w = bulatlz_deflate_block_encoder_bytes_written(&enc);
            assert(w >= 5u && scratch[w - 4u] == 0x00u && scratch[w - 3u] == 0x00u &&
                   scratch[w - 2u] == 0xFFu && scratch[w - 1u] == 0xFFu);
            stream.insert(stream.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(w));
            expected.insert(expected.end(), blk.begin(), blk.end());
        }
        assert(seen_bitcounts == 0xFFu);

        bulatlz_deflate_block_encoder_begin_chunk(&enc, scratch.data(), scratch.size());
        bulatlz_deflate_block_encoder_encode_empty_final_block(&enc);
        const size_t tail_w = bulatlz_deflate_block_encoder_finish_stream(&enc);
        assert(!bulatlz_deflate_block_encoder_overflow(&enc) && tail_w == 2u);
        stream.insert(stream.end(), scratch.begin(), scratch.begin() + static_cast<ptrdiff_t>(tail_w));
        verify_raw_deflate_roundtrip(stream.data(), stream.size(), expected.data(), expected.size(), "sync_flush");

        uint8_t tiny[4]{};
        bulatlz_deflate_block_encoder_begin_stream(&enc, tiny, sizeof(tiny));
        bulatlz_deflate_block_encoder_emit_sync_flush(&enc);
        assert(bulatlz_deflate_block_encoder_overflow(&enc));
        assert(bulatlz_deflate_block_encoder_bytes_written(&enc) == 0u);
    }

    bulatlz_deflate_block_encoder_destroy(&enc);
    std::printf("[PASS] test_12_bit_carry_and_sync_flush\n");
}

} // namespace

int main() {
    test_01_empty_input();
    test_02_tiny_inputs();
    test_03_literal_only_block();
    test_04_long_rle();
    test_05_exact_32768_offset();
    test_06_all_length_and_offset_slots();
    test_07_incompressible_stored_blocks();
    test_08_multiblock_heterogeneous();
    test_09_batch_api_equivalence();
    test_10_output_buffer_overflow();
    test_11_full_pipeline_integration();
    test_12_bit_carry_and_sync_flush();

#ifdef BULATLZ_HAS_ZLIB
    std::printf("All 12 DEFLATE backend tests passed.\n");
#else
    std::printf("All 12 DEFLATE backend tests passed (built without zlib; inflate round-trip skipped).\n");
#endif
    return 0;
}
