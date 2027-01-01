// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Reference C++ hash-chain MatchFinder & NextLayer stack unit tests (research/engine/opt-mf.hpp).
// Test index:
//   - test_finder_integration              : MatchFinder + OptimalParser end-to-end integration
//   - test_callback_counts                 : match/insert callback invocation counts
//   - test_nested_call_order_and_skip      : multi-layer NextLayer call order and -s skipping
//   - test_finder_short_buffer             : buffer shorter than max_match_len
//   - test_prev_exact_size_no_wrap         : prev[] boundary without premature dict wrap
//   - test_skip_insert                     : skip-insertion semantics on long matches
//   - test_w_zero_and_one                  : chain width W=0 (hash-only) and W=1 edge cases
//   - test_tag_sizes                       : 8/16/32-bit hash tag widths
//   - test_fixed_match_length              : fixed-length match layer (min == max)
//   - test_match_finder_zero_length_buffer : empty / zero-length buffer safety

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "research/config.hpp"
#include "research/engine/encoder.hpp"
#include "research/engine/opt-mf.hpp"
#include "research/engine/opt-parser.hpp"
#include "research/stats.hpp"

namespace {

using namespace lz::cli;
using namespace lz::engine;

void test_finder_integration() {
    MatchFinderConfig fcfg;
    fcfg.min_match_len  = 5;
    fcfg.max_match_len  = 64;
    fcfg.dictsize       = 4096;
    fcfg.hash_bits      = 10;
    fcfg.max_chain_len  = 8;
    fcfg.skip_match_len = 64;
    fcfg.overrun        = overrun_for(fcfg.max_match_len);

    OptimalParserConfig pcfg;
    pcfg.min_match_len = 5;
    pcfg.max_match_len = 64;
    pcfg.block_size    = 1024;
    pcfg.overrun       = fcfg.overrun;

    const size_t filesize = 4096;
    std::vector<uint8_t> buf(filesize, 0x41);
    buf.insert(buf.end(), fcfg.overrun, 0);

    using Parser   = OptimalParser<DeflatePriceModel, GlobalStats>;
    using Pipeline = MatchFinder<Parser, MatchFinderStats>;

    Pipeline mf;
    mf.init_parser(buf.data(), filesize, pcfg);
    mf.init(fcfg);
    find_matches_reference(mf);

    assert(mf.stats().positions_processed > 0);
    assert(mf.model().total_blocks() == 4);
    assert(mf.model().total_matches() > 0);
    assert(mf.model().total_price() > 0);
}

void test_callback_counts() {
    MatchFinderConfig fcfg;
    fcfg.min_match_len  = 5;
    fcfg.max_match_len  = 64;
    fcfg.dictsize       = 4096;
    fcfg.hash_bits      = 10;
    fcfg.max_chain_len  = 8;
    fcfg.skip_match_len = 64;
    fcfg.overrun        = overrun_for(fcfg.max_match_len);

    struct CountingGlobalStats : GlobalStats {
        uint64_t begins    = 0;
        uint64_t positions = 0;
        uint64_t matches   = 0;
        uint64_t ends      = 0;

        void reset() noexcept { begins = positions = matches = ends = 0; }
        void on_begin() noexcept { ++begins; }
        void on_position(uint32_t) noexcept { ++positions; }
        void on_match(uint32_t, uint32_t, uint32_t) noexcept { ++matches; }
        void on_end() noexcept { ++ends; }
    };

    struct CountingParser : NullParser<CountingGlobalStats> {
        using Parser = CountingParser;
        uint64_t parser_positions = 0;
        uint64_t parser_matches   = 0;

        uint32_t on_position(uint32_t curpos) noexcept {
            NullParser<CountingGlobalStats>::on_position(curpos);
            ++parser_positions;
            return 0;
        }
        void on_match(uint32_t, uint32_t, uint32_t) noexcept { ++parser_matches; }
    };

    const size_t filesize = 4096;
    std::vector<uint8_t> buf(filesize, 0x41);
    buf.insert(buf.end(), fcfg.overrun, 0);

    MatchFinder<CountingParser, MatchFinderStats> mf;
    mf.init_parser(buf.data(), filesize);
    mf.init(fcfg);
    find_matches_reference(mf);

    assert(mf.parser_positions == mf.stats().positions_processed);
    assert(mf.parser_matches == mf.stats().matches_emitted);
    assert(mf.begins == 1);
    assert(mf.ends == 1);
    assert(mf.positions == mf.stats().positions_processed);
    assert(mf.matches == mf.stats().matches_emitted);

    // The null parser must produce the same match stream
    MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf_null;
    mf_null.init_parser(buf.data(), filesize);
    mf_null.init(fcfg);
    find_matches_reference(mf_null);
    assert(mf_null.stats().positions_processed == mf.stats().positions_processed);
    assert(mf_null.stats().matches_emitted == mf.stats().matches_emitted);
}

void test_nested_call_order_and_skip() {
    MatchFinderConfig junior_cfg;
    junior_cfg.min_match_len  = 3;
    junior_cfg.max_match_len  = 3;
    junior_cfg.dictsize       = 4096;
    junior_cfg.hash_bits      = 10;
    junior_cfg.max_chain_len  = 8;
    junior_cfg.skip_match_len = 3;
    junior_cfg.overrun        = overrun_for(junior_cfg.max_match_len);

    MatchFinderConfig main_cfg;
    main_cfg.min_match_len  = 5;
    main_cfg.max_match_len  = 64;
    main_cfg.dictsize       = 4096;
    main_cfg.hash_bits      = 10;
    main_cfg.max_chain_len  = 8;
    main_cfg.skip_match_len = 100;
    main_cfg.overrun        = overrun_for(main_cfg.max_match_len);

    const size_t filesize = 256;
    std::vector<uint8_t> buf(filesize, 0x41);
    buf.insert(buf.end(), main_cfg.overrun, 0);

    // The junior layer alone reports its fixed-length skip on the second position.
    {
        MatchFinder<NullParser<GlobalStats>, MatchFinderStats> junior;
        junior.init_parser(buf.data(), filesize);
        junior.init(junior_cfg);
        junior.on_begin();
        assert(junior.on_position(0) == 0);
        assert(junior.on_position(1) == 3);
        junior.on_end();
    }

    // 2-layer pipeline check (3..3 inside 5..64)
    struct RecorderParser : NullParser<GlobalStats> {
        using Parser = RecorderParser;
        std::vector<uint32_t> lengths;
        void on_match(uint32_t, uint32_t, uint32_t len) noexcept { lengths.push_back(len); }
    };

    using Junior   = MatchFinder<RecorderParser, MatchFinderStats>;
    using Pipeline = MatchFinder<Junior, MatchFinderStats>;

    {
        Pipeline pipeline;
        pipeline.init_parser(buf.data(), filesize);
        pipeline.init(main_cfg);
        pipeline.next_layer().init(junior_cfg);
        pipeline.on_begin();

        assert(pipeline.on_position(0) == 0);
        assert(pipeline.lengths.empty());

        assert(pipeline.on_position(1) == 0);
        assert(pipeline.lengths.size() == 2);
        assert(pipeline.lengths[0] == 3);
        assert(pipeline.lengths[1] == 64);
        assert(pipeline.next_layer().stats().matches_emitted == 1);
        assert(pipeline.stats().matches_emitted == 1);
        pipeline.on_end();
    }

    // 3-layer pipeline check (3..3, 4..4, 5..64) & disabled middle layer (max_chain_len = 0)
    MatchFinderConfig mid_cfg;
    mid_cfg.min_match_len  = 4;
    mid_cfg.max_match_len  = 4;
    mid_cfg.dictsize       = 4096;
    mid_cfg.hash_bits      = 10;
    mid_cfg.max_chain_len  = 8;
    mid_cfg.skip_match_len = 4;
    mid_cfg.overrun        = overrun_for(mid_cfg.max_match_len);

    using Junior3 = MatchFinder<RecorderParser, MatchFinderStats>;
    using Mid3    = MatchFinder<Junior3, MatchFinderStats>;
    using Pipe3   = MatchFinder<Mid3, MatchFinderStats>;

    // 1. With mid_cfg.max_chain_len = 8
    {
        Pipe3 mf3;
        mf3.init_parser(buf.data(), filesize);
        mf3.init(main_cfg);
        mf3.next_layer().init(mid_cfg);
        mf3.next_layer().next_layer().init(junior_cfg);
        mf3.on_begin();

        assert(mf3.on_position(0) == 0);
        assert(mf3.lengths.empty());

        assert(mf3.on_position(1) == 0);
        assert(mf3.lengths.size() == 3);
        assert(mf3.lengths[0] == 3);
        assert(mf3.lengths[1] == 4);
        assert(mf3.lengths[2] == 64);
        mf3.on_end();
    }

    // 2. With mid_cfg.max_chain_len = 0 (middle layer disabled)
    {
        mid_cfg.max_chain_len = 0;
        Pipe3 mf3;
        mf3.init_parser(buf.data(), filesize);
        mf3.init(main_cfg);
        mf3.next_layer().init(mid_cfg);
        mf3.next_layer().next_layer().init(junior_cfg);
        mf3.on_begin();

        assert(mf3.on_position(0) == 0);
        assert(mf3.lengths.empty());

        assert(mf3.on_position(1) == 0);
        assert(mf3.lengths.size() == 2);
        assert(mf3.lengths[0] == 3);
        assert(mf3.lengths[1] == 64);

        mf3.insert_span(2, 5);
        assert(mf3.stats().positions_inserted_only == 3);
        assert(mf3.next_layer().stats().positions_inserted_only == 0);
        assert(mf3.next_layer().next_layer().stats().positions_inserted_only == 3);
        mf3.on_end();
    }

    // 3. Per-layer skip_insert: outer disabled (skip_insert = false), inner enabled (skip_insert = true)
    {
        MatchFinderConfig outer_no_insert = main_cfg;
        outer_no_insert.skip_insert       = false;
        outer_no_insert.skip_match_len    = 64;

        Pipeline mf2;
        mf2.init_parser(buf.data(), filesize);
        mf2.init(outer_no_insert);
        mf2.next_layer().init(junior_cfg);
        find_matches_reference(mf2);

        assert(mf2.stats().positions_inserted_only == 0);
        assert(mf2.next_layer().stats().positions_inserted_only > 0);
    }
}

void test_finder_short_buffer() {
    MatchFinderConfig fcfg;
    fcfg.min_match_len  = 5;
    fcfg.max_match_len  = 64;
    fcfg.dictsize       = 4096;
    fcfg.hash_bits      = 10;
    fcfg.max_chain_len  = 8;
    fcfg.skip_match_len = 64;
    fcfg.overrun        = overrun_for(fcfg.max_match_len);

    OptimalParserConfig pcfg;
    pcfg.min_match_len = 5;
    pcfg.max_match_len = 64;
    pcfg.block_size    = 16;
    pcfg.overrun       = fcfg.overrun;

    const size_t filesize = 40;
    std::vector<uint8_t> buf(filesize, 0x44);
    buf.insert(buf.end(), fcfg.overrun, 0);

    using Parser   = OptimalParser<DeflatePriceModel, GlobalStats>;
    using Pipeline = MatchFinder<Parser, MatchFinderStats>;

    // With overrun, the match finder indexes and searches the entire short buffer
    Pipeline mf;
    mf.init_parser(buf.data(), filesize, pcfg);
    mf.init(fcfg);
    find_matches_reference(mf);

    assert(mf.stats().positions_processed == filesize);
    assert(mf.model().total_matches() > 0);
    assert(mf.model().total_blocks() == 3);
}

void test_prev_exact_size_no_wrap() {
    MatchFinderConfig cfg;
    cfg.min_match_len  = 5;
    cfg.max_match_len  = 16;
    cfg.hash_bits      = 10;
    cfg.max_chain_len  = 8;
    cfg.skip_match_len = 16;
    cfg.overrun        = overrun_for(cfg.max_match_len);

    // 3000 bytes = 10 repeats of a 300-byte pattern, built to produce matches
    std::vector<uint8_t> pattern(300);
    for (uint32_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    }
    std::vector<uint8_t> buf;
    for (int rep = 0; rep < 10; ++rep) {
        buf.insert(buf.end(), pattern.begin(), pattern.end());
    }
    const size_t filesize = buf.size();
    buf.insert(buf.end(), cfg.overrun, 0);

    // dictsize >= bufsize: prev is sized to the buffer (no power-of-two
    // rounding) and indexed without masking. Non-power-of-two sizes must
    // behave identically.
    MatchFinder<NullParser<GlobalStats>, MatchFinderStats> wide_mf;
    wide_mf.init_parser(buf.data(), filesize);
    cfg.dictsize = 3000;
    wide_mf.init(cfg);
    find_matches_reference(wide_mf);

    MatchFinder<NullParser<GlobalStats>, MatchFinderStats> wider_mf;
    wider_mf.init_parser(buf.data(), filesize);
    cfg.dictsize = 6000;
    wider_mf.init(cfg);
    find_matches_reference(wider_mf);

    assert(wide_mf.stats().matches_emitted > 0);
    assert(wide_mf.stats().matches_emitted == wider_mf.stats().matches_emitted);
    assert(wide_mf.stats().matches_hash == wider_mf.stats().matches_hash);
}

void test_skip_insert() {
    MatchFinderConfig cfg;
    cfg.min_match_len  = 5;
    cfg.max_match_len  = 10;
    cfg.hash_bits      = 12;
    cfg.max_chain_len  = 4;
    cfg.skip_match_len = 5;
    cfg.overrun        = overrun_for(cfg.max_match_len);
    cfg.dictsize       = 1u << 20; // Also exercises the no-wrap prev path
    assert(cfg.dictsize >= 80);

    // "ABCDEABCDEZBCDEZ" + 64 filler bytes. The match at 5 has length 5, so the
    // span 6..9 is skipped. The 5-byte key "BCDEZ" starts inside that span and
    // repeats at 11: it can only be found if skipped positions are inserted.
    const char head[] = "ABCDEABCDEZBCDEZ";
    std::vector<uint8_t> buf(head, head + sizeof(head) - 1);
    for (uint32_t i = 0; i < 64; ++i) {
        buf.push_back(static_cast<uint8_t>(0x30 + (i * 7) % 10));
    }
    const size_t filesize = buf.size();
    buf.insert(buf.end(), cfg.overrun, 0);

    struct Recorder : NullParser<GlobalStats> {
        using Parser = Recorder;
        std::vector<uint32_t> positions;
        std::vector<uint32_t> matches_at;

        uint32_t on_position(uint32_t curpos) noexcept {
            NullParser<GlobalStats>::on_position(curpos);
            positions.push_back(curpos);
            return 0;
        }
        void on_match(uint32_t curpos, uint32_t, uint32_t) noexcept {
            matches_at.push_back(curpos);
        }
    };

    const auto has = [](const std::vector<uint32_t>& v, uint32_t x) {
        return std::find(v.begin(), v.end(), x) != v.end();
    };

    {
        cfg.skip_insert = true;
        MatchFinder<Recorder, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(has(mf.matches_at, 11));
        assert(mf.stats().positions_inserted_only > 0);
        // Skipped spans are inserted, not searched, so the parser never sees them
        assert(!has(mf.positions, 6));
        assert(!has(mf.positions, 9));
    }

    {
        cfg.skip_insert = false;
        MatchFinder<Recorder, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(!has(mf.matches_at, 11));
        assert(mf.stats().positions_inserted_only == 0);
    }
}

void test_w_zero_and_one() {
    // W = 0: empty MF, instant exit from on_position and insert_span, 0 positions/matches
    {
        MatchFinderConfig cfg;
        cfg.min_match_len = 5;
        cfg.max_match_len = 64;
        cfg.max_chain_len = 0;
        cfg.dictsize      = 4096;
        cfg.hash_bits     = 0;
        cfg.overrun       = overrun_for(cfg.max_match_len);

        const size_t filesize = 100;
        std::vector<uint8_t> buf(filesize, 0x41);
        buf.insert(buf.end(), cfg.overrun, 0);

        MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(mf.stats().positions_processed == 0);
        assert(mf.stats().matches_emitted == 0);
        assert(mf.stats().slots_inspected == 0);
        assert(mf.stats().candidates_by_way.empty());
        assert(mf.stats().matches_by_way.empty());
        assert(mf.stats().matches_per_pos_hist.empty());
        assert(mf.stats().candidates_per_pos_hist.empty());
        assert(mf.stats().match_len_hist.empty());

        // Direct call to MatchFinder methods
        assert(mf.on_position(0) == 0);
        mf.insert_span(1, 10);
        assert(mf.stats().positions_processed == 0);
        assert(mf.stats().positions_inserted_only == 0);
    }

    // W = 1: search only in head_, prev_ array is not allocated
    {
        MatchFinderConfig cfg;
        cfg.min_match_len = 5;
        cfg.max_match_len = 64;
        cfg.max_chain_len = 1;
        cfg.dictsize      = 4096;
        cfg.hash_bits     = 10;
        cfg.skip_match_len = 100;
        cfg.overrun       = overrun_for(cfg.max_match_len);

        const size_t filesize = 200;
        std::vector<uint8_t> buf(filesize, 0x42);
        buf.insert(buf.end(), cfg.overrun, 0);

        MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(mf.stats().positions_processed == filesize);
        assert(mf.stats().matches_emitted > 0);
        assert(mf.stats().matches_by_way.size() == 1);
        assert(mf.stats().candidates_by_way.size() == 1);
        assert(mf.stats().matches_by_way[0] == mf.stats().matches_emitted);
    }
}

void test_tag_sizes() {
    for (uint32_t tag_sz : {0u, 1u, 8u}) {
        MatchFinderConfig cfg;
        cfg.min_match_len = 5;
        cfg.max_match_len = 64;
        cfg.max_chain_len = 4;
        cfg.dictsize      = 4096;
        cfg.hash_bits     = 10;
        cfg.tag_size      = tag_sz;
        cfg.skip_match_len = 1000;
        cfg.overrun       = overrun_for(cfg.max_match_len);

        const size_t filesize = 200;
        std::vector<uint8_t> buf(filesize, 0x55);
        buf.insert(buf.end(), cfg.overrun, 0);

        MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(mf.stats().positions_processed == filesize);
        assert(mf.stats().matches_emitted > 0);

        if (tag_sz == 0) {
            // tag_size = 0: all inspected slots in dict become candidates
            assert(mf.stats().candidates_total == mf.stats().slots_in_dict);
            assert(mf.stats().candidates_by_tag_len[0] == mf.stats().candidates_total);
        } else {
            // All non-zero tag matches fall into <= tag_sz
            for (uint32_t t = tag_sz + 1; t <= WORD_BYTES; ++t) {
                assert(mf.stats().tag_match_len_hist[t] == 0);
                assert(mf.stats().candidates_by_tag_len[t] == 0);
            }
        }
    }
}

void test_fixed_match_length() {
    for (uint32_t len : {3u, 4u}) {
        MatchFinderConfig cfg;
        cfg.min_match_len  = len;
        cfg.max_match_len  = len;
        cfg.max_chain_len  = 4;
        cfg.dictsize       = 1024;
        cfg.hash_bits      = 10;
        cfg.skip_match_len = 0;
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const size_t filesize = 64;
        std::vector<uint8_t> buf(filesize, 0x58);
        buf.insert(buf.end(), cfg.overrun, 0);

        MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf;
        mf.init_parser(buf.data(), filesize);
        mf.init(cfg);
        find_matches_reference(mf);

        assert(mf.stats().positions_processed > 0);
        assert(mf.stats().matches_emitted > 0);
        assert(mf.stats().match_len_hist[len] == mf.stats().matches_emitted);
        for (uint32_t l = 0; l <= cfg.max_match_len; ++l) {
            if (l != len) {
                assert(mf.stats().match_len_hist[l] == 0);
            }
        }
    }
}

void test_match_finder_zero_length_buffer() {
    MatchFinderConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 64;
    cfg.max_chain_len = 2;
    cfg.dictsize      = 4096;
    cfg.hash_bits     = 10;
    cfg.overrun       = overrun_for(cfg.max_match_len);

    std::vector<uint8_t> buf(cfg.overrun, 0);
    MatchFinder<NullParser<GlobalStats>, MatchFinderStats> mf;
    mf.init_parser(buf.data(), 0);
    mf.init(cfg);
    assert(mf.on_position(0) == 0);
    mf.insert_span(0, 0);

    // BinaryTreeMF on zero-length buffer and buffer shorter than max_match_len
    BinaryTreeMF<NullParser<GlobalStats>, MatchFinderStats> bt_empty;
    bt_empty.init_parser(buf.data(), 0);
    bt_empty.init(cfg);
    find_matches_reference(bt_empty);
    assert(bt_empty.stats().positions_processed == 0);
    assert(bt_empty.stats().matches_emitted == 0);
    assert(bt_empty.on_position(0) == 0);
    bt_empty.insert_span(0, 0);

    std::vector<uint8_t> short_buf(12 + cfg.overrun, 0x33);
    BinaryTreeMF<NullParser<GlobalStats>, MatchFinderStats> bt_short;
    bt_short.init_parser(short_buf.data(), 12);
    bt_short.init(cfg);
    find_matches_reference(bt_short);
    assert(bt_short.stats().positions_processed > 0);
    assert(bt_short.stats().matches_emitted > 0);
}

} // namespace

int main() {
    test_finder_integration();
    test_callback_counts();
    test_nested_call_order_and_skip();
    test_finder_short_buffer();
    test_prev_exact_size_no_wrap();
    test_skip_insert();
    test_w_zero_and_one();
    test_tag_sizes();
    test_fixed_match_length();
    test_match_finder_zero_length_buffer();

    std::printf("test-engine-mf: all tests passed.\n");
    return 0;
}
