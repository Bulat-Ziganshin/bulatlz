// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Reference C++ OptimalParser DP and DEFLATE/Zstd price-model unit tests (research/engine/opt-parser.hpp).
// Test index:
//   - test_dist_slots                      : DEFLATE distance slot mapping and monotonicity
//   - test_len_codes                       : DEFLATE length code & extra-bits mapping
//   - test_literal_only_on_end             : literal-only trailing positions at block end
//   - test_two_blocks_adaptation           : inter-block adaptive price feedback
//   - test_gap_fill                        : Pareto gap filling between emitted matches
//   - test_block_boundary_overrun          : match spanning across block boundary
//   - test_skip_across_blocks              : -s skip state across block boundaries
//   - test_empty_and_short                 : empty and sub-min-match-length inputs
//   - test_parser_match_stats              : match length/distance histogram & parser telemetry
//   - test_zstd_price_model_tables         : Zstd LL/ML/OF code tables and default prices
//   - test_zstd_optimal_parser_invariants  : Zstd DP invariants and negative diff_ll clamping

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

void test_dist_slots() {
    struct Case {
        uint32_t dist;
        uint32_t slot;
    };
    const Case cases[] = {
        {1u, 0u},
        {2u, 1u},
        {3u, 2u},
        {4u, 3u},
        {5u, 4u},
        {8u, 5u},
        {9u, 6u},
        {16u, 7u},
        {17u, 8u},
        {32u, 9u},
        {33u, 10u},
        {(1u << 30), 59u},
        {(1u << 30) + 1u, 60u},
        {(1u << 31), 61u},
        {(1u << 31) + 1u, 62u},
        {0xFFFFFFFFu, 63u},
    };
    for (const Case& c : cases) {
        assert(DeflatePriceModel::get_dist_slot(c.dist) == c.slot);
    }

    // dist_price must be non-decreasing across the complete 32-bit distance range
    std::vector<uint32_t> samples;
    for (uint32_t e = 0; e < 32; ++e) {
        const uint32_t base = (e == 31) ? 0x80000000u : (1u << e);
        samples.push_back(base);
        if (base < 0xFFFFFFFFu) {
            samples.push_back(base + 1u);
        }
    }
    samples.push_back(0xFFFFFFFFu);
    std::sort(samples.begin(), samples.end());
    samples.erase(std::unique(samples.begin(), samples.end()), samples.end());

    OptimalParserConfig cfg;
    DeflatePriceModel model(cfg);
    for (size_t i = 1; i < samples.size(); ++i) {
        assert(model.dist_price(samples[i - 1]) <= model.dist_price(samples[i]));
    }
    assert(model.dist_price(1) < model.dist_price(2));
    assert(model.dist_price(2) < model.dist_price(3));
    assert(model.dist_price(3) < model.dist_price(4));
}

void test_len_codes() {
    struct Case {
        uint32_t offset;
        uint32_t slot;
        uint32_t extra_bits;
    };
    const Case cases[] = {
        {0u, 0u, 0u},
        {7u, 7u, 0u},
        {8u, 8u, 1u},
        {9u, 8u, 1u},
        {10u, 9u, 1u},
        {11u, 9u, 1u},
        {12u, 10u, 1u},
        {15u, 11u, 1u},
        {16u, 12u, 2u},
        {31u, 15u, 2u},
        {127u, 23u, 4u},
        {128u, 24u, 5u},
        {251u, 27u, 5u},
    };
    for (const Case& c : cases) {
        uint32_t slot       = 0;
        uint32_t extra_bits = 0;
        DeflatePriceModel::get_len_code(c.offset, slot, extra_bits);
        assert(slot == c.slot);
        assert(extra_bits == c.extra_bits);
    }

    uint32_t prev_slot       = 0;
    uint32_t prev_extra_bits = 0;
    for (uint32_t offset = 0; offset <= 251; ++offset) {
        uint32_t slot       = 0;
        uint32_t extra_bits = 0;
        DeflatePriceModel::get_len_code(offset, slot, extra_bits);
        assert(slot >= prev_slot);
        assert(extra_bits >= prev_extra_bits);
        prev_slot       = slot;
        prev_extra_bits = extra_bits;
    }
}

void test_literal_only_on_end() {
    OptimalParserConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 32;
    cfg.block_size    = 16;

    const std::vector<uint8_t> buf(10, 0x41);
    DeflatePriceModel model(cfg);
    const uint64_t lit_price    = model.lit_price(0x41);
    const uint64_t update_price = model.update_sym_price();

    OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), buf.size(), cfg, model);
    parser.on_end();

    assert(parser.model().total_literals() == 10);
    assert(parser.model().total_matches() == 0);
    assert(parser.model().total_blocks() == 1);
    assert(parser.model().total_price() == 10u * lit_price + update_price);
}

void test_two_blocks_adaptation() {
    OptimalParserConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 256;
    cfg.block_size    = 4096;

    const std::vector<uint8_t> buf(2 * cfg.block_size, 0x41);
    DeflatePriceModel model(cfg);
    const uint32_t initial_price = model.lit_price(0x41);

    OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), buf.size(), cfg, model);
    parser.on_end();

    assert(parser.model().total_blocks() == 2);
    assert(parser.model().total_literals() == buf.size());
    assert(parser.model().total_matches() == 0);
    assert(parser.model().lit_price(0x41) < initial_price);
}

void test_gap_fill() {
    OptimalParserConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 32;
    cfg.block_size    = 16;

    const std::vector<uint8_t> buf(20, 0x42);
    DeflatePriceModel model(cfg);
    OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), buf.size(), cfg, model);

    parser.on_position(0);
    parser.on_position(9);
    parser.on_end();

    assert(parser.model().total_literals() == buf.size());
    assert(parser.model().total_matches() == 0);
    assert(parser.model().total_blocks() == 2);
}

void test_block_boundary_overrun() {
    OptimalParserConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 256;
    cfg.block_size    = 16;
    cfg.overrun       = overrun_for(cfg.max_match_len);

    const size_t filesize = 20;
    std::vector<uint8_t> buf(filesize, 0x41);
    buf.insert(buf.end(), cfg.overrun, 0);

    // A match starting at 14 relaxes transitions into the dp_ overrun region past block end;
    // walk_optimal_path() starts backwards from block_size_cur_ (16) and discards them.
    {
        DeflatePriceModel model(cfg);
        OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), filesize, cfg, model);
        parser.on_position(14);
        parser.on_match(14, 0, 100);
        parser.on_end();

        assert(parser.model().total_matches() == 0);
        assert(parser.model().total_literals() == filesize);
    }

    // A match starting at 8 reaches the block boundary (len 8 relaxes dp_[16]) and must be selected
    {
        DeflatePriceModel model(cfg);
        OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), filesize, cfg, model);
        parser.on_position(0);
        parser.on_position(8);
        parser.on_match(8, 0, 100);
        parser.on_end();

        assert(parser.model().total_matches() == 1);
        assert(parser.model().total_literals() == 12);
    }
}

void test_skip_across_blocks() {
    MatchFinderConfig fcfg;
    fcfg.min_match_len  = 5;
    fcfg.max_match_len  = 64;
    fcfg.dictsize       = 4096;
    fcfg.hash_bits      = 10;
    fcfg.max_chain_len  = 8;
    fcfg.skip_match_len = 16;
    fcfg.overrun        = overrun_for(fcfg.max_match_len);

    OptimalParserConfig pcfg;
    pcfg.min_match_len = 5;
    pcfg.max_match_len = 64;
    pcfg.block_size    = 16;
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

    assert(mf.model().total_blocks() == filesize / pcfg.block_size);
    assert(mf.model().total_literals() + mf.model().total_matches() > 0);
}

void test_empty_and_short() {
    OptimalParserConfig cfg;
    cfg.min_match_len = 5;
    cfg.max_match_len = 32;
    cfg.block_size    = 4;

    {
        const std::vector<uint8_t> buf;
        DeflatePriceModel model(cfg);
        OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), buf.size(), cfg, model);
        parser.on_end();

        assert(parser.model().total_price() == 0);
        assert(parser.model().total_literals() == 0);
        assert(parser.model().total_matches() == 0);
        assert(parser.model().total_blocks() == 0);
    }

    {
        const std::vector<uint8_t> buf(10, 0x43);
        DeflatePriceModel model(cfg);
        OptimalParser<DeflatePriceModel, GlobalStats> parser(buf.data(), buf.size(), cfg, model);
        parser.on_end();

        assert(parser.model().total_literals() == buf.size());
        assert(parser.model().total_blocks() == 3);
    }

    {
        const std::vector<uint8_t> buf(10, 0x43);
        OptimalParser<DeflatePriceModel, GlobalStats> p;
        p.init_parser(buf.data(), buf.size(), cfg);
        p.on_begin();
        p.on_end();
        assert(p.model().total_literals() == buf.size());
        assert(p.model().total_blocks() == 3);
    }
}

void test_parser_match_stats() {
    // 1. Empty stream
    {
        ParserMatchStats stats;
        stats.reset();
        stats.on_begin();
        stats.on_end();
        assert(stats.positions_processed == 0);
        assert(stats.matches_emitted == 0);
        assert(stats.group_count[0] == 0 && stats.group_count[1] == 0 && stats.group_count[2] == 0);
    }

    // 2. Exact length thresholds (>8, >16, >24, >32, >48, >64), match-count buckets (0..8, >8),
    //    and 16/32/64 group aggregation including partial trailing group.
    {
        ParserMatchStats stats;
        stats.reset();
        stats.on_begin();

        // 33 positions -> groups: 16 -> 3 (16+16+1), 32 -> 2 (32+1), 64 -> 1 (33)
        for (uint32_t pos = 0; pos < 33; ++pos) {
            stats.on_position(pos);
            if (pos == 0) {
                // 0 matches
            } else if (pos == 1) {
                // 1 match of exact length 8 (NOT >8)
                stats.on_match(pos, 0, 8);
            } else if (pos == 2) {
                // 2 matches: 9 (>8) and 16 (NOT >16)
                stats.on_match(pos, 1, 9);
                stats.on_match(pos, 0, 16);
            } else if (pos == 16) {
                // 10 matches (>8 bucket), lengths 17..26 (includes >16 and >24, max 26)
                for (uint32_t k = 0; k < 10; ++k) {
                    stats.on_match(pos, 15 - k, 17 + k);
                }
            } else if (pos == 32) {
                // 5 matches (>4), lengths 32, 33, 48, 49, 65 (covers >32, >48, >64)
                stats.on_match(pos, 31, 32);
                stats.on_match(pos, 30, 33);
                stats.on_match(pos, 29, 48);
                stats.on_match(pos, 28, 49);
                stats.on_match(pos, 27, 65);
            }
        }
        stats.on_end();

        assert(stats.positions_processed == 33);
        assert(stats.matches_emitted == 1 + 2 + 10 + 5);
        assert(stats.group_count[0] == 3);
        assert(stats.group_count[1] == 2);
        assert(stats.group_count[2] == 1);

        // Position match counts: 29 positions with 0, 1 with 1, 1 with 2, 1 with 5, 1 with >8
        assert(stats.pos_matches_hist[0] == 29);
        assert(stats.pos_matches_hist[1] == 1);
        assert(stats.pos_matches_hist[2] == 1);
        assert(stats.pos_matches_hist[5] == 1);
        assert(stats.pos_matches_hist[9] == 1);
        assert(stats.pos_matches_gt(0) == 4);
        assert(stats.pos_matches_gt(4) == 2);
        assert(stats.pos_matches_gt(8) == 1);

        // Group 16 max match counts: grp0=[0..15] -> 2, grp1=[16..31] -> >8 (9), grp2=[32] -> 5
        assert(stats.group_matches_hist[0][2] == 1);
        assert(stats.group_matches_hist[0][9] == 1);
        assert(stats.group_matches_hist[0][5] == 1);
        assert(stats.group_matches_gt(0, 4) == 2);
        assert(stats.group_matches_gt(0, 8) == 1);

        // Group 32 max match counts: grp0=[0..31] -> >8 (9), grp1=[32] -> 5
        assert(stats.group_matches_hist[1][9] == 1);
        assert(stats.group_matches_hist[1][5] == 1);
        assert(stats.group_matches_gt(1, 4) == 2);
        assert(stats.group_matches_gt(1, 8) == 1);

        // Group 64 max match counts: grp0=[0..32] -> >8 (9)
        assert(stats.group_matches_hist[2][9] == 1);
        assert(stats.group_matches_gt(2, 4) == 1);
        assert(stats.group_matches_gt(2, 8) == 1);

        // Match-level length thresholds:
        // len>8: pos2(2) + pos16(10) + pos32(5) = 17
        // len>16: pos16(10) + pos32(5) = 15
        // len>24: pos16(25,26 -> 2) + pos32(5) = 7
        // len>32: pos32(33,48,49,65 -> 4)
        // len>48: pos32(49,65 -> 2)
        // len>64: pos32(65 -> 1)
        assert(stats.matches_len_gt(8) == 17);
        assert(stats.matches_len_gt(16) == 15);
        assert(stats.matches_len_gt(24) == 7);
        assert(stats.matches_len_gt(32) == 4);
        assert(stats.matches_len_gt(48) == 2);
        assert(stats.matches_len_gt(64) == 1);

        // Position-level length thresholds:
        assert(stats.pos_len_gt(8) == 3);
        assert(stats.pos_len_gt(16) == 2);
        assert(stats.pos_len_gt(24) == 2);
        assert(stats.pos_len_gt(32) == 1);
        assert(stats.pos_len_gt(48) == 1);
        assert(stats.pos_len_gt(64) == 1);

        // Group-level length thresholds:
        // Grp 16: grp0 max=16, grp1 max=26, grp2 max=65
        assert(stats.group_len_gt(0, 8) == 3);
        assert(stats.group_len_gt(0, 16) == 2);
        assert(stats.group_len_gt(0, 24) == 2);
        assert(stats.group_len_gt(0, 32) == 1);
        assert(stats.group_len_gt(0, 48) == 1);
        assert(stats.group_len_gt(0, 64) == 1);
        // Grp 32: grp0 max=26, grp1 max=65
        assert(stats.group_len_gt(1, 8) == 2);
        assert(stats.group_len_gt(1, 24) == 2);
        assert(stats.group_len_gt(1, 32) == 1);
        assert(stats.group_len_gt(1, 64) == 1);
        // Grp 64: grp0 max=65
        assert(stats.group_len_gt(2, 64) == 1);
    }

    // 3. Multi-layer pipeline integration with OptimalParser<DeflatePriceModel, ParserMatchStats>
    {
        MatchFinderConfig cfg3;
        cfg3.min_match_len  = 3;
        cfg3.max_match_len  = 3;
        cfg3.dictsize       = 4096;
        cfg3.hash_bits      = 10;
        cfg3.max_chain_len  = 4;
        cfg3.skip_match_len = 3;
        cfg3.overrun        = overrun_for(cfg3.max_match_len);

        MatchFinderConfig cfg4;
        cfg4.min_match_len  = 4;
        cfg4.max_match_len  = 64;
        cfg4.dictsize       = 4096;
        cfg4.hash_bits      = 10;
        cfg4.max_chain_len  = 8;
        cfg4.skip_match_len = 64;
        cfg4.overrun        = overrun_for(cfg4.max_match_len);

        OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 64;
        pcfg.block_size    = 1024;
        pcfg.overrun       = cfg4.overrun;

        const size_t filesize = 128;
        std::vector<uint8_t> buf(filesize, 0x41);
        buf.insert(buf.end(), cfg4.overrun, 0);

        using Parser = OptimalParser<DeflatePriceModel, ParserMatchStats>;
        using Inner  = MatchFinder<Parser, MatchFinderStats>;
        using Outer  = MatchFinder<Inner, MatchFinderStats>;

        Outer mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(cfg4);
        mf.next_layer().init(cfg3);
        find_matches_reference(mf);

        assert(mf.positions_processed == mf.stats().positions_processed);
        assert(mf.matches_emitted == mf.stats().matches_emitted + mf.next_layer().stats().matches_emitted);
        assert(mf.group_count[0] == (mf.positions_processed + 15) / 16);
        assert(mf.group_count[1] == (mf.positions_processed + 31) / 32);
        assert(mf.group_count[2] == (mf.positions_processed + 63) / 64);
    }
}

void test_zstd_price_model_tables() {
    // 1. Exhaustive RFC 8878 LL code & extra-bits check over 0..131072
    static constexpr uint32_t kLLBaselines[ZstdPriceModel::NUM_LL_CODES] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096,
        8192, 16384, 32768, 65536
    };
    for (uint32_t code = 0; code < ZstdPriceModel::NUM_LL_CODES; ++code) {
        const uint32_t eb   = ZstdPriceModel::ll_code_extra_bits(code);
        const uint32_t span = uint32_t{1} << eb;
        const uint32_t base = kLLBaselines[code];
        assert(ZstdPriceModel::get_ll_code(base) == code);
        assert(ZstdPriceModel::get_ll_code(base + span - 1u) == code);
        if (code + 1u < ZstdPriceModel::NUM_LL_CODES) {
            assert(base + span == kLLBaselines[code + 1u]);
        }
    }
    // Clamp check for ll >= 131072 (end of an all-literal 128 KiB block)
    assert(ZstdPriceModel::get_ll_code(131072u) == 35u);
    assert(ZstdPriceModel::get_ll_code(1000000u) == 35u);

    // 2. Exhaustive RFC 8878 ML code & extra-bits check over 3..131074
    static constexpr uint32_t kMLBaselines[ZstdPriceModel::NUM_ML_CODES] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
        35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
        4099, 8195, 16387, 32771, 65539
    };
    for (uint32_t code = 0; code < ZstdPriceModel::NUM_ML_CODES; ++code) {
        const uint32_t eb   = ZstdPriceModel::ml_code_extra_bits(code);
        const uint32_t span = uint32_t{1} << eb;
        const uint32_t base = kMLBaselines[code];
        assert(ZstdPriceModel::get_ml_code(base) == code);
        assert(ZstdPriceModel::get_ml_code(base + span - 1u) == code);
        if (code + 1u < ZstdPriceModel::NUM_ML_CODES) {
            assert(base + span == kMLBaselines[code + 1u]);
        }
    }

    // 3. RFC 8878 OF codes without repcodes: offBase = dist + 3, code = highbit(offBase) in [2..31]
    assert(ZstdPriceModel::get_of_code(1u) == 2u);
    assert(ZstdPriceModel::get_of_code(4u) == 2u);
    assert(ZstdPriceModel::get_of_code(5u) == 3u);
    assert(ZstdPriceModel::get_of_code(12u) == 3u);
    assert(ZstdPriceModel::get_of_code(13u) == 4u);
    assert(ZstdPriceModel::get_of_code((1u << 20) - 4u) == 19u);
    assert(ZstdPriceModel::get_of_code((1u << 20) - 3u) == 20u);
    assert(ZstdPriceModel::get_of_code((1u << 31) - 4u) == 30u);
    assert(ZstdPriceModel::get_of_code(1u << 31) == 31u);
    assert(ZstdPriceModel::get_of_code(0xFFFFFFFFu) == 31u);
    for (uint32_t c = 0; c < ZstdPriceModel::NUM_OF_CODES; ++c) {
        assert(ZstdPriceModel::of_code_extra_bits(c) == c);
    }

    // 4. Consistency between small LUT and code prices
    ZstdPriceModel model(3, 131072, 2.0);
    for (uint32_t ll = 0; ll < 64u; ++ll) {
        assert(model.ll_price(ll) > 0u);
    }
    assert(model.ll_price(63u) <= model.ll_price(64u) + 8u * ZstdPriceModel::BIT_SCALE);
    for (uint32_t len = 3u; len <= 300u; ++len) {
        assert(model.len_price(len) > 0u);
    }
    assert(model.len_price(131072u) > model.len_price(3u));
    assert(model.dist_price(1u) < model.dist_price(1024u));
}

// Synthetic LL-aware model with intentionally negative ll_diff (ll_price(1) < ll_price(0))
// to verify uint64_t underflow safety and exact DP telescoping in OptimalParser.
struct NegativeDiffZstdModel {
    uint32_t lit_price(uint8_t) const noexcept { return 500u; }
    uint32_t ll_price(uint32_t ll) const noexcept {
        if (ll == 0u) return 900u;
        if (ll == 1u) return 200u; // negative delta: 200 - 900 = -700!
        if (ll == 2u) return 150u; // negative delta: 150 - 200 = -50!
        return 150u + ll * 50u;
    }
    uint32_t len_price(uint32_t) const noexcept { return 50u; }
    uint32_t dist_price(uint32_t) const noexcept { return 50u; }

    void begin_block(const uint8_t*, uint32_t) noexcept { cur_ll = 0; }
    void on_literal(uint8_t b) noexcept {
        price += lit_price(b);
        ++cur_ll;
        ++lits;
    }
    void on_match(uint32_t len, uint32_t dist) noexcept {
        price += static_cast<uint64_t>(ll_price(cur_ll)) + len_price(len) + dist_price(dist);
        cur_ll = 0;
        ++matches;
    }
    void end_block(bool) noexcept { cur_ll = 0; }
    void encode_empty_stream() noexcept {}
    uint64_t total_price() const noexcept { return price; }

    uint64_t price   = 0;
    uint32_t cur_ll  = 0;
    uint64_t lits    = 0;
    uint64_t matches = 0;
};

void test_zstd_optimal_parser_invariants() {
    // 1. Negative ll_diff underflow safety & exact DP telescoping assert
    {
        OptimalParserConfig cfg;
        cfg.min_match_len = 3;
        cfg.max_match_len = 16;
        cfg.block_size    = 32;
        cfg.overrun       = overrun_for(16);

        std::vector<uint8_t> buf(20 + cfg.overrun, 0x41);
        OptimalParser<NegativeDiffZstdModel, GlobalStats> parser(buf.data(), 20, cfg);
        parser.on_begin();
        for (uint32_t pos = 0; pos < 20; ++pos) {
            parser.on_position(pos);
            if (pos >= 3 && pos <= 15) {
                parser.on_match(pos, pos - 3, 4);
            }
        }
        parser.on_end();
        assert(parser.model().total_price() > 0);
        assert(parser.model().matches > 0);
    }

    // 2. Edge lengths (0, 1, 2, 3, 5, 100) + multi-block with ZstdPriceModel
    const uint32_t sizes[] = {0u, 1u, 2u, 3u, 5u, 64u, 300u};
    for (uint32_t sz : sizes) {
        MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 32;
        mf_cfg.dictsize      = 4096;
        mf_cfg.hash_bits     = 10;
        mf_cfg.max_chain_len = 8;
        mf_cfg.overrun       = overrun_for(32);

        OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 32;
        pcfg.block_size    = 64;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> buf(sz + mf_cfg.overrun, 0);
        for (uint32_t i = 0; i < sz; ++i) {
            buf[i] = static_cast<uint8_t>('a' + (i % 7));
        }

        using Parser = OptimalParser<ZstdPriceModel, ParserMatchStats>;
        using MF     = MatchFinder<Parser, MatchFinderStats>;
        MF mf;
        mf.init_parser(buf.data(), sz, pcfg);
        mf.init(mf_cfg);
        find_matches_reference(mf);

        if (sz == 0) {
            assert(mf.model().total_blocks() == 0);
            assert(mf.model().total_price() == 0);
        } else {
            assert(mf.model().total_blocks() == (sz + pcfg.block_size - 1u) / pcfg.block_size);
            assert(mf.model().total_price() > 0);
        }
    }

    // 3. Long match (-m1024) + raw-literals fallback on incompressible data
    {
        MatchFinderConfig mf_cfg;
        mf_cfg.min_match_len = 3;
        mf_cfg.max_match_len = 1024;
        mf_cfg.dictsize      = 65536;
        mf_cfg.hash_bits     = 12;
        mf_cfg.max_chain_len = 8;
        mf_cfg.overrun       = overrun_for(1024);

        OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 1024;
        pcfg.block_size    = 4096;
        pcfg.overrun       = mf_cfg.overrun;

        std::vector<uint8_t> buf(8192 + mf_cfg.overrun, 0);
        // Block 0: pseudo-random incompressible bytes (exercises raw-literal fallback)
        uint32_t state = 0x12345678u;
        for (uint32_t i = 0; i < 4096; ++i) {
            state = state * 1664525u + 1013904223u;
            buf[i] = static_cast<uint8_t>(state >> 24);
        }
        // Block 1: repeated 512-byte pattern (exercises long matches > 258)
        for (uint32_t i = 0; i < 4096; ++i) {
            buf[4096 + i] = static_cast<uint8_t>((i % 512) ^ 0x5Au);
        }

        using Parser = OptimalParser<ZstdPriceModel, GlobalStats>;
        using MF     = MatchFinder<Parser, MatchFinderStats>;
        MF mf;
        mf.init_parser(buf.data(), 8192, pcfg);
        mf.init(mf_cfg);
        find_matches_reference(mf);

        assert(mf.model().total_blocks() == 2);
        assert(mf.model().total_matches() > 0);
    }
}

} // namespace

int main() {
    test_dist_slots();
    test_len_codes();
    test_literal_only_on_end();
    test_two_blocks_adaptation();
    test_gap_fill();
    test_block_boundary_overrun();
    test_skip_across_blocks();
    test_empty_and_short();
    test_parser_match_stats();
    test_zstd_price_model_tables();
    test_zstd_optimal_parser_invariants();

    std::printf("test-engine-parser: all tests passed.\n");
    return 0;
}
