// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Reference C++ BinaryTreeMF unit tests (research/engine/opt-mf.hpp).
// Test index:
//   - test_bt_tree_invariants              : BST ordering, parent/child pointers, depth invariants
//   - test_bt_pareto_and_deep_find         : Pareto-optimal match emission & deep chain search
//   - test_bt_hash_collisions_and_dict_wrap: hash collisions and cyclic dictionary wrap-around
//   - test_bt_splicing_and_skip_insert     : subtree splicing on skip-insert
//   - test_bt_w_zero_one_and_multilayer    : W=0/1 and multi-layer HC + BT stack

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

struct ParetoCheckingParser : NullParser<GlobalStats> {
    using Parser = ParetoCheckingParser;

    uint32_t dictsize      = 0;
    uint32_t min_match_len = 0;
    uint32_t max_match_len = 0;

    uint32_t cur_pos   = INVALID_POS;
    uint32_t prev_len  = 0;
    uint32_t prev_dist = 0;
    uint64_t total_matches = 0;

    uint32_t on_position(uint32_t curpos) noexcept {
        NullParser<GlobalStats>::on_position(curpos);
        cur_pos   = curpos;
        prev_len  = min_match_len - 1;
        prev_dist = 0;
        return 0;
    }

    void on_match(uint32_t curpos, uint32_t match_pos, uint32_t match_len) noexcept {
        assert(curpos == cur_pos);
        assert(match_pos < curpos);
        const uint32_t dist = curpos - match_pos;
        assert(dist < dictsize);
        assert(match_len >= min_match_len && match_len <= max_match_len);

        // Strict Pareto order: both length and distance must strictly increase
        assert(match_len > prev_len);
        assert(dist > prev_dist);
        prev_len  = match_len;
        prev_dist = dist;

        // Verify the matched bytes in the buffer
        assert(std::memcmp(buf_ + curpos, buf_ + match_pos, match_len) == 0);
        ++total_matches;
    }
};

template <class BT>
void verify_bt_invariants(const BT& bt, const uint8_t* buf, uint32_t latest_pos,
                          uint32_t dictsize, uint32_t max_match_len, bool check_bst) {
    struct Frame {
        uint32_t pos;
        uint32_t parent;
        uint32_t lo;
        uint32_t hi;
    };

    const auto& head       = bt.head();
    const auto& tree       = bt.tree();
    const uint32_t bt_mask = bt.bt_mask();
    std::vector<Frame> stack;

    for (uint32_t root : head) {
        if (root == INVALID_POS) continue;
        assert(root <= latest_pos);
        if (latest_pos - root >= dictsize) continue;

        stack.push_back(Frame{root, INVALID_POS, INVALID_POS, INVALID_POS});
        while (!stack.empty()) {
            const Frame f = stack.back();
            stack.pop_back();

            assert(f.pos <= latest_pos);
            if (f.parent != INVALID_POS) {
                // Max-heap invariant: positions strictly decrease down every edge
                assert(f.pos < f.parent);
            }
            if (check_bst) {
                // Strict BST invariant within max_match_len bytes
                if (f.lo != INVALID_POS) {
                    assert(std::memcmp(buf + f.lo, buf + f.pos, max_match_len) < 0);
                }
                if (f.hi != INVALID_POS) {
                    assert(std::memcmp(buf + f.pos, buf + f.hi, max_match_len) < 0);
                }
            }

            const size_t base   = static_cast<size_t>(f.pos & bt_mask) << 1;
            const uint32_t left = tree[base + 0];
            const uint32_t right = tree[base + 1];
            if (left != INVALID_POS && latest_pos - left < dictsize) {
                stack.push_back(Frame{left, f.pos, f.lo, f.pos});
            }
            if (right != INVALID_POS && latest_pos - right < dictsize) {
                stack.push_back(Frame{right, f.pos, f.pos, f.hi});
            }
        }
    }
}

void test_bt_tree_invariants() {
    // 1. Strict BST + Max-Heap invariant across collisions, dict wrap, splicing and insert_span
    //    when skip_match_len >= max_match_len (default -s or -s-).
    {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 24;
        cfg.max_chain_len  = 12;
        cfg.dictsize       = 48; // Non-power-of-two sliding window -> circular wrap + pruning
        cfg.hash_bits      = 3;  // 8 buckets -> heavy hash collisions
        cfg.skip_match_len = cfg.max_match_len;
        cfg.skip_insert    = true;
        cfg.binary_tree    = true;
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const size_t filesize = 320;
        std::vector<uint8_t> buf(filesize);
        for (size_t i = 0; i < filesize; ++i) {
            // Mix repeated runs (for max_match_len splicing + insert_span) with varied symbols
            buf[i] = (i >= 100 && i < 160)
                         ? static_cast<uint8_t>('A' + (i % 2))
                         : static_cast<uint8_t>('A' + ((i * 11 + (i / 7) * 3) % 6));
        }
        buf.insert(buf.end(), cfg.overrun, 0);

        BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt;
        bt.init_parser(buf.data(), filesize);
        bt.dictsize      = cfg.dictsize;
        bt.min_match_len = cfg.min_match_len;
        bt.max_match_len = cfg.max_match_len;
        bt.init(cfg);

        bt.on_begin();
        for (uint32_t curpos = 0; curpos < filesize; ++curpos) {
            const uint32_t skip_len = bt.on_position(curpos);
            verify_bt_invariants(bt, buf.data(), curpos, cfg.dictsize, cfg.max_match_len, true);
            if (skip_len != 0) {
                const uint64_t next_pos = static_cast<uint64_t>(curpos) + skip_len;
                const uint32_t stop     = static_cast<uint32_t>(next_pos < filesize ? next_pos : filesize);
                bt.insert_span(curpos + 1, stop);
                verify_bt_invariants(bt, buf.data(), stop - 1, cfg.dictsize, cfg.max_match_len, true);
                if (next_pos >= filesize) break;
                curpos = stop - 1;
            }
        }
        bt.on_end();
        assert(bt.stats().matches_emitted > 0);
        assert(bt.stats().positions_inserted_only > 0);
    }

    // 2. Early skip (skip_match_len < max_match_len): max-heap invariant and Pareto match validity
    //    must still hold at every step despite early splicing.
    {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 32;
        cfg.max_chain_len  = 12;
        cfg.dictsize       = 48;
        cfg.hash_bits      = 3;
        cfg.skip_match_len = 8;
        cfg.skip_insert    = true;
        cfg.binary_tree    = true;
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const size_t filesize = 320;
        std::vector<uint8_t> buf(filesize);
        for (size_t i = 0; i < filesize; ++i) {
            buf[i] = static_cast<uint8_t>('A' + ((i * 7 + (i / 11) * 5) % 4));
        }
        buf.insert(buf.end(), cfg.overrun, 0);

        BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt;
        bt.init_parser(buf.data(), filesize);
        bt.dictsize      = cfg.dictsize;
        bt.min_match_len = cfg.min_match_len;
        bt.max_match_len = cfg.max_match_len;
        bt.init(cfg);

        bt.on_begin();
        for (uint32_t curpos = 0; curpos < filesize; ++curpos) {
            const uint32_t skip_len = bt.on_position(curpos);
            verify_bt_invariants(bt, buf.data(), curpos, cfg.dictsize, cfg.max_match_len, false);
            if (skip_len != 0) {
                const uint64_t next_pos = static_cast<uint64_t>(curpos) + skip_len;
                const uint32_t stop     = static_cast<uint32_t>(next_pos < filesize ? next_pos : filesize);
                bt.insert_span(curpos + 1, stop);
                verify_bt_invariants(bt, buf.data(), stop - 1, cfg.dictsize, cfg.max_match_len, false);
                if (next_pos >= filesize) break;
                curpos = stop - 1;
            }
        }
        bt.on_end();
        assert(bt.stats().matches_emitted > 0);
        assert(bt.stats().positions_inserted_only > 0);
    }
}

void test_bt_pareto_and_deep_find() {
    // Construct a buffer where 20 distinct 16-byte blocks share the same 5-byte prefix "ABCDE"
    // with suffixes interleaved on both sides of "ABCDE_m_target12", which repeats at the end.
    // With W = 6, a hash chain only inspects the 6 latest occurrences and cannot reach 20 steps
    // back, whereas BinaryTreeMF bisects the sorted suffixes across multiple tree levels and
    // finds the full 16-byte match at (repeat_pos, 0).
    std::vector<uint8_t> buf;
    const char target[] = "ABCDE_m_target12"; // 16 bytes
    buf.insert(buf.end(), target, target + 16);

    const char tags[20] = {
        'a', 'z', 'b', 'y', 'c', 'x', 'd', 'w', 'e', 'v',
        'f', 'u', 'g', 't', 'h', 's', 'i', 'r', 'j', 'q'
    };
    for (int i = 0; i < 20; ++i) {
        char distractor[17];
        std::snprintf(distractor, sizeof(distractor), "ABCDE_%c_%02d_xxxxx", tags[i], i);
        buf.insert(buf.end(), distractor, distractor + 16);
    }
    const uint32_t repeat_pos = static_cast<uint32_t>(buf.size());
    buf.insert(buf.end(), target, target + 16);

    MatchFinderConfig cfg;
    cfg.min_match_len  = 5;
    cfg.max_match_len  = 32;
    cfg.max_chain_len  = 6;
    cfg.dictsize       = 4096;
    cfg.hash_bits      = 12;
    cfg.skip_match_len = 100; // disable skipping so we can inspect repeat_pos directly
    cfg.overrun        = overrun_for(cfg.max_match_len);

    const size_t filesize = buf.size();
    buf.insert(buf.end(), cfg.overrun, 0);

    struct TargetTrackingParser : ParetoCheckingParser {
        using Parser = TargetTrackingParser;
        uint32_t watched_pos      = INVALID_POS;
        bool     found_full_match = false;

        void on_match(uint32_t curpos, uint32_t match_pos, uint32_t match_len) noexcept {
            ParetoCheckingParser::on_match(curpos, match_pos, match_len);
            if (curpos == watched_pos && match_pos == 0 && match_len == 16) {
                found_full_match = true;
            }
        }
    };

    // Hash chain with W = 6 only sees up to 6 bytes match ("ABCDE_") at repeat_pos
    MatchFinder<TargetTrackingParser, MatchFinderStats> hc;
    hc.init_parser(buf.data(), filesize);
    hc.dictsize      = cfg.dictsize;
    hc.min_match_len = cfg.min_match_len;
    hc.max_match_len = cfg.max_match_len;
    hc.watched_pos   = repeat_pos;
    hc.init(cfg);
    find_matches_reference(hc);
    assert(!hc.found_full_match);
    assert(hc.stats().matches_len_ge(16) == 0);

    // BinaryTreeMF with the same W = 6 finds the full 16-byte match at (repeat_pos, 0)
    BinaryTreeMF<TargetTrackingParser, MatchFinderStats> bt;
    bt.init_parser(buf.data(), filesize);
    bt.dictsize      = cfg.dictsize;
    bt.min_match_len = cfg.min_match_len;
    bt.max_match_len = cfg.max_match_len;
    bt.watched_pos   = repeat_pos;
    bt.init(cfg);
    find_matches_reference(bt);
    assert(bt.found_full_match);
    assert(bt.stats().matches_len_ge(16) == 1);
    assert(bt.total_matches == bt.stats().matches_emitted);
}

void test_bt_hash_collisions_and_dict_wrap() {
    MatchFinderConfig cfg;
    cfg.min_match_len  = 5;
    cfg.max_match_len  = 32;
    cfg.max_chain_len  = 16;
    cfg.dictsize       = 32;  // Small sliding window forces circular buffer wrap and out_of_dict pruning
    cfg.hash_bits      = 3;   // 8 buckets: forces heavy hash collisions inside each BST
    cfg.skip_match_len = 16;
    cfg.overrun        = overrun_for(cfg.max_match_len);

    std::vector<uint8_t> buf(2000); // Non-power-of-two size
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>('A' + ((i * 17 + (i / 13) * 5) % 8));
    }
    const size_t filesize = buf.size();
    buf.insert(buf.end(), cfg.overrun, 0);

    BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt;
    bt.init_parser(buf.data(), filesize);
    bt.dictsize      = cfg.dictsize;
    bt.min_match_len = cfg.min_match_len;
    bt.max_match_len = cfg.max_match_len;
    bt.init(cfg);
    find_matches_reference(bt);

    assert(bt.stats().matches_emitted > 0);
    assert(bt.stats().slots_out_of_dict > 0);
    assert(bt.stats().candidates_false_positive > 0);
    assert(bt.total_matches == bt.stats().matches_emitted);

    // Non-power-of-two exact buffer size when dictsize >= filesize
    cfg.dictsize  = 5000;
    cfg.hash_bits = 10;
    BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt_wide;
    bt_wide.init_parser(buf.data(), filesize);
    bt_wide.dictsize      = cfg.dictsize;
    bt_wide.min_match_len = cfg.min_match_len;
    bt_wide.max_match_len = cfg.max_match_len;
    bt_wide.init(cfg);

    BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt_wider;
    bt_wider.init_parser(buf.data(), filesize);
    cfg.dictsize          = 10000;
    bt_wider.dictsize      = cfg.dictsize;
    bt_wider.min_match_len = cfg.min_match_len;
    bt_wider.max_match_len = cfg.max_match_len;
    bt_wider.init(cfg);

    find_matches_reference(bt_wide);
    find_matches_reference(bt_wider);
    assert(bt_wide.stats().matches_emitted == bt_wider.stats().matches_emitted);
    assert(bt_wide.stats().matches_hash == bt_wider.stats().matches_hash);
}

void test_bt_splicing_and_skip_insert() {
    // 1. On 'A' * 4096 with -s- (skip disabled), splicing on match_len == max_match_len_
    //    keeps tree depth at 1: every position >= 1 finds its max_match_len_ match at Way 0.
    {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 64;
        cfg.max_chain_len  = 16;
        cfg.dictsize       = 4096;
        cfg.hash_bits      = 10;
        cfg.skip_match_len = std::numeric_limits<uint32_t>::max();
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const size_t filesize = 4096;
        std::vector<uint8_t> buf(filesize + cfg.overrun, 0x41);

        BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt;
        bt.init_parser(buf.data(), filesize);
        bt.dictsize      = cfg.dictsize;
        bt.min_match_len = cfg.min_match_len;
        bt.max_match_len = cfg.max_match_len;
        bt.init(cfg);
        find_matches_reference(bt);

        assert(bt.stats().positions_processed == filesize);
        assert(bt.stats().matches_emitted == filesize - 1);
        assert(bt.stats().matches_by_way[0] == filesize - 1);
        assert(bt.stats().slots_in_dict == filesize - 1);
    }

    // 2. Skip insertion (-i vs -i-) on "ABCDEABCDEZBCDEZ"
    {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 10;
        cfg.hash_bits      = 12;
        cfg.max_chain_len  = 4;
        cfg.skip_match_len = 5;
        cfg.overrun        = overrun_for(cfg.max_match_len);
        cfg.dictsize       = 1u << 20;

        const char head[] = "ABCDEABCDEZBCDEZ";
        std::vector<uint8_t> buf(head, head + sizeof(head) - 1);
        for (uint32_t i = 0; i < 64; ++i) {
            buf.push_back(static_cast<uint8_t>(0x30 + (i * 7) % 10));
        }
        const size_t filesize = buf.size();
        buf.insert(buf.end(), cfg.overrun, 0);

        struct Recorder : NullParser<GlobalStats> {
            using Parser = Recorder;
            std::vector<uint32_t> matches_at;
            void on_match(uint32_t curpos, uint32_t, uint32_t) noexcept {
                matches_at.push_back(curpos);
            }
        };

        const auto has = [](const std::vector<uint32_t>& v, uint32_t x) {
            return std::find(v.begin(), v.end(), x) != v.end();
        };

        cfg.skip_insert = true;
        BinaryTreeMF<Recorder, MatchFinderStats> bt_ins;
        bt_ins.init_parser(buf.data(), filesize);
        bt_ins.init(cfg);
        find_matches_reference(bt_ins);
        assert(has(bt_ins.matches_at, 11));
        assert(bt_ins.stats().positions_inserted_only > 0);

        cfg.skip_insert = false;
        BinaryTreeMF<Recorder, MatchFinderStats> bt_drop;
        bt_drop.init_parser(buf.data(), filesize);
        bt_drop.init(cfg);
        find_matches_reference(bt_drop);
        assert(!has(bt_drop.matches_at, 11));
        assert(bt_drop.stats().positions_inserted_only == 0);
    }

    // 3. insert_span splits up to max_match_len even when skip_match_len < max_match_len:
    //    pos 18 ("UVWXYZABCDE...") skips [19, 29), inserting pos 24 ("ABCDE_222222") via insert_only.
    //    pos 24 matches pos 6 ("ABCDE_111111") for 6 bytes (== skip_match_len < max_match_len = 12).
    //    Because insert_only splices only at max_match_len, pos 6 is NOT spliced out and remains
    //    the left (<) child of pos 24 in the BST.
    {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 12;
        cfg.hash_bits      = 12;
        cfg.max_chain_len  = 8;
        cfg.skip_match_len = 6;
        cfg.skip_insert    = true;
        cfg.dictsize       = 4096;
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const char text[] =
            "UVWXYZABCDE_111111"  // 0..17  (pos 6  = "ABCDE_111111")
            "UVWXYZABCDE_222222"; // 18..35 (pos 18 matches pos 0 for 11 bytes -> insert_span(19, 29) inserts pos 24)
        const size_t filesize = sizeof(text) - 1;
        std::vector<uint8_t> buf(text, text + filesize);
        buf.insert(buf.end(), cfg.overrun, 0);

        BinaryTreeMF<ParetoCheckingParser, MatchFinderStats> bt;
        bt.init_parser(buf.data(), filesize);
        bt.dictsize      = cfg.dictsize;
        bt.min_match_len = cfg.min_match_len;
        bt.max_match_len = cfg.max_match_len;
        bt.init(cfg);
        find_matches_reference(bt);

        assert(bt.stats().positions_inserted_only >= 10);
        const size_t base24 = static_cast<size_t>(24u & bt.bt_mask()) << 1;
        assert(bt.tree()[base24 + 0] == 6u);
        assert(bt.tree()[base24 + 1] == INVALID_POS);
        verify_bt_invariants(bt, buf.data(), static_cast<uint32_t>(filesize - 1),
                             cfg.dictsize, cfg.max_match_len, true);
    }
}

void test_bt_w_zero_one_and_multilayer() {
    // W = 0 and W = 1
    for (uint32_t w : {0u, 1u}) {
        MatchFinderConfig cfg;
        cfg.min_match_len  = 5;
        cfg.max_match_len  = 64;
        cfg.max_chain_len  = w;
        cfg.dictsize       = 4096;
        cfg.hash_bits      = (w == 0) ? 0 : 10;
        cfg.skip_match_len = 64;
        cfg.overrun        = overrun_for(cfg.max_match_len);

        const size_t filesize = 128;
        std::vector<uint8_t> buf(filesize, 0x42);
        buf.insert(buf.end(), cfg.overrun, 0);

        BinaryTreeMF<NullParser<GlobalStats>, MatchFinderStats> bt;
        bt.init_parser(buf.data(), filesize);
        bt.init(cfg);
        find_matches_reference(bt);

        if (w == 0) {
            assert(bt.stats().positions_processed == 0);
            assert(bt.stats().matches_emitted == 0);
        } else {
            assert(bt.stats().positions_processed > 0);
            assert(bt.stats().matches_emitted > 0);
            assert(bt.stats().matches_by_way.size() == 1);
        }
    }

    // Multi-layer pipeline: MatchFinder(3..3) inside BinaryTreeMF(5..64) with OptimalParser
    {
        MatchFinderConfig junior_cfg;
        junior_cfg.min_match_len  = 3;
        junior_cfg.max_match_len  = 3;
        junior_cfg.dictsize       = 4096;
        junior_cfg.hash_bits      = 10;
        junior_cfg.max_chain_len  = 4;
        junior_cfg.skip_match_len = 3;
        junior_cfg.overrun        = overrun_for(64);

        MatchFinderConfig main_cfg;
        main_cfg.min_match_len  = 5;
        main_cfg.max_match_len  = 64;
        main_cfg.dictsize       = 4096;
        main_cfg.hash_bits      = 10;
        main_cfg.max_chain_len  = 8;
        main_cfg.skip_match_len = 64;
        main_cfg.binary_tree    = true;
        main_cfg.overrun        = overrun_for(64);

        OptimalParserConfig pcfg;
        pcfg.min_match_len = 3;
        pcfg.max_match_len = 64;
        pcfg.block_size    = 256;
        pcfg.overrun       = main_cfg.overrun;

        const size_t filesize = 1024;
        std::vector<uint8_t> buf(filesize);
        for (size_t i = 0; i < filesize; ++i) {
            buf[i] = static_cast<uint8_t>((i % 37) + 'a');
        }
        buf.insert(buf.end(), main_cfg.overrun, 0);

        using Parser   = OptimalParser<DeflatePriceModel, GlobalStats>;
        using Junior   = MatchFinder<Parser, MatchFinderStats>;
        using Pipeline = BinaryTreeMF<Junior, MatchFinderStats>;

        Pipeline pipe;
        pipe.init_parser(buf.data(), filesize, pcfg);
        pipe.init(main_cfg);
        pipe.next_layer().init(junior_cfg);
        find_matches_reference(pipe);

        assert(pipe.stats().matches_emitted > 0);
        assert(pipe.next_layer().stats().matches_emitted > 0);
        assert(pipe.model().total_blocks() == 4);
        assert(pipe.model().total_matches() > 0);
    }

    // CLI -bt and -bt- parsing, hash_bits independence from W, and tag_size reset to 0
    {
        char arg0[] = "lz";
        char arg1[] = "-bt";
        char arg2[] = "-w64";
        char arg3[] = "-h16";
        char arg4[] = "-t6";
        char arg5[] = "input.bin";
        char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5};

        lz::cli::Options opts;
        assert(lz::cli::parse(6, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.binary_tree);
        assert(opts.num_specs == 0);
        assert(lz::cli::resolve(opts, 1u << 20));
        assert(opts.num_layers == 1);
        // -h16 means 2^16 bytes -> 64 KiB / 4 bytes = 16K entries -> hash_bits == 14
        assert(opts.layers[0].hash_bits == 14);
        assert(opts.layers[0].tag_size == 0);
        assert(opts.layers[0].min_match_len == 3);

        // -h24 (16 MiB) / 4 bytes = 4M entries -> hash_bits == 22, independent of -w64
        char arg_h24[] = "-h24";
        char* argv_h24[] = {arg0, arg1, arg2, arg_h24, arg4, arg5};
        lz::cli::Options opts_h24;
        assert(lz::cli::parse(6, argv_h24, opts_h24) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_h24, 1u << 20));
        assert(opts_h24.layers[0].hash_bits == 22);

        // -bt -m3 works without -l because -bt defaults min_match_len to 3
        char arg_m3[] = "-m3";
        char* argv_m3[] = {arg0, arg1, arg_m3, arg5};
        lz::cli::Options opts_m3;
        assert(lz::cli::parse(4, argv_m3, opts_m3) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_m3, 1000));
        assert(opts_m3.num_layers == 1);
        assert(opts_m3.layers[0].min_match_len == 3);
        assert(opts_m3.layers[0].max_match_len == 3);

        char arg_off[] = "-bt-";
        char* argv2[] = {arg0, arg1, arg_off, arg5};
        lz::cli::Options opts2;
        assert(lz::cli::parse(4, argv2, opts2) == lz::cli::ParseStatus::ok);
        assert(!opts2.free_layer.cfg.binary_tree);
        assert(lz::cli::resolve(opts2, 1000));
        assert(opts2.num_layers == 3);
        assert(opts2.layers[2].min_match_len == 5);
    }
}

} // namespace

int main() {
    test_bt_tree_invariants();
    test_bt_pareto_and_deep_find();
    test_bt_hash_collisions_and_dict_wrap();
    test_bt_splicing_and_skip_insert();
    test_bt_w_zero_one_and_multilayer();

    std::printf("test-engine-bt: all tests passed.\n");
    return 0;
}
