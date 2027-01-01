// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Research CLI (lz) option parsing, multi-layer -l grammar, presets, and report formatting tests (research/config.hpp).
// Test index:
//   - test_cli_parser_options               : -m, -s, -b, -f, -i parser flags
//   - test_cli_options_w_t_hash_bits        : -w, -t, -h/-hb hash table flags
//   - test_negative_cli_options             : rejection of invalid negative/malformed options
//   - test_overflow_match_len_cli           : match-length overflow guard
//   - test_header_tag_reporting             : report header tag formatting
//   - test_cli_default_three_layer_config   : default 3-layer stack resolution
//   - test_cli_byte_suffixes                : k/m/g/^ byte suffix parsing
//   - test_cli_multi_layer_l_spec           : custom -l multi-layer grammar & resolution
//   - test_three_layer_hc_pipeline_and_reports: 3-layer HC pipeline execution and report columns
//   - test_cli_deflate_presets              : -deflate preset flags and overrides
//   - test_cli_zstd_options                 : -zstd preset flags, -k2..5 (0=auto), -ht3<S> sizing (up to 128 MiB) & non-conflict with -h, validation, and overrides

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

void test_cli_parser_options() {
    {
        char arg0[] = "lz";
        char arg1[] = "-b16";
        char arg2[] = "-f1.5";
        char arg3[] = "input.bin";
        char* argv[] = {arg0, arg1, arg2, arg3};

        lz::cli::Options opts;
        const lz::cli::ParseStatus status = lz::cli::parse(4, argv, opts);
        assert(status == lz::cli::ParseStatus::ok);
        assert(opts.optblock_bytes == (16u << 10));
        assert(opts.freq_divisor == 1.5);
        assert(opts.free_layer.cfg.skip_insert); // inserted on skip by default
    }

    {
        char arg0[] = "lz";
        char arg1[] = "-i-";
        char arg2[] = "input.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        const lz::cli::ParseStatus status = lz::cli::parse(3, argv, opts);
        assert(status == lz::cli::ParseStatus::ok);
        assert(!opts.free_layer.cfg.skip_insert);
    }

    {
        // Bare -i enables insertion and does not consume the file name
        char arg0[] = "lz";
        char arg1[] = "-i";
        char arg2[] = "input.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        opts.free_layer.cfg.skip_insert = false;
        const lz::cli::ParseStatus status = lz::cli::parse(3, argv, opts);
        assert(status == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.skip_insert);
        assert(std::strcmp(opts.filename, "input.bin") == 0);
    }
}

void test_cli_options_w_t_hash_bits() {
    // -w0
    {
        char arg0[] = "lz";
        char arg1[] = "-w0";
        char arg2[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.max_chain_len == 0);
        assert(lz::cli::resolve(opts, 1000));
        assert(opts.num_layers == 3);
        assert(opts.layers[2].max_chain_len == 0);
        assert(opts.layers[2].hash_bits == 0);
    }

    // -w1
    {
        char arg0[] = "lz";
        char arg1[] = "-w1";
        char arg2[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.max_chain_len == 1);
        assert(lz::cli::resolve(opts, 1000));
        assert(opts.layers[2].max_chain_len == 1);
        assert(opts.layers[2].hash_bits >= 1 && opts.layers[2].hash_bits <= 32);
    }

    // -t0
    {
        char arg0[] = "lz";
        char arg1[] = "-t0";
        char arg2[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.tag_size == 0);
        assert(lz::cli::resolve(opts, 1000));
        assert(opts.layers[2].tag_size == 0);
    }

    // -t8
    {
        char arg0[] = "lz";
        char arg1[] = "-t8";
        char arg2[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.free_layer.cfg.tag_size == 8);
        assert(lz::cli::resolve(opts, 1000));
        assert(opts.layers[2].tag_size == 8);
    }

    // hash_bits calculation up to 32 (32 GiB / 8 = 4G -> 32 bits)
    {
        char arg0[] = "lz";
        char arg1[] = "-w1";
        char arg2[] = "-h35";
        char arg3[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2, arg3};

        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 1000));
        assert(opts.layers[2].hash_bits == 32);
    }
}

void test_negative_cli_options() {
    const char* const neg_opts[] = {"-w-1", "-m-5", "-t-1", "-b-10", "-l-2"};
    for (const char* opt : neg_opts) {
        char arg0[] = "lz";
        char arg1[32];
        std::snprintf(arg1, sizeof(arg1), "%s", opt);
        char arg2[] = "file.bin";
        char* argv[] = {arg0, arg1, arg2};

        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
    }
}

void test_overflow_match_len_cli() {
    char arg0[] = "lz";
    char arg1[] = "-m4294967295";
    char arg2[] = "file.bin";
    char* argv[] = {arg0, arg1, arg2};

    lz::cli::Options opts;
    assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
}

void test_header_tag_reporting() {
    MatchFinderConfig cfg;
    cfg.min_match_len  = 5;
    cfg.max_match_len  = 64;
    cfg.dictsize       = 4096;
    cfg.hash_bits      = 10;
    cfg.max_chain_len  = 8;
    cfg.tag_size       = 6;
    cfg.skip_match_len = 64;
    cfg.overrun        = overrun_for(cfg.max_match_len);

    print_run_header("test.bin", 100, cfg);
    cfg.max_chain_len = 1;
    print_run_header("test.bin", 100, cfg);
    cfg.binary_tree   = true;
    cfg.tag_size      = 0;
    cfg.max_chain_len = 8;
    print_run_header("test.bin", 100, cfg);
}

void test_cli_default_three_layer_config() {
    // 1. Default 3-layer HC mode on a 10 MiB file
    {
        char arg0[] = "lz";
        char arg1[] = "input.bin";
        char* argv[] = {arg0, arg1};

        lz::cli::Options opts;
        assert(lz::cli::parse(2, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 10u << 20));

        assert(opts.num_layers == 3);
        assert(!opts.layers[2].binary_tree);
        assert(opts.layers[0].min_match_len == 3 && opts.layers[0].max_match_len == 3);
        assert(opts.layers[0].dictsize == (64u << 10));
        assert(opts.layers[0].hash_bits == 14);
        assert(opts.layers[0].max_chain_len == 8);
        assert(opts.layers[0].tag_size == 1);
        assert(opts.layers[0].skip_match_len == 3);
        assert(opts.layers[0].skip_insert);

        assert(opts.layers[1].min_match_len == 4 && opts.layers[1].max_match_len == 4);
        assert(opts.layers[1].dictsize == (1u << 20));
        assert(opts.layers[1].hash_bits == 18);
        assert(opts.layers[1].max_chain_len == 8);
        assert(opts.layers[1].tag_size == 1);
        assert(opts.layers[1].skip_match_len == 4);
        assert(opts.layers[1].skip_insert);

        assert(opts.layers[2].min_match_len == 5 && opts.layers[2].max_match_len == 256);
        assert(opts.layers[2].dictsize == (10u << 20));
        assert(opts.layers[2].max_chain_len == 8);
        assert(opts.layers[2].tag_size == 4);
        assert(opts.layers[2].skip_match_len == 256);
        assert(opts.layers[2].skip_insert);
    }

    // 2. CLI options without -l go to layer 3 (5+), keeping 3-layer HC mode active
    {
        char arg0[] = "lz";
        char arg1[] = "-d2m";
        char arg2[] = "-h4m";
        char arg3[] = "-w16";
        char arg4[] = "-m64";
        char arg5[] = "-t2";
        char arg6[] = "-s32";
        char arg7[] = "-i-";
        char arg8[] = "input.bin";
        char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8};

        lz::cli::Options opts;
        assert(lz::cli::parse(9, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 10u << 20));

        assert(opts.num_layers == 3);
        assert(opts.layers[2].min_match_len == 5);
        assert(opts.layers[2].max_match_len == 64);
        assert(opts.layers[2].dictsize == (2u << 20));
        assert(opts.layers[2].max_chain_len == 16);
        assert(opts.layers[2].tag_size == 2);
        assert(opts.layers[2].skip_match_len == 32);
        assert(!opts.layers[2].skip_insert);

        // Junior layers keep fixed defaults
        assert(opts.layers[0].dictsize == (64u << 10));
        assert(opts.layers[0].max_chain_len == 8);
        assert(opts.layers[0].skip_insert);
        assert(opts.layers[1].dictsize == (1u << 20));
        assert(opts.layers[1].max_chain_len == 8);
        assert(opts.layers[1].skip_insert);
    }

    // 3. Explicit -l<N> without -bt switches to single HC mode with min_match_len = N
    {
        char arg0[] = "lz";
        char arg1[] = "-l5";
        char arg2[] = "input.bin";
        char* argv5[] = {arg0, arg1, arg2};

        lz::cli::Options opts5;
        assert(lz::cli::parse(3, argv5, opts5) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts5, 10u << 20));
        assert(opts5.num_layers == 1);
        assert(opts5.layers[0].min_match_len == 5);
        assert(opts5.layers[0].max_match_len == 256);

        char arg_l4[] = "-l4";
        char arg_m4[] = "-m4";
        char* argv4[] = {arg0, arg_l4, arg_m4, arg2};

        lz::cli::Options opts4;
        assert(lz::cli::parse(4, argv4, opts4) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts4, 1000));
        assert(opts4.num_layers == 1);
        assert(opts4.layers[0].min_match_len == 4);
        assert(opts4.layers[0].max_match_len == 4);
    }

    // 4. Small file clamps all three layers' dictsize
    {
        char arg0[] = "lz";
        char arg1[] = "tiny.bin";
        char* argv[] = {arg0, arg1};

        lz::cli::Options opts;
        assert(lz::cli::parse(2, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 100));
        assert(opts.num_layers == 3);
        assert(opts.layers[0].dictsize == 100);
        assert(opts.layers[1].dictsize == 100);
        assert(opts.layers[2].dictsize == 100);
    }

    // 5. -bt with explicit -l<N> preserves -l<N>
    {
        char arg0[] = "lz";
        char arg_bt[] = "-bt";
        char arg_l5[] = "-l5";
        char arg_file[] = "input.bin";
        char* argv_bt[] = {arg0, arg_bt, arg_l5, arg_file};

        lz::cli::Options opts_bt;
        assert(lz::cli::parse(4, argv_bt, opts_bt) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_bt, 1000));
        assert(opts_bt.num_layers == 1);
        assert(opts_bt.layers[0].binary_tree);
        assert(opts_bt.layers[0].min_match_len == 5);
    }
}

void test_cli_byte_suffixes() {
    auto parse_ok = [](const char* opt1, const char* opt2) {
        char arg0[] = "lz";
        char a1[64], a2[64];
        std::snprintf(a1, sizeof(a1), "%s", opt1);
        std::snprintf(a2, sizeof(a2), "%s", opt2);
        char arg3[] = "input.bin";
        char* argv[] = {arg0, a1, a2, arg3};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        return opts;
    };

    // -d22 == -d22^ == -d4m == -d4096k == -d4194304b (and uppercase suffixes)
    const uint64_t expected_4m = 4ULL << 20;
    assert(parse_ok("-d22", "-h20").free_layer.dict_bytes == expected_4m);
    assert(parse_ok("-d22^", "-h20^").free_layer.dict_bytes == expected_4m);
    assert(parse_ok("-d4m", "-h1M").free_layer.dict_bytes == expected_4m);
    assert(parse_ok("-d4096K", "-h1024k").free_layer.dict_bytes == expected_4m);
    assert(parse_ok("-d4194304B", "-h1048576b").free_layer.dict_bytes == expected_4m);
    assert(parse_ok("-d1g", "-h2G").free_layer.dict_bytes == (1ULL << 30));
    assert(parse_ok("-d1g", "-h2G").free_layer.hashtable_bytes == (2ULL << 30));

    // -b defaults to k, also accepts b/m/g/^
    assert(parse_ok("-b16", "-d20").optblock_bytes == (16u << 10));
    assert(parse_ok("-b16k", "-d20").optblock_bytes == (16u << 10));
    assert(parse_ok("-b17^", "-d20").optblock_bytes == (128u << 10));
    assert(parse_ok("-b2m", "-d20").optblock_bytes == (2u << 20));
    assert(parse_ok("-b4096b", "-d20").optblock_bytes == 4096u);

    // Invalid sizes / suffixes / trailing garbage / overflows
    const char* const bad_opts[] = {
        "-d64", "-d0b", "-d0k", "-h0m", "-b5g", "-b0b", "-d10x", "-b33^",
        "-d4mfoo", "-b16kx", "-h20^1", "-d10kbar"
    };
    for (const char* bad : bad_opts) {
        char arg0[] = "lz";
        char a1[64];
        std::snprintf(a1, sizeof(a1), "%s", bad);
        char arg2[] = "input.bin";
        char* argv[] = {arg0, a1, arg2};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
    }
}

void test_cli_multi_layer_l_spec() {
    auto parse_and_resolve = [](std::initializer_list<const char*> args, size_t filesize) {
        std::vector<std::string> storage;
        storage.emplace_back("lz");
        for (const char* a : args) {
            storage.emplace_back(a);
        }
        storage.emplace_back("input.bin");
        std::vector<char*> argv;
        for (std::string& s : storage) {
            argv.push_back(&s[0]);
        }
        lz::cli::Options opts;
        assert(lz::cli::parse(static_cast<int>(argv.size()), argv.data(), opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, filesize));
        return opts;
    };

    // -l3m256d24h20 (single layer with inline options)
    {
        const auto opts = parse_and_resolve({"-l3m256d24h20"}, 32u << 20);
        assert(opts.num_layers == 1);
        assert(!opts.layers[0].binary_tree);
        assert(opts.layers[0].min_match_len == 3);
        assert(opts.layers[0].max_match_len == 256);
        assert(opts.layers[0].dictsize == (16u << 20));
        // 1 MiB / (8 * 8) = 16384 -> 14 bits
        assert(opts.layers[0].hash_bits == 14);
    }

    // -l3-6 == -l3m6
    {
        const auto a = parse_and_resolve({"-l3-6"}, 1u << 20);
        const auto b = parse_and_resolve({"-l3m6"}, 1u << 20);
        assert(a.num_layers == 1 && b.num_layers == 1);
        assert(a.layers[0].min_match_len == 3 && b.layers[0].min_match_len == 3);
        assert(a.layers[0].max_match_len == 6 && b.layers[0].max_match_len == 6);
        assert(a.layers[0].skip_match_len == 6 && b.layers[0].skip_match_len == 6);
    }

    // -l3-4:d100m:h20 (m after 100 is MiB suffix on d, not max_len)
    {
        const auto opts = parse_and_resolve({"-l3-4:d100m:h20"}, 200u << 20);
        assert(opts.num_layers == 1);
        assert(opts.layers[0].min_match_len == 3);
        assert(opts.layers[0].max_match_len == 4);
        assert(opts.layers[0].dictsize == (100u << 20));
        assert(opts.layers[0].hash_bits == 14);
    }

    // -l3h20,4:d22:m32,5-256 (3 layers: aux l<=3, aux l>=4, main)
    {
        const auto opts = parse_and_resolve({"-l3h20,4:d22:m32,5-256"}, 32u << 20);
        assert(opts.num_layers == 3);

        // Layer 0: l3 defaults + h20 (1 MiB / 4 = 18 bits)
        assert(opts.layers[0].min_match_len == 3 && opts.layers[0].max_match_len == 3);
        assert(opts.layers[0].dictsize == (64u << 10));
        assert(opts.layers[0].hash_bits == 18);
        assert(opts.layers[0].max_chain_len == 8);
        assert(opts.layers[0].tag_size == 1);

        // Layer 1: l4 defaults + d22 (4 MiB) + m32; hash derived from d (4 MiB / 4 = 20 bits)
        assert(opts.layers[1].min_match_len == 4 && opts.layers[1].max_match_len == 32);
        assert(opts.layers[1].dictsize == (4u << 20));
        assert(opts.layers[1].hash_bits == 20);
        assert(opts.layers[1].skip_match_len == 32);
        assert(opts.layers[1].tag_size == 1);

        // Layer 2: 5..256 main layer
        assert(opts.layers[2].min_match_len == 5 && opts.layers[2].max_match_len == 256);
        assert(opts.layers[2].dictsize == (32u << 20));
        assert(opts.layers[2].tag_size == 4);
    }

    // Auxiliary l<=2 takes l3 defaults; l>=5 takes l4 defaults; d without h derives h from d
    {
        const auto opts = parse_and_resolve({"-l2:d256k,5,6"}, 32u << 20);
        assert(opts.num_layers == 3);
        assert(opts.layers[0].min_match_len == 2 && opts.layers[0].max_match_len == 2);
        assert(opts.layers[0].dictsize == (256u << 10));
        assert(opts.layers[0].hash_bits == 16); // 256 KiB / 4 = 64K -> 16 bits
        assert(opts.layers[1].min_match_len == 5 && opts.layers[1].max_match_len == 5);
        assert(opts.layers[1].dictsize == (1u << 20));
        assert(opts.layers[1].hash_bits == 18); // 1 MiB / 4 = 256K -> 18 bits
        assert(opts.layers[2].min_match_len == 6 && opts.layers[2].max_match_len == 256);
    }

    // BT layers via prefix: -l:bt3, -l3,bt4, -l3,4,bt5
    {
        const auto b1 = parse_and_resolve({"-l:bt3"}, 1u << 20);
        assert(b1.num_layers == 1 && b1.layers[0].binary_tree && b1.layers[0].min_match_len == 3);
        assert(b1.layers[0].tag_size == 0);

        const auto b2 = parse_and_resolve({"-l3,bt4"}, 1u << 20);
        assert(b2.num_layers == 2);
        assert(!b2.layers[0].binary_tree && b2.layers[0].min_match_len == 3 && b2.layers[0].max_match_len == 3);
        assert(b2.layers[1].binary_tree && b2.layers[1].min_match_len == 4 && b2.layers[1].max_match_len == 256);

        const auto b3 = parse_and_resolve({"-l3,4,bt5"}, 1u << 20);
        assert(b3.num_layers == 3);
        assert(!b3.layers[0].binary_tree && b3.layers[0].min_match_len == 3);
        assert(!b3.layers[1].binary_tree && b3.layers[1].min_match_len == 4);
        assert(b3.layers[2].binary_tree && b3.layers[2].min_match_len == 5);
    }

    // Priority: -l settings override free CLI options on the last layer, unset fields fall back to free options
    {
        const auto opts = parse_and_resolve({"-w32", "-d22", "-t2", "-s-", "-i-", "-l3,5:w4:i"}, 16u << 20);
        assert(opts.num_layers == 2);
        assert(opts.layers[1].max_chain_len == 4); // -l overrides -w32
        assert(opts.layers[1].skip_insert);        // -l overrides -i-
        assert(opts.layers[1].dictsize == (4u << 20)); // falls back to -d22
        assert(opts.layers[1].tag_size == 2);          // falls back to -t2
        assert(opts.layers[1].skip_match_len == std::numeric_limits<uint32_t>::max()); // falls back to -s-
    }

    // Per-layer s-, i-, w, t inside -l
    {
        const auto opts = parse_and_resolve({"-l3:s-:i-:w16:t2,5"}, 1u << 20);
        assert(opts.num_layers == 2);
        assert(opts.layers[0].skip_match_len == std::numeric_limits<uint32_t>::max());
        assert(!opts.layers[0].skip_insert);
        assert(opts.layers[0].max_chain_len == 16);
        assert(opts.layers[0].tag_size == 2);
    }

    // Invalid -l specifications
    const char* const bad_ls[] = {
        "-l", "-l:bt", "-l:bt3,5", "-l2,3,4,5", "-l4,3", "-l3,3",
        "-l3-2", "-l3,", "-l,4", "-l3,,4", "-l3d100m64", "-l3x", "-l9"
    };
    for (const char* bad : bad_ls) {
        char arg0[] = "lz";
        char a1[64];
        std::snprintf(a1, sizeof(a1), "%s", bad);
        char arg2[] = "input.bin";
        char* argv[] = {arg0, a1, arg2};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
    }
}

void test_three_layer_hc_pipeline_and_reports() {
    // Include 3-byte, 4-byte, and 6-byte repeats with distinct separators
    const char text[] =
        "XYZ_ABCD_EFGHIJ_"
        "XYZ!ABCD?EFGHIJ#"
        "XYZ@ABCD$EFGHIJ%";
    const size_t filesize = sizeof(text) - 1;

    char arg0[] = "lz";
    char arg1[] = "-m64";
    char arg2[] = "mem.bin";
    char* argv[] = {arg0, arg1, arg2};

    lz::cli::Options opts;
    assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
    assert(lz::cli::resolve(opts, filesize));

    std::vector<uint8_t> buf(text, text + filesize);
    buf.insert(buf.end(), opts.max_overrun, 0);

    OptimalParserConfig pcfg;
    pcfg.min_match_len = 3;
    pcfg.max_match_len = opts.layers[2].max_match_len;
    pcfg.block_size    = opts.optblock_bytes;
    pcfg.freq_divisor  = opts.freq_divisor;
    pcfg.overrun       = opts.max_overrun;

    using Parser     = OptimalParser<DeflatePriceModel, GlobalStats>;
    using Mf3        = MatchFinder<Parser, MatchFinderStats>;
    using Mf4        = MatchFinder<Mf3, MatchFinderStats>;
    using HcPipeline = MatchFinder<Mf4, MatchFinderStats>;

    {
        HcPipeline mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(opts.layers[2]);
        mf.next_layer().init(opts.layers[1]);
        mf.next_layer().next_layer().init(opts.layers[0]);
        find_matches_reference(mf);

        const auto& s3 = mf.next_layer().next_layer().stats();
        const auto& s4 = mf.next_layer().stats();
        const auto& s5 = mf.stats();

        assert(s3.matches_emitted > 0);
        assert(s3.match_len_hist[3] == s3.matches_emitted);
        assert(s4.matches_emitted > 0);
        assert(s4.match_len_hist[4] == s4.matches_emitted);
        assert(s5.matches_emitted > 0);
        assert(s5.matches_len_ge(5) == s5.matches_emitted);

        assert(mf.model().min_match_len() == 3);
        assert(mf.model().total_matches() > 0);

        print_run_header("mem.bin", filesize, opts.layers, opts.num_layers);
        const MatchFinderStats* stats_ptrs[] = {&s3, &s4, &s5};
        print_report(filesize, 0.001, opts.layers, stats_ptrs, opts.num_layers);
    }

    // -w0 disables layer 5+ while layers 3..3 and 4..4 remain active
    {
        opts.layers[2].max_chain_len = 0;
        opts.layers[2].hash_bits     = 0;

        HcPipeline mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(opts.layers[2]);
        mf.next_layer().init(opts.layers[1]);
        mf.next_layer().next_layer().init(opts.layers[0]);
        find_matches_reference(mf);

        assert(mf.stats().positions_processed == 0);
        assert(mf.next_layer().stats().matches_emitted > 0);
        assert(mf.next_layer().next_layer().stats().matches_emitted > 0);
        assert(mf.model().total_matches() > 0);

        print_run_header("mem_w0.bin", filesize, opts.layers, opts.num_layers);
        const MatchFinderStats* stats_ptrs[] = {
            &mf.next_layer().next_layer().stats(),
            &mf.next_layer().stats(),
            &mf.stats()
        };
        print_report(filesize, 0.001, opts.layers, stats_ptrs, opts.num_layers);
    }

    // 2-layer HC + BT (3..3 HC inside 4..64 BT)
    {
        char arg_l[] = "-l3,bt4:m64";
        char* argv_bt2[] = {arg0, arg_l, arg2};
        lz::cli::Options opts_bt2;
        assert(lz::cli::parse(3, argv_bt2, opts_bt2) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_bt2, filesize));
        assert(opts_bt2.num_layers == 2);
        assert(!opts_bt2.layers[0].binary_tree && opts_bt2.layers[1].binary_tree);

        using Bt2 = BinaryTreeMF<Mf3, MatchFinderStats>;
        Bt2 mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(opts_bt2.layers[1]);
        mf.next_layer().init(opts_bt2.layers[0]);
        find_matches_reference(mf);

        assert(mf.next_layer().stats().matches_emitted > 0);
        assert(mf.stats().matches_emitted > 0);
        assert(mf.model().total_matches() > 0);

        print_run_header("mem_bt2.bin", filesize, opts_bt2.layers, opts_bt2.num_layers);
        const MatchFinderStats* stats_ptrs[] = {&mf.next_layer().stats(), &mf.stats()};
        print_report(filesize, 0.001, opts_bt2.layers, stats_ptrs, opts_bt2.num_layers);
    }

    // 2-layer HC (3..3 inside 5..64)
    {
        char arg_l[] = "-l3,5:m64";
        char* argv_hc2[] = {arg0, arg_l, arg2};
        lz::cli::Options opts_hc2;
        assert(lz::cli::parse(3, argv_hc2, opts_hc2) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_hc2, filesize));
        assert(opts_hc2.num_layers == 2);
        assert(!opts_hc2.layers[0].binary_tree && !opts_hc2.layers[1].binary_tree);
        assert(opts_hc2.max_overrun == overrun_for(64));

        using Hc2 = MatchFinder<Mf3, MatchFinderStats>;
        Hc2 mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(opts_hc2.layers[1]);
        mf.next_layer().init(opts_hc2.layers[0]);
        find_matches_reference(mf);

        assert(mf.next_layer().stats().matches_emitted > 0);
        assert(mf.next_layer().stats().match_len_hist[3] == mf.next_layer().stats().matches_emitted);
        assert(mf.stats().matches_emitted > 0);
        assert(mf.stats().matches_len_ge(5) == mf.stats().matches_emitted);
        assert(mf.model().total_matches() > 0);

        print_run_header("mem_hc2.bin", filesize, opts_hc2.layers, opts_hc2.num_layers);
        const MatchFinderStats* stats_ptrs[] = {&mf.next_layer().stats(), &mf.stats()};
        print_report(filesize, 0.001, opts_hc2.layers, stats_ptrs, opts_hc2.num_layers);
    }

    // 3-layer HC + BT (3..3 HC -> 4..4 HC -> 5..64 BT)
    {
        char arg_l[] = "-l3,4,bt5:m64";
        char* argv_bt3[] = {arg0, arg_l, arg2};
        lz::cli::Options opts_bt3;
        assert(lz::cli::parse(3, argv_bt3, opts_bt3) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_bt3, filesize));
        assert(opts_bt3.num_layers == 3);
        assert(!opts_bt3.layers[0].binary_tree && !opts_bt3.layers[1].binary_tree && opts_bt3.layers[2].binary_tree);
        assert(opts_bt3.max_overrun == overrun_for(64));

        using Bt3 = BinaryTreeMF<Mf4, MatchFinderStats>;
        Bt3 mf;
        mf.init_parser(buf.data(), filesize, pcfg);
        mf.init(opts_bt3.layers[2]);
        mf.next_layer().init(opts_bt3.layers[1]);
        mf.next_layer().next_layer().init(opts_bt3.layers[0]);
        find_matches_reference(mf);

        assert(mf.next_layer().next_layer().stats().matches_emitted > 0);
        assert(mf.next_layer().next_layer().stats().match_len_hist[3] ==
               mf.next_layer().next_layer().stats().matches_emitted);
        assert(mf.next_layer().stats().matches_emitted > 0);
        assert(mf.next_layer().stats().match_len_hist[4] == mf.next_layer().stats().matches_emitted);
        assert(mf.stats().matches_emitted > 0);
        assert(mf.stats().matches_len_ge(5) == mf.stats().matches_emitted);
        assert(mf.model().total_matches() > 0);

        print_run_header("mem_bt3.bin", filesize, opts_bt3.layers, opts_bt3.num_layers);
        const MatchFinderStats* stats_ptrs[] = {
            &mf.next_layer().next_layer().stats(),
            &mf.next_layer().stats(),
            &mf.stats()
        };
        print_report(filesize, 0.001, opts_bt3.layers, stats_ptrs, opts_bt3.num_layers);
    }

    // parse() max_overrun uses last layer's explicit max_match_len (-l3-4 -> overrun_for(4))
    {
        char arg_l[] = "-l3-4";
        char* argv_ov[] = {arg0, arg_l, arg2};
        lz::cli::Options opts_ov;
        assert(lz::cli::parse(3, argv_ov, opts_ov) == lz::cli::ParseStatus::ok);
        assert(opts_ov.max_overrun == overrun_for(4));
    }
}

void test_cli_deflate_presets() {
    char arg0[] = "lz";
    char file[] = "input.bin";

    // -deflate alone: pure preset equivalent to -d32k -h128k -l4
    {
        char flag[] = "-deflate";
        char* argv[] = {arg0, flag, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.asm_pass == 0u);
        assert(opts.num_specs == 1);
        assert(opts.specs[0].cfg.min_match_len == 4u);
        assert(opts.free_layer.dict_bytes == (32ULL << 10));
        assert(opts.free_layer.hashtable_bytes == (128ULL << 10));
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.num_layers == 1);
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].max_match_len == 256u);
        assert(opts.layers[0].dictsize == (32u << 10));
        assert(opts.layers[0].hash_bits == 11u); // 128 KiB / (8 * 8) = 2048 rows
    }

    // -deflate64 -pass1: equivalent to -d64k -h256k -l4 -pass1
    {
        char f1[] = "-deflate64";
        char f2[] = "-pass1";
        char* argv[] = {arg0, f1, f2, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.asm_pass == 1u);
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.num_layers == 1);
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].dictsize == (64u << 10));
        assert(opts.layers[0].hash_bits == 12u); // 256 KiB / (8 * 8) = 4096 rows
    }

    // -deflate followed by -h64k overrides hash budget while keeping d=32k and -l4
    {
        char f1[] = "-deflate";
        char f2[] = "-h64k";
        char f3[] = "-pass2";
        char* argv[] = {arg0, f1, f2, f3, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.asm_pass == 2u);
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].dictsize == (32u << 10));
        assert(opts.layers[0].hash_bits == 10u); // 64 KiB / 64 = 1024 rows
    }

    // Numeric -pass<0..4> (fused and space-separated) and invalid -pass5 rejection
    {
        char p4[] = "-pass";
        char v4[] = "4";
        char* argv_sp[] = {arg0, p4, v4, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv_sp, opts) == lz::cli::ParseStatus::ok);
        assert(opts.asm_pass == 4u);
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].dictsize == (32u << 10));
        assert(opts.layers[0].max_match_len == 258u);

        char p3[] = "-pass3";
        char p0[] = "-pass0";
        char* argv_rst[] = {arg0, p3, p0, file};
        lz::cli::Options opts0;
        assert(lz::cli::parse(4, argv_rst, opts0) == lz::cli::ParseStatus::ok);
        assert(opts0.asm_pass == 0u);

        char p5[] = "-pass5";
        char* argv_bad[] = {arg0, p5, file};
        lz::cli::Options opts_bad;
        assert(lz::cli::parse(3, argv_bad, opts_bad) == lz::cli::ParseStatus::error);
    }

    // -deflate followed by -l3,4 overrides -l4 in reference mode while keeping d=32k, h=128k on last layer
    {
        char f1[] = "-deflate";
        char f2[] = "-l3,4";
        char* argv[] = {arg0, f1, f2, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.num_layers == 2);
        assert(opts.layers[0].min_match_len == 3u);
        assert(opts.layers[1].min_match_len == 4u);
        assert(opts.layers[1].dictsize == (32u << 10));
        assert(opts.layers[1].hash_bits == 11u);
    }

    // -deflate -m4 is valid, -deflate -m3 is rejected (min_match_len 4 > max_match_len 3)
    {
        char f1[] = "-deflate";
        char m4[] = "-m4";
        char m3[] = "-m3";
        char* argv_ok[]  = {arg0, f1, m4, file};
        char* argv_bad[] = {arg0, f1, m3, file};
        lz::cli::Options opts_ok, opts_bad;
        assert(lz::cli::parse(4, argv_ok, opts_ok) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts_ok, 1024u));
        assert(opts_ok.layers[0].min_match_len == 4u && opts_ok.layers[0].max_match_len == 4u);
        assert(lz::cli::parse(4, argv_bad, opts_bad) == lz::cli::ParseStatus::error);
    }

    // -deflate -l5 -pass1 overrides -l4 to -l5
    {
        char f1[] = "-deflate";
        char f2[] = "-l5";
        char f3[] = "-pass1";
        char* argv[] = {arg0, f1, f2, f3, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 1024u * 1024u));
        assert(opts.layers[0].min_match_len == 5u);
        assert(opts.layers[0].dictsize == (32u << 10));
    }

    // -deflate -deflate64: last wins
    {
        char f1[] = "-deflate";
        char f2[] = "-deflate64";
        char* argv[] = {arg0, f1, f2, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.specs[0].cfg.min_match_len == 4u);
        assert(opts.free_layer.dict_bytes == (64ULL << 10));
        assert(opts.free_layer.hashtable_bytes == (256ULL << 10));
    }

    // Removed -p option must be rejected
    {
        char bad[] = "-p2";
        char* argv[] = {arg0, bad, file};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::error);
    }
}

void test_cli_zstd_options() {
    // 1. -zstd alone (estimator only, preserves default -d1g, -l3,4,5, -b128k, -m256)
    {
        char a0[] = "lz";
        char a1[] = "-zstd";
        char a2[] = "in.bin";
        char* argv[] = {a0, a1, a2};
        lz::cli::Options opts;
        assert(lz::cli::parse(3, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.zstd_codec);
        assert(!opts.deflate_codec);
        assert(opts.output_filename == nullptr);
        assert(lz::cli::resolve(opts, 100000));
        assert(opts.num_layers == 3);
        assert(opts.layers[0].min_match_len == 3);
        assert(opts.layers[2].max_match_len == 256);
        assert(opts.optblock_bytes == (128u << 10));
    }

    // 2. Order independence: -zstd -o out.zst vs -o out.zst -zstd
    {
        char a0[] = "lz";
        char a1[] = "-o";
        char a2[] = "out.zst";
        char a3[] = "-zstd";
        char a4[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3, a4};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.zstd_codec);
        assert(!opts.deflate_codec);
        assert(std::strcmp(opts.output_filename, "out.zst") == 0);
        assert(lz::cli::resolve(opts, 100000));
        assert(opts.layers[2].max_match_len == 256);
    }

    // 3. -zstd combined with -deflate preset keeps Zstd codec with 32 KiB dict & -l4
    {
        char a0[] = "lz";
        char a1[] = "-deflate";
        char a2[] = "-zstd";
        char a3[] = "-oout.zst";
        char a4[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3, a4};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(opts.zstd_codec && !opts.deflate_codec);
        assert(lz::cli::resolve(opts, 100000));
        assert(opts.num_layers == 1);
        assert(opts.layers[0].dictsize == 32768u);
        assert(opts.layers[0].min_match_len == 4u);
    }

    // 4. -zstd with ASM -pass1..-pass4 is accepted; -o with -pass1..3, -b256k, -l2 are rejected
    {
        char a0[] = "lz", a1[] = "-zstd", a2[] = "-pass3", a3[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 100000));
        assert(opts.zstd_codec && !opts.deflate_codec);
        assert(opts.asm_pass == 3u);
        assert(opts.num_layers == 1);
        assert(opts.layers[0].min_match_len == 5u);
    }
    {
        char a0[] = "lz", a1[] = "-zstd", a2[] = "-pass4", a3[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 2000000));
        assert(opts.zstd_codec && !opts.deflate_codec);
        assert(opts.asm_pass == 4u);
        assert(opts.num_layers == 1);
        assert(opts.layers[0].min_match_len == 4u);
        assert(opts.layers[0].max_match_len == 256u);
        assert(opts.layers[0].dictsize == 2000000u);
    }
    {
        char a0[] = "lz", a1[] = "-oout.zst", a2[] = "-pass4", a3[] = "-d4m", a4[] = "-zstd", a5[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3, a4, a5};
        lz::cli::Options opts;
        assert(lz::cli::parse(6, argv, opts) == lz::cli::ParseStatus::ok);
        assert(lz::cli::resolve(opts, 8u << 20));
        assert(opts.zstd_codec && !opts.deflate_codec);
        assert(opts.asm_pass == 4u);
        assert(std::strcmp(opts.output_filename, "out.zst") == 0);
        assert(opts.layers[0].dictsize == (4u << 20));
        assert(opts.layers[0].min_match_len == 4u);
    }
    {
        char a0[] = "lz", a1[] = "-zstd", a2[] = "-pass3", a3[] = "-oout.zst", a4[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3, a4};
        lz::cli::Options opts;
        assert(lz::cli::parse(5, argv, opts) == lz::cli::ParseStatus::ok);
        assert(!lz::cli::resolve(opts, 100000));
    }
    {
        char a0[] = "lz", a1[] = "-zstd", a2[] = "-b256k", a3[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(!lz::cli::resolve(opts, 100000));
    }
    {
        char a0[] = "lz", a1[] = "-zstd", a2[] = "-l2", a3[] = "in.bin";
        char* argv[] = {a0, a1, a2, a3};
        lz::cli::Options opts;
        assert(lz::cli::parse(4, argv, opts) == lz::cli::ParseStatus::ok);
        assert(!lz::cli::resolve(opts, 100000));
    }

    // 5. -ht3<S> (fused & space-separated, default '^' suffix, last wins, no conflict with -h)
    auto parse_args_vec = [](const std::vector<std::string>& args, lz::cli::Options& opts) -> lz::cli::ParseStatus {
        std::vector<std::string> owned = args;
        std::vector<char*>       argv;
        argv.reserve(owned.size());
        for (std::string& s : owned) {
            argv.push_back(&s[0]);
        }
        return lz::cli::parse(static_cast<int>(argv.size()), argv.data(), opts);
    };
    {
        // Without -ht3/-k, opt_parser_ht3_bytes and opt_parser_k stay 0 (auto/default) even on tiny files
        lz::cli::Options opts;
        assert(parse_args_vec({"lz", "-zstd", "-pass4", "-l3", "in.bin"}, opts) == lz::cli::ParseStatus::ok);
        assert(opts.opt_parser_ht3_bytes == 0u && opts.opt_parser_k == 0u);
        assert(lz::cli::resolve(opts, 100u));
        assert(opts.opt_parser_ht3_bytes == 0u && opts.opt_parser_k == 0u);

        // -k2..5 accepted; -k0, -k1, -k6 rejected
        for (uint32_t k : {2u, 3u, 4u, 5u}) {
            lz::cli::Options ko;
            assert(parse_args_vec({"lz", "-k" + std::to_string(k), "in.bin"}, ko) == lz::cli::ParseStatus::ok);
            assert(ko.opt_parser_k == k);
        }
        for (const char* bad_k : {"-k0", "-k1", "-k6", "-k-1"}) {
            lz::cli::Options ko;
            assert(parse_args_vec({"lz", bad_k, "in.bin"}, ko) == lz::cli::ParseStatus::error);
        }

        struct Ht3Case { std::vector<std::string> args; uint64_t exp_bytes; };
        const std::vector<Ht3Case> ok_cases = {
            {{"lz", "-ht316", "in.bin"}, 65536u},
            {{"lz", "-ht3", "16", "in.bin"}, 65536u},
            {{"lz", "-ht3", "17", "in.bin"}, 131072u},
            {{"lz", "-ht3", "17^", "in.bin"}, 131072u},
            {{"lz", "-ht3", "128k", "in.bin"}, 131072u},
            {{"lz", "-ht3128K", "in.bin"}, 131072u},
            {{"lz", "-ht3", "131072b", "in.bin"}, 131072u},
            {{"lz", "-ht3", "1m", "in.bin"}, 1ULL << 20},
            {{"lz", "-ht3", "26", "in.bin"}, 64ULL << 20},
            {{"lz", "-ht3", "27", "in.bin"}, 128ULL << 20},
            {{"lz", "-ht3", "128m", "in.bin"}, 128ULL << 20},
            {{"lz", "-ht3", "0", "in.bin"}, 1u},
            {{"lz", "-ht3", "1b", "in.bin"}, 1u},
            {{"lz", "-ht3", "16b", "in.bin"}, 16u},
            {{"lz", "-ht3", "24b", "in.bin"}, 24u},
            {{"lz", "-ht3", "100k", "in.bin"}, 100ULL << 10},
            {{"lz", "-ht3", "16k", "-ht3", "256k", "in.bin"}, 256ULL << 10},
        };
        for (const Ht3Case& c : ok_cases) {
            lz::cli::Options o;
            assert(parse_args_vec(c.args, o) == lz::cli::ParseStatus::ok);
            assert(o.opt_parser_ht3_bytes == c.exp_bytes);
        }

        // Non-conflict with -h<S> (-h3, -h32k, -h30, -h 20) in either order
        {
            lz::cli::Options o1, o2, o3, o4;
            assert(parse_args_vec({"lz", "-h3", "in.bin"}, o1) == lz::cli::ParseStatus::ok);
            assert(o1.opt_parser_ht3_bytes == 0u && o1.free_layer.hashtable_bytes == (1ULL << 3));
            assert(parse_args_vec({"lz", "-h32k", "in.bin"}, o2) == lz::cli::ParseStatus::ok);
            assert(o2.opt_parser_ht3_bytes == 0u && o2.free_layer.hashtable_bytes == (32ULL << 10));
            assert(parse_args_vec({"lz", "-h30", "-ht3", "16k", "in.bin"}, o3) == lz::cli::ParseStatus::ok);
            assert(o3.free_layer.hashtable_bytes == (1ULL << 30) && o3.opt_parser_ht3_bytes == (16ULL << 10));
            assert(parse_args_vec({"lz", "-ht316k", "-h", "20", "in.bin"}, o4) == lz::cli::ParseStatus::ok);
            assert(o4.free_layer.hashtable_bytes == (1ULL << 20) && o4.opt_parser_ht3_bytes == (16ULL << 10));
        }

        // Invalid -ht3 forms
        const std::vector<std::vector<std::string>> bad_cases = {
            {"lz", "-ht3"},
            {"lz", "-ht3", "0b", "in.bin"},
            {"lz", "-ht3", "0k", "in.bin"},
            {"lz", "-ht3", "28", "in.bin"},
            {"lz", "-ht3", "129m", "in.bin"},
            {"lz", "-ht3", "134217729b", "in.bin"},
            {"lz", "-ht3", "-1", "in.bin"},
            {"lz", "-ht3", "abc", "in.bin"},
            {"lz", "-ht3", "64kx", "in.bin"},
            {"lz", "-ht", "64k", "in.bin"},
            {"lz", "-ht2", "64k", "in.bin"},
            {"lz", "-ht4", "64k", "in.bin"},
            {"lz", "-ht3foo", "in.bin"},
        };
        for (const auto& args : bad_cases) {
            lz::cli::Options o;
            assert(parse_args_vec(args, o) == lz::cli::ParseStatus::error);
        }
    }
}

} // namespace

int main() {
    test_cli_parser_options();
    test_cli_options_w_t_hash_bits();
    test_negative_cli_options();
    test_overflow_match_len_cli();
    test_header_tag_reporting();
    test_cli_default_three_layer_config();
    test_cli_byte_suffixes();
    test_cli_multi_layer_l_spec();
    test_three_layer_hc_pipeline_and_reports();
    test_cli_deflate_presets();
    test_cli_zstd_options();

    std::printf("test-lz-cli: all tests passed.\n");
    return 0;
}
