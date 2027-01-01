// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// ISA-independent unit tests for blz CLI modules (cli/levels.hpp, cli/options.hpp, cli/bench.hpp, cli/io.hpp, cli/runner.hpp).
// Test index:
//   - test_level_presets          : calibrated Zstd/DEFLATE level tables (-8..-15), ht3_bits, and default checksum flags
//   - test_small_file_downsizing  : auto dict/hash/ht3 downsizing, chain-override budget, params_equal, wlog clamping, 2/4 GiB limits
//   - test_option_parsing         : short/long flags, --zstd=/--blz= overrides (incl. ht3/ht3Log/ht3Bits), -C/--no-check & -c/--rm, version labels, error cases
//   - test_bench_parsing_and_plan : -b/-e/-i/-B/-S parsing and benchmark level deduplication / out-of-range filtering
//   - test_utf8_display_formatting: 17-column UTF-8 tail truncation & width calculation (Cyrillic, CJK, combining)
//   - test_io_helpers             : RawBuffer, size limits, O_EXCL/is_regular, finalize/interrupt, null sink, remove_file_status, symlinks/junctions, POSIX FIFO

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "bench.hpp"
#include "console.hpp"
#include "fs.hpp"
#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "options.hpp"
#include "runner.hpp"
#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

bool parse_vec(const std::vector<std::string>& args, blz::cli::Options& opts, std::string& err) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1u);
    argv.push_back("blz");
    for (const std::string& s : args) {
        argv.push_back(s.c_str());
    }
    return blz::cli::parse_args(static_cast<int>(argv.size()), argv.data(), opts, err);
}

void test_level_presets() {
    struct Expected {
        int      level;
        uint32_t dict;
        uint32_t chain;
        uint32_t hash_bits;
        uint64_t table_bytes;
    };

    // Zstd levels 8..15 on 100 MB input
    const Expected zstd_exp[8] = {
        { 8, 2u << 20,  8u, 16u,  4ULL << 20},
        { 9, 4u << 20,  8u, 17u,  8ULL << 20},
        {10, 4u << 20,  8u, 18u, 16ULL << 20},
        {11, 4u << 20, 16u, 17u, 16ULL << 20},
        {12, 4u << 20, 16u, 18u, 32ULL << 20},
        {13, 4u << 20, 16u, 18u, 32ULL << 20},
        {14, 4u << 20, 32u, 17u, 32ULL << 20},
        {15, 4u << 20, 32u, 18u, 64ULL << 20},
    };
    blz::cli::ParamOverrides empty_ov{};
    for (const Expected& e : zstd_exp) {
        bulatlz::Params p{};
        std::string     err;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, e.level, empty_ov,
                                        100000000ULL, true, p, err));
        assert(p.codec == BULATLZ_CODEC_ZSTD);
        assert(p.dict_size == e.dict);
        assert(p.chain_len == e.chain);
        assert(p.hash_bits == e.hash_bits);
        assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == e.table_bytes);
        assert(p.min_match_len == 3u);
        assert(p.max_match_len == 256u);
        assert(p.block_size == 131072u);
        assert(p.fast_match_len == 32u);
        assert(p.parser_k == ((e.chain == 8u) ? 2u : 3u));
        assert(p.content_checksum == 1u);
        assert(p.ht3_bits == 14u);
        assert(blz::cli::ht3_table_bytes(p.ht3_bits) == (128ULL << 10));
    }
    assert(blz::cli::ht3_table_bytes(1u) == 16u);
    assert(blz::cli::ht3_table_bytes(24u) == (128ULL << 20));

    // DEFLATE levels 8..15 on 100 KB input
    const Expected def_exp[8] = {
        { 8, 32768u,  8u, 11u, 128ULL << 10},
        { 9, 32768u,  8u, 11u, 128ULL << 10},
        {10, 32768u,  8u, 12u, 256ULL << 10},
        {11, 32768u, 16u, 11u, 256ULL << 10},
        {12, 32768u, 16u, 11u, 256ULL << 10},
        {13, 32768u, 16u, 12u, 512ULL << 10},
        {14, 32768u, 32u, 11u, 512ULL << 10},
        {15, 32768u, 32u, 11u, 512ULL << 10},
    };
    for (const Expected& e : def_exp) {
        bulatlz::Params p{};
        std::string     err;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, e.level, empty_ov,
                                        100000ULL, true, p, err));
        assert(p.codec == BULATLZ_CODEC_DEFLATE);
        assert(p.dict_size == e.dict);
        assert(p.chain_len == e.chain);
        assert(p.hash_bits == e.hash_bits);
        assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == e.table_bytes);
        assert(p.min_match_len == 3u);
        assert(p.max_match_len == 258u);
        assert(p.block_size == 131072u);
        assert(p.fast_match_len == 32u);
        assert(p.parser_k == 3u);
        assert(p.content_checksum == 0u);
        assert(p.ht3_bits == 13u);
        assert(blz::cli::ht3_table_bytes(p.ht3_bits) == (64ULL << 10));
    }
}

void test_small_file_downsizing() {
    blz::cli::ParamOverrides empty_ov{};
    bulatlz::Params          p{};
    std::string              err;

    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 0u, true, p, err));
    assert(p.dict_size == 1u);
    assert(p.hash_bits == 1u);
    assert(p.ht3_bits == 1u);

    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 10240u, true, p, err));
    assert(p.dict_size == 10240u);
    assert(p.hash_bits == 10u);
    assert(p.ht3_bits == 14u);
    assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (256ULL << 10));

    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 1ULL << 20, true, p, err));
    assert(p.dict_size == (1u << 20));
    assert(p.hash_bits == 16u);
    assert(p.ht3_bits == 14u);
    assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (16ULL << 20));

    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 4ULL << 20, true, p, err));
    assert(p.dict_size == (4u << 20));
    assert(p.hash_bits == 18u);
    assert(p.ht3_bits == 14u);

    // Zstd & DEFLATE small-file ht3_bits downsizing thresholds (14 cap Zstd, 13 cap DEFLATE)
    {
        struct Ht3Case { uint64_t sz; uint32_t exp_zstd; uint32_t exp_def; };
        const Ht3Case cases[] = {
            {0u, 1u, 1u}, {1u, 10u, 10u}, {1024u, 10u, 10u}, {1025u, 11u, 11u}, {2048u, 11u, 11u},
            {2049u, 12u, 12u}, {4096u, 12u, 12u}, {4097u, 13u, 13u}, {8192u, 13u, 13u},
            {8193u, 14u, 13u}, {16383u, 14u, 13u}, {16384u, 14u, 13u},
        };
        for (const Ht3Case& c : cases) {
            assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, empty_ov, c.sz, true, p, err));
            assert(p.ht3_bits == c.exp_zstd);
            assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 8, empty_ov, c.sz, true, p, err));
            assert(p.ht3_bits == c.exp_def);
        }
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, empty_ov, 0u, false, p, err));
        assert(p.ht3_bits == 14u);
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 8, empty_ov, 0u, false, p, err));
        assert(p.ht3_bits == 13u);
    }

    // Explicit overrides must NOT be downsized for small files
    blz::cli::ParamOverrides ov{};
    ov.has_dict   = true;
    ov.dict_bytes = 2ULL << 20;
    ov.hash_kind  = blz::cli::HashOverrideKind::bytes;
    ov.hash_value = 16ULL << 20;
    ov.ht3_kind   = blz::cli::Ht3OverrideKind::bytes;
    ov.ht3_value  = 256ULL << 10;
    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, ov, 100u, true, p, err));
    assert(p.dict_size == (2u << 20));
    assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (16ULL << 20));
    assert(p.ht3_bits == 15u);
    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, ov, 0u, true, p, err));
    assert(p.ht3_bits == 15u);

    ov.ht3_kind  = blz::cli::Ht3OverrideKind::bits;
    ov.ht3_value = 18u;
    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, ov, 0u, true, p, err));
    assert(p.ht3_bits == 18u);

    // params_equal() accounts for ht3_bits
    {
        bulatlz::Params a = p;
        bulatlz::Params b = p;
        assert(blz::cli::params_equal(a, b));
        b.ht3_bits = 14u;
        assert(!blz::cli::params_equal(a, b));
    }

    // Overriding chain_len without overriding hash preserves the level's byte budget (including downsized)
    {
        blz::cli::ParamOverrides w8_ov{};
        w8_ov.has_chain = true;
        w8_ov.chain_len = 8u;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, w8_ov, 100000000ULL, true, p, err));
        assert(p.chain_len == 8u && p.hash_bits == 20u && p.parser_k == 2u);
        assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (64ULL << 20));

        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, w8_ov, 10240u, true, p, err));
        assert(p.chain_len == 8u && p.hash_bits == 12u && p.parser_k == 2u);
        assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (256ULL << 10));

        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, w8_ov, 0u, true, p, err));
        assert(p.chain_len == 8u && p.hash_bits == 1u && p.parser_k == 2u);

        // DEFLATE W=8 stays auto K=3
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, w8_ov, 100000u, true, p, err));
        assert(p.chain_len == 8u && p.parser_k == 3u);

        blz::cli::ParamOverrides w32_ov{};
        w32_ov.has_chain = true;
        w32_ov.chain_len = 32u;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, w32_ov, 100u, true, p, err));
        assert(p.chain_len == 32u && p.hash_bits == 3u && p.parser_k == 3u);
        assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == 2048u);

        // Explicit parser_k overrides auto K in both directions
        w8_ov.has_parser_k  = true;
        w8_ov.parser_k      = 3u;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, w8_ov, 100000u, true, p, err));
        assert(p.chain_len == 8u && p.parser_k == 3u);
        w32_ov.has_parser_k = true;
        w32_ov.parser_k     = 2u;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, w32_ov, 100u, true, p, err));
        assert(p.chain_len == 32u && p.parser_k == 2u);
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 8, w32_ov, 100u, true, p, err));
        assert(p.chain_len == 32u && p.parser_k == 2u);

        // CLI still rejects level 0 (strict 8..15 range)
        assert(!blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 0, empty_ov, 0u, false, p, err));
    }

    // dict_window_log clamps small/empty dictionaries to valid Zstd windowLog [10..31]
    assert(blz::cli::dict_window_log(0u) == 10u);
    assert(blz::cli::dict_window_log(1u) == 10u);
    assert(blz::cli::dict_window_log(100u) == 10u);
    assert(blz::cli::dict_window_log(1024u) == 10u);
    assert(blz::cli::dict_window_log(1025u) == 11u);
    assert(blz::cli::dict_window_log(32768u) == 15u);
    assert(blz::cli::dict_window_log(4u << 20) == 22u);
    assert(blz::cli::dict_window_log(1u << 31) == 31u);

    // effective_window_log mirrors Zstd's max(eff_dict, eff_block) in [10..31] and keeps DEFLATE dict-based
    {
        blz::cli::ParamOverrides small_d_big_b{};
        small_d_big_b.has_dict   = true;
        small_d_big_b.dict_bytes = 4096u;
        small_d_big_b.has_block  = true;
        small_d_big_b.block_size = 131072u;
        bulatlz::Params pz{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, small_d_big_b, 200000u, true, pz, err));
        assert(blz::cli::effective_window_log(pz, 0u, false) == 17u);
        assert(blz::cli::effective_window_log(pz, 200000u, true) == 17u);
        assert(blz::cli::effective_window_log(pz, 10000u, true) == 14u);
        assert(blz::cli::effective_window_log(pz, 100u, true) == 10u);
        assert(blz::cli::effective_window_log(pz, 0u, true) == 10u);

        blz::cli::ParamOverrides big_d{};
        big_d.has_dict   = true;
        big_d.dict_bytes = 4ULL << 20;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, big_d, 100u, true, pz, err));
        assert(pz.dict_size == (4u << 20));
        assert(blz::cli::effective_window_log(pz, 100u, true) == 10u);
        assert(blz::cli::effective_window_log(pz, 0u, false) == 22u);

        bulatlz::Params pd{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, empty_ov, 0u, false, pd, err));
        assert(blz::cli::effective_window_log(pd, 0u, false) == 15u);
        assert(blz::cli::effective_window_log(pd, 200000u, true) == 15u);
        assert(blz::cli::effective_window_log(pd, 100u, true) == 10u);
    }

    // Early input-size limit matches libbulatlz N=4 (2 GiB) vs N=5 (UINT32_MAX - 1) rules
    {
        bulatlz::Params pz{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 0u, false, pz, err));
        assert(bulatlz::recommended_input_overrun(pz) == 128u);
        assert(blz::cli::max_input_size_for_params(pz)
               == static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1u);
        assert(std::string(blz::cli::input_size_limit_description(pz)).find("4 GiB") != std::string::npos);

        bulatlz::Params pd{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, empty_ov, 0u, false, pd, err));
        assert(bulatlz::recommended_input_overrun(pd) == 128u);
        assert(pd.min_match_len == 3u);
        assert(blz::cli::uses_pass1_n4(pd));
        assert(blz::cli::max_input_size_for_params(pd) == (uint64_t{1} << 31));
        assert(std::string(blz::cli::input_size_limit_description(pd)).find("2 GiB") != std::string::npos);
        assert(std::string(blz::cli::input_size_limit_description(pd)).find("DEFLATE minMatch=3") != std::string::npos);

        blz::cli::ParamOverrides n4m64{};
        n4m64.has_min_match  = true;
        n4m64.min_match_len  = 4u;
        n4m64.has_fast_match = true;
        n4m64.fast_match_len = 64u;
        bulatlz::Params pn4{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, n4m64, 0u, false, pn4, err));
        assert(blz::cli::uses_pass1_n4(pn4));
        assert(blz::cli::max_input_size_for_params(pn4) == (uint64_t{1} << 31));
        assert(std::string(blz::cli::input_size_limit_description(pn4)).find("minMatch=4") != std::string::npos);

        bulatlz::Params pdn4{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, n4m64, 0u, false, pdn4, err));
        assert(blz::cli::uses_pass1_n4(pdn4));
        assert(blz::cli::max_input_size_for_params(pdn4) == (uint64_t{1} << 31));

        blz::cli::ParamOverrides n5_ov{};
        n5_ov.has_min_match = true;
        n5_ov.min_match_len = 5u;
        bulatlz::Params pdn5{};
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, n5_ov, 0u, false, pdn5, err));
        assert(!blz::cli::uses_pass1_n4(pdn5));
        assert(blz::cli::max_input_size_for_params(pdn5)
               == static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1u);
        assert(std::string(blz::cli::input_size_limit_description(pdn5)).find("4 GiB") != std::string::npos);
    }
}

void test_option_parsing() {
    blz::cli::Options opts;
    std::string       err;

    assert(parse_vec({}, opts, err));
    assert(opts.action == blz::cli::Action::compress);
    assert(opts.codec == BULATLZ_CODEC_ZSTD);
    assert(opts.level == 15);
    assert(opts.verbosity == 1);
    assert(!opts.force && !opts.remove_src && !opts.to_stdout);
    assert(opts.input_paths.empty());

    assert(parse_vec({"-fk12", "-oout.zst", "--", "-weird.txt"}, opts, err));
    assert(opts.force);
    assert(!opts.remove_src);
    assert(opts.level == 12);
    assert(opts.output_path == "out.zst");
    assert(!opts.to_stdout);
    assert(opts.input_paths.size() == 1u && opts.input_paths[0] == "-weird.txt");

    assert(parse_vec({"-o", "a.zst", "-c", "in.bin"}, opts, err));
    assert(opts.to_stdout && opts.output_path.empty());
    assert(parse_vec({"-c", "-o", "b.zst", "in.bin"}, opts, err));
    assert(!opts.to_stdout && opts.output_path == "b.zst");

    assert(parse_vec({"--rm", "-k", "in.bin"}, opts, err));
    assert(!opts.remove_src);
    assert(parse_vec({"-k", "--rm", "in.bin"}, opts, err));
    assert(opts.remove_src);

    // -c/--stdout destination flag stays independent of --rm (matching zstd; runner ignores --rm on stdout)
    assert(parse_vec({"--rm", "-c", "in.bin"}, opts, err));
    assert(opts.to_stdout && opts.output_path.empty() && opts.remove_src);
    assert(parse_vec({"-c", "--rm", "in.bin"}, opts, err));
    assert(opts.to_stdout && opts.output_path.empty() && opts.remove_src);
    assert(parse_vec({"--rm", "--stdout", "in.bin"}, opts, err));
    assert(opts.to_stdout && opts.output_path.empty() && opts.remove_src);
    assert(parse_vec({"--rm", "-o", "out.zst", "-c", "in.bin"}, opts, err));
    assert(opts.to_stdout && opts.output_path.empty() && opts.remove_src);
    assert(parse_vec({"--rm", "-c", "-o", "out.zst", "in.bin"}, opts, err));
    assert(!opts.to_stdout && opts.output_path == "out.zst" && opts.remove_src);
    assert(parse_vec({"--rm", "-k", "-c", "-o", "out.zst", "in.bin"}, opts, err));
    assert(!opts.to_stdout && opts.output_path == "out.zst" && !opts.remove_src);

    // Help & version variants (flags after -V/-h/-H/--help/--version are parsed normally)
    assert(parse_vec({"-h"}, opts, err));
    assert(opts.action == blz::cli::Action::help_short);
    assert(parse_vec({"-H"}, opts, err));
    assert(opts.action == blz::cli::Action::help_full);
    assert(parse_vec({"--help"}, opts, err));
    assert(opts.action == blz::cli::Action::help_full);
    assert(parse_vec({"-qV"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 0);
    assert(parse_vec({"-Vq"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 0);
    assert(parse_vec({"--version", "-q"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 0);
    assert(parse_vec({"--version", "--quiet"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 0);
    assert(parse_vec({"-vV"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 2);
    assert(parse_vec({"-Vv"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 2);
    assert(parse_vec({"--version", "-v"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 2);
    assert(parse_vec({"--version", "--verbose"}, opts, err));
    assert(opts.action == blz::cli::Action::version && opts.verbosity == 2);
    assert(parse_vec({"-h", "-H"}, opts, err));
    assert(opts.action == blz::cli::Action::help_full);
    assert(parse_vec({"-V", "-h"}, opts, err));
    assert(opts.action == blz::cli::Action::help_short);
    assert(parse_vec({"-3", "-h"}, opts, err));
    assert(opts.action == blz::cli::Action::help_short);
    assert(!parse_vec({"-V", "--bogus"}, opts, err));
    assert(!parse_vec({"--version", "--bogus"}, opts, err));
    assert(!parse_vec({"-h", "--bogus"}, opts, err));
    assert(!parse_vec({"-H", "--bogus"}, opts, err));
    assert(!parse_vec({"--help", "--bogus"}, opts, err));
    assert(!parse_vec({"-Vx"}, opts, err));
    assert(!parse_vec({"-hx"}, opts, err));
    assert(!parse_vec({"-V", "-o"}, opts, err));

    // --deflate, --format=, --zstd=, --blz=
    assert(parse_vec({"--deflate", "--blz=d=32KiB,h=256k,w=16,mml=5,m=128,b=65536,M=64,K=5", "f"},
                     opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE);
    bulatlz::Params p{};
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.dict_size == 32768u);
    assert(p.chain_len == 16u);
    assert(p.hash_bits == 11u);
    assert(p.min_match_len == 5u);
    assert(p.max_match_len == 128u);
    assert(p.block_size == 65536u);
    assert(p.fast_match_len == 64u);
    assert(p.parser_k == 5u);

    // Order independence of hlog vs slog/w (and explicit minMatch=3/4/5 for Zstd)
    assert(parse_vec({"--zstd=hlog=22,slog=4,wlog=21,n=4,x=64,k=4"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 10000000u, true, p, err));
    assert(p.dict_size == (2u << 20));
    assert(p.chain_len == 16u);
    assert(p.hash_bits == 18u);
    assert(p.min_match_len == 4u);
    assert(p.fast_match_len == 64u);
    assert(p.parser_k == 4u);

    assert(parse_vec({"--zstd=mml=3"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.min_match_len == 3u);
    assert(parse_vec({"--zstd=n=5,parserK=2"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.min_match_len == 5u && p.parser_k == 2u);
    assert(parse_vec({"--deflate", "--blz=k=2"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.parser_k == 2u);

    // Direct hashBits (hb) and power-of-2 suffix (^)
    assert(parse_vec({"--zstd=wlog=24,hb=15,w=8,b=64KiB"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.dict_size == (16u << 20));
    assert(p.chain_len == 8u);
    assert(p.hash_bits == 15u);
    assert(p.block_size == 65536u);

    assert(parse_vec({"--zstd=d=20^,h=22^,w=8"}, opts, err));
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.dict_size == (1u << 20));
    assert(blz::cli::hash_table_bytes(p.hash_bits, p.chain_len) == (4ULL << 20));

    // Zstd Pass 3 ht3 / ht3Log / ht3Bits overrides (8 B/slot, case-insensitive, rounding, last wins, mml=5 allowed)
    {
        struct Ht3OptCase { std::vector<std::string> args; uint32_t exp_bits; uint32_t exp_mml; };
        const std::vector<Ht3OptCase> cases = {
            {{"--zstd=ht3=1"}, 1u, 3u},
            {{"--zstd=ht3=16b"}, 1u, 3u},
            {{"--zstd=ht3=23b"}, 1u, 3u},
            {{"--zstd=ht3=24b"}, 2u, 3u},
            {{"--zstd=ht3=8199"}, 10u, 3u},
            {{"--zstd=ht3=8200"}, 11u, 3u},
            {{"--zstd=ht3=131072"}, 14u, 3u},
            {{"--zstd=ht3=128k"}, 14u, 3u},
            {{"--zstd=ht3=200k"}, 15u, 3u},
            {{"--zstd=HT3=256KiB"}, 15u, 3u},
            {{"--zstd=ht3=17^"}, 14u, 3u},
            {{"--zstd=ht3=64m"}, 23u, 3u},
            {{"--zstd=ht3=128m"}, 24u, 3u},
            {{"--zstd=ht3Log=1"}, 1u, 3u},
            {{"--zstd=HT3LOG=18"}, 18u, 3u},
            {{"--zstd=ht3Bits=24"}, 24u, 3u},
            {{"--zstd=ht3bits=10"}, 10u, 3u},
            {{"--blz=ht3=512k"}, 16u, 3u},
            {{"--zstd=ht3=128k,ht3Log=18"}, 18u, 3u},
            {{"--zstd=ht3Log=18,ht3=32k"}, 12u, 3u},
            {{"--zstd=ht3=256k", "--blz=ht3Bits=12"}, 12u, 3u},
            {{"--zstd=mml=5,ht3=256k"}, 15u, 5u},
            {{"--deflate", "--blz=mml=3"}, 10u, 3u},
            {{"--deflate", "--blz=ht3=64k"}, 13u, 3u},
            {{"--zstd=ht3=64k", "--deflate"}, 13u, 3u},
            {{"--deflate", "--zstd=ht3Log=14"}, 14u, 3u},
            {{"--zstd=ht3Bits=14", "--format=deflate"}, 14u, 3u},
            {{"--deflate", "-b8", "--blz=ht3=256k"}, 15u, 3u},
            {{"--deflate", "--blz=mml=4"}, 10u, 4u},
            {{"--deflate", "--blz=mml=5,ht3=256k"}, 15u, 5u},
        };
        for (const Ht3OptCase& c : cases) {
            assert(parse_vec(c.args, opts, err));
            assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100u, true, p, err));
            assert(p.ht3_bits == c.exp_bits && p.min_match_len == c.exp_mml);
        }
    }

    // --ultra, -C / --check, and --no-check (last flag wins)
    assert(parse_vec({"--ultra", "--no-check", "-12", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.level == 12);
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::disabled);
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.content_checksum == 0u);

    assert(parse_vec({"-C", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::enabled);
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.content_checksum == 1u);

    assert(parse_vec({"-fC", "f"}, opts, err));
    assert(opts.force && opts.overrides.checksum == blz::cli::ChecksumMode::enabled);
    assert(parse_vec({"--check", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::enabled);
    assert(parse_vec({"-b8", "-C", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.overrides.checksum == blz::cli::ChecksumMode::enabled);

    assert(parse_vec({"--no-check", "-C", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::enabled);
    assert(parse_vec({"--no-check", "--check", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::enabled);
    assert(parse_vec({"-C", "--no-check", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::disabled);
    assert(parse_vec({"--check", "--no-check", "f"}, opts, err));
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::disabled);

    assert(parse_vec({"--no-check", "-b8", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.level == 8);
    assert(opts.overrides.checksum == blz::cli::ChecksumMode::disabled);
    assert(parse_vec({"--no-check", "--deflate", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE);
    assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    assert(p.content_checksum == 0u);
    assert(parse_vec({"--deflate", "-C", "--no-check", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.overrides.checksum == blz::cli::ChecksumMode::disabled);
    assert(parse_vec({"--no-check", "--show-default-cparams"}, opts, err));
    assert(opts.action == blz::cli::Action::show_cparams);
    assert(parse_vec({"-T1", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.threads == 1u);
    assert(parse_vec({"--single-thread", "f"}, opts, err));
    assert(parse_vec({"--threads=1", "f"}, opts, err));
    assert(parse_vec({"--threads", "1", "f"}, opts, err));
    assert(parse_vec({"--priority=rt", "f"}, opts, err));
    assert(opts.realtime_priority);

    // -B / --split accepted for both Zstd and DEFLATE in compress, --show-default-cparams, and -b
    assert(parse_vec({"-B64k", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--split=64k", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--split", "4m", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.has_split && opts.split_size == (4ULL << 20));
    assert(parse_vec({"--show-default-cparams", "-B64k"}, opts, err));
    assert(opts.action == blz::cli::Action::show_cparams && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--deflate", "-B0", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.has_split && opts.split_size == 0u);
    assert(parse_vec({"--deflate", "--split=0", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.has_split && opts.split_size == 0u);
    assert(parse_vec({"--deflate", "-B64k", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.action == blz::cli::Action::compress
           && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"-B64k", "--deflate", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--deflate", "--split=64k", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--format=deflate", "-B1m", "f"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.has_split && opts.split_size == (1ULL << 20));
    assert(parse_vec({"--deflate", "--show-default-cparams", "-B64k"}, opts, err));
    assert(opts.codec == BULATLZ_CODEC_DEFLATE && opts.action == blz::cli::Action::show_cparams
           && opts.has_split && opts.split_size == 65536u);
    assert(parse_vec({"--deflate", "-b8", "-B64k", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.split_size == 65536u);

    // Unsupported option diagnostics use bulatlz::version_string() (no hardcoded version)
    {
        const std::string ver_label = std::string("blz v") + bulatlz::version_string();
        const std::vector<std::vector<std::string>> ver_diag_cases = {
            {"--long", "f"}, {"--fast", "f"}, {"-d", "f.zst"},
            {"--decompress", "f.zst"}, {"-t", "f.zst"}, {"-l", "f.zst"},
        };
        for (const auto& args : ver_diag_cases) {
            assert(!parse_vec(args, opts, err));
            assert(err.find(ver_label) != std::string::npos);
        }
    }

    // Error cases in parse_args
    const std::vector<std::vector<std::string>> bad_parse_cases = {
        {"-3", "f"}, {"-7", "f"}, {"-16", "f"}, {"-19", "f"},
        {"-d", "f.zst"}, {"--decompress", "f.zst"}, {"-t", "f.zst"}, {"-l", "f.zst"},
        {"--fast", "f"},
        {"--priority=high", "f"}, {"-e15", "f"}, {"-i2", "f"},
        {"-S", "f"}, {"-B16", "f"}, {"--split=15", "f"}, {"-B"},
        {"--long", "f"}, {"--long=27", "f"},
        {"--format=gzip", "f"}, {"--zstd="}, {"--zstd=w=8,"}, {"--zstd=w=12"},
        {"--zstd=slog=6"}, {"--zstd=mml=2"}, {"--zstd=mml=6"}, {"--zstd=M=48"}, {"--zstd=k=1"}, {"--zstd=k=6"}, {"--zstd=parserK=0"},
        {"--zstd=unknown=1"}, {"--zstd=d=0b"}, {"--zstd=d=4x"}, {"-o"},
        {"--zstd=ht3=0"}, {"--zstd=ht3=0b"}, {"--zstd=ht3=0k"}, {"--zstd=ht3=4x"}, {"--zstd=ht3="},
        {"--zstd=ht3Log=0"}, {"--zstd=ht3Log=25"}, {"--zstd=ht3Bits=0"}, {"--zstd=ht3Bits=25"},
        {"--zstd=ht3Bits=abc"},
        {"-", "-"}, {"-", "-", "-o", "out.zst"}, {"a.bin", "-", "b.bin", "-"},
        {"-b", "-", "-"}, {"--show-default-cparams", "-", "-"},
    };
    for (const auto& args : bad_parse_cases) {
        assert(!parse_vec(args, opts, err));
    }

    const std::vector<std::vector<std::string>> bad_deflate_checksum_cases = {
        {"--deflate", "-C", "f"}, {"-C", "--deflate", "f"},
        {"--deflate", "--check", "f"}, {"--format=deflate", "-fC", "f"},
        {"--deflate", "-b8", "-C", "f"},
    };
    for (const auto& args : bad_deflate_checksum_cases) {
        assert(!parse_vec(args, opts, err));
        assert(err.find("checksum") != std::string::npos);
    }

    // Single '-' (stdin) stays accepted
    assert(parse_vec({"-", "-o", "out.zst"}, opts, err));
    assert(parse_vec({"a.bin", "-", "-o", "out.zst"}, opts, err));
    assert(parse_vec({"-b", "-"}, opts, err));

    // Error cases in resolve_params
    const std::vector<std::vector<std::string>> bad_resolve_cases = {
        {"--deflate", "--zstd=d=64k"},
        {"--zstd=b=256k"},
        {"--zstd=w=32,hlog=5"}, {"--zstd=w=32,hb=28"},
        {"--zstd=m=48,M=64"}, {"--zstd=h=64g"},
        {"--zstd=ht3=129m"}, {"--zstd=ht3=134217729"}, {"--zstd=ht3=1g"}, {"--zstd=ht3=28^"},
        {"--deflate", "--blz=ht3=129m"}, {"--deflate", "--blz=ht3=28^"},
    };
    for (const auto& args : bad_resolve_cases) {
        assert(parse_vec(args, opts, err));
        assert(!blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, 100000u, true, p, err));
    }
}

void test_bench_parsing_and_plan() {
    blz::cli::Options opts;
    std::string       err;

    assert(parse_vec({"-b", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark);
    assert(!opts.has_level && !opts.has_bench_end);
    assert(opts.bench_seconds == 3u);

    assert(parse_vec({"-b1", "-e22", "-i0", "--priority=rt", "-T1", "--ultra", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark);
    assert(opts.has_level && opts.level == 1);
    assert(opts.has_bench_end && opts.bench_end_level == 22);
    assert(opts.has_bench_seconds && opts.bench_seconds == 0u);
    assert(opts.realtime_priority);

    assert(parse_vec({"-b8e15i2", "-B64k", "-S", "f1", "f2"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark);
    assert(opts.level == 8 && opts.bench_end_level == 15 && opts.bench_seconds == 2u);
    assert(opts.has_split && opts.split_size == 65536u && opts.separate_files);

    assert(parse_vec({"-1", "-b", "-e", "19", "--split", "1m", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark);
    assert(opts.level == 1 && opts.bench_end_level == 19 && opts.split_size == (1ULL << 20));

    assert(parse_vec({"-b", "-10", "--split=0", "f"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.level == 10 && opts.split_size == 0u);

    const std::vector<std::vector<std::string>> bad_bench_cases = {
        {"-b0", "f"}, {"-b23", "f"}, {"-b8", "-e0", "f"}, {"-b8", "-e23", "f"},
        {"-b15", "-e10", "f"}, {"-b", "-o", "out.zst", "f"}, {"-b", "-c", "f"},
        {"-b", "--rm", "f"}, {"-b", "--show-default-cparams", "f"},
        {"-b", "-B16", "f"}, {"-b", "--split=15", "f"},
        {"-b", "-i", "abc", "f"}, {"-b", "-e", "f"},
    };
    for (const auto& args : bad_bench_cases) {
        assert(!parse_vec(args, opts, err));
    }

    auto extract_levels = [](const blz::cli::BenchLevelPlan& plan) {
        std::vector<int> out;
        for (const auto& e : plan.entries) {
            out.push_back(e.level);
        }
        return out;
    };
    auto extract_dups = [](const blz::cli::BenchLevelPlan& plan) {
        std::vector<int> out;
        for (const auto& d : plan.skipped_duplicates) {
            out.push_back(d.level);
        }
        return out;
    };

    blz::cli::BenchLevelPlan plan;

    assert(parse_vec({"-b1", "-e22"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(plan.skipped_out_of_range);
    assert((extract_levels(plan) == std::vector<int>{8, 9, 10, 11, 12, 14, 15}));
    assert((extract_dups(plan) == std::vector<int>{13}));

    assert(blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));
    assert((extract_levels(plan) == std::vector<int>{8, 10, 11, 12, 14, 15}));
    assert((extract_dups(plan) == std::vector<int>{9, 13}));

    assert(parse_vec({"-b13", "-e15"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(!plan.skipped_out_of_range);
    assert((extract_levels(plan) == std::vector<int>{13, 14, 15}));
    assert(plan.skipped_duplicates.empty());

    assert(parse_vec({"-b"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(!plan.skipped_out_of_range);
    assert((extract_levels(plan) == std::vector<int>{15}));
    assert(plan.entries.size() == 1u && plan.entries[0].chunk_params[0].content_checksum == 0u);

    assert(parse_vec({"-b", "-C"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(plan.entries.size() == 1u && plan.entries[0].chunk_params[0].content_checksum == 1u);

    assert(parse_vec({"-b", "--no-check"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(plan.entries.size() == 1u && plan.entries[0].chunk_params[0].content_checksum == 0u);

    assert(parse_vec({"-b", "-e15"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert(!plan.skipped_out_of_range);
    assert((extract_levels(plan) == std::vector<int>{8, 9, 10, 11, 12, 14, 15}));

    assert(parse_vec({"-b8", "-e15", "--zstd=d=4m,h=16m,w=16"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000000u}, plan, err));
    assert((extract_levels(plan) == std::vector<int>{8}));
    assert((extract_dups(plan) == std::vector<int>{9, 10, 11, 12, 13, 14, 15}));

    assert(parse_vec({"-b8", "-e15", "--zstd=d=4m,h=16m,w=16,ht3=256k"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100u}, plan, err));
    assert((extract_levels(plan) == std::vector<int>{8}));
    assert(plan.entries[0].chunk_params[0].ht3_bits == 15u);

    assert(parse_vec({"--deflate", "-b1", "-e22"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));
    assert(plan.skipped_out_of_range);
    assert((extract_levels(plan) == std::vector<int>{8, 10, 11, 13, 14}));
    assert((extract_dups(plan) == std::vector<int>{9, 12, 15}));

    assert(parse_vec({"--deflate", "-b15"}, opts, err));
    assert(blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));
    assert((extract_levels(plan) == std::vector<int>{15}));
    assert(plan.skipped_duplicates.empty());

    assert(parse_vec({"-b3"}, opts, err));
    assert(!blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));

    assert(parse_vec({"-b1", "-e7"}, opts, err));
    assert(!blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));

    assert(parse_vec({"-b16", "-e22"}, opts, err));
    assert(!blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));

    assert(parse_vec({"-b", "-e7"}, opts, err));
    assert(!blz::cli::build_bench_level_plan(opts, {100000u}, plan, err));
}

void test_utf8_display_formatting() {
    assert(blz::cli::utf8_display_width("bench_sample.txt") == 16u);
    assert(blz::cli::utf8_tail_padded("bench_sample.txt", 17u) == "bench_sample.txt ");
    assert(blz::cli::utf8_tail_padded("very_long_ascii_filename.txt", 17u) == "scii_filename.txt");

    const std::string out_utf8 = "\xD0\xB2\xD1\x8B\xD1\x85\xD0\xBE\xD0\xB4_\xE5\x87\xBA\xE5\x8A\x9B.zst";
    assert(blz::cli::utf8_display_width(out_utf8) == 14u);
    assert(blz::cli::utf8_tail_padded(out_utf8, 17u) == out_utf8 + "   ");

    const std::string long_cyr =
        "\xD0\xB0\xD0\xB1\xD0\xB2\xD0\xB3\xD0\xB4\xD0\xB5\xD1\x91\xD0\xB6\xD0\xB7"
        "\xD0\xB8\xD0\xB9\xD0\xBA\xD0\xBB\xD0\xBC\xD0\xBD\xD0\xBE\xD0\xBF\xD1\x80.txt";
    const std::string cyr_field = blz::cli::utf8_tail_padded(long_cyr, 17u);
    assert(is_valid_utf8(cyr_field));
    assert(blz::cli::utf8_display_width(cyr_field) == 17u);

    const std::string non_bmp   = "e\xCC\x81_\xF0\xA0\xAE\xB7_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E_12345.txt";
    const std::string bmp_field = blz::cli::utf8_tail_padded(non_bmp, 17u);
    assert(is_valid_utf8(bmp_field));
    assert(blz::cli::utf8_display_width(bmp_field) == 17u);
    assert(static_cast<uint8_t>(bmp_field[0]) != 0xCCu);
}

void test_io_helpers() {
    TempDirGuard    tmp("bulatlz-test-io-");
    const fs::path& tmp_dir = tmp.dir;

    std::vector<uint8_t> buf;
    size_t               sz = 0u;
    std::string          err;
    assert(!blz::cli::read_file("", buf, sz, err));
    std::FILE* fp = nullptr;
    assert(!blz::cli::open_output_file("", true, fp, err));
    assert(fp == nullptr);
    assert(!blz::cli::paths_refer_to_same_file("", ""));

    const fs::path a_p = tmp_dir / "file_a.bin";
    const fs::path b_p = tmp_dir / "file_b.bin";
    write_bytes(a_p, {1u, 2u, 3u, 4u});
    assert(blz::cli::paths_refer_to_same_file(a_p.string(), a_p.string()));
    assert(!blz::cli::paths_refer_to_same_file(a_p.string(), b_p.string()));

    // Case-insensitive suffix detection (ignores dotfiles with empty stem)
    assert(blz::cli::has_file_extension_icase("foo.zst", ".zst"));
    assert(blz::cli::has_file_extension_icase("FOO.ZST", ".zst"));
    assert(blz::cli::has_file_extension_icase("dir/sub/foo.bin.zst", ".zst"));
    assert(blz::cli::has_file_extension_icase("dir\\foo.DEFLATE", ".deflate"));
    assert(!blz::cli::has_file_extension_icase(".zst", ".zst"));
    assert(!blz::cli::has_file_extension_icase("dir/.zst", ".zst"));
    assert(!blz::cli::has_file_extension_icase("dir\\.zst", ".zst"));
    assert(!blz::cli::has_file_extension_icase("foo.zst.bak", ".zst"));
    assert(!blz::cli::has_file_extension_icase("foo.txt", ".zst"));
    assert(!blz::cli::has_file_extension_icase("", ".zst"));

    // Early input-size limit, effective_input_limit, and RawBuffer
    {
        const fs::path lim_p = tmp_dir / "limit_100b.bin";
        write_bytes(lim_p, std::vector<uint8_t>(100u, static_cast<uint8_t>('Z')));
        std::vector<uint8_t> lim_buf;
        size_t               lim_sz = 999u;
        std::string          lim_err;
        assert(!blz::cli::read_file(
            lim_p.string(), lim_buf, lim_sz, lim_err,
            64u, "2 GiB one-shot limit for minMatch=4"));
        assert(lim_buf.empty());
        assert(lim_sz == 0u);
        assert(lim_err.find("2 GiB") != std::string::npos);

        assert(blz::cli::read_file(
            lim_p.string(), lim_buf, lim_sz, lim_err,
            100u, "2 GiB one-shot limit for minMatch=4"));
        assert(lim_sz == 100u && lim_buf.size() == 100u);

        const uint64_t def_lim = blz::cli::effective_input_limit(0u);
        const uint64_t unl_lim = blz::cli::effective_input_limit(blz::cli::kUnlimitedInput);
        assert(def_lim == static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 1u);
        assert(unl_lim == static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
        if (sizeof(size_t) >= 8u) {
            assert(unl_lim > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
        }

        blz::cli::RawBuffer raw;
        assert(raw.empty() && raw.size() == 0u);
        raw.resize_uninit(16u);
        for (size_t i = 0u; i < 16u; ++i) {
            raw[i] = static_cast<uint8_t>(0xA0u + i);
        }
        raw.resize_uninit(size_t{512} << 10);
        for (size_t i = 0u; i < 16u; ++i) {
            assert(raw[i] == static_cast<uint8_t>(0xA0u + i));
        }
        blz::cli::RawBuffer moved(std::move(raw));
        assert(raw.empty() && raw.data() == nullptr);
        assert(moved.size() == (size_t{512} << 10));
        assert(moved[0] == 0xA0u && moved[15] == 0xAFu);

        size_t                 raw_sz = 0u;
        blz::cli::FileMetadata raw_meta;
        assert(blz::cli::read_file(
            lim_p.string(), moved, raw_sz, lim_err,
            blz::cli::kUnlimitedInput, "addressable memory limit", &raw_meta));
        assert(raw_sz == 100u && moved.size() == 100u);
        assert(moved[0] == static_cast<uint8_t>('Z') && moved[99] == static_cast<uint8_t>('Z'));
        assert(raw_meta.valid);
        moved.reset();
        assert(moved.empty() && moved.capacity() == 0u);
    }

    // Atomic exclusive creation (force=false) rejects existing files (and dangling symlinks on POSIX)
    {
        const fs::path excl_p = tmp_dir / "atomic_excl.zst";
        std::FILE*     efp    = nullptr;
        std::string    eerr;
        bool           ereg   = false;
        assert(blz::cli::open_output_file(excl_p.string(), false, efp, eerr, false, &ereg));
        assert(efp != nullptr && ereg);
        assert(blz::cli::close_output_file(efp, excl_p.string(), eerr));

        assert(!blz::cli::open_output_file(excl_p.string(), false, efp, eerr));
        assert(efp == nullptr);
        assert(eerr.find("already exists") != std::string::npos);

        assert(blz::cli::open_output_file(excl_p.string(), true, efp, eerr));
        assert(efp != nullptr);
        assert(blz::cli::close_output_file(efp, excl_p.string(), eerr));

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        const fs::path dangle_target = tmp_dir / "dangling_target_must_not_exist.zst";
        const fs::path dangle_link   = tmp_dir / "dangling_out.zst";
        if (::symlink(dangle_target.c_str(), dangle_link.c_str()) == 0) {
            assert(!blz::cli::open_output_file(dangle_link.string(), false, efp, eerr));
            assert(efp == nullptr);
            assert(eerr.find("already exists") != std::string::npos);
            assert(!fs::exists(dangle_target));
        }
#endif
    }

    // finalize_output_file removes incomplete file on write error and preserves on success
    {
        const fs::path fail_out = tmp_dir / "partial_write_fail.zst";
        std::FILE*     wfp      = nullptr;
        std::string    werr;
        assert(blz::cli::open_output_file(fail_out.string(), true, wfp, werr));
        assert(wfp != nullptr);
        const uint8_t partial[4] = {1u, 2u, 3u, 4u};
        assert(blz::cli::write_all(wfp, partial, sizeof(partial), werr, fail_out.string().c_str()));
        std::string fin_err;
        assert(!blz::cli::finalize_output_file(wfp, fail_out.string(), false, "simulated write failure", fin_err));
        assert(wfp == nullptr);
        assert(fin_err == "simulated write failure");
        assert(!fs::exists(fail_out));

        const fs::path ok_out = tmp_dir / "complete_write_ok.zst";
        assert(blz::cli::open_output_file(ok_out.string(), true, wfp, werr));
        assert(blz::cli::write_all(wfp, partial, sizeof(partial), werr, ok_out.string().c_str()));
        assert(blz::cli::finalize_output_file(wfp, ok_out.string(), true, "", fin_err));
        assert(wfp == nullptr);
        assert(fs::exists(ok_out));
        assert(read_bytes(ok_out).size() == 4u);

        // remove_file_status distinguishes removed, skipped_non_regular (dir/null), and OS failure
        std::string rm_err;
        assert(blz::cli::remove_file_status(ok_out.string(), false, &rm_err)
               == blz::cli::RemoveStatus::removed);
        assert(!fs::exists(ok_out));
        assert(blz::cli::remove_file_status(ok_out.string(), false, &rm_err)
               == blz::cli::RemoveStatus::failed && !rm_err.empty());
        assert(blz::cli::remove_file_status(tmp_dir.string(), true, &rm_err)
               == blz::cli::RemoveStatus::skipped_non_regular);

        // Per-file finalize detects pending interrupt even when close succeeds, removing regular output
        const fs::path                       intr_out = tmp_dir / "per_file_intr.zst";
        blz::cli::detail::PerFileOutputGuard guard;
        guard.path  = intr_out.string();
        guard.force = true;
        assert(blz::cli::detail::write_per_file_cb(&guard, partial, sizeof(partial), werr));
        assert(guard.opened && guard.is_regular && fs::exists(intr_out));
        blz::cli::set_interrupt_for_test(SIGINT);
        bool fin_interrupted = false;
        assert(!blz::cli::detail::finish_per_file_output(guard, nullptr, fin_err, fin_interrupted));
        assert(fin_interrupted && fin_err == "interrupted");
        assert(!guard.opened && guard.fp == nullptr && !fs::exists(intr_out));
        assert(blz::cli::consume_interrupt_signal() == SIGINT);
    }

    // Platform null sink detection and opening without force
    {
#ifdef _WIN32
        assert(blz::cli::is_null_device_path("NUL"));
        assert(blz::cli::is_null_device_path("nul"));
        assert(blz::cli::is_null_device_path("Nul"));
        assert(blz::cli::is_null_device_path("\\\\.\\NUL"));
        assert(blz::cli::is_null_device_path("//./nul"));
        assert(!blz::cli::is_null_device_path("null"));
        assert(!blz::cli::is_null_device_path("NUL.zst"));
        assert(!blz::cli::is_null_device_path("/dev/null"));
        assert(!blz::cli::is_null_device_path(""));
        assert(!blz::cli::remove_file("NUL"));
        assert(blz::cli::remove_file_status("NUL", true) == blz::cli::RemoveStatus::skipped_non_regular);
        assert(blz::cli::read_file("NUL", buf, sz, err));
        assert(sz == 0u && buf.empty());

        std::FILE*  nfp  = nullptr;
        std::string nerr;
        bool        nreg = true;
        assert(blz::cli::open_output_file("NUL", false, nfp, nerr, false, &nreg));
        assert(nfp != nullptr && !nreg);
        assert(blz::cli::close_output_file(nfp, "NUL", nerr));
        nreg = true;
        assert(blz::cli::open_output_file("nul", false, nfp, nerr, false, &nreg));
        assert(nfp != nullptr && !nreg);
        assert(blz::cli::close_output_file(nfp, "nul", nerr));

        // Windows NTFS symlink & reparse-point safety
        {
            // Name-surrogate classification: symlink & junction are links; OneDrive cloud & dedup are not
            assert(blz::cli::is_name_surrogate_reparse_point(FILE_ATTRIBUTE_REPARSE_POINT, 0xA000000Cu)); // IO_REPARSE_TAG_SYMLINK
            assert(blz::cli::is_name_surrogate_reparse_point(FILE_ATTRIBUTE_REPARSE_POINT, 0xA0000003u)); // IO_REPARSE_TAG_MOUNT_POINT
            assert(!blz::cli::is_name_surrogate_reparse_point(FILE_ATTRIBUTE_REPARSE_POINT, 0x9000001Au)); // IO_REPARSE_TAG_CLOUD
            assert(!blz::cli::is_name_surrogate_reparse_point(FILE_ATTRIBUTE_REPARSE_POINT, 0x80000013u)); // IO_REPARSE_TAG_DEDUP
            assert(!blz::cli::is_name_surrogate_reparse_point(FILE_ATTRIBUTE_ARCHIVE, 0xA000000Cu));

            // Real NTFS directory junction (works without Admin or Developer Mode)
            const fs::path junc_tgt    = tmp_dir / "win_junc_target";
            const fs::path junc_marker = junc_tgt / "keep.txt";
            const fs::path junc_lnk    = tmp_dir / "win_junc_link";
            fs::create_directories(junc_tgt);
            write_bytes(junc_marker, {'K', 'E', 'E', 'P'});
            const std::wstring mk_cmd = L"cmd.exe /c mklink /J \"" + junc_lnk.wstring()
                                      + L"\" \"" + junc_tgt.wstring() + L"\" >NUL 2>&1";
            if (_wsystem(mk_cmd.c_str()) == 0) {
                assert(blz::cli::path_exists(junc_lnk.string()));
                assert(blz::cli::path_entry_exists(junc_lnk.string()));
                assert(blz::cli::path_is_directory(junc_lnk.string()));
                assert(blz::cli::path_is_symlink(junc_lnk.string()));
                assert(blz::cli::path_is_symlink(junc_lnk.string() + "\\"));
                assert(blz::cli::path_is_nonstream_symlink(junc_lnk.string()));
                assert(!blz::cli::path_is_symlink(junc_tgt.string()));

                // Output junction -> directory is refused both without and with -f (zstd-compatible)
                std::FILE*  dfp = nullptr;
                std::string derr;
                assert(!blz::cli::open_output_file(junc_lnk.string(), false, dfp, derr));
                assert(dfp == nullptr && derr.find("is a directory") != std::string::npos);
                assert(!blz::cli::open_output_file(junc_lnk.string(), true, dfp, derr));
                assert(dfp == nullptr && derr.find("is a directory") != std::string::npos);
                assert(blz::cli::path_is_symlink(junc_lnk.string()) && fs::exists(junc_marker));

                // Removing target turns junction dangling: path_entry_exists == true, path_exists == false
                fs::remove(junc_marker);
                fs::remove(junc_tgt);
                assert(blz::cli::path_entry_exists(junc_lnk.string()));
                assert(!blz::cli::path_exists(junc_lnk.string()));

                assert(RemoveDirectoryW(junc_lnk.c_str()) != 0);
            }

            // File symlinks (runs when Developer Mode or Admin privileges allow symlinks)
            const fs::path             victim    = tmp_dir / "win_sym_victim.txt";
            const fs::path             live_link = tmp_dir / "win_sym_live_out.zst";
            const fs::path             dead_tgt  = tmp_dir / "win_sym_missing_target.txt";
            const fs::path             dead_link = tmp_dir / "win_sym_dangling_out.zst";
            const std::vector<uint8_t> victim_bytes{'S', 'A', 'F', 'E'};
            write_bytes(victim, victim_bytes);
            const DWORD sym_flags = 0x2u; // SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE
            if (CreateSymbolicLinkW(live_link.c_str(), victim.c_str(), sym_flags) != 0) {
                assert(CreateSymbolicLinkW(dead_link.c_str(), dead_tgt.c_str(), sym_flags) != 0);
                assert(blz::cli::path_exists(live_link.string()));
                assert(!blz::cli::path_exists(dead_link.string()));
                assert(blz::cli::path_entry_exists(live_link.string()));
                assert(blz::cli::path_entry_exists(dead_link.string()));
                assert(blz::cli::path_is_symlink(live_link.string()));
                assert(blz::cli::path_is_symlink(dead_link.string()));
                assert(blz::cli::path_is_nonstream_symlink(live_link.string()));
                assert(blz::cli::path_is_nonstream_symlink(dead_link.string()));
                assert(!blz::cli::path_is_symlink(victim.string()));

                std::FILE*  sfp = nullptr;
                std::string serr;
                assert(!blz::cli::open_output_file(live_link.string(), false, sfp, serr));
                assert(serr.find("already exists") != std::string::npos);
                assert(!blz::cli::open_output_file(dead_link.string(), false, sfp, serr));
                assert(serr.find("already exists") != std::string::npos);
                assert(!fs::exists(dead_tgt));

                assert(blz::cli::remove_file_status(live_link.string(), false)
                       == blz::cli::RemoveStatus::failed);
                assert(blz::cli::path_is_symlink(live_link.string()));

                const uint8_t replacement[3] = {'N', 'E', 'W'};
                assert(blz::cli::open_output_file(live_link.string(), true, sfp, serr));
                assert(blz::cli::write_all(sfp, replacement, sizeof(replacement), serr, live_link.string().c_str()));
                assert(blz::cli::close_output_file(sfp, live_link.string(), serr));
                assert(!blz::cli::path_is_symlink(live_link.string()));
                assert(read_bytes(victim) == victim_bytes);
                assert(read_bytes(live_link).size() == 3u);

                assert(blz::cli::open_output_file(dead_link.string(), true, sfp, serr));
                assert(blz::cli::write_all(sfp, replacement, sizeof(replacement), serr, dead_link.string().c_str()));
                assert(blz::cli::close_output_file(sfp, dead_link.string(), serr));
                assert(!blz::cli::path_is_symlink(dead_link.string()));
                assert(!fs::exists(dead_tgt));
                assert(read_bytes(dead_link).size() == 3u);

                const fs::path rm_link = tmp_dir / "win_sym_rm_only.txt";
                assert(CreateSymbolicLinkW(rm_link.c_str(), victim.c_str(), sym_flags) != 0);
                assert(blz::cli::remove_file(rm_link.string(), true));
                assert(!blz::cli::path_entry_exists(rm_link.string()));
                assert(read_bytes(victim) == victim_bytes);
            }
        }
#elif defined(__unix__) || defined(__APPLE__)
        assert(blz::cli::is_null_device_path("/dev/null"));
        assert(blz::cli::is_null_device_path("/dev/./null"));
        assert(!blz::cli::is_null_device_path("/dev/zero"));
        assert(!blz::cli::is_null_device_path("NUL"));
        assert(!blz::cli::is_null_device_path(""));
        assert(!blz::cli::remove_file("/dev/null"));
        assert(blz::cli::remove_file_status("/dev/null", true) == blz::cli::RemoveStatus::skipped_non_regular);

        std::FILE*  nfp  = nullptr;
        std::string nerr;
        bool        nreg = true;
        assert(blz::cli::open_output_file("/dev/null", false, nfp, nerr, false, &nreg));
        assert(nfp != nullptr && !nreg);
        assert(blz::cli::close_output_file(nfp, "/dev/null", nerr));
#endif
    }

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    uint64_t fsize = 99u;
    assert(!blz::cli::get_file_size("/dev/null", fsize));
    assert(blz::cli::read_file("/dev/null", buf, sz, err));
    assert(sz == 0u && buf.empty());

    const fs::path             fifo_p       = tmp_dir / "unit.fifo";
    const std::vector<uint8_t> fifo_payload = make_text_like(70000u, 1234u);
    if (::mkfifo(fifo_p.c_str(), 0600) == 0) {
        assert(!blz::cli::get_file_size(fifo_p.string(), fsize));
        assert(blz::cli::remove_file_status(fifo_p.string(), true) == blz::cli::RemoveStatus::skipped_non_regular);
        assert(fs::exists(fifo_p));
        {
            const int rfd = ::open(fifo_p.c_str(), O_RDONLY | O_NONBLOCK);
            assert(rfd >= 0);
            std::FILE*  ffp  = nullptr;
            std::string ferr;
            bool        freg = true;
            assert(blz::cli::open_output_file(fifo_p.string(), true, ffp, ferr, false, &freg));
            assert(ffp != nullptr && !freg);
            assert(blz::cli::close_output_file(ffp, fifo_p.string(), ferr));
            (void)::close(rfd);
        }

        const pid_t pid = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            const int wfd = ::open(fifo_p.c_str(), O_WRONLY);
            if (wfd >= 0) {
                size_t off = 0u;
                while (off < fifo_payload.size()) {
                    const ssize_t n = ::write(wfd, fifo_payload.data() + off, fifo_payload.size() - off);
                    if (n <= 0) {
                        break;
                    }
                    off += static_cast<size_t>(n);
                }
                ::close(wfd);
            }
            _exit(0);
        }

        assert(blz::cli::read_file(fifo_p.string(), buf, sz, err));
        int wstatus = 0;
        (void)::waitpid(pid, &wstatus, 0);
        assert(sz == fifo_payload.size());
        assert(buf.size() == fifo_payload.size());
        assert(std::memcmp(buf.data(), fifo_payload.data(), fifo_payload.size()) == 0);

        const pid_t pid2 = ::fork();
        assert(pid2 >= 0);
        if (pid2 == 0) {
            const int wfd = ::open(fifo_p.c_str(), O_WRONLY);
            if (wfd >= 0) {
                const uint8_t chunk[256] = {0};
                const ssize_t wrote      = ::write(wfd, chunk, sizeof(chunk));
                (void)wrote;
                ::close(wfd);
            }
            _exit(0);
        }
        std::vector<uint8_t> lim_fifo_buf;
        size_t               lim_fifo_sz = 0u;
        std::string          lim_fifo_err;
        assert(!blz::cli::read_file(
            fifo_p.string(), lim_fifo_buf, lim_fifo_sz, lim_fifo_err,
            64u, "2 GiB one-shot limit for minMatch=4"));
        (void)::waitpid(pid2, &wstatus, 0);
        assert(lim_fifo_err.find("2 GiB") != std::string::npos);

        // Symlink to FIFO is treated as a stream link (allowed like /dev/fd/N), not removed by --rm
        const fs::path fifo_link = tmp_dir / "unit_fifo.link";
        assert(::symlink(fifo_p.c_str(), fifo_link.c_str()) == 0);
        assert(blz::cli::path_entry_exists(fifo_link.string()));
        assert(blz::cli::path_is_symlink(fifo_link.string()));
        assert(!blz::cli::path_is_nonstream_symlink(fifo_link.string()));
        assert(blz::cli::remove_file_status(fifo_link.string(), true)
               == blz::cli::RemoveStatus::skipped_non_regular);
        assert(blz::cli::path_entry_exists(fifo_link.string()));
    }

    // POSIX symlink safety: dangling/live output symlinks and remove_file(allow_symlink)
    {
        const fs::path victim    = tmp_dir / "sym_victim.txt";
        const fs::path live_link = tmp_dir / "sym_live_out.zst";
        const fs::path dead_tgt  = tmp_dir / "sym_missing_target.txt";
        const fs::path dead_link = tmp_dir / "sym_dangling_out.zst";
        const std::vector<uint8_t> victim_bytes{'S', 'A', 'F', 'E'};
        write_bytes(victim, victim_bytes);
        assert(::symlink(victim.c_str(), live_link.c_str()) == 0);
        assert(::symlink(dead_tgt.c_str(), dead_link.c_str()) == 0);

        assert(blz::cli::path_entry_exists(live_link.string()));
        assert(blz::cli::path_entry_exists(dead_link.string()));
        assert(!blz::cli::path_exists(dead_link.string()));
        assert(blz::cli::path_is_symlink(live_link.string()));
        assert(blz::cli::path_is_symlink(dead_link.string()));
        assert(blz::cli::path_is_nonstream_symlink(live_link.string()));
        assert(blz::cli::path_is_nonstream_symlink(dead_link.string()));

        // Without force: both live and dangling output symlinks fail with already-exists
        std::FILE*  sfp = nullptr;
        std::string serr;
        assert(!blz::cli::open_output_file(live_link.string(), false, sfp, serr));
        assert(serr.find("already exists") != std::string::npos);
        assert(!blz::cli::open_output_file(dead_link.string(), false, sfp, serr));
        assert(serr.find("already exists") != std::string::npos);
        assert(!fs::exists(dead_tgt));

        // Cleanup remove_file(path, false) refuses symlinks; allow_symlink=true removes only the link
        assert(blz::cli::remove_file_status(live_link.string(), false) == blz::cli::RemoveStatus::failed);
        assert(blz::cli::path_is_symlink(live_link.string()));

        // Symlink pointing to a directory is refused as output both without and with -f (zstd-compatible)
        {
            const fs::path dir_tgt    = tmp_dir / "sym_dir_target";
            const fs::path dir_marker = dir_tgt / "keep.txt";
            const fs::path dir_lnk    = tmp_dir / "sym_dir_out.zst";
            fs::create_directories(dir_tgt);
            write_bytes(dir_marker, victim_bytes);
            assert(::symlink(dir_tgt.c_str(), dir_lnk.c_str()) == 0);
            assert(!blz::cli::open_output_file(dir_lnk.string(), false, sfp, serr));
            assert(sfp == nullptr && serr.find("is a directory") != std::string::npos);
            assert(!blz::cli::open_output_file(dir_lnk.string(), true, sfp, serr));
            assert(sfp == nullptr && serr.find("is a directory") != std::string::npos);
            assert(blz::cli::path_is_symlink(dir_lnk.string()) && read_bytes(dir_marker) == victim_bytes);
        }

        // With force: replaces the symlink with a regular file without modifying or creating target
        assert(blz::cli::open_output_file(live_link.string(), true, sfp, serr));
        const uint8_t replacement[3] = {'N', 'E', 'W'};
        assert(blz::cli::write_all(sfp, replacement, sizeof(replacement), serr, live_link.string().c_str()));
        assert(blz::cli::close_output_file(sfp, live_link.string(), serr));
        assert(!blz::cli::path_is_symlink(live_link.string()));
        assert(read_bytes(victim) == victim_bytes);
        assert(read_bytes(live_link).size() == 3u);

        assert(blz::cli::open_output_file(dead_link.string(), true, sfp, serr));
        assert(blz::cli::write_all(sfp, replacement, sizeof(replacement), serr, dead_link.string().c_str()));
        assert(blz::cli::close_output_file(sfp, dead_link.string(), serr));
        assert(!blz::cli::path_is_symlink(dead_link.string()));
        assert(!fs::exists(dead_tgt));
        assert(read_bytes(dead_link).size() == 3u);

        // Explicit allow_symlink=true removes symlink without touching its target
        const fs::path rm_link = tmp_dir / "sym_rm_only.txt";
        assert(::symlink(victim.c_str(), rm_link.c_str()) == 0);
        assert(blz::cli::remove_file(rm_link.string(), true));
        assert(!blz::cli::path_entry_exists(rm_link.string()));
        assert(read_bytes(victim) == victim_bytes);
    }
#endif
}

} // namespace

int main() {
    test_level_presets();
    test_small_file_downsizing();
    test_option_parsing();
    test_bench_parsing_and_plan();
    test_utf8_display_formatting();
    test_io_helpers();
    std::printf("test-blz-cli-unit: all tests passed!\n");
    return 0;
}
