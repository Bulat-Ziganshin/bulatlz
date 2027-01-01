// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <bulatlz.hpp>

#include "config.hpp"
#include "utils.hpp"

namespace lz::cli {

namespace detail {

inline std::string format_table_size(uint64_t bytes) {
    char buf[32];
    if (bytes >= (uint64_t{1} << 30) && (bytes & ((uint64_t{1} << 30) - 1u)) == 0) {
        std::snprintf(buf, sizeof(buf), "%llu GiB", static_cast<unsigned long long>(bytes >> 30));
    } else if (bytes >= (uint64_t{1} << 20) && (bytes & ((uint64_t{1} << 20) - 1u)) == 0) {
        std::snprintf(buf, sizeof(buf), "%llu MiB", static_cast<unsigned long long>(bytes >> 20));
    } else if (bytes >= (uint64_t{1} << 10) && (bytes & ((uint64_t{1} << 10) - 1u)) == 0) {
        std::snprintf(buf, sizeof(buf), "%llu KiB", static_cast<unsigned long long>(bytes >> 10));
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
    return std::string(buf);
}

inline void print_api_error(bulatlz::Status st, const bulatlz::Compressor& cctx) {
    const char* msg = cctx.error_message();
    if (msg != nullptr && msg[0] != '\0') {
        std::fprintf(stderr, "Error: %s (%s)\n", bulatlz::status_string(st), msg);
    } else {
        std::fprintf(stderr, "Error: %s\n", bulatlz::status_string(st));
    }
}

} // namespace detail

// Thin CLI runner over the public BulatLZ API for -pass1..-pass4.
inline bool run_asm_pipeline(const uint8_t* buf, size_t filesize, size_t src_overrun, const Options& opts) {
    const lz::engine::MatchFinderConfig& cfg = opts.layers[opts.num_layers - 1];
    const uint32_t pass          = opts.asm_pass;
    const bool     run_pass2     = (pass >= 2u);
    const bool     run_pass3     = (pass >= 3u);
    const bool     run_pass4     = (pass >= 4u);

    const bulatlz_codec codec = opts.zstd_codec ? BULATLZ_CODEC_ZSTD : BULATLZ_CODEC_DEFLATE;

    bulatlz::Params params = bulatlz::default_params(codec);
    params.pass            = static_cast<bulatlz::Pass>(pass);
    params.dict_size       = cfg.dictsize;
    params.hash_bits       = cfg.hash_bits;
    params.block_size      = opts.optblock_bytes;
    params.min_match_len   = cfg.min_match_len;
    params.max_match_len   = cfg.max_match_len;
    params.chain_len       = (cfg.max_chain_len == 0u) ? std::numeric_limits<uint32_t>::max() : cfg.max_chain_len;
    params.fast_match_len  = opts.pass2_fast_len;
    params.parser_k        = opts.opt_parser_k;
    if (opts.opt_parser_ht3_bytes > 0u) {
        const uint64_t div_entries = opts.opt_parser_ht3_bytes / 8u;
        const uint64_t raw_entries = (div_entries > 2u) ? div_entries : 2u;
        const uint64_t entries     = lz::engine::next_pow2(raw_entries);
        params.ht3_bits            = lz::engine::ctz64(entries);
    }

    const auto t_init0 = std::chrono::steady_clock::now();

    bulatlz::Compressor cctx;
    if (!cctx.valid()) {
        std::fprintf(stderr, "Error: failed to allocate compression context\n");
        return false;
    }

    bulatlz::Status st = cctx.prepare(params, filesize);
    if (st != BULATLZ_OK) {
        detail::print_api_error(st, cctx);
        return false;
    }

    std::vector<uint8_t> out_buf;
    if (run_pass4) {
        out_buf.resize(bulatlz::compress_bound(params, filesize));
    }

    const auto   t_init1 = std::chrono::steady_clock::now();
    const double init_s  = std::chrono::duration<double>(t_init1 - t_init0).count();

    bulatlz::CctxInfo info{};
    static_cast<void>(cctx.get_info(info));

    const uint32_t eff_k = (opts.opt_parser_k != 0u)
                               ? opts.opt_parser_k
                               : ((opts.zstd_codec && cfg.max_chain_len == 8u) ? 2u : 3u);
    const char* const cfg_prefix = opts.zstd_codec ? "Config (ASM, Zstd)" : "Config (ASM)";
    std::printf("File: %s (%s bytes)\n", opts.filename, format_u64(filesize).c_str());
    if (run_pass3) {
        std::printf("%s: mode=pass%u, W=%u, M=%u, K=%u, block=%s, p1_pref=%u, dictsize=%s, hash_bits=%u (table=%s, rows=%s), N=%u, max_len=%u, cap=%u",
                    cfg_prefix, pass, cfg.max_chain_len, opts.pass2_fast_len, eff_k,
                    format_u64(opts.optblock_bytes).c_str(), info.pass1_prefetch,
                    format_u64(cfg.dictsize).c_str(), info.hash_bits,
                    detail::format_table_size(info.hash_table_bytes).c_str(),
                    format_u64(info.hash_table_rows).c_str(),
                    cfg.min_match_len, cfg.max_match_len, info.batch_cand_cap);
        if (info.ht3_bits > 0u) {
            std::printf(", ht3_bits=%u (ht3=%s)",
                        info.ht3_bits,
                        detail::format_table_size(info.ht3_table_bytes).c_str());
        }
        std::printf("\n");
    } else if (run_pass2) {
        std::printf("%s: mode=pass2, W=%u, M=%u, p1_pref=%u, dictsize=%s, hash_bits=%u (table=%s, rows=%s), N=%u, max_len=%u, cap=%u\n",
                    cfg_prefix, cfg.max_chain_len, opts.pass2_fast_len, info.pass1_prefetch,
                    format_u64(cfg.dictsize).c_str(), info.hash_bits,
                    detail::format_table_size(info.hash_table_bytes).c_str(),
                    format_u64(info.hash_table_rows).c_str(),
                    cfg.min_match_len, cfg.max_match_len, info.batch_cand_cap);
    } else {
        std::printf("%s: mode=pass1, W=%u, p1_pref=%u, dictsize=%s, hash_bits=%u (table=%s, rows=%s), N=%u, max_len=%u, cap=%u\n",
                    cfg_prefix, cfg.max_chain_len, info.pass1_prefetch,
                    format_u64(cfg.dictsize).c_str(), info.hash_bits,
                    detail::format_table_size(info.hash_table_bytes).c_str(),
                    format_u64(info.hash_table_rows).c_str(),
                    cfg.min_match_len, cfg.max_match_len, info.batch_cand_cap);
    }
    std::printf("Init (alloc+zero):   %.3f s\n", init_s);
    std::fflush(stdout);

    bulatlz::Stats stats{};
    size_t         compressed_size = 0u;

    const auto t0 = std::chrono::steady_clock::now();
    st = cctx.compress(params, buf, filesize, src_overrun, out_buf.data(), out_buf.size(), compressed_size, &stats);
    const auto t1 = std::chrono::steady_clock::now();

    if (st != BULATLZ_OK) {
        detail::print_api_error(st, cctx);
        return false;
    }

    if (run_pass4 && opts.output_filename != nullptr) {
        std::ofstream ofs(opts.output_filename, std::ios::binary);
        if (!ofs || !ofs.write(reinterpret_cast<const char*>(out_buf.data()),
                               static_cast<std::streamsize>(compressed_size))) {
            std::fprintf(stderr, "Error: failed to write output file '%s'\n", opts.output_filename);
            return false;
        }
    }

    const uint64_t positions     = stats.positions;
    const double   elapsed_s     = std::chrono::duration<double>(t1 - t0).count();
    const double   speed_mbs     = (elapsed_s > 0.0)
                                       ? (static_cast<double>(positions) / 1000000.0 / elapsed_s)
                                       : 0.0;
    const double   ns_per_pos    = (positions > 0u)
                                       ? (elapsed_s * 1e9 / static_cast<double>(positions))
                                       : 0.0;
    const double   pos_per_batch = (stats.batches > 0u)
                                       ? (static_cast<double>(positions) / static_cast<double>(stats.batches))
                                       : 0.0;
    const double   cand_per_pos  = (positions > 0u)
                                       ? (static_cast<double>(stats.candidates) / static_cast<double>(positions))
                                       : 0.0;

    std::printf("\n--- Execution ---\n");
    std::printf("Time:                %.3f s (%.2f MB/s, %.2f ns/pos)\n",
                elapsed_s, speed_mbs, ns_per_pos);
    std::printf("Positions processed: %s (%s batches, %.1f pos/batch)\n",
                format_u64(positions).c_str(), format_u64(stats.batches).c_str(), pos_per_batch);
    std::printf("Candidates total:    %s (%.3f per pos)\n",
                format_u64(stats.candidates).c_str(), cand_per_pos);
    if (run_pass2) {
        const double mat_per_pos = (positions > 0u)
                                       ? (static_cast<double>(stats.matches) / static_cast<double>(positions))
                                       : 0.0;
        std::printf("Matches emitted:     %s (%.3f per pos, %.2f%% of candidates)\n",
                    format_u64(stats.matches).c_str(), mat_per_pos,
                    percent(stats.matches, stats.candidates));
    }
    if (run_pass3) {
        const double   bit_scale  = static_cast<double>(stats.cost_bit_scale ? stats.cost_bit_scale : 256u);
        const double   total_bits = static_cast<double>(stats.estimated_cost) / bit_scale;
        const uint64_t est_bytes  = static_cast<uint64_t>(total_bits / 8.0 + 0.5);
        const double   bpb        = (filesize > 0u) ? (total_bits / static_cast<double>(filesize)) : 0.0;
        std::printf("Estimated size:      %s bytes (%.2f%%, %.3f bpb, %s blocks)\n",
                    format_u64(est_bytes).c_str(), percent(est_bytes, filesize), bpb,
                    format_u64(stats.blocks).c_str());
    }
    if (run_pass4) {
        const uint64_t tokens = stats.literals + stats.match_tokens;
        const double   cbpb   = (filesize > 0u)
                                    ? (static_cast<double>(compressed_size) * 8.0 / static_cast<double>(filesize))
                                    : 0.0;
        std::printf("Tokens:              %s (literals: %s, matches: %s)\n",
                    format_u64(tokens).c_str(),
                    format_u64(stats.literals).c_str(),
                    format_u64(stats.match_tokens).c_str());
        std::printf("Compressed size:     %s bytes (%.2f%%, %.3f bpb, %s blocks)\n",
                    format_u64(compressed_size).c_str(), percent(compressed_size, filesize), cbpb,
                    format_u64(stats.blocks).c_str());
    }

    return true;
}

} // namespace lz::cli
