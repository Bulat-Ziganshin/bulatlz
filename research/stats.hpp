// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#include "engine/bits.hpp"
#include "utils.hpp"

namespace lz::cli {

class GlobalStats {
public:
    void reset() noexcept {}
    void on_begin() noexcept {}
    void on_position([[maybe_unused]] uint32_t curpos) noexcept {}
    void on_match([[maybe_unused]] uint32_t curpos,
                  [[maybe_unused]] uint32_t match_pos,
                  [[maybe_unused]] uint32_t match_len) noexcept {}
    void on_end() noexcept {}
};

// Collects parser-level match length and frontier-size statistics per position
// and across consecutive position groups of size 16, 32, and 64.
class ParserMatchStats {
public:
    static constexpr size_t NUM_LEN_THRESHOLDS = 6;
    static constexpr uint32_t LEN_THRESHOLDS[NUM_LEN_THRESHOLDS] = {8u, 16u, 24u, 32u, 48u, 64u};
    static constexpr uint32_t MAX_LEN_BUCKET = 65u; // 0..64 exact, 65 means >64
    static constexpr size_t NUM_MATCH_COUNT_BUCKETS = 10; // 0..8 exact, 9 means >8
    static constexpr size_t NUM_GROUP_SIZES = 3;
    static constexpr uint32_t GROUP_SIZES[NUM_GROUP_SIZES] = {16u, 32u, 64u};

    uint64_t positions_processed = 0;
    uint64_t matches_emitted     = 0;

    uint64_t match_len_hist[MAX_LEN_BUCKET + 1]   = {0};
    uint64_t pos_max_len_hist[MAX_LEN_BUCKET + 1] = {0};
    uint64_t pos_matches_hist[NUM_MATCH_COUNT_BUCKETS] = {0};

    uint64_t group_count[NUM_GROUP_SIZES] = {0};
    uint64_t group_max_len_hist[NUM_GROUP_SIZES][MAX_LEN_BUCKET + 1]        = {};
    uint64_t group_matches_hist[NUM_GROUP_SIZES][NUM_MATCH_COUNT_BUCKETS] = {};

    void reset() noexcept {
        *this = ParserMatchStats{};
    }

    void on_begin() noexcept {}

    void on_position([[maybe_unused]] uint32_t curpos) noexcept {
        if (has_cur_pos_) {
            finish_position();
        }
        has_cur_pos_     = true;
        cur_pos_matches_ = 0;
        cur_pos_max_len_ = 0;
    }

    void on_match([[maybe_unused]] uint32_t curpos,
                  [[maybe_unused]] uint32_t match_pos,
                  uint32_t match_len) noexcept {
        ++matches_emitted;
        ++match_len_hist[std::min<uint32_t>(match_len, MAX_LEN_BUCKET)];
        ++cur_pos_matches_;
        cur_pos_max_len_ = std::max(cur_pos_max_len_, match_len);
    }

    void on_end() noexcept {
        if (has_cur_pos_) {
            finish_position();
            has_cur_pos_ = false;
        }
        if (grp16_pos_ > 0) {
            flush_grp16();
        }
        if (grp32_chunks_ > 0) {
            flush_grp32();
        }
        if (grp64_chunks_ > 0) {
            flush_grp64();
        }
    }

    uint64_t matches_len_gt(uint32_t threshold) const noexcept {
        return sum_ge(match_len_hist, MAX_LEN_BUCKET + 1, threshold + 1);
    }

    uint64_t pos_len_gt(uint32_t threshold) const noexcept {
        return sum_ge(pos_max_len_hist, MAX_LEN_BUCKET + 1, threshold + 1);
    }

    uint64_t group_len_gt(size_t group_idx, uint32_t threshold) const noexcept {
        return sum_ge(group_max_len_hist[group_idx], MAX_LEN_BUCKET + 1, threshold + 1);
    }

    uint64_t pos_matches_gt(uint32_t threshold) const noexcept {
        return sum_ge(pos_matches_hist, NUM_MATCH_COUNT_BUCKETS, threshold + 1);
    }

    uint64_t group_matches_gt(size_t group_idx, uint32_t threshold) const noexcept {
        return sum_ge(group_matches_hist[group_idx], NUM_MATCH_COUNT_BUCKETS, threshold + 1);
    }

private:
    static uint64_t sum_ge(const uint64_t* hist, size_t size, uint32_t min_val) noexcept {
        if (min_val >= size) {
            return 0;
        }
        return std::accumulate(hist + min_val, hist + size, uint64_t{0});
    }

    void finish_position() noexcept {
        ++positions_processed;
        const uint32_t mb = std::min<uint32_t>(cur_pos_matches_, 9u);
        const uint32_t lb = std::min<uint32_t>(cur_pos_max_len_, MAX_LEN_BUCKET);
        ++pos_matches_hist[mb];
        ++pos_max_len_hist[lb];

        grp16_max_matches_ = std::max(grp16_max_matches_, mb);
        grp16_max_len_     = std::max(grp16_max_len_, lb);
        if (++grp16_pos_ == 16u) {
            flush_grp16();
        }
    }

    void flush_grp16() noexcept {
        ++group_count[0];
        ++group_matches_hist[0][grp16_max_matches_];
        ++group_max_len_hist[0][grp16_max_len_];

        grp32_max_matches_ = std::max(grp32_max_matches_, grp16_max_matches_);
        grp32_max_len_     = std::max(grp32_max_len_, grp16_max_len_);
        grp16_pos_         = 0;
        grp16_max_matches_ = 0;
        grp16_max_len_     = 0;

        if (++grp32_chunks_ == 2u) {
            flush_grp32();
        }
    }

    void flush_grp32() noexcept {
        ++group_count[1];
        ++group_matches_hist[1][grp32_max_matches_];
        ++group_max_len_hist[1][grp32_max_len_];

        grp64_max_matches_ = std::max(grp64_max_matches_, grp32_max_matches_);
        grp64_max_len_     = std::max(grp64_max_len_, grp32_max_len_);
        grp32_chunks_      = 0;
        grp32_max_matches_ = 0;
        grp32_max_len_     = 0;

        if (++grp64_chunks_ == 2u) {
            flush_grp64();
        }
    }

    void flush_grp64() noexcept {
        ++group_count[2];
        ++group_matches_hist[2][grp64_max_matches_];
        ++group_max_len_hist[2][grp64_max_len_];

        grp64_chunks_      = 0;
        grp64_max_matches_ = 0;
        grp64_max_len_     = 0;
    }

    bool     has_cur_pos_       = false;
    uint32_t cur_pos_matches_   = 0;
    uint32_t cur_pos_max_len_   = 0;
    uint32_t grp16_pos_         = 0;
    uint32_t grp16_max_matches_ = 0;
    uint32_t grp16_max_len_     = 0;
    uint32_t grp32_chunks_      = 0;
    uint32_t grp32_max_matches_ = 0;
    uint32_t grp32_max_len_     = 0;
    uint32_t grp64_chunks_      = 0;
    uint32_t grp64_max_matches_ = 0;
    uint32_t grp64_max_len_     = 0;
};

class MatchFinderStats {
public:
    uint64_t positions_processed     = 0;
    uint64_t positions_inserted_only = 0;
    uint64_t slots_inspected         = 0;
    uint64_t slots_empty             = 0;
    uint64_t slots_out_of_dict       = 0;
    uint64_t slots_in_dict           = 0;

    uint64_t tag_match_len_hist[lz::engine::WORD_BYTES + 1]    = {0};
    uint64_t candidates_total                      = 0;
    uint64_t candidates_by_tag_len[lz::engine::WORD_BYTES + 1] = {0};
    std::vector<uint64_t> candidates_by_way;

    uint64_t candidates_false_positive = 0;
    uint64_t candidates_pareto_dropped = 0;
    uint64_t matches_emitted           = 0;
    uint64_t matches_hash              = 0xCBF29CE484222325ULL; // FNV-1a hash of all emitted matches

    std::vector<uint64_t> matches_by_way;
    std::vector<uint64_t> matches_per_pos_hist;
    std::vector<uint64_t> candidates_per_pos_hist;
    std::vector<uint64_t> match_len_hist;

    void reset(const lz::engine::MatchFinderConfig& cfg) {
        *this = MatchFinderStats{};
        if (cfg.max_chain_len == 0) {
            return;
        }
        candidates_by_way.assign(cfg.max_chain_len, 0);
        matches_by_way.assign(cfg.max_chain_len, 0);
        matches_per_pos_hist.assign(cfg.max_chain_len + 1, 0);
        candidates_per_pos_hist.assign(cfg.max_chain_len + 1, 0);
        match_len_hist.assign(cfg.max_match_len + 1, 0);
    }

    void on_position_begin([[maybe_unused]] uint32_t curpos) noexcept {
        ++positions_processed;
        cur_pos_candidates_ = 0;
        cur_pos_matches_    = 0;
    }

    void on_chain_terminated_empty(uint32_t step, uint32_t max_w) noexcept {
        const uint32_t remaining = max_w - step;
        slots_inspected += remaining;
        slots_empty     += remaining;
    }

    void on_chain_terminated_out_of_dict(uint32_t step, uint32_t max_w) noexcept {
        const uint32_t remaining = max_w - step;
        slots_inspected   += remaining;
        slots_out_of_dict += remaining;
    }

    void on_slot_in_dict([[maybe_unused]] uint32_t step, uint32_t tag_len) noexcept {
        ++slots_inspected;
        ++slots_in_dict;
        ++tag_match_len_hist[tag_len];
    }

    void on_candidate(uint32_t step, uint32_t tag_len) noexcept {
        ++cur_pos_candidates_;
        ++candidates_total;
        ++candidates_by_tag_len[tag_len];
        ++candidates_by_way[step];
    }

    void on_match(uint32_t curpos, uint32_t match_pos, uint32_t match_len, uint32_t step) noexcept {
        ++cur_pos_matches_;
        ++matches_emitted;
        ++matches_by_way[step];
        ++match_len_hist[match_len];

        // Update streaming hash to verify against the optimized engine without storing a matches array
        mix_hash(curpos);
        mix_hash(match_pos);
        mix_hash(match_len);
    }

    void on_candidate_rejected(uint32_t match_len, uint32_t min_match_len) noexcept {
        if (match_len < min_match_len) {
            ++candidates_false_positive;
        } else {
            ++candidates_pareto_dropped;
        }
    }

    void on_position_end() noexcept {
        ++candidates_per_pos_hist[cur_pos_candidates_];
        ++matches_per_pos_hist[cur_pos_matches_];
    }

    // Compute number of matches with length >= min_len from histogram (e.g. for M=32, M=64, max_match_len)
    uint64_t matches_len_ge(uint32_t min_len) const noexcept {
        if (min_len >= match_len_hist.size()) {
            return 0;
        }
        return std::accumulate(match_len_hist.begin() + min_len, match_len_hist.end(), uint64_t{0});
    }

private:
    uint32_t cur_pos_candidates_ = 0;
    uint32_t cur_pos_matches_    = 0;

    void mix_hash(uint32_t v) noexcept {
        matches_hash ^= v;
        matches_hash *= 0x100000001B3ULL;
    }
};

// Print configuration summary for a single match finder layer
inline void print_layer_config(const char* prefix, size_t filesize, const lz::engine::MatchFinderConfig& cfg) {
    if (cfg.max_chain_len == 0) {
        return;
    }

    std::string prev_str;
    if (cfg.binary_tree) {
        const size_t bt_size = (cfg.dictsize >= filesize) ? filesize : lz::engine::next_pow2(cfg.dictsize);
        prev_str = " (bt=" + format_u64(bt_size) + "x2)";
    } else if (cfg.max_chain_len > 1) {
        // The match finder sizes prev to the buffer when the dictionary covers the whole file
        const size_t prev_size = (cfg.dictsize >= filesize) ? filesize : lz::engine::next_pow2(cfg.dictsize);
        prev_str = " (prev=" + format_u64(prev_size) + ")";
    }

    std::printf("%s: dictsize=%s%s, hash_bits=%u (head=%s), W=%u, N=%u, max_len=%u, tag=%u, skip_len=%s\n",
                prefix,
                format_u64(cfg.dictsize).c_str(),
                prev_str.c_str(),
                cfg.hash_bits, format_u64(uint64_t{1} << cfg.hash_bits).c_str(),
                cfg.max_chain_len, cfg.min_match_len, cfg.max_match_len,
                cfg.tag_size,
                format_u64(cfg.skip_match_len).c_str());
}

// Print the input and configuration summary before a single-layer run
inline void print_run_header(const char* filename, size_t filesize, const lz::engine::MatchFinderConfig& cfg) {
    std::printf("File: %s (%s bytes)\n", filename, format_u64(filesize).c_str());
    print_layer_config("Config", filesize, cfg);
}

// Print the input and configuration summary before a 1..N-layer run
inline void print_run_header(const char* filename, size_t filesize,
                             const lz::engine::MatchFinderConfig* cfgs, size_t num_layers) {
    if (num_layers == 1) {
        print_run_header(filename, filesize, cfgs[0]);
        return;
    }
    std::printf("File: %s (%s bytes)\n", filename, format_u64(filesize).c_str());
    for (size_t i = 0; i < num_layers; ++i) {
        char prefix[32];
        std::snprintf(prefix, sizeof(prefix), "Layer %u..%u", cfgs[i].min_match_len, cfgs[i].max_match_len);
        print_layer_config(prefix, filesize, cfgs[i]);
    }
}

// Print the input and configuration summary before a 3-layer run
inline void print_run_header(const char* filename, size_t filesize,
                             const lz::engine::MatchFinderConfig& cfg3,
                             const lz::engine::MatchFinderConfig& cfg4,
                             const lz::engine::MatchFinderConfig& cfg5) {
    const lz::engine::MatchFinderConfig cfgs[] = {cfg3, cfg4, cfg5};
    print_run_header(filename, filesize, cfgs, 3);
}

inline void print_time_line(size_t filesize, double elapsed_s) {
    const double speed_mbs = (elapsed_s > 0.0)
                                 ? (static_cast<double>(filesize) / 1000000.0 / elapsed_s)
                                 : 0.0;
    std::printf("Time:                %.3f s (%.2f MB/s)\n", elapsed_s, speed_mbs);
}

// Print slot, stage, long-match and chain-step statistics for one active layer
inline void print_layer_stats(const lz::engine::MatchFinderConfig& cfg, const MatchFinderStats& stats) {
    if (cfg.max_chain_len == 0) {
        return;
    }

    std::printf("Positions processed: %s\n", format_u64(stats.positions_processed).c_str());
    std::printf("Inserted on skip:    %s\n", format_u64(stats.positions_inserted_only).c_str());
    std::printf("Slots inspected:     %s (in_dict: %.2f%%, empty: %.2f%%, out_of_dict: %.2f%%)\n",
                format_u64(stats.slots_inspected).c_str(),
                percent(stats.slots_in_dict, stats.slots_inspected),
                percent(stats.slots_empty, stats.slots_inspected),
                percent(stats.slots_out_of_dict, stats.slots_inspected));

    std::printf("\n--- Stage 1 (Tag Filter) & Stage 2 (Verification) ---\n");
    std::printf("Candidates total:    %s (%.3f per pos, %.2f%% of in_dict)\n",
                format_u64(stats.candidates_total).c_str(),
                stats.positions_processed ? static_cast<double>(stats.candidates_total) / stats.positions_processed : 0.0,
                percent(stats.candidates_total, stats.slots_in_dict));
    std::printf("  False positives:   %s (%.2f%% of candidates)\n",
                format_u64(stats.candidates_false_positive).c_str(),
                percent(stats.candidates_false_positive, stats.candidates_total));
    std::printf("  Pareto dropped:    %s (%.2f%% of candidates)\n",
                format_u64(stats.candidates_pareto_dropped).c_str(),
                percent(stats.candidates_pareto_dropped, stats.candidates_total));
    std::printf("Matches emitted:     %s (%.3f per pos, %.2f%% of candidates)\n",
                format_u64(stats.matches_emitted).c_str(),
                stats.positions_processed ? static_cast<double>(stats.matches_emitted) / stats.positions_processed : 0.0,
                percent(stats.matches_emitted, stats.candidates_total));

    // Long-match summary: keep only meaningful thresholds (below max_match_len),
    // add the -s threshold when it differs from them, and print the max-length
    // count last so the -s entry always precedes it
    uint32_t thresholds[3] = {0, 0, 0};
    size_t num_thresholds = 0;
    for (const uint32_t t : {32u, 64u}) {
        if (t < cfg.max_match_len) {
            thresholds[num_thresholds++] = t;
        }
    }
    if (cfg.skip_match_len < cfg.max_match_len) {
        bool duplicate = false;
        for (size_t i = 0; i < num_thresholds; ++i) {
            duplicate = duplicate || thresholds[i] == cfg.skip_match_len;
        }
        if (!duplicate) {
            thresholds[num_thresholds++] = cfg.skip_match_len;
        }
    }
    std::sort(thresholds, thresholds + num_thresholds);

    const uint64_t geMax = stats.matches_len_ge(cfg.max_match_len);
    std::printf("Long matches:        ");
    for (size_t i = 0; i < num_thresholds; ++i) {
        const uint64_t count = stats.matches_len_ge(thresholds[i]);
        std::printf("len>=%u: %s (%.2f%%), ", thresholds[i],
                    format_u64(count).c_str(), percent(count, stats.matches_emitted));
    }
    std::printf("len==%u: %s (%.2f%%)\n", cfg.max_match_len,
                format_u64(geMax).c_str(), percent(geMax, stats.matches_emitted));
    // std::printf("Matches FNV-1a hash: 0x%016llX\n", static_cast<unsigned long long>(stats.matches_hash));

    std::printf("\n--- Breakdown by Chain Step (Way 0 .. %u) ---\n", cfg.max_chain_len - 1);

    // Rows 0..7 and the last row (W - 1) are always shown; intermediate deep chains only report the 2^k - 1 boundaries (15, 31, 63, ...)
    const auto row_visible = [&](uint32_t w) {
        return w <= 7 || (w & (w + 1)) == 0 || w == cfg.max_chain_len - 1;
    };

    // Size the numeric columns to the widest comma-formatted value in the table
    size_t num_w = 1;
    for (uint32_t w = 0; w < cfg.max_chain_len; ++w) {
        if (!row_visible(w)) continue;
        num_w = std::max({num_w,
                          format_u64(stats.candidates_by_way[w]).size(),
                          format_u64(stats.matches_by_way[w]).size()});
    }
    const int cell_w = static_cast<int>(num_w) + 9; // number + " (" + %5.2f + "%)"

    std::printf("%3s | %*s | %*s | %8s\n", "Way", cell_w, "Candidates (%)", cell_w, "Matches (%)", "Cumul. %");
    uint64_t cumul_matches = 0;
    for (uint32_t w = 0; w < cfg.max_chain_len; ++w) {
        cumul_matches += stats.matches_by_way[w];
        if (!row_visible(w)) continue;
        std::printf("%3u | %*s (%5.2f%%) | %*s (%5.2f%%) | %6.2f%%%s\n",
                    w,
                    static_cast<int>(num_w), format_u64(stats.candidates_by_way[w]).c_str(),
                    percent(stats.candidates_by_way[w], stats.candidates_total),
                    static_cast<int>(num_w), format_u64(stats.matches_by_way[w]).c_str(),
                    percent(stats.matches_by_way[w], stats.matches_emitted),
                    percent(cumul_matches, stats.matches_emitted),
                    (w == 3 || (w >= 7 && (w & (w + 1)) == 0)) ? " *" : "");
    }
}

// Print the full statistics report after a single-layer run
inline void print_report(const lz::engine::MatchFinderConfig& cfg, const MatchFinderStats& stats,
                         size_t filesize, double elapsed_s) {
    std::printf("\n--- Execution & Slots ---\n");
    print_time_line(filesize, elapsed_s);
    print_layer_stats(cfg, stats);
}

// Print global timing and per-layer statistics reports after a 1..N-layer run
inline void print_report(size_t filesize, double elapsed_s,
                         const lz::engine::MatchFinderConfig* cfgs,
                         const MatchFinderStats* const* stats,
                         size_t num_layers) {
    if (num_layers == 1) {
        print_report(cfgs[0], *stats[0], filesize, elapsed_s);
        return;
    }

    std::printf("\n--- Execution ---\n");
    print_time_line(filesize, elapsed_s);

    for (size_t i = 0; i < num_layers; ++i) {
        if (cfgs[i].max_chain_len == 0) {
            continue;
        }
        std::printf("\n=== Layer %u..%u ===\n", cfgs[i].min_match_len, cfgs[i].max_match_len);
        std::printf("--- Execution & Slots ---\n");
        print_layer_stats(cfgs[i], *stats[i]);
    }
}

// Print global timing and per-layer statistics reports after a 3-layer run
inline void print_report(size_t filesize, double elapsed_s,
                         const lz::engine::MatchFinderConfig& cfg3, const MatchFinderStats& stats3,
                         const lz::engine::MatchFinderConfig& cfg4, const MatchFinderStats& stats4,
                         const lz::engine::MatchFinderConfig& cfg5, const MatchFinderStats& stats5) {
    const lz::engine::MatchFinderConfig cfgs[]        = {cfg3, cfg4, cfg5};
    const MatchFinderStats* const stats[] = {&stats3, &stats4, &stats5};
    print_report(filesize, elapsed_s, cfgs, stats, 3);
}

// Print the compression estimate accumulated by an optimal parser price model
template <typename PriceModel>
inline void print_parser_report(const PriceModel& model, size_t filesize,
                                double elapsed_s, uint32_t block_size,
                                const char* title = "Optimal Parser") {
    const uint64_t estimated = static_cast<uint64_t>(model.total_bytes() + 0.5);
    const uint64_t tokens    = model.total_literals() + model.total_matches();
    const double mb_s        = (elapsed_s > 0.0)
                                   ? (static_cast<double>(filesize) / 1000000.0 / elapsed_s)
                                   : 0.0;

    std::printf("\n--- %s ---\n", title);
    std::printf("Config:          block=%s bytes (%s blocks), decay=%.2f, len=%u..%u\n",
                format_u64(block_size).c_str(),
                format_u64(model.total_blocks()).c_str(),
                model.freq_divisor(),
                model.min_match_len(), model.max_match_len());
    std::printf("Tokens:          %s (literals: %s, matches: %s)\n",
                format_u64(tokens).c_str(),
                format_u64(model.total_literals()).c_str(),
                format_u64(model.total_matches()).c_str());
    std::printf("Estimated size:  %s bytes (%.2f%%, %.2f MB/s)\n",
                format_u64(estimated).c_str(), percent(estimated, filesize), mb_s);
}

// Print real compressed stream summary produced by the RFC 1951 DEFLATE backend
template <typename BackendModel>
inline void print_deflate_report(const BackendModel& model, size_t filesize,
                                 double elapsed_s, uint32_t block_size,
                                 uint32_t min_match_len, uint32_t max_match_len) {
    const uint64_t csize  = model.compressed_size();
    const uint64_t tokens = model.total_literals() + model.total_matches();
    const double mb_s     = (elapsed_s > 0.0)
                                ? (static_cast<double>(filesize) / 1000000.0 / elapsed_s)
                                : 0.0;

    std::printf("\n--- DEFLATE Backend (RFC 1951, libdeflate) ---\n");
    std::printf("Config:          block=%s bytes (%s blocks), len=%u..%u\n",
                format_u64(block_size).c_str(),
                format_u64(model.total_blocks()).c_str(),
                min_match_len, max_match_len);
    std::printf("Tokens:          %s (literals: %s, matches: %s)\n",
                format_u64(tokens).c_str(),
                format_u64(model.total_literals()).c_str(),
                format_u64(model.total_matches()).c_str());
    std::printf("Compressed size: %s bytes (%.2f%%, %.2f MB/s)\n",
                format_u64(csize).c_str(), percent(csize, filesize), mb_s);
}

// Print real compressed stream summary produced by the RFC 8878 Zstd backend
template <typename BackendModel>
inline void print_zstd_report(const BackendModel& model, size_t filesize,
                              double elapsed_s, uint32_t block_size,
                              uint32_t window_log,
                              uint32_t min_match_len, uint32_t max_match_len) {
    const uint64_t estimated = static_cast<uint64_t>(model.total_bytes() + 0.5);
    const uint64_t csize     = model.compressed_size();
    const uint64_t tokens    = model.total_literals() + model.total_matches();
    const double mb_s        = (elapsed_s > 0.0)
                                   ? (static_cast<double>(filesize) / 1000000.0 / elapsed_s)
                                   : 0.0;

    std::printf("\n--- Zstd Backend (RFC 8878, incremental libzstd entropy, no repcodes) ---\n");
    std::printf("Config:          block=%s bytes (%s blocks), windowLog=%u, decay=%.2f, len=%u..%u\n",
                format_u64(block_size).c_str(),
                format_u64(model.total_blocks()).c_str(),
                window_log,
                model.freq_divisor(),
                min_match_len, max_match_len);
    std::printf("Tokens:          %s (literals: %s, matches: %s)\n",
                format_u64(tokens).c_str(),
                format_u64(model.total_literals()).c_str(),
                format_u64(model.total_matches()).c_str());
    std::printf("Estimated size:  %s bytes (%.2f%%)\n",
                format_u64(estimated).c_str(), percent(estimated, filesize));
    std::printf("Compressed size: %s bytes (%.2f%%, %.2f MB/s)\n",
                format_u64(csize).c_str(), percent(csize, filesize), mb_s);
}

// Print parser-input match length overflow and cumulative matches-per-position/group tables
inline void print_parser_match_stats(const ParserMatchStats& stats) {
    std::printf("\n--- Parser Match & Group Stats ---\n");
    std::printf("Positions: %s | Matches: %s\n",
                format_u64(stats.positions_processed).c_str(),
                format_u64(stats.matches_emitted).c_str());

    // 1. Match length > {8, 16, 24, 32, 48, 64} across matches, positions, and groups (percentages only)
    std::printf("\n%6s | %7s | %7s | %7s | %7s | %7s\n",
                "Len", "Matches", "Pos", "Grp 16", "Grp 32", "Grp 64");
    for (size_t i = 0; i < ParserMatchStats::NUM_LEN_THRESHOLDS; ++i) {
        const uint32_t t = ParserMatchStats::LEN_THRESHOLDS[i];
        char len_label[8];
        std::snprintf(len_label, sizeof(len_label), ">%u", t);
        std::printf("%6s | %6.2f%% | %6.2f%% | %6.2f%% | %6.2f%% | %6.2f%%\n",
                    len_label,
                    percent(stats.matches_len_gt(t), stats.matches_emitted),
                    percent(stats.pos_len_gt(t), stats.positions_processed),
                    percent(stats.group_len_gt(0, t), stats.group_count[0]),
                    percent(stats.group_len_gt(1, t), stats.group_count[1]),
                    percent(stats.group_len_gt(2, t), stats.group_count[2]));
    }

    // 2. Cumulative match count (>0..>8) per position and per group, aligned under Pos..Grp 64 above
    std::printf("\n%16s | %7s | %7s | %7s | %7s\n",
                "Matches", "Pos", "Grp 16", "Grp 32", "Grp 64");
    for (uint32_t k = 0; k <= 8; ++k) {
        char gt_label[8];
        std::snprintf(gt_label, sizeof(gt_label), ">%u", k);
        std::printf("%16s | %6.2f%% | %6.2f%% | %6.2f%% | %6.2f%%\n",
                    gt_label,
                    percent(stats.pos_matches_gt(k), stats.positions_processed),
                    percent(stats.group_matches_gt(0, k), stats.group_count[0]),
                    percent(stats.group_matches_gt(1, k), stats.group_count[1]),
                    percent(stats.group_matches_gt(2, k), stats.group_count[2]));
    }
}

} // namespace lz::cli
