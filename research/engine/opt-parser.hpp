// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

// Reference optimal LZ parser. The match finder only feeds positions and
// Pareto matches into this parser; block management, price updates and optimal
// path reconstruction are internal. Prices come from the encoder-side model in
// encoder.hpp.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "encoder.hpp"
#include "mf_config.hpp"

namespace lz::engine {

namespace detail {

template <class T, class = void>
struct has_price_model_init : std::false_type {};

template <class T>
struct has_price_model_init<
    T,
    std::void_t<decltype(std::declval<T&>().init(
        std::declval<uint32_t>(), std::declval<uint32_t>(), std::declval<double>()))>>
    : std::true_type {};

template <class T, class = void>
struct has_total_price : std::false_type {};

template <class T>
struct has_total_price<
    T,
    std::void_t<decltype(std::declval<const T&>().total_price())>>
    : std::true_type {};

template <class T, class = void>
struct has_ll_price : std::false_type {};

template <class T>
struct has_ll_price<
    T,
    std::void_t<decltype(std::declval<const T&>().ll_price(std::declval<uint32_t>()))>>
    : std::true_type {};

} // namespace detail

struct OptimalParserConfig {
    uint32_t min_match_len = 5;
    uint32_t max_match_len = 256;
    uint32_t block_size    = 128u << 10; // bytes
    double   freq_divisor  = 2.0;
    uint32_t overrun       = overrun_for(256);

    void validate() const {
        assert(max_match_len <= std::numeric_limits<uint32_t>::max() - WORD_BYTES);
        assert(min_match_len >= 1 && min_match_len <= max_match_len);
        assert(block_size >= 1);
        assert(freq_divisor >= 1.0);
        assert(overrun >= overrun_for(max_match_len));
    }
};

// Minimal parser implementation: ignores every callback. Useful when the
// match finder runs for statistics only.
template <class Stats>
class NullParser : public Stats {
public:
    using Parser      = NullParser;
    using GlobalStats = Stats;

    NullParser() = default;

    NullParser(const uint8_t* buf, size_t bufsize) noexcept {
        init_parser(buf, bufsize);
    }

    template <class Config>
    NullParser(const uint8_t* buf, size_t bufsize, const Config& cfg) noexcept {
        init_parser(buf, bufsize, cfg);
    }

    void init_parser(const uint8_t* buf, size_t bufsize) noexcept {
        assert(buf != nullptr || bufsize == 0);
        assert(bufsize <= std::numeric_limits<uint32_t>::max());
        buf_                = buf;
        bufsize_            = static_cast<uint32_t>(bufsize);
        parser_initialized_ = true;
        GlobalStats::reset();
    }

    template <class Config>
    void init_parser(const uint8_t* buf, size_t bufsize,
                     [[maybe_unused]] const Config& cfg) noexcept {
        init_parser(buf, bufsize);
    }

    void on_begin() noexcept {
        assert(parser_initialized_);
        GlobalStats::on_begin();
    }

    uint32_t on_position(uint32_t curpos) noexcept {
        assert(parser_initialized_);
        GlobalStats::on_position(curpos);
        return 0;
    }

    void on_match(uint32_t, uint32_t, uint32_t) noexcept {}
    void insert_span(uint32_t, uint32_t) noexcept {}

    void on_end() noexcept {
        assert(parser_initialized_);
        GlobalStats::on_end();
    }

    uint32_t buf_size() const noexcept { return bufsize_; }
    bool parser_initialized() const noexcept { return parser_initialized_; }

protected:
    const uint8_t* buf_ = nullptr;
    uint32_t bufsize_   = 0;

private:
    bool parser_initialized_ = false;
};

// ============================================================================
// OptimalParser: Block-based Forward DP with in-place optimal path reconstruction
// ============================================================================

template <class PriceModel, class Stats>
class OptimalParser : public Stats {
public:
    using Parser      = OptimalParser;
    using GlobalStats = Stats;

    static constexpr uint64_t INF = std::numeric_limits<uint64_t>::max() / 4;

    struct DPNode {
        uint64_t cost; // Minimum cost from block start to this position
        uint32_t len;  // Step length: 1 for literal, [min_match_len .. max_match_len] for match
        uint32_t dist; // Step distance: 0 for literal, (curpos - match_pos) >= 1 for match
    };

    OptimalParser() = default;

    template <class Config>
    OptimalParser(const uint8_t* buf, size_t bufsize, const Config& cfg, const PriceModel& model) {
        init_parser(buf, bufsize, cfg, model);
    }

    template <class Config>
    OptimalParser(const uint8_t* buf, size_t bufsize, const Config& cfg) {
        init_parser(buf, bufsize, cfg);
    }

    template <class Config>
    void init_parser(const uint8_t* buf, size_t bufsize, const Config& cfg, const PriceModel& model) {
        model_ = model;
        init_common(buf, bufsize, cfg);
    }

    template <class Config>
    void init_parser(const uint8_t* buf, size_t bufsize, const Config& cfg) {
        cfg.validate();
        if constexpr (detail::has_price_model_init<PriceModel>::value) {
            model_.init(cfg.min_match_len, cfg.max_match_len, cfg.freq_divisor);
        }
        init_common(buf, bufsize, cfg);
    }

    void on_begin() noexcept {
        assert(parser_initialized_);
        assert(!finished_);
        GlobalStats::on_begin();
        if (bufsize_ > 0 && !active_) {
            start_block(0);
        }
    }

    // Match-finder callback: begins processing of a new (strictly increasing) position.
    // All positions between the previous callback and curpos are filled with literals.
    uint32_t on_position(uint32_t curpos) noexcept {
        assert(parser_initialized_);
        assert(!finished_);
        assert(curpos < bufsize_);

        GlobalStats::on_position(curpos);

        if (!active_) {
            start_block(0);
        }

        // Finish any blocks that were crossed by a skip in the match finder
        while (curpos >= block_end_) {
            end_block(false);
            start_block(block_end_);
        }

        const uint32_t idx = curpos - block_start_;
        assert(idx >= next_idx_);

        // Fill positions skipped by the match finder with literals
        while (next_idx_ < idx) {
            push_literal(next_idx_++);
        }

        cur_idx_        = idx;
        cur_pos_cost_   = dp_[idx].cost;
        prev_match_len_ = min_match_len_ - 1;

        push_literal(idx);
        next_idx_ = idx + 1;
        return 0;
    }

    // Match-finder callback: relaxes a Pareto match at the current position.
    void on_match(uint32_t curpos, uint32_t match_pos, uint32_t match_len) noexcept {
        assert(active_);
        assert(curpos == block_start_ + cur_idx_);
        assert(match_pos < curpos);
        assert(match_len <= max_match_len_);

        // Matches arrive in strict Pareto order: both distance and length grow.
        // This shortcut assumes a farther match cannot improve lengths already
        // covered by a nearer one. Adaptive prices may violate that assumption;
        // this is an accepted reference-parser compromise, not a price invariant.
        if (match_len <= prev_match_len_) {
            return;
        }

        const uint32_t dist   = curpos - match_pos;
        uint64_t base_cost    = cur_pos_cost_ + model_.dist_price(dist);
        if constexpr (detail::has_ll_price<PriceModel>::value) {
            base_cost += model_.ll_price(0u);
        }
        DPNode* const dp_base = dp_.data() + cur_idx_;

        for (uint32_t len = prev_match_len_ + 1; len <= match_len; ++len) {
            const uint64_t cost = base_cost + model_.len_price(len);
            if (cost < dp_base[len].cost) {
                dp_base[len] = DPNode{cost, len, dist};
            }
        }

        prev_match_len_ = match_len;
    }

    void insert_span(uint32_t, uint32_t) noexcept {}

    // Main-side callback: finishes the last block (and any blocks after the last
    // match-finder position) with literals.
    void on_end() noexcept {
        assert(parser_initialized_);
        assert(!finished_);
        finished_ = true;

        if (bufsize_ == 0) {
            model_.encode_empty_stream();
            GlobalStats::on_end();
            return;
        }
        if (!active_) {
            start_block(0);
        }

        for (;;) {
            const bool is_final = (block_end_ == bufsize_);
            end_block(is_final);
            if (is_final) {
                break;
            }
            start_block(block_end_);
        }
        GlobalStats::on_end();
    }

    uint32_t block_size() const noexcept { return block_size_; }
    uint32_t buf_size() const noexcept { return bufsize_; }
    bool parser_initialized() const noexcept { return parser_initialized_; }
    const PriceModel& model() const noexcept { return model_; }
    PriceModel& model() noexcept { return model_; }

protected:
    const uint8_t* buf_ = nullptr;
    uint32_t bufsize_   = 0;

private:
    template <class Config>
    void init_common(const uint8_t* buf, size_t bufsize, const Config& cfg) {
        cfg.validate();
        assert(buf != nullptr || bufsize == 0);
        assert(bufsize <= std::numeric_limits<uint32_t>::max() - cfg.overrun);

        min_match_len_ = cfg.min_match_len;
        max_match_len_ = cfg.max_match_len;
        block_size_    = cfg.block_size;
        overrun_       = cfg.overrun;
        buf_           = buf;
        bufsize_       = static_cast<uint32_t>(bufsize);

        block_start_        = 0;
        block_end_          = 0;
        block_size_cur_     = 0;
        active_             = false;
        finished_           = false;
        parser_initialized_ = true;
        cur_idx_            = 0;
        next_idx_           = 0;
        cur_pos_cost_       = 0;
        prev_match_len_     = 0;
        cur_litlen_         = 0;

        dp_.assign(static_cast<size_t>(cfg.block_size) + cfg.overrun, DPNode{INF, 0u, 0u});
        GlobalStats::reset();
    }
    void start_block(uint32_t block_start) noexcept {
        assert(block_start < bufsize_);

        block_start_ = block_start;
        const uint64_t end = static_cast<uint64_t>(block_start) + block_size_;
        block_end_ = static_cast<uint32_t>(end < bufsize_ ? end : bufsize_);
        block_size_cur_ = block_end_ - block_start_;
        assert(block_size_cur_ >= 1);

        std::fill_n(dp_.data(), static_cast<size_t>(block_size_cur_) + overrun_, DPNode{INF, 0u, 0u});
        uint64_t init_cost = 0u;
        if constexpr (detail::has_ll_price<PriceModel>::value) {
            init_cost = model_.ll_price(0u);
        }
        dp_[0] = DPNode{init_cost, 0u, 0u};

        cur_idx_        = 0;
        next_idx_       = 0;
        cur_pos_cost_   = init_cost;
        prev_match_len_ = min_match_len_ - 1;
        cur_litlen_     = 0;
        active_         = true;
    }

    // Completes the current block, walks the optimal path to emit tokens / accumulate
    // frequencies in the PriceModel, and triggers price recalculation for the next block.
    void end_block(bool is_final) noexcept {
        assert(active_);

        while (next_idx_ < block_size_cur_) {
            push_literal(next_idx_++);
        }

        // Capture before walk_optimal_path() reverses incoming edges in-place
        [[maybe_unused]] const bool ends_with_lit = (dp_[block_size_cur_].dist == 0u);

        model_.begin_block(buf_ + block_start_, block_size_cur_);
        if constexpr (detail::has_total_price<PriceModel>::value) {
            [[maybe_unused]] const uint64_t price_before  = model_.total_price();
            [[maybe_unused]] const uint32_t trailing_lits = walk_optimal_path();
            if constexpr (detail::has_ll_price<PriceModel>::value) {
                [[maybe_unused]] const uint32_t expected_trailing =
                    ends_with_lit ? (cur_litlen_ + 1u) : 0u;
                assert(trailing_lits == expected_trailing);
                assert(model_.total_price() - price_before ==
                       dp_[block_size_cur_].cost - model_.ll_price(trailing_lits));
            } else {
                assert(model_.total_price() - price_before == dp_[block_size_cur_].cost);
            }
        } else {
            (void)walk_optimal_path();
        }

        model_.end_block(is_final);
        active_ = false;
    }

    inline void push_literal(uint32_t idx) noexcept {
        uint64_t lit_cost = dp_[idx].cost + model_.lit_price(buf_[block_start_ + idx]);
        if constexpr (detail::has_ll_price<PriceModel>::value) {
            cur_litlen_ = (idx > 0u && dp_[idx].dist == 0u) ? (cur_litlen_ + 1u) : 0u;
            lit_cost = lit_cost + model_.ll_price(cur_litlen_ + 1u) - model_.ll_price(cur_litlen_);
        }
        if (lit_cost < dp_[idx + 1].cost) {
            dp_[idx + 1] = DPNode{lit_cost, 1u, 0u};
        }
    }

    uint32_t walk_optimal_path() noexcept {
        // 1. In-place reversal: convert incoming edges in dp_[cur] into outgoing edges in dp_[prev]
        uint32_t cur       = block_size_cur_;
        uint32_t next_len  = 0;
        uint32_t next_dist = 0;

        while (cur > 0) {
            const uint32_t len  = dp_[cur].len;
            const uint32_t dist = dp_[cur].dist;
            assert(len >= 1 && len <= cur);

            dp_[cur].len  = next_len;
            dp_[cur].dist = next_dist;

            next_len  = len;
            next_dist = dist;
            cur -= len;
        }
        dp_[0].len  = next_len;
        dp_[0].dist = next_dist;

        // 2. Forward walk over the reconstructed optimal path
        uint32_t trailing_lits = 0;
        for (uint32_t idx = 0; idx < block_size_cur_; ) {
            const uint32_t len  = dp_[idx].len;
            const uint32_t dist = dp_[idx].dist;
            assert(len >= 1);
            if (dist == 0) {
                model_.on_literal(buf_[block_start_ + idx]);
                ++trailing_lits;
                idx += 1;
            } else {
                model_.on_match(len, dist);
                trailing_lits = 0;
                idx += len;
            }
        }
        return trailing_lits;
    }

    PriceModel model_;
    uint32_t min_match_len_ = 5;
    uint32_t max_match_len_ = 256;
    uint32_t block_size_    = 128u << 10;
    uint32_t overrun_       = overrun_for(256);

    uint32_t block_start_    = 0;
    uint32_t block_end_      = 0;
    uint32_t block_size_cur_ = 0;
    bool     active_             = false;
    bool     finished_           = false;
    bool     parser_initialized_ = false;

    uint32_t cur_idx_        = 0;
    uint32_t next_idx_       = 0;
    uint64_t cur_pos_cost_   = 0;
    uint32_t prev_match_len_ = 0;
    uint32_t cur_litlen_     = 0;

    std::vector<DPNode> dp_;
};

} // namespace lz::engine
