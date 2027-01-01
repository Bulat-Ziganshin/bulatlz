// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "bits.hpp"
#include "mf_config.hpp"

namespace lz::engine {

inline constexpr uint32_t INVALID_POS = std::numeric_limits<uint32_t>::max();

// ============================================================================
// Low-level memory access (UB-free via memcpy) and Little-Endian helpers
// ============================================================================

inline uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, sizeof(uint64_t));
    return v;
}

// --- Endianness-dependent functions (Little-Endian implementation only) ---

inline uint32_t count_tag_match_bytes_le(uint64_t cur_tag, uint64_t cand_tag, uint32_t tag_size) noexcept {
    const uint64_t diff = cur_tag ^ cand_tag;
    return (diff == 0) ? tag_size : std::min(tag_size, ctz64(diff) >> 3);
}

inline uint32_t count_match_len_le(const uint8_t* p1, const uint8_t* p2, uint32_t max_len) noexcept {
    uint32_t len = 0;
    while (len < max_len) {
        const uint64_t diff = load_u64(p1 + len) ^ load_u64(p2 + len);
        if (diff != 0) {
            return std::min(max_len, len + (ctz64(diff) >> 3));
        }
        len += WORD_BYTES;
    }
    return max_len;
}

// ============================================================================
// Reference Match Finder (Hash Chain)
// ============================================================================

// Hash-chain match finder for lengths [min_match_len .. max_match_len].
// Contract: buf must contain at least bufsize + cfg.overrun readable bytes,
// with deterministic padding in the trailing cfg.overrun bytes.
// Layers are nested from the longest to the shortest: the nested
// match finder is called first, so matches are emitted 3 -> 4 -> 5+, and its
// skip signal is ignored. Only the outermost layer's skip reaches the driver.
// Skipped spans are forwarded to every nested layer by insert_span.
template <class NextLayer, class Stats>
class MatchFinder : public NextLayer {
public:
    using Parser      = typename NextLayer::Parser;
    using GlobalStats = typename NextLayer::GlobalStats;

    MatchFinder() = default;

    NextLayer& next_layer() noexcept { return *this; }
    const NextLayer& next_layer() const noexcept { return *this; }

    Stats& stats() noexcept { return stats_; }
    const Stats& stats() const noexcept { return stats_; }
    bool skip_insert() const noexcept { return skip_insert_; }

    void init(const MatchFinderConfig& cfg) {
        assert(Parser::parser_initialized());
        cfg.validate();
        stats_.reset(cfg);
        max_w_       = cfg.max_chain_len;
        skip_insert_ = cfg.skip_insert;
        if (max_w_ == 0) {
            head_.clear();
            prev_.clear();
            return;
        }

        const size_t bufsize = Parser::bufsize_;
        assert(Parser::buf_ != nullptr || bufsize == 0);

        head_.assign(uint64_t{1} << cfg.hash_bits, INVALID_POS);
        if (max_w_ > 1) {
            const uint64_t prev_size = (cfg.dictsize >= bufsize)
                                           ? std::max<uint64_t>(1, bufsize)
                                           : next_pow2(cfg.dictsize);
            prev_.assign(prev_size, INVALID_POS);
            prev_mask_ = (cfg.dictsize >= bufsize) ? 0xFFFFFFFFu : static_cast<uint32_t>(prev_size - 1);
        } else {
            prev_.clear();
            prev_mask_ = 0;
        }

        hash_mask_  = (cfg.min_match_len >= WORD_BYTES) ? ~0ULL : ((1ULL << (cfg.min_match_len * 8)) - 1ULL);
        hash_const_ = cfg.hash_const;
        hash_shift_ = 64u - cfg.hash_bits;
        tag_offset_ = cfg.min_match_len - 1;
        tag_size_   = cfg.tag_size;

        min_match_len_  = cfg.min_match_len;
        max_match_len_  = cfg.max_match_len;
        skip_match_len_ = cfg.skip_match_len ? cfg.skip_match_len : cfg.max_match_len;
        dictsize_       = cfg.dictsize;
    }

    void on_begin() noexcept {
        NextLayer::on_begin();
    }

    void on_end() noexcept {
        NextLayer::on_end();
    }

    // Runs the nested match finder first, then searches the current position,
    // emits matches to stats and parser and inserts the position itself. Returns
    // the skip length found by this layer only (0 when no match reached
    // skip_match_len); the nested layer's skip is ignored.
    uint32_t on_position(uint32_t curpos) noexcept {
        NextLayer::on_position(curpos);
        if (max_w_ == 0) return 0;

        stats_.on_position_begin(curpos);

        const uint8_t* const buf     = Parser::buf_;
        const uint8_t* const cur_ptr = buf + curpos;
        const uint64_t x             = load_u64(cur_ptr) & hash_mask_;
        const size_t h               = static_cast<size_t>((x * hash_const_) >> hash_shift_);
        const uint64_t cur_tag       = load_u64(cur_ptr + tag_offset_);

        uint32_t best_tag_len   = 0;
        uint32_t best_match_len = min_match_len_ - 1;
        uint32_t match_pos      = head_[h];
        uint32_t skip_len       = 0; // Non-zero when a long match ends the search for this position

        for (uint32_t step = 0; step < max_w_; ++step) {
            if (match_pos == INVALID_POS) {
                stats_.on_chain_terminated_empty(step, max_w_);
                break;
            }
            if (curpos - match_pos >= dictsize_) {
                stats_.on_chain_terminated_out_of_dict(step, max_w_);
                break;
            }

            // Stage 1: load candidate 64-bit tag and check tag Pareto condition
            const uint64_t cand_tag = load_u64(buf + match_pos + tag_offset_);
            const uint32_t tag_len  = count_tag_match_bytes_le(cur_tag, cand_tag, tag_size_);
            stats_.on_slot_in_dict(step, tag_len);

            if (tag_len > best_tag_len || tag_len == tag_size_) {
                best_tag_len = tag_len;
                stats_.on_candidate(step, tag_len);

                // Stage 2: calculate exact match length and apply final Pareto filter
                const uint32_t match_len = count_match_len_le(cur_ptr, buf + match_pos, max_match_len_);
                if (match_len > best_match_len) {
                    best_match_len = match_len;
                    stats_.on_match(curpos, match_pos, match_len, step);
                    GlobalStats::on_match(curpos, match_pos, match_len);
                    Parser::on_match(curpos, match_pos, match_len);

                    // A long enough match ends the search here and skips the matched span
                    if (match_len >= skip_match_len_) {
                        skip_len = match_len;
                        break;
                    }
                } else {
                    stats_.on_candidate_rejected(match_len, min_match_len_);
                }
            }

            if (step + 1 < max_w_) {
                match_pos = prev_[match_pos & prev_mask_];
            }
        }

        stats_.on_position_end();

        // Insert current position at the head of the chain in O(1)
        if (max_w_ > 1) {
            prev_[curpos & prev_mask_] = head_[h];
        }
        head_[h] = curpos;

        return skip_len;
    }

    // Inserts [from, to) into the chain without searching. Forwarded to the
    // nested match finder so every layer sees the skipped span.
    void insert_span(uint32_t from, uint32_t to) noexcept {
        NextLayer::insert_span(from, to);
        if (!skip_insert_ || max_w_ == 0 || to <= from) return;

        stats_.positions_inserted_only += (to - from);

        const uint8_t* const buf = Parser::buf_;
        for (uint32_t pos = from; pos < to; ++pos) {
            const uint64_t y = load_u64(buf + pos) & hash_mask_;
            const size_t hp  = static_cast<size_t>((y * hash_const_) >> hash_shift_);
            if (max_w_ > 1) {
                prev_[pos & prev_mask_] = head_[hp];
            }
            head_[hp] = pos;
        }
    }

private:
    Stats stats_;
    bool  skip_insert_ = true;

    std::vector<uint32_t> head_;
    std::vector<uint32_t> prev_;
    uint32_t prev_mask_ = 0;

    uint64_t hash_mask_  = 0;
    uint64_t hash_const_ = 0;
    uint32_t hash_shift_ = 0;
    uint32_t tag_offset_ = 0;
    uint32_t tag_size_   = 0;

    uint32_t min_match_len_  = 0;
    uint32_t max_match_len_  = 0;
    uint32_t skip_match_len_ = 0;
    uint32_t dictsize_       = 0;
    uint32_t max_w_          = 0;
};

// ============================================================================
// Reference Match Finder (Binary Search Tree)
// ============================================================================

// Split-root binary search tree match finder for lengths [min_match_len .. max_match_len].
// Each hash bucket in head_ points to the root of a Cartesian tree (BST by string content,
// max-heap by position). Searching curpos simultaneously inserts curpos as the new root by
// splitting the existing tree into lexicographically smaller (<) and greater (>) subtrees.
// Because positions strictly decrease along every downward tree path, distances strictly
// increase and matches are naturally emitted in strict Pareto order.
// When skip_match_len < max_match_len, reaching skip_match_len in on_position splices the
// matched node out early to save tree work; this intentional speed-vs-compression trade-off
// may relax BST ordering beyond byte skip_match_len while keeping the max-heap invariant
// and emitted match validity intact.
template <class NextLayer, class Stats>
class BinaryTreeMF : public NextLayer {
public:
    using Parser      = typename NextLayer::Parser;
    using GlobalStats = typename NextLayer::GlobalStats;

    BinaryTreeMF() = default;

    NextLayer& next_layer() noexcept { return *this; }
    const NextLayer& next_layer() const noexcept { return *this; }

    Stats& stats() noexcept { return stats_; }
    const Stats& stats() const noexcept { return stats_; }
    bool skip_insert() const noexcept { return skip_insert_; }

    const std::vector<uint32_t>& head() const noexcept { return head_; }
    const std::vector<uint32_t>& tree() const noexcept { return tree_; }
    uint32_t bt_mask() const noexcept { return bt_mask_; }

    void init(const MatchFinderConfig& cfg) {
        assert(Parser::parser_initialized());
        cfg.validate();
        stats_.reset(cfg);
        max_w_       = cfg.max_chain_len;
        skip_insert_ = cfg.skip_insert;
        if (max_w_ == 0) {
            head_.clear();
            tree_.clear();
            bt_mask_ = 0;
            return;
        }

        const size_t bufsize = Parser::bufsize_;
        assert(Parser::buf_ != nullptr || bufsize == 0);

        head_.assign(uint64_t{1} << cfg.hash_bits, INVALID_POS);
        const uint64_t bt_size = (cfg.dictsize >= bufsize)
                                     ? std::max<uint64_t>(1, bufsize)
                                     : next_pow2(cfg.dictsize);
        tree_.assign(bt_size * 2, INVALID_POS);
        bt_mask_ = (cfg.dictsize >= bufsize) ? 0xFFFFFFFFu : static_cast<uint32_t>(bt_size - 1);

        hash_mask_  = (cfg.min_match_len >= WORD_BYTES) ? ~0ULL : ((1ULL << (cfg.min_match_len * 8)) - 1ULL);
        hash_const_ = cfg.hash_const;
        hash_shift_ = 64u - cfg.hash_bits;

        min_match_len_  = cfg.min_match_len;
        max_match_len_  = cfg.max_match_len;
        skip_match_len_ = cfg.skip_match_len ? cfg.skip_match_len : cfg.max_match_len;
        dictsize_       = cfg.dictsize;
    }

    void on_begin() noexcept {
        NextLayer::on_begin();
    }

    void on_end() noexcept {
        NextLayer::on_end();
    }

    // Runs the nested match finder first, then searches the current position,
    // emits Pareto matches to stats and parser, and inserts curpos as the new BST root.
    uint32_t on_position(uint32_t curpos) noexcept {
        NextLayer::on_position(curpos);
        if (max_w_ == 0) return 0;

        stats_.on_position_begin(curpos);

        const uint8_t* const buf     = Parser::buf_;
        const uint8_t* const cur_ptr = buf + curpos;
        const uint64_t x             = load_u64(cur_ptr) & hash_mask_;
        const size_t h               = static_cast<size_t>((x * hash_const_) >> hash_shift_);

        uint32_t match_pos = head_[h];
        head_[h]           = curpos;

        const size_t cur_base = static_cast<size_t>(curpos & bt_mask_) << 1;
        uint32_t* smaller_ptr = &tree_[cur_base + 0];
        uint32_t* larger_ptr  = &tree_[cur_base + 1];

        uint32_t best_match_len = min_match_len_ - 1;
        uint32_t skip_len       = 0;
        bool     spliced        = false;

        for (uint32_t step = 0; step < max_w_; ++step) {
            if (match_pos == INVALID_POS) {
                stats_.on_chain_terminated_empty(step, max_w_);
                break;
            }
            if (curpos - match_pos >= dictsize_) {
                stats_.on_chain_terminated_out_of_dict(step, max_w_);
                break;
            }

            const uint8_t* const cand_ptr = buf + match_pos;
            const uint32_t match_len      = count_match_len_le(cur_ptr, cand_ptr, max_match_len_);

            stats_.on_slot_in_dict(step, 0);
            stats_.on_candidate(step, 0);

            if (match_len > best_match_len) {
                best_match_len = match_len;
                stats_.on_match(curpos, match_pos, match_len, step);
                GlobalStats::on_match(curpos, match_pos, match_len);
                Parser::on_match(curpos, match_pos, match_len);

                if (match_len >= skip_match_len_) {
                    skip_len = match_len;
                }
            } else {
                stats_.on_candidate_rejected(match_len, min_match_len_);
            }

            const size_t match_base = static_cast<size_t>(match_pos & bt_mask_) << 1;

            // When the match reaches max_match_len_ (no differing byte exists within
            // max_match_len_) or the skip threshold, splice match_pos out of the tree
            // and adopt both of its subtrees.
            if (skip_len != 0 || match_len == max_match_len_) {
                *smaller_ptr = tree_[match_base + 0];
                *larger_ptr  = tree_[match_base + 1];
                spliced      = true;
                break;
            }

            if (cand_ptr[match_len] < cur_ptr[match_len]) {
                *smaller_ptr = match_pos;
                smaller_ptr  = &tree_[match_base + 1];
                match_pos    = *smaller_ptr;
            } else {
                *larger_ptr  = match_pos;
                larger_ptr   = &tree_[match_base + 0];
                match_pos    = *larger_ptr;
            }
        }

        if (!spliced) {
            *smaller_ptr = INVALID_POS;
            *larger_ptr  = INVALID_POS;
        }

        stats_.on_position_end();
        return skip_len;
    }

    // Inserts [from, to) into the binary tree without emitting matches.
    void insert_span(uint32_t from, uint32_t to) noexcept {
        NextLayer::insert_span(from, to);
        if (!skip_insert_ || max_w_ == 0 || to <= from) return;

        stats_.positions_inserted_only += (to - from);
        for (uint32_t pos = from; pos < to; ++pos) {
            insert_only(pos);
        }
    }

private:
    void insert_only(uint32_t curpos) noexcept {
        const uint8_t* const buf     = Parser::buf_;
        const uint8_t* const cur_ptr = buf + curpos;
        const uint64_t x             = load_u64(cur_ptr) & hash_mask_;
        const size_t h               = static_cast<size_t>((x * hash_const_) >> hash_shift_);

        uint32_t match_pos = head_[h];
        head_[h]           = curpos;

        const size_t cur_base = static_cast<size_t>(curpos & bt_mask_) << 1;
        uint32_t* smaller_ptr = &tree_[cur_base + 0];
        uint32_t* larger_ptr  = &tree_[cur_base + 1];
        bool spliced          = false;

        for (uint32_t step = 0; step < max_w_; ++step) {
            if (match_pos == INVALID_POS || curpos - match_pos >= dictsize_) {
                break;
            }

            const uint8_t* const cand_ptr = buf + match_pos;
            const uint32_t match_len      = count_match_len_le(cur_ptr, cand_ptr, max_match_len_);
            const size_t match_base       = static_cast<size_t>(match_pos & bt_mask_) << 1;

            if (match_len == max_match_len_) {
                *smaller_ptr = tree_[match_base + 0];
                *larger_ptr  = tree_[match_base + 1];
                spliced      = true;
                break;
            }

            if (cand_ptr[match_len] < cur_ptr[match_len]) {
                *smaller_ptr = match_pos;
                smaller_ptr  = &tree_[match_base + 1];
                match_pos    = *smaller_ptr;
            } else {
                *larger_ptr  = match_pos;
                larger_ptr   = &tree_[match_base + 0];
                match_pos    = *larger_ptr;
            }
        }

        if (!spliced) {
            *smaller_ptr = INVALID_POS;
            *larger_ptr  = INVALID_POS;
        }
    }

    Stats stats_;
    bool  skip_insert_ = true;

    std::vector<uint32_t> head_;
    std::vector<uint32_t> tree_;
    uint32_t bt_mask_ = 0;

    uint64_t hash_mask_  = 0;
    uint64_t hash_const_ = 0;
    uint32_t hash_shift_ = 0;

    uint32_t min_match_len_  = 0;
    uint32_t max_match_len_  = 0;
    uint32_t skip_match_len_ = 0;
    uint32_t dictsize_       = 0;
    uint32_t max_w_          = 0;
};

// ============================================================================
// Outer loop: walks positions, drives the parser and handles skip spans.
// Contract: buf must contain at least bufsize + cfg.overrun readable bytes,
// with deterministic padding in the trailing cfg.overrun bytes.
// ============================================================================

template <class MF>
void find_matches_reference(MF& mf) noexcept {
    const uint32_t limit = mf.buf_size();

    mf.on_begin();
    for (uint32_t curpos = 0; curpos < limit; ++curpos) {
        const uint32_t skip_len = mf.on_position(curpos);

        // Advance over the matched span. Every layer decides individually via its
        // own skip_insert_ flag whether skipped positions are inserted into its
        // chain (no search, no match callbacks) or dropped entirely.
        if (skip_len != 0) {
            const uint64_t next_pos = static_cast<uint64_t>(curpos) + skip_len;
            const uint32_t stop     = static_cast<uint32_t>(next_pos < limit ? next_pos : limit);

            mf.insert_span(curpos + 1, stop);

            if (next_pos >= limit) {
                break;
            }
            curpos = stop - 1; // ++curpos lands on next_pos
        }
    }
    mf.on_end();
}

} // namespace lz::engine
