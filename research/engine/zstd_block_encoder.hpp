// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "lib/3rd-party/libzstd/zstd_backend_c.h"

namespace lz::engine {

/*
 * Incremental block-level RFC 8878 Zstandard encoder wrapping lib/3rd-party/libzstd/.
 *
 * Pre-allocates a single-block sequence buffer (<= max_block_size / 3 + 1 entries,
 * ~512 KiB max) and persistent inter-block entropy state (~632 KiB fixed).
 * Never requires the entire input file or full-file sequence list in memory.
 */
class ZstdBlockEncoder {
public:
    ZstdBlockEncoder()
        : state_(bzs_state_create(), &bzs_state_destroy) {}

    bool valid() const noexcept { return state_ != nullptr; }

    /*
     * Mode A (stream buffer): configures a frame writing sequentially into dst[0 .. dst_cap),
     * mirroring DeflateBlockEncoder::init() + begin_stream().
     */
    bool init(uint32_t max_block_size,
              uint32_t window_log,
              uint32_t min_match_len,
              uint64_t pledged_src_size,
              uint8_t* dst,
              size_t dst_cap,
              bool validate_sequences = false,
              int strategy = BZS_DEFAULT_STRATEGY,
              bool content_checksum = false) {
        assert(max_block_size >= 1u && max_block_size <= BZS_MAX_BLOCK_SIZE);
        max_block_size_     = max_block_size;
        min_match_len_      = std::max<uint32_t>(min_match_len, BZS_MIN_MATCH_LEN);
        validate_sequences_ = validate_sequences;
        dst_                = dst;
        dst_cap_            = dst_cap;
        dst_pos_            = 0;
        src_block_          = nullptr;
        block_len_          = 0;
        cur_litlen_         = 0;

        seqs_.clear();
        seqs_.reserve(static_cast<size_t>(max_block_size) / BZS_MIN_MATCH_LEN + 2u);

        if (!state_) {
            return false;
        }
        return bzs_begin_frame(state_.get(), window_log, pledged_src_size, strategy, content_checksum) == 0;
    }

    /*
     * Mode B (standalone block streaming): initializes frame state without binding a
     * monolithic destination buffer; caller supplies an output buffer per block via
     * encode_block_to() or encode_empty_frame_to().
     */
    bool init_frame(uint32_t window_log,
                    uint32_t min_match_len,
                    uint64_t pledged_src_size = BZS_CONTENT_SIZE_UNKNOWN,
                    bool validate_sequences = false,
                    int strategy = BZS_DEFAULT_STRATEGY,
                    bool content_checksum = false) {
        max_block_size_     = BZS_MAX_BLOCK_SIZE;
        min_match_len_      = std::max<uint32_t>(min_match_len, BZS_MIN_MATCH_LEN);
        validate_sequences_ = validate_sequences;
        dst_                = nullptr;
        dst_cap_            = 0;
        dst_pos_            = 0;
        src_block_          = nullptr;
        block_len_          = 0;
        cur_litlen_         = 0;
        seqs_.clear();

        if (!state_) {
            return false;
        }
        return bzs_begin_frame(state_.get(), window_log, pledged_src_size, strategy, content_checksum) == 0;
    }

    /* --- Mode A: incremental token emission (for OptimalParser::walk_optimal_path) --- */

    void begin_block(const uint8_t* src_block, uint32_t block_len) noexcept {
        assert(block_len <= max_block_size_);
        src_block_  = src_block;
        block_len_  = block_len;
        cur_litlen_ = 0;
        seqs_.clear();
    }

    inline void emit_literal(uint8_t) noexcept {
        ++cur_litlen_;
    }

    inline void emit_match(uint32_t len, uint32_t offset) {
        assert(len >= BZS_MIN_MATCH_LEN);
        assert(offset >= 1u);
        seqs_.push_back(bzs_sequence{cur_litlen_, len, offset});
        cur_litlen_ = 0;
    }

    /*
     * Immediately entropy-encodes the current block into dst_[dst_pos_ .. dst_cap_),
     * updating persistent inter-block Huffman/FSE tables and clearing the per-block
     * sequence vector for reuse.
     */
    size_t end_block(bool is_final) noexcept {
        if (!state_ || bzs_has_error(state_.get())) {
            seqs_.clear();
            cur_litlen_ = 0;
            return 0;
        }
        const size_t written = bzs_encode_block(
            state_.get(),
            dst_ ? (dst_ + dst_pos_) : nullptr,
            dst_cap_ - dst_pos_,
            src_block_,
            block_len_,
            seqs_.data(),
            seqs_.size(),
            cur_litlen_,
            min_match_len_,
            is_final,
            validate_sequences_);
        seqs_.clear();
        cur_litlen_ = 0;
        if (written == 0) {
            return 0;
        }
        dst_pos_ += written;
        return written;
    }

    size_t encode_empty_frame() noexcept {
        if (!state_ || bzs_has_error(state_.get())) {
            return 0;
        }
        const size_t written = bzs_encode_empty_frame(
            state_.get(),
            dst_ ? (dst_ + dst_pos_) : nullptr,
            dst_cap_ - dst_pos_);
        if (written == 0) {
            return 0;
        }
        dst_pos_ += written;
        return written;
    }

    size_t finish_stream() const noexcept {
        if (!state_ || bzs_has_error(state_.get())) {
            return 0;
        }
        return dst_pos_;
    }

    /* --- Mode B: standalone block encoding into an arbitrary caller buffer --- */

    size_t encode_block_to(uint8_t* block_dst,
                           size_t block_dst_cap,
                           const uint8_t* src_block,
                           uint32_t block_len,
                           const bzs_sequence* seqs,
                           size_t num_seqs,
                           uint32_t last_lit_len,
                           bool is_final) noexcept {
        if (!state_ || bzs_has_error(state_.get())) {
            return 0;
        }
        const size_t written = bzs_encode_block(
            state_.get(),
            block_dst,
            block_dst_cap,
            src_block,
            block_len,
            seqs,
            num_seqs,
            last_lit_len,
            min_match_len_,
            is_final,
            validate_sequences_);
        dst_pos_ += written;
        return written;
    }

    size_t encode_empty_frame_to(uint8_t* block_dst, size_t block_dst_cap) noexcept {
        if (!state_ || bzs_has_error(state_.get())) {
            return 0;
        }
        const size_t written = bzs_encode_empty_frame(state_.get(), block_dst, block_dst_cap);
        dst_pos_ += written;
        return written;
    }

    bool has_error() const noexcept {
        return !state_ || bzs_has_error(state_.get());
    }

    const char* error_message() const noexcept {
        return bzs_error_message(state_.get());
    }

    size_t compressed_size() const noexcept {
        return has_error() ? 0 : dst_pos_;
    }

private:
    std::unique_ptr<bzs_state, decltype(&bzs_state_destroy)> state_;
    std::vector<bzs_sequence> seqs_;
    uint8_t*                  dst_                = nullptr;
    size_t                    dst_cap_            = 0;
    size_t                    dst_pos_            = 0;
    const uint8_t*            src_block_          = nullptr;
    uint32_t                  block_len_          = 0;
    uint32_t                  max_block_size_     = BZS_MAX_BLOCK_SIZE;
    uint32_t                  min_match_len_      = BZS_MIN_MATCH_LEN;
    uint32_t                  cur_litlen_         = 0;
    bool                      validate_sequences_ = false;
};

} // namespace lz::engine
