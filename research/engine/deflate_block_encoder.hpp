// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "lib/3rd-party/libdeflate/deflate_backend_c.h"

namespace lz::engine {

struct Sequence {
    uint32_t lit_len;
    uint16_t match_len; /* 0 for trailing literals sentinel */
    uint16_t offset;    /* 1 .. 32768 */
};

class DeflateBlockEncoder {
public:
    DeflateBlockEncoder()
        : state_(bdf_state_create(), &bdf_state_destroy) {}

    bool valid() const noexcept { return state_ != nullptr; }

    /*
     * Pre-allocates the sequence buffer once for max_block_size (recommended 32-128 KiB).
     * Worst-case sequence count: all matches of length 3 -> max_block_size / 3 + 1.
     */
    void init(uint32_t max_block_size) {
        assert(max_block_size <= BDF_SEQ_LITRUNLEN_MASK);
        max_block_size_ = max_block_size;
        seqs_.reserve(static_cast<size_t>(max_block_size) / BDF_MIN_MATCH_LEN + 2u);
    }

    void begin_stream(uint8_t* dst, size_t dst_cap) noexcept {
        bdf_bitstream_init(&os_, dst, dst_cap);
    }

    /* --- Mode A: incremental token emission (for OptimalParser::walk_optimal_path) --- */

    void begin_block(const uint8_t* src_block, uint32_t block_len) noexcept {
        assert(block_len <= max_block_size_);
        src_block_  = src_block;
        block_len_  = block_len;
        cur_litrun_ = 0;
        seqs_.clear();
        std::memset(&freqs_, 0, sizeof(freqs_));
    }

    inline void emit_literal(uint8_t byte) noexcept {
        ++freqs_.litlen[byte];
        ++cur_litrun_;
    }

    inline void emit_match(uint32_t len, uint32_t offset) noexcept {
        assert(len >= BDF_MIN_MATCH_LEN && len <= BDF_MAX_MATCH_LEN);
        assert(offset >= 1u && offset <= BDF_MAX_MATCH_OFFSET);

        const uint16_t off_slot = bdf_get_offset_slot(offset);
        ++freqs_.litlen[257u + bdf_length_slot[len]];
        ++freqs_.offset[off_slot];

        seqs_.push_back(bdf_sequence{
            (len << BDF_SEQ_LENGTH_SHIFT) | cur_litrun_,
            static_cast<uint16_t>(offset),
            off_slot
        });
        cur_litrun_ = 0;
    }

    /*
     * Closes the block, emits Dynamic / Static / Stored block into the bitstream,
     * and returns the resulting canonical Huffman lengths for pricing feedback.
     */
    const bdf_lens& end_block(bool is_final) noexcept {
        /* Mandatory sequence terminator + EOB symbol (256) */
        seqs_.push_back(bdf_sequence{cur_litrun_, 0u, 0u});
        freqs_.litlen[256] = 1u;

        bdf_flush_block(state_.get(), &os_, src_block_, block_len_,
                        seqs_.data(), &freqs_, is_final, &last_lens_);
        return last_lens_;
    }

    /* --- Mode B: batch sequence input (ZSTD_compressSequences-style) --- */

    const bdf_lens& encode_block(const uint8_t* src_block, uint32_t block_len,
                                 const Sequence* in_seqs, size_t n_seqs,
                                 bool is_final) noexcept {
        begin_block(src_block, block_len);
        const uint8_t* p = src_block;
        for (size_t i = 0; i < n_seqs; ++i) {
            const Sequence& s = in_seqs[i];
            for (uint32_t k = 0; k < s.lit_len; ++k) {
                ++freqs_.litlen[p[k]];
            }
            p += s.lit_len;
            cur_litrun_ += s.lit_len;
            if (s.match_len != 0) {
                emit_match(s.match_len, s.offset);
                p += s.match_len;
            }
        }
        assert(static_cast<uint32_t>(p - src_block) == block_len);
        return end_block(is_final);
    }

    /* Convenience helper for encoding a 0-byte input as a single valid empty final block */
    void encode_empty_final_block() noexcept {
        begin_block(nullptr, 0u);
        (void)end_block(true);
    }

    size_t finish_stream() noexcept {
        return bdf_bitstream_finish(&os_);
    }

    bool overflow() const noexcept { return os_.overflow; }

private:
    std::unique_ptr<bdf_state, decltype(&bdf_state_destroy)> state_;
    bdf_bitstream             os_{};
    bdf_freqs                 freqs_{};
    bdf_lens                  last_lens_{};
    std::vector<bdf_sequence> seqs_;
    const uint8_t*            src_block_      = nullptr;
    uint32_t                  block_len_      = 0;
    uint32_t                  max_block_size_ = 0;
    uint32_t                  cur_litrun_     = 0;
};

} // namespace lz::engine
