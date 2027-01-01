// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "deflate_block_encoder.hpp"

namespace lz::engine {

/*
 * PriceModel + real DEFLATE bitstream sink compatible with lz::engine::OptimalParser.
 *
 * - Block 0 uses RFC 1951 Static Huffman bit lengths as initial prices.
 * - Subsequent blocks use the exact canonical Huffman lengths produced
 *   by the previous block (or previous DP pass in iterative mode).
 * - Length 258 automatically maps to slot 28 with 0 extra bits via bdf_length_slot[].
 */
class DeflateBackendModel {
public:
    static constexpr uint32_t BIT_SCALE       = 256u;
    static constexpr uint32_t UNUSED_SYM_BITS = 15u; /* Penalty for unused symbols (len == 0) */

    void init(uint32_t max_block_size, uint8_t* dst, size_t dst_cap) {
        encoder_.init(max_block_size);
        encoder_.begin_stream(dst, dst_cap);
        total_literals_  = 0;
        total_matches_   = 0;
        total_blocks_    = 0;
        compressed_size_ = 0;
        init_static_prices();
    }

    /* Hot price queries for OptimalParser::on_position / on_match */

    inline uint32_t lit_price(uint8_t b) const noexcept {
        return lit_prices_[b];
    }

    inline uint32_t len_price(uint32_t len) const noexcept {
        assert(len >= BDF_MIN_MATCH_LEN && len <= BDF_MAX_MATCH_LEN);
        return len_prices_[len];
    }

    inline uint32_t dist_price(uint32_t dist) const noexcept {
        assert(dist >= 1u && dist <= BDF_MAX_MATCH_OFFSET);
        return dist_slot_prices_[bdf_get_offset_slot(dist)];
    }

    /* Block lifecycle called from OptimalParser::end_block() / walk_optimal_path() */

    void begin_block(const uint8_t* src, uint32_t len) noexcept {
        encoder_.begin_block(src, len);
    }

    inline void on_literal(uint8_t b) noexcept {
        encoder_.emit_literal(b);
        ++total_literals_;
    }

    inline void on_match(uint32_t len, uint32_t dist) noexcept {
        encoder_.emit_match(len, dist);
        ++total_matches_;
    }

    void end_block(bool is_final) noexcept {
        const bdf_lens& lens = encoder_.end_block(is_final);
        ++total_blocks_;
        if (!is_final) {
            rebuild_prices_from_huffman(lens);
        }
    }

    void encode_empty_stream() noexcept {
        encoder_.encode_empty_final_block();
        ++total_blocks_;
    }

    size_t finish() noexcept {
        compressed_size_ = encoder_.finish_stream();
        return compressed_size_;
    }

    static size_t compress_bound(size_t src_size, uint32_t block_size) noexcept {
        const size_t base = bdf_compress_bound(src_size);
        if (base == 0u) {
            return 0u;
        }
        const size_t eff_block  = (block_size != 0u) ? static_cast<size_t>(block_size) : (size_t{128} << 10);
        const size_t est_blocks = (src_size > 0u) ? (((src_size - 1u) / eff_block) + 1u) : size_t{1};
        if (est_blocks > (std::numeric_limits<size_t>::max() - base) / size_t{6}) {
            return 0u;
        }
        return base + est_blocks * size_t{6};
    }

    bool     overflow()        const noexcept { return encoder_.overflow(); }
    size_t   compressed_size() const noexcept { return compressed_size_; }
    uint64_t total_literals()  const noexcept { return total_literals_; }
    uint64_t total_matches()   const noexcept { return total_matches_; }
    uint64_t total_blocks()    const noexcept { return total_blocks_; }

    /* Allows iterative multi-pass DP to refresh prices without emitting bits */
    void update_prices_from_lens(const bdf_lens& lens) noexcept {
        rebuild_prices_from_huffman(lens);
    }

private:
    void rebuild_prices_from_huffman(const bdf_lens& lens) noexcept {
        auto sym_cost = [](uint8_t l) noexcept -> uint32_t {
            return (l != 0u ? static_cast<uint32_t>(l) : UNUSED_SYM_BITS) * BIT_SCALE;
        };

        for (uint32_t i = 0; i < 256u; ++i) {
            lit_prices_[i] = sym_cost(lens.litlen[i]);
        }
        /* Correctly handles len == 258 (slot 28, extra_bits == 0) */
        for (uint32_t len = BDF_MIN_MATCH_LEN; len <= BDF_MAX_MATCH_LEN; ++len) {
            const uint8_t slot = bdf_length_slot[len];
            len_prices_[len] = sym_cost(lens.litlen[257u + slot])
                             + static_cast<uint32_t>(bdf_extra_length_bits[slot]) * BIT_SCALE;
        }
        for (uint32_t slot = 0; slot < 30u; ++slot) {
            dist_slot_prices_[slot] = sym_cost(lens.offset[slot])
                                    + static_cast<uint32_t>(bdf_extra_offset_bits[slot]) * BIT_SCALE;
        }
    }

    void init_static_prices() noexcept {
        bdf_lens static_lens{};
        for (int i = 0;   i <= 143; ++i) static_lens.litlen[i] = 8;
        for (int i = 144; i <= 255; ++i) static_lens.litlen[i] = 9;
        for (int i = 256; i <= 279; ++i) static_lens.litlen[i] = 7;
        for (int i = 280; i <= 287; ++i) static_lens.litlen[i] = 8;
        for (int i = 0;   i < 30;   ++i) static_lens.offset[i] = 5;
        rebuild_prices_from_huffman(static_lens);
    }

    DeflateBlockEncoder encoder_;
    uint32_t lit_prices_[256]{};
    uint32_t len_prices_[BDF_MAX_MATCH_LEN + 1]{};
    uint32_t dist_slot_prices_[32]{};

    uint64_t total_literals_  = 0;
    uint64_t total_matches_   = 0;
    uint64_t total_blocks_    = 0;
    size_t   compressed_size_ = 0;
};

} // namespace lz::engine
