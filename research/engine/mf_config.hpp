// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace lz::engine {

inline constexpr uint32_t WORD_BYTES = sizeof(uint64_t);

inline constexpr uint32_t overrun_for(uint32_t max_match_len) noexcept {
    return max_match_len + WORD_BYTES;
}

struct MatchFinderConfig {
    uint32_t min_match_len  = 5;         // N (1 <= N <= WORD_BYTES)
    uint32_t max_match_len  = 256;       // min_match_len <= max_match_len
    uint32_t tag_size       = 4;         // Tag size in bytes (0 <= tag_size <= WORD_BYTES)
    uint32_t overrun        = overrun_for(256); // Max read/write lookahead past buffer/block end
    uint32_t dictsize       = 16u << 20; // Dictionary size (prev array size is rounded up to power of 2)
    uint32_t hash_bits      = 18;        // head array size = 1ULL << hash_bits
    uint32_t max_chain_len  = 8;         // W: max number of hash chain links / tree depth to inspect
    uint32_t skip_match_len = 0;         // S: skip the span of a match this long (CLI maps 0 to max_match_len)
    bool     skip_insert    = true;      // Insert the skipped span into the chain/tree instead of dropping it
    bool     binary_tree    = false;     // Use binary search tree match finder instead of hash chain
    uint64_t hash_const     = 0x9E3779B97F4A7C15ULL;

    void validate() const {
        assert(max_match_len <= std::numeric_limits<uint32_t>::max() - WORD_BYTES);
        assert(min_match_len >= 1 && min_match_len <= WORD_BYTES);
        assert(min_match_len <= max_match_len);
        assert(tag_size <= WORD_BYTES);
        assert(overrun >= overrun_for(max_match_len));
        assert(dictsize >= 1);
        if (max_chain_len > 0) {
            assert(hash_bits >= 1 && hash_bits <= 32);
        }
    }
};

} // namespace lz::engine
