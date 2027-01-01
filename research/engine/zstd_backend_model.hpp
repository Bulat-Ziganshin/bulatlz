// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#include "bits.hpp"
#include "encoder.hpp"
#include "zstd_block_encoder.hpp"

namespace lz::engine {

/*
 * PriceModel + incremental block-level RFC 8878 Zstandard bitstream sink compatible
 * with lz::engine::OptimalParser.
 *
 * - Uses lz::engine::ZstdPriceModel for all DP price queries so parsed tokens are bit-for-bit
 *   identical to the pure ZstdPriceModel estimator (-zstd without -o).
 * - Encodes each block immediately inside end_block() via ZstdBlockEncoder (extracted
 *   libzstd Huffman + FSE entropy core in lib/3rd-party/libzstd/), using ~1.15 MB fixed RAM
 *   with zero full-file sequence buffer and zero internal input window buffer.
 */
class ZstdBackendModel {
public:
    static constexpr uint32_t BIT_SCALE      = ZstdPriceModel::BIT_SCALE;
    static constexpr uint32_t MAX_BLOCK_SIZE = static_cast<uint32_t>(BZS_MAX_BLOCK_SIZE);
    static constexpr uint32_t MIN_MATCH_LEN  = static_cast<uint32_t>(BZS_MIN_MATCH_LEN);
    static constexpr uint32_t MAX_WINDOW_LOG = static_cast<uint32_t>(BZS_MAX_WINDOW_LOG);
    static constexpr uint32_t MIN_WINDOW_LOG = static_cast<uint32_t>(BZS_MIN_WINDOW_LOG);

    /* Called automatically by OptimalParser::init_parser() */
    void init(uint32_t min_match_len, uint32_t max_match_len, double freq_divisor = 2.0) {
        price_model_.init(min_match_len, max_match_len, freq_divisor);
        compressed_size_ = 0;
    }

    /*
     * Configures the incremental Zstd bitstream encoder before find_matches_reference() runs
     * (mirrors DeflateBackendModel::init(block_size, dst, dst_cap)).
     */
    bool init_stream(uint32_t max_block_size,
                     uint32_t window_log,
                     uint32_t min_match_len,
                     uint64_t pledged_src_size,
                     uint8_t* dst,
                     size_t dst_cap,
                     bool validate_sequences = false) {
        compressed_size_ = 0;
        const uint32_t clamped_block = std::min(max_block_size, MAX_BLOCK_SIZE);
        const uint32_t min_wlog_for_block = window_log_for_dict(
            (pledged_src_size != BZS_CONTENT_SIZE_UNKNOWN)
                ? static_cast<uint32_t>(std::min<uint64_t>(pledged_src_size, clamped_block))
                : clamped_block);
        const uint32_t eff_wlog = std::clamp<uint32_t>(
            std::max(window_log, min_wlog_for_block), MIN_WINDOW_LOG, MAX_WINDOW_LOG);
        return encoder_.init(clamped_block, eff_wlog, min_match_len,
                             pledged_src_size, dst, dst_cap, validate_sequences);
    }

    /* Hot price queries for OptimalParser::on_position / on_match */

    inline uint32_t lit_price(uint8_t b) const noexcept {
        return price_model_.lit_price(b);
    }

    inline uint32_t ll_price(uint32_t ll) const noexcept {
        return price_model_.ll_price(ll);
    }

    inline uint32_t len_price(uint32_t len) const noexcept {
        return price_model_.len_price(len);
    }

    inline uint32_t dist_price(uint32_t dist) const noexcept {
        return price_model_.dist_price(dist);
    }

    /* Block lifecycle called from OptimalParser::end_block() / walk_optimal_path() */

    void begin_block(const uint8_t* src, uint32_t len) noexcept {
        assert(len <= MAX_BLOCK_SIZE);
        encoder_.begin_block(src, len);
        price_model_.begin_block(src, len);
    }

    inline void on_literal(uint8_t b) noexcept {
        encoder_.emit_literal(b);
        price_model_.on_literal(b);
    }

    inline void on_match(uint32_t len, uint32_t dist) {
        encoder_.emit_match(len, dist);
        price_model_.on_match(len, dist);
    }

    void end_block(bool is_final) noexcept {
        (void)encoder_.end_block(is_final);
        price_model_.end_block(is_final);
    }

    void encode_empty_stream() noexcept {
        (void)encoder_.encode_empty_frame();
        price_model_.encode_empty_stream();
    }

    size_t finish() noexcept {
        compressed_size_ = encoder_.finish_stream();
        return compressed_size_;
    }

    static size_t compress_bound(size_t src_size, uint32_t block_size) noexcept {
        return bzs_compress_bound(src_size, block_size);
    }

    // RFC 8878 requires blockSize <= MIN(windowSize, 128 KiB), so windowLog must cover both
    // the match-finder dictionary and the block size.
    static uint32_t window_log_for_dict(uint32_t max_dictsize, uint32_t block_size = 0u) noexcept {
        const uint32_t need = std::max(max_dictsize, block_size);
        if (need <= (1u << MIN_WINDOW_LOG)) {
            return MIN_WINDOW_LOG;
        }
        const uint64_t pow2 = next_pow2(static_cast<uint64_t>(need));
        const uint32_t wlog = ctz64(pow2);
        return std::clamp<uint32_t>(wlog, MIN_WINDOW_LOG, MAX_WINDOW_LOG);
    }

    bool        has_error()       const noexcept { return encoder_.has_error(); }
    const char* error_message()   const noexcept { return encoder_.error_message(); }
    size_t      compressed_size() const noexcept { return compressed_size_; }

    uint64_t total_price()    const noexcept { return price_model_.total_price(); }
    double   total_bits()     const noexcept { return price_model_.total_bits(); }
    double   total_bytes()    const noexcept { return price_model_.total_bytes(); }
    uint64_t total_literals() const noexcept { return price_model_.total_literals(); }
    uint64_t total_matches()  const noexcept { return price_model_.total_matches(); }
    uint64_t total_blocks()   const noexcept { return price_model_.total_blocks(); }
    uint32_t min_match_len()  const noexcept { return price_model_.min_match_len(); }
    uint32_t max_match_len()  const noexcept { return price_model_.max_match_len(); }
    double   freq_divisor()   const noexcept { return price_model_.freq_divisor(); }

    const ZstdPriceModel& price_model() const noexcept { return price_model_; }

private:
    ZstdPriceModel                        price_model_;
    ZstdBlockEncoder encoder_;
    size_t                  compressed_size_ = 0;
};

} // namespace lz::engine
