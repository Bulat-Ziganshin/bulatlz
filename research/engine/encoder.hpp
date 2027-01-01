// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

// Reference encoder-side cost model: Tornado-style adaptive prices over
// extended Deflate length and distance slots. The optimal parser queries it
// during forward DP and reports every chosen token back so the price tables
// track the data seen so far.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bits.hpp"
#include "lib/common/bits.h"

namespace lz::engine {

// ============================================================================
// PriceModel: Tornado-style adaptive pricing over extended Deflate slots
// ============================================================================

class DeflatePriceModel {
public:
    static constexpr uint32_t BIT_SCALE         = 256; // 1 bit = 256 price units
    static constexpr uint32_t NUM_LIT_SYMS      = 256;
    static constexpr uint32_t UPDATE_PRICES_SYM = 256;
    static constexpr uint32_t LEN_SLOT_BASE     = 257;
    static constexpr uint32_t MAX_DIST_SLOTS    = 64;  // Covers dist in [1 .. 2^32 - 1]

    DeflatePriceModel(
        uint32_t min_match_len = 5,
        uint32_t max_match_len = 256,
        double freq_divisor = 2.0)
    {
        init(min_match_len, max_match_len, freq_divisor);
    }

    template <typename Config>
    explicit DeflatePriceModel(const Config& cfg) {
        init(cfg.min_match_len, cfg.max_match_len, cfg.freq_divisor);
    }

    void init(uint32_t min_match_len, uint32_t max_match_len, double freq_divisor = 2.0) {
        assert(min_match_len >= 1 && min_match_len <= max_match_len);
        assert(freq_divisor >= 1.0);

        min_match_len_ = min_match_len;
        max_match_len_ = max_match_len;
        freq_divisor_  = freq_divisor;
        total_price_   = 0;
        total_lits_    = 0;
        total_matches_ = 0;
        total_blocks_  = 0;

        // Determine number of length slots for [min_match_len .. max_match_len]
        uint32_t max_len_slot  = 0;
        uint32_t max_len_ebits = 0;
        get_len_code(max_match_len - min_match_len, max_len_slot, max_len_ebits);
        num_len_slots_   = max_len_slot + 1;
        num_litlen_syms_ = LEN_SLOT_BASE + num_len_slots_;

        // Precompute length -> slot mapping
        len_to_slot_.assign(max_match_len + 1, 0u);
        len_prices_.assign(max_match_len + 1, 0u);

        for (uint32_t len = min_match_len; len <= max_match_len; ++len) {
            uint32_t slot       = 0;
            uint32_t extra_bits = 0;
            get_len_code(len - min_match_len, slot, extra_bits);
            len_to_slot_[len] = slot;
        }

        // Seed initial frequency distribution (uniform literals, linearly decaying length/dist slots)
        litlen_freq_.assign(num_litlen_syms_, 0u);
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            litlen_freq_[i] = 4u;
        }
        litlen_freq_[UPDATE_PRICES_SYM] = 1u;
        for (uint32_t slot = 0; slot < num_len_slots_; ++slot) {
            litlen_freq_[LEN_SLOT_BASE + slot] = num_len_slots_ - slot;
        }

        for (uint32_t slot = 0; slot < MAX_DIST_SLOTS; ++slot) {
            dist_freq_[slot] = MAX_DIST_SLOTS - slot;
        }

        // Compute initial price tables using the standard price calculator
        rebuild_prices();
    }

    // Maps 0-based length offset (l = len - min_match_len) to (slot, extra_bits)
    static inline void get_len_code(uint32_t l, uint32_t& slot, uint32_t& extra_bits) noexcept {
        if (l < 8) {
            slot       = l;
            extra_bits = 0;
            return;
        }
        const uint32_t ebits = 29u - clz32(l); // floor(log2(l)) - 2
        slot       = (ebits << 2) + ((l >> ebits) & 3u) + 4u;
        extra_bits = ebits;
    }

    // Maps 1-based distance (1 <= dist <= 0xFFFFFFFF) to distance slot (0 .. 63)
    static inline uint32_t get_dist_slot(uint32_t dist) noexcept {
        assert(dist >= 1);
        const uint32_t d = dist - 1;
        if (d < 4) {
            return d;
        }
        const uint32_t ebits = 30u - clz32(d); // floor(log2(d)) - 1, in [1 .. 30]
        return (ebits << 1) + ((d >> ebits) & 1u) + 2u;
    }

    static inline uint32_t len_slot_extra_bits(uint32_t slot) noexcept {
        return (slot < 8) ? 0u : ((slot >> 2) - 1u);
    }

    static inline uint32_t dist_slot_extra_bits(uint32_t slot) noexcept {
        return (slot < 4) ? 0u : ((slot >> 1) - 1u);
    }

    // --- Price queries used during Forward DP (uint32_t to keep L1 footprint small) ---

    inline uint32_t lit_price(uint8_t lit) const noexcept {
        return lit_prices_[lit];
    }

    inline uint32_t dist_price(uint32_t dist) const noexcept {
        const uint32_t slot = get_dist_slot(dist);
        assert(slot < MAX_DIST_SLOTS);
        return dist_slot_prices_[slot];
    }

    inline uint32_t len_price(uint32_t len) const noexcept {
        assert(len >= min_match_len_ && len <= max_match_len_);
        return len_prices_[len];
    }

    // --- Path encoding & Tornado-style price table update at block end ---

    inline void on_literal(uint8_t lit) noexcept {
        total_price_ += lit_prices_[lit];
        ++litlen_freq_[lit];
        ++total_lits_;
    }

    inline void on_match(uint32_t len, uint32_t dist) noexcept {
        assert(len >= min_match_len_ && len <= max_match_len_);
        const uint32_t dist_slot = get_dist_slot(dist);
        const uint32_t len_slot  = len_to_slot_[len];

        total_price_ += static_cast<uint64_t>(dist_slot_prices_[dist_slot]) + len_prices_[len];
        ++litlen_freq_[LEN_SLOT_BASE + len_slot];
        ++dist_freq_[dist_slot];
        ++total_matches_;
    }

    void begin_block([[maybe_unused]] const uint8_t* src,
                     [[maybe_unused]] uint32_t len) noexcept {}

    void end_block([[maybe_unused]] bool is_final) noexcept {
        update_prices();
    }

    void encode_empty_stream() noexcept {}

    void update_prices() noexcept {
        // Emit the Tornado-style "recalculate prices" symbol at the end of the block
        total_price_ += update_sym_price_;
        ++litlen_freq_[UPDATE_PRICES_SYM];
        ++total_blocks_;

        rebuild_prices();
    }

    // --- Accumulated file compression cost & stats ---

    uint64_t total_price() const noexcept { return total_price_; }
    double total_bits() const noexcept {
        return static_cast<double>(total_price_) / static_cast<double>(BIT_SCALE);
    }
    double total_bytes() const noexcept {
        return static_cast<double>(total_price_) / static_cast<double>(BIT_SCALE * 8u);
    }

    uint64_t total_literals() const noexcept { return total_lits_; }
    uint64_t total_matches() const noexcept { return total_matches_; }
    uint64_t total_blocks() const noexcept { return total_blocks_; }
    uint32_t update_sym_price() const noexcept { return update_sym_price_; }

    uint32_t min_match_len() const noexcept { return min_match_len_; }
    uint32_t max_match_len() const noexcept { return max_match_len_; }
    double freq_divisor() const noexcept { return freq_divisor_; }

private:
    static inline uint32_t calc_sym_price(uint32_t freq, uint64_t total) noexcept {
        const uint32_t eff_freq = std::max(freq, 1u);
        const double bits       = std::log2(static_cast<double>(total) / static_cast<double>(eff_freq));
        return static_cast<uint32_t>(bits * static_cast<double>(BIT_SCALE) + 0.5);
    }

    void rebuild_prices() noexcept {
        // 1. Compute 64-bit total effective frequencies (with Laplace floor >= 1)
        uint64_t total_litlen = 0;
        for (uint32_t s = 0; s < num_litlen_syms_; ++s) {
            total_litlen += std::max(litlen_freq_[s], 1u);
        }

        uint64_t total_dist = 0;
        for (uint32_t s = 0; s < MAX_DIST_SLOTS; ++s) {
            total_dist += std::max(dist_freq_[s], 1u);
        }

        // 2. Rebuild literal and control symbol prices
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            lit_prices_[i] = calc_sym_price(litlen_freq_[i], total_litlen);
        }
        update_sym_price_ = calc_sym_price(litlen_freq_[UPDATE_PRICES_SYM], total_litlen);

        // 3. Rebuild length prices (length slot price + extra bits)
        uint32_t prev_slot      = std::numeric_limits<uint32_t>::max();
        uint32_t cur_slot_price = 0;
        for (uint32_t len = min_match_len_; len <= max_match_len_; ++len) {
            const uint32_t slot = len_to_slot_[len];
            if (slot != prev_slot) {
                const uint32_t extra_bits = len_slot_extra_bits(slot);
                cur_slot_price = calc_sym_price(litlen_freq_[LEN_SLOT_BASE + slot], total_litlen)
                                 + extra_bits * BIT_SCALE;
                prev_slot = slot;
            }
            len_prices_[len] = cur_slot_price;
        }

        // 4. Rebuild distance slot prices (distance slot price + extra bits)
        for (uint32_t slot = 0; slot < MAX_DIST_SLOTS; ++slot) {
            const uint32_t extra_bits = dist_slot_extra_bits(slot);
            const uint32_t slot_price = calc_sym_price(dist_freq_[slot], total_dist);
            dist_slot_prices_[slot]   = slot_price + extra_bits * BIT_SCALE;
        }

        // 5. Decay integer frequencies by configured divisor and round to nearest uint32_t
        const double inv_div = 1.0 / freq_divisor_;
        for (uint32_t s = 0; s < num_litlen_syms_; ++s) {
            litlen_freq_[s] = static_cast<uint32_t>(
                static_cast<double>(litlen_freq_[s]) * inv_div + 0.5);
        }
        for (uint32_t s = 0; s < MAX_DIST_SLOTS; ++s) {
            dist_freq_[s] = static_cast<uint32_t>(
                static_cast<double>(dist_freq_[s]) * inv_div + 0.5);
        }
    }

    uint32_t min_match_len_   = 5;
    uint32_t max_match_len_   = 256;
    double   freq_divisor_    = 2.0;
    uint32_t num_len_slots_   = 0;
    uint32_t num_litlen_syms_ = 0;

    uint64_t total_price_     = 0;
    uint64_t total_lits_      = 0;
    uint64_t total_matches_   = 0;
    uint64_t total_blocks_    = 0;

    uint32_t lit_prices_[NUM_LIT_SYMS]{};
    uint32_t update_sym_price_ = 0;
    uint32_t dist_slot_prices_[MAX_DIST_SLOTS]{};
    std::vector<uint32_t> len_prices_;

    std::vector<uint32_t> len_to_slot_;

    std::vector<uint32_t> litlen_freq_;
    uint32_t dist_freq_[MAX_DIST_SLOTS]{};
};

// ============================================================================
// ZstdPriceModel: Adaptive 4-alphabet RFC 8878 Zstandard cost model (no repcodes)
// ============================================================================

class ZstdPriceModel {
public:
    static constexpr uint32_t BIT_SCALE        = 256u; // 1 bit = 256 price units (matches zstd_opt.c)
    static constexpr uint32_t NUM_LIT_SYMS     = 256u;
    static constexpr uint32_t NUM_LL_CODES     = 36u;  // RFC 8878 Table 6 (codes 0..35)
    static constexpr uint32_t NUM_ML_CODES     = 53u;  // RFC 8878 Table 7 (codes 0..52)
    static constexpr uint32_t NUM_OF_CODES     = 32u;  // Offset codes 0..31 (2..31 active without repcodes)
    static constexpr uint32_t MIN_MATCH_LEN    = 3u;
    static constexpr uint32_t SMALL_LL_LIMIT   = 64u;
    static constexpr uint32_t SMALL_ML_LIMIT   = 258u;

    // Max code bit caps: Huffman max depth 11; FSE tableLog 9/9/8 + unseen headroom
    static constexpr uint32_t MAX_LIT_BITS     = 11u;
    static constexpr uint32_t MAX_LL_BITS      = 11u;
    static constexpr uint32_t MAX_ML_BITS      = 11u;
    static constexpr uint32_t MAX_OF_BITS      = 10u;

    ZstdPriceModel(
        uint32_t min_match_len = 3,
        uint32_t max_match_len = 256,
        double freq_divisor = 2.0)
    {
        init(min_match_len, max_match_len, freq_divisor);
    }

    template <typename Config>
    explicit ZstdPriceModel(const Config& cfg) {
        init(cfg.min_match_len, cfg.max_match_len, cfg.freq_divisor);
    }

    void init(uint32_t min_match_len, uint32_t max_match_len, double freq_divisor = 2.0) noexcept {
        assert(min_match_len >= MIN_MATCH_LEN && min_match_len <= max_match_len);
        assert(freq_divisor >= 1.0);

        min_match_len_ = min_match_len;
        max_match_len_ = max_match_len;
        freq_divisor_  = freq_divisor;
        min_ml_code_   = get_ml_code(min_match_len);
        max_ml_code_   = get_ml_code(max_match_len);

        total_price_   = 0;
        total_lits_    = 0;
        total_matches_ = 0;
        total_blocks_  = 0;
        cur_litlen_    = 0;
        block_lits_    = 0;

        // Seed Block 0 frequencies: uniform literals + RFC 8878 predefined default FSE weights
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            lit_freq_[i]       = 4u;
            block_lit_freq_[i] = 0u;
        }
        for (uint32_t c = 0; c < NUM_LL_CODES; ++c) {
            ll_freq_[c] = kLLDefaultFreq[c];
        }
        for (uint32_t c = 0; c < NUM_ML_CODES; ++c) {
            ml_freq_[c] = (c >= min_ml_code_ && c <= max_ml_code_) ? kMLDefaultFreq[c] : 0u;
        }
        for (uint32_t c = 0; c < NUM_OF_CODES; ++c) {
            of_freq_[c] = kOFDefaultFreq[c]; // codes 0..1 are 0 (no repcodes)
        }

        rebuild_prices(false);
    }

    // --- RFC 8878 exact code & extra-bits mappings ---

    static inline uint32_t get_ll_code(uint32_t ll) noexcept {
        if (ll < SMALL_LL_LIMIT) {
            return kLLCodeSmall[ll];
        }
        const uint32_t hb = 31u - clz32(ll);
        return std::min(hb + 19u, NUM_LL_CODES - 1u);
    }

    static inline uint32_t ll_code_extra_bits(uint32_t code) noexcept {
        assert(code < NUM_LL_CODES);
        return kLLExtraBits[code];
    }

    static inline uint32_t get_ml_code(uint32_t len) noexcept {
        assert(len >= MIN_MATCH_LEN);
        const uint32_t ml_base = len - MIN_MATCH_LEN;
        if (ml_base < 128u) {
            return kMLCodeSmall[ml_base];
        }
        const uint32_t hb = 31u - clz32(ml_base);
        return std::min(hb + 36u, NUM_ML_CODES - 1u);
    }

    static inline uint32_t ml_code_extra_bits(uint32_t code) noexcept {
        assert(code < NUM_ML_CODES);
        return kMLExtraBits[code];
    }

    // Without repcodes, RFC 8878 encodes offset >= 1 as offBase = offset + 3 (>= 4),
    // giving code = floor(log2(offBase)) in [2..31] and extra_bits == code.
    static inline uint32_t get_of_code(uint32_t dist) noexcept {
        assert(dist >= 1u);
        const uint64_t off_base = static_cast<uint64_t>(dist) + 3u;
        const uint32_t hb       = 63u - clz64(off_base);
        return std::min(hb, NUM_OF_CODES - 1u);
    }

    static inline uint32_t of_code_extra_bits(uint32_t code) noexcept {
        assert(code < NUM_OF_CODES);
        return code;
    }

    // --- Price queries used during Forward DP ---

    inline uint32_t lit_price(uint8_t lit) const noexcept {
        return lit_prices_[lit];
    }

    inline uint32_t ll_price(uint32_t ll) const noexcept {
        if (ll < SMALL_LL_LIMIT) {
            return ll_small_prices_[ll];
        }
        return ll_code_prices_[get_ll_code(ll)];
    }

    inline uint32_t len_price(uint32_t len) const noexcept {
        assert(len >= min_match_len_ && len <= max_match_len_);
        if (len <= SMALL_ML_LIMIT) {
            return ml_small_prices_[len];
        }
        return ml_code_prices_[get_ml_code(len)];
    }

    inline uint32_t dist_price(uint32_t dist) const noexcept {
        return of_code_prices_[get_of_code(dist)];
    }

    // --- Path encoding & per-block adaptive price update ---

    void begin_block([[maybe_unused]] const uint8_t* src,
                     [[maybe_unused]] uint32_t len) noexcept {
        cur_litlen_ = 0;
        block_lits_ = 0;
        std::fill_n(block_lit_freq_, NUM_LIT_SYMS, 0u);
    }

    inline void on_literal(uint8_t lit) noexcept {
        total_price_ += lit_prices_[lit];
        ++lit_freq_[lit];
        ++block_lit_freq_[lit];
        ++block_lits_;
        ++cur_litlen_;
        ++total_lits_;
    }

    inline void on_match(uint32_t len, uint32_t dist) noexcept {
        assert(len >= min_match_len_ && len <= max_match_len_);
        assert(dist >= 1u);

        const uint32_t ll_code = get_ll_code(cur_litlen_);
        const uint32_t ml_code = get_ml_code(len);
        const uint32_t of_code = get_of_code(dist);

        total_price_ += static_cast<uint64_t>(ll_code_prices_[ll_code])
                      + ml_code_prices_[ml_code]
                      + of_code_prices_[of_code];
        ++ll_freq_[ll_code];
        ++ml_freq_[ml_code];
        ++of_freq_[of_code];
        cur_litlen_ = 0;
        ++total_matches_;
    }

    void end_block([[maybe_unused]] bool is_final) noexcept {
        // Trailing literals in a Zstd block carry no LL code
        cur_litlen_ = 0;
        ++total_blocks_;
        rebuild_prices(true);
    }

    void encode_empty_stream() noexcept {}

    // --- Accumulated file compression cost & stats ---

    uint64_t total_price() const noexcept { return total_price_; }
    double total_bits() const noexcept {
        return static_cast<double>(total_price_) / static_cast<double>(BIT_SCALE);
    }
    double total_bytes() const noexcept {
        return static_cast<double>(total_price_) / static_cast<double>(BIT_SCALE * 8u);
    }

    uint64_t total_literals() const noexcept { return total_lits_; }
    uint64_t total_matches() const noexcept { return total_matches_; }
    uint64_t total_blocks() const noexcept { return total_blocks_; }

    uint32_t min_match_len() const noexcept { return min_match_len_; }
    uint32_t max_match_len() const noexcept { return max_match_len_; }
    double freq_divisor() const noexcept { return freq_divisor_; }

private:
    static inline uint32_t calc_sym_price(uint32_t freq, uint64_t total, uint32_t max_bits) noexcept {
        static_assert(BIT_SCALE == 256u, "bulatlz_log2_ratio_q8 assumes BIT_SCALE == 256");
        const uint32_t eff_freq = std::max(freq, 1u);
        const uint32_t price    = bulatlz_log2_ratio_q8(total, static_cast<uint64_t>(eff_freq));
        return std::min(price, max_bits * BIT_SCALE);
    }

    void rebuild_prices(bool check_raw_literals) noexcept {
        // 1. Literals (Huffman up to 11 bits, with Raw Literals 8-bit fallback)
        uint64_t total_lit = 0;
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            total_lit += std::max(lit_freq_[i], 1u);
        }
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            lit_prices_[i] = calc_sym_price(lit_freq_[i], total_lit, MAX_LIT_BITS);
        }
        if (check_raw_literals && block_lits_ >= 32u) {
            uint64_t weighted = 0;
            for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
                if (block_lit_freq_[i] != 0u) {
                    weighted += static_cast<uint64_t>(block_lit_freq_[i]) * lit_prices_[i];
                }
            }
            if (weighted >= static_cast<uint64_t>(block_lits_) * 8u * BIT_SCALE) {
                std::fill_n(lit_prices_, NUM_LIT_SYMS, 8u * BIT_SCALE);
            }
        }

        // 2. Literal Length codes (0..35)
        uint64_t total_ll = 0;
        for (uint32_t c = 0; c < NUM_LL_CODES; ++c) {
            total_ll += std::max(ll_freq_[c], 1u);
        }
        for (uint32_t c = 0; c < NUM_LL_CODES; ++c) {
            ll_code_prices_[c] = calc_sym_price(ll_freq_[c], total_ll, MAX_LL_BITS)
                               + static_cast<uint32_t>(kLLExtraBits[c]) * BIT_SCALE;
        }
        for (uint32_t ll = 0; ll < SMALL_LL_LIMIT; ++ll) {
            ll_small_prices_[ll] = ll_code_prices_[kLLCodeSmall[ll]];
        }

        // 3. Match Length codes (0..52; normalize over active range [min_ml_code_..max_ml_code_])
        uint64_t total_ml = 0;
        for (uint32_t c = min_ml_code_; c <= max_ml_code_; ++c) {
            total_ml += std::max(ml_freq_[c], 1u);
        }
        for (uint32_t c = 0; c < NUM_ML_CODES; ++c) {
            ml_code_prices_[c] = calc_sym_price(ml_freq_[c], total_ml, MAX_ML_BITS)
                               + static_cast<uint32_t>(kMLExtraBits[c]) * BIT_SCALE;
        }
        for (uint32_t len = MIN_MATCH_LEN; len <= SMALL_ML_LIMIT; ++len) {
            ml_small_prices_[len] = ml_code_prices_[get_ml_code(len)];
        }

        // 4. Offset codes (2..31 active without repcodes; extra_bits == code)
        uint64_t total_of = 0;
        for (uint32_t c = 2u; c < NUM_OF_CODES; ++c) {
            total_of += std::max(of_freq_[c], 1u);
        }
        of_code_prices_[0] = 0u;
        of_code_prices_[1] = 0u;
        for (uint32_t c = 2u; c < NUM_OF_CODES; ++c) {
            of_code_prices_[c] = calc_sym_price(of_freq_[c], total_of, MAX_OF_BITS)
                               + c * BIT_SCALE;
        }

        // 5. Decay integer frequencies by configured divisor
        const double inv_div = 1.0 / freq_divisor_;
        auto decay = [inv_div](uint32_t f) noexcept -> uint32_t {
            return static_cast<uint32_t>(static_cast<double>(f) * inv_div + 0.5);
        };
        for (uint32_t i = 0; i < NUM_LIT_SYMS; ++i) {
            lit_freq_[i] = decay(lit_freq_[i]);
        }
        for (uint32_t c = 0; c < NUM_LL_CODES; ++c) {
            ll_freq_[c] = decay(ll_freq_[c]);
        }
        for (uint32_t c = min_ml_code_; c <= max_ml_code_; ++c) {
            ml_freq_[c] = decay(ml_freq_[c]);
        }
        for (uint32_t c = 2u; c < NUM_OF_CODES; ++c) {
            of_freq_[c] = decay(of_freq_[c]);
        }
    }

    static constexpr uint8_t kLLCodeSmall[SMALL_LL_LIMIT] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21,
        22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23,
        24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24
    };

    static constexpr uint8_t kLLExtraBits[NUM_LL_CODES] = {
         0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
         1,  1,  1,  1,  2,  2,  3,  3,  4,  6,  7,  8,  9, 10, 11, 12,
        13, 14, 15, 16
    };

    static constexpr uint8_t kMLCodeSmall[128] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
        38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42
    };

    static constexpr uint8_t kMLExtraBits[NUM_ML_CODES] = {
         0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
         0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
         1,  1,  1,  1,  2,  2,  3,  3,  4,  4,  5,  7,  8,  9, 10, 11,
        12, 13, 14, 15, 16
    };

    // RFC 8878 predefined default FSE normalized weights (-1 mapped to 1)
    static constexpr uint8_t kLLDefaultFreq[NUM_LL_CODES] = {
        4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
        1, 1, 1, 1
    };

    static constexpr uint8_t kMLDefaultFreq[NUM_ML_CODES] = {
        1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1
    };

    static constexpr uint8_t kOFDefaultFreq[NUM_OF_CODES] = {
        0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };

    uint32_t min_match_len_ = 3;
    uint32_t max_match_len_ = 256;
    double   freq_divisor_  = 2.0;
    uint32_t min_ml_code_   = 0;
    uint32_t max_ml_code_   = 43;

    uint64_t total_price_   = 0;
    uint64_t total_lits_    = 0;
    uint64_t total_matches_ = 0;
    uint64_t total_blocks_  = 0;
    uint32_t cur_litlen_    = 0;
    uint32_t block_lits_    = 0;

    uint32_t lit_prices_[NUM_LIT_SYMS]{};
    uint32_t ll_code_prices_[NUM_LL_CODES]{};
    uint32_t ll_small_prices_[SMALL_LL_LIMIT]{};
    uint32_t ml_code_prices_[NUM_ML_CODES]{};
    uint32_t ml_small_prices_[SMALL_ML_LIMIT + 1]{};
    uint32_t of_code_prices_[NUM_OF_CODES]{};

    uint32_t lit_freq_[NUM_LIT_SYMS]{};
    uint32_t block_lit_freq_[NUM_LIT_SYMS]{};
    uint32_t ll_freq_[NUM_LL_CODES]{};
    uint32_t ml_freq_[NUM_ML_CODES]{};
    uint32_t of_freq_[NUM_OF_CODES]{};
};

} // namespace lz::engine
