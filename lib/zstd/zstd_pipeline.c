/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include "zstd_pipeline.h"

#include <string.h>

#define BULATLZ_ZSTD_MAX_DICT_SIZE ((uint32_t)1u << BZS_MAX_WINDOW_LOG) /* 2 GiB */

BULATLZ_STATIC_ASSERT(sizeof(struct bzs_sequence) == 12u, "bzs_sequence size mismatch with opt-traceback-zstd.asm");
BULATLZ_STATIC_ASSERT(offsetof(struct bzs_sequence, lit_len)   == 0u, "bzs_sequence.lit_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(struct bzs_sequence, match_len) == 4u, "bzs_sequence.match_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(struct bzs_sequence, offset)    == 8u, "bzs_sequence.offset offset mismatch");

static const bulatlz_codec_spec k_zstd_spec = {
    (1u << 20),                    /* default_dict_size (1 MiB) */
    3u,                            /* default_min_match_len */
    5u,                            /* pass1_min_match_len_for_n3 */
    256u,                          /* default_max_match_len */
    (uint32_t)BZS_MAX_BLOCK_SIZE,  /* default_block_size (128 KiB) */
    8u,                            /* default_chain_len */
    32u,                           /* default_fast_match_len */
    3u,                            /* default_parser_k */
    2u,                            /* default_parser_k_w8 */
    BULATLZ_ZSTD_HT3_DEFAULT_BITS, /* default_ht3_bits (14 = 128 KiB) */
    (1u << 20),                    /* default_hash_budget (1 MiB) */
    true,                          /* hash_budget_scales_with_dict */
    BULATLZ_ZSTD_MAX_DICT_SIZE,    /* max_dict_size (2 GiB) */
    false,                         /* dict_limit_pass4_only */
    "Zstd dict_size exceeds 2 GiB limit",
    (uint32_t)BZS_MAX_BLOCK_SIZE,  /* max_block_size (128 KiB) */
    false,                         /* block_limit_pass4_only */
    "Zstd block_size exceeds 131072 bytes",
    "Zstd output buffer overflow",
    true,                          /* supports_content_checksum */
    false,                         /* flush_emits_bytes */
    true,                          /* supports_raw_blocks */
    true                           /* supports_min_match_3 */
};

/*
 * Calibrated Zstandard compression levels 8..15.
 * Each level selects the smallest chain width W (8, 16, or 32) that beats
 * libzstd 1.6.0 compression ratio on enwik8 at equal dictionary size and
 * equal-or-smaller match-finder table memory.
 */
static const bulatlz_level_preset k_zstd_level_presets[BULATLZ_NUM_LEVELS] = {
    /* 8:  2 MiB dict,  4 MiB table, W=8  (hash_bits=16, hlog=19, K=2, ht3=128 KiB) */
    {2u << 20, (uint64_t)4u  << 20,  8u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 9:  4 MiB dict,  8 MiB table, W=8  (hash_bits=17, hlog=20, K=2, ht3=128 KiB) */
    {4u << 20, (uint64_t)8u  << 20,  8u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 10: 4 MiB dict, 16 MiB table, W=8  (hash_bits=18, hlog=21, K=2, ht3=128 KiB) */
    {4u << 20, (uint64_t)16u << 20,  8u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 11: 4 MiB dict, 16 MiB table, W=16 (hash_bits=17, hlog=21, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)16u << 20, 16u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 12: 4 MiB dict, 32 MiB table, W=16 (hash_bits=18, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 16u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 13: 4 MiB dict, 32 MiB table, W=16 (hash_bits=18, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 16u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 14: 4 MiB dict, 32 MiB table, W=32 (hash_bits=17, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 32u, BULATLZ_ZSTD_HT3_DEFAULT_BITS},
    /* 15: 4 MiB dict, 64 MiB table, W=32 (hash_bits=18, hlog=23, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)64u << 20, 32u, BULATLZ_ZSTD_HT3_DEFAULT_BITS}
};

static const uint8_t k_zstd_ll_extra_bits[BULATLZ_ZSTD_NUM_LL_CODES] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  2,  2,  3,  3,  4,  6,  7,  8,  9, 10, 11, 12,
    13, 14, 15, 16
};

static const uint8_t k_zstd_ml_extra_bits[BULATLZ_ZSTD_NUM_ML_CODES] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     1,  1,  1,  1,  2,  2,  3,  3,  4,  4,  5,  7,  8,  9, 10, 11,
    12, 13, 14, 15, 16
};

/* RFC 8878 predefined default FSE normalized weights (-1 mapped to 1) */
static const uint8_t k_zstd_ll_default_freq[BULATLZ_ZSTD_NUM_LL_CODES] = {
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    1, 1, 1, 1
};

static const uint8_t k_zstd_ml_default_freq[BULATLZ_ZSTD_NUM_ML_CODES] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1
};

static const uint8_t k_zstd_of_default_freq[BULATLZ_ZSTD_NUM_OF_CODES] = {
    0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

static inline uint32_t zstd_ll_code(uint32_t ll) {
    static const uint8_t ll_code_small[64] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21,
        22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23,
        24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24
    };
    uint32_t hb;
    uint32_t code;
    if (ll < 64u) {
        return ll_code_small[ll];
    }
    hb   = 31u - bulatlz_clz32(ll);
    code = hb + 19u;
    return (code < BULATLZ_ZSTD_NUM_LL_CODES - 1u) ? code : (BULATLZ_ZSTD_NUM_LL_CODES - 1u);
}

static inline uint32_t zstd_ml_code(uint32_t len) {
    static const uint8_t ml_code_small[128] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
        38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42
    };
    uint32_t ml_base;
    uint32_t hb;
    uint32_t code;
    assert(len >= BULATLZ_OPT_ZSTD_MIN_LEN);
    ml_base = len - BULATLZ_OPT_ZSTD_MIN_LEN;
    if (ml_base < 128u) {
        return ml_code_small[ml_base];
    }
    hb   = 31u - bulatlz_clz32(ml_base);
    code = hb + 36u;
    return (code < BULATLZ_ZSTD_NUM_ML_CODES - 1u) ? code : (BULATLZ_ZSTD_NUM_ML_CODES - 1u);
}

static inline uint32_t zstd_calc_sym_price(uint32_t freq, uint64_t total, uint32_t max_bits) {
    const uint32_t eff_freq  = (freq > 1u) ? freq : 1u;
    const uint32_t price     = bulatlz_log2_ratio_q8(total, (uint64_t)eff_freq);
    const uint32_t max_price = max_bits * BULATLZ_OPT_PARSER_BIT_SCALE;
    BULATLZ_STATIC_ASSERT(BULATLZ_OPT_PARSER_BIT_SCALE == 256u, "bulatlz_log2_ratio_q8 assumes BIT_SCALE == 256");
    return (price < max_price) ? price : max_price;
}

static inline uint32_t zstd_decay_half(uint32_t f) {
    return (f >> 1) + (f & 1u);
}

void bulatlz_rebuild_zstd_diff_ll(bulatlz_opt_parser_zstd_prices* prices) {
    uint32_t k = 0u;
    for (k = 0u; k < BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        prices->diff_ll[k] = (int32_t)prices->ll_prices[k + 1u] - (int32_t)prices->ll_prices[k];
    }
    prices->diff_ll[BULATLZ_OPT_ZSTD_MAX_LL] = 0;
}

void bulatlz_zstd_adaptive_price_rebuild(bulatlz_zstd_adaptive_price_state* st,
                                         bulatlz_opt_parser_zstd_prices*    prices,
                                         const uint32_t*                    block_lit_freq,
                                         uint32_t                           block_lits) {
    uint64_t total_lit = 0u;
    uint64_t total_ll  = 0u;
    uint64_t total_ml  = 0u;
    uint64_t total_of  = 0u;
    uint32_t lit_raw[256];
    uint32_t ll_code_prices[BULATLZ_ZSTD_NUM_LL_CODES];
    uint16_t of_code_prices[BULATLZ_ZSTD_NUM_OF_CODES];
    uint32_t b      = 0u;
    uint32_t c      = 0u;
    uint32_t k      = 0u;
    uint32_t len    = 0u;
    uint32_t lz_idx = 0u;

    memset(of_code_prices, 0, sizeof(of_code_prices));

    /* 1. Literals (Huffman up to 11 bits, with Raw Literals 8-bit fallback) */
    for (b = 0u; b < 256u; ++b) {
        total_lit += (st->lit_freq[b] > 1u) ? st->lit_freq[b] : 1u;
    }
    for (b = 0u; b < 256u; ++b) {
        lit_raw[b] = zstd_calc_sym_price(st->lit_freq[b], total_lit, BULATLZ_ZSTD_MAX_LIT_BITS);
    }
    if (block_lit_freq != NULL && block_lits >= 32u) {
        uint64_t weighted = 0u;
        for (b = 0u; b < 256u; ++b) {
            if (block_lit_freq[b] != 0u) {
                weighted += (uint64_t)block_lit_freq[b] * lit_raw[b];
            }
        }
        if (weighted >= (uint64_t)block_lits * 8u * BULATLZ_OPT_PARSER_BIT_SCALE) {
            for (b = 0u; b < 256u; ++b) {
                lit_raw[b] = 8u * BULATLZ_OPT_PARSER_BIT_SCALE;
            }
        }
    }
    for (b = 0u; b < 256u; ++b) {
        prices->lit_prices[b] = lit_raw[b] << BULATLZ_OPT_PARSER_LEN_BITS;
    }

    /* 2. Literal Length codes (0..35) -> ll_prices[0..128] + diff_ll[0..128] */
    for (c = 0u; c < BULATLZ_ZSTD_NUM_LL_CODES; ++c) {
        total_ll += (st->ll_freq[c] > 1u) ? st->ll_freq[c] : 1u;
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_LL_CODES; ++c) {
        ll_code_prices[c] = zstd_calc_sym_price(st->ll_freq[c], total_ll, BULATLZ_ZSTD_MAX_LL_BITS)
                          + (uint32_t)k_zstd_ll_extra_bits[c] * BULATLZ_OPT_PARSER_BIT_SCALE;
    }
    for (k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        prices->ll_prices[k] = ll_code_prices[zstd_ll_code(k)] << BULATLZ_OPT_PARSER_LEN_BITS;
    }
    bulatlz_rebuild_zstd_diff_ll(prices);

    /* 3. Match Length codes (normalized over [min_ml_code .. max_ml_code]) -> ml_code_prices[0..52] + ml_packed[0..31] */
    for (c = st->min_ml_code; c <= st->max_ml_code; ++c) {
        total_ml += (st->ml_freq[c] > 1u) ? st->ml_freq[c] : 1u;
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_ML_CODES; ++c) {
        const uint32_t price = zstd_calc_sym_price(st->ml_freq[c], total_ml, BULATLZ_ZSTD_MAX_ML_BITS)
                             + (uint32_t)k_zstd_ml_extra_bits[c] * BULATLZ_OPT_PARSER_BIT_SCALE;
        prices->ml_code_prices[c] = (uint16_t)price;
    }
    for (c = BULATLZ_ZSTD_NUM_ML_CODES; c < 64u; ++c) {
        prices->ml_code_prices[c] = 0u;
    }
    for (len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t ml_k   = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        uint32_t       packed = 0u;
        if (len < st->min_match_len || len > st->max_match_len) {
            packed = BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | ml_k;
        } else {
            const uint32_t price = (uint32_t)prices->ml_code_prices[zstd_ml_code(len)];
            packed               = (price << BULATLZ_OPT_PARSER_LEN_BITS) | ml_k;
        }
        prices->ml_packed[bulatlz_opt_parser_dp_slot(ml_k)] = packed;
    }

    /* 4. Offset codes (2..31 active without repcodes) -> reversed of_prices_lz[64] */
    for (c = 2u; c < BULATLZ_ZSTD_NUM_OF_CODES; ++c) {
        total_of += (st->of_freq[c] > 1u) ? st->of_freq[c] : 1u;
    }
    for (c = 2u; c < BULATLZ_ZSTD_NUM_OF_CODES; ++c) {
        const uint32_t price = zstd_calc_sym_price(st->of_freq[c], total_of, BULATLZ_ZSTD_MAX_OF_BITS)
                             + c * BULATLZ_OPT_PARSER_BIT_SCALE;
        of_code_prices[c] = (uint16_t)price;
    }
    for (lz_idx = 0u; lz_idx <= 31u; ++lz_idx) {
        prices->of_prices_lz[lz_idx] = of_code_prices[31u];
    }
    for (lz_idx = 32u; lz_idx <= 61u; ++lz_idx) {
        prices->of_prices_lz[lz_idx] = of_code_prices[63u - lz_idx];
    }
    prices->of_prices_lz[62u] = of_code_prices[2u];
    prices->of_prices_lz[63u] = of_code_prices[2u];
    bulatlz_init_opt_parser_zstd_inv_m(prices);

    /* 5. Decay integer frequencies by 2 (exact round-half-up equivalent of freq_divisor = 2.0) */
    for (b = 0u; b < 256u; ++b) {
        st->lit_freq[b] = zstd_decay_half(st->lit_freq[b]);
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_LL_CODES; ++c) {
        st->ll_freq[c] = zstd_decay_half(st->ll_freq[c]);
    }
    for (c = st->min_ml_code; c <= st->max_ml_code; ++c) {
        st->ml_freq[c] = zstd_decay_half(st->ml_freq[c]);
    }
    for (c = 2u; c < BULATLZ_ZSTD_NUM_OF_CODES; ++c) {
        st->of_freq[c] = zstd_decay_half(st->of_freq[c]);
    }
}

void bulatlz_zstd_adaptive_price_init(bulatlz_zstd_adaptive_price_state* st,
                                      bulatlz_opt_parser_zstd_prices*    prices,
                                      uint32_t                           min_match_len,
                                      uint32_t                           max_match_len) {
    uint32_t b = 0u;
    uint32_t c = 0u;

    memset(st, 0, sizeof(*st));
    st->min_match_len = (min_match_len > (uint32_t)BULATLZ_OPT_ZSTD_MIN_LEN)
                            ? min_match_len
                            : (uint32_t)BULATLZ_OPT_ZSTD_MIN_LEN;
    st->max_match_len = (max_match_len > st->min_match_len) ? max_match_len : st->min_match_len;
    st->min_ml_code   = zstd_ml_code(st->min_match_len);
    st->max_ml_code   = zstd_ml_code(st->max_match_len);

    for (b = 0u; b < 256u; ++b) {
        st->lit_freq[b] = 4u;
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_LL_CODES; ++c) {
        st->ll_freq[c] = k_zstd_ll_default_freq[c];
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_ML_CODES; ++c) {
        st->ml_freq[c] = (c >= st->min_ml_code && c <= st->max_ml_code) ? (uint32_t)k_zstd_ml_default_freq[c] : 0u;
    }
    for (c = 0u; c < BULATLZ_ZSTD_NUM_OF_CODES; ++c) {
        st->of_freq[c] = k_zstd_of_default_freq[c];
    }

    memset(prices, 0, sizeof(*prices));
    bulatlz_zstd_adaptive_price_rebuild(st, prices, NULL, 0u);
}

void bulatlz_init_zstd_default_prices(bulatlz_opt_parser_zstd_prices* prices,
                                      uint32_t                        min_match_len,
                                      uint32_t                        max_match_len) {
    bulatlz_zstd_adaptive_price_state tmp;
    bulatlz_zstd_adaptive_price_init(&tmp, prices, min_match_len, max_match_len);
}

void bulatlz_zstd_adaptive_price_update_from_block(bulatlz_zstd_adaptive_price_state* st,
                                                   bulatlz_opt_parser_zstd_prices*    prices,
                                                   const uint8_t*                     src_block,
                                                   const struct bzs_sequence*         seqs,
                                                   size_t                             num_seqs,
                                                   uint32_t                           last_lit_len) {
    uint32_t       block_lit_freq[256];
    uint32_t       block_lits = 0u;
    const uint8_t* ip         = src_block;
    size_t         i          = 0u;
    uint32_t       j          = 0u;
    uint32_t       b          = 0u;

    memset(block_lit_freq, 0, sizeof(block_lit_freq));

    for (i = 0u; i < num_seqs; ++i) {
        const uint32_t ll = seqs[i].lit_len;
        for (j = 0u; j < ll; ++j) {
            ++block_lit_freq[ip[j]];
        }
        block_lits += ll;
        ip += (size_t)ll + (size_t)seqs[i].match_len;

        ++st->ll_freq[zstd_ll_code(ll)];
        ++st->ml_freq[zstd_ml_code(seqs[i].match_len)];
        ++st->of_freq[bulatlz_zstd_of_code(seqs[i].offset)];
    }
    for (j = 0u; j < last_lit_len; ++j) {
        ++block_lit_freq[ip[j]];
    }
    block_lits += last_lit_len;

    for (b = 0u; b < 256u; ++b) {
        st->lit_freq[b] += block_lit_freq[b];
    }

    bulatlz_zstd_adaptive_price_rebuild(st, prices, block_lit_freq, block_lits);
}

bool bulatlz_traceback_opt_parser_zstd_block_ex(const uint8_t*                        best_flags,
                                                uint32_t                              block_start,
                                                uint32_t                              block_len,
                                                bool                                  end_in_lit,
                                                const uint32_t*                       blk_cur,
                                                const uint32_t*                       blk_pos,
                                                const uint32_t*                       blk_len,
                                                size_t                                blk_match_count,
                                                const uint32_t*                       short_dist,
                                                const bulatlz_opt_parser_zstd_prices* prices,
                                                const bulatlz_opt_zstd_long_match*    long_matches,
                                                size_t                                num_long_matches,
                                                bulatlz_zstd_seq_buf*                 out_seqs,
                                                uint32_t*                             out_last_lit_len,
                                                uint64_t*                             out_literals,
                                                uint64_t*                             out_matches) {
    uint32_t cur          = block_len;
    bool     in_lit       = end_in_lit;
    size_t   m_idx        = blk_match_count;
    size_t   long_idx     = num_long_matches;
    uint32_t lit_run      = 0u;
    uint32_t last_lits    = 0u;
    bool     has_match    = false;
    uint32_t pending_len  = 0u;
    uint32_t pending_dist = 0u;
    uint64_t lits         = 0u;
    uint64_t mats         = 0u;

    bulatlz_zstd_seq_buf_clear(out_seqs);

    while (cur > 0u) {
        uint32_t len;
        uint32_t best_dist = 0u;

        if (in_lit) {
            --cur;
            ++lit_run;
            ++lits;
            in_lit = ((best_flags[cur] & BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M) == 0u);
            continue;
        }

        if (long_idx > 0u && cur == long_matches[long_idx - 1u].end_rel) {
            --long_idx;
            len       = long_matches[long_idx].len;
            best_dist = long_matches[long_idx].dist;
            assert(len > BULATLZ_OPT_ZSTD_MAX_LEN && len <= cur && best_dist >= 1u);
            cur -= len;
        } else {
            uint32_t abs_pos;
            uint32_t best_price = UINT32_MAX;
            size_t   scan;

            len = (uint32_t)(best_flags[cur] & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) + BULATLZ_OPT_ZSTD_MIN_LEN;
            assert(len >= BULATLZ_OPT_ZSTD_MIN_LEN && len <= cur);
            cur -= len;

            abs_pos = block_start + cur;
            while (m_idx > 0u && blk_cur[m_idx - 1u] > abs_pos) {
                --m_idx;
            }

            scan = m_idx;
            while (scan > 0u && blk_cur[scan - 1u] == abs_pos) {
                --scan;
                if (blk_len[scan] >= len) {
                    const uint32_t dist  = abs_pos - blk_pos[scan];
                    const uint32_t price = prices->of_prices_lz[bulatlz_zstd_of_lz_index(dist)];
                    if (price < best_price) {
                        best_price = price;
                        best_dist  = dist;
                    }
                }
            }
            m_idx = scan;
            if (short_dist != NULL && len <= BULATLZ_HT3_SHORT_MAX_LEN) {
                const uint32_t sv = short_dist[cur];
                if ((sv >> BULATLZ_HT3_SHORT_LEN_SHIFT) >= len) {
                    const uint32_t sdist = sv & BULATLZ_HT3_SHORT_DIST_MASK;
                    const uint32_t price = prices->of_prices_lz[bulatlz_zstd_of_lz_index(sdist)];
                    if (price < best_price) {
                        best_price = price;
                        best_dist  = sdist;
                    }
                }
            }
            assert(best_dist >= 1u);
        }

        if (!has_match) {
            last_lits = lit_run;
            has_match = true;
        } else {
            struct bzs_sequence seq;
            seq.lit_len   = lit_run;
            seq.match_len = pending_len;
            seq.offset    = pending_dist;
            if (!bulatlz_zstd_seq_buf_push(out_seqs, seq)) {
                return false;
            }
        }
        pending_len  = len;
        pending_dist = best_dist;
        lit_run      = 0u;
        ++mats;
        in_lit = ((best_flags[cur] & BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L) != 0u);
    }

    assert(!in_lit);
    assert(long_idx == 0u);
    if (!has_match) {
        last_lits = lit_run;
    } else {
        struct bzs_sequence tail_seq;
        size_t              lo = 0u;
        size_t              hi;
        tail_seq.lit_len   = lit_run;
        tail_seq.match_len = pending_len;
        tail_seq.offset    = pending_dist;
        if (!bulatlz_zstd_seq_buf_push(out_seqs, tail_seq)) {
            return false;
        }
        hi = out_seqs->size;
        while (lo + 1u < hi) {
            const struct bzs_sequence tmp = out_seqs->data[lo];
            --hi;
            out_seqs->data[lo] = out_seqs->data[hi];
            out_seqs->data[hi] = tmp;
            ++lo;
        }
    }
    *out_last_lit_len = last_lits;
    *out_literals    += lits;
    *out_matches     += mats;
    return true;
}

bool bulatlz_traceback_opt_parser_zstd_block(const uint8_t*                        best_flags,
                                             uint32_t                              block_start,
                                             uint32_t                              block_len,
                                             bool                                  end_in_lit,
                                             const uint32_t*                       blk_cur,
                                             const uint32_t*                       blk_pos,
                                             const uint32_t*                       blk_len,
                                             size_t                                blk_match_count,
                                             const uint32_t*                       short_dist,
                                             const bulatlz_opt_parser_zstd_prices* prices,
                                             bulatlz_zstd_seq_buf*                 out_seqs,
                                             uint32_t*                             out_last_lit_len,
                                             uint64_t*                             out_literals,
                                             uint64_t*                             out_matches) {
    return bulatlz_traceback_opt_parser_zstd_block_ex(best_flags,
                                                      block_start,
                                                      block_len,
                                                      end_in_lit,
                                                      blk_cur,
                                                      blk_pos,
                                                      blk_len,
                                                      blk_match_count,
                                                      short_dist,
                                                      prices,
                                                      NULL,
                                                      0u,
                                                      out_seqs,
                                                      out_last_lit_len,
                                                      out_literals,
                                                      out_matches);
}

static inline bool zstd_use_s3(const bulatlz_resolved_params* p) {
    return (p->min_match_len == 3u);
}

static size_t zstd_compress_bound(size_t src_size, uint32_t eff_block) {
    return bzs_compress_bound(src_size, eff_block);
}

static bulatlz_status zstd_prepare_codec(bulatlz_mf_workspace*          ws,
                                         void*                          codec_pipe,
                                         const bulatlz_resolved_params* p,
                                         uint32_t                       max_blk_len) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;
    if (p->pass >= 4u) {
        if (max_blk_len > 0u) {
            const size_t est_seqs = (size_t)max_blk_len / (size_t)BZS_MIN_MATCH_LEN + 2u;
            if (pipe->block_seqs.cap < est_seqs) {
                if (!bulatlz_zstd_seq_buf_reserve(&pipe->block_seqs, est_seqs)) {
                    ws->last_error = "heap allocation failed";
                    return BULATLZ_ERR_NOMEM;
                }
            }
        }
        if (pipe->encoder_state == NULL) {
            pipe->encoder_state = bzs_state_create();
            if (pipe->encoder_state == NULL) {
                ws->last_error = "failed to allocate Zstd encoder state";
                return BULATLZ_ERR_NOMEM;
            }
        }
    }
    return BULATLZ_OK;
}

static bulatlz_status zstd_begin_codec(bulatlz_mf_workspace*          ws,
                                       void*                          codec_pipe,
                                       const bulatlz_resolved_params* p,
                                       uint64_t                       pledged_src_size,
                                       uint32_t                       flags) {
    bulatlz_zstd_pipeline* const pipe          = (bulatlz_zstd_pipeline*)codec_pipe;
    const bool                   is_raw_blocks = ((flags & (uint32_t)BULATLZ_STREAM_RAW_BLOCKS) != 0u);

    pipe->frame_started = false;
    pipe->use_s3        = zstd_use_s3(p);
    if (p->pass >= 4u) {
        bulatlz_zstd_adaptive_price_init(&pipe->price_state, &pipe->parser_prices,
                                         p->min_match_len, p->max_match_len);
        if (is_raw_blocks) {
            const uint32_t window_log = bulatlz_zstd_window_log_u64(
                p->dict_size, p->block_size, pledged_src_size, 0u);
            if (bzs_begin_raw_blocks(pipe->encoder_state, window_log, BZS_DEFAULT_STRATEGY) != 0) {
                const char* msg = bzs_error_message(pipe->encoder_state);
                ws->last_error  = (msg != NULL && msg[0] != '\0') ? msg : "Zstd encoder init failed";
                return BULATLZ_ERR_INVALID_PARAM;
            }
            pipe->frame_started = true;
        }
        /* For BULATLZ_STREAM_DEFAULT, bzs_begin_frame() is deferred to chunk 0 so prefix_size feeds window_log. */
    } else if (p->pass >= 3u) {
        bulatlz_init_zstd_default_prices(&pipe->parser_prices, p->min_match_len, p->max_match_len);
    }
    return BULATLZ_OK;
}

#ifdef BULATLZ_HAS_ASM

static bulatlz_status zstd_ensure_frame_started(bulatlz_mf_workspace*          ws,
                                                bulatlz_zstd_pipeline*         pipe,
                                                const bulatlz_resolved_params* p,
                                                uint64_t                       prefix_size) {
    if (!pipe->frame_started) {
        const uint32_t window_log = bulatlz_zstd_window_log_u64(
            p->dict_size, p->block_size, ws->stream.pledged_src_size, prefix_size);
        if (bzs_begin_frame(pipe->encoder_state, window_log, ws->stream.pledged_src_size,
                            BZS_DEFAULT_STRATEGY, p->content_checksum) != 0) {
            const char* msg = bzs_error_message(pipe->encoder_state);
            ws->last_error  = (msg != NULL && msg[0] != '\0') ? msg : "Zstd encoder init failed";
            return BULATLZ_ERR_INVALID_PARAM;
        }
        pipe->frame_started = true;
    }
    return BULATLZ_OK;
}

static bulatlz_status zstd_finish_empty(bulatlz_mf_workspace*          ws,
                                        void*                          codec_pipe,
                                        const bulatlz_resolved_params* p,
                                        uint8_t*                       dst,
                                        size_t                         dst_cap,
                                        size_t*                        out_written) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;
    bulatlz_status               st;
    size_t                       written;

    st = zstd_ensure_frame_started(ws, pipe, p, 0u);
    if (st != BULATLZ_OK) {
        return st;
    }
    written = bzs_finish_empty_block(pipe->encoder_state, dst, dst_cap);
    if (written == 0u || bzs_has_error(pipe->encoder_state)) {
        const char* msg = bzs_error_message(pipe->encoder_state);
        ws->last_error  = (msg != NULL && msg[0] != '\0') ? msg : k_zstd_spec.dst_overflow_err;
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    *out_written = written;
    return BULATLZ_OK;
}

static bulatlz_status zstd_begin_chunk(bulatlz_mf_workspace*          ws,
                                       void*                          codec_pipe,
                                       const bulatlz_resolved_params* p,
                                       const bulatlz_chunk_plan*      plan,
                                       uint8_t*                       dst,
                                       size_t                         dst_cap) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;
    (void)dst;
    (void)dst_cap;
    return zstd_ensure_frame_started(ws, pipe, p, (uint64_t)plan->eff_prefix);
}

/*
 * Bit-exact scalar C tail for the last <= 5 positions of a chunk
 * (`pos >= logical_end - BULATLZ_HT3_S3_ASM_MARGIN`), matching the 8-byte
 * `{pos_p1, data4}` ASM kernel without reading past `logical_end`.
 */
static uint64_t zstd_opt_parser_s3_tail_c(bulatlz_opt_parser_zstd_ctx* ctx,
                                          const uint8_t*               real_buf,
                                          uint32_t                     buf_logical_start,
                                          uint32_t                     logical_end) {
    const bulatlz_opt_parser_zstd_prices* const prices    = ctx->prices;
    const uint32_t* const                       match_cur = ctx->matches;
    const uint32_t* const                       match_pos = ctx->matches + BULATLZ_OUT_STRIDE_U32;
    const uint32_t* const                       match_len = ctx->matches + 2u * BULATLZ_OUT_STRIDE_U32;
    uint32_t                                    dp_lin[32];
    uint32_t                                    dp_M_cur;
    uint32_t                                    dp_M_p1;
    uint32_t                                    dp_L;
    uint32_t                                    litlen;
    uint32_t                                    m_idx;
    uint32_t                                    pos;
    uint32_t                                    i;

    if (ctx->pos_start >= ctx->pos_end) {
        const uint32_t c_m = ctx->dp_M_cur >> BULATLZ_OPT_PARSER_LEN_BITS;
        const uint32_t c_l = (ctx->dp_L - prices->ll_prices[ctx->litlen]) >> BULATLZ_OPT_PARSER_LEN_BITS;
        ctx->pos_cur = ctx->pos_start;
        return ctx->cost_base + (uint64_t)((c_l < c_m) ? c_l : c_m);
    }

    dp_M_cur = ctx->dp_M_cur;
    dp_M_p1  = ctx->dp_M_p1;
    dp_L     = ctx->dp_L;
    litlen   = ctx->litlen;
    m_idx    = ctx->match_idx;
    for (i = 0u; i < 32u; ++i) {
        dp_lin[i] = ctx->dp[bulatlz_opt_parser_dp_slot(i)];
    }

    for (pos = ctx->pos_start; pos < ctx->pos_end; ++pos) {
        uint16_t d16[32];
        uint32_t k;

        ctx->first_match[pos - ctx->pos_start] = (uint16_t)m_idx;

        for (k = 0u; k < 32u; ++k) {
            d16[k] = 0xFFFFu;
        }

        while (match_cur[m_idx] == pos) {
            uint32_t mlen = match_len[m_idx];
            if (mlen > BULATLZ_OPT_ZSTD_MAX_LEN) {
                mlen = BULATLZ_OPT_ZSTD_MAX_LEN;
            }
            if (mlen >= BULATLZ_OPT_ZSTD_MIN_LEN) {
                const uint32_t dist = pos - match_pos[m_idx];
                const uint16_t of_p = prices->of_prices_lz[bulatlz_zstd_of_lz_index(dist)];
                for (k = 0u; k <= mlen - BULATLZ_OPT_ZSTD_MIN_LEN; ++k) {
                    if (of_p < d16[k]) {
                        d16[k] = of_p;
                    }
                }
            }
            ++m_idx;
        }

        {
            uint32_t       s_dist = 0u;
            uint32_t       s_len  = 0u;
            const uint32_t sdist  = bulatlz_ht3_step_tail_c(ctx->ht3,
                                                            ctx->ht3_shift,
                                                            ctx->short_max_dist,
                                                            real_buf,
                                                            buf_logical_start,
                                                            logical_end,
                                                            pos,
                                                            &s_dist,
                                                            &s_len);
            if (s_len >= BULATLZ_OPT_ZSTD_MIN_LEN) {
                const uint16_t of_p = prices->of_prices_lz[bulatlz_zstd_of_lz_index(s_dist)];
                for (k = 0u; k <= s_len - BULATLZ_OPT_ZSTD_MIN_LEN; ++k) {
                    if (of_p < d16[k]) {
                        d16[k] = of_p;
                    }
                }
            }
            ctx->short_dist[pos - ctx->pos_start] = sdist;
        }

        {
            const uint32_t dp_m_raw  = dp_M_cur;
            const uint32_t dp_m_cost = dp_m_raw & ~31u;
            uint8_t        flags     = (uint8_t)(dp_m_raw & 31u);
            const uint32_t base_M    = dp_m_cost + prices->ll_prices[0];
            const bool     m_from_l  = (dp_L < base_M);
            const uint32_t v_base    = m_from_l ? dp_L : base_M;
            const uint32_t cand_new  = dp_m_cost + prices->ll_prices[1];
            const uint32_t cand_ext  = dp_L + (uint32_t)prices->diff_ll[litlen];
            const uint32_t next_ll   = (litlen + 1u <= BULATLZ_OPT_ZSTD_MAX_LL) ? (litlen + 1u) : litlen;
            const bool     from_M    = (cand_new < cand_ext);
            const uint8_t  lit_byte  = real_buf[pos - buf_logical_start];

            if (m_from_l) {
                flags |= BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L;
            }
            if (from_M) {
                flags |= BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M;
            }
            ctx->best_flags[pos - ctx->pos_start] = flags;

            dp_L   = (from_M ? cand_new : cand_ext) + prices->lit_prices[lit_byte];
            litlen = from_M ? 1u : next_ll;

            dp_M_cur = dp_M_p1;
            dp_M_p1  = dp_lin[0];
            for (k = 0u; k < 31u; ++k) {
                dp_lin[k] = dp_lin[k + 1u];
            }
            dp_lin[31] = BULATLZ_OPT_PARSER_INF32;

            for (k = 0u; k < 32u; ++k) {
                const uint32_t of_shifted = (d16[k] == 0xFFFFu)
                                                ? 0x1FFFFFE0u
                                                : ((uint32_t)d16[k] << BULATLZ_OPT_PARSER_LEN_BITS);
                const uint32_t cand       = v_base + of_shifted + prices->ml_packed[bulatlz_opt_parser_dp_slot(k)];
                if (cand < dp_lin[k]) {
                    dp_lin[k] = cand;
                }
            }
        }
    }

    {
        uint32_t min_true = dp_M_cur;
        uint32_t true_L;
        uint32_t min_aligned;

        if (dp_M_p1 < min_true) {
            min_true = dp_M_p1;
        }
        for (i = 0u; i < 32u; ++i) {
            if (dp_lin[i] < min_true) {
                min_true = dp_lin[i];
            }
        }
        true_L = dp_L - prices->ll_prices[litlen];
        if (true_L < min_true) {
            min_true = true_L;
        }
        min_aligned     = min_true & ~31u;
        ctx->cost_base += (uint64_t)(min_aligned >> BULATLZ_OPT_PARSER_LEN_BITS);
        dp_M_cur       -= min_aligned;
        dp_M_p1        -= min_aligned;
        dp_L           -= min_aligned;
        for (i = 0u; i < 32u; ++i) {
            if (dp_lin[i] != BULATLZ_OPT_PARSER_INF32) {
                dp_lin[i] -= min_aligned;
            }
            ctx->dp[bulatlz_opt_parser_dp_slot(i)] = dp_lin[i];
        }
        ctx->dp_M_cur  = dp_M_cur;
        ctx->dp_M_p1   = dp_M_p1;
        ctx->dp_L      = dp_L;
        ctx->litlen    = litlen;
        ctx->match_idx = m_idx;
        ctx->pos_cur   = ctx->pos_end;
    }

    {
        const uint32_t c_m = ctx->dp_M_cur >> BULATLZ_OPT_PARSER_LEN_BITS;
        const uint32_t c_l = (ctx->dp_L - prices->ll_prices[ctx->litlen]) >> BULATLZ_OPT_PARSER_LEN_BITS;
        return ctx->cost_base + (uint64_t)((c_l < c_m) ? c_l : c_m);
    }
}

static void zstd_init_parser(bulatlz_mf_workspace*          ws,
                             void*                          codec_pipe,
                             const bulatlz_resolved_params* p,
                             const bulatlz_chunk_plan*      plan,
                             const bulatlz_mf_runner*       runner) {
    bulatlz_zstd_pipeline* const pipe    = (bulatlz_zstd_pipeline*)codec_pipe;
    const uint32_t* const        matches = bulatlz_aligned_buf_u32(&ws->matches);
    (void)plan;

    pipe->use_s3 = zstd_use_s3(p);

    if (!pipe->use_s3) {
        switch (p->parser_k) {
            case 2u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k2_avx2; break;
            case 3u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k3_avx2; break;
            case 4u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k4_avx2; break;
            default: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k5_avx2; break;
        }
        memset(&pipe->parser_ctx, 0, sizeof(pipe->parser_ctx));
        pipe->parser_ctx.src          = (const uint8_t*)runner->src_virt_base;
        pipe->parser_ctx.matches      = matches;
        pipe->parser_ctx.prices       = &pipe->parser_prices;
        pipe->parser_ctx.long_matches = pipe->long_matches;
        bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
        return;
    }

    pipe->chunk_real_buf          = runner->real_buf;
    pipe->chunk_buf_logical_start = runner->buf_logical_start;
    pipe->chunk_logical_end       = runner->logical_end;

    switch (p->parser_k) {
        case 2u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_s3_k2_avx2; break;
        case 3u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_s3_k3_avx2; break;
        case 4u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_s3_k4_avx2; break;
        default: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_s3_k5_avx2; break;
    }
    memset(&pipe->parser_ctx, 0, sizeof(pipe->parser_ctx));
    pipe->parser_ctx.src            = (const uint8_t*)runner->src_virt_base;
    pipe->parser_ctx.matches        = matches;
    pipe->parser_ctx.prices         = &pipe->parser_prices;
    pipe->parser_ctx.long_matches   = pipe->long_matches;
    pipe->parser_ctx.short_max_dist = bulatlz_ht3_short_max_dist(p->dict_size);
    pipe->parser_ctx.ht3            = (bulatlz_ht3_entry*)ws->ht3.ptr;
    pipe->parser_ctx.ht3_shift      = p->ht3_shift;
    bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
}

static void zstd_warmup_ht3_long_tail(bulatlz_mf_workspace*  ws,
                                      bulatlz_zstd_pipeline* pipe,
                                      uint32_t               ht3_shift,
                                      uint32_t               p,
                                      uint32_t               q) {
    const uint32_t genuine_end = bulatlz_ht3_genuine_end(pipe->chunk_logical_end);
    const uint32_t target      = (q < genuine_end) ? q : genuine_end;
    if (p < target) {
        const uint32_t span    = target - p;
        const uint32_t w_start = (span > BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP)
                                     ? (target - BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP)
                                     : p;
        bulatlz_ht3_warmup_range((bulatlz_ht3_entry*)ws->ht3.ptr,
                                 ht3_shift,
                                 pipe->chunk_real_buf,
                                 pipe->chunk_buf_logical_start,
                                 w_start,
                                 target);
        bulatlz_ws_record_ht3_hashed(ws, w_start, target, pipe->chunk_logical_end);
    }
}

static uint32_t zstd_run_parser_slice(bulatlz_mf_workspace*  ws,
                                      bulatlz_zstd_pipeline* pipe,
                                      uint32_t               pos_start,
                                      uint32_t               pos_end,
                                      uint32_t               stretch_start,
                                      uint32_t               block_end,
                                      uint32_t               match_offset) {
    bulatlz_opt_parser_zstd_ctx* const c3           = &pipe->parser_ctx;
    const uint32_t* const              matches_base = bulatlz_aligned_buf_u32(&ws->matches);
    const uint32_t                     rel_start    = pos_start - stretch_start;

    c3->matches       = matches_base;
    c3->long_matches  = pipe->long_matches;
    c3->stretch_start = stretch_start;
    c3->block_end     = block_end;
    if (!pipe->use_s3) {
        c3->pos_start   = pos_start;
        c3->pos_end     = pos_end;
        c3->match_idx   = match_offset;
        c3->best_flags  = ws->best_dp_bytes + rel_start;
        c3->first_match = ws->first_match + rel_start;
        (void)pipe->p3_fn(c3);
        return c3->pos_cur;
    }

    {
        const uint32_t safe_asm_end = bulatlz_ht3_safe_asm_end(pipe->chunk_logical_end);
        const uint32_t asm_end      = (pos_end < safe_asm_end) ? pos_end : safe_asm_end;
        uint32_t       q            = pos_start;

        if (pos_start < asm_end) {
            const uint32_t prev_long_count = c3->long_match_count;
            bool           exited_on_long  = false;

            c3->pos_start   = pos_start;
            c3->pos_end     = asm_end;
            c3->match_idx   = match_offset;
            c3->best_flags  = ws->best_dp_bytes + rel_start;
            c3->first_match = ws->first_match + rel_start;
            c3->short_dist  = ws->short_dist + rel_start;
            (void)pipe->p3_fn(c3);
            q = c3->pos_cur;

            exited_on_long = (c3->long_match_count > prev_long_count &&
                              pipe->long_matches[c3->long_match_count - 1u].end_rel == (q - stretch_start));
            if (exited_on_long) {
                const uint32_t lm_len = pipe->long_matches[c3->long_match_count - 1u].len;
                zstd_warmup_ht3_long_tail(ws, pipe, c3->ht3_shift, q - lm_len, q);
            }
            if (q < pos_end) {
                const uint32_t rel_tail = q - stretch_start;
                c3->pos_start   = q;
                c3->pos_end     = pos_end;
                c3->best_flags  = ws->best_dp_bytes + rel_tail;
                c3->first_match = ws->first_match + rel_tail;
                c3->short_dist  = ws->short_dist + rel_tail;
                (void)zstd_opt_parser_s3_tail_c(c3,
                                                pipe->chunk_real_buf,
                                                pipe->chunk_buf_logical_start,
                                                pipe->chunk_logical_end);
                q = c3->pos_cur;
            }
        } else {
            c3->pos_start   = pos_start;
            c3->pos_end     = pos_end;
            c3->match_idx   = match_offset;
            c3->best_flags  = ws->best_dp_bytes + rel_start;
            c3->first_match = ws->first_match + rel_start;
            c3->short_dist  = ws->short_dist + rel_start;
            (void)zstd_opt_parser_s3_tail_c(c3,
                                            pipe->chunk_real_buf,
                                            pipe->chunk_buf_logical_start,
                                            pipe->chunk_logical_end);
            q = c3->pos_cur;
        }

        bulatlz_ws_record_ht3_hashed(ws, pos_start, q, pipe->chunk_logical_end);
        return q;
    }
}

/*
 * Closes a stretch [stretch_start .. stretch_end):
 *   - At the end of a 128 KiB block, chooses exact free-trailing-literal vs match end.
 *   - At an internal stretch boundary, inspects the already-computed DP frontier
 *     (dp_L[end] and dp_M[end + 0 .. end + min(33, rem)]) normalized by average stretch
 *     cost per byte, selecting either literal continuation or the optimal crossing match.
 *   - In Pass 4, runs AVX2 traceback directly over L1D/L2 stretch buffers and stitches
 *     pending literals across stretch boundaries.
 */
static void zstd_close_stretch(bulatlz_mf_workspace*  ws,
                               bulatlz_zstd_pipeline* pipe,
                               bulatlz_block_run_ctx* blk,
                               uint32_t               stretch_start,
                               uint32_t               stretch_end,
                               bool                   stretch_started_in_lit,
                               uint32_t*              io_pending_lits,
                               uint32_t*              out_next_pos,
                               bool*                  out_next_in_lit) {
    bulatlz_opt_parser_zstd_ctx* const          c3          = &pipe->parser_ctx;
    const bulatlz_opt_parser_zstd_prices* const prices      = &pipe->parser_prices;
    const uint32_t                              stretch_len   = stretch_end - stretch_start;
    const bool                                  ended_on_long =
        (c3->long_match_count > 0u &&
         pipe->long_matches[c3->long_match_count - 1u].end_rel == stretch_len);
    const uint32_t                              end_rel_M     = c3->dp_M_cur >> BULATLZ_OPT_PARSER_LEN_BITS;
    const uint32_t                              end_rel_L     =
        (c3->dp_L - prices->ll_prices[c3->litlen]) >> BULATLZ_OPT_PARSER_LEN_BITS;
    bool                                        end_in_lit    = false;
    uint32_t                                    q             = stretch_end;
    uint8_t                                     q_flag_byte   = 0u;

    if (ended_on_long) {
        end_in_lit       = false;
        q                = stretch_end;
        blk->total_cost += c3->cost_base;
    } else if (stretch_end == blk->next_block_end) {
        end_in_lit       = (end_rel_L < end_rel_M);
        blk->total_cost += c3->cost_base + (uint64_t)(end_in_lit ? end_rel_L : end_rel_M);
        q                = stretch_end;
        q_flag_byte      = (uint8_t)(c3->dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
    } else {
        const uint32_t rem             = blk->next_block_end - stretch_end;
        const uint32_t max_d           = (rem < (BULATLZ_OPT_ZSTD_MAX_LEN - 1u))
                                             ? rem
                                             : (BULATLZ_OPT_ZSTD_MAX_LEN - 1u);
        const uint32_t end_rel         = (end_rel_L < end_rel_M) ? end_rel_L : end_rel_M;
        const uint64_t stretch_cost_q8 = c3->cost_base + (uint64_t)end_rel;
        const int64_t  avg_c           = (int64_t)(((stretch_cost_q8 << BULATLZ_OPT_PARSER_LEN_BITS)
                                                    + ((uint64_t)stretch_len >> 1))
                                                   / (uint64_t)stretch_len);
        bool           best_is_lit     = true;
        int64_t        best_score      = (int64_t)c3->dp_L;
        uint32_t       best_d          = 0u;
        uint32_t       best_dp_val     = 0u;
        uint32_t       d;

        for (d = 0u; d <= max_d; ++d) {
            const uint32_t dp_val = (d == 0u)
                                        ? c3->dp_M_cur
                                        : ((d == 1u)
                                               ? c3->dp_M_p1
                                               : c3->dp[bulatlz_opt_parser_dp_slot(d - 2u)]);
            if (dp_val < BULATLZ_OPT_PARSER_INVALID_LEN_PACKED) {
                const int64_t score =
                    (int64_t)((dp_val & ~31u) + prices->ll_prices[0]) - (int64_t)d * avg_c;
                if ((d == 0u) ? (score <= best_score) : (score < best_score)) {
                    best_is_lit = false;
                    best_score  = score;
                    best_d      = d;
                    best_dp_val = dp_val;
                }
            }
        }

        if (best_is_lit) {
            end_in_lit       = true;
            q                = stretch_end;
            blk->total_cost += c3->cost_base + (uint64_t)end_rel_L;
        } else {
            end_in_lit       = false;
            q                = stretch_end + best_d;
            q_flag_byte      = (uint8_t)(best_dp_val & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
            blk->total_cost += c3->cost_base + (uint64_t)(best_dp_val >> BULATLZ_OPT_PARSER_LEN_BITS);
        }
    }

    if (blk->run_pass4) {
        const uint32_t* const      matches_base = bulatlz_aligned_buf_u32(&ws->matches);
        const size_t               prev_size    = pipe->block_seqs.size;
        bulatlz_traceback_zstd_ctx tb;
        uint32_t                   nseq;

        if (stretch_started_in_lit) {
            /* Bit 5 = 0 stops matches starting at 0; bit 7 = 1 stops literal runs at 0. */
            ws->best_dp_bytes[0] = BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M;
        }
        if (!end_in_lit && !ended_on_long) {
            ws->best_dp_bytes[q - stretch_start] = q_flag_byte;
        }

        memset(&tb, 0, sizeof(tb));
        tb.best_flags       = ws->best_dp_bytes;
        tb.first_match      = ws->first_match;
        tb.blk_cur          = matches_base;
        tb.blk_pos          = matches_base + BULATLZ_OUT_STRIDE_U32;
        tb.blk_len          = matches_base + 2u * BULATLZ_OUT_STRIDE_U32;
        tb.short_dist       = pipe->use_s3 ? ws->short_dist : NULL;
        tb.prices           = prices;
        tb.out_seqs         = pipe->block_seqs.data + prev_size;
        tb.block_start      = stretch_start;
        tb.block_len        = q - stretch_start;
        tb.end_in_lit       = end_in_lit ? 1u : 0u;
        tb.long_matches     = pipe->long_matches;
        tb.num_long_matches = c3->long_match_count;

        nseq = bulatlz_asm_traceback_zstd_avx2(&tb);
        if (nseq > 0u) {
            pipe->block_seqs.data[prev_size].lit_len += *io_pending_lits;
            *io_pending_lits                          = tb.out_last_lits;
        } else {
            *io_pending_lits += tb.out_last_lits;
        }
        pipe->block_seqs.size  = prev_size + (size_t)nseq;
        blk->total_literals   += (uint64_t)tb.out_literals;
        blk->total_match_toks += (uint64_t)nseq;
    }

    c3->long_match_count = 0u;

    if (q < blk->next_block_end) {
        if (end_in_lit) {
            bulatlz_reset_opt_parser_zstd_lit_cont(c3, prices, c3->litlen);
            *out_next_in_lit = true;
        } else {
            bulatlz_reset_opt_parser_zstd_block(c3);
            *out_next_in_lit = false;
        }
    } else {
        *out_next_in_lit = false;
    }
    *out_next_pos = q;
}

static bulatlz_status zstd_encode_and_update_block(bulatlz_mf_workspace*  ws,
                                                   bulatlz_zstd_pipeline* pipe,
                                                   bulatlz_block_run_ctx* blk,
                                                   uint32_t               last_lits) {
    const uint32_t       block_len = blk->next_block_end - blk->block_start;
    const bool           is_final  = blk->is_final_chunk && (blk->next_block_end == blk->runner->logical_end);
    const uint8_t* const block_src = blk->runner->real_buf + (blk->block_start - blk->runner->buf_logical_start);
    size_t               written;

    written = bzs_encode_block(pipe->encoder_state,
                               blk->dst + blk->dst_pos,
                               blk->dst_cap - blk->dst_pos,
                               block_src,
                               block_len,
                               pipe->block_seqs.data,
                               pipe->block_seqs.size,
                               last_lits,
                               blk->params->min_match_len,
                               is_final,
                               false);
    if (written == 0u || bzs_has_error(pipe->encoder_state)) {
        const char* msg = bzs_error_message(pipe->encoder_state);
        ws->last_error  = (msg != NULL && msg[0] != '\0') ? msg : k_zstd_spec.dst_overflow_err;
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    blk->dst_pos += written;

    if (!is_final) {
        bulatlz_zstd_adaptive_price_update_from_block(&pipe->price_state,
                                                      &pipe->parser_prices,
                                                      block_src,
                                                      pipe->block_seqs.data,
                                                      pipe->block_seqs.size,
                                                      last_lits);
    }
    return BULATLZ_OK;
}

static bulatlz_status zstd_run_chunk_blocks(bulatlz_mf_workspace*  ws,
                                            void*                  codec_pipe,
                                            bulatlz_block_run_ctx* blk,
                                            bulatlz_mf_stats*      mf_stats) {
    bulatlz_zstd_pipeline* const   pipe         = (bulatlz_zstd_pipeline*)codec_pipe;
    const bulatlz_mf_runner* const runner       = blk->runner;
    uint32_t* const                matches_base = bulatlz_aligned_buf_u32(&ws->matches);
    uint32_t                       cur          = runner->start;

    while (blk->parsed_pos < runner->logical_end) {
        const uint32_t block_len              = blk->next_block_end - blk->block_start;
        uint32_t       pending_lits           = 0u;
        bool           stretch_started_in_lit = false;

        if (blk->run_pass4) {
            const size_t min_seqs = (size_t)block_len / (size_t)BZS_MIN_MATCH_LEN + 2u;
            if (pipe->block_seqs.cap < min_seqs &&
                !bulatlz_zstd_seq_buf_reserve(&pipe->block_seqs, min_seqs)) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
            bulatlz_zstd_seq_buf_clear(&pipe->block_seqs);
        }

        while (blk->parsed_pos < blk->next_block_end) {
            const uint32_t s             = blk->parsed_pos;
            const uint32_t rem           = blk->next_block_end - s;
            const uint32_t stretch_limit = s + ((rem < BULATLZ_OPT_ZSTD_STRETCH_POS)
                                                    ? rem
                                                    : BULATLZ_OPT_ZSTD_STRETCH_POS);
            uint32_t       stretch_match_count = 0u;
            uint32_t       stretch_end;
            uint32_t       q             = 0u;
            bool           next_in_lit   = false;

            pipe->parser_ctx.long_match_count = 0u;

            while (blk->parsed_pos < stretch_limit) {
                if (cur < runner->limit && cur < stretch_limit) {
                    uint32_t       nout = 0u;
                    const uint32_t batch_limit = (runner->limit < stretch_limit)
                                                     ? runner->limit
                                                     : stretch_limit;
                    bulatlz_status st;
                    uint32_t       q_slice;

                    if (stretch_match_count > BULATLZ_STRETCH_MATCH_FLUSH_LIMIT) {
                        break;
                    }
                    st = bulatlz_mf_run_batch(runner,
                                              &cur,
                                              batch_limit,
                                              true,
                                              false,
                                              true,
                                              stretch_match_count,
                                              &nout,
                                              mf_stats);
                    if (st != BULATLZ_OK) {
                        return st;
                    }
                    /* Clamp the last 34 positions of a non-final block so len > 34 never fires there. */
                    if (blk->next_block_end < runner->logical_end &&
                        nout > 0u &&
                        cur + BULATLZ_OPT_ZSTD_MAX_LEN > blk->next_block_end) {
                        uint32_t* const out_cur    = matches_base;
                        uint32_t* const out_len    = matches_base + 2u * BULATLZ_OUT_STRIDE_U32;
                        const uint32_t  tail_start = (blk->next_block_end > BULATLZ_OPT_ZSTD_MAX_LEN)
                                                         ? (blk->next_block_end - BULATLZ_OPT_ZSTD_MAX_LEN)
                                                         : 0u;
                        uint32_t        idx        = stretch_match_count + nout;
                        while (idx > stretch_match_count && out_cur[idx - 1u] >= tail_start) {
                            --idx;
                            {
                                const uint32_t avail = blk->next_block_end - out_cur[idx];
                                if (out_len[idx] > avail) {
                                    out_len[idx] = avail;
                                }
                            }
                        }
                    }
                    q_slice = zstd_run_parser_slice(ws,
                                                    pipe,
                                                    blk->parsed_pos,
                                                    cur,
                                                    s,
                                                    blk->next_block_end,
                                                    stretch_match_count);
                    stretch_match_count += nout;
                    blk->parsed_pos      = q_slice;
                    if (q_slice > cur) {
                        const uint32_t ins_end = (q_slice < runner->limit) ? q_slice : runner->limit;
                        if (cur < ins_end) {
                            bulatlz_mf_skip_insert(runner, &cur, ins_end);
                        }
                    }
                } else {
                    const uint32_t slice_end = stretch_limit;
                    bulatlz_write_opt_parser_sentinels(matches_base + stretch_match_count, 0u);
                    blk->parsed_pos = zstd_run_parser_slice(ws,
                                                            pipe,
                                                            blk->parsed_pos,
                                                            slice_end,
                                                            s,
                                                            blk->next_block_end,
                                                            stretch_match_count);
                }
            }

            stretch_end = blk->parsed_pos;
            zstd_close_stretch(ws, pipe, blk, s, stretch_end, stretch_started_in_lit,
                               &pending_lits, &q, &next_in_lit);

            if (q > stretch_end) {
                if (cur < q) {
                    const uint32_t ins_end = (q < runner->limit) ? q : runner->limit;
                    if (cur < ins_end) {
                        bulatlz_mf_skip_insert(runner, &cur, ins_end);
                    }
                }
                if (pipe->use_s3) {
                    const uint32_t ht3_end_lim = bulatlz_ht3_genuine_end(runner->logical_end);
                    const uint32_t ht3_target  = (q < ht3_end_lim) ? q : ht3_end_lim;
                    if (stretch_end < ht3_target) {
                        bulatlz_ht3_warmup_range((bulatlz_ht3_entry*)ws->ht3.ptr,
                                                 blk->params->ht3_shift,
                                                 runner->real_buf,
                                                 runner->buf_logical_start,
                                                 stretch_end,
                                                 ht3_target);
                        bulatlz_ws_record_ht3_hashed(ws, stretch_end, ht3_target, runner->logical_end);
                    }
                }
            }

            blk->parsed_pos        = q;
            stretch_started_in_lit = next_in_lit;
        }

        ++blk->total_blocks;
        if (blk->run_pass4) {
            const bulatlz_status st = zstd_encode_and_update_block(ws, pipe, blk, pending_lits);
            if (st != BULATLZ_OK) {
                return st;
            }
        }

        if (blk->parsed_pos < runner->logical_end) {
            const uint64_t next_end64 = (uint64_t)blk->parsed_pos + (uint64_t)blk->params->block_size;
            bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
            blk->block_start    = blk->parsed_pos;
            blk->next_block_end = (next_end64 < (uint64_t)runner->logical_end)
                                      ? (uint32_t)next_end64
                                      : runner->logical_end;
        }
    }

    return BULATLZ_OK;
}

#endif /* BULATLZ_HAS_ASM */

static const bulatlz_codec_ops k_zstd_ops = {
    BULATLZ_CODEC_ZSTD,
    &k_zstd_spec,
    k_zstd_level_presets,
    &zstd_compress_bound,
    &zstd_prepare_codec,
    &zstd_begin_codec
#ifdef BULATLZ_HAS_ASM
    ,
    NULL, /* flush_empty: Zstd blocks are already byte-aligned */
    &zstd_finish_empty,
    &zstd_begin_chunk,
    &zstd_init_parser,
    &zstd_run_chunk_blocks,
    NULL, /* run_parser_step: handled by zstd_run_chunk_blocks */
    NULL, /* finish_block: handled by zstd_run_chunk_blocks */
    NULL, /* reset_parser_block: handled by zstd_run_chunk_blocks */
    NULL  /* finish_chunk: bytes already accumulated into dst_pos per block */
#endif
};

const bulatlz_codec_ops* bulatlz_zstd_codec_ops(void) {
    return &k_zstd_ops;
}

void bulatlz_zstd_pipeline_init(bulatlz_zstd_pipeline* pipe) {
    memset(pipe, 0, sizeof(*pipe));
}

void bulatlz_zstd_pipeline_destroy(bulatlz_zstd_pipeline* pipe) {
    if (pipe == NULL) {
        return;
    }
    if (pipe->encoder_state != NULL) {
        bzs_state_destroy(pipe->encoder_state);
    }
    bulatlz_zstd_seq_buf_destroy(&pipe->block_seqs);
    memset(pipe, 0, sizeof(*pipe));
}

bulatlz_status bulatlz_zstd_pipeline_write_frame_header(const bulatlz_params* params,
                                                        uint64_t              pledged_src_size,
                                                        uint8_t*              dst,
                                                        size_t                dst_cap,
                                                        size_t*               out_size) {
    uint32_t dict_size;
    uint32_t block_size;
    uint32_t window_log;
    size_t   written;

    if (out_size != NULL) {
        *out_size = 0u;
    }
    if (params == NULL || out_size == NULL || (dst == NULL && dst_cap > 0u)) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    if (params->codec != (uint32_t)BULATLZ_CODEC_ZSTD) {
        return BULATLZ_ERR_INVALID_PARAM;
    }
    dict_size = (params->dict_size != 0u) ? params->dict_size : k_zstd_spec.default_dict_size;
    if (dict_size > k_zstd_spec.max_dict_size) {
        return BULATLZ_ERR_INVALID_PARAM;
    }
    block_size = (params->block_size != 0u) ? params->block_size : k_zstd_spec.default_block_size;
    if (block_size > k_zstd_spec.max_block_size) {
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if (params->content_checksum > 1u) {
        return BULATLZ_ERR_INVALID_PARAM;
    }

    window_log = bulatlz_zstd_window_log_u64(dict_size, block_size, pledged_src_size, 0u);
    written    = bzs_write_frame_header_standalone(
        window_log, pledged_src_size, params->content_checksum != 0u, dst, dst_cap);
    if (written == 0u) {
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    *out_size = written;
    return BULATLZ_OK;
}

void bulatlz_zstd_xxh64_init(uint64_t state[11]) {
    bzs_xxh64_init(state);
}

void bulatlz_zstd_xxh64_update(uint64_t state[11], const void* src, size_t src_size) {
    bzs_xxh64_update(state, src, src_size);
}

uint64_t bulatlz_zstd_xxh64_digest(const uint64_t state[11]) {
    return bzs_xxh64_digest(state);
}
