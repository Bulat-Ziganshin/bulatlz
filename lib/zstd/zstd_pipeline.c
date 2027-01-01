/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include "zstd_pipeline.h"

#include <string.h>

#define BULATLZ_ZSTD_MAX_DICT_SIZE ((uint32_t)1u << BZS_MAX_WINDOW_LOG) /* 2 GiB */

static const bulatlz_codec_spec k_zstd_spec = {
    (1u << 20),                   /* default_dict_size (1 MiB) */
    3u,                           /* default_min_match_len */
    256u,                         /* default_max_match_len */
    (uint32_t)BZS_MAX_BLOCK_SIZE, /* default_block_size (128 KiB) */
    8u,                           /* default_chain_len */
    32u,                               /* default_fast_match_len */
    3u,                                /* default_parser_k */
    2u,                                /* default_parser_k_w8 */
    BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS, /* default_ht3_bits (14 = 128 KiB) */
    (1u << 20),                        /* default_hash_budget (1 MiB) */
    true,                         /* hash_budget_scales_with_dict */
    BULATLZ_ZSTD_MAX_DICT_SIZE,   /* max_dict_size (2 GiB) */
    false,                        /* dict_limit_pass4_only */
    "Zstd dict_size exceeds 2 GiB limit",
    (uint32_t)BZS_MAX_BLOCK_SIZE, /* max_block_size (128 KiB) */
    false,                        /* block_limit_pass4_only */
    "Zstd block_size exceeds 131072 bytes",
    "Zstd output buffer overflow",
    true,                         /* supports_content_checksum */
    false,                        /* flush_emits_bytes */
    true,                         /* supports_raw_blocks */
    true                          /* supports_min_match_3 */
};

/*
 * Calibrated Zstandard compression levels 8..15.
 * Each level selects the smallest chain width W (8, 16, or 32) that beats
 * libzstd 1.6.0 compression ratio on enwik8 at equal dictionary size and
 * equal-or-smaller match-finder table memory.
 */
static const bulatlz_level_preset k_zstd_level_presets[BULATLZ_NUM_LEVELS] = {
    /* 8:  2 MiB dict,  4 MiB table, W=8  (hash_bits=16, hlog=19, K=2, ht3=128 KiB) */
    {2u << 20, (uint64_t)4u  << 20,  8u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 9:  4 MiB dict,  8 MiB table, W=8  (hash_bits=17, hlog=20, K=2, ht3=128 KiB) */
    {4u << 20, (uint64_t)8u  << 20,  8u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 10: 4 MiB dict, 16 MiB table, W=8  (hash_bits=18, hlog=21, K=2, ht3=128 KiB) */
    {4u << 20, (uint64_t)16u << 20,  8u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 11: 4 MiB dict, 16 MiB table, W=16 (hash_bits=17, hlog=21, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)16u << 20, 16u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 12: 4 MiB dict, 32 MiB table, W=16 (hash_bits=18, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 16u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 13: 4 MiB dict, 32 MiB table, W=16 (hash_bits=18, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 16u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 14: 4 MiB dict, 32 MiB table, W=32 (hash_bits=17, hlog=22, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)32u << 20, 32u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS},
    /* 15: 4 MiB dict, 64 MiB table, W=32 (hash_bits=18, hlog=23, K=3, ht3=128 KiB) */
    {4u << 20, (uint64_t)64u << 20, 32u, BULATLZ_OPT_ZSTD_HT3_DEFAULT_BITS}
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

    /* 3. Match Length codes (normalized over [min_ml_code .. max_ml_code]) -> ml_packed[0..31] */
    for (c = st->min_ml_code; c <= st->max_ml_code; ++c) {
        total_ml += (st->ml_freq[c] > 1u) ? st->ml_freq[c] : 1u;
    }
    for (len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t ml_k   = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        uint32_t       packed = 0u;
        if (len < st->min_match_len || len > st->max_match_len) {
            packed = BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | ml_k;
        } else {
            const uint32_t ml_c  = zstd_ml_code(len);
            const uint32_t price = zstd_calc_sym_price(st->ml_freq[ml_c], total_ml, BULATLZ_ZSTD_MAX_ML_BITS)
                                 + (uint32_t)k_zstd_ml_extra_bits[ml_c] * BULATLZ_OPT_PARSER_BIT_SCALE;
            packed = (price << BULATLZ_OPT_PARSER_LEN_BITS) | ml_k;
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
    uint32_t cur          = block_len;
    bool     in_lit       = end_in_lit;
    size_t   m_idx        = blk_match_count;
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
        uint32_t abs_pos;
        uint32_t best_dist  = 0u;
        uint32_t best_price = UINT32_MAX;
        size_t   scan;

        if (in_lit) {
            --cur;
            ++lit_run;
            ++lits;
            in_lit = ((best_flags[cur] & BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M) == 0u);
            continue;
        }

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
        if (short_dist != NULL && len <= BULATLZ_OPT_ZSTD_SHORT_MAX_LEN) {
            const uint32_t sv = short_dist[cur];
            if ((sv >> BULATLZ_OPT_ZSTD_SHORT_LEN_SHIFT) >= len) {
                const uint32_t sdist = sv & BULATLZ_OPT_ZSTD_SHORT_DIST_MASK;
                const uint32_t price = prices->of_prices_lz[bulatlz_zstd_of_lz_index(sdist)];
                if (price < best_price) {
                    best_price = price;
                    best_dist  = sdist;
                }
            }
        }
        assert(best_dist >= 1u);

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

static inline bool zstd_use_s3(const bulatlz_resolved_params* p) {
    return (p->min_match_len == 3u);
}

static inline void zstd_zero_ht3(bulatlz_zstd_pipeline* pipe, size_t bytes) {
    bulatlz_aligned_buf_zero(&pipe->ht3, bytes);
    pipe->ht3_dirty        = false;
    pipe->ht3_zeroed_bytes = bytes;
}

static size_t zstd_compress_bound(size_t src_size, uint32_t eff_block) {
    return bzs_compress_bound(src_size, eff_block);
}

static bulatlz_status zstd_prepare_codec(bulatlz_mf_workspace*          ws,
                                         void*                          codec_pipe,
                                         const bulatlz_resolved_params* p,
                                         uint32_t                       max_blk_len) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;
    if (p->pass >= 3u && zstd_use_s3(p) && max_blk_len > 0u) {
        const size_t ht3_bytes   = (size_t)p->ht3_bytes;
        bool         reallocated = false;
        if (!bulatlz_aligned_buf_ensure_capacity(&pipe->ht3,
                                                 ht3_bytes,
                                                 BULATLZ_PAGE_ALIGN,
                                                 true,
                                                 &reallocated)) {
            pipe->ht3_dirty        = false;
            pipe->ht3_zeroed_bytes = 0u;
            ws->last_error         = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
        if (reallocated) {
            pipe->ht3_dirty        = false;
            pipe->ht3_zeroed_bytes = ht3_bytes;
        } else if (pipe->ht3_dirty) {
            zstd_zero_ht3(pipe, ht3_bytes);
        } else if (ht3_bytes > pipe->ht3_zeroed_bytes) {
            memset(bulatlz_aligned_buf_u8(&pipe->ht3) + pipe->ht3_zeroed_bytes,
                   0,
                   ht3_bytes - pipe->ht3_zeroed_bytes);
            pipe->ht3_zeroed_bytes = ht3_bytes;
        }
        if ((size_t)max_blk_len > pipe->short_dist_cap) {
            uint32_t* sd = (uint32_t*)realloc(pipe->short_dist, (size_t)max_blk_len * sizeof(uint32_t));
            if (sd == NULL) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
            pipe->short_dist     = sd;
            pipe->short_dist_cap = (size_t)max_blk_len;
        }
    }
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

    pipe->frame_started       = false;
    pipe->use_s3              = zstd_use_s3(p);
    pipe->ht3_prev_hashed_end = 0u;
    if (p->pass >= 4u) {
        bulatlz_zstd_adaptive_price_init(&pipe->price_state, &pipe->parser_prices,
                                         p->min_match_len, p->max_match_len);
        bulatlz_match_buf_clear(&ws->blk_matches);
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

static inline void zstd_mark_ht3_dirty(bulatlz_zstd_pipeline* pipe) {
    pipe->ht3_dirty        = true;
    pipe->ht3_zeroed_bytes = 0u;
}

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

#define BULATLZ_HT3_WARMUP_PREFETCH 32u

static void zstd_ht3_warmup_range(bulatlz_ht3_entry* ht3,
                                  uint32_t           ht3_shift,
                                  const uint8_t*     real_buf,
                                  uint32_t           buf_logical_start,
                                  uint32_t           start_pos,
                                  uint32_t           end_pos) {
    uint32_t pos;
    if (start_pos >= end_pos) {
        return;
    }
    if (end_pos - start_pos > BULATLZ_HT3_WARMUP_PREFETCH) {
        uint32_t       ring[BULATLZ_HT3_WARMUP_PREFETCH];
        const uint32_t pref_end = end_pos - BULATLZ_HT3_WARMUP_PREFETCH;
        uint32_t       i;
        for (i = 0u; i < BULATLZ_HT3_WARMUP_PREFETCH; ++i) {
            uint32_t v4;
            memcpy(&v4, real_buf + ((start_pos + i) - buf_logical_start), sizeof(v4));
            ring[i] = (uint32_t)(v4 * BULATLZ_HASH3_K32) >> ht3_shift;
            bulatlz_prefetch_t0(&ht3[ring[i]]);
        }
        for (pos = start_pos; pos < pref_end; ++pos) {
            const uint32_t slot = (pos - start_pos) & (BULATLZ_HT3_WARMUP_PREFETCH - 1u);
            const uint32_t h    = ring[slot];
            uint32_t       cur4;
            uint32_t       fut4;
            uint32_t       fh;
            memcpy(&cur4, real_buf + (pos - buf_logical_start), sizeof(cur4));
            ht3[h].pos_p1 = pos + 1u;
            ht3[h].data4  = cur4;
            memcpy(&fut4,
                   real_buf + ((pos + BULATLZ_HT3_WARMUP_PREFETCH) - buf_logical_start),
                   sizeof(fut4));
            fh         = (uint32_t)(fut4 * BULATLZ_HASH3_K32) >> ht3_shift;
            ring[slot] = fh;
            bulatlz_prefetch_t0(&ht3[fh]);
        }
        for (pos = pref_end; pos < end_pos; ++pos) {
            const uint32_t slot = (pos - start_pos) & (BULATLZ_HT3_WARMUP_PREFETCH - 1u);
            const uint32_t h    = ring[slot];
            uint32_t       cur4;
            memcpy(&cur4, real_buf + (pos - buf_logical_start), sizeof(cur4));
            ht3[h].pos_p1 = pos + 1u;
            ht3[h].data4  = cur4;
        }
        return;
    }
    for (pos = start_pos; pos < end_pos; ++pos) {
        uint32_t cur4;
        uint32_t h;
        memcpy(&cur4, real_buf + (pos - buf_logical_start), sizeof(cur4));
        h             = (uint32_t)(cur4 * BULATLZ_HASH3_K32) >> ht3_shift;
        ht3[h].pos_p1 = pos + 1u;
        ht3[h].data4  = cur4;
    }
}

/*
 * Bit-exact scalar C tail for the last <= 5 positions of a chunk
 * (`pos >= logical_end - BULATLZ_OPT_ZSTD_S3_ASM_MARGIN`), matching the 8-byte
 * `{pos_p1, data4}` ASM kernel without reading past `logical_end`.
 * Inserts into `ht3` only when `avail >= 4` so every table slot stores 4 genuine bytes;
 * at `avail == 3` (`pos == logical_end - 3`), performs a lookup-only check clamped to 3 bytes
 * so streaming chunks remain bit-identical to single-shot compression.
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
        uint16_t       d16[32];
        const uint32_t avail = logical_end - pos;
        uint32_t       sdist = 0u;
        uint32_t       k;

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

        if (avail >= BULATLZ_OPT_ZSTD_MIN_LEN) {
            const uint8_t* const    pc  = real_buf + (pos - buf_logical_start);
            const uint32_t          v3  = (uint32_t)pc[0] | ((uint32_t)pc[1] << 8) | ((uint32_t)pc[2] << 16);
            const uint32_t          h   = (uint32_t)(v3 * BULATLZ_HASH3_K32) >> ctx->ht3_shift;
            const bulatlz_ht3_entry old = ctx->ht3[h];
            uint32_t                cur4;
            if (avail >= BULATLZ_OPT_ZSTD_SHORT_MAX_LEN) {
                memcpy(&cur4, pc, sizeof(cur4));
                ctx->ht3[h].pos_p1 = pos + 1u;
                ctx->ht3[h].data4  = cur4;
            } else {
                cur4 = v3;
            }
            if (old.pos_p1 != 0u) {
                const uint32_t dist = (pos + 1u) - old.pos_p1;
                if (dist >= 1u && dist <= ctx->short_max_dist) {
                    const uint32_t diff = cur4 ^ old.data4;
                    uint32_t       slen = (diff == 0u) ? 4u : (bulatlz_ctz32(diff) >> 3);
                    if (slen > avail) {
                        slen = avail;
                    }
                    sdist = (slen << BULATLZ_OPT_ZSTD_SHORT_LEN_SHIFT) | dist;
                    if (slen >= BULATLZ_OPT_ZSTD_MIN_LEN) {
                        const uint16_t of_p = prices->of_prices_lz[bulatlz_zstd_of_lz_index(dist)];
                        for (k = 0u; k <= slen - BULATLZ_OPT_ZSTD_MIN_LEN; ++k) {
                            if (of_p < d16[k]) {
                                d16[k] = of_p;
                            }
                        }
                    }
                }
            }
        }
        ctx->short_dist[pos - ctx->pos_start] = sdist;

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

    pipe->use_s3 = zstd_use_s3(p);

    if (!pipe->use_s3) {
        switch (p->parser_k) {
            case 2u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k2_avx2; break;
            case 3u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k3_avx2; break;
            case 4u: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k4_avx2; break;
            default: pipe->p3_fn = &bulatlz_asm_opt_parser_zstd_k5_avx2; break;
        }
        memset(&pipe->parser_ctx, 0, sizeof(pipe->parser_ctx));
        pipe->parser_ctx.src     = (const uint8_t*)runner->src_virt_base;
        pipe->parser_ctx.matches = matches;
        pipe->parser_ctx.prices  = &pipe->parser_prices;
        bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
        return;
    }

    {
        bulatlz_ht3_entry* const ht3             = (bulatlz_ht3_entry*)pipe->ht3.ptr;
        const size_t             ht3_bytes       = (size_t)p->ht3_bytes;
        const uint32_t           ht3_entries     = bulatlz_opt_zstd_ht3_entries(p->ht3_bits);
        const uint32_t           ht3_shift       = p->ht3_shift;
        const uint32_t           ht3_genuine_end = (runner->logical_end >= BULATLZ_OPT_ZSTD_SHORT_MAX_LEN)
                                                       ? (runner->logical_end - (BULATLZ_OPT_ZSTD_SHORT_MAX_LEN - 1u))
                                                       : 0u;
        const uint32_t           ht3_pfx_end     = (plan->src_offset < ht3_genuine_end)
                                                       ? plan->src_offset
                                                       : ht3_genuine_end;
        const uint32_t           raw_short_max   = (p->dict_size > 1u) ? (p->dict_size - 1u) : 0u;

        if (plan->table_action == BULATLZ_TABLE_RESET) {
            if (pipe->ht3_dirty) {
                zstd_zero_ht3(pipe, ht3_bytes);
            } else if (ht3_bytes > pipe->ht3_zeroed_bytes) {
                memset(bulatlz_aligned_buf_u8(&pipe->ht3) + pipe->ht3_zeroed_bytes,
                       0,
                       ht3_bytes - pipe->ht3_zeroed_bytes);
                pipe->ht3_zeroed_bytes = ht3_bytes;
            }
            if (ht3_pfx_end > plan->buf_logical_start) {
                const uint64_t warmup_cap   = (uint64_t)ht3_entries * (uint64_t)BULATLZ_OPT_ZSTD_HT3_WARMUP_MULT;
                uint32_t       warmup_start = plan->buf_logical_start;
                if ((uint64_t)(ht3_pfx_end - warmup_start) > warmup_cap) {
                    warmup_start = (uint32_t)((uint64_t)ht3_pfx_end - warmup_cap);
                }
                zstd_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, warmup_start, ht3_pfx_end);
                zstd_mark_ht3_dirty(pipe);
            }
            pipe->ht3_prev_hashed_end = ht3_pfx_end;
        } else if (plan->table_action == BULATLZ_TABLE_SHIFT) {
            const uint32_t ins_start = (pipe->ht3_prev_hashed_end > plan->buf_logical_start)
                                           ? pipe->ht3_prev_hashed_end
                                           : plan->buf_logical_start;
            if (ins_start < ht3_pfx_end) {
                zstd_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, ins_start, ht3_pfx_end);
                zstd_mark_ht3_dirty(pipe);
                pipe->ht3_prev_hashed_end = ht3_pfx_end;
            }
        } else {
            /* BULATLZ_TABLE_AGE */
            const uint32_t delta       = plan->age_delta;
            const uint32_t aged_hashed = (pipe->ht3_prev_hashed_end > delta)
                                             ? (pipe->ht3_prev_hashed_end - delta)
                                             : 0u;
            const uint32_t ins_start   = (aged_hashed > plan->buf_logical_start)
                                             ? aged_hashed
                                             : plan->buf_logical_start;
            if (pipe->ht3_dirty && delta > 0u) {
                uint32_t i;
                for (i = 0u; i < ht3_entries; ++i) {
                    const uint32_t v = ht3[i].pos_p1;
                    ht3[i].pos_p1    = (v > delta) ? (v - delta) : 0u;
                }
            }
            if (ins_start < ht3_pfx_end) {
                zstd_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, ins_start, ht3_pfx_end);
                zstd_mark_ht3_dirty(pipe);
                pipe->ht3_prev_hashed_end = ht3_pfx_end;
            } else {
                pipe->ht3_prev_hashed_end = aged_hashed;
            }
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
        pipe->parser_ctx.short_max_dist = (raw_short_max < BULATLZ_OPT_ZSTD_SHORT_MAX_DIST)
                                              ? raw_short_max
                                              : BULATLZ_OPT_ZSTD_SHORT_MAX_DIST;
        pipe->parser_ctx.ht3            = ht3;
        pipe->parser_ctx.ht3_shift      = ht3_shift;
        bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
    }
}

static uint64_t zstd_run_parser_step(bulatlz_mf_workspace* ws,
                                     void*                 codec_pipe,
                                     uint32_t              pos_start,
                                     uint32_t              pos_end,
                                     uint32_t              block_start) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;

    if (!pipe->use_s3) {
        pipe->parser_ctx.pos_start  = pos_start;
        pipe->parser_ctx.pos_end    = pos_end;
        pipe->parser_ctx.match_idx  = 0u;
        pipe->parser_ctx.best_flags = ws->best_dp_bytes + (pos_start - block_start);
        return pipe->p3_fn(&pipe->parser_ctx);
    }

    {
        const uint32_t safe_asm_end =
            (pipe->chunk_logical_end > BULATLZ_OPT_ZSTD_S3_ASM_MARGIN)
                ? (pipe->chunk_logical_end - BULATLZ_OPT_ZSTD_S3_ASM_MARGIN)
                : 0u;
        const uint32_t asm_end         = (pos_end < safe_asm_end) ? pos_end : safe_asm_end;
        const uint32_t ht3_genuine_end =
            (pipe->chunk_logical_end >= BULATLZ_OPT_ZSTD_SHORT_MAX_LEN)
                ? (pipe->chunk_logical_end - (BULATLZ_OPT_ZSTD_SHORT_MAX_LEN - 1u))
                : 0u;
        uint64_t       cost;

        pipe->parser_ctx.match_idx = 0u;

        if (pos_start < asm_end) {
            pipe->parser_ctx.pos_start  = pos_start;
            pipe->parser_ctx.pos_end    = asm_end;
            pipe->parser_ctx.best_flags = ws->best_dp_bytes + (pos_start - block_start);
            pipe->parser_ctx.short_dist = pipe->short_dist + (pos_start - block_start);
            cost                        = pipe->p3_fn(&pipe->parser_ctx);
            zstd_mark_ht3_dirty(pipe);
            if (asm_end > pipe->ht3_prev_hashed_end) {
                pipe->ht3_prev_hashed_end = asm_end;
            }
            if (asm_end < pos_end) {
                const uint32_t hashed       = (pos_end < ht3_genuine_end) ? pos_end : ht3_genuine_end;
                pipe->parser_ctx.pos_start  = asm_end;
                pipe->parser_ctx.pos_end    = pos_end;
                pipe->parser_ctx.best_flags = ws->best_dp_bytes + (asm_end - block_start);
                pipe->parser_ctx.short_dist = pipe->short_dist + (asm_end - block_start);
                cost                        = zstd_opt_parser_s3_tail_c(&pipe->parser_ctx,
                                                                        pipe->chunk_real_buf,
                                                                        pipe->chunk_buf_logical_start,
                                                                        pipe->chunk_logical_end);
                if (asm_end < hashed && hashed > pipe->ht3_prev_hashed_end) {
                    pipe->ht3_prev_hashed_end = hashed;
                }
            }
            return cost;
        }

        pipe->parser_ctx.pos_start  = pos_start;
        pipe->parser_ctx.pos_end    = pos_end;
        pipe->parser_ctx.best_flags = ws->best_dp_bytes + (pos_start - block_start);
        pipe->parser_ctx.short_dist = pipe->short_dist + (pos_start - block_start);
        cost                        = zstd_opt_parser_s3_tail_c(&pipe->parser_ctx,
                                                                pipe->chunk_real_buf,
                                                                pipe->chunk_buf_logical_start,
                                                                pipe->chunk_logical_end);
        if (pos_start < pos_end) {
            const uint32_t hashed = (pos_end < ht3_genuine_end) ? pos_end : ht3_genuine_end;
            if (pos_start < hashed) {
                zstd_mark_ht3_dirty(pipe);
                if (hashed > pipe->ht3_prev_hashed_end) {
                    pipe->ht3_prev_hashed_end = hashed;
                }
            }
        }
        return cost;
    }
}

static bulatlz_status zstd_finish_block(bulatlz_mf_workspace*  ws,
                                        void*                  codec_pipe,
                                        bulatlz_block_run_ctx* blk) {
    bulatlz_zstd_pipeline* const       pipe       = (bulatlz_zstd_pipeline*)codec_pipe;
    bulatlz_opt_parser_zstd_ctx* const c3         = &pipe->parser_ctx;
    const uint32_t                     block_len  = blk->next_block_end - blk->block_start;
    const bool                         is_final   = blk->is_final_chunk && (blk->next_block_end == blk->runner->logical_end);
    const uint8_t* const               block_src  = blk->runner->real_buf + (blk->block_start - blk->runner->buf_logical_start);
    const uint32_t                     cost_M     = c3->dp_M_cur >> BULATLZ_OPT_PARSER_LEN_BITS;
    const uint32_t                     cost_L     = (c3->dp_L - pipe->parser_prices.ll_prices[c3->litlen])
                                                    >> BULATLZ_OPT_PARSER_LEN_BITS;
    const bool                         end_in_lit = (cost_L < cost_M);
    uint32_t                           last_lits  = 0u;
    size_t                             written;

    ws->best_dp_bytes[block_len] = (uint8_t)(c3->dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);

    if (!bulatlz_traceback_opt_parser_zstd_block(ws->best_dp_bytes,
                                                 blk->block_start,
                                                 block_len,
                                                 end_in_lit,
                                                 ws->blk_matches.cur,
                                                 ws->blk_matches.pos,
                                                 ws->blk_matches.len,
                                                 ws->blk_matches.size,
                                                 pipe->use_s3 ? pipe->short_dist : NULL,
                                                 &pipe->parser_prices,
                                                 &pipe->block_seqs,
                                                 &last_lits,
                                                 &blk->total_literals,
                                                 &blk->total_match_toks)) {
        bulatlz_match_buf_clear(&ws->blk_matches);
        ws->last_error = "heap allocation failed";
        return BULATLZ_ERR_NOMEM;
    }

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
        bulatlz_match_buf_clear(&ws->blk_matches);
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
    bulatlz_match_buf_clear(&ws->blk_matches);
    return BULATLZ_OK;
}

static void zstd_reset_parser_block(void* codec_pipe) {
    bulatlz_zstd_pipeline* const pipe = (bulatlz_zstd_pipeline*)codec_pipe;
    bulatlz_reset_opt_parser_zstd_block(&pipe->parser_ctx);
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
    &zstd_run_parser_step,
    &zstd_finish_block,
    &zstd_reset_parser_block,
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
    free(pipe->short_dist);
    bulatlz_aligned_buf_destroy(&pipe->ht3);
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
