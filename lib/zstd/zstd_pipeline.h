/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_ZSTD_PIPELINE_H
#define BULATLZ_ZSTD_PIPELINE_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/bulatlz.h"
#include "../3rd-party/libzstd/zstd_backend_c.h"
#include "../asm/x64_abi.h"
#include "../common/bits.h"
#include "../common/pipeline_common.h"
#include "../common/pipeline_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BULATLZ_ZSTD_NUM_LL_CODES 36u
#define BULATLZ_ZSTD_NUM_OF_CODES 32u
#define BULATLZ_ZSTD_MAX_LIT_BITS 11u
#define BULATLZ_ZSTD_MAX_LL_BITS  11u
#define BULATLZ_ZSTD_MAX_ML_BITS  11u
#define BULATLZ_ZSTD_MAX_OF_BITS  10u

/* Growable per-block sequence buffer for Zstd blocks. */
BULATLZ_DEFINE_SEQ_BUF(bulatlz_zstd_seq_buf, struct bzs_sequence)

/* Reversed index into bulatlz_opt_parser_zstd_prices::of_prices_lz[64], matching ASM `add r3, 3; lzcnt r3, r3`. */
static inline uint32_t bulatlz_zstd_of_lz_index(uint32_t dist) {
    uint64_t off_base;
    assert(dist >= 1u);
    off_base = (uint64_t)dist + 3u;
    return bulatlz_clz64(off_base);
}

/* Exact RFC 8878 offset code (no repcodes) in [2..31]. */
static inline uint32_t bulatlz_zstd_of_code(uint32_t dist) {
    const uint32_t hb = 63u - bulatlz_zstd_of_lz_index(dist);
    return (hb < BULATLZ_ZSTD_NUM_OF_CODES - 1u) ? hb : (BULATLZ_ZSTD_NUM_OF_CODES - 1u);
}

/*
 * Compute minimal RFC 8878 windowLog in [10..31] covering both the effective dictionary
 * window (including `prefix_size` bytes of external pre-stream history) and the effective
 * block size for an input of `pledged_src_size` bytes (or BULATLZ_CONTENTSIZE_UNKNOWN).
 */
static inline uint32_t bulatlz_zstd_window_log_u64(uint32_t dict_size,
                                                   uint32_t block_size,
                                                   uint64_t pledged_src_size,
                                                   uint64_t prefix_size) {
    const uint64_t total_span = (pledged_src_size == BULATLZ_CONTENTSIZE_UNKNOWN)
                                    ? UINT64_MAX
                                    : ((prefix_size <= UINT64_MAX - pledged_src_size)
                                           ? (prefix_size + pledged_src_size)
                                           : UINT64_MAX);
    const uint32_t eff_dict   = ((uint64_t)dict_size < total_span) ? dict_size : (uint32_t)total_span;
    const uint32_t eff_block  = (pledged_src_size == BULATLZ_CONTENTSIZE_UNKNOWN ||
                                 (uint64_t)block_size < pledged_src_size)
                                    ? block_size
                                    : (uint32_t)pledged_src_size;
    const uint32_t need       = (eff_dict > eff_block) ? eff_dict : eff_block;
    uint64_t       pow2;
    uint32_t       wlog;
    if (need <= (1u << BZS_MIN_WINDOW_LOG)) {
        return (uint32_t)BZS_MIN_WINDOW_LOG;
    }
    pow2 = bulatlz_next_pow2((uint64_t)need);
    wlog = bulatlz_ctz64(pow2);
    if (wlog > (uint32_t)BZS_MAX_WINDOW_LOG) {
        return (uint32_t)BZS_MAX_WINDOW_LOG;
    }
    return wlog;
}

static inline uint32_t bulatlz_zstd_window_log(uint32_t dict_size, uint32_t block_size, size_t src_size) {
    return bulatlz_zstd_window_log_u64(dict_size, block_size, (uint64_t)src_size, 0u);
}

static inline void bulatlz_reset_opt_parser_zstd_block(bulatlz_opt_parser_zstd_ctx* ctx) {
    uint32_t i = 0u;
    ctx->cost_base = 0u;
    ctx->dp_M_cur  = 0u;
    ctx->dp_M_p1   = BULATLZ_OPT_ZSTD_INF_STATE;
    ctx->dp_L      = BULATLZ_OPT_ZSTD_INF_STATE;
    ctx->litlen    = 0u;
    ctx->dp[0]     = BULATLZ_OPT_ZSTD_INF_STATE; /* dp_M[2] */
    for (i = 1u; i < 32u; ++i) {
        ctx->dp[i] = BULATLZ_OPT_PARSER_INF32;
    }
}

static inline void bulatlz_reset_opt_parser_zstd_lit_cont(bulatlz_opt_parser_zstd_ctx*          ctx,
                                                          const bulatlz_opt_parser_zstd_prices* prices,
                                                          uint32_t                              litlen) {
    uint32_t i = 0u;
    ctx->cost_base = 0u;
    ctx->dp_M_cur  = BULATLZ_OPT_ZSTD_INF_STATE;
    ctx->dp_M_p1   = BULATLZ_OPT_ZSTD_INF_STATE;
    ctx->litlen    = (litlen <= BULATLZ_OPT_ZSTD_MAX_LL) ? litlen : BULATLZ_OPT_ZSTD_MAX_LL;
    ctx->dp_L      = prices->ll_prices[ctx->litlen];
    ctx->dp[0]     = BULATLZ_OPT_ZSTD_INF_STATE; /* dp_M[2] */
    for (i = 1u; i < 32u; ++i) {
        ctx->dp[i] = BULATLZ_OPT_PARSER_INF32;
    }
}

/*
 * Per-block smoothed frequency model rebuilding `bulatlz_opt_parser_zstd_prices` between blocks.
 * Bit-exact with `lz::engine::ZstdPriceModel` using `freq_divisor = 2.0`.
 */
typedef struct bulatlz_zstd_adaptive_price_state {
    uint32_t min_match_len;
    uint32_t max_match_len;
    uint32_t min_ml_code;
    uint32_t max_ml_code;
    uint32_t lit_freq[256];
    uint32_t ll_freq[BULATLZ_ZSTD_NUM_LL_CODES];
    uint32_t ml_freq[BULATLZ_ZSTD_NUM_ML_CODES];
    uint32_t of_freq[BULATLZ_ZSTD_NUM_OF_CODES];
} bulatlz_zstd_adaptive_price_state;

/* Rebuilds `diff_ll[0..128]` from `ll_prices[0..128]`. */
void bulatlz_rebuild_zstd_diff_ll(bulatlz_opt_parser_zstd_prices* prices);

/*
 * Build fixed RFC 8878 Block 0 default prices (uniform 8-bit literals + predefined FSE weights),
 * bit-exact with `lz::engine::ZstdPriceModel::init(min_match_len, max_match_len)`.
 */
void bulatlz_init_zstd_default_prices(bulatlz_opt_parser_zstd_prices* prices,
                                      uint32_t                        min_match_len,
                                      uint32_t                        max_match_len);

void bulatlz_zstd_adaptive_price_rebuild(bulatlz_zstd_adaptive_price_state* st,
                                         bulatlz_opt_parser_zstd_prices*    prices,
                                         const uint32_t*                    block_lit_freq,
                                         uint32_t                           block_lits);

void bulatlz_zstd_adaptive_price_init(bulatlz_zstd_adaptive_price_state* st,
                                      bulatlz_opt_parser_zstd_prices*    prices,
                                      uint32_t                           min_match_len,
                                      uint32_t                           max_match_len);

void bulatlz_zstd_adaptive_price_update_from_block(bulatlz_zstd_adaptive_price_state* st,
                                                   bulatlz_opt_parser_zstd_prices*    prices,
                                                   const uint8_t*                     src_block,
                                                   const struct bzs_sequence*         seqs,
                                                   size_t                             num_seqs,
                                                   uint32_t                           last_lit_len);

/*
 * Reconstruct the optimal Zstd sequence list (`bzs_sequence[]` + `last_lit_len`) for one block
 * by walking `best_flags[0..block_len]` backward from `(cur = block_len, in_lit = end_in_lit)`.
 * When `short_dist != NULL`, matches with `len <= BULATLZ_HT3_SHORT_MAX_LEN` also consider
 * packed `short_dist[cur] = (short_len << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist` alongside
 * `blk_matches` (zero src reads or memcmp).
 * When `num_long_matches > 0`, sorted side-band `long_matches[]` entries (len > 34) are
 * matched by `cur == long_matches[w].end_rel` before inspecting `best_flags[cur]`.
 * Returns false on allocation failure.
 */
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
                                                uint64_t*                             out_matches);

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
                                             uint64_t*                             out_matches);

/*
 * Codec-specific state for the reusable AVX2 Pass 1..4 Zstandard compression pipeline.
 * Match-Finder and shared DP/traceback scratch buffers live in `bulatlz_mf_workspace`.
 */
typedef struct bulatlz_zstd_pipeline {
    bulatlz_opt_parser_zstd_prices    parser_prices;
    bulatlz_zstd_adaptive_price_state price_state;
    bulatlz_zstd_seq_buf              block_seqs;
    struct bzs_state*                 encoder_state;
    bulatlz_opt_parser_zstd_ctx       parser_ctx;
    bulatlz_opt_zstd_long_match       long_matches[BULATLZ_OPT_ZSTD_LONG_MATCH_CAP];
    bulatlz_opt_parser_zstd_kernel_fn p3_fn;
    const uint8_t*                    chunk_real_buf;
    uint32_t                          chunk_buf_logical_start;
    uint32_t                          chunk_logical_end;
    bool                              use_s3;
    bool                              frame_started;
} bulatlz_zstd_pipeline;

const bulatlz_codec_ops* bulatlz_zstd_codec_ops(void);
void                     bulatlz_zstd_pipeline_init(bulatlz_zstd_pipeline* pipe);
void                     bulatlz_zstd_pipeline_destroy(bulatlz_zstd_pipeline* pipe);
bulatlz_status           bulatlz_zstd_pipeline_write_frame_header(const bulatlz_params* params,
                                                                  uint64_t              pledged_src_size,
                                                                  uint8_t*              dst,
                                                                  size_t                dst_cap,
                                                                  size_t*               out_size);
void                     bulatlz_zstd_xxh64_init(uint64_t state[11]);
void                     bulatlz_zstd_xxh64_update(uint64_t state[11], const void* src, size_t src_size);
uint64_t                 bulatlz_zstd_xxh64_digest(const uint64_t state[11]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_ZSTD_PIPELINE_H */
