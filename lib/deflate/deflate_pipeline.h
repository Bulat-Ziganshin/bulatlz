/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_DEFLATE_PIPELINE_H
#define BULATLZ_DEFLATE_PIPELINE_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../include/bulatlz.h"
#include "../asm/x64_abi.h"
#include "../common/bits.h"
#include "../common/pipeline_common.h"
#include "../common/pipeline_utils.h"
#include "deflate_block_encoder.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Penalty for unused Huffman symbols (len == 0) */
#define BULATLZ_DEFLATE_UNUSED_SYM_BITS 15u

/* Exact RFC 1951 / extended 32-bit distance slot [0..63] matching `opt-parser-deflate.asm`. */
static inline uint32_t bulatlz_deflate_dist_slot(uint32_t dist) {
    uint32_t d;
    uint32_t lz;
    uint32_t ebits;
    assert(dist >= 1u);
    d     = dist - 1u;
    lz    = bulatlz_clz32(d | 2u);
    ebits = 30u - lz;
    return (ebits << 1) + (d >> ebits);
}

static inline void bulatlz_reset_opt_parser_deflate_block(bulatlz_opt_parser_ctx* ctx) {
    uint32_t i = 0u;
    ctx->cost_base = 0u;
    ctx->dp[0]     = 0u;
    for (i = 1u; i < 32u; ++i) {
        ctx->dp[i] = BULATLZ_OPT_PARSER_INF32;
    }
}

/*
 * Build fixed RFC 1951 Static Huffman initial prices scaled by BULATLZ_OPT_PARSER_BIT_SCALE = 256
 * and pre-packed for `bulatlz_asm_opt_parser_deflate_{,s3_}k{2,3,4,5}_avx2`.
 */
void bulatlz_init_deflate_static_prices(bulatlz_opt_parser_prices* prices, uint32_t min_match_len);

/* Rebuild `bulatlz_opt_parser_prices` from canonical Huffman code lengths returned by `bulatlz_deflate_block_encoder`. */
void bulatlz_update_deflate_opt_parser_prices_from_huffman(bulatlz_opt_parser_prices* prices,
                                                           const struct bdf_lens*     lens,
                                                           uint32_t                   min_match_len);

/*
 * Reconstruct the optimal sequence list for one block by walking `best_len_raw[1..block_len]`
 * backward and recovering each match's minimum-price distance from the block's Pass 2 SoA matches.
 * When `short_dist != NULL`, matches with `len <= BULATLZ_HT3_SHORT_MAX_LEN` also consider
 * packed `short_dist[cur] = (short_len << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist` alongside
 * `blk_matches` (zero src reads or memcmp).
 * Returns false on allocation failure.
 */
bool bulatlz_traceback_opt_parser_deflate_block(const uint8_t*                   best_len_raw,
                                                uint32_t                         block_start,
                                                uint32_t                         block_len,
                                                const uint32_t*                  blk_cur,
                                                const uint32_t*                  blk_pos,
                                                const uint32_t*                  blk_len,
                                                size_t                           blk_match_count,
                                                const uint32_t*                  short_dist,
                                                const bulatlz_opt_parser_prices* prices,
                                                bulatlz_deflate_seq_buf*         out_seqs,
                                                uint64_t*                        out_literals,
                                                uint64_t*                        out_matches);

/*
 * Codec-specific state for the reusable AVX2 Pass 1..4 DEFLATE compression pipeline.
 * Match-Finder and shared DP/traceback scratch buffers live in `bulatlz_mf_workspace`.
 */
typedef struct bulatlz_deflate_pipeline {
    bulatlz_opt_parser_prices            parser_prices;
    bulatlz_deflate_seq_buf              block_seqs;
    bulatlz_deflate_block_encoder        encoder;
    bulatlz_opt_parser_ctx               parser_ctx;
    bulatlz_opt_parser_deflate_kernel_fn p3_fn;
    const uint8_t*                       chunk_real_buf;
    uint32_t                             chunk_buf_logical_start;
    uint32_t                             chunk_logical_end;
    bool                                 use_s3;
} bulatlz_deflate_pipeline;

const bulatlz_codec_ops* bulatlz_deflate_codec_ops(void);
void                     bulatlz_deflate_pipeline_init(bulatlz_deflate_pipeline* pipe);
void                     bulatlz_deflate_pipeline_destroy(bulatlz_deflate_pipeline* pipe);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_DEFLATE_PIPELINE_H */
