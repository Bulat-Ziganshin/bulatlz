/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include "deflate_pipeline.h"

#include <string.h>

#define BULATLZ_DEFLATE_MAX_BLOCK_BYTES ((1u << 22) - 2u)
#define BULATLZ_DEFLATE_MAX_BLOCK_LIMIT                                           \
    ((BULATLZ_DEFLATE_MAX_BLOCK_BYTES < (uint32_t)BDF_SEQ_LITRUNLEN_MASK)         \
         ? BULATLZ_DEFLATE_MAX_BLOCK_BYTES                                        \
         : (uint32_t)BDF_SEQ_LITRUNLEN_MASK)

static const bulatlz_codec_spec k_deflate_spec = {
    (uint32_t)BDF_MAX_MATCH_OFFSET,  /* default_dict_size (32 KiB) */
    4u,                              /* default_min_match_len */
    (uint32_t)BDF_MAX_MATCH_LEN,     /* default_max_match_len (258) */
    128u << 10,                      /* default_block_size (128 KiB) */
    8u,                              /* default_chain_len */
    32u,                             /* default_fast_match_len */
    3u,                              /* default_parser_k */
    0u,                              /* default_ht3_bits (unused by DEFLATE) */
    128u << 10,                      /* default_hash_budget (128 KiB) */
    false,                           /* hash_budget_scales_with_dict */
    (uint32_t)BDF_MAX_MATCH_OFFSET,  /* max_dict_size (32768) */
    true,                            /* dict_limit_pass4_only */
    "DEFLATE pass 4 requires dict_size <= 32768",
    BULATLZ_DEFLATE_MAX_BLOCK_LIMIT, /* max_block_size */
    true,                            /* block_limit_pass4_only */
    "DEFLATE block_size too large",
    "DEFLATE output buffer overflow",
    false,                           /* supports_content_checksum */
    true,                            /* flush_emits_bytes */
    false,                           /* supports_raw_blocks */
    false                            /* supports_min_match_3 */
};

static const bulatlz_level_preset k_deflate_level_presets[BULATLZ_NUM_LEVELS] = {
    /* 8:  32 KiB dict, 128 KiB table, W=8  (hash_bits=11) */
    {32u << 10, (uint64_t)128u << 10,  8u, 0u},
    /* 9:  32 KiB dict, 128 KiB table, W=8  (hash_bits=11) */
    {32u << 10, (uint64_t)128u << 10,  8u, 0u},
    /* 10: 32 KiB dict, 256 KiB table, W=8  (hash_bits=12) */
    {32u << 10, (uint64_t)256u << 10,  8u, 0u},
    /* 11: 32 KiB dict, 256 KiB table, W=16 (hash_bits=11) */
    {32u << 10, (uint64_t)256u << 10, 16u, 0u},
    /* 12: 32 KiB dict, 256 KiB table, W=16 (hash_bits=11) */
    {32u << 10, (uint64_t)256u << 10, 16u, 0u},
    /* 13: 32 KiB dict, 512 KiB table, W=16 (hash_bits=12) */
    {32u << 10, (uint64_t)512u << 10, 16u, 0u},
    /* 14: 32 KiB dict, 512 KiB table, W=32 (hash_bits=11) */
    {32u << 10, (uint64_t)512u << 10, 32u, 0u},
    /* 15: 32 KiB dict, 512 KiB table, W=32 (hash_bits=11) */
    {32u << 10, (uint64_t)512u << 10, 32u, 0u}
};

static inline uint32_t deflate_sym_cost(uint8_t l) {
    return ((l != 0u) ? (uint32_t)l : BULATLZ_DEFLATE_UNUSED_SYM_BITS) * BULATLZ_OPT_PARSER_BIT_SCALE;
}

void bulatlz_init_deflate_static_prices(bulatlz_opt_parser_prices* prices, uint32_t min_match_len) {
    uint32_t slot = 0u;
    uint32_t b    = 0u;
    uint32_t len  = 0u;

    for (slot = 0u; slot < 64u; ++slot) {
        const uint32_t extra      = (slot < 4u) ? 0u : ((slot >> 1) - 1u);
        prices->dist_prices[slot] = (uint16_t)((5u + extra) * BULATLZ_OPT_PARSER_BIT_SCALE);
    }

    for (b = 0u; b < 256u; ++b) {
        const uint32_t bits   = (b <= 143u) ? 8u : 9u;
        prices->lit_prices[b] = (bits * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_PARSER_LEN_BITS;
    }

    prices->len_packed[bulatlz_opt_parser_dp_slot(0u)] = 0u; /* len = 1 (overwritten by literal) */
    for (len = 2u; len <= BULATLZ_OPT_PARSER_MAX_LEN; ++len) {
        const uint32_t k      = len - 1u;
        uint32_t       packed = 0u;
        if (len < min_match_len || len < 3u) {
            packed = BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | k;
        } else {
            /*
             * RFC 1951 Static Huffman symbols 257..272 (lengths 3..32) all have 7-bit base codewords:
             *   len  3..10: 7 + 0 = 7 bits
             *   len 11..18: 7 + 1 = 8 bits
             *   len 19..32: 7 + 2 = 9 bits
             */
            const uint32_t bits = (len <= 10u) ? 7u : ((len <= 18u) ? 8u : 9u);
            packed              = ((bits * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_PARSER_LEN_BITS) | k;
        }
        prices->len_packed[bulatlz_opt_parser_dp_slot(k)] = packed;
    }
}

void bulatlz_update_opt_parser_prices_from_huffman(bulatlz_opt_parser_prices* prices,
                                                   const struct bdf_lens*     lens,
                                                   uint32_t                   min_match_len) {
    uint32_t slot = 0u;
    uint32_t b    = 0u;
    uint32_t len  = 0u;

    for (slot = 0u; slot < 30u; ++slot) {
        const uint32_t cost = deflate_sym_cost(lens->offset[slot])
                            + (uint32_t)bdf_extra_offset_bits[slot] * BULATLZ_OPT_PARSER_BIT_SCALE;
        prices->dist_prices[slot] = (uint16_t)cost;
    }
    for (slot = 30u; slot < 64u; ++slot) {
        const uint32_t extra      = (slot >> 1) - 1u;
        prices->dist_prices[slot] = (uint16_t)((BULATLZ_DEFLATE_UNUSED_SYM_BITS + extra) * BULATLZ_OPT_PARSER_BIT_SCALE);
    }

    for (b = 0u; b < 256u; ++b) {
        prices->lit_prices[b] = deflate_sym_cost(lens->litlen[b]) << BULATLZ_OPT_PARSER_LEN_BITS;
    }

    prices->len_packed[bulatlz_opt_parser_dp_slot(0u)] = 0u;
    for (len = 2u; len <= BULATLZ_OPT_PARSER_MAX_LEN; ++len) {
        const uint32_t k      = len - 1u;
        uint32_t       packed = 0u;
        if (len < min_match_len || len < 3u) {
            packed = BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | k;
        } else {
            const uint8_t  lslot = bdf_length_slot[len];
            const uint32_t cost  = deflate_sym_cost(lens->litlen[257u + lslot])
                                 + (uint32_t)bdf_extra_length_bits[lslot] * BULATLZ_OPT_PARSER_BIT_SCALE;
            packed = (cost << BULATLZ_OPT_PARSER_LEN_BITS) | k;
        }
        prices->len_packed[bulatlz_opt_parser_dp_slot(k)] = packed;
    }
}

bool bulatlz_traceback_opt_parser_block(const uint8_t*                   best_len_raw,
                                        uint32_t                         block_start,
                                        uint32_t                         block_len,
                                        const uint32_t*                  blk_cur,
                                        const uint32_t*                  blk_pos,
                                        const uint32_t*                  blk_len,
                                        size_t                           blk_match_count,
                                        const bulatlz_opt_parser_prices* prices,
                                        bulatlz_deflate_seq_buf*         out_seqs,
                                        uint64_t*                        out_literals,
                                        uint64_t*                        out_matches) {
    uint32_t cur          = block_len;
    size_t   m_idx        = blk_match_count;
    uint32_t lit_run      = 0u;
    uint16_t pending_len  = 0u;
    uint16_t pending_dist = 0u;
    uint64_t lits         = 0u;
    uint64_t mats         = 0u;

    bulatlz_deflate_seq_buf_clear(out_seqs);

    while (cur > 0u) {
        const uint32_t len = (uint32_t)(best_len_raw[cur] & 31u) + 1u;
        assert(len >= 1u && len <= cur);
        cur -= len;

        if (len == 1u) {
            ++lit_run;
            ++lits;
            continue;
        }

        {
            const uint32_t      abs_pos    = block_start + cur;
            uint32_t            best_dist  = 0u;
            uint32_t            best_price = UINT32_MAX;
            size_t              scan;
            bulatlz_deflate_seq seq;

            while (m_idx > 0u && blk_cur[m_idx - 1u] > abs_pos) {
                --m_idx;
            }

            scan = m_idx;
            while (scan > 0u && blk_cur[scan - 1u] == abs_pos) {
                --scan;
                if (blk_len[scan] >= len) {
                    const uint32_t dist  = abs_pos - blk_pos[scan];
                    const uint32_t price = prices->dist_prices[bulatlz_deflate_dist_slot(dist)];
                    if (price < best_price) {
                        best_price = price;
                        best_dist  = dist;
                    }
                }
            }
            m_idx = scan;
            assert(best_dist >= 1u && best_dist <= BDF_MAX_MATCH_OFFSET);

            seq.lit_len   = lit_run;
            seq.match_len = pending_len;
            seq.offset    = pending_dist;
            if (!bulatlz_deflate_seq_buf_push(out_seqs, seq)) {
                return false;
            }
            pending_len  = (uint16_t)len;
            pending_dist = (uint16_t)best_dist;
            lit_run      = 0u;
            ++mats;
        }
    }

    {
        bulatlz_deflate_seq tail_seq;
        tail_seq.lit_len   = lit_run;
        tail_seq.match_len = pending_len;
        tail_seq.offset    = pending_dist;
        if (!bulatlz_deflate_seq_buf_push(out_seqs, tail_seq)) {
            return false;
        }
    }

    {
        size_t lo = 0u;
        size_t hi = out_seqs->size;
        while (lo + 1u < hi) {
            const bulatlz_deflate_seq tmp = out_seqs->data[lo];
            --hi;
            out_seqs->data[lo] = out_seqs->data[hi];
            out_seqs->data[hi] = tmp;
            ++lo;
        }
    }

    *out_literals += lits;
    *out_matches  += mats;
    return true;
}

static size_t deflate_compress_bound(size_t src_size, uint32_t eff_block) {
    const size_t est_blocks = (src_size > 0u) ? (((src_size - 1u) / (size_t)eff_block) + 1u) : (size_t)1u;
    const size_t base       = bdf_compress_bound(src_size);
    if (base == 0u || est_blocks > (SIZE_MAX - base) / (size_t)6u) {
        return 0u;
    }
    return base + est_blocks * (size_t)6u;
}

static bulatlz_status deflate_prepare_codec(bulatlz_mf_workspace*          ws,
                                            void*                          codec_pipe,
                                            const bulatlz_resolved_params* p,
                                            uint32_t                       max_blk_len) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    if (p->pass >= 4u) {
        if (max_blk_len > 0u) {
            const size_t est_seqs = (size_t)max_blk_len / (size_t)BDF_MIN_MATCH_LEN + 2u;
            if (pipe->block_seqs.cap < est_seqs) {
                if (!bulatlz_deflate_seq_buf_reserve(&pipe->block_seqs, est_seqs)) {
                    ws->last_error = "heap allocation failed";
                    return BULATLZ_ERR_NOMEM;
                }
            }
        }
        if (pipe->encoder.state == NULL) {
            if (!bulatlz_deflate_block_encoder_init(&pipe->encoder)) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
        }
        if (max_blk_len > 0u &&
            (max_blk_len > pipe->encoder.max_block_size || pipe->encoder.seqs == NULL)) {
            if (!bulatlz_deflate_block_encoder_prepare_block_cap(&pipe->encoder, max_blk_len)) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
        }
    }
    return BULATLZ_OK;
}

static bulatlz_status deflate_begin_codec(bulatlz_mf_workspace*          ws,
                                          void*                          codec_pipe,
                                          const bulatlz_resolved_params* p,
                                          uint64_t                       pledged_src_size,
                                          uint32_t                       flags) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    (void)pledged_src_size;
    (void)flags;

    if (p->pass >= 3u) {
        bulatlz_init_deflate_static_prices(&pipe->parser_prices, p->min_match_len);
    }
    if (p->pass >= 4u) {
        bulatlz_match_buf_clear(&ws->blk_matches);
        bulatlz_deflate_block_encoder_reset_stream(&pipe->encoder);
    }
    return BULATLZ_OK;
}

#ifdef BULATLZ_HAS_ASM

static bulatlz_status deflate_flush_empty(bulatlz_mf_workspace* ws,
                                          void*                 codec_pipe,
                                          uint8_t*              dst,
                                          size_t                dst_cap,
                                          size_t*               out_written) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    bulatlz_deflate_block_encoder_begin_chunk(&pipe->encoder, dst, dst_cap);
    bulatlz_deflate_block_encoder_emit_sync_flush(&pipe->encoder);
    if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder)) {
        ws->last_error = k_deflate_spec.dst_overflow_err;
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    *out_written = bulatlz_deflate_block_encoder_bytes_written(&pipe->encoder);
    return BULATLZ_OK;
}

static bulatlz_status deflate_finish_empty(bulatlz_mf_workspace*          ws,
                                           void*                          codec_pipe,
                                           const bulatlz_resolved_params* p,
                                           uint8_t*                       dst,
                                           size_t                         dst_cap,
                                           size_t*                        out_written) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    size_t                          written;
    (void)p;

    bulatlz_deflate_block_encoder_begin_chunk(&pipe->encoder, dst, dst_cap);
    bulatlz_deflate_block_encoder_encode_empty_final_block(&pipe->encoder);
    written = bulatlz_deflate_block_encoder_finish_stream(&pipe->encoder);
    if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder) || written == 0u) {
        ws->last_error = k_deflate_spec.dst_overflow_err;
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    *out_written = written;
    return BULATLZ_OK;
}

static bulatlz_status deflate_begin_chunk(bulatlz_mf_workspace*          ws,
                                          void*                          codec_pipe,
                                          const bulatlz_resolved_params* p,
                                          const bulatlz_chunk_plan*      plan,
                                          uint8_t*                       dst,
                                          size_t                         dst_cap) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    (void)ws;
    (void)p;
    (void)plan;
    bulatlz_deflate_block_encoder_begin_chunk(&pipe->encoder, dst, dst_cap);
    return BULATLZ_OK;
}

static void deflate_init_parser(bulatlz_mf_workspace*          ws,
                                void*                          codec_pipe,
                                const bulatlz_resolved_params* p,
                                const bulatlz_chunk_plan*      plan,
                                const bulatlz_mf_runner*       runner) {
    bulatlz_deflate_pipeline* const pipe      = (bulatlz_deflate_pipeline*)codec_pipe;
    const uint32_t* const           out_cur   = bulatlz_aligned_buf_u32(&ws->matches);
    const uint32_t* const           out_match = out_cur + BULATLZ_OUT_STRIDE_U32;
    const uint32_t* const           out_len   = out_cur + 2u * BULATLZ_OUT_STRIDE_U32;
    (void)plan;

    pipe->p3_fn = (p->parser_k == 3u)
                      ? &bulatlz_asm_opt_parser_deflate_k3_avx2
                      : ((p->parser_k == 4u)
                             ? &bulatlz_asm_opt_parser_deflate_k4_avx2
                             : &bulatlz_asm_opt_parser_deflate_k5_avx2);
    memset(&pipe->parser_ctx, 0, sizeof(pipe->parser_ctx));
    pipe->parser_ctx.src       = (const uint8_t*)runner->src_virt_base;
    pipe->parser_ctx.match_cur = out_cur;
    pipe->parser_ctx.match_pos = out_match;
    pipe->parser_ctx.match_len = out_len;
    pipe->parser_ctx.prices    = &pipe->parser_prices;
    bulatlz_reset_opt_parser_block(&pipe->parser_ctx);
}

static uint64_t deflate_run_parser_step(bulatlz_mf_workspace* ws,
                                        void*                 codec_pipe,
                                        uint32_t              pos_start,
                                        uint32_t              pos_end,
                                        uint32_t              block_start) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    pipe->parser_ctx.pos_start = pos_start;
    pipe->parser_ctx.pos_end   = pos_end;
    pipe->parser_ctx.match_idx = 0u;
    pipe->parser_ctx.best_len  = ws->best_dp_bytes + (pos_start - block_start);
    return pipe->p3_fn(&pipe->parser_ctx);
}

static bulatlz_status deflate_finish_block(bulatlz_mf_workspace*  ws,
                                           void*                  codec_pipe,
                                           bulatlz_block_run_ctx* blk) {
    bulatlz_deflate_pipeline* const pipe      = (bulatlz_deflate_pipeline*)codec_pipe;
    const uint32_t                  block_len = blk->next_block_end - blk->block_start;
    const bool                      is_final  = blk->is_final_chunk && (blk->next_block_end == blk->runner->logical_end);
    const uint8_t* const            block_src = blk->runner->real_buf + (blk->block_start - blk->runner->buf_logical_start);
    const struct bdf_lens*          lens;

    ws->best_dp_bytes[block_len] = (uint8_t)pipe->parser_ctx.dp[0];
    if (!bulatlz_traceback_opt_parser_block(ws->best_dp_bytes,
                                            blk->block_start,
                                            block_len,
                                            ws->blk_matches.cur,
                                            ws->blk_matches.pos,
                                            ws->blk_matches.len,
                                            ws->blk_matches.size,
                                            &pipe->parser_prices,
                                            &pipe->block_seqs,
                                            &blk->total_literals,
                                            &blk->total_match_toks)) {
        bulatlz_match_buf_clear(&ws->blk_matches);
        ws->last_error = "heap allocation failed";
        return BULATLZ_ERR_NOMEM;
    }
    lens = bulatlz_deflate_block_encoder_encode_block(&pipe->encoder,
                                                      block_src,
                                                      block_len,
                                                      pipe->block_seqs.data,
                                                      pipe->block_seqs.size,
                                                      is_final);
    if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder)) {
        ws->last_error = k_deflate_spec.dst_overflow_err;
        bulatlz_match_buf_clear(&ws->blk_matches);
        return BULATLZ_ERR_DST_TOO_SMALL;
    }
    if (!is_final) {
        bulatlz_update_opt_parser_prices_from_huffman(&pipe->parser_prices, lens, blk->params->min_match_len);
    }
    bulatlz_match_buf_clear(&ws->blk_matches);
    return BULATLZ_OK;
}

static void deflate_reset_parser_block(void* codec_pipe) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    bulatlz_reset_opt_parser_block(&pipe->parser_ctx);
}

static bulatlz_status deflate_finish_chunk(bulatlz_mf_workspace* ws,
                                           void*                 codec_pipe,
                                           bulatlz_end_op        end_op,
                                           size_t*               io_dst_pos) {
    bulatlz_deflate_pipeline* const pipe = (bulatlz_deflate_pipeline*)codec_pipe;
    if (end_op == BULATLZ_END_FINISH) {
        const size_t written = bulatlz_deflate_block_encoder_finish_stream(&pipe->encoder);
        if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder) || written == 0u) {
            ws->last_error = k_deflate_spec.dst_overflow_err;
            return BULATLZ_ERR_DST_TOO_SMALL;
        }
        *io_dst_pos = written;
    } else if (end_op == BULATLZ_END_FLUSH) {
        bulatlz_deflate_block_encoder_emit_sync_flush(&pipe->encoder);
        if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder)) {
            ws->last_error = k_deflate_spec.dst_overflow_err;
            return BULATLZ_ERR_DST_TOO_SMALL;
        }
        *io_dst_pos = bulatlz_deflate_block_encoder_bytes_written(&pipe->encoder);
    } else {
        if (bulatlz_deflate_block_encoder_overflow(&pipe->encoder)) {
            ws->last_error = k_deflate_spec.dst_overflow_err;
            return BULATLZ_ERR_DST_TOO_SMALL;
        }
        *io_dst_pos = bulatlz_deflate_block_encoder_bytes_written(&pipe->encoder);
    }
    return BULATLZ_OK;
}

#endif /* BULATLZ_HAS_ASM */

static const bulatlz_codec_ops k_deflate_ops = {
    BULATLZ_CODEC_DEFLATE,
    &k_deflate_spec,
    k_deflate_level_presets,
    &deflate_compress_bound,
    &deflate_prepare_codec,
    &deflate_begin_codec
#ifdef BULATLZ_HAS_ASM
    ,
    &deflate_flush_empty,
    &deflate_finish_empty,
    &deflate_begin_chunk,
    &deflate_init_parser,
    &deflate_run_parser_step,
    &deflate_finish_block,
    &deflate_reset_parser_block,
    &deflate_finish_chunk
#endif
};

const bulatlz_codec_ops* bulatlz_deflate_codec_ops(void) {
    return &k_deflate_ops;
}

void bulatlz_deflate_pipeline_init(bulatlz_deflate_pipeline* pipe) {
    memset(pipe, 0, sizeof(*pipe));
}

void bulatlz_deflate_pipeline_destroy(bulatlz_deflate_pipeline* pipe) {
    if (pipe == NULL) {
        return;
    }
    bulatlz_deflate_block_encoder_destroy(&pipe->encoder);
    bulatlz_deflate_seq_buf_destroy(&pipe->block_seqs);
    memset(pipe, 0, sizeof(*pipe));
}
