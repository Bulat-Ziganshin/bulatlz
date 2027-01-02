/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include "pipeline_common.h"

#include <stdlib.h>
#include <string.h>

#include "cpu_features.h"

static inline size_t bulatlz_pc_min_size(size_t a, size_t b) {
    return (a < b) ? a : b;
}

static inline uint64_t bulatlz_pc_max_u64(uint64_t a, uint64_t b) {
    return (a > b) ? a : b;
}

#ifdef BULATLZ_HAS_ASM
static inline uint64_t bulatlz_pc_min_u64(uint64_t a, uint64_t b) {
    return (a < b) ? a : b;
}
#endif

void bulatlz_mf_workspace_init(bulatlz_mf_workspace* ws) {
    memset(ws, 0, sizeof(*ws));
    ws->last_error = "";
}

void bulatlz_mf_workspace_destroy(bulatlz_mf_workspace* ws) {
    if (ws == NULL) {
        return;
    }
    bulatlz_match_buf_destroy(&ws->blk_matches);
    free(ws->short_dist);
    free(ws->first_match);
    free(ws->best_dp_raw);
    bulatlz_aligned_buf_destroy(&ws->lut);
    bulatlz_aligned_buf_destroy(&ws->matches);
    bulatlz_aligned_buf_destroy(&ws->candidates);
    bulatlz_aligned_buf_destroy(&ws->prefetch_indexes);
    bulatlz_aligned_buf_destroy(&ws->ht3);
    bulatlz_aligned_buf_destroy(&ws->hashtable);
    memset(ws, 0, sizeof(*ws));
}

void bulatlz_mf_workspace_reset_stream(bulatlz_mf_workspace* ws) {
    memset(&ws->stream, 0, sizeof(ws->stream));
}

bulatlz_status bulatlz_mf_workspace_get_info(const bulatlz_mf_workspace* ws, bulatlz_cctx_info* out_info) {
    if (!ws->has_info) {
        return BULATLZ_ERR_INVALID_STATE;
    }
    *out_info = ws->last_info;
    return BULATLZ_OK;
}

const char* bulatlz_mf_workspace_error_message(const bulatlz_mf_workspace* ws) {
    if (ws == NULL || ws->last_error == NULL) {
        return "";
    }
    return ws->last_error;
}

static bulatlz_status pipeline_resolve_and_validate(bulatlz_mf_workspace*     ws,
                                                    const bulatlz_codec_spec* spec,
                                                    const bulatlz_params*     raw,
                                                    bulatlz_resolved_params*  out) {
    bulatlz_isa    active_isa = BULATLZ_ISA_NONE;
    bulatlz_status st;
    uint32_t       pass;
    uint32_t       N;
    uint32_t       pass1_N;
    uint32_t       W;
    uint32_t       M;
    uint32_t       K;
    uint32_t       max_len;
    uint32_t       dict_size;
    uint32_t       block_size;
    uint32_t       hash_bits;
    uint32_t       max_hb;
    uint32_t       ht3_bits = 0u;
    uint64_t       rows;
    uint64_t       table_bytes;

    ws->last_error = "";
    st             = bulatlz_resolve_isa(raw->isa, &active_isa, &ws->last_error);
    if (st != BULATLZ_OK) {
        return st;
    }
    (void)active_isa;

    memset(out, 0, sizeof(*out));

    pass = (raw->pass == (uint32_t)BULATLZ_PASS_DEFAULT)
               ? (uint32_t)BULATLZ_PASS_ENCODE
               : raw->pass;
    if (pass < 1u || pass > 4u) {
        ws->last_error = "pass must be in 0..4";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    N = (raw->min_match_len != 0u) ? raw->min_match_len : spec->default_min_match_len;
    if (spec->supports_min_match_3) {
        if (N != 3u && N != 4u && N != 5u) {
            ws->last_error = "min_match_len must be 3, 4, or 5";
            return BULATLZ_ERR_INVALID_PARAM;
        }
    } else if (N != 4u && N != 5u) {
        ws->last_error = "min_match_len must be 4 or 5";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    pass1_N = (N == 3u) ? spec->pass1_min_match_len_for_n3 : N;

    W = (raw->chain_len != 0u) ? raw->chain_len : spec->default_chain_len;
    if (W != 8u && W != 16u && W != 32u) {
        ws->last_error = "chain_len (W) must be 8, 16, or 32";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    M = (raw->fast_match_len != 0u) ? raw->fast_match_len : spec->default_fast_match_len;
    if (M != 32u && M != 64u) {
        ws->last_error = "fast_match_len (M) must be 32 or 64";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    {
        const uint32_t auto_k = (W == 8u) ? spec->default_parser_k_w8 : spec->default_parser_k;
        K                     = (raw->parser_k != 0u) ? raw->parser_k : auto_k;
    }
    if (K != 2u && K != 3u && K != 4u && K != 5u) {
        ws->last_error = "parser_k (K) must be 2, 3, 4, or 5";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    max_len = (raw->max_match_len != 0u) ? raw->max_match_len : spec->default_max_match_len;
    if (max_len < N) {
        ws->last_error = "max_match_len must be >= min_match_len";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if (pass >= 2u && max_len < M) {
        ws->last_error = "max_match_len must be >= fast_match_len when pass >= 2";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    dict_size = (raw->dict_size != 0u) ? raw->dict_size : spec->default_dict_size;
    if ((!spec->dict_limit_pass4_only || pass == 4u) && dict_size > spec->max_dict_size) {
        ws->last_error = spec->dict_limit_err;
        return BULATLZ_ERR_INVALID_PARAM;
    }

    block_size = (raw->block_size != 0u) ? raw->block_size : spec->default_block_size;
    if ((!spec->block_limit_pass4_only || pass == 4u) && block_size > spec->max_block_size) {
        ws->last_error = spec->block_limit_err;
        return BULATLZ_ERR_INVALID_PARAM;
    }

    hash_bits = raw->hash_bits;
    max_hb    = bulatlz_pass1_max_hash_bits(W);
    if (hash_bits == 0u) {
        const uint64_t budget = spec->hash_budget_scales_with_dict
                                    ? bulatlz_pc_max_u64((uint64_t)dict_size, spec->default_hash_budget)
                                    : spec->default_hash_budget;
        hash_bits             = bulatlz_calc_hash_bits(budget, W);
    }
    if (hash_bits < 1u || hash_bits > max_hb) {
        ws->last_error = "hash_bits exceeds 32 GiB hash table limit";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    rows        = (uint64_t)1u << hash_bits;
    table_bytes = rows * 8u * (uint64_t)W;
    if (table_bytes > SIZE_MAX - (BULATLZ_PAGE_ALIGN - 1u)) {
        ws->last_error = "hash table size overflows address space";
        return BULATLZ_ERR_NOMEM;
    }

    if (raw->content_checksum > 1u) {
        ws->last_error = "content_checksum must be 0 or 1";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if (raw->content_checksum != 0u && !spec->supports_content_checksum) {
        ws->last_error = "codec does not support content_checksum";
        return BULATLZ_ERR_INVALID_PARAM;
    }

    if (!spec->supports_min_match_3) {
        if (raw->ht3_bits != 0u) {
            ws->last_error = "codec does not support ht3_bits";
            return BULATLZ_ERR_INVALID_PARAM;
        }
    } else {
        if (raw->ht3_bits > BULATLZ_HT3_MAX_BITS) {
            ws->last_error = "ht3_bits must be in 0..24";
            return BULATLZ_ERR_INVALID_PARAM;
        }
        if (N == 3u && pass >= 3u) {
            ht3_bits = (raw->ht3_bits != 0u) ? raw->ht3_bits : spec->default_ht3_bits;
        }
    }

    out->pass                = pass;
    out->dict_size           = dict_size;
    out->hash_bits           = hash_bits;
    out->block_size          = block_size;
    out->min_match_len       = N;
    out->pass1_min_match_len = pass1_N;
    out->max_match_len       = max_len;
    out->chain_len           = W;
    out->fast_match_len      = M;
    out->parser_k            = K;
    out->pass1_prefetch      = (pass1_N == 4u)
                                   ? 2u
                                   : ((W == 32u) ? BULATLZ_PASS1_W32_PREFETCH_DIST : BULATLZ_PASS1_PREFETCH_DIST);
    out->hash_table_rows     = rows;
    out->hash_table_bytes    = table_bytes;
    out->hash_shift          = bulatlz_pass1_hash_shift(pass1_N, W, hash_bits);
    if (ht3_bits != 0u) {
        out->ht3_bits  = ht3_bits;
        out->ht3_shift = bulatlz_ht3_shift(ht3_bits);
        out->ht3_bytes = bulatlz_ht3_bytes(ht3_bits);
    }
    out->content_checksum    = (raw->content_checksum != 0u);
    return BULATLZ_OK;
}

bulatlz_status bulatlz_pipeline_validate_src_size(bulatlz_mf_workspace*          ws,
                                                  const bulatlz_resolved_params* p,
                                                  uint32_t                       src_offset,
                                                  size_t                         src_size) {
    const size_t max_end = (p->pass1_min_match_len == 4u)
                               ? BULATLZ_N4_MAX_LOGICAL_END
                               : BULATLZ_MAX_LOGICAL_END;

    if ((size_t)src_offset > max_end || src_size > max_end - (size_t)src_offset) {
        ws->last_error = (p->pass1_min_match_len == 4u)
                             ? "N=4 Pass 1 supports input up to 2 GiB"
                             : "input size exceeds 32-bit offset limit";
        return BULATLZ_ERR_SRC_TOO_LARGE;
    }
    return BULATLZ_OK;
}

#ifdef BULATLZ_HAS_ASM
/*
 * Unified I/O validation for both single-shot (`stream == NULL`) and multi-step
 * chunk calls (`stream != NULL`), using only `spec` capability flags.
 */
static bulatlz_status pipeline_validate_io_args(bulatlz_mf_workspace*          ws,
                                                const bulatlz_codec_spec*      spec,
                                                const bulatlz_resolved_params* p,
                                                const bulatlz_stream_state*    stream,
                                                const uint8_t*                 buf,
                                                size_t                         prefix_size,
                                                size_t                         src_size,
                                                const uint8_t*                 dst,
                                                size_t                         dst_cap,
                                                const size_t*                  out_size,
                                                bulatlz_end_op                 end_op) {
    const bool need_output =
        (p->pass >= 4u) &&
        (src_size > 0u ||
         end_op == BULATLZ_END_FINISH ||
         (end_op == BULATLZ_END_FLUSH && spec->flush_emits_bytes));

    if (stream != NULL &&
        end_op != BULATLZ_END_CONTINUE &&
        end_op != BULATLZ_END_FLUSH &&
        end_op != BULATLZ_END_FINISH) {
        ws->last_error = "invalid end_op";
        return BULATLZ_ERR_INVALID_ARG;
    }

    if (src_size > 0u) {
        if (buf == NULL) {
            ws->last_error = (stream == NULL)
                                 ? "src is NULL with non-zero src_size"
                                 : "buf is NULL with non-zero src_size";
            return BULATLZ_ERR_INVALID_ARG;
        }
        if (prefix_size > SIZE_MAX - src_size ||
            (uintptr_t)buf > UINTPTR_MAX - (uintptr_t)(prefix_size + src_size)) {
            ws->last_error = (stream == NULL)
                                 ? "src + src_size overflows address space"
                                 : "prefix_size + src_size overflows address space";
            return BULATLZ_ERR_INVALID_ARG;
        }
        if (stream != NULL && stream->has_emitted_chunk && (uint64_t)prefix_size > stream->total_history) {
            ws->last_error = "prefix_size exceeds accumulated stream history";
            return BULATLZ_ERR_INVALID_ARG;
        }
    }

    if (stream != NULL && stream->pledged_src_size != BULATLZ_CONTENTSIZE_UNKNOWN) {
        if ((uint64_t)src_size > stream->pledged_src_size - stream->total_src) {
            ws->last_error = "input exceeds pledged_src_size";
            return BULATLZ_ERR_INVALID_STATE;
        }
        if (stream->enforce_pledged_exact &&
            end_op == BULATLZ_END_FINISH &&
            stream->total_src + (uint64_t)src_size != stream->pledged_src_size) {
            ws->last_error = "final input size does not match pledged_src_size";
            return BULATLZ_ERR_INVALID_STATE;
        }
    }

    if (p->pass >= 4u) {
        if (out_size == NULL) {
            ws->last_error = "out_size is NULL for pass 4 encoding";
            return BULATLZ_ERR_INVALID_ARG;
        }
        if (dst == NULL && dst_cap > 0u) {
            ws->last_error = "dst is NULL with non-zero dst_cap";
            return BULATLZ_ERR_INVALID_ARG;
        }
        if (need_output && dst_cap == 0u) {
            ws->last_error = spec->dst_overflow_err;
            return BULATLZ_ERR_DST_TOO_SMALL;
        }
    }
    return BULATLZ_OK;
}
#endif /* BULATLZ_HAS_ASM */

static bulatlz_status pipeline_prepare_hashtable(bulatlz_mf_workspace*          ws,
                                                 const bulatlz_resolved_params* p) {
    const size_t table_bytes = (size_t)p->hash_table_bytes;
    bool         reallocated = false;

    if (!bulatlz_aligned_buf_ensure_capacity(&ws->hashtable, table_bytes, BULATLZ_PAGE_ALIGN, true, &reallocated)) {
        ws->table_dirty        = false;
        ws->table_zeroed_bytes = 0u;
        if (ws->hashtable.ptr == NULL) {
            ws->has_info = false;
            memset(&ws->last_info, 0, sizeof(ws->last_info));
        }
        bulatlz_mf_workspace_reset_stream(ws);
        ws->last_error = "heap allocation failed";
        return BULATLZ_ERR_NOMEM;
    }
    if (reallocated) {
        ws->table_dirty        = false;
        ws->table_zeroed_bytes = table_bytes;
    } else if (ws->table_dirty) {
        bulatlz_ws_zero_table(ws, table_bytes);
    } else if (table_bytes > ws->table_zeroed_bytes) {
        memset(bulatlz_aligned_buf_u8(&ws->hashtable) + ws->table_zeroed_bytes,
               0,
               table_bytes - ws->table_zeroed_bytes);
        ws->table_zeroed_bytes = table_bytes;
    }
    return BULATLZ_OK;
}

static bulatlz_status pipeline_prepare_ht3(bulatlz_mf_workspace*          ws,
                                           const bulatlz_resolved_params* p,
                                           uint32_t                       max_blk_len) {
    const size_t ht3_bytes   = (size_t)p->ht3_bytes;
    bool         reallocated = false;

    if (!bulatlz_aligned_buf_ensure_capacity(&ws->ht3,
                                             ht3_bytes,
                                             BULATLZ_PAGE_ALIGN,
                                             true,
                                             &reallocated)) {
        ws->ht3_dirty        = false;
        ws->ht3_zeroed_bytes = 0u;
        if (ws->ht3.ptr == NULL) {
            ws->has_info = false;
            memset(&ws->last_info, 0, sizeof(ws->last_info));
        }
        bulatlz_mf_workspace_reset_stream(ws);
        ws->last_error = "heap allocation failed";
        return BULATLZ_ERR_NOMEM;
    }
    if (reallocated) {
        ws->ht3_dirty        = false;
        ws->ht3_zeroed_bytes = ht3_bytes;
    } else if (ws->ht3_dirty) {
        bulatlz_ws_zero_ht3(ws, ht3_bytes);
    } else if (ht3_bytes > ws->ht3_zeroed_bytes) {
        memset(bulatlz_aligned_buf_u8(&ws->ht3) + ws->ht3_zeroed_bytes,
               0,
               ht3_bytes - ws->ht3_zeroed_bytes);
        ws->ht3_zeroed_bytes = ht3_bytes;
    }
    if ((size_t)max_blk_len > ws->short_dist_cap) {
        uint32_t* sd = (uint32_t*)realloc(ws->short_dist, (size_t)max_blk_len * sizeof(uint32_t));
        if (sd == NULL) {
            ws->last_error = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
        ws->short_dist     = sd;
        ws->short_dist_cap = (size_t)max_blk_len;
    }
    return BULATLZ_OK;
}

static bulatlz_status pipeline_prepare_workspace(bulatlz_mf_workspace*          ws,
                                                 bulatlz_codec                  codec,
                                                 const bulatlz_resolved_params* p,
                                                 size_t                         max_src_size,
                                                 uint32_t*                      out_max_blk_len) {
    bulatlz_status st;
    uint32_t       max_blk_len;

    if (!ws->lut_inited) {
        uint32_t* cc;
        if (!bulatlz_aligned_buf_ensure_capacity(&ws->candidates,
                                                 2u * BULATLZ_CAND_STRIDE_BYTES + 64u,
                                                 BULATLZ_CACHELINE_ALIGN,
                                                 true,
                                                 NULL)) {
            ws->last_error = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
        cc     = bulatlz_aligned_buf_u32(&ws->candidates) + BULATLZ_CAND_STRIDE_U32;
        cc[-1] = UINT32_MAX; /* Sentinel for Pass 2 curpos[j] != curpos[j-1] */
        if (!bulatlz_aligned_buf_ensure_capacity(&ws->lut, 4096u, BULATLZ_PAGE_ALIGN, true, NULL)) {
            ws->last_error = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
        bulatlz_build_pass1_lut(bulatlz_aligned_buf_u8(&ws->lut));
        ws->lut_inited = true;
    }

    st = pipeline_prepare_hashtable(ws, p);
    if (st != BULATLZ_OK) {
        return st;
    }

    if (p->pass1_prefetch != 2u) {
        const size_t hbuf_bytes =
            (BULATLZ_BATCH_POSITIONS + BULATLZ_PREFETCH_POSITIONS + 64u) * sizeof(uint32_t);
        if (!bulatlz_aligned_buf_ensure_capacity(&ws->prefetch_indexes,
                                                 hbuf_bytes,
                                                 BULATLZ_CACHELINE_ALIGN,
                                                 true,
                                                 NULL)) {
            ws->last_error = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
    }

    if (p->pass >= 2u) {
        if (!bulatlz_aligned_buf_ensure_capacity(&ws->matches,
                                                 3u * BULATLZ_OUT_STRIDE_BYTES + 64u,
                                                 BULATLZ_CACHELINE_ALIGN,
                                                 true,
                                                 NULL)) {
            ws->last_error = "heap allocation failed";
            return BULATLZ_ERR_NOMEM;
        }
    }

    max_blk_len = (max_src_size > 0u)
                      ? (uint32_t)bulatlz_pc_min_size((size_t)p->block_size, max_src_size)
                      : p->block_size;

    if (p->pass >= 3u) {
        const size_t zstd_stretch = (size_t)((max_blk_len < BULATLZ_OPT_ZSTD_STRETCH_POS)
                                                 ? max_blk_len
                                                 : BULATLZ_OPT_ZSTD_STRETCH_POS);
        const size_t need_dp      = (codec == BULATLZ_CODEC_ZSTD)
                                        ? (zstd_stretch + BULATLZ_OPT_ZSTD_MAX_LEN + 1u)
                                        : ((size_t)max_blk_len + 1u);
        if (need_dp > ws->best_dp_cap) {
            uint8_t* raw;
            if (need_dp > SIZE_MAX - (size_t)BULATLZ_BEST_DP_GUARD_PREFIX) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
            raw = (uint8_t*)realloc(ws->best_dp_raw, (size_t)BULATLZ_BEST_DP_GUARD_PREFIX + need_dp);
            if (raw == NULL) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
            memset(raw, 0, BULATLZ_BEST_DP_GUARD_PREFIX);
            ws->best_dp_raw   = raw;
            ws->best_dp_bytes = raw + BULATLZ_BEST_DP_GUARD_PREFIX;
            ws->best_dp_cap   = need_dp;
        }
        if (codec == BULATLZ_CODEC_ZSTD && zstd_stretch > ws->first_match_cap) {
            uint16_t* fm = (uint16_t*)realloc(ws->first_match, zstd_stretch * sizeof(uint16_t));
            if (fm == NULL) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
            ws->first_match     = fm;
            ws->first_match_cap = zstd_stretch;
        }
    }

    if (p->ht3_bytes > 0u && max_blk_len > 0u) {
        const uint32_t sd_cap = (codec == BULATLZ_CODEC_ZSTD && max_blk_len > BULATLZ_OPT_ZSTD_STRETCH_POS)
                                    ? BULATLZ_OPT_ZSTD_STRETCH_POS
                                    : max_blk_len;
        st = pipeline_prepare_ht3(ws, p, sd_cap);
        if (st != BULATLZ_OK) {
            return st;
        }
    }

    if (p->pass >= 4u && codec != BULATLZ_CODEC_ZSTD) {
        const size_t est_matches = (size_t)max_blk_len * 2u;
        if (ws->blk_matches.cap < est_matches) {
            if (!bulatlz_match_buf_reserve(&ws->blk_matches, est_matches)) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
        }
    }

    *out_max_blk_len = max_blk_len;
    return BULATLZ_OK;
}

static void pipeline_commit_info(bulatlz_mf_workspace* ws, const bulatlz_resolved_params* p) {
    ws->last_info.hash_table_bytes = p->hash_table_bytes;
    ws->last_info.hash_table_rows  = p->hash_table_rows;
    ws->last_info.hash_bits        = p->hash_bits;
    ws->last_info.pass1_prefetch   = p->pass1_prefetch;
    ws->last_info.batch_cand_cap   = BULATLZ_BATCH_CAND_CAP;
    ws->last_info.ht3_bits         = p->ht3_bits;
    ws->last_info.ht3_table_bytes  = p->ht3_bytes;
    ws->has_info                   = true;
}

static void pipeline_init_stream(bulatlz_mf_workspace*          ws,
                                 bulatlz_codec                  codec,
                                 const bulatlz_resolved_params* p,
                                 uint64_t                       pledged_src_size,
                                 uint32_t                       flags,
                                 bool                           enforce_pledged_exact) {
    memset(&ws->stream, 0, sizeof(ws->stream));
    ws->stream.active                = true;
    ws->stream.codec                 = codec;
    ws->stream.flags                 = flags;
    ws->stream.params                = *p;
    ws->stream.pledged_src_size      = pledged_src_size;
    ws->stream.enforce_pledged_exact = enforce_pledged_exact;
}

#ifdef BULATLZ_HAS_ASM

void bulatlz_ht3_warmup_range(bulatlz_ht3_entry* ht3,
                              uint32_t           ht3_shift,
                              const uint8_t*     real_buf,
                              uint32_t           buf_logical_start,
                              uint32_t           start_pos,
                              uint32_t           end_pos) {
    uint32_t pos;
    for (pos = start_pos; pos < end_pos; ++pos) {
        uint32_t cur4;
        uint32_t h;
        memcpy(&cur4, real_buf + (pos - buf_logical_start), sizeof(cur4));
        h             = (uint32_t)(cur4 * BULATLZ_HASH3_K32) >> ht3_shift;
        ht3[h].pos_p1 = pos + 1u;
        ht3[h].data4  = cur4;
    }
}

static void pipeline_sync_ht3(bulatlz_mf_workspace*          ws,
                              const bulatlz_resolved_params* p,
                              const bulatlz_chunk_plan*      plan,
                              uint32_t                       logical_end) {
    bulatlz_ht3_entry* const ht3             = (bulatlz_ht3_entry*)ws->ht3.ptr;
    const size_t             ht3_bytes       = (size_t)p->ht3_bytes;
    const uint32_t           ht3_entries     = bulatlz_ht3_entries(p->ht3_bits);
    const uint32_t           ht3_shift       = p->ht3_shift;
    const uint32_t           ht3_genuine_end = bulatlz_ht3_genuine_end(logical_end);
    const uint32_t           ht3_pfx_end     = (plan->src_offset < ht3_genuine_end)
                                                   ? plan->src_offset
                                                   : ht3_genuine_end;

    if (plan->table_action == BULATLZ_TABLE_RESET) {
        if (ws->ht3_dirty) {
            bulatlz_ws_zero_ht3(ws, ht3_bytes);
        } else if (ht3_bytes > ws->ht3_zeroed_bytes) {
            memset(bulatlz_aligned_buf_u8(&ws->ht3) + ws->ht3_zeroed_bytes,
                   0,
                   ht3_bytes - ws->ht3_zeroed_bytes);
            ws->ht3_zeroed_bytes = ht3_bytes;
        }
        if (ht3_pfx_end > plan->buf_logical_start) {
            const uint64_t warmup_cap   = (uint64_t)ht3_entries * (uint64_t)BULATLZ_HT3_WARMUP_MULT;
            uint32_t       warmup_start = plan->buf_logical_start;
            if ((uint64_t)(ht3_pfx_end - warmup_start) > warmup_cap) {
                warmup_start = (uint32_t)((uint64_t)ht3_pfx_end - warmup_cap);
            }
            bulatlz_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, warmup_start, ht3_pfx_end);
            bulatlz_ws_mark_ht3_dirty(ws);
        }
        ws->stream.ht3_prev_hashed_end = ht3_pfx_end;
    } else if (plan->table_action == BULATLZ_TABLE_SHIFT) {
        const uint32_t ins_start = (ws->stream.ht3_prev_hashed_end > plan->buf_logical_start)
                                       ? ws->stream.ht3_prev_hashed_end
                                       : plan->buf_logical_start;
        if (ins_start < ht3_pfx_end) {
            bulatlz_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, ins_start, ht3_pfx_end);
            bulatlz_ws_mark_ht3_dirty(ws);
            ws->stream.ht3_prev_hashed_end = ht3_pfx_end;
        }
    } else {
        /* BULATLZ_TABLE_AGE */
        const uint32_t delta       = plan->age_delta;
        const uint32_t aged_hashed = (ws->stream.ht3_prev_hashed_end > delta)
                                         ? (ws->stream.ht3_prev_hashed_end - delta)
                                         : 0u;
        const uint32_t ins_start   = (aged_hashed > plan->buf_logical_start)
                                         ? aged_hashed
                                         : plan->buf_logical_start;
        if (ws->ht3_dirty && delta > 0u) {
            uint32_t i;
            for (i = 0u; i < ht3_entries; ++i) {
                const uint32_t v = ht3[i].pos_p1;
                ht3[i].pos_p1    = (v > delta) ? (v - delta) : 0u;
            }
        }
        if (ins_start < ht3_pfx_end) {
            bulatlz_ht3_warmup_range(ht3, ht3_shift, plan->real_buf, plan->buf_logical_start, ins_start, ht3_pfx_end);
            bulatlz_ws_mark_ht3_dirty(ws);
            ws->stream.ht3_prev_hashed_end = ht3_pfx_end;
        } else {
            ws->stream.ht3_prev_hashed_end = aged_hashed;
        }
    }
}

static void pipeline_advance_stream(bulatlz_stream_state* s,
                                    size_t                prefix_size,
                                    size_t                src_size,
                                    uint32_t              logical_end,
                                    uint32_t              new_hashed_end) {
    if (!s->has_emitted_chunk) {
        s->total_history = ((uint64_t)prefix_size <= UINT64_MAX - (uint64_t)src_size)
                               ? ((uint64_t)prefix_size + (uint64_t)src_size)
                               : UINT64_MAX;
    } else {
        s->total_history = ((uint64_t)src_size <= UINT64_MAX - s->total_history)
                               ? (s->total_history + (uint64_t)src_size)
                               : UINT64_MAX;
    }
    s->total_src        += (uint64_t)src_size;
    s->prev_logical_end  = logical_end;
    s->prev_hashed_end   = new_hashed_end;
    s->has_emitted_chunk = true;
}

static void pipeline_fill_stats(bulatlz_stats*          out_stats,
                                size_t                  src_size,
                                uint32_t                start,
                                uint32_t                limit,
                                bool                    run_pass3,
                                const bulatlz_mf_stats* mf,
                                uint64_t                total_blocks,
                                uint64_t                total_literals,
                                uint64_t                total_match_toks,
                                uint64_t                total_cost,
                                size_t                  compressed_size) {
    if (out_stats == NULL) {
        return;
    }
    out_stats->positions       = run_pass3
                                     ? (uint64_t)src_size
                                     : ((limit > start) ? (uint64_t)(limit - start) : 0u);
    out_stats->batches         = mf->batches;
    out_stats->candidates      = mf->candidates;
    out_stats->matches         = mf->matches;
    out_stats->blocks          = total_blocks;
    out_stats->literals        = total_literals;
    out_stats->match_tokens    = total_match_toks;
    out_stats->estimated_cost  = total_cost;
    out_stats->compressed_size = (uint64_t)compressed_size;
    out_stats->cost_bit_scale  = BULATLZ_OPT_PARSER_BIT_SCALE;
}

static bulatlz_status pipeline_finish_block(bulatlz_mf_workspace*    ws,
                                            const bulatlz_codec_ops* ops,
                                            void*                    pipe,
                                            bulatlz_block_run_ctx*   blk,
                                            uint64_t                 block_cost) {
    blk->total_cost += block_cost;
    ++blk->total_blocks;
    if (blk->run_pass4) {
        const bulatlz_status st = ops->finish_block(ws, pipe, blk);
        if (st != BULATLZ_OK) {
            return st;
        }
    }
    if (blk->parsed_pos < blk->runner->logical_end) {
        ops->reset_parser_block(pipe);
        blk->block_start    = blk->parsed_pos;
        blk->next_block_end = (uint32_t)bulatlz_pc_min_u64(
            (uint64_t)blk->parsed_pos + (uint64_t)blk->params->block_size,
            (uint64_t)blk->runner->logical_end);
    }
    return BULATLZ_OK;
}

#endif /* BULATLZ_HAS_ASM */

bulatlz_status bulatlz_pipeline_prepare(bulatlz_mf_workspace*    ws,
                                        const bulatlz_codec_ops* ops,
                                        void*                    pipe,
                                        const bulatlz_params*    params,
                                        size_t                   max_src_size) {
    bulatlz_resolved_params p;
    uint32_t                max_blk_len = 0u;
    bulatlz_status          st;

    st = pipeline_resolve_and_validate(ws, ops->spec, params, &p);
    if (st != BULATLZ_OK) {
        return st;
    }
    if (max_src_size > 0u) {
        st = bulatlz_pipeline_validate_src_size(ws, &p, 0u, max_src_size);
        if (st != BULATLZ_OK) {
            return st;
        }
    }
    st = pipeline_prepare_workspace(ws, ops->codec, &p, max_src_size, &max_blk_len);
    if (st != BULATLZ_OK) {
        return st;
    }
    st = ops->prepare_codec(ws, pipe, &p, max_blk_len);
    if (st != BULATLZ_OK) {
        return st;
    }
    pipeline_commit_info(ws, &p);
    return BULATLZ_OK;
}

static bulatlz_status pipeline_begin_resolved(bulatlz_mf_workspace*          ws,
                                              const bulatlz_codec_ops*       ops,
                                              void*                          pipe,
                                              const bulatlz_resolved_params* p,
                                              uint64_t                       pledged_src_size,
                                              uint32_t                       flags) {
    const bool     is_raw_blocks    = ((flags & (uint32_t)BULATLZ_STREAM_RAW_BLOCKS) != 0u);
    const size_t   scratch_src_size = (is_raw_blocks || pledged_src_size == BULATLZ_CONTENTSIZE_UNKNOWN)
                                          ? 0u
                                          : ((pledged_src_size < (uint64_t)p->block_size)
                                                 ? (size_t)pledged_src_size
                                                 : (size_t)p->block_size);
    uint32_t       max_blk_len      = 0u;
    bulatlz_status st;

    /* Empty streams (pledged_src_size == 0) never execute Pass 1..3; skip scratch allocation. */
    if (pledged_src_size > 0u) {
        st = pipeline_prepare_workspace(ws, ops->codec, p, scratch_src_size, &max_blk_len);
        if (st != BULATLZ_OK) {
            return st;
        }
    }
    st = ops->prepare_codec(ws, pipe, p, max_blk_len);
    if (st != BULATLZ_OK) {
        return st;
    }
    st = ops->begin_codec(ws, pipe, p, pledged_src_size, flags);
    if (st != BULATLZ_OK) {
        return st;
    }

    pipeline_commit_info(ws, p);
    pipeline_init_stream(ws, ops->codec, p, pledged_src_size, flags, !is_raw_blocks);
    return BULATLZ_OK;
}

bulatlz_status bulatlz_pipeline_begin(bulatlz_mf_workspace*    ws,
                                      const bulatlz_codec_ops* ops,
                                      void*                    pipe,
                                      const bulatlz_params*    params,
                                      uint64_t                 pledged_src_size,
                                      uint32_t                 flags) {
    bulatlz_resolved_params p;
    bulatlz_status          st;

    st = pipeline_resolve_and_validate(ws, ops->spec, params, &p);
    if (st != BULATLZ_OK) {
        return st;
    }
    return pipeline_begin_resolved(ws, ops, pipe, &p, pledged_src_size, flags);
}

bulatlz_status bulatlz_pipeline_compress_chunk(bulatlz_mf_workspace*    ws,
                                               const bulatlz_codec_ops* ops,
                                               void*                    pipe,
                                               const uint8_t*           buf,
                                               size_t                   prefix_size,
                                               size_t                   src_size,
                                               size_t                   src_overrun,
                                               uint8_t*                 dst,
                                               size_t                   dst_cap,
                                               size_t*                  out_size,
                                               bulatlz_end_op           end_op,
                                               bulatlz_stats*           out_stats) {
#ifndef BULATLZ_HAS_ASM
    (void)ws;
    (void)ops;
    (void)pipe;
    (void)buf;
    (void)prefix_size;
    (void)src_size;
    (void)src_overrun;
    (void)dst;
    (void)dst_cap;
    (void)out_size;
    (void)end_op;
    (void)out_stats;
    return BULATLZ_ERR_UNSUPPORTED;
#else
    const bulatlz_resolved_params p         = ws->stream.params;
    const bool                    run_pass2 = (p.pass >= 2u);
    const bool                    run_pass3 = (p.pass >= 3u);
    const bool                    run_pass4 = (p.pass >= 4u);
    const bool                    is_final  = (end_op == BULATLZ_END_FINISH);
    bulatlz_mf_stats              mf_stats;
    size_t                        compressed_size = 0u;
    bulatlz_status                st;

    memset(&mf_stats, 0, sizeof(mf_stats));

    st = pipeline_validate_io_args(ws, ops->spec, &p, &ws->stream,
                                   buf, prefix_size, src_size, dst, dst_cap, out_size, end_op);
    if (st != BULATLZ_OK) {
        return st;
    }

    if (src_size == 0u) {
        uint64_t total_blocks = 0u;
        if (end_op == BULATLZ_END_FLUSH) {
            if (run_pass4 && ops->flush_empty != NULL) {
                st = ops->flush_empty(ws, pipe, dst, dst_cap, &compressed_size);
                if (st != BULATLZ_OK) {
                    bulatlz_mf_workspace_reset_stream(ws);
                    return st;
                }
            }
        } else if (end_op == BULATLZ_END_FINISH) {
            if (run_pass4) {
                st = ops->finish_empty(ws, pipe, &p, dst, dst_cap, &compressed_size);
                if (st != BULATLZ_OK) {
                    bulatlz_mf_workspace_reset_stream(ws);
                    return st;
                }
                total_blocks = 1u;
            }
            bulatlz_mf_workspace_reset_stream(ws);
        }

        if (out_size != NULL) {
            *out_size = run_pass4 ? compressed_size : 0u;
        }
        pipeline_fill_stats(out_stats, 0u, 0u, 0u, run_pass3, &mf_stats,
                            total_blocks, 0u, 0u, 0u, compressed_size);
        return BULATLZ_OK;
    }

    {
        bulatlz_chunk_plan    plan;
        bulatlz_mf_runner     runner;
        bulatlz_block_run_ctx blk;

        memset(&blk, 0, sizeof(blk));

        st = bulatlz_pipeline_prepare_chunk(ws, buf, prefix_size, src_size, src_overrun, is_final, &plan);
        if (st != BULATLZ_OK) {
            return st;
        }

        if (run_pass4) {
            if (ops->begin_chunk != NULL) {
                st = ops->begin_chunk(ws, pipe, &p, &plan, dst, dst_cap);
                if (st != BULATLZ_OK) {
                    bulatlz_mf_workspace_reset_stream(ws);
                    return st;
                }
            }
        }
        if (run_pass3 && ops->run_chunk_blocks == NULL) {
            bulatlz_match_buf_clear(&ws->blk_matches);
        }

        bulatlz_mf_runner_init(&runner, ws, &p, &plan, src_size, src_overrun, is_final);

        if (!run_pass3) {
            bulatlz_mf_run_pass1_or_pass2(&runner, run_pass2, &mf_stats);
        } else {
            uint32_t cur;

            blk.params         = &p;
            blk.runner         = &runner;
            blk.run_pass4      = run_pass4;
            blk.is_final_chunk = is_final;
            blk.block_start    = plan.src_offset;
            blk.parsed_pos     = plan.src_offset;
            blk.next_block_end = (uint32_t)bulatlz_pc_min_u64(
                (uint64_t)plan.src_offset + (uint64_t)p.block_size,
                (uint64_t)runner.logical_end);
            blk.dst            = dst;
            blk.dst_cap        = dst_cap;

            if (p.ht3_bytes > 0u) {
                pipeline_sync_ht3(ws, &p, &plan, runner.logical_end);
            }
            ops->init_parser(ws, pipe, &p, &plan, &runner);

            if (ops->run_chunk_blocks != NULL) {
                st = ops->run_chunk_blocks(ws, pipe, &blk, &mf_stats);
                if (st != BULATLZ_OK) {
                    bulatlz_mf_workspace_reset_stream(ws);
                    return st;
                }
            } else {
                /* Edge case: block_size == 1 without prefix ends block 0 at pos 1 before Pass 1 starts at pos 1. */
                if (blk.next_block_end <= runner.start) {
                    uint64_t block_cost;
                    bulatlz_write_opt_parser_sentinels(bulatlz_aligned_buf_u32(&ws->matches), 0u);
                    block_cost     = ops->run_parser_step(ws, pipe, blk.parsed_pos, blk.next_block_end, blk.block_start);
                    blk.parsed_pos = blk.next_block_end;
                    st             = pipeline_finish_block(ws, ops, pipe, &blk, block_cost);
                    if (st != BULATLZ_OK) {
                        bulatlz_mf_workspace_reset_stream(ws);
                        return st;
                    }
                }

                cur = runner.start;
                while (cur < runner.limit) {
                    const uint32_t batch_limit = (runner.limit < blk.next_block_end)
                                                     ? runner.limit
                                                     : blk.next_block_end;
                    uint64_t       block_cost;

                    st = bulatlz_mf_run_batch(&runner, &cur, batch_limit, true, run_pass4, true, 0u, NULL, &mf_stats);
                    if (st != BULATLZ_OK) {
                        bulatlz_mf_workspace_reset_stream(ws);
                        return st;
                    }

                    block_cost     = ops->run_parser_step(ws, pipe, blk.parsed_pos, cur, blk.block_start);
                    blk.parsed_pos = cur;

                    if (blk.parsed_pos == blk.next_block_end) {
                        st = pipeline_finish_block(ws, ops, pipe, &blk, block_cost);
                        if (st != BULATLZ_OK) {
                            bulatlz_mf_workspace_reset_stream(ws);
                            return st;
                        }
                    }
                }

                /* Literal-only tail covering [parsed_pos .. logical_end) */
                if (blk.parsed_pos < runner.logical_end) {
                    bulatlz_write_opt_parser_sentinels(bulatlz_aligned_buf_u32(&ws->matches), 0u);
                    while (blk.parsed_pos < runner.logical_end) {
                        uint64_t block_cost;
                        block_cost =
                            ops->run_parser_step(ws, pipe, blk.parsed_pos, blk.next_block_end, blk.block_start);
                        blk.parsed_pos = blk.next_block_end;
                        st             = pipeline_finish_block(ws, ops, pipe, &blk, block_cost);
                        if (st != BULATLZ_OK) {
                            bulatlz_mf_workspace_reset_stream(ws);
                            return st;
                        }
                    }
                }
            }

            if (run_pass4 && ops->finish_chunk != NULL) {
                st = ops->finish_chunk(ws, pipe, end_op, &blk.dst_pos);
                if (st != BULATLZ_OK) {
                    bulatlz_mf_workspace_reset_stream(ws);
                    return st;
                }
            }
        }

        if (is_final) {
            bulatlz_mf_workspace_reset_stream(ws);
        } else {
            const uint32_t new_hashed_end = bulatlz_mf_runner_hashed_end(&plan, &runner);
            pipeline_advance_stream(&ws->stream, prefix_size, src_size, runner.logical_end, new_hashed_end);
        }

        compressed_size = run_pass4 ? blk.dst_pos : 0u;
        if (out_size != NULL) {
            *out_size = compressed_size;
        }
        pipeline_fill_stats(out_stats, src_size, runner.start, runner.limit, run_pass3, &mf_stats,
                            blk.total_blocks, blk.total_literals, blk.total_match_toks,
                            blk.total_cost, compressed_size);
        return BULATLZ_OK;
    }
#endif
}

bulatlz_status bulatlz_pipeline_compress(bulatlz_mf_workspace*    ws,
                                         const bulatlz_codec_ops* ops,
                                         void*                    pipe,
                                         const bulatlz_params*    params,
                                         const uint8_t*           src,
                                         size_t                   src_size,
                                         size_t                   src_overrun,
                                         uint8_t*                 dst,
                                         size_t                   dst_cap,
                                         size_t*                  out_size,
                                         bulatlz_stats*           out_stats) {
    bulatlz_resolved_params p;
    bulatlz_status          st;

    st = pipeline_resolve_and_validate(ws, ops->spec, params, &p);
    if (st != BULATLZ_OK) {
        return st;
    }

#ifndef BULATLZ_HAS_ASM
    (void)pipe;
    (void)src;
    (void)src_size;
    (void)src_overrun;
    (void)dst;
    (void)dst_cap;
    (void)out_size;
    (void)out_stats;
    return BULATLZ_ERR_UNSUPPORTED;
#else
    /* Validate input/output args (incl. pointer overflow) and size limit before allocating buffers. */
    st = pipeline_validate_io_args(ws, ops->spec, &p, NULL,
                                   src, 0u, src_size, dst, dst_cap, out_size, BULATLZ_END_FINISH);
    if (st != BULATLZ_OK) {
        return st;
    }
    st = bulatlz_pipeline_validate_src_size(ws, &p, 0u, src_size);
    if (st != BULATLZ_OK) {
        return st;
    }

    st = pipeline_begin_resolved(ws, ops, pipe, &p, (uint64_t)src_size, BULATLZ_STREAM_DEFAULT);
    if (st != BULATLZ_OK) {
        bulatlz_mf_workspace_reset_stream(ws);
        return st;
    }

    st = bulatlz_pipeline_compress_chunk(
        ws, ops, pipe, src, 0u, src_size, src_overrun, dst, dst_cap, out_size, BULATLZ_END_FINISH, out_stats);
    bulatlz_mf_workspace_reset_stream(ws);
    return st;
#endif
}
