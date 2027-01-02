/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_COMMON_PIPELINE_COMMON_H
#define BULATLZ_COMMON_PIPELINE_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../../include/bulatlz.h"
#include "../asm/x64_abi.h"
#include "bits.h"
#include "pipeline_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BULATLZ_NUM_LEVELS 8u

BULATLZ_STATIC_ASSERT((BULATLZ_MAX_LEVEL - BULATLZ_MIN_LEVEL + 1) == (int)BULATLZ_NUM_LEVELS,
                      "level preset tables must cover BULATLZ_MIN_LEVEL..BULATLZ_MAX_LEVEL");

/* Per-level calibrated match-finder preset stored per codec in `bulatlz_codec_ops`. */
typedef struct bulatlz_level_preset {
    uint32_t dict_size;
    uint64_t hash_bytes;
    uint32_t chain_len;
    uint32_t ht3_bits;
} bulatlz_level_preset;

/*
 * Codec-specific parameter defaults, bounds, behavior flags, and diagnostic messages
 * shared across `bulatlz.c` and the common pipeline driver in `pipeline_common.c`.
 */
typedef struct bulatlz_codec_spec {
    uint32_t    default_dict_size;
    uint32_t    default_min_match_len;
    uint32_t    pass1_min_match_len_for_n3;
    uint32_t    default_max_match_len;
    uint32_t    default_block_size;
    uint32_t    default_chain_len;
    uint32_t    default_fast_match_len;
    uint32_t    default_parser_k;
    uint32_t    default_parser_k_w8;
    uint32_t    default_ht3_bits;
    uint64_t    default_hash_budget;
    bool        hash_budget_scales_with_dict;
    uint32_t    max_dict_size;
    bool        dict_limit_pass4_only;
    const char* dict_limit_err;
    uint32_t    max_block_size;
    bool        block_limit_pass4_only;
    const char* block_limit_err;
    const char* dst_overflow_err;
    bool        supports_content_checksum;
    bool        flush_emits_bytes;
    bool        supports_raw_blocks;
    bool        supports_min_match_3;
} bulatlz_codec_spec;

/* Validated and resolved pipeline parameters shared across all codecs. */
typedef struct bulatlz_resolved_params {
    uint32_t pass;
    uint32_t dict_size;
    uint32_t hash_bits;
    uint32_t block_size;
    uint32_t min_match_len;
    uint32_t pass1_min_match_len;
    uint32_t max_match_len;
    uint32_t chain_len;
    uint32_t fast_match_len;
    uint32_t parser_k;
    uint32_t pass1_prefetch;
    uint64_t hash_table_rows;
    uint64_t hash_table_bytes;
    uint32_t hash_shift;
    uint32_t ht3_bits;
    uint32_t ht3_shift;
    uint64_t ht3_bytes;
    bool     content_checksum;
} bulatlz_resolved_params;

/* Multi-step chunked streaming session state stored inside `bulatlz_mf_workspace`. */
typedef struct bulatlz_stream_state {
    bool                    active;
    bulatlz_codec           codec;
    uint32_t                flags;
    bulatlz_resolved_params params;
    uint64_t                pledged_src_size;
    uint64_t                total_src;
    uint64_t                total_history;
    uint32_t                prev_logical_end;
    uint32_t                prev_hashed_end;
    uint32_t                ht3_prev_hashed_end;
    bool                    has_emitted_chunk;
    bool                    enforce_pledged_exact;
} bulatlz_stream_state;

/*
 * Shared Match-Finder and Pass 3/4 scratch workspace owned once per `bulatlz_cctx`
 * and reused across codec switches (DEFLATE <-> Zstd).
 */
typedef struct bulatlz_mf_workspace {
    bulatlz_aligned_buf hashtable;
    bulatlz_aligned_buf ht3;
    bulatlz_aligned_buf prefetch_indexes;
    bulatlz_aligned_buf candidates;
    bulatlz_aligned_buf matches;
    bulatlz_aligned_buf lut;
    uint8_t*            best_dp_raw;
    uint8_t*            best_dp_bytes;
    size_t              best_dp_cap;
    uint16_t*           first_match;
    size_t              first_match_cap;
    uint32_t*           short_dist;
    size_t              short_dist_cap;
    bulatlz_match_buf   blk_matches;

    bool                 lut_inited;
    bool                 table_dirty;
    size_t               table_zeroed_bytes;
    bool                 ht3_dirty;
    size_t               ht3_zeroed_bytes;
    bulatlz_stream_state stream;
    bool                 has_info;
    bulatlz_cctx_info    last_info;
    const char*          last_error;
} bulatlz_mf_workspace;

/* Pure-C Pass 1 hash-table geometry helpers (shared by bulatlz.c and pipeline_common.c). */
static inline uint32_t bulatlz_pass1_row_log2(uint32_t chain_len) {
    return (chain_len == 8u) ? 6u : ((chain_len == 16u) ? 7u : 8u);
}

static inline uint32_t bulatlz_pass1_qword_row_log2(uint32_t chain_len) {
    return bulatlz_pass1_row_log2(chain_len) - 3u; /* log2(W): 3 (W=8), 4 (W=16), 5 (W=32) */
}

static inline uint32_t bulatlz_pass1_max_hash_bits(uint32_t chain_len) {
    return 32u - bulatlz_pass1_qword_row_log2(chain_len); /* 29 (W=8), 28 (W=16), 27 (W=32) -> 32 GiB */
}

static inline uint32_t bulatlz_pass1_hash_shift(uint32_t min_match_len, uint32_t chain_len, uint32_t hash_bits) {
    return ((min_match_len == 4u) ? 32u : 64u) - hash_bits - bulatlz_pass1_qword_row_log2(chain_len);
}

static inline uint32_t bulatlz_calc_hash_bits(uint64_t target_bytes, uint32_t chain_len) {
    const uint64_t bucket_bytes = (uint64_t)chain_len * 8u;
    const uint64_t div_rows     = target_bytes / bucket_bytes;
    const uint64_t raw_rows     = (div_rows > 2u) ? div_rows : 2u;
    const uint64_t rows         = bulatlz_next_pow2(raw_rows);
    const uint32_t max_hb       = bulatlz_pass1_max_hash_bits(chain_len);
    const uint32_t hb           = bulatlz_ctz64(rows);
    return (hb > max_hb) ? max_hb : hb;
}

static inline uint32_t bulatlz_calc_ht3_bits(uint64_t target_bytes) {
    const uint64_t div_entries = target_bytes / (uint64_t)sizeof(bulatlz_ht3_entry);
    const uint64_t raw_entries = (div_entries > 2u) ? div_entries : 2u;
    const uint64_t entries     = bulatlz_next_pow2(raw_entries);
    const uint32_t bits        = bulatlz_ctz64(entries);
    return (bits > BULATLZ_HT3_MAX_BITS) ? BULATLZ_HT3_MAX_BITS : bits;
}

static inline void bulatlz_ws_mark_table_dirty(bulatlz_mf_workspace* ws) {
    ws->table_dirty        = true;
    ws->table_zeroed_bytes = 0u;
}

static inline void bulatlz_ws_zero_table(bulatlz_mf_workspace* ws, size_t bytes) {
    bulatlz_aligned_buf_zero(&ws->hashtable, bytes);
    ws->table_dirty        = false;
    ws->table_zeroed_bytes = bytes;
}

static inline void bulatlz_ws_mark_ht3_dirty(bulatlz_mf_workspace* ws) {
    ws->ht3_dirty        = true;
    ws->ht3_zeroed_bytes = 0u;
}

static inline void bulatlz_ws_zero_ht3(bulatlz_mf_workspace* ws, size_t bytes) {
    bulatlz_aligned_buf_zero(&ws->ht3, bytes);
    ws->ht3_dirty        = false;
    ws->ht3_zeroed_bytes = bytes;
}

#ifdef BULATLZ_HAS_ASM

/* Table synchronization action for auxiliary hash tables (e.g. ht3). */
typedef enum bulatlz_table_action {
    BULATLZ_TABLE_RESET = 0,
    BULATLZ_TABLE_SHIFT = 1,
    BULATLZ_TABLE_AGE   = 2
} bulatlz_table_action;

/* Resolved chunk coordinate mapping returned by bulatlz_pipeline_prepare_chunk(). */
typedef struct bulatlz_chunk_plan {
    uintptr_t            src_virt_base;     /* Virtual base for ASM Pass 1/2/3 (arbitrary uintptr_t) */
    const uint8_t*       real_buf;          /* Real in-bounds pointer corresponding to buf_logical_start */
    uint32_t             buf_logical_start; /* Logical position corresponding to real_buf[0] */
    uint32_t             src_offset;        /* Logical position corresponding to buf + prefix_size */
    uint32_t             eff_prefix;        /* Effective prefix length (<= min(prefix_size, dict_size)) */
    uint32_t             hashed_end;        /* Exclusive end of genuinely-tagged positions inserted into hashtable */
    bulatlz_table_action table_action;      /* Table sync action for auxiliary hash tables */
    uint32_t             age_delta;         /* Aging shift delta when table_action == BULATLZ_TABLE_AGE */
} bulatlz_chunk_plan;

/* Accumulated Pass 1 / Pass 2 batch counters. */
typedef struct bulatlz_mf_stats {
    uint64_t batches;
    uint64_t candidates;
    uint64_t matches;
} bulatlz_mf_stats;

/* Per-chunk Pass 1 / Pass 2 execution context. */
typedef struct bulatlz_mf_runner {
    bulatlz_mf_workspace*          ws;
    const bulatlz_resolved_params* params;
    uintptr_t                      src_virt_base;
    const uint8_t*                 real_buf;
    uint32_t                       buf_logical_start;
    uint32_t                       start;
    uint32_t                       logical_end;
    uint32_t                       limit;
    uint32_t                       genuine_end; /* logical_end - (N + 2): all hash+tag bytes < logical_end */
    uint32_t                       asm_p1_end;  /* <= genuine_end and <= read_end - p1_asm_margin */
    uint32_t                       asm_p2_end;  /* sat_sub(logical_end, M - 1): curpos < asm_p2_end => curpos <= logical_end - M */
    bool                           is_final;    /* true on BULATLZ_END_FINISH / single-shot; allows zero-padded tail inserts */
    bulatlz_pass1_kernel_fn        p1;
    bulatlz_pass2_kernel_fn        p2;
} bulatlz_mf_runner;

/* Per-chunk Pass 3/4 block execution state passed to codec `finish_block` callbacks. */
typedef struct bulatlz_block_run_ctx {
    const bulatlz_resolved_params* params;
    const bulatlz_mf_runner*       runner;
    bool                           run_pass4;
    bool                           is_final_chunk;
    uint32_t                       block_start;
    uint32_t                       next_block_end;
    uint32_t                       parsed_pos;
    uint8_t*                       dst;
    size_t                         dst_cap;
    size_t                         dst_pos;
    uint64_t                       total_cost;
    uint64_t                       total_blocks;
    uint64_t                       total_literals;
    uint64_t                       total_match_toks;
} bulatlz_block_run_ctx;

bulatlz_status bulatlz_pipeline_prepare_chunk(bulatlz_mf_workspace* ws,
                                              const uint8_t*        buf,
                                              size_t                prefix_size,
                                              size_t                src_size,
                                              size_t                src_overrun,
                                              bool                  is_final,
                                              bulatlz_chunk_plan*   out);

void bulatlz_mf_runner_init(bulatlz_mf_runner*             r,
                            bulatlz_mf_workspace*          ws,
                            const bulatlz_resolved_params* p,
                            const bulatlz_chunk_plan*      plan,
                            size_t                         src_size,
                            size_t                         src_overrun,
                            bool                           is_final);

static inline uint32_t bulatlz_mf_runner_hashed_end(const bulatlz_chunk_plan* plan,
                                                    const bulatlz_mf_runner*  runner) {
    uint32_t h = plan->hashed_end;
    if (runner->start < runner->genuine_end) {
        const uint32_t ran_genuine =
            (runner->limit < runner->genuine_end) ? runner->limit : runner->genuine_end;
        if (ran_genuine > h) {
            h = ran_genuine;
        }
    }
    return h;
}

/*
 * Executes one batch of Pass 1 (advancing `*cur` up to `batch_limit`), followed
 * optionally by Pass 2 (writing into `ws->matches` starting at `out_offset`),
 * `blk_matches` recording, and Pass 3 sentinel writing. If `out_nout != NULL`,
 * stores the number of Pareto-optimal matches emitted by Pass 2 in this batch.
 */
bulatlz_status bulatlz_mf_run_batch(const bulatlz_mf_runner* r,
                                    uint32_t*                cur,
                                    uint32_t                 batch_limit,
                                    bool                     run_pass2,
                                    bool                     record_matches,
                                    bool                     write_sentinels,
                                    uint32_t                 out_offset,
                                    uint32_t*                out_nout,
                                    bulatlz_mf_stats*        stats);

/*
 * Advances `*cur` up to `target` using insert-only Pass 1 (respecting `is_final`
 * and `genuine_end`), keeping the 2D hash table up to date without running Pass 2.
 */
void bulatlz_mf_skip_insert(const bulatlz_mf_runner* r,
                            uint32_t*                cur,
                            uint32_t                 target);

/* Runs the complete Pass 1 or Pass 1+2 loop for diagnostic modes (`pass` 1 or 2). */
void bulatlz_mf_run_pass1_or_pass2(const bulatlz_mf_runner* r,
                                   bool                     run_pass2,
                                   bulatlz_mf_stats*        stats);

/* Inserts genuine 4-byte entries for `[start_pos .. end_pos)` into `ht3`. */
void bulatlz_ht3_warmup_range(bulatlz_ht3_entry* ht3,
                              uint32_t           ht3_shift,
                              const uint8_t*     real_buf,
                              uint32_t           buf_logical_start,
                              uint32_t           start_pos,
                              uint32_t           end_pos);

static inline uint32_t bulatlz_ht3_genuine_end(uint32_t logical_end) {
    return (logical_end >= BULATLZ_HT3_SHORT_MAX_LEN)
               ? (logical_end - (BULATLZ_HT3_SHORT_MAX_LEN - 1u))
               : 0u;
}

static inline uint32_t bulatlz_ht3_safe_asm_end(uint32_t logical_end) {
    return (logical_end > BULATLZ_HT3_S3_ASM_MARGIN)
               ? (logical_end - BULATLZ_HT3_S3_ASM_MARGIN)
               : 0u;
}

static inline uint32_t bulatlz_ht3_short_max_dist(uint32_t dict_size) {
    const uint32_t raw = (dict_size > 1u) ? (dict_size - 1u) : 0u;
    return (raw < BULATLZ_HT3_SHORT_MAX_DIST) ? raw : BULATLZ_HT3_SHORT_MAX_DIST;
}

static inline void bulatlz_ws_record_ht3_hashed(bulatlz_mf_workspace* ws,
                                                uint32_t              start,
                                                uint32_t              end,
                                                uint32_t              logical_end) {
    const uint32_t genuine_end = bulatlz_ht3_genuine_end(logical_end);
    const uint32_t hashed      = (end < genuine_end) ? end : genuine_end;
    if (start < hashed) {
        bulatlz_ws_mark_ht3_dirty(ws);
        if (hashed > ws->stream.ht3_prev_hashed_end) {
            ws->stream.ht3_prev_hashed_end = hashed;
        }
    }
}

/*
 * Safe scalar C step for a single trailing position in the 8-byte `ht3` table
 * (`pos >= logical_end - BULATLZ_HT3_S3_ASM_MARGIN`), matching the ASM
 * `{pos_p1, data4}` contract without reading past `logical_end`.
 * Inserts into `ht3` only when `avail >= 4` so every slot stores 4 genuine bytes;
 * at `avail == 3`, performs a lookup-only check clamped to 3 bytes.
 * Sets `*out_dist` and `*out_len` (0 when no valid match of length >= 3 is found)
 * and returns the packed `short_dist` value `(slen << 29) | dist` (or 0).
 */
static inline uint32_t bulatlz_ht3_step_tail_c(bulatlz_ht3_entry* ht3,
                                               uint32_t           ht3_shift,
                                               uint32_t           short_max_dist,
                                               const uint8_t*     real_buf,
                                               uint32_t           buf_logical_start,
                                               uint32_t           logical_end,
                                               uint32_t           pos,
                                               uint32_t*          out_dist,
                                               uint32_t*          out_len) {
    const uint32_t avail = logical_end - pos;

    *out_dist = 0u;
    *out_len  = 0u;

    if (avail >= 3u) {
        const uint8_t* const    pc  = real_buf + (pos - buf_logical_start);
        const uint32_t          v3  = (uint32_t)pc[0] | ((uint32_t)pc[1] << 8) | ((uint32_t)pc[2] << 16);
        const uint32_t          h   = (uint32_t)(v3 * BULATLZ_HASH3_K32) >> ht3_shift;
        const bulatlz_ht3_entry old = ht3[h];
        uint32_t                cur4;
        if (avail >= BULATLZ_HT3_SHORT_MAX_LEN) {
            memcpy(&cur4, pc, sizeof(cur4));
            ht3[h].pos_p1 = pos + 1u;
            ht3[h].data4  = cur4;
        } else {
            cur4 = v3;
        }
        if (old.pos_p1 != 0u) {
            const uint32_t dist = (pos + 1u) - old.pos_p1;
            if (dist >= 1u && dist <= short_max_dist) {
                const uint32_t diff = cur4 ^ old.data4;
                uint32_t       slen = (diff == 0u) ? 4u : (bulatlz_ctz32(diff) >> 3);
                if (slen > avail) {
                    slen = avail;
                }
                if (slen >= 3u) {
                    *out_dist = dist;
                    *out_len  = slen;
                }
                return (slen << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist;
            }
        }
    }
    return 0u;
}

#endif /* BULATLZ_HAS_ASM */

/*
 * Unified codec descriptor bundling spec, level presets, and codec-specific
 * hooks invoked by the common Pass 1..4 pipeline driver in `pipeline_common.c`.
 */
typedef struct bulatlz_codec_ops {
    bulatlz_codec               codec;
    const bulatlz_codec_spec*   spec;
    const bulatlz_level_preset* level_presets; /* [BULATLZ_NUM_LEVELS] */

    size_t         (*compress_bound)(size_t src_size, uint32_t eff_block);
    bulatlz_status (*prepare_codec)(bulatlz_mf_workspace*          ws,
                                    void*                          pipe,
                                    const bulatlz_resolved_params* p,
                                    uint32_t                       max_blk_len);
    bulatlz_status (*begin_codec)(bulatlz_mf_workspace*          ws,
                                  void*                          pipe,
                                  const bulatlz_resolved_params* p,
                                  uint64_t                       pledged_src_size,
                                  uint32_t                       flags);
#ifdef BULATLZ_HAS_ASM
    bulatlz_status (*flush_empty)(bulatlz_mf_workspace* ws,
                                  void*                 pipe,
                                  uint8_t*              dst,
                                  size_t                dst_cap,
                                  size_t*               out_written);
    bulatlz_status (*finish_empty)(bulatlz_mf_workspace*          ws,
                                   void*                          pipe,
                                   const bulatlz_resolved_params* p,
                                   uint8_t*                       dst,
                                   size_t                         dst_cap,
                                   size_t*                        out_written);
    bulatlz_status (*begin_chunk)(bulatlz_mf_workspace*          ws,
                                  void*                          pipe,
                                  const bulatlz_resolved_params* p,
                                  const bulatlz_chunk_plan*      plan,
                                  uint8_t*                       dst,
                                  size_t                         dst_cap);
    void           (*init_parser)(bulatlz_mf_workspace*          ws,
                                  void*                          pipe,
                                  const bulatlz_resolved_params* p,
                                  const bulatlz_chunk_plan*      plan,
                                  const bulatlz_mf_runner*       runner);
    bulatlz_status (*run_chunk_blocks)(bulatlz_mf_workspace*  ws,
                                       void*                  pipe,
                                       bulatlz_block_run_ctx* blk,
                                       bulatlz_mf_stats*      mf_stats);
    uint64_t       (*run_parser_step)(bulatlz_mf_workspace* ws,
                                      void*                 pipe,
                                      uint32_t              pos_start,
                                      uint32_t              pos_end,
                                      uint32_t              block_start);
    bulatlz_status (*finish_block)(bulatlz_mf_workspace*  ws,
                                   void*                  pipe,
                                   bulatlz_block_run_ctx* blk);
    void           (*reset_parser_block)(void* pipe);
    bulatlz_status (*finish_chunk)(bulatlz_mf_workspace* ws,
                                   void*                 pipe,
                                   bulatlz_end_op        end_op,
                                   size_t*               io_dst_pos);
#endif /* BULATLZ_HAS_ASM */
} bulatlz_codec_ops;

void           bulatlz_mf_workspace_init(bulatlz_mf_workspace* ws);
void           bulatlz_mf_workspace_destroy(bulatlz_mf_workspace* ws);
void           bulatlz_mf_workspace_reset_stream(bulatlz_mf_workspace* ws);
bulatlz_status bulatlz_mf_workspace_get_info(const bulatlz_mf_workspace* ws, bulatlz_cctx_info* out_info);
const char*    bulatlz_mf_workspace_error_message(const bulatlz_mf_workspace* ws);

bulatlz_status bulatlz_pipeline_validate_src_size(bulatlz_mf_workspace*          ws,
                                                  const bulatlz_resolved_params* p,
                                                  uint32_t                       src_offset,
                                                  size_t                         src_size);

bulatlz_status bulatlz_pipeline_prepare(bulatlz_mf_workspace*    ws,
                                        const bulatlz_codec_ops* ops,
                                        void*                    pipe,
                                        const bulatlz_params*    params,
                                        size_t                   max_src_size);

bulatlz_status bulatlz_pipeline_begin(bulatlz_mf_workspace*    ws,
                                      const bulatlz_codec_ops* ops,
                                      void*                    pipe,
                                      const bulatlz_params*    params,
                                      uint64_t                 pledged_src_size,
                                      uint32_t                 flags);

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
                                               bulatlz_stats*           out_stats);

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
                                         bulatlz_stats*           out_stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_COMMON_PIPELINE_COMMON_H */
