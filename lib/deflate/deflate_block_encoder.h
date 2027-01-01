/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_DEFLATE_BLOCK_ENCODER_H
#define BULATLZ_DEFLATE_BLOCK_ENCODER_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../3rd-party/libdeflate/deflate_backend_c.h"
#include "../common/pipeline_utils.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bulatlz_deflate_seq {
    uint32_t lit_len;
    uint16_t match_len; /* 0 for trailing literals sentinel */
    uint16_t offset;    /* 1 .. 32768 */
} bulatlz_deflate_seq;

BULATLZ_DEFINE_SEQ_BUF(bulatlz_deflate_seq_buf, bulatlz_deflate_seq)

typedef struct bulatlz_deflate_block_encoder {
    struct bdf_state*    state;
    struct bdf_bitstream os;
    struct bdf_freqs     freqs;
    struct bdf_lens      last_lens;
    struct bdf_sequence* seqs;
    size_t               seqs_cap;
    uint32_t             max_block_size;
} bulatlz_deflate_block_encoder;

static inline bool bulatlz_deflate_block_encoder_init(bulatlz_deflate_block_encoder* enc) {
    memset(enc, 0, sizeof(*enc));
    enc->state = bdf_state_create();
    return enc->state != NULL;
}

static inline void bulatlz_deflate_block_encoder_destroy(bulatlz_deflate_block_encoder* enc) {
    if (enc == NULL) {
        return;
    }
    free(enc->seqs);
    if (enc->state != NULL) {
        bdf_state_destroy(enc->state);
    }
    memset(enc, 0, sizeof(*enc));
}

/*
 * Pre-allocates the sequence buffer once for max_block_size (recommended 32-128 KiB).
 * Worst-case sequence count: all matches of length 3 -> max_block_size / 3 + 1.
 */
static inline bool bulatlz_deflate_block_encoder_prepare_block_cap(bulatlz_deflate_block_encoder* enc,
                                                                   uint32_t                       max_block_size) {
    const size_t need = (size_t)max_block_size / (size_t)BDF_MIN_MATCH_LEN + 2u;
    assert(max_block_size <= BDF_SEQ_LITRUNLEN_MASK);
    if (need > enc->seqs_cap) {
        struct bdf_sequence* p;
        if (need > SIZE_MAX / sizeof(struct bdf_sequence)) {
            return false;
        }
        p = (struct bdf_sequence*)realloc(enc->seqs, need * sizeof(struct bdf_sequence));
        if (p == NULL) {
            return false;
        }
        enc->seqs     = p;
        enc->seqs_cap = need;
    }
    if (max_block_size > enc->max_block_size) {
        enc->max_block_size = max_block_size;
    }
    return true;
}

static inline void bulatlz_deflate_block_encoder_reset_stream(bulatlz_deflate_block_encoder* enc) {
    memset(&enc->os, 0, sizeof(enc->os));
}

static inline void bulatlz_deflate_block_encoder_begin_stream(bulatlz_deflate_block_encoder* enc,
                                                              uint8_t*                       dst,
                                                              size_t                         dst_cap) {
    bdf_bitstream_init(&enc->os, dst, dst_cap);
}

static inline void bulatlz_deflate_block_encoder_begin_chunk(bulatlz_deflate_block_encoder* enc,
                                                             uint8_t*                       dst,
                                                             size_t                         dst_cap) {
    bdf_bitstream_reset_dst(&enc->os, dst, dst_cap);
}

/*
 * Mode B: batch sequence input (ZSTD_compressSequences-style).
 * Closes the block, emits Dynamic / Static / Stored block into the bitstream,
 * and returns the resulting canonical Huffman lengths for pricing feedback.
 */
static inline const struct bdf_lens* bulatlz_deflate_block_encoder_encode_block(
    bulatlz_deflate_block_encoder* enc,
    const uint8_t*                 src_block,
    uint32_t                       block_len,
    const bulatlz_deflate_seq*     in_seqs,
    size_t                         n_seqs,
    bool                           is_final) {
    const uint8_t* p          = src_block;
    uint32_t       cur_litrun = 0u;
    size_t         out_n      = 0u;
    size_t         i          = 0u;

    assert(block_len <= enc->max_block_size);
    memset(&enc->freqs, 0, sizeof(enc->freqs));

    for (i = 0u; i < n_seqs; ++i) {
        const bulatlz_deflate_seq s = in_seqs[i];
        uint32_t                  k = 0u;
        for (k = 0u; k < s.lit_len; ++k) {
            ++enc->freqs.litlen[p[k]];
        }
        p          += s.lit_len;
        cur_litrun += s.lit_len;
        if (s.match_len != 0u) {
            const uint32_t len    = s.match_len;
            const uint32_t offset = s.offset;
            uint16_t       off_slot;
            assert(len >= BDF_MIN_MATCH_LEN && len <= BDF_MAX_MATCH_LEN);
            assert(offset >= 1u && offset <= BDF_MAX_MATCH_OFFSET);
            assert(out_n < enc->seqs_cap);

            off_slot = bdf_get_offset_slot(offset);
            ++enc->freqs.litlen[257u + bdf_length_slot[len]];
            ++enc->freqs.offset[off_slot];

            enc->seqs[out_n].litrunlen_and_length = (len << BDF_SEQ_LENGTH_SHIFT) | cur_litrun;
            enc->seqs[out_n].offset               = (uint16_t)offset;
            enc->seqs[out_n].offset_symbol        = off_slot;
            ++out_n;

            cur_litrun = 0u;
            p         += len;
        }
    }

    assert((block_len == 0u) ? (p == src_block) : ((uint32_t)(p - src_block) == block_len));
    assert(out_n < enc->seqs_cap);

    /* Mandatory sequence terminator + EOB symbol (256) */
    enc->seqs[out_n].litrunlen_and_length = cur_litrun;
    enc->seqs[out_n].offset               = 0u;
    enc->seqs[out_n].offset_symbol        = 0u;
    ++out_n;
    enc->freqs.litlen[256] = 1u;

    bdf_flush_block(enc->state, &enc->os, src_block, block_len,
                    enc->seqs, &enc->freqs, is_final, &enc->last_lens);
    return &enc->last_lens;
}

/* Convenience helper for encoding a 0-byte input as a single valid empty final block */
static inline void bulatlz_deflate_block_encoder_encode_empty_final_block(bulatlz_deflate_block_encoder* enc) {
    const struct bdf_sequence term = {0u, 0u, 0u};
    memset(&enc->freqs, 0, sizeof(enc->freqs));
    enc->freqs.litlen[256] = 1u;
    bdf_flush_block(enc->state, &enc->os, NULL, 0u, &term, &enc->freqs, true, &enc->last_lens);
}

static inline void bulatlz_deflate_block_encoder_emit_sync_flush(bulatlz_deflate_block_encoder* enc) {
    bdf_emit_sync_flush(&enc->os);
}

static inline size_t bulatlz_deflate_block_encoder_bytes_written(const bulatlz_deflate_block_encoder* enc) {
    return bdf_bitstream_bytes_written(&enc->os);
}

static inline size_t bulatlz_deflate_block_encoder_finish_stream(bulatlz_deflate_block_encoder* enc) {
    return bdf_bitstream_finish(&enc->os);
}

static inline bool bulatlz_deflate_block_encoder_overflow(const bulatlz_deflate_block_encoder* enc) {
    return enc->os.overflow;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_DEFLATE_BLOCK_ENCODER_H */
