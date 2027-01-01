/* SPDX-License-Identifier: MIT */
/*
 * Copyright 2016 Eric Biggers
 * Copyright 2024 Google LLC
 * Copyright 2026 Bulat Ziganshin (BulatLZ DEFLATE backend adapter)
 *
 * Minimal C ABI for the extracted MIT-licensed DEFLATE entropy backend
 * (derived from ebiggers/libdeflate: lib/deflate_constants.h & lib/deflate_compress.c).
 * Licensed under the MIT License (see LICENSE-libdeflate.txt in this directory
 * and THIRD_PARTY_LICENSES.md).
 *
 * Encodes sequences of (literal_run, match_length, match_offset) into a raw
 * RFC 1951 DEFLATE bitstream with automatic Dynamic / Static / Stored block selection.
 */

#ifndef BULATLZ_DEFLATE_BACKEND_C_H
#define BULATLZ_DEFLATE_BACKEND_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    BDF_NUM_LITLEN_SYMS    = 288,
    BDF_NUM_OFFSET_SYMS    = 32,
    BDF_MIN_MATCH_LEN      = 3,
    BDF_MAX_MATCH_LEN      = 258,
    BDF_MAX_MATCH_OFFSET   = 32768,
    BDF_SEQ_LENGTH_SHIFT   = 23,
    BDF_SEQ_LITRUNLEN_MASK = (1u << 23) - 1u
};

struct bdf_bitstream {
    uint64_t bitbuf;
    unsigned bitcount;
    uint8_t* start;
    uint8_t* next;
    uint8_t* end;
    bool     overflow;
};

struct bdf_freqs {
    uint32_t litlen[BDF_NUM_LITLEN_SYMS];
    uint32_t offset[BDF_NUM_OFFSET_SYMS];
};

struct bdf_lens {
    uint8_t litlen[BDF_NUM_LITLEN_SYMS];
    uint8_t offset[BDF_NUM_OFFSET_SYMS];
};

struct bdf_sequence {
    /*
     * Low 23 bits (BDF_SEQ_LITRUNLEN_MASK): number of literals preceding this match.
     * High 9 bits (>> BDF_SEQ_LENGTH_SHIFT): match length (3..258), or 0 for the
     * mandatory trailing sentinel (which may carry trailing literals).
     */
    uint32_t litrunlen_and_length;
    uint16_t offset;        /* 1-based distance in [1 .. 32768]; 0 on sentinel */
    uint16_t offset_symbol; /* Precomputed offset slot in [0 .. 29]; 0 on sentinel */
};

/* Opaque backend state (~3.5-4 KiB: static_codes + dynamic header scratch buffers) */
struct bdf_state;

struct bdf_state* bdf_state_create(void);
void              bdf_state_destroy(struct bdf_state* st);

/* Recommended safe worst-case output buffer size for raw DEFLATE */
size_t bdf_compress_bound(size_t src_size);

void   bdf_bitstream_init(struct bdf_bitstream* os, uint8_t* dst, size_t dst_cap);
void   bdf_bitstream_reset_dst(struct bdf_bitstream* os, uint8_t* dst, size_t dst_cap);
size_t bdf_bitstream_bytes_written(const struct bdf_bitstream* os); /* Returns 0 on overflow */
void   bdf_emit_sync_flush(struct bdf_bitstream* os);               /* RFC 1951 empty Stored block */
size_t bdf_bitstream_finish(struct bdf_bitstream* os);              /* Returns 0 on overflow */

/*
 * Flushes one DEFLATE block (Dynamic, Static, or Stored - whichever is smallest).
 *
 * Preconditions:
 *   - seqs[] ends with a sentinel entry whose length == 0.
 *   - Sum of all litrunlen + match lengths in seqs[] equals block_len.
 *   - freqs contains exact counts of literals, length slots (257..285), offset slots (0..29),
 *     and freqs->litlen[256] == 1 (EOB).
 *   - If out_lens != NULL, receives the resulting canonical Huffman code lengths
 *     for the block (static lengths if Static won, dynamic lengths if Dynamic won, or
 *     dynamic lengths computed before Stored fallback).
 */
void bdf_flush_block(struct bdf_state*          st,
                     struct bdf_bitstream*      os,
                     const uint8_t*             in_block,
                     uint32_t                   block_len,
                     const struct bdf_sequence* seqs,
                     const struct bdf_freqs*    freqs,
                     bool                       is_final,
                     struct bdf_lens*           out_lens);

/* Exported RFC 1951 tables (defined in deflate_backend_c.c) */
extern const uint8_t bdf_length_slot[BDF_MAX_MATCH_LEN + 1];
extern const uint8_t bdf_extra_length_bits[29];
extern const uint8_t bdf_extra_offset_bits[32];

/* Maps 1-based offset in [1 .. 32768] to RFC 1951 offset slot in [0 .. 29] */
uint16_t bdf_get_offset_slot(uint32_t offset);

#ifdef __cplusplus
}
#endif

#endif /* BULATLZ_DEFLATE_BACKEND_C_H */
