/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Bulat Ziganshin (BulatLZ incremental block adapter)
 *
 * Minimal C11 ABI for the extracted BSD-3-Clause Zstandard (RFC 8878)
 * incremental block-level entropy backend (derived from facebook/zstd,
 * commit 42aeb1f5b69030613df4f275109867b7733acac4: zstd_compress.c, hist.c,
 * fse_compress.c, huf_compress.c, zstd_compress_literals.c,
 * zstd_compress_sequences.c, error_private.c).
 *
 * Distributed solely under the BSD-3-Clause license (see LICENSE-zstd.txt in
 * this directory and THIRD_PARTY_LICENSES.md); the upstream GPLv2 option is
 * not selected.
 *
 * Encodes sequences of (lit_len, match_len, offset) block-by-block into a
 * single RFC 8878 Zstandard frame with persistent inter-block Huffman/FSE
 * repeat tables, zero input history buffer (no inBuff), and fixed ~632 KiB
 * encoder state regardless of file size or windowLog.
 */

#ifndef BULATLZ_ZSTD_BACKEND_C_H
#define BULATLZ_ZSTD_BACKEND_C_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    BZS_MAX_BLOCK_SIZE   = 131072u, /* ZSTD_BLOCKSIZE_MAX (128 KiB) */
    BZS_MIN_MATCH_LEN    = 3u,
    BZS_MIN_WINDOW_LOG   = 10u,     /* 1 KiB */
    BZS_MAX_WINDOW_LOG   = 31u,     /* 2 GiB (RFC 8878 64-bit max) */
    BZS_FRAME_HEADER_MAX = 18u,
    BZS_BLOCK_HEADER_SZ  = 3u,
    BZS_CHECKSUM_SZ      = 4u,
    BZS_DEFAULT_STRATEGY = 8        /* ZSTD_btultra (matches compressionLevel=19) */
};

#define BZS_CONTENT_SIZE_UNKNOWN ((uint64_t)-1)

struct bzs_sequence {
    uint32_t lit_len;   /* Literals preceding this match */
    uint32_t match_len; /* Match length (>= 3) */
    uint32_t offset;    /* 1-based raw match distance in [1 .. (1ULL << window_log)] */
};

/* Opaque incremental frame/block encoder state (~632 KiB fixed). */
struct bzs_state;

struct bzs_state* bzs_state_create(void);
void              bzs_state_destroy(struct bzs_state* st);

/* Worst-case compressed frame size for a known src_size and block_size (inline, ISA-neutral). */
static inline size_t bzs_compress_bound(size_t src_size, uint32_t block_size) {
    if (src_size == 0u) {
        return (size_t)BZS_FRAME_HEADER_MAX + (size_t)BZS_BLOCK_HEADER_SZ + (size_t)BZS_CHECKSUM_SZ + 64u;
    }
    {
        const uint32_t eff_block = (block_size > 0u && block_size <= BZS_MAX_BLOCK_SIZE)
                                       ? block_size
                                       : (uint32_t)BZS_MAX_BLOCK_SIZE;
        const size_t num_blocks     = (src_size - 1u) / (size_t)eff_block + 1u;
        const size_t fixed_overhead = (size_t)BZS_FRAME_HEADER_MAX + (size_t)BZS_CHECKSUM_SZ + 64u;
        size_t       overhead;
        if (num_blocks > (SIZE_MAX - fixed_overhead) / (size_t)BZS_BLOCK_HEADER_SZ) {
            return 0u;
        }
        overhead = num_blocks * (size_t)BZS_BLOCK_HEADER_SZ + fixed_overhead;
        if (src_size > SIZE_MAX - overhead) {
            return 0u;
        }
        return src_size + overhead;
    }
}

/* Worst-case compressed output size for a single block (including frame header). */
size_t bzs_block_bound(uint32_t block_size);

/*
 * Starts a new RFC 8878 Zstandard frame (resets entropy repeat tables and frame state).
 *   - window_log: in [BZS_MIN_WINDOW_LOG .. BZS_MAX_WINDOW_LOG]; RFC 8878 requires
 *                 (1ULL << window_log) >= every encoded block_len.
 *   - pledged_src_size: exact total uncompressed size (encoded in Frame_Content_Size),
 *                 or BZS_CONTENT_SIZE_UNKNOWN for streaming frames.
 *   - strategy: Zstd strategy [1..9] controlling entropy effort (use BZS_DEFAULT_STRATEGY = 8).
 *   - content_checksum: if true, sets Content_Checksum_Flag in the frame header and appends the
 *                 32-bit little-endian XXH64 content checksum after the final block.
 * Returns 0 on success, or non-zero on invalid parameters (inspect bzs_error_message()).
 */
int bzs_begin_frame(struct bzs_state* st,
                    uint32_t window_log,
                    uint64_t pledged_src_size,
                    int strategy,
                    bool content_checksum);

/*
 * Starts a raw-blocks-only encoding session (for external MT worker assembly).
 * Resets entropy repeat tables, suppresses Frame_Header emission (`header_written = true`),
 * disables per-worker XXH64 (`content_checksum = false`), and leaves `pledged_src_size` unknown.
 * Returns 0 on success, or non-zero on invalid parameters.
 */
int bzs_begin_raw_blocks(struct bzs_state* st, uint32_t window_log, int strategy);

/*
 * Stateless helper that writes an RFC 8878 Frame_Header into dst[0 .. dst_cap).
 * Returns header bytes written (6..14), or 0 if window_log is invalid or dst_cap is insufficient.
 */
size_t bzs_write_frame_header_standalone(uint32_t window_log,
                                         uint64_t pledged_src_size,
                                         bool content_checksum,
                                         uint8_t* dst,
                                         size_t dst_cap);

/*
 * Writes the RFC 8878 frame header into dst[0 .. dst_cap) if not already written.
 * Also invoked automatically by bzs_encode_block() / bzs_encode_empty_frame() / bzs_finish_empty_block().
 * Returns bytes written (> 0), or 0 on error.
 */
size_t bzs_write_frame_header(struct bzs_state* st, uint8_t* dst, size_t dst_cap);

/*
 * Encodes one Zstandard block of block_len bytes (1 <= block_len <= min(128 KiB, 1 << window_log))
 * into dst[0 .. dst_cap).
 *
 *   - src_block[0 .. block_len): uncompressed bytes of THIS block only (no history before
 *     src_block is ever read).
 *   - seqs[0 .. num_seqs): normal match sequences (offset >= 1, match_len >= min_match_len).
 *   - last_lit_len: trailing literals after the last match (0 .. block_len).
 *   - min_match_len: minimum valid match length (>= 3), checked when validate == true.
 *   - is_final: sets the Last_Block bit and verifies pledged_src_size if known.
 *   - validate: checks cumulative-frame offset bounds, match lengths, and exact block length sum.
 *
 * Returns bytes written (> 0), or 0 on error (inspect bzs_has_error() / bzs_error_message()).
 */
size_t bzs_encode_block(struct bzs_state* st,
                        uint8_t* dst, size_t dst_cap,
                        const uint8_t* src_block, uint32_t block_len,
                        const struct bzs_sequence* seqs, size_t num_seqs,
                        uint32_t last_lit_len,
                        uint32_t min_match_len,
                        bool is_final,
                        bool validate);

/*
 * Encodes a valid 0-byte RFC 8878 frame (header with FCS=0 + empty last raw block).
 * Fails if any bytes were already consumed. Returns bytes written (> 0), or 0 on error.
 */
size_t bzs_encode_empty_frame(struct bzs_state* st, uint8_t* dst, size_t dst_cap);

/*
 * Closes either an empty (consumed == 0) or non-empty (consumed > 0) stream with a 3-byte
 * empty final raw block (`01 00 00`), emitting the Frame_Header first if unwritten and the
 * optional 4-byte XXH64 checksum if enabled. Verifies pledged_src_size when known.
 * Returns bytes written (> 0), or 0 on error.
 */
size_t bzs_finish_empty_block(struct bzs_state* st, uint8_t* dst, size_t dst_cap);

/* Incremental XXH64 helpers backed by the embedded XXH64 implementation (88-byte state). */
void     bzs_xxh64_init(uint64_t state[11]);
void     bzs_xxh64_update(uint64_t state[11], const void* src, size_t src_size);
uint64_t bzs_xxh64_digest(const uint64_t state[11]);

bool        bzs_has_error(const struct bzs_state* st);
const char* bzs_error_message(const struct bzs_state* st);

#ifdef __cplusplus
}
#endif

#endif /* BULATLZ_ZSTD_BACKEND_C_H */
