/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Bulat Ziganshin (BulatLZ incremental block adapter)
 *
 * Incremental block-level RFC 8878 Zstandard entropy backend.
 *
 * Adapts frame/block encoding logic from facebook/zstd
 * (lib/compress/zstd_compress.c) and compiles the minimal verbatim
 * entropy-encoding subset of facebook/zstd (commit
 * 42aeb1f5b69030613df4f275109867b7733acac4) inside a single translation unit
 * with private symbol isolation (bzs_priv_*), exporting only the internal
 * bzs_* ABI declared in zstd_backend_c.h.
 *
 * Distributed solely under the BSD-3-Clause license (see LICENSE-zstd.txt in
 * this directory and THIRD_PARTY_LICENSES.md); the upstream GPLv2 option is
 * not selected.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  * Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 *  * Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 *  * Neither the name Facebook, nor Meta, nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "zstd_backend_c.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * Build configuration for verbatim upstream zstd entropy sources
 * --------------------------------------------------------------------------- */
#define DEBUGLEVEL 0
#define ZSTD_NO_TRACE
#define ZSTD_NO_UNUSED_FUNCTIONS
#define ZSTD_LEGACY_SUPPORT 0
#define ZSTD_DISABLE_ASM 1
#define MEM_MODULE
#undef  XXH_NAMESPACE
#define XXH_NAMESPACE BZS_XXH_
#undef  XXH_PRIVATE_API
#define XXH_PRIVATE_API
#undef  XXH_INLINE_ALL
#define XXH_INLINE_ALL
#define ZSTD_DEPS_NEED_MALLOC
#define ZSTD_DEPS_NEED_MATH64
#define ZSTDLIB_VISIBILITY
#define ZSTDERRORLIB_VISIBILITY

/*
 * Isolate all non-static upstream symbols so libbulatlz exports zero
 * ZSTD_*, FSE_*, HUF_*, HIST_*, or ERR_* symbols and can link cleanly beside
 * any system libzstd (static or shared) in unit tests.
 */
#define ERR_getErrorString                bzs_priv_ERR_getErrorString
#define ZSTD_cParam_getBounds             bzs_priv_ZSTD_cParam_getBounds

#define HIST_isError                      bzs_priv_HIST_isError
#define HIST_add                          bzs_priv_HIST_add
#define HIST_count_simple                 bzs_priv_HIST_count_simple
#define HIST_count_parallel_wksp          bzs_priv_HIST_count_parallel_wksp
#define HIST_countFast_wksp               bzs_priv_HIST_countFast_wksp
#define HIST_count_wksp                   bzs_priv_HIST_count_wksp
#define HIST_countFast                    bzs_priv_HIST_countFast
#define HIST_count                        bzs_priv_HIST_count

#define FSE_buildCTable_wksp              bzs_priv_FSE_buildCTable_wksp
#define FSE_NCountWriteBound              bzs_priv_FSE_NCountWriteBound
#define FSE_writeNCount                   bzs_priv_FSE_writeNCount
#define FSE_optimalTableLog_internal      bzs_priv_FSE_optimalTableLog_internal
#define FSE_optimalTableLog               bzs_priv_FSE_optimalTableLog
#define FSE_normalizeCount                bzs_priv_FSE_normalizeCount
#define FSE_buildCTable_rle               bzs_priv_FSE_buildCTable_rle
#define FSE_compress_usingCTable          bzs_priv_FSE_compress_usingCTable
#define FSE_compressBound                 bzs_priv_FSE_compressBound

#define HUF_readCTableHeader              bzs_priv_HUF_readCTableHeader
#define HUF_writeCTable_wksp              bzs_priv_HUF_writeCTable_wksp
#define HUF_readCTable                    bzs_priv_HUF_readCTable
#define HUF_getNbBitsFromCTable           bzs_priv_HUF_getNbBitsFromCTable
#define HUF_buildCTable_wksp              bzs_priv_HUF_buildCTable_wksp
#define HUF_estimateCompressedSize        bzs_priv_HUF_estimateCompressedSize
#define HUF_validateCTable                bzs_priv_HUF_validateCTable
#define HUF_compressBound                 bzs_priv_HUF_compressBound
#define HUF_compress1X_usingCTable        bzs_priv_HUF_compress1X_usingCTable
#define HUF_compress4X_usingCTable        bzs_priv_HUF_compress4X_usingCTable
#define HUF_cardinality                   bzs_priv_HUF_cardinality
#define HUF_minTableLog                   bzs_priv_HUF_minTableLog
#define HUF_optimalTableLog               bzs_priv_HUF_optimalTableLog
#define HUF_compress1X_repeat             bzs_priv_HUF_compress1X_repeat
#define HUF_compress4X_repeat             bzs_priv_HUF_compress4X_repeat
#define HUF_readStats                     bzs_priv_HUF_readStats

#define ZSTD_noCompressLiterals           bzs_priv_ZSTD_noCompressLiterals
#define ZSTD_compressRleLiteralsBlock     bzs_priv_ZSTD_compressRleLiteralsBlock
#define ZSTD_compressLiterals             bzs_priv_ZSTD_compressLiterals
#define ZSTD_fseBitCost                   bzs_priv_ZSTD_fseBitCost
#define ZSTD_crossEntropyCost             bzs_priv_ZSTD_crossEntropyCost
#define ZSTD_selectEncodingType           bzs_priv_ZSTD_selectEncodingType
#define ZSTD_buildCTable                  bzs_priv_ZSTD_buildCTable
#define ZSTD_encodeSequences              bzs_priv_ZSTD_encodeSequences

/* ---------------------------------------------------------------------------
 * Include verbatim upstream entropy sources (warnings scoped strictly to
 * third-party upstream code; our adapter below compiles with full strictness)
 * --------------------------------------------------------------------------- */
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wpedantic"
#  pragma clang diagnostic ignored "-Wunused-function"
#  pragma clang diagnostic ignored "-Wunused-parameter"
#  pragma clang diagnostic ignored "-Wsign-compare"
#elif defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wpedantic"
#  pragma GCC diagnostic ignored "-Wunused-function"
#  pragma GCC diagnostic ignored "-Wunused-parameter"
#  pragma GCC diagnostic ignored "-Wsign-compare"
#elif defined(_MSC_VER)
#  pragma warning(push, 3)
#endif

#include "upstream/common/zstd_deps.h"
#include "upstream/common/zstd_internal.h"
#include "upstream/compress/zstd_compress_internal.h"

/*
 * Dead-code stub for HUF_readStats, which is only referenced by the unused
 * dictionary helper HUF_readCTable() inside huf_compress.c. Defining it here
 * avoids pulling in entropy_common.c and fse_decompress.c.
 */
size_t HUF_readStats(BYTE* huffWeight, size_t hwSize,
                     U32* rankStats, U32* nbSymbolsPtr, U32* tableLogPtr,
                     const void* src, size_t srcSize)
{
    (void)huffWeight; (void)hwSize; (void)rankStats;
    (void)nbSymbolsPtr; (void)tableLogPtr; (void)src; (void)srcSize;
    return ERROR(GENERIC);
}

/*
 * Minimal stub for ZSTD_cParam_getBounds, referenced by the debug assert in
 * ZSTD_minGain() (zstd_compress_internal.h) when NDEBUG is not defined.
 */
ZSTD_bounds ZSTD_cParam_getBounds(ZSTD_cParameter cParam)
{
    ZSTD_bounds bounds = { 0, 0, 0 };
    if (cParam == ZSTD_c_strategy) {
        bounds.lowerBound = ZSTD_fast;
        bounds.upperBound = ZSTD_btultra2;
        return bounds;
    }
    bounds.error = ERROR(parameter_unsupported);
    return bounds;
}

#include "upstream/common/error_private.c"
#include "upstream/compress/hist.c"
#include "upstream/compress/fse_compress.c"
#include "upstream/compress/huf_compress.c"
#include "upstream/compress/zstd_compress_literals.c"
#include "upstream/compress/zstd_compress_sequences.c"

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif

/* ---------------------------------------------------------------------------
 * Incremental Zstandard Frame & Block Entropy Encoder (our C11 adapter)
 * --------------------------------------------------------------------------- */

#define BZS_MAX_BLOCK_SEQS ((BZS_MAX_BLOCK_SIZE / BZS_MIN_MATCH_LEN) + 1u)
#define BZS_SUSPECT_UNCOMPRESSIBLE_LIT_RATIO 20u
#define BZS_RLE_MAX_COMPRESSED_SIZE 25u

struct bzs_state {
    ZSTD_entropyCTables_t entropy[2];
    ZSTD_entropyCTables_t* prev_entropy;
    ZSTD_entropyCTables_t* next_entropy;

    /* Per-block sequence & literal scratch buffers (~600 KiB fixed) */
    SeqDef   seqs[BZS_MAX_BLOCK_SEQS];
    BYTE     ll_codes[BZS_MAX_BLOCK_SEQS];
    BYTE     ml_codes[BZS_MAX_BLOCK_SEQS];
    BYTE     of_codes[BZS_MAX_BLOCK_SEQS];
    BYTE     lit_buf[BZS_MAX_BLOCK_SIZE + WILDCOPY_OVERLENGTH];
    unsigned count_buf[MaxSeq + 1];
    uint64_t entropy_wksp[(HUF_WORKSPACE_SIZE + sizeof(uint64_t) - 1u) / sizeof(uint64_t)];

    /* Frame state */
    XXH64_state_t xxh_state;
    uint32_t      window_log;
    uint64_t      pledged_src_size;
    uint64_t      consumed_src_size;
    ZSTD_strategy strategy;
    int           bmi2;
    bool          content_checksum;
    bool          frame_initialized;
    bool          header_written;
    bool          is_first_block;
    bool          frame_ended;

    /* Error state */
    bool        has_error;
    const char* error_msg;
};

static void bzs_set_error(struct bzs_state* st, const char* msg)
{
    st->has_error = true;
    st->error_msg = msg ? msg : "Zstd backend error";
}

static void bzs_set_zstd_error(struct bzs_state* st, size_t code)
{
    st->has_error = true;
    st->error_msg = ERR_getErrorName(code);
}

static void bzs_reset_entropy(ZSTD_entropyCTables_t* e)
{
    e->huf.repeatMode             = HUF_repeat_none;
    e->fse.offcode_repeatMode     = FSE_repeat_none;
    e->fse.matchlength_repeatMode = FSE_repeat_none;
    e->fse.litlength_repeatMode   = FSE_repeat_none;
}

static bool bzs_is_rle_block(const uint8_t* src, uint32_t len)
{
    if (len == 0u) {
        return false;
    }
    const uint8_t b = src[0];
    for (uint32_t i = 1u; i < len; ++i) {
        if (src[i] != b) {
            return false;
        }
    }
    return true;
}

static size_t bzs_write_raw_block(uint8_t* dst, size_t dst_cap,
                                  const uint8_t* src, uint32_t block_len,
                                  uint32_t last_block)
{
    const size_t total = (size_t)block_len + BZS_BLOCK_HEADER_SZ;
    if (total > dst_cap) {
        return ERROR(dstSize_tooSmall);
    }
    const U32 hdr = last_block + (((U32)bt_raw) << 1) + ((U32)block_len << 3);
    MEM_writeLE24(dst, hdr);
    if (block_len > 0u) {
        memcpy(dst + BZS_BLOCK_HEADER_SZ, src, block_len);
    }
    return total;
}

static size_t bzs_write_rle_block(uint8_t* dst, size_t dst_cap,
                                  uint8_t byte_val, uint32_t block_len,
                                  uint32_t last_block)
{
    const size_t total = BZS_BLOCK_HEADER_SZ + 1u;
    if (total > dst_cap) {
        return ERROR(dstSize_tooSmall);
    }
    const U32 hdr = last_block + (((U32)bt_rle) << 1) + ((U32)block_len << 3);
    MEM_writeLE24(dst, hdr);
    dst[BZS_BLOCK_HEADER_SZ] = byte_val;
    return total;
}

struct bzs_state* bzs_state_create(void)
{
    struct bzs_state* st = (struct bzs_state*)calloc(1u, sizeof(struct bzs_state));
    if (!st) {
        return NULL;
    }
    st->prev_entropy = &st->entropy[0];
    st->next_entropy = &st->entropy[1];
    st->bmi2         = ZSTD_cpuSupportsBmi2();
    st->strategy     = (ZSTD_strategy)BZS_DEFAULT_STRATEGY;
    return st;
}

void bzs_state_destroy(struct bzs_state* st)
{
    free(st);
}

size_t bzs_block_bound(uint32_t block_size)
{
    const uint32_t eff_block = (block_size <= BZS_MAX_BLOCK_SIZE) ? block_size : BZS_MAX_BLOCK_SIZE;
    return (size_t)eff_block + BZS_BLOCK_HEADER_SZ + BZS_FRAME_HEADER_MAX + BZS_CHECKSUM_SZ + 64u;
}

int bzs_begin_frame(struct bzs_state* st,
                    uint32_t window_log,
                    uint64_t pledged_src_size,
                    int strategy,
                    bool content_checksum)
{
    if (!st) {
        return -1;
    }
    st->has_error = false;
    st->error_msg = NULL;

    if (window_log < BZS_MIN_WINDOW_LOG || window_log > BZS_MAX_WINDOW_LOG) {
        bzs_set_error(st, "window_log out of RFC 8878 range [10..31]");
        return -1;
    }
    if (strategy < (int)ZSTD_fast || strategy > (int)ZSTD_btultra2) {
        strategy = BZS_DEFAULT_STRATEGY;
    }

    st->prev_entropy = &st->entropy[0];
    st->next_entropy = &st->entropy[1];
    bzs_reset_entropy(st->prev_entropy);
    bzs_reset_entropy(st->next_entropy);

    st->window_log        = window_log;
    st->pledged_src_size  = pledged_src_size;
    st->consumed_src_size = 0u;
    st->strategy          = (ZSTD_strategy)strategy;
    st->content_checksum  = content_checksum;
    if (content_checksum) {
        (void)XXH64_reset(&st->xxh_state, 0u);
    }
    st->frame_initialized = true;
    st->header_written    = false;
    st->is_first_block    = true;
    st->frame_ended       = false;
    return 0;
}

int bzs_begin_raw_blocks(struct bzs_state* st, uint32_t window_log, int strategy)
{
    if (bzs_begin_frame(st, window_log, BZS_CONTENT_SIZE_UNKNOWN, strategy, false) != 0) {
        return -1;
    }
    st->header_written = true;
    return 0;
}

size_t bzs_write_frame_header(struct bzs_state* st, uint8_t* dst, size_t dst_cap)
{
    if (!st || !st->frame_initialized) {
        if (st) {
            bzs_set_error(st, "frame not initialized (call bzs_begin_frame first)");
        }
        return 0u;
    }
    if (st->header_written) {
        return 0u;
    }

    const size_t pos = bzs_write_frame_header_standalone(
        st->window_log, st->pledged_src_size, st->content_checksum, dst, dst_cap);
    if (pos == 0u) {
        bzs_set_zstd_error(st, ERROR(dstSize_tooSmall));
        return 0u;
    }
    st->header_written = true;
    return pos;
}

static size_t bzs_compress_block_payload(struct bzs_state* st,
                                         uint8_t* dst, size_t dst_cap,
                                         size_t lit_size, size_t nb_seq,
                                         int long_offsets)
{
    uint8_t* const ostart = dst;
    uint8_t* const oend   = dst + dst_cap;
    uint8_t*       op     = ostart;

    void* const  wksp      = (void*)st->entropy_wksp;
    const size_t wksp_size = sizeof(st->entropy_wksp);

    /* 1. Compress literals (Huffman / RLE / Raw with persistent prev_entropy->huf) */
    {
        const int suspect_uncompressible =
            (nb_seq == 0u) || ((lit_size / nb_seq) >= BZS_SUSPECT_UNCOMPRESSIBLE_LIT_RATIO);
        const size_t lit_csize = ZSTD_compressLiterals(
            op, (size_t)(oend - op),
            st->lit_buf, lit_size,
            wksp, wksp_size,
            &st->prev_entropy->huf, &st->next_entropy->huf,
            st->strategy,
            /*disableLiteralCompression=*/0,
            suspect_uncompressible,
            st->bmi2);
        if (ERR_isError(lit_csize)) {
            return lit_csize;
        }
        op += lit_csize;
    }

    /* 2. Sequences count header */
    if ((size_t)(oend - op) < (nb_seq == 0u ? 1u : 4u)) {
        return ERROR(dstSize_tooSmall);
    }
    if (nb_seq < 128u) {
        *op++ = (uint8_t)nb_seq;
    } else if (nb_seq < LONGNBSEQ) {
        op[0] = (uint8_t)((nb_seq >> 8) + 0x80u);
        op[1] = (uint8_t)nb_seq;
        op += 2u;
    } else {
        op[0] = 0xFFu;
        MEM_writeLE16(op + 1, (U16)(nb_seq - LONGNBSEQ));
        op += 3u;
    }

    if (nb_seq == 0u) {
        /* Copy previous FSE tables as if repeated */
        memcpy(&st->next_entropy->fse, &st->prev_entropy->fse, sizeof(st->prev_entropy->fse));
        return (size_t)(op - ostart);
    }

    /* 3. Build FSE symbol encoding tables (LL, OF, ML) */
    uint8_t* const seq_head = op++;
    size_t last_count_size  = 0u;
    U32 ll_type, of_type, ml_type;

    /* 3a. Literal Length FSE table */
    {
        unsigned max_sym = MaxLL;
        const size_t most_freq = HIST_countFast_wksp(
            st->count_buf, &max_sym, st->ll_codes, nb_seq, wksp, wksp_size);
        st->next_entropy->fse.litlength_repeatMode = st->prev_entropy->fse.litlength_repeatMode;
        ll_type = (U32)ZSTD_selectEncodingType(
            &st->next_entropy->fse.litlength_repeatMode,
            st->count_buf, max_sym, most_freq, nb_seq,
            LLFSELog, st->prev_entropy->fse.litlengthCTable,
            LL_defaultNorm, LL_defaultNormLog,
            ZSTD_defaultAllowed, st->strategy);
        const size_t count_sz = ZSTD_buildCTable(
            op, (size_t)(oend - op),
            st->next_entropy->fse.litlengthCTable, LLFSELog, (SymbolEncodingType_e)ll_type,
            st->count_buf, max_sym, st->ll_codes, nb_seq,
            LL_defaultNorm, LL_defaultNormLog, MaxLL,
            st->prev_entropy->fse.litlengthCTable, sizeof(st->prev_entropy->fse.litlengthCTable),
            wksp, wksp_size);
        if (ERR_isError(count_sz)) {
            return count_sz;
        }
        if (ll_type == set_compressed) {
            last_count_size = count_sz;
        }
        op += count_sz;
    }

    /* 3b. Offset Code FSE table */
    {
        unsigned max_sym = MaxOff;
        const size_t most_freq = HIST_countFast_wksp(
            st->count_buf, &max_sym, st->of_codes, nb_seq, wksp, wksp_size);
        const ZSTD_DefaultPolicy_e default_policy =
            (max_sym <= DefaultMaxOff) ? ZSTD_defaultAllowed : ZSTD_defaultDisallowed;
        st->next_entropy->fse.offcode_repeatMode = st->prev_entropy->fse.offcode_repeatMode;
        of_type = (U32)ZSTD_selectEncodingType(
            &st->next_entropy->fse.offcode_repeatMode,
            st->count_buf, max_sym, most_freq, nb_seq,
            OffFSELog, st->prev_entropy->fse.offcodeCTable,
            OF_defaultNorm, OF_defaultNormLog,
            default_policy, st->strategy);
        const size_t count_sz = ZSTD_buildCTable(
            op, (size_t)(oend - op),
            st->next_entropy->fse.offcodeCTable, OffFSELog, (SymbolEncodingType_e)of_type,
            st->count_buf, max_sym, st->of_codes, nb_seq,
            OF_defaultNorm, OF_defaultNormLog, DefaultMaxOff,
            st->prev_entropy->fse.offcodeCTable, sizeof(st->prev_entropy->fse.offcodeCTable),
            wksp, wksp_size);
        if (ERR_isError(count_sz)) {
            return count_sz;
        }
        if (of_type == set_compressed) {
            last_count_size = count_sz;
        }
        op += count_sz;
    }

    /* 3c. Match Length FSE table */
    {
        unsigned max_sym = MaxML;
        const size_t most_freq = HIST_countFast_wksp(
            st->count_buf, &max_sym, st->ml_codes, nb_seq, wksp, wksp_size);
        st->next_entropy->fse.matchlength_repeatMode = st->prev_entropy->fse.matchlength_repeatMode;
        ml_type = (U32)ZSTD_selectEncodingType(
            &st->next_entropy->fse.matchlength_repeatMode,
            st->count_buf, max_sym, most_freq, nb_seq,
            MLFSELog, st->prev_entropy->fse.matchlengthCTable,
            ML_defaultNorm, ML_defaultNormLog,
            ZSTD_defaultAllowed, st->strategy);
        const size_t count_sz = ZSTD_buildCTable(
            op, (size_t)(oend - op),
            st->next_entropy->fse.matchlengthCTable, MLFSELog, (SymbolEncodingType_e)ml_type,
            st->count_buf, max_sym, st->ml_codes, nb_seq,
            ML_defaultNorm, ML_defaultNormLog, MaxML,
            st->prev_entropy->fse.matchlengthCTable, sizeof(st->prev_entropy->fse.matchlengthCTable),
            wksp, wksp_size);
        if (ERR_isError(count_sz)) {
            return count_sz;
        }
        if (ml_type == set_compressed) {
            last_count_size = count_sz;
        }
        op += count_sz;
    }

    *seq_head = (uint8_t)((ll_type << 6) | (of_type << 4) | (ml_type << 2));

    /* 4. Encode sequences FSE + extra-bits bitstream */
    {
        const size_t bitstream_sz = ZSTD_encodeSequences(
            op, (size_t)(oend - op),
            st->next_entropy->fse.matchlengthCTable, st->ml_codes,
            st->next_entropy->fse.offcodeCTable,     st->of_codes,
            st->next_entropy->fse.litlengthCTable,   st->ll_codes,
            st->seqs, nb_seq,
            long_offsets, st->bmi2);
        if (ERR_isError(bitstream_sz)) {
            return bitstream_sz;
        }
        op += bitstream_sz;

        /* Compatibility guard for zstd decoders <= v1.3.4 (FSE_readNCount >= 4 B) */
        if (last_count_size != 0u && (last_count_size + bitstream_sz) < 4u) {
            return 0u; /* Fall back to uncompressed block */
        }
    }

    return (size_t)(op - ostart);
}

size_t bzs_encode_block(struct bzs_state* st,
                        uint8_t* dst, size_t dst_cap,
                        const uint8_t* src_block, uint32_t block_len,
                        const struct bzs_sequence* seqs, size_t num_seqs,
                        uint32_t last_lit_len,
                        uint32_t min_match_len,
                        bool is_final,
                        bool validate)
{
    if (!st || !st->frame_initialized || st->frame_ended || st->has_error) {
        if (st && !st->has_error) {
            bzs_set_error(st, "invalid encoder state for bzs_encode_block");
        }
        return 0u;
    }

    const uint64_t window_size = (uint64_t)1u << st->window_log;
    const uint64_t max_block   = (window_size < BZS_MAX_BLOCK_SIZE) ? window_size : BZS_MAX_BLOCK_SIZE;
    if (block_len == 0u || (uint64_t)block_len > max_block) {
        bzs_set_error(st, "block_len exceeds RFC 8878 MIN(windowSize, 128 KiB) or is 0");
        return 0u;
    }
    if (!src_block) {
        bzs_set_error(st, "src_block is NULL");
        return 0u;
    }
    if (num_seqs > BZS_MAX_BLOCK_SEQS) {
        bzs_set_error(st, "num_seqs exceeds maximum sequences per block");
        return 0u;
    }
    if (min_match_len < BZS_MIN_MATCH_LEN) {
        min_match_len = BZS_MIN_MATCH_LEN;
    }

    /* Check pledged source size before writing output */
    const uint64_t next_consumed = st->consumed_src_size + (uint64_t)block_len;
    if (st->pledged_src_size != BZS_CONTENT_SIZE_UNKNOWN) {
        if (next_consumed > st->pledged_src_size) {
            bzs_set_zstd_error(st, ERROR(srcSize_wrong));
            return 0u;
        }
        if (is_final && next_consumed != st->pledged_src_size) {
            bzs_set_zstd_error(st, ERROR(srcSize_wrong));
            return 0u;
        }
    }

    size_t total_written = 0u;
    if (!st->header_written) {
        const size_t fh = bzs_write_frame_header(st, dst, dst_cap);
        if (fh == 0u) {
            return 0u;
        }
        dst           += fh;
        dst_cap       -= fh;
        total_written += fh;
    }

    const uint32_t last_block_flag = is_final ? 1u : 0u;

    /* Validate sequences (cumulative-frame offset bounds, match lengths, exact sum) */
    if (validate) {
        uint64_t local_pos = 0u;
        for (size_t i = 0u; i < num_seqs; ++i) {
            const uint32_t ll  = seqs[i].lit_len;
            const uint32_t ml  = seqs[i].match_len;
            const uint32_t off = seqs[i].offset;
            if (ml < min_match_len) {
                bzs_set_zstd_error(st, ERROR(externalSequences_invalid));
                return 0u;
            }
            local_pos += (uint64_t)ll;
            const uint64_t abs_pos   = st->consumed_src_size + local_pos;
            const uint64_t max_valid = (abs_pos < window_size) ? abs_pos : window_size;
            if (off == 0u || (uint64_t)off > max_valid) {
                bzs_set_zstd_error(st, ERROR(externalSequences_invalid));
                return 0u;
            }
            local_pos += (uint64_t)ml;
            if (local_pos > (uint64_t)block_len) {
                bzs_set_zstd_error(st, ERROR(externalSequences_invalid));
                return 0u;
            }
        }
        if (local_pos + (uint64_t)last_lit_len != (uint64_t)block_len) {
            bzs_set_zstd_error(st, ERROR(externalSequences_invalid));
            return 0u;
        }
    }

    const size_t trailer_sz = (is_final && st->content_checksum) ? (size_t)BZS_CHECKSUM_SZ : 0u;
    if (dst_cap < trailer_sz) {
        bzs_set_zstd_error(st, ERROR(dstSize_tooSmall));
        return 0u;
    }
    const size_t block_dst_cap = dst_cap - trailer_sz;

    /* Tiny blocks (< 7 bytes) are always emitted uncompressed (matches libzstd) */
    if (block_len < (MIN_CBLOCK_SIZE + BZS_BLOCK_HEADER_SZ + 2u)) {
        const size_t raw_sz = bzs_write_raw_block(dst, block_dst_cap, src_block, block_len, last_block_flag);
        if (ERR_isError(raw_sz)) {
            bzs_set_zstd_error(st, raw_sz);
            return 0u;
        }
        size_t block_written = raw_sz;
        if (st->content_checksum) {
            (void)XXH64_update(&st->xxh_state, src_block, block_len);
            if (is_final) {
                MEM_writeLE32(dst + block_written, (U32)XXH64_digest(&st->xxh_state));
                block_written += BZS_CHECKSUM_SZ;
            }
        }
        st->consumed_src_size = next_consumed;
        st->is_first_block    = false;
        if (is_final) {
            st->frame_ended = true;
        }
        return total_written + block_written;
    }

    /* Extract literals and build SeqDef + code arrays (offBase = offset + 3, no repcodes) */
    const uint8_t* ip   = src_block;
    uint8_t*       litp = st->lit_buf;
    int long_offsets    = 0;

    for (size_t i = 0u; i < num_seqs; ++i) {
        const uint32_t ll      = seqs[i].lit_len;
        const uint32_t ml      = seqs[i].match_len;
        const uint32_t ml_base = ml - MINMATCH;
        const U32      offbase = OFFSET_TO_OFFBASE(seqs[i].offset);
        const U32      of_code = ZSTD_highbit32(offbase);

        if (ll > 0u) {
            memcpy(litp, ip, ll);
            litp += ll;
        }
        ip += (size_t)ll + (size_t)ml;

        st->seqs[i].offBase   = offbase;
        st->seqs[i].litLength = (U16)ll;
        st->seqs[i].mlBase    = (U16)ml_base;

        st->ll_codes[i] = (ll > 0xFFFFu) ? (BYTE)MaxLL : (BYTE)ZSTD_LLcode(ll);
        st->ml_codes[i] = (ml_base > 0xFFFFu) ? (BYTE)MaxML : (BYTE)ZSTD_MLcode(ml_base);
        st->of_codes[i] = (BYTE)of_code;

        if (MEM_32bits() && of_code >= STREAM_ACCUMULATOR_MIN) {
            long_offsets = 1;
        }
    }
    if (last_lit_len > 0u) {
        memcpy(litp, ip, last_lit_len);
        litp += last_lit_len;
    }
    const size_t lit_size = (size_t)(litp - st->lit_buf);

    if (block_dst_cap < BZS_BLOCK_HEADER_SZ) {
        bzs_set_zstd_error(st, ERROR(dstSize_tooSmall));
        return 0u;
    }

    size_t c_payload = bzs_compress_block_payload(
        st,
        dst + BZS_BLOCK_HEADER_SZ, block_dst_cap - BZS_BLOCK_HEADER_SZ,
        lit_size, num_seqs, long_offsets);

    if (c_payload == ERROR(dstSize_tooSmall) && (size_t)block_len <= (block_dst_cap - BZS_BLOCK_HEADER_SZ)) {
        /* Expanding block ran out of space while raw fallback still fits */
        c_payload = 0u;
    } else if (ERR_isError(c_payload)) {
        bzs_set_zstd_error(st, c_payload);
        return 0u;
    } else {
        const size_t max_csize = (size_t)block_len - ZSTD_minGain((size_t)block_len, st->strategy);
        if (c_payload >= max_csize || c_payload >= BZS_MAX_BLOCK_SIZE) {
            c_payload = 0u;
        }
    }

    /* Check RLE block eligibility (never on first block for <= v1.4.3 CLI decoder compat) */
    size_t c_block_size = 0u;
    if (!st->is_first_block
        && (c_payload < BZS_RLE_MAX_COMPRESSED_SIZE || (lit_size <= 1u && num_seqs <= 1u))
        && bzs_is_rle_block(src_block, block_len))
    {
        c_block_size = bzs_write_rle_block(dst, block_dst_cap, src_block[0], block_len, last_block_flag);
        if (ERR_isError(c_block_size)) {
            bzs_set_zstd_error(st, c_block_size);
            return 0u;
        }
    } else if (c_payload == 0u) {
        c_block_size = bzs_write_raw_block(dst, block_dst_cap, src_block, block_len, last_block_flag);
        if (ERR_isError(c_block_size)) {
            bzs_set_zstd_error(st, c_block_size);
            return 0u;
        }
    } else {
        /* Confirm entropy tables for subsequent blocks */
        ZSTD_entropyCTables_t* const tmp = st->prev_entropy;
        st->prev_entropy                 = st->next_entropy;
        st->next_entropy                 = tmp;
        if (st->prev_entropy->fse.offcode_repeatMode == FSE_repeat_valid) {
            st->prev_entropy->fse.offcode_repeatMode = FSE_repeat_check;
        }

        const U32 hdr = last_block_flag + (((U32)bt_compressed) << 1) + ((U32)c_payload << 3);
        MEM_writeLE24(dst, hdr);
        c_block_size = BZS_BLOCK_HEADER_SZ + c_payload;
    }

    if (st->content_checksum) {
        (void)XXH64_update(&st->xxh_state, src_block, block_len);
        if (is_final) {
            MEM_writeLE32(dst + c_block_size, (U32)XXH64_digest(&st->xxh_state));
            c_block_size += BZS_CHECKSUM_SZ;
        }
    }

    st->consumed_src_size = next_consumed;
    st->is_first_block    = false;
    if (is_final) {
        st->frame_ended = true;
    }
    return total_written + c_block_size;
}

size_t bzs_finish_empty_block(struct bzs_state* st, uint8_t* dst, size_t dst_cap)
{
    if (!st || !st->frame_initialized || st->frame_ended || st->has_error) {
        if (st && !st->has_error) {
            bzs_set_error(st, "invalid encoder state for bzs_finish_empty_block");
        }
        return 0u;
    }
    if (st->pledged_src_size != BZS_CONTENT_SIZE_UNKNOWN &&
        st->consumed_src_size != st->pledged_src_size) {
        bzs_set_zstd_error(st, ERROR(srcSize_wrong));
        return 0u;
    }

    size_t written = 0u;
    if (!st->header_written) {
        const size_t fh = bzs_write_frame_header(st, dst, dst_cap);
        if (fh == 0u) {
            return 0u;
        }
        dst     += fh;
        dst_cap -= fh;
        written += fh;
    }

    const size_t trailer_sz = st->content_checksum ? (size_t)BZS_CHECKSUM_SZ : 0u;
    if (dst_cap < trailer_sz) {
        bzs_set_zstd_error(st, ERROR(dstSize_tooSmall));
        return 0u;
    }
    const size_t raw_sz = bzs_write_raw_block(dst, dst_cap - trailer_sz, NULL, 0u, /*last_block=*/1u);
    if (ERR_isError(raw_sz)) {
        bzs_set_zstd_error(st, raw_sz);
        return 0u;
    }
    if (trailer_sz > 0u) {
        MEM_writeLE32(dst + raw_sz, (U32)XXH64_digest(&st->xxh_state));
    }
    st->frame_ended = true;
    return written + raw_sz + trailer_sz;
}

size_t bzs_encode_empty_frame(struct bzs_state* st, uint8_t* dst, size_t dst_cap)
{
    if (!st || !st->frame_initialized || st->frame_ended || st->has_error) {
        if (st && !st->has_error) {
            bzs_set_error(st, "invalid encoder state for bzs_encode_empty_frame");
        }
        return 0u;
    }
    if (st->consumed_src_size != 0u) {
        bzs_set_error(st, "bzs_encode_empty_frame called on non-empty stream");
        return 0u;
    }
    return bzs_finish_empty_block(st, dst, dst_cap);
}

bool bzs_has_error(const struct bzs_state* st)
{
    return !st || st->has_error;
}

const char* bzs_error_message(const struct bzs_state* st)
{
    if (!st) {
        return "Zstd backend state allocation failed";
    }
    return st->error_msg ? st->error_msg : "";
}
