/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_ASM_X64_ABI_H
#define BULATLZ_ASM_X64_ABI_H

/*
 * Shared C11/C++17 <-> NASM x86-64 ABI definitions mirroring `lib/asm/x64_abi.inc`.
 * Grouped by the ASM kernel file that defines the corresponding entry points.
 * Symbol naming via `x86inc.asm`: `private_prefix = bulatlz_asm` + `cglobal <name>` + `_<isa>`.
 */

#include <stddef.h>
#include <stdint.h>

#include "../common/bits.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =============================================================================
 * lib/asm/avx2/opt-mf-pass1.asm & lib/asm/avx2/opt-mf-pass1-insert.asm
 *   Full Pass 1:
 *     N=5 (hbuf): bulatlz_asm_opt_mf_pass1_l5_w8_avx2, bulatlz_asm_opt_mf_pass1_l5_w16_avx2,
 *                 bulatlz_asm_opt_mf_pass1_l5_w32_avx2
 *     N=4 (D=2):  bulatlz_asm_opt_mf_pass1_l4_w8_avx2, bulatlz_asm_opt_mf_pass1_l4_w16_avx2,
 *                 bulatlz_asm_opt_mf_pass1_l4_w32_avx2
 *   Insert-only Pass 1 (prefix warmup; hbuf/cand/lut/cap/dictsize never read):
 *     N=5 (ring): bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2,
 *                 bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2,
 *                 bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2
 *     N=4 (D=2):  bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2,
 *                 bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2,
 *                 bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2
 * ============================================================================= */

#define BULATLZ_HASH5_K64               0xB97F4A7C15000000ULL
#define BULATLZ_HASH4_K32               0x9E3779B1u
#define BULATLZ_PASS1_PREFETCH_DIST     64u
#define BULATLZ_PASS1_W32_PREFETCH_DIST 32u
#define BULATLZ_CAND_STRIDE_BYTES       ((size_t)16384u) /* also used by opt-mf-pass2.asm */
#define BULATLZ_CAND_STRIDE_U32         (BULATLZ_CAND_STRIDE_BYTES / sizeof(uint32_t))

/*
 * Context struct shared between C and NASM (`lib/asm/x64_abi.inc`) for Pass 1 2D hash-table kernels.
 *
 * Buffer safety preconditions:
 *   1. `src` may be a real or virtual base pointer (arbitrary `uintptr_t`, including 0 or
 *      wraparound modulo 2^64) such that `[src + cur .. src + end + margin)` resolves to mapped
 *      memory, where exact readable bytes past `end` are:
 *        - `71` bytes (`BULATLZ_PASS1_PREFETCH_DIST + 7`) for `l5_w8` / `l5_w16`,
 *        - `39` bytes (`BULATLZ_PASS1_W32_PREFETCH_DIST + 7`) for `l5_w32`,
 *        - `6` bytes for `l4_w8` / `l4_w16` / `l4_w32`
 *        (and `7` bytes in the short loop of `insert_l5_*` when `end - cur < D`).
 *   2. `table` must be 64-byte aligned with `(1ULL << HB) * 8 * W` bytes (`W` in {8, 16, 32}).
 *   3. `hbuf` must have at least `(end - cur) + BULATLZ_PASS1_PREFETCH_DIST + 8` uint32_t entries
 *      for `N=5` (hbuf) kernels; `N=4` kernels keep lookahead offsets in GPRs and ignore `hbuf`.
 *   4. `cand` points to a buffer of at least `2 * BULATLZ_CAND_STRIDE_BYTES + 64` bytes:
 *      `cand_match[]` at byte offset 0, `cand_cur[]` at byte offset `BULATLZ_CAND_STRIDE_BYTES`.
 *      `cap` must satisfy `unroll * W <= cap < BULATLZ_CAND_STRIDE_U32` where `unroll` is:
 *        - `2` for `l5_w8` / `l5_w16`, `3` for `l4_w8` / `l4_w16`, and `1` for `l5_w32` / `l4_w32`.
 *   5. `lut` points to a 4096-byte table: `perm[256][8]` byte indices followed by
 *      `cnt_bytes[256]` uint64_t values (`4 * popcnt(mask)`).
 *   6. `shift` must be `(N == 4 ? 32 : 64) - HB - log2(W)`, where `log2(W)` is
 *      `3` (`W=8`), `4` (`W=16`), or `5` (`W=32`). Row offsets are stored in 8-byte (qword)
 *      units and scaled by `*8` in addressing, supporting tables up to 32 GiB
 *      (`HB <= 29` for `W=8`, `<= 28` for `W=16`, `<= 27` for `W=32`).
 *   7. `pos == 0` denotes an empty table slot (`cur >= 1` with zero-initialized `table`);
 *      row positions are monotonically non-increasing, and slots with `pos == 0` or
 *      `cur - pos >= dictsize` are rejected.
 *   8. `l5` kernels use unsigned 32-bit saturating window filtering across the full `uint32_t`
 *      range (up to 4 GiB). `l4` kernels use signed 32-bit `vpcmpgtd` and require
 *      `end <= 0x80000000u` (2 GiB) and `dictsize >= 1`; when `cur < dictsize < end`, they
 *      stop early at `ctx->cur = dictsize` so callers advance in a standard `while (cur < limit)` loop.
 *   9. Insert-only kernels (`bulatlz_asm_opt_mf_pass1_insert_*`) read only `src`, `table`,
 *      `cur`, `end`, and `shift` (`hbuf`, `cand`, `lut`, `cap`, and `dictsize` are never read
 *      and may be NULL/0), hash all positions `[cur .. end)` into `table` with bit-exact row
 *      layouts, update `ctx->cur = end` (when `cur < end`), set `ctx->ncand = 0`, and return 0.
 */
typedef struct bulatlz_pass1_ctx {
    const uint8_t* src;      /* +0:  input data buffer */
    uint8_t*       table;    /* +8:  2D hash table (64B/row for W=8, 128B/row for W=16, 256B/row for W=32) */
    uint32_t*      hbuf;     /* +16: scratch buffer for lookahead row qword offsets (unused by N=4 D=2) */
    uint32_t*      cand;     /* +24: SoA candidate buffer (match at +0, cur at +16384 B) */
    const uint8_t* lut;      /* +32: 4096B compress-permute + byte-count LUT */
    uint32_t       cur;      /* +40: in/out current position */
    uint32_t       end;      /* +44: exclusive end position */
    uint32_t       cap;      /* +48: candidate buffer capacity in entries */
    uint32_t       shift;    /* +52: hash right-shift = (N==4 ? 32 : 64) - HB - log2(W) (qword row offsets) */
    uint32_t       ncand;    /* +56: out: number of candidates written */
    uint32_t       dictsize; /* +60: dictionary window size (rejects pos == 0 and cur - pos >= dictsize) */
} bulatlz_pass1_ctx;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_pass1_ctx) == 64u, "bulatlz_pass1_ctx size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, src)      == 0u,  "bulatlz_pass1_ctx.src offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, table)    == 8u,  "bulatlz_pass1_ctx.table offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, hbuf)     == 16u, "bulatlz_pass1_ctx.hbuf offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, cand)     == 24u, "bulatlz_pass1_ctx.cand offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, lut)      == 32u, "bulatlz_pass1_ctx.lut offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, cur)      == 40u, "bulatlz_pass1_ctx.cur offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, end)      == 44u, "bulatlz_pass1_ctx.end offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, cap)      == 48u, "bulatlz_pass1_ctx.cap offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, shift)    == 52u, "bulatlz_pass1_ctx.shift offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, ncand)    == 56u, "bulatlz_pass1_ctx.ncand offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass1_ctx, dictsize) == 60u, "bulatlz_pass1_ctx.dictsize offset mismatch");

typedef size_t (*bulatlz_pass1_kernel_fn)(bulatlz_pass1_ctx* ctx);

size_t bulatlz_asm_opt_mf_pass1_l5_w8_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_l5_w16_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_l5_w32_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_l4_w8_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_l4_w16_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_l4_w32_avx2(bulatlz_pass1_ctx* ctx);

size_t bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2(bulatlz_pass1_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2(bulatlz_pass1_ctx* ctx);

/* =============================================================================
 * lib/asm/avx2/opt-mf-table-age.asm
 *   bulatlz_asm_opt_mf_age_w8_avx2   (64B/row:  updates +0..+31,  skips +32..+63)
 *   bulatlz_asm_opt_mf_age_w16_avx2  (128B/row: updates +0..+63,  skips +64..+127)
 *   bulatlz_asm_opt_mf_age_w32_avx2  (256B/row: updates +0..+127, skips +128..+255)
 *
 * Preconditions:
 *   - `table` must be 32-byte aligned (64-byte aligned in pipelines) with `rows * 8 * W` bytes.
 *   - Applies unsigned 32-bit saturating subtraction `pos = max_u(pos, delta) - delta` to every
 *     `pos[]` slot while leaving `data[]` halves untouched (`rows == 0` or `delta == 0` is a no-op).
 * ============================================================================= */

typedef void (*bulatlz_table_age_kernel_fn)(uint8_t* table, uint64_t rows, uint32_t delta);

void bulatlz_asm_opt_mf_age_w8_avx2(uint8_t* table, uint64_t rows, uint32_t delta);
void bulatlz_asm_opt_mf_age_w16_avx2(uint8_t* table, uint64_t rows, uint32_t delta);
void bulatlz_asm_opt_mf_age_w32_avx2(uint8_t* table, uint64_t rows, uint32_t delta);

/* =============================================================================
 * lib/asm/avx2/opt-mf-pass2.asm
 *   bulatlz_asm_opt_mf_pass2_m32_avx2, bulatlz_asm_opt_mf_pass2_m64_avx2
 * ============================================================================= */

#define BULATLZ_PASS2_PREFETCH_DIST 64u
#define BULATLZ_OUT_STRIDE_BYTES    ((size_t)65600u) /* 16400 u32; +64 B avoids 4K/64K set aliasing */
#define BULATLZ_OUT_STRIDE_U32      (BULATLZ_OUT_STRIDE_BYTES / sizeof(uint32_t))

/*
 * Context struct shared between C and NASM (`lib/asm/x64_abi.inc`) for Pass 2 SoA kernels.
 *
 * Buffer safety preconditions required by `bulatlz_asm_opt_mf_pass2_m{32,64}_avx2`:
 *   1. `src` may be a real or virtual base pointer (arbitrary `uintptr_t`, including 0 or
 *      wraparound modulo 2^64) such that `[src + matchpos .. src + end)` resolves to mapped
 *      memory. Zero bytes of overrun padding past `end` are read provided every candidate
 *      satisfies `curpos <= end - M` (`M` in {32, 64}) and `matchpos < curpos`.
 *   2. `cand` points to SoA candidate buffer (`cand_match[]` at +0, `cand_cur[]` at +16384 B).
 *      `cand_cur[-1]` MUST hold `UINT32_MAX` sentinel; `cand_match` must have at least
 *      `BULATLZ_PASS2_PREFETCH_DIST` valid readable offsets past `ncand` with `offset <= end - M`
 *      for in-bounds lookahead prefetch.
 *   3. `out` points to SoA output buffer of at least `3 * BULATLZ_OUT_STRIDE_BYTES` bytes
 *      (`out_cur` at +0, `out_match` at +BULATLZ_OUT_STRIDE_BYTES, `out_len` at
 *      +2 * BULATLZ_OUT_STRIDE_BYTES), with `ncand + 1` writable slots before the end of
 *      each plane.
 *   4. `min_match_len >= 1` and `max_match_len >= M`.
 */
typedef struct bulatlz_pass2_ctx {
    const uint8_t*  src;           /* +0:  input data buffer */
    const uint32_t* cand;          /* +8:  SoA candidate buffer (match at +0, cur at +16384 B) */
    uint32_t*       out;           /* +16: SoA match output (cur +0, match +OUT_STRIDE, len +2*OUT_STRIDE) */
    uint32_t        ncand;         /* +24: number of candidates in batch */
    uint32_t        end;           /* +28: logical end of src */
    uint32_t        max_match_len; /* +32: maximum match length (>= M) */
    uint32_t        min_match_len; /* +36: minimum match length (>= 1) */
    uint32_t        nout;          /* +40: out: number of Pareto-optimal matches emitted */
    uint32_t        _pad;          /* +44: explicit alignment padding */
} bulatlz_pass2_ctx;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_pass2_ctx) == 48u, "bulatlz_pass2_ctx size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, src)           == 0u,  "bulatlz_pass2_ctx.src offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, cand)          == 8u,  "bulatlz_pass2_ctx.cand offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, out)           == 16u, "bulatlz_pass2_ctx.out offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, ncand)         == 24u, "bulatlz_pass2_ctx.ncand offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, end)           == 28u, "bulatlz_pass2_ctx.end offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, max_match_len) == 32u, "bulatlz_pass2_ctx.max_match_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, min_match_len) == 36u, "bulatlz_pass2_ctx.min_match_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, nout)          == 40u, "bulatlz_pass2_ctx.nout offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_pass2_ctx, _pad)          == 44u, "bulatlz_pass2_ctx._pad offset mismatch");

typedef size_t (*bulatlz_pass2_kernel_fn)(bulatlz_pass2_ctx* ctx);

size_t bulatlz_asm_opt_mf_pass2_m32_avx2(bulatlz_pass2_ctx* ctx);
size_t bulatlz_asm_opt_mf_pass2_m64_avx2(bulatlz_pass2_ctx* ctx);

/* =============================================================================
 * Shared Pass 3 inline 3..4-byte short-match hash table (`ht3`)
 *   Used by both `opt-parser-deflate.asm` (`s3_k2..k5`) and
 *   `opt-parser-zstd.asm` (`s3_k2..k5`).
 * ============================================================================= */

#define BULATLZ_HASH3_K32               0x35A7BD00u /* (506832829u << 8): ZSTD_hash3 multiplier (byte 3 drops out mod 2^32) */
#define BULATLZ_HT3_MIN_BITS            1u          /* 2 slots (16 B) */
#define BULATLZ_HT3_MAX_BITS            24u         /* 16,777,216 slots (128 MiB; exact 3-byte bijection) */
#define BULATLZ_ZSTD_HT3_DEFAULT_BITS   14u         /* 16,384 slots (128 KiB) */
#define BULATLZ_DEFLATE_HT3_DEFAULT_BITS 13u        /* 8,192 slots (64 KiB) */
#define BULATLZ_HT3_SHORT_MAX_LEN       4u
#define BULATLZ_HT3_SHORT_LEN_SHIFT     29u         /* bits 29..31 of short_dist[] hold short_len in [0..4] */
#define BULATLZ_HT3_SHORT_DIST_MASK     0x1FFFFFFFu /* bits 0..28 of short_dist[] hold dist in [1..512 MiB - 1] */
#define BULATLZ_HT3_SHORT_MAX_DIST      0x1FFFFFFFu /* inclusive cap for short-match distance (512 MiB - 1) */
#define BULATLZ_HT3_S3_PREFETCH_DIST    2u          /* +2 lookahead prefetch in 2x-unrolled s3 ASM loop */
#define BULATLZ_HT3_S3_ASM_MARGIN       5u          /* dword [src + pos + 2] reads up to pos + 5 (< pos_end + 5) */
#define BULATLZ_HT3_WARMUP_MULT         8u          /* prefix warmup depth cap on reset: 8 * (1 << ht3_bits) */

/* 8-byte Pass 3 3-byte short-match hash table slot. */
typedef struct bulatlz_ht3_entry {
    uint32_t pos_p1; /* +0: match_pos + 1 (0 = empty) */
    uint32_t data4;  /* +4: raw little-endian 4 bytes at src[match_pos .. match_pos + 3] */
} bulatlz_ht3_entry;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_ht3_entry) == 8u, "bulatlz_ht3_entry size mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_ht3_entry, pos_p1) == 0u, "bulatlz_ht3_entry.pos_p1 offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_ht3_entry, data4)  == 4u, "bulatlz_ht3_entry.data4 offset mismatch");

static inline uint32_t bulatlz_ht3_entries(uint32_t ht3_bits) {
    return 1u << ht3_bits;
}

static inline uint64_t bulatlz_ht3_bytes(uint32_t ht3_bits) {
    return (uint64_t)sizeof(bulatlz_ht3_entry) << ht3_bits;
}

static inline uint32_t bulatlz_ht3_shift(uint32_t ht3_bits) {
    return 32u - ht3_bits;
}

/* =============================================================================
 * lib/asm/avx2/opt-parser-deflate.asm
 *   Pure Pass 2 consumer kernels:
 *     bulatlz_asm_opt_parser_deflate_k2_avx2
 *     bulatlz_asm_opt_parser_deflate_k3_avx2
 *     bulatlz_asm_opt_parser_deflate_k4_avx2
 *     bulatlz_asm_opt_parser_deflate_k5_avx2
 *   Inline 3..4-byte short-match + Pass 2 consumer kernels:
 *     bulatlz_asm_opt_parser_deflate_s3_k2_avx2
 *     bulatlz_asm_opt_parser_deflate_s3_k3_avx2
 *     bulatlz_asm_opt_parser_deflate_s3_k4_avx2
 *     bulatlz_asm_opt_parser_deflate_s3_k5_avx2
 * ============================================================================= */

#define BULATLZ_OPT_PARSER_MAX_LEN            32u
#define BULATLZ_OPT_PARSER_LEN_BITS           5u
#define BULATLZ_OPT_PARSER_SENTINEL_PAD       8u          /* covers K + 1 for K <= 7 */
#define BULATLZ_OPT_PARSER_RENORM_CHUNK       4096u       /* even; prevents uint32 overflow */
#define BULATLZ_OPT_PARSER_INVALID_LEN_PACKED 0x08000000u /* penalty for len < min_match_len */
#define BULATLZ_OPT_PARSER_INF32              0xFFFFFFFFu
#define BULATLZ_OPT_PARSER_INV_M_LEAD         8u          /* inv_m[-8..-1] leading 0xFFFF rows */
#define BULATLZ_OPT_PARSER_INV_M_ROWS         (BULATLZ_OPT_PARSER_INV_M_LEAD + BULATLZ_OPT_PARSER_MAX_LEN + 1u)
#define BULATLZ_OPT_PARSER_INV_M_U16          (BULATLZ_OPT_PARSER_INV_M_ROWS * 16u) /* 41 rows = 656 uint16_t (1312 B) */

/*
 * Maps linear lookahead offset / (len - 1) in [0..31] to Modulo-2 interleaved
 * index in [0..31] used by bulatlz_opt_parser_prices::len_packed and bulatlz_opt_parser_ctx::dp:
 *   [0..7]   = e0 = offsets [0, 2, 4, 6  | 16, 18, 20, 22]
 *   [8..15]  = o0 = offsets [1, 3, 5, 7  | 17, 19, 21, 23]
 *   [16..23] = e1 = offsets [8, 10, 12, 14 | 24, 26, 28, 30]
 *   [24..31] = o1 = offsets [9, 11, 13, 15 | 25, 27, 29, 31]
 */
static inline uint32_t bulatlz_opt_parser_dp_slot(uint32_t offset) {
    return ((offset & 1u) << 3)
         | ((offset & 8u) << 1)
         | ((offset & 16u) >> 2)
         | ((offset & 6u) >> 1);
}

/*
 * Populates an inverted 16-bit length-mask table `inv_m[-8 .. max_len]` matching
 * the Modulo-2 interleaved `d16_0`/`d16_1` layout used by Pass 3 AVX2 kernels:
 *   - `inv_m[0 .. 8*16 - 1]` stores rows `-8 .. -1` (all `0xFFFF`).
 *   - For length `L` in `[0 .. max_len]`, row `L + 8` stores 16 uint16_t lanes:
 *       lanes `0..7`  = lengths `base_len + 0 .. base_len + 7`
 *       lanes `8..15` = lengths `base_len + 16 .. base_len + 23`
 *     with `0x0000` where `len <= L` and `0xFFFF` where `len > L`.
 *   - Reading row `L` (`L * 32` bytes from `inv_m`) yields the exact mask for `d16_1`
 *     (`base_len + 8 .. base_len + 15 | base_len + 24 .. base_len + 31`).
 */
static inline void bulatlz_fill_opt_parser_inv_m(uint16_t* inv_m, uint32_t max_len, uint32_t base_len) {
    uint32_t i;
    uint32_t L;
    for (i = 0u; i < BULATLZ_OPT_PARSER_INV_M_LEAD * 16u; ++i) {
        inv_m[i] = 0xFFFFu;
    }
    for (L = 0u; L <= max_len; ++L) {
        uint16_t* const row = inv_m + (size_t)(L + BULATLZ_OPT_PARSER_INV_M_LEAD) * 16u;
        uint32_t        j;
        for (j = 0u; j < 8u; ++j) {
            row[j]      = (base_len + j <= L) ? 0x0000u : 0xFFFFu;
            row[j + 8u] = (base_len + 16u + j <= L) ? 0x0000u : 0xFFFFu;
        }
    }
}

/*
 * Precomputed fixed price tables for `bulatlz_asm_opt_parser_deflate_{,s3_}k{2,3,4,5}_avx2`.
 *
 * Invariants:
 *   - `dist_prices[0..63]` holds 16-bit unsigned distance slot prices in [0..32767]
 *     (non-negative signed int16_t so `vpmaddwd` with 32 shifts valid prices by << 5
 *     and maps INF16 = 0xFFFF to -32 -> masked to 0x1FFFFFE0).
 *   - `lit_prices[0..255]` holds `lit_price(b) << 5` (low 5 bits = 0 for len = 1).
 *   - `len_packed[0..31]` holds `(len_price(len) << 5) | (len - 1)` in Modulo-2 layout
 *     (`len_packed[bulatlz_opt_parser_dp_slot(len - 1)]`). Disabled lengths (`len < min_match_len`,
 *     including `len == 2`) store `BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | (len - 1)`.
 *   - `inv_m[0..655]` holds inverted length-mask rows `-8..32` initialized via
 *     `bulatlz_init_opt_parser_deflate_inv_m()`.
 */
typedef struct bulatlz_opt_parser_prices {
    BULATLZ_ALIGNAS(32) uint16_t dist_prices[64];                  /* +0:    distance slot prices [0..63] (128 B) */
    uint32_t                     lit_prices[256];                  /* +128:  packed literal prices `price << 5` (1024 B) */
    uint32_t                     len_packed[32];                   /* +1152: Modulo-2 `(len_price << 5) | (len - 1)` (128 B) */
    uint16_t                     inv_m[BULATLZ_OPT_PARSER_INV_M_U16]; /* +1280: inv_m[-8..32], row 0 at +1536 (1312 B) */
} bulatlz_opt_parser_prices;

static inline void bulatlz_init_opt_parser_deflate_inv_m(bulatlz_opt_parser_prices* prices) {
    bulatlz_fill_opt_parser_inv_m(prices->inv_m, BULATLZ_OPT_PARSER_MAX_LEN, 1u);
}

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_opt_parser_prices) == 2592u, "bulatlz_opt_parser_prices size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_prices, dist_prices) == 0u,    "bulatlz_opt_parser_prices.dist_prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_prices, lit_prices)  == 128u,  "bulatlz_opt_parser_prices.lit_prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_prices, len_packed)  == 1152u, "bulatlz_opt_parser_prices.len_packed offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_prices, inv_m)       == 1280u, "bulatlz_opt_parser_prices.inv_m offset mismatch");

/*
 * Streaming context struct shared between C and NASM (`lib/asm/x64_abi.inc`) for
 * forward-only AVX2 DEFLATE optimal parser kernels (`bulatlz_asm_opt_parser_deflate_{,s3_}k{2,3,4,5}_avx2`).
 *
 * Buffer safety & invariant preconditions:
 *   1. `src` may be a real or virtual base pointer (arbitrary `uintptr_t`, including 0 or
 *      wraparound modulo 2^64) such that `[src + pos_start .. src + pos_end)` resolves to readable
 *      memory.
 *   2. `matches` points to a 3-plane SoA buffer strided by `BULATLZ_OUT_STRIDE_BYTES` (65600 B):
 *      `cur` at `+0`, `pos` at `+BULATLZ_OUT_STRIDE_BYTES`, `len` at `+2 * BULATLZ_OUT_STRIDE_BYTES`,
 *      sorted by non-decreasing `cur` (up to `BULATLZ_OUT_STRIDE_U32 - (K + 1)` valid matches).
 *      At entry, `match_idx` MUST point to the first entry with `cur[match_idx] >= pos_start`
 *      (or the sentinel region when no matches exist).
 *   3. Every match `j` with `pos_start <= cur[j] < pos_end` (and any readable future
 *      match within `K` lookahead slots) MUST satisfy `pos[j] < cur[j]`
 *      (so `dist = cur[j] - pos[j] >= 1`). Match lengths > 32 are clamped to 32.
 *   4. Sentinel padding: past the last valid match in the batch, callers MUST append at least
 *      `K + 1` sentinel entries (recommended `BULATLZ_OPT_PARSER_SENTINEL_PAD = 8`) with:
 *        `cur = UINT32_MAX`, `pos = UINT32_MAX - 1`, `len = 0`.
 *   5. `pos_end <= UINT32_MAX - 1` so `pos + 1 < UINT32_MAX` never collides with sentinels and
 *      `ht3` entries `pos + 1` never overflow to 0.
 *   6. `dp[32]` holds the 32-position sliding DP window in Modulo-2 interleaved layout,
 *      where each element stores `(rel_cost << 5) | (best_len - 1)`.
 *      Initialize a fresh block/stream with `dp[0] = 0`, `dp[1..31] = BULATLZ_OPT_PARSER_INF32`,
 *      `cost_base = 0`.
 *   7. On exit, `match_idx` points to the first entry with `cur >= pos_end`, `dp[32]`
 *      is renormalized by `min(dp) & ~31u`, `cost_base` accumulates the subtracted base cost,
 *      and the return value is `cost_base + (dp[0] >> 5)`.
 *   8. When `pos_start < pos_end`, `best_len` must point to a writable buffer of at least
 *      `pos_end - pos_start` bytes; each `best_len[pos - pos_start]` receives the low byte of
 *      `dp[pos]` whose low 5 bits (`val & 31`) hold `best_len_into[pos] - 1`. Empty calls
 *      (`pos_start >= pos_end`) do not dereference `best_len`.
 *   9. Additional preconditions for `s3` kernels (`bulatlz_asm_opt_parser_deflate_s3_k{2,3,4,5}_avx2`;
 *      ignored by pure `k{2,3,4,5}` kernels) when `pos_start < pos_end`:
 *        - `[src + pos_start .. src + pos_end + BULATLZ_HT3_S3_ASM_MARGIN)` (`pos_end + 5`)
 *          MUST resolve to readable memory (dword loads at `src + pos` and prefetch lookahead
 *          `src + pos + 2`; zero overrun past `logical_end` when `pos_end <= logical_end - 5`).
 *        - `ht3_shift` MUST equal `32 - ht3_bits` in `[8 .. 31]` (`ht3_bits` in `[1 .. 24]`).
 *        - `ht3` must point to a writable array of `1u << (32 - ht3_shift)` `bulatlz_ht3_entry`
 *          slots storing `{pos_p1, data4}` (`pos_p1 == 0` = empty); every non-zero entry with
 *          `1 <= cur_pos - match_pos <= short_max_dist` MUST satisfy `match_pos < cur_pos` and
 *          store the genuine 4-byte sequence `src[match_pos .. match_pos + 3]` in `data4`
 *          (the ASM kernel never reads `src[match_pos]`).
 *        - `short_max_dist` specifies the inclusive maximum short-match distance
 *          (`0 .. BULATLZ_HT3_SHORT_MAX_DIST`, i.e., `<= 0x1FFFFFFF` = 512 MiB - 1).
 *        - `short_dist` must point to a writable buffer of at least `pos_end - pos_start` `uint32_t`
 *          entries; each `short_dist[pos - pos_start]` receives `0` on miss/out-of-dict or
 *          `((short_len << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist)` with `short_len` in `[0 .. 4]`
 *          and `dist` in `[1 .. short_max_dist]`. Empty calls (`pos_start >= pos_end`) do not
 *          dereference `ht3` or `short_dist`.
 */
typedef struct bulatlz_opt_parser_ctx {
    const uint8_t*                   src;            /* +0:   input byte buffer */
    const uint32_t*                  matches;        /* +8:   SoA matches (cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE) */
    const bulatlz_opt_parser_prices* prices;         /* +16:  fixed price tables + inv_m (32-byte aligned) */
    uint64_t                         cost_base;      /* +24:  in/out accumulated renormalized base cost */
    uint32_t                         pos_start;      /* +32:  inclusive start position */
    uint32_t                         pos_end;        /* +36:  exclusive end position */
    uint32_t                         match_idx;      /* +40:  in/out index into SoA matches planes */
    uint32_t                         short_max_dist; /* +44:  s3 only: max allowed short-match distance (0 .. 0x1FFFFFFF) */
    uint32_t                         dp[32];         /* +48:  in/out Modulo-2 interleaved DP window (128 B) */
    uint8_t*                         best_len;       /* +176: out: best_len_raw[pos_end - pos_start] */
    bulatlz_ht3_entry*               ht3;            /* +184: s3 only: (1 << (32 - ht3_shift))-entry 8B table {pos_p1, data4} */
    uint32_t*                        short_dist;     /* +192: s3 only: out packed (short_len << 29) | dist (0 = invalid) */
    uint32_t                         ht3_shift;      /* +200: s3 only: 32 - ht3_bits in [8 .. 31] */
    uint32_t                         _pad;           /* +204: explicit alignment padding */
} bulatlz_opt_parser_ctx;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_opt_parser_ctx) == 208u, "bulatlz_opt_parser_ctx size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, src)            == 0u,   "bulatlz_opt_parser_ctx.src offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, matches)        == 8u,   "bulatlz_opt_parser_ctx.matches offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, prices)         == 16u,  "bulatlz_opt_parser_ctx.prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, cost_base)      == 24u,  "bulatlz_opt_parser_ctx.cost_base offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, pos_start)      == 32u,  "bulatlz_opt_parser_ctx.pos_start offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, pos_end)        == 36u,  "bulatlz_opt_parser_ctx.pos_end offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, match_idx)      == 40u,  "bulatlz_opt_parser_ctx.match_idx offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, short_max_dist) == 44u,  "bulatlz_opt_parser_ctx.short_max_dist offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, dp)             == 48u,  "bulatlz_opt_parser_ctx.dp offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, best_len)       == 176u, "bulatlz_opt_parser_ctx.best_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, ht3)            == 184u, "bulatlz_opt_parser_ctx.ht3 offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, short_dist)     == 192u, "bulatlz_opt_parser_ctx.short_dist offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, ht3_shift)      == 200u, "bulatlz_opt_parser_ctx.ht3_shift offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_ctx, _pad)           == 204u, "bulatlz_opt_parser_ctx._pad offset mismatch");

typedef uint64_t (*bulatlz_opt_parser_deflate_kernel_fn)(bulatlz_opt_parser_ctx* ctx);

uint64_t bulatlz_asm_opt_parser_deflate_k2_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_k3_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_k4_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_k5_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_s3_k2_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_s3_k3_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_s3_k4_avx2(bulatlz_opt_parser_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_deflate_s3_k5_avx2(bulatlz_opt_parser_ctx* ctx);

/* =============================================================================
 * lib/asm/avx2/opt-parser-zstd.asm
 *   Pure Pass 2 consumer kernels:
 *     bulatlz_asm_opt_parser_zstd_k2_avx2
 *     bulatlz_asm_opt_parser_zstd_k3_avx2
 *     bulatlz_asm_opt_parser_zstd_k4_avx2
 *     bulatlz_asm_opt_parser_zstd_k5_avx2
 *   Inline 3..4-byte short-match + Pass 2 consumer kernels:
 *     bulatlz_asm_opt_parser_zstd_s3_k2_avx2
 *     bulatlz_asm_opt_parser_zstd_s3_k3_avx2
 *     bulatlz_asm_opt_parser_zstd_s3_k4_avx2
 *     bulatlz_asm_opt_parser_zstd_s3_k5_avx2
 * ============================================================================= */

#define BULATLZ_ZSTD_NUM_ML_CODES         53u          /* RFC 8878 match-length symbol alphabet (0..52) */
#define BULATLZ_OPT_ZSTD_MIN_LEN          3u
#define BULATLZ_OPT_ZSTD_MAX_LEN          34u          /* Covers all 32 direct Zstd ML_Code 0..31 */
#define BULATLZ_OPT_ZSTD_MAX_LL           128u         /* Clamped litlen table upper bound */
#define BULATLZ_OPT_ZSTD_STRETCH_POS      4096u        /* L1D-resident Zstd DP/traceback stretch window */
#define BULATLZ_OPT_ZSTD_STRETCH_FLAG_CAP (BULATLZ_OPT_ZSTD_STRETCH_POS + BULATLZ_OPT_ZSTD_MAX_LEN + 1u)
#define BULATLZ_OPT_ZSTD_LONG_MATCH_CAP   128u         /* floor(4096 / 35) + 1 = 118 <= 128 disjoint long matches/stretch */
#define BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP  64u          /* Trailing ht3 positions warmed up on a long-match jump */
#define BULATLZ_OPT_ZSTD_INF_STATE        0x40000000u  /* Unreachable scalar/delayed state (<< 5) */
#define BULATLZ_BEST_DP_GUARD_PREFIX      32u          /* Readable guard bytes before best_flags[0] for 32B AVX2 traceback */
#define BULATLZ_OPT_ZSTD_FLAG_LEN_MASK    ((uint8_t)0x1Fu) /* bits 0..4: (best_match_len - 3) in [0..31] */
#define BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L ((uint8_t)0x20u) /* bit 5: match starting at pos came from dp_L */
#define BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M  ((uint8_t)0x80u) /* bit 7: literal pos -> pos+1 came from dp_M (sign bit for vpmovmskb) */
#define BULATLZ_OPT_ZSTD_INV_M_ROWS       (BULATLZ_OPT_PARSER_INV_M_LEAD + BULATLZ_OPT_ZSTD_MAX_LEN + 1u)
#define BULATLZ_OPT_ZSTD_INV_M_U16        (BULATLZ_OPT_ZSTD_INV_M_ROWS * 16u) /* 43 rows = 688 uint16_t (1376 B) */

/*
 * Side-band record of a greedily accepted long match (len > 34) within a Zstd stretch.
 * Entries in `long_matches[]` have strictly increasing `end_rel` values; the final entry
 * may exceed BULATLZ_OPT_ZSTD_STRETCH_POS (up to block_len) when a jump crosses the stretch end.
 */
typedef struct bulatlz_opt_zstd_long_match {
    uint32_t end_rel; /* +0: (p + len) - stretch_start */
    uint32_t len;     /* +4: actual match length (> 34, <= block_len) */
    uint32_t dist;    /* +8: match distance (p - match_pos >= 1) */
} bulatlz_opt_zstd_long_match;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_opt_zstd_long_match) == 12u, "bulatlz_opt_zstd_long_match size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_zstd_long_match, end_rel) == 0u, "bulatlz_opt_zstd_long_match.end_rel offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_zstd_long_match, len)     == 4u, "bulatlz_opt_zstd_long_match.len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_zstd_long_match, dist)    == 8u, "bulatlz_opt_zstd_long_match.dist offset mismatch");

/*
 * Precomputed fixed 4-alphabet RFC 8878 price tables for `bulatlz_asm_opt_parser_zstd_{,s3_}k{2,3,4,5}_avx2`.
 *
 * Invariants:
 *   - `of_prices_lz[0..63]` holds 16-bit unsigned offset prices in [0..32767] indexed by
 *     `lz = bulatlz_clz64((uint64_t)dist + 3u)` in [31..61] (plus index 62 read and masked out
 *     by `s3` kernels when a short-match lookup misses):
 *       `of_prices_lz[63 - c] = of_price(c)` for `c` in `2..31` (indices `32..61`),
 *       `of_prices_lz[31]     = of_price(31)` (clamps `dist >= 0xFFFFFFFDu` to code 31).
 *   - `lit_prices[0..255]` holds `lit_price(b) << 5` (low 5 bits = 0).
 *   - `ml_packed[0..31]` holds `(ml_price(len) << 5) | (len - 3)` for `len` in `3..34` in
 *     Modulo-2 layout (`ml_packed[bulatlz_opt_parser_dp_slot(len - 3)]`). Disabled lengths
 *     (`len < min_match_len` or `len > max_match_len`) store `BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | (len - 3)`.
 *   - `ll_prices[0..128]` holds `ll_price(k) << 5` (low 5 bits = 0) for `k` in `0..128`.
 *   - `diff_ll[0..128]` holds signed `(int32_t)ll_prices[k + 1] - (int32_t)ll_prices[k]`
 *     for `k` in `0..127`, and `diff_ll[128] = 0` (low 5 bits = 0; negative values allowed).
 *   - `inv_m[0..687]` holds inverted length-mask rows `-8..34` initialized via
 *     `bulatlz_init_opt_parser_zstd_inv_m()`.
 *   - `ml_code_prices[0..52]` holds full Q8 match-length code prices (`sym_price + extra_bits * 256`,
 *     unshifted) for RFC 8878 ML codes 0..52; `[53..63]` are zero-padded.
 */
typedef struct bulatlz_opt_parser_zstd_prices {
    BULATLZ_ALIGNAS(32) uint16_t of_prices_lz[64];                  /* +0:    reversed offset prices indexed by lzcnt64(dist + 3) (128 B) */
    uint32_t                     lit_prices[256];                   /* +128:  packed literal prices `lit_price << 5` (1024 B) */
    uint32_t                     ml_packed[32];                     /* +1152: Modulo-2 `(ml_price(len) << 5) | (len - 3)` for len 3..34 (128 B) */
    uint32_t                     ll_prices[129];                    /* +1280: packed `ll_price(k) << 5` for k = 0..128 (516 B) */
    int32_t                      diff_ll[129];                      /* +1796: signed `(ll_prices[k+1] - ll_prices[k])`, [128] = 0 (516 B) */
    uint32_t                     _pad[6];                           /* +2312: pad to 32-byte alignment multiple (24 B) */
    uint16_t                     inv_m[BULATLZ_OPT_ZSTD_INV_M_U16]; /* +2336: inv_m[-8..34], row 0 at +2592 (1376 B) */
    uint16_t                     ml_code_prices[64];                /* +3712: RFC 8878 ML code [0..52] Q8 price, unshifted (128 B) */
} bulatlz_opt_parser_zstd_prices;

static inline void bulatlz_init_opt_parser_zstd_inv_m(bulatlz_opt_parser_zstd_prices* prices) {
    bulatlz_fill_opt_parser_inv_m(prices->inv_m, BULATLZ_OPT_ZSTD_MAX_LEN, BULATLZ_OPT_ZSTD_MIN_LEN);
}

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_opt_parser_zstd_prices) == 3840u, "bulatlz_opt_parser_zstd_prices size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, of_prices_lz)   == 0u,    "bulatlz_opt_parser_zstd_prices.of_prices_lz offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, lit_prices)     == 128u,  "bulatlz_opt_parser_zstd_prices.lit_prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, ml_packed)      == 1152u, "bulatlz_opt_parser_zstd_prices.ml_packed offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, ll_prices)      == 1280u, "bulatlz_opt_parser_zstd_prices.ll_prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, diff_ll)        == 1796u, "bulatlz_opt_parser_zstd_prices.diff_ll offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, _pad)           == 2312u, "bulatlz_opt_parser_zstd_prices._pad offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, inv_m)          == 2336u, "bulatlz_opt_parser_zstd_prices.inv_m offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_prices, ml_code_prices) == 3712u, "bulatlz_opt_parser_zstd_prices.ml_code_prices offset mismatch");

/*
 * Streaming context struct shared between C and NASM (`lib/asm/x64_abi.inc`) for
 * 2-state AVX2 Zstd optimal parser kernels (`bulatlz_asm_opt_parser_zstd_{,s3_}k{2,3,4,5}_avx2`).
 *
 * Buffer safety & invariant preconditions:
 *   1. `src` may be a real or virtual base pointer (arbitrary `uintptr_t`, including 0 or
 *      wraparound modulo 2^64) such that `[src + pos_start .. src + pos_end)` resolves to readable
 *      memory, and `prices` must be non-NULL (even for empty calls `pos_start >= pos_end`, since
 *      `.empty` reads `ll_prices[litlen]`).
 *   2. `matches` points to a 3-plane SoA buffer strided by `BULATLZ_OUT_STRIDE_BYTES` (65600 B):
 *      `cur` at `+0`, `pos` at `+BULATLZ_OUT_STRIDE_BYTES`, `len` at `+2 * BULATLZ_OUT_STRIDE_BYTES`,
 *      sorted by non-decreasing `cur` (up to `BULATLZ_OUT_STRIDE_U32 - (K + 1)` valid matches),
 *      with `cur[match_idx] >= pos_start` at entry and at least `K + 1` sentinel entries
 *      (`BULATLZ_OPT_PARSER_SENTINEL_PAD = 8`) past the last valid match:
 *        `cur = UINT32_MAX`, `pos = UINT32_MAX - 1`, `len = 0`.
 *      `match_idx` is always a local index in `[0 .. BULATLZ_OUT_STRIDE_U32 - 1]` (fits in
 *      `uint16_t`), so `first_match[]` directly stores 16-bit local match indices.
 *   3. Every match `j` within `[pos_start .. pos_end)` (and up to `K` lookahead slots) MUST
 *      satisfy `pos[j] < cur[j]` (`dist >= 1`). Match lengths < 3 are masked out automatically
 *      via `prices->inv_m`. When any match at `p` has `len > 34`, the kernel greedily selects
 *      the longest match at `p` clamped to `block_end - p` (breaking ties by strictly smaller
 *      `of_prices_lz`), records `{end_rel = p + len - stretch_start, len, dist}` into
 *      `long_matches[long_match_count++]`, resets DP at `q = p + len`, and jumps directly to `q`.
 *      Callers MUST guarantee `block_end >= pos_end`, `stretch_start <= pos_start`,
 *      `p + 35 <= block_end` for every position `p` with an input match of `len > 34`, and
 *      sufficient capacity in `long_matches[]` (`BULATLZ_OPT_ZSTD_LONG_MATCH_CAP = 128` covers
 *      any 4096-position stretch).
 *   4. `block_end <= UINT32_MAX - 1` (and `pos_end <= block_end`) so `pos + 1 < UINT32_MAX`
 *      never collides with sentinels and `ht3` entries `pos + 1` never overflow to 0.
 *   5. 2-state DP representation across `[pos .. pos + 33]`:
 *        - `dp_M_cur` = `dp_M[pos]`, `dp_M_p1` = `dp_M[pos + 1]`,
 *        - `dp[32]`   = `dp_M[pos + 2 .. pos + 33]` in Modulo-2 layout, each `(rel_cost << 5) | (len - 3)`,
 *        - `dp_L`     = `dp_L[pos]` (`rel_cost << 5`, already includes `ll_prices[litlen]`, low 5 bits = 0),
 *        - `litlen`   = current literal run length clamped to `[0 .. BULATLZ_OPT_ZSTD_MAX_LL]`.
 *      Initialize a fresh block with:
 *        `cost_base = 0`, `dp_M_cur = 0`, `dp_M_p1 = BULATLZ_OPT_ZSTD_INF_STATE`,
 *        `dp_L = BULATLZ_OPT_ZSTD_INF_STATE`, `litlen = 0`,
 *        `dp[0] = BULATLZ_OPT_ZSTD_INF_STATE` (`dp_M[2]`), `dp[1..31] = BULATLZ_OPT_PARSER_INF32`.
 *   6. On exit, `pos_cur` holds the reached logical position (`pos_end` normally, `pos_start`
 *      on empty calls, or `q = p + len >= pos_end` on a long-match exit), `match_idx` points
 *      to the first entry with `cur >= pos_cur`, all active states are renormalized (on normal
 *      exit) or reset at `q` (on long-match exit), and the return value is the exact block-end
 *      cost with free trailing literals:
 *        `cost_base + min(dp_M_cur >> 5, (dp_L - ll_prices[litlen]) >> 5)`.
 *   7. When `pos_start < pos_end`, `best_flags` and `first_match` must point to writable buffers
 *      of at least `pos_end - pos_start` entries:
 *        - each `best_flags[pos - pos_start]` receives:
 *          `(dp_M_cur & 31) | (match_from_lit << 5) | (from_M << 7)` (for a long-match start
 *          `p`, bits 0..5 are written and positions `(p .. q)` are skipped).
 *        - each `first_match[pos - pos_start]` receives `(uint16_t)match_idx` at entry to `pos`
 *          (first index with `cur >= pos`, or sentinel index).
 *      Empty calls (`pos_start >= pos_end`) do not dereference `best_flags` or `first_match`.
 *   8. Additional preconditions for `s3` kernels (`bulatlz_asm_opt_parser_zstd_s3_k{2,3,4,5}_avx2`;
 *      ignored by pure `k{2,3,4,5}` kernels) when `pos_start < pos_end`:
 *        - `[src + pos_start .. src + pos_end + BULATLZ_HT3_S3_ASM_MARGIN)` (`pos_end + 5`)
 *          MUST resolve to readable memory (dword loads at `src + pos` and prefetch lookahead
 *          `src + pos + 2`; zero overrun past `logical_end` when `pos_end <= logical_end - 5`).
 *        - `ht3_shift` MUST equal `32 - ht3_bits` in `[8 .. 31]` (`ht3_bits` in `[1 .. 24]`).
 *        - `ht3` must point to a writable array of `1u << (32 - ht3_shift)` `bulatlz_ht3_entry`
 *          slots storing `{pos_p1, data4}` (`pos_p1 == 0` = empty); every non-zero entry with
 *          `1 <= cur_pos - match_pos <= short_max_dist` MUST satisfy `match_pos < cur_pos` and
 *          store the genuine 4-byte sequence `src[match_pos .. match_pos + 3]` in `data4`
 *          (the ASM kernel never reads `src[match_pos]`). On an in-slice long-match jump
 *          (`q < pos_end`), the kernel warms up `ht3` on `[max(p, q - 64) .. q)` and re-primes
 *          `h(q)` / `h(q + 1)`; on a long-match exit (`q >= pos_end`), callers handle any trailing
 *          `ht3` warmup up to `min(q, logical_end - 3)`.
 *        - `short_max_dist` specifies the inclusive maximum short-match distance
 *          (`0 .. BULATLZ_HT3_SHORT_MAX_DIST`, i.e., `<= 0x1FFFFFFF` = 512 MiB - 1).
 *        - `short_dist` must point to a writable buffer of at least `pos_end - pos_start` `uint32_t`
 *          entries; each `short_dist[pos - pos_start]` receives `0` on miss/out-of-dict or
 *          `((short_len << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist)` with `short_len` in `[0 .. 4]`
 *          and `dist` in `[1 .. short_max_dist]`. Empty calls (`pos_start >= pos_end`) do not
 *          dereference `ht3` or `short_dist`.
 */
typedef struct bulatlz_opt_parser_zstd_ctx {
    const uint8_t*                        src;              /* +0:   input byte buffer */
    const uint32_t*                       matches;          /* +8:   SoA matches (cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE) */
    const bulatlz_opt_parser_zstd_prices* prices;           /* +16:  fixed 4-alphabet price tables + inv_m (32-byte aligned) */
    uint64_t                              cost_base;        /* +24:  in/out accumulated renormalized base cost */
    uint32_t                              pos_start;        /* +32:  inclusive start position */
    uint32_t                              pos_end;          /* +36:  exclusive end position */
    uint32_t                              match_idx;        /* +40:  in/out index into SoA matches planes */
    uint32_t                              dp_M_cur;         /* +44:  in/out dp_M[pos]   ((rel_cost << 5) | (len - 3)) */
    uint32_t                              dp_M_p1;          /* +48:  in/out dp_M[pos+1] ((rel_cost << 5) | (len - 3)) */
    uint32_t                              dp_L;             /* +52:  in/out dp_L[pos]   (rel_cost << 5, incl. ll_prices[litlen]) */
    uint32_t                              litlen;           /* +56:  in/out literal run length in [0 .. 128] */
    uint32_t                              short_max_dist;   /* +60:  s3 only: max allowed short-match distance (0 .. 0x1FFFFFFF) */
    uint32_t                              dp[32];           /* +64:  in/out Modulo-2 dp_M[pos+2 .. pos+33] (128 B) */
    uint8_t*                              best_flags;       /* +192: out: best_flags[pos_end - pos_start] */
    bulatlz_ht3_entry*                    ht3;              /* +200: s3 only: (1 << (32 - ht3_shift))-entry 8B table {pos_p1, data4} */
    uint32_t*                             short_dist;       /* +208: s3 only: out packed (short_len << 29) | dist (0 = invalid) */
    uint32_t                              ht3_shift;        /* +216: s3 only: 32 - ht3_bits in [8 .. 31] */
    uint32_t                              _pad;             /* +220: explicit alignment padding */
    uint16_t*                             first_match;      /* +224: out: first_match[pos_end - pos_start] (entry match_idx) */
    bulatlz_opt_zstd_long_match*          long_matches;     /* +232: out: stretch long-match buffer (>= 128 entries if any len > 34) */
    uint32_t                              stretch_start;    /* +240: logical start position of current stretch */
    uint32_t                              block_end;        /* +244: exclusive logical end of current block (>= pos_end) */
    uint32_t                              pos_cur;          /* +248: out: reached logical position (pos_end, or p+len on long exit) */
    uint32_t                              long_match_count; /* +252: in/out: number of entries written to long_matches[] */
} bulatlz_opt_parser_zstd_ctx;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_opt_parser_zstd_ctx) == 256u, "bulatlz_opt_parser_zstd_ctx size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, src)              == 0u,   "bulatlz_opt_parser_zstd_ctx.src offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, matches)          == 8u,   "bulatlz_opt_parser_zstd_ctx.matches offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, prices)           == 16u,  "bulatlz_opt_parser_zstd_ctx.prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, cost_base)        == 24u,  "bulatlz_opt_parser_zstd_ctx.cost_base offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, pos_start)        == 32u,  "bulatlz_opt_parser_zstd_ctx.pos_start offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, pos_end)          == 36u,  "bulatlz_opt_parser_zstd_ctx.pos_end offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, match_idx)        == 40u,  "bulatlz_opt_parser_zstd_ctx.match_idx offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, dp_M_cur)         == 44u,  "bulatlz_opt_parser_zstd_ctx.dp_M_cur offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, dp_M_p1)          == 48u,  "bulatlz_opt_parser_zstd_ctx.dp_M_p1 offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, dp_L)             == 52u,  "bulatlz_opt_parser_zstd_ctx.dp_L offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, litlen)           == 56u,  "bulatlz_opt_parser_zstd_ctx.litlen offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, short_max_dist)   == 60u,  "bulatlz_opt_parser_zstd_ctx.short_max_dist offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, dp)               == 64u,  "bulatlz_opt_parser_zstd_ctx.dp offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, best_flags)       == 192u, "bulatlz_opt_parser_zstd_ctx.best_flags offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, ht3)              == 200u, "bulatlz_opt_parser_zstd_ctx.ht3 offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, short_dist)       == 208u, "bulatlz_opt_parser_zstd_ctx.short_dist offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, ht3_shift)        == 216u, "bulatlz_opt_parser_zstd_ctx.ht3_shift offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, _pad)             == 220u, "bulatlz_opt_parser_zstd_ctx._pad offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, first_match)      == 224u, "bulatlz_opt_parser_zstd_ctx.first_match offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, long_matches)     == 232u, "bulatlz_opt_parser_zstd_ctx.long_matches offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, stretch_start)    == 240u, "bulatlz_opt_parser_zstd_ctx.stretch_start offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, block_end)        == 244u, "bulatlz_opt_parser_zstd_ctx.block_end offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, pos_cur)          == 248u, "bulatlz_opt_parser_zstd_ctx.pos_cur offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_opt_parser_zstd_ctx, long_match_count) == 252u, "bulatlz_opt_parser_zstd_ctx.long_match_count offset mismatch");

typedef uint64_t (*bulatlz_opt_parser_zstd_kernel_fn)(bulatlz_opt_parser_zstd_ctx* ctx);

uint64_t bulatlz_asm_opt_parser_zstd_k2_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_k3_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_k4_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_k5_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_s3_k2_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_s3_k3_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_s3_k4_avx2(bulatlz_opt_parser_zstd_ctx* ctx);
uint64_t bulatlz_asm_opt_parser_zstd_s3_k5_avx2(bulatlz_opt_parser_zstd_ctx* ctx);

/* =============================================================================
 * lib/asm/avx2/opt-traceback-zstd.asm
 *   bulatlz_asm_traceback_zstd_avx2
 * ============================================================================= */

struct bzs_sequence;

/*
 * Context struct shared between C and NASM (`lib/asm/x64_abi.inc`) for
 * AVX2 Zstd backward traceback (`bulatlz_asm_traceback_zstd_avx2`).
 *
 * Buffer safety & invariant preconditions (when `block_len > 0`):
 *   1. `best_flags` points to `best_flags[0 .. block_len]` and MUST have at least
 *      `BULATLZ_BEST_DP_GUARD_PREFIX` (32) readable bytes immediately before `best_flags[0]`
 *      for unaligned 32-byte `vmovdqu` literal-run scans.
 *   2. Whenever a literal run reaches position 0, `best_flags[0]` MUST have bit 7
 *      (`BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M = 0x80`) set (guaranteed by Zstd Pass 3 DP).
 *   3. `first_match[0 .. block_len - 1]` holds the first index into `blk_cur/blk_pos/blk_len`
 *      with `blk_cur[idx] >= block_start + pos` (or the sentinel index).
 *   4. `blk_cur` MUST contain a `UINT32_MAX` sentinel at `[blk_match_count]`, and
 *      `block_start + block_len <= UINT32_MAX - 1` so no position collides with the sentinel.
 *   5. Every match at `abs_pos` with `blk_cur[idx] == abs_pos` satisfies `blk_pos[idx] < abs_pos`.
 *   6. When `short_dist != NULL`, `short_dist[0 .. block_len - 1]` holds either `0` or
 *      `(short_len << 29) | dist` with `short_len` in `[0 .. 4]` and `dist` in `[1 .. 0x1FFFFFFF]`,
 *      and `prices->of_prices_lz[0 .. 62]` is readable.
 *   7. `out_seqs` must point to a writable array of at least `block_len / 3 + 2`
 *      12-byte `struct bzs_sequence` entries (`lit_len` +0, `match_len` +4, `offset` +8).
 *   8. Optional `long_matches[0 .. num_long_matches - 1]` (may be NULL when `num_long_matches == 0`)
 *      holds greedily accepted long matches (len > 34) with strictly increasing `end_rel` values.
 *      When `end_in_lit == 0` and `long_matches[num_long_matches - 1].end_rel == block_len`,
 *      `best_flags[block_len]` is never read (safe even when `block_len` exceeds the stretch
 *      flag buffer capacity).
 *   9. Empty blocks (`block_len == 0`) write zeros to `out_num_seqs`, `out_last_lits`,
 *      and `out_literals`, return `0`, and do not dereference any pointer fields.
 */
typedef struct bulatlz_traceback_zstd_ctx {
    const uint8_t*                        best_flags;       /* +0:   best_flags[0..block_len] with 32B guard prefix */
    const uint16_t*                       first_match;      /* +8:   first_match[0..block_len-1] (uint16_t local index) */
    const uint32_t*                       blk_cur;          /* +16:  SoA match cur[] with UINT32_MAX sentinel */
    const uint32_t*                       blk_pos;          /* +24:  SoA match pos[] */
    const uint32_t*                       blk_len;          /* +32:  SoA match len[] */
    const uint32_t*                       short_dist;       /* +40:  optional short_dist[0..block_len-1] (NULL when N != 3) */
    const bulatlz_opt_parser_zstd_prices* prices;           /* +48:  reads of_prices_lz[0..63] at +0 */
    struct bzs_sequence*                  out_seqs;         /* +56:  preallocated >= block_len / 3 + 2 entries */
    uint32_t                              block_start;      /* +64:  logical start position of this block */
    uint32_t                              block_len;        /* +68:  block length in bytes */
    uint32_t                              end_in_lit;       /* +72:  0 = end in match, non-zero = end in literal */
    uint32_t                              out_num_seqs;     /* +76:  out: number of sequences written */
    uint32_t                              out_last_lits;    /* +80:  out: trailing literals after last match */
    uint32_t                              out_literals;     /* +84:  out: total literal bytes in block */
    const bulatlz_opt_zstd_long_match*    long_matches;     /* +88:  optional sorted long matches (NULL if count == 0) */
    uint32_t                              num_long_matches; /* +96:  number of entries in long_matches[] */
    uint32_t                              _pad;             /* +100: explicit alignment padding */
} bulatlz_traceback_zstd_ctx;

BULATLZ_STATIC_ASSERT(sizeof(bulatlz_traceback_zstd_ctx) == 104u, "bulatlz_traceback_zstd_ctx size mismatch with lib/asm/x64_abi.inc");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, best_flags)       == 0u,   "bulatlz_traceback_zstd_ctx.best_flags offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, first_match)      == 8u,   "bulatlz_traceback_zstd_ctx.first_match offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, blk_cur)          == 16u,  "bulatlz_traceback_zstd_ctx.blk_cur offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, blk_pos)          == 24u,  "bulatlz_traceback_zstd_ctx.blk_pos offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, blk_len)          == 32u,  "bulatlz_traceback_zstd_ctx.blk_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, short_dist)       == 40u,  "bulatlz_traceback_zstd_ctx.short_dist offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, prices)           == 48u,  "bulatlz_traceback_zstd_ctx.prices offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, out_seqs)         == 56u,  "bulatlz_traceback_zstd_ctx.out_seqs offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, block_start)      == 64u,  "bulatlz_traceback_zstd_ctx.block_start offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, block_len)        == 68u,  "bulatlz_traceback_zstd_ctx.block_len offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, end_in_lit)       == 72u,  "bulatlz_traceback_zstd_ctx.end_in_lit offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, out_num_seqs)     == 76u,  "bulatlz_traceback_zstd_ctx.out_num_seqs offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, out_last_lits)    == 80u,  "bulatlz_traceback_zstd_ctx.out_last_lits offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, out_literals)     == 84u,  "bulatlz_traceback_zstd_ctx.out_literals offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, long_matches)     == 88u,  "bulatlz_traceback_zstd_ctx.long_matches offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, num_long_matches) == 96u,  "bulatlz_traceback_zstd_ctx.num_long_matches offset mismatch");
BULATLZ_STATIC_ASSERT(offsetof(bulatlz_traceback_zstd_ctx, _pad)             == 100u, "bulatlz_traceback_zstd_ctx._pad offset mismatch");

uint32_t bulatlz_asm_traceback_zstd_avx2(bulatlz_traceback_zstd_ctx* ctx);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_ASM_X64_ABI_H */
