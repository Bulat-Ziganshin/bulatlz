/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_COMMON_PIPELINE_UTILS_H
#define BULATLZ_COMMON_PIPELINE_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../asm/x64_abi.h"
#include "bits.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BULATLZ_PREFETCH_POSITIONS   BULATLZ_PASS1_PREFETCH_DIST
#define BULATLZ_PREFETCH_CANDIDATES  BULATLZ_PASS2_PREFETCH_DIST
#define BULATLZ_BATCH_POSITIONS         8192u
#define BULATLZ_BATCH_CAND_CAP          3840u
#define BULATLZ_STRETCH_MATCH_FLUSH_LIMIT \
    (BULATLZ_OUT_STRIDE_U32 - BULATLZ_BATCH_CAND_CAP - BULATLZ_OPT_PARSER_SENTINEL_PAD)
#define BULATLZ_OPT_PARSER_BIT_SCALE    256u

BULATLZ_STATIC_ASSERT(BULATLZ_BATCH_CAND_CAP >= 96u,
                      "BULATLZ_BATCH_CAND_CAP must satisfy cap >= 3 * W for W <= 32");
BULATLZ_STATIC_ASSERT(BULATLZ_BATCH_CAND_CAP + BULATLZ_PREFETCH_CANDIDATES < BULATLZ_CAND_STRIDE_U32,
                      "BULATLZ_BATCH_CAND_CAP + BULATLZ_PREFETCH_CANDIDATES must leave room for cand_cur[-1] sentinel");
BULATLZ_STATIC_ASSERT(BULATLZ_BATCH_CAND_CAP + BULATLZ_OPT_PARSER_SENTINEL_PAD <= BULATLZ_OUT_STRIDE_U32,
                      "BULATLZ_BATCH_CAND_CAP must leave room for speculative slot + OptParser sentinels");
BULATLZ_STATIC_ASSERT(BULATLZ_OUT_STRIDE_U32 <= UINT16_MAX,
                      "BULATLZ_OUT_STRIDE_U32 must fit in uint16_t first_match indices");

static inline void bulatlz_build_pass1_lut(uint8_t* lut) {
    int f = 0;
    memset(lut, 0, 4096u);
    for (f = 0; f < 256; ++f) {
        int k = 0;
        int i = 0;
        for (i = 0; i < 8; ++i) {
            if ((f >> i) & 1) {
                lut[f * 8 + k++] = (uint8_t)i;
            }
        }
        {
            const uint64_t byte_cnt = 4ull * (uint64_t)k;
            memcpy(lut + 2048 + f * 8, &byte_cnt, sizeof(byte_cnt));
        }
    }
}

static inline void bulatlz_write_opt_parser_sentinels(uint32_t* matches_soa, size_t nout) {
    uint32_t* const out_cur   = matches_soa;
    uint32_t* const out_match = matches_soa + BULATLZ_OUT_STRIDE_U32;
    uint32_t* const out_len   = matches_soa + 2u * BULATLZ_OUT_STRIDE_U32;
    size_t          i         = 0u;
    for (i = 0u; i < BULATLZ_OPT_PARSER_SENTINEL_PAD; ++i) {
        out_cur[nout + i]   = UINT32_MAX;
        out_match[nout + i] = UINT32_MAX - 1u;
        out_len[nout + i]   = 0u;
    }
}

#define BULATLZ_CACHELINE_ALIGN    ((size_t)64u)
#define BULATLZ_PAGE_ALIGN         ((size_t)4096u)

/*
 * Recommended readable input padding past `src + src_size` (in bytes) to keep
 * the AVX2 Pass 1 lookahead hot path active across the full buffer:
 *   - Pass 1 N=5 W=8/16 reads up to 71 B past `end` (`PASS1_PREFETCH_DIST + 7`),
 *   - Pass 1 N=5 W=32   reads up to 39 B past `end` (`PASS1_W32_PREFETCH_DIST + 7`),
 *   - Pass 1 N=4        reads up to  6 B past `end`,
 *   - Pass 2 ASM        reads        0 B past `end` (for `curpos <= end - M`).
 *
 * Padding is strictly optional: passing `src_overrun < BULATLZ_RECOMMENDED_INPUT_OVERRUN`
 * (including 0) routes only the short trailing zone through bit-exact scalar C helpers.
 *
 * Keep in sync with `lib/asm/x64_abi.inc`, `lib/asm/avx2/opt-mf-pass1.asm`,
 * `lib/asm/avx2/opt-mf-pass2.asm`, and `docs/library.md`.
 */
#define BULATLZ_RECOMMENDED_INPUT_OVERRUN 128u
#define BULATLZ_MAX_LOGICAL_END           ((size_t)(UINT32_MAX - 1u)) /* Pass 3 inc r0d invariant */
#define BULATLZ_N4_MAX_LOGICAL_END        ((size_t)0x80000000u)       /* N=4 signed vpcmpgtd 2 GiB limit */

BULATLZ_STATIC_ASSERT(BULATLZ_RECOMMENDED_INPUT_OVERRUN >= BULATLZ_PASS1_PREFETCH_DIST + 8u,
                      "BULATLZ_RECOMMENDED_INPUT_OVERRUN must cover Pass 1 lookahead qword loads");

/* Portable power-of-two aligned buffer supporting reuse without shrinking. */
typedef struct bulatlz_aligned_buf {
    uint8_t* raw;
    uint8_t* ptr;
    size_t   capacity;
} bulatlz_aligned_buf;

static inline void bulatlz_aligned_buf_init(bulatlz_aligned_buf* buf) {
    buf->raw      = NULL;
    buf->ptr      = NULL;
    buf->capacity = 0u;
}

static inline void bulatlz_aligned_buf_destroy(bulatlz_aligned_buf* buf) {
    free(buf->raw);
    buf->raw      = NULL;
    buf->ptr      = NULL;
    buf->capacity = 0u;
}

/*
 * Ensures at least `bytes` usable `align`-byte-aligned bytes (`align` must be a
 * non-zero power of two). Frees old allocation before allocating `bytes + (align - 1)`
 * to avoid doubling peak RAM. Sets `*out_reallocated = true` if memory was newly
 * allocated/reallocated. Returns false on invalid alignment, integer overflow, or
 * allocation failure.
 */
static inline bool bulatlz_aligned_buf_ensure_capacity(bulatlz_aligned_buf* buf,
                                                       size_t               bytes,
                                                       size_t               align,
                                                       bool                 zero_on_alloc,
                                                       bool*                out_reallocated) {
    const size_t mask = align - 1u;

    if (out_reallocated != NULL) {
        *out_reallocated = false;
    }
    if (align == 0u || (align & mask) != 0u) {
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
    if (bytes <= buf->capacity && buf->ptr != NULL &&
        (((uintptr_t)buf->ptr & (uintptr_t)mask) == 0u)) {
        return true;
    }
    if (bytes > SIZE_MAX - mask) {
        return false;
    }

    free(buf->raw);
    buf->raw      = NULL;
    buf->ptr      = NULL;
    buf->capacity = 0u;

    {
        uint8_t* raw = zero_on_alloc
                           ? (uint8_t*)calloc(bytes + mask, 1u)
                           : (uint8_t*)malloc(bytes + mask);
        if (raw == NULL) {
            return false;
        }
        {
            const uintptr_t p = (uintptr_t)raw;
            buf->raw          = raw;
            buf->ptr          = (uint8_t*)((p + (uintptr_t)mask) & ~(uintptr_t)mask);
            buf->capacity     = bytes;
        }
    }

    if (out_reallocated != NULL) {
        *out_reallocated = true;
    }
    return true;
}

static inline void bulatlz_aligned_buf_zero(bulatlz_aligned_buf* buf, size_t bytes) {
    if (bytes > 0u && buf->ptr != NULL) {
        memset(buf->ptr, 0, bytes);
    }
}

static inline uint8_t* bulatlz_aligned_buf_u8(const bulatlz_aligned_buf* buf) {
    return buf->ptr;
}

static inline uint32_t* bulatlz_aligned_buf_u32(const bulatlz_aligned_buf* buf) {
    return (uint32_t*)(void*)buf->ptr;
}

/* Per-block SoA match buffer storing Pass 2 matches for backward traceback distance recovery. */
typedef struct bulatlz_match_buf {
    uint32_t* cur;
    uint32_t* pos;
    uint32_t* len;
    size_t    size;
    size_t    cap;
} bulatlz_match_buf;

static inline void bulatlz_match_buf_init(bulatlz_match_buf* buf) {
    buf->cur  = NULL;
    buf->pos  = NULL;
    buf->len  = NULL;
    buf->size = 0u;
    buf->cap  = 0u;
}

static inline void bulatlz_match_buf_destroy(bulatlz_match_buf* buf) {
    free(buf->cur);
    free(buf->pos);
    free(buf->len);
    buf->cur  = NULL;
    buf->pos  = NULL;
    buf->len  = NULL;
    buf->size = 0u;
    buf->cap  = 0u;
}

static inline void bulatlz_match_buf_clear(bulatlz_match_buf* buf) {
    buf->size = 0u;
}

static inline bool bulatlz_match_buf_reserve(bulatlz_match_buf* buf, size_t min_cap) {
    if (min_cap <= buf->cap) {
        return true;
    }
    if (min_cap > SIZE_MAX / sizeof(uint32_t)) {
        return false;
    }
    {
        const size_t bytes = min_cap * sizeof(uint32_t);
        uint32_t* new_cur  = (uint32_t*)malloc(bytes);
        uint32_t* new_pos  = (uint32_t*)malloc(bytes);
        uint32_t* new_len  = (uint32_t*)malloc(bytes);
        if (new_cur == NULL || new_pos == NULL || new_len == NULL) {
            free(new_cur);
            free(new_pos);
            free(new_len);
            return false;
        }
        if (buf->size > 0u) {
            memcpy(new_cur, buf->cur, buf->size * sizeof(uint32_t));
            memcpy(new_pos, buf->pos, buf->size * sizeof(uint32_t));
            memcpy(new_len, buf->len, buf->size * sizeof(uint32_t));
        }
        free(buf->cur);
        free(buf->pos);
        free(buf->len);
        buf->cur = new_cur;
        buf->pos = new_pos;
        buf->len = new_len;
        buf->cap = min_cap;
    }
    return true;
}

static inline bool bulatlz_match_buf_append(bulatlz_match_buf* buf,
                                            const uint32_t*    out_cur,
                                            const uint32_t*    out_pos,
                                            const uint32_t*    out_len,
                                            size_t             n) {
    if (n == 0u) {
        return true;
    }
    if (n > SIZE_MAX - buf->size) {
        return false;
    }
    {
        const size_t need = buf->size + n;
        if (need > buf->cap) {
            size_t new_cap = (buf->cap == 0u) ? 256u : buf->cap;
            while (new_cap < need) {
                if (new_cap > SIZE_MAX / 2u) {
                    new_cap = need;
                    break;
                }
                new_cap *= 2u;
            }
            if (!bulatlz_match_buf_reserve(buf, new_cap)) {
                return false;
            }
        }
    }
    memcpy(buf->cur + buf->size, out_cur, n * sizeof(uint32_t));
    memcpy(buf->pos + buf->size, out_pos, n * sizeof(uint32_t));
    memcpy(buf->len + buf->size, out_len, n * sizeof(uint32_t));
    buf->size += n;
    return true;
}

static inline bool bulatlz_match_buf_write_sentinel(bulatlz_match_buf* buf) {
    if (buf->size >= buf->cap) {
        size_t new_cap;
        if (buf->size == SIZE_MAX) {
            return false;
        }
        if (buf->cap == 0u) {
            new_cap = 256u;
        } else if (buf->cap > SIZE_MAX / 2u) {
            new_cap = buf->size + 1u;
        } else {
            new_cap = buf->cap * 2u;
        }
        if (!bulatlz_match_buf_reserve(buf, new_cap)) {
            return false;
        }
    }
    buf->cur[buf->size] = UINT32_MAX;
    return true;
}

/*
 * Defines a growable typed sequence buffer (`<name>`, `<name>_init`, `<name>_destroy`,
 * `<name>_clear`, `<name>_reserve`, `<name>_push`) shared by DEFLATE and Zstd pipelines.
 */
#define BULATLZ_DEFINE_SEQ_BUF(name, elem_type)                                            \
    typedef struct name {                                                                  \
        elem_type* data;                                                                   \
        size_t     size;                                                                   \
        size_t     cap;                                                                    \
    } name;                                                                                \
                                                                                           \
    static inline void name##_init(name* buf) {                                            \
        buf->data = NULL;                                                                  \
        buf->size = 0u;                                                                    \
        buf->cap  = 0u;                                                                    \
    }                                                                                      \
                                                                                           \
    static inline void name##_destroy(name* buf) {                                         \
        free(buf->data);                                                                   \
        buf->data = NULL;                                                                  \
        buf->size = 0u;                                                                    \
        buf->cap  = 0u;                                                                    \
    }                                                                                      \
                                                                                           \
    static inline void name##_clear(name* buf) {                                           \
        buf->size = 0u;                                                                    \
    }                                                                                      \
                                                                                           \
    static inline bool name##_reserve(name* buf, size_t min_cap) {                         \
        elem_type* p;                                                                      \
        if (min_cap <= buf->cap) {                                                         \
            return true;                                                                   \
        }                                                                                  \
        if (min_cap > SIZE_MAX / sizeof(elem_type)) {                                      \
            return false;                                                                  \
        }                                                                                  \
        p = (elem_type*)realloc(buf->data, min_cap * sizeof(elem_type));                   \
        if (p == NULL) {                                                                   \
            return false;                                                                  \
        }                                                                                  \
        buf->data = p;                                                                     \
        buf->cap  = min_cap;                                                               \
        return true;                                                                       \
    }                                                                                      \
                                                                                           \
    static inline bool name##_push(name* buf, elem_type seq) {                             \
        if (buf->size >= buf->cap) {                                                       \
            size_t new_cap;                                                                \
            if (buf->cap == 0u) {                                                          \
                new_cap = 256u;                                                            \
            } else if (buf->cap > SIZE_MAX / 2u) {                                         \
                if (buf->size == SIZE_MAX) {                                               \
                    return false;                                                          \
                }                                                                          \
                new_cap = buf->size + 1u;                                                  \
            } else {                                                                       \
                new_cap = buf->cap * 2u;                                                   \
            }                                                                              \
            if (!name##_reserve(buf, new_cap)) {                                           \
                return false;                                                              \
            }                                                                              \
        }                                                                                  \
        buf->data[buf->size++] = seq;                                                      \
        return true;                                                                       \
    }

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_COMMON_PIPELINE_UTILS_H */
