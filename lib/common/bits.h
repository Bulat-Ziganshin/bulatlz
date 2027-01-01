/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_COMMON_BITS_H
#define BULATLZ_COMMON_BITS_H

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER)
#include <intrin.h>
#  if defined(_M_X64) || defined(_M_IX86)
#    include <xmmintrin.h>
#  endif
#endif

#ifndef BULATLZ_STATIC_ASSERT
#  ifdef __cplusplus
#    define BULATLZ_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#  else
#    define BULATLZ_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#  endif
#endif

#ifndef BULATLZ_ALIGNAS
#  ifdef __cplusplus
#    define BULATLZ_ALIGNAS(n) alignas(n)
#  elif defined(_MSC_VER) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L)
#    define BULATLZ_ALIGNAS(n) __declspec(align(n))
#  else
#    define BULATLZ_ALIGNAS(n) _Alignas(n)
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline void bulatlz_prefetch_t0(const void* ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch((const char*)ptr, _MM_HINT_T0);
#else
    (void)ptr;
#endif
}

static inline uint64_t bulatlz_next_pow2(uint64_t v) {
    if (v <= 1u) {
        return 1u;
    }
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1u;
}

static inline uint32_t bulatlz_clz32(uint32_t v) {
    assert(v != 0u);
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(v);
#elif defined(_MSC_VER)
    unsigned long idx = 0ul;
    _BitScanReverse(&idx, v);
    return 31u - (uint32_t)idx;
#else
    uint32_t n = 0u;
    if ((v & 0xFFFF0000u) == 0u) { n += 16u; v <<= 16; }
    if ((v & 0xFF000000u) == 0u) { n += 8u;  v <<= 8;  }
    if ((v & 0xF0000000u) == 0u) { n += 4u;  v <<= 4;  }
    if ((v & 0xC0000000u) == 0u) { n += 2u;  v <<= 2;  }
    if ((v & 0x80000000u) == 0u) { n += 1u; }
    return n;
#endif
}

static inline uint32_t bulatlz_clz64(uint64_t v) {
    assert(v != 0u);
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clzll(v);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0ul;
    _BitScanReverse64(&idx, v);
    return 63u - (uint32_t)idx;
#else
    const uint32_t hi = (uint32_t)(v >> 32);
    return (hi != 0u) ? bulatlz_clz32(hi) : (32u + bulatlz_clz32((uint32_t)v));
#endif
}

static inline uint32_t bulatlz_ctz32(uint32_t v) {
    assert(v != 0u);
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(v);
#elif defined(_MSC_VER)
    unsigned long idx = 0ul;
    _BitScanForward(&idx, v);
    return (uint32_t)idx;
#else
    uint32_t c = 0u;
    while ((v & 1u) == 0u) {
        v >>= 1;
        ++c;
    }
    return c;
#endif
}

static inline uint32_t bulatlz_ctz64(uint64_t v) {
    assert(v != 0u);
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(v);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0ul;
    _BitScanForward64(&idx, v);
    return (uint32_t)idx;
#else
    return ((uint32_t)v != 0u)
               ? bulatlz_ctz32((uint32_t)v)
               : (32u + bulatlz_ctz32((uint32_t)(v >> 32)));
#endif
}

/*
 * Fixed-point Q15 base-2 logarithm: returns round(log2(x) * 32768) for x >= 1
 * using a 65-entry LUT over [1, 2) with linear interpolation (max error < 2 Q15
 * units, i.e., < 0.00006 bits; exact at all powers of two; globally monotonic
 * over [1 .. UINT64_MAX]; zero floating-point or libm dependency).
 */
static inline uint32_t bulatlz_log2_q15(uint64_t x) {
    static const uint16_t kLog2FracQ15[65] = {
            0u,   733u,  1455u,  2166u,  2866u,  3556u,  4236u,  4907u,
         5568u,  6220u,  6863u,  7498u,  8124u,  8742u,  9352u,  9954u,
        10549u, 11136u, 11716u, 12289u, 12855u, 13415u, 13968u, 14514u,
        15055u, 15589u, 16117u, 16639u, 17156u, 17667u, 18173u, 18673u,
        19168u, 19658u, 20143u, 20623u, 21098u, 21568u, 22034u, 22495u,
        22952u, 23404u, 23852u, 24296u, 24736u, 25172u, 25604u, 26031u,
        26455u, 26876u, 27292u, 27705u, 28114u, 28520u, 28922u, 29321u,
        29717u, 30109u, 30498u, 30884u, 31267u, 31647u, 32024u, 32397u,
        32768u
    };
    uint32_t lz;
    uint32_t int_part;
    uint64_t norm;
    uint32_t idx;
    uint32_t sub;
    uint32_t lo;
    uint32_t hi;
    uint32_t frac;
    assert(x != 0u);
    lz       = bulatlz_clz64(x);
    int_part = 63u - lz;
    norm     = x << lz;
    idx      = (uint32_t)((norm >> 57) & 63u);
    sub      = (uint32_t)((norm >> 41) & 0xFFFFu);
    lo       = (uint32_t)kLog2FracQ15[idx];
    hi       = (uint32_t)kLog2FracQ15[idx + 1u];
    frac     = lo + (((hi - lo) * sub + 32768u) >> 16);
    return (int_part << 15) + frac;
}

/*
 * Fixed-point Q8 base-2 log ratio: returns round(log2(num / den) * 256) for
 * num >= den >= 1 (0 if num <= den or den == 0). Max error <= 1 Q8 unit
 * (1/256 bit), exact whenever num / den is an exact power of two.
 */
static inline uint32_t bulatlz_log2_ratio_q8(uint64_t num, uint64_t den) {
    uint32_t diff_q15;
    if (den == 0u || num <= den) {
        return 0u;
    }
    diff_q15 = bulatlz_log2_q15(num) - bulatlz_log2_q15(den);
    return (diff_q15 + 64u) >> 7;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_COMMON_BITS_H */
