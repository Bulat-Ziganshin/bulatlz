/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_COMMON_CPU_FEATURES_H
#define BULATLZ_COMMON_CPU_FEATURES_H

#include <stdbool.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(_M_X64)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  elif defined(__GNUC__) || defined(__clang__)
#    include <cpuid.h>
#  endif
#endif

#include "../../include/bulatlz.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__x86_64__) || defined(_M_X64)

static inline void bulatlz_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#if defined(_MSC_VER)
    int raw[4] = {0};
    __cpuidex(raw, (int)leaf, (int)subleaf);
    regs[0] = (uint32_t)raw[0];
    regs[1] = (uint32_t)raw[1];
    regs[2] = (uint32_t)raw[2];
    regs[3] = (uint32_t)raw[3];
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#else
    (void)leaf;
    (void)subleaf;
    regs[0] = 0u;
    regs[1] = 0u;
    regs[2] = 0u;
    regs[3] = 0u;
#endif
}

static inline uint64_t bulatlz_xgetbv0(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    return (uint64_t)_xgetbv(0u);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"
                         : "=a"(lo), "=d"(hi)
                         : "c"(0u));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    return 0u;
#endif
}

/*
 * Exact x86-64 psABI v3 feature check (CMOV, SSE..SSE4.2, POPCNT, CX16, LAHF_LM,
 * MOVBE, LZCNT, BMI1, BMI2, FMA, F16C, AVX, AVX2, OSXSAVE + XCR0 XMM/YMM state).
 */
static inline bool bulatlz_detect_x86_64_v3_uncached(void) {
    uint32_t r[4] = {0};
    const uint32_t leaf1_edx = (1u << 15)  /* CMOV */
                             | (1u << 25)  /* SSE */
                             | (1u << 26); /* SSE2 */
    const uint32_t leaf1_ecx = (1u << 0)   /* SSE3 */
                             | (1u << 9)   /* SSSE3 */
                             | (1u << 12)  /* FMA */
                             | (1u << 13)  /* CX16 */
                             | (1u << 19)  /* SSE4.1 */
                             | (1u << 20)  /* SSE4.2 */
                             | (1u << 22)  /* MOVBE */
                             | (1u << 23)  /* POPCNT */
                             | (1u << 27)  /* OSXSAVE */
                             | (1u << 28)  /* AVX */
                             | (1u << 29); /* F16C */
    const uint32_t leaf7_ebx = (1u << 3)   /* BMI1 */
                             | (1u << 5)   /* AVX2 */
                             | (1u << 8);  /* BMI2 */
    const uint32_t ext1_ecx  = (1u << 0)   /* LAHF_LM */
                             | (1u << 5);  /* LZCNT (ABM) */

    bulatlz_cpuid_query(0u, 0u, r);
    if (r[0] < 7u) {
        return false;
    }

    bulatlz_cpuid_query(0x80000000u, 0u, r);
    if (r[0] < 0x80000001u) {
        return false;
    }

    bulatlz_cpuid_query(1u, 0u, r);
    if ((r[3] & leaf1_edx) != leaf1_edx || (r[2] & leaf1_ecx) != leaf1_ecx) {
        return false;
    }

    /* Verify OS saves both XMM (bit 1) and YMM (bit 2) register state. */
    if ((bulatlz_xgetbv0() & 0x6u) != 0x6u) {
        return false;
    }

    bulatlz_cpuid_query(7u, 0u, r);
    if ((r[1] & leaf7_ebx) != leaf7_ebx) {
        return false;
    }

    bulatlz_cpuid_query(0x80000001u, 0u, r);
    if ((r[2] & ext1_ecx) != ext1_ecx) {
        return false;
    }

    return true;
}

static inline bool bulatlz_cpu_has_x86_64_v3(void) {
    /* Per-TU cache is intentional: CPUID results are deterministic across threads and TUs. */
#if defined(_MSC_VER) && !defined(__clang__)
    static volatile long cached = -1L;
    /* Aligned volatile 32-bit load on x86-64 MSVC avoids lock cmpxchg cacheline contention. */
    long v = cached;
    if (v < 0L) {
        v = bulatlz_detect_x86_64_v3_uncached() ? 1L : 0L;
        _InterlockedExchange(&cached, v);
    }
    return v != 0L;
#elif defined(__GNUC__) || defined(__clang__)
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v < 0) {
        v = bulatlz_detect_x86_64_v3_uncached() ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v != 0;
#else
    return bulatlz_detect_x86_64_v3_uncached();
#endif
}

#else

static inline bool bulatlz_cpu_has_x86_64_v3(void) {
    return false;
}

#endif

static inline bulatlz_isa bulatlz_detect_isa_impl(void) {
#ifdef BULATLZ_HAS_ASM
    return bulatlz_cpu_has_x86_64_v3() ? BULATLZ_ISA_X86_64_V3 : BULATLZ_ISA_NONE;
#else
    return BULATLZ_ISA_NONE;
#endif
}

static inline bulatlz_status bulatlz_resolve_isa(uint32_t     requested,
                                                 bulatlz_isa* out_isa,
                                                 const char** out_error) {
    if (out_isa != NULL) {
        *out_isa = BULATLZ_ISA_NONE;
    }
    switch (requested) {
        case (uint32_t)BULATLZ_ISA_AUTO:
        case (uint32_t)BULATLZ_ISA_X86_64_V3:
#ifndef BULATLZ_HAS_ASM
            if (out_error != NULL) {
                *out_error = "x86-64-v3 ASM kernels are disabled in this build";
            }
            return BULATLZ_ERR_UNSUPPORTED;
#else
            if (!bulatlz_cpu_has_x86_64_v3()) {
                if (out_error != NULL) {
                    *out_error = "CPU does not support x86-64-v3";
                }
                return BULATLZ_ERR_UNSUPPORTED;
            }
            if (out_isa != NULL) {
                *out_isa = BULATLZ_ISA_X86_64_V3;
            }
            return BULATLZ_OK;
#endif
        case (uint32_t)BULATLZ_ISA_NONE:
            if (out_error != NULL) {
                *out_error = "no scalar backend implemented for BULATLZ_ISA_NONE";
            }
            return BULATLZ_ERR_UNSUPPORTED;
        default:
            if (out_error != NULL) {
                *out_error = "unknown isa";
            }
            return BULATLZ_ERR_INVALID_PARAM;
    }
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_COMMON_CPU_FEATURES_H */
