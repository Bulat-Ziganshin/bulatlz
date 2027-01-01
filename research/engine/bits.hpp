// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace lz::engine {

inline uint64_t next_pow2(uint64_t v) noexcept {
    if (v <= 1) return 1;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1;
}

inline uint32_t clz32(uint32_t v) noexcept {
    assert(v != 0);
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_clz(v));
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse(&idx, v);
    return 31u - static_cast<uint32_t>(idx);
#else
    uint32_t n = 0;
    if ((v & 0xFFFF0000u) == 0) { n += 16; v <<= 16; }
    if ((v & 0xFF000000u) == 0) { n += 8;  v <<= 8;  }
    if ((v & 0xF0000000u) == 0) { n += 4;  v <<= 4;  }
    if ((v & 0xC0000000u) == 0) { n += 2;  v <<= 2;  }
    if ((v & 0x80000000u) == 0) { n += 1; }
    return n;
#endif
}

inline uint32_t clz64(uint64_t v) noexcept {
    assert(v != 0);
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_clzll(v));
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx;
    _BitScanReverse64(&idx, v);
    return 63u - static_cast<uint32_t>(idx);
#else
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    return (hi != 0) ? clz32(hi) : (32u + clz32(static_cast<uint32_t>(v)));
#endif
}

inline uint32_t ctz32(uint32_t v) noexcept {
    assert(v != 0);
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctz(v));
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanForward(&idx, v);
    return static_cast<uint32_t>(idx);
#else
    uint32_t c = 0;
    while ((v & 1u) == 0) {
        v >>= 1;
        ++c;
    }
    return c;
#endif
}

inline uint32_t ctz64(uint64_t v) noexcept {
    assert(v != 0);
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(v));
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx;
    _BitScanForward64(&idx, v);
    return static_cast<uint32_t>(idx);
#else
    return (static_cast<uint32_t>(v) != 0)
               ? ctz32(static_cast<uint32_t>(v))
               : (32u + ctz32(static_cast<uint32_t>(v >> 32)));
#endif
}

} // namespace lz::engine
