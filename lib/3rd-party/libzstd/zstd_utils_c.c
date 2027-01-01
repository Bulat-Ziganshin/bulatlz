/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
 * Copyright (c) 2026 Bulat Ziganshin (BulatLZ scalar Zstd helpers)
 *
 * ISA-independent RFC 8878 Frame_Header writer and incremental XXH64 helpers.
 *
 * Kept in a separate scalar translation unit from zstd_backend_c.c so MSVC
 * `/arch:AVX2` optimizations on the Pass 4 entropy encoder can never emit AVX2
 * instructions into public APIs that run without an x86-64-v3 CPUID check
 * (`bulatlz_zstd_write_frame_header`, `bulatlz_xxh64_*`).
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
#include <string.h>

#undef  XXH_NAMESPACE
#define XXH_NAMESPACE BZS_XXH_
#undef  XXH_PRIVATE_API
#define XXH_PRIVATE_API
#undef  XXH_INLINE_ALL
#define XXH_INLINE_ALL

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

#include "upstream/common/xxhash.h"

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif

#define BZS_ZSTD_MAGICNUMBER 0xFD2FB528u

static inline void bzs_put_le16(uint8_t* dst, uint16_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void bzs_put_le32(uint8_t* dst, uint32_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void bzs_put_le64(uint8_t* dst, uint64_t v)
{
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
    dst[4] = (uint8_t)((v >> 32) & 0xFFu);
    dst[5] = (uint8_t)((v >> 40) & 0xFFu);
    dst[6] = (uint8_t)((v >> 48) & 0xFFu);
    dst[7] = (uint8_t)((v >> 56) & 0xFFu);
}

size_t bzs_write_frame_header_standalone(uint32_t window_log,
                                         uint64_t pledged_src_size,
                                         bool content_checksum,
                                         uint8_t* dst,
                                         size_t dst_cap)
{
    if (window_log < BZS_MIN_WINDOW_LOG || window_log > BZS_MAX_WINDOW_LOG) {
        return 0u;
    }

    uint8_t hdr[BZS_FRAME_HEADER_MAX];
    size_t  pos = 0u;

    const bool     has_fcs        = (pledged_src_size != BZS_CONTENT_SIZE_UNKNOWN);
    const uint64_t window_size    = (uint64_t)1u << window_log;
    const uint32_t single_segment = (has_fcs && (window_size >= pledged_src_size)) ? 1u : 0u;
    const uint32_t fcs_code       = has_fcs
                                        ? (uint32_t)((pledged_src_size >= 256u)
                                                   + (pledged_src_size >= 65536u + 256u)
                                                   + (pledged_src_size > 0xFFFFFFFFULL))
                                        : 0u;
    const uint32_t checksum_flag  = content_checksum ? 1u : 0u;
    const uint8_t  fhd_byte       = (uint8_t)((checksum_flag << 2) | (single_segment << 5) | (fcs_code << 6));

    bzs_put_le32(hdr, BZS_ZSTD_MAGICNUMBER);
    pos        = 4u;
    hdr[pos++] = fhd_byte;
    if (!single_segment) {
        hdr[pos++] = (uint8_t)((window_log - (uint32_t)BZS_MIN_WINDOW_LOG) << 3);
    }

    switch (fcs_code) {
        case 0u:
            if (single_segment) {
                hdr[pos++] = (uint8_t)pledged_src_size;
            }
            break;
        case 1u:
            bzs_put_le16(hdr + pos, (uint16_t)(pledged_src_size - 256u));
            pos += 2u;
            break;
        case 2u:
            bzs_put_le32(hdr + pos, (uint32_t)pledged_src_size);
            pos += 4u;
            break;
        case 3u:
            bzs_put_le64(hdr + pos, pledged_src_size);
            pos += 8u;
            break;
        default:
            assert(0);
            break;
    }

    if (dst == NULL || pos > dst_cap) {
        return 0u;
    }
    memcpy(dst, hdr, pos);
    return pos;
}

_Static_assert(sizeof(XXH64_state_t) <= 11u * sizeof(uint64_t),
               "XXH64_state_t exceeds bulatlz_xxh64 storage");
_Static_assert(_Alignof(XXH64_state_t) <= _Alignof(uint64_t),
               "XXH64_state_t alignment exceeds uint64_t");

void bzs_xxh64_init(uint64_t state[11])
{
    XXH64_state_t s;
    if (state == NULL) {
        return;
    }
    memset(&s, 0, sizeof(s));
    (void)XXH64_reset(&s, 0u);
    memset(state, 0, 11u * sizeof(uint64_t));
    memcpy(state, &s, sizeof(s));
}

void bzs_xxh64_update(uint64_t state[11], const void* src, size_t src_size)
{
    XXH64_state_t s;
    if (state == NULL || src == NULL || src_size == 0u) {
        return;
    }
    memcpy(&s, state, sizeof(s));
    (void)XXH64_update(&s, src, src_size);
    memcpy(state, &s, sizeof(s));
}

uint64_t bzs_xxh64_digest(const uint64_t state[11])
{
    XXH64_state_t s;
    if (state == NULL) {
        return 0u;
    }
    memcpy(&s, state, sizeof(s));
    return (uint64_t)XXH64_digest(&s);
}
