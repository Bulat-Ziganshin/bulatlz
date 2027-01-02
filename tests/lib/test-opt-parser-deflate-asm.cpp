// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 DEFLATE Optimal Parser (Pass 3 & Pass 4) NASM kernel verification (--verify) and benchmark (--bench).
// Layout: bit-exact C++17 mirror + 64-bit math forward-DP reference, followed by:
//   - test_static_prices_and_slots        : static DEFLATE price tables, inv_m layout & distance slot mapping
//   - test_sizes_and_parity               : DP sizes and scalar/ASM bit-exact parity
//   - test_match_counts_per_position      : K=2/3/4/5 match count edge cases per position
//   - test_match_lengths                  : min..258 length encoding boundaries
//   - test_all_distance_slots             : full 30 DEFLATE distance slots
//   - test_non_monotonic_prices           : non-monotonic custom price tables
//   - test_renormalization_and_streaming  : 16-bit cost renormalization, OUT_STRIDE limits & multi-chunk streaming
//   - test_end_to_end_with_pass1_pass2    : Pass 1 + Pass 2 + Pass 3 pipeline parity
//   - test_fuzz                           : randomized differential fuzzing against scalar DP
//   - test_huffman_price_updates          : inter-block Huffman bit-length price feedback
//   - test_pass4_e2e_deflate_roundtrip    : Pass 4 full DEFLATE round-trip vs zlib (edges, RLE, random, matrix)
//   - run_bench()                         : manual kernel profiler (--bench)

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "lib/asm/x64_abi.h"
#include "lib/common/bits.h"
#include "lib/common/cpu_features.h"
#include "lib/common/pipeline_utils.h"
#include "lib/deflate/deflate_block_encoder.h"
#include "lib/deflate/deflate_pipeline.h"
#include "research/engine/deflate_backend_model.hpp"
#include "research/engine/encoder.hpp"
#include "research/engine/opt-parser.hpp"
#include "research/stats.hpp"

#ifdef BULATLZ_HAS_ZLIB
#include <zlib.h>
#endif

namespace {

struct TestAlignedBuf {
    bulatlz_aligned_buf buf{};
    explicit TestAlignedBuf(size_t bytes = 0u, size_t align = BULATLZ_CACHELINE_ALIGN) {
        bulatlz_aligned_buf_init(&buf);
        if (bytes > 0u) {
            const bool ok = bulatlz_aligned_buf_ensure_capacity(&buf, bytes, align, true, nullptr);
            assert(ok);
            (void)ok;
        }
    }
    ~TestAlignedBuf() { bulatlz_aligned_buf_destroy(&buf); }
    TestAlignedBuf(const TestAlignedBuf&) = delete;
    TestAlignedBuf& operator=(const TestAlignedBuf&) = delete;
    uint8_t*  u8()  { return bulatlz_aligned_buf_u8(&buf); }
    uint32_t* u32() { return bulatlz_aligned_buf_u32(&buf); }
};

struct TestMatchBuf {
    bulatlz_match_buf buf{};
    TestMatchBuf() { bulatlz_match_buf_init(&buf); }
    ~TestMatchBuf() { bulatlz_match_buf_destroy(&buf); }
    TestMatchBuf(const TestMatchBuf&) = delete;
    TestMatchBuf& operator=(const TestMatchBuf&) = delete;
    void clear() { bulatlz_match_buf_clear(&buf); }
    void append(const uint32_t* c, const uint32_t* p, const uint32_t* l, size_t n) {
        const bool ok = bulatlz_match_buf_append(&buf, c, p, l, n);
        assert(ok);
        (void)ok;
    }
    size_t          size() const { return buf.size; }
    const uint32_t* cur_data() const { return buf.cur; }
    const uint32_t* pos_data() const { return buf.pos; }
    const uint32_t* len_data() const { return buf.len; }
};

struct TestDeflateSeqBuf {
    bulatlz_deflate_seq_buf buf{};
    TestDeflateSeqBuf() { bulatlz_deflate_seq_buf_init(&buf); }
    ~TestDeflateSeqBuf() { bulatlz_deflate_seq_buf_destroy(&buf); }
    TestDeflateSeqBuf(const TestDeflateSeqBuf&) = delete;
    TestDeflateSeqBuf& operator=(const TestDeflateSeqBuf&) = delete;
};

struct TestDeflateBlockEncoder {
    bulatlz_deflate_block_encoder enc{};
    TestDeflateBlockEncoder() {
        const bool ok = bulatlz_deflate_block_encoder_init(&enc);
        assert(ok);
        (void)ok;
    }
    ~TestDeflateBlockEncoder() { bulatlz_deflate_block_encoder_destroy(&enc); }
    TestDeflateBlockEncoder(const TestDeflateBlockEncoder&) = delete;
    TestDeflateBlockEncoder& operator=(const TestDeflateBlockEncoder&) = delete;
};

struct KernelEntry {
    const char*              name;
    uint32_t                 K;
    bulatlz_opt_parser_deflate_kernel_fn fn;
};

static constexpr KernelEntry kKernels[] = {
    {"k2", 2u, &bulatlz_asm_opt_parser_deflate_k2_avx2},
    {"k3", 3u, &bulatlz_asm_opt_parser_deflate_k3_avx2},
    {"k4", 4u, &bulatlz_asm_opt_parser_deflate_k4_avx2},
    {"k5", 5u, &bulatlz_asm_opt_parser_deflate_k5_avx2},
};

struct XorShift64 {
    uint64_t s = 0x123456789ABCDEF0ULL;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    uint32_t u32() noexcept { return static_cast<uint32_t>(next()); }
    uint32_t range(uint32_t n) noexcept { return u32() % n; }
};

// Exact RFC 1951 / extended 32-bit distance slot [0..63] matching ASM formula.
inline uint32_t calc_dist_slot(uint32_t dist) noexcept {
    assert(dist >= 1u);
    const uint32_t d     = dist - 1u;
    const uint32_t lz    = bulatlz_clz32(d | 2u);
    const uint32_t ebits = 30u - lz;
    return (ebits << 1) + (d >> ebits);
}

struct MatchArrays {
    std::vector<uint32_t> cur;
    std::vector<uint32_t> pos;
    std::vector<uint32_t> len;

    void clear() {
        cur.clear();
        pos.clear();
        len.clear();
    }

    void push(uint32_t c, uint32_t p, uint32_t l) {
        cur.push_back(c);
        pos.push_back(p);
        len.push_back(l);
    }

    void append_sentinels() {
        for (uint32_t i = 0; i < BULATLZ_OPT_PARSER_SENTINEL_PAD; ++i) {
            cur.push_back(std::numeric_limits<uint32_t>::max());
            pos.push_back(std::numeric_limits<uint32_t>::max() - 1u);
            len.push_back(0u);
        }
    }
};

static constexpr size_t kMaxBatchMatches = BULATLZ_OUT_STRIDE_U32 - BULATLZ_OPT_PARSER_SENTINEL_PAD;

struct StridedMatchBuf {
    std::vector<uint32_t> data;

    StridedMatchBuf() : data(3u * BULATLZ_OUT_STRIDE_U32, 0u) {}

    uint32_t*       ptr() noexcept { return data.data(); }
    const uint32_t* ptr() const noexcept { return data.data(); }

    void pack(const MatchArrays& ma, size_t off, size_t cnt, size_t sentinel_pad = BULATLZ_OPT_PARSER_SENTINEL_PAD) {
        assert(cnt + sentinel_pad <= BULATLZ_OUT_STRIDE_U32);
        uint32_t* const cur = data.data();
        uint32_t* const pos = cur + BULATLZ_OUT_STRIDE_U32;
        uint32_t* const len = cur + 2u * BULATLZ_OUT_STRIDE_U32;
        if (cnt > 0u) {
            std::memcpy(cur, ma.cur.data() + off, cnt * sizeof(uint32_t));
            std::memcpy(pos, ma.pos.data() + off, cnt * sizeof(uint32_t));
            std::memcpy(len, ma.len.data() + off, cnt * sizeof(uint32_t));
        }
        for (size_t i = 0u; i < sentinel_pad; ++i) {
            cur[cnt + i] = std::numeric_limits<uint32_t>::max();
            pos[cnt + i] = std::numeric_limits<uint32_t>::max() - 1u;
            len[cnt + i] = 0u;
        }
    }
};

struct StridedBatch {
    uint32_t        pos_start = 0u;
    uint32_t        pos_end   = 0u;
    size_t          nmatches  = 0u;
    StridedMatchBuf buf;
};

static std::vector<StridedBatch> build_strided_batches(uint32_t start, uint32_t end,
                                                       const MatchArrays& ma, size_t nv) {
    std::vector<StridedBatch> batches;
    size_t mi = 0u;
    while (mi < nv && ma.cur[mi] < start) {
        ++mi;
    }
    if (start >= end || (nv - mi) <= kMaxBatchMatches) {
        StridedBatch b;
        b.pos_start = start;
        b.pos_end   = end;
        b.nmatches  = std::min(nv - mi, kMaxBatchMatches);
        b.buf.pack(ma, mi, b.nmatches);
        batches.push_back(std::move(b));
        return batches;
    }
    size_t mi_end = mi;
    while (mi_end < nv && ma.cur[mi_end] < end) {
        ++mi_end;
    }
    uint32_t pos = start;
    while (pos < end) {
        StridedBatch b;
        b.pos_start = pos;
        if ((mi_end - mi) <= kMaxBatchMatches) {
            b.pos_end  = end;
            b.nmatches = std::min(nv - mi, kMaxBatchMatches);
            b.buf.pack(ma, mi, b.nmatches);
            mi  = mi_end;
            pos = end;
        } else {
            size_t         cut     = mi + kMaxBatchMatches;
            const uint32_t cut_pos = ma.cur[cut];
            while (cut > mi && ma.cur[cut - 1u] >= cut_pos) {
                --cut;
            }
            assert(cut_pos > pos && cut > mi);
            b.pos_end  = cut_pos;
            b.nmatches = cut - mi;
            b.buf.pack(ma, mi, b.nmatches);
            mi  = cut;
            pos = cut_pos;
        }
        batches.push_back(std::move(b));
    }
    return batches;
}

// Holds 8 live 64-bit sentinels across indirect kernel calls to catch callee-saved GPR clobbers (Win64 & SysV).
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint64_t call_kernel_checked(bulatlz_opt_parser_deflate_kernel_fn fn, bulatlz_opt_parser_ctx* ctx) noexcept {
    volatile uint64_t k[8] = {
        0x1122334455667788ULL, 0x2233445566778899ULL,
        0x33445566778899AAULL, 0x445566778899AABBULL,
        0x5566778899AABBCCULL, 0x66778899AABBCCDDULL,
        0x778899AABBCCDDEEULL, 0x8899AABBCCDDEEFFULL,
    };
    const uint64_t a0 = k[0], a1 = k[1], a2 = k[2], a3 = k[3];
    const uint64_t a4 = k[4], a5 = k[5], a6 = k[6], a7 = k[7];
    const uint64_t res = fn(ctx);
    const uint64_t diff = (a0 ^ k[0]) | (a1 ^ k[1]) | (a2 ^ k[2]) | (a3 ^ k[3])
                        | (a4 ^ k[4]) | (a5 ^ k[5]) | (a6 ^ k[6]) | (a7 ^ k[7]);
    if (diff != 0u) {
        std::fprintf(stderr, "[FAIL] callee-saved GPR clobber detected (diff=0x%llX)\n",
                     static_cast<unsigned long long>(diff));
        std::abort();
    }
    return res;
}

static void verify_deflate_inv_m(const bulatlz_opt_parser_prices& prices) {
    for (uint32_t i = 0u; i < BULATLZ_OPT_PARSER_INV_M_LEAD * 16u; ++i) {
        assert(prices.inv_m[i] == 0xFFFFu);
    }
    for (uint32_t L = 0u; L <= BULATLZ_OPT_PARSER_MAX_LEN; ++L) {
        const uint16_t* const r0 = prices.inv_m + static_cast<size_t>(L + BULATLZ_OPT_PARSER_INV_M_LEAD) * 16u;
        const uint16_t* const r1 = prices.inv_m + static_cast<size_t>(L) * 16u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            assert(r0[j]      == ((1u + j <= L) ? 0x0000u : 0xFFFFu));
            assert(r0[j + 8u] == ((17u + j <= L) ? 0x0000u : 0xFFFFu));
            assert(r1[j]      == ((9u + j <= L) ? 0x0000u : 0xFFFFu));
            assert(r1[j + 8u] == ((25u + j <= L) ? 0x0000u : 0xFFFFu));
        }
    }
}

// =============================================================================
// 1. Bit-exact C++17 reference mirroring `opt-parser-deflate.asm`
// =============================================================================
static void renorm_ref(bulatlz_opt_parser_ctx& ctx) noexcept {
    uint32_t min_dp = BULATLZ_OPT_PARSER_INF32;
    for (uint32_t i = 0; i < 32u; ++i) {
        min_dp = std::min(min_dp, ctx.dp[i]);
    }
    const uint32_t min_aligned = min_dp & ~31u;
    ctx.cost_base += static_cast<uint64_t>(min_aligned >> 5);
    for (uint32_t i = 0; i < 32u; ++i) {
        if (ctx.dp[i] != BULATLZ_OPT_PARSER_INF32) {
            ctx.dp[i] -= min_aligned;
        }
    }
}

static uint64_t opt_parser_deflate_ref_exact(bulatlz_opt_parser_ctx* ctx) noexcept {
    assert(ctx != nullptr);
    if (ctx->pos_start >= ctx->pos_end) {
        return ctx->cost_base + static_cast<uint64_t>(ctx->dp[0] >> 5);
    }

    // Unpack linear view from Modulo-2 interleaved dp[32]
    uint32_t lin_dp[32];
    for (uint32_t o = 0; o < 32u; ++o) {
        lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
    }

    uint32_t lin_len_packed[32];
    for (uint32_t k = 0; k < 32u; ++k) {
        lin_len_packed[k] = ctx->prices->len_packed[bulatlz_opt_parser_dp_slot(k)];
    }

    const uint32_t* const match_cur = ctx->matches;
    const uint32_t* const match_pos = ctx->matches + BULATLZ_OUT_STRIDE_U32;
    const uint32_t* const match_len = ctx->matches + 2u * BULATLZ_OUT_STRIDE_U32;

    uint32_t idx        = ctx->match_idx;
    uint32_t pos        = ctx->pos_start;
    const uint32_t end  = ctx->pos_end;

    while (pos < end) {
        const uint32_t chunk_end = (end - pos > BULATLZ_OPT_PARSER_RENORM_CHUNK)
                                       ? (pos + BULATLZ_OPT_PARSER_RENORM_CHUNK)
                                       : end;
        for (; pos < chunk_end; ++pos) {
            uint16_t d16[32];
            std::fill_n(d16, 32u, uint16_t{0xFFFFu});

            while (match_cur[idx] == pos) {
                const uint32_t dist = match_cur[idx] - match_pos[idx];
                const uint32_t slot = calc_dist_slot(dist);
                const uint16_t dp16 = ctx->prices->dist_prices[slot];
                const uint32_t mlen = std::min<uint32_t>(match_len[idx], BULATLZ_OPT_PARSER_MAX_LEN);
                for (uint32_t l = 1u; l <= mlen; ++l) {
                    d16[l - 1u] = std::min(d16[l - 1u], dp16);
                }
                ++idx;
            }

            if (ctx->best_len != nullptr) {
                ctx->best_len[pos - ctx->pos_start] = static_cast<uint8_t>(lin_dp[0]);
            }
            const uint32_t base = lin_dp[0] & ~31u;
            uint32_t next_dp[32];
            for (uint32_t k = 0; k < 32u; ++k) {
                const uint32_t old_val = (k + 1u < 32u) ? lin_dp[k + 1u] : BULATLZ_OPT_PARSER_INF32;
                uint32_t c             = 0u;
                if (k == 0u) {
                    c = ctx->prices->lit_prices[ctx->src[pos]];
                } else {
                    const int32_t signed_d = static_cast<int16_t>(d16[k]);
                    const uint32_t dist32  = (static_cast<uint32_t>(signed_d * 32)) & 0x1FFFFFFFu;
                    c = dist32 + lin_len_packed[k];
                }
                next_dp[k] = std::min(old_val, base + c);
            }
            std::memcpy(lin_dp, next_dp, sizeof(lin_dp));
        }

        for (uint32_t o = 0; o < 32u; ++o) {
            ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o];
        }
        renorm_ref(*ctx);
        for (uint32_t o = 0; o < 32u; ++o) {
            lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
        }
    }

    ctx->match_idx = idx;
    return ctx->cost_base + static_cast<uint64_t>(ctx->dp[0] >> 5);
}

// =============================================================================
// 2. Independent 64-bit mathematical forward DP reference
// =============================================================================
static uint64_t opt_parser_ref_u64(const uint8_t* src, uint32_t start, uint32_t end,
                                   const MatchArrays& ma, const bulatlz_opt_parser_prices& prices,
                                   uint32_t min_match_len) {
    if (start >= end) {
        return 0u;
    }
    constexpr uint64_t INF64 = std::numeric_limits<uint64_t>::max() / 4u;
    const uint32_t n         = end - start;
    std::vector<uint64_t> dp(static_cast<size_t>(n) + BULATLZ_OPT_PARSER_MAX_LEN + 1u, INF64);
    dp[0] = 0u;

    uint32_t len_price[BULATLZ_OPT_PARSER_MAX_LEN + 1]{};
    for (uint32_t l = 1u; l <= BULATLZ_OPT_PARSER_MAX_LEN; ++l) {
        len_price[l] = prices.len_packed[bulatlz_opt_parser_dp_slot(l - 1u)] >> 5;
    }

    size_t idx = 0;
    while (idx < ma.cur.size() && ma.cur[idx] < start) {
        ++idx;
    }

    for (uint32_t pos = start; pos < end; ++pos) {
        const uint32_t off      = pos - start;
        const uint64_t cur_cost = dp[off];

        // Literal edge
        const uint64_t lit_cost = cur_cost + static_cast<uint64_t>(prices.lit_prices[src[pos]] >> 5);
        if (lit_cost < dp[off + 1u]) {
            dp[off + 1u] = lit_cost;
        }

        // All matches at pos (clamped to <= 32, only lengths >= min_match_len)
        while (idx < ma.cur.size() && ma.cur[idx] == pos) {
            const uint32_t dist  = ma.cur[idx] - ma.pos[idx];
            const uint32_t slot  = calc_dist_slot(dist);
            const uint64_t dcost = cur_cost + static_cast<uint64_t>(prices.dist_prices[slot]);
            const uint32_t mlen  = std::min<uint32_t>(ma.len[idx], BULATLZ_OPT_PARSER_MAX_LEN);
            for (uint32_t l = std::max(min_match_len, 2u); l <= mlen; ++l) {
                const uint64_t c = dcost + static_cast<uint64_t>(len_price[l]);
                if (c < dp[off + l]) {
                    dp[off + l] = c;
                }
            }
            ++idx;
        }
    }

    return dp[n];
}

// Fixed RFC 1951 static price model compatible with lz::engine::OptimalParser
class FixedStaticDeflateModel {
public:
    void init_from(const bulatlz_opt_parser_prices& prices, uint32_t min_match_len) noexcept {
        prices_        = prices;
        min_match_len_ = min_match_len;
        total_price_   = 0u;
    }

    inline uint32_t lit_price(uint8_t b) const noexcept {
        return prices_.lit_prices[b] >> 5;
    }

    inline uint32_t dist_price(uint32_t dist) const noexcept {
        return prices_.dist_prices[calc_dist_slot(dist)];
    }

    inline uint32_t len_price(uint32_t len) const noexcept {
        assert(len >= min_match_len_ && len <= BULATLZ_OPT_PARSER_MAX_LEN);
        return prices_.len_packed[bulatlz_opt_parser_dp_slot(len - 1u)] >> 5;
    }

    inline void on_literal(uint8_t b) noexcept { total_price_ += lit_price(b); }
    inline void on_match(uint32_t len, uint32_t dist) noexcept {
        total_price_ += static_cast<uint64_t>(dist_price(dist)) + len_price(len);
    }
    void begin_block(const uint8_t*, uint32_t) noexcept {}
    void end_block(bool) noexcept {}
    void encode_empty_stream() noexcept {}

    uint64_t total_price() const noexcept { return total_price_; }

private:
    bulatlz_opt_parser_prices prices_{};
    uint32_t        min_match_len_ = 4u;
    uint64_t        total_price_   = 0u;
};

// Helper: verify ASM (all K=3,4,5) against bit-exact ref AND optional u64 ref
static int g_pass = 0;
static int g_fail = 0;

static void check_case(const char* label,
                       const uint8_t* src,
                       uint32_t start,
                       uint32_t end,
                       const MatchArrays& ma_with_sentinels,
                       size_t num_valid_matches,
                       const bulatlz_opt_parser_prices& prices,
                       uint32_t min_match_len,
                       bool check_u64 = true) {
    const uint32_t n = (end > start) ? (end - start) : 0u;
    const std::vector<StridedBatch> batches = build_strided_batches(start, end, ma_with_sentinels, num_valid_matches);
    std::vector<uint8_t> ref_bl(n, 0xA5u);

    bulatlz_opt_parser_ctx ref_ctx{};
    ref_ctx.src    = src;
    ref_ctx.prices = &prices;
    bulatlz_reset_opt_parser_deflate_block(&ref_ctx);

    uint64_t ref_cost = 0u;
    for (const StridedBatch& b : batches) {
        ref_ctx.matches   = b.buf.ptr();
        ref_ctx.pos_start = b.pos_start;
        ref_ctx.pos_end   = b.pos_end;
        ref_ctx.match_idx = 0u;
        ref_ctx.best_len  = (n > 0u) ? (ref_bl.data() + (b.pos_start - start)) : nullptr;
        ref_cost          = opt_parser_deflate_ref_exact(&ref_ctx);
    }

    if (check_u64) {
        MatchArrays plain;
        plain.cur.assign(ma_with_sentinels.cur.begin(), ma_with_sentinels.cur.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.pos.assign(ma_with_sentinels.pos.begin(), ma_with_sentinels.pos.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.len.assign(ma_with_sentinels.len.begin(), ma_with_sentinels.len.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        const uint64_t u64_cost = opt_parser_ref_u64(src, start, end, plain, prices, min_match_len);
        if (ref_cost != u64_cost) {
            std::fprintf(stderr, "[FAIL] %s: ref_exact=%llu != ref_u64=%llu\n",
                         label,
                         static_cast<unsigned long long>(ref_cost),
                         static_cast<unsigned long long>(u64_cost));
            ++g_fail;
            return;
        }
    }

    for (const KernelEntry& ke : kKernels) {
        std::vector<uint8_t> asm_bl(n, 0x5Au);
        bulatlz_opt_parser_ctx asm_ctx{};
        asm_ctx.src    = src;
        asm_ctx.prices = &prices;
        bulatlz_reset_opt_parser_deflate_block(&asm_ctx);

        uint64_t asm_cost = 0u;
        for (const StridedBatch& b : batches) {
            asm_ctx.matches   = b.buf.ptr();
            asm_ctx.pos_start = b.pos_start;
            asm_ctx.pos_end   = b.pos_end;
            asm_ctx.match_idx = 0u;
            asm_ctx.best_len  = (n > 0u) ? (asm_bl.data() + (b.pos_start - start)) : nullptr;
            asm_cost          = call_kernel_checked(ke.fn, &asm_ctx);
        }

        bool bl_ok = (n == 0u) || (std::memcmp(asm_bl.data(), ref_bl.data(), n) == 0);

        bool ok = (asm_cost == ref_cost)
               && (asm_ctx.cost_base == ref_ctx.cost_base)
               && (asm_ctx.match_idx == ref_ctx.match_idx)
               && (std::memcmp(asm_ctx.dp, ref_ctx.dp, sizeof(ref_ctx.dp)) == 0)
               && bl_ok;

        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] %s (%s): cost=%llu(ref %llu) base=%llu(ref %llu) idx=%u(ref %u) bl_ok=%d\n",
                         label, ke.name,
                         static_cast<unsigned long long>(asm_cost),
                         static_cast<unsigned long long>(ref_cost),
                         static_cast<unsigned long long>(asm_ctx.cost_base),
                         static_cast<unsigned long long>(ref_ctx.cost_base),
                         asm_ctx.match_idx, ref_ctx.match_idx,
                         bl_ok ? 1 : 0);
            for (uint32_t i = 0; i < 32u; ++i) {
                if (asm_ctx.dp[i] != ref_ctx.dp[i]) {
                    std::fprintf(stderr, "       dp[%u]: asm=0x%08X (cost=%u, len=%u) ref=0x%08X (cost=%u, len=%u)\n",
                                 i, asm_ctx.dp[i], asm_ctx.dp[i] >> 5, (asm_ctx.dp[i] & 31u) + 1u,
                                 ref_ctx.dp[i], ref_ctx.dp[i] >> 5, (ref_ctx.dp[i] & 31u) + 1u);
                }
            }
            if (!bl_ok) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (asm_bl[i] != ref_bl[i]) {
                        std::fprintf(stderr, "       best_len[%u]: asm=0x%02X (len=%u) ref=0x%02X (len=%u)\n",
                                     i, asm_bl[i], (asm_bl[i] & 31u) + 1u,
                                     ref_bl[i], (ref_bl[i] & 31u) + 1u);
                        break;
                    }
                }
            }
            ++g_fail;
        } else {
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 1: Static price table & dist_slot verification against C++ models
// =============================================================================
static void test_static_prices_and_slots() {
    // Verify calc_dist_slot matches lz::engine::DeflatePriceModel::get_dist_slot across all boundaries
    const uint32_t test_dists[] = {
        1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 13u, 16u, 17u,
        24u, 25u, 32u, 33u, 255u, 256u, 257u, 512u, 513u,
        16384u, 16385u, 24576u, 24577u, 32767u, 32768u, 32769u,
        65535u, 65536u, 65537u, (1u << 20), (1u << 24), (1u << 30),
        0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu
    };
    for (uint32_t d : test_dists) {
        const uint32_t s1 = calc_dist_slot(d);
        const uint32_t s2 = lz::engine::DeflatePriceModel::get_dist_slot(d);
        assert(s1 == s2);
        assert(s1 < 64u);
        if (d <= BDF_MAX_MATCH_OFFSET) {
            assert(s1 == bdf_get_offset_slot(d));
        }
    }

    // Bit-exact match against DeflateBackendModel::init_static_prices()
    std::vector<uint8_t> dummy_out(256u);
    lz::engine::DeflateBackendModel backend;
    backend.init(1024u, dummy_out.data(), dummy_out.size());

    bulatlz_opt_parser_prices prices{};
    std::memset(&prices, 0xAA, sizeof(prices));
    bulatlz_init_deflate_static_prices(&prices, 3u);
    verify_deflate_inv_m(prices);

    bulatlz_opt_parser_prices direct_inv{};
    std::memset(&direct_inv, 0x55, sizeof(direct_inv));
    bulatlz_init_opt_parser_deflate_inv_m(&direct_inv);
    verify_deflate_inv_m(direct_inv);

    for (uint32_t b = 0; b < 256u; ++b) {
        assert((prices.lit_prices[b] >> 5) == backend.lit_price(static_cast<uint8_t>(b)));
        assert((prices.lit_prices[b] & 31u) == 0u);
    }
    for (uint32_t len = 3u; len <= 32u; ++len) {
        const uint32_t packed = prices.len_packed[bulatlz_opt_parser_dp_slot(len - 1u)];
        assert((packed >> 5) == backend.len_price(len));
        assert((packed & 31u) == len - 1u);
    }
    for (uint32_t dist = 1u; dist <= 32768u; ++dist) {
        const uint32_t slot = calc_dist_slot(dist);
        assert(static_cast<uint32_t>(prices.dist_prices[slot]) == backend.dist_price(dist));
    }
    ++g_pass;
}

// =============================================================================
// Test 2: Empty, small, odd/even position counts (0..65)
// =============================================================================
static void test_sizes_and_parity() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 4u);

    std::vector<uint8_t> src(128u);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
    }

    const uint32_t sizes[] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u};
    for (uint32_t n : sizes) {
        MatchArrays ma;
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "empty_matches_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, 0u, prices, 4u);
    }

    // With sparse matches including on pos=0? No, matches only for pos >= 1
    for (uint32_t n : sizes) {
        MatchArrays ma;
        for (uint32_t p = 1u; p < n; p += 3u) {
            ma.push(p, p - 1u, 4u + (p % 11u));
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "sparse_matches_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, 4u);
    }
}

// =============================================================================
// Test 3: Per-position match count sweep (0..32 matches on even, odd, and tail positions)
// =============================================================================
static void test_match_counts_per_position() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);

    std::vector<uint8_t> src(256u);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 19u + 7u) & 0xFFu);
    }

    const uint32_t counts[]   = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 32u};
    const uint32_t test_pos[] = {40u, 41u, 64u}; // even (step 0), odd (step 1), and odd tail (n=65 -> pos=64)

    for (uint32_t target_pos : test_pos) {
        const uint32_t n = (target_pos == 64u) ? 65u : 80u;
        for (uint32_t cnt : counts) {
            MatchArrays ma;
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + m;
                const uint32_t len  = 3u + m; // goes past 32 when cnt == 32!
                ma.push(target_pos, target_pos - dist, len);
            }
            // Add a trailing match on a later position when target_pos + 2 < n
            if (target_pos + 2u < n) {
                ma.push(target_pos + 2u, target_pos, 5u);
            }
            const size_t nv = ma.cur.size();
            ma.append_sentinels();
            char label[80];
            std::snprintf(label, sizeof(label), "match_cnt=%u_at_pos=%u_n=%u", cnt, target_pos, n);
            check_case(label, src.data(), 0u, n, ma, nv, prices, 3u);
        }
    }
}

// =============================================================================
// Test 4: Match length boundaries (every inv_M / d16 lane + len > 32 clamping)
// =============================================================================
static void test_match_lengths() {
    std::vector<uint8_t> src(128u, 0xAAu); // 9-bit literals (2304 units) so matches beat literals

    const uint32_t min_lens[] = {3u, 4u, 5u};
    const uint32_t lens[]     = {
        1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 15u, 16u, 17u,
        18u, 19u, 23u, 24u, 25u, 30u, 31u, 32u, 33u, 34u, 48u, 64u, 128u, 258u
    };

    for (uint32_t min_l : min_lens) {
        bulatlz_opt_parser_prices prices{};
        bulatlz_init_deflate_static_prices(&prices, min_l);

        for (uint32_t mlen : lens) {
            MatchArrays ma;
            ma.push(10u, 9u, mlen);
            ma.push(11u, 8u, mlen);
            const size_t nv = ma.cur.size();
            ma.append_sentinels();

            char label[80];
            std::snprintf(label, sizeof(label), "min_l=%u_mlen=%u", min_l, mlen);
            check_case(label, src.data(), 0u, 64u, ma, nv, prices, min_l);
        }
    }
}

// =============================================================================
// Test 5: All 64 distance slots (exact boundaries up to 0xFFFFFFFF)
// =============================================================================
static void test_all_distance_slots() {
    // Assign a unique small price to every distance slot 0..63 so any miscomputed slot mismatches!
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    for (uint32_t s = 0; s < 64u; ++s) {
        prices.dist_prices[s] = static_cast<uint16_t>(100u + s * 37u);
    }

    // Build boundary distances covering every single slot 0..63
    std::vector<uint32_t> dists = {1u, 2u, 3u, 4u};
    for (uint32_t b = 2u; b <= 31u; ++b) {
        const uint64_t p2 = uint64_t{1} << b;
        dists.push_back(static_cast<uint32_t>(p2));          // last of previous slot
        dists.push_back(static_cast<uint32_t>(p2 + 1u));     // first of even slot
        const uint64_t mid = p2 + (p2 >> 1);
        dists.push_back(static_cast<uint32_t>(mid));         // last of even slot
        dists.push_back(static_cast<uint32_t>(mid + 1u));    // first of odd slot
    }
    dists.push_back(0xFFFFFFFFu);

    // Virtual positions near 0xFFFFFF00 (using pos_start = base, src pointer adjusted so src[pos] is valid!)
    // We test each distance at a small synthetic offset where match_cur = 0xFFFFFF00u - 10 + i
    // and src_base = buf.data() - start_pos (so buf[0..63] is read cleanly).
    std::vector<uint8_t> buf(64u, 0xFFu);
    for (uint32_t dist : dists) {
        // Choose start_pos >= dist so match_pos = start_pos - dist >= 0 without wrapping
        const uint32_t cur_pos   = (dist == 0xFFFFFFFFu) ? 0xFFFFFFF0u : std::max<uint32_t>(dist, 16u);
        if (dist > cur_pos) {
            // For dist == 0xFFFFFFFFu, test directly via cur_pos = 0xFFFFFFFEu? Not possible since pos_end <= 0xFFFFFFFEu
            // Use dist = 0xFFFFFFFDu (slot 63) at cur_pos = 0xFFFFFFFDu, end = 0xFFFFFFFEu!
            continue;
        }
        const uint32_t pos_start = cur_pos;
        const uint32_t pos_end   = (cur_pos <= 0xFFFFFFEEu) ? (cur_pos + 16u) : 0xFFFFFFFEu;
        const uint8_t* fake_src  = buf.data() - static_cast<ptrdiff_t>(pos_start);

        MatchArrays ma;
        ma.push(cur_pos, cur_pos - dist, 8u);
        ma.append_sentinels();

        char label[80];
        std::snprintf(label, sizeof(label), "dist_slot_d=%u_slot=%u", dist, calc_dist_slot(dist));
        check_case(label, fake_src, pos_start, pos_end, ma, 1u, prices, 3u);
    }

    // Explicitly test slot 63 near uint32_t max (dist = 0xFFFFFFF0u -> slot 63)
    {
        const uint32_t dist      = 0xFFFFFFF0u;
        const uint32_t pos_start = 0xFFFFFFF0u;
        const uint32_t pos_end   = 0xFFFFFFFEu;
        const uint8_t* fake_src  = buf.data() - static_cast<ptrdiff_t>(pos_start);
        MatchArrays ma;
        ma.push(pos_start, 0u, 8u);
        ma.append_sentinels();
        assert(calc_dist_slot(dist) == 63u);
        check_case("dist_slot_63_high_u32", fake_src, pos_start, pos_end, ma, 1u, prices, 3u);
    }
}

// =============================================================================
// Test 6: Non-monotonic distance prices (vpminuw exact minimum)
// =============================================================================
static void test_non_monotonic_prices() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    // Deliberately make farther slots CHEAPER than nearer slots!
    prices.dist_prices[0]  = 4000u; // dist 1 (expensive)
    prices.dist_prices[4]  = 2500u; // dist 5..6
    prices.dist_prices[10] = 600u;  // dist 33..48 (very cheap!)
    prices.dist_prices[14] = 1200u; // dist 129..192
    prices.dist_prices[18] = 300u;  // dist 513..768 (cheapest of all!)

    std::vector<uint8_t> src(1024u, 0xCCu);
    MatchArrays ma;
    // Ascending len order at pos 800 (6 matches -> exercises inline + .slow_extra!)
    ma.push(800u, 800u - 1u,   4u);
    ma.push(800u, 800u - 5u,   6u);
    ma.push(800u, 800u - 40u,  10u);
    ma.push(800u, 800u - 150u, 15u);
    ma.push(800u, 800u - 600u, 22u);
    ma.push(800u, 800u - 700u, 35u);
    const size_t nv = ma.cur.size();
    ma.append_sentinels();

    check_case("non_monotonic_dist_prices", src.data(), 768u, 864u, ma, nv, prices, 3u);
}

// =============================================================================
// Test 7: Streaming chunk boundaries & renormalization stress test (>100k pos)
// =============================================================================
static void test_renormalization_and_streaming() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 4u);

    // Exact chunk multiples around BULATLZ_OPT_PARSER_RENORM_CHUNK = 4096
    const uint32_t chunk_sizes[] = {4095u, 4096u, 4097u, 8191u, 8192u, 8193u};
    XorShift64 rng(0xCAFEBABE12345678ULL);

    for (uint32_t n : chunk_sizes) {
        std::vector<uint8_t> src(n);
        for (uint32_t i = 0; i < n; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }
        MatchArrays ma;
        for (uint32_t p = 16u; p < n; ++p) {
            if ((rng.u32() & 7u) == 0u) {
                const uint32_t cnt = 1u + (rng.u32() % 5u);
                for (uint32_t m = 0; m < cnt; ++m) {
                    const uint32_t dist = 1u + (rng.u32() % std::min<uint32_t>(p, 1024u));
                    const uint32_t len  = 4u + m * 5u;
                    ma.push(p, p - dist, len);
                }
            }
        }
        const size_t nv = ma.cur.size();
        assert(nv <= kMaxBatchMatches);
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "renorm_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, 4u);
    }

    // Exact OUT_STRIDE capacity boundary: 16400-(K+1) valid matches + (K+1) sentinels flush against +65600B pos plane
    {
        constexpr uint32_t kCapN = 4500u;
        std::vector<uint8_t> src(kCapN);
        for (uint32_t i = 0u; i < kCapN; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }
        for (const KernelEntry& ke : kKernels) {
            const size_t sentinel_pad = static_cast<size_t>(ke.K) + 1u;
            const size_t max_valid    = BULATLZ_OUT_STRIDE_U32 - sentinel_pad;
            MatchArrays  ma;
            for (size_t i = 0u; i < max_valid; ++i) {
                const uint32_t p    = 32u + static_cast<uint32_t>(i / 4u);
                const uint32_t dist = 1u + static_cast<uint32_t>(i % 31u);
                const uint32_t len  = 4u + static_cast<uint32_t>(i % 29u);
                ma.push(p, p - dist, len);
            }
            StridedMatchBuf smb;
            smb.pack(ma, 0u, max_valid, sentinel_pad);
            std::vector<uint8_t> ref_bl(kCapN, 0xA5u), asm_bl(kCapN, 0x5Au);
            bulatlz_opt_parser_ctx rctx{}, actx{};
            rctx.src = src.data(); rctx.matches = smb.ptr(); rctx.prices = &prices;
            rctx.pos_start = 0u; rctx.pos_end = kCapN; rctx.best_len = ref_bl.data();
            bulatlz_reset_opt_parser_deflate_block(&rctx);
            actx = rctx; actx.best_len = asm_bl.data();
            const uint64_t rcost = opt_parser_deflate_ref_exact(&rctx);
            const uint64_t acost = call_kernel_checked(ke.fn, &actx);
            const uint64_t ucost = opt_parser_ref_u64(src.data(), 0u, kCapN, ma, prices, 4u);
            assert(acost == rcost && rcost == ucost && actx.match_idx == max_valid && ref_bl == asm_bl);
            assert(std::memcmp(actx.dp, rctx.dp, sizeof(rctx.dp)) == 0);
            ++g_pass;
        }
    }

    // Large 100,000-byte single call vs random chunk splits vs 64-bit reference
    constexpr uint32_t N = 100000u;
    std::vector<uint8_t> src(N);
    for (uint32_t i = 0; i < N; ++i) {
        src[i] = static_cast<uint8_t>(144u + (rng.u32() % 112u)); // 9-bit literals for high cost growth
    }
    MatchArrays ma;
    for (uint32_t p = 32u; p < N; ++p) {
        if ((rng.u32() & 63u) == 0u) {
            const uint32_t cnt = 1u + (rng.u32() % 5u);
            if (ma.cur.size() + cnt > kMaxBatchMatches) {
                break;
            }
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + (rng.u32() % std::min<uint32_t>(p, 32768u));
                const uint32_t len  = 4u + (rng.u32() % 40u);
                ma.push(p, p - dist, len);
            }
        }
    }
    const size_t nv = ma.cur.size();
    assert(nv <= kMaxBatchMatches);
    StridedMatchBuf smb;
    smb.pack(ma, 0u, nv);

    const uint64_t u64_cost = opt_parser_ref_u64(src.data(), 0u, N, ma, prices, 4u);

    for (const KernelEntry& ke : kKernels) {
        std::vector<uint8_t> single_bl(N, 0xCCu);
        std::vector<uint8_t> stream_bl(N, 0x33u);

        // Single-shot 100k call
        bulatlz_opt_parser_ctx single{};
        single.src       = src.data();
        single.matches   = smb.ptr();
        single.prices    = &prices;
        single.pos_start = 0u;
        single.pos_end   = N;
        single.match_idx = 0u;
        single.best_len  = single_bl.data();
        bulatlz_reset_opt_parser_deflate_block(&single);
        const uint64_t single_cost = call_kernel_checked(ke.fn, &single);

        // Chunked streaming call with odd/even/tiny/large chunks
        bulatlz_opt_parser_ctx stream{};
        stream.src       = src.data();
        stream.matches   = smb.ptr();
        stream.prices    = &prices;
        stream.match_idx = 0u;
        bulatlz_reset_opt_parser_deflate_block(&stream);

        const uint32_t steps[] = {1u, 2u, 3u, 7u, 17u, 31u, 32u, 33u, 100u, 4095u, 4096u, 4097u, 5133u};
        uint32_t pos           = 0u;
        size_t si              = 0u;
        uint64_t stream_cost   = 0u;
        while (pos < N) {
            const uint32_t step = steps[si++ % (sizeof(steps) / sizeof(steps[0]))];
            const uint32_t nxt  = std::min<uint32_t>(pos + step, N);
            stream.pos_start    = pos;
            stream.pos_end      = nxt;
            stream.best_len     = stream_bl.data() + pos;
            stream_cost         = call_kernel_checked(ke.fn, &stream);
            pos                 = nxt;
        }

        // Note: low 5 bits of best_len_raw are invariant across chunking/renormalization
        // (bits 5..7 hold low 3 bits of renormalized relative cost, which depend on renorm boundaries).
        bool bl_ok = true;
        for (uint32_t i = 0; i < N; ++i) {
            if ((single_bl[i] & 31u) != (stream_bl[i] & 31u)) {
                bl_ok = false;
                break;
            }
        }

        const bool ok = (single_cost == u64_cost)
                     && (stream_cost == u64_cost)
                     && (single.match_idx == nv)
                     && (stream.match_idx == nv)
                     && (single.cost_base == stream.cost_base)
                     && (std::memcmp(single.dp, stream.dp, sizeof(single.dp)) == 0)
                     && bl_ok;
        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] renorm_100k (%s): single=%llu stream=%llu u64=%llu idx=%u/%u/%zu\n",
                         ke.name,
                         static_cast<unsigned long long>(single_cost),
                         static_cast<unsigned long long>(stream_cost),
                         static_cast<unsigned long long>(u64_cost),
                         single.match_idx, stream.match_idx, nv);
            ++g_fail;
        } else {
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 8: End-to-end ASM Pass 1 + Pass 2 + ASM OptParser vs lz::engine::OptimalParser
// =============================================================================
static void test_end_to_end_with_pass1_pass2() {
    struct E2ECfg {
        const char*   name;
        bulatlz_pass1_kernel_fn p1;
        bulatlz_pass2_kernel_fn p2;
        uint32_t      N;
        uint32_t      W;
        uint32_t      M;
        uint32_t      dictsize;
        uint32_t      hb;
        uint32_t      block_size;
    };

    const E2ECfg cfgs[] = {
        {"l4_w8_m32_b128k",  &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 8u,  32u, 32768u, 11u, 128u << 10},
        {"l4_w16_m32_b4k",   &bulatlz_asm_opt_mf_pass1_l4_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 16u, 32u, 32768u, 10u, 4096u},
        {"l5_w8_m64_b8192",  &bulatlz_asm_opt_mf_pass1_l5_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m64_avx2, 5u, 8u,  64u, 65536u, 11u, 8192u},
        {"l5_w16_m32_b100b", &bulatlz_asm_opt_mf_pass1_l5_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 5u, 16u, 32u, 65536u, 10u, 100u},
        {"l4_w8_m32_b1b",    &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 8u,  32u, 32768u, 11u, 1u},
    };

    // Build synthetic realistic+repetitive input (40,000 bytes + overrun)
    constexpr uint32_t kSize    = 40000u;
    constexpr uint32_t kMaxLen  = 258u;
    constexpr uint32_t kOverrun = kMaxLen + 128u;
    std::vector<uint8_t> buf(kSize + kOverrun);
    XorShift64 rng(0x9E3779B97F4A7C15ULL);
    const char* phrases[] = {
        "the quick brown fox jumps over the lazy dog. ",
        "optimal lz parsing with avx2 vectorization and branchless masking! ",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "0123456789abcdef0123456789abcdef"
    };
    uint32_t w = 0;
    while (w < kSize) {
        if ((rng.u32() & 3u) == 0u) {
            const char* ph  = phrases[rng.range(4u)];
            const size_t pl = std::strlen(ph);
            const size_t cp = std::min<size_t>(pl, kSize - w);
            std::memcpy(buf.data() + w, ph, cp);
            w += static_cast<uint32_t>(cp);
        } else {
            buf[w++] = static_cast<uint8_t>(rng.u32());
        }
    }
    for (uint32_t i = kSize; i < kSize + kOverrun; ++i) {
        buf[i] = static_cast<uint8_t>(i * 37u);
    }

    for (const E2ECfg& c : cfgs) {
        const uint32_t test_size = (c.block_size == 1u) ? 500u : kSize;
        const uint32_t limit     = (test_size > c.M) ? (test_size - c.M) : 0u;
        const uint32_t shift     = ((c.N == 4u) ? 32u : 64u) - c.hb - ((c.W == 8u) ? 3u : 4u);
        const size_t table_bytes = (size_t{1} << c.hb) * 8u * c.W;

        TestAlignedBuf hashtable(table_bytes);
        TestAlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t));
        TestAlignedBuf candidates(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
        TestAlignedBuf matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
        TestAlignedBuf lut(4096u);
        bulatlz_build_pass1_lut(lut.u8());

        uint32_t* const cm = candidates.u32();
        uint32_t* const cc = candidates.u32() + BULATLZ_CAND_STRIDE_U32;
        cc[-1]             = std::numeric_limits<uint32_t>::max();

        // Collect all Pass 2 matches across the buffer for reference OptimalParser
        MatchArrays all_matches;
        {
            uint32_t cur = 1u;
            while (cur < limit) {
                uint32_t batch_end = std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit);
                if (c.N == 4u && cur < c.dictsize && batch_end > c.dictsize) {
                    batch_end = c.dictsize;
                }
                bulatlz_pass1_ctx c1{};
                c1.src      = buf.data();
                c1.table    = hashtable.u8();
                c1.hbuf     = hbuf.u32();
                c1.cand     = candidates.u32();
                c1.lut      = lut.u8();
                c1.cur      = cur;
                c1.end      = batch_end;
                c1.cap      = BULATLZ_BATCH_CAND_CAP;
                c1.shift    = shift;
                c1.dictsize = c.dictsize;

                const size_t n = c.p1(&c1);
                cur            = c1.cur;
                if (n > 0u) {
                    std::memset(cm + n, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));
                    bulatlz_pass2_ctx c2{};
                    c2.src           = buf.data();
                    c2.cand          = candidates.u32();
                    c2.out           = matches.u32();
                    c2.ncand         = static_cast<uint32_t>(n);
                    c2.end           = test_size;
                    c2.max_match_len = kMaxLen;
                    c2.min_match_len = c.N;
                    const size_t nout = c.p2(&c2);

                    const uint32_t* oc = matches.u32();
                    const uint32_t* om = matches.u32() + BULATLZ_OUT_STRIDE_U32;
                    const uint32_t* ol = matches.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                    for (size_t j = 0; j < nout; ++j) {
                        all_matches.push(oc[j], om[j], ol[j]);
                    }
                }
            }
        }

        bulatlz_opt_parser_prices prices{};
        bulatlz_init_deflate_static_prices(&prices, c.N);

        // Run lz::engine::OptimalParser with FixedStaticDeflateModel & matches clamped to 32
        FixedStaticDeflateModel model;
        model.init_from(prices, c.N);
        lz::engine::OptimalParserConfig pcfg;
        pcfg.min_match_len = c.N;
        pcfg.max_match_len = BULATLZ_OPT_PARSER_MAX_LEN;
        pcfg.block_size    = c.block_size;
        pcfg.overrun       = lz::engine::overrun_for(BULATLZ_OPT_PARSER_MAX_LEN);

        lz::engine::OptimalParser<FixedStaticDeflateModel, lz::cli::GlobalStats> ref_parser(
            buf.data(), test_size, pcfg, model);
        ref_parser.on_begin();
        size_t mi = 0;
        for (uint32_t pos = 0; pos < test_size; ++pos) {
            ref_parser.on_position(pos);
            while (mi < all_matches.cur.size() && all_matches.cur[mi] == pos) {
                const uint32_t clamped = std::min<uint32_t>(all_matches.len[mi], BULATLZ_OPT_PARSER_MAX_LEN);
                ref_parser.on_match(pos, all_matches.pos[mi], clamped);
                ++mi;
            }
        }
        ref_parser.on_end();
        const uint64_t ref_parser_cost = ref_parser.model().total_price();

        // Run full ASM Pass 1 + Pass 2 + Pass 3 pipeline (exact same block-splitting logic as pipeline_common.c)
        for (const KernelEntry& ke : kKernels) {
            std::memset(hashtable.u8(), 0, table_bytes);
            std::vector<uint8_t> dummy_bl(c.block_size + 1u);

            bulatlz_opt_parser_ctx c3{};
            c3.src     = buf.data();
            c3.matches = matches.u32();
            c3.prices  = &prices;
            bulatlz_reset_opt_parser_deflate_block(&c3);

            uint64_t asm_total_cost = 0u;
            uint32_t block_start    = 0u;
            uint32_t parsed_pos     = 0u;
            uint32_t next_block_end = std::min<uint32_t>(c.block_size, test_size);

            if (test_size > 0u && next_block_end <= 1u) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                c3.pos_start = 0u;
                c3.pos_end   = next_block_end;
                c3.match_idx = 0u;
                c3.best_len  = dummy_bl.data();
                asm_total_cost += ke.fn(&c3);
                parsed_pos = next_block_end;
                if (parsed_pos < test_size) {
                    bulatlz_reset_opt_parser_deflate_block(&c3);
                    block_start    = parsed_pos;
                    next_block_end = std::min<uint32_t>(parsed_pos + c.block_size, test_size);
                }
            }

            uint32_t cur = 1u;
            while (cur < limit) {
                uint32_t batch_end = std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit);
                if (c.N == 4u && cur < c.dictsize && batch_end > c.dictsize) {
                    batch_end = c.dictsize;
                }
                if (batch_end > next_block_end) {
                    batch_end = next_block_end;
                }

                bulatlz_pass1_ctx c1{};
                c1.src      = buf.data();
                c1.table    = hashtable.u8();
                c1.hbuf     = hbuf.u32();
                c1.cand     = candidates.u32();
                c1.lut      = lut.u8();
                c1.cur      = cur;
                c1.end      = batch_end;
                c1.cap      = BULATLZ_BATCH_CAND_CAP;
                c1.shift    = shift;
                c1.dictsize = c.dictsize;

                const size_t n = c.p1(&c1);
                cur            = c1.cur;

                size_t nout = 0u;
                if (n > 0u) {
                    std::memset(cm + n, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));
                    bulatlz_pass2_ctx c2{};
                    c2.src           = buf.data();
                    c2.cand          = candidates.u32();
                    c2.out           = matches.u32();
                    c2.ncand         = static_cast<uint32_t>(n);
                    c2.end           = test_size;
                    c2.max_match_len = kMaxLen;
                    c2.min_match_len = c.N;
                    nout             = c.p2(&c2);
                }

                bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
                c3.pos_start             = parsed_pos;
                c3.pos_end               = cur;
                c3.match_idx             = 0u;
                c3.best_len              = dummy_bl.data() + (parsed_pos - block_start);
                const uint64_t blk_cost  = ke.fn(&c3);
                assert(c3.match_idx == nout);
                parsed_pos = cur;

                if (parsed_pos == next_block_end) {
                    asm_total_cost += blk_cost;
                    if (parsed_pos < test_size) {
                        bulatlz_reset_opt_parser_deflate_block(&c3);
                        block_start    = parsed_pos;
                        next_block_end = std::min<uint32_t>(parsed_pos + c.block_size, test_size);
                    }
                }
            }

            if (parsed_pos < test_size) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                while (parsed_pos < test_size) {
                    c3.pos_start            = parsed_pos;
                    c3.pos_end              = next_block_end;
                    c3.match_idx            = 0u;
                    c3.best_len             = dummy_bl.data() + (parsed_pos - block_start);
                    const uint64_t blk_cost = ke.fn(&c3);
                    parsed_pos              = next_block_end;
                    asm_total_cost         += blk_cost;
                    if (parsed_pos < test_size) {
                        bulatlz_reset_opt_parser_deflate_block(&c3);
                        block_start    = parsed_pos;
                        next_block_end = std::min<uint32_t>(parsed_pos + c.block_size, test_size);
                    }
                }
            }

            if (asm_total_cost != ref_parser_cost) {
                std::fprintf(stderr, "[FAIL] e2e %s (%s): asm=%llu != OptimalParser=%llu\n",
                             c.name, ke.name,
                             static_cast<unsigned long long>(asm_total_cost),
                             static_cast<unsigned long long>(ref_parser_cost));
                ++g_fail;
            } else {
                ++g_pass;
            }
        }
    }
}

// =============================================================================
// Test 9: Randomized fuzz suite across K=3,4,5, random prices, random matches
// =============================================================================
static void test_fuzz() {
    XorShift64 rng(0xFEEDFACECAFEBEEFULL);

    for (uint32_t trial = 0; trial < 30u; ++trial) {
        const uint32_t min_l = 3u + (trial % 3u);
        const uint32_t n     = 1u + rng.range(10000u);

        bulatlz_opt_parser_prices prices{};
        // Random (possibly non-monotonic) prices within safe bounds
        for (uint32_t s = 0; s < 64u; ++s) {
            prices.dist_prices[s] = static_cast<uint16_t>(100u + rng.range(8000u));
        }
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint32_t lp = 500u + rng.range(4000u);
            prices.lit_prices[b] = lp << BULATLZ_OPT_PARSER_LEN_BITS;
        }
        prices.len_packed[bulatlz_opt_parser_dp_slot(0u)] = 0u;
        for (uint32_t l = 2u; l <= BULATLZ_OPT_PARSER_MAX_LEN; ++l) {
            const uint32_t k = l - 1u;
            if (l < min_l) {
                prices.len_packed[bulatlz_opt_parser_dp_slot(k)] = BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | k;
            } else {
                const uint32_t lp = 200u + rng.range(3000u);
                prices.len_packed[bulatlz_opt_parser_dp_slot(k)] = (lp << BULATLZ_OPT_PARSER_LEN_BITS) | k;
            }
        }
        bulatlz_init_opt_parser_deflate_inv_m(&prices);

        std::vector<uint8_t> src(n);
        for (uint32_t i = 0; i < n; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }

        MatchArrays ma;
        for (uint32_t p = 1u; p < n; ++p) {
            const uint32_t roll = rng.range(100u);
            uint32_t cnt        = 0u;
            if (roll < 40u)      cnt = 0u;
            else if (roll < 70u) cnt = 1u;
            else if (roll < 85u) cnt = 2u;
            else if (roll < 92u) cnt = 3u;
            else if (roll < 96u) cnt = 4u;
            else if (roll < 98u) cnt = 5u;
            else                 cnt = 6u + rng.range(6u); // triggers .slow_extra

            uint32_t prev_len = min_l - 1u;
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t max_d = std::min<uint32_t>(p, 65536u);
                const uint32_t dist  = 1u + rng.range(max_d);
                const uint32_t len   = std::min<uint32_t>(prev_len + 1u + rng.range(8u), 258u);
                ma.push(p, p - dist, len);
                prev_len = len;
            }
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        char label[64];
        std::snprintf(label, sizeof(label), "fuzz_trial=%u_n=%u_minl=%u", trial, n, min_l);
        check_case(label, src.data(), 0u, n, ma, nv, prices, min_l);
    }
}

// =============================================================================
// Test 10: Huffman price update verification against DeflateBackendModel
// =============================================================================
static void test_huffman_price_updates() {
    std::vector<uint8_t> dummy_out(256u);
    lz::engine::DeflateBackendModel backend;
    backend.init(1024u, dummy_out.data(), dummy_out.size());

    // Build synthetic Huffman lengths covering 0 (unused), 1..15 bits, and non-monotonic offset lengths
    bdf_lens lens{};
    for (uint32_t i = 0; i < 256u; ++i) {
        lens.litlen[i] = static_cast<uint8_t>((i % 16u)); // includes 0 (unused -> 15) and 1..15
    }
    lens.litlen[256] = 15u;
    for (uint32_t s = 0; s < 29u; ++s) {
        lens.litlen[257u + s] = static_cast<uint8_t>((s * 5u) % 16u);
    }
    for (uint32_t s = 0; s < 30u; ++s) {
        lens.offset[s] = static_cast<uint8_t>((29u - s) % 16u); // deliberately non-monotonic
    }

    backend.update_prices_from_lens(lens);

    for (uint32_t min_l : {3u, 4u, 5u}) {
        bulatlz_opt_parser_prices prices{};
        std::memset(&prices, 0xAA, sizeof(prices));
        bulatlz_update_deflate_opt_parser_prices_from_huffman(&prices, &lens, min_l);
        verify_deflate_inv_m(prices);

        for (uint32_t b = 0; b < 256u; ++b) {
            assert((prices.lit_prices[b] >> 5) == backend.lit_price(static_cast<uint8_t>(b)));
            assert((prices.lit_prices[b] & 31u) == 0u);
        }
        for (uint32_t len = 2u; len <= BULATLZ_OPT_PARSER_MAX_LEN; ++len) {
            const uint32_t packed = prices.len_packed[bulatlz_opt_parser_dp_slot(len - 1u)];
            assert((packed & 31u) == len - 1u);
            if (len < min_l || len < 3u) {
                assert((packed & ~31u) == BULATLZ_OPT_PARSER_INVALID_LEN_PACKED);
            } else {
                assert((packed >> 5) == backend.len_price(len));
            }
        }
        for (uint32_t dist = 1u; dist <= BDF_MAX_MATCH_OFFSET; ++dist) {
            const uint32_t slot = bulatlz_deflate_dist_slot(dist);
            assert(prices.dist_prices[slot] <= 32767u);
            assert(static_cast<uint32_t>(prices.dist_prices[slot]) == backend.dist_price(dist));
        }
    }
    ++g_pass;
}

// =============================================================================
// Test 11: Full Pass 4 end-to-end (Pass 1 + Pass 2 + Pass 3 k{3,4,5} + traceback +
//          bulatlz_deflate_block_encoder + inter-block price feedback + zlib round-trip)
// =============================================================================

#ifdef BULATLZ_HAS_ZLIB
static bool inflate_raw_deflate(const uint8_t* src, size_t src_len,
                                std::vector<uint8_t>& out, size_t expected_size) {
    out.resize(expected_size);
    z_stream strm{};
    if (inflateInit2(&strm, -15) != Z_OK) {
        return false;
    }
    strm.next_in   = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    strm.avail_in  = static_cast<uInt>(src_len);
    uint8_t dummy  = 0;
    strm.next_out  = (expected_size > 0u) ? out.data() : &dummy;
    strm.avail_out = static_cast<uInt>(expected_size);

    const int rc = inflate(&strm, Z_FINISH);
    const size_t total_out = strm.total_out;
    const uInt   rem_in    = strm.avail_in;
    inflateEnd(&strm);
    return (rc == Z_STREAM_END) && (total_out == expected_size) && (rem_in == 0u);
}
#endif

static uint64_t verify_sequences_and_compute_price(const uint8_t* buf,
                                                   uint32_t block_start,
                                                   uint32_t block_len,
                                                   uint32_t min_match_len,
                                                   const bulatlz_deflate_seq_buf& seqs,
                                                   const bulatlz_opt_parser_prices& prices) {
    uint32_t pos   = block_start;
    uint64_t total = 0u;
    for (size_t i = 0; i < seqs.size; ++i) {
        const bulatlz_deflate_seq& s = seqs.data[i];
        for (uint32_t k = 0; k < s.lit_len; ++k) {
            total += static_cast<uint64_t>(prices.lit_prices[buf[pos]] >> 5);
            ++pos;
        }
        if (s.match_len != 0u) {
            assert(s.match_len >= min_match_len && s.match_len <= BULATLZ_OPT_PARSER_MAX_LEN);
            assert(s.offset >= 1u && s.offset <= BDF_MAX_MATCH_OFFSET);
            assert(pos >= s.offset);
            assert(pos + s.match_len <= block_start + block_len);
            for (uint32_t k = 0; k < s.match_len; ++k) {
                assert(buf[pos + k] == buf[pos - s.offset + k]);
            }
            const uint32_t slot = bulatlz_deflate_dist_slot(s.offset);
            const uint32_t lp   = prices.len_packed[bulatlz_opt_parser_dp_slot(s.match_len - 1u)] >> 5;
            total += static_cast<uint64_t>(prices.dist_prices[slot]) + static_cast<uint64_t>(lp);
            pos += s.match_len;
        }
    }
    assert(pos == block_start + block_len);
    return total;
}

struct Pass4RunResult {
    std::vector<uint8_t> compressed;
    uint64_t             total_cost     = 0u;
    uint64_t             total_literals = 0u;
    uint64_t             total_matches  = 0u;
    uint64_t             total_blocks   = 0u;
};

static Pass4RunResult run_pass4_in_memory(const uint8_t* buf,
                                          uint32_t size,
                                          bulatlz_pass1_kernel_fn p1,
                                          bulatlz_pass2_kernel_fn p2,
                                          bulatlz_opt_parser_deflate_kernel_fn p3_tb,
                                          uint32_t N,
                                          uint32_t W,
                                          uint32_t M,
                                          uint32_t dictsize,
                                          uint32_t hb,
                                          uint32_t block_size,
                                          bool update_prices) {
    Pass4RunResult res{};
    const uint32_t limit       = (size > M) ? (size - M) : 0u;
    const uint32_t shift       = ((N == 4u) ? 32u : 64u) - hb - ((W == 8u) ? 3u : 4u);
    const size_t   table_bytes = (size_t{1} << hb) * 8u * W;

    TestAlignedBuf hashtable(table_bytes);
    TestAlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t));
    TestAlignedBuf candidates(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
    TestAlignedBuf matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    TestAlignedBuf lut(4096u);
    bulatlz_build_pass1_lut(lut.u8());

    uint32_t* const cm        = candidates.u32();
    uint32_t* const cc        = candidates.u32() + BULATLZ_CAND_STRIDE_U32;
    cc[-1]                    = std::numeric_limits<uint32_t>::max();
    uint32_t* const out_cur   = matches.u32();
    uint32_t* const out_match = matches.u32() + BULATLZ_OUT_STRIDE_U32;
    uint32_t* const out_len   = matches.u32() + 2u * BULATLZ_OUT_STRIDE_U32;

    const uint32_t max_blk_len = std::min<uint32_t>(block_size, size);
    const size_t   est_blocks  = (size > 0u)
                                     ? ((static_cast<size_t>(size) + block_size - 1u) / block_size)
                                     : 1u;
    res.compressed.resize(bdf_compress_bound(size) + est_blocks * 6u);
    std::vector<uint8_t>    best_len_raw(static_cast<size_t>(max_blk_len) + 1u);
    TestMatchBuf            blk_matches;
    TestDeflateSeqBuf       block_seqs;
    TestDeflateBlockEncoder encoder;
    const bool cap_ok = bulatlz_deflate_block_encoder_prepare_block_cap(&encoder.enc, max_blk_len);
    assert(cap_ok);
    (void)cap_ok;
    bulatlz_deflate_block_encoder_begin_stream(&encoder.enc, res.compressed.data(), res.compressed.size());

    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, N);

    bulatlz_opt_parser_ctx c3{};
    c3.src     = buf;
    c3.matches = matches.u32();
    c3.prices  = &prices;
    bulatlz_reset_opt_parser_deflate_block(&c3);

    uint32_t block_start    = 0u;
    uint32_t parsed_pos     = 0u;
    uint32_t next_block_end = (size > 0u) ? std::min<uint32_t>(block_size, size) : 0u;

    auto finish_block = [&](uint64_t block_cost) {
        const uint32_t block_len = next_block_end - block_start;
        const bool     is_final  = (next_block_end == size);
        best_len_raw[block_len]  = static_cast<uint8_t>(c3.dp[0]);

        const bool tb_ok = bulatlz_traceback_opt_parser_deflate_block(
            best_len_raw.data(), block_start, block_len,
            blk_matches.cur_data(), blk_matches.pos_data(),
            blk_matches.len_data(), blk_matches.size(),
            nullptr,
            &prices, &block_seqs.buf,
            &res.total_literals, &res.total_matches);
        assert(tb_ok);
        (void)tb_ok;

        // Strict invariant: reconstructed path price == ASM block_cost AND valid LZ77
        const uint64_t verified_price = verify_sequences_and_compute_price(
            buf, block_start, block_len, N, block_seqs.buf, prices);
        assert(verified_price == block_cost);
        (void)verified_price;

        const struct bdf_lens* lens = bulatlz_deflate_block_encoder_encode_block(
            &encoder.enc, buf + block_start, block_len,
            block_seqs.buf.data, block_seqs.buf.size,
            is_final);
        if (update_prices && !is_final) {
            bulatlz_update_deflate_opt_parser_prices_from_huffman(&prices, lens, N);
        }
        blk_matches.clear();
        res.total_cost += block_cost;
        ++res.total_blocks;

        if (parsed_pos < size) {
            bulatlz_reset_opt_parser_deflate_block(&c3);
            block_start    = parsed_pos;
            next_block_end = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(parsed_pos) + block_size, size));
        }
    };

    if (size == 0u) {
        bulatlz_deflate_block_encoder_encode_empty_final_block(&encoder.enc);
        ++res.total_blocks;
    } else {
        if (next_block_end <= 1u) {
            bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
            c3.pos_start            = 0u;
            c3.pos_end              = next_block_end;
            c3.match_idx            = 0u;
            c3.best_len             = best_len_raw.data();
            const uint64_t blk_cost = p3_tb(&c3);
            parsed_pos              = next_block_end;
            finish_block(blk_cost);
        }

        uint32_t cur = 1u;
        while (cur < limit) {
            uint32_t batch_end = std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit);
            if (N == 4u && cur < dictsize && batch_end > dictsize) {
                batch_end = dictsize;
            }
            if (batch_end > next_block_end) {
                batch_end = next_block_end;
            }

            bulatlz_pass1_ctx c1{};
            c1.src      = buf;
            c1.table    = hashtable.u8();
            c1.hbuf     = hbuf.u32();
            c1.cand     = candidates.u32();
            c1.lut      = lut.u8();
            c1.cur      = cur;
            c1.end      = batch_end;
            c1.cap      = BULATLZ_BATCH_CAND_CAP;
            c1.shift    = shift;
            c1.dictsize = dictsize;

            const size_t n = p1(&c1);
            cur            = c1.cur;

            size_t nout = 0u;
            if (n > 0u) {
                std::memset(cm + n, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));
                bulatlz_pass2_ctx c2{};
                c2.src           = buf;
                c2.cand          = candidates.u32();
                c2.out           = matches.u32();
                c2.ncand         = static_cast<uint32_t>(n);
                c2.end           = size;
                c2.max_match_len = 258u;
                c2.min_match_len = N;
                nout             = p2(&c2);
                if (nout > 0u) {
                    blk_matches.append(out_cur, out_match, out_len, nout);
                }
            }

            bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
            c3.pos_start            = parsed_pos;
            c3.pos_end              = cur;
            c3.match_idx            = 0u;
            c3.best_len             = best_len_raw.data() + (parsed_pos - block_start);
            const uint64_t blk_cost = p3_tb(&c3);
            assert(c3.match_idx == nout);
            parsed_pos = cur;

            if (parsed_pos == next_block_end) {
                finish_block(blk_cost);
            }
        }

        if (parsed_pos < size) {
            bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
            while (parsed_pos < size) {
                c3.pos_start            = parsed_pos;
                c3.pos_end              = next_block_end;
                c3.match_idx            = 0u;
                c3.best_len             = best_len_raw.data() + (parsed_pos - block_start);
                const uint64_t blk_cost = p3_tb(&c3);
                parsed_pos              = next_block_end;
                finish_block(blk_cost);
            }
        }
    }

    const size_t csize = bulatlz_deflate_block_encoder_finish_stream(&encoder.enc);
    assert(!bulatlz_deflate_block_encoder_overflow(&encoder.enc) && csize > 0u);
    res.compressed.resize(csize);
    return res;
}

static void test_pass4_e2e_deflate_roundtrip() {
    static constexpr uint32_t kOverrun = 258u + 128u;
    auto pad_buf = [](const std::vector<uint8_t>& src) {
        std::vector<uint8_t> out(src.size() + kOverrun);
        if (!src.empty()) {
            std::memcpy(out.data(), src.data(), src.size());
        }
        for (size_t i = src.size(); i < out.size(); ++i) {
            out[i] = static_cast<uint8_t>(i * 37u);
        }
        return out;
    };

    auto verify_case = [&](const char* label,
                           const std::vector<uint8_t>& orig,
                           bulatlz_pass1_kernel_fn p1, bulatlz_pass2_kernel_fn p2,
                           uint32_t N, uint32_t W, uint32_t M,
                           uint32_t dictsize, uint32_t hb, uint32_t block_size) {
        std::vector<uint8_t> padded = pad_buf(orig);
        std::vector<uint8_t> first_stream;

        for (const KernelEntry& ke : kKernels) {
            Pass4RunResult r = run_pass4_in_memory(
                padded.data(), static_cast<uint32_t>(orig.size()),
                p1, p2, ke.fn, N, W, M, dictsize, hb, block_size, true);

            if (first_stream.empty()) {
                first_stream = r.compressed;
            } else if (r.compressed != first_stream) {
                std::fprintf(stderr, "[FAIL] pass4 %s (%s): stream differs from k2 (%zu vs %zu bytes)\n",
                             label, ke.name, r.compressed.size(), first_stream.size());
                ++g_fail;
                return;
            }

#ifdef BULATLZ_HAS_ZLIB
            std::vector<uint8_t> decompressed;
            if (!inflate_raw_deflate(r.compressed.data(), r.compressed.size(), decompressed, orig.size()) ||
                decompressed != orig) {
                std::fprintf(stderr, "[FAIL] pass4 %s (%s): zlib round-trip mismatch\n", label, ke.name);
                ++g_fail;
                return;
            }
#endif
            ++g_pass;
        }
    };

    // 1. Edge sizes: 0, 1, 2, 3, 4, 31, 32, 33, 64, 65
    const uint32_t edge_sizes[] = {0u, 1u, 2u, 3u, 4u, 31u, 32u, 33u, 64u, 65u};
    for (uint32_t sz : edge_sizes) {
        std::vector<uint8_t> data(sz);
        for (uint32_t i = 0; i < sz; ++i) {
            data[i] = static_cast<uint8_t>('a' + (i % 7u));
        }
        char label[64];
        std::snprintf(label, sizeof(label), "edge_sz=%u", sz);
        verify_case(label, data, &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                    4u, 8u, 32u, 32768u, 11u, 16384u);
    }

    // 2. Uniform repetitive data ('A' * 4096 and 'A' * 100000) -> degenerate 1-symbol Huffman trees
    verify_case("uniform_4k", std::vector<uint8_t>(4096u, 'A'),
                &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 8u, 32u, 32768u, 11u, 1024u);
    verify_case("uniform_100k", std::vector<uint8_t>(100000u, 'A'),
                &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 8u, 32u, 32768u, 11u, 32768u);

    // 3. Incompressible random bytes (Stored block fallback + price feedback)
    {
        XorShift64 rng(0x1122334455667788ULL);
        std::vector<uint8_t> rnd(50000u);
        for (uint8_t& b : rnd) {
            b = static_cast<uint8_t>(rng.u32());
        }
        verify_case("random_50k_stored", rnd,
                    &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                    4u, 8u, 32u, 32768u, 11u, 16384u);
    }

    // 4. Multi-block realistic text across N/W/M/block_size matrix
    std::vector<uint8_t> text(150000u);
    {
        XorShift64 rng(0xABCDEF0123456789ULL);
        const char* phrases[] = {
            "the quick brown fox jumps over the lazy dog. ",
            "optimal lz parsing with avx2 vectorization and huffman price feedback! ",
            "deflate rfc 1951 dynamic static stored blocks ",
            "0123456789abcdef0123456789abcdef "
        };
        size_t w = 0;
        while (w < text.size()) {
            const uint32_t roll = rng.range(10u);
            if (roll < 7u) {
                const char* ph  = phrases[rng.range(4u)];
                const size_t pl = std::strlen(ph);
                const size_t cp = std::min<size_t>(pl, text.size() - w);
                std::memcpy(text.data() + w, ph, cp);
                w += cp;
            } else {
                text[w++] = static_cast<uint8_t>('a' + rng.range(26u));
            }
        }
    }

    verify_case("text_l4_w8_m32_b16k", text,
                &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 8u, 32u, 32768u, 11u, 16384u);
    verify_case("text_l4_w16_m32_b32k", text,
                &bulatlz_asm_opt_mf_pass1_l4_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 16u, 32u, 32768u, 10u, 32768u);
    verify_case("text_l5_w8_m64_b64k", text,
                &bulatlz_asm_opt_mf_pass1_l5_w8_avx2, &bulatlz_asm_opt_mf_pass2_m64_avx2,
                5u, 8u, 64u, 32768u, 11u, 65536u);
    verify_case("text_l5_w16_m32_b128k", text,
                &bulatlz_asm_opt_mf_pass1_l5_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                5u, 16u, 32u, 32768u, 10u, 131072u);

    // Tiny block sizes (block_size = 100 and block_size = 1 on 500-byte slice)
    std::vector<uint8_t> text500(text.begin(), text.begin() + 500);
    verify_case("text500_b100", text500,
                &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 8u, 32u, 32768u, 11u, 100u);
    verify_case("text500_b1", text500,
                &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2,
                4u, 8u, 32u, 32768u, 11u, 1u);

    // 5. Verify inter-block adaptive price updates beat fixed static prices on biased multi-block data
    {
        // Skewed high-byte alphabet (bytes 200..207 have 9-bit static codes, but 3-bit dynamic codes!)
        std::vector<uint8_t> biased(128u * 1024u);
        XorShift64 rng(0x55AA55AA12345678ULL);
        for (size_t i = 0; i < biased.size(); ++i) {
            biased[i] = static_cast<uint8_t>(200u + (rng.u32() & 7u));
        }
        std::vector<uint8_t> padded = pad_buf(biased);
        const Pass4RunResult r_static = run_pass4_in_memory(
            padded.data(), static_cast<uint32_t>(biased.size()),
            &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, &bulatlz_asm_opt_parser_deflate_k4_avx2,
            4u, 8u, 32u, 32768u, 11u, 16384u, false);
        const Pass4RunResult r_adapt = run_pass4_in_memory(
            padded.data(), static_cast<uint32_t>(biased.size()),
            &bulatlz_asm_opt_mf_pass1_l4_w8_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, &bulatlz_asm_opt_parser_deflate_k4_avx2,
            4u, 8u, 32u, 32768u, 11u, 16384u, true);

        if (r_adapt.compressed.size() >= r_static.compressed.size()) {
            std::fprintf(stderr, "[FAIL] pass4 adaptive pricing did not improve biased data (%zu >= %zu)\n",
                         r_adapt.compressed.size(), r_static.compressed.size());
            ++g_fail;
        } else {
            ++g_pass;
        }
    }
}

// =============================================================================
// Isolated kernel benchmark (--bench)
// =============================================================================
static void run_bench() {
    constexpr uint32_t N        = 1u << 20; // 1 MiB
    constexpr uint32_t kIters   = 100u;
    constexpr uint32_t kDict    = 32768u;
    constexpr uint32_t kHB      = 11u;
    constexpr uint32_t kW       = 8u;
    constexpr uint32_t kM       = 32u;
    constexpr uint32_t kMaxLen  = 258u;
    constexpr uint32_t kOverrun = kMaxLen + 128u;

    std::vector<uint8_t> src(N + kOverrun);
    XorShift64 rng(0x13579BDF2468ACE0ULL);
    const char* dict_words[] = {
        "function ", "return ", "uint32_t ", "static ", "inline ", "const ", "matches ", "parser "
    };
    uint32_t w = 0;
    while (w < N) {
        if ((rng.u32() & 1u) == 0u) {
            const char* s = dict_words[rng.range(8u)];
            const size_t l = std::min<size_t>(std::strlen(s), N - w);
            std::memcpy(src.data() + w, s, l);
            w += static_cast<uint32_t>(l);
        } else {
            src[w++] = static_cast<uint8_t>('a' + rng.range(26u));
        }
    }

    // Generate realistic match stream using Pass 1 + Pass 2 (-l4 -w8 -d32k)
    const size_t table_bytes = (size_t{1} << kHB) * 8u * kW;
    TestAlignedBuf hashtable(table_bytes);
    TestAlignedBuf candidates(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
    TestAlignedBuf matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    TestAlignedBuf lut(4096u);
    bulatlz_build_pass1_lut(lut.u8());

    uint32_t* const cm = candidates.u32();
    uint32_t* const cc = candidates.u32() + BULATLZ_CAND_STRIDE_U32;
    cc[-1]             = std::numeric_limits<uint32_t>::max();

    MatchArrays ma;
    const uint32_t shift = 32u - kHB - 3u;
    const uint32_t limit = N - kM;
    uint32_t cur         = 1u;
    while (cur < limit) {
        uint32_t batch_end = std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit);
        if (cur < kDict && batch_end > kDict) {
            batch_end = kDict;
        }
        bulatlz_pass1_ctx c1{};
        c1.src      = src.data();
        c1.table    = hashtable.u8();
        c1.cand     = candidates.u32();
        c1.lut      = lut.u8();
        c1.cur      = cur;
        c1.end      = batch_end;
        c1.cap      = BULATLZ_BATCH_CAND_CAP;
        c1.shift    = shift;
        c1.dictsize = kDict;
        const size_t n = bulatlz_asm_opt_mf_pass1_l4_w8_avx2(&c1);
        cur            = c1.cur;
        if (n > 0u) {
            std::memset(cm + n, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));
            bulatlz_pass2_ctx c2{};
            c2.src           = src.data();
            c2.cand          = candidates.u32();
            c2.out           = matches.u32();
            c2.ncand         = static_cast<uint32_t>(n);
            c2.end           = N;
            c2.max_match_len = kMaxLen;
            c2.min_match_len = 4u;
            const size_t nout = bulatlz_asm_opt_mf_pass2_m32_avx2(&c2);
            const uint32_t* oc = matches.u32();
            const uint32_t* om = matches.u32() + BULATLZ_OUT_STRIDE_U32;
            const uint32_t* ol = matches.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
            for (size_t j = 0; j < nout; ++j) {
                ma.push(oc[j], om[j], ol[j]);
            }
        }
    }
    const size_t nmatches = ma.cur.size();
    const std::vector<StridedBatch> batches = build_strided_batches(0u, N, ma, nmatches);

    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 4u);

    std::printf("Bench isolated opt_parser_deflate: N=%u bytes, matches=%zu (%.3f/pos), batches=%zu, iters=%u\n",
                N, nmatches, static_cast<double>(nmatches) / N, batches.size(), kIters);

    std::vector<uint8_t> bench_bl(N);
    for (const KernelEntry& ke : kKernels) {
        uint64_t sink = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) {
            bulatlz_opt_parser_ctx ctx{};
            ctx.src    = src.data();
            ctx.prices = &prices;
            bulatlz_reset_opt_parser_deflate_block(&ctx);
            uint64_t last = 0u;
            for (const StridedBatch& b : batches) {
                ctx.matches   = b.buf.ptr();
                ctx.pos_start = b.pos_start;
                ctx.pos_end   = b.pos_end;
                ctx.match_idx = 0u;
                ctx.best_len  = bench_bl.data() + b.pos_start;
                last          = ke.fn(&ctx);
            }
            sink ^= last;
        }
        const auto t1     = std::chrono::steady_clock::now();
        const double sec  = std::chrono::duration<double>(t1 - t0).count();
        const double mbs  = (static_cast<double>(N) * kIters) / 1000000.0 / sec;
        const double nsp  = sec * 1e9 / (static_cast<double>(N) * kIters);
        std::printf("  %-5s: %.2f MB/s | %.2f ns/pos (cost_xor=%llu)\n",
                    ke.name, mbs, nsp, static_cast<unsigned long long>(sink));
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_verify = false;
    bool do_bench  = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) {
            do_verify = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }
    if (!do_verify && !do_bench) {
        do_verify = true;
    }

    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("test-opt-parser-deflate-asm: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }

    if (do_verify) {
        // Verify configurable alignment in bulatlz_aligned_buf_ensure_capacity.
        {
            bulatlz_aligned_buf ab;
            bulatlz_aligned_buf_init(&ab);
            bool reallocated = false;

            // Reject invalid (zero / non-power-of-two) alignment and overflow.
            if (bulatlz_aligned_buf_ensure_capacity(&ab, 64u, 0u, true, &reallocated) ||
                bulatlz_aligned_buf_ensure_capacity(&ab, 64u, 48u, true, &reallocated) ||
                bulatlz_aligned_buf_ensure_capacity(&ab, SIZE_MAX, BULATLZ_PAGE_ALIGN, false, &reallocated)) {
                ++g_fail;
                std::fprintf(stderr, "FAIL: aligned_buf accepted invalid alignment or overflow\n");
            } else {
                ++g_pass;
            }

            // 4096-byte alignment (used for hashtable and LUT) and reuse without reallocation.
            const bool ok4k = bulatlz_aligned_buf_ensure_capacity(&ab, 8192u, BULATLZ_PAGE_ALIGN, true, &reallocated);
            const uintptr_t p4k = reinterpret_cast<uintptr_t>(bulatlz_aligned_buf_u8(&ab));
            bool reused_reallocated = true;
            const bool ok_reuse = bulatlz_aligned_buf_ensure_capacity(&ab, 4096u, BULATLZ_PAGE_ALIGN, true, &reused_reallocated);
            if (!ok4k || !reallocated || (p4k % BULATLZ_PAGE_ALIGN) != 0u ||
                !ok_reuse || reused_reallocated || reinterpret_cast<uintptr_t>(bulatlz_aligned_buf_u8(&ab)) != p4k) {
                ++g_fail;
                std::fprintf(stderr, "FAIL: aligned_buf 4096B alignment/reuse check failed\n");
            } else {
                ++g_pass;
            }
            bulatlz_aligned_buf_destroy(&ab);
        }

        test_static_prices_and_slots();
        test_sizes_and_parity();
        test_match_counts_per_position();
        test_match_lengths();
        test_all_distance_slots();
        test_non_monotonic_prices();
        test_renormalization_and_streaming();
        test_end_to_end_with_pass1_pass2();
        test_fuzz();
        test_huffman_price_updates();
        test_pass4_e2e_deflate_roundtrip();
        std::printf("test-opt-parser-deflate-asm: %d passed, %d failed\n", g_pass, g_fail);
        if (g_fail != 0) {
            return EXIT_FAILURE;
        }
    }

    if (do_bench) {
        run_bench();
    }
    return EXIT_SUCCESS;
}
