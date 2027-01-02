// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 DEFLATE Optimal Parser s3 (inline 3..4-byte 8B-ht3 +2 prefetch lookup) NASM kernel
// verification (--verify) and A/B benchmark (--bench [file]).
// Layout: bit-exact C++17 mirror + independent 64-bit forward-DP reference, followed by:
//   - test_empty_and_sizes               : empty calls (NULL ht3/short_dist/best_len), odd/even/1/0 n, ht3_bits 1..24, pure k2..k5 invariance
//   - test_short_match_lengths_and_hash3 : exact LCP 0..4, 5..16 clamp to 4, packed short_dist[], 3-byte hash collisions (incl. ht3_bits=1)
//   - test_short_max_dist_and_slots      : short_max_dist {0, 1, 8, 32767, 0x1FFFFFFF}, virtual src 512 MiB-1/512 MiB, all DEFLATE/extended dist slots & dist=0 slot-63 masking
//   - test_pass2_competition_and_slow    : short vs 0/1/2/3/4/6 Pass 2 matches (.slow), non-monotonic dist_prices, ht3_bits=10/13, traceback price parity
//   - test_streaming_and_virtual_base    : 4096-pos renorm streaming (ht3_bits=1/10/13), OUT_STRIDE limits (K=2..5), persistent ht3, 2/4 GiB wrap & UINT32_MAX-1
//   - test_guard_pages                   : hardware guard pages before buf[0] (incl. unmapped match_pos), at pos_end + 5, dual guard, and 16 B ht3 (ht3_bits=1)
//   - test_random_fuzz                   : randomized differential fuzzing across s3_k2..k5 & ht3_bits {1..18} (incl. chunked splits) vs exact & u64
//   - test_e2e_pass1_pass2_s3_roundtrip  : Pass 1 (N=4) + Pass 2 + s3_k2..k5 (ht3_bits=1/13/16) + tail parity + traceback + adaptive Huffman Pass 4 + zlib inflate
//   - run_bench()                        : A/B benchmark k2..k5 vs s3_k2..k5 & Pass 3 cost delta (--bench [file])

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#include "lib/asm/x64_abi.h"
#include "lib/common/bits.h"
#include "lib/common/cpu_features.h"
#include "lib/common/pipeline_common.h"
#include "lib/common/pipeline_utils.h"
#include "lib/deflate/deflate_block_encoder.h"
#include "lib/deflate/deflate_pipeline.h"

#ifdef BULATLZ_HAS_ZLIB
#include <zlib.h>
#endif

namespace {

struct SeqBuf {
    bulatlz_deflate_seq_buf buf{};
    SeqBuf() { bulatlz_deflate_seq_buf_init(&buf); }
    ~SeqBuf() { bulatlz_deflate_seq_buf_destroy(&buf); }
};

struct BlockEncoder {
    bulatlz_deflate_block_encoder enc{};
    BlockEncoder() { assert(bulatlz_deflate_block_encoder_init(&enc)); }
    ~BlockEncoder() { bulatlz_deflate_block_encoder_destroy(&enc); }
};

struct AlignedBuf {
    bulatlz_aligned_buf buf{};
    explicit AlignedBuf(size_t bytes) {
        bulatlz_aligned_buf_init(&buf);
        assert(bulatlz_aligned_buf_ensure_capacity(&buf, bytes, BULATLZ_CACHELINE_ALIGN, true, nullptr));
    }
    ~AlignedBuf() { bulatlz_aligned_buf_destroy(&buf); }
    uint8_t*  u8()  { return bulatlz_aligned_buf_u8(&buf); }
    uint32_t* u32() { return bulatlz_aligned_buf_u32(&buf); }
};

struct MatchBuf {
    bulatlz_match_buf buf{};
    MatchBuf() { bulatlz_match_buf_init(&buf); }
    ~MatchBuf() { bulatlz_match_buf_destroy(&buf); }
    void clear() { bulatlz_match_buf_clear(&buf); }
    void append(const uint32_t* c, const uint32_t* p, const uint32_t* l, size_t n) {
        assert(bulatlz_match_buf_append(&buf, c, p, l, n));
    }
};

struct KernelEntry { const char* name; uint32_t K; bulatlz_opt_parser_deflate_kernel_fn fn; };
static constexpr KernelEntry kS3Kernels[] = {
    {"s3_k2", 2u, &bulatlz_asm_opt_parser_deflate_s3_k2_avx2},
    {"s3_k3", 3u, &bulatlz_asm_opt_parser_deflate_s3_k3_avx2},
    {"s3_k4", 4u, &bulatlz_asm_opt_parser_deflate_s3_k4_avx2},
    {"s3_k5", 5u, &bulatlz_asm_opt_parser_deflate_s3_k5_avx2},
};
static constexpr KernelEntry kPureKernels[] = {
    {"k2", 2u, &bulatlz_asm_opt_parser_deflate_k2_avx2},
    {"k3", 3u, &bulatlz_asm_opt_parser_deflate_k3_avx2},
    {"k4", 4u, &bulatlz_asm_opt_parser_deflate_k4_avx2},
    {"k5", 5u, &bulatlz_asm_opt_parser_deflate_k5_avx2},
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() noexcept { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (s = x); }
    uint32_t u32() noexcept { return static_cast<uint32_t>(next()); }
    uint32_t range(uint32_t n) noexcept { return u32() % n; }
};

struct MatchArrays {
    std::vector<uint32_t> cur, pos, len;
    void push(uint32_t c, uint32_t p, uint32_t l) { cur.push_back(c); pos.push_back(p); len.push_back(l); }
    void append_sentinels() {
        for (uint32_t i = 0u; i < BULATLZ_OPT_PARSER_SENTINEL_PAD; ++i) {
            push(std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max() - 1u, 0u);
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

struct StridedBatch { uint32_t pos_start = 0u, pos_end = 0u; size_t nmatches = 0u; StridedMatchBuf buf; };

static std::vector<StridedBatch> build_strided_batches(uint32_t start, uint32_t end, const MatchArrays& ma, size_t nv) {
    std::vector<StridedBatch> batches;
    size_t mi = 0u;
    while (mi < nv && ma.cur[mi] < start) { ++mi; }
    if (start >= end || (nv - mi) <= kMaxBatchMatches) {
        StridedBatch b; b.pos_start = start; b.pos_end = end; b.nmatches = std::min(nv - mi, kMaxBatchMatches);
        b.buf.pack(ma, mi, b.nmatches); batches.push_back(std::move(b));
        return batches;
    }
    size_t mi_end = mi;
    while (mi_end < nv && ma.cur[mi_end] < end) { ++mi_end; }
    for (uint32_t pos = start; pos < end;) {
        StridedBatch b; b.pos_start = pos;
        if ((mi_end - mi) <= kMaxBatchMatches) {
            b.pos_end = end; b.nmatches = std::min(nv - mi, kMaxBatchMatches);
            b.buf.pack(ma, mi, b.nmatches); mi = mi_end; pos = end;
        } else {
            size_t cut = mi + kMaxBatchMatches;
            const uint32_t cut_pos = ma.cur[cut];
            while (cut > mi && ma.cur[cut - 1u] >= cut_pos) { --cut; }
            assert(cut_pos > pos && cut > mi);
            b.pos_end = cut_pos; b.nmatches = cut - mi; b.buf.pack(ma, mi, b.nmatches);
            mi = cut; pos = cut_pos;
        }
        batches.push_back(std::move(b));
    }
    return batches;
}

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

static inline const uint8_t* virt_ptr(const uint8_t* base, uint32_t off) noexcept {
    return reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(base) + static_cast<uintptr_t>(off));
}
static inline uint32_t load_u32_virt(const uint8_t* base, uint32_t off) noexcept {
    uint32_t v = 0u; std::memcpy(&v, virt_ptr(base, off), sizeof(v)); return v;
}
static inline bulatlz_ht3_entry make_ht3_entry(uint32_t pos_p1, uint32_t data4) noexcept {
    bulatlz_ht3_entry e{pos_p1, data4}; return e;
}
static inline bool ht3_equal(const std::vector<bulatlz_ht3_entry>& a,
                             const std::vector<bulatlz_ht3_entry>& b) noexcept {
    return a.size() == b.size()
        && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(bulatlz_ht3_entry)) == 0);
}
static inline uint32_t pack_short_dist(uint32_t slen, uint32_t dist) noexcept {
    return (slen << BULATLZ_HT3_SHORT_LEN_SHIFT) | dist;
}
static inline uint32_t hash3_u32(uint32_t v, uint32_t ht3_shift = bulatlz_ht3_shift(BULATLZ_DEFLATE_HT3_DEFAULT_BITS)) noexcept {
    return static_cast<uint32_t>(v * BULATLZ_HASH3_K32) >> ht3_shift;
}
static inline uint32_t hash3_bytes(uint8_t b0, uint8_t b1, uint8_t b2,
                                   uint32_t ht3_shift = bulatlz_ht3_shift(BULATLZ_DEFLATE_HT3_DEFAULT_BITS)) noexcept {
    return hash3_u32(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) | (static_cast<uint32_t>(b2) << 16), ht3_shift);
}
static bulatlz_opt_parser_ctx make_s3_ctx(const uint8_t* src, const uint32_t* matches,
                                          const bulatlz_opt_parser_prices& prices,
                                          uint32_t start, uint32_t end, uint32_t short_max_dist,
                                          uint8_t* best_len, bulatlz_ht3_entry* ht3, uint32_t* sd,
                                          uint32_t ht3_bits = BULATLZ_DEFLATE_HT3_DEFAULT_BITS) noexcept {
    bulatlz_opt_parser_ctx ctx{};
    ctx.src = src; ctx.matches = matches; ctx.prices = &prices;
    ctx.pos_start = start; ctx.pos_end = end; ctx.short_max_dist = short_max_dist;
    ctx.best_len = best_len; ctx.ht3 = ht3; ctx.short_dist = sd;
    ctx.ht3_shift = bulatlz_ht3_shift(ht3_bits);
    bulatlz_reset_opt_parser_deflate_block(&ctx);
    return ctx;
}
static uint64_t deflate_ctx_end_cost(const bulatlz_opt_parser_ctx& ctx) noexcept {
    return ctx.cost_base + static_cast<uint64_t>(ctx.dp[0] >> 5);
}

// 1. Bit-exact C++17 mirror of `opt-parser-deflate.asm` (s3_k2/k3/k4/k5)
static void renorm_ref(bulatlz_opt_parser_ctx& ctx) noexcept {
    uint32_t min_dp = BULATLZ_OPT_PARSER_INF32;
    for (uint32_t v : ctx.dp) { min_dp = std::min(min_dp, v); }
    const uint32_t al = min_dp & ~31u;
    ctx.cost_base += static_cast<uint64_t>(al >> 5);
    for (uint32_t& v : ctx.dp) { if (v != BULATLZ_OPT_PARSER_INF32) { v -= al; } }
}

static uint64_t opt_parser_deflate_s3_ref_exact(bulatlz_opt_parser_ctx* ctx) noexcept {
    assert(ctx != nullptr && ctx->prices != nullptr);
    if (ctx->pos_start >= ctx->pos_end) { return deflate_ctx_end_cost(*ctx); }
    uint32_t lin_dp[32], lin_len[32];
    for (uint32_t o = 0u; o < 32u; ++o) {
        lin_dp[o]  = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
        lin_len[o] = ctx->prices->len_packed[bulatlz_opt_parser_dp_slot(o)];
    }
    const uint32_t* const match_cur = ctx->matches;
    const uint32_t* const match_pos = ctx->matches + BULATLZ_OUT_STRIDE_U32;
    const uint32_t* const match_len = ctx->matches + 2u * BULATLZ_OUT_STRIDE_U32;
    uint32_t idx = ctx->match_idx, pos = ctx->pos_start, end = ctx->pos_end;
    while (pos < end) {
        const uint32_t cend = (end - pos > BULATLZ_OPT_PARSER_RENORM_CHUNK) ? (pos + BULATLZ_OPT_PARSER_RENORM_CHUNK) : end;
        for (; pos < cend; ++pos) {
            uint16_t d16[32];
            std::fill_n(d16, 32u, uint16_t{0xFFFFu});
            while (match_cur[idx] == pos) {
                const uint16_t dp16 = ctx->prices->dist_prices[bulatlz_deflate_dist_slot(pos - match_pos[idx])];
                const uint32_t mlen = std::min<uint32_t>(match_len[idx], BULATLZ_OPT_PARSER_MAX_LEN);
                for (uint32_t l = 1u; l <= mlen; ++l) { d16[l - 1u] = std::min(d16[l - 1u], dp16); }
                ++idx;
            }
            const uint32_t          cur4 = load_u32_virt(ctx->src, pos);
            const uint32_t          h    = hash3_u32(cur4, ctx->ht3_shift);
            const bulatlz_ht3_entry old  = ctx->ht3[h];
            ctx->ht3[h]                  = make_ht3_entry(pos + 1u, cur4);
            uint32_t sdist = 0u, slen = 0u, packed = 0u;
            if (old.pos_p1 != 0u) {
                const uint32_t rd = (pos + 1u) - old.pos_p1;
                if (rd >= 1u && rd <= ctx->short_max_dist) {
                    sdist = rd;
                    const uint32_t diff = cur4 ^ old.data4;
                    slen   = (diff == 0u) ? BULATLZ_HT3_SHORT_MAX_LEN : (bulatlz_ctz32(diff) >> 3);
                    packed = pack_short_dist(slen, sdist);
                }
            }
            ctx->short_dist[pos - ctx->pos_start] = packed;
            if (sdist >= 1u && slen >= 1u) {
                const uint16_t dp16 = ctx->prices->dist_prices[bulatlz_deflate_dist_slot(sdist)];
                for (uint32_t l = 1u; l <= slen; ++l) { d16[l - 1u] = std::min(d16[l - 1u], dp16); }
            }
            ctx->best_len[pos - ctx->pos_start] = static_cast<uint8_t>(lin_dp[0]);
            const uint32_t base = lin_dp[0] & ~31u;
            uint32_t ndp[32];
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t old_v = (k + 1u < 32u) ? lin_dp[k + 1u] : BULATLZ_OPT_PARSER_INF32;
                uint32_t c = 0u;
                if (k == 0u) {
                    c = ctx->prices->lit_prices[*virt_ptr(ctx->src, pos)];
                } else {
                    const uint32_t d32 = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(d16[k])) * 32) & 0x1FFFFFFFu;
                    c = d32 + lin_len[k];
                }
                ndp[k] = std::min(old_v, base + c);
            }
            std::memcpy(lin_dp, ndp, sizeof(lin_dp));
        }
        for (uint32_t o = 0u; o < 32u; ++o) { ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o]; }
        renorm_ref(*ctx);
        for (uint32_t o = 0u; o < 32u; ++o) { lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)]; }
    }
    ctx->match_idx = idx;
    return deflate_ctx_end_cost(*ctx);
}

// 2. Independent 64-bit integer forward DP reference (byte-by-byte short match against 8B ht3 data4)
static uint64_t opt_parser_deflate_s3_ref_u64(const uint8_t* src, uint32_t start, uint32_t end,
                                              const MatchArrays& ma, const bulatlz_opt_parser_prices& prices,
                                              uint32_t short_max_dist, std::vector<bulatlz_ht3_entry> ht3,
                                              uint32_t min_match_len = 3u,
                                              uint32_t ht3_bits = BULATLZ_DEFLATE_HT3_DEFAULT_BITS) {
    if (start >= end) { return 0u; }
    const uint32_t ht3_shift = bulatlz_ht3_shift(ht3_bits);
    constexpr uint64_t INF64 = std::numeric_limits<uint64_t>::max() / 4u;
    const uint32_t n = end - start, eff_min = std::max(min_match_len, 2u);
    std::vector<uint64_t> dp(static_cast<size_t>(n) + BULATLZ_OPT_PARSER_MAX_LEN + 1u, INF64);
    dp[0] = 0u;
    uint32_t lp[BULATLZ_OPT_PARSER_MAX_LEN + 1u]{};
    for (uint32_t l = 1u; l <= BULATLZ_OPT_PARSER_MAX_LEN; ++l) {
        lp[l] = prices.len_packed[bulatlz_opt_parser_dp_slot(l - 1u)] >> 5;
    }
    size_t idx = 0u;
    while (idx < ma.cur.size() && ma.cur[idx] < start) { ++idx; }
    for (uint32_t pos = start; pos < end; ++pos) {
        const uint32_t off = pos - start;
        const uint64_t cur = dp[off];
        const uint8_t* const pc = virt_ptr(src, pos);
        dp[off + 1u] = std::min(dp[off + 1u], cur + static_cast<uint64_t>(prices.lit_prices[*pc] >> 5));
        while (idx < ma.cur.size() && ma.cur[idx] == pos) {
            const uint64_t dc = cur + prices.dist_prices[bulatlz_deflate_dist_slot(pos - ma.pos[idx])];
            const uint32_t ml = std::min<uint32_t>(ma.len[idx], BULATLZ_OPT_PARSER_MAX_LEN);
            for (uint32_t l = eff_min; l <= ml; ++l) { dp[off + l] = std::min(dp[off + l], dc + lp[l]); }
            ++idx;
        }
        const uint32_t          cur4 = load_u32_virt(src, pos);
        const uint32_t          h    = hash3_bytes(pc[0], pc[1], pc[2], ht3_shift);
        const bulatlz_ht3_entry old  = ht3[h];
        ht3[h]                       = make_ht3_entry(pos + 1u, cur4);
        if (old.pos_p1 != 0u) {
            const uint32_t d = (pos + 1u) - old.pos_p1;
            if (d >= 1u && d <= short_max_dist) {
                uint8_t pm[4];
                std::memcpy(pm, &old.data4, sizeof(pm));
                uint32_t sl = 0u;
                while (sl < BULATLZ_HT3_SHORT_MAX_LEN && pc[sl] == pm[sl]) { ++sl; }
                if (sl >= eff_min) {
                    const uint64_t dc = cur + prices.dist_prices[bulatlz_deflate_dist_slot(d)];
                    for (uint32_t l = eff_min; l <= sl; ++l) { dp[off + l] = std::min(dp[off + l], dc + lp[l]); }
                }
            }
        }
    }
    return dp[n];
}

static uint64_t score_deflate_sequences(const uint8_t* src, uint32_t bstart, uint32_t blen,
                                        uint32_t min_l, const bulatlz_deflate_seq_buf& seqs,
                                        const bulatlz_opt_parser_prices& p, bool check_bytes) noexcept {
    uint64_t cost = 0u; uint32_t pos = bstart;
    for (size_t i = 0u; i < seqs.size; ++i) {
        const bulatlz_deflate_seq& s = seqs.data[i];
        for (uint32_t j = 0u; j < s.lit_len; ++j) { cost += (p.lit_prices[src[pos++]] >> 5); }
        if (s.match_len > 0u) {
            assert(s.match_len >= min_l && s.match_len <= BULATLZ_OPT_PARSER_MAX_LEN);
            assert(s.offset >= 1u && s.offset <= BDF_MAX_MATCH_OFFSET && s.offset <= pos);
            if (check_bytes) {
                assert(std::memcmp(src + pos, src + pos - s.offset, s.match_len) == 0);
            }
            cost += p.dist_prices[bulatlz_deflate_dist_slot(s.offset)];
            cost += (p.len_packed[bulatlz_opt_parser_dp_slot(s.match_len - 1u)] >> 5);
            pos += s.match_len;
        }
    }
    assert(pos == bstart + blen);
    return cost;
}

static int g_pass = 0, g_fail = 0;

static void check_s3_case(const char* label, const uint8_t* src, uint32_t start, uint32_t end,
                          const MatchArrays& ma, size_t nv, const bulatlz_opt_parser_prices& prices,
                          uint32_t short_max_dist, const std::vector<bulatlz_ht3_entry>& init_ht3,
                          uint32_t min_match_len = 3u, bool check_u64 = true, bool check_tb = true,
                          uint32_t ht3_bits = BULATLZ_DEFLATE_HT3_DEFAULT_BITS) {
    assert(init_ht3.size() == bulatlz_ht3_entries(ht3_bits));
    const uint32_t n = (end > start) ? (end - start) : 0u;
    const std::vector<StridedBatch> batches = build_strided_batches(start, end, ma, nv);
    std::vector<uint8_t>           ref_bl(n + 1u, 0xA5u);
    std::vector<uint32_t>          ref_sd(n + 1u, 0xCAFEBABEu);
    std::vector<bulatlz_ht3_entry> ref_ht3 = init_ht3;
    bulatlz_opt_parser_ctx ref_ctx = make_s3_ctx(
        src, nullptr, prices, start, end, short_max_dist, nullptr, ref_ht3.data(), nullptr, ht3_bits);
    uint64_t ref_cost = 0u;
    for (const StridedBatch& b : batches) {
        ref_ctx.matches    = b.buf.ptr();
        ref_ctx.pos_start  = b.pos_start;
        ref_ctx.pos_end    = b.pos_end;
        ref_ctx.match_idx  = 0u;
        ref_ctx.best_len   = n ? (ref_bl.data() + (b.pos_start - start)) : nullptr;
        ref_ctx.short_dist = n ? (ref_sd.data() + (b.pos_start - start)) : nullptr;
        ref_cost           = opt_parser_deflate_s3_ref_exact(&ref_ctx);
    }

    if (check_u64) {
        MatchArrays plain{{ma.cur.begin(), ma.cur.begin() + static_cast<ptrdiff_t>(nv)},
                          {ma.pos.begin(), ma.pos.begin() + static_cast<ptrdiff_t>(nv)},
                          {ma.len.begin(), ma.len.begin() + static_cast<ptrdiff_t>(nv)}};
        const uint64_t u64 = opt_parser_deflate_s3_ref_u64(src, start, end, plain, prices, short_max_dist, init_ht3, min_match_len, ht3_bits);
        if (ref_cost != u64) {
            std::fprintf(stderr, "[FAIL] %s: ref_exact=%llu != u64=%llu\n", label,
                         static_cast<unsigned long long>(ref_cost), static_cast<unsigned long long>(u64));
            ++g_fail;
            return;
        }
    }
    std::vector<bulatlz_ht3_entry> ht3(init_ht3.size());
    for (const KernelEntry& ke : kS3Kernels) {
        std::vector<uint8_t>  bl(n + 1u, 0x5Au);
        std::vector<uint32_t> sd(n + 1u, 0xDEADBEEFu);
        std::memcpy(ht3.data(), init_ht3.data(), init_ht3.size() * sizeof(bulatlz_ht3_entry));
        bulatlz_opt_parser_ctx ctx = make_s3_ctx(
            src, nullptr, prices, start, end, short_max_dist, nullptr, ht3.data(), nullptr, ht3_bits);
        uint64_t cost = 0u;
        for (const StridedBatch& b : batches) {
            ctx.matches    = b.buf.ptr();
            ctx.pos_start  = b.pos_start;
            ctx.pos_end    = b.pos_end;
            ctx.match_idx  = 0u;
            ctx.best_len   = n ? (bl.data() + (b.pos_start - start)) : nullptr;
            ctx.short_dist = n ? (sd.data() + (b.pos_start - start)) : nullptr;
            cost           = call_kernel_checked(ke.fn, &ctx);
        }
        const bool bl_ok  = !n || std::memcmp(bl.data(), ref_bl.data(), n) == 0;
        const bool sd_ok  = !n || std::memcmp(sd.data(), ref_sd.data(), n * sizeof(uint32_t)) == 0;
        const bool ht3_ok = ht3_equal(ht3, ref_ht3);
        const bool ok     = cost == ref_cost && ctx.cost_base == ref_ctx.cost_base && ctx.match_idx == ref_ctx.match_idx
                         && ctx.ht3_shift == ref_ctx.ht3_shift
                         && std::memcmp(ctx.dp, ref_ctx.dp, sizeof(ref_ctx.dp)) == 0 && bl_ok && sd_ok && ht3_ok;
        if (!ok) {
            std::fprintf(stderr, "[FAIL] %s (%s): cost=%llu(ref %llu) bl=%d sd=%d ht3=%d\n", label, ke.name,
                         static_cast<unsigned long long>(cost), static_cast<unsigned long long>(ref_cost),
                         bl_ok ? 1 : 0, sd_ok ? 1 : 0, ht3_ok ? 1 : 0);
            ++g_fail;
            continue;
        }
        if (check_tb && n > 0u && start == 0u && short_max_dist <= BDF_MAX_MATCH_OFFSET) {
            bl[n] = static_cast<uint8_t>(ctx.dp[0]);
            SeqBuf seqs; uint64_t lits = 0u, mats = 0u;
            assert(bulatlz_traceback_opt_parser_deflate_block(
                bl.data(), 0u, n, ma.cur.data(), ma.pos.data(), ma.len.data(), nv,
                sd.data(), &prices, &seqs.buf, &lits, &mats));
            const uint64_t tb_cost = score_deflate_sequences(src, 0u, n, min_match_len, seqs.buf, prices, false);
            if (tb_cost != cost) {
                std::fprintf(stderr, "[FAIL] %s (%s): tb=%llu != asm=%llu\n", label, ke.name,
                             static_cast<unsigned long long>(tb_cost), static_cast<unsigned long long>(cost));
                ++g_fail;
                continue;
            }
        }
        ++g_pass;
    }
}

#ifndef _WIN32
#  if defined(MAP_ANONYMOUS)
static constexpr int kMapAnon = MAP_ANONYMOUS;
#  else
static constexpr int kMapAnon = MAP_ANON;
#  endif
#endif
static void* vm_alloc(void* hint, size_t n) noexcept {
#ifdef _WIN32
    return VirtualAlloc(hint, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(hint, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | kMapAnon, -1, 0);
    return (p == MAP_FAILED) ? nullptr : p;
#endif
}
static void vm_free(void* p, size_t n) noexcept {
    if (!p) { return; }
#ifdef _WIN32
    (void)n; assert(VirtualFree(p, 0u, MEM_RELEASE) != 0);
#else
    assert(munmap(p, n) == 0);
#endif
}
static void vm_noaccess(void* p, size_t n) noexcept {
#ifdef _WIN32
    DWORD old = 0u; assert(VirtualProtect(p, n, PAGE_NOACCESS, &old) != 0);
#else
    assert(mprotect(p, n, PROT_NONE) == 0);
#endif
}

struct SandwichedGuardBuf {
    uint8_t* base = nullptr; size_t total = 0u, usable = 0u, ps = 0u;
    explicit SandwichedGuardBuf(size_t min_usable) {
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si); ps = static_cast<size_t>(si.dwPageSize);
#else
        ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
        usable = ((std::max<size_t>(min_usable, 1u) + ps - 1u) / ps) * ps;
        total  = usable + 2u * ps;
        base   = static_cast<uint8_t*>(vm_alloc(nullptr, total));
        assert(base != nullptr);
        vm_noaccess(base, ps); vm_noaccess(base + ps + usable, ps);
    }
    ~SandwichedGuardBuf() { vm_free(base, total); }
    uint8_t* head() const noexcept { return base + ps; }
    uint8_t* tail_aligned(size_t len) const noexcept { assert(len <= usable); return head() + (usable - len); }
};

// Test 1: Empty calls (NULL ht3/short_dist/best_len), odd/even/1/0 counts, ht3_bits 1..24, pure k2..k5 invariance
static void test_empty_and_sizes() {
    assert(BULATLZ_HT3_MIN_BITS == 1u && BULATLZ_HT3_MAX_BITS == 24u);
    assert(BULATLZ_DEFLATE_HT3_DEFAULT_BITS == 13u && BULATLZ_ZSTD_HT3_DEFAULT_BITS == 14u);
    assert(BULATLZ_HT3_SHORT_MAX_LEN == 4u && BULATLZ_HT3_SHORT_LEN_SHIFT == 29u);
    assert(BULATLZ_HT3_SHORT_DIST_MASK == 0x1FFFFFFFu && BULATLZ_HT3_SHORT_MAX_DIST == 0x1FFFFFFFu);
    assert(BULATLZ_HT3_S3_PREFETCH_DIST == 2u && BULATLZ_HT3_S3_ASM_MARGIN == 5u && BULATLZ_HT3_WARMUP_MULT == 8u);
    assert(bulatlz_ht3_entries(1u) == 2u && bulatlz_ht3_bytes(1u) == 16u && bulatlz_ht3_shift(1u) == 31u);
    assert(bulatlz_ht3_entries(13u) == 8192u && bulatlz_ht3_bytes(13u) == 65536u && bulatlz_ht3_shift(13u) == 19u);
    assert(bulatlz_ht3_entries(24u) == (1u << 24) && bulatlz_ht3_bytes(24u) == (128ULL << 20) && bulatlz_ht3_shift(24u) == 8u);

    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    for (const KernelEntry& ke : kS3Kernels) {
        for (int mode = 0; mode < 2; ++mode) {
            bulatlz_opt_parser_ctx ctx{};
            ctx.prices = &prices; ctx.cost_base = 12345u;
            ctx.pos_start = mode ? 20u : 10u; ctx.pos_end = 10u; ctx.match_idx = 7u;
            ctx.dp[0] = (mode ? 2000u : 500u) << 5; ctx.short_max_dist = 32767u;
            ctx.ht3_shift = bulatlz_ht3_shift(BULATLZ_DEFLATE_HT3_DEFAULT_BITS);
            assert(call_kernel_checked(ke.fn, &ctx) == deflate_ctx_end_cost(ctx) && ctx.match_idx == 7u);
            ++g_pass;
        }
    }
    std::vector<uint8_t> src(160u);
    static constexpr const char kPat[] = "abcXYZ1234abcXYZ1234def567890def567890";
    for (size_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(kPat[i % (sizeof(kPat) - 1u)]); }
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
    for (uint32_t n : {0u, 1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 34u, 35u, 100u}) {
        MatchArrays ma_e, ma_s; ma_e.append_sentinels();
        for (uint32_t p = 10u; p < n; p += 7u) { ma_s.push(p, p - 10u, 10u); }
        const size_t nv = ma_s.cur.size(); ma_s.append_sentinels();
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "df_s3_empty_n=%u", n);
        check_s3_case(lbl, src.data(), 0u, n, ma_e, 0u, prices, 32767u, empty_ht3);
        std::snprintf(lbl, sizeof(lbl), "df_s3_sparse_n=%u", n);
        check_s3_case(lbl, src.data(), 0u, n, ma_s, nv, prices, 32767u, empty_ht3);
    }
    // Dynamic ht3_bits boundaries {1, 10, 13, 18, 24} + pure k2..k5 invariance
    {
        MatchArrays ma; ma.push(20u, 10u, 10u); const size_t nv = ma.cur.size(); ma.append_sentinels();
        StridedMatchBuf smb; smb.pack(ma, 0u, nv);
        for (uint32_t bits : {1u, 10u, 13u, 18u, 24u}) {
            const std::vector<bulatlz_ht3_entry> eht(bulatlz_ht3_entries(bits), bulatlz_ht3_entry{0u, 0u});
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "df_s3_ht3b%u_n64", bits);
            check_s3_case(lbl, src.data(), 0u, 64u, ma, nv, prices, 32767u, eht, 3u, true, true, bits);
            std::snprintf(lbl, sizeof(lbl), "df_s3_ht3b%u_n17", bits);
            check_s3_case(lbl, src.data(), 0u, 17u, ma, nv, prices, 32767u, eht, 3u, true, true, bits);
            if (bits == 24u) {
                std::vector<uint8_t> bl(64u); std::vector<uint32_t> sd(64u);
                std::vector<bulatlz_ht3_entry> ht24(bulatlz_ht3_entries(24u), bulatlz_ht3_entry{0u, 0u});
                bulatlz_opt_parser_ctx c24 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 32767u, bl.data(), ht24.data(), sd.data(), 24u);
                (void)call_kernel_checked(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, &c24);
                bool hit_hi = false;
                for (uint32_t i = 65536u; i < ht24.size(); ++i) { if (ht24[i].pos_p1 != 0u) { hit_hi = true; break; } }
                assert(hit_hi);
                ++g_pass;
            }
        }
        for (const KernelEntry& ke : kPureKernels) {
            std::vector<uint8_t> bl0(64u, 0xAAu), bl1(64u, 0x55u);
            bulatlz_opt_parser_ctx c0 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 0u, bl0.data(), nullptr, nullptr);
            bulatlz_opt_parser_ctx c1 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 0x1FFFFFFFu, bl1.data(), nullptr, nullptr);
            c0.ht3_shift = 0u; c1.ht3_shift = 0xDEADBEEFu;
            assert(call_kernel_checked(ke.fn, &c0) == call_kernel_checked(ke.fn, &c1) && bl0 == bl1 && c1.ht3_shift == 0xDEADBEEFu
                   && std::memcmp(c0.dp, c1.dp, sizeof(c0.dp)) == 0);
            ++g_pass;
        }
    }
}

// Test 2: Exact short match lengths 0..4, 5..16 clamp to 4, packed short_dist[], and 3-byte hash collisions
static void test_short_match_lengths_and_hash3() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    for (uint32_t b = 0u; b < 256u; ++b) { prices.lit_prices[b] = 3000u << 5; }
    static constexpr uint8_t kPat16[16] = {
        0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u,
        0x99u, 0xAAu, 0xBBu, 0xCCu, 0xDDu, 0xEEu, 0x12u, 0x34u
    };
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS);
    for (uint32_t target_len : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u}) {
        std::vector<uint8_t> src(128u);
        for (uint32_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(0x40u + (i * 13u + 5u) % 120u); }
        const uint32_t pos_a = 8u, pos_b = 48u;
        std::memcpy(src.data() + pos_a, kPat16, 16u);
        std::memcpy(src.data() + pos_b, kPat16, 16u);
        if (target_len < 16u) { src[pos_b + target_len] ^= 0xFFu; }
        const uint32_t hb = hash3_bytes(src[pos_b], src[pos_b + 1u], src[pos_b + 2u]);
        std::vector<bulatlz_ht3_entry> init_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
        if (target_len < 3u) { init_ht3[hb] = make_ht3_entry(pos_a + 1u, load_u32_virt(src.data(), pos_a)); }
        MatchArrays ma; ma.append_sentinels();
        StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "df_s3_lcp_%u", target_len);
        check_s3_case(lbl, src.data(), 0u, 80u, ma, 0u, prices, 32767u, init_ht3);

        // Single-step probe verifying packed short_dist[] and every dp[32] lane (exact 3..min(L,4), never >= 5)
        for (const KernelEntry& ke : kS3Kernels) {
            std::vector<bulatlz_ht3_entry> pht3(def_entries, bulatlz_ht3_entry{0u, 0u});
            pht3[hb] = make_ht3_entry(pos_a + 1u, load_u32_virt(src.data(), pos_a));
            uint8_t bl1 = 0u; uint32_t sd1 = 0u;
            bulatlz_opt_parser_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, pos_b, pos_b + 1u, 32767u, &bl1, pht3.data(), &sd1);
            (void)call_kernel_checked(ke.fn, &ctx);
            const uint32_t exp_slen = std::min<uint32_t>(target_len, BULATLZ_HT3_SHORT_MAX_LEN);
            assert(sd1 == pack_short_dist(exp_slen, pos_b - pos_a));
            assert(pht3[hb].pos_p1 == pos_b + 1u && pht3[hb].data4 == load_u32_virt(src.data(), pos_b));
            const uint32_t exp_max = (target_len < 3u) ? 0u : exp_slen;
            const uint32_t dp_p = prices.dist_prices[bulatlz_deflate_dist_slot(pos_b - pos_a)];
            for (uint32_t len = 2u; len <= 32u; ++len) {
                const uint32_t k = len - 1u, dp_v = ctx.dp[bulatlz_opt_parser_dp_slot(k)];
                const uint64_t c = ctx.cost_base + static_cast<uint64_t>(dp_v >> 5);
                if (len >= 3u && len <= exp_max) {
                    assert(c == static_cast<uint64_t>(dp_p) + (prices.len_packed[bulatlz_opt_parser_dp_slot(k)] >> 5));
                    assert((dp_v & 31u) == k);
                } else {
                    const uint64_t min_inf = (len < 3u)
                                                 ? static_cast<uint64_t>(BULATLZ_OPT_PARSER_INVALID_LEN_PACKED >> 5)
                                                 : 0x00800000ULL;
                    assert(c >= min_inf);
                }
            }
        }
        ++g_pass;
    }
    // Natural 3-byte hash collisions (L=0, L=1, L=2) + byte-3 independence (slen=3)
    const uint32_t th = hash3_bytes(0x11u, 0x22u, 0x33u);
    uint8_t c0[3]{}, c1[3]{}, c2[3]{}; bool f0 = false, f1 = false, f2 = false;
    for (uint32_t x2 = 0u; x2 < 256u && !(f0 && f1 && f2); ++x2) {
        if (!f2 && x2 != 0x33u && hash3_bytes(0x11u, 0x22u, static_cast<uint8_t>(x2)) == th) {
            c2[0] = 0x11u; c2[1] = 0x22u; c2[2] = static_cast<uint8_t>(x2); f2 = true;
        }
        for (uint32_t x1 = 0u; x1 < 256u && !(f0 && f1); ++x1) {
            if (!f0 && hash3_bytes(0x12u, static_cast<uint8_t>(x1), static_cast<uint8_t>(x2)) == th) {
                c0[0] = 0x12u; c0[1] = static_cast<uint8_t>(x1); c0[2] = static_cast<uint8_t>(x2); f0 = true;
            }
            if (!f1 && x1 != 0x22u && hash3_bytes(0x11u, static_cast<uint8_t>(x1), static_cast<uint8_t>(x2)) == th) {
                c1[0] = 0x11u; c1[1] = static_cast<uint8_t>(x1); c1[2] = static_cast<uint8_t>(x2); f1 = true;
            }
        }
    }
    assert(f0 && f1);
    std::vector<uint8_t> src(96u);
    for (uint32_t i = 0u; i < 96u; ++i) { src[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu); }
    src[10] = 0x11u; src[11] = 0x22u; src[12] = 0x33u; src[13] = 0x00u;
    src[20] = 0x11u; src[21] = 0x22u; src[22] = 0x33u; src[23] = 0xFFu;
    src[30] = c0[0]; src[31] = c0[1]; src[32] = c0[2]; src[33] = 0xAAu;
    src[40] = c1[0]; src[41] = c1[1]; src[42] = c1[2]; src[43] = 0x55u;
    if (f2) { src[50] = c2[0]; src[51] = c2[1]; src[52] = c2[2]; src[53] = 0x77u; }
    MatchArrays ma; ma.append_sentinels();
    StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
    check_s3_case("df_s3_hash3_collisions", src.data(), 0u, 64u, ma, 0u, prices, 32767u, empty_ht3);
    std::vector<uint8_t> bl(64u); std::vector<uint32_t> sd(64u);
    std::vector<bulatlz_ht3_entry> ht3 = empty_ht3;
    bulatlz_opt_parser_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, 0u, 64u, 32767u, bl.data(), ht3.data(), sd.data());
    (void)call_kernel_checked(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, &ctx);
    assert(sd[20] == pack_short_dist(3u, 10u));
    assert(sd[30] == pack_short_dist(0u, 10u));
    assert(sd[40] == pack_short_dist(0u, 10u));
    const std::vector<bulatlz_ht3_entry> empty_ht3_1(2u, bulatlz_ht3_entry{0u, 0u});
    check_s3_case("df_s3_hash3_bits1", src.data(), 0u, 64u, ma, 0u, prices, 32767u, empty_ht3_1, 3u, true, true, 1u);
    ++g_pass;
}

// Test 3: short_max_dist boundaries {0, 1, 8, 32767, 0x1FFFFFFF}, all dist slots & dist=0 slot-63 masking
static void test_short_max_dist_and_slots() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    // Distinct small prices for every dist slot 0..63 (including slot 63 = 0 to prove dist==0 is masked by inv_m[0])
    for (uint32_t s = 0u; s < 63u; ++s) { prices.dist_prices[s] = static_cast<uint16_t>(100u + s * 37u); }
    prices.dist_prices[63u] = 0u;

    MatchArrays ma; ma.append_sentinels();
    StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});

    {
        std::vector<uint8_t> src(48u, static_cast<uint8_t>('A'));
        check_s3_case("df_s3_max_dist_0", src.data(), 0u, 32u, ma, 0u, prices, 0u, empty_ht3);
        std::vector<uint8_t> bl(32u); std::vector<uint32_t> sd(32u, 99u);
        std::vector<bulatlz_ht3_entry> ht3 = empty_ht3;
        bulatlz_opt_parser_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, 0u, 32u, 0u, bl.data(), ht3.data(), sd.data());
        (void)call_kernel_checked(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, &ctx);
        for (uint32_t v : sd) { assert(v == 0u); }
        ++g_pass;
    }
    static constexpr uint8_t kTag[8] = {0xE1u, 0xE2u, 0xE3u, 0xE4u, 0xE5u, 0xE6u, 0xE7u, 0xE8u};
    uint32_t tag4 = 0u; std::memcpy(&tag4, kTag, sizeof(tag4));
    const uint32_t h_tag = hash3_bytes(kTag[0], kTag[1], kTag[2]);
    for (uint32_t max_d : {1u, 8u, 32767u}) {
        std::vector<uint8_t> src(max_d + 40u);
        for (uint32_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(0x30u + (i * 37u + 11u) % 100u); }
        std::memcpy(src.data(), kTag, 8u); std::memcpy(src.data() + max_d, kTag, 8u);
        std::vector<bulatlz_ht3_entry> ht3_mp1(def_entries, bulatlz_ht3_entry{0u, 0u});
        ht3_mp1[h_tag] = make_ht3_entry(1u, tag4);
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "df_s3_maxd_%u_accept", max_d);
        check_s3_case(lbl, src.data(), max_d, max_d + 4u, ma, 0u, prices, max_d, ht3_mp1, 3u, true, false);
        std::memcpy(src.data() + max_d + 1u, kTag, 8u);
        std::snprintf(lbl, sizeof(lbl), "df_s3_maxd_%u_reject", max_d);
        check_s3_case(lbl, src.data(), max_d + 1u, max_d + 5u, ma, 0u, prices, max_d, ht3_mp1, 3u, true, false);
        std::snprintf(lbl, sizeof(lbl), "df_s3_maxd_%u_empty", max_d);
        check_s3_case(lbl, src.data(), max_d, max_d + 4u, ma, 0u, prices, max_d, empty_ht3, 3u, true, false);
    }

    // Distance slot boundaries in short slot across DEFLATE 0..29 + extended up to 0x1FFFFFFF (slot 57) + reject 0x20000000
    std::vector<uint8_t> win(32u, 0x22u);
    std::memcpy(win.data(), kTag, 8u);
    std::vector<uint32_t> slot_dists = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 13u, 16u, 17u,
                                        256u, 257u, 16384u, 16385u, 24576u, 24577u, 32767u, 32768u,
                                        65536u, (1u << 20), 0x1FFFFFFFu, 0x20000000u, 0x7FFFFFFFu};
    for (uint32_t d : slot_dists) {
        const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(
            reinterpret_cast<uintptr_t>(win.data()) - static_cast<uintptr_t>(d));
        std::vector<bulatlz_ht3_entry> init_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
        init_ht3[h_tag] = make_ht3_entry(1u, tag4);
        const uint32_t exp_sd = (d <= BULATLZ_HT3_SHORT_MAX_DIST) ? pack_short_dist(4u, d) : 0u;
        char lbl[64]; std::snprintf(lbl, sizeof(lbl), "df_s3_slot_d=%u", d);
        check_s3_case(lbl, vsrc, d, d + 2u, ma, 0u, prices, BULATLZ_HT3_SHORT_MAX_DIST, init_ht3, 3u, true, false);
        std::vector<uint8_t> bl(2u, 0u); std::vector<uint32_t> sd(2u, 0xBADu);
        std::vector<bulatlz_ht3_entry> ht3 = init_ht3;
        bulatlz_opt_parser_ctx ctx = make_s3_ctx(vsrc, smb_empty.ptr(), prices, d, d + 2u, BULATLZ_HT3_SHORT_MAX_DIST, bl.data(), ht3.data(), sd.data());
        (void)call_kernel_checked(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, &ctx);
        assert(sd[0] == exp_sd && ht3[h_tag].pos_p1 == d + 1u && ht3[h_tag].data4 == tag4);
        ++g_pass;
    }
}

// Test 4: Competition between short matches and 0/1/2/3/4/6 Pass 2 matches (.slow) + non-monotonic dist_prices
static void test_pass2_competition_and_slow() {
    std::vector<uint8_t> src(400u);
    for (uint32_t i = 0u; i < 400u; ++i) { src[i] = static_cast<uint8_t>('a' + (i % 4u)); }
    bulatlz_opt_parser_prices p_std{}, p_nm{};
    bulatlz_init_deflate_static_prices(&p_std, 3u);
    p_nm = p_std;
    p_nm.dist_prices[0u] = 5000u; p_nm.dist_prices[3u] = 4500u;
    p_nm.dist_prices[8u] = 300u;  p_nm.dist_prices[10u] = 150u;
    const bulatlz_opt_parser_prices* psets[2] = {&p_std, &p_nm};
    const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
    const std::vector<bulatlz_ht3_entry> empty_ht3_10(bulatlz_ht3_entries(10u), bulatlz_ht3_entry{0u, 0u});
    for (int pi = 0; pi < 2; ++pi) {
        for (uint32_t tpos : {160u, 161u, 180u}) {
            const uint32_t n = (tpos == 180u) ? 181u : 220u;
            for (uint32_t cnt : {0u, 1u, 2u, 3u, 4u, 6u}) {
                MatchArrays ma;
                for (uint32_t m = 0u; m < cnt; ++m) { ma.push(tpos, tpos - 4u * (1u + m * 6u), 4u + m * 5u); }
                if (tpos + 3u < n) { ma.push(tpos + 3u, tpos + 3u - 8u, 12u); }
                const size_t nv = ma.cur.size(); ma.append_sentinels();
                char lbl[48]; std::snprintf(lbl, sizeof(lbl), "df_s3_comp_p%d_%u_%u", pi, tpos, cnt);
                check_s3_case(lbl, src.data(), 0u, n, ma, nv, *psets[pi], 32767u, empty_ht3);
                if (pi == 0 && tpos == 161u) {
                    std::snprintf(lbl, sizeof(lbl), "df_s3_comp_b10_%u", cnt);
                    check_s3_case(lbl, src.data(), 0u, n, ma, nv, *psets[pi], 32767u, empty_ht3_10, 3u, true, true, 10u);
                }
            }
        }
    }
}

// Test 5: Streaming across renorm chunk (4096), OUT_STRIDE limits & wrapped virtual src base (2/4 GiB, UINT32_MAX-1)
static void test_streaming_and_virtual_base() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});

    // 5a. Multi-chunk streaming across 4096 renorm boundary with persistent ht3 (ht3_bits in {1, 10, 13})
    {
        constexpr uint32_t N = 9000u;
        XorShift64 rng(0xFEEDFACE87654321ULL);
        std::vector<uint8_t> src(N + 16u);
        for (uint8_t& b : src) { b = static_cast<uint8_t>('A' + (rng.u32() % 10u)); }
        MatchArrays ma;
        for (uint32_t p = 16u; p < N; ++p) {
            if ((rng.u32() & 7u) == 0u) {
                const uint32_t cnt = 1u + (rng.u32() % 5u);
                if (ma.cur.size() + cnt > kMaxBatchMatches) { break; }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    ma.push(p, p - (1u + (rng.u32() % std::min<uint32_t>(p, 2048u))), 4u + (rng.u32() % 30u));
                }
            }
        }
        const size_t nv = ma.cur.size();
        assert(nv <= kMaxBatchMatches);
        StridedMatchBuf smb; smb.pack(ma, 0u, nv);
        const uint32_t steps[] = {1u, 2u, 3u, 7u, 17u, 33u, 4095u, 4096u, 4097u};
        for (uint32_t ht3_bits : {1u, 10u, 13u}) {
            const std::vector<bulatlz_ht3_entry> eht(bulatlz_ht3_entries(ht3_bits), bulatlz_ht3_entry{0u, 0u});
            const uint64_t u64 = opt_parser_deflate_s3_ref_u64(src.data(), 0u, N, ma, prices, 4096u, eht, 3u, ht3_bits);
            for (const KernelEntry& ke : kS3Kernels) {
                std::vector<uint8_t> s_bl(N), c_bl(N);
                std::vector<uint32_t> s_sd(N), c_sd(N);
                std::vector<bulatlz_ht3_entry> s_ht = eht, c_ht = eht;
                bulatlz_opt_parser_ctx single = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, N, 4096u, s_bl.data(), s_ht.data(), s_sd.data(), ht3_bits);
                const uint64_t sc = call_kernel_checked(ke.fn, &single);
                bulatlz_opt_parser_ctx stream = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 0u, 4096u, nullptr, c_ht.data(), nullptr, ht3_bits);
                uint64_t cc = 0u;
                for (uint32_t pos = 0u, si = 0u; pos < N;) {
                    const uint32_t nxt = std::min<uint32_t>(pos + steps[si++ % 9u], N);
                    stream.pos_start = pos; stream.pos_end = nxt;
                    stream.best_len = c_bl.data() + pos; stream.short_dist = c_sd.data() + pos;
                    cc = call_kernel_checked(ke.fn, &stream); pos = nxt;
                }
                assert(sc == u64 && cc == u64 && single.match_idx == nv && stream.match_idx == nv);
                assert(single.cost_base == stream.cost_base);
                assert(std::memcmp(single.dp, stream.dp, sizeof(single.dp)) == 0 && s_sd == c_sd && ht3_equal(s_ht, c_ht));
                for (uint32_t i = 0u; i < N; ++i) { assert((s_bl[i] & 31u) == (c_bl[i] & 31u)); }
                ++g_pass;
            }
        }
        // Exact OUT_STRIDE capacity boundary: 16400-(K+1) valid matches + (K+1) sentinels flush against +65600B pos plane
        for (const KernelEntry& ke : kS3Kernels) {
            const size_t sentinel_pad = static_cast<size_t>(ke.K) + 1u;
            const size_t max_valid    = BULATLZ_OUT_STRIDE_U32 - sentinel_pad;
            constexpr uint32_t kCapN  = 4500u;
            MatchArrays cap_ma;
            for (size_t i = 0u; i < max_valid; ++i) {
                const uint32_t p = 32u + static_cast<uint32_t>(i / 4u);
                cap_ma.push(p, p - (1u + static_cast<uint32_t>(i % 31u)), 4u + static_cast<uint32_t>(i % 29u));
            }
            StridedMatchBuf cap_smb; cap_smb.pack(cap_ma, 0u, max_valid, sentinel_pad);
            std::vector<uint8_t>  rbl(kCapN, 0xA5u), abl(kCapN, 0x5Au);
            std::vector<uint32_t> rsd(kCapN), asd(kCapN);
            std::vector<bulatlz_ht3_entry> rht = empty_ht3, aht = empty_ht3;
            bulatlz_opt_parser_ctx rctx = make_s3_ctx(src.data(), cap_smb.ptr(), prices, 0u, kCapN, 4096u, rbl.data(), rht.data(), rsd.data());
            bulatlz_opt_parser_ctx actx = make_s3_ctx(src.data(), cap_smb.ptr(), prices, 0u, kCapN, 4096u, abl.data(), aht.data(), asd.data());
            const uint64_t rc = opt_parser_deflate_s3_ref_exact(&rctx);
            const uint64_t ac = call_kernel_checked(ke.fn, &actx);
            const uint64_t uc = opt_parser_deflate_s3_ref_u64(src.data(), 0u, kCapN, cap_ma, prices, 4096u, empty_ht3);
            assert(ac == rc && rc == uc && actx.match_idx == max_valid && abl == rbl && asd == rsd && ht3_equal(aht, rht));
            assert(std::memcmp(actx.dp, rctx.dp, sizeof(rctx.dp)) == 0);
            ++g_pass;
        }
    }
    // 5b. Wrapped virtual src base near/crossing 2 GiB, near 4 GiB, and exact pos_end == UINT32_MAX - 1
    {
        XorShift64 rng(0xABCDEF0198765432ULL);
        std::vector<uint8_t> raw(1040u);
        for (uint8_t& b : raw) { b = static_cast<uint8_t>('A' + (rng.u32() % 6u)); }
        const struct { uint32_t base, n; } wraps[] = {
            {0x7FFFFE00u, 1024u}, {0xFFFFF800u, 1024u}, {0xFFFFFFFEu - 17u, 17u}, {0xFFFFFFFEu - 16u, 16u},
        };
        for (const auto& wc : wraps) {
            MatchArrays ma0, ma1;
            for (uint32_t p = 4u; p < wc.n; p += 5u) {
                const uint32_t d = 1u + (p % 4u);
                ma0.push(p, p - d, 7u); ma1.push(wc.base + p, wc.base + p - d, 7u);
            }
            StridedMatchBuf smb0, smb1;
            smb0.pack(ma0, 0u, ma0.cur.size()); smb1.pack(ma1, 0u, ma1.cur.size());
            const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<uintptr_t>(raw.data()) - static_cast<uintptr_t>(wc.base));
            for (const KernelEntry& ke : kS3Kernels) {
                std::vector<uint8_t> bl0(wc.n), bl1(wc.n);
                std::vector<uint32_t> sd0(wc.n), sd1(wc.n);
                std::vector<bulatlz_ht3_entry> ht0 = empty_ht3, ht1 = empty_ht3;
                bulatlz_opt_parser_ctx c0 = make_s3_ctx(raw.data(), smb0.ptr(), prices, 0u, wc.n, 256u, bl0.data(), ht0.data(), sd0.data());
                bulatlz_opt_parser_ctx c1 = make_s3_ctx(vsrc, smb1.ptr(), prices, wc.base, wc.base + wc.n, 256u, bl1.data(), ht1.data(), sd1.data());
                assert(call_kernel_checked(ke.fn, &c0) == call_kernel_checked(ke.fn, &c1) && bl0 == bl1 && sd0 == sd1 && c0.cost_base == c1.cost_base);
                for (size_t i = 0u; i < ht0.size(); ++i) {
                    assert(ht1[i].pos_p1 == (ht0[i].pos_p1 ? (ht0[i].pos_p1 + wc.base) : 0u));
                    assert(ht1[i].data4 == ht0[i].data4);
                }
                ++g_pass;
            }
        }
    }
}

// Test 6: Hardware guard pages before buf[0], at pos_end + 5, dual guard, and flush after 16 B ht3 (ht3_bits=1)
static void test_guard_pages() {
    bulatlz_opt_parser_prices prices{};
    bulatlz_init_deflate_static_prices(&prices, 3u);
    SandwichedGuardBuf sand(8192u);
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
    MatchArrays ma_empty; ma_empty.append_sentinels();

    // 6a. Leading guard flush before buf[0] (incl. in-dict match_pos strictly inside leading NOACCESS page)
    uint8_t* const head = sand.head();
    for (uint32_t i = 0u; i < 256u; ++i) { head[i] = static_cast<uint8_t>('A' + (i % 5u)); }
    check_s3_case("df_s3_guard_head_empty", head, 0u, 128u, ma_empty, 0u, prices, 32767u, empty_ht3);
    const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(head) - 1000u);
    check_s3_case("df_s3_guard_head_maxd0", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 0u,
                  std::vector<bulatlz_ht3_entry>(def_entries, make_ht3_entry(999u, 0x41424344u)), 3u, true, false);
    check_s3_case("df_s3_guard_head_ood", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 499u,
                  std::vector<bulatlz_ht3_entry>(def_entries, make_ht3_entry(501u, 0x41424344u)), 3u, true, false);
    {
        std::vector<bulatlz_ht3_entry> ht_in_guard(def_entries, bulatlz_ht3_entry{0u, 0u});
        const uint32_t head4 = load_u32_virt(head, 0u);
        ht_in_guard[hash3_u32(head4)] = make_ht3_entry(501u, head4);
        check_s3_case("df_s3_guard_head_indict_no_src_read", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 500u,
                      ht_in_guard, 3u, true, false);
    }

    // 6b. Trailing guard flush EXACTLY at src + pos_end + 5 (BULATLZ_HT3_S3_ASM_MARGIN)
    for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 64u, 65u, 128u}) {
        uint8_t* const buf = sand.tail_aligned(static_cast<size_t>(n) + BULATLZ_HT3_S3_ASM_MARGIN);
        for (uint32_t i = 0u; i < n + BULATLZ_HT3_S3_ASM_MARGIN; ++i) { buf[i] = static_cast<uint8_t>('A' + (i % 3u)); }
        MatchArrays ma;
        if (n >= 6u) { ma.push(n - 1u, n - 4u, 8u); }
        const size_t nv = ma.cur.size(); ma.append_sentinels();
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "df_s3_guard_tail_p5_n=%u", n);
        check_s3_case(lbl, buf, 0u, n, ma, nv, prices, 32767u, empty_ht3);
    }

    // 6c. Simultaneous leading AND trailing guard (buf[-1] and buf[pos_end + 5] both NOACCESS)
    for (uint32_t i = 0u; i < sand.usable; ++i) { head[i] = static_cast<uint8_t>('a' + (i % 7u)); }
    check_s3_case("df_s3_guard_dual_exact", head, 0u,
                  static_cast<uint32_t>(sand.usable - BULATLZ_HT3_S3_ASM_MARGIN),
                  ma_empty, 0u, prices, 32767u, empty_ht3);

    // 6d. 16-byte ht3 (ht3_bits=1, 2 x 8 B slots, ht3_shift=31) flush against trailing guard page
    const size_t ht3_min_bytes = static_cast<size_t>(bulatlz_ht3_bytes(1u));
    SandwichedGuardBuf ht3_guard(ht3_min_bytes);
    bulatlz_ht3_entry* const ht3_tail = reinterpret_cast<bulatlz_ht3_entry*>(ht3_guard.tail_aligned(ht3_min_bytes));
    StridedMatchBuf smb_empty; smb_empty.pack(ma_empty, 0u, 0u);
    std::vector<uint8_t> bl(128u); std::vector<uint32_t> sd(128u);
    for (const KernelEntry& ke : kS3Kernels) {
        ht3_tail[0] = make_ht3_entry(0u, 0u);
        ht3_tail[1] = make_ht3_entry(0u, 0u);
        bulatlz_opt_parser_ctx ctx = make_s3_ctx(head, smb_empty.ptr(), prices, 0u, 128u, 32767u, bl.data(), ht3_tail, sd.data(), 1u);
        (void)call_kernel_checked(ke.fn, &ctx);
        assert(ht3_tail[0].pos_p1 != 0u && ht3_tail[1].pos_p1 != 0u);
        ++g_pass;
    }
}

// Test 7: Randomized differential fuzzing across s3_k2/k3/k4/k5 and ht3_bits {1..18} (incl. chunked splits)
static void test_random_fuzz() {
    XorShift64 rng(0x55AA33CC99EE7711ULL);
    const uint32_t dist_pool[] = {0u, 1u, 2u, 7u, 16u, 64u, 256u, 4096u, 32767u};
    const uint32_t ht3_pool[]  = {1u, 2u, 7u, 10u, 13u, 16u, 18u};
    for (uint32_t trial = 0u; trial < 40u; ++trial) {
        const uint32_t ht3_bits = ht3_pool[trial % (sizeof(ht3_pool) / sizeof(ht3_pool[0]))];
        const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(ht3_bits), bulatlz_ht3_entry{0u, 0u});
        const uint32_t min_l = 3u + (trial % 3u);
        const uint32_t n     = (trial == 39u) ? 4105u : (1u + (rng.u32() % 512u));
        const uint32_t max_d = dist_pool[rng.range(sizeof(dist_pool) / sizeof(dist_pool[0]))];
        bulatlz_opt_parser_prices prices{};
        bulatlz_init_deflate_static_prices(&prices, min_l);
        for (uint32_t b = 0u; b < 256u; ++b) { prices.lit_prices[b] = (rng.u32() % 2800u) << 5; }
        for (uint32_t s = 0u; s < 64u; ++s) { prices.dist_prices[s] = static_cast<uint16_t>(100u + (rng.u32() % 8000u)); }
        for (uint32_t l = min_l; l <= 32u; ++l) {
            const uint32_t k = l - 1u;
            prices.len_packed[bulatlz_opt_parser_dp_slot(k)] = ((50u + (rng.u32() % 2800u)) << 5) | k;
        }
        std::vector<uint8_t> src(n + 16u);
        for (uint8_t& b : src) { b = static_cast<uint8_t>('a' + (rng.u32() % (3u + (trial % 6u)))); }
        MatchArrays ma;
        for (uint32_t p = 1u; p < n; ++p) {
            if ((rng.u32() & 3u) != 0u) { continue; }
            for (uint32_t m = 0u, cnt = 1u + (rng.u32() % 10u); m < cnt; ++m) {
                ma.push(p, p - (1u + (rng.u32() % std::min<uint32_t>(p, 32768u))), 1u + (rng.u32() % 48u));
            }
        }
        const size_t nv = ma.cur.size(); ma.append_sentinels();
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "df_s3_fuzz_t%u_b%u_n=%u", trial, ht3_bits, n);
        check_s3_case(lbl, src.data(), 0u, n, ma, nv, prices, max_d, empty_ht3, min_l, true, true, ht3_bits);
        if ((trial & 3u) == 0u && n >= 4u) {
            assert(nv <= kMaxBatchMatches);
            StridedMatchBuf smb; smb.pack(ma, 0u, nv);
            const KernelEntry& ke = kS3Kernels[trial % 4u];
            std::vector<uint8_t> bl0(n), bl1(n);
            std::vector<uint32_t> sd0(n), sd1(n);
            std::vector<bulatlz_ht3_entry> ht0 = empty_ht3, ht1 = empty_ht3;
            bulatlz_opt_parser_ctx c0 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, n, max_d, bl0.data(), ht0.data(), sd0.data(), ht3_bits);
            const uint64_t r0 = call_kernel_checked(ke.fn, &c0);
            bulatlz_opt_parser_ctx c1 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 0u, max_d, nullptr, ht1.data(), nullptr, ht3_bits);
            uint64_t r1 = 0u;
            for (uint32_t pos = 0u; pos < n;) {
                const uint32_t nxt = std::min<uint32_t>(pos + 1u + (rng.u32() % 23u), n);
                c1.pos_start = pos; c1.pos_end = nxt; c1.best_len = bl1.data() + pos; c1.short_dist = sd1.data() + pos;
                r1 = call_kernel_checked(ke.fn, &c1); pos = nxt;
            }
            assert(r0 == r1 && sd0 == sd1 && ht3_equal(ht0, ht1));
            for (uint32_t i = 0u; i < n; ++i) { assert((bl0[i] & 31u) == (bl1[i] & 31u)); }
            ++g_pass;
        }
    }
}

static std::vector<uint8_t> make_text_payload(uint32_t n, uint32_t overrun, uint64_t seed) {
    std::vector<uint8_t> buf(static_cast<size_t>(n) + overrun);
    XorShift64 rng(seed);
    static constexpr const char* kShort[] = {
        "the", "and", "for", "int", "var", "key", "val", "end", "str", "len",
        "pos", "buf", "cat", "dog", "run", "set", "get", "map", "bit", "xor"
    };
    static constexpr const char* kLong[] = {"optimal parser deflate ", "branchless avx2 kernel ", "adaptive huffman block "};
    for (uint32_t w = 0u; w < n;) {
        const uint32_t r = rng.u32() % 10u;
        if (r < 6u) {
            const char* t = kShort[rng.range(20u)];
            const size_t cp = std::min<size_t>(std::strlen(t), n - w);
            std::memcpy(buf.data() + w, t, cp); w += static_cast<uint32_t>(cp);
            if (w < n) { buf[w++] = static_cast<uint8_t>(0x80u + (rng.u32() & 0x7Fu)); }
        } else if (r < 8u) {
            const char* t = kLong[rng.range(3u)];
            const size_t cp = std::min<size_t>(std::strlen(t), n - w);
            std::memcpy(buf.data() + w, t, cp); w += static_cast<uint32_t>(cp);
        } else {
            buf[w++] = static_cast<uint8_t>('a' + (rng.u32() % 26u));
        }
    }
    for (uint32_t i = n; i < n + overrun; ++i) { buf[i] = static_cast<uint8_t>(i * 37u); }
    return buf;
}

static size_t run_p1_p2_l4(const uint8_t* src, uint32_t src_end, uint32_t& cur, uint32_t batch_end, uint32_t dict,
                           uint32_t hb, uint8_t* table, uint32_t* hbuf, uint32_t* cand, const uint8_t* lut, uint32_t* out) noexcept {
    if (cur < dict && batch_end > dict) { batch_end = dict; }
    bulatlz_pass1_ctx c1{};
    c1.src = src; c1.table = table; c1.hbuf = hbuf; c1.cand = cand; c1.lut = lut;
    c1.cur = cur; c1.end = batch_end; c1.cap = BULATLZ_BATCH_CAND_CAP; c1.shift = 32u - hb - 3u; c1.dictsize = dict;
    const size_t nc = bulatlz_asm_opt_mf_pass1_l4_w8_avx2(&c1);
    cur = c1.cur;
    if (nc == 0u) { return 0u; }
    std::memset(cand + nc, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));
    bulatlz_pass2_ctx c2{};
    c2.src = src; c2.cand = cand; c2.out = out;
    c2.ncand = static_cast<uint32_t>(nc); c2.end = src_end; c2.max_match_len = 258u; c2.min_match_len = 4u;
    return bulatlz_asm_opt_mf_pass2_m32_avx2(&c2);
}

#ifdef BULATLZ_HAS_ZLIB
static void verify_inflate(const uint8_t* comp, size_t comp_sz, const uint8_t* exp, size_t exp_sz) {
    std::vector<uint8_t> out(exp_sz + 16u);
    z_stream zs{};
    assert(inflateInit2(&zs, -15) == Z_OK);
    zs.next_in   = const_cast<Bytef*>(comp);
    zs.avail_in  = static_cast<uInt>(comp_sz);
    zs.next_out  = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    const int rc = inflate(&zs, Z_FINISH);
    assert(rc == Z_STREAM_END && zs.total_out == exp_sz && zs.avail_in == 0u);
    assert(inflateEnd(&zs) == Z_OK);
    assert(std::memcmp(out.data(), exp, exp_sz) == 0);
}
#endif

// Test 8: Full E2E Pass 1 (N=4) + Pass 2 + s3_k2..k5 + traceback + adaptive Huffman Pass 4 + zlib inflate
static void test_e2e_pass1_pass2_s3_roundtrip() {
    constexpr uint32_t kSize = 64u * 1024u, kBlk = 16u * 1024u, kDict = 32768u, kHb = 11u;
    const std::vector<uint8_t> buf = make_text_payload(kSize, 384u, 0x2718281828459045ULL);
    AlignedBuf lut(4096u), cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u), matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    AlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PREFETCH_POSITIONS + 64u) * sizeof(uint32_t));
    bulatlz_build_pass1_lut(lut.u8());
    cand.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = std::numeric_limits<uint32_t>::max();

    struct E2E { uint64_t cost = 0u, short_3 = 0u; std::vector<uint8_t> stream; };
    auto run_pipe = [&](bulatlz_opt_parser_deflate_kernel_fn fn, bool use_s3,
                        uint32_t ht3_bits = BULATLZ_DEFLATE_HT3_DEFAULT_BITS) -> E2E {
        AlignedBuf table((size_t{1} << kHb) * 64u);
        bulatlz_opt_parser_prices prices{};
        const uint32_t pmin = use_s3 ? 3u : 4u;
        bulatlz_init_deflate_static_prices(&prices, pmin);
        std::vector<uint8_t> dst(bdf_compress_bound(kSize) + 64u), best_len(kBlk + 1u, 0u);
        BlockEncoder enc;
        assert(bulatlz_deflate_block_encoder_prepare_block_cap(&enc.enc, kBlk));
        bulatlz_deflate_block_encoder_begin_stream(&enc.enc, dst.data(), dst.size());
        uint32_t *oc = matches.u32(), *om = oc + BULATLZ_OUT_STRIDE_U32, *ol = oc + 2u * BULATLZ_OUT_STRIDE_U32;
        std::vector<bulatlz_ht3_entry> ht3(use_s3 ? bulatlz_ht3_entries(ht3_bits) : 1u, bulatlz_ht3_entry{0u, 0u});
        std::vector<uint32_t> sd(kBlk, 0u);
        bulatlz_opt_parser_ctx c3{};
        c3.src = buf.data(); c3.matches = matches.u32(); c3.prices = &prices;
        c3.short_max_dist = kDict - 1u; c3.ht3 = use_s3 ? ht3.data() : nullptr;
        c3.ht3_shift = use_s3 ? bulatlz_ht3_shift(ht3_bits) : 0u;
        bulatlz_reset_opt_parser_deflate_block(&c3);

        MatchBuf blk_m; SeqBuf seqs; E2E res{};
        uint64_t lits = 0u, mats = 0u;
        uint32_t bstart = 0u, parsed = 0u, bend = kBlk;
        auto finish_blk = [&](uint64_t bcost) {
            res.cost += bcost;
            const uint32_t blen = bend - bstart; const bool is_final = (bend == kSize);
            best_len[blen] = static_cast<uint8_t>(c3.dp[0]);
            assert(bulatlz_traceback_opt_parser_deflate_block(
                best_len.data(), bstart, blen, blk_m.buf.cur, blk_m.buf.pos, blk_m.buf.len, blk_m.buf.size,
                use_s3 ? sd.data() : nullptr, &prices, &seqs.buf, &lits, &mats));
            assert(score_deflate_sequences(buf.data(), bstart, blen, pmin, seqs.buf, prices, true) == bcost);
            for (size_t i = 0u; i < seqs.buf.size; ++i) {
                if (seqs.buf.data[i].match_len == 3u) { ++res.short_3; }
            }
            const struct bdf_lens* lens = bulatlz_deflate_block_encoder_encode_block(
                &enc.enc, buf.data() + bstart, blen, seqs.buf.data, seqs.buf.size, is_final);
            assert(lens != nullptr);
            if (!is_final) { bulatlz_update_deflate_opt_parser_prices_from_huffman(&prices, lens, pmin); }
            blk_m.clear();
            if (parsed < kSize) { bulatlz_reset_opt_parser_deflate_block(&c3); bstart = parsed; bend = std::min<uint32_t>(parsed + kBlk, kSize); }
        };
        for (uint32_t cur = 1u, limit = kSize - 32u; cur < limit;) {
            const uint32_t be = std::min<uint32_t>(std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit), bend);
            const size_t nout = run_p1_p2_l4(buf.data(), kSize, cur, be, kDict, kHb, table.u8(), hbuf.u32(), cand.u32(), lut.u8(), matches.u32());
            if (nout > 0u) { blk_m.append(oc, om, ol, nout); }
            bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
            c3.pos_start = parsed; c3.pos_end = cur; c3.match_idx = 0u;
            c3.best_len = best_len.data() + (parsed - bstart); c3.short_dist = use_s3 ? (sd.data() + (parsed - bstart)) : nullptr;
            const uint64_t bc = fn(&c3); parsed = cur;
            if (parsed == bend) { finish_blk(bc); }
        }
        if (parsed < kSize) {
            bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
            while (parsed < kSize) {
                c3.pos_start = parsed; c3.pos_end = bend; c3.match_idx = 0u;
                c3.best_len = best_len.data() + (parsed - bstart); c3.short_dist = use_s3 ? (sd.data() + (parsed - bstart)) : nullptr;
                const uint64_t bc = fn(&c3); parsed = bend; finish_blk(bc);
            }
        }
        const size_t csize = bulatlz_deflate_block_encoder_finish_stream(&enc.enc);
        assert(csize > 0u && !bulatlz_deflate_block_encoder_overflow(&enc.enc));
        dst.resize(csize);
#ifdef BULATLZ_HAS_ZLIB
        verify_inflate(dst.data(), dst.size(), buf.data(), kSize);
#endif
        res.stream = std::move(dst);
        return res;
    };

    const E2E pure_k2  = run_pipe(&bulatlz_asm_opt_parser_deflate_k2_avx2, false);
    const E2E pure_k3  = run_pipe(&bulatlz_asm_opt_parser_deflate_k3_avx2, false);
    const E2E s3_k2    = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, true);
    const E2E s3_k3    = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k3_avx2, true);
    const E2E s3_k4    = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k4_avx2, true);
    const E2E s3_k5    = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k5_avx2, true);
    const E2E s3_b1    = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, true, 1u);
    const E2E s3_b16   = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k3_avx2, true, 16u);
    const E2E s3_b16k2 = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k2_avx2, true, 16u);
    const E2E s3_b16k4 = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k4_avx2, true, 16u);
    const E2E s3_b16k5 = run_pipe(&bulatlz_asm_opt_parser_deflate_s3_k5_avx2, true, 16u);
    assert(pure_k2.cost == pure_k3.cost && pure_k2.stream == pure_k3.stream);
    assert(pure_k3.short_3 == 0u && s3_k3.short_3 > 0u);
    assert(s3_k3.cost < pure_k3.cost && s3_k3.stream.size() < pure_k3.stream.size());
    assert(s3_k2.cost == s3_k3.cost && s3_k2.stream == s3_k3.stream);
    assert(s3_k4.cost == s3_k3.cost && s3_k4.stream == s3_k3.stream);
    assert(s3_k5.cost == s3_k3.cost && s3_k5.stream == s3_k3.stream);
    assert(s3_b1.stream != s3_b16.stream && s3_b16k2.stream == s3_b16.stream
           && s3_b16k4.stream == s3_b16.stream && s3_b16k5.stream == s3_b16.stream);
    g_pass += 11;
}

// A/B microbenchmark (`--bench [file]`): pure k2..k5 vs inline s3_k2..k5
static void run_bench(const char* file_path) {
    constexpr uint32_t kDefN = 1024u * 1024u, kMaxN = 8u * 1024u * 1024u, kOv = 512u, kDict = 32768u, kHb = 11u;
    std::vector<uint8_t> buf; uint32_t N = kDefN;
    if (file_path != nullptr) {
        std::FILE* f = std::fopen(file_path, "rb");
        if (!f) { std::fprintf(stderr, "Failed to open benchmark file: %s\n", file_path); std::exit(1); }
        buf.resize(kMaxN + kOv, 0u); N = static_cast<uint32_t>(std::fread(buf.data(), 1u, kMaxN, f)); std::fclose(f);
        buf.resize(static_cast<size_t>(N) + kOv, 0u);
    } else {
        buf = make_text_payload(N, kOv, 0xDEADBEEFCAFEBABEULL);
    }
    if (N < 64u) { std::fprintf(stderr, "Input too small (%u B)\n", N); return; }

    AlignedBuf lut(4096u), table((size_t{1} << kHb) * 64u), cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
    AlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PREFETCH_POSITIONS + 64u) * sizeof(uint32_t));
    AlignedBuf out(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    bulatlz_build_pass1_lut(lut.u8());
    cand.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = std::numeric_limits<uint32_t>::max();
    MatchArrays ma;
    for (uint32_t cur = 1u, lim = N - 32u; cur < lim;) {
        const size_t nm = run_p1_p2_l4(buf.data(), N, cur, std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, lim),
                                       kDict, kHb, table.u8(), hbuf.u32(), cand.u32(), lut.u8(), out.u32());
        for (size_t i = 0u; i < nm; ++i) {
            ma.push(out.u32()[i], out.u32()[BULATLZ_OUT_STRIDE_U32 + i], out.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i]);
        }
    }
    const size_t nmatches = ma.cur.size();
    const std::vector<StridedBatch> batches = build_strided_batches(0u, N, ma, nmatches);
    bulatlz_opt_parser_prices pp{}, ps3{};
    bulatlz_init_deflate_static_prices(&pp, 4u); bulatlz_init_deflate_static_prices(&ps3, 3u);
    std::vector<uint8_t> bl(N + 1u); std::vector<uint32_t> sd(N + 1u);
    std::vector<bulatlz_ht3_entry> ht3(bulatlz_ht3_entries(BULATLZ_DEFLATE_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
    const uint32_t iters = (N <= kDefN) ? 16u : 4u;
    std::printf("A/B DEFLATE Pass 3 microbench (%u B, %zu Pass2 N=4 matches, %zu batches, %u iters):\n",
                N, nmatches, batches.size(), iters);
    auto bench_one = [&](const KernelEntry& ke, bool s3) -> uint64_t {
        uint64_t last = 0u;
        auto once = [&]() {
            if (s3) { std::memset(ht3.data(), 0, ht3.size() * sizeof(bulatlz_ht3_entry)); }
            bulatlz_opt_parser_ctx ctx = make_s3_ctx(
                buf.data(), nullptr, s3 ? ps3 : pp, 0u, 0u, kDict - 1u, nullptr, s3 ? ht3.data() : nullptr, nullptr);
            for (const StridedBatch& b : batches) {
                ctx.matches    = b.buf.ptr();
                ctx.pos_start  = b.pos_start;
                ctx.pos_end    = b.pos_end;
                ctx.match_idx  = 0u;
                ctx.best_len   = bl.data() + b.pos_start;
                ctx.short_dist = s3 ? (sd.data() + b.pos_start) : nullptr;
                last           = ke.fn(&ctx);
            }
        };
        once();
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0u; it < iters; ++it) { once(); }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double tot = static_cast<double>(N) * static_cast<double>(iters);
        std::printf("  %-6s: %7.2f MB/s  (%5.2f ns/pos)  cost=%llu\n",
                    ke.name, tot / 1e6 / sec, sec * 1e9 / tot, static_cast<unsigned long long>(last));
        return last;
    };
    uint64_t cp = 0u, cs = 0u;
    for (const KernelEntry& ke : kPureKernels) { cp = bench_one(ke, false); }
    for (const KernelEntry& ke : kS3Kernels) { cs = bench_one(ke, true); }
    const double delta = cp ? (100.0 * (static_cast<double>(cs) - static_cast<double>(cp)) / static_cast<double>(cp)) : 0.0;
    std::printf("  cost delta (s3 vs pure): %+.3f%%\n", delta);
}

} // namespace

int main(int argc, char** argv) {
    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("Skipping AVX2 DEFLATE s3 optimal parser tests (CPU lacks x86-64-v3)\n");
        return 77;
    }
    bool do_verify = (argc <= 1), do_bench = false;
    const char* bench_file = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) { do_verify = true; }
        else if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') { bench_file = argv[++i]; }
        }
    }
    if (do_verify) {
        test_empty_and_sizes();
        test_short_match_lengths_and_hash3();
        test_short_max_dist_and_slots();
        test_pass2_competition_and_slow();
        test_streaming_and_virtual_base();
        test_guard_pages();
        test_random_fuzz();
        test_e2e_pass1_pass2_s3_roundtrip();
        std::printf("DEFLATE s3 optimal parser ASM verification: %d passed, %d failed\n", g_pass, g_fail);
        if (g_fail != 0) { return 1; }
    }
    if (do_bench) { run_bench(bench_file); }
    return 0;
}
