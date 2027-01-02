// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 Zstd Optimal Parser s3 (inline 3..4-byte 8B-ht3 +2 prefetch lookup) NASM kernel
// verification (--verify) and A/B benchmark (--bench [file]).
// Layout: bit-exact C++17 mirror + independent 64-bit 2-state DP reference (incl. greedy >34 long matches), followed by:
//   - test_empty_and_sizes               : empty calls (NULL ht3/short_dist/first_match, pos_cur), odd/even n, ht3_bits 1..24, pure k2..k5 invariance
//   - test_short_match_lengths_and_hash3 : exact LCP 0..4, 5..16 clamp to 4, packed short_dist[], 3-byte hash collisions (incl. ht3_bits=1)
//   - test_short_max_dist_boundaries     : short_max_dist {0, 1, 8, 65535, 0x1FFFFFFF}, mp1=0/1, virtual-src 512 MiB-1/512 MiB, pipeline_common ht3 & bulatlz_ht3_step_tail_c
//   - test_pass2_competition_and_slow    : short vs 0/1/2/3/4/6 Pass 2 matches (.slow), non-monotonic of_prices, ht3_bits=10, s3 long-match (>34) trailing-64 ht3 warmup, h(q)/h(q+1) re-priming & exit-skip
//   - test_streaming_and_virtual_base    : 4096-pos renorm streaming (incl. long jumps & in-slice vs exit ht3 warmup parity), OUT_STRIDE (65600B) limits, local out_offset & uint16_t first_match, persistent ht3, 2/4 GiB wrap & UINT32_MAX-1
//   - test_guard_pages                   : hardware guard pages before buf[0] (incl. unmapped match_pos), at pos_end + 5 (incl. long-match re-prime & exit), 16 B ht3 (ht3_bits=1), and bulatlz_ht3_step_tail_c exact end
//   - test_random_fuzz                   : randomized differential fuzzing across s3_k2..k5 & ht3_bits {1..18} (incl. long matches & chunked splits) vs exact & u64
//   - test_e2e_pass1_pass2_s3_roundtrip  : Pass 1 (N=5) + Pass 2 + s3_k2..k5 Pass 3 (ht3_bits=1/14/16, long matches) + ASM vs C traceback + adaptive Pass 4 + libzstd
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
#include "lib/common/pipeline_utils.h"
#include "lib/zstd/zstd_pipeline.h"

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
#include <zstd.h>
#endif

namespace {

struct SeqBuf {
    bulatlz_zstd_seq_buf buf{};
    SeqBuf() { bulatlz_zstd_seq_buf_init(&buf); }
    ~SeqBuf() { bulatlz_zstd_seq_buf_destroy(&buf); }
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

struct KernelEntry { const char* name; uint32_t K; bulatlz_opt_parser_zstd_kernel_fn fn; };
static constexpr KernelEntry kS3Kernels[] = {
    {"s3_k2", 2u, &bulatlz_asm_opt_parser_zstd_s3_k2_avx2},
    {"s3_k3", 3u, &bulatlz_asm_opt_parser_zstd_s3_k3_avx2},
    {"s3_k4", 4u, &bulatlz_asm_opt_parser_zstd_s3_k4_avx2},
    {"s3_k5", 5u, &bulatlz_asm_opt_parser_zstd_s3_k5_avx2},
};
static constexpr KernelEntry kPureKernels[] = {
    {"k2", 2u, &bulatlz_asm_opt_parser_zstd_k2_avx2},
    {"k3", 3u, &bulatlz_asm_opt_parser_zstd_k3_avx2},
    {"k4", 4u, &bulatlz_asm_opt_parser_zstd_k4_avx2},
    {"k5", 5u, &bulatlz_asm_opt_parser_zstd_k5_avx2},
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

struct StridedBatch { uint32_t pos_start = 0u, pos_end = 0u; size_t match_off = 0u, nmatches = 0u; StridedMatchBuf buf; };

static inline const uint32_t* matches_virt_ptr(const uint32_t* base, uint32_t match_base) noexcept {
    return reinterpret_cast<const uint32_t*>(
        reinterpret_cast<uintptr_t>(base) - static_cast<uintptr_t>(match_base) * sizeof(uint32_t));
}
static inline uint32_t load_match_u32(const uint32_t* base, size_t plane_bytes, uint32_t idx) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base) + plane_bytes
                         + static_cast<uintptr_t>(idx) * sizeof(uint32_t);
    uint32_t v = 0u; std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v)); return v;
}

static std::vector<StridedBatch> build_strided_batches(uint32_t start, uint32_t end, const MatchArrays& ma, size_t nv) {
    std::vector<StridedBatch> batches;
    size_t mi = 0u;
    while (mi < nv && ma.cur[mi] < start) { ++mi; }
    if (start >= end || (nv - mi) <= kMaxBatchMatches) {
        StridedBatch b; b.pos_start = start; b.pos_end = end; b.match_off = mi;
        b.nmatches = std::min(nv - mi, kMaxBatchMatches);
        b.buf.pack(ma, mi, b.nmatches); batches.push_back(std::move(b));
        return batches;
    }
    size_t mi_end = mi;
    while (mi_end < nv && ma.cur[mi_end] < end) { ++mi_end; }
    for (uint32_t pos = start; pos < end;) {
        StridedBatch b; b.pos_start = pos; b.match_off = mi;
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
static uint64_t call_kernel_checked(bulatlz_opt_parser_zstd_kernel_fn fn, bulatlz_opt_parser_zstd_ctx* ctx) noexcept {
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
static inline uint32_t hash3_u32(uint32_t v, uint32_t ht3_shift = bulatlz_ht3_shift(BULATLZ_ZSTD_HT3_DEFAULT_BITS)) noexcept {
    return static_cast<uint32_t>(v * BULATLZ_HASH3_K32) >> ht3_shift;
}
static inline uint32_t hash3_bytes(uint8_t b0, uint8_t b1, uint8_t b2,
                                   uint32_t ht3_shift = bulatlz_ht3_shift(BULATLZ_ZSTD_HT3_DEFAULT_BITS)) noexcept {
    return hash3_u32(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8) | (static_cast<uint32_t>(b2) << 16), ht3_shift);
}
static uint32_t zstd_ml_code_ref(uint32_t len) noexcept {
    static constexpr uint8_t kSmall[128] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
        38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39,
        40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
        41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
        42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42
    };
    const uint32_t ml_base = len - BULATLZ_OPT_ZSTD_MIN_LEN;
    if (ml_base < 128u) { return kSmall[ml_base]; }
    const uint32_t code = (31u - bulatlz_clz32(ml_base)) + 36u;
    return (code < BULATLZ_ZSTD_NUM_ML_CODES - 1u) ? code : (BULATLZ_ZSTD_NUM_ML_CODES - 1u);
}
static inline void warmup_ht3_tail(bulatlz_ht3_entry* ht3, uint32_t ht3_shift,
                                   const uint8_t* src, uint32_t p, uint32_t q) noexcept {
    if (p >= q) { return; }
    const uint32_t span = q - p;
    const uint32_t w0   = (span > BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP) ? (q - BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP) : p;
    for (uint32_t w = w0; w < q; ++w) {
        const uint32_t cur4 = load_u32_virt(src, w);
        ht3[hash3_u32(cur4, ht3_shift)] = make_ht3_entry(w + 1u, cur4);
    }
}
static bulatlz_opt_parser_zstd_ctx make_s3_ctx(const uint8_t* src, const uint32_t* matches,
                                               const bulatlz_opt_parser_zstd_prices& prices,
                                               uint32_t start, uint32_t end, uint32_t short_max_dist,
                                               uint8_t* flags, bulatlz_ht3_entry* ht3, uint32_t* sd,
                                               uint32_t ht3_bits = BULATLZ_ZSTD_HT3_DEFAULT_BITS,
                                               uint16_t* fm = nullptr,
                                               bulatlz_opt_zstd_long_match* lm = nullptr,
                                               uint32_t block_end = 0u) noexcept {
    bulatlz_opt_parser_zstd_ctx ctx{};
    ctx.src = src; ctx.matches = matches;
    ctx.prices = &prices; ctx.pos_start = start; ctx.pos_end = end; ctx.short_max_dist = short_max_dist;
    ctx.best_flags = flags; ctx.ht3 = ht3; ctx.short_dist = sd;
    ctx.ht3_shift = bulatlz_ht3_shift(ht3_bits);
    ctx.first_match = fm;
    ctx.long_matches = lm;
    ctx.stretch_start = start;
    ctx.block_end = (block_end >= end) ? block_end : end;
    bulatlz_reset_opt_parser_zstd_block(&ctx);
    return ctx;
}
static uint64_t zstd_ctx_end_cost(const bulatlz_opt_parser_zstd_ctx& ctx) noexcept {
    return ctx.cost_base + static_cast<uint64_t>(std::min(ctx.dp_M_cur >> 5, (ctx.dp_L - ctx.prices->ll_prices[ctx.litlen]) >> 5));
}

// 1. Bit-exact C++17 mirror of `opt-parser-zstd.asm` (s3_k2/k3/k4/k5, incl. greedy >34 long matches)
static void renorm_zstd_ref(bulatlz_opt_parser_zstd_ctx& ctx) noexcept {
    uint32_t min_true = std::min({ctx.dp_M_cur, ctx.dp_M_p1, ctx.dp_L - ctx.prices->ll_prices[ctx.litlen]});
    for (uint32_t v : ctx.dp) { min_true = std::min(min_true, v); }
    const uint32_t al = min_true & ~31u;
    ctx.cost_base += static_cast<uint64_t>(al >> 5);
    ctx.dp_M_cur -= al; ctx.dp_M_p1 -= al; ctx.dp_L -= al;
    for (uint32_t& v : ctx.dp) { if (v != BULATLZ_OPT_PARSER_INF32) { v -= al; } }
}

static uint64_t opt_parser_zstd_s3_ref_exact(bulatlz_opt_parser_zstd_ctx* ctx) noexcept {
    assert(ctx != nullptr && ctx->prices != nullptr);
    if (ctx->pos_start >= ctx->pos_end) { ctx->pos_cur = ctx->pos_start; return zstd_ctx_end_cost(*ctx); }
    uint32_t lin_dp[32], lin_ml[32];
    for (uint32_t o = 0u; o < 32u; ++o) {
        lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
        lin_ml[o] = ctx->prices->ml_packed[bulatlz_opt_parser_dp_slot(o)];
    }
    uint32_t idx = ctx->match_idx, pos = ctx->pos_start, end = ctx->pos_end;
    uint32_t dp_M_cur = ctx->dp_M_cur, dp_M_p1 = ctx->dp_M_p1, dp_L = ctx->dp_L, litlen = ctx->litlen;
    while (pos < end) {
        const uint32_t cend = (end - pos > BULATLZ_OPT_PARSER_RENORM_CHUNK) ? (pos + BULATLZ_OPT_PARSER_RENORM_CHUNK) : end;
        bool jumped = false;
        for (; pos < cend; ++pos) {
            if (ctx->first_match != nullptr) { ctx->first_match[pos - ctx->pos_start] = static_cast<uint16_t>(idx); }
            bool has_long = false;
            for (uint32_t scan = idx; load_match_u32(ctx->matches, 0u, scan) == pos; ++scan) {
                if (load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, scan) > BULATLZ_OPT_ZSTD_MAX_LEN) {
                    has_long = true; break;
                }
            }
            if (has_long) {
                const uint32_t m_raw = dp_M_cur, m_cost = m_raw & ~31u;
                const uint32_t base_M = m_cost + ctx->prices->ll_prices[0];
                const bool     m_from_l = (dp_L < base_M);
                const uint32_t v_base = m_from_l ? dp_L : base_M;
                ctx->best_flags[pos - ctx->pos_start] = static_cast<uint8_t>(
                    (m_raw & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) | (m_from_l ? BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L : 0u));
                ctx->cost_base += static_cast<uint64_t>(v_base >> 5);
                const uint32_t max_rem = ctx->block_end - pos;
                uint32_t best_len = 0u, best_dist = 0u, best_of = 0x10000u;
                while (load_match_u32(ctx->matches, 0u, idx) == pos) {
                    const uint32_t clen = std::min<uint32_t>(load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, idx), max_rem);
                    if (clen >= best_len) {
                        const uint32_t cdist = pos - load_match_u32(ctx->matches, BULATLZ_OUT_STRIDE_BYTES, idx);
                        const uint32_t cof   = ctx->prices->of_prices_lz[bulatlz_zstd_of_lz_index(cdist)];
                        if (clen > best_len || cof < best_of) { best_len = clen; best_dist = cdist; best_of = cof; }
                    }
                    ++idx;
                }
                ctx->cost_base += static_cast<uint64_t>(ctx->prices->ml_code_prices[zstd_ml_code_ref(best_len)]) + best_of;
                const uint32_t q = pos + best_len;
                ctx->long_matches[ctx->long_match_count++] = bulatlz_opt_zstd_long_match{q - ctx->stretch_start, best_len, best_dist};
                while (load_match_u32(ctx->matches, 0u, idx) < q) { ++idx; }
                dp_M_cur = 0u; dp_M_p1 = BULATLZ_OPT_ZSTD_INF_STATE; dp_L = BULATLZ_OPT_ZSTD_INF_STATE; litlen = 0u;
                lin_dp[0] = BULATLZ_OPT_ZSTD_INF_STATE;
                for (uint32_t o = 1u; o < 32u; ++o) { lin_dp[o] = BULATLZ_OPT_PARSER_INF32; }
                if (q >= end) {
                    ctx->dp_M_cur = dp_M_cur; ctx->dp_M_p1 = dp_M_p1; ctx->dp_L = dp_L; ctx->litlen = litlen;
                    ctx->match_idx = idx; ctx->pos_cur = q;
                    for (uint32_t o = 0u; o < 32u; ++o) { ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o]; }
                    return ctx->cost_base;
                }
                warmup_ht3_tail(ctx->ht3, ctx->ht3_shift, ctx->src, pos, q);
                pos = q; jumped = true; break;
            }
            uint16_t d16[32];
            std::fill_n(d16, 32u, uint16_t{0xFFFFu});
            while (load_match_u32(ctx->matches, 0u, idx) == pos) {
                const uint32_t mpos = load_match_u32(ctx->matches, BULATLZ_OUT_STRIDE_BYTES, idx);
                const uint16_t of16 = ctx->prices->of_prices_lz[bulatlz_zstd_of_lz_index(pos - mpos)];
                const uint32_t mlen = load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, idx);
                for (uint32_t l = BULATLZ_OPT_ZSTD_MIN_LEN; l <= mlen; ++l) { d16[l - 3u] = std::min(d16[l - 3u], of16); }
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
            if (sdist >= 1u && slen >= BULATLZ_OPT_ZSTD_MIN_LEN) {
                const uint16_t of16 = ctx->prices->of_prices_lz[bulatlz_zstd_of_lz_index(sdist)];
                for (uint32_t l = BULATLZ_OPT_ZSTD_MIN_LEN; l <= slen; ++l) { d16[l - 3u] = std::min(d16[l - 3u], of16); }
            }
            const uint32_t m_raw = dp_M_cur, m_cost = m_raw & ~31u, m_p2 = lin_dp[0];
            const uint32_t base_M = m_cost + ctx->prices->ll_prices[0];
            const bool     m_from_l = (dp_L < base_M);
            const uint32_t v_base = m_from_l ? dp_L : base_M;
            const uint32_t c_new = m_cost + ctx->prices->ll_prices[1];
            const uint32_t c_ext = dp_L + static_cast<uint32_t>(ctx->prices->diff_ll[litlen]);
            const bool     from_M = (c_new < c_ext);
            ctx->best_flags[pos - ctx->pos_start] = static_cast<uint8_t>(
                (m_raw & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) | (m_from_l ? BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L : 0u)
                | (from_M ? BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M : 0u));
            uint32_t ndp[32];
            for (uint32_t k = 0u; k < 32u; ++k) {
                const uint32_t old_v = (k + 1u < 32u) ? lin_dp[k + 1u] : BULATLZ_OPT_PARSER_INF32;
                const uint32_t of32  = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(d16[k])) * 32) & 0x1FFFFFFFu;
                ndp[k] = std::min(old_v, v_base + of32 + lin_ml[k]);
            }
            dp_M_cur = dp_M_p1; dp_M_p1 = m_p2;
            dp_L     = (from_M ? c_new : c_ext) + ctx->prices->lit_prices[*virt_ptr(ctx->src, pos)];
            litlen   = from_M ? 1u : std::min<uint32_t>(litlen + 1u, BULATLZ_OPT_ZSTD_MAX_LL);
            std::memcpy(lin_dp, ndp, sizeof(lin_dp));
        }
        if (jumped) { continue; }
        ctx->dp_M_cur = dp_M_cur; ctx->dp_M_p1 = dp_M_p1; ctx->dp_L = dp_L; ctx->litlen = litlen;
        for (uint32_t o = 0u; o < 32u; ++o) { ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o]; }
        renorm_zstd_ref(*ctx);
        dp_M_cur = ctx->dp_M_cur; dp_M_p1 = ctx->dp_M_p1; dp_L = ctx->dp_L; litlen = ctx->litlen;
        for (uint32_t o = 0u; o < 32u; ++o) { lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)]; }
    }
    ctx->match_idx = idx; ctx->pos_cur = end;
    return zstd_ctx_end_cost(*ctx);
}

// 2. Independent 64-bit integer 2-state DP reference (byte-by-byte short match against 8B ht3 data4 + greedy >34 jump)
static uint64_t opt_parser_zstd_s3_ref_u64(const uint8_t* src, uint32_t start, uint32_t end,
                                           const MatchArrays& ma, const bulatlz_opt_parser_zstd_prices& prices,
                                           uint32_t short_max_dist, std::vector<bulatlz_ht3_entry> ht3,
                                           uint32_t min_match_len = BULATLZ_OPT_ZSTD_MIN_LEN,
                                           uint32_t ht3_bits = BULATLZ_ZSTD_HT3_DEFAULT_BITS,
                                           uint32_t block_end = 0u) {
    if (start >= end) { return 0u; }
    const uint32_t eff_block_end = (block_end >= end) ? block_end : end;
    const uint32_t ht3_shift = bulatlz_ht3_shift(ht3_bits);
    constexpr uint64_t INF64 = std::numeric_limits<uint64_t>::max() / 4u;
    const uint32_t n = end - start, eff_min = std::max(min_match_len, BULATLZ_OPT_ZSTD_MIN_LEN);
    std::vector<uint64_t> dp_M(static_cast<size_t>(n) + 35u, INF64), dp_L(static_cast<size_t>(n) + 1u, INF64);
    std::vector<uint32_t> litlen(static_cast<size_t>(n) + 1u, 0u);
    dp_M[0] = 0u;
    uint32_t ml_p[35]{};
    for (uint32_t l = 3u; l <= 34u; ++l) { ml_p[l] = prices.ml_packed[bulatlz_opt_parser_dp_slot(l - 3u)] >> 5; }
    size_t idx = 0u;
    while (idx < ma.cur.size() && ma.cur[idx] < start) { ++idx; }
    for (uint32_t pos = start; pos < end; ++pos) {
        const uint32_t off = pos - start, cur_ll = litlen[off];
        const uint64_t mc = dp_M[off], lc = dp_L[off];
        const uint64_t v_base = std::min((mc < INF64) ? (mc + (prices.ll_prices[0] >> 5)) : INF64, lc);
        bool has_long = false;
        for (size_t scan = idx; scan < ma.cur.size() && ma.cur[scan] == pos; ++scan) {
            if (ma.len[scan] > BULATLZ_OPT_ZSTD_MAX_LEN) { has_long = true; break; }
        }
        if (has_long) {
            const uint32_t max_rem = eff_block_end - pos;
            uint32_t best_len = 0u, best_of = 0x10000u;
            while (idx < ma.cur.size() && ma.cur[idx] == pos) {
                const uint32_t clen = std::min<uint32_t>(ma.len[idx], max_rem);
                if (clen >= best_len) {
                    const uint32_t cof = prices.of_prices_lz[bulatlz_zstd_of_lz_index(pos - ma.pos[idx])];
                    if (clen > best_len || cof < best_of) { best_len = clen; best_of = cof; }
                }
                ++idx;
            }
            const uint64_t q_cost = v_base + prices.ml_code_prices[zstd_ml_code_ref(best_len)] + best_of;
            const uint32_t q      = pos + best_len;
            while (idx < ma.cur.size() && ma.cur[idx] < q) { ++idx; }
            if (q >= end) { return q_cost; }
            warmup_ht3_tail(ht3.data(), ht3_shift, src, pos, q);
            const uint32_t qoff = q - start;
            for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LEN; ++k) { dp_M[qoff + k] = INF64; }
            dp_M[qoff] = q_cost; dp_L[qoff] = INF64; litlen[qoff] = 0u;
            pos = q - 1u; continue;
        }
        while (idx < ma.cur.size() && ma.cur[idx] == pos) {
            const uint64_t dc = v_base + prices.of_prices_lz[bulatlz_zstd_of_lz_index(pos - ma.pos[idx])];
            const uint32_t ml = ma.len[idx];
            for (uint32_t l = eff_min; l <= ml; ++l) { dp_M[off + l] = std::min(dp_M[off + l], dc + ml_p[l]); }
            ++idx;
        }
        const uint8_t* const    pc   = virt_ptr(src, pos);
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
                    const uint64_t dc = v_base + prices.of_prices_lz[bulatlz_zstd_of_lz_index(d)];
                    for (uint32_t l = eff_min; l <= sl; ++l) { dp_M[off + l] = std::min(dp_M[off + l], dc + ml_p[l]); }
                }
            }
        }
        const uint64_t c_new = (mc < INF64) ? (mc + (prices.ll_prices[1] >> 5)) : INF64;
        uint64_t c_ext = INF64;
        if (lc < INF64) {
            const int64_t diff = static_cast<int64_t>(prices.diff_ll[cur_ll] / 32);
            assert(static_cast<int64_t>(lc) + diff >= 0);
            c_ext = static_cast<uint64_t>(static_cast<int64_t>(lc) + diff);
        }
        const bool from_M = (c_new < c_ext);
        dp_L[off + 1u]    = (from_M ? c_new : c_ext) + (prices.lit_prices[*pc] >> 5);
        litlen[off + 1u]  = from_M ? 1u : std::min<uint32_t>(cur_ll + 1u, BULATLZ_OPT_ZSTD_MAX_LL);
    }
    return std::min(dp_M[n], dp_L[n] - static_cast<uint64_t>(prices.ll_prices[litlen[n]] >> 5));
}

static uint64_t score_zstd_sequences(const uint8_t* src, uint32_t blen, const bzs_sequence* seqs, size_t nseq,
                                     uint32_t last_lits, const bulatlz_opt_parser_zstd_prices& p) noexcept {
    uint64_t cost = 0u; uint32_t pos = 0u;
    for (size_t i = 0u; i < nseq; ++i) {
        const bzs_sequence& s = seqs[i];
        for (uint32_t j = 0u; j < s.lit_len; ++j) { cost += (p.lit_prices[src[pos++]] >> 5); }
        cost += (p.ll_prices[std::min<uint32_t>(s.lit_len, BULATLZ_OPT_ZSTD_MAX_LL)] >> 5);
        assert(s.match_len >= BULATLZ_OPT_ZSTD_MIN_LEN);
        cost += (s.match_len <= BULATLZ_OPT_ZSTD_MAX_LEN)
                    ? (p.ml_packed[bulatlz_opt_parser_dp_slot(s.match_len - 3u)] >> 5)
                    : p.ml_code_prices[zstd_ml_code_ref(s.match_len)];
        cost += p.of_prices_lz[bulatlz_zstd_of_lz_index(s.offset)];
        pos += s.match_len;
    }
    for (uint32_t j = 0u; j < last_lits; ++j) { cost += (p.lit_prices[src[pos++]] >> 5); }
    assert(pos == blen);
    return cost;
}

static int g_pass = 0, g_fail = 0;

static void verify_asm_traceback_parity(const char* label, const uint8_t* best_flags_with_guard,
                                        const uint16_t* first_match, uint32_t block_start, uint32_t block_len,
                                        bool end_in_lit, const uint32_t* blk_cur, const uint32_t* blk_pos,
                                        const uint32_t* blk_len, const uint32_t* short_dist,
                                        const bulatlz_opt_parser_zstd_prices& prices,
                                        const bulatlz_zstd_seq_buf& ref_seqs, uint32_t ref_last_lits,
                                        uint64_t ref_lits, uint64_t ref_mats,
                                        const bulatlz_opt_zstd_long_match* long_matches = nullptr,
                                        uint32_t num_long_matches = 0u) {
    std::vector<bzs_sequence> asm_seqs(static_cast<size_t>(block_len) / 3u + 2u);
    bulatlz_traceback_zstd_ctx tb{};
    tb.best_flags = best_flags_with_guard; tb.first_match = first_match;
    tb.blk_cur = blk_cur; tb.blk_pos = blk_pos; tb.blk_len = blk_len;
    tb.short_dist = short_dist; tb.prices = &prices; tb.out_seqs = asm_seqs.data();
    tb.block_start = block_start; tb.block_len = block_len; tb.end_in_lit = end_in_lit ? 1u : 0u;
    tb.long_matches = long_matches; tb.num_long_matches = num_long_matches;
    const uint32_t nseq = bulatlz_asm_traceback_zstd_avx2(&tb);
    const bool ok = nseq == ref_seqs.size && tb.out_num_seqs == ref_seqs.size
                 && tb.out_last_lits == ref_last_lits
                 && static_cast<uint64_t>(tb.out_literals) == ref_lits
                 && static_cast<uint64_t>(tb.out_num_seqs) == ref_mats
                 && (nseq == 0u || std::memcmp(asm_seqs.data(), ref_seqs.data, nseq * sizeof(bzs_sequence)) == 0);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s: ASM traceback mismatch (nseq=%u/%zu last_lits=%u/%u)\n",
                     label, nseq, ref_seqs.size, tb.out_last_lits, ref_last_lits);
        std::abort();
    }
}

static void check_s3_case(const char* label, const uint8_t* src, uint32_t start, uint32_t end,
                          const MatchArrays& ma, size_t nv, const bulatlz_opt_parser_zstd_prices& prices,
                          uint32_t short_max_dist, const std::vector<bulatlz_ht3_entry>& init_ht3,
                          uint32_t min_match_len = 3u, bool check_u64 = true, bool check_tb = true,
                          uint32_t ht3_bits = BULATLZ_ZSTD_HT3_DEFAULT_BITS, uint32_t block_end_arg = 0u) {
    assert(init_ht3.size() == bulatlz_ht3_entries(ht3_bits));
    const uint32_t n = (end > start) ? (end - start) : 0u;
    const uint32_t block_end = (block_end_arg >= end) ? block_end_arg : end;
    const size_t   lm_cap    = static_cast<size_t>(n) / 35u + 4u;
    const std::vector<StridedBatch> batches = build_strided_batches(start, end, ma, nv);
    std::vector<uint8_t>           ref_fl(n + 1u, 0x2Au);
    std::vector<uint32_t>          ref_sd(n + 1u, 0xDEADBEEFu);
    std::vector<uint16_t>          ref_fm(n + 1u, 0xDEADu);
    std::vector<bulatlz_ht3_entry> ref_ht3 = init_ht3;
    std::vector<bulatlz_opt_zstd_long_match> ref_lm(lm_cap);
    bulatlz_opt_parser_zstd_ctx ref_ctx = make_s3_ctx(
        src, nullptr, prices, start, end, short_max_dist, nullptr, ref_ht3.data(), nullptr,
        ht3_bits, nullptr, ref_lm.data(), block_end);
    uint64_t ref_cost = 0u;
    uint32_t ref_pos  = start;
    for (const StridedBatch& b : batches) {
        if (n > 0u && ref_pos >= b.pos_end) { continue; }
        const uint32_t mbase = static_cast<uint32_t>(b.match_off);
        const uint32_t p0    = (ref_pos > b.pos_start) ? ref_pos : b.pos_start;
        uint32_t       mi    = mbase;
        while (mi < mbase + b.nmatches && ma.cur[mi] < p0) { ++mi; }
        const uint32_t prev_lm = ref_ctx.long_match_count;
        ref_ctx.matches     = matches_virt_ptr(b.buf.ptr(), mbase);
        ref_ctx.pos_start   = p0;
        ref_ctx.pos_end     = b.pos_end;
        ref_ctx.match_idx   = mi;
        ref_ctx.best_flags  = n ? (ref_fl.data() + (p0 - start)) : nullptr;
        ref_ctx.first_match = n ? (ref_fm.data() + (p0 - start)) : nullptr;
        ref_ctx.short_dist  = n ? (ref_sd.data() + (p0 - start)) : nullptr;
        ref_cost            = opt_parser_zstd_s3_ref_exact(&ref_ctx);
        ref_pos             = ref_ctx.pos_cur;
        if (ref_pos < end && ref_ctx.long_match_count > prev_lm
            && ref_lm[ref_ctx.long_match_count - 1u].end_rel == ref_pos - start) {
            warmup_ht3_tail(ref_ht3.data(), ref_ctx.ht3_shift, src,
                            ref_pos - ref_lm[ref_ctx.long_match_count - 1u].len, ref_pos);
        }
    }

    if (check_u64) {
        MatchArrays plain{{ma.cur.begin(), ma.cur.begin() + static_cast<ptrdiff_t>(nv)},
                          {ma.pos.begin(), ma.pos.begin() + static_cast<ptrdiff_t>(nv)},
                          {ma.len.begin(), ma.len.begin() + static_cast<ptrdiff_t>(nv)}};
        const uint64_t u64 = opt_parser_zstd_s3_ref_u64(src, start, end, plain, prices, short_max_dist, init_ht3, min_match_len, ht3_bits, block_end);
        if (ref_cost != u64) {
            std::fprintf(stderr, "[FAIL] %s: ref_exact=%llu != u64=%llu\n", label,
                         static_cast<unsigned long long>(ref_cost), static_cast<unsigned long long>(u64));
            ++g_fail;
            return;
        }
    }
    std::vector<bulatlz_ht3_entry> ht3(init_ht3.size());
    for (const KernelEntry& ke : kS3Kernels) {
        std::vector<uint8_t>  fl_raw(BULATLZ_BEST_DP_GUARD_PREFIX + n + 1u, 0x2Au);
        uint8_t* const        fl = fl_raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX;
        std::vector<uint32_t> sd(n + 1u, 0xDEADBEEFu);
        std::vector<uint16_t> fm(n + 1u, 0xDEADu);
        std::vector<bulatlz_opt_zstd_long_match> lm(lm_cap);
        std::memcpy(ht3.data(), init_ht3.data(), init_ht3.size() * sizeof(bulatlz_ht3_entry));
        bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(
            src, nullptr, prices, start, end, short_max_dist, nullptr, ht3.data(), nullptr,
            ht3_bits, nullptr, lm.data(), block_end);
        uint64_t cost    = 0u;
        uint32_t asm_pos = start;
        for (const StridedBatch& b : batches) {
            if (n > 0u && asm_pos >= b.pos_end) { continue; }
            const uint32_t mbase = static_cast<uint32_t>(b.match_off);
            const uint32_t p0    = (asm_pos > b.pos_start) ? asm_pos : b.pos_start;
            uint32_t       mi    = mbase;
            while (mi < mbase + b.nmatches && ma.cur[mi] < p0) { ++mi; }
            const uint32_t prev_lm = ctx.long_match_count;
            ctx.matches     = matches_virt_ptr(b.buf.ptr(), mbase);
            ctx.pos_start   = p0;
            ctx.pos_end     = b.pos_end;
            ctx.match_idx   = mi;
            ctx.best_flags  = n ? (fl + (p0 - start)) : nullptr;
            ctx.first_match = n ? (fm.data() + (p0 - start)) : nullptr;
            ctx.short_dist  = n ? (sd.data() + (p0 - start)) : nullptr;
            cost            = call_kernel_checked(ke.fn, &ctx);
            asm_pos         = ctx.pos_cur;
            if (asm_pos < end && ctx.long_match_count > prev_lm
                && lm[ctx.long_match_count - 1u].end_rel == asm_pos - start) {
                warmup_ht3_tail(ht3.data(), ctx.ht3_shift, src,
                                asm_pos - lm[ctx.long_match_count - 1u].len, asm_pos);
            }
        }
        const bool fl_ok  = !n || std::memcmp(fl, ref_fl.data(), n) == 0;
        const bool fm_ok  = !n || std::memcmp(fm.data(), ref_fm.data(), n * sizeof(uint16_t)) == 0;
        const bool sd_ok  = !n || std::memcmp(sd.data(), ref_sd.data(), n * sizeof(uint32_t)) == 0;
        const bool ht3_ok = ht3_equal(ht3, ref_ht3);
        const bool lm_ok  = (ctx.long_match_count == ref_ctx.long_match_count)
                         && (ctx.long_match_count == 0u
                             || std::memcmp(lm.data(), ref_lm.data(),
                                            ctx.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
        const bool ok     = cost == ref_cost && ctx.cost_base == ref_ctx.cost_base
                         && ctx.pos_cur == ref_ctx.pos_cur && ctx.match_idx == ref_ctx.match_idx
                         && ctx.dp_M_cur == ref_ctx.dp_M_cur && ctx.dp_M_p1 == ref_ctx.dp_M_p1
                         && ctx.dp_L == ref_ctx.dp_L && ctx.litlen == ref_ctx.litlen
                         && ctx.ht3_shift == ref_ctx.ht3_shift
                         && std::memcmp(ctx.dp, ref_ctx.dp, sizeof(ref_ctx.dp)) == 0
                         && fl_ok && fm_ok && sd_ok && ht3_ok && lm_ok;
        if (!ok) {
            std::fprintf(stderr, "[FAIL] %s (%s): cost=%llu(ref %llu) pos=%u(ref %u) fl=%d fm=%d sd=%d ht3=%d lm=%d\n",
                         label, ke.name,
                         static_cast<unsigned long long>(cost), static_cast<unsigned long long>(ref_cost),
                         ctx.pos_cur, ref_ctx.pos_cur,
                         fl_ok ? 1 : 0, fm_ok ? 1 : 0, sd_ok ? 1 : 0, ht3_ok ? 1 : 0, lm_ok ? 1 : 0);
            ++g_fail;
            continue;
        }
        if (check_tb && n > 0u && start == 0u) {
            const uint32_t final_len = ctx.pos_cur - start;
            const bool ended_on_long = (ctx.long_match_count > 0u
                                        && lm[ctx.long_match_count - 1u].end_rel == final_len);
            if (!ended_on_long) {
                fl[final_len] = static_cast<uint8_t>(ctx.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
            }
            const bool end_lit = (!ended_on_long) && (((ctx.dp_L - prices.ll_prices[ctx.litlen]) >> 5) < (ctx.dp_M_cur >> 5));
            SeqBuf seqs; uint32_t last_lits = 0u; uint64_t lits = 0u, mats = 0u;
            assert(bulatlz_traceback_opt_parser_zstd_block_ex(
                fl, 0u, final_len, end_lit, ma.cur.data(), ma.pos.data(), ma.len.data(), nv,
                sd.data(), &prices, lm.data(), ctx.long_match_count,
                &seqs.buf, &last_lits, &lits, &mats));
            verify_asm_traceback_parity(label, fl, fm.data(), 0u, final_len, end_lit,
                                        ma.cur.data(), ma.pos.data(), ma.len.data(), sd.data(),
                                        prices, seqs.buf, last_lits, lits, mats,
                                        lm.data(), ctx.long_match_count);
            const uint64_t tb_cost = score_zstd_sequences(src, final_len, seqs.buf.data, seqs.buf.size, last_lits, prices);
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

// Virtual memory helpers (hardware guard pages & 2 GiB sparse mapping)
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

// Test 1: Empty calls (NULL ht3/short_dist), odd/even counts, ht3_bits 1..24, and pure k2..k5 invariance
static void test_empty_and_sizes() {
    assert(BULATLZ_HT3_MIN_BITS == 1u && BULATLZ_HT3_MAX_BITS == 24u && BULATLZ_ZSTD_HT3_DEFAULT_BITS == 14u);
    assert(BULATLZ_HT3_SHORT_MAX_LEN == 4u && BULATLZ_HT3_SHORT_LEN_SHIFT == 29u);
    assert(BULATLZ_HT3_SHORT_DIST_MASK == 0x1FFFFFFFu && BULATLZ_HT3_SHORT_MAX_DIST == 0x1FFFFFFFu);
    assert(BULATLZ_HT3_S3_PREFETCH_DIST == 2u && BULATLZ_HT3_S3_ASM_MARGIN == 5u && BULATLZ_HT3_WARMUP_MULT == 8u);
    assert(bulatlz_ht3_entries(1u) == 2u && bulatlz_ht3_bytes(1u) == 16u && bulatlz_ht3_shift(1u) == 31u);
    assert(bulatlz_ht3_entries(14u) == 16384u && bulatlz_ht3_bytes(14u) == 131072u && bulatlz_ht3_shift(14u) == 18u);
    assert(bulatlz_ht3_entries(24u) == (1u << 24) && bulatlz_ht3_bytes(24u) == (128ULL << 20) && bulatlz_ht3_shift(24u) == 8u);

    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    for (const KernelEntry& ke : kS3Kernels) {
        for (int mode = 0; mode < 2; ++mode) {
            bulatlz_opt_parser_zstd_ctx ctx{};
            ctx.prices = &prices; ctx.cost_base = 12345u;
            ctx.pos_start = mode ? 20u : 10u; ctx.pos_end = 10u; ctx.match_idx = 7u;
            ctx.dp_M_cur = mode ? (2000u << 5) : (500u << 5); ctx.dp_M_p1 = BULATLZ_OPT_ZSTD_INF_STATE; ctx.litlen = 3u;
            ctx.dp_L = (mode ? (400u << 5) : (1200u << 5)) + prices.ll_prices[3]; ctx.short_max_dist = 65535u;
            ctx.ht3_shift = bulatlz_ht3_shift(BULATLZ_ZSTD_HT3_DEFAULT_BITS);
            ctx.pos_cur = 0xDEADBEEFu;
            assert(ke.fn(&ctx) == zstd_ctx_end_cost(ctx) && ctx.match_idx == 7u && ctx.pos_cur == ctx.pos_start);
            ++g_pass;
        }
    }
    std::vector<uint8_t> src(160u);
    static constexpr const char kPat[] = "abcXYZ1234abcXYZ1234def567890def567890";
    for (size_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(kPat[i % (sizeof(kPat) - 1u)]); }
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
    for (uint32_t n : {1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 34u, 35u, 100u}) {
        MatchArrays ma_e, ma_s; ma_e.append_sentinels();
        for (uint32_t p = 10u; p < n; p += 7u) { ma_s.push(p, p - 10u, 10u); }
        const size_t nv = ma_s.cur.size(); ma_s.append_sentinels();
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "s3_empty_n=%u", n);
        check_s3_case(lbl, src.data(), 0u, n, ma_e, 0u, prices, 65535u, empty_ht3);
        std::snprintf(lbl, sizeof(lbl), "s3_sparse_n=%u", n);
        check_s3_case(lbl, src.data(), 0u, n, ma_s, nv, prices, 65535u, empty_ht3);
    }
    // Dynamic ht3_bits boundaries {1, 10, 14, 18, 24} (incl. odd tail n=17 & max 128 MiB high-bucket check)
    {
        MatchArrays ma; ma.push(20u, 10u, 10u); const size_t nv = ma.cur.size(); ma.append_sentinels();
        StridedMatchBuf smb; smb.pack(ma, 0u, nv);
        for (uint32_t bits : {1u, 10u, 14u, 18u, 24u}) {
            const std::vector<bulatlz_ht3_entry> eht(bulatlz_ht3_entries(bits), bulatlz_ht3_entry{0u, 0u});
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "s3_ht3b%u_n64", bits);
            check_s3_case(lbl, src.data(), 0u, 64u, ma, nv, prices, 65535u, eht, 3u, true, true, bits);
            std::snprintf(lbl, sizeof(lbl), "s3_ht3b%u_n17", bits);
            check_s3_case(lbl, src.data(), 0u, 17u, ma, nv, prices, 65535u, eht, 3u, true, true, bits);
            if (bits == 24u) {
                std::vector<uint8_t> fl(64u); std::vector<uint32_t> sd(64u); std::vector<uint16_t> fm(64u);
                std::vector<bulatlz_ht3_entry> ht24(bulatlz_ht3_entries(24u), bulatlz_ht3_entry{0u, 0u});
                bulatlz_opt_parser_zstd_ctx c24 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 65535u, fl.data(), ht24.data(), sd.data(), 24u, fm.data());
                (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &c24);
                bool hit_hi = false;
                for (uint32_t i = 65536u; i < ht24.size(); ++i) { if (ht24[i].pos_p1 != 0u) { hit_hi = true; break; } }
                assert(hit_hi);
                ++g_pass;
            }
        }
        // Pure k2..k5 ignore ht3_shift (even garbage 0xDEADBEEF with NULL ht3)
        for (const KernelEntry& ke : kPureKernels) {
            std::vector<uint8_t>  fl0(64u, 0xAAu), fl1(64u, 0x55u);
            std::vector<uint16_t> fm0(64u, 0x11u), fm1(64u, 0x22u);
            bulatlz_opt_parser_zstd_ctx c0 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 0u, fl0.data(), nullptr, nullptr, BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm0.data());
            bulatlz_opt_parser_zstd_ctx c1 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 64u, 0u, fl1.data(), nullptr, nullptr, BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm1.data());
            c0.ht3_shift = 0u; c1.ht3_shift = 0xDEADBEEFu;
            assert(call_kernel_checked(ke.fn, &c0) == call_kernel_checked(ke.fn, &c1) && fl0 == fl1 && fm0 == fm1 && c1.ht3_shift == 0xDEADBEEFu
                   && std::memcmp(c0.dp, c1.dp, sizeof(c0.dp)) == 0);
            ++g_pass;
        }
    }
}

// Test 2: Exact short match lengths 0..4, 5..16 clamp to 4, packed short_dist[], and 3-byte hash collisions
static void test_short_match_lengths_and_hash3() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    for (uint32_t b = 0u; b < 256u; ++b) { prices.lit_prices[b] = 3000u << 5; }
    static constexpr uint8_t kPat16[16] = {
        0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u,
        0x99u, 0xAAu, 0xBBu, 0xCCu, 0xDDu, 0xEEu, 0x12u, 0x34u
    };
    for (uint32_t target_len : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 16u}) {
        std::vector<uint8_t> src(128u);
        for (uint32_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(0x40u + (i * 13u + 5u) % 120u); }
        const uint32_t pos_a = 8u, pos_b = 48u;
        std::memcpy(src.data() + pos_a, kPat16, 16u);
        std::memcpy(src.data() + pos_b, kPat16, 16u);
        if (target_len < 16u) { src[pos_b + target_len] ^= 0xFFu; }
        const uint32_t hb = hash3_bytes(src[pos_b], src[pos_b + 1u], src[pos_b + 2u]);
        std::vector<bulatlz_ht3_entry> init_ht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
        if (target_len < 3u) { init_ht3[hb] = make_ht3_entry(pos_a + 1u, load_u32_virt(src.data(), pos_a)); }
        MatchArrays ma; ma.append_sentinels();
        StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "s3_exact_lcp_%u", target_len);
        check_s3_case(lbl, src.data(), 0u, 80u, ma, 0u, prices, 65535u, init_ht3);

        // Single-step probe at pos_b verifying packed short_dist[] and every dp[32] lane (exact 3..min(L,4), never >= 5)
        for (const KernelEntry& ke : kS3Kernels) {
            std::vector<bulatlz_ht3_entry> pht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
            pht3[hb] = make_ht3_entry(pos_a + 1u, load_u32_virt(src.data(), pos_a));
            uint8_t fl1 = 0u; uint32_t sd1 = 0u; uint16_t fm1 = 0xBADu;
            bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, pos_b, pos_b + 1u, 65535u, &fl1, pht3.data(), &sd1, BULATLZ_ZSTD_HT3_DEFAULT_BITS, &fm1);
            (void)call_kernel_checked(ke.fn, &ctx);
            assert(fm1 == 0u);
            const uint32_t exp_slen = std::min<uint32_t>(target_len, BULATLZ_HT3_SHORT_MAX_LEN);
            assert(sd1 == pack_short_dist(exp_slen, pos_b - pos_a));
            assert((sd1 >> BULATLZ_HT3_SHORT_LEN_SHIFT) == exp_slen);
            assert((sd1 & BULATLZ_HT3_SHORT_DIST_MASK) == (pos_b - pos_a));
            assert(pht3[hb].pos_p1 == pos_b + 1u && pht3[hb].data4 == load_u32_virt(src.data(), pos_b));
            const uint32_t exp_max = (target_len < 3u) ? 0u : exp_slen;
            const uint32_t of_p = prices.of_prices_lz[bulatlz_zstd_of_lz_index(pos_b - pos_a)];
            for (uint32_t len = 3u; len <= 34u; ++len) {
                const uint32_t k = len - 3u, dp_v = ctx.dp[bulatlz_opt_parser_dp_slot(k)];
                const uint64_t c = ctx.cost_base + static_cast<uint64_t>(dp_v >> 5);
                if (len <= exp_max) {
                    assert(c == static_cast<uint64_t>(prices.ll_prices[0] >> 5) + of_p + (prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] >> 5));
                    assert((dp_v & 31u) == k);
                } else {
                    assert(c >= 0x00800000ULL);
                }
            }
        }
        ++g_pass;
    }
    // Natural 3-byte hash collisions (L=0, L=1) + byte-3 independence (same v3, different byte 3 -> same bucket, slen=3)
    const uint32_t th = hash3_bytes(0x11u, 0x22u, 0x33u);
    uint8_t c0[3]{}, c1[3]{}; bool f0 = false, f1 = false;
    for (uint32_t x2 = 0u; x2 < 256u && !(f0 && f1); ++x2) {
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
    MatchArrays ma; ma.append_sentinels();
    StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
    const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
    check_s3_case("s3_hash3_collisions", src.data(), 0u, 64u, ma, 0u, prices, 65535u, empty_ht3);
    std::vector<uint8_t> fl(64u); std::vector<uint32_t> sd(64u); std::vector<uint16_t> fm(64u);
    std::vector<bulatlz_ht3_entry> ht3 = empty_ht3;
    bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, 0u, 64u, 65535u, fl.data(), ht3.data(), sd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm.data());
    (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &ctx);
    // pos 20 vs 10: 3B match; pos 30 vs 20: byte 0 differs (0B); pos 40 vs 30: byte 0 differs (0x11 vs 0x12 -> 0B)
    assert(sd[20] == pack_short_dist(3u, 10u));
    assert(sd[30] == pack_short_dist(0u, 10u));
    assert(sd[40] == pack_short_dist(0u, 10u));
    assert(ht3[th].pos_p1 == 41u && ht3[th].data4 == load_u32_virt(src.data(), 40u));
    // 1-bit ht3 (ht3_bits=1, ht3_shift=31): both buckets {0, 1} populated under maximal collision pressure
    const std::vector<bulatlz_ht3_entry> empty_ht3_1(2u, bulatlz_ht3_entry{0u, 0u});
    check_s3_case("s3_hash3_bits1", src.data(), 0u, 64u, ma, 0u, prices, 65535u, empty_ht3_1, 3u, true, true, 1u);
    std::vector<bulatlz_ht3_entry> ht1 = empty_ht3_1;
    bulatlz_opt_parser_zstd_ctx ctx1 = make_s3_ctx(src.data(), smb_empty.ptr(), prices, 0u, 64u, 65535u, fl.data(), ht1.data(), sd.data(), 1u, fm.data());
    (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &ctx1);
    assert(ht1[0].pos_p1 != 0u && ht1[1].pos_p1 != 0u);
    ++g_pass;
}

// Test 3: short_max_dist boundaries {0, 1, 8, 65535, 0x1FFFFFFF} & mp1=0/1 (virtual src proves zero src[match_pos] reads)
static void test_short_max_dist_boundaries() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    MatchArrays ma; ma.append_sentinels();
    StridedMatchBuf smb_empty; smb_empty.pack(ma, 0u, 0u);
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});

    {
        std::vector<uint8_t> src(48u, static_cast<uint8_t>('A'));
        check_s3_case("s3_max_dist_0", src.data(), 0u, 32u, ma, 0u, prices, 0u, empty_ht3);
        std::vector<uint8_t> fl(32u); std::vector<uint32_t> sd(32u, 99u); std::vector<uint16_t> fm(32u, 99u);
        std::vector<bulatlz_ht3_entry> ht3 = empty_ht3;
        bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(src.data(), smb_empty.ptr(), prices, 0u, 32u, 0u, fl.data(), ht3.data(), sd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm.data());
        (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &ctx);
        for (uint32_t v : sd) { assert(v == 0u); }
        for (uint32_t v : fm) { assert(v == 0u); }
        ++g_pass;
    }
    static constexpr uint8_t kTag[8] = {0xE1u, 0xE2u, 0xE3u, 0xE4u, 0xE5u, 0xE6u, 0xE7u, 0xE8u};
    uint32_t tag4 = 0u;
    std::memcpy(&tag4, kTag, sizeof(tag4));
    const uint32_t h_tag = hash3_bytes(kTag[0], kTag[1], kTag[2]);
    for (uint32_t max_d : {1u, 8u, 65535u}) {
        std::vector<uint8_t> src(max_d + 40u);
        for (uint32_t i = 0u; i < src.size(); ++i) { src[i] = static_cast<uint8_t>(0x30u + (i * 37u + 11u) % 100u); }
        std::memcpy(src.data(), kTag, 8u); std::memcpy(src.data() + max_d, kTag, 8u);
        std::vector<bulatlz_ht3_entry> ht3_mp1(def_entries, bulatlz_ht3_entry{0u, 0u});
        ht3_mp1[h_tag] = make_ht3_entry(1u, tag4); // match_pos == 0
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "s3_maxd_%u_accept", max_d);
        check_s3_case(lbl, src.data(), max_d, max_d + 4u, ma, 0u, prices, max_d, ht3_mp1, 3u, true, false);
        std::memcpy(src.data() + max_d + 1u, kTag, 8u);
        std::snprintf(lbl, sizeof(lbl), "s3_maxd_%u_reject", max_d);
        check_s3_case(lbl, src.data(), max_d + 1u, max_d + 5u, ma, 0u, prices, max_d, ht3_mp1, 3u, true, false);
        std::snprintf(lbl, sizeof(lbl), "s3_maxd_%u_empty", max_d);
        check_s3_case(lbl, src.data(), max_d, max_d + 4u, ma, 0u, prices, max_d, empty_ht3, 3u, true, false);
    }

    // 29-bit packed short_dist distance ceiling: 0x1FFFFFFF (512 MiB - 1) accept, 0x20000000 (512 MiB) reject
    std::vector<uint8_t> win(32u, 0x22u);
    std::memcpy(win.data(), kTag, 8u);
    const struct { const char* lbl; uint32_t pos, max_d, exp_sd; } c512m[] = {
        {"s3_512m_1fffffff_accept", 0x1FFFFFFFu, BULATLZ_HT3_SHORT_MAX_DIST, pack_short_dist(4u, 0x1FFFFFFFu)},
        {"s3_512m_20000000_reject", 0x20000000u, BULATLZ_HT3_SHORT_MAX_DIST, 0u},
        {"s3_512m_7fffffff_reject", 0x7FFFFFFFu, BULATLZ_HT3_SHORT_MAX_DIST, 0u},
    };
    for (const auto& tc : c512m) {
        const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(
            reinterpret_cast<uintptr_t>(win.data()) - static_cast<uintptr_t>(tc.pos));
        std::vector<bulatlz_ht3_entry> init_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
        init_ht3[h_tag] = make_ht3_entry(1u, tag4);
        for (uint32_t step_n : {1u, 2u}) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s_n%u", tc.lbl, step_n);
            check_s3_case(lbl, vsrc, tc.pos, tc.pos + step_n, ma, 0u, prices, tc.max_d, init_ht3, 3u, true, false);
            std::vector<uint8_t> fl(step_n, 0u); std::vector<uint32_t> sd(step_n, 0xBADu); std::vector<uint16_t> fm(step_n, 0xBADu);
            std::vector<bulatlz_ht3_entry> ht3 = init_ht3;
            bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(vsrc, smb_empty.ptr(), prices, tc.pos, tc.pos + step_n, tc.max_d, fl.data(), ht3.data(), sd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm.data());
            (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &ctx);
            assert(sd[0] == tc.exp_sd && fm[0] == 0u && ht3[h_tag].pos_p1 == tc.pos + 1u && ht3[h_tag].data4 == tag4);
            ++g_pass;
        }
    }

    // Shared pipeline_common ht3 helpers & bulatlz_ht3_step_tail_c direct edge coverage
    {
        assert(bulatlz_ht3_genuine_end(0u) == 0u && bulatlz_ht3_genuine_end(3u) == 0u
               && bulatlz_ht3_genuine_end(4u) == 1u && bulatlz_ht3_genuine_end(100u) == 97u);
        assert(bulatlz_ht3_safe_asm_end(0u) == 0u && bulatlz_ht3_safe_asm_end(5u) == 0u
               && bulatlz_ht3_safe_asm_end(6u) == 1u && bulatlz_ht3_safe_asm_end(100u) == 95u);
        assert(bulatlz_ht3_short_max_dist(0u) == 0u && bulatlz_ht3_short_max_dist(1u) == 0u
               && bulatlz_ht3_short_max_dist(2u) == 1u && bulatlz_ht3_short_max_dist(65536u) == 65535u
               && bulatlz_ht3_short_max_dist(1u << 29) == BULATLZ_HT3_SHORT_MAX_DIST
               && bulatlz_ht3_short_max_dist(1u << 30) == BULATLZ_HT3_SHORT_MAX_DIST);

        const uint32_t shift1 = bulatlz_ht3_shift(1u);
        const uint8_t  buf[12] = {'A', 'B', 'C', 0x00u, 'A', 'B', 'C', 'Z', 'X', 'Y', 'Z', '!'};
        uint32_t       d = 99u, l = 99u;

        // avail < 3: no lookup/insert, zeroes out_dist/out_len
        std::vector<bulatlz_ht3_entry> ht(2u, make_ht3_entry(1u, 0x00434241u));
        for (uint32_t pos = 10u; pos <= 12u; ++pos) {
            const uint32_t sd = bulatlz_ht3_step_tail_c(ht.data(), shift1, 65535u, buf, 0u, 12u, pos, &d, &l);
            assert(sd == 0u && d == 0u && l == 0u);
        }
        assert(ht[0].pos_p1 == 1u && ht[1].pos_p1 == 1u);

        // avail == 3: lookup-only (does not overwrite slot), clamps to 3B even when old.data4 high byte == 0
        const uint32_t h_abc = hash3_bytes('A', 'B', 'C', shift1);
        ht.assign(2u, bulatlz_ht3_entry{0u, 0u});
        ht[h_abc] = make_ht3_entry(101u, 0x00434241u); // logical pos 100, bytes "ABC\0"
        const uint32_t sd3 = bulatlz_ht3_step_tail_c(ht.data(), shift1, 10u, buf, 100u, 107u, 104u, &d, &l);
        assert(sd3 == pack_short_dist(3u, 4u) && d == 4u && l == 3u);
        assert(ht[h_abc].pos_p1 == 101u && ht[h_abc].data4 == 0x00434241u); // untouched

        // avail == 4: inserts {pos+1, cur4}, exact 3B match, short_max_dist reject, and collision slen < 3
        uint32_t cur4_at4 = 0u;
        std::memcpy(&cur4_at4, buf + 4u, 4u);
        const uint32_t sd4 = bulatlz_ht3_step_tail_c(ht.data(), shift1, 4u, buf, 100u, 108u, 104u, &d, &l);
        assert(sd4 == pack_short_dist(3u, 4u) && d == 4u && l == 3u);
        assert(ht[h_abc].pos_p1 == 105u && ht[h_abc].data4 == cur4_at4);

        // short_max_dist == 3 rejects dist == 4 (still inserts cur4)
        ht[h_abc] = make_ht3_entry(101u, cur4_at4);
        assert(bulatlz_ht3_step_tail_c(ht.data(), shift1, 3u, buf, 100u, 108u, 104u, &d, &l) == 0u
               && d == 0u && l == 0u && ht[h_abc].pos_p1 == 105u);

        // 4B exact match at avail == 4
        ht[h_abc] = make_ht3_entry(101u, cur4_at4);
        assert(bulatlz_ht3_step_tail_c(ht.data(), shift1, 4u, buf, 100u, 108u, 104u, &d, &l) == pack_short_dist(4u, 4u)
               && d == 4u && l == 4u);

        // Hash collision with slen == 2 (< 3): returns packed (2 << 29) | dist, but out_dist/out_len stay 0
        ht[h_abc] = make_ht3_entry(101u, cur4_at4 ^ 0x00FF0000u); // byte 2 differs -> slen == 2
        assert(bulatlz_ht3_step_tail_c(ht.data(), shift1, 4u, buf, 100u, 108u, 104u, &d, &l) == pack_short_dist(2u, 4u)
               && d == 0u && l == 0u);
        ++g_pass;
    }
}

// Test 4: Competition between short matches and 0/1/2/3/4/6 Pass 2 matches (.slow) + non-monotonic of_prices
static void test_pass2_competition_and_slow() {
    std::vector<uint8_t> src(400u);
    for (uint32_t i = 0u; i < 400u; ++i) { src[i] = static_cast<uint8_t>('a' + (i % 4u)); }
    bulatlz_opt_parser_zstd_prices p_std{}, p_nm{};
    bulatlz_init_zstd_default_prices(&p_std, 3u, 256u);
    p_nm = p_std;
    p_nm.of_prices_lz[61u] = 5000u; p_nm.of_prices_lz[60u] = 4000u;
    p_nm.of_prices_lz[57u] = 300u;  p_nm.of_prices_lz[56u] = 150u;
    const bulatlz_opt_parser_zstd_prices* psets[2] = {&p_std, &p_nm};
    const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
    const std::vector<bulatlz_ht3_entry> empty_ht3_10(bulatlz_ht3_entries(10u), bulatlz_ht3_entry{0u, 0u});
    for (int pi = 0; pi < 2; ++pi) {
        for (uint32_t tpos : {160u, 161u, 180u}) {
            const uint32_t n = (tpos == 180u) ? 181u : 220u;
            for (uint32_t cnt : {0u, 1u, 2u, 3u, 4u, 6u}) {
                MatchArrays ma;
                for (uint32_t m = 0u; m < cnt; ++m) { ma.push(tpos, tpos - 4u * (1u + m * 8u), 4u + m * 5u); }
                if (tpos + 3u < n) { ma.push(tpos + 3u, tpos + 3u - 8u, 12u); }
                const size_t nv = ma.cur.size(); ma.append_sentinels();
                char lbl[48]; std::snprintf(lbl, sizeof(lbl), "s3_comp_p%d_%u_%u", pi, tpos, cnt);
                check_s3_case(lbl, src.data(), 0u, n, ma, nv, *psets[pi], 65535u, empty_ht3);
                if (pi == 0 && tpos == 161u) {
                    std::snprintf(lbl, sizeof(lbl), "s3_comp_b10_%u", cnt);
                    check_s3_case(lbl, src.data(), 0u, n, ma, nv, *psets[pi], 65535u, empty_ht3_10, 3u, true, true, 10u);
                }
            }
        }
    }

    // s3 long-match (>34) inline ht3 trailing-64 warmup, h(q)/h(q+1) re-priming, .slow_* trigger, and exit no-warmup
    {
        std::vector<uint8_t> lsrc(320u);
        XorShift64 rng(0x7711223344556677ULL);
        for (uint8_t& b : lsrc) { b = static_cast<uint8_t>(rng.u32()); }
        // Place unique 4-byte patterns inside [p .. q - 64) (must NOT enter ht3 for L=100) and inside [q - 64 .. q)
        // (MUST enter ht3 and be found immediately at q and q + 1 via re-primed h_even / h_odd!).
        const uint32_t p = 20u;
        for (uint32_t L : {35u, 64u, 100u}) {
            const uint32_t q = p + L;
            // Distinct 4B tag at p (skipped when L=100) and two tags inside [q-64..q) repeated at q and q+1
            std::vector<uint8_t> buf = lsrc;
            buf[q - 30u] = 0x11u; buf[q - 29u] = 0x22u; buf[q - 28u] = 0x33u; buf[q - 27u] = 0x44u;
            buf[q - 26u] = 0x55u;
            // Place 5B copy at q..q+4 so BOTH q (matching q-30, len=4) AND q+1 (matching q-29, len=4) hit via re-primed h_even & h_odd!
            std::memcpy(buf.data() + q, buf.data() + (q - 30u), 5u);

            MatchArrays ma;
            // Add 6 short matches + 1 long match at slot 6 to also hit .slow_* on s3_k2..k5
            for (uint32_t m = 0u; m < 6u; ++m) { ma.push(p, p - (1u + m), 5u + m); }
            ma.push(p, p - 12u, L);
            const size_t nv = ma.cur.size(); ma.append_sentinels();

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "s3_long_warmup_L=%u", L);
            check_s3_case(lbl, buf.data(), 0u, q + 24u, ma, nv, p_std, 65535u, empty_ht3, 3u, true, true, BULATLZ_ZSTD_HT3_DEFAULT_BITS, 300u);
            std::snprintf(lbl, sizeof(lbl), "s3_long_warmup_b1_L=%u", L);
            check_s3_case(lbl, buf.data(), 0u, q + 24u, ma, nv, p_std, 65535u,
                          std::vector<bulatlz_ht3_entry>(2u, bulatlz_ht3_entry{0u, 0u}), 3u, true, true, 1u, 300u);

            // Direct probe verifying short_dist[q] and short_dist[q + 1] hit distance 30, and for L=100 pos p is NOT in ht3
            StridedMatchBuf smb; smb.pack(ma, 0u, nv);
            std::vector<uint8_t> fl(q + 24u, 0x2Au);
            std::vector<uint32_t> sd(q + 24u, 0u);
            std::vector<uint16_t> fm(q + 24u, 0u);
            std::vector<bulatlz_ht3_entry> ht = empty_ht3;
            bulatlz_opt_zstd_long_match lm[8]{};
            bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(
                buf.data(), smb.ptr(), p_std, 0u, q + 24u, 65535u, fl.data(), ht.data(), sd.data(),
                BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm.data(), lm, 300u);
            (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k3_avx2, &ctx);
            assert(ctx.pos_cur == q + 24u && ctx.long_match_count == 1u && lm[0].len == L && lm[0].dist == 12u);
            assert(sd[q] == pack_short_dist(4u, 30u));
            assert(sd[q + 1u] == pack_short_dist(4u, 30u));
            if (L == 100u) {
                // pos p (= 20 < q - 64 = 56) must NOT have been inserted by the trailing-64 warmup!
                const uint32_t hp = hash3_u32(load_u32_virt(buf.data(), p));
                assert(ht[hp].pos_p1 != p + 1u);
            }
            ++g_pass;

            // Exit jump (pos_end == q and pos_end == q - 5): ASM must NOT warm ht3 on .long_match_exit!
            for (uint32_t pend : {q, q - 5u}) {
                std::vector<bulatlz_ht3_entry> ht_ex = empty_ht3;
                std::vector<uint8_t> fl_ex(pend, 0x2Au);
                std::vector<uint32_t> sd_ex(pend, 0u);
                std::vector<uint16_t> fm_ex(pend, 0u);
                bulatlz_opt_zstd_long_match lm_ex[8]{};
                bulatlz_opt_parser_zstd_ctx cex = make_s3_ctx(
                    buf.data(), smb.ptr(), p_std, 0u, pend, 65535u, fl_ex.data(), ht_ex.data(), sd_ex.data(),
                    BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm_ex.data(), lm_ex, 300u);
                (void)call_kernel_checked(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &cex);
                assert(cex.pos_cur == q && cex.long_match_count == 1u && lm_ex[0].len == L);
                // Every ht3 entry must have pos_p1 <= p (nothing from [p..q) written on exit!)
                for (const bulatlz_ht3_entry& e : ht_ex) { assert(e.pos_p1 <= p); }
                ++g_pass;
            }
        }
    }
}

// Test 5: Streaming across renorm chunk (4096) & wrapped virtual src base (2/4 GiB, UINT32_MAX-1)
static void test_streaming_and_virtual_base() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    prices.ll_prices[1] = 1700u << 5; prices.ll_prices[3] = 800u << 5; prices.ll_prices[7] = 600u << 5;
    bulatlz_rebuild_zstd_diff_ll(&prices);
    const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});

    // 5a. Multi-chunk streaming across 4096 renorm boundary with persistent ht3 (ht3_bits in {1, 10, 14})
    {
        constexpr uint32_t N = 9000u;
        XorShift64 rng(0xFEEDFACE12345678ULL);
        std::vector<uint8_t> src(N + 16u);
        for (uint8_t& b : src) { b = static_cast<uint8_t>('A' + (rng.u32() % 10u)); }
        MatchArrays ma;
        for (uint32_t p = 16u; p < N; ++p) {
            if ((rng.u32() & 7u) == 0u) {
                const uint32_t cnt = 1u + (rng.u32() % 5u);
                if (ma.cur.size() + cnt > kMaxBatchMatches) { break; }
                for (uint32_t m = 0u; m < cnt; ++m) {
                    const uint32_t raw_l = 5u + (rng.u32() % 32u);
                    const uint32_t len   = (p + 35u <= N) ? raw_l : std::min<uint32_t>(raw_l, BULATLZ_OPT_ZSTD_MAX_LEN);
                    ma.push(p, p - (1u + (rng.u32() % std::min<uint32_t>(p, 2048u))), len);
                }
            }
        }
        const size_t nv = ma.cur.size();
        assert(nv <= kMaxBatchMatches);
        StridedMatchBuf smb; smb.pack(ma, 0u, nv);
        const uint32_t steps[] = {1u, 2u, 3u, 7u, 17u, 33u, 4095u, 4096u, 4097u};
        for (uint32_t ht3_bits : {1u, 10u, 14u}) {
            const std::vector<bulatlz_ht3_entry> eht(bulatlz_ht3_entries(ht3_bits), bulatlz_ht3_entry{0u, 0u});
            const uint64_t u64 = opt_parser_zstd_s3_ref_u64(src.data(), 0u, N, ma, prices, 4096u, eht, 3u, ht3_bits, N);
            for (const KernelEntry& ke : kS3Kernels) {
                std::vector<uint8_t>  s_fl(N, 0x2Au), c_fl(N, 0x2Au);
                std::vector<uint32_t> s_sd(N, 0xDEADBEEFu), c_sd(N, 0xDEADBEEFu);
                std::vector<uint16_t> s_fm(N, 0xDEADu), c_fm(N, 0xDEADu);
                std::vector<bulatlz_ht3_entry> s_ht = eht, c_ht = eht;
                std::vector<bulatlz_opt_zstd_long_match> s_lm(N / 35u + 4u), c_lm(N / 35u + 4u);
                bulatlz_opt_parser_zstd_ctx single = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, N, 4096u, s_fl.data(), s_ht.data(), s_sd.data(), ht3_bits, s_fm.data(), s_lm.data(), N);
                const uint64_t sc = call_kernel_checked(ke.fn, &single);
                bulatlz_opt_parser_zstd_ctx stream = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 0u, 4096u, nullptr, c_ht.data(), nullptr, ht3_bits, nullptr, c_lm.data(), N);
                uint64_t cc = 0u;
                for (uint32_t pos = 0u, si = 0u; pos < N;) {
                    const uint32_t nxt = std::min<uint32_t>(pos + steps[si++ % 9u], N);
                    const uint32_t prev_lm = stream.long_match_count;
                    stream.pos_start = pos; stream.pos_end = nxt;
                    stream.best_flags = c_fl.data() + pos; stream.short_dist = c_sd.data() + pos; stream.first_match = c_fm.data() + pos;
                    cc = call_kernel_checked(ke.fn, &stream);
                    assert(stream.pos_cur >= nxt);
                    if (stream.pos_cur < N && stream.long_match_count > prev_lm
                        && c_lm[stream.long_match_count - 1u].end_rel == stream.pos_cur) {
                        warmup_ht3_tail(c_ht.data(), stream.ht3_shift, src.data(),
                                        stream.pos_cur - c_lm[stream.long_match_count - 1u].len, stream.pos_cur);
                    }
                    pos = stream.pos_cur;
                }
                assert(sc == u64 && cc == u64 && single.pos_cur == N && stream.pos_cur == N);
                assert(single.match_idx == nv && stream.match_idx == nv);
                assert(single.long_match_count == stream.long_match_count && single.long_match_count > 0u);
                assert(std::memcmp(s_lm.data(), c_lm.data(), single.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
                assert(single.cost_base == stream.cost_base && single.dp_M_cur == stream.dp_M_cur && single.dp_L == stream.dp_L);
                assert(std::memcmp(single.dp, stream.dp, sizeof(single.dp)) == 0 && s_fl == c_fl && s_fm == c_fm && s_sd == c_sd && ht3_equal(s_ht, c_ht));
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
                cap_ma.push(p, p - (1u + static_cast<uint32_t>(i % 31u)), 5u + static_cast<uint32_t>(i % 30u));
            }
            StridedMatchBuf cap_smb; cap_smb.pack(cap_ma, 0u, max_valid, sentinel_pad);
            std::vector<uint8_t>  rfl(kCapN, 0xA5u), afl(kCapN, 0x5Au);
            std::vector<uint32_t> rsd(kCapN), asd(kCapN);
            std::vector<uint16_t> rfm(kCapN), afm(kCapN);
            std::vector<bulatlz_ht3_entry> rht = empty_ht3, aht = empty_ht3;
            bulatlz_opt_parser_zstd_ctx rctx = make_s3_ctx(src.data(), cap_smb.ptr(), prices, 0u, kCapN, 4096u, rfl.data(), rht.data(), rsd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, rfm.data());
            bulatlz_opt_parser_zstd_ctx actx = make_s3_ctx(src.data(), cap_smb.ptr(), prices, 0u, kCapN, 4096u, afl.data(), aht.data(), asd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, afm.data());
            const uint64_t rc = opt_parser_zstd_s3_ref_exact(&rctx);
            const uint64_t ac = call_kernel_checked(ke.fn, &actx);
            const uint64_t uc = opt_parser_zstd_s3_ref_u64(src.data(), 0u, kCapN, cap_ma, prices, 4096u, empty_ht3);
            assert(ac == rc && rc == uc && actx.match_idx == max_valid && afl == rfl && afm == rfm && asd == rsd && ht3_equal(aht, rht));
            assert(afm[kCapN - 1u] == static_cast<uint16_t>(max_valid));
            assert(std::memcmp(actx.dp, rctx.dp, sizeof(rctx.dp)) == 0);
            ++g_pass;
        }
        // Direct local `out_offset` inside StridedMatchBuf (up to 16399) + high uint16_t (>32767) across s3_k2..k5 (incl. .slow)
        {
            constexpr uint32_t kVN = 257u;
            MatchArrays vma;
            for (uint32_t p = 16u; p < kVN; p += 11u) {
                const uint32_t cnt = (p == 49u) ? 9u : (1u + (p % 4u));
                for (uint32_t m = 0u; m < cnt; ++m) { vma.push(p, p - (1u + m), 5u + m * 3u); }
            }
            const size_t vnv = vma.cur.size();
            StridedMatchBuf vsmb; vsmb.pack(vma, 0u, vnv);
            std::vector<uint8_t> rfl(kVN); std::vector<uint32_t> rsd(kVN); std::vector<uint16_t> rfm(kVN);
            std::vector<bulatlz_ht3_entry> rht = empty_ht3;
            bulatlz_opt_parser_zstd_ctx rctx = make_s3_ctx(src.data(), vsmb.ptr(), prices, 0u, kVN, 4096u, rfl.data(), rht.data(), rsd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, rfm.data());
            const uint64_t rc = opt_parser_zstd_s3_ref_exact(&rctx);
            const uint32_t max_local_off =
                static_cast<uint32_t>(BULATLZ_OUT_STRIDE_U32 - vnv - BULATLZ_OPT_PARSER_SENTINEL_PAD);
            for (uint32_t out_off : {1u, 37u, 4095u, static_cast<uint32_t>(BULATLZ_STRETCH_MATCH_FLUSH_LIMIT), max_local_off}) {
                StridedMatchBuf off_buf;
                uint32_t* const oc = off_buf.ptr() + out_off;
                std::memcpy(oc, vma.cur.data(), vnv * sizeof(uint32_t));
                std::memcpy(oc + BULATLZ_OUT_STRIDE_U32, vma.pos.data(), vnv * sizeof(uint32_t));
                std::memcpy(oc + 2u * BULATLZ_OUT_STRIDE_U32, vma.len.data(), vnv * sizeof(uint32_t));
                bulatlz_write_opt_parser_sentinels(oc, vnv);
                for (const KernelEntry& ke : kS3Kernels) {
                    std::vector<uint8_t> afl(kVN); std::vector<uint32_t> asd(kVN); std::vector<uint16_t> afm(kVN, 0xBADu);
                    std::vector<bulatlz_ht3_entry> aht = empty_ht3;
                    bulatlz_opt_parser_zstd_ctx actx = make_s3_ctx(src.data(), off_buf.ptr(), prices, 0u, kVN, 4096u, afl.data(), aht.data(), asd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, afm.data());
                    actx.match_idx = out_off;
                    const uint64_t ac = call_kernel_checked(ke.fn, &actx);
                    assert(ac == rc && actx.match_idx == out_off + static_cast<uint32_t>(vnv) && afl == rfl && asd == rsd && ht3_equal(aht, rht));
                    for (uint32_t i = 0u; i < kVN; ++i) { assert(afm[i] == static_cast<uint16_t>(rfm[i] + out_off)); }
                    ++g_pass;
                }
            }
            for (uint32_t mbase : {40000u, 65535u - static_cast<uint32_t>(vnv)}) {
                for (const KernelEntry& ke : kS3Kernels) {
                    std::vector<uint8_t> afl(kVN); std::vector<uint32_t> asd(kVN); std::vector<uint16_t> afm(kVN, 0xBADu);
                    std::vector<bulatlz_ht3_entry> aht = empty_ht3;
                    bulatlz_opt_parser_zstd_ctx actx = make_s3_ctx(src.data(), matches_virt_ptr(vsmb.ptr(), mbase), prices, 0u, kVN, 4096u, afl.data(), aht.data(), asd.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, afm.data());
                    actx.match_idx = mbase;
                    const uint64_t ac = call_kernel_checked(ke.fn, &actx);
                    assert(ac == rc && actx.match_idx == mbase + static_cast<uint32_t>(vnv) && afl == rfl && asd == rsd && ht3_equal(aht, rht));
                    for (uint32_t i = 0u; i < kVN; ++i) { assert(afm[i] == static_cast<uint16_t>(rfm[i] + mbase)); }
                    ++g_pass;
                }
            }
        }
    }
    // 5b. Wrapped virtual src base near/crossing 2 GiB, near 4 GiB, and exact pos_end == UINT32_MAX - 1
    {
        XorShift64 rng(0xABCDEF0123456789ULL);
        std::vector<uint8_t> raw(1040u);
        for (uint8_t& b : raw) { b = static_cast<uint8_t>('A' + (rng.u32() % 6u)); }
        const struct { uint32_t base, n; } wraps[] = {
            {0x7FFFFE00u, 1024u}, {0xFFFFF800u, 1024u}, {0xFFFFFFFEu - 17u, 17u}, {0xFFFFFFFEu - 16u, 16u},
        };
        for (const auto& wc : wraps) {
            MatchArrays ma0, ma1;
            for (uint32_t p = 4u; p < wc.n; p += 5u) {
                const uint32_t d = 1u + (p % 4u);
                const uint32_t l = (wc.n >= 128u && p == 49u) ? 45u : 7u;
                ma0.push(p, p - d, l); ma1.push(wc.base + p, wc.base + p - d, l);
            }
            StridedMatchBuf smb0, smb1;
            smb0.pack(ma0, 0u, ma0.cur.size()); smb1.pack(ma1, 0u, ma1.cur.size());
            const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<uintptr_t>(raw.data()) - static_cast<uintptr_t>(wc.base));
            for (const KernelEntry& ke : kS3Kernels) {
                std::vector<uint8_t>  bf0(wc.n, 0x2Au), bf1(wc.n, 0x2Au);
                std::vector<uint32_t> sd0(wc.n, 0xDEADBEEFu), sd1(wc.n, 0xDEADBEEFu);
                std::vector<uint16_t> fm0(wc.n, 0xDEADu), fm1(wc.n, 0xDEADu);
                std::vector<bulatlz_ht3_entry> ht0 = empty_ht3, ht1 = empty_ht3;
                bulatlz_opt_zstd_long_match lm0[16]{}, lm1[16]{};
                bulatlz_opt_parser_zstd_ctx c0 = make_s3_ctx(raw.data(), smb0.ptr(), prices, 0u, wc.n, 256u, bf0.data(), ht0.data(), sd0.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm0.data(), lm0, wc.n);
                bulatlz_opt_parser_zstd_ctx c1 = make_s3_ctx(vsrc, smb1.ptr(), prices, wc.base, wc.base + wc.n, 256u, bf1.data(), ht1.data(), sd1.data(), BULATLZ_ZSTD_HT3_DEFAULT_BITS, fm1.data(), lm1, wc.base + wc.n);
                assert(call_kernel_checked(ke.fn, &c0) == call_kernel_checked(ke.fn, &c1) && bf0 == bf1 && fm0 == fm1 && sd0 == sd1 && c0.cost_base == c1.cost_base);
                assert(c1.pos_cur == c0.pos_cur + wc.base && c0.long_match_count == c1.long_match_count);
                assert(c0.long_match_count == 0u || std::memcmp(lm0, lm1, c0.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
                for (size_t i = 0u; i < ht0.size(); ++i) {
                    assert(ht1[i].pos_p1 == (ht0[i].pos_p1 ? (ht0[i].pos_p1 + wc.base) : 0u));
                    assert(ht1[i].data4 == ht0[i].data4);
                }
                ++g_pass;
            }
        }
    }
}

// Test 6: Hardware guard pages before buf[0], at pos_end + 5, and flush after 16 B ht3 (ht3_bits=1)
static void test_guard_pages() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    SandwichedGuardBuf sand(8192u);
    const uint32_t def_entries = bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS);
    const std::vector<bulatlz_ht3_entry> empty_ht3(def_entries, bulatlz_ht3_entry{0u, 0u});
    MatchArrays ma_empty; ma_empty.append_sentinels();

    // 6a. Leading guard flush before buf[0]: empty ht3, out-of-dict mp1, short_max_dist=0,
    //     and in-dict mp1 whose match_pos lies directly in the NOACCESS guard page (proves zero src[match_pos] reads)
    uint8_t* const head = sand.head();
    for (uint32_t i = 0u; i < 256u; ++i) { head[i] = static_cast<uint8_t>('A' + (i % 5u)); }
    check_s3_case("s3_guard_head_empty", head, 0u, 128u, ma_empty, 0u, prices, 65535u, empty_ht3);
    const uint8_t* const vsrc = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(head) - 1000u);
    check_s3_case("s3_guard_head_maxd0", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 0u,
                  std::vector<bulatlz_ht3_entry>(def_entries, make_ht3_entry(999u, 0x41424344u)), 3u, true, false);
    check_s3_case("s3_guard_head_ood", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 499u,
                  std::vector<bulatlz_ht3_entry>(def_entries, make_ht3_entry(501u, 0x41424344u)), 3u, true, false);
    {
        // match_pos = 500 -> vsrc + 500 = head - 500 lies strictly inside the leading NOACCESS guard page!
        std::vector<bulatlz_ht3_entry> ht_in_guard(def_entries, bulatlz_ht3_entry{0u, 0u});
        const uint32_t head4 = load_u32_virt(head, 0u);
        ht_in_guard[hash3_u32(head4)] = make_ht3_entry(501u, head4);
        check_s3_case("s3_guard_head_indict_no_src_read", vsrc, 1000u, 1064u, ma_empty, 0u, prices, 500u,
                      ht_in_guard, 3u, true, false);
    }

    // 6b. Trailing guard flush EXACTLY at src + pos_end + 5 (BULATLZ_HT3_S3_ASM_MARGIN; last readable byte = pos_end + 4)
    for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 64u, 65u, 128u}) {
        uint8_t* const buf = sand.tail_aligned(static_cast<size_t>(n) + BULATLZ_HT3_S3_ASM_MARGIN);
        for (uint32_t i = 0u; i < n + BULATLZ_HT3_S3_ASM_MARGIN; ++i) { buf[i] = static_cast<uint8_t>('A' + (i % 3u)); }
        MatchArrays ma;
        if (n >= 6u) { ma.push(n - 1u, n - 4u, 8u); }
        const size_t nv = ma.cur.size(); ma.append_sentinels();
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "s3_guard_tail_p5_n=%u", n);
        check_s3_case(lbl, buf, 0u, n, ma, nv, prices, 65535u, empty_ht3);
    }

    // 6c. Simultaneous leading AND trailing guard (buf[-1] and buf[pos_end + 5] both NOACCESS)
    for (uint32_t i = 0u; i < sand.usable; ++i) { head[i] = static_cast<uint8_t>('a' + (i % 7u)); }
    check_s3_case("s3_guard_dual_exact", head, 0u,
                  static_cast<uint32_t>(sand.usable - BULATLZ_HT3_S3_ASM_MARGIN),
                  ma_empty, 0u, prices, 65535u, empty_ht3);

    // 6d. 16-byte ht3 (ht3_bits=1, 2 x 8 B slots, ht3_shift=31) flush against trailing guard page
    const size_t ht3_min_bytes = static_cast<size_t>(bulatlz_ht3_bytes(1u));
    assert(ht3_min_bytes == 16u);
    SandwichedGuardBuf ht3_guard(ht3_min_bytes);
    bulatlz_ht3_entry* const ht3_tail = reinterpret_cast<bulatlz_ht3_entry*>(ht3_guard.tail_aligned(ht3_min_bytes));
    StridedMatchBuf smb_empty; smb_empty.pack(ma_empty, 0u, 0u);
    std::vector<uint8_t> fl(128u); std::vector<uint32_t> sd(128u); std::vector<uint16_t> fm(128u);
    for (const KernelEntry& ke : kS3Kernels) {
        ht3_tail[0] = make_ht3_entry(0u, 0u);
        ht3_tail[1] = make_ht3_entry(0u, 0u);
        bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(head, smb_empty.ptr(), prices, 0u, 128u, 65535u, fl.data(), ht3_tail, sd.data(), 1u, fm.data());
        (void)call_kernel_checked(ke.fn, &ctx);
        assert(ht3_tail[0].pos_p1 != 0u && ht3_tail[1].pos_p1 != 0u);
        ++g_pass;
    }

    // 6e. bulatlz_ht3_step_tail_c flush against trailing NOACCESS guard page (avail = 4, 3, 2, 1, 0)
    {
        uint8_t* const tail4 = sand.tail_aligned(4u);
        tail4[0] = 'A'; tail4[1] = 'B'; tail4[2] = 'C'; tail4[3] = 'D';
        const uint32_t shift1 = bulatlz_ht3_shift(1u);
        const uint32_t h_abc  = hash3_bytes('A', 'B', 'C', shift1);
        const uint32_t h_bcd  = hash3_bytes('B', 'C', 'D', shift1);
        ht3_tail[0] = make_ht3_entry(0u, 0u);
        ht3_tail[1] = make_ht3_entry(0u, 0u);
        ht3_tail[h_abc] = make_ht3_entry(91u, 0x44434241u); // "ABCD" at pos 90
        uint32_t d = 0u, l = 0u;
        assert(bulatlz_ht3_step_tail_c(ht3_tail, shift1, 65535u, tail4, 100u, 104u, 100u, &d, &l)
               == pack_short_dist(4u, 10u) && d == 10u && l == 4u);
        ht3_tail[h_bcd] = make_ht3_entry(92u, 0x00444342u); // "BCD\0" at pos 91
        assert(bulatlz_ht3_step_tail_c(ht3_tail, shift1, 65535u, tail4, 100u, 104u, 101u, &d, &l)
               == pack_short_dist(3u, 10u) && d == 10u && l == 3u);
        for (uint32_t pos = 102u; pos <= 104u; ++pos) {
            assert(bulatlz_ht3_step_tail_c(ht3_tail, shift1, 65535u, tail4, 100u, 104u, pos, &d, &l) == 0u
                   && d == 0u && l == 0u);
        }
        ++g_pass;
    }

    // 6f. s3 long-match guard pages: in-slice jump landing at q = pos_end - 1 (re-primes h(q) & h(q+1) up to pos_end + 4)
    //     and exit jumps (q == pos_end and q > pos_end) flush against trailing NOACCESS guard at src + pos_end + 5
    {
        const uint32_t n = 128u;
        uint8_t* const buf = sand.tail_aligned(static_cast<size_t>(n) + BULATLZ_HT3_S3_ASM_MARGIN);
        for (uint32_t i = 0u; i < n + BULATLZ_HT3_S3_ASM_MARGIN; ++i) { buf[i] = static_cast<uint8_t>('A' + (i % 7u)); }
        for (uint32_t mlen : {87u, 88u, 120u}) { // from p=40: q = 127 (n-1), 128 (n), 160 (>n)
            MatchArrays ma;
            ma.push(40u, 10u, mlen);
            ma.append_sentinels();
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "s3_guard_long_ml=%u", mlen);
            check_s3_case(lbl, buf, 0u, n, ma, 1u, prices, 65535u, empty_ht3, 3u, true, mlen <= 88u,
                          BULATLZ_ZSTD_HT3_DEFAULT_BITS, 40u + mlen);
        }
    }
}

// Test 7: Randomized differential fuzzing across s3_k2/k3/k4/k5 and ht3_bits {1..18} (incl. chunked splits)
static void test_random_fuzz() {
    XorShift64 rng(0x55AA33CC11EE7799ULL);
    const uint32_t dist_pool[] = {0u, 1u, 2u, 7u, 16u, 64u, 256u, 4096u, 65535u};
    const uint32_t ht3_pool[]  = {1u, 2u, 7u, 10u, 14u, 16u, 18u};
    for (uint32_t trial = 0u; trial < 40u; ++trial) {
        const uint32_t ht3_bits = ht3_pool[trial % (sizeof(ht3_pool) / sizeof(ht3_pool[0]))];
        const std::vector<bulatlz_ht3_entry> empty_ht3(bulatlz_ht3_entries(ht3_bits), bulatlz_ht3_entry{0u, 0u});
        const uint32_t min_l = 3u + (trial % 3u);
        const uint32_t n     = (trial == 39u) ? 4105u : (1u + (rng.u32() % 512u));
        const uint32_t max_d = dist_pool[rng.range(sizeof(dist_pool) / sizeof(dist_pool[0]))];
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, min_l, 256u);
        for (uint32_t b = 0u; b < 256u; ++b) { prices.lit_prices[b] = (rng.u32() % 2800u) << 5; }
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) { prices.ll_prices[k] = (rng.u32() % 3500u) << 5; }
        bulatlz_rebuild_zstd_diff_ll(&prices);
        for (uint32_t c = 2u; c < 32u; ++c) { prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + (rng.u32() % 8000u)); }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];
        for (uint32_t l = min_l; l <= 34u; ++l) {
            const uint32_t k = l - 3u;
            prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = ((50u + (rng.u32() % 2800u)) << 5) | k;
        }
        std::vector<uint8_t> src(n + 16u);
        for (uint8_t& b : src) { b = static_cast<uint8_t>('a' + (rng.u32() % (3u + (trial % 6u)))); }
        MatchArrays ma;
        for (uint32_t p = 1u; p < n; ++p) {
            if ((rng.u32() & 3u) != 0u) { continue; }
            const bool allow_long = (p + 35u <= n);
            for (uint32_t m = 0u, cnt = 1u + (rng.u32() % 10u); m < cnt; ++m) {
                const uint32_t len = allow_long ? (1u + (rng.u32() % 96u)) : (1u + (rng.u32() % BULATLZ_OPT_ZSTD_MAX_LEN));
                ma.push(p, p - (1u + (rng.u32() % p)), len);
            }
        }
        const size_t nv = ma.cur.size(); ma.append_sentinels();
        char lbl[48]; std::snprintf(lbl, sizeof(lbl), "s3_fuzz_t%u_b%u_n=%u", trial, ht3_bits, n);
        check_s3_case(lbl, src.data(), 0u, n, ma, nv, prices, max_d, empty_ht3, min_l, true, nv == 0u, ht3_bits, n);
        if ((trial & 3u) == 0u && n >= 4u) {
            assert(nv <= kMaxBatchMatches);
            StridedMatchBuf smb; smb.pack(ma, 0u, nv);
            const KernelEntry& ke = kS3Kernels[trial % 4u];
            std::vector<uint8_t>  fl0(n, 0x2Au), fl1(n, 0x2Au);
            std::vector<uint32_t> sd0(n, 0xDEADBEEFu), sd1(n, 0xDEADBEEFu);
            std::vector<uint16_t> fm0(n, 0xDEADu), fm1(n, 0xDEADu);
            std::vector<bulatlz_ht3_entry> ht0 = empty_ht3, ht1 = empty_ht3;
            std::vector<bulatlz_opt_zstd_long_match> lm0(n / 35u + 4u), lm1(n / 35u + 4u);
            bulatlz_opt_parser_zstd_ctx c0 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, n, max_d, fl0.data(), ht0.data(), sd0.data(), ht3_bits, fm0.data(), lm0.data(), n);
            const uint64_t r0 = call_kernel_checked(ke.fn, &c0);
            bulatlz_opt_parser_zstd_ctx c1 = make_s3_ctx(src.data(), smb.ptr(), prices, 0u, 0u, max_d, nullptr, ht1.data(), nullptr, ht3_bits, nullptr, lm1.data(), n);
            uint64_t r1 = 0u;
            for (uint32_t pos = 0u; pos < n;) {
                const uint32_t nxt = std::min<uint32_t>(pos + 1u + (rng.u32() % 23u), n);
                const uint32_t prev_lm = c1.long_match_count;
                c1.pos_start = pos; c1.pos_end = nxt; c1.best_flags = fl1.data() + pos; c1.short_dist = sd1.data() + pos; c1.first_match = fm1.data() + pos;
                r1 = call_kernel_checked(ke.fn, &c1);
                if (c1.pos_cur < n && c1.long_match_count > prev_lm
                    && lm1[c1.long_match_count - 1u].end_rel == c1.pos_cur) {
                    warmup_ht3_tail(ht1.data(), c1.ht3_shift, src.data(),
                                    c1.pos_cur - lm1[c1.long_match_count - 1u].len, c1.pos_cur);
                }
                pos = c1.pos_cur;
            }
            assert(r0 == r1 && c0.pos_cur == n && c1.pos_cur == n && c0.long_match_count == c1.long_match_count);
            assert(c0.long_match_count == 0u || std::memcmp(lm0.data(), lm1.data(), c0.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
            assert(fl0 == fl1 && fm0 == fm1 && sd0 == sd1 && ht3_equal(ht0, ht1));
            ++g_pass;
        }
    }
}

// Shared synthetic text-like payload & Pass 1 (N=5, W=8) + Pass 2 (M=32) helper
static std::vector<uint8_t> make_text_payload(uint32_t n, uint32_t overrun, uint64_t seed) {
    std::vector<uint8_t> buf(static_cast<size_t>(n) + overrun);
    XorShift64 rng(seed);
    static constexpr const char* kShort[] = {
        "the", "and", "for", "int", "var", "key", "val", "end", "str", "len",
        "pos", "buf", "with", "that", "from", "have", "this", "they", "will", "code"
    };
    static constexpr const char* kLong[] = {"optimal parser zstd ", "branchless avx2 kernel ", "adaptive fse block "};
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

static size_t run_p1_p2_l5(const uint8_t* src, uint32_t src_end, uint32_t& cur, uint32_t batch_end, uint32_t dict,
                           uint32_t hb, uint8_t* table, uint32_t* hbuf, uint32_t* cand, const uint8_t* lut, uint32_t* out) noexcept {
    bulatlz_pass1_ctx c1{};
    c1.src = src; c1.table = table; c1.hbuf = hbuf; c1.cand = cand; c1.lut = lut;
    c1.cur = cur; c1.end = batch_end; c1.cap = BULATLZ_BATCH_CAND_CAP; c1.shift = 64u - hb - 3u; c1.dictsize = dict;
    const size_t nc = bulatlz_asm_opt_mf_pass1_l5_w8_avx2(&c1);
    cur = c1.cur;
    if (nc == 0u) { return 0u; }
    std::memset(cand + nc, 0, BULATLZ_PREFETCH_CANDIDATES * sizeof(uint32_t));
    bulatlz_pass2_ctx c2{};
    c2.src = src; c2.cand = cand; c2.out = out;
    c2.ncand = static_cast<uint32_t>(nc); c2.end = src_end; c2.max_match_len = 256u; c2.min_match_len = 5u;
    return bulatlz_asm_opt_mf_pass2_m32_avx2(&c2);
}

// Test 8: Full E2E Pass 1 (N=5) + Pass 2 + s3_k2..k5 + traceback + adaptive Pass 4 + libzstd
static void test_e2e_pass1_pass2_s3_roundtrip() {
    constexpr uint32_t kSize = 64u * 1024u, kBlk = 16u * 1024u, kDict = 32768u, kHb = 11u;
    const std::vector<uint8_t> buf = make_text_payload(kSize, 384u, 0x3141592653589793ULL);
    AlignedBuf lut(4096u), cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u), matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    AlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PREFETCH_POSITIONS + 64u) * sizeof(uint32_t));
    bulatlz_build_pass1_lut(lut.u8());
    cand.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = std::numeric_limits<uint32_t>::max();

    struct E2E { uint64_t cost = 0u, short_3_4 = 0u; std::vector<uint8_t> frame; };
    auto run_pipe = [&](bulatlz_opt_parser_zstd_kernel_fn fn, bool use_s3,
                        uint32_t ht3_bits = BULATLZ_ZSTD_HT3_DEFAULT_BITS) -> E2E {
        AlignedBuf table((size_t{1} << kHb) * 64u);
        bulatlz_opt_parser_zstd_prices prices{}; bulatlz_zstd_adaptive_price_state adapt{};
        const uint32_t pmin = use_s3 ? BULATLZ_OPT_ZSTD_MIN_LEN : 5u;
        bulatlz_zstd_adaptive_price_init(&adapt, &prices, pmin, 256u);
        std::vector<uint8_t> dst(bzs_compress_bound(kSize, kBlk)), flags_raw(BULATLZ_BEST_DP_GUARD_PREFIX + kBlk + 1u, 0u);
        uint8_t* const flags = flags_raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX;
        bzs_state* const enc = bzs_state_create();
        assert(enc && bzs_begin_frame(enc, bulatlz_zstd_window_log(kDict, kBlk, kSize), kSize, BZS_DEFAULT_STRATEGY, false) == 0);
        size_t dst_pos = 0u;
        uint32_t *oc = matches.u32(), *om = oc + BULATLZ_OUT_STRIDE_U32, *ol = oc + 2u * BULATLZ_OUT_STRIDE_U32;
        std::vector<bulatlz_ht3_entry> ht3(use_s3 ? bulatlz_ht3_entries(ht3_bits) : 1u, bulatlz_ht3_entry{0u, 0u});
        std::vector<uint32_t> sd(kBlk, 0u);
        std::vector<uint16_t> fm(kBlk, 0u);
        std::vector<bulatlz_opt_zstd_long_match> lm(kBlk / 35u + 4u);
        bulatlz_opt_parser_zstd_ctx c3{};
        c3.src = buf.data(); c3.matches = matches.u32();
        c3.prices = &prices; c3.short_max_dist = kDict - 1u; c3.ht3 = use_s3 ? ht3.data() : nullptr;
        c3.ht3_shift = use_s3 ? bulatlz_ht3_shift(ht3_bits) : 0u;
        c3.long_matches = lm.data();
        bulatlz_reset_opt_parser_zstd_block(&c3);

        MatchBuf blk_m; SeqBuf seqs; E2E res{};
        uint64_t lits = 0u, mats = 0u;
        uint32_t bstart = 0u, parsed = 0u, bend = kBlk;
        auto finish_blk = [&](uint64_t bcost) {
            res.cost += bcost;
            const uint32_t blen = bend - bstart; const bool is_final = (bend == kSize);
            const bool ended_on_long = (c3.long_match_count > 0u && lm[c3.long_match_count - 1u].end_rel == blen);
            if (!ended_on_long) { flags[blen] = static_cast<uint8_t>(c3.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK); }
            const bool end_lit = (!ended_on_long) && (((c3.dp_L - prices.ll_prices[c3.litlen]) >> 5) < (c3.dp_M_cur >> 5));
            uint32_t last_lits = 0u;
            uint64_t blk_lits = 0u, blk_mats = 0u;
            assert(bulatlz_traceback_opt_parser_zstd_block_ex(
                flags, bstart, blen, end_lit, blk_m.buf.cur, blk_m.buf.pos, blk_m.buf.len, blk_m.buf.size,
                use_s3 ? sd.data() : nullptr, &prices, lm.data(), c3.long_match_count,
                &seqs.buf, &last_lits, &blk_lits, &blk_mats));
            assert(bulatlz_match_buf_write_sentinel(&blk_m.buf));
            verify_asm_traceback_parity("s3_e2e", flags, fm.data(), bstart, blen, end_lit,
                                        blk_m.buf.cur, blk_m.buf.pos, blk_m.buf.len, use_s3 ? sd.data() : nullptr,
                                        prices, seqs.buf, last_lits, blk_lits, blk_mats,
                                        lm.data(), c3.long_match_count);
            lits += blk_lits; mats += blk_mats;
            assert(score_zstd_sequences(buf.data() + bstart, blen, seqs.buf.data, seqs.buf.size, last_lits, prices) == bcost);
            uint32_t vp = bstart;
            for (size_t i = 0u; i < seqs.buf.size; ++i) {
                const bzs_sequence& s = seqs.buf.data[i]; vp += s.lit_len;
                assert(s.offset >= 1u && s.offset <= kDict && s.offset <= vp && s.match_len >= pmin && s.match_len <= 256u);
                assert(std::memcmp(buf.data() + vp, buf.data() + vp - s.offset, s.match_len) == 0);
                if (s.match_len <= 4u) { ++res.short_3_4; }
                vp += s.match_len;
            }
            assert(vp + last_lits == bend);
            const size_t wr = bzs_encode_block(enc, dst.data() + dst_pos, dst.size() - dst_pos, buf.data() + bstart, blen,
                seqs.buf.data, seqs.buf.size, last_lits, static_cast<uint32_t>(BZS_MIN_MATCH_LEN), is_final, /*validate=*/true);
            assert(wr > 0u && !bzs_has_error(enc));
            dst_pos += wr;
            if (!is_final) {
                bulatlz_zstd_adaptive_price_update_from_block(&adapt, &prices, buf.data() + bstart, seqs.buf.data, seqs.buf.size, last_lits);
            }
            blk_m.clear();
            c3.long_match_count = 0u;
            if (parsed < kSize) { bulatlz_reset_opt_parser_zstd_block(&c3); bstart = parsed; bend = std::min<uint32_t>(parsed + kBlk, kSize); }
        };
        for (uint32_t cur = 1u, limit = kSize - 32u; cur < limit;) {
            const uint32_t be = std::min<uint32_t>(std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit), bend);
            const uint32_t mbase = static_cast<uint32_t>(blk_m.buf.size);
            const size_t nout = run_p1_p2_l5(buf.data(), kSize, cur, be, kDict, kHb, table.u8(), hbuf.u32(), cand.u32(), lut.u8(), matches.u32());
            if (bend < kSize && nout > 0u && cur + BULATLZ_OPT_ZSTD_MAX_LEN > bend) {
                const uint32_t tail_s = bend - BULATLZ_OPT_ZSTD_MAX_LEN;
                for (size_t i = nout; i > 0u && oc[i - 1u] >= tail_s; --i) {
                    const uint32_t av = bend - oc[i - 1u];
                    if (ol[i - 1u] > av) { ol[i - 1u] = av; }
                }
            }
            if (nout > 0u) { blk_m.append(oc, om, ol, nout); }
            bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
            const uint32_t prev_lm = c3.long_match_count;
            c3.matches = matches_virt_ptr(matches.u32(), mbase);
            c3.pos_start = parsed; c3.pos_end = cur; c3.match_idx = mbase;
            c3.best_flags = flags + (parsed - bstart); c3.first_match = fm.data() + (parsed - bstart);
            c3.short_dist = use_s3 ? (sd.data() + (parsed - bstart)) : nullptr;
            c3.stretch_start = bstart; c3.block_end = bend;
            const uint64_t bc = fn(&c3); parsed = c3.pos_cur;
            if (use_s3 && c3.long_match_count > prev_lm && lm[c3.long_match_count - 1u].end_rel == parsed - bstart) {
                warmup_ht3_tail(ht3.data(), c3.ht3_shift, buf.data(), parsed - lm[c3.long_match_count - 1u].len, parsed);
            }
            if (parsed > cur) {
                const uint32_t ins_end = std::min<uint32_t>(parsed, limit);
                if (cur < ins_end) {
                    bulatlz_pass1_ctx ci{};
                    ci.src = buf.data(); ci.table = table.u8(); ci.cur = cur; ci.end = ins_end; ci.shift = 64u - kHb - 3u;
                    (void)bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(&ci);
                    cur = ins_end;
                }
            }
            if (parsed == bend) { finish_blk(bc); }
        }
        if (parsed < kSize) {
            bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
            while (parsed < kSize) {
                const uint32_t mbase = static_cast<uint32_t>(blk_m.buf.size);
                c3.matches = matches_virt_ptr(matches.u32(), mbase);
                c3.pos_start = parsed; c3.pos_end = bend; c3.match_idx = mbase;
                c3.best_flags = flags + (parsed - bstart); c3.first_match = fm.data() + (parsed - bstart);
                c3.short_dist = use_s3 ? (sd.data() + (parsed - bstart)) : nullptr;
                c3.stretch_start = bstart; c3.block_end = bend;
                const uint64_t bc = fn(&c3); parsed = c3.pos_cur; finish_blk(bc);
            }
        }
        bzs_state_destroy(enc); dst.resize(dst_pos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        std::vector<uint8_t> dec(kSize);
        const size_t dsz = ZSTD_decompress(dec.data(), dec.size(), dst.data(), dst.size());
        assert(!ZSTD_isError(dsz) && dsz == kSize && std::memcmp(dec.data(), buf.data(), kSize) == 0);
#endif
        res.frame = std::move(dst);
        return res;
    };

    const E2E pure_k2  = run_pipe(&bulatlz_asm_opt_parser_zstd_k2_avx2, false);
    const E2E pure_k3  = run_pipe(&bulatlz_asm_opt_parser_zstd_k3_avx2, false);
    const E2E s3_k2    = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, true);
    const E2E s3_k3    = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k3_avx2, true);
    const E2E s3_k4    = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k4_avx2, true);
    const E2E s3_k5    = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k5_avx2, true);
    const E2E s3_b1    = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, true, 1u);
    const E2E s3_b16   = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k3_avx2, true, 16u);
    const E2E s3_b16k2 = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k2_avx2, true, 16u);
    const E2E s3_b16k4 = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k4_avx2, true, 16u);
    const E2E s3_b16k5 = run_pipe(&bulatlz_asm_opt_parser_zstd_s3_k5_avx2, true, 16u);
    assert(pure_k2.cost == pure_k3.cost && pure_k2.frame == pure_k3.frame);
    assert(pure_k3.short_3_4 == 0u && s3_k2.short_3_4 > 0u);
    assert(s3_k2.cost < pure_k3.cost && s3_k2.frame.size() < pure_k3.frame.size());
    assert(s3_k3.cost == s3_k2.cost && s3_k3.frame == s3_k2.frame);
    assert(s3_k4.cost == s3_k2.cost && s3_k4.frame == s3_k2.frame);
    assert(s3_k5.cost == s3_k2.cost && s3_k5.frame == s3_k2.frame);
    assert(s3_b1.frame != s3_b16.frame && s3_b16k2.frame == s3_b16.frame
           && s3_b16k4.frame == s3_b16.frame && s3_b16k5.frame == s3_b16.frame);
    g_pass += 11;
}

// A/B microbenchmark (`--bench [file]`): pure k2..k5 vs inline s3_k2..k5
static void run_bench(const char* file_path) {
    constexpr uint32_t kDefN = 1024u * 1024u, kMaxN = 8u * 1024u * 1024u, kOv = 512u, kDict = 1u << 20, kHb = 15u;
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
        const size_t nm = run_p1_p2_l5(buf.data(), N, cur, std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, lim),
                                       kDict, kHb, table.u8(), hbuf.u32(), cand.u32(), lut.u8(), out.u32());
        for (size_t i = 0u; i < nm; ++i) {
            ma.push(out.u32()[i], out.u32()[BULATLZ_OUT_STRIDE_U32 + i], out.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i]);
        }
    }
    const size_t nmatches = ma.cur.size();
    const std::vector<StridedBatch> batches = build_strided_batches(0u, N, ma, nmatches);
    bulatlz_opt_parser_zstd_prices pp{}, ps3{};
    bulatlz_init_zstd_default_prices(&pp, 5u, 256u); bulatlz_init_zstd_default_prices(&ps3, 3u, 256u);
    std::vector<uint8_t> flags(N + 1u); std::vector<uint32_t> sd(N + 1u); std::vector<uint16_t> fm(N + 1u);
    std::vector<bulatlz_opt_zstd_long_match> lm(N / 35u + 4u);
    std::vector<bulatlz_ht3_entry> ht3(bulatlz_ht3_entries(BULATLZ_ZSTD_HT3_DEFAULT_BITS), bulatlz_ht3_entry{0u, 0u});
    const uint32_t iters = (N <= kDefN) ? 16u : 4u;
    std::printf("A/B Zstd Pass 3 microbench (%u B, %zu Pass2 N=5 matches, %zu batches, %u iters):\n",
                N, nmatches, batches.size(), iters);
    auto bench_one = [&](const KernelEntry& ke, bool s3) -> uint64_t {
        uint64_t last = 0u;
        auto once = [&]() {
            if (s3) { std::memset(ht3.data(), 0, ht3.size() * sizeof(bulatlz_ht3_entry)); }
            bulatlz_opt_parser_zstd_ctx ctx = make_s3_ctx(
                buf.data(), nullptr, s3 ? ps3 : pp, 0u, 0u, kDict - 1u, nullptr, s3 ? ht3.data() : nullptr, nullptr,
                BULATLZ_ZSTD_HT3_DEFAULT_BITS, nullptr, lm.data(), N);
            uint32_t cur_pos = 0u;
            for (const StridedBatch& b : batches) {
                if (cur_pos >= b.pos_end) { continue; }
                const uint32_t p0 = (cur_pos > b.pos_start) ? cur_pos : b.pos_start;
                uint32_t mi = 0u;
                while (mi < b.nmatches && b.buf.ptr()[mi] < p0) { ++mi; }
                ctx.matches     = b.buf.ptr();
                ctx.pos_start   = p0;
                ctx.pos_end     = b.pos_end;
                ctx.match_idx   = mi;
                ctx.best_flags  = flags.data() + p0;
                ctx.first_match = fm.data() + p0;
                ctx.short_dist  = s3 ? (sd.data() + p0) : nullptr;
                last            = ke.fn(&ctx);
                cur_pos         = ctx.pos_cur;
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
    std::printf("  Pass 3 cost delta (s3 vs pure N=5): %+.2f%% (%.1f -> %.1f KiB est)\n",
                delta, static_cast<double>(cp) / (256.0 * 8.0 * 1024.0), static_cast<double>(cs) / (256.0 * 8.0 * 1024.0));
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false; const char* bench_file = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { do_bench = true; }
        else if (std::strcmp(argv[i], "--verify") != 0) { bench_file = argv[i]; }
    }
    if (bulatlz_detect_isa_impl() < BULATLZ_ISA_X86_64_V3) {
        std::printf("test-opt-parser-zstd-s3-asm: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }
    if (do_bench) { run_bench(bench_file); return 0; }
    test_empty_and_sizes();
    test_short_match_lengths_and_hash3();
    test_short_max_dist_boundaries();
    test_pass2_competition_and_slow();
    test_streaming_and_virtual_base();
    test_guard_pages();
    test_random_fuzz();
    test_e2e_pass1_pass2_s3_roundtrip();
    std::printf("test-opt-parser-zstd-s3-asm: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
