// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 Zstd 2-state Optimal Parser (Pass 3 & Pass 4) NASM kernel verification (--verify) and benchmark (--bench).
// Layout: bit-exact C++17 mirror + 64-bit math 2-state DP reference, followed by:
//   - test_default_prices_and_of_codes            : Zstd default LL/ML/OF price tables & offset codes
//   - test_sizes_and_parity                       : DP sizes and scalar/ASM bit-exact parity
//   - test_match_counts_per_position              : K=3/4/5 match count edge cases per position
//   - test_match_lengths                          : min..258 length boundaries, long RLE & end-of-buffer truncation
//   - test_all_offset_codes                       : full Zstd offset code table coverage
//   - test_negative_diff_ll_and_clamping          : negative diff_ll clamping invariants
//   - test_renormalization_and_streaming          : 16-bit cost renormalization & multi-chunk streaming
//   - test_two_state_strictly_beats_one_state     : proves 2-state DP beats 1-state on literal-run transitions
//   - test_end_to_end_pass1_pass2_traceback_roundtrip: Pass 1..3 + traceback parity
//   - test_random_fuzz                            : randomized differential fuzzing against 64-bit DP
//   - test_adaptive_prices_and_pass4_roundtrip    : Pass 4 adaptive FSE/HUF prices & libzstd round-trip
//   - test_fixed_point_log2                       : Q8 fixed-point log2 accuracy (<= 1/256 bit) & monotonicity
//   - run_bench()                                 : manual kernel profiler (--bench)

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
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
#include "lib/zstd/zstd_pipeline.h"
#include "research/engine/encoder.hpp"
#include "research/engine/opt-parser.hpp"
#include "research/engine/zstd_block_encoder.hpp"

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
#include <zstd.h>
#endif

namespace {

struct TestZstdSeqBuf {
    bulatlz_zstd_seq_buf buf{};
    TestZstdSeqBuf() { bulatlz_zstd_seq_buf_init(&buf); }
    ~TestZstdSeqBuf() { bulatlz_zstd_seq_buf_destroy(&buf); }
    TestZstdSeqBuf(const TestZstdSeqBuf&) = delete;
    TestZstdSeqBuf& operator=(const TestZstdSeqBuf&) = delete;
};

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

struct TestZstdLongBuf {
    std::vector<uint32_t> data;
    void init(bulatlz_opt_parser_zstd_ctx& ctx, uint32_t base, uint32_t pos_end) {
        const size_t need = static_cast<size_t>(pos_end - base) + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN;
        if (data.size() < need) {
            data.assign(need, BULATLZ_OPT_PARSER_INF32);
        }
        ctx.long_dp   = data.data();
        ctx.long_base = base;
        ctx.long_cap  = static_cast<uint32_t>(data.size());
        bulatlz_reset_opt_parser_zstd_block(&ctx);
    }
    void rebind(bulatlz_opt_parser_zstd_ctx& ctx, uint32_t base) {
        ctx.long_dp   = data.data();
        ctx.long_base = base;
        ctx.long_cap  = static_cast<uint32_t>(data.size());
    }
};

struct KernelEntry {
    const char*           name;
    uint32_t              K;
    bulatlz_opt_parser_zstd_kernel_fn fn;
};

static constexpr KernelEntry kKernels[] = {
    {"k3", 3u, &bulatlz_asm_opt_parser_zstd_k3_avx2},
    {"k4", 4u, &bulatlz_asm_opt_parser_zstd_k4_avx2},
    {"k5", 5u, &bulatlz_asm_opt_parser_zstd_k5_avx2},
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

// =============================================================================
// 1. Bit-exact C++17 reference mirroring `opt-parser-zstd.asm`
// =============================================================================
static void renorm_zstd_ref(bulatlz_opt_parser_zstd_ctx& ctx, uint32_t next_pos) noexcept {
    uint32_t min_true = BULATLZ_OPT_PARSER_INF32;
    for (uint32_t i = 0; i < 32u; ++i) {
        min_true = std::min(min_true, ctx.dp[i]);
    }
    min_true = std::min(min_true, ctx.dp_M_cur);
    min_true = std::min(min_true, ctx.dp_M_p1);
    const uint32_t true_L = ctx.dp_L - ctx.prices->ll_prices[ctx.litlen];
    min_true = std::min(min_true, true_L);
    const uint64_t lo = static_cast<uint64_t>(next_pos) + BULATLZ_OPT_ZSTD_MAX_LEN - ctx.long_base;
    for (uint64_t i = lo; i < lo + BULATLZ_OPT_ZSTD_LONG_COUNT; ++i) {
        if (ctx.long_dp[i] != BULATLZ_OPT_PARSER_INF32) {
            min_true = std::min(min_true, ctx.long_dp[i]);
        }
    }

    const uint32_t min_aligned = min_true & ~255u;
    ctx.cost_base += static_cast<uint64_t>(min_aligned >> BULATLZ_OPT_ZSTD_LEN_BITS);
    ctx.dp_M_cur  -= min_aligned;
    ctx.dp_M_p1   -= min_aligned;
    ctx.dp_L      -= min_aligned;
    for (uint32_t i = 0; i < 32u; ++i) {
        if (ctx.dp[i] != BULATLZ_OPT_PARSER_INF32) {
            ctx.dp[i] -= min_aligned;
        }
    }
    for (uint64_t i = lo; i < lo + BULATLZ_OPT_ZSTD_LONG_COUNT; ++i) {
        if (ctx.long_dp[i] != BULATLZ_OPT_PARSER_INF32) {
            ctx.long_dp[i] -= min_aligned;
        }
    }
}

static bool zstd_long_live_equal(const bulatlz_opt_parser_zstd_ctx& a,
                                 const std::vector<uint32_t>& ab,
                                 const bulatlz_opt_parser_zstd_ctx& b,
                                 const std::vector<uint32_t>& bb,
                                 uint32_t next_pos) noexcept {
    if (a.long_base != b.long_base) {
        return false;
    }
    const uint64_t lo = static_cast<uint64_t>(next_pos) + BULATLZ_OPT_ZSTD_MAX_LEN - a.long_base;
    const uint64_t hi = lo + BULATLZ_OPT_ZSTD_LONG_COUNT;
    if ((lo > ab.size()) || (hi > ab.size()) || (hi > bb.size())) {
        return false;
    }
    return std::memcmp(ab.data() + lo, bb.data() + lo,
                       BULATLZ_OPT_ZSTD_LONG_COUNT * sizeof(uint32_t)) == 0;
}

static uint64_t zstd_ctx_end_cost(const bulatlz_opt_parser_zstd_ctx& ctx) noexcept {
    const uint32_t cost_M = ctx.dp_M_cur >> BULATLZ_OPT_ZSTD_LEN_BITS;
    const uint32_t cost_L = (ctx.dp_L - ctx.prices->ll_prices[ctx.litlen]) >> BULATLZ_OPT_ZSTD_LEN_BITS;
    return ctx.cost_base + static_cast<uint64_t>(std::min(cost_M, cost_L));
}

static uint64_t opt_parser_zstd_ref_exact(bulatlz_opt_parser_zstd_ctx* ctx) noexcept {
    assert(ctx != nullptr && ctx->prices != nullptr);
    if (ctx->pos_start >= ctx->pos_end) {
        return zstd_ctx_end_cost(*ctx);
    }

    uint32_t lin_dp[32];
    for (uint32_t o = 0; o < 32u; ++o) {
        lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
    }

    uint32_t lin_ml_packed[32];
    for (uint32_t k = 0; k < 32u; ++k) {
        lin_ml_packed[k] = ctx->prices->ml_packed[bulatlz_opt_parser_dp_slot(k)];
    }

    uint32_t idx       = ctx->match_idx;
    uint32_t pos       = ctx->pos_start;
    const uint32_t end = ctx->pos_end;
    uint32_t dp_M_cur  = ctx->dp_M_cur;
    uint32_t dp_M_p1   = ctx->dp_M_p1;
    uint32_t dp_L      = ctx->dp_L;
    uint32_t litlen    = ctx->litlen;

    while (pos < end) {
        const uint32_t chunk_end = (end - pos > BULATLZ_OPT_ZSTD_RENORM_CHUNK)
                                       ? (pos + BULATLZ_OPT_ZSTD_RENORM_CHUNK)
                                       : end;
        for (; pos < chunk_end; ++pos) {
            const uint32_t dp_M_raw  = dp_M_cur;
            const uint32_t dp_M_cost = dp_M_raw & ~255u;
            const uint32_t dp_M_p2   = lin_dp[0];

            // Match base cost and match_from_lit (bit 8)
            const uint32_t base_M         = dp_M_cost + ctx->prices->ll_prices[0];
            const bool     match_from_lit = (dp_L < base_M);
            const uint32_t v_base         = match_from_lit ? dp_L : base_M;

            uint16_t d16[32];
            std::fill_n(d16, 32u, uint16_t{0xFFFFu});

            while (ctx->match_cur[idx] == pos) {
                const uint32_t dist  = ctx->match_cur[idx] - ctx->match_pos[idx];
                const uint32_t lz    = bulatlz_zstd_of_lz_index(dist);
                const uint16_t of16  = ctx->prices->of_prices_lz[lz];
                const uint32_t raw_l = ctx->match_len[idx];
                const uint32_t mlen  = std::min<uint32_t>(raw_l, BULATLZ_OPT_ZSTD_MAX_LEN);
                for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= mlen; ++len) {
                    const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
                    d16[k] = std::min(d16[k], of16);
                }
                if (raw_l > BULATLZ_OPT_ZSTD_MAX_LEN) {
                    const uint32_t lmax = std::min<uint32_t>(raw_l, BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
                    for (uint32_t len = BULATLZ_OPT_ZSTD_LONG_MIN_LEN; len <= lmax; ++len) {
                        const uint32_t cand = v_base + (static_cast<uint32_t>(of16) << BULATLZ_OPT_ZSTD_LEN_BITS)
                                            + ctx->prices->ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN];
                        const uint64_t ri = static_cast<uint64_t>(pos) + len - ctx->long_base;
                        if (cand < ctx->long_dp[ri]) {
                            ctx->long_dp[ri] = cand;
                        }
                    }
                }
                ++idx;
            }

            // Pending linear long-buffer entry for target pos + 34 enters the window tail
            const uint32_t injected =
                ctx->long_dp[static_cast<uint64_t>(pos) + BULATLZ_OPT_ZSTD_MAX_LEN - ctx->long_base];

            // Scalar 2-state literal update and from_M (bit 9)
            const uint32_t cand_new = dp_M_cost + ctx->prices->ll_prices[1];
            const uint32_t cand_ext = dp_L + static_cast<uint32_t>(ctx->prices->diff_ll[litlen]);
            const uint32_t next_ll  = (litlen + 1u <= BULATLZ_OPT_ZSTD_MAX_LL) ? (litlen + 1u) : litlen;
            const bool     from_M   = (cand_new < cand_ext);
            const uint32_t new_dp_L = (from_M ? cand_new : cand_ext)
                                    + ctx->prices->lit_prices[ctx->src[pos]];
            const uint32_t new_ll   = from_M ? 1u : next_ll;

            if (ctx->best_flags != nullptr) {
                ctx->best_flags[pos - ctx->pos_start] = static_cast<uint16_t>(
                    (dp_M_raw & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK)
                    | (match_from_lit ? BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L : 0u)
                    | (from_M ? BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M : 0u));
            }

            uint32_t next_dp[32];
            for (uint32_t k = 0; k < 32u; ++k) {
                const uint32_t old_val  = (k + 1u < 32u) ? lin_dp[k + 1u] : injected;
                const int32_t  signed_d = static_cast<int16_t>(d16[k]);
                const uint32_t of32     = (static_cast<uint32_t>(signed_d * 256)) & 0x1FFFFFFFu;
                const uint32_t c        = of32 + lin_ml_packed[k];
                next_dp[k]              = std::min(old_val, v_base + c);
            }

            dp_M_cur = dp_M_p1;
            dp_M_p1  = dp_M_p2;
            dp_L     = new_dp_L;
            litlen   = new_ll;
            std::memcpy(lin_dp, next_dp, sizeof(lin_dp));
        }

        ctx->dp_M_cur = dp_M_cur;
        ctx->dp_M_p1  = dp_M_p1;
        ctx->dp_L     = dp_L;
        ctx->litlen   = litlen;
        for (uint32_t o = 0; o < 32u; ++o) {
            ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o];
        }
        renorm_zstd_ref(*ctx, pos);
        dp_M_cur = ctx->dp_M_cur;
        dp_M_p1  = ctx->dp_M_p1;
        dp_L     = ctx->dp_L;
        litlen   = ctx->litlen;
        for (uint32_t o = 0; o < 32u; ++o) {
            lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
        }
    }

    ctx->match_idx = idx;
    return zstd_ctx_end_cost(*ctx);
}

// =============================================================================
// 2. Independent 64-bit mathematical 2-state DP reference
// =============================================================================
static uint64_t opt_parser_zstd_ref_u64(const uint8_t* src,
                                        uint32_t start,
                                        uint32_t end,
                                        const MatchArrays& ma,
                                        const bulatlz_opt_parser_zstd_prices& prices,
                                        uint32_t min_match_len,
                                        uint32_t max_match_len = BULATLZ_OPT_ZSTD_MAX_MATCH_LEN) {
    if (start >= end) {
        return 0u;
    }
    constexpr uint64_t INF64 = std::numeric_limits<uint64_t>::max() / 4u;
    const uint32_t n         = end - start;
    std::vector<uint64_t> dp_M(static_cast<size_t>(n) + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN + 1u, INF64);
    std::vector<uint64_t> dp_L(static_cast<size_t>(n) + 1u, INF64);
    std::vector<uint32_t> litlen(static_cast<size_t>(n) + 1u, 0u);
    dp_M[0] = 0u;

    uint32_t ml_price[BULATLZ_OPT_ZSTD_MAX_MATCH_LEN + 1]{};
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
        ml_price[len] = ((len <= BULATLZ_OPT_ZSTD_MAX_LEN)
                             ? prices.ml_packed[bulatlz_opt_parser_dp_slot(len - BULATLZ_OPT_ZSTD_MIN_LEN)]
                             : prices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN])
                        >> BULATLZ_OPT_ZSTD_LEN_BITS;
    }
    const uint32_t eff_min = std::max(min_match_len, BULATLZ_OPT_ZSTD_MIN_LEN);
    const uint32_t eff_max = std::min(max_match_len, BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);

    size_t idx = 0;
    while (idx < ma.cur.size() && ma.cur[idx] < start) {
        ++idx;
    }

    for (uint32_t pos = start; pos < end; ++pos) {
        const uint32_t off    = pos - start;
        const uint64_t m_cost = dp_M[off];
        const uint64_t l_cost = dp_L[off];
        const uint32_t cur_ll = litlen[off];

        const uint64_t base_M = (m_cost < INF64) ? (m_cost + (prices.ll_prices[0] >> BULATLZ_OPT_ZSTD_LEN_BITS)) : INF64;
        const uint64_t v_base = std::min(base_M, l_cost);

        // Matches starting at pos (clamped to <= eff_max, lengths >= eff_min)
        while (idx < ma.cur.size() && ma.cur[idx] == pos) {
            const uint32_t dist  = ma.cur[idx] - ma.pos[idx];
            const uint32_t lz    = bulatlz_zstd_of_lz_index(dist);
            const uint64_t dcost = v_base + static_cast<uint64_t>(prices.of_prices_lz[lz]);
            const uint32_t mlen  = std::min<uint32_t>(ma.len[idx], eff_max);
            for (uint32_t l = eff_min; l <= mlen; ++l) {
                const uint64_t c = dcost + static_cast<uint64_t>(ml_price[l]);
                if (c < dp_M[off + l]) {
                    dp_M[off + l] = c;
                }
            }
            ++idx;
        }

        // Literal edge pos -> pos + 1
        const uint64_t cand_new = (m_cost < INF64) ? (m_cost + (prices.ll_prices[1] >> BULATLZ_OPT_ZSTD_LEN_BITS)) : INF64;
        uint64_t cand_ext       = INF64;
        if (l_cost < INF64) {
            const int64_t diff = static_cast<int64_t>(prices.diff_ll[cur_ll] >> BULATLZ_OPT_ZSTD_LEN_BITS);
            assert(static_cast<int64_t>(l_cost) + diff >= 0);
            cand_ext = static_cast<uint64_t>(static_cast<int64_t>(l_cost) + diff);
        }
        const bool from_M = (cand_new < cand_ext);
        dp_L[off + 1u]    = (from_M ? cand_new : cand_ext)
                          + static_cast<uint64_t>(prices.lit_prices[src[pos]] >> BULATLZ_OPT_ZSTD_LEN_BITS);
        litlen[off + 1u]  = from_M ? 1u : std::min<uint32_t>(cur_ll + 1u, BULATLZ_OPT_ZSTD_MAX_LL);
    }

    const uint64_t final_M = dp_M[n];
    const uint64_t final_L = dp_L[n] - static_cast<uint64_t>(prices.ll_prices[litlen[n]] >> BULATLZ_OPT_ZSTD_LEN_BITS);
    return std::min(final_M, final_L);
}

// Compute exact 2-state cost of reconstructed Zstd sequences + trailing literals
static uint64_t score_zstd_sequences(const uint8_t* src_block,
                                     uint32_t block_len,
                                     const bzs_sequence* seqs,
                                     size_t num_seqs,
                                     uint32_t last_lit_len,
                                     const bulatlz_opt_parser_zstd_prices& prices) noexcept {
    uint64_t cost = 0u;
    uint32_t pos  = 0u;
    for (size_t si = 0u; si < num_seqs; ++si) {
        const bzs_sequence& s = seqs[si];
        for (uint32_t i = 0u; i < s.lit_len; ++i) {
            cost += static_cast<uint64_t>(prices.lit_prices[src_block[pos++]] >> BULATLZ_OPT_ZSTD_LEN_BITS);
        }
        const uint32_t ll_clamped = std::min<uint32_t>(s.lit_len, BULATLZ_OPT_ZSTD_MAX_LL);
        cost += static_cast<uint64_t>(prices.ll_prices[ll_clamped] >> BULATLZ_OPT_ZSTD_LEN_BITS);
        assert(s.match_len >= BULATLZ_OPT_ZSTD_MIN_LEN && s.match_len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
        cost += static_cast<uint64_t>(
            ((s.match_len <= BULATLZ_OPT_ZSTD_MAX_LEN)
                 ? prices.ml_packed[bulatlz_opt_parser_dp_slot(s.match_len - BULATLZ_OPT_ZSTD_MIN_LEN)]
                 : prices.ml_long_packed[s.match_len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN])
            >> BULATLZ_OPT_ZSTD_LEN_BITS);
        cost += static_cast<uint64_t>(prices.of_prices_lz[bulatlz_zstd_of_lz_index(s.offset)]);
        pos += s.match_len;
    }
    for (uint32_t i = 0u; i < last_lit_len; ++i) {
        cost += static_cast<uint64_t>(prices.lit_prices[src_block[pos++]] >> BULATLZ_OPT_ZSTD_LEN_BITS);
    }
    assert(pos == block_len);
    return cost;
}

static int g_pass = 0;
static int g_fail = 0;

static void check_case(const char* label,
                       const uint8_t* src,
                       uint32_t start,
                       uint32_t end,
                       const MatchArrays& ma_with_sentinels,
                       size_t num_valid_matches,
                       const bulatlz_opt_parser_zstd_prices& prices,
                       uint32_t min_match_len,
                       bool check_u64 = true,
                       uint32_t max_match_len = BULATLZ_OPT_ZSTD_MAX_MATCH_LEN) {
    const uint32_t n = (end > start) ? (end - start) : 0u;
    std::vector<uint16_t> ref_fl(n + 1u, 0xA5A5u);

    bulatlz_opt_parser_zstd_ctx ref_ctx{};
    TestZstdLongBuf ref_long;
    ref_ctx.src        = src;
    ref_ctx.match_cur  = ma_with_sentinels.cur.data();
    ref_ctx.match_pos  = ma_with_sentinels.pos.data();
    ref_ctx.match_len  = ma_with_sentinels.len.data();
    ref_ctx.prices     = &prices;
    ref_ctx.pos_start  = start;
    ref_ctx.pos_end    = end;
    ref_ctx.match_idx  = 0u;
    ref_ctx.best_flags = (n > 0u) ? ref_fl.data() : nullptr;
    ref_long.init(ref_ctx, start, end);

    const uint64_t ref_cost = opt_parser_zstd_ref_exact(&ref_ctx);

    if (check_u64) {
        MatchArrays plain;
        plain.cur.assign(ma_with_sentinels.cur.begin(),
                         ma_with_sentinels.cur.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.pos.assign(ma_with_sentinels.pos.begin(),
                         ma_with_sentinels.pos.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.len.assign(ma_with_sentinels.len.begin(),
                         ma_with_sentinels.len.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        const uint64_t u64_cost =
            opt_parser_zstd_ref_u64(src, start, end, plain, prices, min_match_len, max_match_len);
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
        std::vector<uint16_t> asm_fl(n + 1u, 0x5A5Au);
        bulatlz_opt_parser_zstd_ctx asm_ctx{};
        TestZstdLongBuf asm_long;
        asm_ctx.src        = src;
        asm_ctx.match_cur  = ma_with_sentinels.cur.data();
        asm_ctx.match_pos  = ma_with_sentinels.pos.data();
        asm_ctx.match_len  = ma_with_sentinels.len.data();
        asm_ctx.prices     = &prices;
        asm_ctx.pos_start  = start;
        asm_ctx.pos_end    = end;
        asm_ctx.match_idx  = 0u;
        asm_ctx.best_flags = (n > 0u) ? asm_fl.data() : nullptr;
        asm_long.init(asm_ctx, start, end);

        const uint64_t asm_cost = ke.fn(&asm_ctx);

        const bool fl_ok = (n == 0u)
                        || (std::memcmp(asm_fl.data(), ref_fl.data(), static_cast<size_t>(n) * sizeof(uint16_t)) == 0);
        const bool ok    = (asm_cost == ref_cost)
                        && (asm_ctx.cost_base == ref_ctx.cost_base)
                        && (asm_ctx.match_idx == ref_ctx.match_idx)
                        && (asm_ctx.dp_M_cur == ref_ctx.dp_M_cur)
                        && (asm_ctx.dp_M_p1 == ref_ctx.dp_M_p1)
                        && (asm_ctx.dp_L == ref_ctx.dp_L)
                        && (asm_ctx.litlen == ref_ctx.litlen)
                        && (asm_ctx.long_base == ref_ctx.long_base)
                        && (asm_ctx.long_cap == ref_ctx.long_cap)
                        && (std::memcmp(asm_ctx.dp, ref_ctx.dp, sizeof(ref_ctx.dp)) == 0)
                        && (asm_long.data.size() == ref_long.data.size())
                        && (std::memcmp(asm_long.data.data(), ref_long.data.data(),
                                        ref_long.data.size() * sizeof(uint32_t)) == 0)
                        && fl_ok;

        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] %s (%s): cost=%llu(ref %llu) base=%llu(ref %llu) idx=%u(ref %u) "
                         "dpM=%08X/%08X(ref %08X/%08X) dpL=%08X(ref %08X) ll=%u(ref %u) fl=%d\n",
                         label, ke.name,
                         static_cast<unsigned long long>(asm_cost),
                         static_cast<unsigned long long>(ref_cost),
                         static_cast<unsigned long long>(asm_ctx.cost_base),
                         static_cast<unsigned long long>(ref_ctx.cost_base),
                         asm_ctx.match_idx, ref_ctx.match_idx,
                         asm_ctx.dp_M_cur, asm_ctx.dp_M_p1, ref_ctx.dp_M_cur, ref_ctx.dp_M_p1,
                         asm_ctx.dp_L, ref_ctx.dp_L,
                         asm_ctx.litlen, ref_ctx.litlen,
                         fl_ok ? 1 : 0);
            if (!fl_ok) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (asm_fl[i] != ref_fl[i]) {
                        std::fprintf(stderr, "       best_flags[%u]: asm=0x%04X ref=0x%04X\n",
                                     i, asm_fl[i], ref_fl[i]);
                        break;
                    }
                }
            }
            ++g_fail;
        } else {
            // Also verify traceback cost invariant when n > 0 and matches are valid offsets in [start..end)
            if (n > 0u && start == 0u && check_u64) {
                asm_fl[n] = static_cast<uint16_t>(asm_ctx.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                const uint32_t cost_M     = asm_ctx.dp_M_cur >> BULATLZ_OPT_ZSTD_LEN_BITS;
                const uint32_t cost_L     = (asm_ctx.dp_L - prices.ll_prices[asm_ctx.litlen]) >> BULATLZ_OPT_ZSTD_LEN_BITS;
                const bool     end_in_lit = (cost_L < cost_M);
                TestZstdSeqBuf seqs;
                uint32_t last_lits = 0u;
                uint64_t lits = 0u, mats = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block(
                    asm_fl.data(), 0u, n, end_in_lit,
                    ma_with_sentinels.cur.data(),
                    ma_with_sentinels.pos.data(),
                    ma_with_sentinels.len.data(),
                    num_valid_matches, &prices,
                    &seqs.buf, &last_lits, &lits, &mats);
                assert(tb_ok);
                (void)tb_ok;
                const uint64_t tb_cost = score_zstd_sequences(src, n, seqs.buf.data, seqs.buf.size, last_lits, prices);
                if (tb_cost != asm_cost) {
                    std::fprintf(stderr, "[FAIL] %s (%s): traceback cost=%llu != asm_cost=%llu\n",
                                 label, ke.name,
                                 static_cast<unsigned long long>(tb_cost),
                                 static_cast<unsigned long long>(asm_cost));
                    ++g_fail;
                    continue;
                }
            }
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 1: Default RFC 8878 price table & of_code bit-exact match vs ZstdPriceModel
// =============================================================================
static void test_default_prices_and_of_codes() {
    const uint32_t test_dists[] = {
        1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 13u, 28u, 29u, 60u, 61u,
        124u, 125u, 252u, 253u, 508u, 509u, 32764u, 32765u, 65532u, 65533u,
        (1u << 20) - 4u, (1u << 20) - 3u, (1u << 30) - 4u, (1u << 30) - 3u,
        0x7FFFFFFCu, 0x7FFFFFFDu, 0xFFFFFFFCu, 0xFFFFFFFDu, 0xFFFFFFFFu
    };
    for (uint32_t d : test_dists) {
        const uint32_t c1 = bulatlz_zstd_of_code(d);
        const uint32_t c2 = lz::engine::ZstdPriceModel::get_of_code(d);
        assert(c1 == c2);
        assert(c1 >= 2u && c1 < 32u);
        const uint32_t lz = bulatlz_zstd_of_lz_index(d);
        assert(lz >= 31u && lz <= 61u);
    }

    for (uint32_t min_l : {3u, 4u, 5u}) {
        for (uint32_t max_l : {32u, 34u, 256u, 131072u}) {
            lz::engine::ZstdPriceModel ref_model(min_l, max_l, 2.0);
            bulatlz_opt_parser_zstd_prices prices{};
            bulatlz_init_zstd_default_prices(&prices, min_l, max_l);

            for (uint32_t b = 0u; b < 256u; ++b) {
                assert((prices.lit_prices[b] >> 8) == ref_model.lit_price(static_cast<uint8_t>(b)));
                assert((prices.lit_prices[b] & 0xFFu) == 0u);
            }
            for (uint32_t ll = 0u; ll <= BULATLZ_OPT_ZSTD_MAX_LL; ++ll) {
                assert((prices.ll_prices[ll] >> 8) == ref_model.ll_price(ll));
                assert((prices.ll_prices[ll] & 0xFFu) == 0u);
            }
            for (uint32_t ll = 0u; ll < BULATLZ_OPT_ZSTD_MAX_LL; ++ll) {
                assert(prices.diff_ll[ll] ==
                       static_cast<int32_t>(prices.ll_prices[ll + 1u]) - static_cast<int32_t>(prices.ll_prices[ll]));
            }
            assert(prices.diff_ll[BULATLZ_OPT_ZSTD_MAX_LL] == 0);

            for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
                const uint32_t ml_k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
                const uint32_t packed = (len <= BULATLZ_OPT_ZSTD_MAX_LEN)
                                            ? prices.ml_packed[bulatlz_opt_parser_dp_slot(ml_k)]
                                            : prices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN];
                assert((packed & 0xFFu) == ml_k);
                if (len < min_l || len > max_l) {
                    assert(packed == (BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED | ml_k));
                } else {
                    assert((packed >> 8) == ref_model.len_price(len));
                }
            }
            for (uint32_t d : test_dists) {
                const uint32_t p = prices.of_prices_lz[bulatlz_zstd_of_lz_index(d)];
                assert(p == ref_model.dist_price(d));
            }
        }
    }
    ++g_pass;
}

// =============================================================================
// Test 2: Empty, short, odd/even position counts (0..65)
// =============================================================================
static void test_sizes_and_parity() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 4u, 256u);

    std::vector<uint8_t> src(128u);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
    }

    const uint32_t sizes[] = {
        0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u,
        31u, 32u, 33u, 34u, 35u, 63u, 64u, 65u
    };
    for (uint32_t n : sizes) {
        MatchArrays ma;
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "empty_matches_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, 0u, prices, 4u);
    }

    for (uint32_t n : sizes) {
        MatchArrays ma;
        for (uint32_t p = 1u; p < n; p += 3u) {
            ma.push(p, p - 1u, 4u + (p % 15u));
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "sparse_matches_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, 4u);
    }
}

// =============================================================================
// Test 3: Per-position match count sweep (0..32 matches on even, odd, and tail)
// =============================================================================
static void test_match_counts_per_position() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    std::vector<uint8_t> src(256u);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 19u + 7u) & 0xFFu);
    }

    const uint32_t counts[]   = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 32u};
    const uint32_t test_pos[] = {40u, 41u, 64u};

    for (uint32_t target_pos : test_pos) {
        const uint32_t n = (target_pos == 64u) ? 65u : 80u;
        for (uint32_t cnt : counts) {
            MatchArrays ma;
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + m;
                const uint32_t len  = 3u + m; // goes up to 34
                ma.push(target_pos, target_pos - dist, len);
            }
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

    // >K overflow at one position with multiple long matches: exercises .slow_*
    // together with repeated linear long-buffer relaxation at the same position.
    {
        const uint32_t n = 400u;
        std::vector<uint8_t> lsrc(n);
        for (uint32_t i = 0u; i < n; ++i) {
            lsrc[i] = static_cast<uint8_t>((i * 31u + 5u) & 0xFFu);
        }
        bulatlz_opt_parser_zstd_prices lp{};
        bulatlz_init_zstd_default_prices(&lp, 3u, 256u);
        MatchArrays lma;
        const uint32_t llens[] = {36u, 50u, 90u, 140u, 258u, 35u, 64u};
        for (uint32_t m = 0u; m < sizeof(llens) / sizeof(llens[0]); ++m) {
            const uint32_t dist = 1u + ((m * 7u) % 40u);
            lma.push(100u, 100u - dist, llens[m]);
        }
        lma.push(160u, 159u, 300u); // > 258 clamp in .slow_*
        const size_t nv = lma.cur.size();
        lma.append_sentinels();
        check_case("multilong_overflow_pos100", lsrc.data(), 0u, n, lma, nv, lp, 3u);
    }
}

// =============================================================================
// Test 4: Match length boundaries (every inv_M_zstd lane 3..34 + sub-min + >34 clamp)
// =============================================================================
static void test_match_lengths() {
    std::vector<uint8_t> src(128u, 0xAAu);

    const uint32_t min_lens[] = {3u, 4u, 5u};
    const uint32_t lens[]     = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 17u, 18u, 19u,
        20u, 25u, 26u, 27u, 28u, 32u, 33u, 34u, 35u, 36u, 48u, 64u, 127u, 128u,
        255u, 256u, 257u, 258u, 300u, 1024u
    };

    for (uint32_t min_l : min_lens) {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, min_l, 256u);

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

    // Long RLE matches (dist = 1, 2, 4) including 'A' * 4096 / 'A' * 100000 and
    // end-of-buffer truncation (matches larger than the remaining block).
    {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 4u, 256u);
        for (uint32_t sz : {4096u, 100000u}) {
            std::vector<uint8_t> run(sz, 'A');
            const uint32_t step = (sz > 8192u) ? 1023u : 17u;
            MatchArrays ma;
            for (uint32_t p = 1u; p < sz; p += step) {
                const uint32_t dist = (p >= 4u) ? 4u : 1u;
                for (uint32_t l = 35u; l <= 258u; l += 37u) {
                    ma.push(p, p - dist, (p % 3u == 0u) ? 256u : l);
                }
                ma.push(p, p - 1u, 64u);
                ma.push(p, p - std::min<uint32_t>(p, 2u), 128u);
            }
            const size_t nv = ma.cur.size();
            ma.append_sentinels();
            char label[64];
            std::snprintf(label, sizeof(label), "rle_long_run=%u", sz);
            check_case(label, run.data(), 0u, sz, ma, nv, prices, 4u);
        }
        // Matches extending past pos_end / end-of-input must be truncated safely.
        std::vector<uint8_t> tail(64u, 'B');
        MatchArrays ma;
        ma.push(60u, 59u, 256u);
        ma.push(63u, 62u, 258u);
        ma.append_sentinels();
        check_case("long_match_end_of_buffer", tail.data(), 0u, 64u, ma, 2u, prices, 4u);

        // Regression: disabled long lengths (> max_match_len) must never beat
        // literals at << 8 (BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED = 16384 bits).
        for (uint32_t max_l : {34u, 64u, 256u}) {
            bulatlz_opt_parser_zstd_prices mp{};
            bulatlz_init_zstd_default_prices(&mp, 3u, max_l);
            if (max_l == 34u) {
                mp.lit_prices['A'] = (11u * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_ZSTD_LEN_BITS;
            }
            const uint32_t mlen = (max_l == 34u) ? 200u : 258u;
            const uint32_t n    = mlen + 2u;
            std::vector<uint8_t> buf(n, 'A');
            MatchArrays dma;
            dma.push(1u, 0u, mlen);
            dma.append_sentinels();
            char label[64];
            std::snprintf(label, sizeof(label), "disabled_long_match_max=%u_len=%u", max_l, mlen);
            check_case(label, buf.data(), 0u, n, dma, 1u, mp, 3u, true, max_l);
            for (const KernelEntry& ke : kKernels) {
                std::vector<uint16_t> fl(n + 1u, 0u);
                bulatlz_opt_parser_zstd_ctx ctx{};
                TestZstdLongBuf long_buf;
                ctx.src        = buf.data();
                ctx.match_cur  = dma.cur.data();
                ctx.match_pos  = dma.pos.data();
                ctx.match_len  = dma.len.data();
                ctx.prices     = &mp;
                ctx.pos_start  = 0u;
                ctx.pos_end    = n;
                ctx.match_idx  = 0u;
                ctx.best_flags = fl.data();
                long_buf.init(ctx, 0u, n);
                (void)ke.fn(&ctx);
                const uint32_t chosen = (fl[1u + mlen] & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) + BULATLZ_OPT_ZSTD_MIN_LEN;
                assert(chosen <= max_l);
                ++g_pass;
            }
        }
    }

    // Enabled lengths 35..258: cover all 16-lane tail counts and the final
    // ml_long_packed[223] entry (length 258) with an explicit selection check.
    {
        bulatlz_opt_parser_zstd_prices p258{};
        bulatlz_init_zstd_default_prices(&p258, 3u, BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
        std::vector<uint8_t> lsrc(264u, 0x5Au);
        for (uint32_t len = 35u; len <= 50u; ++len) {
            MatchArrays ma;
            ma.push(1u, 0u, len);
            ma.append_sentinels();
            char label[64];
            std::snprintf(label, sizeof(label), "enabled_tail_len=%u", len);
            check_case(label, lsrc.data(), 0u, len + 2u, ma, 1u, p258, 3u);
        }
        for (uint32_t len : {51u, 66u, 127u, 128u, 255u, 256u, 257u, 258u, 300u}) {
            MatchArrays ma;
            ma.push(1u, 0u, len);
            ma.append_sentinels();
            char label[64];
            std::snprintf(label, sizeof(label), "enabled_len=%u", len);
            check_case(label, lsrc.data(), 0u, std::min<uint32_t>(264u, len + 2u), ma, 1u, p258, 3u);
        }

        bulatlz_opt_parser_zstd_prices choose{};
        std::memset(&choose, 0, sizeof(choose));
        choose.lit_prices[0x5Au] = (16u * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_ZSTD_LEN_BITS;
        choose.ml_long_packed[258u - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] = (258u - BULATLZ_OPT_ZSTD_MIN_LEN);
        std::vector<uint8_t> cbuf(260u, 0x5Au);
        MatchArrays cma;
        cma.push(1u, 0u, 258u);
        cma.append_sentinels();
        check_case("enabled_long_match_len=258", cbuf.data(), 0u, 260u, cma, 1u, choose, 3u);
        for (const KernelEntry& ke : kKernels) {
            std::vector<uint16_t> fl(261u, 0u);
            bulatlz_opt_parser_zstd_ctx ctx{};
            TestZstdLongBuf long_buf;
            ctx.src        = cbuf.data();
            ctx.match_cur  = cma.cur.data();
            ctx.match_pos  = cma.pos.data();
            ctx.match_len  = cma.len.data();
            ctx.prices     = &choose;
            ctx.pos_start  = 0u;
            ctx.pos_end    = 260u;
            ctx.match_idx  = 0u;
            ctx.best_flags = fl.data();
            long_buf.init(ctx, 0u, 260u);
            (void)ke.fn(&ctx);
            const uint32_t chosen = (fl[259u] & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) + BULATLZ_OPT_ZSTD_MIN_LEN;
            assert(chosen == 258u);
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 5: All 30 active Zstd offset codes (2..31, up to 0xFFFFFFFD)
// =============================================================================
static void test_all_offset_codes() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    for (uint32_t c = 2u; c < 32u; ++c) {
        prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + c * 41u);
    }
    prices.of_prices_lz[31u] = prices.of_prices_lz[32u]; // clamp dist >= 0xFFFFFFFD -> code 31

    std::vector<uint32_t> dists = {1u, 4u, 5u};
    for (uint32_t c = 3u; c <= 31u; ++c) {
        const uint64_t lo = (uint64_t{1} << c) - 3u;
        const uint64_t hi = (uint64_t{1} << (c + 1u)) - 4u;
        if (lo <= 0xFFFFFFFDULL) {
            dists.push_back(static_cast<uint32_t>(lo));
        }
        if (hi <= 0xFFFFFFFDULL) {
            dists.push_back(static_cast<uint32_t>(hi));
        }
    }

    std::vector<uint8_t> buf(64u, 0xFFu);
    for (uint32_t dist : dists) {
        const uint32_t cur_pos   = std::max<uint32_t>(dist, 16u);
        if (cur_pos > 0xFFFFFFFDu) {
            continue;
        }
        const uint32_t pos_start = cur_pos;
        const uint32_t pos_end   = (cur_pos <= 0xFFFFFFEEu) ? (cur_pos + 16u) : 0xFFFFFFFEu;
        const uint8_t* fake_src  = buf.data() - static_cast<ptrdiff_t>(pos_start);

        MatchArrays ma;
        ma.push(cur_pos, cur_pos - dist, 8u);
        ma.append_sentinels();

        char label[80];
        std::snprintf(label, sizeof(label), "of_code_d=%u_c=%u", dist, bulatlz_zstd_of_code(dist));
        check_case(label, fake_src, pos_start, pos_end, ma, 1u, prices, 3u);
    }

    // Explicitly test dist = 0xFFFFFFFDu (offBase = 2^32, lz = 31 -> clamped to code 31)
    {
        const uint32_t pos_start = 0xFFFFFFFDu;
        const uint32_t pos_end   = 0xFFFFFFFEu;
        const uint8_t* fake_src  = buf.data() - static_cast<ptrdiff_t>(pos_start);
        MatchArrays ma;
        ma.push(pos_start, 0u, 8u);
        ma.append_sentinels();
        assert(bulatlz_zstd_of_lz_index(pos_start) == 31u);
        check_case("of_code_31_clamp_u32", fake_src, pos_start, pos_end, ma, 1u, prices, 3u);
    }
}

// =============================================================================
// Test 6: Non-monotonic of_prices, aggressive negative diff_ll, and litlen > 128 clamp
// =============================================================================
static void test_negative_diff_ll_and_clamping() {
    // 6a. Non-monotonic of_prices (farther slots cheaper than nearer)
    {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
        prices.of_prices_lz[63u - 2u]  = 4000u; // dist 1..4 (expensive)
        prices.of_prices_lz[63u - 3u]  = 2500u; // dist 5..12
        prices.of_prices_lz[63u - 5u]  = 500u;  // dist 29..60 (very cheap)
        prices.of_prices_lz[63u - 7u]  = 1200u; // dist 125..252
        prices.of_prices_lz[63u - 9u]  = 200u;  // dist 509..1020 (cheapest)

        std::vector<uint8_t> src(1024u, 0xCCu);
        MatchArrays ma;
        ma.push(800u, 800u - 1u,   4u);
        ma.push(800u, 800u - 8u,   6u);
        ma.push(800u, 800u - 40u,  10u);
        ma.push(800u, 800u - 150u, 15u);
        ma.push(800u, 800u - 600u, 22u);
        ma.push(800u, 800u - 700u, 36u);
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        check_case("non_monotonic_of_prices", src.data(), 768u, 864u, ma, nv, prices, 3u);
    }

    // 6b. Extreme negative diff_ll with lit_price == 0 AND 1-byte streaming renorm!
    {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            prices.lit_prices[b] = (b & 1u) ? (64u << 8) : 0u; // half of bytes cost 0 bits!
        }
        // Sawtooth ll_prices with sharp negative drops (-4000 units = -15.6 bits!)
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
            const uint32_t p = ((k % 4u) == 0u) ? 4000u : ((k % 4u) == 1u ? 4500u : ((k % 4u) == 2u ? 50u : 2000u));
            prices.ll_prices[k] = p << 8;
        }
        bulatlz_rebuild_zstd_diff_ll(&prices);

        std::vector<uint8_t> src(320u);
        for (uint32_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>(i & 0xFFu);
        }
        MatchArrays ma;
        for (uint32_t p = 10u; p < 300u; p += 13u) {
            ma.push(p, p - 4u, 3u + (p % 10u));
            ma.push(p, p - 9u, 14u + (p % 25u));
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        check_case("negative_diff_ll_zero_lit", src.data(), 0u, 320u, ma, nv, prices, 3u);

        // Stream 1 byte at a time across the negative diff_ll sawtooth (forces renorm at every step!)
        const uint64_t u64_cost = opt_parser_zstd_ref_u64(src.data(), 0u, 320u,
                                                          MatchArrays{{ma.cur.begin(), ma.cur.begin() + static_cast<ptrdiff_t>(nv)},
                                                                      {ma.pos.begin(), ma.pos.begin() + static_cast<ptrdiff_t>(nv)},
                                                                      {ma.len.begin(), ma.len.begin() + static_cast<ptrdiff_t>(nv)}},
                                                          prices, 3u);
        for (const KernelEntry& ke : kKernels) {
            std::vector<uint16_t> fl(320u);
            bulatlz_opt_parser_zstd_ctx ctx{};
            TestZstdLongBuf long_buf;
            ctx.src       = src.data();
            ctx.match_cur = ma.cur.data();
            ctx.match_pos = ma.pos.data();
            ctx.match_len = ma.len.data();
            ctx.prices    = &prices;
            ctx.match_idx = 0u;
            long_buf.init(ctx, 0u, 320u);

            uint64_t cost = 0u;
            for (uint32_t p = 0u; p < 320u; ++p) {
                ctx.pos_start  = p;
                ctx.pos_end    = p + 1u;
                ctx.best_flags = fl.data() + p;
                cost           = ke.fn(&ctx);
            }
            assert(cost == u64_cost);
            assert(ctx.match_idx == nv);
            ++g_pass;
        }
    }

    // 6c. Long literal run > 128 bytes (clamping + exact free trailing literal subtraction)
    {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 4u, 256u);
        std::vector<uint8_t> src(350u, 0x42u);
        MatchArrays ma;
        ma.append_sentinels();
        check_case("literal_run_350_clamped", src.data(), 0u, 350u, ma, 0u, prices, 4u);

        // Verify exact cost = 350 * lit_price (ZERO ll_price charged on trailing literals!)
        const uint64_t expected = 350ULL * (prices.lit_prices[0x42u] >> 8);
        bulatlz_opt_parser_zstd_ctx ctx{};
        TestZstdLongBuf long_buf;
        std::vector<uint16_t> fl(350u);
        ctx.src        = src.data();
        ctx.match_cur  = ma.cur.data();
        ctx.match_pos  = ma.pos.data();
        ctx.match_len  = ma.len.data();
        ctx.prices     = &prices;
        ctx.pos_start  = 0u;
        ctx.pos_end    = 350u;
        ctx.match_idx  = 0u;
        ctx.best_flags = fl.data();
        long_buf.init(ctx, 0u, 350u);
        const uint64_t got = bulatlz_asm_opt_parser_zstd_k3_avx2(&ctx);
        assert(got == expected);
        assert(ctx.litlen == BULATLZ_OPT_ZSTD_MAX_LL);
        ++g_pass;
    }
}

// =============================================================================
// Test 7: Streaming chunk boundaries & renormalization stress test (>100k pos)
// =============================================================================
static void test_renormalization_and_streaming() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 4u, 256u);
    // Include realistic non-monotonic ll_prices so negative diff_ll is active across renorm!
    prices.ll_prices[1] = 1600u << 8;
    prices.ll_prices[4] = 900u << 8;
    prices.ll_prices[8] = 700u << 8;
    bulatlz_rebuild_zstd_diff_ll(&prices);

    const uint32_t chunk_sizes[] = {511u, 512u, 513u, 4095u, 4096u, 4097u, 8191u, 8192u, 8193u};
    XorShift64 rng(0xCAFEBABE12345678ULL);

    for (uint32_t n : chunk_sizes) {
        std::vector<uint8_t> src(n);
        for (uint32_t i = 0; i < n; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }
        MatchArrays ma;
        for (uint32_t p = 16u; p < n; ++p) {
            if ((rng.u32() & 3u) == 0u) {
                const uint32_t cnt = 1u + (rng.u32() % 6u);
                for (uint32_t m = 0; m < cnt; ++m) {
                    const uint32_t dist = 1u + (rng.u32() % std::min<uint32_t>(p, 1024u));
                    const uint32_t len  = 4u + m * 6u;
                    ma.push(p, p - dist, len);
                }
            }
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();
        char label[64];
        std::snprintf(label, sizeof(label), "renorm_n=%u", n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, 4u);
    }

    // Large 100,000-byte single-shot vs chunked streaming vs 64-bit 2-state DP
    constexpr uint32_t N = 100000u;
    std::vector<uint8_t> src(N);
    for (uint32_t i = 0; i < N; ++i) {
        src[i] = static_cast<uint8_t>(rng.u32());
    }
    MatchArrays ma;
    for (uint32_t p = 32u; p < N; ++p) {
        if ((rng.u32() & 7u) == 0u) {
            const uint32_t cnt = 1u + (rng.u32() % 7u);
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + (rng.u32() % std::min<uint32_t>(p, 32768u));
                const uint32_t len  = 4u + (rng.u32() % 40u);
                ma.push(p, p - dist, len);
            }
        }
    }
    const size_t nv      = ma.cur.size();
    MatchArrays ma_plain = ma;
    ma.append_sentinels();

    const uint64_t u64_cost = opt_parser_zstd_ref_u64(src.data(), 0u, N, ma_plain, prices, 4u);

    for (const KernelEntry& ke : kKernels) {
        std::vector<uint16_t> single_fl(N, 0xCCCCu);
        std::vector<uint16_t> stream_fl(N, 0x3333u);

        bulatlz_opt_parser_zstd_ctx single{};
        TestZstdLongBuf single_long;
        single.src        = src.data();
        single.match_cur  = ma.cur.data();
        single.match_pos  = ma.pos.data();
        single.match_len  = ma.len.data();
        single.prices     = &prices;
        single.pos_start  = 0u;
        single.pos_end    = N;
        single.match_idx  = 0u;
        single.best_flags = single_fl.data();
        single_long.init(single, 0u, N);
        const uint64_t single_cost = ke.fn(&single);

        bulatlz_opt_parser_zstd_ctx stream{};
        TestZstdLongBuf stream_long;
        stream.src       = src.data();
        stream.match_cur = ma.cur.data();
        stream.match_pos = ma.pos.data();
        stream.match_len = ma.len.data();
        stream.prices    = &prices;
        stream.match_idx = 0u;
        stream_long.init(stream, 0u, N);

        const uint32_t steps[] = {1u, 2u, 3u, 7u, 17u, 31u, 32u, 33u, 100u, 4095u, 4096u, 4097u, 5133u};
        uint32_t pos           = 0u;
        size_t si              = 0u;
        uint64_t stream_cost   = 0u;
        while (pos < N) {
            const uint32_t step = steps[si++ % (sizeof(steps) / sizeof(steps[0]))];
            const uint32_t nxt  = std::min<uint32_t>(pos + step, N);
            stream.pos_start    = pos;
            stream.pos_end      = nxt;
            stream.best_flags   = stream_fl.data() + pos;
            stream_cost         = ke.fn(&stream);
            pos                 = nxt;
        }

        const bool fl_ok = (std::memcmp(single_fl.data(), stream_fl.data(), static_cast<size_t>(N) * sizeof(uint16_t)) == 0);
        const bool ok    = (single_cost == u64_cost)
                        && (stream_cost == u64_cost)
                        && (single.match_idx == nv)
                        && (stream.match_idx == nv)
                        && (single.cost_base == stream.cost_base)
                        && (single.dp_M_cur == stream.dp_M_cur)
                        && (single.dp_M_p1 == stream.dp_M_p1)
                        && (single.dp_L == stream.dp_L)
                        && (single.litlen == stream.litlen)
                        && (single.long_base == stream.long_base)
                        && (single.long_cap == stream.long_cap)
                        && (std::memcmp(single.dp, stream.dp, sizeof(single.dp)) == 0)
                        && zstd_long_live_equal(single, single_long.data, stream, stream_long.data, N)
                        && fl_ok;
        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] renorm_100k (%s): single=%llu stream=%llu u64=%llu idx=%u/%u/%zu fl=%d\n",
                         ke.name,
                         static_cast<unsigned long long>(single_cost),
                         static_cast<unsigned long long>(stream_cost),
                         static_cast<unsigned long long>(u64_cost),
                         single.match_idx, stream.match_idx, nv, fl_ok ? 1 : 0);
            ++g_fail;
        } else {
            ++g_pass;
        }
    }

    // Regression: pending long-buffer entries are part of the DP frontier and
    // can be cheaper than active states under non-monotonic prices. Chunked calls
    // renormalize before the target enters the 32-position window, so renorm min
    // must include the pending long-buffer window (otherwise the pending entry underflows and is lost).
    {
        bulatlz_opt_parser_zstd_prices lp{};
        std::memset(&lp, 0, sizeof(lp));
        for (uint32_t b = 0u; b < 256u; ++b) {
            lp.lit_prices[b] = 2816u << 8;
        }
        for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            lp.ml_packed[bulatlz_opt_parser_dp_slot(k)] = (2816u << 8) | k;
        }
        for (uint32_t len = BULATLZ_OPT_ZSTD_LONG_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
            lp.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] = len - BULATLZ_OPT_ZSTD_MIN_LEN; // price 0
        }
        std::vector<uint8_t> src(300u, 'A');
        MatchArrays ma;
        ma.push(1u, 0u, 258u);
        const size_t nv = ma.cur.size();
        MatchArrays plain = ma;
        ma.append_sentinels();
        const uint64_t u64c = opt_parser_zstd_ref_u64(src.data(), 0u, 300u, plain, lp, 3u);
        check_case("renorm_long_buffer_nonmonotonic", src.data(), 0u, 300u, ma, nv, lp, 3u);
        for (const KernelEntry& ke : kKernels) {
            std::vector<uint16_t> sfl(300u, 0u), cfl(300u, 0u);
            bulatlz_opt_parser_zstd_ctx sc{}, cc{};
            TestZstdLongBuf sc_long, cc_long;
            auto init_ctx = [&](bulatlz_opt_parser_zstd_ctx& c, TestZstdLongBuf& lb, uint16_t* fl) {
                c.src        = src.data();
                c.match_cur  = ma.cur.data();
                c.match_pos  = ma.pos.data();
                c.match_len  = ma.len.data();
                c.prices     = &lp;
                c.best_flags = fl;
                c.match_idx  = 0u;
                lb.init(c, 0u, 300u);
            };
            init_ctx(sc, sc_long, sfl.data());
            init_ctx(cc, cc_long, cfl.data());
            sc.pos_start = 0u;
            sc.pos_end   = 300u;
            const uint64_t scost = ke.fn(&sc);
            cc.pos_start = 0u;
            cc.pos_end   = 2u;
            uint64_t ccost = ke.fn(&cc);
            for (uint32_t p = 2u; p < 300u; ++p) {
                cc.pos_start  = p;
                cc.pos_end    = p + 1u;
                cc.best_flags = cfl.data() + p;
                ccost         = ke.fn(&cc);
            }
            const bool ok = (scost == u64c) && (ccost == u64c) && (sfl == cfl)
                         && (sc.cost_base == cc.cost_base)
                         && (sc.dp_M_cur == cc.dp_M_cur) && (sc.dp_M_p1 == cc.dp_M_p1)
                         && (sc.dp_L == cc.dp_L) && (sc.litlen == cc.litlen)
                         && (sc.long_base == cc.long_base) && (sc.long_cap == cc.long_cap)
                         && (std::memcmp(sc.dp, cc.dp, sizeof(sc.dp)) == 0)
                         && zstd_long_live_equal(sc, sc_long.data, cc, cc_long.data, 300u);
            if (!ok) {
                std::fprintf(stderr,
                             "[FAIL] renorm_long_buffer (%s): single=%llu stream=%llu u64=%llu\n",
                             ke.name,
                             static_cast<unsigned long long>(scost),
                             static_cast<unsigned long long>(ccost),
                             static_cast<unsigned long long>(u64c));
                ++g_fail;
            } else {
                ++g_pass;
            }
        }
    }

    // Linear long-buffer reset between blocks: stale pending entries from block 1
    // (including entries overlapping block 2's injection window after rebasing)
    // must not leak when the same workspace buffer is reused with a new long_base.
    {
        const uint32_t blen = 600u;
        bulatlz_opt_parser_zstd_prices rp{};
        bulatlz_init_zstd_default_prices(&rp, 4u, 256u);
        auto build_block = [&](uint32_t base, std::vector<uint8_t>& bsrc, MatchArrays& bma) {
            bsrc.assign(blen, 0u);
            for (uint32_t i = 0u; i < blen; ++i) {
                bsrc[i] = static_cast<uint8_t>((i * 29u + base * 3u + 7u) & 0xFFu);
            }
            for (uint32_t p = 8u; p < blen - 40u; p += 37u) {
                const uint32_t dist = 1u + (p % 5u);
                const uint32_t len  = (p % 3u == 0u) ? 258u : ((p % 3u == 1u) ? 140u : 64u);
                bma.push(base + p, base + p - dist, len);
            }
        };
        std::vector<uint8_t> src1, src2;
        MatchArrays ma1, ma2;
        build_block(0u, src1, ma1);
        build_block(blen, src2, ma2);
        const size_t nv1 = ma1.cur.size();
        const size_t nv2 = ma2.cur.size();
        ma1.append_sentinels();
        ma2.append_sentinels();

        bulatlz_opt_parser_zstd_ctx reused{};
        TestZstdLongBuf reused_long;
        reused.src       = src1.data();
        reused.match_cur = ma1.cur.data();
        reused.match_pos = ma1.pos.data();
        reused.match_len = ma1.len.data();
        reused.prices    = &rp;
        reused.pos_start = 0u;
        reused.pos_end   = blen;
        reused.match_idx = 0u;
        std::vector<uint16_t> fl1(blen + 1u, 0u);
        reused.best_flags = fl1.data();
        reused_long.init(reused, 0u, blen);
        const uint64_t cost1 = bulatlz_asm_opt_parser_zstd_k3_avx2(&reused);
        assert(cost1 > 0u);
        // Reuse the same long buffer for block 2: rebase to blen and reset.
        reused.match_cur = ma2.cur.data();
        reused.match_pos = ma2.pos.data();
        reused.match_len = ma2.len.data();
        reused.pos_start = blen;
        reused.pos_end   = 2u * blen;
        reused.match_idx = 0u;
        std::vector<uint16_t> fl2r(blen + 1u, 0u), fl2f(blen + 1u, 0u);
        reused.best_flags = fl2r.data();
        reused_long.init(reused, blen, 2u * blen);
        const uint64_t cost2_r = bulatlz_asm_opt_parser_zstd_k3_avx2(&reused);

        bulatlz_opt_parser_zstd_ctx fresh{};
        TestZstdLongBuf fresh_long;
        fresh.src       = src2.data() - static_cast<uintptr_t>(blen);
        fresh.match_cur = ma2.cur.data();
        fresh.match_pos = ma2.pos.data();
        fresh.match_len = ma2.len.data();
        fresh.prices    = &rp;
        fresh.pos_start = blen;
        fresh.pos_end   = 2u * blen;
        fresh.match_idx = 0u;
        fresh.best_flags = fl2f.data();
        fresh_long.init(fresh, blen, 2u * blen);
        const uint64_t cost2_f = bulatlz_asm_opt_parser_zstd_k3_avx2(&fresh);

        const bool ok = (cost2_r == cost2_f)
                     && (fl2r == fl2f)
                     && (reused.cost_base == fresh.cost_base)
                     && (reused.dp_M_cur == fresh.dp_M_cur) && (reused.dp_M_p1 == fresh.dp_M_p1)
                     && (reused.dp_L == fresh.dp_L) && (reused.litlen == fresh.litlen)
                     && (reused.long_base == fresh.long_base) && (reused.long_cap == fresh.long_cap)
                     && (std::memcmp(reused.dp, fresh.dp, sizeof(reused.dp)) == 0)
                     && (reused_long.data.size() == fresh_long.data.size())
                     && (std::memcmp(reused_long.data.data(), fresh_long.data.data(),
                                     fresh_long.data.size() * sizeof(uint32_t)) == 0);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] reset_reuse_linear_long: reused=%llu fresh=%llu base=%llu/%llu\n",
                         static_cast<unsigned long long>(cost2_r),
                         static_cast<unsigned long long>(cost2_f),
                         static_cast<unsigned long long>(reused.cost_base),
                         static_cast<unsigned long long>(fresh.cost_base));
            ++g_fail;
        } else {
            ++g_pass;
        }
        check_case("reset_reuse_block2_ref", src2.data() - static_cast<uintptr_t>(blen),
                   blen, 2u * blen, ma2, nv2, rp, 4u);
        (void)nv1;
    }

    // Regression: uint32_t headroom across 4096 high-cost (14-bit) literals
    // with OPT_ZSTD_RENORM_CHUNK = 512, and 64-bit linear long-buffer indexing at
    // pos_end = UINT32_MAX - 1.
    {
        bulatlz_opt_parser_zstd_prices hp{};
        bulatlz_init_zstd_default_prices(&hp, 5u, 256u);
        hp.lit_prices[0x42u] = (14u * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_ZSTD_LEN_BITS;
        std::vector<uint8_t> hsrc(4096u, 0x42u);
        MatchArrays hma;
        hma.append_sentinels();
        check_case("renorm_headroom_14bit_4096", hsrc.data(), 0u, 4096u, hma, 0u, hp, 5u);

        // Combine 14-bit literals with a pinned enabled long match, a disabled
        // long slot (INVALID_LEN_PACKED), and a >258 clamped match.
        bulatlz_opt_parser_zstd_prices hp_long{};
        bulatlz_init_zstd_default_prices(&hp_long, 5u, BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
        hp_long.lit_prices[0x42u] = (14u * BULATLZ_OPT_PARSER_BIT_SCALE) << BULATLZ_OPT_ZSTD_LEN_BITS;
        hp_long.ml_long_packed[258u - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] = (258u - BULATLZ_OPT_ZSTD_MIN_LEN);
        hp_long.ml_long_packed[257u - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] =
            BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED | (257u - BULATLZ_OPT_ZSTD_MIN_LEN);
        MatchArrays hml;
        hml.push(1u, 0u, 258u);
        hml.push(100u, 99u, 257u);
        hml.push(200u, 199u, 300u);
        hml.append_sentinels();
        check_case("renorm_headroom_14bit_4096_pinned_long", hsrc.data(), 0u, 4096u, hml, 3u,
                   hp_long, 5u);

        constexpr uint32_t kBase = UINT32_MAX - 10u;
        constexpr uint32_t kLen  = 9u; // pos_end = UINT32_MAX - 1
        std::vector<uint8_t> wraw(kLen, 'A');
        MatchArrays wma;
        wma.push(UINT32_MAX - 2u, UINT32_MAX - 3u, 64u);
        wma.append_sentinels();
        bulatlz_opt_parser_zstd_prices wp{};
        bulatlz_init_zstd_default_prices(&wp, 5u, 256u);
        for (const KernelEntry& ke : kKernels) {
            std::vector<uint16_t> fl(kLen + 1u, 0u);
            bulatlz_opt_parser_zstd_ctx ctx{};
            TestZstdLongBuf long_buf;
            ctx.src        = wraw.data() - static_cast<uintptr_t>(kBase);
            ctx.match_cur  = wma.cur.data();
            ctx.match_pos  = wma.pos.data();
            ctx.match_len  = wma.len.data();
            ctx.prices     = &wp;
            ctx.pos_start  = kBase;
            ctx.pos_end    = kBase + kLen;
            ctx.match_idx  = 0u;
            ctx.best_flags = fl.data();
            long_buf.init(ctx, kBase, kBase + kLen);
            (void)ke.fn(&ctx);
            // First pending long target (pos UINT32_MAX-2 + 35) lands at index 43
            // relative to long_base = UINT32_MAX-10 and must be finite.
            assert(ctx.long_cap == kLen + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
            assert(ctx.long_dp[43u] != BULATLZ_OPT_PARSER_INF32);
            assert(ctx.long_dp[ctx.long_cap - 1u] == BULATLZ_OPT_PARSER_INF32);
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 8: Explicit proof that 2-state DP strictly beats 1-state DP on concave ll_price
// =============================================================================
class FixedOneStateZstdModel {
public:
    void init_from(const bulatlz_opt_parser_zstd_prices& prices) noexcept {
        prices_      = prices;
        total_price_ = 0u;
        cur_ll_      = 0u;
    }

    inline uint32_t lit_price(uint8_t b) const noexcept { return prices_.lit_prices[b] >> 8; }
    inline uint32_t ll_price(uint32_t ll) const noexcept {
        return prices_.ll_prices[std::min<uint32_t>(ll, BULATLZ_OPT_ZSTD_MAX_LL)] >> 8;
    }
    inline uint32_t len_price(uint32_t len) const noexcept {
        return prices_.ml_packed[bulatlz_opt_parser_dp_slot(len - BULATLZ_OPT_ZSTD_MIN_LEN)] >> 8;
    }
    inline uint32_t dist_price(uint32_t dist) const noexcept {
        return prices_.of_prices_lz[bulatlz_zstd_of_lz_index(dist)];
    }

    void begin_block(const uint8_t*, uint32_t) noexcept { cur_ll_ = 0u; }
    void on_literal(uint8_t b) noexcept { total_price_ += lit_price(b); ++cur_ll_; }
    void on_match(uint32_t len, uint32_t dist) noexcept {
        total_price_ += static_cast<uint64_t>(ll_price(cur_ll_)) + len_price(len) + dist_price(dist);
        cur_ll_ = 0u;
    }
    void end_block(bool) noexcept { cur_ll_ = 0u; }
    void encode_empty_stream() noexcept {}
    uint64_t total_price() const noexcept { return total_price_; }

private:
    bulatlz_opt_parser_zstd_prices prices_{};
    uint64_t            total_price_ = 0u;
    uint32_t            cur_ll_      = 0u;
};

static void test_two_state_strictly_beats_one_state() {
    // Construct a classic concave ll_price counterexample where 2-state strictly beats 1-state
    // AND beats emitting 8 free trailing literals (8 * 400 = 3200):
    //   - lit = 400 each, ll[0] = 50, ll[1..10] = 1000 (huge +950 literal-run startup penalty)
    //   - match(1..4, dist=1): ml=40, of=1100 -> match_cost = 1140
    //       At pos 4: M(4) = 400 + 1000 + 1140 = 2540 (1-state adds ll[0]=50 -> 2590),
    //                 L(4) = 4*400 + 1000 = 2600. Since 2590 < 2600, 1-state overwrites L(4) with M(4)!
    //   - match(5..8, dist=5): ml=40, of=60 -> match_cost = 100
    //       At pos 8:
    //         * 8 free trailing literals: 8 * 400 = 3200
    //         * 1-state (forced through M(4)): 2540 + 400 + 1000 + 100 = 4040
    //         * 2-state (keeps L(4)=2600 alive -> L(5)=3000 -> match 5..8): 3000 + 100 = 3100!
    bulatlz_opt_parser_zstd_prices prices{};
    std::memset(&prices, 0, sizeof(prices));
    for (uint32_t b = 0u; b < 256u; ++b) {
        prices.lit_prices[b] = 400u << 8;
    }
    prices.ll_prices[0] = 50u << 8;
    for (uint32_t k = 1u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        prices.ll_prices[k] = 1000u << 8;
    }
    bulatlz_rebuild_zstd_diff_ll(&prices);
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = (40u << 8) | k;
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        prices.of_prices_lz[i] = 1100u; // dist 1..4 (code 2) = 1100; dist 5..12 (code 3) = 60
    }
    prices.of_prices_lz[63u - 3u] = 60u;

    std::vector<uint8_t> src(8u, 'a');
    MatchArrays ma;
    ma.push(1u, 0u, 3u); // match at pos 1, dist=1 (of=1100, ml=40 -> 1140)
    ma.push(5u, 0u, 3u); // match at pos 5, dist=5 (of=60,   ml=40 -> 100)
    ma.append_sentinels();

    // Run 1-state reference lz::engine::OptimalParser
    lz::engine::OptimalParserConfig cfg;
    cfg.min_match_len = 3u;
    cfg.max_match_len = 34u;
    cfg.block_size    = 1024u;
    cfg.overrun       = lz::engine::overrun_for(34u);
    FixedOneStateZstdModel one_model;
    one_model.init_from(prices);

    struct EmptyStats {
        void reset() noexcept {}
        void on_begin() noexcept {}
        void on_position(uint32_t) noexcept {}
        void on_end() noexcept {}
    };
    lz::engine::OptimalParser<FixedOneStateZstdModel, EmptyStats> one_state(src.data(), src.size(), cfg, one_model);
    one_state.on_begin();
    one_state.on_position(1u);
    one_state.on_match(1u, 0u, 3u);
    one_state.on_position(5u);
    one_state.on_match(5u, 0u, 3u);
    one_state.on_end();
    const uint64_t cost_1state = one_state.model().total_price();

    // Run 2-state AVX2 Zstd Pass 3
    std::vector<uint16_t> fl(src.size() + 1u);
    bulatlz_opt_parser_zstd_ctx ctx{};
    TestZstdLongBuf long_buf;
    ctx.src        = src.data();
    ctx.match_cur  = ma.cur.data();
    ctx.match_pos  = ma.pos.data();
    ctx.match_len  = ma.len.data();
    ctx.prices     = &prices;
    ctx.pos_start  = 0u;
    ctx.pos_end    = static_cast<uint32_t>(src.size());
    ctx.match_idx  = 0u;
    ctx.best_flags = fl.data();
    long_buf.init(ctx, 0u, static_cast<uint32_t>(src.size()));
    const uint64_t cost_2state = bulatlz_asm_opt_parser_zstd_k3_avx2(&ctx);

    assert(cost_1state == 4040u);
    assert(cost_2state == 3100u);
    assert(cost_2state < cost_1state);
    check_case("two_state_beats_one_state", src.data(), 0u, 8u, ma, 2u, prices, 3u);
    ++g_pass;
}

// =============================================================================
// Test 9: End-to-end ASM Pass 1 + Pass 2 + ASM Zstd Pass 3 + Traceback + ZstdBlockEncoder round-trip
// =============================================================================
static void test_end_to_end_pass1_pass2_traceback_roundtrip() {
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
        {"l4_w16_m32_b4k",   &bulatlz_asm_opt_mf_pass1_l4_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 16u, 32u, 65536u, 10u, 4096u},
        {"l5_w8_m64_b8192",  &bulatlz_asm_opt_mf_pass1_l5_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m64_avx2, 5u, 8u,  64u, 65536u, 11u, 8192u},
        {"l5_w16_m32_b100b", &bulatlz_asm_opt_mf_pass1_l5_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 5u, 16u, 32u, 65536u, 10u, 100u},
        {"l4_w8_m32_b1b",    &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 8u,  32u, 32768u, 11u, 1u},
    };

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

    TestAlignedBuf lut(4096u);
    bulatlz_build_pass1_lut(lut.u8());
    TestAlignedBuf candidates(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
    candidates.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = std::numeric_limits<uint32_t>::max();
    TestAlignedBuf matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);
    TestAlignedBuf hbuf((BULATLZ_BATCH_POSITIONS + BULATLZ_PREFETCH_POSITIONS + 64u) * sizeof(uint32_t));

    for (const E2ECfg& c : cfgs) {
        const uint32_t test_size = (c.block_size == 1u) ? 500u : kSize;
        const uint32_t limit     = (test_size > c.M) ? (test_size - c.M) : 0u;
        const uint32_t shift     = ((c.N == 4u) ? 32u : 64u) - c.hb - ((c.W == 8u) ? 3u : 4u);
        const size_t table_bytes = (size_t{1} << c.hb) * 8u * c.W;

        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, c.N, kMaxLen);

        // Run all 3 kernels (k3, k4, k5) and compare costs & compressed frames
        uint64_t prev_cost = 0u;
        std::vector<uint8_t> prev_frame;

        for (size_t ki = 0; ki < sizeof(kKernels) / sizeof(kKernels[0]); ++ki) {
            const KernelEntry& ke = kKernels[ki];
            TestAlignedBuf hashtable(table_bytes);

            std::vector<uint8_t> dst(bzs_compress_bound(test_size, c.block_size));
            const uint32_t wlog = std::clamp<uint32_t>(
                bulatlz_ctz64(bulatlz_next_pow2(std::max(c.dictsize, c.block_size))),
                BZS_MIN_WINDOW_LOG, BZS_MAX_WINDOW_LOG);
            lz::engine::ZstdBlockEncoder encoder;
            assert(encoder.init_frame(wlog, c.N, test_size, /*validate_sequences=*/true));
            size_t dst_pos = 0u;

            uint32_t* const out_cur   = matches.u32();
            uint32_t* const out_match = matches.u32() + BULATLZ_OUT_STRIDE_U32;
            uint32_t* const out_len   = matches.u32() + 2u * BULATLZ_OUT_STRIDE_U32;

            bulatlz_opt_parser_zstd_ctx c3{};
            TestZstdLongBuf c3_long;
            c3.src       = buf.data();
            c3.match_cur = out_cur;
            c3.match_pos = out_match;
            c3.match_len = out_len;
            c3.prices    = &prices;

            std::vector<uint16_t> flags(c.block_size + 1u);
            TestMatchBuf blk_matches;
            TestZstdSeqBuf block_seqs;

            uint64_t total_cost = 0u;
            uint64_t total_lits = 0u;
            uint64_t total_mats = 0u;
            uint32_t block_start    = 0u;
            uint32_t parsed_pos     = 0u;
            uint32_t next_block_end = std::min<uint32_t>(c.block_size, test_size);
            c3_long.init(c3, block_start, next_block_end);

            auto finish_block = [&](uint64_t block_cost) {
                total_cost += block_cost;
                const uint32_t block_len  = next_block_end - block_start;
                const bool     is_final   = (next_block_end == test_size);
                flags[block_len]          = static_cast<uint16_t>(c3.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                const uint32_t cost_M     = c3.dp_M_cur >> 8;
                const uint32_t cost_L     = (c3.dp_L - prices.ll_prices[c3.litlen]) >> 8;
                const bool     end_in_lit = (cost_L < cost_M);

                uint32_t last_lits = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block(
                    flags.data(), block_start, block_len, end_in_lit,
                    blk_matches.cur_data(), blk_matches.pos_data(),
                    blk_matches.len_data(), blk_matches.size(),
                    &prices, &block_seqs.buf, &last_lits, &total_lits, &total_mats);
                assert(tb_ok);
                (void)tb_ok;

                // Verify exact cost invariant & LZ77 byte validity
                const uint64_t tb_cost = score_zstd_sequences(buf.data() + block_start, block_len,
                                                              block_seqs.buf.data, block_seqs.buf.size,
                                                              last_lits, prices);
                assert(tb_cost == block_cost);

                uint32_t vpos = block_start;
                for (size_t si = 0u; si < block_seqs.buf.size; ++si) {
                    const bzs_sequence& s = block_seqs.buf.data[si];
                    vpos += s.lit_len;
                    assert(s.offset >= 1u && s.offset <= c.dictsize && s.offset <= vpos);
                    assert(s.match_len >= c.N && s.match_len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN);
                    assert(std::memcmp(buf.data() + vpos, buf.data() + vpos - s.offset, s.match_len) == 0);
                    vpos += s.match_len;
                }
                vpos += last_lits;
                assert(vpos == next_block_end);

                // Encode real RFC 8878 Zstd block (with validate=true!)
                const size_t written = encoder.encode_block_to(
                    dst.data() + dst_pos, dst.size() - dst_pos,
                    buf.data() + block_start, block_len,
                    block_seqs.buf.data, block_seqs.buf.size,
                    last_lits, is_final);
                assert(written > 0u && !encoder.has_error());
                dst_pos += written;
                blk_matches.clear();

                if (parsed_pos < test_size) {
                    block_start    = parsed_pos;
                    next_block_end = std::min<uint32_t>(parsed_pos + c.block_size, test_size);
                    c3_long.init(c3, block_start, next_block_end);
                }
            };

            if (next_block_end <= 1u) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                c3.pos_start  = 0u;
                c3.pos_end    = next_block_end;
                c3.match_idx  = 0u;
                c3.best_flags = flags.data();
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = next_block_end;
                finish_block(bc);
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
                    std::memset(candidates.u32() + n, 0, BULATLZ_PREFETCH_CANDIDATES * sizeof(uint32_t));
                    bulatlz_pass2_ctx c2{};
                    c2.src           = buf.data();
                    c2.cand          = candidates.u32();
                    c2.out           = matches.u32();
                    c2.ncand         = static_cast<uint32_t>(n);
                    c2.end           = test_size;
                    c2.max_match_len = kMaxLen;
                    c2.min_match_len = c.N;
                    nout             = c.p2(&c2);
                    if (nout > 0u) {
                        blk_matches.append(out_cur, out_match, out_len, nout);
                    }
                }

                bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
                c3.pos_start  = parsed_pos;
                c3.pos_end    = cur;
                c3.match_idx  = 0u;
                c3.best_flags = flags.data() + (parsed_pos - block_start);
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = cur;
                if (parsed_pos == next_block_end) {
                    finish_block(bc);
                }
            }

            if (parsed_pos < test_size) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                while (parsed_pos < test_size) {
                    c3.pos_start  = parsed_pos;
                    c3.pos_end    = next_block_end;
                    c3.match_idx  = 0u;
                    c3.best_flags = flags.data() + (parsed_pos - block_start);
                    const uint64_t bc = ke.fn(&c3);
                    parsed_pos        = next_block_end;
                    finish_block(bc);
                }
            }

            assert(dst_pos == encoder.compressed_size() && dst_pos > 0u);

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            std::vector<uint8_t> decoded(test_size);
            const size_t dec_sz = ZSTD_decompress(decoded.data(), decoded.size(), dst.data(), dst_pos);
            assert(!ZSTD_isError(dec_sz));
            assert(dec_sz == test_size);
            assert(std::memcmp(decoded.data(), buf.data(), test_size) == 0);
#endif

            if (ki == 0u) {
                prev_cost = total_cost;
                prev_frame.assign(dst.begin(), dst.begin() + static_cast<ptrdiff_t>(dst_pos));
            } else {
                assert(total_cost == prev_cost);
                assert(dst_pos == prev_frame.size());
                assert(std::memcmp(dst.data(), prev_frame.data(), dst_pos) == 0);
            }
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 10: Randomized fuzz (arbitrary non-monotonic prices, negative diff_ll, K=3..5)
// =============================================================================
static void test_random_fuzz() {
    XorShift64 rng(0x55AA33CC11EE7799ULL);

    for (uint32_t trial = 0u; trial < 40u; ++trial) {
        const uint32_t min_l = 3u + (trial % 3u);
        const uint32_t n     = 1u + (rng.u32() % 512u);

        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, min_l, 256u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            prices.lit_prices[b] = (rng.u32() % 2800u) << 8;
        }
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
            prices.ll_prices[k] = (rng.u32() % 3500u) << 8; // strongly non-monotonic!
        }
        bulatlz_rebuild_zstd_diff_ll(&prices);
        for (uint32_t c = 2u; c < 32u; ++c) {
            prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + (rng.u32() % 8000u));
        }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];
        for (uint32_t len = min_l; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = ((50u + (rng.u32() % 2800u)) << 8) | k;
        }
        for (uint32_t len = BULATLZ_OPT_ZSTD_LONG_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            prices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] =
                ((50u + (rng.u32() % 2800u)) << 8) | k;
        }

        std::vector<uint8_t> src(n);
        for (uint32_t i = 0; i < n; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }

        MatchArrays ma;
        for (uint32_t p = 1u; p < n; ++p) {
            if ((rng.u32() & 3u) != 0u) {
                continue;
            }
            const uint32_t cnt = 1u + (rng.u32() % 10u);
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + (rng.u32() % p);
                const uint32_t len  = 1u + (rng.u32() % 48u);
                ma.push(p, p - dist, len);
            }
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        char label[64];
        std::snprintf(label, sizeof(label), "fuzz_trial=%u_min=%u_n=%u", trial, min_l, n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, min_l);
    }

    // Long-match fuzz: lengths 35..258, >258 clamp, multiple long matches per
    // position, and all 16-lane tail residues with streaming-capable buffers.
    for (uint32_t trial = 0u; trial < 20u; ++trial) {
        const uint32_t min_l = 3u + (trial % 3u);
        const uint32_t n     = 256u + (rng.u32() % 1025u);
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, min_l, 258u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            prices.lit_prices[b] = (rng.u32() % 2800u) << 8;
        }
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
            prices.ll_prices[k] = (rng.u32() % 3500u) << 8;
        }
        bulatlz_rebuild_zstd_diff_ll(&prices);
        for (uint32_t c = 2u; c < 32u; ++c) {
            prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + (rng.u32() % 8000u));
        }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];
        for (uint32_t len = min_l; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = ((50u + (rng.u32() % 2800u)) << 8) | k;
        }
        for (uint32_t len = BULATLZ_OPT_ZSTD_LONG_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            prices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] =
                ((50u + (rng.u32() % 2800u)) << 8) | k;
        }
        std::vector<uint8_t> src(n);
        for (uint32_t i = 0u; i < n; ++i) {
            src[i] = static_cast<uint8_t>(rng.u32());
        }
        MatchArrays ma;
        for (uint32_t p = 1u; p < n; ++p) {
            if ((rng.u32() & 1u) != 0u) {
                continue;
            }
            const uint32_t cnt = 1u + (rng.u32() % ((p % 11u == 0u) ? 10u : 3u));
            for (uint32_t m = 0u; m < cnt; ++m) {
                const uint32_t dist = 1u + (rng.u32() % p);
                const uint32_t r    = rng.u32();
                uint32_t len;
                if ((r & 3u) == 0u) {
                    len = 35u + (rng.u32() % BULATLZ_OPT_ZSTD_LONG_COUNT);
                } else if ((r & 7u) == 1u) {
                    len = 259u + (rng.u32() % 64u);
                } else {
                    len = 1u + (rng.u32() % 48u);
                }
                ma.push(p, p - dist, len);
            }
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();
        char label[80];
        std::snprintf(label, sizeof(label), "fuzz_long_trial=%u_min=%u_n=%u", trial, min_l, n);
        check_case(label, src.data(), 0u, n, ma, nv, prices, min_l);
    }
}

// =============================================================================
// Test 11: bulatlz_zstd_adaptive_price_state parity with ZstdPriceModel & multi-block Pass 4 round-trip
// =============================================================================
static void verify_prices_equal_ref(const char* label,
                                    const bulatlz_opt_parser_zstd_prices& got,
                                    const lz::engine::ZstdPriceModel& ref,
                                    uint32_t min_l,
                                    uint32_t max_l) {
    bool ok = true;
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (got.lit_prices[b] != (ref.lit_price(static_cast<uint8_t>(b)) << 8)) {
            ok = false;
        }
    }
    for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        if (got.ll_prices[k] != (ref.ll_price(k) << 8)) {
            ok = false;
        }
        const int32_t exp_diff = (k < BULATLZ_OPT_ZSTD_MAX_LL)
                                     ? (static_cast<int32_t>(got.ll_prices[k + 1u])
                                        - static_cast<int32_t>(got.ll_prices[k]))
                                     : 0;
        if (got.diff_ll[k] != exp_diff) {
            ok = false;
        }
    }
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
        const uint32_t k      = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        const uint32_t packed = (len <= BULATLZ_OPT_ZSTD_MAX_LEN)
                                    ? got.ml_packed[bulatlz_opt_parser_dp_slot(k)]
                                    : got.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN];
        const uint32_t exp    = (len < min_l || len > max_l)
                                    ? (BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED | k)
                                    : ((ref.len_price(len) << 8) | k);
        if (packed != exp) {
            ok = false;
        }
    }
    for (uint32_t c = 2u; c < 32u; ++c) {
        const uint32_t dist = (c == 2u) ? 1u : ((1u << c) - 3u);
        if (got.of_prices_lz[63u - c] != static_cast<uint16_t>(ref.dist_price(dist))) {
            ok = false;
        }
    }
    if (got.of_prices_lz[31u] != got.of_prices_lz[32u]) {
        ok = false;
    }
    if (!ok) {
        std::fprintf(stderr, "[FAIL] adaptive price parity mismatch (%s)\n", label);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

static void test_adaptive_prices_and_pass4_roundtrip() {
    // 11a. Bit-exact parity between bulatlz_zstd_adaptive_price_state and lz::engine::ZstdPriceModel across 6 blocks
    {
        constexpr uint32_t kMinL = 4u;
        constexpr uint32_t kMaxL = 258u;
        bulatlz_opt_parser_zstd_prices got{};
        bulatlz_zstd_adaptive_price_state adapt{};
        bulatlz_zstd_adaptive_price_init(&adapt, &got, kMinL, kMaxL);

        lz::engine::ZstdPriceModel ref;
        ref.init(kMinL, kMaxL, 2.0);
        verify_prices_equal_ref("adapt_block0", got, ref, kMinL, kMaxL);

        auto feed_block = [&](const char* label,
                              const std::vector<uint8_t>& blk,
                              const std::vector<bzs_sequence>& seqs,
                              uint32_t last_lits) {
            ref.begin_block(blk.data(), static_cast<uint32_t>(blk.size()));
            size_t pos = 0u;
            for (const bzs_sequence& s : seqs) {
                for (uint32_t j = 0u; j < s.lit_len; ++j) {
                    ref.on_literal(blk[pos++]);
                }
                ref.on_match(s.match_len, s.offset);
                pos += s.match_len;
            }
            for (uint32_t j = 0u; j < last_lits; ++j) {
                ref.on_literal(blk[pos++]);
            }
            assert(pos == blk.size());
            ref.end_block(false);

            bulatlz_zstd_adaptive_price_update_from_block(&adapt, &got, blk.data(), seqs.data(), seqs.size(), last_lits);
            verify_prices_equal_ref(label, got, ref, kMinL, kMaxL);
        };

        // Block 1: skewed text with matches and varied litlen (including > 64)
        // plus enabled match lengths 257 and 258.
        {
            std::vector<uint8_t> blk(700u, 'e');
            for (size_t i = 0; i < blk.size(); i += 5u) blk[i] = 'a';
            std::vector<bzs_sequence> seqs = {
                {80u, 4u, 1u},
                {0u, 34u, 5u},
                {12u, 17u, 200u},
                {1u, 8u, 1500u},
                {2u, 257u, 300u},
                {1u, 258u, 301u}
            };
            feed_block("adapt_text_block", blk, seqs, 700u - (80u + 4u + 34u + 12u + 17u + 1u + 8u + 2u + 257u + 1u + 258u));
        }
        // Block 2: 0-match literal-only compressible block
        {
            std::vector<uint8_t> blk(256u, 'Z');
            feed_block("adapt_zero_match_rle", blk, {}, 256u);
        }
        // Block 3: uniform random block (triggers Raw Literals 8-bit fallback in both models!)
        {
            std::vector<uint8_t> blk(1024u);
            for (size_t i = 0; i < blk.size(); ++i) {
                blk[i] = static_cast<uint8_t>(i & 0xFFu);
            }
            feed_block("adapt_raw_lit_fallback", blk, {}, 1024u);
            // Verify fallback actually activated (all lit prices == 8 * 256 << 8)
            for (uint32_t b = 0u; b < 256u; ++b) {
                assert(got.lit_prices[b] == ((8u * BULATLZ_OPT_PARSER_BIT_SCALE) << 8));
            }
            ++g_pass;
        }
        // Block 4: 1-byte block
        {
            std::vector<uint8_t> blk = {'Q'};
            feed_block("adapt_1byte_block", blk, {}, 1u);
        }
        // Block 5: match-heavy block with large offsets
        {
            std::vector<uint8_t> blk(512u, 'x');
            std::vector<bzs_sequence> seqs;
            uint32_t used = 0u;
            for (uint32_t i = 0u; i < 12u; ++i) {
                const uint32_t ll  = (i & 3u);
                const uint32_t ml  = 4u + (i % 31u);
                const uint32_t off = (1u << (2u + (i % 20u)));
                seqs.push_back(bzs_sequence{ll, ml, off});
                used += ll + ml;
            }
            feed_block("adapt_match_heavy", blk, seqs, 512u - used);
        }
    }

    // 11b. Multi-block Pass 4 adaptive pricing vs static Block 0 pricing on biased structured data
    {
        constexpr uint32_t kSize    = 160u * 1024u;
        constexpr uint32_t kBlkSize = 16u * 1024u;
        constexpr uint32_t kDict    = 65536u;
        constexpr uint32_t kHb      = 11u;
        constexpr uint32_t kN       = 4u;
        constexpr uint32_t kW       = 8u;
        constexpr uint32_t kM       = 32u;
        constexpr uint32_t kMaxLen  = 258u;
        constexpr uint32_t kOverrun = kMaxLen + 128u;

        // Strongly skewed 4-symbol alphabet + structured repeats so adaptive prices significantly beat static Block 0
        std::vector<uint8_t> buf(kSize + kOverrun);
        XorShift64 rng(0x1122334455667788ULL);
        static constexpr uint8_t kAlpha[8] = {'A', 'A', 'A', 'A', 'B', 'B', 'C', 'D'};
        const char* motifs[4] = {
            "AAABAAACAAAD",
            "AAAABBBBAAAACCCC",
            "ABACABADABACABAE",
            "AAAAAAAAABBBBBBB"
        };
        uint32_t w = 0u;
        while (w < kSize) {
            if ((rng.u32() % 5u) == 0u) {
                const char* m  = motifs[rng.range(4u)];
                const size_t l = std::strlen(m);
                const size_t c = std::min<size_t>(l, kSize - w);
                std::memcpy(buf.data() + w, m, c);
                w += static_cast<uint32_t>(c);
            } else {
                buf[w++] = kAlpha[rng.u32() & 7u];
            }
        }
        for (uint32_t i = kSize; i < kSize + kOverrun; ++i) {
            buf[i] = static_cast<uint8_t>(i * 37u);
        }

        TestAlignedBuf lut(4096u);
        bulatlz_build_pass1_lut(lut.u8());
        TestAlignedBuf candidates(2u * BULATLZ_CAND_STRIDE_BYTES + 64u);
        candidates.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = std::numeric_limits<uint32_t>::max();
        TestAlignedBuf matches(3u * BULATLZ_OUT_STRIDE_BYTES + 64u);

        auto run_e2e = [&](const KernelEntry& ke, bool adaptive) -> std::pair<uint64_t, std::vector<uint8_t>> {
            const uint32_t limit     = kSize - kM;
            const uint32_t shift     = 32u - kHb - 3u;
            const size_t table_bytes = (size_t{1} << kHb) * 8u * kW;
            TestAlignedBuf hashtable(table_bytes);

            bulatlz_opt_parser_zstd_prices prices{};
            bulatlz_zstd_adaptive_price_state adapt{};
            if (adaptive) {
                bulatlz_zstd_adaptive_price_init(&adapt, &prices, kN, kMaxLen);
            } else {
                bulatlz_init_zstd_default_prices(&prices, kN, kMaxLen);
            }

            std::vector<uint8_t> dst(bzs_compress_bound(kSize, kBlkSize));
            const uint32_t wlog = bulatlz_zstd_window_log(kDict, kBlkSize, kSize);
            lz::engine::ZstdBlockEncoder encoder;
            assert(encoder.init_frame(wlog, kN, kSize, /*validate_sequences=*/true));
            size_t dst_pos = 0u;

            uint32_t* const out_cur   = matches.u32();
            uint32_t* const out_match = matches.u32() + BULATLZ_OUT_STRIDE_U32;
            uint32_t* const out_len   = matches.u32() + 2u * BULATLZ_OUT_STRIDE_U32;

            bulatlz_opt_parser_zstd_ctx c3{};
            TestZstdLongBuf c3_long;
            c3.src       = buf.data();
            c3.match_cur = out_cur;
            c3.match_pos = out_match;
            c3.match_len = out_len;
            c3.prices    = &prices;

            std::vector<uint16_t> flags(kBlkSize + 1u);
            TestMatchBuf blk_matches;
            TestZstdSeqBuf block_seqs;
            uint64_t total_cost = 0u, total_lits = 0u, total_mats = 0u;
            uint32_t block_start    = 0u;
            uint32_t parsed_pos     = 0u;
            uint32_t next_block_end = std::min<uint32_t>(kBlkSize, kSize);
            c3_long.init(c3, block_start, next_block_end);

            auto finish_block = [&](uint64_t block_cost) {
                total_cost += block_cost;
                const uint32_t block_len  = next_block_end - block_start;
                const bool     is_final   = (next_block_end == kSize);
                flags[block_len]          = static_cast<uint16_t>(c3.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                const uint32_t cost_M     = c3.dp_M_cur >> 8;
                const uint32_t cost_L     = (c3.dp_L - prices.ll_prices[c3.litlen]) >> 8;
                const bool     end_in_lit = (cost_L < cost_M);

                uint32_t last_lits = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block(
                    flags.data(), block_start, block_len, end_in_lit,
                    blk_matches.cur_data(), blk_matches.pos_data(),
                    blk_matches.len_data(), blk_matches.size(),
                    &prices, &block_seqs.buf, &last_lits, &total_lits, &total_mats);
                assert(tb_ok);
                (void)tb_ok;

                // Exact cost invariant must hold on EVERY block even after adaptive price updates!
                const uint64_t tb_cost = score_zstd_sequences(buf.data() + block_start, block_len,
                                                              block_seqs.buf.data, block_seqs.buf.size,
                                                              last_lits, prices);
                assert(tb_cost == block_cost);

                const size_t written = encoder.encode_block_to(
                    dst.data() + dst_pos, dst.size() - dst_pos,
                    buf.data() + block_start, block_len,
                    block_seqs.buf.data, block_seqs.buf.size,
                    last_lits, is_final);
                assert(written > 0u && !encoder.has_error());
                dst_pos += written;

                if (adaptive && !is_final) {
                    bulatlz_zstd_adaptive_price_update_from_block(
                        &adapt, &prices, buf.data() + block_start,
                        block_seqs.buf.data, block_seqs.buf.size, last_lits);
                }
                blk_matches.clear();
                if (parsed_pos < kSize) {
                    block_start    = parsed_pos;
                    next_block_end = std::min<uint32_t>(parsed_pos + kBlkSize, kSize);
                    c3_long.init(c3, block_start, next_block_end);
                }
            };

            uint32_t cur = 1u;
            while (cur < limit) {
                uint32_t batch_end = std::min<uint32_t>(cur + BULATLZ_BATCH_POSITIONS, limit);
                if (cur < kDict && batch_end > kDict) batch_end = kDict;
                if (batch_end > next_block_end) batch_end = next_block_end;

                bulatlz_pass1_ctx c1{};
                c1.src      = buf.data();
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

                size_t nout = 0u;
                if (n > 0u) {
                    std::memset(candidates.u32() + n, 0, BULATLZ_PREFETCH_CANDIDATES * sizeof(uint32_t));
                    bulatlz_pass2_ctx c2{};
                    c2.src           = buf.data();
                    c2.cand          = candidates.u32();
                    c2.out           = matches.u32();
                    c2.ncand         = static_cast<uint32_t>(n);
                    c2.end           = kSize;
                    c2.max_match_len = kMaxLen;
                    c2.min_match_len = kN;
                    nout             = bulatlz_asm_opt_mf_pass2_m32_avx2(&c2);
                    if (nout > 0u) {
                        blk_matches.append(out_cur, out_match, out_len, nout);
                    }
                }

                bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
                c3.pos_start  = parsed_pos;
                c3.pos_end    = cur;
                c3.match_idx  = 0u;
                c3.best_flags = flags.data() + (parsed_pos - block_start);
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = cur;
                if (parsed_pos == next_block_end) {
                    finish_block(bc);
                }
            }

            if (parsed_pos < kSize) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                while (parsed_pos < kSize) {
                    c3.pos_start  = parsed_pos;
                    c3.pos_end    = next_block_end;
                    c3.match_idx  = 0u;
                    c3.best_flags = flags.data() + (parsed_pos - block_start);
                    const uint64_t bc = ke.fn(&c3);
                    parsed_pos        = next_block_end;
                    finish_block(bc);
                }
            }

            dst.resize(dst_pos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            std::vector<uint8_t> decoded(kSize);
            const size_t dec_sz = ZSTD_decompress(decoded.data(), decoded.size(), dst.data(), dst.size());
            assert(!ZSTD_isError(dec_sz) && dec_sz == kSize);
            assert(std::memcmp(decoded.data(), buf.data(), kSize) == 0);
#endif
            return {total_cost, std::move(dst)};
        };

        const auto static_k3 = run_e2e(kKernels[0], false);
        const auto adapt_k3  = run_e2e(kKernels[0], true);
        const auto adapt_k4  = run_e2e(kKernels[1], true);
        const auto adapt_k5  = run_e2e(kKernels[2], true);

        // Adaptive pricing must strictly improve compressed size on skewed multi-block data
        assert(adapt_k3.second.size() < static_k3.second.size());
        // k3 == k4 == k5 bit-exactness across adaptive multi-block Pass 4
        assert(adapt_k4.first == adapt_k3.first && adapt_k4.second == adapt_k3.second);
        assert(adapt_k5.first == adapt_k3.first && adapt_k5.second == adapt_k3.second);
        g_pass += 4;
    }
}

// =============================================================================
// Isolated microbenchmark (`--bench`)
// =============================================================================
static void run_bench() {
    constexpr uint32_t N     = 1024u * 1024u;
    constexpr uint32_t iters = 20u;

    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 4u, 256u);

    XorShift64 rng(0xDEADBEEFCAFEBABEULL);
    std::vector<uint8_t> src(N);
    for (uint32_t i = 0; i < N; ++i) {
        src[i] = static_cast<uint8_t>(rng.u32());
    }
    MatchArrays ma;
    for (uint32_t p = 32u; p < N; ++p) {
        const uint32_t r = rng.u32() % 100u;
        uint32_t cnt     = 0u;
        if (r < 45u) cnt = 0u;
        else if (r < 75u) cnt = 1u;
        else if (r < 92u) cnt = 2u;
        else if (r < 98u) cnt = 3u;
        else cnt = 4u;
        for (uint32_t m = 0; m < cnt; ++m) {
            const uint32_t dist = 1u + (rng.u32() % std::min<uint32_t>(p, 32768u));
            const uint32_t len  = 4u + m * 5u + (rng.u32() % 8u);
            ma.push(p, p - dist, len);
        }
    }
    ma.append_sentinels();
    std::vector<uint16_t> flags(N + 1u);

    std::printf("Isolated AVX2 Zstd Pass 3 microbench (%u pos, %zu matches, %u iters):\n",
                N, ma.cur.size() - BULATLZ_OPT_PARSER_SENTINEL_PAD, iters);
    for (const KernelEntry& ke : kKernels) {
        uint64_t sink = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        TestZstdLongBuf bench_long;
        bench_long.data.assign(static_cast<size_t>(N) + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN, BULATLZ_OPT_PARSER_INF32);
        for (uint32_t it = 0; it < iters; ++it) {
            bulatlz_opt_parser_zstd_ctx ctx{};
            ctx.src        = src.data();
            ctx.match_cur  = ma.cur.data();
            ctx.match_pos  = ma.pos.data();
            ctx.match_len  = ma.len.data();
            ctx.prices     = &prices;
            ctx.pos_start  = 0u;
            ctx.pos_end    = N;
            ctx.match_idx  = 0u;
            ctx.best_flags = flags.data();
            bench_long.rebind(ctx, 0u);
            bulatlz_reset_opt_parser_zstd_block(&ctx);
            sink ^= ke.fn(&ctx);
        }
        const auto   t1    = std::chrono::steady_clock::now();
        const double sec   = std::chrono::duration<double>(t1 - t0).count();
        const double total = static_cast<double>(N) * static_cast<double>(iters);
        const double mbs   = total / 1000000.0 / sec;
        const double ns    = sec * 1e9 / total;
        std::printf("  %-4s: %.2f MB/s  (%.2f ns/pos)  [sink=%llu]\n",
                    ke.name, mbs, ns, static_cast<unsigned long long>(sink));
    }
}

void test_fixed_point_log2() {
    // 1. Exact values at all powers of 2 and monotonicity across boundaries
    for (uint32_t p = 0u; p < 64u; ++p) {
        const uint64_t pow2 = 1ULL << p;
        assert(bulatlz_log2_q15(pow2) == (p << 15));
        if (pow2 > 1u) {
            assert(bulatlz_log2_q15(pow2 - 1u) <= bulatlz_log2_q15(pow2));
        }
        if (pow2 < std::numeric_limits<uint64_t>::max()) {
            assert(bulatlz_log2_q15(pow2) <= bulatlz_log2_q15(pow2 + 1u));
        }
    }
    assert(bulatlz_log2_q15(std::numeric_limits<uint64_t>::max()) == (64u << 15));
    assert(bulatlz_log2_q15(std::numeric_limits<uint64_t>::max() - 1u)
           <= bulatlz_log2_q15(std::numeric_limits<uint64_t>::max()));

    // 2. Global monotonicity on [1..4096]
    uint32_t prev_q15 = 0u;
    for (uint64_t x = 1u; x <= 4096u; ++x) {
        const uint32_t cur_q15 = bulatlz_log2_q15(x);
        assert(cur_q15 >= prev_q15);
        prev_q15 = cur_q15;
    }

    // 3. Edge cases for bulatlz_log2_ratio_q8
    assert(bulatlz_log2_ratio_q8(0u, 0u) == 0u);
    assert(bulatlz_log2_ratio_q8(100u, 0u) == 0u);
    assert(bulatlz_log2_ratio_q8(0u, 100u) == 0u);
    assert(bulatlz_log2_ratio_q8(50u, 100u) == 0u);
    assert(bulatlz_log2_ratio_q8(100u, 100u) == 0u);

    // 4. Exactness whenever num / den is an exact power of 2 (even for non-power-of-2 den)
    const uint64_t dens[] = {1u, 3u, 5u, 7u, 13u, 255u, 1023u, 1000003u};
    for (uint64_t den : dens) {
        for (uint32_t k = 0u; k <= 20u; ++k) {
            const uint64_t num = den << k;
            assert(bulatlz_log2_ratio_q8(num, den) == (k << 8));
        }
    }

    // 5. Accuracy against double std::log2: <= 1 Q8 unit (1/256 bit) over dense small and random 64-bit inputs
    for (uint64_t den = 1u; den <= 128u; ++den) {
        for (uint64_t num = den; num <= den + 512u; ++num) {
            const uint32_t got = bulatlz_log2_ratio_q8(num, den);
            const double   ref = std::log2(static_cast<double>(num) / static_cast<double>(den)) * 256.0;
            const uint32_t exp = static_cast<uint32_t>(ref + 0.5);
            const uint32_t err = (got > exp) ? (got - exp) : (exp - got);
            assert(err <= 1u);
        }
    }

    XorShift64 rng(0xCAFEBABE12345678ULL);
    for (uint32_t i = 0u; i < 10000u; ++i) {
        const uint32_t shift_d = static_cast<uint32_t>(rng.u32() % 48u);
        const uint32_t shift_n = shift_d + static_cast<uint32_t>(rng.u32() % (63u - shift_d));
        const uint64_t den     = (rng.next() & ((1ULL << shift_d) - 1u)) | (1ULL << shift_d);
        const uint64_t num     = (rng.next() & ((1ULL << shift_n) - 1u)) | (1ULL << shift_n);
        if (num <= den) {
            continue;
        }
        const uint32_t got = bulatlz_log2_ratio_q8(num, den);
        const double   ref = std::log2(static_cast<double>(num) / static_cast<double>(den)) * 256.0;
        const uint32_t exp = static_cast<uint32_t>(ref + 0.5);
        const uint32_t err = (got > exp) ? (got - exp) : (exp - got);
        assert(err <= 1u);
    }
    ++g_pass;
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        }
    }

    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("test-opt-parser-zstd-asm: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }

    if (do_bench) {
        run_bench();
        return 0;
    }

    test_fixed_point_log2();
    test_default_prices_and_of_codes();
    test_sizes_and_parity();
    test_match_counts_per_position();
    test_match_lengths();
    test_all_offset_codes();
    test_negative_diff_ll_and_clamping();
    test_renormalization_and_streaming();
    test_two_state_strictly_beats_one_state();
    test_end_to_end_pass1_pass2_traceback_roundtrip();
    test_random_fuzz();
    test_adaptive_prices_and_pass4_roundtrip();

    std::printf("test-opt-parser-zstd-asm: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
