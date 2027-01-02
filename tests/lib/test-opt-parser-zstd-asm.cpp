// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 Zstd 2-state Optimal Parser (Pass 3 & Pass 4) NASM kernel verification (--verify) and benchmark (--bench).
// Layout: bit-exact C++17 mirror + 64-bit math 2-state DP reference (incl. greedy >34 long matches), followed by:
//   - test_default_prices_and_of_codes            : Zstd default LL/ML/OF & ml_code_prices[0..52], inv_m layout, flags/ABI (256 B ctx, 104 B tb, 12 B long_match) & offset codes
//   - test_sizes_and_parity                       : DP sizes, first_match[], pos_cur & scalar/ASM bit-exact parity (incl. empty calls)
//   - test_match_counts_per_position              : K=2/3/4/5 match count edge cases per position & .slow_* (>K) long-match triggers
//   - test_match_lengths                          : min..34 boundaries & greedy long matches (>34 up to 131072: even/odd/tail, tie-break, block_end clamp, ml_code_prices, in-slice vs exit, 118-entry stretch)
//   - test_all_offset_codes                       : full Zstd offset code table coverage
//   - test_negative_diff_ll_and_clamping          : negative diff_ll clamping invariants & bit-7 LIT_FROM_M flags
//   - test_renormalization_and_streaming          : 16-bit cost renormalization, OUT_STRIDE (65600B) limits, local out_offset & uint16_t first_match, multi-chunk streaming (incl. long jumps)
//   - test_two_state_strictly_beats_one_state     : proves 2-state DP beats 1-state on literal-run transitions
//   - test_end_to_end_pass1_pass2_traceback_roundtrip: Pass 1..3 + long matches + ASM vs C traceback parity + ZstdBlockEncoder round-trip
//   - test_random_fuzz                            : randomized differential fuzzing (incl. long matches) against 64-bit DP & ASM traceback
//   - test_adaptive_prices_and_pass4_roundtrip    : Pass 4 adaptive FSE/HUF prices (incl. ml_code_prices), long matches, ASM traceback parity & libzstd round-trip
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

struct KernelEntry {
    const char*           name;
    uint32_t              K;
    bulatlz_opt_parser_zstd_kernel_fn fn;
};

static constexpr KernelEntry kKernels[] = {
    {"k2", 2u, &bulatlz_asm_opt_parser_zstd_k2_avx2},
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
    size_t          match_off = 0u;
    size_t          nmatches  = 0u;
    StridedMatchBuf buf;
};

static inline const uint32_t* matches_virt_ptr(const uint32_t* base, uint32_t match_base) noexcept {
    return reinterpret_cast<const uint32_t*>(
        reinterpret_cast<uintptr_t>(base) - static_cast<uintptr_t>(match_base) * sizeof(uint32_t));
}

static inline uint32_t load_match_u32(const uint32_t* base, size_t plane_bytes, uint32_t idx) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base) + plane_bytes
                         + static_cast<uintptr_t>(idx) * sizeof(uint32_t);
    uint32_t v = 0u;
    std::memcpy(&v, reinterpret_cast<const void*>(addr), sizeof(v));
    return v;
}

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
        b.match_off = mi;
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
        b.match_off = mi;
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

static bool check_zstd_inv_m(const bulatlz_opt_parser_zstd_prices& prices) noexcept {
    for (uint32_t i = 0u; i < BULATLZ_OPT_PARSER_INV_M_LEAD * 16u; ++i) {
        if (prices.inv_m[i] != 0xFFFFu) {
            return false;
        }
    }
    for (uint32_t L = 0u; L <= BULATLZ_OPT_ZSTD_MAX_LEN; ++L) {
        const uint16_t* const r0 = prices.inv_m + static_cast<size_t>(L + BULATLZ_OPT_PARSER_INV_M_LEAD) * 16u;
        const uint16_t* const r1 = prices.inv_m + static_cast<size_t>(L) * 16u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (r0[j]      != ((3u + j <= L) ? 0x0000u : 0xFFFFu) ||
                r0[j + 8u] != ((19u + j <= L) ? 0x0000u : 0xFFFFu) ||
                r1[j]      != ((11u + j <= L) ? 0x0000u : 0xFFFFu) ||
                r1[j + 8u] != ((27u + j <= L) ? 0x0000u : 0xFFFFu)) {
                return false;
            }
        }
    }
    return true;
}

// =============================================================================
// 1. Bit-exact C++17 reference mirroring `opt-parser-zstd.asm`
// =============================================================================
static void renorm_zstd_ref(bulatlz_opt_parser_zstd_ctx& ctx) noexcept {
    uint32_t min_true = BULATLZ_OPT_PARSER_INF32;
    for (uint32_t i = 0; i < 32u; ++i) {
        min_true = std::min(min_true, ctx.dp[i]);
    }
    min_true = std::min(min_true, ctx.dp_M_cur);
    min_true = std::min(min_true, ctx.dp_M_p1);
    const uint32_t true_L = ctx.dp_L - ctx.prices->ll_prices[ctx.litlen];
    min_true = std::min(min_true, true_L);

    const uint32_t min_aligned = min_true & ~31u;
    ctx.cost_base += static_cast<uint64_t>(min_aligned >> 5);
    ctx.dp_M_cur  -= min_aligned;
    ctx.dp_M_p1   -= min_aligned;
    ctx.dp_L      -= min_aligned;
    for (uint32_t i = 0; i < 32u; ++i) {
        if (ctx.dp[i] != BULATLZ_OPT_PARSER_INF32) {
            ctx.dp[i] -= min_aligned;
        }
    }
}

static uint64_t zstd_ctx_end_cost(const bulatlz_opt_parser_zstd_ctx& ctx) noexcept {
    const uint32_t cost_M = ctx.dp_M_cur >> 5;
    const uint32_t cost_L = (ctx.dp_L - ctx.prices->ll_prices[ctx.litlen]) >> 5;
    return ctx.cost_base + static_cast<uint64_t>(std::min(cost_M, cost_L));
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
    assert(len >= BULATLZ_OPT_ZSTD_MIN_LEN);
    const uint32_t ml_base = len - BULATLZ_OPT_ZSTD_MIN_LEN;
    if (ml_base < 128u) {
        return kSmall[ml_base];
    }
    const uint32_t code = (31u - bulatlz_clz32(ml_base)) + 36u;
    return (code < BULATLZ_ZSTD_NUM_ML_CODES - 1u) ? code : (BULATLZ_ZSTD_NUM_ML_CODES - 1u);
}

static uint64_t opt_parser_zstd_ref_exact(bulatlz_opt_parser_zstd_ctx* ctx) noexcept {
    assert(ctx != nullptr && ctx->prices != nullptr);
    if (ctx->pos_start >= ctx->pos_end) {
        ctx->pos_cur = ctx->pos_start;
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
        const uint32_t chunk_end = (end - pos > BULATLZ_OPT_PARSER_RENORM_CHUNK)
                                       ? (pos + BULATLZ_OPT_PARSER_RENORM_CHUNK)
                                       : end;
        bool jumped = false;
        for (; pos < chunk_end; ++pos) {
            if (ctx->first_match != nullptr) {
                ctx->first_match[pos - ctx->pos_start] = static_cast<uint16_t>(idx);
            }

            // Check if any match at pos exceeds OPT_ZSTD_MAX_LEN (34)
            bool has_long = false;
            for (uint32_t scan = idx; load_match_u32(ctx->matches, 0u, scan) == pos; ++scan) {
                if (load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, scan) > BULATLZ_OPT_ZSTD_MAX_LEN) {
                    has_long = true;
                    break;
                }
            }

            if (has_long) {
                const uint32_t dp_M_raw       = dp_M_cur;
                const uint32_t dp_M_cost      = dp_M_raw & ~31u;
                const uint32_t base_M         = dp_M_cost + ctx->prices->ll_prices[0];
                const bool     match_from_lit = (dp_L < base_M);
                const uint32_t v_base         = match_from_lit ? dp_L : base_M;
                if (ctx->best_flags != nullptr) {
                    ctx->best_flags[pos - ctx->pos_start] = static_cast<uint8_t>(
                        (dp_M_raw & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK)
                        | (match_from_lit ? BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L : 0u));
                }
                ctx->cost_base += static_cast<uint64_t>(v_base >> 5);

                assert(ctx->block_end >= pos + BULATLZ_OPT_ZSTD_MAX_LEN + 1u);
                const uint32_t max_len_rem   = ctx->block_end - pos;
                uint32_t       best_len      = 0u;
                uint32_t       best_dist     = 0u;
                uint32_t       best_of_price = 0x10000u;
                while (load_match_u32(ctx->matches, 0u, idx) == pos) {
                    const uint32_t clen = std::min<uint32_t>(
                        load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, idx), max_len_rem);
                    if (clen >= best_len) {
                        const uint32_t cdist = pos - load_match_u32(ctx->matches, BULATLZ_OUT_STRIDE_BYTES, idx);
                        const uint32_t cof   = ctx->prices->of_prices_lz[bulatlz_zstd_of_lz_index(cdist)];
                        if (clen > best_len || cof < best_of_price) {
                            best_len      = clen;
                            best_dist     = cdist;
                            best_of_price = cof;
                        }
                    }
                    ++idx;
                }
                const uint32_t ml_c = zstd_ml_code_ref(best_len);
                ctx->cost_base     += static_cast<uint64_t>(ctx->prices->ml_code_prices[ml_c]) + best_of_price;

                const uint32_t q = pos + best_len;
                assert(ctx->long_matches != nullptr);
                ctx->long_matches[ctx->long_match_count++] =
                    bulatlz_opt_zstd_long_match{q - ctx->stretch_start, best_len, best_dist};

                while (load_match_u32(ctx->matches, 0u, idx) < q) {
                    ++idx;
                }

                dp_M_cur  = 0u;
                dp_M_p1   = BULATLZ_OPT_ZSTD_INF_STATE;
                dp_L      = BULATLZ_OPT_ZSTD_INF_STATE;
                litlen    = 0u;
                lin_dp[0] = BULATLZ_OPT_ZSTD_INF_STATE;
                for (uint32_t o = 1u; o < 32u; ++o) {
                    lin_dp[o] = BULATLZ_OPT_PARSER_INF32;
                }

                if (q >= end) {
                    ctx->dp_M_cur  = dp_M_cur;
                    ctx->dp_M_p1   = dp_M_p1;
                    ctx->dp_L      = dp_L;
                    ctx->litlen    = litlen;
                    ctx->match_idx = idx;
                    ctx->pos_cur   = q;
                    for (uint32_t o = 0; o < 32u; ++o) {
                        ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o];
                    }
                    return ctx->cost_base;
                }
                pos    = q;
                jumped = true;
                break;
            }

            uint16_t d16[32];
            std::fill_n(d16, 32u, uint16_t{0xFFFFu});

            while (load_match_u32(ctx->matches, 0u, idx) == pos) {
                const uint32_t dist = pos - load_match_u32(ctx->matches, BULATLZ_OUT_STRIDE_BYTES, idx);
                const uint32_t lz   = bulatlz_zstd_of_lz_index(dist);
                const uint16_t of16 = ctx->prices->of_prices_lz[lz];
                const uint32_t mlen = load_match_u32(ctx->matches, 2u * BULATLZ_OUT_STRIDE_BYTES, idx);
                for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= mlen; ++len) {
                    const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
                    d16[k] = std::min(d16[k], of16);
                }
                ++idx;
            }

            const uint32_t dp_M_raw  = dp_M_cur;
            const uint32_t dp_M_cost = dp_M_raw & ~31u;
            const uint32_t dp_M_p2   = lin_dp[0];

            // Match base cost and match_from_lit (bit 5)
            const uint32_t base_M         = dp_M_cost + ctx->prices->ll_prices[0];
            const bool     match_from_lit = (dp_L < base_M);
            const uint32_t v_base         = match_from_lit ? dp_L : base_M;

            // Scalar 2-state literal update and from_M (bit 7)
            const uint32_t cand_new = dp_M_cost + ctx->prices->ll_prices[1];
            const uint32_t cand_ext = dp_L + static_cast<uint32_t>(ctx->prices->diff_ll[litlen]);
            const uint32_t next_ll  = (litlen + 1u <= BULATLZ_OPT_ZSTD_MAX_LL) ? (litlen + 1u) : litlen;
            const bool     from_M   = (cand_new < cand_ext);
            const uint32_t new_dp_L = (from_M ? cand_new : cand_ext)
                                    + ctx->prices->lit_prices[ctx->src[pos]];
            const uint32_t new_ll   = from_M ? 1u : next_ll;

            if (ctx->best_flags != nullptr) {
                ctx->best_flags[pos - ctx->pos_start] = static_cast<uint8_t>(
                    (dp_M_raw & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK)
                    | (match_from_lit ? BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L : 0u)
                    | (from_M ? BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M : 0u));
            }

            uint32_t next_dp[32];
            for (uint32_t k = 0; k < 32u; ++k) {
                const uint32_t old_val  = (k + 1u < 32u) ? lin_dp[k + 1u] : BULATLZ_OPT_PARSER_INF32;
                const int32_t  signed_d = static_cast<int16_t>(d16[k]);
                const uint32_t of32     = (static_cast<uint32_t>(signed_d * 32)) & 0x1FFFFFFFu;
                const uint32_t c        = of32 + lin_ml_packed[k];
                next_dp[k]              = std::min(old_val, v_base + c);
            }

            dp_M_cur = dp_M_p1;
            dp_M_p1  = dp_M_p2;
            dp_L     = new_dp_L;
            litlen   = new_ll;
            std::memcpy(lin_dp, next_dp, sizeof(lin_dp));
        }

        if (jumped) {
            continue;
        }

        ctx->dp_M_cur = dp_M_cur;
        ctx->dp_M_p1  = dp_M_p1;
        ctx->dp_L     = dp_L;
        ctx->litlen   = litlen;
        for (uint32_t o = 0; o < 32u; ++o) {
            ctx->dp[bulatlz_opt_parser_dp_slot(o)] = lin_dp[o];
        }
        renorm_zstd_ref(*ctx);
        dp_M_cur = ctx->dp_M_cur;
        dp_M_p1  = ctx->dp_M_p1;
        dp_L     = ctx->dp_L;
        litlen   = ctx->litlen;
        for (uint32_t o = 0; o < 32u; ++o) {
            lin_dp[o] = ctx->dp[bulatlz_opt_parser_dp_slot(o)];
        }
    }

    ctx->match_idx = idx;
    ctx->pos_cur   = end;
    return zstd_ctx_end_cost(*ctx);
}

// =============================================================================
// 2. Independent 64-bit mathematical 2-state DP reference (with greedy >34 jump)
// =============================================================================
static uint64_t opt_parser_zstd_ref_u64(const uint8_t* src,
                                        uint32_t start,
                                        uint32_t end,
                                        const MatchArrays& ma,
                                        const bulatlz_opt_parser_zstd_prices& prices,
                                        uint32_t min_match_len,
                                        uint32_t block_end = 0u) {
    if (start >= end) {
        return 0u;
    }
    const uint32_t eff_block_end = (block_end >= end) ? block_end : end;
    constexpr uint64_t INF64     = std::numeric_limits<uint64_t>::max() / 4u;
    const uint32_t n             = end - start;
    std::vector<uint64_t> dp_M(static_cast<size_t>(n) + BULATLZ_OPT_ZSTD_MAX_LEN + 1u, INF64);
    std::vector<uint64_t> dp_L(static_cast<size_t>(n) + 1u, INF64);
    std::vector<uint32_t> litlen(static_cast<size_t>(n) + 1u, 0u);
    dp_M[0] = 0u;

    uint32_t ml_price[BULATLZ_OPT_ZSTD_MAX_LEN + 1]{};
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        ml_price[len] = prices.ml_packed[bulatlz_opt_parser_dp_slot(len - BULATLZ_OPT_ZSTD_MIN_LEN)] >> 5;
    }
    const uint32_t eff_min = std::max(min_match_len, BULATLZ_OPT_ZSTD_MIN_LEN);

    size_t idx = 0;
    while (idx < ma.cur.size() && ma.cur[idx] < start) {
        ++idx;
    }

    for (uint32_t pos = start; pos < end; ++pos) {
        const uint32_t off    = pos - start;
        const uint64_t m_cost = dp_M[off];
        const uint64_t l_cost = dp_L[off];
        const uint32_t cur_ll = litlen[off];

        const uint64_t base_M = (m_cost < INF64) ? (m_cost + (prices.ll_prices[0] >> 5)) : INF64;
        const uint64_t v_base = std::min(base_M, l_cost);

        bool has_long = false;
        for (size_t scan = idx; scan < ma.cur.size() && ma.cur[scan] == pos; ++scan) {
            if (ma.len[scan] > BULATLZ_OPT_ZSTD_MAX_LEN) {
                has_long = true;
                break;
            }
        }
        if (has_long) {
            const uint32_t max_rem = eff_block_end - pos;
            uint32_t best_len = 0u, best_of = 0x10000u;
            while (idx < ma.cur.size() && ma.cur[idx] == pos) {
                const uint32_t clen = std::min<uint32_t>(ma.len[idx], max_rem);
                if (clen >= best_len) {
                    const uint32_t cof = prices.of_prices_lz[bulatlz_zstd_of_lz_index(pos - ma.pos[idx])];
                    if (clen > best_len || cof < best_of) {
                        best_len = clen;
                        best_of  = cof;
                    }
                }
                ++idx;
            }
            const uint64_t q_cost = v_base + prices.ml_code_prices[zstd_ml_code_ref(best_len)] + best_of;
            const uint32_t q      = pos + best_len;
            while (idx < ma.cur.size() && ma.cur[idx] < q) {
                ++idx;
            }
            if (q >= end) {
                return q_cost;
            }
            const uint32_t qoff = q - start;
            for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LEN; ++k) {
                dp_M[qoff + k] = INF64;
            }
            dp_M[qoff]   = q_cost;
            dp_L[qoff]   = INF64;
            litlen[qoff] = 0u;
            pos          = q - 1u;
            continue;
        }

        // Matches starting at pos (<= 34, lengths >= eff_min)
        while (idx < ma.cur.size() && ma.cur[idx] == pos) {
            const uint32_t dist  = ma.cur[idx] - ma.pos[idx];
            const uint32_t lz    = bulatlz_zstd_of_lz_index(dist);
            const uint64_t dcost = v_base + static_cast<uint64_t>(prices.of_prices_lz[lz]);
            const uint32_t mlen  = ma.len[idx];
            for (uint32_t l = eff_min; l <= mlen; ++l) {
                const uint64_t c = dcost + static_cast<uint64_t>(ml_price[l]);
                if (c < dp_M[off + l]) {
                    dp_M[off + l] = c;
                }
            }
            ++idx;
        }

        // Literal edge pos -> pos + 1
        const uint64_t cand_new = (m_cost < INF64) ? (m_cost + (prices.ll_prices[1] >> 5)) : INF64;
        uint64_t cand_ext       = INF64;
        if (l_cost < INF64) {
            const int64_t diff = static_cast<int64_t>(prices.diff_ll[cur_ll] / 32);
            assert(static_cast<int64_t>(l_cost) + diff >= 0);
            cand_ext = static_cast<uint64_t>(static_cast<int64_t>(l_cost) + diff);
        }
        const bool from_M = (cand_new < cand_ext);
        dp_L[off + 1u]    = (from_M ? cand_new : cand_ext)
                          + static_cast<uint64_t>(prices.lit_prices[src[pos]] >> 5);
        litlen[off + 1u]  = from_M ? 1u : std::min<uint32_t>(cur_ll + 1u, BULATLZ_OPT_ZSTD_MAX_LL);
    }

    const uint64_t final_M = dp_M[n];
    const uint64_t final_L = dp_L[n] - static_cast<uint64_t>(prices.ll_prices[litlen[n]] >> 5);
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
            cost += static_cast<uint64_t>(prices.lit_prices[src_block[pos++]] >> 5);
        }
        const uint32_t ll_clamped = std::min<uint32_t>(s.lit_len, BULATLZ_OPT_ZSTD_MAX_LL);
        cost += static_cast<uint64_t>(prices.ll_prices[ll_clamped] >> 5);
        assert(s.match_len >= BULATLZ_OPT_ZSTD_MIN_LEN);
        if (s.match_len <= BULATLZ_OPT_ZSTD_MAX_LEN) {
            cost += static_cast<uint64_t>(
                prices.ml_packed[bulatlz_opt_parser_dp_slot(s.match_len - BULATLZ_OPT_ZSTD_MIN_LEN)] >> 5);
        } else {
            cost += static_cast<uint64_t>(prices.ml_code_prices[zstd_ml_code_ref(s.match_len)]);
        }
        cost += static_cast<uint64_t>(prices.of_prices_lz[bulatlz_zstd_of_lz_index(s.offset)]);
        pos += s.match_len;
    }
    for (uint32_t i = 0u; i < last_lit_len; ++i) {
        cost += static_cast<uint64_t>(prices.lit_prices[src_block[pos++]] >> 5);
    }
    assert(pos == block_len);
    return cost;
}

static int g_pass = 0;
static int g_fail = 0;

static void verify_asm_traceback_parity(const char* label,
                                        const uint8_t* best_flags_with_guard,
                                        const uint16_t* first_match,
                                        uint32_t block_start,
                                        uint32_t block_len,
                                        bool end_in_lit,
                                        const uint32_t* blk_cur,
                                        const uint32_t* blk_pos,
                                        const uint32_t* blk_len,
                                        const bulatlz_opt_parser_zstd_prices& prices,
                                        const bulatlz_zstd_seq_buf& ref_seqs,
                                        uint32_t ref_last_lits,
                                        uint64_t ref_lits,
                                        uint64_t ref_mats,
                                        const bulatlz_opt_zstd_long_match* long_matches = nullptr,
                                        uint32_t num_long_matches = 0u) {
    std::vector<bzs_sequence> asm_seqs(static_cast<size_t>(block_len) / 3u + 2u);
    bulatlz_traceback_zstd_ctx tb{};
    tb.best_flags       = best_flags_with_guard;
    tb.first_match      = first_match;
    tb.blk_cur          = blk_cur;
    tb.blk_pos          = blk_pos;
    tb.blk_len          = blk_len;
    tb.short_dist       = nullptr;
    tb.prices           = &prices;
    tb.out_seqs         = asm_seqs.data();
    tb.block_start      = block_start;
    tb.block_len        = block_len;
    tb.end_in_lit       = end_in_lit ? 1u : 0u;
    tb.long_matches     = long_matches;
    tb.num_long_matches = num_long_matches;

    const uint32_t nseq = bulatlz_asm_traceback_zstd_avx2(&tb);
    const bool seq_eq   = (nseq == ref_seqs.size)
                       && (tb.out_num_seqs == ref_seqs.size)
                       && (tb.out_last_lits == ref_last_lits)
                       && (static_cast<uint64_t>(tb.out_literals) == ref_lits)
                       && (static_cast<uint64_t>(tb.out_num_seqs) == ref_mats)
                       && (nseq == 0u || std::memcmp(asm_seqs.data(), ref_seqs.data, nseq * sizeof(bzs_sequence)) == 0);
    if (!seq_eq) {
        std::fprintf(stderr, "[FAIL] %s: ASM traceback mismatch (nseq=%u/%zu last_lits=%u/%u lits=%u/%llu)\n",
                     label, nseq, ref_seqs.size, tb.out_last_lits, ref_last_lits,
                     tb.out_literals, static_cast<unsigned long long>(ref_lits));
        std::abort();
    }
}

static void check_case(const char* label,
                       const uint8_t* src,
                       uint32_t start,
                       uint32_t end,
                       const MatchArrays& ma_with_sentinels,
                       size_t num_valid_matches,
                       const bulatlz_opt_parser_zstd_prices& prices,
                       uint32_t min_match_len,
                       bool check_u64 = true,
                       uint32_t block_end_arg = 0u) {
    const uint32_t n          = (end > start) ? (end - start) : 0u;
    const uint32_t block_end  = (block_end_arg >= end) ? block_end_arg : end;
    const size_t   lm_cap     = static_cast<size_t>(n) / 35u + 4u;
    const std::vector<StridedBatch> batches = build_strided_batches(start, end, ma_with_sentinels, num_valid_matches);
    std::vector<uint8_t>  ref_fl(n + 1u, 0x2Au);
    std::vector<uint16_t> ref_fm(n + 1u, 0xDEADu);
    std::vector<bulatlz_opt_zstd_long_match> ref_lm(lm_cap);

    bulatlz_opt_parser_zstd_ctx ref_ctx{};
    ref_ctx.src           = src;
    ref_ctx.prices        = &prices;
    ref_ctx.long_matches  = ref_lm.data();
    ref_ctx.stretch_start = start;
    ref_ctx.block_end     = block_end;
    bulatlz_reset_opt_parser_zstd_block(&ref_ctx);

    uint64_t ref_cost = 0u;
    uint32_t ref_pos  = start;
    for (const StridedBatch& b : batches) {
        if (n > 0u && ref_pos >= b.pos_end) {
            continue;
        }
        const uint32_t mbase = static_cast<uint32_t>(b.match_off);
        const uint32_t p0    = (ref_pos > b.pos_start) ? ref_pos : b.pos_start;
        uint32_t       mi    = mbase;
        while (mi < mbase + b.nmatches && ma_with_sentinels.cur[mi] < p0) {
            ++mi;
        }
        ref_ctx.matches     = matches_virt_ptr(b.buf.ptr(), mbase);
        ref_ctx.pos_start   = p0;
        ref_ctx.pos_end     = b.pos_end;
        ref_ctx.match_idx   = mi;
        ref_ctx.best_flags  = (n > 0u) ? (ref_fl.data() + (p0 - start)) : nullptr;
        ref_ctx.first_match = (n > 0u) ? (ref_fm.data() + (p0 - start)) : nullptr;
        ref_cost            = opt_parser_zstd_ref_exact(&ref_ctx);
        ref_pos             = ref_ctx.pos_cur;
    }

    if (check_u64) {
        MatchArrays plain;
        plain.cur.assign(ma_with_sentinels.cur.begin(),
                         ma_with_sentinels.cur.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.pos.assign(ma_with_sentinels.pos.begin(),
                         ma_with_sentinels.pos.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        plain.len.assign(ma_with_sentinels.len.begin(),
                         ma_with_sentinels.len.begin() + static_cast<ptrdiff_t>(num_valid_matches));
        const uint64_t u64_cost =
            opt_parser_zstd_ref_u64(src, start, end, plain, prices, min_match_len, block_end);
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
        std::vector<uint8_t>  asm_fl_raw(BULATLZ_BEST_DP_GUARD_PREFIX + n + 1u, 0x2Au);
        uint8_t* const        asm_fl = asm_fl_raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX;
        std::vector<uint16_t> asm_fm(n + 1u, 0xDEADu);
        std::vector<bulatlz_opt_zstd_long_match> asm_lm(lm_cap);
        bulatlz_opt_parser_zstd_ctx asm_ctx{};
        asm_ctx.src           = src;
        asm_ctx.prices        = &prices;
        asm_ctx.long_matches  = asm_lm.data();
        asm_ctx.stretch_start = start;
        asm_ctx.block_end     = block_end;
        bulatlz_reset_opt_parser_zstd_block(&asm_ctx);

        uint64_t asm_cost = 0u;
        uint32_t asm_pos  = start;
        for (const StridedBatch& b : batches) {
            if (n > 0u && asm_pos >= b.pos_end) {
                continue;
            }
            const uint32_t mbase = static_cast<uint32_t>(b.match_off);
            const uint32_t p0    = (asm_pos > b.pos_start) ? asm_pos : b.pos_start;
            uint32_t       mi    = mbase;
            while (mi < mbase + b.nmatches && ma_with_sentinels.cur[mi] < p0) {
                ++mi;
            }
            asm_ctx.matches     = matches_virt_ptr(b.buf.ptr(), mbase);
            asm_ctx.pos_start   = p0;
            asm_ctx.pos_end     = b.pos_end;
            asm_ctx.match_idx   = mi;
            asm_ctx.best_flags  = (n > 0u) ? (asm_fl + (p0 - start)) : nullptr;
            asm_ctx.first_match = (n > 0u) ? (asm_fm.data() + (p0 - start)) : nullptr;
            asm_cost            = call_kernel_checked(ke.fn, &asm_ctx);
            asm_pos             = asm_ctx.pos_cur;
        }

        const bool fl_ok = (n == 0u) || (std::memcmp(asm_fl, ref_fl.data(), n) == 0);
        const bool fm_ok = (n == 0u) || (std::memcmp(asm_fm.data(), ref_fm.data(), n * sizeof(uint16_t)) == 0);
        const bool lm_ok = (asm_ctx.long_match_count == ref_ctx.long_match_count)
                        && (asm_ctx.long_match_count == 0u
                            || std::memcmp(asm_lm.data(), ref_lm.data(),
                                           asm_ctx.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
        bool bit6_zero   = true;
        for (uint32_t i = 0u; i < n; ++i) {
            if ((asm_fl[i] & 0x40u) != 0u) {
                bit6_zero = false;
                break;
            }
        }
        const bool ok    = (asm_cost == ref_cost)
                        && (asm_ctx.cost_base == ref_ctx.cost_base)
                        && (asm_ctx.pos_cur == ref_ctx.pos_cur)
                        && (asm_ctx.match_idx == ref_ctx.match_idx)
                        && (asm_ctx.dp_M_cur == ref_ctx.dp_M_cur)
                        && (asm_ctx.dp_M_p1 == ref_ctx.dp_M_p1)
                        && (asm_ctx.dp_L == ref_ctx.dp_L)
                        && (asm_ctx.litlen == ref_ctx.litlen)
                        && (std::memcmp(asm_ctx.dp, ref_ctx.dp, sizeof(ref_ctx.dp)) == 0)
                        && fl_ok && fm_ok && lm_ok && bit6_zero;

        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] %s (%s): cost=%llu(ref %llu) base=%llu(ref %llu) pos=%u(ref %u) idx=%u(ref %u) "
                         "dpM=%08X/%08X(ref %08X/%08X) dpL=%08X(ref %08X) ll=%u(ref %u) lm=%u(ref %u) fl=%d fm=%d lm_eq=%d b6=%d\n",
                         label, ke.name,
                         static_cast<unsigned long long>(asm_cost),
                         static_cast<unsigned long long>(ref_cost),
                         static_cast<unsigned long long>(asm_ctx.cost_base),
                         static_cast<unsigned long long>(ref_ctx.cost_base),
                         asm_ctx.pos_cur, ref_ctx.pos_cur,
                         asm_ctx.match_idx, ref_ctx.match_idx,
                         asm_ctx.dp_M_cur, asm_ctx.dp_M_p1, ref_ctx.dp_M_cur, ref_ctx.dp_M_p1,
                         asm_ctx.dp_L, ref_ctx.dp_L,
                         asm_ctx.litlen, ref_ctx.litlen,
                         asm_ctx.long_match_count, ref_ctx.long_match_count,
                         fl_ok ? 1 : 0, fm_ok ? 1 : 0, lm_ok ? 1 : 0, bit6_zero ? 1 : 0);
            if (!fl_ok) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (asm_fl[i] != ref_fl[i]) {
                        std::fprintf(stderr, "       best_flags[%u]: asm=0x%02X ref=0x%02X\n",
                                     i, asm_fl[i], ref_fl[i]);
                        break;
                    }
                }
            }
            if (!fm_ok) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (asm_fm[i] != ref_fm[i]) {
                        std::fprintf(stderr, "       first_match[%u]: asm=%u ref=%u\n",
                                     i, asm_fm[i], ref_fm[i]);
                        break;
                    }
                }
            }
            ++g_fail;
        } else {
            // Also verify C and ASM traceback parity + cost invariant when n > 0 and matches are valid offsets
            if (n > 0u && start == 0u && check_u64) {
                const uint32_t final_len     = asm_ctx.pos_cur - start;
                const bool     ended_on_long = (asm_ctx.long_match_count > 0u
                                                && asm_lm[asm_ctx.long_match_count - 1u].end_rel == final_len);
                if (!ended_on_long) {
                    asm_fl[final_len] = static_cast<uint8_t>(asm_ctx.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                }
                const uint32_t cost_M     = asm_ctx.dp_M_cur >> 5;
                const uint32_t cost_L     = (asm_ctx.dp_L - prices.ll_prices[asm_ctx.litlen]) >> 5;
                const bool     end_in_lit = (!ended_on_long) && (cost_L < cost_M);
                TestZstdSeqBuf seqs;
                uint32_t last_lits = 0u;
                uint64_t lits = 0u, mats = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block_ex(
                    asm_fl, 0u, final_len, end_in_lit,
                    ma_with_sentinels.cur.data(),
                    ma_with_sentinels.pos.data(),
                    ma_with_sentinels.len.data(),
                    num_valid_matches, nullptr, &prices,
                    asm_lm.data(), asm_ctx.long_match_count,
                    &seqs.buf, &last_lits, &lits, &mats);
                assert(tb_ok);
                (void)tb_ok;
                verify_asm_traceback_parity(label, asm_fl, asm_fm.data(), 0u, final_len, end_in_lit,
                                            ma_with_sentinels.cur.data(),
                                            ma_with_sentinels.pos.data(),
                                            ma_with_sentinels.len.data(),
                                            prices, seqs.buf, last_lits, lits, mats,
                                            asm_lm.data(), asm_ctx.long_match_count);
                const uint64_t tb_cost = score_zstd_sequences(src, final_len, seqs.buf.data, seqs.buf.size, last_lits, prices);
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
    assert(BULATLZ_OPT_ZSTD_FLAG_LEN_MASK == 0x1Fu);
    assert(BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L == 0x20u);
    assert(BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M == 0x80u);
    assert(BULATLZ_BEST_DP_GUARD_PREFIX == 32u);
    assert(BULATLZ_OUT_STRIDE_BYTES == 65600u);
    assert(BULATLZ_OUT_STRIDE_U32 == 16400u);
    assert(BULATLZ_OPT_ZSTD_STRETCH_POS == 4096u);
    assert(BULATLZ_OPT_ZSTD_STRETCH_FLAG_CAP == 4131u);
    assert(BULATLZ_ZSTD_NUM_ML_CODES == 53u);
    assert(BULATLZ_OPT_ZSTD_LONG_MATCH_CAP == 128u);
    assert(BULATLZ_OPT_ZSTD_HT3_SKIP_WARMUP == 64u);
    assert(BULATLZ_STRETCH_MATCH_FLUSH_LIMIT == 12552u);
    assert(sizeof(bulatlz_opt_zstd_long_match) == 12u);
    assert(sizeof(bulatlz_opt_parser_zstd_prices) == 3840u);
    assert(sizeof(bulatlz_opt_parser_zstd_ctx) == 256u);
    assert(sizeof(bulatlz_traceback_zstd_ctx) == 104u);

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
            std::memset(&prices, 0xAA, sizeof(prices));
            bulatlz_init_zstd_default_prices(&prices, min_l, max_l);
            assert(check_zstd_inv_m(prices));

            for (uint32_t b = 0u; b < 256u; ++b) {
                assert((prices.lit_prices[b] >> 5) == ref_model.lit_price(static_cast<uint8_t>(b)));
                assert((prices.lit_prices[b] & 31u) == 0u);
            }
            for (uint32_t ll = 0u; ll <= BULATLZ_OPT_ZSTD_MAX_LL; ++ll) {
                assert((prices.ll_prices[ll] >> 5) == ref_model.ll_price(ll));
                assert((prices.ll_prices[ll] & 31u) == 0u);
            }
            for (uint32_t ll = 0u; ll < BULATLZ_OPT_ZSTD_MAX_LL; ++ll) {
                assert(prices.diff_ll[ll] ==
                       static_cast<int32_t>(prices.ll_prices[ll + 1u]) - static_cast<int32_t>(prices.ll_prices[ll]));
            }
            assert(prices.diff_ll[BULATLZ_OPT_ZSTD_MAX_LL] == 0);

            for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
                const uint32_t packed = prices.ml_packed[bulatlz_opt_parser_dp_slot(len - BULATLZ_OPT_ZSTD_MIN_LEN)];
                assert((packed & 31u) == len - BULATLZ_OPT_ZSTD_MIN_LEN);
                if (len < min_l || len > max_l) {
                    assert(packed == (BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | (len - BULATLZ_OPT_ZSTD_MIN_LEN)));
                } else {
                    assert((packed >> 5) == ref_model.len_price(len));
                    assert(prices.ml_code_prices[zstd_ml_code_ref(len)] == ref_model.len_price(len));
                }
            }
            static constexpr uint32_t kLongMlLens[] = {
                35u, 36u, 37u, 39u, 41u, 43u, 47u, 51u, 59u, 67u, 83u, 99u,
                130u, 131u, 258u, 259u, 514u, 515u, 1026u, 1027u, 2050u, 2051u,
                4098u, 4099u, 8194u, 8195u, 16386u, 16387u, 32770u, 32771u, 65538u, 65539u, 131072u
            };
            for (uint32_t len : kLongMlLens) {
                const uint32_t c = zstd_ml_code_ref(len);
                assert(c >= 32u && c < BULATLZ_ZSTD_NUM_ML_CODES);
                if (len <= max_l) {
                    assert(prices.ml_code_prices[c] == ref_model.len_price(len));
                }
            }
            for (uint32_t c = BULATLZ_ZSTD_NUM_ML_CODES; c < 64u; ++c) {
                assert(prices.ml_code_prices[c] == 0u);
            }
            for (uint32_t d : test_dists) {
                const uint32_t p = prices.of_prices_lz[bulatlz_zstd_of_lz_index(d)];
                assert(p == ref_model.dist_price(d));
            }
        }
    }
    {
        bulatlz_opt_parser_zstd_prices direct_inv{};
        std::memset(&direct_inv, 0x55, sizeof(direct_inv));
        bulatlz_init_opt_parser_zstd_inv_m(&direct_inv);
        assert(check_zstd_inv_m(direct_inv));

        // Verify bulatlz_reset_opt_parser_zstd_lit_cont (incl. litlen clamp > 128)
        bulatlz_init_zstd_default_prices(&direct_inv, 3u, 256u);
        for (uint32_t ll : {0u, 1u, 17u, 128u, 500u}) {
            bulatlz_opt_parser_zstd_ctx lctx{};
            lctx.cost_base = 999u;
            bulatlz_reset_opt_parser_zstd_lit_cont(&lctx, &direct_inv, ll);
            const uint32_t exp_ll = (ll <= BULATLZ_OPT_ZSTD_MAX_LL) ? ll : BULATLZ_OPT_ZSTD_MAX_LL;
            assert(lctx.cost_base == 0u && lctx.dp_M_cur == BULATLZ_OPT_ZSTD_INF_STATE
                   && lctx.dp_M_p1 == BULATLZ_OPT_ZSTD_INF_STATE && lctx.litlen == exp_ll
                   && lctx.dp_L == direct_inv.ll_prices[exp_ll] && lctx.dp[0] == BULATLZ_OPT_ZSTD_INF_STATE);
            for (uint32_t i = 1u; i < 32u; ++i) {
                assert(lctx.dp[i] == BULATLZ_OPT_PARSER_INF32);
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
        // Trigger .slow_* (>K matches) with a >34 long match placed at index >= K (both even, odd, and tail!)
        for (uint32_t slow_slot : {2u, 3u, 4u, 5u, 7u}) {
            MatchArrays ma;
            for (uint32_t m = 0u; m < slow_slot; ++m) {
                ma.push(target_pos, target_pos - (1u + m), 3u + m); // <= 34 in first slow_slot entries
            }
            ma.push(target_pos, target_pos - 20u, 40u);             // > 34 at slow_slot (hits .slow_* when slow_slot >= K)
            ma.push(target_pos, target_pos - 5u,  40u);             // tie-breaker: cheaper dist after long trigger
            if (target_pos + 42u < 200u) {
                ma.push(target_pos + 42u, target_pos + 2u, 6u);
            }
            const size_t nv = ma.cur.size();
            ma.append_sentinels();
            char label[80];
            std::snprintf(label, sizeof(label), "slow_long_slot=%u_pos=%u_n=%u", slow_slot, target_pos, n);
            check_case(label, src.data(), 0u, n, ma, nv, prices, 3u, true, 200u);
        }
    }
}

// =============================================================================
// Test 4: Match length boundaries (3..34 + greedy >34 long matches up to 131072)
// =============================================================================
static void test_match_lengths() {
    std::vector<uint8_t> src(512u, 0xAAu);

    const uint32_t min_lens[] = {3u, 4u, 5u};
    const uint32_t lens[]     = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 17u, 18u, 19u,
        20u, 25u, 26u, 27u, 28u, 32u, 33u, 34u, 35u, 36u, 48u, 64u, 128u, 258u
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
            // block_end = 512 satisfies p + 35 <= block_end; len > 54 tests overflow exit q > pos_end (64)
            check_case(label, src.data(), 0u, 64u, ma, nv, prices, min_l, true, 512u);
        }
    }

    // 4b. Dedicated long-match checks: even/odd/tail, tie-breaking (unclamped & clamped, equal-price first-wins, 0xFFFF),
    //     block_end clamping, in-slice vs exact-end vs overflow exit, ml_code_prices across codes 32..52 (up to 131072),
    //     and 118 disjoint long matches in a 4096-position stretch.
    {
        bulatlz_opt_parser_zstd_prices p{};
        bulatlz_init_zstd_default_prices(&p, 3u, 131072u);
        // Assign distinct prices to every ML code 32..52 so any off-by-one in ml_code_small_lut or 67-lzcnt32 fails!
        for (uint32_t c = 0u; c < BULATLZ_ZSTD_NUM_ML_CODES; ++c) {
            p.ml_code_prices[c] = static_cast<uint16_t>(100u + c * 73u);
        }
        // Make code 2 & 3 tie (500), code 4 cheaper (200), code 5 max uint16_t (0xFFFF)
        p.of_prices_lz[63u - 2u] = 500u;
        p.of_prices_lz[63u - 3u] = 500u;
        p.of_prices_lz[63u - 4u] = 200u;
        p.of_prices_lz[63u - 5u] = 0xFFFFu;

        // Even (p=10), odd (p=11), and tail (p=64, pos_end=65) parity with tie-breaking & block_end clamping
        for (uint32_t pos : {10u, 11u, 64u}) {
            const uint32_t end = (pos == 64u) ? 65u : 120u;
            // Unclamped tie-breaking + strictly-smaller rule (first equal-price candidate wins)
            {
                MatchArrays ma;
                ma.push(pos, pos - 40u, 30u); // short noise
                ma.push(pos, pos - 3u,  42u); // code 2 (500)
                ma.push(pos, pos - 8u,  42u); // code 3 (500) -> tie, must NOT overwrite dist=3
                ma.push(pos, pos - 20u, 42u); // code 4 (200) -> strictly cheaper, MUST win (dist=20)
                ma.push(pos, pos - 40u, 42u); // code 5 (0xFFFF)
                const size_t nv = ma.cur.size(); ma.append_sentinels();
                char lbl[64]; std::snprintf(lbl, sizeof(lbl), "lm_tie_pos=%u", pos);
                check_case(lbl, src.data(), 0u, end, ma, nv, p, 3u, true, 256u);
            }
            // Clamped tie-breaking against block_end = pos + 50 (80 & 60 both clamp to 50 -> cheaper dist wins!)
            {
                MatchArrays ma;
                ma.push(pos, pos - 40u, 80u); // clamps to 50, price 0xFFFF
                ma.push(pos, pos - 20u, 60u); // clamps to 50, price 200 -> MUST win with len=50, dist=20
                const size_t nv = ma.cur.size(); ma.append_sentinels();
                char lbl[64]; std::snprintf(lbl, sizeof(lbl), "lm_clamp_tie_pos=%u", pos);
                check_case(lbl, src.data(), 0u, end, ma, nv, p, 3u, true, pos + 50u);
            }
            // Single 0xFFFF offset price beats initial 0x10000 sentinel
            {
                MatchArrays ma;
                ma.push(pos, pos - 40u, 35u); // price 0xFFFF
                const size_t nv = ma.cur.size(); ma.append_sentinels();
                char lbl[64]; std::snprintf(lbl, sizeof(lbl), "lm_ffff_pos=%u", pos);
                check_case(lbl, src.data(), 0u, end, ma, nv, p, 3u, true, 256u);
            }
        }

        // Exact-end exit (q == pos_end) vs overflow exit (q > pos_end) vs in-slice jump (q < pos_end)
        for (uint32_t mlen : {35u, 54u, 55u, 90u}) {
            MatchArrays ma;
            ma.push(10u, 2u, mlen);
            ma.push(20u, 5u, 10u); // skipped by long match (out_cur < q)
            ma.push(70u, 10u, 8u); // past pos_end=64 (verifies match_idx skip on overflow vs exact)
            const size_t nv = ma.cur.size(); ma.append_sentinels();
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "lm_exit_mlen=%u", mlen);
            check_case(lbl, src.data(), 0u, 64u, ma, nv, p, 3u, true, 256u);
        }

        // Exhaustive RFC 8878 ml_code_prices verification across ALL ML codes 32..52 (len 35..131072)
        static constexpr uint32_t kAllMlLens[] = {
            35u, 36u, 37u, 38u, 39u, 40u, 41u, 42u, 43u, 46u, 47u, 50u, 51u, 58u, 59u, 66u, 67u,
            82u, 83u, 98u, 99u, 130u, 131u, 132u, 258u, 259u, 514u, 515u, 1026u, 1027u,
            2050u, 2051u, 4098u, 4099u, 8194u, 8195u, 16386u, 16387u, 32770u, 32771u,
            65538u, 65539u, 131072u
        };
        for (uint32_t mlen : kAllMlLens) {
            MatchArrays ma;
            ma.push(8u, 4u, mlen);
            ma.append_sentinels();
            StridedMatchBuf smb;
            smb.pack(ma, 0u, 1u);
            for (const KernelEntry& ke : kKernels) {
                std::vector<uint8_t> fl(32u, 0x2Au);
                std::vector<uint16_t> fm(32u, 0xDEADu);
                bulatlz_opt_zstd_long_match lm[4]{};
                bulatlz_opt_parser_zstd_ctx ctx{};
                ctx.src           = src.data();
                ctx.matches       = smb.ptr();
                ctx.prices        = &p;
                ctx.pos_start     = 0u;
                ctx.pos_end       = 32u;
                ctx.best_flags    = fl.data();
                ctx.first_match   = fm.data();
                ctx.long_matches  = lm;
                ctx.stretch_start = 0u;
                ctx.block_end     = 8u + mlen;
                bulatlz_reset_opt_parser_zstd_block(&ctx);
                const uint64_t cost = call_kernel_checked(ke.fn, &ctx);
                const uint64_t exp_lits = 8ULL * (p.lit_prices[0xAAu] >> 5) + (p.ll_prices[8] >> 5);
                const uint64_t exp_cost = exp_lits + p.ml_code_prices[zstd_ml_code_ref(mlen)]
                                        + p.of_prices_lz[bulatlz_zstd_of_lz_index(4u)];
                assert(cost == exp_cost && ctx.cost_base == exp_cost);
                assert(ctx.pos_cur == 8u + mlen && ctx.match_idx == 1u && ctx.long_match_count == 1u);
                assert(lm[0].end_rel == 8u + mlen && lm[0].len == mlen && lm[0].dist == 4u);
                assert(ctx.dp_M_cur == 0u && ctx.dp_M_p1 == BULATLZ_OPT_ZSTD_INF_STATE
                       && ctx.dp_L == BULATLZ_OPT_ZSTD_INF_STATE && ctx.litlen == 0u
                       && ctx.dp[0] == BULATLZ_OPT_ZSTD_INF_STATE);
                for (uint32_t i = 1u; i < 32u; ++i) { assert(ctx.dp[i] == BULATLZ_OPT_PARSER_INF32); }
            }
            ++g_pass;
        }

        // Maximum 118 disjoint 35-byte long matches inside a 4096-position stretch (final end_rel = 4130 > 4096)
        {
            std::vector<uint8_t> s4k(4160u, 'X');
            MatchArrays ma;
            for (uint32_t i = 0u; i < 118u; ++i) {
                const uint32_t mp = i * 35u;
                ma.push(mp, (mp >= 4u) ? (mp - 4u) : 0u, 35u);
            }
            // Note pos 0 cannot have dist >= 1; start at pos 1 -> 117 at [1..4096) + 1 at 4095 => place 118 starting at stretch_start=10!
            ma.clear();
            for (uint32_t i = 0u; i < 118u; ++i) {
                const uint32_t mp = 10u + i * 35u;
                ma.push(mp, mp - (1u + (i % 9u)), 35u);
            }
            const size_t nv = ma.cur.size();
            ma.append_sentinels();
            check_case("lm_118_disjoint_stretch", s4k.data(), 10u, 10u + 4096u, ma, nv, p, 3u, true, 10u + 4130u);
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
            prices.lit_prices[b] = (b & 1u) ? (64u << 5) : 0u; // half of bytes cost 0 bits!
        }
        // Sawtooth ll_prices with sharp negative drops (-4000 units = -15.6 bits!)
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
            const uint32_t p = ((k % 4u) == 0u) ? 4000u : ((k % 4u) == 1u ? 4500u : ((k % 4u) == 2u ? 50u : 2000u));
            prices.ll_prices[k] = p << 5;
        }
        bulatlz_rebuild_zstd_diff_ll(&prices);

        std::vector<uint8_t> src(320u);
        for (uint32_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>(i & 0xFFu);
        }
        MatchArrays ma;
        for (uint32_t p = 10u; p < 300u; p += 13u) {
            ma.push(p, p - 4u, 3u + (p % 10u));
            const uint32_t raw_l = 14u + (p % 25u);
            const uint32_t len   = (p + 35u <= 320u) ? raw_l : std::min<uint32_t>(raw_l, BULATLZ_OPT_ZSTD_MAX_LEN);
            ma.push(p, p - 9u, len);
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        check_case("negative_diff_ll_zero_lit", src.data(), 0u, 320u, ma, nv, prices, 3u);

        // Stream 1 byte at a time across the negative diff_ll sawtooth (forces renorm & long-match exit jumps!)
        const uint64_t u64_cost = opt_parser_zstd_ref_u64(src.data(), 0u, 320u,
                                                          MatchArrays{{ma.cur.begin(), ma.cur.begin() + static_cast<ptrdiff_t>(nv)},
                                                                      {ma.pos.begin(), ma.pos.begin() + static_cast<ptrdiff_t>(nv)},
                                                                      {ma.len.begin(), ma.len.begin() + static_cast<ptrdiff_t>(nv)}},
                                                          prices, 3u, 320u);
        StridedMatchBuf smb;
        smb.pack(ma, 0u, nv);
        for (const KernelEntry& ke : kKernels) {
            std::vector<uint8_t>  fl(320u, 0x2Au);
            std::vector<uint16_t> fm(320u, 0xDEADu);
            bulatlz_opt_zstd_long_match lm[BULATLZ_OPT_ZSTD_LONG_MATCH_CAP]{};
            bulatlz_opt_parser_zstd_ctx ctx{};
            ctx.src           = src.data();
            ctx.matches       = smb.ptr();
            ctx.prices        = &prices;
            ctx.match_idx     = 0u;
            ctx.long_matches  = lm;
            ctx.stretch_start = 0u;
            ctx.block_end     = 320u;
            bulatlz_reset_opt_parser_zstd_block(&ctx);

            uint64_t cost = 0u;
            for (uint32_t p = 0u; p < 320u;) {
                ctx.pos_start   = p;
                ctx.pos_end     = p + 1u;
                ctx.best_flags  = fl.data() + p;
                ctx.first_match = fm.data() + p;
                cost            = call_kernel_checked(ke.fn, &ctx);
                assert(ctx.pos_cur >= p + 1u);
                p = ctx.pos_cur;
            }
            assert(cost == u64_cost);
            assert(ctx.pos_cur == 320u);
            assert(ctx.match_idx == nv);
            assert(ctx.long_match_count > 0u);
            ++g_pass;
        }
    }

    // 6c. Long literal run > 128 bytes (clamping + exact free trailing literal subtraction + bit-7 LIT_FROM_M)
    {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 4u, 256u);
        std::vector<uint8_t> src(350u, 0x42u);
        MatchArrays ma;
        ma.append_sentinels();
        check_case("literal_run_350_clamped", src.data(), 0u, 350u, ma, 0u, prices, 4u);

        // Verify exact cost = 350 * lit_price (ZERO ll_price charged on trailing literals!)
        const uint64_t expected = 350ULL * (prices.lit_prices[0x42u] >> 5);
        StridedMatchBuf smb;
        smb.pack(ma, 0u, 0u);
        bulatlz_opt_parser_zstd_ctx ctx{};
        std::vector<uint8_t>  fl(350u);
        std::vector<uint16_t> fm(350u, 99u);
        ctx.src         = src.data();
        ctx.matches     = smb.ptr();
        ctx.prices      = &prices;
        ctx.pos_start   = 0u;
        ctx.pos_end     = 350u;
        ctx.match_idx   = 0u;
        ctx.best_flags  = fl.data();
        ctx.first_match = fm.data();
        bulatlz_reset_opt_parser_zstd_block(&ctx);
        const uint64_t got = call_kernel_checked(&bulatlz_asm_opt_parser_zstd_k3_avx2, &ctx);
        assert(got == expected);
        assert(ctx.litlen == BULATLZ_OPT_ZSTD_MAX_LL);
        assert((fl[0] & BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M) == 0x80u);
        assert((fl[0] & 0x40u) == 0u);
        for (uint32_t p = 1u; p < 350u; ++p) {
            assert((fl[p] & BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M) == 0u);
            assert((fl[p] & 0x40u) == 0u);
            assert(fm[p] == 0u);
        }
        assert(fm[0] == 0u);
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
    prices.ll_prices[1] = 1600u << 5;
    prices.ll_prices[4] = 900u << 5;
    prices.ll_prices[8] = 700u << 5;
    bulatlz_rebuild_zstd_diff_ll(&prices);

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
                    const uint32_t len  = 4u + m * 6u;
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
                const uint32_t len  = 4u + static_cast<uint32_t>(i % 31u);
                ma.push(p, p - dist, len);
            }
            StridedMatchBuf smb;
            smb.pack(ma, 0u, max_valid, sentinel_pad);
            std::vector<uint8_t>  ref_fl(kCapN, 0xA5u), asm_fl(kCapN, 0x5Au);
            std::vector<uint16_t> ref_fm(kCapN, 0xCAFEu), asm_fm(kCapN, 0xDEADu);
            bulatlz_opt_parser_zstd_ctx rctx{}, actx{};
            rctx.src = src.data(); rctx.matches = smb.ptr(); rctx.prices = &prices;
            rctx.pos_start = 0u; rctx.pos_end = kCapN; rctx.best_flags = ref_fl.data(); rctx.first_match = ref_fm.data();
            bulatlz_reset_opt_parser_zstd_block(&rctx);
            actx = rctx; actx.best_flags = asm_fl.data(); actx.first_match = asm_fm.data();
            const uint64_t rcost = opt_parser_zstd_ref_exact(&rctx);
            const uint64_t acost = call_kernel_checked(ke.fn, &actx);
            const uint64_t ucost = opt_parser_zstd_ref_u64(src.data(), 0u, kCapN, ma, prices, 4u);
            assert(acost == rcost && rcost == ucost && actx.match_idx == max_valid && ref_fl == asm_fl && ref_fm == asm_fm);
            assert(asm_fm[kCapN - 1u] == static_cast<uint16_t>(max_valid));
            assert(actx.dp_M_cur == rctx.dp_M_cur && actx.dp_M_p1 == rctx.dp_M_p1 && actx.dp_L == rctx.dp_L);
            assert(actx.litlen == rctx.litlen && std::memcmp(actx.dp, rctx.dp, sizeof(rctx.dp)) == 0);
            ++g_pass;
        }
    }

    // Direct local `out_offset` inside StridedMatchBuf (up to 16399) + high uint16_t (>32767) across k2..k5 (incl. .slow)
    {
        constexpr uint32_t kVN = 257u;
        std::vector<uint8_t> vsrc(kVN);
        for (uint32_t i = 0u; i < kVN; ++i) {
            vsrc[i] = static_cast<uint8_t>(rng.u32());
        }
        MatchArrays vma;
        for (uint32_t p = 16u; p < kVN; p += 11u) {
            const uint32_t cnt = (p == 49u) ? 9u : (1u + (p % 4u));
            for (uint32_t m = 0u; m < cnt; ++m) {
                vma.push(p, p - (1u + m), 4u + m * 3u);
            }
        }
        const size_t vnv = vma.cur.size();
        StridedMatchBuf vsmb;
        vsmb.pack(vma, 0u, vnv);

        std::vector<uint8_t>  base_fl(kVN);
        std::vector<uint16_t> base_fm(kVN);
        bulatlz_opt_parser_zstd_ctx rctx{};
        rctx.src = vsrc.data(); rctx.matches = vsmb.ptr(); rctx.prices = &prices;
        rctx.pos_start = 0u; rctx.pos_end = kVN; rctx.best_flags = base_fl.data(); rctx.first_match = base_fm.data();
        bulatlz_reset_opt_parser_zstd_block(&rctx);
        const uint64_t rcost = opt_parser_zstd_ref_exact(&rctx);

        const uint32_t max_local_off =
            static_cast<uint32_t>(BULATLZ_OUT_STRIDE_U32 - vnv - BULATLZ_OPT_PARSER_SENTINEL_PAD);
        for (uint32_t out_off : {1u, 17u, 4095u, static_cast<uint32_t>(BULATLZ_STRETCH_MATCH_FLUSH_LIMIT), max_local_off}) {
            StridedMatchBuf off_buf;
            uint32_t* const oc = off_buf.ptr() + out_off;
            uint32_t* const op = oc + BULATLZ_OUT_STRIDE_U32;
            uint32_t* const ol = oc + 2u * BULATLZ_OUT_STRIDE_U32;
            std::memcpy(oc, vma.cur.data(), vnv * sizeof(uint32_t));
            std::memcpy(op, vma.pos.data(), vnv * sizeof(uint32_t));
            std::memcpy(ol, vma.len.data(), vnv * sizeof(uint32_t));
            bulatlz_write_opt_parser_sentinels(oc, vnv);
            for (const KernelEntry& ke : kKernels) {
                std::vector<uint8_t>  afl(kVN, 0x5Au);
                std::vector<uint16_t> afm(kVN, 0xDEADu);
                bulatlz_opt_parser_zstd_ctx actx{};
                actx.src         = vsrc.data();
                actx.matches     = off_buf.ptr();
                actx.prices      = &prices;
                actx.pos_start   = 0u;
                actx.pos_end     = kVN;
                actx.match_idx   = out_off;
                actx.best_flags  = afl.data();
                actx.first_match = afm.data();
                bulatlz_reset_opt_parser_zstd_block(&actx);
                const uint64_t acost = call_kernel_checked(ke.fn, &actx);
                assert(acost == rcost && actx.match_idx == out_off + static_cast<uint32_t>(vnv) && afl == base_fl);
                for (uint32_t i = 0u; i < kVN; ++i) {
                    assert(afm[i] == static_cast<uint16_t>(base_fm[i] + out_off));
                }
                ++g_pass;
            }
        }
        // High uint16_t (>32767, up to 65535) via virtual base confirms unsigned 16-bit store
        for (uint32_t mbase : {40000u, 65535u - static_cast<uint32_t>(vnv)}) {
            for (const KernelEntry& ke : kKernels) {
                std::vector<uint8_t>  afl(kVN, 0x5Au);
                std::vector<uint16_t> afm(kVN, 0xDEADu);
                bulatlz_opt_parser_zstd_ctx actx{};
                actx.src         = vsrc.data();
                actx.matches     = matches_virt_ptr(vsmb.ptr(), mbase);
                actx.prices      = &prices;
                actx.pos_start   = 0u;
                actx.pos_end     = kVN;
                actx.match_idx   = mbase;
                actx.best_flags  = afl.data();
                actx.first_match = afm.data();
                bulatlz_reset_opt_parser_zstd_block(&actx);
                const uint64_t acost = call_kernel_checked(ke.fn, &actx);
                assert(acost == rcost && actx.match_idx == mbase + static_cast<uint32_t>(vnv) && afl == base_fl);
                for (uint32_t i = 0u; i < kVN; ++i) {
                    assert(afm[i] == static_cast<uint16_t>(base_fm[i] + mbase));
                }
                ++g_pass;
            }
        }
    }

    // Large 100,000-byte single-shot vs chunked streaming vs 64-bit 2-state DP
    constexpr uint32_t N = 100000u;
    std::vector<uint8_t> src(N);
    for (uint32_t i = 0; i < N; ++i) {
        src[i] = static_cast<uint8_t>(rng.u32());
    }
    MatchArrays ma;
    for (uint32_t p = 32u; p < N; ++p) {
        if ((rng.u32() & 63u) == 0u) {
            const uint32_t cnt = 1u + (rng.u32() % 5u);
            if (ma.cur.size() + cnt > kMaxBatchMatches) {
                break;
            }
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist  = 1u + (rng.u32() % std::min<uint32_t>(p, 32768u));
                const uint32_t raw_l = 4u + (rng.u32() % 40u);
                const uint32_t len   = (p + 35u <= N) ? raw_l : std::min<uint32_t>(raw_l, BULATLZ_OPT_ZSTD_MAX_LEN);
                ma.push(p, p - dist, len);
            }
        }
    }
    const size_t nv = ma.cur.size();
    assert(nv <= kMaxBatchMatches);
    StridedMatchBuf smb;
    smb.pack(ma, 0u, nv);

    const uint64_t u64_cost = opt_parser_zstd_ref_u64(src.data(), 0u, N, ma, prices, 4u, N);

    for (const KernelEntry& ke : kKernels) {
        std::vector<uint8_t>  single_fl(N, 0x2Au);
        std::vector<uint8_t>  stream_fl(N, 0x2Au);
        std::vector<uint16_t> single_fm(N, 0xDEADu);
        std::vector<uint16_t> stream_fm(N, 0xDEADu);
        std::vector<bulatlz_opt_zstd_long_match> single_lm(N / 35u + 4u);
        std::vector<bulatlz_opt_zstd_long_match> stream_lm(N / 35u + 4u);

        bulatlz_opt_parser_zstd_ctx single{};
        single.src           = src.data();
        single.matches       = smb.ptr();
        single.prices        = &prices;
        single.pos_start     = 0u;
        single.pos_end       = N;
        single.match_idx     = 0u;
        single.best_flags    = single_fl.data();
        single.first_match   = single_fm.data();
        single.long_matches  = single_lm.data();
        single.stretch_start = 0u;
        single.block_end     = N;
        bulatlz_reset_opt_parser_zstd_block(&single);
        const uint64_t single_cost = call_kernel_checked(ke.fn, &single);

        bulatlz_opt_parser_zstd_ctx stream{};
        stream.src           = src.data();
        stream.matches       = smb.ptr();
        stream.prices        = &prices;
        stream.match_idx     = 0u;
        stream.long_matches  = stream_lm.data();
        stream.stretch_start = 0u;
        stream.block_end     = N;
        bulatlz_reset_opt_parser_zstd_block(&stream);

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
            stream.first_match  = stream_fm.data() + pos;
            stream_cost         = call_kernel_checked(ke.fn, &stream);
            assert(stream.pos_cur >= nxt);
            pos                 = stream.pos_cur;
        }

        const bool fl_ok = (std::memcmp(single_fl.data(), stream_fl.data(), N) == 0);
        const bool fm_ok = (single_fm == stream_fm);
        const bool lm_ok = (single.long_match_count == stream.long_match_count)
                        && (single.long_match_count > 0u)
                        && (std::memcmp(single_lm.data(), stream_lm.data(),
                                        single.long_match_count * sizeof(bulatlz_opt_zstd_long_match)) == 0);
        const bool ok    = (single_cost == u64_cost)
                        && (stream_cost == u64_cost)
                        && (single.pos_cur == N && stream.pos_cur == N)
                        && (single.match_idx == nv)
                        && (stream.match_idx == nv)
                        && (single.cost_base == stream.cost_base)
                        && (single.dp_M_cur == stream.dp_M_cur)
                        && (single.dp_M_p1 == stream.dp_M_p1)
                        && (single.dp_L == stream.dp_L)
                        && (single.litlen == stream.litlen)
                        && (std::memcmp(single.dp, stream.dp, sizeof(single.dp)) == 0)
                        && fl_ok && fm_ok && lm_ok;
        if (!ok) {
            std::fprintf(stderr,
                         "[FAIL] renorm_100k (%s): single=%llu stream=%llu u64=%llu idx=%u/%u/%zu fl=%d fm=%d\n",
                         ke.name,
                         static_cast<unsigned long long>(single_cost),
                         static_cast<unsigned long long>(stream_cost),
                         static_cast<unsigned long long>(u64_cost),
                         single.match_idx, stream.match_idx, nv, fl_ok ? 1 : 0, fm_ok ? 1 : 0);
            ++g_fail;
        } else {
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

    inline uint32_t lit_price(uint8_t b) const noexcept { return prices_.lit_prices[b] >> 5; }
    inline uint32_t ll_price(uint32_t ll) const noexcept {
        return prices_.ll_prices[std::min<uint32_t>(ll, BULATLZ_OPT_ZSTD_MAX_LL)] >> 5;
    }
    inline uint32_t len_price(uint32_t len) const noexcept {
        return prices_.ml_packed[bulatlz_opt_parser_dp_slot(len - BULATLZ_OPT_ZSTD_MIN_LEN)] >> 5;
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
        prices.lit_prices[b] = 400u << 5;
    }
    prices.ll_prices[0] = 50u << 5;
    for (uint32_t k = 1u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        prices.ll_prices[k] = 1000u << 5;
    }
    bulatlz_rebuild_zstd_diff_ll(&prices);
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = (40u << 5) | k;
    }
    for (uint32_t i = 0u; i < 64u; ++i) {
        prices.of_prices_lz[i] = 1100u; // dist 1..4 (code 2) = 1100; dist 5..12 (code 3) = 60
    }
    prices.of_prices_lz[63u - 3u] = 60u;
    bulatlz_init_opt_parser_zstd_inv_m(&prices);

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
    StridedMatchBuf smb;
    smb.pack(ma, 0u, 2u);
    std::vector<uint8_t>  fl(src.size() + 1u);
    std::vector<uint16_t> fm(src.size(), 99u);
    bulatlz_opt_parser_zstd_ctx ctx{};
    ctx.src         = src.data();
    ctx.matches     = smb.ptr();
    ctx.prices      = &prices;
    ctx.pos_start   = 0u;
    ctx.pos_end     = static_cast<uint32_t>(src.size());
    ctx.match_idx   = 0u;
    ctx.best_flags  = fl.data();
    ctx.first_match = fm.data();
    bulatlz_reset_opt_parser_zstd_block(&ctx);
    const uint64_t cost_2state = call_kernel_checked(&bulatlz_asm_opt_parser_zstd_k3_avx2, &ctx);

    assert(cost_1state == 4040u);
    assert(cost_2state == 3100u);
    assert(cost_2state < cost_1state);
    assert(fm[0] == 0u && fm[1] == 0u && fm[2] == 1u && fm[5] == 1u && fm[6] == 2u && fm[7] == 2u);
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
        bulatlz_pass1_kernel_fn p1_ins;
        bulatlz_pass2_kernel_fn p2;
        uint32_t      N;
        uint32_t      W;
        uint32_t      M;
        uint32_t      dictsize;
        uint32_t      hb;
        uint32_t      block_size;
    };

    const E2ECfg cfgs[] = {
        {"l4_w8_m32_b128k",  &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 8u,  32u, 32768u, 11u, 128u << 10},
        {"l4_w16_m32_b4k",   &bulatlz_asm_opt_mf_pass1_l4_w16_avx2, &bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 16u, 32u, 65536u, 10u, 4096u},
        {"l5_w8_m64_b8192",  &bulatlz_asm_opt_mf_pass1_l5_w8_avx2,  &bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m64_avx2, 5u, 8u,  64u, 65536u, 11u, 8192u},
        {"l5_w16_m32_b100b", &bulatlz_asm_opt_mf_pass1_l5_w16_avx2, &bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2, &bulatlz_asm_opt_mf_pass2_m32_avx2, 5u, 16u, 32u, 65536u, 10u, 100u},
        {"l4_w8_m32_b1b",    &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass2_m32_avx2, 4u, 8u,  32u, 32768u, 11u, 1u},
    };

    constexpr uint32_t kSize    = 40000u;
    constexpr uint32_t kMaxLen  = 256u;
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

        // Run all 4 kernels (k2, k3, k4, k5) and compare costs & compressed frames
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
            c3.src     = buf.data();
            c3.matches = matches.u32();
            c3.prices  = &prices;
            bulatlz_reset_opt_parser_zstd_block(&c3);

            std::vector<uint8_t>  flags_raw(BULATLZ_BEST_DP_GUARD_PREFIX + c.block_size + 1u, 0u);
            uint8_t* const        flags = flags_raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX;
            std::vector<uint16_t> first_match(c.block_size, 0u);
            std::vector<bulatlz_opt_zstd_long_match> long_matches(c.block_size / 35u + 4u);
            c3.long_matches = long_matches.data();
            TestMatchBuf blk_matches;
            TestZstdSeqBuf block_seqs;

            uint64_t total_cost = 0u;
            uint64_t total_lits = 0u;
            uint64_t total_mats = 0u;
            uint64_t total_long = 0u;
            uint32_t block_start    = 0u;
            uint32_t parsed_pos     = 0u;
            uint32_t next_block_end = std::min<uint32_t>(c.block_size, test_size);

            auto finish_block = [&](uint64_t block_cost) {
                total_cost += block_cost;
                const uint32_t block_len     = next_block_end - block_start;
                const bool     is_final      = (next_block_end == test_size);
                const bool     ended_on_long = (c3.long_match_count > 0u
                                                && long_matches[c3.long_match_count - 1u].end_rel == block_len);
                if (!ended_on_long) {
                    flags[block_len] = static_cast<uint8_t>(c3.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                }
                const uint32_t cost_M     = c3.dp_M_cur >> 5;
                const uint32_t cost_L     = (c3.dp_L - prices.ll_prices[c3.litlen]) >> 5;
                const bool     end_in_lit = (!ended_on_long) && (cost_L < cost_M);

                uint32_t last_lits = 0u;
                uint64_t blk_lits = 0u, blk_mats = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block_ex(
                    flags, block_start, block_len, end_in_lit,
                    blk_matches.cur_data(), blk_matches.pos_data(),
                    blk_matches.len_data(), blk_matches.size(),
                    nullptr, &prices, long_matches.data(), c3.long_match_count,
                    &block_seqs.buf, &last_lits, &blk_lits, &blk_mats);
                assert(tb_ok);
                (void)tb_ok;
                assert(bulatlz_match_buf_write_sentinel(&blk_matches.buf));
                verify_asm_traceback_parity(c.name, flags, first_match.data(), block_start, block_len, end_in_lit,
                                            blk_matches.cur_data(), blk_matches.pos_data(), blk_matches.len_data(),
                                            prices, block_seqs.buf, last_lits, blk_lits, blk_mats,
                                            long_matches.data(), c3.long_match_count);
                total_lits += blk_lits;
                total_mats += blk_mats;
                total_long += c3.long_match_count;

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
                    assert(s.match_len >= c.N && s.match_len <= kMaxLen);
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
                c3.long_match_count = 0u;

                if (parsed_pos < test_size) {
                    bulatlz_reset_opt_parser_zstd_block(&c3);
                    block_start    = parsed_pos;
                    next_block_end = std::min<uint32_t>(parsed_pos + c.block_size, test_size);
                }
            };

            if (next_block_end <= 1u) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                c3.matches       = matches.u32();
                c3.pos_start     = 0u;
                c3.pos_end       = next_block_end;
                c3.match_idx     = 0u;
                c3.best_flags    = flags;
                c3.first_match   = first_match.data();
                c3.stretch_start = block_start;
                c3.block_end     = next_block_end;
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = c3.pos_cur;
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

                const uint32_t match_base = static_cast<uint32_t>(blk_matches.size());
                assert(match_base <= std::numeric_limits<uint16_t>::max());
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
                    // Clamp last 34 positions of non-final blocks
                    if (next_block_end < test_size && nout > 0u && cur + BULATLZ_OPT_ZSTD_MAX_LEN > next_block_end) {
                        const uint32_t tail_s = (next_block_end > BULATLZ_OPT_ZSTD_MAX_LEN) ? (next_block_end - BULATLZ_OPT_ZSTD_MAX_LEN) : 0u;
                        for (size_t i = nout; i > 0u && out_cur[i - 1u] >= tail_s; --i) {
                            const uint32_t av = next_block_end - out_cur[i - 1u];
                            if (out_len[i - 1u] > av) { out_len[i - 1u] = av; }
                        }
                    }
                    if (nout > 0u) {
                        blk_matches.append(out_cur, out_match, out_len, nout);
                    }
                }

                bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
                c3.matches       = matches_virt_ptr(matches.u32(), match_base);
                c3.pos_start     = parsed_pos;
                c3.pos_end       = cur;
                c3.match_idx     = match_base;
                c3.best_flags    = flags + (parsed_pos - block_start);
                c3.first_match   = first_match.data() + (parsed_pos - block_start);
                c3.stretch_start = block_start;
                c3.block_end     = next_block_end;
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = c3.pos_cur;
                if (parsed_pos > cur) {
                    const uint32_t ins_end = std::min<uint32_t>(parsed_pos, limit);
                    if (cur < ins_end) {
                        bulatlz_pass1_ctx ci{};
                        ci.src = buf.data(); ci.table = hashtable.u8();
                        ci.cur = cur; ci.end = ins_end; ci.shift = shift;
                        (void)c.p1_ins(&ci);
                        cur = ins_end;
                    }
                }
                if (parsed_pos == next_block_end) {
                    finish_block(bc);
                }
            }

            if (parsed_pos < test_size) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                while (parsed_pos < test_size) {
                    const uint32_t match_base = static_cast<uint32_t>(blk_matches.size());
                    assert(match_base <= std::numeric_limits<uint16_t>::max());
                    c3.matches       = matches_virt_ptr(matches.u32(), match_base);
                    c3.pos_start     = parsed_pos;
                    c3.pos_end       = next_block_end;
                    c3.match_idx     = match_base;
                    c3.best_flags    = flags + (parsed_pos - block_start);
                    c3.first_match   = first_match.data() + (parsed_pos - block_start);
                    c3.stretch_start = block_start;
                    c3.block_end     = next_block_end;
                    const uint64_t bc = ke.fn(&c3);
                    parsed_pos        = c3.pos_cur;
                    finish_block(bc);
                }
            }

            if (c.block_size >= 100u) {
                assert(total_long > 0u);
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
            prices.lit_prices[b] = (rng.u32() % 2800u) << 5;
        }
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
            prices.ll_prices[k] = (rng.u32() % 3500u) << 5; // strongly non-monotonic!
        }
        bulatlz_rebuild_zstd_diff_ll(&prices);
        for (uint32_t c = 2u; c < 32u; ++c) {
            prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + (rng.u32() % 8000u));
        }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];
        for (uint32_t len = min_l; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
            const uint32_t k = len - BULATLZ_OPT_ZSTD_MIN_LEN;
            prices.ml_packed[bulatlz_opt_parser_dp_slot(k)] = ((50u + (rng.u32() % 2800u)) << 5) | k;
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
            const bool allow_long = (p + 35u <= n);
            for (uint32_t m = 0; m < cnt; ++m) {
                const uint32_t dist = 1u + (rng.u32() % p);
                const uint32_t len  = allow_long ? (1u + (rng.u32() % 96u)) : (1u + (rng.u32() % BULATLZ_OPT_ZSTD_MAX_LEN));
                ma.push(p, p - dist, len);
            }
        }
        const size_t nv = ma.cur.size();
        ma.append_sentinels();

        char label[64];
        std::snprintf(label, sizeof(label), "fuzz_trial=%u_min=%u_n=%u", trial, min_l, n);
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
        if (got.lit_prices[b] != (ref.lit_price(static_cast<uint8_t>(b)) << 5)) {
            ok = false;
        }
    }
    for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) {
        if (got.ll_prices[k] != (ref.ll_price(k) << 5)) {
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
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t k      = len - BULATLZ_OPT_ZSTD_MIN_LEN;
        const uint32_t packed = got.ml_packed[bulatlz_opt_parser_dp_slot(k)];
        const uint32_t exp    = (len < min_l || len > max_l)
                                    ? (BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | k)
                                    : ((ref.len_price(len) << 5) | k);
        if (packed != exp) {
            ok = false;
        }
    }
    static constexpr uint32_t kRepMlLens[] = {
        35u, 37u, 39u, 41u, 43u, 47u, 51u, 59u, 67u, 83u, 99u, 131u, 256u
    };
    for (uint32_t len : kRepMlLens) {
        if (len <= max_l && got.ml_code_prices[zstd_ml_code_ref(len)] != ref.len_price(len)) {
            ok = false;
        }
    }
    for (uint32_t c = BULATLZ_ZSTD_NUM_ML_CODES; c < 64u; ++c) {
        if (got.ml_code_prices[c] != 0u) {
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
    if (!check_zstd_inv_m(got)) {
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
        constexpr uint32_t kMaxL = 256u;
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

            std::memset(got.inv_m, 0xAA, sizeof(got.inv_m));
            bulatlz_zstd_adaptive_price_update_from_block(&adapt, &got, blk.data(), seqs.data(), seqs.size(), last_lits);
            verify_prices_equal_ref(label, got, ref, kMinL, kMaxL);
        };

        // Block 1: skewed text with matches and varied litlen (including > 64)
        {
            std::vector<uint8_t> blk(400u, 'e');
            for (size_t i = 0; i < blk.size(); i += 5u) blk[i] = 'a';
            std::vector<bzs_sequence> seqs = {
                {80u, 4u, 1u},
                {0u, 34u, 5u},
                {12u, 17u, 200u},
                {1u, 8u, 1500u}
            };
            feed_block("adapt_text_block", blk, seqs, 400u - (80u + 4u + 34u + 12u + 17u + 1u + 8u));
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
            // Verify fallback actually activated (all lit prices == 8 * 256 << 5)
            for (uint32_t b = 0u; b < 256u; ++b) {
                assert(got.lit_prices[b] == ((8u * BULATLZ_OPT_PARSER_BIT_SCALE) << 5));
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
        constexpr uint32_t kMaxLen  = 256u;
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
            c3.src     = buf.data();
            c3.matches = matches.u32();
            c3.prices  = &prices;
            bulatlz_reset_opt_parser_zstd_block(&c3);

            std::vector<uint8_t>  flags_raw(BULATLZ_BEST_DP_GUARD_PREFIX + kBlkSize + 1u, 0u);
            uint8_t* const        flags = flags_raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX;
            std::vector<uint16_t> first_match(kBlkSize, 0u);
            std::vector<bulatlz_opt_zstd_long_match> long_matches(kBlkSize / 35u + 4u);
            c3.long_matches = long_matches.data();
            TestMatchBuf blk_matches;
            TestZstdSeqBuf block_seqs;
            uint64_t total_cost = 0u, total_lits = 0u, total_mats = 0u;
            uint32_t block_start    = 0u;
            uint32_t parsed_pos     = 0u;
            uint32_t next_block_end = kBlkSize;

            auto finish_block = [&](uint64_t block_cost) {
                total_cost += block_cost;
                const uint32_t block_len     = next_block_end - block_start;
                const bool     is_final      = (next_block_end == kSize);
                const bool     ended_on_long = (c3.long_match_count > 0u
                                                && long_matches[c3.long_match_count - 1u].end_rel == block_len);
                if (!ended_on_long) {
                    flags[block_len] = static_cast<uint8_t>(c3.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
                }
                const uint32_t cost_M     = c3.dp_M_cur >> 5;
                const uint32_t cost_L     = (c3.dp_L - prices.ll_prices[c3.litlen]) >> 5;
                const bool     end_in_lit = (!ended_on_long) && (cost_L < cost_M);

                uint32_t last_lits = 0u;
                uint64_t blk_lits = 0u, blk_mats = 0u;
                const bool tb_ok = bulatlz_traceback_opt_parser_zstd_block_ex(
                    flags, block_start, block_len, end_in_lit,
                    blk_matches.cur_data(), blk_matches.pos_data(),
                    blk_matches.len_data(), blk_matches.size(),
                    nullptr, &prices, long_matches.data(), c3.long_match_count,
                    &block_seqs.buf, &last_lits, &blk_lits, &blk_mats);
                assert(tb_ok);
                (void)tb_ok;
                assert(bulatlz_match_buf_write_sentinel(&blk_matches.buf));
                verify_asm_traceback_parity("adapt_e2e", flags, first_match.data(), block_start, block_len, end_in_lit,
                                            blk_matches.cur_data(), blk_matches.pos_data(), blk_matches.len_data(),
                                            prices, block_seqs.buf, last_lits, blk_lits, blk_mats,
                                            long_matches.data(), c3.long_match_count);
                total_lits += blk_lits;
                total_mats += blk_mats;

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
                c3.long_match_count = 0u;
                if (parsed_pos < kSize) {
                    bulatlz_reset_opt_parser_zstd_block(&c3);
                    block_start    = parsed_pos;
                    next_block_end = std::min<uint32_t>(parsed_pos + kBlkSize, kSize);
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

                const uint32_t match_base = static_cast<uint32_t>(blk_matches.size());
                assert(match_base <= std::numeric_limits<uint16_t>::max());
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
                    if (next_block_end < kSize && nout > 0u && cur + BULATLZ_OPT_ZSTD_MAX_LEN > next_block_end) {
                        const uint32_t tail_s = next_block_end - BULATLZ_OPT_ZSTD_MAX_LEN;
                        for (size_t i = nout; i > 0u && out_cur[i - 1u] >= tail_s; --i) {
                            const uint32_t av = next_block_end - out_cur[i - 1u];
                            if (out_len[i - 1u] > av) { out_len[i - 1u] = av; }
                        }
                    }
                    if (nout > 0u) {
                        blk_matches.append(out_cur, out_match, out_len, nout);
                    }
                }

                bulatlz_write_opt_parser_sentinels(matches.u32(), nout);
                c3.matches       = matches_virt_ptr(matches.u32(), match_base);
                c3.pos_start     = parsed_pos;
                c3.pos_end       = cur;
                c3.match_idx     = match_base;
                c3.best_flags    = flags + (parsed_pos - block_start);
                c3.first_match   = first_match.data() + (parsed_pos - block_start);
                c3.stretch_start = block_start;
                c3.block_end     = next_block_end;
                const uint64_t bc = ke.fn(&c3);
                parsed_pos        = c3.pos_cur;
                if (parsed_pos > cur) {
                    const uint32_t ins_end = std::min<uint32_t>(parsed_pos, limit);
                    if (cur < ins_end) {
                        bulatlz_pass1_ctx ci{};
                        ci.src = buf.data(); ci.table = hashtable.u8();
                        ci.cur = cur; ci.end = ins_end; ci.shift = shift;
                        (void)bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2(&ci);
                        cur = ins_end;
                    }
                }
                if (parsed_pos == next_block_end) {
                    finish_block(bc);
                }
            }

            if (parsed_pos < kSize) {
                bulatlz_write_opt_parser_sentinels(matches.u32(), 0u);
                while (parsed_pos < kSize) {
                    const uint32_t match_base = static_cast<uint32_t>(blk_matches.size());
                    assert(match_base <= std::numeric_limits<uint16_t>::max());
                    c3.matches       = matches_virt_ptr(matches.u32(), match_base);
                    c3.pos_start     = parsed_pos;
                    c3.pos_end       = next_block_end;
                    c3.match_idx     = match_base;
                    c3.best_flags    = flags + (parsed_pos - block_start);
                    c3.first_match   = first_match.data() + (parsed_pos - block_start);
                    c3.stretch_start = block_start;
                    c3.block_end     = next_block_end;
                    const uint64_t bc = ke.fn(&c3);
                    parsed_pos        = c3.pos_cur;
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

        const auto static_k2 = run_e2e(kKernels[0], false);
        const auto adapt_k2  = run_e2e(kKernels[0], true);
        const auto adapt_k3  = run_e2e(kKernels[1], true);
        const auto adapt_k4  = run_e2e(kKernels[2], true);
        const auto adapt_k5  = run_e2e(kKernels[3], true);

        // Adaptive pricing must strictly improve compressed size on skewed multi-block data
        assert(adapt_k2.second.size() < static_k2.second.size());
        // k2 == k3 == k4 == k5 bit-exactness across adaptive multi-block Pass 4
        assert(adapt_k3.first == adapt_k2.first && adapt_k3.second == adapt_k2.second);
        assert(adapt_k4.first == adapt_k2.first && adapt_k4.second == adapt_k2.second);
        assert(adapt_k5.first == adapt_k2.first && adapt_k5.second == adapt_k2.second);
        g_pass += 5;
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
    const size_t nmatches = ma.cur.size();
    const std::vector<StridedBatch> batches = build_strided_batches(0u, N, ma, nmatches);
    std::vector<uint8_t>  flags(N + 1u);
    std::vector<uint16_t> first_match(N);
    std::vector<bulatlz_opt_zstd_long_match> lm(N / 35u + 4u);

    std::printf("Isolated AVX2 Zstd Pass 3 microbench (%u pos, %zu matches, %zu batches, %u iters):\n",
                N, nmatches, batches.size(), iters);
    for (const KernelEntry& ke : kKernels) {
        uint64_t sink = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < iters; ++it) {
            bulatlz_opt_parser_zstd_ctx ctx{};
            ctx.src           = src.data();
            ctx.prices        = &prices;
            ctx.long_matches  = lm.data();
            ctx.stretch_start = 0u;
            ctx.block_end     = N;
            bulatlz_reset_opt_parser_zstd_block(&ctx);
            uint64_t last = 0u;
            for (const StridedBatch& b : batches) {
                ctx.matches     = b.buf.ptr();
                ctx.pos_start   = b.pos_start;
                ctx.pos_end     = b.pos_end;
                ctx.match_idx   = 0u;
                ctx.best_flags  = flags.data() + b.pos_start;
                ctx.first_match = first_match.data() + b.pos_start;
                last            = ke.fn(&ctx);
            }
            sink ^= last;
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
