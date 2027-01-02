// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 Zstd Backward Traceback (Pass 4) NASM kernel verification (--verify):
// compares `bulatlz_asm_traceback_zstd_avx2()` bit-for-bit against C reference
// `bulatlz_traceback_opt_parser_zstd_block_ex()`.
// Layout:
//   - test_empty_and_abi_contracts          : ABI layout (104 B ctx, 12 B long_match), OUT_STRIDE/stretch/long-match constants, guard prefix, sentinel helper, empty block w/ NULL ptrs
//   - test_all_literal_and_trailing_literals: all-literal blocks (1..1000, incl. NULL match/out ptrs) & trailing lits 0..70
//   - test_preceding_literal_runs_and_reverse: MATCH_FROM_L runs 0..257 (at pos 0 & mid-block), lit-continuation best_flags[0]=0x80 (short & long at rel=0/k), back-to-back reverse, unused bit-6 noise
//   - test_match_lengths_and_blk_tie_breaking: len 3..34 boundaries, blk_len filtering, equal-price last-wins tie-break, 0xFFFF price, uint16_t first_match up to 16399 & >32767, side-band long_matches (>34 up to 131072, adjacent/118-entry stretch/mixed/MATCH_FROM_L/NULL)
//   - test_short_dist_tie_breaking_and_null : N=3 short_dist equal/cheaper/too-short/0-Pass2/0x1FFFFFFF cases & N=4/5 NULL short_dist
//   - test_high_block_start_and_dist_clamp  : block_start near 2 GiB & UINT32_MAX-1, dist >= 0xFFFFFFFD clamping to of_prices_lz[31]
//   - test_guard_pages_and_toxic_prefix     : hardware NOACCESS/PROT_NONE guard pages (best_flags -32/+1, >4096 final long-match no-OOB read, long_matches, uint16_t first_match, sentinel, out_seqs) & toxic prefix
//   - test_random_fuzz_vs_c_ref             : randomized synthetic DP streams (incl. side-band long_matches) & real Pass 3 (k2..k5, s3_k2..k5, local out_offset, long matches) vs C reference

#include <algorithm>
#include <cassert>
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

namespace {

static int g_pass = 0;
static int g_fail = 0;

struct SeqBuf {
    bulatlz_zstd_seq_buf buf{};
    SeqBuf() { bulatlz_zstd_seq_buf_init(&buf); }
    ~SeqBuf() { bulatlz_zstd_seq_buf_destroy(&buf); }
    SeqBuf(const SeqBuf&) = delete;
    SeqBuf& operator=(const SeqBuf&) = delete;
};

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next() noexcept { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return (s = x); }
    uint32_t u32() noexcept { return static_cast<uint32_t>(next()); }
    uint32_t range(uint32_t n) noexcept { return u32() % n; }
};

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t call_traceback_checked(bulatlz_traceback_zstd_ctx* ctx) noexcept {
    volatile uint64_t k[8] = {
        0x1122334455667788ULL, 0x2233445566778899ULL,
        0x33445566778899AAULL, 0x445566778899AABBULL,
        0x5566778899AABBCCULL, 0x66778899AABBCCDDULL,
        0x778899AABBCCDDEEULL, 0x8899AABBCCDDEEFFULL,
    };
    const uint64_t a0 = k[0], a1 = k[1], a2 = k[2], a3 = k[3];
    const uint64_t a4 = k[4], a5 = k[5], a6 = k[6], a7 = k[7];
    const uint32_t res = bulatlz_asm_traceback_zstd_avx2(ctx);
    const uint64_t diff = (a0 ^ k[0]) | (a1 ^ k[1]) | (a2 ^ k[2]) | (a3 ^ k[3])
                        | (a4 ^ k[4]) | (a5 ^ k[5]) | (a6 ^ k[6]) | (a7 ^ k[7]);
    if (diff != 0u) {
        std::fprintf(stderr, "[FAIL] traceback callee-saved GPR clobber (diff=0x%llX)\n",
                     static_cast<unsigned long long>(diff));
        std::abort();
    }
    return res;
}

static inline uint32_t pack_short_dist(uint32_t slen, uint32_t dist) noexcept {
    return (slen << BULATLZ_HT3_SHORT_LEN_SHIFT) | (dist & BULATLZ_HT3_SHORT_DIST_MASK);
}

struct MatchList {
    std::vector<uint32_t> cur, pos, len;
    size_t count() const noexcept { return pos.size(); }
    void push(uint32_t abs_cur, uint32_t abs_pos, uint32_t mlen) {
        cur.push_back(abs_cur); pos.push_back(abs_pos); len.push_back(mlen);
    }
    // Ensures `cur[count()] == UINT32_MAX` sentinel while keeping `pos.size() == len.size() == count()`.
    void finalize_sentinel() {
        if (cur.size() == pos.size()) { cur.push_back(std::numeric_limits<uint32_t>::max()); }
        else { cur[pos.size()] = std::numeric_limits<uint32_t>::max(); }
    }
    std::vector<uint16_t> build_first_match(uint32_t block_start, uint32_t block_len) const {
        std::vector<uint16_t> fm(block_len, 0u);
        size_t idx = 0u;
        const size_t nv = count();
        for (uint32_t p = 0u; p < block_len; ++p) {
            const uint32_t abs_p = block_start + p;
            while (idx < nv && cur[idx] < abs_p) { ++idx; }
            assert(idx <= std::numeric_limits<uint16_t>::max());
            fm[p] = static_cast<uint16_t>(idx);
        }
        return fm;
    }
};

struct GuardedFlags {
    std::vector<uint8_t> raw;
    GuardedFlags(uint32_t block_len, uint8_t prefix_fill = 0xFFu)
        : raw(BULATLZ_BEST_DP_GUARD_PREFIX + static_cast<size_t>(block_len) + 1u, 0u) {
        std::memset(raw.data(), prefix_fill, BULATLZ_BEST_DP_GUARD_PREFIX);
    }
    uint8_t*       data() noexcept { return raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX; }
    const uint8_t* data() const noexcept { return raw.data() + BULATLZ_BEST_DP_GUARD_PREFIX; }
    uint8_t&       operator[](size_t i) noexcept { return data()[i]; }
};

struct PlannedMatch { uint32_t lit_len, match_len; uint32_t long_dist = 0u; };

static bulatlz_traceback_zstd_ctx make_tb_ctx(const uint8_t* flags, const uint16_t* fm,
                                              const uint32_t* blk_cur, const uint32_t* blk_pos,
                                              const uint32_t* blk_len, const uint32_t* sd,
                                              const bulatlz_opt_parser_zstd_prices* prices,
                                              bzs_sequence* out_seqs, uint32_t block_start,
                                              uint32_t block_len, uint32_t end_in_lit,
                                              const bulatlz_opt_zstd_long_match* long_matches = nullptr,
                                              uint32_t num_long_matches = 0u) noexcept {
    bulatlz_traceback_zstd_ctx tb{};
    tb.best_flags = flags; tb.first_match = fm;
    tb.blk_cur = blk_cur; tb.blk_pos = blk_pos; tb.blk_len = blk_len;
    tb.short_dist = sd; tb.prices = prices; tb.out_seqs = out_seqs;
    tb.block_start = block_start; tb.block_len = block_len; tb.end_in_lit = end_in_lit;
    tb.out_num_seqs = 0xBAD00001u; tb.out_last_lits = 0xBAD00002u; tb.out_literals = 0xBAD00003u;
    tb.long_matches = long_matches; tb.num_long_matches = num_long_matches;
    return tb;
}

// Encodes an exact valid Zstd 2-state DP path into `flags[0..flags_limit]` (optionally with bit-6 noise
// and side-band `long_matches[]` for match_len > 34; interior/end bytes of long matches are poisoned).
static uint32_t encode_dp_path(const std::vector<PlannedMatch>& plan,
                               uint32_t tail_lits,
                               GuardedFlags& flags,
                               uint8_t bit6_mask = 0u,
                               std::vector<bulatlz_opt_zstd_long_match>* out_long = nullptr) {
    if (out_long != nullptr) { out_long->clear(); }
    uint32_t total = tail_lits;
    for (const PlannedMatch& pm : plan) {
        assert(pm.match_len >= BULATLZ_OPT_ZSTD_MIN_LEN);
        assert(pm.match_len <= BULATLZ_OPT_ZSTD_MAX_LEN || (out_long != nullptr && pm.long_dist >= 1u));
        total += pm.lit_len + pm.match_len;
    }
    const size_t flag_avail = flags.raw.size() - BULATLZ_BEST_DP_GUARD_PREFIX;
    std::memset(flags.data(), 0, flag_avail);

    uint32_t pos = 0u;
    for (const PlannedMatch& pm : plan) {
        if (pm.lit_len > 0u) {
            assert(pos < flag_avail);
            flags[pos] = static_cast<uint8_t>(flags[pos] | BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M);
            pos += pm.lit_len;
            assert(pos < flag_avail);
            flags[pos] = static_cast<uint8_t>(flags[pos] | BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L);
        }
        const uint32_t mstart = pos;
        pos += pm.match_len;
        if (pm.match_len > BULATLZ_OPT_ZSTD_MAX_LEN) {
            // Poison interior & end_rel bytes when in-bounds to prove traceback skips best_flags on long matches
            const uint32_t p_end = std::min<uint32_t>(pos, static_cast<uint32_t>(flag_avail - 1u));
            for (uint32_t k = mstart + 1u; k <= p_end; ++k) { flags[k] = 0xFFu; }
            out_long->push_back(bulatlz_opt_zstd_long_match{pos, pm.match_len, pm.long_dist});
            if (pos < flag_avail) { flags[pos] = 0u; } // clean base for any immediately following lit/match
        } else {
            assert(pos < flag_avail);
            flags[pos] = static_cast<uint8_t>(
                (flags[pos] & ~BULATLZ_OPT_ZSTD_FLAG_LEN_MASK) | ((pm.match_len - BULATLZ_OPT_ZSTD_MIN_LEN) & 31u));
        }
    }
    if (tail_lits > 0u) {
        assert(pos < flag_avail);
        flags[pos] = static_cast<uint8_t>(flags[pos] | BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M);
        pos += tail_lits;
    }
    assert(pos == total);
    if (bit6_mask != 0u) {
        const uint32_t lim = std::min<uint32_t>(total, static_cast<uint32_t>(flag_avail - 1u));
        for (uint32_t i = 0u; i <= lim; ++i) {
            if (((i * 7u + 3u) & 1u) != 0u) {
                flags[i] = static_cast<uint8_t>(flags[i] | (bit6_mask & 0x40u));
            }
        }
    }
    return total;
}

static void compare_vs_c_ref(const char* label,
                             const uint8_t* best_flags,
                             const uint16_t* first_match,
                             const MatchList& ml,
                             const uint32_t* short_dist,
                             const bulatlz_opt_parser_zstd_prices& prices,
                             uint32_t block_start,
                             uint32_t block_len,
                             uint32_t end_in_lit_val,
                             const bulatlz_opt_zstd_long_match* long_matches = nullptr,
                             uint32_t num_long_matches = 0u) {
    assert(ml.cur.size() > ml.count() && ml.cur[ml.count()] == std::numeric_limits<uint32_t>::max());

    SeqBuf ref_seqs;
    uint32_t ref_last_lits = 0xDEADBEEFu;
    uint64_t ref_lits = 100u;
    uint64_t ref_mats = 200u;
    const bool ref_ok = bulatlz_traceback_opt_parser_zstd_block_ex(
        best_flags, block_start, block_len, end_in_lit_val != 0u,
        ml.cur.data(), ml.pos.empty() ? nullptr : ml.pos.data(), ml.len.empty() ? nullptr : ml.len.data(),
        ml.count(), short_dist, &prices, long_matches, num_long_matches,
        &ref_seqs.buf, &ref_last_lits, &ref_lits, &ref_mats);
    assert(ref_ok);
    (void)ref_ok;
    ref_lits -= 100u;
    ref_mats -= 200u;

    const size_t cap = static_cast<size_t>(block_len) / 3u + 4u;
    const bzs_sequence canary{0xA5A5A5A5u, 0x5A5A5A5Au, 0xC3C3C3C3u};
    std::vector<bzs_sequence> asm_seqs(cap, canary);

    bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
        best_flags, first_match, ml.cur.data(),
        ml.pos.empty() ? nullptr : ml.pos.data(), ml.len.empty() ? nullptr : ml.len.data(),
        short_dist, &prices, asm_seqs.data(), block_start, block_len, end_in_lit_val,
        long_matches, num_long_matches);

    const uint32_t ret = call_traceback_checked(&tb);
    bool ok = (ret == ref_seqs.buf.size)
           && (tb.out_num_seqs == ref_seqs.buf.size)
           && (tb.out_last_lits == ref_last_lits)
           && (static_cast<uint64_t>(tb.out_literals) == ref_lits)
           && (static_cast<uint64_t>(tb.out_num_seqs) == ref_mats);
    if (ok && ret > 0u) {
        ok = (std::memcmp(asm_seqs.data(), ref_seqs.buf.data, ret * sizeof(bzs_sequence)) == 0);
    }
    // Verify no over-writes past out_seqs[ret - 1]
    for (size_t i = ret; i < cap && ok; ++i) {
        if (std::memcmp(&asm_seqs[i], &canary, sizeof(canary)) != 0) {
            ok = false;
        }
    }
    if (!ok) {
        std::fprintf(stderr,
                     "[FAIL] %s: ret=%u(ref %zu) out_num=%u last_lits=%u(ref %u) lits=%u(ref %llu)\n",
                     label, ret, ref_seqs.buf.size, tb.out_num_seqs,
                     tb.out_last_lits, ref_last_lits,
                     tb.out_literals, static_cast<unsigned long long>(ref_lits));
        const size_t nmin = std::min<size_t>(ret, ref_seqs.buf.size);
        for (size_t i = 0u; i < nmin; ++i) {
            if (std::memcmp(&asm_seqs[i], &ref_seqs.buf.data[i], sizeof(bzs_sequence)) != 0) {
                std::fprintf(stderr,
                             "       seq[%zu]: asm=(ll=%u ml=%u off=%u) ref=(ll=%u ml=%u off=%u)\n",
                             i, asm_seqs[i].lit_len, asm_seqs[i].match_len, asm_seqs[i].offset,
                             ref_seqs.buf.data[i].lit_len, ref_seqs.buf.data[i].match_len, ref_seqs.buf.data[i].offset);
                break;
            }
        }
        ++g_fail;
        return;
    }
    ++g_pass;
}

// Virtual memory helpers (hardware guard pages)
#ifndef _WIN32
#  if defined(MAP_ANONYMOUS)
static constexpr int kMapAnon = MAP_ANONYMOUS;
#  else
static constexpr int kMapAnon = MAP_ANON;
#  endif
#endif

static void* vm_alloc(size_t n) noexcept {
#ifdef _WIN32
    return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | kMapAnon, -1, 0);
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
    uint8_t* base = nullptr;
    size_t   total = 0u, usable = 0u, ps = 0u;
    explicit SandwichedGuardBuf(size_t min_usable) {
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si); ps = static_cast<size_t>(si.dwPageSize);
#else
        ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
#endif
        usable = ((std::max<size_t>(min_usable, 1u) + ps - 1u) / ps) * ps;
        total  = usable + 2u * ps;
        base   = static_cast<uint8_t*>(vm_alloc(total));
        assert(base != nullptr);
        vm_noaccess(base, ps); vm_noaccess(base + ps + usable, ps);
    }
    ~SandwichedGuardBuf() { vm_free(base, total); }
    SandwichedGuardBuf(const SandwichedGuardBuf&) = delete;
    SandwichedGuardBuf& operator=(const SandwichedGuardBuf&) = delete;
    uint8_t* head() const noexcept { return base + ps; }
    uint8_t* tail_aligned(size_t len) const noexcept { assert(len <= usable); return head() + (usable - len); }
};

// =============================================================================
// Test 1: ABI contracts, sentinel helper, and empty block (block_len == 0)
// =============================================================================
static void test_empty_and_abi_contracts() {
    assert(BULATLZ_OPT_ZSTD_FLAG_LEN_MASK == 0x1Fu);
    assert(BULATLZ_OPT_ZSTD_FLAG_MATCH_FROM_L == 0x20u);
    assert(BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M == 0x80u);
    assert(BULATLZ_BEST_DP_GUARD_PREFIX == 32u);
    assert(BULATLZ_OUT_STRIDE_BYTES == 65600u);
    assert(BULATLZ_OUT_STRIDE_U32 == 16400u);
    assert(BULATLZ_OPT_ZSTD_STRETCH_POS == 4096u);
    assert(BULATLZ_OPT_ZSTD_STRETCH_FLAG_CAP == 4131u);
    assert(BULATLZ_OPT_ZSTD_LONG_MATCH_CAP == 128u);
    assert(BULATLZ_STRETCH_MATCH_FLUSH_LIMIT == 12552u);
    assert(sizeof(bulatlz_opt_zstd_long_match) == 12u);
    assert(offsetof(bulatlz_opt_zstd_long_match, end_rel) == 0u);
    assert(offsetof(bulatlz_opt_zstd_long_match, len) == 4u);
    assert(offsetof(bulatlz_opt_zstd_long_match, dist) == 8u);
    assert(sizeof(bulatlz_traceback_zstd_ctx) == 104u);
    assert(sizeof(bzs_sequence) == 12u);
    assert(offsetof(bzs_sequence, lit_len) == 0u);
    assert(offsetof(bzs_sequence, match_len) == 4u);
    assert(offsetof(bzs_sequence, offset) == 8u);

    // bulatlz_match_buf_write_sentinel on empty and exact-capacity buffers
    {
        bulatlz_match_buf mb{};
        bulatlz_match_buf_init(&mb);
        assert(bulatlz_match_buf_write_sentinel(&mb));
        assert(mb.size == 0u && mb.cap >= 1u && mb.cur[0] == std::numeric_limits<uint32_t>::max());

        const size_t fill_n = mb.cap;
        std::vector<uint32_t> c(fill_n), p(fill_n), l(fill_n);
        for (size_t i = 0u; i < fill_n; ++i) {
            c[i] = static_cast<uint32_t>(10u + i);
            p[i] = static_cast<uint32_t>(i);
            l[i] = 5u;
        }
        assert(bulatlz_match_buf_append(&mb, c.data(), p.data(), l.data(), fill_n));
        assert(mb.size == fill_n && mb.size == mb.cap);
        assert(bulatlz_match_buf_write_sentinel(&mb));
        assert(mb.size == fill_n && mb.cap > fill_n);
        assert(mb.cur[fill_n] == std::numeric_limits<uint32_t>::max());
        assert(std::memcmp(mb.cur, c.data(), fill_n * sizeof(uint32_t)) == 0);
        assert(std::memcmp(mb.pos, p.data(), fill_n * sizeof(uint32_t)) == 0);
        assert(std::memcmp(mb.len, l.data(), fill_n * sizeof(uint32_t)) == 0);
        bulatlz_match_buf_destroy(&mb);
    }

    // Empty block (block_len == 0) with ALL pointer fields NULL
    for (uint32_t end_lit : {0u, 1u, 7u, 0xFFFFFFFFu}) {
        bulatlz_traceback_zstd_ctx tb = make_tb_ctx(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 12345u, 0u, end_lit);
        assert(call_traceback_checked(&tb) == 0u && tb.out_num_seqs == 0u && tb.out_last_lits == 0u && tb.out_literals == 0u);
        if (end_lit == 0u) {
            SeqBuf ref_seqs;
            uint32_t ref_last_lits = 99u; uint64_t ref_lits = 0u, ref_mats = 0u;
            assert(bulatlz_traceback_opt_parser_zstd_block(
                nullptr, 12345u, 0u, false, nullptr, nullptr, nullptr, 0u, nullptr, nullptr,
                &ref_seqs.buf, &ref_last_lits, &ref_lits, &ref_mats));
            assert(ref_seqs.buf.size == 0u && ref_last_lits == 0u && ref_lits == 0u && ref_mats == 0u);
        }
        ++g_pass;
    }
}

// =============================================================================
// Test 2: All-literal blocks & trailing literal runs (end_in_lit = 0 vs 1, 1..70)
// =============================================================================
static void test_all_literal_and_trailing_literals() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    // 2a. All-literal blocks across 32B AVX2 scan boundaries
    const uint32_t all_lit_lens[] = {1u, 2u, 3u, 15u, 16u, 31u, 32u, 33u, 34u, 63u, 64u, 65u, 96u, 97u, 1000u};
    const uint8_t  prefix_fills[] = {0x00u, 0x80u, 0xFFu, 0xAAu};
    for (uint32_t blen : all_lit_lens) {
        for (uint8_t pfill : prefix_fills) {
            GuardedFlags flags(blen, pfill);
            encode_dp_path({}, blen, flags, 0x40u);
            MatchList ml;
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(0u, blen);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "all_lit_len=%u_pf=0x%02X", blen, pfill);
            compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, 0u, blen, 1u);

            // Early %%all_literals exit must not dereference match arrays, prices, or out_seqs
            bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
                flags.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                0u, blen, (pfill == 0xFFu) ? 0x80000000u : 1u);
            assert(call_traceback_checked(&tb) == 0u && tb.out_num_seqs == 0u && tb.out_last_lits == blen && tb.out_literals == blen);
            ++g_pass;
        }
    }

    // 2b. Trailing literals: end_in_lit = 0 and end_in_lit != 0 for every tail length 1..70
    for (uint32_t lead : {0u, 5u}) {
        for (uint32_t tail = 0u; tail <= 70u; ++tail) {
            const std::vector<PlannedMatch> plan = {{lead, 6u}};
            const uint32_t blen = lead + 6u + tail;
            GuardedFlags flags(blen, 0xFFu);
            encode_dp_path(plan, tail, flags, 0x40u);

            const uint32_t bstart = 100u;
            MatchList ml;
            ml.push(bstart + lead, bstart + lead - 12u, 6u);
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "trail_lead=%u_tail=%u", lead, tail);
            const uint32_t end_lit_val = (tail == 0u) ? 0u : ((tail & 1u) ? 1u : 0x12345678u);
            compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, blen, end_lit_val);
        }
    }
}

// =============================================================================
// Test 3: Preceding literal runs (0..257), mid-block runs, and in-place reverse
// =============================================================================
static void test_preceding_literal_runs_and_reverse() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    const uint32_t run_lens[] = {0u, 1u, 2u, 3u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 96u, 97u, 128u, 257u};
    for (uint32_t ll : run_lens) {
        // 3a. Preceding literal run reaching position 0 (exercises 32B guard prefix when ll % 32 != 0)
        {
            const std::vector<PlannedMatch> plan = {{ll, 5u}};
            const uint32_t blen = ll + 5u;
            GuardedFlags flags(blen, 0xFFu);
            encode_dp_path(plan, 0u, flags, 0x40u);
            const uint32_t bstart = 500u;
            MatchList ml;
            ml.push(bstart + ll, bstart + ll - 17u, 5u);
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "prec_lit_pos0_ll=%u", ll);
            compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, blen, 0u);
        }
        // 3b. Preceding literal run between two matches (cur lands > 0 after literal skip)
        {
            const std::vector<PlannedMatch> plan = {{3u, 4u}, {ll, 7u}, {0u, 3u}};
            const uint32_t blen = 3u + 4u + ll + 7u + 3u + 2u;
            GuardedFlags flags(blen, 0x80u);
            encode_dp_path(plan, 2u, flags, 0x40u);
            const uint32_t bstart = 1000u;
            MatchList ml;
            ml.push(bstart + 3u, bstart + 3u - 10u, 4u);
            ml.push(bstart + 7u + ll, bstart + 7u + ll - 25u, 7u);
            ml.push(bstart + 14u + ll, bstart + 14u + ll - 1u, 3u);
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "prec_lit_mid_ll=%u", ll);
            compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, blen, 1u);
        }
    }

    // 3c. Back-to-back matches (MATCH_FROM_L == 0) & in-place reversal for odd and even nseq
    for (uint32_t nseq : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 16u, 17u}) {
        std::vector<PlannedMatch> plan;
        MatchList ml;
        const uint32_t bstart = 4096u;
        uint32_t pos = 0u;
        for (uint32_t i = 0u; i < nseq; ++i) {
            const uint32_t ll = (i & 3u) == 0u ? 0u : (i & 3u);
            const uint32_t len = 3u + (i * 5u) % 32u;
            const uint32_t dist = 1u + i * 13u;
            plan.push_back({ll, len});
            pos += ll;
            ml.push(bstart + pos, bstart + pos - dist, len);
            pos += len;
        }
        ml.finalize_sentinel();
        GuardedFlags flags(pos, 0xFFu);
        encode_dp_path(plan, 0u, flags, 0x40u);
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, pos);
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "reverse_nseq=%u", nseq);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, pos, 0u);
    }

    // 3d. Stretch literal-continuation contract: patched best_flags[0] = 0x80 (LIT_FROM_M=1, MATCH_FROM_L=0)
    //     handles immediate short or long match at pos 0 (lit_len=0), and match at pos k>=1 (lit_len=k).
    for (uint32_t k : {0u, 1u, 31u, 32u, 33u}) {
        const uint32_t bstart = 4096u;
        const std::vector<PlannedMatch> plan = {{k, 6u}};
        const uint32_t blen = k + 6u;
        GuardedFlags flags(blen, 0xFFu);
        encode_dp_path(plan, 0u, flags, 0x40u);
        flags[0] = BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M; // exact stretch_started_in_lit patch
        MatchList ml;
        ml.push(bstart + k, bstart + k - 24u, 6u);
        ml.finalize_sentinel();
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "lit_cont_flag0_k=%u", k);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, blen, 0u);
        bzs_sequence out[4]{};
        bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
            flags.data(), fm.data(), ml.cur.data(), ml.pos.data(), ml.len.data(), nullptr, &prices, out, bstart, blen, 0u);
        assert(call_traceback_checked(&tb) == 1u && out[0].lit_len == k && out[0].match_len == 6u && out[0].offset == 24u);
        ++g_pass;

        // Same stretch_started_in_lit contract with a long match (> 34) at rel = k (incl. rel = 0)
        const std::vector<PlannedMatch> lplan = {{k, 80u, 777u}};
        const uint32_t lblen = k + 80u;
        GuardedFlags lflags(lblen, 0xFFu);
        std::vector<bulatlz_opt_zstd_long_match> lm;
        encode_dp_path(lplan, 0u, lflags, 0x40u, &lm);
        lflags[0] = BULATLZ_OPT_ZSTD_FLAG_LIT_FROM_M;
        MatchList eml;
        eml.finalize_sentinel();
        const std::vector<uint16_t> efm = eml.build_first_match(bstart, lblen);
        std::snprintf(lbl, sizeof(lbl), "lit_cont_long_k=%u", k);
        compare_vs_c_ref(lbl, lflags.data(), efm.data(), eml, nullptr, prices, bstart, lblen, 0u, lm.data(), 1u);
        bulatlz_traceback_zstd_ctx ltb = make_tb_ctx(
            lflags.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out, bstart, lblen, 0u, lm.data(), 1u);
        assert(call_traceback_checked(&ltb) == 1u && out[0].lit_len == k && out[0].match_len == 80u && out[0].offset == 777u);
        ++g_pass;
    }
}

// =============================================================================
// Test 4: Match length boundaries (3..34) & blk_matches filtering / tie-breaking
// =============================================================================
static void test_match_lengths_and_blk_tie_breaking() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    // 4a. Every match length 3..34 (incl. boundaries 3, 4, 5, 34)
    for (uint32_t len = BULATLZ_OPT_ZSTD_MIN_LEN; len <= BULATLZ_OPT_ZSTD_MAX_LEN; ++len) {
        const uint32_t bstart = 200u;
        const std::vector<PlannedMatch> plan = {{1u, len}};
        const uint32_t blen = 1u + len;
        GuardedFlags flags(blen, 0xFFu);
        encode_dp_path(plan, 0u, flags);
        MatchList ml;
        ml.push(bstart + 1u, bstart + 1u - 50u, len);
        ml.finalize_sentinel();
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
        // When len >= 5, even a cheaper slen=4 short_dist must be ignored!
        std::vector<uint32_t> sd(blen, 0u);
        sd[1] = pack_short_dist(4u, 1u);
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "mlen_boundary=%u", len);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, len >= 5u ? sd.data() : nullptr, prices, bstart, blen, 0u);
    }

    // 4b. blk_matches equal-price tie-breaking, blk_len < len filtering, non-monotonic prices, and 0xFFFF price
    {
        bulatlz_opt_parser_zstd_prices p_tie = prices;
        // Make codes 2, 3, 4, 5 have IDENTICAL prices (1000), code 6 cheaper (500), code 7 max uint16_t (0xFFFF)
        p_tie.of_prices_lz[63u - 2u] = 1000u; // dist 1..4
        p_tie.of_prices_lz[63u - 3u] = 1000u; // dist 5..12
        p_tie.of_prices_lz[63u - 4u] = 1000u; // dist 13..28
        p_tie.of_prices_lz[63u - 5u] = 1000u; // dist 29..60
        p_tie.of_prices_lz[63u - 6u] = 500u;  // dist 61..124 (cheapest)
        p_tie.of_prices_lz[63u - 7u] = 0xFFFFu; // dist 125..252 (max uint16_t!)

        const uint32_t bstart = 1000u;
        const std::vector<PlannedMatch> plan = {{2u, 10u}, {1u, 8u}, {0u, 12u}, {3u, 6u}};
        const uint32_t blen = 2u + 10u + 1u + 8u + 12u + 3u + 6u;
        GuardedFlags flags(blen, 0xFFu);
        encode_dp_path(plan, 0u, flags);

        MatchList ml;
        // Noise match before pos 2
        ml.push(bstart + 0u, bstart - 5u, 20u);

        // Pos 2 (len=10): equal-price valid candidates (dist=2, 8, 20), plus cheaper too-short (dist=80, blk_len=9)
        const uint32_t p0 = bstart + 2u;
        ml.push(p0, p0 - 2u,  10u); // price 1000, valid
        ml.push(p0, p0 - 8u,  15u); // price 1000, valid
        ml.push(p0, p0 - 20u, 10u); // price 1000, valid -> LAST equal-price valid must win (dist=20)!
        ml.push(p0, p0 - 80u, 9u);  // price 500, INVALID (blk_len 9 < 10)

        // Pos 13 (len=8): cheapest valid in middle, followed by more expensive & too-short
        const uint32_t p1 = bstart + 13u;
        ml.push(p1, p1 - 150u, 20u); // price 0xFFFF, valid
        ml.push(p1, p1 - 70u,  8u);  // price 500, valid -> MUST win (dist=70)
        ml.push(p1, p1 - 30u,  20u); // price 1000, valid
        ml.push(p1, p1 - 65u,  7u);  // price 500, INVALID

        // Pos 21 (len=12): ONLY valid candidate has max uint16_t price 0xFFFF (beats 0x10000 sentinel!)
        const uint32_t p2 = bstart + 21u;
        ml.push(p2, p2 - 75u,  11u); // price 500, INVALID (blk_len 11 < 12)
        ml.push(p2, p2 - 180u, 12u); // price 0xFFFF, valid -> MUST win (dist=180)
        ml.push(p2, p2 - 80u,  3u);  // price 500, INVALID

        // Pos 36 (len=6): multiple equal-price 0xFFFF candidates -> last valid (dist=200) must win
        const uint32_t p3 = bstart + 36u;
        ml.push(p3, p3 - 130u, 6u);  // price 0xFFFF, valid
        ml.push(p3, p3 - 200u, 10u); // price 0xFFFF, valid -> MUST win (dist=200)

        // Noise match after last match
        ml.push(bstart + 40u, bstart + 10u, 20u);
        ml.finalize_sentinel();

        const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
        compare_vs_c_ref("blk_tie_break_and_filter", flags.data(), fm.data(), ml, nullptr, p_tie, bstart, blen, 0u);

        // Also assert the exact chosen offsets explicitly
        std::vector<bzs_sequence> out(16u);
        bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
            flags.data(), fm.data(), ml.cur.data(), ml.pos.data(), ml.len.data(), nullptr, &p_tie, out.data(), bstart, blen, 0u);
        assert(call_traceback_checked(&tb) == 4u);
        assert(out[0].offset == 20u && out[1].offset == 70u && out[2].offset == 180u && out[3].offset == 200u);
        ++g_pass;
    }

    // 4c. High uint16_t first_match indices: 16398..16399 (OUT_STRIDE boundary) & >32767 (proves movzx zero-extension)
    for (uint32_t target_idx : {16398u, 40000u, 65534u}) {
        const uint32_t bstart = 500u;
        const uint32_t blen   = 8u;
        GuardedFlags flags(blen, 0xFFu);
        encode_dp_path({{2u, 6u}}, 0u, flags);
        MatchList ml;
        ml.cur.assign(target_idx, bstart + 1u);
        ml.pos.assign(target_idx, bstart - 10u);
        ml.len.assign(target_idx, 5u);
        ml.push(bstart + 2u, bstart + 2u - 33u, 6u);
        ml.finalize_sentinel();
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
        assert(fm[2] == static_cast<uint16_t>(target_idx));
        assert(fm[3] == static_cast<uint16_t>(target_idx + 1u));
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "high_u16_fm_idx=%u", target_idx);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, prices, bstart, blen, 0u);
    }

    // 4d. Side-band long_matches (> 34): single (up to 131072), adjacent (incl. 118-entry max stretch),
    //     mixed short+long+short_dist, MATCH_FROM_L runs, trailing literals, and NULL long_matches w/ count == 0
    {
        const uint32_t bstart = 200000u;
        // Single long match (35, 36, 128, 4096, 131072) with empty blk_matches (NULL match ptrs in direct call)
        for (uint32_t mlen : {35u, 36u, 128u, 4096u, 131072u}) {
            for (uint32_t ll : {0u, 1u, 33u}) {
                for (uint32_t tail : {0u, 19u}) {
                    const uint32_t blen = ll + mlen + tail;
                    GuardedFlags flags(blen, 0xFFu);
                    std::vector<bulatlz_opt_zstd_long_match> lm;
                    encode_dp_path({{ll, mlen, 12345u}}, tail, flags, 0x40u, &lm);
                    MatchList eml; eml.finalize_sentinel();
                    const std::vector<uint16_t> efm = eml.build_first_match(bstart, (blen <= 4096u) ? blen : 1u);
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "long_single_ml=%u_ll=%u_t=%u", mlen, ll, tail);
                    compare_vs_c_ref(lbl, flags.data(), efm.data(), eml, nullptr, prices,
                                     bstart, blen, tail ? 1u : 0u, lm.data(), 1u);
                    // Pure long-match block must never dereference first_match / blk_* / short_dist / prices
                    bzs_sequence out[4]{};
                    bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
                        flags.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        out, bstart, blen, tail ? 1u : 0u, lm.data(), 1u);
                    assert(call_traceback_checked(&tb) == 1u && out[0].lit_len == ll
                           && out[0].match_len == mlen && out[0].offset == 12345u
                           && tb.out_last_lits == tail && tb.out_literals == ll + tail);
                    ++g_pass;
                }
            }
        }

        // Maximum 118 adjacent 35-byte disjoint long matches in a 4096 stretch (final end_rel = 4130 > 4096)
        {
            std::vector<PlannedMatch> plan;
            plan.reserve(118u);
            for (uint32_t i = 0u; i < 118u; ++i) { plan.push_back({0u, 35u, 100u + i * 7u}); }
            const uint32_t blen = 118u * 35u;
            GuardedFlags flags(blen, 0xFFu);
            std::vector<bulatlz_opt_zstd_long_match> lm;
            assert(encode_dp_path(plan, 0u, flags, 0x40u, &lm) == blen && lm.size() == 118u);
            MatchList eml; eml.finalize_sentinel();
            const std::vector<uint16_t> efm(1u, 0u);
            compare_vs_c_ref("long_118_adjacent", flags.data(), efm.data(), eml, nullptr, prices,
                             bstart, blen, 0u, lm.data(), static_cast<uint32_t>(lm.size()));
        }

        // Mixed short (Pass 2 + short_dist) + adjacent & separated long matches + trailing literals
        {
            const std::vector<PlannedMatch> plan = {
                {2u, 3u, 0u},      // pos 2..5 (short_dist)
                {0u, 50u, 300u},   // pos 5..55 (long immediately after short)
                {0u, 40u, 900u},   // pos 55..95 (adjacent long->long)
                {0u, 12u, 0u},     // pos 95..107 (short immediately after long)
                {35u, 70u, 1500u}, // pos 142..212 (long preceded by 35 lits -> MATCH_FROM_L across 32B scan)
                {1u, 4u, 0u},      // pos 213..217 (short_dist after long+1 lit)
                {0u, 35u, 1u},     // pos 217..252 (final long match)
            };
            const uint32_t tail = 9u;
            const uint32_t blen = 252u + tail;
            GuardedFlags flags(blen, 0xAAu);
            std::vector<bulatlz_opt_zstd_long_match> lm;
            assert(encode_dp_path(plan, tail, flags, 0x40u, &lm) == blen && lm.size() == 4u);
            MatchList ml;
            ml.push(bstart + 95u, bstart + 95u - 44u, 12u);
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
            std::vector<uint32_t> sd(blen, 0u);
            sd[2]   = pack_short_dist(3u, 17u);
            sd[213] = pack_short_dist(4u, 29u);
            compare_vs_c_ref("long_mixed_short_lit", flags.data(), fm.data(), ml, sd.data(), prices,
                             bstart, blen, 1u, lm.data(), static_cast<uint32_t>(lm.size()));
            // Also verify num_long_matches == 0 ignores non-NULL garbage long_matches pointer
            GuardedFlags sflags(16u, 0xFFu);
            encode_dp_path({{2u, 6u}}, 8u, sflags);
            MatchList sml; sml.push(bstart + 2u, bstart - 8u, 6u); sml.finalize_sentinel();
            const std::vector<uint16_t> sfm = sml.build_first_match(bstart, 16u);
            bzs_sequence out[4]{};
            const auto* fake_ptr = reinterpret_cast<const bulatlz_opt_zstd_long_match*>(static_cast<uintptr_t>(0x1000u));
            bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
                sflags.data(), sfm.data(), sml.cur.data(), sml.pos.data(), sml.len.data(), nullptr, &prices,
                out, bstart, 16u, 1u, fake_ptr, 0u);
            assert(call_traceback_checked(&tb) == 1u && out[0].lit_len == 2u && out[0].match_len == 6u
                   && out[0].offset == 10u && tb.out_last_lits == 8u);
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 5: short_dist tie-breaking (N=3) & short_dist == NULL (N=4/5)
// =============================================================================
static void test_short_dist_tie_breaking_and_null() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
    prices.of_prices_lz[63u - 2u] = 400u;   // dist 1..4
    prices.of_prices_lz[63u - 3u] = 400u;   // dist 5..12 (same as code 2 -> tie!)
    prices.of_prices_lz[63u - 4u] = 800u;   // dist 13..28
    prices.of_prices_lz[63u - 5u] = 300u;   // dist 29..60 (strictly cheaper!)
    prices.of_prices_lz[63u - 29u] = 0xFFFFu; // dist 0x1FFFFFFF (512 MiB - 1, max uint16_t!)
    prices.of_prices_lz[62u] = 0u;          // dist=0 miss slot: price 0 MUST NOT win because slen == 0!

    const uint32_t bstart = 0x20000000u;
    const std::vector<PlannedMatch> plan = {
        {1u, 3u}, // seq 0 at cur=1:  equal price -> blk_matches (dist=8) MUST win over short_dist (dist=2)
        {0u, 3u}, // seq 1 at cur=4:  strictly cheaper short_dist (dist=40, slen=3) wins over blk (dist=20)
        {1u, 4u}, // seq 2 at cur=8:  strictly cheaper short_dist (dist=40, slen=4) wins over blk (dist=20)
        {0u, 4u}, // seq 3 at cur=12: cheaper short_dist has slen=3 < len=4 -> blk (dist=20) MUST win
        {1u, 3u}, // seq 4 at cur=17: sv == 0 (sdist=0 -> lz=62 price=0, slen=0) -> blk (dist=20) MUST win
        {0u, 5u}, // seq 5 at cur=20: len=5 > 4 with cheaper short_dist (slen=4) -> blk (dist=20) MUST win
        {2u, 3u}, // seq 6 at cur=27: 0 Pass 2 matches (fm points to later match) -> short_dist wins (dist=35)
        {1u, 4u}, // seq 7 at cur=31: blk match exists at cur=31, then 0 Pass 2 matches after
        {1u, 4u}, // seq 8 at cur=36: 0 Pass 2 matches (fm points to UINT32_MAX sentinel) -> short_dist 0x1FFFFFFF (price 0xFFFF!) wins
    };
    const uint32_t blen = 40u;
    GuardedFlags flags(blen, 0xFFu);
    assert(encode_dp_path(plan, 0u, flags) == blen);

    MatchList ml;
    ml.push(bstart + 1u,  bstart + 1u  - 8u,  3u);  // price 400
    ml.push(bstart + 4u,  bstart + 4u  - 20u, 3u);  // price 800
    ml.push(bstart + 8u,  bstart + 8u  - 20u, 4u);  // price 800
    ml.push(bstart + 12u, bstart + 12u - 20u, 4u);  // price 800
    ml.push(bstart + 17u, bstart + 17u - 20u, 3u);  // price 800
    ml.push(bstart + 20u, bstart + 20u - 20u, 5u);  // price 800
    // No Pass 2 match at cur=27
    ml.push(bstart + 31u, bstart + 31u - 15u, 4u);  // price 800
    // No Pass 2 match at cur=36 (past last blk match -> points to sentinel!)
    ml.finalize_sentinel();

    std::vector<uint32_t> sd(blen, 0u);
    sd[1]  = pack_short_dist(3u, 2u);                         // price 400 == blk(400) -> blk(8) wins
    sd[4]  = pack_short_dist(3u, 40u);                        // price 300 < blk(800)  -> short(40) wins
    sd[8]  = pack_short_dist(4u, 40u);                        // price 300 < blk(800)  -> short(40) wins
    sd[12] = pack_short_dist(3u, 40u);                        // slen=3 < len=4        -> blk(20) wins
    sd[17] = 0u;                                              // sv=0 (lz=62, slen=0)  -> blk(20) wins
    sd[20] = pack_short_dist(4u, 40u);                        // slen=4 < len=5        -> blk(20) wins
    sd[27] = pack_short_dist(4u, 35u);                        // 0 Pass 2 matches      -> short(35) wins
    sd[31] = pack_short_dist(2u, 40u);                        // slen=2 < len=4        -> blk(15) wins
    sd[36] = pack_short_dist(4u, BULATLZ_HT3_SHORT_MAX_DIST); // 0 Pass 2, price 0xFFFF-> short(0x1FFFFFFF) wins

    const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
    compare_vs_c_ref("short_dist_full_matrix", flags.data(), fm.data(), ml, sd.data(), prices, bstart, blen, 0u);

    std::vector<bzs_sequence> out(16u);
    bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
        flags.data(), fm.data(), ml.cur.data(), ml.pos.data(), ml.len.data(), sd.data(), &prices, out.data(), bstart, blen, 0u);
    assert(call_traceback_checked(&tb) == 9u);
    assert(out[0].offset == 8u && out[1].offset == 40u && out[2].offset == 40u);
    assert(out[3].offset == 20u && out[4].offset == 20u && out[5].offset == 20u);
    assert(out[6].offset == 35u && out[7].offset == 15u && out[8].offset == BULATLZ_HT3_SHORT_MAX_DIST);
    ++g_pass;

    // Completely empty blk_matches (only UINT32_MAX sentinel) + short_dist-only matches
    {
        const std::vector<PlannedMatch> splan = {{2u, 3u}, {0u, 4u}};
        const uint32_t sblen = 11u;
        GuardedFlags sflags(sblen, 0xFFu);
        encode_dp_path(splan, 2u, sflags);
        MatchList empty_ml;
        empty_ml.finalize_sentinel();
        const std::vector<uint16_t> sfm = empty_ml.build_first_match(100u, sblen);
        std::vector<uint32_t> ssd(sblen, 0u);
        ssd[2] = pack_short_dist(3u, 7u);
        ssd[5] = pack_short_dist(4u, 19u);
        compare_vs_c_ref("short_only_empty_blk", sflags.data(), sfm.data(), empty_ml, ssd.data(), prices, 100u, sblen, 1u);
    }

    // N=4/5 (short_dist == NULL) with len=3, 4, 5, 34
    {
        const std::vector<PlannedMatch> nplan = {{0u, 3u}, {1u, 4u}, {0u, 5u}, {2u, 34u}};
        const uint32_t nblen = 49u;
        GuardedFlags nflags(nblen, 0xAAu);
        encode_dp_path(nplan, 0u, nflags);
        MatchList nml;
        nml.push(200u, 190u, 3u);
        nml.push(204u, 180u, 4u);
        nml.push(208u, 170u, 5u);
        nml.push(215u, 100u, 34u);
        nml.finalize_sentinel();
        const std::vector<uint16_t> nfm = nml.build_first_match(200u, nblen);
        compare_vs_c_ref("null_short_dist_n4_n5", nflags.data(), nfm.data(), nml, nullptr, prices, 200u, nblen, 0u);
    }
}

// =============================================================================
// Test 6: High block_start (2 GiB & near UINT32_MAX - 1) & of_prices_lz[31] clamp
// =============================================================================
static void test_high_block_start_and_dist_clamp() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    // 6a. Crossing 2 GiB (0x80000000) and flush against UINT32_MAX - 1 (0xFFFFFFFE)
    const uint32_t block_len = 80u;
    const uint32_t starts[]  = {0x7FFFFFD0u, 0xFFFFFFFEu - block_len};
    for (uint32_t bstart : starts) {
        const std::vector<PlannedMatch> plan = {{4u, 6u}, {33u, 10u}, {0u, 4u}};
        const uint32_t tail = block_len - (4u + 6u + 33u + 10u + 4u);
        GuardedFlags flags(block_len, 0xFFu);
        assert(encode_dp_path(plan, tail, flags) == block_len);

        MatchList ml;
        const uint32_t a0 = bstart + 4u;
        const uint32_t a1 = bstart + 43u;
        const uint32_t a2 = bstart + 53u;
        ml.push(a0, 0u, 6u);           // huge distance ~2 GiB / ~4 GiB
        ml.push(a0, a0 - 16u, 6u);     // small distance
        ml.push(a1, 1u, 10u);          // huge distance
        ml.push(a2, a2 - 300u, 4u);
        ml.finalize_sentinel();

        std::vector<uint32_t> sd(block_len, 0u);
        sd[53] = pack_short_dist(4u, 12u);

        const std::vector<uint16_t> fm = ml.build_first_match(bstart, block_len);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "high_bstart_0x%08X", bstart);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, sd.data(), prices, bstart, block_len, 1u);
    }

    // 6b. Exact dist = 0xFFFFFFFDu & 0xFFFFFFFEu -> off_base = 2^32 / 2^32+1 -> lzcnt64 = 31 (of_prices_lz[31])
    for (uint32_t abs_p : {0xFFFFFFFDu, 0xFFFFFFFEu}) {
        for (int prefer_31 = 0; prefer_31 < 2; ++prefer_31) {
            bulatlz_opt_parser_zstd_prices p31 = prices;
            p31.of_prices_lz[31u] = prefer_31 ? 100u : 900u; // dist >= 0xFFFFFFFD
            p31.of_prices_lz[32u] = prefer_31 ? 900u : 100u; // dist in [0x7FFFFFFD .. 0xFFFFFFFC]
            assert(bulatlz_zstd_of_lz_index(abs_p) == 31u);
            assert(bulatlz_zstd_of_lz_index(0xFFFFFFFCu) == 32u);

            GuardedFlags flags(3u, 0xFFu);
            encode_dp_path({{0u, 3u}}, 0u, flags);
            MatchList ml;
            ml.push(abs_p, 0u, 3u);                 // dist = abs_p >= 0xFFFFFFFD -> lz = 31
            ml.push(abs_p, abs_p - 0xFFFFFFFCu, 3u); // dist = 0xFFFFFFFC          -> lz = 32
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(abs_p, 3u);

            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "dist_clamp_lz31_0x%08X_p%d", abs_p, prefer_31);
            compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, nullptr, p31, abs_p, 3u, 0u);

            bzs_sequence out[4]{};
            bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
                flags.data(), fm.data(), ml.cur.data(), ml.pos.data(), ml.len.data(), nullptr, &p31, out, abs_p, 3u, 0u);
            assert(call_traceback_checked(&tb) == 1u && out[0].offset == (prefer_31 ? abs_p : 0xFFFFFFFCu));
            ++g_pass;
        }
    }
}

// =============================================================================
// Test 7: Hardware guard pages (best_flags -32/+1, sentinel, out_seqs) & toxic prefix
// =============================================================================
static void test_guard_pages_and_toxic_prefix() {
    bulatlz_opt_parser_zstd_prices prices{};
    bulatlz_init_zstd_default_prices(&prices, 3u, 256u);

    SandwichedGuardBuf g_flags_lead(4096u);
    SandwichedGuardBuf g_flags_tail(4096u);
    SandwichedGuardBuf g_fm(4096u);
    SandwichedGuardBuf g_cur(4096u);
    SandwichedGuardBuf g_pos(4096u);
    SandwichedGuardBuf g_len(4096u);
    SandwichedGuardBuf g_sd(4096u);
    SandwichedGuardBuf g_out(4096u);

    const uint8_t toxic[] = {0xFFu, 0x80u, 0x00u, 0xAAu, 0x55u};

    // 7a. All-literal blocks with leading guard flush at best_flags - 32 AND trailing guard flush after best_flags[blen]
    for (uint32_t blen : {1u, 2u, 15u, 31u, 32u, 33u, 64u, 65u}) {
        for (uint8_t tox : toxic) {
            GuardedFlags src_fl(blen, tox);
            encode_dp_path({}, blen, src_fl);

            // Leading guard flush at best_flags - 32 (byte -33 is NOACCESS!)
            uint8_t* const f_lead = g_flags_lead.head() + BULATLZ_BEST_DP_GUARD_PREFIX;
            std::memcpy(f_lead - BULATLZ_BEST_DP_GUARD_PREFIX, src_fl.raw.data(), src_fl.raw.size());

            // Trailing guard flush after best_flags[blen] (byte blen + 1 is NOACCESS!)
            uint8_t* const f_tail = g_flags_tail.tail_aligned(src_fl.raw.size()) + BULATLZ_BEST_DP_GUARD_PREFIX;
            std::memcpy(f_tail - BULATLZ_BEST_DP_GUARD_PREFIX, src_fl.raw.data(), src_fl.raw.size());

            for (uint8_t* fp : {f_lead, f_tail}) {
                bulatlz_traceback_zstd_ctx tb = make_tb_ctx(fp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, blen, 1u);
                assert(call_traceback_checked(&tb) == 0u && tb.out_num_seqs == 0u && tb.out_last_lits == blen && tb.out_literals == blen);
                ++g_pass;
            }
        }
    }

    // 7b. Mixed blocks with ALL buffers flush against hardware guard pages (exact sizes, zero extra slack)
    for (uint32_t ll0 : {0u, 1u, 2u, 31u, 32u, 33u, 64u, 65u}) {
        for (uint32_t tail : {0u, 1u, 32u, 33u}) {
            const uint32_t bstart = 500u;
            const std::vector<PlannedMatch> plan = {{ll0, 4u}, {33u, 6u}};
            const uint32_t blen = ll0 + 4u + 33u + 6u + tail;
            GuardedFlags src_fl(blen, 0xFFu);
            encode_dp_path(plan, tail, src_fl, 0x40u);

            MatchList ml;
            ml.push(bstart + ll0, bstart + ll0 - 20u, 4u);
            ml.push(bstart + ll0 + 37u, bstart + ll0 + 37u - 40u, 6u);
            ml.finalize_sentinel();
            const std::vector<uint16_t> fm = ml.build_first_match(bstart, blen);
            std::vector<uint32_t> sd(blen, 0u);
            sd[ll0] = pack_short_dist(4u, 3u);

            // Pack every input/output buffer flush against its trailing NOACCESS guard page
            uint8_t* const  f_lead = g_flags_lead.head() + BULATLZ_BEST_DP_GUARD_PREFIX;
            uint8_t* const  f_tail = g_flags_tail.tail_aligned(src_fl.raw.size()) + BULATLZ_BEST_DP_GUARD_PREFIX;
            std::memcpy(f_lead - BULATLZ_BEST_DP_GUARD_PREFIX, src_fl.raw.data(), src_fl.raw.size());
            std::memcpy(f_tail - BULATLZ_BEST_DP_GUARD_PREFIX, src_fl.raw.data(), src_fl.raw.size());

            uint16_t* const fm_p  = reinterpret_cast<uint16_t*>(g_fm.tail_aligned(blen * sizeof(uint16_t)));
            uint32_t* const cur_p = reinterpret_cast<uint32_t*>(g_cur.tail_aligned((ml.count() + 1u) * sizeof(uint32_t)));
            uint32_t* const pos_p = reinterpret_cast<uint32_t*>(g_pos.tail_aligned(ml.count() * sizeof(uint32_t)));
            uint32_t* const len_p = reinterpret_cast<uint32_t*>(g_len.tail_aligned(ml.count() * sizeof(uint32_t)));
            uint32_t* const sd_p  = reinterpret_cast<uint32_t*>(g_sd.tail_aligned(blen * sizeof(uint32_t)));
            bzs_sequence* const out_p = reinterpret_cast<bzs_sequence*>(g_out.tail_aligned(2u * sizeof(bzs_sequence)));

            std::memcpy(fm_p, fm.data(), blen * sizeof(uint16_t));
            std::memcpy(cur_p, ml.cur.data(), (ml.count() + 1u) * sizeof(uint32_t));
            std::memcpy(pos_p, ml.pos.data(), ml.count() * sizeof(uint32_t));
            std::memcpy(len_p, ml.len.data(), ml.count() * sizeof(uint32_t));
            std::memcpy(sd_p, sd.data(), blen * sizeof(uint32_t));

            SeqBuf ref_seqs;
            uint32_t ref_last = 0u;
            uint64_t ref_lits = 0u, ref_mats = 0u;
            assert(bulatlz_traceback_opt_parser_zstd_block(
                src_fl.data(), bstart, blen, tail != 0u,
                ml.cur.data(), ml.pos.data(), ml.len.data(), ml.count(), sd.data(), &prices,
                &ref_seqs.buf, &ref_last, &ref_lits, &ref_mats));
            assert(ref_seqs.buf.size == 2u);

            for (uint8_t* fp : {f_lead, f_tail}) {
                bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
                    fp, fm_p, cur_p, pos_p, len_p, sd_p, &prices, out_p, bstart, blen, tail != 0u ? 1u : 0u);
                assert(call_traceback_checked(&tb) == 2u && tb.out_num_seqs == 2u
                       && tb.out_last_lits == ref_last && tb.out_literals == ref_lits
                       && std::memcmp(out_p, ref_seqs.buf.data, 2u * sizeof(bzs_sequence)) == 0);
                ++g_pass;
            }
        }
    }

    // 7c. Final long match crossing > 4096: best_flags has ONLY 4096 bytes flush against trailing NOACCESS guard,
    //     while block_len = 4090 + 10000 = 14090 (proves %%long_match precedes best_flags[cur] read!).
    {
        SandwichedGuardBuf g_flags_long(8192u);
        SandwichedGuardBuf g_lm(4096u);
        const uint32_t bstart = 20000u;
        const std::vector<PlannedMatch> plan = {
            {17u, 6u, 0u},        // short at 17..23
            {4067u, 10000u, 555u} // long at 4090..14090 (end_rel = 14090 >> 4096!)
        };
        const uint32_t flag_cap = 4096u; // ONLY [0..4095] mapped; best_flags[4096..14090] is NOACCESS!
        const uint32_t blen     = 4090u + 10000u;
        GuardedFlags src_fl(flag_cap - 1u, 0xFFu); // raw size = 32 + 4096
        std::vector<bulatlz_opt_zstd_long_match> lm;
        assert(encode_dp_path(plan, 0u, src_fl, 0x40u, &lm) == blen && lm.size() == 1u);

        MatchList ml;
        ml.push(bstart + 17u, bstart + 17u - 12u, 6u);
        ml.finalize_sentinel();
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, flag_cap);

        uint8_t* const f_tail = g_flags_long.tail_aligned(src_fl.raw.size()) + BULATLZ_BEST_DP_GUARD_PREFIX;
        std::memcpy(f_tail - BULATLZ_BEST_DP_GUARD_PREFIX, src_fl.raw.data(), src_fl.raw.size());
        auto* const lm_p = reinterpret_cast<bulatlz_opt_zstd_long_match*>(
            g_lm.tail_aligned(lm.size() * sizeof(bulatlz_opt_zstd_long_match)));
        std::memcpy(lm_p, lm.data(), lm.size() * sizeof(bulatlz_opt_zstd_long_match));
        bzs_sequence* const out_p = reinterpret_cast<bzs_sequence*>(g_out.tail_aligned(2u * sizeof(bzs_sequence)));

        // Both C reference and ASM must succeed with zero reads at best_flags[>= 4096]!
        SeqBuf ref_seqs;
        uint32_t ref_last = 0u; uint64_t ref_lits = 0u, ref_mats = 0u;
        assert(bulatlz_traceback_opt_parser_zstd_block_ex(
            f_tail, bstart, blen, false,
            ml.cur.data(), ml.pos.data(), ml.len.data(), ml.count(), nullptr, &prices,
            lm_p, 1u, &ref_seqs.buf, &ref_last, &ref_lits, &ref_mats));
        assert(ref_seqs.buf.size == 2u && ref_last == 0u && ref_lits == 17u + 4067u);

        bulatlz_traceback_zstd_ctx tb = make_tb_ctx(
            f_tail, fm.data(), ml.cur.data(), ml.pos.data(), ml.len.data(), nullptr, &prices,
            out_p, bstart, blen, 0u, lm_p, 1u);
        assert(call_traceback_checked(&tb) == 2u && tb.out_num_seqs == 2u
               && tb.out_last_lits == 0u && tb.out_literals == 17u + 4067u
               && std::memcmp(out_p, ref_seqs.buf.data, 2u * sizeof(bzs_sequence)) == 0);
        ++g_pass;
    }
}

// =============================================================================
// Test 8: Randomized fuzzing (synthetic valid DP streams + real Pass 3 kernels)
// =============================================================================
static void test_random_fuzz_vs_c_ref() {
    XorShift64 rng(0xB16B00B5CAFEBABEULL);

    // 8a. 200 synthetic DP streams with ties, short_dist, high block_start, toxic prefix, and bit-6 noise
    for (uint32_t trial = 0u; trial < 200u; ++trial) {
        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, 3u, 256u);
        // Small pool of distinct prices (incl. 0 and 0xFFFF) to force frequent tie-breaking
        const uint16_t price_pool[] = {0u, 100u, 250u, 250u, 500u, 1000u, 0xFFFFu};
        for (uint32_t i = 0u; i < 64u; ++i) {
            prices.of_prices_lz[i] = price_pool[rng.range(sizeof(price_pool) / sizeof(price_pool[0]))];
        }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];

        const uint32_t target_len = 1u + rng.range(1500u);
        const uint32_t bstart_mode = trial % 4u;
        const uint32_t bstart = (bstart_mode == 0u) ? 0u
                              : (bstart_mode == 1u) ? (1000u + rng.range(100000u))
                              : (bstart_mode == 2u) ? (0x7FFFFF00u + rng.range(512u))
                                                    : (0xFFFFFFFEu - target_len);

        const bool use_sd = ((trial & 1u) != 0u);
        std::vector<PlannedMatch> plan;
        MatchList ml;
        std::vector<uint32_t> sd(target_len, 0u);

        uint32_t pos = 0u;
        while (pos < target_len) {
            const uint32_t rem = target_len - pos;
            if (rem < 3u || (rng.u32() % 6u) == 0u) {
                break; // trailing literals
            }
            const uint32_t max_ll = rem - 3u;
            uint32_t ll = 0u;
            const uint32_t r = rng.u32() % 10u;
            if (r < 3u) ll = 0u;
            else if (r < 7u) ll = std::min<uint32_t>(max_ll, 1u + rng.range(12u));
            else if (r < 9u) ll = std::min<uint32_t>(max_ll, 28u + rng.range(42u));
            else ll = std::min<uint32_t>(max_ll, rng.range(140u));

            pos += ll;
            const uint32_t abs_p = bstart + pos;
            if (abs_p == 0u) {
                // Need at least 1 byte before match for dist >= 1
                if (pos + 1u + 3u > target_len) {
                    pos -= ll;
                    break;
                }
                ++ll;
                ++pos;
            }
            const uint32_t m_abs = bstart + pos;
            const bool make_long = ((trial & 2u) != 0u) && (target_len - pos >= 35u) && ((rng.u32() % 5u) == 0u);
            if (make_long) {
                const uint32_t max_lml = std::min<uint32_t>(300u, target_len - pos);
                const uint32_t mlen    = 35u + rng.range(max_lml - 35u + 1u);
                const uint32_t ldist   = 1u + rng.range(std::min<uint32_t>(m_abs, 65536u));
                plan.push_back({ll, mlen, ldist});
                pos += mlen;
                continue;
            }
            const uint32_t max_ml = std::min<uint32_t>(BULATLZ_OPT_ZSTD_MAX_LEN, target_len - pos);
            const uint32_t mlen = BULATLZ_OPT_ZSTD_MIN_LEN + rng.range(max_ml - BULATLZ_OPT_ZSTD_MIN_LEN + 1u);
            plan.push_back({ll, mlen, 0u});

            // Optional noise matches inside the literal gap before m_abs
            if (ll > 1u && (rng.u32() & 1u) != 0u) {
                const uint32_t gp = m_abs - 1u;
                if (gp > 0u) {
                    ml.push(gp, gp - (1u + rng.range(std::min<uint32_t>(gp, 512u))), 3u + rng.range(20u));
                }
            }

            // Populate either blk_matches, short_dist-only (when use_sd && mlen <= 4), or both
            const bool short_only = use_sd && (mlen <= BULATLZ_HT3_SHORT_MAX_LEN) && ((rng.u32() % 4u) == 0u);
            if (!short_only) {
                const uint32_t ncand = 1u + rng.range(7u);
                const uint32_t valid_slot = rng.range(ncand);
                for (uint32_t c = 0u; c < ncand; ++c) {
                    const uint32_t max_d = m_abs;
                    const uint32_t dist  = ((c == 0u) && (bstart_mode == 3u) && (rng.u32() & 1u))
                                               ? max_d
                                               : (1u + rng.range(std::min<uint32_t>(max_d, 65536u)));
                    const uint32_t clen  = (c == valid_slot)
                                               ? (mlen + rng.range(16u))
                                               : (1u + rng.range(40u));
                    ml.push(m_abs, m_abs - dist, clen);
                }
            }
            if (use_sd) {
                const uint32_t max_sd = std::min<uint32_t>(m_abs, BULATLZ_HT3_SHORT_MAX_DIST);
                if (short_only) {
                    const uint32_t slen = mlen + rng.range(BULATLZ_HT3_SHORT_MAX_LEN - mlen + 1u);
                    sd[pos] = pack_short_dist(slen, 1u + rng.range(std::min<uint32_t>(max_sd, 4096u)));
                } else if ((rng.u32() & 1u) != 0u && max_sd >= 1u) {
                    const uint32_t slen = rng.range(BULATLZ_HT3_SHORT_MAX_LEN + 1u);
                    sd[pos] = pack_short_dist(slen, 1u + rng.range(std::min<uint32_t>(max_sd, 4096u)));
                }
            }
            pos += mlen;
        }
        const uint32_t tail_lits = target_len - pos;
        ml.finalize_sentinel();

        GuardedFlags flags(target_len, static_cast<uint8_t>(rng.u32()));
        std::vector<bulatlz_opt_zstd_long_match> lm;
        assert(encode_dp_path(plan, tail_lits, flags, (trial & 2u) ? 0x40u : 0u, &lm) == target_len);
        const std::vector<uint16_t> fm = ml.build_first_match(bstart, target_len);

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "fuzz_syn_%u_len=%u_sd=%d_lm=%zu", trial, target_len, use_sd ? 1 : 0, lm.size());
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, use_sd ? sd.data() : nullptr,
                         prices, bstart, target_len, tail_lits != 0u ? 1u : 0u,
                         lm.empty() ? nullptr : lm.data(), static_cast<uint32_t>(lm.size()));
    }

    // 8b. 32 real Pass 3 (pure k2..k5 & inline s3_k2..k5 with local out_offset) -> ASM vs C traceback
    static constexpr bulatlz_opt_parser_zstd_kernel_fn kPure[4] = {
        &bulatlz_asm_opt_parser_zstd_k2_avx2, &bulatlz_asm_opt_parser_zstd_k3_avx2,
        &bulatlz_asm_opt_parser_zstd_k4_avx2, &bulatlz_asm_opt_parser_zstd_k5_avx2,
    };
    static constexpr bulatlz_opt_parser_zstd_kernel_fn kS3[4] = {
        &bulatlz_asm_opt_parser_zstd_s3_k2_avx2, &bulatlz_asm_opt_parser_zstd_s3_k3_avx2,
        &bulatlz_asm_opt_parser_zstd_s3_k4_avx2, &bulatlz_asm_opt_parser_zstd_s3_k5_avx2,
    };
    std::vector<uint32_t> strided(3u * BULATLZ_OUT_STRIDE_U32, 0u);
    for (uint32_t trial = 0u; trial < 32u; ++trial) {
        const bool     use_s3 = ((trial & 1u) != 0u);
        const uint32_t min_l  = use_s3 ? 3u : (3u + (trial % 3u));
        const uint32_t n      = 1u + rng.range(600u);

        bulatlz_opt_parser_zstd_prices prices{};
        bulatlz_init_zstd_default_prices(&prices, min_l, 256u);
        for (uint32_t b = 0u; b < 256u; ++b) { prices.lit_prices[b] = (rng.u32() % 2400u) << 5; }
        for (uint32_t k = 0u; k <= BULATLZ_OPT_ZSTD_MAX_LL; ++k) { prices.ll_prices[k] = (rng.u32() % 3000u) << 5; }
        bulatlz_rebuild_zstd_diff_ll(&prices);
        for (uint32_t c = 2u; c < 32u; ++c) { prices.of_prices_lz[63u - c] = static_cast<uint16_t>(100u + (rng.u32() % 4000u)); }
        prices.of_prices_lz[31u] = prices.of_prices_lz[32u];

        std::vector<uint8_t> src(n + 16u);
        for (uint8_t& b : src) { b = static_cast<uint8_t>('a' + rng.range(5u)); }

        MatchList ml;
        for (uint32_t p = 1u; p < n; ++p) {
            if ((rng.u32() % 4u) != 0u) { continue; }
            const uint32_t max_l = (p + 35u <= n) ? std::min<uint32_t>(120u, n - p) : BULATLZ_OPT_ZSTD_MAX_LEN;
            for (uint32_t m = 0u, cnt = 1u + rng.range(6u); m < cnt; ++m) {
                const uint32_t clen = 3u + rng.range(std::max<uint32_t>(1u, max_l - 2u));
                ml.push(p, p - (1u + rng.range(p)), clen);
            }
        }
        const size_t nv = ml.count();
        assert(nv + BULATLZ_OPT_PARSER_SENTINEL_PAD <= BULATLZ_OUT_STRIDE_U32);
        ml.finalize_sentinel();

        if (nv > 0u) {
            std::memcpy(strided.data(), ml.cur.data(), nv * sizeof(uint32_t));
            std::memcpy(strided.data() + BULATLZ_OUT_STRIDE_U32, ml.pos.data(), nv * sizeof(uint32_t));
            std::memcpy(strided.data() + 2u * BULATLZ_OUT_STRIDE_U32, ml.len.data(), nv * sizeof(uint32_t));
        }
        bulatlz_write_opt_parser_sentinels(strided.data(), nv);

        // Split into 2 parser slices reading directly from strided[] via local match_idx offset
        const uint32_t split = (n > 1u) ? (1u + rng.range(n - 1u)) : n;
        GuardedFlags flags(n, 0xFFu);
        std::vector<uint16_t> fm(n, 0xDEADu);
        std::vector<uint32_t> sd(n, 0u);
        std::vector<bulatlz_ht3_entry> ht3(bulatlz_ht3_entries(10u), bulatlz_ht3_entry{0u, 0u});
        bulatlz_opt_zstd_long_match lm[BULATLZ_OPT_ZSTD_LONG_MATCH_CAP]{};

        bulatlz_opt_parser_zstd_ctx ctx{};
        ctx.src            = src.data();
        ctx.prices         = &prices;
        ctx.short_max_dist = 4096u;
        ctx.ht3            = use_s3 ? ht3.data() : nullptr;
        ctx.ht3_shift      = bulatlz_ht3_shift(10u);
        ctx.long_matches   = lm;
        ctx.stretch_start  = 0u;
        ctx.block_end      = n;
        bulatlz_reset_opt_parser_zstd_block(&ctx);

        const bulatlz_opt_parser_zstd_kernel_fn fn = use_s3 ? kS3[trial % 4u] : kPure[trial % 4u];
        ctx.matches = strided.data(); ctx.pos_start = 0u; ctx.pos_end = split; ctx.match_idx = 0u;
        ctx.best_flags = flags.data(); ctx.first_match = fm.data(); ctx.short_dist = use_s3 ? sd.data() : nullptr;
        (void)fn(&ctx);

        if (ctx.pos_cur < n) {
            const uint32_t resume = ctx.pos_cur;
            ctx.matches = strided.data();
            ctx.pos_start = resume; ctx.pos_end = n;
            ctx.best_flags = flags.data() + resume; ctx.first_match = fm.data() + resume;
            ctx.short_dist = use_s3 ? (sd.data() + resume) : nullptr;
            (void)fn(&ctx);
        }
        assert(ctx.pos_cur == n);

        const bool ended_on_long = (ctx.long_match_count > 0u && lm[ctx.long_match_count - 1u].end_rel == n);
        if (!ended_on_long) {
            flags[n] = static_cast<uint8_t>(ctx.dp_M_cur & BULATLZ_OPT_ZSTD_FLAG_LEN_MASK);
        }
        const bool end_in_lit = (!ended_on_long)
                             && (((ctx.dp_L - prices.ll_prices[ctx.litlen]) >> 5) < (ctx.dp_M_cur >> 5));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "fuzz_p3_t%u_s3=%d_n=%u_lm=%u", trial, use_s3 ? 1 : 0, n, ctx.long_match_count);
        compare_vs_c_ref(lbl, flags.data(), fm.data(), ml, use_s3 ? sd.data() : nullptr,
                         prices, 0u, n, end_in_lit ? 1u : 0u, lm, ctx.long_match_count);
    }
}

} // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("test-opt-traceback-zstd-asm: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }

    test_empty_and_abi_contracts();
    test_all_literal_and_trailing_literals();
    test_preceding_literal_runs_and_reverse();
    test_match_lengths_and_blk_tie_breaking();
    test_short_dist_tie_breaking_and_null();
    test_high_block_start_and_dist_clamp();
    test_guard_pages_and_toxic_prefix();
    test_random_fuzz_vs_c_ref();

    std::printf("test-opt-traceback-zstd-asm: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
