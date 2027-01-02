// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// AVX2 Pass 1 (full + insert-only) + Table Aging + Pass 2 SoA NASM kernel verification (--verify) and microbenchmark (--bench).
// Layout:
//   - Scalar bit-exact reference + direct kernel edge checks (empty/small/mod-2/mod-3/dictsize/Pass 2 long matches + 0B-overrun guard page)
//   - verify_pass1_insert_kernels(): bit-exact memcmp hash tables & post-insert candidate parity across all 6 insert kernels
//   - verify_table_age_and_virtual_base(): bit-exact AVX2 aging (W=8/16/32, data[] untouched), wrapped/NULL virtual src
//                                          across Pass 1/insert/2/3, and 2/4 GiB virtual-base -> age -> insert wraparound
//   - run_verification_suite() : 10-part matrix (all_A, all_zero, HB=2 collisions, 0..258 lengths, tight batch cap,
//                                256 KiB text, exact dict boundaries D-1/D/D+1, window crossing, >4..32 GiB virtual table,
//                                aging & virtual-base wraparound)
//   - run_benchmark_suite()    : manual throughput profiler (--bench), incl. insert-only Pass 1 & table aging

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "lib/asm/x64_abi.h"
#include "lib/common/cpu_features.h"

namespace {

struct Pass1Variant {
    const char*             name;
    bulatlz_pass1_kernel_fn fn;
    bulatlz_pass1_kernel_fn insert_fn;
    int                     W;
    int                     N;        // 4 or 5
    uint32_t                p1_pref;  // 2, 32, or 64
    uint32_t                unroll;   // 1, 2, or 3
    bool                    is_cmpgt;
};

constexpr int pass1_row_log2(int W) noexcept {
    return (W == 8) ? 6 : ((W == 16) ? 7 : 8);
}

constexpr int pass1_qword_row_log2(int W) noexcept {
    return pass1_row_log2(W) - 3; // log2(W): 3 (W=8), 4 (W=16), 5 (W=32)
}

constexpr uint32_t pass1_shift(int N, int W, int HB) noexcept {
    return static_cast<uint32_t>(((N == 4) ? 32 : 64) - HB - pass1_qword_row_log2(W));
}

static constexpr Pass1Variant kPass1Variants[] = {
    {"l5_w8",  &bulatlz_asm_opt_mf_pass1_l5_w8_avx2,  &bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2,  8,  5, 64u, 2u, false},
    {"l5_w16", &bulatlz_asm_opt_mf_pass1_l5_w16_avx2, &bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2, 16, 5, 64u, 2u, false},
    {"l5_w32", &bulatlz_asm_opt_mf_pass1_l5_w32_avx2, &bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2, 32, 5, 32u, 1u, false},
    {"l4_w8",  &bulatlz_asm_opt_mf_pass1_l4_w8_avx2,  &bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2,  8,  4, 2u,  3u, true},
    {"l4_w16", &bulatlz_asm_opt_mf_pass1_l4_w16_avx2, &bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2, 16, 4, 2u,  3u, true},
    {"l4_w32", &bulatlz_asm_opt_mf_pass1_l4_w32_avx2, &bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2, 32, 4, 2u,  1u, true},
};

// Portable 64-byte aligned RAII byte buffer.
struct AlignedBuf {
    std::vector<uint8_t> raw;
    uint8_t*             ptr = nullptr;

    explicit AlignedBuf(size_t bytes = 0, uint8_t fill = 0) {
        resize(bytes, fill);
    }

    void resize(size_t bytes, uint8_t fill = 0) {
        raw.assign(bytes + 64u, fill);
        const uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        ptr = reinterpret_cast<uint8_t*>((p + 63u) & ~uintptr_t(63u));
    }

    uint8_t*  u8()  { return ptr; }
    uint32_t* u32() { return reinterpret_cast<uint32_t*>(ptr); }
    const uint8_t*  u8()  const { return ptr; }
    const uint32_t* u32() const { return reinterpret_cast<const uint32_t*>(ptr); }
};

inline uint32_t ld32(const uint8_t* p) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, p, sizeof(x));
    return x;
}

inline uint64_t ld64(const uint8_t* p) noexcept {
    uint64_t x = 0;
    std::memcpy(&x, p, sizeof(x));
    return x;
}

inline unsigned ctz32(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctz(x));
#else
    unsigned n = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

void build_pass1_lut(uint8_t* lut) {
    std::memset(lut, 0, 4096);
    for (int f = 0; f < 256; ++f) {
        int k = 0;
        for (int i = 0; i < 8; ++i) {
            if ((f >> i) & 1) {
                lut[f * 8 + k++] = static_cast<uint8_t>(i);
            }
        }
        const uint64_t byte_cnt = 4ull * static_cast<uint64_t>(k);
        std::memcpy(lut + 2048 + f * 8, &byte_cnt, sizeof(byte_cnt));
    }
}

// -----------------------------------------------------------------------------
// Bit-exact C++17 reference implementations
// -----------------------------------------------------------------------------
struct CandStream {
    std::vector<uint32_t> cur;
    std::vector<uint32_t> match;
};

struct MatchStream {
    std::vector<uint32_t> cur;
    std::vector<uint32_t> match;
    std::vector<uint32_t> len;
};

static void ref_pass1_full(const uint8_t* src, uint32_t start, uint32_t end,
                           int W, int HB, uint32_t dictsize, CandStream& out, int N = 5) {
    out.cur.clear();
    out.match.clear();
    if (start >= end) {
        return;
    }
    const size_t rows = size_t(1) << HB;
    std::vector<uint32_t> table(rows * 2u * static_cast<size_t>(W), 0u);
    const unsigned rshift  = static_cast<unsigned>(((N == 4) ? 32 : 64) - HB);
    const uint32_t tag_off = static_cast<uint32_t>(N - 1);
    for (uint32_t p = start; p < end; ++p) {
        const uint64_t h = (N == 4)
                               ? static_cast<uint64_t>((ld32(src + p) * BULATLZ_HASH4_K32) >> rshift)
                               : ((ld64(src + p) * BULATLZ_HASH5_K64) >> rshift);
        uint32_t* pos         = table.data() + h * 2u * static_cast<size_t>(W);
        uint32_t* dat         = pos + W;
        const uint32_t cd     = ld32(src + p + tag_off);
        const uint32_t min_p  = (p > dictsize) ? (p - dictsize) : 0u;
        int max_l = 0;
        for (int i = 0; i < W; ++i) {
            if (pos[i] <= min_p) {
                continue;
            }
            const uint32_t d = dat[i] ^ cd;
            const int L      = d ? static_cast<int>(ctz32(d) / 8u) : 4;
            if (L > max_l || L == 4) {
                out.cur.push_back(p);
                out.match.push_back(pos[i]);
            }
            if (L > max_l) {
                max_l = L;
            }
        }
        std::memmove(pos + 1, pos, static_cast<size_t>(W - 1) * sizeof(uint32_t));
        std::memmove(dat + 1, dat, static_cast<size_t>(W - 1) * sizeof(uint32_t));
        pos[0] = p;
        dat[0] = cd;
    }
}

// Single-batch C++17 reference matching bulatlz_pass1_ctx (for Pass 1 benchmarks, N=4 or N=5).
template <int W, int N = 5>
static size_t opt_mf_pass1_ref(bulatlz_pass1_ctx* ctx) noexcept {
    assert(ctx != nullptr);
    uint32_t cur = ctx->cur;
    const uint32_t end = ctx->end;
    if (cur >= end) {
        ctx->ncand = 0;
        return 0;
    }
    const uint8_t* src      = ctx->src;
    uint8_t*       table    = ctx->table;
    uint32_t*      cm       = ctx->cand;
    uint32_t*      cc       = ctx->cand + BULATLZ_CAND_STRIDE_U32;
    const uint32_t limit    = ctx->cap - static_cast<uint32_t>(((W == 32) ? 1 : ((N == 4) ? 3 : 2)) * W);
    const unsigned shift    = ctx->shift;
    const uint32_t dictsize = ctx->dictsize;
    const uint32_t qmask    = ~static_cast<uint32_t>(W - 1);
    const uint32_t tag_off  = static_cast<uint32_t>(N - 1);
    uint32_t n = 0;

    while (cur < end) {
        const uint32_t qoff = (N == 4)
                                  ? (((ld32(src + cur) * BULATLZ_HASH4_K32) >> shift) & qmask)
                                  : (static_cast<uint32_t>((ld64(src + cur) * BULATLZ_HASH5_K64) >> shift) & qmask);
        const uint64_t off  = static_cast<uint64_t>(qoff) * 8ull;
        uint32_t* pos        = reinterpret_cast<uint32_t*>(table + off);
        uint32_t* dat        = pos + W;
        const uint32_t cd    = ld32(src + cur + tag_off);
        const uint32_t min_p = (cur > dictsize) ? (cur - dictsize) : 0u;
        int max_l = 0;
        for (int i = 0; i < W; ++i) {
            if (pos[i] <= min_p) {
                continue;
            }
            const uint32_t d = dat[i] ^ cd;
            const int L      = d ? static_cast<int>(ctz32(d) / 8u) : 4;
            if (L > max_l || L == 4) {
                cm[n] = pos[i];
                cc[n] = cur;
                ++n;
            }
            if (L > max_l) {
                max_l = L;
            }
        }
        std::memmove(pos + 1, pos, static_cast<size_t>(W - 1) * sizeof(uint32_t));
        std::memmove(dat + 1, dat, static_cast<size_t>(W - 1) * sizeof(uint32_t));
        pos[0] = cur;
        dat[0] = cd;
        ++cur;
        if (n >= limit) {
            break;
        }
    }
    ctx->cur   = cur;
    ctx->ncand = n;
    return n;
}

static size_t opt_mf_pass2_ref(bulatlz_pass2_ctx* ctx) noexcept {
    assert(ctx != nullptr);
    const uint32_t n = ctx->ncand;
    if (n == 0) {
        ctx->nout = 0;
        return 0;
    }
    const uint8_t*  src        = ctx->src;
    const uint32_t* cm         = ctx->cand;
    const uint32_t* cc         = ctx->cand + BULATLZ_CAND_STRIDE_U32;
    uint32_t*       oc         = ctx->out;
    uint32_t*       om         = ctx->out + BULATLZ_OUT_STRIDE_U32;
    uint32_t*       ol         = ctx->out + 2u * BULATLZ_OUT_STRIDE_U32;
    const uint32_t  end        = ctx->end;
    const uint32_t  max_len    = ctx->max_match_len;
    const uint32_t  min_len_m1 = ctx->min_match_len - 1u;

    uint32_t prev = std::numeric_limits<uint32_t>::max();
    uint32_t best = min_len_m1;
    uint32_t k    = 0;

    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t c = cc[j];
        const uint32_t m = cm[j];
        uint32_t lim     = end - c;
        if (lim > max_len) {
            lim = max_len;
        }
        uint32_t L = 0;
        while (L < lim && src[c + L] == src[m + L]) {
            ++L;
        }
        if (c != prev) {
            best = min_len_m1;
            prev = c;
        }
        if (L > best) {
            oc[k] = c;
            om[k] = m;
            ol[k] = L;
            ++k;
            best = L;
        }
    }
    ctx->nout = k;
    return k;
}

static void ref_pass2_full(const uint8_t* src, uint32_t size, const CandStream& cs,
                           uint32_t maxlen, uint32_t minlen, MatchStream& out) {
    out.cur.clear();
    out.match.clear();
    out.len.clear();
    uint32_t prev = std::numeric_limits<uint32_t>::max();
    uint32_t best = minlen - 1u;
    for (size_t j = 0; j < cs.cur.size(); ++j) {
        const uint32_t c = cs.cur[j];
        const uint32_t m = cs.match[j];
        uint32_t lim     = size - c;
        if (lim > maxlen) {
            lim = maxlen;
        }
        uint32_t L = 0;
        while (L < lim && src[c + L] == src[m + L]) {
            ++L;
        }
        if (c != prev) {
            best = minlen - 1u;
            prev = c;
        }
        if (L > best) {
            out.cur.push_back(c);
            out.match.push_back(m);
            out.len.push_back(L);
            best = L;
        }
    }
}

// -----------------------------------------------------------------------------
// Timing & affinity helpers (core-pinned RDPRU / steady_clock protocol)
// -----------------------------------------------------------------------------
bool detect_rdpru_support() {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    if (ebx != 0x68747541u || edx != 0x69746E65u || ecx != 0x444D4163u) {
        return false;
    }
    if (!__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) || eax < 0x80000008u) {
        return false;
    }
    if (!__get_cpuid(0x80000008u, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    return (ebx & (1u << 4)) != 0;
#else
    return false;
#endif
}

inline uint64_t read_aperf_rdpru() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    uint32_t lo = 0;
    uint32_t hi = 0;
    // Raw opcode bytes for rdpru: Clang 14 (Ubuntu 22.04) rejects the mnemonic.
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xfd" : "=a"(lo), "=d"(hi) : "c"(1u));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return 0;
#endif
}

void pin_current_thread() {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), 1);
#endif
}

// -----------------------------------------------------------------------------
// Synthetic text & file loaders
// -----------------------------------------------------------------------------
std::vector<uint8_t> make_synthetic_text(size_t n, uint32_t seed) {
    std::vector<uint8_t> b(n + 4096u, 0xAA);
    uint64_t s = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ull + 1ull;
    auto rnd = [&]() -> uint64_t {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    constexpr int kNumWords = 4000;
    char words[kNumWords][12];
    int  wlen[kNumWords];
    for (int i = 0; i < kNumWords; ++i) {
        wlen[i] = 2 + static_cast<int>(rnd() % 9u);
        for (int k = 0; k < wlen[i]; ++k) {
            words[i][k] = static_cast<char>('a' + (rnd() % 26u));
        }
    }
    size_t i = 0;
    while (i < n) {
        const uint64_t r = rnd();
        const int w      = static_cast<int>((r % kNumWords) * ((r >> 32) % kNumWords) / kNumWords);
        for (int k = 0; k < wlen[w] && i < n; ++k) {
            b[i++] = static_cast<uint8_t>(words[w][k]);
        }
        if (i < n) {
            b[i++] = static_cast<uint8_t>((r >> 20) % 13u == 0 ? '.'
                                        : (r >> 24) % 17u == 0 ? '\n' : ' ');
        }
        if ((r >> 40) % 97u == 0 && i > 5000u) {
            const size_t len  = 20u + static_cast<size_t>((r >> 50) % 300u);
            const size_t span = (i - 1u > 4000000u) ? 4000000u : (i - 1u);
            const size_t from = i - 1u - static_cast<size_t>(rnd() % span);
            for (size_t k = 0; k < len && i < n; ++k) {
                b[i++] = b[from + k];
            }
        }
    }
    return b;
}

bool load_file_padded(const char* path, std::vector<uint8_t>& out, size_t& logical_size) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        std::fclose(f);
        return false;
    }
    logical_size = static_cast<size_t>(sz);
    out.assign(logical_size + 4096u, 0xAA);
    const size_t got = std::fread(out.data(), 1, logical_size, f);
    std::fclose(f);
    logical_size = got;
    std::memset(out.data() + logical_size, 0xAA, 4096u);
    return true;
}

// -----------------------------------------------------------------------------
// Verification helpers
// -----------------------------------------------------------------------------
bool cmp_u32_vec(const char* label, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "  [FAIL] %s: count mismatch asm=%zu vs ref=%zu\n",
                     label, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "  [FAIL] %s: mismatch at %zu: asm=%u vs ref=%u\n",
                         label, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

bool verify_empty_and_small() {
    bool ok = true;
    AlignedBuf lut(4096);
    build_pass1_lut(lut.u8());

    // 1. Empty Pass 1 calls (cur == end) for all N=5 (D=64) and N=4 (D=2) variants
    for (const auto& v : kPass1Variants) {
        AlignedBuf table((size_t(1) << 6) * 8u * static_cast<size_t>(v.W), 0);
        AlignedBuf hbuf(256u * sizeof(uint32_t), 0);
        AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
        std::vector<uint8_t> src(512, 'A');
        bulatlz_pass1_ctx ctx{};
        ctx.src      = src.data();
        ctx.table    = table.u8();
        ctx.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
        ctx.cand     = cand.u32();
        ctx.lut      = lut.u8();
        ctx.cur      = 10;
        ctx.end      = 10;
        ctx.cap      = 1024;
        ctx.shift    = pass1_shift(v.N, v.W, 6);
        ctx.ncand    = 777;
        ctx.dictsize = 1024u;
        const size_t ret = v.fn(&ctx);
        const bool pass = (ret == 0 && ctx.ncand == 0 && ctx.cur == 10);
        std::printf("[%s] pass1_empty_%s\n", pass ? "PASS" : "FAIL", v.name);
        ok &= pass;
    }

    // 2. Empty Pass 2 calls (ncand == 0)
    for (int M : {32, 64}) {
        AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
        AlignedBuf out(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
        std::vector<uint8_t> src(512, 'A');
        bulatlz_pass2_ctx ctx{};
        ctx.src           = src.data();
        ctx.cand          = cand.u32();
        ctx.out           = out.u32();
        ctx.ncand         = 0;
        ctx.end           = 512;
        ctx.max_match_len = 256;
        ctx.min_match_len = 5;
        ctx.nout          = 999;
        const size_t ret  = (M == 32) ? bulatlz_asm_opt_mf_pass2_m32_avx2(&ctx)
                                      : bulatlz_asm_opt_mf_pass2_m64_avx2(&ctx);
        const bool pass = (ret == 0 && ctx.nout == 0);
        std::printf("[%s] pass2_empty_m%d\n", pass ? "PASS" : "FAIL", M);
        ok &= pass;
    }

    // 3. Small Pass 1 lengths (1, 2, 3, 4, 5, 6, 17) covering mod-2 and mod-3 tails
    for (const auto& v : kPass1Variants) {
        for (uint32_t len : {1u, 2u, 3u, 4u, 5u, 6u, 17u}) {
            std::vector<uint8_t> src(512, 'Q');
            for (uint32_t i = 0; i < 64; ++i) {
                src[i] = static_cast<uint8_t>('a' + (i % 3u));
            }
            AlignedBuf table((size_t(1) << 4) * 8u * static_cast<size_t>(v.W), 0);
            AlignedBuf hbuf((len + BULATLZ_PASS1_PREFETCH_DIST + 16u) * sizeof(uint32_t), 0);
            AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);

            bulatlz_pass1_ctx ctx{};
            ctx.src      = src.data();
            ctx.table    = table.u8();
            ctx.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
            ctx.cand     = cand.u32();
            ctx.lut      = lut.u8();
            ctx.cur      = 1;
            ctx.end      = 1 + len;
            ctx.cap      = 1024;
            ctx.shift    = pass1_shift(v.N, v.W, 4);
            ctx.dictsize = 1024u;

            const size_t ret = v.fn(&ctx);
            CandStream got, ref;
            const uint32_t* cm = cand.u32();
            const uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;
            for (size_t i = 0; i < ret; ++i) {
                got.cur.push_back(cc[i]);
                got.match.push_back(cm[i]);
            }
            ref_pass1_full(src.data(), 1, 1 + len, v.W, 4, ctx.dictsize, ref, v.N);

            const bool pass = (ret == ctx.ncand && ctx.cur == 1 + len &&
                               cmp_u32_vec("cur", got.cur, ref.cur) &&
                               cmp_u32_vec("match", got.match, ref.match));
            std::printf("[%s] pass1_small_%s_n%u (ncand=%zu)\n",
                        pass ? "PASS" : "FAIL", v.name, len, ret);
            ok &= pass;
        }
    }

    // 4. Direct single-call dictsize boundary crossing for cmpgt variants (cur < dictsize < end)
    for (const auto& v : kPass1Variants) {
        if (!v.is_cmpgt) {
            continue;
        }
        auto txt = make_synthetic_text(6144u, 3);
        for (uint32_t d : {1u, 2u, 3u, 4u, 5u, 100u}) {
            AlignedBuf table((size_t(1) << 8) * 8u * static_cast<size_t>(v.W), 0);
            AlignedBuf hbuf((5000u + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
            AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
            const uint32_t* cm = cand.u32();
            const uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;

            CandStream got, ref;
            uint32_t cur = 1u;
            const uint32_t end = 5000u;
            bool stopped_at_d = (d <= 1u);
            while (cur < end) {
                bulatlz_pass1_ctx ctx{};
                ctx.src      = txt.data();
                ctx.table    = table.u8();
                ctx.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
                ctx.cand     = cand.u32();
                ctx.lut      = lut.u8();
                ctx.cur      = cur;
                ctx.end      = end;
                ctx.cap      = 3840u;
                ctx.shift    = pass1_shift(v.N, v.W, 8);
                ctx.dictsize = d;

                const size_t n = v.fn(&ctx);
                if (cur < d && ctx.cur == d) {
                    stopped_at_d = true;
                }
                for (size_t i = 0; i < n; ++i) {
                    got.cur.push_back(cc[i]);
                    got.match.push_back(cm[i]);
                }
                if (ctx.cur <= cur) {
                    stopped_at_d = false;
                    break;
                }
                cur = ctx.cur;
            }
            ref_pass1_full(txt.data(), 1u, end, v.W, 8, d, ref, v.N);
            const bool pass = stopped_at_d &&
                              cmp_u32_vec("cur", got.cur, ref.cur) &&
                              cmp_u32_vec("match", got.match, ref.match);
            std::printf("[%s] pass1_dict_cross_%s_d%u (ncand=%zu)\n",
                        pass ? "PASS" : "FAIL", v.name, d, got.cur.size());
            ok &= pass;
        }
    }

    // 5. Small and odd Pass 2 counts (1, 2, 3, 5) with forced >=M long matches in every slot
    for (int M : {32, 64}) {
        for (uint32_t count : {1u, 2u, 3u, 5u}) {
            std::vector<uint8_t> src(4096, 'M');
            AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
            AlignedBuf out_asm(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
            AlignedBuf out_ref(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
            uint32_t* cm = cand.u32();
            uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;
            cc[-1] = std::numeric_limits<uint32_t>::max();

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t a = i * 320u + 16u;
                const uint32_t b = a + 160u;
                if (i != count - 1u) {
                    src[b + static_cast<uint32_t>(M) + 6u + i * 19u] = '!';
                }
                cc[i] = a;
                cm[i] = b;
            }

            bulatlz_pass2_ctx ca{};
            ca.src           = src.data();
            ca.cand          = cand.u32();
            ca.out           = out_asm.u32();
            ca.ncand         = count;
            ca.end           = 3072;
            ca.max_match_len = 140;
            ca.min_match_len = 5;
            bulatlz_pass2_ctx cr = ca;
            cr.out      = out_ref.u32();

            const size_t nr = opt_mf_pass2_ref(&cr);
            const size_t na = (M == 32) ? bulatlz_asm_opt_mf_pass2_m32_avx2(&ca)
                                        : bulatlz_asm_opt_mf_pass2_m64_avx2(&ca);

            bool pass = (nr == na && na == ca.nout);
            for (size_t i = 0; pass && i < nr; ++i) {
                if (out_asm.u32()[i] != out_ref.u32()[i] ||
                    out_asm.u32()[i + BULATLZ_OUT_STRIDE_U32] != out_ref.u32()[i + BULATLZ_OUT_STRIDE_U32] ||
                    out_asm.u32()[i + 2u * BULATLZ_OUT_STRIDE_U32] != out_ref.u32()[i + 2u * BULATLZ_OUT_STRIDE_U32]) {
                    pass = false;
                }
            }
            std::printf("[%s] pass2_small_long_m%d_n%u (nout=%zu)\n",
                        pass ? "PASS" : "FAIL", M, count, na);
            ok &= pass;
        }
    }

    // 6. Direct hardware guard-page test for Pass 2 M=32/64 with 0 bytes padding past `end`
    //    on long matches ending flush against PAGE_NOACCESS / PROT_NONE.
    {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        const size_t page_sz = static_cast<size_t>(si.dwPageSize);
        const size_t usable  = 4u * page_sz;
        uint8_t*     raw     = static_cast<uint8_t*>(
            VirtualAlloc(nullptr, usable + page_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        assert(raw != nullptr);
        DWORD old_prot = 0u;
        assert(VirtualProtect(raw + usable, page_sz, PAGE_NOACCESS, &old_prot) != 0);
#else
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t usable  = 4u * page_sz;
#  if defined(MAP_ANONYMOUS)
        const int anon_flag = MAP_ANONYMOUS;
#  else
        const int anon_flag = MAP_ANON;
#  endif
        uint8_t* raw = static_cast<uint8_t*>(
            mmap(nullptr, usable + page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | anon_flag, -1, 0));
        assert(raw != MAP_FAILED);
        assert(mprotect(raw + usable, page_sz, PROT_NONE) == 0);
#endif
        AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
        AlignedBuf out_asm(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
        AlignedBuf out_ref(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
        uint32_t*  cm = cand.u32();
        uint32_t*  cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;
        cc[-1]        = std::numeric_limits<uint32_t>::max();

        bool guard_pass = true;
        for (int M : {32, 64}) {
            const uint32_t uM          = static_cast<uint32_t>(M);
            const uint32_t match_lens[] = {uM, uM + 1u, uM + 31u, uM + 32u, uM + 33u, 256u, 258u, 1000u};
            for (uint32_t mlen : match_lens) {
                for (int mode = 0; mode < 3; ++mode) {
                    // mode 0: exact EOF match (len == limit == end - cur)
                    // mode 1: mismatch at very last byte (len == end - cur - 1)
                    // mode 2: max_match_len clamp with mismatch in middle of final 32B tail
                    const uint32_t gap      = 128u;
                    const uint32_t total_sz = mlen + gap + mlen;
                    assert(total_sz <= usable);
                    uint8_t* const buf = raw + (usable - total_sz);
                    std::memset(buf, 'Z', total_sz);
                    const uint32_t match_pos = 0u;
                    const uint32_t cur_pos   = total_sz - mlen;
                    if (mode == 1) {
                        buf[total_sz - 1u] = '!';
                    } else if (mode == 2 && mlen > uM) {
                        buf[cur_pos + mlen - 1u] = '@';
                        if (mlen > uM + 1u) {
                            buf[cur_pos + mlen - 2u] = '#';
                        }
                    }

                    // Test both odd (1) and even (2) candidate counts with prefetch sentinels at cur_pos (== end - mlen <= end - M)
                    for (uint32_t ncand : {1u, 2u}) {
                        for (uint32_t i = 0u; i < ncand; ++i) {
                            cc[i] = cur_pos;
                            cm[i] = match_pos + i;
                        }
                        for (uint32_t i = 0u; i < BULATLZ_PASS2_PREFETCH_DIST; ++i) {
                            cm[ncand + i] = cur_pos;
                        }
                        bulatlz_pass2_ctx ca{};
                        ca.src           = buf;
                        ca.cand          = cand.u32();
                        ca.out           = out_asm.u32();
                        ca.ncand         = ncand;
                        ca.end           = total_sz;
                        ca.max_match_len = (mode == 2 && mlen > uM) ? (mlen - 1u) : 65536u;
                        ca.min_match_len = 5u;
                        bulatlz_pass2_ctx cr = ca;
                        cr.out               = out_ref.u32();

                        const size_t nr = opt_mf_pass2_ref(&cr);
                        const size_t na = (M == 32) ? bulatlz_asm_opt_mf_pass2_m32_avx2(&ca)
                                                    : bulatlz_asm_opt_mf_pass2_m64_avx2(&ca);
                        if (nr != na || na != ca.nout) {
                            guard_pass = false;
                        }
                        for (size_t i = 0u; guard_pass && i < nr; ++i) {
                            if (out_asm.u32()[i] != out_ref.u32()[i] ||
                                out_asm.u32()[i + BULATLZ_OUT_STRIDE_U32] != out_ref.u32()[i + BULATLZ_OUT_STRIDE_U32] ||
                                out_asm.u32()[i + 2u * BULATLZ_OUT_STRIDE_U32] != out_ref.u32()[i + 2u * BULATLZ_OUT_STRIDE_U32]) {
                                guard_pass = false;
                            }
                        }
                    }
                }
            }
        }
#ifdef _WIN32
        assert(VirtualFree(raw, 0u, MEM_RELEASE) != 0);
#else
        assert(munmap(raw, usable + page_sz) == 0);
#endif
        std::printf("[%s] pass2_guard_page_zero_overrun (M=32/64, lens=M..1000)\n",
                    guard_pass ? "PASS" : "FAIL");
        ok &= guard_pass;
    }

    return ok;
}

bool verify_e2e_case(const char* name, const uint8_t* src, uint32_t size,
                     const Pass1Variant& v, int M, int HB, uint32_t cap,
                     uint32_t maxlen, uint32_t minlen, uint32_t dictsize) {
    constexpr uint32_t kHmax = 8192;
    const size_t tbytes      = (size_t(1) << HB) * 8u * static_cast<size_t>(v.W);
    AlignedBuf table(tbytes, 0);
    AlignedBuf hbuf((kHmax + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
    AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
    AlignedBuf out(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
    AlignedBuf lut(4096, 0);
    build_pass1_lut(lut.u8());

    uint32_t* cm = cand.u32();
    uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;
    cc[-1]       = std::numeric_limits<uint32_t>::max();

    const uint32_t limit = size - 128u;
    const bulatlz_pass2_kernel_fn p2 = (M == 32) ? &bulatlz_asm_opt_mf_pass2_m32_avx2
                                       : &bulatlz_asm_opt_mf_pass2_m64_avx2;

    CandStream  got_c;
    MatchStream got_m;

    uint32_t cur = 1;
    while (cur < limit) {
        bulatlz_pass1_ctx c1{};
        c1.src      = src;
        c1.table    = table.u8();
        c1.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
        c1.cand     = cand.u32();
        c1.lut      = lut.u8();
        c1.cur      = cur;
        c1.end      = (cur + kHmax < limit) ? (cur + kHmax) : limit;
        c1.cap      = cap;
        c1.shift    = pass1_shift(v.N, v.W, HB);
        c1.dictsize = dictsize;

        const size_t n = v.fn(&c1);
        if (n != c1.ncand || c1.cur <= cur) {
            std::fprintf(stderr, "[FAIL] %s (%s): invalid p1 state ret=%zu ncand=%u cur=%u->%u\n",
                         name, v.name, n, c1.ncand, cur, c1.cur);
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            got_c.cur.push_back(cc[i]);
            got_c.match.push_back(cm[i]);
        }

        // Zero prefetch tail past n candidates
        std::memset(cm + n, 0, BULATLZ_PASS2_PREFETCH_DIST * sizeof(uint32_t));

        bulatlz_pass2_ctx c2{};
        c2.src           = src;
        c2.cand          = cand.u32();
        c2.out           = out.u32();
        c2.ncand         = static_cast<uint32_t>(n);
        c2.end           = size;
        c2.max_match_len = maxlen;
        c2.min_match_len = minlen;

        const size_t nout = p2(&c2);
        if (nout != c2.nout) {
            std::fprintf(stderr, "[FAIL] %s (%s): p2 return mismatch ret=%zu nout=%u\n",
                         name, v.name, nout, c2.nout);
            return false;
        }
        const uint32_t* o = out.u32();
        for (size_t i = 0; i < nout; ++i) {
            got_m.cur.push_back(o[i]);
            got_m.match.push_back(o[i + BULATLZ_OUT_STRIDE_U32]);
            got_m.len.push_back(o[i + 2u * BULATLZ_OUT_STRIDE_U32]);
        }
        cur = c1.cur;
    }

    CandStream  ref_c;
    MatchStream ref_m;
    ref_pass1_full(src, 1, limit, v.W, HB, dictsize, ref_c, v.N);
    ref_pass2_full(src, size, ref_c, maxlen, minlen, ref_m);

    bool ok = cmp_u32_vec("cand.cur", got_c.cur, ref_c.cur) &&
              cmp_u32_vec("cand.match", got_c.match, ref_c.match) &&
              cmp_u32_vec("out.cur", got_m.cur, ref_m.cur) &&
              cmp_u32_vec("out.match", got_m.match, ref_m.match) &&
              cmp_u32_vec("out.len", got_m.len, ref_m.len);

    for (size_t i = 0; ok && i < got_c.cur.size(); ++i) {
        const uint32_t c = got_c.cur[i];
        const uint32_t m = got_c.match[i];
        if (m == 0 || c <= m || (c - m) >= dictsize) {
            std::fprintf(stderr, "[FAIL] %s (%s): invalid cand[%zu] cur=%u match=%u dictsize=%u\n",
                         name, v.name, i, c, m, dictsize);
            ok = false;
        }
    }
    for (size_t i = 0; ok && i < got_m.cur.size(); ++i) {
        const uint32_t c = got_m.cur[i];
        const uint32_t m = got_m.match[i];
        if (m == 0 || c <= m || (c - m) >= dictsize) {
            std::fprintf(stderr, "[FAIL] %s (%s): invalid match[%zu] cur=%u match=%u dictsize=%u\n",
                         name, v.name, i, c, m, dictsize);
            ok = false;
        }
    }

    std::printf("[%s] %-16s %-8s M=%2d HB=%2d d=%u cap=%4u | cand=%7zu out=%6zu\n",
                ok ? "PASS" : "FAIL", name, v.name, M, HB, dictsize, cap,
                got_c.cur.size(), got_m.cur.size());
    return ok;
}

bool verify_w32_way_boundaries() {
    bool ok = true;
    AlignedBuf lut(4096);
    build_pass1_lut(lut.u8());

    const auto run_w32_case = [&](const char* label, const Pass1Variant& v,
                                  const std::vector<uint8_t>& src, uint32_t end,
                                  int HB, uint32_t dictsize) -> bool {
        const size_t tbytes = (size_t(1) << HB) * 8u * static_cast<size_t>(v.W);
        AlignedBuf table(tbytes, 0);
        AlignedBuf hbuf((end + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
        AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
        const uint32_t* cm = cand.u32();
        const uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;

        CandStream got, ref;
        uint32_t cur = 1u;
        while (cur < end) {
            bulatlz_pass1_ctx ctx{};
            ctx.src      = src.data();
            ctx.table    = table.u8();
            ctx.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
            ctx.cand     = cand.u32();
            ctx.lut      = lut.u8();
            ctx.cur      = cur;
            ctx.end      = end;
            ctx.cap      = 1024u;
            ctx.shift    = pass1_shift(v.N, v.W, HB);
            ctx.dictsize = dictsize;

            const size_t n = v.fn(&ctx);
            if (n != ctx.ncand || ctx.cur <= cur) {
                std::fprintf(stderr, "[FAIL] %s (%s): invalid state ret=%zu ncand=%u cur=%u->%u\n",
                             label, v.name, n, ctx.ncand, cur, ctx.cur);
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                got.cur.push_back(cc[i]);
                got.match.push_back(cm[i]);
            }
            cur = ctx.cur;
        }
        ref_pass1_full(src.data(), 1u, end, v.W, HB, dictsize, ref, v.N);
        return cmp_u32_vec(label, got.cur, ref.cur) &&
               cmp_u32_vec(label, got.match, ref.match);
    };

    // Helper: write a record at pos with constant 5-byte prefix and controlled tag bytes at pos + (N - 1)
    // For N=5, prefix is bytes 0..4 and tag is bytes 4..7 (byte 4 overlaps, so tag[0] is fixed 'P' for N=5?
    // Wait: for N=5 tag[0] == prefix[4], so L>=1 automatically on every collision; for N=4 tag[0] == prefix[3] too!
    // Testing exact tag match lengths L in {1, 2, 3, 4} covers every valid collision length!)
    // Actually we ALSO test L=0 via hash collision when HB=1 (different prefix bytes hashing to the same bucket).
    for (const auto& v : kPass1Variants) {
        if (v.W != 32) {
            continue;
        }
        const uint32_t tag_off = static_cast<uint32_t>(v.N - 1);

        // A. Single strictly-improving match placed at every way w in 0..32 (32 verifies eviction) for L in 1..4
        bool way_ok = true;
        for (int w = 0; w <= 32 && way_ok; ++w) {
            for (int target_L = 1; target_L <= 4 && way_ok; ++target_L) {
                constexpr uint32_t kStride = 16u;
                const uint32_t num_recs    = static_cast<uint32_t>(w) + 2u;
                const uint32_t end         = 16u + num_recs * kStride;
                std::vector<uint8_t> src(end + 256u);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = static_cast<uint8_t>(0x10u + ((i * 73u + 19u) & 0x7Fu));
                }

                // Target prefix + query tag
                const uint8_t pref[5] = {0x91u, 0xA2u, 0xB3u, 0xC4u, 0xD5u};
                const uint8_t qtag[4] = {pref[tag_off], 0xE1u, 0xE2u, 0xE3u};

                auto write_rec = [&](uint32_t p, int match_L) {
                    for (uint32_t k = 0; k < static_cast<uint32_t>(v.N); ++k) {
                        src[p + k] = pref[k];
                    }
                    for (int k = 1; k < 4; ++k) {
                        src[p + tag_off + static_cast<uint32_t>(k)] =
                            (k < match_L) ? qtag[k] : static_cast<uint8_t>(qtag[k] ^ 0x5Au);
                    }
                };

                // Record 0 is the target match (will end up at way `w`), records 1..w are L=1 fillers,
                // record w+1 is the query (match_L=4 with qtag).
                write_rec(16u, target_L);
                for (int j = 1; j <= w; ++j) {
                    write_rec(16u + static_cast<uint32_t>(j) * kStride, 1);
                }
                write_rec(16u + static_cast<uint32_t>(w + 1) * kStride, 4);

                way_ok &= run_w32_case("w32_way_sweep", v, src, end, 10, end + 64u);
            }
        }
        std::printf("[%s] w32_way_sweep_0..32_%s\n", way_ok ? "PASS" : "FAIL", v.name);
        ok &= way_ok;

        // B. Staircase Pareto across all 4 chunks + HB=1 L=0 collisions + bit-31 L=1/2/3/4
        {
            constexpr uint32_t kStride = 16u;
            const uint32_t num_recs    = 40u;
            const uint32_t end         = 16u + num_recs * kStride;
            std::vector<uint8_t> src(end + 256u);
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] = static_cast<uint8_t>(0x20u + ((i * 53u + 7u) & 0x3Fu));
            }
            const uint8_t pref[5] = {0x81u, 0x82u, 0x83u, 0x84u, 0x85u};
            const uint8_t qtag[4] = {pref[tag_off], 0xF1u, 0xF2u, 0xF3u};

            // Place staircase records so query at rec 39 sees:
            //   way 31 (rec 7):  L=4 (tests bit 31!)
            //   way 25 (rec 13): L=4
            //   way 20 (rec 18): L=3
            //   way 16 (rec 22): L=2 (dominated by way 11? No, way 16 comes after way 11 -> dominated!)
            //   way 11 (rec 27): L=2
            //   way  2 (rec 36): L=1
            //   plus rec 0..38 all collide into bucket (HB=1 mixes L=0 too)
            for (uint32_t r = 0; r < num_recs; ++r) {
                const uint32_t p = 16u + r * kStride;
                for (uint32_t k = 0; k < static_cast<uint32_t>(v.N); ++k) {
                    src[p + k] = pref[k];
                }
                int L = 1;
                if (r == 7u || r == 13u || r == 39u) {
                    L = 4;
                } else if (r == 18u) {
                    L = 3;
                } else if (r == 22u || r == 27u) {
                    L = 2;
                }
                for (int k = 1; k < 4; ++k) {
                    src[p + tag_off + static_cast<uint32_t>(k)] =
                        (k < L) ? qtag[k] : static_cast<uint8_t>(qtag[k] ^ 0x33u);
                }
            }

            bool stair_ok = run_w32_case("w32_stair_hb10", v, src, end, 10, end + 64u);
            stair_ok &= run_w32_case("w32_stair_hb1", v, src, end, 1, end + 64u);
            std::printf("[%s] w32_staircase_%s\n", stair_ok ? "PASS" : "FAIL", v.name);
            ok &= stair_ok;
        }

        // C. Full 32-slot L=4 emission and dictsize cutoffs across every chunk boundary (0..31)
        {
            constexpr uint32_t kStride = 16u;
            const uint32_t num_recs    = 40u;
            const uint32_t end         = 16u + num_recs * kStride;
            std::vector<uint8_t> src(end + 256u, static_cast<uint8_t>('A'));
            bool cut_ok = true;
            const uint32_t cut_slots[] = {1u, 7u, 8u, 9u, 15u, 16u, 17u, 23u, 24u, 25u, 31u, 32u, 33u};
            for (uint32_t k : cut_slots) {
                cut_ok &= run_w32_case("w32_all32_cut", v, src, end, 6, k);
            }
            std::printf("[%s] w32_chunk_cutoffs_%s\n", cut_ok ? "PASS" : "FAIL", v.name);
            ok &= cut_ok;
        }
    }

    return ok;
}

bool verify_pass1_insert_kernels() {
    bool ok = true;
    AlignedBuf lut(4096);
    build_pass1_lut(lut.u8());

    // 1. Empty calls (cur == end and cur > end) with NULL pointers must never dereference
    for (const auto& v : kPass1Variants) {
        bulatlz_pass1_ctx eq{};
        eq.cur   = 10u;
        eq.end   = 10u;
        eq.ncand = 777u;
        const size_t r1 = v.insert_fn(&eq);

        bulatlz_pass1_ctx gt{};
        gt.cur   = 25u;
        gt.end   = 10u;
        gt.ncand = 888u;
        const size_t r2 = v.insert_fn(&gt);

        const bool pass = (r1 == 0u && eq.ncand == 0u && eq.cur == 10u &&
                           r2 == 0u && gt.ncand == 0u && gt.cur == 25u);
        std::printf("[%s] pass1_insert_empty_%s\n", pass ? "PASS" : "FAIL", v.name);
        ok &= pass;
    }

    // 2. Bit-exact hash-table memcmp + post-insert candidate-stream parity vs full Pass 1
    auto txt = make_synthetic_text(8192u, 123u);
    std::vector<uint8_t> rep_a(4096u + 256u, static_cast<uint8_t>('A'));

    const uint32_t edge_lens[] = {
        1u, 2u, 3u, 4u, 5u, 6u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 66u, 127u, 128u, 129u, 255u, 513u, 2048u
    };

    for (const auto& v : kPass1Variants) {
        bool all_edges_ok = true;
        for (int HB : {2, 6}) {
            const size_t tbytes = (size_t(1) << HB) * 8u * static_cast<size_t>(v.W);
            for (int src_kind = 0; src_kind < 2 && all_edges_ok; ++src_kind) {
                const uint8_t* src = (src_kind == 0) ? txt.data() : rep_a.data();
                for (uint32_t len : edge_lens) {
                    const uint32_t start = (len == 17u) ? 17u : 1u;
                    const uint32_t mid   = start + len;
                    const uint32_t end   = mid + 256u;
                    const uint32_t shift = pass1_shift(v.N, v.W, HB);

                    AlignedBuf table_ins(tbytes, 0);
                    AlignedBuf table_full(tbytes, 0);
                    AlignedBuf hbuf((end + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
                    AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);

                    // Insert-only on [start .. mid) with NULL hbuf/cand/lut and 0 cap/dictsize
                    bulatlz_pass1_ctx ci{};
                    ci.src      = src;
                    ci.table    = table_ins.u8();
                    ci.hbuf     = nullptr;
                    ci.cand     = nullptr;
                    ci.lut      = nullptr;
                    ci.cur      = start;
                    ci.end      = mid;
                    ci.cap      = 0u;
                    ci.shift    = shift;
                    ci.ncand    = 555u;
                    ci.dictsize = 0u;
                    const size_t ret_ins = v.insert_fn(&ci);
                    if (ret_ins != 0u || ci.ncand != 0u || ci.cur != mid) {
                        std::fprintf(stderr, "  [FAIL] insert_%s HB=%d len=%u bad state ret=%zu ncand=%u cur=%u\n",
                                     v.name, HB, len, ret_ins, ci.ncand, ci.cur);
                        all_edges_ok = false;
                        break;
                    }

                    // Full Pass 1 on [start .. mid) into table_full
                    uint32_t cur = start;
                    while (cur < mid) {
                        bulatlz_pass1_ctx cf{};
                        cf.src      = src;
                        cf.table    = table_full.u8();
                        cf.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
                        cf.cand     = cand.u32();
                        cf.lut      = lut.u8();
                        cf.cur      = cur;
                        cf.end      = mid;
                        cf.cap      = 1024u;
                        cf.shift    = shift;
                        cf.dictsize = end;
                        (void)v.fn(&cf);
                        cur = cf.cur;
                    }

                    if (std::memcmp(table_ins.u8(), table_full.u8(), tbytes) != 0) {
                        std::fprintf(stderr, "  [FAIL] insert_%s HB=%d kind=%d len=%u table memcmp mismatch!\n",
                                     v.name, HB, src_kind, len);
                        all_edges_ok = false;
                        break;
                    }

                    // Continue full Pass 1 on [mid .. end) from both tables and compare candidate streams
                    auto run_tail = [&](AlignedBuf& tbl, CandStream& cs) {
                        const uint32_t* cm = cand.u32();
                        const uint32_t* cc = cand.u32() + BULATLZ_CAND_STRIDE_U32;
                        uint32_t p = mid;
                        while (p < end) {
                            bulatlz_pass1_ctx c{};
                            c.src      = src;
                            c.table    = tbl.u8();
                            c.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf.u32();
                            c.cand     = cand.u32();
                            c.lut      = lut.u8();
                            c.cur      = p;
                            c.end      = end;
                            c.cap      = 1024u;
                            c.shift    = shift;
                            c.dictsize = 1024u;
                            const size_t n = v.fn(&c);
                            for (size_t i = 0; i < n; ++i) {
                                cs.cur.push_back(cc[i]);
                                cs.match.push_back(cm[i]);
                            }
                            p = c.cur;
                        }
                    };

                    CandStream cs_ins, cs_full;
                    run_tail(table_ins, cs_ins);
                    run_tail(table_full, cs_full);
                    if (!cmp_u32_vec("ins_tail.cur", cs_ins.cur, cs_full.cur) ||
                        !cmp_u32_vec("ins_tail.match", cs_ins.match, cs_full.match) ||
                        std::memcmp(table_ins.u8(), table_full.u8(), tbytes) != 0) {
                        all_edges_ok = false;
                        break;
                    }
                }
            }
        }
        std::printf("[%s] pass1_insert_parity_%s\n", all_edges_ok ? "PASS" : "FAIL", v.name);
        ok &= all_edges_ok;
    }

    return ok;
}

bool run_verification_suite() {
    std::printf("=== Verification Suite (Pass 1 L4/L5 W=8/16/32 + Insert-Only + Pass 2 SoA) ===\n");
    bool ok = verify_empty_and_small();
    ok &= verify_pass1_insert_kernels();
    ok &= verify_w32_way_boundaries();

    const uint32_t n = 16384u;
    std::vector<uint8_t> buf(n + 4096u, 0x55);

    // 1. all_A (heavy L==4 + P2_SLOW + maxlen clamp)
    std::fill(buf.begin(), buf.begin() + n, static_cast<uint8_t>('A'));
    for (const auto& v : kPass1Variants) {
        for (int M : {32, 64}) {
            ok &= verify_e2e_case("all_A_max258", buf.data(), n, v, M, 6, 1024, 258, static_cast<uint32_t>(v.N), n);
        }
        if (v.W == 8) {
            ok &= verify_e2e_case("all_A_max64",  buf.data(), n, v, 64, 6, 1024, 64,  static_cast<uint32_t>(v.N), n);
            ok &= verify_e2e_case("all_A_max100", buf.data(), n, v, 64, 6, 1024, 100, static_cast<uint32_t>(v.N), n);
        }
    }

    // 2. all_zero (hits zero-initialized hash slots; rejects pos == 0)
    std::fill(buf.begin(), buf.begin() + n, uint8_t{0});
    for (const auto& v : kPass1Variants) {
        for (int M : {32, 64}) {
            ok &= verify_e2e_case("all_zero", buf.data(), n, v, M, 6, 1024, 258, static_cast<uint32_t>(v.N), n);
        }
    }

    // 3. High-bit alphabet with tiny HB=2 (extreme collisions & mixed L=0..4)
    {
        const uint8_t alph[5] = {0x00, 0x01, 0x7F, 0x80, 0xFF};
        uint64_t s = 123456789ull;
        for (uint32_t i = 0; i < n; ++i) {
            s      = s * 6364136223846793005ull + 1ull;
            buf[i] = alph[(s >> 56) % 5u];
        }
        std::fill(buf.begin() + n, buf.end(), uint8_t{0xAA});
        for (const auto& v : kPass1Variants) {
            for (int M : {32, 64}) {
                ok &= verify_e2e_case("highbit_hb2", buf.data(), n, v, M, 2, 1024, 1024, static_cast<uint32_t>(v.N), n);
            }
        }
    }

    // 4. Exact boundary lengths around 0..258
    {
        uint64_t s = 987654321ull;
        for (uint32_t i = 0; i < n; ++i) {
            s      = s * 6364136223846793005ull + 1ull;
            buf[i] = static_cast<uint8_t>(s >> 56);
        }
        const uint32_t lens[] = {4, 5, 6, 7, 8, 31, 32, 33, 62, 63, 64, 65,
                                 95, 96, 97, 127, 128, 129, 255, 256, 258};
        uint32_t pos = 512;
        for (uint32_t L : lens) {
            std::memcpy(buf.data() + pos, buf.data() + 100, L);
            buf[pos + L] = static_cast<uint8_t>(buf[100 + L] ^ 0x80u);
            pos += L + 17u;
        }
        for (const auto& v : kPass1Variants) {
            for (int M : {32, 64}) {
                ok &= verify_e2e_case("boundary_lens", buf.data(), n, v, M, 4, 1024, 258, static_cast<uint32_t>(v.N), n);
            }
        }
    }

    // 5. Batch-cap stress (tight cap = unroll*W, plus cap = 64)
    {
        auto txt = make_synthetic_text(65536u, 7);
        for (const auto& v : kPass1Variants) {
            ok &= verify_e2e_case("cap_tight", txt.data(), 65536u, v, 64, 10,
                                  v.unroll * static_cast<uint32_t>(v.W), 258, static_cast<uint32_t>(v.N), 65536u);
            ok &= verify_e2e_case("cap_64",    txt.data(), 65536u, v, 32, 10,
                                  64u, 258, static_cast<uint32_t>(v.N), 65536u);
        }
    }

    // 6. Realistic synthetic text (256 KiB) across all variants
    {
        auto txt = make_synthetic_text(262144u, 1);
        for (const auto& v : kPass1Variants) {
            for (int M : {32, 64}) {
                ok &= verify_e2e_case("synth_256k", txt.data(), 262144u, v, M,
                                      14 - (pass1_row_log2(v.W) - 6), 1024, 1024, static_cast<uint32_t>(v.N), 262144u);
            }
        }
    }

    // 7. Exact dictionary distance boundaries (D-1, D, D+1) + periodic small distances
    {
        const uint32_t bsz = 12288u;
        std::vector<uint8_t> dbuf(bsz + 4096u, 0xCC);
        uint64_t s = 42424242ull;
        for (uint32_t i = 0; i < bsz; ++i) {
            s       = s * 6364136223846793005ull + 1ull;
            dbuf[i] = static_cast<uint8_t>(s >> 56);
        }
        std::memset(dbuf.data() + 100, 'X', 32);
        for (uint32_t i = 0; i < 32; ++i) {
            dbuf[200 + i] = static_cast<uint8_t>('A' + (i % 2u));
            dbuf[300 + i] = static_cast<uint8_t>('a' + (i % 7u));
            dbuf[400 + i] = static_cast<uint8_t>('0' + (i % 8u));
        }
        const uint32_t exact_dists[] = {16u, 64u, 256u, 4096u};
        uint32_t base = 600u;
        for (uint32_t d : exact_dists) {
            for (int delta : {-1, 0, 1}) {
                const uint32_t dist = static_cast<uint32_t>(static_cast<int>(d) + delta);
                for (uint32_t k = 0; k < 8u; ++k) {
                    const uint8_t v = static_cast<uint8_t>(0x30u + ((base + k) & 0x3Fu));
                    dbuf[base + k]        = v;
                    dbuf[base + dist + k] = v;
                }
                base += dist + 24u;
            }
        }
        const uint32_t test_ds[] = {1u, 2u, 7u, 8u, 16u, 64u, 256u, 4096u};
        for (const auto& v : kPass1Variants) {
            for (uint32_t d : test_ds) {
                char label[32];
                std::snprintf(label, sizeof(label), "dist_b_%u", d);
                ok &= verify_e2e_case(label, dbuf.data(), bsz, v, 32, 8, 1024, 258, static_cast<uint32_t>(v.N), d);
                if (d == 1u && (std::strcmp(v.name, "l5_w8") == 0 || std::strcmp(v.name, "l4_w8") == 0)) {
                    CandStream c1_check;
                    ref_pass1_full(dbuf.data(), 1, bsz - 128u, v.W, 8, 1u, c1_check, v.N);
                    if (!c1_check.cur.empty()) {
                        std::fprintf(stderr, "[FAIL] dist_b_1 %s expected 0 cands, got %zu\n",
                                     v.name, c1_check.cur.size());
                        ok = false;
                    }
                }
            }
        }
    }

    // 8. Window crossing inside batch (4096) and between batches (12000) + high-bit dictsize
    {
        auto txt = make_synthetic_text(65536u, 7);
        for (const auto& v : kPass1Variants) {
            for (int M : {32, 64}) {
                ok &= verify_e2e_case("win_4096",  txt.data(), 65536u, v, M, 10, 1024, 258, static_cast<uint32_t>(v.N), 4096u);
                ok &= verify_e2e_case("win_12000", txt.data(), 65536u, v, M, 10, 1024, 258, static_cast<uint32_t>(v.N), 12000u);
            }
            ok &= verify_e2e_case("dict_highbit", txt.data(), 16384u, v, 64, 8, 1024, 258, static_cast<uint32_t>(v.N), 0x80000001u);
            ok &= verify_e2e_case("dict_u32max",  txt.data(), 16384u, v, 64, 8, 1024, 258, static_cast<uint32_t>(v.N),
                                  std::numeric_limits<uint32_t>::max());
        }
    }

    // 9. Zero-RAM virtual-memory verification of > 4 GiB up to 32 GiB table offsets (*8 SIB scale)
    {
        if constexpr (sizeof(size_t) >= 8) {
            constexpr size_t kReserveBytes = size_t{1} << 35; // 32 GiB virtual address space
            uint8_t* vbase                 = nullptr;
            size_t   page_sz               = 4096u;
#ifdef _WIN32
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            page_sz = static_cast<size_t>(si.dwPageSize);
            vbase   = static_cast<uint8_t*>(
                VirtualAlloc(nullptr, kReserveBytes, MEM_RESERVE, PAGE_NOACCESS));
#else
            const long ps = sysconf(_SC_PAGESIZE);
            if (ps > 0) {
                page_sz = static_cast<size_t>(ps);
            }
            int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
            flags |= MAP_NORESERVE;
#endif
            void* p = mmap(nullptr, kReserveBytes, PROT_NONE, flags, -1, 0);
            if (p != MAP_FAILED) {
                vbase = static_cast<uint8_t*>(p);
            }
#endif
            if (vbase == nullptr) {
                std::printf("[SKIP] pass1_32gib_offsets (OS declined 32 GiB virtual reservation)\n");
            } else {
                AlignedBuf lut32(4096);
                build_pass1_lut(lut32.u8());
                AlignedBuf hbuf32((256u + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
                AlignedBuf cand32(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);

                for (const auto& v : kPass1Variants) {
                    const int      qlog   = pass1_qword_row_log2(v.W);
                    const int      max_hb = 32 - qlog; // 29 (W=8), 28 (W=16), 27 (W=32) -> 32 GiB
                    const uint32_t shift  = pass1_shift(v.N, v.W, max_hb); // 0 (N=4), 32 (N=5)
                    const uint32_t qmask  = ~static_cast<uint32_t>(v.W - 1);

                    // Pick a 2-byte periodic pattern {b0, b1} (b0 != b1) whose even and odd
                    // hashes BOTH land in [16 GiB, 32 GiB) (bit 31 of qoff set -> tests unsigned
                    // 32-bit zero-extension into 64-bit *8 addressing) in two distinct rows.
                    uint8_t  b0 = 0, b1 = 0;
                    uint64_t off0 = 0, off1 = 0;
                    bool     found = false;
                    for (uint32_t a = 1u; a < 256u && !found; ++a) {
                        for (uint32_t b = 1u; b < 256u && !found; ++b) {
                            if (a == b) {
                                continue;
                            }
                            const uint32_t w0_32 = a | (b << 8) | (a << 16) | (b << 24);
                            const uint32_t w1_32 = b | (a << 8) | (b << 16) | (a << 24);
                            const uint64_t w0_64 = static_cast<uint64_t>(w0_32) | (static_cast<uint64_t>(w0_32) << 32);
                            const uint64_t w1_64 = static_cast<uint64_t>(w1_32) | (static_cast<uint64_t>(w1_32) << 32);
                            const uint32_t q0    = (v.N == 4)
                                                       ? (((w0_32 * BULATLZ_HASH4_K32) >> shift) & qmask)
                                                       : (static_cast<uint32_t>((w0_64 * BULATLZ_HASH5_K64) >> shift) & qmask);
                            const uint32_t q1    = (v.N == 4)
                                                       ? (((w1_32 * BULATLZ_HASH4_K32) >> shift) & qmask)
                                                       : (static_cast<uint32_t>((w1_64 * BULATLZ_HASH5_K64) >> shift) & qmask);
                            if (q0 >= 0x80000000u && q1 >= 0x80000000u && q0 != q1) {
                                b0    = static_cast<uint8_t>(a);
                                b1    = static_cast<uint8_t>(b);
                                off0  = static_cast<uint64_t>(q0) * 8ull;
                                off1  = static_cast<uint64_t>(q1) * 8ull;
                                found = true;
                            }
                        }
                    }
                    assert(found && off0 >= (uint64_t{16} << 30) && off0 < kReserveBytes);
                    assert(off1 >= (uint64_t{16} << 30) && off1 < kReserveBytes);

                    const size_t   p0_off = static_cast<size_t>(off0 & ~(static_cast<uint64_t>(page_sz) - 1ull));
                    const size_t   p1_off = static_cast<size_t>(off1 & ~(static_cast<uint64_t>(page_sz) - 1ull));
                    uint8_t* const p0_ptr = vbase + p0_off;
                    uint8_t* const p1_ptr = vbase + p1_off;
                    bool           committed = false;
#ifdef _WIN32
                    committed = (VirtualAlloc(p0_ptr, page_sz, MEM_COMMIT, PAGE_READWRITE) != nullptr) &&
                                (p1_ptr == p0_ptr ||
                                 VirtualAlloc(p1_ptr, page_sz, MEM_COMMIT, PAGE_READWRITE) != nullptr);
#else
                    committed = (mprotect(p0_ptr, page_sz, PROT_READ | PROT_WRITE) == 0) &&
                                (p1_ptr == p0_ptr ||
                                 mprotect(p1_ptr, page_sz, PROT_READ | PROT_WRITE) == 0);
#endif
                    if (!committed) {
                        std::fprintf(stderr, "[FAIL] pass1_32gib_%s: failed to commit pages at 0x%llx/0x%llx\n",
                                     v.name, static_cast<unsigned long long>(off0),
                                     static_cast<unsigned long long>(off1));
                        ok = false;
                        continue;
                    }
                    std::memset(p0_ptr, 0, page_sz);
                    if (p1_ptr != p0_ptr) {
                        std::memset(p1_ptr, 0, page_sz);
                    }

                    // 139 positions (cur=1..139): exercises warm-up, 1x/2x/3x main loop, and mod-2/mod-3 tail
                    constexpr uint32_t kEnd = 140u;
                    std::vector<uint8_t> csrc(kEnd + 256u);
                    for (size_t i = 0; i < csrc.size(); ++i) {
                        csrc[i] = (i & 1u) ? b1 : b0;
                    }
                    const uint32_t* cm = cand32.u32();
                    const uint32_t* cc = cand32.u32() + BULATLZ_CAND_STRIDE_U32;
                    CandStream got;
                    uint32_t cur = 1u;
                    bool case_ok = true;
                    while (cur < kEnd) {
                        bulatlz_pass1_ctx ctx{};
                        ctx.src      = csrc.data();
                        ctx.table    = vbase;
                        ctx.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf32.u32();
                        ctx.cand     = cand32.u32();
                        ctx.lut      = lut32.u8();
                        ctx.cur      = cur;
                        ctx.end      = kEnd;
                        ctx.cap      = 3840u;
                        ctx.shift    = shift;
                        ctx.dictsize = 1024u;
                        const size_t nc = v.fn(&ctx);
                        if (nc != ctx.ncand || ctx.cur <= cur) {
                            case_ok = false;
                            break;
                        }
                        for (size_t i = 0; i < nc; ++i) {
                            got.cur.push_back(cc[i]);
                            got.match.push_back(cm[i]);
                        }
                        cur = ctx.cur;
                    }

                    CandStream expected;
                    for (uint32_t p = 1u; p < kEnd; ++p) {
                        const uint32_t avail = (p > 2u) ? ((p - 1u) / 2u) : 0u;
                        const uint32_t cnt   = std::min<uint32_t>(avail, static_cast<uint32_t>(v.W));
                        for (uint32_t k = 1u; k <= cnt; ++k) {
                            expected.cur.push_back(p);
                            expected.match.push_back(p - 2u * k);
                        }
                    }

                    uint32_t latest_even = 0, latest_odd = 0;
                    std::memcpy(&latest_even, vbase + off0, sizeof(latest_even));
                    std::memcpy(&latest_odd,  vbase + off1, sizeof(latest_odd));
                    case_ok &= (latest_even == kEnd - 2u) && (latest_odd == kEnd - 1u) &&
                               cmp_u32_vec("32gib.cur", got.cur, expected.cur) &&
                               cmp_u32_vec("32gib.match", got.match, expected.match);

                    // Save full Pass 1 rows, zero pages, and verify insert-only kernel produces bit-exact rows at >16 GiB
                    const size_t row_bytes = 8u * static_cast<size_t>(v.W);
                    std::vector<uint8_t> ref_row0(vbase + off0, vbase + off0 + row_bytes);
                    std::vector<uint8_t> ref_row1(vbase + off1, vbase + off1 + row_bytes);
                    std::memset(p0_ptr, 0, page_sz);
                    if (p1_ptr != p0_ptr) {
                        std::memset(p1_ptr, 0, page_sz);
                    }
                    {
                        bulatlz_pass1_ctx ci{};
                        ci.src      = csrc.data();
                        ci.table    = vbase;
                        ci.hbuf     = nullptr;
                        ci.cand     = nullptr;
                        ci.lut      = nullptr;
                        ci.cur      = 1u;
                        ci.end      = kEnd;
                        ci.cap      = 0u;
                        ci.shift    = shift;
                        ci.ncand    = 321u;
                        ci.dictsize = 0u;
                        const size_t ins_rc = v.insert_fn(&ci);
                        case_ok &= (ins_rc == 0u && ci.ncand == 0u && ci.cur == kEnd &&
                                    std::memcmp(vbase + off0, ref_row0.data(), row_bytes) == 0 &&
                                    std::memcmp(vbase + off1, ref_row1.data(), row_bytes) == 0);
                    }

                    std::printf("[%s] pass1_32gib_%s (HB=%d, off=%.2f/%.2f GiB, ncand=%zu)\n",
                                case_ok ? "PASS" : "FAIL", v.name, max_hb,
                                static_cast<double>(off0) / (1024.0 * 1024.0 * 1024.0),
                                static_cast<double>(off1) / (1024.0 * 1024.0 * 1024.0),
                                got.cur.size());
                    ok &= case_ok;

#ifdef _WIN32
                    VirtualFree(p0_ptr, page_sz, MEM_DECOMMIT);
                    if (p1_ptr != p0_ptr) {
                        VirtualFree(p1_ptr, page_sz, MEM_DECOMMIT);
                    }
#else
                    mprotect(p0_ptr, page_sz, PROT_NONE);
                    if (p1_ptr != p0_ptr) {
                        mprotect(p1_ptr, page_sz, PROT_NONE);
                    }
#endif
                }
#ifdef _WIN32
                VirtualFree(vbase, 0, MEM_RELEASE);
#else
                munmap(vbase, kReserveBytes);
#endif
            }
        }
    }

    // 10. AVX2 hash-table aging (opt-mf-table-age.asm) + wrapped/NULL virtual src base across Pass 1/2/3
    //     + synthetic 2/4 GiB Pass 1 -> Age -> Insert -> Pass 1 -> Pass 2 wraparound verification
    {
        auto age_table_ref = [](uint8_t* table, uint64_t rows, int W, uint32_t delta) {
            const size_t row_bytes = 8u * static_cast<size_t>(W);
            for (uint64_t r = 0u; r < rows; ++r) {
                uint32_t* pos = reinterpret_cast<uint32_t*>(table + r * row_bytes);
                for (int i = 0; i < W; ++i) {
                    pos[i] = (pos[i] > delta) ? (pos[i] - delta) : 0u;
                }
            }
        };

        struct AgeVariant {
            const char*                 name;
            int                         W;
            bulatlz_table_age_kernel_fn fn;
        };
        const AgeVariant age_vars[3] = {
            {"age_w8",  8,  &bulatlz_asm_opt_mf_age_w8_avx2},
            {"age_w16", 16, &bulatlz_asm_opt_mf_age_w16_avx2},
            {"age_w32", 32, &bulatlz_asm_opt_mf_age_w32_avx2},
        };
        const uint64_t row_counts[8] = {0u, 1u, 2u, 3u, 4u, 5u, 7u, 1024u};
        const uint32_t deltas[7]     = {0u, 1u, 12345u, 0x7FFF8000u, 0x80000000u, 0xFFFF8000u, 0xFFFFFFFFu};

        bool age_ok = true;
        for (const auto& av : age_vars) {
            const size_t row_bytes = 8u * static_cast<size_t>(av.W);
            for (uint64_t rows : row_counts) {
                const size_t bytes = static_cast<size_t>(rows) * row_bytes;
                AlignedBuf   ref_tbl(bytes + 64u, 0x5Au);
                AlignedBuf   asm_tbl(bytes + 64u, 0x5Au);

                // Deterministic pattern covering 0, 1, delta-1, delta, delta+1, 2GiB, 4GiB-1 + non-zero data[] tags
                uint32_t rng = 0xCAFEBABEu ^ static_cast<uint32_t>(av.W * 131 + rows);
                for (uint64_t r = 0u; r < rows; ++r) {
                    uint32_t* pos  = reinterpret_cast<uint32_t*>(ref_tbl.u8() + r * row_bytes);
                    uint32_t* data = pos + av.W;
                    for (int i = 0; i < av.W; ++i) {
                        rng = rng * 1664525u + 1013904223u;
                        if ((i & 7) == 0) {
                            pos[i] = 0u;
                        } else if ((i & 7) == 1) {
                            pos[i] = 0xFFFFFFFFu;
                        } else if ((i & 7) == 2) {
                            pos[i] = 0x80000000u;
                        } else if ((i & 7) == 3) {
                            pos[i] = 12345u;
                        } else {
                            pos[i] = rng;
                        }
                        rng     = rng * 1664525u + 1013904223u;
                        data[i] = rng ^ 0xA5A55A5Au;
                    }
                }
                std::memcpy(asm_tbl.u8(), ref_tbl.u8(), bytes + 64u);

                for (uint32_t delta : deltas) {
                    AlignedBuf rcopy(bytes + 64u, 0);
                    AlignedBuf acopy(bytes + 64u, 0);
                    std::memcpy(rcopy.u8(), ref_tbl.u8(), bytes + 64u);
                    std::memcpy(acopy.u8(), asm_tbl.u8(), bytes + 64u);

                    age_table_ref(rcopy.u8(), rows, av.W, delta);
                    av.fn((rows == 0u) ? nullptr : acopy.u8(), rows, delta);

                    // Verify entire buffer including trailing 64B canary AND untouched data[] halves
                    if (std::memcmp(rcopy.u8(), acopy.u8(), bytes + 64u) != 0) {
                        age_ok = false;
                    }
                    // Verify data[] halves match original untouched bytes
                    for (uint64_t r = 0u; r < rows; ++r) {
                        const uint8_t* orig_d = ref_tbl.u8() + r * row_bytes + 4u * static_cast<size_t>(av.W);
                        const uint8_t* new_d  = acopy.u8()   + r * row_bytes + 4u * static_cast<size_t>(av.W);
                        if (std::memcmp(orig_d, new_d, 4u * static_cast<size_t>(av.W)) != 0) {
                            age_ok = false;
                        }
                    }
                }
            }
        }
        std::printf("[%s] table_age_w8_w16_w32 (rows=0..1024, deltas=0..UINT32_MAX, data[] untouched)\n",
                    age_ok ? "PASS" : "FAIL");
        ok &= age_ok;

        // 10b. Direct wrapped/NULL virtual src base across Pass 1, Pass 1 insert, Pass 2, and Pass 3
        //      + synthetic 2 GiB (N=4) / 4 GiB (N=5) Pass 1 -> Age -> Insert -> Pass 1 -> Pass 2 wraparound!
        bool virt_ok = true;
        {
            const uint32_t kSliceLen = 4096u;
            const uint32_t kDict     = 1024u;
            const int      kHB       = 8;
            auto           raw_slice = make_synthetic_text(kSliceLen, 2026u);
            // Make second half repeat first half so matches span across prefix and wraparound
            std::memcpy(raw_slice.data() + 2048u, raw_slice.data() + 1024u, 1024u);

            AlignedBuf lut_v(4096u, 0);
            build_pass1_lut(lut_v.u8());
            AlignedBuf hbuf_v((8192u + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
            AlignedBuf cand_ref(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
            AlignedBuf cand_v(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
            AlignedBuf out_ref(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
            AlignedBuf out_v(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
            cand_ref.u32()[BULATLZ_CAND_STRIDE_U32 - 1u] = 0xFFFFFFFFu;
            cand_v.u32()[BULATLZ_CAND_STRIDE_U32 - 1u]   = 0xFFFFFFFFu;

            // Map a dedicated page at a low address if possible, or test arbitrary wraparound virt_base
            // AND exact ctx.src == nullptr by placing buf at logical_offset == (uintptr_t)buf (when < 4GiB)
            // OR testing wrapped 0xFFFF_FFFF_xxxx_xxxx!
            const uintptr_t real_addr = reinterpret_cast<uintptr_t>(raw_slice.data());

            // Test 1: Wraparound virtual base (buf_logical_start near 2 GiB for N=4 / 4 GiB for N=5 ->
            // virt_base = real_addr - buf_logical_start wraps across 0 if real_addr < buf_logical_start,
            // and tests high-32-bit offsets across all 6 Pass 1 / insert kernels + Pass 2 + Pass 3!)
            for (const auto& v : kPass1Variants) {
                const uint32_t base_off = (v.N == 4) ? 0x7FFF8000u : 0xFFFF8000u;
                const uint32_t shift    = pass1_shift(v.N, v.W, kHB);
                const size_t   tbytes   = (size_t(1) << kHB) * 8u * static_cast<size_t>(v.W);
                AlignedBuf     t_ref(tbytes, 0);
                AlignedBuf     t_virt(tbytes, 0);

                // Reference at logical [1 .. 2048) (insert) + [2048 .. 3072) (Pass 1)
                {
                    bulatlz_pass1_ctx ci{};
                    ci.src   = raw_slice.data();
                    ci.table = t_ref.u8();
                    ci.cur   = 1u;
                    ci.end   = 2048u;
                    ci.shift = shift;
                    (void)v.insert_fn(&ci);

                    bulatlz_pass1_ctx c1{};
                    c1.src      = raw_slice.data();
                    c1.table    = t_ref.u8();
                    c1.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf_v.u32();
                    c1.cand     = cand_ref.u32();
                    c1.lut      = lut_v.u8();
                    c1.cur      = 2048u;
                    c1.end      = 3072u;
                    c1.cap      = 3840u;
                    c1.shift    = shift;
                    c1.dictsize = kDict;
                    const size_t nref = v.fn(&c1);

                    // Virtual base run at logical [base_off + 1 .. base_off + 2048) -> [base_off + 2048 .. base_off + 3072)
                    const uintptr_t virt_addr = real_addr - static_cast<uintptr_t>(base_off);
                    bulatlz_pass1_ctx cvi{};
                    cvi.src   = reinterpret_cast<const uint8_t*>(virt_addr);
                    cvi.table = t_virt.u8();
                    cvi.cur   = base_off + 1u;
                    cvi.end   = base_off + 2048u;
                    cvi.shift = shift;
                    (void)v.insert_fn(&cvi);

                    bulatlz_pass1_ctx cv1{};
                    cv1.src      = reinterpret_cast<const uint8_t*>(virt_addr);
                    cv1.table    = t_virt.u8();
                    cv1.hbuf     = (v.p1_pref == 2u) ? nullptr : hbuf_v.u32();
                    cv1.cand     = cand_v.u32();
                    cv1.lut      = lut_v.u8();
                    cv1.cur      = base_off + 2048u;
                    cv1.end      = base_off + 3072u;
                    cv1.cap      = 3840u;
                    cv1.shift    = shift;
                    cv1.dictsize = kDict;
                    const size_t nv = v.fn(&cv1);

                    virt_ok &= (nv == nref && nv > 0u);
                    const uint32_t* r_cm = cand_ref.u32();
                    const uint32_t* r_cc = cand_ref.u32() + BULATLZ_CAND_STRIDE_U32;
                    const uint32_t* v_cm = cand_v.u32();
                    const uint32_t* v_cc = cand_v.u32() + BULATLZ_CAND_STRIDE_U32;
                    for (size_t i = 0u; i < nv && virt_ok; ++i) {
                        virt_ok &= (v_cc[i] == r_cc[i] + base_off) && (v_cm[i] == r_cm[i] + base_off);
                    }

                    // Pass 2 on virtual base (with r->start prefetch sentinels) must match reference identically!
                    for (size_t i = 0u; i < BULATLZ_PASS2_PREFETCH_DIST; ++i) {
                        cand_ref.u32()[nref + i] = 2048u;
                        cand_v.u32()[nv + i]     = base_off + 2048u;
                    }
                    bulatlz_pass2_ctx p2r{}, p2v{};
                    p2r.src = raw_slice.data(); p2r.cand = cand_ref.u32(); p2r.out = out_ref.u32();
                    p2r.ncand = static_cast<uint32_t>(nref); p2r.end = kSliceLen;
                    p2r.max_match_len = 256u; p2r.min_match_len = static_cast<uint32_t>(v.N);
                    p2v.src = reinterpret_cast<const uint8_t*>(virt_addr); p2v.cand = cand_v.u32(); p2v.out = out_v.u32();
                    p2v.ncand = static_cast<uint32_t>(nv); p2v.end = base_off + kSliceLen;
                    p2v.max_match_len = 256u; p2v.min_match_len = static_cast<uint32_t>(v.N);

                    const size_t mor = bulatlz_asm_opt_mf_pass2_m32_avx2(&p2r);
                    const size_t mov = bulatlz_asm_opt_mf_pass2_m32_avx2(&p2v);
                    virt_ok &= (mor == mov && mor > 0u);
                    for (size_t i = 0u; i < mor && virt_ok; ++i) {
                        const uint32_t rcur = out_ref.u32()[i];
                        const uint32_t rpos = out_ref.u32()[BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t rlen = out_ref.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t vcur = out_v.u32()[i];
                        const uint32_t vpos = out_v.u32()[BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t vlen = out_v.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i];
                        virt_ok &= (vcur == rcur + base_off) && (vpos == rpos + base_off) && (vlen == rlen);
                    }

                    // Pass 3 (DEFLATE & Zstd) on virtual base must produce bit-exact costs & best_len/best_flags!
                    for (size_t i = 0u; i < BULATLZ_OPT_PARSER_SENTINEL_PAD; ++i) {
                        out_ref.u32()[mor + i]                           = 0xFFFFFFFFu;
                        out_ref.u32()[BULATLZ_OUT_STRIDE_U32 + mor + i]  = 0xFFFFFFFEu;
                        out_ref.u32()[2u * BULATLZ_OUT_STRIDE_U32 + mor + i] = 0u;
                        out_v.u32()[mov + i]                             = 0xFFFFFFFFu;
                        out_v.u32()[BULATLZ_OUT_STRIDE_U32 + mov + i]    = 0xFFFFFFFEu;
                        out_v.u32()[2u * BULATLZ_OUT_STRIDE_U32 + mov + i] = 0u;
                    }
                    {
                        alignas(32) bulatlz_opt_parser_prices dprices{};
                        for (uint32_t i = 0u; i < 64u; ++i) { dprices.dist_prices[i] = static_cast<uint16_t>((5u + i) * 256u); }
                        for (uint32_t i = 0u; i < 256u; ++i) { dprices.lit_prices[i] = ((8u + (i & 1u)) * 256u) << 5; }
                        for (uint32_t len = 2u; len <= 32u; ++len) {
                            dprices.len_packed[bulatlz_opt_parser_dp_slot(len - 1u)] =
                                (len < static_cast<uint32_t>(v.N))
                                    ? (BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | (len - 1u))
                                    : (((7u * 256u) << 5) | (len - 1u));
                        }
                        std::vector<uint8_t> bl_ref(1024u, 0u), bl_v(1024u, 0u);
                        bulatlz_opt_parser_ctx dcr{}, dcv{};
                        dcr.src = raw_slice.data(); dcr.match_cur = out_ref.u32();
                        dcr.match_pos = out_ref.u32() + BULATLZ_OUT_STRIDE_U32;
                        dcr.match_len = out_ref.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        dcr.prices = &dprices; dcr.pos_start = 2048u; dcr.pos_end = 3072u;
                        dcr.best_len = bl_ref.data();
                        for (uint32_t i = 1u; i < 32u; ++i) { dcr.dp[i] = BULATLZ_OPT_PARSER_INF32; }

                        dcv = dcr;
                        dcv.src = reinterpret_cast<const uint8_t*>(virt_addr);
                        dcv.match_cur = out_v.u32();
                        dcv.match_pos = out_v.u32() + BULATLZ_OUT_STRIDE_U32;
                        dcv.match_len = out_v.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        dcv.pos_start = base_off + 2048u; dcv.pos_end = base_off + 3072u;
                        dcv.best_len = bl_v.data();

                        const uint64_t cr = bulatlz_asm_opt_parser_deflate_k3_avx2(&dcr);
                        const uint64_t cv = bulatlz_asm_opt_parser_deflate_k3_avx2(&dcv);
                        virt_ok &= (cr == cv) && (bl_ref == bl_v);
                    }
                    {
                        alignas(32) bulatlz_opt_parser_zstd_prices zprices{};
                        for (uint32_t i = 0u; i < 64u; ++i) { zprices.of_prices_lz[i] = static_cast<uint16_t>((6u + (63u - i)) * 256u); }
                        for (uint32_t i = 0u; i < 256u; ++i) { zprices.lit_prices[i] = ((8u + (i & 1u)) * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS; }
                        for (uint32_t len = 3u; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
                            const uint32_t tag = len - 3u;
                            const uint32_t packed = (len < static_cast<uint32_t>(v.N))
                                                        ? (BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED | tag)
                                                        : (((6u * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS) | tag);
                            if (len <= BULATLZ_OPT_ZSTD_MAX_LEN) {
                                zprices.ml_packed[bulatlz_opt_parser_dp_slot(tag)] = packed;
                            } else {
                                zprices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] = packed;
                            }
                        }
                        for (uint32_t k = 0u; k <= 128u; ++k) { zprices.ll_prices[k] = ((4u + (k >> 4)) * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS; }
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            zprices.diff_ll[k] = static_cast<int32_t>(zprices.ll_prices[k + 1u]) -
                                                 static_cast<int32_t>(zprices.ll_prices[k]);
                        }
                        std::vector<uint16_t> bf_ref(1024u, 0u), bf_v(1024u, 0u);
                        const size_t zcap0 = 1024u + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN;
                        std::vector<uint32_t> zlong_ref0(zcap0, BULATLZ_OPT_PARSER_INF32);
                        std::vector<uint32_t> zlong_v0(zcap0, BULATLZ_OPT_PARSER_INF32);
                        bulatlz_opt_parser_zstd_ctx zcr{}, zcv{};
                        zcr.src = raw_slice.data(); zcr.match_cur = out_ref.u32();
                        zcr.match_pos = out_ref.u32() + BULATLZ_OUT_STRIDE_U32;
                        zcr.match_len = out_ref.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        zcr.prices = &zprices; zcr.pos_start = 2048u; zcr.pos_end = 3072u;
                        zcr.best_flags = bf_ref.data();
                        zcr.dp_M_p1 = BULATLZ_OPT_ZSTD_INF_STATE; zcr.dp_L = BULATLZ_OPT_ZSTD_INF_STATE;
                        zcr.dp[0] = BULATLZ_OPT_ZSTD_INF_STATE;
                        for (uint32_t i = 1u; i < 32u; ++i) { zcr.dp[i] = BULATLZ_OPT_PARSER_INF32; }
                        zcr.long_dp = zlong_ref0.data(); zcr.long_base = 2048u;
                        zcr.long_cap = static_cast<uint32_t>(zcap0);

                        zcv = zcr;
                        zcv.long_dp = zlong_v0.data();
                        zcv.long_base = base_off + 2048u;
                        zcv.src = reinterpret_cast<const uint8_t*>(virt_addr);
                        zcv.match_cur = out_v.u32();
                        zcv.match_pos = out_v.u32() + BULATLZ_OUT_STRIDE_U32;
                        zcv.match_len = out_v.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        zcv.pos_start = base_off + 2048u; zcv.pos_end = base_off + 3072u;
                        zcv.best_flags = bf_v.data();

                        const uint64_t cr = bulatlz_asm_opt_parser_zstd_k3_avx2(&zcr);
                        const uint64_t cv = bulatlz_asm_opt_parser_zstd_k3_avx2(&zcv);
                        virt_ok &= (cr == cv) && (bf_ref == bf_v);
                    }

                    // Synthetic 2/4 GiB wraparound: age t_virt by base_off -> table must equal t_ref bit-for-bit!
                    const bulatlz_table_age_kernel_fn afn =
                        (v.W == 8) ? &bulatlz_asm_opt_mf_age_w8_avx2
                                   : ((v.W == 16) ? &bulatlz_asm_opt_mf_age_w16_avx2 : &bulatlz_asm_opt_mf_age_w32_avx2);
                    afn(t_virt.u8(), uint64_t(1) << kHB, base_off);
                    virt_ok &= (std::memcmp(t_virt.u8(), t_ref.u8(), tbytes) == 0);
                }
            }

            // Test 2: Exact ctx.src == nullptr AND wraparound 0xFFFF_FFFF_xxxx_xxxx!
            // Allocate a low 32-bit page (< 2 GiB) via VirtualAlloc / mmap when permitted by the OS
            // so `ctx.src == nullptr` resolves directly to `[0 + pos] == buf`!
            // Also test guaranteed wraparound `virt_base = 0xFFFF_FFFF_xxxx_xxxx` via high delta when buf < 4 GiB,
            // or always verify Pass 1/insert/2/3 with `ctx.src = nullptr` whenever low-address mapping succeeds.
            {
                uint8_t* low_mem = nullptr;
                const size_t map_sz = 65536u;
#ifdef _WIN32
                for (uintptr_t hint = 0x10000000ULL; hint < 0x70000000ULL && low_mem == nullptr; hint += 0x04000000ULL) {
                    low_mem = static_cast<uint8_t*>(
                        VirtualAlloc(reinterpret_cast<void*>(hint), map_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
                }
#else
                for (uintptr_t hint = 0x10000000ULL; hint < 0x70000000ULL && low_mem == nullptr; hint += 0x04000000ULL) {
                    void* p = mmap(reinterpret_cast<void*>(hint), map_sz, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (p != MAP_FAILED) {
                        const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
                        if (pa >= 0x00100000ULL && pa + map_sz <= 0x7FFF0000ULL) {
                            low_mem = static_cast<uint8_t*>(p);
                        } else {
                            munmap(p, map_sz);
                        }
                    }
                }
#endif
                if (low_mem != nullptr) {
                    const uint32_t low_pos = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(low_mem));
                    std::memcpy(low_mem, raw_slice.data(), kSliceLen + 256u);

                    // Exact ctx.src == nullptr: [nullptr + low_pos + i] == low_mem[i]!
                    // And wraparound ctx.src == 0xFFFF_FFFF_xxxx_xxxx: [src + (low_pos + 0x80000000) + i] == low_mem[i] (N=5)!
                    const uintptr_t wrap_addr =
                        reinterpret_cast<uintptr_t>(low_mem) - static_cast<uintptr_t>(low_pos + 0x80000000u);
                    assert(wrap_addr == static_cast<uintptr_t>(0) - static_cast<uintptr_t>(0x80000000u));

                    const int    hb = 8;
                    const size_t tb = (size_t(1) << hb) * 8u * 8u;
                    AlignedBuf   t_null(tb, 0), t_wrap(tb, 0), t_base(tb, 0);
                    const uint32_t sh5 = pass1_shift(5, 8, hb);

                    bulatlz_pass1_ctx cb{}, cn{}, cw{};
                    cb.src = low_mem; cb.table = t_base.u8(); cb.cur = 1u; cb.end = 1024u; cb.shift = sh5;
                    (void)bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(&cb);

                    cn.src = nullptr; cn.table = t_null.u8(); cn.cur = low_pos + 1u; cn.end = low_pos + 1024u; cn.shift = sh5;
                    (void)bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(&cn);

                    const uint32_t wpos = low_pos + 0x80000000u;
                    cw.src = reinterpret_cast<const uint8_t*>(wrap_addr); cw.table = t_wrap.u8();
                    cw.cur = wpos + 1u; cw.end = wpos + 1024u; cw.shift = sh5;
                    (void)bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(&cw);

                    bulatlz_asm_opt_mf_age_w8_avx2(t_null.u8(), uint64_t(1) << hb, low_pos);
                    bulatlz_asm_opt_mf_age_w8_avx2(t_wrap.u8(), uint64_t(1) << hb, wpos);
                    virt_ok &= (std::memcmp(t_null.u8(), t_base.u8(), tb) == 0);
                    virt_ok &= (std::memcmp(t_wrap.u8(), t_base.u8(), tb) == 0);

                    // Also run Pass 1 + Pass 2 + Pass 3 with exact ctx.src == nullptr!
                    cb.hbuf = hbuf_v.u32(); cb.cand = cand_ref.u32(); cb.lut = lut_v.u8();
                    cb.cur = 1024u; cb.end = 2560u; cb.cap = 3840u; cb.dictsize = 1024u;
                    const size_t n0 = bulatlz_asm_opt_mf_pass1_l5_w8_avx2(&cb);

                    std::memset(t_null.u8(), 0, tb);
                    cn.src = nullptr; cn.table = t_null.u8(); cn.cur = low_pos + 1u; cn.end = low_pos + 1024u; cn.shift = sh5;
                    (void)bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2(&cn);
                    cn.hbuf = hbuf_v.u32(); cn.cand = cand_v.u32(); cn.lut = lut_v.u8();
                    cn.cur = low_pos + 1024u; cn.end = low_pos + 2560u; cn.cap = 3840u; cn.dictsize = 1024u;
                    const size_t n1 = bulatlz_asm_opt_mf_pass1_l5_w8_avx2(&cn);
                    virt_ok &= (n0 == n1 && n0 > 0u);

                    for (size_t i = 0u; i < BULATLZ_PASS2_PREFETCH_DIST; ++i) {
                        cand_ref.u32()[n0 + i] = 1024u;
                        cand_v.u32()[n1 + i]   = low_pos + 1024u;
                    }
                    bulatlz_pass2_ctx p2a{}, p2b{};
                    p2a.src = low_mem; p2a.cand = cand_ref.u32(); p2a.out = out_ref.u32();
                    p2a.ncand = static_cast<uint32_t>(n0); p2a.end = kSliceLen; p2a.max_match_len = 256u; p2a.min_match_len = 5u;
                    p2b.src = nullptr; p2b.cand = cand_v.u32(); p2b.out = out_v.u32();
                    p2b.ncand = static_cast<uint32_t>(n1); p2b.end = low_pos + kSliceLen; p2b.max_match_len = 256u; p2b.min_match_len = 5u;
                    const size_t m0 = bulatlz_asm_opt_mf_pass2_m32_avx2(&p2a);
                    const size_t m1 = bulatlz_asm_opt_mf_pass2_m32_avx2(&p2b);
                    virt_ok &= (m0 == m1 && m0 > 0u);
                    for (size_t i = 0u; i < m0 && virt_ok; ++i) {
                        const uint32_t rcur = out_ref.u32()[i];
                        const uint32_t rpos = out_ref.u32()[BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t rlen = out_ref.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t vcur = out_v.u32()[i];
                        const uint32_t vpos = out_v.u32()[BULATLZ_OUT_STRIDE_U32 + i];
                        const uint32_t vlen = out_v.u32()[2u * BULATLZ_OUT_STRIDE_U32 + i];
                        virt_ok &= (vcur == rcur + low_pos) && (vpos == rpos + low_pos) && (vlen == rlen);
                    }

                    for (size_t i = 0u; i < BULATLZ_OPT_PARSER_SENTINEL_PAD; ++i) {
                        out_ref.u32()[m0 + i]                              = 0xFFFFFFFFu;
                        out_ref.u32()[BULATLZ_OUT_STRIDE_U32 + m0 + i]     = 0xFFFFFFFEu;
                        out_ref.u32()[2u * BULATLZ_OUT_STRIDE_U32 + m0 + i] = 0u;
                        out_v.u32()[m1 + i]                                = 0xFFFFFFFFu;
                        out_v.u32()[BULATLZ_OUT_STRIDE_U32 + m1 + i]       = 0xFFFFFFFEu;
                        out_v.u32()[2u * BULATLZ_OUT_STRIDE_U32 + m1 + i]  = 0u;
                    }
                    {
                        alignas(32) bulatlz_opt_parser_prices dprices{};
                        for (uint32_t i = 0u; i < 64u; ++i) { dprices.dist_prices[i] = static_cast<uint16_t>((5u + i) * 256u); }
                        for (uint32_t i = 0u; i < 256u; ++i) { dprices.lit_prices[i] = ((8u + (i & 1u)) * 256u) << 5; }
                        for (uint32_t len = 2u; len <= 32u; ++len) {
                            dprices.len_packed[bulatlz_opt_parser_dp_slot(len - 1u)] =
                                (len < 5u) ? (BULATLZ_OPT_PARSER_INVALID_LEN_PACKED | (len - 1u))
                                           : (((7u * 256u) << 5) | (len - 1u));
                        }
                        std::vector<uint8_t> bl_ref(1536u, 0u), bl_v(1536u, 0u);
                        bulatlz_opt_parser_ctx dcr{}, dcv{};
                        dcr.src = low_mem; dcr.match_cur = out_ref.u32();
                        dcr.match_pos = out_ref.u32() + BULATLZ_OUT_STRIDE_U32;
                        dcr.match_len = out_ref.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        dcr.prices = &dprices; dcr.pos_start = 1024u; dcr.pos_end = 2560u;
                        dcr.best_len = bl_ref.data();
                        for (uint32_t i = 1u; i < 32u; ++i) { dcr.dp[i] = BULATLZ_OPT_PARSER_INF32; }

                        dcv = dcr;
                        dcv.src = nullptr;
                        dcv.match_cur = out_v.u32();
                        dcv.match_pos = out_v.u32() + BULATLZ_OUT_STRIDE_U32;
                        dcv.match_len = out_v.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        dcv.pos_start = low_pos + 1024u; dcv.pos_end = low_pos + 2560u;
                        dcv.best_len = bl_v.data();

                        virt_ok &= (bulatlz_asm_opt_parser_deflate_k3_avx2(&dcr) ==
                                    bulatlz_asm_opt_parser_deflate_k3_avx2(&dcv)) && (bl_ref == bl_v);
                    }
                    {
                        alignas(32) bulatlz_opt_parser_zstd_prices zprices{};
                        for (uint32_t i = 0u; i < 64u; ++i) { zprices.of_prices_lz[i] = static_cast<uint16_t>((6u + (63u - i)) * 256u); }
                        for (uint32_t i = 0u; i < 256u; ++i) { zprices.lit_prices[i] = ((8u + (i & 1u)) * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS; }
                        for (uint32_t len = 3u; len <= BULATLZ_OPT_ZSTD_MAX_MATCH_LEN; ++len) {
                            const uint32_t tag = len - 3u;
                            const uint32_t packed = (len < 5u)
                                                        ? (BULATLZ_OPT_ZSTD_INVALID_LEN_PACKED | tag)
                                                        : (((6u * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS) | tag);
                            if (len <= BULATLZ_OPT_ZSTD_MAX_LEN) {
                                zprices.ml_packed[bulatlz_opt_parser_dp_slot(tag)] = packed;
                            } else {
                                zprices.ml_long_packed[len - BULATLZ_OPT_ZSTD_LONG_MIN_LEN] = packed;
                            }
                        }
                        for (uint32_t k = 0u; k <= 128u; ++k) { zprices.ll_prices[k] = ((4u + (k >> 4)) * 256u) << BULATLZ_OPT_ZSTD_LEN_BITS; }
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            zprices.diff_ll[k] = static_cast<int32_t>(zprices.ll_prices[k + 1u]) -
                                                 static_cast<int32_t>(zprices.ll_prices[k]);
                        }
                        std::vector<uint16_t> bf_ref(1536u, 0u), bf_v(1536u, 0u);
                        const size_t zcap1 = 1536u + BULATLZ_OPT_ZSTD_MAX_MATCH_LEN;
                        std::vector<uint32_t> zlong_ref1(zcap1, BULATLZ_OPT_PARSER_INF32);
                        std::vector<uint32_t> zlong_v1(zcap1, BULATLZ_OPT_PARSER_INF32);
                        bulatlz_opt_parser_zstd_ctx zcr{}, zcv{};
                        zcr.src = low_mem; zcr.match_cur = out_ref.u32();
                        zcr.match_pos = out_ref.u32() + BULATLZ_OUT_STRIDE_U32;
                        zcr.match_len = out_ref.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        zcr.prices = &zprices; zcr.pos_start = 1024u; zcr.pos_end = 2560u;
                        zcr.best_flags = bf_ref.data();
                        zcr.dp_M_p1 = BULATLZ_OPT_ZSTD_INF_STATE; zcr.dp_L = BULATLZ_OPT_ZSTD_INF_STATE;
                        zcr.dp[0] = BULATLZ_OPT_ZSTD_INF_STATE;
                        for (uint32_t i = 1u; i < 32u; ++i) { zcr.dp[i] = BULATLZ_OPT_PARSER_INF32; }
                        zcr.long_dp = zlong_ref1.data(); zcr.long_base = 1024u;
                        zcr.long_cap = static_cast<uint32_t>(zcap1);

                        zcv = zcr;
                        zcv.long_dp = zlong_v1.data();
                        zcv.long_base = low_pos + 1024u;
                        zcv.src = nullptr;
                        zcv.match_cur = out_v.u32();
                        zcv.match_pos = out_v.u32() + BULATLZ_OUT_STRIDE_U32;
                        zcv.match_len = out_v.u32() + 2u * BULATLZ_OUT_STRIDE_U32;
                        zcv.pos_start = low_pos + 1024u; zcv.pos_end = low_pos + 2560u;
                        zcv.best_flags = bf_v.data();

                        virt_ok &= (bulatlz_asm_opt_parser_zstd_k3_avx2(&zcr) ==
                                    bulatlz_asm_opt_parser_zstd_k3_avx2(&zcv)) && (bf_ref == bf_v);
                    }

#ifdef _WIN32
                    VirtualFree(low_mem, 0, MEM_RELEASE);
#else
                    munmap(low_mem, map_sz);
#endif
                }
            }
        }
        std::printf("[%s] virtual_src_base_wrap_and_null (Pass 1/insert/2/3 + 2/4 GiB age wraparound)\n",
                    virt_ok ? "PASS" : "FAIL");
        ok &= virt_ok;
    }

    return ok;
}

// -----------------------------------------------------------------------------
// Benchmark suite (core0 affinity, 60 ms warmup, 11 trials, RDPRU)
// -----------------------------------------------------------------------------
struct BenchResult {
    double min_cyc = 0.0;
    double min_ns  = 0.0;
    double ghz     = 0.0;
    double rate    = 0.0; // MB/s (Pass 1) or Mcands/s (Pass 2)
};

template <typename Fn>
BenchResult measure_loop(Fn&& fn, double units_per_run, bool use_rdpru,
                         double warmup_ms = 60.0, int trials = 11) {
    // Time-based warmup so CPU boost and caches stabilize
    const auto w_start = std::chrono::steady_clock::now();
    do {
        fn();
    } while (std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - w_start).count() < warmup_ms);

    double best_cyc = std::numeric_limits<double>::max();
    double best_ns  = std::numeric_limits<double>::max();
    double best_ghz = 0.0;

    for (int t = 0; t < trials; ++t) {
        const auto     t0 = std::chrono::steady_clock::now();
        const uint64_t a0 = use_rdpru ? read_aperf_rdpru() : 0;
        fn();
        const uint64_t a1 = use_rdpru ? read_aperf_rdpru() : 0;
        const auto     t1 = std::chrono::steady_clock::now();

        const double ns  = std::chrono::duration<double, std::nano>(t1 - t0).count();
        const double cyc = use_rdpru ? static_cast<double>(a1 - a0) : 0.0;
        const double ns_per_u  = ns / units_per_run;
        const double cyc_per_u = cyc / units_per_run;

        if (use_rdpru && cyc_per_u < best_cyc) {
            best_cyc = cyc_per_u;
        }
        if (ns_per_u < best_ns) {
            best_ns  = ns_per_u;
            best_ghz = (use_rdpru && ns > 0.0) ? (cyc / ns) : 0.0;
        }
    }

    BenchResult r{};
    r.min_cyc = use_rdpru ? best_cyc : 0.0;
    r.min_ns  = best_ns;
    r.ghz     = best_ghz;
    r.rate    = 1000.0 / best_ns;
    return r;
}

struct RecordedBatch {
    std::vector<uint32_t> cm; // includes +BULATLZ_PASS2_PREFETCH_DIST zero prefetch tail
    std::vector<uint32_t> cc; // cc[0] = sentinel UINT32_MAX, candidates start at cc[1]
    uint32_t              n = 0;
};

static std::vector<RecordedBatch> capture_pass1_batches(const uint8_t* src, uint32_t pos_limit,
                                                        int W, int HB, uint32_t cap,
                                                        uint32_t dictsize, size_t& total_cands) {
    constexpr uint32_t kHmax = 8192;
    const size_t tbytes      = (size_t(1) << HB) * 8u * static_cast<size_t>(W);
    AlignedBuf table(tbytes, 0);
    AlignedBuf hbuf((kHmax + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
    AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
    AlignedBuf lut(4096, 0);
    build_pass1_lut(lut.u8());

    const bulatlz_pass1_kernel_fn p1 = (W == 8)
                                 ? &bulatlz_asm_opt_mf_pass1_l5_w8_avx2
                                 : ((W == 16) ? &bulatlz_asm_opt_mf_pass1_l5_w16_avx2
                                              : &bulatlz_asm_opt_mf_pass1_l5_w32_avx2);
    std::vector<RecordedBatch> batches;
    total_cands  = 0;
    uint32_t cur = 1;
    while (cur < pos_limit) {
        bulatlz_pass1_ctx c1{};
        c1.src      = src;
        c1.table    = table.u8();
        c1.hbuf     = hbuf.u32();
        c1.cand     = cand.u32();
        c1.lut      = lut.u8();
        c1.cur      = cur;
        c1.end      = (cur + kHmax < pos_limit) ? (cur + kHmax) : pos_limit;
        c1.cap      = cap;
        c1.shift    = pass1_shift(5, W, HB);
        c1.dictsize = dictsize;

        const size_t n = p1(&c1);
        cur            = c1.cur;
        if (n == 0) {
            continue;
        }
        RecordedBatch b;
        b.n = static_cast<uint32_t>(n);
        b.cm.assign(cand.u32(), cand.u32() + n);
        b.cm.resize(n + BULATLZ_PASS2_PREFETCH_DIST, 0u);
        b.cc.resize(n + 1u);
        b.cc[0] = std::numeric_limits<uint32_t>::max();
        std::memcpy(b.cc.data() + 1u, cand.u32() + BULATLZ_CAND_STRIDE_U32, n * sizeof(uint32_t));
        batches.push_back(std::move(b));
        total_cands += n;
    }
    return batches;
}

void run_benchmark_suite(const std::vector<uint8_t>& src, size_t logical_size, const char* src_label) {
    pin_current_thread();
    const bool use_rdpru = detect_rdpru_support();

    AlignedBuf lut(4096, 0);
    build_pass1_lut(lut.u8());

    std::printf("\n=== Benchmark Suite (%s, %.2f MiB | timer=%s, warmup=60ms, trials=11, core0) ===\n",
                src_label, static_cast<double>(logical_size) / (1024.0 * 1024.0),
                use_rdpru ? "RDPRU APERF + steady_clock" : "steady_clock");

    // -------------------------------------------------------------------------
    // Table 1: Pass 1 (W=8 and W=16) across hash-table cache tiers (L5 + L4)
    // -------------------------------------------------------------------------
    std::printf("\n[Table 1] Pass 1 (per input position):\n");
    std::printf("%-18s | %-11s | %8s | %8s | %8s | %5s | %8s\n",
                "Table Tier", "Kernel", "min cyc", "min ns", "MB/s", "GHz", "cand/pos");
    std::printf("-------------------+-------------+----------+----------+----------+-------+---------\n");

    struct P1Tier {
        const char* label;
        int         hb_w8;
        uint32_t    pos_count;
        uint32_t    dictsize; // 0 = full span (limit)
    };
    static constexpr P1Tier kP1Tiers[] = {
        {"16 KiB (L1D)",       8,  1u << 18, 8192u},
        {"128 KiB (Deflate)",  11, 1u << 20, 32768u},
        {"256 KiB (L2, d64k)", 12, 1u << 20, 65536u},
        {"4 MiB (L3)",         16, 1u << 19, 0u},
        {"64 MiB (DRAM)",      20, 1u << 21, 0u},
    };

    constexpr uint32_t kHmax = 8192;
    constexpr uint32_t kCap  = 1024;
    AlignedBuf hbuf((kHmax + BULATLZ_PASS1_PREFETCH_DIST + 64u) * sizeof(uint32_t), 0);
    AlignedBuf cand(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);

    for (const auto& tier : kP1Tiers) {
        const uint32_t limit = static_cast<uint32_t>(
            std::min<size_t>(tier.pos_count + 1u, logical_size - 128u));
        const double positions = static_cast<double>(limit - 1u);
        const uint32_t dictsz  = (tier.dictsize != 0u) ? tier.dictsize : limit;

        for (int W : {8, 16, 32}) {
            const int    rlog   = pass1_row_log2(W);
            const int    HB     = tier.hb_w8 - (rlog - 6);
            const size_t tbytes = (size_t(1) << HB) * 8u * static_cast<size_t>(W);
            AlignedBuf table(tbytes, 0);

            struct P1Entry {
                const char*             name;
                bulatlz_pass1_kernel_fn fn;
                int                     N;
                uint32_t                p1_pref;
                bool                    is_cmpgt;
                bool                    is_insert;
            };
            const P1Entry entries[6] = {
                {W == 8 ? "l5_w8_ref" : (W == 16 ? "l5_w16_ref" : "l5_w32_ref"),
                 W == 8 ? &opt_mf_pass1_ref<8, 5>
                        : (W == 16 ? &opt_mf_pass1_ref<16, 5> : &opt_mf_pass1_ref<32, 5>),
                 5, 64u, false, false},
                {W == 8 ? "l5_w8" : (W == 16 ? "l5_w16" : "l5_w32"),
                 W == 8 ? &bulatlz_asm_opt_mf_pass1_l5_w8_avx2
                        : (W == 16 ? &bulatlz_asm_opt_mf_pass1_l5_w16_avx2 : &bulatlz_asm_opt_mf_pass1_l5_w32_avx2),
                 5, (W == 32) ? 32u : 64u, false, false},
                {W == 8 ? "l5_w8_ins" : (W == 16 ? "l5_w16_ins" : "l5_w32_ins"),
                 W == 8 ? &bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2
                        : (W == 16 ? &bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2 : &bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2),
                 5, (W == 32) ? 32u : 64u, false, true},
                {W == 8 ? "l4_w8_ref" : (W == 16 ? "l4_w16_ref" : "l4_w32_ref"),
                 W == 8 ? &opt_mf_pass1_ref<8, 4>
                        : (W == 16 ? &opt_mf_pass1_ref<16, 4> : &opt_mf_pass1_ref<32, 4>),
                 4, 2u, false, false},
                {W == 8 ? "l4_w8" : (W == 16 ? "l4_w16" : "l4_w32"),
                 W == 8 ? &bulatlz_asm_opt_mf_pass1_l4_w8_avx2
                        : (W == 16 ? &bulatlz_asm_opt_mf_pass1_l4_w16_avx2 : &bulatlz_asm_opt_mf_pass1_l4_w32_avx2),
                 4, 2u, true, false},
                {W == 8 ? "l4_w8_ins" : (W == 16 ? "l4_w16_ins" : "l4_w32_ins"),
                 W == 8 ? &bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2
                        : (W == 16 ? &bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2 : &bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2),
                 4, 2u, false, true},
            };

            for (const auto& e : entries) {
                size_t last_ncand = 0;
                const uint32_t shift = pass1_shift(e.N, W, HB);
                const BenchResult br = measure_loop([&]() {
                    std::memset(table.u8(), 0, (tbytes <= (4u << 20)) ? tbytes : 0u);
                    if (e.is_insert) {
                        bulatlz_pass1_ctx c1{};
                        c1.src   = src.data();
                        c1.table = table.u8();
                        c1.cur   = 1u;
                        c1.end   = limit;
                        c1.shift = shift;
                        (void)e.fn(&c1);
                        last_ncand = 0u;
                        return;
                    }
                    uint32_t cur = 1;
                    size_t   tot = 0;
                    while (cur < limit) {
                        uint32_t batch_end = (cur + kHmax < limit) ? (cur + kHmax) : limit;
                        if (e.is_cmpgt && cur < dictsz && batch_end > dictsz) {
                            batch_end = dictsz;
                        }
                        bulatlz_pass1_ctx c1{};
                        c1.src      = src.data();
                        c1.table    = table.u8();
                        c1.hbuf     = (e.p1_pref == 2u) ? nullptr : hbuf.u32();
                        c1.cand     = cand.u32();
                        c1.lut      = lut.u8();
                        c1.cur      = cur;
                        c1.end      = batch_end;
                        c1.cap      = kCap;
                        c1.shift    = shift;
                        c1.dictsize = dictsz;
                        tot += e.fn(&c1);
                        cur  = c1.cur;
                    }
                    last_ncand = tot;
                }, positions, use_rdpru);

                const double mb_s = (1e9 / br.min_ns) / 1000000.0;
                std::printf("%-18s | %-11s | %8.2f | %8.2f | %8.1f | %5.2f | %8.2f\n",
                            tier.label, e.name, br.min_cyc, br.min_ns, mb_s, br.ghz,
                            static_cast<double>(last_ncand) / positions);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Table 2: Pass 2 on REAL Pass 1 candidate streams (SoA m32/m64)
    // -------------------------------------------------------------------------
    std::printf("\n[Table 2] Pass 2 on real Pass 1 candidate streams (per candidate):\n");
    std::printf("%-20s | %-11s | %8s | %8s | %9s | %5s | %6s\n",
                "Stream (src, W)", "Kernel", "min cyc", "min ns", "Mcands/s", "GHz", "emit%");
    std::printf("---------------------+-------------+----------+----------+-----------+-------+-------\n");

    struct P2Tier {
        const char* label;
        size_t      span;
        int         W;
        int         HB;
    };
    static constexpr P2Tier kP2Tiers[] = {
        {"64 KiB, W=8",   64u << 10,  8, 12},
        {"1 MiB, W=8",     1u << 20,  8, 16},
        {"16 MiB, W=8",   16u << 20,  8, 19},
        {"32 MiB, W=8",   32u << 20,  8, 20},
        {"32 MiB, W=16",  32u << 20, 16, 19},
        {"32 MiB, W=32",  32u << 20, 32, 18},
    };

    AlignedBuf out_soa(3u * BULATLZ_OUT_STRIDE_BYTES + 64u, 0);
    AlignedBuf cand_soa(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);

    for (const auto& tier : kP2Tiers) {
        const size_t use_span = std::min(tier.span, logical_size - 128u);
        if (use_span < 4096u) {
            continue;
        }
        // Cap captured candidates to ~600K so 11 trials stay fast even on DRAM
        const uint32_t pos_lim = static_cast<uint32_t>(use_span);
        size_t total_cands = 0;
        auto batches = capture_pass1_batches(src.data(), pos_lim, tier.W, tier.HB, kCap, pos_lim, total_cands);
        if (batches.empty() || total_cands == 0) {
            continue;
        }
        // Keep last ~512K candidates (so matchpos spans the full dictionary window!)
        if (total_cands > 524288u) {
            size_t kept = 0;
            size_t first = batches.size();
            while (first > 0 && kept < 524288u) {
                --first;
                kept += batches[first].n;
            }
            batches.erase(batches.begin(), batches.begin() + static_cast<ptrdiff_t>(first));
            total_cands = kept;
        }
        const int reps = (total_cands < 65536u) ? 8 : 1;
        const double units = static_cast<double>(total_cands) * reps;

        // Pre-pack batches into contiguous SoA buffers so memcpy is NOT inside the timed loop
        std::vector<AlignedBuf> soa_cands(batches.size());
        for (size_t b = 0; b < batches.size(); ++b) {
            soa_cands[b].resize(2u * BULATLZ_CAND_STRIDE_BYTES + 64u, 0);
            std::memcpy(soa_cands[b].u32(), batches[b].cm.data(),
                        batches[b].cm.size() * sizeof(uint32_t));
            uint32_t* cc = soa_cands[b].u32() + BULATLZ_CAND_STRIDE_U32;
            cc[-1]       = std::numeric_limits<uint32_t>::max();
            std::memcpy(cc, batches[b].cc.data() + 1u, batches[b].n * sizeof(uint32_t));
        }

        constexpr uint32_t kMaxLen = 1024;
        constexpr uint32_t kMinLen = 4;

        auto bench_soa = [&](const char* kname, bulatlz_pass2_kernel_fn fn) {
            size_t last_out = 0;
            const BenchResult br = measure_loop([&]() {
                size_t tot = 0;
                for (int r = 0; r < reps; ++r) {
                    for (size_t b = 0; b < batches.size(); ++b) {
                        bulatlz_pass2_ctx c2{};
                        c2.src           = src.data();
                        c2.cand          = soa_cands[b].u32();
                        c2.out           = out_soa.u32();
                        c2.ncand         = batches[b].n;
                        c2.end           = static_cast<uint32_t>(logical_size);
                        c2.max_match_len = kMaxLen;
                        c2.min_match_len = kMinLen;
                        tot += fn(&c2);
                    }
                }
                last_out = tot;
            }, units, use_rdpru);
            std::printf("%-20s | %-11s | %8.2f | %8.2f | %9.1f | %5.2f | %5.1f%%\n",
                        tier.label, kname, br.min_cyc, br.min_ns, br.rate, br.ghz,
                        100.0 * static_cast<double>(last_out) / units);
        };

        bench_soa("p2_ref", &opt_mf_pass2_ref);
        bench_soa("p2_m32", &bulatlz_asm_opt_mf_pass2_m32_avx2);
        bench_soa("p2_m64", &bulatlz_asm_opt_mf_pass2_m64_avx2);
    }

    // -------------------------------------------------------------------------
    // Table 3: End-to-End Two-Pass Pipeline (Pass 1 + Pass 2, 64 MiB table)
    // -------------------------------------------------------------------------
    std::printf("\n[Table 3] End-to-End Two-Pass Pipeline (64 MiB table, per input byte):\n");
    std::printf("%-14s | %8s | %8s | %8s | %5s | %8s | %8s\n",
                "Config", "min cyc", "min ns", "MB/s", "GHz", "cand/pos", "mat/pos");
    std::printf("---------------+----------+----------+----------+-------+----------+---------\n");

    const uint32_t e2e_limit = static_cast<uint32_t>(
        std::min<size_t>(4u << 20, logical_size - 128u));
    const double e2e_pos = static_cast<double>(e2e_limit - 1u);
    uint32_t* e2e_cc     = cand_soa.u32() + BULATLZ_CAND_STRIDE_U32;
    e2e_cc[-1]           = std::numeric_limits<uint32_t>::max();

    for (int W : {8, 16, 32}) {
        const int    rlog   = pass1_row_log2(W);
        const int    HB     = 20 - (rlog - 6);
        const size_t tbytes = (size_t(1) << HB) * 8u * static_cast<size_t>(W);
        AlignedBuf table(tbytes, 0);
        const bulatlz_pass1_kernel_fn p1 = (W == 8)
                                     ? &bulatlz_asm_opt_mf_pass1_l5_w8_avx2
                                     : ((W == 16) ? &bulatlz_asm_opt_mf_pass1_l5_w16_avx2
                                                  : &bulatlz_asm_opt_mf_pass1_l5_w32_avx2);

        for (int M : {32, 64}) {
            const bulatlz_pass2_kernel_fn p2 = (M == 32) ? &bulatlz_asm_opt_mf_pass2_m32_avx2
                                               : &bulatlz_asm_opt_mf_pass2_m64_avx2;
            size_t tot_cand = 0;
            size_t tot_out  = 0;
            const BenchResult br = measure_loop([&]() {
                uint32_t cur = 1;
                size_t   nc  = 0;
                size_t   no  = 0;
                while (cur < e2e_limit) {
                    bulatlz_pass1_ctx c1{};
                    c1.src      = src.data();
                    c1.table    = table.u8();
                    c1.hbuf     = hbuf.u32();
                    c1.cand     = cand_soa.u32();
                    c1.lut      = lut.u8();
                    c1.cur      = cur;
                    c1.end      = (cur + kHmax < e2e_limit) ? (cur + kHmax) : e2e_limit;
                    c1.cap      = kCap;
                    c1.shift    = pass1_shift(5, W, HB);
                    c1.dictsize = e2e_limit;
                    const size_t n = p1(&c1);
                    cur            = c1.cur;
                    nc += n;
                    if (n > 0) {
                        bulatlz_pass2_ctx c2{};
                        c2.src           = src.data();
                        c2.cand          = cand_soa.u32();
                        c2.out           = out_soa.u32();
                        c2.ncand         = static_cast<uint32_t>(n);
                        c2.end           = static_cast<uint32_t>(logical_size);
                        c2.max_match_len = 1024;
                        c2.min_match_len = 4;
                        no += p2(&c2);
                    }
                }
                tot_cand = nc;
                tot_out  = no;
            }, e2e_pos, use_rdpru, 60.0, 5);

            char cfg[32];
            std::snprintf(cfg, sizeof(cfg), "W=%2d, M=%d", W, M);
            const double mb_s = (1e9 / br.min_ns) / 1000000.0;
            std::printf("%-14s | %8.2f | %8.2f | %8.1f | %5.2f | %8.2f | %8.2f\n",
                        cfg, br.min_cyc, br.min_ns, mb_s, br.ghz,
                        static_cast<double>(tot_cand) / e2e_pos,
                        static_cast<double>(tot_out) / e2e_pos);
        }
    }

    // -------------------------------------------------------------------------
    // Table 4: AVX2 Hash-Table Aging (4 MiB L3 & 64 MiB DRAM, per table byte)
    // -------------------------------------------------------------------------
    std::printf("\n[Table 4] AVX2 Hash-Table Aging (opt-mf-table-age.asm):\n");
    std::printf("%-14s | %-7s | %8s | %8s | %8s | %5s\n",
                "Table Size", "Kernel", "ms/call", "GB/s", "cyc/row", "GHz");
    std::printf("---------------+---------+----------+----------+----------+------\n");
    for (size_t tbytes : {size_t(4u) << 20, size_t(64u) << 20}) {
        AlignedBuf tbl(tbytes, 0x7Fu);
        const char* tlabel = (tbytes == (size_t(4u) << 20)) ? "4 MiB (L3)" : "64 MiB (DRAM)";
        for (int W : {8, 16, 32}) {
            const uint64_t rows = static_cast<uint64_t>(tbytes) / (8u * static_cast<uint64_t>(W));
            const bulatlz_table_age_kernel_fn afn =
                (W == 8) ? &bulatlz_asm_opt_mf_age_w8_avx2
                         : ((W == 16) ? &bulatlz_asm_opt_mf_age_w16_avx2 : &bulatlz_asm_opt_mf_age_w32_avx2);
            const BenchResult br = measure_loop([&]() {
                afn(tbl.u8(), rows, 0x00010000u);
            }, static_cast<double>(rows), use_rdpru, 60.0, 11);
            const double total_ms = (br.min_ns * static_cast<double>(rows)) / 1e6;
            const double gb_s     = (static_cast<double>(tbytes) / 1e9) / (total_ms / 1e3);
            char kname[16];
            std::snprintf(kname, sizeof(kname), "age_w%d", W);
            std::printf("%-14s | %-7s | %8.3f | %8.2f | %8.2f | %5.2f\n",
                        tlabel, kname, total_ms, gb_s, br.min_cyc, br.ghz);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_verify = true;
    bool do_bench  = true;
    const char* file_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) {
            do_verify = true;
            do_bench  = false;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            do_verify = false;
            do_bench  = true;
        } else if (std::strncmp(argv[i], "--file=", 7) == 0) {
            file_path = argv[i] + 7;
        } else {
            std::fprintf(stderr, "Usage: %s [--verify | --bench] [--file=<path>]\n", argv[0]);
            return 1;
        }
    }

    if (!bulatlz_cpu_has_x86_64_v3()) {
        std::printf("test-opt-mf-asm: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }

    if (do_verify) {
        if (!run_verification_suite()) {
            std::fprintf(stderr, "VERIFICATION FAILED\n");
            return 1;
        }
    }

    if (do_bench) {
        std::vector<uint8_t> src;
        size_t logical_size = 32u << 20;
        const char* label   = "synthetic text";
        if (file_path != nullptr) {
            if (!load_file_padded(file_path, src, logical_size)) {
                std::fprintf(stderr, "Failed to open file: %s\n", file_path);
                return 1;
            }
            label = file_path;
            if (do_verify && logical_size >= 4096u) {
                const uint32_t vlen = static_cast<uint32_t>(std::min<size_t>(logical_size, 262144u));
                if (!verify_e2e_case("user_file", src.data(), vlen, kPass1Variants[0], 64, 14, 1024, 1024, 5, vlen) ||
                    !verify_e2e_case("user_file", src.data(), vlen, kPass1Variants[2], 64, 12, 1024, 1024, 5, vlen) ||
                    !verify_e2e_case("user_file", src.data(), vlen, kPass1Variants[3], 64, 14, 1024, 1024, 4, vlen) ||
                    !verify_e2e_case("user_file", src.data(), vlen, kPass1Variants[5], 64, 12, 1024, 1024, 4, vlen)) {
                    return 1;
                }
            }
        } else {
            src = make_synthetic_text(logical_size, 1);
        }
        run_benchmark_suite(src, logical_size, label);
    }

    return 0;
}
