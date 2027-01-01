// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Public C++11 API concurrency, alignment, large multi-block, and hardware guard-page safety tests
// (strictly isolated to include/).
// Test index:
//   - test_multithreaded_compress          : 4 concurrent threads compressing DEFLATE/Zstd (incl. N=3 ht3_bits) with cross-codec reuse
//   - test_unaligned_and_large_multiblock  : unaligned +1/+3/+7 src/dst & multi-step slices (pass 1..4) and >128 KiB blocks
//   - test_guard_page_overrun_and_dst_bounds: PAGE_NOACCESS / PROT_NONE guard pages flush before buf[0] (virtual-base
//                                             & Pass 2 prefetch safety), after src (src_overrun == 0 and partial/128,
//                                             incl. Zstd N=3 ht3_bits {1, 14, 18}), and after dst+dst_cap across single/multi-step

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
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

#include "test_bulatlz_api_helpers.hpp"

namespace {

using namespace bulatlz_test;

#ifdef BULATLZ_HAS_ASM
void test_multithreaded_compress() {
    static const unsigned kThreads = 4u;
    static const unsigned kStages  = 2u;
    static const unsigned kRounds  = 3u;

    struct StageWork {
        bulatlz::Params      params;
        std::vector<uint8_t> payload;
        std::vector<uint8_t> padded;
        size_t               overrun = 0u;
        std::vector<uint8_t> ref_compressed;
        size_t               dst_cap = 0u;
    };

    struct ThreadConfig {
        bulatlz_codec first_codec;
        bulatlz_codec second_codec;
        uint32_t      min_match_len;
        uint32_t      chain_len;
        uint32_t      fast_match_len;
        uint32_t      parser_k;
        size_t        payload_size;
        uint64_t      seed;
    };

    const ThreadConfig configs[kThreads] = {
        {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD,    4u,  8u, 32u, 2u, 48u * 1024u, 0x1001ULL},
        {BULATLZ_CODEC_ZSTD,    BULATLZ_CODEC_DEFLATE, 5u, 16u, 64u, 4u, 52u * 1024u, 0x2002ULL},
        {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD,    4u, 32u, 64u, 5u, 56u * 1024u, 0x3003ULL},
        {BULATLZ_CODEC_ZSTD,    BULATLZ_CODEC_DEFLATE, 5u,  8u, 32u, 3u, 60u * 1024u, 0x4004ULL},
    };

    std::vector<std::vector<StageWork> > work(kThreads);
    for (unsigned t = 0u; t < kThreads; ++t) {
        work[t].resize(kStages);
        const bulatlz_codec codecs[kStages] = {configs[t].first_codec, configs[t].second_codec};
        for (unsigned s = 0u; s < kStages; ++s) {
            StageWork& w            = work[t][s];
            w.params                = bulatlz::default_params(codecs[s]);
            w.params.block_size     = 16384u;
            w.params.min_match_len  = configs[t].min_match_len;
            w.params.chain_len      = configs[t].chain_len;
            w.params.fast_match_len = configs[t].fast_match_len;
            w.params.parser_k       = configs[t].parser_k;
            if (codecs[s] == BULATLZ_CODEC_ZSTD) {
                w.params.dict_size = 65536u;
                if (t == 0u || t == 2u) {
                    w.params.min_match_len = 3u;
                    w.params.ht3_bits      = (t == 0u) ? 10u : 18u;
                }
            }

            w.payload = make_text_like(configs[t].payload_size + static_cast<size_t>(s) * 2048u,
                                       configs[t].seed + static_cast<uint64_t>(s) * 17ULL);
            w.padded  = make_padded(w.payload, w.params);
            w.overrun = w.padded.size() - w.payload.size();
            w.dst_cap = bulatlz::compress_bound(w.params, w.payload.size());

            // Compute and validate single-threaded golden reference before concurrent run
            std::vector<uint8_t> ref_buf(w.dst_cap);
            size_t               ref_sz = 0u;
            bulatlz::Compressor  ref_comp;
            assert(ref_comp.valid());
            assert(ref_comp.compress(w.params,
                                     w.padded.data(),
                                     w.payload.size(),
                                     w.overrun,
                                     ref_buf.data(),
                                     ref_buf.size(),
                                     ref_sz)
                   == BULATLZ_OK);
            assert(ref_sz > 0u);
            w.ref_compressed.assign(ref_buf.begin(), ref_buf.begin() + static_cast<ptrdiff_t>(ref_sz));

            if (codecs[s] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                verify_inflate(w.ref_compressed.data(), w.ref_compressed.size(), w.payload);
#endif
            } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(w.ref_compressed.data(), w.ref_compressed.size(), w.payload);
#endif
            }
        }
    }

    StartGate                gate;
    std::atomic<unsigned>    completed(0u);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (unsigned t = 0u; t < kThreads; ++t) {
        threads.emplace_back([t, &work, &gate, &completed]() {
            bulatlz::Compressor comp;
            assert(comp.valid());

            size_t max_dst_cap = 0u;
            for (unsigned s = 0u; s < kStages; ++s) {
                max_dst_cap = std::max(max_dst_cap, work[t][s].dst_cap);
            }
            std::vector<uint8_t> dst(max_dst_cap);

            gate.wait_for_all(kThreads);

            for (unsigned r = 0u; r < kRounds; ++r) {
                for (unsigned s = 0u; s < kStages; ++s) {
                    const StageWork& w = work[t][s];
                    assert(bulatlz_detect_isa() == BULATLZ_ISA_X86_64_V3);
                    assert(bulatlz::detect_isa() == BULATLZ_ISA_X86_64_V3);

                    if (r == 0u) {
                        assert(comp.prepare(w.params, w.payload.size()) == BULATLZ_OK);
                        bulatlz::CctxInfo info{};
                        assert(comp.get_info(info) == BULATLZ_OK);
                        assert(info.hash_table_bytes > 0u);
                    }

                    size_t         out_size = 0u;
                    bulatlz::Stats stats{};
                    assert(comp.compress(w.params,
                                         w.padded.data(),
                                         w.payload.size(),
                                         w.overrun,
                                         dst.data(),
                                         w.dst_cap,
                                         out_size,
                                         &stats)
                           == BULATLZ_OK);
                    assert(stats.compressed_size == out_size);
                    assert(stats.positions == w.payload.size());
                    assert(out_size == w.ref_compressed.size());
                    assert(std::memcmp(dst.data(), w.ref_compressed.data(), out_size) == 0);
                }
            }
            completed.fetch_add(1u, std::memory_order_relaxed);
        });
    }

    for (unsigned t = 0u; t < kThreads; ++t) {
        threads[t].join();
    }
    assert(completed.load(std::memory_order_relaxed) == kThreads);
}

void test_unaligned_and_large_multiblock() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // 1. Unaligned src/dst pointers (offsets +1, +3, +7) with minimal overrun=128 (max_match_len=32, pass 1..4)
    {
        const std::vector<uint8_t> payload        = make_text_like(40000u, 7070u);
        const bulatlz_codec        codecs[2]      = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
        const size_t               offsets[3]     = {1u, 3u, 7u};
        const bulatlz_pass         diag_passes[3] = {
            BULATLZ_PASS_CANDIDATES,
            BULATLZ_PASS_MATCHES,
            BULATLZ_PASS_PARSE
        };

        for (size_t ci = 0u; ci < 2u; ++ci) {
            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
            p.max_match_len   = 32u;
            p.block_size      = 16384u;
            const size_t ov   = bulatlz::recommended_input_overrun(p);
            assert(ov == 128u);

            std::vector<uint8_t> aligned_src = make_padded(payload, p);
            const size_t         dst_cap     = bulatlz::compress_bound(p, payload.size());
            std::vector<uint8_t> ref_dst(dst_cap);
            size_t               ref_sz = 0u;
            assert(comp.compress(p, aligned_src.data(), payload.size(), ov, ref_dst.data(), dst_cap, ref_sz)
                   == BULATLZ_OK);
            assert(ref_sz > 0u);

            for (size_t oi = 0u; oi < 3u; ++oi) {
                const size_t         off = offsets[oi];
                std::vector<uint8_t> unaligned_src(off + payload.size() + ov, static_cast<uint8_t>(0x5Au));
                std::memcpy(unaligned_src.data() + off, payload.data(), payload.size());
                // Match tail padding bytes so Pass 1/2 reads see identical deterministic tail bytes
                std::memcpy(unaligned_src.data() + off + payload.size(),
                            aligned_src.data() + payload.size(),
                            ov);

                for (size_t pi = 0u; pi < 3u; ++pi) {
                    bulatlz::Params dp = p;
                    dp.pass            = diag_passes[pi];
                    bulatlz::Stats st{};
                    assert(bulatlz_compress(comp.raw(),
                                            &dp,
                                            unaligned_src.data() + off,
                                            payload.size(),
                                            ov,
                                            nullptr,
                                            0u,
                                            nullptr,
                                            &st)
                           == BULATLZ_OK);
                    assert(st.compressed_size == 0u);
                }

                std::vector<uint8_t> unaligned_dst(off + dst_cap, static_cast<uint8_t>(0xCCu));
                size_t               out_sz = 0u;
                assert(comp.compress(p,
                                     unaligned_src.data() + off,
                                     payload.size(),
                                     ov,
                                     unaligned_dst.data() + off,
                                     dst_cap,
                                     out_sz)
                       == BULATLZ_OK);
                assert(out_sz == ref_sz);
                assert(std::memcmp(unaligned_dst.data() + off, ref_dst.data(), ref_sz) == 0);
                // Guard prefix bytes before dst must remain untouched
                for (size_t k = 0u; k < off; ++k) {
                    assert(unaligned_dst[k] == static_cast<uint8_t>(0xCCu));
                }

                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(unaligned_dst.data() + off, out_sz, payload);
#endif
                } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(unaligned_dst.data() + off, out_sz, payload);
#endif
                }
            }

            // Unaligned +1/+3/+7 multi-step [prefix | src | overrun] chunks (including virtual-base shift)
            // must match aligned multi-step run bit-for-bit
            {
                const size_t               pref_sz = 4096u;
                const size_t               src_sz  = 8192u;
                const std::vector<uint8_t> pref    = make_random(pref_sz, 7171u + ci);
                std::vector<uint8_t>       src_v(pref.begin(), pref.end());
                src_v.insert(src_v.end(), pref.begin(), pref.end());
                assert(src_v.size() == src_sz);

                std::vector<uint8_t> aligned_p(pref_sz + src_sz + ov, 0x6Bu);
                std::memcpy(aligned_p.data(), pref.data(), pref_sz);
                std::memcpy(aligned_p.data() + pref_sz, src_v.data(), src_sz);

                const size_t         p_bound = bulatlz::compress_bound(p, src_sz);
                std::vector<uint8_t> p_ref(p_bound);
                size_t               p_ref_sz = 0u;
                assert(comp.compress_begin(p, src_sz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(comp.compress_chunk(aligned_p.data(), pref_sz, src_sz, ov,
                                           p_ref.data(), p_bound, p_ref_sz, BULATLZ_END_FINISH) == BULATLZ_OK);

                for (size_t oi = 0u; oi < 3u; ++oi) {
                    const size_t         off = offsets[oi];
                    std::vector<uint8_t> unal(off + aligned_p.size(), 0x5Au);
                    std::memcpy(unal.data() + off, aligned_p.data(), aligned_p.size());
                    std::vector<uint8_t> udst(off + p_bound, 0xCCu);
                    size_t               usz = 0u;
                    assert(comp.compress_begin(p, src_sz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                    assert(comp.compress_chunk(unal.data() + off, pref_sz, src_sz, ov,
                                               udst.data() + off, p_bound, usz, BULATLZ_END_FINISH) == BULATLZ_OK);
                    assert(usz == p_ref_sz && std::memcmp(udst.data() + off, p_ref.data(), p_ref_sz) == 0);
                    if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                        verify_inflate_with_dict(udst.data() + off, usz, unal.data() + off, pref_sz, src_v);
#endif
                    } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                        verify_zstd_decompress_with_prefix(
                            udst.data() + off, usz, unal.data() + off, pref_sz, src_v);
#endif
                    }
                }
            }
        }
    }

    // 2. Multi-block > 128 KiB incompressible random and mixed payloads (incl. ll > 65535 + match inside a Zstd block)
    {
        const size_t         blk_sz = 131072u;
        std::vector<uint8_t> mixed;
        mixed.reserve(200u * 1024u);
        const std::vector<uint8_t> head_rnd = make_random(72000u, 8080u);
        mixed.insert(mixed.end(), head_rnd.begin(), head_rnd.end());
        // Two consecutive copies of a 32-byte phrase right after > 65535 random bytes -> long litlen + match in block 0
        static const char kPhrase[33] = "LONG_LITERAL_RUN_MATCH_BOUNDARY!";
        mixed.insert(mixed.end(), kPhrase, kPhrase + 32u);
        mixed.insert(mixed.end(), kPhrase, kPhrase + 32u);
        const std::vector<uint8_t> mid_txt = make_text_like(blk_sz - mixed.size(), 8081u);
        mixed.insert(mixed.end(), mid_txt.begin(), mid_txt.end());
        assert(mixed.size() == blk_sz);
        const std::vector<uint8_t> tail_rnd = make_random(72u * 1024u, 8082u);
        mixed.insert(mixed.end(), tail_rnd.begin(), tail_rnd.end());

        const std::vector<uint8_t> pure_rnd = make_random(200u * 1024u, 9090u);

        const std::vector<uint8_t>* payloads[2] = {&mixed, &pure_rnd};
        const bulatlz_codec         codecs[2]   = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};

        for (size_t pi = 0u; pi < 2u; ++pi) {
            const std::vector<uint8_t>& payload = *payloads[pi];
            for (size_t ci = 0u; ci < 2u; ++ci) {
                bulatlz::Params p      = bulatlz::default_params(codecs[ci]);
                p.block_size           = static_cast<uint32_t>(blk_sz);
                auto                 padded = make_padded(payload, p);
                const size_t         ov     = padded.size() - payload.size();
                std::vector<uint8_t> dst(bulatlz::compress_bound(p, payload.size()));
                size_t               out_sz = 0u;
                bulatlz::Stats       st{};
                assert(comp.compress(p, padded.data(), payload.size(), ov, dst.data(), dst.size(), out_sz, &st)
                       == BULATLZ_OK);
                assert(out_sz > 0u);
                assert(st.blocks == 2u);
                assert(st.compressed_size == out_sz);

                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                    verify_inflate(dst.data(), out_sz, payload);
#endif
                } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_zstd_decompress(dst.data(), out_sz, payload);
#endif
                }
            }
        }
    }
}

#if defined(_WIN32) || defined(MAP_ANONYMOUS) || defined(MAP_ANON)
// Page-backed buffer terminated by an inaccessible hardware guard page (PAGE_NOACCESS / PROT_NONE).
// Placing the end of `src + src_size + overrun` (or `dst + dst_cap`) flush against the guard page
// turns any 1-byte out-of-bounds read/write - including inside hand-written NASM kernels that
// AddressSanitizer does not instrument - into an immediate hardware fault.
class GuardPageBuf {
public:
    explicit GuardPageBuf(size_t min_usable) : base_(nullptr), total_bytes_(0u), usable_bytes_(0u) {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        assert(si.dwPageSize > 0u);
        const size_t page_size = static_cast<size_t>(si.dwPageSize);
#else
        const long ps = sysconf(_SC_PAGESIZE);
        assert(ps > 0);
        const size_t page_size = static_cast<size_t>(ps);
#endif
        const size_t req = (min_usable > 0u) ? min_usable : 1u;
        usable_bytes_    = ((req + page_size - 1u) / page_size) * page_size;
        total_bytes_     = usable_bytes_ + page_size;

#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, total_bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert(p != nullptr);
        DWORD      old_prot = 0u;
        const BOOL ok       = VirtualProtect(static_cast<uint8_t*>(p) + usable_bytes_,
                                             page_size,
                                             PAGE_NOACCESS,
                                             &old_prot);
        assert(ok != 0);
        (void)ok;
        base_ = static_cast<uint8_t*>(p);
#else
#  if defined(MAP_ANONYMOUS)
        const int anon_flag = MAP_ANONYMOUS;
#  else
        const int anon_flag = MAP_ANON;
#  endif
        void* p = mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | anon_flag, -1, 0);
        assert(p != MAP_FAILED);
        const int rc = mprotect(static_cast<uint8_t*>(p) + usable_bytes_, page_size, PROT_NONE);
        assert(rc == 0);
        (void)rc;
        base_ = static_cast<uint8_t*>(p);
#endif
    }

    ~GuardPageBuf() {
        if (base_ != nullptr) {
#ifdef _WIN32
            const BOOL ok = VirtualFree(base_, 0u, MEM_RELEASE);
            assert(ok != 0);
            (void)ok;
#else
            const int rc = munmap(base_, total_bytes_);
            assert(rc == 0);
            (void)rc;
#endif
        }
    }

    GuardPageBuf(const GuardPageBuf&)            = delete;
    GuardPageBuf& operator=(const GuardPageBuf&) = delete;

    // Returns a pointer whose `len`-th byte sits directly on the first byte of the guard page.
    uint8_t* tail_aligned(size_t len) const {
        assert(len <= usable_bytes_);
        return base_ + (usable_bytes_ - len);
    }

private:
    uint8_t* base_;
    size_t   total_bytes_;
    size_t   usable_bytes_;
};

// Page-backed buffer sandwiched between BOTH a leading and a trailing hardware guard page:
//   [ PAGE_NOACCESS / PROT_NONE | usable_bytes (multiple of page_size) | PAGE_NOACCESS / PROT_NONE ]
// Placing buf[0] at `head()` and sizing the chunk to `usable_bytes()` proves simultaneously that
// virtual-base shifting never reads 1 byte before buf[0] AND never reads past buf + prefix + src + overrun.
class SandwichedGuardBuf {
public:
    explicit SandwichedGuardBuf(size_t min_usable)
        : base_(nullptr), total_bytes_(0u), usable_bytes_(0u), page_size_(0u) {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        assert(si.dwPageSize > 0u);
        page_size_ = static_cast<size_t>(si.dwPageSize);
#else
        const long ps = sysconf(_SC_PAGESIZE);
        assert(ps > 0);
        page_size_ = static_cast<size_t>(ps);
#endif
        const size_t req = (min_usable > 0u) ? min_usable : 1u;
        usable_bytes_    = ((req + page_size_ - 1u) / page_size_) * page_size_;
        total_bytes_     = usable_bytes_ + 2u * page_size_;

#ifdef _WIN32
        void* p = VirtualAlloc(nullptr, total_bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert(p != nullptr);
        DWORD old_prot = 0u;
        assert(VirtualProtect(p, page_size_, PAGE_NOACCESS, &old_prot) != 0);
        assert(VirtualProtect(static_cast<uint8_t*>(p) + page_size_ + usable_bytes_,
                              page_size_, PAGE_NOACCESS, &old_prot) != 0);
        base_ = static_cast<uint8_t*>(p);
#else
#  if defined(MAP_ANONYMOUS)
        const int anon_flag = MAP_ANONYMOUS;
#  else
        const int anon_flag = MAP_ANON;
#  endif
        void* p = mmap(nullptr, total_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | anon_flag, -1, 0);
        assert(p != MAP_FAILED);
        assert(mprotect(p, page_size_, PROT_NONE) == 0);
        assert(mprotect(static_cast<uint8_t*>(p) + page_size_ + usable_bytes_, page_size_, PROT_NONE) == 0);
        base_ = static_cast<uint8_t*>(p);
#endif
    }

    ~SandwichedGuardBuf() {
        if (base_ != nullptr) {
#ifdef _WIN32
            const BOOL ok = VirtualFree(base_, 0u, MEM_RELEASE);
            assert(ok != 0);
            (void)ok;
#else
            const int rc = munmap(base_, total_bytes_);
            assert(rc == 0);
            (void)rc;
#endif
        }
    }

    SandwichedGuardBuf(const SandwichedGuardBuf&)            = delete;
    SandwichedGuardBuf& operator=(const SandwichedGuardBuf&) = delete;

    uint8_t* head() const { return base_ + page_size_; }
    size_t   usable_bytes() const { return usable_bytes_; }

private:
    uint8_t* base_;
    size_t   total_bytes_;
    size_t   usable_bytes_;
    size_t   page_size_;
};

void test_guard_page_overrun_and_dst_bounds() {
    bulatlz::Compressor comp;
    assert(comp.valid());

    // 1. Hardware guard-page enforcement for `src + src_size + ov` (ov == 0, partial, and recommended 128 B)
    //    across all Pass 1 (N in {4,5} x W in {8,16,32}), Pass 2 (M in {32,64}), and Pass 3 (K in {2,3,4,5}) kernels.
    {
        const std::vector<uint8_t> rep_aaa(20000u, static_cast<uint8_t>('A'));
        const std::vector<uint8_t> text = make_text_like(20000u, 9191u);
        GuardPageBuf               src_guard(rep_aaa.size() + 1024u);
        GuardPageBuf               dst_guard(64u * 1024u);

        const bulatlz_codec codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};
        const uint32_t      ns[3]     = {3u, 4u, 5u};
        const uint32_t      ws[3]     = {8u, 16u, 32u};
        const uint32_t      ms[2]     = {32u, 64u};
        const bulatlz_pass  passes[4] = {
            BULATLZ_PASS_CANDIDATES,
            BULATLZ_PASS_MATCHES,
            BULATLZ_PASS_PARSE,
            BULATLZ_PASS_ENCODE
        };

        const std::vector<uint8_t>* inputs[2] = {&rep_aaa, &text};
        for (size_t ii = 0u; ii < 2u; ++ii) {
            const std::vector<uint8_t>& payload = *inputs[ii];
            const uint8_t               pad_val = (ii == 0u) ? static_cast<uint8_t>('A') : static_cast<uint8_t>(0xAAu);

            for (size_t ci = 0u; ci < 2u; ++ci) {
                for (size_t ni = 0u; ni < 3u; ++ni) {
                    if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                        continue;
                    }
                    for (size_t wi = 0u; wi < 3u; ++wi) {
                        for (size_t mi = 0u; mi < 2u; ++mi) {
                            const uint32_t max_lens[3] = {ms[mi], (codecs[ci] == BULATLZ_CODEC_DEFLATE) ? 258u : 256u, 65536u};
                            for (size_t mli = 0u; mli < 3u; ++mli) {
                                if (wi != 0u && mli != 0u) {
                                    continue;
                                }
                                bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                                p.min_match_len   = ns[ni];
                                p.chain_len       = ws[wi];
                                p.fast_match_len  = ms[mi];
                                p.max_match_len   = max_lens[mli];
                                p.parser_k        = 2u + static_cast<uint32_t>((ni + wi + mi + mli) % 4u);
                                p.block_size      = 16384u;

                                const size_t ov_list[2] = {0u, bulatlz::recommended_input_overrun(p)};
                                for (size_t ovi = 0u; ovi < 2u; ++ovi) {
                                    const size_t ov      = ov_list[ovi];
                                    uint8_t*     src_ptr = src_guard.tail_aligned(payload.size() + ov);
                                    std::memcpy(src_ptr, payload.data(), payload.size());
                                    if (ov > 0u) {
                                        std::memset(src_ptr + payload.size(), pad_val, ov);
                                    }

                                    const size_t dst_cap = bulatlz::compress_bound(p, payload.size());
                                    uint8_t*     dst_ptr = dst_guard.tail_aligned(dst_cap);

                                    for (size_t pi = 0u; pi < 4u; ++pi) {
                                        if (wi != 0u && pi != 0u && pi != 3u) {
                                            continue;
                                        }
                                        bulatlz::Params rp     = p;
                                        rp.pass                = passes[pi];
                                        size_t          out_sz = 0u;
                                        const bulatlz_status st = bulatlz_compress(
                                            comp.raw(),
                                            &rp,
                                            src_ptr,
                                            payload.size(),
                                            ov,
                                            (rp.pass == BULATLZ_PASS_ENCODE) ? dst_ptr : nullptr,
                                            (rp.pass == BULATLZ_PASS_ENCODE) ? dst_cap : 0u,
                                            (rp.pass == BULATLZ_PASS_ENCODE) ? &out_sz : nullptr,
                                            nullptr);
                                        assert(st == BULATLZ_OK);
                                        if (rp.pass == BULATLZ_PASS_ENCODE) {
                                            assert(out_sz > 0u && out_sz <= dst_cap);
                                            if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                                                verify_inflate(dst_ptr, out_sz, payload);
#endif
                                            } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                                                verify_zstd_decompress(dst_ptr, out_sz, payload);
#endif
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Boundary sizes & partial src_overrun values (0..128) flush against hardware guard page,
        // including tiny block sizes (1, 5, 32, 64) and matches ending directly on EOF.
        const size_t edge_sizes[] = {
            1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 31u, 32u, 33u, 38u, 39u, 40u,
            63u, 64u, 65u, 70u, 71u, 72u, 128u, 256u, 257u, 258u, 259u, 4096u
        };
        const size_t   partial_ovs[] = {0u, 1u, 5u, 6u, 7u, 31u, 32u, 38u, 39u, 63u, 64u, 70u, 71u, 128u};
        const uint32_t edge_blks[4]  = {1u, 5u, 32u, 64u};
        for (size_t si = 0u; si < sizeof(edge_sizes) / sizeof(edge_sizes[0]); ++si) {
            const size_t sz = edge_sizes[si];
            for (size_t ci = 0u; ci < 2u; ++ci) {
                for (size_t ni = 0u; ni < 3u; ++ni) {
                    if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                        continue;
                    }
                    for (size_t wi = 0u; wi < 3u; ++wi) {
                        bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                        p.min_match_len   = ns[ni];
                        p.chain_len       = ws[wi];
                        p.fast_match_len  = ((si + wi) & 1u) ? 64u : 32u;
                        p.max_match_len   = UINT32_MAX;
                        p.block_size      = (sz <= 128u) ? edge_blks[si & 3u] : 16384u;
                        p.hash_bits       = 8u;

                        const size_t ov      = (wi == 0u) ? 0u : partial_ovs[(si + ci + ni + wi) % 14u];
                        uint8_t*     src_ptr = src_guard.tail_aligned(sz + ov);
                        std::memset(src_ptr, static_cast<uint8_t>('B'), sz);
                        if (ov > 0u) {
                            std::memset(src_ptr + sz, static_cast<uint8_t>(0xEEu), ov);
                        }

                        p.pass = BULATLZ_PASS_CANDIDATES;
                        assert(bulatlz_compress(comp.raw(), &p, src_ptr, sz, ov, nullptr, 0u, nullptr, nullptr)
                               == BULATLZ_OK);

                        p.pass               = BULATLZ_PASS_ENCODE;
                        const size_t dst_cap = bulatlz::compress_bound(p, sz);
                        uint8_t*     dst_ptr = dst_guard.tail_aligned(dst_cap);
                        size_t       out_sz  = 0u;
                        assert(comp.compress(p, src_ptr, sz, ov, dst_ptr, dst_cap, out_sz) == BULATLZ_OK);
                        assert(out_sz > 0u && out_sz <= dst_cap);
                        std::vector<uint8_t> exp(sz, static_cast<uint8_t>('B'));
                        if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                            verify_inflate(dst_ptr, out_sz, exp);
#endif
                        } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                            verify_zstd_decompress(dst_ptr, out_sz, exp);
#endif
                        }
                    }
                }
            }
        }

        // Sweep all 14 partial src_overrun thresholds on a fixed 512 B payload across all Zstd (N, W) x M
        for (size_t oi = 0u; oi < sizeof(partial_ovs) / sizeof(partial_ovs[0]); ++oi) {
            const size_t ov = partial_ovs[oi];
            for (size_t ni = 0u; ni < 3u; ++ni) {
                for (size_t wi = 0u; wi < 3u; ++wi) {
                    bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                    p.min_match_len   = ns[ni];
                    p.chain_len       = ws[wi];
                    p.fast_match_len  = (oi & 1u) ? 64u : 32u;
                    p.max_match_len   = 65536u;
                    p.hash_bits       = 8u;
                    const size_t sz   = 512u;
                    uint8_t* src_ptr  = src_guard.tail_aligned(sz + ov);
                    std::memcpy(src_ptr, text.data(), sz);
                    if (ov > 0u) {
                        std::memset(src_ptr + sz, 0xCC, ov);
                    }
                    const size_t dst_cap = bulatlz::compress_bound(p, sz);
                    uint8_t*     dst_ptr = dst_guard.tail_aligned(dst_cap);
                    size_t       out_sz  = 0u;
                    assert(comp.compress(p, src_ptr, sz, ov, dst_ptr, dst_cap, out_sz) == BULATLZ_OK);
                    assert(out_sz > 0u && out_sz <= dst_cap);
                }
            }
        }
        // 2. Dual hardware guard-page enforcement (flush BEFORE buf[0] AND flush AFTER buf + prefix + src + ov)
        //    across multi-step streaming (ov == 0 AND ov == 128; virtual base shift, Pass 2 prefetch sentinels,
        //    AVX2 aging, dict < M, and tiny chunks 1..7/32/64/71 after a long prefix) for all 6 (N, W) & both codecs!
        {
            const std::vector<uint8_t> long_text = make_text_like(64u * 1024u, 9393u);
            SandwichedGuardBuf         sand_buf(16u * 1024u);
            const size_t               sand_cap = sand_buf.usable_bytes();

            for (size_t ci = 0u; ci < 2u; ++ci) {
                for (size_t ni = 0u; ni < 3u; ++ni) {
                    if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                        continue;
                    }
                    for (size_t wi = 0u; wi < 3u; ++wi) {
                        const size_t ov_modes[2] = {0u, 128u};
                        for (size_t omi = 0u; omi < 2u; ++omi) {
                            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                            p.min_match_len   = ns[ni];
                            p.chain_len       = ws[wi];
                            p.max_match_len   = 65536u;
                            p.dict_size       = 4096u;
                            p.block_size      = 4096u;
                            p.hash_bits       = 8u;
                            if (codecs[ci] == BULATLZ_CODEC_ZSTD && ns[ni] == 3u) {
                                static const uint32_t kHt3Bits[3] = {1u, 14u, 18u};
                                p.ht3_bits                        = kHt3Bits[wi];
                            }
                            const size_t ov   = ov_modes[omi];

                            // Exact-fit chunk size: prefix_size + chunk_sz + ov == sand_cap ->
                            // BOTH buf[-1] AND buf[prefix + src + ov] are PAGE_NOACCESS / PROT_NONE!
                            const size_t chunk_sz = sand_cap - p.dict_size - ov;
                            uint8_t*     buf      = sand_buf.head();
                            std::vector<uint8_t> stream;
                            std::vector<uint8_t> expected;

                            assert(comp.compress_begin(p, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
                                   == BULATLZ_OK);

                            // Chunk 0 (prefix = 0, exact-fit inside sand_buf -> flush against both guards)
                            {
                                const size_t c0_sz = sand_cap - ov;
                                std::memcpy(buf, long_text.data(), c0_sz);
                                if (ov > 0u) {
                                    std::memset(buf + c0_sz, 0xAA, ov);
                                }
                                const size_t dcap = bulatlz::compress_bound(p, c0_sz);
                                uint8_t*     dptr = dst_guard.tail_aligned(dcap);
                                size_t       osz  = 0u;
                                assert(comp.compress_chunk(buf, 0u, c0_sz, ov, dptr, dcap, osz,
                                                           BULATLZ_END_CONTINUE) == BULATLZ_OK);
                                stream.insert(stream.end(), dptr, dptr + osz);
                                expected.insert(expected.end(), long_text.begin(),
                                                long_text.begin() + static_cast<ptrdiff_t>(c0_sz));
                            }

                            // Chunks 1 & 2 (prefix = dict_size, buf[0] flush against leading guard AND tail flush against trailing guard)
                            size_t off = expected.size();
                            for (int rep = 0; rep < 2; ++rep) {
                                std::memcpy(buf, long_text.data() + (off - p.dict_size), p.dict_size);
                                std::memcpy(buf + p.dict_size, long_text.data() + off, chunk_sz);
                                if (ov > 0u) {
                                    std::memset(buf + p.dict_size + chunk_sz, 0xBB, ov);
                                }
                                const size_t dcap = bulatlz::compress_bound(p, chunk_sz);
                                uint8_t*     dptr = dst_guard.tail_aligned(dcap);
                                size_t       osz  = 0u;
                                assert(comp.compress_chunk(buf, p.dict_size, chunk_sz, ov, dptr, dcap, osz,
                                                           BULATLZ_END_CONTINUE) == BULATLZ_OK);
                                stream.insert(stream.end(), dptr, dptr + osz);
                                expected.insert(expected.end(), long_text.begin() + static_cast<ptrdiff_t>(off),
                                                long_text.begin() + static_cast<ptrdiff_t>(off + chunk_sz));
                                off += chunk_sz;
                            }

                            // Chunk 3 (shrunk prefix = 1024 < dict_size -> triggers AVX2 aging, both ends flush against guards!)
                            {
                                const size_t shrunk_pref = 1024u;
                                const size_t c3_sz       = sand_cap - shrunk_pref - ov;
                                std::memcpy(buf, long_text.data() + (off - shrunk_pref), shrunk_pref);
                                std::memcpy(buf + shrunk_pref, long_text.data() + off, c3_sz);
                                if (ov > 0u) {
                                    std::memset(buf + shrunk_pref + c3_sz, 0xCC, ov);
                                }
                                const size_t dcap = bulatlz::compress_bound(p, c3_sz);
                                uint8_t*     dptr = dst_guard.tail_aligned(dcap);
                                size_t       osz  = 0u;
                                assert(comp.compress_chunk(buf, shrunk_pref, c3_sz, ov, dptr, dcap, osz,
                                                           BULATLZ_END_FINISH) == BULATLZ_OK);
                                stream.insert(stream.end(), dptr, dptr + osz);
                                expected.insert(expected.end(), long_text.begin() + static_cast<ptrdiff_t>(off),
                                                long_text.begin() + static_cast<ptrdiff_t>(off + c3_sz));
                            }

                            if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                                verify_inflate(stream.data(), stream.size(), expected);
#endif
                            } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                                verify_zstd_decompress_ex(stream.data(), stream.size(), nullptr, 0u, expected, false);
#endif
                            }
                        }
                    }
                }
            }

            // Tiny chunks (src_size in {1..7, 32, 64, 71}) after a long prefix with src_overrun == 0,
            // both chunk-0 external prefix and multi-step continuation, flush against trailing guard page!
            {
                const size_t tiny_chunk_sizes[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 32u, 64u, 71u};
                for (size_t ci = 0u; ci < 2u; ++ci) {
                    for (size_t ni = 0u; ni < 3u; ++ni) {
                        if (codecs[ci] == BULATLZ_CODEC_DEFLATE && ns[ni] == 3u) {
                            continue;
                        }
                        for (size_t wi = 0u; wi < 3u; ++wi) {
                            bulatlz::Params p = bulatlz::default_params(codecs[ci]);
                            p.min_match_len   = ns[ni];
                            p.chain_len       = ws[wi];
                            p.dict_size       = 4096u;
                            p.block_size      = 4096u;
                            p.hash_bits       = 8u;
                            if (codecs[ci] == BULATLZ_CODEC_ZSTD && ns[ni] == 3u) {
                                static const uint32_t kHt3Bits[3] = {1u, 14u, 18u};
                                p.ht3_bits                        = kHt3Bits[wi];
                            }

                            // 2a) Single final tiny chunk after 4096 B external prefix, 0 B overrun
                            for (size_t ti = 0u; ti < sizeof(tiny_chunk_sizes) / sizeof(tiny_chunk_sizes[0]); ++ti) {
                                const size_t ssz     = tiny_chunk_sizes[ti];
                                const size_t pfx     = 4096u;
                                uint8_t*     src_ptr = src_guard.tail_aligned(pfx + ssz);
                                std::memcpy(src_ptr, long_text.data(), pfx);
                                std::memcpy(src_ptr + pfx, long_text.data() + (pfx - ssz), ssz);

                                const size_t dcap = bulatlz::compress_bound(p, ssz);
                                uint8_t*     dptr = dst_guard.tail_aligned(dcap);
                                size_t       osz  = 0u;
                                assert(comp.compress_begin(p, ssz, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                                assert(comp.compress_chunk(src_ptr, pfx, ssz, 0u, dptr, dcap, osz,
                                                           BULATLZ_END_FINISH) == BULATLZ_OK);
                                std::vector<uint8_t> exp(src_ptr + pfx, src_ptr + pfx + ssz);
                                if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                                    verify_inflate_with_dict(dptr, osz, src_ptr, pfx, exp);
#endif
                                } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                                    verify_zstd_decompress_with_prefix(dptr, osz, src_ptr, pfx, exp);
#endif
                                }
                            }

                            // 2b) Multi-step chain: 4096 B chunk 0 followed by tiny chunks {1..7, 32, 64, 71} at ov == 0
                            std::vector<uint8_t> stream;
                            std::vector<uint8_t> expected;
                            assert(comp.compress_begin(p, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
                                   == BULATLZ_OK);
                            size_t off = 0u;
                            {
                                const size_t c0 = 4096u;
                                uint8_t*     sp = src_guard.tail_aligned(c0);
                                std::memcpy(sp, long_text.data(), c0);
                                const size_t dcap = bulatlz::compress_bound(p, c0);
                                uint8_t*     dptr = dst_guard.tail_aligned(dcap);
                                size_t       osz  = 0u;
                                assert(comp.compress_chunk(sp, 0u, c0, 0u, dptr, dcap, osz,
                                                           BULATLZ_END_CONTINUE) == BULATLZ_OK);
                                stream.insert(stream.end(), dptr, dptr + osz);
                                expected.insert(expected.end(), sp, sp + c0);
                                off += c0;
                            }
                            const size_t ntiny = sizeof(tiny_chunk_sizes) / sizeof(tiny_chunk_sizes[0]);
                            for (size_t ti = 0u; ti < ntiny; ++ti) {
                                const size_t         ssz = tiny_chunk_sizes[ti];
                                const size_t         pfx = 4096u;
                                uint8_t*             sp  = src_guard.tail_aligned(pfx + ssz);
                                std::memcpy(sp, long_text.data() + (off - pfx), pfx + ssz);
                                const size_t         dcap = bulatlz::compress_bound(p, ssz);
                                uint8_t*             dptr = dst_guard.tail_aligned(dcap);
                                size_t               osz  = 0u;
                                const bulatlz::EndOp op   = (ti + 1u == ntiny)
                                                                ? BULATLZ_END_FINISH
                                                                : BULATLZ_END_CONTINUE;
                                assert(comp.compress_chunk(sp, pfx, ssz, 0u, dptr, dcap, osz, op) == BULATLZ_OK);
                                stream.insert(stream.end(), dptr, dptr + osz);
                                expected.insert(expected.end(), sp + pfx, sp + pfx + ssz);
                                off += ssz;
                            }
                            if (codecs[ci] == BULATLZ_CODEC_DEFLATE) {
#ifdef BULATLZ_HAS_ZLIB
                                verify_inflate(stream.data(), stream.size(), expected);
#endif
                            } else {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                                verify_zstd_decompress_ex(stream.data(), stream.size(), nullptr, 0u, expected, false);
#endif
                            }
                        }
                    }
                }
            }

            // dict_size = 16 < fast_match_len = 64 with buf[0] flush against leading guard page (ov == 0)!
            // Verifies Case A tail-insert clamping never reads before buf[0] or past end.
            {
                bulatlz::Params p = bulatlz::default_params(BULATLZ_CODEC_ZSTD);
                p.dict_size       = 16u;
                p.fast_match_len  = 64u;
                p.max_match_len   = 64u;
                p.hash_bits       = 6u;
                uint8_t*     buf  = sand_buf.head();
                const size_t c0   = 200u;
                const size_t c1   = sand_cap - p.dict_size;
                std::vector<uint8_t> stream;
                std::vector<uint8_t> expected(long_text.begin(), long_text.begin() + static_cast<ptrdiff_t>(c0 + c1));

                assert(comp.compress_begin(p, c0 + c1, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                std::memcpy(buf, expected.data(), c0);
                size_t dcap = bulatlz::compress_bound(p, c0);
                size_t osz  = 0u;
                assert(comp.compress_chunk(buf, 0u, c0, 0u, dst_guard.tail_aligned(dcap), dcap, osz,
                                           BULATLZ_END_CONTINUE) == BULATLZ_OK);
                stream.insert(stream.end(), dst_guard.tail_aligned(dcap), dst_guard.tail_aligned(dcap) + osz);

                std::memcpy(buf, expected.data() + (c0 - p.dict_size), p.dict_size + c1);
                dcap = bulatlz::compress_bound(p, c1);
                assert(comp.compress_chunk(buf, p.dict_size, c1, 0u, dst_guard.tail_aligned(dcap), dcap, osz,
                                           BULATLZ_END_FINISH) == BULATLZ_OK);
                stream.insert(stream.end(), dst_guard.tail_aligned(dcap), dst_guard.tail_aligned(dcap) + osz);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_decompress(stream.data(), stream.size(), expected);
#endif
            }
        }
    }

    // 3. Hardware guard-page enforcement for `dst + dst_cap` on tight overflow capacities (both codecs)
    {
        const std::vector<uint8_t> payload = make_text_like(40000u, 9292u);
        GuardPageBuf               src_guard(payload.size() + 1024u);
        GuardPageBuf               dst_guard(96u * 1024u);
        const bulatlz_codec        codecs[2] = {BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD};

        for (size_t ci = 0u; ci < 2u; ++ci) {
            bulatlz::Params p       = bulatlz::default_params(codecs[ci]);
            p.block_size            = 16384u;
            const size_t ov         = bulatlz::recommended_input_overrun(p);
            uint8_t*     src_ptr    = src_guard.tail_aligned(payload.size() + ov);
            std::memcpy(src_ptr, payload.data(), payload.size());
            std::memset(src_ptr + payload.size(), 0, ov);

            const size_t bound   = bulatlz::compress_bound(p, payload.size());
            uint8_t*     dst_ref = dst_guard.tail_aligned(bound);
            size_t       ref_sz  = 0u;
            assert(comp.compress(p, src_ptr, payload.size(), ov, dst_ref, bound, ref_sz) == BULATLZ_OK);
            assert(ref_sz > 64u);

            const size_t small_caps[5] = {1u, 7u, 64u, ref_sz / 2u, ref_sz - 1u};
            for (size_t ki = 0u; ki < 5u; ++ki) {
                const size_t cap     = small_caps[ki];
                uint8_t*     dst_ptr = dst_guard.tail_aligned(cap);
                size_t       out_sz  = 123u;
                assert(comp.compress(p, src_ptr, payload.size(), ov, dst_ptr, cap, out_sz)
                       == BULATLZ_ERR_DST_TOO_SMALL);
                assert(out_sz == 0u);
            }
        }
    }
}
#endif
#endif // BULATLZ_HAS_ASM

} // namespace

int main() {
#ifdef BULATLZ_HAS_ASM
    if (bulatlz::detect_isa() != BULATLZ_ISA_X86_64_V3) {
        std::printf("test-bulatlz-api-safety: SKIPPED (CPU does not support x86-64-v3)\n");
        return 77;
    }
    test_multithreaded_compress();
    test_unaligned_and_large_multiblock();
#if defined(_WIN32) || defined(MAP_ANONYMOUS) || defined(MAP_ANON)
    test_guard_page_overrun_and_dst_bounds();
#endif
    std::printf("test-bulatlz-api-safety: ALL PASSED\n");
    return 0;
#else
    std::printf("test-bulatlz-api-safety: SKIPPED (ASM disabled)\n");
    return 77;
#endif
}
