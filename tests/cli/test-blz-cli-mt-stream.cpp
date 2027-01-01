// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Unit and end-to-end tests for blz bounded-RAM multi-threaded streaming compression,
// default physical-core auto-MT, and lowered per-thread worker priority.
// Test index:
//   - test_worker_priority_and_history_tail : per-thread OS priority lowering (main thread unchanged) & HistoryTail
//   - test_mt_stream_overlapping_unit       : fast path (0 threads), bit-exact T=2/4/8 Zstd/DEFLATE, overlap > job_size, unknown-size
//   - test_mt_stream_split_and_errors_unit  : -B single-shot & multi-job MT (Zstd & DEFLATE), lazy header, abort & pool reuse
//   - test_cli_mt_stream_e2e                : blz subprocess auto-MT, determinism, -B parity (Zstd/DEFLATE), -T1/BLZ_NBTHREADS, multi-file/--rm, --priority=rt, POSIX FIFO

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <sys/resource.h>
#elif defined(__APPLE__)
#  include <pthread/qos.h>
#endif

#include <bulatlz.hpp>

#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "mt.hpp"
#include "mt_stream.hpp"
#include "mt_stream_pool.hpp"
#include "options.hpp"
#include "stream.hpp"
#include "sys_cpu.hpp"
#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

struct VecWriterCtx {
    std::vector<uint8_t> out;
    std::vector<size_t>  write_sizes;
    size_t               fail_on_call = 0u; // 0 = never fail, 1+ = fail on Nth write
    size_t               calls        = 0u;
};

bool vec_write_cb(void* raw_ctx, const uint8_t* data, size_t size, std::string& err) {
    VecWriterCtx* const ctx = static_cast<VecWriterCtx*>(raw_ctx);
    ++ctx->calls;
    if (ctx->fail_on_call != 0u && ctx->calls == ctx->fail_on_call) {
        err = "injected write failure";
        return false;
    }
    ctx->out.insert(ctx->out.end(), data, data + size);
    ctx->write_sizes.push_back(size);
    return true;
}

blz::cli::OutputWriter make_vec_writer(VecWriterCtx& ctx) noexcept {
    blz::cli::OutputWriter w;
    w.write_fn = &vec_write_cb;
    w.ctx      = &ctx;
    return w;
}

std::FILE* open_binary_read(const fs::path& p) {
#ifdef _WIN32
    return _wfopen(p.c_str(), L"rb");
#else
    return std::fopen(p.c_str(), "rb");
#endif
}

bool truncate_file_on_disk(const fs::path& p, uint64_t new_size) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(
        p.c_str(), GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(new_size);
    const BOOL ok = (SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0) && (SetEndOfFile(h) != 0);
    CloseHandle(h);
    return ok != 0;
#else
    return ::truncate(p.c_str(), static_cast<off_t>(new_size)) == 0;
#endif
}

uint64_t parse_bench_csize(const std::string& stdout_text) {
    const size_t arrow = stdout_text.find("->");
    assert(arrow != std::string::npos);
    size_t pos = arrow + 2u;
    while (pos < stdout_text.size() && stdout_text[pos] == ' ') {
        ++pos;
    }
    assert(pos < stdout_text.size() && stdout_text[pos] >= '0' && stdout_text[pos] <= '9');
    uint64_t val = 0u;
    while (pos < stdout_text.size() && stdout_text[pos] >= '0' && stdout_text[pos] <= '9') {
        val = val * 10u + static_cast<uint64_t>(stdout_text[pos] - '0');
        ++pos;
    }
    return val;
}

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
size_t count_zstd_frames(const std::vector<uint8_t>&     compressed,
                         std::vector<unsigned long long>* out_fcs = nullptr) {
    if (out_fcs != nullptr) {
        out_fcs->clear();
    }
    size_t pos    = 0u;
    size_t frames = 0u;
    while (pos < compressed.size()) {
        const size_t rem = compressed.size() - pos;
        const size_t fsz = ZSTD_findFrameCompressedSize(compressed.data() + pos, rem);
        assert(!ZSTD_isError(fsz));
        assert(fsz > 0u && fsz <= rem);
        if (out_fcs != nullptr) {
            out_fcs->push_back(ZSTD_getFrameContentSize(compressed.data() + pos, fsz));
        }
        pos += fsz;
        ++frames;
    }
    assert(pos == compressed.size());
    return frames;
}

void verify_each_zstd_frame_standalone(const std::vector<uint8_t>& compressed,
                                       const std::vector<uint8_t>& expected,
                                       size_t                      expected_frames) {
    size_t               pos    = 0u;
    size_t               frames = 0u;
    std::vector<uint8_t> combined;
    combined.reserve(expected.size());

    ZSTD_DStream* const ds = ZSTD_createDStream();
    assert(ds != nullptr);
    std::vector<uint8_t> scratch(65536u);

    while (pos < compressed.size()) {
        const size_t rem = compressed.size() - pos;
        const size_t fsz = ZSTD_findFrameCompressedSize(compressed.data() + pos, rem);
        assert(!ZSTD_isError(fsz));
        assert(fsz > 0u && fsz <= rem);

        assert(!ZSTD_isError(ZSTD_initDStream(ds)));
        ZSTD_inBuffer in{compressed.data() + pos, fsz, 0u};
        size_t        ret = 1u;
        while (in.pos < in.size) {
            ZSTD_outBuffer out{scratch.data(), scratch.size(), 0u};
            ret = ZSTD_decompressStream(ds, &out, &in);
            assert(!ZSTD_isError(ret));
            combined.insert(combined.end(), scratch.begin(),
                            scratch.begin() + static_cast<ptrdiff_t>(out.pos));
        }
        assert(ret == 0u);
        pos += fsz;
        ++frames;
    }

    ZSTD_freeDStream(ds);
    assert(frames == expected_frames);
    assert(combined == expected);
}
#endif

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
pid_t spawn_fifo_writer(const fs::path& fifo_p, const std::vector<uint8_t>& payload) {
    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
        const int wfd = ::open(fifo_p.c_str(), O_WRONLY);
        if (wfd >= 0) {
            size_t off = 0u;
            while (off < payload.size()) {
                const ssize_t n = ::write(wfd, payload.data() + off, payload.size() - off);
                if (n <= 0) {
                    break;
                }
                off += static_cast<size_t>(n);
            }
            ::close(wfd);
        }
        _exit(0);
    }
    return pid;
}
#endif

void test_worker_priority_and_history_tail() {
    // 1. Per-thread OS priority lowering leaves the main thread priority untouched.
    {
#ifdef _WIN32
        const int        main_before = GetThreadPriority(GetCurrentThread());
        std::atomic<int> worker_prio{THREAD_PRIORITY_ERROR_RETURN};
        std::atomic<bool> worker_ok{false};
        std::thread       t([&]() {
            worker_ok.store(blz::cli::set_current_thread_low_priority());
            worker_prio.store(GetThreadPriority(GetCurrentThread()));
        });
        t.join();
        assert(worker_ok.load());
        assert(worker_prio.load() == THREAD_PRIORITY_BELOW_NORMAL);
        assert(GetThreadPriority(GetCurrentThread()) == main_before);
#elif defined(__linux__)
        errno                 = 0;
        const int main_before = getpriority(PRIO_PROCESS, 0);
        assert(!(main_before == -1 && errno != 0));
        std::atomic<int>  worker_nice{-999};
        std::atomic<int>  worker_errno{0};
        std::atomic<bool> worker_ok{false};
        std::atomic<bool> worker_idemp{false};
        std::thread       t([&]() {
            errno         = 0;
            const bool ok = blz::cli::set_current_thread_low_priority();
            worker_errno.store(ok ? 0 : errno);
            worker_ok.store(ok);
            errno = 0;
            worker_nice.store(getpriority(PRIO_PROCESS, 0));
            worker_idemp.store(blz::cli::set_current_thread_low_priority());
        });
        t.join();
        if (worker_ok.load()) {
            assert(worker_idemp.load());
            assert(worker_nice.load() >= 10);
        } else {
            const int ec = worker_errno.load();
            assert(ec == EPERM || ec == EACCES || ec == ENOSYS);
            std::printf("test-blz-cli-mt-stream: NOTE: setpriority(10) denied by environment (errno=%d); "
                        "skipping worker nice assertion\n",
                        ec);
        }
        errno = 0;
        assert(getpriority(PRIO_PROCESS, 0) == main_before);
#elif defined(__APPLE__)
        qos_class_t main_before = QOS_CLASS_UNSPECIFIED;
        int         main_rel    = 0;
        assert(pthread_get_qos_class_np(pthread_self(), &main_before, &main_rel) == 0);
        std::atomic<unsigned> worker_qos{0u};
        std::atomic<bool>     worker_ok{false};
        std::thread           t([&]() {
            worker_ok.store(blz::cli::set_current_thread_low_priority());
            qos_class_t q   = QOS_CLASS_UNSPECIFIED;
            int         rel = 0;
            if (pthread_get_qos_class_np(pthread_self(), &q, &rel) == 0) {
                worker_qos.store(static_cast<unsigned>(q));
            }
        });
        t.join();
        assert(worker_ok.load());
        assert(worker_qos.load() == static_cast<unsigned>(QOS_CLASS_UTILITY));
        qos_class_t main_after = QOS_CLASS_UNSPECIFIED;
        assert(pthread_get_qos_class_np(pthread_self(), &main_after, &main_rel) == 0);
        assert(main_after == main_before);
#else
        std::thread t([]() { (void)blz::cli::set_current_thread_low_priority(); });
        t.join();
#endif
    }

    // 2. HistoryTail: overlap == 0, overlap <= job_size, and overlap > job_size (sliding memmove)
    {
        blz::cli::HistoryTail tail;
        assert(tail.size() == 0u && tail.capacity() == 0u);

        const std::vector<uint8_t> src = make_random(500u, 1111u);
        tail.reset(0u);
        tail.append(src.data(), src.size());
        assert(tail.size() == 0u);
        tail.copy_to(nullptr);

        // Single-memcpy path: append(n >= cap)
        tail.reset(64u);
        tail.append(src.data(), 200u);
        assert(tail.size() == 64u);
        std::vector<uint8_t> out(64u);
        tail.copy_to(out.data());
        assert(std::memcmp(out.data(), src.data() + 136u, 64u) == 0);

        tail.append(src.data() + 200u, 64u);
        assert(tail.size() == 64u);
        tail.copy_to(out.data());
        assert(std::memcmp(out.data(), src.data() + 200u, 64u) == 0);

        // Sliding overlap > job_size path: cap = 100, chunk steps = {30, 35, 50, 40, 17, 99, 100, 150}
        const std::vector<size_t> steps = {30u, 35u, 50u, 40u, 17u, 99u, 100u, 150u};
        const std::vector<uint8_t> big  = make_random(600u, 2222u);
        tail.reset(100u);
        size_t pos = 0u;
        for (size_t st : steps) {
            tail.append(big.data() + pos, st);
            pos += st;
            const size_t exp_len = std::min<size_t>(pos, 100u);
            assert(tail.size() == exp_len);
            std::vector<uint8_t> got(exp_len);
            tail.copy_to(got.data());
            assert(std::memcmp(got.data(), big.data() + (pos - exp_len), exp_len) == 0);
        }

        // Reset to smaller and larger capacity reuses buffer cleanly
        tail.reset(32u);
        assert(tail.size() == 0u && tail.capacity() == 32u);
        tail.append(big.data(), 40u);
        assert(tail.size() == 32u);
        assert(std::memcmp(tail.data(), big.data() + 8u, 32u) == 0);

        tail.reset(256u);
        assert(tail.size() == 0u && tail.capacity() == 256u);
        tail.append(big.data(), 300u);
        assert(tail.size() == 256u);
        assert(std::memcmp(tail.data(), big.data() + 44u, 256u) == 0);
    }
}

void test_mt_stream_overlapping_unit(const fs::path& tmp_dir) {
    bulatlz::Compressor st_comp;
    assert(st_comp.valid());
    blz::cli::RawBuffer st_in;
    blz::cli::RawBuffer st_dst;
    std::string         err;

    constexpr uint64_t kJob = 64ULL << 10; // 64 KiB

    // 1. Fast single-shot path (known-size <= job_size and short unknown-size):
    //    MUST spawn 0 background workers and preserve exact downsizing & Frame_Content_Size.
    {
        blz::cli::MtStreamPool pool(8u, true);
        assert(pool.workers_spawned() == 0u);

        const std::vector<uint8_t> small_data = make_text_like(40000u, 10101u);
        const fs::path             small_p    = tmp_dir / "mt_fast_40k.bin";
        write_bytes(small_p, small_data);

        blz::cli::Options opts;
        opts.codec                  = BULATLZ_CODEC_ZSTD;
        opts.level                  = 8;
        opts.overrides.has_job_size = true;
        opts.overrides.job_size     = kJob;

        blz::cli::InputStream s_known;
        assert(s_known.open_file(small_p.string(), err));
        VecWriterCtx                   w_known;
        blz::cli::StreamCompressResult r_known;
        assert(blz::cli::compress_stream_multi_thread(
            s_known, opts, 8u, pool, st_comp, st_in, st_dst, make_vec_writer(w_known), r_known, err));
        assert(pool.workers_spawned() == 0u);
        assert(r_known.src_bytes == small_data.size() && r_known.frames == 1u && r_known.threads_used == 1u);
        assert(r_known.report_params.dict_size == small_data.size());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(w_known.out, small_data);
#endif

        // Short unknown-size stream (<= job_size) also spawns 0 workers
        std::FILE* const fp = open_binary_read(small_p);
        assert(fp != nullptr);
        blz::cli::InputStream s_unk;
        assert(s_unk.open_cfile_stream(fp, "unk-40k", true));
        VecWriterCtx                   w_unk;
        blz::cli::StreamCompressResult r_unk;
        assert(blz::cli::compress_stream_multi_thread(
            s_unk, opts, 8u, pool, st_comp, st_in, st_dst, make_vec_writer(w_unk), r_unk, err));
        assert(pool.workers_spawned() == 0u);
        assert(w_unk.out == w_known.out);

        // 0-byte file also spawns 0 workers
        const fs::path empty_p = tmp_dir / "mt_empty.bin";
        write_bytes(empty_p, {});
        blz::cli::InputStream s_emp;
        assert(s_emp.open_file(empty_p.string(), err));
        VecWriterCtx                   w_emp;
        blz::cli::StreamCompressResult r_emp;
        assert(blz::cli::compress_stream_multi_thread(
            s_emp, opts, 8u, pool, st_comp, st_in, st_dst, make_vec_writer(w_emp), r_emp, err));
        assert(pool.workers_spawned() == 0u && r_emp.frames == 1u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(w_emp.out, {});
#endif
    }

    // 2. Bit-exact determinism across T=2, T=4, T=8 for Zstd (-C ON/OFF) & raw DEFLATE
    //    across exact k*job, k*job-1, k*job+1 boundaries, plus pool reuse across changing thread caps.
    {
        blz::cli::MtStreamPool pool(8u, true);
        const std::vector<size_t> sizes = {
            5u * static_cast<size_t>(kJob),
            5u * static_cast<size_t>(kJob) - 1u,
            5u * static_cast<size_t>(kJob) + 1u,
        };

        for (size_t sz : sizes) {
            const fs::path             p       = tmp_dir / ("mt_det_" + std::to_string(sz) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(sz, 30303u + sz);
            write_bytes(p, payload);

            // Zstd checksum ON vs OFF
            std::vector<uint8_t> z_on_ref;
            std::vector<uint8_t> z_off_ref;
            for (int csum = 0; csum < 2; ++csum) {
                blz::cli::Options opts;
                opts.codec                  = BULATLZ_CODEC_ZSTD;
                opts.level                  = 8;
                opts.overrides.has_dict     = true;
                opts.overrides.dict_bytes   = 128ULL << 10; // 128 KiB (> 64 KiB job_size!)
                opts.overrides.has_job_size = true;
                opts.overrides.job_size     = kJob;
                opts.overrides.checksum     = (csum == 1) ? blz::cli::ChecksumMode::enabled
                                                          : blz::cli::ChecksumMode::disabled;

                std::vector<uint8_t> first_out;
                // Deliberately test 8 -> 2 -> 4 order to exercise both notify_one and notify_all paths!
                for (uint32_t nt : {8u, 2u, 4u}) {
                    blz::cli::InputStream s;
                    assert(s.open_file(p.string(), err));
                    VecWriterCtx                   wctx;
                    blz::cli::StreamCompressResult res;
                    assert(blz::cli::compress_stream_multi_thread(
                        s, opts, nt, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err));
                    assert(res.src_bytes == sz && res.out_bytes == wctx.out.size() && res.frames == 1u);
                    assert(res.mt_overlap_active && res.mt_job_size == kJob && res.mt_overlap == (128ULL << 10));
                    if (first_out.empty()) {
                        first_out = wctx.out;
                    } else {
                        assert(wctx.out == first_out);
                    }
                }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_single_frame(first_out, payload);
#endif
                if (csum == 1) {
                    z_on_ref = first_out;
                } else {
                    z_off_ref = first_out;
                }
            }
            assert(z_on_ref.size() == z_off_ref.size() + 4u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            std::vector<uint8_t> bad = z_on_ref;
            bad.back() ^= 0x01u;
            std::vector<uint8_t> dec(sz + 64u);
            assert(ZSTD_isError(ZSTD_decompress(dec.data(), dec.size(), bad.data(), bad.size())));
#endif

            // Raw DEFLATE
            blz::cli::Options dopts;
            dopts.codec                  = BULATLZ_CODEC_DEFLATE;
            dopts.level                  = 8;
            dopts.overrides.has_job_size = true;
            dopts.overrides.job_size     = kJob;

            std::vector<uint8_t> def_ref;
            for (uint32_t nt : {2u, 4u, 8u}) {
                blz::cli::InputStream s;
                assert(s.open_file(p.string(), err));
                VecWriterCtx                   wctx;
                blz::cli::StreamCompressResult res;
                assert(blz::cli::compress_stream_multi_thread(
                    s, dopts, nt, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err));
                assert(res.src_bytes == sz && res.out_bytes == wctx.out.size() && res.frames == 1u);
                if (def_ref.empty()) {
                    def_ref = wctx.out;
                } else {
                    assert(wctx.out == def_ref);
                }
            }
#ifdef BULATLZ_HAS_ZLIB
            verify_deflate_raw(def_ref, payload);
#endif
        }
    }

    // 3. Overlap compression gain proof with overlap > job_size (dict = 256 KiB, job = 64 KiB, 512 KiB)
    {
        const size_t         total   = size_t{512} << 10;
        std::vector<uint8_t> payload = make_random(total, 54321u);
        // Copy a 16 KiB segment from offset 16 KiB to offset 224 KiB (distance 208 KiB, across 3 jobs)
        // and from offset 100 KiB to offset 320 KiB (distance 220 KiB, across 3+ jobs, post-sliding!).
        std::memcpy(payload.data() + (224u << 10), payload.data() + (16u << 10), 16u << 10);
        std::memcpy(payload.data() + (320u << 10), payload.data() + (100u << 10), 16u << 10);
        const fs::path p = tmp_dir / "mt_ov_gt_job.bin";
        write_bytes(p, payload);

        blz::cli::MtStreamPool pool(4u, true);
        blz::cli::Options      opts;
        opts.codec                  = BULATLZ_CODEC_ZSTD;
        opts.level                  = 8;
        opts.overrides.has_dict     = true;
        opts.overrides.dict_bytes   = 256ULL << 10;
        opts.overrides.hash_kind    = blz::cli::HashOverrideKind::bytes;
        opts.overrides.hash_value   = 4ULL << 20; // avoid 1 MiB small-file hash eviction at 220 KiB distance
        opts.overrides.has_job_size = true;
        opts.overrides.job_size     = 64ULL << 10;

        blz::cli::InputStream s_full;
        assert(s_full.open_file(p.string(), err));
        VecWriterCtx                   w_full;
        blz::cli::StreamCompressResult r_full;
        assert(blz::cli::compress_stream_multi_thread(
            s_full, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(w_full), r_full, err));

        opts.overrides.overlap_mode = blz::cli::OverlapMode::log_scale;
        opts.overrides.overlap_log  = 1u; // 0 bytes overlap
        blz::cli::InputStream s_noov;
        assert(s_noov.open_file(p.string(), err));
        VecWriterCtx                   w_noov;
        blz::cli::StreamCompressResult r_noov;
        assert(blz::cli::compress_stream_multi_thread(
            s_noov, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(w_noov), r_noov, err));

        // Both 16 KiB cross-job matches (warmup + post-sliding) must be found (~30 KiB saved).
        assert(w_full.out.size() + 28000u < w_noov.out.size());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(w_full.out, payload);
        verify_zstd_single_frame(w_noov.out, payload);
#endif
    }

    // 4. Long unknown-size streams (Zstd -> UNKNOWN FCS single frame, DEFLATE -> valid raw stream)
    {
        const size_t               sz      = 300000u;
        const std::vector<uint8_t> payload = make_text_like(sz, 60606u);
        const fs::path             p       = tmp_dir / "mt_unk_long.bin";
        write_bytes(p, payload);

        blz::cli::MtStreamPool pool(4u, true);

        blz::cli::Options zopts;
        zopts.codec                  = BULATLZ_CODEC_ZSTD;
        zopts.level                  = 8;
        zopts.overrides.has_job_size = true;
        zopts.overrides.job_size     = 64ULL << 10;

        std::FILE* const fp_z = open_binary_read(p);
        assert(fp_z != nullptr);
        blz::cli::InputStream sz_in;
        assert(sz_in.open_cfile_stream(fp_z, "unk-zstd", true));
        VecWriterCtx                   wz;
        blz::cli::StreamCompressResult rz;
        assert(blz::cli::compress_stream_multi_thread(
            sz_in, zopts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wz), rz, err));
        assert(rz.src_bytes == sz && rz.frames == 1u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        std::vector<unsigned long long> fcs;
        assert(count_zstd_frames(wz.out, &fcs) == 1u && fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
        verify_zstd_concatenated(wz.out, payload);
#endif

        blz::cli::Options dopts;
        dopts.codec                  = BULATLZ_CODEC_DEFLATE;
        dopts.level                  = 8;
        dopts.overrides.has_job_size = true;
        dopts.overrides.job_size     = 64ULL << 10;

        std::FILE* const fp_d = open_binary_read(p);
        assert(fp_d != nullptr);
        blz::cli::InputStream sd_in;
        assert(sd_in.open_cfile_stream(fp_d, "unk-def", true));
        VecWriterCtx                   wd;
        blz::cli::StreamCompressResult rd;
        assert(blz::cli::compress_stream_multi_thread(
            sd_in, dopts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wd), rd, err));
        assert(rd.src_bytes == sz && rd.frames == 1u);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(wd.out, payload);
#endif
    }
}

void test_mt_stream_split_and_errors_unit(const fs::path& tmp_dir) {
    bulatlz::Compressor st_comp;
    assert(st_comp.valid());
    blz::cli::RawBuffer st_in;
    blz::cli::RawBuffer st_dst;
    std::string         err;

    // 1. -B single-shot MT mode (split_size = 64 KiB): bit-exact with compress_stream_single_thread (Zstd & DEFLATE)
    for (bulatlz_codec codec : {BULATLZ_CODEC_ZSTD, BULATLZ_CODEC_DEFLATE}) {
        blz::cli::Options opts;
        opts.codec      = codec;
        opts.level      = 8;
        opts.has_split  = true;
        opts.split_size = 64ULL << 10;

        const std::vector<std::pair<size_t, size_t>> cases = {
            {0u, 1u},
            {40000u, 1u},
            {3u * (64u << 10), 3u},
            {3u * (64u << 10) + 1u, 4u},
        };
        for (const auto& kv : cases) {
            const size_t               total   = kv.first;
            const size_t               exp_fr  = kv.second;
            const fs::path             p       = tmp_dir / ("mt_spl_ss_" + std::to_string(static_cast<int>(codec)) + "_" + std::to_string(total) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(total, 70707u + total);
            write_bytes(p, payload);

            // Reference ST output
            blz::cli::InputStream s_st;
            assert(s_st.open_file(p.string(), err));
            VecWriterCtx                   w_st;
            blz::cli::StreamCompressResult r_st;
            assert(blz::cli::compress_stream_single_thread(
                s_st, opts, st_comp, st_in, st_dst, make_vec_writer(w_st), r_st, err));
            assert(r_st.frames == exp_fr);

            for (int known = 0; known < 2; ++known) {
                blz::cli::MtStreamPool pool(4u, true);
                blz::cli::InputStream  s;
                if (known == 1) {
                    assert(s.open_file(p.string(), err));
                } else {
                    std::FILE* const fp = open_binary_read(p);
                    assert(fp != nullptr && s.open_cfile_stream(fp, "unk-spl-ss", true));
                }
                VecWriterCtx                   w_mt;
                blz::cli::StreamCompressResult r_mt;
                assert(blz::cli::compress_stream_multi_thread(
                    s, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(w_mt), r_mt, err));
                assert(r_mt.src_bytes == total && r_mt.frames == exp_fr);
                assert(w_mt.out == w_st.out);
                if (total <= opts.split_size) {
                    assert(pool.workers_spawned() == 0u);
                }
                if (codec == BULATLZ_CODEC_ZSTD) {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                    verify_each_zstd_frame_standalone(w_mt.out, payload, exp_fr);
#endif
                } else {
                    assert(w_mt.write_sizes.size() == exp_fr);
#ifdef BULATLZ_HAS_ZLIB
                    verify_deflate_raw(w_mt.out, payload);
                    size_t c_off = 0u;
                    size_t p_off = 0u;
                    for (size_t fi = 0u; fi < exp_fr; ++fi) {
                        const size_t c_sz = w_mt.write_sizes[fi];
                        const size_t p_sz = (total > p_off)
                                                ? static_cast<size_t>(std::min<uint64_t>(opts.split_size, total - p_off))
                                                : 0u;
                        verify_deflate_raw_chunk_standalone(
                            w_mt.out.data() + c_off, c_sz,
                            (p_sz > 0u) ? (payload.data() + p_off) : nullptr, p_sz,
                            (fi + 1u == exp_fr));
                        c_off += c_sz;
                        p_off += p_sz;
                    }
                    assert(c_off == w_mt.out.size() && p_off == total);
#endif
                }
            }
        }
    }

    // 2. -B multi-job per-frame MT mode (explicit --jobsize < split_size AND > max_single_shot_split_override)
    {
        blz::cli::MtStreamPool pool(4u, true);

        // 2a. Explicit --jobsize=64k with -B200k on 450 KiB (frames: 200K + 200K + 50K) and exact 400 KiB (2 frames)
        for (size_t total : {size_t{450u << 10}, size_t{400u << 10}}) {
            const size_t               exp_fr  = (total == (450u << 10)) ? 3u : 2u;
            const fs::path             p       = tmp_dir / ("mt_spl_mj_" + std::to_string(total) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(total, 81818u + total);
            write_bytes(p, payload);

            blz::cli::Options opts;
            opts.codec                  = BULATLZ_CODEC_ZSTD;
            opts.level                  = 8;
            opts.has_split              = true;
            opts.split_size             = 200ULL << 10;
            opts.overrides.has_job_size = true;
            opts.overrides.job_size     = 64ULL << 10;

            for (int known = 0; known < 2; ++known) {
                std::vector<uint8_t> ref_t2;
                for (uint32_t nt : {2u, 4u}) {
                    blz::cli::InputStream s;
                    if (known == 1) {
                        assert(s.open_file(p.string(), err));
                    } else {
                        std::FILE* const fp = open_binary_read(p);
                        assert(fp != nullptr && s.open_cfile_stream(fp, "unk-spl-mj", true));
                    }
                    VecWriterCtx                   wctx;
                    blz::cli::StreamCompressResult res;
                    assert(blz::cli::compress_stream_multi_thread(
                        s, opts, nt, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err));
                    assert(res.src_bytes == total && res.frames == exp_fr);
                    if (ref_t2.empty()) {
                        ref_t2 = wctx.out;
                    } else {
                        assert(wctx.out == ref_t2);
                    }
                }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                std::vector<unsigned long long> fcs;
                assert(count_zstd_frames(ref_t2, &fcs) == exp_fr);
                if (known == 1) {
                    assert(fcs[0] == (200ULL << 10) && fcs[1] == (200ULL << 10));
                    if (exp_fr == 3u) {
                        assert(fcs[2] == (50ULL << 10));
                    }
                } else {
                    assert(fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN && fcs[1] == ZSTD_CONTENTSIZE_UNKNOWN);
                    if (exp_fr == 3u) {
                        assert(fcs[2] == (50ULL << 10)); // tail <= job_size -> exact FCS
                    }
                }
                verify_each_zstd_frame_standalone(ref_t2, payload, exp_fr);
#endif
            }
        }

        // 2b. Trigger via split_size > max_single_shot_split_override without explicit --jobsize
        {
            const size_t               total   = (size_t{9} << 19); // 4.5 MiB
            const std::vector<uint8_t> payload = make_text_like(total, 82828u);
            const fs::path             p       = tmp_dir / "mt_spl_over64_sim.bin";
            write_bytes(p, payload);

            blz::cli::Options opts;
            opts.codec                = BULATLZ_CODEC_ZSTD;
            opts.level                = 8;
            opts.overrides.has_dict   = true;
            opts.overrides.dict_bytes = 64ULL << 10; // auto job_size = 2 MiB
            opts.has_split            = true;
            opts.split_size           = 4ULL << 20;  // 4 MiB > override (2 MiB) -> 2 overlapping jobs in frame 0 + 0.5 MiB tail

            blz::cli::InputStream s;
            assert(s.open_file(p.string(), err));
            VecWriterCtx                   wctx;
            blz::cli::StreamCompressResult res;
            assert(blz::cli::compress_stream_multi_thread(
                s, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err,
                2ULL << 20));
            assert(res.src_bytes == total && res.frames == 2u && res.mt_overlap_active);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_each_zstd_frame_standalone(wctx.out, payload, 2u);
#endif
        }

        // 2c. DEFLATE multi-job -B200k --jobsize=64k (400 & 450 KiB, known/unknown), split > override (4 MiB / 2 MiB),
        //     and multi-chunk size_hint <= job_size branch (split=200k, job=256k, override=100k)
        for (size_t total : {size_t{450u << 10}, size_t{400u << 10}}) {
            const size_t               exp_fr  = (total == (450u << 10)) ? 3u : 2u;
            const fs::path             p       = tmp_dir / ("mt_def_mj_" + std::to_string(total) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(total, 83838u + total);
            write_bytes(p, payload);

            blz::cli::Options dopts;
            dopts.codec                  = BULATLZ_CODEC_DEFLATE;
            dopts.level                  = 8;
            dopts.has_split              = true;
            dopts.split_size             = 200ULL << 10;
            dopts.overrides.has_job_size = true;
            dopts.overrides.job_size     = 64ULL << 10;

            for (int known = 0; known < 2; ++known) {
                std::vector<uint8_t> ref_t2;
                for (uint32_t nt : {2u, 4u}) {
                    blz::cli::InputStream s;
                    if (known == 1) {
                        assert(s.open_file(p.string(), err));
                    } else {
                        std::FILE* const fp = open_binary_read(p);
                        assert(fp != nullptr && s.open_cfile_stream(fp, "unk-def-mj", true));
                    }
                    VecWriterCtx                   wctx;
                    blz::cli::StreamCompressResult res;
                    assert(blz::cli::compress_stream_multi_thread(
                        s, dopts, nt, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err));
                    assert(res.src_bytes == total && res.frames == exp_fr);
                    if (ref_t2.empty()) {
                        ref_t2 = wctx.out;
                    } else {
                        assert(wctx.out == ref_t2);
                    }
                }
#ifdef BULATLZ_HAS_ZLIB
                verify_deflate_raw(ref_t2, payload);
#endif
            }

            // Exercise Branch 1/2 multi-chunk single-shot inside outer multi-job loop (size_hint <= job_size)
            blz::cli::Options b1opts;
            b1opts.codec                  = BULATLZ_CODEC_DEFLATE;
            b1opts.level                  = 8;
            b1opts.has_split              = true;
            b1opts.split_size             = 200ULL << 10;
            b1opts.overrides.has_job_size = true;
            b1opts.overrides.job_size     = 256ULL << 10;
            for (int known = 0; known < 2; ++known) {
                blz::cli::InputStream s;
                if (known == 1) {
                    assert(s.open_file(p.string(), err));
                } else {
                    std::FILE* const fp = open_binary_read(p);
                    assert(fp != nullptr && s.open_cfile_stream(fp, "unk-def-b1", true));
                }
                VecWriterCtx                   wctx;
                blz::cli::StreamCompressResult res;
                assert(blz::cli::compress_stream_multi_thread(
                    s, b1opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err,
                    100ULL << 10));
                assert(res.src_bytes == total && res.frames == exp_fr);
#ifdef BULATLZ_HAS_ZLIB
                verify_deflate_raw(wctx.out, payload);
#endif
            }
        }

        // 2d. DEFLATE split_size > max_single_shot_split_override + cross-chunk dictionary reset in MT
        {
            const size_t         total   = size_t{512} << 10;
            std::vector<uint8_t> payload = make_random(total, 84848u);
            // Copy 24 KiB across the 200 KiB -B boundary (offset 176 KiB -> 200 KiB, distance 24 KiB < 32 KiB)
            std::memcpy(payload.data() + (200u << 10), payload.data() + (176u << 10), size_t{24} << 10);
            const fs::path p = tmp_dir / "mt_def_reset.bin";
            write_bytes(p, payload);

            blz::cli::Options d_nospl;
            d_nospl.codec                  = BULATLZ_CODEC_DEFLATE;
            d_nospl.level                  = 8;
            d_nospl.overrides.has_job_size = true;
            d_nospl.overrides.job_size     = 64ULL << 10;

            blz::cli::Options d_spl = d_nospl;
            d_spl.has_split         = true;
            d_spl.split_size        = 200ULL << 10;

            blz::cli::InputStream s0;
            assert(s0.open_file(p.string(), err));
            VecWriterCtx                   w0;
            blz::cli::StreamCompressResult r0;
            assert(blz::cli::compress_stream_multi_thread(
                s0, d_nospl, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(w0), r0, err));

            blz::cli::InputStream s1;
            assert(s1.open_file(p.string(), err));
            VecWriterCtx                   w1;
            blz::cli::StreamCompressResult r1;
            assert(blz::cli::compress_stream_multi_thread(
                s1, d_spl, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(w1), r1, err));

            assert(r1.frames == 3u && r1.mt_overlap_active);
            assert(w0.out.size() + 20000u < w1.out.size());
#ifdef BULATLZ_HAS_ZLIB
            verify_deflate_raw(w0.out, payload);
            verify_deflate_raw(w1.out, payload);
#endif
        }
    }

    // 3. Injected write errors (frame header, mid-stream, checksum trailer) + truncation abort & pool reuse
    {
        const size_t               sz      = 400000u;
        const std::vector<uint8_t> payload = make_text_like(sz, 91919u);
        const fs::path             p       = tmp_dir / "mt_err_recover.bin";
        write_bytes(p, payload);

        blz::cli::MtStreamPool pool(4u, true);
        blz::cli::Options      opts;
        opts.codec                  = BULATLZ_CODEC_ZSTD;
        opts.level                  = 8;
        opts.overrides.has_job_size = true;
        opts.overrides.job_size     = 64ULL << 10; // 7 jobs + header + trailer = 9 writes

        // Reference valid output
        std::vector<uint8_t> ref_ok;
        {
            blz::cli::InputStream s;
            assert(s.open_file(p.string(), err));
            VecWriterCtx                   wctx;
            blz::cli::StreamCompressResult res;
            assert(blz::cli::compress_stream_multi_thread(
                s, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wctx), res, err));
            ref_ok = wctx.out;
            assert(wctx.calls == 9u);
        }

        // Fail on call 1 (header), call 3 (mid-stream), and call 9 (checksum trailer), reusing the same pool!
        for (size_t fail_call : {size_t{1u}, size_t{3u}, size_t{9u}}) {
            blz::cli::InputStream s_fail;
            assert(s_fail.open_file(p.string(), err));
            VecWriterCtx wfail;
            wfail.fail_on_call = fail_call;
            blz::cli::StreamCompressResult rfail;
            assert(!blz::cli::compress_stream_multi_thread(
                s_fail, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wfail), rfail, err));
            assert(err == "injected write failure");

            // Pool must drain cleanly and produce bit-exact output on immediate reuse
            blz::cli::InputStream s_ok;
            assert(s_ok.open_file(p.string(), err));
            VecWriterCtx                   wok;
            blz::cli::StreamCompressResult rok;
            assert(blz::cli::compress_stream_multi_thread(
                s_ok, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wok), rok, err));
            assert(wok.out == ref_ok);
        }

        // -B single-shot write failure + reuse
        {
            blz::cli::Options bopts;
            bopts.codec      = BULATLZ_CODEC_ZSTD;
            bopts.level      = 8;
            bopts.has_split  = true;
            bopts.split_size = 64ULL << 10;

            blz::cli::InputStream s_fail;
            assert(s_fail.open_file(p.string(), err));
            VecWriterCtx wfail;
            wfail.fail_on_call = 2u;
            blz::cli::StreamCompressResult rfail;
            assert(!blz::cli::compress_stream_multi_thread(
                s_fail, bopts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wfail), rfail, err));
            assert(err == "injected write failure");
        }

        // Truncation mid-read during MT streaming (job 0 fails before header emission when truncated to 10 KiB!)
        {
            const fs::path trunc_p = tmp_dir / "mt_trunc.bin";
            write_bytes(trunc_p, payload);

            blz::cli::InputStream s_tr;
            assert(s_tr.open_file(trunc_p.string(), err));
            assert(truncate_file_on_disk(trunc_p, 10000u));

            VecWriterCtx                   wtr;
            blz::cli::StreamCompressResult rtr;
            assert(!blz::cli::compress_stream_multi_thread(
                s_tr, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wtr), rtr, err));
            assert(err.find("changed size") != std::string::npos);
            // Lazy Frame_Header guarantee: error on job 0 must never write even a single byte!
            assert(wtr.calls == 0u && wtr.out.empty());

            // Truncation after job 0 succeeds (truncated to 150 KiB -> fails on job 2 while workers active)
            write_bytes(trunc_p, payload);
            blz::cli::InputStream s_tr2;
            assert(s_tr2.open_file(trunc_p.string(), err));
            assert(truncate_file_on_disk(trunc_p, 150000u));

            VecWriterCtx                   wtr2;
            blz::cli::StreamCompressResult rtr2;
            assert(!blz::cli::compress_stream_multi_thread(
                s_tr2, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wtr2), rtr2, err));
            assert(err.find("changed size") != std::string::npos);

            // Pool stays healthy and reusable after mid-stream read abort
            blz::cli::InputStream s_after;
            assert(s_after.open_file(p.string(), err));
            VecWriterCtx                   wafter;
            blz::cli::StreamCompressResult rafter;
            assert(blz::cli::compress_stream_multi_thread(
                s_after, opts, 4u, pool, st_comp, st_in, st_dst, make_vec_writer(wafter), rafter, err));
            assert(wafter.out == ref_ok);
        }
    }
}

void test_cli_mt_stream_e2e(const fs::path& blz_exe, const fs::path& tmp_dir) {
    // 1. ISA-independent default auto-MT in --show-default-cparams
    {
        const CmdResult cp_def = run_blz(blz_exe, tmp_dir, {"--show-default-cparams"});
        assert(cp_def.exit_code == 0);
        assert(cp_def.stdout_text().find("auto: physical cores") != std::string::npos);
        assert(cp_def.stdout_text().find("job_size") != std::string::npos);
        assert(cp_def.stdout_text().find("overlap") != std::string::npos);

        const CmdResult cp_log = run_blz(
            blz_exe, tmp_dir, {"--auto-threads=logical", "--show-default-cparams"});
        assert(cp_log.exit_code == 0);
        assert(cp_log.stdout_text().find("auto: logical cores") != std::string::npos);

        const CmdResult cp_t1 = run_blz(blz_exe, tmp_dir, {"-T1", "--show-default-cparams"});
        assert(cp_t1.exit_code == 0);
        assert(cp_t1.stdout_text().find("job_size") == std::string::npos);
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    const std::vector<uint8_t> data400 = make_text_like(400000u, 202662u);
    const fs::path             in400_p = tmp_dir / "e2e_mt_400k.bin";
    write_bytes(in400_p, data400);

    // 2. Default auto-MT (no warning, silent -c & stdin->stdout), determinism across -T2/-T4/-T0, -v info
    {
        const fs::path  out_def = tmp_dir / "e2e_def.zst";
        const fs::path  out_t2  = tmp_dir / "e2e_t2.zst";
        const fs::path  out_t4  = tmp_dir / "e2e_t4.zst";
        const fs::path  out_t0  = tmp_dir / "e2e_t0.zst";

        const CmdResult r_def = run_blz(
            blz_exe, tmp_dir, {"-8", "--jobsize=64k", "-o", out_def.string(), in400_p.string()});
        assert(r_def.exit_code == 0);
        assert(r_def.stderr_text.find("warning") == std::string::npos);
        assert(r_def.stderr_text.find("benchmark mode") == std::string::npos);

        const CmdResult r_t2 = run_blz(
            blz_exe, tmp_dir, {"-8", "-T2", "--jobsize=64k", "-o", out_t2.string(), in400_p.string()});
        const CmdResult r_t4 = run_blz(
            blz_exe, tmp_dir, {"-8", "-T4", "--jobsize=64k", "-v", "-o", out_t4.string(), in400_p.string()});
        const CmdResult r_t0 = run_blz(
            blz_exe, tmp_dir, {"-8", "-T0", "--jobsize=64k", "-o", out_t0.string(), in400_p.string()});
        assert(r_t2.exit_code == 0 && r_t4.exit_code == 0 && r_t0.exit_code == 0);
        assert(r_t4.stderr_text.find("4 threads") != std::string::npos);
        assert(r_t4.stderr_text.find("job=64 KiB") != std::string::npos);
        assert(r_t4.stderr_text.find("ov=") != std::string::npos);

        const std::vector<uint8_t> b_def = read_bytes(out_def);
        const std::vector<uint8_t> b_t2  = read_bytes(out_t2);
        const std::vector<uint8_t> b_t4  = read_bytes(out_t4);
        const std::vector<uint8_t> b_t0  = read_bytes(out_t0);
        assert(b_t2 == b_t4);
        if (blz::cli::detect_cpu_cores(blz::cli::AutoThreads::physical) > 1u) {
            assert(b_t0 == b_t4);
            assert(b_def == b_t4);
        }
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(b_t4, data400);
#endif

        // -c and stdin -> stdout stay completely silent on stderr in default auto-MT mode
        const CmdResult r_c = run_blz(
            blz_exe, tmp_dir, {"-8", "-c", "--jobsize=64k", in400_p.string()});
        assert(r_c.exit_code == 0 && r_c.stderr_text.empty());
        assert(r_c.stdout_bytes == b_def);

        const CmdResult r_pipe = run_blz(
            blz_exe, tmp_dir, {"-8", "--jobsize=64k"}, &in400_p);
        assert(r_pipe.exit_code == 0 && r_pipe.stderr_text.empty());
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_concatenated(r_pipe.stdout_bytes, data400);
#endif

        // DEFLATE MT determinism across -T2 and -T4
        const fs::path  def_t2 = tmp_dir / "e2e_def_t2.deflate";
        const fs::path  def_t4 = tmp_dir / "e2e_def_t4.deflate";
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-T2", "--jobsize=64k", "-o", def_t2.string(), in400_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-T4", "--jobsize=64k", "-o", def_t4.string(), in400_p.string()})
                   .exit_code == 0);
        const std::vector<uint8_t> bd2 = read_bytes(def_t2);
        const std::vector<uint8_t> bd4 = read_bytes(def_t4);
        assert(bd2 == bd4);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(bd4, data400);
#endif
    }

    // 3. Bit-exact -T4 -B64k == -T1 -B64k and exact size parity with -b -B64k
    {
        const fs::path out_b1 = tmp_dir / "e2e_b64_t1.zst";
        const fs::path out_b4 = tmp_dir / "e2e_b64_t4.zst";
        const fs::path out_bn = tmp_dir / "e2e_b64_t4_nc.zst";

        assert(run_blz(blz_exe, tmp_dir,
                       {"-8", "-T1", "-B64k", "-o", out_b1.string(), in400_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"-8", "-T4", "-B64k", "-o", out_b4.string(), in400_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"-8", "-T4", "--no-check", "-B64k", "-o", out_bn.string(), in400_p.string()})
                   .exit_code == 0);

        const std::vector<uint8_t> bb1 = read_bytes(out_b1);
        const std::vector<uint8_t> bb4 = read_bytes(out_b4);
        assert(bb4 == bb1);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_each_zstd_frame_standalone(bb4, data400, 7u);
#endif

        const CmdResult r_bench = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-B64k", in400_p.string()});
        assert(r_bench.exit_code == 0);
        assert(read_bytes(out_bn).size() == parse_bench_csize(r_bench.stdout_text()));

        // DEFLATE: bit-exact -T4 -B64k == -T1 -B64k and exact 0-byte parity with -b -T4 (single-shot & multi-job)
        const fs::path def_b1 = tmp_dir / "e2e_def_b64_t1.deflate";
        const fs::path def_b4 = tmp_dir / "e2e_def_b64_t4.deflate";
        const fs::path def_mj = tmp_dir / "e2e_def_b200_mj.deflate";
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-T1", "-B64k", "-o", def_b1.string(), in400_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-T4", "-B64k", "-o", def_b4.string(), in400_p.string()})
                   .exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"--deflate", "-8", "-T4", "-B200k", "--jobsize=64k", "-o", def_mj.string(), in400_p.string()})
                   .exit_code == 0);

        const std::vector<uint8_t> dbb1 = read_bytes(def_b1);
        const std::vector<uint8_t> dbb4 = read_bytes(def_b4);
        const std::vector<uint8_t> dbmj = read_bytes(def_mj);
        assert(dbb4 == dbb1);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(dbb4, data400);
        verify_deflate_raw(dbmj, data400);
#endif

        const CmdResult r_dbench = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-T4", "-B64k", in400_p.string()});
        assert(r_dbench.exit_code == 0);
        assert(dbb4.size() == parse_bench_csize(r_dbench.stdout_text()));

        const CmdResult r_dbench_mj = run_blz(
            blz_exe, tmp_dir,
            {"--deflate", "-b8", "-i0", "-T4", "-B200k", "--jobsize=64k", in400_p.string()});
        assert(r_dbench_mj.exit_code == 0);
        assert(dbmj.size() == parse_bench_csize(r_dbench_mj.stdout_text()));
    }

    // 4. --single-thread, BLZ_NBTHREADS, and --priority=rt
    {
        const fs::path  out_st = tmp_dir / "e2e_st.zst";
        const CmdResult r_st   = run_blz(
            blz_exe, tmp_dir, {"-8", "--single-thread", "-v", "-o", out_st.string(), in400_p.string()});
        assert(r_st.exit_code == 0 && r_st.stderr_text.find("1 thread") != std::string::npos);

        {
            ScopedEnvVar    env2("BLZ_NBTHREADS", "2");
            const fs::path  out_env = tmp_dir / "e2e_env2.zst";
            const CmdResult r_env   = run_blz(
                blz_exe, tmp_dir,
                {"-8", "--jobsize=64k", "-v", "-o", out_env.string(), in400_p.string()});
            assert(r_env.exit_code == 0 && r_env.stderr_text.find("2 threads") != std::string::npos);
        }
        {
            ScopedEnvVar    env_bad("BLZ_NBTHREADS", "notanumber");
            const fs::path  out_bad = tmp_dir / "e2e_envbad.zst";
            const CmdResult r_bad   = run_blz(
                blz_exe, tmp_dir, {"-8", "--jobsize=64k", "-o", out_bad.string(), in400_p.string()});
            assert(r_bad.exit_code == 0 && r_bad.stderr_text.find("BLZ_NBTHREADS") != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            verify_zstd_single_frame(read_bytes(out_bad), data400);
#endif
        }

        const fs::path  out_rt = tmp_dir / "e2e_rt.zst";
        const CmdResult r_rt   = run_blz(
            blz_exe, tmp_dir,
            {"-8", "-T4", "--jobsize=64k", "--priority=rt", "-o", out_rt.string(), in400_p.string()});
        assert(r_rt.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_rt), data400);
#endif
    }

    // 5. Multi-file MT pool reuse + --rm + metadata preservation
    {
        const fs::path             mf1 = tmp_dir / "mf_mt_1.bin";
        const fs::path             mf2 = tmp_dir / "mf_mt_2.bin";
        const std::vector<uint8_t> d1  = make_text_like(250000u, 4141u);
        const std::vector<uint8_t> d2  = make_text_like(300000u, 4242u);
        write_bytes(mf1, d1);
        write_bytes(mf2, d2);

#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        constexpr time_t kPast = static_cast<time_t>(1600000000);
        struct timespec  ts[2] = {{kPast, 0}, {kPast, 0}};
        assert(::utimensat(AT_FDCWD, mf1.c_str(), ts, 0) == 0);
        assert(::chmod(mf1.c_str(), 0640) == 0);
#endif

        const CmdResult r_mf = run_blz(
            blz_exe, tmp_dir,
            {"-8", "-T4", "--jobsize=64k", "--rm", mf1.string(), mf2.string()});
        assert(r_mf.exit_code == 0);
        assert(!fs::exists(mf1) && !fs::exists(mf2));
        const fs::path mf1_out = tmp_dir / "mf_mt_1.bin.zst";
        const fs::path mf2_out = tmp_dir / "mf_mt_2.bin.zst";
        assert(fs::exists(mf1_out) && fs::exists(mf2_out));
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
        struct stat st1{};
        assert(::stat(mf1_out.c_str(), &st1) == 0);
        assert(st1.st_mtime == kPast && (st1.st_mode & 0777) == 0640);
#endif
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(mf1_out), d1);
        verify_zstd_single_frame(read_bytes(mf2_out), d2);
#endif
    }

    // 6. POSIX FIFO multi-threaded streaming (> 2.5 MiB via mkfifo + fork)
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    {
        const size_t               fifo_sz      = (size_t{5} << 19) + 7777u; // > 2.5 MiB
        const std::vector<uint8_t> fifo_payload = make_text_like(fifo_sz, 98765u);
        const fs::path             fifo_p       = tmp_dir / "mt_stream.fifo";
        if (::mkfifo(fifo_p.c_str(), 0600) == 0) {
            const fs::path  out_z = tmp_dir / "fifo_mt.zst";
            const pid_t     pid_z = spawn_fifo_writer(fifo_p, fifo_payload);
            const CmdResult rz    = run_blz(
                blz_exe, tmp_dir,
                {"-8", "-T4", "--zstd=d=64k", "-o", out_z.string(), fifo_p.string()});
            int wstatus = 0;
            (void)::waitpid(pid_z, &wstatus, 0);
            assert(rz.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            const std::vector<uint8_t>      zbytes = read_bytes(out_z);
            std::vector<unsigned long long> fcs;
            assert(count_zstd_frames(zbytes, &fcs) == 1u && fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
            verify_zstd_concatenated(zbytes, fifo_payload);
#endif

            const fs::path  out_d = tmp_dir / "fifo_mt.deflate";
            const pid_t     pid_d = spawn_fifo_writer(fifo_p, fifo_payload);
            const CmdResult rd    = run_blz(
                blz_exe, tmp_dir,
                {"--deflate", "-8", "-T4", "-o", out_d.string(), fifo_p.string()});
            (void)::waitpid(pid_d, &wstatus, 0);
            assert(rd.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
            verify_deflate_raw(read_bytes(out_d), fifo_payload);
#endif
        }
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    assert(argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0');
    const fs::path blz_exe(argv[1]);
    ScopedEnvVar   clear_nbthreads("BLZ_NBTHREADS", nullptr);

    TempDirGuard    tmp("bulatlz-test-blz-mt-stream-");
    const fs::path& tmp_dir = tmp.dir;

    test_worker_priority_and_history_tail();
    test_cli_mt_stream_e2e(blz_exe, tmp_dir);

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        std::printf("test-blz-cli-mt-stream: ISA-independent checks passed (AVX2 skipped)\n");
        return 0;
    }

    test_mt_stream_overlapping_unit(tmp_dir);
    test_mt_stream_split_and_errors_unit(tmp_dir);

    std::printf("test-blz-cli-mt-stream: all tests passed!\n");
    return 0;
}
