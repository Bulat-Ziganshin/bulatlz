// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Unit and end-to-end tests for blz bounded-RAM streaming and -B/--split (Zstd frames & DEFLATE Z_FULL_FLUSH chunks).
// Test index:
//   - test_input_stream_and_chunk_sizing : InputStream boundaries, carry, truncation/growth detection, chunk sizing
//   - test_stream_single_thread_unit     : bit-exact multi-chunk Zstd/DEFLATE streaming, dict > chunk_cap, unknown-size, error reset
//   - test_stream_split_unit             : -B independent Zstd frames & DEFLATE Z_FULL_FLUSH chunks (B < / > chunk_cap, standalone & dict reset)
//   - test_cli_stream_e2e                : blz subprocess --show-default-cparams -B (Zstd/DEFLATE), multi-chunk file & stdin
//   - test_cli_split_and_fifo_e2e        : blz subprocess -B file/stdin/multi-file/parity with -b (Zstd/DEFLATE), and POSIX FIFO streaming

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "options.hpp"
#include "stream.hpp"
#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

struct VecWriterCtx {
    std::vector<uint8_t> out;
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

bool append_bytes_on_disk(const fs::path& p, const std::vector<uint8_t>& extra) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(
        p.c_str(), FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    DWORD      written = 0u;
    const BOOL ok      = WriteFile(h, extra.data(), static_cast<DWORD>(extra.size()), &written, nullptr);
    CloseHandle(h);
    return ok != 0 && written == extra.size();
#else
    const int fd = ::open(p.c_str(), O_WRONLY | O_APPEND);
    if (fd < 0) {
        return false;
    }
    const ssize_t n = ::write(fd, extra.data(), extra.size());
    (void)::close(fd);
    return n == static_cast<ssize_t>(extra.size());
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
    size_t               pos = 0u;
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

        // Fresh DStream init per frame proves zero cross-frame dictionary dependency.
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

std::vector<uint8_t> single_shot_compress(bulatlz::Compressor&        comp,
                                          const bulatlz::Params&      params,
                                          const std::vector<uint8_t>& data) {
    const size_t         bound = bulatlz::compress_bound(params, data.size());
    std::vector<uint8_t> dst(bound);
    size_t               out_sz = 0u;
    const bulatlz::Status st = comp.compress(
        params,
        data.empty() ? nullptr : data.data(),
        data.size(),
        dst.data(), dst.size(), out_sz);
    assert(st == BULATLZ_OK);
    dst.resize(out_sz);
    return dst;
}

std::vector<uint8_t> direct_chunked_compress(bulatlz::Compressor&        comp,
                                             const bulatlz::Params&      params,
                                             const std::vector<uint8_t>& data,
                                             size_t                      chunk_cap) {
    const size_t         eff_dict = (params.dict_size <= 1u) ? 0u : static_cast<size_t>(params.dict_size);
    std::vector<uint8_t> win(eff_dict + chunk_cap);
    std::vector<uint8_t> dst(bulatlz::compress_bound(params, chunk_cap));
    std::vector<uint8_t> out;

    assert(comp.compress_begin(params, data.size(), BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
    size_t offset = 0u;
    size_t prefix = 0u;
    for (;;) {
        const size_t n      = std::min(chunk_cap, data.size() - offset);
        const bool   is_end = (offset + n == data.size());
        if (n > 0u) {
            std::memcpy(win.data() + prefix, data.data() + offset, n);
        }
        size_t out_sz = 0u;
        assert(comp.compress_chunk(
                   n > 0u ? win.data() : nullptr, n > 0u ? prefix : 0u, n,
                   dst.data(), dst.size(), out_sz,
                   is_end ? BULATLZ_END_FINISH : BULATLZ_END_CONTINUE)
               == BULATLZ_OK);
        out.insert(out.end(), dst.begin(), dst.begin() + static_cast<ptrdiff_t>(out_sz));
        offset += n;
        if (is_end) {
            break;
        }
        const size_t total_in = prefix + n;
        const size_t keep     = std::min(total_in, eff_dict);
        if (keep > 0u && total_in > keep) {
            std::memmove(win.data(), win.data() + (total_in - keep), keep);
        }
        prefix = keep;
    }
    return out;
}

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

std::vector<uint8_t> drain_stream(blz::cli::InputStream& s, size_t chunk_sz, size_t& out_chunks) {
    std::vector<uint8_t> collected;
    std::vector<uint8_t> buf(chunk_sz);
    std::string          err;
    out_chunks = 0u;
    for (;;) {
        size_t got = 0u;
        bool   eof = false;
        assert(s.read_chunk(buf.data(), buf.size(), got, eof, err));
        collected.insert(collected.end(), buf.begin(), buf.begin() + static_cast<ptrdiff_t>(got));
        ++out_chunks;
        if (eof) {
            break;
        }
    }
    return collected;
}

void test_input_stream_and_chunk_sizing(const fs::path& tmp_dir) {
    std::string err;

    // 1. InputStream: directory / missing / empty path rejection
    {
        blz::cli::InputStream s;
        assert(!s.is_open() && !s.open_file("", err));
        assert(!s.open_file(tmp_dir.string(), err) && err.find("directory") != std::string::npos);
        assert(!s.open_file((tmp_dir / "does_not_exist.bin").string(), err));
        size_t  got = 0u;
        bool    eof = false;
        uint8_t b   = 0u;
        assert(!s.read_chunk(&b, 1u, got, eof, err));
    }

    // 3. InputStream: known-size & unknown-size reads across 0 B, 1 B, exact k*N, k*N+1, and 1-byte chunks
    for (size_t sz : std::vector<size_t>{0u, 1u, 1024u, 3072u, 3073u}) {
        const fs::path             p       = tmp_dir / ("in_" + std::to_string(sz) + ".bin");
        const std::vector<uint8_t> payload = make_random(sz, 1000u + sz);
        write_bytes(p, payload);
        const size_t exp_chunks = (sz == 0u) ? 1u : ((sz + 1023u) / 1024u);

        blz::cli::InputStream s;
        assert(s.open_file(p.string(), err));
        assert(s.is_open() && !s.is_stdin() && s.known_size() && s.expected_size() == sz && s.meta().valid);
        blz::cli::InputStream moved(std::move(s));
        assert(!s.is_open() && moved.is_open() && moved.expected_size() == sz);

        size_t chunks = 0u;
        assert(drain_stream(moved, 1024u, chunks) == payload);
        assert(moved.total_delivered() == sz && chunks == exp_chunks);
        uint8_t tmp_b = 0u;
        size_t  got2  = 99u;
        bool    eof2  = false;
        assert(moved.read_chunk(&tmp_b, 1u, got2, eof2, err) && got2 == 0u && eof2);

        std::FILE* const fp = open_binary_read(p);
        assert(fp != nullptr);
        blz::cli::InputStream us;
        assert(us.open_cfile_stream(fp, "sim-stdin", true) && us.is_open() && !us.known_size());
        assert(drain_stream(us, 1024u, chunks) == payload);
        assert(us.total_delivered() == sz && chunks == exp_chunks);
    }

    // 1-byte chunks on unknown-size stream to stress carry byte on every call
    {
        const fs::path             p       = tmp_dir / "tiny_5b.bin";
        const std::vector<uint8_t> payload = {10u, 20u, 30u, 40u, 50u};
        write_bytes(p, payload);
        std::FILE* const fp = open_binary_read(p);
        assert(fp != nullptr);
        blz::cli::InputStream s;
        assert(s.open_cfile_stream(fp, "sim-1b", true));
        size_t chunks = 0u;
        assert(drain_stream(s, 1u, chunks) == payload && chunks == payload.size());
    }

    // 4. Truncation and growth mid-read detected on regular files (> stdio buffer)
    for (int mode = 0; mode < 2; ++mode) {
        const fs::path p = tmp_dir / (mode == 0 ? "truncate_mid.bin" : "grow_mid.bin");
        write_bytes(p, make_random(mode == 0 ? 65536u : 32768u, 555u + static_cast<uint64_t>(mode)));
        blz::cli::InputStream s;
        assert(s.open_file(p.string(), err));
        std::vector<uint8_t> buf(4096u);
        size_t               got = 0u;
        bool                 eof = false;
        assert(s.read_chunk(buf.data(), buf.size(), got, eof, err) && got == 4096u && !eof);
        if (mode == 0) {
            assert(truncate_file_on_disk(p, 16384u));
        } else {
            assert(append_bytes_on_disk(p, std::vector<uint8_t>(16u, static_cast<uint8_t>('X'))));
        }
        bool failed = false;
        while (!eof) {
            if (!s.read_chunk(buf.data(), buf.size(), got, eof, err)) {
                failed = true;
                break;
            }
        }
        assert(failed && err.find("changed size") != std::string::npos);
    }

    // 5. resolve_stream_chunk_size across Zstd -8..-15, DEFLATE, non-pow2 dict, huge dict, and N=4 2 GiB cap
    {
        auto check_cap = [&](bulatlz::Codec codec, int lvl, const blz::cli::ParamOverrides& ov, size_t exp) {
            bulatlz::Params p{};
            size_t          cap = 0u;
            assert(blz::cli::resolve_params(codec, lvl, ov, 0u, false, p, err));
            assert(blz::cli::resolve_stream_chunk_size(p, cap, err));
            assert(cap == exp);
        };

        blz::cli::ParamOverrides empty_ov{};
        check_cap(BULATLZ_CODEC_ZSTD, 8, empty_ov, size_t{8} << 20);
        for (int lvl = 9; lvl <= 15; ++lvl) {
            check_cap(BULATLZ_CODEC_ZSTD, lvl, empty_ov, size_t{16} << 20);
        }
        for (int lvl = 8; lvl <= 15; ++lvl) {
            check_cap(BULATLZ_CODEC_DEFLATE, lvl, empty_ov, size_t{2} << 20);
        }

        blz::cli::ParamOverrides ov{};
        ov.has_dict   = true;
        ov.dict_bytes = 700000u; // 4 * 700k rounded down to 21 * 128 KiB
        check_cap(BULATLZ_CODEC_ZSTD, 15, ov, 21u * 131072u);
        ov.dict_bytes = 1u;
        check_cap(BULATLZ_CODEC_ZSTD, 15, ov, size_t{2} << 20);
        ov.dict_bytes = uint64_t{64} << 20;
        check_cap(BULATLZ_CODEC_ZSTD, 15, ov, size_t{64} << 20);
        ov.dict_bytes = uint64_t{2} << 30; // N=5 -> capped at 64 MiB
        check_cap(BULATLZ_CODEC_ZSTD, 15, ov, size_t{64} << 20);

        ov.has_min_match = true;
        ov.min_match_len = 4u;
        ov.dict_bytes    = (uint64_t{2} << 30) - (uint64_t{1} << 20);
        check_cap(BULATLZ_CODEC_ZSTD, 15, ov, size_t{1} << 20);
        {
            bulatlz::Params pn4{};
            size_t          cap4 = 0u;
            ov.dict_bytes        = uint64_t{2} << 30;
            assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, ov, 0u, false, pn4, err));
            assert(!blz::cli::resolve_stream_chunk_size(pn4, cap4, err));
        }
    }

#ifdef __linux__
    // 6. Linux /proc pseudo-files report S_ISREG with st_size == 0 while still yielding bytes
    if (fs::exists("/proc/cpuinfo")) {
        blz::cli::InputStream ps;
        if (ps.open_file("/proc/cpuinfo", err)) {
            assert(!ps.known_size() && !ps.meta().valid);
            size_t                     pchunks = 0u;
            const std::vector<uint8_t> pdata   = drain_stream(ps, 1024u, pchunks);
            assert(!pdata.empty() && ps.total_delivered() == pdata.size());
        }
        std::vector<uint8_t>   pbuf;
        size_t                 psz = 0u;
        blz::cli::FileMetadata pmeta;
        assert(blz::cli::read_file("/proc/cpuinfo", pbuf, psz, err, 0u, nullptr, &pmeta));
        assert(psz > 0u && pbuf.size() == psz && !pmeta.valid);
    }
#endif
}

void test_stream_single_thread_unit(const fs::path& tmp_dir) {
    bulatlz::Compressor comp;
    assert(comp.valid());
    blz::cli::RawBuffer in_buf;
    blz::cli::RawBuffer dst_buf;
    std::string         err;

    constexpr size_t kSmallChunk = size_t{128} << 10; // 128 KiB (== block_size)

    // 1. Fast single-shot (<= chunk_cap -> bit-exact with comp.compress()) and 5+ chunk streaming
    //    (k*N, k*N-1, k*N+1) across Zstd (checksum ON/OFF) & DEFLATE: bit-exact with direct
    //    libbulatlz multi-step and within the tiny chunk-boundary delta of single-shot.
    const std::vector<size_t> test_sizes = {
        kSmallChunk,
        5u * kSmallChunk,
        5u * kSmallChunk - 1u,
        5u * kSmallChunk + 1u
    };
    for (size_t sz : test_sizes) {
        const fs::path             p       = tmp_dir / ("st_multi_" + std::to_string(sz) + ".bin");
        const std::vector<uint8_t> payload = make_text_like(sz, 9001u + sz);
        write_bytes(p, payload);

        struct Case {
            bulatlz::Codec         codec;
            blz::cli::ChecksumMode csum;
        };
        const Case cases[3] = {
            {BULATLZ_CODEC_ZSTD, blz::cli::ChecksumMode::enabled},
            {BULATLZ_CODEC_ZSTD, blz::cli::ChecksumMode::disabled},
            {BULATLZ_CODEC_DEFLATE, blz::cli::ChecksumMode::auto_default},
        };

        for (const Case& c : cases) {
            blz::cli::Options opts;
            opts.codec              = c.codec;
            opts.level              = 8;
            opts.overrides.checksum = c.csum;
            if (c.codec == BULATLZ_CODEC_ZSTD) {
                opts.overrides.has_dict   = true;
                opts.overrides.dict_bytes = 256u << 10; // 256 KiB (> chunk_cap)
            }

            bulatlz::Params ref_params{};
            assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, sz, true, ref_params, err));
            const std::vector<uint8_t> ref_single = single_shot_compress(comp, ref_params, payload);

            blz::cli::InputStream s;
            assert(s.open_file(p.string(), err));
            VecWriterCtx                   wctx;
            blz::cli::StreamCompressResult res;
            assert(blz::cli::compress_stream_single_thread(
                s, opts, comp, in_buf, dst_buf, make_vec_writer(wctx), res, err, kSmallChunk));
            assert(res.src_bytes == sz);
            assert(res.out_bytes == wctx.out.size());
            assert(res.frames == 1u);

            if (sz <= kSmallChunk) {
                assert(wctx.out == ref_single);
            } else {
                const std::vector<uint8_t> ref_chunked = direct_chunked_compress(comp, ref_params, payload, kSmallChunk);
                assert(wctx.out == ref_chunked);
                assert(wctx.out.size() <= ref_single.size() + 256u);
                assert(wctx.out.size() + 256u >= ref_single.size());
            }

            if (c.codec == BULATLZ_CODEC_ZSTD) {
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                verify_zstd_single_frame(wctx.out, payload);
#endif
            } else {
#ifdef BULATLZ_HAS_ZLIB
                verify_deflate_raw(wctx.out, payload);
#endif
            }
        }
    }

    // 2. dict_size > chunk_cap (dict=512 KiB, chunk_cap=128 KiB, 1 MiB data):
    //    verifies both warmup before first memmove AND post-memmove cross-chunk matches!
    {
        const size_t         total   = size_t{1} << 20; // 1 MiB
        std::vector<uint8_t> payload = make_random(total, 77777u);
        // Copy a 16 KiB segment from offset 20 KiB to offset 320 KiB (warmup, 300 KiB distance)
        // and from offset 400 KiB to offset 800 KiB (post-memmove, 400 KiB distance, within 512 KiB dict).
        std::memcpy(payload.data() + (320u << 10), payload.data() + (20u << 10), 16u << 10);
        std::memcpy(payload.data() + (800u << 10), payload.data() + (400u << 10), 16u << 10);
        const fs::path p = tmp_dir / "st_dict_gt_chunk.bin";
        write_bytes(p, payload);

        blz::cli::Options opts;
        opts.codec                = BULATLZ_CODEC_ZSTD;
        opts.level                = 8;
        opts.overrides.has_dict   = true;
        opts.overrides.dict_bytes = 512u << 10;

        bulatlz::Params ref_params{};
        assert(blz::cli::resolve_params(opts.codec, opts.level, opts.overrides, total, true, ref_params, err));
        const std::vector<uint8_t> ref_single  = single_shot_compress(comp, ref_params, payload);
        const std::vector<uint8_t> ref_chunked = direct_chunked_compress(comp, ref_params, payload, kSmallChunk);

        blz::cli::InputStream s;
        assert(s.open_file(p.string(), err));
        VecWriterCtx                   wctx;
        blz::cli::StreamCompressResult res;
        assert(blz::cli::compress_stream_single_thread(
            s, opts, comp, in_buf, dst_buf, make_vec_writer(wctx), res, err, kSmallChunk));
        assert(wctx.out == ref_chunked);
        assert(wctx.out.size() <= ref_single.size() + 256u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(wctx.out, payload);
#endif

        // Confirm long-distance matches across warmup & post-memmove saved > 25 KiB vs 64 KiB dict
        blz::cli::Options opts_small_dict = opts;
        opts_small_dict.overrides.dict_bytes = 64u << 10;
        bulatlz::Params small_p{};
        assert(blz::cli::resolve_params(opts_small_dict.codec, 8, opts_small_dict.overrides, total, true, small_p, err));
        const std::vector<uint8_t> small_out = single_shot_compress(comp, small_p, payload);
        assert(wctx.out.size() + 25000u < small_out.size());
    }

    // 3. Unknown-size stream: short (<= chunk_cap -> exact FCS + downsizing) vs long (> chunk_cap -> UNKNOWN FCS)
    {
        const std::vector<uint8_t> short_data = make_text_like(50000u, 3333u);
        const fs::path             short_p    = tmp_dir / "unk_short.bin";
        write_bytes(short_p, short_data);

        blz::cli::Options opts;
        opts.codec = BULATLZ_CODEC_ZSTD;
        opts.level = 8;

        std::FILE* const fp_short = open_binary_read(short_p);
        assert(fp_short != nullptr);
        blz::cli::InputStream s_short;
        assert(s_short.open_cfile_stream(fp_short, "unk-short", true));
        VecWriterCtx                   w_short;
        blz::cli::StreamCompressResult r_short;
        assert(blz::cli::compress_stream_single_thread(
            s_short, opts, comp, in_buf, dst_buf, make_vec_writer(w_short), r_short, err, kSmallChunk));
        assert(r_short.src_bytes == short_data.size());
        assert(r_short.report_params.dict_size == short_data.size()); // auto-downsized!
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(w_short.out, short_data); // exact Frame_Content_Size == 50000
#endif

        const std::vector<uint8_t> long_data = make_text_like(300000u, 4444u);
        const fs::path             long_p    = tmp_dir / "unk_long.bin";
        write_bytes(long_p, long_data);

        std::FILE* const fp_long = open_binary_read(long_p);
        assert(fp_long != nullptr);
        blz::cli::InputStream s_long;
        assert(s_long.open_cfile_stream(fp_long, "unk-long", true));
        VecWriterCtx                   w_long;
        blz::cli::StreamCompressResult r_long;
        assert(blz::cli::compress_stream_single_thread(
            s_long, opts, comp, in_buf, dst_buf, make_vec_writer(w_long), r_long, err, kSmallChunk));
        assert(r_long.src_bytes == long_data.size());
        assert(r_long.frames == 1u);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        std::vector<unsigned long long> fcs;
        assert(count_zstd_frames(w_long.out, &fcs) == 1u);
        assert(fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
        verify_zstd_concatenated(w_long.out, long_data);
#endif

        // Long unknown-size DEFLATE stream
        blz::cli::Options opts_def;
        opts_def.codec = BULATLZ_CODEC_DEFLATE;
        opts_def.level = 8;
        std::FILE* const fp_def = open_binary_read(long_p);
        assert(fp_def != nullptr);
        blz::cli::InputStream s_def;
        assert(s_def.open_cfile_stream(fp_def, "unk-def", true));
        VecWriterCtx                   w_def;
        blz::cli::StreamCompressResult r_def;
        assert(blz::cli::compress_stream_single_thread(
            s_def, opts_def, comp, in_buf, dst_buf, make_vec_writer(w_def), r_def, err, kSmallChunk));
        assert(r_def.src_bytes == long_data.size());
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(w_def.out, long_data);
#endif
    }

    // 4. Mid-stream write error resets Compressor cleanly so subsequent call succeeds
    {
        const fs::path p = tmp_dir / "err_recover.bin";
        write_bytes(p, make_text_like(300000u, 8888u));
        blz::cli::Options opts;
        opts.codec = BULATLZ_CODEC_ZSTD;
        opts.level = 8;

        blz::cli::InputStream s1;
        assert(s1.open_file(p.string(), err));
        VecWriterCtx wfail;
        wfail.fail_on_call = 2u;
        blz::cli::StreamCompressResult res1;
        assert(!blz::cli::compress_stream_single_thread(
            s1, opts, comp, in_buf, dst_buf, make_vec_writer(wfail), res1, err, kSmallChunk));
        assert(err == "injected write failure");

        // Reuse the same Compressor immediately after mid-stream failure
        blz::cli::InputStream s2;
        assert(s2.open_file(p.string(), err));
        VecWriterCtx                   wok;
        blz::cli::StreamCompressResult res2;
        assert(blz::cli::compress_stream_single_thread(
            s2, opts, comp, in_buf, dst_buf, make_vec_writer(wok), res2, err, kSmallChunk));
        assert(res2.src_bytes == 300000u);
    }
}

void test_stream_split_unit(const fs::path& tmp_dir) {
    bulatlz::Compressor comp;
    assert(comp.valid());
    blz::cli::RawBuffer in_buf;
    blz::cli::RawBuffer dst_buf;
    std::string         err;

    constexpr size_t kChunk = size_t{128} << 10; // 128 KiB

    // 1. B < chunk_cap (B = 64 KiB) and B > chunk_cap (B = 300 KiB -> multi-subchunk per frame)
    struct SplitSuite {
        uint64_t split_bytes;
        bool     multi_subchunk;
        size_t   totals[3];
        size_t   frames[3];
    };
    const SplitSuite suites[2] = {
        {64ULL << 10, false, {0u, 3u * (64u << 10), 3u * (64u << 10) + 1u}, {1u, 3u, 4u}},
        {300ULL << 10, true, {2u * (300u << 10), 2u * (300u << 10) + (100u << 10), 2u * (300u << 10) + 1u}, {2u, 3u, 3u}},
    };

    for (size_t si = 0u; si < 2u; ++si) {
        const SplitSuite& su = suites[si];
        blz::cli::Options opts;
        opts.codec      = BULATLZ_CODEC_ZSTD;
        opts.level      = 8;
        opts.has_split  = true;
        opts.split_size = su.split_bytes;

        for (size_t ci = 0u; ci < 3u; ++ci) {
            const size_t               total   = su.totals[ci];
            const size_t               frames  = su.frames[ci];
            const fs::path             p       = tmp_dir / ("split_" + std::to_string(si) + "_" + std::to_string(total) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(total, 12345u + si * 100000u + total);
            write_bytes(p, payload);

            for (int known = 0; known < 2; ++known) {
                blz::cli::InputStream s;
                if (known == 1) {
                    assert(s.open_file(p.string(), err));
                } else {
                    std::FILE* const fp = open_binary_read(p);
                    assert(fp != nullptr && s.open_cfile_stream(fp, "unk-split", true));
                }

                VecWriterCtx                   wctx;
                blz::cli::StreamCompressResult res;
                assert(blz::cli::compress_stream_single_thread(
                    s, opts, comp, in_buf, dst_buf, make_vec_writer(wctx), res, err, kChunk));
                assert(res.src_bytes == total && res.out_bytes == wctx.out.size() && res.frames == frames);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
                std::vector<unsigned long long> fcs;
                assert(count_zstd_frames(wctx.out, &fcs) == frames);
                if (!su.multi_subchunk) {
                    uint64_t sum_fcs = 0u;
                    for (unsigned long long v : fcs) {
                        assert(v != ZSTD_CONTENTSIZE_UNKNOWN);
                        sum_fcs += static_cast<uint64_t>(v);
                    }
                    assert(sum_fcs == total);
                } else if (known == 1) {
                    assert(fcs[0] == su.split_bytes && fcs[1] == su.split_bytes);
                    if (frames == 3u) {
                        assert(fcs[2] == total - 2u * su.split_bytes);
                    }
                } else {
                    assert(fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN && fcs[1] == ZSTD_CONTENTSIZE_UNKNOWN);
                    if (frames == 3u) {
                        assert(fcs[2] == total - 2u * su.split_bytes); // tail <= chunk_cap -> exact FCS
                    }
                }
                verify_each_zstd_frame_standalone(wctx.out, payload, frames);
#endif
            }
        }
    }

    // 2. DEFLATE -B (Z_FULL_FLUSH): B < chunk_cap (64 KiB & min 32 B) and B > chunk_cap (300 KiB),
    //    verifying full RFC 1951 decode AND standalone empty-dictionary decode of every chunk
    struct DeflateGroupCtx {
        const blz::cli::InputStream*      stream     = nullptr;
        uint64_t                          split_size = 0u;
        std::vector<uint8_t>              out;
        std::vector<std::vector<uint8_t>> chunks;
    };
    auto deflate_group_cb = [](void* raw, const uint8_t* data, size_t size, std::string&) -> bool {
        DeflateGroupCtx* const ctx = static_cast<DeflateGroupCtx*>(raw);
        ctx->out.insert(ctx->out.end(), data, data + size);
        const uint64_t deliv = ctx->stream->total_delivered();
        const size_t   cidx  = (deliv > 0u) ? static_cast<size_t>((deliv - 1u) / ctx->split_size) : 0u;
        if (ctx->chunks.size() <= cidx) {
            ctx->chunks.resize(cidx + 1u);
        }
        ctx->chunks[cidx].insert(ctx->chunks[cidx].end(), data, data + size);
        return true;
    };

    const SplitSuite def_suites[3] = {
        {64ULL << 10, false, {0u, 3u * (64u << 10), 3u * (64u << 10) + 1u}, {1u, 3u, 4u}},
        {32ULL, false, {32u, 100u, 128u}, {1u, 4u, 4u}},
        {300ULL << 10, true, {2u * (300u << 10), 2u * (300u << 10) + (100u << 10), 2u * (300u << 10) + 1u}, {2u, 3u, 3u}},
    };

    for (size_t si = 0u; si < 3u; ++si) {
        const SplitSuite& su = def_suites[si];
        blz::cli::Options opts;
        opts.codec      = BULATLZ_CODEC_DEFLATE;
        opts.level      = 8;
        opts.has_split  = true;
        opts.split_size = su.split_bytes;

        for (size_t ci = 0u; ci < 3u; ++ci) {
            const size_t               total   = su.totals[ci];
            const size_t               frames  = su.frames[ci];
            const fs::path             p       = tmp_dir / ("def_split_" + std::to_string(si) + "_" + std::to_string(total) + ".bin");
            const std::vector<uint8_t> payload = make_text_like(total, 54321u + si * 100000u + total);
            write_bytes(p, payload);

            for (int known = 0; known < 2; ++known) {
                blz::cli::InputStream s;
                if (known == 1) {
                    assert(s.open_file(p.string(), err));
                } else {
                    std::FILE* const fp = open_binary_read(p);
                    assert(fp != nullptr && s.open_cfile_stream(fp, "unk-def-split", true));
                }

                DeflateGroupCtx gctx;
                gctx.stream     = &s;
                gctx.split_size = su.split_bytes;
                blz::cli::OutputWriter gw;
                gw.write_fn = deflate_group_cb;
                gw.ctx      = &gctx;

                blz::cli::StreamCompressResult res;
                assert(blz::cli::compress_stream_single_thread(
                    s, opts, comp, in_buf, dst_buf, gw, res, err, kChunk));
                assert(res.src_bytes == total && res.out_bytes == gctx.out.size() && res.frames == frames);
                assert(gctx.chunks.size() == frames);
#ifdef BULATLZ_HAS_ZLIB
                verify_deflate_raw(gctx.out, payload);
                size_t pos = 0u;
                for (size_t fi = 0u; fi < frames; ++fi) {
                    const size_t flen = (total > pos)
                                            ? static_cast<size_t>(std::min<uint64_t>(su.split_bytes, total - pos))
                                            : 0u;
                    verify_deflate_raw_chunk_standalone(
                        gctx.chunks[fi].data(), gctx.chunks[fi].size(),
                        (flen > 0u) ? (payload.data() + pos) : nullptr, flen,
                        (fi + 1u == frames));
                    pos += flen;
                }
                assert(pos == total);
#endif
            }
        }
    }

    // 3. DEFLATE -B cross-boundary dictionary-reset proof: 24 KiB random copy straddling 64 KiB boundary (dist = 24 KiB < 32 KiB)
    {
        const size_t         sz      = size_t{256} << 10;
        std::vector<uint8_t> payload = make_random(sz, 987654u);
        std::memcpy(payload.data() + (64u << 10), payload.data() + (40u << 10), size_t{24} << 10);
        const fs::path p = tmp_dir / "def_split_dict_reset.bin";
        write_bytes(p, payload);

        blz::cli::Options opts_nosplit;
        opts_nosplit.codec = BULATLZ_CODEC_DEFLATE;
        opts_nosplit.level = 8;

        blz::cli::Options opts_split = opts_nosplit;
        opts_split.has_split         = true;
        opts_split.split_size        = 64ULL << 10;

        blz::cli::InputStream s0;
        assert(s0.open_file(p.string(), err));
        VecWriterCtx                   w0;
        blz::cli::StreamCompressResult r0;
        assert(blz::cli::compress_stream_single_thread(
            s0, opts_nosplit, comp, in_buf, dst_buf, make_vec_writer(w0), r0, err));

        blz::cli::InputStream s1;
        assert(s1.open_file(p.string(), err));
        VecWriterCtx                   w1;
        blz::cli::StreamCompressResult r1;
        assert(blz::cli::compress_stream_single_thread(
            s1, opts_split, comp, in_buf, dst_buf, make_vec_writer(w1), r1, err));

        // Without -B the 24 KiB copy compresses (~22 KiB smaller); with -B64k history resets at 64 KiB.
        assert(w0.out.size() + 20000u < w1.out.size());
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(w0.out, payload);
        verify_deflate_raw(w1.out, payload);
#endif
    }
}

void test_cli_stream_e2e(const fs::path& blz_exe, const fs::path& tmp_dir) {
    // 1. ISA-independent help and --show-default-cparams -B (both Zstd and DEFLATE)
    {
        const CmdResult h = run_blz(blz_exe, tmp_dir, {"-h"});
        assert(h.exit_code == 0 && h.stdout_text().find("--split=") != std::string::npos);

        const CmdResult H = run_blz(blz_exe, tmp_dir, {"-H"});
        assert(H.exit_code == 0 && H.stdout_text().find("--split=") != std::string::npos
               && H.stdout_text().find("independent chunks") != std::string::npos);

        const fs::path tiny_p = tmp_dir / "cp_tiny_10k.bin";
        const fs::path big_p  = tmp_dir / "cp_big_200k.bin";
        write_bytes(tiny_p, std::vector<uint8_t>(10000u, static_cast<uint8_t>('A')));
        write_bytes(big_p, std::vector<uint8_t>(200000u, static_cast<uint8_t>('B')));

        const CmdResult cp_nofile = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "-B64k"});
        assert(cp_nofile.exit_code == 0);
        assert(cp_nofile.stdout_text().find("split_size     : 65,536 bytes (64 KiB, independent frames)") != std::string::npos);
        assert(cp_nofile.stdout_text().find("dict_size      : 65,536 bytes (64 KiB, wlog=16)") != std::string::npos);

        const CmdResult cp_tiny = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "-B64k", tiny_p.string()});
        assert(cp_tiny.exit_code == 0);
        assert(cp_tiny.stdout_text().find("dict_size      : 10,000 bytes (10,000 B, wlog=14)") != std::string::npos);
        assert(cp_tiny.stdout_text().find("split_size     : 65,536 bytes (64 KiB, independent frames)") != std::string::npos);

        const CmdResult cp_big = run_blz(blz_exe, tmp_dir, {"--show-default-cparams", "-B64k", big_p.string()});
        assert(cp_big.exit_code == 0);
        assert(cp_big.stdout_text().find("dict_size      : 65,536 bytes (64 KiB, wlog=16)") != std::string::npos);

        const CmdResult cp_def_spl = run_blz(
            blz_exe, tmp_dir, {"--deflate", "--show-default-cparams", "-B16k", big_p.string()});
        assert(cp_def_spl.exit_code == 0);
        assert(cp_def_spl.stdout_text().find("split_size     : 16,384 bytes (16 KiB, independent chunks)") != std::string::npos);
        assert(cp_def_spl.stdout_text().find("dict_size      : 16,384 bytes (16 KiB, wlog=14)") != std::string::npos);
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    // 2. Real multi-chunk streaming on files and stdin:
    //    - --deflate -8 (2.5 MiB -> spans 2 chunks of 2 MiB)
    //    - Zstd -8 --zstd=d=64k (2.5 MiB -> spans 2 chunks of 2 MiB)
    {
        const size_t               sz_25m  = (size_t{5} << 19); // 2.5 MiB
        const std::vector<uint8_t> data25  = make_text_like(sz_25m, 202625u);
        const fs::path             in25_p  = tmp_dir / "stream_25m.bin";
        write_bytes(in25_p, data25);

        const fs::path  def_file_out = tmp_dir / "stream_25m_file.deflate";
        const CmdResult r_def_f      = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-T1", "-o", def_file_out.string(), in25_p.string()});
        assert(r_def_f.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(def_file_out), data25);
#endif

        const fs::path  def_stdin_out = tmp_dir / "stream_25m_stdin.deflate";
        const CmdResult r_def_s       = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-T1", "-o", def_stdin_out.string()}, &in25_p);
        assert(r_def_s.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(def_stdin_out), data25);
#endif

        const fs::path  z_file_out = tmp_dir / "stream_25m_file.zst";
        const CmdResult r_z_f      = run_blz(
            blz_exe, tmp_dir, {"-8", "-T1", "--zstd=d=64k", "-o", z_file_out.string(), in25_p.string()});
        assert(r_z_f.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(z_file_out), data25);
#endif

        const fs::path  z_stdin_out = tmp_dir / "stream_25m_stdin.zst";
        const CmdResult r_z_s       = run_blz(
            blz_exe, tmp_dir, {"-8", "-T1", "--zstd=d=64k", "-o", z_stdin_out.string()}, &in25_p);
        assert(r_z_s.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        const std::vector<uint8_t> z_stdin_bytes = read_bytes(z_stdin_out);
        std::vector<unsigned long long> fcs;
        assert(count_zstd_frames(z_stdin_bytes, &fcs) == 1u);
        assert(fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
        verify_zstd_concatenated(z_stdin_bytes, data25);
#endif
    }

    // 3. Zstd -8 on 9 MiB (spans 2 default 8 MiB chunks) for both explicit -T1 and default auto-MT
    {
        const size_t               sz_9m  = size_t{9} << 20;
        const std::vector<uint8_t> data9m = make_text_like(sz_9m, 202609u);
        const fs::path             in9m_p = tmp_dir / "stream_9m.bin";
        write_bytes(in9m_p, data9m);

        const fs::path  out9m_f1 = tmp_dir / "stream_9m_file_t1.zst";
        const CmdResult r9_f1    = run_blz(
            blz_exe, tmp_dir, {"-8", "-T1", "-o", out9m_f1.string(), in9m_p.string()});
        assert(r9_f1.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out9m_f1), data9m);
#endif

        const fs::path  out9m_f = tmp_dir / "stream_9m_file.zst";
        const CmdResult r9_f    = run_blz(
            blz_exe, tmp_dir, {"-8", "-o", out9m_f.string(), in9m_p.string()});
        assert(r9_f.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out9m_f), data9m);
#endif

        const fs::path  out9m_s = tmp_dir / "stream_9m_stdin.zst";
        const CmdResult r9_s    = run_blz(
            blz_exe, tmp_dir, {"-8", "-T1", "-o", out9m_s.string()}, &in9m_p);
        assert(r9_s.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        const std::vector<uint8_t> z9s = read_bytes(out9m_s);
        std::vector<unsigned long long> fcs;
        assert(count_zstd_frames(z9s, &fcs) == 1u);
        assert(fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
        verify_zstd_concatenated(z9s, data9m);
#endif
    }
}

void test_cli_split_and_fifo_e2e(const fs::path& blz_exe, const fs::path& tmp_dir) {
    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    // 1. -B64k on 200 KB file, stdin, 0-byte, exact multiple (192 KiB), multi-file -o, and -b parity
    {
        const std::vector<uint8_t> data200 = make_text_like(200000u, 7070u);
        const fs::path             in200_p = tmp_dir / "split_200k.bin";
        write_bytes(in200_p, data200);

        const fs::path  out_f = tmp_dir / "split_200k.zst";
        const CmdResult r_f   = run_blz(
            blz_exe, tmp_dir, {"-8", "-v", "-B64k", "-o", out_f.string(), in200_p.string()});
        assert(r_f.exit_code == 0);
        assert(r_f.stderr_text.find("split=64 KiB") != std::string::npos);
        assert(r_f.stderr_text.find("4 frames, ") != std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_each_zstd_frame_standalone(read_bytes(out_f), data200, 4u);
#endif

        // stdin -B64k
        const CmdResult r_s = run_blz(blz_exe, tmp_dir, {"-8", "-B64k"}, &in200_p);
        assert(r_s.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_each_zstd_frame_standalone(r_s.stdout_bytes, data200, 4u);
#endif

        // Exact byte-count parity between `blz -8 --no-check -B64k` and `blz -b8 -i0 -B64k`
        const fs::path  out_nc  = tmp_dir / "split_200k_nocheck.zst";
        const CmdResult r_nc    = run_blz(
            blz_exe, tmp_dir, {"-8", "--no-check", "-B64k", "-o", out_nc.string(), in200_p.string()});
        assert(r_nc.exit_code == 0);
        const CmdResult r_bench = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-B64k", in200_p.string()});
        assert(r_bench.exit_code == 0);
        const uint64_t file_sz  = static_cast<uint64_t>(read_bytes(out_nc).size());
        const uint64_t bench_sz = parse_bench_csize(r_bench.stdout_text());
        assert(file_sz == bench_sz);

        // 0-byte file with -B64k -> 1 empty frame
        const fs::path  empty_p   = tmp_dir / "split_empty.bin";
        const fs::path  empty_out = tmp_dir / "split_empty.zst";
        write_bytes(empty_p, {});
        const CmdResult r_emp = run_blz(
            blz_exe, tmp_dir, {"-8", "-B64k", "-o", empty_out.string(), empty_p.string()});
        assert(r_emp.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_each_zstd_frame_standalone(read_bytes(empty_out), {}, 1u);
#endif

        // Exact multiple (3 * 64 KiB) with --split=64k -> 3 frames
        const std::vector<uint8_t> exact_data = make_text_like(3u * (64u << 10), 8080u);
        const fs::path             exact_p    = tmp_dir / "split_exact.bin";
        const fs::path             exact_out  = tmp_dir / "split_exact.zst";
        write_bytes(exact_p, exact_data);
        const CmdResult r_ex = run_blz(
            blz_exe, tmp_dir, {"-8", "--split=64k", "-o", exact_out.string(), exact_p.string()});
        assert(r_ex.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_each_zstd_frame_standalone(read_bytes(exact_out), exact_data, 3u);
#endif

        // Multi-file -o with -B64k: 100 KiB (2 frames) + 150 KiB (3 frames) = 5 frames
        const std::vector<uint8_t> f1_data = make_text_like(100u << 10, 1111u);
        const std::vector<uint8_t> f2_data = make_text_like(150u << 10, 2222u);
        const fs::path             f1_p    = tmp_dir / "split_m1.bin";
        const fs::path             f2_p    = tmp_dir / "split_m2.bin";
        const fs::path             m_out   = tmp_dir / "split_multi.zst";
        write_bytes(f1_p, f1_data);
        write_bytes(f2_p, f2_data);
        const CmdResult r_mf = run_blz(
            blz_exe, tmp_dir, {"-8", "-B64k", "-o", m_out.string(), f1_p.string(), f2_p.string()});
        assert(r_mf.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        std::vector<uint8_t> both = f1_data;
        both.insert(both.end(), f2_data.begin(), f2_data.end());
        verify_each_zstd_frame_standalone(read_bytes(m_out), both, 5u);
#endif

        // --deflate -B0 stays accepted as disabled
        const fs::path  def_b0_out = tmp_dir / "def_b0.deflate";
        const CmdResult r_def_b0   = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-B0", "-o", def_b0_out.string(), in200_p.string()});
        assert(r_def_b0.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(def_b0_out), data200);
#endif

        // --deflate -B64k on 200 KB file (-v), stdin, 0-byte, exact multiple, multi-file -o, and 0-byte -b parity
        const fs::path  def_spl_out = tmp_dir / "split_200k.deflate";
        const CmdResult r_def_spl   = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-v", "-B64k", "-o", def_spl_out.string(), in200_p.string()});
        assert(r_def_spl.exit_code == 0);
        assert(r_def_spl.stderr_text.find("split=64 KiB") != std::string::npos);
        assert(r_def_spl.stderr_text.find("4 chunks, ") != std::string::npos);
        const std::vector<uint8_t> def_spl_bytes = read_bytes(def_spl_out);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(def_spl_bytes, data200);
#endif

        const CmdResult r_def_bench = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-B64k", in200_p.string()});
        assert(r_def_bench.exit_code == 0);
        assert(static_cast<uint64_t>(def_spl_bytes.size()) == parse_bench_csize(r_def_bench.stdout_text()));

        const CmdResult r_def_s = run_blz(blz_exe, tmp_dir, {"--deflate", "-8", "-B64k"}, &in200_p);
        assert(r_def_s.exit_code == 0 && r_def_s.stdout_bytes == def_spl_bytes);

        const fs::path  def_emp_out = tmp_dir / "split_empty.deflate";
        const CmdResult r_def_emp   = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-B64k", "-o", def_emp_out.string(), empty_p.string()});
        assert(r_def_emp.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(def_emp_out), {});
#endif

        const fs::path  def_ex_out = tmp_dir / "split_exact.deflate";
        const CmdResult r_def_ex   = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "--split=64k", "-o", def_ex_out.string(), exact_p.string()});
        assert(r_def_ex.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        verify_deflate_raw(read_bytes(def_ex_out), exact_data);
#endif

        const fs::path  def_mf_out = tmp_dir / "split_multi.deflate";
        const CmdResult r_def_mf   = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-8", "-B64k", "-o", def_mf_out.string(), f1_p.string(), f2_p.string()});
        assert(r_def_mf.exit_code == 0);
#ifdef BULATLZ_HAS_ZLIB
        std::vector<uint8_t> def_both = f1_data;
        def_both.insert(def_both.end(), f2_data.begin(), f2_data.end());
        verify_deflate_raw(read_bytes(def_mf_out), def_both);
#endif
    }

    // 2. POSIX FIFO multi-chunk streaming (> 2.5 MiB via mkfifo + fork)
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    {
        const size_t               fifo_sz      = (size_t{5} << 19) + 12345u; // > 2.5 MiB
        const std::vector<uint8_t> fifo_payload = make_text_like(fifo_sz, 99991u);
        const fs::path             fifo_p       = tmp_dir / "stream_multi.fifo";
        if (::mkfifo(fifo_p.c_str(), 0600) == 0) {
            // Zstd multi-chunk FIFO (-T1 ST streaming)
            const fs::path  out_z = tmp_dir / "fifo_multi.zst";
            const pid_t     pid_z = spawn_fifo_writer(fifo_p, fifo_payload);
            const CmdResult rz    = run_blz(
                blz_exe, tmp_dir, {"-8", "-T1", "--zstd=d=64k", "-o", out_z.string(), fifo_p.string()});
            int wstatus = 0;
            (void)::waitpid(pid_z, &wstatus, 0);
            assert(rz.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
            const std::vector<uint8_t>      zbytes = read_bytes(out_z);
            std::vector<unsigned long long> fcs;
            assert(count_zstd_frames(zbytes, &fcs) == 1u && fcs[0] == ZSTD_CONTENTSIZE_UNKNOWN);
            verify_zstd_concatenated(zbytes, fifo_payload);
#endif

            // DEFLATE multi-chunk FIFO (-T1 ST streaming)
            const fs::path  out_d = tmp_dir / "fifo_multi.deflate";
            const pid_t     pid_d = spawn_fifo_writer(fifo_p, fifo_payload);
            const CmdResult rd    = run_blz(
                blz_exe, tmp_dir, {"--deflate", "-8", "-T1", "-o", out_d.string(), fifo_p.string()});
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

    TempDirGuard    tmp("bulatlz-test-blz-stream-");
    const fs::path& tmp_dir = tmp.dir;

    test_input_stream_and_chunk_sizing(tmp_dir);
    test_cli_stream_e2e(blz_exe, tmp_dir);

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        std::printf("test-blz-cli-stream: ISA-independent checks passed (AVX2 skipped)\n");
        return 0;
    }

    test_stream_single_thread_unit(tmp_dir);
    test_stream_split_unit(tmp_dir);
    test_cli_split_and_fifo_e2e(blz_exe, tmp_dir);

    std::printf("test-blz-cli-stream: all tests passed!\n");
    return 0;
}
