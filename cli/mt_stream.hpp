// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "mt.hpp"
#include "mt_stream_pool.hpp"
#include "options.hpp"
#include "signals.hpp"
#include "stream.hpp"

namespace blz {
namespace cli {

namespace mt_stream_detail {

inline bool run_single_shot_main(const InputStream&     stream,
                                 const bulatlz::Params& params,
                                 bulatlz::Compressor&   comp,
                                 RawBuffer&             in_buf,
                                 RawBuffer&             dst_buf,
                                 size_t                 got,
                                 OutputWriter           writer,
                                 StreamCompressResult&  out_res,
                                 std::string&           err,
                                 bool                   flush_only = false) {
    const size_t bound = bulatlz::compress_bound(params, got);
    if (bound == 0u) {
        err = "failed to compute output buffer bound";
        return false;
    }
    if (dst_buf.size() < bound) {
        dst_buf.resize_discard(bound);
    }

    const void* const src_ptr = (got > 0u) ? static_cast<const void*>(in_buf.data()) : nullptr;
    size_t            out_sz  = 0u;
    bulatlz::Stats    cstats{};
    bulatlz::Status   st      = BULATLZ_OK;
    if (!flush_only) {
        st = comp.compress(params, src_ptr, got,
                           dst_buf.data(), dst_buf.size(), out_sz, &cstats);
    } else {
        st = comp.compress_begin(params, static_cast<uint64_t>(got), BULATLZ_STREAM_DEFAULT);
        if (st == BULATLZ_OK) {
            st = comp.compress_chunk(src_ptr, 0u, got,
                                     dst_buf.data(), dst_buf.size(), out_sz,
                                     BULATLZ_END_FLUSH, &cstats);
        }
    }
    if (st != BULATLZ_OK) {
        err = stream_detail::format_stream_api_error(stream.label(), st, comp);
        return false;
    }
    if (flush_only) {
        comp.reset();
    }
    if (out_sz > 0u && !writer.write(dst_buf.data(), out_sz, err)) {
        return false;
    }

    out_res.src_bytes += static_cast<uint64_t>(got);
    out_res.out_bytes += static_cast<uint64_t>(out_sz);
    accumulate_stats(out_res.stats, cstats);
    return true;
}

/*
 * Compress one single RFC 8878 Zstd frame (or raw DEFLATE stream) using bounded-RAM
 * overlapping MT jobs across `pool`.
 *   - `frame_limit == 0`: compress until `stream` reaches EOF.
 *   - `frame_limit > 0`: compress at most `frame_limit` bytes (one -B independent frame).
 *   - If `pre_read_buf != nullptr`, job 0 consumes `pre_read_size` bytes from `*pre_read_buf`
 *     via zero-copy buffer swap instead of re-reading from `stream`.
 */
inline bool run_mt_overlapping_frame(InputStream&           stream,
                                     const bulatlz::Params& params,
                                     const MtJobConfig&     mt_cfg,
                                     uint32_t               num_threads,
                                     MtStreamPool&          pool,
                                     OutputWriter           writer,
                                     uint64_t               pledged_src_size,
                                     uint64_t               frame_limit,
                                     RawBuffer*             pre_read_buf,
                                     size_t                 pre_read_size,
                                     bool                   pre_read_eof,
                                     bool                   final_in_output,
                                     StreamCompressResult&  out_res,
                                     bool&                  out_stream_eof,
                                     std::string&           err) {
    out_stream_eof = false;

    const uint64_t size_t_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (mt_cfg.job_size == 0u || mt_cfg.job_size > size_t_max || mt_cfg.overlap > size_t_max
        || mt_cfg.overlap > size_t_max - mt_cfg.job_size) {
        err = "MT job size plus overlap exceeds addressable memory";
        return false;
    }

    const size_t job_size  = static_cast<size_t>(mt_cfg.job_size);
    const size_t overlap   = static_cast<size_t>(mt_cfg.overlap);
    const size_t dst_bound = bulatlz::compress_bound(params, job_size);
    if (dst_bound == 0u) {
        err = "failed to compute output buffer bound";
        return false;
    }

    uint8_t frame_hdr[BULATLZ_ZSTD_FRAME_HEADER_MAX];
    size_t  frame_hdr_sz      = 0u;
    bool    frame_hdr_written = (params.codec != BULATLZ_CODEC_ZSTD);
    if (params.codec == BULATLZ_CODEC_ZSTD) {
        const bulatlz::Status hst = bulatlz::zstd_write_frame_header(
            params, pledged_src_size, frame_hdr, sizeof(frame_hdr), frame_hdr_sz);
        if (hst != BULATLZ_OK) {
            err = std::string("failed to format Zstd frame header: ")
                + bulatlz::status_string(hst);
            return false;
        }
    }

    uint32_t eff_workers = std::min<uint32_t>(num_threads, pool.max_threads());
    size_t   ring_size   = static_cast<size_t>(eff_workers) + 2u;
    if (pledged_src_size != BULATLZ_CONTENTSIZE_UNKNOWN && pledged_src_size > 0u) {
        const uint64_t est_jobs = (pledged_src_size - 1u) / mt_cfg.job_size + 1u;
        eff_workers = static_cast<uint32_t>(std::min<uint64_t>(eff_workers, est_jobs));
        ring_size   = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(eff_workers) + 2u, est_jobs));
    }
    if (eff_workers < 1u) {
        eff_workers = 1u;
    }
    if (ring_size < 1u) {
        ring_size = 1u;
    }

    if (!pool.begin_session(eff_workers, ring_size, stream.label(), err)) {
        return false;
    }
    MtStreamPool::SessionGuard session_guard(pool);

    HistoryTail& history = pool.history();
    history.reset(overlap);

    const bool     need_checksum = (params.codec == BULATLZ_CODEC_ZSTD && params.content_checksum != 0u);
    bulatlz::Xxh64 hasher;

    uint64_t submitted  = 0u;
    uint64_t written    = 0u;
    uint64_t frame_done = 0u;
    bool     input_done = false;
    bool     stream_eof = false;
    bool     use_pre    = (pre_read_buf != nullptr);

    auto drain_ready = [&](bool block_for_one) -> bool {
        bool want_block = block_for_one;
        while (written < submitted) {
            MtJobSlot*  slot = nullptr;
            std::string werr;
            const MtStreamPool::PollResult pr = pool.poll_next_write(written, want_block, slot, werr);
            want_block                        = false;
            if (pr == MtStreamPool::PollResult::failed) {
                err = werr.empty() ? std::string("worker compression failed") : werr;
                return false;
            }
            if (pr == MtStreamPool::PollResult::none_ready) {
                break;
            }

            if (!frame_hdr_written) {
                if (!writer.write(frame_hdr, frame_hdr_sz, err)) {
                    return false;
                }
                out_res.out_bytes += static_cast<uint64_t>(frame_hdr_sz);
                frame_hdr_written = true;
            }
            if (slot->out_size > 0u && !writer.write(slot->dst_buf.data(), slot->out_size, err)) {
                return false;
            }

            out_res.src_bytes += static_cast<uint64_t>(slot->src_size);
            out_res.out_bytes += static_cast<uint64_t>(slot->out_size);
            accumulate_stats(out_res.stats, slot->stats);

            pool.release_written_slot(written);
            ++written;
        }
        return true;
    };

    for (;;) {
        if (interrupt_requested()) {
            err = "interrupted";
            return false;
        }
        if (!drain_ready(false)) {
            return false;
        }

        if (input_done) {
            if (written == submitted) {
                break;
            }
            if (!drain_ready(true)) {
                return false;
            }
            continue;
        }

        if (submitted - written >= static_cast<uint64_t>(ring_size)) {
            if (!drain_ready(true)) {
                return false;
            }
            continue;
        }

        MtJobSlot& slot   = pool.slot_for_submit(submitted);
        size_t     prefix = 0u;
        size_t     got    = 0u;

        if (use_pre) {
            use_pre    = false;
            prefix     = 0u;
            got        = pre_read_size;
            stream_eof = pre_read_eof;
            std::swap(slot.in_buf, *pre_read_buf);
        } else {
            prefix = history.size();
            size_t want = job_size;
            if (frame_limit > 0u) {
                const uint64_t rem = frame_limit - frame_done;
                if (rem < static_cast<uint64_t>(want)) {
                    want = static_cast<size_t>(rem);
                }
            }
            const size_t need_in = prefix + want;
            if (slot.in_buf.size() < need_in) {
                slot.in_buf.resize_discard(need_in);
            }
            history.copy_to(slot.in_buf.data());
            if (!stream.read_chunk(slot.in_buf.data() + prefix, want, got, stream_eof, err)) {
                return false;
            }
        }

        frame_done += static_cast<uint64_t>(got);
        const bool frame_eof = stream_eof || (frame_limit > 0u && frame_done >= frame_limit);

        if (need_checksum && got > 0u) {
            hasher.update(slot.in_buf.data() + prefix, got);
        }
        if (!frame_eof && got > 0u) {
            history.append(slot.in_buf.data() + prefix, got);
        }

        const size_t slot_bound = (got == job_size) ? dst_bound : bulatlz::compress_bound(params, got);
        if (slot_bound == 0u) {
            err = "failed to compute output buffer bound";
            return false;
        }
        if (slot.dst_buf.size() < slot_bound) {
            slot.dst_buf.resize_discard(slot_bound);
        }

        const bool end_with_finish = (params.codec == BULATLZ_CODEC_DEFLATE)
                                         ? (stream_eof && final_in_output)
                                         : frame_eof;

        slot.params           = params;
        slot.prefix_size      = prefix;
        slot.src_size         = got;
        slot.dst_bound        = slot_bound;
        slot.pledged_src_size = pledged_src_size;
        slot.use_multistep    = true;
        slot.is_last_in_frame = end_with_finish;

        if (!pool.submit_slot(submitted, err)) {
            if (err.empty()) {
                err = "worker compression failed";
            }
            return false;
        }
        ++submitted;

        if (frame_eof) {
            input_done = true;
        }
    }

    if (need_checksum) {
        uint8_t trailer[BULATLZ_ZSTD_CHECKSUM_SIZE];
        hasher.write_zstd_checksum(trailer);
        if (!writer.write(trailer, sizeof(trailer), err)) {
            return false;
        }
        out_res.out_bytes += static_cast<uint64_t>(BULATLZ_ZSTD_CHECKSUM_SIZE);
    }

    const uint32_t used_threads = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(eff_workers), submitted));
    out_res.threads_used      = std::max(out_res.threads_used, used_threads);
    out_res.mt_jobs          += submitted;
    if (!out_res.mt_overlap_active) {
        out_res.mt_job_size       = mt_cfg.job_size;
        out_res.mt_overlap        = mt_cfg.overlap;
        out_res.mt_overlap_active = true;
    }
    ++out_res.frames;
    out_stream_eof = stream_eof;
    return true;
}

/*
 * Compress independent -B / --split chunks (Zstandard frames or raw DEFLATE Z_FULL_FLUSH chunks)
 * in parallel as single-shot jobs (split_size <= max_single_shot_split and no explicit
 * --jobsize < split_size). Produces output bit-exact identical to `-T1 -B#` (for split_size
 * <= stream chunk_cap) and `blz -b -B#`.
 */
inline bool run_mt_single_shot_split(InputStream&          stream,
                                     const Options&        opts,
                                     uint32_t              num_threads,
                                     MtStreamPool&         pool,
                                     bulatlz::Compressor&  st_comp,
                                     RawBuffer&            st_in_buf,
                                     RawBuffer&            st_dst_buf,
                                     OutputWriter          writer,
                                     bool                  final_in_output,
                                     StreamCompressResult& out_res,
                                     std::string&          err) {
    const uint64_t frame_limit       = opts.split_size;
    const bool     deflate_not_final = (opts.codec == BULATLZ_CODEC_DEFLATE && !final_in_output);
    if (frame_limit > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = "split frame size exceeds addressable memory";
        return false;
    }
    const size_t max_read = static_cast<size_t>(frame_limit);

    // Fast single-shot path for known-size files fitting in a single -B frame (0 workers spawned).
    if (stream.known_size() && stream.expected_size() <= frame_limit) {
        const size_t    total = static_cast<size_t>(stream.expected_size());
        bulatlz::Params frame_params{};
        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                            stream.expected_size(), true, frame_params, err)) {
            return false;
        }
        if (st_in_buf.size() < total) {
            st_in_buf.resize_discard(total);
        }
        size_t got = 0u;
        bool   eof = false;
        if (!stream.read_chunk(st_in_buf.data(), std::max<size_t>(total, 1u), got, eof, err)) {
            return false;
        }
        if (got != total || !eof) {
            err = "input file '" + stream.label() + "' changed size while reading";
            return false;
        }
        out_res.report_params = frame_params;
        if (!run_single_shot_main(stream, frame_params, st_comp, st_in_buf, st_dst_buf,
                                  got, writer, out_res, err, deflate_not_final)) {
            return false;
        }
        out_res.frames       = 1u;
        out_res.threads_used = 1u;
        return true;
    }

    bulatlz::Params prelim_params{};
    if (!resolve_params(opts.codec, opts.level, opts.overrides,
                        frame_limit, true, prelim_params, err)) {
        return false;
    }
    if (frame_limit > max_input_size_for_params(prelim_params)) {
        err = std::string("--split chunk size exceeds ")
            + input_size_limit_description(prelim_params);
        return false;
    }

    bool   use_pre       = false;
    size_t pre_read_size = 0u;
    if (!stream.known_size()) {
        if (st_in_buf.size() < max_read) {
            st_in_buf.resize_discard(max_read);
        }
        size_t got = 0u;
        bool   eof = false;
        if (!stream.read_chunk(st_in_buf.data(), max_read, got, eof, err)) {
            return false;
        }
        if (eof) {
            bulatlz::Params frame_params{};
            if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                static_cast<uint64_t>(got), true, frame_params, err)) {
                return false;
            }
            out_res.report_params = frame_params;
            if (!run_single_shot_main(stream, frame_params, st_comp, st_in_buf, st_dst_buf,
                                      got, writer, out_res, err, deflate_not_final)) {
                return false;
            }
            out_res.frames       = 1u;
            out_res.threads_used = 1u;
            return true;
        }
        use_pre       = true;
        pre_read_size = got;
    }

    uint32_t eff_workers = std::min<uint32_t>(num_threads, pool.max_threads());
    size_t   ring_size   = static_cast<size_t>(eff_workers) + 2u;
    if (stream.known_size() && stream.expected_size() > 0u) {
        const uint64_t num_frames = (stream.expected_size() - 1u) / frame_limit + 1u;
        eff_workers = static_cast<uint32_t>(std::min<uint64_t>(eff_workers, num_frames));
        ring_size   = static_cast<size_t>(
            std::min<uint64_t>(static_cast<uint64_t>(eff_workers) + 2u, num_frames));
    }
    if (eff_workers < 1u) {
        eff_workers = 1u;
    }
    if (ring_size < 1u) {
        ring_size = 1u;
    }

    if (!pool.begin_session(eff_workers, ring_size, stream.label(), err)) {
        return false;
    }
    MtStreamPool::SessionGuard session_guard(pool);

    uint64_t submitted   = 0u;
    uint64_t written     = 0u;
    bool     input_done  = false;
    bool     first_frame = true;

    auto drain_ready = [&](bool block_for_one) -> bool {
        bool want_block = block_for_one;
        while (written < submitted) {
            MtJobSlot*  slot = nullptr;
            std::string werr;
            const MtStreamPool::PollResult pr = pool.poll_next_write(written, want_block, slot, werr);
            want_block                        = false;
            if (pr == MtStreamPool::PollResult::failed) {
                err = werr.empty() ? std::string("worker compression failed") : werr;
                return false;
            }
            if (pr == MtStreamPool::PollResult::none_ready) {
                break;
            }

            if (slot->out_size > 0u && !writer.write(slot->dst_buf.data(), slot->out_size, err)) {
                return false;
            }

            out_res.src_bytes += static_cast<uint64_t>(slot->src_size);
            out_res.out_bytes += static_cast<uint64_t>(slot->out_size);
            accumulate_stats(out_res.stats, slot->stats);
            ++out_res.frames;

            pool.release_written_slot(written);
            ++written;
        }
        return true;
    };

    for (;;) {
        if (interrupt_requested()) {
            err = "interrupted";
            return false;
        }
        if (!drain_ready(false)) {
            return false;
        }

        if (input_done) {
            if (written == submitted) {
                break;
            }
            if (!drain_ready(true)) {
                return false;
            }
            continue;
        }

        if (submitted - written >= static_cast<uint64_t>(ring_size)) {
            if (!drain_ready(true)) {
                return false;
            }
            continue;
        }

        MtJobSlot& slot       = pool.slot_for_submit(submitted);
        size_t     got        = 0u;
        bool       stream_eof = false;

        if (use_pre) {
            use_pre    = false;
            got        = pre_read_size;
            stream_eof = false;
            std::swap(slot.in_buf, st_in_buf);
        } else {
            if (slot.in_buf.size() < max_read) {
                slot.in_buf.resize_discard(max_read);
            }
            if (!stream.read_chunk(slot.in_buf.data(), max_read, got, stream_eof, err)) {
                return false;
            }
        }

        bulatlz::Params frame_params{};
        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                            static_cast<uint64_t>(got), true, frame_params, err)) {
            return false;
        }
        const size_t f_bound = bulatlz::compress_bound(frame_params, got);
        if (f_bound == 0u) {
            err = "failed to compute output buffer bound";
            return false;
        }
        if (slot.dst_buf.size() < f_bound) {
            slot.dst_buf.resize_discard(f_bound);
        }

        if (first_frame) {
            out_res.report_params = frame_params;
            first_frame           = false;
        }

        const bool deflate_flush = (opts.codec == BULATLZ_CODEC_DEFLATE)
                                && (!stream_eof || !final_in_output);
        slot.params              = frame_params;
        slot.prefix_size         = 0u;
        slot.src_size            = got;
        slot.dst_bound           = f_bound;
        slot.pledged_src_size    = static_cast<uint64_t>(got);
        slot.use_multistep       = deflate_flush;
        slot.is_last_in_frame    = !deflate_flush;

        if (!pool.submit_slot(submitted, err)) {
            if (err.empty()) {
                err = "worker compression failed";
            }
            return false;
        }
        ++submitted;

        if (stream_eof) {
            input_done = true;
        }
    }

    out_res.threads_used = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(eff_workers), submitted));
    out_res.mt_jobs = submitted;
    return true;
}

} // namespace mt_stream_detail

/*
 * Multi-threaded bounded-RAM streaming compression over `stream` -> `writer`.
 *   - Delegates to compress_stream_single_thread() when num_threads <= 1.
 *   - Fast single-shot path for small known-size files (<= job_size or <= split_size) and
 *     short unknown-size streams (0 worker threads spawned, exact downsizing & FCS).
 *   - Overlapping single-frame Zstd / single-stream DEFLATE mode with bit-exact output
 *     across any worker count >= 2.
 *   - Independent -B / --split splitting (Zstandard frames or raw DEFLATE Z_FULL_FLUSH chunks):
 *     single-shot per chunk when split_size <= 64 MiB (and no explicit --jobsize < split_size),
 *     or per-chunk overlapping MT streaming otherwise.
 *   - Multi-file single-output raw DEFLATE chaining when `final_in_output == false`.
 */
inline bool compress_stream_multi_thread(InputStream&          stream,
                                         const Options&        opts,
                                         uint32_t              num_threads,
                                         MtStreamPool&         pool,
                                         bulatlz::Compressor&  st_comp,
                                         RawBuffer&            st_in_buf,
                                         RawBuffer&            st_dst_buf,
                                         OutputWriter          writer,
                                         StreamCompressResult& out_res,
                                         std::string&          err,
                                         uint64_t              max_single_shot_split_override = 0u,
                                         bool                  final_in_output                = true) {
    if (num_threads <= 1u) {
        return compress_stream_single_thread(
            stream, opts, st_comp, st_in_buf, st_dst_buf, writer, out_res, err, 0u, final_in_output);
    }

    out_res = StreamCompressResult{};
    err.clear();

    stream_detail::CompResetGuard reset_guard(st_comp);

    if (!stream.is_open()) {
        err = "input stream is not open";
        return false;
    }

    const auto t0                = std::chrono::steady_clock::now();
    const bool split_mode        = opts.has_split && opts.split_size > 0u;
    const bool deflate_not_final = (opts.codec == BULATLZ_CODEC_DEFLATE && !final_in_output);

    if (!split_mode) {
        bulatlz::Params prelim_params{};
        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                            stream.known_size() ? stream.expected_size() : 0u,
                            stream.known_size(), prelim_params, err)) {
            return false;
        }
        MtJobConfig mt_cfg{};
        if (!resolve_mt_job_params(prelim_params, opts.overrides, mt_cfg, err)) {
            return false;
        }

        if (stream.known_size() && stream.expected_size() <= mt_cfg.job_size) {
            if (stream.expected_size() > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                err = "input file exceeds addressable memory";
                return false;
            }
            const size_t total = static_cast<size_t>(stream.expected_size());
            if (st_in_buf.size() < total) {
                st_in_buf.resize_discard(total);
            }
            size_t got = 0u;
            bool   eof = false;
            if (!stream.read_chunk(st_in_buf.data(), std::max<size_t>(total, 1u), got, eof, err)) {
                return false;
            }
            if (got != total || !eof) {
                err = "input file '" + stream.label() + "' changed size while reading";
                return false;
            }
            out_res.report_params = prelim_params;
            if (!mt_stream_detail::run_single_shot_main(
                    stream, prelim_params, st_comp, st_in_buf, st_dst_buf, got, writer, out_res, err,
                    deflate_not_final)) {
                return false;
            }
            out_res.frames       = 1u;
            out_res.threads_used = 1u;
        } else if (!stream.known_size()) {
            const uint64_t size_t_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
            if (mt_cfg.job_size > size_t_max) {
                err = "MT job size exceeds addressable memory";
                return false;
            }
            const size_t job_sz = static_cast<size_t>(mt_cfg.job_size);
            if (st_in_buf.size() < job_sz) {
                st_in_buf.resize_discard(job_sz);
            }
            size_t got = 0u;
            bool   eof = false;
            if (!stream.read_chunk(st_in_buf.data(), job_sz, got, eof, err)) {
                return false;
            }
            if (eof) {
                bulatlz::Params exact_params{};
                if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                    static_cast<uint64_t>(got), true, exact_params, err)) {
                    return false;
                }
                out_res.report_params = exact_params;
                if (!mt_stream_detail::run_single_shot_main(
                        stream, exact_params, st_comp, st_in_buf, st_dst_buf, got, writer, out_res, err,
                        deflate_not_final)) {
                    return false;
                }
                out_res.frames       = 1u;
                out_res.threads_used = 1u;
            } else {
                out_res.report_params = prelim_params;
                bool final_eof        = false;
                if (!mt_stream_detail::run_mt_overlapping_frame(
                        stream, prelim_params, mt_cfg, num_threads, pool, writer,
                        BULATLZ_CONTENTSIZE_UNKNOWN, 0u,
                        &st_in_buf, got, false, final_in_output,
                        out_res, final_eof, err)) {
                    return false;
                }
            }
        } else {
            out_res.report_params = prelim_params;
            bool final_eof        = false;
            if (!mt_stream_detail::run_mt_overlapping_frame(
                    stream, prelim_params, mt_cfg, num_threads, pool, writer,
                    stream.expected_size(), 0u,
                    nullptr, 0u, false, final_in_output,
                    out_res, final_eof, err)) {
                return false;
            }
        }
    } else {
        const uint64_t max_ss_split = (max_single_shot_split_override > 0u)
                                          ? max_single_shot_split_override
                                          : kMaxMtSingleShotSplit;
        const bool has_smaller_explicit_jobsize = opts.overrides.has_job_size
                                               && opts.overrides.job_size > 0u
                                               && opts.overrides.job_size < opts.split_size;
        if (opts.split_size <= max_ss_split && !has_smaller_explicit_jobsize) {
            if (!mt_stream_detail::run_mt_single_shot_split(
                    stream, opts, num_threads, pool, st_comp, st_in_buf, st_dst_buf,
                    writer, final_in_output, out_res, err)) {
                return false;
            }
        } else {
            // Independent -B chunks/frames compressed with per-chunk overlapping MT jobs (bounded RAM).
            const uint64_t frame_limit = opts.split_size;
            bool           first_frame = true;

            for (;;) {
                const uint64_t frame_start = stream.total_delivered();
                const uint64_t frame_rem   = stream.known_size()
                                                 ? (stream.expected_size() - frame_start)
                                                 : frame_limit;
                const uint64_t size_hint   = stream.known_size()
                                                 ? std::min<uint64_t>(frame_rem, frame_limit)
                                                 : frame_limit;

                bulatlz::Params frame_prelim{};
                if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                    size_hint, true, frame_prelim, err)) {
                    return false;
                }
                MtJobConfig frame_mt_cfg{};
                if (!resolve_mt_job_params(frame_prelim, opts.overrides, frame_mt_cfg, err)) {
                    return false;
                }

                if (stream.known_size() && size_hint <= frame_mt_cfg.job_size) {
                    const size_t total = static_cast<size_t>(size_hint);
                    if (st_in_buf.size() < total) {
                        st_in_buf.resize_discard(total);
                    }
                    size_t got        = 0u;
                    bool   stream_eof = false;
                    if (!stream.read_chunk(st_in_buf.data(), std::max<size_t>(total, 1u),
                                           got, stream_eof, err)) {
                        return false;
                    }
                    if (got != total) {
                        err = "input file '" + stream.label() + "' changed size while reading";
                        return false;
                    }
                    if (first_frame) {
                        out_res.report_params = frame_prelim;
                        first_frame           = false;
                    }
                    const bool deflate_flush = (opts.codec == BULATLZ_CODEC_DEFLATE)
                                            && (!stream_eof || !final_in_output);
                    if (!mt_stream_detail::run_single_shot_main(
                            stream, frame_prelim, st_comp, st_in_buf, st_dst_buf,
                            got, writer, out_res, err, deflate_flush)) {
                        return false;
                    }
                    ++out_res.frames;
                    if (stream_eof) {
                        break;
                    }
                } else if (!stream.known_size()) {
                    const uint64_t first_want_u64 = std::min<uint64_t>(frame_mt_cfg.job_size, frame_limit);
                    const uint64_t size_t_max     = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
                    if (first_want_u64 > size_t_max) {
                        err = "MT job size exceeds addressable memory";
                        return false;
                    }
                    const size_t first_want = static_cast<size_t>(first_want_u64);
                    if (st_in_buf.size() < first_want) {
                        st_in_buf.resize_discard(first_want);
                    }
                    size_t got        = 0u;
                    bool   stream_eof = false;
                    if (!stream.read_chunk(st_in_buf.data(), first_want, got, stream_eof, err)) {
                        return false;
                    }
                    if (stream_eof || static_cast<uint64_t>(got) >= frame_limit) {
                        bulatlz::Params exact_params{};
                        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                            static_cast<uint64_t>(got), true, exact_params, err)) {
                            return false;
                        }
                        if (first_frame) {
                            out_res.report_params = exact_params;
                            first_frame           = false;
                        }
                        const bool deflate_flush = (opts.codec == BULATLZ_CODEC_DEFLATE)
                                                && (!stream_eof || !final_in_output);
                        if (!mt_stream_detail::run_single_shot_main(
                                stream, exact_params, st_comp, st_in_buf, st_dst_buf,
                                got, writer, out_res, err, deflate_flush)) {
                            return false;
                        }
                        ++out_res.frames;
                        if (stream_eof) {
                            break;
                        }
                    } else {
                        if (first_frame) {
                            out_res.report_params = frame_prelim;
                            first_frame           = false;
                        }
                        bool final_eof = false;
                        if (!mt_stream_detail::run_mt_overlapping_frame(
                                stream, frame_prelim, frame_mt_cfg, num_threads,
                                pool, writer, BULATLZ_CONTENTSIZE_UNKNOWN, frame_limit,
                                &st_in_buf, got, false, final_in_output,
                                out_res, final_eof, err)) {
                            return false;
                        }
                        if (final_eof) {
                            break;
                        }
                    }
                } else {
                    if (first_frame) {
                        out_res.report_params = frame_prelim;
                        first_frame           = false;
                    }
                    bool final_eof = false;
                    if (!mt_stream_detail::run_mt_overlapping_frame(
                            stream, frame_prelim, frame_mt_cfg, num_threads,
                            pool, writer, size_hint, frame_limit,
                            nullptr, 0u, false, final_in_output,
                            out_res, final_eof, err)) {
                        return false;
                    }
                    if (final_eof) {
                        break;
                    }
                }
            }
        }
    }

    const auto t1         = std::chrono::steady_clock::now();
    out_res.elapsed_s     = std::chrono::duration<double>(t1 - t0).count();
    reset_guard.committed = true;
    return true;
}

} // namespace cli
} // namespace blz
