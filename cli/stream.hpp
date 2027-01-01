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

#include <bulatlz.hpp>

#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "options.hpp"
#include "signals.hpp"

namespace blz {
namespace cli {

static constexpr uint64_t kMinStreamChunkSize = uint64_t{2} << 20;  // 2 MiB
static constexpr uint64_t kMaxStreamChunkSize = uint64_t{64} << 20; // 64 MiB

/*
 * Choose a bounded-RAM streaming chunk capacity for `p`:
 *   chunk_cap = clamp(max(2 MiB, 4 * eff_dict), 1, min(max_span - eff_dict, 64 MiB))
 * rounded down to a multiple of `p.block_size` when chunk_cap >= block_size.
 */
inline bool resolve_stream_chunk_size(const bulatlz::Params& p,
                                      size_t&                out_chunk_cap,
                                      std::string&           err) {
    out_chunk_cap = 0u;
    const uint64_t eff_dict = (p.dict_size <= 1u) ? 0u : static_cast<uint64_t>(p.dict_size);
    const uint64_t max_span = max_input_size_for_params(p);
    if (eff_dict >= max_span) {
        err = "dictionary size exceeds maximum per-chunk span for streaming";
        return false;
    }

    const uint64_t size_t_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (eff_dict >= size_t_max) {
        err = "dictionary size exceeds addressable memory";
        return false;
    }
    const uint64_t max_addr_chunk = size_t_max - eff_dict;
    const uint64_t max_chunk      = std::min<uint64_t>(
        std::min<uint64_t>(max_span - eff_dict, kMaxStreamChunkSize),
        max_addr_chunk);

    const uint64_t raw_target = std::max<uint64_t>(kMinStreamChunkSize, eff_dict * 4u);
    uint64_t       chunk_cap  = std::min<uint64_t>(raw_target, max_chunk);
    if (p.block_size > 0u && chunk_cap >= static_cast<uint64_t>(p.block_size)) {
        chunk_cap = (chunk_cap / static_cast<uint64_t>(p.block_size))
                  * static_cast<uint64_t>(p.block_size);
    }
    if (chunk_cap < 1u) {
        err = "unable to determine a non-empty streaming chunk size";
        return false;
    }
    out_chunk_cap = static_cast<size_t>(chunk_cap);
    return true;
}

namespace stream_detail {

inline bool resolve_effective_chunk_cap(const bulatlz::Params& p,
                                        size_t                 chunk_cap_override,
                                        size_t&                out_chunk_cap,
                                        std::string&           err) {
    if (chunk_cap_override == 0u) {
        return resolve_stream_chunk_size(p, out_chunk_cap, err);
    }
    out_chunk_cap = 0u;
    const uint64_t eff_dict = (p.dict_size <= 1u) ? 0u : static_cast<uint64_t>(p.dict_size);
    const uint64_t max_span = max_input_size_for_params(p);
    if (eff_dict >= max_span) {
        err = "dictionary size exceeds maximum per-chunk span for streaming";
        return false;
    }
    const uint64_t size_t_max = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    if (eff_dict >= size_t_max) {
        err = "dictionary size exceeds addressable memory";
        return false;
    }
    const uint64_t max_addr_chunk = size_t_max - eff_dict;
    const uint64_t max_chunk      = std::min<uint64_t>(max_span - eff_dict, max_addr_chunk);
    const uint64_t capped         = std::min<uint64_t>(chunk_cap_override, max_chunk);
    if (capped < 1u) {
        err = "unable to determine a non-empty streaming chunk size";
        return false;
    }
    out_chunk_cap = static_cast<size_t>(capped);
    return true;
}

inline std::string format_stream_api_error(const std::string&         label,
                                           bulatlz::Status            st,
                                           const bulatlz::Compressor& comp) {
    const char* const msg = comp.error_message();
    std::string       out = label + ": " + bulatlz::status_string(st);
    if (msg != nullptr && msg[0] != '\0') {
        out += " (";
        out += msg;
        out += ")";
    }
    return out;
}

struct CompResetGuard {
    bulatlz::Compressor& comp;
    bool                 committed = false;

    explicit CompResetGuard(bulatlz::Compressor& c) noexcept : comp(c) {}
    ~CompResetGuard() noexcept {
        if (!committed) {
            comp.reset();
        }
    }

    CompResetGuard(const CompResetGuard&)            = delete;
    CompResetGuard& operator=(const CompResetGuard&) = delete;
};

} // namespace stream_detail

struct OutputWriter {
    using WriteFn = bool (*)(void* ctx, const uint8_t* data, size_t size, std::string& err);

    WriteFn write_fn = nullptr;
    void*   ctx      = nullptr;

    bool write(const uint8_t* data, size_t size, std::string& err) const {
        if (write_fn == nullptr) {
            err = "output writer callback is not set";
            return false;
        }
        return write_fn(ctx, data, size, err);
    }
};

struct StreamCompressResult {
    uint64_t        src_bytes         = 0u;
    uint64_t        out_bytes         = 0u;
    uint64_t        frames            = 0u;
    uint32_t        threads_used      = 1u;
    uint64_t        mt_job_size       = 0u;
    uint64_t        mt_overlap        = 0u;
    uint64_t        mt_jobs           = 0u;
    bool            mt_overlap_active = false;
    bulatlz::Params report_params{};
    bulatlz::Stats  stats{};
    double          elapsed_s         = 0.0;
};

inline void accumulate_stats(bulatlz::Stats& dst, const bulatlz::Stats& add) noexcept {
    dst.positions      += add.positions;
    dst.batches        += add.batches;
    dst.candidates     += add.candidates;
    dst.matches        += add.matches;
    dst.blocks         += add.blocks;
    dst.literals       += add.literals;
    dst.match_tokens   += add.match_tokens;
    dst.estimated_cost += add.estimated_cost;
    if (add.cost_bit_scale != 0u) {
        dst.cost_bit_scale = add.cost_bit_scale;
    }
    dst.compressed_size += add.compressed_size;
}

/*
 * Single-threaded bounded-RAM streaming compression over `stream` -> `writer`.
 * Supports:
 *   - Fast single-shot path for small/medium known-size files and short unknown-size streams
 *     (preserving exact small-file downsizing and exact Frame_Content_Size).
 *   - Sliding-window multi-step streaming for large files (> chunk_cap, including > 4 GiB)
 *     and long unknown-size streams (stdin/pipes/FIFOs).
 *   - Independent -B / --split splitting (Zstandard frames or raw DEFLATE Z_FULL_FLUSH chunks)
 *     for both split_size <= chunk_cap and split_size > chunk_cap.
 *   - Multi-file single-output raw DEFLATE chaining when `final_in_output == false` (ends with
 *     BULATLZ_END_FLUSH so the next file appends into the same RFC 1951 stream).
 *
 * `chunk_cap_override` (0 = auto) allows tests to force small multi-chunk boundaries.
 */
inline bool compress_stream_single_thread(InputStream&          stream,
                                          const Options&        opts,
                                          bulatlz::Compressor&  comp,
                                          RawBuffer&            in_buf,
                                          RawBuffer&            dst_buf,
                                          OutputWriter          writer,
                                          StreamCompressResult& out_res,
                                          std::string&          err,
                                          size_t                chunk_cap_override = 0u,
                                          bool                  final_in_output    = true) {
    out_res = StreamCompressResult{};
    err.clear();

    stream_detail::CompResetGuard reset_guard(comp);

    if (!stream.is_open()) {
        err = "input stream is not open";
        return false;
    }

    const auto t0                = std::chrono::steady_clock::now();
    const bool deflate_not_final = (opts.codec == BULATLZ_CODEC_DEFLATE && !final_in_output);

    auto run_single_shot = [&](const bulatlz::Params& params, size_t got, bool flush_only) -> bool {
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
    };

    auto run_streaming_frame = [&](const bulatlz::Params& params,
                                   size_t                 eff_dict,
                                   size_t                 chunk_cap,
                                   uint64_t               pledged,
                                   uint64_t               frame_limit,
                                   size_t                 first_got,
                                   bool                   first_eof,
                                   bool&                  out_stream_eof) -> bool {
        const size_t bound = bulatlz::compress_bound(params, chunk_cap);
        if (bound == 0u) {
            err = "failed to compute output buffer bound";
            return false;
        }
        if (dst_buf.size() < bound) {
            dst_buf.resize_discard(bound);
        }

        bulatlz::Status st = comp.compress_begin(params, pledged, BULATLZ_STREAM_DEFAULT);
        if (st != BULATLZ_OK) {
            err = stream_detail::format_stream_api_error(stream.label(), st, comp);
            return false;
        }

        size_t   prefix_size = 0u;
        size_t   got         = first_got;
        bool     stream_eof  = first_eof;
        uint64_t frame_done  = static_cast<uint64_t>(first_got);

        for (;;) {
            const bool frame_eof = stream_eof || (frame_limit > 0u && frame_done >= frame_limit);

            const void* const    buf_ptr        = (got > 0u) ? static_cast<const void*>(in_buf.data()) : nullptr;
            const size_t         use_pfx        = (got > 0u) ? prefix_size : 0u;
            const bool           end_with_flush = (params.codec == BULATLZ_CODEC_DEFLATE)
                                               && (!stream_eof || !final_in_output);
            const bulatlz::EndOp end_op         = !frame_eof
                                                      ? BULATLZ_END_CONTINUE
                                                      : (end_with_flush ? BULATLZ_END_FLUSH : BULATLZ_END_FINISH);
            size_t               out_sz         = 0u;
            bulatlz::Stats       cstats{};

            if (interrupt_requested()) {
                err = "interrupted";
                return false;
            }

            st = comp.compress_chunk(buf_ptr, use_pfx, got,
                                     dst_buf.data(), dst_buf.size(), out_sz, end_op, &cstats);
            if (st != BULATLZ_OK) {
                err = stream_detail::format_stream_api_error(stream.label(), st, comp);
                return false;
            }
            if (out_sz > 0u && !writer.write(dst_buf.data(), out_sz, err)) {
                return false;
            }

            out_res.src_bytes += static_cast<uint64_t>(got);
            out_res.out_bytes += static_cast<uint64_t>(out_sz);
            accumulate_stats(out_res.stats, cstats);

            if (frame_eof) {
                if (end_op == BULATLZ_END_FLUSH) {
                    comp.reset();
                }
                out_stream_eof = stream_eof;
                return true;
            }

            const size_t total_in = prefix_size + got;
            const size_t keep     = std::min<size_t>(total_in, eff_dict);
            if (keep > 0u && total_in > keep) {
                std::memmove(in_buf.data(), in_buf.data() + (total_in - keep), keep);
            }
            prefix_size = keep;

            size_t next_want = chunk_cap;
            if (frame_limit > 0u) {
                const uint64_t rem = frame_limit - frame_done;
                if (rem < static_cast<uint64_t>(next_want)) {
                    next_want = static_cast<size_t>(rem);
                }
            }
            if (!stream.read_chunk(in_buf.data() + prefix_size, next_want, got, stream_eof, err)) {
                return false;
            }
            frame_done += static_cast<uint64_t>(got);
        }
    };

    const bool split_mode = opts.has_split && opts.split_size > 0u;
    if (!split_mode) {
        bulatlz::Params prelim_params{};
        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                            stream.known_size() ? stream.expected_size() : 0u,
                            stream.known_size(), prelim_params, err)) {
            return false;
        }
        size_t chunk_cap = 0u;
        if (!stream_detail::resolve_effective_chunk_cap(
                prelim_params, chunk_cap_override, chunk_cap, err)) {
            return false;
        }

        const size_t eff_dict = (prelim_params.dict_size <= 1u)
                                    ? 0u
                                    : static_cast<size_t>(prelim_params.dict_size);

        if (stream.known_size() && stream.expected_size() <= static_cast<uint64_t>(chunk_cap)) {
            const size_t total = static_cast<size_t>(stream.expected_size());
            if (in_buf.size() < total) {
                in_buf.resize_discard(total);
            }
            size_t got = 0u;
            bool   eof = false;
            if (!stream.read_chunk(in_buf.data(), std::max<size_t>(total, 1u), got, eof, err)) {
                return false;
            }
            if (got != total || !eof) {
                err = "input file '" + stream.label() + "' changed size while reading";
                return false;
            }
            out_res.report_params = prelim_params;
            if (!run_single_shot(prelim_params, got, deflate_not_final)) {
                return false;
            }
            out_res.frames = 1u;
        } else if (!stream.known_size()) {
            if (in_buf.size() < chunk_cap) {
                in_buf.resize_discard(chunk_cap);
            }
            size_t got = 0u;
            bool   eof = false;
            if (!stream.read_chunk(in_buf.data(), chunk_cap, got, eof, err)) {
                return false;
            }
            if (eof) {
                bulatlz::Params exact_params{};
                if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                    static_cast<uint64_t>(got), true, exact_params, err)) {
                    return false;
                }
                out_res.report_params = exact_params;
                if (!run_single_shot(exact_params, got, deflate_not_final)) {
                    return false;
                }
                out_res.frames = 1u;
            } else {
                const size_t needed_in = eff_dict + chunk_cap;
                if (in_buf.size() < needed_in) {
                    in_buf.reserve_uninit(needed_in, true);
                    in_buf.resize_uninit(needed_in);
                }
                out_res.report_params = prelim_params;
                bool final_eof        = false;
                if (!run_streaming_frame(prelim_params, eff_dict, chunk_cap,
                                         BULATLZ_CONTENTSIZE_UNKNOWN, 0u,
                                         got, false, final_eof)) {
                    return false;
                }
                out_res.frames = 1u;
            }
        } else {
            const size_t prefix_cap = static_cast<size_t>(
                std::min<uint64_t>(eff_dict, stream.expected_size()));
            const size_t needed_in = prefix_cap + chunk_cap;
            if (in_buf.size() < needed_in) {
                in_buf.resize_discard(needed_in);
            }
            size_t got = 0u;
            bool   eof = false;
            if (!stream.read_chunk(in_buf.data(), chunk_cap, got, eof, err)) {
                return false;
            }
            out_res.report_params = prelim_params;
            bool final_eof        = false;
            if (!run_streaming_frame(prelim_params, eff_dict, chunk_cap,
                                     stream.expected_size(), 0u,
                                     got, eof, final_eof)) {
                return false;
            }
            out_res.frames = 1u;
        }
    } else {
        // Independent frames (Zstd) or Z_FULL_FLUSH chunks (DEFLATE) (-B / --split).
        const uint64_t frame_limit = opts.split_size;
        bool           first_frame = true;

        for (;;) {
            if (interrupt_requested()) {
                err = "interrupted";
                return false;
            }
            const uint64_t frame_start_delivered = stream.total_delivered();
            const uint64_t frame_rem             = stream.known_size()
                                                       ? (stream.expected_size() - frame_start_delivered)
                                                       : frame_limit;
            const uint64_t size_hint             = stream.known_size()
                                                       ? std::min<uint64_t>(frame_rem, frame_limit)
                                                       : frame_limit;

            bulatlz::Params frame_prelim_params{};
            if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                size_hint, true, frame_prelim_params, err)) {
                return false;
            }
            size_t stream_chunk_cap = 0u;
            if (!stream_detail::resolve_effective_chunk_cap(
                    frame_prelim_params, chunk_cap_override, stream_chunk_cap, err)) {
                return false;
            }

            if (frame_limit <= static_cast<uint64_t>(stream_chunk_cap)) {
                const size_t max_read = static_cast<size_t>(frame_limit);
                if (in_buf.size() < max_read) {
                    in_buf.resize_discard(max_read);
                }
                size_t got        = 0u;
                bool   stream_eof = false;
                if (!stream.read_chunk(in_buf.data(), max_read, got, stream_eof, err)) {
                    return false;
                }
                bulatlz::Params frame_params{};
                if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                    static_cast<uint64_t>(got), true, frame_params, err)) {
                    return false;
                }
                if (first_frame) {
                    out_res.report_params = frame_params;
                    first_frame           = false;
                }
                const bool deflate_flush = (opts.codec == BULATLZ_CODEC_DEFLATE)
                                        && (!stream_eof || !final_in_output);
                if (!run_single_shot(frame_params, got, deflate_flush)) {
                    return false;
                }
                ++out_res.frames;
                if (stream_eof) {
                    break;
                }
            } else {
                const size_t first_read_max = static_cast<size_t>(
                    std::min<uint64_t>(stream_chunk_cap, frame_limit));
                if (in_buf.size() < first_read_max) {
                    in_buf.resize_discard(first_read_max);
                }
                size_t got        = 0u;
                bool   stream_eof = false;
                if (!stream.read_chunk(in_buf.data(), first_read_max, got, stream_eof, err)) {
                    return false;
                }
                if (stream_eof || static_cast<uint64_t>(got) >= frame_limit) {
                    bulatlz::Params frame_params{};
                    if (!resolve_params(opts.codec, opts.level, opts.overrides,
                                        static_cast<uint64_t>(got), true, frame_params, err)) {
                        return false;
                    }
                    if (first_frame) {
                        out_res.report_params = frame_params;
                        first_frame           = false;
                    }
                    const bool deflate_flush = (opts.codec == BULATLZ_CODEC_DEFLATE)
                                            && (!stream_eof || !final_in_output);
                    if (!run_single_shot(frame_params, got, deflate_flush)) {
                        return false;
                    }
                    ++out_res.frames;
                    if (stream_eof) {
                        break;
                    }
                } else {
                    const uint64_t frame_pledged = stream.known_size()
                                                       ? std::min<uint64_t>(frame_rem, frame_limit)
                                                       : BULATLZ_CONTENTSIZE_UNKNOWN;
                    const size_t   eff_dict      = (frame_prelim_params.dict_size <= 1u)
                                                       ? 0u
                                                       : static_cast<size_t>(frame_prelim_params.dict_size);
                    const size_t   prefix_cap    = stream.known_size()
                                                       ? static_cast<size_t>(std::min<uint64_t>(eff_dict, frame_pledged))
                                                       : eff_dict;
                    const size_t   needed_in     = prefix_cap + stream_chunk_cap;
                    if (in_buf.size() < needed_in) {
                        in_buf.reserve_uninit(needed_in, true);
                        in_buf.resize_uninit(needed_in);
                    }
                    if (first_frame) {
                        out_res.report_params = frame_prelim_params;
                        first_frame           = false;
                    }
                    if (!run_streaming_frame(frame_prelim_params, eff_dict,
                                             stream_chunk_cap, frame_pledged, frame_limit,
                                             got, stream_eof, stream_eof)) {
                        return false;
                    }
                    ++out_res.frames;
                    if (stream_eof) {
                        break;
                    }
                }
            }
        }
    }

    const auto t1     = std::chrono::steady_clock::now();
    out_res.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    reset_guard.committed = true;
    return true;
}

} // namespace cli
} // namespace blz
