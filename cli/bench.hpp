// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "console.hpp"
#include "fs.hpp"
#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "mt.hpp"
#include "options.hpp"
#include "sys_cpu.hpp"

namespace blz {
namespace cli {

static constexpr size_t kDefaultSyntheticSize = 10000000u; // 10 MB (matches zstd -b)

struct BenchChunk {
    const uint8_t* ptr             = nullptr;
    size_t         size            = 0u;
    bool           is_last_in_file = true;

    BenchChunk() = default;
    BenchChunk(const uint8_t* p, size_t s, bool last = true) noexcept
        : ptr(p), size(s), is_last_in_file(last) {}
};

struct BenchWorkload {
    std::string             display_name;
    std::vector<BenchChunk> chunks;
    uint64_t                total_size = 0u;
};

struct BenchLevelEntry {
    int                          level = 0;
    std::vector<bulatlz::Params> chunk_params;

    BenchLevelEntry() = default;
    BenchLevelEntry(int lvl, std::vector<bulatlz::Params>&& params)
        : level(lvl), chunk_params(std::move(params)) {}
};

struct BenchSkippedDup {
    int level   = 0;
    int same_as = 0;

    BenchSkippedDup() = default;
    BenchSkippedDup(int lvl, int ref_lvl) noexcept
        : level(lvl), same_as(ref_lvl) {}
};

struct BenchLevelPlan {
    int                          req_start            = 0;
    int                          req_end              = 0;
    bool                         skipped_out_of_range = false;
    std::vector<BenchLevelEntry> entries;
    std::vector<BenchSkippedDup> skipped_duplicates;
};

/*
 * Resolve benchmark level range (1..22), intersect with supported levels (8..15),
 * and drop consecutive levels whose resolved bulatlz::Params are identical to the
 * previously scheduled level across every chunk in `chunk_sizes`.
 */
inline bool build_bench_level_plan(const Options&             opts,
                                   const std::vector<size_t>& chunk_sizes,
                                   BenchLevelPlan&            plan,
                                   std::string&               err) {
    plan = BenchLevelPlan{};
    err.clear();

    if (!opts.has_level && !opts.has_bench_end) {
        plan.req_start = kDefaultLevel;
        plan.req_end   = kDefaultLevel;
    } else if (opts.has_level && !opts.has_bench_end) {
        plan.req_start = opts.level;
        plan.req_end   = opts.level;
    } else if (!opts.has_level && opts.has_bench_end) {
        plan.req_start = (opts.bench_end_level >= kMinLevel) ? kMinLevel : kBenchMinLevel;
        plan.req_end   = opts.bench_end_level;
    } else {
        plan.req_start = opts.level;
        plan.req_end   = opts.bench_end_level;
    }

    if (plan.req_start > plan.req_end) {
        err = "invalid benchmark level range: -" + std::to_string(plan.req_start)
            + "..-" + std::to_string(plan.req_end)
            + " (start level exceeds -e end level)";
        return false;
    }

    const int eff_start = (plan.req_start > kMinLevel) ? plan.req_start : kMinLevel;
    const int eff_end   = (plan.req_end < kMaxLevel) ? plan.req_end : kMaxLevel;
    if (eff_start > eff_end) {
        if (plan.req_start == plan.req_end) {
            err = "benchmark level -" + std::to_string(plan.req_start)
                + " is not supported (blz supports -"
                + std::to_string(kMinLevel) + "..-" + std::to_string(kMaxLevel) + ")";
        } else {
            err = "no supported compression levels in range -"
                + std::to_string(plan.req_start) + "..-" + std::to_string(plan.req_end)
                + " (blz supports -" + std::to_string(kMinLevel) + "..-"
                + std::to_string(kMaxLevel) + ")";
        }
        return false;
    }

    plan.skipped_out_of_range = (plan.req_start < kMinLevel || plan.req_end > kMaxLevel);

    for (int lvl = eff_start; lvl <= eff_end; ++lvl) {
        std::vector<bulatlz::Params> resolved;
        if (chunk_sizes.empty()) {
            bulatlz::Params p{};
            if (!resolve_params(opts.codec, lvl, opts.overrides, 0u, false, p, err, false)) {
                return false;
            }
            resolved.push_back(p);
        } else {
            resolved.reserve(chunk_sizes.size());
            for (size_t cs : chunk_sizes) {
                bulatlz::Params p{};
                if (!resolve_params(opts.codec, lvl, opts.overrides,
                                    static_cast<uint64_t>(cs), true, p, err, false)) {
                    return false;
                }
                resolved.push_back(p);
            }
        }

        bool same_as_prev = false;
        if (!plan.entries.empty()) {
            const std::vector<bulatlz::Params>& prev = plan.entries.back().chunk_params;
            if (prev.size() == resolved.size()) {
                same_as_prev = true;
                for (size_t idx = 0u; idx < resolved.size(); ++idx) {
                    if (!params_equal(prev[idx], resolved[idx])) {
                        same_as_prev = false;
                        break;
                    }
                }
            }
        }

        if (same_as_prev) {
            plan.skipped_duplicates.push_back({lvl, plan.entries.back().level});
        } else {
            plan.entries.push_back({lvl, std::move(resolved)});
        }
    }

    return true;
}

/*
 * Generate a deterministic compressible text-like buffer for synthetic benchmarking
 * when no input file is supplied.
 */
template <typename ByteBuf>
inline void generate_synthetic_buffer(size_t size, ByteBuf& buf) {
    static constexpr const char* kPhrases[16] = {
        "The quick brown fox jumps over the lazy dog near the river bank. ",
        "BulatLZ SIMD optimal parser benchmark corpus with structured text records.\n",
        "section=compression codec=zstd window=4MiB block=128KiB status=ok\n",
        "In a well-balanced pipeline, match finding and entropy coding work together ",
        "to achieve high throughput and compact representations across diverse inputs.\n",
        "record_id=004219 timestamp=2026-12-11T00:00:00Z payload_bytes=4096 ",
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod ",
        "tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam,\n",
        "quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo.\n",
        "hash_table_rows=262144 chain_width=16 min_match=5 max_match=256 ",
        "function parse_block(src, len) { return encode_sequences(src, len); }\n",
        "Warning: single-threaded throughput depends on cache locality and branch rate.\n",
        "0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ _-:;.,/\\\n",
        "Adaptive frequency feedback updates literal and match costs between blocks.\n",
        "{\"type\":\"event\",\"level\":\"info\",\"seq\":1024,\"tags\":[\"lz\",\"simd\",\"avx2\"]}\n",
        "End of paragraph marker; repeating context spans multiple kilobytes of data.\n",
    };

    buf_resize_discard(buf, size);
    uint8_t* const dst = buf.data();

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    size_t pos = 0u;
    while (pos < size) {
        const uint64_t r = next_u64();
        if ((r & 15u) == 0u) {
            // Inject short pseudo-random decimal/hex token to prevent trivial RLE collapse.
            char      tok[24];
            const int n = std::snprintf(tok, sizeof(tok), "[%04x:%llu] ",
                                        static_cast<unsigned>((r >> 4) & 0xFFFFu),
                                        static_cast<unsigned long long>((r >> 20) & 0xFFFFFu));
            if (n > 0) {
                const size_t take = std::min(static_cast<size_t>(n), size - pos);
                std::memcpy(dst + pos, tok, take);
                pos += take;
            }
        } else {
            const char*  phrase = kPhrases[(r >> 4) & 15u];
            const size_t plen   = std::strlen(phrase);
            const size_t take   = std::min(plen, size - pos);
            std::memcpy(dst + pos, phrase, take);
            pos += take;
        }
    }
}

namespace bench_detail {

inline std::string format_bench_name_field(const std::string& name) {
    return utf8_tail_padded(name, 17u);
}

template <typename ByteBuf>
inline void append_buffer_chunks(const ByteBuf&           buf,
                                 size_t                   data_size,
                                 uint64_t                 split_size,
                                 std::vector<BenchChunk>& out_chunks) {
    if (data_size == 0u) {
        out_chunks.push_back({nullptr, 0u, true});
        return;
    }
    const size_t step = (split_size >= 32u && split_size < static_cast<uint64_t>(data_size))
                            ? static_cast<size_t>(split_size)
                            : data_size;
    size_t offset = 0u;
    while (offset < data_size) {
        const size_t len     = std::min(step, data_size - offset);
        const bool   is_last = (offset + len == data_size);
        out_chunks.push_back({buf.data() + offset, len, is_last});
        offset += len;
    }
}

inline void print_bench_progress(const char*        mark,
                                 const std::string& name_field,
                                 uint64_t           src_size,
                                 uint64_t           csize,
                                 double             mb_s) {
    const double pct   = (src_size > 0u)
                             ? (100.0 * static_cast<double>(csize) / static_cast<double>(src_size))
                             : 0.0;
    const double ratio = (csize > 0u)
                             ? (static_cast<double>(src_size) / static_cast<double>(csize))
                             : 0.0;
    const int ratio_digits = 1 + (ratio < 100.0 ? 1 : 0) + (ratio < 10.0 ? 1 : 0);
    const int speed_digits = (mb_s < 10.0) ? 2 : 1;
    utf8_printf("\r%2s-%s :%10llu ->%10llu (%5.2f%%, x%5.*f), %6.*f MB/s   ",
                mark, name_field.c_str(),
                static_cast<unsigned long long>(src_size),
                static_cast<unsigned long long>(csize),
                pct, ratio_digits, ratio, speed_digits, mb_s);
    std::fflush(stdout);
}

inline void print_bench_final(bool               overwrite_line,
                              int                level,
                              const std::string& name_field,
                              uint64_t           src_size,
                              uint64_t           csize,
                              double             mb_s) {
    const double pct   = (src_size > 0u)
                             ? (100.0 * static_cast<double>(csize) / static_cast<double>(src_size))
                             : 0.0;
    const double ratio = (csize > 0u)
                             ? (static_cast<double>(src_size) / static_cast<double>(csize))
                             : 0.0;
    const int ratio_digits = 1 + (ratio < 100.0 ? 1 : 0) + (ratio < 10.0 ? 1 : 0);
    const int speed_digits = (mb_s < 10.0) ? 2 : 1;
    if (overwrite_line) {
        utf8_printf("\r%2d#%s :%10llu ->%10llu (%5.2f%%, x%5.*f), %6.*f MB/s   \n",
                    level, name_field.c_str(),
                    static_cast<unsigned long long>(src_size),
                    static_cast<unsigned long long>(csize),
                    pct, ratio_digits, ratio, speed_digits, mb_s);
    } else {
        utf8_printf("%2d#%s :%10llu ->%10llu (%5.2f%%, x%5.*f), %6.*f MB/s\n",
                    level, name_field.c_str(),
                    static_cast<unsigned long long>(src_size),
                    static_cast<unsigned long long>(csize),
                    pct, ratio_digits, ratio, speed_digits, mb_s);
    }
    std::fflush(stdout);
}

struct BenchJob {
    const uint8_t* buf              = nullptr; // [prefix | src]
    size_t         prefix_size      = 0u;
    size_t         src_size         = 0u;
    uint64_t       pledged_src_size = 0u;
    size_t         chunk_idx        = 0u;      // Index into BenchLevelEntry::chunk_params
    bool           use_multistep    = false;   // false: compress(); true: begin() + chunk()
    bool           is_last_in_frame = true;    // FINISH vs FLUSH when use_multistep
};

struct BenchChecksumTask {
    const uint8_t* ptr  = nullptr;
    size_t         size = 0u;
};

struct BenchLevelJobs {
    std::vector<BenchJob>          jobs;
    std::vector<BenchChecksumTask> checksum_tasks;
    std::vector<size_t>            dispatch_order; // Descending src_size indices into jobs[]
    uint64_t                       fixed_overhead_bytes = 0u; // Zstd Frame_Header(s) + 4 B checksum trailer(s)
    size_t                         max_job_bound        = 0u;
    size_t                         max_job_src          = 0u;
    size_t                         prep_chunk_idx       = 0u;
    uint64_t                       display_job_size     = 0u;
    uint64_t                       display_overlap      = 0u;
    bool                           used_overlap_split   = false;
};

struct WorkerState {
    bulatlz::Compressor comp;
    RawBuffer           dst_buf;
};

inline std::string format_bench_api_error(bulatlz::Status st, const bulatlz::Compressor& comp) {
    const char* msg = comp.error_message();
    if (msg != nullptr && msg[0] != '\0') {
        return std::string(bulatlz::status_string(st)) + " (" + msg + ")";
    }
    return std::string(bulatlz::status_string(st));
}

inline bool build_level_jobs(const Options&         opts,
                             const BenchWorkload&   workload,
                             const BenchLevelEntry& entry,
                             uint32_t               effective_threads,
                             bool                   split_active,
                             BenchLevelJobs&        out,
                             std::string&           err,
                             uint64_t               max_single_shot_split_override = 0u) {
    out = BenchLevelJobs{};
    err.clear();

    const uint64_t max_ss_split = (max_single_shot_split_override > 0u)
                                      ? max_single_shot_split_override
                                      : kMaxMtSingleShotSplit;
    const bool has_smaller_explicit_jobsize = opts.overrides.has_job_size
                                           && opts.overrides.job_size > 0u
                                           && opts.overrides.job_size < opts.split_size;
    const bool use_single_shot_only = (effective_threads <= 1u)
                                   || (split_active
                                       && opts.split_size <= max_ss_split
                                       && !has_smaller_explicit_jobsize);

    uint64_t max_table = 0u;

    for (size_t c = 0u; c < workload.chunks.size(); ++c) {
        const BenchChunk&      ch = workload.chunks[c];
        const bulatlz::Params& cp = entry.chunk_params[c];

        const uint64_t ht3_tb     = (cp.codec == BULATLZ_CODEC_ZSTD && cp.min_match_len == 3u)
                                        ? ht3_table_bytes(cp.ht3_bits)
                                        : 0u;
        const uint64_t tb         = hash_table_bytes(cp.hash_bits, cp.chain_len) + ht3_tb;
        const bool     is_primary = (tb >= max_table);
        if (is_primary) {
            max_table          = tb;
            out.prep_chunk_idx = c;
        }

        if (use_single_shot_only) {
            const size_t b = bulatlz::compress_bound(cp, ch.size);
            if (b == 0u) {
                err = "failed to compute output buffer bound";
                return false;
            }
            if (b > out.max_job_bound) {
                out.max_job_bound = b;
            }
            if (ch.size > out.max_job_src) {
                out.max_job_src = ch.size;
            }

            const bool deflate_flush = (cp.codec == BULATLZ_CODEC_DEFLATE && !ch.is_last_in_file);

            BenchJob job;
            job.buf              = (ch.size > 0u) ? ch.ptr : nullptr;
            job.prefix_size      = 0u;
            job.src_size         = ch.size;
            job.pledged_src_size = static_cast<uint64_t>(ch.size);
            job.chunk_idx        = c;
            job.use_multistep    = deflate_flush;
            job.is_last_in_frame = !deflate_flush;
            out.jobs.push_back(job);
            continue;
        }

        MtJobConfig cfg{};
        if (!resolve_mt_job_params(cp, opts.overrides, cfg, err)) {
            return false;
        }
        if (is_primary || out.display_job_size == 0u) {
            out.display_job_size = cfg.job_size;
            out.display_overlap  = cfg.overlap;
        }

        if (ch.size == 0u || static_cast<uint64_t>(ch.size) <= cfg.job_size) {
            const size_t b = bulatlz::compress_bound(cp, ch.size);
            if (b == 0u) {
                err = "failed to compute output buffer bound";
                return false;
            }
            if (b > out.max_job_bound) {
                out.max_job_bound = b;
            }
            if (ch.size > out.max_job_src) {
                out.max_job_src = ch.size;
            }

            const bool deflate_flush = (cp.codec == BULATLZ_CODEC_DEFLATE && !ch.is_last_in_file);

            BenchJob job;
            job.buf              = (ch.size > 0u) ? ch.ptr : nullptr;
            job.prefix_size      = 0u;
            job.src_size         = ch.size;
            job.pledged_src_size = static_cast<uint64_t>(ch.size);
            job.chunk_idx        = c;
            job.use_multistep    = deflate_flush;
            job.is_last_in_frame = !deflate_flush;
            out.jobs.push_back(job);
            continue;
        }

        out.used_overlap_split = true;
        if (cp.codec == BULATLZ_CODEC_ZSTD) {
            uint8_t               hdr_buf[BULATLZ_ZSTD_FRAME_HEADER_MAX];
            size_t                hdr_sz = 0u;
            const bulatlz::Status hst    = bulatlz::zstd_write_frame_header(
                cp, static_cast<uint64_t>(ch.size), hdr_buf, sizeof(hdr_buf), hdr_sz);
            if (hst != BULATLZ_OK) {
                err = std::string("failed to format Zstd frame header: ")
                    + bulatlz::status_string(hst);
                return false;
            }
            out.fixed_overhead_bytes += static_cast<uint64_t>(hdr_sz);
            if (cp.content_checksum != 0u) {
                BenchChecksumTask ctask;
                ctask.ptr  = ch.ptr;
                ctask.size = ch.size;
                out.checksum_tasks.push_back(ctask);
                out.fixed_overhead_bytes += static_cast<uint64_t>(BULATLZ_ZSTD_CHECKSUM_SIZE);
            }
        }

        const size_t step   = static_cast<size_t>(cfg.job_size);
        const size_t ov_max = static_cast<size_t>(cfg.overlap);
        size_t       offset = 0u;
        while (offset < ch.size) {
            const size_t len              = std::min(step, ch.size - offset);
            const size_t prefix           = (offset == 0u) ? 0u : std::min(ov_max, offset);
            const bool   is_last_in_chunk = (offset + len == ch.size);
            const bool   end_with_finish  = (cp.codec == BULATLZ_CODEC_DEFLATE)
                                                ? (is_last_in_chunk && ch.is_last_in_file)
                                                : is_last_in_chunk;

            const size_t b = bulatlz::compress_bound(cp, len);
            if (b == 0u) {
                err = "failed to compute output buffer bound";
                return false;
            }
            if (b > out.max_job_bound) {
                out.max_job_bound = b;
            }
            if (len > out.max_job_src) {
                out.max_job_src = len;
            }

            BenchJob job;
            job.buf              = ch.ptr + (offset - prefix);
            job.prefix_size      = prefix;
            job.src_size         = len;
            job.pledged_src_size = static_cast<uint64_t>(ch.size);
            job.chunk_idx        = c;
            job.use_multistep    = true;
            job.is_last_in_frame = end_with_finish;
            out.jobs.push_back(job);

            offset += len;
        }
    }

    out.dispatch_order.resize(out.jobs.size());
    for (size_t idx = 0u; idx < out.jobs.size(); ++idx) {
        out.dispatch_order[idx] = idx;
    }
    std::stable_sort(out.dispatch_order.begin(), out.dispatch_order.end(),
                     [&out](size_t a, size_t b) noexcept {
                         return out.jobs[a].src_size > out.jobs[b].src_size;
                     });

    return true;
}

inline bool execute_bench_job(bulatlz::Compressor&   comp,
                              const bulatlz::Params& params,
                              const BenchJob&        job,
                              uint8_t*               dst_ptr,
                              size_t                 dst_cap,
                              size_t&                out_size,
                              std::string&           err) {
    out_size = 0u;
    if (!job.use_multistep) {
        const bulatlz::Status st = comp.compress(
            params,
            (job.src_size > 0u) ? static_cast<const void*>(job.buf) : nullptr,
            job.src_size,
            dst_ptr,
            dst_cap,
            out_size);
        if (st != BULATLZ_OK) {
            err = format_bench_api_error(st, comp);
            return false;
        }
        return true;
    }

    const uint32_t       flags   = (params.codec == BULATLZ_CODEC_ZSTD)
                                       ? static_cast<uint32_t>(BULATLZ_STREAM_RAW_BLOCKS)
                                       : static_cast<uint32_t>(BULATLZ_STREAM_DEFAULT);
    const bulatlz::EndOp end_op  = job.is_last_in_frame ? BULATLZ_END_FINISH : BULATLZ_END_FLUSH;
    const uint64_t       pledged = (params.codec == BULATLZ_CODEC_ZSTD)
                                       ? job.pledged_src_size
                                       : static_cast<uint64_t>(job.src_size);

    bulatlz::Status st = comp.compress_begin(params, pledged, flags);
    if (st != BULATLZ_OK) {
        err = format_bench_api_error(st, comp);
        return false;
    }
    st = comp.compress_chunk(
        static_cast<const void*>(job.buf),
        job.prefix_size,
        job.src_size,
        dst_ptr,
        dst_cap,
        out_size,
        end_op);
    if (st != BULATLZ_OK) {
        err = format_bench_api_error(st, comp);
        return false;
    }
    return true;
}

inline bool bench_workload(const Options&            opts,
                           const BenchWorkload&      workload,
                           uint32_t                  effective_threads,
                           bool                      split_active,
                           ThreadPool&               pool,
                           std::vector<WorkerState>& workers,
                           bool                      print_range_note,
                           std::string&              err) {
    if (workload.total_size == 0u) {
        err = "no data to benchmark for '" + workload.display_name + "' (0 bytes)";
        return false;
    }

    std::vector<size_t> chunk_sizes;
    chunk_sizes.reserve(workload.chunks.size());
    for (const BenchChunk& ch : workload.chunks) {
        chunk_sizes.push_back(ch.size);
    }

    BenchLevelPlan plan;
    if (!build_bench_level_plan(opts, chunk_sizes, plan, err)) {
        return false;
    }

    if (opts.verbosity >= 1) {
        if (print_range_note && plan.skipped_out_of_range) {
            utf8_fprintf(stderr,
                         "Note: levels outside -%d..-%d are not supported by blz and will be skipped.\n",
                         kMinLevel, kMaxLevel);
        }
        if (!plan.skipped_duplicates.empty()) {
            std::string list;
            for (size_t i = 0u; i < plan.skipped_duplicates.size(); ++i) {
                if (i > 0u) {
                    list += ", ";
                }
                list += "-" + std::to_string(plan.skipped_duplicates[i].level);
            }
            utf8_fprintf(stderr,
                         "Note: skipping duplicate level(s) with identical parameters: %s\n",
                         list.c_str());
            if (opts.verbosity >= 2) {
                for (const BenchSkippedDup& d : plan.skipped_duplicates) {
                    utf8_fprintf(stderr, "  level -%d duplicates level -%d\n", d.level, d.same_as);
                }
            }
        }
    }

    const std::string name_field      = format_bench_name_field(workload.display_name);
    const bool        interactive_tty = (opts.verbosity >= 1) && is_stdout_tty();

    static constexpr const char* kMarks[4] = {" |", " /", " =", " \\"};

    for (const BenchLevelEntry& entry : plan.entries) {
        BenchLevelJobs level_jobs;
        if (!build_level_jobs(opts, workload, entry, effective_threads, split_active, level_jobs, err)) {
            err = "level -" + std::to_string(entry.level) + ": " + err;
            return false;
        }

        const size_t   total_tasks    = level_jobs.checksum_tasks.size() + level_jobs.jobs.size();
        const uint32_t active_workers = std::min<uint32_t>(
            effective_threads,
            static_cast<uint32_t>(std::min<size_t>(
                std::max<size_t>(total_tasks, size_t{1u}),
                static_cast<size_t>(kMaxThreads))));

        while (workers.size() < static_cast<size_t>(active_workers)) {
            WorkerState ws;
            if (!ws.comp.valid()) {
                err = "failed to allocate compression context";
                return false;
            }
            workers.push_back(std::move(ws));
        }

        // Parallel pre-timing allocation, page-faulting, and hash-table warm-up.
        const size_t             need_dst    = std::max<size_t>(level_jobs.max_job_bound, size_t{1u});
        const bulatlz::Params&   prep_params = entry.chunk_params[level_jobs.prep_chunk_idx];
        std::vector<std::string> prep_errors(active_workers);

        pool.run_parallel(
            [&](uint32_t wid) {
                try {
                    WorkerState& ws = workers[wid];
                    if (ws.dst_buf.size() < need_dst) {
                        ws.dst_buf.resize_discard(need_dst);
                    }
                    std::memset(ws.dst_buf.data(), 0xE5, ws.dst_buf.size());
                    const bulatlz::Status prep_st = ws.comp.prepare(prep_params, level_jobs.max_job_src);
                    if (prep_st != BULATLZ_OK) {
                        prep_errors[wid] = "level -" + std::to_string(entry.level) + ": "
                                         + format_bench_api_error(prep_st, ws.comp);
                    }
                } catch (const std::bad_alloc&) {
                    prep_errors[wid] = "level -" + std::to_string(entry.level) + ": out of memory";
                }
            },
            active_workers);

        for (uint32_t w = 0u; w < active_workers; ++w) {
            if (!prep_errors[w].empty()) {
                err = prep_errors[w];
                return false;
            }
        }

        std::vector<uint64_t>    worker_csizes(active_workers, 0u);
        std::vector<uint32_t>    worker_cksums(active_workers, 0u);
        std::vector<std::string> worker_errors(active_workers);
        volatile uint32_t        checksum_sink = 0u;

        auto run_once = [&](uint64_t& out_csize) -> bool {
            if (active_workers <= 1u) {
                WorkerState& ws      = workers[0];
                uint64_t     total_c = level_jobs.fixed_overhead_bytes;
                uint32_t     ck_xor  = 0u;
                for (const BenchChecksumTask& ct : level_jobs.checksum_tasks) {
                    bulatlz::Xxh64 hasher;
                    hasher.update(ct.ptr, ct.size);
                    ck_xor ^= hasher.zstd_checksum();
                }
                for (size_t ord = 0u; ord < level_jobs.dispatch_order.size(); ++ord) {
                    const BenchJob& job = level_jobs.jobs[level_jobs.dispatch_order[ord]];
                    size_t          cs  = 0u;
                    std::string     jerr;
                    if (!execute_bench_job(ws.comp, entry.chunk_params[job.chunk_idx], job,
                                           ws.dst_buf.data(), ws.dst_buf.size(), cs, jerr)) {
                        err = "level -" + std::to_string(entry.level) + ": " + jerr;
                        return false;
                    }
                    total_c += static_cast<uint64_t>(cs);
                }
                checksum_sink = checksum_sink ^ ck_xor;
                out_csize     = total_c;
                return true;
            }

            std::fill(worker_csizes.begin(), worker_csizes.end(), uint64_t{0u});
            std::fill(worker_cksums.begin(), worker_cksums.end(), uint32_t{0u});
            for (std::string& we : worker_errors) {
                we.clear();
            }

            std::atomic<size_t> next_task{0u};
            std::atomic<bool>   failed{false};
            const size_t        num_ck = level_jobs.checksum_tasks.size();

            pool.run_parallel(
                [&](uint32_t wid) {
                    WorkerState& ws          = workers[wid];
                    uint64_t     local_csize = 0u;
                    uint32_t     local_ck    = 0u;
                    try {
                        for (;;) {
                            if (failed.load(std::memory_order_relaxed)) {
                                break;
                            }
                            const size_t tid = next_task.fetch_add(1u, std::memory_order_relaxed);
                            if (tid >= total_tasks) {
                                break;
                            }
                            if (tid < num_ck) {
                                const BenchChecksumTask& ct = level_jobs.checksum_tasks[tid];
                                bulatlz::Xxh64           hasher;
                                hasher.update(ct.ptr, ct.size);
                                local_ck ^= hasher.zstd_checksum();
                            } else {
                                const size_t    jidx = level_jobs.dispatch_order[tid - num_ck];
                                const BenchJob& job  = level_jobs.jobs[jidx];
                                size_t          cs   = 0u;
                                std::string     jerr;
                                if (!execute_bench_job(ws.comp, entry.chunk_params[job.chunk_idx], job,
                                                       ws.dst_buf.data(), ws.dst_buf.size(), cs, jerr)) {
                                    worker_errors[wid] = "level -" + std::to_string(entry.level)
                                                       + ": " + jerr;
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                                local_csize += static_cast<uint64_t>(cs);
                            }
                        }
                    } catch (const std::bad_alloc&) {
                        worker_errors[wid] = "level -" + std::to_string(entry.level) + ": out of memory";
                        failed.store(true, std::memory_order_relaxed);
                    }
                    worker_csizes[wid] = local_csize;
                    worker_cksums[wid] = local_ck;
                },
                active_workers);

            if (failed.load(std::memory_order_relaxed)) {
                for (uint32_t w = 0u; w < active_workers; ++w) {
                    if (!worker_errors[w].empty()) {
                        err = worker_errors[w];
                        break;
                    }
                }
                if (err.empty()) {
                    err = "level -" + std::to_string(entry.level) + ": worker compression failed";
                }
                return false;
            }

            uint64_t total_c = level_jobs.fixed_overhead_bytes;
            uint32_t ck_xor  = 0u;
            for (uint32_t w = 0u; w < active_workers; ++w) {
                total_c += worker_csizes[w];
                ck_xor ^= worker_cksums[w];
            }
            checksum_sink = checksum_sink ^ ck_xor;
            out_csize     = total_c;
            return true;
        };

        if (interactive_tty) {
            utf8_printf("\r%2s-%s :%10llu -> ",
                        kMarks[0], name_field.c_str(),
                        static_cast<unsigned long long>(workload.total_size));
            std::fflush(stdout);
        }

        uint64_t total_csize   = 0u;
        double   best_sec      = 0.0;
        uint32_t rounds_done   = 0u;
        uint64_t total_runs    = 0u;
        double   total_time_s  = 0.0;

        if (opts.bench_seconds == 0u) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!run_once(total_csize)) {
                if (interactive_tty) {
                    utf8_printf("\n");
                }
                return false;
            }
            const auto t1 = std::chrono::steady_clock::now();
            best_sec     = std::chrono::duration<double>(t1 - t0).count();
            total_time_s = best_sec;
            rounds_done  = 1u;
            total_runs   = 1u;
        } else {
            constexpr double   kNsPerSec       = 1e9;
            constexpr uint64_t kMaxLoops       = 10000000ULL;
            const double       total_budget_ns = static_cast<double>(opts.bench_seconds) * kNsPerSec;
            const double       run_budget_ns   = std::min<double>(kNsPerSec, total_budget_ns);
            const double       min_valid_ns    = run_budget_ns * 0.5;

            uint64_t nb_loops        = 1u;
            double   time_spent_ns   = 0.0;
            double   best_per_run_ns = std::numeric_limits<double>::infinity();
            bool     has_valid_round = false;
            uint32_t mark_idx        = 0u;

            while (!has_valid_round || time_spent_ns < total_budget_ns) {
                const auto t0 = std::chrono::steady_clock::now();
                for (uint64_t lp = 0u; lp < nb_loops; ++lp) {
                    uint64_t run_csize = 0u;
                    if (!run_once(run_csize)) {
                        if (interactive_tty) {
                            utf8_printf("\n");
                        }
                        return false;
                    }
                    if (lp == 0u) {
                        total_csize = run_csize;
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();

                const double round_ns = static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                time_spent_ns += round_ns;
                total_runs += nb_loops;

                const double per_run_ns = round_ns / static_cast<double>(nb_loops);
                const bool   is_valid   = (round_ns >= min_valid_ns) || (nb_loops >= kMaxLoops);

                if (is_valid) {
                    if (per_run_ns < best_per_run_ns) {
                        best_per_run_ns = per_run_ns;
                    }
                    has_valid_round = true;
                    ++rounds_done;
                    if (interactive_tty) {
                        const double best_s = best_per_run_ns / kNsPerSec;
                        const double mb_s   = (best_s > 0.0)
                                                  ? (static_cast<double>(workload.total_size) / 1000000.0 / best_s)
                                                  : 0.0;
                        print_bench_progress(kMarks[mark_idx & 3u], name_field,
                                             workload.total_size, total_csize, mb_s);
                        ++mark_idx;
                    }
                    if (nb_loops >= kMaxLoops && round_ns <= 0.0) {
                        break;
                    }
                }

                // Scale loop count so each subsequent measurement round lasts ~1 second.
                if (round_ns > run_budget_ns / 50.0) {
                    const double ref_ns = std::min(best_per_run_ns, per_run_ns);
                    const double est    = (ref_ns > 0.0)
                                              ? (run_budget_ns / ref_ns)
                                              : static_cast<double>(kMaxLoops);
                    nb_loops = clamp_val<uint64_t>(static_cast<uint64_t>(est) + 1u, 1u, kMaxLoops);
                } else {
                    nb_loops = (nb_loops <= kMaxLoops / 10u) ? (nb_loops * 10u) : kMaxLoops;
                }
            }

            best_sec     = (best_per_run_ns < std::numeric_limits<double>::infinity())
                               ? (best_per_run_ns / kNsPerSec)
                               : 0.0;
            total_time_s = time_spent_ns / kNsPerSec;
        }

        const double mb_s = (best_sec > 0.0)
                                ? (static_cast<double>(workload.total_size) / 1000000.0 / best_sec)
                                : 0.0;

        if (opts.verbosity >= 0) {
            print_bench_final(interactive_tty, entry.level, name_field,
                              workload.total_size, total_csize, mb_s);
        }

        if (opts.verbosity >= 2) {
            const bulatlz::Params& p           = entry.chunk_params[level_jobs.prep_chunk_idx];
            const uint64_t         table_bytes = hash_table_bytes(p.hash_bits, p.chain_len);
            const uint32_t         slog        = chain_log2(p.chain_len);
            const uint32_t         hlog        = p.hash_bits + slog;
            const std::string      ht3_tag     = (p.codec == BULATLZ_CODEC_ZSTD
                                                  && p.min_match_len == 3u
                                                  && p.ht3_bits > 0u)
                                                     ? (" ht3=" + format_bytes_human(ht3_table_bytes(p.ht3_bits)))
                                                     : std::string();
            const char* const      csum_tag    = (p.codec == BULATLZ_CODEC_ZSTD)
                                                     ? ((p.content_checksum != 0u) ? " xxh64" : " no-check")
                                                     : "";
            std::string thr_tag;
            if (effective_threads <= 1u) {
                thr_tag = "1 thread";
            } else if (active_workers < effective_threads) {
                thr_tag = std::to_string(active_workers) + "/" + std::to_string(effective_threads) + " threads";
            } else {
                thr_tag = std::to_string(effective_threads) + " threads";
            }

            std::string work_tag;
            if (level_jobs.used_overlap_split) {
                work_tag = "job=" + format_bytes_human(level_jobs.display_job_size)
                         + " ov=" + format_bytes_human(level_jobs.display_overlap)
                         + ", " + std::to_string(level_jobs.jobs.size()) + " job(s)";
            } else {
                work_tag = std::to_string(workload.chunks.size()) + " chunk(s)";
            }

            utf8_fprintf(stderr,
                         "  [%s -%d | dict=%s hash=%s (hb=%u,hlog=%u)%s W=%u N=%u blk=%s M=%u K=%u%s | "
                         "%s, %s | %u round(s), %s run(s), best %.4f s, total %.2f s]\n",
                         codec_name(p.codec), entry.level,
                         format_bytes_human(p.dict_size).c_str(),
                         format_bytes_human(table_bytes).c_str(),
                         p.hash_bits, hlog,
                         ht3_tag.c_str(),
                         p.chain_len, p.min_match_len,
                         format_bytes_human(p.block_size).c_str(),
                         p.fast_match_len, p.parser_k,
                         csum_tag,
                         thr_tag.c_str(),
                         work_tag.c_str(),
                         rounds_done,
                         format_u64(total_runs).c_str(),
                         best_sec, total_time_s);
        }
    }

    return true;
}

} // namespace bench_detail

inline int run_benchmark(const Options& opts) {
    auto print_err = [&](const std::string& msg) {
        if (opts.verbosity >= 0) {
            utf8_fprintf(stderr, "blz: %s\n", msg.c_str());
        }
    };

    if (opts.verbosity >= 3) {
        const bulatlz::Isa isa = bulatlz::detect_isa();
        utf8_fprintf(stderr, "*** BulatLZ CLI (blz) v%s (ISA: %s) ***\n",
                     bulatlz::version_string(),
                     (isa == BULATLZ_ISA_X86_64_V3) ? "x86-64-v3" : "none");
    }

    // Validate requested level range and overrides before touching files or CPU priority.
    std::string    err;
    BenchLevelPlan prelim_plan;
    if (!build_bench_level_plan(opts, {}, prelim_plan, err)) {
        print_err(err);
        return EXIT_FAILURE;
    }

    const ResolvedThreads resolved = resolve_threads(
        opts.has_threads, opts.threads, opts.auto_threads, std::getenv("BLZ_NBTHREADS"));

    // Validate explicit MT job/overlap overrides upfront before reading input files.
    const bool validate_mt_jobs = (resolved.count > 1u)
                               || opts.overrides.has_job_size
                               || (opts.overrides.overlap_mode != OverlapMode::auto_full);
    if (validate_mt_jobs) {
        for (const BenchLevelEntry& entry : prelim_plan.entries) {
            MtJobConfig cfg{};
            if (!resolve_mt_job_params(entry.chunk_params.front(), opts.overrides, cfg, err)) {
                print_err(err);
                return EXIT_FAILURE;
            }
        }
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        print_err("benchmarking requires an x86-64-v3 (AVX2/BMI2) CPU and an ASM-enabled build");
        return EXIT_FAILURE;
    }

    if (opts.realtime_priority) {
        std::string prio_detail;
        if (set_realtime_priority(prio_detail)) {
            if (opts.verbosity >= 1) {
                utf8_fprintf(stderr, "Note: switching to %s\n", prio_detail.c_str());
            }
        } else if (opts.verbosity >= 1) {
            utf8_fprintf(stderr, "Warning: failed to raise process priority (%s)\n", prio_detail.c_str());
        }
    }

    if (opts.verbosity >= 1) {
        if (!resolved.warning.empty()) {
            utf8_fprintf(stderr, "blz: warning: %s\n", resolved.warning.c_str());
        }
        if (resolved.count > 1u) {
            if (resolved.from_auto) {
                const char* const core_kind =
                    (opts.auto_threads == AutoThreads::logical) ? "logical" : "physical";
                utf8_fprintf(stderr, "Note: benchmarking with %u threads (auto: %s cores).\n",
                             resolved.count, core_kind);
            } else {
                utf8_fprintf(stderr, "Note: benchmarking with %u threads.\n", resolved.count);
            }
        } else if (opts.verbosity >= 2) {
            utf8_fprintf(stderr, "Note: benchmarking with 1 thread.\n");
        }
        if (opts.codec == BULATLZ_CODEC_DEFLATE) {
            utf8_fprintf(stderr, "Note: benchmarking raw DEFLATE (RFC 1951).\n");
        }
    }

    const bulatlz::Params& base_params     = prelim_plan.entries.front().chunk_params.front();
    const uint64_t         max_chunk_input = max_input_size_for_params(base_params);
    const char* const      limit_desc      = input_size_limit_description(base_params);

    struct LoadedInput {
        std::string label;
        RawBuffer   buf;
        size_t      size = 0u;
    };
    std::vector<LoadedInput> loaded;

    if (opts.input_paths.empty()) {
        // Synthetic benchmark (matches zstd -b with no input file).
        const uint64_t synth_req   = (opts.has_split && opts.split_size > 0u)
                                         ? opts.split_size
                                         : static_cast<uint64_t>(kDefaultSyntheticSize);
        const uint64_t synth_limit = (resolved.count > 1u)
                                         ? effective_input_limit(kUnlimitedInput)
                                         : max_chunk_input;
        const char*    synth_desc  = (resolved.count > 1u) ? "addressable memory limit" : limit_desc;
        if (synth_req > synth_limit) {
            print_err(std::string("synthetic benchmark size exceeds ") + synth_desc);
            return EXIT_FAILURE;
        }
        const size_t synth_size = static_cast<size_t>(synth_req);
        LoadedInput  item;
        item.size  = synth_size;
        item.label = (synth_size == kDefaultSyntheticSize)
                         ? std::string("Synthetic 10MB")
                         : ("Synthetic " + format_bytes_human(synth_size));
        generate_synthetic_buffer(synth_size, item.buf);
        loaded.push_back(std::move(item));
    } else {
        if (opts.split_size > max_chunk_input) {
            print_err(std::string("--split chunk size exceeds ") + limit_desc);
            return EXIT_FAILURE;
        }
        // When --split or MT overlapping jobs (>1 thread) are active, every chunk/job
        // is bounded by max_chunk_input, so input files may exceed 2-4 GiB on 64-bit hosts.
        const bool        allow_large = (opts.split_size > 0u) || (resolved.count > 1u);
        const uint64_t    read_limit  = allow_large ? kUnlimitedInput : max_chunk_input;
        const char* const read_desc   = allow_large ? "addressable memory limit" : limit_desc;
        loaded.reserve(opts.input_paths.size());
        for (const std::string& path : opts.input_paths) {
            const bool is_stdin = (path == "-");
            if (is_stdin && is_stdin_tty() && !opts.force) {
                print_err("refusing to read uncompressed data from terminal (use -f to force; run 'blz -h' for usage)");
                return EXIT_FAILURE;
            }
            LoadedInput item;
            item.label = is_stdin ? std::string("/*stdin*/") : display_basename(path);
            const bool ok = is_stdin
                                ? read_stdin(item.buf, item.size, err, read_limit, read_desc)
                                : read_file(path, item.buf, item.size, err, read_limit, read_desc);
            if (!ok) {
                print_err(err);
                return EXIT_FAILURE;
            }
            loaded.push_back(std::move(item));
        }
    }

    std::vector<BenchWorkload> workloads;
    const uint64_t             chunk_split  = opts.input_paths.empty() ? 0u : opts.split_size;
    const bool                 split_active = (chunk_split > 0u);

    if (opts.separate_files || loaded.size() == 1u) {
        workloads.reserve(loaded.size());
        for (const LoadedInput& item : loaded) {
            BenchWorkload wl;
            wl.display_name = item.label;
            wl.total_size   = item.size;
            bench_detail::append_buffer_chunks(item.buf, item.size, chunk_split, wl.chunks);
            workloads.push_back(std::move(wl));
        }
    } else {
        BenchWorkload wl;
        wl.display_name = " " + std::to_string(loaded.size()) + " files";
        for (const LoadedInput& item : loaded) {
            wl.total_size += item.size;
            bench_detail::append_buffer_chunks(item.buf, item.size, chunk_split, wl.chunks);
        }
        workloads.push_back(std::move(wl));
    }

    ThreadPool                             pool(resolved.count);
    std::vector<bench_detail::WorkerState> workers;
    workers.reserve(resolved.count);

    bool first_workload = true;
    for (const BenchWorkload& wl : workloads) {
        if (!bench_detail::bench_workload(opts, wl, resolved.count, split_active,
                                          pool, workers, first_workload, err)) {
            print_err(err);
            return EXIT_FAILURE;
        }
        first_workload = false;
    }

    return EXIT_SUCCESS;
}

} // namespace cli
} // namespace blz
