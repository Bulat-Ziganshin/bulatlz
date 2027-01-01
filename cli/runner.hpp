// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <bulatlz.hpp>

#include "console.hpp"
#include "fs.hpp"
#include "input_stream.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "mt.hpp"
#include "mt_stream.hpp"
#include "mt_stream_pool.hpp"
#include "options.hpp"
#include "signals.hpp"
#include "stream.hpp"
#include "sys_cpu.hpp"

namespace blz {
namespace cli {

namespace detail {

inline void print_error(int verbosity, const std::string& msg) {
    if (verbosity >= 0) {
        utf8_fprintf(stderr, "blz: %s\n", msg.c_str());
    }
}

inline void print_cparams_block(const char*            label,
                                uint64_t               file_size,
                                bool                   known_size,
                                const Options&         opts,
                                const bulatlz::Params& p,
                                const ResolvedThreads& resolved,
                                const MtJobConfig*     mt_cfg) {
    const uint64_t rows           = uint64_t{1} << p.hash_bits;
    const uint64_t table_bytes    = hash_table_bytes(p.hash_bits, p.chain_len);
    const uint32_t slog           = chain_log2(p.chain_len);
    const uint32_t hlog           = p.hash_bits + slog;
    const bool     has_split      = opts.has_split && opts.split_size > 0u;
    const uint64_t eff_size       = has_split
                                        ? (known_size ? std::min<uint64_t>(file_size, opts.split_size)
                                                      : opts.split_size)
                                        : file_size;
    const bool     eff_known_size = known_size || has_split;
    const uint32_t wlog           = effective_window_log(p, eff_size, eff_known_size);

    if (known_size) {
        utf8_printf("File: %s (%s bytes)\n", label, format_u64(file_size).c_str());
    } else {
        utf8_printf("Default parameters (%s):\n", label);
    }
    utf8_printf("  codec          : %s (level -%d)\n", codec_name(p.codec), opts.level);
    utf8_printf("  dict_size      : %s bytes (%s, wlog=%u)\n",
                format_u64(p.dict_size).c_str(), format_bytes_human(p.dict_size).c_str(), wlog);
    utf8_printf("  hash_table     : %s bytes (%s, rows=%s, hash_bits=%u, hlog=%u)\n",
                format_u64(table_bytes).c_str(), format_bytes_human(table_bytes).c_str(),
                format_u64(rows).c_str(), p.hash_bits, hlog);
    if (p.codec == BULATLZ_CODEC_ZSTD && p.min_match_len == 3u && p.ht3_bits > 0u) {
        const uint64_t ht3_entries = uint64_t{1} << p.ht3_bits;
        const uint64_t ht3_bytes   = ht3_table_bytes(p.ht3_bits);
        utf8_printf("  ht3_table      : %s bytes (%s, entries=%s, ht3_bits=%u)\n",
                    format_u64(ht3_bytes).c_str(), format_bytes_human(ht3_bytes).c_str(),
                    format_u64(ht3_entries).c_str(), p.ht3_bits);
    }
    utf8_printf("  chain_len      : %u (slog=%u)\n", p.chain_len, slog);
    utf8_printf("  min_match_len  : %u\n", p.min_match_len);
    utf8_printf("  max_match_len  : %u\n", p.max_match_len);
    utf8_printf("  block_size     : %s bytes (%s)\n",
                format_u64(p.block_size).c_str(), format_bytes_human(p.block_size).c_str());
    utf8_printf("  fast_match_len : %u\n", p.fast_match_len);
    utf8_printf("  parser_k       : %u\n", p.parser_k);
    utf8_printf("  checksum       : %s\n", (p.content_checksum != 0u) ? "xxh64" : "none");
    if (has_split) {
        const char* const split_kind = (p.codec == BULATLZ_CODEC_DEFLATE)
                                           ? "independent chunks"
                                           : "independent frames";
        utf8_printf("  split_size     : %s bytes (%s, %s)\n",
                    format_u64(opts.split_size).c_str(),
                    format_bytes_human(opts.split_size).c_str(),
                    split_kind);
    }
    if (mt_cfg != nullptr) {
        if (resolved.from_auto) {
            const char* const core_kind =
                (opts.auto_threads == AutoThreads::logical) ? "logical" : "physical";
            utf8_printf("  threads        : %u (auto: %s cores)\n", resolved.count, core_kind);
        } else if (resolved.from_env) {
            utf8_printf("  threads        : %u (from BLZ_NBTHREADS)\n", resolved.count);
        } else {
            utf8_printf("  threads        : %u\n", resolved.count);
        }
        utf8_printf("  job_size       : %s bytes (%s)\n",
                    format_u64(mt_cfg->job_size).c_str(),
                    format_bytes_human(mt_cfg->job_size).c_str());
        utf8_printf("  overlap        : %s bytes (%s)\n",
                    format_u64(mt_cfg->overlap).c_str(),
                    format_bytes_human(mt_cfg->overlap).c_str());
    }
}

inline void print_compression_summary(const Options&              opts,
                                      const std::string&          in_label,
                                      const std::string&          out_label,
                                      bool                        writing_stdout,
                                      const StreamCompressResult& res,
                                      uint32_t                    requested_threads,
                                      uint64_t                    split_size = 0u) {
    if (opts.verbosity <= 0) {
        return;
    }
    if (writing_stdout && opts.verbosity < 2) {
        return;
    }

    const uint64_t         src_size = res.src_bytes;
    const uint64_t         out_size = res.out_bytes;
    const bulatlz::Params& params   = res.report_params;
    const bulatlz::Stats&  stats    = res.stats;
    const double           ratio    = (src_size > 0u)
                                          ? (100.0 * static_cast<double>(out_size) / static_cast<double>(src_size))
                                          : 0.0;
    const size_t      in_cols = utf8_display_width(in_label);
    const std::string in_pad  = (in_cols < 20u) ? std::string(20u - in_cols, ' ') : std::string();
    utf8_fprintf(stderr, "%s%s : %6.2f%%   (%s => %s bytes, %s)\n",
                 in_label.c_str(), in_pad.c_str(), ratio,
                 format_u64(src_size).c_str(),
                 format_u64(out_size).c_str(),
                 out_label.c_str());

    if (opts.verbosity >= 2) {
        const double   mb_s        = (res.elapsed_s > 0.0)
                                         ? (static_cast<double>(src_size) / 1000000.0 / res.elapsed_s)
                                         : 0.0;
        const uint64_t table_bytes = hash_table_bytes(params.hash_bits, params.chain_len);
        const uint32_t slog        = chain_log2(params.chain_len);
        const uint32_t hlog        = params.hash_bits + slog;
        const std::string ht3_tag  = (params.codec == BULATLZ_CODEC_ZSTD
                                      && params.min_match_len == 3u
                                      && params.ht3_bits > 0u)
                                         ? (" ht3=" + format_bytes_human(ht3_table_bytes(params.ht3_bits)))
                                         : std::string();
        const char* const csum_tag = (params.codec == BULATLZ_CODEC_ZSTD)
                                         ? ((params.content_checksum != 0u) ? " xxh64" : " no-check")
                                         : "";
        const std::string split_tag = (split_size > 0u)
                                          ? (" split=" + format_bytes_human(split_size))
                                          : std::string();
        const std::string frame_tag = (res.frames > 1u)
                                          ? (format_u64(res.frames)
                                             + ((params.codec == BULATLZ_CODEC_DEFLATE) ? " chunks, " : " frames, "))
                                          : std::string();

        std::string thr_tag;
        if (requested_threads <= 1u) {
            thr_tag = "1 thread";
        } else if (res.threads_used < requested_threads) {
            thr_tag = std::to_string(res.threads_used) + "/" + std::to_string(requested_threads) + " threads";
        } else {
            thr_tag = std::to_string(requested_threads) + " threads";
        }
        if (res.mt_overlap_active) {
            thr_tag += ", job=" + format_bytes_human(res.mt_job_size)
                     + " ov=" + format_bytes_human(res.mt_overlap)
                     + ", " + format_u64(res.mt_jobs) + " jobs";
        }

        utf8_fprintf(stderr,
                     "  [%s -%d | dict=%s hash=%s (hb=%u,hlog=%u)%s W=%u N=%u blk=%s M=%u K=%u%s%s | "
                     "%s | %.3f s, %.2f MB/s | %s%s blocks, %s tokens]\n",
                     codec_name(params.codec), opts.level,
                     format_bytes_human(params.dict_size).c_str(),
                     format_bytes_human(table_bytes).c_str(),
                     params.hash_bits, hlog,
                     ht3_tag.c_str(),
                     params.chain_len, params.min_match_len,
                     format_bytes_human(params.block_size).c_str(),
                     params.fast_match_len, params.parser_k,
                     csum_tag,
                     split_tag.c_str(),
                     thr_tag.c_str(),
                     res.elapsed_s, mb_s,
                     frame_tag.c_str(),
                     format_u64(stats.blocks).c_str(),
                     format_u64(stats.literals + stats.match_tokens).c_str());
    }
}

struct SharedOutputGuard {
    std::FILE*   fp          = nullptr;
    bool         opened      = false;
    bool         is_null_dev = false;
    bool         is_regular  = false;
    std::string  path;
    FileMetadata meta;

    ~SharedOutputGuard() noexcept {
        if (opened) {
            clear_active_output_path();
            discard_output_file(fp);
            if (is_regular) {
                (void)remove_file(path);
            }
        }
    }
};

struct SharedWriteCtx {
    SharedOutputGuard*  guard            = nullptr;
    bool                force            = false;
    bool                copy_shared_meta = false;
    const FileMetadata* src_meta         = nullptr;
};

struct PerFileOutputGuard {
    std::FILE*          fp         = nullptr;
    bool                opened     = false;
    bool                is_regular = false;
    std::string         path;
    bool                force      = false;
    const FileMetadata* src_meta   = nullptr;

    ~PerFileOutputGuard() noexcept {
        if (opened) {
            clear_active_output_path();
            discard_output_file(fp);
            if (is_regular) {
                (void)remove_file(path);
            }
        }
    }
};

inline bool finish_per_file_output(PerFileOutputGuard& out,
                                   const FileMetadata* meta,
                                   std::string&        out_err,
                                   bool&               out_interrupted) {
    out_err.clear();
    out_interrupted = false;
    bool        fin_ok = true;
    std::string fin_err;
    if (out.opened) {
        out.opened = false;
        fin_ok     = finalize_output_file(out.fp, out.path, true, "", fin_err, meta, out.is_regular);
        clear_active_output_path();
    }
    if (interrupt_requested()) {
        if (out.is_regular) {
            (void)remove_file(out.path);
        }
        out_interrupted = true;
        out_err         = "interrupted";
        return false;
    }
    if (!fin_ok) {
        out_err = fin_err;
        return false;
    }
    return true;
}

inline void remove_source_file(const Options& opts, const std::string& path, bool& any_error) {
    std::string        rm_err;
    const RemoveStatus st = remove_file_status(path, true, &rm_err);
    if (st == RemoveStatus::skipped_non_regular) {
        if (opts.verbosity >= 1) {
            utf8_fprintf(stderr,
                         "blz: warning: refusing to remove non-regular file '%s'\n",
                         path.c_str());
        }
    } else if (st == RemoveStatus::failed) {
        detail::print_error(opts.verbosity,
                            "failed to remove source file '" + path + "'" + rm_err);
        any_error = true;
    }
}

inline bool write_stdout_cb(void* /*ctx*/, const uint8_t* data, size_t size, std::string& err) {
    return write_all(stdout, data, size, err, "stdout");
}

inline bool write_shared_cb(void* raw_ctx, const uint8_t* data, size_t size, std::string& err) {
    SharedWriteCtx* const ctx = static_cast<SharedWriteCtx*>(raw_ctx);
    if (ctx->guard->fp == nullptr) {
        const bool restrict_mode = ctx->copy_shared_meta
                                && ctx->src_meta != nullptr
                                && ctx->src_meta->restrict_initial_mode();
        bool is_reg = false;
        if (!open_output_file(ctx->guard->path, ctx->force, ctx->guard->fp, err, restrict_mode, &is_reg)) {
            return false;
        }
        ctx->guard->opened     = true;
        ctx->guard->is_regular = is_reg && !ctx->guard->is_null_dev;
        if (ctx->guard->is_regular) {
            register_active_output_path(ctx->guard->path);
        }
        if (ctx->copy_shared_meta && ctx->src_meta != nullptr) {
            ctx->guard->meta = *ctx->src_meta;
        }
    }
    return write_all(ctx->guard->fp, data, size, err, ctx->guard->path.c_str());
}

inline bool write_per_file_cb(void* raw_ctx, const uint8_t* data, size_t size, std::string& err) {
    PerFileOutputGuard* const ctx = static_cast<PerFileOutputGuard*>(raw_ctx);
    if (ctx->fp == nullptr) {
        const bool restrict_mode = (ctx->src_meta != nullptr) && ctx->src_meta->restrict_initial_mode();
        bool       is_reg        = false;
        if (!open_output_file(ctx->path, ctx->force, ctx->fp, err, restrict_mode, &is_reg)) {
            return false;
        }
        ctx->opened     = true;
        ctx->is_regular = is_reg;
        if (ctx->is_regular) {
            register_active_output_path(ctx->path);
        }
    }
    return write_all(ctx->fp, data, size, err, ctx->path.c_str());
}

} // namespace detail

inline int run_show_cparams(const Options& opts) {
    std::string           err;
    bulatlz::Params       params{};
    const ResolvedThreads resolved = resolve_threads(
        opts.has_threads, opts.threads, opts.auto_threads, std::getenv("BLZ_NBTHREADS"), true);
    if (!resolved.warning.empty() && opts.verbosity >= 1) {
        utf8_fprintf(stderr, "blz: warning: %s\n", resolved.warning.c_str());
    }

    const bool show_mt = (resolved.count > 1u)
                      || resolved.from_auto
                      || opts.overrides.has_job_size
                      || (opts.overrides.overlap_mode != OverlapMode::auto_full);

    auto print_one = [&](const char* label, uint64_t fsize, bool known_size) -> bool {
        const bool     has_split      = opts.has_split && opts.split_size > 0u;
        const uint64_t eff_size       = has_split
                                            ? (known_size ? std::min<uint64_t>(fsize, opts.split_size)
                                                          : opts.split_size)
                                            : fsize;
        const bool     eff_known_size = known_size || has_split;
        if (!resolve_params(opts.codec, opts.level, opts.overrides,
                            eff_size, eff_known_size, params, err)) {
            detail::print_error(opts.verbosity, err);
            return false;
        }
        MtJobConfig mt_cfg{};
        if (show_mt) {
            if (!resolve_mt_job_params(params, opts.overrides, mt_cfg, err)) {
                detail::print_error(opts.verbosity, err);
                return false;
            }
        }
        detail::print_cparams_block(label, fsize, known_size, opts, params, resolved,
                                    show_mt ? &mt_cfg : nullptr);
        return true;
    };

    if (opts.input_paths.empty()) {
        return print_one("no input file", 0u, false) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    int rc = EXIT_SUCCESS;
    for (const std::string& input : opts.input_paths) {
        if (input == "-") {
            if (!print_one("stdin", 0u, false)) {
                return EXIT_FAILURE;
            }
            continue;
        }

        if (path_is_directory(input)) {
            detail::print_error(opts.verbosity, "cannot inspect directory '" + input + "'");
            rc = EXIT_FAILURE;
            continue;
        }
        uint64_t fsize = 0u;
        if (!get_file_size(input, fsize)) {
            detail::print_error(opts.verbosity, "cannot access '" + input + "'");
            rc = EXIT_FAILURE;
            continue;
        }
        if (!print_one(input.c_str(), fsize, true)) {
            return EXIT_FAILURE;
        }
    }
    return rc;
}

inline int run_compress(const Options& opts) {
    if (opts.verbosity >= 3) {
        const bulatlz::Isa isa = bulatlz::detect_isa();
        utf8_fprintf(stderr, "*** BulatLZ CLI (blz) v%s (ISA: %s) ***\n",
                     bulatlz::version_string(),
                     (isa == BULATLZ_ISA_X86_64_V3) ? "x86-64-v3" : "none");
    }

    // Validate parameters before reading any input or touching output files.
    std::string     err;
    bulatlz::Params prelim_params{};
    if (!resolve_params(opts.codec, opts.level, opts.overrides, 0u, false, prelim_params, err)) {
        detail::print_error(opts.verbosity, err);
        return EXIT_FAILURE;
    }

    const ResolvedThreads resolved = resolve_threads(
        opts.has_threads, opts.threads, opts.auto_threads, std::getenv("BLZ_NBTHREADS"), true);

    if (resolved.count > 1u
        || opts.overrides.has_job_size
        || opts.overrides.overlap_mode != OverlapMode::auto_full) {
        MtJobConfig cfg{};
        if (!resolve_mt_job_params(prelim_params, opts.overrides, cfg, err)) {
            detail::print_error(opts.verbosity, err);
            return EXIT_FAILURE;
        }
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        detail::print_error(opts.verbosity,
                            "compression requires an x86-64-v3 (AVX2/BMI2) CPU and an ASM-enabled build");
        return EXIT_FAILURE;
    }

    if (opts.verbosity >= 1 && !resolved.warning.empty()) {
        utf8_fprintf(stderr, "blz: warning: %s\n", resolved.warning.c_str());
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

    std::vector<std::string> inputs = opts.input_paths;
    if (inputs.empty()) {
        inputs.emplace_back("-");
    }

    const bool single_output = opts.to_stdout || !opts.output_path.empty();

    // Check stdin/stdout terminal guards before doing any work.
    bool any_stdin  = false;
    bool any_stdout = opts.to_stdout;
    for (const std::string& in : inputs) {
        if (in == "-") {
            any_stdin = true;
            if (!single_output) {
                any_stdout = true;
            }
        }
    }
    if (any_stdin && is_stdin_tty() && !opts.force) {
        detail::print_error(opts.verbosity,
                            "refusing to read uncompressed data from terminal (use -f to force; run 'blz -h' for usage)");
        return EXIT_FAILURE;
    }
    if (any_stdout && is_stdout_tty() && !opts.force) {
        detail::print_error(opts.verbosity,
                            "compressed data cannot be written to a terminal (use -f to force)");
        return EXIT_FAILURE;
    }

    // Validate shared -o target upfront (before compressing any input).
    const std::string&       shared_out_path = opts.output_path;
    const bool               shared_is_null  = is_null_device_path(shared_out_path);
    detail::SharedOutputGuard shared_out;
    shared_out.is_null_dev = shared_is_null;
    shared_out.path        = shared_out_path;
    if (!shared_out_path.empty()) {
        if (path_is_directory(shared_out_path)) {
            detail::print_error(opts.verbosity,
                                "output path '" + shared_out_path + "' is a directory");
            return EXIT_FAILURE;
        }
        if (!opts.force && !shared_is_null && path_entry_exists(shared_out_path)) {
            detail::print_error(opts.verbosity,
                                "'" + shared_out_path + "' already exists; use -f to overwrite");
            return EXIT_FAILURE;
        }
        if (!shared_is_null) {
            for (const std::string& in : inputs) {
                if (in != "-" && paths_refer_to_same_file(in, shared_out_path)) {
                    detail::print_error(opts.verbosity,
                                        "input '" + in + "' and output '" + shared_out_path
                                            + "' refer to the same file");
                    return EXIT_FAILURE;
                }
            }
        }
        if (inputs.size() > 1u) {
            // Validate all non-stdin input paths before opening/truncating a shared -o target,
            // using non-blocking stat/attribute queries so POSIX FIFOs never block here.
            for (const std::string& in : inputs) {
                if (in == "-") {
                    continue;
                }
                if (!opts.force && path_is_nonstream_symlink(in)) {
                    detail::print_error(opts.verbosity,
                                        "refusing to compress symbolic link '" + in
                                            + "' (use -f to force)");
                    return EXIT_FAILURE;
                }
                if (path_is_directory(in)) {
                    detail::print_error(opts.verbosity, "cannot compress directory '" + in + "'");
                    return EXIT_FAILURE;
                }
                if (!path_exists(in)) {
                    detail::print_error(opts.verbosity, "cannot open input file '" + in + "'");
                    return EXIT_FAILURE;
                }
            }
        }
    }

    bulatlz::Compressor comp;
    if (!comp.valid()) {
        detail::print_error(opts.verbosity, "failed to allocate compression context");
        return EXIT_FAILURE;
    }

    SignalInterruptGuard     sig_guard;
    MtStreamPool             mt_pool(resolved.count, !opts.realtime_priority);
    RawBuffer                in_buf;
    RawBuffer                dst_buf;
    std::vector<std::string> pending_remove;
    const uint64_t           active_split = (opts.has_split && opts.split_size > 0u) ? opts.split_size : 0u;

    bool has_file_input = false;
    for (const std::string& in : inputs) {
        if (in != "-") {
            has_file_input = true;
            break;
        }
    }
    bool effective_remove_src = opts.remove_src;
    if (effective_remove_src && !shared_out_path.empty()) {
        if (shared_is_null) {
            effective_remove_src = false;
            if (has_file_input && opts.verbosity >= 1) {
                utf8_fprintf(
                    stderr,
                    "blz: warning: output is null device; input file(s) will not be removed\n");
            }
        } else if (inputs.size() > 1u) {
            effective_remove_src = false;
            if (has_file_input && opts.verbosity >= 1) {
                utf8_fprintf(
                    stderr,
                    "blz: warning: concatenating multiple inputs into a single output; "
                    "input files will not be removed\n");
            }
        }
    }

    bool any_error = false;
    for (size_t in_idx = 0u; in_idx < inputs.size(); ++in_idx) {
        const std::string& in              = inputs[in_idx];
        const bool         final_in_output = !single_output || (in_idx + 1u == inputs.size());
        if (interrupt_requested()) {
            detail::print_error(opts.verbosity, "interrupted");
            any_error = true;
            break;
        }
        const bool  is_stdin   = (in == "-");
        const bool  out_stdout = opts.to_stdout || (!single_output && is_stdin);
        std::string out_path;
        if (!out_stdout) {
            out_path = !shared_out_path.empty()
                           ? shared_out_path
                           : (in + default_extension(opts.codec));
        }

        // If shared -o output was created on an earlier iteration, re-check file identity
        // against the now-existing output file before reading `in`.
        if (single_output && !out_stdout && !shared_is_null && shared_out.fp != nullptr && !is_stdin
            && paths_refer_to_same_file(in, shared_out_path)) {
            detail::print_error(opts.verbosity,
                                "input '" + in + "' and output '" + shared_out_path
                                    + "' refer to the same file");
            any_error = true;
            break;
        }

        // Refuse symbolic-link inputs when writing to file output unless -f is given.
        if (!out_stdout && !is_stdin && !opts.force && path_is_nonstream_symlink(in)) {
            detail::print_error(opts.verbosity,
                                "refusing to compress symbolic link '" + in + "' (use -f to force)");
            any_error = true;
            if (single_output) {
                break;
            }
            continue;
        }

        // Per-file output checks before opening the input file.
        if (!single_output && !out_stdout) {
            const char* const ext = default_extension(opts.codec);
            if (!is_stdin && !opts.force && has_file_extension_icase(in, ext)
                && path_exists(in) && !path_is_directory(in)) {
                if (opts.verbosity >= 1) {
                    utf8_fprintf(
                        stderr,
                        "blz: warning: '%s' already has '%s' suffix -- skipped (use -f to force)\n",
                        in.c_str(), ext);
                }
                continue;
            }
            if (path_is_directory(out_path)) {
                detail::print_error(opts.verbosity,
                                    "output path '" + out_path + "' is a directory");
                any_error = true;
                continue;
            }
            if (path_entry_exists(out_path) && !opts.force) {
                detail::print_error(opts.verbosity,
                                    "'" + out_path + "' already exists; use -f to overwrite");
                any_error = true;
                continue;
            }
            if (!is_stdin && paths_refer_to_same_file(in, out_path)) {
                detail::print_error(opts.verbosity,
                                    "input and output refer to the same file '" + in + "'");
                any_error = true;
                continue;
            }
        }

        InputStream stream;
        const bool  open_ok = is_stdin ? stream.open_stdin() : stream.open_file(in, err);
        if (!open_ok) {
            detail::print_error(opts.verbosity, err);
            any_error = true;
            if (single_output) {
                break;
            }
            continue;
        }
        const FileMetadata src_meta = stream.meta();

        detail::SharedWriteCtx     shared_ctx;
        detail::PerFileOutputGuard per_file_out;
        OutputWriter               writer;

        if (out_stdout) {
            writer.write_fn = &detail::write_stdout_cb;
            writer.ctx      = nullptr;
        } else if (!shared_out_path.empty()) {
            shared_ctx.guard            = &shared_out;
            shared_ctx.force            = opts.force;
            shared_ctx.copy_shared_meta = (inputs.size() == 1u) && !shared_is_null && src_meta.valid;
            shared_ctx.src_meta         = &src_meta;
            writer.write_fn             = &detail::write_shared_cb;
            writer.ctx                  = &shared_ctx;
        } else {
            per_file_out.path     = out_path;
            per_file_out.force    = opts.force;
            per_file_out.src_meta = &src_meta;
            writer.write_fn       = &detail::write_per_file_cb;
            writer.ctx            = &per_file_out;
        }

        StreamCompressResult res;
        const bool           ok = (resolved.count > 1u)
                                      ? compress_stream_multi_thread(
                                            stream, opts, resolved.count, mt_pool,
                                            comp, in_buf, dst_buf, writer, res, err,
                                            0u, final_in_output)
                                      : compress_stream_single_thread(
                                            stream, opts, comp, in_buf, dst_buf, writer, res, err,
                                            0u, final_in_output);
        stream.close();

        if (!ok) {
            comp.reset();
            if (per_file_out.opened) {
                per_file_out.opened = false;
                clear_active_output_path();
                std::string fin_err;
                (void)finalize_output_file(per_file_out.fp, per_file_out.path, false, err, fin_err,
                                           nullptr, per_file_out.is_regular);
                detail::print_error(opts.verbosity, fin_err);
            } else {
                detail::print_error(opts.verbosity, err);
            }
            any_error = true;
            if (single_output || interrupt_requested()) {
                break;
            }
            continue;
        }

        const std::string in_label  = is_stdin ? "/*stdin*/" : in;
        const std::string out_label = out_stdout ? "/*stdout*/" : out_path;

        if (out_stdout) {
            errno = 0;
            if (std::fflush(stdout) != 0) {
                const int ec = errno;
                detail::print_error(opts.verbosity,
                                    interrupt_requested()
                                        ? std::string("interrupted")
                                        : ("failed to flush stdout" + format_errno_suffix(ec)));
                any_error = true;
                break;
            }
            if (interrupt_requested()) {
                detail::print_error(opts.verbosity, "interrupted");
                any_error = true;
                break;
            }
        } else if (!shared_out_path.empty()) {
            if (interrupt_requested()) {
                detail::print_error(opts.verbosity, "interrupted");
                any_error = true;
                break;
            }
            if (effective_remove_src && !is_stdin) {
                if (std::find(pending_remove.begin(), pending_remove.end(), in) == pending_remove.end()) {
                    pending_remove.push_back(in);
                }
            }
        } else {
            std::string fin_err;
            bool        fin_interrupted = false;
            if (!detail::finish_per_file_output(per_file_out,
                                                src_meta.valid ? &src_meta : nullptr,
                                                fin_err,
                                                fin_interrupted)) {
                detail::print_error(opts.verbosity, fin_err);
                any_error = true;
                if (fin_interrupted) {
                    break;
                }
                continue;
            }
            if (effective_remove_src && !is_stdin && !interrupt_requested()) {
                detail::remove_source_file(opts, in, any_error);
            }
        }

        detail::print_compression_summary(opts, in_label, out_label, out_stdout,
                                          res, resolved.count, active_split);
    }

    if (shared_out.opened) {
        shared_out.opened = false;
        if (any_error || interrupt_requested()) {
            discard_output_file(shared_out.fp);
            clear_active_output_path();
            if (interrupt_requested() && !any_error) {
                detail::print_error(opts.verbosity, "interrupted");
                any_error = true;
            }
            if (shared_out.is_regular) {
                (void)remove_file(shared_out_path);
            }
        } else {
            std::string               close_err;
            const FileMetadata* const meta_ptr = shared_out.meta.valid ? &shared_out.meta : nullptr;
            const bool                close_ok = close_output_file(
                shared_out.fp, shared_out_path, close_err, meta_ptr);
            clear_active_output_path();
            const bool interrupted = interrupt_requested();
            if (!close_ok) {
                detail::print_error(opts.verbosity,
                                    interrupted ? std::string("interrupted") : close_err);
                any_error = true;
            } else if (interrupted) {
                detail::print_error(opts.verbosity, "interrupted");
                any_error = true;
            }
            if ((any_error || interrupted) && shared_out.is_regular) {
                (void)remove_file(shared_out_path);
            }
        }
    }

    if (!any_error && !interrupt_requested() && !pending_remove.empty()) {
        for (const std::string& p : pending_remove) {
            detail::remove_source_file(opts, p, any_error);
        }
    }

    return (any_error || interrupt_requested()) ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace cli
} // namespace blz
