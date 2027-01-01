// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

#include "lib/common/cpu_features.h"
#include "config.hpp"
#include "fast.hpp"
#include "engine/deflate_backend_model.hpp"
#include "engine/encoder.hpp"
#include "engine/opt-mf.hpp"
#include "engine/opt-parser.hpp"
#include "engine/zstd_backend_model.hpp"
#include "stats.hpp"

namespace {

bool read_file(const char* filename, uint32_t overrun, std::vector<uint8_t>& buf, size_t& filesize) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) {
        std::fprintf(stderr, "Error: cannot open file '%s'\n", filename);
        return false;
    }
    const std::streampos pos = file.tellg();
    if (pos < 0) {
        std::fprintf(stderr, "Error: cannot determine size of file '%s'\n", filename);
        return false;
    }
    filesize = static_cast<size_t>(pos);
    if (filesize > std::numeric_limits<uint32_t>::max() - overrun) {
        std::fprintf(stderr, "Error: file too large (%zu bytes)\n", filesize);
        return false;
    }
    buf.resize(filesize + overrun);
    file.seekg(0, std::ios::beg);
    if (filesize > 0 && !file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(filesize))) {
        std::fprintf(stderr, "Error: failed to read file '%s'\n", filename);
        return false;
    }
    // Fill overrun buffer with pseudo-random data
    for (size_t i = filesize; i < filesize + overrun; ++i) {
        buf[i] = static_cast<uint8_t>(i * 37);
    }
    return true;
}

template <size_t Depth, class Layer>
void init_layers(Layer& layer, const lz::engine::MatchFinderConfig* cfgs) {
    layer.init(cfgs[Depth - 1]);
    if constexpr (Depth > 1) {
        init_layers<Depth - 1>(layer.next_layer(), cfgs);
    }
}

template <size_t Depth, class Layer>
void collect_stats(const Layer& layer, const lz::cli::MatchFinderStats** out) {
    out[Depth - 1] = &layer.stats();
    if constexpr (Depth > 1) {
        collect_stats<Depth - 1>(layer.next_layer(), out);
    }
}

template <size_t NumLayers, class Pipeline>
void run_pipeline(const uint8_t* buf, size_t filesize,
                  const lz::engine::MatchFinderConfig* cfgs,
                  const lz::engine::OptimalParserConfig& parser_cfg,
                  const char* parser_title = "Optimal Parser") {
    Pipeline mf;
    mf.init_parser(buf, filesize, parser_cfg);

    const auto t0 = std::chrono::steady_clock::now();
    init_layers<NumLayers>(mf, cfgs);
    lz::engine::find_matches_reference(mf);
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const lz::cli::MatchFinderStats* stats_ptrs[lz::cli::MAX_MF_LAYERS]{};
    collect_stats<NumLayers>(mf, stats_ptrs);

    lz::cli::print_report(filesize, elapsed, cfgs, stats_ptrs, NumLayers);
    lz::cli::print_parser_match_stats(mf);
    lz::cli::print_parser_report(mf.model(), filesize, elapsed, parser_cfg.block_size, parser_title);
}

template <size_t NumLayers, class Pipeline>
bool run_deflate_pipeline(const uint8_t* buf, size_t filesize,
                          const lz::engine::MatchFinderConfig* cfgs,
                          const lz::engine::OptimalParserConfig& parser_cfg,
                          const char* output_filename) {
    const size_t out_bound =
        lz::engine::DeflateBackendModel::compress_bound(filesize, parser_cfg.block_size);
    if (out_bound == 0u) {
        std::fprintf(stderr, "Error: DEFLATE output buffer size overflow\n");
        return false;
    }
    std::vector<uint8_t> out(out_bound);

    Pipeline mf;
    mf.init_parser(buf, filesize, parser_cfg);
    mf.model().init(parser_cfg.block_size, out.data(), out.size());

    const auto t0 = std::chrono::steady_clock::now();
    init_layers<NumLayers>(mf, cfgs);
    lz::engine::find_matches_reference(mf);
    const size_t csize = mf.model().finish();
    const auto t1 = std::chrono::steady_clock::now();

    if (mf.model().overflow() || csize == 0) {
        std::fprintf(stderr, "Error: DEFLATE output buffer overflow\n");
        return false;
    }

    if (output_filename != nullptr) {
        std::ofstream ofs(output_filename, std::ios::binary);
        if (!ofs || !ofs.write(reinterpret_cast<const char*>(out.data()),
                               static_cast<std::streamsize>(csize))) {
            std::fprintf(stderr, "Error: failed to write output file '%s'\n", output_filename);
            return false;
        }
    }

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const lz::cli::MatchFinderStats* stats_ptrs[lz::cli::MAX_MF_LAYERS]{};
    collect_stats<NumLayers>(mf, stats_ptrs);

    lz::cli::print_report(filesize, elapsed, cfgs, stats_ptrs, NumLayers);
    lz::cli::print_parser_match_stats(mf);
    lz::cli::print_deflate_report(mf.model(), filesize, elapsed, parser_cfg.block_size,
                             parser_cfg.min_match_len, parser_cfg.max_match_len);
    return true;
}

template <size_t NumLayers, class Pipeline>
bool run_zstd_pipeline(const uint8_t* buf, size_t filesize,
                       const lz::engine::MatchFinderConfig* cfgs,
                       const lz::engine::OptimalParserConfig& parser_cfg,
                       const char* output_filename) {
    uint32_t max_dictsize = 0;
    for (size_t i = 0; i < NumLayers; ++i) {
        if (cfgs[i].max_chain_len > 0) {
            max_dictsize = std::max(max_dictsize, cfgs[i].dictsize);
        }
    }
    if (max_dictsize == 0) {
        max_dictsize = cfgs[0].dictsize;
    }
    const uint32_t window_log = lz::engine::ZstdBackendModel::window_log_for_dict(
        max_dictsize, static_cast<uint32_t>(std::min<size_t>(filesize, parser_cfg.block_size)));
    const size_t out_bound =
        lz::engine::ZstdBackendModel::compress_bound(filesize, parser_cfg.block_size);
    if (out_bound == 0u) {
        std::fprintf(stderr, "Error: Zstd output buffer size overflow\n");
        return false;
    }
    std::vector<uint8_t> out(out_bound);

    Pipeline mf;
    mf.init_parser(buf, filesize, parser_cfg);
    if (!mf.model().init_stream(parser_cfg.block_size, window_log, parser_cfg.min_match_len,
                                static_cast<uint64_t>(filesize), out.data(), out.size())) {
        std::fprintf(stderr, "Error: Zstd encoder init failed: %s\n", mf.model().error_message());
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    init_layers<NumLayers>(mf, cfgs);
    lz::engine::find_matches_reference(mf);
    const size_t csize = mf.model().finish();
    const auto t1 = std::chrono::steady_clock::now();

    if (mf.model().has_error() || csize == 0) {
        std::fprintf(stderr, "Error: Zstd encoding failed: %s\n", mf.model().error_message());
        return false;
    }

    if (output_filename != nullptr) {
        std::ofstream ofs(output_filename, std::ios::binary);
        if (!ofs || !ofs.write(reinterpret_cast<const char*>(out.data()),
                               static_cast<std::streamsize>(csize))) {
            std::fprintf(stderr, "Error: failed to write output file '%s'\n", output_filename);
            return false;
        }
    }

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const lz::cli::MatchFinderStats* stats_ptrs[lz::cli::MAX_MF_LAYERS]{};
    collect_stats<NumLayers>(mf, stats_ptrs);

    lz::cli::print_report(filesize, elapsed, cfgs, stats_ptrs, NumLayers);
    lz::cli::print_parser_match_stats(mf);
    lz::cli::print_zstd_report(mf.model(), filesize, elapsed, parser_cfg.block_size,
                          window_log, parser_cfg.min_match_len, parser_cfg.max_match_len);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    lz::cli::Options opts;
    if (lz::cli::parse(argc, argv, opts) != lz::cli::ParseStatus::ok) {
        return EXIT_FAILURE;
    }

    std::vector<uint8_t> buf;
    size_t filesize = 0;
    if (!read_file(opts.filename, opts.max_overrun, buf, filesize)) {
        return EXIT_FAILURE;
    }

    if (!lz::cli::resolve(opts, filesize)) {
        return EXIT_FAILURE;
    }

    if (opts.asm_pass != 0u) {
        return lz::cli::run_asm_pipeline(buf.data(), filesize, buf.size() - filesize, opts)
                   ? EXIT_SUCCESS
                   : EXIT_FAILURE;
    }

    uint32_t min_len = std::numeric_limits<uint32_t>::max();
    uint32_t max_len = 0;
    for (size_t i = 0; i < opts.num_layers; ++i) {
        if (opts.layers[i].max_chain_len > 0) {
            min_len = std::min(min_len, opts.layers[i].min_match_len);
        }
        max_len = std::max(max_len, opts.layers[i].max_match_len);
    }
    if (min_len == std::numeric_limits<uint32_t>::max()) {
        min_len = opts.layers[0].min_match_len;
    }

    lz::engine::OptimalParserConfig parser_cfg;
    parser_cfg.min_match_len = min_len;
    parser_cfg.max_match_len = max_len;
    parser_cfg.block_size    = opts.optblock_bytes;
    parser_cfg.freq_divisor  = opts.freq_divisor;
    parser_cfg.overrun       = opts.max_overrun;

    using Parser = lz::engine::OptimalParser<lz::engine::DeflatePriceModel, lz::cli::ParserMatchStats>;
    using Hc1    = lz::engine::MatchFinder<Parser, lz::cli::MatchFinderStats>;
    using Hc2    = lz::engine::MatchFinder<Hc1, lz::cli::MatchFinderStats>;
    using Hc3    = lz::engine::MatchFinder<Hc2, lz::cli::MatchFinderStats>;
    using Bt1    = lz::engine::BinaryTreeMF<Parser, lz::cli::MatchFinderStats>;
    using Bt2    = lz::engine::BinaryTreeMF<Hc1, lz::cli::MatchFinderStats>;
    using Bt3    = lz::engine::BinaryTreeMF<Hc2, lz::cli::MatchFinderStats>;

#ifdef BULATLZ_ZSTD_BACKEND_REQUIRES_AVX2
    if (opts.zstd_codec && opts.output_filename != nullptr && !bulatlz_cpu_has_x86_64_v3()) {
        std::fprintf(stderr,
                     "Error: unsupported CPU ISA (Zstd -o output requires x86-64-v3 in MSVC ASM builds)\n");
        return EXIT_FAILURE;
    }
#endif

    lz::cli::print_run_header(opts.filename, filesize, opts.layers, opts.num_layers);

    const bool last_bt = opts.layers[opts.num_layers - 1].binary_tree;

    if (opts.zstd_codec) {
        if (opts.output_filename != nullptr) {
            using ZstdParser = lz::engine::OptimalParser<lz::engine::ZstdBackendModel, lz::cli::ParserMatchStats>;
            using ZstdHc1    = lz::engine::MatchFinder<ZstdParser, lz::cli::MatchFinderStats>;
            using ZstdHc2    = lz::engine::MatchFinder<ZstdHc1, lz::cli::MatchFinderStats>;
            using ZstdHc3    = lz::engine::MatchFinder<ZstdHc2, lz::cli::MatchFinderStats>;
            using ZstdBt1    = lz::engine::BinaryTreeMF<ZstdParser, lz::cli::MatchFinderStats>;
            using ZstdBt2    = lz::engine::BinaryTreeMF<ZstdHc1, lz::cli::MatchFinderStats>;
            using ZstdBt3    = lz::engine::BinaryTreeMF<ZstdHc2, lz::cli::MatchFinderStats>;

            bool ok = false;
            switch (opts.num_layers) {
                case 1:
                    ok = last_bt
                             ? run_zstd_pipeline<1, ZstdBt1>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                             : run_zstd_pipeline<1, ZstdHc1>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                    break;
                case 2:
                    ok = last_bt
                             ? run_zstd_pipeline<2, ZstdBt2>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                             : run_zstd_pipeline<2, ZstdHc2>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                    break;
                case 3:
                    ok = last_bt
                             ? run_zstd_pipeline<3, ZstdBt3>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                             : run_zstd_pipeline<3, ZstdHc3>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                    break;
                default:
                    return EXIT_FAILURE;
            }
            return ok ? EXIT_SUCCESS : EXIT_FAILURE;
        }

        using ZstdEstParser = lz::engine::OptimalParser<lz::engine::ZstdPriceModel, lz::cli::ParserMatchStats>;
        using ZstdEstHc1    = lz::engine::MatchFinder<ZstdEstParser, lz::cli::MatchFinderStats>;
        using ZstdEstHc2    = lz::engine::MatchFinder<ZstdEstHc1, lz::cli::MatchFinderStats>;
        using ZstdEstHc3    = lz::engine::MatchFinder<ZstdEstHc2, lz::cli::MatchFinderStats>;
        using ZstdEstBt1    = lz::engine::BinaryTreeMF<ZstdEstParser, lz::cli::MatchFinderStats>;
        using ZstdEstBt2    = lz::engine::BinaryTreeMF<ZstdEstHc1, lz::cli::MatchFinderStats>;
        using ZstdEstBt3    = lz::engine::BinaryTreeMF<ZstdEstHc2, lz::cli::MatchFinderStats>;

        constexpr const char* kZstdTitle = "Optimal Parser (Zstd)";
        switch (opts.num_layers) {
            case 1:
                if (last_bt) run_pipeline<1, ZstdEstBt1>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                else         run_pipeline<1, ZstdEstHc1>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                break;
            case 2:
                if (last_bt) run_pipeline<2, ZstdEstBt2>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                else         run_pipeline<2, ZstdEstHc2>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                break;
            case 3:
                if (last_bt) run_pipeline<3, ZstdEstBt3>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                else         run_pipeline<3, ZstdEstHc3>(buf.data(), filesize, opts.layers, parser_cfg, kZstdTitle);
                break;
            default:
                return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    if (opts.deflate_codec) {
        using DeflateParser = lz::engine::OptimalParser<lz::engine::DeflateBackendModel, lz::cli::ParserMatchStats>;
        using DeflateHc1    = lz::engine::MatchFinder<DeflateParser, lz::cli::MatchFinderStats>;
        using DeflateHc2    = lz::engine::MatchFinder<DeflateHc1, lz::cli::MatchFinderStats>;
        using DeflateHc3    = lz::engine::MatchFinder<DeflateHc2, lz::cli::MatchFinderStats>;
        using DeflateBt1    = lz::engine::BinaryTreeMF<DeflateParser, lz::cli::MatchFinderStats>;
        using DeflateBt2    = lz::engine::BinaryTreeMF<DeflateHc1, lz::cli::MatchFinderStats>;
        using DeflateBt3    = lz::engine::BinaryTreeMF<DeflateHc2, lz::cli::MatchFinderStats>;

        bool ok = false;
        switch (opts.num_layers) {
            case 1:
                ok = last_bt
                         ? run_deflate_pipeline<1, DeflateBt1>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                         : run_deflate_pipeline<1, DeflateHc1>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                break;
            case 2:
                ok = last_bt
                         ? run_deflate_pipeline<2, DeflateBt2>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                         : run_deflate_pipeline<2, DeflateHc2>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                break;
            case 3:
                ok = last_bt
                         ? run_deflate_pipeline<3, DeflateBt3>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename)
                         : run_deflate_pipeline<3, DeflateHc3>(buf.data(), filesize, opts.layers, parser_cfg, opts.output_filename);
                break;
            default:
                return EXIT_FAILURE;
        }
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    switch (opts.num_layers) {
        case 1:
            if (last_bt) run_pipeline<1, Bt1>(buf.data(), filesize, opts.layers, parser_cfg);
            else         run_pipeline<1, Hc1>(buf.data(), filesize, opts.layers, parser_cfg);
            break;
        case 2:
            if (last_bt) run_pipeline<2, Bt2>(buf.data(), filesize, opts.layers, parser_cfg);
            else         run_pipeline<2, Hc2>(buf.data(), filesize, opts.layers, parser_cfg);
            break;
        case 3:
            if (last_bt) run_pipeline<3, Bt3>(buf.data(), filesize, opts.layers, parser_cfg);
            else         run_pipeline<3, Hc3>(buf.data(), filesize, opts.layers, parser_cfg);
            break;
        default:
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
