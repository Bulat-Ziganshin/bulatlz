// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin
//
// Unit, frame-assembly round-trip, and E2E tests for blz multi-threading (-T / --threads / -b).
// Test index:
//   - test_mt_option_parsing                    : -T[#], --threads, --single-thread, --auto-threads, --jobsize, --zstd=ovlog/overlap/job
//   - test_core_detection_and_thread_resolution : detect_cpu_cores (physical/logical), resolve_threads precedence, BLZ_NBTHREADS & clamping
//   - test_mt_job_sizing_and_overlap            : auto max(2 MiB, 4*dict), overlapLog 0..9, exact overlap, dict=1, N=4/N=5 span validation
//   - test_thread_pool_execution                : ThreadPool reuse across 1/2/4/8 workers, active_workers cap, work-stealing, exceptions
//   - test_mt_bench_frame_assembly_roundtrip    : parallel BenchLevelJobs -> Zstd single frame (-C off/on) & raw DEFLATE round-trip + overlap proof
//   - test_cli_mt_e2e                           : blz subprocess -b -T determinism, -C +4B, ovlog, -B parity, BLZ_NBTHREADS, MT compress

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <bulatlz.hpp>

#include "bench.hpp"
#include "io.hpp"
#include "levels.hpp"
#include "mt.hpp"
#include "options.hpp"
#include "sys_cpu.hpp"
#include "test_blz_cli_helpers.hpp"

namespace {

using namespace blz_test;

bool parse_vec(const std::vector<std::string>& args, blz::cli::Options& opts, std::string& err) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1u);
    argv.push_back("blz");
    for (const std::string& s : args) {
        argv.push_back(s.c_str());
    }
    return blz::cli::parse_args(static_cast<int>(argv.size()), argv.data(), opts, err);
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

// Build compressible payload with long identical segments > 32 KiB apart so
// inter-job overlap produces strictly smaller compressed output than 0 overlap.
std::vector<uint8_t> make_cross_job_payload(size_t total_size) {
    std::vector<uint8_t> base = make_text_like(total_size, 202612u);
    const size_t         seg  = 14000u;
    std::vector<uint8_t> uniq(seg);
    XorShift64           rng(777777u);
    for (size_t i = 0u; i < seg; ++i) {
        uniq[i] = static_cast<uint8_t>('A' + (rng.next() % 26u));
    }
    // Stamp identical high-entropy segments spaced every 32 KiB (crossing 32 KiB job boundaries).
    for (size_t off = 10000u; off + seg <= base.size(); off += 32768u) {
        std::memcpy(base.data() + off, uniq.data(), seg);
    }
    return base;
}

void test_mt_option_parsing() {
    blz::cli::Options opts;
    std::string       err;

    // Bare -T means auto (0) and does not consume following filename or cluster flags
    assert(parse_vec({"-b", "-T", "sample.txt"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark);
    assert(opts.has_threads && opts.threads == 0u);
    assert(opts.input_paths.size() == 1u && opts.input_paths[0] == "sample.txt");

    assert(parse_vec({"-b", "-T"}, opts, err));
    assert(opts.has_threads && opts.threads == 0u && opts.input_paths.empty());

    assert(parse_vec({"-Tb8", "sample.txt"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.level == 8);
    assert(opts.has_threads && opts.threads == 0u);

    assert(parse_vec({"-b8T", "sample.txt"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.level == 8);
    assert(opts.has_threads && opts.threads == 0u);

    assert(parse_vec({"-T4b8", "sample.txt"}, opts, err));
    assert(opts.action == blz::cli::Action::benchmark && opts.level == 8);
    assert(opts.has_threads && opts.threads == 4u);

    assert(parse_vec({"-T0", "sample.txt"}, opts, err));
    assert(opts.action == blz::cli::Action::compress && opts.has_threads && opts.threads == 0u);

    assert(parse_vec({"-T1", "sample.txt"}, opts, err));
    assert(opts.has_threads && opts.threads == 1u);

    assert(parse_vec({"-T16", "sample.txt"}, opts, err));
    assert(opts.has_threads && opts.threads == 16u);

    assert(parse_vec({"--threads=0", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 0u);
    assert(parse_vec({"--threads=4", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 4u);
    assert(parse_vec({"--threads", "6", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 6u);

    // Last-flag-wins across -T, --threads, --single-thread
    assert(parse_vec({"-T4", "--single-thread", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 1u);
    assert(parse_vec({"--single-thread", "-T4", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 4u);
    assert(parse_vec({"--threads=8", "-T", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 0u);
    assert(parse_vec({"-T", "--threads", "2", "f"}, opts, err));
    assert(opts.has_threads && opts.threads == 2u);

    // --auto-threads (default physical; both = and space forms; case-insensitive)
    assert(parse_vec({"-b"}, opts, err));
    assert(opts.auto_threads == blz::cli::AutoThreads::physical);
    assert(parse_vec({"--auto-threads=logical", "-T0"}, opts, err));
    assert(opts.auto_threads == blz::cli::AutoThreads::logical);
    assert(parse_vec({"--auto-threads=LOGICAL", "--auto-threads", "Physical"}, opts, err));
    assert(opts.auto_threads == blz::cli::AutoThreads::physical);
    assert(parse_vec({"--auto-threads", "logical"}, opts, err));
    assert(opts.auto_threads == blz::cli::AutoThreads::logical);

    // --jobsize (suffixes, 0 = auto, space & = forms)
    assert(parse_vec({"--jobsize=0", "f"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == 0u);
    assert(parse_vec({"--jobsize", "32", "f"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == 32u);
    assert(parse_vec({"--jobsize=64k", "f"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == 65536u);
    assert(parse_vec({"--jobsize=4m", "f"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == (4ULL << 20));
    assert(parse_vec({"--jobsize=22^", "f"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == (4ULL << 20));

    // --zstd= / --blz= MT keys (overlapLog/ovlog, overlap, jobSize/job, last-wins)
    assert(parse_vec({"--zstd=overlapLog=7,jobSize=4m"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::log_scale);
    assert(opts.overrides.overlap_log == 7u);
    assert(opts.overrides.has_job_size && opts.overrides.job_size == (4ULL << 20));

    assert(parse_vec({"--blz=ovlog=1"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::log_scale && opts.overrides.overlap_log == 1u);

    assert(parse_vec({"--zstd=ovlog=6,ovlog=0"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::auto_full && opts.overrides.overlap_log == 0u);

    assert(parse_vec({"--zstd=ovlog=6,overlap=1m"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::exact_bytes);
    assert(opts.overrides.overlap_bytes == (1ULL << 20));

    assert(parse_vec({"--zstd=overlap=0"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::exact_bytes);
    assert(opts.overrides.overlap_bytes == 0u);

    assert(parse_vec({"--zstd=overlap=1m,ovlog=8"}, opts, err));
    assert(opts.overrides.overlap_mode == blz::cli::OverlapMode::log_scale && opts.overrides.overlap_log == 8u);

    assert(parse_vec({"--jobsize=4m", "--zstd=job=2m"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == (2ULL << 20));

    assert(parse_vec({"--zstd=jobSize=4m", "--jobsize=2m"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == (2ULL << 20));

    assert(parse_vec({"--zstd=job=0"}, opts, err));
    assert(opts.overrides.has_job_size && opts.overrides.job_size == 0u);

    // Invalid MT options
    const std::vector<std::vector<std::string>> bad_mt_cases = {
        {"--threads"},
        {"--threads="},
        {"--threads=abc"},
        {"--threads=-1"},
        {"-T9999999999999999999999999999"},
        {"-Tabc"},
        {"--auto-threads"},
        {"--auto-threads="},
        {"--auto-threads=hyper"},
        {"--auto-threads", "auto"},
        {"--jobsize"},
        {"--jobsize="},
        {"--jobsize=1"},
        {"--jobsize=31"},
        {"--jobsize=4g"},
        {"--jobsize=abc"},
        {"--zstd=overlapLog=10"},
        {"--zstd=ovlog=99"},
        {"--zstd=ovlog=abc"},
        {"--zstd=overlap=abc"},
        {"--zstd=jobSize=31"},
        {"--zstd=job=4g"},
        {"--zstd=job=abc"},
    };
    for (const auto& args : bad_mt_cases) {
        assert(!parse_vec(args, opts, err));
        assert(!err.empty());
    }
}

void test_core_detection_and_thread_resolution() {
    const uint32_t phys = blz::cli::detect_cpu_cores(blz::cli::AutoThreads::physical);
    const uint32_t logi = blz::cli::detect_cpu_cores(blz::cli::AutoThreads::logical);
    assert(phys >= 1u && phys <= blz::cli::kMaxThreads);
    assert(logi >= 1u && logi <= blz::cli::kMaxThreads);
    assert(phys <= logi);

    // Default: 1 thread when neither CLI nor env is set
    {
        const auto r = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::physical, nullptr);
        assert(r.count == 1u && !r.from_auto && !r.from_env && !r.clamped && r.warning.empty());

        const auto r_empty = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::physical, "");
        assert(r_empty.count == 1u && !r_empty.from_env && r_empty.warning.empty());
    }

    // Explicit CLI thread counts (fixed, auto 0, and clamping > kMaxThreads)
    {
        const auto r4 = blz::cli::resolve_threads(true, 4u, blz::cli::AutoThreads::physical, nullptr);
        assert(r4.count == 4u && !r4.from_auto && !r4.from_env && !r4.clamped && r4.warning.empty());

        const auto r_phys = blz::cli::resolve_threads(true, 0u, blz::cli::AutoThreads::physical, nullptr);
        assert(r_phys.count == phys && r_phys.from_auto && !r_phys.from_env && r_phys.warning.empty());

        const auto r_logi = blz::cli::resolve_threads(true, 0u, blz::cli::AutoThreads::logical, nullptr);
        assert(r_logi.count == logi && r_logi.from_auto && !r_logi.from_env && r_logi.warning.empty());

        const auto r_max = blz::cli::resolve_threads(
            true, blz::cli::kMaxThreads, blz::cli::AutoThreads::physical, nullptr);
        assert(r_max.count == blz::cli::kMaxThreads && !r_max.clamped && r_max.warning.empty());

        const auto r_clamp = blz::cli::resolve_threads(
            true, static_cast<uint64_t>(blz::cli::kMaxThreads) + 50u,
            blz::cli::AutoThreads::physical, nullptr);
        assert(r_clamp.count == blz::cli::kMaxThreads && r_clamp.clamped && !r_clamp.warning.empty());
    }

    // BLZ_NBTHREADS env var (valid, 0=auto, clamped, invalid, overflow)
    {
        const auto r_env = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::physical, "4");
        assert(r_env.count == 4u && r_env.from_env && !r_env.from_auto && r_env.warning.empty());

        const auto r_env0 = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::logical, "0");
        assert(r_env0.count == logi && r_env0.from_env && r_env0.from_auto && r_env0.warning.empty());

        const auto r_env_big = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::physical, "99999");
        assert(r_env_big.count == blz::cli::kMaxThreads && r_env_big.from_env
               && r_env_big.clamped && !r_env_big.warning.empty());

        for (const char* bad : {"abc", "-1", "4x", " 4", "999999999999999999999999999999"}) {
            const auto r_bad = blz::cli::resolve_threads(false, 1u, blz::cli::AutoThreads::physical, bad);
            assert(r_bad.count == 1u && !r_bad.from_env && !r_bad.warning.empty());
            assert(r_bad.warning.find("BLZ_NBTHREADS") != std::string::npos);
        }
    }

    // Precedence: explicit CLI always beats BLZ_NBTHREADS (and ignores invalid env)
    {
        const auto r_override = blz::cli::resolve_threads(true, 1u, blz::cli::AutoThreads::physical, "8");
        assert(r_override.count == 1u && !r_override.from_env && r_override.warning.empty());

        const auto r_ignore_bad = blz::cli::resolve_threads(true, 2u, blz::cli::AutoThreads::physical, "bogus");
        assert(r_ignore_bad.count == 2u && !r_ignore_bad.from_env && r_ignore_bad.warning.empty());
    }

    // Mode-aware default_auto = true (file compression & --show-default-cparams):
    // omits CLI and env -> auto-detected cores; invalid BLZ_NBTHREADS warns and falls back to auto.
    {
        const auto r_auto_p = blz::cli::resolve_threads(
            false, 1u, blz::cli::AutoThreads::physical, nullptr, true);
        assert(r_auto_p.count == phys && r_auto_p.from_auto && !r_auto_p.from_env
               && r_auto_p.warning.empty());

        const auto r_auto_l = blz::cli::resolve_threads(
            false, 1u, blz::cli::AutoThreads::logical, "", true);
        assert(r_auto_l.count == logi && r_auto_l.from_auto && !r_auto_l.from_env
               && r_auto_l.warning.empty());

        const auto r_auto_bad = blz::cli::resolve_threads(
            false, 1u, blz::cli::AutoThreads::physical, "bogus", true);
        assert(r_auto_bad.count == phys && r_auto_bad.from_auto && !r_auto_bad.from_env
               && r_auto_bad.warning.find("BLZ_NBTHREADS") != std::string::npos);

        const auto r_auto_env = blz::cli::resolve_threads(
            false, 1u, blz::cli::AutoThreads::physical, "3", true);
        assert(r_auto_env.count == 3u && r_auto_env.from_env && !r_auto_env.from_auto
               && r_auto_env.warning.empty());

        const auto r_auto_cli1 = blz::cli::resolve_threads(
            true, 1u, blz::cli::AutoThreads::physical, "4", true);
        assert(r_auto_cli1.count == 1u && !r_auto_cli1.from_auto && !r_auto_cli1.from_env
               && r_auto_cli1.warning.empty());
    }
}

void test_mt_job_sizing_and_overlap() {
    blz::cli::ParamOverrides empty_ov{};
    bulatlz::Params          p{};
    blz::cli::MtJobConfig    cfg{};
    std::string              err;

    // Zstd -8: dict=2 MiB -> auto job=8 MiB, overlap=2 MiB
    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, empty_ov, 100000000ULL, true, p, err));
    assert(blz::cli::resolve_mt_job_params(p, empty_ov, cfg, err));
    assert(cfg.job_size == (8ULL << 20) && cfg.overlap == (2ULL << 20));

    // Zstd -9..-15: dict=4 MiB -> auto job=16 MiB, overlap=4 MiB
    for (int lvl = 9; lvl <= 15; ++lvl) {
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, lvl, empty_ov, 100000000ULL, true, p, err));
        assert(blz::cli::resolve_mt_job_params(p, empty_ov, cfg, err));
        assert(cfg.job_size == (16ULL << 20) && cfg.overlap == (4ULL << 20));
    }

    // DEFLATE -8..-15: dict=32 KiB -> auto job=2 MiB floor, overlap=32 KiB
    for (int lvl = 8; lvl <= 15; ++lvl) {
        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, lvl, empty_ov, 1000000ULL, true, p, err));
        assert(blz::cli::resolve_mt_job_params(p, empty_ov, cfg, err));
        assert(cfg.job_size == (2ULL << 20) && cfg.overlap == 32768u);
    }

    // Huge 1 GiB Zstd dictionary (N=5): auto job_size = min(4 GiB, max_span - 1 GiB) < 3 GiB
    {
        blz::cli::ParamOverrides big_d{};
        big_d.has_dict   = true;
        big_d.dict_bytes = uint64_t{1} << 30;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, big_d, 0u, false, p, err));
        assert(blz::cli::resolve_mt_job_params(p, big_d, cfg, err));
        const uint64_t max_span = blz::cli::max_input_size_for_params(p);
        assert(cfg.overlap == (uint64_t{1} << 30));
        assert(cfg.job_size == max_span - cfg.overlap);
        assert(cfg.job_size + cfg.overlap == max_span);
    }

    // overlapLog 1..9 & auto_full on 4 MiB dict
    assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 100000000ULL, true, p, err));
    {
        blz::cli::ParamOverrides ov{};
        ov.overlap_mode = blz::cli::OverlapMode::log_scale;
        ov.overlap_log  = 1u;
        assert(blz::cli::resolve_mt_job_params(p, ov, cfg, err));
        assert(cfg.overlap == 0u);

        for (uint32_t lg = 2u; lg <= 9u; ++lg) {
            ov.overlap_log = lg;
            assert(blz::cli::resolve_mt_job_params(p, ov, cfg, err));
            assert(cfg.overlap == ((uint64_t{4} << 20) >> (9u - lg)));
        }
    }

    // exact_bytes overlap: 0, partial, and > dict_size (clamped to dict_size)
    {
        blz::cli::ParamOverrides ov{};
        ov.overlap_mode  = blz::cli::OverlapMode::exact_bytes;
        ov.overlap_bytes = 0u;
        assert(blz::cli::resolve_mt_job_params(p, ov, cfg, err) && cfg.overlap == 0u);

        ov.overlap_bytes = 512ULL << 10;
        assert(blz::cli::resolve_mt_job_params(p, ov, cfg, err) && cfg.overlap == (512ULL << 10));

        ov.overlap_bytes = 16ULL << 20;
        assert(blz::cli::resolve_mt_job_params(p, ov, cfg, err) && cfg.overlap == (4ULL << 20));
    }

    // dict_size == 1 (tiny/empty downsized): overlap forced to 0
    {
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, empty_ov, 0u, true, p, err));
        assert(p.dict_size == 1u);
        assert(blz::cli::resolve_mt_job_params(p, empty_ov, cfg, err));
        assert(cfg.overlap == 0u && cfg.job_size == (2ULL << 20));
    }

    // Explicit job_size validation & N=4 2 GiB span rejection
    {
        blz::cli::ParamOverrides ov{};
        ov.has_job_size = true;
        ov.job_size     = 2ULL << 30; // 2 GiB

        assert(blz::cli::resolve_params(BULATLZ_CODEC_DEFLATE, 15, ov, 0u, false, p, err));
        // 2 GiB + 32 KiB overlap > 2 GiB + 32 B N=4 limit -> must reject cleanly
        assert(!blz::cli::resolve_mt_job_params(p, ov, cfg, err));
        assert(err.find("2 GiB") != std::string::npos);

        // N=4 with 2 GiB Zstd dict and 1 MiB job -> rejected cleanly
        blz::cli::ParamOverrides n4_2g{};
        n4_2g.has_dict      = true;
        n4_2g.dict_bytes    = uint64_t{1} << 31;
        n4_2g.has_min_match = true;
        n4_2g.min_match_len = 4u;
        n4_2g.has_job_size  = true;
        n4_2g.job_size      = 1ULL << 20;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 15, n4_2g, 0u, false, p, err));
        assert(!blz::cli::resolve_mt_job_params(p, n4_2g, cfg, err));

        // Explicit job_size below kMinUserJobSize rejected
        blz::cli::ParamOverrides tiny_j{};
        tiny_j.has_job_size = true;
        tiny_j.job_size     = 16u;
        assert(blz::cli::resolve_params(BULATLZ_CODEC_ZSTD, 8, tiny_j, 0u, false, p, err));
        assert(!blz::cli::resolve_mt_job_params(p, tiny_j, cfg, err));
    }
}

void test_thread_pool_execution() {
    // 1. Repeated rounds across pool sizes {1, 2, 4, 8}
    for (uint32_t pool_sz : {1u, 2u, 4u, 8u}) {
        blz::cli::ThreadPool pool(pool_sz);
        assert(pool.size() == pool_sz);

        for (uint32_t round = 0u; round < 32u; ++round) {
            constexpr size_t       kTasks = 128u;
            std::atomic<size_t>    next{0u};
            std::vector<uint32_t>  seen(kTasks, 0u);
            std::vector<uint32_t>  worker_hits(pool_sz, 0u);

            pool.run_parallel(
                [&](uint32_t wid) {
                    assert(wid < pool_sz);
                    ++worker_hits[wid];
                    for (;;) {
                        const size_t tid = next.fetch_add(1u, std::memory_order_relaxed);
                        if (tid >= kTasks) {
                            break;
                        }
                        seen[tid] += 1u;
                    }
                },
                pool_sz);

            for (size_t t = 0u; t < kTasks; ++t) {
                assert(seen[t] == 1u);
            }
            for (uint32_t w = 0u; w < pool_sz; ++w) {
                assert(worker_hits[w] == 1u);
            }
        }
    }

    // 2. active_workers capping: workers >= active_workers must never run
    {
        blz::cli::ThreadPool pool(8u);
        for (uint32_t active : {1u, 2u, 3u, 8u, 2u, 5u, 1u, 8u}) {
            std::vector<uint32_t> hits(8u, 0u);
            pool.run_parallel(
                [&](uint32_t wid) {
                    assert(wid < active);
                    ++hits[wid];
                },
                active);
            for (uint32_t w = 0u; w < 8u; ++w) {
                assert(hits[w] == (w < active ? 1u : 0u));
            }
        }
    }

    // 3. Exception propagation from main worker (0) and background worker (2), pool stays reusable
    {
        blz::cli::ThreadPool pool(4u);

        bool caught_main = false;
        try {
            pool.run_parallel(
                [](uint32_t wid) {
                    if (wid == 0u) {
                        throw std::runtime_error("main worker error");
                    }
                },
                4u);
        } catch (const std::runtime_error& e) {
            caught_main = (std::string(e.what()) == "main worker error");
        }
        assert(caught_main);

        bool caught_bg = false;
        try {
            pool.run_parallel(
                [](uint32_t wid) {
                    if (wid == 2u) {
                        throw std::runtime_error("bg worker error");
                    }
                },
                4u);
        } catch (const std::runtime_error& e) {
            caught_bg = (std::string(e.what()) == "bg worker error");
        }
        assert(caught_bg);

        // Pool must still execute cleanly after exceptions
        std::atomic<uint32_t> ok_sum{0u};
        pool.run_parallel([&](uint32_t wid) { ok_sum.fetch_add(wid + 1u); }, 4u);
        assert(ok_sum.load() == 10u);
    }
}

void test_mt_bench_frame_assembly_roundtrip() {
    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    const std::vector<uint8_t> raw = make_cross_job_payload(200000u);

    auto run_and_assemble = [&](bulatlz::Codec        codec,
                                bool                  checksum,
                                blz::cli::OverlapMode ov_mode,
                                uint32_t              ov_log,
                                size_t&               out_reported_csize) -> std::vector<uint8_t> {
        blz::cli::Options opts;
        opts.action                  = blz::cli::Action::benchmark;
        opts.codec                   = codec;
        opts.level                   = 8;
        opts.has_level               = true;
        opts.overrides.has_job_size  = true;
        opts.overrides.job_size      = 32768u;
        opts.overrides.overlap_mode  = ov_mode;
        opts.overrides.overlap_log   = ov_log;
        opts.overrides.checksum      = checksum ? blz::cli::ChecksumMode::enabled
                                                : blz::cli::ChecksumMode::disabled;
        if (codec == BULATLZ_CODEC_ZSTD) {
            opts.overrides.has_dict   = true;
            opts.overrides.dict_bytes = 65536u;
        }

        bulatlz::Params params{};
        std::string     err;
        assert(blz::cli::resolve_params(codec, opts.level, opts.overrides,
                                        raw.size(), true, params, err, false));

        blz::cli::RawBuffer buf;
        buf.resize_discard(raw.size());
        std::memcpy(buf.data(), raw.data(), raw.size());

        blz::cli::BenchWorkload wl;
        wl.display_name = "roundtrip";
        wl.total_size   = raw.size();
        wl.chunks.push_back({buf.data(), raw.size()});

        blz::cli::BenchLevelEntry             entry(opts.level, std::vector<bulatlz::Params>{params});
        blz::cli::bench_detail::BenchLevelJobs lj;
        assert(blz::cli::bench_detail::build_level_jobs(opts, wl, entry, 4u, false, lj, err));
        assert(lj.used_overlap_split);
        assert(lj.jobs.size() == 7u); // ceil(200000 / 32768)

        constexpr uint32_t                kWorkers = 4u;
        blz::cli::ThreadPool              pool(kWorkers);
        std::vector<bulatlz::Compressor>  comps(kWorkers);
        for (uint32_t w = 0u; w < kWorkers; ++w) {
            assert(comps[w].valid());
            assert(comps[w].prepare(params, lj.max_job_src) == BULATLZ_OK);
        }

        std::vector<std::vector<uint8_t>> job_out(lj.jobs.size());
        std::atomic<size_t>               next{0u};
        std::atomic<bool>                 failed{false};

        pool.run_parallel(
            [&](uint32_t wid) {
                for (;;) {
                    const size_t idx = next.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= lj.jobs.size()) {
                        break;
                    }
                    const size_t             jidx = lj.dispatch_order[idx];
                    const blz::cli::bench_detail::BenchJob& job = lj.jobs[jidx];
                    std::vector<uint8_t>     dst(lj.max_job_bound);
                    size_t                   out_sz = 0u;
                    std::string              jerr;
                    if (!blz::cli::bench_detail::execute_bench_job(
                            comps[wid], params, job, dst.data(), dst.size(), out_sz, jerr)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    dst.resize(out_sz);
                    job_out[jidx] = std::move(dst);
                }
            },
            kWorkers);
        assert(!failed.load());

        std::vector<uint8_t> assembled;
        uint64_t             sum_jobs = 0u;
        if (codec == BULATLZ_CODEC_ZSTD) {
            uint8_t hdr[BULATLZ_ZSTD_FRAME_HEADER_MAX];
            size_t  hdr_sz = 0u;
            assert(bulatlz::zstd_write_frame_header(params, raw.size(), hdr, sizeof(hdr), hdr_sz)
                   == BULATLZ_OK);
            assembled.insert(assembled.end(), hdr, hdr + hdr_sz);
        }
        for (const auto& jo : job_out) {
            sum_jobs += jo.size();
            assembled.insert(assembled.end(), jo.begin(), jo.end());
        }
        if (codec == BULATLZ_CODEC_ZSTD && checksum) {
            assert(lj.checksum_tasks.size() == 1u);
            bulatlz::Xxh64 hasher;
            hasher.update(raw.data(), raw.size());
            uint8_t trailer[BULATLZ_ZSTD_CHECKSUM_SIZE];
            hasher.write_zstd_checksum(trailer);
            assembled.insert(assembled.end(), trailer, trailer + sizeof(trailer));
        } else {
            assert(lj.checksum_tasks.empty());
        }

        out_reported_csize = static_cast<size_t>(lj.fixed_overhead_bytes + sum_jobs);
        assert(assembled.size() == out_reported_csize);
        return assembled;
    };

    // Zstandard: no-check full overlap, check full overlap, no-check zero overlap
    size_t sz_z_nock = 0u;
    size_t sz_z_ck   = 0u;
    size_t sz_z_noov = 0u;

    const std::vector<uint8_t> z_nock = run_and_assemble(
        BULATLZ_CODEC_ZSTD, false, blz::cli::OverlapMode::auto_full, 0u, sz_z_nock);
    const std::vector<uint8_t> z_ck = run_and_assemble(
        BULATLZ_CODEC_ZSTD, true, blz::cli::OverlapMode::auto_full, 0u, sz_z_ck);
    const std::vector<uint8_t> z_noov = run_and_assemble(
        BULATLZ_CODEC_ZSTD, false, blz::cli::OverlapMode::log_scale, 1u, sz_z_noov);

    assert(sz_z_ck == sz_z_nock + 4u);
    assert(sz_z_nock < sz_z_noov);

#ifdef BULATLZ_HAS_LIBZSTD_DECODER
    verify_zstd_single_frame(z_nock, raw);
    verify_zstd_single_frame(z_ck, raw);
    verify_zstd_single_frame(z_noov, raw);

    // Flipping checksum byte in z_ck must fail decompression
    std::vector<uint8_t> bad_ck = z_ck;
    bad_ck.back() ^= 0x01u;
    std::vector<uint8_t> dec(raw.size() + 64u);
    assert(ZSTD_isError(ZSTD_decompress(dec.data(), dec.size(), bad_ck.data(), bad_ck.size())));
#endif

    // DEFLATE: full 32 KiB overlap vs 0 overlap
    size_t sz_d_full = 0u;
    size_t sz_d_noov = 0u;
    const std::vector<uint8_t> d_full = run_and_assemble(
        BULATLZ_CODEC_DEFLATE, false, blz::cli::OverlapMode::auto_full, 0u, sz_d_full);
    const std::vector<uint8_t> d_noov = run_and_assemble(
        BULATLZ_CODEC_DEFLATE, false, blz::cli::OverlapMode::log_scale, 1u, sz_d_noov);

    assert(sz_d_full < sz_d_noov);
#ifdef BULATLZ_HAS_ZLIB
    verify_deflate_raw(d_full, raw);
    verify_deflate_raw(d_noov, raw);
#endif

    // build_level_jobs() matches mt_stream.hpp single-shot vs overlapping-MT threshold at kMaxMtSingleShotSplit
    {
        const size_t         ch_sz = (size_t{2} << 20) + (size_t{512} << 10); // 2.5 MiB > auto 2 MiB job_size
        std::vector<uint8_t> dummy(ch_sz, 0u);
        blz::cli::Options    sopts;
        sopts.action               = blz::cli::Action::benchmark;
        sopts.codec                = BULATLZ_CODEC_ZSTD;
        sopts.level                = 8;
        sopts.has_level            = true;
        sopts.has_split            = true;
        sopts.overrides.has_dict   = true;
        sopts.overrides.dict_bytes = size_t{512} << 10; // auto job_size = 2 MiB

        bulatlz::Params sp{};
        std::string     serr;
        assert(blz::cli::resolve_params(sopts.codec, sopts.level, sopts.overrides, ch_sz, true, sp, serr, false));
        blz::cli::BenchWorkload swl;
        swl.display_name = "split_thresh";
        swl.total_size   = ch_sz;
        swl.chunks.push_back({dummy.data(), ch_sz});
        blz::cli::BenchLevelEntry              sentry(sopts.level, std::vector<bulatlz::Params>{sp});
        blz::cli::bench_detail::BenchLevelJobs slj;
        constexpr uint64_t                     kThresh = uint64_t{2} << 20; // 2 MiB override

        // split_size <= threshold without smaller --jobsize -> single-shot (1 job)
        sopts.split_size = kThresh;
        assert(blz::cli::bench_detail::build_level_jobs(sopts, swl, sentry, 4u, true, slj, serr, kThresh));
        assert(!slj.used_overlap_split && slj.jobs.size() == 1u);

        // split_size > threshold -> overlapping MT split (2 jobs: 2 MiB + 512 KiB)
        sopts.split_size = kThresh + (uint64_t{64} << 10);
        assert(blz::cli::bench_detail::build_level_jobs(sopts, swl, sentry, 4u, true, slj, serr, kThresh));
        assert(slj.used_overlap_split && slj.jobs.size() == 2u);

        // split_size <= threshold with explicit smaller --jobsize -> overlapping MT split (3 jobs)
        sopts.split_size             = kThresh;
        sopts.overrides.has_job_size = true;
        sopts.overrides.job_size     = uint64_t{1} << 20;
        assert(blz::cli::bench_detail::build_level_jobs(sopts, swl, sentry, 4u, true, slj, serr, kThresh));
        assert(slj.used_overlap_split && slj.jobs.size() == 3u);

        // split_size <= threshold with explicit --jobsize >= split_size -> single-shot (1 job)
        sopts.overrides.job_size = uint64_t{4} << 20;
        assert(blz::cli::bench_detail::build_level_jobs(sopts, swl, sentry, 4u, true, slj, serr, kThresh));
        assert(!slj.used_overlap_split && slj.jobs.size() == 1u);
    }
}

void test_cli_mt_e2e(const fs::path& blz_exe) {
    TempDirGuard               tmp("bulatlz-test-blz-mt-");
    const fs::path&            tmp_dir     = tmp.dir;
    const fs::path             sample_path = tmp_dir / "mt_sample.txt";
    const std::vector<uint8_t> sample_data = make_cross_job_payload(200000u);
    write_bytes(sample_path, sample_data);

    // 1. ISA-independent help & --show-default-cparams MT output + validation
    {
        const CmdResult h = run_blz(blz_exe, tmp_dir, {"-h"});
        assert(h.exit_code == 0 && h.stdout_text().find("-T") != std::string::npos);

        const CmdResult H = run_blz(blz_exe, tmp_dir, {"-H"});
        assert(H.exit_code == 0);
        assert(H.stdout_text().find("--auto-threads=") != std::string::npos);
        assert(H.stdout_text().find("--jobsize=") != std::string::npos);
        assert(H.stdout_text().find("overlapLog=") != std::string::npos);
        assert(H.stdout_text().find("BLZ_NBTHREADS") != std::string::npos);

        const CmdResult cp0 = run_blz(blz_exe, tmp_dir, {"-T0", "--show-default-cparams"});
        assert(cp0.exit_code == 0);
        assert(cp0.stdout_text().find("threads") != std::string::npos);
        assert(cp0.stdout_text().find("auto: physical cores") != std::string::npos);
        assert(cp0.stdout_text().find("job_size") != std::string::npos);
        assert(cp0.stdout_text().find("overlap") != std::string::npos);

        const CmdResult cp_log = run_blz(
            blz_exe, tmp_dir, {"-T0", "--auto-threads=logical", "--show-default-cparams"});
        assert(cp_log.exit_code == 0);
        assert(cp_log.stdout_text().find("auto: logical cores") != std::string::npos);

        const CmdResult cp_ov = run_blz(
            blz_exe, tmp_dir, {"-T4", "--jobsize=8m", "--zstd=ovlog=8", "--show-default-cparams"});
        assert(cp_ov.exit_code == 0);
        assert(cp_ov.stdout_text().find("threads        : 4") != std::string::npos);
        assert(cp_ov.stdout_text().find("8 MiB") != std::string::npos);
        assert(cp_ov.stdout_text().find("2 MiB") != std::string::npos);

        const CmdResult bad_auto = run_blz(blz_exe, tmp_dir, {"--auto-threads=invalid", "--show-default-cparams"});
        assert(bad_auto.exit_code != 0);

        const CmdResult bad_job = run_blz(
            blz_exe, tmp_dir, {"--deflate", "--jobsize=2g", "--show-default-cparams"});
        assert(bad_job.exit_code != 0 && bad_job.stderr_text.find("2 GiB") != std::string::npos);

        {
            ScopedEnvVar env3("BLZ_NBTHREADS", "3");
            const CmdResult cp_env = run_blz(blz_exe, tmp_dir, {"--show-default-cparams"});
            assert(cp_env.exit_code == 0);
            assert(cp_env.stdout_text().find("threads        : 3 (from BLZ_NBTHREADS)") != std::string::npos);
        }
    }

    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        return;
    }

    // 2. Zstd -b MT determinism across thread counts, -C +4 B delta, and overlapLog effect
    {
        const CmdResult r_t4 = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "--jobsize=32k", "-v", sample_path.string()});
        assert(r_t4.exit_code == 0);
        assert(r_t4.stderr_text.find("Note: benchmarking with 4 threads") != std::string::npos);
        assert(r_t4.stderr_text.find("job=32 KiB") != std::string::npos);
        assert(r_t4.stderr_text.find("job(s)") != std::string::npos);

        const CmdResult r_t2 = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T2", "--jobsize=32k", sample_path.string()});
        assert(r_t2.exit_code == 0);

        const CmdResult r_t4_ck = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-C", "--jobsize=32k", sample_path.string()});
        assert(r_t4_ck.exit_code == 0);

        const CmdResult r_t4_ov1 = run_blz(
            blz_exe, tmp_dir,
            {"-b8", "-i0", "-T4", "--jobsize=32k", "--zstd=ovlog=1", sample_path.string()});
        assert(r_t4_ov1.exit_code == 0);

        const uint64_t c_t4     = parse_bench_csize(r_t4.stdout_text());
        const uint64_t c_t2     = parse_bench_csize(r_t2.stdout_text());
        const uint64_t c_t4_ck  = parse_bench_csize(r_t4_ck.stdout_text());
        const uint64_t c_t4_ov1 = parse_bench_csize(r_t4_ov1.stdout_text());

        assert(c_t4 == c_t2);
        assert(c_t4_ck == c_t4 + 4u);
        assert(c_t4_ov1 > c_t4);
    }

    // 3. -B independent chunk parity between -T4 and -T1 (Zstd & DEFLATE)
    {
        const CmdResult r_z1 = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T1", "-B64k", sample_path.string()});
        const CmdResult r_z4 = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-B64k", sample_path.string()});
        assert(r_z1.exit_code == 0 && r_z4.exit_code == 0);
        assert(parse_bench_csize(r_z4.stdout_text()) == parse_bench_csize(r_z1.stdout_text()));

        const CmdResult r_d1 = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-T1", "-B64k", sample_path.string()});
        const CmdResult r_d4 = run_blz(
            blz_exe, tmp_dir, {"--deflate", "-b8", "-i0", "-T4", "-B64k", sample_path.string()});
        assert(r_d1.exit_code == 0 && r_d4.exit_code == 0);
        assert(parse_bench_csize(r_d4.stdout_text()) == parse_bench_csize(r_d1.stdout_text()));

        // DEFLATE overlapping MT jobs
        const CmdResult r_dov = run_blz(
            blz_exe, tmp_dir,
            {"--deflate", "-b8", "-i0", "-T4", "--jobsize=32k", "-v", sample_path.string()});
        assert(r_dov.exit_code == 0);
        assert(r_dov.stderr_text.find("job=32 KiB") != std::string::npos);
        assert(r_dov.stderr_text.find("ov=32 KiB") != std::string::npos);
    }

    // 4. Bare -T, -T0, --auto-threads=logical, -q silence, multi-file & -S, synthetic
    {
        assert(run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-T", sample_path.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir, {"-Tb8", "-i0", sample_path.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir, {"-b8", "-i0", "-T0", sample_path.string()}).exit_code == 0);
        assert(run_blz(blz_exe, tmp_dir,
                       {"-b8", "-i0", "-T0", "--auto-threads=logical", sample_path.string()})
                   .exit_code
               == 0);

        const CmdResult r_q = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-q", "--jobsize=32k", sample_path.string()});
        assert(r_q.exit_code == 0 && r_q.stderr_text.empty()
               && r_q.stdout_text().find(" 8#") != std::string::npos);

        const fs::path f1 = tmp_dir / "mt_f1.bin";
        const fs::path f2 = tmp_dir / "mt_f2.bin";
        write_bytes(f1, make_text_like(70000u, 501u));
        write_bytes(f2, make_text_like(90000u, 502u));

        const CmdResult r_cons = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "--jobsize=32k", f1.string(), f2.string()});
        assert(r_cons.exit_code == 0 && r_cons.stdout_text().find("2 files") != std::string::npos);

        const CmdResult r_sep = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-S", "--jobsize=32k", f1.string(), f2.string()});
        assert(r_sep.exit_code == 0 && r_sep.stdout_text().find("mt_f1.bin") != std::string::npos
               && r_sep.stdout_text().find("mt_f2.bin") != std::string::npos);

        const CmdResult r_synth = run_blz(
            blz_exe, tmp_dir, {"-b8", "-i0", "-T4", "-B128k", "--jobsize=32k"});
        assert(r_synth.exit_code == 0 && r_synth.stdout_text().find("Synthetic") != std::string::npos
               && r_synth.stdout_text().find("131072") != std::string::npos);
    }

    // 5. BLZ_NBTHREADS subprocess env var precedence & invalid warning
    {
        {
            ScopedEnvVar env2("BLZ_NBTHREADS", "2");
            const CmdResult r_env = run_blz(
                blz_exe, tmp_dir, {"-b8", "-i0", "--jobsize=32k", "-v", sample_path.string()});
            assert(r_env.exit_code == 0);
            assert(r_env.stderr_text.find("Note: benchmarking with 2 threads") != std::string::npos);

            const CmdResult r_t1 = run_blz(
                blz_exe, tmp_dir, {"-b8", "-i0", "-T1", "-v", sample_path.string()});
            assert(r_t1.exit_code == 0);
            assert(r_t1.stderr_text.find("1 thread") != std::string::npos);
            assert(r_t1.stderr_text.find("2 threads") == std::string::npos);

            const CmdResult r_st = run_blz(
                blz_exe, tmp_dir, {"-b8", "-i0", "--single-thread", "-v", sample_path.string()});
            assert(r_st.exit_code == 0);
            assert(r_st.stderr_text.find("1 thread") != std::string::npos);
            assert(r_st.stderr_text.find("2 threads") == std::string::npos);
        }
        {
            ScopedEnvVar env_bad("BLZ_NBTHREADS", "abc");
            const CmdResult r_bad = run_blz(blz_exe, tmp_dir, {"-b8", "-i0", sample_path.string()});
            assert(r_bad.exit_code == 0);
            assert(r_bad.stderr_text.find("BLZ_NBTHREADS") != std::string::npos);
        }
    }

    // 6. File compression with -T4 / -T0 / -T: no warning on stderr, valid .zst, quiet with -q
    {
        const fs::path  out_t4 = tmp_dir / "comp_t4.zst";
        const CmdResult r_t4   = run_blz(
            blz_exe, tmp_dir, {"-8", "-T4", "--jobsize=32k", "-o", out_t4.string(), sample_path.string()});
        assert(r_t4.exit_code == 0);
        assert(r_t4.stderr_text.find("warning") == std::string::npos);
        assert(r_t4.stderr_text.find("benchmark mode (-b) only") == std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_t4), sample_data);
#endif

        const fs::path  out_t0 = tmp_dir / "comp_t0.zst";
        const CmdResult r_t0   = run_blz(
            blz_exe, tmp_dir, {"-8", "-T0", "--jobsize=32k", "-o", out_t0.string(), sample_path.string()});
        assert(r_t0.exit_code == 0);
        assert(r_t0.stderr_text.find("benchmark mode (-b) only") == std::string::npos);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_t0), sample_data);
#endif

        const fs::path  out_tbare = tmp_dir / "comp_tbare.zst";
        const CmdResult r_tbare   = run_blz(
            blz_exe, tmp_dir, {"-8", "-T", "--jobsize=32k", "-o", out_tbare.string(), sample_path.string()});
        assert(r_tbare.exit_code == 0);
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_tbare), sample_data);
#endif

        const fs::path  out_t4q = tmp_dir / "comp_t4q.zst";
        const CmdResult r_t4q   = run_blz(
            blz_exe, tmp_dir, {"-8", "-T4", "-q", "--jobsize=32k", "-o", out_t4q.string(), sample_path.string()});
        assert(r_t4q.exit_code == 0 && r_t4q.stderr_text.empty());
        assert(read_bytes(out_t4q) == read_bytes(out_t4));
#ifdef BULATLZ_HAS_LIBZSTD_DECODER
        verify_zstd_single_frame(read_bytes(out_t4q), sample_data);
#endif
    }
}

} // namespace

int main(int argc, char** argv) {
    assert(argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0');
    const fs::path blz_exe(argv[1]);
    ScopedEnvVar   clear_nbthreads("BLZ_NBTHREADS", nullptr);

    test_mt_option_parsing();
    test_core_detection_and_thread_resolution();
    test_mt_job_sizing_and_overlap();
    test_thread_pool_execution();
    test_mt_bench_frame_assembly_roundtrip();
    test_cli_mt_e2e(blz_exe);

    std::printf("test-blz-cli-mt: all tests passed!\n");
    return 0;
}
