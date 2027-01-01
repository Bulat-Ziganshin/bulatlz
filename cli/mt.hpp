// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "levels.hpp"
#include "signals.hpp"
#include "sys_cpu.hpp"

namespace blz {
namespace cli {

static constexpr uint64_t kMinAutoJobSize       = uint64_t{2} << 20;  // 2 MiB floor
// Maximum -B / --split frame size dispatched as single-shot per-frame MT jobs
// (above this threshold, or when --jobsize < split_size, each frame streams with overlapping MT jobs).
static constexpr uint64_t kMaxMtSingleShotSplit = uint64_t{64} << 20; // 64 MiB

struct ResolvedThreads {
    uint32_t    count         = 1u;
    bool        from_auto     = false;
    bool        from_env      = false;
    bool        clamped       = false;
    uint64_t    requested_raw = 1u;
    std::string warning;
};

struct MtJobConfig {
    uint64_t job_size = 0u;
    uint64_t overlap  = 0u;
};

namespace mt_detail {

inline bool parse_env_u64(const char* str, uint64_t& out) noexcept {
    if (str == nullptr || str[0] == '\0') {
        return false;
    }
    uint64_t val = 0u;
    for (const char* p = str; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        val = val * 10u + digit;
    }
    out = val;
    return true;
}

} // namespace mt_detail

/*
 * Resolve effective worker thread count with precedence:
 *   explicit CLI (-T / --threads / --single-thread) > BLZ_NBTHREADS > mode default.
 * When `default_auto` is false (benchmark mode -b), the mode default is 1 thread.
 * When `default_auto` is true (file compression & --show-default-cparams), the mode
 * default is auto-detected CPU cores using `auto_mode`.
 * Value 0 triggers automatic core detection; values > kMaxThreads are clamped with
 * a warning. Invalid BLZ_NBTHREADS warns and falls back to the mode default.
 */
inline ResolvedThreads resolve_threads(bool        has_cli_threads,
                                       uint64_t    cli_threads,
                                       AutoThreads auto_mode,
                                       const char* env_nbthreads,
                                       bool        default_auto = false) {
    ResolvedThreads res;

    if (has_cli_threads) {
        res.requested_raw = cli_threads;
        if (cli_threads == 0u) {
            res.from_auto = true;
            res.count     = detect_cpu_cores(auto_mode);
        } else if (cli_threads > static_cast<uint64_t>(kMaxThreads)) {
            res.clamped = true;
            res.count   = kMaxThreads;
            res.warning = "requested thread count (" + std::to_string(cli_threads)
                        + ") exceeds maximum (" + std::to_string(kMaxThreads)
                        + "); clamping to " + std::to_string(kMaxThreads);
        } else {
            res.count = static_cast<uint32_t>(cli_threads);
        }
        return res;
    }

    if (env_nbthreads != nullptr && env_nbthreads[0] != '\0') {
        uint64_t env_val = 0u;
        if (!mt_detail::parse_env_u64(env_nbthreads, env_val)) {
            if (default_auto) {
                res.from_auto     = true;
                res.requested_raw = 0u;
                res.count         = detect_cpu_cores(auto_mode);
                res.warning       = std::string("invalid BLZ_NBTHREADS='") + env_nbthreads
                                  + "'; defaulting to auto (" + std::to_string(res.count)
                                  + ((res.count == 1u) ? " thread)" : " threads)");
            } else {
                res.count         = 1u;
                res.requested_raw = 1u;
                res.warning       = std::string("invalid BLZ_NBTHREADS='") + env_nbthreads
                                  + "'; defaulting to 1 thread";
            }
            return res;
        }
        res.from_env      = true;
        res.requested_raw = env_val;
        if (env_val == 0u) {
            res.from_auto = true;
            res.count     = detect_cpu_cores(auto_mode);
        } else if (env_val > static_cast<uint64_t>(kMaxThreads)) {
            res.clamped = true;
            res.count   = kMaxThreads;
            res.warning = "BLZ_NBTHREADS=" + std::to_string(env_val)
                        + " exceeds maximum (" + std::to_string(kMaxThreads)
                        + "); clamping to " + std::to_string(kMaxThreads);
        } else {
            res.count = static_cast<uint32_t>(env_val);
        }
        return res;
    }

    if (default_auto) {
        res.from_auto     = true;
        res.requested_raw = 0u;
        res.count         = detect_cpu_cores(auto_mode);
        return res;
    }

    res.count         = 1u;
    res.requested_raw = 1u;
    return res;
}

/*
 * Resolve deterministic MT job size and inter-job overlap for resolved compression
 * parameters `p` and CLI overrides `ov`, enforcing libbulatlz's per-call span limit.
 */
inline bool resolve_mt_job_params(const bulatlz::Params& p,
                                  const ParamOverrides&  ov,
                                  MtJobConfig&           out,
                                  std::string&           err) {
    out = MtJobConfig{};
    err.clear();

    const uint64_t max_span = max_input_size_for_params(p);

    uint64_t overlap = 0u;
    if (p.dict_size <= 1u) {
        overlap = 0u;
    } else {
        switch (ov.overlap_mode) {
            case OverlapMode::auto_full:
                overlap = static_cast<uint64_t>(p.dict_size);
                break;
            case OverlapMode::log_scale:
                overlap = (ov.overlap_log <= 1u)
                              ? 0u
                              : (static_cast<uint64_t>(p.dict_size) >> (9u - ov.overlap_log));
                break;
            case OverlapMode::exact_bytes:
                overlap = std::min<uint64_t>(ov.overlap_bytes, static_cast<uint64_t>(p.dict_size));
                break;
        }
    }

    if (overlap >= max_span) {
        err = "MT overlap (" + format_bytes_human(overlap)
            + ") leaves no room below " + input_size_limit_description(p)
            + "; reduce dictionary size or overlap";
        return false;
    }

    const uint64_t max_job_src = max_span - overlap;
    uint64_t       job_size    = 0u;
    if (ov.has_job_size && ov.job_size > 0u) {
        if (ov.job_size < kMinUserJobSize) {
            err = "MT job size must be 0 (auto) or >= "
                + std::to_string(kMinUserJobSize) + " bytes";
            return false;
        }
        if (ov.job_size > max_job_src) {
            err = "MT job size (" + format_bytes_human(ov.job_size)
                + ") + overlap (" + format_bytes_human(overlap)
                + ") exceeds " + input_size_limit_description(p);
            return false;
        }
        job_size = ov.job_size;
    } else {
        const uint64_t auto_target = std::max<uint64_t>(
            kMinAutoJobSize, static_cast<uint64_t>(p.dict_size) * 4u);
        job_size = std::min<uint64_t>(auto_target, max_job_src);
    }

    out.job_size = job_size;
    out.overlap  = overlap;
    return true;
}

/*
 * Persistent C++11 generation-barrier thread pool.
 * Spawns (num_workers - 1) background threads once; the calling thread executes
 * as worker 0. Zero heap allocations per run_parallel() round.
 */
class ThreadPool {
public:
    explicit ThreadPool(uint32_t num_workers)
        : num_workers_((num_workers > 0u) ? num_workers : 1u) {
        if (num_workers_ > 1u) {
            const uint32_t bg_count = num_workers_ - 1u;
            bg_threads_.reserve(bg_count);
            try {
                for (uint32_t w = 1u; w < num_workers_; ++w) {
                    bg_threads_.emplace_back(&ThreadPool::worker_loop, this, w);
                }
            } catch (...) {
                shutdown();
                throw;
            }
        }
    }

    ~ThreadPool() noexcept {
        shutdown();
    }

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    uint32_t size() const noexcept { return num_workers_; }

    /*
     * Invoke `fn(worker_id)` concurrently for worker_id in [0 .. eff - 1],
     * where eff = clamp(active_workers, 1, size()). Worker 0 runs on the calling
     * thread; blocks until all active workers finish and rethrows the first
     * exception thrown by any worker (if any).
     */
    template <typename Fn>
    void run_parallel(Fn&& fn, uint32_t active_workers) {
        const uint32_t eff = std::min<uint32_t>(
            (active_workers > 0u) ? active_workers : 1u,
            num_workers_);
        if (eff <= 1u || bg_threads_.empty()) {
            fn(0u);
            return;
        }

        using RawFn           = typename std::remove_reference<Fn>::type;
        const auto trampoline = [](void* ctx, uint32_t wid) {
            (*static_cast<RawFn*>(ctx))(wid);
        };

        const uint32_t bg_active = eff - 1u;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            task_fn_         = trampoline;
            task_ctx_        = const_cast<void*>(static_cast<const void*>(&fn));
            active_workers_  = eff;
            remaining_bg_    = bg_active;
            first_exception_ = nullptr;
            ++generation_;
        }
        cv_start_.notify_all();

        std::exception_ptr main_exc;
        try {
            fn(0u);
        } catch (...) {
            main_exc = std::current_exception();
        }

        std::exception_ptr bg_exc = wait_for_bg();
        if (main_exc) {
            std::rethrow_exception(main_exc);
        }
        if (bg_exc) {
            std::rethrow_exception(bg_exc);
        }
    }

private:
    using Trampoline = void (*)(void*, uint32_t);

    std::exception_ptr wait_for_bg() noexcept {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_done_.wait(lk, [this]() noexcept { return remaining_bg_ == 0u; });
        task_fn_                = nullptr;
        task_ctx_               = nullptr;
        std::exception_ptr exc  = first_exception_;
        first_exception_        = nullptr;
        return exc;
    }

    void shutdown() noexcept {
        if (bg_threads_.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (std::thread& t : bg_threads_) {
            if (t.joinable()) {
                t.join();
            }
        }
        bg_threads_.clear();
    }

    void worker_loop(uint32_t worker_id) noexcept {
        block_interrupt_signals_on_current_thread();
        uint64_t seen_gen = 0u;
        for (;;) {
            Trampoline fn  = nullptr;
            void*      ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_start_.wait(lk, [this, seen_gen]() noexcept {
                    return stop_ || generation_ != seen_gen;
                });
                if (stop_) {
                    return;
                }
                seen_gen = generation_;
                if (worker_id >= active_workers_) {
                    continue;
                }
                fn  = task_fn_;
                ctx = task_ctx_;
            }

            std::exception_ptr caught;
            try {
                if (fn != nullptr) {
                    fn(ctx, worker_id);
                }
            } catch (...) {
                caught = std::current_exception();
            }

            bool all_done = false;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                if (caught && !first_exception_) {
                    first_exception_ = caught;
                }
                all_done = (--remaining_bg_ == 0u);
            }
            if (all_done) {
                cv_done_.notify_one();
            }
        }
    }

    uint32_t                 num_workers_     = 1u;
    std::vector<std::thread> bg_threads_;
    std::mutex               mutex_;
    std::condition_variable  cv_start_;
    std::condition_variable  cv_done_;
    uint64_t                 generation_      = 0u;
    uint32_t                 active_workers_  = 0u;
    uint32_t                 remaining_bg_    = 0u;
    bool                     stop_            = false;
    Trampoline               task_fn_         = nullptr;
    void*                    task_ctx_        = nullptr;
    std::exception_ptr       first_exception_ = nullptr;
};

} // namespace cli
} // namespace blz
