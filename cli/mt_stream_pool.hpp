// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <bulatlz.hpp>

#include "io.hpp"
#include "signals.hpp"
#include "stream.hpp"
#include "sys_cpu.hpp"

namespace blz {
namespace cli {

/*
 * Bounded rolling tail buffer preserving the most recent `capacity()` input bytes
 * across MT job boundaries. Handles overlap == 0, overlap <= job_size (single memcpy),
 * and overlap > job_size (sliding memmove + append) with zero per-job allocations.
 */
class HistoryTail {
public:
    HistoryTail() noexcept = default;

    void reset(size_t cap) {
        cap_ = cap;
        len_ = 0u;
        if (cap_ > 0u && buf_.size() < cap_) {
            buf_.resize_discard(cap_);
        }
    }

    void clear() noexcept { len_ = 0u; }

    size_t         size() const noexcept { return len_; }
    size_t         capacity() const noexcept { return cap_; }
    const uint8_t* data() const noexcept { return buf_.data(); }

    void copy_to(uint8_t* dst) const noexcept {
        if (len_ > 0u && dst != nullptr) {
            std::memcpy(dst, buf_.data(), len_);
        }
    }

    void append(const uint8_t* src, size_t n) noexcept {
        if (cap_ == 0u || n == 0u || src == nullptr) {
            return;
        }
        if (n >= cap_) {
            std::memcpy(buf_.data(), src + (n - cap_), cap_);
            len_ = cap_;
            return;
        }
        if (len_ + n <= cap_) {
            std::memcpy(buf_.data() + len_, src, n);
            len_ += n;
            return;
        }
        const size_t keep = cap_ - n;
        if (keep > 0u) {
            std::memmove(buf_.data(), buf_.data() + (len_ - keep), keep);
        }
        std::memcpy(buf_.data() + keep, src, n);
        len_ = cap_;
    }

private:
    RawBuffer buf_;
    size_t    cap_ = 0u;
    size_t    len_ = 0u;
};

enum class SlotState : uint8_t {
    free_slot = 0u,
    ready_to_compress,
    compressing,
    ready_to_write
};

struct MtJobSlot {
    SlotState       state            = SlotState::free_slot;
    uint64_t        seq_id           = 0u;
    RawBuffer       in_buf;          // [prefix (prefix_size) | src (src_size)]
    RawBuffer       dst_buf;         // Compressed job output
    bulatlz::Params params{};        // Resolved per-job parameters
    size_t          prefix_size      = 0u;
    size_t          src_size         = 0u;
    size_t          dst_bound        = 0u;
    uint64_t        pledged_src_size = BULATLZ_CONTENTSIZE_UNKNOWN;
    bool            use_multistep    = false; // false: single-shot compress(); true: begin() + chunk()
    bool            is_last_in_frame = true;  // FINISH vs FLUSH when use_multistep == true

    // Written exclusively by the assigned worker while state == compressing.
    size_t         out_size     = 0u;
    bulatlz::Stats stats{};
    bool           ok           = true;
    const char*    static_error = nullptr;
    std::string    error;
};

/*
 * Persistent bounded-RAM multi-threaded streaming worker pool & reusable slot ring.
 *   - Spawns worker threads lazily on the first multi-job session (0 threads for small files).
 *   - Each worker lowers its own OS thread priority once on startup when enabled, and owns
 *     a reusable bulatlz::Compressor context across jobs and files.
 *   - Enforces a clean abort/drain barrier (in_flight_workers_ == 0) via RAII SessionGuard
 *     before returning on success, error, or exception.
 */
class MtStreamPool {
public:
    enum class PollResult : uint8_t {
        none_ready = 0u,
        slot_ready,
        failed
    };

    class SessionGuard {
    public:
        explicit SessionGuard(MtStreamPool& pool) noexcept
            : pool_(pool) {}
        ~SessionGuard() noexcept {
            pool_.end_session();
        }

        SessionGuard(const SessionGuard&)            = delete;
        SessionGuard& operator=(const SessionGuard&) = delete;

    private:
        MtStreamPool& pool_;
    };

    explicit MtStreamPool(uint32_t max_threads, bool lower_worker_priority = true) noexcept
        : max_threads_((max_threads > 0u) ? max_threads : 1u),
          lower_worker_priority_(lower_worker_priority) {}

    ~MtStreamPool() noexcept {
        shutdown();
    }

    MtStreamPool(const MtStreamPool&)            = delete;
    MtStreamPool& operator=(const MtStreamPool&) = delete;

    uint32_t max_threads() const noexcept { return max_threads_; }
    uint32_t workers_spawned() const noexcept { return static_cast<uint32_t>(workers_.size()); }
    bool     lower_worker_priority() const noexcept { return lower_worker_priority_; }

    HistoryTail& history() noexcept { return history_; }

    bool ensure_workers(uint32_t needed, std::string& err) {
        const uint32_t target = std::min<uint32_t>(
            (needed > 0u) ? needed : 1u,
            max_threads_);
        if (workers_.size() >= static_cast<size_t>(target)) {
            return true;
        }
        try {
            workers_.reserve(static_cast<size_t>(target));
            while (workers_.size() < static_cast<size_t>(target)) {
                const uint32_t wid = static_cast<uint32_t>(workers_.size());
                workers_.emplace_back(&MtStreamPool::worker_loop, this, wid);
            }
        } catch (const std::exception& e) {
            err = std::string("failed to spawn compression worker thread: ") + e.what();
            return false;
        }
        return true;
    }

    bool begin_session(uint32_t           eff_workers,
                       size_t             ring_size,
                       const std::string& stream_label,
                       std::string&       err) {
        const uint32_t clamped_workers = std::min<uint32_t>(
            (eff_workers > 0u) ? eff_workers : 1u,
            max_threads_);
        if (!ensure_workers(clamped_workers, err)) {
            return false;
        }
        const size_t clamped_ring = (ring_size > 0u) ? ring_size : 1u;
        while (slots_.size() < clamped_ring) {
            slots_.emplace_back();
        }

        std::lock_guard<std::mutex> lk(mutex_);
        for (size_t i = 0u; i < clamped_ring; ++i) {
            slots_[i].state = SlotState::free_slot;
        }
        ring_size_                 = clamped_ring;
        active_workers_            = clamped_workers;
        session_label_             = stream_label;
        next_submit_seq_           = 0u;
        next_dispatch_seq_         = 0u;
        next_write_seq_            = 0u;
        in_flight_workers_         = 0u;
        worker_failed_             = false;
        abort_session_             = false;
        first_worker_static_error_ = nullptr;
        first_worker_error_.clear();
        session_active_            = true;
        return true;
    }

    void end_session() noexcept {
        std::unique_lock<std::mutex> lk(mutex_);
        if (!session_active_) {
            return;
        }
        abort_session_ = true;
        cv_main_.wait(lk, [this]() noexcept { return in_flight_workers_ == 0u; });
        for (size_t i = 0u; i < ring_size_; ++i) {
            slots_[i].state = SlotState::free_slot;
        }
        session_active_ = false;
        abort_session_  = false;
        active_workers_ = 0u;
    }

    // Coordinator-only: access slot for `seq` (caller guarantees `seq - written < ring_size_`).
    MtJobSlot& slot_for_submit(uint64_t seq) noexcept {
        return slots_[static_cast<size_t>(seq % ring_size_)];
    }

    bool submit_slot(uint64_t seq, std::string& worker_err) {
        bool wake_one = false;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (worker_failed_) {
                worker_err = format_worker_error_locked();
                return false;
            }
            MtJobSlot& slot  = slots_[static_cast<size_t>(seq % ring_size_)];
            slot.seq_id      = seq;
            slot.state       = SlotState::ready_to_compress;
            next_submit_seq_ = seq + 1u;
            wake_one         = (workers_.size() == static_cast<size_t>(active_workers_));
        }
        if (wake_one) {
            cv_workers_.notify_one();
        } else {
            cv_workers_.notify_all();
        }
        return true;
    }

    PollResult poll_next_write(uint64_t     seq,
                               bool         block,
                               MtJobSlot*&  out_slot,
                               std::string& worker_err) {
        out_slot = nullptr;
        std::unique_lock<std::mutex> lk(mutex_);
        MtJobSlot& slot = slots_[static_cast<size_t>(seq % ring_size_)];
        if (block) {
            while (!worker_failed_ && slot.state != SlotState::ready_to_write) {
                if (interrupt_requested()) {
                    abort_session_ = true;
                    worker_err     = "interrupted";
                    return PollResult::failed;
                }
                (void)cv_main_.wait_for(lk, std::chrono::milliseconds(50), [this, &slot]() noexcept {
                    return worker_failed_ || slot.state == SlotState::ready_to_write;
                });
            }
        }
        if (worker_failed_) {
            worker_err = format_worker_error_locked();
            return PollResult::failed;
        }
        if (interrupt_requested()) {
            abort_session_ = true;
            worker_err     = "interrupted";
            return PollResult::failed;
        }
        if (slot.state == SlotState::ready_to_write) {
            out_slot = &slot;
            return PollResult::slot_ready;
        }
        return PollResult::none_ready;
    }

    void release_written_slot(uint64_t seq) noexcept {
        std::lock_guard<std::mutex> lk(mutex_);
        slots_[static_cast<size_t>(seq % ring_size_)].state = SlotState::free_slot;
        next_write_seq_                                     = seq + 1u;
    }

private:
    void shutdown() noexcept {
        end_session();
        if (workers_.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mutex_);
            stop_ = true;
        }
        cv_workers_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }

    std::string format_worker_error_locked() const {
        if (!first_worker_error_.empty()) {
            return first_worker_error_;
        }
        if (first_worker_static_error_ != nullptr && first_worker_static_error_[0] != '\0') {
            return std::string(first_worker_static_error_);
        }
        return std::string("worker compression error");
    }

    void execute_slot(bulatlz::Compressor& comp, MtJobSlot& slot) noexcept {
        slot.out_size     = 0u;
        slot.stats        = bulatlz::Stats{};
        slot.ok           = false;
        slot.static_error = nullptr;
        slot.error.clear();

        if (!comp.valid()) {
            slot.static_error = "failed to allocate compression context";
            return;
        }

        try {
            if (!slot.use_multistep) {
                const void* const src_ptr =
                    (slot.src_size > 0u) ? static_cast<const void*>(slot.in_buf.data()) : nullptr;
                const bulatlz::Status st = comp.compress(
                    slot.params, src_ptr, slot.src_size,
                    slot.dst_buf.data(), slot.dst_buf.size(),
                    slot.out_size, &slot.stats);
                if (st != BULATLZ_OK) {
                    slot.error = stream_detail::format_stream_api_error(session_label_, st, comp);
                    comp.reset();
                    return;
                }
                slot.ok = true;
                return;
            }

            const uint32_t flags = (slot.params.codec == BULATLZ_CODEC_ZSTD)
                                       ? static_cast<uint32_t>(BULATLZ_STREAM_RAW_BLOCKS)
                                       : static_cast<uint32_t>(BULATLZ_STREAM_DEFAULT);
            const bulatlz::EndOp end_op =
                slot.is_last_in_frame ? BULATLZ_END_FINISH : BULATLZ_END_FLUSH;
            const uint64_t pledged = (slot.params.codec == BULATLZ_CODEC_ZSTD)
                                         ? slot.pledged_src_size
                                         : static_cast<uint64_t>(slot.src_size);

            bulatlz::Status st = comp.compress_begin(slot.params, pledged, flags);
            if (st != BULATLZ_OK) {
                slot.error = stream_detail::format_stream_api_error(session_label_, st, comp);
                comp.reset();
                return;
            }

            const void* const buf_ptr =
                (slot.src_size > 0u) ? static_cast<const void*>(slot.in_buf.data()) : nullptr;
            const size_t use_pfx = (slot.src_size > 0u) ? slot.prefix_size : 0u;

            st = comp.compress_chunk(
                buf_ptr, use_pfx, slot.src_size,
                slot.dst_buf.data(), slot.dst_buf.size(),
                slot.out_size, end_op, &slot.stats);
            if (st != BULATLZ_OK) {
                slot.error = stream_detail::format_stream_api_error(session_label_, st, comp);
                comp.reset();
                return;
            }
            if (!slot.is_last_in_frame) {
                comp.reset();
            }
            slot.ok = true;
        } catch (const std::bad_alloc&) {
            comp.reset();
            slot.error.clear();
            slot.static_error = "out of memory";
        } catch (...) {
            comp.reset();
            slot.error.clear();
            slot.static_error = "unexpected worker compression error";
        }
    }

    void worker_loop(uint32_t worker_id) noexcept {
        block_interrupt_signals_on_current_thread();
        if (lower_worker_priority_) {
            (void)set_current_thread_low_priority();
        }
        bulatlz::Compressor comp;

        for (;;) {
            MtJobSlot* slot = nullptr;
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_workers_.wait(lk, [this, worker_id]() noexcept {
                    return stop_
                        || (session_active_
                            && !abort_session_
                            && worker_id < active_workers_
                            && next_dispatch_seq_ < next_submit_seq_);
                });
                if (stop_) {
                    return;
                }
                const uint64_t seq = next_dispatch_seq_++;
                slot               = &slots_[static_cast<size_t>(seq % ring_size_)];
                slot->state        = SlotState::compressing;
                ++in_flight_workers_;
            }

            execute_slot(comp, *slot);

            bool notify_main = false;
            {
                std::lock_guard<std::mutex> lk(mutex_);
                slot->state = SlotState::ready_to_write;
                --in_flight_workers_;
                if (!slot->ok) {
                    if (!worker_failed_) {
                        worker_failed_             = true;
                        first_worker_static_error_ = slot->static_error;
                        first_worker_error_        = std::move(slot->error);
                    }
                    abort_session_ = true;
                    notify_main    = true;
                } else if (slot->seq_id == next_write_seq_
                           || (abort_session_ && in_flight_workers_ == 0u)) {
                    notify_main = true;
                }
            }
            if (notify_main) {
                cv_main_.notify_one();
            }
        }
    }

    uint32_t                 max_threads_           = 1u;
    bool                     lower_worker_priority_ = true;
    std::vector<std::thread> workers_;
    std::deque<MtJobSlot>    slots_;
    HistoryTail              history_;

    std::mutex              mutex_;
    std::condition_variable cv_workers_;
    std::condition_variable cv_main_;
    bool                    stop_              = false;
    bool                    session_active_    = false;
    bool                    abort_session_     = false;
    bool                    worker_failed_     = false;
    uint32_t                active_workers_    = 0u;
    uint32_t                in_flight_workers_ = 0u;
    size_t                  ring_size_         = 0u;
    uint64_t                next_submit_seq_   = 0u;
    uint64_t                next_dispatch_seq_ = 0u;
    uint64_t                next_write_seq_    = 0u;
    std::string             session_label_;
    const char*             first_worker_static_error_ = nullptr;
    std::string             first_worker_error_;
};

} // namespace cli
} // namespace blz
