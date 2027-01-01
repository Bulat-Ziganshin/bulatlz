// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <atomic>
#include <csignal>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#include <unistd.h>
#endif

namespace blz {
namespace cli {

namespace signal_detail {

struct InterruptState {
    std::atomic<int> signal_num;
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    std::atomic<int> active_path_ready;
    char             active_path[4096];

    InterruptState() noexcept : signal_num(0), active_path_ready(0), active_path() {}
#else
    InterruptState() noexcept : signal_num(0) {}
#endif
};

inline InterruptState& state() noexcept {
    static InterruptState s;
    return s;
}

#ifdef _WIN32
extern "C" {

inline BOOL WINAPI blz_cli_win32_ctrl_handler(DWORD ctrl_type) noexcept {
    if (ctrl_type == CTRL_C_EVENT
        || ctrl_type == CTRL_BREAK_EVENT
        || ctrl_type == CTRL_CLOSE_EVENT) {
        int expected = 0;
        if (state().signal_num.compare_exchange_strong(expected, SIGINT, std::memory_order_relaxed)) {
            return TRUE; // Unwind cleanly so open handles close and partial output is removed.
        }
        return FALSE; // Second interrupt: terminate immediately.
    }
    return FALSE;
}

inline void blz_cli_win32_term_handler(int sig) noexcept {
    int expected = 0;
    (void)state().signal_num.compare_exchange_strong(expected, sig, std::memory_order_relaxed);
    std::signal(sig, SIG_DFL);
}

} // extern "C"
#elif defined(__unix__) || defined(__APPLE__)
extern "C" {

inline void blz_cli_posix_signal_handler(int sig) noexcept {
    InterruptState& s = state();
    if (s.active_path_ready.exchange(0, std::memory_order_acq_rel) != 0) {
        (void)::unlink(s.active_path);
    }
    int expected = 0;
    (void)s.signal_num.compare_exchange_strong(expected, sig, std::memory_order_relaxed);
}

} // extern "C"

inline sigset_t make_interrupt_sigset() noexcept {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    return set;
}
#endif

} // namespace signal_detail

inline bool interrupt_requested() noexcept {
    return signal_detail::state().signal_num.load(std::memory_order_relaxed) != 0;
}

inline int interrupt_signal() noexcept {
    return signal_detail::state().signal_num.load(std::memory_order_relaxed);
}

inline int consume_interrupt_signal() noexcept {
    return signal_detail::state().signal_num.exchange(0, std::memory_order_relaxed);
}

inline void set_interrupt_for_test(int sig) noexcept {
    signal_detail::state().signal_num.store(sig, std::memory_order_relaxed);
}

inline void clear_interrupt_for_test() noexcept {
    signal_detail::state().signal_num.store(0, std::memory_order_relaxed);
}

// Called at worker thread entry so POSIX SIGINT/SIGTERM always land on the main coordinator thread.
inline void block_interrupt_signals_on_current_thread() noexcept {
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    const sigset_t set = signal_detail::make_interrupt_sigset();
    (void)::pthread_sigmask(SIG_BLOCK, &set, nullptr);
#endif
}

inline void register_active_output_path(const std::string& path) noexcept {
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    signal_detail::InterruptState& s   = signal_detail::state();
    const sigset_t                 set = signal_detail::make_interrupt_sigset();
    sigset_t                       old_set;
    (void)::pthread_sigmask(SIG_BLOCK, &set, &old_set);
    if (!path.empty() && path.size() < sizeof(s.active_path)) {
        std::memcpy(s.active_path, path.c_str(), path.size() + 1u);
        s.active_path_ready.store(1, std::memory_order_release);
    } else {
        s.active_path_ready.store(0, std::memory_order_release);
        s.active_path[0] = '\0';
    }
    (void)::pthread_sigmask(SIG_SETMASK, &old_set, nullptr);
#else
    (void)path;
#endif
}

inline void clear_active_output_path() noexcept {
#if !defined(_WIN32) && (defined(__unix__) || defined(__APPLE__))
    signal_detail::InterruptState& s   = signal_detail::state();
    const sigset_t                 set = signal_detail::make_interrupt_sigset();
    sigset_t                       old_set;
    (void)::pthread_sigmask(SIG_BLOCK, &set, &old_set);
    s.active_path_ready.store(0, std::memory_order_release);
    s.active_path[0] = '\0';
    (void)::pthread_sigmask(SIG_SETMASK, &old_set, nullptr);
#endif
}

/*
 * RAII guard installing SIGINT / SIGTERM (and Windows console Ctrl) handlers for
 * the duration of file compression so incomplete output files are cleaned up cleanly.
 */
class SignalInterruptGuard {
public:
    SignalInterruptGuard() noexcept {
        (void)signal_detail::state();
#ifdef _WIN32
        ctrl_installed_ = (SetConsoleCtrlHandler(&signal_detail::blz_cli_win32_ctrl_handler, TRUE) != 0);
        prev_term_      = std::signal(SIGTERM, &signal_detail::blz_cli_win32_term_handler);
        term_installed_ = (prev_term_ != SIG_ERR);
#elif defined(__unix__) || defined(__APPLE__)
        install_posix(SIGINT, prev_int_, int_installed_);
        install_posix(SIGTERM, prev_term_, term_installed_);
#endif
    }

    ~SignalInterruptGuard() noexcept {
        clear_active_output_path();
#ifdef _WIN32
        if (ctrl_installed_) {
            (void)SetConsoleCtrlHandler(&signal_detail::blz_cli_win32_ctrl_handler, FALSE);
        }
        if (term_installed_) {
            (void)std::signal(SIGTERM, prev_term_);
        }
#elif defined(__unix__) || defined(__APPLE__)
        if (int_installed_) {
            (void)::sigaction(SIGINT, &prev_int_, nullptr);
        }
        if (term_installed_) {
            (void)::sigaction(SIGTERM, &prev_term_, nullptr);
        }
#endif
    }

    SignalInterruptGuard(const SignalInterruptGuard&)            = delete;
    SignalInterruptGuard& operator=(const SignalInterruptGuard&) = delete;

private:
#ifdef _WIN32
    bool ctrl_installed_ = false;
    bool term_installed_ = false;
    void (*prev_term_)(int) = SIG_DFL;
#elif defined(__unix__) || defined(__APPLE__)
    static void install_posix(int sig, struct sigaction& prev_out, bool& installed) noexcept {
        struct sigaction cur{};
        if (::sigaction(sig, nullptr, &cur) != 0 || cur.sa_handler == SIG_IGN) {
            return;
        }
        struct sigaction act{};
        act.sa_handler = &signal_detail::blz_cli_posix_signal_handler;
        sigemptyset(&act.sa_mask);
        sigaddset(&act.sa_mask, SIGINT);
        sigaddset(&act.sa_mask, SIGTERM);
        act.sa_flags = SA_RESETHAND; // No SA_RESTART so blocking read/write unwinds on EINTR.
        if (::sigaction(sig, &act, &prev_out) == 0) {
            installed = true;
        }
    }

    struct sigaction prev_int_{};
    struct sigaction prev_term_{};
    bool             int_installed_  = false;
    bool             term_installed_ = false;
#endif
};

} // namespace cli
} // namespace blz
