// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif
#endif

#include "levels.hpp"

namespace blz {
namespace cli {

static constexpr uint32_t kMaxThreads = (sizeof(void*) == 4u) ? 64u : 256u;

namespace sys_cpu_detail {

inline uint32_t popcount_u64(uint64_t x) noexcept {
    uint32_t count = 0u;
    while (x != 0u) {
        x &= (x - 1u);
        ++count;
    }
    return count;
}

#ifdef _WIN32

inline uint32_t detect_cpu_cores_platform(AutoThreads mode) noexcept {
    DWORD len = 0u;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0u) {
        std::vector<uint8_t> buf;
        try {
            buf.resize(static_cast<size_t>(len));
        } catch (...) {
            buf.clear();
        }
        if (!buf.empty()
            && GetLogicalProcessorInformationEx(
                   RelationProcessorCore,
                   reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                   &len)
                   != 0) {
            uint32_t     physical = 0u;
            uint32_t     logical  = 0u;
            size_t       offset   = 0u;
            const size_t hdr_min  = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size)
                                  + sizeof(DWORD);
            const size_t proc_min = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor)
                                  + sizeof(PROCESSOR_RELATIONSHIP);
            while (offset + hdr_min <= static_cast<size_t>(len)) {
                const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                    buf.data() + offset);
                const size_t rec_size = static_cast<size_t>(info->Size);
                if (rec_size < hdr_min || offset + rec_size > static_cast<size_t>(len)) {
                    break;
                }
                if (info->Relationship == RelationProcessorCore && rec_size >= proc_min) {
                    ++physical;
                    const WORD gcount = info->Processor.GroupCount;
                    for (WORD g = 0u; g < gcount; ++g) {
                        const size_t mask_end =
                            offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor)
                            + offsetof(PROCESSOR_RELATIONSHIP, GroupMask)
                            + (static_cast<size_t>(g) + 1u) * sizeof(GROUP_AFFINITY);
                        if (mask_end > rec_size) {
                            break;
                        }
                        logical += popcount_u64(
                            static_cast<uint64_t>(info->Processor.GroupMask[g].Mask));
                    }
                }
                offset += rec_size;
            }
            const uint32_t chosen = (mode == AutoThreads::physical) ? physical : logical;
            if (chosen > 0u) {
                return chosen;
            }
        }
    }

    const unsigned hc = std::thread::hardware_concurrency();
    if (hc > 0u) {
        return static_cast<uint32_t>(hc);
    }
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0u) ? static_cast<uint32_t>(si.dwNumberOfProcessors) : 1u;
}

#elif defined(__APPLE__)

inline uint32_t detect_cpu_cores_platform(AutoThreads mode) noexcept {
    const char* const key = (mode == AutoThreads::physical) ? "hw.physicalcpu" : "hw.logicalcpu";
    int               val = 0;
    size_t            sz  = sizeof(val);
    if (::sysctlbyname(key, &val, &sz, nullptr, 0) == 0 && val > 0) {
        return static_cast<uint32_t>(val);
    }
    const unsigned hc = std::thread::hardware_concurrency();
    return (hc > 0u) ? static_cast<uint32_t>(hc) : 1u;
}

#elif defined(__linux__)

inline bool parse_cpuinfo_field(const char* line, const char* key, int& out_val) noexcept {
    const char* const colon = std::strchr(line, ':');
    if (colon == nullptr) {
        return false;
    }
    const char* k_end = colon;
    while (k_end > line && (k_end[-1] == ' ' || k_end[-1] == '\t')) {
        --k_end;
    }
    const size_t key_len = std::strlen(key);
    if (static_cast<size_t>(k_end - line) != key_len || std::memcmp(line, key, key_len) != 0) {
        return false;
    }
    const char* p = colon + 1;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    if (*p < '0' || *p > '9') {
        return false;
    }
    uint64_t v = 0u;
    while (*p >= '0' && *p <= '9') {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (v > (static_cast<uint64_t>(std::numeric_limits<int>::max()) - digit) / 10u) {
            return false;
        }
        v = v * 10u + digit;
        ++p;
    }
    out_val = static_cast<int>(v);
    return true;
}

inline uint32_t detect_cpu_cores_platform(AutoThreads mode) noexcept {
    bool     has_affinity = false;
    uint32_t logical      = 0u;
#if defined(CPU_COUNT) && defined(CPU_ISSET)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int cnt = CPU_COUNT(&mask);
        if (cnt > 0) {
            has_affinity = true;
            logical      = static_cast<uint32_t>(cnt);
        }
    }
#endif
    if (logical == 0u) {
        const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (onln > 0) {
            logical = static_cast<uint32_t>(onln);
        } else {
            const unsigned hc = std::thread::hardware_concurrency();
            logical           = (hc > 0u) ? static_cast<uint32_t>(hc) : 1u;
        }
    }

    if (mode == AutoThreads::logical) {
        return logical;
    }

    std::FILE* const fp = std::fopen("/proc/cpuinfo", "r");
    if (fp == nullptr) {
        return logical;
    }

    try {
        std::set<std::pair<int, int>> unique_cores;
        int                           fallback_siblings  = 0;
        int                           fallback_cpu_cores = 0;

        bool has_proc      = false;
        int  proc_id       = -1;
        bool has_phys      = false;
        int  phys_id       = 0;
        bool has_core      = false;
        int  core_id       = 0;
        int  cur_siblings  = 0;
        int  cur_cpu_cores = 0;

        auto flush_stanza = [&]() {
            if (has_proc) {
                bool in_affinity = true;
#if defined(CPU_COUNT) && defined(CPU_ISSET)
                if (has_affinity) {
                    in_affinity = (proc_id >= 0 && proc_id < CPU_SETSIZE
                                   && CPU_ISSET(proc_id, &mask) != 0);
                }
#else
                (void)has_affinity;
#endif
                if (in_affinity) {
                    if (has_phys && has_core) {
                        unique_cores.insert(std::make_pair(phys_id, core_id));
                    }
                    if (fallback_siblings == 0 && cur_siblings > 0 && cur_cpu_cores > 0) {
                        fallback_siblings  = cur_siblings;
                        fallback_cpu_cores = cur_cpu_cores;
                    }
                }
            }
            has_proc      = false;
            proc_id       = -1;
            has_phys      = false;
            phys_id       = 0;
            has_core      = false;
            core_id       = 0;
            cur_siblings  = 0;
            cur_cpu_cores = 0;
        };

        char line[512];
        bool skip_rest = false;
        while (std::fgets(line, sizeof(line), fp) != nullptr) {
            const size_t len = std::strlen(line);
            const bool   eol = (len > 0u && line[len - 1u] == '\n');
            if (skip_rest) {
                if (eol) {
                    skip_rest = false;
                }
                continue;
            }
            if (!eol) {
                skip_rest = true;
            }

            if (line[0] == '\n' || line[0] == '\r' || line[0] == '\0') {
                flush_stanza();
                continue;
            }

            int v = 0;
            if (parse_cpuinfo_field(line, "processor", v)) {
                if (has_proc) {
                    flush_stanza();
                }
                has_proc = true;
                proc_id  = v;
            } else if (parse_cpuinfo_field(line, "physical id", v)) {
                has_phys = true;
                phys_id  = v;
            } else if (parse_cpuinfo_field(line, "core id", v)) {
                has_core = true;
                core_id  = v;
            } else if (parse_cpuinfo_field(line, "siblings", v)) {
                cur_siblings = v;
            } else if (parse_cpuinfo_field(line, "cpu cores", v)) {
                cur_cpu_cores = v;
            }
        }
        flush_stanza();
        std::fclose(fp);

        if (!unique_cores.empty()) {
            return static_cast<uint32_t>(unique_cores.size());
        }
        if (fallback_siblings > 0 && fallback_cpu_cores > 0
            && fallback_siblings >= fallback_cpu_cores) {
            const uint64_t est = (static_cast<uint64_t>(logical)
                                  * static_cast<uint64_t>(fallback_cpu_cores))
                               / static_cast<uint64_t>(fallback_siblings);
            return (est > 0u) ? static_cast<uint32_t>(est) : 1u;
        }
    } catch (...) {
        std::fclose(fp);
    }

    return logical;
}

#else

inline uint32_t detect_cpu_cores_platform(AutoThreads /*mode*/) noexcept {
    const unsigned hc = std::thread::hardware_concurrency();
    return (hc > 0u) ? static_cast<uint32_t>(hc) : 1u;
}

#endif

} // namespace sys_cpu_detail

/*
 * Detect available CPU core count (physical or logical), clamped to [1, kMaxThreads].
 */
inline uint32_t detect_cpu_cores(AutoThreads mode) noexcept {
    const uint32_t raw = sys_cpu_detail::detect_cpu_cores_platform(mode);
    return clamp_val<uint32_t>(raw, 1u, kMaxThreads);
}

/*
 * Raise process scheduling priority (--priority=rt, matching zstd behavior).
 * Returns true on success and populates `detail` with a human-readable status or reason.
 */
inline bool set_realtime_priority(std::string& detail) {
#ifdef _WIN32
    HANDLE const proc = GetCurrentProcess();
    if (SetPriorityClass(proc, REALTIME_PRIORITY_CLASS) == 0) {
        detail = "SetPriorityClass failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    const DWORD actual = GetPriorityClass(proc);
    if (actual == REALTIME_PRIORITY_CLASS) {
        detail = "real-time priority";
    } else if (actual == HIGH_PRIORITY_CLASS) {
        detail = "high priority (Windows downgraded real-time without Administrator privileges)";
    } else {
        detail = "elevated priority";
    }
    return true;
#else
    errno = 0;
    if (setpriority(PRIO_PROCESS, 0, -20) != 0) {
        const int ec = errno;
        detail       = (ec != 0) ? std::strerror(ec) : "insufficient privileges";
        return false;
    }
    detail = "real-time priority (nice -20)";
    return true;
#endif
}

/*
 * Lower the calling thread's OS scheduling priority (best-effort, no privileges required)
 * so background compression workers keep interactive desktop workloads responsive while
 * the main I/O coordinator thread remains at normal priority.
 */
inline bool set_current_thread_low_priority() noexcept {
#ifdef _WIN32
    return SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) != 0;
#elif defined(__linux__)
    // On Linux NPTL, PRIO_PROCESS with who=0 applies strictly to the calling thread's TID.
    errno = 0;
    const int cur = getpriority(PRIO_PROCESS, 0);
    if (cur == -1 && errno != 0) {
        return false;
    }
    if (cur >= 10) {
        return true;
    }
    return setpriority(PRIO_PROCESS, 0, 10) == 0;
#elif defined(__APPLE__)
    return pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0;
#else
    return false;
#endif
}

} // namespace cli
} // namespace blz
