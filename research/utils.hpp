// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#pragma once

#include <cstdint>
#include <string>

#include "engine/bits.hpp"
#include "engine/mf_config.hpp"

namespace lz::cli {

// Format a decimal integer with comma thousands separators (e.g. 147492 -> "147,492")
inline std::string format_u64(uint64_t value) {
    const std::string digits = std::to_string(value);
    const size_t first_group = (digits.size() - 1) % 3 + 1;
    std::string out;
    out.reserve(digits.size() + digits.size() / 3);
    out.append(digits, 0, first_group);
    for (size_t i = first_group; i < digits.size(); i += 3) {
        out.push_back(',');
        out.append(digits, i, 3);
    }
    return out;
}

inline double percent(uint64_t part, uint64_t total) noexcept {
    return total ? (100.0 * static_cast<double>(part) / static_cast<double>(total)) : 0.0;
}

} // namespace lz::cli
