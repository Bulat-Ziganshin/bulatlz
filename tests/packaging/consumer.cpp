// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Bulat Ziganshin

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <bulatlz.hpp>

int main() {
    if (bulatlz::version_number() != static_cast<uint32_t>(BULATLZ_VERSION_NUMBER) ||
        std::strcmp(bulatlz::version_string(), BULATLZ_VERSION_STRING) != 0) {
        std::fprintf(stderr, "consumer_cxx: version mismatch\n");
        return 4;
    }

    const auto   p   = bulatlz::default_params(BULATLZ_CODEC_DEFLATE);
    if (p.min_match_len != 3u || p.ht3_bits != 13u) {
        std::fprintf(stderr, "consumer_cxx: unexpected DEFLATE default params\n");
        return 6;
    }
    const size_t ov  = bulatlz::recommended_input_overrun(p);
    const size_t cap = bulatlz::compress_bound(p, 1024u);
    if (cap == 0u) {
        return 5;
    }

    std::vector<uint8_t> src(1024u + ov, static_cast<uint8_t>('A'));
    std::vector<uint8_t> dst(cap);
    bulatlz::Compressor  comp;
    if (!comp.valid()) {
        return 1;
    }

    size_t out_sz = 0u;
    const bulatlz::Status st = comp.compress(p, src.data(), 1024u, ov, dst.data(), dst.size(), out_sz);
    if (bulatlz::detect_isa() == BULATLZ_ISA_X86_64_V3) {
        if (st != BULATLZ_OK || out_sz == 0u) {
            return 2;
        }
    } else {
        if (st != BULATLZ_ERR_UNSUPPORTED) {
            return 3;
        }
    }

    std::printf("consumer_cxx: OK (version=%s, status=%s, out=%zu)\n",
                bulatlz::version_string(), bulatlz::status_string(st), out_sz);
    return 0;
}
