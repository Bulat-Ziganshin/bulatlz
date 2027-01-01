/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <bulatlz.h>

int main(void) {
    if (bulatlz_version_number() != (uint32_t)BULATLZ_VERSION_NUMBER ||
        strcmp(bulatlz_version_string(), BULATLZ_VERSION_STRING) != 0) {
        fprintf(stderr, "consumer_c: version mismatch\n");
        return 4;
    }

    if (bulatlz_min_level() != BULATLZ_MIN_LEVEL ||
        bulatlz_max_level() != BULATLZ_MAX_LEVEL ||
        bulatlz_default_level() != BULATLZ_DEFAULT_LEVEL) {
        fprintf(stderr, "consumer_c: level range mismatch\n");
        return 6;
    }

    bulatlz_params p;
    if (bulatlz_params_init_level(&p, BULATLZ_CODEC_ZSTD, 10, 1024u) != BULATLZ_OK ||
        p.ht3_bits != 10u || p.parser_k != 2u) {
        fprintf(stderr, "consumer_c: bulatlz_params_init_level failed\n");
        return 7;
    }
    const size_t ov  = bulatlz_recommended_input_overrun(&p);
    const size_t cap = bulatlz_compress_bound(&p, 1024u);
    if (cap == 0u) {
        return 5;
    }

    unsigned char* src = (unsigned char*)malloc(1024u + ov);
    unsigned char* dst = (unsigned char*)malloc(cap);
    bulatlz_cctx*  ctx = bulatlz_cctx_create();
    if (!src || !dst || !ctx) {
        bulatlz_cctx_destroy(ctx);
        free(dst);
        free(src);
        return 1;
    }

    memset(src, 'B', 1024u + ov);
    size_t out_sz = 0u;
    const bulatlz_status st = bulatlz_compress(ctx, &p, src, 1024u, ov, dst, cap, &out_sz, NULL);
    int rc = 0;
    if (bulatlz_detect_isa() == BULATLZ_ISA_X86_64_V3) {
        bulatlz_cctx_info info;
        if (st != BULATLZ_OK || out_sz == 0u ||
            bulatlz_cctx_get_info(ctx, &info) != BULATLZ_OK ||
            info.ht3_bits != 10u || info.ht3_table_bytes != 8192u) {
            rc = 2;
        }
    } else {
        if (st != BULATLZ_ERR_UNSUPPORTED) {
            rc = 3;
        }
    }

    printf("consumer_c: OK (version=%s, status=%s, out=%zu)\n",
           bulatlz_version_string(), bulatlz_status_string(st), out_sz);
    bulatlz_cctx_destroy(ctx);
    free(dst);
    free(src);
    return rc;
}
