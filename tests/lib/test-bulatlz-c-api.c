/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */
/*
 * Pure C11 public ABI consumer test (strictly isolated to include/bulatlz.h).
 * Coverage: ABI layout _Static_asserts, version/level/sentinel macros,
 * compress_bound/recommended_input_overrun guards, NULL/invalid-param/ISA checks,
 * get_info INVALID_STATE & zeroing on error, DEFLATE & Zstd Pass 4 smoke compress
 * with cctx reuse (incl. src_overrun == 0 & ht3_bits/ht3_table_bytes), small-input
 * & >4 GiB level sizing, Zstd XXH64 checksum, and multi-step / MT C API (reset,
 * compress_begin/chunk, zstd_write_frame_header, bulatlz_xxh64_*, INVALID_STATE).
 */

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <bulatlz.h>

_Static_assert(BULATLZ_CONTENTSIZE_UNKNOWN == UINT64_MAX,
               "unknown size sentinel must be UINT64_MAX");
_Static_assert(sizeof(bulatlz_params) == 52u, "bulatlz_params size must be 52 bytes");
_Static_assert(offsetof(bulatlz_params, codec) == 0u, "bulatlz_params.codec offset");
_Static_assert(offsetof(bulatlz_params, pass) == 4u, "bulatlz_params.pass offset");
_Static_assert(offsetof(bulatlz_params, isa) == 8u, "bulatlz_params.isa offset");
_Static_assert(offsetof(bulatlz_params, content_checksum) == 44u, "bulatlz_params.content_checksum offset");
_Static_assert(offsetof(bulatlz_params, ht3_bits) == 48u, "bulatlz_params.ht3_bits offset");
_Static_assert(sizeof(bulatlz_cctx_info) == 40u, "bulatlz_cctx_info size must be 40 bytes");
_Static_assert(offsetof(bulatlz_cctx_info, batch_cand_cap) == 24u, "bulatlz_cctx_info.batch_cand_cap offset");
_Static_assert(offsetof(bulatlz_cctx_info, ht3_bits) == 28u, "bulatlz_cctx_info.ht3_bits offset");
_Static_assert(offsetof(bulatlz_cctx_info, ht3_table_bytes) == 32u, "bulatlz_cctx_info.ht3_table_bytes offset");
_Static_assert(offsetof(bulatlz_stats, compressed_size) == 64u, "bulatlz_stats.compressed_size offset");
_Static_assert(offsetof(bulatlz_stats, cost_bit_scale) == 72u, "bulatlz_stats.cost_bit_scale offset");
_Static_assert(sizeof(bulatlz_xxh64) == 88u, "bulatlz_xxh64 size must be 88 bytes");

int main(void) {
    assert(bulatlz_version_number() == (uint32_t)BULATLZ_VERSION_NUMBER);
    assert(BULATLZ_VERSION_NUMBER ==
           ((BULATLZ_VERSION_MAJOR * 100 * 100) + (BULATLZ_VERSION_MINOR * 100) + BULATLZ_VERSION_PATCH));
    assert(strcmp(bulatlz_version_string(), BULATLZ_VERSION_STRING) == 0);
    assert(strlen(bulatlz_version_string()) > 0u);

    assert(bulatlz_compress_bound(NULL, 1024u) == 0u);
    {
        bulatlz_params bp;
        memset(&bp, 0, sizeof(bp));
        bp.codec = BULATLZ_CODEC_DEFLATE;
        assert(bulatlz_compress_bound(&bp, SIZE_MAX) == 0u);
        bp.block_size = 1u;
        assert(bulatlz_compress_bound(&bp, SIZE_MAX - 1u) == 0u);
        assert(bulatlz_compress_bound(&bp, (SIZE_MAX / 4u) + 1u) == 0u);

        memset(&bp, 0, sizeof(bp));
        bp.codec = BULATLZ_CODEC_ZSTD;
        assert(bulatlz_compress_bound(&bp, SIZE_MAX) == 0u);
        bp.block_size = 1u;
        assert(bulatlz_compress_bound(&bp, SIZE_MAX - 1u) == 0u);
        assert(bulatlz_compress_bound(&bp, (SIZE_MAX / 4u) + 1u) == 0u);
        bp.block_size = 131073u;
        assert(bulatlz_compress_bound(&bp, 1024u) == 0u);
    }

    assert(bulatlz_min_level() == BULATLZ_MIN_LEVEL && BULATLZ_MIN_LEVEL == 8);
    assert(bulatlz_max_level() == BULATLZ_MAX_LEVEL && BULATLZ_MAX_LEVEL == 15);
    assert(bulatlz_default_level() == BULATLZ_DEFAULT_LEVEL && BULATLZ_DEFAULT_LEVEL == 15);

    bulatlz_params params;
    assert(bulatlz_params_init_default(NULL, BULATLZ_CODEC_DEFLATE) == BULATLZ_ERR_INVALID_ARG);
    assert(bulatlz_params_init_default(&params, (bulatlz_codec)0) == BULATLZ_ERR_INVALID_PARAM);
    assert(params.codec == 0u);
    assert(params.max_match_len == 0u);
    assert(bulatlz_params_init_default(&params, (bulatlz_codec)99) == BULATLZ_ERR_INVALID_PARAM);
    assert(params.codec == 0u);
    assert(bulatlz_params_init_default(&params, BULATLZ_CODEC_DEFLATE) == BULATLZ_OK);
    assert(params.codec == BULATLZ_CODEC_DEFLATE);
    assert(params.pass == BULATLZ_PASS_ENCODE);
    assert(params.isa == BULATLZ_ISA_AUTO);
    assert(params.min_match_len == 3u);
    assert(params.parser_k == 3u);
    assert(params.content_checksum == 0u);
    assert(params.ht3_bits == 13u);
    assert(bulatlz_recommended_input_overrun(NULL) == 0u);
    {
        bulatlz_params op;
        memset(&op, 0, sizeof(op));
        op.codec         = BULATLZ_CODEC_DEFLATE;
        op.max_match_len = UINT32_MAX;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);
        op.max_match_len = 0u;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);
        op.max_match_len = 32u;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);

        op.codec         = BULATLZ_CODEC_ZSTD;
        op.max_match_len = UINT32_MAX;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);
        op.max_match_len = 0u;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);
        op.max_match_len = 64u;
        assert(bulatlz_recommended_input_overrun(&op) == 128u);
    }

    /* Level preset API checks via pure C11 */
    {
        const bulatlz_stream_flags sf = BULATLZ_STREAM_DEFAULT;
        bulatlz_params             lp;
        assert(sf == 0u);
        assert(bulatlz_params_init_level(NULL, BULATLZ_CODEC_ZSTD, 10, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_ARG);
        lp.max_match_len = 512u;
        assert(bulatlz_params_init_level(&lp, (bulatlz_codec)0, 10, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_PARAM);
        assert(lp.codec == 0u && lp.max_match_len == 0u);
        lp.max_match_len = 512u;
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_ZSTD, 7, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_PARAM);
        assert(lp.codec == 0u && lp.max_match_len == 0u);
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_ZSTD, 16, BULATLZ_CONTENTSIZE_UNKNOWN)
               == BULATLZ_ERR_INVALID_PARAM);

        bulatlz_params lp0, lp15, lp4g;
        assert(bulatlz_params_init_level(&lp0, BULATLZ_CODEC_ZSTD, 0, BULATLZ_CONTENTSIZE_UNKNOWN) == BULATLZ_OK);
        assert(bulatlz_params_init_level(&lp15, BULATLZ_CODEC_ZSTD, 15, BULATLZ_CONTENTSIZE_UNKNOWN) == BULATLZ_OK);
        assert(bulatlz_params_init_level(&lp4g, BULATLZ_CODEC_ZSTD, 15, (uint64_t)1u << 32) == BULATLZ_OK);
        assert(memcmp(&lp0, &lp15, sizeof(bulatlz_params)) == 0);
        assert(memcmp(&lp4g, &lp15, sizeof(bulatlz_params)) == 0);
        assert(lp15.dict_size == (4u << 20));
        assert(lp15.chain_len == 32u);
        assert(lp15.hash_bits == 18u);
        assert(lp15.min_match_len == 3u);
        assert(lp15.parser_k == 3u);
        assert(lp15.ht3_bits == 14u);

        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_ZSTD, 8, BULATLZ_CONTENTSIZE_UNKNOWN) == BULATLZ_OK);
        assert(lp.chain_len == 8u && lp.parser_k == 2u && lp.ht3_bits == 14u);
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_DEFLATE, 8, BULATLZ_CONTENTSIZE_UNKNOWN) == BULATLZ_OK);
        assert(lp.chain_len == 8u && lp.min_match_len == 3u && lp.parser_k == 3u && lp.ht3_bits == 13u);

        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_ZSTD, 15, 0u) == BULATLZ_OK);
        assert(lp.dict_size == 1u && lp.hash_bits == 1u && lp.ht3_bits == 1u);
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_DEFLATE, 15, 0u) == BULATLZ_OK);
        assert(lp.dict_size == 1u && lp.hash_bits == 1u && lp.ht3_bits == 1u);
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_DEFLATE, 15, 4096u) == BULATLZ_OK);
        assert(lp.ht3_bits == 12u);
        assert(bulatlz_params_init_level(&lp, BULATLZ_CODEC_DEFLATE, 15, 4097u) == BULATLZ_OK);
        assert(lp.ht3_bits == 13u);
    }

    assert(BULATLZ_ERR_INVALID_STATE == 7);
    assert(strcmp(bulatlz_status_string(BULATLZ_ERR_INVALID_STATE), "invalid context state") == 0);
    assert(strlen(bulatlz_status_string((bulatlz_status)999)) > 0u);

    /* ISA-independent C11 smoke checks for bulatlz_zstd_write_frame_header() and bulatlz_xxh64_* */
    {
        bulatlz_params zp;
        uint8_t        hdr[BULATLZ_ZSTD_FRAME_HEADER_MAX];
        size_t         hdr_sz = 99u;
        bulatlz_xxh64  xxh;
        static const char msg[] = "bulatlz-c11-xxh64";

        assert(bulatlz_params_init_default(&zp, BULATLZ_CODEC_ZSTD) == BULATLZ_OK);
        assert(bulatlz_zstd_write_frame_header(&zp, BULATLZ_CONTENTSIZE_UNKNOWN, hdr, sizeof(hdr), &hdr_sz)
               == BULATLZ_OK);
        assert(hdr_sz == 6u);
        assert(bulatlz_zstd_write_frame_header(&params, 0u, hdr, sizeof(hdr), &hdr_sz) == BULATLZ_ERR_INVALID_PARAM);
        assert(hdr_sz == 0u);

        bulatlz_xxh64_init(NULL);
        bulatlz_xxh64_update(NULL, msg, sizeof(msg) - 1u);
        assert(bulatlz_xxh64_digest(NULL) == 0u);

        bulatlz_xxh64_init(&xxh);
        assert(bulatlz_xxh64_digest(&xxh) == 0xEF46DB3751D8E999ULL);
        bulatlz_xxh64_update(&xxh, msg, 7u);
        bulatlz_xxh64_update(&xxh, msg + 7u, (sizeof(msg) - 1u) - 7u);
        {
            const uint64_t d1 = bulatlz_xxh64_digest(&xxh);
            const uint64_t d2 = bulatlz_xxh64_digest(&xxh);
            assert(d1 == d2 && d1 != 0xEF46DB3751D8E999ULL);
        }
    }

    bulatlz_cctx* cctx = bulatlz_cctx_create();
    assert(cctx != NULL);

    /* Unprepared context and NULL context must zero *out_info on error */
    {
        bulatlz_cctx_info info;
        memset(&info, 0xA5, sizeof(info));
        assert(bulatlz_cctx_get_info(NULL, &info) == BULATLZ_ERR_INVALID_ARG);
        assert(info.hash_table_bytes == 0u && info.hash_table_rows == 0u && info.hash_bits == 0u &&
               info.pass1_prefetch == 0u && info.batch_cand_cap == 0u &&
               info.ht3_bits == 0u && info.ht3_table_bytes == 0u);

        memset(&info, 0xA5, sizeof(info));
        assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_ERR_INVALID_STATE);
        assert(info.hash_table_bytes == 0u && info.hash_table_rows == 0u && info.hash_bits == 0u &&
               info.pass1_prefetch == 0u && info.batch_cand_cap == 0u &&
               info.ht3_bits == 0u && info.ht3_table_bytes == 0u);
    }

    /* NULL params, zero-initialized params (codec == 0), and unknown codec checks via pure C11 API */
    {
        uint8_t       dummy_buf[16] = {0};
        size_t        null_out      = 42u;
        bulatlz_stats null_stats;
        memset(&null_stats, 0xFF, sizeof(null_stats));
        assert(bulatlz_cctx_prepare(cctx, NULL, 0u) == BULATLZ_ERR_INVALID_ARG);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bulatlz_cctx_reset(NULL);
        bulatlz_cctx_reset(cctx);
        assert(strcmp(bulatlz_cctx_error_message(cctx), "") == 0);
        assert(bulatlz_compress_begin(NULL, &params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_INVALID_ARG);
        assert(bulatlz_compress_begin(cctx, NULL, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_INVALID_ARG);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        assert(bulatlz_compress_chunk(cctx, dummy_buf, 0u, 0u, 0u, dummy_buf, sizeof(dummy_buf),
                                      &null_out, BULATLZ_END_CONTINUE, &null_stats)
               == BULATLZ_ERR_INVALID_STATE);
        assert(null_out == 0u && null_stats.compressed_size == 0u);
        null_out = 42u;
        memset(&null_stats, 0xFF, sizeof(null_stats));
        assert(bulatlz_compress(cctx, NULL, dummy_buf, 0u, 0u, dummy_buf, sizeof(dummy_buf), &null_out, &null_stats)
               == BULATLZ_ERR_INVALID_ARG);
        assert(null_out == 0u);
        assert(null_stats.compressed_size == 0u);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
    }

    bulatlz_params zero_params;
    memset(&zero_params, 0, sizeof(zero_params));
    assert(bulatlz_recommended_input_overrun(&zero_params) == 0u);
    assert(bulatlz_compress_bound(&zero_params, 1024u) == 0u);
    assert(bulatlz_cctx_prepare(cctx, &zero_params, 0u) == BULATLZ_ERR_INVALID_PARAM);
    assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

    bulatlz_params bad_codec = params;
    bad_codec.codec = 99u;
    assert(bulatlz_recommended_input_overrun(&bad_codec) == 0u);
    assert(bulatlz_compress_bound(&bad_codec, 1024u) == 0u);
    assert(bulatlz_cctx_prepare(cctx, &bad_codec, 0u) == BULATLZ_ERR_INVALID_PARAM);
    assert(bulatlz_compress_begin(cctx, &bad_codec, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
           == BULATLZ_ERR_INVALID_PARAM);
    assert(bulatlz_compress_begin(cctx, &params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_RAW_BLOCKS)
           == BULATLZ_ERR_INVALID_PARAM);
    assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

    /* ISA selection checks via pure C11 API */
    bulatlz_params no_isa = params;
    no_isa.isa = BULATLZ_ISA_NONE;
    assert(bulatlz_cctx_prepare(cctx, &no_isa, 0u) == BULATLZ_ERR_UNSUPPORTED);
    assert(bulatlz_compress_begin(cctx, &no_isa, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
           == BULATLZ_ERR_UNSUPPORTED);
    assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

    bulatlz_params bad_isa = params;
    bad_isa.isa = 99u;
    assert(bulatlz_cctx_prepare(cctx, &bad_isa, 0u) == BULATLZ_ERR_INVALID_PARAM);
    assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

    const bulatlz_isa detected_isa = bulatlz_detect_isa();
#ifdef BULATLZ_HAS_ASM
    assert(detected_isa == BULATLZ_ISA_X86_64_V3 || detected_isa == BULATLZ_ISA_NONE);
#else
    assert(detected_isa == BULATLZ_ISA_NONE);
#endif

    if (detected_isa == BULATLZ_ISA_X86_64_V3) {
        /* Invalid parameter check via pure C11 API */
        bulatlz_params bad = params;
        bad.min_match_len = 2u;
        assert(bulatlz_cctx_prepare(cctx, &bad, 0u) == BULATLZ_ERR_INVALID_PARAM);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bad.min_match_len = 6u;
        assert(bulatlz_cctx_prepare(cctx, &bad, 0u) == BULATLZ_ERR_INVALID_PARAM);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bad          = params;
        bad.ht3_bits = 25u; /* ht3_bits > 24 rejected */
        assert(bulatlz_cctx_prepare(cctx, &bad, 0u) == BULATLZ_ERR_INVALID_PARAM);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bad          = params;
        bad.parser_k = 1u; /* K < 2 rejected */
        assert(bulatlz_cctx_prepare(cctx, &bad, 0u) == BULATLZ_ERR_INVALID_PARAM);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bad.parser_k = 2u; /* K == 2 accepted on DEFLATE */
        assert(bulatlz_cctx_prepare(cctx, &bad, 0u) == BULATLZ_OK);
        const size_t src_size = 8192u;
        const size_t overrun  = bulatlz_recommended_input_overrun(&params);
        assert(overrun == 128u);
        uint8_t* src          = (uint8_t*)calloc(src_size + overrun, 1u);
        assert(src != NULL);
        for (size_t i = 0u; i < src_size; ++i) {
            src[i] = (uint8_t)('a' + (i % 13u));
        }

        assert(bulatlz_cctx_prepare(cctx, &params, src_size) == BULATLZ_OK);

        bulatlz_cctx_info info;
        assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
        assert(info.hash_bits == 11u);
        assert(info.pass1_prefetch == 2u);
        assert(info.hash_table_bytes == 131072u);
        assert(info.ht3_bits == 13u && info.ht3_table_bytes == 65536u);

        /* Zero-initialized DEFLATE params resolve to N=3 (Pass 1 N=4, D=2, ht3=64 KiB); N=4/N=5 report ht3=0 */
        {
            bulatlz_params dzero;
            memset(&dzero, 0, sizeof(dzero));
            dzero.codec = BULATLZ_CODEC_DEFLATE;
            assert(bulatlz_cctx_prepare(cctx, &dzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 2u && info.ht3_bits == 13u && info.ht3_table_bytes == 65536u);

            dzero.min_match_len = 4u;
            assert(bulatlz_cctx_prepare(cctx, &dzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 2u && info.ht3_bits == 0u && info.ht3_table_bytes == 0u);

            dzero.min_match_len = 5u;
            assert(bulatlz_cctx_prepare(cctx, &dzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 64u && info.ht3_bits == 0u && info.ht3_table_bytes == 0u);
        }

        const size_t dst_cap = bulatlz_compress_bound(&params, src_size);
        assert(dst_cap > src_size);
        uint8_t* dst1 = (uint8_t*)malloc(dst_cap);
        uint8_t* dst2 = (uint8_t*)malloc(dst_cap);
        assert(dst1 != NULL && dst2 != NULL);

        size_t out1 = 0u;
        size_t out2 = 0u;
        bulatlz_stats stats;
        assert(bulatlz_compress(cctx, &params, src, src_size, overrun, dst1, dst_cap, &out1, &stats) == BULATLZ_OK);
        assert(out1 > 0u && out1 < src_size);
        assert(stats.compressed_size == out1);
        assert(stats.blocks == 1u);

        /* Optional src_overrun == 0 produces bit-identical output */
        assert(bulatlz_compress(cctx, &params, src, src_size, 0u, dst2, dst_cap, &out2, NULL) == BULATLZ_OK);
        assert(out1 == out2);
        assert(memcmp(dst1, dst2, out1) == 0);

        /* Non-default DEFLATE ht3_bits=16 smoke check */
        {
            bulatlz_params dht16 = params;
            size_t         dht_out = 0u;
            dht16.ht3_bits         = 16u;
            assert(bulatlz_compress(cctx, &dht16, src, src_size, overrun, dst2, dst_cap, &dht_out, NULL)
                   == BULATLZ_OK);
            assert(dht_out > 0u && dht_out < src_size);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.ht3_bits == 16u && info.ht3_table_bytes == 524288u);
        }

        /* Reuse the same cctx with explicit X86_64_V3 and NULL stats; verify bit-identical output */
        bulatlz_params v3_params = params;
        v3_params.isa = BULATLZ_ISA_X86_64_V3;
        assert(bulatlz_compress(cctx, &v3_params, src, src_size, overrun, dst2, dst_cap, &out2, NULL) == BULATLZ_OK);
        assert(out1 == out2);
        assert(memcmp(dst1, dst2, out1) == 0);

        /* Insufficient destination capacity check */
        size_t tiny_out = 99u;
        assert(bulatlz_compress(cctx, &params, src, src_size, overrun, dst1, 1u, &tiny_out, NULL)
               == BULATLZ_ERR_DST_TOO_SMALL);
        assert(tiny_out == 0u);

        /* Zstd Pass 4 smoke test via pure C11 API (reusing the same cctx) */
        bulatlz_params zparams;
        assert(bulatlz_params_init_default(&zparams, BULATLZ_CODEC_ZSTD) == BULATLZ_OK);
        assert(zparams.codec == BULATLZ_CODEC_ZSTD);
        assert(zparams.pass == BULATLZ_PASS_ENCODE);
        assert(zparams.isa == BULATLZ_ISA_AUTO);
        assert(zparams.min_match_len == 3u);
        assert(zparams.parser_k == 2u);
        assert(zparams.content_checksum == 0u);
        assert(zparams.ht3_bits == 14u);
        const size_t zoverrun = bulatlz_recommended_input_overrun(&zparams);
        assert(zoverrun == 128u);

        const size_t zcap = bulatlz_compress_bound(&zparams, src_size);
        assert(zcap > src_size);
        uint8_t* zdst1 = (uint8_t*)malloc(zcap);
        uint8_t* zdst2 = (uint8_t*)malloc(zcap);
        assert(zdst1 != NULL && zdst2 != NULL);

        assert(bulatlz_cctx_prepare(cctx, &zparams, src_size) == BULATLZ_OK);
        assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
        assert(info.pass1_prefetch == 64u);
        assert(info.hash_table_bytes == (1u << 20));
        assert(info.ht3_bits == 14u && info.ht3_table_bytes == 131072u);

        /* Zero-initialized Zstd params resolve to N=3 (Pass 1 N=5, D=64, K=2, ht3=128 KiB); N=4/N=5 report ht3=0 */
        {
            bulatlz_params zzero;
            memset(&zzero, 0, sizeof(zzero));
            zzero.codec = BULATLZ_CODEC_ZSTD;
            assert(bulatlz_cctx_prepare(cctx, &zzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 64u && info.ht3_bits == 14u && info.ht3_table_bytes == 131072u);

            zzero.min_match_len = 4u;
            assert(bulatlz_cctx_prepare(cctx, &zzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 2u && info.ht3_bits == 0u && info.ht3_table_bytes == 0u);

            zzero.min_match_len = 5u;
            assert(bulatlz_cctx_prepare(cctx, &zzero, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.pass1_prefetch == 64u && info.ht3_bits == 0u && info.ht3_table_bytes == 0u);

            bulatlz_params zbad_ht3 = zparams;
            zbad_ht3.ht3_bits       = 25u;
            assert(bulatlz_cctx_prepare(cctx, &zbad_ht3, src_size) == BULATLZ_ERR_INVALID_PARAM);
            assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        }

        size_t zout1 = 0u, zout2 = 0u;
        bulatlz_stats zstats;
        assert(bulatlz_compress(cctx, &zparams, src, src_size, zoverrun, zdst1, zcap, &zout1, &zstats) == BULATLZ_OK);
        assert(zout1 > 0u && zout1 < src_size);
        assert(zstats.compressed_size == zout1);
        assert(zstats.blocks == 1u);

        /* Optional src_overrun == 0 produces bit-identical Zstd output */
        assert(bulatlz_compress(cctx, &zparams, src, src_size, 0u, zdst2, zcap, &zout2, NULL) == BULATLZ_OK);
        assert(zout1 == zout2);
        assert(memcmp(zdst1, zdst2, zout1) == 0);

        zparams.isa = BULATLZ_ISA_X86_64_V3;
        assert(bulatlz_compress(cctx, &zparams, src, src_size, zoverrun, zdst2, zcap, &zout2, NULL) == BULATLZ_OK);
        assert(zout1 == zout2);
        assert(memcmp(zdst1, zdst2, zout1) == 0);

        /* Zstd level 10 with automatic small-input downsizing for 8192 B (ratio 4 -> 32 KiB table, ht3=64 KiB) */
        {
            bulatlz_params zlvl;
            size_t         zlvl_out = 0u;
            assert(bulatlz_params_init_level(&zlvl, BULATLZ_CODEC_ZSTD, 10, src_size) == BULATLZ_OK);
            assert(zlvl.dict_size == src_size);
            assert(zlvl.chain_len == 8u);
            assert(zlvl.min_match_len == 3u);
            assert(zlvl.parser_k == 2u);
            assert(zlvl.ht3_bits == 13u);
            assert(bulatlz_cctx_prepare(cctx, &zlvl, src_size) == BULATLZ_OK);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.hash_table_bytes == 32768u);
            assert(info.pass1_prefetch == 64u);
            assert(info.ht3_bits == 13u && info.ht3_table_bytes == 65536u);
            assert(bulatlz_compress(cctx, &zlvl, src, src_size, zoverrun, zdst1, zcap, &zlvl_out, NULL)
                   == BULATLZ_OK);
            assert(zlvl_out > 0u && zlvl_out < src_size);

            bulatlz_params zht16 = zparams;
            zht16.ht3_bits       = 16u;
            assert(bulatlz_compress(cctx, &zht16, src, src_size, zoverrun, zdst2, zcap, &zlvl_out, NULL)
                   == BULATLZ_OK);
            assert(zlvl_out > 0u && zlvl_out < src_size);
            assert(bulatlz_cctx_get_info(cctx, &info) == BULATLZ_OK);
            assert(info.ht3_bits == 16u && info.ht3_table_bytes == 524288u);
        }

        /* content_checksum validation & Zstd XXH64 checksum via pure C11 API */
        {
            bulatlz_params bad_cs = params;
            bad_cs.content_checksum = 1u; /* DEFLATE does not support content_checksum */
            assert(bulatlz_cctx_prepare(cctx, &bad_cs, src_size) == BULATLZ_ERR_INVALID_PARAM);
            assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

            bulatlz_params bad_cs_val = zparams;
            bad_cs_val.content_checksum = 2u;
            assert(bulatlz_cctx_prepare(cctx, &bad_cs_val, src_size) == BULATLZ_ERR_INVALID_PARAM);
            assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);

            bulatlz_params zcs = zparams;
            zcs.content_checksum = 1u;
            size_t zcs_out = 0u;
            assert(bulatlz_compress(cctx, &zcs, src, src_size, zoverrun, zdst2, zcap, &zcs_out, NULL)
                   == BULATLZ_OK);
            assert(zcs_out == zout1 + 4u);
            assert(((zdst1[4] >> 2) & 1u) == 0u);
            assert(((zdst2[4] >> 2) & 1u) == 1u);
            assert(memcmp(zdst1 + 5u, zdst2 + 5u, zout1 - 5u) == 0);
        }

        size_t ztiny = 77u;
        assert(bulatlz_compress(cctx, &zparams, src, src_size, zoverrun, zdst1, 1u, &ztiny, NULL)
               == BULATLZ_ERR_DST_TOO_SMALL);
        assert(ztiny == 0u);

        /* Pure C11 multi-step streaming & MT raw-blocks smoke checks */
        {
            const size_t half = 2048u;
            uint8_t*     pbuf = (uint8_t*)calloc(half * 2u + overrun, 1u);
            uint32_t     rng  = 0x13579BDFu;
            size_t       i;
            assert(pbuf != NULL);
            for (i = 0u; i < half; ++i) {
                rng     = rng * 1664525u + 1013904223u;
                pbuf[i] = (uint8_t)(rng >> 24);
            }
            memcpy(pbuf + half, pbuf, half);

            /* DEFLATE 2-chunk streaming with CONTINUE + FLUSH + 0-byte FINISH */
            {
                size_t c0 = 0u, c1 = 0u, c2 = 0u;
                assert(bulatlz_compress_begin(cctx, &params, half * 2u, BULATLZ_STREAM_DEFAULT) == BULATLZ_OK);
                assert(bulatlz_compress_chunk(cctx, pbuf, 0u, half, overrun, dst1, dst_cap, &c0,
                                              (bulatlz_end_op)99, NULL) == BULATLZ_ERR_INVALID_ARG);
                assert(bulatlz_compress_chunk(cctx, pbuf, 0u, half, overrun, dst1, dst_cap, &c0,
                                              BULATLZ_END_CONTINUE, NULL) == BULATLZ_OK);
                assert(c0 > 0u);
                assert(bulatlz_compress_chunk(cctx, pbuf, half, half, overrun, dst2, dst_cap, &c1,
                                              BULATLZ_END_FLUSH, NULL) == BULATLZ_OK);
                assert(c1 > 0u && c1 * 4u < c0);
                assert(bulatlz_compress_chunk(cctx, NULL, 0u, 0u, 0u, dst2, dst_cap, &c2,
                                              BULATLZ_END_FINISH, NULL) == BULATLZ_OK);
                assert(c2 >= 2u);
                assert(bulatlz_compress_chunk(cctx, NULL, 0u, 0u, 0u, dst2, dst_cap, &c2,
                                              BULATLZ_END_CONTINUE, NULL) == BULATLZ_ERR_INVALID_STATE);
            }

            /* Zstd external-MT RAW_BLOCKS + frame header + reset */
            {
                uint8_t hdr[BULATLZ_ZSTD_FRAME_HEADER_MAX];
                size_t  hdr_sz = 0u, b0 = 0u, b1 = 0u;
                assert(bulatlz_zstd_write_frame_header(&zparams, half * 2u, hdr, sizeof(hdr), &hdr_sz) == BULATLZ_OK);
                assert(hdr_sz >= 6u);
                assert(bulatlz_compress_begin(cctx, &zparams, half * 2u, BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
                assert(bulatlz_compress_chunk(cctx, pbuf, 0u, half, zoverrun, zdst1, zcap, &b0,
                                              BULATLZ_END_CONTINUE, NULL) == BULATLZ_OK);
                assert(b0 > 0u);
                bulatlz_cctx_reset(cctx);
                assert(bulatlz_compress_chunk(cctx, NULL, 0u, 0u, 0u, zdst1, zcap, &b1,
                                              BULATLZ_END_CONTINUE, NULL) == BULATLZ_ERR_INVALID_STATE);
                assert(bulatlz_compress_begin(cctx, &zparams, half * 2u, BULATLZ_STREAM_RAW_BLOCKS) == BULATLZ_OK);
                assert(bulatlz_compress_chunk(cctx, pbuf, half, half, zoverrun, zdst2, zcap, &b1,
                                              BULATLZ_END_FINISH, NULL) == BULATLZ_OK);
                assert(b1 > 0u && b1 * 4u < b0);
            }

            free(pbuf);
        }

        free(zdst2);
        free(zdst1);
        free(dst2);
        free(dst1);
        free(src);
    } else {
        assert(bulatlz_cctx_prepare(cctx, &params, 0u) == BULATLZ_ERR_UNSUPPORTED);
        assert(bulatlz_compress_begin(cctx, &params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_UNSUPPORTED);
        assert(strlen(bulatlz_cctx_error_message(cctx)) > 0u);
        bulatlz_params v3_params = params;
        v3_params.isa            = BULATLZ_ISA_X86_64_V3;
        assert(bulatlz_cctx_prepare(cctx, &v3_params, 0u) == BULATLZ_ERR_UNSUPPORTED);
        assert(bulatlz_compress_begin(cctx, &v3_params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_UNSUPPORTED);
        bulatlz_params zparams;
        bulatlz_params_init_default(&zparams, BULATLZ_CODEC_ZSTD);
        assert(bulatlz_cctx_prepare(cctx, &zparams, 0u) == BULATLZ_ERR_UNSUPPORTED);
        assert(bulatlz_compress_begin(cctx, &zparams, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_UNSUPPORTED);
        zparams.isa = BULATLZ_ISA_X86_64_V3;
        assert(bulatlz_cctx_prepare(cctx, &zparams, 0u) == BULATLZ_ERR_UNSUPPORTED);
        assert(bulatlz_compress_begin(cctx, &zparams, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)
               == BULATLZ_ERR_UNSUPPORTED);
#ifdef BULATLZ_HAS_ASM
        printf("test-bulatlz-c-api: SKIPPED AVX2 compression tests (CPU does not support x86-64-v3)\n");
#endif
    }

    bulatlz_cctx_destroy(cctx);
    printf("test-bulatlz-c-api: ALL PASSED\n");
    return 0;
}
