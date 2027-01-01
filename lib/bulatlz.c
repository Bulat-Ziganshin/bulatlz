/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "bulatlz.h"
#include "common/bits.h"
#include "common/cpu_features.h"
#include "common/pipeline_common.h"
#include "deflate/deflate_pipeline.h"
#include "zstd/zstd_pipeline.h"

struct bulatlz_cctx {
    bulatlz_mf_workspace     ws;
    bulatlz_deflate_pipeline deflate;
    bulatlz_zstd_pipeline    zstd;
    void*                    raw_alloc;
};

BULATLZ_STATIC_ASSERT(offsetof(struct bulatlz_cctx, deflate.parser_prices) % 32u == 0u,
                      "deflate.parser_prices must be 32-byte aligned inside bulatlz_cctx");
BULATLZ_STATIC_ASSERT(offsetof(struct bulatlz_cctx, zstd.parser_prices) % 32u == 0u,
                      "zstd.parser_prices must be 32-byte aligned inside bulatlz_cctx");
BULATLZ_STATIC_ASSERT(sizeof(bulatlz_xxh64) == 11u * sizeof(uint64_t),
                      "bulatlz_xxh64 size must match bzs_xxh64 state");

static const bulatlz_codec_ops* bulatlz_get_codec_ops(uint32_t codec) {
    if (codec == (uint32_t)BULATLZ_CODEC_DEFLATE) {
        return bulatlz_deflate_codec_ops();
    }
    if (codec == (uint32_t)BULATLZ_CODEC_ZSTD) {
        return bulatlz_zstd_codec_ops();
    }
    return NULL;
}

static void* bulatlz_cctx_codec_pipe(struct bulatlz_cctx* cctx, bulatlz_codec codec) {
    return (codec == BULATLZ_CODEC_ZSTD) ? (void*)&cctx->zstd : (void*)&cctx->deflate;
}

BULATLZ_API uint32_t bulatlz_version_number(void) {
    return (uint32_t)BULATLZ_VERSION_NUMBER;
}

BULATLZ_API const char* bulatlz_version_string(void) {
    return BULATLZ_VERSION_STRING;
}

BULATLZ_API int bulatlz_min_level(void) {
    return BULATLZ_MIN_LEVEL;
}

BULATLZ_API int bulatlz_max_level(void) {
    return BULATLZ_MAX_LEVEL;
}

BULATLZ_API int bulatlz_default_level(void) {
    return BULATLZ_DEFAULT_LEVEL;
}

BULATLZ_API bulatlz_status bulatlz_params_init_default(bulatlz_params* params, bulatlz_codec codec) {
    const bulatlz_codec_ops*  ops;
    const bulatlz_codec_spec* spec;
    if (params == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    memset(params, 0, sizeof(*params));
    ops = bulatlz_get_codec_ops((uint32_t)codec);
    if (ops == NULL) {
        return BULATLZ_ERR_INVALID_PARAM;
    }
    spec                     = ops->spec;
    params->codec            = (uint32_t)codec;
    params->pass             = (uint32_t)BULATLZ_PASS_ENCODE;
    params->isa              = (uint32_t)BULATLZ_ISA_AUTO;
    params->dict_size        = spec->default_dict_size;
    params->hash_bits        = 0u; /* Auto from spec->default_hash_budget */
    params->block_size       = spec->default_block_size;
    params->min_match_len    = spec->default_min_match_len;
    params->max_match_len    = spec->default_max_match_len;
    params->chain_len        = spec->default_chain_len;
    params->fast_match_len   = spec->default_fast_match_len;
    params->parser_k         = (spec->default_chain_len == 8u)
                                   ? spec->default_parser_k_w8
                                   : spec->default_parser_k;
    params->content_checksum = 0u;
    params->ht3_bits         = spec->default_ht3_bits;
    return BULATLZ_OK;
}

BULATLZ_API bulatlz_status bulatlz_params_init_level(bulatlz_params* params,
                                                     bulatlz_codec   codec,
                                                     int             level,
                                                     uint64_t        src_size) {
    const bulatlz_codec_ops*    ops;
    const bulatlz_codec_spec*   spec;
    const bulatlz_level_preset* preset;
    uint32_t                    dict_size;
    uint32_t                    hash_bits;
    uint32_t                    ht3_bits = 0u;

    if (params == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    memset(params, 0, sizeof(*params));
    ops = bulatlz_get_codec_ops((uint32_t)codec);
    if (ops == NULL) {
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if (level == 0) {
        level = BULATLZ_DEFAULT_LEVEL;
    }
    if (level < BULATLZ_MIN_LEVEL || level > BULATLZ_MAX_LEVEL) {
        return BULATLZ_ERR_INVALID_PARAM;
    }

    spec   = ops->spec;
    preset = &ops->level_presets[level - BULATLZ_MIN_LEVEL];

    if (src_size == 0u) {
        dict_size = 1u;
        hash_bits = 1u;
    } else if (src_size != BULATLZ_CONTENTSIZE_UNKNOWN && src_size < (uint64_t)preset->dict_size) {
        const uint64_t ratio    = preset->hash_bytes / (uint64_t)preset->dict_size;
        const uint64_t eff_rat  = (ratio > 1u) ? ratio : 1u;
        const uint64_t floor_sz = (src_size > 1024u) ? src_size : 1024u;
        const uint64_t scaled   = bulatlz_next_pow2(floor_sz) * eff_rat;
        const uint64_t target   = (scaled < preset->hash_bytes) ? scaled : preset->hash_bytes;
        dict_size               = (uint32_t)src_size;
        hash_bits               = bulatlz_calc_hash_bits(target, preset->chain_len);
    } else {
        dict_size = preset->dict_size;
        hash_bits = bulatlz_calc_hash_bits(preset->hash_bytes, preset->chain_len);
    }

    if (preset->ht3_bits != 0u) {
        if (src_size == 0u) {
            ht3_bits = BULATLZ_OPT_ZSTD_HT3_MIN_BITS;
        } else if (src_size != BULATLZ_CONTENTSIZE_UNKNOWN &&
                   src_size < ((uint64_t)1u << preset->ht3_bits)) {
            const uint64_t floor_sz    = (src_size > 1024u) ? src_size : 1024u;
            const uint32_t scaled_bits = bulatlz_ctz64(bulatlz_next_pow2(floor_sz));
            ht3_bits                   = (scaled_bits < preset->ht3_bits) ? scaled_bits : preset->ht3_bits;
        } else {
            ht3_bits = preset->ht3_bits;
        }
    }

    params->codec            = (uint32_t)codec;
    params->pass             = (uint32_t)BULATLZ_PASS_ENCODE;
    params->isa              = (uint32_t)BULATLZ_ISA_AUTO;
    params->dict_size        = dict_size;
    params->hash_bits        = hash_bits;
    params->block_size       = spec->default_block_size;
    params->min_match_len    = spec->default_min_match_len;
    params->max_match_len    = spec->default_max_match_len;
    params->chain_len        = preset->chain_len;
    params->fast_match_len   = spec->default_fast_match_len;
    params->parser_k         = (preset->chain_len == 8u)
                                   ? spec->default_parser_k_w8
                                   : spec->default_parser_k;
    params->content_checksum = 0u;
    params->ht3_bits         = ht3_bits;
    return BULATLZ_OK;
}

BULATLZ_API const char* bulatlz_status_string(bulatlz_status status) {
    switch (status) {
        case BULATLZ_OK:                return "ok";
        case BULATLZ_ERR_INVALID_ARG:   return "invalid argument";
        case BULATLZ_ERR_INVALID_PARAM: return "invalid parameter";
        case BULATLZ_ERR_SRC_TOO_LARGE: return "source too large";
        case BULATLZ_ERR_DST_TOO_SMALL: return "destination buffer too small";
        case BULATLZ_ERR_NOMEM:         return "out of memory";
        case BULATLZ_ERR_UNSUPPORTED:   return "unsupported codec, ISA, or feature";
        case BULATLZ_ERR_INVALID_STATE: return "invalid context state";
    }
    return "unknown error";
}

BULATLZ_API bulatlz_isa bulatlz_detect_isa(void) {
    return bulatlz_detect_isa_impl();
}

BULATLZ_API size_t bulatlz_recommended_input_overrun(const bulatlz_params* params) {
    if (params == NULL || bulatlz_get_codec_ops(params->codec) == NULL) {
        return 0u;
    }
    return (size_t)BULATLZ_RECOMMENDED_INPUT_OVERRUN;
}

BULATLZ_API size_t bulatlz_compress_bound(const bulatlz_params* params, size_t src_size) {
    const bulatlz_codec_ops*  ops;
    const bulatlz_codec_spec* spec;
    uint32_t                  eff_block;
    if (params == NULL) {
        return 0u;
    }
    ops = bulatlz_get_codec_ops(params->codec);
    if (ops == NULL) {
        return 0u;
    }
    spec      = ops->spec;
    eff_block = (params->block_size != 0u) ? params->block_size : spec->default_block_size;
    if (eff_block > spec->max_block_size) {
        return 0u;
    }
    return ops->compress_bound(src_size, eff_block);
}

BULATLZ_API bulatlz_cctx* bulatlz_cctx_create(void) {
    const size_t         align_mask = BULATLZ_CACHELINE_ALIGN - 1u;
    void*                raw        = calloc(1u, sizeof(struct bulatlz_cctx) + align_mask);
    struct bulatlz_cctx* cctx;
    if (raw == NULL) {
        return NULL;
    }
    /* Portable cacheline alignment for embedded BULATLZ_ALIGNAS(32) pipeline price tables. */
    cctx            = (struct bulatlz_cctx*)(((uintptr_t)raw + (uintptr_t)align_mask) & ~(uintptr_t)align_mask);
    cctx->raw_alloc = raw;

    bulatlz_mf_workspace_init(&cctx->ws);
    bulatlz_deflate_pipeline_init(&cctx->deflate);
    bulatlz_zstd_pipeline_init(&cctx->zstd);
    return cctx;
}

BULATLZ_API void bulatlz_cctx_destroy(bulatlz_cctx* cctx) {
    void* raw;
    if (cctx == NULL) {
        return;
    }
    raw = cctx->raw_alloc;
    bulatlz_zstd_pipeline_destroy(&cctx->zstd);
    bulatlz_deflate_pipeline_destroy(&cctx->deflate);
    bulatlz_mf_workspace_destroy(&cctx->ws);
    free(raw);
}

BULATLZ_API void bulatlz_cctx_reset(bulatlz_cctx* cctx) {
    if (cctx == NULL) {
        return;
    }
    bulatlz_mf_workspace_reset_stream(&cctx->ws);
    cctx->ws.last_error = "";
}

BULATLZ_API bulatlz_status bulatlz_cctx_prepare(bulatlz_cctx*         cctx,
                                                const bulatlz_params* params,
                                                size_t                max_src_size) {
    const bulatlz_codec_ops* ops;
    if (cctx == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    bulatlz_mf_workspace_reset_stream(&cctx->ws);
    cctx->ws.last_error = "";

    if (params == NULL) {
        cctx->ws.last_error = "params must not be NULL";
        return BULATLZ_ERR_INVALID_ARG;
    }
    ops = bulatlz_get_codec_ops(params->codec);
    if (ops == NULL) {
        cctx->ws.last_error = "unknown codec";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    return bulatlz_pipeline_prepare(&cctx->ws, ops, bulatlz_cctx_codec_pipe(cctx, ops->codec), params, max_src_size);
}

BULATLZ_API bulatlz_status bulatlz_cctx_get_info(const bulatlz_cctx* cctx, bulatlz_cctx_info* out_info) {
    if (out_info != NULL) {
        memset(out_info, 0, sizeof(*out_info));
    }
    if (cctx == NULL || out_info == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    return bulatlz_mf_workspace_get_info(&cctx->ws, out_info);
}

BULATLZ_API const char* bulatlz_cctx_error_message(const bulatlz_cctx* cctx) {
    if (cctx == NULL) {
        return "";
    }
    return bulatlz_mf_workspace_error_message(&cctx->ws);
}

BULATLZ_API bulatlz_status bulatlz_compress(bulatlz_cctx*         cctx,
                                            const bulatlz_params* params,
                                            const void*           src,
                                            size_t                src_size,
                                            size_t                src_overrun,
                                            void*                 dst,
                                            size_t                dst_cap,
                                            size_t*               out_size,
                                            bulatlz_stats*        out_stats) {
    const bulatlz_codec_ops* ops;
    if (out_size != NULL) {
        *out_size = 0u;
    }
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }
    if (cctx == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    bulatlz_mf_workspace_reset_stream(&cctx->ws);
    cctx->ws.last_error = "";

    if (params == NULL) {
        cctx->ws.last_error = "params must not be NULL";
        return BULATLZ_ERR_INVALID_ARG;
    }
    ops = bulatlz_get_codec_ops(params->codec);
    if (ops == NULL) {
        cctx->ws.last_error = "unknown codec";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    return bulatlz_pipeline_compress(&cctx->ws,
                                     ops,
                                     bulatlz_cctx_codec_pipe(cctx, ops->codec),
                                     params,
                                     (const uint8_t*)src,
                                     src_size,
                                     src_overrun,
                                     (uint8_t*)dst,
                                     dst_cap,
                                     out_size,
                                     out_stats);
}

BULATLZ_API bulatlz_status bulatlz_compress_begin(bulatlz_cctx*         cctx,
                                                  const bulatlz_params* params,
                                                  uint64_t              pledged_src_size,
                                                  uint32_t              flags) {
    const bulatlz_codec_ops* ops;
    if (cctx == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    bulatlz_mf_workspace_reset_stream(&cctx->ws);
    cctx->ws.last_error = "";

    if (params == NULL) {
        cctx->ws.last_error = "params must not be NULL";
        return BULATLZ_ERR_INVALID_ARG;
    }
    ops = bulatlz_get_codec_ops(params->codec);
    if (ops == NULL) {
        cctx->ws.last_error = "unknown codec";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if ((flags & ~(uint32_t)BULATLZ_STREAM_RAW_BLOCKS) != 0u) {
        cctx->ws.last_error = "unknown stream flags";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    if ((flags & (uint32_t)BULATLZ_STREAM_RAW_BLOCKS) != 0u && !ops->spec->supports_raw_blocks) {
        cctx->ws.last_error = "BULATLZ_STREAM_RAW_BLOCKS is only supported for Zstd";
        return BULATLZ_ERR_INVALID_PARAM;
    }
    return bulatlz_pipeline_begin(&cctx->ws,
                                  ops,
                                  bulatlz_cctx_codec_pipe(cctx, ops->codec),
                                  params,
                                  pledged_src_size,
                                  flags);
}

BULATLZ_API bulatlz_status bulatlz_compress_chunk(bulatlz_cctx*  cctx,
                                                  const void*    buf,
                                                  size_t         prefix_size,
                                                  size_t         src_size,
                                                  size_t         src_overrun,
                                                  void*          dst,
                                                  size_t         dst_cap,
                                                  size_t*        out_size,
                                                  bulatlz_end_op end_op,
                                                  bulatlz_stats* out_stats) {
    const bulatlz_codec_ops* ops;
    if (out_size != NULL) {
        *out_size = 0u;
    }
    if (out_stats != NULL) {
        memset(out_stats, 0, sizeof(*out_stats));
    }
    if (cctx == NULL) {
        return BULATLZ_ERR_INVALID_ARG;
    }
    cctx->ws.last_error = "";

    if (!cctx->ws.stream.active) {
        cctx->ws.last_error = "no active compression session";
        return BULATLZ_ERR_INVALID_STATE;
    }
    ops = bulatlz_get_codec_ops((uint32_t)cctx->ws.stream.codec);
    if (ops == NULL) {
        cctx->ws.last_error = "unknown codec";
        return BULATLZ_ERR_INVALID_STATE;
    }
    return bulatlz_pipeline_compress_chunk(&cctx->ws,
                                           ops,
                                           bulatlz_cctx_codec_pipe(cctx, ops->codec),
                                           (const uint8_t*)buf,
                                           prefix_size,
                                           src_size,
                                           src_overrun,
                                           (uint8_t*)dst,
                                           dst_cap,
                                           out_size,
                                           end_op,
                                           out_stats);
}

BULATLZ_API bulatlz_status bulatlz_zstd_write_frame_header(const bulatlz_params* params,
                                                           uint64_t              pledged_src_size,
                                                           void*                 dst,
                                                           size_t                dst_cap,
                                                           size_t*               out_size) {
    return bulatlz_zstd_pipeline_write_frame_header(params, pledged_src_size, (uint8_t*)dst, dst_cap, out_size);
}

BULATLZ_API void bulatlz_xxh64_init(bulatlz_xxh64* state) {
    if (state == NULL) {
        return;
    }
    bulatlz_zstd_xxh64_init(state->state);
}

BULATLZ_API void bulatlz_xxh64_update(bulatlz_xxh64* state, const void* src, size_t src_size) {
    if (state == NULL) {
        return;
    }
    bulatlz_zstd_xxh64_update(state->state, src, src_size);
}

BULATLZ_API uint64_t bulatlz_xxh64_digest(const bulatlz_xxh64* state) {
    if (state == NULL) {
        return 0u;
    }
    return bulatlz_zstd_xxh64_digest(state->state);
}
