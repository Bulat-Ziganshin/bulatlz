/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#ifndef BULATLZ_H
#define BULATLZ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BULATLZ_VERSION_MAJOR 0
#define BULATLZ_VERSION_MINOR 1
#define BULATLZ_VERSION_PATCH 0

#define BULATLZ_VERSION_NUMBER \
    ((BULATLZ_VERSION_MAJOR * 100 * 100) + (BULATLZ_VERSION_MINOR * 100) + BULATLZ_VERSION_PATCH)

#define BULATLZ_STRINGIFY_IMPL_(x) #x
#define BULATLZ_STRINGIFY_(x)      BULATLZ_STRINGIFY_IMPL_(x)
#define BULATLZ_VERSION_STRING    \
    BULATLZ_STRINGIFY_(BULATLZ_VERSION_MAJOR) "." \
    BULATLZ_STRINGIFY_(BULATLZ_VERSION_MINOR) "." \
    BULATLZ_STRINGIFY_(BULATLZ_VERSION_PATCH)

/* Supported calibrated compression level range for bulatlz_params_init_level(). */
#define BULATLZ_MIN_LEVEL     8
#define BULATLZ_MAX_LEVEL     15
#define BULATLZ_DEFAULT_LEVEL 15

/* Sentinel size for unknown input / content size (bulatlz_params_init_level(),
 * bulatlz_compress_begin(), bulatlz_zstd_write_frame_header()). */
#define BULATLZ_CONTENTSIZE_UNKNOWN UINT64_MAX

/* Maximum RFC 8878 Zstandard frame header size and content checksum trailer size in bytes. */
#define BULATLZ_ZSTD_FRAME_HEADER_MAX 18u
#define BULATLZ_ZSTD_CHECKSUM_SIZE    4u

/* Symbol export/visibility control for static and shared builds. */
#ifndef BULATLZ_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(BULATLZ_SHARED)
#      if defined(BULATLZ_BUILDING)
#        define BULATLZ_API __declspec(dllexport)
#      else
#        define BULATLZ_API __declspec(dllimport)
#      endif
#    else
#      define BULATLZ_API
#    endif
#  elif defined(BULATLZ_SHARED) && (defined(__GNUC__) || defined(__clang__))
#    define BULATLZ_API __attribute__((visibility("default")))
#  else
#    define BULATLZ_API
#  endif
#endif

/* Target bitstream codec. */
typedef enum bulatlz_codec {
    BULATLZ_CODEC_DEFLATE = 1, /* Raw RFC 1951 DEFLATE stream */
    BULATLZ_CODEC_ZSTD    = 2  /* RFC 8878 Zstandard frame (no repcodes) */
} bulatlz_codec;

/* Pipeline execution depth (1..4). */
typedef enum bulatlz_pass {
    BULATLZ_PASS_DEFAULT    = 0, /* Equivalent to BULATLZ_PASS_ENCODE (full compression) */
    BULATLZ_PASS_CANDIDATES = 1, /* Pass 1 only: 2D hash-table candidate generation */
    BULATLZ_PASS_MATCHES    = 2, /* Pass 1..2: + match length extension & Pareto filter */
    BULATLZ_PASS_PARSE      = 3, /* Pass 1..3: + forward AVX2 optimal parser DP */
    BULATLZ_PASS_ENCODE     = 4  /* Pass 1..4: + traceback, codec encoding & adaptive price updates */
} bulatlz_pass;

/* Target CPU instruction set architecture for SIMD kernels. */
typedef enum bulatlz_isa {
    BULATLZ_ISA_AUTO      = 0, /* Auto-detect best supported ISA at runtime */
    BULATLZ_ISA_NONE      = 1, /* No SIMD ISA (currently returns BULATLZ_ERR_UNSUPPORTED) */
    BULATLZ_ISA_X86_64_V3 = 2  /* x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT + FMA/F16C/MOVBE/SSE4.2) */
} bulatlz_isa;

/* Status / error codes returned by BulatLZ API functions. */
typedef enum bulatlz_status {
    BULATLZ_OK                = 0,
    BULATLZ_ERR_INVALID_ARG   = 1, /* NULL required pointer or invalid API argument */
    BULATLZ_ERR_INVALID_PARAM = 2, /* Parameter out of supported range or incompatible */
    BULATLZ_ERR_SRC_TOO_LARGE = 3, /* Input exceeds format or kernel size limit */
    BULATLZ_ERR_DST_TOO_SMALL = 4, /* Destination buffer capacity insufficient */
    BULATLZ_ERR_NOMEM         = 5, /* Heap allocation failed */
    BULATLZ_ERR_UNSUPPORTED     = 6, /* Codec, ISA, or backend feature not enabled/implemented */
    BULATLZ_ERR_INVALID_STATE = 7  /* Invalid context state or pledged_src_size mismatch */
} bulatlz_status;

/* Flags for bulatlz_compress_begin(). */
typedef enum bulatlz_stream_flags {
    BULATLZ_STREAM_DEFAULT    = 0u,      /* Complete stream/frame (Zstd emits Frame_Header + optional XXH64) */
    BULATLZ_STREAM_RAW_BLOCKS = 1u << 0  /* Zstd only (MT worker): raw blocks only, no Frame_Header or XXH64 */
} bulatlz_stream_flags;

/* Chunk finalization mode for bulatlz_compress_chunk(). */
typedef enum bulatlz_end_op {
    BULATLZ_END_CONTINUE = 0, /* Keep stream open (DEFLATE carries 0..7 bits; Zstd keeps HUF/FSE + XXH64) */
    BULATLZ_END_FLUSH    = 1, /* Byte-align output (DEFLATE appends Z_SYNC_FLUSH; Zstd already byte-aligned), keep open */
    BULATLZ_END_FINISH   = 2  /* Emit final block (Last_Block=1 / BFINAL=1) + trailer (unless RAW_BLOCKS), close stream */
} bulatlz_end_op;

/* Stack-allocatable opaque incremental XXH64 state (for external MT Zstd content checksums). */
typedef struct bulatlz_xxh64 {
    uint64_t state[11];
} bulatlz_xxh64;

/*
 * Compression parameters independent of CLI options.
 * Initialize with bulatlz_params_init_level(), bulatlz_params_init_default(),
 * or zero-initialize numeric fields to use codec defaults.
 */
typedef struct bulatlz_params {
    uint32_t codec;            /* Target codec (bulatlz_codec: BULATLZ_CODEC_DEFLATE or BULATLZ_CODEC_ZSTD) */
    uint32_t pass;             /* Pipeline depth (bulatlz_pass: 1..4; 0 = BULATLZ_PASS_ENCODE) */
    uint32_t isa;              /* Target CPU ISA (bulatlz_isa: 0 = BULATLZ_ISA_AUTO) */
    uint32_t dict_size;        /* Dictionary window in bytes; 0 = default (32768 DEFLATE, 1 MiB Zstd) */
    uint32_t hash_bits;        /* Log2 hash-table rows (1..29 for W=8, 1..28 for W=16, 1..27 for W=32); 0 = auto */
    uint32_t block_size;       /* Optimal parser / codec block size; 0 = default (131072) */
    uint32_t min_match_len;    /* Minimum match length N (3, 4, or 5 for Zstd; 4 or 5 for DEFLATE); 0 = default (4 DEFLATE, 3 Zstd) */
    uint32_t max_match_len;    /* Match-finder max length (N..UINT32_MAX, >= fast_match_len when pass >= 2); 0 = default (258 DEFLATE, 256 Zstd) */
    uint32_t chain_len;        /* Hash-table row width W (8, 16, or 32); 0 = default (8); table bytes = (1ULL << hash_bits) * W * 8 */
    uint32_t fast_match_len;   /* Pass 2 fast compare width M (32 or 64); 0 = default (32) */
    uint32_t parser_k;         /* Pass 3 inline matches per position K (2, 3, 4, or 5); 0 = auto (2 for Zstd W=8, 3 otherwise) */
    uint32_t content_checksum; /* Zstd only: 1 = emit 32-bit XXH64 frame checksum; 0 = disabled (default) */
    uint32_t ht3_bits;         /* Zstd only (Pass 3, N=3): log2 3B short-match entries (1..24 -> 16 B..128 MiB); 0 = default (14 = 128 KiB) */
} bulatlz_params;

/* Resolved geometry and internal layout of a prepared compression context. */
typedef struct bulatlz_cctx_info {
    uint64_t hash_table_bytes; /* Resolved hash table size in bytes (hash_table_rows * chain_len * 8; skipped on 0-byte streams) */
    uint64_t hash_table_rows;  /* Number of hash table rows (1ULL << hash_bits) */
    uint32_t hash_bits;        /* Resolved hash table exponent */
    uint32_t pass1_prefetch;   /* Effective Pass 1 prefetch distance (2 for N=4; 64 for W=8/16 or 32 for W=32 when N=3 or N=5) */
    uint32_t batch_cand_cap;   /* Internal per-batch candidate capacity */
    uint32_t ht3_bits;         /* Resolved Zstd Pass 3 short-match table exponent (1..24 when active, 0 otherwise) */
    uint64_t ht3_table_bytes;  /* Resolved Zstd Pass 3 short-match table size in bytes (8ULL << ht3_bits when active, 0 otherwise) */
} bulatlz_cctx_info;

/* Optional per-call telemetry filled by bulatlz_compress() / bulatlz_compress_chunk() when out_stats != NULL. */
typedef struct bulatlz_stats {
    uint64_t positions;       /* Logical input positions processed by active stages */
    uint64_t batches;         /* Number of Pass 1 batches executed */
    uint64_t candidates;      /* Total Pass 1 candidates emitted */
    uint64_t matches;         /* Total Pass 2 Pareto matches emitted (pass >= 2) */
    uint64_t blocks;          /* Number of parser/codec blocks processed (pass >= 3) */
    uint64_t literals;        /* Total literals emitted by traceback (pass == 4) */
    uint64_t match_tokens;    /* Total match tokens emitted by traceback (pass == 4) */
    uint64_t estimated_cost;  /* Total Pass 3 DP cost in 1/cost_bit_scale bit units (pass >= 3) */
    uint64_t compressed_size; /* Encoded output size in bytes (pass == 4) */
    uint32_t cost_bit_scale;  /* Fixed-point scale of estimated_cost (256) */
} bulatlz_stats;

/* Opaque reusable compression context (not thread-safe for concurrent calls on the same instance). */
typedef struct bulatlz_cctx bulatlz_cctx;

/*
 * Common error conventions:
 *   - Functions returning bulatlz_status return BULATLZ_ERR_INVALID_ARG on NULL
 *     required pointers and BULATLZ_ERR_INVALID_PARAM on invalid codec or parameters.
 *   - Size queries (bulatlz_recommended_input_overrun, bulatlz_compress_bound) return 0 on
 *     invalid arguments, invalid codec, or size_t overflow.
 */

/* Returns the runtime library version encoded as (MAJOR * 10000 + MINOR * 100 + PATCH). */
BULATLZ_API uint32_t bulatlz_version_number(void);

/* Returns the runtime library version string (e.g. "0.1.0"). */
BULATLZ_API const char* bulatlz_version_string(void);

/* Returns the minimum, maximum, and default compression levels supported at runtime. */
BULATLZ_API int bulatlz_min_level(void);
BULATLZ_API int bulatlz_max_level(void);
BULATLZ_API int bulatlz_default_level(void);

/*
 * Recommended: fills *params with the calibrated compression level preset for `codec`.
 *   - `level`: bulatlz_min_level()..bulatlz_max_level() (8..15), or 0 for bulatlz_default_level().
 *   - `src_size`: known 64-bit input size in bytes to downsize dict_size, hash_bits, and
 *     (for Zstd) ht3_bits for small inputs (0 yields minimal tables for an empty buffer),
 *     or BULATLZ_CONTENTSIZE_UNKNOWN for the full preset.
 * Zeroes *params on invalid codec or level.
 */
BULATLZ_API bulatlz_status bulatlz_params_init_level(bulatlz_params* params,
                                                     bulatlz_codec   codec,
                                                     int             level,
                                                     uint64_t        src_size);

/*
 * Fills *params with lightweight uncalibrated codec defaults (e.g., 1 MiB dict / W=8 for Zstd;
 * zeroes *params on invalid codec). Prefer bulatlz_params_init_level() for calibrated levels -8..-15.
 */
BULATLZ_API bulatlz_status bulatlz_params_init_default(bulatlz_params* params, bulatlz_codec codec);

/* Returns a static human-readable description of a bulatlz_status code. */
BULATLZ_API const char* bulatlz_status_string(bulatlz_status status);

/*
 * Returns the best CPU ISA supported by both this build and the current host CPU
 * (currently BULATLZ_ISA_X86_64_V3 or BULATLZ_ISA_NONE).
 */
BULATLZ_API bulatlz_isa bulatlz_detect_isa(void);

/*
 * Returns the recommended number of readable padding bytes past `src + src_size`
 * (or `buf + prefix_size + src_size` in multi-step mode) to keep the AVX2 Pass 1
 * hot path active across the full input (currently 128 bytes for all valid params).
 * Padding is strictly optional: passing `src_overrun = 0` (or any smaller value)
 * is always safe and produces bit-identical output via a bounded scalar tail.
 * Returns 0 on NULL params or invalid codec.
 */
BULATLZ_API size_t bulatlz_recommended_input_overrun(const bulatlz_params* params);

/*
 * Returns a safe worst-case output buffer capacity in bytes for both single-shot
 * bulatlz_compress() and individual bulatlz_compress_chunk() calls (including carried bits
 * and DEFLATE Z_SYNC_FLUSH on BULATLZ_END_FLUSH). Uses params->codec and params->block_size
 * (0 assumes the codec default block size, 131072), ignoring params->pass so the bound is
 * always computed for full encoding.
 */
BULATLZ_API size_t bulatlz_compress_bound(const bulatlz_params* params, size_t src_size);

/* Allocates a reusable compression context, or returns NULL on allocation failure. */
BULATLZ_API bulatlz_cctx* bulatlz_cctx_create(void);

/* Destroys a compression context created by bulatlz_cctx_create(). Safe no-op if cctx == NULL. */
BULATLZ_API void bulatlz_cctx_destroy(bulatlz_cctx* cctx);

/*
 * Transitions any active multi-step session on `cctx` back to IDLE and clears the last
 * error message, preserving all allocated buffers (zero heap allocations/frees).
 * Safe no-op if cctx == NULL.
 */
BULATLZ_API void bulatlz_cctx_reset(bulatlz_cctx* cctx);

/*
 * Optional pre-allocation and zero-initialization step for `params` and an expected
 * upper bound `max_src_size` (0 = size scratch buffers for `block_size`).
 * Resets any active multi-step session on entry. Calling prepare() ahead of
 * bulatlz_compress() or bulatlz_compress_begin() separates allocation/zeroing from
 * execution time; the immediately following call with compatible parameters skips
 * redundant hash-table zeroing.
 */
BULATLZ_API bulatlz_status bulatlz_cctx_prepare(bulatlz_cctx*         cctx,
                                                const bulatlz_params* params,
                                                size_t                max_src_size);

/*
 * Queries the resolved table/layout info from the most recent prepare(), begin(), or compress() call.
 * Returns BULATLZ_ERR_INVALID_STATE if called before any of those succeeded on cctx.
 */
BULATLZ_API bulatlz_status bulatlz_cctx_get_info(const bulatlz_cctx* cctx, bulatlz_cctx_info* out_info);

/*
 * Returns a short static diagnostic string from the last prepare(), begin(), chunk(), or
 * compress() call on cctx ("" on BULATLZ_OK or after reset(); read-only get_info() preserves it).
 */
BULATLZ_API const char* bulatlz_cctx_error_message(const bulatlz_cctx* cctx);

/*
 * Runs the stateless single-shot compression pipeline (Pass 1..params->pass, default Pass 1..4)
 * on src[0..src_size), resetting any prior multi-step session and leaving cctx in IDLE state.
 *
 * Buffer conventions:
 *   - When src_size == 0, src may be NULL and src_overrun is ignored.
 *   - When src_size > 0, `src_overrun` is the number of actually readable padding bytes past
 *     src + src_size (0 is always valid). Providing >= bulatlz_recommended_input_overrun(params)
 *     bytes keeps AVX2 Pass 1 active across the full input; padding contents never affect output.
 *   - For full encoding (pass == 0 or pass == BULATLZ_PASS_ENCODE):
 *       * out_size must be non-NULL; receives compressed byte count (or 0 on error).
 *       * dst must be writable for dst_cap bytes; returns BULATLZ_ERR_DST_TOO_SMALL on overflow
 *         (Zstd encoding requires a small bitstream scratch margin above the final out_size;
 *         allocate at least bulatlz_compress_bound(params, src_size) bytes for guaranteed capacity).
 *   - For diagnostic stages (pass in 1..3):
 *       * dst, dst_cap, and out_size may be NULL/0; if out_size != NULL, *out_size is set to 0.
 *   - out_stats is optional (pass NULL to skip telemetry collection).
 */
BULATLZ_API bulatlz_status bulatlz_compress(bulatlz_cctx*         cctx,
                                            const bulatlz_params* params,
                                            const void*           src,
                                            size_t                src_size,
                                            size_t                src_overrun,
                                            void*                 dst,
                                            size_t                dst_cap,
                                            size_t*               out_size,
                                            bulatlz_stats*        out_stats);

/*
 * Starts a multi-step chunked compression session on `cctx` for streaming (> 4 GiB, stdin,
 * bounded RAM), external raw-prefix compression, or external multi-threaded frame assembly.
 *
 *   - Immediately resets any prior ACTIVE session to IDLE (even on validation failure).
 *   - `pledged_src_size`: exact total uncompressed stream size in bytes (64-bit, may exceed
 *     4 GiB), or BULATLZ_CONTENTSIZE_UNKNOWN when unknown in advance.
 *   - `flags`: BULATLZ_STREAM_DEFAULT (0) or BULATLZ_STREAM_RAW_BLOCKS (Zstd only: emits
 *     byte-aligned raw blocks with fresh entropy tables and no Frame_Header or XXH64).
 */
BULATLZ_API bulatlz_status bulatlz_compress_begin(bulatlz_cctx*         cctx,
                                                  const bulatlz_params* params,
                                                  uint64_t              pledged_src_size,
                                                  uint32_t              flags);

/*
 * Compresses one chunk inside an ACTIVE session started by bulatlz_compress_begin().
 *
 * Buffer contract:
 *   - `buf` is a single contiguous buffer: [prefix (prefix_size B) | src (src_size B) | overrun (src_overrun B)].
 *   - On chunk 0, `prefix_size` is external pre-stream history (0 for normal files; > 0 for
 *     MT workers i > 0 or external raw dictionaries). On chunks k > 0, `prefix_size` is the
 *     trailing overlap of already-compressed history immediately before `src` (must satisfy
 *     prefix_size <= accumulated history; otherwise BULATLZ_ERR_INVALID_ARG).
 *   - When src_size > 0, `buf` must be non-NULL; `src_overrun` is the number of actually readable
 *     padding bytes past `buf + prefix_size + src_size` (0 is always valid; >=
 *     bulatlz_recommended_input_overrun(params) keeps AVX2 Pass 1 active across the full chunk;
 *     padding contents never affect output).
 *   - When src_size == 0, `buf`, `prefix_size`, and `src_overrun` are ignored (may be NULL/0):
 *     CONTINUE is a no-op, FLUSH emits DEFLATE Z_SYNC_FLUSH (no-op on Zstd), and FINISH
 *     emits the closing final block (and Zstd header/checksum if applicable) and transitions to IDLE.
 *   - Pre-execution validation failures (INVALID_ARG, INVALID_STATE, SRC_TOO_LARGE, or dst_cap == 0
 *     when output is required) preserve the ACTIVE session; mid-execution errors (DST_TOO_SMALL,
 *     NOMEM) transition the session to IDLE.
 */
BULATLZ_API bulatlz_status bulatlz_compress_chunk(bulatlz_cctx*  cctx,
                                                  const void*    buf,
                                                  size_t         prefix_size,
                                                  size_t         src_size,
                                                  size_t         src_overrun,
                                                  void*          dst,
                                                  size_t         dst_cap,
                                                  size_t*        out_size,
                                                  bulatlz_end_op end_op,
                                                  bulatlz_stats* out_stats);

/*
 * Stateless helper for external multi-threaded Zstandard frame assembly.
 * Writes the 6..14-byte RFC 8878 Frame_Header matching BULATLZ_STREAM_RAW_BLOCKS workers into
 * dst[0..dst_cap) (allocate at least BULATLZ_ZSTD_FRAME_HEADER_MAX bytes) and stores the written
 * byte count in *out_size (0 on error). Validates params->codec == BULATLZ_CODEC_ZSTD, dict_size,
 * block_size, and content_checksum without requiring x86-64-v3 ASM.
 */
BULATLZ_API bulatlz_status bulatlz_zstd_write_frame_header(const bulatlz_params* params,
                                                           uint64_t              pledged_src_size,
                                                           void*                 dst,
                                                           size_t                dst_cap,
                                                           size_t*               out_size);

/*
 * Incremental XXH64 helpers (seed 0) for external multi-threaded Zstandard content checksums
 * (RFC 8878 appends the low 32 bits of bulatlz_xxh64_digest() in little-endian byte order).
 * Safe no-ops on NULL state (or NULL src with src_size == 0); digest(NULL) returns 0 and is
 * non-destructive so callers may inspect intermediate digests without resetting state.
 */
BULATLZ_API void     bulatlz_xxh64_init(bulatlz_xxh64* state);
BULATLZ_API void     bulatlz_xxh64_update(bulatlz_xxh64* state, const void* src, size_t src_size);
BULATLZ_API uint64_t bulatlz_xxh64_digest(const bulatlz_xxh64* state);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* BULATLZ_H */
