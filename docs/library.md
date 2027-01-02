# BulatLZ Library API & Architecture Reference

This document is the complete reference for the standalone libbulatlz compression library (`include/` and `lib/`): its C/C++ public API, parameter tuning and memory footprint, buffer and bitstream contracts, CMake/pkg-config integration, and internal pipeline architecture.

For the user-facing blz CLI compressor, see [cli.md](cli.md). For the lz research CLI harness, see [research-cli.md](research-cli.md). For all other documentation in this directory, see [README.md](README.md).

## Current v0.1 Limitations

* **x86-64 with AVX2 required for compression:** compression requires an x86-64 OS and an x86-64-v3 CPU (Intel Haswell / AMD Zen 1 or newer); there is no 32-bit x86, ARM64, or scalar fallback yet (CPU support is checked at runtime, so unsupported CPUs or non-ASM builds always return `BULATLZ_ERR_UNSUPPORTED` rather than crashing with SIGILL).
* **Compression only:** decompression is not provided (decompress outputs on any platform with zlib, libdeflate, or libzstd).
* **Single-threaded library core:** libbulatlz provides incremental/chunked streaming APIs with zero OS-thread dependencies and does not manage threads internally. Callers run their own thread pool on top of the chunked API — see the minimal example in [Section 5](#5-usage-examples) and the full bounded-RAM multi-threaded pipeline in blz ([cli/mt_stream.hpp](../cli/mt_stream.hpp), [cli/mt.hpp](../cli/mt.hpp)).
* **Parser/codec compromises:** DEFLATE optimal parsing truncates matches to ≤ 32 bytes; Zstandard encodes matches > 34 bytes greedily rather than via full DP (see [Section 7](#7-compression-pipeline-architecture)) and does not use repeat offsets (repcodes).

## Contents

**Using libbulatlz**

1. [Public C & C++ API](#1-public-c--c-api)
   * [1.1 C API (bulatlz.h)](#11-c-api-bulatlzh)
   * [1.2 C++ API (bulatlz.hpp)](#12-c-api-bulatlzhpp)
   * [1.3 Shared Structs & Status Codes](#13-shared-structs--status-codes)
2. [Codecs, Parameters, Memory & Tuning](#2-codecs-parameters-memory--tuning)
3. [Buffer, Format, Lifecycle & Thread-Safety Contracts](#3-buffer-format-lifecycle--thread-safety-contracts)
4. [Multi-Step Streaming & Multi-Threaded Compression](#4-multi-step-streaming--multi-threaded-compression)
5. [Usage Examples](#5-usage-examples)
6. [Building, CMake Integration & Packaging](#6-building-cmake-integration--packaging)

**Internals**

7. [Compression Pipeline Architecture](#7-compression-pipeline-architecture)
8. [Source Layout](#8-source-layout)

---

## 1. Public C & C++ API

The library exposes a C ABI in [bulatlz.h](../include/bulatlz.h) and a header-only C++ RAII wrapper in [bulatlz.hpp](../include/bulatlz.hpp). Both interfaces share the same parameter, telemetry, and status types; only functions annotated with `BULATLZ_API` are exported from shared builds.

### 1.1 C API (bulatlz.h)

#### Compile-Time Macros & Constants

* **Version macros:** BULATLZ_VERSION_MAJOR, BULATLZ_VERSION_MINOR, BULATLZ_VERSION_PATCH, BULATLZ_VERSION_NUMBER (`MAJOR * 10000 + MINOR * 100 + PATCH`), and BULATLZ_VERSION_STRING (e.g. `"0.1.0"`).
* **Level & streaming sentinel macros:** BULATLZ_MIN_LEVEL (8), BULATLZ_MAX_LEVEL (15), BULATLZ_DEFAULT_LEVEL (15), BULATLZ_CONTENTSIZE_UNKNOWN (`UINT64_MAX`), BULATLZ_ZSTD_FRAME_HEADER_MAX (18 bytes), and BULATLZ_ZSTD_CHECKSUM_SIZE (4 bytes).
* **Stream flags:** BULATLZ_STREAM_DEFAULT (0, complete stream/frame) and BULATLZ_STREAM_RAW_BLOCKS (`1u << 0`, Zstd only: raw byte-aligned blocks without Frame_Header or XXH64 for external multi-threaded frame assembly).
* **Shared-library import macro (BULATLZ_SHARED):** Consumers linking against a shared libbulatlz library must define `-DBULATLZ_SHARED=1` on Windows (`_WIN32` / `__CYGWIN__`, so BULATLZ_API expands to `__declspec(dllimport)`) and on Linux/macOS when compiling with `-fvisibility=hidden` (so BULATLZ_API expands to `visibility("default")`). CMake (`bulatlz::bulatlz`) and bulatlz.pc add this definition automatically; manual build systems must pass it explicitly.

#### Standalone Functions

Stateless query and external-MT assembly functions that do not require a `bulatlz_cctx`:

| Function | Purpose |
| :--- | :--- |
| bulatlz_version_number() / bulatlz_version_string() | Returns the runtime library version (`MAJOR * 10000 + MINOR * 100 + PATCH` / `"MAJOR.MINOR.PATCH"`). |
| bulatlz_min_level() / bulatlz_max_level() / bulatlz_default_level() | Returns the supported compression level bounds (8, 15) and default level (15) at runtime. |
| bulatlz_detect_isa() | Returns the best ISA supported by both this build and the current host CPU (BULATLZ_ISA_X86_64_V3 or BULATLZ_ISA_NONE). |
| bulatlz_params_init_level(params, codec, level, src_size) | **Recommended:** populates `bulatlz_params` with calibrated level `level` (8..15, or 0 for default 15) and automatic small-input downsizing for 64-bit `src_size` (0 = empty buffer, BULATLZ_CONTENTSIZE_UNKNOWN = full preset; zeroes `*params` on invalid `codec` or `level`). |
| bulatlz_params_init_default(params, codec) | Populates `bulatlz_params` with lightweight uncalibrated codec defaults (e.g., 1 MiB dict / W=8 for Zstd; zeroes `*params` on invalid `codec`). Use `bulatlz_params_init_level()` to reproduce calibrated -8..-15 presets. |
| bulatlz_recommended_input_overrun(params) | Returns the recommended optional trailing padding past `src + src_size` (128 bytes; see [Section 3](#3-buffer-format-lifecycle--thread-safety-contracts)). |
| bulatlz_compress_bound(params, src_size) | Returns a safe worst-case output capacity in bytes for one-shot or per-chunk compression (`params->block_size == 0` assumes 131,072; ignores `params->pass`). |
| bulatlz_status_string(status) | Returns a static human-readable description for any `bulatlz_status` code. |
| bulatlz_zstd_write_frame_header(params, pledged_src_size, dst, dst_cap, out_size) | Writes the 6–14 byte RFC 8878 Frame_Header matching BULATLZ_STREAM_RAW_BLOCKS workers into `dst` (at least BULATLZ_ZSTD_FRAME_HEADER_MAX bytes); ISA-independent (works even with `BULATLZ_ENABLE_ASM=OFF`). |
| bulatlz_xxh64_init(state) / bulatlz_xxh64_update(state, src, src_size) / bulatlz_xxh64_digest(state) | Stack-allocatable incremental XXH64 (seed 0) helpers on `bulatlz_xxh64` for optional 4-byte Zstd content checksum trailers in external multi-threaded assembly; `digest()` is non-destructive and NULL inputs are safe no-ops (`digest(NULL)` returns 0). |

#### Context Functions

Stateful compression lifecycle and diagnostic functions operating on an opaque reusable context `bulatlz_cctx`:

| Function | Purpose |
| :--- | :--- |
| bulatlz_cctx_create() / bulatlz_cctx_destroy(cctx) | Allocates and frees an opaque reusable compression context (create returns NULL on OOM; destroy(NULL) is a safe no-op). |
| bulatlz_cctx_reset(cctx) | Transitions any active multi-step session back to IDLE and clears the last error message without freeing or reallocating internal buffers (safe no-op if `cctx == NULL`). |
| bulatlz_cctx_prepare(cctx, params, max_src_size) | Optional pre-allocation and zero-initialization step for `params` and expected single-shot/chunk size bound `max_src_size` (0 = size per-block scratch for `block_size`; pass 0 or the chunk size when streaming > 4 GiB). Resets any active multi-step session on entry. |
| bulatlz_compress(cctx, params, src, src_size, src_overrun, dst, dst_cap, out_size, out_stats) | Stateless single-shot compression (Pass 1..`params->pass`, default Pass 1..4) writing compressed bytes (Pass 4) and optional telemetry (`out_stats`). Resets any prior session on entry and leaves `cctx` in IDLE state. |
| bulatlz_compress_begin(cctx, params, pledged_src_size, flags) | Starts a multi-step chunked compression session (`IDLE` → `ACTIVE`), locking resolved `params`, 64-bit `pledged_src_size` (or BULATLZ_CONTENTSIZE_UNKNOWN), and `flags` (BULATLZ_STREAM_DEFAULT or BULATLZ_STREAM_RAW_BLOCKS). Resets any prior active session immediately. |
| bulatlz_compress_chunk(cctx, buf, prefix_size, src_size, src_overrun, dst, dst_cap, out_size, end_op, out_stats) | Compresses one contiguous `[prefix \| src \| overrun]` slice inside an ACTIVE session with finalization mode `end_op` (CONTINUE, FLUSH, or FINISH). |
| bulatlz_cctx_get_info(cctx, out_info) | Queries resolved hash-table and short-match table layout, Pass 1 prefetch distance, and batch capacity from the most recent successful `prepare()`, `compress_begin()`, or `compress()` call. Returns BULATLZ_ERR_INVALID_STATE if called beforehand. |
| bulatlz_cctx_error_message(cctx) | Returns a short static diagnostic string from the last `prepare()`, `compress_begin()`, `compress_chunk()`, or `compress()` call on `cctx` (`""` on BULATLZ_OK, after `reset()`, or if `cctx == NULL`; read-only `get_info()` preserves it). |

### 1.2 C++ API (bulatlz.hpp)

[bulatlz.hpp](../include/bulatlz.hpp) provides a header-only C++ wrapper in `namespace bulatlz`. All functions and methods are `noexcept` — errors are reported via `bulatlz::Status` rather than exceptions, and `Status`-returning functions and methods carry `[[nodiscard]]` under C++17. Because `bulatlz.hpp` includes `bulatlz.h`, all enum constants (such as BULATLZ_CODEC_ZSTD, BULATLZ_OK, BULATLZ_END_FINISH) and macros are directly available.

#### Type Aliases & Constants

| C++ Alias (`bulatlz::`) | Underlying C Type |
| :--- | :--- |
| Codec / Pass / Isa | bulatlz_codec / bulatlz_pass / bulatlz_isa |
| Status / StreamFlags / EndOp | bulatlz_status / bulatlz_stream_flags / bulatlz_end_op |
| Params | bulatlz_params |
| CctxInfo | bulatlz_cctx_info |
| Stats | bulatlz_stats |
| Xxh64State | bulatlz_xxh64 |

Namespace constants: kContentSizeUnknown (`BULATLZ_CONTENTSIZE_UNKNOWN`), kStreamDefault, kStreamRawBlocks, kZstdFrameHeaderMax, and kZstdChecksumSize.

#### Standalone Functions & Xxh64 Class (namespace bulatlz)

| Symbol | Purpose |
| :--- | :--- |
| version_number() / version_string() | Returns the runtime library version (`MAJOR * 10000 + MINOR * 100 + PATCH` / `"MAJOR.MINOR.PATCH"`). |
| min_level() / max_level() / default_level() | Returns the supported compression level bounds (8, 15) and default level (15) at runtime. |
| detect_isa() | Returns the best ISA supported by both this build and the current host CPU (BULATLZ_ISA_X86_64_V3 or BULATLZ_ISA_NONE). |
| level_params(codec, level = BULATLZ_DEFAULT_LEVEL, src_size = BULATLZ_CONTENTSIZE_UNKNOWN) | **Recommended:** returns a `Params` value initialized with calibrated level `level` (8..15, or 0 for default) and optional small-input downsizing for 64-bit `src_size` (zero-initialized if invalid). |
| init_level_params(params, codec, level = BULATLZ_DEFAULT_LEVEL, src_size = BULATLZ_CONTENTSIZE_UNKNOWN) | Populates `params` for calibrated `level` and 64-bit `src_size`, returning a `Status` code. |
| default_params(codec) | Returns a `Params` value initialized with lightweight uncalibrated codec defaults (zero-initialized if invalid). |
| init_default_params(params, codec) | Populates `params` with lightweight uncalibrated codec defaults, returning a `Status` code. |
| recommended_input_overrun(params) | Returns the recommended optional trailing padding past `src + src_size` (128 bytes; see [Section 3](#3-buffer-format-lifecycle--thread-safety-contracts)). |
| compress_bound(params, src_size) | Returns a safe worst-case output capacity in bytes for one-shot or per-chunk compression (`params.block_size == 0` assumes 131,072; ignores `params.pass`). |
| status_string(status) | Returns a static human-readable description for any `Status` code. |
| zstd_write_frame_header(params, pledged_src_size, dst, dst_cap, out_size) | Writes the RFC 8878 Zstandard Frame_Header for external multi-threaded assembly. |
| class Xxh64 | Stack-allocatable value wrapper over `bulatlz_xxh64`: auto-initializing constructor, `reset()`, `update(src, size)`, `digest()`, `zstd_checksum()` (low 32 bits), `write_zstd_checksum(uint8_t dst[4])`, and `raw()`. |

#### Compressor Class (bulatlz::Compressor)

Movable, non-copyable RAII wrapper around `bulatlz_cctx*` (managed via `std::unique_ptr`, automatically freed on destruction):

| Method | Purpose |
| :--- | :--- |
| Compressor() | Allocates the underlying reusable compression context; check allocation success via `valid()` or `operator bool()`. |
| valid() / explicit operator bool() | Returns `true` if the internal context was allocated successfully. |
| reset() | Resets any active multi-step session back to IDLE and clears the last error without freeing internal buffers. |
| prepare(params, max_src_size = 0) | Optional pre-allocation and zero-initialization for `params` and expected single-shot/chunk size bound `max_src_size` (0 = size per-block scratch for `block_size`; pass 0 or the chunk size when streaming > 4 GiB). |
| compress(params, src, src_size, [src_overrun,] dst, dst_cap, out_size, out_stats = nullptr) | Stateless single-shot compression (Pass 1..`params.pass`, default Pass 1..4), writing compressed bytes (Pass 4) into `dst`, setting `out_size`, and optionally filling `*out_stats`. Omitting `src_overrun` passes 0. |
| compress_begin(params, pledged_src_size = BULATLZ_CONTENTSIZE_UNKNOWN, flags = BULATLZ_STREAM_DEFAULT) | Starts a multi-step chunked session on this context, resetting any prior active session. |
| compress_chunk(buf, prefix_size, src_size, [src_overrun,] dst, dst_cap, out_size, end_op = BULATLZ_END_CONTINUE, out_stats = nullptr) | Compresses one contiguous `[prefix \| src \| overrun]` slice in an active session. Omitting `src_overrun` passes 0. |
| get_info(out_info) | Populates `CctxInfo` with resolved hash-table and short-match table layout, Pass 1 prefetch distance, and batch capacity from the most recent successful `prepare()`, `compress_begin()`, or `compress()` call. Returns BULATLZ_ERR_INVALID_STATE if called beforehand. |
| error_message() | Returns a short static diagnostic string from the last `prepare()`, `compress_begin()`, `compress_chunk()`, or `compress()` call (`""` on BULATLZ_OK, after `reset()`, or `"out of memory"` if `!valid()`; `get_info()` preserves it). |
| raw() | Returns the underlying `bulatlz_cctx*` (const and non-const overloads) for direct C interop. |

If context allocation failed in the constructor or after move (`!comp.valid()`), `prepare()`, `compress()`, `compress_begin()`, `compress_chunk()`, and `get_info()` safely return BULATLZ_ERR_NOMEM (and `get_info()`, `compress()`, and `compress_chunk()` zero their output parameters if provided).

### 1.3 Shared Structs & Status Codes

#### bulatlz_cctx_info / bulatlz::CctxInfo

Filled by `bulatlz_cctx_get_info()` / `Compressor::get_info()`:

| Field | Type | Meaning |
| :--- | :--- | :--- |
| hash_table_bytes | uint64_t | Resolved hash-table size in bytes (`hash_table_rows * chain_len * 8`; 0-byte streams lazily skip allocation). |
| hash_table_rows | uint64_t | Number of 2D hash-table rows (`1ULL << hash_bits`). |
| hash_bits | uint32_t | Resolved log2 row count (1..29 for W=8, 1..28 for W=16, 1..27 for W=32). |
| pass1_prefetch | uint32_t | Effective Pass 1 prefetch distance (2 for N=4 or DEFLATE N=3; 64 for W=8/16 or 32 for W=32 when N=5 or Zstd N=3). |
| batch_cand_cap | uint32_t | Internal per-batch candidate buffer capacity (3,840). |
| ht3_bits | uint32_t | Resolved 3-byte short-match table exponent (1..24 when N=3 and Pass 3+; 0 otherwise). |
| ht3_table_bytes | uint64_t | Resolved 3-byte short-match table size in bytes (`8ULL << ht3_bits` when active, 0 otherwise; 0-byte streams lazily skip allocation). |

#### bulatlz_stats / bulatlz::Stats

Optionally filled by `bulatlz_compress()` / `bulatlz_compress_chunk()` (and their C++ wrappers) when `out_stats != NULL` (zero-initialized at call entry; in multi-step mode, reports counters for that chunk):

| Field | Type | Populated | Meaning |
| :--- | :--- | :--- | :--- |
| positions | uint64_t | Pass 1+ | Input positions processed: `src_size` for Pass 3+, or positions scanned for matches in Pass 1..2 (excluding stream position 0 and the final 3 bytes of the chunk for N=4 or DEFLATE N=3, or 4 bytes for N=5 or Zstd N=3). |
| batches | uint64_t | Pass 1+ | Number of Pass 1 batches executed. |
| candidates | uint64_t | Pass 1+ | Total Pass 1 match candidates emitted. |
| matches | uint64_t | Pass 2+ | Total Pass 2 Pareto-filtered matches emitted. |
| blocks | uint64_t | Pass 3+ | Number of parser/codec blocks processed (1 for empty input at Pass 4). |
| literals | uint64_t | Pass 4 | Total literals emitted by traceback. |
| match_tokens | uint64_t | Pass 4 | Total match tokens emitted by traceback. |
| estimated_cost | uint64_t | Pass 3+ | Total Pass 3 DP cost in 1 / `cost_bit_scale` bit units (estimated bytes ≈ `estimated_cost / (cost_bit_scale * 8.0)`). |
| compressed_size | uint64_t | Pass 4 | Encoded output size in bytes (matches `*out_size`). |
| cost_bit_scale | uint32_t | Pass 1+ | Fixed-point divisor for `estimated_cost` (256). |

#### bulatlz_status / bulatlz::Status

| Code | Value | Meaning & Typical Cause |
| :--- | :---: | :--- |
| BULATLZ_OK | 0 | Operation succeeded. |
| BULATLZ_ERR_INVALID_ARG | 1 | NULL required pointer, invalid `end_op`, `prefix_size > total_history` on chunk k > 0, or `prefix_size + src_size` overflow. |
| BULATLZ_ERR_INVALID_PARAM | 2 | Unknown `codec`, unknown stream `flags`, BULATLZ_STREAM_RAW_BLOCKS on DEFLATE, or a `bulatlz_params` field out of range or violating cross-field constraints (e.g., `max_match_len < fast_match_len` for Pass 2+, `dict_size > 32,768` for Pass 4 DEFLATE, `block_size > 131,072` for Zstd). |
| BULATLZ_ERR_SRC_TOO_LARGE | 3 | Single-shot or single-chunk effective span exceeds the 32-bit offset limit (`UINT32_MAX - 1` for N=5 or Zstd N=3, or 2 GiB for N=4 or DEFLATE N=3). |
| BULATLZ_ERR_DST_TOO_SMALL | 4 | `dst_cap` is 0 when output is required, or too small to hold the encoded output or frame header; allocate at least `compress_bound()` bytes (or BULATLZ_ZSTD_FRAME_HEADER_MAX for frame headers). |
| BULATLZ_ERR_NOMEM | 5 | Heap allocation failed, context allocation failed (`!comp.valid()`), or requested hash table overflows `size_t`. |
| BULATLZ_ERR_UNSUPPORTED | 6 | `isa == BULATLZ_ISA_NONE`, host CPU lacks x86-64-v3, or library was built with `BULATLZ_ENABLE_ASM=OFF`. |
| BULATLZ_ERR_INVALID_STATE | 7 | `bulatlz_cctx_get_info()` called before any `prepare()`, `compress_begin()`, or `compress()` succeeded; `bulatlz_compress_chunk()` called while context is IDLE; or cumulative stream size violates `pledged_src_size` (exceeds pledged size, or does not equal it on BULATLZ_END_FINISH). |

#### bulatlz_end_op / bulatlz::EndOp

| Code | Value | Behavior in bulatlz_compress_chunk() |
| :--- | :---: | :--- |
| BULATLZ_END_CONTINUE | 0 | Keep session ACTIVE. DEFLATE carries 0–7 leftover bits across chunks (0 B overhead); Zstd preserves HUF/FSE repeat tables and running XXH64. No-op when `src_size == 0`. |
| BULATLZ_END_FLUSH | 1 | Byte-align output and keep session ACTIVE. DEFLATE appends an RFC 1951 empty Stored block (`Z_SYNC_FLUSH`, +5–6 B) so outputs concatenate directly; Zstd blocks are already byte-aligned. |
| BULATLZ_END_FINISH | 2 | Emit the final block (`BFINAL=1` / `Last_Block=1`) and trailer (unless BULATLZ_STREAM_RAW_BLOCKS), verify `pledged_src_size` when known, and transition to IDLE. Valid with `src_size == 0` (e.g., stdin EOF or 0-byte streams). |

#### bulatlz_xxh64

Opaque 88-byte (`uint64_t state[11]`) stack-allocatable incremental XXH64 state initialized with `bulatlz_xxh64_init()`, fed via `bulatlz_xxh64_update()`, and queried via `bulatlz_xxh64_digest()`.

**Error handling conventions:**
* Functions returning `bulatlz_status` validate required pointers (`BULATLZ_ERR_INVALID_ARG`) and codec/parameter values (`BULATLZ_ERR_INVALID_PARAM`). On any error from `bulatlz_compress()`, `bulatlz_compress_chunk()`, or `bulatlz_zstd_write_frame_header()` (and their C++ wrappers), `*out_size` (or `out_size`) is set to 0, `*out_stats` (if non-NULL) is zeroed, and `bulatlz_cctx_error_message()` / `Compressor::error_message()` provides a short diagnostic reason on context calls.
* Size-query helpers (`bulatlz_recommended_input_overrun()`, `bulatlz_compress_bound()`, and their C++ wrappers) return 0 on invalid arguments, invalid codec, or `size_t` overflow.

---

## 2. Codecs, Parameters, Memory & Tuning

### Parameters Reference (bulatlz_params / bulatlz::Params)

Initialize parameters with `bulatlz_params_init_level(params, codec, level, src_size)` / `bulatlz::level_params(codec, level, src_size)` for calibrated speed/ratio presets with automatic small-input downsizing, with `bulatlz_params_init_default(params, codec)` / `bulatlz::default_params(codec)` for lightweight codec defaults, or by zero-initializing numeric fields to resolve codec defaults:

| Field | Supported Values | DEFLATE Default | Zstd Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| codec | BULATLZ_CODEC_DEFLATE, BULATLZ_CODEC_ZSTD | — | — | Target compression format. |
| pass | 0..4 (0 = BULATLZ_PASS_ENCODE) | 4 | 4 | Passes 1..3 are diagnostic/benchmarking stages (no bitstream output). |
| isa | AUTO, X86_64_V3, NONE | AUTO | AUTO | BULATLZ_ISA_NONE currently returns BULATLZ_ERR_UNSUPPORTED. |
| dict_size | ≥ 1 | 32,768 (32 KiB) | 1,048,576 (1 MiB) | DEFLATE enforces ≤ 32,768 on **Pass 4 only** (larger allowed for Pass 1..3 diagnostics); Zstd enforces ≤ 2 GiB on **all passes**. |
| hash_bits | 1..29 (W=8), 1..28 (W=16), 1..27 (W=32), or 0 (auto) | 0 (128 KiB table) | 0 (max(dict_size, 1 MiB)) | Table bytes = 8 × W × 2^hash_bits (capped at 32 GiB; 32-bit qword row offsets with `*8` addressing). Auto mode (0) computes `next_pow2(max(budget / (8 * W), 2))` rows, rounding up non-power-of-2 budgets. |
| block_size | ≥ 1 | 131,072 (128 KiB) | 131,072 (128 KiB) | DEFLATE enforces ≤ 4,194,302 (`(1<<22) - 2`) on **Pass 4 only**; Zstd enforces ≤ 131,072 on **all passes**. |
| min_match_len (N) | 3, 4, or 5 | 3 | 3 | Minimum match length. N=3 adds inline 3–4-byte short-match lookup in Pass 3 (distances up to min(dict_size - 1, 512 MiB - 1)), paired with 4-byte Pass 1/2 for DEFLATE (≤ 2 GiB span) or 5-byte Pass 1/2 for Zstd (< 4 GiB span). N=4 uses 4-byte Pass 1/2 (≤ 2 GiB span) and N=5 uses 5-byte Pass 1/2 (< 4 GiB span), both without inline short-match lookup. |
| max_match_len | N .. UINT32_MAX (and ≥ M for Pass 2+) | 258 | 256 | Controls Pass 2 match extension and Zstd Pass 3/4 match length (up to `min(max_match_len, block_size)`). DEFLATE Pass 3/4 DP truncates match lengths to ≤ 32. |
| chain_len (W) | 8, 16, or 32 | 8 | 8 | 2D hash-table row width (ways per bucket). |
| fast_match_len (M) | 32 or 64 | 32 | 32 | Pass 2 SIMD fast comparison width. |
| parser_k (K) | 2, 3, 4, or 5 (0 = auto) | 3 | 2 (W=8) / 3 (W≥16) | Pass 3 inline matches processed per position before cold overflow path. Auto (0) selects 2 for Zstd W=8 and 3 otherwise. |
| content_checksum | 0 or 1 | 0 (unsupported) | 0 | Zstd only: 1 appends a 32-bit XXH64 content checksum to each frame; 0 omits it. |
| ht3_bits | 1..24 or 0 (default) | 13 (64 KiB) | 14 (128 KiB) | Pass 3+: log2 of 3-byte short-match table entries (8 × 2^ht3_bits bytes, 16 B..128 MiB). Validated in 0..24; ignored (unallocated) when N ≠ 3 or pass < 3. |

### Compression Levels (8..15) & Small-Input Downsizing

`bulatlz_params_init_level()` / `bulatlz::level_params()` expose the calibrated levels 8..15 (shared with blz; passing `level = 0` selects BULATLZ_DEFAULT_LEVEL = 15):

* **Zstandard** (N = 3, ht3_bits = 14 / 128 KiB, max_match_len = 256, block_size = 128 KiB, M = 32, K = 2 for W = 8 / K = 3 for W ≥ 16):

| Level | dict_size | Hash table | W | hash_bits (rows) |
| :---: | :---: | :---: | :---: | :---: |
| 8 | 2 MiB | 4 MiB | 8 | 16 (65,536) |
| 9 | 4 MiB | 8 MiB | 8 | 17 (131,072) |
| 10 | 4 MiB | 16 MiB | 8 | 18 (262,144) |
| 11 | 4 MiB | 16 MiB | 16 | 17 (131,072) |
| 12, 13 | 4 MiB | 32 MiB | 16 | 18 (262,144) |
| 14 | 4 MiB | 32 MiB | 32 | 17 (131,072) |
| 15 *(default)* | 4 MiB | 64 MiB | 32 | 18 (262,144) |

* **DEFLATE** (dict_size = 32 KiB, N = 3, ht3_bits = 13 / 64 KiB, max_match_len = 258, block_size = 128 KiB, M = 32, K = 3): levels 8–9 use 128 KiB / W=8 (hash_bits = 11), level 10 uses 256 KiB / W=8 (12), levels 11–12 use 256 KiB / W=16 (11), level 13 uses 512 KiB / W=16 (12), and levels 14–15 use 512 KiB / W=32 (11).
* **Automatic small-input downsizing:** passing a known src_size smaller than the preset's dict_size shrinks dict_size, hash_bits, and ht3_bits:
  * `src_size == 0` (empty buffer): `dict_size = 1`, `hash_bits = 1` (minimal 128–512 B table), and `ht3_bits = 1` (16 B).
  * `0 < src_size < preset_dict`: `dict_size = src_size`, hash-table budget scales to `min(preset_hash, next_pow2(max(src_size, 1024)) * (preset_hash / preset_dict))`, and ht3_bits scales down to `min(preset_ht3_bits, log2(next_pow2(max(src_size, 1024))))` (8–64 KiB for Zstd on 1–8,192 B; 8–32 KiB for DEFLATE on 1–4,096 B).
  * `src_size >= preset_dict` or BULATLZ_CONTENTSIZE_UNKNOWN: full level preset without downsizing.

### Memory Footprint

A `bulatlz_cctx` holds reusable grow-only buffers so repeated calls do not reallocate. Per-block buffers scale down with `min(block_size, max_src_size)` when `max_src_size > 0` (or for smaller single-shot and pledged inputs):

| Component | Allocation | Notes |
| :--- | :--- | :--- |
| 2D Hash Table | 8 × W × 2^hash_bits bytes | Dominant allocation (e.g., 128 KiB for default DEFLATE, 1 MiB for default Zstd, up to 64 MiB for level 15 Zstd). Shared across DEFLATE ↔ Zstd switches. |
| L2 Batch Scratch | ~228 KiB (4-byte Pass 1) / ~261 KiB (5-byte Pass 1) | Fixed batch buffers: candidates (32 KiB), matches (192 KiB, Pass 2+), Pass 1 lookup table (4 KiB), and 5-byte Pass 1 prefetch buffer (33 KiB). |
| Per-Block Scratch (Pass 3+) | ~3.5 MiB DEFLATE / ~526 KiB Zstd at default 128 KiB block | Optimal parser buffers (Pass 3+: 128 KiB for DEFLATE; ~14 KiB for Zstd's 4,096-position parser window), per-block match list for DEFLATE Pass 4 (~3 MiB initial, grows dynamically on match-dense blocks), and Pass 4 sequence buffer (~341 KiB DEFLATE / ~512 KiB Zstd). See [Section 7](#7-compression-pipeline-architecture). |
| Short-Match Scratch (Pass 3+, N=3) | 8 × 2^ht3_bits B + short-match buffer (576 KiB DEFLATE / 144 KiB Zstd at default ht3 and 128 KiB block) | Allocated lazily on first Pass 3+ call with N=3 (shared across DEFLATE ↔ Zstd): 3-byte hash table (16 B..128 MiB; default 64 KiB DEFLATE / 128 KiB Zstd) plus a 4 B/pos short-match buffer sized to block_size for DEFLATE (512 KiB) or up to 4,096 positions for Zstd (16 KiB). |
| Zstd Encoder State (Pass 4) | ~632 KiB | Allocated lazily on first Zstd Pass 4 call. |
| DEFLATE Encoder State (Pass 4) | ~345 KiB at default 128 KiB block | Allocated lazily on first DEFLATE Pass 4 call (~4 KiB state + per-block sequence buffer sized to block_size). |

> [!IMPORTANT]
> **Small-input sizing:** `bulatlz_compress()` honors `params->dict_size`, `params->hash_bits`, and `params->ht3_bits` verbatim without shrinking tables at compression time. For small or variable-size buffers, pass `src_size` to `bulatlz_params_init_level()` / `bulatlz::level_params()` (avoiding 64 MiB allocations on tiny inputs), or scale `dict_size`, `hash_bits`, and `ht3_bits` down manually when configuring raw parameters.

### Parameter Tuning Guide

Start from `bulatlz_params_init_level()` / `bulatlz::level_params()` for calibrated speed/ratio trade-offs (levels 8..15), and optionally override individual fields on top of a level or `bulatlz_params_init_default()`:

* **`min_match_len` (N):**
  * **Zstandard** defaults to **N = 3**, combining 5-byte Pass 1/2 with inline 3–4-byte short-match lookup in Pass 3 for stronger compression on binaries and structured data (see [Section 7](#7-compression-pipeline-architecture)). Set **N = 5** to skip the inline short-match lookup for faster Pass 3 throughput on text-heavy inputs, or **N = 4** to search 4-byte matches directly in Pass 1/2 instead (without 3-byte matching; ≤ 2 GiB single-call span).
  * **DEFLATE** (32 KiB window) also defaults to **N = 3**, pairing 4-byte Pass 1/2 with inline 3–4-byte short-match lookup in Pass 3 (≤ 2 GiB single-call span). Set **N = 4** or **N = 5** to skip the inline short-match lookup for faster Pass 3 parsing.
* **`dict_size`, `hash_bits`, and `chain_len` (W):**
  * Primary speed-vs-ratio knobs. Larger `dict_size` widens match reach and larger hash tables (`hash_bits`) reduce collisions, at the cost of higher RAM usage and more CPU cache misses; increasing W (8 → 16 → 32) checks more candidates per bucket for stronger compression at moderate speed cost.
  * Because `hash_bits` specifies log2 of hash-table rows (table bytes = `8 * W * (1ULL << hash_bits)`), changing `chain_len` after `bulatlz_params_init_level()` scales hash-table memory proportionally unless you adjust `hash_bits` (or reset `hash_bits = 0` for auto-sizing).
* **`ht3_bits` (N = 3):** sizes the inline 3-byte short-match hash table used by Pass 3 (default 14 = 128 KiB for Zstd, 13 = 64 KiB for DEFLATE; range 1..24 = 16 B..128 MiB). Raising `ht3_bits` reduces 3-byte hash collisions across larger dictionaries at the cost of extra RAM and cache pressure (24 is a collision-free 128 MiB bijection); lowering it saves cache footprint on small inputs.
* **`fast_match_len` (M) and `parser_k` (K):** keep defaults **M = 32** and auto **K** (2 for Zstd W = 8, 3 otherwise) unless benchmarking workloads with very long matches or unusually high match density.
* **`max_match_len`:** sets the match-length cap for Pass 2 and Zstandard Pass 3/4 (clamped to `block_size`; default 256). Raising it up to 131,072 improves ratio on highly repetitive Zstandard inputs; DEFLATE Pass 3/4 DP truncates matches to ≤ 32 (default 258).

---

## 3. Buffer, Format, Lifecycle & Thread-Safety Contracts

1. **Input Padding (`src_overrun`):**
   * `src_overrun` specifies how many readable bytes exist immediately past the end of the input data (`src + src_size`, or `buf + prefix_size + src_size` in multi-step mode). The library never reads beyond those declared bounds.
   * Passing `src_overrun = 0` (or using the C++ overloads without `src_overrun`) compresses unpadded buffers directly. When you already allocate the input buffer (e.g., for streaming or benchmarking), adding `bulatlz_recommended_input_overrun(params)` trailing bytes (128 bytes) avoids a slower end-of-buffer path on small inputs.
   * Compressed output and reported statistics are bit-identical regardless of `src_overrun` and padding byte contents.
   * When `src_size == 0`, `src` may be `NULL` and `src_overrun` is ignored.
2. **Input Size Limits:**
   * Single-shot `bulatlz_compress()` and individual `bulatlz_compress_chunk()` calls use 32-bit internal positions: effective chunk span (effective prefix + `src_size`) must not exceed `UINT32_MAX - 1` for 5-byte Pass 1 (N = 5, or Zstd N = 3), or 2 GiB (`0x80000000`) for 4-byte Pass 1 (N = 4, or DEFLATE N = 3); exceeding the limit returns `BULATLZ_ERR_SRC_TOO_LARGE`.
   * Multi-step streaming sessions (`bulatlz_compress_begin()` + `bulatlz_compress_chunk()`) have **no total stream length limit** (> 4 GiB inputs are handled automatically via virtual base shifting and AVX2 hash-table aging; see Section 4).
3. **Output Buffer (`dst` / `dst_cap`):**
   * For full encoding (`pass == 0` or `BULATLZ_PASS_ENCODE`), `out_size` must be non-`NULL` and `dst` must hold at least the compressed output. Use `bulatlz_compress_bound(params, src_size)` for a guaranteed worst-case capacity (both one-shot and per-chunk, including DEFLATE `Z_SYNC_FLUSH`); insufficient capacity returns `BULATLZ_ERR_DST_TOO_SMALL`.
   * For diagnostic stages (Pass 1..3), `dst`, `dst_cap`, and `out_size` may be `NULL`/0 (if `out_size != NULL`, `*out_size` is set to 0).
4. **Output Bitstream Formats & Decompression Compatibility:**
   * **DEFLATE (`BULATLZ_CODEC_DEFLATE`):** emits a **raw RFC 1951 DEFLATE stream** (no zlib or gzip wrapper/checksum). Empty input (`src_size == 0`) produces a valid empty final DEFLATE block. Decompress with raw-inflate APIs such as zlib (`inflateInit2(&s, -15)`) or `libdeflate_deflate_decompress()`. For multi-threaded single-stream assembly, non-final workers finalize with `BULATLZ_END_FLUSH` (`Z_SYNC_FLUSH`) so worker outputs concatenate directly without bit-shifting.
   * **Zstandard (`BULATLZ_CODEC_ZSTD`):** emits a standard **RFC 8878 .zst frame** with exact `Frame_Content_Size` (when known) or streaming window descriptor (`BULATLZ_CONTENTSIZE_UNKNOWN`) and an optional 32-bit XXH64 content checksum (`params->content_checksum = 1`, disabled by default). Empty input produces a valid empty .zst frame. Decompress with any standard Zstandard decoder (`ZSTD_decompress`, `ZSTD_decompressStream`, `zstd -d`). Because stock Zstandard decoders default to a 128 MiB window limit (`windowLog = 27`), frames with `dict_size > 128 MiB` (`windowLog > 27`) require raising the decoder limit (`zstd -d --long=31` or `ZSTD_DCtx_setParameter(dctx, ZSTD_d_windowLogMax, 31)`). Streams compressed with an external initial prefix (`prefix_size > 0` on chunk 0) require the same history at decode time (`ZSTD_DCtx_refPrefix()` for Zstd; `inflateSetDictionary()` for DEFLATE).
5. **Context Reuse, Pre-Allocation & Error Recovery:**
   * Reusing a `bulatlz_cctx` across calls (including across DEFLATE ↔ Zstd codec switches and single-shot ↔ multi-step sessions) reuses the shared hash table and scratch buffers without duplicating RAM; codec-specific parser and encoder buffers are allocated lazily on first use (see [Memory Footprint](#memory-footprint)).
   * Calling `bulatlz_cctx_prepare(cctx, params, max_src_size)` allocates and zeroes buffers ahead of time (with `max_src_size == 0` sizing per-block scratch for `block_size`, or `< block_size` saving per-block RAM; non-zero `max_src_size` is validated against the single-shot size limit and returns `BULATLZ_ERR_SRC_TOO_LARGE` above it, so pass 0 or the per-chunk size when streaming > 4 GiB); the immediately following `bulatlz_compress()` or `bulatlz_compress_begin()` with compatible parameters skips redundant zeroing. Subsequent calls automatically re-zero a dirty hash table (or incrementally zero only a newly grown tail).
   * **Error recovery:** a failed `prepare()`, `compress_begin()`, or `compress()` call leaves `cctx` valid and in `IDLE` state. Inside a multi-step session, pre-execution validation failures preserve the `ACTIVE` session, while mid-execution errors (`BULATLZ_ERR_DST_TOO_SMALL`, `BULATLZ_ERR_NOMEM`) reset the session to `IDLE` so callers cannot append into a corrupt bitstream.
6. **Thread Safety:**
   * A `bulatlz_cctx` instance is **not** thread-safe for concurrent calls. Create one `bulatlz_cctx` / `bulatlz::Compressor` per thread; independent contexts share no mutable global state.

---

## 4. Multi-Step Streaming & Multi-Threaded Compression

The multi-step chunked API (`bulatlz_compress_begin()` + `bulatlz_compress_chunk()` + `bulatlz_cctx_reset()`) supports three workflows on the same reusable `bulatlz_cctx` without adding OS-thread dependencies to libbulatlz:

1. **Single-threaded streaming (> 4 GiB files, stdin/pipes, bounded RAM)** with continuous LZ77 history and persistent entropy tables across chunk boundaries.
2. **External multi-threaded (`-T`) single-stream / single-frame assembly**, where a host application's thread pool compresses overlapping slices in parallel and writes byte-aligned worker buffers sequentially to disk.
3. **One-shot compression with an external raw dictionary/prefix** (`prefix_size > 0` on chunk 0, decoded via `ZSTD_DCtx_refPrefix()` or `inflateSetDictionary()`).

### Session Lifecycle (IDLE / ACTIVE)

A `bulatlz_cctx` is always in one of two explicit states:

```text
IDLE ──► bulatlz_compress_begin() ──► ACTIVE ──► bulatlz_compress_chunk(CONTINUE / FLUSH) ──► ACTIVE
  ▲                                      │
  │                                      ├──► bulatlz_compress_chunk(FINISH) ──────────────► IDLE
  │                                      ├──► bulatlz_cctx_reset() ────────────────────────► IDLE
  └────────── auto-reset on prepare() / compress() / begin() or fatal chunk error ──────────┘
```

* Calling `bulatlz_compress_chunk()` in `IDLE` state returns `BULATLZ_ERR_INVALID_STATE`.
* Calling `bulatlz_cctx_reset()` transitions `ACTIVE` → `IDLE` and clears `last_error` with zero heap allocations or frees (recommended when returning a context to a worker pool after an aborted stream).
* Calling `bulatlz_compress_begin()`, `bulatlz_compress()`, or `bulatlz_cctx_prepare()` immediately transitions any prior `ACTIVE` session to `IDLE` before parameter validation, so a failed call never leaves a stale session open.
* **Recoverable vs fatal chunk errors:** pre-execution validation failures in `bulatlz_compress_chunk()` (`BULATLZ_ERR_INVALID_ARG`, `BULATLZ_ERR_INVALID_STATE`, `BULATLZ_ERR_SRC_TOO_LARGE`, or `dst_cap == 0` when output is required) leave the hash table, codec state, and `ACTIVE` session completely intact. Mid-execution failures (`BULATLZ_ERR_DST_TOO_SMALL` during block encoding/flushing or `BULATLZ_ERR_NOMEM`) immediately transition the session to `IDLE` so callers cannot append after a partial write.

### Contiguous Buffer Layout and prefix_size

Every `bulatlz_compress_chunk()` call with `src_size > 0` receives a single contiguous buffer:

```text
buf: [  prefix (prefix_size B)  |  src (src_size B)  |  overrun (src_overrun B)  ]
     ▲                          ▲                    ▲
     buf                 buf + prefix_size     buf + prefix_size + src_size
```

`prefix_size` defines how many bytes of history physically precede `src` in `buf` and may be referenced by matches from the new chunk (capped at `dict_size`). The prefix itself is never encoded into `dst` (uncompressed stream size advances only by `src_size`), and libbulatlz handles all hash-table maintenance automatically:

* **Overrun:** follows the same optional padding contract as single-shot compression (see [Section 3](#3-buffer-format-lifecycle--thread-safety-contracts)); for interior slices of a larger buffer, pass the remaining readable bytes past `src` (as in the multi-threaded example in [Section 5](#5-usage-examples)).
* **Chunk 0 (empty table):** `prefix_size` is external pre-stream history (0 for normal files; up to `dict_size` for MT worker `i > 0` or external raw dictionaries). Because the hash table starts empty, libbulatlz automatically indexes the trailing reachable `min(prefix_size, dict_size)` bytes via insert-only Pass 1 AVX2 kernels ([opt-mf-pass1-insert.asm](../lib/asm/avx2/opt-mf-pass1-insert.asm)) before compressing `src`. In `BULATLZ_STREAM_DEFAULT` mode, Zstd defers `Frame_Header` initialization until chunk 0 so any external initial `prefix_size > 0` is included in `window_log`.
* **Chunks k > 0 (streaming continuation):** `buf[0 .. prefix_size)` must contain the trailing already-compressed bytes immediately preceding `src` (typically `min(total_read, dict_size)` in a sliding buffer after `memmove`, or a growing slice in a memory-mapped file) and must satisfy `prefix_size <= accumulated history` (otherwise `BULATLZ_ERR_INVALID_ARG`). Because those bytes were already hashed on earlier chunks, libbulatlz does **not** re-index the whole prefix — it only inserts the few remaining boundary bytes from the previous chunk. If a caller previously dropped or shrank `prefix_size` and later supplies a larger valid `prefix_size` again (`<= accumulated history`), libbulatlz automatically zeroes the table and re-indexes the newly supplied prefix via insert-only Pass 1.
* **`pledged_src_size`:** pass the exact 64-bit total input size when known (encoded in Zstd `Frame_Content_Size`), or `BULATLZ_CONTENTSIZE_UNKNOWN` for stdin/pipes. When known, exceeding `pledged_src_size` on any chunk returns `BULATLZ_ERR_INVALID_STATE` without mutating encoder state (in both `BULATLZ_STREAM_DEFAULT` and `BULATLZ_STREAM_RAW_BLOCKS` modes); in `BULATLZ_STREAM_DEFAULT` mode, mismatching `pledged_src_size` on `BULATLZ_END_FINISH` also returns `BULATLZ_ERR_INVALID_STATE`.

### Virtual Base Shifting and Automatic AVX2 Hash-Table Aging

To avoid re-zeroing or re-hashing the 2D hash table on every streaming chunk while guaranteeing that match lookups never read before `buf[0]`:

1. **Normal streaming chunks (zero aging, zero re-zeroing):** while the logical chunk end stays within the 32-bit offset limit (2 GiB for 4-byte Pass 1, `UINT32_MAX - 1` for 5-byte Pass 1) and the caller retains full reachable overlap (at least `dict_size` bytes, or all history since the last table reset/aging), libbulatlz shifts its internal virtual base pointer for the chunk rather than modifying the table. Because match lookups filter out entries outside `dict_size` and `buf` covers all `dict_size` bytes before `src`, older entries pointing before `buf[0]` are ignored automatically; only the few unhashed boundary bytes of the previous chunk are inserted before scanning `src`.
2. **Automatic AVX2 aging:** triggered automatically in two situations:
   * **2/4 GiB wraparound:** advancing by `src_size` would exceed the 32-bit offset limit above.
   * **Mid-stream `prefix_size` shrink:** the caller retains some history (`prefix_size > 0`), but less than both `dict_size` and the current logical stream position — for example, using a sliding buffer smaller than `dict_size`. Without aging, entries older than `prefix_size` but still within `dict_size` could point before `buf[0]`.

   In both cases, AVX2 aging kernels subtract the shift delta with saturation to 0 across stored positions (~5–8 ms on a 64 MiB table once every 2–4 GiB; see [Section 7](#7-compression-pipeline-architecture)). Positions before `buf[0]` saturate to 0 (empty sentinel, never matched), while entries inside the retained `prefix_size` shift down and remain live without re-indexing.
3. **Dropping `prefix_size` to 0 mid-stream:** if the caller passes `prefix_size == 0` on a later chunk (no overlap kept in memory before `src`, while continuing the same compressed frame/stream), libbulatlz zeroes the hash table directly so no match can reference bytes before `buf[0]`. The codec bitstream, adaptive prices, and running checksum continue uninterrupted.

When N = 3, the Pass 3 short-match hash table follows the same shift, aging, and reset transitions automatically; initial prefix warmup on reset is bounded to the trailing `8 * (1 << ht3_bits)` positions of the prefix.

### Chunk Finalization and Persistent Codec State

* **`BULATLZ_END_CONTINUE`:** keeps the stream open with zero framing overhead. Raw DEFLATE carries 0–7 residual bits `(bitbuf, bitcount)` into the next chunk; Zstandard preserves Huffman/FSE repeat tables and running `XXH64` state; both codecs carry adaptive optimal-parser prices across chunk boundaries. Passing `src_size == 0` is a clean no-op (`*out_size = 0`).
* **`BULATLZ_END_FLUSH`:** byte-aligns the output while keeping the session `ACTIVE`. Raw DEFLATE appends an RFC 1951 empty Stored block (`Z_SYNC_FLUSH`: 3 zero bits + 0–7 zero pad bits + `00 00 FF FF`, 5–6 bytes) so worker outputs can be concatenated directly without bit-shifting; Zstandard blocks are already byte-aligned (no-op when `src_size == 0`).
* **`BULATLZ_END_FINISH`:** marks the final block (`BFINAL=1` / `Last_Block=1`), flushes final bits (DEFLATE) or appends the optional 4-byte XXH64 trailer (Zstd, unless `BULATLZ_STREAM_RAW_BLOCKS`), and transitions `cctx` to `IDLE`. Valid with `src_size == 0` (e.g., closing a `stdin` loop after EOF or compressing a 0-byte stream: DEFLATE emits an empty final block, Zstd emits a 3-byte empty final raw block plus any unwritten header/checksum).

### External Multi-Threaded Single-Stream Assembly

Keep one reusable `bulatlz_cctx` per worker thread and split the input into jobs `0 .. K-1` (e.g., 16 MiB for Zstd, 2–4 MiB for DEFLATE), passing each worker `i` a read-only slice `[prefix_i | chunk_i | overrun]` with `prefix_i = min(dict_size, offset_i)` (`prefix_0 = 0`):

* **Zstandard (single RFC 8878 frame):**
  1. Main thread writes the frame header once via `bulatlz_zstd_write_frame_header(&params, total_size_or_unknown, hdr, sizeof(hdr), &hdr_len)`.
  2. Each worker calls `bulatlz_compress_begin(cctx, &params, total_size_or_unknown, BULATLZ_STREAM_RAW_BLOCKS)` and `bulatlz_compress_chunk(..., is_last_job ? BULATLZ_END_FINISH : BULATLZ_END_FLUSH, NULL)` (or `BULATLZ_END_CONTINUE`, which is identical on Zstd — using `BULATLZ_END_FLUSH` lets one worker loop serve both codecs), producing byte-aligned raw Zstd blocks with fresh per-job entropy tables and cross-job dictionary matches into `prefix_i`.
  3. Writer emits `hdr`, then each worker's buffer `0 .. K-1` in order, and if `params.content_checksum == 1`, feeds uncompressed chunks through `bulatlz_xxh64` (`bulatlz::Xxh64`) and appends the 4-byte little-endian digest.
* **DEFLATE (single raw RFC 1951 stream):**
  1. Each worker calls `bulatlz_compress_begin(cctx, &params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT)` and `bulatlz_compress_chunk(..., is_last_job ? BULATLZ_END_FINISH : BULATLZ_END_FLUSH, NULL)`.
  2. Writer concatenates worker buffers `0 .. K-1` directly in order with zero bit-shifting (non-final jobs end on a byte boundary via `Z_SYNC_FLUSH`).

---

## 5. Usage Examples

### C++: Reusable Context, Pre-Allocation & Telemetry

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>

#include <bulatlz.hpp>

int main() {
    if (bulatlz::detect_isa() == BULATLZ_ISA_NONE) {
        std::fprintf(stderr, "x86-64-v3 AVX2 kernels are unavailable on this host\n");
        return 1;
    }

    // Calibrated Zstd level 11 (N=3, W=16) automatically sized for src_size
    const size_t          src_size = 256u * 1024u;
    const bulatlz::Params params   = bulatlz::level_params(BULATLZ_CODEC_ZSTD, 11, src_size);
    std::vector<uint8_t>  src(src_size, 'A');
    std::vector<uint8_t>  dst(bulatlz::compress_bound(params, src_size));

    bulatlz::Compressor comp;
    if (!comp) {
        std::fprintf(stderr, "Context allocation failed\n");
        return 1;
    }

    // Optional: pre-allocate & zero buffers before timing or batch processing
    bulatlz::Status st = comp.prepare(params, src_size);
    if (st != BULATLZ_OK) {
        std::fprintf(stderr, "prepare() failed: %s (%s)\n",
                     bulatlz::status_string(st), comp.error_message());
        return 1;
    }

    bulatlz::CctxInfo info{};
    if (comp.get_info(info) == BULATLZ_OK) {
        std::printf("Hash table: %llu bytes (%llu rows, prefetch D=%u)\n",
                    static_cast<unsigned long long>(info.hash_table_bytes),
                    static_cast<unsigned long long>(info.hash_table_rows),
                    info.pass1_prefetch);
    }

    // First compress() skips redundant zeroing; subsequent calls automatically re-zero
    for (int iter = 0; iter < 2; ++iter) {
        size_t         out_size = 0;
        bulatlz::Stats stats{};
        st = comp.compress(params, src.data(), src.size(),
                           dst.data(), dst.size(), out_size, &stats);
        if (st != BULATLZ_OK) {
            std::fprintf(stderr, "compress() failed: %s (%s)\n",
                         bulatlz::status_string(st), comp.error_message());
            return 1;
        }
        const double est_bytes = static_cast<double>(stats.estimated_cost) /
                                 (static_cast<double>(stats.cost_bit_scale) * 8.0);
        std::printf("Run %d: %zu -> %zu bytes (blocks=%llu, est=%.1f B)\n",
                    iter, src_size, out_size,
                    static_cast<unsigned long long>(stats.blocks), est_bytes);
    }
    return 0;
}
```

### C: Calibrated Zstandard Preset & Error Diagnostics

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <bulatlz.h>

int compress_zstd_buffer(const unsigned char* data, size_t len, int level) {
    bulatlz_params params;
    bulatlz_status st = bulatlz_params_init_level(&params, BULATLZ_CODEC_ZSTD, level, len);
    if (st != BULATLZ_OK) {
        fprintf(stderr, "Invalid level/codec: %s\n", bulatlz_status_string(st));
        return -1;
    }

    const size_t dst_cap = bulatlz_compress_bound(&params, len);

    unsigned char* dst = (unsigned char*)malloc(dst_cap);
    bulatlz_cctx*  ctx = bulatlz_cctx_create();
    if (!dst || !ctx) {
        bulatlz_cctx_destroy(ctx);
        free(dst);
        return -1;
    }

    size_t out_size = 0;
    st = bulatlz_compress(ctx, &params, data, len, /*src_overrun=*/0,
                          dst, dst_cap, &out_size, NULL);
    if (st != BULATLZ_OK) {
        fprintf(stderr, "BulatLZ error [%d]: %s (%s)\n",
                (int)st, bulatlz_status_string(st), bulatlz_cctx_error_message(ctx));
    } else {
        printf("Zstd level %d: %zu -> %zu bytes\n", level, len, out_size);
    }

    bulatlz_cctx_destroy(ctx);
    free(dst);
    return (st == BULATLZ_OK) ? 0 : -1;
}
```

For raw RFC 1951 DEFLATE or custom low-level tuning, pass `BULATLZ_CODEC_DEFLATE` to `bulatlz_params_init_level()`, or zero-initialize `bulatlz_params params = {0}; params.codec = BULATLZ_CODEC_DEFLATE;` so omitted numeric fields resolve to lightweight codec defaults.

### C: Bounded-RAM Streaming (`> 4 GiB` / `stdin`)

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <bulatlz.h>

int stream_compress_zstd(FILE* in, FILE* out, int level) {
    bulatlz_params params;
    if (bulatlz_params_init_level(&params, BULATLZ_CODEC_ZSTD, level, BULATLZ_CONTENTSIZE_UNKNOWN) != BULATLZ_OK) {
        return -1;
    }
    const size_t dict_sz   = params.dict_size;
    const size_t chunk_cap = 16u << 20;
    const size_t overrun   = bulatlz_recommended_input_overrun(&params);
    const size_t dst_cap   = bulatlz_compress_bound(&params, chunk_cap);

    unsigned char* buf = (unsigned char*)malloc(dict_sz + chunk_cap + overrun);
    unsigned char* dst = (unsigned char*)malloc(dst_cap);
    bulatlz_cctx*  ctx = bulatlz_cctx_create();
    if (!buf || !dst || !ctx) {
        bulatlz_cctx_destroy(ctx);
        free(dst);
        free(buf);
        return -1;
    }

    bulatlz_status st = bulatlz_compress_begin(ctx, &params, BULATLZ_CONTENTSIZE_UNKNOWN, BULATLZ_STREAM_DEFAULT);
    size_t prefix_size = 0;
    while (st == BULATLZ_OK) {
        const size_t n = fread(buf + prefix_size, 1, chunk_cap, in);
        if (n == 0 && ferror(in)) {
            st = BULATLZ_ERR_INVALID_STATE;
            break;
        }
        const bulatlz_end_op end_op = (n == 0) ? BULATLZ_END_FINISH : BULATLZ_END_CONTINUE;
        size_t               out_sz = 0;
        memset(buf + prefix_size + n, 0, overrun);
        st = bulatlz_compress_chunk(ctx, buf, prefix_size, n, overrun,
                                    dst, dst_cap, &out_sz, end_op, NULL);
        if (st != BULATLZ_OK) {
            break;
        }
        if (out_sz > 0 && fwrite(dst, 1, out_sz, out) != out_sz) {
            st = BULATLZ_ERR_INVALID_STATE;
            break;
        }
        if (end_op == BULATLZ_END_FINISH) {
            break;
        }
        const size_t keep = (prefix_size + n > dict_sz) ? dict_sz : (prefix_size + n);
        memmove(buf, buf + (prefix_size + n - keep), keep);
        prefix_size = keep;
    }

    bulatlz_cctx_destroy(ctx);
    free(dst);
    free(buf);
    return (st == BULATLZ_OK) ? 0 : -1;
}
```

### C++: External Multi-Threaded Single-Frame Zstandard Assembly

```cpp
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

#include <bulatlz.hpp>

std::vector<uint8_t> compress_zstd_mt(const uint8_t* data, size_t total_size, int level, size_t job_size) {
    bulatlz::Params params = bulatlz::level_params(BULATLZ_CODEC_ZSTD, level, total_size);
    params.content_checksum = 1u;

    const size_t num_jobs = (total_size > 0u) ? ((total_size - 1u) / job_size + 1u) : 1u;

    std::vector<std::vector<uint8_t>> job_out(num_jobs);
    std::vector<std::thread>          workers;
    workers.reserve(num_jobs);

    for (size_t j = 0u; j < num_jobs; ++j) {
        workers.emplace_back([&, j]() {
            const size_t offset  = j * job_size;
            const size_t chunk   = (total_size > offset) ? std::min(job_size, total_size - offset) : 0u;
            const size_t prefix  = std::min<size_t>(params.dict_size, offset);
            const size_t overrun = total_size - (offset + chunk); // readable bytes past this chunk
            const bool   is_last = (j + 1u == num_jobs);

            job_out[j].resize(bulatlz::compress_bound(params, chunk));

            bulatlz::Compressor comp;
            size_t              out_sz = 0u;
            comp.compress_begin(params, total_size, BULATLZ_STREAM_RAW_BLOCKS);
            comp.compress_chunk(data ? (data + (offset - prefix)) : nullptr, prefix, chunk, overrun,
                                job_out[j].data(), job_out[j].size(), out_sz,
                                is_last ? BULATLZ_END_FINISH : BULATLZ_END_CONTINUE);
            job_out[j].resize(out_sz);
        });
    }

    bulatlz::Xxh64 xxh;
    xxh.update(data, total_size);
    for (auto& t : workers) {
        t.join();
    }

    std::vector<uint8_t> frame(BULATLZ_ZSTD_FRAME_HEADER_MAX);
    size_t               hdr_sz = 0u;
    bulatlz::zstd_write_frame_header(params, total_size, frame.data(), frame.size(), hdr_sz);
    frame.resize(hdr_sz);
    for (const auto& part : job_out) {
        frame.insert(frame.end(), part.begin(), part.end());
    }
    uint8_t cksum[BULATLZ_ZSTD_CHECKSUM_SIZE];
    xxh.write_zstd_checksum(cksum);
    frame.insert(frame.end(), cksum, cksum + BULATLZ_ZSTD_CHECKSUM_SIZE);
    return frame;
}
```

For a complete bounded-RAM multi-threaded streaming implementation (reusable worker pool, rolling overlap buffer, lazy frame header emission, and independent `-B` frame/chunk splitting), see the blz CLI sources in [cli/mt_stream.hpp](../cli/mt_stream.hpp) and [cli/mt.hpp](../cli/mt.hpp).

---

## 6. Building, CMake Integration & Packaging

### Requirements

* **Platform & CPU:** an **x86-64** OS (Windows, Linux, or Intel macOS — not 32-bit x86 or ARM64) and an **x86-64-v3** CPU (AVX2, BMI1/BMI2, LZCNT — Intel Haswell / AMD Zen 1 or newer). There is no scalar fallback in v0.1; builds on other targets or with `BULATLZ_ENABLE_ASM=OFF` compile cleanly, with `bulatlz_cctx_prepare()`, `bulatlz_compress_begin()`, and `bulatlz_compress()` returning `BULATLZ_ERR_UNSUPPORTED` (stateless helpers such as `bulatlz_zstd_write_frame_header()` and `bulatlz_xxh64_*()` remain available without ASM).
* **NASM** ≥ 2.14 — required to assemble the x86-64 AVX2 compression kernels (only omitted when building with `BULATLZ_ENABLE_ASM=OFF`).
* **C11 compiler** for libbulatlz — **Clang**, **GCC** (Linux or Windows MSYS2/MinGW-w64 UCRT64), or **MSVC** (Visual Studio 2019 16.8+ / VS 2022 with C11 support, x64 toolchain). No C++ compiler is required when embedding libbulatlz alone; **C++11** is needed only for bulatlz.hpp or blz (**C++17** only for lz or tests).
* **CMake** ≥ 3.21 and **Ninja** (or Makefiles; Visual Studio and Xcode generators do not support CMake's ASM_NASM language).

### Build Options

| Option | Default | Description |
| :--- | :--- | :--- |
| BUILD_SHARED_LIBS | OFF | Build shared libbulatlz (.dll/.so/.dylib, `PUBLIC BULATLZ_SHARED=1`) instead of static libbulatlz.a (bulatlz.lib on MSVC). |
| BULATLZ_ENABLE_ASM | Auto (ON on x86-64, OFF otherwise) | Assemble NASM x86-64 AVX2 kernels (win64, elf64, macho64). Fails cleanly if forced ON on non-x86-64; when OFF, compression always returns `BULATLZ_ERR_UNSUPPORTED`. |
| BULATLZ_BUILD_CLI | Top-level only | Build the user-facing blz CLI executable (installed into bin/ when BULATLZ_INSTALL=ON). |
| BULATLZ_BUILD_RESEARCH | Top-level only | Build the lz research CLI executable (not installed by `cmake --install`; packagers building only libbulatlz + blz without C++17 can pass `-DBULATLZ_BUILD_RESEARCH=OFF -DBUILD_TESTING=OFF`). |
| BULATLZ_BUILD_TESTS | Top-level only | Build and register unit tests with CTest (also honors standard `-DBUILD_TESTING=OFF` unless explicitly forced ON). |
| BULATLZ_INSTALL | Top-level only | Generate install, BulatLZConfig.cmake, bulatlz.pc, and license doc install rules. |
| BULATLZ_NATIVE_ARCH | OFF | Add `-march=native` (or `/arch:AVX2` on MSVC) for local benchmarking. |
| BULATLZ_REQUIRE_TEST_DECODERS | OFF | Fail CMake configure if zlib or libzstd test decoders are missing when BULATLZ_BUILD_TESTS=ON. |
| BULATLZ_REQUIRE_SYMBOL_AUDIT | OFF | Fail CMake configure if neither llvm-nm nor nm is found for test-bulatlz-symbols when BULATLZ_BUILD_TESTS=ON. |

Options marked "Top-level only" default to `${PROJECT_IS_TOP_LEVEL}` (ON in standalone builds, OFF when embedded via `add_subdirectory` or `FetchContent`).

### Consuming bulatlz::bulatlz

* **Subproject (`add_subdirectory` / `FetchContent`):**
  ```cmake
  add_subdirectory(path/to/bulatlz)
  target_link_libraries(my_app PRIVATE bulatlz::bulatlz)
  ```
  ```cmake
  include(FetchContent)
  FetchContent_Declare(
      bulatlz
      GIT_REPOSITORY https://github.com/Bulat-Ziganshin/bulatlz
      GIT_TAG        v0.1.0
  )
  FetchContent_MakeAvailable(bulatlz)
  target_link_libraries(my_app PRIVATE bulatlz::bulatlz)
  ```
  When embedded as a subproject, blz, lz, unit tests, and install rules are disabled automatically.
* **Installed package (`find_package` & pkg-config):**
  ```text
  cmake --preset clang
  cmake --build --preset clang
  cmake --install build/clang --prefix /path/to/prefix
  ```
  ```cmake
  find_package(BulatLZ 0.1 CONFIG REQUIRED)
  target_link_libraries(my_app PRIVATE bulatlz::bulatlz)
  ```
  Non-CMake consumers (Make, Meson, Cargo, cgo) can query `${prefix}/${CMAKE_INSTALL_LIBDIR}/pkgconfig/bulatlz.pc` (relocatable via `${pcfiledir}` for relative install directories) via `pkg-config --cflags --libs bulatlz`. When installing a shared build (`BUILD_SHARED_LIBS=ON`) into a non-standard prefix, add `${prefix}/${CMAKE_INSTALL_LIBDIR}` to `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` (or link with an RPATH) on Linux/macOS, and add `${prefix}/${CMAKE_INSTALL_BINDIR}` to `PATH` (or copy bulatlz.dll alongside your executable) on Windows (installed blz.exe is already colocated with bulatlz.dll in bin/). `cmake --install` also installs LICENSE and THIRD_PARTY_LICENSES.md into CMAKE_INSTALL_DOCDIR (and blz into CMAKE_INSTALL_BINDIR when `BULATLZ_BUILD_CLI=ON`). Bundled presets include clang, gcc, clang-bench, gcc-bench, clang-debug, clang-no-asm, and msvc (Windows-only, `cl` + Ninja from an x64 Native Tools Command Prompt), all supporting `ctest --preset <name>`. During the 0.x series, public structs (`bulatlz_params`, `bulatlz_cctx_info`, `bulatlz_stats`) omit `struct_size` and reserved slots; BulatLZConfigVersion.cmake enforces SameMinorVersion compatibility and shared libraries use SOVERSION 0.1.
* **Self-contained library:** libbulatlz has no external runtime dependencies beyond libc. When `BULATLZ_BUILD_CLI`, `BULATLZ_BUILD_RESEARCH`, and `BULATLZ_BUILD_TESTS` are OFF (the default when embedded via `add_subdirectory` / `FetchContent`), CMake configures a C-only build without requiring a C++ compiler. Consumers not using CMake or pkg-config must define `-DBULATLZ_SHARED=1` when linking against a shared library on Windows or when compiling with `-fvisibility=hidden` on Linux/macOS.
* **Symbol isolation:** Shared builds export strictly the public `bulatlz_*` C ABI functions, and static builds isolate all embedded third-party symbols (libdeflate / libzstd). CTest verifies both invariants automatically via [check_symbols.cmake](../cmake/check_symbols.cmake).

---

## 7. Compression Pipeline Architecture

An LZ compressor replaces repeated substrings with (length, distance) back-references and entropy-codes the resulting stream of literals and match tokens. Consecutive stages of this process advance at fundamentally different paces — one iteration per input position, one per match candidate, one per chosen token, and one per entropy block. Fusing variable-rate stages into a single loop creates data-dependent inner loops and unpredictable CPU branches. To eliminate unpredictable control flow and decouple memory-prefetch streams, libbulatlz splits compression into four passes communicating through 64-byte-aligned, L2-cache-resident Structure-of-Arrays (SoA) batch buffers (up to 8,192 positions or 3,840 candidates per batch). AI-optimized AVX2 NASM kernels execute Passes 1–3 and Zstandard Pass 4 traceback; DEFLATE traceback, entropy encoding, and adaptive price updates run in C:

```text
Input block (up to block_size, default 128 KiB)
  │
  ├─── L2-resident batch loop (≤ 8,192 positions or ≤ 3,840 candidates / batch) ──┐
  ▼                                                                               │
Pass 1 (AVX2 ASM, 1 iter / position)  ──► SoA candidates: cand_match[], cand_cur[]│
  ▼                                                                               │
Pass 2 (AVX2 ASM, 1 iter / candidate) ──► SoA matches: out_cur[], out_match[],    │
  │                                       out_len[] (DEFLATE appends blk_matches; │
  │                                       Zstd accumulates per stretch)           │
  ▼                                                                               │
Pass 3 (AVX2 ASM, 1 iter / position)  ──► DP decisions: best_dp_bytes[]           │
  │                                       (+ Zstd first_match[], long_matches[],  │
  │                                       N=3 short_dist[]); Zstd runs AVX2       │
  │                                       traceback per stretch into block_seqs[] │
  └────────────────────────── repeat until end of block ──────────────────────────┘
  │
  ▼
Pass 4 (once / block; DEFLATE C traceback; entropy encoding & pricing in C)
  ├──► Encoded RFC 1951 DEFLATE or RFC 8878 Zstandard block
  └──► Updated adaptive symbol price tables for the next block's Pass 3
```

* **Pass 1 — 2D hash-table candidate generation, insert-only warmup & aging** ([opt-mf-pass1.asm](../lib/asm/avx2/opt-mf-pass1.asm), [opt-mf-pass1-insert.asm](../lib/asm/avx2/opt-mf-pass1-insert.asm), [opt-mf-table-age.asm](../lib/asm/avx2/opt-mf-table-age.asm), *1 iteration per position*): Hashes a 4-byte (N = 4, or DEFLATE N = 3) or 5-byte (N = 5, or Zstd N = 3) prefix at each position into a W-way 2D hash-table row (W = 8, 16, or 32 slots storing 32-bit position + 32-bit tag), compares tags across the row with AVX2 to find historical prefix matches within `dict_size` (pre-pruning dominated slots inside the row), shifts the current position in, and emits `cand_match[]` / `cand_cur[]` pairs. Software prefetches target hash rows D positions ahead (D = 2 in GPRs for 4-byte hashing; D = 64 or 32 via a precomputed hash buffer for 5-byte hashing). Dedicated insert-only kernels populate rows with the exact same layouts using an L1-resident stack ring (5-byte) or GPR rotation (4-byte) for chunk 0 prefix warmup, inter-chunk tail bridging, and Zstd stretch-boundary and long-match catch-up; dedicated AVX2 table-aging kernels perform saturating `pos = max(pos, delta) - delta` on `pos[]` halves only for > 2/4 GiB streaming wraparound or mid-stream `prefix_size` shrink.
* **Pass 2 — Match length extension & branchless Pareto filtering** ([opt-mf-pass2.asm](../lib/asm/avx2/opt-mf-pass2.asm), *1 iteration per candidate*): Prefetches candidate source strings 64 candidates ahead, extends matches with 32- or 64-byte AVX2 comparisons (M = 32 or 64, branching to a cold loop only when all M bytes match up to `max_match_len`), and applies a branchless Pareto filter. Because closer offsets typically cost fewer bits to encode, candidates for each position arrive nearest-first and a farther candidate is kept only if it achieves a strictly longer match than all closer ones.
* **Pass 3 — Branchless forward optimal parsing** ([opt-parser-deflate.asm](../lib/asm/avx2/opt-parser-deflate.asm), [opt-parser-zstd.asm](../lib/asm/avx2/opt-parser-zstd.asm), *1 iteration per position*): Finds a minimum-bit-cost segmentation of the block into literals and matches via forward dynamic programming (DP), pricing tokens in 1/256-bit fixed-point units. Keeping a 32-position lookahead DP window in four YMM registers lets each iteration relax all sub-lengths of up to K inline Pass 2 matches in parallel (K = 2, 3, 4, or 5, with a cold overflow loop for > K):
  * *DEFLATE:* single-state DP (match lengths N..32), writing 1 chosen-length byte per position into `best_dp_bytes[]`.
  * *Zstandard:* 2-state DP tracking match-ending (`dp_M`, match lengths N..34) and literal-run (`dp_L`, run lengths 0..128) states separately to model non-linear literal-length FSE costs, writing 1 transition-flag byte per position into `best_dp_bytes[]` (bit 7 marks literal-run starts) and each position's starting 16-bit match index into `first_match[]`. When a position has a match > 34 bytes, Pass 3 takes a cold greedy jump: it selects the longest match at that position clamped to the block end (breaking ties by minimum offset cost), records `(end_rel, len, dist)` in a 128-entry (1.5 KiB) `long_matches[]` buffer, resets DP at `p + len`, and skips ahead directly (warming up the last ≤ 64 skipped positions in `ht3` when N = 3, and catching up Pass 1 via insert-only kernels if the jump crosses a batch boundary). To keep Pass 3/4 write buffers L1D-resident (~30 KiB with N = 3 for `best_dp_bytes[]`, `first_match[]`, `short_dist[]`, and `long_matches[]`), Zstd partitions each block into 4,096-position stretches (closing early if a match-dense span exceeds 12,552 matches, or extending to the end of a long match that crosses the stretch boundary), accumulating consecutive Pass 2 batches directly in the 16,400-match SoA `matches` buffer so traceback reads them in place. At internal stretch boundaries not ended by a long match, Zstd evaluates the lookahead DP frontier (`dp_L` at the boundary and `dp_M` up to 33 positions ahead) normalized by average byte cost to pick either literal continuation or the lowest-cost crossing match, catching up hash tables over any crossed positions with insert-only Pass 1 (and `ht3` warmup when N = 3).
  * *Inline 3–4-byte lookup (N = 3):* when N = 3, Pass 3 additionally probes a shared 1-slot 3-byte hash table (`ht3`, 8 bytes/slot storing position and 4 source bytes, 16 B–128 MiB via `ht3_bits`, default 64 KiB DEFLATE / 128 KiB Zstd) to find 3–4-byte matches within `min(dict_size - 1, 512 MiB - 1)` and records packed `(length, distance)` pairs in `short_dist[]`. When N = 4 or N = 5, Pass 3 consumes only Pass 2 matches without `ht3` or `short_dist[]`.
* **Pass 4 — Traceback, entropy encoding, and adaptive price updates** ([opt-traceback-zstd.asm](../lib/asm/avx2/opt-traceback-zstd.asm), [deflate_pipeline.c](../lib/deflate/deflate_pipeline.c), [zstd_pipeline.c](../lib/zstd/zstd_pipeline.c), *traceback: 1 iteration per chosen token; entropy encoding & pricing: once per block*): Reconstructs the winning token sequence by walking `best_dp_bytes[]` backward (and when N = 3 also unpacking `short_dist[]` for matches of length ≤ 4), entropy-encodes the block, and refreshes Pass 3's symbol price tables for the next block:
  * *DEFLATE (`bulatlz_deflate_pipeline`):* Uses C backward traceback once per block over `blk_matches`. Block 0 uses RFC 1951 Static Huffman prices; subsequent blocks update `bulatlz_opt_parser_prices` from the exact canonical Huffman code lengths produced by `bulatlz_deflate_block_encoder` (libdeflate backend), emitting a raw RFC 1951 DEFLATE stream.
  * *Zstandard (`bulatlz_zstd_pipeline`):* Runs AVX2 backward traceback at the end of each stretch directly over `matches` and `long_matches[]` (consuming long matches in reverse order by `end_rel`, jumping to DP-match candidate groups via `first_match[]`, and skipping literal runs up to 32 bytes at a time via `vpmovmskb` + `lzcnt`), stitching sequences and carrying trailing literals across stretch boundaries into `block_seqs[]`. Block 0 uses RFC 8878 predefined default FSE weights; subsequent blocks update the 4-alphabet `bulatlz_opt_parser_zstd_prices` tables (literals, literal lengths, match lengths, offsets) with 2× frequency decay (`(f >> 1) + (f & 1)`) and encode blocks incrementally via `bzs_encode_block()` (libzstd backend, persistent repeat Huffman/FSE tables, no repcodes), emitting a standard RFC 8878 .zst frame.

---

## 8. Source Layout

* **[include/](../include/)** — Public C API ([bulatlz.h](../include/bulatlz.h)) and optional header-only C++ wrapper ([bulatlz.hpp](../include/bulatlz.hpp)).
* **[lib/bulatlz.c](../lib/bulatlz.c)** — Public C API facade: context lifecycle, parameter initialization, stateless queries, and codec dispatch.
* **[lib/common/](../lib/common/)** — Code shared by both codecs:
  * [pipeline_common.c](../lib/common/pipeline_common.c) — workspace and L2 batch buffers, parameter validation, and the Pass 1–4 pipeline driver.
  * [mf_runner.c](../lib/common/mf_runner.c) — streaming chunk coordination (virtual base shifting, table aging) and Pass 1–2 match-finder execution with scalar end-of-buffer tails.
  * [cpu_features.h](../lib/common/cpu_features.h), [bits.h](../lib/common/bits.h), [pipeline_utils.h](../lib/common/pipeline_utils.h) — runtime CPUID detection, bit/math helpers, and reusable buffer containers.
* **[lib/asm/](../lib/asm/)** — AI-optimized AVX2 NASM kernels and C/NASM ABI helpers:
  * Pass 1: 2D hash-table candidate search, insert-only warmup, and table aging.
  * Pass 2: match length extension and Pareto filtering.
  * Pass 3: forward optimal-parser DP for DEFLATE and Zstandard.
  * Pass 4: backward traceback for Zstandard.
* **[lib/deflate/](../lib/deflate/)** — DEFLATE codec module: defaults, level presets, Pass 3 parser hooks, Pass 4 traceback with adaptive Huffman pricing, and the block-encoder adapter for libdeflate.
* **[lib/zstd/](../lib/zstd/)** — Zstandard codec module: defaults, level presets, Pass 3/4 parser and traceback hooks, adaptive FSE/Huffman pricing, incremental libzstd frame/block encoding, and standalone frame-header/XXH64 helpers.
* **[lib/3rd-party/](../lib/3rd-party/)** — Embedded code from open-source projects:
  * [libdeflate](../lib/3rd-party/libdeflate/) — Pass 4 RFC 1951 entropy/bitstream encoder extracted from [ebiggers/libdeflate](https://github.com/ebiggers/libdeflate) (Huffman coding and block framing; MIT).
  * [libzstd](../lib/3rd-party/libzstd/) — Pass 4 RFC 8878 entropy/frame encoder extracted from [facebook/zstd](https://github.com/facebook/zstd) (FSE, Huffman, block/frame framing, XXH64 checksum; no match finders or decompressor; BSD-3-Clause).
  * [x86inc.asm](../lib/3rd-party/x86inc.asm) — [x264](https://code.videolan.org/videolan/x264) NASM macro layer (ISC).
