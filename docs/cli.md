# blz Command-Line Interface Reference

**blz** is a command-line file compressor powered by the [BulatLZ](library.md) library. It uses zstd-compatible syntax, producing standard **Zstandard (.zst)** files by default, or **raw DEFLATE (.deflate)** streams via --deflate.

See [README.md](../README.md#building--testing) for build instructions, [library.md](library.md) for the C/C++ library API, and [research-cli.md](research-cli.md) for the **lz** research and benchmarking tool.

---

## Current v0.1 Limitations

* **Compression only:** decompression (-d), integrity testing (-t), and archive listing (-l) are not provided; decompress .zst files on any platform with `zstd -d` / unzstd and raw .deflate streams with zlib / libdeflate. (Consequently, -b benchmarks compression only.)
* **x86-64 with AVX2 required for compression:** compression requires an x86-64 OS (not 32-bit x86 or ARM64) and an x86-64-v3 CPU (Intel Haswell / AMD Zen 1 or newer). Builds without ASM or hosts lacking x86-64-v3 report a clean error on compression and benchmarking (while -h, -H, -V, and --show-default-cparams remain available).

---

## 1. Synopsis and Default Behavior

```text
blz [OPTIONS...] [INPUT... | -] [-o OUTPUT]
```

* **Default codec and level:** RFC 8878 Zstandard (.zst) at level **-15**, with a 32-bit XXH64 content checksum (disable with `--no-check`).
* **Default output path:** INPUT.zst (or INPUT.deflate with --deflate). Without -f, -o, or -c, input files that already end with the target codec suffix (.zst or .deflate) are skipped with a warning (and left untouched by `--rm`).
* **Preserves inputs by default:** source files are kept unless `--rm` is specified.
* **Standard input / output:** if no INPUT is provided or INPUT is `-`, blz reads from stdin and writes to stdout (unless `-o OUTPUT` is specified). `-` may be specified at most once. Reading uncompressed data from a terminal stdin or writing compressed bytes to a terminal stdout is refused unless -f / --force is given.
* **Streaming and multithreading:** regular files, stdin, Windows pipes, and POSIX FIFOs are compressed incrementally in bounded RAM across all detected physical CPU cores by default. Use `-T1` for single-threaded streaming or `-B` to split input into independently compressed chunks (see [Section 5](#5-streaming-multithreading--chunk-splitting)).
* **Multiple input files:**
  * Without `-o` or `-c`: each input is compressed independently to INPUT.zst (or INPUT.deflate).
  * With `-o OUTPUT` or `-c`: inputs are compressed independently into a single output stream that decompresses to their concatenation.
* **Clean error handling:** for multi-file `-o` runs, input paths are validated before opening the output file so an existing `-f` target stays untouched if any input is missing or invalid. If writing/closing fails, a regular input file changes size mid-read, or compression is interrupted by SIGINT/SIGTERM, the incomplete output file is removed and source files are preserved.
* **Diagnostics stream:** progress/summary lines, warnings, and errors are written to stderr, keeping stdout clean for binary pipes (-c). Help (-h/-H), version (-V), --show-default-cparams, and benchmark result tables (-b) write to stdout.
* **Unicode paths:** full Unicode filename support on Windows, Linux, and macOS.
* **Symbolic links:** when writing to file output without -f, blz refuses symbolic-link inputs (excluding POSIX stream links such as `/dev/fd/N` process substitution FIFOs; `-c`, `-b`, and `--show-default-cparams` follow explicit input links safely). Output paths never follow symbolic links: without -f, an existing or dangling output symlink fails with an already-exists error; with -f, the symlink itself is unlinked and replaced by a new regular file without modifying or creating its target.
* **Output file metadata:** when compressing a single regular file to a regular output file, blz preserves the source file's modification time (`mtime`) and, on POSIX, permission bits (`mode & 0777`, best-effort). Stdin, non-regular streams, and multi-file `-o` archives use default process permissions (`umask`) and the current timestamp.

---

## 2. Compression Levels (-8..-15)

blz supports compression levels -8 through -15; passing a level outside this range (such as -3 or -19) exits with an error.

### Zstandard

Shared defaults for all levels: N=3, ht3=128 KiB, max_match_len=256, block_size=128 KiB, M=32, K=2 for W=8 / K=3 for W≥16. Each level uses the smallest chain width W (8, 16, or 32) that beats libzstd 1.6.0 compression ratio on enwik8 at equal dictionary size and equal-or-smaller match-finder table memory:

| Level | dict_size | Hash table | W (slog) | hlog (slots) | hash_bits (rows) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **-8** | 2 MiB | 4 MiB | 8 (3) | 19 | 16 (65,536) |
| **-9** | 4 MiB | 8 MiB | 8 (3) | 20 | 17 (131,072) |
| **-10** | 4 MiB | 16 MiB | 8 (3) | 21 | 18 (262,144) |
| **-11** | 4 MiB | 16 MiB | 16 (4) | 21 | 17 (131,072) |
| **-12** | 4 MiB | 32 MiB | 16 (4) | 22 | 18 (262,144) |
| **-13** | 4 MiB | 32 MiB | 16 (4) | 22 | 18 (262,144) |
| **-14** | 4 MiB | 32 MiB | 32 (5) | 22 | 17 (131,072) |
| **-15** *(default)* | 4 MiB | 64 MiB | 32 (5) | 23 | 18 (262,144) |

### Raw DEFLATE (--deflate)

Shared defaults: dict_size=32 KiB, N=4, max_match_len=258, block_size=128 KiB, M=32, K=3.

| Level | dict_size | Hash table | W (slog) | hlog | hash_bits (rows) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **-8, -9** | 32 KiB | 128 KiB | 8 (3) | 14 | 11 (2,048) |
| **-10** | 32 KiB | 256 KiB | 8 (3) | 15 | 12 (4,096) |
| **-11, -12** | 32 KiB | 256 KiB | 16 (4) | 15 | 11 (2,048) |
| **-13** | 32 KiB | 512 KiB | 16 (4) | 16 | 12 (4,096) |
| **-14, -15** | 32 KiB | 512 KiB | 32 (5) | 16 | 11 (2,048) |

### Automatic Small-File Downsizing

When compressing a file smaller than the level's default dict_size, **blz** automatically shrinks any **non-overridden** dict_size, hash-table budget, and (for Zstd) 3-byte short-match table (ht3) to avoid allocating and zeroing large tables for tiny inputs:

* dict_size is clamped to `max(1, input_size)`.
* Hash table size is scaled down proportionally (`min(preset_hash, next_pow2(max(input_size, 1024)) * (preset_hash / preset_dict))`, or minimal `hash_bits = 1` for empty files).
* For Zstd, ht3 scales down to `min(128 KiB, 8 * next_pow2(max(input_size, 1024)))` (8–64 KiB for 1–8,192 B, or 16 B for empty files).
* For any file >= preset_dict (>= 4 MiB for Zstd -9..-15, >= 2 MiB for -8, >= 32 KiB for DEFLATE), the full level preset is used unchanged.
* Explicit user overrides (dict/wlog, hash/hlog/hb, ht3/ht3Log/ht3Bits) are **never** downsized.

---

## 3. Command-Line Options

Short options may be clustered (for example -fk12, -cf, -qq, -qV, -Vq, -vV, -Vv, -oout.zst).

| Option | Description |
| :--- | :--- |
| -# (-8..-15) | Select compression level 8..15 (default -15). |
| -z, --compress | Compress mode (default; accepted for zstd compatibility). |
| --deflate | Switch output format to raw RFC 1951 DEFLATE (.deflate). |
| --format=zstd\|deflate | Select output format explicitly (`--format zstd` also accepted; last format flag wins). |
| -o FILE, -oFILE | Write compressed output to FILE (overrides an earlier -c). Writing to /dev/null (POSIX) or NUL (Windows) does not require -f. |
| -c, --stdout | Write compressed output to stdout and keep inputs (disables --rm; overrides an earlier -o). |
| -k, --keep | Preserve input file(s) after compression (default). |
| --rm | Delete input file(s) after successful compression and verified flush/close (ignored for stdin and stdout). |
| -f, --force | Allow overwriting existing output files (replacing a file symlink rather than writing through it), compressing symbolic-link inputs, re-compressing files that already end with .zst/.deflate, and reading/writing terminal stdin/stdout. Never overwrites an input file in place (`in == out`). |
| -T[#], --threads=# | Number of worker threads (default: physical CPU cores for compression, 1 in -b benchmark mode; 0 or bare -T auto-detects CPU cores; clamped to 256). |
| --single-thread | Force single-threaded execution (equivalent to -T1; last threading flag wins across `-T`, `--threads`, `--single-thread`). |
| --auto-threads=physical\|logical | Core detection mode for automatic threading (default physical, matching zstd; `--auto-threads MODE` also accepted). |
| --jobsize=# | MT job size in bytes (`0` = automatic `max(2 MiB, 4 * dict_size)`. |
| --ultra | Accepted and ignored in all modes (blz always allows dictionaries up to 2 GiB). |
| -C, --check | Write a 32-bit XXH64 content checksum at the end of each .zst frame (default for Zstandard file/stream compression; off by default in `-b` benchmark mode to match `zstd -b`; rejected with --deflate; overrides an earlier --no-check). |
| --no-check | Omit the content checksum from .zst frames (default in `-b` benchmark mode; overrides an earlier -C / --check). |
| -b[#] | Run in-memory compression benchmark at level # (1..22; levels outside 8..15 are skipped; default -15). Attach # directly without a space (-b8 or `-b -8`, not `-b 8` where 8 is treated as an input filename, matching zstd). |
| -e# | Benchmark all distinct levels from -b# up to # (1..22; defaults start to -8 if -b has no level). |
| -i# | Minimum evaluation time per benchmark level in seconds (0..86400, default 3; 0 = single run per level). |
| -B#, --split=# | Split input into independently compressed chunks of # bytes (0 = disabled; in -b without input files, sets the synthetic buffer size; see [Section 5](#5-streaming-multithreading--chunk-splitting)). |
| -S | Print one benchmark result per input file instead of a consolidated aggregate. |
| --priority=rt | Raise process CPU scheduling priority to real-time (REALTIME_PRIORITY_CLASS on Windows; `setpriority(..., -20)` on POSIX) and keep compression worker threads at normal priority instead of lowered background priority. |
| --zstd=OPT[,OPT...] | Override advanced compression parameters (bare --zstd selects Zstandard format). |
| --blz=OPT[,OPT...] | Alias for --zstd=... (useful with --deflate). |
| --show-default-cparams | Print resolved parameters for the given files (or raw preset if no file is passed) to stdout and exit without compressing. |
| -q, --quiet | Suppress summary and warnings; pass twice (-qq) to suppress error messages too. |
| -v, --verbose | Print resolved parameters, hash-table footprint, timing, MB/s throughput, and block/token counts (-vv adds version/ISA banner). |
| -h | Display short usage and exit (0). |
| -H, --help | Display full help and exit (0). |
| -V, --version | Display version and exit (0); -q (-qV / -Vq / `--version -q`) prints bare version (0.1.0), -v (-vV / -Vv / `--version -v`) also prints detected ISA and codecs. |
| -- | Treat all remaining arguments as input paths (`-` still denotes stdin). |

### Environment Variables

* **BLZ_NBTHREADS:** default worker thread count when `-T`, `--threads`, and `--single-thread` are omitted (accepts 0 for auto-detection or a positive integer; invalid values warn on stderr and fall back to the mode default: physical CPU cores for compression, 1 for `-b`). Explicit CLI threading flags always take precedence.

---

## 4. Advanced Parameters (--zstd= / --blz=)

Parameters are passed as a comma-separated list of `key=value` pairs. Options may be repeated; later values override earlier ones, and explicit overrides always take precedence over the selected level preset.

| Key(s) | bulatlz_params Field | Meaning & Valid Values |
| :--- | :--- | :--- |
| windowLog, wlog | dict_size = 1ULL << N | Window exponent 10..31 (DEFLATE capped at 15 = 32 KiB). |
| dict, d | dict_size | Dictionary size in bytes (1..2 GiB Zstd, 1..32 KiB DEFLATE). |
| hashLog, hlog | hash_bits = N - log2(W) | Log2 of total hash-table **slots** (table_bytes = 8 × 2^N); valid log2(W)+1..32 (up to 32 GiB). |
| hash, h | hash_bits from bytes | Hash-table budget in bytes (rounded up to power-of-2 rows, <= 32 GiB). |
| hashBits, hb | hash_bits directly | Log2 of hash-table **rows**: 1..29 (W=8), 1..28 (W=16), 1..27 (W=32). |
| ht3 | ht3_bits from bytes | Zstd 3-byte short-match table budget in bytes (rounded up to power-of-2 entries, min 16 B, <= 128 MiB; active at N=3, rejected with --deflate). |
| ht3Log, ht3Bits | ht3_bits directly | Log2 of Zstd 3-byte short-match table entries: 1..24 (8 × 2^N bytes, default 14 = 128 KiB; last of ht3 / ht3Log / ht3Bits wins; rejected with --deflate). |
| searchLog, slog | chain_len = 1u << N | Log2 of row width W: 3 (W=8), 4 (W=16), or 5 (W=32). |
| chain, w | chain_len (W) | Hash-table row width: 8, 16, or 32. |
| minMatch, mml, n | min_match_len (N) | Minimum match length: 3 (default), 4, or 5 for Zstd; 4 (default) or 5 for DEFLATE. For Zstd, 3 enables 3–4-byte short-match lookup in the parser, while 4 and 5 skip it for faster parsing (see [library.md](library.md#parameter-tuning-guide)). |
| maxMatch, m | max_match_len | Maximum match length (>= max(N, M)). |
| blockSize, block, b | block_size | Parser/codec block size in bytes (1..131072 Zstd; 1..(1<<22)-2 DEFLATE). |
| fastMatch, x, M | fast_match_len (M) | Pass 2 SIMD compare width: 32 or 64 (M is case-sensitive to avoid collision with m). |
| parserK, k, K | parser_k (K) | Pass 3 inline matches per position: 2, 3, 4, or 5 (default: 2 for Zstd W=8, 3 otherwise). |
| overlapLog, ovlog | MT overlap | Inter-job overlap log: 0 = automatic 100% of dict_size (default), 1 = 0 bytes, 2..9 = `dict_size >> (9 - N)`. |
| overlap | MT overlap | Inter-job overlap in bytes (clamped to dict_size; last of overlapLog / overlap wins). |
| jobSize, job | MT job size | MT job size in bytes (0 = automatic; last of jobSize / --jobsize wins). |

> [!NOTE]
> **Large Zstandard windows (> 128 MiB):** stock `zstd -d` and libzstd decoders default to a 128 MiB window limit (`windowLog = 27`). When compressing with `windowLog > 27` (`dict > 128m`), pass `--long=31` to `zstd -d` (or set `ZSTD_d_windowLogMax` in libzstd) to decompress.

### Byte-Size Suffixes

Options and parameter keys accepting byte sizes (`-B`/`--split`, `--jobsize`, and `dict`/`d`, `hash`/`h`, `ht3`, `blockSize`/`block`/`b`, `overlap`, `jobSize`/`job` under `--zstd=` / `--blz=`) accept case-insensitive suffixes:
* *(none)* or b: bytes (× 1)
* k, ki, kb, kib: KiB (× 1,024)
* m, mi, mb, mib: MiB (× 1,048,576)
* g, gi, gb, gib: GiB (× 1,073,741,824)
* `^`: power of 2 (1ULL << N, 0 <= N < 64)

---

## 5. Streaming, Multithreading & Chunk Splitting

File and stream compression runs incrementally in bounded RAM regardless of input size (including inputs > 4 GiB, stdin, Windows pipes, and POSIX FIFOs):

* **Default multi-threaded streaming:** uses all detected physical CPU cores by default (configure with `-T#`, `--threads=#`, `--auto-threads=logical`, or BLZ_NBTHREADS). Input is read in fixed-size overlapping jobs (`max(2 MiB, 4 * dict_size)` by default — 8 MiB for Zstd -8, 16 MiB for Zstd -9..-15, 2 MiB for DEFLATE — with 100% dictionary overlap) through a bounded ring of reusable slots while computing XXH64 incrementally on the coordinator thread. Output is a single RFC 8878 .zst frame or a single raw RFC 1951 DEFLATE stream (`Z_SYNC_FLUSH` between jobs) whose bytes are bit-exact identical across thread counts (`-T2`, `-T4`, `-T8`, `-T0`). Worker threads and compression contexts are reused across multiple input files.
* **Small-input fast path:** small files (`<= job_size` or `<= split_size`) and short stdin/FIFO streams that fit in a single chunk compress directly on the main thread without spawning background workers, preserving full small-file downsizing and exact Zstandard frame content sizes.
* **Single-threaded streaming (`-T1` / `--single-thread`):** processes the stream sequentially through a single sliding window (`clamp(max(2 MiB, 4 * dict_size), 2 MiB, 64 MiB)` rounded down to a multiple of block_size) for minimum RAM footprint and zero inter-job boundary overhead.
* **Independent chunks (`-B` / `--split`):** splits input into chunks of at most `#` bytes (0 disables splitting), compressing each independently (resetting dictionary history at every boundary) so chunks can be indexed or decompressed separately — as independent Zstandard frames for .zst, or `Z_FULL_FLUSH`-delimited chunks within the stream for --deflate. In multi-threaded mode, chunks up to 64 MiB (without a smaller `--jobsize`) run in parallel with deterministic output across thread counts; larger chunks or smaller `--jobsize` values stream each chunk in bounded RAM while still resetting history at `-B` boundaries.
* **Worker scheduling priority:** during file compression, background worker threads lower their per-thread OS priority on startup (THREAD_PRIORITY_BELOW_NORMAL on Windows, per-thread `nice +10` on Linux when current nice < 10, QOS_CLASS_UTILITY on macOS) so interactive desktop work stays responsive while the main I/O coordinator remains at normal priority. Pass `--priority=rt` to raise process priority and run workers at full priority.

---

## 6. In-Memory Benchmarking (-b)

**blz** provides a built-in in-memory compression benchmark modeled after `zstd -b`, working with **both** Zstandard (default) and raw DEFLATE (--deflate):

* **In-memory inputs:** benchmark mode buffers input data in memory to measure pure compression throughput (subject to addressable memory when `-B` or `-T2+` is active, or the 2–4 GiB single-shot limit for `-T1` without `-B`).
* **Level range compatibility (1..22):** -b# and -e# accept zstd's full 1..22 range so you can compare zstd and blz with the same command line (e.g., `blz -b1 -e22 file`). Levels outside blz's supported -8..-15 range are skipped with a note on stderr. If **no** supported levels fall in the requested range (such as -b3, `-b1 -e7`, or `-b16 -e22`), blz exits with an error.
* **Skipping duplicate levels:** consecutive levels in a sweep that resolve to identical bulatlz_params (for example `-13` in Zstandard, `-9/-12/-15` in DEFLATE, levels made identical by small-file downsizing, or levels collapsed by explicit --zstd= / --blz= overrides) are omitted automatically. Benchmarking a single level (such as `-b13` or `--deflate -b15`) always executes it.
* **Multithreading (`-T`):** benchmark mode defaults to 1 thread (matching zstd 1.6.0). Pass `-T0`, `-T#`, or set BLZ_NBTHREADS to benchmark multi-threaded compression using the same deterministic overlapping job layout and `-B` parallel chunking as [Section 5](#5-streaming-multithreading--chunk-splitting), with parallel XXH64 when `-C` is enabled. Active worker contexts are capped per level to the number of scheduled tasks to avoid allocating unused hash tables for small inputs, and benchmark workers always run at normal (or `--priority=rt`) priority.
* **Units & output format:** throughput is reported in SI **MB/s** (1,000,000 bytes/s), matching `zstd -b`, alongside both percentage size and xN.NNN compression ratio (`(31.42%, x3.183)`). Live `\r` progress updates are shown only when stdout is a terminal; redirected output and `-q` emit clean single lines per level.
* **Timing:** `-i#` sets the minimum evaluation duration per level in seconds (default 3), running ~1-second adaptive-loop rounds and reporting the fastest round (peak throughput free of OS scheduling noise). `-i0` runs exactly one iteration per level. Context allocation and initial hash-table zeroing run via `prepare()` before timing starts, while each subsequent `compress()` call re-zeros the hash table (unlike `zstd -b`, which allocates and zeros tables on the first timed call and then avoids per-call zeroing via monotonic index invalidation). On multi-round runs of large files both report a zero-overhead peak round; on `-i0` or slow single-round runs **blz** excludes initial allocation/zeroing, whereas on multi-iteration small-file runs **blz** pays per-iteration table zeroing.
* **Content checksum:** disabled by default in `-b` benchmark mode to match `zstd -b` (pass `-C` / `--check` to include the 32-bit XXH64 frame checksum when benchmarking Zstandard).
* **CPU priority (--priority=rt):** requests REALTIME_PRIORITY_CLASS on Windows (automatically mapped to HIGH_PRIORITY_CLASS by Windows when running without Administrator privileges) and `setpriority(PRIO_PROCESS, 0, -20)` on POSIX (warns and continues if unprivileged).
* **No input files:** when invoked without input paths (`blz -b`), **blz** generates a deterministic 10 MB compressible text-like synthetic buffer (or -B# / --split=# bytes if specified).

---

## 7. Examples

```text
# Compress a file to file.zst using default level -15 (auto physical CPU cores)
blz file.txt

# Force single-threaded streaming for minimum RAM
blz -T1 file.txt

# Faster compression at level -9 with verbose thread/job throughput report
blz -9 -v file.txt -o file.zst

# Verify the output using standard zstd
zstd -t file.zst

# Compress stdin to stdout in a pipeline (bounded RAM for streams > 4 GiB)
blz -11 < input.bin > output.zst

# Split input into independent 4 MiB chunks
blz -8 -B4m large.bin -o large.zst

# Override windowLog, hashLog (slots), searchLog, and minMatch (zstd style)
blz --zstd=wlog=22,hlog=21,slog=4,mml=5 input.bin -o custom.zst

# Equivalent override using BulatLZ byte-size keys
blz --blz=d=4m,h=16m,w=16,n=5 input.bin -o custom.zst

# Inspect resolved parameters without compressing
blz -12 --show-default-cparams input.bin

# Compress to raw RFC 1951 DEFLATE (.deflate)
blz --deflate -11 input.bin

# Benchmark all distinct Zstd levels (skips 1..7, 16..22, and duplicate -13)
blz -b1 -e22 --priority=rt input.bin

# Quick 1-pass ratio/speed sweep for raw DEFLATE (runs distinct -8,-10,-11,-13,-14)
blz --deflate -b1 -e22 -i0 input.bin

# Compare single-threaded or multi-threaded directly against zstd with identical flags
zstd -T1 -b8 -e15 --priority=rt input.bin
blz  -T1 -b8 -e15 --priority=rt input.bin

# Multi-threaded benchmark using all physical cores (or logical threads)
blz -b8 -e15 -T0 --priority=rt input.bin
blz -b8 -T0 --auto-threads=logical -v input.bin

# Multi-threaded benchmark with independent 4 MiB chunks or custom job/overlap
blz -b12 -T0 -B4m input.bin
blz -b12 -T4 --jobsize=8m --zstd=ovlog=8 input.bin
```

---

## 8. Exit Codes

* **0 (EXIT_SUCCESS):** All requested operations succeeded (including -h, -H, -V, --show-default-cparams, -b, skipping files that already carry the target .zst/.deflate suffix when -f/-o/-c are not used, and skipping non-regular inputs with a warning under `--rm`).
* **1 (EXIT_FAILURE):** Invalid command-line arguments, unsupported CPU ISA, I/O error, compression/benchmark failure, failed `--rm` source deletion, or SIGINT/SIGTERM interruption. When compressing multiple input files separately without -o or -c, blz continues processing remaining files after an error and still exits with 1.
