# Benchmarks

Extended single-threaded Zstandard benchmark results comparing **libbulatlz v0.1** against **libzstd v1.6.0** at **equal dictionary size** and **equal-or-smaller match-finder table memory**:

* **[enwik8](https://mattmahoney.net/dc/textdata.html)** (100,000,000 bytes / 95.37 MiB of English Wikipedia XML) — full sweep across match-finder search widths W=8, W=16, and W=32 (slots probed per position).
* **[Silesia Corpus](https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip)** (12 mixed text and binary files packaged as silesia.tar, 211,948,032 bytes / 202.13 MiB) — level-by-level comparison for -8..-15 and chain-width sweep for -6..-15.

For the concise enwik8 level summary (-8..-15), see [README.md](../README.md#benchmarks). For how compression levels map to dictionary size, hash-table budget, and W, see [cli.md](cli.md#2-compression-levels--8-15).

---

## Environment & Methodology

* **Hardware & OS:** AMD Ryzen 7 PRO 5850U (Zen 3, AVX2 / BMI1 / BMI2 / LZCNT), Windows x64 (Balanced power plan, AC power).
* **Compiler & flags:** Clang 23.1.7 (`-O3 -march=native -DNDEBUG`) for both libraries; NASM 3.02 for libbulatlz AVX2 kernels. Clang promotes libzstd's SSE2 row-match-finder scans to 256-bit AVX2 `vpcmpeqb` / `vpmovmskb`.
* **Libraries:**
  * **libbulatlz v0.1:** `bulatlz_compress`, Zstd Pass 4 (N=5, K=3, M=32, block_size=128 KiB, max_match_len=256).
  * **libzstd v1.6.0** ([facebook/zstd](https://github.com/facebook/zstd), commit 42aeb1f5b69030613df4f275109867b7733acac4): `ZSTD_compress2` (`ZSTD_MULTITHREAD_SUPPORT=OFF`, `ZSTD_LEGACY_SUPPORT=OFF`, SIMD row match finder enabled by default for levels -6..-12).
* **Timing protocol:** measured with a minimal external in-memory C++ harness (not shipped in the repository) on pre-loaded, pre-touched 64-byte-aligned buffers (no disk I/O), with content checksum disabled in both libraries and bit-exact decompression verification via `ZSTD_decompress` during warmup. Both libraries pre-allocate and warm up reusable contexts before timing starts; each timed `bulatlz_compress` call includes hash-table re-zeroing, whereas warmed-up `ZSTD_compress2` avoids per-call table zeroing via monotonic index invalidation. Runs execute at high process priority (`HIGH_PRIORITY_CLASS`, `THREAD_PRIORITY_HIGHEST`, power throttling disabled, unconstrained thread affinity) with cooldown pauses between groups to avoid sustained-power throttling (enwik8: 5 interleaved rounds for BulatLZ and libzstd -1..-12, 3 rounds for libzstd -13..-18; Silesia Corpus: 3 interleaved rounds). Reported throughput is the best round (in SI MB/s, 1,000,000 bytes/s, matching `zstd -b` and `blz -b`).
* **CLI reproduction:** run `blz -T1 -b8 -e15 --priority=rt enwik8` and `zstd -T1 -b8 -e15 --priority=rt enwik8` to compare presets directly in the same units (SI MB/s; both disable content checksum by default in `-b` mode).

---

## Chain-Width Sweep (enwik8)

| zstd level | Dict | Tables (zstd → blz) | libzstd 1.6.0 | BulatLZ W=8 *(vs zstd)* | BulatLZ W=16 *(vs zstd)* | BulatLZ W=32 *(vs zstd)* |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **-1** (fast, L=7) | 512 KiB | 64 KiB | 40.66% · 352.71 MB/s | — | — | — |
| **-2** (fast, L=6) | 1 MiB | 256 KiB | 37.33% · 257.82 MB/s | — | — | — |
| **-3** (dfast, L=5) | 2 MiB | 768 KiB | 35.42% · 174.83 MB/s | — | — | — |
| **-4** (dfast, L=5) | 2 MiB | 2 MiB | 34.70% · 166.85 MB/s | — | — | — |
| **-5** (greedy, W=8) | 2 MiB | 2.5 MiB | 33.70% · 107.25 MB/s | — | — | — |
| **-6** (lazy, W=8) | 2 MiB | 2.5 MiB → 2 MiB | 32.61% · 75.13 MB/s | 32.10% · 54.40 MB/s *(0.72×)* | 31.92% · 43.76 MB/s *(0.58×)* | 31.86% · 35.75 MB/s *(0.48×)* |
| **-7** (lazy, W=16) | 2 MiB | 5 MiB → 4 MiB | 31.98% · 61.54 MB/s | 31.42% · 51.14 MB/s *(0.83×)* | 31.09% · 41.74 MB/s *(0.68×)* | 30.91% · 32.65 MB/s *(0.53×)* |
| **-8** (lazy2, W=16) | 2 MiB | 5 MiB → 4 MiB | 31.59% · 47.68 MB/s | 🟢 **31.42% · 51.14 MB/s** *(**1.07×**)* | 31.09% · 41.74 MB/s *(0.88×)* | 30.91% · 32.65 MB/s *(0.68×)* |
| **-9** (lazy2, W=16) | 4 MiB | 10 MiB → 8 MiB | 31.08% · 41.81 MB/s | 🟢 **30.84% · 49.87 MB/s** *(**1.19×**)* | 30.40% · 39.23 MB/s *(0.94×)* | 30.12% · 29.53 MB/s *(0.71×)* |
| **-10** (lazy2, W=32) | 4 MiB | 20 MiB → 16 MiB | 30.63% · 30.92 MB/s | 🟢 **30.59% · 48.04 MB/s** *(**1.55×**)* | 🟢 **30.07% · 37.10 MB/s** *(**1.20×**)* | 29.67% · 25.77 MB/s *(0.83×)* |
| **-11** (lazy2, W=64) | 4 MiB | 20 MiB → 16 MiB | 30.42% · 18.95 MB/s | 30.59% · 48.04 MB/s *(2.54×)* | 🟢 **30.07% · 37.10 MB/s** *(**1.96×**)* | 🟢 **29.67% · 25.77 MB/s** *(**1.36×**)* |
| **-12** (lazy2, W=64) | 4 MiB | 40 MiB → 32 MiB | 30.34% · 17.71 MB/s | 30.47% · 47.05 MB/s *(2.66×)* | 🟢 **29.91% · 35.62 MB/s** *(**2.01×**)* | 🟢 **29.46% · 23.56 MB/s** *(**1.33×**)* |
| **-13** (btlazy2, W=16) | 4 MiB | 32 MiB | 29.97% · 5.59 MB/s | 30.47% · 47.05 MB/s *(8.42×)* | 🟢 **29.91% · 35.62 MB/s** *(**6.37×**)* | 🟢 **29.46% · 23.56 MB/s** *(**4.22×**)* |
| **-14** (btlazy2, W=32) | 4 MiB | 48 MiB → 32 MiB | 29.79% · 4.35 MB/s | 30.47% · 47.05 MB/s *(10.81×)* | 29.91% · 35.62 MB/s *(8.19×)* | 🟢 **29.46% · 23.56 MB/s** *(**5.41×**)* |
| **-15** (btlazy2, W=64) | 4 MiB | 64 MiB | 29.43% · 3.16 MB/s | 30.42% · 45.98 MB/s *(14.57×)* | 29.84% · 33.90 MB/s *(10.74×)* | 🟢 **29.37% · 22.25 MB/s** *(**7.05×**)* |
| **-16** (btopt, W=32) | 4 MiB | 32 MiB | 28.43% · 3.14 MB/s | — | — | — |
| **-17** (btopt, W=32, L=4) | 8 MiB | 48 MiB | 27.70% · 2.23 MB/s | — | — | — |
| **-18** (btultra, W=64, L=3) | 8 MiB | 48.5 MiB | 27.31% · 1.99 MB/s | — | — | — |

* **Pareto wins (🟢):** marked entries beat the corresponding libzstd level on **both** compressed size and throughput.
* **Modest slowdown across the range:** from the fastest tested configuration (W=8, 2 MiB table) to the strongest (W=32, 64 MiB table), BulatLZ slows down **2.44×** (vs. **23.8×** for libzstd across levels -6..-15 and **177×** across -1..-18).
* **Reference rows:** libzstd levels -1..-5 and -16..-18 are included for orientation without corresponding BulatLZ runs.
* **Notation (W and L):** W is the match-finder search width (`chain_len` / row width in BulatLZ, `1 << searchLog` probes per position in libzstd); L is the minimum match length (5 across levels -6..-15 for both compressors, noted in parentheses where it differs).

---

## Silesia Corpus (Levels -8..-15)

| Level | zstd strategy | Dict | Tables (zstd → blz) | libzstd 1.6.0 | BulatLZ v0.1 | Speedup |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| -8 | lazy2 | 2 MiB | 5 MiB → 4 MiB | 28.17% · 63.72 MB/s | 29.69% · 44.22 MB/s | 0.69× |
| -9 | lazy2 | 4 MiB | 10 MiB → 8 MiB | 27.87% · 54.14 MB/s | 29.34% · 42.91 MB/s | 0.79× |
| -10 | lazy2 | 4 MiB | 20 MiB → 16 MiB | 27.54% · 42.84 MB/s | 29.17% · 42.40 MB/s | 0.99× |
| -11 | lazy2 | 4 MiB | 20 MiB → 16 MiB | 27.35% · 26.74 MB/s | 28.71% · 28.99 MB/s | 1.08× |
| -12 | lazy2 | 4 MiB | 40 MiB → 32 MiB | 27.32% · 25.78 MB/s | 28.63% · 28.20 MB/s | 1.09× |
| -13 | btlazy2 | 4 MiB | 32 MiB | 27.22% · 9.65 MB/s | 28.63% · 28.20 MB/s | 2.92× |
| -14 | btlazy2 | 4 MiB | 48 MiB → 32 MiB | 27.02% · 7.74 MB/s | 28.34% · 17.12 MB/s | 2.21× |
| -15 | btlazy2 | 4 MiB | 64 MiB | 26.83% · 5.65 MB/s | 28.31% · 16.72 MB/s | 2.96× |

* **Compression ratio gap on mixed/binary data:** on Silesia Corpus, v0.1 currently trails libzstd by 1.31–1.63 percentage points due to current kernel limitations (long matches capped at len <= 34, no Zstandard repcodes, and no auxiliary 3-/4-byte match layers; see [Current Limitations](../README.md#current-limitations-as-of-v01)).
* **Throughput scaling:** from -8 (4 MiB table) to -15 (64 MiB table), BulatLZ slows down **2.65×** (vs. **11.3×** for libzstd). Level -13 shares the same BulatLZ preset as -12.

### Chain-Width Sweep (Silesia Corpus)

| zstd level | Dict | Tables (zstd → blz) | libzstd 1.6.0 | BulatLZ W=8 *(vs zstd)* | BulatLZ W=16 *(vs zstd)* | BulatLZ W=32 *(vs zstd)* |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **-6** (lazy, W=8) | 2 MiB | 2.5 MiB → 2 MiB | 28.89% · 93.76 MB/s | 30.12% · 45.51 MB/s *(0.49×)* | 29.84% · 32.23 MB/s *(0.34×)* | 29.76% · 22.05 MB/s *(0.24×)* |
| **-7** (lazy, W=16) | 2 MiB | 5 MiB → 4 MiB | 28.43% · 78.10 MB/s | 29.69% · 44.22 MB/s *(0.57×)* | 29.33% · 30.71 MB/s *(0.39×)* | 29.20% · 21.29 MB/s *(0.27×)* |
| **-8** (lazy2, W=16) | 2 MiB | 5 MiB → 4 MiB | 28.17% · 63.72 MB/s | 29.69% · 44.22 MB/s *(0.69×)* | 29.33% · 30.71 MB/s *(0.48×)* | 29.20% · 21.29 MB/s *(0.33×)* |
| **-9** (lazy2, W=16) | 4 MiB | 10 MiB → 8 MiB | 27.87% · 54.14 MB/s | 29.34% · 42.91 MB/s *(0.79×)* | 28.92% · 29.08 MB/s *(0.54×)* | 28.73% · 19.78 MB/s *(0.37×)* |
| **-10** (lazy2, W=32) | 4 MiB | 20 MiB → 16 MiB | 27.54% · 42.84 MB/s | 29.17% · 42.40 MB/s *(0.99×)* | 28.71% · 28.99 MB/s *(0.68×)* | 28.45% · 18.22 MB/s *(0.43×)* |
| **-11** (lazy2, W=64) | 4 MiB | 20 MiB → 16 MiB | 27.35% · 26.74 MB/s | 29.17% · 42.40 MB/s *(1.59×)* | 28.71% · 28.99 MB/s *(1.08×)* | 28.45% · 18.22 MB/s *(0.68×)* |
| **-12** (lazy2, W=64) | 4 MiB | 40 MiB → 32 MiB | 27.32% · 25.78 MB/s | 29.11% · 41.57 MB/s *(1.61×)* | 28.63% · 28.20 MB/s *(1.09×)* | 28.34% · 17.12 MB/s *(0.66×)* |
| **-13** (btlazy2, W=16) | 4 MiB | 32 MiB | 27.22% · 9.65 MB/s | 29.11% · 41.57 MB/s *(4.31×)* | 28.63% · 28.20 MB/s *(2.92×)* | 28.34% · 17.12 MB/s *(1.77×)* |
| **-14** (btlazy2, W=32) | 4 MiB | 48 MiB → 32 MiB | 27.02% · 7.74 MB/s | 29.11% · 41.57 MB/s *(5.37×)* | 28.63% · 28.20 MB/s *(3.64×)* | 28.34% · 17.12 MB/s *(2.21×)* |
| **-15** (btlazy2, W=64) | 4 MiB | 64 MiB | 26.83% · 5.65 MB/s | 29.08% · 41.13 MB/s *(7.27×)* | 28.60% · 27.70 MB/s *(4.90×)* | 28.31% · 16.72 MB/s *(2.96×)* |

* **Slowdown across the full sweep:** from W=8 (2 MiB table) to W=32 (64 MiB table), BulatLZ slows down **2.72×** (vs. **16.6×** for libzstd across levels -6..-15).
* **No Pareto wins in v0.1:** no tested configuration beats the corresponding libzstd level on both compressed size and throughput on silesia.tar (the W=32 gap is 0.77–1.48 percentage points across levels -6..-15).
