# BulatLZ

**BulatLZ** is an experimental library that compresses data into the **Zstandard** (.zst) format, released under the MIT license.

On **text files**, v0.1 is already **up to 7× faster than libzstd** at levels -8..-15, with equal or better compression ratios and equal or lower memory usage. Future versions aim to achieve the same on binary and other data.

This is achieved through two approaches:

* A **novel organization of the LZ compression pipeline** that enables branchless SIMD match finding and optimal parsing.
* **AI-optimized x64 AVX2 assembly kernels** — no scalar fallback; produced .zst files decompress anywhere.

The repository ships three components:

* **libbulatlz** — standalone C compression library with an optional header-only C++ wrapper ([API & integration guide](docs/library.md)).
* **blz** — zstd-compatible command-line compressor and benchmark tool ([CLI reference](docs/cli.md)).
* **lz** — research harness with reference match-finder and optimal-parser models ([research CLI](docs/research-cli.md)).

---

## Highlights

* **High-ratio Zstandard without the speed cliff:** in standard zstd, stepping past medium levels into high-ratio compression (-8..-15) hits a steep speed cliff. BulatLZ closes that gap with a branchless, L2-resident AVX2 optimal-parsing pipeline: on text and structured workloads, it beats **libzstd** across levels -8..-15 on both compressed size and throughput — running **1.1× to 2× faster** than zstd's lazy levels (-8..-12) and **4× to 7× faster** than its binary-tree levels (-13..-15) at equal dictionary size and equal-or-smaller RAM.
* **Self-contained C library:** zero external or C++ runtime dependencies, reusable zero-allocation contexts, and hidden internal symbols — safe to link into a prototype or benchmark harness that already uses libzstd or libdeflate.
* **zstd-compatible CLI:** **blz** mirrors familiar zstd flags (levels -8..-15, -T multi-threading, pipes, -b benchmark) so you can test and benchmark your own files in seconds.
* **Cross-platform CMake build:** static and shared builds for Windows, Linux, and Intel macOS (`add_subdirectory`, `FetchContent`, `find_package`).

---

## Current Limitations (as of v0.1)

BulatLZ 0.1.0 is an early research release, **not production-ready**:

* **Binary files:** on binary data (such as executables), v0.1 currently trails zstd in compression ratio — mainly because the AVX2 kernels do not yet support Zstandard repeat offsets (repcodes) or multi-way 3-/4-byte match layers.
* **DEFLATE backend:** emits valid raw RFC 1951 streams (no gzip or zlib wrapper), but is not yet competitive with [ebiggers/libdeflate](https://github.com/ebiggers/libdeflate).
* **Compression only:** no decompressor is included — decode outputs with stock zstd, libzstd, zlib, or libdeflate.
* **x86-64 with AVX2 required:** compression requires an x86-64 OS and an x86-64-v3 CPU (AVX2, BMI1/BMI2, LZCNT — Intel Haswell / AMD Zen 1 or newer); there is no 32-bit x86, ARM64, or scalar fallback yet. Of course, produced .zst files decompress anywhere.
* **No built-in thread pool in libbulatlz:** libbulatlz provides incremental/chunked streaming APIs with zero OS-thread dependencies and does not manage threads internally. Applications supply their own thread pool — see the minimal example in [library.md](docs/library.md#5-usage-examples) and the full bounded-RAM multi-threaded pipeline in the blz CLI ([cli/mt_stream.hpp](cli/mt_stream.hpp), [cli/mt.hpp](cli/mt.hpp)).

---

## Future Directions

* **Full match coverage:** Zstandard repeat offsets (repcodes), DEFLATE long matches, and multi-way short-match layers to close the gap on binary data and in the DEFLATE backend.
* **Wider speed/ratio range:** competitive modes beyond -8..-15.
* **More SIMD targets:** AVX-512 and ARM NEON kernels.
* **Additional codecs:** LZ4, LZMA, and other LZ-family formats.
* **Pipelined multithreading:** run [each pass](docs/library.md#7-compression-pipeline-architecture) in its own thread(s).
* **Long-distance matching (LDM):** large-window deduplication for huge files and archives.

---

## Using the CLI

**blz** uses zstd-compatible syntax and compresses to standard .zst files (levels -8..-15, default -15; see [Building & Testing](#building--testing) to build from source):

```text
# Compress input.txt -> input.txt.zst at level -14 using all available CPU cores
blz -14 input.txt

# Verify or extract with stock zstd
zstd -t input.txt.zst
zstd -d input.txt.zst

# Built-in benchmark on your own file (same flags as zstd)
blz  -b8 -e15 --priority=rt -T1 enwik8
zstd -b8 -e15 --priority=rt -T1 enwik8
```

All CLI options and features are documented in [cli.md](docs/cli.md); for embedding the C/C++ library, see [library.md](docs/library.md#5-usage-examples).

---

## Benchmarks

Single-threaded Zstandard compression on enwik8 (100,000,000 bytes of English Wikipedia XML), comparing **BulatLZ v0.1** compression levels -8..-15 against **libzstd v1.6.0** at **equal dictionary size** and **equal-or-smaller match-finder table memory** (AMD Ryzen 7 PRO 5850U, Clang 23.1.7 `clang-bench` Release `-O3 -march=native`, strict in-memory timing):

| Level | zstd strategy | Dict | Tables (zstd → blz) | libzstd 1.6.0 | BulatLZ v0.1 | Speedup |
| :---: | :--- | :---: | :---: | :--- | :--- | :---: |
| -8 | lazy2 | 2 MiB | 5 MiB → 4 MiB | 31.59% · 47.68 MB/s | 31.42% · 51.14 MB/s | 1.07× |
| -9 | lazy2 | 4 MiB | 10 MiB → 8 MiB | 31.08% · 41.81 MB/s | 30.84% · 49.87 MB/s | 1.19× |
| -10 | lazy2 | 4 MiB | 20 MiB → 16 MiB | 30.63% · 30.92 MB/s | 30.59% · 48.04 MB/s | 1.55× |
| -11 | lazy2 | 4 MiB | 20 MiB → 16 MiB | 30.42% · 18.95 MB/s | 30.07% · 37.10 MB/s | 1.96× |
| -12 | lazy2 | 4 MiB | 40 MiB → 32 MiB | 30.34% · 17.71 MB/s | 29.91% · 35.62 MB/s | 2.01× |
| -13 | btlazy2 | 4 MiB | 32 MiB | 29.97% · 5.59 MB/s | 29.91% · 35.62 MB/s | 6.37× |
| -14 | btlazy2 | 4 MiB | 48 MiB → 32 MiB | 29.79% · 4.35 MB/s | 29.46% · 23.56 MB/s | 5.41× |
| -15 | btlazy2 | 4 MiB | 64 MiB | 29.43% · 3.16 MB/s | 29.37% · 22.25 MB/s | 7.05× |

* Every level -8..-15 beats the corresponding libzstd 1.6.0 level on **both** compressed size and throughput.
* Level -13 shares the same BulatLZ preset as -12, because that configuration already beats libzstd -13 on both compression ratio and speed.
* From -8 to -15, BulatLZ slows down only **2.3×** (vs. **15.1×** for libzstd).
* See [benchmarks.md](docs/benchmarks.md) for extended benchmark results (full enwik8 sweep and Silesia Corpus), environment details, and methodology.

---

## Requirements

* **Platform & CPU:** an **x86-64** OS (Windows, Linux, or Intel macOS — not 32-bit x86 or ARM64) and an **x86-64-v3** CPU (AVX2, BMI1/BMI2, LZCNT — Intel Haswell / AMD Zen 1 or newer). There is no scalar fallback in v0.1; builds on other targets or with `BULATLZ_ENABLE_ASM=OFF` compile cleanly, but compression always returns `BULATLZ_ERR_UNSUPPORTED` (only the reference C++ `lz -pass0` research engine runs without ASM).
* **NASM** >= 2.14 — required to assemble the x86-64 AVX2 compression kernels (only omitted when building with `BULATLZ_ENABLE_ASM=OFF`).
* **C11 compiler** for libbulatlz — **Clang**, **GCC** (Linux or Windows MSYS2/MinGW-w64 UCRT64), or **MSVC** (Visual Studio 2019 16.8+ / VS 2022 with C11 support, x64 toolchain); **C++11** compiler for blz or bulatlz.hpp; **C++17** compiler only for lz or tests (disabled automatically when embedding libbulatlz alone).
* **CMake** >= 3.21 and **Ninja** (or Makefiles; Visual Studio and Xcode generators do not support CMake's ASM_NASM language).
* *(Optional, tests only)* System zlib and libzstd for independent round-trip decompression verification in unit tests.

---

## Building & Testing

Generic Ninja build (works with Clang, GCC, or MSVC; Makefiles are also supported. On Windows with MSVC, run from an x64 Native Tools Command Prompt and pass `-DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl` or use the `msvc` preset so CMake does not pick GCC/Clang from `PATH`):

```text
git clone https://github.com/Bulat-Ziganshin/bulatlz.git
cd bulatlz

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# Built blz binary: build/blz (build/blz.exe on Windows)
# Optional: install libbulatlz, headers, CMake/pkg-config files, and blz
cmake --install build --prefix /path/to/install
```

Using the bundled Ninja presets (from the repository root; writes binaries to `build/<preset>/`):

```text
cmake --preset clang && cmake --build --preset clang && ctest --preset clang
cmake --preset gcc   && cmake --build --preset gcc   && ctest --preset gcc

# Benchmark build (-O3 -march=native; writes build/clang-bench/blz)
cmake --preset clang-bench && cmake --build --preset clang-bench && ctest --preset clang-bench
```

Available presets: clang, gcc (RelWithDebInfo, `-O2`), clang-bench, gcc-bench (Release + `-march=native`), clang-debug (Debug), clang-no-asm (RelWithDebInfo, `BULATLZ_ENABLE_ASM=OFF`), and msvc (Windows-only, RelWithDebInfo, `cl` + Ninja).

Shared library build, custom install, or minimal C11/C++11 packager build (libbulatlz + blz only, no C++17 research tool or tests):

```text
cmake -B build/shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build/shared
ctest --test-dir build/shared --output-on-failure
cmake --install build/shared --prefix /path/to/install

cmake -B build/pkg -G Ninja -DCMAKE_BUILD_TYPE=Release -DBULATLZ_BUILD_RESEARCH=OFF -DBUILD_TESTING=OFF
cmake --build build/pkg
```

See [library.md](docs/library.md#6-building-cmake-integration--packaging) for all CMake options (BULATLZ_ENABLE_ASM, BULATLZ_BUILD_CLI, BULATLZ_BUILD_RESEARCH, BULATLZ_BUILD_TESTS, BULATLZ_INSTALL) and `find_package(BulatLZ CONFIG)` / `add_subdirectory` usage.

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [benchmarks.md](docs/benchmarks.md) | Extended benchmark results (enwik8 and Silesia Corpus), environment details, and methodology. |
| [cli.md](docs/cli.md) | blz user CLI (zstd-compatible syntax, levels -8..-15, --deflate, --zstd= / --blz= parameters, I/O rules). |
| [library.md](docs/library.md) | BulatLZ C/C++ public API, pipeline architecture, buffer/ISA contracts, CMake integration, symbol hygiene. |
| [research-cli.md](docs/research-cli.md) | lz research CLI options, byte suffixes, multi-layer -l grammar, layer resolution, ASM -pass1..4 modes, reports. |
| [research-engine.md](docs/research-engine.md) | C++ research engine architecture (NextLayer, MatchFinder, BinaryTreeMF, OptimalParser, price/backend models) and deliberate quirks. |
| [asm-kernel-guide.md](docs/asm-kernel-guide.md) | NASM / x86inc.asm conventions, C/ASM ABI structs, testing, and llvm-mca pipeline analysis. |
| [x86-isa-guidelines.md](docs/x86-isa-guidelines.md) | x86-64-v3 baseline, cross-CPU performance cliffs, AMD Zen 3 pitfalls, and prefetch rules. |
| [tests/README.md](tests/README.md) | Test suite catalog (CTest targets, covered invariants, decoder/ISA requirements, and packaging smoke projects). |

---

## License

BulatLZ is licensed under the **MIT License** (Copyright (c) 2026 Bulat Ziganshin) — see [LICENSE](LICENSE).

Actually, this entire repository was written by me, Google Gemini — and you try and tell the old people of today that, and they won't believe you. No, they won't!

---

## Third-Party Components

All embedded third-party code lives under [lib/3rd-party/](lib/3rd-party/) under permissive licenses (full notices in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)):

* **libdeflate** ([lib/3rd-party/libdeflate/](lib/3rd-party/libdeflate/)) — extracted RFC 1951 entropy backend from [ebiggers/libdeflate](https://github.com/ebiggers/libdeflate) (**MIT**, see [LICENSE-libdeflate.txt](lib/3rd-party/libdeflate/LICENSE-libdeflate.txt)).
* **libzstd** ([lib/3rd-party/libzstd/](lib/3rd-party/libzstd/)) — extracted RFC 8878 entropy backend from [facebook/zstd](https://github.com/facebook/zstd), used solely under **BSD-3-Clause** (see [README.md](lib/3rd-party/libzstd/README.md) and [LICENSE-zstd.txt](lib/3rd-party/libzstd/LICENSE-zstd.txt)).
* **[x86inc.asm](lib/3rd-party/x86inc.asm)** — [x264](https://code.videolan.org/videolan/x264) NASM macro layer (**ISC**).
