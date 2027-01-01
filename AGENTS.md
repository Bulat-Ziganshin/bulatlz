Write project documentation and source-code comments in English.

`BulatLZ` is a high-performance SIMD branchless LZ optimal parser and match-finder
library (`libbulatlz`, C11 + NASM core with C ABI and optional C++11 wrapper),
shipped with the `zstd`-compatible `blz` user CLI and the `lz` research/benchmark harness.

## Building & Testing (CMake + Ninja + CTest)

Run from the project root. Always verify code changes with **both** `clang` and
`gcc` presets (zero warnings):

```text
cmake --preset clang && cmake --build --preset clang && ctest --preset clang
cmake --preset gcc   && cmake --build --preset gcc   && ctest --preset gcc
```

Build outputs are written to `build/<preset>/` (e.g., `build/clang/lz.exe`,
`libbulatlz.a`). Additional presets:
- `clang-bench` / `gcc-bench` (`Release`, `-O3 -march=native`, with `ctest --preset clang-bench` / `gcc-bench`) for local benchmarks.
- `clang-debug` (`Debug`, with `ctest --preset clang-debug`) for unoptimized debug checks.
- `clang-no-asm` (`RelWithDebInfo`, `BULATLZ_ENABLE_ASM=OFF`, with `ctest --preset clang-no-asm`) for non-ASM / `BULATLZ_HAS_ASM` guard checks.
- `msvc` (Windows-only, `RelWithDebInfo`, `cl` + Ninja) for MSVC builds.

Key CMake options:
- `BUILD_SHARED_LIBS` (`OFF` by default) — builds `libbulatlz` as a shared library (`BULATLZ_SHARED=1`) exporting strictly the public `bulatlz_*` symbols.
- `BULATLZ_ENABLE_ASM` — auto-detected (`ON` on x86-64, `OFF` on ARM64 / non-x86-64).
- `BULATLZ_BUILD_CLI`, `BULATLZ_BUILD_RESEARCH`, `BULATLZ_BUILD_TESTS`, `BULATLZ_INSTALL` — default to `${PROJECT_IS_TOP_LEVEL}` for clean `add_subdirectory` / `FetchContent` embedding (`BULATLZ_BUILD_TESTS` also honors `-DBUILD_TESTING=OFF` unless explicitly forced `ON`).

All unit and integration tests live under `tests/` and are registered with CTest (see `tests/README.md` for the full target catalog, invariants, and decoder/ISA requirements). When modifying `BULATLZ_HAS_ASM`-guarded code or tests, also verify `clang-no-asm`. When modifying the public API, visibility, CMake packaging, or third-party backends, also verify `-DBUILD_SHARED_LIBS=ON`.

Test hygiene rules:
- Check `tests/README.md` and the target file's top-of-file test index before adding tests; place new small checks inside the existing thematic `test_*()` function rather than appending overlapping functions at the end of a file.
- Keep test files focused and under ~1000 lines (split into thematic CTest targets with a shared helper header if a file grows past that); update the top-of-file index and `tests/README.md` whenever test functions or targets change.

When adding new `.asm` files under `lib/asm/avx2/`, CMake picks them up
automatically via `CONFIGURE_DEPENDS`. When adding
new `.c`/`.cpp` files, re-run `cmake --preset <name>`.

Before changing reference report or algorithm output, capture golden CLI output
for a matrix of options (`-m16`, `-m64`, `-m256`, `-s100`, `-s64`, `-s-`, `-w16`,
`-w64`, `-b16`, `-f1.5`, `-i-`) and edge inputs (empty file, file shorter than
`max_match_len`, `'A' * 4096`), then compare after the change while ignoring the
`Time:` line. When changing ASM pipelines or entropy backends, also verify
`-pass1..4` and `-zstd -pass4` outputs and compressed sizes.

## ASM Kernels (NASM, x86-64)

Hand-written NASM kernels live under `lib/asm/<isa>/*.asm` (currently
`lib/asm/avx2/*.asm`) and support `win64`, `elf64`, and `macho64` object formats.
CMake passes `-I"<project-root>/lib/"` to `nasm` so `%include` paths resolve
relative to `lib/` from any out-of-tree build directory.
Read `docs/asm-kernel-guide.md` and `docs/x86-isa-guidelines.md` before writing
or modifying ASM code.

## Source Layout & Dependency Rules

Dependencies flow strictly left-to-right (each layer may depend only on layers to its left):

```text
include/ -> cli/ (public API only)                -> tests/
include/ -> lib/ -> research/engine/ -> research/ -> tests/
```

- `include/` — C11 public ABI (`bulatlz.h`) and header-only C++11
  RAII wrapper (`bulatlz.hpp`); zero internal dependencies.
- `lib/` — standalone `libbulatlz` implementation in C11 + NASM with zero C++
  runtime dependencies (zero dependencies on `cli/`, `research/`, or `tests/`):
  C ABI facade (`bulatlz.c`), shared C utilities & runtime `x86-64-v3` CPUID
  detection (`common/`), NASM/C ABI & AVX2 kernels (`asm/`), DEFLATE block encoder
  & Pass 1..4 pipeline (`deflate/`), Zstd Pass 1..4 pipeline (`zstd/`), and
  self-contained permissive third-party backends (`3rd-party/`: `x86inc.asm`,
  `libdeflate`, `libzstd`).
- `cli/` — `blz` user-facing CLI compressor in `zstd` style (depends strictly on
  public `include/` via `bulatlz::bulatlz`; zero internal `lib/` or
  `research/` dependencies).
- `research/` — `lz` research CLI utility and benchmark harness covering both
  C++ research engine pipelines (`-pass0`) and the public `BulatLZ` API (`-pass1..4`)
  (depends only on `include/`, `lib/`, and `research/engine/`).
- `research/engine/` — C++ research engine: match finders, price models, incremental block
  encoders (`deflate_block_encoder.hpp`, `zstd_block_encoder.hpp`), codec backend
  adapters, and `OptimalParser` (depends only on `lib/`).
- `tests/` — all test programs (`tests/lib/`, `tests/cli/`, `tests/research/`); do not place
  tests next to sources.
- `cmake/` — CMake package config template (`BulatLZConfig.cmake.in`),
  pkg-config template (`bulatlz.pc.in`), and `nm`/`llvm-nm` symbol audit script
  (`check_symbols.cmake`).

Namespaces: `bulatlz` (public C++11 wrapper in `include/bulatlz.hpp`),
`blz::cli` (user CLI in `cli/`), `lz::engine` (match finders,
price/backend models, and optimal parser in `research/engine/`), `lz::cli` (research
CLI options, stats, and runners in `research/`). Internal `lib/` code is C11 (`bulatlz_*`, `bdf_*`, `bzs_*` prefixes; NASM `private_prefix` is `bulatlz_asm`).

## Documentation

Read the relevant document before modifying a subsystem:

- `README.md` — project overview, quickstart, and current `v0.1` scope/limitations.
- `docs/README.md` — documentation directory index.
- `docs/benchmarks.md` — extended enwik8 and Silesia Corpus benchmark results, environment details, and methodology.
- `docs/cli.md` — `blz` user CLI syntax, levels `-8`..`-15`, `--deflate`, `--zstd=`/`--blz=` parameters, and I/O contracts.
- `docs/library.md` — `BulatLZ` C/C++ API, Pass 1..4 AVX2 pipeline architecture,
  `src_overrun` & ISA contracts, CMake integration, and symbol visibility.
- `docs/research-cli.md` — `lz` research CLI options, byte suffixes, multi-layer
  `-l` grammar, layer resolution rules, ASM `-pass1..4` flags, and reports.
- `docs/research-engine.md` — C++ research engine architecture (`NextLayer` stack,
  `MatchFinder`, `BinaryTreeMF`, `OptimalParser`, price/backend models) and
  intentional design quirks.
- `docs/asm-kernel-guide.md` — NASM / `x86inc.asm` conventions, C/ASM struct
  contracts, testing, and `llvm-mca` workflow.
- `docs/x86-isa-guidelines.md` — `x86-64-v3` ISA baseline, cross-CPU cliffs,
  Zen 3 microarchitectural pitfalls, and prefetch guidance.
- `tests/README.md` — catalog of all CTest targets, covered invariants, optional
  decoder/ISA requirements, and `tests/packaging/` smoke projects.

### Documentation Style

- Write docs and comments for a first-time reader from the current state of the
  code and API — never as a diff, changelog echo, or defensive contrast against
  older behavior that readers never saw.
- When a limitation is removed, delete it from Limitations and describe the
  capability in Highlights or its dedicated section instead of rewriting the old
  limitation bullet in place.
- Keep introductory sections (Synopsis, Limitations, option tables) concise;
  place algorithmic, threading, and edge-case details in a dedicated section and
  link to it rather than repeating them in multiple places.
- State recurring contracts (e.g., NULL-pointer, invalid-codec, or error
  conventions) once in a shared section rather than repeating them on every
  function or table row.
- Avoid excessive backticks in Markdown documentation:
  - Do not wrap entire table columns of uniform items (functions, constants,
    options, keys, levels, sizes, or doc links) in backticks.
  - Do not wrap headings, link labels, tool/library/platform names, version
    numbers, units, or plain numbers/ranges in backticks.
  - Reserve inline backticks for multi-token commands, code expressions,
    escape sequences, or tokens with Markdown-significant punctuation (such as
    `-`, `--`, `*`, or `<...>`).

## Code Style & Conventions

Reference implementations under `research/engine/` exist for testing multi-layer/BT
configurations, estimating compression ratios, and cross-checking SIMD kernels;
they deliberately imitate how optimized kernels operate even when that looks
unusual for scalar C++. Do not "fix" intentional engine behavior without an
explicit user request (see `docs/research-engine.md`).

"Optimal parser" is a historical name. Both reference and ASM parsers rely on
deliberate compromises: block-local DP, adaptive inter-block prices, Pareto-only
match input, and (in `research/engine/`) optional `-s` skipping and the `prev_match_len_`
shortcut. Do not treat the name as a guarantee of global optimality.

- Keep source and build files (`*.c`, `*.h`, `*.cpp`, `*.hpp`, `*.asm`, `*.inc`,
  `CMakeLists.txt`, CMake scripts, CI YAML, and tests) strictly ASCII, including comments
  and string literals; use ASCII equivalents (`-`, `->`, `<=`, `>=`, `x`) instead of
  Unicode punctuation, arrows, or math symbols. Markdown documentation may use Unicode.
- Includes: standard headers first, then local headers, separated by a blank line.
- CLI options are short fused `-X<number>` (or space-separated) and may appear in
  any position alongside the input file.
- Keep `research/engine/` and internal hot loops free of unnecessary defensive clamping beyond
  algorithm invariants; enforce all public API contracts (`params`, `src_overrun`,
  buffer bounds, CPU ISA) at the `include/` / `lib/` boundary.
- Reports: integer counts use comma thousands separators; numeric table columns
  are sized dynamically to the widest value.
