# BulatLZ Documentation

For the project overview, benchmarks, and quickstart, see the top-level [README.md](../README.md).

| Document | Contents |
| :--- | :--- |
| [benchmarks.md](benchmarks.md) | Extended benchmark results (enwik8 and Silesia Corpus), environment details, and methodology. |
| [cli.md](cli.md) | blz user CLI (zstd-compatible syntax, levels -8..-15, --deflate, --zstd= / --blz= parameters, I/O rules). |
| [library.md](library.md) | BulatLZ C/C++ public API, pipeline architecture, buffer/ISA contracts, CMake integration, symbol hygiene. |
| [research-cli.md](research-cli.md) | lz research CLI options, byte suffixes, multi-layer -l grammar, layer resolution, ASM -pass1..4 modes, reports. |
| [research-engine.md](research-engine.md) | C++ research engine architecture (NextLayer, MatchFinder, BinaryTreeMF, OptimalParser, price/backend models) and deliberate quirks. |
| [asm-kernel-guide.md](asm-kernel-guide.md) | NASM / x86inc.asm conventions, C/ASM ABI structs, testing, and llvm-mca pipeline analysis. |
| [x86-isa-guidelines.md](x86-isa-guidelines.md) | x86-64-v3 baseline, cross-CPU performance cliffs, AMD Zen 3 pitfalls, and prefetch rules. |
| [tests/README.md](../tests/README.md) | Test suite catalog (CTest targets, covered invariants, decoder/ISA requirements, and packaging smoke projects). |
