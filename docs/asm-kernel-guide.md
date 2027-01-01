# ASM Kernel Authoring & Integration Guide

This document defines the project conventions for authoring, integrating, verifying, and statically analyzing hand-written x86-64 NASM kernels (`NASM + x86inc.asm`).

For instruction-set baselines (`x86-64-v3`), Zen 3 microarchitectural pitfalls, and prefetch behavior, see [`docs/x86-isa-guidelines.md`](x86-isa-guidelines.md). For CMake presets, build options, and test commands, see [`AGENTS.md`](../AGENTS.md) and [`docs/library.md`](library.md).

---

## 1. File Layout & `%include` Rules

All build commands run from the project root:

* **Kernel sources:** grouped by target ISA under `lib/asm/<isa>/*.asm` — currently `lib/asm/avx2/*.asm` (and later `lib/asm/sse4/*.asm`, `lib/asm/avx512/*.asm`, etc.).
* **Shared x64 ABI definitions:** live in `lib/asm/x64_abi.inc` (NASM) and `lib/asm/x64_abi.h` (C11, with `extern "C"` guards for C++ callers). These files are ISA-agnostic (independent of SSE4 / AVX2 / AVX-512); each `.asm` kernel selects its own vector width with `INIT_XMM` / `INIT_YMM` / `INIT_ZMM`.
* **`x86inc.asm` location:** `lib/3rd-party/x86inc.asm` (single shared copy).
* **Single include entry point:** every `lib/asm/<isa>/*.asm` file should include **only** `%include "asm/x64_abi.inc"` (do not `%include "3rd-party/x86inc.asm"` directly).
* **Keep `x86inc.asm` defaults & cross-platform ABI guards inside `lib/asm/x64_abi.inc`:** define `ARCH_X86_64=1`, `ARCH_X86_32=0`, `STACK_ALIGNMENT=16`, and `private_prefix=bulatlz_asm` (wrapped in `%ifndef` guards), plus automatic `PREFIX` on `macho64` (`%ifidn __OUTPUT_FORMAT__, macho64`; `x86inc.asm` enables `HAVE_PRIVATE_EXTERN 1` on NASM >= 2.14 so symbols emit as `private external _bulatlz_asm_*`) and `PIC=1` on non-`win64` targets (`elf64`/`macho64`) right before `%include "3rd-party/x86inc.asm"`.
* **Resolve `%include` relative to `lib/`:** CMake passes `-I"<project-root>/lib/"` to `nasm` (when invoking `nasm` manually from the project root, pass `-Ilib/`), so every `%include` path inside `lib/asm/` is written relative to `lib/` (e.g., `"asm/x64_abi.inc"`, `"3rd-party/x86inc.asm"`).

---

## 2. `x86inc.asm` Conventions & Common Pitfalls

1. **Function prologue / epilogue & ABI portability:**
   * Always select the vector width with `INIT_YMM avx2` (or `INIT_XMM` / `INIT_ZMM` when appropriate), declare exported functions with `cglobal <name>, <args>, <gprs>, <xmms>, <arg_names...>`, and finish with `RET`.
   * `x86inc.asm` automatically translates argument registers, saves/restores Win64 callee-saved GPRs and `XMM6–XMM15`, maintains stack alignment, and emits `vzeroupper` in `RET` under `INIT_YMM`.
2. **Use symbolic registers only:**
   * Inside kernel bodies, address GPRs via `r0..r14` (`r0d..r14d`) and vector registers via `m0..m15`. Never hardcode SysV (`rdi`/`rsi`) or Win64 (`rcx`/`rdx`) argument registers, as physical mappings differ across ABIs.
3. **Automatic symbol naming:**
   * `cglobal <name>` automatically adds `<private_prefix>_` and the `INIT_*` ISA suffix, so omit `_avx2` in `<name>` (e.g., under `INIT_YMM avx2`, `cglobal opt_mf_pass2_m64, ...` exports `bulatlz_asm_opt_mf_pass2_m64_avx2`).
4. **Return values (`rax` / `eax`, not `r0`):**
   * On Win64, `r0` maps to `rcx` (first argument), not `rax`. Always place return values in `rax`/`eax` before `RET`. (Note that `r6` aliases `rax` in `x86inc.asm` only when `>= 7` GPRs are requested; writing `rax`/`eax` explicitly before `RET` is safe regardless of GPR count.)
5. **Vector width aliases (`mN` vs `xmN`):**
   * Under `INIT_YMM avx2`, `m0..m15` expand to `ymm0..ymm15`, whereas `xm0..xm15` expand to the lower 128-bit `xmm0..xmm15`. Use `xmN` explicitly for instructions that take an XMM operand (e.g., `vmovq xm0, rax`, `vmovd eax, xm0`, `vpbroadcastd m13, xm13`).
6. **Read-only tables & RIP-relative addressing:**
   * Place lookup tables and vector masks in `SECTION_RODATA 32` (ensures portable 32-byte alignment across Win64 COFF64, Linux ELF64, and macOS Mach-O64) and reference labels with `[rel label]`.
7. **Loop alignment & local stack slots:**
   * Place `ALIGN 32` before hot loops for Zen 3 Op Cache efficiency.
   * If a kernel needs local stack scratch space, request it via `cglobal`'s stack-allocation parameter rather than manual `sub rsp` / `add rsp`, which would break `x86inc.asm`'s automatic `RET` epilogue.

---

## 3. C <-> ASM Interface & Buffer Safety Contract

1. **Prefer a single POD context pointer (`*Ctx*`):**
   * On Win64, only 4 arguments are passed in registers (`rcx, rdx, r8, r9`). For kernels with many parameters or streaming in/out state, pass a single pointer to a POD context struct (`r0`).
   * Declare exported entry points in `lib/asm/x64_abi.h` inside its `#ifdef __cplusplus` `extern "C"` block.
2. **Compile-time struct layout enforcement:**
   * Mirror every C context/output struct in `lib/asm/x64_abi.inc` using NASM `struc` and guard the total size with a NASM compile-time check:
     ```nasm
     %if Pass2Ctx_size != 48
         %error "Pass2Ctx_size mismatch with lib/asm/x64_abi.h (expected 48)"
     %endif
     ```
   * Validate `sizeof` and every field `offsetof` in `lib/asm/x64_abi.h` using `BULATLZ_STATIC_ASSERT` (`_Static_assert` in C11 / `static_assert` in C++).
3. **Document buffer padding / overrun preconditions explicitly:**
   * In the header comments of every `*Ctx` struct, list all safety preconditions relied upon by the ASM loop:
     * readable `overrun` padding past the logical end of `src` (or 0 bytes when the kernel handles tails in-bounds);
     * lookahead prefetch tail entries (e.g., `PASS2_PREFETCH_DIST = 64` zeroed offsets past `num_candidates`);
     * extra output slot(s) for branchless speculative or unaligned tail stores;
     * minimum/maximum parameter bounds (e.g., `max_match_len >= 64`).

---

## 4. Verification & Testing Requirements

Every ASM kernel added to `lib/asm/` must ship with:

1. **Bit-exact C/C++ reference implementation** exercising the exact same `*Ctx` contract.
2. **Automated unit test in `tests/lib/`** comparing ASM vs reference across:
   * empty input / zero candidates;
   * all-zeros or highly repetitive buffers (forcing maximum lengths and cold `.long_match` paths);
   * exact boundary lengths around vector widths and limits (e.g., `0, 1, 31, 32, 33, 63, 64, 65, max_match_len`);
   * randomized fuzz inputs;
   * chunk-boundary streaming continuity (when the kernel updates persistent state inside `*Ctx`).
3. **Dual-compiler CMake/CTest verification:** build and run the full CTest suite with **both** `clang` and `gcc` presets (`cmake --preset clang && cmake --build --preset clang && ctest --preset clang`, and likewise for `gcc` — plus `clang-debug` and `-DBUILD_SHARED_LIBS=ON` when adding or renaming kernel symbols so `test-bulatlz-symbols` verifies symbol hygiene) with zero warnings after every edit to `.asm`, `lib/asm/x64_abi.inc`, or `lib/asm/x64_abi.h`.

---

## 5. Static Pipeline Analysis (`llvm-mca`) & Win64 SEH Note

### Analyzing Hot Loops with `llvm-mca`

Because `llvm-mca` does not parse NASM syntax or `x86inc.asm` macros, always inspect the **macro-expanded** instructions from the assembled object file:

```text
# From project root (using CMake-built object — .asm.obj on Windows, .asm.o on Linux/macOS):
llvm-objdump -d --x86-asm-syntax=intel build/clang/CMakeFiles/bulatlz_asm.dir/lib/asm/avx2/opt-mf-pass2.asm.obj
```

Copy the disassembled hot-loop instructions into a temporary snippet (`loop.s`) and feed it to `llvm-mca`:

```text
llvm-mca -mcpu=znver3 -timeline < loop.s
# Optional cross-architecture checks:
llvm-mca -mcpu=skylake < loop.s
llvm-mca -mcpu=alderlake < loop.s
llvm-mca -mcpu=znver5 < loop.s
```

Check renamer throughput, AGU/LSU load-store pressure, scalar ALU utilization, and SIMD / shuffle port saturation against the target microarchitecture.

### Win64 SEH Unwind Tables

NASM does not automatically emit Win64 `.pdata`/`.xdata` unwind metadata. This is completely safe for pure C-ABI leaf kernels (no C++ exceptions propagate across the frame), though Windows sampling profilers (WPA/ETW) may truncate call stacks above the ASM frame while still attributing samples accurately inside the kernel itself.