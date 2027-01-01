# x86-64 / AMD Zen 3 ISA Guidelines for Hand-Written ASM Kernels

This document covers instruction-set selection for AVX2 kernels in this repository: target ISA baseline, cross-CPU performance hazards, instructions to avoid on AMD Zen 3 (`znver3`), and cache prefetch behavior.

For NASM / `x86inc.asm` conventions, C/ASM ABI contracts, testing, and `llvm-mca` workflow, see [`docs/asm-kernel-guide.md`](asm-kernel-guide.md). For build commands and runtime ISA dispatch, see [`AGENTS.md`](../AGENTS.md) and [`docs/library.md`](library.md).

---

## 1. Baseline ISA (`x86-64-v3`)

All AVX2 kernels target the **`x86-64-v3`** baseline, which is universally supported across mainstream AVX2 CPUs (Intel Haswell through Arrow Lake, AMD Excavator and Zen 1 through Zen 5):

* **Vector:** SSE2, SSSE3, SSE4.1, SSE4.2, AVX, AVX2, FMA3, F16C
* **Bit manipulation / scalar:** BMI1 (`blsi`, `tzcnt`, `andn`, ...), BMI2 (`shlx`, `shrx`, `sarx`, `rorx`, `pext`, `pdep`), `LZCNT`, `POPCNT`, `MOVBE`, `CRC32`

---

## 2. Extensions Present on Zen 3 but Missing on Other AVX2 CPUs

Do **not** use the following instructions inside default `x86-64-v3` AVX2 kernels without adding explicit CPUID dispatch (current runtime `x86-64-v3` CPUID + `XGETBV` detection lives in [`lib/common/cpu_features.h`](../lib/common/cpu_features.h) and is exposed via `bulatlz_detect_isa()`):

* **`VAES` and 256-bit `VPCLMULQDQ`:** supported on Zen 3+ and Intel Ice Lake / Alder Lake+, **absent** on Haswell, Broadwell, Skylake, Coffee/Comet Lake, Zen 1, and Zen 2.
* **`SSE4a` (`extrq`, `insertq`, `movntss`, `movntsd`) and AMD-specific (`CLZERO`, `RDPRU`, `MONITORX`):** **absent** on all Intel CPUs (`#UD`). `RDPRU` (user-space APERF/MPERF) is great for local Zen 3 benchmarking harnesses, but guard it behind CPUID.
* **`ADX` (`adcx`, `adox`) and `PREFETCHW`:** absent on Intel Haswell (available from Broadwell and Zen 1 onward; note that `PREFETCHW` decodes as a silent NOP on Haswell rather than `#UD`).
* **`SHA`:** absent on Intel Haswell through Comet Lake (available on Zen 1+ and Intel Ice Lake+).

---

## 3. Portable AVX2 Instructions with Severe Cross-CPU Performance Cliffs

These instructions are architecturally valid across `x86-64-v3`, but behave very differently across microarchitectures:

| Instruction / Pattern | AMD Zen 3 | Other AVX2 CPUs | Notes for LZ Kernels |
| :--- | :--- | :--- | :--- |
| **`PEXT` / `PDEP` (BMI2)** | Hardware: 1 uop, 3c lat, 1/c tp | **Zen 1 / Zen+ / Zen 2:** microcoded, **~18 cycles** (6–18+ uops); Excavator: 200+ cycles | Avoid in default hot paths if Zen 1/2 matters (Pass 1 currently packs candidate lanes via `vpermd` + `compress_lut` instead; for scalar bit packing, prefer multiply-by-magic + shift). |
| **`vpblendvb`** | 1 uop, 1c lat, 0.5c tp (`FP0/1`) | **Intel Haswell / Skylake / Coffee Lake:** **2 uops**, half throughput (fixed in Ice Lake / ADL) | Hot in mask-based DP kernels; keep `vpor` with inverted mask for the first match slot. |
| **SIMD shuffles** (`vpermd`, `vperm2i128`, `vpshufb`, broadcasts) | 2 shuffle pipes (`FP1`/`FP2`) | **Intel Haswell..Arrow Lake:** **1 shuffle port (`p5`)**; **Zen 1:** 256-bit ops split into 2x128-bit | High shuffle density hits `p5` on Intel much earlier than on Zen 3. |
| **`tzcnt` / `lzcnt` / `popcnt`** | 1 uop, 1c lat, 0.25–0.5c tp | **Haswell / Skylake:** 3c lat, 1 port (`p1`) + **false destination dependency** | On Haswell/Skylake, prefer `tzcnt reg, reg` (same src/dst) or zero dst beforehand to avoid loop-carried false dependencies. |
| **`cmov`** | 1 uop, 1c lat | **Haswell:** 2 uops, 2c lat | Pass 2 branchless Pareto chain (`cmovne` -> `cmp` -> `cmovb`) doubles in latency on Haswell. |
| **Indexed stores / RMW** (`[base + idx*scale]`) | 1 macro-op in renamer | **Skylake / ADL:** unlaminates in renamer (+1 uop per instruction) | On Intel, advancing a pointer with `add` can be cheaper than scaled indexed addressing on stores. |

---

## 4. Instructions Available on Zen 3 to Avoid (Slow / Microcoded)

Avoid these in hot loops on Zen 3 even though they are valid AVX2 / x86-64 instructions:

* **`VPGATHERDD` / `VPGATHERQD` / `VGATHER*`:** heavy microcode on Zen 3 (**~39 uops**, ~8–9c reciprocal throughput, up to ~28c latency). Almost always slower than scalar `mov` loads assembled into a vector.
* **`VPMASKMOVD` / `VPMASKMOVQ` / `VMASKMOVPS/PD` (especially stores):** 256-bit masked store is microcoded (**~40+ uops**, ~12c throughput). Never use it for tail writes or match buffers — use an unaligned store with a trash/padding zone or `vpblendvb` + `vmovdqa`.
* **`BSF` and `BSR`:** microcoded on Zen 3 (**6 uops**, 3c lat/tp for `bsf`, 4c for `bsr`). Always use **`tzcnt` / `lzcnt`** (1 uop, 1c).
  * **Flag Trap (`CF` vs `ZF`):** `tzcnt` sets **`CF = 1`** when the **input** is `0` (all bits matched / result equals operand width 32 or 64), whereas **`ZF = 1`** means the **output** is `0` (mismatch at bit 0). Always branch on **`jc`** (not `jz`) for full-vector match / `.long_match` detection.
* **`VPHADDD` / `VPHADDW` / `VPHSUB*`:** horizontal integer ops decode to **6 uops** (~4c latency). Replace with `vpshufd`/`vpalignr` + `vpadd*`.
* **`VPERMD` / `VPERMPS` (hidden cost on Zen 2/3):** **2 uops** on Zen 2 and Zen 3 (became 1 uop in Zen 4), with higher latency from the data operand than the index mask. Use it when arbitrary lane permutation is required (e.g., `compress_lut` in Pass 1), but prefer 1-uop `vpalignr`, `vpshufd`, or `vperm2i128` for regular shifts/rotations.
* **Memory-operand `BT` / `BTS` / `BTR` / `BTC`:** microcoded and slow. Register forms (`bt reg, reg/imm`) are fast (1 uop).
* **`SHLD` / `SHRD` (especially variable `CL`) and `RCL` / `RCR`:** microcoded. Use BMI2 flagless shifts (`shlx`, `shrx`, `sarx`, `rorx` — all 1 uop, 1c).
* **`VZEROALL`:** microcoded. Always use **`VZEROUPPER`** (automatically emitted by `x86inc.asm`'s `RET` under `INIT_YMM`).
* **`LOOP` / `LOOPE` / `JECXZ`, `XLAT`, `XCHG [mem], reg`:** `loop*`/`xlat` are microcoded (use `dec`/`sub` + `jnz`); `xchg` with a memory operand implies an atomic `LOCK` prefix (~15–20+ cycles).
* **`REP MOVSB` / `REP STOSB` on short blocks (< 128–256 B):** microcode startup overhead dominates on short LZ copies and batch-buffer clears; use explicit `vmovdqu` / `vmovdqa`.
* **3-component `LEA` (`lea r, [base + index*scale + disp]`):** **2-cycle latency** and restricted ALU ports on Zen 3 vs 1-cycle latency for 2-component `lea`. Keep `disp == 0` on critical dependency chains.
* **Frequent INT <-> FP domain crossings (`vpinsr*`, `vpextr*`, `vmovd/q`):** ~3-cycle domain-crossing latency (and often 2 uops for `vpinsr*`/`vpextr*`). Pack multiple narrow values into a single 64-bit GPR using shifts/ORs and transfer once with `vmovq`.

---

## 5. Cache Prefetch Instructions on AMD Zen 3 & AVX2 CPUs

Choose prefetch hints based on data locality and cross-core sharing rather than trying to micro-manage individual cache levels:

| Instruction | Target Cache | Coherence Intent | Zen 3 / Cross-CPU Notes |
| :--- | :--- | :--- | :--- |
| **`prefetcht0`** | L1D + L2 + L3 | Read (Shared / Exclusive) | **Default choice** for both hash-table buckets (when single-core owned) and dictionary lookups (`src + matchpos`). If no other core holds the line, it arrives in `E` state and upgrades to `M` on write with zero bus traffic. |
| **`prefetcht1` / `prefetcht2`** | L2+ (bypasses L1D) | Read | Useful only when L1D working-set pressure is measurably high and L2 latency (~12c on Zen 3) can be hidden by OoO execution. Avoid two-stage `T1` + `T0` prefetching on the same address: re-computing the hash or tracking addresses adds renamer/AGU overhead that typically outweighs L1D savings. |
| **`prefetchw`** | L1D / L2 | Write (RFO: Exclusive / Modified) | Only worthwhile when multiple cores contend for the same written cache lines. Unnecessary for 64B-aligned single-core hash buckets (where `E -> M` is already free), **harmful** on read-only input buffers (`src`), and decodes as a **NOP** on Intel Haswell (silent loss of prefetching). |
| **`prefetchnta`** | L1D / L2 (low retention) | Non-temporal read | **AMD Zen Trap:** on Zen 1–5, lines fetched with `NTA` are **not allocated into the L3 victim cache** when evicted from L2. Never use `prefetchnta` on working sets with real locality (neither LZ hash tables nor LZ dictionaries); restrict it strictly to single-pass streaming data with zero reuse. |