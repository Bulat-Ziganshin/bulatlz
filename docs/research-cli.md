# **`lz` Command-Line Interface Reference**

This document specifies the command-line options, byte-size suffixes, multi-layer `-l` syntax, layer resolution rules, and report output of `lz` (implemented in [`research/config.hpp`](../research/config.hpp), [`research/utils.hpp`](../research/utils.hpp), [`research/stats.hpp`](../research/stats.hpp), [`research/fast.hpp`](../research/fast.hpp), and [`research/main.cpp`](../research/main.cpp)). For the C++ research engine invoked by `-pass0`, see [`docs/research-engine.md`](research-engine.md); for the underlying C/C++ library API invoked by `-pass1..-pass4`, see [`docs/library.md`](library.md).

---

## **1. Synopsis and General Parsing Rules**

```text
lz [options] <file>
```

* **Order-independent**: options and `<file>` may appear in any position on the command line. Exactly one `<file>` argument is required.
* **Fused or space-separated values**: `-d22` and `-d 22`, `-l3,5` and `-l 3,5` are equivalent. Bare boolean flags (`-i`, `-i-`, `-bt`, `-bt-`, `-deflate`, `-deflate64`, `-zstd`) do not take a following argument.
* **Repeated options**: if an option is specified multiple times, the last occurrence wins (including `-l`, which replaces any earlier `-l` specification).
* **Input size limit**: `filesize <= UINT32_MAX - max_overrun`, where `max_overrun = max_match_len + 8` in reference mode (`-pass0`) and `max(max_match_len + 8, 128)` in ASM mode (`-pass1..-pass4`). ASM 4-byte Pass 1 (`-l4`, or DEFLATE `-l3`) additionally limits input to <= 2 GiB.

---

## **2. Execution Modes and Pipeline Topologies**

`lz` supports **1 to 3 nested match-finder layers** feeding a single `OptimalParser`:
* **1, 2, or 3 hash-chain (`MatchFinder`) layers** (`HC1`, `HC2`, `HC3`).
* **0, 1, or 2 hash-chain layers + 1 `BinaryTreeMF` as the outermost layer** (`BT1`, `BT2`, `BT3`).

When `-l` is omitted:

| Command-line flag | Active layers | Layer configuration | Parser `min_match_len` |
| :--- | :--- | :--- | :--- |
| *(default)* | 3 HC layers | `3..3` (64 KiB) → `4..4` (1 MiB) → `5..256` | `3` |
| `-bt` | 1 BT layer | `bt3..256` | `3` |

When `-l` is provided, the exact number of comma-separated layers (`1..3`) determines the pipeline topology; for example, `-l5` runs a single HC layer (`5..256`), `-l3,5` runs 2 HC layers, and `-l3,4,bt5` runs 2 HC layers + 1 BT layer.

> [!NOTE]
> Layers execute innermost-first (`layer 0 -> layer 1 -> layer 2 -> OptimalParser`), emitting matches in increasing length order. Only the outermost layer's skip length advances the driver loop; skipped spans are forwarded via `insert_span` to every active layer whose `skip_insert` is enabled.

---

## **3. Byte-Size Suffixes (b, k, m, g, ^)**

Options that accept byte sizes (`-d`, `-h`, `-ht3`, `-b`, and inline `d`/`h` inside `-l`) support case-insensitive suffixes:

| Suffix | Meaning | Example (4 MiB) |
| :--- | :--- | :--- |
| b / B | Bytes (N) | 4194304b |
| k / K | KiB (`N * 1024`) | 4096k |
| m / M | MiB (`N * 1024^2`) | 4m |
| g / G | GiB (`N * 1024^3`) | 1g (1 GiB) |
| `^` | Power of 2 (`1ULL << N`, 0 <= N < 64) | 22^ |

* **Default suffix when omitted**:
  * `-d`, `-h`, `-ht3`, and inline `d`/`h` inside `-l` default to **`^`** (power of 2): `-d22` ≡ `-d22^` ≡ `-d4m` ≡ `-d4096k` ≡ `-d4194304b`.
  * `-b` defaults to **k** (KiB): `-b16` ≡ `-b16k` (16,384 bytes).
* **Validation**:
  * All byte sizes must resolve to at least 1 byte (so `-d0b`, `-d0k`, `-h0m`, `-b0b` are rejected, whereas `-d0` resolves to `2^0 = 1` byte).
  * `-b` must fit in `uint32_t` (<= 4,294,967,295 bytes); `-ht3` is capped at 128 MiB (134,217,728 bytes).
  * Standalone `-d`, `-h`, `-ht3`, `-b` reject any trailing characters after the suffix (e.g. `-d4mfoo` is an error).

---

## **4. Free Options (Outermost Layer & Parser)**

Free match-finder options apply to the **outermost (last) layer** as defaults/fallbacks (see [Section 6](#6-layer-defaults-merging-and-priority-rules) for `-l` priority).

| Option | Target | Range | Default | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `-d<S>` | Dictionary size | `>= 1` byte | `1g` (`1 GiB`) | Clamped to `max(1, filesize)`. Bare `N` means `2^N`. |
| `-h<S>` | Hash table budget | `>= 1` byte | `dictsize` | Rounded to power-of-2 bucket/entry count; bare `N` means `2^N`. |
| `-w<N>` | Search depth `W` | `0 .. UINT32_MAX` | `8` | `0` disables search/insert on that layer (nested inner layers still run). |
| `-m<N>` | Max match length | `min_len .. UINT32_MAX - 8` | `256` | Also updates `overrun = max_match_len + 8`. |
| `-t<N>` | Stage-1 tag size | `0 .. 8` bytes | `4` (`0` for BT) | Ignored/forced to `0` on `BinaryTreeMF` layers. |
| `-s<N>` | Skip threshold | `>= 1` (`-s-` disables) | `max_match_len` | Skips `[curpos+1 .. curpos+len)` after a match `>= N`. `-s-` sets `UINT32_MAX`. |
| `-i` / `-i-` | Insert on skip | boolean | `-i` (`true`) | `-i` inserts skipped positions via `insert_span`; `-i-` drops them. |
| `-bt` / `-bt-` | Binary tree mode | boolean | `-bt-` (`false`) | Selects `BinaryTreeMF` on the outermost layer. |
| `-b<S>` | Parser block size | `1 .. UINT32_MAX` bytes | `128k` | Optimal parser DP block size; bare `N` means `N KiB`. |
| `-f<N>` | Frequency decay | finite `>= 1.0` | `2.0` | Tornado-style frequency divisor at block boundaries. |
| `-deflate` | Deflate preset | flag | *(off)* | Pure preset equivalent to `-d32k -h128k -l4`. Works identically in reference and ASM modes; subsequent `-d`, `-h`, or `-l` options override it. |
| `-deflate64` | Deflate64 preset | flag | *(off)* | Pure preset equivalent to `-d64k -h256k -l4`. Works identically in reference and ASM modes. |
| `-zstd` | Zstd mode | flag | *(off)* | Switches codec/price model to RFC 8878 Zstandard (no repcodes) without changing MF defaults (`-d1g`, `-b128k`, `-m256`). Validates `min_match_len >= 3`, `dictsize <= 2g`, `block_size <= 128k`. Works in both reference mode (`-pass0`, estimator or `-o<file>` `.zst`) and AVX2 ASM mode (`-pass1..-pass4`, with `-pass4` encoding a real `.zst` frame via `lib/3rd-party/libzstd/`). |
| `-o<file>` | Output file | path | *(off)* | Writes compressed stream to `<file>`: raw RFC 1951 DEFLATE by default (`-pass0` or `-pass4`), or a standard RFC 8878 `.zst` frame when combined with `-zstd` (`-pass0` or `-pass4`). In `-pass0` without `-zstd`, `-o` implicitly switches unset defaults to DEFLATE (`-d32k -h128k -m258`, single layer `-l4` when `-l` is omitted, `32k` default on auxiliary layers) and enforces RFC 1951 limits (`dictsize <= 32768`, match length `3..258`, block size `<= (1<<22) - 2`). |

### `hash_bits` Calculation

* **Outermost HC layer (`W > 0`)**: `hash_bits = clamp(log2_ceil(hashtable_size / (W * 8)), 1, 32)`, where `hashtable_size` defaults to the clamped `dictsize` if `-h` was not given.
* **Outermost BT layer (`W > 0`)**: `hash_bits = clamp(log2_ceil(hashtable_size / 4), 1, 32)` (independent of `W`).
* **Auxiliary HC layers (`W > 0`)**: `hash_bits = clamp(log2_ceil(hash_bytes / 4), 1, 32)`.
* **Any layer with `W == 0`**: `hash_bits = 0` (no `head_` or `prev_`/`tree_` tables allocated).

---

## **5. Multi-Layer `-l` Specification Syntax**

```text
-l<layer>[,<layer>[,<layer>]]
```

Each comma-separated `<layer>` follows the grammar:

```text
[:][bt]<min>([:] (-<max> | m<max> | d<S> | h<S> | w<N> | t<N> | s(<N>|-) | i[-]))*
```

### Inline Layer Elements

| Element | Meaning | Example |
| :--- | :--- | :--- |
| `:` | Optional separator (also allowed at the start of a layer, e.g. `-l:bt3`) | `-l3-4:d100m:h20` |
| `bt` | Optional prefix selecting `BinaryTreeMF` (last layer only; `<min>` required) | `-l3,bt4`, `-l:bt3` |
| `<min>` | Required `min_match_len` (`1..8`) | `-l5` |
| `-<max>` or `m<max>` | `max_match_len` (`<min> .. UINT32_MAX - 8`) | `-l3-6` ≡ `-l3m6` |
| `d<S>` | Layer `dictsize` (accepts `b/k/m/g/^`, default `^`) | `-l3:d256k,5` |
| `h<S>` | Layer hash budget (accepts `b/k/m/g/^`, default `^`) | `-l3h20,4:d22,5` |
| `w<N>` | Layer search depth `W` (`>= 0`) | `-l3:w4,5` |
| `t<N>` | Layer Stage-1 tag size (`0..8`) | `-l3:t0,5` |
| `s<N>` or `s-` | Layer skip threshold (`s-` sets `UINT32_MAX`) | `-l3:s-,5` |
| `i` or `i-` | Layer `skip_insert` (`i` enables, `i-` disables) | `-l3:i-,5` |

### Suffix Precedence and Disambiguation

* After `d` or `h`, `b`/`k`/`m`/`g`/`^` is **consumed first as a byte suffix**, not as the next inline option name.
  * `-l3-4:d100m:h20` parses `d = 100 MiB` and then `h = 2^20`.
  * `-l3d100m64` is **invalid**: `d100m` consumes `m` as `MiB`, leaving `64` without an option letter. Use a `:` separator (`-l3d100m:m64`) or place `m64` before `d100m` (`-l3m64d100m`).

### `-l` Constraints

* At most **3 layers** may be specified.
* `min_match_len` must be **strictly increasing** across layers (`layer[i+1].min > layer[i].min`).
* `bt` is allowed **only on the last layer** (e.g. `-l:bt3,5` is rejected).
* A number must immediately follow `bt` (e.g. `-l:bt` is rejected).
* Trailing commas or empty segments (e.g. `-l3,`, `-l,4`, `-l3,,4`) are rejected.

---

## **6. Layer Defaults, Merging, and Priority Rules**

### Auxiliary (Non-Last) Layers

Every layer except the last is resolved as an auxiliary hash-chain layer (`binary_tree = false`):

| Parameter | Default when `min <= 3` | Default when `min >= 4` |
| :--- | :--- | :--- |
| `dictsize` | `64k` (`65,536`, clamped to `max(1, filesize)`) | `1m` (`1,048,576`, clamped to `max(1, filesize)`) |
| `hash_bytes` | `dict_bytes` (`64k` if `d` unset, or explicit `d`) | `dict_bytes` (`1m` if `d` unset, or explicit `d`) |
| `max_match_len` | `min_match_len` (fixed-length `N..N`) | `min_match_len` (fixed-length `N..N`) |
| `W` (`max_chain_len`) | `8` | `8` |
| `tag_size` | `1` | `1` |
| `skip_match_len` | `max_match_len` (early break on first match) | `max_match_len` (early break on first match) |
| `skip_insert` | `true` | `true` |

Inline options on an auxiliary layer override only the specified fields; all unspecified fields keep the defaults above. Note that overriding `d` without `h` derives `hash_bytes` from the specified `d`.

### Last (or Single) Layer

The outermost layer starts from the main-MF defaults (`m=256`, `d=1g`, `h=dictsize`, `w=8`, `t=4`, `s=m`, `i=true`, `bt=false`), applies any free CLI options (`-d`, `-h`, `-w`, `-m`, `-t`, `-s`/`-s-`, `-i`/`-i-`, `-bt`/`-bt-`), and then applies inline options from the last `-l` segment. **Inline `-l` settings take priority over free CLI options** on a per-field basis:

* Example: `-w32 -d22 -l3,5:w4` resolves layer 2 (`5..256`) with `W = 4` (from `-l`) and `dictsize = 4 MiB` (from free `-d22`).
* Example: `-bt -l4` makes the single layer `bt4..256` because `-l4` did not explicitly set `bt`/`bt-`.

### Interaction with `OptimalParser`

* `OptimalParserConfig::min_match_len` is set to the minimum `min_match_len` across all **active** (`W > 0`) layers (falling back to `layers[0].min_match_len` if every layer has `W == 0`).
* `OptimalParserConfig::max_match_len` is the maximum `max_match_len` across all layers, and `overrun` is `max_match_len + 8`.

---

## **7. Report Output Format**

* **Single-layer runs** (`1` layer, e.g. `-bt`, `-l5`, `-l:bt3`):
  * Prints `File: <name> (<size> bytes)` and one `Config: ...` line (omitted if `W == 0`).
  * Prints `--- Execution & Slots ---` with `Time:` followed by slot, Stage 1/Stage 2, long-match, and chain-step tables (or `Time:` only if `W == 0`).
* **Multi-layer runs** (`2` or `3` layers, e.g. default `3,4,5` or `-l3,bt4`):
  * Prints `File: <name> (<size> bytes)` followed by one `Layer <min>..<max>: ...` line for each active (`W > 0`) layer.
  * Prints a single global `--- Execution ---` block with `Time:`, then `=== Layer <min>..<max> ===` blocks for each active (`W > 0`) layer.
* Both single-layer and multi-layer reference runs print `--- Parser Match & Group Stats ---` (match-length overflow `> 8/16/24/32/48/64` and cumulative matches-per-position `>0..>8` distributions across single positions and `16/32/64`-position groups), followed by the codec/estimator summary block:
  * **Default estimator:** `--- Optimal Parser ---` (block size/count, frequency decay, `len`, token counts, estimated bytes, `%`, `MB/s`).
  * **`-zstd` estimator:** `--- Optimal Parser (Zstd) ---` (same fields using `ZstdPriceModel`).
  * **`-o<file>` (DEFLATE):** `--- DEFLATE Backend (RFC 1951, libdeflate) ---` (block size/count, `len`, token counts, real compressed size, `%`, `MB/s`).
  * **`-zstd -o<file>`:** `--- Zstd Backend (RFC 8878, incremental libzstd entropy, no repcodes) ---` (block size/count, `windowLog`, decay, `len`, token counts, both estimated and real compressed sizes, `%`, `MB/s`).

---

## **8. ASM Pipeline Mode**

lz includes independent AVX2 pipelines implemented in [deflate_pipeline.c](../lib/deflate/deflate_pipeline.c) and [zstd_pipeline.c](../lib/zstd/zstd_pipeline.c) (sharing pipeline and Pass 1..2 match-finder logic in [pipeline_common.c](../lib/common/pipeline_common.c) and [mf_runner.c](../lib/common/mf_runner.c)), invoked via the public API ([bulatlz.hpp](../include/bulatlz.hpp)) from the thin CLI runner [fast.hpp](../research/fast.hpp) for measuring match-finder / optimal-parser throughput and running real RFC 1951 DEFLATE and RFC 8878 Zstandard compression.

### Mode & Width Flags

| Option | Meaning | Default |
| :--- | :--- | :--- |
| `-pass0` | Disable ASM mode (use the reference pipeline). | *(default)* |
| `-pass1` | Run ASM Pass 1 (2D hash-table candidate generator) only. | *(off)* |
| `-pass2` | Run ASM Pass 1 + Pass 2 (match length extension & Pareto filter). | *(off)* |
| `-pass3` | Run ASM Pass 1 + Pass 2 + forward AVX2 Optimal Parser: DEFLATE (lengths N..32, fixed RFC 1951 static prices) or, with `-zstd`, 2-state Zstd (DP lengths N..34 plus greedy long matches up to `min(max_match_len, block_size)`, RFC 8878 default prices), with inline 3–4-byte short-match lookup when `-l3` is selected (see [library.md](library.md#7-compression-pipeline-architecture)). | *(off)* |
| `-pass4` | Run full ASM Pass 1..4: adds backward traceback, real bitstream encoding, and inter-block adaptive price recalculation. Defaults to DEFLATE (`-d32k -h128k -l4 -m258`), or Zstandard with `-zstd` (`-l4 -b128k -m256`, default `-d1g` clamped to filesize). May be combined with `-o<file>`. | *(off)* |
| `-zstd` | Select the Zstd RFC 8878 model: reference estimator / .zst encoder in `-pass0`, or 2-state AVX2 Zstd pipeline in `-pass1..-pass4` (`dictsize <= 2 GiB`, `block_size <= 128 KiB`). | *(off)* |
| `-deflate` | Pure preset equivalent to `-d32k -h128k -l4` (in ASM mode, `-l4` automatically selects the fast 4-byte-hash D=2 Pass 1 kernel). | *(off)* |
| `-deflate64` | Pure preset equivalent to `-d64k -h256k -l4` (in ASM mode, `-l4` automatically selects the fast 4-byte-hash D=2 Pass 1 kernel). | *(off)* |
| `-x<N>` | Pass 2 fast compare width M (32 or 64). | 32 |
| `-k<N>` | Pass 3 inline matches per position K (2, 3, 4, or 5; excess > K handled on cold path). | auto (2 for Zstd W=8, 3 otherwise) |
| `-ht3<S>` | Pass 3/4 3-byte short-match table budget in bytes with `-l3` (1 B..128 MiB, rounded up to power-of-2 entries, min 16 B; bare N means 2^N bytes). | 128k Zstd / 64k DEFLATE (ht3_bits 14 / 13) |

* `-pass<N>` accepts 0..4 (fused `-pass4` or space-separated `-pass 4`); repeated flags override earlier ones (last wins).
* Only the total kernel-loop wall time is measured (table/output buffer allocation and zero-initialization are timed separately before the loop, and writing `-o<file>` happens after the loop). Pass deltas can be estimated by subtracting `-pass1` from `-pass2`, and so on.

### Options Used vs. Ignored in ASM Mode

* **Used:**
  * `-l<N>` (and inline parameters on the last layer): sets `min_match_len` (N, default 5 in `-pass1..-pass3`, 4 in `-pass4`) and per-layer w/h/d/m overrides. **ASM mode supports N = 3 (`-l3`, inline 3–4-byte short-match lookup in Pass 3/4 paired with 4-byte Pass 1/2 on DEFLATE or 5-byte Pass 1/2 on `-zstd`), N = 4 (`-l4`, 4-byte Pass 1/2: D = 2 register prefetch, input <= 2 GiB), and N = 5 (`-l5`, 5-byte Pass 1/2: `hbuf` prefetch with D = 64 for W = 8/16 and D = 32 for W = 32)**; any other N is rejected with an error.
  * `-w<N>`: hash-table row width W; **must be 8, 16, or 32** (default: 8).
  * `-d<S>`: dictionary window size in Pass 1 (rejects candidates with `cur - pos >= dictsize` as well as empty `pos == 0` table slots, matching the reference match finder) and default hash-table budget when `-h` is omitted. In DEFLATE `-pass4`, defaults to 32k and must be <= 32,768; in `-zstd -pass4`, up to 2 GiB.
  * `-h<S>`: hash-table budget (defaults to clamped `dictsize`, or 128k in DEFLATE `-pass4`; rounded to a power of 2 in rows of `W * 8` bytes; capped at **32 GiB** because row qword offsets are 32-bit with `*8` SIB scaling).
  * `-m<N>`: `max_match_len` (default: 256, or 258 in DEFLATE `-pass4`; `-pass2..-pass4` require `max_match_len >= M`; DEFLATE `-pass3` / `-pass4` truncate match lengths > 32, while `-zstd -pass3` / `-pass4` support matches up to `min(max_match_len, block_size)` via greedy jumps above 34).
  * `-b<S>`: DP / codec block size in `-pass3` / `-pass4` (default: 128k, max 128k for `-zstd`; ignored by `-pass1` / `-pass2`).
  * `-o<file>`: writes the compressed bitstream produced by `-pass0` or `-pass4` (raw RFC 1951 DEFLATE by default, or .zst with `-zstd`; rejected with `-pass1..-pass3`).
* **Ignored:** `-t`, `-s`/`-s-`, `-i`/`-i-`, `-bt`/`-bt-`, `-f`, and any auxiliary (non-last) `-l` layers.

### Buffer Reuse and Report Format

* Reuses compact 64-byte-aligned L2-resident batch buffers across the whole input: `prefetch_indexes` (`BULATLZ_BATCH_POSITIONS = 8,192`), `candidates` (`BULATLZ_BATCH_CAND_CAP = 3,840`), `matches`, a 4 KiB `lut`, plus per-block `bulatlz_match_buf` and `best_dp_bytes` (and at `-pass3`/`-pass4` with `-l3`, the `ht3` short-match table and per-block `short_dist` buffer).
* `-pass1` / `-pass2` report match-finding positions (excluding position 0 and the final Pass 1 tail: 3 bytes for 4-byte Pass 1, or 4 bytes for 5-byte Pass 1); `-pass3` / `-pass4` cover all `filesize` positions.
* Prints `Config (ASM):` (or `Config (ASM, Zstd):` with `-zstd`), appending `ht3_bits` and `ht3` size when active at `-pass3`/`-pass4` with `-l3`, followed by `Init (alloc+zero):` and `--- Execution ---` with `Time:` (seconds, MB/s, ns/pos), `Positions processed:` (with batch count and average positions/batch), `Candidates total:`, `Matches emitted:` (for `-pass2`..`-pass4`), `Estimated size:` (for `-pass3` / `-pass4`), and `Tokens:` + `Compressed size:` (for `-pass4`).

---

## **9. Examples**

```text
# Default 3-layer HC pipeline (3..3 @ 64 KiB, 4..4 @ 1 MiB, 5..256 @ 1 GiB)
lz input.bin

# Default single BinaryTreeMF (bt3..256)
lz -bt input.bin

# Equivalent ways to specify a 4 MiB dict and 16 KiB parser block
lz -d22 -b16 input.bin
lz -d22^ -b16k input.bin
lz -d4m -b16k input.bin
lz -d4096k -b16k input.bin

# Legacy single hash-chain MF starting at min_match_len = 5
lz -l5 input.bin

# Compact single-layer inline config (min=3, max=256, dict=16 MiB, hash=1 MiB)
lz -l3m256d24h20 input.bin

# Inline range with ':' separator and byte suffix ('m' after 100 means MiB)
lz -l3-4:d100m:h20 input.bin

# Custom 3-layer HC: 3..3 with 1 MiB hash, 4..32 with 4 MiB dict/hash, 5..256
lz -l3h20,4:d22:m32,5-256 input.bin

# Hybrid HC + BT pipelines (0/1/2 HC layers + BT outermost)
lz -l:bt3 input.bin
lz -l3,bt4 input.bin
lz -l3,4,bt5 input.bin

# Priority: -l overrides free -w32 and -i-, while inheriting free -d22
lz -w32 -d22 -i- -l3,5:w4:i input.bin

# Disable outer 5..256 layer while keeping auxiliary 3..3 and 4..4 active
lz -w0 input.bin

# ASM Pass 1 only with W=8 and 512 MiB hash table (default D=64 via hbuf)
lz -pass1 -h512m input.bin

# Deflate preset in reference mode (equivalent to -d32k -h128k -l4)
lz -deflate input.bin

# ASM Pass 1 / Pass 2 with Deflate (-d32k -h128k -l4) or Deflate64 (-d64k -h256k -l4) -> auto N=4, D=2
lz -deflate -pass1 input.bin
lz -deflate64 -pass2 input.bin

# ASM Pass 1 + Pass 2 with W=16, M=32, 1 GiB hash table
lz -pass2 -w16 -x32 -h1g input.bin

# ASM Pass 1 + Pass 2 with M=64 and max match length 1024
lz -pass2 -x64 -m1024 -h256m input.bin

# ASM Pass 3 forward optimal-parser benchmark (DEFLATE and Zstd, K=4)
lz -deflate -pass3 -k4 input.bin
lz -zstd -pass3 -d1m -k4 input.bin

# Full ASM Pass 4 compression to raw DEFLATE or Zstandard (.zst) files
lz -deflate -pass4 -o out.deflate input.bin
lz -zstd -pass4 -d1m -h4m -o out.zst input.bin

# Reference Zstd estimator and real .zst compression
lz -zstd -d4m input.bin
lz -zstd -d4m -o out-ref.zst input.bin
```
