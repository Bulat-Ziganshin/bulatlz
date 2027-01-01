# **LZ Research Engine Architecture and Design Conventions**

This document describes the architecture, data flow, and deliberate design conventions of the `lz` C++ research engine: match finders ([`research/engine/opt-mf.hpp`](../research/engine/opt-mf.hpp)), price models ([`research/engine/encoder.hpp`](../research/engine/encoder.hpp)), and optimal parser ([`research/engine/opt-parser.hpp`](../research/engine/opt-parser.hpp)). For CLI options, `-l` syntax, layer defaults, and report format, see [`docs/research-cli.md`](research-cli.md).

As stated in [`AGENTS.md`](../AGENTS.md), the research engine exists to model future optimized SIMD/branchless kernels, test configuration parameters, and estimate compression ratios. The behaviors documented below are intentional and must not be altered without an explicit request.

---

# **Part I: Engine Architecture & Data Flow**

## **1. Static `NextLayer` Pipeline Stack**

The reference pipeline is composed at compile time via public inheritance (`class Layer : public NextLayer`), avoiding virtual dispatch and runtime callback indirection:

```text
find_matches_reference(mf)
  └─> Outer Layer (MatchFinder or BinaryTreeMF)
        └─> [Optional Inner Layer(s) (MatchFinder)]
              └─> Parser (OptimalParser<PriceModel, ParserMatchStats> or NullParser<Stats>)
                    where PriceModel is one of:
                      DeflatePriceModel | ZstdPriceModel | DeflateBackendModel | ZstdBackendModel
```

* [`research/main.cpp`](../research/main.cpp) instantiates 1..3-layer pipelines (`Hc1..Hc3`, `Bt1..Bt3`), where [`BinaryTreeMF`](../research/engine/opt-mf.hpp) may appear only as the outermost layer.
* **Initialization order**: `mf.init_parser(buf, filesize, parser_cfg)` initializes the bottom `Parser`, followed by `init_layers` calling `init(cfg)` on each match-finder layer.
* **Per-position execution** in [`find_matches_reference`](../research/engine/opt-mf.hpp):
  1. `mf.on_begin()` propagates down to `Parser::on_begin()`.
  2. For each `curpos` in `[0 .. buf_size())`, `mf.on_position(curpos)` invokes `NextLayer::on_position(curpos)` **before** searching its own layer. As a result, `Parser::on_position(curpos)` initializes the DP state for `curpos` first, and matches arrive in increasing length order (inner/shorter layers first, outer/longer layer last).
  3. Only the outermost layer's returned `skip_len` controls the driver loop. When `skip_len != 0`, `mf.insert_span(curpos + 1, stop)` propagates through every layer (`skip_insert_` decides independently per layer whether skipped positions are indexed without searching), and `curpos` advances over `[curpos + 1 .. curpos + skip_len)`.
  4. `mf.on_end()` propagates down to flush and score the remaining DP block(s).

## **2. Match Finders ([`research/engine/opt-mf.hpp`](../research/engine/opt-mf.hpp))**

Both match finders hash the first `min_match_len_` bytes via `load_u64(cur_ptr) & hash_mask_` and Fibonacci multiplication `(x * hash_const_) >> hash_shift_`, inspect at most `max_w_` (`W`) steps, and stop early on `INVALID_POS` or `curpos - match_pos >= dictsize_`. Only strictly improving lengths (`match_len > best_match_len`) are emitted to `Stats::on_match()` and `NextLayer::on_match()` (which forwards to `ParserMatchStats::on_match()` and `OptimalParser::on_match()`).

* **`MatchFinder<NextLayer, Stats>` (2-Stage Hash Chain)**:
  * Indexes positions in `head_` and links prior positions in `prev_` (indexed by `pos & prev_mask_` when `W > 1`).
  * **Stage 1 (Tag Filter)**: loads a 64-bit tag at `tag_offset_ = min_match_len_ - 1` (`count_tag_match_bytes_le()`) and rejects candidates unless `tag_len > best_tag_len || tag_len == tag_size_`.
  * **Stage 2 (Verification & Pareto Filter)**: computes exact match length up to `max_match_len_` via Little-Endian XOR (`count_match_len_le()`), emits Pareto improvements, and breaks immediately when `match_len >= skip_match_len_`.
* **`BinaryTreeMF<NextLayer, Stats>` (Split-Root Cartesian Tree)**:
  * Each `head_[h]` points to the root of a Cartesian tree (BST by string content, max-heap by position); `tree_` stores two child indices `[smaller, larger]` per dictionary slot (`bt_mask_`).
  * Searching `curpos` simultaneously inserts `curpos` as the new root by splitting the existing tree along the comparison path (`cand_ptr[match_len] < cur_ptr[match_len]`).
  * Because positions strictly decrease along downward paths, distances strictly increase and improving `match_len > best_match_len` matches are emitted naturally in strict Pareto order (no Stage-1 tag filter; `tag_size = 0`).
  * When `match_len == max_match_len_` or `skip_len != 0`, `match_pos` is spliced out by adopting both of its subtrees. When `skip_match_len < max_match_len`, this intentionally relaxes BST ordering past byte `skip_match_len` for speed while preserving the max-heap invariant and match validity.

## **3. Optimal Parser & Adaptive Price Model ([`research/engine/opt-parser.hpp`](../research/engine/opt-parser.hpp), [`research/engine/encoder.hpp`](../research/engine/encoder.hpp))**

* **`NullParser<Stats>`**: minimal no-op parser for match-finder-only benchmarking and unit tests.
* **`OptimalParser<PriceModel, Stats>`**:
  * **Block-local Forward DP**: maintains `dp_` of size `block_size + overrun` (`DPNode{cost, len, dist}`). Skipped positions between `on_position()` calls are filled with literals via `push_literal()`.
  * **Optional Zstd `litlen` tracking (`has_ll_price`)**: when `PriceModel` provides `ll_price(uint32_t)`, `OptimalParser` enables telescoping literal-run pricing at compile time via `if constexpr` (zero impact on DEFLATE models). `dp_[idx].cost` maintains the invariant of including `ll_price(litlen(idx))`, `dp_[0].cost = ll_price(0)`, `push_literal()` tracks a scalar `cur_litlen_` and adds `ll_price(cur_litlen_ + 1) - ll_price(cur_litlen_)`, `on_match()` adds `ll_price(0)` to `base_cost`, and `end_block()` asserts `model_.total_price() - price_before == dp_[block_size_cur_].cost - ll_price(trailing_lits)`.
  * **Pareto relaxation & `prev_match_len_` shortcut**: `on_match()` relaxes `dp_base[len]` for `len` in `[prev_match_len_ + 1 .. match_len]` and updates `prev_match_len_ = match_len`, assuming farther Pareto matches cannot improve lengths already covered by a nearer one.
  * **In-place path reconstruction**: at block end (`end_block()`), `walk_optimal_path()` reverses incoming edges in `dp_` into outgoing edges in-place (zero extra allocations), walks forward to feed chosen literals and matches to `model_`, and calls `model_.end_block(is_final)`.
* **`DeflatePriceModel`** ([`research/engine/encoder.hpp`](../research/engine/encoder.hpp)):
  * Tornado-style adaptive cost model (`BIT_SCALE = 256` price units per bit) over 256 literal symbols, `UPDATE_PRICES_SYM` (`256`), extended Deflate length slots (`LEN_SLOT_BASE = 257`), and up to `MAX_DIST_SLOTS = 64` distance slots.
  * `rebuild_prices()` computes symbol prices from Laplace-floored frequencies (`max(freq, 1u)`), adds extra bits per length/distance slot, accounts for `update_sym_price_`, and decays all integer frequencies by `freq_divisor` (`>= 1.0`).
* **`DeflateBackendModel`** ([`research/engine/deflate_backend_model.hpp`](../research/engine/deflate_backend_model.hpp), [`research/engine/deflate_block_encoder.hpp`](../research/engine/deflate_block_encoder.hpp)):
  * Real RFC 1951 DEFLATE bitstream sink and price model (`BIT_SCALE = 256`, `UNUSED_SYM_BITS = 15`, `len 3..258`, `dist <= 32768`). Block 0 uses RFC 1951 Static Huffman bit lengths; subsequent blocks rebuild symbol prices from the exact canonical Huffman code lengths produced by `DeflateBlockEncoder` (`lib/3rd-party/libdeflate/`).
* **`ZstdPriceModel` & `ZstdBackendModel`** ([`research/engine/encoder.hpp`](../research/engine/encoder.hpp), [`research/engine/zstd_block_encoder.hpp`](../research/engine/zstd_block_encoder.hpp), [`research/engine/zstd_backend_model.hpp`](../research/engine/zstd_backend_model.hpp)):
  * Adaptive 4-alphabet RFC 8878 Zstd cost model (`BIT_SCALE = 256`): Literals (`256`, Huffman cap 11 bits + 8-bit raw-literals fallback), Literal Lengths (`36`, Table 6), Match Lengths (`53`, Table 7), and Offsets (`2..31`, `offBase = dist + 3`, no repcodes). Seeded for Block 0 from RFC 8878 predefined default FSE weights and decayed by `freq_divisor` between blocks.
  * `ZstdBackendModel` wraps `ZstdPriceModel` for identical DP decisions and encodes each block incrementally inside `end_block()` via `ZstdBlockEncoder` and the extracted `lib/3rd-party/libzstd/` entropy core (`bzs_encode_block()`, ~632 KiB fixed state, persistent inter-block Huffman/FSE repeat tables, zero full-file sequence buffer, zero input window buffer, no repcodes).

## **4. Telemetry & Verification Hooks ([`research/stats.hpp`](../research/stats.hpp))**

* `Stats` (`MatchFinderStats`) and parser-level stats (`ParserMatchStats`, or the no-op `GlobalStats` stub) are template parameters so statistics collection compiles away when stubbed. [`research/main.cpp`](../research/main.cpp) wires `MatchFinderStats` into every match-finder layer and `ParserMatchStats` into `OptimalParser`.
* `MatchFinderStats` records slot outcomes (`in_dict`, `empty`, `out_of_dict`), Stage-1 tag match histograms, candidate false positives and Pareto drops, per-way (`0 .. W-1`) breakdown, match-length histograms, and a streaming FNV-1a hash (`matches_hash`) over all `(curpos, match_pos, match_len)` emissions for regression checking and future cross-verification against optimized kernels.
* `ParserMatchStats` aggregates parser-input match-length overflow (`> 8, 16, 24, 32, 48, 64`) and match-count distributions (`0..8, >8`) across individual positions and consecutive `16/32/64`-position groups.

---

# **Part II: Design Conventions & Intentional Quirks**

## **1. Deterministic `overrun` Lookahead at End of File**

### **Mechanism**

* In `read_file()` ([`research/main.cpp`](../research/main.cpp)), the buffer is allocated with `filesize + max_overrun` bytes (where `overrun = max_match_len + WORD_BYTES`), and the trailing `overrun` bytes past `filesize` are filled with deterministic pseudo-random data. Unit tests similarly allocate trailing `overrun` bytes.
* The outer loop in `find_matches_reference()` iterates over all positions `0 <= curpos < filesize` without clamping the maximum match length to `filesize - curpos`.
* Both 64-bit tag comparisons (`load_u64(cur_ptr + tag_offset_)`) and full match length comparisons (`count_match_len_le()`) read up to `max_match_len + WORD_BYTES` bytes ahead into the padded `overrun` region.

### **Implications for Statistics and Parsing**

* **Optimal Parser (`OptimalParser`)**: Any match transitions that extend past `filesize` (the end of the final block `block_size_cur_`) land in the `overrun_` tail of `dp_`. Because `walk_optimal_path()` starts its backward traversal strictly at `cur = block_size_cur_`, transitions past the end of the file are never selected and do not corrupt the encoded token stream or block cost.
* **Match Finder Statistics (`MatchFinderStats`)**: Pseudo-random padding minimizes the probability of spurious matches past the end of the file and avoids distorting the statistics.

## **2. Interaction of Unclamped Matches (`overrun`) and Skipping (`-s`) Across Block Boundaries**

### **Mechanism**

* In `OptimalParser::on_match()`, matches are not clamped to the remaining bytes in the current block (`block_end_ - curpos`). Instead, the forward DP loop relaxes `dp_base[len]` for `len` in `[prev_match_len_ + 1 .. match_len]`, writing any lengths beyond `block_end_ - curpos` into the `overrun_` area of `dp_`.
* When a match at `curpos` reaches `skip_match_len_` (`-s`), `find_matches_reference()` skips searching positions in `[curpos + 1 .. curpos + match_len)`.

### **Implications When a Skipped Match Crosses `block_end_`**

* If `curpos < block_end_` and `curpos + match_len > block_end_`:
  1. For the current block, `dp_[block_size_cur_]` is only updated if `block_size_cur_ - cur_idx_ > prev_match_len_` (and only with the truncated length `block_size_cur_ - cur_idx_`). All longer transitions (`len > block_size_cur_ - cur_idx_`) are written into the `overrun_` tail of `dp_` and ignored by `walk_optimal_path()`.
  2. When the match finder resumes at `curpos + match_len` (in the next block or a later block), `OptimalParser::on_position()` calls `end_block()` and `start_block(block_end_)`, which resets the new block's `dp_` array to `INF`.
  3. The gap-filling loop `while (next_idx_ < idx) push_literal(next_idx_++);` then fills the skipped prefix of the new block `[block_end_ .. curpos + match_len)` exclusively with literals.
* This is a known consequence of combining block-local DP, unclamped `overrun` relaxation, and match-finder skipping without splitting or re-emitting cross-block matches.

## **3. Fixed-Length Match Layers (`min_match_len == max_match_len`) and `-s`**

### **Mechanism**

* When a `MatchFinder` layer is configured for a single fixed length (`min_match_len == max_match_len`, such as `3..3` or `4..4`), the very first valid match found in the hash chain already achieves the maximum possible length `best_match_len == max_match_len_`.
* Under the default skip configuration (`skip_match_len = 0`, which resolves to `max_match_len`), the loop terminates immediately after the first match via:

```cpp
if (match_len >= skip_match_len_) {
    skip_len = match_len;
    break;
}
```

* When a fixed-length layer is nested inside a longer layer, its returned `skip_len` is ignored by the outer layer, so setting `skip_match_len = max_match_len` on junior layers acts purely as an early break after the first match without skipping positions in the outer driver.
* Conversely, if a fixed-length layer is explicitly run with `-s-` (`skip_match_len = UINT32_MAX`), it does not break early and continues inspecting the remaining chain steps in `head_`/`prev_` even though no subsequent candidate can satisfy `match_len > best_match_len`.

## **4. `max_w_ == 0` Traversal in Nested `MatchFinder` Chains**

### **Convention**

* `MatchFinder<NextLayer, Stats>` and `BinaryTreeMF<NextLayer, Stats>` inherit publicly from `NextLayer` with the parser sitting at the bottom of the hierarchy stack.
* In `on_position()` and `insert_span()`, the delegation calls `NextLayer::on_position(curpos)` and `NextLayer::insert_span(from, to)` are invoked **before** checking `if (max_w_ == 0) return ...;`.
* Consequently, any layer in the stack can be disabled (`max_chain_len == 0`) without blocking position notifications or span insertions from reaching inner layers or the bottom-layer parser.

## **5. Inclusion of Table Allocation in `Time:` Benchmark**

### **Convention**

* In [`research/main.cpp`](../research/main.cpp), the benchmark timer `t0` starts immediately before initializing the match-finder layers (`init_layers`) and calling `lz::engine::find_matches_reference(mf)`.
* `init()` allocates and initializes `head_` (`1ULL << hash_bits` entries) and, for `W > 1`, `prev_` or `tree_` with `INVALID_POS`.
* Consequently, the reported `Time:` and throughput (`MB/s`) include the allocation and initialization cost of the hash/tree tables alongside the search and optimal parsing time. This is intentional and kept as-is.
