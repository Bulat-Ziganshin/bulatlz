; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-parser-zstd.asm - AVX2 Optimal Parser (Zstd, 2-state DP)
;
; Target: x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT, tuned for AMD Zen 3),
;         Win64 & SysV via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_parser_zstd_k2_avx2     (K = 2 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k3_avx2     (K = 3 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k4_avx2     (K = 4 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k5_avx2     (K = 5 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_s3_k2_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 2)
;   bulatlz_asm_opt_parser_zstd_s3_k3_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 3)
;   bulatlz_asm_opt_parser_zstd_s3_k4_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 4)
;   bulatlz_asm_opt_parser_zstd_s3_k5_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 5)
;
; Algorithm (2-state DP: dp_M in YMM + dp_L/litlen in GPRs, Variant 3 inline K):
;   - Consumes Pass 2 SoA match planes directly via a single OUT_STRIDE-strided
;     base pointer (cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE) with zero
;     intermediate Fill buffer and zero repacking.
;   - Processes K matches inline per position: branches to cold .long_match_* on
;     len > 34 (greedy longest-match jump recorded in long_matches[]), masks out
;     matches from subsequent positions branchlessly (len -> 0 -> inv_m[0]),
;     and advances match_idx to the first match of the next position.
;   - Rare >K matches on a single position branch to cold .slow_* loop.
;   - Exact branchless RFC 8878 offset code (no repcodes) via 3 instructions:
;     `sub dist + add 3 + lzcnt64` indexing reversed `of_prices_lz[64]`.
;   - Uses vpor + vpminuw with the 1376-byte inv_m[-8..34] mask table embedded in
;     OptParserZstdPrices covering all 32 direct Zstd match lengths 3..34 (ML_Code 0..31).
;   - 32-position Modulo-2 interleaved dp_M window in m0..m3 covers [pos+2..pos+33]
;     packing `(cost << 5) | (len - 3)`, with a 2-position delay slot in [rsp+32/36]
;     breaking the YMM recurrence to `pos -> pos + 3`.
;   - Scalar 2-state literal track (dp_L in r5, litlen in r6 clamped to 128) handles
;     arbitrary negative diff_ll[litlen] natively and exact free trailing literals.
;   - Writes 1-byte best_flags[pos] = (dp_M & 31) | (match_from_lit << 5) | (from_M << 7)
;     and 2-byte first_match[pos] = (uint16_t)match_idx at step entry for O(1) AVX2 traceback.
;   - 2x-unrolled hot loop (zero vmovdqa swaps) with exact min_true renormalization
;     every OPT_PARSER_RENORM_CHUNK (4096) positions preserving dp_L >= ll_prices[litlen].
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32

ALIGN 32
w_even:      times 8 dw 32, 0
w_odd:       times 8 dw 0, 32
inf_mask:    times 8 dd 0x1FFFFFFF
inf_tail:    times 8 dd 0xFFFFFFFF
dp_m0_reset: dd OPT_ZSTD_INF_STATE, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF
             dd 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF
ml_code_small_lut:
    db  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15
    db 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    db 32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37
    db 38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39
    db 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40
    db 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41
    db 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42
    db 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42

SECTION .text

INIT_YMM avx2

; =============================================================================
; Shared register allocation (13 GPRs: r0..r12 when USE_S3=0; 15 GPRs: r0..r14
; when USE_S3=1; 16 YMMs: m0..m15)
;
; GPRs:
;   r0  = pos_p1 (cur_pos + 1, uint64_t zero-extended)
;   r1  = match_idx (current index into SoA matches planes, uint64_t)
;   r2  = next_idx (match slots) / scratch 3 (short slot, DP)
;   r3  = scratch 1 (out_cur -> dist -> lz; dp_M_cost -> cand_new in DP)
;   r4  = scratch 2 (out_len -> clamped/masked len -> len * 32; best_flags in DP)
;   r5  = dp_L (uint32_t, rel_cost << 5, includes ll_prices[litlen])
;   r6  = litlen (uint32_t zero-extended, clamped to [0 .. 128])
;   r7  = matches (const uint32_t*: cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE)
;   r8  = prices (const OptParserZstdPrices*, including inv_m at +2336, row 0 at +2592)
;   r9  = 0 (constant for cmovae/cmova/cmovz)
;   r10 = first_match - (pos_start + 1)*2 (so [r10 + r0*2] writes first_match[cur_pos - pos_start])
;   r11 = src - 1 (so [r11 + r0] reads src[cur_pos])
;   r12 = best_flags - (pos_start + 1) (so [r12 + r0] writes best_flags[cur_pos - pos_start])
;   r13 = ht3 (bulatlz_ht3_entry*, 8B/slot {pos_p1, data4}, USE_S3=1 only)
;   r14 = short_dist - (pos_start + 1)*4 (uint32_t*, USE_S3=1 only)
;
; YMMs:
;   m0..m3  = dp_e0, dp_o0, dp_e1, dp_o1 covering dp_M[pos+2 .. pos+33]
;   m4..m7  = v_ml_e0, v_ml_o0, v_ml_e1, v_ml_o1
;   m8      = w_even ([32, 0, ...])
;   m9      = w_odd  ([0, 32, ...])
;   m10     = inf_mask (0x1FFFFFFF)
;   m11     = inf_tail (0xFFFFFFFF)
;   m12     = d16_0 (lengths 3..10 | 19..26) / scratch in DP
;   m13     = d16_1 (lengths 11..18 | 27..34) / scratch in DP
;   m14,m15 = scratch
;
; Local stack slots (`-48` for USE_S3=0; `-64` for USE_S3=1):
;   [rsp +  0] = ctx (OptParserZstdCtx*)
;   [rsp +  8] = total_end_p1 (pos_end + 1, uint64_t)
;   [rsp + 16] = chunk_end_p1 (min(cur + 4096, pos_end) + 1, uint64_t)
;   [rsp + 24] = chunk_even_p1 (inner 2x loop limit, uint64_t)
;   [rsp + 32] = dp_M_even (uint32_t delay slot for even steps)
;   [rsp + 36] = dp_M_odd  (uint32_t delay slot for odd steps)
;   [rsp + 40] = short_max_dist (uint32_t <= 0x1FFFFFFF, USE_S3=1 only)
;   [rsp + 44] = ht3_shift (uint32_t, 32 - ht3_bits in [8..31], USE_S3=1 only)
;   [rsp + 48] = h_even (precomputed ht3 bucket index for even step, USE_S3=1 only)
;   [rsp + 52] = h_odd  (precomputed ht3 bucket index for odd step,  USE_S3=1 only)
; =============================================================================

; Inline 1-slot 3-byte hash-table lookup (8B slot {pos_p1, data4}, 3..4B LCP, +2 prefetch)
; updating d16_0 (m12) and storing packed short_dist[cur_pos - pos_start].
;   %1 = stack offset of current precomputed hash slot (48 for even/.tail, 52 for odd)
;   %2 = DO_PREFETCH (1 in .loop to compute & prefetch h(cur_pos + 2) back to [rsp + %1], 0 in .tail)
; Runs right after Pass 2 match slots + `mov r1, r2` so match_idx advances early.
; Expects r11 = src - 1, r13 = ht3, r14 = short_dist - (pos_start + 1)*4,
; r0 = cur_pos + 1 (zero-extended), r8 = prices, r9 = 0.
; Stores packed `(short_len << 29) | dist` (0 on miss/out-of-dict) in short_dist[].
; Clobbers r2, r3, r4, m14; updates m12 via vpminuw.
%macro OPT_ZSTD_SHORT_SLOT 2
    mov     r3d, dword [rsp + (%1)]                 ; precomputed h(cur_pos) in [0 .. ht3_entries - 1]
    mov     r2d, dword [r13 + r3*8 + 4]             ; old_data4 = ht3[h].data4
    mov     r4d, dword [r11 + r0]                   ; cur4 = src[cur_pos .. cur_pos + 3]
    mov     dword [r13 + r3*8 + 4], r4d             ; ht3[h].data4 = cur4
    xor     r2d, r4d                                ; 4-byte diff
    mov     r4d, dword [r13 + r3*8]                 ; old_pos_p1 = ht3[h].pos_p1 (0 if empty)
    mov     dword [r13 + r3*8], r0d                 ; ht3[h].pos_p1 = cur_pos + 1

    tzcnt   r2d, r2d                                ; 0..32 (same src/dst avoids false dep)
    mov     r3d, r0d
    sub     r3d, r4d                                ; dist = r0d - old_pos_p1 (valid iff old_pos_p1 != 0)
    test    r4d, r4d
    cmovz   r3d, r9d                                ; empty -> dist = 0
    cmp     r3d, dword [rsp + 40]                   ; A <=> dist > short_max_dist
    cmova   r3d, r9d                                ; out-of-dict -> dist = 0

    lea     r4,  [r3 + 3]                           ; off_base = (uint64_t)dist + 3 (3 if invalid -> lz=62)
    lzcnt   r4,  r4                                 ; lz in [31..62]
    vpbroadcastw m14, word [r8 + r4*2]              ; of_prices_lz[lz]
    and     r2d, -8                                 ; short_len * 8 in {0, 8, 16, 24, 32}
    test    r3d, r3d
    cmovz   r2d, r9d                                ; invalid -> 0 (inv_m[0] = all 0xFFFF)
    vpor    m14, m14, [r8 + r2*4 + OptParserZstdPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF] ; len 3..short_len
    vpminuw m12, m12, m14                           ; d16_0 = min(pass2 d16_0, short d16_0)

    shl     r2d, OPT_HT3_SHORT_LEN_PACK_SHL         ; (short_len * 8) << 26 == short_len << 29
    or      r3d, r2d                                ; packed (short_len << 29) | dist (0 if invalid)
    mov     dword [r14 + r0*4], r3d                 ; store short_dist[cur_pos - pos_start]

%if (%2) != 0
    imul    r3d, dword [r11 + r0 + OPT_HT3_S3_PREFETCH_DIST], HASH3_K32 ; ZSTD_hash3 (byte 3 drops out mod 2^32)
    mov     r4d, dword [rsp + 44]                   ; ht3_shift = 32 - ht3_bits in [8..31]
    shrx    r3d, r3d, r4d                           ; h(cur_pos + 2)
    prefetcht0 [r13 + r3*8]                         ; prefetch ht3[h(cur_pos + 2)] (~40-46c ahead)
    mov     dword [rsp + (%1)], r3d                 ; save for next iteration of same parity
%endif
%endmacro

; Single inline match slot %1 (0 .. K-1), parity %2 (0 for even/tail, 1 for odd):
;   - Reads cur/pos/len from [r7 + r1*4 + {0, OUT_STRIDE, 2*OUT_STRIDE} + %1*4].
;   - Forces len = 0 when cur >= pos_p1 (future/sentinel); jumps to .long_match_%2 when len > 34.
;   - Advances r2 via `adc r2, 0` when cur == cur_pos.
;   - Computes reversed Zstd offset index `lz = lzcnt64((uint64_t)dist + 3)` in [31..61].
;   - Updates d16_0 (m12) and d16_1 (m13) via vpor (slot 0) or vpor + vpminuw (slots >= 1).
%macro OPT_ZSTD_MATCH_SLOT 2
    mov     r3d, dword [r7 + r1*4 + (%1)*4]                       ; out_cur[idx + i]
    mov     r4d, dword [r7 + r1*4 + 2*OUT_STRIDE + (%1)*4]        ; out_len[idx + i]
    cmp     r3d, r0d                                              ; CF=1 <=> out_cur == cur_pos
    cmovae  r4d, r9d                                              ; mask future/sentinel match -> len = 0 (keeps CF)
    adc     r2, 0                                                 ; advance next_idx if match belongs to cur_pos
    cmp     r4d, OPT_ZSTD_MAX_LEN
    ja      .long_match_%2                                        ; len > 34 -> greedy long-match jump
    shl     r4d, 5                                                ; len * 32 -> byte offset into inv_m

    sub     r3d, dword [r7 + r1*4 + OUT_STRIDE + (%1)*4]          ; dist = out_cur - out_match (>= 1), zero-extends r3
    add     r3, 3                                                 ; off_base = (uint64_t)dist + 3 (>= 4)
    lzcnt   r3, r3                                                ; lz in [31..61] (same src/dst avoids false dep)

    vpbroadcastw m14, word [r8 + r3*2]                            ; of_prices_lz[lz]
%if (%1) == 0
    vpor    m12, m14, [r8 + r4 + OptParserZstdPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF] ; d16_0 = of_price | inv_m[len]
    vpor    m13, m14, [r8 + r4 + OptParserZstdPrices.inv_m]                             ; d16_1 = of_price | inv_m[len - 8]
%else
    vpor    m15, m14, [r8 + r4 + OptParserZstdPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF]
    vpminuw m12, m12, m15                                         ; d16_0 = min(d16_0, masked)
    vpor    m15, m14, [r8 + r4 + OptParserZstdPrices.inv_m]
    vpminuw m13, m13, m15                                         ; d16_1 = min(d16_1, masked)
%endif
%endmacro

; Full single-position 2-state step (inline K matches + >K check + optional s3 + scalar dp_L + Modulo-2 dp_M):
;   %1 = label suffix (0, 1, t)
;   %2 = K (2, 3, 4, 5)
;   %3, %4, %5, %6 = numeric YMM indices for (dp_e0, dp_o0, dp_e1, dp_o1)
;   %7 = stack offset of current dp_M delay slot (32 for even, 36 for odd)
;   %8 = USE_S3 (0 or 1)
;   %9 = stack offset of precomputed ht3 hash slot (48 for even/.tail, 52 for odd)
;   %10 = DO_PREFETCH for s3 (1 in .loop, 0 in .tail)
; On exit: new (dp_e0, dp_o0, dp_e1, dp_o1) live in (m%4, m%3, m%6, m%5) and r0d += 1.
%macro OPT_ZSTD_DP_STEP 10
    mov     word [r10 + r0*2], r1w                  ; first_match[cur_pos - pos_start] = (uint16_t)match_idx
    mov     r2, r1                                  ; next_idx = match_idx
%if (%7) == 32
    %assign _lm_parity 0
%else
    %assign _lm_parity 1
%endif
%assign _slot 0
%rep %2
    OPT_ZSTD_MATCH_SLOT _slot, _lm_parity
    %assign _slot _slot + 1
%endrep
    cmp     dword [r7 + r1*4 + (%2)*4], r0d         ; >K matches at cur_pos?
    jb      .slow_%1
.after_%1:
    mov     r1, r2                                  ; match_idx = next_idx (r2 is now free)
%if (%8) != 0
    OPT_ZSTD_SHORT_SLOT %9, %10
%endif

    ; First half (lengths 3..10 | 19..26): unpack d16_0 -> c_e0 (m15), c_o0 (m12)
    vpmaddwd m15, m12, m8                           ; even words << 5 (INF16 -> -32)
    vpmaddwd m12, m12, m9                           ; odd words  << 5
    vpand    m15, m15, m10                          ; INF16 -> 0x1FFFFFE0
    vpand    m12, m12, m10
    vpaddd   m15, m15, m4                           ; c_e0 = ((of + ml) << 5) | (len - 3)
    vpaddd   m12, m12, m5                           ; c_o0

    ; 1. Load dp_M_raw[pos] from 2-pos delay slot, save dp_M_raw[pos + 2] from xm%3
    mov     r4d, dword [rsp + (%7)]                 ; dp_M_raw[pos]
    vmovd   dword [rsp + (%7)], xm%3                ; save dp_M_raw[pos + 2] for pos + 2
    mov     r3d, r4d
    and     r3d, -32                                ; r3d = dp_M_cost[pos] (low 5 bits cleared)
    and     r4d, 31                                 ; r4d = (best_match_len - 3), bits 0..4 of best_flags

    ; 2. Match base cost at pos: v_base = min(dp_M_cost + ll[0], dp_L), bit 5 = match_from_lit
    mov     r2d, r3d
    add     r2d, dword [r8 + OptParserZstdPrices.ll_prices + 0] ; base_M = dp_M_cost + (ll[0] << 5)
    cmp     r5d, r2d                                ; CF=1 <=> dp_L < base_M (match_from_lit)
    cmovb   r2d, r5d                                ; r2d = v_base = min(base_M, dp_L)
    vmovd   xm14, r2d
    vpbroadcastd m14, xm14                          ; m14 = v_base
    sbb     r2d, r2d                                ; -1 if match_from_lit, else 0 (uses CF from cmp)
    and     r2d, 32                                 ; bit 5 = match_from_lit << 5
    or      r4d, r2d                                ; r4d = (len - 3) | (match_from_lit << 5)

    ; 3. Scalar 2-state literal track update: dp_L[pos + 1], litlen, bit 7 = from_M
    add     r3d, dword [r8 + OptParserZstdPrices.ll_prices + 4] ; cand_new = dp_M_cost + (ll[1] << 5)
    add     r5d, dword [r8 + OptParserZstdPrices.diff_ll + r6*4] ; cand_ext = dp_L + (diff_ll[litlen] << 5)
    lea     r2d, [r6 + 1]                           ; next_ll = litlen + 1 (1..129)
    cmp     r2d, OPT_ZSTD_MAX_LL
    cmova   r2d, r6d                                ; clamp next_ll <= 128
    cmp     r3d, r5d                                ; CF=1 <=> cand_new < cand_ext (from_M)
    cmovb   r5d, r3d                                ; min(cand_new, cand_ext)
    mov     r6d, 1                                  ; tentative litlen = 1 (mov preserves CF)
    cmovae  r6d, r2d                                ; if !from_M -> litlen = next_ll (preserves CF)
    sbb     r2d, r2d                                ; -1 if from_M, else 0
    and     r2d, 128                                ; bit 7 = from_M << 7 (0x80 for vpmovmskb)
    or      r4d, r2d                                ; r4d = full best_flags[pos]
    mov     byte [r12 + r0], r4b                    ; store best_flags[pos]

    ; Add literal byte price to dp_L[pos + 1]
    movzx   r2d, byte [r11 + r0]                    ; src[pos] (r11 = src - 1)
    add     r5d, dword [r8 + OptParserZstdPrices.lit_prices + r2*4] ; dp_L[pos + 1]

    ; 4. Relax first half and shift dp_M window left by 1 position
    vpaddd     m15, m14, m15                        ; cand_e0 (lengths 3,5,7,9 | 19,21,23,25)
    vpminud    m%4, m%4, m15                        ; new_dp_e0 -> dp_o0 reg
    vpalignr   m15, m%5, m%3, 4                     ; sh_o0 = alignr(dp_e1, dp_e0, 4)
    vperm2i128 m%3, m%3, m11, 0x21                  ; t1 = [dp_e0.hi | INF32]
    vpalignr   m%5, m%3, m%5, 4                     ; sh_o1 = alignr(t1, dp_e1, 4) -> dp_e1 reg
    vpaddd     m12, m14, m12                        ; cand_o0 (lengths 4,6,8,10 | 20,22,24,26)
    vpminud    m%3, m15, m12                        ; new_dp_o0 -> dp_e0 reg

    ; 5. Second half (lengths 11..18 | 27..34): unpack d16_1 -> c_e1 (m15), c_o1 (m13)
    vpmaddwd m15, m13, m8                           ; even words << 5
    vpmaddwd m13, m13, m9                           ; odd words  << 5
    vpand    m15, m15, m10
    vpand    m13, m13, m10
    vpaddd   m15, m15, m6                           ; c_e1
    vpaddd   m13, m13, m7                           ; c_o1
    vpaddd   m15, m14, m15                          ; cand_e1
    vpminud  m%6, m%6, m15                          ; new_dp_e1 -> dp_o1 reg
    vpaddd   m13, m14, m13                          ; cand_o1
    vpminud  m%5, m%5, m13                          ; new_dp_o1 -> dp_e1 reg (had sh_o1)

    inc      r0d                                    ; pos_p1 += 1 (zero-extended)
%endmacro

; Cold overflow loop for positions with >K matches (r2 starts at r1 + K).
;   %1 = label suffix (0, 1, t)
;   %2 = parity (0 for even/tail, 1 for odd)
%macro OPT_ZSTD_SLOW_EXTRA 2
ALIGN 16
.slow_%1:
%%slp:
    mov     r3d, dword [r7 + r2*4]                       ; out_cur[r2] (== cur_pos)
    mov     r4d, dword [r7 + r2*4 + 2*OUT_STRIDE]        ; out_len[r2]
    cmp     r4d, OPT_ZSTD_MAX_LEN
    ja      .long_match_%2                               ; len > 34 -> greedy long-match jump
    shl     r4d, 5                                       ; len * 32

    sub     r3d, dword [r7 + r2*4 + OUT_STRIDE]          ; dist = out_cur - out_match (>= 1), zero-extends r3
    add     r3, 3                                        ; off_base = (uint64_t)dist + 3
    lzcnt   r3, r3                                       ; lz in [31..61]

    vpbroadcastw m14, word [r8 + r3*2]
    vpor    m15, m14, [r8 + r4 + OptParserZstdPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF]
    vpminuw m12, m12, m15
    vpor    m15, m14, [r8 + r4 + OptParserZstdPrices.inv_m]
    vpminuw m13, m13, m15

    inc     r2
    cmp     dword [r7 + r2*4], r0d                       ; more matches at cur_pos?
    jb      %%slp
    jmp     .after_%1
%endmacro

; Renormalize all active states (dp_M[pos..pos+33] and dp_L) by aligned
; min_true = min(min(m0..m3), dp_M[pos], dp_M[pos+1], dp_L - ll_prices[litlen]) & ~31
; and accumulate (min_true >> 5) into ctx->cost_base.
; Preserves dp_L >= ll_prices[litlen] so negative diff_ll never underflows,
; preserves all INF32 (0xFFFFFFFF) lanes and all low 5-bit (len - 3) fields.
; Clobbers m14, m15, r2, r3, r4.
%macro OPT_ZSTD_RENORM 0
    vpminud      m14, m0, m1
    vpminud      m15, m2, m3
    vpminud      m14, m14, m15
    vextracti128 xm15, m14, 1
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0x4E
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0xB1
    vpminud      xm14, xm14, xm15                   ; xm14[0] = min(dp_M[pos+2 .. pos+33])

    vmovd        r3d, xm14
    mov          r2d, dword [rsp + 32]              ; dp_M[pos]
    cmp          r2d, r3d
    cmovb        r3d, r2d
    mov          r2d, dword [rsp + 36]              ; dp_M[pos + 1]
    cmp          r2d, r3d
    cmovb        r3d, r2d
    mov          r2d, r5d                           ; dp_L
    sub          r2d, dword [r8 + OptParserZstdPrices.ll_prices + r6*4] ; true_L = dp_L - ll[litlen]
    cmp          r2d, r3d
    cmovb        r3d, r2d                           ; r3d = min_true

    and          r3d, -32                           ; min_aligned = min_true & ~31
    mov          r2d, r3d
    shr          r2d, 5                             ; min_cost (zero-extended)
    mov          r4, [rsp + 0]                      ; ctx
    add          qword [r4 + OptParserZstdCtx.cost_base], r2

    sub          dword [rsp + 32], r3d
    sub          dword [rsp + 36], r3d
    sub          r5d, r3d

    vmovd        xm14, r3d
    vpbroadcastd m14, xm14

    vpcmpeqd     m15, m0, m11
    vpandn       m15, m15, m14
    vpsubd       m0,  m0, m15

    vpcmpeqd     m15, m1, m11
    vpandn       m15, m15, m14
    vpsubd       m1,  m1, m15

    vpcmpeqd     m15, m2, m11
    vpandn       m15, m15, m14
    vpsubd       m2,  m2, m15

    vpcmpeqd     m15, m3, m11
    vpandn       m15, m15, m14
    vpsubd       m3,  m3, m15
%endmacro

; =============================================================================
; Exported kernel generator: OPT_PARSER_ZSTD_FUNC <name>, <K>, <USE_S3>
; =============================================================================
%macro OPT_PARSER_ZSTD_FUNC 3
%if (%3) != 0
cglobal %1, 1, 15, 16, -64, ctx
%else
cglobal %1, 1, 13, 16, -48, ctx
%endif
    mov     r1d, dword [r0 + OptParserZstdCtx.pos_start]
    mov     r2d, dword [r0 + OptParserZstdCtx.pos_end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 0], r0                           ; save ctx
    lea     r3, [r2 + 1]                            ; total_end_p1 = pos_end + 1 (64-bit)
    mov     [rsp + 8], r3

    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_cur]
    mov     dword [rsp + 32], r3d                   ; dp_M_even = dp_M[pos]
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_p1]
    mov     dword [rsp + 36], r3d                   ; dp_M_odd  = dp_M[pos + 1]

    mov     r5d, dword [r0 + OptParserZstdCtx.dp_L]
    mov     r6d, dword [r0 + OptParserZstdCtx.litlen]
    mov     r7,  [r0 + OptParserZstdCtx.matches]    ; cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE
    mov     r8,  [r0 + OptParserZstdCtx.prices]     ; prices + inv_m
    xor     r9d, r9d                                ; const 0
    lea     r4,  [r1*2 + 2]                         ; (uint64_t)(pos_start + 1) * 2 (r1 zero-extended)
    mov     r10, [r0 + OptParserZstdCtx.first_match]
    sub     r10, r4                                 ; first_match - (pos_start + 1) * 2
    mov     r11, [r0 + OptParserZstdCtx.src]
    dec     r11                                     ; src - 1 so [r11 + r0] == src[pos]
    mov     r12, [r0 + OptParserZstdCtx.best_flags]
    sub     r12, r1                                 ; best_flags - pos_start (r1 zero-extended)
    dec     r12                                     ; best_flags - (pos_start + 1)
%if (%3) != 0
    add     r4,  r4                                 ; (uint64_t)(pos_start + 1) * 4
    mov     r13, [r0 + OptParserZstdCtx.ht3]
    mov     r14, [r0 + OptParserZstdCtx.short_dist]
    sub     r14, r4                                 ; short_dist - (pos_start + 1) * 4
    mov     r3d, dword [r0 + OptParserZstdCtx.short_max_dist]
    mov     dword [rsp + 40], r3d
    mov     r3d, dword [r0 + OptParserZstdCtx.ht3_shift]
    mov     dword [rsp + 44], r3d
%endif

    ; Load DP state dp_M[pos+2 .. pos+33] and ML/vector constants
    vmovdqu m0, [r0 + OptParserZstdCtx.dp + 0]
    vmovdqu m1, [r0 + OptParserZstdCtx.dp + 32]
    vmovdqu m2, [r0 + OptParserZstdCtx.dp + 64]
    vmovdqu m3, [r0 + OptParserZstdCtx.dp + 96]

    vmovdqu m4, [r8 + OptParserZstdPrices.ml_packed + 0]
    vmovdqu m5, [r8 + OptParserZstdPrices.ml_packed + 32]
    vmovdqu m6, [r8 + OptParserZstdPrices.ml_packed + 64]
    vmovdqu m7, [r8 + OptParserZstdPrices.ml_packed + 96]

    vmovdqa m8,  [rel w_even]
    vmovdqa m9,  [rel w_odd]
    vmovdqa m10, [rel inf_mask]
    vmovdqa m11, [rel inf_tail]

    mov     r3d, dword [r0 + OptParserZstdCtx.match_idx]
    lea     r0d, [r1 + 1]                           ; r0 = pos_start + 1 (zero-extended)
    mov     r1, r3                                  ; r1 = match_idx (zero-extended)
%if (%3) != 0
    ; Prime +2 lookahead ht3 hashes for pos_start (even) and pos_start + 1 (odd).
    ; Both loads read within [src + pos_start .. src + pos_end + 5) even when pos_end == pos_start + 1.
    mov     r4d, dword [rsp + 44]                   ; ht3_shift = 32 - ht3_bits in [8..31]
    imul    r3d, dword [r11 + r0], HASH3_K32        ; src[pos_start .. pos_start + 3]
    shrx    r3d, r3d, r4d                           ; h(pos_start)
    prefetcht0 [r13 + r3*8]
    mov     dword [rsp + 48], r3d                   ; h_even
    imul    r3d, dword [r11 + r0 + 1], HASH3_K32    ; src[pos_start + 1 .. pos_start + 4]
    shrx    r3d, r3d, r4d                           ; h(pos_start + 1)
    prefetcht0 [r13 + r3*8]
    mov     dword [rsp + 52], r3d                   ; h_odd
%endif

.chunk_loop:
    lea     r3, [r0 + OPT_PARSER_RENORM_CHUNK]
    cmp     r3, [rsp + 8]
    jbe     .chunk_ok
    mov     r3, [rsp + 8]
.chunk_ok:
    mov     [rsp + 16], r3                          ; chunk_end_p1
    sub     r3, r0
    and     r3, -2
    add     r3, r0                                  ; chunk_even_p1
    mov     [rsp + 24], r3
    cmp     r0, r3
    jae     .tail

ALIGN 32
.loop:
    OPT_ZSTD_DP_STEP 0, %2, 0, 1, 2, 3, 32, %3, 48, 1
    OPT_ZSTD_DP_STEP 1, %2, 1, 0, 3, 2, 36, %3, 52, 1
    cmp     r0, [rsp + 24]
    jb      .loop

    cmp     r0, [rsp + 16]                          ; odd remaining position in final chunk?
    jb      .tail
    cmp     r0, [rsp + 8]                           ; reached total_end_p1?
    jae     .done
    OPT_ZSTD_RENORM
    jmp     .chunk_loop

.tail:
    cmp     r0, [rsp + 8]
    jae     .done
    OPT_ZSTD_DP_STEP t, %2, 0, 1, 2, 3, 32, %3, 48, 0
    ; Normalize swapped registers (m1, m0, m3, m2) -> (m0, m1, m2, m3)
    ; and swap [rsp + 32] (dp_M[pos_end + 1]) <-> [rsp + 36] (dp_M[pos_end])
    vmovdqa m14, m0
    vmovdqa m0,  m1
    vmovdqa m1,  m14
    vmovdqa m14, m2
    vmovdqa m2,  m3
    vmovdqa m3,  m14
    mov     r3d, dword [rsp + 32]
    mov     r4d, dword [rsp + 36]
    mov     dword [rsp + 32], r4d
    mov     dword [rsp + 36], r3d

.done:
    OPT_ZSTD_RENORM
    mov     r4, [rsp + 0]                           ; ctx
    vmovdqu [r4 + OptParserZstdCtx.dp + 0],  m0
    vmovdqu [r4 + OptParserZstdCtx.dp + 32], m1
    vmovdqu [r4 + OptParserZstdCtx.dp + 64], m2
    vmovdqu [r4 + OptParserZstdCtx.dp + 96], m3
    mov     r2d, dword [rsp + 32]
    mov     r3d, dword [rsp + 36]
    mov     dword [r4 + OptParserZstdCtx.dp_M_cur],  r2d
    mov     dword [r4 + OptParserZstdCtx.dp_M_p1],   r3d
    mov     dword [r4 + OptParserZstdCtx.dp_L],      r5d
    mov     dword [r4 + OptParserZstdCtx.litlen],    r6d
    mov     dword [r4 + OptParserZstdCtx.match_idx], r1d
    mov     r3d, dword [r4 + OptParserZstdCtx.pos_end]
    mov     dword [r4 + OptParserZstdCtx.pos_cur],   r3d

    ; Return exact block-end cost (free trailing literals):
    ;   cost_base + min(dp_M_cur >> 5, (dp_L - ll_prices[litlen]) >> 5)
    sub     r5d, dword [r8 + OptParserZstdPrices.ll_prices + r6*4]
    shr     r2d, 5
    shr     r5d, 5
    cmp     r5d, r2d
    cmovb   r2d, r5d
    mov     eax, r2d
    add     rax, qword [r4 + OptParserZstdCtx.cost_base]
    RET

.empty:
    mov     r2d, dword [r0 + OptParserZstdCtx.pos_start]
    mov     dword [r0 + OptParserZstdCtx.pos_cur], r2d
    mov     r2d, dword [r0 + OptParserZstdCtx.dp_M_cur]
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_L]
    mov     r4d, dword [r0 + OptParserZstdCtx.litlen]
    mov     r8,  [r0 + OptParserZstdCtx.prices]
    sub     r3d, dword [r8 + OptParserZstdPrices.ll_prices + r4*4]
    shr     r2d, 5
    shr     r3d, 5
    cmp     r3d, r2d
    cmovb   r2d, r3d
    mov     eax, r2d
    add     rax, qword [r0 + OptParserZstdCtx.cost_base]
    RET

    OPT_ZSTD_SLOW_EXTRA 0, 0
    OPT_ZSTD_SLOW_EXTRA 1, 1
    OPT_ZSTD_SLOW_EXTRA t, 0

; Cold greedy long-match handler (len > 34):
;   Entry invariants:
;     r0 = p + 1 (zero-extended), r1 = first match_idx of group p,
;     r5d = dp_L[p], r7 = matches, r8 = prices, r9 = 0,
;     r10..r14 = live base pointers (preserved),
;     [rsp + 32] (parity 0) or [rsp + 36] (parity 1) = dp_M_raw[p].
ALIGN 16
.long_match_0:
    mov     r4d, dword [rsp + 32]                   ; dp_M_raw[p] (even / tail step)
    jmp     .long_match_common

ALIGN 16
.long_match_1:
    mov     r4d, dword [rsp + 36]                   ; dp_M_raw[p] (odd step)

.long_match_common:
    ; 1. Resolve entry at p = r0 - 1, write best_flags[p], fold v_base into ctx->cost_base.
    mov     r3d, r4d
    and     r3d, -32                                ; dp_M_cost[p]
    and     r4d, 31                                 ; (best_match_len_into[p] - 3), bits 0..4
    add     r3d, dword [r8 + OptParserZstdPrices.ll_prices + 0] ; base_M = dp_M_cost + ll[0]
    cmp     r5d, r3d                                ; CF=1 <=> dp_L < base_M (MATCH_FROM_L)
    cmovb   r3d, r5d                                ; r3d = v_base = min(base_M, dp_L)
    sbb     r2d, r2d                                ; -1 if MATCH_FROM_L else 0
    and     r2d, 32                                 ; bit 5 = MATCH_FROM_L
    or      r4d, r2d                                ; best_flags[p] = (len - 3) | (MATCH_FROM_L << 5)
    mov     byte [r12 + r0], r4b                    ; store best_flags[p - pos_start]
    shr     r3d, 5                                  ; v_base >> 5 (zero-extended into r3)
    mov     r2,  [rsp + 0]                          ; ctx
    add     qword [r2 + OptParserZstdCtx.cost_base], r3

    ; 2. Scan all matches at p (out_cur[r1] < r0d), clamping cand_len <= block_end - p.
    ;    Pick longest clamped match; break ties by strictly smaller of_prices_lz[lz].
    mov     r3d, dword [r2 + OptParserZstdCtx.block_end]
    lea     r4d, [r0 - 1]                           ; p = r0d - 1
    sub     r3d, r4d                                ; max_len_rem = block_end - p (>= 35)
    mov     dword [rsp + 32], r3d                   ; [rsp + 32] = max_len_rem
    mov     dword [rsp + 36], 0x10000               ; [rsp + 36] = best_of_price (> max uint16_t)
    xor     r5d, r5d                                ; r5d = best_len
    xor     r6d, r6d                                ; r6d = best_dist

.lm_scan:
    mov     r4d, dword [r7 + r1*4 + 2*OUT_STRIDE]   ; cand_len = out_len[r1]
    cmp     r4d, dword [rsp + 32]                   ; cand_len > max_len_rem?
    cmova   r4d, dword [rsp + 32]                   ; clamp cand_len <= block_end - p
    cmp     r4d, r5d                                ; cand_len < best_len?
    jb      .lm_next
    mov     r3d, dword [r7 + r1*4]                  ; out_cur[r1] (== p)
    sub     r3d, dword [r7 + r1*4 + OUT_STRIDE]     ; cand_dist = p - out_match[r1] (>= 1, zero-ext)
    lea     r2,  [r3 + 3]                           ; off_base = (uint64_t)cand_dist + 3
    lzcnt   r2,  r2                                 ; lz in [31..61]
    movzx   r2d, word [r8 + r2*2]                   ; cand_of_price = of_prices_lz[lz]
    cmp     r4d, r5d                                ; strictly longer?
    ja      .lm_take
    cmp     r2d, dword [rsp + 36]                   ; equal length: strictly cheaper offset?
    jae     .lm_next
.lm_take:
    mov     r5d, r4d                                ; best_len = cand_len
    mov     r6d, r3d                                ; best_dist = cand_dist
    mov     dword [rsp + 36], r2d                   ; best_of_price = cand_of_price
.lm_next:
    inc     r1
    cmp     dword [r7 + r1*4], r0d                  ; more matches at p?
    jb      .lm_scan

    ; 3. Compute RFC 8878 ml_code(best_len) and fold (ml_price + best_of_price) into cost_base.
    lea     r3d, [r5 - 3]                           ; ml_base = best_len - 3 (>= 32)
    cmp     r3d, 128
    jae     .lm_ml_big
    lea     r4,  [rel ml_code_small_lut]
    movzx   r3d, byte [r4 + r3]                     ; ml_code in [32..42]
    jmp     .lm_ml_ready
.lm_ml_big:
    lzcnt   r3d, r3d                                ; clz32(ml_base) in [0..24]
    mov     r4d, 67
    sub     r4d, r3d                                ; code = (31 - clz) + 36 = 67 - clz
    mov     r3d, OPT_ZSTD_NUM_ML_CODES - 1          ; 52
    cmp     r4d, r3d
    cmovb   r3d, r4d                                ; min(code, 52)
.lm_ml_ready:
    movzx   r3d, word [r8 + r3*2 + OptParserZstdPrices.ml_code_prices]
    add     r3d, dword [rsp + 36]                   ; ml_price + best_of_price (zero-ext)
    mov     r2,  [rsp + 0]                          ; ctx
    add     qword [r2 + OptParserZstdCtx.cost_base], r3

    ; 4. Record {end_rel = q - stretch_start, len = best_len, dist = best_dist} in long_matches[].
    lea     r3d, [r0 + r5 - 1]                      ; q = p + best_len (zero-ext in r3)
    mov     r4d, dword [r2 + OptParserZstdCtx.long_match_count] ; cnt (0..117)
    lea     r0d, [r4 + 1]
    mov     dword [r2 + OptParserZstdCtx.long_match_count], r0d
    lea     r4d, [r4 + r4*2]                        ; cnt * 3
    mov     r0,  [r2 + OptParserZstdCtx.long_matches]
    lea     r4,  [r0 + r4*4]                        ; &long_matches[cnt]
    mov     r0d, r3d
    sub     r0d, dword [r2 + OptParserZstdCtx.stretch_start] ; end_rel = q - stretch_start
    mov     dword [r4 + OptZstdLongMatch.end_rel], r0d
    mov     dword [r4 + OptZstdLongMatch.len],     r5d
    mov     dword [r4 + OptZstdLongMatch.dist],    r6d

    ; 5. Advance match_idx (r1) to first entry with out_cur >= q (bounded by UINT32_MAX sentinel).
    cmp     dword [r7 + r1*4], r3d
    jae     .lm_skip_done
.lm_skip_matches:
    inc     r1
    cmp     dword [r7 + r1*4], r3d
    jb      .lm_skip_matches
.lm_skip_done:

    ; 6. Reset DP window at q and branch on q >= pos_end vs q < pos_end.
    lea     r0,  [r3 + 1]                           ; r0 = q + 1 (64-bit, matches total_end_p1)
    vmovdqa m0,  [rel dp_m0_reset]                  ; [OPT_ZSTD_INF_STATE, INF32, ..., INF32]
    vmovdqa m1,  m11                                ; all 0xFFFFFFFF
    vmovdqa m2,  m11
    vmovdqa m3,  m11
    cmp     r0,  [rsp + 8]                          ; q + 1 >= pos_end + 1  <=>  q >= pos_end?
    jae     .long_match_exit

%if (%3) != 0
    ; 7. Warm up ht3 on trailing min(best_len, 64) positions: [max(p, q - 64) .. q),
    ;    then re-prime +2 lookahead hashes for q (even) and q + 1 (odd).
    ;    Safe because q < pos_end <= logical_end - 5 (reads up to src[q + 4]).
    mov     r2d, OPT_ZSTD_HT3_SKIP_WARMUP           ; 64
    cmp     r5d, r2d
    cmova   r5d, r2d                                ; wlen = min(best_len, 64) in [35..64]
    mov     r2d, r0d                                ; q + 1
    sub     r2d, r5d                                ; w_p1 = max(p, q - 64) + 1 (zero-ext, < r0)
    mov     r6d, dword [rsp + 44]                   ; ht3_shift = 32 - ht3_bits in [8..31]
.lm_ht3_warmup:
    mov     r4d, dword [r11 + r2]                   ; cur4 = src[w .. w + 3] (r11 = src - 1)
    imul    r5d, r4d, HASH3_K32                     ; ZSTD_hash3(src[w .. w + 2])
    shrx    r5d, r5d, r6d                           ; h = hash >> ht3_shift
    mov     dword [r13 + r5*8],     r2d             ; ht3[h].pos_p1 = w + 1
    mov     dword [r13 + r5*8 + 4], r4d             ; ht3[h].data4  = cur4
    inc     r2d
    cmp     r2d, r0d                                ; w_p1 < q + 1?
    jb      .lm_ht3_warmup

    imul    r4d, dword [r11 + r0],     HASH3_K32    ; src[q .. q + 3]
    shrx    r4d, r4d, r6d
    prefetcht0 [r13 + r4*8]
    mov     dword [rsp + 48], r4d                   ; h_even = h(q)
    imul    r4d, dword [r11 + r0 + 1], HASH3_K32    ; src[q + 1 .. q + 4]
    shrx    r4d, r4d, r6d
    prefetcht0 [r13 + r4*8]
    mov     dword [rsp + 52], r4d                   ; h_odd = h(q + 1)
%endif

    mov     dword [rsp + 32], 0                     ; dp_M_even = dp_M[q] = 0
    mov     dword [rsp + 36], OPT_ZSTD_INF_STATE    ; dp_M_odd  = dp_M[q + 1] = INF
    mov     r5d, OPT_ZSTD_INF_STATE                 ; dp_L = INF
    xor     r6d, r6d                                ; litlen = 0
    jmp     .chunk_loop

ALIGN 16
.long_match_exit:
    mov     r4, [rsp + 0]                           ; ctx
    vmovdqu [r4 + OptParserZstdCtx.dp + 0],  m0
    vmovdqu [r4 + OptParserZstdCtx.dp + 32], m1
    vmovdqu [r4 + OptParserZstdCtx.dp + 64], m2
    vmovdqu [r4 + OptParserZstdCtx.dp + 96], m3
    mov     dword [r4 + OptParserZstdCtx.dp_M_cur],  0
    mov     dword [r4 + OptParserZstdCtx.dp_M_p1],   OPT_ZSTD_INF_STATE
    mov     dword [r4 + OptParserZstdCtx.dp_L],      OPT_ZSTD_INF_STATE
    mov     dword [r4 + OptParserZstdCtx.litlen],    0
    mov     dword [r4 + OptParserZstdCtx.match_idx], r1d
    mov     dword [r4 + OptParserZstdCtx.pos_cur],   r3d ; q (>= pos_end)
    mov     rax, qword [r4 + OptParserZstdCtx.cost_base] ; dp_M_cur == 0 <= dp_L - ll[0]
    RET
%endmacro

OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k2,    2, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k3,    3, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k4,    4, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k5,    5, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k2, 2, 1
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k3, 3, 1
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k4, 4, 1
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k5, 5, 1
