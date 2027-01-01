; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-parser-deflate.asm - AVX2 Optimal Parser (DEFLATE)
;
; Target: x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT, tuned for AMD Zen 3),
;         Win64 & SysV via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_parser_deflate_k2_avx2     (K = 2 inline matches per position)
;   bulatlz_asm_opt_parser_deflate_k3_avx2     (K = 3 inline matches per position)
;   bulatlz_asm_opt_parser_deflate_k4_avx2     (K = 4 inline matches per position)
;   bulatlz_asm_opt_parser_deflate_k5_avx2     (K = 5 inline matches per position)
;   bulatlz_asm_opt_parser_deflate_s3_k2_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 2)
;   bulatlz_asm_opt_parser_deflate_s3_k3_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 3)
;   bulatlz_asm_opt_parser_deflate_s3_k4_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 4)
;   bulatlz_asm_opt_parser_deflate_s3_k5_avx2  (inline 3..4B 8B-ht3 +2 prefetch + K = 5)
;
; Algorithm (Variant 3: per-position inline K-match masking + Modulo-2 DP):
;   - Consumes Pass 2 SoA match planes directly via a single OUT_STRIDE-strided
;     base pointer (cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE) with zero
;     intermediate Fill buffer and zero repacking.
;   - Processes K matches inline per position: clamps len > 32 to 32, masks out
;     matches from subsequent positions branchlessly (len -> 0 -> inv_m[0]),
;     and advances match_idx to the first match of the next position.
;   - Rare >K matches on a single position branch to cold .slow_* loop.
;   - Exact branchless RFC 1951 / extended Deflate dist_slot (0..63) via
;     `or 2 + lzcnt + neg + add 30 + shrx + lea`.
;   - Uses vpor + vpminuw with the 1312-byte inv_m[-8..32] mask table embedded in
;     OptParserPrices so matches stay in Pass 2 ascending-length order and
;     non-monotonic Huffman price tables always pick the exact minimum.
;   - 32-position Modulo-2 interleaved DP window in m0..m3 storing packed
;     `(cost << 5) | (len - 1)` via vpmaddwd([32,0]/[0,32]) + vpand(0x1FFFFFFF).
;   - 2x-unrolled hot loop (zero vmovdqa register swaps) with automatic min_dp
;     renormalization every OPT_PARSER_RENORM_CHUNK (4096) positions.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32

ALIGN 32
w_even:     times 8 dw 32, 0
w_odd:      times 8 dw 0, 32
inf_mask:   times 8 dd 0x1FFFFFFF
inf_tail:   times 8 dd 0xFFFFFFFF
c_not31:    times 4 dd 0xFFFFFFE0

SECTION .text

INIT_YMM avx2

; =============================================================================
; Shared register allocation (12 GPRs: r0..r11 when USE_S3=0; 15 GPRs: r0..r14
; when USE_S3=1; 16 YMMs: m0..m15)
;
; GPRs:
;   r0  = pos_p1 (cur_pos + 1, uint64_t zero-extended)
;   r1  = match_idx (current index into SoA matches planes, uint64_t)
;   r2  = next_idx (match slots) / scratch (short slot)
;   r3  = scratch 1 (out_cur -> dist -> d -> dist_slot; src[pos] in DP)
;   r4  = scratch 2 (out_len -> clamped/masked len -> len * 32; d -> dist_slot in short slot)
;   r5  = scratch 3 (d | 2 -> lzcnt -> ebits = 30 - lz)
;   r6  = src - 1 (so [r6 + r0] reads src[cur_pos])
;   r7  = matches (const uint32_t*: cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE)
;   r8  = prices (const OptParserPrices*, including inv_m at +1280, row 0 at +1536)
;   r9  = 0 (constant for cmovae/cmova/cmovz)
;   r10 = 32 (OPT_PARSER_MAX_LEN constant for cmova)
;   r11 = best_len - (pos_start + 1) (so [r11 + r0] writes best_len[cur_pos - pos_start])
;   r12 = ht3 (bulatlz_ht3_entry*, 8B/slot {pos_p1, data4}, USE_S3=1 only)
;   r13 = short_dist - (pos_start + 1)*4 (uint32_t*, USE_S3=1 only)
;   r14 = ht3_shift (uint32_t zero-extended, 32 - ht3_bits in [8..31], USE_S3=1 only)
;
; YMMs:
;   m0..m3  = dp_e0, dp_o0, dp_e1, dp_o1 (swapped on odd steps in 2x unroll)
;   m4..m7  = v_len_e0, v_len_o0, v_len_e1, v_len_o1
;   m8      = w_even ([32, 0, ...])
;   m9      = w_odd  ([0, 32, ...])
;   m10     = inf_mask (0x1FFFFFFF)
;   m11     = inf_tail (0xFFFFFFFF)
;   m12     = d16_0 (lengths 1..8 | 17..24) / scratch in DP
;   m13     = d16_1 (lengths 9..16 | 25..32) / scratch in DP
;   m14,m15 = scratch
;
; Local stack slots (`-32` for USE_S3=0; `-48` for USE_S3=1):
;   [rsp +  0] = ctx (OptParserCtx*)
;   [rsp +  8] = total_end_p1 (pos_end + 1, uint64_t)
;   [rsp + 16] = chunk_end_p1 (min(cur + 4096, pos_end) + 1, uint64_t)
;   [rsp + 24] = chunk_even_p1 (inner 2x loop limit)
;   [rsp + 32] = short_max_dist (uint32_t <= 0x1FFFFFFF, USE_S3=1 only)
;   [rsp + 40] = h_even (precomputed ht3 bucket index for even step, USE_S3=1 only)
;   [rsp + 44] = h_odd  (precomputed ht3 bucket index for odd step,  USE_S3=1 only)
; =============================================================================

; Inline 1-slot 3-byte hash-table lookup (8B slot {pos_p1, data4}, 3..4B LCP, +2 prefetch)
; updating d16_0 (m12) and storing packed short_dist[cur_pos - pos_start].
;   %1 = stack offset of current precomputed hash slot (40 for even/.tail, 44 for odd)
;   %2 = DO_PREFETCH (1 in .loop to compute & prefetch h(cur_pos + 2) back to [rsp + %1], 0 in .tail)
; Runs right after Pass 2 match slots + `mov r1, r2` so match_idx advances early.
; Expects r6 = src - 1, r12 = ht3, r13 = short_dist - (pos_start + 1)*4, r14d = ht3_shift,
; r0 = cur_pos + 1 (zero-extended), r8 = prices, r9 = 0.
; Stores packed `(short_len << 29) | dist` (0 on miss/out-of-dict) in short_dist[].
; Clobbers r2, r3, r4, r5, m14; updates m12 via vpminuw.
%macro OPT_DEFLATE_SHORT_SLOT 2
    mov     r3d, dword [rsp + (%1)]                 ; precomputed h(cur_pos) in [0 .. ht3_entries - 1]
    mov     r2d, dword [r12 + r3*8 + 4]             ; old_data4 = ht3[h].data4
    mov     r4d, dword [r6 + r0]                    ; cur4 = src[cur_pos .. cur_pos + 3]
    mov     dword [r12 + r3*8 + 4], r4d             ; ht3[h].data4 = cur4
    xor     r2d, r4d                                ; 4-byte diff
    mov     r4d, dword [r12 + r3*8]                 ; old_pos_p1 = ht3[h].pos_p1 (0 if empty)
    mov     dword [r12 + r3*8], r0d                 ; ht3[h].pos_p1 = cur_pos + 1

    tzcnt   r2d, r2d                                ; 0..32 (same src/dst avoids false dep)
    mov     r3d, r0d
    sub     r3d, r4d                                ; dist = r0d - old_pos_p1 (valid iff old_pos_p1 != 0)
    test    r4d, r4d
    cmovz   r3d, r9d                                ; empty -> dist = 0
    cmp     r3d, dword [rsp + 32]                   ; A <=> dist > short_max_dist
    cmova   r3d, r9d                                ; out-of-dict -> dist = 0

    ; Exact branchless DEFLATE/extended dist_slot in [0..63] from dist (r3d preserved).
    ; When dist == 0 (invalid): d = 0xFFFFFFFF -> or 2 -> lz = 0 -> ebits = 30 -> shrx = 3 -> slot = 63
    ; (in-bounds of dist_prices[64]), and cmovz forces inv_m[0] (all 0xFFFF) below.
    lea     r4d, [r3 - 1]                           ; d = dist - 1 (0xFFFFFFFF if dist == 0)
    mov     r5d, r4d
    or      r5d, 2                                  ; clamp lzcnt <= 30 (d < 4 -> ebits = 0)
    lzcnt   r5d, r5d                                ; 0..30
    neg     r5d
    add     r5d, 30                                 ; ebits = 30 - lz (0..30)
    shrx    r4d, r4d, r5d                           ; d >> ebits (0..3)
    lea     r4d, [r4 + r5*2]                        ; exact DEFLATE dist_slot in [0..63]

    vpbroadcastw m14, word [r8 + r4*2]              ; dist_prices[slot]
    and     r2d, -8                                 ; short_len * 8 in {0, 8, 16, 24, 32}
    test    r3d, r3d
    cmovz   r2d, r9d                                ; invalid -> 0 (inv_m[0] = all 0xFFFF)
    vpor    m14, m14, [r8 + r2*4 + OptParserPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF] ; len 1..short_len
    vpminuw m12, m12, m14                           ; d16_0 = min(pass2 d16_0, short d16_0)

    shl     r2d, OPT_HT3_SHORT_LEN_PACK_SHL         ; (short_len * 8) << 26 == short_len << 29
    or      r3d, r2d                                ; packed (short_len << 29) | dist (0 if invalid)
    mov     dword [r13 + r0*4], r3d                 ; store short_dist[cur_pos - pos_start]

%if (%2) != 0
    imul    r3d, dword [r6 + r0 + OPT_HT3_S3_PREFETCH_DIST], HASH3_K32 ; ZSTD_hash3 (byte 3 drops out mod 2^32)
    shrx    r3d, r3d, r14d                          ; h(cur_pos + 2)
    prefetcht0 [r12 + r3*8]                         ; prefetch ht3[h(cur_pos + 2)]
    mov     dword [rsp + (%1)], r3d                 ; save for next iteration of same parity
%endif
%endmacro

; Single inline match slot %1 (0 .. K-1):
;   - Reads cur/pos/len from [r7 + r1*4 + {0, OUT_STRIDE, 2*OUT_STRIDE} + %1*4].
;   - Clamps len to 32; forces len = 0 when cur >= pos_p1 (future/sentinel).
;   - Advances r2 via `adc r2, 0` when cur == cur_pos.
;   - Computes exact DEFLATE/extended dist_slot in [0..63] from dist = cur - pos.
;   - Updates d16_0 (m12) and d16_1 (m13) via vpor (slot 0) or vpor + vpminuw (slots >= 1).
%macro OPT_MATCH_SLOT 1
    mov     r3d, dword [r7 + r1*4 + (%1)*4]                       ; out_cur[idx + i]
    mov     r4d, dword [r7 + r1*4 + 2*OUT_STRIDE + (%1)*4]        ; out_len[idx + i]
    cmp     r4d, OPT_PARSER_MAX_LEN
    cmova   r4d, r10d                                             ; clamp len <= 32
    cmp     r3d, r0d                                              ; CF=1 <=> out_cur == cur_pos
    cmovae  r4d, r9d                                              ; mask future/sentinel match -> len = 0 (keeps CF)
    adc     r2, 0                                                 ; advance next_idx if match belongs to cur_pos
    shl     r4d, 5                                                ; len * 32 -> byte offset into inv_m

    sub     r3d, dword [r7 + r1*4 + OUT_STRIDE + (%1)*4]          ; dist = out_cur - out_match (>= 1)
    dec     r3d                                                   ; d = dist - 1 (>= 0)
    mov     r5d, r3d
    or      r5d, 2                                                ; clamp lzcnt <= 30 (d < 4 -> ebits = 0)
    lzcnt   r5d, r5d                                              ; 0..30
    neg     r5d
    add     r5d, 30                                               ; ebits = 30 - lz (0..30)
    shrx    r3d, r3d, r5d                                         ; d >> ebits (0..3)
    lea     r3d, [r3 + r5*2]                                      ; exact DEFLATE dist_slot in [0..63]

    vpbroadcastw m14, word [r8 + r3*2]                            ; dist_prices[slot]
%if (%1) == 0
    vpor    m12, m14, [r8 + r4 + OptParserPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF] ; d16_0 = dist_price | inv_m[len]
    vpor    m13, m14, [r8 + r4 + OptParserPrices.inv_m]                             ; d16_1 = dist_price | inv_m[len - 8]
%else
    vpor    m15, m14, [r8 + r4 + OptParserPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF]
    vpminuw m12, m12, m15                                         ; d16_0 = min(d16_0, masked)
    vpor    m15, m14, [r8 + r4 + OptParserPrices.inv_m]
    vpminuw m13, m13, m15                                         ; d16_1 = min(d16_1, masked)
%endif
%endmacro

; Full single-position step (inline K matches + >K check + optional s3 + Modulo-2 packed DP relaxation):
;   %1 = label suffix (0, 1, t)
;   %2 = K (2, 3, 4, 5)
;   %3, %4, %5, %6 = numeric YMM indices for (dp_e0, dp_o0, dp_e1, dp_o1)
;   %7 = USE_S3 (0 or 1)
;   %8 = stack offset of precomputed ht3 hash slot (40 for even/.tail, 44 for odd)
;   %9 = DO_PREFETCH for s3 (1 in .loop, 0 in .tail)
; On exit: new (dp_e0, dp_o0, dp_e1, dp_o1) live in (m%4, m%3, m%6, m%5) and r0d += 1.
%macro OPT_DP_STEP 9
    mov     r2, r1                                  ; next_idx = match_idx
%assign _slot 0
%rep %2
    OPT_MATCH_SLOT _slot
    %assign _slot _slot + 1
%endrep
    cmp     dword [r7 + r1*4 + (%2)*4], r0d         ; >K matches at cur_pos?
    jb      .slow_%1
.after_%1:
    mov     r1, r2                                  ; match_idx = next_idx
%if (%7) != 0
    OPT_DEFLATE_SHORT_SLOT %8, %9
%endif

    ; First half (lengths 1..8 | 17..24): unpack d16_0 -> c_e0 (m15), c_o0 (m12)
    vpmaddwd m15, m12, m8                           ; even words << 5 (INF16 -> -32)
    vpmaddwd m12, m12, m9                           ; odd words  << 5
    vpand    m15, m15, m10                          ; INF16 -> 0x1FFFFFE0
    vpand    m12, m12, m10
    vpaddd   m15, m15, m4                           ; c_e0 = ((dist + len) << 5) | (len - 1)
    vpaddd   m12, m12, m5                           ; c_o0

    ; Substitute literal price into lane 0 of c_e0 (len = 1, k = 0)
    movzx    r3d, byte [r6 + r0]                    ; src[cur_pos]
    vmovd    xm14, dword [r8 + OptParserPrices.lit_prices + r3*4]
    vpblendd m15, m15, m14, 0x01

    ; Record low byte of dp[cur_pos] (bits 0..4 = best_len_into[cur_pos] - 1) for traceback
    vmovd    r3d, xm%3
    mov      byte [r11 + r0], r3b

    ; Base cost dp[cur_pos] with low 5 bits (len - 1) cleared
    vpand        xm14, xm%3, [rel c_not31]
    vpbroadcastd m14, xm14                          ; v_base

    ; Relax first half and shift DP window left by 1 position
    vpaddd     m15, m14, m15                        ; cand_e0
    vpminud    m%4, m%4, m15                        ; new_dp_e0 -> dp_o0 reg
    vpalignr   m15, m%5, m%3, 4                     ; sh_o0 = alignr(dp_e1, dp_e0, 4)
    vperm2i128 m%3, m%3, m11, 0x21                  ; t1 = [dp_e0.hi | INF32]
    vpalignr   m%5, m%3, m%5, 4                     ; sh_o1 = alignr(t1, dp_e1, 4) -> dp_e1 reg
    vpaddd     m12, m14, m12                        ; cand_o0
    vpminud    m%3, m15, m12                        ; new_dp_o0 -> dp_e0 reg

    ; Second half (lengths 9..16 | 25..32): unpack d16_1 -> c_e1 (m15), c_o1 (m13)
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
%macro OPT_SLOW_EXTRA 1
ALIGN 16
.slow_%1:
%%slp:
    mov     r3d, dword [r7 + r2*4]                       ; out_cur[r2] (== cur_pos)
    mov     r4d, dword [r7 + r2*4 + 2*OUT_STRIDE]        ; out_len[r2]
    cmp     r4d, OPT_PARSER_MAX_LEN
    cmova   r4d, r10d                                    ; clamp len <= 32
    shl     r4d, 5                                       ; len * 32

    sub     r3d, dword [r7 + r2*4 + OUT_STRIDE]          ; dist = out_cur - out_match (>= 1)
    dec     r3d                                          ; d = dist - 1
    mov     r5d, r3d
    or      r5d, 2
    lzcnt   r5d, r5d
    neg     r5d
    add     r5d, 30
    shrx    r3d, r3d, r5d
    lea     r3d, [r3 + r5*2]                             ; dist_slot in [0..63]

    vpbroadcastw m14, word [r8 + r3*2]
    vpor    m15, m14, [r8 + r4 + OptParserPrices.inv_m + OPT_PARSER_INV_M_ZERO_OFF]
    vpminuw m12, m12, m15
    vpor    m15, m14, [r8 + r4 + OptParserPrices.inv_m]
    vpminuw m13, m13, m15

    inc     r2
    cmp     dword [r7 + r2*4], r0d                       ; more matches at cur_pos?
    jb      %%slp
    jmp     .after_%1
%endmacro

; Renormalize normalized DP registers m0..m3 by aligned min_dp = min(m0..m3) & ~31
; and accumulate (min_dp >> 5) into ctx->cost_base. Preserves all INF32 (0xFFFFFFFF)
; lanes and all low 5-bit (len - 1) fields. Clobbers m14, m15, r3, r4.
%macro OPT_RENORM 0
    vpminud      m14, m0, m1
    vpminud      m15, m2, m3
    vpminud      m14, m14, m15
    vextracti128 xm15, m14, 1
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0x4E
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0xB1
    vpminud      xm14, xm14, xm15                   ; xm14[0] = min(dp[0..31])

    vpand        xm14, xm14, [rel c_not31]          ; min_dp_aligned = min_cost << 5
    vmovd        r3d, xm14
    shr          r3d, 5                             ; min_cost (zero-extended)
    mov          r4, [rsp + 0]                      ; ctx
    add          qword [r4 + OptParserCtx.cost_base], r3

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
; Exported kernel generator: OPT_PARSER_DEFLATE_FUNC <name>, <K>, <USE_S3>
; =============================================================================
%macro OPT_PARSER_DEFLATE_FUNC 3
%if (%3) != 0
cglobal %1, 1, 15, 16, -48, ctx
%else
cglobal %1, 1, 12, 16, -32, ctx
%endif
    mov     r1d, dword [r0 + OptParserCtx.pos_start]
    mov     r2d, dword [r0 + OptParserCtx.pos_end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 0], r0                           ; save ctx
    lea     r3, [r2 + 1]                            ; total_end_p1 = pos_end + 1 (64-bit)
    mov     [rsp + 8], r3

    mov     r6,  [r0 + OptParserCtx.src]
    dec     r6                                      ; src - 1 so [r6 + r0] == src[pos]
    mov     r7,  [r0 + OptParserCtx.matches]        ; cur +0, pos +OUT_STRIDE, len +2*OUT_STRIDE
    mov     r8,  [r0 + OptParserCtx.prices]         ; prices + inv_m
    xor     r9d, r9d                                ; const 0
    mov     r10d, OPT_PARSER_MAX_LEN                ; const 32
    mov     r11, [r0 + OptParserCtx.best_len]
    sub     r11, r1                                 ; best_len - pos_start (r1 zero-extended)
    dec     r11                                     ; best_len - (pos_start + 1)
%if (%3) != 0
    mov     r12, [r0 + OptParserCtx.ht3]
    mov     r13, [r0 + OptParserCtx.short_dist]
    lea     r4,  [r1*4 + 4]                         ; (uint64_t)(pos_start + 1) * 4
    sub     r13, r4                                 ; short_dist - (pos_start + 1) * 4
    mov     r3d, dword [r0 + OptParserCtx.short_max_dist]
    mov     dword [rsp + 32], r3d
    mov     r14d, dword [r0 + OptParserCtx.ht3_shift]
%endif

    ; Load DP state and price/vector constants
    vmovdqu m0, [r0 + OptParserCtx.dp + 0]
    vmovdqu m1, [r0 + OptParserCtx.dp + 32]
    vmovdqu m2, [r0 + OptParserCtx.dp + 64]
    vmovdqu m3, [r0 + OptParserCtx.dp + 96]

    vmovdqu m4, [r8 + OptParserPrices.len_packed + 0]
    vmovdqu m5, [r8 + OptParserPrices.len_packed + 32]
    vmovdqu m6, [r8 + OptParserPrices.len_packed + 64]
    vmovdqu m7, [r8 + OptParserPrices.len_packed + 96]

    vmovdqa m8,  [rel w_even]
    vmovdqa m9,  [rel w_odd]
    vmovdqa m10, [rel inf_mask]
    vmovdqa m11, [rel inf_tail]

    mov     r3d, dword [r0 + OptParserCtx.match_idx]
    lea     r0d, [r1 + 1]                           ; r0 = pos_start + 1 (zero-extended)
    mov     r1, r3                                  ; r1 = match_idx (zero-extended)
%if (%3) != 0
    ; Prime +2 lookahead ht3 hashes for pos_start (even) and pos_start + 1 (odd).
    ; Both loads read within [src + pos_start .. src + pos_end + 5) even when pos_end == pos_start + 1.
    imul    r3d, dword [r6 + r0], HASH3_K32         ; src[pos_start .. pos_start + 3]
    shrx    r3d, r3d, r14d                          ; h(pos_start)
    prefetcht0 [r12 + r3*8]
    mov     dword [rsp + 40], r3d                   ; h_even
    imul    r3d, dword [r6 + r0 + 1], HASH3_K32     ; src[pos_start + 1 .. pos_start + 4]
    shrx    r3d, r3d, r14d                          ; h(pos_start + 1)
    prefetcht0 [r12 + r3*8]
    mov     dword [rsp + 44], r3d                   ; h_odd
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
    OPT_DP_STEP 0, %2, 0, 1, 2, 3, %3, 40, 1
    OPT_DP_STEP 1, %2, 1, 0, 3, 2, %3, 44, 1
    cmp     r0, [rsp + 24]
    jb      .loop

    cmp     r0, [rsp + 16]                          ; odd remaining position in final chunk?
    jb      .tail
    cmp     r0, [rsp + 8]                           ; reached total_end_p1?
    jae     .done
    OPT_RENORM
    jmp     .chunk_loop

.tail:
    cmp     r0, [rsp + 8]
    jae     .done
    OPT_DP_STEP t, %2, 0, 1, 2, 3, %3, 40, 0
    ; Normalize swapped registers (m1, m0, m3, m2) -> (m0, m1, m2, m3)
    vmovdqa m14, m0
    vmovdqa m0,  m1
    vmovdqa m1,  m14
    vmovdqa m14, m2
    vmovdqa m2,  m3
    vmovdqa m3,  m14

.done:
    OPT_RENORM
    mov     r4, [rsp + 0]                           ; ctx
    vmovdqu [r4 + OptParserCtx.dp + 0],  m0
    vmovdqu [r4 + OptParserCtx.dp + 32], m1
    vmovdqu [r4 + OptParserCtx.dp + 64], m2
    vmovdqu [r4 + OptParserCtx.dp + 96], m3
    mov     dword [r4 + OptParserCtx.match_idx], r1d
    vmovd   eax, xm0
    shr     eax, 5
    add     rax, qword [r4 + OptParserCtx.cost_base]
    RET

.empty:
    mov     eax, dword [r0 + OptParserCtx.dp]
    shr     eax, 5
    add     rax, qword [r0 + OptParserCtx.cost_base]
    RET

    OPT_SLOW_EXTRA 0
    OPT_SLOW_EXTRA 1
    OPT_SLOW_EXTRA t
%endmacro

OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_k2,    2, 0
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_k3,    3, 0
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_k4,    4, 0
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_k5,    5, 0
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_s3_k2, 2, 1
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_s3_k3, 3, 1
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_s3_k4, 4, 1
OPT_PARSER_DEFLATE_FUNC opt_parser_deflate_s3_k5, 5, 1
