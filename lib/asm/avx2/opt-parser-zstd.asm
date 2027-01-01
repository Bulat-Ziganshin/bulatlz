; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-parser-zstd.asm - AVX2 Optimal Parser (Zstd, 2-state DP)
;
; Target: x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT, tuned for AMD Zen 3),
;         Win64 & SysV via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_parser_zstd_k3_avx2     (K = 3 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k4_avx2     (K = 4 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k5_avx2     (K = 5 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_s3_k3_avx2  (inline 3..8B ht3 lookup + K = 3)
;   bulatlz_asm_opt_parser_zstd_s3_k4_avx2  (inline 3..8B ht3 lookup + K = 4)
;   bulatlz_asm_opt_parser_zstd_s3_k5_avx2  (inline 3..8B ht3 lookup + K = 5)
;
; Algorithm (2-state DP: dp_M in YMM + dp_L/litlen in GPRs, Variant 3 inline K):
;   - Consumes Pass 2 SoA match arrays (match_cur, match_pos, match_len) directly
;     with zero intermediate Fill buffer and zero repacking.
;   - Processes K matches inline per position: clamps len > 34 to 34, masks out
;     matches from subsequent positions branchlessly (len -> 0 -> inv_M_zstd[0]),
;     and advances match_idx to the first match of the next position.
;   - Rare >K matches on a single position branch to cold .slow_* loop.
;   - Exact branchless RFC 8878 offset code (no repcodes) via 3 instructions:
;     `sub dist + add 3 + lzcnt64` indexing reversed `of_prices_lz[64]`.
;   - Uses vpor + vpminuw with a single 1376-byte inv_M_zstd[-8..34] mask table
;     covering all 32 direct Zstd match lengths 3..34 (ML_Code 0..31, 0 extra bits).
;   - 32-position Modulo-2 interleaved dp_M window in m0..m3 covers [pos+2..pos+33]
;     packing `(cost << 5) | (len - 3)`, with a 2-position delay slot in [rsp+40/44]
;     breaking the YMM recurrence to `pos -> pos + 3`.
;   - Scalar 2-state literal track (dp_L in r5, litlen in r6 clamped to 128) handles
;     arbitrary negative diff_ll[litlen] natively and exact free trailing literals.
;   - Writes 1-byte best_flags[pos] = (dp_M & 31) | (match_from_lit << 5) | (from_M << 6).
;   - 2x-unrolled hot loop (zero vmovdqa swaps) with exact min_true renormalization
;     every OPT_PARSER_RENORM_CHUNK (4096) positions preserving dp_L >= ll_prices[litlen].
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32

ALIGN 32
w_even:     times 8 dw 32, 0
w_odd:      times 8 dw 0, 32
inf_mask:   times 8 dd 0x1FFFFFFF
inf_tail:   times 8 dd 0xFFFFFFFF

; Inverted 16-bit length mask table inv_M_zstd[-8 .. 34] (43 x 32 B = 1376 B, 32B aligned).
; Layout matches interleaved d16_0 = [3..10 | 19..26] and d16_1 = [11..18 | 27..34]:
;   - For length L in [0..34]:
;       inv_M_zstd[L]     at [r11 + L*32]       has 0x0000 where len <= L, 0xFFFF where len > L
;                                               for len in [3..10 | 19..26]
;       inv_M_zstd[L - 8] at [r11 + L*32 - 256] gives the exact same mask for [11..18 | 27..34]!
;   - For L in [0..2]: both inv_M_zstd[L] and inv_M_zstd[L - 8] are all 0xFFFF.
ALIGN 32
inv_M_zstd_base:
    times 8 * 16 dw 0xFFFF              ; inv_M_zstd[-8 .. -1]
inv_M_zstd_0:
%assign _L 0
%rep 35
    %assign _len 3
    %rep 8
        %if _len <= _L
            dw 0x0000
        %else
            dw 0xFFFF
        %endif
        %assign _len _len + 1
    %endrep
    %assign _len 19
    %rep 8
        %if _len <= _L
            dw 0x0000
        %else
            dw 0xFFFF
        %endif
        %assign _len _len + 1
    %endrep
    %assign _L _L + 1
%endrep

SECTION .text

INIT_YMM avx2

; =============================================================================
; Shared register allocation (15 GPRs: r0..r14, 16 YMMs: m0..m15)
;
; GPRs:
;   r0  = pos_p1 (cur_pos + 1, uint64_t zero-extended)
;   r1  = match_idx (current index into match_* arrays, uint64_t)
;   r2  = next_idx (match slots) / scratch 3 (DP)
;   r3  = scratch 1 (out_cur -> dist -> lz; dp_M_cost -> cand_new in DP)
;   r4  = scratch 2 (out_len -> clamped/masked len -> len * 32; best_flags in DP)
;   r5  = dp_L (uint32_t, rel_cost << 5, includes ll_prices[litlen])
;   r6  = litlen (uint32_t zero-extended, clamped to [0 .. 128])
;   r7  = match_cur (const uint32_t*)
;   r8  = match_pos (const uint32_t*)
;   r9  = match_len (const uint32_t*)
;   r10 = prices (const OptParserZstdPrices*)
;   r11 = &inv_M_zstd_0 (base of inv_M_zstd[0], with inv_M_zstd[-8] at -256)
;   r12 = 0 (constant for cmovae)
;   r13 = 34 (OPT_ZSTD_MAX_LEN constant for cmova)
;   r14 = best_flags - (pos_start + 1) when USE_S3=0; src - 1 when USE_S3=1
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
; Local stack slots (`-48` when USE_S3=0; `-80` when USE_S3=1):
;   [rsp +  0] = ctx (OptParserZstdCtx*)
;   [rsp +  8] = total_end_p1 (pos_end + 1, uint64_t)
;   [rsp + 16] = chunk_end_p1 (min(cur + 4096, pos_end) + 1, uint64_t)
;   [rsp + 24] = chunk_even_p1 (inner 2x loop limit, uint64_t)
;   [rsp + 32] = src - 1 (USE_S3=0) / best_flags - (pos_start + 1) (USE_S3=1)
;   [rsp + 40] = dp_M_even (uint32_t delay slot for even steps)
;   [rsp + 44] = dp_M_odd  (uint32_t delay slot for odd steps)
;   [rsp + 48] = ht3 (uint32_t*, USE_S3=1)
;   [rsp + 56] = short_dist - (pos_start + 1)*4 (uint32_t*, USE_S3=1)
;   [rsp + 64] = short_max_dist (uint32_t, USE_S3=1)
;   [rsp + 68] = ht3_shift (uint32_t, 32 - ht3_bits in [8..31], USE_S3=1)
; =============================================================================

; Inline 1-slot 3-byte hash-table lookup (up to 8-byte LCP) updating d16_0 (m12).
; Runs right after Pass 2 match slots + `mov r1, r2` so match_idx advances early
; without stalling on the hash lookup latency chain.
; Expects r14 = src - 1, r0 = cur_pos + 1 (zero-extended), r12 = 0.
; Stores short_dist[cur_pos - pos_start] (0 on miss/out-of-dict, else dist in [1..short_max_dist]).
; Clobbers r2, r3, r4, m14; updates m12 via vpminuw.
%macro OPT_ZSTD_SHORT_SLOT 0
    mov     r2,  qword [r14 + r0]                   ; cur8 = src[cur_pos .. cur_pos + 7]
    mov     r4d, dword [rsp + 68]                   ; ht3_shift = 32 - ht3_bits in [8..31]
    imul    r3d, r2d, HASH3_K32                     ; ZSTD_hash3 (byte 3 drops out mod 2^32)
    shrx    r3d, r3d, r4d                           ; bucket in [0 .. (1 << ht3_bits) - 1]
    mov     r4,  [rsp + 48]                         ; ht3
    lea     r4,  [r4 + r3*4]                        ; &ht3[h] (2-component LEA)
    mov     r3d, dword [r4]                         ; old mp1 = match_pos + 1 (0 if empty)
    mov     dword [r4], r0d                         ; ht3[h] = cur_pos + 1

    test    r3d, r3d
    cmovz   r3d, r0d                                ; empty -> r0d (in-bounds, dist = 0)
    mov     r4d, r0d
    sub     r4d, r3d                                ; dist = 0 (if empty) or r0d - mp1 (>= 1)
    cmp     r4d, dword [rsp + 64]                   ; A <=> dist > short_max_dist
    cmova   r3d, r0d                                ; out-of-dict -> r0d (in-bounds)
    cmova   r4d, r12d                               ; out-of-dict -> dist = 0

    xor     r2,  qword [r14 + r3]                   ; 8-byte diff (0 if invalid)
    tzcnt   r2,  r2                                 ; 0..64 (same src/dst avoids false dep)
    mov     r3,  [rsp + 56]                         ; short_dist - (pos_start + 1)*4
    mov     dword [r3 + r0*4], r4d                  ; store short_dist[cur_pos - pos_start]
    lea     r3,  [r4 + 3]                           ; off_base = (uint64_t)dist + 3 (3 if invalid -> lz=62)
    lzcnt   r3,  r3                                 ; lz in [31..62] (parallel with tzcnt)
    vpbroadcastw m14, word [r10 + r3*2]             ; of_prices_lz[lz]
    and     r2d, -8                                 ; short_len * 8 in {0, 8, ..., 64}
    test    r4d, r4d
    cmovz   r2d, r12d                               ; invalid -> 0 (inv_M_zstd[0] = all 0xFFFF)
    vpor    m14, m14, [r11 + r2*4]                  ; short match price for len 3..short_len
    vpminuw m12, m12, m14                           ; d16_0 = min(pass2 d16_0, short d16_0)
%endmacro

; Single inline match slot %1 (0 .. K-1):
;   - Reads match_cur/match_pos/match_len at [base + r1*4 + %1*4].
;   - Clamps len to 34; forces len = 0 when match_cur >= pos_p1 (future/sentinel).
;   - Advances r2 via `adc r2, 0` when match_cur == cur_pos.
;   - Computes reversed Zstd offset index `lz = lzcnt64((uint64_t)dist + 3)` in [31..61].
;   - Updates d16_0 (m12) and d16_1 (m13) via vpor (slot 0) or vpor + vpminuw (slots >= 1).
%macro OPT_ZSTD_MATCH_SLOT 1
    mov     r3d, dword [r7 + r1*4 + (%1)*4]         ; out_cur[idx + i]
    mov     r4d, dword [r9 + r1*4 + (%1)*4]         ; out_len[idx + i]
    cmp     r4d, OPT_ZSTD_MAX_LEN
    cmova   r4d, r13d                               ; clamp len <= 34
    cmp     r3d, r0d                                ; CF=1 <=> out_cur == cur_pos
    cmovae  r4d, r12d                               ; mask future/sentinel match -> len = 0 (keeps CF)
    adc     r2, 0                                   ; advance next_idx if match belongs to cur_pos
    shl     r4d, 5                                  ; len * 32 -> byte offset into inv_M_zstd

    sub     r3d, dword [r8 + r1*4 + (%1)*4]         ; dist = out_cur - out_match (>= 1), zero-extends r3
    add     r3, 3                                   ; off_base = (uint64_t)dist + 3 (>= 4)
    lzcnt   r3, r3                                  ; lz in [31..61] (same src/dst avoids false dep)

    vpbroadcastw m14, word [r10 + r3*2]             ; of_prices_lz[lz]
%if (%1) == 0
    vpor    m12, m14, [r11 + r4]                    ; d16_0 = of_price | inv_M_zstd[len]
    vpor    m13, m14, [r11 + r4 - 256]              ; d16_1 = of_price | inv_M_zstd[len - 8]
%else
    vpor    m15, m14, [r11 + r4]
    vpminuw m12, m12, m15                           ; d16_0 = min(d16_0, masked)
    vpor    m15, m14, [r11 + r4 - 256]
    vpminuw m13, m13, m15                           ; d16_1 = min(d16_1, masked)
%endif
%endmacro

; Full single-position 2-state step (inline K matches + >K check + optional s3 + scalar dp_L + Modulo-2 dp_M):
;   %1 = label suffix (0, 1, t)
;   %2 = K (3, 4, 5)
;   %3, %4, %5, %6 = numeric YMM indices for (dp_e0, dp_o0, dp_e1, dp_o1)
;   %7 = stack offset of current dp_M delay slot (40 for even, 44 for odd)
;   %8 = USE_S3 (0 or 1)
; On exit: new (dp_e0, dp_o0, dp_e1, dp_o1) live in (m%4, m%3, m%6, m%5) and r0d += 1.
%macro OPT_ZSTD_DP_STEP 8
    mov     r2, r1                                  ; next_idx = match_idx
%assign _slot 0
%rep %2
    OPT_ZSTD_MATCH_SLOT _slot
    %assign _slot _slot + 1
%endrep
    cmp     dword [r7 + r1*4 + (%2)*4], r0d         ; >K matches at cur_pos?
    jb      .slow_%1
.after_%1:
    mov     r1, r2                                  ; match_idx = next_idx (r2 is now free)
%if (%8) != 0
    OPT_ZSTD_SHORT_SLOT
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
    add     r2d, dword [r10 + OptParserZstdPrices.ll_prices + 0] ; base_M = dp_M_cost + (ll[0] << 5)
    cmp     r5d, r2d                                ; CF=1 <=> dp_L < base_M (match_from_lit)
    cmovb   r2d, r5d                                ; r2d = v_base = min(base_M, dp_L)
    vmovd   xm14, r2d
    vpbroadcastd m14, xm14                          ; m14 = v_base
    sbb     r2d, r2d                                ; -1 if match_from_lit, else 0 (uses CF from cmp)
    and     r2d, 32                                 ; bit 5 = match_from_lit << 5
    or      r4d, r2d                                ; r4d = (len - 3) | (match_from_lit << 5)

    ; 3. Scalar 2-state literal track update: dp_L[pos + 1], litlen, bit 6 = from_M
    add     r3d, dword [r10 + OptParserZstdPrices.ll_prices + 4] ; cand_new = dp_M_cost + (ll[1] << 5)
    add     r5d, dword [r10 + OptParserZstdPrices.diff_ll + r6*4] ; cand_ext = dp_L + (diff_ll[litlen] << 5)
    lea     r2d, [r6 + 1]                           ; next_ll = litlen + 1 (1..129)
    cmp     r2d, OPT_ZSTD_MAX_LL
    cmova   r2d, r6d                                ; clamp next_ll <= 128
    cmp     r3d, r5d                                ; CF=1 <=> cand_new < cand_ext (from_M)
    cmovb   r5d, r3d                                ; min(cand_new, cand_ext)
    mov     r6d, 1                                  ; tentative litlen = 1 (mov preserves CF)
    cmovae  r6d, r2d                                ; if !from_M -> litlen = next_ll (preserves CF)
    sbb     r2d, r2d                                ; -1 if from_M, else 0
    and     r2d, 64                                 ; bit 6 = from_M << 6
    or      r4d, r2d                                ; r4d = full best_flags[pos]
%if (%8) != 0
    mov     r2,  [rsp + 32]                         ; best_flags - (pos_start + 1)
    mov     byte [r2 + r0], r4b                     ; store best_flags[pos]

    ; Add literal byte price to dp_L[pos + 1]
    movzx   r2d, byte [r14 + r0]                    ; src[pos] (r14 = src - 1)
%else
    mov     byte [r14 + r0], r4b                    ; store best_flags[pos]

    ; Add literal byte price to dp_L[pos + 1]
    mov     r2,  [rsp + 32]                         ; src - 1
    movzx   r2d, byte [r2 + r0]                     ; src[pos]
%endif
    add     r5d, dword [r10 + OptParserZstdPrices.lit_prices + r2*4] ; dp_L[pos + 1]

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
%macro OPT_ZSTD_SLOW_EXTRA 1
ALIGN 16
.slow_%1:
%%slp:
    mov     r3d, dword [r7 + r2*4]                  ; out_cur[r2] (== cur_pos)
    mov     r4d, dword [r9 + r2*4]                  ; out_len[r2]
    cmp     r4d, OPT_ZSTD_MAX_LEN
    cmova   r4d, r13d                               ; clamp len <= 34
    shl     r4d, 5                                  ; len * 32

    sub     r3d, dword [r8 + r2*4]                  ; dist = out_cur - out_match (>= 1), zero-extends r3
    add     r3, 3                                   ; off_base = (uint64_t)dist + 3
    lzcnt   r3, r3                                  ; lz in [31..61]

    vpbroadcastw m14, word [r10 + r3*2]
    vpor    m15, m14, [r11 + r4]
    vpminuw m12, m12, m15
    vpor    m15, m14, [r11 + r4 - 256]
    vpminuw m13, m13, m15

    inc     r2
    cmp     dword [r7 + r2*4], r0d                  ; more matches at cur_pos?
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
    mov          r2d, dword [rsp + 40]              ; dp_M[pos]
    cmp          r2d, r3d
    cmovb        r3d, r2d
    mov          r2d, dword [rsp + 44]              ; dp_M[pos + 1]
    cmp          r2d, r3d
    cmovb        r3d, r2d
    mov          r2d, r5d                           ; dp_L
    sub          r2d, dword [r10 + OptParserZstdPrices.ll_prices + r6*4] ; true_L = dp_L - ll[litlen]
    cmp          r2d, r3d
    cmovb        r3d, r2d                           ; r3d = min_true

    and          r3d, -32                           ; min_aligned = min_true & ~31
    mov          r2d, r3d
    shr          r2d, 5                             ; min_cost (zero-extended)
    mov          r4, [rsp + 0]                      ; ctx
    add          qword [r4 + OptParserZstdCtx.cost_base], r2

    sub          dword [rsp + 40], r3d
    sub          dword [rsp + 44], r3d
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
cglobal %1, 1, 15, 16, -80, ctx
%else
cglobal %1, 1, 15, 16, -48, ctx
%endif
    mov     r1d, dword [r0 + OptParserZstdCtx.pos_start]
    mov     r2d, dword [r0 + OptParserZstdCtx.pos_end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 0], r0                           ; save ctx
    lea     r3, [r2 + 1]                            ; total_end_p1 = pos_end + 1 (64-bit)
    mov     [rsp + 8], r3

%if (%3) != 0
    mov     r14, [r0 + OptParserZstdCtx.src]
    dec     r14                                     ; r14 = src - 1 so [r14 + r0] == src[pos]
    mov     r3,  [r0 + OptParserZstdCtx.best_flags]
    sub     r3,  r1                                 ; best_flags - pos_start (r1 zero-extended)
    dec     r3                                      ; best_flags - (pos_start + 1)
    mov     [rsp + 32], r3
    mov     r3,  [r0 + OptParserZstdCtx.ht3]
    mov     [rsp + 48], r3
    mov     r3,  [r0 + OptParserZstdCtx.short_dist]
    lea     r4,  [r1*4 + 4]                         ; (uint64_t)(pos_start + 1) * 4
    sub     r3,  r4                                 ; short_dist - (pos_start + 1) * 4
    mov     [rsp + 56], r3
    mov     r3d, dword [r0 + OptParserZstdCtx.short_max_dist]
    mov     dword [rsp + 64], r3d
    mov     r3d, dword [r0 + OptParserZstdCtx.ht3_shift]
    mov     dword [rsp + 68], r3d
%else
    mov     r3,  [r0 + OptParserZstdCtx.src]
    dec     r3                                      ; src - 1 so [src_m1 + r0] == src[pos]
    mov     [rsp + 32], r3
%endif
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_cur]
    mov     dword [rsp + 40], r3d                   ; dp_M_even = dp_M[pos]
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_p1]
    mov     dword [rsp + 44], r3d                   ; dp_M_odd  = dp_M[pos + 1]

    mov     r5d, dword [r0 + OptParserZstdCtx.dp_L]
    mov     r6d, dword [r0 + OptParserZstdCtx.litlen]
    mov     r7,  [r0 + OptParserZstdCtx.match_cur]
    mov     r8,  [r0 + OptParserZstdCtx.match_pos]
    mov     r9,  [r0 + OptParserZstdCtx.match_len]
    mov     r10, [r0 + OptParserZstdCtx.prices]
    lea     r11, [rel inv_M_zstd_0]
    xor     r12d, r12d                              ; const 0
    mov     r13d, OPT_ZSTD_MAX_LEN                  ; const 34
%if (%3) == 0
    mov     r14, [r0 + OptParserZstdCtx.best_flags]
    sub     r14, r1                                 ; best_flags - pos_start (r1 zero-extended)
    dec     r14                                     ; best_flags - (pos_start + 1)
%endif

    ; Load DP state dp_M[pos+2 .. pos+33] and ML/vector constants
    vmovdqu m0, [r0 + OptParserZstdCtx.dp + 0]
    vmovdqu m1, [r0 + OptParserZstdCtx.dp + 32]
    vmovdqu m2, [r0 + OptParserZstdCtx.dp + 64]
    vmovdqu m3, [r0 + OptParserZstdCtx.dp + 96]

    vmovdqu m4, [r10 + OptParserZstdPrices.ml_packed + 0]
    vmovdqu m5, [r10 + OptParserZstdPrices.ml_packed + 32]
    vmovdqu m6, [r10 + OptParserZstdPrices.ml_packed + 64]
    vmovdqu m7, [r10 + OptParserZstdPrices.ml_packed + 96]

    vmovdqa m8,  [rel w_even]
    vmovdqa m9,  [rel w_odd]
    vmovdqa m10, [rel inf_mask]
    vmovdqa m11, [rel inf_tail]

    mov     r3d, dword [r0 + OptParserZstdCtx.match_idx]
    lea     r0d, [r1 + 1]                           ; r0 = pos_start + 1 (zero-extended)
    mov     r1, r3                                  ; r1 = match_idx (zero-extended)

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
    OPT_ZSTD_DP_STEP 0, %2, 0, 1, 2, 3, 40, %3
    OPT_ZSTD_DP_STEP 1, %2, 1, 0, 3, 2, 44, %3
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
    OPT_ZSTD_DP_STEP t, %2, 0, 1, 2, 3, 40, %3
    ; Normalize swapped registers (m1, m0, m3, m2) -> (m0, m1, m2, m3)
    ; and swap [rsp + 40] (dp_M[pos_end + 1]) <-> [rsp + 44] (dp_M[pos_end])
    vmovdqa m14, m0
    vmovdqa m0,  m1
    vmovdqa m1,  m14
    vmovdqa m14, m2
    vmovdqa m2,  m3
    vmovdqa m3,  m14
    mov     r3d, dword [rsp + 40]
    mov     r4d, dword [rsp + 44]
    mov     dword [rsp + 40], r4d
    mov     dword [rsp + 44], r3d

.done:
    OPT_ZSTD_RENORM
    mov     r4, [rsp + 0]                           ; ctx
    vmovdqu [r4 + OptParserZstdCtx.dp + 0],  m0
    vmovdqu [r4 + OptParserZstdCtx.dp + 32], m1
    vmovdqu [r4 + OptParserZstdCtx.dp + 64], m2
    vmovdqu [r4 + OptParserZstdCtx.dp + 96], m3
    mov     r2d, dword [rsp + 40]
    mov     r3d, dword [rsp + 44]
    mov     dword [r4 + OptParserZstdCtx.dp_M_cur],  r2d
    mov     dword [r4 + OptParserZstdCtx.dp_M_p1],   r3d
    mov     dword [r4 + OptParserZstdCtx.dp_L],      r5d
    mov     dword [r4 + OptParserZstdCtx.litlen],    r6d
    mov     dword [r4 + OptParserZstdCtx.match_idx], r1d

    ; Return exact block-end cost (free trailing literals):
    ;   cost_base + min(dp_M_cur >> 5, (dp_L - ll_prices[litlen]) >> 5)
    sub     r5d, dword [r10 + OptParserZstdPrices.ll_prices + r6*4]
    shr     r2d, 5
    shr     r5d, 5
    cmp     r5d, r2d
    cmovb   r2d, r5d
    mov     eax, r2d
    add     rax, qword [r4 + OptParserZstdCtx.cost_base]
    RET

.empty:
    mov     r2d, dword [r0 + OptParserZstdCtx.dp_M_cur]
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_L]
    mov     r4d, dword [r0 + OptParserZstdCtx.litlen]
    mov     r10, [r0 + OptParserZstdCtx.prices]
    sub     r3d, dword [r10 + OptParserZstdPrices.ll_prices + r4*4]
    shr     r2d, 5
    shr     r3d, 5
    cmp     r3d, r2d
    cmovb   r2d, r3d
    mov     eax, r2d
    add     rax, qword [r0 + OptParserZstdCtx.cost_base]
    RET

    OPT_ZSTD_SLOW_EXTRA 0
    OPT_ZSTD_SLOW_EXTRA 1
    OPT_ZSTD_SLOW_EXTRA t
%endmacro

OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k3,    3, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k4,    4, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k5,    5, 0
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k3, 3, 1
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k4, 4, 1
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_s3_k5, 5, 1
