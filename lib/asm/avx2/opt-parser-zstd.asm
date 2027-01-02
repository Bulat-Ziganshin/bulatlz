; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-parser-zstd.asm - AVX2 Optimal Parser (Zstd, 2-state DP)
;
; Target: x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT, tuned for AMD Zen 3),
;         Win64 & SysV via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_parser_zstd_k3_avx2  (K = 3 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k4_avx2  (K = 4 inline matches per position)
;   bulatlz_asm_opt_parser_zstd_k5_avx2  (K = 5 inline matches per position)
;
; Algorithm (2-state DP: dp_M in YMM + dp_L/litlen in GPRs, Variant 3 inline K):
;   - Consumes Pass 2 SoA match arrays (match_cur, match_pos, match_len) directly
;     with zero intermediate Fill buffer and zero repacking.
;   - Short matches (len <= 34) take the branchless K-inline path: matches from
;     subsequent positions are masked out via len -> 0 -> inv_M_zstd[0], and
;     match_idx advances to the first match of the next position.
;   - Long matches (34 < len <= 258) belonging to cur_pos are clamped to 258:
;     they still feed the short 3..34 window via inv_M_zstd[34], and call a
;     single shared per-kernel helper (.long_relax) to relax lengths 35..len
;     into the caller-owned linear buffer `long_dp[(pos + len) - long_base]`.
;     Future / sentinel matches are masked to len 0 before the > 34 check so
;     they never branch out of line. Every step injects the pending entry for
;     target pos + 34 into the 32-position window tail (each target is read
;     exactly once, so consumed slots need no clear).
;   - Rare >K matches on a single position branch to cold .slow_* loop.
;   - Exact branchless RFC 8878 offset code (no repcodes) via 3 instructions:
;     `sub dist + add 3 + lzcnt64` indexing reversed `of_prices_lz[64]`.
;   - Uses vpor + vpminuw with a single 1376-byte inv_M_zstd[-8..34] mask table
;     covering all 32 direct Zstd match lengths 3..34 (ML_Code 0..31, 0 extra bits).
;   - 32-position Modulo-2 interleaved dp_M window in m0..m3 covers [pos+2..pos+33]
;     packing `(cost << 8) | (len - 3)`, with a 2-position delay slot in [rsp+40/44]
;     breaking the YMM recurrence to `pos -> pos + 3`.
;   - Scalar 2-state literal track (dp_L in r5, litlen in r6 clamped to 128) handles
;     arbitrary negative diff_ll[litlen] natively and exact free trailing literals.
;   - Writes 2-byte best_flags[pos] = (dp_M & 0xFF) | (match_from_lit << 8) | (from_M << 9).
;   - 2x-unrolled hot loop (zero vmovdqa swaps) with exact min_true renormalization
;     every OPT_ZSTD_RENORM_CHUNK (512) positions preserving uint32_t headroom
;     and dp_L >= ll_prices[litlen]; pending long entries in the 224-target live
;     window [next_pos + 34 .. next_pos + 257] participate in both min and renorm.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32

ALIGN 32
w_even:     times 8 dw 256, 0
w_odd:      times 8 dw 0, 256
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

; Inverted 16-lane tail masks for masked long relaxation (16 rows x 64 B):
; row r has 0x00000000 for lanes < r (valid) and 0xFFFFFFFF for lanes >= r (keep old).
ALIGN 32
long_tail_masks:
%assign _r 0
%rep 16
    %assign _lane 0
    %rep 16
        %if _lane < _r
            dd 0x00000000
        %else
            dd 0xFFFFFFFF
        %endif
        %assign _lane _lane + 1
    %endrep
    %assign _r _r + 1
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
;   r5  = dp_L (uint32_t, rel_cost << 8, includes ll_prices[litlen])
;   r6  = litlen (uint32_t zero-extended, clamped to [0 .. 128])
;   r7  = match_cur (const uint32_t*)
;   r8  = match_pos (const uint32_t*)
;   r9  = match_len (const uint32_t*)
;   r10 = prices (const OptParserZstdPrices*)
;   r11 = &inv_M_zstd_0 (base of inv_M_zstd[0], with inv_M_zstd[-8] at -256)
;   r12 = 0 (constant for cmovae; borrowed by .long_relax and restored)
;   r13 = 34 (OPT_ZSTD_MAX_LEN constant for cmp; borrowed by .long_relax and restored)
;   r14 = best_flags - (pos_start + 1) in uint16_t units (addresses [r14 + r0*2])
;
; YMMs:
;   m0..m3  = dp_e0, dp_o0, dp_e1, dp_o1 covering dp_M[pos+2 .. pos+33]
;   m4..m7  = v_ml_e0, v_ml_o0, v_ml_e1, v_ml_o1
;   m8      = w_even ([256, 0, ...])
;   m9      = w_odd  ([0, 256, ...])
;   m10     = inf_mask (0x1FFFFFFF)
;   m11     = inf_tail (0xFFFFFFFF; temporarily used for injected long value / masks)
;   m12     = d16_0 (lengths 3..10 | 19..26) / scratch in DP
;   m13     = d16_1 (lengths 11..18 | 27..34) / scratch in DP
;   m14,m15 = scratch (m14 holds v_base broadcast inside DP step)
;
; Local stack slots (`-80`, 16-byte aligned; add +8 inside .long_relax after call):
;   [rsp +  0] = ctx (OptParserZstdCtx*)
;   [rsp +  8] = total_end_p1 (pos_end + 1, uint64_t)
;   [rsp + 16] = chunk_end_p1 (min(cur + 512, pos_end) + 1, uint64_t)
;   [rsp + 24] = chunk_even_p1 (inner 2x loop limit, uint64_t)
;   [rsp + 32] = src - 1 (const uint8_t*)
;   [rsp + 40] = dp_M_even (uint32_t delay slot for even steps)
;   [rsp + 44] = dp_M_odd  (uint32_t delay slot for odd steps)
;   [rsp + 48] = long_ptr_adj = long_dp - 4*long_base (uint64_t linear-buffer base)
;   [rsp + 56] = long-relax target pointer scratch
;   [rsp + 60] = long-relax scalar base scratch
;   [rsp + 64] = long-relax saved out_cur (uint32_t scratch)
;   [rsp + 68] = long-relax tail count scratch
; =============================================================================

; Single inline match slot %2 (0 .. K-1) for step %1 (0, 1, t):
;   - Reads match_cur/match_pos/match_len at [base + r1*4 + %2*4].
;   - Masks future/sentinel matches to len = 0 BEFORE the > 34 check so lookahead
;     matches from subsequent positions never branch to .long_*.
;   - Advances r2 via `adc r2, 0` when match_cur == cur_pos.
;   - Short path (len <= 34): branchless d16 update.
;   - Long path (cur_pos match with len > 34): stub calls shared .long_relax.
%macro OPT_ZSTD_MATCH_SLOT 2
    mov     r3d, dword [r7 + r1*4 + (%2)*4]         ; out_cur[idx + i]
    mov     r4d, dword [r9 + r1*4 + (%2)*4]         ; out_len[idx + i]
    cmp     r3d, r0d                                ; CF=1 <=> out_cur == cur_pos
    cmovae  r4d, r12d                               ; mask future/sentinel match -> len = 0 (keeps CF)
    adc     r2, 0                                   ; advance next_idx if match belongs to cur_pos
    cmp     r4d, r13d                               ; > 34? (never true for future/sentinel)
    ja      .long_%1_%2
.short_%1_%2:
    shl     r4d, 5                                  ; len * 32 -> byte offset into inv_M_zstd

    sub     r3d, dword [r8 + r1*4 + (%2)*4]         ; dist = out_cur - out_match (>= 1), zero-extends r3
    add     r3, 3                                   ; off_base = (uint64_t)dist + 3 (>= 4)
    lzcnt   r3, r3                                  ; lz in [31..61] (same src/dst avoids false dep)

    vpbroadcastw m14, word [r10 + r3*2]             ; of_prices_lz[lz]
%if (%2) == 0
    vpor    m12, m14, [r11 + r4]                    ; d16_0 = of_price | inv_M_zstd[len]
    vpor    m13, m14, [r11 + r4 - 256]              ; d16_1 = of_price | inv_M_zstd[len - 8]
%else
    vpor    m15, m14, [r11 + r4]
    vpminuw m12, m12, m15                           ; d16_0 = min(d16_0, masked)
    vpor    m15, m14, [r11 + r4 - 256]
    vpminuw m13, m13, m15                           ; d16_1 = min(d16_1, masked)
%endif
%endmacro

; Full single-position 2-state step (inline K matches + >K check + scalar dp_L + Modulo-2 dp_M):
;   %1 = label suffix (0, 1, t)
;   %2 = K (3, 4, 5)
;   %3, %4, %5, %6 = numeric YMM indices for (dp_e0, dp_o0, dp_e1, dp_o1)
;   %7 = stack offset of current dp_M delay slot (40 for even, 44 for odd)
; On exit: new (dp_e0, dp_o0, dp_e1, dp_o1) live in (m%4, m%3, m%6, m%5) and r0d += 1.
%macro OPT_ZSTD_DP_STEP 7
    mov     r2, r1                                  ; next_idx = match_idx
    OPT_ZSTD_MATCH_SLOT %1, 0
    OPT_ZSTD_MATCH_SLOT %1, 1
    OPT_ZSTD_MATCH_SLOT %1, 2
%if %2 >= 4
    OPT_ZSTD_MATCH_SLOT %1, 3
%endif
%if %2 >= 5
    OPT_ZSTD_MATCH_SLOT %1, 4
%endif
    cmp     dword [r7 + r1*4 + (%2)*4], r0d         ; >K matches at cur_pos?
    jb      .slow_%1
.after_%1:
    mov     r1, r2                                  ; match_idx = next_idx (r2 is now free)

    ; First half (lengths 3..10 | 19..26): unpack d16_0 -> c_e0 (m15), c_o0 (m12)
    vpmaddwd m15, m12, m8                           ; even words << 8 (INF16 -> -256)
    vpmaddwd m12, m12, m9                           ; odd words  << 8
    vpand    m15, m15, m10                          ; INF16 -> 0x1FFFFF00
    vpand    m12, m12, m10
    vpaddd   m15, m15, m4                           ; c_e0 = ((of + ml) << 8) | (len - 3)
    vpaddd   m12, m12, m5                           ; c_o0

    ; 1. Load dp_M_raw[pos] from 2-pos delay slot, save dp_M_raw[pos + 2] from xm%3
    mov     r4d, dword [rsp + (%7)]                 ; dp_M_raw[pos]
    vmovd   dword [rsp + (%7)], xm%3                ; save dp_M_raw[pos + 2] for pos + 2
    mov     r3d, r4d
    and     r3d, -256                               ; r3d = dp_M_cost[pos] (low 8 bits cleared)
    and     r4d, 255                                ; r4d = best_match_len - 3, bits 0..7

    ; 2. Match base cost at pos: v_base = min(dp_M_cost + ll[0], dp_L), bit 8 = match_from_lit
    mov     r2d, r3d
    add     r2d, dword [r10 + OptParserZstdPrices.ll_prices + 0] ; base_M = dp_M_cost + (ll[0] << 8)
    cmp     r5d, r2d                                ; CF=1 <=> dp_L < base_M (match_from_lit)
    cmovb   r2d, r5d                                ; r2d = v_base = min(base_M, dp_L)
    vmovd   xm14, r2d
    vpbroadcastd m14, xm14                          ; m14 = v_base
    sbb     r2d, r2d                                ; -1 if match_from_lit, else 0 (uses CF from cmp)
    and     r2d, 0x100                              ; bit 8 = match_from_lit << 8
    or      r4d, r2d

    ; 3. Scalar 2-state literal track update: dp_L[pos + 1], litlen, bit 9 = from_M
    add     r3d, dword [r10 + OptParserZstdPrices.ll_prices + 4] ; cand_new = dp_M_cost + (ll[1] << 8)
    add     r5d, dword [r10 + OptParserZstdPrices.diff_ll + r6*4] ; cand_ext = dp_L + (diff_ll[litlen] << 8)
    lea     r2d, [r6 + 1]                           ; next_ll = litlen + 1 (1..129)
    cmp     r2d, OPT_ZSTD_MAX_LL
    cmova   r2d, r6d                                ; clamp next_ll <= 128
    cmp     r3d, r5d                                ; CF=1 <=> cand_new < cand_ext (from_M)
    cmovb   r5d, r3d                                ; min(cand_new, cand_ext)
    mov     r6d, 1                                  ; tentative litlen = 1 (mov preserves CF)
    cmovae  r6d, r2d                                ; if !from_M -> litlen = next_ll (preserves CF)
    sbb     r2d, r2d                                ; -1 if from_M, else 0
    and     r2d, 0x200                              ; bit 9 = from_M << 9
    or      r4d, r2d                                ; r4d = full best_flags[pos]
    mov     word [r14 + r0*2], r4w                  ; store 16-bit best_flags[pos]

    ; Add literal byte price to dp_L[pos + 1]
    mov     r2,  [rsp + 32]                         ; src - 1
    movzx   r2d, byte [r2 + r0]                     ; src[pos]
    add     r5d, dword [r10 + OptParserZstdPrices.lit_prices + r2*4] ; dp_L[pos + 1]

    ; 4. Relax first half and shift dp_M window left by 1 position
    vpaddd     m15, m14, m15                        ; cand_e0 (lengths 3,5,7,9 | 19,21,23,25)
    vpminud    m%4, m%4, m15                        ; new_dp_e0 -> dp_o0 reg
    vpalignr   m15, m%5, m%3, 4                     ; sh_o0 = alignr(dp_e1, dp_e0, 4)
    mov        r2, [rsp + 48]                       ; long_ptr_adj = long_dp - 4*long_base
    vmovd      xm11, dword [r2 + r0*4 + 132]        ; lane 0 = pending long value at pos + 34
    vperm2i128 m%3, m%3, m11, 0x21                  ; t1 = [dp_e0.hi | injected]
    vpalignr   m%5, m%3, m%5, 4                     ; sh_o1 = alignr(t1, dp_e1, 4) -> dp_e1 reg
    vpaddd     m12, m14, m12                        ; cand_o0 (lengths 4,6,8,10 | 20,22,24,26)
    vpminud    m%3, m15, m12                        ; new_dp_o0 -> dp_e0 reg

    ; 5. Second half (lengths 11..18 | 27..34): unpack d16_1 -> c_e1 (m15), c_o1 (m13)
    vpmaddwd m15, m13, m8                           ; even words << 8
    vpmaddwd m13, m13, m9                           ; odd words  << 8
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
;   %2 = stack offset of current dp_M delay slot (40 for even, 44 for odd)
%macro OPT_ZSTD_SLOW_EXTRA 2
ALIGN 16
.slow_%1:
%%slp:
    mov     r3d, dword [r7 + r2*4]                  ; out_cur[r2] (== cur_pos)
    mov     r4d, dword [r9 + r2*4]                  ; out_len[r2]
    cmp     r4d, r13d                               ; > 34?
    ja      .long_slow_%1
.slow_cont_%1:
    shl     r4d, 5                                  ; len * 32

    sub     r3d, dword [r8 + r2*4]                  ; dist = out_cur - out_match (>= 1)
    add     r3, 3
    lzcnt   r3, r3

    vpbroadcastw m14, word [r10 + r3*2]
    vpor    m15, m14, [r11 + r4]
    vpminuw m12, m12, m15
    vpor    m15, m14, [r11 + r4 - 256]
    vpminuw m13, m13, m15

    inc     r2
    cmp     dword [r7 + r2*4], r0d                  ; more matches at cur_pos?
    jb      %%slp
    jmp     .after_%1
.long_slow_%1:
    mov     r12d, dword [r8 + r2*4]                 ; match_pos
    mov     r13d, dword [rsp + (%2)]                ; dp_M_raw[cur_pos]
    call    .long_relax
    jmp     .slow_cont_%1
%endmacro

; Renormalize all active states (dp_M[pos..pos+33], dp_L and pending long-buffer window)
; by aligned min_true & ~255 and accumulate (min_true >> 8) into ctx->cost_base.
; Preserves dp_L >= ll_prices[litlen], all INF32 sentinels and low 8-bit tags.
; Clobbers m12, m14, m15, r2, r3, r4.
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
    sub          r2d, dword [r10 + OptParserZstdPrices.ll_prices + r6*4]
    cmp          r2d, r3d
    cmovb        r3d, r2d                           ; r3d = min_true over active states

    ; Pending long entries at targets [pos_next + 34 .. pos_next + 257] are part
    ; of the DP frontier (224 entries = 28 YMM vectors, linear buffer).
    vmovd        xm14, r3d
    vpbroadcastd m14, xm14
    mov          r2, [rsp + 48]                     ; long_ptr_adj
    lea          r4, [r0 + 33]                      ; next injection target = pos + 34
    lea          r2, [r2 + r4*4]
    mov          r4d, 28
%%pend_min:
    vpminud      m14, m14, [r2]
    add          r2, 32
    dec          r4d
    jnz          %%pend_min
    vextracti128 xm15, m14, 1
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0x4E
    vpminud      xm14, xm14, xm15
    vpshufd      xm15, xm14, 0xB1
    vpminud      xm14, xm14, xm15
    vmovd        r2d, xm14
    cmp          r2d, r3d
    cmovb        r3d, r2d                           ; r3d = min_true incl. pending long entries

    and          r3d, -256                          ; min_aligned = min_true & ~255
    mov          r2d, r3d
    shr          r2d, OPT_ZSTD_LEN_BITS
    mov          r4, [rsp + 0]                      ; ctx
    add          qword [r4 + OptParserZstdCtx.cost_base], r2

    sub          dword [rsp + 40], r3d
    sub          dword [rsp + 44], r3d
    sub          r5d, r3d

    vmovd        xm14, r3d
    vpbroadcastd m14, xm14
    vmovdqa      m11, [rel inf_tail]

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

    ; Renormalize the 224 live pending long entries (28 YMM vectors) when min_aligned != 0.
    test         r3d, r3d
    jz           %%skip_pend_renorm
    mov          r2, [rsp + 48]                     ; long_ptr_adj
    lea          r4, [r0 + 33]                      ; next injection target = pos + 34
    lea          r2, [r2 + r4*4]
    mov          r4d, 28
%%pend_renorm:
    vmovdqu      m15, [r2]
    vpcmpeqd     m12, m15, m11
    vpandn       m12, m12, m14
    vpsubd       m15, m15, m12
    vmovdqu      [r2], m15
    add          r2, 32
    dec          r4d
    jnz          %%pend_renorm
%%skip_pend_renorm:
%endmacro

; Tiny out-of-line stub for inline slot (step suffix %1, slot %2, delay slot offset %3).
%macro OPT_ZSTD_SLOT_LONG 3
.long_%1_%2:
    mov     r12d, dword [r8 + r1*4 + (%2)*4]        ; match_pos
    mov     r13d, dword [rsp + (%3)]                ; dp_M_raw[cur_pos]
    call    .long_relax
    jmp     .short_%1_%2
%endmacro

; Single shared per-kernel long-match relaxation helper (called via intra-function `call`).
; Note: `call` decrements rsp by 8, so main stack slots are at +8 inside this helper.
; Input:  r3d = out_cur, r4d = raw match len (> 34), r12d = match_pos, r13d = dp_M_raw[cur_pos].
; Output: r3d = out_cur, r4d = 34 (feed short window as len 34), r12 = 0, r13 = 34.
; Preserves r0..r2, r5..r11, r14, m0..m10, m12..m13 (clobbers m11, m14, m15).
%macro OPT_ZSTD_LONG_RELAX_HELPER 0
ALIGN 16
.long_relax:
    mov     dword [rsp + 72], r3d                   ; save out_cur (main rsp+64)
    cmp     r4d, OPT_ZSTD_MAX_MATCH_LEN
    jbe     %%len_ok
    mov     r4d, OPT_ZSTD_MAX_MATCH_LEN             ; clamp len <= 258
%%len_ok:
    sub     r3d, r12d                               ; dist = out_cur - match_pos (>= 1)
    add     r3, 3
    lzcnt   r3, r3
    movzx   r3d, word [r10 + r3*2]                  ; of_prices_lz[lz]
    shl     r3d, OPT_ZSTD_LEN_BITS

    ; Compute v_base = min(dp_M_cost[cur_pos] + ll_prices[0], dp_L[cur_pos]).
    and     r13d, -256
    add     r13d, dword [r10 + OptParserZstdPrices.ll_prices + 0]
    cmp     r5d, r13d
    cmovb   r13d, r5d                               ; v_base
    add     r13d, r3d                               ; base = v_base + (of_price << 8)
    mov     dword [rsp + 68], r13d                  ; base scalar (main rsp+60)

; n = len - 34 entries (lengths 35..len), linear target pos+35 = (pos+1)+34.
    sub     r4d, OPT_ZSTD_MAX_LEN
    mov     r3, [rsp + 56]                          ; long_ptr_adj (main rsp+48)
    lea     r12, [r0 + 34]                          ; target position = pos + 35
    lea     r3, [r3 + r12*4]                        ; long buffer target pointer
    lea     r12, [r10 + OptParserZstdPrices.ml_long_packed]
    vpbroadcastd m14, dword [rsp + 68]

    mov     r13d, r4d
    and     r4d, 15                                 ; tail entries (0..15)
    mov     dword [rsp + 68], r4d                   ; stash tail count (base slot reused)
    shr     r13d, 4                                 ; full 16-entry chunks
    test    r13d, r13d
    jz      %%tail_check
%%vec16_body:
    vmovdqu m15, [r12]                              ; (ml_price << 8) | (len - 3)
    vmovdqu m11, [r12 + 32]
    vpaddd  m15, m15, m14
    vpaddd  m11, m11, m14
    vpminud m15, m15, [r3]
    vpminud m11, m11, [r3 + 32]
    vmovdqu [r3], m15
    vmovdqu [r3 + 32], m11
    add     r12, 64
    add     r3, 64
    dec     r13d
    jnz     %%vec16_body
%%tail_check:
    mov     r4d, dword [rsp + 68]                   ; tail entries (0..15)
    test    r4d, r4d
    jz      %%relax_done
    shl     r4d, 6
    lea     r13, [rel long_tail_masks]
    add     r13, r4
    vmovdqu m15, [r12]
    vpaddd  m15, m15, m14
    vmovdqu m11, [r13]
    vpor    m15, m15, m11
    vpminud m15, m15, [r3]
    vmovdqu [r3], m15
    vmovdqu m15, [r12 + 32]
    vpaddd  m15, m15, m14
    vmovdqu m11, [r13 + 32]
    vpor    m15, m15, m11
    vpminud m15, m15, [r3 + 32]
    vmovdqu [r3 + 32], m15
%%relax_done:
    xor     r12d, r12d                              ; restore const 0
    mov     r13d, OPT_ZSTD_MAX_LEN                  ; restore const 34
    mov     r4d, OPT_ZSTD_MAX_LEN                   ; feed short window as len 34
    mov     r3d, dword [rsp + 72]                   ; restore out_cur
    ret
%endmacro

; =============================================================================
; Exported kernel generator: OPT_PARSER_ZSTD_FUNC <name>, <K>
; =============================================================================
%macro OPT_PARSER_ZSTD_FUNC 2
cglobal %1, 1, 15, 16, -80, ctx
    mov     r1d, dword [r0 + OptParserZstdCtx.pos_start]
    mov     r2d, dword [r0 + OptParserZstdCtx.pos_end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 0], r0                           ; save ctx
    lea     r3, [r2 + 1]                            ; total_end_p1 = pos_end + 1 (64-bit)
    mov     [rsp + 8], r3

    mov     r3,  [r0 + OptParserZstdCtx.src]
    dec     r3                                      ; src - 1 so [src_m1 + r0] == src[pos]
    mov     [rsp + 32], r3
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_cur]
    mov     dword [rsp + 40], r3d                   ; dp_M_even = dp_M[pos]
    mov     r3d, dword [r0 + OptParserZstdCtx.dp_M_p1]
    mov     dword [rsp + 44], r3d                   ; dp_M_odd  = dp_M[pos + 1]
    mov     r3,  [r0 + OptParserZstdCtx.long_dp]
    mov     r4d, dword [r0 + OptParserZstdCtx.long_base]
    shl     r4, 2
    sub     r3, r4
    mov     qword [rsp + 48], r3                    ; long_dp - 4*long_base (linear buffer)

    mov     r5d, dword [r0 + OptParserZstdCtx.dp_L]
    mov     r6d, dword [r0 + OptParserZstdCtx.litlen]
    mov     r7,  [r0 + OptParserZstdCtx.match_cur]
    mov     r8,  [r0 + OptParserZstdCtx.match_pos]
    mov     r9,  [r0 + OptParserZstdCtx.match_len]
    mov     r10, [r0 + OptParserZstdCtx.prices]
    lea     r11, [rel inv_M_zstd_0]
    xor     r12d, r12d                              ; const 0
    mov     r13d, OPT_ZSTD_MAX_LEN                  ; const 34
    mov     r14, [r0 + OptParserZstdCtx.best_flags]
    lea     r3, [r1 + 1]                            ; pos_start + 1
    shl     r3, 1                                   ; uint16_t entry size
    sub     r14, r3                                 ; best_flags - (pos_start + 1) in entries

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
    lea     r3, [r0 + OPT_ZSTD_RENORM_CHUNK]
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
    OPT_ZSTD_DP_STEP 0, %2, 0, 1, 2, 3, 40
    OPT_ZSTD_DP_STEP 1, %2, 1, 0, 3, 2, 44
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
    OPT_ZSTD_DP_STEP t, %2, 0, 1, 2, 3, 40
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
    ;   cost_base + min(dp_M_cur >> 8, (dp_L - ll_prices[litlen]) >> 8)
    sub     r5d, dword [r10 + OptParserZstdPrices.ll_prices + r6*4]
    shr     r2d, OPT_ZSTD_LEN_BITS
    shr     r5d, OPT_ZSTD_LEN_BITS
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
    shr     r2d, OPT_ZSTD_LEN_BITS
    shr     r3d, OPT_ZSTD_LEN_BITS
    cmp     r3d, r2d
    cmovb   r2d, r3d
    mov     eax, r2d
    add     rax, qword [r0 + OptParserZstdCtx.cost_base]
    RET

    OPT_ZSTD_SLOW_EXTRA 0, 40
    OPT_ZSTD_SLOW_EXTRA 1, 44
    OPT_ZSTD_SLOW_EXTRA t, 40

    OPT_ZSTD_SLOT_LONG 0, 0, 40
    OPT_ZSTD_SLOT_LONG 0, 1, 40
    OPT_ZSTD_SLOT_LONG 0, 2, 40
    OPT_ZSTD_SLOT_LONG 1, 0, 44
    OPT_ZSTD_SLOT_LONG 1, 1, 44
    OPT_ZSTD_SLOT_LONG 1, 2, 44
    OPT_ZSTD_SLOT_LONG t, 0, 40
    OPT_ZSTD_SLOT_LONG t, 1, 40
    OPT_ZSTD_SLOT_LONG t, 2, 40
%if %2 >= 4
    OPT_ZSTD_SLOT_LONG 0, 3, 40
    OPT_ZSTD_SLOT_LONG 1, 3, 44
    OPT_ZSTD_SLOT_LONG t, 3, 40
%endif
%if %2 >= 5
    OPT_ZSTD_SLOT_LONG 0, 4, 40
    OPT_ZSTD_SLOT_LONG 1, 4, 44
    OPT_ZSTD_SLOT_LONG t, 4, 40
%endif

    OPT_ZSTD_LONG_RELAX_HELPER
%endmacro

OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k3, 3
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k4, 4
OPT_PARSER_ZSTD_FUNC opt_parser_zstd_k5, 5
