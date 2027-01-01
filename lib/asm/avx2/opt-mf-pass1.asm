; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-mf-pass1.asm - AVX2 Pass 1 2D Hash-Table Match Finders
;
; Target: x86-64-v3 (AVX2 + BMI1/BMI2, tuned for AMD Zen 3), Win64 & SysV via x86inc.asm.
; Exported symbols:
;   N=5, hbuf (unsigned 4 GiB window filter):
;     bulatlz_asm_opt_mf_pass1_l5_w8_avx2               (W=8,  64B row,  D=64, 2x unroll)
;     bulatlz_asm_opt_mf_pass1_l5_w16_avx2              (W=16, 128B row, D=64, 2x unroll)
;     bulatlz_asm_opt_mf_pass1_l5_w32_avx2              (W=32, 256B row, D=32, 1x unroll)
;   N=4, D=2 (GPR-buffered prefetch, no hbuf, signed 2 GiB vpcmpgtd filter):
;     bulatlz_asm_opt_mf_pass1_l4_w8_avx2               (W=8,  64B row,  3x unroll)
;     bulatlz_asm_opt_mf_pass1_l4_w16_avx2              (W=16, 128B row, 3x unroll)
;     bulatlz_asm_opt_mf_pass1_l4_w32_avx2              (W=32, 256B row, 1x unroll)
;
; Assemble from project root:
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-pass1.asm -o opt-mf-pass1.obj
;
; Algorithm:
;   - N=5 kernels hash 5 bytes (offsets 0..4) via 64-bit load * HASH5_K64 and store
;     4-byte tags from offsets 4..7, prefetching PASS1_PREFETCH_DIST ahead via hbuf.
;   - N=4 kernels hash 4 bytes (offsets 0..3) via 3-operand 32-bit imul * HASH4_K32
;     and store 4-byte tags from offsets 3..6, prefetching D=2 ahead in 3 rotating GPRs.
;   - Computes branchless Pareto frontier per row via x|(-x) sign-bit propagation,
;     byte-plane transpose, and SWAR lowest-zero/carry-safe mask extraction.
;   - Rejects empty slots (pos == 0) and out-of-dictionary slots (cur - pos >= dictsize).
;   - Emits selected (matchpos, curpos) pairs into SoA candidate buffer and shifts
;     the row by 1 element via vperm2i128 + vpalignr.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32
tr_ctl:  db 0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15, 0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15
il_idx:  dd 0,4,1,5,2,6,3,7
ones:    dd 1,1,1,1,1,1,1,1

SECTION .text

INIT_YMM avx2

; =============================================================================
; Common epilogue macro
; =============================================================================
%macro P1_FINISH 0
    mov     r6, [rsp + 0]
    mov     dword [r6 + Pass1Ctx.cur], r0d
    sub     r10, [r6 + Pass1Ctx.cand]
    shr     r10, 2
    mov     dword [r6 + Pass1Ctx.ncand], r10d
    mov     rax, r10
%endmacro

; =============================================================================
; N = 5, hbuf (PASS1_PREFETCH_DIST prefetch, 2x unroll, unsigned window filter)
;
; Shared GPR allocation (15 GPRs: r0..r14):
;   r0  = ctx on entry -> cur (uint32_t, zero-extended)
;   r1  = temp (SWAR edx / warm-up index)
;   r2  = lut (const uint8_t*)
;   r3  = temp (SWAR r9)
;   r4  = row qword offset (scaled by *8 in table addressing -> up to 32 GiB)
;   r5  = lookahead prefetch qword offset
;   r6  = temp (rax/eax; r6b = al)
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = hbuf - start*4
;   r10 = cand_ptr (uint32_t* write cursor)
;   r11 = HASH5_K64
;   r12 = hash shift (64 - HB - log2(W))
;   r13 = W=8: cand_limit | W=16: 0x0001000100010001
;   r14 = W=8: end_even   | W=16: 0xFFFF000000000000
;
; Local stack slots (32 bytes allocated via negative stack_size `-32`):
;   [rsp +  0] = ctx (Pass1Ctx*)
;   [rsp +  8] = cand_limit (uint32_t*)
;   [rsp + 16] = end_even (uint64_t)
;   [rsp + 24] = end (uint64_t, zero-extended)
; =============================================================================

; Common setup for N=5 (hbuf) kernels:
;   %1 = W (8 or 16), %2 = row qwords (8 or 16; row bytes = %2 * 8)
%macro P1_L5_SETUP 2
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r6d, dword [r0 + Pass1Ctx.end]
    cmp     r1d, r6d
    jae     .empty

    mov     [rsp + 0], r0
    mov     [rsp + 24], r6                          ; end (zero-extended)
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r9,  [r0 + Pass1Ctx.hbuf]
    mov     r10, [r0 + Pass1Ctx.cand]
    mov     r2,  [r0 + Pass1Ctx.lut]
    mov     r12d, dword [r0 + Pass1Ctx.shift]
%if %1 == 8
    vpbroadcastd m12, dword [r0 + Pass1Ctx.dictsize]
%else
    vpbroadcastd m13, dword [r0 + Pass1Ctx.dictsize]
%endif

    ; Compute end_even = start + ((end - start) & -2) for 2x-unrolled main loop
    sub     r6d, r1d
    and     r6d, -2
    add     r6d, r1d
    mov     [rsp + 16], r6                          ; end_even

    ; Compute cand_limit = cand + (cap - 2*W) * 4
    mov     r6d, dword [r0 + Pass1Ctx.cap]
    sub     r6d, 2*%1
    lea     r6, [r10 + r6*4]
    mov     [rsp + 8], r6                           ; cand_limit

    mov     r11, HASH5_K64
    mov     r0d, r1d                                ; r0 = cur (zero-extended)
    lea     r6, [r0*4]
    sub     r9, r6                                  ; [r9 + p*4] == hbuf[p - start]

    ; Load vector constants
%if %1 == 8
    vmovdqa m8,  [rel tr_ctl]
    vmovdqa m7,  [rel il_idx]
    vmovdqa m10, [rel ones]
    vpxor   xm9, xm9, xm9
    vmovd   xm11, r0d
    vpbroadcastd m11, xm11                          ; m11 = broadcast(cur)
%else
    vmovdqa m9,  [rel tr_ctl]
    vmovdqa m11, [rel ones]
    vpxor   xm10, xm10, xm10
    vmovd   xm12, r0d
    vpbroadcastd m12, xm12                          ; m12 = broadcast(cur)
%endif

    ; Warm-up: compute hashes and prefetch rows for cur .. cur + PASS1_PREFETCH_DIST - 1
    xor     r1d, r1d
%%pre:
    lea     r6, [r0 + r1]
    mov     r5, r11
    imul    r5, qword [r8 + r6]
    shrx    r5, r5, r12
    and     r5d, -%2
    mov     dword [r9 + r6*4], r5d
    prefetcht0 [r7 + r5*8]
%if %2 == 16
    prefetcht0 [r7 + r5*8 + 64]
%endif
    inc     r1d
    cmp     r1d, PASS1_PREFETCH_DIST
    jb      %%pre
%endmacro

; -----------------------------------------------------------------------------
; Shared W = 8 work macro (%1 = tag_off, %2 = is_l4, %3 = step_idx, %4 = row_reg64)
; -----------------------------------------------------------------------------
%macro P1_W8_WORK 4
    vmovdqa m0, [r7 + %4*8]                         ; pos[0..7]
    vmovdqa m1, [r7 + %4*8 + 32]                    ; data[0..7]
    vpbroadcastd m2, dword [r8 + r0 + %1 + %3]      ; current tag bytes (4..7 or 3..6)
    vpxor   m3, m1, m2                              ; x = data ^ cur
    vpsubd  m4, m9, m3
    vpor    m3, m3, m4                              ; x | -x: byte j sign = mismatch in bytes 0..j
%if %2 == 0
    vpmaxud m5, m11, m12                            ; max_u(cur, dictsize)
    vpsubd  m5, m5, m12                             ; min_pos = sat_sub_u32(cur, dictsize)
    vpminud m4, m0, m5                              ; min_u(pos[0..7], min_pos)
    vpcmpeqd m4, m4, m0                             ; 0xFFFFFFFF <=> pos[0..7] <= min_pos (empty or out-of-dict)
%else
    vpcmpgtd m4, m6, m0                             ; 0xFFFFFFFF <=> pos[0..7] < min_pos_plus1 (<= min_pos)
%endif
    vpor    m3, m3, m4                              ; force L=0 for empty / out-of-dict lanes
    vpshufb m3, m3, m8                              ; 4x4 byte transpose in each 128-bit lane
    vpermd  m3, m7, m3                              ; -> 4 planes x 8 elements
    vpmovmskb r6d, m3                               ; N: byte j = {e : L_e <= j}
    lea     r1d, [r6 + 0x01010101]                  ; per byte: lowest zero of N_j
    rorx    r3d, r6d, 8                             ; byte j <- N_{j+1}
    and     r1d, r3d
    or      r1d, 0xFF000000                         ; byte 3 passes all L == 4 elements
    andn    r6d, r6d, r1d                           ; H: disjoint bytes per length
    imul    r6d, r6d, 0x01010101                    ; horizontal sum of disjoint bytes
    shr     r6d, 24                                 ; F = 8-bit selection mask
    vpmovzxbd m4, qword [r2 + r6*8]
    vpermd  m4, m4, m0                              ; compress selected positions
    vmovdqu [r10], m4                               ; cand_match[n..]
    vmovdqu [r10 + CAND_CUR_OFF], m11               ; cand_cur[n..]
    add     r10, qword [r2 + 2048 + r6*8]           ; n += popcnt(F)
    vperm2i128 m5, m0, m11, 0x02                    ; [cur..cur | pos[0..3]]
    vpalignr   m5, m0, m5, 12                       ; [cur, pos[0..2] | pos[3..6]]
    vmovdqa [r7 + %4*8], m5
    vperm2i128 m3, m1, m2, 0x02                     ; [cd..cd | data[0..3]]
    vpalignr   m1, m1, m3, 12                       ; [cd, data[0..2] | data[3..6]]
    vmovdqa [r7 + %4*8 + 32], m1
    vpaddd  m11, m11, m10                           ; cur += 1
%if %2 == 1
    vpaddd  m6, m6, m12                             ; min_pos_plus1 += min_pos_step (0 or 1)
%endif
%endmacro

; -----------------------------------------------------------------------------
; Pass 1, N = 5, W = 8 (hbuf, 2x unroll)
; -----------------------------------------------------------------------------
%macro P1_L5_W8_STEP 1          ; %1 = step_idx
    ; --- prefetch stage: position cur + PASS1_PREFETCH_DIST + %1
    mov     r5, r11
    imul    r5, qword [r8 + r0 + PASS1_PREFETCH_DIST + %1]
    shrx    r5, r5, r12
    and     r5d, -8
    mov     dword [r9 + r0*4 + 4*(PASS1_PREFETCH_DIST+%1)], r5d
    prefetcht0 [r7 + r5*8]

    ; --- work stage: position cur + %1
    mov     r4d, dword [r9 + r0*4 + 4*%1]           ; row qword offset
    P1_W8_WORK 4, 0, %1, r4
%endmacro

cglobal opt_mf_pass1_l5_w8, 1, 15, 13, -32, ctx
    P1_L5_SETUP 8, 8
    mov     r13, [rsp + 8]                          ; cand_limit
    mov     r14, [rsp + 16]                         ; end_even
    cmp     r0, r14
    jae     .tail
ALIGN 32
.loop:
    P1_L5_W8_STEP 0
    P1_L5_W8_STEP 1
    add     r0, 2
    cmp     r10, r13
    jae     .done
    cmp     r0, r14
    jb      .loop
.tail:
    cmp     r0, [rsp + 24]                          ; end
    jae     .done
    P1_L5_W8_STEP 0
    inc     r0
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; -----------------------------------------------------------------------------
; Shared W = 16 work macro (%1 = tag_off, %2 = is_l4, %3 = step_idx, %4 = row_reg64)
; -----------------------------------------------------------------------------
%macro P1_W16_WORK 4
    vmovdqa m0, [r7 + %4*8]                         ; pos[0..7]
    vmovdqa m1, [r7 + %4*8 + 32]                    ; pos[8..15]
    vmovdqa m2, [r7 + %4*8 + 64]                    ; data even elements [0,2..14]
    vmovdqa m3, [r7 + %4*8 + 96]                    ; data odd  elements [1,3..15]
    vpbroadcastd m4, dword [r8 + r0 + %1 + %3]      ; current tag bytes (4..7 or 3..6)
    vpxor   m5, m2, m4
    vpsubd  m6, m10, m5
    vpor    m5, m5, m6
    vpxor   m6, m3, m4
    vpsubd  m7, m10, m6
    vpor    m6, m6, m7
    vpshufb m5, m5, m9
    vpshufb m6, m6, m9
    vpunpcklbw m7, m5, m6                           ; p0(e0-7) p1(e0-7) | p0(e8-15) p1(e8-15)
    vpunpckhbw m5, m5, m6                           ; p2 .. p3
    vpermq  m7, m7, 0xD8                            ; p0(e0-15) | p1(e0-15)
    vpermq  m5, m5, 0xD8                            ; p2(e0-15) | p3(e0-15)
    vpmovmskb r6d, m7
    vpmovmskb r1d, m5
%if %2 == 0
    vpmaxud m7, m12, m13                            ; max_u(cur, dictsize)
    vpsubd  m7, m7, m13                             ; min_pos = sat_sub_u32(cur, dictsize)
    vpminud m5, m0, m7                              ; min_u(pos[0..7], min_pos)
    vpminud m6, m1, m7                              ; min_u(pos[8..15], min_pos)
    vpcmpeqd m5, m5, m0                             ; 0xFFFFFFFF <=> pos[0..7] <= min_pos
    vpcmpeqd m6, m6, m1                             ; 0xFFFFFFFF <=> pos[8..15] <= min_pos
%else
    vpcmpgtd m5, m8, m0                             ; 0xFFFFFFFF <=> pos[0..7] < min_pos_plus1
    vpcmpgtd m6, m8, m1                             ; 0xFFFFFFFF <=> pos[8..15] < min_pos_plus1
%endif
    shl     r1, 32
    or      r6, r1                                  ; N: 4 planes x 16 bits
    lea     r1, [r6 + r13]
    rorx    r3, r6, 16
    and     r1, r3
    or      r1, r14                                 ; plane 3 passes all L == 4 elements
    andn    r6, r6, r1
    vmovmskps r1d, m6                               ; 8-bit invalid mask for pos[8..15]
    imul    r6, r13
    vmovmskps r3d, m5                               ; 8-bit invalid mask for pos[0..7]
    shr     r6, 48                                  ; F = 16-bit selection mask
    andn    r3d, r3d, r6d                           ; low byte = F_lo & ~invalid_lo
    movzx   r3d, r3b                                ; F_lo (0..7)
    shr     r6d, 8                                  ; F_hi (8..15)
    andn    r6d, r1d, r6d                           ; F_hi &= ~invalid_hi
    vpmovzxbd m7, qword [r2 + r3*8]
    vpmovzxbd m5, qword [r2 + r6*8]
    vpermd  m7, m7, m0
    vpermd  m5, m5, m1
    mov     r1, qword [r2 + 2048 + r3*8]
    vmovdqu [r10], m7
    vmovdqu [r10 + r1], m5
    vmovdqu [r10 + CAND_CUR_OFF], m12
    vmovdqu [r10 + CAND_CUR_OFF + 32], m12
    add     r10, r1
    add     r10, qword [r2 + 2048 + r6*8]
    vperm2i128 m5, m1, m0, 0x03                     ; [pos[4..7] | pos[8..11]]
    vpalignr   m1, m1, m5, 12                       ; [pos[7], pos[8..10] | pos[11..14]]
    vperm2i128 m6, m0, m12, 0x02                    ; [cur..cur | pos[0..3]]
    vpalignr   m0, m0, m6, 12                       ; [cur, pos[0..2] | pos[3..6]]
    vmovdqa [r7 + %4*8], m0
    vmovdqa [r7 + %4*8 + 32], m1
    vperm2i128 m5, m3, m4, 0x02                     ; [cd..cd | odd[0..3]]
    vpalignr   m3, m3, m5, 12                       ; [cd, odd[0..2] | odd[3..6]]
    vmovdqa [r7 + %4*8 + 64], m3
    vmovdqa [r7 + %4*8 + 96], m2                    ; new odd = old even
    vpaddd  m12, m12, m11                           ; cur += 1
%if %2 == 1
    vpaddd  m8, m8, m13                             ; min_pos_plus1 += min_pos_step (0 or 1)
%endif
%endmacro

; -----------------------------------------------------------------------------
; Pass 1, N = 5, W = 16 (hbuf, 2x unroll)
; -----------------------------------------------------------------------------
%macro P1_L5_W16_STEP 1         ; %1 = step_idx
    ; --- prefetch stage: position cur + PASS1_PREFETCH_DIST + %1
    mov     r5, r11
    imul    r5, qword [r8 + r0 + PASS1_PREFETCH_DIST + %1]
    shrx    r5, r5, r12
    and     r5d, -16
    mov     dword [r9 + r0*4 + 4*(PASS1_PREFETCH_DIST+%1)], r5d
    prefetcht0 [r7 + r5*8]
    prefetcht0 [r7 + r5*8 + 64]

    ; --- work stage: position cur + %1
    mov     r4d, dword [r9 + r0*4 + 4*%1]
    P1_W16_WORK 4, 0, %1, r4
%endmacro

cglobal opt_mf_pass1_l5_w16, 1, 15, 14, -32, ctx
    P1_L5_SETUP 16, 16
    mov     r13, 0x0001000100010001
    mov     r14, 0xFFFF000000000000
    cmp     r0, [rsp + 16]                          ; end_even
    jae     .tail
ALIGN 32
.loop:
    P1_L5_W16_STEP 0
    P1_L5_W16_STEP 1
    add     r0, 2
    cmp     r10, [rsp + 8]                          ; cand_limit
    jae     .done
    cmp     r0, [rsp + 16]                          ; end_even
    jb      .loop
.tail:
    cmp     r0, [rsp + 24]                          ; end
    jae     .done
    P1_L5_W16_STEP 0
    inc     r0
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; =============================================================================
; N = 4, D = 2 (GPR-buffered prefetch, no hbuf, 3x unroll, signed vpcmpgtd)
;
; GPR allocation:
;   r0  = ctx on entry -> cur (uint32_t, zero-extended)
;   r1  = temp (SWAR edx / vmovmskps / cnt_bytes)
;   r2  = lut (const uint8_t*)
;   r3  = temp (SWAR r9 / vmovmskps / F_lo)
;   r4  = rotating row qword offset 0 (scaled by *8 -> up to 32 GiB)
;   r5  = rotating row qword offset 2
;   r6  = temp (rax/eax; r6b = al)
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = rotating row qword offset 1 (hbuf unused)
;   r10 = cand_ptr (uint32_t* write cursor)
;   W=8 (14 GPRs: r0..r13):
;     r11 = shift (32 - HB - 3)
;     r12 = cand_limit
;     r13 = end_unroll
;   W=16 (15 GPRs: r0..r14):
;     r11 = cand_limit (unspilled from stack)
;     r12 = shift (32 - HB - 4)
;     r13 = 0x0001000100010001
;     r14 = 0xFFFF000000000000
;
; Local stack slots (32 bytes allocated via negative stack_size `-32`):
;   [rsp +  0] = ctx (Pass1Ctx*)
;   [rsp +  8] = unused (reserved)
;   [rsp + 16] = end_unroll (W=16)
;   [rsp + 24] = eff_end (end_orig, or min_u(end, dictsize) when cur < dictsize)
; =============================================================================

; %1 = W (8 or 16)
%macro P1_L4_SETUP 1
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r6d, dword [r0 + Pass1Ctx.end]
    cmp     r1d, r6d
    jae     .empty

    mov     [rsp + 0], r0
    ; Split batch at cur == dictsize so min_pos_step is constant (0 or 1) across the entire call
    mov     r5d, dword [r0 + Pass1Ctx.dictsize]
    cmp     r1d, r5d
    jae     %%ge_dict_end
    cmp     r6d, r5d
    cmova   r6d, r5d                                ; eff_end = min_u(end, dictsize)
%%ge_dict_end:
    mov     [rsp + 24], r6                          ; eff_end (zero-extended)
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r10, [r0 + Pass1Ctx.cand]
    mov     r2,  [r0 + Pass1Ctx.lut]
%if %1 == 8
    mov     r11d, dword [r0 + Pass1Ctx.shift]
%else
    mov     r12d, dword [r0 + Pass1Ctx.shift]
%endif

    ; Compute end_unroll = (eff_end - start >= 3) ? (eff_end - 2) : start for 3x-unrolled main loop
    mov     r3d, r6d
    sub     r3d, r1d
    cmp     r3d, 3
    jae     %%have3
    mov     r6d, r1d
    jmp     %%end3_ok
%%have3:
    sub     r6d, 2
%%end3_ok:
%if %1 == 8
    mov     r13d, r6d                               ; r13 = end_unroll (zero-extended)
%else
    mov     [rsp + 16], r6                          ; end_unroll (zero-extended)
%endif

    ; Compute cand_limit = cand + (cap - 3*W) * 4
    mov     r6d, dword [r0 + Pass1Ctx.cap]
    sub     r6d, 3*%1
%if %1 == 8
    lea     r12, [r10 + r6*4]                       ; r12 = cand_limit
%else
    lea     r11, [r10 + r6*4]                       ; r11 = cand_limit
%endif

    mov     r0d, r1d                                ; r0 = cur (zero-extended)

    ; Load vector constants
%if %1 == 8
    vmovdqa m8,  [rel tr_ctl]
    vmovdqa m7,  [rel il_idx]
    vmovdqa m10, [rel ones]
    vpxor   xm9, xm9, xm9
    vmovd   xm11, r0d
    vpbroadcastd m11, xm11                          ; m11 = broadcast(cur)
%else
    vmovdqa m9,  [rel tr_ctl]
    vmovdqa m11, [rel ones]
    vpxor   xm10, xm10, xm10
    vmovd   xm12, r0d
    vpbroadcastd m12, xm12                          ; m12 = broadcast(cur)
%endif

    ; Initialize min_pos_plus1 and min_pos_step (r1d = cur, r5d = dictsize)
    cmp     r1d, r5d
    jae     %%init_ge_dict
%if %1 == 8
    vmovdqa m6, m10                                 ; min_pos_plus1 = 1
    vpxor   xm12, xm12, xm12                        ; min_pos_step  = 0
%else
    vmovdqa m8, m11                                 ; min_pos_plus1 = 1
    vpxor   xm13, xm13, xm13                        ; min_pos_step  = 0
%endif
    jmp     %%init_min_done
%%init_ge_dict:
    mov     r3d, r1d
    sub     r3d, r5d
    inc     r3d                                     ; cur - dictsize + 1 (non-negative int32 for end <= 2 GiB)
%if %1 == 8
    vmovd        xm6, r3d
    vpbroadcastd m6, xm6                            ; min_pos_plus1 = broadcast(cur - dictsize + 1)
    vmovdqa      m12, m10                           ; min_pos_step  = 1
%else
    vmovd        xm8, r3d
    vpbroadcastd m8, xm8                            ; min_pos_plus1 = broadcast(cur - dictsize + 1)
    vmovdqa      m13, m11                           ; min_pos_step  = 1
%endif
%%init_min_done:
%endmacro

; -----------------------------------------------------------------------------
; Pass 1, N = 4, W = 8 (D=2, 3x unroll)
; -----------------------------------------------------------------------------
%macro P1_L4_W8_PREF 3          ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r11d
    and     %3, -8
    prefetcht0 [r7 + %2*8]
%endmacro

%macro P1_L4_W8_HASH 3          ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32 (tail, no prefetch)
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r11d
    and     %3, -8
%endmacro

cglobal opt_mf_pass1_l4_w8, 1, 14, 13, -32, ctx
    P1_L4_SETUP 8
    P1_L4_W8_PREF 0, r4, r4d
    P1_L4_W8_PREF 1, r9, r9d
    cmp     r0, r13
    jae     .tail
ALIGN 32
.loop:
    P1_L4_W8_PREF 2, r5, r5d
    P1_W8_WORK 3, 1, 0, r4
    P1_L4_W8_PREF 3, r4, r4d
    P1_W8_WORK 3, 1, 1, r9
    P1_L4_W8_PREF 4, r9, r9d
    P1_W8_WORK 3, 1, 2, r5
    add     r0, 3
    cmp     r10, r12                                ; cand_limit
    jae     .done
    cmp     r0, r13                                 ; end_unroll
    jb      .loop
.tail:
    cmp     r0, [rsp + 24]                          ; eff_end
    jae     .done
    P1_L4_W8_HASH 0, r4, r4d
    P1_W8_WORK 3, 1, 0, r4
    inc     r0
    cmp     r10, r12                                ; cand_limit
    jae     .done
    jmp     .tail
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; -----------------------------------------------------------------------------
; Pass 1, N = 4, W = 16 (D=2, 3x unroll)
; -----------------------------------------------------------------------------
%macro P1_L4_W16_PREF 3         ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r12d
    and     %3, -16
    prefetcht0 [r7 + %2*8]
    prefetcht0 [r7 + %2*8 + 64]
%endmacro

%macro P1_L4_W16_HASH 3         ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32 (tail, no prefetch)
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r12d
    and     %3, -16
%endmacro

cglobal opt_mf_pass1_l4_w16, 1, 15, 14, -32, ctx
    P1_L4_SETUP 16
    P1_L4_W16_PREF 0, r4, r4d
    P1_L4_W16_PREF 1, r9, r9d
    mov     r13, 0x0001000100010001
    mov     r14, 0xFFFF000000000000
    cmp     r0, [rsp + 16]                          ; end_unroll
    jae     .tail
ALIGN 32
.loop:
    P1_L4_W16_PREF 2, r5, r5d
    P1_W16_WORK 3, 1, 0, r4
    P1_L4_W16_PREF 3, r4, r4d
    P1_W16_WORK 3, 1, 1, r9
    P1_L4_W16_PREF 4, r9, r9d
    P1_W16_WORK 3, 1, 2, r5
    add     r0, 3
    cmp     r10, r11                                ; cand_limit (in r11)
    jae     .done
    cmp     r0, [rsp + 16]                          ; end_unroll
    jb      .loop
.tail:
    cmp     r0, [rsp + 24]                          ; eff_end
    jae     .done
    P1_L4_W16_HASH 0, r4, r4d
    P1_W16_WORK 3, 1, 0, r4
    inc     r0
    cmp     r10, r11                                ; cand_limit
    jae     .done
    jmp     .tail
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; =============================================================================
; W = 32 (256B row: linear pos[0..31] + Modulo-4 data[0..31], 1x unroll)
;
; Row layout (256 bytes = 4 cache lines):
;   +0..+127:   pos[0..7], pos[8..15], pos[16..23], pos[24..31] (linear, monotonic)
;   +128..+255: data_mod0 [0,4..28], data_mod1 [1,5..29],
;               data_mod2 [2,6..30], data_mod3 [3,7..31] (Modulo-4 cyclic shift)
;
; Modulo-4 data layout shifts 3 of 4 vectors with 0 instructions (d0->d1->d2->d3,
; only one vperm2i128 + vpalignr for new d0 = [cd, d3[0..6]]) and transposes
; 4x32 byte planes via in-lane vpshufb + vpunpck{l,h}bw + vpunpck{l,h}wd with
; zero cross-lane permutes. The 32-bit Pareto mask F is computed directly as:
;   F = (~N0 & (N0 + 1)) | (~N1 & (N1 + 1)) | (~N2 & (N2 + 1)) | ~N3
; eliminating rorx/imul and freeing r13/r14 so hot loops have zero stack traffic.
;
; Shared YMM allocation (W=32):
;   m0..m9  = scratch
;   m10     = zero
;   m11     = tr_ctl
;   m12     = ones
;   m13     = broadcast(cur)
;   m14     = L5: broadcast(dictsize) | L4: broadcast(min_pos_plus1)
;   m15     = L4 only: min_pos_step (0 or 1)
; =============================================================================

; %1 = tag_off (4 for N=5, 3 for N=4), %2 = is_l4 (0=unsigned L5, 1=vpcmpgtd L4), %3 = row_reg64 (qword offset)
%macro P1_W32_WORK 3
    ; --- Stage A: load Modulo-4 data tags, shift & store data, transpose 4x32, compute F
    vpbroadcastd m4, dword [r8 + r0 + %1]           ; current tag bytes (4..7 or 3..6)
    vmovdqa m0, [r7 + %3*8 + 128]                   ; d0 = [0,4,8,12 | 16,20,24,28]
    vmovdqa m1, [r7 + %3*8 + 160]                   ; d1 = [1,5,9,13 | 17,21,25,29]
    vmovdqa m2, [r7 + %3*8 + 192]                   ; d2 = [2,6,10,14 | 18,22,26,30]
    vmovdqa m3, [r7 + %3*8 + 224]                   ; d3 = [3,7,11,15 | 19,23,27,31]

    vpxor   m5, m0, m4                              ; x0 = d0 ^ cd
    vmovdqa [r7 + %3*8 + 160], m0                   ; new d1 = old d0
    vpsubd  m0, m10, m5
    vpor    m5, m5, m0                              ; y0 = x0 | -x0

    vpxor   m6, m1, m4                              ; x1 = d1 ^ cd
    vmovdqa [r7 + %3*8 + 192], m1                   ; new d2 = old d1
    vpsubd  m0, m10, m6
    vpor    m6, m6, m0                              ; y1 = x1 | -x1

    vpxor   m7, m2, m4                              ; x2 = d2 ^ cd
    vmovdqa [r7 + %3*8 + 224], m2                   ; new d3 = old d2
    vpsubd  m0, m10, m7
    vpor    m7, m7, m0                              ; y2 = x2 | -x2

    vpxor   m8, m3, m4                              ; x3 = d3 ^ cd
    vperm2i128 m0, m3, m4, 0x02                     ; [cd..cd | d3[0..3]]
    vpalignr   m3, m3, m0, 12                       ; [cd, d3[0..2] | d3[3..6]] = new d0
    vmovdqa [r7 + %3*8 + 128], m3                   ; store new d0
    vpsubd  m0, m10, m8
    vpor    m8, m8, m0                              ; y3 = x3 | -x3

    ; 4x32 byte-plane transpose (strictly in-lane, zero cross-lane permutes)
    vpshufb m5, m5, m11
    vpshufb m6, m6, m11
    vpshufb m7, m7, m11
    vpshufb m8, m8, m11

    vpunpcklbw m0, m5, m6                           ; t01_lo (b0, b1 for mod 0,1)
    vpunpckhbw m5, m5, m6                           ; t01_hi (b2, b3 for mod 0,1)
    vpunpcklbw m1, m7, m8                           ; t23_lo (b0, b1 for mod 2,3)
    vpunpckhbw m7, m7, m8                           ; t23_hi (b2, b3 for mod 2,3)

    vpunpcklwd m2, m0, m1                           ; p0 = b0(0..31)
    vpunpckhwd m0, m0, m1                           ; p1 = b1(0..31)
    vpunpcklwd m3, m5, m7                           ; p2 = b2(0..31)
    vpunpckhwd m5, m5, m7                           ; p3 = b3(0..31)

    ; Extract 4x32-bit masks -> 32-bit Pareto selection mask F in r6d
    vpmovmskb r6d, m2                               ; N0
    vpmovmskb r1d, m0                               ; N1
    lea     r3d, [r6 + 1]
    andn    r6d, r6d, r3d                           ; F = H0 = ~N0 & (N0 + 1)
    lea     r3d, [r1 + 1]
    andn    r1d, r1d, r3d                           ; H1 = ~N1 & (N1 + 1)
    vpmovmskb r3d, m3                               ; N2
    or      r6d, r1d                                ; F |= H1
    lea     r1d, [r3 + 1]
    andn    r3d, r3d, r1d                           ; H2 = ~N2 & (N2 + 1)
    vpmovmskb r1d, m5                               ; N3
    or      r6d, r3d                                ; F |= H2
    not     r1d                                     ; H3 = ~N3
    or      r6d, r1d                                ; r6d = 32-bit Pareto mask F

    ; --- Stage B: load pos[0..31], filter invalid suffix, compress & emit, shift & store pos
    vmovdqa m0, [r7 + %3*8]                         ; pos[0..7]
    vmovdqa m1, [r7 + %3*8 + 32]                    ; pos[8..15]
    vmovdqa m2, [r7 + %3*8 + 64]                    ; pos[16..23]
    vmovdqa m3, [r7 + %3*8 + 96]                    ; pos[24..31]

%if %2 == 0
    vpmaxud  m8, m13, m14                           ; max_u(cur, dictsize)
    vpsubd   m8, m8, m14                            ; min_pos = sat_sub_u32(cur, dictsize)
    vpminud  m4, m0, m8
    vpminud  m5, m1, m8
    vpminud  m6, m2, m8
    vpminud  m7, m3, m8
    vpcmpeqd m4, m4, m0                             ; 0xFFFFFFFF <=> pos[0..7]   <= min_pos
    vpcmpeqd m5, m5, m1                             ; 0xFFFFFFFF <=> pos[8..15]  <= min_pos
    vpcmpeqd m6, m6, m2                             ; 0xFFFFFFFF <=> pos[16..23] <= min_pos
    vpcmpeqd m7, m7, m3                             ; 0xFFFFFFFF <=> pos[24..31] <= min_pos
%else
    vpcmpgtd m4, m14, m0                            ; 0xFFFFFFFF <=> pos[0..7]   < min_pos_plus1
    vpcmpgtd m5, m14, m1                            ; 0xFFFFFFFF <=> pos[8..15]  < min_pos_plus1
    vpcmpgtd m6, m14, m2                            ; 0xFFFFFFFF <=> pos[16..23] < min_pos_plus1
    vpcmpgtd m7, m14, m3                            ; 0xFFFFFFFF <=> pos[24..31] < min_pos_plus1
%endif

    vmovdqu [r10 + CAND_CUR_OFF],      m13
    vmovdqu [r10 + CAND_CUR_OFF + 32], m13
    vmovdqu [r10 + CAND_CUR_OFF + 64], m13
    vmovdqu [r10 + CAND_CUR_OFF + 96], m13

    ; Chunk 0: elements 0..7
    vmovmskps r1d, m4
    andn    r3d, r1d, r6d
    movzx   r3d, r3b
    vpmovzxbd m8, qword [r2 + r3*8]
    vpermd  m8, m8, m0
    vmovdqu [r10], m8
    add     r10, qword [r2 + 2048 + r3*8]

    ; Chunk 1: elements 8..15
    shr     r6d, 8
    vmovmskps r1d, m5
    andn    r3d, r1d, r6d
    movzx   r3d, r3b
    vpmovzxbd m9, qword [r2 + r3*8]
    vpermd  m9, m9, m1
    vmovdqu [r10], m9
    add     r10, qword [r2 + 2048 + r3*8]

    ; Chunk 2: elements 16..23
    shr     r6d, 8
    vmovmskps r1d, m6
    andn    r3d, r1d, r6d
    movzx   r3d, r3b
    vpmovzxbd m8, qword [r2 + r3*8]
    vpermd  m8, m8, m2
    vmovdqu [r10], m8
    add     r10, qword [r2 + 2048 + r3*8]

    ; Chunk 3: elements 24..31 (bits 8..31 of r6d are already 0 after 3x shr 8)
    shr     r6d, 8
    vmovmskps r1d, m7
    andn    r3d, r1d, r6d
    vpmovzxbd m9, qword [r2 + r3*8]
    vpermd  m9, m9, m3
    vmovdqu [r10], m9
    add     r10, qword [r2 + 2048 + r3*8]

    ; Shift pos[0..31] right by 1 and insert cur at pos[0]
    vperm2i128 m4, m3, m2, 0x03                     ; [pos[20..23] | pos[24..27]]
    vpalignr   m3, m3, m4, 12                       ; [pos[23], pos[24..26] | pos[27..30]]
    vperm2i128 m5, m2, m1, 0x03                     ; [pos[12..15] | pos[16..19]]
    vpalignr   m2, m2, m5, 12                       ; [pos[15], pos[16..18] | pos[19..22]]
    vperm2i128 m6, m1, m0, 0x03                     ; [pos[4..7]   | pos[8..11]]
    vpalignr   m1, m1, m6, 12                       ; [pos[7],  pos[8..10]  | pos[11..14]]
    vperm2i128 m7, m0, m13, 0x02                    ; [cur..cur    | pos[0..3]]
    vpalignr   m0, m0, m7, 12                       ; [cur,     pos[0..2]   | pos[3..6]]
    vmovdqa [r7 + %3*8],      m0
    vmovdqa [r7 + %3*8 + 32], m1
    vmovdqa [r7 + %3*8 + 64], m2
    vmovdqa [r7 + %3*8 + 96], m3

    vpaddd  m13, m13, m12                           ; cur += 1
%if %2 == 1
    vpaddd  m14, m14, m15                           ; min_pos_plus1 += min_pos_step (0 or 1)
%endif
%endmacro

; -----------------------------------------------------------------------------
; Pass 1, N = 5, W = 32 (hbuf, 1x unroll, unsigned 4 GiB window filter)
;
; GPR allocation (15 GPRs: r0..r14):
;   r0  = cur (uint32_t, zero-extended)
;   r1  = temp
;   r2  = lut (const uint8_t*)
;   r3  = temp
;   r4  = row qword offset (scaled by *8 -> up to 32 GiB)
;   r5  = lookahead prefetch qword offset
;   r6  = temp / 32-bit Pareto mask F
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = hbuf - start*4
;   r10 = cand_ptr (uint32_t* write cursor)
;   r11 = HASH5_K64
;   r12 = shift (64 - HB - 5)
;   r13 = cand_limit (cand + (cap - 32) * 4)
;   r14 = end (uint64_t, zero-extended)
; -----------------------------------------------------------------------------
cglobal opt_mf_pass1_l5_w32, 1, 15, 15, -16, ctx
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r14d, dword [r0 + Pass1Ctx.end]         ; r14 = end (zero-extended)
    cmp     r1d, r14d
    jae     .empty

    mov     [rsp + 0], r0
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r9,  [r0 + Pass1Ctx.hbuf]
    mov     r10, [r0 + Pass1Ctx.cand]
    mov     r2,  [r0 + Pass1Ctx.lut]
    mov     r12d, dword [r0 + Pass1Ctx.shift]
    vpbroadcastd m14, dword [r0 + Pass1Ctx.dictsize]

    ; Compute cand_limit = cand + (cap - 32) * 4
    mov     r6d, dword [r0 + Pass1Ctx.cap]
    sub     r6d, 32
    lea     r13, [r10 + r6*4]                       ; r13 = cand_limit

    mov     r11, HASH5_K64
    mov     r0d, r1d                                ; r0 = cur (zero-extended)
    lea     r6, [r0*4]
    sub     r9, r6                                  ; [r9 + p*4] == hbuf[p - start]

    vpxor   xm10, xm10, xm10                        ; m10 = 0
    vmovdqa m11, [rel tr_ctl]                       ; m11 = tr_ctl
    vmovdqa m12, [rel ones]                         ; m12 = ones
    vmovd   xm13, r0d
    vpbroadcastd m13, xm13                          ; m13 = broadcast(cur)

    ; Warm-up: compute hashes and prefetch rows for cur .. cur + PASS1_W32_PREFETCH_DIST - 1
    xor     r1d, r1d
.pre:
    lea     r6, [r0 + r1]
    mov     r5, r11
    imul    r5, qword [r8 + r6]
    shrx    r5, r5, r12
    and     r5d, -32
    mov     dword [r9 + r6*4], r5d
    prefetcht0 [r7 + r5*8]
    prefetcht0 [r7 + r5*8 + 64]
    prefetcht0 [r7 + r5*8 + 128]
    prefetcht0 [r7 + r5*8 + 192]
    inc     r1d
    cmp     r1d, PASS1_W32_PREFETCH_DIST
    jb      .pre

ALIGN 32
.loop:
    ; --- prefetch stage: position cur + PASS1_W32_PREFETCH_DIST
    mov     r5, r11
    imul    r5, qword [r8 + r0 + PASS1_W32_PREFETCH_DIST]
    shrx    r5, r5, r12
    and     r5d, -32
    mov     dword [r9 + r0*4 + 4*PASS1_W32_PREFETCH_DIST], r5d
    prefetcht0 [r7 + r5*8]
    prefetcht0 [r7 + r5*8 + 64]
    prefetcht0 [r7 + r5*8 + 128]
    prefetcht0 [r7 + r5*8 + 192]

    ; --- work stage: position cur
    mov     r4d, dword [r9 + r0*4]
    P1_W32_WORK 4, 0, r4
    inc     r0
    cmp     r10, r13                                ; cand_limit
    jae     .done
    cmp     r0, r14                                 ; end
    jb      .loop
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; -----------------------------------------------------------------------------
; Pass 1, N = 4, W = 32 (D=2, 1x unroll with 0-cycle GPR rotation, vpcmpgtd)
;
; GPR allocation (14 GPRs: r0..r13):
;   r0  = cur (uint32_t, zero-extended)
;   r1  = temp
;   r2  = lut (const uint8_t*)
;   r3  = temp
;   r4  = rotating row qword offset 0 (scaled by *8 -> up to 32 GiB)
;   r5  = rotating row qword offset 2
;   r6  = temp / 32-bit Pareto mask F
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = rotating row qword offset 1
;   r10 = cand_ptr (uint32_t* write cursor)
;   r11 = shift (32 - HB - 5)
;   r12 = cand_limit (cand + (cap - 32) * 4)
;   r13 = eff_end (end_orig, or min_u(end, dictsize) when cur < dictsize)
; -----------------------------------------------------------------------------
%macro P1_L4_W32_PREF 3         ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r11d
    and     %3, -32
    prefetcht0 [r7 + %2*8]
    prefetcht0 [r7 + %2*8 + 64]
    prefetcht0 [r7 + %2*8 + 128]
    prefetcht0 [r7 + %2*8 + 192]
%endmacro

cglobal opt_mf_pass1_l4_w32, 1, 14, 16, -16, ctx
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r6d, dword [r0 + Pass1Ctx.end]
    cmp     r1d, r6d
    jae     .empty

    mov     [rsp + 0], r0
    ; Split batch at cur == dictsize so min_pos_step is constant (0 or 1) across the entire call
    mov     r5d, dword [r0 + Pass1Ctx.dictsize]
    cmp     r1d, r5d
    jae     .ge_dict_end
    cmp     r6d, r5d
    cmova   r6d, r5d                                ; eff_end = min_u(end, dictsize)
.ge_dict_end:
    mov     r13d, r6d                               ; r13 = eff_end (zero-extended)
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r10, [r0 + Pass1Ctx.cand]
    mov     r2,  [r0 + Pass1Ctx.lut]
    mov     r11d, dword [r0 + Pass1Ctx.shift]

    ; Compute cand_limit = cand + (cap - 32) * 4
    mov     r6d, dword [r0 + Pass1Ctx.cap]
    sub     r6d, 32
    lea     r12, [r10 + r6*4]                       ; r12 = cand_limit

    mov     r0d, r1d                                ; r0 = cur (zero-extended)

    vpxor   xm10, xm10, xm10                        ; m10 = 0
    vmovdqa m11, [rel tr_ctl]                       ; m11 = tr_ctl
    vmovdqa m12, [rel ones]                         ; m12 = ones
    vmovd   xm13, r0d
    vpbroadcastd m13, xm13                          ; m13 = broadcast(cur)

    ; Initialize min_pos_plus1 (m14) and min_pos_step (m15) (r1d = cur, r5d = dictsize)
    cmp     r1d, r5d
    jae     .init_ge_dict
    vmovdqa m14, m12                                ; min_pos_plus1 = 1
    vpxor   xm15, xm15, xm15                        ; min_pos_step  = 0
    jmp     .init_min_done
.init_ge_dict:
    mov     r3d, r1d
    sub     r3d, r5d
    inc     r3d                                     ; cur - dictsize + 1 (non-negative int32 for end <= 2 GiB)
    vmovd        xm14, r3d
    vpbroadcastd m14, xm14                          ; min_pos_plus1 = broadcast(cur - dictsize + 1)
    vmovdqa      m15, m12                           ; min_pos_step  = 1
.init_min_done:

    ; Warm-up D=2 rotating row offsets for cur and cur + 1 (safe within >=6B src overrun)
    P1_L4_W32_PREF 0, r4, r4d
    P1_L4_W32_PREF 1, r9, r9d
ALIGN 32
.loop:
    P1_L4_W32_PREF 2, r5, r5d
    P1_W32_WORK 3, 1, r4
    mov     r4d, r9d                                ; 0-cycle mov-elim rotation
    mov     r9d, r5d                                ; 0-cycle mov-elim rotation
    inc     r0
    cmp     r10, r12                                ; cand_limit
    jae     .done
    cmp     r0, r13                                 ; eff_end
    jb      .loop
.done:
    P1_FINISH
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
