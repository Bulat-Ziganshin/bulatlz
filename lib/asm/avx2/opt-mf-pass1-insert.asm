; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-mf-pass1-insert.asm - AVX2 Pass 1 Insert-Only Hash-Table Kernels
;
; Target: x86-64-v3 (AVX2 + BMI1/BMI2, tuned for AMD Zen 3), Win64 & SysV via x86inc.asm.
; Exported symbols:
;   N=5 (stack ring prefetch, zero external hbuf):
;     bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2    (W=8,  64B row,  D=64, 2x unroll, -272 stack)
;     bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2   (W=16, 128B row, D=64, 2x unroll, -272 stack)
;     bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2   (W=32, 256B row, D=32, 1x unroll, -144 stack)
;   N=4 (D=2 GPR-buffered prefetch, zero stack frame):
;     bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2    (W=8,  64B row,  3x unroll)
;     bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2   (W=16, 128B row, 3x unroll)
;     bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2   (W=32, 256B row, 1x unroll)
;
; Assemble from project root:
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-pass1-insert.asm -o opt-mf-pass1-insert.obj
;
; Algorithm:
;   - Reuses Pass1Ctx, reading only src, table, cur, end, and shift (hbuf, cand,
;     lut, cap, and dictsize are never read and may be NULL / 0).
;   - Hashes positions [cur .. end) and shifts (pos, tag) into each 2D hash-table
;     row using the exact same layout as opt-mf-pass1.asm:
;       * W=8:  linear pos[0..7] (+0), linear data[0..7] (+32)
;       * W=16: linear pos[0..15] (+0..+32), Modulo-2 data even/odd (+64/+96)
;       * W=32: linear pos[0..31] (+0..+96), Modulo-4 data d0..d3 (+128..+224)
;   - Performs zero tag comparison, Pareto filtering, or candidate emission.
;   - Updates ctx->cur = end (when cur < end), sets ctx->ncand = 0, returns 0.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32
ones: dd 1,1,1,1,1,1,1,1

SECTION .text

INIT_YMM avx2

; =============================================================================
; Common row shift-and-insert macros (bit-exact with opt-mf-pass1.asm)
; =============================================================================

; W = 8 (64B row: pos[0..7] at +0, data[0..7] at +32)
; YMM: m0..m3 scratch, m4 = broadcast(cur), m5 = ones
; Args: %1 = tag_off (4 for N=5, 3 for N=4), %2 = step_idx, %3 = row_reg64 (qword offset)
%macro P1_INS_W8_WORK 3
    vmovdqa      m0, [r7 + %3*8]                    ; pos[0..7]
    vmovdqa      m1, [r7 + %3*8 + 32]               ; data[0..7]
    vpbroadcastd m2, dword [r8 + r0 + %1 + %2]      ; current tag bytes
    vperm2i128   m3, m0, m4, 0x02                   ; [cur..cur | pos[0..3]]
    vpalignr     m0, m0, m3, 12                     ; [cur, pos[0..2] | pos[3..6]]
    vmovdqa      [r7 + %3*8], m0
    vperm2i128   m3, m1, m2, 0x02                   ; [cd..cd | data[0..3]]
    vpalignr     m1, m1, m3, 12                     ; [cd, data[0..2] | data[3..6]]
    vmovdqa      [r7 + %3*8 + 32], m1
    vpaddd       m4, m4, m5                         ; cur += 1
%endmacro

; W = 16 (128B row: pos[0..15] at +0/+32, Modulo-2 data even/odd at +64/+96)
; YMM: m0..m3 scratch, m4 = broadcast(cur), m5 = ones
; Args: %1 = tag_off (4 for N=5, 3 for N=4), %2 = step_idx, %3 = row_reg64 (qword offset)
%macro P1_INS_W16_WORK 3
    vmovdqa      m0, [r7 + %3*8]                    ; pos[0..7]
    vmovdqa      m1, [r7 + %3*8 + 32]               ; pos[8..15]
    vperm2i128   m2, m1, m0, 0x03                   ; [pos[4..7] | pos[8..11]]
    vpalignr     m1, m1, m2, 12                     ; [pos[7], pos[8..10] | pos[11..14]]
    vperm2i128   m3, m0, m4, 0x02                   ; [cur..cur | pos[0..3]]
    vpalignr     m0, m0, m3, 12                     ; [cur, pos[0..2] | pos[3..6]]
    vmovdqa      [r7 + %3*8], m0
    vmovdqa      [r7 + %3*8 + 32], m1

    vmovdqa      m0, [r7 + %3*8 + 64]               ; old data even [0,2..14]
    vmovdqa      m1, [r7 + %3*8 + 96]               ; old data odd  [1,3..15]
    vpbroadcastd m2, dword [r8 + r0 + %1 + %2]      ; current tag bytes
    vmovdqa      [r7 + %3*8 + 96], m0               ; new odd = old even
    vperm2i128   m3, m1, m2, 0x02                   ; [cd..cd | odd[0..3]]
    vpalignr     m1, m1, m3, 12                     ; [cd, odd[0..2] | odd[3..6]]
    vmovdqa      [r7 + %3*8 + 64], m1               ; new even
    vpaddd       m4, m4, m5                         ; cur += 1
%endmacro

; W = 32 (256B row: pos[0..31] at +0..+96, Modulo-4 data d0..d3 at +128..+224)
; YMM: m0..m4 scratch, m5 = broadcast(cur), m6 = ones
; Args: %1 = tag_off (4 for N=5, 3 for N=4), %2 = row_reg64 (qword offset)
%macro P1_INS_W32_WORK 2
    vmovdqa      m0, [r7 + %2*8]                    ; pos[0..7]
    vmovdqa      m1, [r7 + %2*8 + 32]               ; pos[8..15]
    vmovdqa      m2, [r7 + %2*8 + 64]               ; pos[16..23]
    vmovdqa      m3, [r7 + %2*8 + 96]               ; pos[24..31]
    vperm2i128   m4, m3, m2, 0x03                   ; [pos[20..23] | pos[24..27]]
    vpalignr     m3, m3, m4, 12                     ; [pos[23], pos[24..26] | pos[27..30]]
    vmovdqa      [r7 + %2*8 + 96], m3
    vperm2i128   m4, m2, m1, 0x03                   ; [pos[12..15] | pos[16..19]]
    vpalignr     m2, m2, m4, 12                     ; [pos[15], pos[16..18] | pos[19..22]]
    vmovdqa      [r7 + %2*8 + 64], m2
    vperm2i128   m4, m1, m0, 0x03                   ; [pos[4..7]   | pos[8..11]]
    vpalignr     m1, m1, m4, 12                     ; [pos[7],  pos[8..10]  | pos[11..14]]
    vmovdqa      [r7 + %2*8 + 32], m1
    vperm2i128   m4, m0, m5, 0x02                   ; [cur..cur    | pos[0..3]]
    vpalignr     m0, m0, m4, 12                     ; [cur,     pos[0..2]   | pos[3..6]]
    vmovdqa      [r7 + %2*8], m0

    vmovdqa      m0, [r7 + %2*8 + 128]              ; old d0
    vmovdqa      m1, [r7 + %2*8 + 160]              ; old d1
    vmovdqa      m2, [r7 + %2*8 + 192]              ; old d2
    vmovdqa      m3, [r7 + %2*8 + 224]              ; old d3
    vpbroadcastd m4, dword [r8 + r0 + %1]           ; current tag bytes
    vmovdqa      [r7 + %2*8 + 160], m0              ; new d1 = old d0
    vmovdqa      [r7 + %2*8 + 192], m1              ; new d2 = old d1
    vmovdqa      [r7 + %2*8 + 224], m2              ; new d3 = old d2
    vperm2i128   m0, m3, m4, 0x02                   ; [cd..cd | d3[0..3]]
    vpalignr     m3, m3, m0, 12                     ; [cd, d3[0..2] | d3[3..6]]
    vmovdqa      [r7 + %2*8 + 128], m3              ; new d0
    vpaddd       m5, m5, m6                         ; cur += 1
%endmacro

; =============================================================================
; N = 5, W = 8 / 16 (L1-resident stack ring[64], 2x unroll, -272 stack)
;
; GPR allocation (12 GPRs: r0..r11):
;   r0  = ctx on entry -> cur (uint32_t, zero-extended)
;   r1  = warmup index (0..63)
;   r2  = end (uint32_t, zero-extended)
;   r3  = end_even (uint32_t, zero-extended)
;   r4  = row qword offset (scaled by *8 -> up to 32 GiB)
;   r5  = lookahead prefetch qword offset
;   r6  = rax temp / epilogue ctx / return value 0
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = ring_idx (0..63, even in main loop)
;   r10 = HASH5_K64
;   r11 = hash shift (64 - HB - log2(W))
;
; Stack frame (-272 bytes, 32-byte aligned via x86inc.asm):
;   [rsp +   0 .. rsp + 255] = uint32_t ring[64]
;   [rsp + 256 .. rsp + 263] = ctx (Pass1Ctx*)
; =============================================================================

; %1 = W (8 or 16)
%macro P1_INS_L5_W8_16_BODY 1
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r2d, dword [r0 + Pass1Ctx.end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 256], r0
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r11d, dword [r0 + Pass1Ctx.shift]
    mov     r10, HASH5_K64
    mov     r0d, r1d                                ; r0 = cur (zero-extended)

    vmovdqa m5, [rel ones]
    vmovd   xm4, r0d
    vpbroadcastd m4, xm4                            ; m4 = broadcast(cur)

    mov     r3d, r2d
    sub     r3d, r0d                                ; count = end - cur
    cmp     r3d, PASS1_PREFETCH_DIST
    jb      .short_loop

    ; end_even = cur + (count & -2) for 2x-unrolled main loop
    and     r3d, -2
    add     r3d, r0d                                ; r3 = end_even (zero-extended)

    ; Warm-up: hash and prefetch cur .. cur + PASS1_PREFETCH_DIST - 1 into stack ring[0..63]
    xor     r1d, r1d
.pre:
    lea     r6, [r0 + r1]
    mov     r5, r10
    imul    r5, qword [r8 + r6]
    shrx    r5, r5, r11
    and     r5d, -%1
    mov     dword [rsp + r1*4], r5d
    prefetcht0 [r7 + r5*8]
%if %1 == 16
    prefetcht0 [r7 + r5*8 + 64]
%endif
    inc     r1d
    cmp     r1d, PASS1_PREFETCH_DIST
    jb      .pre

    xor     r9d, r9d                                ; ring_idx = 0
ALIGN 32
.loop:
    ; --- Step 0: consume ring[ring_idx], refill with cur + 64, insert row ---
    mov     r4d, dword [rsp + r9*4]
    mov     r5, r10
    imul    r5, qword [r8 + r0 + PASS1_PREFETCH_DIST]
    shrx    r5, r5, r11
    and     r5d, -%1
    mov     dword [rsp + r9*4], r5d
    prefetcht0 [r7 + r5*8]
%if %1 == 16
    prefetcht0 [r7 + r5*8 + 64]
%endif
%if %1 == 8
    P1_INS_W8_WORK 4, 0, r4
%else
    P1_INS_W16_WORK 4, 0, r4
%endif

    ; --- Step 1: consume ring[ring_idx + 1], refill with cur + 65, insert row ---
    mov     r4d, dword [rsp + r9*4 + 4]
    mov     r5, r10
    imul    r5, qword [r8 + r0 + PASS1_PREFETCH_DIST + 1]
    shrx    r5, r5, r11
    and     r5d, -%1
    mov     dword [rsp + r9*4 + 4], r5d
    prefetcht0 [r7 + r5*8]
%if %1 == 16
    prefetcht0 [r7 + r5*8 + 64]
%endif
%if %1 == 8
    P1_INS_W8_WORK 4, 1, r4
%else
    P1_INS_W16_WORK 4, 1, r4
%endif

    add     r9d, 2
    and     r9d, PASS1_PREFETCH_DIST - 1
    add     r0, 2
    cmp     r0, r3                                  ; end_even
    jb      .loop

.tail:
    cmp     r0, r2                                  ; end
    jae     .done
    mov     r4d, dword [rsp + r9*4]                 ; already computed & prefetched D positions ago
%if %1 == 8
    P1_INS_W8_WORK 4, 0, r4
%else
    P1_INS_W16_WORK 4, 0, r4
%endif
    inc     r0
    jmp     .done

ALIGN 16
.short_loop:
    mov     r4, r10
    imul    r4, qword [r8 + r0]
    shrx    r4, r4, r11
    and     r4d, -%1
%if %1 == 8
    P1_INS_W8_WORK 4, 0, r4
%else
    P1_INS_W16_WORK 4, 0, r4
%endif
    inc     r0
    cmp     r0, r2
    jb      .short_loop

.done:
    mov     r6, [rsp + 256]
    mov     dword [r6 + Pass1Ctx.cur], r0d
    mov     dword [r6 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
%endmacro

cglobal opt_mf_pass1_insert_l5_w8, 1, 12, 6, -272, ctx
    P1_INS_L5_W8_16_BODY 8

cglobal opt_mf_pass1_insert_l5_w16, 1, 12, 6, -272, ctx
    P1_INS_L5_W8_16_BODY 16

; =============================================================================
; N = 5, W = 32 (L1-resident stack ring[32], 1x unroll, -144 stack)
;
; GPR allocation (11 GPRs: r0..r10):
;   r0  = ctx on entry -> cur (uint32_t, zero-extended)
;   r1  = warmup index (0..31)
;   r2  = end (uint32_t, zero-extended)
;   r3  = ring_idx (0..31)
;   r4  = row qword offset (scaled by *8 -> up to 32 GiB)
;   r5  = lookahead prefetch qword offset
;   r6  = rax temp / epilogue ctx / return value 0
;   r7  = table (uint8_t*)
;   r8  = src (const uint8_t*)
;   r9  = HASH5_K64
;   r10 = hash shift (64 - HB - 5)
;
; Stack frame (-144 bytes, 32-byte aligned via x86inc.asm):
;   [rsp +   0 .. rsp + 127] = uint32_t ring[32]
;   [rsp + 128 .. rsp + 135] = ctx (Pass1Ctx*)
; =============================================================================
cglobal opt_mf_pass1_insert_l5_w32, 1, 11, 7, -144, ctx
    mov     r1d, dword [r0 + Pass1Ctx.cur]
    mov     r2d, dword [r0 + Pass1Ctx.end]
    cmp     r1d, r2d
    jae     .empty

    mov     [rsp + 128], r0
    mov     r8,  [r0 + Pass1Ctx.src]
    mov     r7,  [r0 + Pass1Ctx.table]
    mov     r10d, dword [r0 + Pass1Ctx.shift]
    mov     r9,  HASH5_K64
    mov     r0d, r1d                                ; r0 = cur (zero-extended)

    vmovdqa m6, [rel ones]
    vmovd   xm5, r0d
    vpbroadcastd m5, xm5                            ; m5 = broadcast(cur)

    mov     r3d, r2d
    sub     r3d, r0d                                ; count = end - cur
    cmp     r3d, PASS1_W32_PREFETCH_DIST
    jb      .short_loop

    ; Warm-up: hash and prefetch cur .. cur + PASS1_W32_PREFETCH_DIST - 1 into ring[0..31]
    xor     r1d, r1d
.pre:
    lea     r6, [r0 + r1]
    mov     r5, r9
    imul    r5, qword [r8 + r6]
    shrx    r5, r5, r10
    and     r5d, -32
    mov     dword [rsp + r1*4], r5d
    prefetcht0 [r7 + r5*8]
    prefetcht0 [r7 + r5*8 + 64]
    prefetcht0 [r7 + r5*8 + 128]
    prefetcht0 [r7 + r5*8 + 192]
    inc     r1d
    cmp     r1d, PASS1_W32_PREFETCH_DIST
    jb      .pre

    xor     r3d, r3d                                ; ring_idx = 0
ALIGN 32
.loop:
    mov     r4d, dword [rsp + r3*4]
    mov     r5, r9
    imul    r5, qword [r8 + r0 + PASS1_W32_PREFETCH_DIST]
    shrx    r5, r5, r10
    and     r5d, -32
    mov     dword [rsp + r3*4], r5d
    prefetcht0 [r7 + r5*8]
    prefetcht0 [r7 + r5*8 + 64]
    prefetcht0 [r7 + r5*8 + 128]
    prefetcht0 [r7 + r5*8 + 192]

    P1_INS_W32_WORK 4, r4

    inc     r3d
    and     r3d, PASS1_W32_PREFETCH_DIST - 1
    inc     r0
    cmp     r0, r2
    jb      .loop
    jmp     .done

ALIGN 16
.short_loop:
    mov     r4, r9
    imul    r4, qword [r8 + r0]
    shrx    r4, r4, r10
    and     r4d, -32
    P1_INS_W32_WORK 4, r4
    inc     r0
    cmp     r0, r2
    jb      .short_loop

.done:
    mov     r6, [rsp + 128]
    mov     dword [r6 + Pass1Ctx.cur], r0d
    mov     dword [r6 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
.empty:
    mov     dword [r0 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET

; =============================================================================
; N = 4, W = 8 / 16 (D=2 GPR rotation, 3x unroll, 0 stack frame)
;
; GPR allocation (10 GPRs: r0..r9):
;   r0 = cur (uint32_t, zero-extended)
;   r1 = ctx (Pass1Ctx*)
;   r2 = end (uint32_t, zero-extended)
;   r3 = end_unroll (end - 2 when count >= 3)
;   r4 = rotating row qword offset 0 (scaled by *8 -> up to 32 GiB)
;   r5 = rotating row qword offset 2
;   r6 = shift (32 - HB - log2(W)); zeroed as eax before RET
;   r7 = table (uint8_t*)
;   r8 = src (const uint8_t*)
;   r9 = rotating row qword offset 1
; =============================================================================

; %1 = W (8 or 16), %2 = src_disp, %3 = dst_reg64, %4 = dst_reg32
%macro P1_INS_L4_PREF 4
    imul    %4, dword [r8 + r0 + %2], HASH4_K32
    shrx    %4, %4, r6d
    and     %4, -%1
    prefetcht0 [r7 + %3*8]
%if %1 == 16
    prefetcht0 [r7 + %3*8 + 64]
%endif
%endmacro

; %1 = W (8 or 16)
%macro P1_INS_L4_W8_16_BODY 1
    mov     r1, r0                                  ; r1 = ctx
    mov     r0d, dword [r1 + Pass1Ctx.cur]          ; r0 = cur (zero-extended)
    mov     r2d, dword [r1 + Pass1Ctx.end]          ; r2 = end (zero-extended)
    cmp     r0d, r2d
    jae     .empty

    mov     r8,  [r1 + Pass1Ctx.src]
    mov     r7,  [r1 + Pass1Ctx.table]
    mov     r6d, dword [r1 + Pass1Ctx.shift]

    vmovdqa m5, [rel ones]
    vmovd   xm4, r0d
    vpbroadcastd m4, xm4                            ; m4 = broadcast(cur)

    mov     r3d, r2d
    sub     r3d, r0d                                ; count = end - cur
    cmp     r3d, 3
    jb      .tail

    lea     r3d, [r2 - 2]                           ; end_unroll = end - 2 (zero-extended)
    P1_INS_L4_PREF %1, 0, r4, r4d
    P1_INS_L4_PREF %1, 1, r9, r9d
ALIGN 32
.loop:
    P1_INS_L4_PREF %1, 2, r5, r5d
%if %1 == 8
    P1_INS_W8_WORK 3, 0, r4
%else
    P1_INS_W16_WORK 3, 0, r4
%endif
    P1_INS_L4_PREF %1, 3, r4, r4d
%if %1 == 8
    P1_INS_W8_WORK 3, 1, r9
%else
    P1_INS_W16_WORK 3, 1, r9
%endif
    P1_INS_L4_PREF %1, 4, r9, r9d
%if %1 == 8
    P1_INS_W8_WORK 3, 2, r5
%else
    P1_INS_W16_WORK 3, 2, r5
%endif
    add     r0, 3
    cmp     r0, r3
    jb      .loop

.tail:
    cmp     r0, r2
    jae     .done
    imul    r4d, dword [r8 + r0], HASH4_K32
    shrx    r4d, r4d, r6d
    and     r4d, -%1
%if %1 == 8
    P1_INS_W8_WORK 3, 0, r4
%else
    P1_INS_W16_WORK 3, 0, r4
%endif
    inc     r0
    jmp     .tail

.done:
    mov     dword [r1 + Pass1Ctx.cur], r0d
.empty:
    mov     dword [r1 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
%endmacro

cglobal opt_mf_pass1_insert_l4_w8, 1, 10, 6, 0, ctx
    P1_INS_L4_W8_16_BODY 8

cglobal opt_mf_pass1_insert_l4_w16, 1, 10, 6, 0, ctx
    P1_INS_L4_W8_16_BODY 16

; =============================================================================
; N = 4, W = 32 (D=2 GPR rotation, 1x unroll, 0 stack frame)
;
; GPR allocation (9 GPRs: r0..r8):
;   r0 = cur (uint32_t, zero-extended)
;   r1 = ctx (Pass1Ctx*)
;   r2 = end (uint32_t, zero-extended)
;   r3 = rotating row qword offset 1
;   r4 = rotating row qword offset 0 (scaled by *8 -> up to 32 GiB)
;   r5 = rotating row qword offset 2
;   r6 = shift (32 - HB - 5); zeroed as eax before RET
;   r7 = table (uint8_t*)
;   r8 = src (const uint8_t*)
; =============================================================================
%macro P1_INS_L4_W32_PREF 3      ; %1 = src_disp, %2 = dst_reg64, %3 = dst_reg32
    imul    %3, dword [r8 + r0 + %1], HASH4_K32
    shrx    %3, %3, r6d
    and     %3, -32
    prefetcht0 [r7 + %2*8]
    prefetcht0 [r7 + %2*8 + 64]
    prefetcht0 [r7 + %2*8 + 128]
    prefetcht0 [r7 + %2*8 + 192]
%endmacro

cglobal opt_mf_pass1_insert_l4_w32, 1, 9, 7, 0, ctx
    mov     r1, r0                                  ; r1 = ctx
    mov     r0d, dword [r1 + Pass1Ctx.cur]          ; r0 = cur (zero-extended)
    mov     r2d, dword [r1 + Pass1Ctx.end]          ; r2 = end (zero-extended)
    cmp     r0d, r2d
    jae     .empty

    mov     r8,  [r1 + Pass1Ctx.src]
    mov     r7,  [r1 + Pass1Ctx.table]
    mov     r6d, dword [r1 + Pass1Ctx.shift]

    vmovdqa m6, [rel ones]
    vmovd   xm5, r0d
    vpbroadcastd m5, xm5                            ; m5 = broadcast(cur)

    P1_INS_L4_W32_PREF 0, r4, r4d
    P1_INS_L4_W32_PREF 1, r3, r3d
ALIGN 32
.loop:
    P1_INS_L4_W32_PREF 2, r5, r5d
    P1_INS_W32_WORK 3, r4
    mov     r4d, r3d                                ; 0-cycle mov-elim rotation
    mov     r3d, r5d                                ; 0-cycle mov-elim rotation
    inc     r0
    cmp     r0, r2
    jb      .loop

    mov     dword [r1 + Pass1Ctx.cur], r0d
.empty:
    mov     dword [r1 + Pass1Ctx.ncand], 0
    xor     eax, eax
    RET
