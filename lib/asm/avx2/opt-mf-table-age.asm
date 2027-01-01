; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-mf-table-age.asm - AVX2 2D Hash-Table Aging Kernels
;
; Target: x86-64-v3 (AVX2, tuned for AMD Zen 3), Win64 / SysV / Mach-O64 via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_mf_age_w8_avx2(uint8_t* table, uint64_t rows, uint32_t delta)
;     64B/row,  updates pos[0..7]  at +0..+31  (skips data at +32..+63),   4x unrolled
;   bulatlz_asm_opt_mf_age_w16_avx2(uint8_t* table, uint64_t rows, uint32_t delta)
;     128B/row, updates pos[0..15] at +0..+63  (skips data at +64..+127),  2x unrolled
;   bulatlz_asm_opt_mf_age_w32_avx2(uint8_t* table, uint64_t rows, uint32_t delta)
;     256B/row, updates pos[0..31] at +0..+127 (skips data at +128..+255), 1x unrolled
;
; Assemble from project root:
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-table-age.asm -o opt-mf-table-age.obj
;
; Algorithm:
;   - Performs unsigned 32-bit saturating subtraction `pos = max_u(pos, delta) - delta`
;     (`vpmaxud` + `vpsubd`) on the `pos[]` half of every row while leaving `data[]`
;     completely untouched.
;   - Preserves empty slots (`0 -> 0`), expires stale slots (`pos <= delta -> 0`),
;     and preserves the monotonically non-increasing slot order within every row.
;   - Handles `rows == 0` and `delta == 0` as fast no-ops. Zero stack frame, zero
;     callee-saved GPR/XMM spills on both Win64 and System V AMD64 ABIs.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION .text

INIT_YMM avx2

; -----------------------------------------------------------------------------
; W = 8 (64B row: pos[0..7] at +0..+31, data[0..7] at +32..+63)
; 4x unrolled (256B stride per main-loop iteration) + 1-row scalar tail
; -----------------------------------------------------------------------------
cglobal opt_mf_age_w8, 3, 3, 5, table, rows, delta
    test    r1, r1
    jz      .done
    test    r2d, r2d
    jz      .done

    vmovd        xm4, r2d
    vpbroadcastd m4, xm4

    sub     r1, 4
    jb      .tail_fix
ALIGN 32
.loop4:
    vpmaxud m0, m4, [r0 + 0]
    vpmaxud m1, m4, [r0 + 64]
    vpmaxud m2, m4, [r0 + 128]
    vpmaxud m3, m4, [r0 + 192]
    vpsubd  m0, m0, m4
    vpsubd  m1, m1, m4
    vpsubd  m2, m2, m4
    vpsubd  m3, m3, m4
    vmovdqa [r0 + 0], m0
    vmovdqa [r0 + 64], m1
    vmovdqa [r0 + 128], m2
    vmovdqa [r0 + 192], m3
    add     r0, 256
    sub     r1, 4
    jae     .loop4

.tail_fix:
    add     r1, 4
    jz      .done
ALIGN 16
.tail:
    vpmaxud m0, m4, [r0]
    vpsubd  m0, m0, m4
    vmovdqa [r0], m0
    add     r0, 64
    dec     r1
    jnz     .tail
.done:
    RET

; -----------------------------------------------------------------------------
; W = 16 (128B row: pos[0..15] at +0..+63, data at +64..+127)
; 2x unrolled (256B stride per main-loop iteration) + optional 1-row tail
; -----------------------------------------------------------------------------
cglobal opt_mf_age_w16, 3, 3, 5, table, rows, delta
    test    r1, r1
    jz      .done
    test    r2d, r2d
    jz      .done

    vmovd        xm4, r2d
    vpbroadcastd m4, xm4

    sub     r1, 2
    jb      .tail_fix
ALIGN 32
.loop2:
    vpmaxud m0, m4, [r0 + 0]
    vpmaxud m1, m4, [r0 + 32]
    vpmaxud m2, m4, [r0 + 128]
    vpmaxud m3, m4, [r0 + 160]
    vpsubd  m0, m0, m4
    vpsubd  m1, m1, m4
    vpsubd  m2, m2, m4
    vpsubd  m3, m3, m4
    vmovdqa [r0 + 0], m0
    vmovdqa [r0 + 32], m1
    vmovdqa [r0 + 128], m2
    vmovdqa [r0 + 160], m3
    add     r0, 256
    sub     r1, 2
    jae     .loop2

.tail_fix:
    add     r1, 2
    jz      .done
    vpmaxud m0, m4, [r0 + 0]
    vpmaxud m1, m4, [r0 + 32]
    vpsubd  m0, m0, m4
    vpsubd  m1, m1, m4
    vmovdqa [r0 + 0], m0
    vmovdqa [r0 + 32], m1
.done:
    RET

; -----------------------------------------------------------------------------
; W = 32 (256B row: pos[0..31] at +0..+127, data at +128..+255)
; 1x unrolled (256B stride per iteration, zero tail)
; -----------------------------------------------------------------------------
cglobal opt_mf_age_w32, 3, 3, 5, table, rows, delta
    test    r1, r1
    jz      .done
    test    r2d, r2d
    jz      .done

    vmovd        xm4, r2d
    vpbroadcastd m4, xm4
ALIGN 32
.loop:
    vpmaxud m0, m4, [r0 + 0]
    vpmaxud m1, m4, [r0 + 32]
    vpmaxud m2, m4, [r0 + 64]
    vpmaxud m3, m4, [r0 + 96]
    vpsubd  m0, m0, m4
    vpsubd  m1, m1, m4
    vpsubd  m2, m2, m4
    vpsubd  m3, m3, m4
    vmovdqa [r0 + 0], m0
    vmovdqa [r0 + 32], m1
    vmovdqa [r0 + 64], m2
    vmovdqa [r0 + 96], m3
    add     r0, 256
    dec     r1
    jnz     .loop
.done:
    RET
