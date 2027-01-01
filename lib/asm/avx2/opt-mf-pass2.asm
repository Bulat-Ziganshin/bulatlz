; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-mf-pass2.asm - AVX2 Pass 2 SoA Candidate Verifier & Pareto Filter
;
; Target: x86-64-v3 (AVX2 + BMI1, tuned for AMD Zen 3), Win64 & SysV via x86inc.asm.
; Exported symbols:
;   bulatlz_asm_opt_mf_pass2_m32_avx2  (32-byte fast path)
;   bulatlz_asm_opt_mf_pass2_m64_avx2  (64-byte fast path)
;
; Assemble from project root:
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-pass2.asm -o opt-mf-pass2.obj
;
; C11 signatures (lib/asm/x64_abi.h):
;   size_t bulatlz_asm_opt_mf_pass2_m32_avx2(bulatlz_pass2_ctx* ctx);
;   size_t bulatlz_asm_opt_mf_pass2_m64_avx2(bulatlz_pass2_ctx* ctx);
;
; Algorithm:
;   - 2x-unrolled main loop with lookahead prefetch of both [src + matchpos] and
;     [src + matchpos + M - 1] at distance PASS2_PREFETCH_DIST (64 candidates).
;   - Branchless M-byte AVX2 comparison (inc + tzcnt + jc .slow).
;   - Branchless Pareto filter writing SoA output arrays (out_cur, out_match,
;     out_len at stride OUT_STRIDE = 16384 B) and advancing count via `adc k, 0`.
;   - Handles arbitrary (including odd) ncand via a 1-candidate .tail path.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION .text

INIT_YMM avx2

; Shared GPR allocation (15 GPRs: r0..r14):
;   r0  = ctx on entry -> j (candidate index)
;   r1  = matchpos (r1d, zero-extended)
;   r2  = lookahead matchpos temp (r2d) / src+cur in .slow
;   r3  = matchlen (r3d)
;   r4  = hi mask temp (M=64) / limit & src+match in .slow
;   r5  = k (emitted output count)
;   r6  = curpos (r6d, zero-extended)
;   r7  = cand (const uint32_t*, match at +0, cur at +CAND_CUR_OFF)
;   r8  = src (const uint8_t*)
;   r9  = end (r9d)
;   r10 = best_len for current curpos (r10d)
;   r11 = ncand_even (loop limit for 2x main loop)
;   r12 = mask temp inside .slow (r12d)
;   r13 = min_match_len - 1 (r13d)
;   r14 = out (uint32_t*, cur +0, match +OUT_STRIDE, len +2*OUT_STRIDE)
;
; Local stack slots (16 bytes via negative stack_size `-16`):
;   [rsp +  0] = ctx (Pass2Ctx*)
;   [rsp +  8] = max_match_len (uint32_t)
;   [rsp + 12] = limit scratch inside .slow (uint32_t)

%macro P2_STEP 3                ; %1 = label suffix, %2 = unroll index (0/1), %3 = M (32/64)
    mov     r2d, dword [r7 + r0*4 + 4*(PASS2_PREFETCH_DIST+%2)] ; matchpos[j + D2]
    prefetcht0 [r8 + r2]
    prefetcht0 [r8 + r2 + %3 - 1]
    mov     r1d, dword [r7 + r0*4 + 4*%2]                   ; matchpos
    mov     r6d, dword [r7 + r0*4 + CAND_CUR_OFF + 4*%2]    ; curpos
%if %3 == 32
    vmovdqu m0, [r8 + r6]
    vpcmpeqb m0, m0, [r8 + r1]
    vpmovmskb r3d, m0
    inc     r3d                                             ; trailing ones -> trailing zeros
    tzcnt   r3d, r3d                                        ; CF=1 <=> all 32 bytes equal
%else
    vmovdqu m0, [r8 + r6]
    vmovdqu m1, [r8 + r6 + 32]
    vpcmpeqb m0, m0, [r8 + r1]
    vpcmpeqb m1, m1, [r8 + r1 + 32]
    vpmovmskb r3d, m0
    vpmovmskb r4d, m1
    shl     r4, 32
    or      r3, r4
    inc     r3
    tzcnt   r3, r3                                          ; CF=1 <=> all 64 bytes equal
%endif
    jc      .slow%1
.back%1:
    cmp     r6d, dword [r7 + r0*4 + CAND_CUR_OFF + 4*%2 - 4] ; same curpos as previous?
    cmovne  r10d, r13d                                      ; new curpos: best = min_match_len - 1
    mov     dword [r14 + r5*4], r6d                         ; out_cur[k]
    mov     dword [r14 + r5*4 + OUT_STRIDE], r1d            ; out_match[k]
    mov     dword [r14 + r5*4 + 2*OUT_STRIDE], r3d          ; out_len[k]
    cmp     r10d, r3d                                       ; CF = (best < len)
    cmovb   r10d, r3d                                       ; best = max(best, len) (preserves CF)
    adc     r5, 0                                           ; keep record iff len grew
%endmacro

%macro P2_SLOW 2                ; %1 = label suffix, %2 = M (32/64)
ALIGN 16
.slow%1:
    mov     r4d, r9d
    sub     r4d, r6d                                        ; end - cur (>= M >= 32)
    cmp     r4d, dword [rsp + 8]                            ; max_match_len (>= M >= 32)
    jbe     %%lok
    mov     r4d, dword [rsp + 8]
%%lok:
    mov     dword [rsp + 12], r4d                           ; limit (>= 32)
    lea     r2, [r8 + r6]                                   ; src + cur
    lea     r4, [r8 + r1]                                   ; src + match
    mov     r3d, %2                                         ; len = M
%%lp:
    mov     r12d, dword [rsp + 12]
    sub     r12d, r3d                                       ; rem = limit - len
    cmp     r12d, 32
    jb      %%tail
    vmovdqu m0, [r2 + r3]
    vpcmpeqb m0, m0, [r4 + r3]
    vpmovmskb r12d, m0
    inc     r12d
    jnz     %%found
    add     r3d, 32
    jmp     %%lp
%%tail:
    test    r12d, r12d
    jz      .back%1                                         ; rem == 0 -> len == limit
    mov     r3d, dword [rsp + 12]
    sub     r3d, 32                                         ; tail_off = limit - 32 (>= 0, strictly in-bounds)
    vmovdqu m0, [r2 + r3]
    vpcmpeqb m0, m0, [r4 + r3]
    vpmovmskb r12d, m0
    inc     r12d
    jz      %%at_limit
%%found:
    tzcnt   r12d, r12d
    add     r3d, r12d
    jmp     .back%1
%%at_limit:
    mov     r3d, dword [rsp + 12]
    jmp     .back%1
%endmacro

%macro P2_FUNC 3                ; %1 = cglobal base name, %2 = M (32/64), %3 = xmm_regs (1/2)
cglobal %1, 1, 15, %3, -16, ctx
    mov     r11d, dword [r0 + Pass2Ctx.ncand]
    test    r11d, r11d
    jz      .empty

    mov     [rsp + 0], r0
    mov     r8,  [r0 + Pass2Ctx.src]
    mov     r7,  [r0 + Pass2Ctx.cand]
    mov     r14, [r0 + Pass2Ctx.out]
    mov     r9d, dword [r0 + Pass2Ctx.end]
    mov     r6d, dword [r0 + Pass2Ctx.max_match_len]
    mov     dword [rsp + 8], r6d
    mov     r13d, dword [r0 + Pass2Ctx.min_match_len]
    dec     r13d                                            ; min_match_len - 1
    mov     r10d, r13d                                      ; best_len = min_match_len - 1
    xor     r5d, r5d                                        ; k = 0
    xor     r0d, r0d                                        ; j = 0

    and     r11d, -2                                        ; ncand_even
    jz      .tail
ALIGN 32
.loop:
    P2_STEP 0, 0, %2
    P2_STEP 1, 1, %2
    add     r0, 2
    cmp     r0, r11
    jb      .loop

.tail:
    mov     r4, [rsp + 0]
    cmp     r0d, dword [r4 + Pass2Ctx.ncand]
    jae     .done
    P2_STEP t, 0, %2

.done:
    mov     r6, [rsp + 0]
    mov     dword [r6 + Pass2Ctx.nout], r5d
    mov     rax, r5
    RET

.empty:
    mov     dword [r0 + Pass2Ctx.nout], 0
    xor     eax, eax
    RET

    P2_SLOW 0, %2
    P2_SLOW 1, %2
    P2_SLOW t, %2
%endmacro

P2_FUNC opt_mf_pass2_m32, 32, 1
P2_FUNC opt_mf_pass2_m64, 64, 2
