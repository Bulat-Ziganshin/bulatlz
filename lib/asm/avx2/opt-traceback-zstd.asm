; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/avx2/opt-traceback-zstd.asm - AVX2 Backward Traceback (Zstd Pass 4)
;
; Target: x86-64-v3 (AVX2 + BMI1 + BMI2 + LZCNT, tuned for AMD Zen 3),
;         Win64 & SysV via x86inc.asm.
; Exported symbol:
;   bulatlz_asm_traceback_zstd_avx2
;
; Algorithm (bit-exact with C bulatlz_traceback_opt_parser_zstd_block_ex()):
;   - Uses a single scratch YMM register (m0 in standalone wrapper -> 0 XMM
;     callee-saved spills on Win64; factored into TRACEBACK_ZSTD_CORE <ymm>
;     so Pass 3 can later invoke it without clobbering m4..m11).
;   - Handles trailing literals (end_in_lit != 0) once before the main loop via
;     32-byte AVX2 scans (`vmovdqu + vpmovmskb + lzcnt`) using bit 7 (0x80) of
;     best_flags[] (LIT_FROM_M) and the 32-byte readable guard prefix before
;     best_flags[0]. All-literal blocks exit immediately without touching match
;     arrays or out_seqs.
;   - Supports optional sorted side-band long_matches[] (len > 34) via a single
;     `cmp r0d, [rsp + 28]; je %%long_match` check before decoding each match
;     (avoiding any OOB best_flags[cur] read when a final long match crosses
;     past 4096 positions, and skipping first_match/short_dist scans on long matches).
;   - Main loop executes exactly 1 iteration per chosen match (zero pending-match
;     state, zero in_lit branch):
;       * O(1) jump to candidate group via idx = first_match[cur].
;       * Branchless length filtering (`cmovb [rel c_inf_price]`) and forward
;         min-price selection with `cmovbe` (`<=`), matching C's backward `<`
;         tie-breaking bit-for-bit.
;       * Branchless optional short_dist[] check (when short_dist != NULL) with
;         strict `<` (`cmovb`) tie-breaking matching C.
;       * Branchless 0..32-byte preceding literal-run skip (cold loop for >= 33).
;   - Reverses out_seqs[0 .. nseq - 1] in place (12 bytes/entry: qword + dword),
;     writes out_num_seqs / out_last_lits / out_literals, and returns nseq in eax.
; =============================================================================

%include "asm/x64_abi.inc"

SECTION_RODATA 32

ALIGN 4
c_inf_price: dd 0x00020000

SECTION .text

INIT_YMM avx2

; =============================================================================
; Shared core macro: TRACEBACK_ZSTD_CORE <ymm_reg>
;
; Expects:
;   r0             = ctx (TracebackZstdCtx*)
;   [rsp + 0..47]  = 48-byte local scratch frame
;   %1             = single scratch YMM register (m0 standalone / m14 in Pass 3)
;
; Register map inside main loop (15 GPRs: r0..r14):
;   r0  = cur (current position in [0 .. block_len], uint64_t zero-extended)
;   r1  = seq_ptr (struct bzs_sequence*, advances +12 per match)
;   r2  = best_flags (const uint8_t*, 32B readable guard prefix before [0])
;   r3  = first_match (const uint16_t*)
;   r4  = blk_cur (const uint32_t*, UINT32_MAX sentinel at end)
;   r5  = blk_pos (const uint32_t*)
;   r6  = blk_len (const uint32_t*)
;   r7  = prices (const OptParserZstdPrices*, of_prices_lz[0..63] at +0)
;   r8  = len (match length in [3..34] for short matches, or > 34 for long matches)
;   r9  = idx (current index into blk_cur/blk_pos/blk_len) / long_ptr in %%long_match
;   r10 = abs_pos (block_start + cur) / scratch in short_dist check / long end_rel
;   r11 = best_price (initialized to 0x10000 > max uint16_t)
;   r12 = best_dist
;   r13 = dist (in scan) / lit_len (in literal skip) / sv (in short_dist)
;   r14 = scratch (lz / price / slen / lit_tmp)
;
; Local stack frame (`-48`):
;   [rsp +  0] = ctx (TracebackZstdCtx*)
;   [rsp +  8] = short_dist (const uint32_t*, may be NULL)
;   [rsp + 16] = block_start (uint32_t)
;   [rsp + 20] = lits (uint32_t, initialized to block_len, -= len per match)
;   [rsp + 24] = nseq (uint32_t, incremented once per match)
;   [rsp + 28] = next_long_end (uint32_t, 0 when no remaining long matches)
;   [rsp + 32] = long_ptr (const OptZstdLongMatch*, current last long match)
;   [rsp + 40] = long_base (const OptZstdLongMatch*, &long_matches[0])
; =============================================================================
%macro TRACEBACK_ZSTD_CORE 1
    mov     r8d, dword [r0 + TracebackZstdCtx.block_len]
    test    r8d, r8d
    jz      %%empty_block

    mov     [rsp + 0], r0                               ; save ctx
    mov     r2,  [r0 + TracebackZstdCtx.best_flags]
    mov     r1,  [r0 + TracebackZstdCtx.out_seqs]
    mov     r3,  [r0 + TracebackZstdCtx.first_match]
    mov     r4,  [r0 + TracebackZstdCtx.blk_cur]
    mov     r5,  [r0 + TracebackZstdCtx.blk_pos]
    mov     r6,  [r0 + TracebackZstdCtx.blk_len]
    mov     r7,  [r0 + TracebackZstdCtx.prices]
    mov     r9,  [r0 + TracebackZstdCtx.short_dist]
    mov     [rsp + 8], r9                               ; short_dist (NULL when N != 3)
    mov     r9d, dword [r0 + TracebackZstdCtx.block_start]
    mov     dword [rsp + 16], r9d                       ; block_start
    mov     dword [rsp + 20], r8d                       ; lits = block_len
    mov     dword [rsp + 24], 0                         ; nseq = 0

    mov     r9d, dword [r0 + TracebackZstdCtx.num_long_matches]
    test    r9d, r9d
    jz      %%no_long_matches
    mov     r10, [r0 + TracebackZstdCtx.long_matches]
    mov     [rsp + 40], r10                             ; long_base = &long_matches[0]
    dec     r9d                                         ; last = num_long_matches - 1
    lea     r11d, [r9 + r9*2]                           ; last * 3 (zero-extended)
    lea     r10,  [r10 + r11*4]                         ; long_ptr = &long_matches[last]
    mov     [rsp + 32], r10
    mov     r11d, dword [r10 + OptZstdLongMatch.end_rel]
    mov     dword [rsp + 28], r11d                      ; next_long_end = long_matches[last].end_rel
    jmp     %%long_init_done
%%no_long_matches:
    mov     dword [rsp + 28], 0                         ; sentinel 0 (never matches cur > 0)
%%long_init_done:

    mov     r9d, dword [r0 + TracebackZstdCtx.end_in_lit]
    mov     r0d, r8d                                    ; r0 = cur = block_len (zero-extended)
    xor     r13d, r13d                                  ; last_lits = 0
    test    r9d, r9d
    jz      %%tail_lit_done

    ; Trailing literal run (1..block_len bytes; best_flags[0] has bit 7 = LIT_FROM_M)
    vmovdqu   %1, [r2 + r0 - 32]
    vpmovmskb r13d, %1
    lzcnt     r13d, r13d                                ; 0..31 (CF=0) or 32 (CF=1)
    jc        %%tail_lit_long
    inc       r13d                                      ; 1..32
    sub       r0, r13                                   ; cur -= last_lits
    jmp       %%tail_lit_done

ALIGN 16
%%tail_lit_long:
    sub       r0, 32
    vmovdqu   %1, [r2 + r0 - 32]
    vpmovmskb r14d, %1
    lzcnt     r14d, r14d                                ; 0..31 (CF=0) or 32 (CF=1)
    lea       r13d, [r13 + r14]                         ; +32 if CF=1, +(0..31) if CF=0 (keeps CF)
    jc        %%tail_lit_long
    inc       r13d                                      ; +1 final byte with LIT_FROM_M
    inc       r14d
    sub       r0, r14

%%tail_lit_done:
    mov     r14, [rsp + 0]                              ; ctx
    mov     dword [r14 + TracebackZstdCtx.out_last_lits], r13d
    test    r0, r0
    jz      %%all_literals
    cmp     r0d, dword [rsp + 28]                       ; final match is a long match?
    je      %%long_match                                ; must precede best_flags[cur] read (cur may > 4096)
    movzx   r8d, byte [r2 + r0]                         ; prime best_flags[cur] for first short match

ALIGN 32
%%match_loop:
    cmp     r0d, dword [rsp + 28]                       ; long match ending at cur?
    je      %%long_match
    ; 1. Decode match length from primed best_flags[cur] in r8d: len = (r8d & 31) + 3
    and     r8d, 31
    sub     r0, 3                                       ; parallel with `and r8d, 31`
    sub     r0, r8                                      ; r0 = cur - len (match start position)
    add     r8d, 3                                      ; r8 = len in [3..34] (zero-extended)
    sub     dword [rsp + 20], r8d                       ; lits -= len

    ; 2. Recover best offset from blk_matches starting at first_match[cur]
    movzx   r9d,  word [r3 + r0*2]                      ; r9 = idx = first_match[cur] (zero-extended)
    mov     r10d, dword [rsp + 16]                      ; block_start
    add     r10d, r0d                                   ; r10 = abs_pos = block_start + cur
    mov     r11d, 0x10000                               ; best_price = sentinel (> max uint16_t)
    xor     r12d, r12d                                  ; best_dist  = 0

    cmp     dword [r4 + r9*4], r10d                     ; blk_cur[idx] == abs_pos?
    jne     %%after_scan

%%match_scan:
    mov     r13d, r10d
    sub     r13d, dword [r5 + r9*4]                     ; dist = abs_pos - blk_pos[idx] (zero-extended)
    lea     r14,  [r13 + 3]                             ; off_base = (uint64_t)dist + 3
    lzcnt   r14,  r14                                   ; lz in [31..61]
    movzx   r14d, word [r7 + r14*2]                     ; price = of_prices_lz[lz] in [0..65535]
    cmp     dword [r6 + r9*4], r8d                      ; CF=1 <=> blk_len[idx] < len
    cmovb   r14d, dword [rel c_inf_price]               ; invalidate if blk_len < len (0x20000)
    cmp     r14d, r11d                                  ; price <= best_price? (BE matches C backward <)
    cmovbe  r11d, r14d
    cmovbe  r12d, r13d
    inc     r9
    cmp     dword [r4 + r9*4], r10d                     ; more matches at abs_pos?
    je      %%match_scan

%%after_scan:
    ; 3. Optional branchless short_dist check (short_len <= 4 guarantees slen < len when len > 4)
    mov     r13, [rsp + 8]                              ; short_dist (constant per block)
    test    r13, r13
    jz      %%short_done
    mov     r13d, dword [r13 + r0*4]                    ; sv = short_dist[cur]
    mov     r14d, r13d
    shr     r14d, 29                                    ; slen = sv >> 29 in [0..4]
    and     r13d, 0x1FFFFFFF                            ; sdist = sv & 0x1FFFFFFF (0 -> lz=62)
    lea     r10,  [r13 + 3]                             ; off_base = (uint64_t)sdist + 3
    lzcnt   r10,  r10                                   ; lz in [31..62]
    movzx   r10d, word [r7 + r10*2]                     ; sprice = of_prices_lz[lz]
    cmp     r14d, r8d                                   ; CF=1 <=> slen < len (covers len > 4 too)
    cmovb   r10d, dword [rel c_inf_price]               ; invalidate if slen < len
    cmp     r10d, r11d                                  ; strict <: sprice < best_price?
    cmovb   r12d, r13d                                  ; best_dist = sdist
%%short_done:

%%write_seq:
    ; 4. Write match_len (+4) and offset (+8) into *seq_ptr
    mov     dword [r1 + 4], r8d                         ; seq->match_len = len
    mov     dword [r1 + 8], r12d                        ; seq->offset    = best_dist

    ; 5. Load best_flags[cur]: bit 5 = MATCH_FROM_L; when 0, bits 0..4 already hold next match len
    movzx   r8d, byte [r2 + r0]
    xor     r13d, r13d                                  ; lit_len = 0
    test    r8d, 0x20                                   ; MATCH_FROM_L?
    jnz     %%has_lit                                   ; preceded by >= 1 literal
    mov     dword [r1 + 0], r13d                        ; seq->lit_len = 0
    add     r1, 12                                      ; seq_ptr += sizeof(bzs_sequence)
    inc     dword [rsp + 24]                            ; ++nseq
    test    r0, r0
    jnz     %%match_loop

    ; 6. Reverse out_seqs[0 .. nseq - 1] in place (12 bytes = qword + dword)
%%reverse_start:
    mov     r14, [rsp + 0]                              ; ctx
    mov     r2,  [r14 + TracebackZstdCtx.out_seqs]      ; lo = &out_seqs[0]
    sub     r1,  12                                     ; hi = &out_seqs[nseq - 1]
    cmp     r2,  r1
    jae     %%reverse_done

ALIGN 16
%%reverse_loop:
    mov     r3,  qword [r2 + 0]
    mov     r4d, dword [r2 + 8]
    mov     r5,  qword [r1 + 0]
    mov     r6d, dword [r1 + 8]
    mov     qword [r2 + 0], r5
    mov     dword [r2 + 8], r6d
    mov     qword [r1 + 0], r3
    mov     dword [r1 + 8], r4d
    add     r2,  12
    sub     r1,  12
    cmp     r2,  r1
    jb      %%reverse_loop

%%reverse_done:
    mov     eax, dword [rsp + 24]                       ; return nseq
    mov     r8d, dword [rsp + 20]                       ; lits
    mov     dword [r14 + TracebackZstdCtx.out_num_seqs], eax
    mov     dword [r14 + TracebackZstdCtx.out_literals], r8d
    RET

ALIGN 16
%%has_lit:
    vmovdqu   %1, [r2 + r0 - 32]                        ; safe for all cur >= 1 (32B guard prefix)
    vpmovmskb r13d, %1
    lzcnt     r13d, r13d                                ; 0..31 (CF=0) or 32 (CF=1)
    jc        %%lit_long
    inc       r13d                                      ; 1..32
    sub       r0, r13                                   ; cur -= lit_len
%%lit_done:
    mov     dword [r1 + 0], r13d                        ; seq->lit_len = lit_len
    add     r1, 12                                      ; seq_ptr += sizeof(bzs_sequence)
    inc     dword [rsp + 24]                            ; ++nseq
    test    r0, r0
    jz      %%reverse_start
    movzx   r8d, byte [r2 + r0]                         ; reload best_flags[cur] after literal skip
    jmp     %%match_loop

%%all_literals:
    mov     r8d, dword [rsp + 20]                       ; lits == block_len
    xor     eax, eax
    mov     dword [r14 + TracebackZstdCtx.out_num_seqs], eax
    mov     dword [r14 + TracebackZstdCtx.out_literals], r8d
    RET

%%empty_block:
    xor     eax, eax
    mov     dword [r0 + TracebackZstdCtx.out_num_seqs], eax
    mov     dword [r0 + TracebackZstdCtx.out_last_lits], eax
    mov     dword [r0 + TracebackZstdCtx.out_literals], eax
    RET

ALIGN 16
%%lit_long:
    sub       r0, 32
    vmovdqu   %1, [r2 + r0 - 32]
    vpmovmskb r14d, %1
    lzcnt     r14d, r14d                                ; 0..31 (CF=0) or 32 (CF=1)
    lea       r13d, [r13 + r14]                         ; +32 if CF=1, +(0..31) if CF=0 (keeps CF)
    jc        %%lit_long
    inc       r13d                                      ; +1 final byte with LIT_FROM_M
    inc       r14d
    sub       r0, r14
    jmp       %%lit_done

ALIGN 16
%%long_match:
    mov     r9,   [rsp + 32]                            ; long_ptr = &long_matches[w]
    mov     r8d,  dword [r9 + OptZstdLongMatch.len]     ; len (> 34, zero-extended)
    mov     r12d, dword [r9 + OptZstdLongMatch.dist]    ; best_dist (>= 1)
    sub     r0,   r8                                    ; cur -= len (match start p - stretch_start)
    sub     dword [rsp + 20], r8d                       ; lits -= len
    cmp     r9,   [rsp + 40]                            ; long_ptr == long_base (index 0)?
    je      %%long_exhausted
    sub     r9,   OptZstdLongMatch_size                 ; long_ptr -= 12
    mov     [rsp + 32], r9
    mov     r10d, dword [r9 + OptZstdLongMatch.end_rel]
    mov     dword [rsp + 28], r10d                      ; next_long_end = long_matches[w - 1].end_rel
    jmp     %%write_seq
%%long_exhausted:
    mov     dword [rsp + 28], 0                         ; no more long matches
    jmp     %%write_seq
%endmacro

cglobal traceback_zstd, 1, 15, 1, -48, ctx
    TRACEBACK_ZSTD_CORE m0
