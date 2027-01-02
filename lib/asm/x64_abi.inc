; SPDX-License-Identifier: MIT
; Copyright (c) 2026 Bulat Ziganshin

; =============================================================================
; lib/asm/x64_abi.inc - Shared x86-64 NASM ABI config and struct layouts
;
; ISA-independent (shared by SSE4 / AVX2 / AVX-512 kernels).
; Must match lib/asm/x64_abi.h section-for-section, field-for-field, byte-for-byte.
; Definitions are grouped by the ASM kernel file that consumes them.
;
; Assemble with `-Ilib/` so NASM resolves `%include` paths relative to `lib/`:
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-pass1.asm -o opt-mf-pass1.obj
;   nasm -f win64 -Ilib/ lib/asm/avx2/opt-mf-pass2.asm -o opt-mf-pass2.obj
; =============================================================================

%ifndef ARCH_X86_64
    %define ARCH_X86_64 1
%endif
%ifndef ARCH_X86_32
    %define ARCH_X86_32 0
%endif
%ifndef STACK_ALIGNMENT
    %define STACK_ALIGNMENT 16
%endif
%ifndef private_prefix
    %define private_prefix bulatlz_asm
%endif
%ifidn __OUTPUT_FORMAT__, macho64
    ; Mach-O C ABI prepends '_' to symbols; x86inc.asm enables HAVE_PRIVATE_EXTERN 1
    ; automatically on NASM >= 2.14 so cglobal/const symbols emit as private_extern.
    %ifndef PREFIX
        %define PREFIX
    %endif
%endif
%ifnidn __OUTPUT_FORMAT__, win64
    %ifndef PIC
        %define PIC 1
    %endif
%endif

%include "3rd-party/x86inc.asm"

; =============================================================================
; lib/asm/avx2/opt-mf-pass1.asm & lib/asm/avx2/opt-mf-pass1-insert.asm
;   Full Pass 1:
;     N=5 (hbuf): bulatlz_asm_opt_mf_pass1_l5_w8_avx2, bulatlz_asm_opt_mf_pass1_l5_w16_avx2,
;                 bulatlz_asm_opt_mf_pass1_l5_w32_avx2
;     N=4 (D=2):  bulatlz_asm_opt_mf_pass1_l4_w8_avx2, bulatlz_asm_opt_mf_pass1_l4_w16_avx2,
;                 bulatlz_asm_opt_mf_pass1_l4_w32_avx2
;   Insert-only Pass 1 (prefix warmup; hbuf/cand/lut/cap/dictsize unused):
;     N=5 (ring): bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2,
;                 bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2,
;                 bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2
;     N=4 (D=2):  bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2,
;                 bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2,
;                 bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2
; =============================================================================

; Input overrun contract: Pass 1 lookahead qword loads (`cur + PASS1_PREFETCH_DIST + step`)
; read up to 71 B past `end` (l5_w8/w16), 39 B (l5_w32), or 6 B (l4_*), staying well within
; BULATLZ_RECOMMENDED_INPUT_OVERRUN (128 B) in lib/common/pipeline_utils.h.
%define HASH5_K64 0xB97F4A7C15000000 ; low 40 bits of golden-ratio const << 24 (5-byte hash)
%define HASH4_K32 0x9E3779B1         ; 32-bit Fibonacci prime multiplier (4-byte hash)
%ifndef PASS1_PREFETCH_DIST
    %define PASS1_PREFETCH_DIST 64   ; Pass 1 N=5 W=8/16 prefetch distance (positions)
%endif
%ifndef PASS1_W32_PREFETCH_DIST
    %define PASS1_W32_PREFETCH_DIST 32 ; Pass 1 N=5 W=32 prefetch distance (8 KiB in flight = 32 x 256B)
%endif
%define CAND_CUR_OFF 16384           ; cand_cur[] = cand_match[] + 16384 bytes (also used by Pass 2)

; Context struct for Pass 1 2D hash-table match finder (64 bytes).
struc Pass1Ctx
    .src:            resq 1   ; +0
    .table:          resq 1   ; +8
    .hbuf:           resq 1   ; +16 (unused by N=4 D=2 kernels)
    .cand:           resq 1   ; +24 (cand_match at +0, cand_cur at +CAND_CUR_OFF)
    .lut:            resq 1   ; +32 (4096 B: perm[256][8] bytes + cnt_bytes[256] qwords)
    .cur:            resd 1   ; +40 (in/out current position)
    .end:            resd 1   ; +44 (exclusive end position)
    .cap:            resd 1   ; +48 (candidate capacity, >= unroll*W and < CAND_CUR_OFF/4)
    .shift:          resd 1   ; +52 ((N==4 ? 32 : 64) - HB - log2(W); qword row offsets with *8 SIB scale)
    .ncand:          resd 1   ; +56 (out: candidates emitted)
    .dictsize:       resd 1   ; +60 (dictionary window; rejects pos == 0 and cur - pos >= dictsize)
endstruc

%if Pass1Ctx_size != 64
    %error "Pass1Ctx_size mismatch with lib/asm/x64_abi.h (expected 64)"
%endif

; =============================================================================
; lib/asm/avx2/opt-mf-table-age.asm
;   bulatlz_asm_opt_mf_age_w8_avx2, bulatlz_asm_opt_mf_age_w16_avx2,
;   bulatlz_asm_opt_mf_age_w32_avx2
;   Direct 3-argument ABI: (uint8_t* table, uint64_t rows, uint32_t delta)
;   No context struct; Pass 1/2/3 contexts allow wrapped/virtual `src` bases.
; =============================================================================

; =============================================================================
; lib/asm/avx2/opt-mf-pass2.asm
;   bulatlz_asm_opt_mf_pass2_m32_avx2, bulatlz_asm_opt_mf_pass2_m64_avx2
; =============================================================================

%ifndef PASS2_PREFETCH_DIST
    %define PASS2_PREFETCH_DIST 64   ; Pass 2 prefetch distance (candidates)
%endif
%define OUT_STRIDE 65600             ; 16400 u32 (+64 B avoids 4K/64K aliasing); out_match at +OUT_STRIDE, out_len at +2*OUT_STRIDE

; Context struct for Pass 2 SoA candidate verifier & Pareto filter (48 bytes).
; Zero overrun bytes past `end` are read provided every candidate satisfies
; `curpos <= end - M`, `matchpos < curpos`, and prefetch sentinels satisfy `<= end - M`.
struc Pass2Ctx
    .src:            resq 1   ; +0
    .cand:           resq 1   ; +8  (cand_match at +0, cand_cur at +CAND_CUR_OFF)
    .out:            resq 1   ; +16 (out_cur at +0, out_match at +OUT_STRIDE, out_len at +2*OUT_STRIDE)
    .ncand:          resd 1   ; +24 (number of candidates)
    .end:            resd 1   ; +28 (logical end of src)
    .max_match_len:  resd 1   ; +32 (>= M)
    .min_match_len:  resd 1   ; +36 (>= 1)
    .nout:           resd 1   ; +40 (out: Pareto-optimal matches emitted)
    ._pad:           resd 1   ; +44
endstruc

%if Pass2Ctx_size != 48
    %error "Pass2Ctx_size mismatch with lib/asm/x64_abi.h (expected 48)"
%endif

; =============================================================================
; Shared Pass 3 inline 3..4-byte short-match hash table (`ht3`)
; =============================================================================

%define HASH3_K32                    0x35A7BD00 ; (506832829 << 8): ZSTD_hash3 multiplier (byte 3 drops out mod 2^32)
%define OPT_HT3_SHORT_MAX_LEN        4
%define OPT_HT3_SHORT_LEN_PACK_SHL   26         ; (len * 8) << 26 == len << 29 (bits 29..31 of short_dist[])
%define OPT_HT3_S3_PREFETCH_DIST     2

; =============================================================================
; lib/asm/avx2/opt-parser-deflate.asm
;   bulatlz_asm_opt_parser_deflate_k2_avx2
;   bulatlz_asm_opt_parser_deflate_k3_avx2
;   bulatlz_asm_opt_parser_deflate_k4_avx2
;   bulatlz_asm_opt_parser_deflate_k5_avx2
;   bulatlz_asm_opt_parser_deflate_s3_k2_avx2
;   bulatlz_asm_opt_parser_deflate_s3_k3_avx2
;   bulatlz_asm_opt_parser_deflate_s3_k4_avx2
;   bulatlz_asm_opt_parser_deflate_s3_k5_avx2
; =============================================================================

%define OPT_PARSER_MAX_LEN        32
%define OPT_PARSER_RENORM_CHUNK   4096
%define OPT_PARSER_INV_M_ZERO_OFF 256 ; byte offset from .inv_m to row 0 (8 leading 32B rows -8..-1)

; Fixed price tables + inverted length masks for DEFLATE optimal parser (2592 bytes).
struc OptParserPrices
    .dist_prices:    resw 64  ; +0    (128 B)
    .lit_prices:     resd 256 ; +128  (1024 B)
    .len_packed:     resd 32  ; +1152 (128 B: e0 +0, o0 +32, e1 +64, o1 +96)
    .inv_m:          resw 656 ; +1280 (1312 B: inv_m[-8..32], row 0 at +1536)
endstruc

%if OptParserPrices_size != 2592
    %error "OptParserPrices_size mismatch with lib/asm/x64_abi.h (expected 2592)"
%endif

; Streaming context struct for AVX2 DEFLATE optimal parser (208 bytes).
struc OptParserCtx
    .src:            resq 1   ; +0
    .matches:        resq 1   ; +8   (cur at +0, pos at +OUT_STRIDE, len at +2*OUT_STRIDE)
    .prices:         resq 1   ; +16
    .cost_base:      resq 1   ; +24  (in/out accumulated renormalized base cost)
    .pos_start:      resd 1   ; +32  (inclusive start position)
    .pos_end:        resd 1   ; +36  (exclusive end position)
    .match_idx:      resd 1   ; +40  (in/out match index)
    .short_max_dist: resd 1   ; +44  (s3 only: max allowed short-match dist <= 0x1FFFFFFF)
    .dp:             resd 32  ; +48  (in/out Modulo-2 interleaved DP window, 128 B)
    .best_len:       resq 1   ; +176 (out: best_len_raw[pos_end - pos_start])
    .ht3:            resq 1   ; +184 (s3 only: (1 << (32 - ht3_shift))-entry 8B table {pos_p1, data4})
    .short_dist:     resq 1   ; +192 (s3 only: out packed (short_len << 29) | dist)
    .ht3_shift:      resd 1   ; +200 (s3 only: 32 - ht3_bits in [8..31])
    ._pad:           resd 1   ; +204
endstruc

%if OptParserCtx_size != 208
    %error "OptParserCtx_size mismatch with lib/asm/x64_abi.h (expected 208)"
%endif

; =============================================================================
; lib/asm/avx2/opt-parser-zstd.asm
;   bulatlz_asm_opt_parser_zstd_k2_avx2
;   bulatlz_asm_opt_parser_zstd_k3_avx2
;   bulatlz_asm_opt_parser_zstd_k4_avx2
;   bulatlz_asm_opt_parser_zstd_k5_avx2
;   bulatlz_asm_opt_parser_zstd_s3_k2_avx2
;   bulatlz_asm_opt_parser_zstd_s3_k3_avx2
;   bulatlz_asm_opt_parser_zstd_s3_k4_avx2
;   bulatlz_asm_opt_parser_zstd_s3_k5_avx2
; =============================================================================

%define OPT_ZSTD_NUM_ML_CODES        53
%define OPT_ZSTD_MAX_LEN             34
%define OPT_ZSTD_MAX_LL              128
%define OPT_ZSTD_LONG_MATCH_CAP      128
%define OPT_ZSTD_HT3_SKIP_WARMUP     64
%define OPT_ZSTD_INF_STATE           0x40000000

; Side-band long-match entry (> 34 bytes) written by Pass 3 and consumed by Pass 4 traceback (12 bytes).
struc OptZstdLongMatch
    .end_rel:        resd 1    ; +0  ((p + len) - stretch_start)
    .len:            resd 1    ; +4  (actual match length > 34)
    .dist:           resd 1    ; +8  (match distance >= 1)
endstruc

%if OptZstdLongMatch_size != 12
    %error "OptZstdLongMatch_size mismatch with lib/asm/x64_abi.h (expected 12)"
%endif

; Fixed 4-alphabet RFC 8878 price tables + inverted length masks for Zstd optimal parser (3840 bytes).
struc OptParserZstdPrices
    .of_prices_lz:   resw 64   ; +0    (128 B: indexed by lzcnt64(dist + 3))
    .lit_prices:     resd 256  ; +128  (1024 B: lit_price << 5)
    .ml_packed:      resd 32   ; +1152 (128 B: Modulo-2 (ml_price << 5) | (len - 3), len 3..34)
    .ll_prices:      resd 129  ; +1280 (516 B: ll_price(k) << 5, k = 0..128)
    .diff_ll:        resd 129  ; +1796 (516 B: signed ll_prices[k+1] - ll_prices[k], [128] = 0)
    ._pad:           resd 6    ; +2312 (24 B: pad to 32-byte multiple)
    .inv_m:          resw 688  ; +2336 (1376 B: inv_m[-8..34], row 0 at +2592)
    .ml_code_prices: resw 64   ; +3712 (128 B: RFC 8878 ML code [0..52] Q8 price, unshifted)
endstruc

%if OptParserZstdPrices_size != 3840
    %error "OptParserZstdPrices_size mismatch with lib/asm/x64_abi.h (expected 3840)"
%endif

; Streaming context struct for 2-state AVX2 Zstd optimal parser (256 bytes).
struc OptParserZstdCtx
    .src:              resq 1  ; +0
    .matches:          resq 1  ; +8   (cur at +0, pos at +OUT_STRIDE, len at +2*OUT_STRIDE)
    .prices:           resq 1  ; +16
    .cost_base:        resq 1  ; +24  (in/out accumulated renormalized base cost)
    .pos_start:        resd 1  ; +32  (inclusive start position)
    .pos_end:          resd 1  ; +36  (exclusive end position)
    .match_idx:        resd 1  ; +40  (in/out match index)
    .dp_M_cur:         resd 1  ; +44  (in/out dp_M[pos])
    .dp_M_p1:          resd 1  ; +48  (in/out dp_M[pos + 1])
    .dp_L:             resd 1  ; +52  (in/out dp_L[pos], incl. ll_prices[litlen])
    .litlen:           resd 1  ; +56  (in/out literal run length in [0..128])
    .short_max_dist:   resd 1  ; +60  (s3 only: max allowed short-match dist <= 0x1FFFFFFF)
    .dp:               resd 32 ; +64  (in/out Modulo-2 dp_M[pos+2 .. pos+33], 128 B)
    .best_flags:       resq 1  ; +192 (out: best_flags[pos_end - pos_start])
    .ht3:              resq 1  ; +200 (s3 only: (1 << (32 - ht3_shift))-entry 8B table {pos_p1, data4})
    .short_dist:       resq 1  ; +208 (s3 only: out packed (short_len << 29) | dist)
    .ht3_shift:        resd 1  ; +216 (s3 only: 32 - ht3_bits in [8..31])
    ._pad:             resd 1  ; +220
    .first_match:      resq 1  ; +224 (out: uint16_t first_match[pos_end - pos_start], entry match_idx)
    .long_matches:     resq 1  ; +232 (out: stretch long-match buffer)
    .stretch_start:    resd 1  ; +240 (logical start position of current stretch)
    .block_end:        resd 1  ; +244 (exclusive logical end of current block >= pos_end)
    .pos_cur:          resd 1  ; +248 (out: reached logical position)
    .long_match_count: resd 1  ; +252 (in/out: entries written to long_matches[])
endstruc

%if OptParserZstdCtx_size != 256
    %error "OptParserZstdCtx_size mismatch with lib/asm/x64_abi.h (expected 256)"
%endif

; =============================================================================
; lib/asm/avx2/opt-traceback-zstd.asm
;   bulatlz_asm_traceback_zstd_avx2
; =============================================================================

; Context struct for AVX2 Zstd backward traceback (104 bytes).
struc TracebackZstdCtx
    .best_flags:       resq 1  ; +0   (best_flags[0..block_len] with 32B guard prefix)
    .first_match:      resq 1  ; +8   (const uint16_t* first_match[0..block_len-1])
    .blk_cur:          resq 1  ; +16  (SoA match cur[] with UINT32_MAX sentinel)
    .blk_pos:          resq 1  ; +24  (SoA match pos[])
    .blk_len:          resq 1  ; +32  (SoA match len[])
    .short_dist:       resq 1  ; +40  (optional short_dist[0..block_len-1], NULL when N != 3)
    .prices:           resq 1  ; +48  (OptParserZstdPrices*, reads of_prices_lz[0..63] at +0)
    .out_seqs:         resq 1  ; +56  (preallocated >= block_len / 3 + 2 bzs_sequence entries)
    .block_start:      resd 1  ; +64  (logical start position of this block)
    .block_len:        resd 1  ; +68  (block length in bytes)
    .end_in_lit:       resd 1  ; +72  (0 = end in match, non-zero = end in literal)
    .out_num_seqs:     resd 1  ; +76  (out: number of sequences written)
    .out_last_lits:    resd 1  ; +80  (out: trailing literals after last match)
    .out_literals:     resd 1  ; +84  (out: total literal bytes in block)
    .long_matches:     resq 1  ; +88  (optional sorted long matches, NULL when count == 0)
    .num_long_matches: resd 1  ; +96  (number of entries in long_matches[])
    ._pad:             resd 1  ; +100
endstruc

%if TracebackZstdCtx_size != 104
    %error "TracebackZstdCtx_size mismatch with lib/asm/x64_abi.h (expected 104)"
%endif
