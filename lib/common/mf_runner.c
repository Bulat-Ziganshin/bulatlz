/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Bulat Ziganshin */

#include "pipeline_common.h"

#ifdef BULATLZ_HAS_ASM

#include <string.h>

static inline size_t mf_min_size(size_t a, size_t b) {
    return (a < b) ? a : b;
}

static inline uint32_t mf_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

static inline uint32_t mf_sat_sub_u32(uint32_t a, uint32_t b) {
    return (a > b) ? (a - b) : 0u;
}

static bulatlz_pass1_kernel_fn pass1_select_kernel(uint32_t N, uint32_t W) {
    if (W == 8u) {
        return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_l4_w8_avx2 : &bulatlz_asm_opt_mf_pass1_l5_w8_avx2;
    }
    if (W == 16u) {
        return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_l4_w16_avx2 : &bulatlz_asm_opt_mf_pass1_l5_w16_avx2;
    }
    return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_l4_w32_avx2 : &bulatlz_asm_opt_mf_pass1_l5_w32_avx2;
}

static bulatlz_pass1_kernel_fn pass1_select_insert_kernel(uint32_t N, uint32_t W) {
    if (W == 8u) {
        return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_insert_l4_w8_avx2
                         : &bulatlz_asm_opt_mf_pass1_insert_l5_w8_avx2;
    }
    if (W == 16u) {
        return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_insert_l4_w16_avx2
                         : &bulatlz_asm_opt_mf_pass1_insert_l5_w16_avx2;
    }
    return (N == 4u) ? &bulatlz_asm_opt_mf_pass1_insert_l4_w32_avx2
                     : &bulatlz_asm_opt_mf_pass1_insert_l5_w32_avx2;
}

static bulatlz_table_age_kernel_fn table_select_age_kernel(uint32_t W) {
    if (W == 8u) {
        return &bulatlz_asm_opt_mf_age_w8_avx2;
    }
    if (W == 16u) {
        return &bulatlz_asm_opt_mf_age_w16_avx2;
    }
    return &bulatlz_asm_opt_mf_age_w32_avx2;
}

static inline uint32_t clamp_eff_overrun(const uint8_t* buf_end, size_t src_overrun) {
    size_t       cap      = (size_t)BULATLZ_RECOMMENDED_INPUT_OVERRUN;
    const size_t addr_rem = (size_t)(UINTPTR_MAX - (uintptr_t)buf_end);
    if (cap > addr_rem) {
        cap = addr_rem;
    }
    return (uint32_t)((src_overrun < cap) ? src_overrun : cap);
}

static inline uint32_t pass1_tag_tail(uint32_t N) {
    return (N == 5u) ? 7u : 6u;
}

static inline uint32_t pass1_asm_margin(uint32_t N, uint32_t W) {
    if (N == 4u) {
        return 6u;
    }
    return (W == 32u) ? (BULATLZ_PASS1_W32_PREFETCH_DIST + 7u)
                      : (BULATLZ_PASS1_PREFETCH_DIST + 7u);
}

static inline uint32_t pass1_calc_asm_end(uint32_t logical_end,
                                          uint32_t genuine_end,
                                          uint32_t eff_overrun,
                                          uint32_t N,
                                          uint32_t W) {
    const uint64_t read_end   = (uint64_t)logical_end + (uint64_t)eff_overrun;
    const uint64_t margin     = (uint64_t)pass1_asm_margin(N, W);
    const uint64_t safe_end64 = (read_end > margin) ? (read_end - margin) : 0u;
    return (safe_end64 < (uint64_t)genuine_end) ? (uint32_t)safe_end64 : genuine_end;
}

typedef struct mf_chunk_bounds {
    uint32_t logical_end;
    uint32_t genuine_end;
    uint32_t ins_genuine_end;
    uint32_t ins_end;
} mf_chunk_bounds;

static inline mf_chunk_bounds mf_calc_chunk_bounds(uint32_t src_offset,
                                                   size_t   src_size,
                                                   uint32_t N,
                                                   bool     is_final) {
    mf_chunk_bounds b;
    uint32_t        match_end;
    b.logical_end     = src_offset + (uint32_t)src_size;
    b.genuine_end     = mf_sat_sub_u32(b.logical_end, pass1_tag_tail(N));
    match_end         = (b.logical_end >= N) ? (b.logical_end - (N - 1u)) : 0u;
    b.ins_genuine_end = mf_min_u32(src_offset, b.genuine_end);
    b.ins_end         = is_final ? mf_min_u32(src_offset, match_end) : b.ins_genuine_end;
    return b;
}

static inline uint32_t pass1_hash_qoff_c(const uint8_t* real_buf,
                                         uint32_t       buf_logical_start,
                                         uint32_t       pos,
                                         uint32_t       N,
                                         uint32_t       W,
                                         uint32_t       shift) {
    const uint8_t* const p = real_buf + (pos - buf_logical_start);
    if (N == 4u) {
        uint32_t v4;
        memcpy(&v4, p, sizeof(v4));
        return ((uint32_t)(v4 * BULATLZ_HASH4_K32) >> shift) & ~(W - 1u);
    } else {
        uint32_t lo4;
        uint64_t low40;
        uint64_t h;
        memcpy(&lo4, p, sizeof(lo4));
        low40 = (uint64_t)lo4 | ((uint64_t)p[4] << 32);
        h     = (low40 * BULATLZ_HASH5_K64) >> shift;
        return (uint32_t)h & ~(W - 1u);
    }
}

static inline uint32_t pass1_load_tag_c(const uint8_t* real_buf,
                                        uint32_t       buf_logical_start,
                                        uint32_t       logical_end,
                                        uint32_t       pos,
                                        uint32_t       N) {
    const uint32_t       tag_pos = pos + (N - 1u);
    const uint8_t* const p       = real_buf + (tag_pos - buf_logical_start);
    const uint32_t       avail   = logical_end - tag_pos;
    if (avail >= 4u) {
        uint32_t cd;
        memcpy(&cd, p, sizeof(cd));
        return cd;
    }
    {
        uint32_t cd = 0u;
        uint32_t b;
        for (b = 0u; b < avail; ++b) {
            cd |= (uint32_t)p[b] << (b * 8u);
        }
        return cd;
    }
}

static inline uint32_t pass1_row_get_tag_c(const uint32_t* row_data, uint32_t W, uint32_t i) {
    if (W == 8u) {
        return row_data[i];
    }
    if (W == 16u) {
        return row_data[((i & 1u) << 3) | (i >> 1)];
    }
    return row_data[((i & 3u) << 3) | (i >> 2)];
}

static inline void pass1_row_insert_c(uint32_t* row_pos,
                                      uint32_t* row_data,
                                      uint32_t  W,
                                      uint32_t  cur,
                                      uint32_t  cd) {
    memmove(row_pos + 1, row_pos, (size_t)(W - 1u) * sizeof(uint32_t));
    row_pos[0] = cur;

    if (W == 8u) {
        memmove(row_data + 1, row_data, 7u * sizeof(uint32_t));
        row_data[0] = cd;
    } else if (W == 16u) {
        uint32_t old_odd[7];
        memcpy(old_odd, row_data + 8, sizeof(old_odd));
        memcpy(row_data + 8, row_data, 8u * sizeof(uint32_t));
        row_data[0] = cd;
        memcpy(row_data + 1, old_odd, sizeof(old_odd));
    } else {
        uint32_t old_d3[7];
        memcpy(old_d3, row_data + 24, sizeof(old_d3));
        memcpy(row_data + 24, row_data + 16, 8u * sizeof(uint32_t));
        memcpy(row_data + 16, row_data + 8,  8u * sizeof(uint32_t));
        memcpy(row_data + 8,  row_data,      8u * sizeof(uint32_t));
        row_data[0] = cd;
        memcpy(row_data + 1, old_d3, sizeof(old_d3));
    }
}

static void pass1_insert_tail_c(bulatlz_mf_workspace*          ws,
                                const bulatlz_resolved_params* p,
                                const uint8_t*                 real_buf,
                                uint32_t                       buf_logical_start,
                                uint32_t                       logical_end,
                                uint32_t                       cur,
                                uint32_t                       end) {
    uint8_t* const table = bulatlz_aligned_buf_u8(&ws->hashtable);
    const uint32_t N     = p->pass1_min_match_len;
    const uint32_t W     = p->chain_len;
    const uint32_t shift = p->hash_shift;
    uint32_t       pos;

    if (cur >= end) {
        return;
    }
    for (pos = cur; pos < end; ++pos) {
        const uint32_t  qoff     = pass1_hash_qoff_c(real_buf, buf_logical_start, pos, N, W, shift);
        const uint32_t  cd       = pass1_load_tag_c(real_buf, buf_logical_start, logical_end, pos, N);
        uint32_t* const row_pos  = (uint32_t*)(void*)(table + ((size_t)qoff << 3));
        uint32_t* const row_data = row_pos + W;
        pass1_row_insert_c(row_pos, row_data, W, pos, cd);
    }
    bulatlz_ws_mark_table_dirty(ws);
}

static void pass1_run_insert(bulatlz_mf_workspace*          ws,
                             const bulatlz_resolved_params* p,
                             uintptr_t                      src_virt_base,
                             uint32_t                       cur,
                             uint32_t                       end) {
    const bulatlz_pass1_kernel_fn p1_ins = pass1_select_insert_kernel(p->pass1_min_match_len, p->chain_len);
    bulatlz_pass1_ctx             c1;
    if (cur >= end) {
        return;
    }
    memset(&c1, 0, sizeof(c1));
    c1.src   = (const uint8_t*)src_virt_base;
    c1.table = bulatlz_aligned_buf_u8(&ws->hashtable);
    c1.cur   = cur;
    c1.end   = end;
    c1.shift = p->hash_shift;
    (void)p1_ins(&c1);
    bulatlz_ws_mark_table_dirty(ws);
}

static void pass1_run_insert_safe(bulatlz_mf_workspace*          ws,
                                  const bulatlz_resolved_params* p,
                                  uintptr_t                      src_virt_base,
                                  const uint8_t*                 real_buf,
                                  uint32_t                       buf_logical_start,
                                  uint32_t                       logical_end,
                                  uint32_t                       genuine_end,
                                  uint32_t                       eff_overrun,
                                  uint32_t                       cur,
                                  uint32_t                       end) {
    uint32_t bulk_end;
    if (cur >= end) {
        return;
    }
    bulk_end = pass1_calc_asm_end(logical_end, genuine_end, eff_overrun, p->pass1_min_match_len, p->chain_len);
    if (bulk_end > end) {
        bulk_end = end;
    }
    if (cur < bulk_end) {
        pass1_run_insert(ws, p, src_virt_base, cur, bulk_end);
        cur = bulk_end;
    }
    if (cur < end) {
        pass1_insert_tail_c(ws, p, real_buf, buf_logical_start, logical_end, cur, end);
    }
}

static size_t pass1_tail_c(bulatlz_mf_workspace*          ws,
                           const bulatlz_resolved_params* p,
                           const uint8_t*                 real_buf,
                           uint32_t                       buf_logical_start,
                           uint32_t                       logical_end,
                           uint32_t*                      cur,
                           uint32_t                       end,
                           uint32_t                       cap,
                           bool                           allow_insert) {
    uint8_t* const  table    = bulatlz_aligned_buf_u8(&ws->hashtable);
    uint32_t* const cm       = bulatlz_aligned_buf_u32(&ws->candidates);
    uint32_t* const cc       = cm + BULATLZ_CAND_STRIDE_U32;
    const uint32_t  N        = p->pass1_min_match_len;
    const uint32_t  W        = p->chain_len;
    const uint32_t  shift    = p->hash_shift;
    const uint32_t  dictsize = p->dict_size;
    const size_t    max_nc   = (size_t)(cap - W);
    uint32_t        pos      = *cur;
    size_t          ncand    = 0u;

    while (pos < end && ncand <= max_nc) {
        const uint32_t  qoff     = pass1_hash_qoff_c(real_buf, buf_logical_start, pos, N, W, shift);
        const uint32_t  cd       = pass1_load_tag_c(real_buf, buf_logical_start, logical_end, pos, N);
        uint32_t* const row_pos  = (uint32_t*)(void*)(table + ((size_t)qoff << 3));
        uint32_t* const row_data = row_pos + W;
        const uint32_t  min_pos  = (pos > dictsize) ? (pos - dictsize) : 0u;
        uint32_t        max_l    = 0u;
        uint32_t        i;

        for (i = 0u; i < W; ++i) {
            const uint32_t rpos = row_pos[i];
            uint32_t       d;
            uint32_t       L;
            if (rpos <= min_pos) {
                break;
            }
            d = pass1_row_get_tag_c(row_data, W, i) ^ cd;
            L = (d != 0u) ? (bulatlz_ctz32(d) >> 3) : 4u;
            if (L > max_l || L == 4u) {
                cm[ncand] = rpos;
                cc[ncand] = pos;
                ++ncand;
                if (L > max_l) {
                    max_l = L;
                }
            }
        }
        if (allow_insert) {
            pass1_row_insert_c(row_pos, row_data, W, pos, cd);
        }
        ++pos;
    }

    if (allow_insert && pos > *cur) {
        bulatlz_ws_mark_table_dirty(ws);
    }
    *cur = pos;
    return ncand;
}

static size_t pass2_tail_c(const uint8_t*  real_buf,
                           uint32_t        buf_logical_start,
                           uint32_t        logical_end,
                           const uint32_t* cand_match,
                           const uint32_t* cand_cur,
                           size_t          ncand,
                           uint32_t*       out_cur,
                           uint32_t*       out_match,
                           uint32_t*       out_len,
                           uint32_t        min_match_len,
                           uint32_t        max_match_len) {
    uint32_t prev_cur = UINT32_MAX;
    uint32_t best_len = min_match_len - 1u;
    size_t   k        = 0u;
    size_t   j;

    for (j = 0u; j < ncand; ++j) {
        const uint32_t       curpos   = cand_cur[j];
        const uint32_t       matchpos = cand_match[j];
        const uint32_t       avail    = logical_end - curpos;
        const uint32_t       limit    = (avail < max_match_len) ? avail : max_match_len;
        const uint8_t* const pc       = real_buf + (curpos - buf_logical_start);
        const uint8_t* const pm       = real_buf + (matchpos - buf_logical_start);
        uint32_t             len      = 0u;

        while (limit - len >= 8u) {
            uint64_t a;
            uint64_t b;
            uint64_t diff;
            memcpy(&a, pc + len, sizeof(a));
            memcpy(&b, pm + len, sizeof(b));
            diff = a ^ b;
            if (diff != 0u) {
                len += bulatlz_ctz64(diff) >> 3;
                goto matched;
            }
            len += 8u;
        }
        while (len < limit && pc[len] == pm[len]) {
            ++len;
        }

    matched:
        if (curpos != prev_cur) {
            prev_cur = curpos;
            best_len = min_match_len - 1u;
        }
        if (len > best_len) {
            out_cur[k]   = curpos;
            out_match[k] = matchpos;
            out_len[k]   = len;
            best_len     = len;
            ++k;
        }
    }
    return k;
}

bulatlz_status bulatlz_pipeline_prepare_chunk(bulatlz_mf_workspace* ws,
                                              const uint8_t*        buf,
                                              size_t                prefix_size,
                                              size_t                src_size,
                                              size_t                src_overrun,
                                              bool                  is_final,
                                              bulatlz_chunk_plan*   out) {
    const bulatlz_stream_state* const    s           = &ws->stream;
    const bulatlz_resolved_params* const p           = &s->params;
    const uint32_t                       N           = p->pass1_min_match_len;
    const uint32_t                       eff_prefix  = (p->dict_size <= 1u)
                                                           ? 0u
                                                           : (uint32_t)mf_min_size(prefix_size, (size_t)p->dict_size);
    const uint8_t* const                 src_ptr     = buf + prefix_size;
    const uint8_t* const                 real_base   = src_ptr - (size_t)eff_prefix;
    const uint32_t                       eff_overrun = clamp_eff_overrun(src_ptr + src_size, src_overrun);
    bulatlz_status                       st;

    memset(out, 0, sizeof(*out));

    if (!s->has_emitted_chunk) {
        mf_chunk_bounds b;
        st = bulatlz_pipeline_validate_src_size(ws, p, eff_prefix, src_size);
        if (st != BULATLZ_OK) {
            return st;
        }
        b = mf_calc_chunk_bounds(eff_prefix, src_size, N, is_final);
        if (1u < b.ins_end) {
            pass1_run_insert_safe(ws, p, (uintptr_t)real_base, real_base, 0u,
                                  b.logical_end, b.genuine_end, eff_overrun, 1u, b.ins_end);
        }
        out->src_virt_base     = (uintptr_t)real_base;
        out->real_buf          = real_base;
        out->buf_logical_start = 0u;
        out->src_offset        = eff_prefix;
        out->eff_prefix        = eff_prefix;
        out->hashed_end        = (1u < b.ins_genuine_end) ? b.ins_genuine_end : 0u;
        out->table_action      = BULATLZ_TABLE_RESET;
        out->age_delta         = 0u;
        return BULATLZ_OK;
    }

    /* Chunk k > 0: Case A - zero-aging virtual base shift whenever safe and within 32-bit limit. */
    {
        const size_t max_case_a_end = (N == 4u) ? BULATLZ_N4_MAX_LOGICAL_END : BULATLZ_MAX_LOGICAL_END;
        const bool   can_shift =
            (p->dict_size <= 1u ||
             (eff_prefix <= s->prev_logical_end &&
              (eff_prefix == p->dict_size || eff_prefix == s->prev_logical_end))) &&
            ((size_t)s->prev_logical_end <= max_case_a_end) &&
            (src_size <= max_case_a_end - (size_t)s->prev_logical_end);

        if (can_shift) {
            const uint32_t        buf_logical_start = s->prev_logical_end - eff_prefix;
            const uint32_t        src_offset        = s->prev_logical_end;
            const uintptr_t       virt_base         = (uintptr_t)real_base - (uintptr_t)buf_logical_start;
            const mf_chunk_bounds b                 = mf_calc_chunk_bounds(src_offset, src_size, N, is_final);
            uint32_t              hashed_end        = s->prev_hashed_end;

            if (p->dict_size > 1u) {
                const uint32_t min_ins   = (buf_logical_start > 0u) ? (buf_logical_start + 1u) : 1u;
                const uint32_t ins_start = (s->prev_hashed_end > min_ins) ? s->prev_hashed_end : min_ins;
                if (ins_start < b.ins_end) {
                    pass1_run_insert_safe(ws, p, virt_base, real_base, buf_logical_start,
                                          b.logical_end, b.genuine_end, eff_overrun, ins_start, b.ins_end);
                }
                if (ins_start < b.ins_genuine_end) {
                    hashed_end = b.ins_genuine_end;
                }
            }

            out->src_virt_base     = virt_base;
            out->real_buf          = real_base;
            out->buf_logical_start = buf_logical_start;
            out->src_offset        = src_offset;
            out->eff_prefix        = eff_prefix;
            out->hashed_end        = hashed_end;
            out->table_action      = BULATLZ_TABLE_SHIFT;
            out->age_delta         = 0u;
            return BULATLZ_OK;
        }
    }

    /* Case B - automatic AVX2 aging (2/4 GiB wraparound or caller shrank/changed prefix_size). */
    st = bulatlz_pipeline_validate_src_size(ws, p, eff_prefix, src_size);
    if (st != BULATLZ_OK) {
        return st;
    }

    {
        const mf_chunk_bounds b            = mf_calc_chunk_bounds(eff_prefix, src_size, N, is_final);
        uint32_t              hashed_end   = 0u;
        bulatlz_table_action  table_action = BULATLZ_TABLE_RESET;
        uint32_t              age_delta    = 0u;

        if (eff_prefix <= s->prev_logical_end) {
            const uint32_t delta = s->prev_logical_end - eff_prefix;
            if (eff_prefix == 0u) {
                if (delta > 0u && ws->table_dirty) {
                    bulatlz_ws_zero_table(ws, (size_t)p->hash_table_bytes);
                }
                table_action = BULATLZ_TABLE_RESET;
                age_delta    = 0u;
            } else {
                if (delta > 0u && ws->table_dirty) {
                    const bulatlz_table_age_kernel_fn age_fn = table_select_age_kernel(p->chain_len);
                    age_fn(bulatlz_aligned_buf_u8(&ws->hashtable), p->hash_table_rows, delta);
                    bulatlz_ws_mark_table_dirty(ws);
                }
                table_action = BULATLZ_TABLE_AGE;
                age_delta    = delta;
            }
            {
                const uint32_t aged_hashed = (s->prev_hashed_end > delta) ? (s->prev_hashed_end - delta) : 0u;
                const uint32_t ins_start   = (aged_hashed > 1u) ? aged_hashed : 1u;
                if (ins_start < b.ins_end) {
                    pass1_run_insert_safe(ws, p, (uintptr_t)real_base, real_base, 0u,
                                          b.logical_end, b.genuine_end, eff_overrun, ins_start, b.ins_end);
                }
                hashed_end = (ins_start < b.ins_genuine_end) ? b.ins_genuine_end : aged_hashed;
            }
        } else {
            /* Caller previously dropped history and now provides a larger valid prefix. */
            if (ws->table_dirty) {
                bulatlz_ws_zero_table(ws, (size_t)p->hash_table_bytes);
            }
            if (1u < b.ins_end) {
                pass1_run_insert_safe(ws, p, (uintptr_t)real_base, real_base, 0u,
                                      b.logical_end, b.genuine_end, eff_overrun, 1u, b.ins_end);
            }
            hashed_end   = (1u < b.ins_genuine_end) ? b.ins_genuine_end : 0u;
            table_action = BULATLZ_TABLE_RESET;
            age_delta    = 0u;
        }

        out->src_virt_base     = (uintptr_t)real_base;
        out->real_buf          = real_base;
        out->buf_logical_start = 0u;
        out->src_offset        = eff_prefix;
        out->eff_prefix        = eff_prefix;
        out->hashed_end        = hashed_end;
        out->table_action      = table_action;
        out->age_delta         = age_delta;
    }
    return BULATLZ_OK;
}

void bulatlz_mf_runner_init(bulatlz_mf_runner*             r,
                            bulatlz_mf_workspace*          ws,
                            const bulatlz_resolved_params* p,
                            const bulatlz_chunk_plan*      plan,
                            size_t                         src_size,
                            size_t                         src_overrun,
                            bool                           is_final) {
    const uint32_t       N           = p->pass1_min_match_len;
    const uint32_t       M           = p->fast_match_len;
    const uint32_t       src_offset  = plan->src_offset;
    const uint32_t       logical_end = src_offset + (uint32_t)src_size;
    const uint32_t       start       = (src_offset > 0u) ? src_offset : 1u;
    const uint32_t       match_end   = (logical_end >= N) ? (logical_end - (N - 1u)) : 0u;
    const uint32_t       limit       = (match_end > start) ? match_end : start;
    const uint32_t       genuine_end = mf_sat_sub_u32(logical_end, pass1_tag_tail(N));
    const uint8_t* const buf_end     = plan->real_buf + (logical_end - plan->buf_logical_start);
    const uint32_t       eff_overrun = clamp_eff_overrun(buf_end, src_overrun);
    const uint32_t       asm_p1_end  = pass1_calc_asm_end(logical_end, genuine_end, eff_overrun, N, p->chain_len);
    const uint32_t       asm_p2_end  = (logical_end >= M) ? (logical_end - (M - 1u)) : 0u;

    r->ws                = ws;
    r->params            = p;
    r->src_virt_base     = plan->src_virt_base;
    r->real_buf          = plan->real_buf;
    r->buf_logical_start = plan->buf_logical_start;
    r->start             = start;
    r->logical_end       = logical_end;
    r->limit             = limit;
    r->genuine_end       = genuine_end;
    r->asm_p1_end        = asm_p1_end;
    r->asm_p2_end        = asm_p2_end;
    r->is_final          = is_final;
    r->p1                = pass1_select_kernel(N, p->chain_len);
    r->p2                = (M == 32u)
                               ? &bulatlz_asm_opt_mf_pass2_m32_avx2
                               : &bulatlz_asm_opt_mf_pass2_m64_avx2;
}

bulatlz_status bulatlz_mf_run_batch(const bulatlz_mf_runner* r,
                                    uint32_t*                cur,
                                    uint32_t                 batch_limit,
                                    bool                     run_pass2,
                                    bool                     record_matches,
                                    bool                     write_sentinels,
                                    uint32_t                 out_offset,
                                    uint32_t*                out_nout,
                                    bulatlz_mf_stats*        stats) {
    bulatlz_mf_workspace* const          ws         = r->ws;
    const bulatlz_resolved_params* const p          = r->params;
    const uint32_t                       pos0       = *cur;
    uint32_t                             batch_end  = (pos0 < batch_limit &&
                                                       batch_limit - pos0 > BULATLZ_BATCH_POSITIONS)
                                                          ? (pos0 + BULATLZ_BATCH_POSITIONS)
                                                          : batch_limit;
    const bool                           use_asm_p1 = (pos0 < r->asm_p1_end);
    size_t                               n;
    size_t                               nout = 0u;

    if (out_nout != NULL) {
        *out_nout = 0u;
    }

    if (pos0 >= batch_end) {
        if (write_sentinels) {
            bulatlz_write_opt_parser_sentinels(bulatlz_aligned_buf_u32(&ws->matches) + out_offset, 0u);
        }
        return BULATLZ_OK;
    }

    if (pos0 < r->asm_p1_end && batch_end > r->asm_p1_end) {
        batch_end = r->asm_p1_end;
    }
    if (run_pass2 && pos0 < r->asm_p2_end && batch_end > r->asm_p2_end) {
        batch_end = r->asm_p2_end;
    }
    if (!r->is_final && pos0 < r->genuine_end && batch_end > r->genuine_end) {
        batch_end = r->genuine_end;
    }

    if (use_asm_p1) {
        bulatlz_pass1_ctx c1;
        memset(&c1, 0, sizeof(c1));
        c1.src      = (const uint8_t*)r->src_virt_base;
        c1.table    = bulatlz_aligned_buf_u8(&ws->hashtable);
        c1.hbuf     = bulatlz_aligned_buf_u32(&ws->prefetch_indexes);
        c1.cand     = bulatlz_aligned_buf_u32(&ws->candidates);
        c1.lut      = bulatlz_aligned_buf_u8(&ws->lut);
        c1.cur      = pos0;
        c1.end      = batch_end;
        c1.cap      = BULATLZ_BATCH_CAND_CAP;
        c1.shift    = p->hash_shift;
        c1.dictsize = p->dict_size;

        n    = r->p1(&c1);
        *cur = c1.cur;
        if (c1.cur > pos0) {
            bulatlz_ws_mark_table_dirty(ws);
        }
    } else {
        const bool allow_insert = r->is_final || (pos0 < r->genuine_end);
        n                       = pass1_tail_c(ws, p, r->real_buf, r->buf_logical_start,
                                               r->logical_end, cur, batch_end,
                                               BULATLZ_BATCH_CAND_CAP, allow_insert);
    }

    stats->candidates += n;
    ++stats->batches;

    if (run_pass2 && n > 0u) {
        uint32_t* const cm        = bulatlz_aligned_buf_u32(&ws->candidates);
        uint32_t* const out_cur   = bulatlz_aligned_buf_u32(&ws->matches) + out_offset;
        uint32_t* const out_match = out_cur + BULATLZ_OUT_STRIDE_U32;
        uint32_t* const out_len   = out_cur + 2u * BULATLZ_OUT_STRIDE_U32;

        if (batch_end <= r->asm_p2_end) {
            bulatlz_pass2_ctx c2;
            size_t            i;

            /* Fill prefetch lookahead sentinels with r->start (guaranteed <= logical_end - M). */
            for (i = 0u; i < BULATLZ_PREFETCH_CANDIDATES; ++i) {
                cm[n + i] = r->start;
            }

            memset(&c2, 0, sizeof(c2));
            c2.src           = (const uint8_t*)r->src_virt_base;
            c2.cand          = cm;
            c2.out           = out_cur;
            c2.ncand         = (uint32_t)n;
            c2.end           = r->logical_end;
            c2.max_match_len = p->max_match_len;
            c2.min_match_len = p->pass1_min_match_len;

            nout = r->p2(&c2);
        } else {
            const uint32_t* const cc = cm + BULATLZ_CAND_STRIDE_U32;
            nout                     = pass2_tail_c(r->real_buf, r->buf_logical_start, r->logical_end,
                                                    cm, cc, n, out_cur, out_match, out_len,
                                                    p->pass1_min_match_len, p->max_match_len);
        }

        stats->matches += nout;

        if (record_matches && nout > 0u) {
            if (!bulatlz_match_buf_append(&ws->blk_matches, out_cur, out_match, out_len, nout)) {
                ws->last_error = "heap allocation failed";
                return BULATLZ_ERR_NOMEM;
            }
        }
    }

    if (write_sentinels) {
        bulatlz_write_opt_parser_sentinels(bulatlz_aligned_buf_u32(&ws->matches) + out_offset, nout);
    }
    if (out_nout != NULL) {
        *out_nout = (uint32_t)nout;
    }
    return BULATLZ_OK;
}

void bulatlz_mf_skip_insert(const bulatlz_mf_runner* r,
                            uint32_t*                cur,
                            uint32_t                 target) {
    uint32_t pos = *cur;
    uint32_t ins_end;

    if (pos >= target) {
        return;
    }
    ins_end = r->is_final ? target : mf_min_u32(target, r->genuine_end);
    if (pos < ins_end) {
        const uint32_t bulk_end = mf_min_u32(ins_end, r->asm_p1_end);
        if (pos < bulk_end) {
            pass1_run_insert(r->ws, r->params, r->src_virt_base, pos, bulk_end);
            pos = bulk_end;
        }
        if (pos < ins_end) {
            pass1_insert_tail_c(r->ws, r->params, r->real_buf, r->buf_logical_start,
                                r->logical_end, pos, ins_end);
        }
    }
    *cur = target;
}

void bulatlz_mf_run_pass1_or_pass2(const bulatlz_mf_runner* r,
                                   bool                     run_pass2,
                                   bulatlz_mf_stats*        stats) {
    uint32_t cur = r->start;
    while (cur < r->limit) {
        (void)bulatlz_mf_run_batch(r, &cur, r->limit, run_pass2, false, false, 0u, NULL, stats);
    }
}

#endif /* BULATLZ_HAS_ASM */
