/* SPDX-License-Identifier: MIT */
/*
 * BulatLZ DEFLATE entropy backend extracted from ebiggers/libdeflate.
 * Copyright 2026 Bulat Ziganshin (BulatLZ adaptation)
 *
 * Source donor: https://github.com/ebiggers/libdeflate
 * Commit: d9561232b4c1495e905b39640381e5ebd0e5275a
 * Files used:
 *   - lib/deflate_constants.h
 *   - lib/deflate_compress.c (entropy coder only: slot tables, canonical Huffman
 *     builder, dynamic header encoder, bitstream writer, and deflate_flush_block)
 *
 * Original copyright and license notice from ebiggers/libdeflate:
 *
 * Copyright 2016 Eric Biggers
 * Copyright 2024 Google LLC
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include <assert.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "deflate_backend_c.h"

/* ============================================================================
 * 0. Portability shim replacing libdeflate's lib_common.h / deflate_compress.h
 *    Targets GCC, Clang, and MSVC on 64-bit Little-Endian (x86-64, ARM64).
 * ============================================================================ */

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t  s32;
typedef uint64_t machine_word_t;
typedef machine_word_t bitbuf_t;

#if (defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
     (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)) || \
    (defined(__BIG_ENDIAN__) && !defined(__LITTLE_ENDIAN__))
#  error "BulatLZ DEFLATE backend requires a little-endian target"
#endif

#define WORDBYTES                ((unsigned)sizeof(machine_word_t))
#define BITBUF_NBITS             (8u * (unsigned)sizeof(bitbuf_t) - 1u)
#define CAN_BUFFER(n)            (7u + (unsigned)(n) <= BITBUF_NBITS)
#define CPU_IS_LITTLE_ENDIAN()   1
#define UNALIGNED_ACCESS_IS_FAST 1

#define ARRAY_LEN(A)       (sizeof(A) / sizeof((A)[0]))
#define MIN(a, b)          ((a) < (b) ? (a) : (b))
#define MAX(a, b)          ((a) > (b) ? (a) : (b))
#define DIV_ROUND_UP(n, d) (((n) + (d) - 1) / (d))
#define ASSERT(expr)       assert(expr)

#ifdef __cplusplus
#  define STATIC_ASSERT(expr) static_assert(expr, #expr)
#else
#  define STATIC_ASSERT(expr) _Static_assert(expr, #expr)
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define likely(expr)   __builtin_expect(!!(expr), 1)
#  define unlikely(expr) __builtin_expect(!!(expr), 0)
#  define forceinline    inline __attribute__((always_inline))
static inline unsigned bsfw(machine_word_t v)
{
	ASSERT(v != 0);
	return (unsigned)__builtin_ctzll(v);
}
#elif defined(_MSC_VER)
#  include <intrin.h>
#  define likely(expr)   (expr)
#  define unlikely(expr) (expr)
#  define forceinline    __forceinline
static inline unsigned bsfw(machine_word_t v)
{
	unsigned long i;
	ASSERT(v != 0);
#  if defined(_M_X64) || defined(_M_ARM64)
	_BitScanForward64(&i, v);
	return (unsigned)i;
#  else
	if ((uint32_t)v != 0u) {
		_BitScanForward(&i, (uint32_t)v);
		return (unsigned)i;
	}
	_BitScanForward(&i, (uint32_t)(v >> 32));
	return 32u + (unsigned)i;
#  endif
}
#else
#  define likely(expr)   (expr)
#  define unlikely(expr) (expr)
#  define forceinline    inline
static inline unsigned bsfw(machine_word_t v)
{
	unsigned r = 0;
	ASSERT(v != 0);
	while ((v & 1u) == 0u) {
		v >>= 1;
		++r;
	}
	return r;
}
#endif

static inline u32 load_u32_unaligned(const void *p)
{
	u32 v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static inline machine_word_t load_word_unaligned(const void *p)
{
	machine_word_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static inline void put_unaligned_le16(u16 v, void *p)
{
	memcpy(p, &v, sizeof(v));
}

static inline void put_unaligned_leword(machine_word_t v, void *p)
{
	memcpy(p, &v, sizeof(v));
}

/* ============================================================================
 * 1. RFC 1951 constants (from libdeflate lib/deflate_constants.h)
 * ============================================================================ */

/* Valid block types */
#define DEFLATE_BLOCKTYPE_UNCOMPRESSED		0
#define DEFLATE_BLOCKTYPE_STATIC_HUFFMAN	1
#define DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN	2

/* Minimum and maximum supported match lengths (in bytes) */
#define DEFLATE_MIN_MATCH_LEN			3
#define DEFLATE_MAX_MATCH_LEN			258

/* Maximum supported match offset (in bytes) */
#define DEFLATE_MAX_MATCH_OFFSET		32768

/* log2 of DEFLATE_MAX_MATCH_OFFSET */
#define DEFLATE_WINDOW_ORDER			15

/* Number of symbols in each Huffman code */
#define DEFLATE_NUM_PRECODE_SYMS		19
#define DEFLATE_NUM_LITLEN_SYMS			288
#define DEFLATE_NUM_OFFSET_SYMS			32

/* The maximum number of symbols across all codes */
#define DEFLATE_MAX_NUM_SYMS			288

/* Division of symbols in the literal/length code */
#define DEFLATE_NUM_LITERALS			256
#define DEFLATE_END_OF_BLOCK			256
#define DEFLATE_FIRST_LEN_SYM			257

/* Maximum codeword length, in bits, within each Huffman code */
#define DEFLATE_MAX_PRE_CODEWORD_LEN		7
#define DEFLATE_MAX_LITLEN_CODEWORD_LEN		15
#define DEFLATE_MAX_OFFSET_CODEWORD_LEN		15

/* The maximum codeword length across all codes */
#define DEFLATE_MAX_CODEWORD_LEN		15

/* Maximum possible overrun when decoding codeword lengths */
#define DEFLATE_MAX_LENS_OVERRUN		137

/* Maximum number of extra bits for match length or offset */
#define DEFLATE_MAX_EXTRA_LENGTH_BITS		5
#define DEFLATE_MAX_EXTRA_OFFSET_BITS		13

/*
 * libdeflate limits litlen codewords to 14 bits so that 4 literals fit in a
 * 64-bit bitbuffer without intermediate flushes (7 + 4*14 = 63 <= BITBUF_NBITS).
 */
#define MAX_LITLEN_CODEWORD_LEN			14
#define MAX_OFFSET_CODEWORD_LEN			DEFLATE_MAX_OFFSET_CODEWORD_LEN
#define MAX_PRE_CODEWORD_LEN			DEFLATE_MAX_PRE_CODEWORD_LEN

#define NUM_SYMBOL_BITS				10
#define NUM_FREQ_BITS				(32 - NUM_SYMBOL_BITS)
#define SYMBOL_MASK				((1u << NUM_SYMBOL_BITS) - 1u)
#define FREQ_MASK				(~SYMBOL_MASK)
#define BDF_MAX_FREQ_BLOCK_LEN			(((u32)1 << NUM_FREQ_BITS) - 2u)

#define SEQ_LENGTH_SHIFT			23
#define SEQ_LITRUNLEN_MASK			(((u32)1 << SEQ_LENGTH_SHIFT) - 1u)

STATIC_ASSERT(DEFLATE_NUM_LITLEN_SYMS == BDF_NUM_LITLEN_SYMS);
STATIC_ASSERT(DEFLATE_NUM_OFFSET_SYMS == BDF_NUM_OFFSET_SYMS);
STATIC_ASSERT(DEFLATE_MIN_MATCH_LEN == BDF_MIN_MATCH_LEN);
STATIC_ASSERT(DEFLATE_MAX_MATCH_LEN == BDF_MAX_MATCH_LEN);
STATIC_ASSERT(DEFLATE_MAX_MATCH_OFFSET == BDF_MAX_MATCH_OFFSET);
STATIC_ASSERT(SEQ_LENGTH_SHIFT == BDF_SEQ_LENGTH_SHIFT);
STATIC_ASSERT(SEQ_LITRUNLEN_MASK == BDF_SEQ_LITRUNLEN_MASK);

/* ============================================================================
 * 2. RFC 1951 slot & extra-bits tables (from libdeflate lib/deflate_compress.c)
 * ============================================================================ */

/* Table: length slot => length slot base value */
static const u32 deflate_length_slot_base[29] = {
	3,    4,    5,    6,    7,    8,    9,    10,
	11,   13,   15,   17,   19,   23,   27,   31,
	35,   43,   51,   59,   67,   83,   99,   115,
	131,  163,  195,  227,  258,
};

/* Exported table: length slot => number of extra length bits */
const uint8_t bdf_extra_length_bits[29] = {
	0,    0,    0,    0,    0,    0,    0,    0,
	1,    1,    1,    1,    2,    2,    2,    2,
	3,    3,    3,    3,    4,    4,    4,    4,
	5,    5,    5,    5,    0,
};

/* Table: offset slot => offset slot base value */
static const u32 deflate_offset_slot_base[30] = {
	1,     2,     3,     4,     5,     7,     9,     13,
	17,    25,    33,    49,    65,    97,    129,   193,
	257,   385,   513,   769,   1025,  1537,  2049,  3073,
	4097,  6145,  8193,  12289, 16385, 24577,
};

/* Exported table: offset slot => number of extra offset bits (slots 0..29 + 2 zero pad) */
const uint8_t bdf_extra_offset_bits[32] = {
	0,     0,     0,     0,     1,     1,     2,     2,
	3,     3,     4,     4,     5,     5,     6,     6,
	7,     7,     8,     8,     9,     9,     10,    10,
	11,    11,    12,    12,    13,    13,    0,     0,
};

/* Exported table: length => length slot */
const uint8_t bdf_length_slot[BDF_MAX_MATCH_LEN + 1] = {
	0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12,
	12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 16,
	16, 16, 16, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18,
	18, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20, 20, 20,
	20, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
	21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22,
	22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23,
	23, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
	24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25,
	25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
	25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26,
	26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26, 26,
	26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
	27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27,
	27, 27, 28,
};

/* Table: 'offset - 1 => offset_slot' for offset <= 256 */
static const u8 deflate_offset_slot[256] = {
	0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
	8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
	10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
	11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11,
	12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
	12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
	13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
	13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
	14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
	14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
	14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
	14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
	15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
	15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
	15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
	15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
};

/* The order in which precode codeword lengths are stored */
static const u8 deflate_precode_lens_permutation[DEFLATE_NUM_PRECODE_SYMS] = {
	16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
};

/* Table: precode symbol => number of extra bits */
static const u8 deflate_extra_precode_bits[DEFLATE_NUM_PRECODE_SYMS] = {
	0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7
};

/* Return the offset slot for the given match offset, using the small map. */
static forceinline unsigned
deflate_get_offset_slot(u32 offset)
{
	unsigned n = (256u - offset) >> 29;

	ASSERT(offset >= 1u && offset <= DEFLATE_MAX_MATCH_OFFSET);

	return deflate_offset_slot[(offset - 1u) >> n] + (n << 1);
}

/* ============================================================================
 * 3. Core entropy structs & trimmed struct bdf_state (~4 KiB)
 * ============================================================================ */

struct deflate_codewords {
	u32 litlen[DEFLATE_NUM_LITLEN_SYMS];
	u32 offset[DEFLATE_NUM_OFFSET_SYMS];
};

struct deflate_codes {
	struct deflate_codewords codewords;
	struct bdf_lens lens;
};

struct bdf_state {
	struct bdf_freqs freqs;
	struct deflate_codes codes;
	struct deflate_codes static_codes;

	union {
		struct {
			u32 freqs[DEFLATE_NUM_PRECODE_SYMS];
			u32 codewords[DEFLATE_NUM_PRECODE_SYMS];
			u8 lens[DEFLATE_NUM_PRECODE_SYMS];
			unsigned items[DEFLATE_NUM_LITLEN_SYMS +
				       DEFLATE_NUM_OFFSET_SYMS];
			unsigned num_litlen_syms;
			unsigned num_offset_syms;
			unsigned num_explicit_lens;
			unsigned num_items;
		} precode;
		struct {
			u32 codewords[DEFLATE_MAX_MATCH_LEN + 1];
			u8 lens[DEFLATE_MAX_MATCH_LEN + 1];
		} length;
	} o;
};

/* ============================================================================
 * 4. 64-bit bitstream writer macros (from libdeflate lib/deflate_compress.c)
 * ============================================================================ */

#define ADD_BITS(bits, n)			\
do {						\
	bitbuf |= (bitbuf_t)(bits) << bitcount;	\
	bitcount += (n);			\
	ASSERT(bitcount <= BITBUF_NBITS);	\
} while (0)

#define FLUSH_BITS()							\
do {									\
	if (UNALIGNED_ACCESS_IS_FAST && likely(out_next < out_fast_end)) { \
		put_unaligned_leword(bitbuf, out_next);			\
		bitbuf >>= bitcount & ~7u;				\
		out_next += bitcount >> 3;				\
		bitcount &= 7u;						\
	} else {							\
		while (bitcount >= 8u) {				\
			ASSERT(out_next < os->end);			\
			*out_next++ = (u8)bitbuf;			\
			bitcount -= 8u;					\
			bitbuf >>= 8;					\
		}							\
	}								\
} while (0)

/* ============================================================================
 * 5. Length-limited canonical Huffman builder (from libdeflate)
 * ============================================================================ */

static void
heapify_subtree(u32 A[], unsigned length, unsigned subtree_idx)
{
	unsigned parent_idx;
	unsigned child_idx;
	u32 v;

	v = A[subtree_idx];
	parent_idx = subtree_idx;
	while ((child_idx = parent_idx * 2u) <= length) {
		if (child_idx < length && A[child_idx + 1u] > A[child_idx])
			child_idx++;
		if (v >= A[child_idx])
			break;
		A[parent_idx] = A[child_idx];
		parent_idx = child_idx;
	}
	A[parent_idx] = v;
}

static void
heapify_array(u32 A[], unsigned length)
{
	unsigned subtree_idx;

	for (subtree_idx = length / 2u; subtree_idx >= 1u; subtree_idx--)
		heapify_subtree(A, length, subtree_idx);
}

static void
heap_sort(u32 A[], unsigned length)
{
	A--; /* Use 1-based indices */

	heapify_array(A, length);

	while (length >= 2u) {
		u32 tmp = A[length];

		A[length] = A[1];
		A[1] = tmp;
		length--;
		heapify_subtree(A, length, 1u);
	}
}

#define GET_NUM_COUNTERS(num_syms) (num_syms)

static unsigned
sort_symbols(unsigned num_syms, const u32 freqs[], u8 lens[], u32 symout[])
{
	unsigned sym;
	unsigned i;
	unsigned num_used_syms;
	unsigned num_counters;
	unsigned counters[GET_NUM_COUNTERS(DEFLATE_MAX_NUM_SYMS)];

	num_counters = GET_NUM_COUNTERS(num_syms);

	memset(counters, 0, num_counters * sizeof(counters[0]));

	for (sym = 0; sym < num_syms; sym++)
		counters[MIN(freqs[sym], num_counters - 1u)]++;

	num_used_syms = 0;
	for (i = 1u; i < num_counters; i++) {
		unsigned count = counters[i];

		counters[i] = num_used_syms;
		num_used_syms += count;
	}

	for (sym = 0; sym < num_syms; sym++) {
		u32 freq = freqs[sym];

		if (freq != 0) {
			symout[counters[MIN(freq, num_counters - 1u)]++] =
				sym | (freq << NUM_SYMBOL_BITS);
		} else {
			lens[sym] = 0;
		}
	}

	heap_sort(symout + counters[num_counters - 2u],
		  counters[num_counters - 1u] - counters[num_counters - 2u]);

	return num_used_syms;
}

static void
build_tree(u32 A[], unsigned sym_count)
{
	const unsigned last_idx = sym_count - 1u;
	unsigned i = 0;
	unsigned b = 0;
	unsigned e = 0;

	do {
		u32 new_freq;

		if (i + 1u <= last_idx &&
		    (b == e || (A[i + 1u] & FREQ_MASK) <= (A[b] & FREQ_MASK))) {
			new_freq = (A[i] & FREQ_MASK) + (A[i + 1u] & FREQ_MASK);
			i += 2u;
		} else if (b + 2u <= e &&
			   (i > last_idx ||
			    (A[b + 1u] & FREQ_MASK) < (A[i] & FREQ_MASK))) {
			new_freq = (A[b] & FREQ_MASK) + (A[b + 1u] & FREQ_MASK);
			A[b] = (e << NUM_SYMBOL_BITS) | (A[b] & SYMBOL_MASK);
			A[b + 1u] = (e << NUM_SYMBOL_BITS) |
				    (A[b + 1u] & SYMBOL_MASK);
			b += 2u;
		} else {
			new_freq = (A[i] & FREQ_MASK) + (A[b] & FREQ_MASK);
			A[b] = (e << NUM_SYMBOL_BITS) | (A[b] & SYMBOL_MASK);
			i++;
			b++;
		}
		A[e] = new_freq | (A[e] & SYMBOL_MASK);
	} while (++e < last_idx);
}

static void
compute_length_counts(u32 A[], unsigned root_idx, unsigned len_counts[],
		      unsigned max_codeword_len)
{
	unsigned len;
	int node;

	for (len = 0; len <= max_codeword_len; len++)
		len_counts[len] = 0;
	len_counts[1] = 2u;

	A[root_idx] &= SYMBOL_MASK;

	for (node = (int)root_idx - 1; node >= 0; node--) {
		unsigned parent = A[node] >> NUM_SYMBOL_BITS;
		unsigned parent_depth = A[parent] >> NUM_SYMBOL_BITS;
		unsigned depth = parent_depth + 1u;

		A[node] = (A[node] & SYMBOL_MASK) | (depth << NUM_SYMBOL_BITS);

		if (depth >= max_codeword_len) {
			depth = max_codeword_len;
			do {
				depth--;
			} while (len_counts[depth] == 0);
		}

		len_counts[depth]--;
		len_counts[depth + 1u] += 2u;
	}
}

static const u8 bitreverse_tab[256] = {
	0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0,
	0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0,
	0x08, 0x88, 0x48, 0xc8, 0x28, 0xa8, 0x68, 0xe8,
	0x18, 0x98, 0x58, 0xd8, 0x38, 0xb8, 0x78, 0xf8,
	0x04, 0x84, 0x44, 0xc4, 0x24, 0xa4, 0x64, 0xe4,
	0x14, 0x94, 0x54, 0xd4, 0x34, 0xb4, 0x74, 0xf4,
	0x0c, 0x8c, 0x4c, 0xcc, 0x2c, 0xac, 0x6c, 0xec,
	0x1c, 0x9c, 0x5c, 0xdc, 0x3c, 0xbc, 0x7c, 0xfc,
	0x02, 0x82, 0x42, 0xc2, 0x22, 0xa2, 0x62, 0xe2,
	0x12, 0x92, 0x52, 0xd2, 0x32, 0xb2, 0x72, 0xf2,
	0x0a, 0x8a, 0x4a, 0xca, 0x2a, 0xaa, 0x6a, 0xea,
	0x1a, 0x9a, 0x5a, 0xda, 0x3a, 0xba, 0x7a, 0xfa,
	0x06, 0x86, 0x46, 0xc6, 0x26, 0xa6, 0x66, 0xe6,
	0x16, 0x96, 0x56, 0xd6, 0x36, 0xb6, 0x76, 0xf6,
	0x0e, 0x8e, 0x4e, 0xce, 0x2e, 0xae, 0x6e, 0xee,
	0x1e, 0x9e, 0x5e, 0xde, 0x3e, 0xbe, 0x7e, 0xfe,
	0x01, 0x81, 0x41, 0xc1, 0x21, 0xa1, 0x61, 0xe1,
	0x11, 0x91, 0x51, 0xd1, 0x31, 0xb1, 0x71, 0xf1,
	0x09, 0x89, 0x49, 0xc9, 0x29, 0xa9, 0x69, 0xe9,
	0x19, 0x99, 0x59, 0xd9, 0x39, 0xb9, 0x79, 0xf9,
	0x05, 0x85, 0x45, 0xc5, 0x25, 0xa5, 0x65, 0xe5,
	0x15, 0x95, 0x55, 0xd5, 0x35, 0xb5, 0x75, 0xf5,
	0x0d, 0x8d, 0x4d, 0xcd, 0x2d, 0xad, 0x6d, 0xed,
	0x1d, 0x9d, 0x5d, 0xdd, 0x3d, 0xbd, 0x7d, 0xfd,
	0x03, 0x83, 0x43, 0xc3, 0x23, 0xa3, 0x63, 0xe3,
	0x13, 0x93, 0x53, 0xd3, 0x33, 0xb3, 0x73, 0xf3,
	0x0b, 0x8b, 0x4b, 0xcb, 0x2b, 0xab, 0x6b, 0xeb,
	0x1b, 0x9b, 0x5b, 0xdb, 0x3b, 0xbb, 0x7b, 0xfb,
	0x07, 0x87, 0x47, 0xc7, 0x27, 0xa7, 0x67, 0xe7,
	0x17, 0x97, 0x57, 0xd7, 0x37, 0xb7, 0x77, 0xf7,
	0x0f, 0x8f, 0x4f, 0xcf, 0x2f, 0xaf, 0x6f, 0xef,
	0x1f, 0x9f, 0x5f, 0xdf, 0x3f, 0xbf, 0x7f, 0xff,
};

static forceinline u32
reverse_codeword(u32 codeword, u8 len)
{
	STATIC_ASSERT(DEFLATE_MAX_CODEWORD_LEN <= 16);
	codeword = ((u32)bitreverse_tab[codeword & 0xffu] << 8) |
		   bitreverse_tab[codeword >> 8];
	return codeword >> (16u - len);
}

static void
gen_codewords(u32 A[], u8 lens[], const unsigned len_counts[],
	      unsigned max_codeword_len, unsigned num_syms)
{
	u32 next_codewords[DEFLATE_MAX_CODEWORD_LEN + 1];
	unsigned i;
	unsigned len;
	unsigned sym;

	for (i = 0, len = max_codeword_len; len >= 1u; len--) {
		unsigned count = len_counts[len];

		while (count--)
			lens[A[i++] & SYMBOL_MASK] = (u8)len;
	}

	next_codewords[0] = 0;
	next_codewords[1] = 0;
	for (len = 2u; len <= max_codeword_len; len++)
		next_codewords[len] =
			(next_codewords[len - 1u] + len_counts[len - 1u]) << 1;

	for (sym = 0; sym < num_syms; sym++) {
		A[sym] = reverse_codeword(next_codewords[lens[sym]]++,
					  lens[sym]);
	}
}

static void
deflate_make_huffman_code(unsigned num_syms, unsigned max_codeword_len,
			  const u32 freqs[], u8 lens[], u32 codewords[])
{
	u32 *A = codewords;
	unsigned num_used_syms;

	STATIC_ASSERT(DEFLATE_MAX_NUM_SYMS <= (1u << NUM_SYMBOL_BITS));

	num_used_syms = sort_symbols(num_syms, freqs, lens, A);

	/*
	 * Degenerate 0-symbol / 1-symbol handling: emit 2 length-1 codewords
	 * so all RFC 1951 decompressors (including strict zlib/Explorer) accept
	 * literal-only or single-symbol blocks.
	 */
	if (unlikely(num_used_syms < 2u)) {
		unsigned sym = num_used_syms ? (A[0] & SYMBOL_MASK) : 0u;
		unsigned nonzero_idx = sym ? sym : 1u;

		codewords[0] = 0;
		lens[0] = 1;
		codewords[nonzero_idx] = 1;
		lens[nonzero_idx] = 1;
		return;
	}

	build_tree(A, num_used_syms);

	{
		unsigned len_counts[DEFLATE_MAX_CODEWORD_LEN + 1];

		compute_length_counts(A, num_used_syms - 2u,
				      len_counts, max_codeword_len);

		gen_codewords(A, lens, len_counts, max_codeword_len, num_syms);
	}
}

static void
deflate_make_huffman_codes(const struct bdf_freqs *freqs,
			   struct deflate_codes *codes)
{
	deflate_make_huffman_code(DEFLATE_NUM_LITLEN_SYMS,
				  MAX_LITLEN_CODEWORD_LEN,
				  freqs->litlen,
				  codes->lens.litlen,
				  codes->codewords.litlen);

	deflate_make_huffman_code(DEFLATE_NUM_OFFSET_SYMS,
				  MAX_OFFSET_CODEWORD_LEN,
				  freqs->offset,
				  codes->lens.offset,
				  codes->codewords.offset);
}

static void
deflate_init_static_codes(struct bdf_state *c)
{
	unsigned i;

	for (i = 0; i < 144u; i++)
		c->freqs.litlen[i] = 1u << (9 - 8);
	for (; i < 256u; i++)
		c->freqs.litlen[i] = 1u << (9 - 9);
	for (; i < 280u; i++)
		c->freqs.litlen[i] = 1u << (9 - 7);
	for (; i < 288u; i++)
		c->freqs.litlen[i] = 1u << (9 - 8);

	for (i = 0; i < 32u; i++)
		c->freqs.offset[i] = 1u << (5 - 5);

	deflate_make_huffman_codes(&c->freqs, &c->static_codes);
}

/* ============================================================================
 * 6. Dynamic block header encoder & deflate_flush_block_internal()
 * ============================================================================ */

static unsigned
deflate_compute_precode_items(const u8 lens[], const unsigned num_lens,
			      u32 precode_freqs[], unsigned precode_items[])
{
	unsigned *itemptr;
	unsigned run_start;
	unsigned run_end;
	unsigned extra_bits;
	u8 len;

	memset(precode_freqs, 0,
	       DEFLATE_NUM_PRECODE_SYMS * sizeof(precode_freqs[0]));

	itemptr = precode_items;
	run_start = 0;
	do {
		len = lens[run_start];

		if (UNALIGNED_ACCESS_IS_FAST && CPU_IS_LITTLE_ENDIAN() &&
		    num_lens - run_start >= 4u) {
			machine_word_t rep, diff;
			u32 diff32;

			rep = (machine_word_t)0x0101010101010101ULL * len;
			diff32 = load_u32_unaligned(&lens[run_start]) ^ (u32)rep;
			diff32 &= 0x00FFFFFFu | (0u - (u32)len);

			if (diff32 != 0) {
				precode_freqs[len]++;
				*itemptr++ = len;
				run_start++;
				continue;
			}

			run_end = run_start + 3u;
			while (num_lens - run_end >= WORDBYTES) {
				diff = load_word_unaligned(&lens[run_end]) ^ rep;
				if (diff != 0) {
					run_end += bsfw(diff) >> 3;
					goto run_extended;
				}
				run_end += WORDBYTES;
			}
		} else {
			run_end = run_start + 1u;
		}
		while (run_end != num_lens && len == lens[run_end])
			run_end++;
run_extended:

		if (len == 0) {
			while ((run_end - run_start) >= 11u) {
				extra_bits = MIN((run_end - run_start) - 11u,
						 0x7Fu);
				precode_freqs[18]++;
				*itemptr++ = 18u | (extra_bits << 5);
				run_start += 11u + extra_bits;
			}

			if ((run_end - run_start) >= 3u) {
				extra_bits = MIN((run_end - run_start) - 3u,
						 0x7u);
				precode_freqs[17]++;
				*itemptr++ = 17u | (extra_bits << 5);
				run_start += 3u + extra_bits;
			}
		} else {
			if ((run_end - run_start) >= 4u) {
				precode_freqs[len]++;
				*itemptr++ = len;
				run_start++;
				do {
					extra_bits = MIN((run_end - run_start) -
							 3u, 0x3u);
					precode_freqs[16]++;
					*itemptr++ = 16u | (extra_bits << 5);
					run_start += 3u + extra_bits;
				} while ((run_end - run_start) >= 3u);
			}
		}

		while (run_start != run_end) {
			precode_freqs[len]++;
			*itemptr++ = len;
			run_start++;
		}
	} while (run_start != num_lens);

	return (unsigned)(itemptr - precode_items);
}

static void
deflate_precompute_huffman_header(struct bdf_state *c)
{
	for (c->o.precode.num_litlen_syms = DEFLATE_NUM_LITLEN_SYMS;
	     c->o.precode.num_litlen_syms > 257u;
	     c->o.precode.num_litlen_syms--)
		if (c->codes.lens.litlen[c->o.precode.num_litlen_syms - 1u] != 0)
			break;

	for (c->o.precode.num_offset_syms = DEFLATE_NUM_OFFSET_SYMS;
	     c->o.precode.num_offset_syms > 1u;
	     c->o.precode.num_offset_syms--)
		if (c->codes.lens.offset[c->o.precode.num_offset_syms - 1u] != 0)
			break;

	STATIC_ASSERT(offsetof(struct bdf_lens, offset) ==
		      DEFLATE_NUM_LITLEN_SYMS);
	if (c->o.precode.num_litlen_syms != DEFLATE_NUM_LITLEN_SYMS) {
		memmove((u8 *)&c->codes.lens + c->o.precode.num_litlen_syms,
			(u8 *)&c->codes.lens + DEFLATE_NUM_LITLEN_SYMS,
			DEFLATE_NUM_OFFSET_SYMS);
	}

	c->o.precode.num_items =
		deflate_compute_precode_items((u8 *)&c->codes.lens,
					      c->o.precode.num_litlen_syms +
					      c->o.precode.num_offset_syms,
					      c->o.precode.freqs,
					      c->o.precode.items);

	deflate_make_huffman_code(DEFLATE_NUM_PRECODE_SYMS,
				  MAX_PRE_CODEWORD_LEN,
				  c->o.precode.freqs, c->o.precode.lens,
				  c->o.precode.codewords);

	for (c->o.precode.num_explicit_lens = DEFLATE_NUM_PRECODE_SYMS;
	     c->o.precode.num_explicit_lens > 4u;
	     c->o.precode.num_explicit_lens--)
		if (c->o.precode.lens[deflate_precode_lens_permutation[
				c->o.precode.num_explicit_lens - 1u]] != 0)
			break;

	if (c->o.precode.num_litlen_syms != DEFLATE_NUM_LITLEN_SYMS) {
		memmove((u8 *)&c->codes.lens + DEFLATE_NUM_LITLEN_SYMS,
			(u8 *)&c->codes.lens + c->o.precode.num_litlen_syms,
			DEFLATE_NUM_OFFSET_SYMS);
	}
}

static void
deflate_compute_full_len_codewords(struct bdf_state *c,
				   const struct deflate_codes *codes)
{
	u32 len;

	STATIC_ASSERT(MAX_LITLEN_CODEWORD_LEN +
		      DEFLATE_MAX_EXTRA_LENGTH_BITS <= 32);

	for (len = DEFLATE_MIN_MATCH_LEN; len <= DEFLATE_MAX_MATCH_LEN; len++) {
		unsigned slot = bdf_length_slot[len];
		unsigned litlen_sym = DEFLATE_FIRST_LEN_SYM + slot;
		u32 extra_bits = len - deflate_length_slot_base[slot];

		c->o.length.codewords[len] =
			codes->codewords.litlen[litlen_sym] |
			(extra_bits << codes->lens.litlen[litlen_sym]);
		c->o.length.lens[len] = (u8)(codes->lens.litlen[litlen_sym] +
					     bdf_extra_length_bits[slot]);
	}
}

#define WRITE_MATCH(c_, codes_, length_, offset_, offset_slot_)		\
do {									\
	const struct bdf_state *c__ = (c_);				\
	const struct deflate_codes *codes__ = (codes_);			\
	u32 length__ = (length_);					\
	u32 offset__ = (offset_);					\
	unsigned offset_slot__ = (offset_slot_);			\
									\
	STATIC_ASSERT(CAN_BUFFER(MAX_LITLEN_CODEWORD_LEN +		\
				 DEFLATE_MAX_EXTRA_LENGTH_BITS));	\
	ADD_BITS(c__->o.length.codewords[length__],			\
		 c__->o.length.lens[length__]);				\
									\
	if (!CAN_BUFFER(MAX_LITLEN_CODEWORD_LEN +			\
			DEFLATE_MAX_EXTRA_LENGTH_BITS +			\
			MAX_OFFSET_CODEWORD_LEN +			\
			DEFLATE_MAX_EXTRA_OFFSET_BITS))			\
		FLUSH_BITS();						\
									\
	ADD_BITS(codes__->codewords.offset[offset_slot__],		\
		 codes__->lens.offset[offset_slot__]);			\
									\
	if (!CAN_BUFFER(MAX_OFFSET_CODEWORD_LEN +			\
			DEFLATE_MAX_EXTRA_OFFSET_BITS))			\
		FLUSH_BITS();						\
									\
	ADD_BITS(offset__ - deflate_offset_slot_base[offset_slot__],	\
		 bdf_extra_offset_bits[offset_slot__]);			\
									\
	FLUSH_BITS();							\
} while (0)

static void
deflate_flush_block_internal(struct bdf_state *c,
			     struct bdf_bitstream *os,
			     const u8 *block_begin, u32 block_length,
			     const struct bdf_sequence *sequences,
			     bool is_final_block,
			     struct bdf_lens *out_lens)
{
	const u8 *in_next = block_begin;
	const u8 * const in_end = block_length ? (block_begin + block_length) : block_begin;
	bitbuf_t bitbuf = os->bitbuf;
	unsigned bitcount = os->bitcount;
	u8 *out_next = os->next;
	u8 * const out_fast_end =
		os->end - MIN((size_t)(WORDBYTES - 1u), (size_t)(os->end - out_next));
	u32 dynamic_cost = 3u;
	u32 static_cost = 3u;
	u32 uncompressed_cost = 3u;
	u32 num_uncompressed_blocks;
	u32 best_cost;
	struct deflate_codes *codes;
	unsigned sym;

	ASSERT(block_length <= BDF_MAX_FREQ_BLOCK_LEN);
	ASSERT(bitcount <= 7u);
	ASSERT((bitbuf & ~(((bitbuf_t)1 << bitcount) - 1u)) == 0);
	ASSERT(out_next <= os->end);
	ASSERT(!os->overflow);

	deflate_precompute_huffman_header(c);

	/* Dynamic Huffman header cost */
	dynamic_cost += 5u + 5u + 4u + (3u * c->o.precode.num_explicit_lens);
	for (sym = 0; sym < DEFLATE_NUM_PRECODE_SYMS; sym++) {
		u32 extra = deflate_extra_precode_bits[sym];

		dynamic_cost += c->o.precode.freqs[sym] *
				(extra + c->o.precode.lens[sym]);
	}

	/* Literals cost */
	for (sym = 0; sym < 144u; sym++) {
		dynamic_cost += c->freqs.litlen[sym] *
				c->codes.lens.litlen[sym];
		static_cost += c->freqs.litlen[sym] * 8u;
	}
	for (; sym < 256u; sym++) {
		dynamic_cost += c->freqs.litlen[sym] *
				c->codes.lens.litlen[sym];
		static_cost += c->freqs.litlen[sym] * 9u;
	}

	/* End-of-block symbol cost */
	dynamic_cost += c->codes.lens.litlen[DEFLATE_END_OF_BLOCK];
	static_cost += 7u;

	/* Length symbols + extra bits cost */
	for (sym = DEFLATE_FIRST_LEN_SYM;
	     sym < DEFLATE_FIRST_LEN_SYM + ARRAY_LEN(bdf_extra_length_bits);
	     sym++) {
		u32 extra = bdf_extra_length_bits[sym - DEFLATE_FIRST_LEN_SYM];

		dynamic_cost += c->freqs.litlen[sym] *
				(extra + c->codes.lens.litlen[sym]);
		static_cost += c->freqs.litlen[sym] *
				(extra + c->static_codes.lens.litlen[sym]);
	}

	/* Offset symbols + extra bits cost */
	for (sym = 0; sym < ARRAY_LEN(deflate_offset_slot_base); sym++) {
		u32 extra = bdf_extra_offset_bits[sym];

		dynamic_cost += c->freqs.offset[sym] *
				(extra + c->codes.lens.offset[sym]);
		static_cost += c->freqs.offset[sym] * (extra + 5u);
	}

	/* Uncompressed (Stored) block(s) cost */
	num_uncompressed_blocks = (block_length == 0u)
					  ? 1u
					  : DIV_ROUND_UP(block_length, (u32)UINT16_MAX);
	uncompressed_cost += ((0u - (bitcount + 3u)) & 7u) + 32u +
			     (40u * (num_uncompressed_blocks - 1u)) +
			     (8u * block_length);

	best_cost = MIN(dynamic_cost, MIN(static_cost, uncompressed_cost));

	/* Check output space before writing anything */
	if (DIV_ROUND_UP(bitcount + best_cost, 8u) > (size_t)(os->end - out_next)) {
		os->overflow = true;
		return;
	}

	if (best_cost == uncompressed_cost) {
		do {
			u8 bfinal = 0;
			size_t len = UINT16_MAX;

			if ((size_t)(in_end - in_next) <= UINT16_MAX) {
				bfinal = is_final_block ? 1u : 0u;
				len = (size_t)(in_end - in_next);
			}
			ASSERT((size_t)(os->end - out_next) >=
			       DIV_ROUND_UP(bitcount + 3u, 8u) + 4u + len);

			STATIC_ASSERT(DEFLATE_BLOCKTYPE_UNCOMPRESSED == 0);
			*out_next++ = (u8)(((u32)bfinal << bitcount) | (u32)bitbuf);
			if (bitcount > 5u)
				*out_next++ = 0;
			bitbuf = 0;
			bitcount = 0;

			put_unaligned_le16((u16)len, out_next);
			out_next += 2;
			put_unaligned_le16((u16)~len, out_next);
			out_next += 2;
			if (len > 0) {
				memcpy(out_next, in_next, len);
				out_next += len;
				in_next += len;
			}
		} while (in_next != in_end);

		if (out_lens != NULL)
			*out_lens = c->codes.lens;
		goto out;
	}

	if (best_cost == static_cost) {
		codes = &c->static_codes;
		ADD_BITS(is_final_block ? 1u : 0u, 1u);
		ADD_BITS(DEFLATE_BLOCKTYPE_STATIC_HUFFMAN, 2u);
		FLUSH_BITS();
	} else {
		const unsigned num_explicit_lens = c->o.precode.num_explicit_lens;
		const unsigned num_precode_items = c->o.precode.num_items;
		unsigned precode_sym, precode_item;
		unsigned i;

		codes = &c->codes;
		STATIC_ASSERT(CAN_BUFFER(1 + 2 + 5 + 5 + 4 + 3));
		ADD_BITS(is_final_block ? 1u : 0u, 1u);
		ADD_BITS(DEFLATE_BLOCKTYPE_DYNAMIC_HUFFMAN, 2u);
		ADD_BITS(c->o.precode.num_litlen_syms - 257u, 5u);
		ADD_BITS(c->o.precode.num_offset_syms - 1u, 5u);
		ADD_BITS(num_explicit_lens - 4u, 4u);

		if (CAN_BUFFER(3 * (DEFLATE_NUM_PRECODE_SYMS - 1))) {
			precode_sym = deflate_precode_lens_permutation[0];
			ADD_BITS(c->o.precode.lens[precode_sym], 3u);
			FLUSH_BITS();
			i = 1u;
			do {
				precode_sym = deflate_precode_lens_permutation[i];
				ADD_BITS(c->o.precode.lens[precode_sym], 3u);
			} while (++i < num_explicit_lens);
			FLUSH_BITS();
		} else {
			FLUSH_BITS();
			i = 0;
			do {
				precode_sym = deflate_precode_lens_permutation[i];
				ADD_BITS(c->o.precode.lens[precode_sym], 3u);
				FLUSH_BITS();
			} while (++i < num_explicit_lens);
		}

		i = 0;
		do {
			precode_item = c->o.precode.items[i];
			precode_sym = precode_item & 0x1Fu;
			STATIC_ASSERT(CAN_BUFFER(MAX_PRE_CODEWORD_LEN + 7));
			ADD_BITS(c->o.precode.codewords[precode_sym],
				 c->o.precode.lens[precode_sym]);
			ADD_BITS(precode_item >> 5,
				 deflate_extra_precode_bits[precode_sym]);
			FLUSH_BITS();
		} while (++i < num_precode_items);
	}

	/* Emit literals and matches from the sequence list */
	ASSERT(bitcount <= 7u);
	deflate_compute_full_len_codewords(c, codes);
	{
		const struct bdf_sequence *seq;

		for (seq = sequences; ; seq++) {
			u32 litrunlen = seq->litrunlen_and_length & SEQ_LITRUNLEN_MASK;
			u32 length = seq->litrunlen_and_length >> SEQ_LENGTH_SHIFT;
			unsigned lit;

			if (CAN_BUFFER(4 * MAX_LITLEN_CODEWORD_LEN)) {
				for (; litrunlen >= 4u; litrunlen -= 4u) {
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					FLUSH_BITS();
				}
				if (litrunlen-- != 0u) {
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					if (litrunlen-- != 0u) {
						lit = *in_next++;
						ADD_BITS(codes->codewords.litlen[lit],
							 codes->lens.litlen[lit]);
						if (litrunlen-- != 0u) {
							lit = *in_next++;
							ADD_BITS(codes->codewords.litlen[lit],
								 codes->lens.litlen[lit]);
						}
					}
					FLUSH_BITS();
				}
			} else {
				while (litrunlen--) {
					lit = *in_next++;
					ADD_BITS(codes->codewords.litlen[lit],
						 codes->lens.litlen[lit]);
					FLUSH_BITS();
				}
			}

			if (length == 0u) {
				ASSERT(in_next == in_end);
				break;
			}

			WRITE_MATCH(c, codes, length, seq->offset, seq->offset_symbol);
			in_next += length;
		}
	}

	/* End-of-block symbol */
	ASSERT(bitcount <= 7u);
	ADD_BITS(codes->codewords.litlen[DEFLATE_END_OF_BLOCK],
		 codes->lens.litlen[DEFLATE_END_OF_BLOCK]);
	FLUSH_BITS();

	if (out_lens != NULL)
		*out_lens = codes->lens;

out:
	ASSERT(bitcount <= 7u);
	ASSERT(8u * (size_t)(out_next - os->next) + bitcount - os->bitcount == best_cost);
	os->bitbuf = bitbuf;
	os->bitcount = bitcount;
	os->next = out_next;
}

/* ============================================================================
 * 7. Public ABI wrappers (matching deflate_backend_c.h)
 * ============================================================================ */

struct bdf_state *bdf_state_create(void)
{
	struct bdf_state *st = (struct bdf_state *)calloc(1, sizeof(*st));
	if (st != NULL)
		deflate_init_static_codes(st);
	return st;
}

void bdf_state_destroy(struct bdf_state *st)
{
	free(st);
}

size_t bdf_compress_bound(size_t src_size)
{
	const size_t max_blocks = (src_size > 0u) ? ((src_size - 1u) / 65535u + 1u) : 1u;
	if (max_blocks > (SIZE_MAX - 64u) / 5u)
		return 0u;
	const size_t overhead = max_blocks * 5u + 64u;
	if (src_size > SIZE_MAX - overhead)
		return 0u;
	return src_size + overhead;
}

void bdf_bitstream_reset_dst(struct bdf_bitstream *os, uint8_t *dst, size_t dst_cap)
{
	if (dst == NULL || dst_cap == 0) {
		os->start = NULL;
		os->next = NULL;
		os->end = NULL;
		os->overflow = true;
	} else {
		os->start = dst;
		os->next = dst;
		os->end = dst + dst_cap;
		os->overflow = false;
	}
}

void bdf_bitstream_init(struct bdf_bitstream *os, uint8_t *dst, size_t dst_cap)
{
	os->bitbuf = 0;
	os->bitcount = 0;
	bdf_bitstream_reset_dst(os, dst, dst_cap);
}

size_t bdf_bitstream_bytes_written(const struct bdf_bitstream *os)
{
	if (os->overflow || os->start == NULL)
		return 0u;
	return (size_t)(os->next - os->start);
}

void bdf_emit_sync_flush(struct bdf_bitstream *os)
{
	const size_t header_bytes = (os->bitcount > 5u) ? 2u : 1u;
	const size_t need = header_bytes + 4u;

	if (os->overflow)
		return;

	ASSERT(os->bitcount <= 7u);
	ASSERT((os->bitbuf & ~(((bitbuf_t)1 << os->bitcount) - 1u)) == 0);
	ASSERT(os->next <= os->end);

	if (need > (size_t)(os->end - os->next)) {
		os->overflow = true;
		return;
	}

	/* BFINAL=0, BTYPE=00 (3 zero bits) + zero-pad to byte boundary, then LEN=0 / NLEN=0xFFFF */
	STATIC_ASSERT(DEFLATE_BLOCKTYPE_UNCOMPRESSED == 0);
	*os->next++ = (u8)os->bitbuf;
	if (os->bitcount > 5u)
		*os->next++ = 0u;
	os->bitbuf = 0;
	os->bitcount = 0;

	put_unaligned_le16((u16)0u, os->next);
	os->next += 2;
	put_unaligned_le16((u16)0xFFFFu, os->next);
	os->next += 2;
}

void bdf_flush_block(struct bdf_state *st,
		     struct bdf_bitstream *os,
		     const uint8_t *in_block,
		     uint32_t block_len,
		     const struct bdf_sequence *seqs,
		     const struct bdf_freqs *freqs,
		     bool is_final,
		     struct bdf_lens *out_lens)
{
	if (os->overflow)
		return;

	memcpy(&st->freqs, freqs, sizeof(st->freqs));
	ASSERT(st->freqs.litlen[DEFLATE_END_OF_BLOCK] == 1u);

	deflate_make_huffman_codes(&st->freqs, &st->codes);
	deflate_flush_block_internal(st, os, in_block, block_len, seqs,
				     is_final, out_lens);
}

size_t bdf_bitstream_finish(struct bdf_bitstream *os)
{
	if (os->overflow)
		return 0;

	while (os->bitcount > 0u) {
		if (os->next >= os->end) {
			os->overflow = true;
			return 0;
		}
		*os->next++ = (u8)os->bitbuf;
		os->bitbuf >>= 8;
		os->bitcount = (os->bitcount >= 8u) ? (os->bitcount - 8u) : 0u;
	}

	return (size_t)(os->next - os->start);
}

uint16_t bdf_get_offset_slot(uint32_t offset)
{
	ASSERT(offset >= 1u && offset <= BDF_MAX_MATCH_OFFSET);
	return (uint16_t)deflate_get_offset_slot(offset);
}
