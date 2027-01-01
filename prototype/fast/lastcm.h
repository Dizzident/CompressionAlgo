// A byte predictor for text of all kinds: code, markup, logs, tables. Most of what comes next in such data is what came after the same thing
// before, so each of 8 contexts remembers the last byte that followed it, the one before that, and how often it was the same in a row.
//
// A byte is coded in up to three steps:
//   1. inside a long match that has been right, only "does it go on?" is asked (mx_asked in match.h);
//   2. else "is it this byte?", for the likeliest of the bytes remembered, if that is likely enough: one decision and not eight;
//   3. else its bits, without the byte that was ruled out. Eight predictions come from counters, and eight from the
//      bytes remembered: each is one for its byte's next bit as long as the bits so far are that byte's. Four sets of weights are
//      applied to all sixteen, and four more weights to what comes of those.
//
// The contexts are more than the last bytes: the word so far, the field so far with what stood above it in the line before, the column,
// the shape of the number, the kinds of the last characters. They were chosen by a search over 32 such features on half of the files
// in development, and did as well on the other half. Nothing here looks at what kind of file it is.
//
// Where arithmetic foretells a number (arith.h), its next digit stands in for what one of the contexts remembers.
//
// Short data is coded by two such lists of contexts together (opinion.h).
//
// Weights are whole numbers of 16 bits. The plain version (-DDC_PLAIN) does the same arithmetic, with the same roundings.
#pragma once
#include <math.h>
#include "match.h"
#include "arith.h"
#include "columns.h"
#include "relate.h"
#include "back.h"
#include "after.h"
#include "near.h"
#include "kept.h"
static __thread int g_trial;                      // 1 while something is coded only to see how long it gets, which takes quicker coders
#define LN_IN static __attribute__((always_inline)) inline

#ifndef LN_TB
#define LN_TB 15             // log2 of the slots of each context's counters, at most: 4 MB for all, so that many threads don't fill the cache
#endif
#ifndef LN_LB
#define LN_LB 16             // log2 of the entries of each context, at most
#endif
#ifndef LN_MORE
#define LN_MORE 1            // and so much more for data over 2 MB, which has more to keep
#endif
#ifndef LN_LR
#define LN_LR 0.006f         // how fast the weights of the bits learn, and how much faster at first
#endif
#ifndef LN_LRB
#define LN_LRB 0.016f       // that of the lists for what isn't text
#endif
#ifndef LN_LR1
#define LN_LR1 0.025f
#endif
#ifndef LN_VR
#define LN_VR 0.002f         // the second layer's
#endif
#ifndef LN_ALR
#define LN_ALR 0.008f        // the question's
#endif
#ifndef LN_ASK
#define LN_ASK 0.7f          // a byte this likely is asked for
#endif
#ifndef LN_TRUST
#define LN_TRUST 3900        // of 4096: a match this likely to go on is asked alone
#endif
#ifndef LN_LONG
#define LN_LONG 12           // and if it is this long
#endif
#ifndef LN_COUNT
#define LN_COUNT 3           // numbers are foretold if ar_share finds so much
#endif
enum { LN_L = 8, LN_D = 4, LN_AHEAD = 4, LN_WR = 6, LN_TOLD = 7, LN_FIELD = 2 };   // LN_TOLD: the context that gives way to a number foretold; LN_FIELD: to a field

// The contexts: 8 whose last bytes are kept, then 4 with counters. Each has some of the last 8 bytes, and one of the features in ln_features.
// There are five lists of them. The first is for text, and a search on 59 streams found it by changing one context at a time. The others are for
// what isn't text: one came to suit code whose instructions have 2 or 4 bytes, one tables of records, one other code, and one rows. Another search
// changed all four together, on 199 streams of programs for several processors, of tables and of made-up cases, each stream taking the list that made
// it smallest. On 198 others the result did as well. What it added is the shape of records: which of the last bytes were 0, which were the same as
// 4 before, and what kinds of bytes they were.
enum { LN_TEXT, LN_EVEN, LN_TABLES, LN_CODE, LN_ROWS, LN_LISTS };
// Two lists more are for drawn pictures, those with pixels of one byte and those with 2 to 4. Their contexts are sets of neighbors: the pixels to the left, and in the
// three rows above. So they need the length of a row, and the pixel's, which come with the list's number: LN_WIDE(list, row, pixel). These lists aren't raced against the
// others, since pieces of a picture tell nothing of its rows. Which neighbors stand in each context was found by changing one at a time, on half of the pictures, and
// saved as much on the other half.
enum { LN_HBITS = 13, LN_HRATE = 4, LN_QBITS = 12, LN_QRATE = 2 };       // of the tables by form
enum { LNQ_BACK, LNQ_SUM, LNQ_KEPT, LNQ_TELL, LNQ_ALL };                 // voices that may contradict the match
enum { LN_PIXELS = LN_LISTS, LN_COLORS, LN_ALL, LN_TEXTS = LN_ALL, LN_OTHERS, LN_EVERY, LN_WIDEST = 1 << 16, LN_NARROWEST = 16 };
#define LN_WIDE(list, row, pixel) ((int)(row) << 6 | ((pixel) - 1) << 4 | (list))
#define LN_KINDOF(list) ((list) & 15)
// The neighbors, a bit for each. With one byte a pixel, L: to the left, U: above, by how many pixels and rows: L, 2L, 3L, U; UL, UR, 2U, U2L; U2R, 2UR, 2UL, 4L; 3U, U3R, U3L, 2U2R.
// With more, the same channel of L, 2L, the byte before, and of U; of UL, UR, 2U, the one before U's; of U2R, the byte 2 before, of 2UL, 2 before U's; of 3U, the byte 3 before, of U2L, 2UR.
#define LN_OFPIXELS 0x21, 0xb1fb, 0x1679, 0x8, 0xcfff, 0x1048, 0x7, 0x8128, 0x19, 0x48, 0x3, 0x20
#define LN_OFCOLORS 0x3, 0x300, 0x1038, 0x204, 0x8, 0xa8c, 0x4, 0x8124, 0x4, 0x48, 0x1, 0x20
#define LN_BY(m, j) (((m) >> 4 * (j) & 1) * 0xffu | ((m) >> (4 * (j) + 1) & 1) * 0xff00u | ((m) >> (4 * (j) + 2) & 1) * 0xff0000u | ((m) >> (4 * (j) + 3) & 1) * 0xff000000u)
#define LN_SET_(j, a, b, c, d, e, f, g, h, k, l, m, n) {LN_BY(a, j), LN_BY(b, j), LN_BY(c, j), LN_BY(d, j), LN_BY(e, j), LN_BY(f, j), LN_BY(g, j), LN_BY(h, j), LN_BY(k, j), LN_BY(l, j), LN_BY(m, j), LN_BY(n, j)}
#define LN_SET(j, set) LN_SET_(j, set)
static const uint32_t LN_MASK3[2][16] __attribute__((aligned(64))) = {LN_SET(2, LN_OFPIXELS), LN_SET(2, LN_OFCOLORS)}, LN_MASK4[2][16] __attribute__((aligned(64))) = {LN_SET(3, LN_OFPIXELS), LN_SET(3, LN_OFCOLORS)};
static const uint32_t LN_A[LN_EVERY][16] __attribute__((aligned(64))) = {
    {0xffff00, 0, 0xff, 0xf0ff, 0xff, 0xff, 0xffff, ~0u, 0, 0, 0xffffff, 0xff0000},
    {0xffc0, 0xff, 0xff00ff, 0xffc0, 0xff0000ff, 0xff00ff00, 0xffffff, 0xff, 0xffff0000, 0, 0xf0ff, 0xff00},
    {0xf0f0f0f0, 0xff, 0xffff0000, 0xf0, 0, 0, 0, 0xffffff, 0, 0xff00, 0, 0xf0f0f0f0},
    {0, 0xffff00, 0xff0000ff, 0, 0xffc0, 0, 0xff, 0xff00, 0xfc, 0xff0000, 0xffff, 0},
    {0, 0xff, 0, 0xffffff, 0, 0, 0xff, ~0u, 0xffe00000, 0, 0xffff, 0xc0ff00}, LN_SET(0, LN_OFPIXELS), LN_SET(0, LN_OFCOLORS),
    {0xffff00, 0xffff00ff, 0, 0xffff, 0xff, ~0u, 0xff, 0xff, 0, 0, 0xffff, 0},                         // for a second opinion, see opinion.h
    {0, 0xff, 0, 0, 0, 0, 0xffff, 0, 0, 0xff00ff00, 0, 0xf0f0f0f0}};
static const uint32_t LN_B[LN_EVERY][16] __attribute__((aligned(64))) = {
    {0, 0, 0, 0, 0, 0, 0, ~0u}, {0, 0xfff8ff00, 0, 0, 0xf0ff, 0xfff0}, {[3] = 0xffff, [11] = 0xf0f0f0f0}, {[2] = 0xf0ff, [8] = 0xffff00}, {[7] = 0xffff, [11] = 0xfff8ff00}, LN_SET(1, LN_OFPIXELS), LN_SET(1, LN_OFCOLORS), {[5] = 0xffff}, {0}};
static const int LN_AFTER[3] = {5, 3, 4};                   // which contexts give way to what came after the same values
static const uint8_t LN_AUTO[LN_EVERY] = {2, 0, 0, 1, 1, 1, 1, 0, 0};    // which of the automata in auto.h selects a row of counters

// The length of the records, for each 4 KB: the distance at which most bytes come again, or the last block's, unless another is clearly better. Only LN_TABLES asks for it.
enum { LN_STEP = 12, LN_STEPS = 256, LN_STAY = 40 };
static int ln_alike(const uint8_t *b, int64_t s, int64_t e, int L) {   // how many of the bytes from s to e are the same as L before
    int q = 0;
    int64_t i = s > L ? s : L;
#ifdef MX_SIMD
    for (; i + 64 <= e; i += 64) q += (int)_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(b + i), _mm512_loadu_si512(b + i - L)));
#elif defined MX_HALF
    for (; i + 32 <= e; i += 32) q += __builtin_popcount((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(b + i)), _mm256_loadu_si256((const __m256i *)(b + i - L)))));
#endif
    for (; i < e; i++) q += b[i] == b[i - L];
    return q;
}
static void ln_steps(const uint8_t *b, int64_t from, int64_t n, uint16_t *to) {
    int was = from ? to[(from >> LN_STEP) - 1] : 4;
    for (int64_t s = from; s < n; s += 1 << LN_STEP) {
        const int64_t e = s + (1 << LN_STEP) < n ? s + (1 << LN_STEP) : n;
        int top = 0, at = 4, stay = 0;
        for (int L = 2; L <= LN_STEPS; L++) { const int q = ln_alike(b, s, e, L) - L / 8; if (L == was) stay = q; if (q > top) { top = q; at = L; } }
        if (top > stay + LN_STAY) was = at;
        to[s >> LN_STEP] = (uint16_t)was;
    }
}

enum { LN_LETTER = 16, LN_DIGIT = 32, LN_CUT = 64 };
static struct {                                              // for each half byte, how it goes through the 15 nodes
    uint32_t pick[16][16], node[16][4];                      // its 4 nodes, for lanes from two registers; and alone
    uint16_t way[16], yes[16], bits[16];                     // a mask of its nodes; of those where the next bit is 1; and of its bits, 4 times
} LN_WAY __attribute__((aligned(64)));
#ifdef MX_HALF
static struct {                                              // the same without masks: each node's lane is all ones if it is on the way
    int32_t way[16][16], pick[16][8];                        // pick: its nodes, the last less 8, twice
    int16_t way2[16][16], aim[16][16];                       // aim: 4095 where the next bit is 1
    float is[16][4];                                         // the bits
} LN_LANE __attribute__((aligned(64)));
static uint8_t LN_RATE2[2][32] __attribute__((aligned(32)));  // LN_RATE's lower bytes and its upper ones, for a lookup of 16 at once
#endif
static uint16_t LN_RATE[16] __attribute__((aligned(32))); // how far a counter moves, by how often it was asked
static uint8_t LN_FORM[256];                                 // the kind of a byte where the data isn't text: 0 has its own, and so have 255, small numbers, and those with the highest bit
static uint8_t LN_KIND[256];                                 // the kind of a byte, 1 to 15; whether it is a letter or a digit; whether a field ends there
static pthread_once_t ln_once = PTHREAD_ONCE_INIT;
#ifdef APART
__attribute__((visibility("hidden"))) void last_bytes_ready(void);        // the other part has tables of its own
#endif
static void ln_tables(void) {
    pthread_once(&mx_once, mx_tables);
    for (int h = 0; h < 16; h++) for (int k = 0; k < 4; k++) {
        const int at = (16 | h) >> (4 - k), bit = h >> (3 - k) & 1;
        LN_WAY.node[h][k] = (uint32_t)at;
        for (int i = 0; i < 4; i++) LN_WAY.pick[h][i * 4 + k] = (uint32_t)(at + 16 * (i & 1));
        LN_WAY.way[h] |= (uint16_t)(1 << at); LN_WAY.yes[h] |= (uint16_t)(bit << at); LN_WAY.bits[h] |= (uint16_t)(bit * 0x1111 << k);
#ifdef MX_HALF
        LN_LANE.way[h][at] = -1; LN_LANE.way2[h][at] = -1; LN_LANE.aim[h][at] = (int16_t)(bit * 4095); LN_LANE.is[h][k] = (float)bit;
        LN_LANE.pick[h][k] = LN_LANE.pick[h][4 + k] = k < 3 ? at : at - 8;
#endif
    }
    for (int i = 0; i < 16; i++) LN_RATE[i] = (uint16_t)(32768.0 / (i < 15 ? i + 1.4 : 28));
#ifdef MX_HALF
    for (int i = 0; i < 32; i++) for (int k = 0; k < 2; k++) LN_RATE2[k][i] = (uint8_t)(LN_RATE[i & 15] >> 8 * k);
#endif
    for (int b = 0; b < 256; b++) {
        const int low = b >= 'a' && b <= 'z', high = b >= 'A' && b <= 'Z', digit = b >= '0' && b <= '9';
        const uint32_t k = b == '\n' ? 1 : b == ' ' || b == '\t' ? 2 : digit ? 3 : low ? 4 : high ? 5 : b > 127 ? 6 : b < 32 ? 7 : 8 + ((uint32_t)b * 0x9E3779B1u >> 29);
        LN_FORM[b] = (uint8_t)(b == 0 ? 0 : b < 8 ? 1 : b < 32 ? 2 : b < 127 ? k < 8 ? k : 8 + (k & 3) : b == 255 ? 12 : b < 0xc0 ? 13 : 14);
        LN_KIND[b] = (uint8_t)(k | (low || high || b > 127 ? LN_LETTER : 0) | (digit ? LN_DIGIT : 0) | (low || high || b > 127 || digit || b == '_' || b == '.' || b == '-' ? 0 : LN_CUT));
    }
}
LN_IN uint32_t ln_2(uint32_t a, uint32_t b) { return (a ^ a >> 15) * 0x9E3779B1u + b * 0x85EBCA6Bu + 0x7F4A7C15u; }

// ---- what came before
typedef struct {
    int64_t bol, pbol;                                       // where this line began, and the one before
    uint32_t c4, c8, let, l1, num, cls, shape, fhash, cur, field, fields[2];   // the last 8 bytes; the word so far and the one before; the number's shape; the kinds; the row's shape, as kinds without repeats; the field so far
    uint32_t form, zeros, twice;                             // the forms of the last eight bytes; which of the last 32 were 0; and of the last 16, which were 0, and which the same as 4 before
    uint32_t signs, fh[2][256];                              // the last four bytes that were neither letters nor digits; and all of each field, in this line and the one before
    uint16_t ind2[65536];                                    // the last two bytes that came after these two
    int64_t fat[2][256];                                     // where the fields of this line began, and those of the one before
    Columns columns;
    int count;                                               // are numbers foretold?
    Arith nums;
    const uint8_t *buf;
    Relate rel;
    int near_on;
    Back back;
    After after;
    uint16_t *steps;                                         // the length of the records in each block; here; and how far into one this is
    uint32_t step, into, as;                                 // as: the first automaton's state
    int32_t wide, pixel;                                     // of a picture: the length of a row, and of a pixel
    uint32_t beat;                                           // the length of a row, found anew at every byte
    uint8_t alike[64] __attribute__((aligned(64)));          // how often, of late, a byte was the same as the one 64 before, 63, .. 1
    uint32_t off;                                            // is this line the same as the one before so far (0), or this field (1), or neither (2)?
    Near near;                                               // the last, as it is large
} LnPast;
// Byte i was b. The row is as long as the distance at which most bytes come again, the near ones first, or as before unless another is clearly
// better. All that is needed is there when decoding too, so nothing is sent, and it follows the data byte by byte.
enum { LN_BEAT = 6 };
LN_IN void ln_beat(LnPast *y, int64_t i, int b) {
    if (i < 64) return;
    const uint32_t was = y->beat;
#ifdef MX_ANY
    static const uint8_t FAR[64] __attribute__((aligned(64))) = {31, 31, 30, 30, 29, 29, 28, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23, 22, 22, 21, 21, 20, 20, 19, 19, 18, 18, 17, 17, 16, 16,
        15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 255};
#endif
#ifdef MX_SIMD
    const __m512i o = _mm512_load_si512(y->alike), rest = _mm512_sub_epi8(o, _mm512_and_si512(_mm512_srli_epi16(o, 2), _mm512_set1_epi8(63)));
    const __m512i c = _mm512_mask_add_epi8(rest, _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(y->buf + i - 64), _mm512_set1_epi8((char)b)), rest, _mm512_set1_epi8(63));
    _mm512_store_si512(y->alike, c);
    const __m512i v = _mm512_subs_epu8(c, _mm512_load_si512(FAR));
    const __m256i h = _mm256_max_epu8(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    const __m128i q = _mm_xor_si128(_mm_max_epu8(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), _mm_set1_epi8(-1));
    const int top = 255 - (_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(q, _mm_srli_epi16(q, 8)))) & 255);
    const uint32_t at = 1 + (uint32_t)__builtin_clzll(_mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8((char)top)));
#elif defined MX_HALF
    __m256i v[2];
#pragma GCC unroll 2
    for (int k = 0; k < 2; k++) {
        __m256i *const to = (__m256i *)y->alike + k;
        const __m256i o = _mm256_load_si256(to), rest = _mm256_sub_epi8(o, _mm256_and_si256(_mm256_srli_epi16(o, 2), _mm256_set1_epi8(63)));
        const __m256i is = _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)(y->buf + i - 64 + 32 * k)), _mm256_set1_epi8((char)b));
        const __m256i c = _mm256_add_epi8(rest, _mm256_and_si256(is, _mm256_set1_epi8(63)));
        _mm256_store_si256(to, c);
        v[k] = _mm256_subs_epu8(c, _mm256_load_si256((const __m256i *)FAR + k));
    }
    const __m256i h = _mm256_max_epu8(v[0], v[1]);
    const __m128i q = _mm_xor_si128(_mm_max_epu8(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)), _mm_set1_epi8(-1));
    const int top = 255 - (_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu8(q, _mm_srli_epi16(q, 8)))) & 255);
    const __m256i top32 = _mm256_set1_epi8((char)top);
    const uint32_t at = 1 + (uint32_t)__builtin_clzll((uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v[1], top32)) << 32 | (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v[0], top32)));
#else
    int top = 0;
    uint32_t at = 2;
    for (int k = 0; k < 64; k++) y->alike[k] = (uint8_t)(y->alike[k] - (y->alike[k] >> 2) + (y->buf[i - 64 + k] == b ? 63 : 0));
    for (uint32_t d = 2; d <= 64; d++) { const int v = y->alike[64 - d] - (int)(d - 1) / 2; if (v > top) { top = v; at = d; } }
#endif
    const int here = y->alike[64 - was] - (int)(was - 1) / 2;
    // a jump, so that what follows from the length can begin before this is known: mostly it stays
    if (__builtin_expect(top > (here > 0 ? here : 0) + LN_BEAT, 0)) { __asm__ volatile(""); y->beat = at; }
}
LN_IN void ln_seen(LnPast *y, int64_t i, int b, const int list, const int more) {   // byte i was b
    const uint32_t k = LN_KIND[b], o2 = y->c4 & 0xffff;
    if (list == LN_TEXT) y->ind2[o2] = (uint16_t)(y->ind2[o2] << 8 | b);
    const uint32_t four = y->c4 >> 24;
    y->c8 = y->c8 << 8 | four; y->c4 = y->c4 << 8 | (uint32_t)b;
    if (list >= LN_PIXELS) return;
    if (list != LN_TEXT) {
        ln_beat(y, i, b);
        if (list != LN_CODE) y->twice = y->twice << 2 | (uint32_t)(four == (uint32_t)b) << 1 | (b == 0);
        if (list != LN_TABLES) y->form = y->form << 4 | LN_FORM[b];
        if (list == LN_EVEN) return;
        if (list == LN_CODE) y->as = MX_NEXT[0][y->as][b]; else y->zeros = y->zeros << 1 | (b == 0);
        if (list != LN_TABLES) { y->let = k & LN_LETTER ? ln_2(y->let, (uint32_t)b | 32) : 0; return; }
        y->into = y->into + 1 == y->step ? 0 : y->into + 1;
        if (!((i + 1) & ((1 << LN_STEP) - 1))) { y->step = y->steps[(i + 1) >> LN_STEP]; y->into = (uint32_t)((i + 1) % y->step); }
        return;
    }
    y->shape = (k ^ y->cls) & 15 ? (y->shape + k) * 0x9E3779B1u : y->shape;
    y->cls = y->cls << 4 | (k & 15);
    y->num = ln_2(k & LN_DIGIT ? y->num | 1 : y->num, k & LN_DIGIT ? 3 : (uint32_t)b);
    const int64_t above = y->fat[y->cur ^ 1][y->field] + (i - y->fat[y->cur][y->field]);       // the same place in this field of the line before
    if (y->field > y->fields[y->cur ^ 1] || !y->bol || above >= y->bol || y->buf[above] != b) y->off = 2;
    if (k & LN_CUT) y->off = b != '\n' && y->off;
    if (k & LN_LETTER) y->let = ln_2(y->let, (uint32_t)b | 32); else { y->l1 = y->let ? y->let : y->l1; y->let = 0; }
    y->signs = k & (LN_LETTER | LN_DIGIT) ? y->signs : y->signs << 8 | (uint32_t)b;
    if (!(k & LN_CUT)) y->fhash = ln_2(y->fhash, (uint32_t)b);
    else {
        y->fh[y->cur][y->field] = y->fhash;
        y->fhash = 0;
        if (b == '\n') { y->fields[y->cur] = y->field; y->cur ^= 1; y->field = 0; y->num = 0; y->shape = 0; y->pbol = y->bol; y->bol = i + 1; } else y->field += y->field < 255;
        y->field = cl_seen(&y->columns, b, y->field);
        y->fat[y->cur][y->field] = i + 1;
    }
    if (y->count) ar_seen(&y->nums, b, y->c4, y->columns.wide ? y->field + 1 : 0);
    if (y->rel.on) rl_seen(&y->rel, y->buf, i, b);
    if (more & 2) ne_seen(&y->near, b);
    if (more & 1) bk_seen(&y->back, y->buf, i, b);
    if (more & 4) af_seen(&y->after, b);
}

// ---- the predictor
#ifndef LN_RISK0
#define LN_RISK0 23
#endif
#ifndef LN_BLOCKB
#define LN_BLOCKB 5
#endif
#ifndef LN_RISKB
#define LN_RISKB 14
#endif
enum { LN_BLOCK = 1 << LN_BLOCKB, LN_RISKS = LN_RISKB, LN_LEVELS = 20, LN_KINDS = LN_LEVELS * 24 };
typedef struct { uint16_t whole, one, two, spare; } LnRun;   // how often the last byte came again; each bit of it, up to the first wrong one; and of the one before
typedef struct {                                             // what is worked out for a byte before it is coded
    uint32_t x[16], o[2][16], h2[16], f[16];                 // the hashes; where the entries and slots lie; the second nibble's hashes; the features
    uint32_t rel[8];                                         // what each context's entry is relative to: twice the same byte
    int64_t ptr;
    int len, old, set;                                       // set: whether that has been done, as a match may settle it alone
    uint32_t back;                                           // the byte that distances foretell | 256 | how surely << 9, or 0
    uint32_t c4, c8, told, field, by1, by2, after[AF_KEYS];                  // told: the digit foretold, as an entry; or 0; field: the same by relations; by1, by2: what else selects weights
    int hold, wrong, span; uint32_t hp, form; uint16_t odds[LN_BLOCKB];                            // a block that the match may carry, see ln_holds(): 1 + how far it did, or 0 if that isn't asked; this byte is known not to be the match's; and how likely
} __attribute__((aligned(64))) LnSoon;
typedef struct Ln {
    // The bits' weights, for pairs of inputs. 16384 is 1. A half byte has 15 nodes: 1 is its first bit, and 2k and 2k+1 come after node k.
    int brief;                                               // 1: is the data so short that another list may have a say?
    struct Opinion *opinion;                                   // another list that has a say, or NULL
    int16_t w[4][17][8][16][2] __attribute__((aligned(64))); // by the match (3: for the byte that was ruled out), the first half, and the node
    int16_t u[3][512][8][4][2] __attribute__((aligned(64))); // three more sets: by the last byte, the kinds of the last two, and the column; the half, and the bit's place in it
    float v[17][4][16] __attribute__((aligned(64)));         // and the second layer's, by the first half and the node
    float vn[2][4][4] __attribute__((aligned(64)));          // for the byte that was ruled out: by the half and the bit's place
    MxSlot *row[8];
    MxSlot st[256 * 17], o1[256 * 17], mm[256 * 8 * 17], mo[256 * 8 * 17];
    MxSlot *t;                                               // LN_D tables of 2^tb slots
    uint32_t *last;                                          // LN_L of 2^lb: the last byte, the one before that differed, 7 bits: how often in a row * 2 + whether there was one; 8 bits to check
    LnRun run[LN_L][128];                                    // by those 5 bits; from 64 on, for the digits foretold
    int16_t aw[(LN_L + 1) * 4 * 16][16] __attribute__((aligned(32))), a1[256][16] __attribute__((aligned(32)));   // the question's weights
    float ab[(LN_L + 1) * 4 * 16][3], a1b[256];
    uint16_t quarrel[LNQ_ALL][1 << LN_QBITS];                // by the form of the last bytes, see mx_formed(): where a voice said something else than the match, how often it was right and not the match
    uint16_t sure[3][64];                                    // how often the match was right, by its length, and the distances and the arithmetic, by how sure they are
    uint16_t alone[AF_MOST + 1], against[AF_MOST + 1][8];       // what comes after the same values: how often it was right, by how often in a row; and where another guess differed
    uint16_t hint[65536], formed[1 << LN_HBITS];             // how often the answer was yes, by the automaton's state and the byte; and by the form of the last bytes
    int tb, ts, lb;
    int64_t most;                                            // the encoder stops when it has written more than this
    int64_t pause, paused;                                   // and pauses at the first multiple of 256 from `pause` on, 1 or more; where it did, or 0 if it came to the end
    LnSoon held[LN_AHEAD];                                   // what it had made ready there
    int64_t ahead, wrong;                                    // the encoder has made ready what comes before `ahead`; the byte that ended a block
    int watch, was, span;                                    // 1 + the kind of the last block, if it wasn't asked for; and how long the match was before it; the length of the block
    uint32_t chance[LN_BLOCK] __attribute__((aligned(64))), spot[LN_BLOCK], forms[LN_BLOCK];   // of the places of this block: the chance that the match ends there, where that is counted, and the form after it
    int64_t look;                                            // the next place where a block may begin
    uint32_t form;                                           // of the bytes that the matches know, as in MxMatch
    uint32_t risk[1 << LN_RISKS];                            // by that form: how often matches ended there, of 2^32
    uint16_t hold[LN_KINDS];                                       // how often a match carries all of a block: by its length, whether the match before it says the same, and whether one ended where it comes from
    LnPast y;
    Kept kept;
    uint32_t c4, as, hist, turn;
    float lr;
    MxMatch f;
} Ln;

// Which start applies: by the bits so far, the match, the bit's place, and how many contexts agree.
static int ln_depth(int c0) { return ilog2u((uint64_t)(c0 | 1)) - 1; }
#ifndef LN_UNBORN
#include "born_ln.h"
#endif
static int ln_fb(int64_t n) { const int b = ilog2u((uint64_t)n) - 3; return b < 10 ? 10 : b > MX_MOST ? MX_MOST : b; }      // an entry for every 8 bytes
static Ln *ln_new(int64_t n, int64_t own, int which) {
    const int list = LN_KINDOF(which);     // own: how much of the n bytes it sees itself
    const int b = ilog2u((uint64_t)n) - 1, more = n >= 2 << 20 ? LN_MORE : 0;
    const int tb = b < 10 ? 10 : b > LN_TB + more ? LN_TB + more : b, lb = b < 10 ? 10 : b > LN_LB + more ? LN_LB + more : b;
    const size_t slots = (size_t)LN_D << tb;
    void *part[5];
    const int fb = ln_fb(own);
    #define LN_SIZES(tb, lb, fb) (const size_t[]){sizeof(Ln), ((size_t)LN_D << (tb)) * sizeof(MxSlot), (sizeof(uint32_t) * LN_L << (lb)) + 64, sizeof(int32_t) << ((tb) + 3), sizeof(int32_t) << (fb)}
    Ln *m = tables_new(5, LN_SIZES(tb, lb, fb), part);
    m->most = m->pause = INT64_MAX;
    m->tb = tb;
    m->ts = 33 - tb;
    m->lb = lb;
    m->t = part[1];
    m->last = part[2];
    pthread_once(&ln_once, ln_tables);
#ifdef APART
    last_bytes_ready();
#endif
    MxSlot fresh = {{0}};
    for (int i = 1; i < 16; i++) fresh.c[i] = 2048 << 4;
    for (size_t i = 0; i < slots; i++) m->t[i] = fresh;
    for (int i = 0; i < 256 * 17; i++) m->o1[i] = m->st[i] = fresh;
    for (int i = 0; i < 256 * 8 * 17; i++) m->mm[i] = m->mo[i] = fresh;
#ifdef LN_UNBORN
    for (int k = 0; k < LN_L; k++) for (int r = 0; r < 32; r++) m->run[k][r] = (LnRun){(uint16_t)(65536 * (1 - 1.0 / (2.2 + (r >> 1) * (r & 1 ? 0.7 : 2)))), 45000, 45000, 0};
    for (int r = 0; r < 64; r++) m->run[LN_TOLD][64 + r] = (LnRun){(uint16_t)(65536 * (1 - 1.0 / (2.5 + (r >> 1 & 7)))), 50000, 50000, 0};
    #define BORN_NW1(r, j) ((j) < 8 ? 2700 : 1300)
    #define BORN_NV1(r, s) 0.25f
    for (int i = 0; i < (LN_L + 1) * 4 * 16; i++) { for (int k = 0; k < 16; k++) m->aw[i][k] = k < 8 ? 3000 : -2000; m->ab[i][0] = 0; m->ab[i][1] = m->ab[i][2] = 0.15f; }
    for (int i = 0; i < 256; i++) for (int k = 0; k < 16; k++) m->a1[i][k] = k < 8 ? 3000 : -2000;
    for (int i = 0; i < 65536; i++) m->hint[i] = 45000;
#else
    for (int k = 0; k < LN_L; k++) for (int r = 0; r < 32; r++) m->run[k][r] = (LnRun){BORN_NR[list][k][r][0], BORN_NR[list][k][r][1], BORN_NR[list][k][r][2], 0};
    for (int r = 0; r < 64; r++) m->run[LN_TOLD][64 + r] = (LnRun){BORN_NT[list][r][0], BORN_NT[list][r][1], BORN_NT[list][r][2], 0};
    #define BORN_NW1(r, j) BORN_NW[list][r][j]
    #define BORN_NV1(r, s) ((float)BORN_NV[list][r][s] / 4096.0f)
    for (int i = 0; i < (LN_L + 1) * 4 * 16; i++) { memcpy(m->aw[i], BORN_NA[list][i >> 4], 32); for (int s = 0; s < 3; s++) m->ab[i][s] = (float)BORN_NB[list][i >> 4][s] / 4096.0f; }
    for (int i = 0; i < 256; i++) memcpy(m->a1[i], BORN_NA1[list], 32);
    for (int i = 0; i < 65536; i++) m->hint[i] = BORN_NH[list][68];
#endif
    for (int j = 0; j < 16; j++) {
        for (int q = 0; q < 4; q++) for (int x = 0; x < 17; x++) for (int k = 0; k < 16; k++) m->w[q][x][j >> 1][k][j & 1] = BORN_NW1(q * 8 + (x ? 4 : 0) + ln_depth(k), j);
        for (int q = 0; q < 3; q++) for (int x = 0; x < 512; x++) for (int k = 0; k < 4; k++) m->u[q][x][j >> 1][k][j & 1] = BORN_NW1(32 + q * 8 + (x & 1) * 4 + k, j);
    }
    for (int q = 0; q < 4; q++) {
        for (int x = 0; x < 17; x++) for (int k = 0; k < 16; k++) m->v[x][q][k] = BORN_NV1((x ? 4 : 0) + ln_depth(k), q);
        for (int x = 0; x < 2; x++) for (int k = 0; k < 4; k++) m->vn[x][q][k] = BORN_NV1(8 + x * 4 + k, q);
    }
    mx_match_init(&m->f, m->tb + 3, part[3], fb, part[4]);
    m->y.wide = which >> 6; m->y.pixel = (which >> 4 & 3) + 1;
    ar_new(&m->y.nums);
    for (int r = 0; r < 2; r++) for (int z = 0; z < 2; z++) m->run[LN_TOLD][64 + 2 + r * 16 + z] = m->run[LN_TOLD][64 + 14 + r * 16 + z];
    for (int r = 0; r < 192; r++) m->sure[r >> 6][r & 63] = 32768;
    for (int k = 0; k < 1 << LN_HBITS; k++) m->formed[k] = 32768;
    for (int v = 0; v < LNQ_ALL; v++) for (int k = 0; k < 1 << LN_QBITS; k++) m->quarrel[v][k] = 32768;
    kp_new(&m->kept);
    static const uint16_t HOLDS[LN_LEVELS] = {65529, 65523, 65512, 65490, 65445, 65356, 65177, 64822, 64116, 62729, 60044, 55013, 46181, 32543, 16160, 3985, 242};   // as likely as the chances say: 65535 * exp(-1.4 * 2^(level - 14))
    for (int k = 0; k < LN_KINDS; k++) m->hold[k] = HOLDS[k / 24];
    for (int k = 0; k < 1 << LN_RISKS; k++) m->risk[k] = 1u << LN_RISK0;
    for (int r = 0; r <= AF_MOST; r++) { m->alone[r] = 32768; for (int k = 0; k < 8; k++) m->against[r][k] = 24000; }
    for (int k = 0; k < AF_KEYS; k++) for (int r = 0; r < 64; r++) m->run[LN_AFTER[k]][64 + r] = (LnRun){(uint16_t)(65536 * (1 - 1.0 / (1.5 + (r >> 1)))), 55000, 45000, 0};
    for (int r = 0; r < 64; r++) m->run[LN_FIELD][64 + r] = (LnRun){(uint16_t)(65536 * (1 - 1.0 / (1.5 + (r >> 1)))), 55000, 45000, 0};
    return m;
}
static void ln_free(Ln *m) { free(m->y.steps); free(m->f.broke); rl_free(&m->y.rel); bk_free(&m->y.back); af_free(&m->y.after); free(m); }
// The bytes that one takes which sees `own` of the n bytes, at most
static int64_t ln_takes(int64_t n, int64_t own) {
    const int b = ilog2u((uint64_t)n) - 1, more = n >= 2 << 20 ? LN_MORE : 0, tb = b < 10 ? 10 : b > LN_TB + more ? LN_TB + more : b, lb = b < 10 ? 10 : b > LN_LB + more ? LN_LB + more : b;
    const size_t *const size = LN_SIZES(tb, lb, ln_fb(own));
    int64_t all = 2 << 20;                               // whole pages
    for (int i = 0; i < 5; i++) all += (int64_t)size[i];
    return all + (int64_t)(9 * rl_room(own)) + (8ll << RL_BITS) + (own >> LN_STEP) * 2 + (own >> 5) + (int64_t)bk_room(own) + (int64_t)af_room(AF_BITS);
}
// Goes on from what a has learned of `from` bytes on its own, for data that ends at n.
static Ln *ln_fork(const Ln *a, int64_t from, int64_t n) {
    void *part[5];
    const size_t *const size = LN_SIZES(a->tb, a->lb, ln_fb(n) > a->f.fb ? ln_fb(n) : a->f.fb);
    Ln *const m = tables_new(5, size, part);
    memcpy(m, a, sizeof *m); memcpy(part[1], a->t, size[1]); memcpy(part[2], a->last, size[2]); memcpy(part[3], a->f.at, size[3]); 
    m->f.far = part[4];                                  // a larger one: each entry goes to all places that its hash may have there
    while (sizeof(int32_t) << m->f.fb < size[4]) m->f.fb++;
    for (int64_t i = 0; i < 1ll << m->f.fb; i++) m->f.far[i] = a->f.far[i >> (m->f.fb - a->f.fb)];
   
    m->t = part[1]; m->last = part[2]; m->f.at = part[3]; m->f.line = m->f.at + (a->f.line - a->f.at);
    if (a->y.steps) { m->y.steps = got(calloc((size_t)(n >> LN_STEP) + 2, sizeof(uint16_t))); memcpy(m->y.steps, a->y.steps, (size_t)(from >> LN_STEP) * sizeof(uint16_t)); }
    if (a->f.broke) { m->f.broke = got(calloc((size_t)(n >> 5) + 8, 1)); memcpy(m->f.broke, a->f.broke, (size_t)(from >> 5) + 1); }
    rl_fork(&m->y.rel, &a->y.rel, n);
    bk_fork(&m->y.back, &a->y.back); af_fork(&m->y.after, &a->y.after);
    ne_begin(&m->y.near);
    return m;
}

// The neighbors of byte i in a picture.
LN_IN void ln_around(const LnPast *y, const uint8_t *buf, int64_t i, LnSoon *s, const int list) {
    const int64_t T = y->wide, z = list == LN_PIXELS ? 1 : y->pixel, u = i - T, uu = u - T, u3 = uu - T;
    const int one = list == LN_PIXELS, in = u3 >= 0;         // T is LN_NARROWEST at least, so all of them are there from the fourth row on, and all are known
    #define V(p) ((in || (p) >= 0) ? (uint32_t)buf[p] : 0u)
    const uint32_t v0 = V(i - z), v1 = V(i - 2 * z), v2 = V(one ? i - 3 : i - 1), v3 = V(u), v4 = V(u - z), v5 = V(u + z), v6 = V(uu), v7 = V(one ? u - 2 : u - 1), v8 = V(u + 2 * z), v9 = V(one ? uu + 1 : i - 2),
        v10 = V(uu - z), v11 = V(one ? i - 4 : u - 2), v12 = V(u3), v13 = V(one ? u + 3 : i - 3), v14 = V(one ? u - 3 : u - 2 * z), v15 = V(one ? uu + 2 : uu + z);
    #undef V
    s->c4 = v0 | v1 << 8 | v2 << 16 | v3 << 24; s->c8 = v4 | v5 << 8 | v6 << 16 | v7 << 24;
    const uint32_t c = v8 | v9 << 8 | v10 << 16 | v11 << 24, d = v12 | v13 << 8 | v14 << 16 | v15 << 24;
    for (int k = 0; k < 16; k++) s->f[k] = (c & LN_MASK3[list - LN_PIXELS][k]) * 0x27D4EB2Fu + (d & LN_MASK4[list - LN_PIXELS][k]) * 0x165667B1u;
    // which of them are the same as others
    #define EQ(a, b) ((uint32_t)(a == b))
    const uint32_t same = EQ(v0, v3) | EQ(v3, v4) << 1 | EQ(v0, v4) << 2 | EQ(v3, v5) << 3;
    s->by1 = same | EQ(v0, v1) << 4 | EQ(v3, v6) << 5 | EQ(v4, v7) << 6 | EQ(v5, v8) << 7;
    s->by2 = same | EQ(v0, v5) << 4 | EQ(v1, v7) << 5 | EQ(v5, v9) << 6 | EQ(v0, v6) << 7;
    #undef EQ
    for (int k = 0; k < 8; k++) s->rel[k] = 0;
    s->told = s->field = 0;
}
// What the contexts are made of, before byte i.
enum { LN_OFF = (int)(0x9E3779B1u * 0x7ed1b41du) };
// Whose bytes were right so often: a match of which length does as well?
LN_IN int ln_as_long(uint32_t right) { return right > 64000 ? 40 : right > 60000 ? 24 : right > 52000 ? 12 : right > 36000 ? 7 : 4; }
LN_IN uint32_t ln_tell(const uint32_t *say) { for (int k = 0; k < AF_KEYS; k++) if (say[k]) return say[k]; return 0; }
LN_IN int ln_near(int len) { return len < 5 ? 0 : len < 6 ? 1 : len < 7 ? 2 : len < 8 ? 3 : len < 12 ? 4 : len < 24 ? 5 : 6; }
LN_IN uint32_t ln_sum(const Arith *m) { const uint32_t e = ar_next(m); return e ? (e & 255) | (64 + (e >> 8) * 2) << 16 : 0; }
LN_IN uint32_t ln_back(const Back *y, const uint8_t *buf) { const uint32_t w = bk_next(y, buf); return w ? (w & 255) | 256 | (w >> 8) << 9 : 0; }
LN_IN void ln_features(const LnPast *y, const uint8_t *buf, int64_t i, LnSoon *s, const int list, const int more) {
    if (list >= LN_PIXELS) { ln_around(y, buf, i, s, list); return; }
    s->c4 = y->c4; s->c8 = y->c8;
    if (list != LN_TEXT) {
        const int steps = list == LN_TABLES;
        const uint32_t part = (uint32_t)i & 3, odd = ((uint32_t)i & 1) + 5, let = y->let + 3, L = y->step, place = (y->into | L << 12) + 0x600000;
        const int64_t up = i - L, up2 = up - L;              // the same place in the record before, and in the one before that
        const uint32_t a = steps && up >= 0 ? buf[up] : 0, a2 = steps && up2 >= 0 ? buf[up2] : 0;
        const uint32_t two = a | a2 << 8 | 0x700000, word = (part ? (y->c4 & ((1u << 8 * part) - 1)) | part << 28 : 0) + 7;   // word: what there is of these 4 bytes
        // By rows, as long as they seem at this byte: those above, and how the last two bytes differ from theirs
        const uint32_t T = y->beat, l = y->c4 & 255, l2 = y->c4 >> 8 & 255;
        const int64_t r1 = i - T, r2 = r1 - T;
        const uint32_t e = r1 >= 0 ? buf[r1] : 0, el = r1 > 0 ? buf[r1 - 1] : 0, em = r1 > 1 ? buf[r1 - 2] : 0, e2 = list != LN_EVEN && list != LN_CODE && r2 >= 0 ? buf[r2] : 0;
        const uint32_t both = ((l - el) & 255) | ((l2 - em) & 255) << 8 | T << 16 | 0x6000000, down = ((l - el) & 255) | ((e - e2) & 255) << 8 | T << 16 | 0x5000000;
        const uint32_t on = (uint32_t)((int)(e << 8 | el) + (int8_t)(l - el)) >> 8 & 255;   // of a number of more than a byte, lowest first, that has moved a little from the one above
        #define PUT(...) do { const uint32_t f_[16] __attribute__((aligned(64))) = {__VA_ARGS__}; LN_PUT(s->f, f_); } while (0)
#ifdef MX_SIMD
        #define LN_PUT(to, f) _mm512_store_si512(to, _mm512_setr_epi32((int)f[0], (int)f[1], (int)f[2], (int)f[3], (int)f[4], (int)f[5], (int)f[6], (int)f[7], (int)f[8], (int)f[9], (int)f[10], (int)f[11], 0, 0, 0, 0))
#elif defined MX_HALF
        #define LN_PUT(to, f) do { _mm256_store_si256((__m256i *)(to), _mm256_setr_epi32((int)f[0], (int)f[1], (int)f[2], (int)f[3], (int)f[4], (int)f[5], (int)f[6], (int)f[7])); \
            _mm256_store_si256((__m256i *)(to) + 1, _mm256_setr_epi32((int)f[8], (int)f[9], (int)f[10], (int)f[11], 0, 0, 0, 0)); } while (0)
#else
        #define LN_PUT(to, f) memcpy(to, f, 64)
#endif
        #define REL(...) do { const uint32_t b_[8] __attribute__((aligned(32))) = {__VA_ARGS__}; LN_REL(s->rel, b_); } while (0)
#ifdef MX_ANY
        #define LN_REL(to, b) _mm256_store_si256((__m256i *)(to), _mm256_mullo_epi32(_mm256_setr_epi32((int)b[0], (int)b[1], (int)b[2], (int)b[3], (int)b[4], (int)b[5], (int)b[6], (int)b[7]), _mm256_set1_epi32(0x101)))
#else
        #define LN_REL(to, b) for (int k_ = 0; k_ < 8; k_++) (to)[k_] = b[k_] * 0x101u
#endif
        if (list == LN_EVEN) { PUT(odd, (y->twice & 0xffff) + 0xb00000, odd, both, 0, 0, 0, odd, 0, word, odd, odd); REL(0, 0, 0, on, 0, 0, 0, 0); }
        else if (list == LN_TABLES) { PUT(0, place, 0, odd, down, place, y->zeros, 0, e | T << 8 | 0x900000, 0, two, 0); REL(a, 0, 0, 0, on, a, 0, 0); }
        else if (list == LN_CODE) { PUT(down, 0, 0, y->form, 0, y->as + 0x100, let, both, 0, y->as + 0x100, 0, (y->form & 0xffff) + 0xdd0000); REL(on, 0, 0, 0, 0, 0, 0, on); }
        else { PUT((y->twice & 255) | T << 8 | 0x3450000, let, down, 0, (y->form & 0xffffff) + 0xaa000000, y->twice, y->zeros + 0xcc, 0, y->twice & 255, y->form & 0xffff, 0, 0); REL(on, 0, on, 0, on, 0, 0, 0); }
        #undef REL
        #undef LN_REL
        #undef PUT
        #undef LN_PUT
        s->by1 = list == LN_EVEN ? part : list == LN_TABLES ? y->twice & 255 : list == LN_CODE ? y->as : y->form & 255;
        s->by2 = list == LN_EVEN ? y->form >> 4 & 255 : list == LN_TABLES ? y->into & 255 : list == LN_ROWS ? y->zeros & 255 : y->c4 >> 8 & 255;
        s->told = s->field = 0;
        return;
    }
    const uint32_t cur = y->cur, field = y->field;
    const int64_t col = i - y->bol, up = y->pbol + col, from = y->fat[cur ^ 1][field] + (i - y->fat[cur][field]);
    const int line = y->pbol < y->bol, had = field <= y->fields[cur ^ 1] && y->bol;    // is there a line before, and had it such a field?
    const uint32_t above = line && up < y->bol ? buf[up] : 0, next = line && up + 1 < y->bol ? buf[up + 1] : 0, bf = had && from < y->bol ? buf[from] : 0;
    const uint32_t whole = had ? y->fh[cur ^ 1][field] : 0, two = y->ind2[y->c4 & 0xffff] + 0x20000u, into = (uint32_t)(i - y->fat[cur][field]);     // whole: all of the field above
    // Place 2 has the last byte too, by its mask. Where a number is near, that is taken off again: 0x9E3779B1 / 0xC2B2AE35 modulo 2^32, as the hash multiplies them
    const uint32_t near2 = more & 2 && y->near.context[1] ? ln_2(y->near.context[1], 1) + 0x3000000u - (y->c4 & 255) * LN_OFF : y->let || !(LN_KIND[y->c4 & 255] & LN_DIGIT) ? y->let + 3 : y->fhash + 0x4c0003;
    const uint32_t near8 = more & 2 && y->near.context[0] ? ln_2(y->near.context[0], 0) + 0x3000000u : bf + 0x70000 + (field << 8) + (y->off << 20);
    const uint32_t five = ln_2(y->signs, y->let) + 21;
#ifdef MX_SIMD
    // written as one: to read what was written in parts, the processor would have to wait
    const __m512i f = _mm512_setr_epi32((int)(ln_2(y->let, y->l1) + 5), (int)y->num, (int)near2, (int)(ln_2(whole, y->fhash) + 17), (int)(y->shape + y->fhash), (int)(five),
        (int)((above << 8 | next) + 0x280000), 0, (int)near8, (int)(y->cls + 24), 0, (int)two, 0, 0, 0, 0);
    _mm512_store_si512(s->f, f);
#elif defined MX_HALF
    _mm256_store_si256((__m256i *)s->f, _mm256_setr_epi32((int)(ln_2(y->let, y->l1) + 5), (int)y->num, (int)near2, (int)(ln_2(whole, y->fhash) + 17), (int)(y->shape + y->fhash), (int)(five), (int)((above << 8 | next) + 0x280000), 0));
    _mm256_store_si256((__m256i *)s->f + 1, _mm256_setr_epi32((int)near8, (int)(y->cls + 24), 0, (int)two, 0, 0, 0, 0));
#else
    const uint32_t f[16] = {ln_2(y->let, y->l1) + 5, y->num, near2, ln_2(whole, y->fhash) + 17, y->shape + y->fhash, five, (above << 8 | next) + 0x280000, 0, near8, y->cls + 24, 0, two};
    memcpy(s->f, f, 64);
#endif
    for (int k = 0; k < AF_KEYS; k++) s->after[k] = more & 4 ? y->after.say[k] : 0;
    s->by1 = y->cls & 255; s->by2 = (field & 15) << 4 | (into < 15 ? into : 15);
    s->told = ln_sum(&y->nums);
    uint32_t g = y->rel.on ? rl_next(&y->rel, buf) : 0;
    s->back = more & 1 ? ln_back(&y->back, buf) : 0;
    if (!g && s->back) g = (s->back & 255) | s->back >> 9 << 8;
    s->field = g ? (g & 255) | (64 + (g >> 8) * 2) << 16 : 0;
}
// Where they lead: the entries, and the pairs of slots in bytes. They are fetched ahead of use.
LN_IN void ln_where(const Ln *m, LnSoon *s, const int list, const int more) {
#ifdef MX_SIMD
    __m512i x = _mm512_mullo_epi32(_mm512_and_si512(_mm512_set1_epi32((int)s->c4), _mm512_load_si512(LN_A[list])), _mm512_set1_epi32((int)0x9E3779B1u));
    x = _mm512_add_epi32(x, _mm512_mullo_epi32(_mm512_and_si512(_mm512_set1_epi32((int)s->c8), _mm512_load_si512(LN_B[list])), _mm512_set1_epi32((int)0x85EBCA6Bu)));
    x = _mm512_add_epi32(x, _mm512_mullo_epi32(_mm512_load_si512(s->f), _mm512_set1_epi32((int)0xC2B2AE35u)));
    x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 15)); x = _mm512_mullo_epi32(x, _mm512_set1_epi32(0x2C1B3C6D)); x = _mm512_xor_si512(x, _mm512_srli_epi32(x, 13));
    _mm512_store_si512(s->x, x);
    const __m256i n8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), lo = _mm512_castsi512_si256(x), hi = _mm512_extracti64x4_epi64(x, 1);
    const __m256i at = _mm256_add_epi32(_mm256_srl_epi32(lo, _mm_cvtsi32_si128(32 - m->lb)), _mm256_sll_epi32(n8, _mm_cvtsi32_si128(m->lb)));
    const __m256i to = _mm256_add_epi32(_mm256_slli_epi32(_mm256_srl_epi32(hi, _mm_cvtsi32_si128(m->ts)), 6), _mm256_sll_epi32(n8, _mm_cvtsi32_si128(m->tb + 5)));
    _mm512_store_si512(s->o[0], _mm512_inserti64x4(_mm512_castsi256_si512(at), to, 1));
#elif defined MX_HALF
    const __m256i n8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
#pragma GCC unroll 2
    for (int k = 0; k < 2; k++) {
        __m256i x = _mm256_mullo_epi32(_mm256_and_si256(_mm256_set1_epi32((int)s->c4), _mm256_load_si256((const __m256i *)LN_A[list] + k)), _mm256_set1_epi32((int)0x9E3779B1u));
        x = _mm256_add_epi32(x, _mm256_mullo_epi32(_mm256_and_si256(_mm256_set1_epi32((int)s->c8), _mm256_load_si256((const __m256i *)LN_B[list] + k)), _mm256_set1_epi32((int)0x85EBCA6Bu)));
        x = _mm256_add_epi32(x, _mm256_mullo_epi32(_mm256_load_si256((const __m256i *)s->f + k), _mm256_set1_epi32((int)0xC2B2AE35u)));
        x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 15)); x = _mm256_mullo_epi32(x, _mm256_set1_epi32(0x2C1B3C6D)); x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 13));
        _mm256_store_si256((__m256i *)s->x + k, x);
        _mm256_store_si256((__m256i *)s->o[0] + k, k ? _mm256_add_epi32(_mm256_slli_epi32(_mm256_srl_epi32(x, _mm_cvtsi32_si128(m->ts)), 6), _mm256_sll_epi32(n8, _mm_cvtsi32_si128(m->tb + 5)))
            : _mm256_add_epi32(_mm256_srl_epi32(x, _mm_cvtsi32_si128(32 - m->lb)), _mm256_sll_epi32(n8, _mm_cvtsi32_si128(m->lb))));
    }
#else
    for (int k = 0; k < LN_L + LN_D; k++) s->x[k] = mx_mix((s->c4 & LN_A[list][k]) * 0x9E3779B1u + (s->c8 & LN_B[list][k]) * 0x85EBCA6Bu + s->f[k] * 0xC2B2AE35u);
    for (int k = 0; k < LN_L; k++) s->o[0][k] = (s->x[k] >> (32 - m->lb)) + ((uint32_t)k << m->lb);
    for (int k = 0; k < LN_D; k++) s->o[0][LN_L + k] = ((s->x[LN_L + k] >> m->ts) << 6) + ((uint32_t)k << (m->tb + 5));
#endif
#pragma GCC unroll 8
    for (int k = 0; k < LN_L; k++) __builtin_prefetch(m->last + s->o[0][k], 1);
#pragma GCC unroll 4
    for (int k = 0; k < LN_D; k++) __builtin_prefetch((const char *)m->t + s->o[0][LN_L + k], 1);
}
// The slots for the second nibble, once the first is known.
LN_IN void ln_second(const Ln *m, LnSoon *s, uint32_t nib) {
#ifdef MX_ANY
    __m128i h = _mm_add_epi32(_mm_load_si128((const __m128i *)(s->x + LN_L)), _mm_set1_epi32((int)((nib + 1) * 0xC2B2AE35u)));
    h = _mm_xor_si128(h, _mm_srli_epi32(h, 15)); h = _mm_mullo_epi32(h, _mm_set1_epi32(0x2C1B3C6D)); h = _mm_xor_si128(h, _mm_srli_epi32(h, 13));
    _mm_store_si128((__m128i *)s->h2, h);
    _mm_store_si128((__m128i *)s->o[1], _mm_add_epi32(_mm_slli_epi32(_mm_srl_epi32(h, _mm_cvtsi32_si128(m->ts)), 6), _mm_sll_epi32(_mm_setr_epi32(0, 1, 2, 3), _mm_cvtsi32_si128(m->tb + 5))));
#else
    for (int k = 0; k < LN_D; k++) { s->h2[k] = mx_mix(s->x[LN_L + k] + (nib + 1) * 0xC2B2AE35u); s->o[1][k] = ((s->h2[k] >> m->ts) << 6) + ((uint32_t)k << (m->tb + 5)); }
#endif
#pragma GCC unroll 4
    for (int k = 0; k < LN_D; k++) __builtin_prefetch((const char *)m->t + s->o[1][k], 1);
}
// The rows of counters for a nibble: hi is 0 for the first, and else 1 + the first.
LN_IN void ln_rows(Ln *m, const uint32_t *h, const uint32_t *at, int hi, int pb, int len, int old) {
    m->row[0] = &m->o1[(m->c4 & 255) * 17 + (uint32_t)hi];
    m->row[5] = &m->mo[old * 17 + hi]; m->row[6] = &m->st[m->as * 17 + (uint32_t)hi];
    m->row[7] = &m->mm[((pb & 255) * 8 + mx_len8(pb ? len : 0)) * 17 + hi];
    MxSlot **const row = m->row + 1;
#ifdef MX_ANY
    char *const t = (char *)m->t;                            // for each what mx_slot does
    #define FOUR(d) _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_loadu_si32(t + at[0] + d), *(const int *)(t + at[1] + d), 1), *(const int *)(t + at[2] + d), 2), *(const int *)(t + at[3] + d), 3)
    const __m128i x = FOUR(0), y = FOUR(32), low = _mm_set1_epi32(0xffff), i15 = _mm_set1_epi32(15 << 16);
    #undef FOUR
    const __m128i chk = _mm_or_si128(_mm_and_si128(_mm_load_si128((const __m128i *)h), low), _mm_set1_epi32(1)), place = _mm_load_si128((const __m128i *)at);
#ifdef MX_SIMD
    const __mmask8 is0 = _mm_cmpeq_epi32_mask(_mm_and_si128(x, low), chk), is1 = _mm_cmpeq_epi32_mask(_mm_and_si128(y, low), chk);
    const __mmask8 two = (__mmask8)(~is0 & (is1 | _mm_cmpgt_epu32_mask(_mm_and_si128(x, i15), _mm_and_si128(y, i15))));
#else
    const __m128i is0 = _mm_cmpeq_epi32(_mm_and_si128(x, low), chk), is1 = _mm_cmpeq_epi32(_mm_and_si128(y, low), chk);
    const __m128i two = _mm_andnot_si128(is0, _mm_or_si128(is1, _mm_cmpgt_epi32(_mm_and_si128(x, i15), _mm_and_si128(y, i15))));
#endif
    uint32_t to[4] __attribute__((aligned(16))), checks[4] __attribute__((aligned(16))), miss[4] __attribute__((aligned(16)));
    _mm_store_si128((__m128i *)checks, chk);
#ifdef MX_SIMD
    _mm_store_si128((__m128i *)to, _mm_mask_add_epi32(place, two, place, _mm_set1_epi32(32)));
    _mm_store_si128((__m128i *)miss, _mm_maskz_set1_epi32((__mmask8)~(is0 | is1), -1));
#else
    _mm_store_si128((__m128i *)to, _mm_add_epi32(place, _mm_and_si128(two, _mm_set1_epi32(32))));
    _mm_store_si128((__m128i *)miss, _mm_xor_si128(_mm_or_si128(is0, is1), _mm_set1_epi32(-1)));
#endif
#pragma GCC unroll 4
    for (int k = 0; k < LN_D; k++) {
        __m256i *const p = (__m256i *)(t + to[k]);
#ifdef MX_SIMD
        _mm256_store_si256(p, _mm256_mask_set1_epi16(_mm256_mask_mov_epi16(_mm256_load_si256(p), (__mmask16)miss[k], _mm256_set1_epi16((short)(2048 << 4))), 1, (short)checks[k]));
#else
        const __m256i was = _mm256_blendv_epi8(_mm256_load_si256(p), _mm256_set1_epi16((short)(2048 << 4)), _mm256_set1_epi32((int)miss[k]));
        _mm256_store_si256(p, _mm256_blend_epi32(was, _mm256_blend_epi16(was, _mm256_set1_epi16((short)checks[k]), 1), 1));
#endif
        row[k] = (MxSlot *)p;
    }
#else
    for (int k = 0; k < LN_D; k++) row[k] = mx_slot((MxSlot *)((char *)m->t + at[k]), (uint16_t)(h[k] | 1));
#endif
}

// ---- what the 8 contexts remember
#ifdef MX_HALF
LN_IN __m128i ln_lanes(uint32_t of) { const __m128i b = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128); return _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16((short)of), b), b); }     // a mask's bits, as lanes
LN_IN __m256i ln_lanes32(uint32_t of) { const __m256i b = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128); return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)of), b), b); }
#endif
typedef struct {
#ifdef MX_ANY
    __m256i e, check;                                        // the entries, without the bits to check, or 0; and those bits
    __m128i b1, b2, whole, one, two, y1, y2;                 // the last bytes, and those before; how likely; y: as log2 of the odds, for their bits
    __m256i in;                                              // the question's inputs: from the contexts that say so, and from the others
#else
    uint32_t e[8], check[8];
    uint8_t b1[8], b2[8];
    uint16_t whole[8], one[8], two[8];
    int16_t y1[8], y2[8], in[16];
#endif
    LnRun *u[8];
    uint32_t any, on1, on2;                                  // which have an entry; whose last byte isn't ruled out; which have one before it
} LnKnown;
// log2 of the odds, for probabilities of 16 bits: a float's bits, read as an integer, are its logarithm with straight lines between the
// powers of 2. 1024 is 1.
#ifdef MX_ANY
LN_IN __m128i ln_odds(__m128i p) {
    const __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(p));
    const __m256i r = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_castps_si256(_mm256_add_ps(a, _mm256_set1_ps(16.0f))), _mm256_castps_si256(_mm256_sub_ps(_mm256_set1_ps(65552.0f), a))), 13);
#ifdef MX_SIMD
    return _mm256_cvtepi32_epi16(r);
#else
    return _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
#endif
}
LN_IN int ln_sum8(__m256i x) {
    const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)), b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e));
    return _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xb1)));
}
#else
static int16_t ln_odds1(float yes, float no) { int32_t a, b; memcpy(&a, &yes, 4); memcpy(&b, &no, 4); return (int16_t)((a - b) >> 13); }
static int16_t ln_odds(uint16_t p) { return ln_odds1((float)p + 16.0f, 65552.0f - (float)p); }
static int16_t ln_adds(int a, int b) { const int s = a + b; return (int16_t)(s < -32768 ? -32768 : s > 32767 ? 32767 : s); }
static int16_t ln_times(int a, int b) { return (int16_t)((a * b + (1 << 14)) >> 15); }
#endif
LN_IN void ln_known(Ln *m, LnSoon *q, LnKnown *l, const int list, const int more) {
    uint32_t *const at = q->o[0];
    if (more & 4) for (int k = 0; k < AF_KEYS; k++) if (q->after[k]) { const int j = LN_AFTER[k]; at[j] = ((uint32_t)LN_L << m->lb) + 2 + (uint32_t)k; m->last[at[j]] = q->after[k] | q->x[j] << 24; }
    if (q->field) { at[LN_FIELD] = ((uint32_t)LN_L << m->lb) + 1; m->last[at[LN_FIELD]] = q->field | q->x[LN_FIELD] << 24; }
    if (q->told) { at[LN_TOLD] = (uint32_t)LN_L << m->lb; m->last[at[LN_TOLD]] = q->told | q->x[LN_TOLD] << 24; }   // an entry of its own
#ifdef MX_ANY
    #define FOUR(j) _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128((int)m->last[at[j]]), (int)m->last[at[j + 1]], 1), (int)m->last[at[j + 2]], 2), (int)m->last[at[j + 3]], 3)
    const __m256i e0 = _mm256_set_m128i(FOUR(4), FOUR(0)), H = _mm256_slli_epi32(_mm256_load_si256((const __m256i *)q->x), 24);
    #undef FOUR
#ifdef MX_SIMD
    __m256i e = _mm256_maskz_and_epi32(_mm256_testn_epi32_mask(_mm256_xor_si256(e0, H), _mm256_set1_epi32((int)0xff000000)), e0, _mm256_set1_epi32(0xffffff)), r = _mm256_srli_epi32(e, 16);
    if (list != LN_TEXT) e = _mm256_mask_add_epi8(e, 0x33333333, e, _mm256_load_si256((const __m256i *)q->rel));
    l->e = e; l->check = H; l->b1 = _mm256_cvtepi32_epi8(e); l->b2 = _mm256_cvtepi32_epi8(_mm256_srli_epi32(e, 8));
#else
    const __m256i alike = _mm256_cmpeq_epi32(_mm256_srli_epi32(_mm256_xor_si256(e0, H), 24), _mm256_setzero_si256());
    __m256i e = _mm256_and_si256(_mm256_and_si256(e0, alike), _mm256_set1_epi32(0xffffff)), r = _mm256_srli_epi32(e, 16);
    if (list != LN_TEXT) e = _mm256_add_epi8(e, _mm256_load_si256((const __m256i *)q->rel));      // which has only the two lower bytes
    l->e = e; l->check = H;
    const __m256i by = _mm256_shuffle_epi8(e, _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, -1, -1, -1, -1, -1, -1, -1, -1)));
    const __m128i both = _mm_unpacklo_epi32(_mm256_castsi256_si128(by), _mm256_extracti128_si256(by, 1));
    l->b1 = _mm_move_epi64(both); l->b2 = _mm_srli_si128(both, 8);
#endif
    uint32_t place[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)place, _mm256_add_epi32(r, _mm256_setr_epi32(0, 128, 256, 384, 512, 640, 768, 896)));
    LnRun *const runs = (LnRun *)m->run;                     // all of them, one context's after the other's
    __m128i u[8];
#pragma GCC unroll 8
    for (int k = 0; k < 8; k++) { l->u[k] = runs + place[k]; u[k] = _mm_loadl_epi64((const __m128i *)l->u[k]); }
    const __m128i a = _mm_unpacklo_epi16(u[0], u[1]), b = _mm_unpacklo_epi16(u[2], u[3]), c = _mm_unpacklo_epi16(u[4], u[5]), d = _mm_unpacklo_epi16(u[6], u[7]);
    const __m128i a2 = _mm_unpacklo_epi32(a, b), b2 = _mm_unpackhi_epi32(a, b), c2 = _mm_unpacklo_epi32(c, d), d2 = _mm_unpackhi_epi32(c, d);
    l->whole = _mm_unpacklo_epi64(a2, c2); l->one = _mm_unpackhi_epi64(a2, c2); l->two = _mm_unpacklo_epi64(b2, d2);
#ifdef MX_SIMD
    l->any = _mm256_test_epi32_mask(r, r); l->on2 = _mm256_test_epi32_mask(r, _mm256_set1_epi32(1));
#else
    l->any = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(r, _mm256_setzero_si256()))); l->on2 = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(r, 31)));
#endif
#else
    l->any = l->on2 = 0;
    for (int k = 0; k < 8; k++) {
        const uint32_t e = m->last[at[k]], r = e >> 24 == (q->x[k] & 255) ? e >> 16 & 127 : 0;
        l->check[k] = q->x[k] << 24; l->e[k] = e >> 24 == (q->x[k] & 255) ? e & 0xffffff : 0;
        if (list != LN_TEXT) l->e[k] = (l->e[k] & 0xff0000) | ((l->e[k] & 0xff00) + (q->rel[k] & 0xff00)) & 0xff00 | (l->e[k] + q->rel[k]) & 255;
        l->b1[k] = (uint8_t)l->e[k]; l->b2[k] = (uint8_t)(l->e[k] >> 8);
        l->u[k] = &m->run[k][r]; l->whole[k] = l->u[k]->whole; l->one[k] = l->u[k]->one; l->two[k] = l->u[k]->two;
        l->any |= (uint32_t)(r != 0) << k; l->on2 |= (r & 1) << k;
    }
#endif
    l->on1 = l->any;
}
LN_IN uint32_t ln_who(const LnKnown *l, int byte) {          // the contexts whose last byte this is
#ifdef MX_SIMD
    return _mm_cmpeq_epi8_mask(l->b1, _mm_set1_epi8((char)byte)) & l->any;
#elif defined MX_HALF
    return (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(l->b1, _mm_set1_epi8((char)byte))) & l->any;
#else
    uint32_t is = 0;
    for (int k = 0; k < 8; k++) is |= (uint32_t)(l->b1[k] == byte) << k;
    return is & l->any;
#endif
}
#ifdef MX_SIMD
#define LN_ONLY(of, x) _mm_maskz_mov_epi16((__mmask8)(of), x)     // the lanes of a mask, and 0 in the others
#elif defined MX_HALF
#define LN_ONLY(of, x) _mm_and_si128(ln_lanes(of), x)
#endif
LN_IN int ln_likeliest(const LnKnown *l) {                   // the last byte of the context that is surest; the first if several are
#ifdef MX_ANY
    const uint32_t at = (uint32_t)_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(LN_ONLY(l->on1, l->whole), _mm_set1_epi16(-1)))) >> 16 & 7;
    return (int)((uint64_t)_mm_cvtsi128_si64(l->b1) >> (8 * at) & 255);
#else
    int at = 0, most = -1;
    for (int k = 0; k < 8; k++) { const int p = l->on1 >> k & 1 ? l->whole[k] : 0; if (p > most) { most = p; at = k; } }
    return l->b1[at];
#endif
}
// The question's inputs, times its weights.
LN_IN int ln_ask(LnKnown *l, uint32_t yes, const int16_t *a0, const int16_t *a1) {
    const uint32_t no = l->on1 & ~yes;
#ifdef MX_ANY
    const __m128i st = ln_odds(LN_ONLY(l->on1, l->whole));
    l->in = _mm256_set_m128i(LN_ONLY(no, _mm_add_epi16(st, _mm_set1_epi16(1024))), LN_ONLY(yes, st));
    return ln_sum8(_mm256_madd_epi16(_mm256_adds_epi16(_mm256_load_si256((const __m256i *)a0), _mm256_load_si256((const __m256i *)a1)), l->in));
#else
    uint32_t sum = 0;
    for (int k = 0; k < 8; k++) { const int16_t st = ln_odds(l->whole[k]); l->in[k] = yes >> k & 1 ? st : 0; l->in[k + 8] = (int16_t)(no >> k & 1 ? st + 1024 : 0); }
    for (int k = 0; k < 16; k++) sum += (uint32_t)(ln_adds(a0[k], a1[k]) * l->in[k]);
    return (int)sum;
#endif
}
LN_IN void ln_answered(const LnKnown *l, float error, int16_t *a0, int16_t *a1) {
#ifdef MX_ANY
    const __m256i by = _mm256_mulhrs_epi16(l->in, _mm256_set1_epi16((short)_mm_cvtss_si32(_mm_set_ss(error * 524288))));
    _mm256_store_si256((__m256i *)a0, _mm256_adds_epi16(_mm256_load_si256((const __m256i *)a0), by)); _mm256_store_si256((__m256i *)a1, _mm256_adds_epi16(_mm256_load_si256((const __m256i *)a1), by));
#else
    const int e = (int16_t)lrintf(error * 524288);
    for (int k = 0; k < 16; k++) { const int by = ln_times(l->in[k], e); a0[k] = ln_adds(a0[k], by); a1[k] = ln_adds(a1[k], by); }
#endif
}

// ---- the bits
#ifdef __AVX512VNNI__
#define LN_ADD(sum, a, b) _mm512_dpwssd_epi32(sum, a, b)     // a's pairs times b's, added to the sum
#elif defined MX_SIMD
#define LN_ADD(sum, a, b) _mm512_add_epi32(sum, _mm512_madd_epi16(a, b))
#endif
typedef struct { int byte, lq, out; uint32_t kinds, col; } LnBits;    // the byte, when encoding; how far the match is to be trusted; 256 + the byte that is ruled out, or 0; what else selects weights
#ifdef MX_ANY
#define N16(f) {f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11), f(12), f(13), f(14), f(15)}
#define DEEP(k) ((k) < 2 ? 0 : (k) < 4 ? 1 : (k) < 8 ? 2 : 3)
#define TWICE(k) (0x0101 * (k))
#define ALIKE(k) TWICE(0x1f << (4 - DEEP(k)) & 0x1f)
#define START(k) TWICE((k) ? (k) << (4 - DEEP(k)) : 0xff)
#define NEXT1(k) TWICE(8 >> DEEP(k))
#define PLACE(k) (0x03020100 + 0x04040404 * DEEP(k))
static const uint16_t LN_ALIKE[16] __attribute__((aligned(32))) = N16(ALIKE), LN_START[16] __attribute__((aligned(32))) = N16(START), LN_NEXT[16] __attribute__((aligned(32))) = N16(NEXT1);
static const uint32_t LN_PLACE[16] __attribute__((aligned(64))) = N16(PLACE), LN_DEEP[16] __attribute__((aligned(64))) = N16(DEEP);
#undef TWICE
#undef ALIKE
#undef START
#undef NEXT1
#undef PLACE
#undef DEEP
#undef N16
#endif
typedef struct {
    float fine[16] __attribute__((aligned(64)));             // for each node, the logarithm of the odds to base 2
#ifdef MX_SIMD
    __m512i in[8], W[8], q[4]; __m512 d[4], V[4];
#elif defined MX_HALF
    __m256i in[8][2], W[8][2], q[4][2]; __m256 d[4][2], V[4][2];
#else
    int16_t in[16][16]; int32_t dq[4][16]; float d[4][16];
#endif
    int32_t place[16];
} LnMid;
// Codes half a byte: c0 is 1, or 16 + the first half. No weight and no counter serves two of the 15 nodes in it, so all that could come is
// predicted at once, and what did come is learned at once. Bit by bit, each would wait for the one before.
LN_IN int ln_nibble(Ln *m, Coder *c, const LnKnown *l, const LnBits *b, const int half, const int c0, const int out, const int phase, LnMid *mid) {      // phase 1: only says what it foretells, 2: only learns, 1 left what it needs in `mid`; 0: all
    const int first = half ? c0 & 15 : 0, x = half ? 1 + first : 0;
    const int near = out && (!half || out >> 4 == c0), no = half ? out & 15 : out >> 4 & 15;   // near: it may go as the byte that is ruled out
    int16_t (*const w)[16][2] = m->w[b->lq][x], (*const wn)[16][2] = m->w[3][x];
    int16_t (*const u[3])[4][2] = {m->u[0][(m->c4 & 255) * 2 + (uint32_t)half], m->u[1][b->kinds * 2 + (uint32_t)half], m->u[2][b->col * 2 + (uint32_t)half]};
    float (*const v)[16] = m->v[x], (*const vn)[4] = m->vn[half];
    const float rate = m->lr * 524288;
    const uint32_t notway = near ? LN_WAY.way[no] : 0;
    int32_t place[16] __attribute__((aligned(64)));          // of each node's probability in SQUASH_T
#ifdef MX_SIMD
    // the inputs, in pairs, for 16 nodes: from the counters
    const __m512i one32 = _mm512_castps_si512(_mm512_set1_ps(1.0f));
    __m512i in[8], W[8], q[4];
    __m512 d[4], V[4];
    if (phase == 2) { memcpy(in, mid->in, sizeof in); memcpy(W, mid->W, sizeof W); memcpy(q, mid->q, sizeof q); memcpy(d, mid->d, sizeof d); memcpy(V, mid->V, sizeof V); memcpy(place, mid->place, sizeof place); } else {
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        __m512i y[2];
#pragma GCC unroll 2
        for (int j = 0; j < 2; j++) {
            const __m512 p1 = _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)m->row[2 * i + j])), 4)), _mm512_set1_ps(0.5f));
            y[j] = _mm512_srai_epi32(_mm512_sub_epi32(_mm512_castps_si512(p1), _mm512_castps_si512(_mm512_sub_ps(_mm512_set1_ps(4096.0f), p1))), 13);
        }
        in[i] = _mm512_mask_blend_epi16(0xaaaaaaaau, y[0], _mm512_slli_epi32(y[1], 16));
    }
    // and from the last bytes: on a byte's way, what its next bit is
    __m128i n1, n2;
    const __m128i i15 = _mm_set1_epi8(15), i16 = _mm_set1_epi8(16);
    if (!half) {
        n1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l->b1, 4), i15), i16); n2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l->b2, 4), i15), i16);
        n1 = _mm_maskz_mov_epi8((__mmask16)l->on1, n1); n2 = _mm_maskz_mov_epi8((__mmask16)l->on2, n2);
    } else {
        const __m128i h = _mm_set1_epi8((char)(first << 4)), hi = _mm_set1_epi8((char)0xf0);
        n1 = _mm_maskz_mov_epi8(_mm_mask_cmpeq_epi8_mask((__mmask16)l->on1, _mm_and_si128(l->b1, hi), h), _mm_or_si128(_mm_and_si128(l->b1, i15), i16));
        n2 = _mm_maskz_mov_epi8(_mm_mask_cmpeq_epi8_mask((__mmask16)l->on2, _mm_and_si128(l->b2, hi), h), _mm_or_si128(_mm_and_si128(l->b2, i15), i16));
    }
    int32_t y1[4] __attribute__((aligned(16))), y2[4] __attribute__((aligned(16)));
    _mm_store_si128((__m128i *)y1, l->y1); _mm_store_si128((__m128i *)y2, l->y2);
    const __m512i alike = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i *)LN_ALIKE)), start = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i *)LN_START)), next = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i *)LN_NEXT));
#pragma GCC unroll 2
    for (int i = 0; i < 2; i++) {
        const __m512i at = _mm512_inserti64x4(_mm512_set1_epi16((short)(2 * i)), _mm256_set1_epi16((short)(2 * i + 1)), 1);
        const __m512i B1 = _mm512_permutexvar_epi16(at, _mm512_castsi128_si512(n1)), B2 = _mm512_permutexvar_epi16(at, _mm512_castsi128_si512(n2));
        const __mmask64 k1 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(B1, alike), start), k2 = _mm512_mask_cmpeq_epi8_mask(~k1, _mm512_and_si512(B2, alike), start);
        const __mmask64 no1 = _mm512_mask_testn_epi8_mask(k1, B1, next) | _mm512_mask_testn_epi8_mask(k2, B2, next);
#pragma GCC unroll 2
        for (int j = 0; j < 2; j++) {
            const __m512i y = _mm512_mask_mov_epi16(_mm512_maskz_mov_epi16((__mmask32)(k1 >> (32 * j)), _mm512_set1_epi32(y1[2 * i + j])), (__mmask32)(k2 >> (32 * j)), _mm512_set1_epi32(y2[2 * i + j]));
            in[4 + 2 * i + j] = _mm512_mask_sub_epi16(y, (__mmask32)(no1 >> (32 * j)), _mm512_setzero_si512(), y);
        }
    }
    // times each of the four sets of weights
    __m512i q2[4];
    const __m512i deep = _mm512_load_si512(LN_PLACE);
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
        W[i] = _mm512_load_si512(w[i]);
        if (near) W[i] = _mm512_mask_mov_epi32(W[i], (__mmask16)notway, _mm512_load_si512(wn[i]));
        __m512i *const to = i & 1 ? q2 : q;
        to[0] = i < 2 ? _mm512_madd_epi16(in[i], W[i]) : LN_ADD(to[0], in[i], W[i]);
#pragma GCC unroll 3
        for (int s = 1; s < 4; s++) {
            const __m512i a = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)u[s - 1][i])), deep);
            to[s] = i < 2 ? _mm512_madd_epi16(in[i], a) : LN_ADD(to[s], in[i], a);
        }
    }
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        const __m512i a = _mm512_srai_epi32(_mm512_add_epi32(q[s], q2[s]), 1);                          // 2^23 is 1
        q[s] = _mm512_max_epi32(_mm512_min_epi32(a, _mm512_set1_epi32(96468992)), _mm512_set1_epi32(-96468992));     // 11.5
        d[s] = _mm512_mul_ps(_mm512_cvtepi32_ps(q[s]), _mm512_set1_ps(0x1p-23f));
        V[s] = _mm512_load_ps(v[s]);
    }
    #define VV(s) (near ? _mm512_mask_permutexvar_ps(V[s], (__mmask16)notway, _mm512_load_si512(LN_DEEP), _mm512_castps128_ps512(_mm_load_ps(vn[s]))) : V[s])
    const __m512 sum = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(VV(0), d[0]), _mm512_mul_ps(VV(2), d[2])), _mm512_add_ps(_mm512_mul_ps(VV(1), d[1]), _mm512_mul_ps(VV(3), d[3])));
    #undef VV
    const __m512 to = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(sum, _mm512_set1_ps(177.445678f)), _mm512_set1_ps(2047.0f)), _mm512_set1_ps(-2047.0f));      // as mx_squash
    _mm512_store_si512(place, _mm512_add_epi32(_mm512_cvttps_epi32(to), _mm512_set1_epi32(2048)));
    if (phase == 1) { _mm512_store_ps(mid->fine, sum); memcpy(mid->in, in, sizeof in); memcpy(mid->W, W, sizeof W); memcpy(mid->q, q, sizeof q); memcpy(mid->d, d, sizeof d); memcpy(mid->V, V, sizeof V); memcpy(mid->place, place, sizeof place); return 0; }
    }
#elif defined MX_HALF
    // As above, each vector in two halves: the first has the nodes of the first three bits, the second those of the last. [2]: which half.
    const __m256i one32 = _mm256_castps_si256(_mm256_set1_ps(1.0f));
    const __m256i *const PLACE = (const __m256i *)LN_PLACE, *const DEEP = (const __m256i *)LN_DEEP, *const not = (const __m256i *)LN_LANE.way[no];
    __m256i in[8][2], W[8][2], q[4][2];
    __m256 d[4][2], V[4][2];
    if (phase == 2) { memcpy(in, mid->in, sizeof in); memcpy(W, mid->W, sizeof W); memcpy(q, mid->q, sizeof q); memcpy(d, mid->d, sizeof d); memcpy(V, mid->V, sizeof V); memcpy(place, mid->place, sizeof place); } else {
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
#pragma GCC unroll 2
        for (int f = 0; f < 2; f++) {
            __m256i y[2];
#pragma GCC unroll 2
            for (int j = 0; j < 2; j++) {
                const __m256 p1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_load_si128((const __m128i *)m->row[2 * i + j] + f)), 4)), _mm256_set1_ps(0.5f));
                y[j] = _mm256_srai_epi32(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(_mm256_sub_ps(_mm256_set1_ps(4096.0f), p1))), 13);
            }
            in[i][f] = _mm256_blend_epi16(y[0], _mm256_slli_epi32(y[1], 16), 0xaa);
        }
    }
    const __m128i i15 = _mm_set1_epi8(15), i16 = _mm_set1_epi8(16), of1 = _mm_packs_epi16(ln_lanes(l->on1), _mm_setzero_si128()), of2 = _mm_packs_epi16(ln_lanes(l->on2), _mm_setzero_si128());
    __m128i n1, n2;
    if (!half) {
        n1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l->b1, 4), i15), i16); n2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l->b2, 4), i15), i16);
        n1 = _mm_and_si128(n1, of1); n2 = _mm_and_si128(n2, of2);
    } else {
        const __m128i h = _mm_set1_epi8((char)(first << 4)), hi = _mm_set1_epi8((char)0xf0);
        n1 = _mm_and_si128(_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(l->b1, hi), h), of1), _mm_or_si128(_mm_and_si128(l->b1, i15), i16));
        n2 = _mm_and_si128(_mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(l->b2, hi), h), of2), _mm_or_si128(_mm_and_si128(l->b2, i15), i16));
    }
    int32_t y1[4] __attribute__((aligned(16))), y2[4] __attribute__((aligned(16)));
    _mm_store_si128((__m128i *)y1, l->y1); _mm_store_si128((__m128i *)y2, l->y2);
    int16_t of[2][8] __attribute__((aligned(16)));           // two contexts' half bytes in each
    _mm_store_si128((__m128i *)of[0], n1); _mm_store_si128((__m128i *)of[1], n2);
    const __m256i alike = _mm256_load_si256((const __m256i *)LN_ALIKE), start = _mm256_load_si256((const __m256i *)LN_START), next = _mm256_load_si256((const __m256i *)LN_NEXT), none = _mm256_setzero_si256();
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        const __m256i B1 = _mm256_set1_epi16(of[0][i]), B2 = _mm256_set1_epi16(of[1][i]);
        const __m256i k1 = _mm256_cmpeq_epi8(_mm256_and_si256(B1, alike), start), k2 = _mm256_andnot_si256(k1, _mm256_cmpeq_epi8(_mm256_and_si256(B2, alike), start));
        const __m256i neg = _mm256_or_si256(_mm256_and_si256(k1, _mm256_cmpeq_epi8(_mm256_and_si256(B1, next), none)), _mm256_and_si256(k2, _mm256_cmpeq_epi8(_mm256_and_si256(B2, next), none)));
        const __m256i Y1 = _mm256_set1_epi32(y1[i]), Y2 = _mm256_set1_epi32(y2[i]);
#pragma GCC unroll 2
        for (int f = 0; f < 2; f++) {
            #define WIDE(x) _mm256_cvtepi8_epi16(f ? _mm256_extracti128_si256(x, 1) : _mm256_castsi256_si128(x))
            const __m256i y = _mm256_or_si256(_mm256_and_si256(WIDE(k1), Y1), _mm256_and_si256(WIDE(k2), Y2)), sign = WIDE(neg);
            #undef WIDE
            in[4 + i][f] = _mm256_sub_epi16(_mm256_xor_si256(y, sign), sign);
        }
    }
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        __m256i to[4], to2[4];                               // two sums of each, as the processor adds several at once
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) {
            W[i][f] = _mm256_load_si256((const __m256i *)w[i] + f);
            if (near) W[i][f] = _mm256_blendv_epi8(W[i][f], _mm256_load_si256((const __m256i *)wn[i] + f), not[f]);
            __m256i *const t = i & 1 ? to2 : to;
            const __m256i a = _mm256_madd_epi16(in[i][f], W[i][f]);
            t[0] = i < 2 ? a : _mm256_add_epi32(t[0], a);
#pragma GCC unroll 3
            for (int s = 1; s < 4; s++) {
                const __m256i b4 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)u[s - 1][i]));
                const __m256i e = _mm256_madd_epi16(in[i][f], f ? _mm256_shuffle_epi32(b4, 0xff) : _mm256_shuffle_epi8(b4, PLACE[0]));
                t[s] = i < 2 ? e : _mm256_add_epi32(t[s], e);
            }
        }
#pragma GCC unroll 4
        for (int s = 0; s < 4; s++) {
            const __m256i a = _mm256_srai_epi32(_mm256_add_epi32(to[s], to2[s]), 1);
            q[s][f] = _mm256_max_epi32(_mm256_min_epi32(a, _mm256_set1_epi32(96468992)), _mm256_set1_epi32(-96468992));
            d[s][f] = _mm256_mul_ps(_mm256_cvtepi32_ps(q[s][f]), _mm256_set1_ps(0x1p-23f));
            V[s][f] = _mm256_load_ps(v[s] + 8 * f);
        }
        #define VV(s) _mm256_mul_ps(near ? _mm256_blendv_ps(V[s][f], _mm256_permutevar_ps(_mm256_broadcast_ps((const __m128 *)vn[s]), DEEP[f]), _mm256_castsi256_ps(not[f])) : V[s][f], d[s][f])
        const __m256 sum = _mm256_add_ps(_mm256_add_ps(VV(0), VV(2)), _mm256_add_ps(VV(1), VV(3)));
        #undef VV
        const __m256 most = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(sum, _mm256_set1_ps(177.445678f)), _mm256_set1_ps(2047.0f)), _mm256_set1_ps(-2047.0f));
        _mm256_store_si256((__m256i *)place + f, _mm256_add_epi32(_mm256_cvttps_epi32(most), _mm256_set1_epi32(2048)));
        if (phase == 1) _mm256_store_ps(mid->fine + 8 * f, sum);
    }
    if (phase == 1) { memcpy(mid->in, in, sizeof in); memcpy(mid->W, W, sizeof W); memcpy(mid->q, q, sizeof q); memcpy(mid->d, d, sizeof d); memcpy(mid->V, V, sizeof V); memcpy(mid->place, place, sizeof place); return 0; }
    }
#else
    int16_t in[16][16];
    int32_t dq[4][16];
    float d[4][16];
    if (phase == 2) { memcpy(in, mid->in, sizeof in); memcpy(dq, mid->dq, sizeof dq); memcpy(d, mid->d, sizeof d); memcpy(place, mid->place, sizeof place); }
    else for (int k = 1; k < 16; k++) {
        const int deep = ln_depth(k);
        for (int j = 0; j < 8; j++) {
            const float p1 = (float)(m->row[j]->c[k] >> 4) + 0.5f;
            const int s1 = half ? l->b1[j] & 15 : l->b1[j] >> 4, s2 = half ? l->b2[j] & 15 : l->b2[j] >> 4;
            const int k1 = l->on1 >> j & 1 && (!half || l->b1[j] >> 4 == first) && (16 | s1) >> (4 - deep) == k, k2 = !k1 && l->on2 >> j & 1 && (!half || l->b2[j] >> 4 == first) && (16 | s2) >> (4 - deep) == k;
            const int y = k1 ? l->y1[j] : k2 ? l->y2[j] : 0;
            in[k][j] = ln_odds1(p1, 4096.0f - p1);
            in[k][8 + j] = (int16_t)((k1 ? s1 : s2) >> (3 - deep) & 1 ? y : -y);
        }
        float g[4];
        for (int s = 0; s < 4; s++) {
            uint32_t a = 0;
            for (int j = 0; j < 16; j++) a += (uint32_t)((s ? u[s - 1][j >> 1][deep][j & 1] : (notway >> k & 1 ? wn : w)[j >> 1][k][j & 1]) * in[k][j]);
            const int32_t e = (int32_t)a >> 1;
            dq[s][k] = e > 96468992 ? 96468992 : e < -96468992 ? -96468992 : e;
            d[s][k] = (float)dq[s][k] * 0x1p-23f;
            g[s] = (notway >> k & 1 ? vn[s][deep] : v[s][k]) * d[s][k];
        }
        float y = (g[0] + g[2]) + (g[1] + g[3]);
        if (phase == 1) mid->fine[k] = y;
        y = y * 177.445678f;
        y = y < 2047.0f ? y : 2047.0f; y = y > -2047.0f ? y : -2047.0f;
        place[k] = (int)y + 2048;
    }
    if (phase == 1) { memcpy(mid->in, in, sizeof in); memcpy(mid->dq, dq, sizeof dq); memcpy(mid->d, d, sizeof d); memcpy(mid->place, place, sizeof place); return 0; }
#endif
    // the bits
    const int byte = half ? b->byte & 15 : b->byte >> 4;
    float ev[4];
    int k = 1, coded = 15;
#pragma GCC unroll 4
    for (int z = 0; z < 4; z++) {
        if (half && z == 3 && near && k == (16 | no) >> 1) { k = k << 1 | (~no & 1); coded = 7; ev[3] = 0; break; }     // it is known
        const int p = SQUASH_T[place[k]], is = phase ? byte >> (3 - z) & 1 : code(c, byte >> (3 - z) & 1, p);
        ev[z] = (float)((is << 12) - p) * (LN_VR / 4096);
        k = k << 1 | is;
    }
    // what they teach
    const int h = k & 15;
    const uint32_t way = LN_WAY.way[h] & (coded == 7 ? 0xff : 0xffff);
#ifdef MX_SIMD
    const __m512i pick = _mm512_load_si512(LN_WAY.pick[h]);
    const __m128 evs = _mm_setr_ps(ev[0], ev[1], ev[2], ev[3]);
    #define PAIR(a, b) _mm512_castsi512_si256(_mm512_permutex2var_epi32(a, pick, b))
    const __m512i dq = _mm512_inserti64x4(_mm512_castsi256_si512(PAIR(q[0], q[1])), PAIR(q[2], q[3]), 1);
    // each set's own probability: a float whose bits are these is 2^d, roughly
    const __m512 one = _mm512_set1_ps(1.0f), od = _mm512_castsi512_ps(_mm512_add_epi32(dq, one32)), pq = _mm512_div_ps(od, _mm512_add_ps(od, one));
    __m512i er = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_mov_ps(LN_WAY.bits[h], one), pq), _mm512_set1_ps(rate)));
    er = _mm512_maskz_shuffle_epi8(coded == 7 ? 0x0fff0fff0fff0fffull : ~0ull, er, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13)));
    const __m512i e0 = _mm512_maskz_expand_epi32((__mmask16)way, er);
    const __m512 eV = _mm512_maskz_expand_ps((__mmask16)way, _mm512_castps128_ps512(evs));
    if (near) {
        const __m512i far = _mm512_maskz_mov_epi32((__mmask16)~notway, e0), by = _mm512_maskz_mov_epi32((__mmask16)notway, e0);
        const uint32_t same = way & notway;                  // its first nodes
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) { _mm512_store_si512(w[i], _mm512_adds_epi16(_mm512_load_si512(w[i]), _mm512_mulhrs_epi16(in[i], far))); _mm512_store_si512(wn[i], _mm512_adds_epi16(_mm512_load_si512(wn[i]), _mm512_mulhrs_epi16(in[i], by))); }
        const __m512 eF = _mm512_maskz_mov_ps((__mmask16)~notway, eV);
#pragma GCC unroll 4
        for (int s = 0; s < 4; s++) _mm512_store_ps(v[s], _mm512_fmadd_ps(d[s], eF, V[s]));
        const __m512 dd = _mm512_mul_ps(_mm512_cvtepi32_ps(dq), _mm512_set1_ps(0x1p-23f));
        _mm512_store_ps(vn, _mm512_mask3_fmadd_ps(dd, _mm512_broadcast_f32x4(evs), _mm512_load_ps(vn), (__mmask16)(((1 << __builtin_popcount(same)) - 1) * 0x1111)));
    } else {
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) _mm512_store_si512(w[i], _mm512_adds_epi16(W[i], _mm512_mulhrs_epi16(in[i], e0)));
#pragma GCC unroll 4
        for (int s = 0; s < 4; s++) _mm512_store_ps(v[s], _mm512_fmadd_ps(d[s], eV, V[s]));
    }
    const __m512i i0 = _mm512_inserti64x4(_mm512_castsi256_si512(PAIR(in[0], in[1])), PAIR(in[2], in[3]), 1), i4 = _mm512_inserti64x4(_mm512_castsi256_si512(PAIR(in[4], in[5])), PAIR(in[6], in[7]), 1);
    #undef PAIR
    #define LEARN(s, lanes) do { const __m512i e_ = _mm512_shuffle_i32x4(er, er, lanes); \
        _mm512_store_si512(u[s], _mm512_adds_epi16(_mm512_load_si512(u[s]), _mm512_mulhrs_epi16(i0, e_))); _mm512_store_si512(u[s] + 4, _mm512_adds_epi16(_mm512_load_si512(u[s] + 4), _mm512_mulhrs_epi16(i4, e_))); } while (0)
    LEARN(0, 0x55); LEARN(1, 0xaa); LEARN(2, 0xff);
    #undef LEARN
    const __mmask32 on = way * 0x10001u, yes = LN_WAY.yes[h] * 0x10001u;
    const __m512i aim = _mm512_maskz_set1_epi16(yes, 4095), rates = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i *)LN_RATE)), i15w = _mm512_set1_epi16(15);
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        const __m512i t = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i *)m->row[2 * i])), _mm256_load_si256((const __m256i *)m->row[2 * i + 1]), 1);
        const __m512i n = _mm512_and_si512(t, i15w), o = _mm512_srli_epi16(t, 4);
        const __m512i to2 = _mm512_add_epi16(o, _mm512_mulhrs_epi16(_mm512_sub_epi16(aim, o), _mm512_permutexvar_epi16(n, rates)));
        const __m512i t2 = _mm512_mask_or_epi32(t, 0xffff, _mm512_slli_epi16(to2, 4), _mm512_min_epi16(_mm512_add_epi16(n, _mm512_set1_epi16(1)), i15w));
        const __m512i t3 = _mm512_mask_mov_epi16(t, on, t2);
        _mm256_store_si256((__m256i *)m->row[2 * i], _mm512_castsi512_si256(t3)); _mm256_store_si256((__m256i *)m->row[2 * i + 1], _mm512_extracti64x4_epi64(t3, 1));
    }
#elif defined MX_HALF
    (void)way;
    const __m256i pick = _mm256_load_si256((const __m256i *)LN_LANE.pick[h]);
    #define PICK(x) _mm256_blend_epi32(_mm256_permutevar8x32_epi32((x)[0], pick), _mm256_permutevar8x32_epi32((x)[1], pick), 0x88)      // the numbers of its 4 nodes, twice
    #define PAIR(a, b) _mm256_blend_epi32(PICK(a), PICK(b), 0xf0)
    const __m256i twice = _mm256_broadcastsi128_si256(coded == 7 ? _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, -1, -1, -1, -1) : _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
    const __m256 one = _mm256_set1_ps(1.0f), is = _mm256_broadcast_ps((const __m128 *)LN_LANE.is[h]);
    const __m128 evs = _mm_setr_ps(ev[0], ev[1], ev[2], ev[3]);
    __m256i dq[2], er[2];                                    // of the first two sets of weights, and of the others
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        dq[g] = PAIR(q[2 * g], q[2 * g + 1]);
        const __m256 od = _mm256_castsi256_ps(_mm256_add_epi32(dq[g], one32)), pq = _mm256_div_ps(od, _mm256_add_ps(od, one));
        er[g] = _mm256_shuffle_epi8(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(is, pq), _mm256_set1_ps(rate))), twice);
    }
    const __m256i first4 = _mm256_permute2x128_si256(er[0], er[0], 0), ways[2] = {_mm256_load_si256((const __m256i *)LN_LANE.way[h]), coded == 7 ? _mm256_setzero_si256() : _mm256_load_si256((const __m256i *)LN_LANE.way[h] + 1)};
    const __m256 ev8 = _mm256_set_m128(evs, evs);
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        const __m256i e0 = _mm256_and_si256(f ? _mm256_shuffle_epi32(first4, 0xff) : _mm256_permutevar8x32_epi32(first4, DEEP[0]), ways[f]);
        const __m256 eV = _mm256_and_ps(_mm256_permutevar_ps(ev8, DEEP[f]), _mm256_castsi256_ps(ways[f]));
        if (near) {
            const __m256i far = _mm256_andnot_si256(not[f], e0), by = _mm256_and_si256(not[f], e0);
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++) {
                __m256i *const a = (__m256i *)w[i] + f, *const b = (__m256i *)wn[i] + f;
                _mm256_store_si256(a, _mm256_adds_epi16(_mm256_load_si256(a), _mm256_mulhrs_epi16(in[i][f], far))); _mm256_store_si256(b, _mm256_adds_epi16(_mm256_load_si256(b), _mm256_mulhrs_epi16(in[i][f], by)));
            }
            const __m256 eF = _mm256_andnot_ps(_mm256_castsi256_ps(not[f]), eV);
#pragma GCC unroll 4
            for (int s = 0; s < 4; s++) _mm256_store_ps(v[s] + 8 * f, _mm256_fmadd_ps(d[s][f], eF, V[s][f]));
        } else {
#pragma GCC unroll 8
            for (int i = 0; i < 8; i++) _mm256_store_si256((__m256i *)w[i] + f, _mm256_adds_epi16(W[i][f], _mm256_mulhrs_epi16(in[i][f], e0)));
#pragma GCC unroll 4
            for (int s = 0; s < 4; s++) _mm256_store_ps(v[s] + 8 * f, _mm256_fmadd_ps(d[s][f], eV, V[s][f]));
        }
    }
    if (near) {
        const __m256i same = _mm256_broadcastsi128_si256(_mm_cmpgt_epi32(_mm_set1_epi32(__builtin_popcount(way & notway)), _mm_setr_epi32(0, 1, 2, 3)));      // its first nodes
#pragma GCC unroll 2
        for (int g = 0; g < 2; g++) {
            float *const to = vn[0] + 8 * g;
            const __m256 a = _mm256_load_ps(to);
            _mm256_store_ps(to, _mm256_blendv_ps(a, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dq[g]), _mm256_set1_ps(0x1p-23f)), ev8, a), _mm256_castsi256_ps(same)));
        }
    }
    const __m256i errs[3] = {_mm256_permute2x128_si256(er[0], er[0], 0x11), _mm256_permute2x128_si256(er[1], er[1], 0), _mm256_permute2x128_si256(er[1], er[1], 0x11)};
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        const __m256i x2 = PAIR(in[2 * i], in[2 * i + 1]);
#pragma GCC unroll 3
        for (int s = 0; s < 3; s++) { __m256i *const a = (__m256i *)u[s][2 * i]; _mm256_store_si256(a, _mm256_adds_epi16(_mm256_load_si256(a), _mm256_mulhrs_epi16(x2, errs[s]))); }
    }
    #undef PAIR
    #undef PICK
    const __m256i lower = _mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0), all2 = _mm256_load_si256((const __m256i *)LN_LANE.way2[h]), on = coded == 7 ? _mm256_and_si256(all2, lower) : all2;
    const __m256i aim = _mm256_load_si256((const __m256i *)LN_LANE.aim[h]), i15w = _mm256_set1_epi16(15), low = _mm256_load_si256((const __m256i *)LN_RATE2[0]), high = _mm256_load_si256((const __m256i *)LN_RATE2[1]);
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
        __m256i *const at = (__m256i *)m->row[i];
        const __m256i t = _mm256_load_si256(at), n = _mm256_and_si256(t, i15w), o = _mm256_srli_epi16(t, 4);
        const __m256i r = _mm256_or_si256(_mm256_shuffle_epi8(low, _mm256_or_si256(n, _mm256_set1_epi16((short)0x8000))), _mm256_shuffle_epi8(high, _mm256_or_si256(_mm256_slli_epi16(n, 8), _mm256_set1_epi16(0x80))));
        const __m256i to2 = _mm256_add_epi16(o, _mm256_mulhrs_epi16(_mm256_sub_epi16(aim, o), r));
        _mm256_store_si256(at, _mm256_blendv_epi8(t, _mm256_or_si256(_mm256_slli_epi16(to2, 4), _mm256_min_epi16(_mm256_add_epi16(n, _mm256_set1_epi16(1)), i15w)), on));
    }
#else
    for (int z = 0; z < 4; z++) {
        const int at = (16 | h) >> (4 - z), is = h >> (3 - z) & 1, by = notway >> at & 1;
        if (!(way >> at & 1)) continue;
        for (int s = 0; s < 4; s++) {
            const int32_t ei = dq[s][at] + 0x3f800000;
            float od;
            memcpy(&od, &ei, 4);
            const int e = (int16_t)lrintf(((float)is - od / (od + 1.0f)) * rate);
            float *const f = by ? &vn[s][z] : &v[s][at];
            *f = fmaf(d[s][at], ev[z], *f);
            for (int j = 0; j < 16; j++) { int16_t *const t = s ? &u[s - 1][j >> 1][z][j & 1] : &(by ? wn : w)[j >> 1][at][j & 1]; *t = ln_adds(*t, ln_times(in[at][j], e)); }
        }
        for (int j = 0; j < 8; j++) {
            uint16_t *const t = &m->row[j]->c[at];
            const int n = *t & 15, o = *t >> 4;
            *t = (uint16_t)((o + ((((is ? 4095 : 0) - o) * LN_RATE[n] + (1 << 14)) >> 15)) << 4 | (n < 15 ? n + 1 : 15));
        }
    }
#endif
    return (c0 << 4 | h) & 511;
}

// ---- what is learned
#ifdef MX_ANY
// The probabilities of these bytes' bits, after `byte`: each bit up to the first that differs was right, and that one was wrong.
LN_IN __m128i ln_judge(__m128i p, __m128i b, __m256i byte, uint32_t on) {
#ifdef MX_SIMD
    const __m256i P = _mm256_cvtepu16_epi32(p), j = _mm256_min_epi32(_mm256_lzcnt_epi32(_mm256_slli_epi32(_mm256_xor_si256(_mm256_cvtepu8_epi32(b), byte), 24)), _mm256_set1_epi32(8));   // bits alike
    __m256i q = _mm256_add_epi32(P, _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(_mm256_set1_epi32(65535), P), j), 6));
    q = _mm256_mask_sub_epi32(q, _mm256_cmplt_epi32_mask(j, _mm256_set1_epi32(8)), q, _mm256_srli_epi32(q, 6));
    return _mm256_cvtepi32_epi16(_mm256_mask_mov_epi32(P, (__mmask8)on, q));
#else
    const __m256i P = _mm256_cvtepu16_epi32(p), x = _mm256_xor_si256(_mm256_cvtepu8_epi32(b), byte);
    const __m256i top = _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(x, x), _mm256_set1_epi32(1)))), 23), j = _mm256_sub_epi32(_mm256_set1_epi32(135), top);     // bits alike
    __m256i q = _mm256_add_epi32(P, _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(_mm256_set1_epi32(65535), P), j), 6));
    q = _mm256_sub_epi32(q, _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), j), _mm256_srli_epi32(q, 6)));
    q = _mm256_blendv_epi8(P, q, ln_lanes32(on));
    return _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
#endif
}
#else
static uint16_t ln_judge(uint32_t p, int b, int byte) {
    int j = 0;
    while (j < 8 && !((b ^ byte) >> (7 - j) & 1)) j++;
    p += (65535 - p) * (uint32_t)j >> 6;
    return (uint16_t)(j < 8 ? p - (p >> 6) : p);
}
#endif
// How far each context was right with `byte`; spelled: whether its bits were coded, for which the bits' probabilities count.
LN_IN void ln_runs(const LnKnown *l, int byte, uint32_t ok, const int spelled) {
#ifdef MX_ANY
    const __m256i B = _mm256_set1_epi32(byte);
#ifdef MX_SIMD
    const __m128i by = _mm_srli_epi16(_mm_xor_si128(l->whole, _mm_maskz_set1_epi16((__mmask8)ok, -1)), LN_WR);   // to 65535, or to 0
    const __m128i w = _mm_mask_mov_epi16(l->whole, (__mmask8)l->any, _mm_mask_add_epi16(_mm_sub_epi16(l->whole, by), (__mmask8)ok, l->whole, by));
#else
    const __m128i good = ln_lanes(ok), by = _mm_srli_epi16(_mm_xor_si128(l->whole, good), LN_WR);
    const __m128i w = _mm_blendv_epi8(l->whole, _mm_blendv_epi8(_mm_sub_epi16(l->whole, by), _mm_add_epi16(l->whole, by), good), ln_lanes(l->any));
#endif
    const __m128i o = spelled ? ln_judge(l->one, l->b1, B, l->on1) : l->one, t = spelled ? ln_judge(l->two, l->b2, B, l->on2) : l->two;
    const __m128i a = _mm_unpacklo_epi16(w, o), b = _mm_unpackhi_epi16(w, o), e = _mm_unpacklo_epi16(t, t), f = _mm_unpackhi_epi16(t, t);
    const __m128i g[4] = {_mm_unpacklo_epi32(a, e), _mm_unpackhi_epi32(a, e), _mm_unpacklo_epi32(b, f), _mm_unpackhi_epi32(b, f)};
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) { _mm_storel_epi64((__m128i *)l->u[2 * k], g[k]); _mm_storeh_pd((double *)l->u[2 * k + 1], _mm_castsi128_pd(g[k])); }
#else
    for (int k = 0; k < 8; k++) {
        LnRun *const u = l->u[k];
        if (l->any >> k & 1) u->whole = (uint16_t)(ok >> k & 1 ? l->whole[k] + ((65535 - l->whole[k]) >> LN_WR) : l->whole[k] - (l->whole[k] >> LN_WR));
        if (spelled && l->on1 >> k & 1) u->one = ln_judge(l->one[k], l->b1[k], byte);
        if (spelled && l->on2 >> k & 1) u->two = ln_judge(l->two[k], l->b2[k], byte);
    }
#endif
}
// The entries after `byte`: once more the same, or else it takes the last one's place.
LN_IN void ln_remember(Ln *m, const LnSoon *q, const LnKnown *l, int byte, uint32_t ok, const int list) {
    const uint32_t *const at = q->o[0];
#ifdef MX_ANY
#ifdef MX_SIMD
    __m256i e = _mm256_or_si256(_mm256_or_si256(_mm256_set1_epi32(byte), _mm256_slli_epi32(_mm256_and_si256(l->e, _mm256_set1_epi32(255)), 8)), _mm256_mask_mov_epi32(_mm256_set1_epi32(2 << 16), (__mmask8)l->any, _mm256_set1_epi32(3 << 16)));
    e = _mm256_mask_add_epi32(e, (__mmask8)ok, l->e, _mm256_maskz_set1_epi32(_mm256_cmplt_epi32_mask(l->e, _mm256_set1_epi32(30 << 16)), 2 << 16));
    if (list != LN_TEXT) e = _mm256_mask_sub_epi8(e, 0x33333333, e, _mm256_load_si256((const __m256i *)q->rel));
#else
    const __m256i two = _mm256_set1_epi32(2 << 16);
    __m256i e = _mm256_or_si256(_mm256_or_si256(_mm256_set1_epi32(byte), _mm256_slli_epi32(_mm256_and_si256(l->e, _mm256_set1_epi32(255)), 8)), _mm256_add_epi32(two, _mm256_and_si256(ln_lanes32(l->any), _mm256_set1_epi32(1 << 16))));
    e = _mm256_blendv_epi8(e, _mm256_add_epi32(l->e, _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(30 << 16), l->e), two)), ln_lanes32(ok));
    if (list != LN_TEXT) e = _mm256_sub_epi8(e, _mm256_load_si256((const __m256i *)q->rel));
#endif
    e = _mm256_or_si256(e, l->check);
    #define FOUR(j, v) do { const __m128i u_ = v; m->last[at[j]] = (uint32_t)_mm_cvtsi128_si32(u_); m->last[at[j + 1]] = (uint32_t)_mm_extract_epi32(u_, 1); m->last[at[j + 2]] = (uint32_t)_mm_extract_epi32(u_, 2); m->last[at[j + 3]] = (uint32_t)_mm_extract_epi32(u_, 3); } while (0)
    FOUR(0, _mm256_castsi256_si128(e)); FOUR(4, _mm256_extracti128_si256(e, 1));
    #undef FOUR
#else
    for (int k = 0; k < 8; k++) {
        uint32_t e = l->e[k];
        e = ok >> k & 1 ? e + (e < 30u << 16 ? 2u << 16 : 0) : (uint32_t)byte | (e & 255) << 8 | (l->any >> k & 1 ? 3u : 2u) << 16;
        if (list != LN_TEXT) e = (e & 0xff0000) | ((e & 0xff00) - (q->rel[k] & 0xff00)) & 0xff00 | (e - q->rel[k]) & 255;
        m->last[at[k]] = l->check[k] | e;
    }
#endif
}

// The encoder, some bytes ahead: the match before byte j, and what leads to its contexts, unless the match will settle it. begins: byte j is the
// first of a part, and the match knows the one before already.
// A long match goes on for thousands of bytes, and to ask for each of them took a quarter of the time. So the next LN_BLOCK bytes are one question where a match is long and mostly carries as much.
// A match ends at the same places each time, as at the number that every record has anew. How often it ended after bytes of each form is counted, and as the match foretells the bytes, the chances of
// all places of the block are known before it: together they say how likely the block holds, and if it doesn't, one by one, where it ended. A place that is likely to be the end is asked for alone.
#ifndef LN_HOLDS
#define LN_HOLDS 32          // so long the match has to be
#endif
#ifndef LN_FIRM
#define LN_FIRM 0.9          // and so likely that it carries the block, by the last ones of the kind
#endif
#ifndef LN_RISKY
#define LN_RISKY 2           // a place with a chance of 1 in 2^2 isn't in a block
#endif
#ifndef LN_CALMS
#define LN_CALMS 7
#endif
#ifndef LN_ALARM
#define LN_ALARM 3
#endif
#ifndef LN_CALM
#define LN_CALM 20           // a chance below 2^20 of 2^32 stays as it is in a block
#endif
#ifndef LN_SHORT
#define LN_SHORT 8           // a block has so many bytes at least
#endif
#ifndef LN_NOTED
#define LN_NOTED 8           // in a block, one place in so many is noted for later matches
#endif
#ifndef LN_LAST
#define LN_LAST 16           // so many bytes back what is worked out from the last bytes begins again after a block. A text's lines, words and numbers are followed all the way
#endif
#ifndef LN_WARM
#define LN_WARM 12
#endif
enum { LN_FM = (int)(0x9E3779B1u << 2) };                    // see mx_formed(): 16 of these multiplied are 0, so only the last 15 bytes count
LN_IN uint32_t ln_formed(uint32_t form, int b) { return (form + ((unsigned)(b - '0') < 10 ? 1u : (uint32_t)b + 2)) * (uint32_t)LN_FM; }
LN_IN uint32_t ln_spot(uint32_t form) { return (form ^ form >> 15) * 0x85EBCA6Bu >> (32 - LN_RISKS); }
LN_IN uint32_t ln_last4(const uint8_t *end) { uint32_t w; memcpy(&w, end - 4, 4); return __builtin_bswap32(w); }
// After byte i. The encoder does this in the order of the bytes too, ahead of what it codes
LN_IN void ln_follow(Ln *m, const uint8_t *buf, int64_t i, int byte, uint32_t c4, uint32_t form) {      // form: with this byte
    if (m->f.len >= MX_FAR) {
        uint32_t *const r = &m->risk[ln_spot(m->form)];
        if (buf[m->f.ptr] == byte) *r -= *r >> LN_CALMS; else *r += ~*r >> LN_ALARM;
    }
    m->form = form;
    mx_follow(&m->f, buf, i, byte, c4);
}
// The chances of the next `most` places, up to the first that is risky: how many that are, and their sum. next: the LN_BLOCK bytes that the match foretells; end: where those that are known end
LN_IN int ln_chances(Ln *m, const uint8_t *end, const uint8_t *next, int most, uint32_t *sum) {
#ifdef MX_SIMD
    const __m512i one = _mm512_set1_epi32(1), two = _mm512_set1_epi32(2), zero = _mm512_setzero_si512();
    #define SIGNS(p) ({ const __m512i x_ = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(p))); \
        _mm512_mask_mov_epi32(_mm512_add_epi32(x_, two), _mm512_cmplt_epu32_mask(_mm512_sub_epi32(x_, _mm512_set1_epi32('0')), _mm512_set1_epi32(10)), one); })
    __m512i a = SIGNS(end - 16), b = SIGNS(next), c = SIGNS(next + 16);
    #undef SIGNS
    // what 1, 2, 4, 8 and 16 bytes give together
    #define TWICE(s, by) do { const __m512i k_ = _mm512_set1_epi32((int)(by)); \
        c = _mm512_add_epi32(c, _mm512_mullo_epi32(_mm512_alignr_epi32(c, b, 16 - s), k_)); b = _mm512_add_epi32(b, _mm512_mullo_epi32(_mm512_alignr_epi32(b, a, 16 - s), k_)); \
        a = _mm512_add_epi32(a, _mm512_mullo_epi32(_mm512_alignr_epi32(a, zero, 16 - s), k_)); } while (0)
    const uint32_t m1 = (uint32_t)LN_FM, m2 = m1 * m1, m4 = m2 * m2, m8 = m4 * m4;
    TWICE(1, m1); TWICE(2, m2); TWICE(4, m4); TWICE(8, m8);
    #undef TWICE
    const __m512i by = _mm512_set1_epi32(LN_FM), mix = _mm512_set1_epi32((int)0x85EBCA6Bu), risky = _mm512_set1_epi32((int)(1u << (32 - LN_RISKY)));
    a = _mm512_mullo_epi32(a, by); b = _mm512_mullo_epi32(b, by); c = _mm512_mullo_epi32(c, by);
    _mm512_store_si512(m->forms, b); _mm512_store_si512(m->forms + 16, c);
    #define SPOTS(f) ({ const __m512i f_ = (f); _mm512_srli_epi32(_mm512_mullo_epi32(_mm512_xor_si512(f_, _mm512_srli_epi32(f_, 15)), mix), 32 - LN_RISKS); })
    const __m512i s0 = SPOTS(_mm512_alignr_epi32(b, a, 15)), s1 = SPOTS(_mm512_alignr_epi32(c, b, 15));
    #undef SPOTS
    const __m512i r0 = _mm512_i32gather_epi32(s0, m->risk, 4), r1 = _mm512_i32gather_epi32(s1, m->risk, 4);
    _mm512_store_si512(m->spot, s0); _mm512_store_si512(m->spot + 16, s1);
    _mm512_store_si512(m->chance, r0); _mm512_store_si512(m->chance + 16, r1);
    const uint64_t stop = (uint64_t)_mm512_cmpge_epu32_mask(r0, risky) | (uint64_t)_mm512_cmpge_epu32_mask(r1, risky) << 16 | 1ull << most;
    const int run = __builtin_ctzll(stop);
    const uint32_t in = (uint32_t)((1ull << run) - 1);
    *sum = (uint32_t)_mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_maskz_srli_epi32((__mmask16)in, r0, 5), _mm512_maskz_srli_epi32((__mmask16)(in >> 16), r1, 5)));
    return run;
#else
    uint32_t form = m->form, all = 0;
    int run = 0;
    (void)end;
    for (; run < most; run++) {
        const uint32_t s = ln_spot(form), r = m->risk[s];
        if (r >> (32 - LN_RISKY)) break;
        m->spot[run] = s; m->chance[run] = r; all += r >> 5;
        m->forms[run] = form = ln_formed(form, next[run]);
    }
    *sum = all;
    return run;
#endif
}
// The match carried k of these places: their chances fall. All are taken as they were before the block, so it doesn't matter if some are the same one
LN_IN void ln_calmer(Ln *m, int k) {
#ifdef MX_SIMD
    const uint32_t in = (uint32_t)((1ull << k) - 1);
    const __m512i least = _mm512_set1_epi32(1 << LN_CALM);
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++) {
        const __m512i r = _mm512_load_si512(m->chance + 16 * h);
        const __mmask16 of = _mm512_mask_cmpge_epu32_mask((__mmask16)(in >> 16 * h), r, least);
        if (of) _mm512_mask_i32scatter_epi32(m->risk, of, _mm512_load_si512(m->spot + 16 * h), _mm512_sub_epi32(r, _mm512_srli_epi32(r, LN_CALMS)), 4);
    }
#else
    for (int b = 0; b < k; b++) if (m->chance[b] >> LN_CALM) m->risk[m->spot[b]] = m->chance[b] - (m->chance[b] >> LN_CALMS);
#endif
}
// Is there a block from j on that is one question? Then m->span is its length, and this is how likely yes is, of 4096; or else 0
static __attribute__((noinline)) uint32_t ln_holds(Ln *m, const uint8_t *buf, int64_t j, int64_t n) {
    const int len = m->f.len;
    if (m->watch) {                                          // the last one was no question. Did it hold?
        uint16_t *const p = &m->hold[m->watch - 1];
        *p = (uint16_t)(len >= m->was + m->span || len == 65535 ? *p + ((65535 - *p) >> 5) : *p - (*p >> 5));
        m->watch = 0;
    }
    if (len < LN_HOLDS) { m->look = j + (LN_HOLDS - len < 8 ? LN_HOLDS - len : 8); return 0; }        // so that this is seldom asked
    const MxMatch *const f = &m->f;
    const int64_t from = f->ptr, over = (j | 255) + 1;       // the encoder may pause at multiples of 256
    int most = LN_BLOCK;
    if (over - j < most) most = (int)(over - j);
    if (n - j < most) most = (int)(n - j);
    if (f->named) {                                          // `from` may lie in another part then. The next that is named begins with a block
        if (f->due - j < most) most = (int)(f->due - j);
        if (f->stop != INT64_MAX && f->stop - from < most) most = (int)(f->stop - from);
    }
    const uint8_t *next = buf + from;
    uint8_t again[LN_BLOCK] = {0};
    if (most < LN_BLOCK || (from < j && from + LN_BLOCK > j)) { for (int b = 0; b < most; b++) again[b] = from > j || from + b < j ? buf[from + b] : again[b - (j - from)]; next = again; }
    uint32_t sum;
    const int run = ln_chances(m, buf + j, next, most, &sum);
    if (run < LN_SHORT) { m->look = j + run + 1; return 0; }
    const int lg = ilog2u(sum | 1) - 13, by = lg < 0 ? 0 : lg >= LN_LEVELS ? LN_LEVELS - 1 : lg;
    int kind = by * 24 + (len < 48 ? 0 : len < 96 ? 1 : len < 512 ? 2 : 3);
    if (f->len2 > 0 && (f->named && f->stop2 != INT64_MAX ? f->ptr2 + run <= f->stop2 : f->ptr2 + run <= j)) kind += memcmp(buf + f->ptr2, next, (size_t)run) ? 8 : 4;     // does the match before it say the same?
    if (from >= 0 && from + LN_BLOCK <= n) {                 // did a match end in the fours that the block comes from, when they were coded?
        uint32_t w; memcpy(&w, f->broke + (from >> 5), 4);
        if (w >> (from >> 2 & 7) & ((1u << (((from & 3) + run + 3) >> 2)) - 1)) kind += 12;
    }
    m->span = run; m->look = j + run;
    const uint32_t p = m->hold[kind];
    if (p < (uint32_t)(LN_FIRM * 65536)) { m->watch = kind + 1; m->was = len; return 0; }
    m->was = kind;
    return p >> 4 > 4095 ? 4095 : p >> 4;
}
// Where it ended, if it did: in the first half or the other, and so on, by the chances. c is NULL: note them for the encoder, which knows k before it codes this
LN_IN int ln_ended(Coder *c, const Ln *m, int k, uint16_t *odds) {
    uint32_t sums[LN_BLOCK + 1];                             // of the chances before each place
    sums[0] = 0;
    for (int b = 0; b < m->span; b++) sums[b + 1] = sums[b] + (m->chance[b] >> 5) + 1;
    int lo = 0, hi = m->span;                                // it is one of lo .. hi - 1
    for (int at = 0; hi - lo > 1; at++) {
        const int mid = (lo + hi) >> 1, p = (int)((uint64_t)(sums[mid] - sums[lo]) * 4096 / (sums[hi] - sums[lo])), odd = p < 32 ? 32 : p > 4064 ? 4064 : p;
        if (!c) odds[at] = (uint16_t)odd;
        if (c ? code(c, 0, odd) : k < mid) hi = mid; else lo = mid;
    }
    return lo;
}
LN_IN void ln_say_ended(Coder *c, int span, int k, const uint16_t *odds) {
    int lo = 0, hi = span;
    for (int at = 0; hi - lo > 1; at++) { const int mid = (lo + hi) >> 1; if (code(c, k < mid, odds[at])) hi = mid; else lo = mid; }
}
// The match carried k bytes from i on: what they teach
static __attribute__((noinline)) void ln_carried(Ln *m, const uint8_t *buf, int64_t i, int k, const int list, const int more) {
    MxMatch *const f = &m->f;
    LnPast *const y = &m->y;
    const int64_t e = i + k;
    uint16_t *const p = &m->hold[m->was];
    *p = (uint16_t)(k == m->span ? *p + ((65535 - *p) >> 5) : *p - (*p >> 5));
    if (k < m->span) { m->wrong = e; m->look = e + 1; f->broke[e >> 5] |= (uint8_t)(1 << (e >> 2 & 7)); }
    if (!k) return;
    ln_calmer(m, k);
    m->form = m->forms[k - 1];
    f->ptr += k; f->len = f->len + k < 65535 ? f->len + k : 65535;
    if (f->len2 > 0 && f->named && (f->stop2 != INT64_MAX ? f->ptr2 + k >= f->stop2 : f->ptr2 + k > e)) f->len2 = 0;
    if (f->len2 > 0) {
        if (!memcmp(buf + f->ptr2, buf + i, (size_t)k)) { f->ptr2 += k; f->len2 = f->len2 + k < 65535 ? f->len2 + k : 65535; if (f->len2 >= MX_KEEP) f->miss = 0; }
        else for (int b = 0; b < k && f->len2 > 0; b++) {
            if (buf[f->ptr2++] == buf[i + b]) { f->len2 += f->len2 < 65535; if (f->len2 >= MX_KEEP) f->miss = 0; } else f->len2 = ++f->miss > MX_MISS ? 0 : 1;
        }
    }
    for (int64_t b = i + LN_NOTED; b <= e; b += LN_NOTED) {
        const uint32_t c4 = ln_last4(buf + b), h = mx_mix(c4 * 0x9E3779B1u), at = (h & 0xffff) * 12 >> 16;
        MxPlaces *const to = &f->at[mx_mix((c4 >> 8) * 0x9E3779B1u) >> (32 - f->ab + 4)];
        to->at[at] = (int32_t)b; to->is[at] = (uint8_t)(h >> 24);
    }
    int64_t b = i;
    if (list != LN_TEXT) {
        if (list >= LN_PIXELS) b = e; else if (k > LN_LAST) b = e - LN_LAST;
        if (b > i) {
            y->c4 = ln_last4(buf + b); y->c8 = ln_last4(buf + b - 4); y->let = 0;
            if (list == LN_TABLES) { y->step = y->steps[b >> LN_STEP]; y->into = (uint32_t)(b % y->step); }
        }
    }
    for (; b < e; b++) ln_seen(y, b, buf[b], list, more);
    if (f->named) {                                          // as in mx_follow_by()
        if (f->ptr >= f->stop) f->len = 0;
        if (f->stop2 != INT64_MAX && f->len2 >= MX_KEEP && f->len < f->len2) mx_swap(f);
        if (e == f->due) mx_named(f);
    }
    memset(f->late, 0, sizeof f->late);
    f->line = &f->at[mx_mix((y->c4 & 0xffffff) * 0x9E3779B1u) >> (32 - f->ab + 4)];
    __builtin_prefetch(f->line, 1);
}
static __attribute__((noinline)) void ln_told_all(Ln *m, const uint8_t *buf, int64_t e, int k, uint32_t form, const int list) {      // and what is learned only when they are coded, up to byte e
    m->c4 = ln_last4(buf + e); m->f.form = form;
    if (k > LN_WARM) { k = LN_WARM; m->as = 0; }
    for (int64_t b = e - k; b < e; b++) m->as = MX_NEXT[LN_AUTO[list]][m->as][buf[b]];
}
#include "opinion.h"
// Returns the byte to make ready next: a block that is one question is settled here
LN_IN int64_t ln_ready(Ln *m, const uint8_t *buf, int64_t j, int64_t n, LnSoon *q, const int list, const int more, const int beside) {
    q->hold = 0;
    if (__builtin_expect(j >= m->look, 0) && (q->hp = ln_holds(m, buf, j, n))) {
        int k = 0;
        while (k < m->span && buf[m->f.ptr + k] == buf[j + k]) k++;
        q->hold = k + 1; q->span = m->span; q->ptr = m->f.ptr; q->len = m->f.len;
        if (k < m->span) ln_ended(NULL, m, k, q->odds);
        ln_carried(m, buf, j, k, list, more);
        q->form = m->form;
        if (k) return j + k;
    }
    q->wrong = m->wrong == j;
    q->ptr = m->f.ptr; q->len = m->f.len; q->old = mx_old(&m->f, buf);
    ln_features(&m->y, buf, j, q, list, more);
    q->set = q->len < LN_LONG || buf[q->ptr] != buf[j];
    if (q->set) { ln_where(m, q, list, more); ln_second(m, q, buf[j] >> 4); }
    if (beside) {
        Opinion *const s = m->opinion; LnSoon *const r = &s->soon[j % LN_AHEAD];
        op_features(s, &m->y, buf, j, r, list == LN_TEXT);
        if (q->set) { ln_where(s->m, r, list == LN_TEXT ? LN_TEXTS : LN_OTHERS, 0); ln_second(s->m, r, buf[j] >> 4); }
        op_seen(s, &m->y, j, buf[j], list == LN_TEXT);
    }
    ln_seen(&m->y, j, buf[j], list, more);
    ln_follow(m, buf, j, buf[j], m->y.c4, ln_formed(m->form, buf[j]));
    return j + 1;
}
// After byte i: what the next one needs. When decoding, this comes before all that is learned from byte i, which takes about as long as
// the fetching.
LN_IN void ln_next(Ln *m, uint8_t *buf, int64_t i, int64_t n, int byte, LnSoon *s, const int dec, const int list, const int more, const int beside) {
    m->c4 = m->c4 << 8 | (uint32_t)byte; m->as = MX_NEXT[LN_AUTO[list]][m->as][byte];
    if (!dec) return;
    buf[i] = (uint8_t)byte;
    if (beside) op_seen(m->opinion, &m->y, i, byte, list == LN_TEXT);
    ln_seen(&m->y, i, byte, list, more);
    ln_follow(m, buf, i, byte, m->c4, m->f.form);
    s->set = i + 1 < n && m->f.len < LN_LONG + 4;
    if (s->set) { ln_features(&m->y, buf, i + 1, s, list, more); ln_where(m, s, list, more); }
    if (beside && s->set) { Opinion *const o = m->opinion; LnSoon *const r = &o->soon[(i + 1) & 1]; op_features(o, &m->y, buf, i + 1, r, list == LN_TEXT); ln_where(o->m, r, list == LN_TEXT ? LN_TEXTS : LN_OTHERS, 0); }
}
#define KP_FOR(list) ((list) == LN_TEXT || (list) == LN_PIXELS)               // the lists where kept distances have a say: elsewhere they gained nothing
// Codes the n bytes of buf, or decodes them into it.
#ifdef LN_TRAIN
// For born.py: adds up what has moved from where it started, by which start it had. For each row, the sums and how many.
static void ln_dump(const Ln *m, int list) {
    enum { ROWS = 56 + 16 + 36 + 36 + 1 + 256 + 69 + 64 };
    static double sum[ROWS][17];
    Ln *const z = ln_new(1 << 20, 1 << 20, list);
    #define ADD(r, k, x, y) do { double *const to_ = sum[r]; int moved_ = 0; for (int j = 0; j < (k); j++) moved_ |= (x) != (y); if (moved_) { to_[16]++; for (int j = 0; j < (k); j++) to_[j] += (double)(x); } } while (0)
    #pragma omp critical
    {
        memset(sum, 0, sizeof sum);
        for (int q = 0; q < 4; q++) for (int x = 0; x < 17; x++) for (int k = 1; k < 16; k++) ADD(q * 8 + (x ? 4 : 0) + ln_depth(k), 16, m->w[q][x][j >> 1][k][j & 1], z->w[q][x][j >> 1][k][j & 1]);
        for (int q = 0; q < 3; q++) for (int x = 0; x < 512; x++) for (int k = 0; k < 4; k++) ADD(32 + q * 8 + (x & 1) * 4 + k, 16, m->u[q][x][j >> 1][k][j & 1], z->u[q][x][j >> 1][k][j & 1]);
        for (int x = 0; x < 17; x++) for (int k = 1; k < 16; k++) ADD(56 + (x ? 4 : 0) + ln_depth(k), 4, m->v[x][j][k], z->v[x][j][k]);
        for (int x = 0; x < 2; x++) for (int k = 0; k < 4; k++) ADD(56 + 8 + x * 4 + k, 4, m->vn[x][j][k], z->vn[x][j][k]);
        for (int i = 0; i < 36 * 16; i++) { ADD(72 + (i >> 4), 16, m->aw[i][j], z->aw[i][j]); ADD(108 + (i >> 4), 3, m->ab[i][j], z->ab[i][j]); }
        for (int i = 0; i < 256; i++) { ADD(144, 16, m->a1[i][j], z->a1[i][j]); ADD(145 + i, 3, (&m->run[i >> 5][i & 31].whole)[j], (&z->run[i >> 5][i & 31].whole)[j]); }
        for (int i = 0; i < 64; i++) ADD(470 + i, 3, (&m->run[LN_TOLD][64 + i].whole)[j], (&z->run[LN_TOLD][64 + i].whole)[j]);
        for (int i = 0; i < 65536; i++) { ADD(401 + 68, 1, m->hint[i], z->hint[i]); }
        char name[4096]; snprintf(name, sizeof name, "%s%d", getenv("LN_DUMP"), list);
        FILE *f = fopen(name, "ab"); fwrite(sum, sizeof sum, 1, f); fclose(f);
    }
    #undef ADD
    ln_free(z);
}
#endif
// What is switched on for a text, which is settled before its first byte
static void ln_switches(Coder *c, const uint8_t *buf, int64_t n, Ln *m) {
    const int dec = c->dec;
    ArTold *const told = m->y.nums.told;
    Near *const near = &m->y.near;
    int right = 0, cols = 0, stop = 0, mates = 0, ends = 0;
    if (!dec) {
        int worth = 0; float saved = 0;
        for (int s = 0; s < 2; s++) {                        // rows end with a line, or with a record
            ArTold other[AR_COLS]; NeMate mate[NE_MATES]; int w;
            ArTable t = ar_table(buf, n, s ? '}' : '\n');
            if (!t.cols) continue;
            const int k = ar_find(&t, other, &w); const float f = ne_mates(&t, mate);
            if (k && w > worth) { cols = k; worth = w; right = t.right; stop = s; memcpy(told, other, sizeof other); }
            if (f > saved) { mates = t.cols; saved = f; ends = s; memcpy(near->mate, mate, sizeof mate); }
            free(t.num);
        }
        near->mates = mates; near->stop = ends ? '}' : '\n';
    }
    const int often = !dec && ar_share(buf, n) >= LN_COUNT;
    if (!often) { int sums = 0; for (int k = 0; k < cols; k++) sums += told[k].how > AR_COPY; if (!sums) cols = 0; }     // other contexts know copies as well
    m->y.count = code(c, often || cols, 2048);
    if (m->y.count && code(c, cols > 0, 1024)) {
        #define NUMBER(x, bits) { int z_ = 0; for (int k_ = (bits) - 1; k_ >= 0; k_--) z_ = z_ << 1 | code(c, (x) >> k_ & 1, 2048); x = z_; }
        cols--; NUMBER(cols, 7); cols++;
        m->y.nums.right = code(c, right, 2048);
        m->y.nums.stop = code(c, stop, 1024) ? '}' : '\n';
        for (int k = 0; k < cols; k++) {
            int how = told[k].how, a = told[k].a, b = told[k].b;
            if (!code(c, how > 0, 1024)) { told[k].how = 0; continue; }
            NUMBER(how, 2); NUMBER(a, 8); if (how != AR_COPY) NUMBER(b, 8);
            told[k] = (ArTold){(uint8_t)how, (uint8_t)a, how == AR_COPY ? 0 : (uint8_t)b};
        }
        #undef NUMBER
        m->y.nums.cols = cols;
        memset(m->y.nums.decs, 255, sizeof m->y.nums.decs);
    }
    int end = 0, way = dec ? 0 : rl_choose(buf, n, &end);
    if (code(c, way > 0, 1024)) {
        end = code(c, end == '\n', 3072) ? '\n' : '}';
        way--;
        int w = 0;
        for (int k = 2; k >= 0; k--) w = w << 1 | code(c, way >> k & 1, 2048);
        rl_new(&m->y.rel, n, end, rl_way(w));            // starts with the first part, and goes on in the others
    }
    // What came after the same values and what is near to the last ones are after the same digits. Together they gain a little more, but alone the first one takes less work than the other
    if (code(c, !dec && !g_trial && n >= AF_LEAST && af_worth(buf, n) >= AF_PAYS, 1024)) af_new(&m->y.after, AF_BITS);
    m->y.near_on = !m->y.after.on && code(c, !dec && ne_worth(buf, n, near) >= NE_PAYS, 1024);
    if (m->y.near_on) {
        near->stop = code(c, ends, 1024) ? '}' : '\n';
        near->mates = 0;
        if (code(c, mates > 0, 2048)) {
            #define NUMBER(x, bits) { int z_ = 0; for (int k_ = (bits) - 1; k_ >= 0; k_--) z_ = z_ << 1 | code(c, (x) >> k_ & 1, 2048); x = z_; }
            mates--; NUMBER(mates, 7); mates++;
            for (int k = 0; k < mates; k++) {
                int how = near->mate[k].how, by = near->mate[k].by;
                if (!code(c, how > 0, 2048)) { near->mate[k].how = 0; continue; }
                how--; NUMBER(how, 2); how++; NUMBER(by, 7);
                near->mate[k] = (NeMate){(uint8_t)how, (uint8_t)by};
            }
            #undef NUMBER
            near->mates = mates;
        }
    } else near->stop = near->mates = 0;
    if (!near->mates) memset(near->mate, 0, sizeof near->mate);          // what isn't used is empty on both sides
    if (!m->y.nums.cols) memset(told, 0, sizeof m->y.nums.told);
    if (code(c, !dec && bk_worth(buf, n) >= BK_PAYS, 1024)) bk_new(&m->y.back, n);
}
// The steps from `from` to n, for the list of tables
static __attribute__((noinline)) void ln_say_steps(Coder *c, const uint8_t *buf, int64_t from, int64_t n, uint16_t **steps) {
    if (!from) *steps = got(calloc((size_t)(n >> LN_STEP) + 2, sizeof(uint16_t)));
    uint16_t *const to = *steps;
    if (!c->dec) ln_steps(buf, from, n, to);
    for (int64_t b = from >> LN_STEP, was = b ? to[b - 1] : 4; b << LN_STEP < n; was = to[b++]) {
        if (!code(c, to[b] != was, 1024)) { to[b] = (uint16_t)was; continue; }
        int L = 0;
        for (int k = 8; k >= 0; k--) L = L << 1 | code(c, to[b] >> k & 1, 2048);
        to[b] = (uint16_t)(L < 2 ? 2 : L);
    }
    to[(n >> LN_STEP) + 1] = 4; if (!(n & ((1 << LN_STEP) - 1))) to[n >> LN_STEP] = 4;   // for a byte after the last
}
// Bytes `from` to n of buf, after those before; m: the predictor that has learned those, or a new one.
// After a pause, calls with the same `from` and n go on where it stopped, as if it hadn't.
LN_IN void ln_run(Coder *coder, uint8_t *buf, int64_t from, int64_t n, Ln *const m, const int dec, const int list, const int more, const int beside) {
    Opinion *const s2 = beside ? m->opinion : NULL;           // beside: is there a second opinion?
    Coder local = *coder, *const c = &local;
    local.dec = dec;
    m->y.buf = buf;
    const int64_t again = m->paused;
    if (!from && !again) { m->y.beat = 4; m->f.broke = got(calloc((size_t)(n >> 5) + 8, 1)); }
    if (list == LN_TABLES && !again) { ln_say_steps(c, buf, from, n, &m->y.steps); m->y.step = m->y.steps[from >> LN_STEP]; m->y.into = (uint32_t)(from % m->y.step); }
    LnSoon soon[LN_AHEAD];
    if (again) { memcpy(soon, m->held, sizeof soon); m->paused = 0; }
    else { m->ahead = from; m->wrong = -1; m->watch = 0; m->look = beside ? INT64_MAX : from; soon[from & 1].set = 0; }
    int64_t ahead = m->ahead;
    int64_t i = again ? again : from;
    const int counts = m->y.count;
    for (; i < n; i++) {
        if (!(i & 255)) {
            if (dec ? coder_over(c) : c->o > m->most) break;
            if (i >= m->pause && i > from) { memcpy(m->held, soon, sizeof soon); m->paused = i; break; }
            const volatile float part = MX_COOL / (float)(MX_COOL + i), more = LN_LR1 * part;   // rounded step by step (volatile): fused, they would differ from one build to another
            m->lr = (list == LN_TEXT ? LN_LR : LN_LRB) + more;
            if (beside) s2->m->lr = m->lr;
            if (KP_FOR(list) && !(i & (KP_SPAN - 1)) && m->kept.on) kp_wake(&m->kept, i);
        }
        LnSoon *const q = &soon[i % (dec ? 2 : LN_AHEAD)], *const after = &soon[(i + 1) & 1];
        if (!dec) while (ahead < n && ahead < i + LN_AHEAD) ahead = ln_ready(m, buf, ahead, n, &soon[ahead % LN_AHEAD], list, more, beside);
        if (__builtin_expect(dec ? i >= m->look : q->hold, 0) && (!dec || (q->hp = ln_holds(m, buf, i, n)))) {
            const int span = dec ? m->span : q->span;
            int k = dec ? 0 : q->hold - 1;
            if (code(c, k == span, (int)q->hp)) k = span;
            else if (dec) k = ln_ended(c, m, 0, NULL);
            else ln_say_ended(c, span, k, q->odds);
            if (dec) {
                const uint8_t *const as = buf + m->f.ptr;
                if (k == LN_BLOCK && (as > buf + i || as + LN_BLOCK <= buf + i)) memcpy(buf + i, as, LN_BLOCK); else for (int b = 0; b < k; b++) buf[i + b] = as[b];
                ln_carried(m, buf, i, k, list, more);
            }
            if (k) ln_told_all(m, buf, i + k, k, dec ? m->form : q->form, list);
            if (k) { if (dec) soon[(i + k) & 1].set = 0; i += k - 1; continue; }
        }
        const int64_t ptr = dec ? m->f.ptr : q->ptr;
        const int own = dec ? m->f.len : q->len, old = dec ? mx_old(&m->f, buf) : q->old, first = own > 0 ? buf[ptr] | 256 : 0;
        const uint32_t told = !(more & 1) ? 0 : dec && !q->set ? ln_back(&m->y.back, buf) : q->back;      // by distances
        int len = own, pb = first, byte = dec ? 0 : buf[i], far = own >= LN_LONG;
        const int wrong = far && (dec ? m->wrong == i : q->wrong);
        uint16_t *const r0 = &m->sure[0][mx_len64(own > 0 ? own : 0)], *const r1 = &m->sure[1][told >> 9];
        // Voices that contradict the match. Which of the two was right more often behind bytes of this form?
        uint16_t *lead[LNQ_ALL]; int said[LNQ_ALL], quarrels = 0;
        const uint32_t form = mx_form(&m->f, 0, LN_QBITS);
        #define LEAD(v, b) ({ uint16_t *const l_ = &m->quarrel[v][form]; if (own) { lead[quarrels] = l_; said[quarrels++] = (int)((b) & 255); } own ? 2 * ((int)*l_ - 32768) : 0; })
        #define SETTLED() do { for (int k_ = 0; k_ < quarrels; k_++) { if (said[k_] == byte) *lead[k_] = (uint16_t)(*lead[k_] + ((65535 - *lead[k_]) >> LN_QRATE)); else if ((first & 255) == byte) *lead[k_] = (uint16_t)(*lead[k_] - (*lead[k_] >> LN_QRATE)); } } while (0)
        if (told && (!own || ((told & 255) != (first & 255) && (int)*r1 + LEAD(LNQ_BACK, told) > (int)*r0))) { far = 0; pb = (int)(told & 511); len = ln_as_long(*r1); }
        // A long match isn't weighed against anything. Where a sum says something else and was right more often of late, that one is asked instead
        const uint32_t sum = !counts ? 0 : dec && !q->set ? ln_sum(&m->y.nums) : q->told;
        uint16_t *const r2 = &m->sure[2][sum >> 17 & 63];
        if (sum && far && (sum & 255) != (first & 255) && (int)*r2 + LEAD(LNQ_SUM, sum) > (int)*r0) { far = 0; pb = (int)(sum & 255) | 256; len = ln_as_long(*r2); }
        // And so with a distance that is right where others fail
        const int kept = KP_FOR(list) && own >= LN_LONG && m->kept.awake ? kp_next(&m->kept, buf, i) : -1, other = pb & 255, judged = kept >= 0 && kept != other;
        uint16_t *const pair = judged ? kp_pair(&m->kept, kept, other) : NULL;
        const int used = judged && (int)*pair + (other == (first & 255) ? LEAD(LNQ_KEPT, kept) : 0) > 32768;
        if (used) { far = 0; pb = kept | 256; len = ln_as_long(*pair); }
        // What came after the same values may be the better guess, too
        const uint32_t tell = !(more & 4) ? 0 : dec && !q->set ? ln_tell(m->y.after.say) : ln_tell(q->after);
        const int say = (int)(tell & 255), before = pb;
        uint16_t *const alone = &m->alone[tell >> 17 & AF_MOST], *const against = &m->against[tell >> 17 & AF_MOST][far ? 7 : ln_near(len)];
        if (tell) {
            const uint32_t r = pb && say != (pb & 255) ? (int)*against + ((pb & 255) == (first & 255) ? LEAD(LNQ_TELL, tell) : 0) > 32768 ? *against > 32768 ? *against : 32768 : 0 : *alone;
            if (!pb ? r > 20000 : say != (pb & 255) ? r > 0 : !far && ln_as_long(r) > len) { far = 0; pb = say | 256; len = ln_as_long(r); }
        }
        const int hint = pb & 255;
        MxGuess guess;
        const int sure = far && wrong ? 0 : far ? mx_asked(&m->f, c, m->c4, dec ? 0 : byte == hint, hint, len, &guess, LN_TRUST) : -1;
        #define TOLD() do { if (tell) { *alone = (uint16_t)(say == byte ? *alone + ((65535 - *alone) >> 5) : *alone - (*alone >> 5)); \
            if (before && say != (before & 255)) { if (say == byte) *against = (uint16_t)(*against + ((65535 - *against) >> 4)); else if ((before & 255) == byte) *against = (uint16_t)(*against - (*against >> 4)); } } } while (0)
        if (sure == 1) { byte = hint; SETTLED(); TOLD(); if (judged) kp_learn(&m->kept, pair, kept, other, byte, used); mx_learned(&m->f, &guess, 1); mx_formed(&m->f, byte); ln_next(m, buf, i, n, byte, after, dec, list, more, beside); if (beside) op_pass(s2, byte); continue; }
        LnSoon *const q2 = beside ? &s2->soon[i % (dec ? 2 : LN_AHEAD)] : NULL;
        if (__builtin_expect(!q->set, 0)) {
            if (dec) ln_features(&m->y, buf, i, q, list, more); ln_where(m, q, list, more); if (!dec) ln_second(m, q, (uint32_t)byte >> 4);
            if (beside) { if (dec) op_features(s2, &m->y, buf, i, q2, list == LN_TEXT); ln_where(s2->m, q2, list == LN_TEXT ? LN_TEXTS : LN_OTHERS, 0); if (!dec) ln_second(s2->m, q2, (uint32_t)byte >> 4); }
        }
        LnKnown l;
        ln_known(m, q, &l, list, more);
        if (sure == 0) { pb = 0; l.on1 &= ~ln_who(&l, hint); }
        // ---- is it this byte?
        const int cand = len >= 16 && pb ? hint : l.on1 ? ln_likeliest(&l) : -1;
        int hit = -1, p = 0;
        uint32_t yes = 0;
        int16_t *a0 = NULL, *a1 = NULL;
        float *b0 = NULL, s0 = 0, s1 = 0, st = 0;
        int easy = 0;                                        // was the list that codes so sure that nobody else was asked?
        uint16_t *h0 = NULL, *h1 = NULL;
        if (cand >= 0) {
            yes = ln_who(&l, cand) & l.on1;
            const int match = pb && hint == cand, set = (__builtin_popcount(yes) * 4 + (match ? 1 + (len >= 12) + (len >= 32) : 0)) * 16 + (int)(m->hist & 15);
            a0 = m->aw[set]; a1 = m->a1[m->c4 & 255]; b0 = m->ab[set];
            h0 = &m->hint[(list >= LN_PIXELS ? (int)q->by1 : m->as) << 8 | (uint32_t)cand]; h1 = &m->formed[mx_form(&m->f, (uint32_t)match * 0x9E37u, LN_HBITS)];
            s0 = (float)STRETCH[*h0 >> 4] * (1 / 177.445678f); s1 = (float)STRETCH[*h1 >> 4] * (1 / 177.445678f);
            st = (float)ln_ask(&l, yes, a0, a1) * 0x1p-24f + b0[0] + m->a1b[cand] + (b0[1] * s0 + b0[2] * s1);
            p = mx_squash(st, 177.445678f);
            p = p < 1 ? 1 : p > 4095 ? 4095 : p;
            if (p >= (int)((beside ? OP_SURE : LN_ASK) * 4096)) { hit = code(c, byte == cand, p); easy = beside; }
        }
        int both = 0;                                        // what they say together, of 65536
        if (beside && !(easy && hit == 1)) {
            op_look(s2, q2, &m->f, first, own, old, easy ? -1 : cand);
            if (sure == 0) op_not(s2, hint);
            if (easy) op_not(s2, cand);
            else if (cand >= 0) {
                both = op_squash(s2->v[0] * st + s2->v[1] * s2->st);
                if (both >= (int)(LN_ASK * 65536)) { hit = op_code(c, byte == cand, both); if (!hit) op_not(s2, cand); }
            }
        }
        if (hit == 1) byte = cand;
        else {
            if (hit == 0) { if (hint == cand) pb = 0; l.on1 &= ~yes; }
            LnBits bits = {byte, pb ? 1 + (len >= 7) : 0, hit == 0 ? cand | 256 : 0, q->by1, q->by2};
#ifdef MX_ANY
            l.y1 = ln_odds(l.one); l.y2 = ln_odds(l.two);
#else
            for (int k = 0; k < 8; k++) { l.y1[k] = ln_odds(l.one[k]); l.y2[k] = ln_odds(l.two[k]); }
#endif
            ln_rows(m, q->x + LN_L, q->o[0] + LN_L, 0, pb, len, old);
            int c0;
            if (beside) {
                LnMid mid;
                const int out = bits.out;
                op_first(s2, q2, out);
                ln_nibble(m, c, &l, &bits, 0, 1, out, 1, &mid);
                c0 = op_bits(s2, c, mid.fine, byte >> 4, 0, 0);
                bits.byte = (c0 & 15) << 4;
                ln_nibble(m, c, &l, &bits, 0, 1, out, 2, &mid);
                op_next(s2, q2, c0, dec);
                if (dec) ln_second(m, q, (uint32_t)c0 & 15);
                ln_rows(m, q->h2, q->o[1], 1 + (c0 & 15), pb, len, old);
                ln_nibble(m, c, &l, &bits, 1, c0, out, 1, &mid);
                const int first4 = c0;
                c0 = c0 << 4 | (op_bits(s2, c, mid.fine, byte & 15, out && out >> 4 == c0 ? (16 | (out & 15)) >> 1 : 0, out & 15) & 15);
                bits.byte = c0 & 255;
                ln_nibble(m, c, &l, &bits, 1, first4, out, 2, &mid);
            } else {
                c0 = bits.out ? ln_nibble(m, c, &l, &bits, 0, 1, bits.out, 0, NULL) : ln_nibble(m, c, &l, &bits, 0, 1, 0, 0, NULL);
                if (dec) ln_second(m, q, (uint32_t)c0 & 15);
                ln_rows(m, q->h2, q->o[1], 1 + (c0 & 15), pb, len, old);
                c0 = bits.out ? ln_nibble(m, c, &l, &bits, 1, c0, bits.out, 0, NULL) : ln_nibble(m, c, &l, &bits, 1, c0, 0, 0, NULL);
            }
            byte = c0 & 255;
        }
        SETTLED(); TOLD();
        #undef TOLD
        #undef SETTLED
        #undef LEAD
        if (far && !wrong) mx_learned(&m->f, &guess, byte == hint);
        mx_formed(&m->f, byte);
        if (told | sum) {
            #define LEARN(r, b) *r = (uint16_t)(((b) & 255) == (uint32_t)byte ? *r + ((65535 - *r) >> 5) : *r - (*r >> 5))
            if (first) LEARN(r0, (uint32_t)first);
            if (told) LEARN(r1, told);
            if (sum) LEARN(r2, sum);
            #undef LEARN
        }
        if (judged) kp_learn(&m->kept, pair, kept, other, byte, used);
        if (KP_FOR(list) && m->kept.awake && (hit == 0 || sure == 0)) kp_dear(&m->kept, buf, i, byte);
        ln_next(m, buf, i, n, byte, after, dec, list, more, beside);
        const uint32_t ok = ln_who(&l, byte);
        if (cand >= 0) {
            const int right = byte == cand;
            const float er = ((float)right - (float)p / 4096) * LN_ALR;
            ln_answered(&l, er, a0, a1);
            b0[0] += er; m->a1b[cand] += er; b0[1] += er * s0; b0[2] += er * s1;
            *h0 = (uint16_t)(right ? *h0 + ((65535 - *h0) >> 5) : *h0 - (*h0 >> 5)); *h1 = (uint16_t)(right ? *h1 + ((65535 - *h1) >> LN_HRATE) : *h1 - (*h1 >> LN_HRATE));
            m->hist = m->hist << 1 | (uint32_t)right;
        }
        if (beside) {
            if (easy && hit == 1) op_pass(s2, byte); else op_learn(s2, q2, byte, hit);
            if (cand >= 0 && !easy) { const float e = ((float)(byte == cand) - (float)both / 65536) * OP_LR; s2->v[0] += e * st; s2->v[1] += e * s2->st; }
        }
        if (hit != 1) ln_runs(&l, byte, ok, 1);
        else if (!(++m->turn & 3)) ln_runs(&l, byte, ok, 0);
        ln_remember(m, q, &l, byte, ok, list);
    }
    m->ahead = ahead;
#ifdef LN_TRAIN
    if (getenv("LN_DUMP") && (dec ? n >= 4096 : n >= 1 << 15 && !getenv("LN_AGAIN"))) ln_dump(m, list);      // LN_AGAIN: only what is restored
#endif
    *coder = local;
}
// Each way a function of its own: all in one, the compiler gave up on some of its work, and it took 20% longer.
#ifdef APART         // in the other part
#define LN_WITH(name, list, more) \
    __attribute__((visibility("hidden"))) void ln_pack_##name(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m); \
    __attribute__((visibility("hidden"))) void ln_unpack_##name(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m);
#else
#ifdef LAST_BYTES
#define LN_OUT __attribute__((noinline, visibility("hidden")))
#else
#define LN_OUT static __attribute__((noinline))
#endif
#define LN_WITH(name, list, more) \
    LN_OUT void ln_pack_##name(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m) { ln_run(c, buf, from, n, m, 0, list, more, 0); } \
    LN_OUT void ln_unpack_##name(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m) { ln_run(c, buf, from, n, m, 1, list, more, 0); }
#endif
LN_WITH(text, LN_TEXT, 0) LN_WITH(even, LN_EVEN, 0) LN_WITH(tables, LN_TABLES, 0) LN_WITH(code, LN_CODE, 0) LN_WITH(rows, LN_ROWS, 0) LN_WITH(pixels, LN_PIXELS, 0) LN_WITH(colors, LN_COLORS, 0) LN_WITH(words, LN_TEXT, 1) LN_WITH(numbers, LN_TEXT, 2) LN_WITH(both, LN_TEXT, 3) LN_WITH(after, LN_TEXT, 4) LN_WITH(after1, LN_TEXT, 5)
#undef LN_WITH
// With companions, which is for short data, one function does for all lists: what they are is asked at each step
#ifdef APART
__attribute__((visibility("hidden"))) void ln_beside(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m, int list, int more);
#else
LN_OUT void ln_beside(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m, int list, int more) {
    #define BESIDE(l, w) if (list == (l) && more == (w)) { if (c->dec) ln_run(c, buf, from, n, m, 1, l, w, 1); else ln_run(c, buf, from, n, m, 0, l, w, 1); return; }
    BESIDE(LN_EVEN, 0) BESIDE(LN_TABLES, 0) BESIDE(LN_CODE, 0) BESIDE(LN_ROWS, 0)
    #undef BESIDE
    if (c->dec) ln_run(c, buf, from, n, m, 1, LN_TEXT, more, 1); else ln_run(c, buf, from, n, m, 0, LN_TEXT, more, 1);
}
#endif
#ifndef LAST_BYTES
static void ln_code(Coder *c, uint8_t *buf, int64_t from, int64_t n, Ln *m, int list) {
    static void (*const way[2][LN_ALL + 5])(Coder *, uint8_t *, int64_t, int64_t, Ln *) = {{ln_pack_text, ln_pack_even, ln_pack_tables, ln_pack_code, ln_pack_rows, ln_pack_pixels, ln_pack_colors, ln_pack_words, ln_pack_numbers, ln_pack_both, ln_pack_after, ln_pack_after1}, {ln_unpack_text, ln_unpack_even, ln_unpack_tables, ln_unpack_code, ln_unpack_rows, ln_unpack_pixels, ln_unpack_colors, ln_unpack_words, ln_unpack_numbers, ln_unpack_both, ln_unpack_after, ln_unpack_after1}};
    if (list == LN_TEXT && !from && !m->paused) ln_switches(c, buf, n, m);
    if (KP_FOR(LN_KINDOF(list)) && !from && !m->paused) m->kept.awake = m->kept.on = code(c, !c->dec && !g_trial && n >= KP_SPAN, 16);
    const int more = m->y.back.on | m->y.near_on << 1 | m->y.after.on << 2;
    if (m->brief && !from && list < LN_LISTS && code(c, !c->dec && !g_trial, 2048)) {
        m->opinion = op_new(c, buf, n, list == LN_TEXT);
        ln_beside(c, buf, from, n, m, list, more);
#ifdef LN_TRAIN
        if (c->dec && n >= 4096 && getenv("LN_DUMP")) ln_dump(m->opinion->m, list == LN_TEXT ? LN_TEXTS : LN_OTHERS);
#endif
        op_free(m->opinion); m->opinion = NULL;
        return;
    }
    way[c->dec != 0][more ? LN_ALL - 1 + more : LN_KINDOF(list)](c, buf, from, n, m);
}
#endif
