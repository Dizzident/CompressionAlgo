// Numbers in text, foretold by arithmetic. A predictor of bytes sees no more in "1.398 1.229 0.169" than digits, though the third is the first
// less the second; or in the number of a row that it is one more than the last row's. For each place in the rows, this learns which of 8 such
// relations have held there, and from the one that has held most it writes down the number that should come next, digit by digit.
//
// A place is known by two keys: all that stood before it in its row but for the digits, and how many numbers did, with the byte before.
// All arithmetic wraps around: what comes of numbers too long for it is just a wrong guess.
#pragma once
#include <stdint.h>
#include <string.h>
#include "match.h"
#define AR_IN static __attribute__((always_inline)) inline

enum { AR_RELS = 8, AR_KEYS = 2, AR_BITS = 9, AR_ROW = 8, AR_MOST = 17, AR_LEAST = 2 };
typedef struct {
    uint64_t last, step, first;                       // the last number here, without its point; what it was more than the one before; and what its row began with
    uint8_t hits[AR_RELS];                            // how well each relation has held
    uint8_t dec, width;                               // how many digits stood after the point; how many there were, if they began with a 0
} ArPlace;
typedef struct {
    uint32_t check[AR_KEYS][1 << AR_BITS];            // whose place it is, and in the lowest bit, whether a relation has held there AR_LEAST times
    ArPlace place[AR_KEYS][1 << AR_BITS];
    uint64_t would[AR_KEYS][AR_RELS] __attribute__((aligned(64)));   // what each relation gives for the number that may come
    uint64_t row[AR_ROW];                             // the last numbers of this row, the newest at n - 1
    uint8_t dec[AR_ROW];
    uint64_t v, first;                                // the number that is being read, and the row's first
    uint32_t n, sk, key[AR_KEYS];
    int in, neg, dot, digits, zero, on;               // dot: the digits after the point, or -1; on: the keys by which its place is known
    int at, len, sure, news;                          // what is expected: s[at] comes next, if at < len; news: it isn't just the last one again
    char s[48];
} Arith;
static const uint64_t AR_TEN[20] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000, 100000000000000,
    1000000000000000, 10000000000000000, 100000000000000000, 1000000000000000000, 10000000000000000000u};

AR_IN uint32_t ar_hash(uint32_t a, uint32_t b) { return (a + b + 1) * 0x9E3779B1u; }
// The number k before in this row, with dec digits after the point; *ok gets 0 if it isn't there or has more.
AR_IN uint64_t ar_back(const Arith *m, uint32_t k, int dec, int *ok) {
    const uint32_t i = (m->n - k) % AR_ROW;
    const int up = dec - m->dec[i];
    *ok &= m->n >= k && up >= 0;
    return up > 0 ? m->row[i] * AR_TEN[up] : m->row[i];
}
// What each relation gives at a place; returns which of them there are.
AR_IN int ar_would(const Arith *m, const ArPlace *p, uint64_t *w) {
    const int dec = p->dec;
    int a1 = 1, a2 = 1, a5 = 1, a6 = 1;
    w[0] = p->last + p->step; w[1] = p->last + 1; w[5] = p->last + (m->first - p->first);
    if (!m->n) { w[2] = w[3] = w[4] = w[6] = w[7] = 0; return 3; }
    const uint64_t b = ar_back(m, 1, dec, &a1), a = ar_back(m, 2, dec, &a2);
    w[2] = a - b; w[3] = a + b; w[4] = b + 1;
    w[6] = ar_back(m, 5, dec, &a5); w[7] = ar_back(m, 6, dec, &a6);
    return 35 | (a1 & a2) * 12 | a1 << 4 | a5 << 6 | a6 << 7;
}
// The relation that has held most, among some of them: how well, and above that which. The first, if several have.
AR_IN int ar_best(const uint8_t *hits, int may) {
#ifdef MX_SIMD
    const __m128i x = _mm_minpos_epu16(_mm_sub_epi16(_mm_set1_epi16(255), _mm_maskz_cvtepu8_epi16((__mmask8)may, _mm_loadl_epi64((const __m128i *)hits))));
    const int v = _mm_cvtsi128_si32(x);
    return (255 - (v & 0xffff)) | (v >> 16) << 8;
#elif defined MX_HALF
    const __m128i bit = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128), is = _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16((short)may), bit), bit);
    const int v = _mm_cvtsi128_si32(_mm_minpos_epu16(_mm_sub_epi16(_mm_set1_epi16(255), _mm_and_si128(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)hits)), is))));
    return (255 - (v & 0xffff)) | (v >> 16) << 8;
#else
    int best = 0, from = 0;
    for (int r = 0; r < AR_RELS; r++) if ((may >> r & 1) && hits[r] > best) { best = hits[r]; from = r; }
    return best | from << 8;
#endif
}
AR_IN void ar_judge(uint8_t *hits, const uint64_t *would, uint64_t v, int may) {     // those that gave v held once more, up to 15; the others lose half
#ifdef MX_SIMD
    const __mmask8 is = _mm512_mask_cmpeq_epi64_mask((__mmask8)may, _mm512_load_si512(would), _mm512_set1_epi64((int64_t)v));
    const __m128i h = _mm_loadl_epi64((const __m128i *)hits), half = _mm_and_si128(_mm_srli_epi16(h, 1), _mm_set1_epi8(7));
    _mm_storel_epi64((__m128i *)hits, _mm_mask_min_epu8(half, is, _mm_add_epi8(h, _mm_set1_epi8(1)), _mm_set1_epi8(15)));
#elif defined MX_HALF
    const __m256i all = _mm256_set1_epi64x((int64_t)v);
    #define SAME(k) _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(_mm256_loadu_si256((const __m256i *)would + (k)), all)))
    const int is = (SAME(0) | SAME(1) << 4) & may;
    #undef SAME
    const __m128i h = _mm_loadl_epi64((const __m128i *)hits), half = _mm_and_si128(_mm_srli_epi16(h, 1), _mm_set1_epi8(7)), bit = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0);
    _mm_storel_epi64((__m128i *)hits, _mm_blendv_epi8(half, _mm_min_epu8(_mm_add_epi8(h, _mm_set1_epi8(1)), _mm_set1_epi8(15)), _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8((char)is), bit), bit)));
#else
    for (int r = 0; r < AR_RELS; r++) hits[r] = (uint8_t)(may >> r & 1 && would[r] == v ? hits[r] + (hits[r] < 15) : hits[r] / 2);
#endif
}
// A number may begin here: what should it be?
static __attribute__((noinline)) void ar_expect(Arith *m) {
    int best = 0, from = 0, k0 = 0;
    for (int k = 0; k < AR_KEYS; k++) {
        const uint32_t i = m->key[k] >> (32 - AR_BITS);
        if (!(m->on >> k & 1) || m->check[k][i] != m->key[k]) continue;
        const int b = ar_best(m->place[k][i].hits, ar_would(m, &m->place[k][i], m->would[k]));
        if ((b & 255) > best) { best = b & 255; from = b >> 8; k0 = k; }
    }
    if (best < AR_LEAST) return;
    const ArPlace *p = &m->place[k0][m->key[k0] >> (32 - AR_BITS)];
    const int neg = (int64_t)m->would[k0][from] < 0, dec = p->dec, least = dec ? dec + 1 : p->width;
    uint64_t u = neg ? -m->would[k0][from] : m->would[k0][from];
    char t[48];
    int n = 48;
    for (int i = 0; u || i < least || !i; i++) { if (i == dec && dec) t[--n] = '.'; t[--n] = (char)('0' + u % 10); u /= 10; }
    if (neg) t[--n] = '-';
    memcpy(m->s, t + n, (size_t)(48 - n));
    m->len = 48 - n; m->at = 0; m->sure = (best > 7 ? 7 : best) | k0 << 4; m->news = m->would[k0][from] != p->last;
}
static __attribute__((noinline)) void ar_done(Arith *m) {    // a number has ended: which relations were right?
    const uint64_t v = m->neg ? -m->v : m->v;
    const int dec = m->dot < 0 ? 0 : m->dot, good = m->digits <= AR_MOST;
    for (int k = 0; k < AR_KEYS; k++) if (good && m->on >> k & 1) {
        const uint32_t i = m->key[k] >> (32 - AR_BITS);
        ArPlace *p = &m->place[k][i];
        if ((m->check[k][i] | 1) != m->key[k]) memset(p, 0, sizeof *p);
        const int same = p->dec == dec;
        const int may = ar_would(m, p, m->would[k]);
        ar_judge(p->hits, m->would[k], v, same ? may : 0);
        p->step = same ? v - p->last : 0; p->last = v; p->dec = (uint8_t)dec; p->width = (uint8_t)(m->zero ? m->digits : 0);
        p->first = m->n ? m->first : v;
        m->check[k][i] = m->key[k] ^ ((ar_best(p->hits, 255) & 255) < AR_LEAST);
    }
    if (!m->n) m->first = v;
    m->row[m->n % AR_ROW] = v; m->dec[m->n % AR_ROW] = (uint8_t)(good ? dec : 255);
    m->n++;
    m->in = 0;
}
static void ar_new(Arith *m) { m->on = 1; m->key[0] = m->key[1] = 1; }     // m: zeroed
static __attribute__((noinline)) void ar_digit(Arith *m, int b, int before) {
    if (!m->in) { m->in = 1; m->v = 0; m->dot = -1; m->digits = 0; m->zero = b == '0'; m->neg = before == '-'; }
    m->v = m->v * 10 + (uint32_t)(b - '0'); m->digits += m->digits < 99;
    if (m->dot >= 0) { m->dot += m->dot < 99; m->zero = 0; }
}
// Byte b came; c4: the last four, with it.
AR_IN void ar_seen(Arith *m, int b, uint32_t c4) {
    if (__builtin_expect(m->at < m->len, 0)) {
        if (m->s[m->at] != b) m->len = 0;
        else { m->at++; if (b == '-') { m->sk = ar_hash(m->sk, '-'); return; } }
    }
    if ((uint32_t)(b - '0') < 10) { ar_digit(m, b, (int)(c4 >> 8 & 255)); return; }
    if (m->in) {
        if (b == '.' && m->dot < 0) { m->dot = 0; return; }
        ar_done(m);
        m->sk = ar_hash(m->sk, '0');
    }
    const int letter = (uint32_t)((b | 32) - 'a') < 26, line = b == '\n';          // after a letter, only the first key counts
    m->n = line ? 0 : m->n; m->sk = line ? 0 : ar_hash(m->sk, (uint32_t)b);
    const uint32_t k0 = m->sk | 1, k1 = ar_hash(m->n * 256 + (c4 & 0xff00) * 256, (uint32_t)b) | 1;
    m->key[0] = k0; m->key[1] = k1; m->on = letter ? 1 : 3; m->len = 0;
    if ((m->check[0][k0 >> (32 - AR_BITS)] == k0) | (!letter & (m->check[1][k1 >> (32 - AR_BITS)] == k1))) ar_expect(m);
}
// The byte that is expected, or 0; and above it, how surely: by how often that relation has held, whether a digit of it has come, and the key.
AR_IN uint32_t ar_next(const Arith *m) { return m->at < m->len ? (uint32_t)(uint8_t)m->s[m->at] | (uint32_t)(m->sure & 7) << 8 | (uint32_t)(m->at > 0) << 11 | (uint32_t)(m->sure >> 4) << 12 : 0; }
// Of how many of these bytes, in 1024, would the digit have been foretold rightly, where the number isn't the last one again, which
// other contexts know as well? Two windows tell.
static int ar_share(const uint8_t *in, int64_t n) {
    enum { W = 1 << 13 };
    Arith *m = got(aligned_alloc(64, (sizeof *m + 63) / 64 * 64));
    int64_t right = 0, all = 0;
    for (int k = 0; k < 2 && (!k || n >= 4 * W); k++) {
        const int64_t w = n < W ? n : W;
        const uint8_t *const p = in + (n - w) / 4 * (n >= 4 * W ? 1 + 2 * k : 2);
        memset(m, 0, sizeof *m);
        ar_new(m);
        uint32_t c4 = 0;
        for (int64_t i = 0; i < w; i++) { right += m->news && (ar_next(m) & 255) == p[i]; c4 = c4 << 8 | p[i]; ar_seen(m, p[i], c4); }
        all += w;
    }
    free(m);
    return (int)(right * 1024 / (all + 1));
}
