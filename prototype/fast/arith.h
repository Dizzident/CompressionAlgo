// Numbers in text, foretold by arithmetic. A predictor of bytes sees no more in "1.398 1.229 0.169" than digits, though the third is the first
// less the second; or in the number of a row that it is one more than the last row's. For each place in the rows, this learns which of 8 such
// relations have held there, and from the one that has held most it writes down the number that should come next, digit by digit.
//
// A place is known by three keys: all that stood before it in its row but for the digits; how many numbers did, or in a table its field, with the byte before; and wherever in the row it
// is, how often that byte came since a number last followed it, with the kind of what was before that. By the last one, a number can go on from the last that followed the same byte: so are
// the moves of a game counted, and the objects of a file.
// All arithmetic wraps around: what comes of numbers too long for it is just a wrong guess.
#pragma once
#include <stdint.h>
#include <string.h>
#include "match.h"
#define AR_IN static __attribute__((always_inline)) inline

enum { AR_COLS = 128, AR_COPY = 1, AR_SUM = 2, AR_LESS = 3 };
// A relation that the packer has found and tells: this number is that at place a, or a + b, or a - b. Places from AR_COLS on are those of the last row.
typedef struct { uint8_t how, a, b; } ArTold;
enum { AR_RELS = 8, AR_KEYS = 3, AR_BITS = 10, AR_ROW = 8, AR_MOST = 17, AR_LEAST = 2 };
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
    struct { uint64_t last, step; int64_t dec; } after[128];     // by the byte before: the last number, as at a place
    uint8_t since[128];                               // and how often that byte came since
    int before, have;                                 // that byte, of the number that is being read or may come; and the keys for which would and may are known
    uint8_t may[AR_KEYS];                             // which relations there are
    int in, neg, dot, digits, zero, on;               // dot: the digits after the point, or -1; on: the keys by which its place is known
    int at, len, sure, news;                          // what is expected: s[at] comes next, if at < len; sure: how well that held, 2 to 7, and 16 for the second key; 0 or 16 for the third; 1 if it was told; news: it isn't just the last one again
    char s[48];
    int cols, right, stop, nth, along;                // numbers in a row of the table with told relations, or 0; right: they end where the last row's do; what ends a row; numbers
                                                      // and bytes in this one
    ArTold told[AR_COLS];
    uint64_t rows[2 * AR_COLS];                       // this row, and the last that had as many numbers
    uint8_t decs[2 * AR_COLS];
    int16_t end[2 * AR_COLS];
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
AR_IN int ar_would(const Arith *m, const ArPlace *p, uint64_t *w, int key) {
    const int dec = p->dec;
    int a1 = 1, a2 = 1, a5 = 1;
    w[0] = p->last + p->step; w[1] = p->last + 1; w[5] = p->last + (m->first - p->first);
    if (key == 2) {                                   // by the last number that followed the same byte; its row may have begun with it
        const int same = m->after[m->before].dec == dec;
        const uint64_t l = m->after[m->before].last, b = m->n ? ar_back(m, 1, dec, &a1) : 0, a = m->n ? ar_back(m, 2, dec, &a2) : 0;
        w[2] = l + 1; w[3] = l + m->after[m->before].step; w[4] = l; w[6] = a - b; w[7] = 2 * b - a;
        return 3 | same * 28 | (m->n ? 32 | (a1 & a2) * 192 : 0);
    }
    if (!m->n) { w[2] = w[3] = w[4] = w[6] = w[7] = 0; return 3; }
    const uint64_t b = ar_back(m, 1, dec, &a1), a = ar_back(m, 2, dec, &a2);
    w[2] = a - b; w[3] = a + b; w[4] = b + 1;
    w[6] = ar_back(m, 5, dec, &a5); w[7] = 2 * b - a;                    // that of 5 numbers before, and as far from the last one as that is from the one before it
    return 35 | (a1 & a2) * 140 | a1 << 4 | a5 << 6;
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
static void ar_write(Arith *m, uint64_t x, int dec, int least, int spaces) {
    const int neg = (int64_t)x < 0;
    uint64_t u = neg ? -x : x;
    char t[48];
    int n = 48;
    for (int i = 0; u || i < least || !i; i++) { if (i == dec && dec) t[--n] = '.'; t[--n] = (char)('0' + u % 10); u /= 10; }
    if (neg) t[--n] = '-';
    if (spaces > 0) for (int k = spaces - (48 - n); k > 0 && n > 0; k--) t[--n] = ' ';     // up to where the number has to begin
    memcpy(m->s, t + n, (size_t)(48 - n));
    m->len = 48 - n; m->at = 0;
}
// By the relation that was told for this place.
static __attribute__((noinline)) int ar_by_told(Arith *m, int b) {
    const ArTold t = m->told[m->nth];
    const int two = t.how != AR_COPY, da = m->decs[t.a], db = two ? m->decs[t.b] : 0, dec = da > db ? da : db;
    if (dec > AR_MOST) return 0;
    const uint64_t x = m->rows[t.a] * AR_TEN[dec - da], y = two ? m->rows[t.b] * AR_TEN[dec - db] : 0;
    ar_write(m, t.how == AR_LESS ? x - y : x + y, dec, dec ? dec + 1 : 0, m->right && b == ' ' ? m->end[AR_COLS + m->nth] - m->along - 1 : 0);
    m->sure = 1; m->news = 1;                         // 1 is no relation's own: they have to hold AR_LEAST times
    return 1;
}
// A number may begin here: what should it be?
static __attribute__((noinline)) void ar_expect(Arith *m) {
    int best = 0, from = 0, k0 = 0;
    for (int k = 0; k < AR_KEYS; k++) {
        const uint32_t i = m->key[k] >> (32 - AR_BITS);
        if (!(m->on >> k & 1) || m->check[k][i] != m->key[k]) continue;
        const int may = ar_would(m, &m->place[k][i], m->would[k], k), b = ar_best(m->place[k][i].hits, may);
        m->may[k] = (uint8_t)may; m->have |= 1 << k;
        const uint64_t v = m->would[k][b >> 8];       // what is foretold takes the place of a context that knows the last number too, so only the first key may say that one again
        if (k && (v == m->place[k][i].last || (k == 2 && v == m->after[m->before].last))) continue;
        if ((b & 255) > best) { best = b & 255; from = b >> 8; k0 = k; }
    }
    if (best < AR_LEAST) return;
    const ArPlace *p = &m->place[k0][m->key[k0] >> (32 - AR_BITS)];
    const int dec = p->dec, least = dec ? dec + 1 : p->width;
    ar_write(m, m->would[k0][from], dec, least, 0);
    m->sure = k0 == 2 ? (best > 5) << 4 : (best > 7 ? 7 : best) | k0 << 4; m->news = m->would[k0][from] != p->last;
}
static __attribute__((noinline)) void ar_done(Arith *m) {    // a number has ended: which relations were right?
    const uint64_t v = m->neg ? -m->v : m->v;
    const int dec = m->dot < 0 ? 0 : m->dot, good = m->digits <= AR_MOST;
    for (int k = 0; k < AR_KEYS; k++) if (good && m->on >> k & 1) {
        const uint32_t i = m->key[k] >> (32 - AR_BITS);
        ArPlace *p = &m->place[k][i];
        if ((m->check[k][i] | 1) != m->key[k]) memset(p, 0, sizeof *p);
        const int same = p->dec == dec;
        const int may = m->have >> k & 1 ? m->may[k] : ar_would(m, p, m->would[k], k);
        ar_judge(p->hits, m->would[k], v, same ? may : 0);
        p->step = same ? v - p->last : 0; p->last = v; p->dec = (uint8_t)dec; p->width = (uint8_t)(m->zero ? m->digits : 0);
        p->first = m->n ? m->first : v;
        m->check[k][i] = m->key[k] ^ ((ar_best(p->hits, 255) & 255) < AR_LEAST);
    }
    if (good && m->on & 4) {
        m->after[m->before].step = m->after[m->before].dec == dec ? v - m->after[m->before].last : 0; m->after[m->before].last = v; m->after[m->before].dec = dec;
    }
    if (!m->n) m->first = v;
    m->row[m->n % AR_ROW] = v; m->dec[m->n % AR_ROW] = (uint8_t)(good ? dec : 255);
    if (m->cols) {
        if (m->nth < AR_COLS) { m->rows[m->nth] = v; m->decs[m->nth] = (uint8_t)(good ? dec : 255); m->end[m->nth] = (int16_t)(m->along < 32000 ? m->along : 32000); }
        m->nth++;
    }
    m->n++;
    m->in = 0;
}
static __attribute__((noinline)) void ar_row(Arith *m) {     // a row has ended
    if (m->nth == m->cols) {
        memcpy(m->rows + AR_COLS, m->rows, (size_t)m->cols * sizeof *m->rows); memcpy(m->decs + AR_COLS, m->decs, (size_t)m->cols); memcpy(m->end + AR_COLS, m->end, (size_t)m->cols * sizeof *m->end);
    }
    m->nth = 0; m->along = -1;
}
static void ar_new(Arith *m) { m->on = 1; m->key[0] = m->key[1] = m->key[2] = 1; }     // m: zeroed
static __attribute__((noinline)) void ar_digit(Arith *m, int b, int before) {
    if (!m->in) { m->since[m->before] = 0; m->in = 1; m->v = 0; m->dot = -1; m->digits = 0; m->zero = b == '0'; m->neg = before == '-'; }
    m->v = m->v * 10 + (uint32_t)(b - '0'); m->digits += m->digits < 99;
    if (m->dot >= 0) { m->dot += m->dot < 99; m->zero = 0; }
}
// Byte b came; c4: the last four, with it; field: 1 + the field of the table, or 0 if this isn't one.
AR_IN void ar_seen(Arith *m, int b, uint32_t c4, uint32_t field) {
    m->along++;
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
    if (m->cols && b == m->stop) ar_row(m);
    m->n = line ? 0 : m->n; m->sk = line ? 0 : ar_hash(m->sk, (uint32_t)b);
    m->before = b & 127; m->len = 0; m->have = 0;
    const uint32_t many = m->since[b & 127]; m->since[b & 127] = (uint8_t)(many + (many < 15));
    const uint32_t k0 = m->sk | 1; m->key[0] = k0; m->on = letter ? 1 : 7;
    if (letter) {
        if (m->nth < m->cols && m->told[m->nth].how && ar_by_told(m, b)) return;
        if (m->check[0][k0 >> (32 - AR_BITS)] == k0) ar_expect(m);
        return;
    }
    const uint32_t k1 = ar_hash((field ? field + 0x5000 : m->n) * 256 + (c4 & 0xff00) * 256, (uint32_t)b) | 1;
    const uint32_t o = c4 >> 8 & 255, kind = (o | 32) - 'a' < 26 ? 'a' : o - '0' < 10 ? '0' : o;
    const uint32_t k2 = ar_hash((many + (many < 15)) << 16 | kind << 8 | (uint32_t)b, 0x7777777) | 1;
    m->key[1] = k1; m->key[2] = k2;
    if (m->nth < m->cols && m->told[m->nth].how && ar_by_told(m, b)) return;
    if ((m->check[0][k0 >> (32 - AR_BITS)] == k0) | (m->check[1][k1 >> (32 - AR_BITS)] == k1) | (m->check[2][k2 >> (32 - AR_BITS)] == k2)) ar_expect(m);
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
        for (int64_t i = 0; i < w; i++) { right += m->news && (ar_next(m) & 255) == p[i]; c4 = c4 << 8 | p[i]; ar_seen(m, p[i], c4, 0); }
        all += w;
    }
    free(m);
    return (int)(right * 1024 / (all + 1));
}

// Which numbers of a row follow exactly from others, however far apart? A total is the sum of two columns, a balance is the last row's and an amount. To compare all pairs of
// columns with all others by their values would take too long. So each column is folded to one number first, the sum of value * weight over some rows with weights by chance, modulo
// 2^64: where a = b + c in all of these rows, it is so for these three numbers too, and hardly ever otherwise. Then pairs are looked up in a table. What is found is checked in all rows.
typedef struct { uint64_t v; uint8_t dec; int16_t end; } ArNum;
typedef struct { ArNum *num; int cols, rows, all, dec, right; } ArTable;     // rows * cols numbers; all: the rows there are; dec: the most digits after a point; right: they end where the last row's do
static uint64_t ar_at(const ArTable *t, int i, int c) { const ArNum *const x = &t->num[i * t->cols + c]; return x->v * (x->dec <= t->dec ? AR_TEN[t->dec - x->dec] : 1); }
// The rows of a window that have as many numbers as most have. No table: cols is 0. As ar_seen() reads them.
static ArTable ar_table(const uint8_t *in, int64_t n, int stop) {
    enum { LOOKED = 1 << 16, ROWS = 400, LEAST = 24 };
    ArTable t = {0};
    const int64_t w = n < LOOKED ? n : LOOKED;
    const uint8_t *p = in + (n - w) / 2, *const to = p + w;
    if (n > w) { while (p < to && *p != stop) p++; p += p < to; }
    ArNum *const num = got(malloc((size_t)(w / 2 + 2) * sizeof *num));
    int32_t *const row = got(malloc((size_t)(w + 2) * sizeof *row));
    int count[AR_COLS + 1] = {0}, rows = 0, k = 0;
    // as ar_seen() reads them
    for (const uint8_t *line = p; p < to; line = p) {
        const int first = k;
        for (; p < to && *p != stop; ) {
            if ((uint8_t)(*p - '0') > 9) { p++; continue; }
            const int neg = p > line && p[-1] == '-'; uint64_t v = 0; int dot = -1, digits = 0;
            for (; p < to; p++) {
                if ((uint8_t)(*p - '0') < 10) { v = v * 10 + (uint64_t)(*p - '0'); digits++; dot += dot >= 0; } else if (*p == '.' && dot < 0) dot = 0; else break;
            }
            num[k++] = (ArNum){neg ? -v : v, (uint8_t)(digits > AR_MOST ? 255 : dot < 0 ? 0 : dot), (int16_t)(p - line < 32000 ? p - line : 32000)};
        }
        if (p == to) { k = first; break; }                   // it isn't whole
        p++;
        if (k - first <= AR_COLS) count[k - first]++;
        row[rows++] = first;
    }
    row[rows] = k;
    int cols = 0;
    for (int c = 2; c <= AR_COLS; c++) if (count[c] >= LEAST && count[c] * c > count[cols] * cols) cols = c;
    if (cols) {
        int m = 0;                                           // the rows with that many numbers, one after the other
        for (int i = 0; i < rows && m < ROWS; i++) if (row[i + 1] - row[i] == cols) { memmove(num + m * cols, num + row[i], (size_t)cols * sizeof *num); m++; }
        int dec = 0, ends = 0;
        for (int i = 0; i < m * cols; i++) { if (num[i].dec < 10 && num[i].dec > dec) dec = num[i].dec; if (i >= cols) ends += num[i].end == num[i - cols].end; }
        t = (ArTable){num, cols, m, count[cols], dec, ends * 10 >= (m - 1) * cols * 9};
    } else free(num);
    free(row);
    return t;
}
static int ar_find(const ArTable *t, ArTold *told, int *worth) {
    enum { FOLD = 16, SLOTS = 1024 };
    const int cols = t->cols, m = t->rows; const ArNum *const num = t->num;
    int found = 0;
    *worth = 0;
    if (cols) {
        #define AT(i, c) ar_at(t, i, c)
        int news[AR_COLS];
        for (int c = 0; c < cols; c++) { news[c] = 0; for (int i = 1; i < m; i++) news[c] += AT(i, c) != AT(i - 1, c); }
        memset(told, 0, AR_COLS * sizeof *told);
        for (int g = 0; g < 3; g++) {
            const int from = 1 + (m - 1 - FOLD) * g / 2;
            uint64_t sum[2 * AR_COLS], weight = 0x9E3779B97F4A7C15u; int16_t slot[SLOTS];
            memset(sum, 0, sizeof sum); memset(slot, -1, sizeof slot);
            for (int i = from; i < from + FOLD; i++) {
                weight = (weight ^ weight >> 29) * 0xBF58476D1CE4E5B9u | 1;
                for (int c = 0; c < cols; c++) { sum[c] += weight * AT(i, c); sum[AR_COLS + c] += weight * AT(i - 1, c); }
            }
            #define SLOT(x) ((x) * 0x9E3779B97F4A7C15u >> 54)
            int pool[2 * AR_COLS], q = 0;
            for (int s = 0; s < 2; s++) for (int c = 0; c < cols; c++) if (news[c] * 4 >= m) {
                const int a = s * AR_COLS + c; uint64_t h = SLOT(sum[a]); int is = 0;
                for (; slot[h] >= 0; h = (h + 1) % SLOTS) if (sum[slot[h]] == sum[a]) { is = 1; break; }
                if (!is) { slot[h] = (int16_t)a; pool[q++] = a; }
            }
            for (int c = 0; c < cols; c++) if (!told[c].how && news[c] * 2 >= m) {
                #define FIND(x, r) { r = -1; for (uint64_t h = SLOT(x); slot[h] >= 0; h = (h + 1) % SLOTS) if (sum[slot[h]] == (x)) { r = slot[h]; break; } if (r >= c && r < AR_COLS) r = -1; }
                int tries = 0;
                for (int j = -1; j < q && tries < 4; j++) for (int how = j < 0 ? AR_COPY : AR_SUM; how <= (j < 0 ? AR_COPY : AR_LESS); how++) {
                    int a, b = 0;
                    if (j < 0) { FIND(sum[c], a); }
                    else {
                        const int x = pool[j]; const uint64_t y = how == AR_SUM ? sum[c] - sum[x] : sum[c] + sum[x];
                        if (x >= c && x < AR_COLS) continue;
                        FIND(y, a); b = x;
                    }
                    if (a < 0) continue;
                    // those that ar_would() has need no word
                    if (how == AR_COPY ? a == AR_COLS + c || a == c - 5 || a == c - 6 : (a == c - 2 && b == c - 1) || (how == AR_SUM && a == c - 1 && b == c - 2)) { tries = 4; break; }
                    int good = 0;
                    for (int i = 1; i < m; i++) {
                        #define OF(z) num[((z) < AR_COLS ? i : i - 1) * cols + (z) % AR_COLS]
                        #define V(z) ((z) < AR_COLS ? AT(i, z) : AT(i - 1, (z) - AR_COLS))
                        const uint64_t x = V(a), y = how == AR_COPY ? 0 : V(b);
                        const int da = OF(a).dec, db = how == AR_COPY ? 0 : OF(b).dec;
                        good += AT(i, c) == (how == AR_LESS ? x - y : x + y) && num[i * cols + c].dec == (da > db ? da : db);
                        #undef OF
                        #undef V
                    }
                    tries++;
                    if (good * 10 >= (m - 1) * 9) { told[c] = (ArTold){(uint8_t)how, (uint8_t)a, (uint8_t)b}; found++; *worth += news[c] * t->all / m; tries = 4; break; }
                }
                #undef FIND
            }
            #undef SLOT
        }
        #undef AT
    }
    return found ? cols : 0;
}
