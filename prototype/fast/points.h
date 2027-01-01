#pragma once
// Pictures of black and white points within other data: small ones, such as scanned letters, as rows of bits, and pages as fax machines pack them.
//
// Nothing here knows a kind of file. What tells of a picture is that text ends and other bytes begin, and that numbers in the text before give
// its width and its height: then the bits have to agree with those above them, or the packed rows have to come out right to the last code. The
// pictures are taken out of the data and coded point by point, all by the same predictor. Their places and sizes follow from the rest.
#include <string.h>
#include "bitcm.h"
#include "fax.h"

enum { PT_RAW = 0, PT_DARK = 1, PT_FAX = 2, PT_AHEAD = 3 };             // rows of whole bytes, with 1 for black or for white, and the two ways to write a fax
enum { PT_BARE = 1, PT_LOOSE = 2 };                                    // `tail`: without the mark at the end; the last byte isn't filled up with zeros, so it stays with the rest
enum { PT_TEXT = 16, PT_BACK = 500, PT_NUMBERS = 24, PT_NEAR = 1 << 16, PT_SKIPS = 60, PT_LAST = 1024, PT_VAIN = 2000 };
#define PT_LARGEST (1ll << 26)                                         // bytes of the rows of one picture
#ifndef PT_PART
#define PT_PART (1ll << 22)                                            // so many bytes of rows are coded together, each part by a predictor that starts anew
#endif
typedef struct { int64_t at, raw; int w, h, kind, tail, same; uint64_t sum; } PtPicture;
typedef struct { PtPicture *p; int64_t n, rows; } PtList;                // rows: the bytes of all rows

static inline int pt_blank(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
static inline int pt_text(uint8_t c) { return (c >= 32 && c < 127) || c == '\n' || c == '\r' || c == '\t'; }
static inline int pt_wide(int w) { return (w + 7) >> 3; }
static inline int64_t pt_most_rows(int64_t n) { return 1024 * n + PT_LARGEST; }
// The numbers in the text before a place, from the nearest on.
static int pt_numbers(const uint8_t *b, int64_t at, int *v) {
    const int64_t least = at > PT_BACK ? at - PT_BACK : 0;
    int m = 0;
    for (int64_t i = at - 1; i >= least && m < PT_NUMBERS; i--) {
        if ((uint8_t)(b[i] - '0') > 9) continue;
        int64_t x = 0, by = 1;
        for (; i >= least && (uint8_t)(b[i] - '0') <= 9; i--) if (by <= 100000) { x += (b[i] - '0') * by; by *= 10; } else x = FX_WIDEST;
        if (x > 0 && x < FX_WIDEST) v[m++] = (int)x;
    }
    return m;
}
static uint64_t pt_sum(const uint8_t *p, int64_t n) {
    uint64_t h = (uint64_t)n;
    for (int64_t i = 0; i < n; i += 8) { uint64_t v = 0; memcpy(&v, p + i, (size_t)(n - i < 8 ? n - i : 8)); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    return h;
}
// A packed picture of this width at p, as far as its rows can be written again just so. Returns whether it is one.
static int pt_fax(const FxTable *t, const uint8_t *b, int64_t n, int64_t at, int w, const int *v, int m, PtPicture *o) {
    const int R = pt_wide(w);
    int32_t *const all = got(malloc(((size_t)w + 8) * 2 * sizeof(int32_t)));
    int32_t *up = all, *now = all + w + 8;
    uint8_t *again = NULL;
    FxIn r = {b + at, n - at, 0};
    int64_t rows = 0, bits = 0;
    int ways = 3, way = 0, ended = 0, broke = 0;
    up[0] = up[1] = up[2] = up[3] = w;
    for (;; rows++) {
        bits = r.at;
        if (fx_peek(&r) >> 8 == 0x001001 && rows) { ended = 1; break; }
        if ((rows + 1) * R > PT_LARGEST) break;
        if (!fx_row(t, &r, up, now, w)) { broke = r.at < r.n * 8 - 32; break; }
        if (!again) again = got(malloc((size_t)w * 4 + 64));
        const int64_t from = bits >> 3;
        int left = 0;
        for (int a = 0; a < 2; a++) if (ways >> a & 1) {
            FxOut z = {again, 0, (int64_t)w * 4 + 64, r.b[from] >> (8 - (bits & 7)), (int)(bits & 7)};
            fx_write(&z, up, now, w, a);
            int same = from * 8 + z.n * 8 + z.have == r.at && z.n <= z.most && !memcmp(again, r.b + from, (size_t)z.n);
            if (same && z.have) same = (z.bits & ((1u << z.have) - 1)) == (uint64_t)(r.b[from + z.n] >> (8 - z.have));
            left |= same << a;
        }
        if (!left) break;
        ways = left;
        way = ways & 1 ? 0 : 1;
        int32_t *const x = up; up = now; now = x;
    }
    free(all); free(again);
    if (!rows) return 0;
    if (!ended) {                                                        // it breaks off, or goes on in another way
        int told = 0;
        for (int i = 0; i < m; i++) told |= v[i] == rows;
        if (bits < (told ? 64 : 256) * 8 || bits < 8 * rows || (broke && !told)) return 0;       // bytes that are all the same look like many empty rows
    }
    if (ended) bits += 24;
    int64_t raw = bits >> 3;
    int loose = 0;
    if (bits & 7) { if (raw < n - at && !(b[at + raw] & (0xff >> (bits & 7)))) raw++; else loose = 1; }
    if (raw < 8) return 0;
    *o = (PtPicture){.at = at, .raw = raw, .w = w, .h = (int)rows, .kind = PT_FAX + way, .tail = (ended ? 0 : PT_BARE) | (loose ? PT_LOOSE : 0)};
    return 1;
}
// Rows of bits at p, of which two of the numbers tell the width and the height. After them there is text again. Several pairs may fit, and several places nearby. The pair of numbers that
// fits most of the pictures is the right one, so `told` counts them in a first round; within a round, the rows that are the most alike are taken.
enum { PT_PAIRS = 8, PT_FEW = 8 };
typedef struct { int seen[PT_PAIRS][PT_PAIRS], told[PT_PAIRS][PT_PAIRS], all; int64_t least, text; } PtPairs;       // all: how many pictures the first round saw
// Letters of more than one byte, as in UTF-8: words of some alphabets look like two columns of bits.
static int pt_letters(const uint8_t *p, int64_t n) {
    for (int64_t i = 0; i < n;) {
        const int more = p[i] < 128 ? 0 : p[i] >= 0xc2 && p[i] < 0xe0 ? 1 : p[i] >= 0xe0 && p[i] < 0xf0 ? 2 : p[i] >= 0xf0 && p[i] < 0xf5 ? 3 : -1;
        if (more < 0 || i + more >= n) return 0;
        for (int k = 1; k <= more; k++) if ((p[i + k] & 0xc0) != 0x80) return 0;
        i += more + 1;
    }
    return 1;
}
static int pt_raw(const uint8_t *b, int64_t n, int64_t at, PtPairs *w, PtPicture *o) {
    int v[PT_NUMBERS], m = pt_numbers(b, at, v), found = 0;
    if (m > PT_PAIRS) m = PT_PAIRS;
    if (at >= w->text) {                                                // where the next text of some length is, which no picture reaches into
        int run = 0;
        int64_t k = at;
        for (; k < n && k - at <= PT_LARGEST && run < PT_TEXT; k++) run = pt_text(b[k]) ? run + 1 : 0;
        w->text = k;
    }
    for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) if (i != j) {
        const int64_t R = pt_wide(v[i]), size = R * v[j], end = at + size;
        if (size < 16 || v[j] < 4 || size > PT_LARGEST || end > n || end > w->text || w->told[i][j] * 4 < w->all) continue;
        if (end < n && (!pt_blank(b[end]) || end + 4 > n || !pt_text(b[end + 1]) || !pt_text(b[end + 2]) || !pt_text(b[end + 3]))) continue;
        int64_t differ = 0, ones = 0;
        for (int64_t k = at; k < end; k++) {
            if (k >= at + R) differ += __builtin_popcount(b[k] ^ b[k - R]);
            ones += __builtin_popcount(b[k]);
        }
        if (!ones || ones == size * 8 || differ * 4 > (size - R) * 8 || pt_letters(b + at, size)) continue;
        w->seen[i][j]++;
        const int64_t score = differ * 1024 / (size - R) - ((int64_t)w->told[i][j] << 14);
        if (score >= w->least) continue;
        w->least = score;
        found = 1;
        *o = (PtPicture){.at = at, .raw = size, .w = v[i], .h = v[j], .kind = ones * 2 > size * 8 ? PT_DARK : PT_RAW};
    }
    return found;
}
static int pt_try(const FxTable *t, const uint8_t *b, int64_t n, int64_t at, int last, PtPicture *o) {
    int v[PT_NUMBERS + 1], m = pt_numbers(b, at, v), found = 0;
    if (last) v[m++] = last;
    PtPicture x;
    for (int i = 0; i < m; i++) {
        int before = 0;
        for (int k = 0; k < i; k++) before |= v[k] == v[i];
        if (before || !pt_fax(t, b, n, at, v[i], v, m, &x)) continue;
        if (!found || x.raw > o->raw) *o = x;
        found = 1;
        if (!(x.tail & PT_BARE)) return 1;
    }
    return found;
}
// 64 bytes as a mask, with a 1 for each that is text.
static inline uint64_t pt_mask(const uint8_t *p) {
    uint64_t m = 0;
    for (int i = 0; i < 64; i++) m |= (uint64_t)pt_text(p[i]) << i;
    return m;
}
#if defined(__AVX2__) && !defined(DC_PLAIN)
static inline uint32_t pt_mask32(const uint8_t *p) {
    const __m256i x = _mm256_loadu_si256((const __m256i *)p);
    const __m256i sign = _mm256_and_si256(_mm256_cmpgt_epi8(x, _mm256_set1_epi8(31)), _mm256_cmpgt_epi8(_mm256_set1_epi8(127), x));
    const __m256i other = _mm256_or_si256(_mm256_cmpeq_epi8(x, _mm256_set1_epi8('\n')), _mm256_or_si256(_mm256_cmpeq_epi8(x, _mm256_set1_epi8('\r')), _mm256_cmpeq_epi8(x, _mm256_set1_epi8('\t'))));
    return (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(sign, other));
}
#endif
static void pt_add(PtList *l, PtPicture x, const uint8_t *b) {
    if (!(l->n & (l->n + 1))) l->p = got(realloc(l->p, (size_t)(2 * l->n + 2) * sizeof *l->p));
    x.sum = pt_sum(b + x.at, x.raw);
    for (int64_t k = l->n; k-- > 0 && k >= l->n - PT_LAST && !x.same;) if (l->p[k].raw == x.raw && l->p[k].sum == x.sum && !memcmp(b + l->p[k].at, b + x.at, (size_t)x.raw)) x.same = (int)(l->n - k);
    l->p[l->n++] = x;
    if (!x.same) l->rows += (int64_t)pt_wide(x.w) * x.h;
}
static PtList pt_search(const uint8_t *b, int64_t n, PtPairs *w) {
    PtList l = {0};
    FxTable *t = NULL;
    uint64_t was = 0;                                                  // the mask of the 64 bytes before
    int64_t done = 0, vain = 0;
    for (int64_t from = 0; from < n; from += 64) {
        uint64_t m;
        if (from + 64 <= n) {
#if defined(__AVX2__) && !defined(DC_PLAIN)
            m = pt_mask32(b + from) | (uint64_t)pt_mask32(b + from + 32) << 32;
#else
            m = pt_mask(b + from);
#endif
        } else { uint8_t e[64]; memset(e, 'a', 64); memcpy(e, b + from, (size_t)(n - from)); m = pt_mask(e); }
        if (m == ~0ull || (!m && !(was >> 48))) { was = m; continue; }
        // bit i of `ends`: there is no text at i, but 16 bytes of it before
        uint64_t x = was, y = m, ends = ~m;
        for (int k = 1; k <= 8; k *= 2) { y &= y << k | x >> (64 - k); x &= x << k; }        // bit i: so many bytes of text up to i
        ends &= y << 1 | x >> 63;
        was = m;
        for (; ends; ends &= ends - 1) {
            const int64_t end = from + __builtin_ctzll(ends);
            if (end < done) continue;
            int other = 0;
            for (int64_t p = end; p < end + 24 && p < n; p++) other += !pt_text(b[p]);
            if (other < 4) continue;                                   // a letter with an accent
            if (vain++ > PT_VAIN + 4 * l.n) { free(t); return l; }
            if (!t) t = got(fx_table());
            const int64_t first = end - PT_TEXT + 1 > done + 1 ? end - PT_TEXT + 1 : done + 1;
            PtPicture o;
            int more = 0;
            for (int64_t p = first; p <= end && !more; p++) more = pt_blank(b[p - 1]) && pt_try(t, b, n, p, 0, &o);
            w->least = INT64_MAX;
            if (!more) for (int64_t p = first; p <= end; p++) more |= pt_blank(b[p - 1]) && pt_raw(b, n, p, w, &o);
            while (more && l.rows + (int64_t)pt_wide(o.w) * o.h <= pt_most_rows(n)) {
                pt_add(&l, o, b);
                done = o.at + o.raw;                                    // strips of a page may follow each other
                more = o.kind >= PT_FAX && !(o.tail & PT_BARE) && done + 8 <= n && !pt_text(b[done]) && pt_try(t, b, n, done, o.w, &o);
            }
        }
    }
    free(t);
    return l;
}
static int64_t pt_differ(const uint8_t *p, int64_t n, int64_t R) {       // bits that are other than those a row above, for as many bytes whatever R is
    int64_t d = 0;
    for (int64_t k = n / 4 > R ? n / 4 : R; k < n; k++) d += __builtin_popcount(p[k] ^ p[k - R]);
    return d;
}
static PtList pt_find(const uint8_t *b, int64_t n) {
    PtPairs w = {0};
    PtList l = pt_search(b, n, &w);
    int plain = 0;
    for (int64_t i = 0; i < l.n; i++) plain += l.p[i].kind < PT_FAX;
    if (plain && plain < PT_FEW) {                                       // few of them may be chance, so the rows have to be as long as the numbers say, and not a byte shorter or longer
        PtList k = {0};
        for (int64_t i = 0; i < l.n; i++) {
            const PtPicture *const p = &l.p[i];
            const int64_t R = pt_wide(p->w);
            if (p->kind < PT_FAX && (R < 2 || p->raw < 64 || pt_differ(b + p->at, p->raw, R) * 5 > 4 * (pt_differ(b + p->at, p->raw, R - 1) < pt_differ(b + p->at, p->raw, R + 1) ? pt_differ(b + p->at, p->raw, R - 1) : pt_differ(b + p->at, p->raw, R + 1)))) continue;
            PtPicture x = *p;
            x.same = 0;
            pt_add(&k, x, b);
        }
        free(l.p);
        l = k;
    } else if (plain) { free(l.p); memcpy(w.told, w.seen, sizeof w.told); w.all = plain; w.text = 0; l = pt_search(b, n, &w); }
    return l;
}

// The rows of pictures, coded one after the other.
typedef struct { Bi *m; uint16_t plain[2], like[4]; int was; FxTable *t; } PtCoder;                   // for so many bytes of rows
static PtCoder pt_coder(int64_t rows) { return (PtCoder){bi_new(rows), {60000, 60000}, {32768, 32768, 32768, 32768}, 0, got(fx_table())}; }
static void pt_coder_done(PtCoder *q) { bi_free(q->m); free(q->t); }
// One picture, from or to its bytes at `at`. Returns how many these are, or -1 if the stream is damaged. No more than `most` are written.
static __attribute__((always_inline)) inline int64_t pt_run(PtCoder *q, Coder *c, const PtPicture *p, uint8_t *at, int64_t most, const int dec) {
    enum { KEEP = 64 };
    const int R = pt_wide(p->w), w = p->w, fax = p->kind >= PT_FAX;
    const int64_t S = (R + 8 + 15) & ~7;
    if (dec && !fax && (int64_t)R * p->h > most) return -1;
    const uint8_t turn = p->kind == PT_DARK ? 0xff : 0;
    uint8_t *const all = got(calloc((size_t)(BI_ROWS + KEEP), (size_t)S));
    int32_t *const changes = got(malloc(((size_t)w + 8) * 2 * sizeof(int32_t)));
    int32_t *up = changes, *now = changes + w + 8;
    up[0] = up[1] = up[2] = up[3] = w;
    FxIn r = {at, most, 0};
    FxOut o = {at, 0, most, 0, 0};
    for (int y = 0, k = 0; y < p->h && !(dec && coder_over(c)); y++, k++) {
        if (k == KEEP) { memcpy(all, all + KEEP * S, (size_t)(BI_ROWS * S)); memset(all + BI_ROWS * S, 0, (size_t)(KEEP * S)); k = 0; }
        uint8_t *const row = all + (BI_ROWS + k) * S + 8;
        if (!dec) {
            if (fax) { fx_row(q->t, &r, up, now, w); fx_paint(row, now, w); }
            else for (int i = 0; i < R; i++) row[i] = at[(int64_t)y * R + i] ^ turn;
        }
        const int same = code_p(c, dec ? 0 : !memcmp(row, row - S, (size_t)R), &q->like[q->was], 5);      // as the row above
        q->was = (q->was << 1 | same) & 3;
        if (!same) bi_row(q->m, q->plain, c, row, R, S, dec);
        else if (dec) memcpy(row, row - S, (size_t)R);
        if (dec && fax) { fx_changes(row, w, now); fx_write(&o, up, now, w, p->kind == PT_AHEAD); }
        else if (dec) for (int i = 0; i < R; i++) at[(int64_t)y * R + i] = row[i] ^ turn;
        int32_t *const x = up; up = now; now = x;
    }
    free(all); free(changes);
    if (!dec) return p->raw;
    if (!fax) return coder_over(c) ? -1 : (int64_t)R * p->h;
    if (!(p->tail & PT_BARE)) { fx_put(&o, 12, 1); fx_put(&o, 12, 1); }
    if (o.have && !(p->tail & PT_LOOSE)) fx_put(&o, 8 - o.have, 0);
    return coder_over(c) || o.n > most ? -1 : o.n;
}
static int64_t pt_code(PtCoder *q, Coder *c, const PtPicture *p, uint8_t *at, int64_t most) { return c->dec ? pt_run(q, c, p, at, most, 1) : pt_run(q, c, p, at, most, 0); }

// Where a picture is and how large, told by the rest of the data, which whoever restores it has by then.
typedef struct { Res r; int64_t from, mark; int skip, w, h, kind; } PtNotes;    // from: where the last one was in the rest; mark: the same, or -1 if there are no 8 bytes before
static void pt_notes(PtNotes *t) { res_init(&t->r); t->from = 0; t->mark = -1; t->skip = t->w = t->h = t->kind = 0; }
// The next place with the same 8 bytes before it, after so many others, or -1. Or if a place is given, how many come before it, or -1.
static int64_t pt_next(const PtNotes *t, const uint8_t *rest, int64_t n, int64_t skip, int64_t place) {
    if (t->mark < 0) return -1;
    int64_t seen = 0;
    const int64_t end = t->from + PT_NEAR < n ? t->from + PT_NEAR : n;
    uint64_t m, v;
    memcpy(&m, rest + t->mark - 8, 8);
    for (int64_t p = t->from + 1 < 8 ? 8 : t->from + 1; p <= end; p++) { memcpy(&v, rest + p - 8, 8); if (v != m) continue; if (place < 0 ? seen == skip : p >= place) return place < 0 ? p : p == place ? seen : -1; seen++; }
    return -1;
}
static int pt_number(PtNotes *t, Coder *c, int ctx, int *last, const int *v, int m, int x) {   // one of the numbers before, or one written out
    int k = 0;
    if (!c->dec) {
        if (*last && *last <= m && v[*last - 1] == x) k = *last;
        else for (int i = m; i > 0; i--) if (v[i - 1] == x) k = i;
    }
    const uint64_t got = res_code(&t->r, c, ctx + *last, (uint64_t)k);
    must(got <= (uint64_t)m);                             // before it becomes an int
    *last = k = (int)got;
    return k ? v[k - 1] : (int)res_code(&t->r, c, ctx + PT_NUMBERS + 1, (uint64_t)x);
}
// The notes of picture i: p->at is its place in the rest here.
static void pt_note(PtNotes *t, Coder *c, PtPicture *p, int64_t i, const uint8_t *rest, int64_t n) {
    enum { WIDE = 0, HIGH = PT_NUMBERS + 2, SKIP = 2 * HIGH, GAP = SKIP + 4, SAME, RAW, KIND };
    int64_t skip = c->dec ? 0 : pt_next(t, rest, n, 0, p->at) + 1;       // 0: the place is written out
    if (skip > PT_SKIPS) skip = 0;
    skip = (int64_t)res_code(&t->r, c, SKIP + (t->skip > 3 ? 3 : t->skip), (uint64_t)skip);
    must(skip >= 0 && skip <= PT_SKIPS);
    t->skip = (int)skip;
    if (skip) { p->at = pt_next(t, rest, n, skip - 1, -1); must(p->at >= 0); }
    else { const uint64_t gap = res_code(&t->r, c, GAP, (uint64_t)(p->at - t->from)); must(gap <= (uint64_t)(n - t->from)); p->at = t->from + (int64_t)gap; }
    t->from = p->at;
    if (p->at >= 8) t->mark = p->at;
    const uint64_t same = res_code(&t->r, c, SAME, (uint64_t)p->same);
    must(same <= (uint64_t)i);
    p->same = (int)same;
    if (same) { p->raw = (int64_t)res_code(&t->r, c, RAW, (uint64_t)p->raw); return; }
    int v[PT_NUMBERS];
    const int m = pt_numbers(rest, p->at, v);
    p->w = pt_number(t, c, WIDE, &t->w, v, m, p->w);
    p->h = pt_number(t, c, HIGH, &t->h, v, m, p->h);
    const uint64_t kind = res_code(&t->r, c, KIND + (t->kind > 1 ? 1 : 0), (uint64_t)(p->kind * 4 + p->tail));
    must(kind < 16 && p->w > 0 && p->w < FX_WIDEST && p->h > 0 && (int64_t)pt_wide(p->w) * p->h <= PT_LARGEST);
    p->kind = (int)kind >> 2; p->tail = (int)kind & 3;
    t->kind = p->kind;
}
