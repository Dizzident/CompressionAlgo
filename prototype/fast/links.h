#pragma once
// Fields that follow from other fields, in records that say how long they are.
//
// A chain of records is found by its lengths alone: each leads to the next. In such a chain a field may say how far away something is that stays
// where it is, so it grows by as much as the place does, or it may start where the thing that the last record tells of ended. A vote over the
// chain finds which, and only the difference from that is stored, mostly 0. A table elsewhere may then list what the records say, sorted: its
// rows differ by just as much as the sorted records do.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { LK_FIELDS = 3, LK_MOST = 6, LK_VOTED = 6, LK_WAYS = 8, LK_CHAINS = 256, LK_ROUNDS = 8 };   // fields of a record and of a row
#ifndef LK_PAYS
#define LK_PAYS 90           // rows have to become so many hundredths by a rough estimate
#endif
#ifndef LK_SEEN
#define LK_SEEN 1024         // records that are asked how their fields follow
#endif
#ifndef LK_NEAR
#define LK_NEAR (1 << 20)      // how far from the chain a table is looked for
#endif
#ifndef LK_LEAST
#define LK_LEAST 32          // records in a chain
#endif
typedef struct { uint8_t way, of, round; } LkField;      // how a field follows: 0 not at all; `of` is the other field, and round the bits to round up to, or 7 to add 1
typedef struct { int64_t at, count, end; int big, step; LkField f[LK_MOST]; int by; int64_t table, rows; uint32_t to, from; } LkChain;

static inline uint32_t lk_get(const uint8_t *p, int big) { uint32_t v; memcpy(&v, p, 4); return big ? __builtin_bswap32(v) : v; }
static inline void lk_put(uint8_t *p, uint32_t v, int big) { if (big) v = __builtin_bswap32(v); memcpy(p, &v, 4); }
static inline int64_t lk_next(const uint8_t *b, int64_t n, int64_t p, int big) {   // where the next record starts, or -1
    if (p + 4 > n) return -1;
    const uint32_t L = lk_get(b + p, big);
    return L >= 4 * LK_FIELDS && L < 1 << 16 && !(L & 3) && p + 4 + (int64_t)L <= n ? p + 4 + L : -1;
}
// Where the record after this one is. With a step, they are rows of so many bytes, and don't say how long they are.
static inline int64_t lk_on(const uint8_t *b, int64_t n, int64_t p, const LkChain *c) { return c->step ? p + 2 * c->step <= n ? p + c->step : -1 : lk_next(b, n, p, c->big); }
static inline int lk_fields(const LkChain *c) { return c->step ? c->step / 4 : LK_FIELDS; }
static inline int lk_first(const LkChain *c) { return c->step ? 0 : 4; }          // where its first field is
static int lk_sound(const uint8_t *b, int64_t n, const LkChain *c) {              // whether so many records lead to each other within the data
    int64_t p = c->at;
    if (c->step) return p + c->count * c->step <= n;
    for (int64_t i = 0; i < c->count && p >= 0; i++) p = lk_next(b, n, p, c->big);
    return p >= 0;
}
// What a field should be. `was` and `now` are the places of the last record and of this one.
static inline uint32_t lk_up(uint32_t v, int round) { return round == 7 ? v + 1 : (v + (1u << round) - 1) & ~((1u << round) - 1); }
static inline uint32_t lk_guess(const uint8_t *b, int64_t was, int64_t now, int k, LkField f, int big) {   // was and now: of the first fields
    const uint32_t v = lk_get(b + was + 4 * k, big), more = (uint32_t)(now - was);
    const uint32_t place = (uint32_t)(now + 4 * k);
    switch (f.way) {
    case 1: return v + more;                             // the way back to something
    case 2: return v - more;                             // the way on to something
    case 3: return lk_up(v - more + place + lk_get(b + was + 4 * f.of, big), f.round) - place;   // on to where the last one ended
    case 4: return lk_up(v + lk_get(b + was + 4 * f.of, big), f.round);          // the same, but as a place
    case 5: return lk_up(lk_get(b + was + 4 * f.of, big), f.round);              // where the last one ended, which it says
    case 6: return lk_get(b + now + 4 * f.of, big);                             // another field of this row, so what is left is a size
    case 7: return v;                                                           // the last one's, so what is left is a step
    }
    return 0;
}
static void lk_vote(const uint8_t *b, LkChain *c) {
    enum { SEEN = LK_SEEN };
    const int first = lk_first(c), fields = lk_fields(c);
    for (int k = 0; k < fields; k++) {
        int64_t best = 0, same = 0, even = 0, asked = 0;
        uint32_t last = 0, step = 0;
        LkField pick = {0, 0, 0};
        for (int64_t i = 0, p = c->at + first; i < c->count && i < SEEN; i++, p = lk_on(b, INT64_MAX, p - first, c) + first) {
            const uint32_t v = lk_get(b + p + 4 * k, c->big);
            if (i) { asked++; same += v == last; even += v - last == step; step = v - last; }
            last = v;
        }
        for (int way = c->step ? 4 : 1; way < LK_VOTED; way++) for (int of = 0; of < (way > 2 ? fields : 1); of++) for (int r = 0; r < (way > 2 ? LK_ROUNDS : 1); r++) {
            if (way > 2 && of == k) continue;
            const LkField f = {(uint8_t)way, (uint8_t)of, (uint8_t)r};
            int64_t p = c->at + first, hits = 0;
            for (int64_t i = 1; i < c->count && i < SEEN; i++) {
                const int64_t was = p;
                p = lk_on(b, INT64_MAX, p - first, c) + first;
                hits += lk_get(b + p + 4 * k, c->big) == lk_guess(b, was, p, k, f, c->big);
                if (i == 64 && hits < 8) break;              // hopeless
            }
            if (hits > best) { best = hits; pick = f; }
        }
        // What stays the same or grows evenly needs no help. In rows, which nothing but this rule tells from other data, it has to hold more often:
        // in real tables it did for 63% to 100%, and in chance finds for 34% to 49%.
        const int holds = best * 100 > asked * (c->step ? 55 : 33) && best * 4 > even * 5;
        c->f[k] = holds && best > 2 * same ? pick : (LkField){0, 0, 0};
    }
    // Where a begin is left out, the end has lost what told its high bytes, so it is stored as a size. And in a column that grows by a few steps
    // that come again and again, the steps are stored.
    if (c->step) {
        int any = 0;
        for (int k = 0; k < fields; k++) any |= c->f[k].way;
        for (int k = 0; k < fields && any; k++) if (!c->f[k].way) {
            for (int j = 0; j < fields; j++) if (c->f[j].way == 5 && c->f[j].of == k) c->f[k] = (LkField){6, (uint8_t)j, 0};
            if (c->f[k].way) continue;
            uint32_t steps[8] = {0}, last = lk_get(b + c->at + 4 * k, c->big);
            int64_t again = 0, still = 0, seen = c->count < SEEN ? c->count : SEEN;
            for (int64_t i = 1; i < seen; i++) {
                const uint32_t v = lk_get(b + c->at + i * c->step + 4 * k, c->big), s = v - last;
                int is = 0;
                for (int j = 0; j < 8; j++) is |= steps[j] == s;
                again += is; still += !s; steps[i & 7] = s; last = v;
            }
            if ((again - still) * 2 > seen) c->f[k] = (LkField){7, 0, 0};
        }
    }
    // Whatever happens to lead to the first record isn't one. So the chain starts with the first record that tells the next one.
    int64_t was = -1, i = 0;
    for (int64_t p = c->at; i < c->count; i++, p = lk_on(b, INT64_MAX, p, c)) {
        int fits = 0;
        if (was >= 0) for (int k = 0; k < fields; k++) if (c->f[k].way && c->f[k].way < LK_VOTED) fits |= lk_get(b + p + first + 4 * k, c->big) == lk_guess(b, was + first, p + first, k, c->f[k], c->big);
        if (fits) break;
        was = p;
    }
    if (i < c->count) { c->at = was; c->count -= i - 1; }
    c->end = c->at;
    for (int64_t x = 0; x < c->count; x++) c->end = lk_on(b, INT64_MAX, c->end, c);
}
// Stores what is left of each field, or brings the fields back. To store, it goes from the last record to the first, since each is told by the one before.
static void lk_chain(uint8_t *b, const LkChain *c, int back) {
    const int first = lk_first(c), fields = lk_fields(c);
    int64_t *const at = got(malloc(sizeof(int64_t) * (size_t)(c->count + 1)));
    for (int64_t i = 0, p = c->at; i < c->count; i++, p = lk_on(b, INT64_MAX, p, c)) at[i] = p + first;
    for (int64_t i = 1; i < c->count; i++) {
        const int64_t x = back ? i : c->count - i;
        // What is told by this row itself comes last in bringing back, and first in storing.
        for (int t = 0; t < 2 * fields; t++) {
            const int k = back ? fields - 1 - t % fields : t % fields;        // all in reverse, also where two of them follow from each other
            if (!c->f[k].way || (c->f[k].way == 6) != (t < fields) != back) continue;
            uint8_t *const p = b + at[x] + 4 * k;
            const uint32_t g = lk_guess(b, at[x - 1], at[x], k, c->f[k], c->big), v = lk_get(p, c->big);
            lk_put(p, back ? v + g : v - g, c->big);
        }
    }
    free(at);
}
// About how many bits rows take, by how often each value comes in each column, either as it is or as the difference to the one above.
static double lk_bits(const uint8_t *b, int64_t rows, int step) {
    double all = 0;
    for (int k = 0; k < step; k++) {
        double least = 0;
        for (int way = 0; way < 2; way++) {
            int32_t count[256] = {0};
            double bits = 0;
            int kinds = 0;
            for (int64_t i = 1; i < rows; i++) count[(uint8_t)(b[i * step + k] - (way ? b[(i - 1) * step + k] : 0))]++;
            for (int v = 0; v < 256; v++) if (count[v]) { bits += count[v] * log2((double)(rows - 1) / count[v]); kinds++; }
            bits += kinds * 5;                               // and each has to be learned
            if (!way || bits < least) least = bits;
        }
        all += least;
    }
    return all;
}
static int lk_pays(const uint8_t *b, const LkChain *c) {
    const int64_t rows = c->count < 4096 ? c->count : 4096;
    LkChain x = *c;
    uint8_t *const t = got(malloc((size_t)(rows * c->step)));
    memcpy(t, b + c->at, (size_t)(rows * c->step));
    x.at = 0; x.count = rows;
    const double before = lk_bits(t, rows, c->step);
    lk_chain(t, &x, 0);
    const double after = lk_bits(t, rows, c->step);
    free(t);
    return after * 100 < before * LK_PAYS;
}
typedef struct { uint32_t to, from; } LkPair;
static int lk_order(const void *x, const void *y) { const LkPair *a = x, *b = y; return a->to != b->to ? a->to < b->to ? -1 : 1 : a->from < b->from ? -1 : a->from > b->from; }
static LkPair *lk_sorted(const uint8_t *b, const LkChain *c, int64_t *m) {      // where each record's thing is, and the record
    LkPair *s = got(malloc(sizeof(LkPair) * (size_t)(c->count + 1)));
    *m = 0;
    for (int64_t i = 0, p = c->at; i < c->count; i++, p = lk_next(b, INT64_MAX, p, c->big))
        if (lk_get(b + p + 4, c->big)) s[(*m)++] = (LkPair){(c->f[c->by].way == 4 ? 0 : (uint32_t)(p + 4 + 4 * c->by)) + lk_get(b + p + 4 + 4 * c->by, c->big), (uint32_t)p};
    qsort(s, (size_t)*m, sizeof *s, lk_order);
    return s;
}
static int64_t lk_after(const LkPair *s, int64_t m, uint32_t to) {               // the first that is further on, or m
    int64_t low = 0, high = m;
    while (low < high) { const int64_t mid = (low + high) / 2; if (s[mid].to <= to) low = mid + 1; else high = mid; }
    return low;
}
// Each row is told by the one before: it lists the thing that comes next. Going back to front to store, as above.
static void lk_table(uint8_t *b, const LkChain *c, int back) {
    int64_t m; LkPair *const s = lk_sorted(b, c, &m);
    for (int64_t i = 1; i < c->rows; i++) {
        const int64_t x = back ? i : c->rows - i;
        uint8_t *const p = b + c->table + 8 * x;
        const int64_t at = lk_after(s, m, lk_get(p - 8, c->big) + c->to);
        if (at == m) continue;
        const uint32_t g = s[at].to - c->to, h = s[at].from - c->from, u = lk_get(p, c->big), v = lk_get(p + 4, c->big);
        lk_put(p, back ? u + g : u - g, c->big); lk_put(p + 4, back ? v + h : v - h, c->big);
    }
    free(s);
}
// Rows of a fixed size of which each begins where the last one ended, as told by an end or by a size: it is asked at one place in each KB.
static inline int lk_begins(const uint8_t *b, int64_t p, int step, int of, int size, int big) {
    const uint32_t v = lk_get(b + p, big), end = lk_get(b + p + of, big) + (size ? v : 0), w = lk_get(b + p + step, big);
    return w - end < 64 && w > v && end != v;
}
static int lk_rows(const uint8_t *b, int64_t n, int big, LkChain *c, int many) {
    enum { EACH = 1024, ROWS = 64 };
    static const uint8_t steps[] = {8, 12, 16, 24};
    const int before = many;                                // those that lead to each other are kept apart: what lies across them is dropped later
    for (int64_t from = 0; from + 2 * EACH <= n; from += EACH) {
        int in = 0;
        for (int i = before; i < many; i++) in |= c[i].step && c[i].at <= from && from + 2 * EACH <= c[i].at + c[i].count * c[i].step && c[i].step < 16;
        if (in) continue;
        for (int t = 0; t < 4; t++) for (int64_t p = from + 24; p < from + 24 + steps[t]; p += 4) {
        const int step = steps[t];
        const uint32_t v = lk_get(b + p, big), w = lk_get(b + p + step, big);
        if (w <= v || w - v > 1u << 24) continue;
        for (int of = 4 - step; of < step; of += 4) for (int size = 0; size < 2; size++) {
            if (!of || !lk_begins(b, p, step, of, size, big)) continue;
            int64_t low = p, high = p;
            const int64_t least = of < 0 ? -of : 0, most = n - 2 * step;
            int k = 1, uneven = 0;
            for (; k < 8 && lk_begins(b, p + k * step, step, of, size, big); k++) uneven += lk_get(b + p + (k + 1) * step, big) - lk_get(b + p + k * step, big) != w - v;
            if (k < 8 || !uneven) continue;                  // what grows evenly is no news
            for (int64_t q = p, miss = 0; q <= most && miss < 4; q += step) if (lk_begins(b, q, step, of, size, big)) { high = q + step; miss = 0; } else miss++;
            for (int64_t q = p - step, miss = 0; q >= least && miss < 4; q -= step) if (lk_begins(b, q, step, of, size, big)) { low = q; miss = 0; } else miss++;
            const int64_t at = low - least, count = (high - low) / step + 1;
            if (count < ROWS) continue;
            // Of those that lie across each other, the one with the most rows stays: every other row may fit by chance.
            int i = before;
            while (i < many && !(at < c[i].at + c[i].count * c[i].step && c[i].at < at + count * step)) i++;
            if (i < many ? count > c[i].count : many < LK_CHAINS) { c[i] = (LkChain){.at = at, .count = count, .big = big, .step = step}; many += i == many; }
        }
    }
    }
    return many;
}
// The longest chain to each end. Counted from the end of the data to the start, each word needs only what is known of the one that it leads to, at
// most 64 KB further on. (From the start, any word that happens to lead into the middle of a chain would hide its first half.)
static int lk_find(const uint8_t *b, int64_t n, LkChain *c) {
    enum { RING = 1 << 15 };
    typedef struct { int32_t count, id; } Known;
    const size_t size = sizeof(Known) * (size_t)(n / 4 + 1 < RING ? n / 4 + 1 : RING);
    Known *const ring = got(malloc(size));
    int many = 0;
    for (int big = 0; big < 2; big++) {
        const int first = many;
        memset(ring, 0, size);
        for (int64_t p = (n & ~3ll) - 4; p >= 0; p -= 4) {
            const int64_t q = lk_next(b, n, p, big);
            Known *const k = &ring[p >> 2 & (RING - 1)];
            if (q < 0 || q + 4 > n) { *k = (Known){0, -1}; continue; }
            *k = ring[q >> 2 & (RING - 1)];
            if (++k->count < LK_LEAST) continue;
            if (k->count == LK_LEAST) { if (many == LK_CHAINS) { k->count--; continue; } k->id = many; c[many++] = (LkChain){.big = big}; }
            if (k->count > c[k->id].count) { c[k->id].count = k->count; c[k->id].at = p; }
        }
        many = lk_rows(b, n, big, c, many);
        int kept = first;
        for (int i = first; i < many; i++) {
            lk_vote(b, &c[i]);
            int any = 0;
            for (int k = 0; k < lk_fields(&c[i]); k++) any += c[i].f[k].way > 0;
            if (any && c[i].step && !lk_pays(b, &c[i])) any = 0;
            for (int j = 0; j < kept; j++) if (c[i].at < c[j].end && c[j].at < c[i].end) any = 0;       // one that lies across another
            if (any) c[kept++] = c[i];
        }
        many = kept;
    }
    free(ring);
    for (int i = 0; i < many; i++) for (int k = 0; k < LK_FIELDS && !c[i].rows && !c[i].step; k++) if (c[i].f[k].way != 1) {
        int64_t m; c[i].by = k; LkPair *const s = lk_sorted(b, &c[i], &m);
        const int64_t near = LK_NEAR + 8 * m, lo = c[i].at > near ? (c[i].at - near + 3) & ~3ll : 0, hi = c[i].end + near < n ? c[i].end + near : n;
        if (m >= 16) {
            // Two rows of the table are looked for that differ as two records do that follow each other, at three places of the sorted list.
            uint32_t d[3], e[3];
            int64_t a[3];
            for (int t = 0; t < 3; t++) { a[t] = m * t / 3; d[t] = s[a[t] + 1].to - s[a[t]].to; e[t] = s[a[t] + 1].from - s[a[t]].from; }
            for (int64_t q = lo; q + 16 <= hi && !c[i].rows; q += 4) {
                const uint32_t u = lk_get(b + q + 8, c[i].big) - lk_get(b + q, c[i].big), v = lk_get(b + q + 12, c[i].big) - lk_get(b + q + 4, c[i].big);
                for (int t = 0; t < 3; t++) if (u == d[t] && v == e[t] && u) {
                    LkChain x = c[i];
                    x.to = s[a[t]].to - lk_get(b + q, x.big); x.from = s[a[t]].from - lk_get(b + q + 4, x.big);
                    #define ROW(r) ((at = lk_after(s, m, lk_get(b + (r) - 8, x.big) + x.to)) < m && lk_get(b + (r), x.big) == s[at].to - x.to && lk_get(b + (r) + 4, x.big) == s[at].from - x.from)
                    int64_t at, first = q, last = q + 8, best = 0, score = 0;
                    for (int64_t r = q; r >= 8 && score > best - 16; r -= 8) { score += ROW(r) ? 1 : -1; if (score > best) { best = score; first = r - 8; } }
                    int64_t all = best;
                    best = score = 0;
                    for (int64_t r = q + 8; r + 8 <= n && score > best - 16; r += 8) { score += ROW(r) ? 1 : -1; if (score > best) { best = score; last = r; } }
                    #undef ROW
                    int over = all + best < 16;
                    x.table = first; x.rows = (last - first) / 8 + 1;
                    for (int j = 0; j < many; j++) over |= first < c[j].end && c[j].at < last + 8;
                    for (int j = 0; j < many; j++) over |= c[j].rows && first < c[j].table + 8 * c[j].rows && c[j].table < last + 8;
                    if (!over) { c[i] = x; break; }
                }
            }
        }
        free(s);
    }
    return many;
}
