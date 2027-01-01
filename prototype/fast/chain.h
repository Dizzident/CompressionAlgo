// Chains of records that say how long they are. Many files are written record after record: a few
// bytes, the length, the fields. Nothing here knows such a format. The layout is the one whose
// lengths lead from record to record through all the data; the fields are read off the records:
// strings with their length before them, runs of bytes that take few values together (stored as an
// index into those), columns that another column decides (dropped), whole numbers that lie on the
// multiples of a hidden step (stored as which multiple), and bytes, each coded in its column.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "dc.h"

#define CH_FIELDS 96
#define CH_COLS 512
typedef struct { int p, w, be, a; } ChLayout;         // bytes before the length, its width and order, what records are padded to
typedef struct { uint8_t str, cnt; } ChField;         // a string, or cnt bytes
typedef struct {
    ChLayout l;
    int nf, K;                                        // the length is where the fields end, less K
    ChField f[CH_FIELDS];
    uint8_t skip[256];                                // by first byte: bytes that this kind lacks after the length
} ChGram;

static inline int64_t ch_len(const uint8_t *r, const ChLayout *l) {
    int64_t v = 0;
    for (int i = 0; i < l->w; i++) v |= (int64_t)r[l->p + i] << 8 * (l->be ? l->w - 1 - i : i);
    return v;
}
static inline int64_t ch_total(int64_t len, const ChLayout *l) { return (l->p + l->w + len + l->a - 1) / l->a * l->a; }

// The layout, if one leads through the data from its start; at[] gets where the records begin.
static int64_t ch_find(const uint8_t *in, int64_t n, ChLayout *best, int64_t **at) {
    static const int as[] = {1, 2, 4, 8};
    int64_t most = 0;
    for (int p = 1; p <= 4; p++) for (int w = 1; w <= 3; w++) for (int be = 0; be < (w > 1 ? 2 : 1); be++) for (int ai = 0; ai < 4; ai++) {
        const ChLayout l = {p, w, be, as[ai]};
        int64_t i = 0, k = 0, tag[256] = {0}, top = 0, bare = 0;
        while (i + p + w <= n) {
            const int64_t len = ch_len(in + i, &l), t = ch_total(len, &l);
            if (i + t > n) break;
            bare += len < 2;
            if (bare * 10 > k + 20) break;
            const int64_t c = ++tag[in[i]];
            top = c > top ? c : top;
            i += t;
            // a false layout wanders: its first bytes are of all kinds
            if (++k >= 16 && top * (k < 128 ? 5 : 10) < k * 2) break;
        }
        if (k >= 256 && i >= n - n / 20 && top * 5 >= k * 2 && k > most) { most = k; *best = l; }   // (a false one may end in one huge record)
    }
    if (!most) return 0;
    int64_t k = 0, room = 1024;
    *at = malloc(sizeof(int64_t) * room);
    for (int64_t i = 0; i + best->p + best->w <= n;) {
        const int64_t len = ch_len(in + i, best), t = ch_total(len, best);
        if (i + t > n) break;
        if (k + 2 >= room) *at = realloc(*at, sizeof(int64_t) * (room *= 2));
        (*at)[k++] = i; (*at)[k] = i + t;
        i += t;
    }
    return k;
}

static inline int ch_text(int b) { return b >= 32 && b < 127; }

#define CH_WINS 0.93                                     // times the guess: what this has to stay below
enum { CH_LONGEST = 4000 };                           // the bytes of a record
// Where the strings of a record begin, or 0 if it is not built like the others. Positions count the
// bytes that its kind lacks; v is the record with those put in as zeros.
static int ch_parse(const ChGram *g, const uint8_t *r, int64_t total, uint8_t *v, int *pos, int *endp) {
    const int h = g->l.p + g->l.w, d = g->skip[r[0]];
    if (total > CH_LONGEST) return 0;
    memcpy(v, r, h); memset(v + h, 0, d); memcpy(v + h + d, r + h, total - h);
    total += d;
    int c = h;
    for (int i = 0; i < g->nf; i++) {
        if (c >= total) return 0;
        pos[i] = c;
        c += g->f[i].str ? 1 + v[c] : g->f[i].cnt;
    }
    if (c > total || c < h + d || c < g->K || c - g->K != ch_len(r, &g->l)) return 0;
    for (int64_t i = c; i < total; i++) if (v[i]) return 0;
    *endp = c;
    return ch_total(c - g->K, &g->l) == total - d;
}

// Learns the fields from the records of the most common first byte, then what the other kinds lack.
static int ch_learn(const uint8_t *in, const int64_t *at, int64_t nr, ChGram *g) {
    int64_t kind[256] = {0};
    int main_ = 0;
    const int h = g->l.p + g->l.w;
    for (int64_t i = 0; i < nr; i++) kind[in[at[i]]]++;
    for (int b = 1; b < 256; b++) if (kind[b] > kind[main_]) main_ = b;
    int64_t m = 0, *rec = malloc(sizeof(int64_t) * 2048), step = kind[main_] / 2000 + 1, seen = 0;
    int *cur = malloc(sizeof(int) * 2048), *end = malloc(sizeof(int) * 2048);
    for (int64_t i = 0; i < nr && m < 2048; i++) if (in[at[i]] == main_ && seen++ % step == 0) { rec[m] = at[i]; cur[m] = h; end[m] = (int)(at[i + 1] - at[i]); m++; }
    g->nf = 0;
    int ok = 0;
    for (int fixed = 0;;) {
        int64_t live = 0, str = 0, over = 0, vary = 0;
        for (int64_t i = 0; i < m; i++) {
            const int rest = end[i] - cur[i];
            if (rest < 0) continue;
            live++;
            int zero = rest < g->l.a;
            for (int j = 0; j < rest && zero; j++) zero = !in[rec[i] + cur[i] + j];
            over += zero;
            if (rest < 1) continue;
            const uint8_t *q = in + rec[i] + cur[i];
            int good = q[0] && q[0] < rest;
            for (int j = 1; j <= q[0] && good; j++) good = ch_text(q[j]);
            str += good;
            vary += q[0] != in[rec[0] + cur[0]];
        }
        if (over * 10 >= m * 8) { ok = 1; if (fixed) g->f[g->nf++] = (ChField){0, (uint8_t)fixed}; break; }
        if (live * 10 < m * 8 || g->nf + 2 >= CH_FIELDS) break;
        const int is = str * 100 >= live * 90 && vary * 20 > live;
        if (is || fixed == 250) { if (fixed) g->f[g->nf++] = (ChField){0, (uint8_t)fixed}; fixed = 0; }
        if (is) g->f[g->nf++] = (ChField){1, 0}; else fixed++;
        for (int64_t i = 0; i < m; i++) cur[i] += is && cur[i] < end[i] ? 1 + in[rec[i] + cur[i]] : 1;
    }
    if (ok) {   // the length against where the fields end
        int64_t c[64] = {0};
        for (int64_t i = 0; i < m; i++) { const int64_t d = cur[i] - ch_len(in + rec[i], &g->l); if (d >= 0 && d < 64) c[d]++; }
        g->K = 0;
        for (int d = 1; d < 64; d++) if (c[d] > c[g->K]) g->K = d;
        // the bytes near the front, by kind; a kind that lacks some fits when they are put in
        static __thread uint16_t hist[24][256], other[28][256];
        memset(hist, 0, sizeof hist); memset(g->skip, 0, 256);
        for (int64_t i = 0; i < m; i++) for (int j = 0; j < 24 && h + j < end[i]; j++) hist[j][in[rec[i] + h + j]]++;
        for (int b = 0; b < 256; b++) if (b != main_ && kind[b] >= 16) {
            memset(other, 0, sizeof other);
            int64_t k = 0;
            for (int64_t i = 0; i < nr && k < 2048; i++) if (in[at[i]] == b) { k++; for (int j = 0; j < 24 && h + j < at[i + 1] - at[i]; j++) other[j][in[at[i] + h + j]]++; }
            double top = -1;
            int fitting = 0;
            uint8_t *v = malloc(8192);
            for (int d = 0; d < 4; d++) {
                // first of all the records must be built so; then the bytes should look the same
                double s = 0;
                int pos[CH_FIELDS], e, built = 0, tried = 0;
                g->skip[b] = (uint8_t)d;
                for (int64_t i = 0; i < nr && tried < 64; i++) if (in[at[i]] == b) { tried++; built += ch_parse(g, in + at[i], at[i + 1] - at[i], v, pos, &e); }
                s = 100 * built;
                for (int j = 4; j < 20; j++) for (int v = 0; v < 256; v++) { const double x = (double)hist[j][v] / m, y = (double)other[j - d][v] / k; s += x < y ? x : y; }
                if (s > top + 1e-9) { top = s; fitting = d; }
            }
            g->skip[b] = (uint8_t)fitting;
            free(v);
        }
    }
    free(rec); free(cur); free(end);
    return ok;
}

// ---- a column of bytes, each in the contexts of the one before, the one to its left, and the one a
// period of rows before; or, where that says more, in the contexts of the column that explains most of the others (key)
#ifndef CH_HELP
#define CH_HELP 52
#define CH_LEAST 256
#endif
#ifndef CH_SURE
#define CH_SURE 6
#endif
typedef struct { Ctr o0[65536], b[65536], d[65536], e[65536], h[256], hb[1024], hd[4096]; float w[256 * 5], hw[16 * 5]; uint8_t last[65536], sure[65536]; } ChPredictor;
static __attribute__((always_inline)) inline void ch_column_way(ChPredictor *m, Coder *coder, uint8_t *x, const uint8_t *left, const uint8_t *left2, const uint8_t *side, const uint8_t *key, int lag, int64_t n, const int dec) {
    Coder local = *coder, *const c = &local;          // in registers
    local.dec = dec;
    int64_t cnt[256] = {0}, dif[256] = {0};
    int raw = 0;
    if (!dec) {
        double H = 0, D = 0;
        for (int64_t i = 0; i < n; i++) { cnt[x[i]]++; dif[(uint8_t)(x[i] - (i ? x[i - 1] : 0))]++; }
        for (int v = 0; v < 256; v++) { if (cnt[v]) H -= cnt[v] * log2((double)cnt[v] / n); if (dif[v]) D -= dif[v] * log2((double)dif[v] / n); }
        raw = H > 7.9 * n && D > 7.9 * n;
    }
    raw = code(c, raw, 2048);
    if (raw) { for (int64_t i = 0; i < n; i++) { if (!(i & 1023)) must(!coder_over(c)); int v = 0; for (int b = 7; b >= 0; b--) v |= code(c, x[i] >> b & 1, 2048) << b; x[i] = (uint8_t)v; } *coder = local; return; }
    for (int i = 0; i < 65536; i++) m->o0[i] = m->b[i] = m->d[i] = m->e[i] = CTR_INIT;
    for (int i = 0; i < 256 * 5; i++) m->w[i] = i % 5 == 4 ? 0 : 0.25f;
    // what followed the last time, and how often it did: where that is likely, one decision may do for the byte
    memset(m->last, 0, sizeof m->last); memset(m->sure, 0, sizeof m->sure);
    for (int i = 0; i < 256; i++) m->h[i] = CTR_INIT;
    for (int i = 0; i < 1024; i++) m->hb[i] = CTR_INIT;
    for (int i = 0; i < 4096; i++) m->hd[i] = CTR_INIT;
    for (int i = 0; i < 80; i++) m->hw[i] = i % 5 == 4 ? 0 : 0.25f;
    uint32_t past = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!(i & 1023)) must(!coder_over(c));
        const int prev = i ? x[i - 1] : 0, l = left ? left[i] : 0, s = side ? side[i] : 0, back = lag && i >= lag ? x[i - lag] : 0;
        const uint32_t hb = (uint32_t)prev << 8, hd = (uint32_t)(l << 8), he = dc_h((uint32_t)(prev | l << 8 | back << 16), (uint32_t)s);
        if (key) {
            const uint32_t k = key[i], p2 = (uint32_t)prev << 8 | (i > 1 ? x[i - 2] : 0), h1 = dc_h(k | (uint32_t)l << 8, 1), h2 = dc_h((uint32_t)(prev | l << 8), left2 ? 2u + left2[i] : 1), h3 = dc_h(k | p2 << 8, (uint32_t)l);
            uint8_t *last = &m->last[h1 >> 16], *sure = &m->sure[h1 >> 16];
            const int e = *sure;
            if (e >= CH_SURE) {
                const int yes = dc_bit(c, x[i] == *last, &m->h[e], &m->hb[(past & 63) << 4 | (e & 15)], &m->hd[k << 4 | (e & 15)], &m->e[(h3 + 0x51ED27u) >> 16], &m->hw[(e & 15) * 5]);
                past = past << 1 | (uint32_t)yes;
                if (yes) { x[i] = *last; *sure += *sure < 15; continue; }
            }
            uint32_t r = 1;
            for (int b = 7; b >= 0; b--) {
                const uint32_t q = r * 0x9E3779B1u;
                r = r << 1 | (uint32_t)dc_bit(c, x[i] >> b & 1, &m->o0[k << 8 | r], &m->b[(h1 + q) >> 16], &m->d[(h2 + q) >> 16], &m->e[(h3 + q) >> 16], &m->w[r * 5]);
            }
            x[i] = (uint8_t)r;
            if (*last == x[i]) *sure += *sure < 15; else { *last = x[i]; *sure = 1; }
            continue;
        }
        uint8_t *last = &m->last[he >> 16], *sure = &m->sure[he >> 16];
        if (*sure >= CH_SURE) {
            const int e = *sure;
            const int yes = dc_bit(c, x[i] == *last, &m->h[e], &m->hb[(past & 63) << 4 | (e & 15)], &m->hd[(uint32_t)l << 4 | (e & 15)], &m->e[(he + 0x51ED27u) >> 16], &m->hw[(e & 15) * 5]);
            past = past << 1 | (uint32_t)yes;
            if (yes) { x[i] = *last; *sure += *sure < 15; continue; }
        }
        int r = 1;
        for (int b = 7; b >= 0; b--)
            r = r << 1 | dc_bit(c, x[i] >> b & 1, &m->o0[r], &m->b[hb | r], &m->d[hd | r], &m->e[(he + r * 0x9E3779B1u) >> 16], &m->w[r * 5]);
        x[i] = (uint8_t)r;
        if (*last == x[i]) *sure += *sure < 15; else { *last = x[i]; *sure = 1; }
    }
    *coder = local;
}
static void ch_column(ChPredictor *m, Coder *c, uint8_t *x, const uint8_t *left, const uint8_t *left2, const uint8_t *side, const uint8_t *key, int lag, int64_t n) {
    if (c->dec) ch_column_way(m, c, x, left, left2, side, key, lag, n, 1); else ch_column_way(m, c, x, left, left2, side, key, lag, n, 0);
}

// ---- few values: the rows' values as indexes. Keys are spans of bytes in a table of rows.
typedef struct { const uint8_t *p; int n; } ChSpan;
static int ch_index(const ChSpan *s, int64_t n, uint8_t *ix, ChSpan *words) {   // returns how many, or 0 if over 255
    int16_t slot[1024];
    memset(slot, -1, sizeof slot);
    int m = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t h = (uint32_t)s[i].n;
        for (int j = 0; j < s[i].n; j++) h = (h ^ s[i].p[j]) * 0x01000193u;
        h = (h ^ h >> 15) & 1023;
        for (;; h = (h + 1) & 1023) {
            const int k = slot[h];
            if (k < 0) { if (m == 255) return 0; words[m] = s[i]; slot[h] = (int16_t)m; ix[i] = (uint8_t)m++; break; }
            if (words[k].n == s[i].n && !memcmp(words[k].p, s[i].p, s[i].n)) { ix[i] = (uint8_t)k; break; }
        }
    }
    return m;
}

// ---- a hidden step: v = floor(k c + b) for whole k, but for a few that are off by a little
typedef struct { int64_t c, b; } ChStep;                 // times 2^24
static inline int64_t ch_at(const ChStep *s, int64_t k) { return (int64_t)(((__int128)k * s->c + s->b) >> 24); }
static int ch_cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static int ch_step(const int64_t *v, int64_t n, ChStep *out, int32_t *k, int8_t *e) {
    if (n < 256) return 0;
    double *x = malloc(sizeof(double) * n), *g = malloc(sizeof(double) * n), c = 0, b = 0;
    int ok = 0;
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++) x[i] = (double)v[i];
    qsort(x, n, sizeof *x, ch_cmp);
    const double lo = x[0];
    for (int64_t i = 0; i < n; i++) x[i] -= lo;
    for (int64_t i = 1; i < n; i++) if (x[i] > x[i - 1]) g[m++] = x[i] - x[i - 1];
    if (m > 64) {
        qsort(g, m, sizeof *g, ch_cmp);
        c = g[m / 200];
        if (c >= 8) {
            // a line through the smallest values first, then more, so that no multiple is miscounted
            double lim = fmax(8 * c, x[32]);
            for (;;) {
                for (int it = 0; it < 4; it++) {
                    double s = 0, sk = 0, skk = 0, sx = 0, skx = 0;
                    for (int64_t i = 0; i < n && x[i] <= lim; i++) { const double q = rint((x[i] - b) / c); s++; sk += q; skk += q * q; sx += x[i]; skx += q * x[i]; }
                    const double det = s * skk - sk * sk;
                    if (det <= 0) break;
                    c = (s * skx - sk * sx) / det; b = (sx - c * sk) / s;
                }
                if (lim >= x[n - 1] || c < 4) break;
                lim *= 4;
            }
            // then the c for which the rest spans the least, which must be the rounding alone
            double wide = 1e9, sq = 0;
            for (int64_t i = 0; i < n; i++) { const double d = x[i] - b - c * rint((x[i] - b) / c); sq += d * d; }
            const int fits = sq < 4.0 * n;
            for (double span = c * 3e-6; span > 1e-7 && c >= 4 && fits; span /= 3) {
                double bc = c;
                for (int j = -6; j <= 6; j++) {
                    const double cc = c + span * j / 6;
                    int64_t q = 0;
                    for (int64_t i = 0; i < n; i += 1 + n / 1024) g[q++] = x[i] - cc * rint((x[i] - b) / c);
                    qsort(g, q, sizeof *g, ch_cmp);
                    const double l = g[q / 500], h = g[q - 1 - q / 500];
                    if (h - l < wide) { wide = h - l; bc = cc; b = (l + h) / 2; }
                }
                c = bc;
            }
            if (wide < 1.2) {
                out->c = llrint(c * 16777216); out->b = llrint((b + lo + 0.5) * 16777216);
                int64_t off = 0;
                ok = 1;
                for (int64_t i = 0; i < n && ok; i++) {
                    const double q = rint(((double)v[i] - lo - b) / c);
                    k[i] = (int32_t)q;
                    const int64_t d = q >= 0 && q < 16777216 ? v[i] - ch_at(out, k[i]) : 1000;
                    ok = d > -100 && d < 100;
                    e[i] = (int8_t)d; off += d != 0;
                }
                ok = ok && off * 20 < n;
            }
        }
    }
    free(x); free(g);
    return ok;
}

// ---- the whole
enum { CH_RAW, CH_DICT, CH_DROP, CH_STEP, CH_STR };
typedef struct { uint8_t type; int8_t field; uint8_t off, len, src; int m; } ChCol;    // field -1: the bytes before the length
typedef struct {
    ChCol c[CH_COLS];
    int nc;
    ChSpan words[CH_COLS][255];
    uint8_t map[CH_COLS][256];
    ChStep step[CH_COLS];
    uint8_t *x[CH_COLS];                              // the rows' bytes: 1 a row, or 4 for a step
} ChTable;
static void ch_free(ChTable *t) { for (int i = 0; i < t->nc; i++) free(t->x[i]); free(t); }
static inline int ch_wide(int type) { return type == CH_STEP ? 4 : type == CH_RAW || type == CH_DICT ? 1 : 0; }

// Is column j needed to know where a record ends? Those of strings are, and those that decide one.
static int ch_early(const ChTable *t, const ChGram *g, int j) {
    if (t->c[j].field >= 0 && g->f[t->c[j].field].str) return 1;
    for (int i = j + 1; i < t->nc; i++) if (t->c[i].type == CH_DROP && t->c[i].src == j && t->c[i].field >= 0 && g->f[t->c[i].field].str) return 1;
    return 0;
}
static float CH_LOG[(1 << 14) + 2];
static pthread_once_t ch_once = PTHREAD_ONCE_INIT;
static void ch_logs(void) { for (int i = 1; i < (1 << 14) + 2; i++) CH_LOG[i] = (float)log2(i); }
// About how many bits the n values of x take, if each depends on the values of a and b beside it: 6 for each new pair.
static double ch_cost(const uint8_t *x, const uint8_t *a, const uint8_t *b, int64_t n, uint32_t *all, uint32_t *one) {
    const int b1 = ilog2u((uint64_t)n) + 1, sh = 32 - (b1 > 16 ? 16 : b1);   // two to four slots for each
    memset(all, 0, sizeof *all << (32 - sh)); memset(one, 0, sizeof *one << (32 - sh));
    float bits = 0;
    for (int64_t i = 1; i < n; i++) {
        const uint32_t h = dc_h((uint32_t)a[i] | (uint32_t)(b ? b[i] : 0) << 8, 3);
        uint32_t *p = &all[h >> sh], *q = &one[(h + x[i] * 0x9E3779B1u) >> sh];
        bits += *q ? CH_LOG[*p + 1] - CH_LOG[*q] : 6;
        ++*p; ++*q;
    }
    return bits;
}
// The column that says most about the others, or -1. with[j * 4 + k] gets, for byte k of a column j that it helps, 1 + the
// column to look at beside it: of those coded before j, the one that then says most.
enum { CH_KEYED = 64, CH_LOOK = 1 << 14, CH_NEAR = 5 };   // the most columns and rows that this is worked out for, and how many partners
static int ch_key(const ChTable *t, const ChGram *g, int64_t m, uint8_t *with) {
    if (t->nc > CH_KEYED) return -1;
    const int64_t most_n = (1 << 21) / (t->nc * t->nc) < CH_LOOK ? (1 << 21) / (t->nc * t->nc) : CH_LOOK, n = m - 1 < most_n ? m - 1 : most_n, from = 1 + (m - 1 - n) / 2;   // x[from - 1] is there
    pthread_once(&ch_once, ch_logs);
    uint32_t *all = malloc(131072 * sizeof *all), *one = all + 65536;
    const double noise = 4.0 * (double)n;             // no key, and no search for partners: only a key may explain it
    double alone[CH_KEYED * 4], first[CH_KEYED * 4], most = 0;   // with the column to the left if that helps, and without
    const uint8_t *left = NULL;
    int key = -1;
    for (int j = 0; j < t->nc; j++) for (int k = 0; k < ch_wide(t->c[j].type); k++) {
        const uint8_t *x = t->x[j] + k * m + from;
        alone[j * 4 + k] = first[j * 4 + k] = ch_cost(x, x - 1, NULL, n, all, one);
        if (left) alone[j * 4 + k] = fmin(alone[j * 4 + k], ch_cost(x, x - 1, left, n, all, one));
        most += alone[j * 4 + k] / 32;                // a key has to save so much
        left = x;
    }
    for (int q = 0; q < t->nc; q++) {
        if (ch_wide(t->c[q].type) != 1 || alone[q * 4] > noise) continue;
        const uint8_t *y = t->x[q] + from;
        // it goes first, without the column to its left
        double gain = ch_early(t, g, q) ? 0 : alone[q * 4] - first[q * 4];
        left = NULL;
        for (int j = 0; j < t->nc; j++) for (int k = 0; k < ch_wide(t->c[j].type) && j != q; k++) {
            const uint8_t *x = t->x[j] + k * m + from;
            const double a = alone[j * 4 + k];
            if (ch_early(t, g, j)) { left = x; continue; }
            double d = a - ch_cost(x, y, a > noise ? NULL : left, n, all, one);
            for (int l = j - 1; a <= noise && l >= 0 && l >= j - CH_NEAR; l--) if (l != q && ch_wide(t->c[l].type) == 1 && alone[l * 4] <= noise && t->x[l] + from != left) d = fmax(d, a - ch_cost(x, y, t->x[l] + from, n, all, one));
            if (d > a / 16 + 256) gain += d;
            left = x;
        }
        if (gain > most) { most = gain; key = q; }
    }
    for (int j = 0; j < t->nc && key >= 0; j++) for (int k = 0; k < ch_wide(t->c[j].type) && j != key && !ch_early(t, g, j); k++) {
        const uint8_t *x = t->x[j] + k * m + from;
        double least = alone[j * 4 + k] * CH_HELP / 64 - CH_LEAST;
        for (int l = 0; l < t->nc; l++) {
            if (ch_wide(t->c[l].type) != 1 || l >= j && l != key && !ch_early(t, g, l) || alone[l * 4] > noise) continue;
            if (alone[j * 4 + k] > noise && l != key) continue;
            const double d = ch_cost(x, t->x[key] + from, t->x[l] + from, n, all, one);
            if (d < least) { least = d; with[j * 4 + k] = (uint8_t)(l + 1); }
        }
    }
    free(all);
    return key;
}

static __thread int64_t ch_most = INT64_MAX;             // the packer gives up on the columns once they take more, since that has lost then
// Codes the columns of a pass: first those that strings need, then the others, and of those the key first.
static void ch_pass(ChTable *t, const ChGram *g, ChPredictor *M, Coder *c, int pass, const uint8_t *end8, int lag, int64_t m) {
    const uint8_t *left = NULL;
    uint8_t with[CH_COLS * 4] = {0};
    int key = -1;
    if (pass) {
        if (!c->dec) key = ch_key(t, g, m, with);
        int w = 0;
        for (int b = 7; b >= 0; b--) w = w << 1 | code(c, (key + 1) >> b & 1, 2048);
        key = w - 1;
        if (key >= t->nc || key >= 0 && ch_wide(t->c[key].type) != 1) key = -1;
    }
    for (int s = 0; s <= t->nc; s++) {
        const int j = s ? s - 1 : key;                // the key, then all but it
        if (j < 0 || s && j == key || ch_early(t, g, j) == pass) continue;
        for (int k = 0; k < ch_wide(t->c[j].type); k++) {
            if (!c->dec && c->o > ch_most) return;
            int by = 0;
            if (key >= 0 && s) for (int b = 7; b >= 0; b--) by = by << 1 | code(c, with[j * 4 + k] >> b & 1, 2048);
            if (by > t->nc || by && ch_wide(t->c[by - 1].type) != 1) by = 0;
            ch_column(M, c, t->x[j] + k * m, by ? t->x[by - 1] : left, by ? left : NULL, pass ? end8 : NULL, by ? t->x[key] : NULL, pass ? lag : 0, m);
            left = t->x[j] + k * m;
        }
    }
}

// Codes all columns, the early ones first.
static void ch_columns(ChTable *t, const ChGram *g, Coder *c, uint8_t *end8, int64_t m, int *lagp) {
    ChPredictor *M = got(malloc(sizeof *M));
    for (int pass = 0; pass < 2; pass++) {
        if (pass && !c->dec) {                        // the rows look most like those how far before?
            // Judged where the row before is no help. Coarsely for all, then again for the best few.
            enum { FEW = 8 };
            int best[FEW] = {0}, nb = 0;
            float rate[FEW], top = -1;
            *lagp = 0;
            int32_t *const place = got(malloc(sizeof *place * (size_t)t->nc * 2050));        // of each column, the places looked at where a row differs from the one before, the last ones first
            int many[CH_COLS];
            for (int round = 0; round < 2; round++) {
                const int64_t step = 1 + m / (round ? 2048 : 256);
                for (int j = 0; j < t->nc; j++) {
                    many[j] = 0;
                    if (t->c[j].type == CH_RAW || t->c[j].type == CH_DICT) for (int64_t i = m - 1; i > 0; i -= step) if (t->x[j][i] != t->x[j][i - 1]) place[j * 2050 + many[j]++] = (int32_t)i;
                }
                for (int q = 0, lag; q < (round ? nb : 1022); q++) {
                    lag = round ? best[q] : q + 2;
                    if (lag >= m / 4) break;
                    int64_t s = 0, all = 0;
                    for (int j = 0; j < t->nc; j++) {
                        const int32_t *const at = place + j * 2050;
                        const uint8_t *const x = t->x[j];
                        int k = 0;
                        for (; k < many[j] && at[k] >= lag; k++) s += x[at[k]] == x[at[k] - lag];
                        all += k;
                    }
                    const float v = (float)s / (float)(all + 1);
                    if (round) { if (v > top + 0.05f * (1 - top) || !*lagp) { top = v; *lagp = lag; } continue; }
                    int p = nb < FEW ? nb++ : FEW;
                    if (p == FEW) { if (v <= rate[FEW - 1]) continue; p--; }
                    for (; p > 0 && rate[p - 1] < v; p--) { rate[p] = rate[p - 1]; best[p] = best[p - 1]; }
                    rate[p] = v; best[p] = lag;
                }
            }
            free(place);
        }
        if (pass) for (int b = 9, v = *lagp, w = 0; b >= 0; b--) { w = w << 1 | code(c, v >> b & 1, 2048); if (!b) *lagp = w; }
        ch_pass(t, g, M, c, pass, end8, *lagp, m);
    }
    free(M);
}

// The dictionaries, the strings and the records apart, each as data of its own. held: what the decoder holds of them by then.
static void ch_blob(const uint8_t *p, int64_t n, int64_t *held, Buf *out) {
    const int64_t was = g_held;
    put_u64(out, n);
    holds(*held += n);
    if (n < 4096) { if (n) rest_encode(p, n, out); } else encode_plan(p, n, (Plan){PATH_BWT}, out);
    g_held = was;
}
static uint8_t *ch_unblob(Rd *r, int64_t *n, int64_t most) {
    *n = get_in(r, 0, most);
    uint8_t *p = hold(*n);
    if (*n) decompress_body(r, p, *n, 4);
    return p;
}

// Returns 0 if the data isn't built so, or if this takes more than it may: a little less than *guess, which is about what the bwt path makes of the data
static int ch_encode(const uint8_t *in, int64_t n, Buf *out, double *guess) {
    ChGram g;
    memset(&g, 0, sizeof g);
    int64_t *at, nr = n < 16384 ? 0 : ch_find(in, n, &g.l, &at);
    if (!nr) return 0;
    int64_t may = 0;                                  // the bytes of records that aren't too long, and there have to be enough of them, see below. In text, a chance layout had records of 8 KB, and it
    for (int64_t i = 0; i < nr; i++) { const int64_t t = at[i + 1] - at[i]; may += t <= CH_LONGEST ? t : 0; }       // took a fifth of all the work to learn what none of them was built like
    if (may * 10 < n * 9 || !ch_learn(in, at, nr, &g)) {
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "chain: layout %d %d %d %d, %lld records, no fields\n", g.l.p, g.l.w, g.l.be, g.l.a, (long long)nr);
        free(at);
        return 0;
    }
    // the records that are built so
    int64_t m = 0, fit = 0, vn = 0;
    uint8_t *V = malloc(n + 4 * nr + 8192), *is = calloc(1, nr + 1);
    int64_t *vat = malloc(sizeof(int64_t) * (nr + 1));
    int *pos = malloc(sizeof(int) * (nr + 1) * (g.nf + 1));   // rows x fields
    int32_t *E = malloc(sizeof *E * (nr + 1));
    for (int64_t i = 0; i < nr; i++) {
        const int64_t t = at[i + 1] - at[i];
        int e, p[CH_FIELDS];
        if (!ch_parse(&g, in + at[i], t, V + vn, p, &e)) continue;
        is[i] = 1; fit += t; vat[m] = vn; E[m] = e;
        memcpy(pos + m * g.nf, p, sizeof(int) * g.nf);
        vn += t + g.skip[in[at[i]]];
        m++;
    }
    if (SWITCH("FAST_DEBUG")) {
        fprintf(stderr, "chain: layout %d %d %d %d, %lld records, %lld fit, %.1f%%; K %d, fields", g.l.p, g.l.w, g.l.be, g.l.a, (long long)nr, (long long)m, 100.0 * fit / n, g.K);
        for (int f = 0; f < g.nf; f++) fprintf(stderr, " %d", g.f[f].cnt);
        for (int b = 0; b < 256; b++) if (g.skip[b]) fprintf(stderr, "; kind %d lacks %d", b, g.skip[b]);
        fprintf(stderr, "\n");
    }
    int ok = fit * 10 >= n * 9 && m >= 256;
    const int64_t start = out->n;
    int64_t most = 0;
    if (ok) {
        const int64_t h = n / 2 < 1 << 16 ? n / 2 : 1 << 16;
        *guess = (double)(bwt_proxy(in, h, READ_BYTES, 1, 0, 0) + bwt_proxy(in + n - h, h, READ_BYTES, 1, 0, 0)) / 2048 * n / (2 * h);
        most = (int64_t)(*guess * CH_WINS) + 1;
        ChTable *t = got(calloc(1, sizeof *t));
        ChSpan *sp = malloc(sizeof *sp * m);
        uint8_t *ix = malloc(m);
        Buf strs = {0};
        for (int f = -1; f < g.nf; f++) {
            const int str = f >= 0 && g.f[f].str, cnt = f < 0 ? g.l.p : g.f[f].cnt;
            uint8_t raw[256] = {0};
            for (int o = 0; str ? !o : o < cnt;) {
                if (t->nc >= CH_COLS - 4) { ok = 0; break; }
                ChCol *q = &t->c[t->nc];
                *q = (ChCol){.field = (int8_t)f, .off = (uint8_t)o};
                int len = 0, words = 0;
                for (int64_t i = 0; i < m; i++) { const uint8_t *p = V + vat[i] + (f < 0 ? 0 : pos[i * g.nf + f]) + o; sp[i] = (ChSpan){p, str ? 1 + *p : 2}; }
                if (str) words = ch_index(sp, m, ix, t->words[t->nc]);
                // The longest run with few values. Longer ones never have fewer, so the steps may double, and then halve
                else for (int L = 2, bad = cnt - o + 1; L < bad; L = bad > cnt - o && 2 * len < bad ? 2 * len : (len + bad) / 2) {
                    for (int64_t i = 0; i < m; i++) sp[i].n = L;
                    const int k = ch_index(sp, m, ix, t->words[t->nc]);
                    if (k) { len = L; words = k; if (len + 1 == bad) break; } else { bad = L; if (!len || len + 1 == bad) break; }
                }
                if (words) {
                    // (a longer run that failed has spoilt the words)
                    for (int64_t i = 0; i < m && !str; i++) sp[i].n = len;
                    ch_index(sp, m, ix, t->words[t->nc]);
                    q->type = CH_DICT; q->m = words; q->len = (uint8_t)(str ? 0 : len);
                    t->x[t->nc] = malloc(4 * m);
                    memcpy(t->x[t->nc], ix, m);
                    for (int j = 0; j < t->nc && j < 256 && q->type == CH_DICT; j++) if (t->c[j].type == CH_DICT && t->c[j].m >= words) {
                        // does column j decide this one?
                        int16_t to[256];
                        memset(to, -1, sizeof to);
                        int64_t i = 0;
                        for (; i < m; i++) { int16_t *z = &to[t->x[j][i]]; if (*z < 0) *z = ix[i]; else if (*z != ix[i]) break; }
                        if (i < m || words == 1) continue;
                        q->type = CH_DROP; q->src = (uint8_t)j;
                        for (int v = 0; v < 256; v++) t->map[t->nc][v] = (uint8_t)(to[v] < 0 ? 0 : to[v]);
                    }
                    t->nc++;
                    o += str ? 1 : len;
                } else if (str) {
                    q->type = CH_STR;
                    for (int64_t i = 0; i < m; i++) put(&strs, sp[i].p, sp[i].n);
                    t->nc++;
                    o = 1;
                } else { raw[o] = 1; q->type = CH_RAW; q->len = 1; t->x[t->nc] = malloc(4 * m); for (int64_t i = 0; i < m; i++) t->x[t->nc][i] = V[vat[i] + (f < 0 ? 0 : pos[i * g.nf + f]) + o]; t->nc++; o++; }
            }
        }
        // four bytes in a row that are numbers on a hidden step
        int64_t *num = malloc(sizeof *num * m);
        int32_t *k = malloc(sizeof *k * m);
        int8_t *e = malloc(m);
        for (int j = 0; j + 3 < t->nc && ok; j++) {
            int four = 1;
            for (int b = 0; b < 4; b++) four &= t->c[j + b].type == CH_RAW && t->c[j + b].field == t->c[j].field;
            if (!four) continue;
            for (int64_t i = 0; i < m; i++) num[i] = (int32_t)(t->x[j][i] | t->x[j + 1][i] << 8 | t->x[j + 2][i] << 16 | (uint32_t)t->x[j + 3][i] << 24);
            if (!ch_step(num, m, &t->step[j], k, e)) continue;
            t->c[j].type = CH_STEP; t->c[j].len = 4;
            for (int64_t i = 0; i < m; i++) { for (int b = 0; b < 3; b++) t->x[j][b * m + i] = (uint8_t)(k[i] >> (16 - 8 * b)); t->x[j][3 * m + i] = (uint8_t)e[i]; }
            for (int b = 1; b < 4; b++) free(t->x[j + b]);
            for (int b = j + 1; b + 3 < t->nc; b++) {   // the columns after move up, with what refers to them
                t->c[b] = t->c[b + 3]; t->x[b] = t->x[b + 3]; t->step[b] = t->step[b + 3];
                memcpy(t->words[b], t->words[b + 3], sizeof t->words[b]); memcpy(t->map[b], t->map[b + 3], 256);
                if (t->c[b].type == CH_DROP && t->c[b].src > j) t->c[b].src -= 3;
            }
            t->nc -= 3;
        }
        free(num); free(k); free(e);
        int64_t wide = 0;                             // the decoder refuses columns that take more than the records have
        for (int j = 0; j < t->nc; j++) wide += t->c[j].type == CH_STEP ? 4 : 1;
        if (wide * m > n + 4 * nr) ok = 0;
        if (ok) {
            put_u64(out, g.l.p); put_u64(out, g.l.w); put_u64(out, g.l.be); put_u64(out, g.l.a); put_u64(out, g.K);
            put_u64(out, g.nf);
            for (int f = 0; f < g.nf; f++) put_u64(out, g.f[f].str ? 0 : g.f[f].cnt);
            int kinds = 0;
            for (int b = 0; b < 256; b++) kinds += g.skip[b] > 0;
            put_u64(out, kinds);
            for (int b = 0; b < 256; b++) if (g.skip[b]) { put_u64(out, b); put_u64(out, g.skip[b]); }
            put_u64(out, nr); put_u64(out, m);
            for (int64_t i = 0, last = 0; i < nr; i++) if (!is[i]) { put_u64(out, i - last); last = i; }
            Buf words = {0}, other = {0};
            put_u64(out, t->nc);
            for (int j = 0; j < t->nc; j++) {
                const ChCol *q = &t->c[j];
                put_u64(out, q->type); put_u64(out, q->field + 1); put_u64(out, q->off); put_u64(out, q->len);
                if (q->type == CH_DICT || q->type == CH_DROP) {
                    put_u64(out, q->m);
                    for (int v = 0; v < q->m; v++) put(&words, t->words[j][v].p, t->words[j][v].n);
                }
                if (q->type == CH_DROP) { put_u64(out, q->src); put(&words, t->map[j], t->c[q->src].m); }
                if (q->type == CH_STEP) { put_u64(out, zigzag(t->step[j].c)); put_u64(out, zigzag(t->step[j].b)); }
            }
            for (int64_t i = 0; i < nr; i++) if (!is[i]) put(&other, in + at[i], at[i + 1] - at[i]);
            put(&other, in + at[nr], n - at[nr]);
            int64_t held = 0;
            ch_blob(words.p, words.n, &held, out); ch_blob(strs.p, strs.n, &held, out); ch_blob(other.p, other.n, &held, out);
            ok = out->n - start <= most;
            Coder c;
            coder_init_enc(&c, m * t->nc * 5);
            int lag = 0;
            for (int64_t i = 0; i < m; i++) ix[i] = (uint8_t)(E[i] & 7);
            ch_most = most - (out->n - start);
            if (ok) ch_columns(t, &g, &c, ix, m, &lag);
            ch_most = INT64_MAX;
            const int64_t size = coder_finish(&c);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "chain: %lld records, %d columns; words %lld, strings %lld, others %lld raw; head %lld, columns %lld, lag %d\n", (long long)m, t->nc, (long long)words.n, (long long)strs.n, (long long)other.n, (long long)(out->n - start), (long long)size, lag);
            put_u64(out, size); put(out, c.out, size);
            ok = ok && out->n - start <= most;
            free(c.out); free(words.p); free(other.p);
        }
        ch_free(t); free(sp); free(ix); free(strs.p);
    }
    free(at); free(V); free(is); free(vat); free(pos); free(E);
    return ok;
}

static void ch_decode(Rd *r, uint8_t *out, int64_t n) {
    ChGram g;
    memset(&g, 0, sizeof g);
    g.l.p = (int)get_in(r, 1, 4); g.l.w = (int)get_in(r, 1, 3); g.l.be = (int)get_in(r, 0, 1); g.l.a = (int)get_in(r, 1, 8); g.K = (int)get_in(r, 0, 63);
    g.nf = (int)get_in(r, 0, CH_FIELDS);
    for (int f = 0; f < g.nf; f++) { const int c = (int)get_in(r, 0, 255); g.f[f] = (ChField){!c, (uint8_t)c}; }
    for (int k = (int)get_in(r, 0, 256); k > 0; k--) { const int b = (int)get_in(r, 0, 255); g.skip[b] = (uint8_t)get_in(r, 0, 255); }
    const int64_t nr = get_in(r, 0, n), m = get_in(r, 0, nr);
    uint8_t *not = got(calloc(1, nr + 1));
    must(nr - m <= r->n - r->i);
    for (int64_t i = 0, last = 0; i < nr - m; i++) { last += get_in(r, 0, nr - 1 - last); not[last] = 1; }
    ChTable *t = got(calloc(1, sizeof *t));
    t->nc = (int)get_in(r, 0, CH_COLS);
    int64_t wide = 0;                                 // what the columns take of each record: a byte at least, and never more than there are, but for those that a kind lacks
    for (int j = 0; j < t->nc; j++) {
        ChCol *q = &t->c[j];
        q->type = (uint8_t)get_in(r, CH_RAW, CH_STR); q->field = (int8_t)(get_in(r, 0, g.nf) - 1); q->off = (uint8_t)get_u64(r); q->len = (uint8_t)get_in(r, 0, 255);
        must(q->field < 0 || !g.f[q->field].str || (q->type != CH_RAW && q->type != CH_STEP));
        if (q->type == CH_DICT || q->type == CH_DROP) q->m = (int)get_in(r, 1, 255);
        if (q->type == CH_DROP) { must(j > 0); q->src = (uint8_t)get_in(r, 0, j - 1 < 255 ? j - 1 : 255); must(t->c[q->src].type == CH_DICT); }
        if (q->type == CH_STEP) { t->step[j].c = unzigzag(get_u64(r)); t->step[j].b = unzigzag(get_u64(r)); }
        wide += q->type == CH_STEP ? 4 : 1;
        must(wide * m <= n + 4 * nr);
        t->x[j] = got(calloc(1, 4 * m + 1));     // of zeros, since a damaged stream may refer to a column that comes later
    }
    int64_t wn, sn, on;
    uint8_t *words = ch_unblob(r, &wn, 4 * n + (1 << 20)), *strs = ch_unblob(r, &sn, n + 4 * nr), *other = ch_unblob(r, &on, n);
    {
        const uint8_t *w = words;
        for (int j = 0; j < t->nc; j++) {
            const ChCol *q = &t->c[j];
            if (q->type != CH_DICT && q->type != CH_DROP) continue;
            for (int v = 0; v < q->m; v++) { const int k = q->len ? q->len : 1 + *w; must(k <= words + wn - w); t->words[j][v] = (ChSpan){w, k}; w += k; }
            if (q->type == CH_DROP) {
                const int k = t->c[q->src].m;
                must(k <= words + wn - w);
                for (int v = 0; v < k; v++) must(w[v] < q->m);
                memcpy(t->map[j], w, k); w += k;
            }
        }
    }
    const int64_t size = (int64_t)get_u64(r);
    Coder c;
    coder_init_dec(&c, get_bytes(r, size), size);
    // the strings' columns come first, so where a record ends is known when the others need it
    uint8_t *end8 = got(calloc(1, m + 1));
    int lag = 0;
    ChPredictor *M = got(malloc(sizeof *M));
    int nstr = 0, scol[CH_FIELDS];
    for (int j = 0; j < t->nc; j++) if (t->c[j].type == CH_STR) { must(nstr < CH_FIELDS); scol[nstr++] = j; }
    // Each column's strings lie one after the other, so a place in each of them will do. (A table of all places took 12 bytes a string, and an empty string takes one.)
    int64_t soff[CH_FIELDS], a = 0;
    for (int s = 0; s < nstr; s++) {
        soff[s] = a;
        for (int64_t i = 0; i < m; i++) { const int k = 1 + strs[a]; a += k; must(a <= sn); end8[i] = (uint8_t)(end8[i] + k); }
    }
    int fixed = g.l.p + g.l.w;
    for (int f = 0; f < g.nf; f++) if (!g.f[f].str) fixed += g.f[f].cnt;
    for (int pass = 0; pass < 2; pass++) {
        if (pass) {
            for (int64_t i = 0; i < m; i++) {
                int e = fixed + end8[i];              // what its strings take, of which only the last bits count
                for (int j = 0; j < t->nc; j++) {
                    const ChCol *q = &t->c[j];
                    if (q->field < 0 || !g.f[q->field].str || q->type == CH_STR) continue;
                    e += t->words[j][q->type == CH_DROP ? t->map[j][t->x[q->src][i]] : t->x[j][i]].n;
                }
                end8[i] = (uint8_t)(e & 7);
            }
            for (int b = 9; b >= 0; b--) lag = lag << 1 | code(&c, 0, 2048);
        }
        ch_pass(t, &g, M, &c, pass, end8, lag, m);
        must(!coder_over(&c));
        for (int j = 0; j < t->nc; j++) if (t->c[j].type == CH_DICT && ch_early(t, &g, j) != pass) {   // no index without a word
            uint8_t top = 0;
            for (int64_t i = 0; i < m; i++) top = t->x[j][i] > top ? t->x[j][i] : top;
            must(!m || top < t->c[j].m);
        }
    }
    free(M);
    // the records again
    const int h = g.l.p + g.l.w;
    int64_t o = 0, oo = 0, i = 0;
    static __thread uint8_t v[8192];
    for (int64_t k = 0; k < nr; k++) {
        if (not[k]) {
            const int64_t tot = ch_total(ch_len(other + oo, &g.l), &g.l);
            must(tot <= n - o && tot <= on - oo);
            memcpy(out + o, other + oo, tot); o += tot; oo += tot;
            continue;
        }
        int e = 0, s = 0;
        must(i < m);
        for (int j = 0; j < t->nc; j++) {
            const ChCol *q = &t->c[j];
            if (q->field == 0 && e == g.l.p) e = h;
            if (q->type == CH_RAW) v[e++] = t->x[j][i];
            else if (q->type == CH_STEP) {
                const uint8_t *x = t->x[j] + i;
                const uint32_t z = (uint32_t)(ch_at(&t->step[j], x[0] << 16 | x[m] << 8 | x[2 * m])) + (uint32_t)(int8_t)x[3 * m];
                memcpy(v + e, &z, 4); e += 4;
            } else {
                const ChSpan w = q->type == CH_STR ? (ChSpan){strs + soff[s], 1 + strs[soff[s]]} : t->words[j][q->type == CH_DROP ? t->map[j][t->x[q->src][i]] : t->x[j][i]];
                if (q->type == CH_STR) soff[s++] += w.n;
                must(e + w.n <= (int)sizeof v - 4 * CH_COLS - 8);   // room for the columns of bytes, which are not checked
                memcpy(v + e, w.p, w.n); e += w.n;
            }
        }
        if (!g.nf) { must(e >= g.l.p); e = h; }       // nothing but the head
        const int64_t len = e - g.K, tot = ch_total(len, &g.l);
        const int d = g.skip[v[0]];
        must(len >= 0 && tot <= n - o && e >= h + d && e - d <= tot);
        memcpy(out + o, v, g.l.p);
        for (int b = 0; b < g.l.w; b++) out[o + g.l.p + b] = (uint8_t)(len >> 8 * (g.l.be ? g.l.w - 1 - b : b));
        memcpy(out + o + h, v + h + d, e - h - d);
        memset(out + o + e - d, 0, tot - (e - d));
        o += tot; i++;
    }
    must(n - o == on - oo);
    memcpy(out + o, other + oo, n - o);
    free(not); free(words); free(strs); free(other); free(end8); ch_free(t);
}
