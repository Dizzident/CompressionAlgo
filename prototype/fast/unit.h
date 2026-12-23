// Floats that are whole numbers of a hidden unit.
//
// A table may hold angles in radians that were read in seconds of arc, or lengths in meters that were counted in
// inches. Each is k * u for a whole number k and one u for the column, but looks like noise: the bits of u
// are smeared over all of them. The unit is found from the values alone. The gaps between sorted values are whole
// numbers of it too, and Euclid's algorithm, stopped where only rounding is left, gives what two gaps have in common.
// Longer and longer spans then sharpen it. The column becomes its whole numbers, with a byte for how many steps
// of the float's last place it is off, if any is. The floats of a record are looked for at every offset, for each
// record length that the data's periods suggest. What comes of it is compressed as any other data.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { UN_MOST = 32, UN_LOOK = 2048, UN_FAR = 100 };
#define UN_BIG 1e15
typedef struct {
    int at, w, step, off, nb;   // its place in the record; 4 or 8 bytes; 1 if each is sent less the one before; 1 with a byte for the last places; bytes for k
    int64_t low, top;           // the least that is sent, and how much more the largest is. top + 1 stands for -0.0, top + 2 for a value sent as it is
    int div;                    // 1 if a value is k / u, and not k * u: the two are rounded apart, and 0.07 is 7 / 100
    double u, far;              // far: larger values than this are taken for something else, as are those of a header
} UnCol;

static inline double un_load(const uint8_t *p, int w) {
    if (w == 8) { double x; memcpy(&x, p, 8); return x; }
    float f;
    memcpy(&f, p, 4);
    return f;
}
static inline int64_t un_bits(const uint8_t *p, int w) {
    if (w == 8) { int64_t v; memcpy(&v, p, 8); return v; }
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}
// The float for k, as the whole number that its bits are. It is rounded once, then once more for a float of 4 bytes.
static inline int64_t un_near(int64_t k, double u, int w, int div) {
    const double y = div ? (double)k / u : (double)k * u;
    if (w == 8) { int64_t v; memcpy(&v, &y, 8); return v; }
    const float f = (float)y;
    int32_t v;
    memcpy(&v, &f, 4);
    return v;
}

// Could these be measurements? Most data that isn't floats fails within a few values.
static int un_likely(const uint8_t *in, int64_t rows, int R, int w) {
    int lo = 1 << 20, hi = -(1 << 20), some = 0, kinds = 0;
    uint8_t seen[256] = {0};
    for (int i = 0; i < 48; i++) {                    // 24 in a row, which are in reach at once, then 24 from all over
        const uint8_t *p = in + (i < 24 ? rows / 2 + i : rows * (2 * i - 47) / 48) * R;
        const double x = fabs(un_load(p, w));
        if (x == 0) continue;
        if (!(x > 1e-18 && x < 1e18)) return 0;
        const int e = ilogb(x);
        lo = e < lo ? e : lo; hi = e > hi ? e : hi;
        if (hi - lo > 40) return 0;
        some++;
        kinds += !seen[*p];
        seen[*p] = 1;
        if (i == 23 && kinds * 3 < some) return 0;    // the last bits of a unit's multiples are anything; a text's are its letters
    }
    return some >= 24 && kinds >= 16;
}

static uint32_t un_rand(uint32_t *s) { return *s = *s * 1664525u + 1013904223u, *s >> 8; }

// The unit of the m values in a, which are sorted, above 0 and all different, and hold `bits` bits each; or 0.
static double un_unit(const double *a, int m, int bits) {
    const double eps = ldexp(a[m - 1], -(bits - 4));     // what one may be off by
    double *g = malloc(sizeof(double) * m), best = 0;
    int ng = 0, good = 0;
    uint32_t seed = 1;
    for (int i = 1; i < m; i++) if (a[i] - a[i - 1] > 16 * eps) g[ng++] = a[i] - a[i - 1];
    if (ng >= 8) sort_doubles(g, ng, -1);
    for (int t = 0; t < 20 && ng >= 8 && good < 5; t++) {
        const int near = ng / 4 > 8 ? ng / 4 : 8;
        double p = g[un_rand(&seed) % near], q = g[un_rand(&seed) % near], ep = 2 * eps, eq = 2 * eps;
        if (p < q) { const double x = p; p = q; q = x; }
        for (int i = 0; i < 64 && q > 4 * eq; i++) {
            const double k = rint(p / q), r = fabs(p - q * k), er = ep + k * eq;
            p = q; ep = eq; q = r; eq = er;
        }
        if (ep > p / 16) continue;
        double s[256], u = p, far = 0;
        for (int i = 0; i < 256; i++) s[i] = i < 48 ? g[un_rand(&seed) % ng] : i < 176 ? fabs(a[un_rand(&seed) % m] - a[un_rand(&seed) % m]) : a[un_rand(&seed) % m];
        sort_doubles(s, 256, -1);
        for (int i = 0; i < 256; i++) {
            const double k = rint(s[i] / u);
            if (k > far && fabs(s[i] - k * u) < 0.2 * u) { u = s[i] / k; far = k; }
        }
        int ok = 0;
        for (int i = 0; i < 256; i++) { const double x = a[un_rand(&seed) % m]; ok += fabs(x - rint(x / u) * u) <= eps; }
        // by chance one is this near to a multiple with a probability of 2 eps / u
        if (ok < 250 || 2 * eps / u > 0.05) continue;
        good++;
        best = u > 1.5 * best ? u : best;
    }
    free(g);
    return best;
}

// The unit near u, to multiply or to divide by, for which the values are off by the least.
static void un_sharpen(const double *x, int m, double u, UnCol *c) {
    enum { SOME = 512 };
    double least = 1e300, xx = 0, xk = 0;
    for (int i = 0; i < m; i++) { const double k = rint(x[i] / u); xx += k * k; xk += k * x[i]; }
    if (xx > 0) u = xk / xx;
    const int by = m > SOME ? m / SOME : 1, w = c->w, first = w == 4 ? 26 : 50, last = w == 4 ? 40 : 53;
    int64_t bits[SOME * 2], ks[SOME * 2];
    int ns = 0;
    for (int i = 0; i < m && ns < 2 * SOME; i += by) {
        const float f = (float)x[i];
        uint8_t b[8];
        if (w == 8) memcpy(b, &x[i], 8); else memcpy(b, &f, 4);
        bits[ns] = un_bits(b, w); ks[ns++] = llrint(x[i] / u);
    }
    for (int div = 0; div < 2 && least > 0; div++) {
        double from = div ? 1 / u : u, at = from, mine = 1e300;
        const double whole = rint(from);
        for (int e = first - 1; e <= last && mine > 0; e++) {
            for (int j = -6; j <= 6; j++) {
                double v = from * (1 + ldexp(j, -e));
                if (e < first) { if (j || !whole || fabs(from / whole - 1) > 1e-6) continue; v = whole; }     // a whole number, if it is near one
                double sum = 0;
                for (int i = 0; i < ns; i++) {
                    const double d = fabs((double)(int64_t)((uint64_t)bits[i] - (uint64_t)un_near(ks[i], v, w, div)));
                    sum += d < 16 ? d : 16;
                }
                if (sum < mine) { mine = sum; at = v; }
            }
            from = at;
        }
        if (mine < least) { least = mine; c->u = at; c->div = div; }
    }
}

// Is the column at in, one value each R bytes, made of a unit? Fills in c.
static int un_column(const uint8_t *in, int64_t rows, int R, int w, UnCol *c, int *tries) {
    if (*tries <= 0 || !un_likely(in, rows, R, w)) return 0;
    const int m = rows < UN_LOOK ? (int)rows : UN_LOOK;
    double *x = malloc(sizeof(double) * m), *a = malloc(sizeof(double) * m);
    int nx = 0, na = 0, plain = 0, yes = 0;
    for (int i = 0; i < m; i++) {
        const uint8_t *p = in + rows * (2 * i + 1) / (2 * m) * R;    // not the first row, which may be a header
        const double v = un_load(p, w);
        if (v == 0) continue;
        if (!(fabs(v) > 1e-18 && fabs(v) < 1e18)) continue;
        plain += (un_bits(p, w) & (w == 8 ? 0xffffff : 0xff)) == 0;     // short in binary already
        x[nx] = v; a[nx++] = fabs(v);
    }
    if (nx * 4 >= m && plain * 4 < nx) {
        sort_doubles(a, nx, -1);
        for (int i = 0; i < nx; i++) if (!na || a[i] != a[na - 1]) a[na++] = a[i];
        while (na >= 24 && a[na - 1] > 4096 * a[na * 9 / 10]) na--;        // no measurements, by the look of it
        const double u = na >= 24 ? un_unit(a, na, w == 8 ? 53 : 24) : 0;
        *tries -= na >= 24 && !(u > 0);
        if (u > 0) { c->w = w; un_sharpen(x, nx, u, c); c->far = 4 * a[na - 1]; yes = 1; }
    }
    free(x); free(a);
    return yes;
}

// How column c is sent, from all its values. Returns 0 if too many don't fit.
static int un_plan(const uint8_t *in, int64_t rows, int R, int only, UnCol *c) {
    enum { SOME = 4096 };
    const double inv = c->div ? c->u : 1 / c->u;
    const int64_t by = rows / (SOME - 1) + 1;
    int64_t lo[2] = {INT64_MAX, INT64_MAX}, hi[2] = {INT64_MIN, INT64_MIN}, prev = 0, odd = 0, off = 0;
    double *a[2] = {malloc(sizeof(double) * SOME), malloc(sizeof(double) * SOME)}, cost[2] = {0, 0};
    int m = 0;
    for (int64_t t = 0; t < rows; t++) {
        const uint8_t *p = in + t * R;
        const double x = un_load(p, c->w), q = x * inv;
        if (!(fabs(x) <= c->far && fabs(q) < 1e15)) { odd++; continue; }
        const int64_t k = llrint(q), e = un_bits(p, c->w) - un_near(k, c->u, c->w, c->div);
        if (e < -UN_FAR || e > UN_FAR) { odd += k != 0; continue; }     // -0.0 is far from 0
        off += e != 0;
        const int64_t d = k - prev;
        lo[0] = k < lo[0] ? k : lo[0]; hi[0] = k > hi[0] ? k : hi[0];
        lo[1] = d < lo[1] ? d : lo[1]; hi[1] = d > hi[1] ? d : hi[1];
        if (t % by == by / 2 && m < SOME) { a[0][m] = (double)k; a[1][m++] = (double)d; }
        prev = k;
    }
    int yes = odd * 50 <= rows && lo[0] <= hi[0] && m >= 64;
    if (yes) {
        for (int i = 0; i < 2; i++) {
            sort_doubles(a[i], m, -1);
            for (int k = 0; k < m; k++) cost[i] += log2(1 + fabs(a[i][k] - a[i][m / 2]));
        }
        c->off = off * 100 > rows;                                    // few are sent as they are
        c->step = !only && cost[1] < cost[0] - 2 * m;                 // by more than two bits each
        // As many bytes as nearly all of them need: a few that jump far are sent as they are too.
        const double *s = a[c->step];
        const int64_t l = lo[c->step], h = hi[c->step], in_ = m - 1 - m / 400;
        for (c->nb = 1; c->nb < 8; c->nb++) {
            const int64_t span = ((int64_t)1 << (8 * c->nb)) - 3;
            c->low = l; c->top = h - l;
            if (c->top <= span) break;
            int at = 0;
            for (int i = 1; i + in_ < m; i++) if (s[i + in_] - s[i] < s[at + in_] - s[at]) at = i;
            const double spare = (double)span - (s[at + in_] - s[at]);
            if (spare < 0) continue;
            c->low = (int64_t)s[at] - (int64_t)(spare / 8);
            c->low = c->low < l ? l : c->low;
            c->top = h - c->low < span ? h - c->low : span;
            break;
        }
        if (c->nb == 8) { c->low = l; c->top = h - l; }
        if (only) c->nb = c->nb == 3 ? 4 : c->nb > 4 ? 8 : c->nb;      // columns of nothing else stay numbers for the models of numbers
        yes = c->nb + c->off < c->w;
    }
    free(a[0]); free(a[1]);
    return yes;
}

// The columns of records of R bytes; returns how many, and the bytes that they save in each record.
static int un_scan(const uint8_t *in, int64_t n, int R, UnCol *c, double *save, int *tries) {
    const int64_t rows = n / R - 1;
    uint8_t used[512] = {0};
    int nc = 0;
    *save = 0;
    for (int w = 8; w >= 4; w -= 4) for (int o = 0; o < R && nc < UN_MOST && w <= R; o++) {
        int open = 1;
        for (int i = 0; i < w; i++) open &= !used[(o + i) % R];
        if (!open || !un_column(in + o, rows, R, w, &c[nc], tries) || !un_plan(in + o, rows, R, R == w, &c[nc])) continue;
        c[nc].at = o;
        for (int i = 0; i < w; i++) used[(o + i) % R] = 1;
        *save += w - c[nc].nb - c[nc].off;
        nc++;
    }
    return nc;
}
static int un_tens(double u) { for (double t = 1; t < 1e18; t *= 10) if (u == t) return 1; return 0; }

// Finds the columns, for the record length that gives most; returns how many. `head` is where the first record begins.
static int un_find(const uint8_t *in, int64_t n, const int *periods, int np, int *len, int *head, UnCol *col) {
    enum { LONG = 512 };
    uint8_t ask[LONG + 1] = {0};
    int best = 0, tens = 0, tries = 12;               // searches that may fail before it gives up
    double most = 0.1;                                // of a record, in bytes that are saved
    ask[4] = ask[8] = 1;
    // a period may be several records long
    for (int i = 0; i < np; i++) for (int d = 4; d <= LONG && d <= periods[i]; d++) if (periods[i] % d == 0) ask[d] = 1;
    for (int R = 4; R <= LONG && n / R >= 256; R++) {
        if (!ask[R] || (best && R % *len == 0) || (tens && R % tens == 0)) continue;
        UnCol c[UN_MOST];
        double save;
        const int nc = un_scan(in, n, R, c, &save, &tries);
        // plain decimals in a column of their own have models already
        if (nc == 1 && R == c[0].w && c[0].div && !c[0].off && un_tens(c[0].u)) { tens = R; continue; }
        if (!nc || save / R <= most * 1.05) continue;
        most = save / R; best = nc; *len = R;
        memcpy(col, c, sizeof c);
    }
    if (!best) return 0;
    // a record begins where a column does: no other column is cut there
    *head = col[0].at;
    for (int i = 1; i < best; i++) *head = col[i].at < *head ? col[i].at : *head;
    for (int i = 0; i < best; i++) col[i].at -= *head;
    for (int i = 1; i < best; i++) for (int j = i; j > 0 && col[j - 1].at > col[j].at; j--) { const UnCol t = col[j]; col[j] = col[j - 1]; col[j - 1] = t; }
    return best;
}

static int64_t un_size(int64_t rows, int R, const UnCol *c, int nc) {
    int64_t r = R;
    for (int i = 0; i < nc; i++) r += c[i].nb + c[i].off - c[i].w;
    return rows * r;
}
// A whole number of nb bytes: the high byte first, where the models look at the byte before; as numbers are, in a column alone.
static inline void un_put(uint8_t *p, uint64_t v, int nb, int only) { for (int i = 0; i < nb; i++) p[only ? i : nb - 1 - i] = (uint8_t)(v >> (8 * i)); }
static inline uint64_t un_get(const uint8_t *p, int nb, int only) { uint64_t v = 0; for (int i = 0; i < nb; i++) v |= (uint64_t)p[only ? i : nb - 1 - i] << (8 * i); return v; }

// The records with their columns as whole numbers, then the values that are none, then what is before the first record and after
// the last. Returns the size; out has room for 2n + 1024 bytes.
static int64_t un_take(const uint8_t *in, int64_t n, int R, int head, const UnCol *c, int nc, uint8_t *out) {
    const int64_t rows = (n - head) / R;
    const int only = nc == 1 && R == c[0].w;
    int64_t prev[UN_MOST] = {0}, o = 0, offs = rows * c[0].nb, raw = un_size(rows, R, c, nc);
    double inv[UN_MOST];
    for (int i = 0; i < nc; i++) inv[i] = c[i].div ? c[i].u : 1 / c[i].u;
    for (int64_t t = 0; t < rows; t++) {
        const uint8_t *p = in + head + t * R;
        int from = 0;
        for (int i = 0; i < nc; i++) {
            const UnCol *q = &c[i];
            memcpy(out + o, p + from, q->at - from);
            o += q->at - from;
            from = q->at + q->w;
            const uint8_t *x = p + q->at;
            const double r = un_load(x, q->w) * inv[i];
            uint64_t v = (uint64_t)q->top + 2;
            int64_t e = 0;
            if (fabs(r) < UN_BIG) {
                const int64_t k = llrint(r), f = un_bits(x, q->w) - un_near(k, q->u, q->w, q->div), s = k - (q->step ? prev[i] : 0) - q->low;
                if (f >= -UN_FAR && f <= UN_FAR && s >= 0 && s <= q->top && (q->off || !f)) { v = (uint64_t)s; e = f; }
                prev[i] = k;
                if (v <= (uint64_t)q->top) ;
                else if (k == 0 && un_bits(x, q->w) == (q->w == 8 ? INT64_MIN : (int64_t)INT32_MIN)) v = (uint64_t)q->top + 1;
            }
            un_put(out + o, v, q->nb, only);
            o += q->nb;
            if (q->off) out[only ? offs++ : o++] = (uint8_t)e;
            if (v == (uint64_t)q->top + 2) { memcpy(out + raw, x, q->w); raw += q->w; }
        }
        memcpy(out + o, p + from, R - from);
        o += R - from;
    }
    memcpy(out + raw, in, head);
    raw += head;
    memcpy(out + raw, in + head + rows * R, n - head - rows * R);
    return raw + n - head - rows * R;
}
// And back: the m bytes of in become the n of out.
static void un_give(const uint8_t *in, int64_t m, int R, int head, const UnCol *c, int nc, uint8_t *out, int64_t n) {
    const int64_t rows = (n - head) / R;
    const int only = nc == 1 && R == c[0].w;
    int64_t prev[UN_MOST] = {0}, o = 0, offs = rows * c[0].nb, raw = un_size(rows, R, c, nc);
    double inv[UN_MOST];
    for (int i = 0; i < nc; i++) inv[i] = c[i].div ? c[i].u : 1 / c[i].u;
    if (raw > m) return;
    for (int64_t t = 0; t < rows; t++) {
        uint8_t *p = out + head + t * R;
        int from = 0;
        for (int i = 0; i < nc; i++) {
            const UnCol *q = &c[i];
            memcpy(p + from, in + o, q->at - from);
            o += q->at - from;
            from = q->at + q->w;
            const uint64_t v = un_get(in + o, q->nb, only);
            o += q->nb;
            const int64_t e = q->off ? (int8_t)in[only ? offs++ : o++] : 0;
            int64_t x;
            if (v == (uint64_t)q->top + 2) {
                if (raw + q->w > m) return;
                memcpy(p + q->at, in + raw, q->w);
                raw += q->w;
                const double r = un_load(p + q->at, q->w) * inv[i];     // the next may be sent less this one
                if (fabs(r) < UN_BIG) prev[i] = llrint(r);
                continue;
            }
            if (v == (uint64_t)q->top + 1) { x = q->w == 8 ? INT64_MIN : (int64_t)INT32_MIN; prev[i] = 0; }
            else {
                const int64_t k = (int64_t)(v + (uint64_t)q->low + (uint64_t)(q->step ? prev[i] : 0));
                prev[i] = k;
                x = (int64_t)((uint64_t)un_near(k, q->u, q->w, q->div) + (uint64_t)e);
            }
            memcpy(p + q->at, &x, q->w);
        }
        memcpy(p + from, in + o, R - from);
        o += R - from;
    }
    const int64_t rest = n - head - rows * R;
    if (raw + head + rest > m) return;
    memcpy(out, in + raw, head);
    memcpy(out + head + rows * R, in + raw + head, rest);
}
