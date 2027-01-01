// Columns that were computed from others. A logger stores what it measured and what it worked out of
// that, rounded: the second kind tells nothing new, but no predictor that is linear can say so. This
// looks for channels that a polynomial of up to three others gives to within the rounding, and
// replaces each by what the polynomial leaves of it.
#pragma once
#include "quick.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DV_DEG 8           // the highest degree, for one parent; 5 for two and 4 for three
#define DV_TERMS 45
#define DV_MAXC 32         // channels
#define DV_ROWS 512        // rows of a sample for the search, and of a batch
typedef struct {
    uint8_t y, k, deg, p[3];                   // the channel, how many parents, the degree, the parents
    int nt;
    float mid[3], inv[3], w[DV_TERMS];         // each parent's middle, 1 / its half range; the weights
} Derived;

static int dv_terms(int k, int deg) {
    int n = 1;
    for (int i = 1; i <= k; i++) n = n * (deg + i) / i;
    return n;
}

// The terms at n <= DV_ROWS rows: products of Chebyshev polynomials of the parents, of a total degree
// of at most deg.
static void dv_basis(const Derived *d, const double (*x)[DV_ROWS], int n, double (*B)[DV_ROWS]) {
    double T[3][DV_DEG + 1][DV_ROWS];
    for (int v = 0; v < 3; v++) {
        for (int i = 0; i < n; i++) T[v][0][i] = 1;
        if (v >= d->k) continue;
        double mid = d->mid[v], inv = d->inv[v];
#pragma omp simd
        for (int i = 0; i < n; i++) {
            double z = (x[v][i] - mid) * inv;
            T[v][1][i] = z < -2 ? -2 : z > 2 ? 2 : z;
        }
        for (int g = 2; g <= d->deg; g++)
#pragma omp simd
            for (int i = 0; i < n; i++) T[v][g][i] = 2 * T[v][1][i] * T[v][g - 1][i] - T[v][g - 2][i];
    }
    int t = 0;
    for (int a = 0; a <= d->deg; a++) for (int b = 0; b <= (d->k > 1 ? d->deg - a : 0); b++) for (int c = 0; c <= (d->k > 2 ? d->deg - a - b : 0); c++, t++)
#pragma omp simd
        for (int i = 0; i < n; i++) B[t][i] = T[0][a][i] * T[1][b][i] * T[2][c][i];
}

// Adds (sign 1) or subtracts (sign -1) what the polynomial says, at rows a up to b.
static __attribute__((noinline)) void dv_apply(const Derived *d, int64_t *const *X, int64_t a, int64_t b, int sign, int bits) {
    OWN2(double, x, 3, DV_ROWS); OWN2(double, B, DV_TERMS, DV_ROWS);
    int64_t *y = X[d->y];
    for (; a < b; a += DV_ROWS) {
        int n = b - a < DV_ROWS ? (int)(b - a) : DV_ROWS;
        for (int v = 0; v < d->k; v++) for (int i = 0; i < n; i++) x[v][i] = (double)X[d->p[v]][a + i];
        dv_basis(d, x, n, B);
        double f[DV_ROWS] = {0};
        for (int t = 0; t < d->nt; t++) {
            double w = d->w[t];
#pragma omp simd
            for (int i = 0; i < n; i++) f[i] += w * B[t][i];
        }
        for (int i = 0; i < n; i++) {
            double v = nearbyint(f[i]);
            int64_t s = !(v <= 1e15) ? (int64_t)1e15 : v < -1e15 ? (int64_t)-1e15 : (int64_t)v;   // so too if it is no number
            y[a + i] = wrap(add64(y[a + i], sign * s), bits);
        }
    }
}

// Solves the n normal equations G w = r (the lower half of G) by Cholesky; L is left in G.
static int dv_chol(double *G, int n) {
    for (int i = 0; i < n; i++) G[i * n + i] *= 1 + 1e-12;
    for (int j = 0; j < n; j++) {
        double d = G[j * n + j];
        for (int k = 0; k < j; k++) d -= G[j * n + k] * G[j * n + k];
        if (!(d > 1e-300)) return 0;
        d = sqrt(d);
        G[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double s = G[i * n + j];
            for (int k = 0; k < j; k++) s -= G[i * n + k] * G[j * n + k];
            G[i * n + j] = s / d;
        }
    }
    return 1;
}
static double dv_forward(const double *L, int n, double *r) {   // r becomes L^-1 r; returns its square
    double q = 0;
    for (int i = 0; i < n; i++) {
        double s = r[i];
        for (int k = 0; k < i; k++) s -= L[i * n + k] * r[k];
        r[i] = s / L[i * n + i];
        q += r[i] * r[i];
    }
    return q;
}
static void dv_back(const double *L, int n, double *r) {
    for (int i = n - 1; i >= 0; i--) {
        double s = r[i];
        for (int k = i + 1; k < n; k++) s -= L[k * n + i] * r[k];
        r[i] = s / L[i * n + i];
    }
}
static double dv_dot(const double *a, const double *b, int n) {
    double s = 0;
#pragma omp simd reduction(+ : s) simdlen(32)   // several sums at once, so that none waits for the last
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

// Bits a value takes when whole numbers spread by s are coded.
static double dv_bits(double var) { return 0.5 * log2(17.0795 * (var + 1.0 / 12)); }

// Fits d (its parents and degree are set) to the rows at[0 .. m), those that fit badly left out, and
// returns the bits a row that is left takes.
static double dv_fit(Derived *d, int64_t *const *X, const int64_t *at, int m) {
    OWN2(double, x, 3, DV_ROWS); OWN2(double, B, DV_TERMS, DV_ROWS);
    const int nt = d->nt = dv_terms(d->k, d->deg);
    double G[DV_TERMS * DV_TERMS], r[DV_TERMS], cut = 1e300, bits = 64;
    double *res = malloc(sizeof(double) * m), *srt = malloc(sizeof(double) * m);
    for (int i = 0; i < m; i++) res[i] = 0;
    double off = (double)X[d->y][at[m / 2]];
    for (int pass = 0; pass < 3; pass++) {
        memset(G, 0, sizeof G); memset(r, 0, sizeof r);
        for (int a = 0; a < m; a += DV_ROWS) {
            int n = 0, b = a + DV_ROWS < m ? a + DV_ROWS : m;
            double y[DV_ROWS];
            for (int i = a; i < b; i++) {
                if (!(fabs(res[i]) <= cut)) continue;
                for (int v = 0; v < d->k; v++) x[v][n] = (double)X[d->p[v]][at[i]];
                y[n++] = (double)X[d->y][at[i]] - off;
            }
            dv_basis(d, x, n, B);
            for (int i = 0; i < nt; i++) {
                for (int j = 0; j <= i; j++) G[i * nt + j] += dv_dot(B[i], B[j], n);
                r[i] += dv_dot(B[i], y, n);
            }
        }
        if (!dv_chol(G, nt)) { bits = 64; break; }
        dv_forward(G, nt, r);
        dv_back(G, nt, r);
        r[0] += off;
        for (int t = 0; t < nt; t++) d->w[t] = (float)r[t];
        for (int a = 0; a < m; a += DV_ROWS) {
            int n = a + DV_ROWS < m ? DV_ROWS : m - a;
            for (int v = 0; v < d->k; v++) for (int i = 0; i < n; i++) x[v][i] = (double)X[d->p[v]][at[a + i]];
            dv_basis(d, x, n, B);
            double f[DV_ROWS] = {0};
            for (int t = 0; t < nt; t++) {
                double w = d->w[t];
#pragma omp simd
                for (int i = 0; i < n; i++) f[i] += w * B[t][i];
            }
            for (int i = 0; i < n; i++) { res[a + i] = (double)X[d->y][at[a + i]] - f[i]; srt[a + i] = fabs(res[a + i]); }
        }
        sort_doubles(srt, m, m / 2);
        cut = 6 * srt[m / 2] + 1;
        double s = 0;
        int in = 0;
        for (int i = 0; i < m && srt[i] <= cut; i++, in++) s += srt[i] * srt[i];
        bits = dv_bits(s / in) + (double)(m - in) / m * 16;
        if (in == m) break;
    }
    free(res); free(srt);
    return bits;
}

// Finds the derived channels among C and puts them in out, each after its parents. Returns how many.
// With `like`, nl of them found on a part of the data, only their degrees and weights are.
static int dv_search(int64_t *const *X, int C, int64_t rows, Derived *out, const Derived *like, int nlike) {
    enum { M = DV_ROWS, MAXS = DV_MAXC + DV_MAXC * DV_MAXC / 2 + 816 };
    if (C < 3 || C > DV_MAXC || rows < 4 * M) return 0;
    // what each channel takes on its own: from its first and second differences
    double alone[DV_MAXC], mid[DV_MAXC], half[DV_MAXC];
    int64_t at[M];
    int m = 0;
    double *s0 = malloc(sizeof(double) * M);
    for (int c = 0; c < C; c++) {
        double best = 64;
        for (int o = 0; o < 3; o++) {
            for (int i = 0; i < M; i++) {
                int64_t t = 2 + (rows - 3) * i / M;
                const int64_t *x = X[c] + t;
                s0[i] = fabs((double)(o == 0 ? x[0] - X[c][rows / 2] : o == 1 ? x[0] - x[-1] : x[0] - 2 * x[-1] + x[-2]));
            }
            sort_doubles(s0, M, -1);
            // from the quantiles, as the tails are heavy
            double b = 0;
            for (int i = M / 16; i < M; i += M / 8) b += log2(1 + 2 * s0[i]) / 8;
            best = b < best ? b : best;
        }
        alone[c] = best;
        for (int i = 0; i < M; i++) s0[i] = (double)X[c][2 + (rows - 3) * i / M];
        sort_doubles(s0, M, -1);
        double lo = s0[M / 64], hi = s0[M - 1 - M / 64], w = hi - lo;
        for (int i = 0; i < M; i++) if (s0[i] >= lo - w) { lo = s0[i]; break; }
        for (int i = M - 1; i >= 0; i--) if (s0[i] <= hi + w) { hi = s0[i]; break; }
        mid[c] = (lo + hi) / 2; half[c] = (hi - lo) / 2;
    }
    free(s0);
    int live[DV_MAXC], nl = 0;                 // the channels that change
    typedef struct { uint8_t k, p[3]; float bits[DV_MAXC]; } Set;
    Set *sets = NULL, one[DV_MAXC];
    int32_t *by = NULL;
    uint32_t *mask = NULL;
    int bset[DV_MAXC], border[DV_MAXC], bn = 0;
    if (nlike) {
        for (int c = 0; c < C; c++) live[c] = c;
        for (int i = 0; i < nlike; i++) {
            int fine = half[like[i].y] >= 2;
            for (int v = 0; v < like[i].k; v++) fine &= half[like[i].p[v]] >= 2;
            if (!fine) continue;               // what comes after it may need it, but parents that aren't worked out are sent
            one[bn].k = like[i].k; memcpy(one[bn].p, like[i].p, 3);
            border[bn] = like[i].y; bset[like[i].y] = bn; bn++;
        }
        goto fit;
    }
    for (int c = 0; c < C; c++) if (half[c] >= 2) live[nl++] = c;
    if (nl < 2) return 0;
    for (int i = 0; i < M; i++) {              // rows without anything odd in them
        int64_t t = 2 + (rows - 3) * i / M;
        int ok = 1;
        for (int j = 0; j < nl; j++) ok &= fabs((double)X[live[j]][t] - mid[live[j]]) <= 1.01 * half[live[j]];
        if (ok) at[m++] = t;
    }
    if (m < M / 2) return 0;
    OWN2(double, y, DV_MAXC, DV_ROWS); OWN2(double, B, DV_TERMS, DV_ROWS);
    double yy[DV_MAXC];
    for (int j = 0; j < nl; j++) {
        double s = 0;
        for (int i = 0; i < m; i++) { y[j][i] = ((double)X[live[j]][at[i]] - mid[live[j]]) / half[live[j]]; s += y[j][i]; }
        yy[j] = dv_dot(y[j], y[j], m);
        (void)s;
    }
    // every set of one, two or three parents, for all channels at once
    sets = malloc(sizeof(Set) * MAXS);
    int ns = 0;
    for (int a = 0; a < nl; a++) for (int b = a; b < nl; b++) for (int c = b; c < nl; c++) {
        // a == b == c: one parent; a < b == c: two
        if (a == b && b != c) continue;
        int k = a == b ? 1 : b == c ? 2 : 3;
        if (ns == MAXS || (k == 3 && nl > 18)) continue;
        Derived d = {0, (uint8_t)k, (uint8_t)(k == 1 ? 7 : k == 2 ? 5 : 3), {(uint8_t)a, (uint8_t)b, (uint8_t)c}, 0, {0}, {1, 1, 1}, {0}};
        int nt = dv_terms(k, d.deg);
        double x[3][DV_ROWS], G[DV_TERMS * DV_TERMS];
        for (int v = 0; v < k; v++) memcpy(x[v], y[d.p[v]], sizeof(double) * m);
        dv_basis(&d, x, m, B);
        for (int i = 0; i < nt; i++) for (int j = 0; j <= i; j++) G[i * nt + j] = dv_dot(B[i], B[j], m);
        if (!dv_chol(G, nt)) continue;
        Set *s = &sets[ns++];
        s->k = (uint8_t)k; memcpy(s->p, d.p, 3);
        for (int j = 0; j < nl; j++) {
            s->bits[j] = 64;
            if (j == a || j == b || j == c) continue;
            double r[DV_TERMS];
            for (int i = 0; i < nt; i++) r[i] = dv_dot(B[i], y[j], m);
            double left = (yy[j] - dv_forward(G, nt, r)) / (m - nt);
            s->bits[j] = (float)dv_bits((left < 0 ? 0 : left) * half[live[j]] * half[live[j]]);
        }
    }
    // Which channels to send, and which to work out? For each channel, its sets, the best first.
    by = malloc(sizeof(int32_t) * (ns + 1) * nl);
    mask = malloc(sizeof(uint32_t) * (ns + 1));
    for (int i = 0; i < ns; i++) { mask[i] = 0; for (int v = 0; v < sets[i].k; v++) mask[i] |= 1u << sets[i].p[v]; }
    int len[DV_MAXC];
    for (int j = 0; j < nl; j++) {
        int32_t *L = by + (int64_t)j * (ns + 1);
        int n = 0;
        for (int i = 0; i < ns; i++) if (sets[i].bits[j] + 0.1 * sets[i].k < fmin(alone[live[j]] - 0.8, 0.75 * alone[live[j]])) L[n++] = i;
        for (int i = 1; i < n; i++) {
            int v = L[i], k = i;
#define DV_COST(q) (sets[q].bits[j] + 0.1f * sets[q].k)
            for (; k > 0 && DV_COST(L[k - 1]) > DV_COST(v); k--) L[k] = L[k - 1];
            L[k] = v;
        }
        len[j] = n;
    }
    // Given the channels that are sent: the others in turn, the largest gain first, each from any that
    // are known by then; one that nothing gives is sent after all. Then changes to that choice are
    // tried, one channel or a pair at a time, for as long as they help.
    int set[DV_MAXC], order[DV_MAXC];
    uint32_t all = nl == 32 ? ~0u : (1u << nl) - 1, roots = all;
    double least = 1e300;
    for (int better = 1, first = 1; better;) {
        better = 0;
        uint32_t base = roots;
        for (int u = first ? -1 : 0; u < nl; u++) for (int v = u; v < nl; v++) {
            uint32_t R = u < 0 ? all : base ^ (1u << u) ^ (v == u ? 0 : 1u << v), A = R, left = all & ~R;
            double cost = 0;
            int n = 0;
            for (int j = 0; j < nl; j++) if (R >> j & 1) cost += alone[live[j]];
            while (left) {
                double gain = 0;
                int bj = -1, bs = -1;
                for (int j = 0; j < nl; j++) {
                    if (!(left >> j & 1)) continue;
                    const int32_t *L = by + (int64_t)j * (ns + 1);
                    for (int i = 0; i < len[j]; i++) if (!(mask[L[i]] & ~A)) {
                        double g = alone[live[j]] - DV_COST(L[i]);
                        if (g > gain) { gain = g; bj = j; bs = L[i]; }
                        break;
                    }
                }
                if (bj < 0) { bj = __builtin_ctz(left); cost += alone[live[bj]]; }
                else { set[bj] = bs; order[n++] = bj; cost += alone[live[bj]] - gain; }
                left &= ~(1u << bj); A |= 1u << bj;
            }
            if (cost < least - 0.01) {
                least = cost; bn = n; better = 1; roots = all;
                memcpy(bset, set, sizeof set); memcpy(border, order, sizeof order);
                for (int i = 0; i < n; i++) roots &= ~(1u << order[i]);
            }
            if (u < 0) break;
        }
        first = 0;
    }
    // now the degree of each, on more rows: a weight takes four bytes
fit:;
    int nd = 0;
    int64_t *many = malloc(sizeof(int64_t) * 4096);
    int mm = rows < 4096 ? (int)rows : 4096;
    for (int i = 0; i < mm; i++) many[i] = (rows - 1) * i / mm;
    for (int i = 0; i < bn; i++) {
        int y1 = border[i];
        const Set *q = nlike ? &one[bset[y1]] : &sets[bset[y1]];
        Derived best = {0}, d = {(uint8_t)live[y1], q->k, 0, {0}, 0, {0}, {0}, {0}};
        for (int v = 0; v < d.k; v++) { int c = live[q->p[v]]; d.p[v] = (uint8_t)c; d.mid[v] = (float)mid[c]; d.inv[v] = (float)(1 / half[c]); }
        double low = (alone[live[y1]] - 0.4) * (double)rows, bits = 0;
        for (int g = d.k == 1 ? 3 : 1; g <= (d.k == 1 ? 8 : d.k == 2 ? 6 : 4); g++) {
            d.deg = (uint8_t)g;
            double c = dv_fit(&d, X, many, mm) * (double)rows + 32 * dv_terms(d.k, g);
            if (c < low) { low = c; best = d; bits = (c - 32 * d.nt) / (double)rows; }
        }
        if (!best.k) continue;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "derived: %d from %d %d %d (%d), degree %d: %.2f bits, %.2f alone\n", best.y, best.p[0], best.k > 1 ? best.p[1] : -1, best.k > 2 ? best.p[2] : -1, best.k, best.deg, bits, alone[best.y]);
        out[nd++] = best;
    }
    free(many); free(sets); free(by); free(mask);
    return nd;
}

// The same, but asked about the same columns again it has the answer: the trial for text asks whether there are any, and then codes them.
// And what it found on a part of a table goes on to all of that table, if the part was at least an eighth of it. More rows tell more: on 43 MB of weather
// the rules of 224 KB took 5.6% more than those that a search of its own finds.
static __thread struct { int C, n; int64_t rows; Derived d[DV_MAXC]; } g_like;
static int dv_find(int64_t *const *X, int C, int64_t rows, Derived *out) {
    static __thread struct { uint64_t of; int n; Derived d[DV_MAXC]; } last;
    if (C < 3 || C > DV_MAXC || rows < 4 * DV_ROWS) return 0;
    uint64_t h = (uint64_t)rows * 64 + (uint64_t)C + 1;
    for (int c = 0; c < C; c++) for (int64_t r = 0; r < rows; r++) { h = (h ^ (uint64_t)X[c][r]) * 0x9E3779B97F4A7C15u; h ^= h >> 29; }
    if (h != last.of) {
        last.n = dv_search(X, C, rows, last.d, g_like.d, g_like.C == C && rows <= 8 * g_like.rows ? g_like.n : 0);
        last.of = h;
        g_like.n = 0;
    }
    memcpy(out, last.d, sizeof last.d);
    return last.n;
}

// Values that leave gaps: a sensor with a coarse scale, or numbers rounded to fewer places than are
// stored. Each value becomes its rank among those that occur. Returns how many occur, with the values
// in *vals, or 0 if there are few gaps.
// The ranks go on in words as wide as the values, which are signed: if they don't fit from 0 on, they start at the lowest one.
static inline int64_t dv_rank0(int64_t m, int bits) { return bits < 32 && m > (int64_t)1 << (bits - 1) ? (int64_t)1 << (bits - 1) : 0; }
static int64_t dv_ranks(int64_t *x, int64_t n, int64_t **vals, int bits) {
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (int64_t i = 0; i < n; i++) { lo = x[i] < lo ? x[i] : lo; hi = x[i] > hi ? x[i] : hi; }
    if (n < 256 || hi - lo < 16 || (uint64_t)hi - (uint64_t)lo > 1u << 20) return 0;
    int64_t R = hi - lo + 1, m = 0;
    int32_t *at = calloc(R, sizeof *at);
    for (int64_t i = 0; i < n; i++) at[x[i] - lo] = 1;
    for (int64_t v = 0; v < R; v++) m += at[v];
    // what it saves: the ranks lie closer than the values, where most of the values are
    int64_t *v = malloc(sizeof(int64_t) * m), k = 0;
    for (int64_t u = 0; u < R; u++) if (at[u]) { at[u] = (int32_t)k; v[k++] = u + lo; }
    double save = 0;
    const int64_t step = n < 1024 ? 1 : n / 1024;
    for (int64_t i = step; i < n; i += step) {
        double d = fabs((double)(x[i] - x[i - 1])), r = fabs((double)(at[x[i] - lo] - at[x[i - 1] - lo]));
        save += log2((d + 1) / (r + 1));
    }
    save = save / (double)(n / step) * (double)n;
    if (save < 1.2 * (double)m * log2(2 + 2 * (double)R / (double)m) + 0.05 * (double)n) { free(at); free(v); return 0; }
    const int64_t zero = dv_rank0(m, bits);
    for (int64_t i = 0; i < n; i++) x[i] = at[x[i] - lo] - zero;
    free(at);
    *vals = v;
    return m;
}
