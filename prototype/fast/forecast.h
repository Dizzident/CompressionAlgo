// What a number in a table should be, going by the numbers before it in its row and by those above it. Not for certain, as the relations of
// arith.h would have it, but nearly: then the first digits are clear, and the coder of digits is told where the next one lies.
//
// Each place in the rows has several forecasts, and the one that has erred least there lately is believed: the last value; a line, or a
// parabola, through the last ones; and two that are learned by least squares, with what is long past forgotten. One adds up the changes of the
// FC_K - 2 numbers before it in the row, each with its weight, so it finds that a total grows by what its parts do. The other does so with
// logarithms, so it finds products and ratios: what is per head, a price times an amount.
//
// It's all in doubles, by steps that every build does alike: hence the logarithm and its inverse, and that sums are added up in a fixed order.
// token.h includes this where no multiplication and addition may be fused.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#define FC_IN static __attribute__((always_inline)) inline

enum { FC_K = 16, FC_KINDS = 5 };
typedef double FcV __attribute__((vector_size(64)));
typedef struct { FcV P[FC_K][FC_K / 8], w[FC_K / 8], x[FC_K / 8]; int n; } __attribute__((aligned(64))) FcLsq;     // the inverse of the inputs' products, the weights, the inputs
typedef struct { int64_t last, by[15]; int points, n, turn; uint32_t was; float weight; uint8_t often[17][16]; } TkSteps;       // see token.h
typedef struct { FcLsq by[2]; double v0, v1, v2, mean; float err[FC_KINDS]; int n, wide; TkSteps steps; } __attribute__((aligned(64))) FcPlace;   // err: how far off each forecast was lately; wide: did it ever have more than 6 numbers before it?
typedef struct { double change[FC_K - 2], log[FC_K - 2]; int n; } FcRow;                                           // of the numbers before in this row, the last one first
typedef struct { double say[FC_KINDS], log0; int best, next; } FcSaid;

FC_IN double fc_sum(FcV a, FcV b) { a += b; return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])); }
static double fc_log(double v) {               // of |v|, and 0 for 0
    uint64_t b;
    v = fabs(v);
    if (!(v > 1e-300)) return 0;
    memcpy(&b, &v, 8);
    int e = (int)(b >> 52) - 1023;
    b = (b & 0xfffffffffffffull) | 1023ull << 52;
    double m;
    memcpy(&m, &b, 8);
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    const double t = (m - 1) / (m + 1), s = t * t;
    double y = 1.0 / 17;
    y = y * s + 1.0 / 15; y = y * s + 1.0 / 13; y = y * s + 1.0 / 11; y = y * s + 1.0 / 9; y = y * s + 1.0 / 7; y = y * s + 1.0 / 5; y = y * s + 1.0 / 3; y = y * s + 1.0;
    return e * 0.6931471805599453 + 2 * t * y;
}
static double fc_exp(double x) {               // for |x| <= 60
    const int k = (int)(x * 1.4426950408889634 + (x < 0 ? -0.5 : 0.5));
    const double r = x - k * 0.6931471805599453;
    double y = 1.0 / 39916800;
    y = y * r + 1.0 / 3628800; y = y * r + 1.0 / 362880; y = y * r + 1.0 / 40320; y = y * r + 1.0 / 5040; y = y * r + 1.0 / 720; y = y * r + 1.0 / 120; y = y * r + 1.0 / 24;
    y = y * r + 1.0 / 6; y = y * r + 0.5; y = y * r + 1; y = y * r + 1;
    const uint64_t b = (uint64_t)(k + 1023) << 52;
    double p;
    memcpy(&p, &b, 8);
    return y * p;
}
FC_IN double fc_ask(const FcLsq *q) { // the inputs, times their weights
    return fc_sum(q->w[0] * q->x[0], q->w[1] * q->x[1]);
}
#if defined(__AVX2__) && !defined(__AVX512F__)
#include <immintrin.h>
// The same as below by halves, which the compiler would take apart number by number.
FC_IN double fc_sum4(__m256d a, __m256d b) { double t[4]; _mm256_storeu_pd(t, _mm256_add_pd(a, b)); return (t[0] + t[1]) + (t[2] + t[3]); }
FC_IN void fc_learn_n(FcLsq *q, double y, const int used) {
    if (!q->n++) { memset(q->w, 0, sizeof q->w); memset(q->P, 0, sizeof q->P); }
    const double *const x = (const double *)q->x;
    double *const w = (double *)q->w;
    __m256d g[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    for (int i = 0; i < used; i++) {
        double *const row = (double *)q->P[i];
        if (__builtin_expect(row[i] == 0, 0) && x[i] != 0) row[i] = 1000 / (x[i] * x[i]);
        const __m256d v = _mm256_set1_pd(x[i]);
#pragma GCC unroll 4
        for (int k = 0; k < used / 4; k++) g[k] = _mm256_add_pd(g[k], _mm256_mul_pd(_mm256_load_pd(row + 4 * k), v));
    }
    __m256d a[4], b[4];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) { const __m256d in = _mm256_load_pd(x + 4 * k); a[k] = _mm256_mul_pd(in, g[k]); b[k] = _mm256_mul_pd(_mm256_load_pd(w + 4 * k), in); }
    const double d = FC_KEEP + fc_sum4(_mm256_add_pd(a[0], a[2]), _mm256_add_pd(a[1], a[3])), e = (y - fc_sum4(_mm256_add_pd(b[0], b[2]), _mm256_add_pd(b[1], b[3]))) / d;
    if (!(d > 0) || !(d < 1e30) || !(fabs(e) < 1e30)) { q->n = 0; return; }
    const double up = 1 / FC_KEEP, over = up / d;
    double own[16] __attribute__((aligned(32)));
    __m256d by[4];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
        _mm256_store_pd(w + 4 * k, _mm256_add_pd(_mm256_load_pd(w + 4 * k), _mm256_mul_pd(g[k], _mm256_set1_pd(e))));
        _mm256_store_pd(own + 4 * k, g[k]); by[k] = _mm256_mul_pd(g[k], _mm256_set1_pd(over));
    }
    for (int i = 0; i < used; i++) {
        double *const row = (double *)q->P[i];
        const __m256d v = _mm256_set1_pd(own[i]);
#pragma GCC unroll 4
        for (int k = 0; k < used / 4; k++) _mm256_store_pd(row + 4 * k, _mm256_sub_pd(_mm256_mul_pd(_mm256_load_pd(row + 4 * k), _mm256_set1_pd(up)), _mm256_mul_pd(by[k], v)));
    }
}
#else
// The inputs came to y. Of the inputs, only the first `used` were ever anything but 0: 8 or 16.
FC_IN void fc_learn_n(FcLsq *q, double y, const int used) {
    if (!q->n++) { memset(q->w, 0, sizeof q->w); memset(q->P, 0, sizeof q->P); }
    const double *const x = (const double *)q->x;
    FcV g0 = {0}, g1 = {0};
    for (int i = 0; i < used; i++) {
        double *const own = (double *)q->P[i] + i;
        if (__builtin_expect(*own == 0, 0) && x[i] != 0) *own = 1000 / (x[i] * x[i]);     // the first time that this one isn't 0
        g0 += q->P[i][0] * x[i]; if (used > 8) g1 += q->P[i][1] * x[i];                   // P is symmetric: its rows are its columns
    }
    const double d = FC_KEEP + fc_sum(q->x[0] * g0, q->x[1] * g1), e = (y - fc_ask(q)) / d;
    if (!(d > 0) || !(d < 1e30) || !(fabs(e) < 1e30)) { q->n = 0; return; }
    q->w[0] += g0 * e; q->w[1] += g1 * e;
    const double up = 1 / FC_KEEP, over = up / d;
    const FcV k0 = g0 * over, k1 = g1 * over;
    for (int i = 0; i < used; i++) { const double g = i < 8 ? g0[i & 7] : g1[i & 7]; q->P[i][0] = q->P[i][0] * up - k0 * g; if (used > 8) q->P[i][1] = q->P[i][1] * up - k1 * g; }
}
#endif
static __attribute__((noinline)) void fc_learn_8(FcLsq *q, double y) { fc_learn_n(q, y, 8); }
static __attribute__((noinline)) void fc_learn_16(FcLsq *q, double y) { fc_learn_n(q, y, 16); }
// The forecasts for the number that comes at place p.
static void fc_say(FcPlace *p, const FcRow *r, FcSaid *s) {
    double *const x = (double *)p->by[0].x, *const l = (double *)p->by[1].x;
    s->log0 = fc_log(p->v0);
    x[0] = p->v0 - p->v1; x[1] = p->mean - p->v0; l[0] = s->log0; l[1] = 1;
    memcpy(x + 2, r->change, sizeof r->change); memcpy(l + 2, r->log, sizeof r->log);
    s->say[0] = p->v0;
    s->say[1] = 2 * p->v0 - p->v1;
    s->say[2] = 3 * p->v0 - 3 * p->v1 + p->v2;
    s->say[3] = p->by[0].n > 2 ? p->v0 + fc_ask(&p->by[0]) : p->v0;
    s->say[4] = p->v0;
    if (p->by[1].n > 2 && p->v0 != 0) { const double y = fc_ask(&p->by[1]); if (fabs(y) <= 60) s->say[4] = p->v0 < 0 ? -fc_exp(y) : fc_exp(y); }
    for (int k = 1; k < FC_KINDS; k++) if (!(fabs(s->say[k]) < 1e22)) s->say[k] = p->v0;
    int best = 0;
    if (p->n > 3) for (int k = 1; k < FC_KINDS; k++) if (p->err[k] < p->err[best] * 0.9f) best = k;
    int next = !best;
    if (p->n > 3) for (int k = 1; k < FC_KINDS; k++) if (k != best && p->err[k] < p->err[next]) next = k;
    s->best = best; s->next = next;
}
FC_IN void fc_push(FcRow *r, double change, double log) {
    for (int k = FC_K - 3; k > 0; k--) r->change[k] = r->change[k - 1];
    for (int k = FC_K - 3; k > 0; k--) r->log[k] = r->log[k - 1];
    r->change[0] = change; r->log[0] = log; r->n++;
}
FC_IN void fc_next(FcPlace *p, FcRow *r, double change, double v, double log) {
    p->mean += p->n ? (v - p->mean) * (p->n < 8 ? 0.25 : 0.0625) : v;
    p->v2 = p->n > 1 ? p->v1 : v; p->v1 = p->n ? p->v0 : v; p->v0 = v; p->n += p->n < 1000;
    fc_push(r, change, log);
}
// The number at p was v, and no forecast was asked for: the token was guessed. To learn from these as well takes longer and gives nothing.
static void fc_passed(FcPlace *p, FcRow *r, double v) { fc_next(p, r, p->n ? v - p->v0 : 0, v, fc_log(v)); }
// The number at p was v, and s had been said.
static void fc_seen(FcPlace *p, FcRow *r, const FcSaid *s, double v) {
    const float rate = p->n < 2 ? 1.0f : p->n < 7 ? 1.0f / (float)p->n : 0.15f;
    const double y = p->n ? v - p->v0 : 0, log = fc_log(v);
    for (int k = 0; k < FC_KINDS; k++) {
        const double q = fabs(v - s->say[k]);
        float t = (float)(q < 1e15 ? q : 1e15);
        const float most = 8 * p->err[k] + 1e-6f;       // where another series begins, one jump shouldn't count for all that follow
        if (p->n > 8 && t > most) t = most;
        p->err[k] += (t - p->err[k]) * rate;
    }
    p->wide |= r->n > 6;
    if (p->n > 2) {
        void (*const learn)(FcLsq *, double) = p->wide ? fc_learn_16 : fc_learn_8;
        if (p->n < 12 || fabs(y) < 10 * ((double)p->err[0] + 1e-9)) learn(&p->by[0], y);
        if (v != 0 && p->v0 != 0) learn(&p->by[1], log);
    }
    fc_next(p, r, y, v, log);
}
