// Hidden spectra. Sound that has been through a lossy codec is a sum of overlapping blocks, each the
// transform of small whole numbers times a smooth curve. The samples hide this well, but at the right
// place, with the right window, the transform shows it: every coefficient falls on a multiple of its
// step. This finds the blocks from the samples alone, then the curves and the whole numbers.
#pragma once
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "coder.h"

// Many transforms at once, one to a lane of a vector.
#define LPF 16
#define LPD 8
typedef float vf __attribute__((vector_size(4 * LPF)));
typedef double vd __attribute__((vector_size(8 * LPD)));
typedef int32_t vi __attribute__((vector_size(4 * LPF)));
typedef uint8_t vq __attribute__((vector_size(LPF)));
#define LP_LONG 1024     // coefficients of a long block
#define LP_SHORT 128     // and of a short one
#define LP_GRID 64       // the centers of blocks lie on a grid this fine
#ifndef LP_BEAM
#define LP_BEAM 3        // the most levels at a post that lines go on from
#endif
#ifndef LP_BEAM2
#define LP_BEAM2 24      // the same for a block that this did not solve
#endif
#ifndef LP_FIRST
#define LP_FIRST 64      // the same at the first post
#endif
#ifndef LP_WIDE
#define LP_WIDE 8       // those less likely than the best by this many nats are given up
#endif
#ifndef LP_DEAD
#define LP_DEAD 20       // and so are lines
#endif
#ifndef LP_GONE
#define LP_GONE 4       // a start is given up after so many lines that fail at once
#endif
#ifndef LP_NEAR
#define LP_NEAR 128      // up to here lines are checked every 4 coefficients
#endif
#ifndef LP_LEAST
#define LP_LEAST 1.0f    // the least step that is looked for
#endif

typedef struct {
    float slope[2][LP_LONG];                       // the windows' rising halves
    float twf[2][LP_LONG], tcf[2][LP_LONG];        // sin and cos before and after the FFT
    double sloped[2][LP_LONG], twd[2][LP_LONG], tcd[2][LP_LONG];
    float wf[2 * 512], wfi[2 * 512];               // the FFT's roots, a size after another
    double wd[2 * 512], wdi[2 * 512];
    int rev[2][512];
    double step[256];                              // the ladder of steps, for a long block
    float stepf[256];
    float sst[2][256 + 48], sin[2][256 + 48];      // steps of a short and a long block, and 1 / them, from level -16 on
    float win[2][4][2 * LP_LONG];                  // the whole windows, by the types of the block and of those on both sides
} LapTab;
static LapTab *LAP;

static inline int lp_m(int t) { return t ? LP_LONG : LP_SHORT; }
// The window of a block of type t between blocks of types l and r, at n of its 2 M samples.
static inline float lap_win(const LapTab *T, int t, int l, int r, int n) {
    int M = lp_m(t), side = n < M ? l : r, h = side && t ? LP_LONG : LP_SHORT;
    if (n >= M) n = 2 * M - 1 - n;
    n -= (M - h) / 2;
    return n < 0 ? 0 : n >= h ? 1 : T->slope[h == LP_LONG][n];
}
// The C library's sin(), cos() and pow() may round differently elsewhere, and restoring has to find the same samples. These use only what every processor rounds alike.
static double lp_sine(double x) {                        // for x from -pi to pi, to about 1e-16
    if (x > M_PI / 2) x = M_PI - x;
    if (x < -M_PI / 2) x = -M_PI - x;
    double sum = 0;
    for (int k = 27; k > 1; k -= 2) sum = (1 + sum) * (-x * x / (k * (k - 1)));
    return x + x * sum;
}
static double lp_cosine(double x) { return x < 0 ? lp_sine(x + M_PI / 2) : lp_sine(M_PI / 2 - x); }
static double lp_tens(int k, int parts) {                // 10^(k / parts), for k / parts from -8 to 8
    const double x = k * 2.302585092994045684 / parts / 64;
    double sum = 1;
    for (int i = 16; i > 0; i--) sum = 1 + sum * x / i;
    for (int i = 0; i < 6; i++) sum *= sum;
    return sum;
}
static void lap_init(void) {
    if (LAP) return;
    LapTab *T = calloc(1, sizeof *T);
    for (int t = 0; t < 2; t++) {
        int M = lp_m(t);
        for (int n = 0; n < M; n++) {
            double s = lp_sine(M_PI * (n + 0.5) / (2 * M));
            T->sloped[t][n] = lp_sine(M_PI / 2 * s * s);
            T->slope[t][n] = (float)T->sloped[t][n];
        }
        for (int n = 0; n < M / 2; n++) {
            double a = -M_PI * (8 * n + 1) / (8.0 * M);
            T->tcd[t][n] = lp_cosine(a); T->twd[t][n] = lp_sine(a);
            T->tcf[t][n] = (float)lp_cosine(a); T->twf[t][n] = (float)lp_sine(a);
            int bits = t ? 9 : 6, r = 0;
            for (int b = 0; b < bits; b++) r |= ((n >> b) & 1) << (bits - 1 - b);
            T->rev[t][n] = r;
        }
    }
    for (int h = 1; h < 512; h *= 2) for (int k = 0; k < h; k++) {
        T->wd[h + k] = lp_cosine(-M_PI * k / h); T->wdi[h + k] = lp_sine(-M_PI * k / h);
        T->wf[h + k] = (float)T->wd[h + k]; T->wfi[h + k] = (float)T->wdi[h + k];
    }
    for (int i = 0; i < 256; i++) T->step[i] = 32768 * sqrt(LP_LONG / 2.0) * lp_tens(7 * (i - 255), 256);
    for (int i = 0; i < 256; i++) T->stepf[i] = (float)T->step[i];
    for (int t = 0; t < 2; t++) for (int i = 0; i < 256 + 48; i++) {
        double v = 32768 * sqrt(lp_m(t) / 2.0) * lp_tens(7 * (i - 16 - 255), 256);
        T->sst[t][i] = (float)v; T->sin[t][i] = (float)(1 / v);
    }
    for (int t = 0; t < 2; t++) for (int lr = 0; lr < 4; lr++) for (int n = 0; n < 2 * lp_m(t); n++) T->win[t][lr][n] = lap_win(T, t, lr >> 1, lr & 1, n);
    LAP = T;
}

// One number in all lanes, the smaller of two, and where a is the larger one it instead of b. What compares or spreads 64 bytes is written out in halves for a processor that has only 32,
// as the compiler would take it apart number by number.
#if defined(__AVX2__) && !defined(__AVX512F__)
static inline __m256 lp_half(vf v, int k) { union { vf v; __m256 h[2]; } u; u.v = v; return u.h[k]; }
static inline vf lp_two(__m256 a, __m256 b) { union { vf v; __m256 h[2]; } u; u.h[0] = a; u.h[1] = b; return u.v; }
static inline vf lp_all(float v) { const __m256 a = _mm256_set1_ps(v); return lp_two(a, a); }
static inline vf lp_min(vf a, vf b) { return lp_two(_mm256_min_ps(lp_half(a, 0), lp_half(b, 0)), _mm256_min_ps(lp_half(a, 1), lp_half(b, 1))); }
static inline vf lp_more(vf a, vf b) { return lp_two(_mm256_max_ps(lp_half(a, 0), lp_half(b, 0)), _mm256_max_ps(lp_half(a, 1), lp_half(b, 1))); }
static inline vi lp_near(vf a, float most) {                 // -1 where a lies between -most and most
    #define F(k) _mm256_castps_si256(_mm256_and_ps(_mm256_cmp_ps(lp_half(a, k), _mm256_set1_ps(most), _CMP_LT_OQ), _mm256_cmp_ps(lp_half(a, k), _mm256_set1_ps(-most), _CMP_GT_OQ)))
    union { vi v; __m256i h[2]; } u;
    u.h[0] = F(0); u.h[1] = F(1);
    return u.v;
    #undef F
}
static inline vd lp_alld(double v) { union { vd v; __m256d h[2]; } u; u.h[0] = u.h[1] = _mm256_set1_pd(v); return u.v; }
#define LP_V vf
#define LP_D vd
#else
#define lp_all(v) (v)
#define lp_alld(v) (v)
#define LP_V float
#define LP_D double
static inline vf lp_min(vf a, vf b) { vi m = a < b; return (vf)(((vi)a & m) | ((vi)b & ~m)); }
static inline vf lp_more(vf a, vf b) { vi m = a > b; return (vf)(((vi)a & m) | ((vi)b & ~m)); }
static inline vi lp_near(vf a, float most) { return (vi)(a < most) & (vi)(a > -most); }
#endif

// The DCT-IV of M values in each lane, by a complex FFT of M / 2; its own inverse.
#define DCT4(NAME, V, S, B, ALL, TC, TW, WR, WI)                                                            \
    static void NAME(V *u, int t) {                                                                    \
        const LapTab *T = LAP;                                                                         \
        int M = lp_m(t), H = M / 2;                                                                    \
        V re[512], im[512];                                                                            \
        const B g = ALL((S)sqrt(2.0 / M));                                                                \
        for (int n = 0; n < H; n++) {                                                                  \
            V a = u[2 * n], b = u[M - 1 - 2 * n];                                                      \
            B c = ALL(T->TC[t][n]), s = ALL(T->TW[t][n]);                                                        \
            int r = T->rev[t][n];                                                                      \
            re[r] = (a * c - b * s) * g; im[r] = (a * s + b * c) * g;                                  \
        }                                                                                              \
        int h = 1;                                                                                     \
        if (t) {   /* an odd number of doublings: one alone, the rest in pairs */                      \
            for (int i = 0; i < H; i += 2) {                                                           \
                V a = re[i], b = im[i], c = re[i + 1], d = im[i + 1];                                  \
                re[i] = a + c; im[i] = b + d; re[i + 1] = a - c; im[i + 1] = b - d;                    \
            }                                                                                          \
            h = 2;                                                                                     \
        }                                                                                              \
        for (; h < H; h *= 4)                                                                          \
            for (int k = 0; k < h; k++) {                                                              \
                B w1r = ALL(T->WR[h + k]), w1i = ALL(T->WI[h + k]), w2r = ALL(T->WR[2 * h + k]), w2i = ALL(T->WI[2 * h + k]); \
                for (int i = k; i < H; i += 4 * h) {                                                   \
                    V ar = re[i], ai = im[i], br = re[i + h], bi = im[i + h];                          \
                    V cr = re[i + 2 * h], ci = im[i + 2 * h], dr = re[i + 3 * h], di = im[i + 3 * h];  \
                    V xr = br * w1r - bi * w1i, xi = br * w1i + bi * w1r;                              \
                    V yr = dr * w1r - di * w1i, yi = dr * w1i + di * w1r;                              \
                    V pr = ar + xr, pi = ai + xi, qr = ar - xr, qi = ai - xi;                          \
                    V rr = cr + yr, ri = ci + yi, sr = cr - yr, si = ci - yi;                          \
                    V er = rr * w2r - ri * w2i, ei = rr * w2i + ri * w2r;                              \
                    V fr = sr * w2r - si * w2i, fi = sr * w2i + si * w2r; /* times -i */               \
                    re[i] = pr + er; im[i] = pi + ei; re[i + 2 * h] = pr - er; im[i + 2 * h] = pi - ei; \
                    re[i + h] = qr + fi; im[i + h] = qi - fr; re[i + 3 * h] = qr - fi; im[i + 3 * h] = qi + fr; \
                }                                                                                      \
            }                                                                                          \
        for (int k = 0; k < H; k++) {                                                                  \
            B c = ALL(T->TC[t][k]), s = ALL(T->TW[t][k]);                                                        \
            u[2 * k] = re[k] * c - im[k] * s;                                                          \
            u[M - 1 - 2 * k] = -(re[k] * s + im[k] * c);                                               \
        }                                                                                              \
    }
DCT4(dct4f, vf, float, LP_V, lp_all, tcf, twf, wf, wfi)
DCT4(dct4d, vd, double, LP_D, lp_alld, tcd, twd, wd, wdi)

// Turns 16 rows of 16 floats, `stride` apart, into columns.
static inline void lp_turn(const float *in, int stride, vf *out) {
    vf a[LPF], b[LPF];
    for (int i = 0; i < LPF; i++) memcpy(&a[i], in + (int64_t)i * stride, sizeof(vf));
#if defined(__AVX2__) && !defined(__AVX512F__)
    // four squares of 8 by 8
    for (int c = 0; c < 2; c++) for (int r = 0; r < 2; r++) {
        __m256 x[8], y[8];
        for (int i = 0; i < 8; i++) x[i] = lp_half(a[8 * r + i], c);
        for (int i = 0; i < 4; i++) { y[2 * i] = _mm256_unpacklo_ps(x[2 * i], x[2 * i + 1]); y[2 * i + 1] = _mm256_unpackhi_ps(x[2 * i], x[2 * i + 1]); }
        for (int i = 0; i < 8; i += 4) {
            x[i] = _mm256_shuffle_ps(y[i], y[i + 2], 0x44); x[i + 1] = _mm256_shuffle_ps(y[i], y[i + 2], 0xee);
            x[i + 2] = _mm256_shuffle_ps(y[i + 1], y[i + 3], 0x44); x[i + 3] = _mm256_shuffle_ps(y[i + 1], y[i + 3], 0xee);
        }
        for (int i = 0; i < 4; i++) { _mm256_store_ps((float *)&b[8 * c + i] + 8 * r, _mm256_permute2f128_ps(x[i], x[i + 4], 0x20)); _mm256_store_ps((float *)&b[8 * c + 4 + i] + 8 * r, _mm256_permute2f128_ps(x[i], x[i + 4], 0x31)); }
    }
    for (int i = 0; i < LPF; i++) out[i] = b[i];
#else
    static const vi lo = {0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23};
    static const vi hi = {8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
    for (int pass = 0; pass < 2; pass++) {   // four perfect shuffles
        for (int i = 0; i < 8; i++) { b[2 * i] = __builtin_shuffle(a[i], a[i + 8], lo); b[2 * i + 1] = __builtin_shuffle(a[i], a[i + 8], hi); }
        for (int i = 0; i < 8; i++) { a[2 * i] = __builtin_shuffle(b[i], b[i + 8], lo); a[2 * i + 1] = __builtin_shuffle(b[i], b[i + 8], hi); }
    }
    for (int i = 0; i < LPF; i++) out[i] = a[i];
#endif
}

// The coefficients of the blocks of type t centered at x[at[i]], each lane its own; x must reach far
// enough on both sides.
static void lap_forward(const float *x, const int64_t *at, int t, const uint8_t *l, const uint8_t *r, vf *u) {
    int M = lp_m(t);
    static __thread float fold[LPF][LP_LONG];
    for (int i = 0; i < LPF; i++) {
        const float *s = x + at[i] - M, *w = LAP->win[t][l[i] * 2 + r[i]];
        float *f = fold[i];
        for (int n = 0; n < M / 2; n++) f[n] = -s[3 * M / 2 - 1 - n] * w[3 * M / 2 - 1 - n] - s[3 * M / 2 + n] * w[3 * M / 2 + n];
        for (int n = 0; n < M / 2; n++) f[M / 2 + n] = s[n] * w[n] - s[M - 1 - n] * w[M - 1 - n];
    }
    for (int n = 0; n < M; n += LPF) lp_turn(fold[0] + n, LP_LONG, u + n);
    dct4f(u, t);
}

static inline float lp_log(float x) {   // natural, to about 0.0005
    int32_t i;
    float m;
    memcpy(&i, &x, 4);
    float e = (float)((i >> 23) - 127);
    i = (i & 0x7fffff) | 0x3f800000;
    memcpy(&m, &i, 4);
    return (e + (m - 1) * (1 + (m - 2) * ((-0.0832578f * m + 0.4108875f) * m - 0.7686505f))) * 0.693147f;
}
static inline vf lp_logv(vf x) {
    vi i = (vi)x;
    vf e = __builtin_convertvector((i >> 23) - 127, vf), m = (vf)((i & 0x7fffff) | 0x3f800000);
    return (e + (m - 1) * (1 + (m - 2) * ((-0.0832578f * m + 0.4108875f) * m - 0.7686505f))) * 0.693147f;
}
static inline float lp_max(vf a) { float m = a[0]; for (int i = 1; i < LPF; i++) m = a[i] > m ? a[i] : m; return m; }

static inline int lap_level(float step, float base) { return (int)(log2f(step / base) * 11.00955f); }   // 256 / 7 log10(2)

// How much better the best step explains the n sizes a of coefficients than a smooth density of their
// mean does, in nats: whole numbers of a mean of lam / step, then what the rounding of the samples
// left of each, whose spread is 0.29. Steps are tried from `low` up to the largest size, 16 at once;
// along the coefficients they may change by a slope, in eighths of a level each.
static inline float lap_best(const float *a, int n, int t, float sum, float most, float low, const int *slopes, int ns) {
    const float base = LAP->sst[t][16], lam = sum / (float)n + 0.3f;
    int i0 = lap_level(low, base), i1 = lap_level(most * 1.05f, base) + 1;
    i0 = i0 < 0 ? 0 : i0; i1 = i1 > 255 ? 255 : i1;
    const LP_V lam8 = lp_all(lam);
    vf best = (vf){0} - 1e9f;
    for (int i = i0; i <= i1; i += LPF) {
        vf in, u;
        memcpy(&in, LAP->sin[t] + 16 + i, sizeof in);
        u = lam8 * in;
        const vf inv = 1 / (u + 0.15f), all = lp_all((float)n) * (0.285f - lp_logv(1 + 2 * u));   // 0.285 = -log(0.3 sqrt(2 pi))
        for (int s = 0; s < ns; s++) {
            vf ll = all;
            for (int j = 0; j < n; j++) {
                const LP_V aj = lp_all(a[j]);
                int at = 16 + i + (ns > 1 ? ((slopes[s] * j + 32) >> 3) - 4 : 0);
                vf st;
                memcpy(&st, LAP->sst[t] + at, sizeof st); memcpy(&in, LAP->sin[t] + at, sizeof in);
                vf q = __builtin_convertvector(__builtin_convertvector(aj * in + 0.5f, vi), vf), d = aj - q * st;
                vf e = d * d * (0.5f / (0.3f * 0.3f));
                ll -= lp_min(e, 5.7f + 0.05f * e) + (ns > 1 ? q / (lam8 * in + 0.15f) : q * inv);
            }
            best = lp_more(ll, best);
        }
    }
    return lp_max(best) + (float)n * lp_log(2 * lam) + sum / lam;
}

// How much better a lattice explains a block's coefficients than a smooth density does: for each 16
// of them, one such band in `skip`, the best step of the ladder. About 0 for a block that is not
// there. The curve of a short block is steeper: there its zeros come first, which are as rare as 0.9
// in lam elsewhere, then, if they don't settle it, steps that change along each 8. The coefficients
// are c[0], c[stride] and so on.
static float lap_score(const float *c, int stride, int t, int skip) {
    float a[LP_LONG], total = 0;
    if (!t) {
        float zeros = 0;
        for (int k = 0; k < LP_SHORT; k++) a[k] = fabsf(c[k * stride]);
        for (int k = 4; k < LP_SHORT - 4; k++) {   // only where those on both sides are large
            float x = a[k - 1] + a[k - 2] + a[k - 3] + a[k - 4], y = a[k + 1] + a[k + 2] + a[k + 3] + a[k + 4], lam = (x < y ? x : y) / 4;
            if (lam < 6) continue;
            zeros += a[k] < 0.9f ? lp_log(0.222f * lam) : -0.223f + 0.9f / lam;
        }
        if (zeros > 20) return zeros;
        static const int slopes[] = {-6, -4, -2, 0, 2, 4};
        for (int k = 0; k < LP_SHORT; k += 8) {
            float sum = 0, most = 0;
            for (int i = 0; i < 8; i++) { sum += a[k + i]; most = a[k + i] > most ? a[k + i] : most; }
            if (most < 1.5f) continue;
            float lam = sum / 8 + 0.3f, best = lap_best(a + k, 8, 0, sum, most, lam / 30 > 2 ? lam / 30 : 2, slopes, 6) - 7;
            if (best > 0) total += best;
        }
        return total > zeros ? total : zeros;
    }
    for (int k = 16; k < LP_LONG; k += 16 * skip) {
        float sum = 0, most = 0;
        for (int i = 0; i < 16; i++) { a[i] = fabsf(c[(k + i) * stride]); sum += a[i]; most = a[i] > most ? a[i] : most; }
        if (most < 1.5f) continue;                       // nothing here
        // steps from a fortieth of the mean, and no less than the rounding hides
        float lam = sum / 16 + 0.3f, best = lap_best(a, 16, 1, sum, most, lam / 40 > 1.3f ? lam / 40 : 1.3f, NULL, 1) - 6;
        if (best > 0) total += best;
    }
    return total;
}

// ---------------------------------------------------------------- finding the blocks
typedef struct { int64_t c; uint8_t t, l, r; } LapBlk;   // its center, its type and its neighbors'

// Coefficients that were computed ahead, a batch at a time: blocks tend to follow one another.
enum { LP_RING = 8 };
typedef struct {
    int64_t at[LP_RING][LPF];
    int8_t kind[LP_RING][LPF];     // l * 2 + r for long blocks, 4 for short ones
    vf u[LP_RING][LP_LONG];
    int next;
} LapRing;

static float lap_try(LapRing *g, const float *x, int64_t n, int64_t c, int kind, int dir, int skip) {
    int t = kind < 4, M = lp_m(t);
    const int less = (LP_LONG - LP_SHORT) / 2;   // a short slope leaves this much of a side unused
    if (c < M - (t && !(kind & 2) ? less : 0) || c + M - (t && !(kind & 1) ? less : 0) > n) return -1;
    for (int b = 0; b < LP_RING; b++) for (int i = 0; i < LPF; i++)
        if (g->at[b][i] == c && g->kind[b][i] == kind) return lap_score((float *)g->u[b] + i, LPF, t, skip);
    int b = g->next, near = dir > 0 ? kind >> 1 : kind & 1;   // the type of the neighbor that is known
    uint8_t l[LPF], r[LPF];
    g->next = (b + 1) % LP_RING;
    for (int i = 0; i < LPF; i++) {
        int64_t at = c + dir * (t ? (i >> 1) * (near ? LP_LONG : LP_SHORT) : i * LP_SHORT);
        l[i] = (uint8_t)(!t ? 0 : dir > 0 ? near : i & 1); r[i] = (uint8_t)(!t ? 0 : dir > 0 ? i & 1 : near);
        if (at + M > n + LP_LONG || at - M < -LP_LONG) at = c;
        g->at[b][i] = at;
        g->kind[b][i] = (int8_t)(t ? l[i] * 2 + r[i] : 4);
    }
    lap_forward(x, g->at[b], t, l, r, g->u[b]);
    for (int i = 0; i < LPF; i++) if (g->at[b][i] == c && g->kind[b][i] == kind) return lap_score((float *)g->u[b] + i, LPF, t, skip);
    return -1;
}

// Follows the blocks from a long one centered at c0, forward or backward (dir), between x[lo] and
// x[hi]: the path of centers and types whose blocks score best. A path 60 nats behind the best is
// given up. Returns the number of blocks up to the last that is there, the nearest first; out has
// room for (hi - lo) / 128 + 2.
static int lap_follow(LapRing *g, const float *x, int64_t lo, int64_t hi, int64_t c0, int dir, LapBlk *out, float *score) {
    int64_t P = (dir > 0 ? hi - c0 : c0 - lo) / LP_GRID + 1;
    float *V = malloc(sizeof(float) * P * 4);
    uint8_t *from = calloc(P * 4, 1);          // the state before, 4 for the start
    for (int64_t i = 0; i < P * 4; i++) V[i] = -1e9f;
    V[1 * 2 + 1] = 0; from[3] = 4; V[0 * 2 + 1] = 0; from[1] = 4;   // a state: the type of the block before * 2 + its own
    float top = 0;
    int64_t endp = 0;
    int ends = 3;
    x += lo;
    for (int64_t p = 0; p < P && p - endp < 16 * 12; p++)
        for (int st = 0; st < 4; st++) {
            float v = V[p * 4 + st];
            if (v < top - 60) continue;
            int before = st >> 1, t = st & 1;
            int64_t c = c0 + dir * p * LP_GRID - lo;
            for (int after = 0; after < 2; after++) {
                float s = lap_try(g, x, hi - lo, c, !t ? 4 : dir > 0 ? before * 2 + after : after * 2 + before, dir, t ? 3 : 1);
                if (s < 0) continue;
                s = v + (t ? 3 * s : s - 2);        // where nothing shows, long blocks are likelier
                int64_t p2 = p + (lp_m(t) + lp_m(after)) / 2 / LP_GRID;
                if (s > top + 20) { top = s; endp = p; ends = st | after << 2; }
                if (p2 < P && s > V[p2 * 4 + t * 2 + after]) { V[p2 * 4 + t * 2 + after] = s; from[p2 * 4 + t * 2 + after] = (uint8_t)st; }
            }
        }
    // back from the last block that was there
    int cnt = 0, st = ends & 3, after = ends >> 2;
    for (int64_t p = endp; top > 0;) {
        int before = st >> 1, t = st & 1, f = from[p * 4 + st];
        out[cnt++] = (LapBlk){c0 + dir * p * LP_GRID, (uint8_t)t, (uint8_t)(dir > 0 ? before : after), (uint8_t)(dir > 0 ? after : before)};
        if (f == 4) break;
        p -= (lp_m(t) + lp_m(before)) / 2 / LP_GRID;
        after = t; st = f;
    }
    for (int i = 0; i < cnt / 2; i++) { LapBlk s = out[i]; out[i] = out[cnt - 1 - i]; out[cnt - 1 - i] = s; }
    free(V); free(from);
    *score = top;
    return cnt;
}

// A long block centered in x[b .. b + LP_LONG), or -1. *sign is the best score seen.
static int64_t lap_sync(const float *x, int64_t n, int64_t b, float *sign) {
    if (b < LP_LONG || b + 2 * LP_LONG > n) return -1;
    static __thread vf u[LP_LONG];
    static __thread float col[LP_LONG][LP_LONG];
    enum { SKIP = 3 };
    int zero[LP_LONG], hist[LP_LONG + 1] = {0};
    for (int o = 0; o < LP_LONG; o += LPF) {
        int64_t c[LPF];
        uint8_t one[LPF];
        for (int i = 0; i < LPF; i++) { c[i] = b + o + i; one[i] = 1; }
        lap_forward(x, c, 1, one, one, u);
        vi z = {0};
        for (int k = 0; k < LP_LONG; k++) z -= lp_near(u[k], 0.8f);
        for (int i = 0; i < LPF; i++) { zero[o + i] = z[i]; hist[z[i]]++; }
        for (int k = 16; k < LP_LONG; k += 16 * SKIP) {          // only the bands that count below
            vf q[LPF];
            lp_turn((float *)(u + k), LPF, q);
            for (int i = 0; i < LPF; i++) memcpy(col[o + i] + k, &q[i], sizeof(vf));
        }
    }
    // the eighth of them in which the most coefficients vanish
    int bar = LP_LONG, above = 0;
    while (bar > 0 && (above += hist[bar]) < LP_LONG / 8) bar--;
    float best = 20;
    int64_t at = -1;
    for (int o = 0; o < LP_LONG; o++) {
        if (zero[o] < bar) continue;
        float s = lap_score(col[o], 1, 1, SKIP);
        *sign = s > *sign ? s : *sign;
        if (s > best) { best = s; at = b + o; }
    }
    return at;
}

// All runs of blocks: blk has room for n / 64 + 64. run[i] is where the i-th begins. Returns how many.
static int lap_find(const int16_t *in, int64_t n, LapBlk *blk, int *run, int most) {
    lap_init();
    enum { PAD = 4096 };
    float *x = calloc(n + 2 * PAD, sizeof(float));
    for (int64_t i = 0; i < n; i++) x[i + PAD] = in[i];
    LapRing *g = aligned_alloc(64, (sizeof *g + 63) & ~63ull);
    memset(g, 0, sizeof *g);
    LapBlk *tmp = malloc(sizeof(LapBlk) * (n / LP_SHORT + 8));
    int runs = 0, fails = 0, total = 0;
    int64_t pos = 0;           // samples before it are settled
    run[0] = 0;
    float sign = 0;            // blocks with a short neighbor show a little under the wrong window
    for (int64_t b = LP_LONG; b + 2 * LP_LONG <= n && runs < most && fails < (sign > 14 ? 24 : 4);) {
        int64_t c = lap_sync(x + PAD, n, b, &sign);
        if (c >= 0) {
            float back = 0, on = 0;
            int start = total;
            memset(g->at, 255, sizeof g->at);
            int k = lap_follow(g, x + PAD, pos, n, c, -1, tmp, &back);
            for (int i = k - 1; i > 0; i--) blk[total++] = tmp[i];
            memset(g->at, 255, sizeof g->at);
            int f = lap_follow(g, x + PAD, pos, n, c, 1, tmp, &on);
            for (int i = 0; i < f; i++) blk[total++] = tmp[i];
            if (f && total - start > f) blk[total - f].l = blk[total - f - 1].t;
            if (k && f && total - start >= 4 && back + on > 200) {
                fails = 0;
                run[++runs] = total;
                pos = blk[total - 1].c;
                b = pos + LP_LONG;
                continue;
            }
            total = start;
        }
        fails++;
        b += fails < 4 && sign > 14 ? LP_LONG : fails < 12 ? 5 * LP_LONG : n / 16;
    }
    free(x); free(g); free(tmp);
    return runs;
}

// ---------------------------------------------------------------- the curves
// A block's steps follow a curve: levels of the ladder at some posts, joined by straight lines in
// whole numbers. The posts it may use are the same for all blocks of a type.
#define LP_POSTS 29
static const int16_t LP_X[2][LP_POSTS] = {
    {0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 23, 28, 33, 39, 46, 58, 70, 90, 128},
    {0, 3, 6, 10, 14, 18, 23, 28, 33, 39, 46, 55, 65, 79, 93, 111, 130, 158, 186, 220, 260, 312, 372, 464, 556, 650, 750, 850, 1024}};
static const int LP_NX[2] = {19, 29};

// The levels from x0 up to x1, where the curve goes from y0 to y1.
static inline void lap_line(int x0, int y0, int x1, int y1, int16_t *v) {
    int dy = y1 - y0, adx = x1 - x0, base = dy / adx, sy = dy < 0 ? base - 1 : base + 1, y = y0, err = 0;
    int ady = abs(dy) - abs(base) * adx;
    v[0] = (int16_t)y;
    for (int x = 1; x < adx; x++) {
        err += ady;
        if (err >= adx) { err -= adx; y += sy; } else y += base;
        v[x] = (int16_t)y;
    }
}
// The whole curve from its posts; y[i] is half a level, or -1 for a post that is not used.
static void lap_levels(const int16_t *y, int t, int16_t *lev) {
    int a = 0;
    for (int i = 1; i < LP_NX[t]; i++) {
        if (y[i] == -2) { for (int k = LP_X[t][a]; k < lp_m(t); k++) lev[k] = (int16_t)(2 * y[a]); return; }
        if (y[i] < 0) continue;
        lap_line(LP_X[t][a], 2 * y[a], LP_X[t][i], 2 * y[i], lev + LP_X[t][a]);
        a = i;
    }
}

// Scratch space for a block: what each of 192 levels costs each coefficient, in sevenths of a nat.
#define LP_LEVELS 192
#define LP_ENDS 64
typedef uint8_t vb __attribute__((vector_size(64)));
typedef uint16_t vh __attribute__((vector_size(64)));
typedef int16_t vhs __attribute__((vector_size(64)));
typedef uint8_t vbh __attribute__((vector_size(32)));
typedef struct {
    uint8_t F[LP_LONG][LP_LEVELS];
    int32_t G[LP_LONG / 4 + 2];                // the least that any line has cost up to here, by 4
} LapFit;

// a + b, or the most there is: it stays at the top once there.
static inline vh lp_adds(vh a, vh b) {
#ifdef __AVX512BW__
    return (vh)_mm512_adds_epu16((__m512i)a, (__m512i)b);
#else
    vh s = a + b;
    return s | (vh)(s < b);
#endif
}

static inline uint16_t lp_least(vh a, vh b) {
#ifdef __AVX512BW__
    const __m512i m = _mm512_min_epu16((__m512i)a, (__m512i)b);
    const __m256i h = _mm256_min_epu16(_mm512_castsi512_si256(m), _mm512_extracti64x4_epi64(m, 1));
    return (uint16_t)_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1))));
#else
    uint16_t least = 65535;
    for (int i = 0; i < 32; i++) { least = a[i] < least ? a[i] : least; least = b[i] < least ? b[i] : least; }
    return least;
#endif
}

// Lines from level y0 at coefficient x0 to the levels e0, e0 + 2 .. at x1: puts in cost[] what each
// costs up to coefficient `stop`, and returns the least; or gives up, and returns how far it got,
// negative, once they all cost much more than the best lines that got there. `was` is what it cost
// to come to y0.
static int lap_lines(LapFit *f, int lo, int x0, int y0, int x1, int e0, int stop, int was, int32_t *cost) {
    const float inv = 1 / (float)(x1 - x0);
    const int L = (stop < x1 ? stop : x1) - x0;
    vh fr[2], ac[2], v[2], sum[2];
    vhs by[2], sg[2];
    int16_t bys[64], sgs[64];
    uint16_t frs[64];
#pragma omp simd
    for (int i = 0; i < 64; i++) {
        int d = e0 + 2 * i - y0, ad = d < 0 ? -d : d, b = (int)((float)ad * inv + 1e-4f);
        sgs[i] = (int16_t)(d < 0 ? -1 : 1);
        bys[i] = (int16_t)(d < 0 ? -b : b);
        frs[i] = (uint16_t)(int)((float)(ad - b * (x1 - x0)) * inv * 65536 + 0.995f);
    }
#if defined(__AVX2__) && !defined(__AVX512BW__)
    // With vectors of 32 bytes. The lines are sorted, and 16 neighbors are never more than 31 levels apart: so 32 bytes from the first one's level on hold what all of them ask for.
    // Each vector has 8 lines, then the 8 that come 16 later, as the processor packs and unpacks within halves.
    (void)fr; (void)ac; (void)v; (void)sum; (void)by; (void)sg;
    #define LP_EIGHTS(x, i) _mm256_loadu2_m128i((const __m128i *)((x) + (i) + 16), (const __m128i *)((x) + (i)))
    __m256i B[4], S[4], R[4], C[4], Y[4], Z[4];
    for (int h = 0; h < 4; h++) {
        const int i = 32 * (h >> 1) + 8 * (h & 1);
        B[h] = LP_EIGHTS(bys, i); S[h] = LP_EIGHTS(sgs, i); R[h] = LP_EIGHTS(frs, i); C[h] = Z[h] = _mm256_setzero_si256(); Y[h] = _mm256_set1_epi16((short)(y0 - lo));
    }
    #undef LP_EIGHTS
    for (int k = 0; k < L;) {
        int by4 = x0 + k < LP_NEAR ? 2 : x0 + k < 128 ? 3 : 4, e = (((x0 + k) >> by4) + 1) << by4;   // up to the next check
        e = e - x0 < L ? e - x0 : L;
        for (; k < e; k++) {
            const uint8_t *const F = f->F[x0 + k];
#pragma GCC unroll 2
            for (int h = 0; h < 4; h += 2) {
                const uint8_t *const F0 = F + (uint8_t)_mm256_extract_epi16(Y[h], 0), *const F1 = F + (uint8_t)_mm256_extract_epi16(Y[h], 8);
                const __m256i at = _mm256_sub_epi8(_mm256_packus_epi16(Y[h], Y[h + 1]), _mm256_shuffle_epi8(Y[h], _mm256_setzero_si256()));
                const __m256i c = _mm256_blendv_epi8(_mm256_shuffle_epi8(_mm256_loadu2_m128i((const __m128i *)F1, (const __m128i *)F0), at),
                    _mm256_shuffle_epi8(_mm256_loadu2_m128i((const __m128i *)(F1 + 16), (const __m128i *)(F0 + 16)), at), _mm256_slli_epi16(at, 3));
                Z[h] = _mm256_adds_epu16(Z[h], _mm256_unpacklo_epi8(c, _mm256_setzero_si256())); Z[h + 1] = _mm256_adds_epu16(Z[h + 1], _mm256_unpackhi_epi8(c, _mm256_setzero_si256()));
            }
#pragma GCC unroll 4
            for (int h = 0; h < 4; h++) {
                C[h] = _mm256_add_epi16(C[h], R[h]);
                const __m256i stays = _mm256_cmpeq_epi16(_mm256_min_epu16(C[h], R[h]), R[h]);        // no carry
                Y[h] = _mm256_add_epi16(Y[h], _mm256_add_epi16(B[h], _mm256_andnot_si256(stays, S[h])));
            }
        }
        if (k < L) {
            const __m256i m = _mm256_min_epu16(_mm256_min_epu16(Z[0], Z[1]), _mm256_min_epu16(Z[2], Z[3]));
            const uint16_t least = (uint16_t)_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1))));
            int32_t *g = &f->G[(x0 + k) >> 2];
            const int32_t here = was + least, was_g = *g;
            *g = here < was_g ? here : was_g;
            if (here > was_g + LP_DEAD * 7) return -k;
        }
    }
    int32_t least = 1 << 30;
    for (int h = 0; h < 4; h++) {
        uint16_t z[16];
        memcpy(z, &Z[h], 32);
        for (int i = 0; i < 16; i++) {
            int32_t *const to = &cost[32 * (h >> 1) + 8 * (h & 1) + (i & 7) + 16 * (i >> 3)];
            *to = was + (z[i] == 65535 ? 1 << 28 : z[i]);
            least = *to < least ? *to : least;
        }
    }
    return least;
#else
    memcpy(by, bys, 128); memcpy(sg, sgs, 128); memcpy(fr, frs, 128);
    for (int h = 0; h < 2; h++) { ac[h] = sum[h] = (vh){0}; v[h] = (vh){0} + (uint16_t)(y0 - lo); }
    static const vb even = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
                            64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126};
    for (int k = 0; k < L;) {
        int by4 = x0 + k < LP_NEAR ? 2 : x0 + k < 128 ? 3 : 4, e = (((x0 + k) >> by4) + 1) << by4;   // up to the next check
        e = e - x0 < L ? e - x0 : L;
        for (; k < e; k++) {
            vb t0, t1, t2;
            const uint8_t *F = f->F[x0 + k];
            memcpy(&t0, F, 64); memcpy(&t1, F + 64, 64); memcpy(&t2, F + 128, 64);
            vb at = __builtin_shuffle((vb)v[0], (vb)v[1], even);
            vb c = __builtin_shuffle(t0, t1, at), c2 = __builtin_shuffle(t2, at);
            vb far = (vb)(at >= 128);
            c = (c & ~far) | (c2 & far);
            vbh c0, c1;
            memcpy(&c0, &c, 32); memcpy(&c1, (char *)&c + 32, 32);
            for (int h = 0; h < 2; h++) {
                sum[h] = lp_adds(sum[h], __builtin_convertvector(h ? c1 : c0, vh));
                ac[h] += fr[h];
                v[h] += (vh)by[h] + ((vh)(ac[h] < fr[h]) & (vh)sg[h]);
            }
        }
        if (k < L) {
            const uint16_t least = lp_least(sum[0], sum[1]);
            int32_t *g = &f->G[(x0 + k) >> 2];
            const int32_t here = was + least, was_g = *g;
            *g = here < was_g ? here : was_g;
            if (here > was_g + LP_DEAD * 7) return -k;
        }
    }
    int32_t least = 1 << 30;
    for (int h = 0; h < 2; h++) for (int i = 0; i < 32; i++) {
        cost[32 * h + i] = was + (sum[h][i] == 65535 ? 1 << 28 : sum[h][i]);
        least = cost[32 * h + i] < least ? cost[32 * h + i] : least;
    }
    return least;
#endif
}

// How far the coefficients are from the curve's lattice: 0.083, from the rounding, when it is right.
static float lap_off(const float *c, float rt, const int16_t *lev, int n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int k = 0; k < n; k++) {
        float st = LAP->stepf[lev[k]] * rt, a = fabsf(c[k]), d = a - (float)(int)(a / st + 0.5f) * st;
        s += d * d;
    }
    return s / (float)n;
}

// The curve that explains the coefficients c best, less what it costs to send. y gets the posts; the
// last is -2 if the curve does not matter from some post before it on. Returns where nothing is left.
static int lap_curve(const float *c, int t, LapFit *f, int16_t *y) {
    const int M = lp_m(t), N = LP_NX[t];
    const int16_t *X = LP_X[t];
    const float rt = t ? 1 : (float)sqrt((double)LP_SHORT / LP_LONG), base = (float)LAP->step[0] * rt;
    float a[LP_LONG], sum[LP_LONG + 1];
    sum[0] = 0;
    for (int k = 0; k < M; k++) { a[k] = fabsf(c[k]); sum[k + 1] = sum[k] + a[k]; }
    int stop = M;
    while (stop > 0 && a[stop - 1] < 1.15f) stop--;
    int lo = lap_level(LP_LEAST, base) & ~1;
    lo = lo < 0 ? 0 : lo > 255 - LP_LEVELS ? 256 - LP_LEVELS : lo;
    float st[LP_LEVELS], in[LP_LEVELS];
    for (int i = 0; i < LP_LEVELS; i++) { st[i] = LAP->stepf[lo + i] * rt; in[i] = 1 / st[i]; }
    for (int k = 0; k < stop; k++) {
        int x0 = k - 6 - k / 16, x1 = k + 6 + k / 16;
        x0 = x0 < 0 ? 0 : x0; x1 = x1 > M ? M : x1;
        float l = (sum[x1] - sum[x0]) / (float)(x1 - x0) + 0.3f, ak = a[k];
        uint8_t *F = f->F[k];
        for (int i = 0; i < LP_LEVELS; i += LPF) {
            vf vs, vi_;
            memcpy(&vs, st + i, sizeof vs); memcpy(&vi_, in + i, sizeof vi_);
            const LP_V A = lp_all(ak);
            vf u = lp_all(l) * vi_, q = __builtin_convertvector(__builtin_convertvector(A * vi_ + 0.5f, vi), vf), d = A - q * vs;
            vf v = 7 * (lp_logv(1 + 2 * u) + lp_min(q / (u + 0.15f), (vf){0} + 11) + lp_min(d * d * (0.5f / (0.3f * 0.3f)), (vf){0} + 20)) + 0.5f;
            vq w = __builtin_convertvector(__builtin_convertvector(lp_min(v, (vf){0} + 255), vi), vq);
            memcpy(F + i, &w, sizeof w);
        }
    }
    // the ends that are tried at each post: from a little above what is near it, 128 levels down
    int E[LP_POSTS];
    for (int j = 0; j < N; j++) {
        float most = 1;
        for (int k = X[j ? j - 1 : 0]; k < X[j + 1 < N ? j + 1 : j]; k++) most = a[k] > most ? a[k] : most;
        int top = lap_level(most * 1.1f, base) + 4;
        E[j] = (top - 2 * LP_ENDS) & ~1;
        E[j] = E[j] < lo ? lo : E[j] > lo + LP_LEVELS - 2 * LP_ENDS ? lo + LP_LEVELS - 2 * LP_ENDS : E[j];
    }
    static __thread int32_t S[LP_POSTS][LP_ENDS];
    static __thread int8_t fj[LP_POSTS][LP_ENDS], fi[LP_POSTS][LP_ENDS];
    if (stop == 0) { for (int j = 0; j < N; j++) y[j] = -1; y[0] = 64; y[N - 1] = -2; return 0; }
    // first with a few starts at each post, then, if that does not leave just rounding, with more
    for (int beam = LP_BEAM;; beam = LP_BEAM2) {
    for (int i = 0; i <= M / 4 + 1; i++) f->G[i] = 1 << 28;
    for (int j = 0; j < N; j++) for (int i = 0; i < LP_ENDS; i++) S[j][i] = j ? 1 << 28 : 0;
    int ej = N - 1, e = 0;                     // where the best curve ends
    int32_t end = 1 << 29;
    for (int j = 0; X[j] < stop; j++) {
        // the best starts here, the best first
        int best[LP_ENDS], nb = 0, most = j ? beam : LP_FIRST, least = 1 << 28;
        // counting in what the next coefficient costs there, whatever comes after
        int32_t key[LP_ENDS];
        for (int i = 0; i < LP_ENDS; i++) { key[i] = S[j][i] + f->F[X[j]][E[j] + 2 * i - lo]; least = key[i] < least ? key[i] : least; }
        for (int i = 0; i < LP_ENDS; i++) {
            if (key[i] > least + LP_WIDE * 7) continue;
            int p = nb < most ? nb++ : most;
            if (p == most) { if (key[i] >= key[best[most - 1]]) continue; p = most - 1; }
            for (; p > 0 && key[best[p - 1]] > key[i]; p--) best[p] = best[p - 1];
            best[p] = i;
        }
        for (int b = 0; b < nb; b++) {
            int i = best[b];
            for (int j2 = j + 1, gone = 0; j2 < N && gone < LP_GONE; j2++) {
                int32_t cost[LP_ENDS];
                int r = lap_lines(f, lo, X[j], E[j] + 2 * i, X[j2], E[j2], stop, S[j][i] + 5 * 7, cost);
                if (r < 0) { gone = -r <= 16 ? gone + 1 : 0; continue; }
                gone = 0;
                for (int e = 0; e < LP_ENDS; e++) if (cost[e] < S[j2][e]) { S[j2][e] = cost[e]; fj[j2][e] = (int8_t)j; fi[j2][e] = (int8_t)i; }
                if (X[j2] >= stop && r < end) { end = r; ej = j2; }
            }
        }
    }
    for (int j = 0; j < N; j++) y[j] = -1;
    if (ej < N - 1) y[N - 1] = -2;
    for (int i = 0; i < LP_ENDS; i++) if (S[ej][i] < S[ej][e]) e = i;
    for (int j = ej;;) {
        y[j] = (int16_t)(E[j] / 2 + e);
        if (j == 0) break;
        int pj = fj[j][e];
        e = fi[j][e];
        j = pj;
    }
    int16_t lev[LP_LONG];
    lap_levels(y, t, lev);
    if (beam == LP_BEAM2 || lap_off(c, rt, lev, stop) < 0.083f * (1 + 6 / sqrtf((float)stop))) return stop;
    }
}

// The curves and the whole numbers of all blocks.
static void lap_analyze(const int16_t *in, int64_t n, const LapBlk *blk, int cnt, int16_t *q, int16_t *lev, int16_t *y) {
    enum { PAD = 4 * LP_LONG };
    float *x = calloc(n + 2 * PAD, sizeof(float));
    for (int64_t i = 0; i < n; i++) x[i + PAD] = in[i];
    LapFit *f = aligned_alloc(64, (sizeof *f + 63) & ~63ull);
    static __thread vf u[2][LP_LONG];
    int held[2][LPF], nh[2] = {0, 0};
    int64_t *at = malloc(sizeof(int64_t) * (cnt + 1));
    at[0] = 0;
    for (int i = 0; i < cnt; i++) at[i + 1] = at[i] + lp_m(blk[i].t);
    for (int i = 0; i <= cnt; i++) for (int t = 0; t < 2; t++) {
        if (i < cnt && blk[i].t == t) held[t][nh[t]++] = i;
        if (!nh[t] || (nh[t] < LPF && i < cnt)) continue;
        int64_t c[LPF];
        uint8_t l[LPF], r[LPF];
        for (int j = 0; j < LPF; j++) { const LapBlk *b = &blk[held[t][j < nh[t] ? j : 0]]; c[j] = PAD + b->c; l[j] = b->l; r[j] = b->r; }
        lap_forward(x, c, t, l, r, u[t]);
        const float rt = t ? 1 : (float)sqrt((double)LP_SHORT / LP_LONG);
        for (int j = 0; j < nh[t]; j++) {
            float co[LP_LONG];
            int b = held[t][j], M = lp_m(t);
            for (int k = 0; k < M; k++) co[k] = u[t][k][j];
            int stop = lap_curve(co, t, f, y + (int64_t)b * LP_POSTS);
            lap_levels(y + (int64_t)b * LP_POSTS, t, lev + at[b]);
            for (int k = 0; k < M; k++) {
                float v = nearbyintf(co[k] / (LAP->stepf[lev[at[b] + k]] * rt));
                q[at[b] + k] = (int16_t)(k >= stop ? 0 : v < -32767 ? -32767 : v > 32767 ? 32767 : v);
            }
        }
        nh[t] = 0;
    }
    free(x); free(f); free(at);
}

// ---------------------------------------------------------------- the samples from the blocks
// Adds up blocks: y[i] is sample i, for all that lie between the centers of two blocks.
static void lap_synth(const LapBlk *blk, int cnt, const int16_t *q, const int16_t *lev, double *y, int64_t n) {
    static __thread vd u[LP_LONG];
    int held[2][LPD], nh[2] = {0, 0};
    int64_t *at = got(malloc(sizeof(int64_t) * (cnt + 1)));
    at[0] = 0;
    for (int i = 0; i < cnt; i++) at[i + 1] = at[i] + lp_m(blk[i].t);
    for (int i = 0; i <= cnt; i++) for (int t = 0; t < 2; t++) {
        if (i < cnt && blk[i].t == t) held[t][nh[t]++] = i;
        if (!nh[t] || (nh[t] < LPD && i < cnt)) continue;
        int M = lp_m(t);
        const double rt = t ? 1 : sqrt((double)LP_SHORT / LP_LONG);
        memset(u, 0, sizeof(vd) * M);
        for (int j = 0; j < nh[t]; j++) {
            const int16_t *qq = q + at[held[t][j]], *ll = lev + at[held[t][j]];
            for (int k = 0; k < M; k++) u[k][j] = qq[k] * (LAP->step[ll[k]] * rt);
        }
        dct4d(u, t);
        for (int j = 0; j < nh[t]; j++) {
            const LapBlk *b = &blk[held[t][j]];
            double v[LP_LONG];
            for (int k = 0; k < M; k++) v[k] = u[k][j];
            for (int side = 0; side < 2; side++) {
                int h = (side ? b->r : b->l) && t ? LP_LONG : LP_SHORT, skip = (M - h) / 2;
                const double *w = LAP->sloped[h == LP_LONG];
                for (int m = skip; m < M; m++) {
                    // from the outer edge inward
                    double s = side ? -(m < M / 2 ? v[M / 2 - 1 - m] : v[m - M / 2]) : m < M / 2 ? v[M / 2 + m] : -v[3 * M / 2 - 1 - m];
                    if (side) s = m < M / 2 ? -v[M / 2 - 1 - m] : -v[m - M / 2];
                    int64_t p = side ? b->c + M - 1 - m : b->c - M + m;
                    if (p >= 0 && p < n) y[p] += m - skip < h ? s * w[m - skip] : s;
                }
            }
        }
        nh[t] = 0;
    }
    free(at);
}

// ---------------------------------------------------------------- the coder
// The whole numbers of a block, each in the context of how large its neighbors were: those before it
// in the block, and those around it in the two blocks before, all measured in its own step.
#define LN 288             // decisions: 32 for the bit length, 8 for each length's leading bits
#define LI 5               // counters mixed
#define LW 8               // the weights of a decision: theirs, the bias's, and two that stay 0
#ifndef LRATE
#define LRATE 8
#endif
#ifndef LLIM
#define LLIM 250
#endif
#ifndef LQR
#define LQR 3
#endif
typedef struct {
    Ctr a[2][48 * LN], b[2][196 * LN], d[2][256 * LN], e[2][196 * LN], f[2][196 * LN];
    float w[2][48 * LN * LW];
    uint16_t lq[2][LP_LONG + 2];                   // the mean size at each place, in sixteenths of a step
    ZTree zt[2];
    Res post, end, err;
    uint16_t used[2][LP_POSTS][4], type[4], zero[8 * 8], sgn[4], first[16];
    int16_t py[2][LP_LONG + 1];                    // the last curve of each type, in half levels
    uint8_t pu[2][LP_POSTS];
    int pend[2];
    int32_t p1[LP_LONG + 2], p2[LP_LONG + 2];      // sizes in the last two blocks, in sixteenths
    int32_t si[2][256];                            // steps, in sixteenths
    uint32_t inv[2][256];                          // 2^24 over that
    uint8_t fine[1024], coarse[1024];              // a size in 1/16 steps to its class
} LapPredictor;

static void lap_predictor(LapPredictor *m) {
    memset(m, 0, sizeof *m);
    for (int t = 0; t < 2; t++) {
        for (int i = 0; i < 48 * LN; i++) m->a[t][i] = CTR_INIT;
        for (int i = 0; i < 196 * LN; i++) m->b[t][i] = m->e[t][i] = m->f[t][i] = CTR_INIT;
        for (int i = 0; i < 256 * LN; i++) m->d[t][i] = CTR_INIT;
        for (int i = 0; i < 48 * LN * LW; i++) m->w[t][i] = i % LW >= LI ? 0 : 1.2f / LI;
        for (int k = 0; k < LP_LONG + 2; k++) m->lq[t][k] = 32;
        for (int j = 0; j < LP_POSTS; j++) for (int k = 0; k < 4; k++) m->used[t][j][k] = 32768;
        for (int k = 0; k <= LP_LONG; k++) m->py[t][k] = 55;
        for (int i = 0; i < 256; i++) {
            double s = LAP->step[i] * (t ? 1 : sqrt((double)LP_SHORT / LP_LONG)) * 16;
            m->si[t][i] = (int32_t)lrint(s < 1 ? 1 : s);
            m->inv[t][i] = (uint32_t)((1 << 24) / m->si[t][i]);
        }
    }
    for (int i = 0; i < 4; i++) m->type[i] = m->sgn[i] = 32768;
    for (int i = 0; i < 64; i++) m->zero[i] = 32768;
    for (int i = 0; i < 1024; i++) {
        double x = log2(1 + i / 4.0);              // 0 to 8
        m->fine[i] = (uint8_t)(x * 5.9 > 47 ? 47 : x * 5.9);
        m->coarse[i] = (uint8_t)(x * 1.65 > 13 ? 13 : x * 1.65);
    }
    res_init(&m->post); res_init(&m->end); res_init(&m->err);
}

static inline int lap_bit(Coder *c, int bit, Ctr *const s[LI], float *w, int node) {
    Ctr *const at[LI] = {s[0] + node, s[1] + node, s[2] + node, s[3] + node, s[4] + node};
    return mix8(c, bit, at, LI, 1, w + node * LW, LRATE * M8_RATE, LLIM);
}

// Codes a block: its type (r is that of the next), its curve and its whole numbers.
static __attribute__((always_inline)) inline void lap_block_way(LapPredictor *m, Coder *coder, LapBlk *b, int16_t *y, int16_t *lev, int16_t *q, const int dec) {
    Coder local = *coder, *const c = &local;      // in registers
    local.dec = dec;
    int t = b->t, M = lp_m(t), N = LP_NX[t];
    const int16_t *X = LP_X[t];
    b->r = (uint8_t)code_p(c, b->r, &m->type[b->l * 2 + t], 4);
    // the curve, against the last one of its type, shifted as the post before was
    int shift = 0;
    for (int j = 0; j < N; j++) {
        int use = j == 0 || j == N - 1 ? 1 : code_p(c, y[j] >= 0, &m->used[t][j][m->pu[t][j]], 4);
        if (!use) { y[j] = -1; m->pu[t][j] = 0; continue; }
        m->pu[t][j] = 1;
        int guess = m->py[t][X[j]] + shift * 3 / 4;
        guess = guess < 0 ? 0 : guess > 127 ? 127 : guess;
        if (y[j] == -2 && !c->dec) y[j] = (int16_t)guess;
        y[j] = (int16_t)((guess + unzigzag(res_code(&m->post, c, t * 32 + j, zigzag(y[j] - guess)))) & 127);   // it is below 128, unless damaged
        shift = y[j] - m->py[t][X[j]];
    }
    lap_levels(y, t, lev);
    for (int k = 0; k < M; k++) m->py[t][k] = (int16_t)(lev[k] >> 1);
    m->py[t][M] = y[N - 1];
    int end = M;
    if (!c->dec) while (end > 0 && q[end - 1] == 0) end--;
    end = (end + 7) >> 3;
    const int64_t ends = m->pend[t] + unzigzag(res_code(&m->end, c, t, zigzag(end - m->pend[t])));
    end = ends < 0 ? 0 : ends > M >> 3 ? M >> 3 : (int)ends;
    m->pend[t] = end;
    end *= 8;
    int32_t now[LP_LONG + 2] = {0};                // sizes in this block, from now[1]
    int32_t *p1 = m->p1 + 1, *p2 = m->p2 + 1;
    int32_t s1[LP_SHORT + 2], s2[LP_SHORT + 2];
    if (!t) {                                      // the last blocks, at a short block's scale
        for (int k = 0; k < LP_SHORT; k++) {
            int32_t x = 0, z = 0;
            for (int i = 0; i < 8; i++) { x += p1[8 * k + i] >> 3; z += p2[8 * k + i] >> 3; }
            s1[k + 1] = x; s2[k + 1] = z;
        }
        s1[0] = s2[0] = s1[LP_SHORT + 1] = s2[LP_SHORT + 1] = 0;
        p1 = s1 + 1; p2 = s2 + 1;
    }
    int32_t wide = 0;
    uint16_t *lq = m->lq[t];                       // lq[k + 1] is that at k
    int last = 0;                                  // the new one at k - 1, not in place yet
    for (int k = 0; k < end; k++) {
        int l = lev[k];
        uint64_t inv = m->inv[t][l];
        int32_t a1 = k ? now[k] : p1[0], a2 = k > 1 ? now[k - 1] : a1;
        int32_t near = (2 * a1 + a2) / 3, prev = (p1[k - 1] + 2 * p1[k] + p1[k + 1]) >> 2, old = (p2[k - 1] + 2 * p2[k] + p2[k + 1]) >> 2;
        // each in sixteenths of this step
#define LQ(v) ((int)(((uint64_t)(uint32_t)(v) * inv) >> 20))
        int xn = LQ(near), xp = LQ(prev), xo = LQ(old), xw = LQ(wide), xa = (int)(((int64_t)3 * xn + (int64_t)3 * xw + (int64_t)4 * xp + (int64_t)2 * xo) / 12);
#undef LQ
        xn = xn > 1023 ? 1023 : xn; xp = xp > 1023 ? 1023 : xp; xo = xo > 1023 ? 1023 : xo; xw = xw > 1023 ? 1023 : xw; xa = xa > 1023 ? 1023 : xa;
        int xl = (lq[k] + 2 * lq[k + 1] + lq[k + 2]) >> 2;
        xl = xl > 1023 ? 1023 : xl;
        int ca = m->fine[xa];
        Ctr *const s[LI] = {m->a[t] + ca * LN, m->b[t] + (m->coarse[xn] * 14 + m->coarse[xp]) * LN,
                           m->d[t] + ((t ? k >> 5 : k >> 2) * 8 + (m->coarse[xw] >> 1)) * LN, m->e[t] + (m->coarse[xo] * 14 + m->coarse[xw]) * LN,
                           m->f[t] + (m->coarse[xl] * 14 + m->coarse[xa]) * LN};
        float *w = m->w[t] + ca * LN * LW;
        uint32_t u = c->dec ? 0 : (uint32_t)abs(q[k]), v = 0;
        int z = ilog2u(u), node = 1;
        const ZTree *zt = &m->zt[t];
        while (node < ZLEAF) node = zt->kid[node][lap_bit(c, z >= zt->t[node], s, w, node)];
        z = node - ZLEAF;
        if (z > 0) {
            v = 1;
            int below = z - 1, adapt = below < 3 ? below : 3;
            for (int i = 0; i < adapt; i++) v = (v << 1) | (uint32_t)lap_bit(c, (int)((u >> (below - 1 - i)) & 1), s, w, 32 + (z & 31) * 8 + (int)v);
            for (int i = adapt; i < below; i++) v = (v << 1) | (uint32_t)code(c, (int)((u >> (below - 1 - i)) & 1), 2048);
            int neg = code(c, q[k] < 0, 2048);
            q[k] = (int16_t)(neg ? -(int)v : (int)v);
        } else q[k] = 0;
        const uint64_t large = (uint64_t)v * (uint32_t)m->si[t][l];
        now[k + 1] = (int32_t)(large > 1 << 26 ? 1 << 26 : large);   // no 16-bit samples have more
        uint32_t vq = v > 255 ? 255 : v;
        if (k) lq[k] = (uint16_t)last;
        last = lq[k + 1] + (((int)(vq * 16) - lq[k + 1]) >> LQR);
        wide += (now[k + 1] - wide) / 6;
    }
    if (end) lq[end] = (uint16_t)last;
    for (int k = end; k < M; k++) q[k] = 0;
    memcpy(m->p2, m->p1, sizeof m->p1);
    if (t) memcpy(m->p1 + 1, now + 1, sizeof(int32_t) * M);
    else for (int k = 0; k < LP_SHORT; k++) for (int i = 0; i < 8; i++) m->p1[1 + 8 * k + i] = now[k + 1];
    *coder = local;
}
static void lap_block(LapPredictor *m, Coder *c, LapBlk *b, int16_t *y, int16_t *lev, int16_t *q) { if (c->dec) lap_block_way(m, c, b, y, lev, q, 1); else lap_block_way(m, c, b, y, lev, q, 0); }

// What the blocks leave of the samples from i0 up to i1: mostly nothing, and mostly where the sum of
// the blocks lay near the middle between two whole numbers.
static void lap_rest(LapPredictor *m, Coder *c, const double *y, int16_t *x, int64_t i0, int64_t i1) {
    int recent = 0;                                // the size of the last ones, in 1/16
    for (int64_t i = i0; i < i1; i++) {
        double r = nearbyint(y[i]);
        int v = r > 32767 ? 32767 : r < -32768 ? -32768 : (int)r;
        float off = (float)(y[i] - r), mid = 0.5f - fabsf(off);
        int f = mid < 0.004f ? 0 : mid < 0.012f ? 1 : mid < 0.03f ? 2 : mid < 0.07f ? 3 : mid < 0.14f ? 4 : mid < 0.22f ? 5 : mid < 0.33f ? 6 : 7;
        int g = recent == 0 ? 0 : recent < 3 ? 1 : recent < 8 ? 2 : recent < 16 ? 3 : recent < 40 ? 4 : recent < 100 ? 5 : recent < 400 ? 6 : 7;
        int d = c->dec ? 0 : x[i] - v;
        if (code_p(c, d != 0, &m->zero[g * 8 + f], 6)) {
            int up = code_p(c, (d > 0) == (off > 0), &m->sgn[g > 3 ? 3 : g], 5) == (off > 0);
            const uint64_t less = res_code(&m->err, c, ilog2u((uint64_t)recent >> 3) + 1, (uint64_t)(abs(d) - 1));
            int big = less > 65535 ? 65536 : (int)less + 1;
            d = up ? big : -big;
        }
        recent += (abs(d) * 16 * 4 - recent + (abs(d) * 64 > recent ? 15 : 0)) >> 4;
        if (c->dec) x[i] = (int16_t)(v + d);
    }
}
