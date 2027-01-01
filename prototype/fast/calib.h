// Whole numbers that were calibrated and stored as floats.
//
// An instrument counts. What it counted is then multiplied by a step, which may differ a little for each column of a picture, a background is taken off that changes slowly from place to place, and the
// result is rounded to a float. Of the whole numbers nothing is left to see: a survey's picture of the sky looks like noise of 7.3 bits in each pixel, and holds 5.1. But within any few neighbors the floats
// still lie on a line, one step apart, and only where that line begins drifts. So the step is found from a few neighbors, the length of a row from how the steps of the columns come again, and then both the
// steps and the background, as a coarse grid with straight lines between its knots, are fitted to all of the picture. What is sent is the whole numbers, which are a picture of their own, the steps, the
// knots, and for each float by how many of its own last places the line missed it, which is mostly 0. Restoring takes whole numbers alone, so it gives the same on any machine.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { CL_Q = 22, CL_FAR = 127, CL_FAR2 = 32767, CL_LEAST = 1 << 14, CL_LINE = 64, CL_WIDEST = 1 << 14 };    // the most bits after the point that the background has; the mark of a float that is sent as it is; bytes; words that are looked at together; words in a row
typedef struct {
    int be, wide, M, E, a, b, q;       // wide: 2 bytes for the last places, not 1; the floats' high byte first; bits of the fraction that are used; what the place of a whole number's highest bit is less than the float's exponent; a knot every 2^a columns and 2^b rows; q: the background is in 2^-q steps
    int64_t head, W, H, low, far;   // bytes before the picture; its sides; the least whole number; floats that are sent as they are
} Calib;
static int64_t cl_wide(const Calib *c) { return ((c->W - 1) >> c->a) + 2; }
static int64_t cl_high(const Calib *c) { return ((c->H - 1) >> c->b) + 2; }
// The float nearest to P * 2^(E - 127), with M bits of fraction, as a whole number that grows with it: its bits, or less than 0.
static inline int64_t cl_near(int64_t P, int E, int M) {
    const uint64_t a = P < 0 ? 0 - (uint64_t)P : (uint64_t)P;
    if (!a) return 0;
    int p = 63 - __builtin_clzll(a);
    uint64_t q = p > M ? (a + (1ull << (p - M - 1))) >> (p - M) : a << (M - p);
    if (q >> (M + 1)) { q >>= 1; p++; }
    const int e = p + E;
    if (e < 1 || e > 254) return 0;
    const int64_t v = ((int64_t)e << 23) + (int64_t)((q - (1ull << M)) << (23 - M));
    return P < 0 ? -v : v;
}
// The background in row y at each knot, times 2^b.
static void cl_row(const Calib *c, const int32_t *G, int64_t y, int64_t *at) {
    const int64_t nx = cl_wide(c), f = y & ((1 << c->b) - 1), g = (1 << c->b) - f;
    const int32_t *const up = G + (y >> c->b) * nx, *const down = up + nx;
    for (int64_t j = 0; j < nx; j++) at[j] = up[j] * g + down[j] * f;
}
static inline int64_t cl_back(const Calib *c, const int64_t *at, int64_t x) {
    const int64_t j = x >> c->a, f = x & ((1 << c->a) - 1);
    return (at[j] * ((1 << c->a) - f) + at[j + 1] * f) >> (c->a + c->b);
}
static inline int64_t cl_line(const Calib *c, uint32_t step, int64_t k, int64_t back) {
    return cl_near((int64_t)((uint64_t)step * (((uint64_t)k << c->q) + (uint64_t)back)), c->E, c->M);
}
static inline uint32_t cl_word(const uint8_t *p, int be) { uint32_t v; memcpy(&v, p, 4); return be ? __builtin_bswap32(v) : v; }
// The bits of the float that lies `off` last places from the line.
static inline uint32_t cl_bits(const Calib *c, int64_t line, int off) { const int64_t v = line + off * (1ll << (23 - c->M)); return v < 0 ? (uint32_t)(1u << 31) | (uint32_t)-v : (uint32_t)v; }

static void cl_give(const Calib *c, const uint32_t *step, const int32_t *G, const uint8_t *far, const uint8_t *k, const uint8_t *off, uint8_t *out) {
    int64_t *const at = got(malloc(sizeof *at * (size_t)cl_wide(c))), left = c->far;
    for (int64_t y = 0, i = 0; y < c->H; y++) {
        cl_row(c, G, y, at);
        for (int64_t x = 0; x < c->W; x++, i++) {
            uint32_t v;
            const int o = c->wide ? (int16_t)(off[2 * i] | off[2 * i + 1] << 8) : (int8_t)off[i];
            if (o == (c->wide ? CL_FAR2 : CL_FAR)) { must(left-- > 0); memcpy(&v, far, 4); far += 4; }
            else {
                v = cl_bits(c, cl_line(c, step[x], c->low + (k[2 * i] | k[2 * i + 1] << 8), cl_back(c, at, x)), o);
                if (c->be) v = __builtin_bswap32(v);
            }
            memcpy(out + 4 * i, &v, 4);
        }
    }
    must(!left);
    free(at);
}

// ---- how the packer finds them

// Does a float, in steps, tell where the line is? Those far off tell nothing, and 0, or next to it, mostly stands for nothing: blanks are 1e-19.
static inline int cl_tells(double x, double most) { return fabs(x) < most && fabs(x) > 1e-4; }

static int cl_up(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static float cl_float(const uint8_t *p, int be) { const uint32_t v = cl_word(p, be); float f; memcpy(&f, &v, 4); return f; }
// Are the CL_LINE floats one step apart, or whole numbers of it? Then the step, or 0. *how: how well, up to 1. It looks at how much each is more than the one before, where no background matters.
static double cl_step(const uint8_t *in, int be, double *how) {
    enum { N = CL_LINE, MOST = 16384 };
    double x[N];
    float s[N];
    for (int i = 0; i < N; i++) { const float v = cl_float(in + 4 * i, be); if (!(fabsf(v) < 1e18f)) return 0; x[i] = v; }
    for (int i = 0; i < N - 1; i++) { x[i] = x[i + 1] - x[i]; s[i] = (float)fabs(x[i]); }
    qsort(s, N - 1, sizeof *s, cl_up);
    const double wide = s[(N - 1) * 3 / 4], most = 3 * wide;
    int kinds = 1, m = 0;
    for (int i = 1; i < N - 1; i++) kinds += s[i] != s[i - 1];
    if (kinds < 8 || !(wide > 1e-18)) return 0;
    double far = 0;
    for (int i = 0; i < N - 1; i++) if (fabs(x[i]) <= most) { far = fabs(x[i]) > far ? fabs(x[i]) : far; x[m++] = x[i]; }
    // all steps of which 3 to 1500 are in three of four differences, so close to each other that the farthest one turns by a sixth of a step
    const double from = 3 / wide, by = 0.16 / far;
    const int many = (1500 / wide - from) / by < MOST ? (int)((1500 / wide - from) / by) : MOST;
    static __thread float C[MOST];
    memset(C, 0, sizeof *C * (size_t)many);
    for (int i = 0; i < m; i++) {                         // in blocks of 64, each from a true sine
        const double turn = 2 * M_PI * x[i] * by;
        float c1[64], s1[64];
        for (int k = 0; k < 64; k++) { c1[k] = (float)cos(turn * k); s1[k] = (float)sin(turn * k); }
        for (int k = 0; k < many; k += 64) {
            const double at = 2 * M_PI * x[i] * (from + by * k);
            const float c0 = (float)cos(at), s0 = (float)sin(at);
            for (int j = 0, to = many - k < 64 ? many - k : 64; j < to; j++) C[k + j] += c0 * c1[j] - s0 * s1[j];
        }
    }
    float best = 0;
    for (int k = 0; k < many; k++) best = C[k] > best ? C[k] : best;
    if (best < 0.8f * (float)m) return 0;
    int k = 0;                                            // half a step fits as well, so the largest one counts
    while (C[k] < 0.9f * best) k++;
    while (k + 1 < many && C[k + 1] > C[k]) k++;
    const double f = from + by * k;
    double top = 0, low = 0;
    int points = 0;
    uint8_t seen[64] = {0};
    for (int i = 0; i < m; i++) { const double z = x[i] * f, w = rint(z); top += z * w; low += w * w; const int b = (int)((int64_t)fabs(w) & 63); points += !seen[b]; seen[b] = 1; }
    if (points < 6) return 0;                             // a few places with little around them: floats that were cut in the wrong place
    *how = best / m;
    return top / low / f;
}
// Where in the data floats lie on lines of one step: the first word and how many. 0 if nowhere.
static int64_t cl_where(const uint8_t *in, int64_t n, int *at, int *be, double *step, double *mid, int64_t *from) {
    enum { PLACES = 8 };
    const int64_t words = n / 4 - 1;
    double most = 0;
    int way = 0;
    for (int w = 0; w < 8; w++) {                         // each way to cut the data into floats. Shifted by a byte they may still lie on lines, but less well
        float s[PLACES];
        double sum = 0;
        int some = 0, near = 0;
        for (int k = 0; k < PLACES && some + PLACES - k >= 3; k++) {
            double how;
            const double one = cl_step(in + (words - CL_LINE) * (2 * k + 1) / (2 * PLACES) * 4 + (w & 3), w >> 2, &how);
            if (one > 0) { s[some++] = (float)one; sum += how; }
        }
        if (some < 3) continue;
        qsort(s, (size_t)some, sizeof *s, cl_up);
        for (int k = 0; k < some; k++) near += fabs(s[k] - s[some / 2]) < 0.03 * s[some / 2];
        if (near < 3 || sum / some <= most) continue;
        most = sum / some; way = w; *step = s[some / 2];
    }
    if (most > 0) {
        // The stretch where most lines fit: what doesn't costs three times what one that does is worth.
        int64_t run = 0, begun = 0, best = 0, end = 0;
        double u = *step, top = 0, low = 0;
        for (int turn = 0; turn < 2; turn++) {
            run = best = end = 0; top = low = 0;
            for (int64_t w = 0; w + CL_LINE <= words; w += CL_LINE) {
                const uint8_t *const p = in + 4 * w + (way & 3);
                double c = 0, zk = 0, kk = 0, last = cl_float(p, way >> 2);
                int m = 0;
                for (int i = 1; i < CL_LINE; i++) {
                    const double v = cl_float(p + 4 * i, way >> 2), z = (v - last) / u, k = rint(z);
                    if (cl_tells(v / u, 1e7) && cl_tells(last / u, 1e7) && fabs(z) < (turn ? 1000 : 40)) { c += cos(2 * M_PI * (z - k)); m++; if (fabs(z - k) < 0.2) { zk += z * k; kk += k * k; } }
                    last = v;
                }
                const int good = m < 8 || kk < 0.5 * m ? -1 : c > 0.6 * m ? 4 : -12;      // where nearly all is far apart, or the same, nothing is known
                if (!run && good > 0) begun = w;
                run += good;
                if (good > 0) { top += zk; low += kk; }
                if (run <= 0) run = 0;
                if (run > best) { best = run; *from = begun; end = w + CL_LINE; }
            }
            if (!(low > 0)) return 0;
            u *= top / low;
        }
        *step = u;
        enum { SOME = 1024 };
        float v[SOME];                                     // what is in the middle of all: a background may not have been taken off
        int m = 0;
        for (int k = 0; k < SOME; k++) { const float f = cl_float(in + (*from + (end - *from) * k / SOME) * 4 + (way & 3), way >> 2); if (cl_tells(f / u, 1e7)) v[m++] = f; }
        if (m < SOME / 4) return 0;
        qsort(v, (size_t)m, sizeof *v, cl_up);
        *mid = rint(v[m / 2] / u);
        if (4 * (end - *from) < CL_LEAST || 2 * (end - *from) < words) return 0;
        *at = way & 3; *be = way >> 2;
        return end - *from;
    }
    return 0;
}
static double cl_turned(double x) { return x - rint(x); }
// How long are the rows? Columns whose steps are a bit longer miss the line in the same way in each row. 0 if that can't be seen. *start: the first word of a row, where the background jumps.
static int64_t cl_rows(const float *x, int64_t n, double mid, double usual, int64_t *start) {        // x: the floats, in steps, less `mid`; usual: farther from 0 are only few, such as stars
    enum { R = 12 };
    const int64_t most = n / 3 < CL_WIDEST ? n / 3 : CL_WIDEST, N = n - most < 1 << 16 ? n - most : 1 << 16, all = N + most, first = (n - all) / 2;
    x += first;                                           // from the middle
    float *const c = got(malloc(sizeof *c * (size_t)(3 * all))), *const s = c + all, *const d = s + all;
    for (int64_t i = 0; i < all; i++) {
        const int out = !cl_tells(x[i] + mid, usual);
        const double t = out ? 0 : 2 * M_PI * cl_turned(x[i]);
        c[i] = out ? 0 : (float)cos(t); s[i] = out ? 0 : (float)sin(t);
    }
    double C = 0, S = 0, mean = 0, miss = 0;
    for (int64_t i = -R; i < all; i++) {                  // less the direction of its neighbors
        if (i + R < all) { C += c[i + R]; S += s[i + R]; }
        if (i - R - 1 >= 0) { C -= c[i - R - 1]; S -= s[i - R - 1]; }
        if (i < 0) continue;
        const double off = atan2(s[i] * C - c[i] * S, c[i] * C + s[i] * S) / (2 * M_PI);
        d[i] = (float)((c[i] != 0 || s[i] != 0) && fabs(off) < 0.2 ? off * (x[i] + mid) : 0);
        mean += d[i];
        miss += fabs(off) < 0.2 ? off * off : 0;
    }
    for (int64_t i = 0; i < all; i++) d[i] -= (float)(mean / (double)all);
    float *const a = got(malloc(sizeof *a * (size_t)(most + 1)));
    double power = 0, best = 0;
    const int lies = miss <= 1e-6 * (double)all;          // if all floats lie on the line, rows don't matter, and what is left is rounding
    enum { SIDE = 64 };                                   // so many lengths at once: each sum adds up in the same order as alone, and the compiler can take them side by side
#pragma omp parallel for num_threads(g_threads) schedule(static) if (g_threads > 1 && !lies)
    for (int64_t L = 16; L <= (lies ? 0 : most); L += SIDE) {
        float sum[SIDE] = {0};
        const int m = most + 1 - L < SIDE ? (int)(most + 1 - L) : SIDE;
        if (m == SIDE) for (int64_t i = 0; i < N; i++) for (int k = 0; k < SIDE; k++) sum[k] += d[i] * d[i + L + k];
        else for (int64_t i = 0; i < N; i++) for (int k = 0; k < m; k++) sum[k] += d[i] * d[i + L + k];
        memcpy(a + L, sum, sizeof *sum * (size_t)m);
    }
    for (int64_t L = 16; L <= (lies ? 0 : most); L++) { power += (double)a[L] * a[L]; best = a[L] > best ? a[L] : best; }
    power = sqrt(power / (double)(most - 15));
    int64_t W = 0;
    if (!lies && best > 7 * power) {
        int64_t from = 16;
        for (int beside = 0; from <= most && beside < 16; from++) beside = a[from] > 0.5 * best ? beside + 1 : 16;     // what changes slowly is like itself a little further on, too
        if (from > 17) for (; from <= most && a[from] > 0.5 * best; from++);
        else from = 16;
        for (W = from; W <= most && a[W] < 0.7 * best; W++);
        if (W > most) W = 0;
    }
    if (W) {
        // Columns beside each other are alike, so the lengths beside the right one look good too, but not several rows further on.
        int64_t near = W;
        double top = 0;
        for (int64_t L = near; L <= most && L < near + 16; L++) {
            double sum = 0;
            for (int64_t m = 1; m * L <= most && m <= 8; m++) sum += a[m * L];
            if (sum > top) { top = sum; W = L; }
        }
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "calibrated: rows of %lld, as the steps come again %.1f times as clearly as by chance\n", (long long)W, best / power);
    *start = 0;
    if (W) {                                              // the line before a place and the one behind it
        double top = 0, sum = 0;
        for (int64_t at = 0; at < W; at++) {
            double jump = 0;
            for (int64_t y = at < R ? at + W : at; y + R <= all; y += W) {
                double c1 = 0, s1 = 0, c2 = 0, s2 = 0;
                for (int i = 1; i <= R; i++) { c1 += c[y - i]; s1 += s[y - i]; c2 += c[y + i - 1]; s2 += s[y + i - 1]; }
                jump += fabs(atan2(s2 * c1 - c2 * s1, c2 * c1 + s2 * s1));
            }
            sum += jump;
            if (jump > top) { top = jump; *start = at; }
        }
        *start = top * (double)W < 3 * sum ? 0 : (*start + first) % W;
    }
    free(a); free(c);
    return W;
}

typedef struct { Calib c; uint8_t *notes, *k, *off; int64_t m; double exact; } ClFound;   // notes: the steps, the knots and the floats that are sent as they are
static void cl_drop(ClFound *f) { free(f->notes); free(f->k); free(f->off); }
#ifndef CL_TURNS
#define CL_TURNS 14
#endif
// Fits steps and background to the picture. x: the floats in steps of `unit`, less `mid`. A small error of a step moves large values by much, so those far beyond the usual ones count late.
static void cl_fit(const Calib *c, const float *x, double mid, double usual, double *step, double *G) {
    const int64_t W = c->W, H = c->H, nx = cl_wide(c), ny = cl_high(c), wide = 16, tall = W < 16 ? 128 : 16, cw = (W + wide - 1) / wide, ch = (H + tall - 1) / tall, cells = cw * ch;
    // First the direction of each small part, one beside the other, so that nowhere it jumps by more than half a step.
    double *const q = got(calloc((size_t)(6 * cells), sizeof *q)), *const cs = q + cells, *const sn = cs + cells, *const count = sn + cells, *const sum = count + cells, *const squares = sum + cells;
    for (int64_t y = 0; y < H; y++) for (int64_t i = 0; i < W; i++) {
        const double z = x[y * W + i];
        if (!cl_tells(z + mid, usual)) continue;
        const double t = 2 * M_PI * cl_turned(z);
        const int64_t k = y / tall * cw + i / wide;
        cs[k] += cos(t); sn[k] += sin(t); count[k]++; sum[k] += z; squares[k] += z * z;
    }
    // Parts that are all the same lie on any line, and some hold something else. They have no say.
    uint8_t *const says = got(malloc((size_t)cells));
    for (int64_t k = 0; k < cells; k++) {
        says[k] = count[k] >= 8 && squares[k] * count[k] - sum[k] * sum[k] > 0.5 * count[k] * count[k] && cs[k] * cs[k] + sn[k] * sn[k] > 0.49 * count[k] * count[k];
        if (!says[k]) cs[k] = sn[k] = 0;
    }
    for (int64_t z = 0; z < ch; z++) for (int64_t i = 0; i < cw; i++) {      // along the middle row, from there down, and then up
        const int64_t half = ch / 2, y = half + z < ch ? half + z : ch - 1 - z, k = y * cw + i;
        const double by = y > half ? q[k - cw] : y < half ? q[k + cw] : i ? q[k - 1] : 0;
        q[k] = cs[k] != 0 || sn[k] != 0 ? by + cl_turned(atan2(sn[k], cs[k]) / (2 * M_PI) - by) : by;
    }
    for (int64_t y = 0; y < ny; y++) for (int64_t i = 0; i < nx; i++) {
        const int64_t a = (y << c->b) / tall, b = (i << c->a) / wide;
        G[y * nx + i] = q[(a < ch ? a : ch - 1) * cw + (b < cw ? b : cw - 1)];
    }
    for (int64_t i = 0; i < W; i++) step[i] = 1;
    // Then steps and background in turn, each by what the other leaves. Small floats are stored more finely, so they tell more. What a knot should move by depends on its neighbors. Chebyshev's
    // way gets there in few turns: with straight lines between the knots, all that is left shrinks by 1 to 9 times as much as what shrinks the slowest.
    double *const num = got(malloc(sizeof *num * (size_t)(3 * nx * ny + 2 * W + nx))), *const den = num + nx * ny, *const go = den + nx * ny, *const vt = go + nx * ny, *const tt = vt + W, *const at = tt + W;
    const double XS = 1 << c->a, YS = 1 << c->b, least = W > 1 ? 1.0 / 9 : 1.0 / 3, theta = (1 + least) / 2, delta = (1 - least) / 2;
    double rho = 0;
    for (int turn = 0; turn < CL_TURNS; turn++) {
        const double gate = turn < 2 ? 0.3 : turn < 4 ? 0.15 : 0.06;
        if (turn == 2 || turn == 4) rho = 0;              // it begins again when other floats count
        for (int pass = turn < 2 ? 2 : 0; pass < 3; pass++) {     // 0: one step for all, 1: each column's, 2: the knots
            double A = 0, K = 0, D = 0, KK = 0, KD = 0;
            if (pass == 1) memset(vt, 0, sizeof *vt * (size_t)(2 * W));
            if (pass == 2) memset(num, 0, sizeof *num * (size_t)(2 * nx * ny));
            for (int64_t y = 0; y < H; y++) {
                const double fy = (double)(y & ((1 << c->b) - 1)) / YS;
                const int64_t up = (y >> c->b) * nx, down = up + nx;
                for (int64_t j = 0; j < nx; j++) at[j] = G[up + j] * (1 - fy) + G[down + j] * fy;
                for (int64_t i = 0; i < W; i++) {
                    const double v = x[y * W + i] + mid, fx = (double)(i & ((1 << c->a) - 1)) / XS;
                    if (!cl_tells(v, 1e7) || !says[y / tall * cw + i / wide]) continue;
                    const int64_t j = i >> c->a;
                    const double back = at[j] * (1 - fx) + at[j + 1] * fx, r = v / step[i] - back, k = rint(r), d = r - k, fine = fabs(v) > 1.0 / 16 ? fabs(v) : 1.0 / 16, w = 1 / (fine * fine);
                    if (fabs(d) > gate || fabs(v) > usual * (turn < 6 ? 1.5 : 25)) continue;
                    if (!pass) { const double z = k - mid; A += w; K += w * z; D += w * d; KK += w * z * z; KD += w * z * d; }
                    else if (pass == 1) { const double t = k + back; vt[i] += w * v * t; tt[i] += w * t * t; }
                    else {
                        const double w0 = (1 - fx) * (1 - fy) * w, w1 = fx * (1 - fy) * w, w2 = (1 - fx) * fy * w, w3 = fx * fy * w;
                        num[up + j] += w0 * d; num[up + j + 1] += w1 * d; num[down + j] += w2 * d; num[down + j + 1] += w3 * d;
                        den[up + j] += w0; den[up + j + 1] += w1; den[down + j] += w2; den[down + j + 1] += w3;
                    }
                }
            }
            if (!pass) {                                  // v = s (1 + g) (k + b), where b follows
                const double var = KK * A - K * K, g = var > 0 ? (KD * A - K * D) / var : 0, middle = A > 0 ? K / A + mid : 0;
                if (!(fabs(g) < 0.05)) continue;
                for (int64_t i = 0; i < W; i++) step[i] *= 1 + g;
                for (int64_t k = 0; k < nx * ny; k++) G[k] -= g * (middle + G[k]);
            } else if (pass == 1) { for (int64_t i = 0; W > 1 && i < W; i++) { if (tt[i] > 0) { const double s = vt[i] / tt[i]; step[i] = s > 0.9 && s < 1.1 ? s : step[i]; } } }
            else {
                const double next = rho > 0 ? 1 / (2 * theta / delta - rho) : delta / theta;
                for (int64_t k = 0; k < nx * ny; k++) {
                    const double z = den[k] > 0 ? num[k] / den[k] : 0;
                    go[k] = rho > 0 ? next * rho * go[k] + 2 * next / delta * z : z / theta;
                    G[k] += go[k];
                }
                rho = next;
            }
        }
    }
    free(num); free(says); free(q);
}
static int cl_find(const uint8_t *in, int64_t n, ClFound *f) {
    memset(f, 0, sizeof *f);
    Calib *const c = &f->c;
    int at;
    double unit, mid;
    int64_t from = 0, words = n < CL_LEAST + 8 ? 0 : cl_where(in, n, &at, &c->be, &unit, &mid, &from);
    if (!words) return 0;
    float *const x = got(malloc(sizeof *x * (size_t)words));
    int64_t used[24] = {0}, start;
    for (int64_t i = 0; i < words; i++) {
        const uint8_t *const p = in + at + 4 * (from + i);
        const uint32_t v = cl_word(p, c->be) & 0x7fffff;
        used[v ? 23 - __builtin_ctz(v) : 0]++;
        x[i] = (float)(cl_float(p, c->be) / unit - mid);
    }
    for (int64_t few = 0, b = 23; b >= 0; b--) { few += used[b]; if (few * 50 > words) { c->M = b < 1 ? 1 : (int)b; break; } }     // one float of 50 may have more bits than the others
    enum { SOME = 4096 };
    float some[SOME];
    for (int i = 0; i < SOME; i++) some[i] = (float)fabs(x[words * i / SOME] + mid);
    qsort(some, SOME, sizeof *some, cl_up);
    const double usual = 4 * (some[SOME / 2] > 10 ? some[SOME / 2] : 10);
    c->W = cl_rows(x, words, mid, usual, &start);
    if (!c->W) { c->W = 1; start = 0; }                   // one step for all, and no rows that matter
    c->H = (words - start) / c->W;
    if (c->H < 8) { free(x); return 0; }
#ifndef CL_A
#define CL_A 4
#define CL_B 5
#endif
    c->a = c->W < 16 ? 0 : CL_A; c->b = c->W < 16 ? 8 : CL_B;
    c->head = at + 4 * (from + start);
    const int64_t nx = cl_wide(c), ny = cl_high(c), N = c->W * c->H;
    double *const step = got(malloc(sizeof *step * (size_t)(c->W + nx * ny))), *const G = step + c->W;
    cl_fit(c, x + start, mid, usual, step, G);
    double longest = 0;
    for (int64_t i = 0; i < c->W; i++) longest = step[i] > longest ? step[i] : longest;
    int e;
    frexp(longest * unit, &e);                            // below 2^e, so times 2^(25 - e) it is below 2^25
    f->notes = got(malloc((size_t)(4 * (c->W + nx * ny + N)) + 8)); f->k = got(calloc((size_t)N, 2)); f->off = got(malloc(2 * (size_t)N));
    uint32_t *const s = (uint32_t *)f->notes;
    int32_t *const g = (int32_t *)f->notes + c->W;
    for (int64_t i = 0; i < c->W; i++) s[i] = (uint32_t)(ldexp(step[i] * unit, 25 - e) + 0.5);
    double farthest = 1;
    for (int64_t i = 0; i < words; i++) if (fabs(x[i]) < 65536) { const double z = fabs(x[i] + mid); farthest = z > farthest ? z : farthest; }
    c->q = 36 - ilog2u((uint64_t)farthest); c->q = c->q > CL_Q ? CL_Q : c->q;      // so that the product has less than 63 bits
    c->E = 127 - (25 - e) - c->q;
    for (int64_t i = 0; i < nx * ny; i++) g[i] = fabs(G[i]) < 500 ? (int32_t)lrint(ldexp(G[i], c->q)) : 0;
    free(x);
    // The whole numbers. Those of almost all floats have to be within 65,536 of each other.
    int32_t *const k = got(malloc(sizeof *k * (size_t)N));
    int64_t *const line = got(malloc(sizeof *line * (size_t)nx)), exact = 0;
    int64_t low = INT32_MAX;
    for (int64_t y = 0, i = 0; y < c->H; y++) {
        cl_row(c, g, y, line);
        for (int64_t j = 0; j < c->W; j++, i++) {
            const double v = cl_float(in + c->head + 4 * i, c->be), r = v / (step[j] * unit) - ldexp((double)cl_back(c, line, j), -c->q);
            k[i] = fabs(r - mid) < 32000 ? (int32_t)lrint(r) : INT32_MAX;
            low = k[i] < low ? k[i] : low;
        }
    }
    c->low = low == INT32_MAX ? 0 : low;
    uint8_t *const far = f->notes + 4 * (c->W + nx * ny);
    int16_t *const off = got(malloc(sizeof *off * (size_t)N));
    int64_t out1 = 0;
    for (int64_t y = 0, i = 0; y < c->H; y++) {
        cl_row(c, g, y, line);
        for (int64_t j = 0; j < c->W; j++, i++) {
            const uint32_t v = cl_word(in + c->head + 4 * i, c->be);
            off[i] = CL_FAR2;
            if (k[i] != INT32_MAX && k[i] - c->low < 65536) {
                const int64_t to = cl_line(c, s[j], k[i], cl_back(c, line, j)), is = v >> 31 ? -(int64_t)(v & 0x7fffffff) : (int64_t)v, d = (is - to) / (1 << (23 - c->M));
                if (d > -CL_FAR2 && d < CL_FAR2 && cl_bits(c, to, (int)d) == v) off[i] = (int16_t)d;
            }
            exact += !off[i];
            out1 += off[i] != CL_FAR2 && (off[i] >= CL_FAR || off[i] <= -CL_FAR);
        }
    }
    c->wide = out1 * 100 > N;                             // each of those takes 4 bytes otherwise
    for (int64_t i = 0; i < N; i++) {
        if (!c->wide && (off[i] >= CL_FAR || off[i] <= -CL_FAR)) off[i] = CL_FAR2;
        if (off[i] == CL_FAR2) { memcpy(far + 4 * c->far++, in + c->head + 4 * i, 4); k[i] = i >= c->W ? k[i - c->W] : (int32_t)c->low; }     // what stands above costs the least
        const int z = (int)(k[i] - c->low);
        f->k[2 * i] = (uint8_t)z; f->k[2 * i + 1] = (uint8_t)(z >> 8);
        if (c->wide) { f->off[2 * i] = (uint8_t)off[i]; f->off[2 * i + 1] = (uint8_t)((uint16_t)off[i] >> 8); } else f->off[i] = (uint8_t)(off[i] == CL_FAR2 ? CL_FAR : off[i]);
    }
    free(off);
    free(k); free(line); free(step);
    f->m = 4 * (c->W + nx * ny + c->far);
    f->exact = (double)exact / (double)N;
    for (int64_t i = nx * ny - 1; i >= nx; i--) g[i] = (int32_t)((uint32_t)g[i] - (uint32_t)g[i - nx]);                        // knots less the ones above
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "calibrated: %lld x %lld floats from %lld, %s first, %d bits of fraction, steps near %.7g: %.4f are on the line, %lld as they are%s\n",
        (long long)c->W, (long long)c->H, (long long)c->head, c->be ? "high byte" : "low byte", c->M, unit, f->exact, (long long)c->far, c->wide ? ", last places in 2 bytes" : "");
    if (c->far * 10 > N) { cl_drop(f); return 0; }
    return 1;
}
