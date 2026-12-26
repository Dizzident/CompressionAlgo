// Hidden coordinates of a picture. Three channels that were computed from three others by a linear
// map and then rounded, as when luma and chroma become red, green and blue, take only a few of the
// values they could: the points of a lattice. Nothing here knows which map it was. The lattice is
// found as a crystal's is, by diffraction: the Fourier transform of the differences between pixels
// peaks at the vectors of the reciprocal lattice. The map is then fitted, and the hidden planes,
// which carry less, are coded in place of the channels.
#pragma once
enum { LT_WIDEST = 1 << 12 };                            // the values of each of the three axes: about 300 at most, as the weights add up to 1.1 or less
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "coder.h"

#define LT_F 32          // the transform's size along each axis
#define LT_PAIRS 12288   // differences that go into it
#define LT_PEAKS 10

typedef struct {
    double M[3][3], b[3];    // channel c = floor(M[c] k + b[c] + the tables' deviations)
    int lo[3], n[3];         // the range of each hidden coordinate
    int32_t *T[3][3];        // 16 fractional bits: channel c is the sum of T[c][i][k_i - lo_i], floored
    int16_t *dev[3][3];      // how far each entry is from the line, in 1/1024
} Lattice;

static void lt_free(Lattice *L) {
    for (int c = 0; c < 3; c++) for (int i = 0; i < 3; i++) { free(L->T[c][i]); free(L->dev[c][i]); }
}

static double lt_det(double a[3][3]) {
    return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
}
static int lt_inv(double a[3][3], double o[3][3]) {
    double d = lt_det(a);
    if (fabs(d) < 1e-9) return 0;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        int r0 = (j + 1) % 3, r1 = (j + 2) % 3, c0 = (i + 1) % 3, c1 = (i + 2) % 3;
        o[i][j] = (a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0]) / d;
    }
    return 1;
}

// An in-place transform of LT_F lines of `len` floats each, `stride` apart.
static void lt_fft(float *re, float *im, int stride, int len) {
    int bits = 0;
    while ((1 << bits) < LT_F) bits++;
    for (int i = 0; i < LT_F; i++) {
        int j = 0;
        for (int b = 0; b < bits; b++) j |= ((i >> b) & 1) << (bits - 1 - b);
        if (j > i) for (int t = 0; t < len; t++) {
            float x = re[i * stride + t]; re[i * stride + t] = re[j * stride + t]; re[j * stride + t] = x;
            x = im[i * stride + t]; im[i * stride + t] = im[j * stride + t]; im[j * stride + t] = x;
        }
    }
    for (int half = 1; half < LT_F; half *= 2)
        for (int k = 0; k < half; k++) {
            float wr = (float)cos(M_PI * k / half), wi = (float)-sin(M_PI * k / half);
            for (int i = k; i < LT_F; i += 2 * half) {
                float *ar = re + i * stride, *ai = im + i * stride, *br = ar + half * stride, *bi = ai + half * stride;
                for (int t = 0; t < len; t++) {
                    float xr = br[t] * wr - bi[t] * wi, xi = br[t] * wi + bi[t] * wr;
                    br[t] = ar[t] - xr; bi[t] = ai[t] - xi;
                    ar[t] += xr; ai[t] += xi;
                }
            }
        }
}

// Least squares: x = M k + b over the n rows of X and K (b left out when b is NULL). A direction in
// which the rows hardly vary says little of M, and there it stays about where it was.
static int lt_ls(const double (*X)[3], const double (*K)[3], const uint8_t *use, int n, double M[3][3], double *b) {
    double A[4][4] = {{0}}, B[4][3] = {{0}};
    int m = b ? 4 : 3;
    for (int i = 0; i < 3; i++) {
        A[i][i] = 100;
        for (int c = 0; c < 3; c++) B[i][c] = 100 * M[c][i];
    }
    for (int t = 0; t < n; t++) {
        if (!use[t]) continue;
        double v[4] = {K[t][0], K[t][1], K[t][2], 1};
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) A[i][j] += v[i] * v[j];
            for (int c = 0; c < 3; c++) B[i][c] += v[i] * X[t][c];
        }
    }
    for (int i = 0; i < m; i++) {
        int p = i;
        for (int r = i + 1; r < m; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r;
        if (fabs(A[p][i]) < 1e-6) return 0;
        for (int j = 0; j < m; j++) { double s = A[i][j]; A[i][j] = A[p][j]; A[p][j] = s; }
        for (int c = 0; c < 3; c++) { double s = B[i][c]; B[i][c] = B[p][c]; B[p][c] = s; }
        for (int r = 0; r < m; r++) {
            if (r == i) continue;
            double f = A[r][i] / A[i][i];
            for (int j = i; j < m; j++) A[r][j] -= f * A[i][j];
            for (int c = 0; c < 3; c++) B[r][c] -= f * B[i][c];
        }
    }
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < 3; i++) M[c][i] = B[i][c] / A[i][i];
        if (b) b[c] = B[3][c] / A[3][3];
    }
    return 1;
}

static inline uint32_t lt_rand(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; return *s ^= *s << 5; }

// The differences of a set of pairs, refitted: which lattice vector is each nearest to, then the map
// from those. Returns the mean square of what is left, for the pairs no longer than `reach`.
static double lt_refit(const double (*D)[3], int n, double reach, double M[3][3], double (*K)[3], uint8_t *use) {
    double W[3][3], s = 0;
    int m = 0;
    if (!lt_inv(M, W)) return 1e9;
    for (int t = 0; t < n; t++) {
        use[t] = fabs(D[t][0]) <= reach && fabs(D[t][1]) <= reach && fabs(D[t][2]) <= reach;
        if (!use[t]) continue;
        for (int i = 0; i < 3; i++) K[t][i] = nearbyint(W[i][0] * D[t][0] + W[i][1] * D[t][1] + W[i][2] * D[t][2]);
        for (int c = 0; c < 3; c++) {
            double e = D[t][c] - M[c][0] * K[t][0] - M[c][1] * K[t][1] - M[c][2] * K[t][2];
            s += e * e;
        }
        m++;
    }
    return m < 64 ? 1e9 : s / m;
}

// Looks for the map in the differences whose channels are at least `color` apart.
static int lt_find1(const uint8_t *rgb, int64_t px, int W, int color, Lattice *L) {
    memset(L, 0, sizeof *L);
    if (px < 16384 || px < 24 * (int64_t)W) return 0;
    enum { F = LT_F, FF = F * F, FFF = F * F * F };
    static const double TWO_PI = 6.283185307179586;
    double (*D)[3] = malloc(LT_PAIRS * sizeof *D), (*K)[3] = malloc(LT_PAIRS * sizeof *K);
    uint8_t *use = malloc(LT_PAIRS);
    float *re = calloc(FFF, sizeof(float)), *im = calloc(FFF, sizeof(float));
    uint32_t seed = 2463534242u;
    int n = 0, found = 0;
    // Pixels some way apart, neither of them clipped. Short differences go into the transform; the
    // long ones are for the fit.
    int64_t wide = 0, tried = 0;
    for (; tried < LT_PAIRS * 16 && n < LT_PAIRS; tried++) {
        int64_t p = (int64_t)(((uint64_t)lt_rand(&seed) * (uint64_t)(px - 9 * (int64_t)W - 9)) >> 32);
        int64_t q = p + 1 + (lt_rand(&seed) >> 8) % 8 + (int64_t)W * ((lt_rand(&seed) >> 8) % 9);
        const uint8_t *a = rgb + 3 * p, *b = rgb + 3 * q;
        int most = 0, ok = 1, d[3];
        for (int c = 0; c < 3; c++) {
            ok &= a[c] > 1 && a[c] < 254 && b[c] > 1 && b[c] < 254;
            d[c] = a[c] - b[c];
            most = abs(d[c]) > most ? abs(d[c]) : most;
        }
        int hi = d[0] > d[1] ? d[0] : d[1], lo = d[0] < d[1] ? d[0] : d[1];
        hi = hi > d[2] ? hi : d[2];
        lo = lo < d[2] ? lo : d[2];
        if (!ok || most < 3 || hi - lo < color) continue;
        for (int c = 0; c < 3; c++) D[n][c] = d[c];
        n++;
        if (most < F / 2) re[((d[0] & (F - 1)) * F + (d[1] & (F - 1))) * F + (d[2] & (F - 1))] += 1;
        else wide++;
    }
    if (n - wide < LT_PAIRS / 8) goto done;
    lt_fft(re, im, FF, FF);
    for (int i = 0; i < F; i++) lt_fft(re + i * FF, im + i * FF, F, F);
    for (int i = 0; i < FF; i++) lt_fft(re + i * F, im + i * F, 1, 1);
    // The peaks, strongest first. The transform of -w is that of w, so half of space will do.
    double pk[LT_PEAKS][3], ph[LT_PEAKS];
    int np = 0;
    float least = 0.2f * (float)(n - wide);
    for (int x = 0; x <= F / 2; x++) for (int y = 0; y < F; y++) for (int z = 0; z < F; z++) {
        float v = re[(x * F + y) * F + z];
        if (v < least) continue;
        int fx = x, fy = y < F / 2 ? y : y - F, fz = z < F / 2 ? z : z - F;
        if (fx * fx + fy * fy + fz * fz < 16) continue;   // the picture's own smoothness
        int top = 1;
        double at[3] = {fx, fy, fz};
        for (int dx = -1; dx <= 1 && top; dx++) for (int dy = -1; dy <= 1 && top; dy++) for (int dz = -1; dz <= 1; dz++)
            if (re[(((x + dx) & (F - 1)) * F + ((y + dy) & (F - 1))) * F + ((z + dz) & (F - 1))] > v) { top = 0; break; }
        if (!top) continue;
        for (int c = 0; c < 3; c++) {   // between the grid's points, by a parabola
            int dx = c == 0, dy = c == 1, dz = c == 2;
            float l = re[(((x - dx) & (F - 1)) * F + ((y - dy) & (F - 1))) * F + ((z - dz) & (F - 1))];
            float r = re[(((x + dx) & (F - 1)) * F + ((y + dy) & (F - 1))) * F + ((z + dz) & (F - 1))];
            float cv = l - 2 * v + r;
            if (cv < 0) at[c] += 0.5 * (l - r) / cv;
        }
        int dup = 0;
        for (int i = 0; i < np; i++) {
            double same = 0, neg = 0;
            for (int c = 0; c < 3; c++) {
                double a1 = pk[i][c] - at[c] / F, a2 = pk[i][c] + at[c] / F;
                same = fmax(same, fabs(a1 - nearbyint(a1)));
                neg = fmax(neg, fabs(a2 - nearbyint(a2)));
            }
            dup |= same < 0.02 || neg < 0.02;
        }
        if (dup) continue;
        int i = np < LT_PEAKS ? np++ : LT_PEAKS - 1;
        if (i == LT_PEAKS - 1 && np == LT_PEAKS && i < np && ph[i] > v && dup == 0 && np > i + 1) continue;
        for (; i > 0 && ph[i - 1] < v; i--) { ph[i] = ph[i - 1]; memcpy(pk[i], pk[i - 1], sizeof pk[i]); }
        ph[i] = v;
        for (int c = 0; c < 3; c++) pk[i][c] = at[c] / F;
    }
    // Three of them span the reciprocal lattice; the right three leave the least unexplained. A peak
    // near the edge may be the image of one just past it, as the channels are whole numbers.
    enum { TRIES = 5 };
    double err_of[TRIES], Mt[TRIES][3][3], Mb[3][3];
    int nt = 0;
    int top = np < 6 ? np : 6;
    for (int i = 0; i < top; i++) for (int j = i + 1; j < top; j++) for (int k = j + 1; k < top; k++) {
        int id[3] = {i, j, k}, edge[9], ne = 0;
        for (int e = 0; e < 9; e++) if (fabs(pk[id[e / 3]][e % 3]) > 0.36) edge[ne++] = e;
        if (ne > 6) continue;
        for (int s = 0; s < 1 << ne; s++) {
            double R[3][3], M[3][3];
            for (int e = 0; e < 9; e++) R[e / 3][e % 3] = pk[id[e / 3]][e % 3];
            for (int e = 0; e < ne; e++) if (s >> e & 1) R[edge[e] / 3][edge[e] % 3] -= R[edge[e] / 3][edge[e] % 3] > 0 ? 1 : -1;
            double dt = fabs(lt_det(R));
            if (dt < 0.02 || dt > 0.5 || !lt_inv(R, M)) continue;
            double err = lt_refit(D, 512, 10, M, K, use);
            // what chance would leave grows with the lattice's cell, so it is judged against that
            err /= pow(1 / dt, 2.0 / 3);
            // the few best, one for each size of cell
            double cell = fabs(lt_det(M));
            int at = nt, same = -1;
            for (int q = 0; q < nt; q++) if (fabs(fabs(lt_det(Mt[q])) - cell) < 0.08 * cell) same = q;
            if (same >= 0) { if (err >= err_of[same]) continue; at = same; }
            else if (nt < TRIES) nt++;
            else if (err >= err_of[at = TRIES - 1]) continue;
            for (; at > 0 && err_of[at - 1] > err; at--) { err_of[at] = err_of[at - 1]; memcpy(Mt[at], Mt[at - 1], sizeof M); }
            err_of[at] = err;
            memcpy(Mt[at], M, sizeof M);
        }
    }
    // the pixels for the last of the fit
    double mid[3];
    double (*X)[3] = malloc(LT_PAIRS * sizeof *X);
    int m = 0, cnt[3][256] = {{0}}, far[256] = {0};
    for (int64_t t = 0; t < LT_PAIRS * 4 && m < LT_PAIRS && nt; t++) {
        const uint8_t *a = rgb + 3 * (int64_t)(((uint64_t)lt_rand(&seed) * (uint64_t)px) >> 32);
        if (a[0] < 2 || a[1] < 2 || a[2] < 2 || a[0] > 253 || a[1] > 253 || a[2] > 253) continue;
        for (int c = 0; c < 3; c++) { X[m][c] = a[c] + 0.5; cnt[c][a[c]]++; }
        m++;
    }
    if (m < 2048) nt = 0;
    for (int c = 0; c < 3 && nt; c++) { int s = 0, v = 0; while ((s += cnt[c][v]) < m / 2) v++; mid[c] = v + 0.5; }
    for (int t = 0; t < m && nt; t++) far[(int)fmax(fabs(X[t][0] - mid[0]), fmax(fabs(X[t][1] - mid[1]), fabs(X[t][2] - mid[2])))]++;
    for (int tr = 0; tr < nt && !found; tr++) {
    memcpy(Mb, Mt[tr], sizeof Mb);
    int fits = 1;
    static const double reach[] = {8, 12, 15, 24, 40, 80, 255, 255};
    for (int r = 0; r < 8; r++)
        if (lt_refit(D, n, reach[r], Mb, K, use) < 1e8) fits &= lt_ls(D, K, use, n, Mb, NULL);
    // Where the lattice stands: the mean phase of the pixels along each reciprocal vector. Pixels
    // carry one rounding, where differences carry two, so the last of the fit is on them. It
    // starts from those near the middle, for which the map need not be exact yet, and grows.
    double R[3][3], b[3] = {0}, on = 0;
    static const double share[] = {0.05, 0.1, 0.25, 0.5, 0.8, 1, 1};
    for (int it = 0; it < 7 && fits; it++) {
        int s = 0, rad = 0;
        while (rad < 255 && (s += far[rad]) < share[it] * m) rad++;
        if (!(fits = lt_inv(Mb, R))) break;
        for (int t = 0; t < m; t++)
            use[t] = fabs(X[t][0] - mid[0]) < rad + 1 && fabs(X[t][1] - mid[1]) < rad + 1 && fabs(X[t][2] - mid[2]) < rad + 1;
        if (it == 0) {
            double ang[3];
            for (int i = 0; i < 3; i++) {
                double cs = 0, sn = 0;
                for (int t = 0; t < m; t++) {
                    if (!use[t]) continue;
                    double u = TWO_PI * (R[i][0] * (X[t][0] - mid[0]) + R[i][1] * (X[t][1] - mid[1]) + R[i][2] * (X[t][2] - mid[2]));
                    cs += cos(u); sn += sin(u);
                }
                ang[i] = atan2(sn, cs) / TWO_PI;
            }
            for (int c = 0; c < 3; c++) b[c] = mid[c] + Mb[c][0] * ang[0] + Mb[c][1] * ang[1] + Mb[c][2] * ang[2];
        }
        on = 0;
        for (int t = 0; t < m; t++) {
            if (!use[t]) continue;
            double v[3] = {X[t][0] - b[0], X[t][1] - b[1], X[t][2] - b[2]}, e = 0;
            for (int i = 0; i < 3; i++) K[t][i] = nearbyint(R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2]);
            for (int c = 0; c < 3; c++) e = fmax(e, fabs(v[c] - Mb[c][0] * K[t][0] - Mb[c][1] * K[t][1] - Mb[c][2] * K[t][2]));
            use[t] = e < 0.95;
            on += e < 0.6;
        }
        fits = lt_ls(X, K, use, m, Mb, b);
    }
    // By chance the points near enough would be a share 1.2^3 / det of all.
    double det = fabs(lt_det(Mb));
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lattice: %d peaks, det %.2f, near it %.3f\n", np, det, on / m);
    if (!fits || det < 2 || on < 0.8 * m || on < 1.5 * 1.728 / det * m) continue;
    memcpy(L->M, Mb, sizeof Mb);
    memcpy(L->b, b, sizeof b);
    found = 1;
    }
    free(X);
done:
    free(D); free(K); free(use); free(re); free(im);
    return found;
}

// Finds the map of the px pixels, W to a row. Returns 0 if there is none to be found, or if it
// would save less than a bit a pixel. Pairs that differ in brightness alone make the peaks clearer,
// but say nothing of the other two directions, so if they mislead it tries again without them.
static int lt_find(const uint8_t *rgb, int64_t px, int W, Lattice *L) {
    return lt_find1(rgb, px, W, 0, L) || lt_find1(rgb, px, W, 4, L);
}

// Many sets of coordinates fit the same lattice. A coordinate is a weighted sum of the channels, and
// each channel is off by up to a half or more, so rounding finds the right point only while the
// weights are small. Of the sets whose weights are about the smallest there are, the three
// coordinates that a pixel's two neighbors foretell best are taken. That also brings out planes
// that were stored at half the size and filled in between, where every other pixel is such a mean. The one that varies most, the brightness, goes first. Returns 0 if none do.
static int lt_reduce(const uint8_t *rgb, int64_t px, int W, Lattice *L) {
    enum { N = 2048 };
    double R[3][3], V[64][3], nb[2][N][3], size[64];
    int nv = 0, n = 0;
    if (!lt_inv(L->M, R)) return 0;
    for (int a = -3; a <= 3; a++) for (int b = -3; b <= 3; b++) for (int c = -3; c <= 3; c++) {
        if (a < 0 || (a == 0 && (b < 0 || (b == 0 && c <= 0))) || nv == 64) continue;   // v or -v, not both
        double v[3], z = 0;
        for (int ch = 0; ch < 3; ch++) { v[ch] = a * R[0][ch] + b * R[1][ch] + c * R[2][ch]; z += fabs(v[ch]); }
        if (z < 1.1) { size[nv] = z; memcpy(V[nv++], v, sizeof v); }
    }
    double at[2][N][3];   // even and odd columns: the pixel's channels, less its neighbors' mean
    for (int64_t t = 1; t < px - 3 && n < N; t += px / N + 1) {
        int64_t x = t % W;
        if (x < 1 || x > W - 3) continue;
        for (int o = 0; o < 2; o++) for (int c = 0; c < 3; c++) {
            const uint8_t *a = rgb + 3 * (t + o) + c;
            at[(x + o) & 1][n][c] = a[0] + 0.5 - L->b[c];
            nb[(x + o) & 1][n][c] = (a[-3] + a[3]) / 2.0 + 0.5 - L->b[c];
        }
        n++;
    }
    double cost[64], best = 1e18, det = fabs(lt_det(R));
    for (int i = 0; i < nv; i++) {
        double e[2] = {0, 0};
        for (int o = 0; o < 2; o++) for (int t = 0; t < n; t++) {
            double v = V[i][0] * at[o][t][0] + V[i][1] * at[o][t][1] + V[i][2] * at[o][t][2];
            double m = V[i][0] * nb[o][t][0] + V[i][1] * nb[o][t][1] + V[i][2] * nb[o][t][2];
            e[o] += fabs(v - m);
        }
        cost[i] = e[0] < e[1] ? e[0] : e[1];
    }
    int id[3] = {-1, -1, -1};
    double least = 9;
    for (int pass = 0; pass < 2; pass++)   // the smallest weights first, then the best near them
        for (int i = 0; i < nv; i++) for (int j = i + 1; j < nv; j++) for (int k = j + 1; k < nv; k++) {
            double t[3][3], c = cost[i] + cost[j] + cost[k], z = fmax(size[i], fmax(size[j], size[k]));
            if (pass == 0 ? z >= least : c >= best || z > least * 1.1) continue;
            memcpy(t[0], V[i], sizeof t[0]); memcpy(t[1], V[j], sizeof t[1]); memcpy(t[2], V[k], sizeof t[2]);
            if (fabs(fabs(lt_det(t)) - det) > 0.1 * det) continue;   // they must span all of it
            if (pass == 0) { least = z; continue; }
            best = c; id[0] = i; id[1] = j; id[2] = k;
        }
    if (id[0] < 0) return 0;
    for (int i = 0; i < 2; i++) for (int j = i + 1; j < 3; j++)
        if (cost[id[j]] > cost[id[i]]) { int t = id[i]; id[i] = id[j]; id[j] = t; }
    for (int i = 0; i < 3; i++) memcpy(R[i], V[id[i]], sizeof R[i]);
    return lt_inv(R, L->M);
}

static inline int lt_clip(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
static inline int lt_out(const Lattice *L, int c, const int *k) {
    return lt_clip((int32_t)((uint32_t)L->T[c][0][k[0] - L->lo[0]] + (uint32_t)L->T[c][1][k[1] - L->lo[1]] + (uint32_t)L->T[c][2][k[2] - L->lo[2]]) >> 16);
}
static inline int lt_makes(const Lattice *L, const int *k, const uint8_t *a) {
    for (int i = 0; i < 3; i++) if (k[i] < L->lo[i] || k[i] >= L->lo[i] + L->n[i]) return 0;
    return lt_out(L, 0, k) == a[0] && lt_out(L, 1, k) == a[1] && lt_out(L, 2, k) == a[2];
}

// The tables from the line and the deviations. The map is first rounded as the stream holds it.
static void lt_tables(Lattice *L) {
    for (int c = 0; c < 3; c++) for (int i = 0; i < 3; i++) {
        L->T[c][i] = realloc(L->T[c][i], sizeof(int32_t) * L->n[i]);
        for (int v = 0; v < L->n[i]; v++) {
            double x = L->M[c][i] * (v + L->lo[i]) + (i == 0 ? L->b[c] : 0);
            L->T[c][i][v] = (int32_t)((uint32_t)lrint(x * 65536) + (uint32_t)(L->dev[c][i][v] * 64));
        }
    }
}
static void lt_round(Lattice *L) {
    for (int c = 0; c < 3; c++) {
        L->b[c] = nearbyint(L->b[c] * 1048576) / 1048576;
        for (int i = 0; i < 3; i++) L->M[c][i] = nearbyint(L->M[c][i] * 1048576) / 1048576;
    }
}

// The points that make each pixel exactly. Where a channel is clipped several do, and the one like
// the pixel before is taken. Returns how many pixels no point near makes.
static int64_t lt_assign(const uint8_t *rgb, int64_t px, const Lattice *L, int32_t **P, int again) {
    int64_t bad = 0;
    int last[3] = {P[0][0], P[1][0], P[2][0]};
    for (int64_t t = 0; t < px; t++) {
        const uint8_t *a = rgb + 3 * t;
        int k[3] = {P[0][t], P[1][t], P[2][t]};
        int cut = a[0] == 0 || a[1] == 0 || a[2] == 0 || a[0] == 255 || a[1] == 255 || a[2] == 255;
        if ((cut && !again) || !lt_makes(L, k, a)) {
            int best = 1 << 30, rad = cut ? 4 : 1, bk[3] = {k[0], k[1], k[2]};
            if (cut && lt_makes(L, last, a)) { best = 0; memcpy(bk, last, sizeof bk); }
            for (int d1 = -rad; d1 <= rad && best > 0; d1++) for (int d2 = -rad; d2 <= rad; d2++) {
                const int side = 4 * (abs(k[1] + d1 - last[1]) + abs(k[2] + d2 - last[2]));
                if (side >= best) continue;           // none of these can be nearer
                for (int d0 = -rad; d0 <= rad; d0++) {
                    int q[3] = {k[0] + d0, k[1] + d1, k[2] + d2};
                    int far = abs(q[0] - last[0]) + side;
                    if (far < best && lt_makes(L, q, a)) { best = far; memcpy(bk, q, sizeof bk); }
                }
            }
            bad += best == 1 << 30;
            memcpy(k, bk, sizeof k);
            P[0][t] = k[0]; P[1][t] = k[1]; P[2][t] = k[2];
        }
        memcpy(last, k, sizeof last);
    }
    return bad;
}

// Each channel is a sum of one table for each coordinate, rounded down. Straight lines may miss
// some pixels, as when a term was rounded before it was added. Then the entries move, a table at a
// time, each to where it is right for the most pixels; one that is right where it is stays, so that
// the stream need not hold it.
static void lt_learn(const uint8_t *rgb, int64_t px, Lattice *L, int32_t **P) {
    enum { BINS = 256, UNIT = 128 };   // where a pixel's range begins, from -1 to 1, in 1/128
    int most = L->n[0] > L->n[1] ? L->n[0] : L->n[1];
    most = most > L->n[2] ? most : L->n[2];
    int32_t *hist = malloc(sizeof(int32_t) * BINS * most);
    int64_t step = px / 60000 + 1;
    step |= 1;
    // The pixels that each sweep looks at, side by side: their places in the tables, and their colors. Those that may be clipped are left out.
    enum { SWEEPS = 6, PART = 1024 };
    const int64_t room = px / step + 2;
    uint16_t *place = malloc(sizeof(uint16_t) * 3 * room * SWEEPS);
    uint8_t *color = malloc(3 * room * SWEEPS);
    int64_t many[SWEEPS];
    for (int w = 0; w < SWEEPS; w++) many[w] = -1;
    for (int c = 0; c < 3; c++)
        for (int sweep = 0; sweep < SWEEPS; sweep++) {
            int64_t miss = 0, seen = 0;
            uint16_t *at[3];
            uint8_t *is[3];
            for (int i = 0; i < 3; i++) { at[i] = place + (sweep * 3 + i) * room; is[i] = color + (sweep * 3 + i) * room; }
            if (many[sweep] < 0) {
                int64_t m = 0;
                for (int64_t t = sweep % step; t < px; t += step) {
                    const uint8_t *a = rgb + 3 * t;
                    if (a[0] < 1 || a[1] < 1 || a[2] < 1 || a[0] > 254 || a[1] > 254 || a[2] > 254) continue;
                    for (int i = 0; i < 3; i++) { at[i][m] = (uint16_t)(P[i][t] - L->lo[i]); is[i][m] = a[i]; }
                    m++;
                }
                many[sweep] = m;
            }
            for (int q = 0; q < 3; q++) {
                int i = 2 - q;                    // the brightness last
                int32_t *const *T = L->T[c];
                memset(hist, 0, sizeof(int32_t) * BINS * L->n[i]);
                miss = 0;
                seen = many[sweep];
                for (int64_t t = 0; t < seen; t += PART) {
                    const int n = (int)(seen - t < PART ? seen - t : PART);
                    const uint16_t *p0 = at[0] + t, *p1 = at[1] + t, *p2 = at[2] + t, *pi = at[i] + t;
                    const uint8_t *a = is[c] + t;
                    const int32_t *t0 = T[0], *t1 = T[1], *t2 = T[2];
                    int32_t e[PART];
                    int off = 0;
                    for (int k = 0; k < n; k++) {
                        const int s = t0[p0[k]] + t1[p1[k]] + t2[p2[k]];
                        off += (s >> 16) != a[k];
                        e[k] = (((a[k] << 16) - s + 511) >> 9) + UNIT * 3 / 2;   // it allows additions from e to e + 1, in 1/128
                    }
                    miss += off;
                    for (int k = 0; k < n; k++) if ((uint32_t)e[k] < UNIT * 2) hist[pi[k] * BINS + e[k]]++;
                }
                if (miss * 5000 <= seen) break;
                for (int v = 0; v < L->n[i]; v++) {
                    const int32_t *h = hist + (int64_t)v * BINS;
                    int cover = 0, top = 0, from = 0, to = 0, here = 0;
                    for (int d = 0; d < BINS; d++) {     // adding d - 192 is right for those that began in the 128 up to it
                        cover += h[d] - (d >= UNIT ? h[d - UNIT] : 0);
                        if (d == UNIT * 3 / 2) here = cover;
                        if (cover > top) { top = cover; from = to = d; }
                        else if (cover == top && to == d - 1) to = d;
                    }
                    if (top <= here) continue;
                    L->dev[c][i][v] = (int16_t)(L->dev[c][i][v] + ((from + to) / 2 - UNIT * 3 / 2) * (1024 / UNIT));
                    L->T[c][i][v] += ((from + to) / 2 - UNIT * 3 / 2) * 512;
                }
            }
            if (miss * 5000 <= seen) break;
        }
    free(place); free(color);
    free(hist);
}

// Reads the channels as hidden planes P. A pixel that no point makes keeps the point nearest to it,
// and is an exception: bad[] counts them. Returns their number.
static int64_t lt_split(const uint8_t *rgb, int64_t px, int W, Lattice *L, int32_t **P) {
    double R[3][3];
    lt_inv(L->M, R);
    float r[3][3], o[3];
    for (int i = 0; i < 3; i++) {
        o[i] = 0;
        for (int c = 0; c < 3; c++) { r[i][c] = (float)R[i][c]; o[i] += (float)(R[i][c] * (0.5 - L->b[c])); }
    }
    int lo[3] = {1 << 30, 1 << 30, 1 << 30}, hi[3] = {-(1 << 30), -(1 << 30), -(1 << 30)};
    for (int i = 0; i < 3; i++) {
        int32_t *p = P[i];
        float a = r[i][0], b = r[i][1], c = r[i][2], z = o[i];
        for (int64_t t = 0; t < px; t++) p[t] = (int32_t)floorf(a * rgb[3 * t] + b * rgb[3 * t + 1] + c * rgb[3 * t + 2] + z + 0.5f);
        for (int64_t t = 0; t < px; t++) { lo[i] = p[t] < lo[i] ? p[t] : lo[i]; hi[i] = p[t] > hi[i] ? p[t] : hi[i]; }
        L->lo[i] = lo[i] - 4;
        L->n[i] = hi[i] - lo[i] + 9;
    }
    for (int c = 0; c < 3; c++) for (int i = 0; i < 3; i++) L->dev[c][i] = calloc(L->n[i], sizeof(int16_t));
    lt_round(L);
    lt_tables(L);
    (void)W;
    int64_t bad = 0;
    for (int round = 0; round < 2; round++) {
        lt_learn(rgb, px, L, P);
        bad = lt_assign(rgb, px, L, P, round);
        if (bad * 1000 <= px) break;
    }
    return bad;
}

// ---------------------------------------------------------------- planes filled in between
// A hidden plane may have been stored at half the width and height, every other pixel then set to
// a mean of its two or four nearest. Which pixels are real, and how the means were rounded, is read
// off the plane.
typedef struct { int on, py, px, h, v, d; } LtUps;
enum { LT_H = 3, LT_D = 21 };
static inline int lt_mean2(int a, int b, int r) { return r == 2 ? a : (a + b + r) >> 1; }
static inline int lt_mean4(int a, int b, int c, int d, int r) {   // a b above, c d below
    if (r < 4) return (a + b + c + d + r) >> 2;
    if (r == 20) return a;
    int across = r < 12, o = (r - 4) & 7;
    int s = across ? (a + b + (o & 1)) >> 1 : (a + c + (o & 1)) >> 1;
    int t = across ? (c + d + (o & 1)) >> 1 : (b + d + (o & 1)) >> 1;
    return (s + t + (o >> 1 & 1)) >> 1;
}
// The value foretold at (x, y), from the real pixels' plane q, cw to a row and ch rows.
static inline int lt_fill(const LtUps *u, const int32_t *q, int cw, int64_t ch, int64_t y, int x) {
    int64_t y0 = (y - u->py) >> 1, y1 = y0 + ((y ^ u->py) & 1);
    int x0 = (x - u->px) >> 1, x1 = x0 + ((x ^ u->px) & 1);
    int odd = (int)((y ^ u->py) & 1) * 2 + ((x ^ u->px) & 1);
    y0 = y0 < 0 ? 0 : y0 >= ch ? ch - 1 : y0; y1 = y1 < 0 ? 0 : y1 >= ch ? ch - 1 : y1;
    x0 = x0 < 0 ? 0 : x0 >= cw ? cw - 1 : x0; x1 = x1 < 0 ? 0 : x1 >= cw ? cw - 1 : x1;
    const int32_t *a = q + y0 * cw, *b = q + y1 * cw;
    return odd == 0 ? a[x0] : odd == 1 ? lt_mean2(a[x0], a[x1], u->h) : odd == 2 ? lt_mean2(a[x0], b[x0], u->v)
                                                                               : lt_mean4(a[x0], a[x1], b[x0], b[x1], u->d);
}

// How plane p was filled in, if nine tenths or more of the pixels between say so.
static LtUps lt_ups(const int32_t *p, int W, int64_t rows) {
    LtUps best = {0};
    int64_t most = 0, total = 1;
    if (W < 16 || rows < 32) return best;
    int64_t step = rows / 12 > 4 ? rows / 12 : 4;
    for (int par = 0; par < 4; par++) {
        int py = par >> 1, px = par & 1;
        int64_t nh[LT_H] = {0}, nv[LT_H] = {0}, nd[LT_D] = {0}, all = 0;
        for (int64_t y = 2 + py; y + 2 < rows; y += step & ~1ll)
            for (int x = 2 + px; x + 2 < W; x += 2) {
                const int32_t *a = p + y * W + x;
                int e = a[0], r = a[2], d = a[2 * W], dr = a[2 * W + 2];
                for (int k = 0; k < LT_H; k++) { nh[k] += a[1] == lt_mean2(e, r, k); nv[k] += a[W] == lt_mean2(e, d, k); }
                for (int k = 0; k < LT_D; k++) nd[k] += a[W + 1] == lt_mean4(e, r, d, dr, k);
                all += 3;
            }
        LtUps u = {1, py, px, 0, 0, 0};
        for (int k = 1; k < LT_H; k++) { if (nh[k] > nh[u.h]) u.h = k; if (nv[k] > nv[u.v]) u.v = k; }
        for (int k = 1; k < LT_D; k++) if (nd[k] > nd[u.d]) u.d = k;
        int64_t got = nh[u.h] + nv[u.v] + nd[u.d];
        if (got > most) { most = got; total = all; best = u; }
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "filled in: %.4f of %lld, parity %d %d, rules %d %d %d\n", (double)most / total, (long long)total, best.py, best.px, best.h, best.v, best.d);
    if (most * 10 < total * 9) best.on = 0;
    return best;
}

// ---------------------------------------------------------------- what the planes leave out
// Codes the tables' deviations, the pixels between real ones that are not as foretold, and the
// pixels that no point makes. K are the full planes, Q the real pixels of planes 1 and 2. When
// decoding, it fills in planes 1 and 2 and writes the channels.
typedef struct { Res dev, miss, gap; uint16_t cell[256], pix[3][16]; } LtSide;

static void lt_side(Coder *c, Lattice *L, uint8_t *rgb, int32_t **K, int32_t **Q, const LtUps *u, int W, int64_t rows) {
    LtSide *S = malloc(sizeof *S);
    res_init(&S->dev); res_init(&S->miss); res_init(&S->gap);
    for (int i = 0; i < 256; i++) S->cell[i] = 3000;
    for (int i = 0; i < 48; i++) S->pix[i / 16][i % 16] = 30000;
    int64_t px = rows * W;
    for (int ch = 0; ch < 3; ch++) for (int i = 0; i < 3; i++) {
        if (c->dec) L->dev[ch][i] = calloc(L->n[i], sizeof(int16_t));
        int k1 = 0, k2 = 0;
        for (int v = 0; v < L->n[i]; v++) {
            uint64_t z = res_code(&S->dev, c, (k1 + k2 + 1) >> 1, zigzag(L->dev[ch][i][v]));
            L->dev[ch][i][v] = (int16_t)unzigzag(z);
            k2 = k1; k1 = ilog2u(z);
        }
        must(!coder_over(c));
    }
    if (c->dec) lt_tables(L);
    if (u[1].on) {
        // By cells of a real pixel and the three foretold from it and its neighbors.
        int py = u[1].py, pxx = u[1].px, cw = (W + 1 - pxx) / 2, cells = W / 2 + 2;
        int64_t ch = (rows + 1 - py) / 2;
        uint8_t *was = got(calloc(2 * (cells + 2), 1));
        for (int64_t cy = 0; cy * 2 < rows + 1; cy++) {
            must(!coder_over(c));
            uint8_t *up = was + (cy & 1 ? 0 : cells + 2) + 1, *now = was + (cy & 1 ? cells + 2 : 0) + 1;
            for (int cx = 0; cx * 2 < W + 1; cx++) {
                int64_t at[3]; int m = 0, d[3][2], any = 0, f[3][2];
                for (int q = 0; q < 4; q++) {
                    int64_t y = cy * 2 + (q >> 1); int x = cx * 2 + (q & 1);
                    y -= py; x -= pxx;
                    if (y < 0 || x < 0 || y >= rows || x >= W) continue;
                    if (!((y ^ py) & 1) && !((x ^ pxx) & 1)) {
                        if (c->dec) for (int i = 1; i < 3; i++) K[i][y * W + x] = Q[i][((y - py) >> 1) * cw + ((x - pxx) >> 1)];
                        continue;
                    }
                    at[m] = y * W + x;
                    for (int i = 0; i < 2; i++) {
                        f[m][i] = lt_fill(&u[i + 1], Q[i + 1], cw, ch, y, x);
                        d[m][i] = c->dec ? 0 : K[i + 1][at[m]] - f[m][i];
                        any |= d[m][i] != 0;
                    }
                    m++;
                }
                int ctx = now[cx - 1] | up[cx] << 2 | up[cx + 1] << 4 | up[cx - 1] << 6;
                any = m ? code_p(c, any, &S->cell[ctx], 5) : 0;
                int n = 0;
                if (any) for (int q = 0; q < m; q++) for (int i = 0; i < 2; i++) {
                    int hit = code_p(c, d[q][i] != 0, &S->pix[q][i * 8 + (i ? (d[q][0] != 0) * 4 : 0) + (n > 2 ? 2 : n)], 5);
                    if (hit) {
                        int neg = code_p(c, d[q][i] < 0, &S->pix[q][i * 8 + 7], 5);
                        const uint32_t z = (uint32_t)res_code(&S->miss, c, i, (uint64_t)(abs(d[q][i]) - 1)) + 1;
                        d[q][i] = (int)(neg ? 0 - z : z);
                        n++;
                    }
                }
                now[cx] = (uint8_t)(n > 3 ? 3 : n);
                if (c->dec) for (int q = 0; q < m; q++) for (int i = 0; i < 2; i++) K[i + 1][at[q]] = (int32_t)((uint32_t)f[q][i] + (uint32_t)(any ? d[q][i] : 0));
            }
            now[-1] = 0;
        }
        free(was);
    }
    // The pixels that no point makes, by the gaps between them.
    if (c->dec)                                       // what is damaged may lie outside the tables
        for (int i = 0; i < 3; i++) {
            const int32_t lo = L->lo[i], hi = lo + L->n[i] - 1;
            for (int64_t t = 0; t < px; t++) K[i][t] = K[i][t] < lo ? lo : K[i][t] > hi ? hi : K[i][t];
        }
    if (c->dec)
        for (int64_t t = 0; t < px; t++)
            for (int ch = 0; ch < 3; ch++)
                rgb[3 * t + ch] = (uint8_t)lt_clip((int32_t)((uint32_t)L->T[ch][0][K[0][t] - L->lo[0]] + (uint32_t)L->T[ch][1][K[1][t] - L->lo[1]] + (uint32_t)L->T[ch][2][K[2][t] - L->lo[2]]) >> 16);
    int64_t last = -1;
    for (int64_t t = 0; t <= px; t++) {
        if (c->dec) {
            const uint64_t far = res_code(&S->gap, c, 20, 0);
            must(!coder_over(c));
            t = far >= (uint64_t)(px - last - 1) ? px : last + 1 + (int64_t)far;
        }
        else if (t < px) {
            int k[3] = {K[0][t], K[1][t], K[2][t]};
            if (lt_makes(L, k, rgb + 3 * t)) continue;
        }
        if (!c->dec) res_code(&S->gap, c, 20, (uint64_t)(t - last - 1));
        last = t;
        if (t >= px) break;
        for (int ch = 0; ch < 3; ch++) {
            int k[3] = {K[0][t], K[1][t], K[2][t]}, v = lt_out(L, ch, k);
            uint64_t z = res_code(&S->gap, c, ch, zigzag(rgb[3 * t + ch] - v));
            rgb[3 * t + ch] = (uint8_t)(v + unzigzag(z));
        }
    }
    must(!coder_over(c));
    free(S);
}

// Where more than one point makes a pixel, or none does, planes 1 and 2 take what is foretold.
static void lt_agree(const uint8_t *rgb, const Lattice *L, int32_t **K, int32_t **Q, const LtUps *u, int W, int64_t rows) {
    int cw = (W + 1 - u[1].px) / 2;
    int64_t ch = (rows + 1 - u[1].py) / 2;
    for (int64_t y = 0; y < rows; y++) for (int x = 0; x < W; x++) {
        if (!((y ^ u[1].py) & 1) && !((x ^ u[1].px) & 1)) continue;
        int64_t t = y * W + x;
        int f1 = lt_fill(&u[1], Q[1], cw, ch, y, x), f2 = lt_fill(&u[2], Q[2], cw, ch, y, x);
        if (K[1][t] == f1 && K[2][t] == f2) continue;
        int k[3] = {K[0][t], K[1][t], K[2][t]}, makes = lt_makes(L, k, rgb + 3 * t);
        for (int d = 0; d < 9; d++) {
            int q[3] = {k[0] + (d & 1 ? (d + 1) / 2 : -d / 2), f1, f2};
            if (lt_makes(L, q, rgb + 3 * t)) { K[0][t] = q[0]; K[1][t] = f1; K[2][t] = f2; makes = 1; break; }
        }
        if (!makes && f1 >= L->lo[1] && f1 < L->lo[1] + L->n[1] && f2 >= L->lo[2] && f2 < L->lo[2] + L->n[2]) { K[1][t] = f1; K[2][t] = f2; }
    }
}
