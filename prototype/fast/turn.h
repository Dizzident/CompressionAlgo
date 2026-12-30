// Numbers that don't start on a multiple of their size, or have their high byte first.
//
// The predictors of numbers, pictures and hidden units read words of 2, 4 or 8 bytes from the first byte on, low byte
// first. A header of an odd length, or a format from a machine of the other kind, hides the numbers from them. Read the right
// way, neighbors are close to each other, and read in any other way they are not, so the values alone tell where a
// word starts and which way round it is. The words are then turned round, and the bytes before the first go to the end.
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct { int w, swap, skip, near; } Turn;                 // near: hardly better than the plain way

static inline uint64_t tu_load(const uint8_t *p, int w, int swap) {
    if (w == 2) { uint16_t v; memcpy(&v, p, 2); return swap ? __builtin_bswap16(v) : v; }
    if (w == 4) { uint32_t v; memcpy(&v, p, 4); return swap ? __builtin_bswap32(v) : v; }
    if (w == 3) return swap ? (uint64_t)p[0] << 16 | (uint64_t)p[1] << 8 | p[2] : (uint64_t)p[2] << 16 | (uint64_t)p[1] << 8 | p[0];
    uint64_t v;
    memcpy(&v, p, 8);
    return swap ? __builtin_bswap64(v) : v;
}
static inline float tu_log(float x) {                 // about log2(1 + |x|)
    union { float f; int32_t i; } u = {1 + (x < 0 ? -x : x)};
    return (float)(u.i - 0x3F800000) * (1.0f / (1 << 23));
}
// Bits a byte for what is left of the words after the best of three ways to foretell each from those before it: the word a
// record earlier, a line through the last two, and a least-squares fit of the last steps. A low byte read with the high byte of the
// word after it changes nearly as slowly as the word itself, and only the finer two tell them apart.
static double tu_least(const float *d, int from, int m, int c, int w);
// *sound: the same if low bits that never change are free (num_low)
static double tu_cost(const uint8_t *in, int64_t n, int st, int w, int swap, double *sound) {
    enum { MOST = 2048 };
    const int c = st / w, m = (int)(n / w) - c, from = 2 * c + 1;      // d[i] is the step from word i to word i + c
    float d[MOST];
    const int up = 64 - 8 * w;
    if (m > MOST || m < from + 64) return *sound = 1e30;
    int64_t e[MOST], any = 0, ones = 0, moves = 0;
    for (int i = 0; i < m; i++) { e[i] = (int64_t)((tu_load(in + (int64_t)(i + c) * w, w, swap) - tu_load(in + (int64_t)i * w, w, swap)) << up) >> up; any |= e[i]; ones += e[i] & 1; moves += e[i] != 0; }
    if (w <= 4 && (ones == 1 || ones == 2) && moves * 2 > m) {                // one odd word makes two changes, so only the bits that change three times count
        int64_t once = 0, twice = 0; any = 0;
        for (int i = 0; i < m; i++) { any |= twice & e[i]; twice |= once & e[i]; once |= e[i]; }
    }
    for (int i = 0; i < m; i++) d[i] = (float)e[i];
    const double all = *sound = tu_least(d, from, m, c, w);
    if (w > 4 || !any || any & 15) return all;                                // (fewer than 4 are so in tables, too)
    const float whole = 1.0f / (float)(any & -any);
    for (int i = 0; i < m; i++) d[i] *= whole;
    *sound = tu_least(d, from, m, c, w);
    return all;
}
static double tu_least(const float *d, int from, int m, int c, int w) {
    float one = 0, two = 0, A[3][3] = {{0}}, b[3] = {0};
    const float unit = w <= 3 ? 1 : w == 4 ? 0x1p-16f : 0x1p-48f;        // so that no sum of squares is too large for a float
    float a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0, b0 = 0, b1 = 0, b2 = 0;
#pragma omp simd reduction(+ : one, two, a00, a01, a02, a11, a12, a22, b0, b1, b2)
    for (int i = from; i < m; i++) {
        const float t = d[i], p = d[i - c], q = d[i - 2 * c], r = d[i - 1];
        one += tu_log(t); two += tu_log(t - p);
        const float T = t * unit, P = p * unit, Q = q * unit, R = r * unit;
        a00 += P * P; a01 += P * Q; a02 += P * R; a11 += Q * Q; a12 += Q * R; a22 += R * R;
        b0 += T * P; b1 += T * Q; b2 += T * R;
    }
    A[0][0] = a00 * 1.0001f; A[1][0] = a01; A[2][0] = a02; A[1][1] = a11 * 1.0001f; A[2][1] = a12; A[2][2] = a22 * 1.0001f;
    b[0] = b0; b[1] = b1; b[2] = b2;
    if (c == 1) { A[2][0] = A[2][1] = 0; A[2][2] = 1; b[2] = 0; }      // r is p
    double L[3][3], y[3], v[3];
    int fits = 1;
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k <= i; k++) {
            double z = A[i][k];
            for (int g = 0; g < k; g++) z -= L[i][g] * L[k][g];
            if (i == k) { fits &= z > 0 && z < 1e30; L[i][i] = z > 0 ? __builtin_sqrt(z) : 1; } else L[i][k] = z / L[k][k];
        }
        double z = b[i];
        for (int g = 0; g < i; g++) z -= L[i][g] * y[g];
        y[i] = z / L[i][i];
    }
    for (int i = 2; i >= 0; i--) { double z = y[i]; for (int g = i + 1; g < 3; g++) z -= L[g][i] * v[g]; v[i] = z / L[i][i]; }
    double least = one < two ? one : two;
    if (fits) {
        const float v0 = (float)v[0], v1 = (float)v[1], v2 = (float)v[2];
        float fit = 0;
#pragma omp simd reduction(+ : fit)
        for (int i = from; i < m; i++) fit += tu_log(d[i] - v0 * d[i - c] - v1 * d[i - 2 * c] - v2 * d[i - 1]);
        if (fit < least) least = fit;
    }
    return least / ((m - from) * w);
}
static double tu_bytes(const uint8_t *in, int64_t n, int st) {
    int64_t sum = 0;
    for (int64_t i = st; i < n; i++) { const int d = (int8_t)(in[i] - in[i - st]); sum += 33 - __builtin_clz((unsigned)(d < 0 ? -d : d) | 1); }
    return (double)sum / (double)(n - st);
}

// The ways to read the data that leave clearly less than the plain one does: at most one for each size of a
// word. For text, code and pictures of bytes all ways are within 1%, and the right one is at least 7% better than any other. But the low bytes of loud sound are noise: read with
// the high byte of the next sample, they make words nearly as smooth. Such ways are `near`, and only count if the words look like sound (sound.h) and the data are numbers already.
static int tu_find(const uint8_t *in, int64_t n, const int *periods, int np, Turn out[4]) {
    enum { LOOK = 3072, FAR = 256, SPOTS = 3 };
    if (n < 8192) return 0;
    const int64_t look = n / 4 < LOOK ? n / 4 / 8 * 8 : LOOK;
    const uint8_t *at[SPOTS];                         // words start at the same phase everywhere, so these are multiples of 8 from the start
    for (int k = 0; k < SPOTS; k++) at[k] = in + (int64_t)((double)(n - look - 8) * (0.21 + 0.29 * k)) / 8 * 8;
    int st[24] = {2, 4, 6, 8, 12, 16}, ns = 6, found = 0;
    for (int i = 0; i < np && ns < 24; i++) if (periods[i] <= FAR && periods[i] % 2 == 0) st[ns++] = periods[i];
    double by[24] = {0}, cost[4], least = 1e30;
    for (int i = 0; i < ns; i++) for (int k = 0; k < SPOTS; k++) by[i] += tu_bytes(at[k], look, st[i]);
    for (int w = 2; w <= 8; w *= 2) {
        int s = -1;                                   // the length of a record whose bytes are closest: that doesn't depend on how they are read
        for (int i = 0; i < ns; i++) if (st[i] % w == 0 && (s < 0 || by[i] < by[s])) s = i;
        double plain = 0, low = 1e30, plain_sound = 0, low_sound = 1e30;
        Turn t = {w, 0, 0, 0}, sound = t;
        for (int skip = 0; skip < w; skip++) for (int swap = 0; swap < 2; swap++) {
            double c = 0, c2 = 0, is;
            for (int k = 0; k < SPOTS; k++) c += tu_cost(at[k] + skip, look, st[s], w, swap, &is), c2 += is;
            if (!skip && !swap) plain = c, plain_sound = c2;
            else { if (c < low) low = c, t.swap = swap, t.skip = skip; if (c2 < low_sound) low_sound = c2, sound.swap = swap, sound.skip = skip; }
        }
        if (w <= 4 && low_sound < plain_sound * 0.985 && so_turned(in, n, w, sound.skip, sound.swap)) { low = low_sound; t = sound; t.near = low >= plain_sound * 0.95; }
        else if (low >= plain * 0.95) continue;
        cost[found] = low; out[found++] = t; least = low < least ? low : least;
    }
    // Words of 3 bytes: only if bytes are closest to those 3, 6, 12 or so before. The numbers path finds where they begin, but not that their high byte comes first
    double three = 0; int s3 = 3;
    for (int k = 0; k < SPOTS; k++) three += tu_bytes(at[k], look, 3);
    for (int i = 0; i < ns; i++) if (by[i] < three || (by[i] == three && st[i] < s3)) { three = by[i]; s3 = st[i]; }
    for (int i = 0; i < np; i++) if (periods[i] <= FAR && periods[i] % 6 == 3) { double c = 0; for (int k = 0; k < SPOTS; k++) c += tu_bytes(at[k], look, periods[i]); if (c < three) { three = c; s3 = periods[i]; } }       // 9, 15 and so on, for 3 or 5 channels
    if (s3 % 3 == 0) {
        double plain = 1e30, low = 1e30;
        Turn t = {3, 1, 0};
        for (int skip = 0; skip < 3; skip++) for (int swap = 0; swap < 2; swap++) {
            double c = 0;
            for (int k = 0; k < SPOTS; k++) { double is; tu_cost(in + (at[k] - in) / 3 * 3 + skip, look - 3, s3, 3, swap, &is); c += is; }
            if (!swap) plain = c < plain ? c : plain;
            else if (c < low) { low = c; t.skip = skip; }
        }
        if (low < plain * 0.985 && so_turned(in, n, 3, t.skip, 1)) { cost[found] = low; t.near = low >= plain * 0.95; out[found++] = t; least = low < least ? low : least; }
    }
    int kept = 0;
    for (int i = 0; i < found; i++) if (cost[i] < least * 1.4) out[kept++] = out[i];
    return kept;
}

static void tu_words(uint8_t *p, int64_t n, const Turn *t) {
    if (!t->swap) return;
    for (int64_t i = 0; i + t->w <= n; i += t->w) {
        const uint64_t v = tu_load(p + i, t->w, 1);       // (the low bytes of v come first)
        memcpy(p + i, &v, t->w);
    }
}
static void tu_take(const uint8_t *in, int64_t n, const Turn *t, uint8_t *out) {
    memcpy(out, in + t->skip, n - t->skip);
    memcpy(out + n - t->skip, in, t->skip);
    tu_words(out, n - t->skip, t);
}
static void tu_give(uint8_t *in, int64_t n, const Turn *t, uint8_t *out) {
    tu_words(in, n - t->skip, t);
    memcpy(out + t->skip, in, n - t->skip);
    memcpy(out, in + n - t->skip, t->skip);
}
