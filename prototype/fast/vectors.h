#pragma once
// Vectors of length 1. Which way a surface faces, or how a joint is turned, is written as three or four numbers whose squares add up to 1, so all but one
// of them give the last one, but for its sign and what was lost by rounding. No predictor that adds up what it knows can see that. A run of such vectors is
// found by the arithmetic alone, in floats at any place and any distance from each other. In place of the last number stands how many floats it is away from
// sqrt(1 - the others' squares), with its sign as the highest bit.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum { UV_RUNS = 1 << 14, UV_FAR = 256, UV_WINDOW = 16, UV_CHUNK = 4096 };      // UV_FAR: the largest distance from one vector to the next, in bytes
#ifndef UV_LEAST
#define UV_LEAST 12          // vectors in a run that aren't along an axis
#endif
#ifndef UV_NEAR
#define UV_NEAR 4e-6f        // how far from 1 the sum of the squares may be: numbers that were written with 6 decimals are that near
#endif
typedef struct { int64_t at, count; int step, k; } UvRun;                    // k numbers in a vector, 2 to 4

// The exact products of floats fit in a double, and sums and roots of doubles are rounded in one way only, so each processor finds the same.
static inline uint32_t uv_guess(const uint8_t *p, int k) {
    double s = 0;
    for (int j = 0; j < k - 1; j++) { float x; memcpy(&x, p + 4 * j, 4); s += (double)x * (double)x; }
    const float w = s < 1 ? (float)sqrt(1 - s) : 0;                            // 0 also if one of them isn't a number
    uint32_t v; memcpy(&v, &w, 4);
    return v;
}
static void uv_run(uint8_t *b, const UvRun *r, int back) {
    uint8_t *p = b + r->at;
    for (int64_t i = 0; i < r->count; i++, p += r->step) {
        const uint32_t w = uv_guess(p, r->k), low = 0x7fffffff;
        uint32_t v; memcpy(&v, p + 4 * (r->k - 1), 4);
        const uint32_t sign = v & ~low;
        if (back) { v &= low; v = ((v >> 1 ^ (0 - (v & 1))) + w) & low; }
        else { const uint32_t d = (v - w) & low; v = (d << 1 ^ (0 - (d >> 30))) & low; }     // a number of 31 bits with a sign of its own, folded
        v |= sign;
        memcpy(p + 4 * (r->k - 1), &v, 4);
    }
}
static int uv_sound(const UvRun *r, int64_t n) { return r->k >= 2 && r->k <= 4 && r->step >= 4 * r->k && r->step <= UV_FAR && r->count > 0 && r->count <= n / r->step + 1 && r->at >= 0 && r->at <= n - 4 * r->k - (r->count - 1) * r->step; }

// For each place in the data, whether 2, 3 or 4 floats from there on are of length 1 (bits 0, 1, 2) and none of them alone makes up all or nothing of it (bits 3, 4, 5).
typedef struct { uint8_t *f; int64_t m, n; } UvMarks;
static inline uint8_t *uv_at(const UvMarks *u, int64_t p) { return u->f + (p & 3) * u->m + (p >> 2); }
static int64_t uv_mark(const uint8_t *b, int64_t n, UvMarks *u) {
    float x[UV_CHUNK + 4];
    int64_t all = 0;
    for (int a = 0; a < 4; a++) for (int64_t j = 0, m = (n - a) / 4; j < m; j += UV_CHUNK) {
        const int now = m - j < UV_CHUNK ? (int)(m - j) : UV_CHUNK, more = m - j < UV_CHUNK + 3 ? (int)(m - j) : UV_CHUNK + 3;
        memcpy(x, b + a + 4 * j, 4 * (size_t)more);
        for (int i = more; i < now + 3; i++) x[i] = 2;                            // beyond the end
        uint8_t *const f = u->f + a * u->m + j;
        int hard = 0;
        for (int i = 0; i < now; i++) {
            const float p = fabsf(x[i]), q = fabsf(x[i + 1]), r = fabsf(x[i + 2]), s = fabsf(x[i + 3]);
            const float s2 = p * p + q * q, s3 = s2 + r * r, s4 = s3 + s * s, few = 1e-3f, most = 0.9999f;
            const int two = fabsf(s2 - 1) < UV_NEAR, three = fabsf(s3 - 1) < UV_NEAR, four = fabsf(s4 - 1) < UV_NEAR;
            const int in2 = (p < most) & (q < most), in3 = in2 & (r < most), in4 = in3 & (s < most);
            const int is = two | three << 1 | four << 2 | (two & in2 & (q > few)) << 3 | (three & in3 & (r > few)) << 4 | (four & in4 & (s > few)) << 5;
            f[i] = (uint8_t)is;
            hard += is > 7;
        }
        all += hard;
    }
    return all;
}
// The run that a vector at p is in, or a count of 0.
static UvRun uv_follow(const UvMarks *u, int64_t p, int k, int64_t *hard) {
    UvRun r = {p, 0, 0, k};
    const int64_t last = u->n - 4 * k;
    const int is = 1 << (k - 2), good = 8 << (k - 2);
    for (int step = 4 * k; step <= UV_FAR && !r.step; step += 2) {
        int miss = 0, seen = 0;
        for (int j = 0; j < UV_WINDOW && miss <= UV_WINDOW / 8; j++) {
            const int64_t at = p + (int64_t)step * j;
            const int f = at <= last ? *uv_at(u, at) : 0;
            miss += !(f & is); seen += !!(f & good);
        }
        if (miss <= UV_WINDOW / 8 && seen >= UV_WINDOW / 4) r.step = step;
    }
    if (!r.step) return r;
    int64_t from = p, to = p;
    *hard = 0;
    for (int way = 0; way < 2; way++) {                                           // on, until a quarter of the last ones are none, and back
        uint32_t past = 0;
        for (int64_t at = p; at >= 0 && at <= last; at += way ? -r.step : r.step) {
            const int f = *uv_at(u, at);
            past = (past << 1 | !(f & is)) & ((1u << UV_WINDOW) - 1);
            if (__builtin_popcount(past) > UV_WINDOW / 4) break;
            if (f & is) { if (way) from = at; else to = at; }
            if (at != p || !way) *hard += !!(f & good);
        }
    }
    r.at = from; r.count = (to - from) / r.step + 1;
    return r;
}
static int uv_order(const void *a, const void *b) { const int64_t x = ((const UvRun *)a)->at, y = ((const UvRun *)b)->at; return (x > y) - (x < y); }
static int uv_find(const uint8_t *b, int64_t n, UvRun *runs) {                // UV_RUNS of them at the most
    if (n < 256) return 0;
    UvMarks u = {NULL, n / 4 + 16, n};
    u.f = got(calloc(4, (size_t)u.m));
    int count = 0;
    int64_t tries = uv_mark(b, n, &u) < UV_LEAST ? 0 : 4096 + n / 256;             // most of them are found at once, and chance finds are few
    for (int a = 0; a < 4 && tries > 0; a++) for (int64_t j = 0; j < u.m && tries > 0; j++) {
        uint64_t eight;
        if (!(j & 7) && j + 8 <= u.m && (memcpy(&eight, u.f + a * u.m + j, 8), !(eight & 0x3838383838383838ull))) { j += 7; continue; }
        const int f = u.f[a * u.m + j];
        if (f < 8) continue;
        UvRun best = {0};
        int64_t most = UV_LEAST - 1, hard;
        for (int k = 2; k <= 4; k++) if (f >> (k + 1) & 1) {
            const UvRun r = uv_follow(&u, 4 * j + a, k, &hard);
            if (r.step && hard > most) most = hard, best = r;
        }
        tries--;
        if (!best.count || count == UV_RUNS) continue;
        runs[count++] = best;
        for (int64_t i = 0, p = best.at; i < best.count; i++, p += best.step) for (int64_t q = p < 15 ? 0 : p - 15; q < p + 4 * best.k; q++) *uv_at(&u, q) = 0;
    }
    free(u.f);
    qsort(runs, (size_t)count, sizeof *runs, uv_order);
    return count;
}
