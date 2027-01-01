// One picture as the sensor of a camera saw it, in other data: photos before anything was made of them, and films that keep each frame in a file. Nothing comes twice in it, so frames.h doesn't see it.
//
// As in mosaic.h, each sample has one color, in cells of 2 x 2 with green at two places that touch at their corners. That is how it's told from all else: samples are like those two to the left and two rows above, two
// of the four places in a cell are alike, and neither the one to the left nor the one above is. Nobody else keeps data like that, sound of two channels included, which has no rows.
#pragma once
#include "mosaic.h"

enum { VP_FAR = 32768, VP_SPOTS = 512, VP_LONG = 64, VP_ROWS = 64 };       // the most samples from a row to the next one but one; places that are looked at, and samples of each; the fewest rows
static inline int64_t vp_differ(const uint8_t *p, int64_t d, int n) { int s = 0; for (int i = 0; i < n; i++) s += abs(p[i] - p[i - d]); return s; }
// The same for VP_LONG samples. (Left to itself, gcc takes 16 distances at once instead, which costs five times as much)
#if defined(__AVX512BW__)
static inline int64_t vp_long(const uint8_t *p, int64_t d) { return _mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_loadu_si512(p), _mm512_loadu_si512(p - d))); }
#elif defined(__AVX2__)
static inline int64_t vp_long(const uint8_t *p, int64_t d) {
    #define VP_HALF(i) _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(p + (i))), _mm256_loadu_si256((const __m256i *)(p - d + (i))))
    const __m256i s = _mm256_add_epi64(VP_HALF(0), VP_HALF(32)); const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)); return _mm_cvtsi128_si64(t) + _mm_extract_epi64(t, 1);
    #undef VP_HALF
}
#else
static inline int64_t vp_long(const uint8_t *p, int64_t d) { return vp_differ(p, d, VP_LONG); }
#endif
// Places with something to see that isn't noise, at least `far` samples into the data. Returns how many
static int vp_spots(const uint8_t *x, int64_t n, int far, const uint8_t **spot) {
    enum { TRIES = 8, NOISE = 40 };
    uint64_t at = 0; int c = 0;
    for (int k = 0; k < VP_SPOTS; k++) {
        const uint8_t *best = NULL; int64_t most = 0;
        for (int t = 0; t < TRIES; t++) {
            const uint8_t *const p = x + far + vp_any(&at, n - far - VP_LONG); int64_t least = INT64_MAX;
            for (int d = 1; d < 5; d++) { const int64_t s = vp_long(p, d); if (s < least) least = s; }
            if (least < NOISE * VP_LONG && least > most) most = least, best = p;
        }
        if (best) spot[c++] = best;
    }
    return c;
}
// How far away are samples more alike than a few samples nearer or farther? *dip: by how much. Some of the places tell where that may be, and all of them, which one it is. Four rows away they may stand out more than two
// rows away, but they are less alike there
static int vp_far(const uint8_t *const *spot, int spots, int far, double *dip) {
    enum { NEAR = 24, FEW = 12, MOST = 8, WIDE = 2 * NEAR + 9 };
    float *const sum = got(calloc((size_t)far + 1, sizeof *sum)); uint32_t *const s = got(malloc(((size_t)far + 1) * sizeof *s)); int at[MOST], many = 0, best = 0; double had[MOST], least = 0, most = 0, is[MOST], sums[MOST];
    for (int k = 0; k < FEW; k++) {
        const uint8_t *const p = spot[k * spots / FEW]; uint64_t all = 0;
        for (int L = 1; L <= far; L++) all += s[L] = (uint32_t)vp_long(p, L);
        const float unit = (float)far / (float)(all + 1); for (int L = 1; L <= far; L++) sum[L] += (float)s[L] * unit;       // each place counts the same, bright or dark
    }
    for (int L = 2 * VP_LONG; L + NEAR + 4 <= far; L += 2) {
        if (sum[L] > sum[L - 2] || sum[L] > sum[L + 2] || sum[L] > sum[L - 4] || sum[L] > sum[L + 4]) continue;
        double a = 0; for (int o = 2; o <= NEAR; o += 2) a += sum[L - o] + sum[L + o];
        const double d = 1 - sum[L] * NEAR / (a + 1e-9); if (d <= 0 || (many == MOST && d <= had[many - 1])) continue;
        int i = many < MOST ? many++ : many - 1; for (; i && had[i - 1] < d; i--) had[i] = had[i - 1], at[i] = at[i - 1];
        had[i] = d; at[i] = L;
    }
    free(sum); free(s);
    for (int c = 0; c < many; c++) {
        const int from = at[c] - NEAR - 4; double u[WIDE] = {0}; int i = NEAR + 4;
        for (int k = 0; k < spots; k++) { double all = 0, t[WIDE]; for (int o = 0; o < WIDE; o += 2) all += t[o] = (double)vp_long(spot[k], from + o); for (int o = 0; o < WIDE; o += 2) u[o] += t[o] / (all + 1); }
        for (int o = NEAR; o <= NEAR + 8; o += 2) if (u[o] < u[i]) i = o;
        double a = 0; for (int o = 2; o <= NEAR; o += 2) a += (i >= o ? u[i - o] : 0) + (i + o < WIDE ? u[i + o] : 0);
        int seen = 0; for (int o = 2; o <= NEAR; o += 2) seen += (i >= o) + (i + o < WIDE);
        at[c] = from + i; is[c] = 1 - u[i] * seen / (a + 1e-9); sums[c] = 0; for (int k = 0; k < spots; k++) sums[c] += (double)vp_long(spot[k], at[c]);
        if (is[c] > most) most = is[c];
    }
    *dip = 0;
    for (int c = 0; c < many; c++) if (is[c] >= most / 2 && is[c] > 0 && (!best || sums[c] < least)) best = at[c], least = sums[c], *dip = is[c];
    return best;
}
// How much do samples differ from those before them where rows of R samples begin, against everywhere else? If rows have another length, that place moves from row to row, and none stands out
static double vp_seam(const uint8_t *x, int64_t n, int R) {
    enum { ROWS = 256 };
    int64_t *const side = got(calloc((size_t)R + 1, sizeof *side)), all = 0, most = 0; const int64_t rows = n / R - 2; uint64_t at = 0;
    for (int k = 0; k < ROWS; k++) { const uint8_t *const p = x + (1 + vp_any(&at, rows)) * R; for (int i = 0; i <= R; i++) side[i] += abs(p[i] - p[i - 2]); }
    for (int i = 0; i < R; i++) { all += side[i]; if (side[i] + side[i + 1] > most) most = side[i] + side[i + 1]; }
    free(side);
    return (double)most * R / (double)(2 * all + 1);
}
// Samples aren't like those next to them, but like the ones after that. For nearly all data this is all that is looked at here
static int vp_likely(const uint8_t *x, int64_t n, int far, const uint8_t **spot, int64_t *near) {
    if (far < 8 * VP_LONG) return 0;
    const int spots = vp_spots(x, n, far, spot); near[1] = near[2] = 0;
    for (int k = 0; k < spots; k++) near[1] += vp_long(spot[k], 1), near[2] += vp_long(spot[k], 2);
    VF_SAY("   picture? %d spots of %lld, %.1f from the next, %.1f from the second\n", spots, (long long)n, (double)near[1] / spots / VP_LONG, (double)near[2] / spots / VP_LONG);
    return spots >= VP_SPOTS / 4 && near[2] * 5 < near[1] * 3 ? spots : 0;
}
// How many samples has a row of such a picture? 0 if it's none
static int vp_rows(const uint8_t *x, int64_t n) {
    const int far = n / 8 < VP_FAR ? (int)(n / 8) : VP_FAR; const uint8_t *spot[VP_SPOTS]; int64_t near[3] = {0}, e[4] = {0}; double dip;
    const int spots = vp_likely(x, n, far, spot, near); if (!spots) return 0;
    const int near_ = vp_far(spot, spots, far, &dip); int R = 0; if (!near_ || dip < 0.12) return 0;
    double seam = 0; for (int L = (near_ - 1) / 4 * 4; L <= near_ + 4; L += 4) { const double is = vp_seam(x, n, L / 2); if (is > seam) seam = is, R = L / 2; }       // slanted lines make samples a cell farther more alike
    const int L = 2 * R;
    for (int k = 0; k < spots; k++) {
        const uint8_t *const p = spot[k]; int64_t c[2] = {0};   // of one of both, every second sample is green
        for (int i = 0; i < VP_LONG; i++) c[i & 1] += abs(p[i] - p[i - R - 1]) + abs(p[i] - p[i - R + 1]);
        e[0] += vp_long(p, R); e[1] += vp_long(p, L); e[2] += c[0] < c[1] ? c[0] : c[1]; e[3] += c[0] < c[1] ? c[1] : c[0];
    }
    VF_SAY("   one picture in rows of %d? dip %.2f, seam %.2f; %.1f from the next sample, %.1f from the second; %.1f from the next row, %.1f from the second, %.1f and %.1f at the corners\n", R, dip, seam, (double)near[1] / spots / VP_LONG,
        (double)near[2] / spots / VP_LONG, (double)e[0] / spots / VP_LONG, (double)e[1] / spots / VP_LONG, (double)e[2] / spots / VP_LONG, (double)e[3] / spots / VP_LONG);
    return e[1] * 5 < e[0] * 3 && e[2] * 5 < e[0] * 3 && e[2] * 5 < e[3] * 4 ? R : 0;
}
// Which sample is the first one of it, and which the last? Up to there, those of the same color two rows apart are alike. at: about where. how: the usual difference
static int64_t vp_edge(const uint8_t *x, int L, int64_t lo, int64_t hi, double usual, int end) {
    const double most = (usual + fmin(85, 6 * usual + 12)) / 2; double sum = 0, best = 0; int64_t is = end ? lo : hi;
    if (end) for (int64_t i = lo; i < hi; i++) { sum += most - abs(x[i] - x[i - L]); if (sum >= best) best = sum, is = i + 1; }
    else for (int64_t i = hi - 1; i >= lo; i--) { sum += most - abs(x[i] - x[i + L]); if (sum >= best) best = sum, is = i; }
    return is;
}
static int vp_less(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
// Where it is: from which sample on, a multiple of `each`, and how many rows it has, an even number. greens: 0 if they're the first and the last one of a cell, else 1. Returns 0 if there are only few rows
static int vp_place(const uint8_t *x, int64_t n, int R, int each, int64_t *from, int *greens) {
    enum { SPOTS = 8, EACH = 16, ASIDE = 24 };
    const int L = 2 * R; const int64_t steps = n / L - 1; if (steps < VP_ROWS / 2) return 0;
    float *const e = got(malloc(3 * (size_t)steps * sizeof *e)), *const o = e + steps, *const s = o + steps;
    for (int64_t t = 0; t < steps; t++) {                    // how unlike are samples two rows apart, and those somewhat farther?
        int64_t is = 0, beside = 0; for (int j = 0; j < SPOTS; j++) { const uint8_t *const p = x + (t + 1) * L + (int64_t)(L - EACH) * j / (SPOTS - 1); is += vp_differ(p, L, EACH); beside += vp_differ(p, L - ASIDE, EACH); }
        e[t] = (float)is / (SPOTS * EACH); o[t] = (float)beside / (SPOTS * EACH);
    }
    memcpy(s, e, (size_t)steps * sizeof *s); qsort(s, (size_t)steps, sizeof *s, vp_less);
    const double most = fmin(60, 4 * s[steps / 2] + 8); int64_t a = 0, b = 0, start = 0, sum = 0, best = 0;
    for (int64_t t = 0; t < steps; t++) {                    // the stretch with the most rows that are like the next ones, less those that aren't, which count three times. In other data it makes no difference how far apart samples are
        sum += e[t] < most && (e[t] < 8 || e[t] < 0.95f * o[t]) ? 1 : -3; if (sum < 0) sum = 0, start = t + 1;
        if (sum > best) best = sum, a = start, b = t + 1;
    }
    if (b > a) memcpy(s, e + a, (size_t)(b - a) * sizeof *s), qsort(s, (size_t)(b - a), sizeof *s, vp_less);
    const double usual = b > a ? s[(b - a) / 2] : 0;
    free(e);
    if (b - a < VP_ROWS / 2) return 0;
    int64_t begin = vp_edge(x, L, a > 1 ? (a - 2) * L : 0, (a + 4) * L, usual, 0); const int64_t end = vp_edge(x, L, (b - 3) * L, (b + 3) * L < n ? (b + 3) * L : n, usual, 1);
    int64_t *const side = got(calloc((size_t)R + 2, sizeof *side)), g[2] = {0}; int c = 0; const int64_t rows = (end - begin) / R - 2; uint64_t at = 0;
    for (int k = 0; k < 512; k++) { const uint8_t *const p = x + begin + (2 + vp_any(&at, rows)) * R; for (int i = 0; i < R + 2 && p + i < x + n; i++) side[i] += abs(p[i] - p[i - 2]); }        // where rows begin, samples are unlike those before them
    for (int i = 0; i < R; i++) if (side[i] + side[i + 1] > side[c] + side[c + 1]) c = i;
    if ((side[c] + side[c + 1]) * (c < 8 || c > R - 8 ? 5 : 3) < 6 * (side[0] + side[1])) c = 0;
    free(side);
    if (c > R / 2 && begin >= R - c) c -= R;
    begin += c; begin = (begin + each / 2) / each * each;
    for (int k = 0; k < 1 << 14; k++) { const int64_t y = vp_any(&at, rows / 2) * 2, i = vp_any(&at, R / 2 - 1) * 2; const uint8_t *const p = x + begin + y * R + i; g[0] += abs(p[0] - p[R + 1]); g[1] += abs(p[1] - p[R]); }
    *greens = g[1] < g[0]; *from = begin;
    const int64_t H = (end - begin + EACH) / (2 * R) * 2;    // (the last samples may be missing in the copy, or be odd ones)
    VF_SAY("   rows %lld to %lld of %lld are alike, usually by %.1f; %d x %lld from %lld, %d samples from where that seemed to be; corners %.1f and %.1f\n", (long long)a, (long long)b, (long long)steps, usual, R, (long long)H, (long long)begin, c,
        (double)g[0] / (1 << 14), (double)g[1] / (1 << 14));
    return H < VP_ROWS || H > 1 << 16 ? 0 : (int)H;
}
// Each place of a cell is a plane of its own, the greens first. wide: bytes of a sample, or 1 if it has none of its own. at: the first byte
static void vp_lay(VFound *v, int R, int H, int wide, int bits, int greens, int64_t at) {
    static const int place[2][4] = {{0, 3, 1, 2}, {1, 2, 0, 3}};
    const int size[V_PLANES][2] = {{R / 2, H / 2}, {R / 2, H / 2}, {R / 2, H / 2}, {R / 2, H / 2}};
    *v = (VFound){.h = v_shape(4, bits, size), .l = {.wide = wide}, .bytes = (int64_t)R * H * wide, .frames = 1, .from = got(malloc(3 * sizeof *v->from)), .kind = "cells", .q = {R * wide, wide, 0, VF_ALONE}, .dx = 2 * wide};
    for (int k = 0; k < 4; k++) { const int c = place[greens][k]; v->l.at[k] = ((c & 1) + (int64_t)(c >> 1) * R) * wide; v->l.line[k] = 2 * (int64_t)R * wide; v->l.dx[k] = 2 * wide; }
    v->from[0] = at;
}
// In samples of a byte
static int vp_bytes(const uint8_t *in, int64_t n, VFound *v) {
    int64_t from; int greens; const int R = vp_rows(in, n); int H = R ? vp_place(in, n, R, 1, &from, &greens) : 0;
    if (H && from + (int64_t)R * H > n) H -= 2;
    if (H < VP_ROWS || from + (int64_t)R * H > n) return 0;
    vp_lay(v, R, H, 1, 8, greens, from);
    return 1;
}
// In others. x: the upper 8 bits of those of all runs. There, rows can be told. But words that don't keep to the form are missing in it, and shift what follows. So the place is looked for in a copy of all data, made as
// in the longest run
static int vp_words(const uint8_t *in, int64_t n, const VsForm *f, const VsRun *run, int64_t runs, const uint8_t *x, int64_t m, VFound *v) {
    enum { SOME = 1 << 16 };
    const int R = vp_rows(x, m), each = f->w.some ? f->w.some : 1; int64_t longest = 0, from = 0; int greens = 0; if (!R || R % each) return 0;
    for (int64_t i = 1; i < runs; i++) if (run[i].bytes > run[longest].bytes) longest = i;
    const int64_t first = run[longest].from % f->size, all = (n - first) / f->size; uint8_t *const y = got(malloc((size_t)(all * each) + 64));
#pragma omp parallel for num_threads(g_threads) schedule(static) if (n > 1 << 24)
    for (int64_t k = 0; k < all; k += SOME) vs_copy(in + first + k * f->size, (all - k < SOME ? all - k : SOME) * f->size, f, y + k * each);
    memset(y + all * each, 0, 64);
    int H = vp_place(y, all * each, R, each, &from, &greens); free(y);
    if (H && from + (int64_t)R * H > all * each) H -= 2;
    if (H < VP_ROWS || from + (int64_t)R * H > all * each) return 0;
    vp_lay(v, R, H, f->w.some ? 1 : 2, f->top < 14 ? f->top : 14, greens, first + from / each * f->size);
    if (f->w.some) v->l.wide = 2, v->bytes = (int64_t)R * H / each * f->size;
    v->l.w = f->w;
    return 1;
}
// May these frames be parts of one picture? Small ones, or some with one color at each place. The finder takes stripes of a photo for frames now and then
static int vp_doubtful(const VFound *v) { return v->bytes < 1 << 20 || v->h.planes == 1; }
