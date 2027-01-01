// Frames of video within other data, found by what the samples are like, and not by any header.
//
// 1. How long a row is: how far back the bytes are most alike, over 32 bytes.
// 2. Planes. Where colors have half as many samples across, their rows are half as long. So half a row back is as good a neighbor as a whole one there, and a bad one in the first plane.
//    That tells rows of the one from rows of the others, whatever moves, and how many rows each has.
// 3. Where exactly a frame begins: three edges have to fit. Rows begin where a sample is unlike the one before it; the first row is unlike what is above it, and the second isn't; and the
//    row after the last is unlike that. Each frame is looked for on its own, so anything may lie between them, as long as it is shorter than a frame.
#pragma once
#include "vid.h"
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef __AVX512BW__                                       // bytes of a vector. gcc takes comparisons of longer ones apart, number by number
#define VF_BYTES 64
#else
#define VF_BYTES 32
#endif

typedef struct { int R, wide, tall, whole; } VfHalf;        // the sizes of a frame with rows of R bytes: H rows in the first plane, and two planes with rows of half the length. Or, if whole is set, nothing but rows of R bytes: `whole` thirds of H more
typedef struct { VShape h; VLayout l; int64_t bytes; int frames, pad, sure, odd; int64_t *from; const char *kind; VfHalf q; int dx, mosaic; struct VMade *made; } VFound;  // q, dx: how it was found. made: what its colors were made from, if that is known (video.h). mosaic: as in mosaic.h. bytes: of a frame. pad: that no plane has, at the end of each row. sure: only video is like this. odd: are there few samples with more bits than others? from: where each begins, and room for the end
#ifndef VF_SAY
#define VF_SAY(...) ((void)0)
#endif
#ifndef VF_SMALL_WHOLE
#define VF_SMALL_WHOLE (1 << 20)                          // it takes some milliseconds to see that rows of one length aren't those of frames, which small data isn't worth
#endif
enum { VF_FAR = 20480, VF_SMALLEST = 1 << 17 };

// How much there is to see in n bytes: how much they differ from those 1, 2, 3 or 4 before, whichever is least, so that one color is nothing
static inline int vf_busy(const uint8_t *p, int n) {
    int least = INT32_MAX;
    for (int o = 1; o < 5; o++) { int s = 0; for (int i = 0; i < n; i++) { const int e = abs(p[i] - p[i - o]); s += e < 24 ? e : 24; } if (s < least) least = s; }
    return least;
}
// The distances of 32 bytes or more at which bytes are most alike, best first. tries: how many places each spot is chosen from, by how much there is to see
static int vf_rows(const uint8_t *in, int64_t n, int far, int spots, int tries, int *lag, float *had, int most) {
    float *const sum = got(calloc((size_t)far + 2, sizeof *sum)); uint16_t *const acc = got(malloc(((size_t)far + 2) * sizeof *acc));
    uint64_t at = 0;
    for (int k = 0; k < spots; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *p = in + far + (int64_t)((unsigned __int128)at * (uint64_t)(n - far - 16) >> 64);
        for (int t = 1, busy = -1; t < tries; t++) {
            if (busy < 0) busy = vf_busy(p, 8);
            at += 0x9E3779B97F4A7C15u;
            const uint8_t *const o = in + far + (int64_t)((unsigned __int128)at * (uint64_t)(n - far - 16) >> 64); const int b = vf_busy(o, 8);
            if (b > busy) busy = b, p = o;
        }
        const uint8_t *const q = p - far;
        #define VF_OFF(j) abs(q[i + (j)] - p[j])
        for (int i = 0; i < far; i++) acc[i] = (uint16_t)(VF_OFF(0) + VF_OFF(1) + VF_OFF(2) + VF_OFF(3) + VF_OFF(4) + VF_OFF(5) + VF_OFF(6) + VF_OFF(7));
        #undef VF_OFF
        uint32_t all = 0;                                    // 20480 times 2040 at most
        for (int i = 0; i < far; i++) all += acc[i];
        const float unit = (float)far / (float)(all + far);         // each spot counts the same, bright or dark
        for (int i = 0; i < far; i++) sum[i] += (float)acc[i] * unit;
    }
    int found = 0;
    for (int L = 33; L < far; L++) {
        const float s = sum[far - L] / (float)spots;
        if (sum[far - L] >= sum[far - L + 1] || sum[far - L] > sum[far - L - 1] || (found == most && s >= had[found - 1])) continue;
        int k = found < most ? found++ : found - 1;
        for (; k && had[k - 1] > s; k--) { had[k] = had[k - 1]; lag[k] = lag[k - 1]; }
        had[k] = s; lag[k] = L;
    }
    free(sum); free(acc);
    return found;
}


typedef uint16_t VfTwo __attribute__((aligned(1), may_alias));       // a sample of two bytes, wherever it lies
typedef struct { const uint8_t *in; int64_t n; int R, wide, dx, sh; } VfData;   // R: bytes to a row. wide: bytes to a sample, and dx to the next one of its kind. sh: bits that a sample of two has over 8

// Is a number of two bytes a pair of samples? Dark colors with a fourth byte that never changes look like samples of 14 bits, since every other byte is small. But where the upper byte of a number changes by 1, the lower one
// changes by much, as from 255 to 0: of 28 films with such numbers, at most 4% of these changes were smaller than 5. Of two samples in one place, both change by about as much
// (Two numbers of different planes may well be 256 apart, as dark gray and colors that aren't there. So only those are compared that are as far apart as is most alike)
typedef struct { int64_t many[4], near[4], far[4]; } VfPaired;       // by how many of these numbers lie between two that are compared
static inline void vf_paired(VfPaired *c, const uint8_t *p, int m, int hi) {         // m numbers from p on, the upper byte of each at `hi`. If they begin one byte off, the lower byte is on its other side
    for (int s = 0; s < 4; s++) for (int i = 1; i + s + 2 < m; i++) {
        const uint8_t *const a = p + 2 * i + hi, *const b = a + 2 * (s + 1); const int by = abs(a[0] - b[0]), one = by == 1 && a[0] != a[hi ? -1 : 1];
        c->far[s] += by; c->many[s] += one; c->near[s] += one && abs(a[-1] - b[-1]) < 5 && abs(a[1] - b[1]) < 5;
    }
}
static int vf_are_pairs(const VfPaired *c) {
    int s = 0; for (int k = 1; k < 4; k++) if (c->far[k] < c->far[s]) s = k;
    const int is = c->many[s] >= 256 && 2 * c->near[s] > c->many[s]; if (is) VF_SAY("   pairs of bytes\n");
    return is;
}
// Do samples take two bytes, the low one first, of which the high one is always small? Then how many bits have they, else 0. (Where a picture is dark, both are, which tells nothing.)
static int vf_wide(const uint8_t *in, int64_t n) {
    int told = 0, no = 0, most = 0, least = 255, top_ = 0; uint64_t at = 0; VfPaired pairs = {{0}};
    for (int k = 0; k < 64; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (int64_t)((unsigned __int128)at * (uint64_t)(n - 512) >> 64);
        uint16_t w[256], t0 = 0, t1 = 0, m0 = 0, m1 = 0, l0 = 255, l1 = 255; memcpy(w, p, 512);
        for (int i = 0; i < 256; i++) { const uint16_t a = w[i] & 255, b = w[i] >> 8; t0 = a > t0 ? a : t0; t1 = b > t1 ? b : t1; l0 = a < l0 ? a : l0; l1 = b < l1 ? b : l1; m0 += a > 63; m1 += b > 63; }
        const int top[2] = {t0, t1}, low[2] = {l0, l1}, many[2] = {m0, m1}, hi = top[1] < top[0];
        if (top[hi] <= 63 && many[!hi] > 64) { told++; vf_paired(&pairs, p, 256, hi); if (top[hi] > most) most = top[hi]; if (low[!hi] < least) least = low[!hi]; if (top[!hi] > top_) top_ = top[!hi]; }
        else if (top[hi] > 63 && ++no >= 24) return 0;
    }
    return (told >= 40 || (told >= 12 && !no)) && top_ - least >= 32 && !vf_are_pairs(&pairs) ? 8 + ilog2u((uint32_t)most) : 0;       // (low bytes that never change aren't any)
}
static inline int vf_more_even(const uint8_t *p) { int16_t more = 0; const VfTwo *const w = (const VfTwo *)p; for (int k = 0; k < 32; k++) more = (int16_t)(more + (w[k] & 255) - (w[k] >> 8)); return more; }      // by how much the 32 bytes at p, p + 2, .. are more than the 32 beside them
static int vf_parity(const VfData *d, int64_t at, int m) {        // where samples begin there: at even places or at odd ones
    if (d->wide == 1) return 0;
    const int64_t end = at + m < d->n ? at + m : d->n; int64_t i = at > 0 ? at : 0; const int odd = (int)(i & 1); int top[2] = {0, 0};      // a first frame may lack its beginning
    for (; i + 64 <= end; i += 64) {
        top[odd] += vf_more_even(d->in + i);
    }
    for (; i < end; i++) top[i & 1] += d->in[i];
    return top[0] < top[1];
}
static inline int vf_odd(const VfData *d, int64_t p) {      // how many bytes after p the next sample begins, by 64 of them
    if (d->wide == 1) return 0;
    if (p < 0 || p + 64 > d->n) return vf_parity(d, p, 64) ^ (int)(p & 1);
    return vf_more_even(d->in + p) < 0 || (p & 1 && !vf_more_even(d->in + p));
}
// The same for all samples of a frame. Some places are of one value, as where a row begins in a black bar, and don't tell it
static int vf_odd_in(const VfData *d, int64_t from, int64_t bytes) {
    if (d->wide == 1) return 0;
    int more = 0; for (int k = 0; k < 64; k++) { const int64_t p = from + (bytes / 64 * k & ~(int64_t)1); if (p >= 0 && p + 64 <= d->n) more += vf_more_even(d->in + p); }
    return more < 0;
}
static inline int vf_dif(const VfData *d, int64_t i, int64_t j) {
    if (d->wide == 1) return abs(d->in[i] - d->in[j]);
    const int v = abs((d->in[i] | d->in[i + 1] << 8) - (d->in[j] | d->in[j + 1] << 8)) >> d->sh; return v < 255 ? v : 255;
}
// About 64 log2(1 + v): what a difference costs, for v up to 255
static inline int vf_cost(int v) { return 32 * (v < 2 ? v : 2) + 16 * (v < 8 ? v : 8) + 4 * (v < 32 ? v : 32) + (v < 128 ? v : 128); }
#define VC_1(v) 32 * ((v) < 2 ? (v) : 2) + 16 * ((v) < 8 ? (v) : 8) + 4 * ((v) < 32 ? (v) : 32) + ((v) < 128 ? (v) : 128)
#define VC_4(v) VC_1(v), VC_1((v) + 1), VC_1((v) + 2), VC_1((v) + 3)
#define VC_16(v) VC_4(v), VC_4((v) + 4), VC_4((v) + 8), VC_4((v) + 12)
#define VC_64(v) VC_16(v), VC_16((v) + 16), VC_16((v) + 32), VC_16((v) + 48)
static const uint16_t VF_COST[256] = {VC_64(0), VC_64(64), VC_64(128), VC_64(192)};       // the same, looked up
// The same for many samples, and those before them, added to what is there
static void vf_costs(const VfTwo *x, const VfTwo *y, int n, int sh, uint16_t *restrict to) {
    for (int c = 0; c < n; c++) {
        const uint16_t w = (uint16_t)((x[c] > y[c] ? x[c] - y[c] : y[c] - x[c]) >> sh);
        const uint16_t a = w < 2 ? w : 2, b = w < 8 ? w : 8, d = w < 32 ? w : 32, e = w < 128 ? w : 128;
        to[c] = (uint16_t)(to[c] + 32 * a + 16 * b + 4 * d + e);
    }
}
// The sum of vf_cost() over the differences of n samples
static inline int vf_piece(const VfData *d, const uint8_t *restrict a, const uint8_t *restrict b, int n) {
    int s = 0;
    if (d->wide == 1) for (int i = 0; i < n; i++) s += vf_cost(abs(a[i] - b[i]));
    else { const VfTwo *const x = (const VfTwo *)a, *const y = (const VfTwo *)b; for (int i = 0; i < n; i++) { const int v = abs(x[i] - y[i]) >> d->sh; s += vf_cost(v < 255 ? v : 255); } }
    return s;
}
// The same if o samples in turn belong to one point: a color changes by as much as the one before it does. One of them has none before it, and that tells such samples from those of a plane,
// where all change by about as much as the one before
// (always 64 at once, of which the first n count, so that a compiler makes few vectors of it)
#define VF_3 65535, 0, 0, 65535, 0, 0
#define VF_4 65535, 0, 0, 0
#define VF_8 65535, 65535, 65535, 65535, 65535, 65535, 65535, 65535
#define VF_16 VF_4, VF_4, VF_4, VF_4
#define VF_2 0, 65535, 0, 65535, 0, 65535, 0, 65535
static const uint16_t VF_TURN[2][72] = {{VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3, VF_3}, {VF_16, VF_16, VF_16, VF_16, VF_4, VF_4}}, VF_FIRST[128] = {VF_8, VF_8, VF_8, VF_8, VF_8, VF_8, VF_8, VF_8}, VF_ODD[64] = {VF_2, VF_2, VF_2, VF_2, VF_2, VF_2, VF_2, VF_2};      // every third one, every fourth; the first 64
// 64 samples from a on, as numbers of 16 bits. Of the end of the data, n are there at least
static inline void vf_load(const VfData *d, const uint8_t *a, int n, uint16_t *restrict x) {
    uint8_t c[128]; const int W = d->wide;
    if (a + 64 * W > d->in + d->n) { memset(c, 0, sizeof c); memcpy(c, a, (size_t)(n * W)); a = c; }
    if (W == 1) for (int i = 0; i < 64; i++) x[i] = a[i]; else memcpy(x, a, 128);
}
static inline void vf_less(const VfData *d, const uint8_t *a, const uint8_t *b, int n, int16_t *restrict e) {       // a - b, of which the first n count
    uint16_t x[64], y[64]; const int sh = d->sh; vf_load(d, a, n, x); vf_load(d, b, n, y);
    if (d->wide == 1) for (int i = 0; i < 64; i++) e[i] = (int16_t)(x[i] - y[i]);
    else for (int i = 0; i < 64; i++) { const int z = (x[i] - y[i]) >> sh; e[i] = (int16_t)(z < -9999 ? -9999 : z > 9999 ? 9999 : z); }
}
static inline void vf_costs_of(const int16_t *restrict e, uint16_t *restrict to) {        // as vf_cost()
    for (int i = 0; i < 64; i++) { const int16_t y = (int16_t)(e[i] < 0 ? -e[i] : e[i]), w = y < 255 ? y : 255, p = w < 2 ? w : 2, q = w < 8 ? w : 8, r = w < 32 ? w : 32, t = w < 128 ? w : 128; to[i] = (uint16_t)(32 * p + 16 * q + 4 * r + t); }
}
static inline int vf_sum(const uint16_t *restrict v, const uint16_t *restrict is, const uint16_t *restrict too) { uint16_t s = 0; for (int i = 0; i < 64; i++) s = (uint16_t)(s + (v[i] & is[i] & too[i])); return s; }       // (32 of 448 each at most)
static inline void vf_take(const VfData *d, const uint8_t *a, const uint8_t *b, int n, uint16_t *restrict to) {      // what the difference of each costs, 0 after n of them
    uint16_t x[64], y[64]; const int sh = d->sh; const uint16_t *restrict first = VF_FIRST + 64 - n; vf_load(d, a, n, x); vf_load(d, b, n, y);
    for (int i = 0; i < 64; i++) { const uint16_t w = (uint16_t)((x[i] > y[i] ? x[i] - y[i] : y[i] - x[i]) >> sh), p = w < 2 ? w : 2, q = w < 8 ? w : 8, r = w < 32 ? w : 32, t = w < 128 ? w : 128; to[i] = (uint16_t)(32 * p + 16 * q + 4 * r + t) & first[i]; }
}
static int vf_colors(const VfData *d, const uint8_t *a, const uint8_t *b, int o, int n) {        // o: 3 or 4; n: 64 at most
    int16_t e[65], z[64]; uint16_t u[64], v[64]; int own[4], with[4], s = 0, most = 0, more = INT32_MAX; const int W = d->wide; const uint16_t *const first = VF_FIRST + 64 - n;
    vf_less(d, a, b, n, e + 1); e[0] = (int16_t)(W == 1 ? a[-1] - b[-1] : ((a[-2] | a[-1] << 8) - (b[-2] | b[-1] << 8)) >> d->sh);
    for (int i = 0; i < 64; i++) z[i] = (int16_t)(e[i + 1] - e[i]);
    vf_costs_of(e + 1, u); vf_costs_of(z, v);
    for (int c = 0; c < o; c++) { const uint16_t *const is = VF_TURN[o - 3] + o - c; own[c] = vf_sum(u, is, first); with[c] = vf_sum(v, is, first); }
    for (int c = 0; c < o; c++) if (with[c] > most) most = with[c];
    for (int c = 0; c < o; c++) { const int less = own[c] < with[c] || 2 * with[c] > most ? own[c] : with[c]; s += less; if (own[c] - less < more) more = own[c] - less; }
    return s + more;
}
// Where rows begin, around `at`: for each of the R places, how unlike the sample before it is, over some rows
static void vf_seam(const VfData *d, int64_t at, int rows, int step, int32_t *e) {
    uint16_t x[VF_FAR + 16], sum[2][VF_FAR + 16]; int seen[2] = {0, 0};
    const int R = d->R, W = d->wide, by = d->dx / W;
    memset(e, 0, (size_t)R * sizeof *e);
    for (int j = 0; j < rows; j++) {
        const int64_t p = at + (int64_t)j * step * R;
        if (p >= 8 && p + R + 1 < d->n) {
            const int odd = vf_odd(d, p), n = W == 1 ? R : (R - odd + 1) / 2;
            const uint8_t *restrict q = d->in + p + odd - d->dx; const VfTwo *const y = W == 1 ? x : (const VfTwo *)q;
            if (W == 1) for (int c = 0; c < n + by; c++) x[c] = q[c];
            if (!seen[odd]) { memset(sum[odd], 0, (size_t)n * 2); seen[odd] = 1; }
            vf_costs(y + by, y, n, d->sh, sum[odd]);
        }
        if (j % 128 == 127 || j + 1 == rows) for (int odd = 0; odd < 2; odd++) if (seen[odd]) { const uint16_t *restrict s = sum[odd]; for (int c = odd, i = 0; c < R; c += W, i++) e[c] += s[i]; seen[odd] = 0; }
    }
}
// How long a row is exactly, near R: there, rows begin at the same place again and again. *clear: by how much it is better than the other lengths, 0 if it is not
static int vf_exact(const VfData *d, int R, int64_t at, int rows, double *clear) {
    int best = R; double had = 0, is = 0, next = 0;          // `is`: how good the best is, without what it gets for being likely; `next`: how good the best of the others is
    int32_t *const e = got(malloc((size_t)(R + 16) * sizeof *e));
    const int four = d->dx == 4 * d->wide ? d->dx : d->wide;       // rows of four samples in turn have whole ones
    for (int r = R - 6 * d->wide; r <= R + 6 * d->wide; r += d->wide) {
        VfData x = *d; x.R = r;
        if (r < 32 || r % four || at + (int64_t)rows * r >= d->n) continue;
        vf_seam(&x, at, rows, 1, e);
        int64_t all = 0; int top = 0;
        for (int c = 0; c < r; c++) { all += e[c]; if (e[c] > top) top = e[c]; }
        const double u = (double)top * r / (double)(all + r), g = u * (r == R ? 1.1 : 1) * (r % 16 == 0 ? 1.05 : 1);
        if (g > had) { had = g; best = r; if (is > next) next = is; is = u; }
        else if (u > next) next = u;
    }
    if (clear) *clear = is > next && next > 0 ? log2(is / next) : 0;
    free(e);
    return best;
}
// The same from as many places as it takes until one length is clearly better. A single one may lie in a black bar, or in something that moves aside, and says that rows are some samples longer than they are.
// In colors, that is some pixels. How unlike two samples are doesn't depend on the length, so it's found once for each place
static int vf_exactly(const VfData *d, int R) {
    enum { ROWS = 48, REACH = 6, ALL = 4 * REACH + 1, PLACES = 8 }; static const uint8_t where[PLACES] = {8, 4, 12, 2, 6, 10, 14, 1};       // in 16ths
    const int W = d->wide, four = d->dx == 4 * W ? d->dx : W, far = REACH * d->dx + 16, by = d->dx / W, room = (ROWS * (R + far)) / W; int r[ALL], ways = 0; double sum[ALL];
    for (int i = -REACH; i <= REACH; i++) for (int k = 0; k < 2; k++) {           // by samples, and by pixels as far as those don't reach
        const int l = R + i * (k ? d->dx : W); if (l < 32 || l % four || (k && abs(l - R) <= REACH * W)) continue;
        sum[ways] = (l == R ? 0.14 : 0) + (l % 16 == 0 ? 0.07 : 0); r[ways++] = l;
    }
    uint16_t *const cost = got(malloc((size_t)room * 2)), *const e = got(malloc((size_t)(R + far) * 2)), *const x = W == 1 ? got(malloc((size_t)(room + by) * 2)) : NULL;
    int best = 0; for (int i = 1; i < ways; i++) if (r[i] == R) best = i;
    for (int k = 0; k < PLACES; k++) {
        const int64_t at = d->n / 16 * where[k]; if (at < d->dx || at + (int64_t)ROWS * (R + far) + W >= d->n) continue;
        const uint8_t *const q = d->in + at + vf_odd_in(d, at, (int64_t)ROWS * R) - d->dx; const VfTwo *const y = W == 1 ? x : (const VfTwo *)q;
        if (W == 1) for (int i = 0; i < room + by; i++) x[i] = q[i];
        memset(cost, 0, (size_t)room * 2); vf_costs(y + by, y, room, d->sh, cost);
        for (int i = 0; i < ways; i++) {
            const int L = r[i] / W; memcpy(e, cost, (size_t)L * 2);
            for (int j = 1; j < ROWS; j++) { const uint16_t *restrict c = cost + j * L; uint16_t *restrict o = e; for (int z = 0; z < L; z++) o[z] = (uint16_t)(o[z] + c[z]); }
            uint32_t all = 0; uint16_t top = 0; for (int z = 0; z < L; z++) all += e[z]; for (int z = 0; z < L; z++) top = e[z] > top ? e[z] : top;
            sum[i] += log2(1 + (double)top * r[i] / ((double)all + r[i]));
        }
        best = 0; for (int i = 1; i < ways; i++) if (sum[i] > sum[best]) best = i;
        double next = -1e9; for (int i = 0; i < ways; i++) if (i != best && sum[i] > next) next = sum[i];
        if (sum[best] > next + 0.5) break;
    }
    free(cost); free(e); free(x); if (r[best] != R) VF_SAY("\n   rows of %d, not %d", r[best], R);
    return r[best];
}

// For each of w places from `at` on: how much less like the row above the samples behind it are than those before it
static void vf_change(const VfData *d, int64_t at, int64_t w, float *u) {
    const int R = d->R, W = d->wide, m = R < 512 ? R : 512;
    int32_t *const s = got(malloc((size_t)(w + 2 * m + 1) * sizeof *s));
    const int64_t from = at - m; const int odd = vf_parity(d, from > 0 ? from : 0, 4096);
    const int64_t all = w + 2 * m, a = from < R ? R - from : 0, b = d->n - (W - 1) - from < all ? d->n - (W - 1) - from : all;       // from a to b there is something above
    s[0] = 0;
    for (int64_t i = 0; i < all; i++) if (i < a || i >= b) s[i + 1] = VF_COST[48]; else if (i == a) i = b - 1;
    if (W == 1) { const uint8_t *const in = d->in; for (int64_t i = a; i < b; i++) s[i + 1] = vf_cost(abs(in[from + i] - in[from + i - R])); }
    else for (int64_t i = a; i < b; i++) s[i + 1] = ((from + i) & 1) == odd ? VF_COST[vf_dif(d, from + i, from + i - R)] : 0;
    for (int64_t i = 0; i < all; i++) s[i + 1] += s[i];
    for (int64_t i = 0; i < w; i++) u[i] = (float)((s[i + 2 * m] - s[i + m]) - (s[i + m] - s[i])) * (float)W;
    free(s);
}

enum { VF_ALONE = 1, VF_PAIRS, VF_THREE };                   // no more; half as many of both colors in turn, or if `tall` as many; twice as many
static inline int vf_more(VfHalf q, int H) { return q.whole == VF_ALONE ? 0 : q.whole == VF_PAIRS ? q.tall ? H : (H + 1) / 2 : 2 * H; }
static inline int vf_pairs(VfHalf q) { return (q.R / q.wide + 1) / 2 * 2 * q.wide; }       // a row of both colors in turn: one sample longer than R if the width is odd
static inline int64_t vf_half_size(VfHalf q, int H) { if (q.whole) return (int64_t)q.R * H + (int64_t)(q.whole == VF_PAIRS ? vf_pairs(q) : q.R) * vf_more(q, H); return (int64_t)q.R * H + 2 * (int64_t)((q.R / q.wide + 1) / 2 * q.wide) * (q.tall ? H : (H + 1) / 2); }

enum { VF_REACH = 4, VF_SAMPLE = 12, VF_AWAY = 8, VF_LINE = 40000, VF_GAP = 64, VF_BEYOND = 32, VF_STEPS = 32 };          // rows to each side; frames that are looked at closely; distances from frame to frame; places that are tried where the walk ends; steps after which it is seen that there are no frames
typedef struct { int64_t lo; int hmax, odd; float *top, *end, *side; } VfLook;   // about one frame, if its first plane ends at lo or later: the end of the plane, the first row, where rows begin; odd: if samples of two bytes begin at odd places after lo
static inline double vf_at(const VfData *d, const VfLook *l, int64_t i, int H) { return l->end[i] + l->top[i + (int64_t)(l->hmax - H) * d->R] + l->side[i % d->R]; }
// How well rows begin at each column, from how unlike the sample before it each one is, over some rows (vf_seam()). Without a scale: the differences count that often
static void vf_sides(const VfData *d, const int32_t *e, int rows, float scale, float *side) {
    const int R = d->R, dx = d->dx, W = d->wide; float *const f = got(malloc((size_t)R * sizeof *f));
    for (int c = 0; c < R; c++) {                        // all bytes of a pixel are unlike those of the one before it
        int32_t s = 0; if (dx == W) s = e[c]; else for (int i = 0; i < dx; i += W) s += e[c + i < R ? c + i : c + i - R];
        f[c] = (float)s;
    }
    // A line down the picture, a window's edge say, may be much sharper than where rows begin, but only there the first row and the last one do so too: so it can't count for more than those
    for (int c = 0; c < R; c++) { const int a = c >= dx ? c - dx : c - dx + R, b = c + dx < R ? c + dx : c + dx - R; const float g = (f[c] - 0.5f * (f[a] + f[b])) * scale * (float)W / (float)dx; side[c] = g < VF_LINE ? g : VF_LINE; }
    // Where the picture has black bars at its sides, rows begin somewhere in them, and not where they end. So all of a flat band is nearly as good as its edges, and the first and the last row tell
    const float flat = (float)rows * 4 * (float)dx / (float)W;
    for (int o = 0; o < dx; o += W) for (int c = o; c < R; c += dx) {
        if (f[c] > flat || f[c >= dx ? c - dx : c - dx + R] <= flat) continue;            // a band begins with the sample before this one
        int n = 1; while (n * dx < R / 2 && f[(c + n * dx) % R] <= flat) n++;
        if (n * dx >= R / 2) continue;
        const int first = c >= dx ? c - dx : c - dx + R, after = (c + n * dx) % R; const float top = 0.98f * (side[first] > side[after] ? side[first] : side[after]);
        for (int k = 0; k < n; k++) { const int at = (c + k * dx) % R; if (side[at] < top) side[at] = top; }
        if (side[first] < top) side[first] = top;
        if (side[after] < top) side[after] = top;
    }
    free(f);
}
static VfLook vf_look(const VfData *d, int64_t end, int hmin, int hmax) {        // end: about where the first plane ends
    const int R = d->R; const int64_t w = 2 * VF_REACH * (int64_t)R + 1, high = w + (int64_t)(hmax - hmin) * R;
    VfLook l = {.lo = end - VF_REACH * (int64_t)R, .hmax = hmax, .odd = vf_parity(d, end - (int64_t)(hmin / 2) * R, 4096) ^ (int)((end - VF_REACH * (int64_t)R) & 1), .end = got(malloc((size_t)w * sizeof(float))), .top = got(malloc((size_t)high * sizeof(float))), .side = got(malloc((size_t)R * sizeof(float)))};
    int32_t *const e = got(malloc((size_t)R * sizeof *e));
    vf_change(d, l.lo, w, l.end);
    vf_change(d, l.lo - (int64_t)(hmax - 1) * R, high, l.top);
    for (int64_t i = 0; i < high; i++) l.top[i] = -l.top[i];
    const int most = hmin > 24 ? hmin - 2 * VF_REACH : 16, rows = most < 800 ? most : (most + 1) / 2;       // of a large frame, every other row
    vf_seam(d, l.lo - (int64_t)most * R, rows, most / rows, e);
    vf_sides(d, e, rows, (float)(most / rows), l.side);
    free(e);
    return l;
}
static void vf_unlook(VfLook *l) { free(l->top); free(l->end); free(l->side); }
static int64_t vf_best(const VfData *d, const VfLook *l, int H, double *good) {  // where the plane ends if it fits best, less lo
    int64_t is = -1; double top = -1e9; const int64_t up = (int64_t)(l->hmax - H) * d->R, first = (int64_t)H * d->R - l->lo;
    for (int64_t i = first > 0 ? first : 0, c = i % d->R; i <= 2 * VF_REACH * (int64_t)d->R; i++) { const double g = l->end[i] + l->top[i + up] + l->side[c]; if (g > top && (d->wide == 1 || (i & 1) == l->odd)) top = g, is = i; if (++c == d->R) c = 0; }
    *good = top;
    return is;
}
static double vf_side_at(const VfData *d, int64_t x, int R, int rows) {      // do rows begin there?
    const int W = d->dx, step = rows < 800 ? 1 : 2; int64_t s = 0;
    for (int j = 0; j < rows; j += step) {
        const int64_t p = x + (int64_t)j * R;
        if (p + 3 * W < d->n && p >= 2 * W) for (int64_t i = p; i < p + W; i += d->wide) s += 2 * VF_COST[vf_dif(d, i, i - W)] - VF_COST[vf_dif(d, i - W, i - 2 * W)] - VF_COST[vf_dif(d, i + W, i)];
    }
    return 0.5 * step * (double)s * d->wide / W;
}
static double vf_side(const VfData *d, int64_t x, int R, int rows) {         // the same; if it is within a black bar, as vf_sides() says
    enum { SOME = 32 };
    const int W = d->dx; const double is = vf_side_at(d, x, R, rows); int left = R / W / 4, right = left;
    for (int k = 0; k < SOME && left; k++) {             // how far to each side samples are the same as here, in all rows
        const int64_t p = x + (int64_t)k * rows / SOME * R; int l = 0, r = 1;
        if (p - (int64_t)left * W < 0 || p + (int64_t)(right + 1) * W > d->n) return is;
        while (l < left && !vf_dif(d, p, p - (int64_t)(l + 1) * W)) l++;
        while (r < right && !vf_dif(d, p, p + (int64_t)r * W)) r++;
        left = l; right = r;
    }
    if (!left || left + right >= R / W / 2) return is;
    const double a = 0.98 * vf_side_at(d, x - (int64_t)left * W, R, rows), b = 0.98 * vf_side_at(d, x + (int64_t)right * W, R, rows), top = a > b ? a : b;
    return is > top ? is : top;
}
static double vf_check(const VfData *d, VfHalf q, int64_t x, int H) {        // how well a frame fits at x
    float a, b;
    if (x < 0) return -1e9;
    vf_change(d, x + d->R, 1, &a); vf_change(d, x + (int64_t)H * d->R, 1, &b);
    const double first = -a + b + vf_side(d, x + 2 * (int64_t)d->R, d->R, H - 4);
    if (q.whole) {
        const int more = vf_more(q, H); VfData o = *d;
        const int Rc = q.whole == VF_PAIRS ? vf_pairs(q) : d->R;
        if (q.whole == VF_PAIRS) o.dx = 2 * d->wide;
        return first + (more > 8 ? vf_side(&o, x + (int64_t)H * d->R + 2 * (int64_t)Rc, Rc, more - 4) : 0);
    }
    const int Cw = (d->R / d->wide + 1) / 2 * d->wide, Ch = q.tall ? H : (H + 1) / 2;
    return first + vf_side(d, x + (int64_t)H * d->R + 2 * Cw, Cw, 2 * Ch - 4);
}

// How foreign the first and the last samples of a frame of S bytes at x are, compared with those of the row below and of the row above. One sample off, there is one from what lies between frames
static int vf_foreign(const VfData *d, VfHalf q, int64_t x, int64_t S) {
    enum { SOME = 64 };
    const int W = d->wide, last = q.whole ? q.whole == VF_PAIRS ? vf_pairs(q) : d->R : (d->R / W + 1) / 2 * W, n = SOME * W < last / 2 ? SOME * W : last / 2; const int64_t e = x + S - W; int s = 0;
    for (int o = 0; o < n; o += W) s += vf_cost(vf_dif(d, x + o, x + o + d->R)) + vf_cost(vf_dif(d, e - o, e - o - last));
    return s;
}
// How much the samples of a row differ from those `back` bytes before them, on average: in values of 8 bits
static double vf_differs(const VfData *d, int64_t p, int back) {
    const int R = d->R, W = d->wide, step = W * (R / W / 512 | 1); int64_t s = 0; int c = 0;
    if (p < R || p + R > d->n) return 0;
    for (int i = vf_odd(d, p); i + W <= R; i += step, c++) s += vf_dif(d, p + i, p + i - back);
    return c ? (double)s / c : 0;
}
// How many rows at the ends of a frame are sound: those are wildly unlike each other. ends[0]: at its beginning, ends[1]: at its end. A single row must be as wild from sample to sample, since
// the first or last row of a picture may be unlike the others
static void vf_ends(const VfData *d, int64_t x, int64_t size, int H, int *ends) {
    const int R = d->R; double usual = 0;
    for (int j = 1; j <= 16; j++) usual += vf_differs(d, x + (int64_t)j * H / 17 * R, R) / 16;
    const double wild = 3 * usual > 48 ? 3 * usual : 48;
    for (ends[0] = 0; ends[0] < H / 4 && vf_differs(d, x + (int64_t)(ends[0] + 1) * R, R) > wild; ) ends[0]++;
    for (ends[1] = 0; ends[1] < H / 4 && vf_differs(d, x + size - (int64_t)(ends[1] + 1) * R, R) > wild; ) ends[1]++;
    if (ends[0] == H / 4 || ends[1] == H / 4 || (ends[0] + ends[1] == 1 && vf_differs(d, ends[0] ? x : x + size - R, d->dx) < 24)) ends[0] = ends[1] = 0;
}

// What is where in a frame of a kind, with rows of R bytes and H of them in the first plane
enum { VK_420, VK_422, VK_444, VK_GRAY, VK_NV12, VK_BGR, VK_BGRA, VK_UYVY, VK_YUYV, VK_KINDS, VK_NV16 = VK_KINDS };       // (the last is seen when the others are ruled out)
static VfHalf vf_shape(int kind, int R, int wide) { return (VfHalf){R, wide, kind == VK_422 || kind == VK_NV16, kind < VK_444 ? 0 : kind == VK_444 ? VF_THREE : kind == VK_NV12 || kind == VK_NV16 ? VF_PAIRS : VF_ALONE}; }
static int vf_step(int kind) { return kind == VK_BGR ? 3 : kind >= VK_BGRA && kind < VK_KINDS ? 4 : 1; }          // samples from one to the next of its kind
static const char *const vf_names[VK_KINDS + 1] = {"420", "422", "444", "gray", "nv12", "bgr", "bgra", "uyvy", "yuyv", "nv16"};
static void vf_lay(VFound *v, int kind, int R, int wide, int H, int bits) {
    const VfHalf q = vf_shape(kind, R, wide); const int dx = vf_step(kind) * wide, W = R / dx, Cw = (R / wide + 1) / 2; const int64_t all = (int64_t)R * H;
    int planes = kind == VK_GRAY ? 1 : kind == VK_BGRA ? 4 : 3, size[V_PLANES][2] = {{W, H}, {W, H}, {W, H}, {W, H}};
    v->q = q; v->dx = dx; v->kind = vf_names[kind]; v->pad = kind >= VK_BGR && kind < VK_KINDS ? R % dx : 0; v->sure = kind <= VK_422; v->bytes = vf_half_size(q, H);
    v->l = (VLayout){.line = {R, R, R, R}, .dx = {dx, dx, dx, dx}, .wide = wide};
    if (kind <= VK_422) {
        for (int k = 1; k < 3; k++) size[k][0] = Cw, size[k][1] = q.tall ? H : (H + 1) / 2, v->l.line[k] = Cw * wide, v->l.at[k] = all + (int64_t)(k - 1) * Cw * wide * size[k][1];
    } else if (kind == VK_444) v->l.at[1] = all, v->l.at[2] = 2 * all;
    else if (kind == VK_NV12 || kind == VK_NV16) { for (int k = 1; k < 3; k++) size[k][0] = Cw, size[k][1] = vf_more(q, H), v->l.at[k] = all + (k - 1) * wide, v->l.dx[k] = 2 * wide, v->l.line[k] = vf_pairs(q); }
    else if (kind == VK_BGR || kind == VK_BGRA) v->l.at[0] = wide, v->l.at[2] = 2 * wide, v->l.at[3] = kind == VK_BGRA ? 3 * wide : 0;
    else if (kind >= VK_UYVY) { const int y1 = kind == VK_UYVY; v->l.at[0] = y1 * wide; v->l.at[1] = !y1 * wide; v->l.at[2] = (!y1 + 2) * wide; v->l.dx[0] = 2 * wide; size[0][0] = R / wide / 2; size[1][0] = size[2][0] = R / wide / 4; }
    v->h = v_shape(planes, bits ? bits : 8, size);
}
static int vf_even(const VFound *v) {                        // is there always the same between frames, and not much?
    const int64_t gap = v->from[1] - v->from[0] - v->bytes;
    for (int i = 1; i + 1 < v->frames; i++) if (v->from[i + 1] - v->from[i] - v->bytes != gap) return 0;
    return gap <= VF_GAP;
}
#include "settle.h"
#include "second.h"
// Frames from about where they are to exactly where. near[] are m places where the first plane may end, give or take some rows; it has between hmin and hmax rows. Returns the frames, and H
static int vf_place(const VfData *d, VfHalf q, int hmin, int hmax, int *rows, const int64_t *near, int m, int64_t **out) {
    const int R = d->R; const int64_t far = 2 * VF_REACH * (int64_t)R;
    int pick[VF_SAMPLE], k = 0;
    for (int i = 0; i < VF_SAMPLE && i < m; i++) {       // neighbors, for how far they are apart: from even ones to odd ones and the other way round, since something may lie after every second one
        const int at_ = (int)((int64_t)(i / 2 * 2) * (m - 2) / (VF_SAMPLE - 2)); pick[k++] = m <= VF_SAMPLE ? i : at_ + (i & 1) + ((at_ ^ i / 2) & 1 && at_ + 2 < m && i / 2 * 2 < VF_SAMPLE - 2);
    }
    VfLook look[VF_SAMPLE]; int64_t end[VF_SAMPLE], at[VF_SAMPLE], away[VF_AWAY]; double usual[VF_SAMPLE]; int many[VF_AWAY], kinds, H, trimmed = 0;
    for (int i = 0; i < k; i++) end[i] = near[pick[i]];
again:
    for (int i = 0; i < k; i++) look[i] = vf_look(d, end[i], hmin, hmax);
    kinds = 0;
    // frames don't overlap. If the first rows of two in a row are as far apart as a frame of some height is long, and a few bytes for a mark, that's the height
    if (q.whole && !trimmed) {
        int64_t top[VF_SAMPLE], gap[VF_SAMPLE]; int gaps = 0;
        for (int i = 0; i < k; i++) {
            const int64_t high = 2 * VF_REACH * (int64_t)R + 1 + (int64_t)(hmax - hmin) * R; float had = -1e30f;
            top[i] = -1;
            for (int64_t j = 0, c = 0; j < high; j++) { const float g = look[i].top[j] + look[i].side[c]; if (g > had && look[i].lo - (int64_t)hmax * R + j >= 0) had = g, top[i] = look[i].lo - (int64_t)hmax * R + j; if (++c == R) c = 0; }
        }
        for (int i = 0; i + 1 < k; i++) if (pick[i + 1] == pick[i] + 1 && top[i] >= 0) gap[gaps++] = top[i + 1] - top[i];
        int64_t least = 0; int many = 0;
        for (int i = 0; i < gaps; i++) { int c = 0; for (int j = 0; j < gaps; j++) c += gap[j] == gap[i]; if (c > many || (c == many && gap[i] < least)) many = c, least = gap[i]; }
        for (int i = 0; i < gaps; i++) { int c = 0; for (int j = 0; j < gaps; j++) c += gap[j] == gap[i]; if (c > 1 && gap[i] < least) least = gap[i]; }
        VF_SAY(" %d of %d are %lld apart", many, gaps, (long long)least);
        if (many > 1 || gaps == 1) for (int h = hmax; h >= hmin; h--) { const int64_t left = least - vf_half_size(q, h); if (left < -(R < 512 ? R / 32 : 16) * d->dx) hmax = h > hmin ? h - 1 : h; else { if (left < 64) hmin = hmax = h; break; } }      // (each may be some samples off)
    }
    // how many rows: where all edges fit best
    H = hmin; double had = -1e30;
    for (int h = hmin; h <= hmax; h++) { double sum = 0, g; for (int i = 0; i < k; i++) if (vf_best(d, &look[i], h, &g) >= 0) sum += g; if (sum > had) had = sum, H = h; if (q.whole) VF_SAY(" [%d: %.0f]", h, sum / k); }
    for (int i = 0; i < k; i++) at[i] = vf_best(d, &look[i], H, &usual[i]);
    if (q.whole) for (int i = 0; i < k; i++) if (at[i] >= 0) VF_SAY("\n     near %lld: ends at %lld with %.0f = end %.0f top %.0f side %.0f", (long long)near[pick[i]], (long long)(look[i].lo + at[i]), usual[i], look[i].end[at[i]], look[i].top[at[i] + (int64_t)(look[i].hmax - H) * R], look[i].side[at[i] % R]);
    // frames that are equally far apart tell together how far that is, and where they begin. On its own, one may fit better some samples away
    int joint = 0;
    if (k > 2) {
        const int64_t S = vf_half_size(q, H); int64_t e[VF_SAMPLE], nth[VF_SAMPLE], apart = 0, begin = 0; double alone = 0, top = 0; int c = 0;
        for (int i = 0; i < k; i++) if (at[i] >= 0) e[c++] = look[i].lo + at[i], alone += usual[i];
        for (int a = 0; a < VF_GAP + k && c > 2; a++) {
            const int64_t D = a < VF_GAP ? S + a : a - VF_GAP + 1 < c ? e[a - VF_GAP + 1] - e[a - VF_GAP] : 0;
            if (D < S || D > 2 * S) continue;
            int near_ = 0;
            for (int i = 0; i < c; i++) { nth[i] = (e[i] - e[0] + D / 2) / D; if (llabs(e[i] - e[0] - nth[i] * D) < R / 2) near_++; }
            if (near_ * 4 < c * 3) continue;
            for (int i = 0; i < c; i++) for (int t = -8; t <= 8; t++) {
                const int64_t o = e[i] - nth[i] * D + t * d->wide; double sum = 0;
                for (int j = 0; j < k; j++) {
                    if (at[j] < 0) continue;
                    const int64_t z = o + (look[j].lo + at[j] - e[0] + D / 2) / D * D - look[j].lo;
                    if (z >= 0 && z <= far && z + look[j].lo >= (int64_t)H * R && (d->wide == 1 || (z & 1) == look[j].odd)) { const double g = vf_at(d, &look[j], z, H); sum += g > 0 ? g : 0; }
                }
                if (sum > top) top = sum, apart = D, begin = o;
            }
        }
        if (apart && top > 0.8 * alone) {
            VF_SAY("\n     together: %lld apart, %.2f of what each has alone", (long long)apart, top / alone);
            for (int j = 0; j < k; j++) {
                if (at[j] < 0) continue;
                const int64_t z = begin + (look[j].lo + at[j] - e[0] + apart / 2) / apart * apart - look[j].lo;
                at[j] = z >= 0 && z <= far && z + look[j].lo >= (int64_t)H * R ? z : -1;
            }
            joint = 1;
        }
    }
    // all of them may be some samples off in the same way: what fits best in sum
    if (!joint) {
        double top = -1e30; int is = 0;
        for (int s = -(R & ~1); s <= R; s += d->wide) { double sum = 0; for (int i = 0; i < k; i++) if (at[i] >= 0 && at[i] + s >= 0 && at[i] + s <= far) { const double g = vf_at(d, &look[i], at[i] + s, H); sum += g > 0 ? g : 0; } if (sum > top) top = sum, is = s; }
        for (int i = 0; i < k; i++) at[i] += at[i] >= 0 ? is : 0;
    }
    #define VF_AWAY_ADD(x) do { int j_ = 0; while (j_ < kinds && away[j_] != (x)) j_++; \
        if (j_ == kinds) { if (kinds == VF_AWAY) { j_--; many[j_] = 0; } else { kinds++; many[j_] = 0; } away[j_] = (x); } many[j_]++; \
        for (; j_ && many[j_] >= many[j_ - 1]; j_--) { const int64_t t_ = away[j_]; away[j_] = away[j_ - 1]; away[j_ - 1] = t_; const int c_ = many[j_]; many[j_] = many[j_ - 1]; many[j_ - 1] = c_; } } while (0)
    for (int i = 0; i + 1 < k; i++) {
        if (pick[i + 1] != pick[i] + 1 || at[i] < 0 || at[i + 1] < 0) continue;
        const int64_t x = look[i + 1].lo + at[i + 1] - look[i].lo - at[i];
        if (x >= vf_half_size(q, H) - 4 * (int64_t)R) VF_AWAY_ADD(x);
    }
    // rows at the edge that are unlike the others belong to the frame all the same, if they fill what is left between frames
    int64_t least = INT64_MAX;
    for (int j = 0; j < kinds; j++) if (away[j] < least && (many[j] > 1 || kinds == 1)) least = away[j];
    if (!trimmed && least < INT64_MAX && least - vf_half_size(q, H) >= R) for (int more = 1; H + more <= hmax; more++) {
        const int64_t left = least - vf_half_size(q, H + more), by = (int64_t)more * R;
        if (left < 0) break;
        if (left >= 64) continue;
        double a = 0, b = 0;                                 // above or below?
        for (int i = 0; i < k; i++) {
            const int64_t e = look[i].lo + at[i]; float u;
            if (at[i] < 0 || e < (H + more) * (int64_t)R || e + by + R > d->n) continue;
            vf_change(d, e - (int64_t)(H + more - 1) * R, 1, &u); a -= u; vf_change(d, e, 1, &u); a += u;
            vf_change(d, e - (int64_t)(H - 1) * R, 1, &u); b -= u; vf_change(d, e + by, 1, &u); b += u;
        }
        VF_SAY("\n     %d more rows fill it: %.0f if above, %.0f if below", more, a / k, b / k);
        if (b > a) for (int i = 0; i < k; i++) at[i] += at[i] >= 0 ? by : 0;
        H += more;
        break;
    }
    // sound between frames that is as long as some rows was taken for those. In a quarter of the frames or more it isn't silent
    if (!trimmed) {
        const int64_t size = vf_half_size(q, H); int ends[VF_SAMPLE][2], some = 0, sound = 0, had_ = 0, first = 0;
        for (int i = 0; i < k; i++) { ends[i][0] = ends[i][1] = 0; if (at[i] >= 0) some++, vf_ends(d, look[i].lo + at[i] - (int64_t)H * R, size, H, ends[i]); }
        for (int i = 0; i < k; i++) {
            const int all = ends[i][0] + ends[i][1]; int c = 0;
            for (int j = 0; j < k; j++) c += ends[j][0] + ends[j][1] == all;
            if (all && c * 4 >= some && c > had_) had_ = c, sound = all, first = ends[i][0];
        }
        if (sound) {
            int h = H; while (h > 16 && vf_half_size(q, h) > size - (int64_t)sound * R) h--;
            VF_SAY("\n     %d rows, but %d (%d of them before it) are not like a picture: %d", H, sound, first, h);
            for (int i = 0; i < k; i++) {                    // some may have been found with it before them, and others with it behind them
                if (at[i] >= 0) end[i] = look[i].lo + at[i] + (int64_t)((ends[i][0] + ends[i][1] == sound ? ends[i][0] : first) + h - H) * R;
                vf_unlook(&look[i]);
            }
            hmin = hmax = h; trimmed = 1;
            goto again;
        }
    }
    for (int i = 0; i < k; i++) { at[i] = at[i] < 0 ? -1 : look[i].lo + at[i] - (int64_t)H * R; vf_unlook(&look[i]); }
    const int64_t S = vf_half_size(q, H);
    double fit = 0; int c = 0, first = -1;
    for (int i = 0; i < k; i++) { if (at[i] < 0 || at[i] + S > d->n) continue; const double g = vf_check(d, q, at[i], H); usual[i] = g; fit += g; c++; }
    if (!c) return 0;
    fit /= c;
    for (int i = 0; i < k; i++) if (at[i] >= 0 && at[i] + S <= d->n && (first < 0 || fabs(usual[i] - fit) < fabs(usual[first] - fit))) first = i;
    // from there on to both ends, from frame to frame. If that doesn't get far, one of them wasn't one, and it is tried from others
    const int64_t most = d->n / S + 2;
    int64_t *const to = got(malloc((size_t)(2 * most + 2) * sizeof *to)), lo = most, hi = most; int tries = 0;
walk:
    lo = hi = most; tries++;
    to[hi++] = at[first];
    int steps = 0, odd_steps = 0, steady = 0;              // all of them, those at distances that weren't seen before, and those where the edges fit about as well as in the last one
    for (int way = 1; way >= 0; way--) {
        double had_ = usual[first];                          // how well the last one fitted
        for (int j = pick[first]; ;) {
            const int64_t x = way ? to[hi - 1] : to[lo];
            int64_t y = -1; double g = -1e9;
            for (int far_ = 0; far_ < 2 && (!far_ || g < 0.25 * fit); far_++) for (int z = 0; z < kinds; z++) {        // those that skip a frame only if no other fits
                const int64_t t = way ? x + away[z] : x - away[z];
                if (t < 0 || t + S > d->n || (way ? t < x + S : t + S > x) || (away[z] >= S + S / 2) != far_) continue;
                const double h = vf_check(d, q, t, H);
                if (h > g) g = h, y = t;
            }
            const int odd = y < 0 || g < 0.9 * had_;
            if (g < 0.9 * had_) {                            // does one fit better near the next place that looks like one?
                while (j >= 0 && j < m && (way ? near[j] - (int64_t)H * R < x + S - VF_REACH * (int64_t)R : near[j] - (int64_t)H * R + S - VF_REACH * (int64_t)R > x)) j += way ? 1 : -1;
                if (j >= 0 && j < m && (y < 0 || g < 0.25 * fit || (y - (near[j] - (int64_t)H * R) < far && near[j] - (int64_t)H * R - y < far))) {
                    VfLook l = vf_look(d, near[j], H, H); double h;
                    int64_t t = vf_best(d, &l, H, &h);
                    t = t < 0 ? -1 : l.lo + t - (int64_t)H * R;
                    vf_unlook(&l);
                    VF_SAY("\n   from %lld, %.0f at the usual distances; near %lld: %lld with %.0f, fits %.0f", (long long)x, g, (long long)(near[j] - (int64_t)H * R), (long long)t, h, t >= 0 && t + S <= d->n ? vf_check(d, q, t, H) : -1e9);
                    if (t >= 0 && t + S <= d->n && (way ? t >= x + S : t + S <= x) && (h = vf_check(d, q, t, H)) > 0.25 * fit && h > 1.02 * g) g = h, y = t;
                }
            }
            if (y < 0 || g < 0.25 * fit) {
                VF_SAY("\n   stops %s %lld: best %lld with %.0f, usual %.0f, last %.0f; next near %lld", way ? "after" : "before", (long long)x, (long long)y, g, fit, had_, j >= 0 && j < m ? (long long)(near[j] - (int64_t)H * R) : -1ll);
                // a black frame has no edges, but there may be others beyond it
                y = -1;
                for (int k_ = 0; k_ < VF_BEYOND && j >= 0 && j < m && y < 0; k_++, j += way ? 1 : -1) {
                    VfLook l = vf_look(d, near[j], H, H); double h; int64_t t = vf_best(d, &l, H, &h);
                    t = t < 0 ? -1 : l.lo + t - (int64_t)H * R; vf_unlook(&l);
                    if (t >= 0 && t + S <= d->n && (way ? t >= x + S : t + S <= x) && (h = vf_check(d, q, t, H)) > 0.5 * fit) g = h, y = t;
                }
                if (y < 0) break;
                VF_SAY("\n   goes on at %lld, with %.0f", (long long)y, g);
                // those between them, if frames are equally far apart
                const int64_t D = kinds ? away[0] : 0, a = way ? y - x : x - y;
                if (D >= S && a % D == 0 && a / D <= most) for (int64_t i = 1; i < a / D; i++) { if (way) { if (hi > 2 * most) break; to[hi++] = x + i * D; } else { if (!lo) break; to[--lo] = x - i * D; } }
            }
            const int64_t a = way ? y - x : x - y;
            if (a < 2 * S) VF_AWAY_ADD(a);
            steps++; odd_steps += odd; steady += g > 0.8 * had_ && g < 1.25 * had_;
            if (steps >= VF_STEPS && odd_steps * 2 > steps && steady * 5 < steps * 2) { VF_SAY("\n   %d steps, %d of them odd, only %d steady: no frames", steps, odd_steps, steady); free(to); return 0; }      // the pictures of a video are alike
            had_ = g;
            if (way) { if (hi > 2 * most) break; to[hi++] = y; } else { if (!lo) break; to[--lo] = y; }
        }
    }
    if (tries < 3 && k > 2 && (hi - lo) * 2 < m) {
        const double g = fabs(usual[first] - fit); int next = -1;
        for (int i = 0; i < k; i++) { const double h = fabs(usual[i] - fit); if (at[i] >= 0 && at[i] + S <= d->n && (h > g || (h == g && i > first)) && (next < 0 || h < fabs(usual[next] - fit))) next = i; }
        if (next >= 0) { VF_SAY("\n   (%d of %d frames, so again from %lld)", (int)(hi - lo), m, (long long)at[next]); first = next; goto walk; }
    }
    // a frame at either end that is a few bytes too long: then all are off by that much
    if (kinds) {
        const int64_t end = to[hi - 1] + S, start = to[lo];
        int64_t s = 0;
        for (int z = 0; z < kinds && !s; z++) {
            if (away[z] < S) continue;                       // (seen before the number of rows was certain)
            const int64_t over = end + away[z] - d->n, under = away[z] - start;
            if (over > 0 && over <= R && over <= start) s = -over; else if (under > 0 && under <= R && end + under <= d->n) s = under;
            if (d->wide == 2 && s & 1) s = s < 0 ? s - 1 >= -start ? s - 1 : 0 : end + s + 1 <= d->n ? s + 1 : 0;       // samples begin where they did
        }
        if (s) {
            double g = 0; int z = 0;
            for (int64_t i = lo; i < hi && z < VF_SAMPLE; i++, z++) { double b = -1e9; for (int o = -4; o <= 4; o++) { const double h = vf_check(d, q, to[i] + s + o * d->wide, H); if (h > b) b = h; } g += b; }
            if (z && g / z > 0.6 * fit) {
                for (int64_t i = lo; i < hi; i++) to[i] += s;
                for (int y = 0; y < kinds; y++) if (away[y] >= S && (s < 0 ? to[hi - 1] + away[y] + S <= d->n : to[lo] - away[y] >= 0)) { if (s < 0) to[hi] = to[hi - 1] + away[y], hi++; else to[lo - 1] = to[lo] - away[y], lo--; break; }
            }
        }
    }
    #undef VF_AWAY_ADD
    memmove(to, to + lo, (size_t)(hi - lo) * sizeof *to);
    hi -= lo; lo = 0;
    for (int64_t i = 0; i < hi; i++) if (to[i] >= (lo ? to[lo - 1] + S : 0) && to[i] + S <= d->n) to[lo++] = to[i];      // whatever happens above, frames lie within the data and don't overlap
    hi = lo; lo = 0;
    // what lies between frames may never change, and the samples around it do: that tells where they begin to the byte
    if (hi > 2) {
        int64_t gap = 0; int alike = 0;
        for (int64_t i = 0; i + 1 < hi && i < 9; i++) { const int64_t g = to[i + 1] - to[i] - S; int c_ = 0; for (int64_t j = 0; j + 1 < hi && j < 9; j++) c_ += to[j + 1] - to[j] - S == g; if (c_ > alike) alike = c_, gap = g; }
        if (gap > 0 && gap <= VF_GAP) {
            // where the edges of the picture never change either, the first and the last sample still have to be like those below and above
            const int by = d->wide, last = q.whole ? q.whole == VF_PAIRS ? vf_pairs(q) : R : (R / by + 1) / 2 * by; int same = 0, is = 0, reach = 8 * d->dx; int64_t least_ = INT64_MAX;
            for (int z = 0; z <= 2 * reach / by; z++) {      // 0, 1, -1, 2, ...
                const int s = (z & 1 ? 1 : -1) * ((z + 1) / 2) * by; int c_ = 0; int64_t u = 0;
                if (to[0] + s < 0 || to[hi - 1] + S + s > d->n) continue;
                for (int64_t j = 0; j < gap; j++) {
                    int64_t had = -1; int ok = 1;
                    for (int64_t i = 0; i + 1 < hi && i < 32; i++) if (to[i + 1] - to[i] - S == gap) { const int b = d->in[to[i] + S + s + j]; if (had >= 0 && b != had) ok = 0; had = b; }
                    c_ += ok;
                }
                for (int64_t i = 0; i < hi && i < 32; i++) { const int64_t a = to[i] + s, b = a + S - by; u += vf_dif(d, a, a + R) + vf_dif(d, b, b - last); }
                if (c_ > same || (c_ == same && u < least_)) same = c_, least_ = u, is = s;
                if (!z && same == gap) reach = d->dx == by ? by : 0, least_ = u / 4;        // nothing says that they are wrong, but one sample of the edge may be a byte that never changes
            }
            if (same == gap && is) { VF_SAY("\n     the %lld bytes between frames never change if they begin %+d later", (long long)gap, is); for (int64_t i = 0; i < hi; i++) to[i] += is; }
        }
    }
    *out = to; *rows = H;
    return (int)(hi - lo);
}

// Are rows of R bytes really some rows of r bytes? Then each of those begins as clearly as the others do, and samples are as much like those r bytes before them as like those R before
static int vf_nearer(const VfData *d, int r) {
    enum { ROWS = 48, PLACES = 8 }; const int R = d->R; int32_t *const e = got(malloc((size_t)R * sizeof *e)); double one = 0, all = 0;
    for (int k = 0; k < PLACES; k++) {
        const int64_t p = d->n / PLACES * k + d->n / PLACES / 2; if (p + (int64_t)ROWS * R >= d->n) continue;
        vf_seam(d, p, ROWS, 1, e);
        int64_t usual = 0; int top = 0; for (int c = 0; c < R; c++) { usual += e[c]; if (e[c] > e[top]) top = c; }
        int least = e[top]; for (int c = top + r; c < top + R; c += r) { int most = 0; for (int o = -d->dx; o <= d->dx; o += d->wide) { const int x = e[(c + o + R) % R]; if (x > most) most = x; } if (most < least) least = most; }
        const double u = (double)usual / R; if (e[top] > 1.5 * u + ROWS) one += e[top] - u, all += least - u;
    }
    free(e); if (all < 0.5 * one) return 0;
    int64_t a = 0, b = 0; uint64_t at = 0;
    for (int k = 0; k < 256; k++) {
        at += 0x9E3779B97F4A7C15u;
        int64_t p = d->R + (int64_t)((unsigned __int128)at * (uint64_t)(d->n - d->R - 128) >> 64); p += vf_parity(d, p, 64) ^ (int)(p & 1 & (d->wide - 1));
        const uint8_t *const x = d->in + p; a += vf_piece(d, x, x - d->R, 64 / d->wide); b += vf_piece(d, x, x - r, 64 / d->wide);
    }
    return b <= a + a / 16;
}
static int vf_halves_are(const VfData d, VfHalf q, int H, int m, int64_t *at, int bits, int64_t least, VFound *v) {      // least: how much of the data these frames have to be
    vf_lay(v, q.whole ? q.tall ? VK_NV16 : VK_NV12 : q.tall ? VK_422 : VK_420, d.R, d.wide, H, bits); v->from = at; v->frames = m;
    VF_SAY(" -> %d rows, %d frames", H, m);
    if (q.whole) v->sure = m > 2 && v->bytes * m >= d.n - d.n / 8;
    if (m >= 2 && v->bytes * m >= least) return 1;
    free(at); v->from = NULL;
    return 0;
}
// How unlike the row above it (a) and what is half a row before it (h) row j is, over four pieces of `part` bytes
static inline void vf_half_row(const VfData *d, int64_t j, int part, int half, uint32_t *above, uint32_t *halfway) {
    const int R = d->R; const int64_t p = j * R; uint32_t a = 0, h = 0;
    if (d->wide == 1) for (int k = 0; k < 4; k++) { const uint8_t *restrict q = d->in + p + (int64_t)k * R / 4; for (int i = 0; i < part; i++) { a += (uint32_t)abs(q[i] - q[i - R]); h += (uint32_t)abs(q[i] - q[i - half]); } }
    else {
        const int64_t p0 = p + vf_odd(d, p); const int sh = d->sh;
        for (int k = 0; k < 4; k++) {
            const int64_t q = p0 + (int64_t)k * R / 4 / 2 * 2; uint16_t x[32], y[32], z[32]; uint32_t u = 0, w = 0;
            if (q + part >= d->n) continue;
            memcpy(x, d->in + q, (size_t)part); memcpy(y, d->in + q - R, (size_t)part); memcpy(z, d->in + q - half, (size_t)part);
            for (int i = 0; i < part / 2; i++) { u += (uint32_t)(abs(x[i] - y[i]) >> sh); w += (uint32_t)(abs(x[i] - z[i]) >> sh); }
            a += 2 * u; h += 2 * w;
        }
    }
    *above = a; *halfway = h;
}
typedef struct { int64_t at; int before, after; } VfRun;      // rows of the second kind begin at `at`, after `before` rows of the first kind, and there are `after` of them
static float vf_unlike(const VfData *d, int64_t p);
// Rows of one value, as in black bars, may be of either kind, so the borders lie anywhere among them. But where one plane ends and another begins, rows are unlike those above, in all frames at the same place.
// less[j]: how much less row j costs as one of the first kind
static void vf_borders(const VfData *d, VfRun *run, int64_t runs, const float *less, int64_t N) {
    int64_t before = INT64_MAX, after = INT64_MAX; const int64_t some = runs < 64 ? runs : 64;
    for (int64_t i = 1; i < runs; i++) { if (run[i].before < before) before = run[i].before; if (run[i - 1].after < after) after = run[i - 1].after; }
    if (runs < 2 || before < 16 || after < 16) return;
    int64_t by[2] = {0, 0};
    for (int end = 0; end < 2; end++) {                  // where the second kind begins, and where it ends
        const int64_t up = (end ? after : before) / 2, down = (end ? before : after) / 2; double most = -1e9;
        double *const sum = got(calloc((size_t)(up + down + 1), sizeof *sum));
        for (int64_t i = 0; i < some; i++) {
            const VfRun *const r = &run[i * (runs - 1) / (some > 1 ? some - 1 : 1)]; const int64_t x = r->at + (end ? r->after : 0); double c = 0;
            if (x >= N) continue;
            // rows that change sides cost more there. (Those of the second kind lie below where it begins, and above where it ends)
            #define VF_MORE(j, second) fmaxf(0, (second) ? less[j] : -less[j])
            for (int64_t s = 0; s <= down && x + s < N; s++) { sum[up + s] += vf_unlike(d, (x + s) * d->R) - c; c += VF_MORE(x + s, end); }
            c = 0;
            for (int64_t s = 1; s <= up && x - s >= 0; s++) { c += VF_MORE(x - s, !end); sum[up - s] += vf_unlike(d, (x - s) * d->R) - c; }
            #undef VF_MORE
        }
        for (int64_t s = 0; s <= up + down; s++) if (sum[s] > most + (s == up ? 0 : 1e-9)) most = sum[s], by[end] = s - up;
        free(sum);
    }
    if (by[0] || by[1]) VF_SAY(" (colors begin %+lld rows from there and end %+lld)", (long long)by[0], (long long)by[1]);
    for (int64_t i = 0; i < runs; i++) {
        const int64_t a = run[i].at + by[0], e = run[i].at + run[i].after + by[1], z = i ? run[i - 1].at + run[i - 1].after : run[i].at - run[i].before;
        if (a <= z || e <= a || a >= N) continue;
        run[i].at = a; run[i].before = (int)(a - z); run[i].after = (int)((e < N ? e : N) - a);
    }
}
// The same if so many rows are of one value that neither kind has as many as it should. The second kind is seen from `at` on in every frame, and all P rows are repeated. less[]: as above. Returns by how many rows
// later colors really begin, for the layout and the place that the fewest rows speak against, and where they are the most unlike those above
static int vf_hidden(const VfData *d, const VfRun *run, int64_t runs, const float *less, int64_t N, int P, int *tall) {
    const int some = runs < 32 ? (int)runs : 32; double *const sum = got(calloc((size_t)P * 2, sizeof *sum)), *const edge = sum + P; double best = -1e30; int is = 0;
    for (int j = 0; j < P; j++) {
        int c = 0;
        for (int i = 0; i < some; i++) { const int64_t x = run[i * (runs - 1) / (some > 1 ? some - 1 : 1)].at + j; if (x < N) sum[j] += less[x], edge[j] += vf_unlike(d, x * d->R), c++; }
        if (c) sum[j] /= c, edge[j] /= c;
    }
    for (int t = 0; t < 2; t++) {
        const int H = t ? P / 2 : (2 * P + 1) / 3; double no = 0;            // colors take the rows from b on, and the first plane the H rows after those
        for (int j = 0; j < P; j++) no += j < P - H ? fmax(0, sum[j]) : fmax(0, -sum[j]);
        for (int b = 0; b < P; b++) {
            const double s = edge[b] + edge[(b + P - H) % P] - no; if (s > best + 1e-9) best = s, is = b > P / 2 ? b - P : b, *tall = t;
            const int e = (b + P - H) % P; no += fmax(0, -sum[b]) - fmax(0, sum[b]) + fmax(0, sum[e]) - fmax(0, -sum[e]);
        }
    }
    free(sum);
    VF_SAY(" (4:2:%d with colors %+d rows from there: %.1f)", *tall ? 2 : 0, is, best);
    return is;
}
// How unlike the sample before it (a) and the one before that (h) those of row j are, over the same pieces
static inline void vf_beside_row(const VfData *d, int64_t j, int part, uint32_t *next, uint32_t *second) {
    const int R = d->R, W = d->wide; const int64_t p = j * R + vf_odd(d, j * R); uint32_t a = 0, h = 0;
    for (int k = 0; k < 4; k++) {
        const int64_t q = p + (int64_t)k * R / 4 / W * W + 2 * W;
        if (q + part + W > d->n) continue;
        if (W == 1) { const uint8_t *restrict x = d->in + q; for (int i = 0; i < part; i++) { a += (uint32_t)abs(x[i] - x[i - 1]); h += (uint32_t)abs(x[i] - x[i - 2]); } }
        else { uint16_t x[34]; uint32_t u = 0, w = 0; memcpy(x, d->in + q - 4, (size_t)part + 4); for (int i = 2; i < part / 2 + 2; i++) { u += (uint32_t)(abs(x[i] - x[i - 1]) >> d->sh); w += (uint32_t)(abs(x[i] - x[i - 2]) >> d->sh); } a += 2 * u; h += 2 * w; }
    }
    *next = a; *second = h;
}
// The value of a row whose samples are all the same, in 8 bits, or -1. If they have two bytes, those alone don't say which is the low one: in one order it may be the middle value (512 of 1024, or 2), or in one it's too large
static int vf_one_value(const VfData *d, int64_t j) {
    const int R = d->R, W = d->wide; const uint8_t *const p = d->in + j * R; if (memcmp(p, p + W, (size_t)(R - W))) return -1;
    if (W == 1) return *p;
    const int a = p[0] | p[1] << 8, b = p[1] | p[0] << 8, mid = 128 << d->sh; if (a == mid || b == mid) return 128;
    return (a < b ? a : b) >> d->sh;
}
// Black bars above and below the picture end where the first plane does. The colors of black are the middle value, so rows of one value change into rows of that one where the colors begin, and back where the next frame does.
// This is sure to the row, while the rest of the picture may say that planes end somewhere else. (The visible rows of a film with 2.35 or 2.4 to 1 are as many as all others of a frame together, if that has 16 to 9 and 4:2:0.
// That was taken for 4:2:2.) Returns how many frames have it, and *at: after how many rows of the data the colors of each begin; or 0 if most don't agree. *rows: from frame to frame, *tall: 4:2:2 and not 4:2:0.
// two: must both colors be in the same rows, in turn, or must they not?
static int vf_bars(const VfData *d, int64_t N, int two, int64_t **at, int *rows, int *tall) {
    enum { NEAR = 3, FAR = 8, MID = 128, SOME = 256, SEEN = 512, PART = 64 };
    int64_t *in = NULL, was = -NEAR; int *much = NULL, m = 0, room = 0, had = 0, most = 0, P = 0, C = 0;      // much: how many rows of colors
    for (int64_t j = 0; j < N; j++) {
        const int x = vf_one_value(d, j); if (x < 0) continue;
        if (j - was <= NEAR && abs(x - had) >= FAR) {
            if (abs(x - MID) <= 1) { if (m == room) room = room ? 2 * room : 64, in = got(realloc(in, (size_t)room * sizeof *in)), much = got(realloc(much, (size_t)room * sizeof *much)); in[m] = j; much[m++] = 0; }
            else if (abs(had - MID) <= 1 && m && !much[m - 1]) much[m - 1] = (int)(j - in[m - 1]);
        }
        was = j; had = x;
    }
    const int some = m < SOME ? m : SOME;
    for (int i = 0; i + 1 < some; i++) {
        const int64_t p = in[i + 1] - in[i]; int c = 0; if (!much[i] || p > 1 << 16) continue;
        for (int j = 0; j + 1 < some; j++) c += llabs(in[j + 1] - in[j] - p) <= 1 && abs(much[j] - much[i]) <= 1;
        if (c > most) most = c, P = (int)p, C = much[i];
    }
    const int H = P - C; free(much);
    if (m) VF_SAY(" (colors of no color: %d times, %d rows in %d for %d of them)", m, C, P, most);
    if (most < 1 || most * 3 < (some - 1) * 2 || H < 16 || (abs(C - H) > 2 && abs(2 * C - H) > 3)) { free(in); return 0; }
    uint64_t next = 0, second = 0; for (int i = 0; i < SEEN; i++) { const int64_t j = in[(int64_t)i * m / SEEN] + (int64_t)i * 7919 % C; uint32_t a, h; if (j < N) vf_beside_row(d, j, d->R / 4 < PART ? d->R / 4 & ~1 : PART, &a, &h), next += a, second += h; }
    if ((second < next) != two && next + second) { free(in); return 0; }
    *at = in; *rows = P; *tall = C * 4 > H * 3;
    return m;
}
// Planes of which two have rows of half the length, 4:2:0 and 4:2:2. Or if `two`, a plane and then rows with samples of both colors in turn: there, samples are more like the second one before them than like the next
static int vf_halves_at(const VfData d, int bits, int two, int *later, VFound *v) {      // later: a length of rows that is worth a second look, if no other does better. When that comes, it is given as R

    const int R = d.R; const int64_t n = d.n, N = n / R; const int part = R / 4 < 64 ? R / 4 & ~1 : 64, half = (R / d.wide + 1) / 2 * d.wide;
    int64_t seen = 0, likely = 0;                        // is it so in any rows at all? A few tell that. (Of videos it was in 7% at least)
    #define VF_ROW_IS(j) do { if (two) vf_beside_row(&d, j, part, &a, &h); else vf_half_row(&d, j, part, half, &a, &h); } while (0)
    for (int64_t j = 3; j < N; j += 7) { uint32_t a, h; VF_ROW_IS(j); seen++; likely += two ? h * 5 < a * 4 : h < a; }
    if (likely * (two ? 12 : 32) < seen) { VF_SAY("\n   rows of %d (%d bits): only %.3f like %scolors", R, bits, (double)likely / (double)seen, two ? "two " : ""); return 0; }
    uint8_t *const back = got(malloc((size_t)N)), *const is = got(malloc((size_t)N)); float *const less = got(malloc((size_t)N * sizeof *less));
    double cost[2] = {0, 0};
    for (int64_t j = 0; j < N; j++) {
        uint32_t a = 0, h = 0;
        if (j) VF_ROW_IS(j);
        const double ca = log2(1 + (double)a / part), ch = log2(1 + (double)h / part), turn = 12;
        const double c0 = cost[0] + ca, c1 = cost[1] + ch, d0 = cost[1] + turn + ca, d1 = cost[0] + turn + ch;
        less[j] = (float)(ch - ca);
        back[j] = (uint8_t)((d0 < c0) | (d1 < c1) << 1);
        cost[0] = d0 < c0 ? d0 : c0; cost[1] = d1 < c1 ? d1 : c1;
    }
    for (int64_t j = N - 1, s = cost[1] < cost[0]; j >= 0; j--) { is[j] = (uint8_t)s; if (back[j] >> s & 1) s = !s; }
    VfRun *const run = got(malloc((size_t)(N / 2 + 2) * sizeof *run)); int64_t runs = 0;
    for (int64_t j = 0; j < N; ) {
        int64_t k = j; while (k < N && !is[k]) k++;
        int64_t e = k; while (e < N && is[e]) e++;
        if (k < N && k > j) run[runs++] = (VfRun){k, (int)(k - j), (int)(e - k)};
        j = e > j ? e : j + 1;
    }
    #undef VF_ROW_IS
    free(back); free(is);
    VF_SAY("\n   rows of %d (%d bits): %lld runs%s", R, bits, (long long)runs, two ? " of two colors" : "");
    for (int64_t i = 0; i < runs && i < 12; i++) VF_SAY(" %d+%d", run[i].before, run[i].after);
    if (two) vf_borders(&d, run, runs, less, N);
    int ok = 0;
    if (runs >= 2) {
        int count = 0, longer = 0, H = 0, C = 0, most = 0;        // the usual lengths. (Sound before some of them makes those longer)
        for (int64_t i = 0; i < runs && i < 256; i++) { int c = 0; for (int64_t j = 0; j < runs && j < 256; j++) c += abs(run[j].before - run[i].before) <= 2 + run[i].before / 64; if (c > most) most = c, H = run[i].before; }
        most = 0;
        for (int64_t i = 0; i < runs && i < 256; i++) { int c = 0; for (int64_t j = 0; j < runs && j < 256; j++) c += abs(run[j].after - run[i].after) <= 2 + run[i].after / 32; if (c > most) most = c, C = run[i].after; }
        for (int64_t i = 0; i < runs; i++) count += abs(run[i].before - H) <= 4 + H / 32, longer += abs(run[i].before - H) <= H / 4;
        const VfHalf q = {R, d.wide, C * 4 > H * 3, two ? VF_PAIRS : 0};     // 4:2:2 has as many rows of each color
        int P = 0, often = 0; for (int64_t i = 0; i + 1 < runs && i < 256; i++) { const int64_t p = run[i + 1].at - run[i].at; int c = 0; for (int64_t j = 0; j + 1 < runs && j < 256; j++) c += llabs(run[j + 1].at - run[j].at - p) <= 1; if (c > often) often = c, P = (int)p; }
        const int even = P >= 32 && often * 4 >= ((runs < 256 ? runs : 256) - 1) * 3; int tall = 0, p = 0; int64_t *near = NULL; int m = vf_bars(&d, N, two, &near, &p, &tall);
        if (m) {
            const VfHalf o = {R, d.wide, tall, two ? VF_PAIRS : 0}; int h = tall ? p / 2 : (2 * p + 1) / 3; int64_t *at = NULL;
            for (int i = 0; i < m; i++) near[i] *= R;
            m = vf_place(&d, o, h - 3 - h / 64 > 16 ? h - 3 - h / 64 : 16, h + 3, &h, near, m, &at);
            free(near);
            ok = vf_halves_are(d, o, h, m, at, bits, two ? n / 2 : 0, v);
        }
        if (ok) ;
        else if (H >= 16 && count >= 2 && (!two || (count * 3 >= runs && longer * 4 >= runs * 3)) && (q.tall ? abs(C - H) <= 8 + H / 16 : abs(2 * C - H) <= 16 + H / 8)) {
            const int H2 = q.tall ? C : 2 * C, high = H > H2 ? H : H2; int low = H < H2 ? H : H2;
            for (int64_t i = 0; i < runs && i < 256; i++) {          // where sound lies between frames, its rows count for either plane. Those that have none tell
                if (run[i].before >= low || run[i].before * 8 < H * 7) continue;
                int c = 0; for (int64_t j = 0; j < runs && j < 256; j++) c += abs(run[j].before - run[i].before) <= 1;
                if (c * 8 >= (runs < 256 ? runs : 256)) low = run[i].before;
            }
            int64_t *const near = got(malloc((size_t)runs * sizeof *near)), *at = NULL; int m = 0;
            for (int64_t i = 0; i < runs; i++) if (run[i].before * 3 >= H * 2 && run[i].after * 3 >= C * 2) near[m++] = run[i].at * R;
            VF_SAY(" H %d C %d low %d high %d, %d near", H, C, low, high, m);
            m = vf_place(&d, q, low - 3 - low / 128 > 16 ? low - 3 - low / 128 : 16, high + 3 + high / 128, &H, near, m, &at);
            free(near);
            ok = vf_halves_are(d, q, H, m, at, bits, two ? n / 2 : 0, v);
        }
        // Rows of one value are of either kind, so a white page may end early. But what comes after them doesn't, and then the distance from frame to frame tells how many rows each kind has
        else if (runs > 2 && !two && (!*later || R <= *later)) {
            if (!even) ;
            else if (*later != R) *later = R;
            else for (int k = -1; k < 4 && !ok; k++) {
                const int by = k < 0 ? vf_hidden(&d, run, runs, less, N, P, &tall) : 0; const VfHalf o = {R, d.wide, k < 0 ? tall : k & 1, 0}; H = o.tall ? P / 2 : (2 * P + 1) / 3;
                int64_t *const near = got(malloc((size_t)runs * sizeof *near)), *at = NULL; int m = 0;
                for (int64_t i = 0; i < runs; i++) { const int64_t e = k < 0 ? run[i].at + by : k < 2 ? run[i].at - run[i].before + H : run[i].at; if (e >= 0 && e < N) near[m++] = e * R; }
                VF_SAY(" or again after %d rows: H %d", P, H);
                m = vf_place(&d, o, H - 3 - H / 64 > 16 ? H - 3 - H / 64 : 16, H + 3, &H, near, m, &at);
                free(near);
                int alike = 0; for (int i = 0; i + 2 < m; i++) alike += at[i + 2] - at[i + 1] == at[1] - at[0];
                ok = vf_halves_are(d, o, H, m > 2 && alike * 4 >= (m - 2) * 3 ? m : 0, at, bits, n - n / 8, v);
            }
        }
    }
    free(run); free(less);
    return ok;
}
// The same, but R may be some bytes off. tried: lengths of rows, ended by 0
static int vf_halves(const uint8_t *in, int64_t n, int R, int bits, int two, int *tried, int *later, VFound *v) {
    VfData d = {in, n, R, bits ? 2 : 1, bits ? 2 : 1, bits ? bits - 8 : 0};
    if (n / R < 40 || R < 64 * d.wide) return 0;
    for (const int *t = tried; *t; t++) if (abs(*t - R) <= 8 * d.wide) return 0;
    const int asked = R, odd = d.wide * 2 - 1; int other = 0;
    R = d.R = vf_exactly(&d, R);
    for (int by = 3; by > 1; by--) if (R % by == 0 && R / by >= 64 * d.wide && vf_nearer(&d, R / by)) { R = d.R = R / by; break; }      // that was some rows
    if (R & odd || (asked & odd && R == asked + d.wide)) {   // an odd width? It is rare, but then two rows of colors are one sample longer than one of the first plane
        const int o = R & odd ? R : asked; int even = 0; double is = 0, not = 0, most = 0;
        for (int k = 1; k < 8; k++) {                        // a place where all lengths are as good as each other says nothing
            double c; const int q = vf_exact(&d, o, n / 8 * k, 48, &c);
            if (q == o) is += c;
            else if (!(q & odd)) { not += c; if (c > most || !even) most = c, even = q; }
        }
        VF_SAY("\n   rows of %d or %d? %.2f against %.2f", o, even, is, not);
        R = d.R = even && (is <= 0.2 || is * 3 <= not) ? even : o;
        if (R == o && even && not > 0.2) other = even;       // then the one that leaves less between the frames
    }
    for (; *tried; tried++) if (*tried == R) return 0;
    tried[0] = R; tried[1] = 0;
    if (!other) return vf_halves_at(d, bits, two, later, v);
    VFound a = *v, b = *v; const int is = vf_halves_at(d, bits, two, later, &a); d.R = other; const int not = vf_halves_at(d, bits, two, later, &b);
    if (not && (!is || b.bytes * b.frames > a.bytes * a.frames)) { if (is) free(a.from); *v = b; return 1; }
    if (not) free(b.from);
    if (is) *v = a;
    return is;
}

// Sums of differences over 256 bytes and 256 more, added up in the end
#if defined(__AVX512BW__)
typedef __m512i VfSums;
static inline VfSums vf_none(void) { return _mm512_setzero_si512(); }
static inline VfSums vf_add_256(VfSums s, const uint8_t *a, const uint8_t *b) { for (int i = 0; i < 256; i += 64) s = _mm512_add_epi64(s, _mm512_sad_epu8(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i))); return s; }
static inline int vf_total(VfSums s) { return (int)_mm512_reduce_add_epi64(s); }
#elif defined(__AVX2__)
typedef __m256i VfSums;
static inline VfSums vf_none(void) { return _mm256_setzero_si256(); }
static inline VfSums vf_add_256(VfSums s, const uint8_t *a, const uint8_t *b) { for (int i = 0; i < 256; i += 32) s = _mm256_add_epi64(s, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i)))); return s; }
static inline int vf_total(VfSums s) { const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)); return _mm_cvtsi128_si32(_mm_add_epi64(t, _mm_unpackhi_epi64(t, t))); }
#else
typedef int VfSums;
static inline VfSums vf_none(void) { return 0; }
static inline VfSums vf_add_256(VfSums s, const uint8_t *a, const uint8_t *b) { for (int i = 0; i < 256; i++) s += abs(a[i] - b[i]); return s; }
static inline int vf_total(VfSums s) { return s; }
#endif
static int vf_order(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
// ---------------------------------------------------------------- frames whose rows are all equally long
// How unlike the row above it a row is: differences of four pieces of it, by their logarithm
static float vf_unlike(const VfData *d, int64_t p) {
    const int R = d->R, part = R / 4 < 128 ? R / 4 & ~1 : 128; uint32_t a = 0;
    if (p < R || p + R + 2 > d->n) return 0;
    if (d->wide == 1) for (int k = 0; k < 4; k++) { const uint8_t *restrict q = d->in + p + (int64_t)k * R / 4; uint32_t s = 0; for (int i = 0; i < part; i++) s += (uint32_t)abs(q[i] - q[i - R]); a += s; }
    else {
        const int64_t p0 = p + vf_odd(d, p); const int sh = d->sh;
        for (int k = 0; k < 4; k++) {
            uint32_t s = 0; const int64_t q = p0 + (int64_t)k * R / 4 / 2 * 2; const VfTwo *const x = (const VfTwo *)(d->in + q), *const y = (const VfTwo *)(d->in + q - R);
            if (q + part > d->n) continue;
            for (int i = 0; i < part / 2; i++) s += (uint32_t)(abs(x[i] - y[i]) >> sh);
            a += 2 * s;
        }
    }
    return log2f(1 + (float)a / (float)(4 * part));
}
// After how many rows does the picture come again? By how often each value is in a row, since that doesn't mind where in it the row begins. 0 if no distance stands out
enum { VF_KINDS = 16, VF_SEEN = 16384 };
#ifndef VF_FIRST
#define VF_FIRST 0.8f                                     // videos had up to 0.74
#endif
// *shift: by how many rows more or less than that, if something lies between every second frame only, or every third or fourth
static int vf_again(const VfData *d, int N, int *shift) {
    N = N < VF_SEEN ? N : VF_SEEN;
    const int R = d->R, most = 4000000 / N < 256 ? 256 : 4000000 / N < 768 ? 4000000 / N : 768; int step = R / d->wide / most;
    while (step > 1 && (step % 2 == 0 || step % 3 == 0)) step--;
    if (step < 1) step = 1;                                  // (fewer samples of a row don't do: some frames of 640 by 352 weren't found any more)
    enum { LANES = VF_BYTES / 8, MANY = 15 * LANES, ROOM = 5 * 768 + LANES };       // step is 5 at the least where a row has 5 times `most` samples
    const int m = R / d->wide / step, taken = d->wide == 1 ? m & ~1 : m - 1;
    uint8_t (*const sig)[VF_KINDS] = got(malloc((size_t)N * sizeof *sig));
    typedef uint64_t Eights __attribute__((vector_size(8 * LANES))); typedef uint8_t Eight __attribute__((vector_size(LANES))); const Eights ONE = (Eights){0} + 1;
    for (int j = 0; j < N; j++) {                            // the samples' kinds, and then how many there are of each
        const uint8_t *restrict p = d->in + (int64_t)j * R; uint8_t x[ROOM]; uint64_t sum[4] = {0}; uint16_t many[VF_KINDS];
        if (d->wide == 1 && step == 1) for (int i = 0; i < taken; i++) x[i] = p[i] >> 2 & 60;      // four times the kind
        else if (d->wide == 1) for (int i = 0; i < taken; i++) x[i] = p[i * step] >> 2 & 60;
        else {
            const int sh = d->sh + 4; const VfTwo *restrict w = (const VfTwo *)(p + vf_odd(d, (int64_t)j * R));
            if (step == 1) for (int i = 0; i < taken; i++) { const uint16_t v = (uint16_t)(w[i] >> sh); x[i] = (uint8_t)(4 * (v < 15 ? v : 15)); }
            else for (int i = 0; i < taken; i++) { const uint16_t v = (uint16_t)(w[i * step] >> sh); x[i] = (uint8_t)(4 * (v < 15 ? v : 15)); }
        }
        Eights in16[4] = {{0}};                              // kinds 0, 4, 8 and 12 in numbers of 16 bits, then 2 to 14, 1 to 13 and 3 to 15
        for (int i = 0; i < taken; i += MANY) {              // each sample adds one to the 4 bits of its kind. 15 times that, they are full
            Eights c = {0}; const int end = taken - i < MANY ? taken - i : MANY, whole = end / LANES * LANES;
            for (int k = 0; k < whole; k += LANES) { Eight u; memcpy(&u, x + i + k, LANES); c += ONE << __builtin_convertvector(u, Eights); }
            for (int k = whole; k < end; k++) c[k - whole] += (uint64_t)1 << x[i + k];
            for (int k = 0; k < 4; k++) in16[k] += c >> (4 * (k >> 1) + 8 * (k & 1)) & 0x000F000F000F000Full;
        }
        for (int k = 0; k < 4; k++) for (int l = 0; l < LANES; l++) sum[k] += in16[k][l];
        memcpy(many, sum, sizeof many);                      // their order doesn't matter
        for (int k = 0; k < VF_KINDS; k++) { const int32_t t = (int32_t)((float)(int32_t)(many[k] * 510) / (float)m); sig[j][k] = (uint8_t)(t < 255 ? t : 255); }      // rounded down, exactly: m has 12 bits, and the numbers have 21
    }
    const int far = N * 6 / 10; float *const D = got(calloc((size_t)far + 1, sizeof *D)), *const ratio = got(malloc(((size_t)far + 1) * sizeof *ratio)); uint8_t *const ask = got(calloc((size_t)far + 1, 1));
    int32_t *const sum = got(calloc((size_t)far + 1, sizeof *sum)); int best = 0; float had = 0;
    for (int part = 0; part < 2; part++) {
        enum { GROUPS = 96, FEW = 32, ROWS = 16 };           // all pairs of rows, or 96 times 16 of them at places that no period fits. If 32 times 16 say that there is nothing, there is
        for (int T = 1; T < far; T++) {
            const int pairs = N - T; int t = 0; VfSums s = vf_none();        // ROWS times VF_KINDS are 256
            if (part && !ask[T]) continue;
            if (pairs < GROUPS * ROWS) { if (!part) { const uint8_t *restrict a = sig[0], *restrict b = sig[T]; for (int k = 0; k < pairs * VF_KINDS; k++) t += abs(a[k] - b[k]); } }
            else for (int g = part * FEW; g < (part ? GROUPS : FEW); g++) { const int j = (int)((uint64_t)((uint32_t)(g + 1) * 0x9E3779B9u) * (uint64_t)(pairs - ROWS) >> 32); s = vf_add_256(s, sig[j], sig[j + T]); }
            sum[T] += t + vf_total(s);
            D[T] = (float)sum[T] / (float)(pairs < GROUPS * ROWS ? pairs : (part ? GROUPS : FEW) * ROWS) / VF_KINDS;
        }
        best = 0; had = part ? 0.72f : 2;                    // videos had up to 0.67, a stack of pictures from a scanner 0.77
        for (int T = 0; T <= far; T++) ratio[T] = 9;
        for (int T = 48; T + 24 < far; T++) {                // against distances that are 8 to 24 rows from it, since rows near each other are alike in any picture
            if (part && !(ask[T] & 2)) continue;
            float w = 0; for (int i = 8; i < 24; i++) w += D[T - i] + D[T + i];
            ratio[T] = D[T] / (w / 32 + 0.05f);
            if (ratio[T] < had) had = ratio[T], best = T;
            if (!part && ratio[T] < VF_FIRST + 0.1f) { ask[T] |= 2; for (int i = -23; i < 24; i++) ask[T + i] |= 1; }        // only these are looked at again
        }
        if (!part) VF_SAY(" first look %.2f;", had);
        if (!part && had > VF_FIRST) { best = 0; break; }
    }
    free(sum); free(ask); *shift = 0;
    for (int k = 24; k > 1 && best; k--) {                   // or is that some times the distance? Where nothing moves, all of those are as good
        int at = best / k;
        for (int T = best / k - 6; T <= best / k + 6; T++) if (T > 48 && ratio[T] < ratio[at]) at = T;
        if (at > 48 && ratio[at] < 0.8f && ratio[at] < 1.35f * had) { best = at; break; }
    }
    // Something may lie between some frames only, as sound does that comes in larger pieces. Then `by` frames and `c` such pieces have as many rows as that: most frames are like the one T rows on, and c of them like the
    // one `last` rows on. What lies between them isn't asked
    double least_ = 1e9; const int whole = best;
    for (int by = whole / 56 < 16 ? whole / 56 : 16; by > 1; by--) {
        enum { SPOTS = 128, TALL = 16 };
        // (pieces of sound had up to 131,072 bytes)
        const int most = whole / by, large = (1 << 18) / R > 2 ? (1 << 18) / R : 2, least = large < most / 2 ? most - large : most - most / 2, high = large < most ? most + large : 2 * most, end = high < far ? high : far, w = end - least + 2; if (N - whole - TALL < SPOTS || N - end - TALL < SPOTS || most < (by > 4 ? 200 : 56)) continue;
        #define VF_PART(g, reach) (sig[(int)((uint64_t)((uint32_t)((g) + 1) * 0x9E3779B9u) * (uint64_t)(N - (reach) - TALL) >> 32)])
        int32_t (*const e)[SPOTS] = got(malloc((size_t)(w + 1) * sizeof *e)); int T = 0, last = 0, c = 0; int64_t top = INT64_MAX, usual = 0;     // how unlike some rows are what lies least - 1 + t rows on; and `whole` rows on
        for (int t = 0; t <= w; t++) for (int g = 0; g < SPOTS; g++) { const uint8_t *restrict a = VF_PART(g, t < w ? end : whole), *restrict b = a + (int64_t)(t < w ? least - 1 + t : whole) * VF_KINDS; int s = 0; for (int k = 0; k < TALL * VF_KINDS; k++) s += abs(a[k] - b[k]); e[t][g] = s; if (t < w) usual += s; }
        #undef VF_PART
        usual /= w * SPOTS;
        for (int o = 1; o < by; o++) for (int t = least; t < most; t++) {
            const int x = (whole - by * t + o / 2) / o; if (x < 2 || t + x >= end || abs(whole - by * t - o * x) * 2 > by) continue;
            const int32_t *restrict a = e[t - least + 1], *restrict b = e[t + x - least + 1]; const int32_t cap = (int32_t)usual; int64_t is = 0; for (int g = 0; g < SPOTS; g++) { const int32_t v = a[g] < b[g] ? a[g] : b[g]; is += v < cap ? v : cap; }
            if (is < top) top = is, T = t, last = t + x, c = o;
        }
        if (T) {                                         // without as many of the worst as may be sound, or both. And how unlike are they then if both distances are wrong?
            const int some = SPOTS - 1 - SPOTS * c * (last - T + TALL) / whole, x = last - T; double is[2] = {0}, all = 0; int others = 0; int32_t one[SPOTS];
            #define VF_SUM(a, b) ({ for (int g = 0; g < SPOTS; g++) one[g] = (a)[g] < (b)[g] ? (a)[g] : (b)[g]; qsort(one, SPOTS, sizeof *one, vf_order); double s_ = 0; for (int g = 0; g < some; g++) s_ += one[g]; s_ / (some > 0 ? some : 1) / TALL / VF_KINDS; })
            is[0] = VF_SUM(e[T - least + 1], e[last - least + 1]); all = VF_SUM(e[w], e[w]);
            for (int t = 1; t + x < w; t += w / 12 + 1) if (abs(t + least - 1 - T) > 6 && abs(t + least - 1 - last) > 6 && abs(t + x + least - 1 - T) > 6) is[1] += VF_SUM(e[t], e[t + x]), others++;
            #undef VF_SUM
            const double usual_ = others ? is[1] / others : 0; int near_ = 0, far_ = 0;       // some rows have to be more like the one, and others more like the other
            for (int g = 0; g < SPOTS; g++) { const int32_t a = e[T - least + 1][g], b = e[last - least + 1][g]; near_ += a < b; far_ += b < a; }
            const double cost = (some * is[0] + (SPOTS - some) * usual_) / SPOTS;       // what is left out isn't explained
            if (some > SPOTS / 2 && near_ * by * 2 >= SPOTS * (by - c) && far_ * by * 2 >= SPOTS * c && ((is[0] < 1.3 * all + 0.05 && is[0] < 0.4 * usual_) || (is[0] < 1.05 * all && is[0] < 0.6 * usual_)) && cost < least_) { least_ = cost; *shift = last - T; best = T; VF_SAY(" (%d of %d rows and %d of %d)", by - c, T, c, last); }
        }
        free(e);
    }
    VF_SAY(" again after %d rows, %.2f", best, best ? ratio[best] : 0);
    free(sig); free(D); free(ratio);
    return best;
}
// How much the samples of a row at p differ from the one before, and from the one before that
static void vf_near(const VfData *d, int64_t p, uint32_t *one, uint32_t *two) {
    const int m = d->R < 512 ? d->R : 512; uint32_t a = 0, b = 0; const uint8_t *const in = d->in;
    if (d->wide == 1) for (int i = 2; i < m; i++) a += (uint32_t)abs(in[p + i] - in[p + i - 1]), b += (uint32_t)abs(in[p + i] - in[p + i - 2]);
    else { const int64_t q = p + vf_odd(d, p); for (int i = 4; i < m; i += 2) a += (uint32_t)vf_dif(d, q + i, q + i - 2), b += (uint32_t)vf_dif(d, q + i, q + i - 4); }
    *one = a; *two = b;
}
static float vf_pairs_in(const VfData *d, int64_t p) { uint32_t a = 0, b = 0; if (p + d->R + 2 > d->n) return 0; vf_near(d, p, &a, &b); return log2f((float)(a + 64) / (float)(b + 64)); }
// The same where everything moves: every how many rows is there an edge? top[]: how much each row looks like the first one of a frame
static int vf_floats(const void *a, const void *b) { const float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int vf_edges(const float *top, int64_t N, int R, int *shift) {      // *shift: as vf_again()
    enum { MOST = 12000, ONE = 64, FIT = 63 };               // so many of them fit in 16 bits
    const int m = N < MOST ? (int)N : MOST; int16_t *const e = got(malloc((size_t)m * sizeof *e)), *const few = got(malloc((size_t)m * sizeof *few)); int32_t *const sum = got(malloc((size_t)m * sizeof *sum)); int best = 0, from = 0; float had = 0, mean = 0;
    for (int j = 0; j < m; j++) { float a = top[j]; if (j && top[j - 1] > a) a = top[j - 1]; if (j + 1 < m && top[j + 1] > a) a = top[j + 1]; e[j] = (int16_t)lrintf(ONE * (a < -8 ? -8 : a < 8 ? a : 8)); }      // (a few bytes between frames may shift the edges by a row)
    float usual = 0; for (int j = 0; j < m; j++) usual += (float)e[j] / ONE / (float)m;       // of any row
    enum { LANES = VF_BYTES / 2 }; typedef int16_t Shorts __attribute__((vector_size(VF_BYTES)));
    #define VF_FEW() do { memcpy(few, e, (size_t)T * sizeof *few); for (int k_ = 1; k_ < c; k_++) { const int16_t *restrict a_ = e + (int64_t)k_ * T; for (int j_ = 0; j_ < T; j_++) few[j_] = (int16_t)(few[j_] + a_[j_]); } } while (0)
    for (int T = 48; T <= m / 2; T++) {
        const int c = m / T; int32_t most = 0;
        if (c > FIT) {
            for (int j = 0; j < T; j++) sum[j] = e[j];
            for (int k = 1; k < c; k++) { const int16_t *restrict a = e + (int64_t)k * T; for (int j = 0; j < T; j++) sum[j] += a[j]; }
            for (int j = 0; j < T; j++) most = sum[j] > most ? sum[j] : most;
        } else {
            int16_t top_ = 0;
            if (T < 4 * LANES) { VF_FEW(); for (int j = 0; j < T; j++) top_ = few[j] > top_ ? few[j] : top_; }
            else {                                           // four vectors at once. The last of them may be looked at twice
                Shorts high = {0};
                for (int j = 0; j < T; j += 4 * LANES) {
                    const int16_t *a = e + (j + 4 * LANES < T ? j : T - 4 * LANES); Shorts s0, s1, s2, s3, t0, t1, t2, t3;
                    #define VF_FOUR(s) memcpy(&s##0, a, VF_BYTES); memcpy(&s##1, a + LANES, VF_BYTES); memcpy(&s##2, a + 2 * LANES, VF_BYTES); memcpy(&s##3, a + 3 * LANES, VF_BYTES)
                    VF_FOUR(s);
                    for (int k = 1; k < c; k++) { a += T; VF_FOUR(t); s0 += t0; s1 += t1; s2 += t2; s3 += t3; }
                    #undef VF_FOUR
                    #define VF_HIGHER(a, b) (((a) & ((a) > (b))) | ((b) & ~((a) > (b))))
                    s0 = VF_HIGHER(s0, s1); s2 = VF_HIGHER(s2, s3); s0 = VF_HIGHER(s0, s2); high = VF_HIGHER(s0, high);
                    #undef VF_HIGHER
                }
                for (int l = 0; l < LANES; l++) top_ = high[l] > top_ ? high[l] : top_;
            }
            most = top_;
        }
        const float s = ((float)most / ONE - usual * (float)c) / sqrtf((float)c); if (s > had) { if (c <= FIT) VF_FEW(); had = s, best = T, mean = (float)most / ONE / (float)c; for (int j = 0; j < T; j++) if ((c > FIT ? sum[j] : few[j]) == most) from = j; }
    }
    #undef VF_FEW
    if (best) had = mean * sqrtf((float)(m / best));     // (0: no row is unlike the others)
    // two or three frames may be as far apart as two or three others, and not one as the next, if something lies between some of them only
    int all = 0; *shift = 0;
    for (int by = 2; by < 4 && best && !all; by++) {
        const int c = m / best, G = best / 8 < 4 + 24000 / R ? best / 8 : 4 + 24000 / R; all = best / by > 48;
        for (int o = 1; o < by; o++) {
            float is = 0;
            for (int j = from + best * o / by - G; j <= from + best * o / by + G; j++) {
                int32_t s = 0; int k = 0;
                for (; k < c && j + (int64_t)k * best + 2 < m; k++) { const int16_t *const a = e + j + (int64_t)k * best; int32_t b = a[-2]; for (int i = -1; i < 3; i++) if (a[i] > b) b = a[i]; s += b; }
                if (k && (float)s / ONE / (float)k > is) is = (float)s / ONE / (float)k;
            }
            all &= is > 0.6f * mean;
        }
        if (all) { VF_SAY(" or %d times that;", by); had *= sqrtf((float)by); best /= by; }
    }
    // or up to 16 of them, if the same is between c of them, and nothing between the others: from one edge to the next it's always T rows, or T and as many as that takes. How often would edges that lie anywhere do so?
    // (A picture that stands still has its own edges at the same places in all periods, so these don't count as more than one)
    if (best && !all) {
        const int c = m / best; int won = 0, more = 0; double luck = -3; int below[16 * ONE + 2] = {0};      // how many are less than each value
        for (int j = 0; j < m; j++) below[e[j] + 8 * ONE + 1]++;
        for (int i = 1; i < 16 * ONE + 2; i++) below[i] += below[i - 1];
        for (int by = 2; by < 17 && best / by > 56; by++) for (int o = 1; o < by; o++) for (int T = best / by - best / by / 8; T < best / by; T++) {
            const int x = (best - by * T + o / 2) / o; if (abs(best - by * T - o * x) > 1 || x > T / 7 || x < 2) continue;
            int j = from, far = 0, least = INT16_MAX;
            for (int k = 1; k < by && least > 0; k++) {      // the weaker one of all periods counts, for both
                int a = INT16_MAX, b = INT16_MAX;
                for (int i = 0; i < c; i++) { const int64_t p = j + T + (int64_t)i * best, q = p + x; if (p < m && e[p] < a) a = e[p]; if (q < m && e[q] < b) b = e[q]; }
                if (a >= b) j += T; else j += T + x, far++, a = b;
                if (a < least) least = a;
            }
            if (least <= 0 || (far != o && far != o - 1)) continue;
            const double each = (double)(m - below[least + 8 * ONE] + 1) / m, is = log10(2. * best) + (by - 1) * log10(2 * each);      // so many are tried, and so many edges have to be there
            if (is < luck) luck = is, won = T, more = x;
        }
        if (won) { VF_SAY(" or %d and %d in turn, chance 1e%.0f;", won, won + more, luck); had *= sqrtf((float)best / (float)won); best = won; *shift = more; }
    }
    VF_SAY(" edges every %d rows, %.1f, %.1f each", best, had, mean);
    int ok = mean > 1.7f && had > (m / 4 >= best ? 7 : 9);   // two or three edges of any picture may be as far apart: up to 7.1 in stacks of pictures, 5.6 in photographs. Frames had 7.1 to 50
    if (!ok && best) {                                       // or are they weak, but hardly any other row is like them? Then how often would edges that lie anywhere be so far apart, for some distance and beginning?
        int least = INT32_MAX, second = INT32_MAX, c = 0, as = 0;
        for (int j = from; j < m; j += best) { if (j < 2) continue; c++; if (e[j] < least) second = least, least = e[j]; else if (e[j] < second) second = e[j]; }
        if (c > 5) least = second, c--;                      // one may be black
        for (int j = 1; j + 1 < m; j++) as += e[j] >= least && e[j] >= e[j - 1] && e[j] > e[j + 1];
        const double chance = 2 * log10(m) - log10((double)c * c * (c + 1)) + c * log10((double)(as + 1) * 3 / m);
        VF_SAY(", %d of them at least %.1f as %d are, chance 1e%.0f", c, (float)least / ONE, as, chance);
        ok = c > 2 && least > 0 && chance < -2;
    }
    free(e); free(few); free(sum);
    return ok ? best : 0;
}
// The largest value of those that are still in reach, while the reach moves down by one place at a time: at[from..to) are the places of values that nothing below them exceeds
typedef struct { int64_t *at; double *is; int64_t from, to, size; } VfMost;
static VfMost vf_most(int64_t size) { return (VfMost){got(malloc((size_t)size * sizeof(int64_t))), got(malloc((size_t)size * sizeof(double))), 0, 0, size}; }
static inline void vf_put(VfMost *m, int64_t at, double is, int64_t end) {       // one more, below all others. Those from end on are out of reach
    while (m->to > m->from && m->is[(m->to - 1) % m->size] <= is) m->to--;
    m->at[m->to % m->size] = at; m->is[m->to++ % m->size] = is;
    while (m->at[m->from % m->size] >= end) m->from++;
}
#define VF_LIKE 0.72f                                    // of that, and it is the same picture. The best of 262,144 places that have nothing to do with it had 0.85 at the least
// How strong the edges are, by rows from the one on where the period of T rows begins, as the mean of all periods. Each may be a row off. *all: how strong they are anywhere
static float *vf_folded(const float *top, int64_t N, int T, float *all) {
    float *const sum = got(calloc((size_t)T * 3, sizeof *sum)), *const many = sum + T, *const is = many + T; int first = 0; double square = 0;
    for (int64_t j = 1; j + 4 < N; j++) { const float a = top[j - 1] > top[j + 1] ? top[j - 1] : top[j + 1]; sum[j % T] += a > top[j] ? a : top[j]; many[j % T]++; }
    for (int i = 0; i < T; i++) { if (many[i]) sum[i] /= many[i]; if (sum[i] > sum[first]) first = i; square += (double)sum[i] * sum[i]; }
    for (int i = 0; i < T; i++) is[i] = sum[(first + i) % T];
    memmove(sum, is, (size_t)T * sizeof *sum); *all = (float)sqrt(square / T);
    return sum;
}
// If something lies between every second or fifth frame only, edges are found as far apart as these. Does the picture come again before that? Returns after how many rows, and by how many more in *shift, or T if it doesn't
static int vf_parted(const VfData *d, int T, int *shift, const float *top, int64_t N) {
    enum { PLACES = 8, FIRST = 4 };                          // a picture is found with 0.6 to 0.82 of what others differ by, and wrong ones with 0.74 to 0.9, but these are anywhere
    const int R = d->R, W = R / d->dx; const int64_t whole = (int64_t)T * R; int as_ = 0, seen = 0;
    if (T / 2 < 56 || T / 2 * 5 < W) return T;
    // Films had at most 0.86 of the usual T rows on, whatever lay between their frames. Other data doesn't, and that is far less work to see than the rest
    for (int k = 0; k < PLACES && d->n > 2 * whole; k++) {
        VfSpots s; float had, all; const int64_t x = (d->n - whole - 3 * R) / PLACES * ((k * 5 + 2) % PLACES) / R * R; vf_spots(d, x, whole / 4, &s);
        if (vf_link(d, &s, x, whole - 3 * R, 6 * R + 1, &had, &all, NULL) >= 0 && all >= 32) seen++, as_ += had < 0.88f * all;
        if (seen >= FIRST && as_ * 4 < seen * 3) return T;
    }
    float all_; float *const edge = vf_folded(top, N, T, &all_);
    for (int by = 2; by <= 8 && T / by >= 56 && T / by * 5 >= W; by++) {
        const int64_t D = (int64_t)T * R / by, reach = D / 6 < 131072 ? D / 6 : 131072, room = d->n - 2 * D - 2 * reach; int64_t far[PLACES]; int c = 0, is = 0, one = 0, two = 0, as = 0; if (room < D) break;
        // there have to be edges where they would begin. (Where frames did, 0.5 of the strongest and 6.5 of all; in a stack of scans 0.14 and 2.4 at the most)
        const int about = (int)(reach / R) + 2; float most = 0; for (int i = T / by - about > 0 ? T / by - about : 0; i <= T / by + about && i < T; i++) if (edge[i] > most) most = edge[i];
        if (most < 0.2f * edge[0] && most < 3 * all_) continue;
        for (int k = 0; k < PLACES && c - is <= PLACES / 4; k++) {
            VfSpots s; float had, all; const int64_t x = room / PLACES * ((k * 5 + 2) % PLACES) / R * R; vf_spots(d, x, D / 4, &s);
            const int64_t E = vf_link(d, &s, x, D - reach, 2 * reach + 1, &had, &all, NULL);
            if (all < 32) continue;
            c++; if (E < 0 || had >= 0.85f * all) continue;
            // two frames on it can't be more alike than one frame on. If it is, then T rows on is the next one
            float then; int64_t F = vf_link(d, &s, x, whole - 3 * R, 6 * R + 1, &then, &all, NULL); if (F < 0) F = vf_link(d, &s, x, -whole - 3 * R, 6 * R + 1, &then, &all, NULL);
            if (F == -1 || had < 1.15f * then + 1) far[is++] = E;
        }
        if (c < 4 || is * 4 < c * 3) continue;
        // are they all as far apart, or some of them as far as others? But for some rows, by which the picture moves
        #define VF_AS(a) (llabs(far[j] - (a)) <= 2 * (int64_t)R)
        for (int i = 0; i < is; i++) { int m = 0; for (int j = 0; j < is; j++) m += VF_AS(far[i]); if (m > one) one = m, as = i; }
        const int64_t a = far[as]; int64_t b = a; for (int i = 0; i < is; i++) { int m = 0; for (int j = 0; j < is; j++) m += VF_AS(far[i]) && !VF_AS(a); if (m > two) two = m, b = far[i]; }
        #undef VF_AS
        if (two < 2) two = 0, b = a;
        if (one < 3 || (one + two) * 4 < c * 3) continue;
        const int near_ = (int)(((a < b ? a : b) + R / 2) / R), more = (int)(((a < b ? b : a) + R / 2) / R) - near_; if (near_ < 56) continue;
        VF_SAY(" or %d and %d rows, as the picture comes again after those;", near_, near_ + more);
        *shift = more; free(edge); return near_;
    }
    free(edge);
    return T;
}
// Frames whose first rows are unlike the ones above them, T rows apart (or T + shift). u: how unlike each row is. inner: rows where none begins; those that were taken are added. *apart: how far apart they usually have to be, or -1 for any. Then
// what they are, or 0 if no such rows stand out
static int vf_chain(const VfData *d, int bits, int dx, int T, int shift, int64_t N, const float *u, uint8_t *inner, int *apart, VFound *v) {
    const int R = d->R, wide = d->wide; const int64_t n = d->n;
    const int want = *apart; *apart = 0;
    // a chain of rows that begin a frame: unlike the one above, and those after them aren't
    int G = 4 + 24000 / R; if (G > T / 6) G = T / 6;
    float *const top = got(malloc((size_t)N * sizeof *top)), *const sum = got(malloc((size_t)N * sizeof *sum)); int *const next = got(malloc((size_t)N * sizeof *next));
    #define VF_U(j) ((j) < 0 || (j) >= N ? 0 : u[j])
    VfMost low[2], high[2]; const int ways = shift ? 2 : 1;  // the next one may be up to G rows nearer or farther than T, or than T and what sometimes lies between them, for 0.02 each
    for (int w = 0; w < ways; w++) low[w] = vf_most(G + 2), high[w] = vf_most(G + 2);
    for (int64_t j = N - 1; j >= 0; j--) {
        top[j] = j < 1 || j + 5 > N || inner[j] ? 0 : u[j] + u[j + 1] - u[j + 2] - u[j + 3];      // (there is nothing above the first row, nor after the last)
        if (j + T - G > N) top[j] -= 1;
        double b = 0; int64_t is = 0;
        for (int w = 0; w < ways; w++) {
            const int64_t k = j + T + w * shift; VfMost *const l = &low[w], *const h = &high[w];
            if (k - G < N) vf_put(l, k - G, sum[k - G] + 0.02 * (double)(k - G), k + 1);
            if (k < N) vf_put(h, k, sum[k] - 0.02 * (double)k, k + G + 1);
            if (k < N) { const double z = h->is[h->from % h->size] + 0.02 * (double)k; if (!w || z > b) b = z, is = h->at[h->from % h->size]; }
            if (k - G < N) { const double z = l->is[l->from % l->size] - 0.02 * (double)k; if (z >= b) b = z, is = l->at[l->from % l->size]; }
        }
        if (b <= 0) b = 0, is = 0;
        sum[j] = top[j] + (float)b; next[j] = (int)is;
    }
    for (int w = 0; w < ways; w++) free(low[w].at), free(low[w].is), free(high[w].at), free(high[w].is);
    int64_t first = 0;
    for (int64_t j = 0; j < N && j < T + shift + G; j++) if (sum[j] > sum[first]) first = j;
    {                                                    // edges within the picture may be stronger than those of the frame. If the data can begin with a frame, they do
        int64_t early = 0;
        for (int64_t j = 0; j < N && j <= 3 + 12000 / R && j < T / 4; j++) if (sum[j] > sum[early]) early = j;
        // two chains that meet are one from there on, so what the early one has before counts
        float own = 0; int64_t a = early, b = first; int c = 0, all = 1;
        for (int64_t j = first; next[j]; j = next[j]) all++;
        do { if (b >= 0 && b < a) b = next[b] ? next[b] : -1; else { own += top[a]; c++; a = next[a]; } } while (a && a != b);
        if ((a || c + 1 >= all) && own * (float)all > 0.3f * sum[first] * (float)c && own > 1.9f * (float)c) first = early;      // (between black bars, frames have no edges. Then only the header is unlike what follows it)
    }
    {                                                    // the first one may be a row like others, which only leads to those that aren't. What lies before them is looked at later
        int c = 0; float all = 0; for (int64_t j = next[first]; j; j = next[j]) all += top[j], c++;
        if (c > 1 && top[first] * (float)c < 0.4f * all) first = next[first];
    }
    int64_t *const near = got(malloc((size_t)(N / (T - G) + 4) * sizeof *near)), *at = NULL; int m = 0, least = T;
    for (int64_t j = first; ; j = next[j]) { near[m++] = j; if (!next[j]) break; }
    VF_SAY(" %d frames from row %lld, %.1f each;", m, (long long)first, sum[first] / (float)m);
    for (int i = 0; i < m; i++) for (int64_t j = near[i] - 2; j <= near[i] + 2; j++) if (j >= 0) inner[j] = 1;
    int ok = 0, even = 0;                                    // even: rows that don't begin a frame are hardly always as far apart
    for (int i = 0; i + 1 < m; i++) { int c = 0; for (int j = 0; j + 1 < m && j < 64; j++) c += llabs(near[j + 1] - near[j] - near[i + 1] + near[i]) <= 1; if (i < 8 && c > even) even = c; }
    const int evenly = even * 4 >= ((m < 65 ? m : 65) - 1) * 3;
    if (m >= 2 && (evenly || want < 0) && sum[first] > (m > 4 && evenly ? 1.1f : 1.7f) * (float)m) {      // at least 2.2 for most frames, and 1.4 in fog
        // the usual distance of those that are close together. The first one and the last one are less certain: above a frame that begins the data there is nothing, so something within it may have been taken
        int *const gap = got(malloc((size_t)m * sizeof *gap)); const int sides = m > 5; int gaps = 0;
        for (int i = sides; i + 1 < m - sides; i++) gap[gaps++] = (int)(near[i + 1] - near[i]);
        qsort(gap, (size_t)gaps, sizeof *gap, vf_order); least = gap[gaps / 5];
        free(gap); if (want > 0 && abs(least - want) > 1) goto none;
        if (m > 2) *apart = least;
        // how many rows a frame has: where rows are again unlike those above, at the same distance in all frames
        int V = 0; float had = -1e9f;
        for (int h = least - G > 32 ? least - G : 32; h <= least + 1; h++) {
            float s = 0;
            for (int i = 0; i < m; i++) { float b = -1e9f; for (int64_t j = near[i] + h - 1; j <= near[i] + h + 1; j++) { const float e = VF_U(j) + VF_U(j + 1) - VF_U(j - 1) - VF_U(j - 2); if (e > b) b = e; } if (near[i] + h < N) s += b; }
            if (s > had) had = s, V = h;
        }
        VF_SAY(" %d rows, %.1f each;", V, had / (float)m);
        if (had < (float)m) goto none;                       // nothing ends there. (Frames had at least 2.1)
        // which rows are alike in pairs, and where within a frame are rows unlike those above?
        float *const pairs = got(calloc((size_t)V + 1, sizeof *pairs)), *const edge = got(calloc((size_t)V + 1, sizeof *edge)), *const busy = got(calloc((size_t)V + 1, sizeof *busy));
        for (int i = 0; i < m && i < 32; i++) for (int j = 0; j < V; j++) {
            const int64_t r = near[i] + j, p = r * R; if (r + 1 >= N) break;
            edge[j] += VF_U(r) + VF_U(r + 1) - VF_U(r - 1) - VF_U(r + 2);
            if (dx != wide) continue;
            uint32_t a = 0, b = 0; vf_near(d, p, &a, &b);
            pairs[j] += log2f((float)(a + 64) / (float)(b + 64)); busy[j] += (float)a;
        }
        int whole = VF_ALONE, H = V, turn = 0;               // turn: thirds of a frame between the row that was found and the one that begins it
        if (dx == wide) {
            float third[3] = {0}, act[3] = {0}, all = 0, inner[3] = {0};
            for (int j = 0; j < V; j++) third[j * 3 / V] += pairs[j] * 3 / (float)V, act[j * 3 / V] += busy[j] * 3 / (float)V;
            for (int j = 2; j < V - 2; j++) all += fabsf(edge[j]) / (float)V;
            for (int t = 1; t < 3; t++) for (int j = V * t / 3 - 3; j <= V * t / 3 + 3; j++) if (edge[j] > inner[t]) inner[t] = edge[j];
            const float f = (float)(m < 32 ? m : 32);
            VF_SAY(" thirds: pairs %.2f %.2f %.2f, busy %.0f %.0f %.0f, edges %.2f %.2f of %.2f;", third[0] / f, third[1] / f, third[2] / f, act[0] / f, act[1] / f, act[2] / f, inner[1] / f, inner[2] / f, all / f);
            int two = -1;
            for (int t = 0; t < 3; t++) if (third[t] > 0.3f * f && third[(t + 1) % 3] < 0.1f * f && third[(t + 2) % 3] < 0.1f * f) two = t;
            if (two >= 0) whole = VF_PAIRS, turn = (two + 1) % 3, H = (2 * V + 1) / 3;
            else if (inner[1] > 4 * all && inner[2] > 4 * all) {
                whole = VF_THREE; H = V / 3;
                int top_ = 0; for (int t = 1; t < 3; t++) if (act[t] > act[top_]) top_ = t;
                if (act[top_] > 1.5f * act[(top_ + 1) % 3] && act[top_] > 1.5f * act[(top_ + 2) % 3]) turn = top_;
                else { const int64_t r = (near[0] + 2) % least - 2; turn = r >= 2 * H ? 1 : r >= H ? 2 : 0; }        // no plane is much busier than others, so frames begin where the first whole one does. (The first one that was found may not be the first)
            }
        }
        const VfHalf q = {R, wide, 0, whole};
        // where the first plane ends
        int c = 0; const int64_t third = whole == VF_ALONE ? 0 : whole == VF_PAIRS ? H / 2 : H;
        const int64_t back = turn ? (3 - turn) * third : 0;      // (what lies between frames isn't between their planes)
        for (int i = 0; i < m; i++) {
            int64_t b = back;
            if (whole == VF_PAIRS) {                     // some by their first row, and others by that of their colors
                float p[3] = {0}; int two = -1;
                for (int j = 0; j < 3 * third && near[i] + j < N; j += 1 + (int)third / 24) p[j / third] += vf_pairs_in(d, (near[i] + j) * R);
                for (int t = 0; t < 3; t++) if (p[t] > 0 && p[t] > 2 * p[(t + 1) % 3] && p[t] > 2 * p[(t + 2) % 3]) two = t;
                if (two >= 0) b = two == 2 ? 0 : (2 - two) * third;
            }
            const int64_t e = near[i] - b + H; if (e - H >= -4 && e <= N + 4) near[c++] = e * R;
        }
        free(pairs); free(edge); free(busy);
        if (c >= 2 && H >= 20) {
            m = vf_place(d, q, H - 3 > 16 ? H - 3 : 16, H + 3, &H, near, c, &at);
            int kind = whole == VF_THREE ? VK_444 : whole == VF_PAIRS ? VK_NV12 : dx == 3 * wide ? VK_BGR : dx == 4 * wide ? VK_BGRA : VK_GRAY;
            if (kind == VK_BGRA) kind = vf_four(d, at, m, H);
            vf_lay(v, kind, R, wide, H, bits); v->from = at; v->frames = m;
            VF_SAY(" -> %s, %d x %d, %d frames", v->kind, v->h.p[0].W, H, m);
            ok = m >= 2 && v->bytes * m >= n / 2;      // this kind is easier to mistake, so it has to be most of the data
            if (!ok) free(at), v->from = NULL;
        }
    }
none:
    free(top); free(sum); free(next); free(near);
    return ok;
}

static int vf_whole(const uint8_t *in, int64_t n, int R, int bits, int dx, int *tried, int64_t *again, VFound *v) {
    const int wide = bits ? 2 : 1;
    VfData d = {in, n, R, wide, dx, bits ? bits - 8 : 0};
    if (n / R < 100 || R < 64 * wide) return 0;
    for (const int *t = tried; *t; t++) for (int by = 1; by < 5; by++) if (abs(*t * by - R) <= 8 * wide) return 0;      // (some rows of a length that was no good aren't better)
    R = d.R = vf_exactly(&d, R);
    if (R & 3) { const int q = vf_exact(&d, R, n / 4, 48, NULL); if (!(q & 3)) R = d.R = q; }
    for (; *tried; tried++) if (*tried == R) return 0;
    tried[0] = R; tried[1] = 0;
    VF_SAY("\n   whole rows of %d (%d bits, %d apart):", R, bits, dx);
    int64_t N = n / R; int shift, T = vf_again(&d, (int)(N < VF_SEEN ? N : VF_SEEN), &shift);
    if (!T) {
        float *const u = got(calloc((size_t)N + 8, sizeof *u)), *const top = got(malloc((size_t)N * sizeof *top));
        for (int64_t j = 0; j < N && j < 12004; j++) u[j] = vf_unlike(&d, j * R);
        for (int64_t j = 0; j < N; j++) top[j] = u[j] + u[j + 1] - u[j + 2] - u[j + 3];
        T = vf_edges(top, N, R, &shift); free(u);
        for (int had = 0; T && !shift && T != had; ) had = T, T = vf_parted(&d, T, &shift, top, N < 12004 ? N : 12004);
        free(top);
        if (!T) return 0;
    }
    for (int by = 3; by > 1; by--) if (R % (by * dx) == 0 && R / by >= 64 * wide && vf_nearer(&d, R / by)) { R = d.R = R / by; T *= by; shift *= by; N = n / R; VF_SAY(" or rather rows of %d;", R); break; }
    if (T / 16 > R / dx) return 0;                           // three planes, and much between them, and still no frame is so narrow
    if (!*again) *again = (int64_t)T * R;
    float *const u = got(calloc((size_t)N + 8, sizeof *u)); uint8_t *const inner = got(calloc((size_t)N + 8, 1)); int ok = 0, apart = -1;
    for (int64_t j = 0; j < N; j++) u[j] = vf_unlike(&d, j * R);
    // The edge of something within the picture, such as a logo, may be stronger than the one where a frame begins. If no frames fit there, those rows are left out, and the next chain has its turn. That thing is in the same place of
    // all frames, so these are as far apart, and most of them evenly. (Else rows of hexadecimal digits looked like 2,766 small frames)
    for (int turn = 0; turn < 2 && !ok && apart; turn++) ok = vf_chain(&d, bits, dx, T, shift, N, u, inner, &apart, v);
    free(u); free(inner);
    return ok;
}

// Which of the bytes 1 to 4 back are far more alike than bytes anywhere, as those of pictures are? One bit for each. Takes some microseconds, and refuses most other data. bits: as vf_wide()
// says, or 0 if they can't have more than 8. If samples have two bytes, they are compared as such, since the low ones alone start afresh at every 256
static int vf_smooth(const uint8_t *in, int64_t n, int wider, int *best, int *bits) {
    enum { SPOTS = 96, LONG = 64 };
    int v[5][SPOTS], is = 0; uint64_t at = 0;
    const int wide = (*bits = wider ? vf_wide(in, n) : 0) ? 2 : 1, sh = *bits - 8;
    for (int k = 0; k < SPOTS; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + 4 + (int64_t)((unsigned __int128)at * (uint64_t)(n - LONG - 8) >> 64), *const q = in + 4 + (int64_t)((unsigned __int128)(at * 0x5851F42D4C957F2Du) * (uint64_t)(n - LONG - 8) >> 64);
        for (int d = 0; d < 5; d += wide) {
            const uint8_t *restrict r = d ? p - d : q; int s = 0;
            if (wide == 1) for (int i = 0; i < LONG; i++) s += abs(p[i] - r[i]);
            else for (int odd = 0; odd < 2; odd++) {       // they begin at even places or at odd ones
                int t = 0; for (int i = odd; i < LONG; i += 2) { const int e = abs((p[i] | p[i + 1] << 8) - (r[i] | r[i + 1] << 8)) >> sh; t += 2 * (e < 255 ? e : 255); }
                if (!odd || t < s) s = t;
            }
            v[d][k] = s;
        }
    }
    for (int d = 0; d < 5; d += wide) qsort(v[d], SPOTS, sizeof(int), vf_order);
    *best = wide;
    for (int d = 2 * wide; d < 5; d += wide) if (v[d][SPOTS / 2] < v[*best][SPOTS / 2]) *best = d;
    for (int d = wide; d < 5; d += wide) if (v[d][SPOTS / 2] < 16 * LONG && v[d][SPOTS / 2] * 2 < v[0][SPOTS * 3 / 4]) is |= 1 << (d - 1);
    return is;
}
typedef struct { int lag[4], k, dx, bits; int64_t again; } VfSeen;       // what the first look saw: the likeliest lengths of rows, which byte before it one is most like, the bits of samples of two, and after how many bytes the picture seems to come again, or 0
static int vf_first(const uint8_t *in, int64_t n, int wider, int rows, VFound *v, VfSeen *seen) {        // rows: how many bytes they have, with four samples of other kinds between two of the same, or 0 if that has to be found
    *seen = (VfSeen){0};
    if (n < VF_SMALLEST) return 0;
    int dx, bits; const int smooth = vf_smooth(in, n, wider, &dx, &bits);
    VF_SAY("smooth %d, best %d", smooth, dx);
    if (rows) { int whole[8] = {0}; *seen = (VfSeen){.lag = {rows}, .k = 1, .dx = 4, .bits = 0}; return vf_whole(in, n, rows, 0, 4, whole, &seen->again, v); }
    if (!smooth) return 0;
    const int root = (int)(2.2 * sqrt((double)n)) + 64;      // a frame isn't much wider than high, and there are two at least
    int lag[4]; float had[4]; const int far = root < VF_FAR ? root : VF_FAR; int k = vf_rows(in, n, far, 128, 1, lag, had, 4);
    for (int i = 0; i < k; i++) VF_SAY(" %d:%.3f", lag[i], had[i]);
    if (!k || had[0] > 0.65f) return 0;
    *seen = (VfSeen){.k = k, .dx = dx, .bits = bits}; memcpy(seen->lag, lag, sizeof lag);
    while (had[k - 1] > 3 * (had[0] + 0.02f)) k--;           // rows were at most 1.8 times as unlike as the best
    int tried[8] = {0}, both[8] = {0}, whole[8] = {0};
    if (smooth & (bits ? 2 : 1)) {
        int later = 0;
        for (int i = 0; i < k; i++) if (vf_halves(in, n, lag[i], bits, 0, tried, &later, v) || (n >= VF_SMALL_WHOLE && vf_halves(in, n, lag[i], bits, 1, both, &later, v))) goto halves;
        if (later && vf_halves_at((VfData){in, n, later, bits ? 2 : 1, bits ? 2 : 1, bits ? bits - 8 : 0}, bits, 0, &later, v)) goto halves;
    }
    if (n < VF_SMALL_WHOLE || (bits ? !(smooth & 2) : dx == 2 && !(smooth & 9))) return 0;
    if (dx == 2) dx = smooth & 1 ? 1 : 4;
    for (int i = 0; i < k; i++) if (vf_whole(in, n, lag[i], bits, bits ? 2 : dx, whole, &seen->again, v)) return 1;
    return 0;
halves:
    return 1;
}

static int vf_order_is(const int64_t *from, int frames, int64_t bytes, int64_t n) {      // do they lie within the data, one after the other?
    int64_t end = 0;
    for (int i = 0; i < frames; i++) { if (from[i] < end || from[i] + bytes > n) return 0; end = from[i] + bytes; }
    return 1;
}
// Frames that are equally far apart lie on one grid. Where the edges of a picture are weak, some may have been taken for a few samples off, and then the last one doesn't fit in. What is always the
// same between frames tells where the grid is, or if there is nothing between them, the edges of all of them do
static void vf_grid(const VfData *d, VFound *v) {
    enum { SOME = 32 };
    const int m = v->frames, by = d->wide, H = v->h.p[0].H; const int64_t S = v->bytes, n = d->n, *const x = v->from; int64_t D = 0; int many = 0;
    if (m < 3) return;
    for (int i = 0; i + 1 < m && i < 256; i++) { const int64_t g = x[i + 1] - x[i]; int c = 0; for (int j = 0; j + 1 < m && j < 256; j++) c += x[j + 1] - x[j] == g; if (c > many) many = c, D = g; }
    const int64_t gap = D - S; const int all = m - 1 < 256 ? m - 1 : 256;
    if (gap < 0 || gap > VF_GAP || many < 2 || many * 2 < all) return;
    int64_t lo = 0, hi = 0; int off = 0;
    for (int i = 1; i < m; i++) { const int64_t a = x[i] - x[0], r = a - (a + D / 2) / D * D; if (r < lo) lo = r; if (r > hi) hi = r; off += r != 0; }
    const int64_t reach = 32 * d->dx; if (hi - lo > 4 * reach) return;
    const int64_t last = (x[m - 1] - x[0] + D / 2) / D; int64_t begin = x[0]; double usual = 0, foreign = 0;
    #define VF_NTH(k) ((k) * (last < SOME ? 1 : last / SOME))      // some of them
    const int some = last < SOME ? (int)last : SOME;
    for (int i = 0; i < m && i < SOME; i++) { const int64_t p = x[m <= SOME ? i : (int)((int64_t)i * (m - 1) / (SOME - 1))]; const double each = 1. / (m < SOME ? m : SOME); usual += vf_check(d, v->q, p, H) * each; foreign += vf_foreign(d, v->q, p, S) * each; }
    int same = 1;                                        // is always the same between them?
    for (int k = 1; k < some && same && gap; k++) same = x[0] + VF_NTH(k) * D + S + gap <= n && !memcmp(d->in + x[0] + S, d->in + x[0] + VF_NTH(k) * D + S, (size_t)gap);
    if (off || last > m - 1 || !same) {
        double best = 0; int64_t is = -1;
        for (int64_t o = x[0] + lo - (gap ? reach : 0) / by * by; o <= x[0] + hi + (gap ? reach : 0); o += by) {
            if (o < 0 || o + last * D + S > n) continue;
            double g = 0, h = 0;
            if (gap) {
                same = 1;
                for (int k = 1; k < some && same; k++) same = !memcmp(d->in + o + S, d->in + o + VF_NTH(k) * D + S, (size_t)gap);
                if (!same) continue;
            }
            for (int k = 0; k <= some; k++) g += vf_foreign(d, v->q, o + VF_NTH(k) * D, S) / (double)(some + 1);
            if (g > foreign || (is >= 0 && g >= best)) continue;        // so less of what lies between frames gets into them than now, or as little
            for (int k = 0; k <= some; k++) h += vf_check(d, v->q, o + VF_NTH(k) * D, H) / (some + 1);
            if (h >= (gap ? 0.25 : 0.8) * usual) best = g, is = o;
        }
        if (is < 0 && (off || last > m - 1)) return;
        if (is >= 0) begin = is;
    }
    int64_t first = 0, end = last;
    // are there more at either end?
    while (begin + (first - 1) * D >= 0 && vf_check(d, v->q, begin + (first - 1) * D, H) > 0.25 * usual && (!gap || !memcmp(d->in + begin + S, d->in + begin + (first - 1) * D + S, (size_t)gap))) first--;
    while (begin + (end + 1) * D + S <= n && vf_check(d, v->q, begin + (end + 1) * D, H) > 0.25 * usual && (!gap || !memcmp(d->in + begin + S, d->in + begin + end * D + S, (size_t)gap))) end++;
    #undef VF_NTH
    if (!off && begin == x[0] && !first && end == m - 1) return;
    VF_SAY("\n   one grid: %lld apart from %lld on, %d instead of %d frames, and %d were off it", (long long)D, (long long)(begin + first * D), (int)(end - first + 1), m, off);
    free(v->from); v->from = got(malloc((size_t)(end - first + 1) * sizeof *v->from)); v->frames = (int)(end - first + 1);
    for (int64_t i = first; i <= end; i++) v->from[i - first] = begin + i * D;
}
// Where something of any length lies between frames, there may be the same few bytes before each of them. They tell how far off some are from the others, and where one was missed, as a black one is
enum { VF_BACK = 48, VF_ON = 16, VF_MARK = 4 };
static int64_t vf_mark_at(const VfData *d, int64_t x, const uint8_t *mark) {         // the place of the mark around x, or -1 if it isn't there exactly once
    int64_t is = -1;
    for (int64_t p = x > VF_BACK ? x - VF_BACK : 0; p <= x + VF_ON - VF_MARK && p + VF_MARK <= d->n; p++) if (!memcmp(d->in + p, mark, VF_MARK)) { if (is >= 0) return -1; is = p; }
    return is;
}
static void vf_mark(const VfData *d, VFound *v) {
    enum { SOME = 32 };
    const int m = v->frames, by = d->wide, some = m < SOME ? m : SOME, H = v->h.p[0].H; const int64_t S = v->bytes, n = d->n; int64_t *const x = v->from; const uint8_t *mark = NULL; int most = 0;
    #define VF_NTH(k) (m <= SOME ? (k) : (int)((int64_t)(k) * (m - 1) / (SOME - 1)))
    if (m < 4) return;
    for (int a = 0; a < 2; a++) for (int o = VF_ON - VF_MARK; o >= -VF_BACK; o--) {
        const int64_t p = x[a * m / 2] + o; if (p < 0 || p + VF_MARK > n) continue;
        const uint8_t *const b = d->in + p; int c = 0;
        if ((b[0] == b[1]) + (b[0] == b[2]) + (b[0] == b[3]) + (b[1] == b[2]) + (b[1] == b[3]) + (b[2] == b[3]) > 1) continue;         // three values at least
        for (int k = 0; k < some && c + some - k > most; k++) c += vf_mark_at(d, x[VF_NTH(k)], b) >= 0;
        if (c > most) most = c, mark = b;
    }
    const int few = most * 8 < some * 7;                     // then the others have to be found by it, all of them
    if (few ? most * 4 < some || most < 3 : most < 4) return;
    // what is always the same goes on for `same` bytes, and frames begin some bytes after the mark
    int64_t *const at = got(malloc((size_t)m * sizeof *at)); int64_t lo = INT64_MAX, hi = 0, one = -1; int same = VF_MARK;
    for (int i = 0; i < m; i++) { at[i] = vf_mark_at(d, x[i], mark); if (at[i] < 0) continue; if (one < 0) one = at[i]; if (x[i] - at[i] < lo) lo = x[i] - at[i]; if (x[i] - at[i] > hi) hi = x[i] - at[i]; }
    for (int ok = 1; ok && same < VF_BACK + VF_ON; same += ok) for (int i = 0; i < m && ok; i++) ok = at[i] < 0 || (at[i] + same < n && d->in[at[i] + same] == d->in[one + same]);
    int more = 0; for (int ok = 1; ok && more < VF_BACK; more += ok) for (int i = 0; i < m && ok; i++) ok = at[i] < 0 || (at[i] > more && d->in[at[i] - more - 1] == d->in[one - more - 1]);
    for (int i = 0; i < m; i++) at[i] -= at[i] < 0 ? 0 : more;
    one -= more; same += more; lo += more; hi += more;
    // The last byte of sound may be the same before all that were seen, and not before the others. Then the mark begins later
    #define VF_ROOM(i) int j_ = i; while (j_ < m && at[j_] < 0) j_++; const int64_t to_ = (j_ < m ? at[j_] : n), from_ = i && at[(i) - 1] >= 0 ? at[(i) - 1] + S : 0
    if (same > 8) {
        int best = -1, skip = 0;
        for (int o = 0; same - o >= 8; o++) {
            int c = 0, all = 0; const size_t len = same - o < 16 ? (size_t)(same - o) : 16;
            for (int i = 0; i < m && all < 4; i++) if (at[i] < 0) { VF_ROOM(i); all++; c += to_ - from_ >= S && memmem(d->in + from_, (size_t)(to_ - from_), d->in + one + o, len); }
            if (c > best) best = c, skip = o;
            if (c == all) break;
        }
        for (int i = 0; i < m && skip; i++) at[i] += at[i] < 0 ? 0 : skip;
        one += skip; same -= skip; lo -= skip; hi -= skip;
    }
    #undef VF_ROOM
    // of the places around it, the one where nothing foreign is in the frames. The edges have to fit there, too. A mark that isn't at the same place in each of them isn't a part of the picture, so frames begin after it
    int64_t is = lo, least = INT64_MAX; double g[2] = {0}; const int64_t c0 = lo - 16 * d->dx, c1 = hi + 16 * d->dx;
    if (vf_even(v) && x[1] - x[0] - S == same) is = same;
    else for (int64_t c = lo < hi && c0 < same && c1 >= same ? same : c0; c <= c1; c += by) {
        int64_t all = 0; int fit = 1;
        for (int i = 0; i < m && fit; i++) fit = at[i] < 0 || (at[i] + c >= 0 && at[i] + c + S <= n);
        if (!fit) continue;
        for (int k = 0; k < some; k++) { const int64_t p = at[VF_NTH(k)]; if (p >= 0) all += vf_foreign(d, v->q, p + c, S); }
        if (all < least) least = all, is = c;
    }
    for (int k = 0; k < some && (hi > lo || is != lo); k++) { const int64_t p = at[VF_NTH(k)]; if (p >= 0) g[0] += vf_check(d, v->q, x[VF_NTH(k)], H), g[1] += vf_check(d, v->q, p + is, H); }
    VF_SAY("\n     %lld after the mark, and not %lld to %lld: fits %.0f instead of %.0f", (long long)is, (long long)lo, (long long)hi, g[1] / some, g[0] / some);
    if (g[1] < 0.25 * g[0] || (few && same < 6)) { free(at); return; }
    // all of them there, and those that were missed
    const int64_t most_ = n / S + 1; int64_t *const to = got(malloc((size_t)(most_ + 1) * sizeof *to)), end = 0; int c = 0, alone = 0; const int64_t len = same < 16 ? same : 16;
    for (int i = 0; i <= m; i++) {
        if (i < m && at[i] < 0 && len >= 6) {                // is there one between the frames beside it? Then that is where it is
            int j = i; while (j < m && at[j] < 0) j++;
            const int64_t to_ = (j < m ? at[j] + is : n) - S - is + len, from = end - is > 0 ? end - is : 0; const uint8_t *const q = to_ - from >= len ? memmem(d->in + from, (size_t)(to_ - from), d->in + one, (size_t)len) : NULL;
            if (q && q - d->in + is >= 0) continue;
            alone++;
        }
        const int64_t next = i == m ? n : at[i] >= 0 ? at[i] + is : x[i];
        if (i < m && (next < end || next + S > n)) continue;
        for (int64_t p = end; len >= 6 && next - p >= S; ) {
            const uint8_t *const q = memmem(d->in + p, (size_t)(next - S - is - p + len > 0 ? next - S - is - p + len : 0), d->in + one, (size_t)len);
            if (!q || c >= most_) break;
            const int64_t y = q - d->in + is;
            if (y < end) { p = q - d->in + 1; continue; }
            to[c++] = y; p = end = y + S;
        }
        if (i < m && c < most_) to[c++] = next, end = next + S;
    }
    #undef VF_NTH
    int off = c != m; for (int i = 0; i < m && !off; i++) off = to[i] != x[i];
    if (few && (alone || c < m)) off = 0;
    if (off && c >= m) {
        VF_SAY("\n   a mark of %d bytes, %lld before frames: %d instead of %d;", same, (long long)is, c, m); for (int i = 0; i < m && c == m; i++) if (to[i] != x[i]) VF_SAY(" %d: %+lld", i, (long long)(to[i] - x[i]));
        free(v->from); v->from = to; v->frames = c;
    } else free(to);
    free(at);
}
// Samples of two bytes use only some of their bits, and what lies between frames, sound or a mark, doesn't keep to that. So wherever a sample has more bits than those in the middle of the frames,
// there is no frame, and one that was taken for some samples off is moved. If it doesn't fit in anywhere, it's left out, but not for a bright spot that no other frame has
static uint32_t vf_any(const uint8_t *p, int64_t n) { uint32_t any = 0; for (int64_t i = 0; i + 1 < n; i += 2) { uint16_t v; memcpy(&v, p + i, 2); any |= v; } return any; }
static void vf_range(const VfData *d, VFound *v) {
    const int64_t S = v->bytes, n = d->n; int64_t *const x = v->from; const int m = v->frames; uint32_t any = 0; int moved = 0, c = 0;
    for (int i = 0; i < m; i++) any |= vf_any(d->in + x[i] + S / 4 / 2 * 2, S / 2);
    const int most = (1 << ilog2u(any)) - 1;
    for (int i = 0; i < m; i++) {
        const int64_t least = c ? x[c - 1] + S : 0; int64_t at = x[i];
        const uint32_t its = vf_any(d->in + at, S);
        if (its > (uint32_t)most) {
            const int64_t middle = at + S / 2 / 2 * 2, end = i + 1 < m ? x[i + 1] + S / 2 : n; int64_t lo = middle, hi = middle;
            #define VF_AT(p) ((int)(d->in[p] | d->in[(p) + 1] << 8))
            while (lo - 2 >= least && lo > middle - S && VF_AT(lo - 2) <= most) lo -= 2;    // a frame may lie from there on
            while (hi + 2 <= end && hi < middle + S && VF_AT(hi) <= most) hi += 2;          // and has to end there
            #undef VF_AT
            moved++;
            if (hi - lo >= S) at = at < lo ? lo : at + S > hi ? hi - S : at;
            else if (its >> 14) continue;                // more bits than video.h can pack
        }
        if (at >= least) x[c++] = at;
    }
    if (moved) VF_SAY("\n     %d of %d frames had samples of more than %d bits; %d are left", moved, m, ilog2u((uint32_t)most), c);
    v->frames = c;
}
// Rows of the first plane, and then as many of both colors in turn? Returns how many of the first plane, or 0. (They were taken for frames of one plane, or as if there were half as many rows of colors)
static int vf_two_halves(const VfData *d, VFound *v) {
    enum { PARTS = 6, ROWS = 12 };
    const int R = d->R, m = v->frames; const int64_t D = v->from[1] - v->from[0], S = vf_even(v) ? D : v->bytes, V = S / R; float p[PARTS] = {0};
    if (V % 2 || V < 80 || S - V * R > VF_GAP || R / d->wide % 2) return 0;
    for (int f = 0; f < 6 && f < m; f++) for (int k = 0; k < PARTS; k++) for (int j = 0; j < ROWS; j++) p[k] += vf_pairs_in(d, v->from[m <= 6 ? f : (int)((int64_t)f * (m - 1) / 5)] + (k * V + (2 * j + 1) * V / (2 * ROWS)) / PARTS * R);
    VF_SAY(" pairs: %.1f %.1f %.1f, %.1f %.1f %.1f;", p[0], p[1], p[2], p[3], p[4], p[5]);
    for (int way = 0; way < 2; way++) {                      // or do these begin with the colors?
        const float *const a = way ? p + 3 : p, *const b = way ? p : p + 3; float least = b[0], most = a[0];
        for (int k = 1; k < 3; k++) { if (a[k] > most) most = a[k]; if (b[k] < least) least = b[k]; }
        if (least < 0.3f * ROWS * (float)(m < 6 ? m : 6) || most > 0.35f * least) continue;
        int64_t by = way ? -(V / 2) * R : 0;
        if (v->from[0] + by < 0) by = v->from[0] + by > -VF_GAP ? -v->from[0] : V / 2 * R;
        for (int i = 0; i < m; i++) v->from[i] += by;
        return (int)(V / 2);
    }
    return 0;
}
// Frames are nearly where they should be: where exactly? 0 if they can't all be there
// Do many frames share their distance to the next one with others? If not, and no frame is like the next either, these are parts of something else, like tables with rows as long. Some may do so by
// chance, since distances are whole rows, but then there are nearly as many different ones as frames
static int vf_gaps_agree(const VFound *v) {
    enum { MANY = 16, SEEN = 64 };
    const int m = v->frames - 1 < SEEN ? v->frames - 1 : SEEN; int same = 0, kinds = 0;
    for (int i = 0; i < m; i++) {
        int is = 0, new = 1; for (int j = 0; j < m; j++) if (j != i && llabs(v->from[i + 1] - v->from[i] - v->from[j + 1] + v->from[j]) <= VF_MARK) { is = 1; if (j < i) new = 0; }
        same += is; kinds += new;
    }
    return m < MANY || (same * 4 >= m && kinds * 3 <= m * 2);
}
static float vf_usual(const VfData *d, const VfSpots *s, int64_t x, int64_t D) {      // how unlike a frame is what lies about as far off
    float is = 0; for (int k = 1; k <= 8; k++) is += vf_apart(d, s, x, D + (k & 1 ? 1 : -1) * (int64_t)(k * k * 7 * d->wide + (k > 4 ? k * d->R : 0))) / 8;
    return is;
}
// Where a frame isn't as far from the next one as what is seen in both, one of them is in the wrong place. It's the one that disagrees with the others
static int vf_straighten(const VfData *d, VFound *v) {     // returns how many it has moved
    enum { MOST = 16 };
    const int m = v->frames, R = d->R; const int64_t S = v->bytes, n = d->n, room = n - m * S; int64_t reach = S / 4 < 1 << 18 ? S / 4 : 1 << 18; int moved = 0;
    if (room < reach) reach = room;
    if (m < 4 || reach < 2 * R) return 0;
    int64_t *const r = got(malloc((size_t)m * 2 * sizeof *r)), *const x = r + m; VfSpots s; float *const is = got(malloc((size_t)m * 2 * sizeof *is)), *const order = is + m, middle; int c = 0;
    memcpy(x, v->from, (size_t)m * sizeof *x);
    for (int j = 1; j < m; j++) {                        // how unlike each is the next one, of what is usual? Those that are much more so than most need a closer look
        const int64_t D = x[j] - x[j - 1]; vf_spots(d, x[j - 1], S, &s); const float had = vf_apart(d, &s, x[j - 1], D), usual = vf_usual(d, &s, x[j - 1], D);
        is[j] = s.n < VF_SPOTS / 2 || usual < 32 || usual > 1e8f ? -1 : had / usual; if (is[j] >= 0) order[c++] = is[j];
    }
    VF_SAY("\n   likeness:"); for (int j = 1; j < m && j < 40; j++) VF_SAY(" %.2f", is[j]);
    if (c < 3) goto out;
    qsort(order, (size_t)c, sizeof *order, vf_floats); middle = order[c / 2]; if (order[c - 1] < 0.4f || (order[c - 1] < VF_LIKE && order[c - 1] < 1.2f * middle)) goto out;
    c = 0; for (int j = 1; j < m; j++) c += is[j] >= VF_LIKE || (is[j] >= 0.4f && is[j] >= 1.2f * middle);
    if (c > MOST) goto out;                              // too many to look for
    for (int i = 0, j; i < m; i = j) {
        r[i] = 0;
        for (j = i + 1; j < m; j++) {                    // as far as each is like the next one
            int64_t D = x[j] - x[j - 1]; if (is[j] < 0) break;
            if (is[j] >= VF_LIKE || (is[j] >= 0.4f && is[j] >= 1.2f * middle)) {
                float had, usual;
                vf_spots(d, x[j - 1], S, &s); const int all = s.n; s.n = VF_SPOTS / 2; const int64_t E = vf_link(d, &s, x[j - 1], S, reach, &had, &usual, NULL); s.n = all;
                const float at = E < 0 ? 9 : vf_apart(d, &s, x[j - 1], E) / vf_usual(d, &s, x[j - 1], E);
                if (at < VF_LIKE && at < 0.85f * is[j]) D = E; else if (is[j] >= VF_LIKE) break;
            }
            r[j] = r[j - 1] + D;
        }
        int best = 0, one = i;
        for (int a = i; a < j; a++) { int same = 0; for (int b = i; b < j; b++) same += llabs(x[a] - r[a] - x[b] + r[b]) <= R; if (same > best) best = same, one = a; }
        if (j - i < 4 || best * 3 < (j - i) * 2) continue;
        for (int a = i; a < j; a++) { const int64_t to = r[a] + x[one] - r[one]; if (llabs(x[a] - to) > R && to >= 0 && to + S <= n) { VF_SAY("\n   %d: %+lld, as it's like those beside it;", a, (long long)(to - x[a])); x[a] = to; moved++; } }
    }
    if (moved && vf_order_is(x, m, S, n)) memcpy(v->from, x, (size_t)m * sizeof *x); else moved = 0;
    free(r); free(is);
    return moved;
out:
    free(r); free(is);
    return 0;
}
// Where something that isn't always as long lies between frames: exactly where are they?
static int vf_loose(const VfData *d, VFound *v, int bits) {
    vf_straighten(d, v);
    const VFound was = *v; const size_t size = (size_t)v->frames * sizeof *v->from; int64_t *const x = got(malloc(2 * size)), *const at = x + v->frames; int link, ok = 0;
    memcpy(at, v->from, size);
    for (int tries = 0; tries < 2 && !ok; tries++) {
        if (!tries) vf_tall(d, v, bits);
        else if (v->bytes == was.bytes) break;
        else *v = was, memcpy(v->from, at, size);            // not so tall then
        memcpy(x, v->from, size);
        const double fit = vf_settle(d, v->q, v->h.p[0].H, x, v->frames, VF_REACH, &link); (void)fit;
        ok = vf_order_is(x, v->frames, v->bytes, d->n);
        VF_SAY("\n   settled: %d of %d links, fits %.0f%s;", link, v->frames - 1, fit, ok ? "" : ", but not in order"); for (int i = 0; i < v->frames; i++) if (x[i] != v->from[i]) VF_SAY(" %d: %+lld", i, (long long)(x[i] - v->from[i]));
    }
    if (ok) memcpy(v->from, x, size);
    if (ok && vf_straighten(d, v)) { memcpy(x, v->from, size); vf_settle(d, v->q, v->h.p[0].H, x, v->frames, VF_REACH, &link); if (vf_order_is(x, v->frames, v->bytes, d->n)) memcpy(v->from, x, size); }
    ok = link || vf_gaps_agree(v);
    free(x);
    if (!ok) VF_SAY("\n   but nothing says that these belong together");
    return ok;
}
static double vf_fits(const VfData *d, const VFound *v) {        // how well they fit, as the mean of some
    enum { SOME = 32 };
    double is = 0; const int m = v->frames, some = m < SOME ? m : SOME;
    for (int i = 0; i < some; i++) is += vf_check(d, v->q, v->from[m <= SOME ? i : (int)((int64_t)i * (m - 1) / (SOME - 1))], v->h.p[0].H) / some;
    return is;
}
// Sound may lie between only some of the frames. If most of them are equally far apart, all were taken to be so, and those on the other side of that sound are in the wrong place
static void vf_uneven(const VfData *d, VFound *v, int bits) {
    VFound w = *v; const size_t size = (size_t)v->frames * sizeof *v->from; w.from = got(malloc(size)); memcpy(w.from, v->from, size);
    if (vf_straighten(d, &w) && vf_loose(d, &w, bits) && w.bytes == v->bytes && vf_order_is(w.from, w.frames, w.bytes, d->n)) {
        const double was = vf_fits(d, v), is = vf_fits(d, &w); VF_SAY("\n   not equally far apart: fits %.0f instead of %.0f", is, was);
        if (is > 1.02 * was) { free(v->from); *v = w; return; }
    }
    free(w.from);
}
// Do some frames not look like the next one where that is said to be, though they do like something else that isn't far from it? Sound that comes after every few frames only does that, if it was taken for a part of them.
// Then they are followed from one to the next. Where the distance changes, a frame begins: up to there the data is like that at the one distance, and from there on like that at the other. Returns new places in v
static int64_t vf_turn(const VfData *d, const int64_t *x, int c, const int64_t *far, int64_t S, int *turned, double *gain) {      // by how much later all frames of S bytes begin than at x[]. far: those with less than 0 are left out
    enum { TURNS = 16 };
    const int R = d->R, W = d->wide; const int64_t n = d->n, half = S / 2 / W * W; double *const cost = got(calloc((size_t)(2 * half / W) + 1, sizeof *cost)); int turns = 0;
    for (int i = 1; i + 1 < c && turns < TURNS; i++) {
        const int64_t A = x[i] - x[i - 1], B = x[i + 1] - x[i], end = x[i - 1] + S; if (llabs(A - B) <= R || (far && (far[i] < 0 || far[i + 1] < 0)) || end - half < 0 || x[i] + half + B > n || end + half + A > n || x[i] + half + W > n) continue;
        double a = 0, b = 0; turns++;
        for (int64_t j = 0; j < 2 * half; j += W) {          // how much more it costs if all of them begin that much later
            a += vf_cost(vf_dif(d, end - half + j, end - half + j + A)); b += vf_cost(vf_dif(d, x[i] - half + j, x[i] - half + j + B));
            cost[j / W + 1] += a - b;
        }
    }
    int64_t by = 0, in = 0; double had = 1e30, had_in = 1e30;       // of blank rows any may be the first. Then none of the frames is cut off
    for (int64_t z = 0; z <= 2 * half / W; z++) {            // 0, 1, -1, 2, ...
        const int64_t o = (z & 1 ? 1 : -1) * ((z + 1) / 2) * W, j = (o + half) / W; if (o < -half || o > half) continue;
        if (cost[j] < had) had = cost[j], by = o;
        if (cost[j] < had_in && x[0] + o >= 0 && x[c - 1] + o + S <= n) had_in = cost[j], in = o;
    }
    if (had_in < had + 32. * R / W * turns) by = in;
    *turned = turns; *gain = turns ? (cost[half / W] - cost[(by + half) / W]) / turns : 0;
    free(cost);
    return by;
}
// The frames at x[], and those that are as far from them as others are from each other, at either end. kind: these distances, many: how often each of them is seen, often: the most usual one
static int64_t *vf_ends_too(const VfData *d, int64_t S, const int64_t *x, int c, const int64_t *kind, const int *many, int kinds, int often, int *out) {
    enum { MOST = 16 };
    int64_t early[MOST]; int more = 0, k = 0; VfSpots s;
    for (int64_t at = x[0]; more < MOST; at = early[more++]) {
        int is = -1; float had = 0; vf_spots(d, at, S, &s); const float all = vf_usual(d, &s, at, -kind[often]);
        for (int j = 0; j < kinds; j++) if (many[j] > 1 && at >= kind[j]) { const float e = vf_apart(d, &s, at, -kind[j]); if (is < 0 || e < had) had = e, is = j; }
        if (is < 0) break;
        early[more] = at - kind[had < VF_LIKE * all || at < kind[often] ? is : often];
    }
    int64_t *const to = got(malloc((size_t)(c + more + MOST) * sizeof *to));
    while (more) to[k++] = early[--more];
    for (int i = 0; i < c; i++) to[k++] = x[i];
    for (int late = 0; late < MOST; late++) {
        const int64_t at = to[k - 1]; int is = -1; float had = 0; vf_spots(d, at, S, &s); const float all = vf_usual(d, &s, at, kind[often]);
        for (int j = 0; j < kinds; j++) if (many[j] > 1 && at + kind[j] + S <= d->n) { const float e = vf_apart(d, &s, at, kind[j]); if (is < 0 || e < had) had = e, is = j; }
        if (is < 0) break;
        to[k++] = at + kind[had < VF_LIKE * all || at + kind[often] + S > d->n ? is : often];
    }
    *out = k;
    return to;
}
static int vf_follow(const VfData *d, VFound *v) {
    enum { SEEN = 40, KINDS = 6, TURNS = 16, ASKED = 6, MOST = 24 };
    const int m = v->frames, R = d->R, W = d->wide; const int64_t S = v->bytes, n = d->n, room = n - m * S; int64_t reach = S / 4 < 1 << 18 ? S / 4 : 1 << 18; VfSpots s; int bad[SEEN], bads = 0, found = 0, searches = 0;
    if (room < reach) reach = room;                      // that is all there may be of it
    if (m < 4 || reach < 1024) return 0;
    for (int k = 0, i_ = -1; k < SEEN; k++) {
        const int i = m - 1 <= SEEN ? k : (int)((int64_t)k * (m - 2) / (SEEN - 1)); if (i == i_ || i > m - 2) continue; i_ = i;
        vf_spots(d, v->from[i], S, &s); const int64_t D = v->from[i + 1] - v->from[i]; const float is = vf_apart(d, &s, v->from[i], D), usual = vf_usual(d, &s, v->from[i], D);
        if (s.n < VF_SPOTS / 2 || usual < 32 || usual > 1e8f) continue;
        if (is >= VF_LIKE * usual) bad[bads++] = i;
    }
    if (bads < 2) return 0;
    #define VF_FAR(a, b) (llabs((a) - (b)) % R > R / 24 && R - llabs((a) - (b)) % R > R / 24)      // (what moves up or down is rows off)
    for (int k = 0; k < ASKED && k < bads && (found || k < ASKED / 2); k++) {       // some of them, and only half as closely
        const int i = bads <= ASKED ? bad[k] : bad[k * (bads - 1) / (ASKED - 1)]; float had, all;
        vf_spots(d, v->from[i], S, &s); s.n = VF_SPOTS / 2;
        const int64_t D = vf_link(d, &s, v->from[i], S, reach, &had, &all, NULL); found += D >= 0 && all >= 32 && had < VF_LIKE * all && VF_FAR(D, v->from[i + 1] - v->from[i]);
    }
    if (found < 2) return 0;
    // from the first one on, as far as they go
    const int most = (int)(n / S) + 2; int64_t *const x = got(malloc((size_t)most * 2 * sizeof *x)), *const far = x + most, kind[KINDS]; int many[KINDS] = {0}, kinds = 0, c = 1, sure = 0; x[0] = v->from[0];
    for (; c < most; c++) {
        float had = 0, all = 0; vf_spots(d, x[c - 1], S, &s); int64_t D = -1; int is = 0;
        for (int k = 0; k < kinds; k++) { float h, a; const int64_t lo = kind[k] - 2 * R > S ? kind[k] - 2 * R : S, E = vf_link(d, &s, x[c - 1], lo, 4 * R, &h, &a, NULL); if (E >= 0 && (D < 0 || h < had)) had = h, all = a, D = E; }     // near those that were there before
        is = D >= 0 && had < VF_LIKE * all && all >= 32;
        if (!is && searches < MOST) { searches++; D = vf_link(d, &s, x[c - 1], S, reach, &had, &all, NULL); is = D >= 0 && had < VF_LIKE * all && all >= 32; }
        if (is) {
            int k = 0; while (k < kinds && llabs(kind[k] - D) > R) k++;      // (what moves is some samples or rows off)
            if (k == kinds) { if (kinds == KINDS) { free(x); return 0; } kind[kinds++] = D; }
            many[k]++; far[c] = k; sure++;
        } else far[c] = -1, D = kinds ? kind[0] : v->from[1] - v->from[0];
        if (x[c - 1] + D + S > n) break;
        x[c] = x[c - 1] + D;
    }
    int often = 0, two = 0; for (int k = 0; k < kinds; k++) { if (many[k] > many[often]) often = k; two += many[k] > 1; }
    int64_t more_ = 0; int other = 0;                    // sound takes room
    for (int k = 0; k < kinds; k++) if (many[k] > 1 && k != often) other += VF_FAR(kind[k], kind[often]), more_ += many[k] * (kind[k] - S);
    if (kinds) more_ += many[often] * (kind[often] - S);
    if (two < 2 || !other || sure * 2 < c || (more_ < S / 2 && more_ * 2 / 3 > room)) { free(x); return 0; }
    for (int k = 0; k < kinds; k++) {                    // each distance once more, from all links of that kind: the one that most have, or else the one in the middle
        int64_t *const all = got(malloc((size_t)c * sizeof *all)); int a = 0, best = 0, had = 0; for (int i = 1; i < c; i++) if (far[i] == k) all[a++] = x[i] - x[i - 1];
        if (a) { qsort(all, (size_t)a, sizeof *all, vf_by); for (int i = 0, j; i < a; i = j) { for (j = i + 1; j < a && all[j] == all[i]; j++) ; if (j - i > had) had = j - i, best = i; } kind[k] = had * 3 > a ? all[best] : all[a / 2]; }
        free(all);
    }
    for (int i = 1; i < c; i++) x[i] = x[i - 1] + kind[far[i] < 0 ? often : far[i]];
    while (c > 1 && x[c - 1] + S > n) c--;
    int turns; double gain; const int64_t by = vf_turn(d, x, c, far, S, &turns, &gain);
    VF_SAY("\n   followed: %d frames, %d links are sure, %d distances, %d turns, begin %lld later", c, sure, kinds, turns, (long long)by);
    int first = 0; for (int i = 0; i < c; i++) x[i] += by;
    while (first < c && x[first] < 0) first++;
    while (c > first && x[c - 1] + S > n) c--;
    if (c - first < 3 || !turns) { free(x); return 0; }
    int k = 0; int64_t *const to = vf_ends_too(d, S, x + first, c - first, kind, many, kinds, often, &k);
    free(x); v->from = to; v->frames = k;
    return 1;
    #undef VF_FAR
}
// Something that is in all frames may look more like an edge than the first row does. Then all of them seem to begin at that. But where the distance to the next one changes, there the next one begins
static void vf_begin(const VfData *d, VFound *v) {
    enum { KINDS = 6, CLEAR = 32 };                          // with frames in their places it says 9 bytes at the most, those of a mark that is always the same
    int first = 0, c = v->frames, kinds = 0, many[KINDS] = {0}, often = 0, k, two = 0; int64_t kind[KINDS];
    for (int i = 0; i + 1 < c; i++) { const int64_t D = v->from[i + 1] - v->from[i]; for (k = 0; k < kinds && llabs(kind[k] - D) > d->R / 24; ) k++; if (k == kinds) { if (kinds == KINDS) continue; kind[kinds++] = D; } many[k]++; }
    for (k = 0; k < kinds; k++) { if (many[k] > many[often]) often = k; two += many[k] > 1; }
    if (two < 2) return;                                     // (one frame in a wrong place isn't as far from the next as from the last one)
    int turns; double gain; const int64_t by = vf_turn(d, v->from, v->frames, NULL, v->bytes, &turns, &gain);
    if (turns < 2 || llabs(by) <= VF_GAP || gain * d->wide < CLEAR * fabs((double)by)) return;
    VF_SAY("\n   by %d turns all begin %lld later, %.1f less for each sample", turns, (long long)by, gain * d->wide / fabs((double)by));
    for (int i = 0; i < c; i++) v->from[i] += by;
    while (first < c && v->from[first] < 0) first++;
    while (c > first && v->from[c - 1] + v->bytes > d->n) c--;
    if (c - first < 2) { v->frames = 0; return; }
    int64_t *const to = vf_ends_too(d, v->bytes, v->from + first, c - first, kind, many, kinds, often, &k);
    free(v->from); v->from = to; v->frames = k;
}
// Frames that are equally far apart, with some bytes between them that are often the same, but not always: then something may lie between some of them that isn't as long as those
static int vf_gap_varies(const VfData *d, const VFound *v) {
    const int m = v->frames; const int64_t S = v->bytes, gap = v->from[1] - v->from[0] - S; int same = 0; if (gap < VF_MARK || m < 6) return 0;
    for (int i = 0; i + 1 < m; i++) { int c = 0; for (int j = 0; j + 1 < m && j < 64; j++) c += !memcmp(d->in + v->from[i] + S, d->in + v->from[j] + S, (size_t)gap); if (c > same) same = c; if (i > 64) break; }
    return same < (m - 1 < 64 ? m - 1 : 64);
}
static int vf_rest(const uint8_t *in, int64_t n, VFound *v) {
    const int wide = v->q.wide, bits = wide == 2 ? v->h.bits : 0; VfData d = {in, n, v->q.R, wide, v->dx, bits ? bits - 8 : 0};
    vf_grid(&d, v);
    if (vf_even(v)) vf_uneven(&d, v, bits);
    else if (!vf_loose(&d, v, bits)) return 0;               // something that isn't always as long lies between them
    VFound other = *v;
    if (vf_follow(&d, &other)) {
        const int ok = vf_loose(&d, &other, bits) && vf_order_is(other.from, other.frames, other.bytes, n); const double was = vf_fits(&d, v), is = ok ? vf_fits(&d, &other) : 0;
        VF_SAY("\n   that fits %.0f, and what was there %.0f", is, was);
        if (ok && is > 1.1 * was) free(v->from), *v = other; else free(other.from);
    }
    if (!vf_order_is(v->from, v->frames, v->bytes, n)) return 0;
    if (!vf_even(v)) vf_begin(&d, v);
    if (!vf_even(v) || vf_gap_varies(&d, v)) vf_mark(&d, v);
    if (wide == 2) { vf_range(&d, v); if (v->frames < 2) return 0; }
    // what takes a start to tell
    if (v->q.whole == VF_ALONE && v->dx == wide && !vf_threes(&d, v, bits) && vf_three(&d, v->from, v->frames, v->h.p[0].H)) vf_lay(v, VK_444, v->q.R, wide, v->h.p[0].H / 3, bits);
    if (v->q.whole == VF_PAIRS || (v->q.whole == VF_ALONE && v->dx == wide)) {        // as many rows of colors as of the first plane?
        const int H = vf_two_halves(&d, v); if (H) { vf_lay(v, VK_NV16, v->q.R, wide, H, bits); while (v->from[v->frames - 1] + v->bytes > n) v->frames--; if (v->frames < 2) return 0; }
    }
    if (v->kind == vf_names[VK_GRAY] && v->q.R >= 64 * wide) vf_in_turn(&d, v, bits);
    if (v->q.whole == VF_ALONE && v->dx > 2 * wide) {
        if (!vf_even(v)) vf_agree(&d, v);
        if (v->dx == 4 * wide) vf_lay(v, vf_four(&d, v->from, v->frames, v->h.p[0].H), v->q.R, wide, v->h.p[0].H, bits);
    }
    return 1;
}
// In a plane, samples next to each other are the most alike. If those 2 to 4 apart are more so, these are colors in turn, as in a picture whose rows were taken for frames.
// 0 if it can't be a plane, 1 if that isn't sure, 2 if it looks like one
static int vf_beside(const VfData *d, const VFound *v) {
    enum { RUN = 32, SEEN = 1024 };
    const int W = v->h.p[0].W, H = v->h.p[0].H, by = d->wide; int64_t c[5] = {0}; uint64_t x = 0;
    if (W < RUN + 8) return 1;
    for (int k = 0; k < SEEN; k++) {
        x += 0x9E3779B97F4A7C15u;
        const int64_t t = (int64_t)((x >> 40) * (uint64_t)v->frames >> 24), y = (int64_t)((x * 0x5851F42D4C957F2Du >> 32) * (uint64_t)H >> 32), a = 4 + (int64_t)((x * 0x2545F4914F6CDD1Du >> 32) * (uint64_t)(W - RUN - 3) >> 32);
        const uint8_t *const p = d->in + v->from[t] + y * v->l.line[0] + a * by;
        for (int o = 1; o < 5; o++) c[o] += vf_piece(d, p, p - o * by, RUN);
    }
    int64_t least = c[2]; for (int o = 3; o < 5; o++) if (c[o] < least) least = c[o];
    return least >= c[1] ? 2 : least * 4 >= c[1] * 3;
}
// Both looks saw frames of that size. Did the second one lay all of them equally far apart, although sound lies between some? Then the edges of those that it put in a wrong place fit where the first one saw them, and not there
static void vf_both(const VfData *d, const VFound *one, VFound *v) {
    const int64_t S = v->bytes; const int H = v->h.p[0].H, m = v->frames; int moved = 0, j = 0, more = 0; if (one->bytes != S || one->q.R != v->q.R || one->h.p[0].H != H) return;
    const double a = vf_fits(d, one), b = vf_fits(d, v), least = 0.5 * (a > b ? a : b); int64_t *const to = got(malloc((size_t)(m + one->frames) * sizeof *to)), end = 0; int c = 0;
    for (int i = 0; i <= m; i++) {
        const int64_t next = i < m ? v->from[i] : INT64_MAX;
        for (; j < one->frames && one->from[j] + S / 2 < next; j++) if (one->from[j] >= end && (!i || i == m) && one->from[j] + S <= next && vf_check(d, v->q, one->from[j], H) >= least) to[c++] = one->from[j], end = to[c - 1] + S, more++;    // beyond either end
        if (i == m) break;
        int64_t x = next; const double had = vf_check(d, v->q, x, H);
        if (had < least && j < one->frames && one->from[j] < x + S / 2 && one->from[j] != x) {
            const int64_t y = one->from[j]; const double has = vf_check(d, v->q, y, H);
            if (has >= least && has > 2 * had && y >= end && (i + 1 == m || y + S <= v->from[i + 1])) { x = y; moved++; }
        }
        if (x < end) continue;
        to[c++] = x; end = x + S;
    }
    if (moved || more) { VF_SAY("\n   as they were seen first: %d frames, and %d more", moved, more); free(v->from); v->from = to; v->frames = c; } else free(to);
}
static int vf_frames(const uint8_t *in, int64_t n, int wider, int rows, VFound *v, VfSeen *had) {
    const int is = vf_first(in, n, wider, rows, v, had); const VfSeen seen = *had;
    if (is && vf_even(v) && v->sure) {
        const VfData d = {in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0};
        vf_grid(&d, v); if (d.wide == 2) vf_range(&d, v);
        if (v->frames > 1) return 1;
        free(v->from); *v = (VFound){0}; return 0;
    }
    if (!seen.k) return 0;
    if (!is) *v = (VFound){0};
    VFound one = *v; if (is) { one.from = got(malloc((size_t)v->frames * sizeof *one.from)); memcpy(one.from, v->from, (size_t)v->frames * sizeof *one.from); }
    const int other = vf_second(in, n, seen.lag, seen.k, seen.bits, seen.again, v);
    if (other) VF_SAY("\n   second: %s %d x %d, %d frames of %lld from %lld", v->kind, v->h.p[0].W, v->h.p[0].H, v->frames, (long long)v->bytes, (long long)v->from[0]);
    if (is && other) vf_both(&(VfData){in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0}, &one, v);
    int ok = (is || other) && vf_rest(in, n, v);
    if (!ok && is && other) { VF_SAY("\n   back to the first"); free(v->from); *v = one; one.from = NULL; ok = vf_rest(in, n, v); }
    if (is) free(one.from);
    if (!ok) { free(v->from); *v = (VFound){0}; }
    return ok;
}
// Where frames have the same black rows above and below, little tells which rows belong to which. Then one frame seems to be cut in two, half of it before all others and half of it after them.
// It's whole if all frames begin some rows earlier, or later. A mark between frames says how many; without one, it's as many as that takes
// Frames were moved to where they begin after they had been counted, so there may be room for another one now, at either end
static void vf_room(const VfData *d, VFound *v) {
    const int64_t S = v->bytes, P = v->from[1] - v->from[0];
    for (int late = 0; late < 2; late++) {
        const int64_t x = late ? v->from[v->frames - 1] : v->from[0], D = late ? P : -P; VfSpots s;
        if (x + D < 0 || x + D + S > d->n) continue;
        vf_spots(d, x, S, &s); const float had = vf_apart(d, &s, x, D), usual = vf_usual(d, &s, x, D), next = vf_apart(d, &s, x, -D) / vf_usual(d, &s, x, -D);
        if (s.n < VF_SPOTS / 2 || usual < 32 || usual > 1e8f || (had >= VF_LIKE * usual && (had >= 0.93f * usual || had >= 1.05f * next * usual))) continue;      // or as much like it as the one on its other side is
        VF_SAY("\n   one more %s: %.0f of %.0f", late ? "after them" : "before them", had, usual);
        v->from = got(realloc(v->from, (size_t)(v->frames + 1) * sizeof *v->from));
        if (!late) memmove(v->from + 1, v->from, (size_t)v->frames * sizeof *v->from);
        v->from[late ? v->frames : 0] = x + D; v->frames++;
    }
}
static int vf_same(const uint8_t *p, int64_t len, int by) { return len <= by || !memcmp(p, p + by, (size_t)(len - by)); }       // black repeats after 1 to 4 samples, or 6: so after 12
static void vf_one_more(const uint8_t *in, int64_t n, VFound *v) {
    enum { SAME = 12, SEEN = 16 };
    if (vf_even(v)) { const VfData d = {in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0}; vf_room(&d, v); }
    const int64_t S = v->bytes, R = v->q.R, P = v->from[1] - v->from[0], gap = P - S, before = v->from[0], after = n - v->from[v->frames - 1] - S; const int by = SAME * v->q.wide;
    if (!vf_even(v) || gap < 0 || before + after < P || R < 2 * by) return;
    const uint8_t *const p = in + v->from[1]; int64_t to[3] = {0};          // how much later all begin: three ways
    #define VF_MARK(q) (vf_same((q), R, by) && vf_same((q) - gap - R, R, by) && !vf_same((q) - gap - by, gap + 2 * by, by))
    if (!gap) {
        for (int way = 0; way < 2; way++) {
            const int64_t least = S - (way ? before : after), odd = least % R, t = odd <= 2 * v->q.wide ? least : (least + R - 1) / R * R;
            if (least > 0 && t <= (way ? after : before) && t * 2 < S) to[way] = way ? t : -t;
        }
    } else if (vf_same(p - gap, gap + by, by)) {    // the mark isn't there. Is it some rows further on, or before?
        const int64_t most = v->h.p[0].H / 2;
        int64_t j = 1; while (j < most && vf_same(p + (j - 1) * R, R, by)) j++;
        if (j < most && vf_same(p, j * R - gap, by)) to[1] = j * R;
        j = 1; while (j < most && v->from[1] - (j + 1) * R - by >= 0 && vf_same(p - j * R, j > 1 ? R + by : R, by)) j++;
        if (j > 1 && j < most && !vf_same(p - (j - 1) * R - gap, gap + by, by)) to[0] = -(j - 1) * R;
    }
    if (gap) {                                      // or it lies between rows of one value, anywhere: they seemed to begin where a black bar does, in one of three planes
        const int64_t a = v->from[1], least = a - P / 2 / R * R; int64_t was = -1; int c = 0;
        for (int64_t q = least < 0 ? a % R : least; q <= a + P / 2 && q + R <= n && c < 2; q += R) {
            if (!vf_same(in + q, R, by)) continue;
            if (was >= 0 && q > was + R && q - was <= gap + 3 * R) {
                int64_t lo = was + by, hi = q + R - by, best = 0; int far = R; while (lo < hi && in[lo] == in[lo - by]) lo++; while (hi > lo && in[hi - 1] == in[hi - 1 + by]) hi--;
                for (int64_t e = hi; e <= lo + gap && hi > lo; e++) { const int over = (int)((e - was) % R), o = over < R - over ? over : R - over; if ((e - a) % v->dx == 0 && o < far) far = o, best = e; }      // it may begin or end with that value too: as near as can be to where rows begin
                if (best) to[2] = best - a, c++;
            }
            was = q;
        }
        if (c != 1) to[2] = 0;
    }
    for (int way = 0; way < 3; way++) {
        const int64_t t = to[way], len = t < 0 ? -t : t; int black = t != 0;
        const int64_t first = before + t < 0 ? before + t + P : (before + t) % P, frames = (n - first - S) / P + 1;       // so many fit then
        if (frames <= v->frames) continue;
        if (way == 2) for (int i = 1; i < v->frames && i <= SEEN && black; i++) { const int64_t x = v->from[i] + t; if (x - R - gap - by >= 0 && x + R + by <= n) black = VF_MARK(in + x); }
        else for (int i = 1; i < v->frames && i <= SEEN && black; i++) for (int k = 0; k < v->h.planes && black; k++) {
            const int64_t x = v->from[i] + v->l.at[k] + (t < 0 ? t : 0);
            if ((k && v->l.at[k] < R) || x < 0 || x + len > n) continue;           // it lies among the samples of another plane
            black = vf_same(in + x, !k && t > 0 ? len - gap : len, by);
        }
        if (!black) continue;
        v->from = got(realloc(v->from, (size_t)frames * sizeof *v->from));
        v->frames = (int)frames; for (int i = 0; i < v->frames; i++) v->from[i] = first + i * P;
        VF_SAY("\n   one more: all begin %lld bytes %s", (long long)len, t > 0 ? "later" : "earlier");
        return;
    }
    #undef VF_MARK
}
// Where rows of colors in turn begin is only seen by the jump from their ends. That may be a byte or two off, but which of the samples in turn is the first one of a pixel is sure: what belongs to one pixel changes together.
// Of four, one may be always the same: it stands before the others or behind them
static void vf_pixels(const VfData *d, VFound *v) {
    enum { SPOTS = 2048, LONG = 32 };
    const int K = v->dx, m = v->frames; const int64_t S = v->bytes, most = S / K - LONG - 4; if (v->q.whole != VF_ALONE || d->wide != 1 || K < 3 || K > 4 || v->h.planes != K || v->pad || !vf_even(v) || most < 1) return;
    int64_t apart[4] = {0}, alone[4] = {0}; int first = 0, same = 1;
    #define VF_SPOT(i) (d->in + v->from[(i) % m] + (int64_t)((__int128)most * (i) / SPOTS) * K)
    for (int i = 0; i < SPOTS; i++) {
        const uint8_t *const p = VF_SPOT(i) + K;
        for (int j = 0; j < LONG * K; j += K) for (int k = 0; k < K; k++) apart[k] += vf_cost(abs((p[j + k] - p[j + k - K]) - (p[j + k + 1] - p[j + k + 1 - K]))), alone[k] += vf_cost(abs(p[j + k] - p[j + k - K]));
    }
    // apart[k]: how much more or less sample k changes than the one after it. That is least within a pixel, if its samples change together at all, as red, green and blue do. Brightness and two colors don't:
    // there the two colors, which change little, look as if they belonged together, whether they do or not
    #define VF_WITHIN(k) (apart[k] + apart[((k) + 1) % K])
    for (int k = 1; k < K; k++) if (VF_WITHIN(k) < VF_WITHIN(first)) first = k;
    for (int k = 0; k < K; k++) if (k != first && k != (first + 1) % K && 5 * apart[k] < 6 * (VF_WITHIN(first) / 2)) return;       // not clear enough
    for (int k = first, i = 0; i < 2; k = (k + 1) % K, i++) if (20 * apart[k] > 17 * alone[k] && 20 * apart[k] > 17 * alone[(k + 1) % K]) return;
    #undef VF_WITHIN
    int by = first > K / 2 ? first - K : first;
    if (K == 4) {
        const int o = (first + 3) & 3, is = VF_SPOT(0)[o]; for (int i = 0; i < SPOTS && same; i++) same = VF_SPOT(i)[o] == is;
        if (same && v->from[0] + by > 0 && d->in[v->from[0] + by - 1] == is) by--;
    }
    #undef VF_SPOT
    if (!by) return;
    VF_SAY("\n   pixels begin %d bytes %s", abs(by), by > 0 ? "later" : "earlier");
    if (v->from[0] + by < 0) by += K;
    if (v->from[m - 1] + by + S > d->n) { if (v->from[0] + by >= K) by -= K; else if (m < 3) return; else v->frames--; }
    for (int i = 0; i < v->frames; i++) v->from[i] += by;
}
static int vf_among(const uint8_t *in, int64_t n, int wider, int rows, VFound *v, VfSeen *seen) {        // samples that have bytes of their own. wider: may they have two?
    if (!vf_frames(in, n, wider, rows, v, seen)) return 0;
    const VfData d = {in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0};
    if ((v->h.planes == 1 && !v->pad && v->q.whole == VF_ALONE) || v->kind == vf_names[VK_444]) vf_same_detail(&d, v, d.wide == 2 ? v->h.bits : 0);
    if (!v->sure) { vf_pixels(&d, v); vf_one_more(in, n, v); return 1; }
    const int is = vf_beside(&d, v);
    if (is) { v->sure = is == 2; vf_one_more(in, n, v); return 1; }
    VF_SAY("\n   but its samples are colors in turn"); free(v->from); *v = (VFound){0}; return 0;
}
