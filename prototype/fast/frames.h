// Frames of video within other data, found by what the samples are like, and not by any header.
//
// 1. How long a row is: how far back the bytes are most alike, over 32 bytes.
// 2. Planes. Where colors have half as many samples across, their rows are half as long. So half a row back is as good a neighbor as a whole one there, and a bad one in the first plane.
//    That tells rows of the one from rows of the others, whatever moves, and how many rows each has.
// 3. Where exactly a frame begins: three edges have to fit. Rows begin where a sample is unlike the one before it; the first row is unlike what is above it, and the second isn't; and the
//    row after the last is unlike that. Each frame is looked for on its own, so anything may lie between them, as long as it is shorter than a frame.
#pragma once
#include "vid.h"

typedef struct { int R, wide, tall, whole; } VfHalf;        // the sizes of a frame with rows of R bytes: H rows in the first plane, and two planes with rows of half the length. Or, if whole is set, nothing but rows of R bytes: `whole` thirds of H more
typedef struct { VShape h; VLayout l; int64_t bytes; int frames, pad, sure; int64_t *from; const char *kind; VfHalf q; int dx; } VFound;  // q, dx: how it was found. bytes: of a frame. pad: that no plane has, at the end of each row. sure: only video is like this. from: where each begins, and room for the end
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
        memset(acc, 0, (size_t)far * sizeof *acc);
        for (int j = 0; j < 8; j++) { const int c = p[j]; const uint8_t *restrict r = q + j; for (int i = 0; i < far; i++) acc[i] = (uint16_t)(acc[i] + abs(r[i] - c)); }
        int64_t all = 0;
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


typedef struct { const uint8_t *in; int64_t n; int R, wide, dx, sh; } VfData;   // R: bytes to a row. wide: bytes to a sample, and dx to the next one of its kind. sh: bits that a sample of two has over 8

// Do samples take two bytes, the low one first, of which the high one is always small? Then how many bits have they, else 0
static int vf_wide(const uint8_t *in, int64_t n) {
    int told = 0, most = 0; uint64_t at = 0;
    for (int k = 0; k < 64; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (int64_t)((unsigned __int128)at * (uint64_t)(n - 512) >> 64);
        uint16_t w[256], t0 = 0, t1 = 0, m0 = 0, m1 = 0; memcpy(w, p, 512);
        for (int i = 0; i < 256; i++) { const uint16_t a = w[i] & 255, b = w[i] >> 8; t0 = a > t0 ? a : t0; t1 = b > t1 ? b : t1; m0 += a > 63; m1 += b > 63; }
        const int top[2] = {t0, t1}, many[2] = {m0, m1}, hi = top[1] < top[0];
        if (top[hi] <= 63 && many[!hi] > 64) { told++; if (top[hi] > most) most = top[hi]; }
        else if (k - told >= 24) return 0;
    }
    return told >= 40 ? 8 + ilog2u((uint32_t)most) : 0;
}
static int vf_parity(const VfData *d, int64_t at, int m) {        // where samples begin there: at even places or at odd ones
    if (d->wide == 1) return 0;
    int top[2] = {0, 0};
    for (int64_t i = at > 0 ? at : 0; i < at + m && i < d->n; i++) top[i & 1] += d->in[i];           // a first frame may lack its beginning
    return top[0] < top[1];
}
static inline int vf_dif(const VfData *d, int64_t i, int64_t j) {
    if (d->wide == 1) return abs(d->in[i] - d->in[j]);
    const int v = abs((d->in[i] | d->in[i + 1] << 8) - (d->in[j] | d->in[j + 1] << 8)) >> d->sh; return v < 255 ? v : 255;
}
// About 64 log2(1 + v): what a difference costs, for v up to 255
static inline int vf_cost(int v) { return 32 * (v < 2 ? v : 2) + 16 * (v < 8 ? v : 8) + 4 * (v < 32 ? v : 32) + (v < 128 ? v : 128); }
// The same for many samples, and those before them, added to what is there
static void vf_costs(const uint16_t *restrict x, const uint16_t *restrict y, int n, int sh, uint16_t *restrict to) {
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
    else { uint16_t x[64], y[64]; memcpy(x, a, (size_t)n * 2); memcpy(y, b, (size_t)n * 2); for (int i = 0; i < n; i++) { const int v = abs(x[i] - y[i]) >> d->sh; s += vf_cost(v < 255 ? v : 255); } }
    return s;
}
// Where rows begin, around `at`: for each of the R places, how unlike the sample before it is, over some rows
static void vf_seam(const VfData *d, int64_t at, int rows, int step, int32_t *e) {
    uint16_t x[VF_FAR + 16], sum[2][VF_FAR + 16]; int seen[2] = {0, 0};
    const int R = d->R, W = d->wide, by = d->dx / W;
    memset(e, 0, (size_t)R * sizeof *e);
    for (int j = 0; j < rows; j++) {
        const int64_t p = at + (int64_t)j * step * R;
        if (p >= 8 && p + R + 1 < d->n) {
            const int odd = W == 1 ? 0 : vf_parity(d, p, 64) ^ (int)(p & 1), n = W == 1 ? R : (R - odd + 1) / 2;
            const uint8_t *restrict q = d->in + p + odd - d->dx;
            if (W == 1) for (int c = 0; c < n + by; c++) x[c] = q[c]; else memcpy(x, q, (size_t)(n + by) * 2);
            if (!seen[odd]) { memset(sum[odd], 0, (size_t)n * 2); seen[odd] = 1; }
            vf_costs(x + by, x, n, d->sh, sum[odd]);
        }
        if (j % 128 == 127 || j + 1 == rows) for (int odd = 0; odd < 2; odd++) if (seen[odd]) { const uint16_t *restrict s = sum[odd]; for (int c = odd, i = 0; c < R; c += W, i++) e[c] += s[i]; seen[odd] = 0; }
    }
}
// How long a row is exactly, near R: there, rows begin at the same place again and again. *clear: by how much it is better than the other lengths, 0 if it is not
static int vf_exact(const VfData *d, int R, int64_t at, int rows, double *clear) {
    int best = R; double had = 0, is = 0, next = 0;          // `is`: how good the best is, without what it gets for being likely; `next`: how good the best of the others is
    int32_t *const e = got(malloc((size_t)(R + 16) * sizeof *e));
    for (int r = R - 6 * d->wide; r <= R + 6 * d->wide; r += d->wide) {
        VfData x = *d; x.R = r;
        if (r < 32 || at + (int64_t)rows * r >= d->n) continue;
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

// For each of w places from `at` on: how much less like the row above the samples behind it are than those before it
static void vf_change(const VfData *d, int64_t at, int64_t w, float *u) {
    const int R = d->R, W = d->wide, m = R < 512 ? R : 512;
    int32_t *const s = got(malloc((size_t)(w + 2 * m + 1) * sizeof *s));
    const int64_t from = at - m; const int odd = vf_parity(d, from > 0 ? from : 0, 4096);
    s[0] = 0;
    for (int64_t i = 0; i < w + 2 * m; i++) {
        const int64_t p = from + i;
        int v = 48;                                          // nothing above
        if (W == 1 ? p >= R && p < d->n : p >= R && p + 1 < d->n) v = W == 1 ? abs(d->in[p] - d->in[p - R]) : (p & 1) == odd ? vf_dif(d, p, p - R) : 0;
        s[i + 1] = s[i] + vf_cost(v);
    }
    for (int64_t i = 0; i < w; i++) u[i] = (float)((s[i + 2 * m] - s[i + m]) - (s[i + m] - s[i])) * (float)W;
    free(s);
}

enum { VF_ALONE = 1, VF_PAIRS, VF_THREE };                   // no more; half as many of both colors in turn; twice as many
static inline int vf_more(VfHalf q, int H) { return q.whole == VF_ALONE ? 0 : q.whole == VF_PAIRS ? (H + 1) / 2 : 2 * H; }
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
        if (p + 3 * W < d->n && p >= 2 * W) for (int64_t i = p; i < p + W; i += d->wide) s += 2 * vf_cost(vf_dif(d, i, i - W)) - vf_cost(vf_dif(d, i - W, i - 2 * W)) - vf_cost(vf_dif(d, i + W, i));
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
    for (int i = W == 1 ? 0 : vf_parity(d, p, 64) ^ (int)(p & 1); i + W <= R; i += step, c++) s += vf_dif(d, p + i, p + i - back);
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
enum { VK_420, VK_422, VK_444, VK_GRAY, VK_NV12, VK_BGR, VK_BGRA, VK_UYVY, VK_YUYV, VK_KINDS };
static VfHalf vf_shape(int kind, int R, int wide) { return (VfHalf){R, wide, kind == VK_422, kind < VK_444 ? 0 : kind == VK_444 ? VF_THREE : kind == VK_NV12 ? VF_PAIRS : VF_ALONE}; }
static int vf_step(int kind) { return kind == VK_BGR ? 3 : kind >= VK_BGRA ? 4 : 1; }          // samples from one to the next of its kind
static void vf_lay(VFound *v, int kind, int R, int wide, int H, int bits) {
    static const char *const names[VK_KINDS] = {"420", "422", "444", "gray", "nv12", "bgr", "bgra", "uyvy", "yuyv"};
    const VfHalf q = vf_shape(kind, R, wide); const int dx = vf_step(kind) * wide, W = R / dx, Cw = (R / wide + 1) / 2; const int64_t all = (int64_t)R * H;
    int planes = kind == VK_GRAY ? 1 : kind == VK_BGRA ? 4 : 3, size[V_PLANES][2] = {{W, H}, {W, H}, {W, H}, {W, H}};
    v->q = q; v->dx = dx; v->kind = names[kind]; v->pad = kind >= VK_BGR ? R % dx : 0; v->sure = kind <= VK_422; v->bytes = vf_half_size(q, H);
    v->l = (VLayout){.line = {R, R, R, R}, .dx = {dx, dx, dx, dx}, .wide = wide};
    if (kind <= VK_422) {
        for (int k = 1; k < 3; k++) size[k][0] = Cw, size[k][1] = q.tall ? H : (H + 1) / 2, v->l.line[k] = Cw * wide, v->l.at[k] = all + (int64_t)(k - 1) * Cw * wide * size[k][1];
    } else if (kind == VK_444) v->l.at[1] = all, v->l.at[2] = 2 * all;
    else if (kind == VK_NV12) { for (int k = 1; k < 3; k++) size[k][0] = Cw, size[k][1] = (H + 1) / 2, v->l.at[k] = all + (k - 1) * wide, v->l.dx[k] = 2 * wide, v->l.line[k] = vf_pairs(q); }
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
    for (int i = 0; i < VF_SAMPLE && i < m; i++) pick[k++] = m <= VF_SAMPLE ? i : (int)((int64_t)(i / 2 * 2) * (m - 2) / (VF_SAMPLE - 2)) + (i & 1);      // neighbors, for how far they are apart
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
        if (many > 1 || gaps == 1) for (int h = hmax; h >= hmin; h--) { const int64_t left = least - vf_half_size(q, h); if (left < 0) hmax = h > hmin ? h - 1 : h; else { if (left < 64) hmin = hmax = h; break; } }
    }
    // how many rows: where all edges fit best
    H = hmin; double had = -1e30;
    for (int h = hmin; h <= hmax; h++) { double sum = 0, g; for (int i = 0; i < k; i++) if (vf_best(d, &look[i], h, &g) >= 0) sum += g; if (sum > had) had = sum, H = h; if (q.whole) VF_SAY(" [%d: %.0f]", h, sum / k); }
    for (int i = 0; i < k; i++) at[i] = vf_best(d, &look[i], H, &usual[i]);
    if (q.whole) for (int i = 0; i < k; i++) VF_SAY("\n     near %lld: ends at %lld with %.0f = end %.0f top %.0f side %.0f", (long long)near[pick[i]], (long long)(look[i].lo + at[i]), usual[i], look[i].end[at[i]], look[i].top[at[i] + (int64_t)(look[i].hmax - H) * R], look[i].side[at[i] % R]);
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
            for (int far_ = 0; far_ < 2 && g < 0.9 * had_; far_++) for (int z = 0; z < kinds; z++) {        // those that skip a frame only if no other fits
                const int64_t t = way ? x + away[z] : x - away[z];
                if (t < 0 || t + S > d->n || (way ? t < x + S : t + S > x) || (away[z] >= S + S / 2) != far_) continue;
                const double h = vf_check(d, q, t, H);
                if (h > g) g = h, y = t;
            }
            const int odd = y < 0 || g < 0.9 * had_;
            if (g < 0.9 * had_) {                            // does one fit better near the next place that looks like one?
                while (j >= 0 && j < m && (way ? near[j] - (int64_t)H * R < x + S - VF_REACH * (int64_t)R : near[j] - (int64_t)H * R + S - VF_REACH * (int64_t)R > x)) j += way ? 1 : -1;
                if (j >= 0 && j < m && (y < 0 || (y - (near[j] - (int64_t)H * R) < far && near[j] - (int64_t)H * R - y < far))) {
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

// Are samples as much like those r bytes before them as like those a row before?
static int vf_nearer(const VfData *d, int r) {
    int64_t a = 0, b = 0; uint64_t at = 0;
    for (int k = 0; k < 256; k++) {
        at += 0x9E3779B97F4A7C15u;
        int64_t p = d->R + (int64_t)((unsigned __int128)at * (uint64_t)(d->n - d->R - 128) >> 64); p += vf_parity(d, p, 64) ^ (int)(p & 1 & (d->wide - 1));
        const uint8_t *const x = d->in + p; a += vf_piece(d, x, x - d->R, 64 / d->wide); b += vf_piece(d, x, x - r, 64 / d->wide);
    }
    return b <= a + a / 16;
}
static int vf_halves_are(const VfData d, VfHalf q, int H, int m, int64_t *at, int bits, int64_t least, VFound *v) {      // least: how much of the data these frames have to be
    vf_lay(v, q.tall ? VK_422 : VK_420, d.R, d.wide, H, bits); v->from = at; v->frames = m;
    VF_SAY(" -> %d rows, %d frames", H, m);
    if (m >= 2 && v->bytes * m >= least) return 1;
    free(at); v->from = NULL;
    return 0;
}
// How unlike the row above it (a) and what is half a row before it (h) row j is, over four pieces of `part` bytes
static inline void vf_half_row(const VfData *d, int64_t j, int part, int half, uint32_t *above, uint32_t *halfway) {
    const int R = d->R; const int64_t p = j * R; uint32_t a = 0, h = 0;
    if (d->wide == 1) for (int k = 0; k < 4; k++) { const uint8_t *restrict q = d->in + p + (int64_t)k * R / 4; for (int i = 0; i < part; i++) { a += (uint32_t)abs(q[i] - q[i - R]); h += (uint32_t)abs(q[i] - q[i - half]); } }
    else {
        const int64_t p0 = p + (vf_parity(d, p, 64) ^ (int)(p & 1)); const int sh = d->sh;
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
// Planes of which two have rows of half the length: 4:2:0 and 4:2:2
static int vf_halves_at(const VfData d, int bits, int *later, VFound *v) {      // later: a length of rows that is worth a second look, if no other does better. When that comes, it is given as R

    const int R = d.R; const int64_t n = d.n, N = n / R; const int part = R / 4 < 64 ? R / 4 & ~1 : 64, half = (R / d.wide + 1) / 2 * d.wide;
    int64_t seen = 0, likely = 0;                        // is it so in any rows at all? A few tell that. (Of videos it was in 7% at least)
    for (int64_t j = 3; j < N; j += 7) { uint32_t a, h; vf_half_row(&d, j, part, half, &a, &h); seen++; likely += h < a; }
    if (likely * 32 < seen) { VF_SAY("\n   rows of %d (%d bits): only %.3f like colors", R, bits, (double)likely / (double)seen); return 0; }
    uint8_t *const back = got(malloc((size_t)N)), *const is = got(malloc((size_t)N));
    double cost[2] = {0, 0};
    for (int64_t j = 0; j < N; j++) {
        uint32_t a = 0, h = 0;
        if (j) vf_half_row(&d, j, part, half, &a, &h);
        const double ca = log2(1 + (double)a / part), ch = log2(1 + (double)h / part), turn = 12;
        const double c0 = cost[0] + ca, c1 = cost[1] + ch, d0 = cost[1] + turn + ca, d1 = cost[0] + turn + ch;
        back[j] = (uint8_t)((d0 < c0) | (d1 < c1) << 1);
        cost[0] = d0 < c0 ? d0 : c0; cost[1] = d1 < c1 ? d1 : c1;
    }
    for (int64_t j = N - 1, s = cost[1] < cost[0]; j >= 0; j--) { is[j] = (uint8_t)s; if (back[j] >> s & 1) s = !s; }
    typedef struct { int64_t at; int before, after; } Run;        // where the second kind begins, after how many rows of the first, and how many of its own
    Run *const run = got(malloc((size_t)(N / 2 + 2) * sizeof *run)); int64_t runs = 0;
    for (int64_t j = 0; j < N; ) {
        int64_t k = j; while (k < N && !is[k]) k++;
        int64_t e = k; while (e < N && is[e]) e++;
        if (k < N && k > j) run[runs++] = (Run){k, (int)(k - j), (int)(e - k)};
        j = e > j ? e : j + 1;
    }
    free(back); free(is);
    VF_SAY("\n   rows of %d (%d bits): %lld runs", R, bits, (long long)runs);
    for (int64_t i = 0; i < runs && i < 12; i++) VF_SAY(" %d+%d", run[i].before, run[i].after);
    int ok = 0;
    if (runs >= 2) {
        int count = 0, H = 0, C = 0, most = 0;                    // the usual lengths
        for (int64_t i = 0; i < runs && i < 256; i++) { int c = 0; for (int64_t j = 0; j < runs && j < 256; j++) c += abs(run[j].before - run[i].before) <= 2 + run[i].before / 64; if (c > most) most = c, H = run[i].before; }
        most = 0;
        for (int64_t i = 0; i < runs && i < 256; i++) { int c = 0; for (int64_t j = 0; j < runs && j < 256; j++) c += abs(run[j].after - run[i].after) <= 2 + run[i].after / 32; if (c > most) most = c, C = run[i].after; }
        for (int64_t i = 0; i < runs; i++) count += abs(run[i].before - H) <= 4 + H / 32;
        const VfHalf q = {R, d.wide, C * 4 > H * 3, 0};              // 4:2:2 has as many rows of each color
        if (H >= 16 && count >= 2 && (q.tall ? abs(C - H) <= 8 + H / 16 : abs(2 * C - H) <= 16 + H / 8)) {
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
            ok = vf_halves_are(d, q, H, m, at, bits, 0, v);
        }
        // Rows of one value are of either kind, so a white page may end early. But what comes after them doesn't, and then the distance from frame to frame tells how many rows each kind has
        else if (runs > 2 && (!*later || R <= *later)) {
            int P = 0; count = 0;
            for (int64_t i = 0; i + 1 < runs && i < 256; i++) { const int64_t p = run[i + 1].at - run[i].at; int c = 0; for (int64_t j = 0; j + 1 < runs && j < 256; j++) c += llabs(run[j + 1].at - run[j].at - p) <= 1; if (c > count) count = c, P = (int)p; }
            if (count * 4 < ((runs < 256 ? runs : 256) - 1) * 3 || P < 32) ;
            else if (*later != R) *later = R;
            else for (int k = 0; k < 4 && !ok; k++) {
                const VfHalf o = {R, d.wide, k & 1, 0}; H = o.tall ? P / 2 : (2 * P + 1) / 3;
                int64_t *const near = got(malloc((size_t)runs * sizeof *near)), *at = NULL; int m = 0;
                for (int64_t i = 0; i < runs; i++) { const int64_t e = k < 2 ? run[i].at - run[i].before + H : run[i].at; if (e < N) near[m++] = e * R; }
                VF_SAY(" or again after %d rows: H %d", P, H);
                m = vf_place(&d, o, H - 3 - H / 64 > 16 ? H - 3 - H / 64 : 16, H + 3, &H, near, m, &at);
                free(near);
                int alike = 0; for (int i = 0; i + 2 < m; i++) alike += at[i + 2] - at[i + 1] == at[1] - at[0];
                ok = vf_halves_are(d, o, H, m > 2 && alike * 4 >= (m - 2) * 3 ? m : 0, at, bits, n - n / 8, v);
            }
        }
    }
    free(run);
    return ok;
}
// The same, but R may be some bytes off. tried: lengths of rows, ended by 0
static int vf_halves(const uint8_t *in, int64_t n, int R, int bits, int *tried, int *later, VFound *v) {
    VfData d = {in, n, R, bits ? 2 : 1, bits ? 2 : 1, bits ? bits - 8 : 0};
    if (n / R < 40 || R < 64 * d.wide) return 0;
    for (const int *t = tried; *t; t++) if (abs(*t - R) <= 8 * d.wide) return 0;
    const int asked = R, odd = d.wide * 2 - 1; int other = 0;
    R = d.R = vf_exact(&d, R, n / 2, 48, NULL);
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
    if (!other) return vf_halves_at(d, bits, later, v);
    VFound a = *v, b = *v; const int is = vf_halves_at(d, bits, later, &a); d.R = other; const int not = vf_halves_at(d, bits, later, &b);
    if (not && (!is || b.bytes * b.frames > a.bytes * a.frames)) { if (is) free(a.from); *v = b; return 1; }
    if (not) free(b.from);
    if (is) *v = a;
    return is;
}

static int vf_order(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }
// ---------------------------------------------------------------- frames whose rows are all equally long
// How unlike the row above it a row is: differences of four pieces of it, by their logarithm
static float vf_unlike(const VfData *d, int64_t p) {
    const int R = d->R, part = R / 4 < 128 ? R / 4 & ~1 : 128; uint32_t a = 0;
    if (p < R || p + R + 2 > d->n) return 0;
    if (d->wide == 1) for (int k = 0; k < 4; k++) { const uint8_t *restrict q = d->in + p + (int64_t)k * R / 4; uint32_t s = 0; for (int i = 0; i < part; i++) s += (uint32_t)abs(q[i] - q[i - R]); a += s; }
    else {
        const int64_t p0 = p + (vf_parity(d, p, 64) ^ (int)(p & 1)); const int sh = d->sh;
        for (int k = 0; k < 4; k++) {
            uint16_t x[64], y[64]; uint32_t s = 0; const int64_t q = p0 + (int64_t)k * R / 4 / 2 * 2;
            if (q + part > d->n) continue;
            memcpy(x, d->in + q, (size_t)part); memcpy(y, d->in + q - R, (size_t)part);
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
static int vf_again(const VfData *d, int N) {
    N = N < VF_SEEN ? N : VF_SEEN;
    const int R = d->R, most = 4000000 / N < 256 ? 256 : 4000000 / N < 768 ? 4000000 / N : 768; int step = R / d->wide / most;
    while (step > 1 && (step % 2 == 0 || step % 3 == 0)) step--;
    if (step < 1) step = 1;                                  // (fewer samples of a row don't do: some frames of 640 by 352 weren't found any more)
    enum { LANES = 64, ROOM = 5 * 768 + LANES };             // step is 5 at the least where a row has 5 times `most` samples
    const int m = R / d->wide / step, taken = d->wide == 1 ? m & ~1 : m - 1;
    uint8_t (*const sig)[VF_KINDS] = got(malloc((size_t)N * sizeof *sig));
    for (int j = 0; j < N; j++) {                            // the samples' kinds, and then how many there are of each
        typedef int8_t Lanes __attribute__((vector_size(LANES))); typedef uint64_t Eights __attribute__((vector_size(LANES)));
        const uint8_t *restrict p = d->in + (int64_t)j * R; union { uint8_t x[ROOM]; Lanes v[ROOM / LANES]; } u;
        if (d->wide == 1 && step == 1) for (int i = 0; i < taken; i++) u.x[i] = p[i] >> 4;
        else if (d->wide == 1) for (int i = 0; i < taken; i++) u.x[i] = p[i * step] >> 4;
        else {
            uint16_t w[ROOM]; const int sh = d->sh + 4;
            p += vf_parity(d, (int64_t)j * R, 64) ^ (int)((int64_t)j * R & 1);
            if (step == 1) memcpy(w, p, (size_t)taken * 2); else for (int i = 0; i < taken; i++) memcpy(w + i, p + 2 * i * step, 2);
            for (int i = 0; i < taken; i++) { const uint16_t v = (uint16_t)(w[i] >> sh); u.x[i] = (uint8_t)(v < 15 ? v : 15); }
        }
        memset(u.x + taken, 255, LANES);
        for (int k = 0; k < VF_KINDS; k++) {
            Lanes c = {0}; uint64_t s = 0;
            for (int i = 0; i * LANES < taken; i++) c -= u.v[i] == (int8_t)k;            // up to 60 of them
            const Eights few = ((Eights)c & 0x00FF00FF00FF00FF) + ((Eights)c >> 8 & 0x00FF00FF00FF00FF);
            for (int l = 0; l < LANES / 8; l++) s += few[l];                              // as numbers of 16 bits: 16 * 60 at the most
            const uint32_t t = (uint32_t)((s & 0xFFFF) + (s >> 16 & 0xFFFF) + (s >> 32 & 0xFFFF) + (s >> 48)) * 510 / (uint32_t)m;
            sig[j][k] = (uint8_t)(t < 255 ? t : 255);
        }
    }
    const int far = N * 6 / 10; float *const D = got(calloc((size_t)far + 1, sizeof *D)), *const ratio = got(malloc(((size_t)far + 1) * sizeof *ratio));
    int32_t *const sum = got(calloc((size_t)far + 1, sizeof *sum)); int best = 0; float had = 0;
    for (int part = 0; part < 2; part++) {
        enum { GROUPS = 96, FEW = 32, ROWS = 16 };           // all pairs of rows, or 96 times 16 of them at places that no period fits. If 32 times 16 say that there is nothing, there is
        for (int T = 1; T < far; T++) {
            const int pairs = N - T; int t = 0;
            if (pairs < GROUPS * ROWS) { if (!part) { const uint8_t *restrict a = sig[0], *restrict b = sig[T]; for (int k = 0; k < pairs * VF_KINDS; k++) t += abs(a[k] - b[k]); } }
            else for (int g = part * FEW; g < (part ? GROUPS : FEW); g++) { const int j = (int)((uint64_t)((uint32_t)(g + 1) * 0x9E3779B9u) * (uint64_t)(pairs - ROWS) >> 32); const uint8_t *restrict a = sig[j], *restrict b = sig[j + T]; for (int k = 0; k < ROWS * VF_KINDS; k++) t += abs(a[k] - b[k]); }
            sum[T] += t;
            D[T] = (float)sum[T] / (float)(pairs < GROUPS * ROWS ? pairs : (part ? GROUPS : FEW) * ROWS) / VF_KINDS;
        }
        best = 0; had = part ? 0.72f : 2;                    // videos had up to 0.67, a stack of pictures from a scanner 0.77
        for (int T = 0; T <= far; T++) ratio[T] = 9;
        for (int T = 48; T + 24 < far; T++) {                // against distances that are 8 to 24 rows from it, since rows near each other are alike in any picture
            float w = 0; for (int i = 8; i < 24; i++) w += D[T - i] + D[T + i];
            ratio[T] = D[T] / (w / 32 + 0.05f);
            if (ratio[T] < had) had = ratio[T], best = T;
        }
        if (!part) VF_SAY(" first look %.2f;", had);
        if (!part && had > VF_FIRST) { best = 0; break; }
    }
    free(sum);
    for (int k = 6; k > 1 && best; k--) {                    // or is that some times the distance?
        int at = best / k;
        for (int T = best / k - 6; T <= best / k + 6; T++) if (T > 48 && ratio[T] < ratio[at]) at = T;
        if (at > 48 && ratio[at] < 0.8f && ratio[at] < 1.35f * had) { best = at; break; }
    }
    VF_SAY(" again after %d rows, %.2f", best, best ? ratio[best] : 0);
    free(sig); free(D); free(ratio);
    return best;
}
// How much the samples of a row at p differ from the one before, and from the one before that
static void vf_near(const VfData *d, int64_t p, uint32_t *one, uint32_t *two) {
    const int m = d->R < 512 ? d->R : 512; uint32_t a = 0, b = 0; const uint8_t *const in = d->in;
    if (d->wide == 1) for (int i = 2; i < m; i++) a += (uint32_t)abs(in[p + i] - in[p + i - 1]), b += (uint32_t)abs(in[p + i] - in[p + i - 2]);
    else { const int64_t q = p + (vf_parity(d, p, 64) ^ (int)(p & 1)); for (int i = 4; i < m; i += 2) a += (uint32_t)vf_dif(d, q + i, q + i - 2), b += (uint32_t)vf_dif(d, q + i, q + i - 4); }
    *one = a; *two = b;
}
static float vf_pairs_in(const VfData *d, int64_t p) { uint32_t a = 0, b = 0; if (p + d->R + 2 > d->n) return 0; vf_near(d, p, &a, &b); return log2f((float)(a + 64) / (float)(b + 64)); }
// The same where everything moves: every how many rows is there an edge? top[]: how much each row looks like the first one of a frame
static int vf_edges(const float *top, int64_t N, int R) {
    enum { MOST = 12000, ONE = 64, FIT = 63 };               // so many of them fit in 16 bits
    const int m = N < MOST ? (int)N : MOST; int16_t *const e = got(malloc((size_t)m * sizeof *e)), *const few = got(malloc((size_t)m * sizeof *few)); int32_t *const sum = got(malloc((size_t)m * sizeof *sum)); int best = 0, from = 0; float had = 0, mean = 0;
    for (int j = 0; j < m; j++) { float a = top[j]; if (j && top[j - 1] > a) a = top[j - 1]; if (j + 1 < m && top[j + 1] > a) a = top[j + 1]; e[j] = (int16_t)lrintf(ONE * (a < -8 ? -8 : a < 8 ? a : 8)); }      // (a few bytes between frames may shift the edges by a row)
    for (int T = 48; T <= m / 2; T++) {
        const int c = m / T; int32_t most = 0;
        if (c > FIT) {
            for (int j = 0; j < T; j++) sum[j] = e[j];
            for (int k = 1; k < c; k++) { const int16_t *restrict a = e + (int64_t)k * T; for (int j = 0; j < T; j++) sum[j] += a[j]; }
            for (int j = 0; j < T; j++) most = sum[j] > most ? sum[j] : most;
        } else {
            int16_t top_ = 0;
            memcpy(few, e, (size_t)T * sizeof *few);
            for (int k = 1; k < c; k++) { const int16_t *restrict a = e + (int64_t)k * T; for (int j = 0; j < T; j++) few[j] = (int16_t)(few[j] + a[j]); }
            for (int j = 0; j < T; j++) top_ = few[j] > top_ ? few[j] : top_;
            most = top_;
        }
        const float s = (float)most / ONE / sqrtf((float)c); if (s > had) { had = s, best = T, mean = (float)most / ONE / (float)c; for (int j = 0; j < T; j++) if ((c > FIT ? sum[j] : few[j]) == most) from = j; }
    }
    // two or three frames may be as far apart as two or three others, and not one as the next, if something lies between some of them only
    for (int by = 2, all = 0; by < 4 && best && !all; by++) {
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
    VF_SAY(" edges every %d rows, %.1f, %.1f each", best, had, mean);
    free(e); free(few); free(sum);
    return mean > 1.7f && had > (m / 4 >= best ? 7 : 9) ? best : 0;       // two or three edges of any picture may be as far apart: up to 7.1 in stacks of pictures, 5.6 in photographs. Frames had 7.1 to 50
}
static int vf_whole(const uint8_t *in, int64_t n, int R, int bits, int dx, int *tried, VFound *v) {
    const int wide = bits ? 2 : 1;
    VfData d = {in, n, R, wide, dx, bits ? bits - 8 : 0};
    if (n / R < 100 || R < 64 * wide) return 0;
    for (const int *t = tried; *t; t++) for (int by = 1; by < 5; by++) if (abs(*t * by - R) <= 8 * wide) return 0;      // (some rows of a length that was no good aren't better)
    R = d.R = vf_exact(&d, R, n / 2, 48, NULL);
    if (R & 3) { const int q = vf_exact(&d, R, n / 4, 48, NULL); if (!(q & 3)) R = d.R = q; }
    for (; *tried; tried++) if (*tried == R) return 0;
    tried[0] = R; tried[1] = 0;
    VF_SAY("\n   whole rows of %d (%d bits, %d apart):", R, bits, dx);
    int64_t N = n / R; int T = vf_again(&d, (int)(N < VF_SEEN ? N : VF_SEEN));
    if (!T) {
        float *const u = got(calloc((size_t)N + 8, sizeof *u)), *const top = got(malloc((size_t)N * sizeof *top));
        for (int64_t j = 0; j < N && j < 12004; j++) u[j] = vf_unlike(&d, j * R);
        for (int64_t j = 0; j < N; j++) top[j] = u[j] + u[j + 1] - u[j + 2] - u[j + 3];
        T = vf_edges(top, N, R); free(u); free(top);
        if (!T) return 0;
    }
    for (int by = 3; by > 1; by--) if (R % (by * dx) == 0 && R / by >= 64 * wide && vf_nearer(&d, R / by)) { R = d.R = R / by; T *= by; N = n / R; VF_SAY(" or rather rows of %d;", R); break; }
    if (T / 16 > R / dx) return 0;                           // three planes, and much between them, and still no frame is so narrow
    // a chain of rows that begin a frame: unlike the one above, and those after them aren't
    int G = 4 + 24000 / R; if (G > T / 6) G = T / 6;
    float *const u = got(calloc((size_t)N + 8, sizeof *u)), *const top = got(malloc((size_t)N * sizeof *top)), *const sum = got(malloc((size_t)N * sizeof *sum)); int *const next = got(malloc((size_t)N * sizeof *next));
    #define VF_U(j) ((j) < 0 || (j) >= N ? 0 : u[j])
    for (int64_t j = 0; j < N; j++) u[j] = vf_unlike(&d, j * R);
    for (int64_t j = N - 1; j >= 0; j--) {
        top[j] = j < 1 || j + 5 > N ? 0 : u[j] + u[j + 1] - u[j + 2] - u[j + 3];      // (there is nothing above the first row, nor after the last)
        if (j + T - G > N) top[j] -= 1;
        float b = 0; int64_t is = 0;
        for (int64_t k = j + T - G; k <= j + T + G && k < N; k++) if (sum[k] - 0.02f * (float)llabs(k - j - T) > b) b = sum[k] - 0.02f * (float)llabs(k - j - T), is = k;
        sum[j] = top[j] + b; next[j] = (int)is;
    }
    int64_t first = 0;
    for (int64_t j = 0; j < N && j < T + G; j++) if (sum[j] > sum[first]) first = j;
    {                                                    // edges within the picture may be stronger than those of the frame. If the data can begin with a frame, they do
        int64_t early = 0;
        for (int64_t j = 0; j < N && j <= 3 + 12000 / R && j < T / 4; j++) if (sum[j] > sum[early]) early = j;
        // two chains that meet are one from there on, so what the early one has before counts
        float own = 0; int64_t a = early, b = first; int c = 0, all = 1;
        for (int64_t j = first; next[j]; j = next[j]) all++;
        do { if (b >= 0 && b < a) b = next[b] ? next[b] : -1; else { own += top[a]; c++; a = next[a]; } } while (a && a != b);
        if (own * (float)all > 0.3f * sum[first] * (float)c && own > 1.9f * (float)c) first = early;
    }
    {                                                    // the first one may be a row like others, which only leads to those that aren't. What lies before them is looked at later
        int c = 0; float all = 0; for (int64_t j = next[first]; j; j = next[j]) all += top[j], c++;
        if (c > 1 && top[first] * (float)c < 0.4f * all) first = next[first];
    }
    int64_t *const near = got(malloc((size_t)(N / (T - G) + 4) * sizeof *near)), *at = NULL; int m = 0, least = T;
    for (int64_t j = first; ; j = next[j]) { near[m++] = j; if (!next[j]) break; }
    VF_SAY(" %d frames from row %lld, %.1f each;", m, (long long)first, sum[first] / (float)m);
    int ok = 0, even = 0;                                    // even: rows that don't begin a frame are hardly always as far apart
    for (int i = 0; i + 1 < m; i++) { int c = 0; for (int j = 0; j + 1 < m && j < 64; j++) c += llabs(near[j + 1] - near[j] - near[i + 1] + near[i]) <= 1; if (i < 8 && c > even) even = c; }
    if (m >= 2 && sum[first] > (m > 4 && even * 4 >= ((m < 65 ? m : 65) - 1) * 3 ? 1.1f : 1.7f) * (float)m) {      // at least 2.2 for most frames, and 1.4 in fog
        int *const gap = got(malloc((size_t)m * sizeof *gap));  // the usual distance of those that are close together
        for (int i = 0; i + 1 < m; i++) gap[i] = (int)(near[i + 1] - near[i]);
        qsort(gap, (size_t)m - 1, sizeof *gap, vf_order); least = gap[(m - 1) / 5];
        free(gap);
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
            uint32_t a = 0, b = 0; vf_near(&d, p, &a, &b);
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
                else turn = near[0] >= 2 * H ? 1 : near[0] >= H ? 2 : 0;       // no plane is much busier than others, so frames begin where the first whole one does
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
                for (int j = 0; j < 3 * third && near[i] + j < N; j += 1 + (int)third / 24) p[j / third] += vf_pairs_in(&d, (near[i] + j) * R);
                for (int t = 0; t < 3; t++) if (p[t] > 0 && p[t] > 2 * p[(t + 1) % 3] && p[t] > 2 * p[(t + 2) % 3]) two = t;
                if (two >= 0) b = two == 2 ? 0 : (2 - two) * third;
            }
            const int64_t e = near[i] - b + H; if (e - H >= -4 && e <= N + 4) near[c++] = e * R;
        }
        free(pairs); free(edge); free(busy);
        if (c >= 2 && H >= 20) {
            m = vf_place(&d, q, H - 3 > 16 ? H - 3 : 16, H + 3, &H, near, c, &at);
            int kind = whole == VF_THREE ? VK_444 : whole == VF_PAIRS ? VK_NV12 : dx == 3 * wide ? VK_BGR : dx == 4 * wide ? VK_BGRA : VK_GRAY;
            if (kind == VK_BGRA) {                           // four of a kind in turn, or two colors and two of the first plane?
                int64_t near_[4] = {0}, far_[4] = {0};
                for (int i = 0; i < m; i += m / 8 + 1) for (int j = H / 8; j < H; j += H / 8 + 1) for (int x = 2; x < R / wide - 8; x++) { const int64_t p = at[i] + (int64_t)j * R + (int64_t)x * wide; near_[x & 3] += vf_dif(&d, p, p - 2 * wide); if (x > 3) far_[x & 3] += vf_dif(&d, p, p - 4 * wide); }
                const int y0 = near_[0] + near_[2] < far_[0] + far_[2], y1 = near_[1] + near_[3] < far_[1] + far_[3];
                VF_SAY(" near %lld %lld %lld %lld far %lld %lld %lld %lld", (long long)near_[0], (long long)near_[1], (long long)near_[2], (long long)near_[3], (long long)far_[0], (long long)far_[1], (long long)far_[2], (long long)far_[3]);
                if (y0 != y1) kind = y1 ? VK_UYVY : VK_YUYV;
            }
            vf_lay(v, kind, R, wide, H, bits); v->from = at; v->frames = m;
            VF_SAY(" -> %s, %d x %d, %d frames", v->kind, v->h.p[0].W, H, m);
            ok = m >= 2 && v->bytes * m >= n / 2;      // this kind is easier to mistake, so it has to be most of the data
            if (!ok) free(at), v->from = NULL;
        }
    }
none:
    free(u); free(top); free(sum); free(next); free(near);
    return ok;
}

// Which of the bytes 1 to 4 back are far more alike than bytes anywhere, as those of pictures are? One bit for each. Takes some microseconds, and refuses most other data. bits: as vf_wide()
// says. If samples have two bytes, they are compared as such, since the low ones alone start afresh at every 256
static int vf_smooth(const uint8_t *in, int64_t n, int *best, int *bits) {
    enum { SPOTS = 96, LONG = 64 };
    int v[5][SPOTS], is = 0; uint64_t at = 0;
    const int wide = (*bits = vf_wide(in, n)) ? 2 : 1, sh = *bits - 8;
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
typedef struct { int lag[4], k, dx, bits; } VfSeen;          // what the first look saw: the likeliest lengths of rows, which byte before it one is most like, and the bits of samples of two
static int vf_first(const uint8_t *in, int64_t n, VFound *v, VfSeen *seen) {
    *seen = (VfSeen){0};
    if (n < VF_SMALLEST) return 0;
    int dx, bits; const int smooth = vf_smooth(in, n, &dx, &bits);
    VF_SAY("smooth %d, best %d", smooth, dx);
    if (!smooth) return 0;
    const int root = (int)(2.2 * sqrt((double)n)) + 64;      // a frame isn't much wider than high, and there are two at least
    int lag[4]; float had[4]; const int far = root < VF_FAR ? root : VF_FAR; int k = vf_rows(in, n, far, 128, 1, lag, had, 4);
    for (int i = 0; i < k; i++) VF_SAY(" %d:%.3f", lag[i], had[i]);
    if (!k || had[0] > 0.65f) return 0;
    *seen = (VfSeen){.k = k, .dx = dx, .bits = bits}; memcpy(seen->lag, lag, sizeof lag);
    while (had[k - 1] > 3 * (had[0] + 0.02f)) k--;           // rows were at most 1.8 times as unlike as the best
    int tried[8] = {0}, whole[8] = {0};
    if (smooth & (bits ? 2 : 1)) {
        int later = 0;
        for (int i = 0; i < k; i++) if (vf_halves(in, n, lag[i], bits, tried, &later, v)) goto halves;
        if (later && vf_halves_at((VfData){in, n, later, bits ? 2 : 1, bits ? 2 : 1, bits ? bits - 8 : 0}, bits, &later, v)) goto halves;
    }
    if (n < VF_SMALL_WHOLE || (bits ? !(smooth & 2) : dx == 2 && !(smooth & 9))) return 0;
    if (dx == 2) dx = smooth & 1 ? 1 : 4;
    for (int i = 0; i < k; i++) if (vf_whole(in, n, lag[i], bits, bits ? 2 : dx, whole, v)) return 1;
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
    if (most * 8 < some * 7 || most < 4) return;
    // what is always the same goes on for `same` bytes, and frames begin some bytes after the mark
    int64_t *const at = got(malloc((size_t)m * sizeof *at)); int64_t lo = INT64_MAX, hi = 0, one = -1; int same = VF_MARK;
    for (int i = 0; i < m; i++) { at[i] = vf_mark_at(d, x[i], mark); if (at[i] < 0) continue; if (one < 0) one = at[i]; if (x[i] - at[i] < lo) lo = x[i] - at[i]; if (x[i] - at[i] > hi) hi = x[i] - at[i]; }
    for (int ok = 1; ok && same < VF_BACK + VF_ON; same += ok) for (int i = 0; i < m && ok; i++) ok = at[i] < 0 || (at[i] + same < n && d->in[at[i] + same] == d->in[one + same]);
    int more = 0; for (int ok = 1; ok && more < VF_BACK; more += ok) for (int i = 0; i < m && ok; i++) ok = at[i] < 0 || (at[i] > more && d->in[at[i] - more - 1] == d->in[one - more - 1]);
    for (int i = 0; i < m; i++) at[i] -= at[i] < 0 ? 0 : more;
    one -= more; same += more; lo += more; hi += more;
    // of the places around it, the one where nothing foreign is in the frames. The edges have to fit there, too
    int64_t is = lo, least = INT64_MAX; double g[2] = {0};
    for (int64_t c = lo - 16 * d->dx; c <= hi + 16 * d->dx; c += by) {
        int64_t all = 0; int fit = 1;
        for (int i = 0; i < m && fit; i++) fit = at[i] < 0 || (at[i] + c >= 0 && at[i] + c + S <= n);
        if (!fit) continue;
        for (int k = 0; k < some; k++) { const int64_t p = at[VF_NTH(k)]; if (p >= 0) all += vf_foreign(d, v->q, p + c, S); }
        if (all < least) least = all, is = c;
    }
    for (int k = 0; k < some && (hi > lo || is != lo); k++) { const int64_t p = at[VF_NTH(k)]; if (p >= 0) g[0] += vf_check(d, v->q, x[VF_NTH(k)], H), g[1] += vf_check(d, v->q, p + is, H); }
    VF_SAY("\n     %lld after the mark, and not %lld to %lld: fits %.0f instead of %.0f", (long long)is, (long long)lo, (long long)hi, g[1] / some, g[0] / some);
    if (g[1] < 0.25 * g[0]) { free(at); return; }
    // all of them there, and those that were missed
    const int64_t most_ = n / S + 1; int64_t *const to = got(malloc((size_t)(most_ + 1) * sizeof *to)), end = 0; int c = 0; const int64_t len = same < 16 ? same : 16;
    for (int i = 0; i <= m; i++) {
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
// Frames are nearly where they should be: where exactly? 0 if they can't all be there
static int vf_rest(const uint8_t *in, int64_t n, VFound *v) {
    const int wide = v->q.wide, bits = wide == 2 ? v->h.bits : 0; VfData d = {in, n, v->q.R, wide, v->dx, bits ? bits - 8 : 0};
    vf_grid(&d, v);
    // something that isn't always as long lies between them
    if (!vf_even(v)) {
        const VFound was = *v; const size_t size = (size_t)v->frames * sizeof *v->from; int64_t *const x = got(malloc(2 * size)), *const at = x + v->frames; int link, ok = 0;
        memcpy(at, v->from, size);
        for (int tries = 0; tries < 2 && !ok; tries++) {
            if (!tries) vf_tall(&d, v, bits);
            else if (v->bytes == was.bytes) break;
            else *v = was, memcpy(v->from, at, size);        // not so tall then
            memcpy(x, v->from, size);
            const double fit = vf_settle(&d, v->q, v->h.p[0].H, x, v->frames, VF_REACH, &link); (void)fit;
            ok = vf_order_is(x, v->frames, v->bytes, n);
            VF_SAY("\n   settled: %d of %d links, fits %.0f%s;", link, v->frames - 1, fit, ok ? "" : ", but not in order"); for (int i = 0; i < v->frames; i++) if (x[i] != v->from[i]) VF_SAY(" %d: %+lld", i, (long long)(x[i] - v->from[i]));
        }
        if (ok) memcpy(v->from, x, size);
        free(x);
    }
    if (!vf_order_is(v->from, v->frames, v->bytes, n)) return 0;
    if (!vf_even(v)) vf_mark(&d, v);
    if (wide == 2) { vf_range(&d, v); if (v->frames < 2) return 0; }
    // what takes a start to tell
    if (v->q.whole == VF_ALONE && v->dx == wide && !vf_threes(&d, v, bits) && vf_three(&d, v->from, v->frames, v->h.p[0].H)) vf_lay(v, VK_444, v->q.R, wide, v->h.p[0].H / 3, bits);
    if (v->q.whole == VF_ALONE && v->dx == 4 * wide && v->h.planes == 3) vf_lay(v, vf_turn(&d, v), v->q.R, wide, v->h.p[0].H, bits);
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
static int vf_frames(const uint8_t *in, int64_t n, VFound *v) {
    VfSeen seen; const int is = vf_first(in, n, v, &seen);
    if (is && vf_even(v) && v->sure) {
        const VfData d = {in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0};
        vf_grid(&d, v); if (d.wide == 2) vf_range(&d, v);
        if (v->frames > 1) return 1;
        free(v->from); *v = (VFound){0}; return 0;
    }
    if (!seen.k) return 0;
    if (!is) *v = (VFound){0};
    VFound one = *v; if (is) { one.from = got(malloc((size_t)v->frames * sizeof *one.from)); memcpy(one.from, v->from, (size_t)v->frames * sizeof *one.from); }
    const int other = vf_second(in, n, seen.lag, seen.k, seen.bits, v);
    if (other) VF_SAY("\n   second: %s %d x %d, %d frames of %lld from %lld", v->kind, v->h.p[0].W, v->h.p[0].H, v->frames, (long long)v->bytes, (long long)v->from[0]);
    int ok = (is || other) && vf_rest(in, n, v);
    if (!ok && is && other) { VF_SAY("\n   back to the first"); free(v->from); *v = one; one.from = NULL; ok = vf_rest(in, n, v); }
    if (is) free(one.from);
    if (!ok) { free(v->from); *v = (VFound){0}; }
    return ok;
}
static int vf_find(const uint8_t *in, int64_t n, VFound *v) {
    if (!vf_frames(in, n, v)) return 0;
    if (!v->sure) return 1;
    const VfData d = {in, n, v->q.R, v->q.wide, v->dx, v->q.wide == 2 ? v->h.bits - 8 : 0}; const int is = vf_beside(&d, v);
    if (is) { v->sure = is == 2; return 1; }
    VF_SAY("\n   but its samples are colors in turn"); free(v->from); *v = (VFound){0}; return 0;
}
