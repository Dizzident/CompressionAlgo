// hidden.h: films whose three colors were made from a full plane of brightness and two planes that have one sample for each cell of 2 x 2 or 2 x 1 pixels, as most programs do that show video. Such a film has twice as many
// samples as what it was made from. Within a cell only the brightness changes, so the differences of the colors stay the same: that tells such films, and nothing has to be known of the program that made them.
//
// Each of the two planes adds to the colors what a table says. There are four kinds, and each is tried where the one before doesn't fit:
// 1. Many programs round each part, and then add. The differences that occur are then the points of a lattice in the plane, which is found like the one of lattice.h, by diffraction, and the tables by votes.
// 2. Others add first and round once at the end: then the differences vary by one, but their means lie near such a lattice, and the slopes are found so exactly that all is rounded alike.
// 3. A few look the sum up in a table that stretches the brightness: some values never occur in any color then, and by the rank of those that do it's the first kind.
// 4. If the planes had more than 8 bits, then nearly all differences occur. They take the place of the planes themselves.
// What comes out otherwise, pixel by pixel, is told besides, so all of it is exact.
#pragma once
#include <complex.h>
#include <limits.h>
#include "frames.h"

enum { HC_MOST = 256, HC_WIDE = 512, HC_Y = 1024, HC_ZERO = 256, HC_FAR = 255, HC_LOW = 18 };       // how many values a plane may have, and how many with a ninth bit; how many the brightness, and where its 0 is; how large a difference may be; bits of a fraction
typedef struct {
    int sx, sy, fill, W, H;                              // sx, sy: 1 where a cell has two pixels across, or down. fill: what stands in the fourth plane everywhere, or -1 if there is none
    int at[4], dx, pad; int64_t line, bytes;             // where the three colors and the fourth plane begin: that which has something from both planes first. pad: bytes at the end of each row
    int n[2], ny, low;                                   // how many values each plane has, and how many bits of all these numbers are a fraction, which is cut off at last
    int32_t add[3][2][HC_WIDE];                          // what each color gets from the second plane, and from the third one
    int32_t y[HC_MOST];                                  // brightness by rank
    int maps; uint8_t map[256];                          // if some values never occur: the others, in rising order; all of the above is about their ranks. maps: how many, or 0
} HcFilm;
typedef struct {                                         // only for packing
    int32_t of[512 * 512];                               // by both differences: the samples of the two planes (HC_PAIR), -1 if there are none
    double w[2][3];                                      // the same where colors were rounded at last: the first one is w[0][0] d1 + w[0][1] d2 + w[0][2], about
    int32_t y[HC_Y + 1]; int ny;                         // all that brightness may be, in rising order: more than a film's table can have, until it's known what is needed
    uint8_t on[HC_Y + 1];                                // 0 for those that it shouldn't be
    int16_t first[HC_Y + 2];                             // by the whole part + HC_ZERO: the first of those that isn't less
    int16_t u[HC_Y], v[HC_Y], r[HC_Y];                   // by what a sample gives to the first difference (u), to the second one (v), and to that of the two other colors (r), whole parts + HC_Y / 2: the sample, or -1
    uint8_t rank[256];                                   // of the values of the colors
    int step;                                            // for what is counted: of so many rows of cells, one is looked at
} HcBack;
#define HC_AT(d1, d2) (((d1) + HC_FAR) * 512 + (d2) + HC_FAR)
#define HC_PAIR(u, v) ((u) | (v) << 16)
static inline int hc_top(const HcFilm *h) { return h->maps ? h->maps - 1 : 255; }    // the greatest value of a color
static inline int hc_cells(int n, int half) { return half ? (n + 1) >> 1 : n; }
static inline int hc_ninth(const HcFilm *h) { return h->n[0] > HC_MOST || h->n[1] > HC_MOST; }     // is there a plane for the ninth bits of the other two?
static inline int hc_whole(int32_t v, int low) { return low ? (v + (1 << (low - 1))) >> low : v; }                   // the nearest whole number
static inline int64_t hc_first(const HcFilm *h) { return (int64_t)(h->W + h->pad) * h->H; }      // the bytes of brightness, which take what is left at the end of rows with them
static inline int64_t hc_size(const HcFilm *h) { return hc_first(h) + (2 + hc_ninth(h)) * (int64_t)hc_cells(h->W, h->sx) * hc_cells(h->H, h->sy); }       // of a frame's planes

// ---------------------------------------------------------------- from planes to colors
// Rows that share their cells: y[] by rank, the colors to o[]. more: the ninth bits, or NULL. add: room for 3 (W + 2) numbers
static void hc_rows_out(const HcFilm *h, const uint8_t *restrict y0, const uint8_t *restrict y1, const uint8_t *restrict u, const uint8_t *restrict v, const uint8_t *restrict more, uint8_t *restrict o0, uint8_t *restrict o1, int32_t *restrict add) {
    const int W = h->W, cells = hc_cells(W, h->sx), dx = h->dx, low = h->low, top = hc_top(h);
    for (int k = 0; k < 3; k++) {
        const int32_t *restrict a = h->add[k][0], *restrict b = h->add[k][1]; int32_t *restrict g = add + k * (W + 2);
        #define HC_ADD(i, j) if (h->sx) for (int c = 0; c < cells; c++) g[2 * c] = g[2 * c + 1] = a[i] + b[j]; else for (int c = 0; c < cells; c++) g[c] = a[i] + b[j];
        if (more) { HC_ADD(u[c] | (more[c] & 1) << 8, v[c] | (more[c] & 2) << 7) } else { HC_ADD(u[c], v[c]) }
        #undef HC_ADD
    }
    for (int two = 0; two < 2; two++) {
        const uint8_t *restrict y = two ? y1 : y0; uint8_t *const o = two ? o1 : o0; if (!o) break;
        uint8_t *restrict p0 = o + h->at[0], *restrict p1 = o + h->at[1], *restrict p2 = o + h->at[2]; const int32_t *restrict g = add, *restrict b = g + W + 2, *restrict r = b + W + 2;
        #define HC_CLIP(v) ({ const int32_t v_ = (v) >> low; (uint8_t)(v_ < 0 ? 0 : v_ > top ? top : v_); })
        #define HC_OUT(d) for (int x = 0; x < W; x++) { const int32_t is = h->y[y[x]]; p0[(int64_t)x * (d)] = HC_CLIP(is + g[x]); p1[(int64_t)x * (d)] = HC_CLIP(is + b[x]); p2[(int64_t)x * (d)] = HC_CLIP(is + r[x]); }
        if (dx == 3) HC_OUT(3) else if (dx == 4) HC_OUT(4) else if (dx == 1) HC_OUT(1) else HC_OUT(dx)
        #undef HC_OUT
        #undef HC_CLIP
        if (h->maps) for (int k = 0; k < 3; k++) { uint8_t *const p = o + h->at[k]; for (int x = 0; x < W; x++) p[(int64_t)x * dx] = h->map[p[(int64_t)x * dx]]; }
        if (h->fill >= 0) { uint8_t *const f = o + h->at[3]; for (int x = 0; x < W; x++) f[(int64_t)x * dx] = (uint8_t)h->fill; }
    }
}
// The rows y0 to y1 - 1 of a frame; y0 is even. from: its planes, one after the other
static void hc_part_out(const HcFilm *h, const uint8_t *from, uint8_t *to, int y0, int y1, int32_t *add) {
    const int cells = hc_cells(h->W, h->sx), wide = h->W + h->pad; const int64_t all = (int64_t)cells * hc_cells(h->H, h->sy); const uint8_t *const u = from + hc_first(h), *const v = u + all, *const more = v + all;
    for (int y = y0; y < y1; y += 1 + h->sy) {
        const int64_t c = (int64_t)(y >> h->sy) * cells; const int two = h->sy && y + 1 < h->H;
        hc_rows_out(h, from + (int64_t)y * wide, from + (int64_t)(y + two) * wide, u + c, v + c, hc_ninth(h) ? more + c : NULL, to + y * h->line, two ? to + (y + 1) * h->line : NULL, add);
        for (int i = 0; i <= two && h->pad; i++) memcpy(to + (y + i + 1) * h->line - h->pad, from + (int64_t)(y + i) * wide + h->W, (size_t)h->pad);
    }
}

// ---------------------------------------------------------------- from colors to planes
typedef struct { int u, v, y[2]; } HcLast;               // of the cell to the left. y: ranks
static inline void hc_adds(const HcFilm *h, int u, int v, int32_t *a) { for (int k = 0; k < 3; k++) a[k] = h->add[k][0][u] + h->add[k][1][v]; }
static void hc_grid(HcBack *t, const int32_t *y, int n, int low) {       // y: rising
    memcpy(t->y, y, (size_t)n * sizeof *y); memset(t->on, 1, sizeof t->on);
    t->ny = n; for (int e = 0, r = 0; e < HC_Y + 2; e++) { while (r < n && t->y[r] < (int64_t)(e - HC_ZERO) * (1 << low)) r++; t->first[e] = (int16_t)r; }
}
static inline int hc_place(int32_t whole) { const int e = whole + HC_ZERO; return e < 0 ? 0 : e > HC_Y ? HC_Y : e; }
// Which brightness may a pixel have that gets a[] besides? If there is a choice: the one nearest to `want`. All by rank. 0 if there is none, 2 if it's one that shouldn't be
static inline int hc_bright(const HcFilm *h, const HcBack *t, const int32_t *a, const uint8_t *x, int want, int *is) {
    const int low = h->low, top = hc_top(h); int32_t lo = INT32_MIN / 2, hi = INT32_MAX / 2;
    for (int c = 0; c < 3; c++) {                        // it is at least what a color says, and at most, but for what is cut off
        const int32_t v = ((int32_t)x[c] << low) - a[c];
        if (x[c] > 0 && v > lo) lo = v;
        if (x[c] < top && v + (1 << low) - 1 < hi) hi = v + (1 << low) - 1;
    }
    if (lo > hi) return 0;
    int r = t->first[hc_place(lo >> low)]; while (r < t->ny && t->y[r] < lo) r++;
    if (r == t->ny || t->y[r] > hi) return 0;
    if (lo < hi) {
        int q = t->first[hc_place((hi >> low) + 1)]; while (q == t->ny || (q > r && t->y[q] > hi)) q--;
        const int from = r; r = want < r ? r : want < q ? want : q;
        for (int f = 1; f < 4 && !t->on[r]; f++) { if (r + f <= q && t->on[r + f]) r += f; else if (r - f >= from && t->on[r - f]) r -= f; }
    }
    *is = r;
    return 2 - t->on[r];
}
static inline int hc_nearest(const HcFilm *h, const HcBack *t, int32_t y) {
    int r = t->first[hc_place(y >> h->low)]; while (r < t->ny && t->y[r] < y) r++;
    return r == t->ny || (r && y - t->y[r - 1] < t->y[r] - y) ? r - 1 : r;
}
// The samples of the two planes for given differences (HC_PAIR). -1 if there are none
static inline int hc_sample(const HcFilm *h, const HcBack *t, double d1, double d2) {
    if (!h->low) return t->of[HC_AT((int)d1, (int)d2)];
    const double u = t->w[0][0] * d1 + t->w[0][1] * d2 + t->w[0][2] + 0.5, v = t->w[1][0] * d1 + t->w[1][1] * d2 + t->w[1][2] + 0.5;
    return u >= 0 && u < h->n[0] && v >= 0 && v < h->n[1] ? HC_PAIR((int)u, (int)v) : -1;
}
// Each pixel says how much more one color may get than another one: cap[c][d], what c gets less what d gets, is at most that. Returns 0 if a cell's pixels don't agree on any numbers: then no samples make all of them
static int hc_caps(const uint8_t (*x)[3], int n, int low, int top, int32_t cap[3][3]) {
    for (int c = 0; c < 3; c++) for (int d = 0; d < 3; d++) cap[c][d] = INT32_MAX / 4;
    for (int i = 0; i < n; i++) for (int c = 0; c < 3; c++) if (x[i][c] < top) for (int d = 0; d < 3; d++) if (d != c && x[i][d] > 0) {         // brightness is at least what d says, and at most what c does
        const int32_t is = (x[i][c] - x[i][d] + 1) * (1 << low) - 1; if (is < cap[c][d]) cap[c][d] = is;
    }
    return cap[0][1] + cap[1][0] >= 0 && cap[0][2] + cap[2][0] >= 0 && cap[1][2] + cap[2][1] >= 0 && cap[0][1] + cap[1][2] + cap[2][0] >= 0 && cap[0][2] + cap[2][1] + cap[1][0] >= 0;
}
static inline int hc_may(const HcFilm *h, const int32_t (*cap)[3], int u, int v) {
    int32_t a[3]; hc_adds(h, u, v, a);
    return (a[0] - a[1] <= cap[0][1]) & (a[1] - a[0] <= cap[1][0]) & (a[0] - a[2] <= cap[0][2]) & (a[2] - a[0] <= cap[2][0]) & (a[1] - a[2] <= cap[1][2]) & (a[2] - a[1] <= cap[2][1]);
}
// A cell where some color may be cut off, or that isn't like the others. x: its pixels, n of them. Several samples may fit, and those most like the cell to the left are taken. Returns how many pixels none make
static int hc_search(const HcFilm *h, const HcBack *t, const uint8_t (*x)[3], int n, int across, const HcLast *last, const int *above, int *u, int *v, int *y) {
    enum { NONE = 100000, OTHER = 16, AROUND = 4 };      // what it counts if a pixel can't be made, and if its brightness is one that shouldn't be. How far around some differences to look for others that occur
    int best = 1 << 30, now = -1, kept = -1, bu = last->u, bv = last->v, by[4] = {0}, has[3] = {0, 0, 0}, sum[3] = {0, 0, 0}; const int about = h->low > 0, top = hc_top(h), nu = h->n[0], nv = h->n[1];
    // now, kept: the numbers of the one that is tried and of the one that was taken, where many are tried in turn: of two that are as good the lower one is taken, whichever comes first
    #define HC_FAR_OF(uu, vv) (2 * (abs((uu) - last->u) + abs((vv) - last->v)) + (above ? abs((uu) - above[0]) + abs((vv) - above[1]) : 0))
    #define HC_TRY(a_u, a_v) { \
        const int uu = (a_u), vv = (a_v); \
        if (uu >= 0 && uu < nu && vv >= 0 && vv < nv) { \
            int32_t a[3]; int z[4] = {0}, far = HC_FAR_OF(uu, vv); \
            const int most = best + (now < kept); \
            if (far < most) { hc_adds(h, uu, vv, a); for (int i = 0; i < n; i++) { const int is_ = hc_bright(h, t, a, x[i], last->y[i / across], z + i); if (!is_) far += NONE, z[i] = hc_nearest(h, t, ((int32_t)x[i][0] << h->low) - a[0]); else far += OTHER * (is_ - 1); } \
                if (far < most) { best = far; kept = now; bu = uu; bv = vv; memcpy(by, z, sizeof by); } } } }
    HC_TRY(last->u, last->v)
    const int left = best > HC_FAR_OF(last->u, last->v); int32_t cap[3][3];           // what makes all pixels as the cell to the left can't be beaten: any others are farther from it, and no nearer to those above in all
    if (left && above) HC_TRY(above[0], above[1])
    if (left && !hc_caps(x, n, h->low, top, cap)) {      // something else is in this cell, as the edge of a logo: as many of its pixels as can be, by what each of them says
        for (int i = 0, was = -1; i < n; i++) if (x[i][0] > 0 && x[i][0] < top && x[i][1] > 0 && x[i][1] < top && x[i][2] > 0 && x[i][2] < top) {
            const int o = hc_sample(h, t, x[i][1] - x[i][0], x[i][2] - x[i][0]); if (o < 0 || o == was) continue;
            HC_TRY(o & 65535, o >> 16) was = o;
        }
    } else if (left) {
        #define HC_IF(a_u, a_v) { const int u_ = (a_u), v_ = (a_v); if (u_ >= 0 && u_ < nu && v_ >= 0 && v_ < nv && hc_may(h, (const int32_t (*)[3])cap, u_, v_)) HC_TRY(u_, v_) }
        for (int i = 0; i < n; i++) {
            int c[3]; for (int k = 0; k < 3; k++) c[k] = x[i][k] > 0 && x[i][k] < top;
            const int c0 = c[0], c1 = c[1], c2 = c[2];
            if (c0 && c1) has[0]++, sum[0] += x[i][1] - x[i][0];
            if (c0 && c2) has[1]++, sum[1] += x[i][2] - x[i][0];
            if (c1 && c2) has[2]++, sum[2] += x[i][1] - x[i][2];
        }
        double is[3]; for (int k = 0; k < 3; k++) is[k] = has[k] ? (double)sum[k] / has[k] : 0;
        if (!about) for (int k = 0; k < 3; k++) is[k] = floor(is[k]);
        #define HC_IN(table, q) ((q) >= -HC_Y / 2 && (q) < HC_Y / 2 ? (table)[(q) + HC_Y / 2] : -1)
        #define HC_GIVES(k, l, p, i) hc_whole(h->add[k][p][i] - h->add[l][p][i], h->low)        // what sample i of plane p gives to the difference of the colors k and l
        if (has[0] && has[1]) {
            const int o = hc_sample(h, t, is[0], is[1]);
            if (o >= 0) { HC_TRY(o & 65535, o >> 16) if (about && best >= NONE) for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) if (a || b) HC_TRY((o & 65535) + a, (o >> 16) + b) }
        // For each sample of one plane there is one of the other at most. Those nearest to the cell to the left come first, until none of the others can be as good. What is taken is what trying all of them in turn would take
        #define HC_NEAR(k, from, n) for (int out = 0, k; 2 * out <= best && out < (n); out++) for (int side = 0; side < 1 + (out > 0); side++) if ((k = now = side ? (from) - out : (from) + out) >= 0 && k < (n))
        } else if (has[0]) { HC_NEAR(j, last->v, nv) { const int q = (int)floor(is[0] + 0.5) - HC_GIVES(1, 0, 1, j), i = HC_IN(t->u, q); if (i >= 0) for (int e = -about; e <= about; e++) HC_IF(i + e, j) } }
        else if (has[1]) { HC_NEAR(i, last->u, nu) { const int q = (int)floor(is[1] + 0.5) - HC_GIVES(2, 0, 0, i), j = HC_IN(t->v, q); if (j >= 0) for (int e = -about; e <= about; e++) HC_IF(i, j + e) } }
        else if (has[2]) { HC_NEAR(i, last->u, nu) { const int q = (int)floor(is[2] + 0.5) - HC_GIVES(1, 2, 0, i), j = HC_IN(t->r, q); if (j >= 0) for (int e = -about; e <= about; e++) HC_IF(i, j + e) } }
        #undef HC_NEAR
        now = kept = -1;
        #undef HC_GIVES
        #undef HC_IN
        if (best >= NONE && !(has[0] && has[1])) {       // the differences nearest to those of the cell to the left that all pixels allow, and the samples around these
            int32_t a[3]; hc_adds(h, last->u, last->v, a); int32_t p = a[1] - a[0], q = a[2] - a[0];
            p = p > cap[1][0] ? cap[1][0] : p < -cap[0][1] ? -cap[0][1] : p; q = q > cap[2][0] ? cap[2][0] : q < -cap[0][2] ? -cap[0][2] : q;
            if (p - q > cap[1][2]) { const int32_t over = p - q - cap[1][2], down = over < p + cap[0][1] ? over : p + cap[0][1]; p -= down; q += over - down; }
            else if (q - p > cap[2][1]) { const int32_t over = q - p - cap[2][1], up = over < cap[1][0] - p ? over : cap[1][0] - p; p += up; q -= over - up; }
            if (about) {
                const int o = hc_sample(h, t, (double)p / (1 << h->low), (double)q / (1 << h->low));
                if (o >= 0) for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) HC_IF((o & 65535) + i, (o >> 16) + j)
            } else for (int i = -AROUND; i <= AROUND; i++) for (int j = -AROUND; j <= AROUND; j++) if (abs(p + i) <= HC_FAR && abs(q + j) <= HC_FAR) { const int o = t->of[HC_AT(p + i, q + j)]; if (o >= 0) HC_IF(o & 65535, o >> 16) }
        }
        #undef HC_IF
    }
    #undef HC_TRY
    #undef HC_FAR_OF
    *u = bu; *v = bv; memcpy(y, by, sizeof by);
    return best / NONE;
}
// Rows that share their cells, one or two of them. o1: NULL if there is one. up: whether there is a row of cells above. used: how often each brightness is needed; NULL when that is known. more: NULL if no
// sample has a ninth bit. Returns how many pixels don't come out as they are
static int hc_rows_in(const HcFilm *h, const HcBack *t, const uint8_t *restrict o0, const uint8_t *restrict o1, uint8_t *restrict y0, uint8_t *restrict y1, uint8_t *u, uint8_t *v, uint8_t *more, int up, int64_t *used) {
    const int W = h->W, cells = hc_cells(W, h->sx), dx = h->dx, a0 = h->at[0], a1 = h->at[1], a2 = h->at[2], about = h->low > 0, top = hc_top(h); const uint8_t *const rank = t->rank; int bad = 0;
    #define HC_U(c) (u[c] | (more ? (more[c] & 1) << 8 : 0))
    #define HC_V(c) (v[c] | (more ? (more[c] & 2) << 7 : 0))
    HcLast last = {up ? HC_U(-cells) : h->n[0] / 2, up ? HC_V(-cells) : h->n[1] / 2, {t->ny / 2, t->ny / 2}};
    for (int c = 0; c < cells; c++) {
        const int at = c << h->sx, across = 1 + (h->sx && at + 1 < W); uint8_t x[4][3]; int n = 0, cut = 0, other = 0, s1 = 0, s2 = 0, z[4], ok = 0; int uu = 0, vv = 0; int32_t a[3];
        for (int j = 0; j <= (o1 != NULL); j++) for (int i = 0; i < across; i++, n++) {
            const uint8_t *const o = (j ? o1 : o0) + (int64_t)(at + i) * dx; x[n][0] = rank[o[a0]]; x[n][1] = rank[o[a1]]; x[n][2] = rank[o[a2]]; s1 += x[n][1] - x[n][0]; s2 += x[n][2] - x[n][0];
            cut |= !x[n][0] | !x[n][1] | !x[n][2] | (x[n][0] >= top) | (x[n][1] >= top) | (x[n][2] >= top); other |= ((x[n][1] - x[n][0]) ^ (x[0][1] - x[0][0])) | ((x[n][2] - x[n][0]) ^ (x[0][2] - x[0][0]));
        }
        if (!cut && (about || !other)) {
            const int s = about ? hc_sample(h, t, (double)s1 / n, (double)s2 / n) : hc_sample(h, t, x[0][1] - x[0][0], x[0][2] - x[0][0]);
            if (s >= 0) {
                uu = s & 65535; vv = s >> 16; hc_adds(h, uu, vv, a); ok = 1;
                if (about) for (int i = 0; i < n && ok; i++) ok = hc_bright(h, t, a, x[i], 0, z + i);
                else for (int i = 0; i < n && ok; i++) { const int is = x[i][0] - a[0], e = is + HC_ZERO; z[i] = e >= 0 && e < HC_Y ? t->first[e] : t->ny; ok = z[i] < t->ny && t->y[z[i]] == is; }
            }
        }
        if (!ok) { const int above[2] = {up ? HC_U(c - cells) : 0, up ? HC_V(c - cells) : 0}; bad += hc_search(h, t, (const uint8_t (*)[3])x, n, across, &last, up ? above : NULL, &uu, &vv, z); }
        for (int i = 0; i < n; i++) { if (used) used[z[i]]++; (i < across ? y0 : y1)[at + i % across] = (uint8_t)z[i]; last.y[i / across] = z[i]; }
        u[c] = (uint8_t)uu; v[c] = (uint8_t)vv; if (more) more[c] = (uint8_t)(uu >> 8 | vv >> 8 << 1);
        last.u = uu; last.v = vv; if (!o1) last.y[1] = last.y[0];
    }
    #undef HC_U
    #undef HC_V
    return bad;
}
static void hc_frame_in(const HcFilm *h, const HcBack *t, const uint8_t *from, uint8_t *to, int64_t *used) {
    const int H = h->H, cells = hc_cells(h->W, h->sx), wide = h->W + h->pad; const int64_t all = (int64_t)cells * hc_cells(H, h->sy); uint8_t *const u = to + hc_first(h), *const v = u + all, *const more = v + all;
    for (int y = 0; y < H; y += 1 + h->sy) {
        const int64_t c = (int64_t)(y >> h->sy) * cells; const int two = h->sy && y + 1 < H;
        hc_rows_in(h, t, from + y * h->line, two ? from + (y + 1) * h->line : NULL, to + (int64_t)y * wide, to + (int64_t)(y + two) * wide, u + c, v + c, hc_ninth(h) ? more + c : NULL, y > 0, used);
        for (int i = 0; i <= two && h->pad; i++) memcpy(to + (int64_t)(y + i) * wide + h->W, from + (y + i + 1) * h->line - h->pad, (size_t)h->pad);
    }
}
// Which brightness do the cells of a frame need? From one row of cells of t->step, others in each frame
static void hc_needs(const HcFilm *h, const HcBack *t, const uint8_t *from, int frame, uint8_t *room, int64_t *used) {
    const int cells = hc_cells(h->W, h->sx), down = 1 + h->sy; uint8_t *const u = room + 2 * h->W, *const v = u + cells;
    for (int y = frame % t->step * down; y < h->H; y += t->step * down) { const int two = h->sy && y + 1 < h->H; hc_rows_in(h, t, from + y * h->line, two ? from + (y + 1) * h->line : NULL, room, room + (two ? h->W : 0), u, v, hc_ninth(h) ? v + cells : NULL, 0, used); }
}
static void hc_choose(HcFilm *h, HcBack *t, int64_t *used) {             // the table of a film: those that are needed most often, if there are too many
    int64_t least_ = 1; int n = 0;
    for (int i = 0, last = -1; i < t->ny; i++) {         // one between the others that hardly occurs would make all steps across it larger. To tell its pixels one by one costs less
        if (t->on[i]) { last = i; continue; }
        int next = i; while (next < t->ny && !t->on[next]) next++;
        const int64_t near = (last < 0 ? 0 : used[last]) + (next == t->ny ? 0 : used[next]); if (used[i] < near / 8) used[i] = 0;
    }
    for (int64_t step = INT64_MAX / 4 + 1; step; step >>= 1) { n = 0; for (int i = 0; i < t->ny; i++) n += used[i] >= least_ + step; if (n > HC_MOST) least_ += step; }
    n = 0; for (int i = 0; i < t->ny; i++) n += used[i] >= least_;
    if (n > HC_MOST) least_++;
    h->ny = 0; for (int i = 0; i < t->ny; i++) if (used[i] >= least_) h->y[h->ny++] = t->y[i];
    hc_grid(t, h->y, h->ny, h->low);
}

// ---------------------------------------------------------------- the lattice of differences
static void hc_fft(float complex *a, int n, int step) {   // n: a power of 2
    for (int i = 1, j = 0; i < n; i++) { int b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { const float complex t = a[i * step]; a[i * step] = a[j * step]; a[j * step] = t; } }
    for (int m = 2; m <= n; m *= 2) {
        const float complex w0 = cexpf(-2 * (float)M_PI * I / (float)m); float complex w = 1;
        for (int k = 0; k < m / 2; k++, w *= w0) for (int i = k; i < n; i += m) { const float complex t = w * a[(i + m / 2) * step], s = a[i * step]; a[i * step] = s + t; a[(i + m / 2) * step] = s - t; }
    }
}
typedef struct { int16_t d1, d2, u, v; float n; } HcPoint;
typedef struct { double w[2][2], at[2]; } HcWaves;       // u = w[0][0] d1 + w[0][1] d2 + at[0]
// How well do whole numbers fit, and the waves that fit best to them. reach: only points so near to 0
static double hc_off(const HcWaves *w, const HcPoint *p, int n) {        // how far are the points from the waves' tops, on average?
    double off = 0, all = 0;
    for (int i = 0; i < n; i++) { for (int q = 0; q < 2; q++) { const double v = w->w[q][0] * p[i].d1 + w->w[q][1] * p[i].d2 + w->at[q]; off += p[i].n * fabs(v - nearbyint(v)); } all += 2 * p[i].n; }
    return off / all;
}
// The tables for given waves: d1 = (bu - gu)[u] - gv[v], d2 = (rv - gv)[v] - gu[u]. Each pair of tables is fitted as if their entries were any numbers, which leaves nothing over if the points are where they belong, and then rounded.
// Returns the share of the points that they explain, by what those count
enum { HC_SPAN = 512 };
typedef struct { int lo[2], n[2]; int a[4][HC_SPAN]; } HcTables;       // a: bu - gu, gv, rv - gv, gu
static int hc_root(int *up, int i) { while (up[i] != i) i = up[i] = up[up[i]]; return i; }
static void hc_fit(const HcPoint *p, int n, const HcTables *t, int which, double *a, double *b, int *ia, int *ib) {     // d = a[one] - b[other]
    enum { ROUNDS = 6, STEPS = 40 };
    const int na = t->n[which], nb = t->n[!which]; double *const sum = got(malloc(sizeof(double) * 4 * HC_SPAN)), *const all = sum + 2 * HC_SPAN;
    #define HC_ONE(i) ((which ? p[i].v : p[i].u) - t->lo[which])
    #define HC_TWO(i) ((which ? p[i].u : p[i].v) - t->lo[!which])
    #define HC_D(i) (which ? p[i].d2 : p[i].d1)
    for (int r = 0; r < ROUNDS; r++) {
        const double far = r < 2 ? 3 : r < 4 ? 1.2 : 0.7;     // points in the wrong place are left out bit by bit
        for (int s = 0; s < STEPS; s++) for (int k = 0; k < 2; k++) {
            memset(sum, 0, sizeof(double) * 4 * HC_SPAN);
            for (int i = 0; i < n; i++) { const int x = HC_ONE(i), y = HC_TWO(i); const double e = HC_D(i) - a[x] + b[y]; if (fabs(e) > far) continue; if (k) sum[y] -= p[i].n * e, all[y] += p[i].n; else sum[x] += p[i].n * e, all[x] += p[i].n; }
            double *const to = k ? b : a; const int m = k ? nb : na; for (int i = 0; i < m; i++) if (all[i] > 0) to[i] += sum[i] / all[i];
        }
    }
    // Both may be larger by the same number, for each part of the values that nothing ties to the others
    int up[2 * HC_SPAN]; for (int i = 0; i < 2 * HC_SPAN; i++) up[i] = i;
    for (int i = 0; i < n; i++) { const int x = HC_ONE(i), y = HC_TWO(i); if (fabs(HC_D(i) - a[x] + b[y]) < 0.5) up[hc_root(up, x)] = hc_root(up, HC_SPAN + y); }
    double c[2 * HC_SPAN] = {0}, d[2 * HC_SPAN] = {0};
    for (int i = 0; i < n; i++) { const int x = HC_ONE(i), y = HC_TWO(i), q = hc_root(up, x); if (fabs(HC_D(i) - a[x] + b[y]) < 0.5) c[q] += p[i].n * cos(2 * M_PI * b[y]), d[q] += p[i].n * sin(2 * M_PI * b[y]); }
    for (int k = 0; k < 2; k++) for (int i = 0; i < (k ? nb : na); i++) { const int q = hc_root(up, k ? HC_SPAN + i : i); const double by = c[q] || d[q] ? atan2(d[q], c[q]) / (2 * M_PI) : 0; (k ? ib : ia)[i] = (int)nearbyint((k ? b : a)[i] - by); }
    free(sum);
    #undef HC_ONE
    #undef HC_TWO
    #undef HC_D
}
static double hc_vote(const HcWaves *w, HcPoint *p, int n, HcTables *t) {
    double N[2][2]; const double det = w->w[0][0] * w->w[1][1] - w->w[0][1] * w->w[1][0]; if (fabs(det) < 0.02) return 0;
    N[0][0] = w->w[1][1] / det; N[0][1] = -w->w[0][1] / det; N[1][0] = -w->w[1][0] / det; N[1][1] = w->w[0][0] / det;      // d1 = N[0][0] u + N[0][1] v
    int lo[2] = {1 << 20, 1 << 20}, hi[2] = {-(1 << 20), -(1 << 20)};
    for (int i = 0; i < n; i++) { const int k[2] = {(int)nearbyint(w->w[0][0] * p[i].d1 + w->w[0][1] * p[i].d2 + w->at[0]), (int)nearbyint(w->w[1][0] * p[i].d1 + w->w[1][1] * p[i].d2 + w->at[1])}; for (int q = 0; q < 2; q++) { if (k[q] < lo[q]) lo[q] = k[q]; if (k[q] > hi[q]) hi[q] = k[q]; } p[i].u = (int16_t)k[0]; p[i].v = (int16_t)k[1]; }
    for (int q = 0; q < 2; q++) { t->lo[q] = lo[q] - 1; t->n[q] = hi[q] - lo[q] + 3; if (t->n[q] > HC_SPAN) return 0; }
    const double z1 = -(N[0][0] * w->at[0] + N[0][1] * w->at[1]), z2 = -(N[1][0] * w->at[0] + N[1][1] * w->at[1]); double a[4][HC_SPAN];
    for (int i = 0; i < t->n[0]; i++) a[0][i] = N[0][0] * (i + t->lo[0]) + z1, a[3][i] = -N[1][0] * (i + t->lo[0]);
    for (int i = 0; i < t->n[1]; i++) a[1][i] = -N[0][1] * (i + t->lo[1]), a[2][i] = N[1][1] * (i + t->lo[1]) + z2;
    double good = 0, all = 0; for (int i = 0; i < n; i++) all += p[i].n;
    for (int turn = 0; turn < 4; turn++) {
        hc_fit(p, n, t, 0, a[0], a[1], t->a[0], t->a[1]); hc_fit(p, n, t, 1, a[2], a[3], t->a[2], t->a[3]);
        const double was = good; good = 0;
        for (int i = 0; i < n; i++) {                    // where a point isn't as the tables say, one of those beside it may be
            int bu = p[i].u, bv = p[i].v, ok = 0;
            for (int e = 0; e < 9 && !ok; e++) {
                static const int8_t E[9][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}}; const int u = p[i].u - t->lo[0] + E[e][0], v = p[i].v - t->lo[1] + E[e][1];
                if (u >= 0 && u < t->n[0] && v >= 0 && v < t->n[1] && t->a[0][u] - t->a[1][v] == p[i].d1 && t->a[2][v] - t->a[3][u] == p[i].d2) ok = 1, bu = u + t->lo[0], bv = v + t->lo[1];
            }
            if (ok) good += p[i].n, p[i].u = (int16_t)bu, p[i].v = (int16_t)bv;
        }
        if (good >= all || good <= was) break;
    }
    return all > 0 ? good / all : 0;
}
// The waves that fit best to what stands in s[], 512 x 512 numbers. least: how high they have to be
typedef struct { double x, y, at, v; } HcPeak;
static int hc_peaks(float complex *s, double least_, HcPeak *peak, int most) {
    enum { F = 512 };
    int peaks = 0;
    for (int i = 0; i < F; i++) hc_fft(s + i * F, F, 1);
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int i = 0; i < F; i++) hc_fft(s + i, F, F);
    #define HC_S(i, j) cabsf(s[((i) & 511) * F + ((j) & 511)])
    for (int i = 0; i <= F / 2; i++) for (int j = -F / 2; j < F / 2; j++) {
        if (i * i + j * j < 90 * 90) continue;           // the distribution's own shape
        const float v = HC_S(i, j); if (v < least_) continue;
        int top = 1; for (int a = -3; a <= 3 && top; a++) for (int b = -3; b <= 3; b++) if (HC_S(i + a, j + b) > v || (HC_S(i + a, j + b) == v && (a < 0 || (!a && b < 0)))) { top = 0; break; }
        if (!top) continue;
        const float l = HC_S(i - 1, j), r = HC_S(i + 1, j), d = HC_S(i, j - 1), u = HC_S(i, j + 1);
        const double x = i + (l - 2 * v + r < 0 ? 0.5 * (l - r) / (l - 2 * v + r) : 0), y = j + (d - 2 * v + u < 0 ? 0.5 * (d - u) / (d - 2 * v + u) : 0);
        int at = peaks < most ? peaks++ : most; if (at == most) { if (peak[most - 1].v >= v) continue; at = most - 1; }
        for (; at && peak[at - 1].v < v; at--) peak[at] = peak[at - 1];
        peak[at] = (HcPeak){x / F, y / F, cargf(s[(i & 511) * F + (j & 511)]) / (2 * M_PI), v};
    }
    #undef HC_S
    return peaks;
}
// The wave next to a peak that fits the points best. The spectrum has steps of 1/512, and half of one is much at the points that are far out
static void hc_sharpen(HcPeak *k, const HcPoint *p, int n) {
    enum { WIDE = 2 * HC_FAR + 1 };
    static const int8_t TO[5][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    double best = -1, x = k->x, y = k->y;
    for (double step = 0.001; step > 0.000002; ) {
        int to = 0; const double x0 = x, y0 = y;
        for (int i = best < 0 ? 0 : 1; i < 5; i++) {
            float a[2][WIDE], b[2][WIDE]; double re = 0, im = 0; const double fx = 2 * M_PI * (x0 + step * TO[i][0]), fy = 2 * M_PI * (y0 + step * TO[i][1]);
            for (int d = 0; d < WIDE; d++) a[0][d] = (float)cos(fx * (d - HC_FAR)), a[1][d] = (float)sin(fx * (d - HC_FAR)), b[0][d] = (float)cos(fy * (d - HC_FAR)), b[1][d] = (float)sin(fy * (d - HC_FAR));
            for (int j = 0; j < n; j++) { const int c = p[j].d1 + HC_FAR, d = p[j].d2 + HC_FAR; re += p[j].n * (a[0][c] * b[0][d] - a[1][c] * b[1][d]); im += p[j].n * (a[0][c] * b[1][d] + a[1][c] * b[0][d]); }
            const double v = re * re + im * im; if (v > best) best = v, to = i, x = x0 + step * TO[i][0], y = y0 + step * TO[i][1], k->at = -atan2(im, re) / (2 * M_PI);
        }
        if (!to) step /= 2;
    }
    k->x = x; k->y = y;
}
// Two waves that may span the lattice: which one is the first doesn't matter, as long as only one of both orders is tried. On whole numbers a wave and the same one plus 1 along an axis can't be told apart. So one of about 1/2
// may as well be one of -1/2, which is tried too: other & 1 for the first one, other & 2 for the second. tried: those that came before; 0 if this is none, or one of these
typedef struct { HcWaves w[256]; int n; } HcTried;
static int hc_new(HcTried *tried, const HcWaves *w) {
    for (int i = 0; i < tried->n; i++) { double far = 0; for (int k = 0; k < 2; k++) for (int c = 0; c < 2; c++) far += fabs(tried->w[i].w[k][c] - w->w[k][c]); if (far < 0.004) return 0; }
    if (tried->n < 256) tried->w[tried->n++] = *w;
    return 1;
}
static int hc_other(HcWaves *w, int other) {
    for (int k = 0; k < 2; k++) if (other >> k & 1) { const int c = fabs(w->w[k][0]) > fabs(w->w[k][1]) ? 0 : 1; if (fabs(w->w[k][c]) < 0.46) return 0; w->w[k][c] -= w->w[k][c] > 0 ? 1 : -1; }
    const double det = fabs(w->w[0][0] * w->w[1][1] - w->w[0][1] * w->w[1][0]);
    if (det < 0.08 || det > 0.6 || fabs(w->w[0][0]) < fabs(w->w[0][1]) || fabs(w->w[1][1]) < fabs(w->w[1][0])) return 0;
    for (int k = 0; k < 2; k++) if (w->w[k][k] < 0) { w->at[k] = -w->at[k]; for (int c = 0; c < 2; c++) w->w[k][c] = -w->w[k][c]; }
    return 1;
}
static int hc_pair(const HcPeak *a, const HcPeak *b, int other, HcWaves *w) {
    *w = (HcWaves){{{a->x, a->y}, {b->x, b->y}}, {a->at, b->at}};
    for (int k = 0; k < 2; k++) for (int c = 0; c < 2; c++) w->w[k][c] -= nearbyint(w->w[k][c]);
    return hc_other(w, other);
}
// count: how often each pair of differences occurs, (d1 + 255) * 512 + d2 + 255. Returns 0 if there is no such lattice
static int hc_lattice(const uint32_t *count, HcTables *t, double *explained, HcWaves *waves) {
    enum { F = 512, PEAKS = 10 };
    HcPoint *p = NULL; int n = 0; for (int i = 0; i < F * F; i++) n += count[i] != 0;
    *explained = 0;
    if (n < 24) return 0;
    p = got(malloc((size_t)n * sizeof *p)); n = 0;
    float complex *const s = got(calloc(F * F, sizeof *s)); double all = 0; HcPeak peak[PEAKS];
    for (int i = 0; i < F * F; i++) if (count[i]) { p[n] = (HcPoint){(int16_t)((i >> 9) - 255), (int16_t)((i & 511) - 255), 0, 0, 1 + log2f((float)count[i])}; s[(p[n].d1 & 511) * F + (p[n].d2 & 511)] = p[n].n; all += p[n].n; n++; }
    const int peaks = hc_peaks(s, 0.2 * all, peak, PEAKS);
    free(s);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int i = 0; i < peaks; i++) hc_sharpen(peak + i, p, n);
    if (SWITCH("FAST_DEBUG")) { fprintf(stderr, "hidden: %d pairs of differences, peaks", n); for (int i = 0; i < peaks; i++) fprintf(stderr, " (%.4f %.4f) %.2f", peak[i].x, peak[i].y, peak[i].v / all); fprintf(stderr, "\n"); }
    // Two of the peaks span the lattice of waves. Many pairs do, but only with the right one do the tables explain all. Colors that were rounded at last are explained to three quarters by it, and to 0.6
    // at most by others. But others came to 0.76 where each part was rounded, and so some more are tried until one explains nearly all
    enum { ENOUGH = 70, ALL = 90 };
    double best = 0; HcTables *const one = got(malloc(sizeof *one)); HcPoint *const q = got(malloc((size_t)n * sizeof *q));
    HcTried *const tried = got(calloc(1, sizeof *tried));
    #define HC_ON (best * 100 < ENOUGH || (best * 100 < ALL && more > 0))
    int more = 6; for (int i = 0; i < peaks && HC_ON; i++) for (int j = 0; j < 4 * peaks && HC_ON; j++) if (i != j >> 2) {
        HcWaves w; if (!hc_pair(peak + i, peak + (j >> 2), j & 3, &w)) continue;
        if (!hc_new(tried, &w)) continue;
        const double off = hc_off(&w, p, n); if (off > 0.23) continue;          // 0.25 by chance
        more -= best * 100 >= ENOUGH; memcpy(q, p, (size_t)n * sizeof *q); const double is = hc_vote(&w, q, n, one);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden: waves %.4f %.4f + %.3f and %.4f %.4f + %.3f, off by %.3f, explain %.5f\n", w.w[0][0], w.w[0][1], w.at[0], w.w[1][0], w.w[1][1], w.at[1], off, is);
        if (is > best) best = is, *t = *one, *waves = w;
    }
    #undef HC_ON
    free(one); free(q); free(p); free(tried);
    *explained = best;
    return best > 0.9;                                   // (some programs make the last rows otherwise)
}

// The entries of a table before the first and after the last one that occurs, from i0 to i1: on the line that makes the most of the others when it's rounded
static void hc_line(int32_t *a, int n, int i0, int i1) {
    double sx = 0, sy = 0, xx = 0, xy = 0; const int m = i1 - i0 + 1; if (m < 8) { for (int i = 0; i < n; i++) if (i < i0 || i > i1) a[i] = a[i < i0 ? i0 : i1]; return; }
    for (int i = i0; i <= i1; i++) sx += i, sy += a[i], xx += (double)i * i, xy += (double)i * a[i];
    const double b = (m * xy - sx * sy) / (m * xx - sx * sx), c = (sy - b * sx) / m; int most = -1; double by = 0;
    for (int q = -16; q <= 16; q++) { int fit = 0; for (int i = i0; i <= i1; i++) fit += a[i] == (int)floor(b * i + c + 0.5 + q / 32.0); if (fit > most) most = fit, by = q / 32.0; }
    for (int i = 0; i < n; i++) if (i < i0 || i > i1) a[i] = (int32_t)floor(b * i + c + 0.5 + by);
}

// Brightness was a whole number from 0 on, times a slope, and rounded. So the values that occur lie on a line, with the same gaps all over. Which one? Those of clipped colors, which nobody
// has seen, lie on it too. on[]: 1 where it has a value, by brightness + HC_ZERO. Returns 0 if there is no such line
static int hc_steps(const int64_t *often, uint8_t *on) {
    enum { NEAR = 8 };
    int lo = 0, hi = HC_Y - 1; double slope = 0, first = 0, best = 0, some = 0, is[HC_Y] = {0};
    while (lo < HC_Y && !often[lo]) lo++;
    while (hi > lo && !often[hi]) hi--;
    for (int i = lo; i <= hi; i++) if (often[i]) {       // a value that is much rarer than those around it comes from an entry of the tables that is off by one
        int64_t sum = 0; int n = 0; for (int j = i - NEAR; j <= i + NEAR; j++) if (j >= lo && j <= hi && j != i && often[j]) sum += often[j], n++;
        const double part = n ? 4.0 * (double)often[i] * n / (double)sum : 0; is[i] = part > 1 ? 1 : part; some += is[i];
    }
    if (some < 24) return 0;
    for (int fine = 0; fine < 3; fine++) {               // each value that is hit counts, and each that is missing costs
        static const double REACH[3] = {0.7, 0.0012, 0.0002}, BY[3] = {0.001, 0.0001, 0.00002}; const double about = fine ? slope : 1.7; const int parts = fine < 2 ? 24 : 160;
        for (double k = about - REACH[fine]; k <= about + REACH[fine]; k += BY[fine]) for (int o = 0; o < parts; o++) {
            const double from = lo - k + o * k / parts; double sum = -2 * some; if (k < 0.99) continue;
            for (double v = from; v < hi + 0.5; v += k) { const int i = (int)floor(v + 0.5); if (i >= lo && i <= hi) sum += 4 * is[i] - 1; }
            if (sum > best) best = sum, slope = k, first = from;
        }
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: brightness in steps of %.4f, %.1f of at most %.1f\n", slope, best, some);
    if (best < some - some / 8) return 0;
    memset(on, 0, HC_Y);
    for (double v = first; v > -1; v -= slope) { const int i = (int)floor(v + 0.5); if (i >= 0 && i < HC_Y) on[i] = 1; }
    for (double v = first; v < HC_Y; v += slope) { const int i = (int)floor(v + 0.5); if (i >= 0 && i < HC_Y) on[i] = 1; }
    for (int i = lo; i <= hi; i++) if (is[i] > 0.1) on[i] = 1;
    return 1;
}

// The differences don't say which of the three colors has something from both planes, and which one from the first or the second only. Six ways give the same differences, but only one of them the
// brightness, which changes least from cell to cell; the others add the planes to it
static const int8_t HC_WAYS[6][4] = {                    // the first color is brightness and so many times a[3][u], a[0][u], a[1][v], a[2][v]
    {1, 0, 1, 0}, {0, -1, 0, -1}, {0, 0, 0, -1}, {1, 0, 0, 0}, {0, 0, 1, 0}, {0, -1, 0, 0}};
static const uint8_t HC_WHO[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}, {1, 0, 2}, {2, 1, 0}, {2, 0, 1}};           // the color that has something from both planes, from the first, from the second
static inline int hc_from(const HcTables *s, int way, int u, int v) { const int8_t *const w = HC_WAYS[way]; return w[0] * s->a[3][u] + w[1] * s->a[0][u] + w[2] * s->a[1][v] + w[3] * s->a[2][v]; }
// What each color gets from the first plane (k = 0) or the second one, less what brightness has: c: which of the three colors
static inline int hc_adds_of(const HcTables *s, int way, int c, int k, int i) {
    const int8_t *const w = HC_WAYS[way]; const int is = k ? w[2] * s->a[1][i] + w[3] * s->a[2][i] : w[0] * s->a[3][i] + w[1] * s->a[0][i];
    return is + (c == 1 ? (k ? -s->a[1][i] : s->a[0][i]) : c == 2 ? (k ? s->a[2][i] : -s->a[3][i]) : 0);
}

// ---------------------------------------------------------------- colors that were added first, and rounded at last
typedef struct { uint8_t x[4][3]; int n, u, v, y[4]; double d1, d2; } HcSome;          // a cell, the samples that it was made from, and the means of its differences
typedef struct { double k[8]; int who[3]; } HcReal;      // a step of brightness, and for the color that has something from both planes (who[0]): what each adds, and a constant; for those with one of them: what that adds, and a constant
enum { HC_SOMES = 1 << 13, HC_LATE = 1 << 12 };          // pairs of cells side by side; cells that are added later
static int hc_solve(double A[8][8], double *b, int n) {
    for (int i = 0; i < n; i++) {
        int m = i; for (int r = i + 1; r < n; r++) if (fabs(A[r][i]) > fabs(A[m][i])) m = r;
        if (fabs(A[m][i]) < 1e-12) return 0;
        if (m != i) { for (int c = 0; c < n; c++) { const double t = A[i][c]; A[i][c] = A[m][c]; A[m][c] = t; } const double t = b[i]; b[i] = b[m]; b[m] = t; }
        for (int r = 0; r < n; r++) if (r != i) { const double q = A[r][i] / A[i][i]; for (int c = i; c < n; c++) A[r][c] -= q * A[i][c]; b[r] -= q * b[i]; }
    }
    for (int i = 0; i < n; i++) b[i] /= A[i][i];
    return 1;
}
static const uint8_t HC_WHERE[3][4] = {{0, 1, 2, 3}, {0, 4, 4, 5}, {0, 6, 6, 7}};      // which of the numbers count for each color
static inline double hc_adds_real(const HcReal *m, int role, double u, double v) { const double *const k = m->k; return role == 0 ? k[1] * u + k[2] * v + k[3] : role == 1 ? k[4] * u + k[5] : k[6] * v + k[7]; }
// What brightness has each pixel? Returns how many pixels are made exactly. *miss: by how much the others miss their numbers
static int hc_level_of(const HcReal *m, HcSome *s, double *miss) {
    double add[3], far = 0; int good = 0; for (int r = 0; r < 3; r++) add[r] = hc_adds_real(m, r, s->u, s->v);
    for (int j = 0; j < s->n; j++) {
        double lo = -1e9, hi = 1e9; for (int r = 0; r < 3; r++) { const double v = s->x[j][m->who[r]] - add[r]; if (v > lo) lo = v; if (v + 1 < hi) hi = v + 1; }
        const int y = s->y[j] = (int)floor((lo + hi) / 2 / m->k[0] + 0.5); int ok = 1;
        for (int r = 0; r < 3; r++) { const double is = m->k[0] * y + add[r], x = s->x[j][m->who[r]]; ok &= (int)floor(is) == s->x[j][m->who[r]]; if (is < x) far += x - is; else if (is > x + 1) far += is - x - 1; }
        good += ok;
    }
    *miss = far;
    return good;
}
// The same with the samples next to those that the waves gave, if a pixel comes out otherwise: the means of the differences are rounded themselves
static int hc_level_near(const HcReal *m, HcSome *s, double *miss) {
    double far, is; int good = hc_level_of(m, s, &far); const int u = s->u, v = s->v;
    for (int k = 0; k < 9 && good < s->n; k++) { HcSome a = *s; a.u = u + k / 3 - 1; a.v = v + k % 3 - 1; const int now_ = hc_level_of(m, &a, &is); if (now_ == s->n || is < far) far = is, good = now_, *s = a; }
    *miss = far;
    return good;
}
static int hc_level(const HcReal *m, HcSome *s, int n) {
    int64_t good = 0;
#pragma omp parallel for num_threads(g_threads) schedule(static) reduction(+ : good)
    for (int i = 0; i < n; i++) { double miss; good += hc_level_near(m, s + i, &miss); }
    return (int)good;
}
typedef struct { double A[8][8], b[8], all; } HcSums;
// margin < 0: the numbers that leave the least squares, for all pixels that aren't far off. Otherwise those that round as few as possible the wrong way: a step of Newton's method on the squares of what is missing. Returns how
// much is missing at all
static double hc_step(HcReal *m, const HcSome *s, int n, double margin) {
    enum { PART = 1024 };
    const int parts = (n + PART - 1) / PART; HcSums *const part = got(calloc((size_t)parts + 1, sizeof *part)), sum = {0};
#pragma omp parallel for num_threads(g_threads) schedule(static)
    for (int p = 0; p < parts; p++) for (int i = p * PART; i < n && i < (p + 1) * PART; i++) {
        HcSums *const z = part + p;
        double add[3]; for (int r = 0; r < 3; r++) add[r] = hc_adds_real(m, r, s[i].u, s[i].v);
        for (int j = 0; j < s[i].n; j++) for (int r = 0; r < 3; r++) {
            const double is = m->k[0] * s[i].y[j] + add[r], c = s[i].x[j][m->who[r]]; double e = c + 0.5 - is;
            if (margin >= 0) { e = e > 0.5 - margin ? e - 0.5 + margin : e < margin - 0.5 ? e + 0.5 - margin : 0; if (e == 0 || fabs(e) > 0.45) continue; }          // (what isn't of the film is off by more)
            else if (fabs(e) > 0.9) continue;
            const double x[4] = {s[i].y[j], r == 2 ? s[i].v : s[i].u, s[i].v, 1}; const uint8_t *const w = HC_WHERE[r]; z->all += fabs(e);
            for (int a = 0; a < 4; a++) { if (r && a == 2) continue; z->b[w[a]] += x[a] * e; for (int d = 0; d < 4; d++) if (!r || d != 2) z->A[w[a]][w[d]] += x[a] * x[d]; }
        }
    }
    for (int p = 0; p < parts; p++) for (size_t i = 0; i < sizeof sum / sizeof(double); i++) ((double *)&sum)[i] += ((const double *)(part + p))[i];       // one after the other, so it comes out the same on any number of threads
    free(part);
    for (int i = 0; i < 8; i++) sum.A[i][i] += 1e-6;
    if (sum.all > 0 && hc_solve(sum.A, sum.b, 8)) for (int i = 0; i < 8; i++) m->k[i] += sum.b[i];
    return sum.all;
}
static uint64_t hc_random(uint64_t *z) { *z += 0x9E3779B97F4A7C15u; const uint64_t q = (*z ^ *z >> 31) * 0xBF58476D1CE4E5B9u; return q ^ q >> 29; }
// The step of brightness, as the wave that fits best to where the pixels are, or 1
static double hc_wave(const double *y, int n) {
    enum { N = 1 << 14, NEAR = 32 };                     // in parts of 1/16
    float complex *const s = got(calloc(N, sizeof *s)); int32_t *const at = got(calloc(N + 1, sizeof *at)); double mean = 0; int best = 0, many = 0;
    for (int i = 0; i < n; i++) { const int k = (int)((y[i] + HC_ZERO) * 16); if (k >= 0 && k < N) at[k + 1]++; }
    for (int i = 0; i < N; i++) at[i + 1] += at[i];
    for (int i = NEAR; i < N - NEAR; i++) { const double near = (at[i + NEAR] - at[i - NEAR]) / (2.0 * NEAR); if (near > 0.5) s[i] = (float)((at[i + 1] - at[i]) / (near + 1) - 1); }
    hc_fft(s, N, 1);
    for (int i = 390; i < 1009; i++) { const float v = cabsf(s[i]); mean += v * v; many++; if (!best || v > cabsf(s[best])) best = i; }       // steps of 1.015 to 2.6
    const double v = cabsf(s[best]), top = v / sqrt(mean / many), l = cabsf(s[best - 1]), r = cabsf(s[best + 1]), x = best + (l - 2 * v + r < 0 ? 0.5 * (l - r) / (l - 2 * v + r) : 0);
    free(s); free(at);
    return top > 4 ? 1024 / x : 1;
}
// The way from the samples of the cells to colors, if there is one. s: 2 n cells, always two side by side. hint: waves[] are known already, but for a little
static int hc_real(HcSome *s, int n, const uint32_t *count, int hint, HcReal *m, HcWaves *waves) {
    enum { F = 512, PEAKS = 16, FEW = 1024, NEAR = 4, PAIRS = 12 };
    // Around each pair of differences: how much more often does it occur than those near it?
    float complex *const f = got(calloc(F * F, sizeof *f)); int64_t *const sum = got(calloc((F + 1) * (F + 1), sizeof *sum)); double all = 0;
    for (int i = 0; i < F; i++) for (int j = 0; j < F; j++) sum[(i + 1) * (F + 1) + j + 1] = count[i * F + j] + sum[i * (F + 1) + j + 1] + sum[(i + 1) * (F + 1) + j] - sum[i * (F + 1) + j];
    for (int i = NEAR; i < F - NEAR - 1; i++) for (int j = NEAR; j < F - NEAR - 1; j++) {
        const int64_t near = sum[(i + NEAR + 1) * (F + 1) + j + NEAR + 1] - sum[(i - NEAR) * (F + 1) + j + NEAR + 1] - sum[(i + NEAR + 1) * (F + 1) + j - NEAR] + sum[(i - NEAR) * (F + 1) + j - NEAR]; if (near < 8) continue;
        const double v = count[i * F + j] / ((double)near / ((2 * NEAR + 1) * (2 * NEAR + 1)) + 0.5) - 1, w = v < 4 ? v : 4; f[((i - 255) & 511) * F + ((j - 255) & 511)] = (float)w; all += w * w;
    }
    free(sum);
    HcPeak peak[PEAKS]; const int peaks = hc_peaks(f, 5 * sqrt(all), peak, PEAKS); free(f);
    if (SWITCH("FAST_DEBUG")) { fprintf(stderr, "hidden, rounded at last: %d peaks", peaks); for (int i = 0; i < peaks; i++) fprintf(stderr, " (%.4f %.4f) %.1f", peak[i].x, peak[i].y, peak[i].v / sqrt(all)); fprintf(stderr, "\n"); }
    // The pairs of waves to which the means of the differences fit best
    struct { double off; HcWaves w; } pair[PAIRS]; int pairs = 0;
    HcTried *const tried = got(calloc(1, sizeof *tried));
    for (int i = hint ? -1 : 0; i < peaks; i++) for (int j = 0; j < (i < 0 ? 4 : 4 * peaks); j++) {
        HcWaves w = *waves; if (i < 0 ? !hc_other(&w, j) : i == j >> 2 || !hc_pair(peak + i, peak + (j >> 2), j & 3, &w)) continue;
        double off = 1; static const double REACH[] = {12, 24, 48, 96, 160, 255, 255, 255};
        for (int k = 0; k < 2; k++) { double c = 0, d = 0; for (int q = 0; q < 2 * n; q++) { const double a = 2 * M_PI * (w.w[k][0] * s[q].d1 + w.w[k][1] * s[q].d2); c += cos(a); d -= sin(a); } w.at[k] = atan2(d, c) / (2 * M_PI); }
        for (int r = 0; r < 8; r++) {
            double A[8][8] = {{0}}, b[2][8] = {{0}}; int many = 0; off = 0;
            for (int q = 0; q < 2 * n; q++) {
                if (fabs(s[q].d1) > REACH[r] || fabs(s[q].d2) > REACH[r]) continue;
                const double x[3] = {s[q].d1, s[q].d2, 1}; double z[2]; int ok = 1; many++;
                for (int k = 0; k < 2; k++) { const double v = w.w[k][0] * x[0] + w.w[k][1] * x[1] + w.at[k]; z[k] = nearbyint(v); off += fabs(v - z[k]) / 2; ok &= fabs(v - z[k]) < 0.4; }
                if (ok) for (int a = 0; a < 3; a++) { for (int c = 0; c < 3; c++) A[a][c] += x[a] * x[c]; for (int k = 0; k < 2; k++) b[k][a] += x[a] * z[k]; }
            }
            off /= many ? many : 1; if (many < 64) continue;
            for (int k = 0; k < 2; k++) { double B[8][8]; memcpy(B, A, sizeof B); for (int a = 0; a < 3; a++) B[a][a] += 1e-3; if (hc_solve(B, b[k], 3)) w.w[k][0] = b[k][0], w.w[k][1] = b[k][1], w.at[k] = b[k][2]; }
        }
        const double det = fabs(w.w[0][0] * w.w[1][1] - w.w[0][1] * w.w[1][0]); if (off > 0.21 || det < 0.08 || det > 0.6 || !hc_new(tried, &w)) continue;
        int at = pairs < PAIRS ? pairs++ : PAIRS; if (at == PAIRS) { if (pair[PAIRS - 1].off <= off) continue; at = PAIRS - 1; }
        if (i < 0) off = 0;                              // this one first
        for (; at && pair[at - 1].off > off; at--) pair[at] = pair[at - 1];
        pair[at].off = off; pair[at].w = w;
    }
    free(tried);
    double best = 0; double *const y = got(malloc((size_t)n * 8 * sizeof *y));
    for (int p = 0; p < pairs && best < 0.9; p++) {
        const HcWaves *const w = &pair[p].w; double A[8][8] = {{0}}, b[2][8] = {{0}};
        for (int q = 0; q < 2 * n; q++) {
            HcSome *const c = s + q; c->u = (int)floor(w->w[0][0] * c->d1 + w->w[0][1] * c->d2 + w->at[0] + 0.5); c->v = (int)floor(w->w[1][0] * c->d1 + w->w[1][1] * c->d2 + w->at[1] + 0.5);
            const double x[3] = {c->u, c->v, 1}; for (int a = 0; a < 3; a++) { for (int d = 0; d < 3; d++) A[a][d] += x[a] * x[d]; b[0][a] += x[a] * c->d1; b[1][a] += x[a] * c->d2; }
        }
        int ok = 1; for (int k = 0; k < 2; k++) { double B[8][8]; memcpy(B, A, sizeof B); ok &= hc_solve(B, b[k], 3); }
        if (!ok) continue;
        // d1 = a0 u - a1 v, d2 = a2 v - a3 u. The ways as in HC_WAYS
        const double a0 = b[0][0], a1 = -b[0][1], a2 = b[1][1], a3 = -b[1][0]; double cost[6] = {0}, add[6][2];
        for (int k = 0; k < 6; k++) add[k][0] = HC_WAYS[k][0] * a3 + HC_WAYS[k][1] * a0, add[k][1] = HC_WAYS[k][2] * a1 + HC_WAYS[k][3] * a2;
        for (int q = 0; q < n; q++) { const HcSome *const l = s + 2 * q, *const r = l + 1; const int du = r->u - l->u, dv = r->v - l->v; if (du || dv) for (int k = 0; k < 6; k++) cost[k] += log2(1 + fabs(r->x[0][0] - l->x[1][0] - add[k][0] * du - add[k][1] * dv)); }
        double least_ = cost[0]; for (int k = 1; k < 6; k++) if (cost[k] < least_) least_ = cost[k];
        for (int turn = 0; turn < 3 && best < 0.9; turn++) {
            int k = 0; for (int i = 1; i < 6; i++) if (cost[i] < cost[k]) k = i;
            if (cost[k] > 1.05 * least_) break;
            cost[k] = 1e30;
            const double au[3] = {add[k][0], add[k][0] + a0, add[k][0] - a3}, av[3] = {add[k][1], add[k][1] - a1, add[k][1] + a2}; HcReal now_ = {.who = {HC_WHO[k][0], HC_WHO[k][1], HC_WHO[k][2]}}; int many = 0;
            for (int q = 0; q < 2 * n; q++) for (int j = 0; j < s[q].n; j++) { double v = 0; for (int c = 0; c < 3; c++) v += s[q].x[j][c] + 0.5 - au[c] * s[q].u - av[c] * s[q].v; y[many++] = v / 3; }
            const double step = hc_wave(y, many);
            for (int one = step == 1; one < 2 && best < 0.9; one++) {
                HcReal r = now_; double c = 0, d = 0; const double by = one ? 1 : step; int few = 0, pixels = 0;
                for (int i = 0; i < many; i++) { const double a = 2 * M_PI * y[i] / by; c += cos(a); d += sin(a); }
                const double zero = atan2(d, c) / (2 * M_PI) * by;
                r.k[0] = by; r.k[1] = au[r.who[0]]; r.k[2] = av[r.who[0]]; r.k[4] = au[r.who[1]]; r.k[6] = av[r.who[2]]; r.k[3] = r.k[5] = r.k[7] = zero;
                for (; few < 2 * n && few < FEW; few++) pixels += s[few].n;
                for (int i = 0; i < 6; i++) hc_level(&r, s, few), hc_step(&r, s, few, -1);
                const double good = (double)hc_level(&r, s, few) / pixels;
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden, rounded at last: waves %.4f %.4f and %.4f %.4f, off by %.3f, way %d, step %.4f: %.4f of the pixels\n", w->w[0][0], w->w[0][1], w->w[1][0], w->w[1][1], pair[p].off, k, r.k[0], good);
                if (good > best) best = good, *m = r, *waves = *w;
            }
        }
    }
    free(y);
    return best > 0.8;
}
// By how much a cell's colors stay away from the next number, at least. Less than 0 if one comes out otherwise
static double hc_spare(const HcReal *m, const HcSome *s) {
    double add[3], least = 1; for (int r = 0; r < 3; r++) add[r] = hc_adds_real(m, r, s->u, s->v);
    for (int j = 0; j < s->n; j++) for (int r = 0; r < 3; r++) { const double v = m->k[0] * s->y[j] + add[r] - s->x[j][m->who[r]], d = v < 0.5 ? v : 1 - v; if (d < least) least = d; }
    return least;
}
// The numbers that round all of s right, if there are any. Returns the share of the pixels that come out exactly.
// After a few turns the numbers hardly move, so only those cells count that are near to coming out otherwise, or do
static double hc_exact(HcReal *m, HcSome *s, int n) {
    enum { FIRST = 4, TURNS = 12 };
    static const double MARGIN[] = {0.004, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00005, 0.00002, 0.00001}; int pixels = 0; for (int i = 0; i < n; i++) pixels += s[i].n;
    int good = hc_level(m, s, n); HcSome *const near = got(malloc((size_t)(n + 1) * sizeof *near));
    for (int k = 0; k < (int)(sizeof MARGIN / sizeof *MARGIN) && good > pixels / 10 * (k ? 8 : 6) && good < pixels; k++) {      // (0.96 come out right from the start where these numbers are right, and 0.99 after the first margin. Else it was 0.6 at most)
        HcSome *x = s; int some = n, all = pixels;
        for (int i = 0; i < TURNS; i++) {
            if (i == (k ? 0 : FIRST)) { x = near; some = all = 0; for (int q = 0; q < n; q++) if (hc_spare(m, s + q) < 4 * MARGIN[k]) { near[some++] = s[q]; all += s[q].n; } }
            const double miss = hc_step(m, x, some, MARGIN[k]); const int right = hc_level(m, x, some); if (right == all || miss == 0) break;
        }
        good = hc_level(m, s, n);
    }
    free(near);
    return (double)good / pixels;
}

// ---------------------------------------------------------------- is a film like that?
enum { HC_LOOK = 4096, HC_PAIRS = 1 << 14, HC_ELSE = 8, HC_ENOUGH = 1 << 19 };        // cells to look at first; pairs of cells side by side, that tell how smooth a brightness is; one cell of so many may be something else, as a logo or a text; as many cells tell all that has to be counted
// The pixels of a cell, by the ranks of their values
static inline int hc_cell(const HcFilm *h, const HcBack *t, const uint8_t *o, int x, int y, uint8_t (*to)[3]) {
    int n = 0; const int across = 1 + (h->sx && x + 1 < h->W), down = 1 + (h->sy && y + 1 < h->H);
    for (int j = 0; j < down; j++) for (int i = 0; i < across; i++, n++) for (int c = 0; c < 3; c++) to[n][c] = t->rank[o[h->at[c] + (y + j) * h->line + (int64_t)(x + i) * h->dx]];
    return n;
}
// How much do the differences vary within a cell? -1 if a color may be cut off. sum: of the differences
static inline int hc_apart(const HcFilm *h, const uint8_t (*x)[3], int n, int *sum) {
    const int top = hc_top(h); int cut = 0, lo[2] = {512, 512}, hi[2] = {-512, -512}; sum[0] = sum[1] = 0;
    for (int i = 0; i < n; i++) { for (int c = 0; c < 3; c++) cut |= !x[i][c] | (x[i][c] >= top); for (int k = 0; k < 2; k++) { const int d = x[i][k + 1] - x[i][0]; sum[k] += d; if (d < lo[k]) lo[k] = d; if (d > hi[k]) hi[k] = d; } }
    return cut ? -1 : hi[0] - lo[0] > hi[1] - lo[1] ? hi[0] - lo[0] : hi[1] - lo[1];
}
static inline int hc_mean(int sum, int n) { return (int)floor((double)sum / n + 0.5); }
static int hc_some_of(const HcFilm *h, const HcBack *t, const uint8_t *o, int x, int y, HcSome *s) {
    int sum[2]; s->n = hc_cell(h, t, o, x, y, s->x); const int far = hc_apart(h, (const uint8_t (*)[3])s->x, s->n, sum); s->d1 = (double)sum[0] / s->n; s->d2 = (double)sum[1] / s->n;
    return far == 0 || far == 1;
}
// A place in the film: the frame, and the first pixel of a cell that has another one to its right
static int hc_any(const VFound *f, const HcFilm *h, uint64_t *z, int *x, int *y) {       // -> the frame
    const uint64_t q = hc_random(z); *x = (int)((q >> 40) * (uint64_t)(h->W / 2 - 1) >> 24) * 2; *y = (int)((q >> 16 & 0xFFFFFF) * (uint64_t)(h->H / 2) >> 24) * 2;
    return (int)((hc_random(z) >> 32) * (uint64_t)f->frames >> 32);
}
static const uint8_t *hc_somewhere(const uint8_t *in, const VFound *f, const HcFilm *h, uint64_t *z, int *x, int *y) { return in + f->from[hc_any(f, h, z, x, y)]; }
static void hc_index(const HcFilm *h, HcBack *t) {       // from the differences back to the samples
    memset(t->of, 255, sizeof t->of);
    for (int i = 0; i < h->n[0]; i++) for (int j = 0; j < h->n[1]; j++) {
        int d[2]; for (int k = 0; k < 2; k++) d[k] = h->add[k + 1][0][i] - h->add[0][0][i] + h->add[k + 1][1][j] - h->add[0][1][j];
        if (abs(d[0]) <= HC_FAR && abs(d[1]) <= HC_FAR) t->of[HC_AT(d[0], d[1])] = HC_PAIR(i, j);
    }
}
// The tables for one of the six ways. at: where each color of the film begins. lo, n: which entries of the lattice's tables occur
static void hc_tables(HcFilm *h, HcBack *t, const HcTables *s, int way, const int *at, const int *lo, const int *n, int most) {
    const uint8_t *const who = HC_WHO[way];
    for (int c = 0; c < 3; c++) h->at[c] = at[who[c]];
    for (int q = 0; q < 2; q++) {
        const int more = (int)least(most, (HC_MOST - n[q]) / 2); h->n[q] = n[q] + 2 * more;          // some entries more on both sides, which only cells may need where a color is cut off
        for (int c = 0; c < 3; c++) { for (int i = 0; i < n[q]; i++) h->add[c][q][more + i] = hc_adds_of(s, way, who[c], q, lo[q] + i); hc_line(h->add[c][q], h->n[q], more, more + n[q] - 1); }
    }
    hc_index(h, t);
}
// Each part rounded by itself: the tables from a lattice of whole numbers. *hint: there is one, but the tables aren't whole numbers. Then the waves are right
static int hc_parts(const uint8_t *in, const VFound *f, HcFilm *h, HcBack *t, const uint32_t *count, int64_t same, HcWaves *waves, int *hint) {
    HcTables *const s = got(calloc(1, sizeof *s)); const int gray = count[HC_AT(0, 0)] == same, at[3] = {h->at[0], h->at[1], h->at[2]}; double explained = 0; int lo[2] = {HC_SPAN, HC_SPAN}, hi[2] = {-1, -1}, is = 0, way = 0;
    if (gray) s->n[0] = s->n[1] = 1, is = 1;
    else is = hc_lattice(count, s, &explained, waves), *hint = explained > 0.4;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors, parts: %s, %.6f of the pairs explained\n", gray ? "gray" : is ? "a lattice" : "no lattice", gray ? 1 : explained);
    if (is) {                                            // the values that occur, from 0 on
        int64_t made = 0;
        for (int i = 0; i < s->n[0]; i++) for (int j = 0; j < s->n[1]; j++) {
            const int d1 = s->a[0][i] - s->a[1][j], d2 = s->a[2][j] - s->a[3][i]; if (abs(d1) > HC_FAR || abs(d2) > HC_FAR || !count[HC_AT(d1, d2)]) continue;
            made += count[HC_AT(d1, d2)]; if (i < lo[0]) lo[0] = i; if (i > hi[0]) hi[0] = i; if (j < lo[1]) lo[1] = j; if (j > hi[1]) hi[1] = j;
        }
        const int n[2] = {hi[0] - lo[0] + 1, hi[1] - lo[1] + 1};
        is = made >= same - same / 64 && made <= same + same / 64 && n[0] <= HC_MOST && n[1] <= HC_MOST;
        for (int i = 0; i < 4 && is; i++) for (int k = 0; k < s->n[i == 1 || i == 2]; k++) is &= abs(s->a[i][k]) < HC_Y / 4;
        if (is && !gray) {                               // which of the six ways? The one with the smoothest brightness
            double sum[6] = {0}; uint64_t z = 1;
            hc_tables(h, t, s, 0, at, lo, n, 0);
            for (int i = 0; i < HC_PAIRS; i++) {
                int x, y, d[2], o[2], ok = 1; uint8_t a[2][4][3]; const uint8_t *const g = hc_somewhere(in, f, h, &z, &x, &y);
                for (int k = 0; k < 2 && ok; k++) { const int m = hc_cell(h, t, g, x + 2 * k, y, a[k]); ok = hc_apart(h, (const uint8_t (*)[3])a[k], m, d) == 0; o[k] = ok ? t->of[HC_AT(d[0] / m, d[1] / m)] : -1; ok &= o[k] >= 0; }
                if (!ok || o[0] == o[1]) continue;
                for (int w = 0; w < 6; w++) sum[w] += log2(1 + abs(a[1][0][0] - a[0][1][0] - hc_from(s, w, lo[0] + (o[1] & 65535), lo[1] + (o[1] >> 16)) + hc_from(s, w, lo[0] + (o[0] & 65535), lo[1] + (o[0] >> 16))));
            }
            for (int w = 1; w < 6; w++) if (sum[w] < sum[way]) way = w;
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: way %d (%.0f %.0f %.0f %.0f %.0f %.0f)\n", way, sum[0], sum[1], sum[2], sum[3], sum[4], sum[5]);
        }
        if (is) hc_tables(h, t, s, way, at, lo, n, gray ? 0 : 24);
    }
    free(s);
    if (!is) return 0;
    // The brightness: which ones occur?
    int64_t often[HC_Y] = {0};
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(+ : often[:HC_Y])
    for (int i = 0; i < f->frames; i++) for (int y = i % t->step * (1 + h->sy); y < h->H; y += t->step * (1 + h->sy)) for (int x = 0; x < h->W; x += 2) {
        uint8_t a[4][3]; int d[2]; const int n = hc_cell(h, t, in + f->from[i], x, y, a); if (hc_apart(h, (const uint8_t (*)[3])a, n, d)) continue;
        const int o = t->of[HC_AT(d[0] / n, d[1] / n)]; if (o < 0) continue;
        const int g = h->add[0][0][o & 65535] + h->add[0][1][o >> 16]; for (int j = 0; j < n; j++) { const int e = a[j][0] - g + HC_ZERO; if (e >= 0 && e < HC_Y) often[e]++; }
    }
    uint8_t on[HC_Y]; if (!hc_steps(often, on)) for (int i = 0; i < HC_Y; i++) on[i] = often[i] > 0;
    int32_t y[HC_Y]; int any = 0; for (int i = 0; i < HC_Y; i++) y[i] = i - HC_ZERO, any |= on[i];
    hc_grid(t, y, HC_Y, 0); memcpy(t->on, on, sizeof on);           // others count more, but may be needed where an entry of a table is off by one
    return any;
}
// All added first, and rounded at last
static int hc_whole_sum(const uint8_t *in, const VFound *f, HcFilm *h, HcBack *t, const uint32_t *count, const HcWaves *known) {
    enum { MORE = 1 << 16, TURNS = 5 };
    HcSome *const s = got(malloc((2 * HC_SOMES + HC_LATE) * sizeof *s)); int n = 0; uint64_t z = 1; const int at[3] = {h->at[0], h->at[1], h->at[2]}; HcReal m, now_; HcWaves w = known ? *known : (HcWaves){{{0}}};
    for (int i = 0; i < 4 * HC_SOMES && n < HC_SOMES; i++) { int x, y; const uint8_t *const o = hc_somewhere(in, f, h, &z, &x, &y); n += x + 3 < h->W && hc_some_of(h, t, o, x, y, s + 2 * n) && hc_some_of(h, t, o, x + 2, y, s + 2 * n + 1); }
    int is = n >= 256 && hc_real(s, n, count, known != NULL, &now_, &w), least_ = INT32_MAX; double good = 0; n *= 2;
    for (int turn = 0; is && turn < TURNS && least_; turn++) {      // how do others come out? Those that are wrong are taken in, too
        const double share = hc_exact(&now_, s, n); int seen = 0, wrong = 0; if (share < 0.95) break;
        for (int i = 0; i < MORE; i++) {
            int x, y; const uint8_t *const o = hc_somewhere(in, f, h, &z, &x, &y); HcSome c; if (!hc_some_of(h, t, o, x, y, &c)) continue;
            c.u = (int)floor(w.w[0][0] * c.d1 + w.w[0][1] * c.d2 + w.at[0] + 0.5); c.v = (int)floor(w.w[1][0] * c.d1 + w.w[1][1] * c.d2 + w.at[1] + 0.5);
            double miss; const int right = hc_level_near(&now_, &c, &miss); seen++; wrong += right < c.n;
            if (right < c.n && miss < 0.25 * c.n && n < 2 * HC_SOMES + HC_LATE) s[n++] = c;        // (what misses by more is something else)
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden, rounded at last: %.6f of the pixels, %d of %d other cells wrong. Colors %d %d %d: %.6f y %+.6f u %+.6f v %+.4f, %+.6f u %+.4f, %+.6f v %+.4f\n", share, wrong, seen, now_.who[0], now_.who[1], now_.who[2], now_.k[0], now_.k[1], now_.k[2], now_.k[3], now_.k[4], now_.k[5], now_.k[6], now_.k[7]);
        if (wrong < least_) least_ = wrong, m = now_, good = seen ? 1 - (double)wrong / seen : 0;
    }
    free(s);
    if (good < 0.98) return 0;
    // Which samples occur?
    int lo[2] = {1 << 20, 1 << 20}, hi[2] = {-(1 << 20), -(1 << 20)};
    for (int d1 = -HC_FAR; d1 <= HC_FAR; d1++) for (int d2 = -HC_FAR; d2 <= HC_FAR; d2++) if (count[HC_AT(d1, d2)] > 1) for (int k = 0; k < 2; k++) { const int v = (int)floor(w.w[k][0] * d1 + w.w[k][1] * d2 + w.at[k] + 0.5); if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
    int more[2], ok = 1; for (int k = 0; k < 2; k++) { const int n = hi[k] - lo[k] + 1; if (n < 1 || n > HC_MOST) return 0; more[k] = (int)least(24, (HC_MOST - n) / 2); lo[k] -= more[k]; h->n[k] = n + 2 * more[k]; }
    h->low = HC_LOW; const double one = 1 << HC_LOW;
    for (int c = 0; c < 3; c++) h->at[c] = at[m.who[c]];
    #define HC_FIXED(v) ({ const double v_ = (v); ok &= fabs(v_) < HC_Y / 2 - 1; ok ? (int32_t)llrint(v_ * one) : 0; })
    for (int i = 0; i < h->n[0]; i++) h->add[0][0][i] = HC_FIXED(m.k[1] * (lo[0] + i) + m.k[3]), h->add[1][0][i] = HC_FIXED(m.k[4] * (lo[0] + i) + m.k[5]);
    for (int j = 0; j < h->n[1]; j++) h->add[0][1][j] = HC_FIXED(m.k[2] * (lo[1] + j)), h->add[2][1][j] = HC_FIXED(m.k[6] * (lo[1] + j) + m.k[7]);
    #undef HC_FIXED
    if (!ok || m.k[0] < 0.99) return 0;
    for (int k = 0; k < 2; k++) {                        // the waves are those of the differences to the color that came first, and that may be another one now
        const double by[3] = {-(w.w[k][0] + w.w[k][1]), w.w[k][0], w.w[k][1]};
        t->w[k][0] = by[m.who[1]]; t->w[k][1] = by[m.who[2]]; t->w[k][2] = w.at[k] - lo[k];
    }
    int32_t y[HC_Y + 1]; int all = 0; for (int i = (int)ceil(-HC_ZERO / m.k[0]) + 1; all < HC_Y && m.k[0] * i < HC_Y - HC_ZERO - 1; i++) y[all++] = (int32_t)llrint(m.k[0] * i * one);
    hc_grid(t, y, all, HC_LOW);
    return 1;
}
// The differences themselves, where they are too many for the lattice of two planes of 8 bits. The brightness is the color with the greatest weight, and so much of the two differences as makes it smoothest from cell to cell. That
// is only looked at where the differences change a little: where they change much there is another thing, whose brightness is another one as well
static int hc_themselves(const uint8_t *in, const VFound *f, HcFilm *h, HcBack *t, const uint32_t *count, int64_t same) {
    enum { NEAR = 3 };
    static const float WEIGHTS[7][2] = {{0, 0}, {0.114f, 0.299f}, {0.299f, 0.114f}, {0.0722f, 0.2126f}, {0.2126f, 0.0722f}, {0.0593f, 0.2627f}, {0.2627f, 0.0593f}};         // of all that is usual, both ways round
    static const uint8_t WHO[3][3] = {{0, 1, 2}, {1, 0, 2}, {2, 0, 1}};
    double sum[3][7] = {{0}}; uint64_t z = 1; const int at[3] = {h->at[0], h->at[1], h->at[2]};
    for (int i = 0; i < 4 * HC_PAIRS; i++) {
        int x, y, ok = 1; uint8_t a[2][4][3]; const uint8_t *const g = hc_somewhere(in, f, h, &z, &x, &y);
        for (int k = 0; k < 2 && ok; k++) { int d[2]; const int m = hc_cell(h, t, g, x + 2 * k, y, a[k]); ok = hc_apart(h, (const uint8_t (*)[3])a[k], m, d) == 0; }
        if (!ok) continue;
        const uint8_t *const l = a[0][1], *const r = a[1][0];           // two pixels side by side, of two cells
        const int e1 = r[1] - r[0] - l[1] + l[0], e2 = r[2] - r[0] - l[2] + l[0], e3 = e1 - e2; if (!(e1 | e2) || abs(e1) > NEAR || abs(e2) > NEAR || abs(e3) > NEAR) continue;
        for (int b = 0; b < 3; b++) for (int w = 0; w < 7; w++) {
            const int c0 = WHO[b][0], c1 = WHO[b][1], c2 = WHO[b][2]; const float p = WEIGHTS[w][0], q = WEIGHTS[w][1];
            sum[b][w] += log2f(1 + fabsf((1 - p - q) * (r[c0] - l[c0]) + p * (r[c1] - l[c1]) + q * (r[c2] - l[c2])));
        }
    }
    int b = 0, w = 0; for (int i = 0; i < 3; i++) for (int j = 0; j < 7; j++) if (sum[i][j] < sum[b][w]) b = i, w = j;
    const int *const who = (int[3]){WHO[b][0], WHO[b][1], WHO[b][2]};
    int64_t often[2][2 * HC_FAR + 1] = {{0}};
    for (int d1 = -HC_FAR; d1 <= HC_FAR; d1++) for (int d2 = -HC_FAR; d2 <= HC_FAR; d2++) {
        const int64_t c = count[HC_AT(d1, d2)]; if (!c) continue;
        const int is[3] = {0, d1, d2}, e1 = is[who[1]] - is[who[0]], e2 = is[who[2]] - is[who[0]]; if (abs(e1) > HC_FAR || abs(e2) > HC_FAR) continue;
        often[0][e1 + HC_FAR] += c; often[1][e2 + HC_FAR] += c;
    }
    for (int c = 0; c < 3; c++) h->at[c] = at[who[c]];
    for (int k = 0; k < 2; k++) {                        // from the least one to the greatest one, but for a few
        int lo = 0, hi = 2 * HC_FAR; int64_t left = same / 4000; while (lo < hi && often[k][lo] <= left) left -= often[k][lo++];
        left = same / 4000; while (hi > lo && often[k][hi] <= left) left -= often[k][hi--];
        h->n[k] = hi - lo + 1;
        for (int i = 0; i < h->n[k]; i++) { const int d = lo + i - HC_FAR, less = (int)floor((double)WEIGHTS[w][k] * d + 0.5); for (int c = 0; c < 3; c++) h->add[c][k][i] = (c == k + 1 ? d : 0) - less; }
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: the differences themselves, %d x %d, from color %d, less %.4f and %.4f of them\n", h->n[0], h->n[1], who[0], (double)WEIGHTS[w][0], (double)WEIGHTS[w][1]);
    if (hc_ninth(h)) h->sy = 0;                          // four planes only come in cells of 2 x 1
    hc_index(h, t);
    int32_t y[HC_Y]; for (int i = 0; i < HC_Y; i++) y[i] = i - HC_ZERO;
    hc_grid(t, y, HC_Y, 0);
    return 1;
}
// Do some values never occur in any of the colors, at regular distances? Then the others get ranks
static int hc_ranks(const uint8_t *in, const VFound *f, HcFilm *h, HcBack *t) {
    int64_t often[HC_Y] = {0}, all = 0, other = 0; uint8_t on[HC_Y]; int gaps = 0, n = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(+ : often[:HC_Y])
    for (int i = 0; i < f->frames; i++) for (int c = 0; c < 3; c++) for (int y = i % t->step; y < h->H; y += 3 * t->step) { const uint8_t *const o = in + f->from[i] + h->at[c] + y * h->line; for (int x = 0; x < h->W; x++) often[o[(int64_t)x * h->dx]]++; }
    often[0] = often[255] = 0; for (int v = 1; v < 255; v++) all += often[v];         // what is cut off isn't on the line
    if (!hc_steps(often, on)) return 0;
    for (int v = 1; v < 255; v++) if (!on[v]) gaps++, other += often[v];
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %d of the values occur in %lld of %lld pixels\n", gaps, (long long)other, (long long)all);
    if (gaps < 8 || other > all / 64) return 0;
    for (int v = 0; v < 256; v++) { if (!v || v == 255 || on[v]) h->map[n++] = (uint8_t)v; t->rank[v] = (uint8_t)(n - 1); }
    h->maps = n;
    return 1;
}
// Do the differences of the colors stay the same within cells? alike: in 2 x 2 and in 2 x 1 exactly; the same, but for one. beside: how many cells that begin a pixel later aren't alike. Such ones hold pixels of two cells. If they
// are alike as often, then this isn't about cells: the pixels have no colors, or don't change
static int hc_alike(const uint8_t *in, const VFound *f, const HcFilm *h, const HcBack *t, int *alike, int *beside) {
    HcFilm four = *h; uint64_t z = 1; int seen = 0; four.sy = 1; memset(alike, 0, 4 * sizeof *alike); *beside = 0;
    for (int i = 0; i < HC_LOOK; i++) {
        int x, y, d[2]; uint8_t a[4][3]; const uint8_t *const o = hc_somewhere(in, f, &four, &z, &x, &y); const int far = hc_apart(h, (const uint8_t (*)[3])a, hc_cell(&four, t, o, x, y, a), d);
        if (far < 0) continue;
        const int one = hc_apart(h, (const uint8_t (*)[3])a, 2, d), two = hc_apart(h, (const uint8_t (*)[3])a + 2, 2, d), row = one > two ? one : two;
        seen++; alike[0] += !far; alike[1] += !row; alike[2] += far < 2; alike[3] += row < 2;
        *beside += x + 3 < h->W && (hc_cell(&four, t, o, x + 1, y, a), hc_apart(h, (const uint8_t (*)[3])a, 2, d)) > 1;
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %d cells seen; alike in 2 x 2: %d, in 2 x 1: %d, nearly: %d, %d; %d cells beside them aren't\n", seen, alike[0], alike[1], alike[2], alike[3], *beside);
    return seen;
}
// Which planes are the three colors? Of four, one says how much shines through, and is the same everywhere. That one is left out. Returns 0 if there is none
static int hc_colors(const uint8_t *in, const VFound *f, HcFilm *h) {
    uint64_t z = 1; int c = 0, alone = -1; const int planes = f->h.planes;
    for (int k = 0; k < planes && planes == 4 && alone < 0; k++) {
        int same = 1, x, y; const int v = in[f->from[0] + f->l.at[k]];
        for (int i = 0; i < HC_LOOK && same; i++) { const uint8_t *const o = hc_somewhere(in, f, h, &z, &x, &y); same = o[f->l.at[k] + y * h->line + (int64_t)(x + (i & 1)) * h->dx] == v; }
        if (same) alone = k;
    }
    if (planes == 4 && alone < 0) return 0;
    if (alone >= 0) h->fill = in[f->from[0] + f->l.at[alone]], h->at[3] = (int)f->l.at[alone];
    for (int k = 0; k < planes; k++) if (k != alone) { if (f->l.at[k] > INT32_MAX) return 0; h->at[c++] = (int)f->l.at[k]; }
    return 1;
}
// Where do cells begin? Two pixels that share one differ from each other by the same in all colors, in a row as well as in two of them. So the places where that isn't so tell where pixels, cells and rows begin, to the byte or
// nearly, even if frames were found some samples or rows off. What is seen of it from x on: how often that changes from one pixel to the next, by the place in two pixels, and from one row to the next, by the place in two rows
enum { HC_SEEN = 1 << 13, HC_SURE = 24 };
typedef struct { int across[8], n; int32_t *down; } HcSeen;
static void hc_see(const uint8_t *in, const VFound *f, int64_t x, HcSeen *s) {      // adds a frame's to s. From its middle, since sound or a header may have been taken for the first rows or the last ones
    const int dx = f->l.dx[0], two = 2 * dx; const int64_t line = f->l.line[0], S = f->bytes; uint64_t z = 1; int n = 0;
    for (int i = 0; i < 4 * HC_SEEN && n < HC_SEEN; i++) {
        const int64_t p = S / 4 + (int64_t)((unsigned __int128)hc_random(&z) * (uint64_t)(S / 2 - line - two) >> 64); const uint8_t *const a = in + x + p, *const b = a + dx, *const c = a + line;
        #define HC_CUT(v) ((uint8_t)((v) + 1) < 2)       // 0 or 255: what was cut off isn't as it was
        if (HC_CUT(a[0]) | HC_CUT(a[1]) | HC_CUT(b[0]) | HC_CUT(b[1]) | HC_CUT(c[0]) | HC_CUT(c[1])) continue;
        #undef HC_CUT
        const int d = a[1] - a[0]; s->across[p % two] += abs(b[1] - b[0] - d) > 2; s->down[p % (2 * line)] += abs(c[1] - c[0] - d) > 2; n++;
    }
    s->n += n;
}
// *lo to *hi: how many bytes later than x cells may begin, at each 2 dx-th of them, and as well two rows later or earlier. Returns 0 if nothing tells, 1 if only pixels and cells are known (they may have one row then), 2 if rows are, too
static int hc_begins(const VFound *f, const HcSeen *s, int64_t *lo, int64_t *hi) {
    const int dx = f->l.dx[0], two = 2 * dx; const int64_t all = 2 * f->l.line[0]; const int *const across = s->across; *lo = *hi = 0;
    // the first color of the left pixel of a cell: neither the first two colors nor the last two change to the next pixel by anything but brightness. From the right pixel they do
    int is = 0, left = 0, right = 0; for (int p = 0; p < two; p++) { const int a = across[p] + across[(p + 1) % two], b = across[(p + dx) % two] + across[(p + dx + 1) % two]; if (b - 4 * a > right - 4 * left) is = p, left = a, right = b; }
    if (right < HC_SURE || left * 16 > right) return 0;
    *lo = *hi = is > dx ? is - two : is;
    const int cells = (int)(all / two), half = cells / 2; int32_t *const c = got(calloc((size_t)cells * 2, sizeof *c)), *const in_ = c + cells; int sum = 0, few = 1 << 30, run = 0, how = 1;
    for (int64_t p = 0; p < all; p++) { const int64_t q = (p + all - is) % all; if (q % dx < 2) c[q / two] += s->down[p], sum += s->down[p]; }
    for (int i = 0; i < half; i++) run += c[i];          // from the first of two rows to the second one nothing changes, wherever that is in a row
    for (int i = 0; i < cells; i++) { in_[i] = run; if (run < few) few = run; run += c[(i + half) % cells] - c[i]; }
    if (sum >= 2 * HC_SURE && few * 32 <= sum) {
        const int most = few + 2; int best = -1;         // of all that are as good, those that are nearest to x
        for (int far = 0; far <= cells / 2 && best < 0; far++) for (int way = -1; way < 2 && best < 0; way += 2) { const int i = (way * far + cells) % cells; if (in_[i] <= most) best = i; }
        int a = best, b = best; while (b - a < cells - 1 && in_[(a - 1 + cells) % cells] <= most) a--; while (b - a < cells - 1 && in_[(b + 1) % cells] <= most) b++;
        const int back = best > cells / 2 ? cells : 0; *lo = is + (int64_t)(a - back) * two; *hi = is + (int64_t)(b - back) * two; how = 2;
    }
    free(c);
    return how;
}
static int hc_order(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
// Can cells begin `by` bytes after a place where lo to hi were seen?
static int hc_can(const VFound *f, int how, int64_t lo, int64_t hi, int64_t by) { const int64_t all = 2 * f->l.line[0]; return how && !((by - lo) % (2 * f->l.dx[0])) && (how == 1 || ((by - lo) % all + all) % all <= hi - lo); }
// Is it a cell that begins at a, of two rows if `line` isn't 0? 1: its pixels differ by the same in all colors, 0: they don't, -1: something is cut off
static int hc_is_cell(const uint8_t *a, int dx, int64_t line) {
    const uint8_t *const o[4] = {a, a + dx, a + line, a + line + dx}; int far = 0; const int n = line ? 4 : 2;
    for (int c = 0; c < 2; c++) {
        int lo = 512, hi = -512;
        for (int i = 0; i < n; i++) { const int d = o[i][c + 1] - o[i][c]; if ((uint8_t)(o[i][c] + 1) < 2 || (uint8_t)(o[i][c + 1] + 1) < 2) return -1; if (d < lo) lo = d; if (d > hi) hi = d; }
        far |= hi - lo > 2;
    }
    return !far;
}
// How many cells at both sides of a frame at x aren't alike, two in each second row? If it begins a cell too late, those on the right are cut in two, and on the left if it's too early
static int hc_borders(const uint8_t *in, const VFound *f, int64_t x) {
    const int dx = f->l.dx[0], W = f->h.p[0].W, H = f->h.p[0].H; const int64_t line = f->l.line[0]; const int at[4] = {0, 2 * dx, (W - 4) * dx, (W - 2) * dx}; int no = 0;
    for (int y = 0; y + 1 < H; y += 2) for (int k = 0; k < 4; k++) no += !hc_is_cell(in + x + y * line + at[k], dx, line);
    return no;
}
// Do the rows from y on hold cells, in m frames whose cells begin at x[]? 1: yes, -1: hardly any, 0: nothing tells. Sound has none, and nothing in it stays as it was in another frame, as in what was drawn over a picture
static int hc_row(const uint8_t *in, int64_t n, const VFound *f, const int64_t *x, int m, int y, int tall) {
    enum { EACH = 16 };
    const int dx = f->l.dx[0], W = f->h.p[0].W; const int64_t line = f->l.line[0]; uint64_t z = (uint64_t)y + 1; int like = 0, other = 0, stays = 0;
    for (int i = 0; i < m; i++) if (x[i] + y * line >= 0 && x[i] + (y + 1 + tall) * line <= n) for (int k = 0; k < EACH; k++) {
        const int64_t at = y * line + (int64_t)((hc_random(&z) >> 32) * (uint64_t)(W / 2) >> 32) * 2 * dx; const uint8_t *const a = in + x[i] + at; const int is = hc_is_cell(a, dx, tall ? line : 0);
        like += is > 0; other += !is; if (!is && i && x[i - 1] + at >= 0) stays += abs(a[0] - in[x[i - 1] + at]) < 3;
    }
    return like + other < EACH / 2 ? 0 : other * 4 <= like + other ? 1 : stays * 4 > other ? 0 : -1;
}
// The first row of a picture, and the one after its last, where H of them are said to begin at x[]. rows: how many there may be. tall: cells have two. What nothing is known of, such as a black bar, is as was said
static void hc_true_rows(const uint8_t *in, int64_t n, const VFound *f, const int64_t *x, int m, int rows, int tall, int *y0, int *y1) {
    const int H = f->h.p[0].H, step = 1 + tall; int8_t *const is = got(calloc((size_t)rows + 2, 1)); int first = -1, last = -1; *y0 = 0; *y1 = H;
    for (int y = 0; y + step <= rows; y += step) { is[y] = (int8_t)hc_row(in, n, f, x, m, y, tall); if (is[y] > 0 && (y < H || y == last + step)) { if (first < 0) first = y; last = y; } }
    if (first >= 0) {
        while (first >= step && !is[first - step]) first -= step;
        for (last += step; last < H && last + step <= rows && !is[last]; ) last += step;
        if (tall && last < rows) { const int one = hc_row(in, n, f, x, m, last, 0); last += one > 0 || (!one && last + 1 == H); }         // their number may be odd
        *y0 = first; *y1 = last;
    }
    free(is);
}
// The same for frames at x[], as many as fit between them. Returns how many rows later they begin
static int hc_their_rows(const uint8_t *in, int64_t n, VFound *f, const int64_t *x, int m, int tall) {
    const int H = f->h.p[0].H; const int64_t line = f->l.line[0]; int64_t apart = n - f->from[f->frames - 1]; int y0, y1;
    for (int i = 1; i < f->frames; i++) if (f->from[i] - f->from[i - 1] < apart) apart = f->from[i] - f->from[i - 1];
    hc_true_rows(in, n, f, x, m, (int)(apart / line > H ? apart / line : H), tall, &y0, &y1);
    if ((!y0 && y1 == H) || y1 - y0 < 32 || (y1 - y0) * 2 < H) return 0;
    VF_SAY("\n   cells: rows %d to %d of %d are the picture's", y0, y1 - 1, H);
    vf_lay(f, f->l.dx[0] == 3 ? VK_BGR : VK_BGRA, f->q.R, 1, y1 - y0, 8);
    return y0;
}
// How many of the first and last rows of a frame at x hold cells? If it's some rows off, there are none in those that belong to something else
static int hc_ends(const uint8_t *in, int64_t n, const VFound *f, int64_t x, int tall) {
    enum { ROWS = 8 };
    const int H = f->h.p[0].H, step = 1 + tall; int is = 0;
    for (int k = 0; k < ROWS; k++) is += hc_row(in, n, f, &x, 1, k * step, tall) > 0, is += hc_row(in, n, f, &x, 1, (H / step - 1 - k) * step, tall) > 0;
    return is;
}
// Most films have their frames equally far apart. Those that aren't where the others say are moved there, if that's better for their first and last rows. turn: how much later than a frame its cells begin. Returns how many
static int hc_equally(const uint8_t *in, int64_t n, VFound *f, int turn, const int *how, int64_t *lo, int64_t *hi) {
    enum { TRIES = 16 };
    const int m = f->frames; const int64_t S = f->bytes; int64_t *const from = f->from, apart = 0, at = 0; int most = 0, moved = 0;
    for (int k = 0; k < TRIES && k < m - 1 && most * 2 < m; k++) {
        const int i = 1 + (int)((int64_t)k * (m - 1) / (m - 1 < TRIES ? m - 1 : TRIES)); const int64_t d = from[i] - from[i - 1], o = from[i] - i * d; int c = 0;
        for (int j = 0; j < m; j++) c += from[j] == o + j * d;
        if (c > most) most = c, apart = d, at = o;
    }
    if (most * 4 < m * 3 || most == m || apart < S) return 0;
    for (int pass = 0; pass < 2; pass++) for (int i = 0; i < m; i++) {
        const int64_t x = from[i], to = at + i * apart; if (x == to || to < (i ? from[i - 1] + S : 0) || to + S > (i + 1 < m ? from[i + 1] : n)) continue;
        if (hc_ends(in, n, f, to + turn, how[i] == 2) <= hc_ends(in, n, f, x + turn, how[i] == 2)) continue;
        VF_SAY(" %d: %+lld, as far as the others", i, (long long)(to - x));
        from[i] = to; lo[i] -= to - x; hi[i] -= to - x; moved++;
    }
    return moved;
}
// Puts frames where their cells begin. Sound between them, an edge in the picture or what moves with it may have led to a place some samples or rows off, for all of them or for some
static void hc_align(const uint8_t *in, int64_t n, VFound *f) {
    enum { SOME = 16, CHOICES = 64, REACH = 1 << 18, WAYS = 4 };
    const VPlane *const p = f->h.p; const int planes = f->h.planes, W = p[0].W, dx = f->l.dx[0], two = 2 * dx, m = f->frames; const int64_t line = f->l.line[0], all = 2 * line; int H = p[0].H; int64_t S = f->bytes;
    if (planes < 3 || planes > 4 || f->pad || f->mosaic || dx < 3 || dx > 4 || f->l.wide != 1 || f->l.w.some || W < 32 || H < 32 || W & 1 || p[1].W != W || p[1].H != H || line % two || m < 2) return;
    const VfData d = {in, n, f->q.R, 1, dx, 0}; int64_t *const lo = got(malloc((size_t)m * 2 * sizeof *lo)), *const hi = lo + m; int *const how = got(malloc((size_t)m * sizeof *how)); int sure = 0, some = m < SOME ? m : SOME;
    int32_t *const down = got(malloc((size_t)all * sizeof *down)); double *const has = got(malloc((size_t)m * 2 * sizeof *has));
    #define HC_NTH(k) (m <= SOME ? (k) : (int)((int64_t)(k) * (m - 1) / (SOME - 1)))
    for (int k = 0; k < some; k++) { HcSeen s = {.down = memset(down, 0, (size_t)all * sizeof *down)}; hc_see(in, f, f->from[HC_NTH(k)], &s); sure += hc_begins(f, &s, lo, hi) != 0; }
    if (sure * 2 < some) goto out;                       // these colors weren't made from fewer samples
#pragma omp parallel num_threads(g_threads)
    {
        int32_t *const my = got(malloc((size_t)all * sizeof *my));
#pragma omp for schedule(static)
        for (int i = 0; i < m; i++) { HcSeen s = {.down = memset(my, 0, (size_t)all * sizeof *my)}; hc_see(in, f, f->from[i], &s); how[i] = hc_begins(f, &s, &lo[i], &hi[i]); }
        free(my);
    }
    // most of them are as far off, or not at all. What is seen of all these together tells how far
    int64_t by = 0; int most = 0; for (int i = 0; i < m; i++) most += hc_can(f, how[i], lo[i], hi[i], 0);
    for (int i = 0; i < m && most * 4 < m * 3; i++) if (how[i]) for (int e = 0; e < 2; e++) { const int64_t o = e ? hi[i] : lo[i]; int c = 0; for (int j = 0; j < m; j++) c += hc_can(f, how[j], lo[j], hi[j], o); if (c > most || (c == most && llabs(o) < llabs(by))) most = c, by = o; }
    if (most * 2 >= m) {
        HcSeen s = {.down = memset(down, 0, (size_t)all * sizeof *down)}; int seen = 0, those[SOME]; int64_t a = 0, b = 0, x[SOME]; for (int i = 0; i < m && seen < SOME; i++) if (hc_can(f, how[i], lo[i], hi[i], by)) those[seen++] = i, hc_see(in, f, f->from[i], &s);
        const int is = hc_begins(f, &s, &a, &b); int64_t best = 0, least = INT64_MAX;
        const int64_t near = a <= 0 && b >= 0 ? (a % two + two) % two : a > 0 ? a : b;           // a place where cells begin
        if (is) { for (int k = 0; k < seen; k++) x[k] = f->from[those[k]] + near; const int y0 = hc_their_rows(in, n, f, x, seen, is == 2); a += y0 * line; b += y0 * line; H = p->H; S = f->bytes; }
        for (int64_t o = a; is && o <= b && o <= a + 2 * CHOICES * two; o += two) {              // of some places that are as likely by that, the one where those at the sides are alike
            int64_t no = 0; for (int k = 0; k < seen; k++) { const int64_t x = f->from[those[k]] + o; if (x >= 0 && x + S <= n) no += is == 2 ? hc_borders(in, f, x) : 0; }
            if (no < least || (no == least && llabs(o) < llabs(best))) least = no, best = o;
        }
        by = best;
        VF_SAY("\n   cells: %d of %d frames tell, for %d of them they begin %lld later, of %lld to %lld (%d)", sure, some, most, (long long)by, (long long)a, (long long)b, is);
    } else by = 0;
    // a fourth color that never changes may come before the others as well as after them. If it does, the last frame may end with the data, and has to begin with it
    int turn = 0; if (dx == 4 && f->from[m - 1] + by + S > n && f->from[0] + by >= 1) turn = 1;
    int first = 0, end = m; while (first < end && f->from[first] + by - turn < 0) first++;
    while (end > first && f->from[end - 1] + by - turn + S > n) end--;
    if (end - first < m) { const int64_t o = by > 0 ? by - all : by + all; if (f->from[0] + o >= 0 && f->from[m - 1] + o + S <= n) by = o, turn = 0, first = 0, end = m; }     // or as much on the other side
    if (end - first < 2) goto out;
    f->frames = end - first; for (int i = first; i < end; i++) f->from[i - first] = f->from[i] + by - turn, how[i - first] = how[i], lo[i - first] = lo[i] - by, hi[i - first] = hi[i] - by;
    #undef HC_NTH
    // Those that aren't, or whose edges don't fit, have to be looked for on their own, as far as there is room between the frames beside them. These may have to move first
    const int c = f->frames; double *const order = has + c; for (int i = 0; i < c; i++) has[i] = order[i] = vf_check(&d, f->q, f->from[i], H);
    qsort(order, (size_t)c, sizeof *order, hc_order); const double usual = order[c - 1 - c / 4];
    // One waits as long as a nearer place is only taken by one that has to move itself: the last pass alone lets it have a farther one, two rows off for example, where it would fit nearly as well
    // (Where most frames have no edges, as with black borders, those say nothing: then the nearest place is taken, and none if cells begin there)
    const double enough = usual > 0 ? 0.5 * usual : -1e30;
    #define HC_UNSURE(j) ((j) >= 0 && (j) < c && how[j] && (!hc_can(f, how[j], lo[j], hi[j], 0) || has[j] < enough))
    int all_moved = 0;
    for (int way = 0, moved = 1, waits = 0, looks = 0; way < WAYS && (moved || waits || way < 2); way++) { moved = waits = 0; for (int k = 0; k < c && looks < WAYS * SOME; k++) {
        const int i = way & 1 ? c - 1 - k : k; const int64_t x = f->from[i], early = i ? f->from[i - 1] + S : 0, late = (i + 1 < c ? f->from[i + 1] : n) - S; const int here = hc_can(f, how[i], lo[i], hi[i], 0);
        if (!how[i] || (here && has[i] >= enough) || late < early || (late == early && x == early)) continue;
        looks++; const int64_t from = early > x - REACH ? early : x - REACH, to = late < x + REACH ? late : x + REACH, last = hi[i] < lo[i] + CHOICES * two ? hi[i] : lo[i] + CHOICES * two; double fit = -1e30; int64_t is = x;
        #define HC_TRY(at) do { const int64_t at_ = (at); if (at_ >= from && at_ <= to) { const double g = usual > 0 ? vf_check(&d, f->q, at_, H) : -(double)llabs(at_ - x); if (g > fit) fit = g, is = at_; } } while (0)
        if (how[i] == 2) { for (int64_t o = lo[i]; o <= last; o += two) for (int64_t y = from + ((x + o - from) % all + all) % all; y <= to; y += all) HC_TRY(y); }
        else { HC_TRY(x + lo[i]); int64_t y0 = (from + to) / 2; int link; vf_settle(&d, f->q, H, &y0, 1, (int)((to - from) / 2 / f->q.R) + 1, &link); y0 -= (y0 - x - lo[i]) % two; for (int j = -1; j < 2; j++) HC_TRY(y0 + j * two); }
        if (is == x || (usual > 0 && (here ? fit < 2 * has[i] || fit < 0.5 * usual : fit < 0.25 * usual && fit < has[i]))) continue;
        if (how[i] == 2) {                               // that row, and exactly there
            const int64_t y = is; int least = INT_MAX;
            for (int64_t o = lo[i]; o <= last; o += two) { const int64_t z = y + ((x + o - y) % all + all) % all, q = z - y > line ? z - all : z; if (q < from || q > to) continue; const int no = hc_borders(in, f, q + turn); if (no < least || (no == least && llabs(q - y) < llabs(is - y))) least = no, is = q; }
        }
        #undef HC_TRY
        if (way < WAYS - 1) {
            const int before = HC_UNSURE(i - 1), after = HC_UNSURE(i + 1); int wait = 0;
            for (int64_t o = lo[i]; o <= last && !wait && (before || after); o += two) {
                const int64_t r = how[i] == 2 ? (o % all + all) % all : o, q = how[i] == 2 && r > line ? r - all : r;       // the nearest of the places that o stands for
                wait = llabs(q) < llabs(is - x) && ((before && x + q < early) || (after && x + q > late));
            }
            if (wait) { waits = 1; continue; }
        }
        VF_SAY(" %d: %+lld (fits %.0f instead of %.0f of %.0f)", i, (long long)(is - x), fit, has[i], usual);
        f->from[i] = is; has[i] = fit; lo[i] -= is - x; hi[i] -= is - x; moved++; all_moved++;
    } }
    #undef HC_UNSURE
    all_moved += hc_equally(in, n, f, turn, how, lo, hi);
    if (all_moved) {                                     // now that they are where they belong, some rows may turn out to be theirs that weren't before
        int seen = 0, tall = 1; int64_t x[SOME]; for (int i = 0; i < c && seen < SOME; i++) if (hc_can(f, how[i], lo[i], hi[i], 0)) x[seen++] = f->from[i] + turn, tall &= how[i] == 2;
        if (seen * 2 >= (c < SOME ? c : SOME)) { const int y0 = hc_their_rows(in, n, f, x, seen, tall); for (int i = 0; i < c; i++) f->from[i] += y0 * line; }
    }
out:
    free(lo); free(how); free(down); free(has);
}
// Is anything in a row of cells unlike the frame before?
static int hc_moved(const uint8_t *in, const VFound *f, const HcFilm *h, int i, int y, int two) { return i && memcmp(in + f->from[i] + y * h->line, in + f->from[i - 1] + y * h->line, (size_t)(two * h->line + (int64_t)(h->W - 1) * h->dx)); }
// The tables for a film whose planes f says, if its colors are like that. Then t brings them back. most: how many bytes of it may come out otherwise, or NULL if that doesn't matter
static int hc_find(const uint8_t *in, const VFound *f, HcFilm *h, HcBack *t, double (*most)(const uint8_t *, const VFound *)) {
    enum { D = 512 * 512, LATTICE = 0, RANKS, LATE, THEMSELVES, WAYS };          // the four kinds from above
    const VPlane *const p = f->h.p; const int planes = f->h.planes, W = p[0].W, H = p[0].H;
    if ((planes != 3 && planes != 4) || f->l.wide != 1 || f->l.w.some || f->l.aside || W < 32 || H < 32) return 0;
    for (int k = 1; k < planes; k++) if (p[k].W != W || p[k].H != H || f->l.dx[k] != f->l.dx[0] || f->l.line[k] != f->l.line[0]) return 0;
    if (f->pad) for (int k = 0; k < planes; k++) if (f->l.at[k] >= f->l.line[0]) return 0;               // only the rows of all colors in turn end with something else
    HcFilm was = {.fill = -1, .W = W, .H = H, .dx = f->l.dx[0], .line = f->l.line[0], .bytes = f->bytes, .pad = f->pad, .sx = 1};
    if (!hc_colors(in, f, &was)) return 0;
    uint64_t z = 1; t->step = 1 + (int)((int64_t)(W / 2) * (H / 2) * f->frames / HC_ENOUGH);
    for (int v = 0; v < 256; v++) t->rank[v] = (uint8_t)v;
    int alike[4], beside, seen = hc_alike(in, f, &was, t, alike, &beside), exact = -1, nearly = -1;
    if (seen < HC_LOOK / 16 || alike[3] < seen - seen / HC_ELSE || beside < 32 + 3 * (seen - alike[3])) return 0;      // (beside: at least 60 times as many as at the right place in 117 films, and 0.7 to 0.9 times as many in screenshots)
    uint32_t *const count = got(malloc(D * sizeof *count)); int is = 0, hint = 0; HcWaves waves;
    for (int way = 0; way < WAYS && !is; way++) {
        *h = was;
        if (way == RANKS) {
            if (exact >= 0 || !hc_ranks(in, f, h, t)) continue;
            seen = hc_alike(in, f, h, t, alike, &beside);
        }
        if (way <= RANKS) exact = seen < HC_LOOK / 16 || alike[1] < seen - seen / HC_ELSE ? -1 : alike[0] >= alike[1] - alike[1] / 64;       // sy: two rows share their cells
        if (way == LATTICE) nearly = alike[2] >= alike[3] - alike[3] / 100;
        const int about = way == LATE; h->sy = about ? nearly : exact; int64_t cells = 0, same = 0, cut = 0, other = 0;
        if (h->sy < 0) goto again;
        memset(count, 0, D * sizeof *count);
#pragma omp parallel num_threads(g_threads)
        {
            uint32_t *const my = got(calloc(D, sizeof *my)); int64_t my_cells = 0, my_same = 0, my_cut = 0, my_other = 0;
#pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < f->frames; i++) {
                const uint8_t *const o = in + f->from[i];
                for (int y = i % t->step * (1 + h->sy); y < H; y += t->step * (1 + h->sy)) for (int x = 0; x < W; x += 2) {
                    uint8_t a[4][3]; int d[2]; const int n = hc_cell(h, t, o, x, y, a), far = hc_apart(h, (const uint8_t (*)[3])a, n, d); my_cells++; my_cut += far < 0;
                    if (far >= 0 && far <= about) my_same++, my[HC_AT(hc_mean(d[0], n), hc_mean(d[1], n))]++;
                }
                if (h->fill >= 0) for (int y = i % t->step; y < H; y += t->step) { const uint8_t *const q = o + h->at[3] + y * h->line; int all = 0; for (int x = 0; x < W; x++) all += q[(int64_t)x * h->dx] != h->fill; my_other += all; }
            }
#pragma omp critical (hc_count)
            { for (int i = 0; i < D; i++) count[i] += my[i]; cells += my_cells; same += my_same; cut += my_cut; other += my_other; }
            free(my);
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors, way %d: cells of 2 x %d, %lld, %lld cut off, %lld not %s\n", way, 1 + h->sy, (long long)cells, (long long)cut, (long long)(cells - cut - same), about ? "nearly the same" : "the same");
        if (other * t->step > (int64_t)W * H * f->frames / 1024) break;           // it isn't the same everywhere, but for a few
        if (same && same >= (cells - cut) - (cells - cut) / HC_ELSE) is = about ? hc_whole_sum(in, f, h, t, count, hint ? &waves : NULL) : way == THEMSELVES ? hc_themselves(in, f, h, t, count, same) : hc_parts(in, f, h, t, count, same, &waves, &hint) || (way == RANKS && hc_themselves(in, f, h, t, count, same));
again:
        if (way == RANKS && !is) { exact = -1; for (int v = 0; v < 256; v++) t->rank[v] = (uint8_t)v; }
    }
    free(count);
    if (!is) return 0;
    // The other way round. Where numbers aren't whole, those between two get the nearer one
    const int low = h->low; memset(t->u, 255, sizeof t->u); memset(t->v, 255, sizeof t->v); memset(t->r, 255, sizeof t->r);
    for (int more = 0; more <= (low > 0); more++) {
        #define HC_BACK(table, k, l, p) for (int i = 0; i < h->n[p]; i++) { const int q = hc_whole(h->add[k][p][i] - h->add[l][p][i], low) + HC_Y / 2; for (int e = -more; e <= more; e += 2) if (q + e >= 0 && q + e < HC_Y && (table)[q + e] < 0) (table)[q + e] = (int16_t)i; if (!more && q >= 0 && q < HC_Y) (table)[q] = (int16_t)i; }
        HC_BACK(t->u, 1, 0, 0) HC_BACK(t->v, 2, 0, 1) HC_BACK(t->r, 1, 2, 1)
        #undef HC_BACK
    }
    // Where colors are cut off the tables have to fit, too: drawings and screens have many colors at the ends of their range. (That also ends a search which takes long where nothing fits)
    // What is like the frame before takes nothing: then `now_` counts only the others
    int64_t tried = 0, bad = 0, now_ = 0; const int half = hc_cells(W, 1); uint8_t *const room = got(malloc((size_t)W * 2 + (size_t)half * 3));
    for (int i = 0; i < HC_LOOK / 16; i++) {
        int x, y; const int at = hc_any(f, h, &z, &x, &y), two = h->sy; const uint8_t *const o = in + f->from[at] + y * h->line; uint8_t *const u = room + 2 * W, *const v = u + half; int64_t used[HC_Y + 1] = {0};
        const int no = hc_rows_in(h, t, o, two ? o + h->line : NULL, room, room + (two ? W : 0), u, v, hc_ninth(h) ? v + half : NULL, 0, used); tried += (int64_t)W * (1 + two); bad += no;
        if (no && hc_moved(in, f, h, at, y, two)) now_ += no;
        if (bad > 32 && bad > tried * 2 / HC_ELSE) break;
    }
    free(room);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %lld of %lld pixels don't fit\n", (long long)bad, (long long)tried);
    if (bad > 32 + tried / HC_ELSE) return 0;
    #define HC_ALL(n, now_) (((double)(n) + (double)(now_) * f->frames) / (double)tried * W * H)          // in the first frame, and in all others
    const double limit = most ? most(in, f) : 0; if (most && 2 * HC_ALL(bad, now_) > limit) return 0;       // (two of the three colors of such a pixel, at least)
    // Which brightness is needed?
    int64_t used[HC_Y + 1] = {0};
#pragma omp parallel num_threads(g_threads) reduction(+ : used[:HC_Y + 1])
    {
        uint8_t *const room = got(malloc((size_t)W * 2 + (size_t)hc_cells(W, h->sx) * 3));
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < f->frames; i++) hc_needs(h, t, in + f->from[i], i, room, used);
        free(room);
    }
    int needed = 0; for (int i = 0; i < HC_Y; i++) needed += used[i] > 0;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %d x %d values, brightness needs %d\n", h->n[0], h->n[1], needed);
    hc_choose(h, t, used);
    if (!h->ny) return 0;
    if (!most) return 1;
    // A film may need more values than the table has
    uint8_t *const all_ = got(malloc((size_t)W * 2 + (size_t)half * 3 + (size_t)f->bytes)), *const back = all_ + (size_t)W * 2 + (size_t)half * 3; int32_t *const add = got(malloc((size_t)(W + 2) * 3 * sizeof *add)); int64_t odd = 0; tried = now_ = 0;
    for (int i = 0; i < HC_LOOK / 32; i++) {
        int x, y, no = 0; const int which = hc_any(f, h, &z, &x, &y), two = h->sy; const uint8_t *const o = in + f->from[which]; uint8_t *const u = all_ + 2 * W, *const v = u + half, *const ninth = hc_ninth(h) ? v + half : NULL;
        hc_rows_in(h, t, o + y * h->line, two ? o + (y + 1) * h->line : NULL, all_, all_ + (two ? W : 0), u, v, ninth, 0, NULL); hc_rows_out(h, all_, all_ + W, u, v, ninth, back + y * h->line, two ? back + (y + 1) * h->line : NULL, add);
        for (int j = y; j <= y + two; j++) for (int c = 0; c < 3; c++) for (int k = 0; k < W; k++) { const int64_t at = h->at[c] + j * h->line + (int64_t)k * h->dx; no += o[at] != back[at]; }
        tried += (int64_t)W * (1 + two); odd += no; if (no && hc_moved(in, f, h, which, y, two)) now_ += no;
    }
    free(all_); free(add);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %lld bytes of %lld pixels come out otherwise, so %.0f in all, of %.0f at most\n", (long long)odd, (long long)tried, HC_ALL(odd, now_), limit);
    return HC_ALL(odd, now_) <= limit;
    #undef HC_ALL
}
