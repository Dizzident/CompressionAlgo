// Pictures as the sensor of a camera sees them: each sample has one color only, in cells of 2 x 2 with green at two places that touch at their corners. So a sample is like the ones two to its left and two rows above,
// and like those at its corners, but not like the one next to it or right above. frames.h looks for neighbors that are alike. It finds the frames if it is told that two rows are one.
#pragma once
#include "frames.h"

typedef struct { int64_t from, to, bytes; } VsRun;       // samples that don't have bytes of their own are copied in runs. Of the data: the first byte of it, its first sample in the copy, and how long it is

// How many bytes do the rows of such a picture have? 0 if it's none
static int vm_rows(const uint8_t *in, int64_t n, int wide, int sh, const VfSeen *seen) {
    enum { SPOTS = 256, LONG = 32 };
    if (seen->dx != 2 * wide && seen->dx != 4 * wide) return 0;
    int tried[12], many = 0, best = 0; double least = 0.67;
    for (int c = 0; c < 3 * seen->k; c++) {
        const int L = seen->lag[c / 3], R = c % 3 == 0 ? L + wide : c % 3 == 1 ? L - wide : L / 2; int was = 0; for (int i = 0; i < many; i++) was |= tried[i] == R;
        if (was || R < 64 * wide || R % (2 * wide) || n < 8 * (int64_t)R + 256) continue;
        tried[many++] = R; int64_t corners = 0, above = 0; uint64_t at = 0;
        for (int k = 0; k < SPOTS && (k != SPOTS / 8 || (double)corners < 0.85 * (double)above); k++) {
            at += 0x9E3779B97F4A7C15u;
            const uint8_t *const p = in + R + 2 * wide + (int64_t)((unsigned __int128)at * (uint64_t)(n - R - (LONG + 2) * wide - 4) >> 64); int64_t a = 0, b = INT64_MAX;
            for (int odd = 0; odd < wide; odd++) {           // samples of two bytes begin at even places or at odd ones
                int s = 0, up = 0;
                #define VM_AT(i) (wide == 1 ? p[i] : (p[2 * (i) + odd] | p[2 * (i) + odd + 1] << 8) >> sh)
                for (int i = 0; i < LONG; i++) { const int x = VM_AT(i); s += abs(x - VM_AT(i - R / wide - 1)) + abs(x - VM_AT(i - R / wide + 1)); up += 2 * abs(x - VM_AT(i - R / wide)); }
                #undef VM_AT
                if (up < b) b = up, a = s;
            }
            corners += a; above += b;
        }
        VF_SAY("   a mosaic in rows of %d? %.1f at the corners, %.1f right above\n", R, (double)corners / (2 * SPOTS * LONG), (double)above / (2 * SPOTS * LONG));
        if ((double)corners < least * (double)above) least = (double)corners / (double)above, best = R;
    }
    return best;
}
// Where a row begins, samples differ from those before them, and where a frame does, from those above, for each color. dx, up: how far away the ones of the same color are. That tells exactly where, among places that
// are `step` samples apart
static void vm_edges(const uint8_t *restrict p, int n, int dx, int32_t *restrict e) { for (int i = 0; i < n; i++) e[i] += 2 * abs(p[i] - p[i - dx]) - abs(p[i] - p[i + dx]) - abs(p[i - dx] - p[i - 2 * dx]); }
static void vm_sums(int32_t *e, int n, int dx) { for (int i = 0; i < n; i++) for (int d = 1; d < dx; d++) e[i] += e[i + d]; }
static void vm_begin(const uint8_t *in, int64_t n, int step, int dx, int up, VFound *v) {
    enum { SOME = 32, ROWS = 64, EACH = 256, OFF = 48, UP = 4, WIDE = 2 * OFF + 1, TALL = 2 * UP + 2 };
    const int R = (int)v->l.line[0], H = v->h.p[0].H; int m = v->frames, x = 0, y = 0, c = 0, moved = 0; int64_t top[TALL] = {0}, all = 0;
    if (m < 2 || R < 4 * OFF || H < 4 * UP || dx > 4 || up > 2) return;
    #define VM_SOME(k) v->from[m <= SOME ? (k) : (int)((int64_t)(k) * (m - 1) / (SOME - 1))]
    #define VM_BEST(e, is, most, by) for (int i = 0; i <= most; i += by) { if ((e)[i] > (e)[is]) is = i; if ((e)[-i] > (e)[is]) is = -i; }
    int32_t *const row = got(calloc((size_t)R + 4, 4));
    for (int k = 0; k < m && k < SOME; k++) for (int j = 0; j < ROWS; j++) vm_edges(in + VM_SOME(k) + (1 + (int64_t)j * (H - 2) / ROWS) * R, R, dx, row);      // the same number of samples for all, anywhere in the row
    memcpy(row + R, row, 4 * sizeof *row); vm_sums(row, R, dx);
    for (int i = 0; i < R; i += step) if (row[i] > row[x]) x = i;
    if (row[x] < 2 * (int64_t)row[0]) x = 0;
    if (x > R / 2) x -= R;
    free(row);
    for (int k = 0; k < m; k++) v->from[k] += x;
    if (x) v->from = got(realloc(v->from, (size_t)(m + 2) * sizeof *v->from));
    for (int last = 0; last < 2 && x; last++) {              // then there may be room for one more, before them or behind
        const int64_t by = last ? v->from[m - 1] : v->from[0], is = last ? 2 * by - v->from[m - 2] : 2 * by - v->from[1], a = up * (int64_t)R; int64_t rough = 0, other = 0;
        if (is < 0 || is + v->bytes > n || by < 0 || by + v->bytes > n) continue;
        for (int j = 1; j <= ROWS; j++) for (int i = 0; i < R; i++) { const int64_t q = (int64_t)j * (H - 1 - up) / ROWS * R + a + i; rough += abs(in[is + q] - in[is + q - a]); other += abs(in[by + q] - in[by + q - a]); }
        VF_SAY("   one more %s, at %lld: its rows differ by %lld, and by %lld in the next\n", last ? "behind them" : "before them", (long long)is, (long long)rough, (long long)other);
        if (rough > 2 * other) continue;
        if (!last) memmove(v->from + 1, v->from, (size_t)m * sizeof *v->from);
        v->from[last ? m : 0] = is; m++;
    }
    int32_t (*const side)[WIDE + 4] = got(calloc((size_t)m, sizeof *side));
#pragma omp parallel for num_threads(g_threads) schedule(static) if (m > 64)
    for (int k = 0; k < m; k++) {
        const int64_t p = v->from[k] - OFF, last = (n - p - WIDE - 8) / R;
        for (int j = 0; j < EACH; j++) { const int64_t at = 1 + (int64_t)j * (H - 2) / EACH; if (at <= last) vm_edges(in + p + at * R, WIDE + 3, dx, side[k]); }
        vm_sums(side[k], WIDE, dx);
    }
    for (int k = 0; k < m; k++) all += side[k][OFF];
    for (int k = 0; k < m; k++) {                            // and each frame on its own, if that is clear: half as much of an edge as others have, and twice as much as where most of them are
        const int32_t *const e = side[k] + OFF; int is = 0; VM_BEST(e, is, OFF, step)
        if ((int64_t)e[is] * m < all / 2 || e[is] < 2 * e[0]) is = 0;
        moved += is != 0; v->from[k] += is;
    }
    free(side);
    for (int k = 0; k < m && k < SOME; k++) for (int j = -UP; j < TALL - UP; j++) {
        const int64_t p = VM_SOME(k) + j * (int64_t)R, a = up * (int64_t)R; if (p < 2 * a || p + a + R > n) continue;
        int64_t e = 0; for (int i = 0; i < R; i++) { const uint8_t *const q = in + p + i; e += 2 * abs(q[0] - q[-a]) - abs(q[0] - q[a]) - abs(q[-a] - q[-2 * a]); }
        for (int d = 0; d < up && j + UP - d >= 0; d++) top[j + UP - d] += e;
    }
    if (R % step == 0) { const int64_t *const e = top + UP; VM_BEST(e, y, UP, 1) }
    VF_SAY("   they begin %d samples and %d rows later (%lld instead of %lld); %d by another number\n", x, y, (long long)top[UP + y], (long long)top[UP], moved);
    #undef VM_BEST
    #undef VM_SOME
    for (int64_t i = 0, end = 0; i < m; i++) { const int64_t is = v->from[i] + y * (int64_t)R; if (is >= end && is + v->bytes <= n) v->from[c++] = is, end = is + v->bytes; }
    v->frames = c;
}
// Frames begin where a group of samples does, and that isn't where they were found if there is something of another length between them. Then their colors are at other places of a row, too
static void vm_groups(const uint8_t *in, int64_t n, const VsRun *run, int64_t runs, int group, VFound *v) {
    const int planes = v->h.planes, dx = planes > 1 ? (int)v->l.dx[planes - 1] : v->mosaic ? 2 : 1, was = v->frames; int many[4] = {0}, by = 0;
    if (was < 2) return;
    int64_t *const had = got(malloc((size_t)was * sizeof *had)); memcpy(had, v->from, (size_t)was * sizeof *had);
    if (group > 1) for (int64_t t = 0, i = 0; t < was; t++) {
        while (i + 1 < runs && run[i + 1].to <= v->from[t] + v->bytes / 2) i++;
        const int64_t d = v->from[t] - run[i].to; int off = (int)((d % group + group) % group); if (off > group / 2) off -= group;
        v->from[t] -= off;
    }
    vm_begin(in, n, group, dx, v->mosaic ? 2 : 1, v);
    if (planes > 1) {
        for (int t = 0, i = 0; t < v->frames; t++) {
            while (i + 1 < was && had[i + 1] <= v->from[t] + v->bytes / 2) i++;
            const int64_t off = had[i] - v->from[t]; if (llabs(off) < v->bytes / 2) many[(off % dx + dx) % dx]++;
        }
        for (int o = 1; o < dx; o++) if (many[o] > many[by]) by = o;
        if (by) VF_SAY("   their colors are %d samples farther on in a row\n", by);
        if (by & 1 && planes == 3 && v->l.dx[0] == 2) { const int sure = v->sure; vf_lay(v, v->kind[0] == 'u' ? VK_YUYV : VK_UYVY, (int)v->l.line[0], 1, v->h.p[0].H, 0); v->sure = sure; }
        else if (v->l.dx[0] > 2) for (int p = 0; p < planes; p++) v->l.at[p] = (v->l.at[p] + by) % dx;
    }
    free(had);
}
static inline int64_t vp_any(uint64_t *at, int64_t n) { *at += 0x9E3779B97F4A7C15u; return (int64_t)((unsigned __int128)*at * (uint64_t)n >> 64); }
// Is it a picture of a sensor, with rows of R samples? In a cell of 2 x 2, take the two greens less the others. In 8 cells side by side, that has the same sign nearly always: 0.96 to 1 of it stayed when they were added up, in
// weak light, too, and about 0.3 would by chance. It's so as well where rows are taken for half as long as they are, since the two halves of a picture take turns then, and for other forms of films. But the greens are alike,
// too: on average over the 8 cells they differed by 0.07 to 0.36 of what neighbors in a row or in a column do, and at most 1.2 times as much as samples of one color two rows apart. In 405 other films, where they differed by
// less than 0.8 of neighbors, that was 8.9 times as much or more. Which diagonal is green may differ in each frame and each part of the rows, since frames may have been found to begin in the middle of one.
// Returns how much greens differ, against neighbors. If they aren't alike as they should be, that's 8, since rows may be some samples longer or shorter, and 9 if the signs differ
static double vm_sensor(const uint8_t *in, const VFound *v, int R, int spots) {
    enum { EACH = 16, FRAMES = 4, PARTS = 8 };
    int64_t same = 0, size = 0, green[FRAMES * PARTS][2] = {{0}}, beside = 0, below = 0, least = 0, far = 0; uint64_t at = 0; const int64_t rows = R % 2 || R < 64 ? 0 : v->bytes / R; if (rows < 8) return 9;
    for (int k = 0; k < spots; k++) {
        const int t = k * FRAMES / spots, x = (int)vp_any(&at, (R - EACH) / 2 + 1) * 2; const uint8_t *const p = in + v->from[(int64_t)t * v->frames / FRAMES] + vp_any(&at, rows / 2 - 1) * 2 * R + x;
        const VfTwo *const w = (const VfTwo *)p, *const w1 = (const VfTwo *)(p + R), *const w2 = (const VfTwo *)(p + 2 * (int64_t)R); int16_t a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, all = 0;       // of two rows, and the third one's a and b
        for (int i = 0; i < EACH / 2; i++) {
            const int16_t a_ = w[i] & 255, b_ = (int16_t)(w[i] >> 8), c_ = w1[i] & 255, d_ = (int16_t)(w1[i] >> 8), z = (int16_t)(a_ + d_ - b_ - c_);
            a = (int16_t)(a + a_); b = (int16_t)(b + b_); c = (int16_t)(c + c_); d = (int16_t)(d + d_); e = (int16_t)(e + (w2[i] & 255)); f = (int16_t)(f + (w2[i] >> 8)); all = (int16_t)(all + (z < 0 ? -z : z));
        }
        int64_t *const g = green[t * PARTS + x * PARTS / R]; g[0] += 2 * abs(a - d); g[1] += 2 * abs(b - c); far += abs(a - e) + abs(b - f);
        size += all; same += abs(a + d - b - c); beside += abs(a - b) + abs(c - d); below += abs(a - c) + abs(b - d);
    }
    for (int k = 0; k < FRAMES * PARTS; k++) least += green[k][0] < green[k][1] ? green[k][0] : green[k][1];
    return same * 10 <= size * 7 ? 9 : least > 2 * far ? 8 : (double)least / (double)((beside < below ? beside : below) + 1);
}
// How much do samples differ from those before them where rows of R samples begin, against everywhere else? If rows have another length, that place moves from row to row, and none stands out. In each of some frames, since it
// is at another place there if something lies between them
static double vm_seam(const uint8_t *in, const VFound *v, int R) {
    enum { FRAMES = 4, ROWS = 64 };
    const int H = (int)(v->bytes / R) - 1, m = v->frames < FRAMES ? v->frames : FRAMES; int64_t all = 0, most = 0; int *const side = got(malloc(((size_t)R + 1) * sizeof *side)); if (H < 2) { free(side); return 0; }
    for (int t = 0; t < m; t++) {
        const uint8_t *const p = in + v->from[(int64_t)t * v->frames / m] + 2; int64_t best = 0; memset(side, 0, ((size_t)R + 1) * sizeof *side);
        for (int j = 0; j < ROWS; j++) { const uint8_t *const q = p + (int64_t)j * H / ROWS * R; for (int i = 0; i <= R; i++) side[i] += abs(q[i] - q[i - 2]); }
        for (int i = 0; i < R; i++) { all += side[i]; if (side[i] + side[i + 1] > best) best = side[i] + side[i + 1]; }
        most += best;
    }
    free(side);
    return (double)most * R / (double)(2 * all + 1);
}
// frames.h goes by what comes again. If all of a picture moves, or has much fine detail, that isn't exactly as far apart as frames are, and other rows seem to fit better. But where rows begin, samples are unlike those before
// them, and where frames do, those above, at places that are equally far apart in the whole film. R: the length of a row. about: how far apart frames seem to be, from the one at `at` on. They move by up to 16 rows
// and 64 samples from one to the next. Returns 0 if that isn't clear
static inline int64_t vm_differ(const uint8_t *a, const uint8_t *b) { int s = 0; for (int i = 0; i < 64; i++) s += abs(a[i] - b[i]); return s; }
static int vm_film(const uint8_t *in, int64_t n, int R, int64_t about, int64_t at, VFound *v) {
    enum { FRAMES = 8, ROWS = 64, BESIDE = 64, UP = 16, LONG = 64, SOME = 32 };
    const int H = (int)(about / R), m = (n - at) / about < FRAMES ? (int)((n - at) / about) : FRAMES; if (m < 2 || H < 4 * UP || R < 4 * BESIDE) return 0;
    int32_t *const e = got(calloc((size_t)m * (size_t)(R + 4), 4)), *const s = got(malloc((size_t)R * 4)); int64_t most = -((int64_t)1 << 40), all = 0; int c = 0, by = 0;
    for (int t = 0; t < m; t++) {
        int32_t *const x = e + (int64_t)t * (R + 4);
        for (int j = 0; j < ROWS; j++) { const int64_t p = at + t * about + (int64_t)j * H / ROWS * R; if (p >= 4 && p + R + 4 <= n) vm_edges(in + p, R, 2, x); }
        memcpy(x + R, x, 16); vm_sums(x, R, 2);
        for (int i = 0; i < R; i++) all += abs(x[i]);
    }
    for (int odd = 0; odd < 2; odd++) for (int d = -BESIDE + (int)((about + BESIDE + odd) & 1); d <= BESIDE; d += 2) {        // by how many samples it moves. A picture has an even number of them, so another one has to be clearly better
        const int gap = (int)((about - d) % R); memset(s, 0, (size_t)R * 4);
        for (int t = 0; t < m; t++) for (int k = 0; k < (gap > 1 && gap < R - 1 ? 2 : 1); k++) {        // rows above the place where a frame begins belong to the one before it. (By one sample farther on, edges would count twice)
            const int32_t *const x = e + (int64_t)t * (R + 4); const int off = (int)(((-(int64_t)t * d - k * (int64_t)gap) % R + R) % R);
            for (int i = 0; i < R - off; i++) s[i] += x[i + off];
            for (int i = R - off; i < R; i++) s[i] += x[i + off - R];
        }
        for (int i = 0; i < R; i++) if (s[i] - most > (odd ? most / 4 : 0)) most = s[i], c = i, by = d;
    }
    free(e); free(s);
    VF_SAY("   edges of rows of %d: %.1f at %d, against %.1f elsewhere; it moves by %d\n", R, (double)most / (m * ROWS), c, (double)all / ((double)m * R * ROWS), by);
    if (most * R < 4 * all) return 0;
    const int64_t near = about - by; const int off = UP * FRAMES, far = (int)(near / R) + 2 * off + 2;        // from the row `off` above it to as many below
    int64_t *const u = got(calloc((size_t)(m * (far + 1)), sizeof *u)), best = INT64_MIN, sum = 0; int first = 0, up = 0;
    for (int t = 0; t < m; t++) for (int r = 0; r < far; r++) {
        const int64_t p = at + t * near + c + (int64_t)(r - off) * R; if (p < 4 * (int64_t)R || p + 3 * (int64_t)R > n) continue;
        int64_t is = 0; for (int i = 0; i + LONG <= R; i += R < 32 * LONG ? LONG : 4 * LONG) { const uint8_t *const q = in + p + i; is += 2 * vm_differ(q, q - 2 * R) - vm_differ(q, q + 2 * R) - vm_differ(q - 2 * R, q - 4 * R); }
        u[t * (far + 1) + r] = is; sum += llabs(is);
    }
    #define VM_AT(t, r, k) u[(t) * (int64_t)(far + 1) + off + (r) - (t) * (k)]           // t < FRAMES, so r may be from 0 on, up to near / R + UP
    for (int k = -UP; k <= UP; k++) for (int r = 0; r <= near / R - k; r++) {
        int64_t is = 0; for (int t = 0; t < m; t++) is += VM_AT(t, r, k) + VM_AT(t, r + 1, k);
        if (is > best) best = is, first = r, up = k;
    }
    int64_t D = near - up * (int64_t)R, from = at + c + first * (int64_t)R;
    for (int parts = 4; parts > 1; parts--) {                // or are that some frames? Then there are such edges between, too
        const int64_t each = D / parts, rows = (each + R / 2) / R, r = first >= rows ? first - rows : first + rows; if (D % parts || rows < 4 * UP || r < 1) continue;
        int64_t is = 0; for (int t = 0; t < m; t++) is += VM_AT(t, r - 1, up) + VM_AT(t, r, up) + VM_AT(t, r + 1, up);
        if (is * 2 > best) { D = each; break; }
    }
    #undef VM_AT
    free(u); from -= from / D * D;
    VF_SAY("   and of frames: %.0f at row %d, against %.0f elsewhere; it moves by %d rows. So they are %lld apart, from %lld\n", (double)best / m, first, (double)sum / m / far, up, (long long)D, (long long)from);
    if (best * far < 6 * sum) return 0;
    const int rows = (int)(D / R), many = (int)((n - from) / D + ((n - from) % D >= rows * (int64_t)R)); if (many < 2) return 0;
    int good = 0, seen = 0, more = 0;                        // and that in all of the film? If the first look saw hardly any rows but those above that place, they are the ones that c is for
    for (int part = 0; part < (D % R ? 3 : 1) && good * 4 <= seen * 3; part++) for (int i = good = seen = 0; i < SOME && i < many; i++) {
        more = part == 0 ? 0 : part == 1 ? (int)(D % R) : -(int)(D % R);
        const int64_t p = from + more + (many <= SOME ? i : (int64_t)i * (many - 1) / (SOME - 1)) * D; int64_t is = 0, other = 0; if (p < 0 || p + rows * (int64_t)R + 2 > n) continue;
        for (int j = 1; j <= ROWS; j++) { const uint8_t *const q = in + p + (int64_t)j * (rows - 2) / ROWS * R; if (q - in < 2 * BESIDE) continue; is += abs(q[0] - q[-2]) + abs(q[1] - q[-1]); for (int o = 4; o < 20; o += 2) other += abs(q[o] - q[o - 2]) + abs(q[-o] - q[-o - 2]); }
        good += is * 8 > other; seen++;
    }
    VF_SAY("   %d x %d, %d frames, clear in %d of %d\n", R, rows, many, good, seen);
    if (good * 4 < seen * 3 || seen < 2) return 0;
    int64_t *const f = got(malloc((size_t)many * sizeof *f)); int c_ = 0; for (int t = 0; t < many; t++) { const int64_t p = from + more + t * D; if (p >= 0 && p + rows * (int64_t)R <= n) f[c_++] = p; }
    free(v->from); *v = (VFound){.from = f, .frames = c_}; vf_lay(v, VK_GRAY, R, 1, rows, 0); v->mosaic = 1;
    return 1;
}
// As vf_among(), also for such pictures. run: the groups of `group` samples that these came from, if frames begin with one, or NULL
static int vm_among(const uint8_t *in, int64_t n, const VsRun *run, int64_t runs, int group, VFound *v, VfSeen *seen) {
    const int found = vf_among(in, n, !run, 0, v, seen), R = seen->bits ? 0 : vm_rows(in, n, 1, 0, seen); VFound w = {0}; VfSeen other = {0}; int64_t about[4] = {0}, at[4] = {0}; int many = 0;
    #define VM_FITS(w) ((w)->bytes % R == 0 && (w)->l.line[0] % R == 0 && (w)->frames * (w)->bytes >= n / 2)      // whatever planes it was taken for
    #define VM_ABOUT(w) if ((w)->frames > 1) { const int f_ = (w)->frames > 8 ? (w)->frames / 3 : 0; at[many] = (w)->from[f_]; about[many++] = (w)->from[f_ + 1] - (w)->from[f_]; }
    if (R) { VM_ABOUT(v) if (seen->again) about[many++] = seen->again; }
    if (R && (!found || !VM_FITS(v)) && vf_among(in, n, 0, 2 * R, &w, &other)) {
        VF_SAY("   with rows of %d: %s, %d x %d in rows of %lld, %d frames of %lld from %lld\n", 2 * R, w.kind, w.h.p[0].W, w.h.p[0].H, (long long)w.l.line[0], w.frames, (long long)w.bytes, (long long)w.from[0]);
        VM_ABOUT(&w)
        if (VM_FITS(&w)) free(v->from), *v = w; else free(w.from);
    }
    if (R && other.again) about[many++] = other.again;
    for (int i = 0; i < many && !v->mosaic; i++) vm_film(in, n, R, about[i], at[i], v);
    if (R && !v->mosaic && v->from && VM_FITS(v)) { vf_lay(v, VK_GRAY, R, 1, (int)(v->bytes / R), 0); v->mosaic = 1; }
    enum { OFF = 64, SPOTS = 1024 };                         // fine detail makes neighbors as unlike as two colors are, so rows may have been found some samples too long, or two or four in one
    for (int part = 1; v->frames > 1 && !v->sure && part <= 4 && !v->mosaic; part *= 2) {
        const int L = (int)(v->l.line[0] / part) / 2 * 2; double is[2 * OFF + 1], least = 9, seam = 0; int best = 0; if (vm_sensor(in, v, L, SPOTS) >= 9) continue;
        for (int o = -OFF; o <= OFF; o++) { double *const i = &is[o + OFF]; *i = vm_sensor(in, v, L + 2 * o, SPOTS / 8); if (*i < 1) *i = vm_sensor(in, v, L + 2 * o, SPOTS); if (*i < least) least = *i; }      // (with fewer spots it gets less)
        if (least > 0.6) continue;
        for (int o = -OFF; o <= OFF; o++) if (is[o + OFF] < least + 0.15) { const double e = vm_seam(in, v, L + 2 * o); if (e > seam) seam = e, best = L + 2 * o; }
        VF_SAY("   cells of a sensor: their greens differ by %.2f, and rows of %d have the clearest edge, %.2f\n", least, best, seam);
        const int f = v->frames > 8 ? v->frames / 3 : 0; if (seam < 2 || vm_film(in, n, best, v->from[f + 1] - v->from[f], v->from[f], v)) continue;
        if (v->bytes % best == 0) vf_lay(v, VK_GRAY, best, 1, (int)(v->bytes / best), 0), v->mosaic = 1;
    }
    #undef VM_ABOUT
    #undef VM_FITS
    if (found && group > 1 && group != 3 && !v->mosaic && v->h.planes == 3 && v->l.dx[0] == 1 && v->l.line[1] == v->l.line[0]) vf_lay(v, VK_GRAY, (int)v->l.line[0], 1, (int)(v->bytes / v->l.line[0]), 0);        // no planes lie one behind the other there
    if (v->mosaic || (found && group > 1 && group != 3 && v->q.whole == VF_ALONE && !v->pad)) vm_groups(in, n, run, runs, group, v);        // (words of three are looked at in vs_find())
    if ((found || v->mosaic) && v->frames < 2) { free(v->from); *v = (VFound){0}; return 0; }
    return found || v->mosaic;
}
