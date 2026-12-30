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
// As vf_among(), also for such pictures. run: the groups of `group` samples that these came from, if frames begin with one, or NULL
static int vm_among(const uint8_t *in, int64_t n, const VsRun *run, int64_t runs, int group, VFound *v, VfSeen *seen) {
    const int found = vf_among(in, n, !run, 0, v, seen), R = seen->bits ? 0 : vm_rows(in, n, 1, 0, seen); VFound w = {0}; VfSeen other;
    #define VM_FITS(w) ((w)->bytes % R == 0 && (w)->l.line[0] % R == 0 && (w)->frames * (w)->bytes >= n / 2)      // whatever planes it was taken for
    if (R && (!found || !VM_FITS(v)) && vf_among(in, n, 0, 2 * R, &w, &other)) {
        VF_SAY("   with rows of %d: %s, %d x %d in rows of %lld, %d frames of %lld from %lld\n", 2 * R, w.kind, w.h.p[0].W, w.h.p[0].H, (long long)w.l.line[0], w.frames, (long long)w.bytes, (long long)w.from[0]);
        if (VM_FITS(&w)) free(v->from), *v = w; else free(w.from);
    }
    if (R && v->from && VM_FITS(v)) { vf_lay(v, VK_GRAY, R, 1, (int)(v->bytes / R), 0); v->mosaic = 1; }
    #undef VM_FITS
    if (found && group > 1 && group != 3 && !v->mosaic && v->h.planes == 3 && v->l.dx[0] == 1 && v->l.line[1] == v->l.line[0]) vf_lay(v, VK_GRAY, (int)v->l.line[0], 1, (int)(v->bytes / v->l.line[0]), 0);        // no planes lie one behind the other there
    if (v->mosaic || (found && group > 1 && group != 3 && v->q.whole == VF_ALONE && !v->pad)) vm_groups(in, n, run, runs, group, v);        // (words of three are looked at in vs_find())
    if ((found || v->mosaic) && v->frames < 2) { free(v->from); *v = (VFound){0}; return 0; }
    return found || v->mosaic;
}
