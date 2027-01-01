// A second opinion on where frames are, for pictures that hardly change: screens, slides, drawings.
//
// frames.h asks what is like its neighbors, and most of a screen is like all of them: any length of rows will do. But there a frame is like the one before it, byte for byte, which tells the
// distance between them exactly. What is left of that distance behind the last row then tells the length of the rows, and what each layout would cost tells the rest.
#pragma once
// (included by frames.h)

enum { VF_ASKED = 9, VF_HINTS = 8, VF_WAYS = 12, VF_SOME = 1024, VF_LONG = 256 };
typedef struct { int64_t D, least; float sure; int even; } VfApart;      // how far apart frames are, usually and at least; even: always as far
static int vf_by(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }

// Distances of `least` bytes or more after which the same eight bytes come again, those with most votes first. Some places are picked by their own bytes, so that the same ones are picked again
static int vf_repeats(const uint8_t *in, int64_t n, int64_t least, int64_t *D, int most) {
    enum { SEEN = 1 << 14, VOTES = 1 << 12, STEP = 256 };
    typedef uint32_t Words __attribute__((vector_size(VF_BYTES)));
    Words PLACE; for (int l = 0; l < VF_BYTES / 4; l++) PLACE[l] = 1u << 4 * (l % 8);
    const int64_t end = n < (int64_t)96 << 20 ? n : (int64_t)96 << 20; int found = 0; int many[VF_HINTS];
    int64_t *const last = got(malloc(SEEN * sizeof *last)), *const away = got(calloc(VOTES, sizeof *away)); uint32_t *const votes = got(calloc(VOTES, sizeof *votes)), *const what = got(calloc(SEEN, sizeof *what));
    for (int i = 0; i < SEEN; i++) last[i] = -1;
    for (int64_t x = 0; x + STEP + 72 <= end; x += STEP) {
        #define VF_PICKED(at) Words a, b; memcpy(&a, at, VF_BYTES); memcpy(&b, at + 4, VF_BYTES); const Words is = (Words)(a * 0x9E3779B1u + b * 0x85EBCA77u < 1u << 20) & (Words)(a != b)      // (flat areas say nothing)
        union { Words v[STEP / VF_BYTES]; uint32_t x[STEP / 4]; } which; uint32_t some = 0;     // a bit for each place: those of 32 places are in 8 numbers
        for (int k = 0; k < STEP / VF_BYTES; k++) { which.v[k] = (Words){0}; for (int o = 0; o < 4; o++) { VF_PICKED(in + x + VF_BYTES * k + o); which.v[k] |= is & PLACE << o; } }
        for (int k = 0; k < STEP / 4; k++) some |= which.x[k];
        if (!some) continue;
        int64_t before = -9;
        for (int k = 0; k < STEP; k += 64) {
            uint32_t half[2] = {0, 0}; for (int l = 0; l < 16; l++) half[l / 8] |= which.x[k / 4 + l];
            uint64_t here = half[0] | (uint64_t)half[1] << 32;
            for (; here; here &= here - 1) {
                const int64_t p = x + k + __builtin_ctzll(here); uint32_t a, b; memcpy(&a, in + p, 4); memcpy(&b, in + p + 4, 4);
                const uint32_t h = a * 0x9E3779B1u + b * 0x85EBCA77u, at = h >> 6 & (SEEN - 1), sign = h << 26 | (a ^ b >> 7) >> 6;
                if (last[at] >= 0 && what[at] == sign && p - last[at] >= least && p - before > 8) {
                    const int64_t D_ = p - last[at]; uint32_t v = (uint32_t)((uint64_t)D_ * 0x9E3779B97F4A7C15u >> 52);
                    for (int t = 0; t < 8 && votes[v] && away[v] != D_; t++) v = (v + 1) & (VOTES - 1);
                    if (!votes[v]) away[v] = D_;
                    if (away[v] == D_) votes[v]++; else votes[v]--;
                }
                last[at] = p; what[at] = sign; before = p;
            }
        }
        #undef VF_PICKED
    }
    for (int i = 0; i < VOTES; i++) {
        if (votes[i] < 4) continue;
        int j = found < most ? found++ : (int)votes[i] > many[most - 1] ? most - 1 : -1;
        if (j < 0) continue;
        for (; j && many[j - 1] < (int)votes[i]; j--) many[j] = many[j - 1], D[j] = D[j - 1];
        many[j] = (int)votes[i]; D[j] = away[i];
    }
    VF_SAY("\n   repeats:"); for (int i = 0; i < found; i++) VF_SAY(" %lld (%d)", (long long)D[i], many[i]);
    free(last); free(away); free(votes); free(what);
    return found;
}

// How sure is it that the data comes again about D bytes on (0 to 1)? *even: always at the same distance, which is then *D; or else the usual one is, and *near_ the shortest. What scrolls comes
// again elsewhere, and what stays beside it at D: then it is that, if it is seen nearly everywhere
static float vf_comes(const VfData *d, int64_t *D, int64_t reach, int64_t *near_, int *even, VfApart *other) {
    int64_t away[VF_ASKED]; float sure = 0; int m = 0, all = 0; const int64_t room = d->n - *D - reach - VF_SPOT - 8, part = *D / 3 < room ? *D / 3 : room, w = 2 * reach + 1;      // (in less than a frame, or else what lies between them would often be in the middle)
    *even = 0; *near_ = *D;
    if (*D <= reach || part < 16384) return 0;
    float *const sum = got(calloc((size_t)w, sizeof *sum)); double had_ = 0, usual_ = 0, just = 0; int stays = 0;
    for (int k = 0; k < VF_ASKED; k++) {
        VfSpots s; float had, usual; const int64_t x = (room - part) * k / (VF_ASKED - 1);
        if (k && room - part < VF_ASKED * 1000) break;       // all of them would be the same place
        vf_spots(d, x, part, &s);
        const int64_t y = vf_link(d, &s, x, *D - reach, w, &had, &usual, sum);
        if (y < 0 || usual < 32) continue;                   // nothing is there to see
        const float there = vf_apart(d, &s, x, *D);
        all++; had_ += had; usual_ += usual; just += there; stays += there < 0.9f * usual;
        if (2 * had < usual) sure += 1 - 2 * had / usual, away[m++] = y;
    }
    // one distance for all of them?
    int64_t is = 0; for (int64_t i = 0; i < w; i++) if (sum[i] < sum[is]) is = i;
    if (sum[reach] < 1.2f * sum[is] + 4 * (float)all) {      // the one that was asked for, if it does as well
        if (sum[is] - had_ < 0.25 * (usual_ - had_)) *other = (VfApart){*D - reach + is, *D - reach + is, (float)(1 - sum[is] / usual_), 1};
        is = reach;
    }
    const double one = sum[is] - had_, most = usual_ - had_; free(sum);
    if (!all) return 0;
    VF_SAY(" [%lld: %.0f, each its own %.0f, any %.0f]", (long long)(*D - reach + is), (one + had_) / all, had_ / all, usual_ / all);
    if (one >= 0.25 * most && had_ > 0.35 * usual_ && stays * 5 >= all * 3 && just < 0.9 * usual_) { *even = 1; return (float)(1 - just / usual_); }
    if (one < 0.25 * most) { *even = 1; *D = *near_ = *D - reach + is; return (float)(1 - (one + had_) / usual_); }
    if (!m) return 0;
    qsort(away, (size_t)m, sizeof *away, vf_by);
    *D = away[m / 2]; *near_ = away[m / 4];
    return sure / (float)all;
}
// What a row costs if the best of two neighbors foretells it: the one above, or the one before it of its kind. For planes, for planes with rows of half the length, for samples whose kind comes
// again after 2, 3 and 4 of them, and for two colors and two of the first plane in turn, which is at odd places or at even ones
enum { VR_PLANE, VR_HALF, VR_TWO, VR_THREE, VR_FOUR, VR_ODD, VR_EVEN, VR_KINDS };
// colors: is it asked for 3 and 4 of them? Else they cost what they did last
static void vf_row(const VfData *d, int64_t p, uint32_t luck, int colors, float *last, float *to) {
    const int R = d->R, W = d->wide, half = (R / W + 1) / 2 * W, quarter = R / W / 4 & ~3, part = quarter < 48 ? quarter & ~1 : 48; const uint8_t *const in = d->in;
    if (p < R + 8 * W || p + R + 8 > d->n) return;
    if (colors) last[0] = last[1] = 0;
    for (int k = 0; k < 4; k++, luck = luck * 1103515245 + 12345) {
        const uint8_t *const a = in + p + (int64_t)(k * quarter + (int)((uint64_t)luck * (uint64_t)((quarter - part) / 4 + 1) >> 32) * 4) * W; int left[3], c[2][2]; uint16_t u[64];
        const int up = vf_piece(d, a, a - R, part), up2 = vf_piece(d, a, a - half, part);
        left[1] = vf_piece(d, a, a - W, part);
        for (int o = 0; o < 2; o++) { vf_take(d, a, a - (2 << o) * W, part, u); c[1][o] = vf_sum(u, VF_ODD, VF_ODD); c[0][o] = vf_sum(u, VF_FIRST, VF_FIRST) - c[1][o]; }
        left[2] = c[0][0] + c[1][0];
        #define VF_LESS(a, b) (float)((a) < (b) ? (a) : (b)) / (float)(4 * part)
        to[VR_PLANE] += VF_LESS(up, left[1]); to[VR_HALF] += VF_LESS(up2, left[1]); to[VR_TWO] += VF_LESS(up, left[2]); for (int o = 3; o < 5 && colors; o++) { const int above = vf_colors(d, a, a - R, o, part), beside = vf_colors(d, a, a - o * W, o, part); last[o - 3] += VF_LESS(above, beside); }
        to[VR_ODD] += VF_LESS(up, c[1][0] + c[0][1]); to[VR_EVEN] += VF_LESS(up, c[0][0] + c[1][1]);
        #undef VF_LESS
    }
    to[VR_THREE] += last[0]; to[VR_FOUR] += last[1];
}
static int vf_before(const VFound *v, int64_t x) { int lo = -1, hi = v->frames; while (hi - lo > 1) { const int m = (lo + hi) / 2; if (v->from[m] <= x) lo = m; else hi = m; } return lo; }      // the last frame that begins there or before
// What the data would cost with these frames, for each sample: what lies outside of them as sound or as noise, unless it is all one value, and in them what is foretold best by a neighbor or by the frame before. If all that is seen moves,
// then frames that are shifted by as much each time would seem to be better, so the distances of another way to lay them out count for this one, too.
// If less than a frame is left at an end, the number of rows may be wrong. But a look into a longer file begins and ends anywhere, and then that says nothing. It was a third of the cost of 3 frames in view, so that rows were
// taken for frames, or 4 frames laid over the 3 from the middle of the one that wasn't whole
static int vf_open;                                          // 1: what is searched begins within a longer file, 2: it ends there
static void vf_inside(const VFound *v, int64_t n, int64_t *lo, int64_t *hi) {
    if (v->frames < 1) return;
    const int64_t first = v->from[0], end = v->from[v->frames - 1] + v->bytes; if (vf_open & 1 && first < v->bytes && first > *lo) *lo = first; if (vf_open & 2 && n - end < v->bytes && end < *hi) *hi = end;
}
static double vf_worth(const VfData *d, const VFound *v, const VFound *other) {
    enum { SEEN = 2304 };
    const int W = d->wide, R = v->q.R, H = v->h.p[0].H, mixed = v->kind[0] == 'u' || v->kind[0] == 'y', colors = v->q.whole == VF_ALONE && !mixed && v->dx > 2 * W ? v->dx / W : 0; double all = 0, out = 0; int m = 0, seen = 0; uint64_t at = 0; int64_t lo = 0, hi = d->n, in = v->bytes * v->frames;
    static const uint8_t before[8] = {4, 6, 8, 12, 16, 18, 24, 32};         // bytes to all channels of sound: 2, 6 or 8 of 2, 3 or 4 bytes
    vf_inside(v, d->n, &lo, &hi); vf_inside(other, d->n, &lo, &hi);
    if (vf_open) for (int i = in = 0; i < v->frames; i++) { const int64_t a = v->from[i] > lo ? v->from[i] : lo, b = v->from[i] + v->bytes < hi ? v->from[i] + v->bytes : hi; if (b > a) in += b - a; }
    for (int k = 0; k < SEEN; k++) {                         // at the same places for both ways
        at += 0x9E3779B97F4A7C15u;
        const int64_t o = (int64_t)((unsigned __int128)at * (uint64_t)(d->n - 32 * W - 2) >> 64); int64_t moved = 0;
        if (o < lo || o >= hi) continue;
        seen++;
        const int i = vf_before(v, o); if (i < 0 || o - v->from[i] >= v->bytes) {
            const uint8_t *const a = d->in + o; if (!vf_piece(d, a + W, a, 30)) continue;
            int c = 384 * 30; for (int j = 0; j < 8 && o >= 32; j++) if (before[j] % W == 0) { const int b = vf_piece(d, a, a - before[j], 30) * 5 / 4; if (b < c) c = b; }
            out += c; continue;
        }
        const int64_t x = v->from[i], D = i ? x - v->from[i - 1] : 0, p = (o - x) / W * W;
        if (i && other->frames > 1) { const int g = vf_before(other, o), j = g < 1 ? 1 : g; const int64_t E = other->from[j] - other->from[j - 1], times = (E + D / 2) / D; if (E != D && times > 0 && times < 9 && llabs(E - times * D) < times * v->bytes / 8) moved = E; }
        const int first = p < (int64_t)R * H, line = first || v->q.whole ? (v->q.whole == VF_PAIRS && !first ? vf_pairs(v->q) : R) : (R / W + 1) / 2 * W, by = v->q.whole == VF_PAIRS && !first ? 2 * W : v->q.whole == VF_ALONE ? v->dx : W;
        if (x + p < line + 8) continue;
        #define VF_ALIKE(b) (colors ? vf_colors(d, a, b, colors, 32) : vf_piece(d, a, b, 32))
        const uint8_t *const a = d->in + x + p; const int up = VF_ALIKE(a - line); int left = 0;
        if (!mixed) left = VF_ALIKE(a - by);
        else for (int j = 0; j < 32; j++) { const int64_t q = x + p + j * W; left += vf_cost(vf_dif(d, q, q - ((((p / W + j) & 1) == (v->kind[0] == 'u')) ? 2 : 4) * W)); }
        int c = up < left ? up : left;
        if (i) { const int b = VF_ALIKE(a - D); if (b < c) c = b; }
        if (moved && x + p >= moved + W) { const int b = VF_ALIKE(a - moved); if (b < c) c = b; }
        #undef VF_ALIKE
        all += c; m++;
    }
    const double each = m ? all / m / 32 : 1e9, share = hi > lo ? (double)in / (double)(hi - lo) : 1;
    return each * share + (1 - share) * (seen - m ? out / 30 / (seen - m) : 384);
}
// How much what is one row above costs, if a row has R bytes (VF_FAR at most, and there are more). It is asked at some places where there is something to see
static void vf_somewhere(const VfData *d, int64_t *some) {
    uint64_t at = 0;
    for (int k = 0; k < VF_SOME; k++) {
        int64_t p = 0; int busy = -1;
        for (int t = 0; t < 6; t++) {
            at += 0x9E3779B97F4A7C15u;
            const int64_t o = VF_FAR + (int64_t)((unsigned __int128)at * (uint64_t)(d->n - VF_FAR - 80) >> 64); const int b = vf_busy(d->in + o, 32);
            if (b > busy) busy = b, p = o;
        }
        some[k] = d->wide == 2 ? p + (vf_parity(d, p, 64) ^ (int)(p & 1)) : p;
    }
}
static float vf_above(const VfData *d, int R, const int64_t *some) {
    int64_t s = 0; for (int k = 0; k < VF_SOME; k++) s += vf_piece(d, d->in + some[k], d->in + some[k] - R, 32);
    return (float)s / (float)(32 * VF_SOME);
}

// Is a row of one value, and the one after it of the same?
static int vf_flat(const VfData *d, int64_t p) {
    const int R = d->R, W = d->wide;
    for (int i = W; i + W <= 2 * R; i += W) if (memcmp(d->in + p, d->in + p + i, (size_t)W)) return 0;
    return 1;
}
// Do frames of V rows at x[] have three planes, or one? Then rows change at a third and at two thirds of them, or do at one and the second and third plane, of a picture without colors, are alike.
// Between two colors a border can't be seen where both begin and end with black rows
static int vf_three(const VfData *d, const int64_t *x, int m, int V) {
    enum { ROWS = 48 };
    const int R = d->R, H = V / 3; double e[2] = {0}, all = 0, ab = 0, bc = 0; int c = 0, flat = 0;
    if (V % 3 || H < 16) return 0;
    for (int f = 0; f < 8 && f < m; f++) {
        const int64_t a = x[m <= 8 ? f : (int)((int64_t)f * (m - 1) / 7)]; if (a + (int64_t)V * R + R > d->n) break;
        for (int k = 0; k < 2; k++) e[k] += vf_differs(d, a + (int64_t)(k + 1) * H * R, R) - 0.5 * (vf_differs(d, a + (int64_t)((k + 1) * H - 1) * R, R) + vf_differs(d, a + (int64_t)((k + 1) * H + 1) * R, R));
        const int odd = vf_odd_in(d, a, (int64_t)V * R);
        for (int k = 0; k < ROWS; k++) {
            const int64_t p = a + (int64_t)(1 + (int64_t)k * (V - 2) / ROWS) * R, q = a + (int64_t)((int64_t)k * (H - 1) / ROWS) * R; const int step = d->wide * (R / d->wide / 128 | 1); int s = 0, u = 0, i = odd;
            all += vf_differs(d, p, R) / ROWS;
            for (int n_ = 0; n_ < 127 && i + d->wide <= R; i += step, n_++) s += vf_dif(d, q + i, q + i + (int64_t)H * R), u += vf_dif(d, q + i + (int64_t)H * R, q + i + 2 * (int64_t)H * R);
            ab += (double)s / ROWS / 127; bc += (double)u / ROWS / 127;
        }
        flat += vf_flat(d, a + (int64_t)(2 * H - 1) * R);
        c++;
    }
    if (!c) return 0;
    VF_SAY(" thirds: edges %.1f %.1f of %.1f, unlike %.1f %.1f;", e[0] / c, e[1] / c, all / c, ab / c, bc / c);
    all = 2 * all + 2 * c;
    return e[0] > all && (e[1] > all || 3 * bc < ab || flat == c);
}
// How much the steps from sample to sample are like those `apart` rows farther on, in `rows` rows from the one after `skip` others on, in frames at x[]: 1 if they are the same, about 0 if they have nothing in common
enum { VF_FEW = 4 };
static double vf_steps_alike(const VfData *d, const int64_t *x, int m, const int *odd, int skip, int rows, int apart, int some) {      // odd: of the first samples of VF_FEW frames, from the first to the last
    enum { FRAMES = VF_FEW, ACROSS = 256 };
    const int R = d->R, W = d->wide, step = W * (R / W / ACROSS | 1), c = m < FRAMES ? m : FRAMES; double ab = 0, aa = 0, bb = 0; uint32_t z = 1;
    #define VF_SAMPLE(p) (W == 1 ? d->in[p] : d->in[p] | d->in[(p) + 1] << 8)
    for (int k = 0; k < some; k++) {
        z = z * 1103515245u + 12345u;
        const int64_t p = x[(int64_t)(k % c) * (m - 1) / (c > 1 ? c - 1 : 1)] + (skip + (int64_t)((uint64_t)(z >> 8) * (uint64_t)rows >> 24)) * R, q = p + (int64_t)apart * R; int64_t xy = 0, xx = 0, yy = 0;
        if (q + R > d->n) continue;
        for (int i = odd[k % c]; i + 2 * W <= R; i += step) { const int u = VF_SAMPLE(p + i + W) - VF_SAMPLE(p + i), v = VF_SAMPLE(q + i + W) - VF_SAMPLE(q + i); xy += (int64_t)u * v; xx += (int64_t)u * u; yy += (int64_t)v * v; }
        ab += (double)xy; aa += (double)xx; bb += (double)yy;
    }
    return aa > 0 && bb > 0 ? ab / sqrt(aa * bb) : 0;
}
// Red, green and blue have the same detail at the same places. That tells how many rows each plane has, even if black rows hide where they meet, and if what was taken for a frame was one plane or two.
// Colors that are kept apart from the brightness have little in common with it, but no value for black either that all three share
static void vf_same_detail(const VfData *d, VFound *v, int bits) {
    enum { BESIDE = 8, REACH = 16, SOME = 256, FEW = 24, MOST = 512 };
    const int R = d->R, W = d->wide, m = v->frames, gray = v->h.planes == 1, V = v->h.p[0].H * v->h.planes; int64_t *const x = v->from, step = d->n - x[0]; int even = 1;
    if (m < 2) return;
    for (int i = 0; i + 1 < m; i++) { if (x[i + 1] - x[i] < step) step = x[i + 1] - x[i]; even &= x[i + 1] - x[i] == x[1] - x[0]; }
    const int rows = (int)(step / R), close = even && step - v->bytes < R; int H = 0, planes = 3; double best = 0;       // close: there is nothing between them
    int odd[VF_FEW]; for (int k = 0, c = m < VF_FEW ? m : VF_FEW; k < VF_FEW; k++) odd[k] = vf_odd_in(d, x[(int64_t)(k % c) * (m - 1) / (c > 1 ? c - 1 : 1)], (int64_t)V * R);
    #define VF_ALIKE(h, some) vf_steps_alike(d, x, m, odd, 0, 3 * (h), h, some)
    #define VF_TWICE(h) vf_steps_alike(d, x, m, odd, skip, 2 * H, h, SOME)
    if (rows / 3 < 2 * BESIDE) return;
    if (VF_ALIKE(rows / 3, FEW) > 0.8) H = rows / 3;
    else for (int j = close && gray ? 1 : 3; j <= 3; j++) {
        int most = rows / j, least = most;
        if (gray) { if (close) most += REACH, least -= REACH; else least = (V + 2) / 3; }
        if (least < 2 * BESIDE) least = 2 * BESIDE;
        for (int h = most; h >= least && h > most - MOST; h--) { const double is = VF_ALIKE(h, FEW); if (is > best) best = is, H = h, planes = j; }
    }
    if (!H) return;
    int skip = 0; best = VF_TWICE(H);
    for (int by = 1; by < 3; by++) { const int was = skip; skip = by * H; const double is = VF_TWICE(H); if (is > best) best = is; else skip = was; }      // two pairs of planes in one frame, wherever that one begins
    for (int by = -1; by < 2; by += 2) { const double is = VF_TWICE(H + by); if (is > best) best = is, H += by; }
    const double up = VF_TWICE(H - BESIDE), down = VF_TWICE(H + BESIDE);
    if (best < 0.35 || best - (up > down ? up : down) < 0.12) return;
    if (planes < 3) {                                    // one plane after the other: in red, green and blue, or of a video without colors? There, each is most like the next one
        double next = 0, third = 0; int c = 0;
        for (int i = 0; i < SOME; i++) { const int64_t p = x[0] + (int64_t)i * (d->n - x[0] - (4 * (int64_t)H + 1) * R) / SOME / R * R; if (p < x[0]) break; next += vf_differs(d, p + (int64_t)H * R, H * R); third += vf_differs(d, p + 3 * (int64_t)H * R, 3 * H * R); c++; }
        VF_SAY("\n   detail: %.2f alike in rows %d apart, %.2f and %.2f beside; values differ by %.1f, those of the third after it by %.1f", best, H, up, down, next / (c + 1), third / (c + 1));
        if (!c || third > 0.92 * next) return;
    } else VF_SAY("\n   detail: %.2f alike in rows %d apart, %.2f and %.2f beside;", best, H, up, down);
    const int64_t size = 3 * (int64_t)H * R;
    if (close && (3 * H != V || step == size)) {         // any plane may have been taken for the first one, but data that can begin with a frame do. (A short mark between frames of that size stays where it is)
        const int over = (int)(x[0] % R), near = over > R / 2 ? over - R : over; int64_t from = x[0] < size && abs(near) <= 2 * W ? 0 : x[0], end = x[m - 1] + v->bytes; if (d->n - end < size) end = d->n;
        const int64_t c = (end - from) / size; if (c < 2 || c > 1 << 30) return;
        v->from = got(realloc(v->from, (size_t)c * sizeof *v->from)); v->frames = (int)c; for (int64_t i = 0; i < c; i++) v->from[i] = from + i * size;
    } else {                                             // rows that seemed to be missing are above the first one, as far as there is room
        if (size > step) return;
        const int64_t had = 3 * H - V, room = x[0] / R, back = had > 0 ? (had < room ? had : room) * R : 0; int c = 0;
        for (int i = 0; i < m; i++) if (x[i] - back + size <= d->n) x[c++] = x[i] - back;
        if (c < 2) return;
        v->frames = c;
    }
    vf_lay(v, VK_444, R, W, H, bits);
    VF_SAY(" -> three planes, %d frames from %lld", v->frames, (long long)v->from[0]);
}

// Are these frames of one plane, or three planes for each? Then each is like the third one after it, and not like the next. By how often each value is there, since much may move
static int vf_threes(const VfData *d, VFound *v, int bits) {
    enum { MOST = 24, KINDS = 32 };
    const int m = v->frames < MOST ? v->frames : MOST, H = v->h.p[0].H, W = d->wide; float h[MOST][KINDS] = {{0}}, busy[3] = {0}; double one = 0, three = 0;
    if (m < 6) return 0;
    for (int i = 0; i < m; i++) {
        uint64_t at = 0; int b = 0; const int odd = W == 2 ? vf_parity(d, v->from[i], 4096) ^ (int)(v->from[i] & 1) : 0;
        for (int k = 0; k < 4096; k++) { at += 0x9E3779B97F4A7C15u; const int64_t p = v->from[i] + W + ((int64_t)((unsigned __int128)at * (uint64_t)(v->bytes - 3 * W) >> 64) & ~(int64_t)(W - 1)) + odd; const int x = W == 1 ? d->in[p] : (d->in[p] | d->in[p + 1] << 8) >> d->sh; h[i][(x < 255 ? x : 255) * KINDS / 256] += 1; b += vf_dif(d, p, p - W); }
        busy[i % 3] += (float)b;
    }
    for (int i = 0; i + 3 < m; i++) for (int k = 0; k < KINDS; k++) one += fabsf(h[i][k] - h[i + 1][k]), three += fabsf(h[i][k] - h[i + 3][k]);
    VF_SAY(" threes: %.0f from the next, %.0f from the third;", one / (m - 3), three / (m - 3));
    if (three * 2 > one || one < 400. * (m - 3)) return 0;
    // the first plane is the one after a gap, or the one with most detail
    int first = 0; int64_t gap[3] = {0}; for (int i = 0; i + 1 < m; i++) gap[(i + 1) % 3] += v->from[i + 1] - v->from[i] - v->bytes;
    if (gap[0] + gap[1] + gap[2]) { for (int k = 1; k < 3; k++) if (gap[k] > gap[first]) first = k; if (gap[(first + 1) % 3] + gap[(first + 2) % 3]) return 0; }
    else for (int k = 1; k < 3; k++) if (busy[k] > 1.5f * busy[first]) first = k;
    int c = 0; for (int i = first; i + 2 < v->frames; i += 3) if (v->from[i + 2] - v->from[i] == 2 * v->bytes) v->from[c++] = v->from[i];
    v->frames = c;
    vf_lay(v, VK_444, d->R, W, H, bits);
    return 1;
}
// Or are these samples of 3 or 4 kinds in turn? Then a neighbor of the same kind foretells them far better, and with another number of kinds it doesn't. Or, where the colors hardly differ, each
// third or fourth step from sample to sample is from one pixel to the next, and larger than the others
static void vf_in_turn(const VfData *d, VFound *v, int bits) {
    enum { SEEN = 256, PART = 96 };
    const int H = v->h.p[0].H, m = v->frames, R = d->R, W = d->wide, wide = R / W / 12 - PART / 12 - 1; float c[VR_KINDS] = {0}, last[2], step[2][4] = {{0}}, r[2] = {1, 1}; uint64_t at = 0; int is = VR_THREE;
    for (int k = 0; k < SEEN; k++) {
        at += 0x9E3779B97F4A7C15u;
        const int64_t t = (int64_t)((at >> 40) * (uint64_t)m >> 24), y = 1 + (int64_t)((at * 0x5851F42D4C957F2Du >> 32) * (uint64_t)(H - 1) >> 32), p = v->from[t] + y * R;
        vf_row(d, p, (uint32_t)(at >> 20), 1, last, c);
        if (wide > 0 && p + R <= d->n) for (int i = 0, x = 12 * (1 + (int)((at >> 24 & 0xFFFF) * (uint64_t)wide >> 16)); i < PART; i++) { const int64_t q = p + (x + i) * W; const float e = (float)vf_cost(vf_dif(d, q, q - W)); step[0][i % 3] += e; step[1][i & 3] += e; }
    }
    for (int o = VR_FOUR; o <= VR_EVEN; o++) if (c[o] < c[is]) is = o;
    for (int o = 0; o < 2; o++) { float least = step[o][0], most = least; for (int i = 1; i < 3 + o; i++) { if (step[o][i] < least) least = step[o][i]; if (step[o][i] > most) most = step[o][i]; } r[o] = (most + 999) / (least + 999); }
    VF_SAY(" in turn: %.1f, or 3: %.1f, 4: %.1f, 2: %.1f %.1f, steps %.2f %.2f;", c[VR_PLANE] / SEEN, c[VR_THREE] / SEEN, c[VR_FOUR] / SEEN, c[VR_ODD] / SEEN, c[VR_EVEN] / SEEN, r[0], r[1]);
    int kind = c[is] > 0.8f * c[VR_PLANE] || 1.2f * c[is] > c[is == VR_THREE ? VR_FOUR : VR_THREE] ? VK_GRAY : is == VR_THREE ? VK_BGR : is == VR_FOUR ? VK_BGRA : is == VR_ODD ? VK_UYVY : VK_YUYV;
    if (kind == VK_GRAY) for (int o = 0; o < 2; o++) if (r[o] > 1.35f && r[!o] < 1.15f) kind = o ? VK_BGRA : VK_BGR;
    if (kind != VK_GRAY) vf_lay(v, kind, R, W, H, bits);
}
// Colors in turn have to begin with the same one in all frames. If one was taken for a sample off, how often each value is there tells it
static void vf_agree(const VfData *d, VFound *v) {
    enum { VALUES = 32, ROWS = 16 };
    const int W = d->wide, o = v->dx / W, m = v->frames, R = d->R, H = v->h.p[0].H; int many[4] = {0}, z = 0, moved = 0;
    if (o < 3 || o > 4 || m < 2 || H < 2 * ROWS) return;
    double (*const all)[VALUES] = got(calloc(4, sizeof *all)); float (*const h)[VALUES] = got(calloc(4, sizeof *h)); uint8_t *const off = got(calloc((size_t)m, 1));
    for (int i = 0; i < m; i++) {
        memset(h, 0, 4 * sizeof *h);
        for (int j = 0; j < ROWS; j++) { const uint8_t *const p = d->in + v->from[i] + (int64_t)(H / ROWS / 2 + j * (int64_t)H / ROWS) * R; for (int c = 0, x = 0; x + W <= R; x += W, c = c + 1 == o ? 0 : c + 1) { const int u = W == 1 ? p[x] : (p[x] | p[x + 1] << 8) >> d->sh; h[c][(u < 255 ? u : 255) * VALUES / 256] += 1; } }
        double e[4] = {0}; int s = 0;
        for (int t = 0; t < o && i; t++) for (int c = 0; c < o; c++) for (int k = 0; k < VALUES; k++) e[t] += fabs(h[(c + t) % o][k] - all[c][k] / i);
        for (int t = 1; t < o; t++) if (e[t] < e[s]) s = t;
        if (e[s] > 0.6 * e[0]) s = 0;
        many[off[i] = (uint8_t)s]++;
        for (int c = 0; c < o; c++) for (int k = 0; k < VALUES; k++) all[c][k] += h[(c + s) % o][k];
    }
    for (int t = 1; t < o; t++) if (many[t] > many[z]) z = t;
    for (int i = 0; i < m; i++) {
        const int s = (off[i] - z + o) % o, by = s * 2 > o ? s - o : s; const int64_t x = v->from[i] + by * W;
        if (by && x >= (i ? v->from[i - 1] + v->bytes : 0) && x + v->bytes <= (i + 1 < m ? v->from[i + 1] : d->n)) v->from[i] = x, moved++;
    }
    if (moved) VF_SAY("\n     %d of %d frames began with another color", moved, m);
    free(all); free(h); free(off);
}
// Four samples in turn: four planes, or two colors and two of the first plane, and which come first? Those two are about as far from each other in any place, and nearer than two colors are.
// What nearly never changes in one of the four is how much one sees through a picture, and in two of them the colors of one without any
static int vf_four(const VfData *d, const int64_t *from, int m, int H) {
    const int R = d->R, W = d->wide; int64_t near_[4] = {0}, far_[4] = {0}, most = 0; int quiet = 0, which = 0; double r[2]; int like[2];
    for (int i = 0; i < m; i += m / 8 + 1) for (int j = H / 16; j < H; j += H / 8 + 1) for (int x = 4; x < R / W - 4; x++) { const int64_t p = from[i] + (int64_t)j * R + (int64_t)x * W; near_[x & 3] += vf_dif(d, p, p - 2 * W); far_[x & 3] += vf_dif(d, p, p - 4 * W); }
    for (int c = 0; c < 4; c++) if (far_[c] > most) most = far_[c];
    for (int c = 0; c < 4; c++) if (far_[c] * 64 < most) quiet++, which |= 1 << c;
    VF_SAY(" near %lld %lld %lld %lld far %lld %lld %lld %lld", (long long)near_[0], (long long)near_[1], (long long)near_[2], (long long)near_[3], (long long)far_[0], (long long)far_[1], (long long)far_[2], (long long)far_[3]);
    if (quiet) return which == 5 ? VK_UYVY : which == 10 ? VK_YUYV : VK_BGRA;
    #define VF_BOTH(a, b) ((a) * 5 <= (b) * 12 + 999 && (b) * 5 <= (a) * 12 + 999)
    for (int c = 0; c < 2; c++) r[c] = (double)(near_[c] + near_[c + 2] + 1) / (double)(far_[c] + far_[c + 2] + 1), like[c] = r[c] < 2.5 && VF_BOTH(near_[c], near_[c + 2]) && VF_BOTH(far_[c], far_[c + 2]);
    #undef VF_BOTH
    return like[1] && (!like[0] || r[0] > 1.3 * r[1]) ? VK_UYVY : like[0] && (!like[1] || r[1] > 1.3 * r[0]) ? VK_YUYV : VK_BGRA;
}
// How many rows frames have, if something of varying length lies between them: as far as one is like the next, and that is like the one before it
static int vf_kind(const VFound *v) {
    const int W = v->q.wide;
    return v->q.whole == VF_ALONE ? (v->dx == W ? VK_GRAY : v->dx == 3 * W ? VK_BGR : v->h.planes == 4 ? VK_BGRA : v->kind[0] == 'u' ? VK_UYVY : VK_YUYV) : v->q.whole == VF_THREE ? VK_444 : v->q.whole == VF_PAIRS ? v->q.tall ? VK_NV16 : VK_NV12 : v->q.tall ? VK_422 : VK_420;
}
static void vf_tall(const VfData *d, VFound *v, int bits) {
    enum { PAIRS = 12 };
    const int R = d->R, W = d->wide, m = v->frames, H = v->h.p[0].H; const int64_t S = v->bytes, each = vf_half_size(v->q, H + 8) - vf_half_size(v->q, H), reach = 8 * (int64_t)R; int many[33] = {0}, all = 0;
    if (H < 40) return;
    for (int k = 0; k < PAIRS && k < m - 1; k++) {
        const int i = m - 1 <= PAIRS ? k : (int)((int64_t)k * (m - 2) / (PAIRS - 1)); const int64_t x = v->from[i], y = v->from[i + 1]; VfSpots s; float had, usual;
        vf_spots(d, x + S / 8, S * 3 / 4, &s);
        const int64_t D = vf_link(d, &s, x + S / 8, y - x - 2 * R, 4 * (int64_t)R + 1, &had, &usual, NULL);
        if (D < S - reach || usual < 32 || had > 0.6f * usual) continue;
        // how much what lies D on costs, in the frame; it ends where the sum over what is less than some times that is greatest
        int64_t in_ = 0; int c = 0; uint64_t at = 0; for (int j = 0; j < 4096; j++) { at += 0x9E3779B97F4A7C15u; const int64_t p = x + S / 16 + ((int64_t)((unsigned __int128)at * (uint64_t)(S * 7 / 8) >> 64) & ~(int64_t)(W - 1)); in_ += vf_cost(vf_dif(d, p, p + D)); c++; }
        const int64_t t = 2 * in_ / c + 48; int64_t sum = 0, top = -1, end = 0, begin = 0;
        for (int64_t p = x + S - reach; p < y + reach && p + D + W <= d->n; p += W) { sum += t - vf_cost(vf_dif(d, p, p + D)); if (sum > top) top = sum, end = p + W; }
        if (top < 0) continue;
        sum = 0; top = -1; for (int64_t p = y + reach - W; p > x + S - reach && p - D >= 0; p -= W) { sum += t - vf_cost(vf_dif(d, p, p - D)); if (sum > top) top = sum, begin = p; }
        if (top < 0) continue;
        const double tall = H + (double)(D - (begin - end) - S) * 8 / (double)each; const int h = (int)lrint(tall);
        VF_SAY(" (%.2f rows)", tall);
        if (h >= H - 16 && h <= H + 16 && fabs(tall - h) < 0.4) many[h - H + 16]++;
        all++;
    }
    int is = 16; for (int h = 0; h < 33; h++) if (many[h] > many[is]) is = h;
    if (is == 16 || many[is] * 2 < all || many[is] < 2) return;
    // do the edges say so too?
    enum { FEW = 12 };
    const int new_ = H + is - 16, some = m < FEW ? m : FEW; int64_t a[FEW], b[FEW]; int link;
    for (int i = 0; i < some; i++) a[i] = b[i] = v->from[i];
    while (b[some - 1] + vf_half_size(v->q, new_) > d->n) b[some - 1] -= R;
    const double had = vf_settle(d, v->q, H, a, some, VF_REACH, &link), has = vf_settle(d, v->q, new_, b, some, VF_REACH, &link);
    VF_SAY("\n   %d rows instead of %d? fits %.0f, and %.0f before", new_, H, has, had);
    if (has < 1.05 * had) return;
    vf_lay(v, vf_kind(v), R, W, new_, bits);
    while (v->frames && v->from[v->frames - 1] + v->bytes > d->n) v->from[v->frames - 1] -= R;       // (settled later)
}

typedef struct { int kind, R, from, P, sound, after; double cost; } VfGuess;
// How much this layout leaves between two frames, if they are so far apart
static int64_t vf_leaves(const VfGuess *g, int wide, int64_t apart) { const VfHalf q = vf_shape(g->kind, g->R, wide); int H = g->P; while (H > 16 && vf_half_size(q, H) > apart) H--; return apart - vf_half_size(q, H); }
// v: what the first look found, or no frames, and then usual: how far apart those are
typedef struct { int row[VF_LONG], n; float had[VF_LONG]; } VfRows;
// Is there a mark between all frames? Bytes that never change, and aren't just more of a black row
static int vf_marked(const VfData *d, const VFound *v) {
    enum { SAME = 12 };
    const int64_t gap = v->from[1] - v->from[0] - v->bytes; const uint8_t *const p = d->in + v->from[0] + v->bytes; const int by = SAME * d->wide; if (gap < 4 || gap > VF_GAP) return 0;
    for (int i = 1; i + 1 < v->frames; i++) if (v->from[i + 1] - v->from[i] - v->bytes != gap || memcmp(p, d->in + v->from[i] + v->bytes, (size_t)gap)) return 0;
    return v->from[1] + by <= d->n && memcmp(p, p + by, (size_t)gap) != 0;
}
static int vf_second_at(VfData d, const int64_t *some, const VfRows *all, const int *lag, int lags, int bits, const VfApart apart, int64_t usual, VFound *v) {
    const int wide = d.wide, even = apart.even; const int64_t D = apart.D, least = apart.least, n = d.n, reach = 4 * (int64_t)lag[0] < 65536 ? 4 * (int64_t)lag[0] : 65536; const uint8_t *const in = d.in;
    // the length of a row: where what is above is alike. If frames are always as far apart, a mark at most is left between them
    int row[VF_LONG], rows = all->n; float had[VF_LONG]; memcpy(row, all->row, sizeof row); memcpy(had, all->had, sizeof had);
    #define VF_ROW(r_) do { const int try_ = (r_); int k_ = 0; while (k_ < rows && row[k_] != try_) k_++; if (k_ == rows && rows < VF_LONG && try_ >= 64 * wide && try_ <= VF_FAR && try_ % wide == 0) row[rows] = try_, had[rows++] = vf_above(&d, try_, some); } while (0)
    if (even) for (int i = 0; i < lags; i++) for (int r = lag[i] - lag[i] / 40; r <= lag[i] + lag[i] / 40; r++) if (r > 0 && least % r <= VF_GAP) VF_ROW(r);
    int whole = !even; for (int i = 0; i < rows; i++) whole |= least % row[i] <= VF_GAP;
    if (!whole) for (int gap = 0; gap <= 8; gap += gap ? 2 : 6) for (int r = 64 * wide; r <= VF_FAR; r += wide) if ((least - gap) % r == 0) VF_ROW(r);      // most of a page is blank, and says nothing of how long rows are
    #undef VF_ROW
    for (int i = 1; i < rows; i++) for (int j = i; j && had[j] < had[j - 1]; j--) { const float a = had[j]; had[j] = had[j - 1]; had[j - 1] = a; const int b = row[j]; row[j] = row[j - 1]; row[j - 1] = b; }
    if (!rows) return 0;
    VF_SAY("\n   rows:"); for (int i = 0; i < rows; i++) VF_SAY(" %d:%.0f", row[i], had[i]);
    float fits = 0; if (even) for (int i = 0; i < rows && !fits; i++) if (least % row[i] <= VF_GAP && had[i] < 1.25f * had[0] + 8) fits = had[i];        // the best of those
    const float most = 1.25f * had[0] + 8;               // (had[0] may be another one's as soon as one is kept)
    int k = 0; for (int i = 0; i < rows; i++) if (had[i] < most && (!fits || least % row[i] <= VF_GAP || had[i] < 0.9f * fits)) row[k] = row[i], had[k++] = had[i];
    rows = k < 4 ? k : 4;
    VF_SAY("; %lld apart, rows of", (long long)least); for (int i = 0; i < rows; i++) VF_SAY(" %d (%.0f)", row[i], had[i]);
    // where each frame begins, if the first does so at 0
    int64_t *const at = got(malloc((size_t)(n / (least / 2 + 1) + 3) * sizeof *at)); int m = 1; at[0] = 0;       // each step is longer than half of `least`
    for (; at[m - 1] + D + least / 2 < n; m++) {
        at[m] = at[m - 1] + D;
        if (even) continue;
        VfSpots s; float is, often; const int64_t part = least < n - at[m] - reach - VF_SPOT - 8 ? least : n - at[m] - reach - VF_SPOT - 8;
        vf_spots(&d, at[m - 1], part, &s);
        const int64_t y = vf_link(&d, &s, at[m - 1], D - reach, 2 * reach + 1, &is, &often, NULL);
        if (y > least / 2 && 2 * is < often) at[m] = at[m - 1] + y;
    }
    // how the samples of a frame are laid out: what costs least
    VfGuess guess[4 * (VK_KINDS + 1)]; int guesses = 0;
    for (int i = 0; i < rows; i++) {
        d.R = row[i]; const int P = (int)(least / d.R); if (P < 40) continue;
        float (*const c)[VR_KINDS] = got(calloc((size_t)P * 2 + 1, sizeof *c)), *const same = got(calloc((size_t)P + 1, sizeof *same)); const int frames = m - 1 < 6 ? m - 1 : 6; double part[VR_KINDS] = {0}, sum[VK_KINDS + 1]; int from[VK_KINDS + 1] = {0}, exact = P < 256; uint32_t luck = 1;
        again:
        for (int f = 0; f < frames; f++) {
            float last[2] = {0};
            const int g = m - 1 <= 6 ? f : (int)((int64_t)f * (m - 2) / (frames - 1)); const int64_t x = at[g] + (wide == 2 ? vf_parity(&d, at[g], 4096) ^ (int)(at[g] & 1) : 0), to = at[g + 1] - at[g];
            for (int j = 0; j < P; j++) { const int64_t p = x + (int64_t)j * d.R; luck = luck * 1664525 + 1013904223; vf_row(&d, p, luck, exact || !(j & (P < 1024 ? 3 : 15)), last, c[j]); for (int q = 0; q < 4; q++) { const int64_t o = p + (int64_t)q * (d.R / 4 & ~1); if (o + to + 64 * wide + 2 <= n) same[j] += (float)vf_piece(&d, in + o, in + o + to, 32) / 128; } }
        }
        for (int j = 0; j < P; j++) for (int o = 0; o < VR_KINDS; o++) part[o] += c[j][o], c[j + P][o] = c[j][o];
        if (!exact) {                                        // may 3 or 4 colors in turn be the best? Then every row is asked for them
            double least = part[VR_PLANE]; for (int o = VR_HALF; o < VR_KINDS; o++) if (o != VR_THREE && o != VR_FOUR && part[o] < least) least = part[o];
            if (part[VR_THREE] < 1.1 * least || part[VR_FOUR] < 1.1 * least) { exact = 1; luck = 1; memset(c, 0, (size_t)P * 2 * sizeof *c); memset(same, 0, (size_t)P * sizeof *same); memset(part, 0, sizeof part); goto again; }
        }
        sum[VK_444] = sum[VK_GRAY] = part[VR_PLANE]; sum[VK_BGR] = part[VR_THREE]; sum[VK_BGRA] = part[VR_FOUR]; sum[VK_UYVY] = part[VR_ODD]; sum[VK_YUYV] = part[VR_EVEN];
        for (int o = 0; o < 4; o++) {                        // two sorts of rows: where does the second begin?
            const int kind = o < 2 ? o : o == 2 ? VK_NV12 : VK_NV16, other = o < 2 ? VR_HALF : VR_TWO, H = o & 1 ? P / 2 : 2 * P / 3; double s = 0, is;
            for (int j = 0; j < P; j++) s += c[j][j < H ? VR_PLANE : other];
            is = s; for (int j = 1; j < P; j++) { s += c[j + H - 1][VR_PLANE] - c[j + H - 1][other] + c[j - 1][other] - c[j - 1][VR_PLANE]; if (s < is - 1e-3) is = s, from[kind] = j; }
            sum[kind] = is;
        }
        // rows that are neither like those above nor like those of the frame before are sound
        double t = 0, run = 0, most = 0; int long_ = 0, sound = 0, after = 0; for (int j = 0; j < P; j++) t += c[j][VR_PLANE] < c[j][VR_TWO] ? c[j][VR_PLANE] : c[j][VR_TWO]; t = 3 * t / P > 64 * frames ? 3 * t / P : 64 * frames;
        for (int j = 0; j < 2 * P; j++) { float w = same[j % P]; for (int o = 0; o < VR_KINDS; o++) if (c[j][o] < w) w = c[j][o]; run += w - t; long_++; if (run < 0) run = 0, long_ = 0; if (run > most && long_ < P / 4) most = run, sound = long_, after = (j + 1) % P; }
        VF_SAY("\n     rows of %d:", d.R); for (int o = 0; o <= VK_KINDS; o++) VF_SAY(" %.1f", sum[o] / P / frames); VF_SAY(", %d of sound before %d", sound, after);
        for (int o = 0; o <= VK_KINDS; o++) if (P <= 4 * (d.R / wide / vf_step(o)) * (o == VK_444 || o == VK_GRAY ? 3 : 2)) guess[guesses++] = (VfGuess){o, d.R, from[o], P, sound, after, sum[o] / P / frames};
        free(c); free(same);
    }
    if (!guesses) { free(at); return 0; }
    // rows of planes with half the length are as good as two of one plane to a row, so those have to be better than that
    for (int i = 0; i < guesses; i++) if (guess[i].kind <= VK_422) for (int j = 0; j < guesses; j++) if (guess[j].kind == VK_GRAY && 2 * guess[j].R == guess[i].R && guess[i].cost > 0.95 * guess[j].cost) guess[i].cost = guess[j].cost + 1;
    // and colors may be anywhere in a picture with much of one value, which says that there are any only if they do better
    for (int i = 0; i < guesses; i++) if (guess[i].kind <= VK_422 || guess[i].kind == VK_NV12 || guess[i].kind == VK_NV16) for (int j = 0; j < guesses; j++) if (guess[j].kind == VK_GRAY && guess[j].R == guess[i].R && guess[i].cost > 0.997 * guess[j].cost) guess[i].cost = guess[j].cost + 1;
    // Frames that are always as far apart have a mark between them, or sound. The more bytes a layout leaves that are neither, the easier it is to find one that does so by chance
    if (even) {
        int64_t left[4 * (VK_KINDS + 1)]; int any = 0;
        for (int i = 0; i < guesses; i++) left[i] = vf_leaves(&guess[i], wide, least), any |= left[i] <= VF_GAP;
        for (int i = 0; i < guesses; i++) if (any && guess[i].sound < 3) guess[i].cost *= left[i] <= VF_GAP ? 1 + 0.0015 * (double)left[i] : 1.15;
    }
    VfGuess g = guess[0]; for (int i = 1; i < guesses; i++) if (guess[i].cost < g.cost) g = guess[i];
    if (g.kind == VK_444) g.kind = VK_GRAY;                  // what tells them apart is seen when the start is known
    d.R = g.R; d.dx = vf_step(g.kind) * wide; const VfHalf q = vf_shape(g.kind, g.R, wide);
    int high = g.P; while (high > 16 && vf_half_size(q, high) > least) high--;
    const int bare = even && least - vf_half_size(q, high) <= VF_GAP; int low = high;
    if (!bare) { while (high > 16 && vf_half_size(q, high) > least - (int64_t)(g.sound - 2) * g.R) high--; low = high - 4 > 16 ? high - 4 : 16; }
    // the first frame: if they fill the data but for a little, somewhere in that; or else where the second sort of rows says so, or where the sound ends
    VFound w = {0}; double fit = -1e30; int H = 0;
    for (int h = high; h >= low; h--) {
        const int64_t S = vf_half_size(q, h); int N = m;
        while (N > 1 && at[N - 1] + S > n) { if (!even && at[N - 1] + S - n < reach) at[N - 1] = n - S; else N--; }      // (what scrolls may have shifted them. They are settled later)
        const int64_t left = n - at[N - 1] - S; int64_t lo = 0, hi = left;
        if (left > 65536 && left > D / 32) {
            const int from = g.kind <= VK_422 || g.kind == VK_NV12 || g.kind == VK_NV16 ? g.from : g.sound ? g.after : -1;
            if (from < 0) { VF_SAY(" (%lld left)", (long long)left); break; }
            lo = (int64_t)(from - 4) * g.R; hi = (int64_t)(from + 4) * g.R; if (lo < 0) lo = 0;
            while (N > 2 && at[N - 1] + hi + S > n) N--;
            if (at[N - 1] + hi + S > n) hi = n - S - at[N - 1];
        }
        if (N < 2 || hi < lo) continue;
        // all together
        const int64_t w_ = hi - lo + 1; float *const u = got(malloc((size_t)w_ * sizeof *u)), *const all = got(calloc((size_t)w_, sizeof *all)); const int some = N < 8 ? N : 8;
        for (int f = 0; f < some; f++) {
            const int64_t x = at[N <= 8 ? f : (int)((int64_t)f * (N - 1) / 7)] + lo; const float each = 1 / (float)some;
            vf_change(&d, x + d.R, w_, u); for (int64_t j = 0; j < w_; j++) all[j] -= each * u[j];
            vf_change(&d, x + (int64_t)h * d.R, w_, u); for (int64_t j = 0; j < w_; j++) all[j] += each * u[j];
        }
        const int odd = wide == 2 ? vf_parity(&d, at[0] + lo, 4096) : 0; int64_t is = -1;
        for (int64_t j = w_ - 1; j >= 0; j--) if ((wide == 1 || ((at[0] + lo + j) & 1) == odd) && (is < 0 || all[j] > all[is])) is = j;
        const double f_ = is < 0 ? -1e30 : all[is]; free(u); free(all);
        VF_SAY("\n       kind %d, %d rows of %d (%.1f): %d frames from %lld of %lld to %lld, fits %.0f", g.kind, h, g.R, g.cost, N, (long long)(lo + is), (long long)lo, (long long)hi, f_);
        if (f_ <= fit) continue;
        fit = f_; H = h; free(w.from); w.from = got(malloc((size_t)(N + 1) * sizeof *w.from)); w.frames = N;
        for (int f = 0; f < N; f++) w.from[f] = at[f] + lo + is;
    }
    free(at);
    if (!w.from) return 0;
    if (g.kind >= VK_BGRA && g.kind < VK_KINDS) g.kind = vf_four(&d, w.from, w.frames, H);
    vf_lay(&w, g.kind, g.R, wide, H, bits);
    const double cost = vf_worth(&d, &w, v), before = v->frames ? vf_worth(&(VfData){in, n, v->q.R, wide, v->dx, d.sh}, v, &w) : 384; VF_SAY(" -> %.2f instead of %.2f", cost, before);
    int steady = v->frames > 2; for (int i = 0; i + 1 < v->frames; i++) steady &= v->from[i + 1] - v->from[i] == D;
    const int same = v->frames > 2 && llabs(usual - D) < reach / 2;
    const int64_t times = usual > 0 && D > usual ? (D + usual / 2) / usual : 1;
    if (v->frames > 2 && w.frames > 2 && (D == usual ? !vf_even(v) && !vf_marked(&d, &w) : times < 9 && llabs(times * usual - D) < v->bytes / 8)) {        // nearly as far apart, or some frames at a time: if all moves alike, frames seem to come again a bit earlier or later. But their edges are where they are
        const VfData e = {in, n, v->q.R, wide, v->dx, d.sh}; double a = 0, b = 0; const int some = 12;
        for (int k = 0; k < some; k++) a += vf_check(&e, v->q, v->from[(int64_t)k * (v->frames - 1) / (some - 1)], v->h.p[0].H), b += vf_check(&d, w.q, w.from[(int64_t)k * (w.frames - 1) / (some - 1)], H);
        VF_SAY(" (edges %.0f instead of %.0f)", b / some, a / some);
        const int whole = vf_even(v) && n % usual < usual / 64 && n % D >= D / 64;       // does the data consist of frames that far apart, but for a header?
        if (b < 0.3 * a || (b < 0.5 * a && (cost > 0.9 * before || whole))) { free(w.from); return 0; }
    }
    // rows that are left over are rare if there are only frames, and a wrong number of rows leaves some
    const int64_t left = n - w.bytes * w.frames, left_ = n - v->bytes * v->frames; double much = left < g.R && left_ >= g.R ? 1.05 : left_ < g.R && left >= g.R ? 0.9 : 0.98;
    if (v->frames > 2) { const int64_t k = (w.bytes + v->bytes / 2) / v->bytes; if (k > 1 && k < 9 && llabs(w.bytes - k * v->bytes) < v->bytes / 32) much = 0.7; }       // not some frames at a time: that costs less only because a page moves on, line by line
    if (v->frames && cost > (v->sure ? (much < 0.9 ? much : 0.9) * before : bare && same && !vf_even(v) ? (steady ? 1 : 1.15) * before : w.bytes == v->bytes ? 0.999 * before : much * before - (much < 1 ? 0.1 : 0))) { free(w.from); return 0; }      // (frames as far apart that leave nothing are rarely wrong)
    if (v->from) free(v->from);
    *v = w;
    return 1;
}
static int vf_second(const uint8_t *in, int64_t n, const int *lag, int lags, int bits, int64_t again, VFound *v) {
    const int wide = bits ? 2 : 1; VfData d = {in, n, lag[0], wide, wide, bits ? bits - 8 : 0};
    // how far apart
    int64_t hint[VF_HINTS + 2], usual = 0; int hints = 0, ways = 0, lag_[12]; float had_[4]; VfApart way[VF_WAYS];
    hints = vf_repeats(in, n, 40 * (int64_t)lag[0] > 65536 ? 40 * (int64_t)lag[0] : 65536, hint, 4);
    if (v->frames > 2) { int64_t *const g = got(malloc((size_t)v->frames * sizeof *g)); for (int i = 0; i + 1 < v->frames; i++) g[i] = v->from[i + 1] - v->from[i]; qsort(g, (size_t)v->frames - 1, sizeof *g, vf_by); hint[hints++] = usual = g[(v->frames - 1) / 2]; free(g); }
    const int64_t reach = 4 * (int64_t)lag[0] < 65536 ? 4 * (int64_t)lag[0] : 65536; const int about = again ? hints : -1;       // that one is in whole rows, and may be some off
    if (again) hint[hints++] = again;
    for (int i = 0; i < hints; i++) {
        VfApart w = {hint[i], 0, 0, 0}, o = {0, 0, 0, 1}; int seen = 0; for (int j = 0; j < i; j++) seen |= llabs(hint[j] - w.D) < (i == about ? 1 : reach / 2);
        if (seen) continue;
        w.sure = vf_comes(&d, &w.D, reach, &w.least, &w.even, &o);
        VF_SAY("\n   again after %lld? %.2f: %lld%s", (long long)hint[i], w.sure, (long long)w.D, w.even ? ", always the same" : "");
        for (int k = 0; k < 2; k++, w = o) { for (int j = 0; j < ways; j++) if (way[j].D == w.D) w.sure = 0; if (w.sure > 0.1f && ways < VF_WAYS) way[ways++] = w; }      // what moves has to be found by its edges
    }
    if (!ways) return 0;
    int64_t some[VF_SOME]; vf_somewhere(&d, some);
    // rows are easier to see where there is much detail
    memcpy(lag_, lag, (size_t)lags * sizeof *lag);
    { const int root = (int)(2.2 * sqrt((double)n)) + 64; lags += vf_rows(in, n, root < VF_FAR ? root : VF_FAR, 128, 16, lag_ + lags, had_, 4); lag = lag_; }
    VfRows all; all.n = 0;
    #define VF_ROW(r_) do { const int try_ = (r_); int k_ = 0; while (k_ < all.n && all.row[k_] != try_) k_++; if (k_ == all.n && try_ >= 64 * wide && try_ <= VF_FAR && try_ % wide == 0) all.row[all.n] = try_, all.had[all.n++] = vf_above(&d, try_, some); } while (0)
    if (v->frames) VF_ROW(v->q.R);
    for (int i = 0; i < lags; i++) {
        VF_ROW(lag[i]); VF_ROW(lag[i] - wide); VF_ROW(lag[i] + wide);
        for (int by = 2; by < 6; by++) if (lag[i] % by == 0) VF_ROW(lag[i] / by);
    }
    #undef VF_ROW
    if (!all.n) return 0;
    {   // fewer rows than that are no picture, but lines of a text
        int best = 0; for (int i = 1; i < all.n; i++) if (all.had[i] < all.had[best]) best = i;
        const float most = 1.1f * all.had[best] + 8; int R = all.row[best], k = 0; for (int i = 0; i < all.n; i++) if (all.had[i] < most && all.row[i] < R) R = all.row[i];
        const int H = R / wide / 64 > 40 ? R / wide / 64 : 40; for (int i = 0; i < ways; i++) if (way[i].least >= (int64_t)H * R) way[k++] = way[i];
        ways = k;
    }
    // where a page is scrolled, what moves with it comes again after other distances than what stays. So if one leads to nothing, there is another
    float first = 0; int better = 0;
    for (int tries = 0; tries < 5 && ways; tries++) {
        int is = 0; float sure = way[0].sure; for (int i = 1; i < ways; i++) if (way[i].sure > sure) sure = way[i].sure;
        while (way[is].sure < sure - 0.1f) is++;
        if (tries && sure < 0.5f * first) break;
        for (int i = 0; i < ways; i++) { const int64_t k = (way[is].D + way[i].D / 2) / way[i].D; if (way[i].sure >= sure - 0.1f && k > 1 && llabs(way[is].D - k * way[i].D) < reach) is = i, i = -1, sure = way[is].sure > sure ? way[is].sure : sure; }      // not some frames at a time
        if (!tries) first = sure;
        better |= vf_second_at(d, some, &all, lag, lags, bits, way[is], usual, v);
        memmove(way + is, way + is + 1, (size_t)(--ways - is) * sizeof *way);
    }
    return better;
}
