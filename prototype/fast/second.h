// A second opinion on where frames are, for pictures that hardly change: screens, slides, drawings.
//
// frames.h asks what is like its neighbors, and most of a screen is like all of them: any length of rows will do. But there a frame is like the one before it, byte for byte, which tells the
// distance between them exactly. What is left of that distance behind the last row then tells the length of the rows, and what each layout would cost tells the rest.
#pragma once
// (included by frames.h)

enum { VF_ASKED = 9, VF_HINTS = 8 };
static int vf_by(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }

// Distances of `least` bytes or more after which the same eight bytes come again, those with most votes first. Some places are picked by their own bytes, so that the same ones are picked again
static int vf_repeats(const uint8_t *in, int64_t n, int64_t least, int64_t *D, int most) {
    enum { SEEN = 1 << 14, VOTES = 1 << 12, STEP = 256 };
    typedef uint32_t Words __attribute__((vector_size(64)));
    const int64_t end = n < (int64_t)96 << 20 ? n : (int64_t)96 << 20; int found = 0; int many[VF_HINTS];
    int64_t *const last = got(malloc(SEEN * sizeof *last)), *const away = got(calloc(VOTES, sizeof *away)); uint32_t *const votes = got(calloc(VOTES, sizeof *votes)), *const what = got(calloc(SEEN, sizeof *what));
    for (int i = 0; i < SEEN; i++) last[i] = -1;
    for (int64_t x = 0; x + STEP + 72 <= end; x += STEP) {
        #define VF_PICKED(at) Words a, b; memcpy(&a, at, 64); memcpy(&b, at + 4, 64); const Words is = (Words)(a * 0x9E3779B1u + b * 0x85EBCA77u < 1u << 20) & (Words)(a != b)      // (flat areas say nothing)
        Words any = {0};
        for (int k = 0; k < STEP; k += 64) for (int o = 0; o < 4; o++) { VF_PICKED(in + x + k + o); any |= is; }
        uint32_t some = 0; for (int k = 0; k < 16; k++) some |= any[k];
        if (!some) continue;
        int64_t before = -9;
        for (int k = 0; k < STEP; k += 64) {
            uint64_t here = 0;                               // which of 64 places
            for (int o = 0; o < 4; o++) { VF_PICKED(in + x + k + o); for (int l = 0; l < 16; l++) here |= (uint64_t)(is[l] & 1) << (o + 4 * l); }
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
static float vf_comes(const VfData *d, int64_t *D, int64_t reach, int64_t *near_, int *even) {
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
    if (sum[reach] < 1.2f * sum[is] + 4 * (float)all) is = reach;       // the one that was asked for, if it does as well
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
static void vf_row(const VfData *d, int64_t p, uint32_t luck, float *to) {
    const int R = d->R, W = d->wide, half = (R / W + 1) / 2 * W, quarter = R / W / 4 & ~3, part = quarter < 48 ? quarter & ~1 : 48; const uint8_t *const in = d->in;
    if (p < R + 8 * W || p + R + 8 > d->n) return;
    for (int k = 0; k < 4; k++, luck = luck * 1103515245 + 12345) {
        const uint8_t *const a = in + p + (int64_t)(k * quarter + (int)((uint64_t)luck * (uint64_t)((quarter - part) / 4 + 1) >> 32) * 4) * W; int left[5], c[2][2] = {{0}};
        const int up = vf_piece(d, a, a - R, part), up2 = vf_piece(d, a, a - half, part);
        for (int o = 1; o < 5; o++) left[o] = vf_piece(d, a, a - o * W, part);
        for (int i = 0; i < part; i += 2) for (int odd = 0; odd < 2; odd++) { const int64_t q = (a - in) + (i + odd) * W; c[odd][0] += vf_cost(vf_dif(d, q, q - 2 * W)); c[odd][1] += vf_cost(vf_dif(d, q, q - 4 * W)); }
        #define VF_LESS(a, b) (float)((a) < (b) ? (a) : (b)) / (float)(4 * part)
        to[VR_PLANE] += VF_LESS(up, left[1]); to[VR_HALF] += VF_LESS(up2, left[1]); to[VR_TWO] += VF_LESS(up, left[2]); to[VR_THREE] += VF_LESS(up, left[3]); to[VR_FOUR] += VF_LESS(up, left[4]);
        to[VR_ODD] += VF_LESS(up, c[1][0] + c[0][1]); to[VR_EVEN] += VF_LESS(up, c[0][0] + c[1][1]);
        #undef VF_LESS
    }
}
static int vf_before(const VFound *v, int64_t x) { int lo = -1, hi = v->frames; while (hi - lo > 1) { const int m = (lo + hi) / 2; if (v->from[m] <= x) lo = m; else hi = m; } return lo; }      // the last frame that begins there or before
// What the data would cost with these frames, for each sample: what lies outside of them as noise, unless it is all one value, and in them what is foretold best by a neighbor or by the frame before. If all that is seen moves,
// then frames that are shifted by as much each time would seem to be better, so the distances of another way to lay them out count for this one, too
static double vf_worth(const VfData *d, const VFound *v, const VFound *other) {
    enum { SEEN = 2304 };
    const int W = d->wide, R = v->q.R, H = v->h.p[0].H, mixed = v->kind[0] == 'u' || v->kind[0] == 'y'; double all = 0; int m = 0, flat = 0; uint64_t at = 0;
    for (int k = 0; k < SEEN; k++) {                         // at the same places for both ways
        at += 0x9E3779B97F4A7C15u;
        const int64_t o = (int64_t)((unsigned __int128)at * (uint64_t)(d->n - 32 * W - 2) >> 64); int64_t moved = 0;
        const int i = vf_before(v, o); if (i < 0 || o - v->from[i] >= v->bytes) { flat += !vf_piece(d, d->in + o + W, d->in + o, 30); continue; }
        const int64_t x = v->from[i], D = i ? x - v->from[i - 1] : 0, p = (o - x) / W * W;
        if (i && other->frames > 1) { const int g = vf_before(other, o), j = g < 1 ? 1 : g; const int64_t E = other->from[j] - other->from[j - 1]; if (E != D && llabs(E - D) < v->bytes / 8) moved = E; }
        const int first = p < (int64_t)R * H, line = first || v->q.whole ? (v->q.whole == VF_PAIRS && !first ? vf_pairs(v->q) : R) : (R / W + 1) / 2 * W, by = v->q.whole == VF_PAIRS && !first ? 2 * W : v->q.whole == VF_ALONE ? v->dx : W;
        if (x + p < line + 8) continue;
        const uint8_t *const a = d->in + x + p; const int up = vf_piece(d, a, a - line, 32); int left = 0;
        if (!mixed) left = vf_piece(d, a, a - by, 32);
        else for (int j = 0; j < 32; j++) { const int64_t q = x + p + j * W; left += vf_cost(vf_dif(d, q, q - ((((p / W + j) & 1) == (v->kind[0] == 'u')) ? 2 : 4) * W)); }
        int c = up < left ? up : left;
        if (i) { const int b = vf_piece(d, a, a - D, 32); if (b < c) c = b; }
        if (moved && x + p >= moved) { const int b = vf_piece(d, a, a - moved, 32); if (b < c) c = b; }
        all += c; m++;
    }
    const double each = m ? all / m / 32 : 1e9, share = (double)v->bytes * v->frames / (double)d->n;
    return each * share + 384 * (1 - share) * (SEEN - m ? 1 - (double)flat / (SEEN - m) : 1);
}
// How much what is one row above costs, if a row has R bytes (VF_FAR at most, and there are more)
static float vf_above(const VfData *d, int R) {
    int64_t s = 0; uint64_t at = 0; int m = 0;
    for (int k = 0; k < 1024; k++) {
        int64_t p = 0; int busy = -1;
        for (int t = 0; t < 6; t++) {                        // where there is something to see
            at += 0x9E3779B97F4A7C15u;
            const int64_t o = VF_FAR + (int64_t)((unsigned __int128)at * (uint64_t)(d->n - VF_FAR - 80) >> 64); const int b = vf_busy(d->in + o, 32);
            if (b > busy) busy = b, p = o;
        }
        if (d->wide == 2) p += vf_parity(d, p, 64) ^ (int)(p & 1);
        s += vf_piece(d, d->in + p, d->in + p - R, 32); m += 32;
    }
    return (float)s / (float)m;
}

// Do frames of V rows at x[] have three planes, or one? Then rows change at a third and at two thirds of them, or do at one and the second and third plane, of a picture without colors, are alike
static int vf_three(const VfData *d, const int64_t *x, int m, int V) {
    enum { ROWS = 48 };
    const int R = d->R, H = V / 3; double e[2] = {0}, all = 0, ab = 0, bc = 0; int c = 0;
    if (V % 3 || H < 16) return 0;
    for (int f = 0; f < 8 && f < m; f++) {
        const int64_t a = x[m <= 8 ? f : (int)((int64_t)f * (m - 1) / 7)]; if (a + (int64_t)V * R + R > d->n) break;
        for (int k = 0; k < 2; k++) e[k] += vf_differs(d, a + (int64_t)(k + 1) * H * R, R) - 0.5 * (vf_differs(d, a + (int64_t)((k + 1) * H - 1) * R, R) + vf_differs(d, a + (int64_t)((k + 1) * H + 1) * R, R));
        for (int k = 0; k < ROWS; k++) {
            const int64_t p = a + (int64_t)(1 + (int64_t)k * (V - 2) / ROWS) * R, q = a + (int64_t)((int64_t)k * (H - 1) / ROWS) * R; const int step = d->wide * (R / d->wide / 128 | 1); int s = 0, u = 0, i = d->wide == 2 ? vf_parity(d, q, 64) ^ (int)(q & 1) : 0;
            all += vf_differs(d, p, R) / ROWS;
            for (int n_ = 0; n_ < 127 && i + d->wide <= R; i += step, n_++) s += vf_dif(d, q + i, q + i + (int64_t)H * R), u += vf_dif(d, q + i + (int64_t)H * R, q + i + 2 * (int64_t)H * R);
            ab += (double)s / ROWS / 127; bc += (double)u / ROWS / 127;
        }
        c++;
    }
    if (!c) return 0;
    VF_SAY(" thirds: edges %.1f %.1f of %.1f, unlike %.1f %.1f;", e[0] / c, e[1] / c, all / c, ab / c, bc / c);
    all = 2 * all + 2 * c;
    return e[0] > all && (e[1] > all || 3 * bc < ab);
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
// Which come first, the colors or the first plane? The two samples of that are nearer to each other
static int vf_turn(const VfData *d, const VFound *v) {
    const int R = d->R, W = d->wide, H = v->h.p[0].H, step = R / W / 256 | 1; int64_t near_[2] = {0}, far_[2] = {0};
    for (int f = 0; f < 8 && f < v->frames; f++) for (int j = 0; j < 32; j++) {
        const int64_t p = v->from[v->frames <= 8 ? f : (int)((int64_t)f * (v->frames - 1) / 7)] + (int64_t)j * (H - 1) / 31 * R;
        for (int i = 4; i < R / W; i += step) near_[i & 1] += vf_dif(d, p + i * W, p + (i - 2) * W), far_[i & 1] += vf_dif(d, p + i * W, p + (i - 4) * W);
    }
    VF_SAY(" near %lld %lld far %lld %lld", (long long)near_[0], (long long)near_[1], (long long)far_[0], (long long)far_[1]);
    return near_[1] + far_[0] < near_[0] + far_[1] ? VK_UYVY : VK_YUYV;
}
// How many rows frames have, if something of varying length lies between them: as far as one is like the next, and that is like the one before it
static int vf_kind(const VFound *v) {
    const int W = v->q.wide;
    return v->q.whole == VF_ALONE ? (v->dx == W ? VK_GRAY : v->dx == 3 * W ? VK_BGR : v->h.planes == 4 ? VK_BGRA : v->kind[0] == 'u' ? VK_UYVY : VK_YUYV) : v->q.whole == VF_THREE ? VK_444 : v->q.whole == VF_PAIRS ? VK_NV12 : v->q.tall ? VK_422 : VK_420;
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
// v: what the first look found, or no frames, and then usual: how far apart those are
typedef struct { int64_t D, least; float sure; int even; } VfApart;
static int vf_second_at(VfData d, const int *lag, int lags, int bits, const VfApart apart, int64_t usual, VFound *v) {
    const int wide = d.wide, even = apart.even; const int64_t D = apart.D, least = apart.least, n = d.n, reach = 4 * (int64_t)lag[0] < 65536 ? 4 * (int64_t)lag[0] : 65536; const uint8_t *const in = d.in;
    // the length of a row: where what is above is alike. If frames are always as far apart, a mark at most is left between them
    int row[64], rows = 0; float had[64];
    #define VF_ROW(r_) do { const int try_ = (r_); int k_ = 0; while (k_ < rows && row[k_] != try_) k_++; if (k_ == rows && rows < 64 && try_ >= 64 * wide && try_ <= VF_FAR && try_ % wide == 0) row[rows] = try_, had[rows++] = vf_above(&d, try_); } while (0)
    if (v->frames) VF_ROW(v->q.R);
    for (int i = 0; i < lags; i++) {
        VF_ROW(lag[i]); VF_ROW(lag[i] - wide); VF_ROW(lag[i] + wide);
        for (int by = 2; by < 6; by++) if (lag[i] % by == 0) VF_ROW(lag[i] / by);
        if (even) for (int r = lag[i] - lag[i] / 40; r <= lag[i] + lag[i] / 40; r++) if (r > 0 && least % r <= VF_GAP) VF_ROW(r);
    }
    #undef VF_ROW
    for (int i = 1; i < rows; i++) for (int j = i; j && had[j] < had[j - 1]; j--) { const float a = had[j]; had[j] = had[j - 1]; had[j - 1] = a; const int b = row[j]; row[j] = row[j - 1]; row[j - 1] = b; }
    if (!rows) return 0;
    VF_SAY("\n   rows:"); for (int i = 0; i < rows; i++) VF_SAY(" %d:%.0f", row[i], had[i]);
    int fits = 0; if (even) for (int i = 0; i < rows; i++) fits += least % row[i] <= VF_GAP && had[i] < 1.25f * had[0] + 8;
    int k = 0; for (int i = 0; i < rows; i++) if (had[i] < 1.25f * had[0] + 8 && (!fits || least % row[i] <= VF_GAP)) row[k] = row[i], had[k++] = had[i];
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
    VfGuess guess[4 * VK_KINDS]; int guesses = 0;
    for (int i = 0; i < rows; i++) {
        d.R = row[i]; const int P = (int)(least / d.R); if (P < 40) continue;
        float (*const c)[VR_KINDS] = got(calloc((size_t)P * 2 + 1, sizeof *c)), *const same = got(calloc((size_t)P + 1, sizeof *same)); const int frames = m - 1 < 6 ? m - 1 : 6; double part[VR_KINDS] = {0}, sum[VK_KINDS]; int from[VK_KINDS] = {0}; uint32_t luck = 1;
        for (int f = 0; f < frames; f++) {
            const int g = m - 1 <= 6 ? f : (int)((int64_t)f * (m - 2) / (frames - 1)); const int64_t x = at[g] + (wide == 2 ? vf_parity(&d, at[g], 4096) ^ (int)(at[g] & 1) : 0), to = at[g + 1] - at[g];
            for (int j = 0; j < P; j++) { const int64_t p = x + (int64_t)j * d.R; luck = luck * 1664525 + 1013904223; vf_row(&d, p, luck, c[j]); for (int q = 0; q < 4; q++) { const int64_t o = p + (int64_t)q * (d.R / 4 & ~1); if (o + to + 64 * wide + 2 <= n) same[j] += (float)vf_piece(&d, in + o, in + o + to, 32) / 128; } }
        }
        for (int j = 0; j < P; j++) for (int o = 0; o < VR_KINDS; o++) part[o] += c[j][o], c[j + P][o] = c[j][o];
        sum[VK_444] = sum[VK_GRAY] = part[VR_PLANE]; sum[VK_BGR] = part[VR_THREE]; sum[VK_BGRA] = part[VR_FOUR]; sum[VK_UYVY] = part[VR_ODD]; sum[VK_YUYV] = part[VR_EVEN];
        for (int o = 0; o < 3; o++) {                        // two sorts of rows: where does the second begin?
            const int kind = o < 2 ? o : VK_NV12, other = o < 2 ? VR_HALF : VR_TWO, H = kind == VK_422 ? P / 2 : 2 * P / 3; double s = 0, is;
            for (int j = 0; j < P; j++) s += c[j][j < H ? VR_PLANE : other];
            is = s; for (int j = 1; j < P; j++) { s += c[j + H - 1][VR_PLANE] - c[j + H - 1][other] + c[j - 1][other] - c[j - 1][VR_PLANE]; if (s < is - 1e-3) is = s, from[kind] = j; }
            sum[kind] = is;
        }
        // rows that are neither like those above nor like those of the frame before are sound
        double t = 0, run = 0, most = 0; int long_ = 0, sound = 0, after = 0; for (int j = 0; j < P; j++) t += c[j][VR_PLANE] < c[j][VR_TWO] ? c[j][VR_PLANE] : c[j][VR_TWO]; t = 3 * t / P > 64 * frames ? 3 * t / P : 64 * frames;
        for (int j = 0; j < 2 * P; j++) { float w = same[j % P]; for (int o = 0; o < VR_KINDS; o++) if (c[j][o] < w) w = c[j][o]; run += w - t; long_++; if (run < 0) run = 0, long_ = 0; if (run > most && long_ < P / 4) most = run, sound = long_, after = (j + 1) % P; }
        VF_SAY("\n     rows of %d:", d.R); for (int o = 0; o < VK_KINDS; o++) VF_SAY(" %.1f", sum[o] / P / frames); VF_SAY(", %d of sound before %d", sound, after);
        for (int o = 0; o < VK_KINDS; o++) if (P <= 4 * (d.R / wide / vf_step(o)) * (o == VK_444 || o == VK_GRAY ? 3 : 2)) guess[guesses++] = (VfGuess){o, d.R, from[o], P, sound, after, sum[o] / P / frames};
        free(c); free(same);
    }
    if (!guesses) { free(at); return 0; }
    // rows of planes with half the length are as good as two of one plane to a row, so those have to be better than that
    for (int i = 0; i < guesses; i++) if (guess[i].kind <= VK_422) for (int j = 0; j < guesses; j++) if (guess[j].kind == VK_GRAY && 2 * guess[j].R == guess[i].R && guess[i].cost > 0.95 * guess[j].cost) guess[i].cost = guess[j].cost + 1;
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
            const int from = g.kind <= VK_422 || g.kind == VK_NV12 ? g.from : g.sound ? g.after : -1;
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
    vf_lay(&w, g.kind, g.R, wide, H, bits);
    const double cost = vf_worth(&d, &w, v), before = v->frames ? vf_worth(&(VfData){in, n, v->q.R, wide, v->dx, d.sh}, v, &w) : 384; VF_SAY(" -> %.2f instead of %.2f", cost, before);
    const int same = v->frames > 2 && llabs(usual - D) < reach / 2;
    if (v->frames && cost > (v->sure ? 0.9 * before : bare && same && !vf_even(v) ? 1.15 * before : w.bytes == v->bytes ? 0.999 * before : 0.98 * before - 0.1)) { free(w.from); return 0; }      // (frames as far apart that leave nothing are rarely wrong)
    if (v->from) free(v->from);
    *v = w;
    return 1;
}
static int vf_second(const uint8_t *in, int64_t n, const int *lag, int lags, int bits, VFound *v) {
    const int wide = bits ? 2 : 1; VfData d = {in, n, lag[0], wide, wide, bits ? bits - 8 : 0};
    // how far apart
    int64_t hint[VF_HINTS + 1], usual = 0; int hints = 0, ways = 0, lag_[12]; float had_[4]; VfApart way[VF_HINTS + 1];
    hints = vf_repeats(in, n, 40 * (int64_t)lag[0] > 65536 ? 40 * (int64_t)lag[0] : 65536, hint, 4);
    if (v->frames > 2) { int64_t *const g = got(malloc((size_t)v->frames * sizeof *g)); for (int i = 0; i + 1 < v->frames; i++) g[i] = v->from[i + 1] - v->from[i]; qsort(g, (size_t)v->frames - 1, sizeof *g, vf_by); hint[hints++] = usual = g[(v->frames - 1) / 2]; free(g); }
    const int64_t reach = 4 * (int64_t)lag[0] < 65536 ? 4 * (int64_t)lag[0] : 65536;
    for (int i = 0; i < hints; i++) {
        VfApart w = {hint[i], 0, 0, 0}; int seen = 0; for (int j = 0; j < i; j++) seen |= llabs(hint[j] - w.D) < reach / 2;
        if (seen) continue;
        w.sure = vf_comes(&d, &w.D, reach, &w.least, &w.even);
        VF_SAY("\n   again after %lld? %.2f: %lld%s", (long long)hint[i], w.sure, (long long)w.D, w.even ? ", always the same" : "");
        if (w.sure > 0.1f) way[ways++] = w;                  // what moves has to be found by its edges
    }
    if (!ways) return 0;
    // rows are easier to see where there is much detail
    memcpy(lag_, lag, (size_t)lags * sizeof *lag);
    { const int root = (int)(2.2 * sqrt((double)n)) + 64; lags += vf_rows(in, n, root < VF_FAR ? root : VF_FAR, 128, 16, lag_ + lags, had_, 4); lag = lag_; }
    // where a page is scrolled, what moves with it comes again after other distances than what stays. So if one leads to nothing, there is another
    float first = 0;
    for (int tries = 0; tries < 3 && ways; tries++) {
        int is = -1; float sure = 0; for (int i = 0; i < ways; i++) if (is < 0 || way[i].sure > sure + 0.1f) sure = way[i].sure, is = i;
        if (tries && (v->frames || sure < 0.7f * first)) break;
        for (int i = 0; i < ways; i++) { const int64_t k = (way[is].D + way[i].D / 2) / way[i].D; if (way[i].sure >= sure - 0.1f && k > 1 && llabs(way[is].D - k * way[i].D) < reach) is = i, i = -1, sure = way[is].sure > sure ? way[is].sure : sure; }      // not some frames at a time
        if (!tries) first = sure;
        if (vf_second_at(d, lag, lags, bits, way[is], usual, v)) return 1;
        memmove(way + is, way + is + 1, (size_t)(--ways - is) * sizeof *way);
    }
    return 0;
}
