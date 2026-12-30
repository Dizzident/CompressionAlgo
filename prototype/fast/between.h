// between.h: the sound that lies in pieces between the frames of a video, told from the marks around it.
//
// Nothing says where a piece begins. But sound goes on: the last samples of one piece foretell the first of the next. So the marks before and after a piece have the lengths for which that
// is so at all seams. What the samples are like, one to four bytes each and one to eight channels, shows within the pieces.
#pragma once
typedef struct { int w, big, c; } BtForm;                // bytes to a sample, whether the high one comes first, channels
typedef struct { int64_t from, to; } BtPiece;            // of a gap: where sound begins in it and ends
enum { BT_MARK = 64, BT_PIECE = 256, BT_SEAMS = 48, BT_CLASSES = 16 };      // the longest mark; the shortest piece; seams that are looked at; lengths of gaps that are told apart

static inline int32_t bt_get(const uint8_t *p, const BtForm *f) {            // a sample, without its low bits if it has more than 24
    switch (f->w) {
    case 1: return p[0] - 128;
    case 2: return (int16_t)(f->big ? p[0] << 8 | p[1] : p[1] << 8 | p[0]);
    case 3: return (int32_t)((uint32_t)(f->big ? p[0] << 16 | p[1] << 8 | p[2] : p[2] << 16 | p[1] << 8 | p[0]) << 8) >> 8;
    default: return (int32_t)((uint32_t)(f->big ? (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 : (uint32_t)p[3] << 24 | (uint32_t)p[2] << 16 | (uint32_t)p[1] << 8)) >> 8;
    }
}
static inline int bt_bits(int64_t v) { v = v < 0 ? -v : v; int b = 0; while (v) v >>= 1, b++; return b; }        // about how many bits a difference takes
// What the samples from p on would take, foretold by the line through the two before each: in 16ths of a bit for each byte
static int bt_cost(const uint8_t *p, int64_t n, const BtForm *f) {
    const int b = f->w * f->c, least = f->big ? 3 : 0; int64_t s = 0, k = 0;
    for (int64_t i = 2 * b; i + b <= n; i += b) for (int c = 0; c < f->c; c++, k++) { const uint8_t *q = p + i + c * f->w; s += 1 + bt_bits((int64_t)bt_get(q, f) - 2 * (int64_t)bt_get(q - b, f) + bt_get(q - 2 * b, f)); if (f->w == 4 && q[least] != q[least - b]) s += 8; }
    return k ? (int)(16 * s / (k * f->w)) : 1 << 20;
}
// The same for the first samples at b, if they follow the last before a
static inline int bt_seam(const uint8_t *a, const uint8_t *b, const BtForm *f) {
    const int z = f->w * f->c, least = f->big ? 3 : 0; int s = 0;
    for (int c = 0; c < f->c; c++) {
        const int64_t a2 = bt_get(a - 2 * z + c * f->w, f), a1 = bt_get(a - z + c * f->w, f), b1 = bt_get(b + c * f->w, f), b2 = bt_get(b + z + c * f->w, f);
        s += 2 + bt_bits(b1 - 2 * a1 + a2) + bt_bits(b2 - 2 * b1 + a1);
        if (f->w == 4) { const uint8_t *const p = a - z + 4 * c + least, *const q = b + 4 * c + least; s += 8 * (*q != *p) + 8 * (q[z] != *q); }       // bt_get() leaves out this byte
    }
    return s;
}
// gap[i]: where it is, and its length at gap[i + 1]... given as places and lengths. Fills piece[], and returns whether there is sound
static int bt_find(const uint8_t *in, const int64_t *at, const int64_t *len, int gaps, BtPiece *piece, BtForm *form) {
    for (int i = 0; i < gaps; i++) piece[i] = (BtPiece){0, 0};
    // gaps that can hold some, without the first and the last, which hold other things too
    int *const is = got(malloc((size_t)gaps * sizeof *is)), *const kind = got(malloc((size_t)gaps * sizeof *kind)); int m = 0;
    for (int i = 1; i + 1 < gaps; i++) if (len[i] >= BT_PIECE + 2 * BT_MARK) is[m++] = i;
    if (m < 2) { free(is); free(kind); return 0; }
    // what samples are like
    static const BtForm all[] = {{2, 0, 2}, {2, 0, 1}, {2, 0, 6}, {2, 0, 8}, {2, 1, 2}, {2, 1, 1}, {2, 1, 6}, {2, 1, 8}, {3, 0, 2}, {3, 0, 1}, {3, 0, 6}, {3, 0, 8}, {3, 1, 2}, {3, 1, 1}, {3, 1, 6}, {3, 1, 8}, {4, 0, 2}, {4, 0, 1}, {4, 0, 6}, {4, 0, 8}, {4, 1, 2}, {4, 1, 1}, {4, 1, 6}, {4, 1, 8}, {1, 0, 1}, {1, 0, 2}};
    int64_t top = INT64_MAX; int within = 0; *form = all[0];
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) {
        int64_t s = 0; int c = 0;
        for (int j = 0; j < 12 && j < m; j++) {          // where samples begin isn't known either
            const int i = is[(int64_t)j * m / (m < 12 ? m : 12)]; const int64_t n = len[i] - 2 * BT_MARK < 2048 ? len[i] - 2 * BT_MARK : 2048;
            const uint8_t *const p = in + at[i] + BT_MARK + (len[i] - 2 * BT_MARK - n) / 2;
            int b = 1 << 20; for (int o = 0; o < all[k].w * all[k].c && o < 8; o++) { const int z = bt_cost(p + o, n - o, &all[k]); if (z < b) b = z; }
            s += b; c++;
        }
        if (s < top) top = s, *form = all[k], within = (int)(s / c);
    }
    int ok = 0;
    if (within < 16 * 7) {
        const BtForm f = *form; const int b = f.w * f.c;
        int64_t long_[BT_CLASSES]; int classes = 0, best_p[BT_CLASSES], best_q = -1; int64_t best = INT64_MAX;
        for (int j = 0; j < m; j++) { int k = 0; while (k < classes && long_[k] != len[is[j]]) k++; if (k == classes) { if (classes == BT_CLASSES) k = -1; else long_[classes++] = len[is[j]]; } kind[j] = k; }
        const int seams = m - 1 < BT_SEAMS ? m - 1 : BT_SEAMS;
        for (int q = 0; q < BT_MARK; q++) {              // the mark after a piece is as long everywhere, that before it goes with the length of the gap
            int64_t sum = 0; int p_[BT_CLASSES];
            for (int k = 0; k < classes; k++) {
                int64_t least = INT64_MAX; p_[k] = 0;
                for (int p = (int)((long_[k] - q) % b); p < BT_MARK; p += b) {
                    int64_t s = 0;
                    for (int z = 0; z < seams; z++) {
                        const int j = (int)((int64_t)z * (m - 1) / seams);
                        if (kind[j + 1] == k) s += bt_seam(in + at[is[j]] + len[is[j]] - q, in + at[is[j + 1]] + p, &f);
                    }
                    if (s < least) least = s, p_[k] = p;
                }
                sum += least;
            }
            if (sum < best) { best = sum; best_q = q; memcpy(best_p, p_, sizeof p_); }
        }
        // a seam may cost some bits more than the samples between
        ok = best_q >= 0 && best * 16 / (2 * (int64_t)seams * f.c * f.w) < within + 32;
        if (ok) {
            for (int j = 0; j < m; j++) if (kind[j] >= 0) piece[is[j]] = (BtPiece){best_p[kind[j]], len[is[j]] - best_q};
            // the first gap has sound at its end, the last one at its start: for as long as it looks like the rest
            const int step = 32 * b;
            if (len[0] >= step + best_q && kind[0] >= 0) {
                const uint8_t *const g = in + at[0]; const int64_t to = len[0] - best_q; int64_t from = to;
                if (bt_seam(g + to, in + at[is[0]] + best_p[kind[0]], &f) * 16 / (2 * f.c * f.w) < within + 64) while (from >= step && bt_cost(g + from - step, step, &f) < within + 40) from -= step;
                if (from < to) piece[0] = (BtPiece){from, to};
            }
            const int e = gaps - 1, last = is[m - 1];
            if (len[e] >= step && kind[m - 1] >= 0) {
                const uint8_t *const g = in + at[e]; int64_t s = INT64_MAX; int p = 0;
                for (int t = 0; t < BT_MARK && t + 2 * b <= len[e]; t++) { const int z = bt_seam(in + at[last] + len[last] - best_q, g + t, &f); if (z < s) s = z, p = t; }
                if (s * 16 / (2 * f.c * f.w) < within + 64) {
                    int64_t to = p; while (to + step <= len[e] && bt_cost(g + to, step, &f) < within + 40) to += step;
                    if (to > p) piece[e] = (BtPiece){p, to};
                }
            }
        }
    }
    free(is); free(kind);
    return ok;
}
