// How many bytes do the samples of sound have, and how many channels are there?
//
// Loud sound looks like noise to the first differences of a short stretch, whatever its shape is, and then the estimate for tables of numbers can't tell. So several places are asked, and in each of
// them the first, the second and the third differences: those of the right shape are the smallest. Nothing here knows of a header.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { SO_LANES = 24, SO_ROUNDS = 20, SO_BEFORE = 3, SO_ALL = SO_LANES * (SO_ROUNDS + SO_BEFORE), SO_PLACES = 5, SO_LEAST = 1 << 15 };      // a round has whole samples of all channels for up to 24 of them, if 24 is a multiple
typedef struct { int w, at; uint32_t x[SO_PLACES][SO_ALL]; } SoWords;           // some of the words of w bytes, if the first one begins at `at`: their upper 32 bits, or all bits, at the top

static void so_words(const uint8_t *in, int64_t n, int w, int at, SoWords *s) {
    static const double where[SO_PLACES] = {0.04, 0.27, 0.5, 0.71, 0.93};
    const int64_t room = n - at - (int64_t)SO_ALL * w - 8;                       // SO_LEAST bytes are more than that
    s->w = w; s->at = at;
    for (int k = 0; k < SO_PLACES; k++) {
        const uint8_t *const p = in + at + (int64_t)(where[k] * (double)room) / (SO_LANES * w) * (SO_LANES * w); uint32_t *const x = s->x[k];
        if (w == 1) for (int i = 0; i < SO_ALL; i++) x[i] = (uint32_t)p[i] << 24;
        else if (w == 2) for (int i = 0; i < SO_ALL; i++) { uint16_t v; memcpy(&v, p + 2 * i, 2); x[i] = (uint32_t)v << 16; }
        else if (w == 3) for (int i = 0; i < SO_ALL; i++) { uint32_t v; memcpy(&v, p + 3 * i, 4); x[i] = v << 8; }
        else for (int i = 0; i < SO_ALL; i++) memcpy(x + i, p + w * i + w - 4, 4);
    }
}
// Bits a byte for c channels of them, if differences are spread as those of sound are: by their mean, and at most all bits of a sample. Bits at the bottom that never change are free
static double so_cost(const SoWords *s, int c) {
    if (c > SO_LANES) return 1e30;
    const int w = s->w, up = w < 4 ? 32 - 8 * w : 0, below = w > 4 ? 8 * w - 32 : 0, own = SO_LANES % c ? 1 : c; double bits = 0;       // own: channels that are looked at by themselves
    for (int k = 0; k < SO_PLACES; k++) {
        uint32_t sum[3][SO_LANES] = {{0}}, any = 0;
        for (int r = SO_BEFORE; r < SO_BEFORE + SO_ROUNDS; r++) {
            const uint32_t *restrict x = s->x[k] + r * SO_LANES, *restrict a = x - c, *restrict b = a - c, *restrict e = b - c;
            for (int i = 0; i < SO_LANES; i++) {
                const uint32_t d = x[i] - a[i], d2 = d - (a[i] - b[i]), d3 = d2 - (a[i] - b[i]) + (b[i] - e[i]);
                sum[0][i] += (d >> 31 ? 0 - d : d) >> 5; sum[1][i] += (d2 >> 31 ? 0 - d2 : d2) >> 5; sum[2][i] += (d3 >> 31 ? 0 - d3 : d3) >> 5; any |= d;
            }
        }
        const int never = any ? __builtin_ctz(any) - up : 8 * w, most = 8 * w - (never > 0 && !below ? never : 0);
        for (int j = 0; j < own; j++) {
            double least = 1e30;
            for (int o = 0; o < 3; o++) { uint64_t t = 0; for (int i = j; i < SO_LANES; i += own) t += sum[o][i]; if ((double)t < least) least = (double)t; }
            const double b = log2(least * own / (SO_ROUNDS * SO_LANES) * 32 / (double)(1u << up) + 0.18) + 2.44 + below - (8 * w - most);
            bits += (b < 0 ? 0 : b < most ? b : most) / own;
        }
    }
    return bits / SO_PLACES / w;
}
typedef struct { double cost; int w, c, at; } SoShape;
// The best shape for samples of 2, 3 or 4 bytes. Few headers are a multiple of 3 bytes long, so those may begin at any byte. two[w]: how much more two channels take than one, for the best phase
static SoShape so_best(const uint8_t *in, int64_t n) {
    static const uint8_t channels[] = {1, 2, 3, 4, 6, 8}; SoShape is = {1e30, 0, 0, 0};
    for (int k = 0; k < 5; k++) {
        SoWords s; so_words(in, n, k < 2 ? 2 + 2 * k : 3, k < 2 ? 0 : k - 2, &s);
        for (int i = 0; i < 6; i++) { const double cost = so_cost(&s, channels[i]); if (cost < is.cost) is = (SoShape){cost, s.w, channels[i], s.at}; }
    }
    if (is.w == 2 && is.c > 1) {                              // if every other word stays the same, those are half of a longer one
        SoWords s; uint32_t any[2] = {0}; so_words(in, n, 2, is.at, &s);
        for (int k = 0; k < SO_PLACES; k++) for (int i = 2; i < SO_ALL; i++) any[i & 1] |= s.x[k][i] ^ s.x[k][i - 2];
        if (!any[0] != !any[1]) {
            is.cost = 1e30; so_words(in, n, 4, any[1] ? 0 : 2, &s);
            for (int i = 0; i < 6; i++) { const double cost = so_cost(&s, channels[i]); if (cost < is.cost) is = (SoShape){cost, 4, channels[i], s.at}; }
        }
    }
    return is;
}
// Words of w bytes from `skip` on, with the high byte first if `swap`: do they look like sound? Not if bytes that are looked at one by one seem to take less, as in other data
static int so_turned(const uint8_t *in, int64_t n, int w, int skip, int swap) {
    static const uint8_t channels[] = {1, 2, 3, 4, 6, 8}, bytes[] = {1, 2, 3, 4, 6, 8, 12}; SoWords s; double is = 1e30, other = 1e30;
    if (n < SO_LEAST) return 1;
    so_words(in, n, w, skip, &s);
    if (swap) for (int k = 0; k < SO_PLACES; k++) for (int i = 0; i < SO_ALL; i++) s.x[k][i] = __builtin_bswap32(s.x[k][i] >> (32 - 8 * w));
    for (int i = 0; i < 6; i++) { const double cost = so_cost(&s, channels[i]); if (cost < is) is = cost; }
    so_words(in, n, 1, 0, &s);
    for (int i = 0; i < 7; i++) { const double cost = so_cost(&s, bytes[i]); if (cost < other) other = cost; }
    return is < 1.02 * other;
}
// Are these two channels that are alike? Then a step from one to the other at the same moment is smaller than one to the next moment, or larger, while in one channel every other step is as large as those between.
static int so_pair(const uint8_t *in, int64_t n, int w) {
    enum { PLACES = 8, ROWS = 1024 }; double all = 0;
    if (n < (int64_t)PLACES * ROWS * 2 * w) return 0;
    for (int k = 0; k < PLACES; k++) {
        const uint8_t *const p = in + (n - (int64_t)ROWS * 2 * w) / (2 * w) * (2 * k + 1) / (2 * PLACES) * (2 * w); double step[2] = {1, 1}; int32_t last = 0;
        for (int i = 0; i < 2 * ROWS; i++) { uint32_t v = 0; memcpy(&v, p + (int64_t)i * w, (size_t)w); const int32_t x = (int32_t)(v << (32 - 8 * w)) >> (32 - 8 * w); if (i) step[i & 1] += fabs((double)x - last); last = x; }
        all += log(step[0] / step[1]) / PLACES;
    }
    return fabs(all) > 0.15;
}
// Which of c channels is the first one? What is new in samples of the same moment is the most alike. So if a header is some samples long, rows seem to begin with another channel, and then some of the samples that lie
// in one row aren't of the same moment. Returns how many samples there are before the first whole row
static int so_first(const uint8_t *in, int64_t n, int w, int c) {
    enum { PLACES = 4, ROWS = 1024, ORDER = 8, MOST = 8 };
    if (c < 2 || c > MOST || w < 2 || w > 4 || n < (int64_t)PLACES * ROWS * w * c) return 0;
    double same[MOST][MOST] = {{0}}, next[MOST][MOST] = {{0}};
    float (*const e)[ROWS] = malloc(MOST * sizeof *e); if (!e) return 0;
    for (int k = 0; k < PLACES; k++) {
        const uint8_t *const p = in + (n - (int64_t)ROWS * w * c) / (w * c) * (2 * k + 1) / (2 * PLACES) * (w * c); double all[MOST];
        for (int i = 0; i < c; i++) {
            double x[ROWS], r[ORDER + 1], a[ORDER + 1] = {1}, left, mean = 0;
            for (int t = 0; t < ROWS; t++) { uint32_t v = 0; memcpy(&v, p + (int64_t)(t * c + i) * w, (size_t)w); x[t] = (int32_t)(v << (32 - 8 * w)); mean += x[t] / ROWS; }
            for (int j = 0; j <= ORDER; j++) { r[j] = 0; for (int t = j; t < ROWS; t++) r[j] += (x[t] - mean) * (x[t - j] - mean); }
            left = r[0] * 1.0001 + 1;                        // what can be foretold from the samples before in the same channel is taken off
            for (int j = 1; j <= ORDER; j++) {
                double q = 0, b[ORDER + 1]; for (int m = 0; m < j; m++) q -= a[m] * r[j - m];
                q /= left; for (int m = 1; m < j; m++) b[m] = a[m] + q * a[j - m];
                for (int m = 1; m < j; m++) a[m] = b[m];
                a[j] = q; left *= 1 - q * q;
            }
            all[i] = 1; for (int t = 0; t < ROWS; t++) { double v = 0; if (t >= ORDER) for (int m = 0; m <= ORDER; m++) v += a[m] * (x[t - m] - mean); e[i][t] = (float)v; all[i] += v * v; }
        }
        for (int i = 0; i < c; i++) for (int j = i + 1; j < c; j++) {
            double s = 0, u = 0; for (int t = 0; t + 1 < ROWS; t++) s += (double)e[i][t] * e[j][t], u += (double)e[i][t + 1] * e[j][t];
            same[i][j] += s * s / (all[i] * all[j]) / PLACES; next[i][j] += u * u / (all[i] * all[j]) / PLACES;
        }
    }
    free(e);
    double first = 0, had = 0; int is = 0;
    for (int k = 0; k < c; k++) {                            // the first k belong to the row before
        double sum = 0; for (int i = 0; i < c; i++) for (int j = i + 1; j < c; j++) sum += i < k && j >= k ? next[i][j] : same[i][j];
        if (!k) first = had = sum; else if (sum > had) had = sum, is = k;
    }
    return had > 1.2 * first + 0.02 ? is : 0;
}
