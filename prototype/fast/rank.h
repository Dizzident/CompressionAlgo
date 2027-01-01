// Numbers that were rounded twice.
//
// Temperatures that were read in tenths of a degree may be stored in hundredths, or be turned from Fahrenheit into Celsius first. Then
// only a few of the values that would fit occur, and neighbors differ by about ten steps where the thermometer moved by one. If the
// second rounding is uneven (2659, 2669, 2680), there is no common step to divide by. But the values can be counted: each becomes its
// rank among those that occur, and the list of them is sent once. Ranks are numbers like any other, lie closer together, and are close
// to a line of what was measured. So all that is known about numbers, sounds and grids works on them, and better.
//
// Found from the values alone: how wide the words are, 2, 4 or 8 bytes, which byte comes first, whether they have a sign and which way it
// goes (as in whole numbers, or as in floats, whose bits are in order too), where they begin and where they end.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { RK_MOST = 1 << 16, RK_BLOCK = 512, RK_RUNS = 64, RK_RUN = 128, RK_LAGS = 8, RK_HASH = 18 };

typedef struct {
    int w, swap, order;       // bytes a word; 1 if the high byte comes first; 0 without a sign, 1 with one, 2 as floats have it, 3: names, in the order of v
    int64_t head, words;      // where the numbers begin, and how many there are
    int64_t m;                // how many values occur
    uint64_t *v;              // them, in order, as keys
    int colors;               // 1 if they needn't be near each other as numbers
    int torn;                 // 1 if all that they gain is the sign: as numbers from 0 on, neighbors of which one is negative are as far apart as can be
} Ranks;

static inline uint64_t rk_load(const uint8_t *p, int w, int swap) {
    if (w == 2) { uint16_t x; memcpy(&x, p, 2); return swap ? __builtin_bswap16(x) : x; }
    if (w == 3) return (uint64_t)p[0] | (uint64_t)p[1] << 8 | (uint64_t)p[2] << 16;       // colors, whose order says little
    if (w == 4) { uint32_t x; memcpy(&x, p, 4); return swap ? __builtin_bswap32(x) : x; }
    uint64_t x;
    memcpy(&x, p, 8);
    return swap ? __builtin_bswap64(x) : x;
}
static inline void rk_store(uint8_t *p, int w, int swap, uint64_t v) {
    if (w == 2) { uint16_t x = (uint16_t)v; if (swap) x = __builtin_bswap16(x); memcpy(p, &x, 2); }
    else if (w == 1) *p = (uint8_t)v;
    else if (w == 3) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); }
    else if (w == 4) { uint32_t x = (uint32_t)v; if (swap) x = __builtin_bswap32(x); memcpy(p, &x, 4); }
    else { if (swap) v = __builtin_bswap64(v); memcpy(p, &v, 8); }
}
// Keys are in the order of the numbers.
static inline uint64_t rk_key(uint64_t x, int w, int order) {
    const uint64_t top = 1ull << (8 * w - 1), all = top | (top - 1);
    return order == 0 ? x : order == 1 ? x ^ top : x & top ? ~x & all : x | top;
}
static inline uint64_t rk_unkey(uint64_t k, int w, int order) {
    const uint64_t top = 1ull << (8 * w - 1), all = top | (top - 1);
    return order == 0 || order == 3 ? k : order == 1 ? k ^ top : k & top ? k ^ top : ~k & all;
}
static inline double rk_lg(uint64_t x) {              // about log2(x + 1)
    if (x == UINT64_MAX) return 64;
    x++;
    const int k = 63 - __builtin_clzll(x);
    return k + (double)(x ^ 1ull << k) / (double)(1ull << k);
}
static inline uint64_t rk_far(uint64_t a, uint64_t b) { return a > b ? a - b : b - a; }
static int rk_cmp(const void *a, const void *b) { const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }

// How far apart neighbors are, in bits: by ranks (*near) at the best distance, by values (*wide), and pairs from anywhere by ranks (*any).
// 0 if they are too far apart, or too close by values, for ranks to pay.
#define RK_NEED 0.6           // so many bits a number have to be saved,
#define RK_SMOOTH 1.0         // and neighbors be so many bits closer than any two
#ifndef RK_PHASE
#define RK_PHASE 0.8           // of colors: from another byte on, so many more words differ
#endif
#define RK_NEAR 6.0           // and not further apart than that. In 40 tables and grids it was 5.5 at most, in programs 7 or more
#define RK_LIST 0.15          // the list of the values takes at most so much of what is saved: 0.11 there, and mostly more in programs
static int rk_steps(const uint64_t *key, const int32_t *rank, int n, double *near, double *wide, double *any) {
    double least = 1e9;
    int best = 1;
    for (int lag = 1; lag <= RK_LAGS; lag++) {
        double a = 0;
        int c = 0;
        for (int i = 0; i + RK_RUN <= n; i += RK_RUN) for (int j = lag; j < RK_RUN; j += 8, c++) a += rk_lg(rk_far(rank[i + j], rank[i + j - lag]));
        if (a / c < least - 0.05) { least = a / c; best = lag; }
        if (lag == RK_LAGS / 2 && least > RK_NEAR + 1) return 0;
    }
    if (least > RK_NEAR) return 0;
    double b = 0, s = 0;
    int c = 0;
    for (int i = 0; i + RK_RUN <= n; i += RK_RUN) for (int j = best; j < RK_RUN; j += 8, c++) b += rk_lg(rk_far(key[i + j], key[i + j - best]));
    *near = least; *wide = b / c;
    if (*wide - least < RK_NEED) return 0;
    c = 0;
    for (int i = 0; i < n; i += 8, c++) s += rk_lg(rk_far(rank[i], rank[(i * 1237ll + 4099) % n]));
    *any = s / c;
    return *any - least >= RK_SMOOTH;
}
// Words of two bytes with a sign, around 0: -1 and 0 are neighbors, but 65535 and 0 aren't, which is what a path for pictures sees. That only matters where many are torn apart so.
#define RK_TORN 64            // one pair in so many
#define RK_TORN_NEAR 8.0      // bits apart, in the right order
static int rk_torn(const uint64_t *key, int n, double *near, double *any) {
    double least = 1e9;
    int torn = 0, pairs = 1;
    for (int lag = 1; lag <= RK_LAGS; lag++) {
        double a = 0;
        int c = 0, apart = 0;
        for (int i = 0; i + RK_RUN <= n; i += RK_RUN) for (int j = lag; j < RK_RUN; j += 8, c++) {
            const uint64_t x = key[i + j], y = key[i + j - lag];
            a += rk_lg(rk_far(x, y)); apart += rk_far(x, y) < 1 << 13 && rk_far(x ^ 0x8000, y ^ 0x8000) > 1 << 15;
        }
        if (a / c < least - 0.05) { least = a / c; torn = apart; pairs = c; }
    }
    if (least > RK_TORN_NEAR || torn * RK_TORN < pairs) return 0;
    double s = 0;
    int c = 0;
    for (int i = 0; i < n; i += 8, c++) s += rk_lg(rk_far(key[i], key[(i * 1237ll + 4099) % n]));
    *near = least; *any = s / c;
    return *any - least >= RK_SMOOTH;
}
static inline uint32_t rk_hash(uint64_t x, int bits) { return (uint32_t)((x ^ x >> 29) * 0x9E3779B97F4A7C15ull >> (64 - bits)); }

// Is it likely that ranks pay, for words of w bytes from a place on? *cost is about what a byte takes then, in bits.
typedef struct { uint64_t k; int32_t i; } RkOne;
static int rk_one(const void *a, const void *b) { const uint64_t x = ((const RkOne *)a)->k, y = ((const RkOne *)b)->k; return (x > y) - (x < y); }
// *torn: -1 if words that are torn apart only by their sign don't count, else whether they are what seems best
static int rk_look(const uint8_t *in, int64_t n, int w, int skip, int *swap, int *order, double *cost, int *torn) {
    enum { N = RK_RUNS * RK_RUN, H = 14 };
    const int64_t words = (n - skip) / w;
    if (words < 2048) return 0;
    const int runs = words / RK_RUN < RK_RUNS ? (int)(words / RK_RUN) : RK_RUNS, count = runs * RK_RUN;
    OWN(uint64_t, x, N); OWN(uint64_t, key, N); OWN(uint64_t, set, N); OWN(int32_t, rank, N); OWN(int32_t, base, N); OWN(int32_t, at, 1 << H); OWN(int32_t, id, N); OWN(int32_t, to, N); OWN(RkOne, one, N);
    int D = 0;
    if (w > 2) memset(at, -1, (1 << H) * sizeof *at);
    for (int r = 0; r < runs; r++) {
        const int q = (int)((r * 37ll) % runs);       // the runs in an order that jumps about, so that the first few already tell
        const uint8_t *p = in + skip + (words - RK_RUN) * (runs > 1 ? q : 0) / (runs > 1 ? runs - 1 : 1) * w;
        for (int i = 0; i < RK_RUN; i++) {
            const uint64_t v = rk_load(p + i * w, w, 0);
            x[r * RK_RUN + i] = v;
            if (w == 2) continue;
            uint32_t h = rk_hash(v, H);
            while (at[h] >= 0 && set[at[h]] != v) h = (h + 1) & ((1 << H) - 1);
            if (at[h] < 0) { at[h] = D; set[D++] = v; }
            id[r * RK_RUN + i] = at[h];
        }
        if (w > 2 && (r & 7) == 7 && D * 4 > (r + 1) * RK_RUN * 3) return 0;       // nearly all different
    }
    if (w > 2 && (D < 12 || D * 2 > count)) return 0;
    int found = 0;
    for (int sw = 0; sw < 2; sw++) {
        int low = 0;                                  // how many of the values have their highest bit clear
        const uint64_t top = 1ull << (8 * w - 1);
        if (w == 2) {                                 // ranks by counting bits
            static __thread uint64_t bit[1024];
            static __thread int32_t up_to[1025];
            memset(bit, 0, sizeof bit);
            for (int i = 0; i < count; i++) { key[i] = sw ? __builtin_bswap16((uint16_t)x[i]) : x[i]; bit[key[i] >> 6] |= 1ull << (key[i] & 63); }
            for (int i = 0; i < 1024; i++) up_to[i + 1] = up_to[i] + __builtin_popcountll(bit[i]);
            D = up_to[1024]; low = up_to[512];
            if (D < 12) return 0;
            for (int i = 0; i < count; i++) base[i] = up_to[key[i] >> 6] + __builtin_popcountll(bit[key[i] >> 6] & ((1ull << (key[i] & 63)) - 1));
        } else {
            for (int i = 0; i < D; i++) { one[i].k = sw ? (w == 4 ? __builtin_bswap32((uint32_t)set[i]) : __builtin_bswap64(set[i])) : set[i]; one[i].i = i; low += one[i].k < top; }
            qsort(one, D, sizeof *one, rk_one);
            for (int i = 0; i < D; i++) to[one[i].i] = i;
            for (int i = 0; i < count; i++) { base[i] = to[id[i]]; key[i] = one[base[i]].k; }
        }
        for (int o = 0; o < (w == 2 ? 2 : 3); o++) {
            if (o && (low == 0 || low == D)) break;   // all have the same sign
            // The ranks in the other orders follow from the first: those with the highest bit set come first, and go down in floats.
            OWN(uint64_t, k, N);
            for (int i = 0; i < count; i++) {
                k[i] = rk_key(key[i], w, o);
                rank[i] = o == 0 ? base[i] : base[i] < low ? base[i] + D - low : o == 1 ? base[i] - low : D - 1 - base[i];
            }
            double near, wide, any;
            const int ranks = rk_steps(k, rank, count, &near, &wide, &any);
            if (!ranks && (w != 2 || o != 1 || *torn < 0 || !rk_torn(k, count, &near, &any))) continue;
            const double c = (near + 1.5) / w;
            if (c >= *cost) continue;
            *cost = c; *swap = sw; *order = o;
            if (*torn >= 0) *torn = !ranks;
            found = 1;
        }
    }
    return found;
}

// Two numbers side by side look like one of twice the width. But they take many more values than either does, while of the two halves
// of one number at least one takes about as many as the number.
static int rk_pairs(const uint64_t *v, int64_t m, int w, int order) {
    if (w == 2) return 0;
    uint64_t *h = malloc(sizeof *h * m);
    int64_t most = 0;
    for (int low = 0; low < 2; low++) {
        for (int64_t i = 0; i < m; i++) { const uint64_t x = rk_unkey(v[i], w, order); h[i] = low ? x & ((1ull << (4 * w)) - 1) : x >> (4 * w); }
        qsort(h, m, sizeof *h, rk_cmp);
        int64_t d = 1;
        for (int64_t i = 1; i < m; i++) d += h[i] != h[i - 1];
        most = d > most ? d : most;
    }
    free(h);
    return m > 2 * most;
}
// The data as ranks, for words of w bytes from a place on: *size bytes, one each if at most 256 values occur, else two. NULL if they don't pay.
// *cost is about what they and the list of values take, in bits.
static uint8_t *rk_take(const uint8_t *in, int64_t n, int w, int skip, int swap, int order, int colors, int sign, Ranks *R, int64_t *size, double *cost) {
    const int64_t W = (n - skip) / w, blocks = (W + RK_BLOCK - 1) / RK_BLOCK;
    const uint8_t *const p = in + skip;
    // All values that occur, each with the first and last block that has it.
    uint64_t *val = malloc(sizeof *val * RK_MOST);
    int32_t *slot = malloc(sizeof *slot << RK_HASH), *id = malloc(sizeof *id * W), *first = malloc(sizeof *first * RK_MOST), *last = malloc(sizeof *last * RK_MOST);
    int32_t *own = calloc(blocks + 1, sizeof *own), *to = NULL;
    uint8_t *t = NULL;
    int torn = 0;
    int64_t D = 0, i;
    memset(slot, -1, sizeof *slot << RK_HASH);
    for (i = 0; i < W; i++) {
        const uint64_t v = rk_load(p + i * w, w, swap);
        uint32_t h = rk_hash(v, RK_HASH);
        while (slot[h] >= 0 && val[slot[h]] != v) h = (h + 1) & ((1 << RK_HASH) - 1);
        if (slot[h] < 0) {
            if (D == RK_MOST) break;
            val[D] = v; first[D] = (int32_t)(i / RK_BLOCK); slot[h] = (int32_t)D++;
        }
        id[i] = slot[h];
        last[slot[h]] = (int32_t)(i / RK_BLOCK);
    }
    if (i < W) goto done;
    // A header, or what follows the numbers, has many values that nothing else has.
    for (int64_t k = 0; k < D; k++) own[first[k]] += first[k] == last[k];
    int64_t from = 0, to_block = blocks;
    while (from < blocks && own[from] * 8 > RK_BLOCK) from++;
    while (to_block > from && own[to_block - 1] * 8 > RK_BLOCK) to_block--;
    int64_t a = from * RK_BLOCK, z = to_block * RK_BLOCK < W ? to_block * RK_BLOCK : W;
    if (z - a < 2048) goto done;
    to = malloc(sizeof *to * RK_MOST);
    memset(to, -1, sizeof *to * RK_MOST);
    for (i = a; i < z; i++) to[id[i]] = 0;
    while (a > 0 && to[id[a - 1]] >= 0) a--;          // the rest of a block that is only partly a header
    while (z < W && to[id[z]] >= 0) z++;
    uint64_t *v = malloc(sizeof *v * D);
    int64_t m = 0;
    // The distances between values are sent, and have to be below 2^63. With few negative numbers of 8 bytes the wrong order can look as good.
    for (int o = order, tries = 0, far = 1; far; o = (o + 1) % 3, tries++) {
        if (tries == 3) { free(v); goto done; }
        order = o;
        m = 0;
        for (int64_t k = 0; k < D; k++) if (to[k] >= 0) v[m++] = rk_key(val[k], w, order);
        qsort(v, m, sizeof *v, rk_cmp);
        far = 0;
        for (int64_t k = 1; k < m; k++) far |= v[k] - v[k - 1] > (uint64_t)INT64_MAX;
    }
    for (int64_t k = 0; k < D; k++) if (to[k] >= 0) {
        const uint64_t x = rk_key(val[k], w, order);
        int64_t lo = 0, hi = m - 1;
        while (lo < hi) { const int64_t mid = (lo + hi) / 2; if (v[mid] < x) lo = mid + 1; else hi = mid; }
        to[k] = (int32_t)lo;
    }
    {   // what it saves, now that all values are known, and what the list of them takes
        enum { N = RK_RUNS * RK_RUN };
        OWN(uint64_t, key, N); OWN(int32_t, rank, N);
        const int64_t words = z - a;
        const int runs = words / RK_RUN < RK_RUNS ? (int)(words / RK_RUN) : RK_RUNS;
        for (int r = 0; r < runs; r++) for (int j = 0; j < RK_RUN; j++) {
            const int32_t k = to[id[a + (words - RK_RUN) * r / (runs > 1 ? runs - 1 : 1) + j]];
            rank[r * RK_RUN + j] = k; key[r * RK_RUN + j] = v[k];
        }
        double near = 0, wide = 0, any, list = 0;
        const int ok = colors || rk_steps(key, rank, runs * RK_RUN, &near, &wide, &any);
        for (int64_t k = 1; k < m; k++) list += 1 + rk_lg(v[k] - v[k - 1] - 1);
        if (sign == 2 && !colors && w == 2 && order == 1 && (!ok || (wide - near) * (double)words * RK_LIST < list)) torn = rk_torn(key, runs * RK_RUN, &near, &any);
        if (colors ? m < 12 || m * 16 > words : !torn && (!ok || (wide - near) * (double)words * RK_LIST < list || rk_pairs(v, m, w, order))) { free(v); goto done; }
        *cost = (near + 1.5) * (double)words + list + 8.0 * (double)(n - words * w);
    }
    *R = (Ranks){w, swap, order, skip + a * w, z - a, m, v, colors, torn};
    *size = (z - a) * (m > 256 ? 2 : 1);
    t = malloc(*size + 32);
    if (m > 256) for (i = a; i < z; i++) { const uint16_t k = (uint16_t)to[id[i]]; memcpy(t + 2 * (i - a), &k, 2); }
    else for (i = a; i < z; i++) t[i - a] = (uint8_t)to[id[i]];
done:
    free(val); free(slot); free(id); free(first); free(last); free(own); free(to);
    return t;
}
// *sign: 0 if words that are torn apart only by their sign aren't to be taken: then it becomes 1 if they seem best, and 3 if they have their high byte first. 1 if they aren't asked about, and 2 if they may be taken.
// If ranks look worthwhile, gives the data in them. *bits is about what they take. The widest numbers for which it does are the right ones: their
// halves may have gaps too.
static uint8_t *rk_find(const uint8_t *in, int64_t n, Ranks *R, int64_t *size, double *bits, int *sign) {
    if (n < 1 << 13) return NULL;
    uint8_t *best = NULL;
    for (int w = 2; w <= 8; w *= 2) {
        double look = 1e9, cost = 0;
        int skip = -1, swap = 0, order = 0, torn = w > 2 || *sign == 1 ? -1 : 0;
        for (int s = 0; s < w; s++) if (rk_look(in, n, w, s, &swap, &order, &look, &torn)) skip = s;
        if (skip < 0) continue;
        if (torn > 0 && !*sign) { *sign = 1 + 2 * swap; continue; }
        Ranks r;
        int64_t m;
        uint8_t *const t = rk_take(in, n, w, skip, swap, order, 0, *sign, &r, &m, &cost);
        if (!t) continue;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "ranks: %d bytes from %d%s, order %d: %lld values, about %.0f bytes\n", w, skip, swap ? ", high byte first" : "", order, (long long)r.m, cost / 8);
        if (best) { free(best); free(R->v); }
        best = t; *bits = cost; *R = r; *size = m;
    }
    return best;
}
// The numbers from their ranks. Damaged data may hold ranks that there are no values for.
static void rk_give(const uint8_t *t, const Ranks *R, uint8_t *out) {
    for (int64_t i = 0; i < R->words; i++) {
        uint16_t k = t[i];
        if (R->m > 256) memcpy(&k, t + 2 * i, 2);
        rk_store(out + R->head + i * R->w, R->w, R->swap, rk_unkey(R->v[k < R->m ? k : R->m - 1], R->w, R->order));
    }
}

// Colors: words of 3 or 4 bytes of which few occur, though they aren't near each other as numbers. Then a pixel is one symbol, not three. Found by where
// the words begin: from another byte on they are parts of two pixels, and many more of them differ.
static int rk_differ(const uint8_t *in, int64_t n, int w, int skip) {       // how many words differ, of up to 4096 from all over the data
    enum { H = 13, RUNS = 32 };
    OWN(int32_t, at, 1 << H); OWN(uint64_t, set, RUNS * RK_RUN);
    const int64_t words = (n - skip) / w;
    int D = 0;
    memset(at, -1, (1 << H) * sizeof *at);
    for (int r = 0; r < RUNS; r++) {
        const uint8_t *const p = in + skip + (words - RK_RUN) * r / (RUNS - 1) * w;
        for (int i = 0; i < RK_RUN; i++) {
            const uint64_t v = rk_load(p + i * w, w, 0);
            uint32_t h = rk_hash(v, H);
            while (at[h] >= 0 && set[at[h]] != v) h = (h + 1) & ((1 << H) - 1);
            if (at[h] < 0) { at[h] = D; set[D++] = v; }
        }
    }
    return D;
}
static uint8_t *rk_colors(const uint8_t *in, int64_t n, Ranks *R, int64_t *size, double *bits) {
    enum { COUNT = 32 * RK_RUN };
    if (n < 1 << 14) return NULL;
    int width = 0, skip = 0;
    double least = 1;
    for (int w = 3; w <= 4; w++) {
        int d[4], best = 0, others = 0;
        for (int s = 0; s < w; s++) { d[s] = rk_differ(in, n, w, s); others += d[s]; if (d[s] < d[best]) best = s; }
        const double share = (double)d[best] * (w - 1) / (others - d[best] + 1);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "colors: words of %d from %d: %d differ, from elsewhere %d on average\n", w, best, d[best], (others - d[best]) / (w - 1));
        if (d[best] * 2 > COUNT || share > RK_PHASE || share >= least) continue;
        least = share; width = w; skip = best;
    }
    return width ? rk_take(in, n, width, skip, 0, 0, 1, 0, R, size, bits) : NULL;
}

// The order of colors. A name says nothing about which colors are alike, but the picture does: what lies side by side in it mostly is. So the colors are
// the knots of a net, tied to each other the tighter the more often they are neighbors, and its slowest swing moves those at one end of a scale up while
// it moves the other end down. In the order of how far each one swings, what is known about numbers and pictures works on them. Those who date graves by
// what lies in them call it seriation. Moving one color at a time to its best place, from the order of the names, got stuck: 2.04 bits between neighbors where this gives 1.90.
#define RK_CLOSER 2.0         // so many bits closer than any two pixels have neighbors to be: 2.2 to 3.1 in pictures that gained, 1.2 in numbers of two bytes that lost 5%
#define RK_EVEN 0.05          // how one-sided pairs may be: 0 to 0.03 in pictures that gain, 0.75 in most programs and texts
#define RK_BETTER 0.993       // and so much of the sum may be left: 0.99 and 0.97 in the two that gained most, 0.996 in a gray picture, whose order was right
#ifndef RK_SCALE
#define RK_SCALE 4.0          // so many bits apart at the most, for colors of 3 and 4 bytes: 1.9 to 2.7 in maps, 5.7 and more in screenshots, where it gains nothing
#endif
enum { RK_STARTS = 12, RK_STEPS = 48, RK_GLANCE = 1 << 16, RK_TIES = 1 << 17, RK_PAIRS = 1 << 20, RK_NAMES = 1 << 13 };
#ifndef RK_LARGE
#define RK_LARGE (1 << 20)    // bytes, for colors of one byte. From 256 KB on, 167 pictures took 1.2% more work for nothing
#endif
typedef struct { int32_t a, b, times; } RkTie;
// How far each of m knots swings. The slowest swing is the second vector of the walk along the ties, found by Lanczos' steps: each asks every tie once.
static int rk_swing(const RkTie *tie, int64_t ties, int m, int by_share, double *x) {
    const int most = m - 1 < RK_STEPS ? m - 1 : RK_STEPS;
    double *const Q = malloc(sizeof *Q * (size_t)m * (size_t)(most + 1)), *const root = calloc((size_t)m, sizeof *root), *const flat = calloc((size_t)m, sizeof *flat), *const y = malloc(sizeof *y * (size_t)m);
    float *const pull = malloc(sizeof *pull * (size_t)(ties + 1));
    double al[RK_STEPS], be[RK_STEPS];
    // A tie pulls by how often its two colors meet, next to how often each meets any. Where one row ends and the next begins, colors meet by chance: few times, but
    // of 1920 different ties in a picture of 199 colors 1000 were such, and weighted by the root of the count they folded the scale.
    for (int64_t e = 0; e < ties; e++) { flat[tie[e].a] += tie[e].times; flat[tie[e].b] += tie[e].times; }
    for (int64_t e = 0; e < ties; e++) {
        const double q = tie[e].times / sqrt(flat[tie[e].a] * flat[tie[e].b]);
        pull[e] = by_share ? (float)(q * sqrt(q)) : sqrtf((float)tie[e].times);      // the root did better where many colors have few ties each
        root[tie[e].a] += pull[e]; root[tie[e].b] += pull[e];
    }
    double all = 0;
    for (int i = 0; i < m; i++) { root[i] = sqrt(root[i] + 1e-9); all += root[i] * root[i]; }
    for (int i = 0; i < m; i++) flat[i] = root[i] / sqrt(all);                          // the vector that doesn't swing
    uint32_t any = 1;
    for (int i = 0; i < m; i++) { any = any * 1664525u + 1013904223u; Q[i] = (double)(any >> 8) / (1 << 23) - 1; }
    int k = 0, starts = 0;
    double value = -2;
again:
    k = 0;
    for (;;) {                                                                          // the new vector stands apart from all before; twice, as rounding brings them back
        double *const q = Q + (size_t)k * m;
        double size = 0;
        for (int twice = 0; twice < 2; twice++) for (int p = -1; p < k; p++) {
            const double *const o = p < 0 ? flat : Q + (size_t)p * m;
            double dot = 0;
            for (int i = 0; i < m; i++) dot += o[i] * q[i];
            for (int i = 0; i < m; i++) q[i] -= dot * o[i];
        }
        for (int i = 0; i < m; i++) size += q[i] * q[i];
        size = sqrt(size);
        if (k) be[k - 1] = size;
        if (size < 1e-9 || k == most) break;
        for (int i = 0; i < m; i++) { q[i] /= size; x[i] = q[i] / root[i]; y[i] = 0; }
        for (int64_t e = 0; e < ties; e++) { y[tie[e].a] += pull[e] * x[tie[e].b]; y[tie[e].b] += pull[e] * x[tie[e].a]; }
        double own = 0;
        for (int i = 0; i < m; i++) { y[i] /= root[i]; own += y[i] * q[i]; }
        al[k++] = own;
        memcpy(Q + (size_t)k * m, y, sizeof *y * (size_t)m);
    }
    if (k) {                                                                            // the largest value of the small matrix, by halving, and its vector
        double low = -2, high = 2, u[RK_STEPS + 1] = {0};
        for (int round = 0; round < 60; round++) {
            const double mid = (low + high) / 2;
            double d = 1;
            int above = 0;
            for (int i = 0; i < k; i++) {
                d = al[i] - mid - (i ? be[i - 1] * be[i - 1] / d : 0);
                if (fabs(d) < 1e-300) d = -1e-300;
                above += d > 0;
            }
            if (above) low = mid; else high = mid;
        }
        // Solved twice for a value just above it: that matrix is negative throughout, so no row has to change places.
        const double at = high + 1e-10;
        for (int i = 0; i < k; i++) u[i] = 1;
        for (int round = 0; round < 3; round++) {
            double d[RK_STEPS], size = 0;
            for (int i = 0; i < k; i++) { d[i] = al[i] - at - (i ? be[i - 1] * be[i - 1] / d[i - 1] : 0); if (i) u[i] -= be[i - 1] / d[i - 1] * u[i - 1]; }
            for (int i = k - 1; i >= 0; i--) { u[i] = (u[i] - (i < k - 1 ? be[i] * u[i + 1] : 0)) / d[i]; }
            for (int i = 0; i < k; i++) size += u[i] * u[i];
            for (int i = 0; i < k; i++) u[i] /= sqrt(size);
        }
        for (int i = 0; i < m; i++) { y[i] = 0; for (int j = 0; j < k; j++) y[i] += u[j] * Q[(size_t)j * m + i]; x[i] = y[i] / root[i]; }
        // In a long thin chain of colors the swing takes many steps to settle, and until then the order is folded. So once more from here, while it still slows down.
        const int settled = high - value < 0.01 * (1 - high) || k < RK_STEPS;
        value = high;
        if (!settled && ++starts < RK_STARTS) { memcpy(Q, y, sizeof *y * (size_t)m); goto again; }
    }
    free(Q); free(root); free(flat); free(y); free(pull);
    return k;
}
typedef struct { double x; int32_t i; } RkSwing;
static int rk_by_swing(const void *a, const void *b) {
    const RkSwing *const x = a, *const y = b;
    return x->x != y->x ? (x->x > y->x) - (x->x < y->x) : (x->i > y->i) - (x->i < y->i);
}
// The swing puts colors about where they belong, and mixes up close ones. So each then walks up to RK_REACH places either way, changing places with one
// after the other, and stays where the sum over all pairs of log2(1 + distance) is least. at[p] is the color at place p, to[k] the place of color k.
#ifndef RK_REACH
#define RK_REACH 12
#endif
#ifndef RK_WALKS
#define RK_WALKS 4
#endif
typedef struct { int32_t to; float times; } RkEnd;
static inline float rk_change(const RkEnd *e, const RkEnd *end, const int32_t *to, int from, int next, int but, const float *far) {
    float sum = 0;
    for (; e < end; e++) if (e->to != but) { const int p = to[e->to]; sum += e->times * (far[abs(next - p)] - far[abs(from - p)]); }
    return sum;
}
static void rk_walk(const RkTie *tie, int64_t ties, int m, int32_t *at, int32_t *to) {
    int32_t *const first = calloc((size_t)m + 2, sizeof *first);
    RkEnd *const end = malloc(sizeof *end * (size_t)(2 * ties + 1));
    float *const far = malloc(sizeof *far * (size_t)(m + 1));
    for (int d = 0; d <= m; d++) far[d] = log2f(1 + (float)d);
    for (int64_t e = 0; e < ties; e++) { first[tie[e].a + 2]++; first[tie[e].b + 2]++; }
    for (int k = 0; k < m; k++) first[k + 2] += first[k + 1];
    for (int64_t e = 0; e < ties; e++) { end[first[tie[e].a + 1]++] = (RkEnd){tie[e].b, (float)tie[e].times}; end[first[tie[e].b + 1]++] = (RkEnd){tie[e].a, (float)tie[e].times}; }
    for (int walk = 0, moved = 1; walk < RK_WALKS && moved; walk++) {
        moved = 0;
        for (int k = 0; k < m; k++) for (int way = 1; way >= -1; way -= 2) {
            const int from = to[k];
            float sum = 0, least = -1e-3f;
            int best = 0, step = 0;
            while (step < RK_REACH && to[k] + way >= 0 && to[k] + way < m) {
                const int p = to[k], q = p + way, other = at[q];
                sum += rk_change(end + first[k], end + first[k + 1], to, p, q, other, far) + rk_change(end + first[other], end + first[other + 1], to, q, p, k, far);
                at[p] = other; at[q] = k; to[other] = p; to[k] = q;
                step++;
                if (sum < least) { least = sum; best = step; }
            }
            while (step > best) { const int q = to[k], p = q - way, other = at[p]; at[q] = other; at[p] = k; to[other] = q; to[k] = p; step--; }
            if (to[k] != from) { moved = 1; break; }
        }
    }
    free(first); free(end); free(far);
}
// Puts the m colors of a picture, numbered by t (one byte each, or two if wide), in their order: to[k] is the new number of k. In bits, how far apart
// neighbors that differ are before and after, and any two pixels after. 0 if there are too few pairs or too many different ones.
static int rk_scale(const uint8_t *t, int64_t words, int wide, int m, int32_t *to, double *before, double *near, double *any, int64_t *pairs) {
    enum { H = 18 };
    if (m < 8 || m > RK_NAMES || words < 1024) return 0;
    #define RK_AT(i) (wide ? (int32_t)t[2 * (i)] | (int32_t)t[2 * (i) + 1] << 8 : (int32_t)t[i])
    const int runs = words > RK_PAIRS ? 64 : 1;
    const int64_t run = words / runs < RK_PAIRS / runs ? words / runs : RK_PAIRS / runs;
    RkTie *const tie = malloc(sizeof *tie * RK_TIES);
    int32_t *const slot = malloc(sizeof *slot << H);
    int64_t ties = 0, count = 0;
    int good = 1;
    memset(slot, -1, sizeof *slot << H);
    for (int q = 0; q < runs && good; q++) {
        const int64_t from = runs > 1 ? (words - run) / (runs - 1) * q : 0;
        int32_t last = RK_AT(from);
        for (int64_t i = from + 1; i < from + run; i++) {
            const int32_t k = RK_AT(i);
            if (k == last) continue;
            const int32_t a = k < last ? k : last, b = k < last ? last : k;
            uint32_t h = rk_hash((uint64_t)a << 16 | (uint64_t)b, H);
            while (slot[h] >= 0 && (tie[slot[h]].a != a || tie[slot[h]].b != b)) h = (h + 1) & ((1 << H) - 1);
            if (slot[h] < 0) {
                if (ties == RK_TIES) { good = 0; break; }
                slot[h] = (int32_t)ties; tie[ties++] = (RkTie){a, b, 0};
            }
            tie[slot[h]].times++;
            count++; last = k;
        }
    }
    free(slot);
    if (good && count >= 256) {
        double *const x = malloc(sizeof *x * (size_t)m);
        RkSwing *const s = malloc(sizeof *s * (size_t)m);
        int32_t *const at = malloc(sizeof *at * (size_t)m), *const place = malloc(sizeof *place * (size_t)m);
        double was = 0, is = INFINITY, two = 0;
        good = 0;
        for (int64_t e = 0; e < ties; e++) was += tie[e].times * log2(1 + abs(tie[e].a - tie[e].b));
        for (int by_share = 0; by_share < 2; by_share++) {
            int fine = rk_swing(tie, ties, m, by_share, x) > 0;
            for (int i = 0; i < m && fine; i++) { fine = isfinite(x[i]); s[i] = (RkSwing){x[i], i}; }
            if (!fine) continue;
            qsort(s, (size_t)m, sizeof *s, rk_by_swing);
            const int down = s[0].i > s[m - 1].i;                                       // either end may be the first: the one that was before
            for (int i = 0; i < m; i++) { const int p = down ? m - 1 - i : i; place[s[i].i] = p; at[p] = s[i].i; }
            rk_walk(tie, ties, m, at, place);
            double sum = 0;
            for (int64_t e = 0; e < ties; e++) sum += tie[e].times * log2(1 + abs(place[tie[e].a] - place[tie[e].b]));
            if (sum < is) { is = sum; good = 1; memcpy(to, place, sizeof *to * (size_t)m); }
        }
        free(at); free(place);
        if (good) {
            int others = 0;
            uint32_t r = 1;
            for (int i = 0; i < 1 << 14; i++) {
                r = r * 1664525u + 1013904223u; const int64_t p = (int64_t)(((uint64_t)r * (uint64_t)words) >> 32);
                r = r * 1664525u + 1013904223u; const int64_t q = (int64_t)(((uint64_t)r * (uint64_t)words) >> 32);
                const int d = abs(to[RK_AT(p)] - to[RK_AT(q)]);
                if (d) { two += log2(1 + d); others++; }
            }
            *before = was / (double)count; *near = is / (double)count; *any = others ? two / others : 0;
            *pairs = (int64_t)((double)count * (double)words / (double)(run * runs));
        }
        free(x); free(s);
    } else good = 0;
    free(tie);
    #undef RK_AT
    if (good && SWITCH("FAST_DEBUG")) fprintf(stderr, "scale: %d colors, %lld ties, neighbors that differ are %.3f bits apart, before %.3f, any two %.2f\n", m, (long long)ties, *near, *before, *any);
    return good;
}
// Does a stand before b about as often as b before a? In a picture it does, as left and right are alike, but not in text or programs. 0 if so, 1 if each pair has one direction.
static double rk_one_sided(const uint8_t *in, int64_t n) {
    OWN2(uint16_t, c, 256, 256);
    memset(c, 0, 256 * sizeof *c);
    const int runs = n > RK_GLANCE ? 16 : 1;
    const int64_t run = n > RK_GLANCE ? RK_GLANCE / 16 : n;
    for (int q = 0; q < runs; q++) {
        const uint8_t *const p = in + (runs > 1 ? (n - run) / (runs - 1) * q : 0);
        for (int64_t i = 1; i < run; i++) c[p[i - 1]][p[i]] += c[p[i - 1]][p[i]] < UINT16_MAX;
    }
    int64_t same[9] = {0};                             // of numbers with more bytes, the second or fourth neighbor is the same more often than the next
    for (int q = 0; q < runs; q++) {
        const uint8_t *const p = in + (runs > 1 ? (n - run) / (runs - 1) * q : 0);
        for (int d = 1; d <= 8; d += d == 1 || d == 4 ? d : 1) for (int64_t i = 8; i < run; i++) same[d] += p[i] == p[i - d];
    }
    for (int d = 2; d <= 8; d++) if (same[d] > same[1]) return 1;
    int64_t differ = 0, all = 0, count = 0;
    for (int a = 0; a < 256; a++) for (int b = 0; b < a; b++) {
        const int64_t s = c[a][b] + c[b][a], d = c[a][b] - c[b][a];
        differ += d * d; all += s * s; count += s;
    }
    return count < 512 ? 1 : (double)(differ - count) / (double)(all - count + 1);      // chance alone makes differ as large as count
}
// Pictures of one byte a pixel that names a color, in the order of a palette, which may be any. The palette isn't needed.
static uint8_t *rk_order(const uint8_t *in, int64_t n, Ranks *R, int64_t *size, double *bits) {
    if (n < RK_LARGE || rk_one_sided(in, n) > RK_EVEN) return NULL;
    int32_t to[256];
    int m = 0, name[256] = {0}, id[256];
    int64_t times[256] = {0}, pairs;
    double before, near, any;
    for (int64_t i = 0; i < n; i++) times[in[i]]++;
    for (int v = 0; v < 256; v++) if (times[v]) { id[v] = m; name[m++] = v; }
    uint8_t *const t = malloc((size_t)n + 32);
    for (int64_t i = 0; i < n; i++) t[i] = (uint8_t)id[in[i]];
    if (!rk_scale(t, n, 0, m, to, &before, &near, &any, &pairs) || pairs * 64 < n || any - near < RK_CLOSER || near > before * RK_BETTER) { free(t); return NULL; }
    uint64_t *const v = malloc(sizeof *v * (size_t)m);
    for (int k = 0; k < m; k++) v[to[k]] = (uint64_t)name[k];
    for (int64_t i = 0; i < n; i++) t[i] = (uint8_t)to[t[i]];
    *R = (Ranks){1, 0, 3, 0, n, m, v, 1};
    *size = n; *bits = 8.0 * m;
    return t;
}
// The same for colors of 3 and 4 bytes, which rk_take() numbered in the order of their bytes. Their names take their full width then. NULL if it's no better scale.
static uint8_t *rk_rescale(const uint8_t *t, const Ranks *R, Ranks *S) {
    const int m = (int)R->m, wide = R->m > 256;
    double before, near, any;
    int64_t pairs;
    uint8_t *u = NULL;
    if (R->m > RK_NAMES) return NULL;
    int32_t *const to = malloc(sizeof *to * (size_t)m);
    if (rk_scale(t, R->words, wide, m, to, &before, &near, &any, &pairs) && near < RK_SCALE && any - near >= RK_CLOSER && (before - near) * (double)pairs > 2 * 8.0 * R->w * m) {
        *S = *R;
        S->v = malloc(sizeof *S->v * (size_t)m);
        S->order = 3; S->swap = 0;
        for (int k = 0; k < m; k++) S->v[to[k]] = R->v[k];
        u = malloc((size_t)(R->words << wide) + 32);
        for (int64_t i = 0; i < R->words; i++) {
            if (wide) { uint16_t k; memcpy(&k, t + 2 * i, 2); k = (uint16_t)to[k]; memcpy(u + 2 * i, &k, 2); } else u[i] = (uint8_t)to[t[i]];
        }
    }
    free(to);
    return u;
}
