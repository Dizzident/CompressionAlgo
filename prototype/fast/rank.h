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
    int w, swap, order;       // bytes a word; 1 if the high byte comes first; 0 without a sign, 1 with one, 2 as floats have it
    int64_t head, words;      // where the numbers begin, and how many there are
    int64_t m;                // how many values occur
    uint64_t *v;              // them, in order, as keys
} Ranks;

static inline uint64_t rk_load(const uint8_t *p, int w, int swap) {
    if (w == 2) { uint16_t x; memcpy(&x, p, 2); return swap ? __builtin_bswap16(x) : x; }
    if (w == 4) { uint32_t x; memcpy(&x, p, 4); return swap ? __builtin_bswap32(x) : x; }
    uint64_t x;
    memcpy(&x, p, 8);
    return swap ? __builtin_bswap64(x) : x;
}
static inline void rk_store(uint8_t *p, int w, int swap, uint64_t v) {
    if (w == 2) { uint16_t x = (uint16_t)v; if (swap) x = __builtin_bswap16(x); memcpy(p, &x, 2); }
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
    return order == 0 ? k : order == 1 ? k ^ top : k & top ? k ^ top : ~k & all;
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
static inline uint32_t rk_hash(uint64_t x, int bits) { return (uint32_t)((x ^ x >> 29) * 0x9E3779B97F4A7C15ull >> (64 - bits)); }

// Is it likely that ranks pay, for words of w bytes from a place on? *cost is about what a byte takes then, in bits.
typedef struct { uint64_t k; int32_t i; } RkOne;
static int rk_one(const void *a, const void *b) { const uint64_t x = ((const RkOne *)a)->k, y = ((const RkOne *)b)->k; return (x > y) - (x < y); }
static int rk_look(const uint8_t *in, int64_t n, int w, int skip, int *swap, int *order, double *cost) {
    enum { N = RK_RUNS * RK_RUN, H = 14 };
    const int64_t words = (n - skip) / w;
    if (words < 2048) return 0;
    const int runs = words / RK_RUN < RK_RUNS ? (int)(words / RK_RUN) : RK_RUNS, count = runs * RK_RUN;
    static __thread uint64_t x[N], key[N], set[N];
    static __thread int32_t rank[N], base[N], at[1 << H], id[N], to[N];
    static __thread RkOne one[N];
    int D = 0;
    if (w > 2) memset(at, -1, sizeof at);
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
            static __thread uint64_t k[N];
            for (int i = 0; i < count; i++) {
                k[i] = rk_key(key[i], w, o);
                rank[i] = o == 0 ? base[i] : base[i] < low ? base[i] + D - low : o == 1 ? base[i] - low : D - 1 - base[i];
            }
            double near, wide, any;
            if (!rk_steps(k, rank, count, &near, &wide, &any)) continue;
            const double c = (near + 1.5) / w;
            if (c >= *cost) continue;
            *cost = c; *swap = sw; *order = o;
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
static uint8_t *rk_take(const uint8_t *in, int64_t n, int w, int skip, int swap, int order, Ranks *R, int64_t *size, double *cost) {
    const int64_t W = (n - skip) / w, blocks = (W + RK_BLOCK - 1) / RK_BLOCK;
    const uint8_t *const p = in + skip;
    // All values that occur, each with the first and last block that has it.
    uint64_t *val = malloc(sizeof *val * RK_MOST);
    int32_t *slot = malloc(sizeof *slot << RK_HASH), *id = malloc(sizeof *id * W), *first = malloc(sizeof *first * RK_MOST), *last = malloc(sizeof *last * RK_MOST);
    int32_t *own = calloc(blocks + 1, sizeof *own), *to = NULL;
    uint8_t *t = NULL;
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
        static __thread uint64_t key[N];
        static __thread int32_t rank[N];
        const int64_t words = z - a;
        const int runs = words / RK_RUN < RK_RUNS ? (int)(words / RK_RUN) : RK_RUNS;
        for (int r = 0; r < runs; r++) for (int j = 0; j < RK_RUN; j++) {
            const int32_t k = to[id[a + (words - RK_RUN) * r / (runs > 1 ? runs - 1 : 1) + j]];
            rank[r * RK_RUN + j] = k; key[r * RK_RUN + j] = v[k];
        }
        double near = 0, wide = 0, any, list = 0;
        const int ok = rk_steps(key, rank, runs * RK_RUN, &near, &wide, &any);
        for (int64_t k = 1; k < m; k++) list += 1 + rk_lg(v[k] - v[k - 1] - 1);
        if (!ok || (wide - near) * (double)words * RK_LIST < list || rk_pairs(v, m, w, order)) { free(v); goto done; }
        *cost = (near + 1.5) * (double)words + list + 8.0 * (double)(n - words * w);
    }
    *R = (Ranks){w, swap, order, skip + a * w, z - a, m, v};
    *size = (z - a) * (m > 256 ? 2 : 1);
    t = malloc(*size + 32);
    if (m > 256) for (i = a; i < z; i++) { const uint16_t k = (uint16_t)to[id[i]]; memcpy(t + 2 * (i - a), &k, 2); }
    else for (i = a; i < z; i++) t[i - a] = (uint8_t)to[id[i]];
done:
    free(val); free(slot); free(id); free(first); free(last); free(own); free(to);
    return t;
}
// If ranks look worthwhile, gives the data in them. *bits is about what they take. The widest numbers for which it does are the right ones: their
// halves may have gaps too.
static uint8_t *rk_find(const uint8_t *in, int64_t n, Ranks *R, int64_t *size, double *bits) {
    if (n < 1 << 13) return NULL;
    uint8_t *best = NULL;
    for (int w = 2; w <= 8; w *= 2) {
        double look = 1e9, cost = 0;
        int skip = -1, swap = 0, order = 0;
        for (int s = 0; s < w; s++) if (rk_look(in, n, w, s, &swap, &order, &look)) skip = s;
        if (skip < 0) continue;
        Ranks r;
        int64_t m;
        uint8_t *const t = rk_take(in, n, w, skip, swap, order, &r, &m, &cost);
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
