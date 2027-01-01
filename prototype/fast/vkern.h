// The samples of a video, 32 lines at once.
//
// A band is 32 lines of a plane, or 16 of each of two planes with half as many rows. Each line is 4 samples behind the one above it, so that all neighbors are there that a prediction needs, and a processor
// can work on a sample of every line at the same time. A step takes one sample of each line, a block is 16 steps. Which samples of a block are in the stream is known before; the others are given.
// The errors nearby say which distribution a sample has: a sum of them, 8 levels for each doubling. The distributions of a plane have one shape, in 64 straight pieces, and are stretched by up to 112 steps.
// The stream is rANS with a state of 32 bits for each line, odds of 15 bits, and words of 16 bits that all share. Where there is little to code, so many states cost too much: then the lines take turns
// with 8 of them or with a single one, in the order of the words. After each turn come the words for the states, and then the values that are sent as they are.
// Weights and widths may also depend on the place of a sample within a small period of columns and lines (see VPlaces in vid.h). Then each step has weights of its own, at[], and widths that are moved, move[].
// vk_block_plain() says what is to come out. The others do the same with AVX-512, with AVX2, or without either.
#pragma once
#include <stdint.h>
#include <string.h>
#if !defined(VK_PLAIN) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512VBMI__) && defined(__AVX512VBMI2__) && defined(__AVX512VNNI__)
#define VK_WIDE 1
#include <immintrin.h>
#else
#define VK_WIDE 0
#endif
#if !VK_WIDE && !defined(VK_PLAIN) && defined(__AVX2__)
#define VK_TWICE 1                                       // twice as many vectors of 256 bits
#include <immintrin.h>
#else
#define VK_TWICE 0
#endif

enum { VK_LANES = 32, VK_STEPS = 16, VK_PAIRS = 10, VK_MORE = 8, VK_SLOTS = VK_PAIRS + 1 + VK_MORE, VK_SHAPES = 8, VK_IDS = 112, VK_ERR = 1023, VK_HIST = 48, VK_WL = 144 };
// Words of 16 bits stand in the order that packing two vectors of 32 bits makes
static const uint8_t VK_LANE[VK_LANES] = {0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23, 8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31};
// The samples nearby, two by two: each is `back` steps old, `up` lines above; then which weights go with the one of that step and the one before it. All blocks have these
static const int8_t VK_AT[VK_PAIRS][4] = {{12, 3, 13, 19}, {10, 2, 11, 18}, {8, 2, 6, 9}, {6, 2, 12, 10}, {7, 1, 14, 17}, {5, 1, 4, 7}, {3, 1, 5, 3}, {3, 0, 2, 16}, {1, 1, 15, 8}, {1, 0, 0, 1}};

typedef struct { int16_t c0[64] __attribute__((aligned(64))); uint16_t c1[64]; float q0[32], q1[32]; int low, high; int16_t at[4098], far0[640]; uint16_t far1[640];
#if VK_TWICE
    uint8_t up[2][2][32] __attribute__((aligned(32))), rise[2][2][32], z0[2][2][32], z1[2][2][32];      // by low and high bytes: half of c0 and of c1; where the pieces of the guess begin, and how they rise
#endif
} VkShape;
// Pieces: where they begin and how they rise; a guess at the inverse; what lies beyond them. For one sample after the other: another guess, by 8 odds each, and the pieces with others on both sides that don't rise
typedef struct { uint8_t a1, a2, r0, c, d, r1, g, r2, k; } VkCare;       // weights of the errors nearby: own line, running sum of it; the line above at the same place, beside it, running; two above; the frame before
typedef struct {                                         // what is the same for a band
    uint8_t id[128] __attribute__((aligned(64)));        // of each level: how narrow its distribution is
    const VkShape *shape; VkCare care; int top, ff, two;  // two: there are lines of two planes in this band
    int states;                                          // 32, 8 or 1
    int more; int8_t with[VK_MORE][2];                   // further pairs of samples, for those planes that take them: how many steps back, and how many lines up
    int places;                                          // weights and widths go by the place
    int32_t delta[128], inv[128];                        // vk_delta() of these and its inverse, times 2^24; with places those of each width
#if VK_TWICE
    uint8_t ids[8][32] __attribute__((aligned(32)));     // each 16 of id[] twice, less (by xor) the 16 before them
#endif
} VkPlane;
typedef struct {                                         // what a block takes
    int32_t base[VK_STEPS][VK_LANES] __attribute__((aligned(64)));       // all of the prediction but the samples nearby, by lanes
    uint16_t near[VK_STEPS][VK_LANES];                   // the errors of the frame before and of lines above the band, by words; and 4
    uint32_t coded[VK_STEPS], left[VK_STEPS], right[VK_STEPS];           // words that are in the stream; that are left or right of the picture. Others are given by their base
    uint16_t lead[VK_STEPS][2][3];                       // what the first line of a plane takes from the one above left of the picture: sample, error, running sum
    const uint32_t *w[4];                                // weights of 8 lanes each: that of pair p for the first one at w[p * VK_WL - s / 4]. After them, if there are two planes, that for the error of the first one, and then those of the further pairs
    int full;                                            // all of them are coded
    const int32_t *at[2];                                // with places, for lanes 0 to 15 and the others: where the weights of each step are, in place of the - s / 4 above
    const uint16_t (*move)[VK_LANES];                    // and what comes to the widths of its lanes, by words, more than VK_NO_MOVE. They stop at the first and at the last one
} VkIn;
enum { VK_NO_MOVE = 1040 };                              // what makes a width, times 16, the upper half of the float that vk_delta() is
static inline int vk_within(int id) { return id < 0 ? 0 : id < VK_IDS ? id : VK_IDS - 1; }
typedef struct { uint16_t v[VK_STEPS][VK_LANES] __attribute__((aligned(64))), r[VK_STEPS][VK_LANES]; int16_t e[VK_STEPS][VK_LANES]; } VkOut;      // by words
typedef struct {                                         // what goes on from block to block
    uint16_t xh[VK_LANES] __attribute__((aligned(64))), xl[VK_LANES];
    uint16_t a[4][VK_LANES], r[VK_LANES], d1[2][VK_LANES], d2[4][VK_LANES]; int16_t e[4][VK_LANES];
    uint32_t pair[VK_HIST][40] __attribute__((aligned(64)));             // a sample and the one before it (the lower half), of all lanes; 3 zeros before those of each plane
    int pos; const uint8_t *in;
} VkWave;
static void vk_start(VkWave *w) { memset(w->a, 0, sizeof w->a); memset(w->r, 0, sizeof w->r); memset(w->d1, 0, sizeof w->d1); memset(w->d2, 0, sizeof w->d2); memset(w->e, 0, sizeof w->e); memset(w->pair, 0, sizeof w->pair); w->pos = 16; }
static inline void vk_next(VkWave *w) { if ((w->pos += VK_STEPS) == VK_HIST) memcpy(w->pair, w->pair[VK_HIST - 16], 16 * sizeof *w->pair), w->pos = 16; }

static inline int vk_delta(int id) { return (8 + (id & 7)) << (id >> 3); }       // from a value to the next, in 65536ths of the shape's width
static inline int vk_odds(const VkShape *s, int64_t y, int delta) {      // odds of being below, y: 256 values from the prediction
    int64_t z = (y * delta) >> 8; z = z < -32768 ? -32768 : z > 32767 ? 32767 : z;
    const int i = (int)(z >> 10) & 63; return s->c0[i] + (int)((uint32_t)s->c1[i] * (uint32_t)(z & 1023) >> 10);
}
static inline uint32_t vk_level(uint32_t s) { const int l = 31 - __builtin_clz(s); return ((uint32_t)l * 8 + (s << 3 >> l & 7) + 1016) & 127; }        // as the bits of a float
static int vk_find(const VkShape *s, int P, int delta, int u, int *lo, int *f) {        // the value whose odds hold u
    int v = (P + 128) >> 8, i = 0;
    for (int by = 32; by; by >>= 1) if (s->c0[(i + by) ^ 32] <= u) i += by;             // the piece, from the lowest one on
    v += (int)((((int64_t)(i - 32) * 1024 + (s->c1[i ^ 32] ? (u - s->c0[i ^ 32]) * 1024 / s->c1[i ^ 32] : 0)) * 256 / delta) >> 8);
    int a = vk_odds(s, (int64_t)v * 256 - P - 128, delta), b = vk_odds(s, (int64_t)v * 256 - P + 128, delta);
    while (b <= u) v++, a = b, b = vk_odds(s, (int64_t)v * 256 - P + 128, delta);
    while (a > u) v--, b = a, a = vk_odds(s, (int64_t)v * 256 - P - 128, delta);
    *lo = a; *f = b - a;
    return v;
}
// The same from a guess, which is right or one too low but for a few. Which of the two is not asked with a branch, since half of these would go wrong
static inline __attribute__((always_inline)) int vk_quick(const VkShape *s, int P, int delta, int inv, int u, int *lo, int *f) {
    const int i = u >> 3, z = s->at[i] + ((s->at[i + 1] - s->at[i]) * (u & 7) >> 3), t = P + (int)((int64_t)z * inv >> 16), z0 = ((t & -256) - P - 128) * delta >> 8, z1 = z0 + delta, z2 = z1 + delta;
    #define VK_FAR(z) (s->far0[((z) >> 10) + 320] + (int)((unsigned)s->far1[((z) >> 10) + 320] * (unsigned)((z) & 1023) >> 10))
    const int a = VK_FAR(z0), m = VK_FAR(z1), b = VK_FAR(z2), up = -(m <= u), l = a ^ ((a ^ m) & up), h = m ^ ((m ^ b) & up);
    if (__builtin_expect(l > u || h <= u, 0)) return vk_find(s, P, delta, u, lo, f);
    *lo = l; *f = h - l;
    return (t >> 8) - up;
}
static inline uint32_t vk_word(const uint8_t **in) { uint16_t w; memcpy(&w, *in, 2); *in += 2; return w; }

// Half of each shape: odds of being between 0 and i / 32 of its reach. They are Student's distribution with 1.2, 2, 3, 4, 6, 10 and 20 degrees of freedom, and the normal one (scripts/make_shapes.py)
static const uint16_t VK_HALF[VK_SHAPES][33] = {
    {0, 7003, 10751, 12588, 13595, 14211, 14621, 14909, 15122, 15286, 15414, 15518, 15603, 15674, 15734, 15785, 15829, 15868, 15902, 15932, 15959, 15983, 16005, 16025, 16042, 16059, 16074, 16087, 16100, 16112, 16123, 16133, 16142},
    {0, 5461, 9459, 11921, 13377, 14260, 14820, 15190, 15447, 15630, 15765, 15867, 15947, 16009, 16059, 16100, 16133, 16161, 16185, 16205, 16222, 16237, 16250, 16261, 16271, 16280, 16288, 16294, 16301, 16306, 16311, 16316, 16320},
    {0, 4381, 8066, 10773, 12606, 13804, 14583, 15096, 15440, 15676, 15842, 15961, 16049, 16114, 16164, 16202, 16232, 16256, 16276, 16291, 16304, 16314, 16323, 16331, 16337, 16342, 16347, 16351, 16354, 16357, 16360, 16362, 16364},
    {0, 3764, 7113, 9805, 11806, 13219, 14188, 14845, 15290, 15595, 15805, 15952, 16057, 16133, 16189, 16230, 16261, 16285, 16304, 16318, 16329, 16339, 16346, 16352, 16357, 16360, 16364, 16367, 16369, 16371, 16372, 16374, 16375},
    {0, 3098, 5982, 8493, 10553, 12160, 13365, 14243, 14870, 15312, 15622, 15839, 15991, 16098, 16174, 16229, 16268, 16296, 16317, 16333, 16344, 16353, 16360, 16365, 16369, 16372, 16374, 16376, 16377, 16379, 16380, 16380, 16381},
    {0, 2570, 5028, 7277, 9250, 10916, 12273, 13345, 14169, 14787, 15243, 15574, 15811, 15979, 16098, 16182, 16241, 16283, 16312, 16332, 16347, 16357, 16364, 16370, 16374, 16376, 16378, 16380, 16381, 16382, 16382, 16383, 16383},
    {0, 2207, 4348, 6361, 8197, 9825, 11227, 12403, 13363, 14129, 14727, 15183, 15525, 15777, 15959, 16089, 16181, 16245, 16290, 16320, 16341, 16355, 16364, 16370, 16375, 16378, 16380, 16381, 16382, 16382, 16383, 16383, 16383},
    {0, 2034, 4019, 5910, 7668, 9262, 10674, 11893, 12921, 13767, 14447, 14980, 15387, 15691, 15913, 16070, 16180, 16254, 16302, 16334, 16354, 16366, 16373, 16378, 16380, 16381, 16382, 16383, 16383, 16383, 16383, 16383, 16383},
};
#if VK_TWICE
static void vk_bytes(uint8_t (*t)[2][32], int i, uint16_t v) { for (int b = 0; b < 2; b++) t[b][i >> 4][i & 15] = t[b][i >> 4][(i & 15) + 16] = (uint8_t)(v >> 8 * b); }
static uint8_t VK_FILL[256][16] __attribute__((aligned(16)));                      // the next words, to the lanes whose bit is set
static void vk_fill(void);
#endif
static void vk_shape(VkShape *s, int which) {
#if VK_TWICE
    vk_fill();
#endif
    const uint16_t *const g = VK_HALF[which];
    for (int i = 0; i < 32; i++) {
        s->c0[i] = (int16_t)(16384 + g[i]); s->c1[i] = (uint16_t)(g[i + 1] - g[i]);
        s->c0[63 - i] = (int16_t)(16384 - g[i + 1]); s->c1[63 - i] = s->c1[i];
    }
    s->low = s->c0[32]; s->high = s->c0[31] + (int)((uint32_t)s->c1[31] * 1023 >> 10);
    // Where the lower half of the odds comes from, in 65536ths of the width and times 256: two straight pieces for each doubling. It is only a guess, which the odds themselves have to confirm
    for (int i = 0; i < 32; i++) {
        const int k = (i - 30) & 31, l = k >> 1, from = !i ? 0 : k & 1 ? 3 << l >> 1 : 1 << l, to = !i ? 2 : k & 1 ? (2 << l) - 1 : (3 << l >> 1) - 1;       // i: the lowest bits of a float's exponent and the first of its fraction
        double z[3]; const double at[3] = {from, (from + to) * 0.5, to < from ? from : to};
        for (int j = 0; j < 3; j++) {
            const double u = at[j] + 0.5 < s->low ? s->low : at[j] + 0.5; int q = 32;
            while (q < 63 && s->c0[q + 1] <= u) q++;
            z[j] = (q - 64) * 1024.0 + (s->c1[q] ? (u - s->c0[q]) * 1024 / s->c1[q] : 0);
        }
        const double rise = at[2] > at[0] ? (z[2] - z[0]) / (at[2] - at[0]) : 0, off = (z[1] - (z[0] + z[2]) / 2) / 2;
        s->q1[i] = (float)(rise * 256); s->q0[i] = (float)((z[0] - rise * at[0] + off) * 256);
#if VK_TWICE
        const int len = k & 1 ? 1 << l >> 1 : l ? 1 << l >> 1 : 1; double a = (i ? z[0] : z[0] + rise * 2) + off, b = rise * len; a = a < -32767 ? -32767 : a > 0 ? 0 : a; b = b < 0 ? 0 : b > 32767 ? 32767 : b;
        vk_bytes(s->z0, i, (uint16_t)(int)a); vk_bytes(s->z1, i, (uint16_t)(int)b); vk_bytes(s->up, i, (uint16_t)(s->c0[i] - 16384)); vk_bytes(s->rise, i, s->c1[i]);
#endif
    }
#if VK_TWICE
    for (int b = 0; b < 2; b++) for (int i = 0; i < 32; i++) s->up[b][1][i] ^= s->up[b][0][i], s->rise[b][1][i] ^= s->rise[b][0][i], s->z0[b][1][i] ^= s->z0[b][0][i], s->z1[b][1][i] ^= s->z1[b][0][i];
#endif
    for (int i = 0; i < 640; i++) { const int z = i - 320; s->far0[i] = (int16_t)(z < -32 ? s->low : z > 31 ? s->high : s->c0[z & 63]); s->far1[i] = z < -32 || z > 31 ? 0 : s->c1[z & 63]; }
    for (int i = 0, q = -32; i < 4098; i++) {
        const int u = 8 * i < s->low ? s->low : 8 * i > s->high ? s->high : 8 * i;
        while (q < 31 && s->c0[(q + 1) & 63] <= u) q++;
        const int z = q * 1024 + (s->c1[q & 63] ? (u - s->c0[q & 63]) * 1024 / s->c1[q & 63] : 0); s->at[i] = (int16_t)(z > 32767 ? 32767 : z);
    }
}

static __attribute__((noinline)) void vk_block_plain(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) {
    const VkShape *const sh = p->shape; const VkCare c = p->care; const int half = 1 << (8 - p->ff) >> 1, down = 8 - p->ff, two = p->two;
    #define VK_COL(l) (3 + (l) + (two && (l) >= 16 ? 3 : 0))
    for (int s = 0; s < VK_STEPS; s++) {
        uint32_t (*const now)[40] = w->pair + w->pos + s; const uint16_t (*const a)[VK_LANES] = (const uint16_t (*)[VK_LANES])w->a;
        int32_t P[VK_LANES]; uint16_t v[VK_LANES], e[VK_LANES], ab[VK_LANES], r[VK_LANES]; uint32_t raw = 0; const int many = p->states;
        uint8_t at[VK_LANES]; for (int j = 0; j < VK_LANES; j++) at[VK_LANE[j]] = (uint8_t)j;
        for (int l = 0; l < VK_LANES; l++) {
            uint32_t sum = (uint32_t)in->base[s][l];
            for (int i = 0; i < VK_PAIRS + p->more; i++) {
                const int8_t *const at = i < VK_PAIRS ? VK_AT[i] : p->with[i - VK_PAIRS];
                const uint32_t q = now[-at[0]][VK_COL(l) - at[1]], g = in->w[l >> 3][(i + (i >= VK_PAIRS)) * VK_WL + (p->places ? in->at[l >> 4][s] : -(s >> 2)) + (l & 7)];
                sum += (uint32_t)((int16_t)q * (int16_t)g) + (uint32_t)((int16_t)(q >> 16) * (int16_t)(g >> 16));
            }
            if (two && l >= 16) sum += (uint32_t)((int32_t)((uint32_t)((int16_t)in->w[l >> 3][VK_PAIRS * VK_WL + (p->places ? in->at[1][s] : -(s >> 2)) + (l & 7)] * w->e[s & 3][at[l - 16]]) + (1u << p->ff >> 1)) >> p->ff);
            const int32_t q = (int32_t)sum; P[l] = q < 0 ? 0 : q > p->top << 8 ? p->top << 8 : q;
        }
        for (int j = 0; j < VK_LANES; j++) {
            const int l = VK_LANE[j], first = l == 0 || (two && l == 16), up = first ? 0 : at[l - 1], p1 = P[l];
            if (!(in->coded[s] >> j & 1)) {
                const uint16_t *const lead = in->lead[s][l > 0];
                const int is = in->left[s] >> j & 1 ? 1 : in->right[s] >> j & 1 ? 2 : 0;
                v[j] = is == 1 ? first ? lead[0] : (uint16_t)(now[-1][VK_COL(l) - 1] >> 16) : is == 2 ? (uint16_t)(now[-1][VK_COL(l)] >> 16) : (uint16_t)(p1 >> 8);
                ab[j] = is == 1 ? first ? lead[1] : a[(s - 1) & 3][up] : is == 2 ? a[(s - 1) & 3][j] : 0;
                r[j] = is == 1 ? first ? lead[2] : w->r[up] : is == 2 ? w->r[j] : 0;
                e[j] = 0;
                goto next;
            }
            uint32_t S = in->near[s][j];
            S += (uint32_t)(c.a1 * a[(s - 1) & 3][j] + c.a2 * a[(s - 2) & 3][j] + c.r0 * w->r[j]);
            if (!first) S += w->d1[s & 1][up];
            if (l >= 2 && !(two && l >= 16 && l < 18)) S += w->d2[s & 3][at[l - 2]];
            const int delta = vk_delta(vk_within(p->id[vk_level(S < 65535 ? S : 65535)] + (p->places ? in->move[s][j] - VK_NO_MOVE : 0)));
            const int own = j & (many - 1); const uint32_t x = (uint32_t)w->xh[own] << 16 | w->xl[own]; const int u = (int)(x & 32767); int lo, f, val = 0;
            if (u < sh->low) lo = 0, f = sh->low, raw |= 1u << j;
            else if (u >= sh->high) lo = sh->high, f = 32768 - sh->high, raw |= 1u << j;
            else val = vk_find(sh, p1, delta, u, &lo, &f);
            const uint32_t y = (uint32_t)f * (x >> 15) + (uint32_t)(u - lo);
            w->xh[own] = (uint16_t)(y >> 16); w->xl[own] = (uint16_t)y; v[j] = (uint16_t)(val & p->top);
        next:
            if ((j + 1) % many) continue;                // the end of a turn
            for (int i = j + 1 - many; i <= j; i++) if (in->coded[s] >> i & 1 && !w->xh[i & (many - 1)]) w->xh[i & (many - 1)] = w->xl[i & (many - 1)], w->xl[i & (many - 1)] = (uint16_t)vk_word(&w->in);
            for (int i = j + 1 - many; i <= j; i++) if (raw >> i & 1) v[i] = (uint16_t)(vk_word(&w->in) & (uint32_t)p->top);
        }
        for (int j = 0; j < VK_LANES; j++) if (in->coded[s] >> j & 1) {
            const int d = (int16_t)((v[j] << p->ff) + ((half - P[VK_LANE[j]]) >> down)), b = abs(d) < VK_ERR ? abs(d) : VK_ERR;
            e[j] = (uint16_t)d; ab[j] = (uint16_t)b; r[j] = (uint16_t)(w->r[j] - (w->r[j] >> 2) + b);
        }
        for (int j = 0; j < VK_LANES; j++) {
            const int l = VK_LANE[j];
            // what this step means for the next line, two steps from now, and for the one after it, four from now
            const uint32_t d1 = (uint32_t)(c.r1 * r[j] + c.d * (a[(s - 1) & 3][j] + a[(s - 3) & 3][j]) + c.c * a[(s - 2) & 3][j]), d2 = (uint32_t)(c.r2 * r[j] + c.g * a[s & 3][j]);
            w->d1[s & 1][j] = (uint16_t)(d1 < 65535 ? d1 : 65535); w->d2[s & 3][j] = (uint16_t)(d2 < 65535 ? d2 : 65535);
            now[0][VK_COL(l)] = (uint32_t)v[j] << 16 | now[-1][VK_COL(l)] >> 16;
        }
        memcpy(w->a[s & 3], ab, sizeof ab); memcpy(w->r, r, sizeof r); memcpy(w->e[s & 3], e, sizeof e);
        memcpy(out->v[s], v, sizeof v); memcpy(out->r[s], r, sizeof r); memcpy(out->e[s], e, sizeof e);
    }
    vk_next(w);
}

// The same in less time, for machines without those vectors
static void vk_plane(VkPlane *p) {
    for (int i = 0; i < 128; i++) p->delta[i] = vk_delta(p->places ? vk_within(i) : p->id[i]), p->inv[i] = (1 << 24) / p->delta[i];
#if VK_TWICE
    for (int i = 0; i < 128; i++) p->ids[i >> 4][i & 15] = p->ids[i >> 4][(i & 15) + 16] = (uint8_t)(p->id[i] ^ (i > 15 ? p->id[i - 16] : 0));
#endif
}
#ifdef __AVX2__
#include <immintrin.h>
#ifdef __AVXVNNI__
#define VK_DOT(s, a, b) _mm256_dpwssd_avx_epi32(s, a, b)
#else
#define VK_DOT(s, a, b) _mm256_add_epi32(s, _mm256_madd_epi16(a, b))
#endif
static inline void vk_dot(int32_t *P, const uint32_t *q, const uint32_t *w) { _mm256_storeu_si256((__m256i *)P, VK_DOT(_mm256_loadu_si256((const __m256i *)P), _mm256_loadu_si256((const __m256i *)q), _mm256_loadu_si256((const __m256i *)w))); }
#else
static inline void vk_dot(int32_t *P, const uint32_t *q, const uint32_t *w) { for (int l = 0; l < 8; l++) P[l] = (int32_t)((uint32_t)P[l] + (uint32_t)((int16_t)q[l] * (int16_t)w[l]) + (uint32_t)((int16_t)(q[l] >> 16) * (int16_t)(w[l] >> 16))); }
#endif
static __attribute__((noinline)) void vk_block_any(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) {
    static const uint8_t AT[34] = {32, 32, 0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31};      // the word of lane l at l + 2
    const VkShape *const sh = p->shape; const VkCare c = p->care; const int ff = p->ff, half = 1 << (8 - ff) >> 1, down = 8 - ff, two = p->two, most = p->top << 8, low = sh->low, high = sh->high, bo = two ? 22 : 19;
    uint32_t x[VK_LANES]; for (int j = 0; j < VK_LANES; j++) x[j] = (uint32_t)w->xh[j] << 16 | w->xl[j];
    const uint8_t *src = w->in; const int own = p->states - 1;
    for (int s = 0; s < VK_STEPS; s++) {
        uint32_t (*const now)[40] = w->pair + w->pos + s; const uint16_t *const a1 = w->a[(s - 1) & 3], *const a2 = w->a[(s - 2) & 3], *const a3 = w->a[(s - 3) & 3]; const uint32_t coded = in->full ? ~0u : in->coded[s];
        int32_t P[VK_LANES], S[VK_LANES]; uint16_t v[VK_LANES], ab[VK_LANES], r[VK_LANES], d1[VK_LANES + 1], d2[VK_LANES + 1]; int16_t e[VK_LANES]; uint32_t raw = 0;
        const int places = p->places, at[2] = {places ? in->at[0][s] : -(s >> 2), places ? in->at[1][s] : -(s >> 2)};
        memcpy(P, in->base[s], sizeof P);
        if (two) for (int l = 0; l < 16; l++) P[16 + l] = (int32_t)((uint32_t)P[16 + l] + (uint32_t)(((int16_t)in->w[2 + (l >> 3)][VK_PAIRS * VK_WL + at[1] + (l & 7)] * w->e[s & 3][AT[l + 2]] + (1 << ff >> 1)) >> ff));
        for (int i = 0; i < VK_PAIRS; i++) for (int g = 0; g < 4; g++) vk_dot(P + 8 * g, now[-VK_AT[i][0]] + (g < 2 ? 3 : bo) + 8 * (g & 1) - VK_AT[i][1], in->w[g] + i * VK_WL + at[g >> 1]);
        for (int i = 0; i < p->more; i++) for (int g = 0; g < 4; g++) vk_dot(P + 8 * g, now[-p->with[i][0]] + (g < 2 ? 3 : bo) + 8 * (g & 1) - p->with[i][1], in->w[g] + (VK_PAIRS + 1 + i) * VK_WL + at[g >> 1]);
        memcpy(d1, w->d1[s & 1], sizeof *w->d1); memcpy(d2, w->d2[s & 3], sizeof *w->d2); d1[32] = d2[32] = 0;
        for (int j = 0; j < VK_LANES; j++) S[j] = in->near[s][j] + c.a1 * a1[j] + c.a2 * a2[j] + c.r0 * w->r[j];
        for (int l = 0; l < VK_LANES; l++) { const int j = AT[l + 2], fresh = two ? l & 15 : l; S[j] += d1[fresh ? AT[l + 1] : 32] + d2[fresh > 1 ? AT[l] : 32]; }
        for (int j = 0; j < VK_LANES; j++) {
            const int l = VK_LANE[j]; const int32_t q = P[l] < 0 ? 0 : P[l] > most ? most : P[l];
            if (__builtin_expect(raw != 0, 0) && !(j & own)) for (; raw; raw &= raw - 1) v[__builtin_ctz(raw)] = (uint16_t)(vk_word(&src) & (uint32_t)p->top);
            if (__builtin_expect(!(coded >> j & 1), 0)) {
                const int first = two ? !(l & 15) : !l, k = 3 + l + (two && l >= 16 ? 3 : 0), up = AT[l + 1]; const uint16_t *const lead = in->lead[s][l > 0];
                if (in->left[s] >> j & 1) v[j] = first ? lead[0] : (uint16_t)(now[-1][k - 1] >> 16), ab[j] = first ? lead[1] : a1[up], r[j] = first ? lead[2] : w->r[up];
                else if (in->right[s] >> j & 1) v[j] = (uint16_t)(now[-1][k] >> 16), ab[j] = a1[j], r[j] = w->r[j];
                else v[j] = (uint16_t)(q >> 8), ab[j] = r[j] = 0;
                e[j] = 0;
                continue;
            }
            const uint32_t z = x[j & own]; int level = (int)vk_level((uint32_t)(S[j] < 65535 ? S[j] : 65535)), lo, f, n = 0; const int u = (int)(z & 32767); if (places) level = vk_within(p->id[level] + in->move[s][j] - VK_NO_MOVE);      // the width itself
            if (__builtin_expect(u < low || u >= high, 0)) { raw |= 1u << j; if (u < low) lo = 0, f = low; else lo = high, f = 32768 - high; }
            else n = vk_quick(sh, q, p->delta[level], p->inv[level], u, &lo, &f);
            uint32_t y = (uint32_t)f * (z >> 15) + (uint32_t)(u - lo); uint16_t more; memcpy(&more, src, 2);
            const uint32_t less = -(uint32_t)(y < 65536); y ^= (y ^ (y << 16 | more)) & less; src += less & 2;
            x[j & own] = y; v[j] = (uint16_t)(n & p->top); P[l] = q;
        }
        for (; raw; raw &= raw - 1) v[__builtin_ctz(raw)] = (uint16_t)(vk_word(&src) & (uint32_t)p->top);
        if (coded == ~0u) for (int j = 0; j < VK_LANES; j++) { const int d = (int16_t)((v[j] << ff) + ((half - P[VK_LANE[j]]) >> down)), b = d < 0 ? -d : d, m = b < VK_ERR ? b : VK_ERR; e[j] = (int16_t)d; ab[j] = (uint16_t)m; r[j] = (uint16_t)(w->r[j] - (w->r[j] >> 2) + m); }
        else for (uint32_t z = coded; z; z &= z - 1) { const int j = __builtin_ctz(z), d = (int16_t)((v[j] << ff) + ((half - P[VK_LANE[j]]) >> down)), b = d < 0 ? -d : d, m = b < VK_ERR ? b : VK_ERR; e[j] = (int16_t)d; ab[j] = (uint16_t)m; r[j] = (uint16_t)(w->r[j] - (w->r[j] >> 2) + m); }
        // what this step means for the next line, two steps from now, and for the one after it, four from now
        for (int j = 0; j < VK_LANES; j++) { const int m = c.r1 * r[j] + c.d * (a1[j] + a3[j]) + c.c * a2[j], n = c.r2 * r[j] + c.g * w->a[s & 3][j]; w->d1[s & 1][j] = (uint16_t)(m < 65535 ? m : 65535); w->d2[s & 3][j] = (uint16_t)(n < 65535 ? n : 65535); }
        for (int l = 0; l < VK_LANES; l++) { const int k = 3 + l + (two && l >= 16 ? 3 : 0); now[0][k] = (uint32_t)v[AT[l + 2]] << 16 | now[-1][k] >> 16; }
        memcpy(w->a[s & 3], ab, sizeof ab); memcpy(w->r, r, sizeof r); memcpy(w->e[s & 3], e, sizeof e);
        memcpy(out->v[s], v, sizeof v); memcpy(out->r[s], r, sizeof r); memcpy(out->e[s], e, sizeof e);
    }
    for (int j = 0; j < VK_LANES; j++) w->xh[j] = (uint16_t)(x[j] >> 16), w->xl[j] = (uint16_t)x[j];
    w->in = src;
    vk_next(w);
}

#if VK_WIDE || VK_TWICE
// Steps in which a value isn't where the guess says, or is sent as it is: they end as in the plain one
typedef struct { uint16_t v[VK_LANES], in[VK_LANES], f[VK_LANES]; int32_t P[VK_LANES]; int32_t D[VK_LANES]; uint16_t xh[VK_LANES], xl[VK_LANES]; } __attribute__((aligned(64))) VkRare;
static __attribute__((noinline)) const uint8_t *vk_rare(const VkShape *sh, VkRare *q, uint32_t coded, uint32_t bad, const uint8_t *in, int top) {
    uint32_t raw = 0;
    for (int j = 0; j < VK_LANES; j++) if (coded >> j & 1) {
        const uint32_t x = (uint32_t)q->xh[j] << 16 | q->xl[j]; const int u = (int)(x & 32767);
        if (bad >> j & 1) {
            int lo, f;
            if (u < sh->low) lo = 0, f = sh->low, raw |= 1u << j;
            else if (u >= sh->high) lo = sh->high, f = 32768 - sh->high, raw |= 1u << j;
            else q->v[j] = (uint16_t)vk_find(sh, q->P[VK_LANE[j]], q->D[VK_LANE[j]], u, &lo, &f);
            q->in[j] = (uint16_t)(u - lo); q->f[j] = (uint16_t)f;
        }
        const uint32_t y = (uint32_t)q->f[j] * (x >> 15) + q->in[j];
        q->xh[j] = (uint16_t)(y >> 16); q->xl[j] = (uint16_t)y;
    }
    for (int j = 0; j < VK_LANES; j++) if (coded >> j & 1 && !q->xh[j]) q->xh[j] = q->xl[j], q->xl[j] = (uint16_t)vk_word(&in);
    for (int j = 0; j < VK_LANES; j++) if (raw >> j & 1) q->v[j] = (uint16_t)vk_word(&in);
    for (int j = 0; j < VK_LANES; j++) q->v[j] &= (uint16_t)top;
    return in;
}
// The same for the turns of 8 lines or of single ones, whatever the guesses say
static __attribute__((noinline)) const uint8_t *vk_rare_turn(const VkShape *sh, const int32_t *P, const int32_t *D, uint16_t *xh, uint16_t *xl, uint32_t coded, uint16_t *v, const uint8_t *in) {
    uint32_t raw = 0;
    for (int j = 0; j < 8; j++) if (coded >> j & 1) {
        const uint32_t x = (uint32_t)xh[j] << 16 | xl[j]; const int u = (int)(x & 32767); int lo, f;
        if (u < sh->low) lo = 0, f = sh->low, raw |= 1u << j;
        else if (u >= sh->high) lo = sh->high, f = 32768 - sh->high, raw |= 1u << j;
        else v[j] = (uint16_t)vk_find(sh, P[j], D[j], u, &lo, &f);
        const uint32_t y = (uint32_t)f * (x >> 15) + (uint32_t)(u - lo);
        xh[j] = (uint16_t)(y >> 16); xl[j] = (uint16_t)y;
    }
    for (int j = 0; j < 8; j++) if (coded >> j & 1 && !xh[j]) xh[j] = xl[j], xl[j] = (uint16_t)vk_word(&in);
    for (int j = 0; j < 8; j++) if (raw >> j & 1) v[j] = (uint16_t)vk_word(&in);
    return in;
}
static inline __attribute__((always_inline)) const uint8_t *vk_single(const VkPlane *p, const int32_t *P, const uint16_t *level, uint32_t coded, uint16_t *xh, uint16_t *xl, uint16_t *v, const uint8_t *src) {
    const VkShape *const sh = p->shape; uint32_t x = (uint32_t)*xh << 16 | *xl;
    for (; coded; coded &= coded - 1) {
        const int j = __builtin_ctz(coded), l = level[j] & 127, u = (int)(x & 32767), raw = u < sh->low || u >= sh->high; int lo, f, n = 0; uint16_t more;
        if (__builtin_expect(raw, 0)) { if (u < sh->low) lo = 0, f = sh->low; else lo = sh->high, f = 32768 - sh->high; }
        else n = vk_quick(sh, P[VK_LANE[j]], p->delta[l], p->inv[l], u, &lo, &f);
        x = (uint32_t)f * (x >> 15) + (uint32_t)(u - lo); memcpy(&more, src, 2);
        const uint32_t less = -(uint32_t)(x < 65536); x ^= (x ^ (x << 16 | more)) & less; src += less & 2;
        if (__builtin_expect(raw, 0)) n = (int)vk_word(&src);
        v[j] = (uint16_t)n;
    }
    *xh = (uint16_t)(x >> 16); *xl = (uint16_t)x;
    return src;
}
// With places those with one state aren't here: only frames with little in the stream have that
#define VK_VARIANTS \
    VK_KIND(vk_part_one, 0, 0, 32, 0) VK_KIND(vk_wide_one, 1, 0, 32, 0) VK_KIND(vk_part_two, 0, 1, 32, 0) VK_KIND(vk_wide_two, 1, 1, 32, 0) \
    VK_KIND(vk_part_one8, 0, 0, 8, 0) VK_KIND(vk_wide_one8, 1, 0, 8, 0) VK_KIND(vk_part_two8, 0, 1, 8, 0) VK_KIND(vk_wide_two8, 1, 1, 8, 0) \
    VK_KIND(vk_part_one1, 0, 0, 1, 0) VK_KIND(vk_wide_one1, 1, 0, 1, 0) VK_KIND(vk_part_two1, 0, 1, 1, 0) VK_KIND(vk_wide_two1, 1, 1, 1, 0) \
    VK_KIND(vk_part_onep, 0, 0, 32, 1) VK_KIND(vk_wide_onep, 1, 0, 32, 1) VK_KIND(vk_part_twop, 0, 1, 32, 1) VK_KIND(vk_wide_twop, 1, 1, 32, 1) \
    VK_KIND(vk_part_onep8, 0, 0, 8, 1) VK_KIND(vk_wide_onep8, 1, 0, 8, 1) VK_KIND(vk_part_twop8, 0, 1, 8, 1) VK_KIND(vk_wide_twop8, 1, 1, 8, 1) \
static void vk_block(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) { \
    static void (*const KIND[6][4])(const VkPlane *, const VkIn *, VkWave *, VkOut *) = {{vk_part_one, vk_wide_one, vk_part_two, vk_wide_two}, {vk_part_one8, vk_wide_one8, vk_part_two8, vk_wide_two8}, {vk_part_one1, vk_wide_one1, vk_part_two1, vk_wide_two1}, {vk_part_onep, vk_wide_onep, vk_part_twop, vk_wide_twop}, {vk_part_onep8, vk_wide_onep8, vk_part_twop8, vk_wide_twop8}, {vk_block_any, vk_block_any, vk_block_any, vk_block_any}}; \
    KIND[p->places ? p->states == 32 ? 3 : p->states == 8 ? 4 : 5 : p->states == 32 ? 0 : p->states == 8 ? 1 : 2][2 * !!p->two + !!in->full](p, in, w, out); \
}
#endif
#if VK_WIDE
#define VKI __m512i
#define VK_LOAD(p) _mm512_load_si512((const void *)(p))
#define VK_LOADU(p) _mm512_loadu_si512((const void *)(p))
#define VK_STORE(p, x) _mm512_store_si512((void *)(p), x)
#define VK_LANES1(F) F(0), F(1), F(2), F(3), F(4), F(5), F(6), F(7), F(8), F(9), F(10), F(11), F(12), F(13), F(14), F(15), F(16), F(17), F(18), F(19), F(20), F(21), F(22), F(23), F(24), F(25), F(26), F(27), F(28), F(29), F(30), F(31)
#define VK_ODDS(z) _mm512_add_epi16(_mm512_permutex2var_epi16(c0, _mm512_srli_epi16(z, 10), c0b), _mm512_mulhi_epu16(_mm512_permutex2var_epi16(c1, _mm512_srli_epi16(z, 10), c1b), _mm512_slli_epi16(z, 6)))
static inline __attribute__((always_inline)) const uint8_t *vk_eight(const VkShape *sh, __m512 q0, __m512 q0b, __m512 q1, __m512 q1b, __m512i c0, __m512i c0b, __m512i c1, __m512i c1b, __m256i P, __m256i D, __m256 R, __mmask8 coded, __m128i *xh, __m128i *xl, __m128i *v, const uint8_t *src) {
    const __m128i low15 = _mm_set1_epi16(32767), none = _mm_setzero_si128(), one = _mm_set1_epi16(1), u = _mm_and_si128(*xl, low15), um = _mm_min_epu16(u, _mm_xor_si128(u, low15));
    const __m256 g = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(um)); const __m512i i = _mm512_castsi256_si512(_mm256_srli_epi32(_mm256_castps_si256(g), 22));
    const __m256 a = _mm256_fmadd_ps(g, _mm512_castps512_ps256(_mm512_permutex2var_ps(q1, i, q1b)), _mm512_castps512_ps256(_mm512_permutex2var_ps(q0, i, q0b)));
    const __m256 z = _mm256_castsi256_ps(_mm256_ternarylogic_epi32(_mm256_castps_si256(a), _mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 17), _mm256_set1_epi32((int)0x80000000), 0x78));
    const __m256i t = _mm256_add_epi32(P, _mm256_cvtps_epi32(_mm256_mul_ps(z, R)));
    const __m256i e0 = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(_mm256_sub_epi32(_mm256_and_si256(t, _mm256_set1_epi32(-256)), P), _mm256_set1_epi32(128)), D), 8), e1 = _mm256_add_epi32(e0, D), e2 = _mm256_add_epi32(e1, D);
    const __m512i e = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtsepi32_epi16(_mm512_inserti64x4(_mm512_castsi256_si512(e0), e1, 1))), _mm256_castsi128_si256(_mm256_cvtsepi32_epi16(e2)), 1), o = _mm512_sub_epi16(_mm512_broadcast_i32x4(u), VK_ODDS(e));
    const __m128i g0 = _mm512_castsi512_si128(o), g1 = _mm256_extracti128_si256(_mm512_castsi512_si256(o), 1), g2 = _mm512_extracti32x4_epi32(o, 2);
    const __m128i in = _mm_min_epu16(_mm_min_epu16(g0, g2), g1), f = _mm_sub_epi16(in, _mm_max_epu16(_mm_max_epu16(g0, g2), g1));
    *v = _mm_add_epi16(_mm256_cvtepi32_epi16(_mm256_srai_epi32(t, 8)), _mm_add_epi16(_mm_srai_epi16(g1, 15), one));
    if (__builtin_expect((_mm_movepi16_mask(_mm_ternarylogic_epi64(g0, g2, none, 0xF3)) & coded) != 0, 0)) {
        int32_t p[8], d[8]; uint16_t h[8], l[8], n[8];
        _mm256_storeu_si256((__m256i *)p, P); _mm256_storeu_si256((__m256i *)d, D); _mm_storeu_si128((__m128i *)h, *xh); _mm_storeu_si128((__m128i *)l, *xl); _mm_storeu_si128((__m128i *)n, *v);
        src = vk_rare_turn(sh, p, d, h, l, coded, n, src);
        *xh = _mm_loadu_si128((const __m128i *)h); *xl = _mm_loadu_si128((const __m128i *)l); *v = _mm_loadu_si128((const __m128i *)n);
        return src;
    }
    const __m128i f2 = _mm_add_epi16(f, f), ph = _mm_mulhi_epu16(*xh, f2), more = _mm_add_epi16(in, _mm_and_si128(f, _mm_srai_epi16(*xl, 15))), nl = _mm_add_epi16(_mm_mullo_epi16(*xh, f2), more), nh = _mm_mask_add_epi16(ph, _mm_cmplt_epu16_mask(nl, more), ph, one);
    const __mmask8 less = _mm_mask_cmpeq_epi16_mask(coded, nh, none);
    *xh = _mm_mask_mov_epi16(_mm_mask_mov_epi16(*xh, coded, nh), less, nl); *xl = _mm_mask_expand_epi16(_mm_mask_mov_epi16(*xl, coded, nl), less, _mm_loadu_si128((const __m128i *)src));
    return src + 2 * (unsigned)__builtin_popcount(less);
}
static inline __attribute__((always_inline)) void vk_block_wide_(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out, const int full, const int two, const int states, const int places) {
    const VkShape *const sh = p->shape; const VkCare c = p->care;
    const VKI zero = _mm512_setzero_si512(), ones = _mm512_set1_epi16(1), low15 = _mm512_set1_epi16(32767), most = _mm512_set1_epi32(p->top << 8), top = _mm512_set1_epi16((short)p->top), limit = _mm512_set1_epi16(VK_ERR);
    const VKI half = _mm512_set1_epi32(128), whole = _mm512_set1_epi32(-256), bias = _mm512_set1_epi16(VK_NO_MOVE), wide = _mm512_set1_epi16(VK_NO_MOVE + VK_IDS - 1), eh = _mm512_set1_epi32(1 << (8 - p->ff) >> 1), ff = _mm512_set1_epi16((short)p->ff); const __m128i down = _mm_cvtsi32_si128(8 - p->ff);
    const VKI T0 = VK_LOAD(p->id), T1 = VK_LOAD(p->id + 64), c0 = VK_LOADU(sh->c0), c0b = VK_LOADU(sh->c0 + 32), c1 = VK_LOADU(sh->c1), c1b = VK_LOADU(sh->c1 + 32);
    const __m512 q0 = _mm512_loadu_ps(sh->q0), q0b = _mm512_loadu_ps(sh->q0 + 16), q1 = _mm512_loadu_ps(sh->q1), q1b = _mm512_loadu_ps(sh->q1 + 16);
    const VKI wa = _mm512_set1_epi16((short)(c.a1 + c.r0)), wb = _mm512_set1_epi16(c.a2), w0 = _mm512_set1_epi16(c.r0), wc = _mm512_set1_epi16(c.c), wd = _mm512_set1_epi16(c.d), wr1 = _mm512_set1_epi16(c.r1), wg = _mm512_set1_epi16(c.g), wr2 = _mm512_set1_epi16(c.r2);
    #define VK_POS(l) ((l) < 0 ? 0 : ((l) & 3) + ((l) >> 2 & 3) * 8 + ((l) >> 4) * 4)
    #define VK_UP1(j) VK_POS(((j) >> 3) * 4 + ((j) & 3) + ((j) >> 2 & 1) * 16 - 1)
    #define VK_UP2(j) VK_POS(((j) >> 3) * 4 + ((j) & 3) + ((j) >> 2 & 1) * 16 - 2)
    static const uint16_t UP1[32] __attribute__((aligned(64))) = {VK_LANES1(VK_UP1)}, UP2[32] __attribute__((aligned(64))) = {VK_LANES1(VK_UP2)};
    const VKI up1 = VK_LOAD(UP1), up2 = VK_LOAD(UP2); const __mmask32 m1 = two ? ~0x11u : ~1u, m2 = two ? ~0x33u : ~3u;
    const VKI round = _mm512_set1_epi32(1 << p->ff >> 1); const __m128i shift = _mm_cvtsi32_si128(p->ff);
    VKI xh = VK_LOAD(w->xh), xl = VK_LOAD(w->xl), r = VK_LOAD(w->r); __m128i h8 = _mm512_castsi512_si128(xh), l8 = _mm512_castsi512_si128(xl); uint16_t one[2] = {w->xh[0], w->xl[0]}; VKI a[4], d1[2], d2[4], e[4]; const uint8_t *src = w->in;
    for (int i = 0; i < 4; i++) a[i] = VK_LOAD(w->a[i]), d2[i] = VK_LOAD(w->d2[i]), e[i] = VK_LOAD(w->e[i]);
    d1[0] = VK_LOAD(w->d1[0]); d1[1] = VK_LOAD(w->d1[1]);
    uint32_t (*now)[40] = w->pair + w->pos; const int bo = two ? 22 : 19, more = p->more;
    VKI ha = VK_LOADU(now[-1] + 3), hb = VK_LOADU(now[-1] + bo);
    const VKI sign = _mm512_set1_epi32((int)0x80000000), wa0 = _mm512_set1_epi16(c.a1);
    VKI own = _mm512_adds_epu16(_mm512_mullo_epi16(r, w0), _mm512_mullo_epi16(a[3], wa0));      // what a line's own errors say of its next sample
    for (int s4 = 0; s4 < VK_STEPS; s4 += 4) {
        const int q4 = s4 >> 2;
        #define VK_AT_(g) (places ? in->at[g][s] : -q4)
        #define VK_WEIGHT(i, g) (two ? _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(in->w[2 * (g)] + (i) * VK_WL + VK_AT_(g)))), _mm256_loadu_si256((const __m256i *)(in->w[2 * (g) + 1] + (i) * VK_WL + VK_AT_(g))), 1) : VK_LOADU(in->w[2 * (g)] + (i) * VK_WL + VK_AT_(g)))
        #define VK_MAC(sum, i, g, back, up) sum = _mm512_dpwssd_epi32(sum, VK_WEIGHT(i, g), VK_LOADU(now[s - (back)] + ((g) ? bo : 3) - (up)));
        #define VK_ALL { \
            /* a guess at the value */ \
            const VKI u = _mm512_and_si512(xl, low15), um = _mm512_min_epu16(u, _mm512_xor_si512(u, low15)); \
            const __m512 ga = _mm512_cvtepi32_ps(_mm512_unpacklo_epi16(um, zero)), gb = _mm512_cvtepi32_ps(_mm512_unpackhi_epi16(um, zero)); \
            const VKI ia = _mm512_srli_epi32(_mm512_castps_si512(ga), 22), ib = _mm512_srli_epi32(_mm512_castps_si512(gb), 22); \
            __m512 za = _mm512_fmadd_ps(ga, _mm512_permutex2var_ps(q1, ia, q1b), _mm512_permutex2var_ps(q0, ia, q0b)), zb = _mm512_fmadd_ps(gb, _mm512_permutex2var_ps(q1, ib, q1b), _mm512_permutex2var_ps(q0, ib, q0b)); \
            za = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(za), _mm512_slli_epi32(_mm512_unpacklo_epi16(u, zero), 17), sign, 0x78)); zb = _mm512_castsi512_ps(_mm512_ternarylogic_epi32(_mm512_castps_si512(zb), _mm512_slli_epi32(_mm512_unpackhi_epi16(u, zero), 17), sign, 0x78)); \
            const VKI ya = _mm512_cvtps_epi32(_mm512_mul_ps(za, _mm512_rcp14_ps(fa))), yb = _mm512_cvtps_epi32(_mm512_mul_ps(zb, _mm512_rcp14_ps(fb))); \
            const VKI ta = _mm512_add_epi32(pa, ya), tb = _mm512_add_epi32(pb, yb);      /* the value or the one below it, times 256 */ \
            /* the odds of three edges */ \
            const VKI ea0 = _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(_mm512_sub_epi32(_mm512_and_si512(ta, whole), pa), half), da), 8), eb0 = _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(_mm512_sub_epi32(_mm512_and_si512(tb, whole), pb), half), db), 8); \
            const VKI ea1 = _mm512_add_epi32(ea0, da), eb1 = _mm512_add_epi32(eb0, db), ea2 = _mm512_add_epi32(ea1, da), eb2 = _mm512_add_epi32(eb1, db); \
            const VKI z0 = _mm512_packs_epi32(ea0, eb0), z1 = _mm512_packs_epi32(ea1, eb1), z2 = _mm512_packs_epi32(ea2, eb2); \
            const VKI o0 = VK_ODDS(z0), o1 = VK_ODDS(z1), o2 = VK_ODDS(z2); \
            const VKI g0 = _mm512_sub_epi16(u, o0), g1 = _mm512_sub_epi16(u, o1), g2 = _mm512_sub_epi16(u, o2); \
            VKI in_ = _mm512_min_epu16(_mm512_min_epu16(g0, g2), g1), f = _mm512_sub_epi16(in_, _mm512_max_epu16(_mm512_max_epu16(g0, g2), g1)); \
            v = _mm512_add_epi16(_mm512_packs_epi32(_mm512_srai_epi32(ta, 8), _mm512_srai_epi32(tb, 8)), _mm512_add_epi16(_mm512_srai_epi16(g1, 15), ones)); \
            __mmask32 bad = _mm512_movepi16_mask(_mm512_ternarylogic_epi64(g0, g2, zero, 0xF3)); \
            if (!full) bad &= coded; \
            if (__builtin_expect(bad != 0, 0)) { \
                VkRare q; VK_STORE(q.v, v); VK_STORE(q.in, in_); VK_STORE(q.f, f); VK_STORE(q.P, pa); VK_STORE(q.P + 16, pb); VK_STORE(q.D, da); VK_STORE(q.D + 16, db); VK_STORE(q.xh, xh); VK_STORE(q.xl, xl); \
                src = vk_rare(sh, &q, coded, bad, src, p->top); v = VK_LOAD(q.v); xh = VK_LOAD(q.xh); xl = VK_LOAD(q.xl); \
            } else { \
                const VKI f2 = _mm512_add_epi16(f, f), ph = _mm512_mulhi_epu16(xh, f2), pl = _mm512_mullo_epi16(xh, f2), more = _mm512_add_epi16(in_, _mm512_and_si512(f, _mm512_srai_epi16(xl, 15))); \
                const VKI nl = _mm512_add_epi16(pl, more), nh = _mm512_mask_add_epi16(ph, _mm512_cmplt_epu16_mask(nl, more), ph, ones); \
                const __mmask32 less = _mm512_mask_cmpeq_epi16_mask(coded, nh, zero); \
                if (full) xh = _mm512_mask_mov_epi16(nh, less, nl), xl = _mm512_mask_expand_epi16(nl, less, VK_LOADU(src)); \
                else xh = _mm512_mask_mov_epi16(_mm512_mask_mov_epi16(xh, coded, nh), less, nl), xl = _mm512_mask_expand_epi16(_mm512_mask_mov_epi16(xl, coded, nl), less, VK_LOADU(src)); \
                src += 2 * (unsigned)__builtin_popcount(less); \
                v = _mm512_and_si512(v, top); \
            } }
        // Lines 0 to 3 and 16 to 19 come first, then 4 to 7 and 20 to 23, and so on
        #define VK_TURNS { \
            const VKI o01 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), o23 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), P0 = _mm512_permutex2var_epi64(pa, o01, pb), P2 = _mm512_permutex2var_epi64(pa, o23, pb), D0 = _mm512_permutex2var_epi64(da, o01, db), D2 = _mm512_permutex2var_epi64(da, o23, db); \
            const __m512 R0 = _mm512_rcp14_ps(_mm512_cvtepi32_ps(D0)), R2 = _mm512_rcp14_ps(_mm512_cvtepi32_ps(D2)); __m128i n[4]; \
            src = vk_eight(sh, q0, q0b, q1, q1b, c0, c0b, c1, c1b, _mm512_castsi512_si256(P0), _mm512_castsi512_si256(D0), _mm512_castps512_ps256(R0), (__mmask8)coded, &h8, &l8, &n[0], src); \
            src = vk_eight(sh, q0, q0b, q1, q1b, c0, c0b, c1, c1b, _mm512_extracti64x4_epi64(P0, 1), _mm512_extracti64x4_epi64(D0, 1), _mm512_extractf32x8_ps(R0, 1), (__mmask8)(coded >> 8), &h8, &l8, &n[1], src); \
            src = vk_eight(sh, q0, q0b, q1, q1b, c0, c0b, c1, c1b, _mm512_castsi512_si256(P2), _mm512_castsi512_si256(D2), _mm512_castps512_ps256(R2), (__mmask8)(coded >> 16), &h8, &l8, &n[2], src); \
            src = vk_eight(sh, q0, q0b, q1, q1b, c0, c0b, c1, c1b, _mm512_extracti64x4_epi64(P2, 1), _mm512_extracti64x4_epi64(D2, 1), _mm512_extractf32x8_ps(R2, 1), (__mmask8)(coded >> 24), &h8, &l8, &n[3], src); \
            v = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(n[0]), n[1], 1)), _mm256_inserti128_si256(_mm256_castsi128_si256(n[2]), n[3], 1), 1), top); }
        #define VK_STEP(k) { \
            const int s = s4 + k; \
            VKI pa = VK_LOAD(in->base[s]), pb = VK_LOAD(in->base[s] + 16); \
            if (two) pb = _mm512_add_epi32(pb, _mm512_sra_epi32(_mm512_dpwssd_epi32(round, _mm512_unpacklo_epi16(e[k], zero), VK_WEIGHT(VK_PAIRS, 1)), shift)); \
            VK_MAC(pa, 0, 0, 12, 3) VK_MAC(pb, 0, 1, 12, 3) VK_MAC(pa, 1, 0, 10, 2) VK_MAC(pb, 1, 1, 10, 2) VK_MAC(pa, 2, 0, 8, 2) VK_MAC(pb, 2, 1, 8, 2) VK_MAC(pa, 3, 0, 6, 2) VK_MAC(pb, 3, 1, 6, 2) \
            VK_MAC(pa, 4, 0, 7, 1) VK_MAC(pb, 4, 1, 7, 1) VK_MAC(pa, 5, 0, 5, 1) VK_MAC(pb, 5, 1, 5, 1) VK_MAC(pa, 6, 0, 3, 1) VK_MAC(pb, 6, 1, 3, 1) VK_MAC(pa, 7, 0, 3, 0) VK_MAC(pb, 7, 1, 3, 0) \
            for (int i = 0; i < more; i++) { const int back = p->with[i][0], up = p->with[i][1]; VK_MAC(pa, VK_PAIRS + 1 + i, 0, back, up) VK_MAC(pb, VK_PAIRS + 1 + i, 1, back, up) } \
            const VKI ua = _mm512_alignr_epi32(ha, zero, 15), ub = _mm512_alignr_epi32(hb, two ? zero : ha, 15); \
            pa = _mm512_dpwssd_epi32(pa, VK_WEIGHT(8, 0), ua); pb = _mm512_dpwssd_epi32(pb, VK_WEIGHT(8, 1), ub); \
            pa = _mm512_dpwssd_epi32(pa, VK_WEIGHT(9, 0), ha); pb = _mm512_dpwssd_epi32(pb, VK_WEIGHT(9, 1), hb); \
            pa = _mm512_min_epi32(_mm512_max_epi32(pa, zero), most); pb = _mm512_min_epi32(_mm512_max_epi32(pb, zero), most); \
            /* how large the errors are around, and which distribution goes with that */ \
            const VKI rd = _mm512_sub_epi16(r, _mm512_srli_epi16(r, 2)); \
            VKI S = _mm512_adds_epu16(_mm512_adds_epu16(VK_LOAD(in->near[s]), _mm512_maskz_permutexvar_epi16(m1, up1, d1[k & 1])), _mm512_adds_epu16(_mm512_maskz_permutexvar_epi16(m2, up2, d2[k]), _mm512_mullo_epi16(a[(k + 2) & 3], wb))); \
            S = _mm512_adds_epu16(S, own); \
            const VKI la = _mm512_srli_epi32(_mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_unpacklo_epi16(S, zero))), 20), lb = _mm512_srli_epi32(_mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_unpackhi_epi16(S, zero))), 20); \
            const VKI id = _mm512_maskz_permutex2var_epi8(0x5555555555555555ull, T0, _mm512_packs_epi32(la, lb), T1), dw = _mm512_slli_epi16(places ? _mm512_min_epi16(_mm512_max_epi16(_mm512_add_epi16(id, VK_LOADU(in->move[s])), bias), wide) : _mm512_add_epi16(id, bias), 4); \
            const __m512 fa = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, dw)), fb = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, dw)); \
            const VKI da = _mm512_cvttps_epi32(fa), db = _mm512_cvttps_epi32(fb); \
            const __mmask32 coded = full ? ~0u : in->coded[s]; VKI v; \
            if (states == 32) VK_ALL else if (states == 8) VK_TURNS else { \
                int32_t P[VK_LANES] __attribute__((aligned(64))); uint16_t L[VK_LANES] __attribute__((aligned(64))), n[VK_LANES] __attribute__((aligned(64))); VK_STORE(P, pa); VK_STORE(P + 16, pb); VK_STORE(L, _mm512_packs_epi32(la, lb)); VK_STORE(n, zero); \
                src = vk_single(p, P, L, coded, &one[0], &one[1], n, src); v = _mm512_and_si512(VK_LOAD(n), top); \
            } \
            /* its error */ \
            VKI er = _mm512_add_epi16(_mm512_sllv_epi16(v, ff), _mm512_packs_epi32(_mm512_sra_epi32(_mm512_sub_epi32(eh, pa), down), _mm512_sra_epi32(_mm512_sub_epi32(eh, pb), down))); \
            VKI ab = _mm512_min_epu16(_mm512_abs_epi16(er), limit), rn = _mm512_add_epi16(rd, ab); \
            if (!full) { \
                const __mmask32 left = in->left[s], right = in->right[s]; const VKI was = _mm512_packus_epi32(_mm512_srli_epi32(ha, 16), _mm512_srli_epi32(hb, 16)), a1 = a[(k + 3) & 3]; \
                VKI vg = _mm512_packus_epi32(_mm512_srai_epi32(pa, 8), _mm512_srai_epi32(pb, 8)); \
                vg = _mm512_mask_mov_epi16(vg, right, was); vg = _mm512_mask_permutexvar_epi16(vg, left, up1, was); \
                VKI ag = _mm512_maskz_mov_epi16(right, a1), rg = _mm512_maskz_mov_epi16(right, r); \
                ag = _mm512_mask_permutexvar_epi16(ag, left, up1, a1); rg = _mm512_mask_permutexvar_epi16(rg, left, up1, r); \
                if (left & 1) vg = _mm512_mask_set1_epi16(vg, 1, (short)in->lead[s][0][0]), ag = _mm512_mask_set1_epi16(ag, 1, (short)in->lead[s][0][1]), rg = _mm512_mask_set1_epi16(rg, 1, (short)in->lead[s][0][2]); \
                if (two && left & 16) vg = _mm512_mask_set1_epi16(vg, 16, (short)in->lead[s][1][0]), ag = _mm512_mask_set1_epi16(ag, 16, (short)in->lead[s][1][1]), rg = _mm512_mask_set1_epi16(rg, 16, (short)in->lead[s][1][2]); \
                v = _mm512_mask_mov_epi16(vg, coded, v); er = _mm512_maskz_mov_epi16(coded, er); ab = _mm512_mask_mov_epi16(ag, coded, ab); rn = _mm512_mask_mov_epi16(rg, coded, rn); \
            } \
            ha = _mm512_mask_blend_epi16(0xAAAAAAAA, _mm512_srli_epi32(ha, 16), _mm512_unpacklo_epi16(v, v)); hb = _mm512_mask_blend_epi16(0xAAAAAAAA, _mm512_srli_epi32(hb, 16), _mm512_unpackhi_epi16(v, v)); \
            _mm512_storeu_si512(now[s] + 3, ha); _mm512_storeu_si512(now[s] + bo, hb); \
            VK_STORE(out->v[s], v); VK_STORE(out->e[s], er); VK_STORE(out->r[s], rn); \
            /* what this step means for the next ones */ \
            d1[k & 1] = _mm512_adds_epu16(_mm512_adds_epu16(_mm512_mullo_epi16(rn, wr1), _mm512_mullo_epi16(_mm512_add_epi16(a[(k + 3) & 3], a[(k + 1) & 3]), wd)), _mm512_mullo_epi16(a[(k + 2) & 3], wc)); \
            d2[k] = _mm512_adds_epu16(_mm512_mullo_epi16(rn, wr2), _mm512_mullo_epi16(a[k], wg)); \
            own = full ? _mm512_adds_epu16(_mm512_mullo_epi16(rd, w0), _mm512_mullo_epi16(ab, wa)) : _mm512_adds_epu16(_mm512_mullo_epi16(rn, w0), _mm512_mullo_epi16(ab, wa0)); \
            a[k] = ab; e[k] = er; r = rn; }
        VK_STEP(0) VK_STEP(1) VK_STEP(2) VK_STEP(3)
    }
    if (states == 32) VK_STORE(w->xh, xh), VK_STORE(w->xl, xl); else if (states == 8) _mm_store_si128((__m128i *)w->xh, h8), _mm_store_si128((__m128i *)w->xl, l8); else w->xh[0] = one[0], w->xl[0] = one[1];
    VK_STORE(w->r, r); w->in = src;
    for (int i = 0; i < 4; i++) VK_STORE(w->a[i], a[i]), VK_STORE(w->d2[i], d2[i]), VK_STORE(w->e[i], e[i]);
    VK_STORE(w->d1[0], d1[0]); VK_STORE(w->d1[1], d1[1]);
    vk_next(w);
}
#define VK_KIND(name, full, two, states, places) static __attribute__((noinline)) void name(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) { vk_block_wide_(p, in, w, out, full, two, states, places); }
VK_VARIANTS
#elif VK_TWICE
#define V2 __m256i
#define V2_LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define V2_STORE(p, x) _mm256_storeu_si256((__m256i *)(p), x)
#define V2_LOOK(t, x, y) _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_load_si256((const __m256i *)(t)[0]), x), _mm256_shuffle_epi8(_mm256_load_si256((const __m256i *)(t)[1]), y))        // of 32 bytes, y: x less 16
#define V1_LOOK(t, x, y) _mm_xor_si128(_mm_shuffle_epi8(_mm_load_si128((const __m128i *)(t)[0]), x), _mm_shuffle_epi8(_mm_load_si128((const __m128i *)(t)[1]), y))
static void vk_fill(void) { for (int m = 0; m < 256; m++) for (int i = 0, n = 0; i < 8; i++) { const int is = m >> i & 1; VK_FILL[m][2 * i] = (uint8_t)(is ? 2 * n : 128); VK_FILL[m][2 * i + 1] = (uint8_t)(is ? 2 * n + 1 : 128); n += is; } }
// The odds of being below, less 16384. Both halves of a shape are the same turned around, so its 32 pieces are 32 bytes, twice for each number, and all lanes look them up at once
static inline __attribute__((always_inline)) void vk_odds_twice(const VkShape *sh, V2 a, V2 b, V2 *oa, V2 *ob) {
    const V2 sa = _mm256_srai_epi16(a, 15), sb = _mm256_srai_epi16(b, 15), less = _mm256_set1_epi16(-1);
    const V2 x = _mm256_packus_epi16(_mm256_srli_epi16(_mm256_xor_si256(a, sa), 10), _mm256_srli_epi16(_mm256_xor_si256(b, sb), 10)), y = _mm256_sub_epi8(x, _mm256_set1_epi8(16));
    const V2 ul = V2_LOOK(sh->up[0], x, y), uh = V2_LOOK(sh->up[1], x, y), rl = V2_LOOK(sh->rise[0], x, y), rh = V2_LOOK(sh->rise[1], x, y);
    const V2 ua = _mm256_unpacklo_epi8(ul, uh), ub = _mm256_unpackhi_epi8(ul, uh), ra = _mm256_unpacklo_epi8(rl, rh), rb = _mm256_unpackhi_epi8(rl, rh);
    *oa = _mm256_add_epi16(_mm256_sub_epi16(_mm256_xor_si256(ua, sa), _mm256_and_si256(_mm256_add_epi16(ra, less), sa)), _mm256_mulhi_epu16(ra, _mm256_slli_epi16(a, 6)));
    *ob = _mm256_add_epi16(_mm256_sub_epi16(_mm256_xor_si256(ub, sb), _mm256_and_si256(_mm256_add_epi16(rb, less), sb)), _mm256_mulhi_epu16(rb, _mm256_slli_epi16(b, 6)));
}
static inline __attribute__((always_inline)) __m128i vk_odds_eight(const VkShape *sh, __m128i a) {
    const __m128i s = _mm_srai_epi16(a, 15), w = _mm_srli_epi16(_mm_xor_si128(a, s), 10), x = _mm_packus_epi16(w, w), y = _mm_sub_epi8(x, _mm_set1_epi8(16));
    const __m128i u = _mm_unpacklo_epi8(V1_LOOK(sh->up[0], x, y), V1_LOOK(sh->up[1], x, y)), r = _mm_unpacklo_epi8(V1_LOOK(sh->rise[0], x, y), V1_LOOK(sh->rise[1], x, y));
    return _mm_add_epi16(_mm_sub_epi16(_mm_xor_si128(u, s), _mm_and_si128(_mm_add_epi16(r, _mm_set1_epi16(-1)), s)), _mm_mulhi_epu16(r, _mm_slli_epi16(a, 6)));
}
// What each word of a pair takes from the one before its lane (by = 1), or from two before (2)
static inline __attribute__((always_inline)) void vk_up_twice(V2 a, V2 b, const int two, const int by, V2 *ua, V2 *ub) {
    const V2 low = two ? _mm256_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) : _mm256_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const V2 pa = _mm256_shuffle_epi8(_mm256_permute2x128_si256(b, a, 0x21), low), pb = _mm256_permute2x128_si256(a, b, 0x21);      // the four lanes before each four
    *ua = _mm256_or_si256(_mm256_slli_epi64(a, 16 * by), _mm256_srli_epi64(pa, 64 - 16 * by)); *ub = _mm256_or_si256(_mm256_slli_epi64(b, 16 * by), _mm256_srli_epi64(pb, 64 - 16 * by));
}
static inline __attribute__((always_inline)) V2 vk_mask_twice(uint32_t m) { const V2 bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)32768); return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)m), bit), bit); }
static inline uint32_t vk_words(uint32_t m) { return (m & 0xFF0000FFu) | (m >> 8 & 0xFF00) | (m & 0xFF00) << 8; }       // bits of two packed vectors, by words
// Eight lanes that take their turn
static inline __attribute__((always_inline)) const uint8_t *vk_eight(const VkShape *sh, V2 P, V2 D, __m256 F, uint32_t coded, const int full, __m128i *xh, __m128i *xl, __m128i *v, const uint8_t *src) {
    const __m128i low15 = _mm_set1_epi16(32767), none = _mm_setzero_si128(), one = _mm_set1_epi16(1), u = _mm_and_si128(*xl, low15), um = _mm_min_epu16(u, _mm_xor_si128(u, low15));
    const V2 g = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(um))), 6), _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)), 0xD8);
    const __m128i in_piece = _mm256_castsi256_si128(g), i = _mm_and_si128(_mm256_extracti128_si256(g, 1), _mm_set1_epi16(31)), x = _mm_packus_epi16(i, i), y = _mm_sub_epi8(x, _mm_set1_epi8(16));
    const __m128i z = _mm_sign_epi16(_mm_add_epi16(_mm_unpacklo_epi8(V1_LOOK(sh->z0[0], x, y), V1_LOOK(sh->z0[1], x, y)), _mm_mulhi_epu16(_mm_unpacklo_epi8(V1_LOOK(sh->z1[0], x, y), V1_LOOK(sh->z1[1], x, y)), in_piece)), _mm_sub_epi16(_mm_set1_epi16(16384), u));
    const V2 t = _mm256_add_epi32(P, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_slli_epi32(_mm256_cvtepi16_epi32(z), 8)), _mm256_rcp_ps(F))));
    const V2 e1 = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_and_si256(t, _mm256_set1_epi32(-256)), P), _mm256_set1_epi32(128)), D), 8), e0 = _mm256_sub_epi32(e1, D), e2 = _mm256_add_epi32(e1, D);
    const __m128i w = _mm_sub_epi16(u, _mm_set1_epi16(16384)), g1 = _mm_sub_epi16(w, vk_odds_eight(sh, _mm_packs_epi32(_mm256_castsi256_si128(e1), _mm256_extracti128_si256(e1, 1)))), below = _mm_srai_epi16(g1, 15);
    const V2 e = _mm256_blendv_epi8(e2, e0, _mm256_cvtepi16_epi32(below)); const __m128i g2 = _mm_sub_epi16(w, vk_odds_eight(sh, _mm_packs_epi32(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1))));
    const __m128i in = _mm_min_epu16(g1, g2), f = _mm_sub_epi16(in, _mm_max_epu16(g1, g2)); const V2 q = _mm256_srai_epi32(t, 8);
    *v = _mm_add_epi16(_mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1)), _mm_add_epi16(below, one));
    const uint32_t ok = (uint32_t)_mm_movemask_epi8(_mm_packs_epi16(_mm_xor_si128(g1, g2), none)) & 255;
    if (__builtin_expect((~ok & coded & 255) != 0, 0)) {
        int32_t p[8], d[8]; uint16_t h[8], l[8], n[8];
        V2_STORE(p, P); V2_STORE(d, D); _mm_storeu_si128((__m128i *)h, *xh); _mm_storeu_si128((__m128i *)l, *xl); _mm_storeu_si128((__m128i *)n, *v);
        src = vk_rare_turn(sh, p, d, h, l, coded, n, src);
        *xh = _mm_loadu_si128((const __m128i *)h); *xl = _mm_loadu_si128((const __m128i *)l); *v = _mm_loadu_si128((const __m128i *)n);
        return src;
    }
    const __m128i f2 = _mm_add_epi16(f, f), more = _mm_add_epi16(in, _mm_and_si128(f, _mm_srai_epi16(*xl, 15))), nl = _mm_add_epi16(_mm_mullo_epi16(*xh, f2), more);
    const __m128i nh = _mm_add_epi16(_mm_add_epi16(_mm_mulhi_epu16(*xh, f2), one), _mm_cmpeq_epi16(_mm_max_epu16(nl, more), nl)); __m128i less = _mm_cmpeq_epi16(nh, none), is = none;
    if (!full) is = _mm256_castsi256_si128(vk_mask_twice(coded & 255)), less = _mm_and_si128(less, is);
    const uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_packs_epi16(less, none)) & 255; const __m128i fresh = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)src), _mm_load_si128((const __m128i *)VK_FILL[m]));
    const __m128i h = _mm_or_si128(nh, _mm_and_si128(less, nl)), l = _mm_or_si128(_mm_andnot_si128(less, nl), fresh);
    if (full) *xh = h, *xl = l; else *xh = _mm_blendv_epi8(*xh, h, is), *xl = _mm_blendv_epi8(*xl, l, is);
    return src + 2 * (unsigned)__builtin_popcount(m);
}
// Four vectors P0 to P3 hold the lanes in their order. Of two vectors of words the first has the lanes of P0 and P2, the second those of P1 and P3
static inline __attribute__((always_inline)) void vk_block_twice_(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out, const int full, const int two, const int states, const int places) {
    const VkShape *const sh = p->shape; const VkCare c = p->care;
    const V2 zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1), low15 = _mm256_set1_epi16(32767), most = _mm256_set1_epi32(p->top << 8), top = _mm256_set1_epi16((short)p->top), limit = _mm256_set1_epi16(VK_ERR), turn = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    const V2 half = _mm256_set1_epi32(128), whole = _mm256_set1_epi32(-256), eh = _mm256_set1_epi32(1 << (8 - p->ff) >> 1), middle = _mm256_set1_epi16(16384); const __m128i down = _mm_cvtsi32_si128(8 - p->ff), shift = _mm_cvtsi32_si128(p->ff);
    const V2 wa = _mm256_set1_epi16((short)(c.a1 + c.r0)), wa0 = _mm256_set1_epi16(c.a1), wb = _mm256_set1_epi16(c.a2), w0 = _mm256_set1_epi16(c.r0), wc = _mm256_set1_epi16(c.c), wd = _mm256_set1_epi16(c.d), wr1 = _mm256_set1_epi16(c.r1), wg = _mm256_set1_epi16(c.g), wr2 = _mm256_set1_epi16(c.r2);
    const int bo = two ? 22 : 19, more = p->more; uint32_t (*now)[40] = w->pair + w->pos; const uint8_t *src = w->in;
    V2 xh0 = V2_LOAD(w->xh), xh1 = V2_LOAD(w->xh + 16), xl0 = V2_LOAD(w->xl), xl1 = V2_LOAD(w->xl + 16), r0 = V2_LOAD(w->r), r1 = V2_LOAD(w->r + 16); __m128i h8 = _mm256_castsi256_si128(xh0), l8 = _mm256_castsi256_si128(xl0); uint16_t one[2] = {w->xh[0], w->xl[0]};
    V2 a[4][2], d1[2][2], d2[4][2], e[4][2];             // the two that go by lanes above are moved to those already
    #pragma GCC unroll 4
    for (int i = 0; i < 4; i++) for (int z = 0; z < 2; z++) a[i][z] = V2_LOAD(w->a[i] + 16 * z), e[i][z] = V2_LOAD(w->e[i] + 16 * z);
    #pragma GCC unroll 4
    for (int i = 0; i < 4; i++) vk_up_twice(V2_LOAD(w->d2[i]), V2_LOAD(w->d2[i] + 16), two, 2, &d2[i][0], &d2[i][1]);
    for (int i = 0; i < 2; i++) vk_up_twice(V2_LOAD(w->d1[i]), V2_LOAD(w->d1[i] + 16), two, 1, &d1[i][0], &d1[i][1]);
    V2 H0 = V2_LOAD(now[-1] + 3), H1 = V2_LOAD(now[-1] + 11), H2 = V2_LOAD(now[-1] + bo), H3 = V2_LOAD(now[-1] + bo + 8);
    V2 v0 = _mm256_packus_epi32(_mm256_srli_epi32(H0, 16), _mm256_srli_epi32(H2, 16)), v1 = _mm256_packus_epi32(_mm256_srli_epi32(H1, 16), _mm256_srli_epi32(H3, 16));
    V2 own0 = _mm256_adds_epu16(_mm256_mullo_epi16(r0, w0), _mm256_mullo_epi16(a[3][0], wa0)), own1 = _mm256_adds_epu16(_mm256_mullo_epi16(r1, w0), _mm256_mullo_epi16(a[3][1], wa0));
    #pragma GCC unroll 1
    for (int s4 = 0; s4 < VK_STEPS; s4 += 4) {
        #define VT_ADD(P, q, W, i) P = VK_DOT(P, q, V2_LOAD((W) + (i) * VK_WL));
        #define VT_MAC(i, back, up) VT_ADD(P0, V2_LOAD(now[s - (back)] + 3 - (up)), W0, i) VT_ADD(P1, V2_LOAD(now[s - (back)] + 11 - (up)), W1, i) VT_ADD(P2, V2_LOAD(now[s - (back)] + bo - (up)), W2, i) VT_ADD(P3, V2_LOAD(now[s - (back)] + bo + 8 - (up)), W3, i)
        #define VT_CLAMP(P) P = _mm256_min_epi32(_mm256_max_epi32(P, zero), most);
        #define VT_LEVEL(x) _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(x)), 20)
        #define VT_ALL { \
            const V2 u0 = _mm256_and_si256(xl0, low15), u1 = _mm256_and_si256(xl1, low15), um0 = _mm256_min_epu16(u0, _mm256_xor_si256(u0, low15)), um1 = _mm256_min_epu16(u1, _mm256_xor_si256(u1, low15)); \
            /* a guess at the value: as a float, u says by its exponent and first bit which piece it is in, and by the next ones where */ \
            const V2 part = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15); \
            const V2 y0 = _mm256_shuffle_epi8(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpacklo_epi16(um0, zero))), 6), part), y2 = _mm256_shuffle_epi8(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpackhi_epi16(um0, zero))), 6), part); \
            const V2 y1 = _mm256_shuffle_epi8(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpacklo_epi16(um1, zero))), 6), part), y3 = _mm256_shuffle_epi8(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpackhi_epi16(um1, zero))), 6), part); \
            const V2 five = _mm256_set1_epi16(31), x = _mm256_packus_epi16(_mm256_and_si256(_mm256_unpackhi_epi64(y0, y2), five), _mm256_and_si256(_mm256_unpackhi_epi64(y1, y3), five)), y = _mm256_sub_epi8(x, _mm256_set1_epi8(16)); \
            const V2 al = V2_LOOK(sh->z0[0], x, y), ah = V2_LOOK(sh->z0[1], x, y), bl = V2_LOOK(sh->z1[0], x, y), bh = V2_LOOK(sh->z1[1], x, y); \
            const V2 z0 = _mm256_sign_epi16(_mm256_add_epi16(_mm256_unpacklo_epi8(al, ah), _mm256_mulhi_epu16(_mm256_unpacklo_epi8(bl, bh), _mm256_unpacklo_epi64(y0, y2))), _mm256_sub_epi16(middle, u0)); \
            const V2 z1 = _mm256_sign_epi16(_mm256_add_epi16(_mm256_unpackhi_epi8(al, ah), _mm256_mulhi_epu16(_mm256_unpackhi_epi8(bl, bh), _mm256_unpacklo_epi64(y1, y3))), _mm256_sub_epi16(middle, u1)); \
            const V2 by = _mm256_set1_epi16(256); \
            const V2 t0 = _mm256_add_epi32(P0, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(z0, zero), by)), _mm256_rcp_ps(F0)))), t2 = _mm256_add_epi32(P2, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(z0, zero), by)), _mm256_rcp_ps(F2)))); \
            const V2 t1 = _mm256_add_epi32(P1, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpacklo_epi16(z1, zero), by)), _mm256_rcp_ps(F1)))), t3 = _mm256_add_epi32(P3, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_unpackhi_epi16(z1, zero), by)), _mm256_rcp_ps(F3)))); \
            /* the odds of the edge above that value, and then, as that tells which of the two it is, of the other edge */ \
            VT_EDGE(E0, t0, P0, D0) VT_EDGE(E1, t1, P1, D1) VT_EDGE(E2, t2, P2, D2) VT_EDGE(E3, t3, P3, D3) \
            const V2 q0 = _mm256_sub_epi16(u0, middle), q1 = _mm256_sub_epi16(u1, middle); V2 o0, o1; \
            vk_odds_twice(sh, _mm256_packs_epi32(E0, E2), _mm256_packs_epi32(E1, E3), &o0, &o1); \
            const V2 g0 = _mm256_sub_epi16(q0, o0), g1 = _mm256_sub_epi16(q1, o1), b0 = _mm256_srai_epi16(g0, 15), b1 = _mm256_srai_epi16(g1, 15); \
            vk_odds_twice(sh, _mm256_blendv_epi8(_mm256_packs_epi32(_mm256_add_epi32(E0, D0), _mm256_add_epi32(E2, D2)), _mm256_packs_epi32(_mm256_sub_epi32(E0, D0), _mm256_sub_epi32(E2, D2)), b0), \
                              _mm256_blendv_epi8(_mm256_packs_epi32(_mm256_add_epi32(E1, D1), _mm256_add_epi32(E3, D3)), _mm256_packs_epi32(_mm256_sub_epi32(E1, D1), _mm256_sub_epi32(E3, D3)), b1), &o0, &o1); \
            const V2 k0 = _mm256_sub_epi16(q0, o0), k1 = _mm256_sub_epi16(q1, o1), i0 = _mm256_min_epu16(g0, k0), i1 = _mm256_min_epu16(g1, k1), f0 = _mm256_sub_epi16(i0, _mm256_max_epu16(g0, k0)), f1 = _mm256_sub_epi16(i1, _mm256_max_epu16(g1, k1)); \
            n0 = _mm256_add_epi16(_mm256_packs_epi32(_mm256_srai_epi32(t0, 8), _mm256_srai_epi32(t2, 8)), _mm256_add_epi16(b0, ones)); n1 = _mm256_add_epi16(_mm256_packs_epi32(_mm256_srai_epi32(t1, 8), _mm256_srai_epi32(t3, 8)), _mm256_add_epi16(b1, ones)); \
            V2 ok = _mm256_packs_epi16(_mm256_xor_si256(g0, k0), _mm256_xor_si256(g1, k1)); if (!full) ok = _mm256_or_si256(ok, _mm256_packs_epi16(_mm256_xor_si256(is0, _mm256_set1_epi16(-1)), _mm256_xor_si256(is1, _mm256_set1_epi16(-1)))); \
            const uint32_t bad = ~(uint32_t)_mm256_movemask_epi8(ok); \
            if (__builtin_expect(bad != 0, 0)) { \
                VkRare q; V2_STORE(q.v, n0); V2_STORE(q.v + 16, n1); V2_STORE(q.in, i0); V2_STORE(q.in + 16, i1); V2_STORE(q.f, f0); V2_STORE(q.f + 16, f1); V2_STORE(q.xh, xh0); V2_STORE(q.xh + 16, xh1); V2_STORE(q.xl, xl0); V2_STORE(q.xl + 16, xl1); \
                V2_STORE(q.P, P0); V2_STORE(q.P + 8, P1); V2_STORE(q.P + 16, P2); V2_STORE(q.P + 24, P3); V2_STORE(q.D, D0); V2_STORE(q.D + 8, D1); V2_STORE(q.D + 16, D2); V2_STORE(q.D + 24, D3); \
                src = vk_rare(sh, &q, coded, vk_words(bad), src, p->top); n0 = V2_LOAD(q.v); n1 = V2_LOAD(q.v + 16); xh0 = V2_LOAD(q.xh); xh1 = V2_LOAD(q.xh + 16); xl0 = V2_LOAD(q.xl); xl1 = V2_LOAD(q.xl + 16); \
            } else { \
                VT_NEXT(0) VT_NEXT(1) \
                const uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(less0, less1)), ma = m & 255, mb = m >> 16 & 255, mc = m >> 8 & 255, md = m >> 24; \
                const uint8_t *const sb = src + 2 * (unsigned)__builtin_popcount(ma), *const sc = sb + 2 * (unsigned)__builtin_popcount(mb), *const sd = sc + 2 * (unsigned)__builtin_popcount(mc); \
                const V2 fresh0 = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)src)), _mm_loadu_si128((const __m128i *)sb), 1), _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i *)VK_FILL[ma])), _mm_load_si128((const __m128i *)VK_FILL[mb]), 1)); \
                const V2 fresh1 = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)sc)), _mm_loadu_si128((const __m128i *)sd), 1), _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128((const __m128i *)VK_FILL[mc])), _mm_load_si128((const __m128i *)VK_FILL[md]), 1)); \
                src = sd + 2 * (unsigned)__builtin_popcount(md); \
                nh0 = _mm256_or_si256(nh0, _mm256_and_si256(less0, nl0)); nh1 = _mm256_or_si256(nh1, _mm256_and_si256(less1, nl1)); nl0 = _mm256_or_si256(_mm256_andnot_si256(less0, nl0), fresh0); nl1 = _mm256_or_si256(_mm256_andnot_si256(less1, nl1), fresh1); \
                if (full) xh0 = nh0, xh1 = nh1, xl0 = nl0, xl1 = nl1; \
                else xh0 = _mm256_blendv_epi8(xh0, nh0, is0), xh1 = _mm256_blendv_epi8(xh1, nh1, is1), xl0 = _mm256_blendv_epi8(xl0, nl0, is0), xl1 = _mm256_blendv_epi8(xl1, nl1, is1); \
                n0 = _mm256_and_si256(n0, top); n1 = _mm256_and_si256(n1, top); \
            } }
        #define VT_EDGE(E, t, P, D) const V2 E = _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_add_epi32(_mm256_sub_epi32(_mm256_and_si256(t, whole), P), half), D), 8);
        #define VT_NEXT(z) const V2 f2_##z = _mm256_add_epi16(f##z, f##z), more##z = _mm256_add_epi16(i##z, _mm256_and_si256(f##z, _mm256_srai_epi16(xl##z, 15))); V2 nl##z = _mm256_add_epi16(_mm256_mullo_epi16(xh##z, f2_##z), more##z); \
            V2 nh##z = _mm256_add_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(xh##z, f2_##z), ones), _mm256_cmpeq_epi16(_mm256_max_epu16(nl##z, more##z), nl##z)), less##z = _mm256_cmpeq_epi16(nh##z, zero); if (!full) less##z = _mm256_and_si256(less##z, is##z);
        #define VT_TURNS { __m128i n[4]; \
            src = vk_eight(sh, _mm256_permute2x128_si256(P0, P2, 0x20), _mm256_permute2x128_si256(D0, D2, 0x20), _mm256_permute2f128_ps(F0, F2, 0x20), coded, full, &h8, &l8, &n[0], src); \
            src = vk_eight(sh, _mm256_permute2x128_si256(P0, P2, 0x31), _mm256_permute2x128_si256(D0, D2, 0x31), _mm256_permute2f128_ps(F0, F2, 0x31), coded >> 8, full, &h8, &l8, &n[1], src); \
            src = vk_eight(sh, _mm256_permute2x128_si256(P1, P3, 0x20), _mm256_permute2x128_si256(D1, D3, 0x20), _mm256_permute2f128_ps(F1, F3, 0x20), coded >> 16, full, &h8, &l8, &n[2], src); \
            src = vk_eight(sh, _mm256_permute2x128_si256(P1, P3, 0x31), _mm256_permute2x128_si256(D1, D3, 0x31), _mm256_permute2f128_ps(F1, F3, 0x31), coded >> 24, full, &h8, &l8, &n[3], src); \
            n0 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(n[0]), n[1], 1), top); n1 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(n[2]), n[3], 1), top); }
        #define VT_STEP(k) { \
            const int s = s4 + k, at0 = places ? in->at[0][s] : -(s4 >> 2), at1 = places ? in->at[1][s] : -(s4 >> 2); const uint32_t *const W0 = in->w[0] + at0, *const W1 = in->w[1] + at0, *const W2 = in->w[2] + at1, *const W3 = in->w[3] + at1; V2 P0 = V2_LOAD(in->base[s]), P1 = V2_LOAD(in->base[s] + 8), P2 = V2_LOAD(in->base[s] + 16), P3 = V2_LOAD(in->base[s] + 24); \
            if (two) { const V2 round = _mm256_set1_epi32(1 << p->ff >> 1); P2 = _mm256_add_epi32(P2, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(e[k][0], zero), V2_LOAD(W2 + VK_PAIRS * VK_WL))), shift)); P3 = _mm256_add_epi32(P3, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(e[k][1], zero), V2_LOAD(W3 + VK_PAIRS * VK_WL))), shift)); } \
            VT_MAC(0, 12, 3) VT_MAC(1, 10, 2) VT_MAC(2, 8, 2) VT_MAC(3, 6, 2) VT_MAC(4, 7, 1) VT_MAC(5, 5, 1) VT_MAC(6, 3, 1) VT_MAC(7, 3, 0) \
            for (int i = 0; i < more; i++) { const int back = p->with[i][0], up = p->with[i][1]; VT_MAC(VK_PAIRS + 1 + i, back, up) } \
            { const V2 t0 = _mm256_permutevar8x32_epi32(H0, turn), t1 = _mm256_permutevar8x32_epi32(H1, turn), t2 = _mm256_permutevar8x32_epi32(H2, turn), t3 = _mm256_permutevar8x32_epi32(H3, turn); \
              VT_ADD(P0, _mm256_blend_epi32(t0, zero, 1), W0, 8) VT_ADD(P1, _mm256_blend_epi32(t1, t0, 1), W1, 8) VT_ADD(P2, _mm256_blend_epi32(t2, two ? zero : t1, 1), W2, 8) VT_ADD(P3, _mm256_blend_epi32(t3, t2, 1), W3, 8) } \
            VT_ADD(P0, H0, W0, 9) VT_ADD(P1, H1, W1, 9) VT_ADD(P2, H2, W2, 9) VT_ADD(P3, H3, W3, 9) VT_CLAMP(P0) VT_CLAMP(P1) VT_CLAMP(P2) VT_CLAMP(P3) \
            /* how large the errors are around, and which distribution goes with that */ \
            const V2 rd0 = _mm256_sub_epi16(r0, _mm256_srli_epi16(r0, 2)), rd1 = _mm256_sub_epi16(r1, _mm256_srli_epi16(r1, 2)); \
            const V2 S0 = _mm256_adds_epu16(_mm256_adds_epu16(_mm256_adds_epu16(_mm256_adds_epu16(V2_LOAD(in->near[s]), d1[k & 1][0]), d2[k][0]), _mm256_mullo_epi16(a[(k + 2) & 3][0], wb)), own0); \
            const V2 S1 = _mm256_adds_epu16(_mm256_adds_epu16(_mm256_adds_epu16(_mm256_adds_epu16(V2_LOAD(in->near[s] + 16), d1[k & 1][1]), d2[k][1]), _mm256_mullo_epi16(a[(k + 2) & 3][1], wb)), own1); \
            const V2 seven = _mm256_set1_epi16(127), L0 = _mm256_and_si256(_mm256_packs_epi32(VT_LEVEL(_mm256_unpacklo_epi16(S0, zero)), VT_LEVEL(_mm256_unpackhi_epi16(S0, zero))), seven), L1 = _mm256_and_si256(_mm256_packs_epi32(VT_LEVEL(_mm256_unpacklo_epi16(S1, zero)), VT_LEVEL(_mm256_unpackhi_epi16(S1, zero))), seven); \
            V2 lv = _mm256_packus_epi16(L0, L1), id = _mm256_shuffle_epi8(_mm256_load_si256((const V2 *)p->ids[0]), lv); const V2 sixteen = _mm256_set1_epi8(16); \
            VT_ID(1) VT_ID(2) VT_ID(3) VT_ID(4) VT_ID(5) VT_ID(6) VT_ID(7) \
            const V2 bias = _mm256_set1_epi16(16 * VK_NO_MOVE), wide = _mm256_set1_epi16(16 * (VK_NO_MOVE + VK_IDS - 1)), i0 = _mm256_srli_epi16(_mm256_unpacklo_epi8(zero, id), 4), i1 = _mm256_srli_epi16(_mm256_unpackhi_epi8(zero, id), 4); \
            const V2 dw0 = places ? _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(i0, _mm256_slli_epi16(V2_LOAD(in->move[s]), 4)), bias), wide) : _mm256_add_epi16(i0, bias), dw1 = places ? _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(i1, _mm256_slli_epi16(V2_LOAD(in->move[s] + 16), 4)), bias), wide) : _mm256_add_epi16(i1, bias);       /* the upper halves of floats */ \
            const __m256 F0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, dw0)), F2 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, dw0)), F1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, dw1)), F3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, dw1)); \
            const V2 D0 = _mm256_cvttps_epi32(F0), D1 = _mm256_cvttps_epi32(F1), D2 = _mm256_cvttps_epi32(F2), D3 = _mm256_cvttps_epi32(F3); \
            const uint32_t coded = full ? ~0u : in->coded[s]; const V2 is0 = full ? zero : vk_mask_twice(coded), is1 = full ? zero : vk_mask_twice(coded >> 16); V2 n0, n1; \
            if (states == 32) VT_ALL else if (states == 8) VT_TURNS else { \
                int32_t P[VK_LANES]; uint16_t L[VK_LANES], n[VK_LANES] = {0}; V2_STORE(P, P0); V2_STORE(P + 8, P1); V2_STORE(P + 16, P2); V2_STORE(P + 24, P3); V2_STORE(L, L0); V2_STORE(L + 16, L1); \
                src = vk_single(p, P, L, coded, &one[0], &one[1], n, src); n0 = _mm256_and_si256(V2_LOAD(n), top); n1 = _mm256_and_si256(V2_LOAD(n + 16), top); \
            } \
            /* its error */ \
            V2 e0 = _mm256_add_epi16(_mm256_sll_epi16(n0, shift), _mm256_packs_epi32(_mm256_sra_epi32(_mm256_sub_epi32(eh, P0), down), _mm256_sra_epi32(_mm256_sub_epi32(eh, P2), down))), e1 = _mm256_add_epi16(_mm256_sll_epi16(n1, shift), _mm256_packs_epi32(_mm256_sra_epi32(_mm256_sub_epi32(eh, P1), down), _mm256_sra_epi32(_mm256_sub_epi32(eh, P3), down))); \
            V2 a0 = _mm256_min_epu16(_mm256_abs_epi16(e0), limit), a1 = _mm256_min_epu16(_mm256_abs_epi16(e1), limit), s0 = _mm256_add_epi16(rd0, a0), s1 = _mm256_add_epi16(rd1, a1); \
            if (!full) { \
                const V2 left0 = vk_mask_twice(in->left[s]), left1 = vk_mask_twice(in->left[s] >> 16), right0 = vk_mask_twice(in->right[s]), right1 = vk_mask_twice(in->right[s] >> 16); V2 ub0, ub1; \
                V2 vg0 = _mm256_blendv_epi8(_mm256_packus_epi32(_mm256_srai_epi32(P0, 8), _mm256_srai_epi32(P2, 8)), v0, right0), vg1 = _mm256_blendv_epi8(_mm256_packus_epi32(_mm256_srai_epi32(P1, 8), _mm256_srai_epi32(P3, 8)), v1, right1); \
                vk_up_twice(v0, v1, two, 1, &ub0, &ub1); vg0 = _mm256_blendv_epi8(vg0, ub0, left0); vg1 = _mm256_blendv_epi8(vg1, ub1, left1); \
                V2 ag0 = _mm256_and_si256(right0, a[(k + 3) & 3][0]), ag1 = _mm256_and_si256(right1, a[(k + 3) & 3][1]), rg0 = _mm256_and_si256(right0, r0), rg1 = _mm256_and_si256(right1, r1); \
                vk_up_twice(a[(k + 3) & 3][0], a[(k + 3) & 3][1], two, 1, &ub0, &ub1); ag0 = _mm256_blendv_epi8(ag0, ub0, left0); ag1 = _mm256_blendv_epi8(ag1, ub1, left1); \
                vk_up_twice(r0, r1, two, 1, &ub0, &ub1); rg0 = _mm256_blendv_epi8(rg0, ub0, left0); rg1 = _mm256_blendv_epi8(rg1, ub1, left1); \
                if (in->left[s] & 1) vg0 = _mm256_insert_epi16(vg0, (short)in->lead[s][0][0], 0), ag0 = _mm256_insert_epi16(ag0, (short)in->lead[s][0][1], 0), rg0 = _mm256_insert_epi16(rg0, (short)in->lead[s][0][2], 0); \
                if (two && in->left[s] & 16) vg0 = _mm256_insert_epi16(vg0, (short)in->lead[s][1][0], 4), ag0 = _mm256_insert_epi16(ag0, (short)in->lead[s][1][1], 4), rg0 = _mm256_insert_epi16(rg0, (short)in->lead[s][1][2], 4); \
                n0 = _mm256_blendv_epi8(vg0, n0, is0); n1 = _mm256_blendv_epi8(vg1, n1, is1); e0 = _mm256_and_si256(e0, is0); e1 = _mm256_and_si256(e1, is1); \
                a0 = _mm256_blendv_epi8(ag0, a0, is0); a1 = _mm256_blendv_epi8(ag1, a1, is1); s0 = _mm256_blendv_epi8(rg0, s0, is0); s1 = _mm256_blendv_epi8(rg1, s1, is1); \
            } \
            H0 = _mm256_unpacklo_epi16(v0, n0); H2 = _mm256_unpackhi_epi16(v0, n0); H1 = _mm256_unpacklo_epi16(v1, n1); H3 = _mm256_unpackhi_epi16(v1, n1); v0 = n0; v1 = n1; \
            V2_STORE(now[s] + 3, H0); V2_STORE(now[s] + 11, H1); V2_STORE(now[s] + bo, H2); V2_STORE(now[s] + bo + 8, H3); \
            V2_STORE(out->v[s], n0); V2_STORE(out->v[s] + 16, n1); V2_STORE(out->e[s], e0); V2_STORE(out->e[s] + 16, e1); V2_STORE(out->r[s], s0); V2_STORE(out->r[s] + 16, s1); \
            /* what this step means for the next ones */ \
            { const V2 m0 = _mm256_adds_epu16(_mm256_adds_epu16(_mm256_mullo_epi16(s0, wr1), _mm256_mullo_epi16(_mm256_add_epi16(a[(k + 3) & 3][0], a[(k + 1) & 3][0]), wd)), _mm256_mullo_epi16(a[(k + 2) & 3][0], wc)), m1 = _mm256_adds_epu16(_mm256_adds_epu16(_mm256_mullo_epi16(s1, wr1), _mm256_mullo_epi16(_mm256_add_epi16(a[(k + 3) & 3][1], a[(k + 1) & 3][1]), wd)), _mm256_mullo_epi16(a[(k + 2) & 3][1], wc)); \
              const V2 m2 = _mm256_adds_epu16(_mm256_mullo_epi16(s0, wr2), _mm256_mullo_epi16(a[k][0], wg)), m3 = _mm256_adds_epu16(_mm256_mullo_epi16(s1, wr2), _mm256_mullo_epi16(a[k][1], wg)); \
              vk_up_twice(m0, m1, two, 1, &d1[k & 1][0], &d1[k & 1][1]); vk_up_twice(m2, m3, two, 2, &d2[k][0], &d2[k][1]); \
              if (s >= VK_STEPS - 2) V2_STORE(w->d1[k & 1], m0), V2_STORE(w->d1[k & 1] + 16, m1); if (s >= VK_STEPS - 4) V2_STORE(w->d2[k], m2), V2_STORE(w->d2[k] + 16, m3); } \
            own0 = _mm256_adds_epu16(_mm256_mullo_epi16(full ? rd0 : s0, w0), _mm256_mullo_epi16(a0, full ? wa : wa0)); own1 = _mm256_adds_epu16(_mm256_mullo_epi16(full ? rd1 : s1, w0), _mm256_mullo_epi16(a1, full ? wa : wa0)); \
            a[k][0] = a0; a[k][1] = a1; e[k][0] = e0; e[k][1] = e1; r0 = s0; r1 = s1; }
        #define VT_ID(i) lv = _mm256_sub_epi8(lv, sixteen); id = _mm256_xor_si256(id, _mm256_shuffle_epi8(_mm256_load_si256((const V2 *)p->ids[i]), lv));
        VT_STEP(0) VT_STEP(1) VT_STEP(2) VT_STEP(3)
    }
    if (states == 32) V2_STORE(w->xh, xh0), V2_STORE(w->xh + 16, xh1), V2_STORE(w->xl, xl0), V2_STORE(w->xl + 16, xl1); else if (states == 8) _mm_store_si128((__m128i *)w->xh, h8), _mm_store_si128((__m128i *)w->xl, l8); else w->xh[0] = one[0], w->xl[0] = one[1];
    V2_STORE(w->r, r0); V2_STORE(w->r + 16, r1); w->in = src;
    for (int i = 0; i < 4; i++) for (int z = 0; z < 2; z++) V2_STORE(w->a[i] + 16 * z, a[i][z]), V2_STORE(w->e[i] + 16 * z, e[i][z]);
    vk_next(w);
}
#define VK_KIND(name, full, two, states, places) static __attribute__((noinline)) void name(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) { vk_block_twice_(p, in, w, out, full, two, states, places); }
VK_VARIANTS
#else
static void vk_block(const VkPlane *p, const VkIn *in, VkWave *w, VkOut *out) { vk_block_any(p, in, w, out); }
#endif
