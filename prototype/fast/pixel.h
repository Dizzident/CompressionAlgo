// Samples of pictures and other grids, each coded by the bits of its value, four at a time.
//
// Four experts each give a whole distribution in closed form: a center (a predictor's value) and a width (its errors nearby, times what
// they have meant so far). Their mixture's mass between any two values is a difference of two sums, so the odds of all 15 decisions of
// a half byte come from 16 cuts, at once. Two sets of counters say what the experts can't know, that some values are more common than
// others: one for the whole plane, one for each predicted value. A small mixer, chosen by how much goes on nearby, joins the three.
//
// Everything is written with the compiler's own vectors, with no fused operation, so that every build does the same arithmetic.
#pragma once
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include "coder.h"

typedef float PxF __attribute__((vector_size(64)));
typedef int32_t PxI __attribute__((vector_size(64)));
typedef uint32_t PxU __attribute__((vector_size(64)));
typedef uint16_t PxH __attribute__((vector_size(32)));
typedef float PxF8 __attribute__((vector_size(32)));
typedef float PxF4 __attribute__((vector_size(16)));
#define PX_LINE static __attribute__((always_inline)) inline

enum { PX_ACTS = 40, PX_PAD = 8, PX_FULL = 30 };
#ifndef PX_NOISE
#define PX_NOISE 1e-7f
#endif
#ifndef PX_N0
#define PX_N0 1.6f
#endif
#ifndef PX_SHARES
#define PX_SHARES 0.045f  // how fast the experts' parts move
#endif
#ifndef PX_SOME
#define PX_SOME 0.002f    // and what each keeps at least: it may be right again later, and numbers near 0 are very slow
#endif
#ifndef PX_WIDTHS
#define PX_WIDTHS 0.1f  // and their widths
#endif
#ifndef PX_MIXES
#define PX_MIXES 0.0035f // and the final mixer
#endif
#ifndef PX_LINEAR
#define PX_LINEAR 0.007f // and the second predictor
#endif
#ifndef PX_W1
#define PX_W1 1.35f
#endif
#ifndef PX_FAR
#define PX_FAR 3000      // odds of 65536 of being outside of the window, from which on nothing is asked
#endif
typedef struct {
    float mix[PX_ACTS][5][16];                  // the final mixer's weights, by step of four bits: for each of three inputs, by depth
    float share[PX_ACTS][4], ratio[PX_ACTS][4]; // of each expert: its part of the mixture, and its mean error by those nearby
    uint32_t *common;                           // 16 counters for each half byte that may come before: the upper 27 bits are the odds
    uint16_t *given;                            // the same by the predicted value: 12 bits
    void *mem;
    size_t size[2];          // of its tables, in bytes
    int steps, hi, gbits;
    size_t near;                                // where the counters of a window's first step begin
    uint16_t far[PX_ACTS];                      // odds that a sample of more than a byte lies outside of the window around its prediction
} Pixels;

// The distribution in 32 straight pieces; the counters' rates; by the half byte that came: the decisions on its way, thrice (the second time in
// another register), a mask of them, and what each was, also thrice or in its place.
static struct { PxF cut[2][2], rate[2]; PxI path[16], way[16]; PxF was[16], aim[16]; int ready; } PX;
static void px_tables(void) {
    if (PX.ready) return;
    double at[33], y[33];
    for (int i = 0; i <= 32; i++) {             // pieces begin at 1 + distance = (1 + k/4) 2^e
        y[i] = (double)(1 << i / 4) * (1 + (i % 4) / 4.0);
        const double u = y[i] - 1;
        at[i] = i == 32 ? 0.5 : 0.5 * u / sqrt(u * u + 1);      // a t distribution with two degrees of freedom
    }
    float t[2][32];
    for (int i = 0; i < 32; i++) {
        const double slope = (at[i + 1] - at[i]) / (y[i + 1] - y[i]);
        t[1][(28 + i) & 31] = (float)slope; t[0][(28 + i) & 31] = (float)(at[i] - slope * y[i]);
    }
    memcpy(PX.cut, t, sizeof t);
    for (int n = 0; n < 32; n++) PX.rate[n / 16][n % 16] = 1.0f / ((float)n + PX_N0);
    for (int h = 0; h < 16; h++)
        for (int d = 0; d < 4; d++) {
            const int node = (16 | h) >> (4 - d), is = h >> (3 - d) & 1;
            for (int j = 0; j < 3; j++) { PX.path[h][4 * j + d] = node + (j == 1 ? 16 : 0); PX.was[h][4 * j + d] = (float)is; }
            PX.way[h][node] = -1; PX.aim[h][node] = (float)is;
        }
    PX.ready = 1;
}

static void px_init(Pixels *x, int range, int64_t samples) {
    memset(x, 0, sizeof *x);
    const int bits = ilog2u((uint64_t)(range > 1 ? range - 1 : 1));
    x->steps = (bits + 3) / 4; x->hi = range - 1;
    size_t rows = 0;
    for (int s = 0; s < x->steps; s++) rows += (size_t)1 << 4 * s;
    x->near = rows;
    if (x->steps > 2) rows += ((size_t)x->hi >> 4) + 1;
    // for one byte each predicted value has its own rows; else they share a table, about four counters to a sample
    x->gbits = ilog2u((uint64_t)samples / 4); x->gbits = x->gbits < 6 ? 6 : x->gbits > 14 ? 14 : x->gbits;
    const size_t given = x->steps <= 2 ? (size_t)range * 17 : (size_t)1 << x->gbits;
    void *part[2];
    x->size[0] = rows * 64; x->size[1] = given * 32;
    x->mem = tables_new(2, x->size, part); x->common = part[0]; x->given = part[1];
    for (size_t i = 0; i < rows * 16; i++) x->common[i] = 1u << 31;
    for (size_t i = 0; i < given * 16; i++) x->given[i] = 1u << 15;
    for (int a = 0; a < PX_ACTS; a++) {
        for (int k = 0; k < 4; k++) { x->share[a][k] = 0.25f; x->ratio[a][k] = 0.3f; }
        x->far[a] = 2000;
        for (int s = 0; s < 5; s++) for (int d = 0; d < 4; d++) { x->mix[a][s][d] = 1.0f; x->mix[a][s][4 + d] = x->mix[a][s][8 + d] = 0.05f; }
    }
}
static void px_free(Pixels *x) { free(x->mem); }
static void px_fork(Pixels *x, const Pixels *from) {      // the same once more, to go on on its own
    void *part[2];
    *x = *from;
    x->mem = tables_new(2, from->size, part); x->common = part[0]; x->given = part[1];
    memcpy(x->common, from->common, from->size[0]); memcpy(x->given, from->given, from->size[1]);
}

#ifdef __AVX512F__
PX_LINE PxF px_min(PxF a, PxF b) { return (PxF)_mm512_min_ps((__m512)a, (__m512)b); }          // a < b ? a : b
PX_LINE PxF px_max(PxF a, PxF b) { return (PxF)_mm512_max_ps((__m512)a, (__m512)b); }          // a > b ? a : b
PX_LINE PxI px_least(PxI a, PxI b) { return (PxI)_mm512_min_epi32((__m512i)a, (__m512i)b); }
#elif defined(__AVX2__)
// The compiler takes what compares or moves 64 bytes apart number by number if the processor has only 32, and also what cuts them in halves. So that is written out here. The rest it does
// in halves by itself.
PX_LINE __m256 px_half(PxF v, int k) { union { PxF v; __m256 h[2]; } u; u.v = v; return u.h[k]; }
PX_LINE PxF px_two(__m256 a, __m256 b) { union { PxF v; __m256 h[2]; } u; u.h[0] = a; u.h[1] = b; return u.v; }
PX_LINE __m256i px_ihalf(PxI v, int k) { union { PxI v; __m256i h[2]; } u; u.v = v; return u.h[k]; }
PX_LINE PxI px_itwo(__m256i a, __m256i b) { union { PxI v; __m256i h[2]; } u; u.h[0] = a; u.h[1] = b; return u.v; }
PX_LINE PxF px_spread(float v) { const __m256 a = _mm256_set1_ps(v); return px_two(a, a); }
PX_LINE PxF px_min(PxF a, PxF b) { return px_two(_mm256_min_ps(px_half(a, 0), px_half(b, 0)), _mm256_min_ps(px_half(a, 1), px_half(b, 1))); }
PX_LINE PxF px_max(PxF a, PxF b) { return px_two(_mm256_max_ps(px_half(a, 0), px_half(b, 0)), _mm256_max_ps(px_half(a, 1), px_half(b, 1))); }
PX_LINE PxI px_least(PxI a, PxI b) { return px_itwo(_mm256_min_epi32(px_ihalf(a, 0), px_ihalf(b, 0)), _mm256_min_epi32(px_ihalf(a, 1), px_ihalf(b, 1))); }
#else
PX_LINE PxF px_min(PxF a, PxF b) { const PxI m = a < b; return (PxF)(((PxI)a & m) | ((PxI)b & ~m)); }
PX_LINE PxF px_max(PxF a, PxF b) { const PxI m = a > b; return (PxF)(((PxI)a & m) | ((PxI)b & ~m)); }
PX_LINE PxI px_least(PxI a, PxI b) { const PxI m = a < b; return (a & m) | (b & ~m); }
#endif
// Two halves as one.
#if defined(__AVX2__) && !defined(__AVX512F__)
#define PX_JOIN(a, b) px_two((__m256)(a), (__m256)(b))
#else
#define PX_JOIN(a, b) __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
#endif
// The sums of a and of b.
PX_LINE PxF4 px_sums(PxF a, PxF b) {
#if defined(__AVX2__) && !defined(__AVX512F__)
    const __m256 a0 = px_half(a, 0), a1 = px_half(a, 1), b0 = px_half(b, 0), b1 = px_half(b, 1);
    const PxF8 t = (PxF8)_mm256_permute2f128_ps(a0, b0, 0x20) + (PxF8)_mm256_permute2f128_ps(a0, b0, 0x31) + (PxF8)_mm256_permute2f128_ps(a1, b1, 0x20) + (PxF8)_mm256_permute2f128_ps(a1, b1, 0x31);
#else
    const PxF8 t = __builtin_shufflevector(a, b, 0, 1, 2, 3, 16, 17, 18, 19) + __builtin_shufflevector(a, b, 4, 5, 6, 7, 20, 21, 22, 23)
        + __builtin_shufflevector(a, b, 8, 9, 10, 11, 24, 25, 26, 27) + __builtin_shufflevector(a, b, 12, 13, 14, 15, 28, 29, 30, 31);
#endif
    const PxF4 lo = __builtin_shufflevector(t, t, 0, 1, 2, 3), hi = __builtin_shufflevector(t, t, 4, 5, 6, 7);
    const PxF4 u = __builtin_shufflevector(lo, hi, 0, 1, 4, 5) + __builtin_shufflevector(lo, hi, 2, 3, 6, 7);
    return u + __builtin_shufflevector(u, u, 1, 0, 3, 2);
}
#if defined(__AVX2__) && !defined(__AVX512F__)
#define PX_ALL(v) px_spread(v)
#define PX_BY(v) px_spread(v)       // one number that all of a vector meets
#else
#define PX_ALL(v) ((PxF){0} + (v))
#define PX_BY(v) (v)
#endif
// The numbers of a, or of a and then b, at the places i.
#if defined(__AVX2__) && !defined(__AVX512F__)
PX_LINE __m256 px_pick8(__m256 a, __m256 b, __m256i i) {
    return _mm256_blendv_ps(_mm256_permutevar8x32_ps(a, i), _mm256_permutevar8x32_ps(b, i), _mm256_castsi256_ps(_mm256_slli_epi32(i, 28)));
}
PX_LINE PxF px_pick(PxF a, PxI i) {
    const __m256 lo = px_half(a, 0), hi = px_half(a, 1);
    return px_two(px_pick8(lo, hi, px_ihalf(i, 0)), px_pick8(lo, hi, px_ihalf(i, 1)));
}
PX_LINE __m256 px_pick28(PxF a, PxF b, __m256i i) {
    return _mm256_blendv_ps(px_pick8(px_half(a, 0), px_half(a, 1), i), px_pick8(px_half(b, 0), px_half(b, 1), i), _mm256_castsi256_ps(_mm256_slli_epi32(i, 27)));
}
PX_LINE PxF px_pick2(PxF a, PxF b, PxI i) { return px_two(px_pick28(a, b, px_ihalf(i, 0)), px_pick28(a, b, px_ihalf(i, 1))); }
PX_LINE PxF px_lohi(PxF a, PxF b) { return px_two(px_half(a, 0), px_half(b, 1)); }
#else
PX_LINE PxF px_pick(PxF a, PxI i) { return __builtin_shuffle(a, i); }
PX_LINE PxF px_pick2(PxF a, PxF b, PxI i) { return __builtin_shuffle(a, b, i); }
PX_LINE PxF px_lohi(PxF a, PxF b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 24, 25, 26, 27, 28, 29, 30, 31); }      // the first half of a, the second of b
#endif
// log2(a / b), within 0.01
PX_LINE PxF px_logit(PxF a, PxF b) {
    const PxI low = (PxI)(PxU){0} + 0x7fffff, one = (PxI)(PxU){0} + 0x3f800000;
    const PxF ma = (PxF)(((PxI)a & low) | one), mb = (PxF)(((PxI)b & low) | one);
    return __builtin_convertvector((PxI)a - (PxI)b, PxF) * 0x1p-23f + (ma - mb) * (3.0f - (ma + mb)) * 0.34375f;
}
// 2^d for d from -14 to 14
PX_LINE PxF px_exp(PxF d) {
    const PxI whole = __builtin_convertvector(d + 64.0f, PxI) - 64;
    const PxF f = d - __builtin_convertvector(whole, PxF), t = (f * 0.34375f + 0.65625f) * f + 1.0f;
    return (PxF)((PxI)t + (whole << 23));
}
// The mass between an expert's center and the distances u, in units of its width.
PX_LINE PxF px_cut(PxF u) {
    const PxI sign = (PxI)(PxU){0} + (int32_t)0x80000000;
    const PxF y = px_min((PxF)((PxI)u & ~sign) + 1.0f, PX_ALL(255.99f));
    const PxI i = (PxI)y >> 21;
    return (PxF)((PxI)(px_pick2(PX.cut[0][0], PX.cut[0][1], i) + px_pick2(PX.cut[1][0], PX.cut[1][1], i) * y) | ((PxI)u & sign));
}

// The cuts M with the first and those above the largest value set.
PX_LINE PxF px_most(PxF M, PxF T, int most, float low) {
#ifdef __AVX512F__
    return (PxF)_mm512_mask_mov_ps(_mm512_mask_mov_ps((__m512)M, (__mmask16)(0xfffe << most), (__m512)T), 1, _mm512_set1_ps(low));
#elif defined(__AVX2__)
    const __m256i n = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), k = _mm256_set1_epi32(most);
    const __m256 a = _mm256_blendv_ps(px_half(M, 0), px_half(T, 0), _mm256_castsi256_ps(_mm256_cmpgt_epi32(n, k)));
    const __m256 b = _mm256_blendv_ps(px_half(M, 1), px_half(T, 1), _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(8)), k)));
    return px_two(_mm256_blend_ps(a, _mm256_set1_ps(low), 1), b);
#else
    for (int i = most + 1; i < 16; i++) M[i] = T[i];
    M[0] = low;
    return M;
#endif
}

PX_LINE PxF8 px_cut8(PxF8 u) {                      // for 8 at once
#if defined(__AVX2__) && !defined(__AVX512F__)
    return (PxF8)px_half(px_cut(px_two((__m256)u, (__m256)u)), 0);
#else
    const PxF t = px_cut(__builtin_shufflevector(u, u, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1));
    return __builtin_shufflevector(t, t, 0, 1, 2, 3, 4, 5, 6, 7);
#endif
}
typedef int32_t PxI4 __attribute__((vector_size(16)));
typedef uint32_t PxU4 __attribute__((vector_size(16)));
PX_LINE PxF4 px_size(PxF4 v) { return (PxF4)((PxI4)v & 0x7fffffff); }

// Codes one sample. v: what it is, from 0 to hi (ignored when decoding); center: the experts' values, near: their errors nearby;
// act: how much goes on here; pred: the best single prediction.
PX_LINE int px_code(Pixels *x, Coder *c, int v, PxF4 center, PxF4 near, int act, int pred, const int wide) {
    static const PxI LO = {0, 0, 0, 8, 0, 4, 8, 12, 0, 2, 4, 6, 8, 10, 12, 14}, MID = {0, 8, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15},
        HI = {0, 16, 8, 16, 4, 8, 12, 16, 2, 4, 6, 8, 10, 12, 14, 16}, D0 = {0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const PxF J = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const PxF4 WIDE = {PX_W1, PX_W1, 1, 1};
    PxF4 share, ratio;
    memcpy(&share, x->share[act], 16); memcpy(&ratio, x->ratio[act], 16);
    const PxF4 inv = 1.0f / (near * ratio * WIDE);
    const PxF4 ci = center * inv;
#if defined(__AVX2__) && !defined(__AVX512F__)
    #define SPREAD(v, k) px_spread(v[k])
#else
    #define SPREAD(v, k) __builtin_shufflevector(v, v, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k)
#endif
    const PxF inv0 = SPREAD(inv, 0), inv1 = SPREAD(inv, 1), inv2 = SPREAD(inv, 2), inv3 = SPREAD(inv, 3);
    const PxF ci0 = SPREAD(ci, 0), ci1 = SPREAD(ci, 1), ci2 = SPREAD(ci, 2), ci3 = SPREAD(ci, 3);
    #undef SPREAD
    const float *const part = x->share[act];
    float cuts[17] __attribute__((aligned(64))), low = -0.5f, high = 0.5f;
    int at = 0, s = 0, window = 0, first = 0;                // the value's bits so far
    size_t row = 0;                                 // where the counters of this step begin
    if (wide) {
        // more than a byte: mostly two half bytes will do, which say where it is in a window of 256 values
        const int last = (x->hi >> 4) - 15;
        at = ((pred + 8) >> 4) - 8;
        at = at < 0 ? 0 : at > last ? last : at;
        first = at;
        if (x->far[act] >= PX_FAR || code_p(c, (unsigned)(v - (at << 4)) >= 256, &x->far[act], 5)) at = 0;
        else { window = 1; s = x->steps - 2; row = x->near; }
    }
    const int steps = wide ? x->steps : x->steps < 2 ? 1 : 2;
#pragma GCC unroll 4
    for (; s < steps; s++) {
        const int sh = 4 * (steps - 1 - s), base = at << (window ? 4 : sh + 4);
        // the mixture's mass below each of the 16 cuts
        const PxF e = J * PX_BY((float)(1 << sh)) + PX_BY((float)base - 0.5f);
        #define PART(k) px_cut(e * inv##k - ci##k) * PX_BY(part[k])
        PxF M = (PART(0) + PART(1)) + (PART(2) + PART(3));
        #undef PART
        // what is beyond the largest value never comes; and the outermost cuts are known
        const int most = !window && at == x->hi >> (sh + 4) ? x->hi >> sh & 15 : 15;
        const PxF T = PX_ALL(high);
        M = px_most(M, T, most, low);
        const PxF mid = px_pick(M, MID);
        PxF up = px_pick2(M, T, HI) - mid, dn = mid - px_pick(M, LO);
        const PxF least = px_max((up + dn) * 1e-4f, PX_ALL(PX_NOISE));  // far out both are only what the sums were rounded by, and may be below 0
        up = px_max(up, least); dn = px_max(dn, least);
        // the counters
        uint32_t *const cp = x->common + (row + (size_t)at) * 16;
        uint16_t *const gp = x->given + 16 * (!wide ? (size_t)pred * 17 + (s ? 1 + (size_t)at : 0)
            : (((uint32_t)pred * 0x9E3779B1u ^ ((uint32_t)at + (uint32_t)row + 1) * 0x85EBCA6Bu) * 0x2C1B3C6Du) >> (32 - x->gbits));
        PxU cv; PxH gh;
        memcpy(&cv, cp, 64); memcpy(&gh, gp, 32);
        const PxU gv = __builtin_convertvector(gh, PxU);
        const PxF pc = __builtin_convertvector((PxI)(cv >> 5), PxF) * 0x1p-27f, pg = __builtin_convertvector((PxI)(gv >> 4), PxF) * 0x1p-12f + 0x1p-13f;
        // the three together
        const PxF i0 = px_logit(up, dn), i1 = px_logit(pc, 1.0f - pc), i2 = px_logit(pg, 1.0f - pg);
        PxF w;
        float *const wp = x->mix[act][window ? 4 : s];
        memcpy(&w, wp, 64);
        PxF d = (i0 * px_pick(w, D0) + i1 * px_pick(w, D0 + 4)) + i2 * px_pick(w, D0 + 8);
        d = px_max(px_min(d, PX_ALL(14.0f)), PX_ALL(-14.0f));
        const PxF od = px_exp(d), p = od / (od + 1.0f);
        int32_t odds[16] __attribute__((aligned(64)));
        *(PxI *)odds = __builtin_convertvector(p * 4094.0f, PxI) + 1;
        // the bits
        const int half = window ? (v >> 4) - at : v >> sh & 15;
        int k = 1;
#pragma GCC unroll 4
        for (int z = 3; z >= 0; z--) {
            k = k * 2 + code(c, half >> z & 1, odds[k]);
        }
        int h = k & 15;
        h = h > most ? most : h;                    // only if it is damaged
        // what they teach
        const PxI path = PX.path[h], way = PX.way[h];
        const PxF er = (PX.was[h] - px_pick(p, path)) * PX_MIXES;
        w += er * px_lohi(px_pick2(i0, i1, path), px_pick(i2, path));
        memcpy(wp, &w, 64);
        const PxF aim = PX.aim[h];
        const PxI nc = (PxI)(cv & 31), ng = (PxI)(gv & 15);
        PxF tc = (pc + (aim - pc) * px_pick2(PX.rate[0], PX.rate[1], nc)) * 0x1p27f, tg = (pg + (aim - pg) * px_pick(PX.rate[0], ng)) * 0x1p12f;
        tc = px_max(px_min(tc, PX_ALL(0x1p27f - 64)), PX_ALL(64.0f)); tg = px_min(tg, PX_ALL(4095.0f));
        const PxI cn = __builtin_convertvector(tc, PxI) << 5 | px_least(nc + 1, (PxI){0} + PX_FULL), gn = __builtin_convertvector(tg, PxI) << 4 | px_least(ng + 1, (PxI){0} + 15);
        cv = (PxU)((cn & way) | ((PxI)cv & ~way));
        gh = __builtin_convertvector((PxU)((gn & way) | ((PxI)gv & ~way)), PxH);
        memcpy(cp, &cv, 64); memcpy(gp, &gh, 32);
        *(PxF *)cuts = M; cuts[16] = high;
        low = cuts[h]; high = cuts[h + 1];
        row = window ? x->near - ((size_t)1 << 4 * (steps - 1)) : row + ((size_t)1 << 4 * s);
        const int now = window ? at + h : at << 4 | h, guess = pred >> sh;
        window = 0;
        if (!c->dec) at = v >> sh;
        else if (s + 1 < steps && now == guess) { __asm__ volatile(""); at = guess; }       // the next step begins before this one is known, if it is what the
        else { __asm__ volatile(""); at = now; }                                            // prediction says: a jump, which the empty asm keeps
    }
    if (wide && x->far[act] >= PX_FAR) { uint16_t *const f = &x->far[act]; if ((unsigned)(at - (first << 4)) >= 256) *f += (65535 - *f) >> 5; else *f -= *f >> 5; }
    // which experts had it right
    const PxF4 off = (float)at - center, a = (off - 0.5f) * inv, b = (off + 0.5f) * inv;
    const PxF8 both = px_cut8(__builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7));
    const PxF4 mass = share * ((__builtin_shufflevector(both, both, 4, 5, 6, 7) - __builtin_shufflevector(both, both, 0, 1, 2, 3)) + 1e-7f);
    share += (mass * ((1.0f - 4 * PX_SOME) / ((mass[0] + mass[1]) + (mass[2] + mass[3]))) + PX_SOME - share) * PX_SHARES;
    ratio += (px_size(off) + 0.05f - ratio * near) / (near + 1.0f) * PX_WIDTHS;
    memcpy(x->share[act], &share, 16); memcpy(x->ratio[act], &ratio, 16);
    return at;
}
