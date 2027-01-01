#pragma once
// Pictures of few colors, a byte for each pixel: charts, drawings, screens.
//
// A pixel there is nearly always the color at its left or the one above it, so these two are asked for, and only what is neither gets its color named, bit by bit. That takes about one
// decision for a pixel instead of up to eight, and each decision learns from whole pixels. Where 16 pixels would go on in a flat stretch, one question settles all of them.
#include "bitcm.h"
#include "mix8.h"

enum { AK_N = 8, AK_AT_ONCE = 16, AK_LEAST = 80, AK_MOST = 255 };        // inputs of a decision; pixels a row, at least; how long a counter remembers
#define AK_FEWEST 4096     // pixels
#ifndef AK_DEEPEST
#define AK_DEEPEST 6       // bits of a color
#endif
#ifndef AK_LARGEST
#define AK_LARGEST 18
#endif
#ifndef AK_THIN
#define AK_THIN 1
#endif
#ifndef AK_KEEP
#define AK_KEEP 4         // eighths
#endif
#ifndef AK_OFTEN
#define AK_OFTEN 5
#endif
#ifndef AK_LR
#define AK_LR 0.01f
#endif
#ifndef AK_NAMES
#define AK_NAMES 0.01f
#endif
#ifndef AK_W
#define AK_W 0.125f
#endif
#ifndef AK_V
#define AK_V 0.1f
#endif
typedef struct {
    float ask[2][1024][AK_N] __attribute__((aligned(32))), name[2][1024][AK_N] __attribute__((aligned(32)));
    uint16_t often[1024][33];
    int bits, lines, places;                            // of the tables, as powers of 2
    uint32_t *t, *names, as[16][2][2];                  // counters: 22 bits for the probability of a yes or a one, 10 for how often it was asked. As 1/2 is stored as 0, memory that is never used costs nothing
    int32_t *last;                                      // where such surroundings stood last
    uint8_t *down;                                      // for how many rows the color above has stood, by column
} Asked;

static int ak_room(int64_t n, int64_t T, size_t size[4]) {                  // the tables for so many pixels
    int b = 10;
    while (b < AK_LARGEST && n >> (b + AK_THIN)) b++;
    size[0] = ((size_t)AK_N << b) * 2 * sizeof(uint32_t); size[1] = ((size_t)AK_N << (b - 3)) * 16 * sizeof(uint32_t); size[2] = sizeof(int32_t) << b; size[3] = (size_t)T;
    return b;
}
static Asked *ak_new(int64_t n, int64_t T) {
    size_t size[4];
    const int b = ak_room(n, T, size);
    uint8_t *const p = bi_room(sizeof(Asked) + 64 + size[0] + size[1] + size[2] + size[3]);
    Asked *const m = (Asked *)p;
    m->bits = b; m->lines = b - 3; m->places = b;
    m->names = (uint32_t *)(p + ((sizeof(Asked) + 63) & ~(size_t)63)); m->t = m->names + size[1] / 4; m->last = (int32_t *)(m->t + size[0] / 4); m->down = (uint8_t *)m->last + size[2];
    for (int s = 0; s < 2; s++) for (int i = 0; i < 1024; i++) for (int j = 0; j < AK_N; j++) { m->ask[s][i][j] = AK_W; m->name[s][i][j] = AK_V; }
    for (int i = 0; i < 1024; i++) for (int j = 0; j < 33; j++) m->often[i][j] = (uint16_t)(squash(j < 32 ? 128 * j - 2048 : 2047) << 4);
    return m;
}
// One decision by eight counters and the sum of two sets of weights. The arithmetic is the same to the last bit on every processor.
static __attribute__((always_inline)) inline int ak_bit(Coder *c, int bit, uint32_t *const *at, float *v, float *w, uint16_t *often, const float lr) {
    const float rate = lr * (0.69314718f / 4096);
#ifdef MX_ANY
    const __m256i s = _mm256_xor_si256(_mm256_setr_epi32((int)*at[0], (int)*at[1], (int)*at[2], (int)*at[3], (int)*at[4], (int)*at[5], (int)*at[6], (int)*at[7]), _mm256_set1_epi32((int)BI_HALF));
    const __m256i prob = _mm256_srli_epi32(s, 10), cnt = _mm256_and_si256(s, _mm256_set1_epi32(1023));
    const __m256 pf = _mm256_cvtepi32_ps(prob), p1 = _mm256_add_ps(pf, _mm256_set1_ps(M8_EDGE)), p0 = _mm256_sub_ps(_mm256_set1_ps((1 << 22) + 2 * M8_EDGE), p1);
    const __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(p0))), _mm256_set1_ps(0x1p-23f)), a = _mm256_load_ps(v), b = _mm256_load_ps(w);
    const __m256 y = _mm256_mul_ps(_mm256_add_ps(a, b), x);
    const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
    int dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_shuffle_ps(y2, y2, 1))) * 177.445678f);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = squash(dx), j = (dx + 2048) >> 7, f = (dx + 2048) & 127;
    // how often it was a yes where the counters said about this much
    const int said = (int)((uint32_t)(often[j] * (128 - f) + often[j + 1] * f) >> 11), last = (AK_KEEP * p + (8 - AK_KEEP) * said) >> 3;
    bit = code(c, bit, last < 1 ? 1 : last > 4095 ? 4095 : last);
    uint16_t *const o = &often[j + (f > 63)];
    *o = (uint16_t)(*o + (((bit ? 65535 : 0) - *o) >> AK_OFTEN));
    const __m256 e = _mm256_set1_ps((float)((bit << 12) - p) * rate);
    _mm256_store_ps(v, _mm256_fmadd_ps(x, e, a)); _mm256_store_ps(w, _mm256_fmadd_ps(x, e, b));
    const __m256 step = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(bit ? (1 << 22) - 1 : 0), pf), _mm256_add_ps(_mm256_cvtepi32_ps(cnt), _mm256_set1_ps(1.5f)));
    const __m256i np = _mm256_add_epi32(prob, _mm256_cvttps_epi32(step)), nn = _mm256_min_epi32(_mm256_add_epi32(cnt, _mm256_set1_epi32(1)), _mm256_set1_epi32(AK_MOST));
    uint32_t to[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)to, _mm256_xor_si256(_mm256_or_si256(_mm256_slli_epi32(np, 10), nn), _mm256_set1_epi32((int)BI_HALF)));
    for (int j = 0; j < 8; j++) *at[j] = to[j];
#else
    uint32_t s[8];
    float x[8];
    volatile float y[8];                                // volatile: each step is rounded by itself, as above
    for (int j = 0; j < 8; j++) {
        s[j] = *at[j] ^ BI_HALF;
        const float p1 = (float)(s[j] >> 10) + M8_EDGE, p0 = ((1 << 22) + 2 * M8_EDGE) - p1;
        int32_t b1, b0;
        memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
        x[j] = (float)(b1 - b0) * 0x1p-23f;
    }
    for (int j = 0; j < 8; j++) { y[j] = v[j] + w[j]; y[j] = y[j] * x[j]; }
    for (int h = 4; h; h >>= 1) for (int j = 0; j < h; j++) y[j] = y[j] + y[j + h];
    int dx = (int)(y[0] * 177.445678f);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = squash(dx), j = (dx + 2048) >> 7, f = (dx + 2048) & 127;
    // how often it was a yes where the counters said about this much
    const int said = (int)((uint32_t)(often[j] * (128 - f) + often[j + 1] * f) >> 11), last = (AK_KEEP * p + (8 - AK_KEEP) * said) >> 3;
    bit = code(c, bit, last < 1 ? 1 : last > 4095 ? 4095 : last);
    uint16_t *const o = &often[j + (f > 63)];
    *o = (uint16_t)(*o + (((bit ? 65535 : 0) - *o) >> AK_OFTEN));
    const volatile float e = (float)((bit << 12) - p) * rate;
    for (int j = 0; j < 8; j++) { v[j] = fmaf(x[j], e, v[j]); w[j] = fmaf(x[j], e, w[j]); }
    for (int j = 7; j >= 0; j--) {
        const int q = (int)(s[j] >> 10), k = (int)(s[j] & 1023);
        const volatile float step = (float)((bit ? (1 << 22) - 1 : 0) - q) / ((float)k + 1.5f);
        *at[j] = ((uint32_t)(q + (int)step) << 10 | (uint32_t)(k + 1 < AK_MOST ? k + 1 : AK_MOST)) ^ BI_HALF;
    }
#endif
    return bit;
}
static __attribute__((always_inline)) inline uint64_t ak_hash(uint64_t v, int bits) { return ((v ^ v >> 32) * 0x9E3779B97F4A7C15ull) >> (64 - bits); }
static __attribute__((always_inline)) inline int ak_same(const uint8_t *p, int n, uint8_t v) {      // are these 8 n bytes all v?
    uint64_t d = 0, x, all = v * 0x0101010101010101ull;
    for (int i = 0; i < n; i++) { memcpy(&x, p + 8 * i, 8); d |= x ^ all; }
    return !d;
}
// Codes n pixels in rows of T, or decodes them. T is at least AK_LEAST. The highest byte is below 1 << deep.
static __attribute__((always_inline)) inline void ak_run(Coder *coder, uint8_t *data, int64_t n, int64_t T, const int deep, const int dec) {
    static const uint64_t K1 = 0xD6E8FEB86659FD93ull, K2 = 0xA0761D6478BD642Full, K3 = 0xE7037ED1A0B428DBull, K4 = 0x8EBC6AF09C88C6E3ull;
    Asked *const m = ak_new(n, T);
    const int64_t pad = 3 * T + 16;
    uint8_t *const all = got(calloc(1, (size_t)(pad + n + 64))), *const b = all + pad;      // white before the first row and behind the last pixel
    if (!dec) memcpy(b, data, (size_t)n);
    Coder local = *coder, *const c = &local;
    local.dec = dec;
    uint16_t flat[4] = {64000, 40000, 40000, 32768};
    int hist = 0, len = 0;
    int64_t col = 0, until = 0, match = 0;
    for (int64_t i = 0; i < n && !(dec && coder_over(c)); i++, col++) {
        uint8_t *const q = b + i;
        if (col == T) col = 0;
        const uint8_t w = q[-1];
        if (w == q[-2] && w == q[-3] && i >= until && col + AK_AT_ONCE <= T && i + AK_AT_ONCE <= n && w == q[-T - 1] && w == q[-2 * T - 1]) {
            uint64_t x0, x1;
            memcpy(&x0, q - T + 9, 8); memcpy(&x1, q - 2 * T + 9, 8);
            if (!((x0 ^ w * 0x0101010101010101ull) | (x1 ^ w * 0x0101010101010101ull)) && ak_same(q - T, 2, w) && ak_same(q - 2 * T, 2, w)) {
                const int same = code_p(c, dec ? 0 : ak_same(q, 2, w), &flat[hist], 5);
                hist = (hist << 1 | !same) & 3;
                until = i + AK_AT_ONCE;
                if (same) {
                    if (dec) memset(q, w, AK_AT_ONCE);
                    for (int k = 0; k < AK_AT_ONCE; k++) m->down[col + k] += m->down[col + k] < 255;
                    len = 0;
                    i += AK_AT_ONCE - 1; col += AK_AT_ONCE - 1;
                    continue;
                }
            }
        }
        uint64_t L, A, B;                               // the 8 pixels before; in the row above and in the one above that, from 3 before to 4 behind
        memcpy(&L, q - 8, 8); memcpy(&A, q - T - 3, 8); memcpy(&B, q - 2 * T - 3, 8);
        const uint8_t N = q[-T], n3 = q[-3 * T], nw = q[-T - 1], ne = q[-T + 1], ww = q[-2], nn = q[-2 * T];
        const int down = m->down[col] = (uint8_t)(N == nn ? m->down[col] + (m->down[col] < 255) : 1);
        const uint32_t pat = (uint32_t)((w == N) | (N == nw) << 1 | (w == nw) << 2 | (N == ne) << 3 | (w == ww) << 4 | (N == nn) << 5 | (nw == q[-T - 2]) << 6 | (ne == q[-T + 2]) << 7);
        const uint64_t near = (L & 0xffff000000000000ull) * K1 + (A & 0x000000ffffff0000ull) * K2 + (B & 0x00000000ff000000ull) * K3, two = (uint64_t)w << 8 | N;
        const uint64_t wide = (L & 0xffffff0000000000ull) * K1 + (A & 0x0000ffffffffff00ull) * K2 + (B & 0x000000ffffff0000ull) * K3 + n3 * K4;
        // 45 pixels, with which a letter is known once its first rows are
        uint64_t a0, a1, b0, b1, c0, c1;
        memcpy(&a0, q - T - 6, 8); memcpy(&a1, q - T + 2, 8); memcpy(&b0, q - 2 * T - 6, 8); memcpy(&b1, q - 2 * T + 2, 8); memcpy(&c0, q - 3 * T - 5, 8); memcpy(&c1, q - 3 * T + 3, 8);
        const uint64_t more = ((a1 & 0xffffffffffull) | b1 << 40) * K1 + ((b1 >> 24 & 0xffff) | (c1 & 0xffffff) << 16) * K2, large = ((L * K1 ^ a0) * K2 ^ b0) * K3 ^ (more ^ c0) * K4;
        const uint64_t h[7] = {near, wide, (L >> 56) * K4 + (A & 0x0000ffffff000000ull) * K2, pat * K1, large, (two | (uint64_t)ne << 16 | (uint64_t)down << 24) * K2, (L >> 16) * K1};
        // where the same surroundings stood last
        int32_t *const place = m->last + ak_hash(wide + (L & 0x000000ff00000000ull) * K4 + (A & 0x00ff0000000000ffull) * K3, m->places);
        if (!len) { match = *place; len = match > 0; }
        *place = (int32_t)i;
        const int said = len ? b[match] : -1, long_ = len > 15 ? 15 : len;
        uint32_t *at[AK_N];
        int fresh = 0;
        for (int k = 0; k < 7; k++) { at[k] = m->t + (((size_t)k << m->bits) + ak_hash(h[k] + (uint64_t)k * K4, m->bits)) * 2; fresh += !*at[k]; }
        uint32_t unused = 0;
        const int s = dec ? 0 : *q;
        int is = -1;
        at[7] = len ? &m->as[long_][said == w][0] : &unused;
        const int kind = (nw == w) | (ne == w) << 1 | (said == w) << 2 | (w == N) << 3 | (N == nw) << 4 | (N == ne) << 5 | (w == ww) << 6;
        if (ak_bit(c, s == w, at, m->ask[0][kind], m->ask[1][fresh << 4 | long_], m->often[pat], AK_LR)) is = w;
        else if (w != N) {
            unused = 0;
            for (int k = 0; k < 7; k++) at[k]++;
            at[7] = len ? &m->as[long_][said == N][1] : &unused;
            if (ak_bit(c, s == N, at, m->ask[0][128 | (nw == N) | (ne == N) << 1 | (said == N) << 2 | (nw == w) << 3 | (N == nn) << 4 | (ne == w) << 5 | (w == ww) << 6], m->ask[1][128 | fresh << 4 | long_], m->often[256 | pat], AK_LR)) is = N;
        }
        if (is < 0) {
            const uint64_t e[AK_N] = {w, N | 1 << 16, two | 2 << 16, (uint64_t)N << 8 | ne | 3 << 16, (uint64_t)w << 8 | ww | 4 << 16, (uint64_t)N << 8 | nn | 5 << 16, (uint64_t)nw << 8 | ne | 6 << 16, (uint64_t)(said + 1) | (uint64_t)long_ << 9 | 7 << 16};
            uint32_t *line[AK_N];
            int t = 1;
            for (int k = deep - 1; k >= 0; k--) {
                if (k == deep - 1 || k == 3) for (int j = 0; j < AK_N; j++) line[j] = m->names + (((size_t)j << m->lines) + ak_hash((e[j] | (uint64_t)(k > 3 ? 0 : t) << 24) * K2, m->lines)) * 16;
                const int o = k > 3 ? t : (t & ((1 << (3 - k)) - 1)) | 1 << (3 - k);
                for (int j = 0; j < AK_N; j++) at[j] = line[j] + (o & 15);
                t = t << 1 | ak_bit(c, s >> k & 1, at, m->name[0][t], m->name[1][(fresh << 4 | long_) << 3 | k], m->often[512 | (w == N) << 8 | t], AK_NAMES);
            }
            is = t & ((1 << deep) - 1);
        }
        if (dec) *q = (uint8_t)is;
        if (len) { if (said == is) { len++; match++; } else len = 0; }
    }
    if (dec) memcpy(data, b, (size_t)n);
    free(all); bi_free(m);
    *coder = local;
}
static void ak_code(Coder *c, uint8_t *data, int64_t n, int64_t T, int deep) { if (c->dec) ak_run(c, data, n, T, deep, 1); else ak_run(c, data, n, T, deep, 0); }
