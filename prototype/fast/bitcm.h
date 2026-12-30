// Rows of bits: pages in black and white, masks, bitmaps. What a bit is depends on the bits around it, beside it and in the rows
// above, and not on the bytes that they were packed into, so here bits are coded and not bytes.
//
// Seven neighborhoods of 6 to 56 bits, some wide and some tall, each keep a probability for every pattern seen in them, and
// weights chosen by the eight nearest bits mix them. A byte in plain surroundings is one decision: plain as well? The shapes
// were searched for on rendered and imitated scanned pages that are not in the benchmark. A row is any number of bytes, and
// is the one that makes rows most alike.
#pragma once
#include "match.h"

#ifndef BI_LIM
#define BI_LIM 30
#endif
enum { BI_N = 8, BI_ROWS = 10, BI_MAX = 1024 };
// Each neighborhood has a table of 2^16 to 2^20 counters, by how much there is to code.
#ifndef BI_LEAST
#define BI_LEAST 16
#endif
#ifndef BI_LARGEST
#define BI_LARGEST 19
#endif
static inline int bi_bits(int64_t rows) { int b = BI_LEAST; while (b < BI_LARGEST && rows >> (b + 2)) b++; return b; }
#ifndef BI_LR
#define BI_LR 0.004f
#endif
// For each row above, the bits that each neighborhood has there: bit 15 is the column of the bit to be coded, bit 16 the one before.
static const uint32_t BI_MASK[BI_ROWS][BI_N] __attribute__((aligned(32))) = {
    {0x003f0000, 0x00030000, 0x00010000, 0x00ff0000, 0x000f0000, 0x000f0000, 0x003f0000, 0x00010000},
    {0x001ff800, 0x0003e000, 0x0001c000, 0x007fff00, 0x000ff800, 0x00018000, 0x001ffc00, 0x0000c000},
    {0x00000000, 0x0003e000, 0x0001c000, 0x0007f000, 0x0007f000, 0x00000000, 0x001ffc00, 0x00018000},
    {0x00000000, 0x0003e000, 0x00018000, 0x00000000, 0x0007f000, 0x00000000, 0x001ffc00, 0x00018000},
    {0x00000000, 0x0003e000, 0x00000000, 0x00000000, 0x0007f000, 0x00000000, 0x000ff800, 0x00018000},
    {0x00000000, 0x0001c000, 0x00000000, 0x00000000, 0x0007f000, 0x00000000, 0x0007f000, 0x00018000},
    {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x0007f000, 0x00000000, 0x00008000, 0x00018000},
    {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x0003e000, 0x00000000, 0x00000000, 0x00018000},
    {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x0001c000, 0x00000000, 0x00000000, 0x00018000},
    {0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00018000}};
static const uint32_t BI_MUL[BI_ROWS] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu, 0x165667B1u, 0xD6E8FEB9u, 0xA0761D65u, 0xE7037ED1u, 0x8EBC6AF1u, 0x589965CDu};

#define BI_HALF 0x80000000u
typedef struct {
    float w[256][BI_N] __attribute__((aligned(32)));
    int32_t rate[BI_LIM + 1];
    int bits;
    uint32_t t[] __attribute__((aligned(32)));        // the probability of a one, 16 bits, and how often it was used. As 1/2 is stored as 0, memory that is never used costs nothing
} Bi;

// The length of a row, or 0 if this is not rows of bits: mostly plain bytes, and rows much like the ones before.
static int bi_find(const uint8_t *in, int64_t n) {
    enum { MIN = 8, MAX = BI_MAX, SPAN = 1 << 13 };
    if (n < 1 << 14) return 0;
    int64_t plain = 0, looked = 0;
    for (int64_t i = 0; i < n; i += 7) { plain += in[i] == 0 || in[i] == 255; looked++; }
    if (plain * 2 < looked || plain == looked) return 0;
    // where the bytes are most mixed there is most to see
    int64_t at = MAX, most = -1;
    for (int64_t s = MAX; s + SPAN <= n; s += SPAN) {
        int64_t mixed = 0;
        for (int64_t i = s; i < s + SPAN; i++) mixed += in[i] != in[i - 1];
        if (mixed > most) { most = mixed; at = s; }
    }
    int64_t least = INT64_MAX, all = 0;
    int L = 0;
    for (int lag = MIN; lag <= MAX; lag++) {
        int64_t differ = 0;
        for (int64_t i = at; i < at + SPAN; i += 8) {
            uint64_t a, b;
            memcpy(&a, in + i, 8); memcpy(&b, in + i - lag, 8);
            differ += __builtin_popcountll(a ^ b);
        }
        all += differ;
        if (differ < least) { least = differ; L = lag; }
    }
    return least * 2 * (MAX - MIN + 1) < all ? L : 0;
}

static __attribute__((always_inline)) inline uint64_t bi_load(const uint8_t *buf, int64_t i) {   // the 8 bytes at i, those before the start being 0
    uint64_t v = 0;
    if (i >= 0) { memcpy(&v, buf + i, 8); return __builtin_bswap64(v); }
    for (int k = 0; k < 8; k++) v = v << 8 | (i + k >= 0 ? buf[i + k] : 0);
    return v;
}

static void *bi_room(size_t size) {                   // of zeros, from a multiple of 64 on; the place before says where it really begins
    uint8_t *const p = got(calloc(1, size + 128)), *const q = (uint8_t *)(((uintptr_t)p + 127) & ~(uintptr_t)63);
    memcpy(q - sizeof p, &p, sizeof p);
    return q;
}
static void bi_free(void *q) { void *p; memcpy(&p, (uint8_t *)q - sizeof p, sizeof p); free(p); }
static Bi *bi_new(int64_t rows) {                     // for so many bytes
    const int bits = bi_bits(rows);
    Bi *const m = bi_room(sizeof(Bi) + ((size_t)BI_N << bits) * sizeof(uint32_t));
    m->bits = bits;
    for (int i = 0; i < 256; i++) for (int j = 0; j < BI_N; j++) m->w[i][j] = 0.15f;
    for (int i = 0; i <= BI_LIM; i++) m->rate[i] = 327680 / (10 * i + 16);
    return m;
}
// Is all white around this byte, or all black?
static __attribute__((always_inline)) inline int bi_plain(const uint64_t *win, uint32_t all) {
    return !(((uint32_t)win[0] ^ all) & 0x3f) && !(((uint32_t)(win[1] >> 12) ^ all) & 0xffff) && !(((uint32_t)(win[2] >> 14) ^ all) & 0xfff);
}
// Codes a byte: win has each row's bits from 16 before it to 23 after its start, and gets those of the byte.
static __attribute__((always_inline)) inline void bi_byte(Bi *m, Coder *c, uint64_t *win, const int byte) {
    const float lr = BI_LR * (0.69314718f / 4096);
    for (int k = 0; k < 8; k++) {
        uint32_t v[BI_ROWS];
        v[0] = (uint32_t)win[0] << 16;
        for (int r = 1; r < BI_ROWS; r++) v[r] = (uint32_t)(win[r] >> (8 - k));
        const uint32_t near = (v[0] >> 16 & 7) | (v[1] >> 13 & 15) << 3 | (v[2] >> 15 & 1) << 7;
        float *w = m->w[near];
        uint32_t at[BI_N] __attribute__((aligned(32)));
        int dx;
#ifdef MX_ANY
        __m256i h = _mm256_setzero_si256();
#pragma GCC unroll 10
        for (int r = BI_ROWS - 1; r >= 0; r--) h = _mm256_add_epi32(h, _mm256_mullo_epi32(_mm256_and_si256(_mm256_set1_epi32((int)v[r]), _mm256_load_si256((const __m256i *)BI_MASK[r])), _mm256_set1_epi32((int)BI_MUL[r])));
        h = _mm256_add_epi32(_mm256_srl_epi32(h, _mm_cvtsi32_si128(32 - m->bits)), _mm256_sll_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm_cvtsi32_si128(m->bits)));
        _mm256_store_si256((__m256i *)at, h);
        const __m256i s = _mm256_xor_si256(_mm256_i32gather_epi32((const int *)m->t, h, 4), _mm256_set1_epi32((int)BI_HALF)), p16 = _mm256_srli_epi32(s, 16), cnt = _mm256_and_si256(s, _mm256_set1_epi32(0xffff));
        const __m256 p1 = _mm256_add_ps(_mm256_cvtepi32_ps(p16), _mm256_set1_ps(0.5f)), p0 = _mm256_sub_ps(_mm256_set1_ps(65536.0f), p1);
        __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(p0))), _mm256_set1_ps(0x1p-23f));
        const __m256 vw = _mm256_load_ps(w), y = _mm256_mul_ps(vw, x);
        const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
        dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_shuffle_ps(y2, y2, 1))) * 177.445678f);
#else
        float x[BI_N], y[BI_N];
        for (int j = 0; j < BI_N; j++) {
            uint32_t h = 0;
            for (int r = 0; r < BI_ROWS; r++) h += (v[r] & BI_MASK[r][j]) * BI_MUL[r];
            at[j] = (h >> (32 - m->bits)) + ((uint32_t)j << m->bits);
            const float p1 = (float)((m->t[at[j]] ^ BI_HALF) >> 16) + 0.5f, p0 = 65536.0f - p1;
            int32_t b1, b0;
            memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
            x[j] = (float)(b1 - b0) * 0x1p-23f;
        }
        for (int j = 0; j < BI_N; j++) { const volatile float r = w[j] * x[j]; y[j] = r; }   // volatile: rounded here
        for (int q = BI_N / 2; q; q >>= 1) for (int j = 0; j < q; j++) y[j] += y[j + q];
        dx = (int)(y[0] * 177.445678f);
#endif
        dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
        const int p = squash(dx), bit = code(c, byte >> (7 - k) & 1, p);
        const float e = (float)((bit << 12) - p) * lr;
#ifdef MX_ANY
        _mm256_store_ps(w, _mm256_fmadd_ps(x, _mm256_set1_ps(e), vw));
        const __m256i d = _mm256_mullo_epi32(_mm256_sub_epi32(_mm256_set1_epi32(bit ? 65535 : 0), p16), _mm256_i32gather_epi32(m->rate, cnt, 4));
        __m256i np = _mm256_add_epi32(p16, _mm256_srai_epi32(_mm256_add_epi32(d, _mm256_set1_epi32(1 << 14)), 15));
        np = _mm256_min_epi32(_mm256_max_epi32(np, _mm256_set1_epi32(40)), _mm256_set1_epi32(65495));
        uint32_t to[BI_N] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)to, _mm256_or_si256(_mm256_slli_epi32(np, 16), _mm256_min_epi32(_mm256_add_epi32(cnt, _mm256_set1_epi32(1)), _mm256_set1_epi32(BI_LIM))));
        for (int j = 0; j < BI_N; j++) m->t[at[j]] = to[j] ^ BI_HALF;
#else
        for (int j = 0; j < BI_N; j++) w[j] = fmaf(x[j], e, w[j]);
        for (int j = 0; j < BI_N; j++) {
            const int cnt = (int)(m->t[at[j]] & 0xffff), o = (int)((m->t[at[j]] ^ BI_HALF) >> 16);
            int np = o + ((((bit ? 65535 : 0) - o) * m->rate[cnt] + (1 << 14)) >> 15);
            np = np < 40 ? 40 : np > 65495 ? 65495 : np;
            m->t[at[j]] = ((uint32_t)np << 16 | (uint32_t)(cnt < BI_LIM ? cnt + 1 : BI_LIM)) ^ BI_HALF;
        }
#endif
        win[0] = win[0] << 1 | (uint64_t)bit;
    }
}
// Codes the n bytes of buf in rows of L, or decodes them into it. L is from 8 to BI_MAX.
static __attribute__((always_inline)) inline void bi_run(Coder *coder, uint8_t *buf, int64_t n, int L, const int dec) {
    Bi *const m = bi_new(n);
    uint16_t plain[2] = {60000, 60000};
    Coder local = *coder, *const c = &local;
    local.dec = dec;
    // (a test in the loop itself, however rare, cost 18%)
    for (int64_t i = 0, to; i < n && !(dec && coder_over(c)); i = to) for (to = n - i > 1024 ? i + 1024 : n; i < to; i++) {
        // each row's bits from 16 before this byte to 23 after its start; those not known yet are never asked for
        uint64_t win[BI_ROWS];
        win[0] = i >= 2 ? (uint64_t)(buf[i - 2] << 8 | buf[i - 1]) : i ? buf[0] : 0;
        for (int r = 1; r < BI_ROWS; r++) win[r] = bi_load(buf, i - 2 - (int64_t)r * L) >> 24;
        const uint32_t before = (uint32_t)win[0] & 1, all = 0 - before;
        if (bi_plain(win, all)) {
            const int same = code_p(c, dec ? 0 : buf[i] == (uint8_t)all, &plain[before], 6);
            if (same) { if (dec) buf[i] = (uint8_t)all; continue; }
        }
        bi_byte(m, c, win, dec ? 0 : buf[i]);
        if (dec) buf[i] = (uint8_t)win[0];
    }
    bi_free(m);
    *coder = local;
}
static void bi_code(Coder *c, uint8_t *buf, int64_t n, int L) { if (c->dec) bi_run(c, buf, n, L, 1); else bi_run(c, buf, n, L, 0); }

// One row of a picture that lies in memory of its own, `step` bytes to a row, with at least 10 rows above, 2 bytes in front and 6 behind that are white.
static __attribute__((always_inline)) inline void bi_row(Bi *m, uint16_t *plain, Coder *c, uint8_t *row, int R, int64_t step, const int dec) {
    Coder local = *c;
    local.dec = dec;
    for (int i = 0; i < R; i++) {
        uint64_t win[BI_ROWS];
        win[0] = (uint64_t)(row[i - 2] << 8 | row[i - 1]);
        for (int r = 1; r < BI_ROWS; r++) { uint64_t v; memcpy(&v, row + i - 2 - r * step, 8); win[r] = __builtin_bswap64(v) >> 24; }
        const uint32_t before = (uint32_t)win[0] & 1, all = 0 - before;
        if (bi_plain(win, all)) {
            const int same = code_p(&local, dec ? 0 : row[i] == (uint8_t)all, &plain[before], 6);
            if (same) { if (dec) row[i] = (uint8_t)all; continue; }
        }
        bi_byte(m, &local, win, dec ? 0 : row[i]);
        if (dec) row[i] = (uint8_t)win[0];
    }
    *c = local;
}
