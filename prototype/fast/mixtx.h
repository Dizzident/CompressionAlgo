// The code model of mixcm.h, slimmed for text: eight predictions for each bit and not sixteen, which takes about half the time.
//
// They are: from the byte before; from three hashed contexts, the last two, three and four bytes; from the state of an
// automaton learned from text (automaton.c); from the byte after the match, and after the match before; and a bias. Slots, counters, weights and matches are as there. The plain version does the same arithmetic.
#pragma once
#include "mixcm.h"

enum { TX_H = 3, TX_OLD = 1 + TX_H, TX_N = 8 };
#ifndef TX_LR
#define TX_LR 0.0015f
#endif
#ifndef TX_TB
#define TX_TB 15
#endif
static const uint32_t TX_A[4] __attribute__((aligned(16))) = {0xffffff, 0xffff};
static uint16_t TX_WAY[16][16] __attribute__((aligned(32)));   // a nibble's four nodes in two slots, by turns
static uint16_t TX_PUT[16][2][16] __attribute__((aligned(32))); // and for each node, its place among those

typedef struct { uint16_t c[TX_N]; } __attribute__((aligned(16))) TxTile;
typedef struct {
    TxTile tile[16];                                  // node by node, the 8 predictions
    MxSlot *row[TX_N];
    MxSlot idle;
    float w[1024 * TX_N] __attribute__((aligned(64))), v[3][256 * 8 * TX_N] __attribute__((aligned(64)));   // weights by the bits so far, and by the last three bytes
    MxSlot st[256 * 17], o1[256 * 17], mm[256 * 8 * 17], mo[256 * 8 * 17];
    MxSlot *t;                                        // TX_H tables of 2^tb slots
    int tb, ts;
    float lr;
    uint32_t c4, as;
    uint16_t past[256];                               // the last two bytes that came after each byte
    MxMatch f;
} Tx;

static pthread_once_t tx_once = PTHREAD_ONCE_INIT;
static void tx_tables(void) {
    pthread_once(&mx_once, mx_tables);
    for (int v = 0; v < 16; v++) for (int k = 0; k < 4; k++) {
        const uint16_t node = MX_WAY[v][k];
        TX_WAY[v][2 * k] = node; TX_WAY[v][2 * k + 1] = node + 16;
        TX_PUT[v][0][node] = (uint16_t)(2 * k); TX_PUT[v][1][node] = (uint16_t)(2 * k + 1);
    }
}
#ifndef TX_UNBORN
#include "born_tx.h"
#endif
static Tx *tx_new(int64_t n) {
    Tx *m = aligned_alloc(64, (sizeof(Tx) + 63) / 64 * 64);
    memset(m, 0, sizeof *m);
    const int b = ilog2u((uint64_t)n) - 1;
    m->tb = b < 10 ? 10 : b > TX_TB ? TX_TB : b;
    m->ts = 33 - m->tb;
    const size_t slots = (size_t)TX_H << m->tb;
    m->t = aligned_alloc(64, slots * sizeof(MxSlot));
    for (int i = 0; i < 16; i++) m->idle.c[i] = 2048 << 4;
    pthread_once(&tx_once, tx_tables);
    MxSlot fresh = m->idle;
    fresh.c[0] = 0;
    for (size_t i = 0; i < slots; i++) m->t[i] = fresh;
    for (int i = 0; i < 256 * 17; i++) m->o1[i] = m->st[i] = fresh;
    for (int i = 0; i < 256 * 8 * 17; i++) m->mm[i] = m->mo[i] = fresh;
    m->row[TX_N - 1] = &m->idle;
    mx_match_init(&m->f, m->tb + 2);
#ifndef TX_UNBORN
    for (int i = 0; i < 1024; i++) for (int j = 0; j < TX_N; j++) m->w[i * TX_N + j] = BORN_TW[i >> 8][ilog2u((uint64_t)(i & 255 | 1)) - 1][j] / 1024.0f;
    for (int i = 0; i < 2048; i++) for (int j = 0; j < TX_N; j++) m->v[0][i * TX_N + j] = BORN_TV[i & 7][j] / 1024.0f;
#else
    for (int i = 0; i < 1024 * TX_N; i++) m->w[i] = 0.2f;
    for (int i = 0; i < 2048 * TX_N; i++) m->v[0][i] = 0.1f;
#endif
    return m;
}
static void tx_free(Tx *m) { free(m->t); free(m->f.at); free(m); }

// The last context is no stretch of the data but a memory: the byte before, and what came after it the last two times.
static __attribute__((always_inline)) inline uint32_t tx_past(const Tx *m, uint32_t c4) { return (uint32_t)m->past[c4 & 255] << 8 | (c4 & 255); }
static __attribute__((always_inline)) inline void tx_came(Tx *m, uint32_t before, uint32_t byte) { m->past[before] = (uint16_t)(m->past[before] << 8 | byte); }
static __attribute__((always_inline)) inline void tx_hash(uint32_t c4, uint32_t past, uint32_t *out) {
#ifdef MX_SIMD
    __m128i h = _mm_mullo_epi32(_mm_insert_epi32(_mm_and_si128(_mm_set1_epi32((int)c4), _mm_load_si128((const __m128i *)TX_A)), (int)past, TX_H - 1), _mm_set1_epi32((int)0x9E3779B1u));
    h = _mm_xor_si128(h, _mm_srli_epi32(h, 15));
    h = _mm_mullo_epi32(h, _mm_set1_epi32(0x2C1B3C6D));
    _mm_store_si128((__m128i *)out, _mm_xor_si128(h, _mm_srli_epi32(h, 13)));
#else
    for (int k = 0; k < TX_H; k++) out[k] = mx_mix((k < TX_H - 1 ? c4 & TX_A[k] : past) * 0x9E3779B1u);
#endif
}
static __attribute__((always_inline)) inline void tx_hash2(const uint32_t *h1, uint32_t *out, uint32_t nib) {
#ifdef MX_SIMD
    __m128i h = _mm_add_epi32(_mm_load_si128((const __m128i *)h1), _mm_set1_epi32((int)((nib + 1) * 0xC2B2AE35u)));
    h = _mm_xor_si128(h, _mm_srli_epi32(h, 15));
    h = _mm_mullo_epi32(h, _mm_set1_epi32(0x2C1B3C6D));
    _mm_store_si128((__m128i *)out, _mm_xor_si128(h, _mm_srli_epi32(h, 13)));
#else
    for (int k = 0; k < TX_H; k++) out[k] = mx_mix(h1[k] + (nib + 1) * 0xC2B2AE35u);
#endif
}
static __attribute__((always_inline)) inline MxSlot *tx_pair(const Tx *m, int k, uint32_t h) { return m->t + ((size_t)k << m->tb) + 2 * (size_t)(h >> m->ts); }
static __attribute__((always_inline)) inline void tx_fetch(const Tx *m, const uint32_t *h) { for (int k = 0; k < TX_H; k++) __builtin_prefetch(tx_pair(m, k, h[k]), 1); }

static __attribute__((always_inline)) inline void tx_rows(Tx *m, const uint32_t *h, int hi, int pb, int len, int old) {
    m->row[0] = &m->o1[(m->c4 & 255) * 17 + hi];
    m->row[1 + TX_OLD] = &m->st[m->as * 17 + hi];
    m->row[2 + TX_OLD] = &m->mm[((pb & 255) * 8 + mx_len8(pb ? len : 0)) * 17 + hi];
#pragma GCC unroll 3
    for (int k = 0; k < TX_H; k++) m->row[1 + k] = mx_slot(tx_pair(m, k, h[k]), (uint16_t)(h[k] | 1));
    m->row[TX_OLD] = &m->mo[old * 17 + hi];
}

// The nibble's counters as columns, and back; nib as in mixcm.h.
static __attribute__((always_inline)) inline void tx_in(Tx *m, int nib) {
#ifdef MX_SIMD
    if (nib >= 0) {
        const __m256i pick = _mm256_load_si256((const __m256i *)TX_WAY[nib]);
        __m128i a[4], b[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) a[i] = _mm256_castsi256_si128(_mm256_permutex2var_epi16(_mm256_load_si256((const __m256i *)m->row[2 * i]), pick, _mm256_load_si256((const __m256i *)m->row[2 * i + 1])));
        for (int i = 0; i < 2; i++) { b[2 * i] = _mm_unpacklo_epi32(a[2 * i], a[2 * i + 1]); b[2 * i + 1] = _mm_unpackhi_epi32(a[2 * i], a[2 * i + 1]); }
        const uint16_t *way = MX_WAY[nib];
        _mm_store_si128((__m128i *)&m->tile[way[0]], _mm_unpacklo_epi64(b[0], b[2])); _mm_store_si128((__m128i *)&m->tile[way[1]], _mm_unpackhi_epi64(b[0], b[2]));
        _mm_store_si128((__m128i *)&m->tile[way[2]], _mm_unpacklo_epi64(b[1], b[3])); _mm_store_si128((__m128i *)&m->tile[way[3]], _mm_unpackhi_epi64(b[1], b[3]));
        return;
    }
    __m256i a[8], b[8];
    for (int i = 0; i < 4; i++) {
        const __m256i x = _mm256_load_si256((const __m256i *)m->row[i]), y = _mm256_load_si256((const __m256i *)m->row[i + 4]);
        a[2 * i] = _mm256_unpacklo_epi16(x, y); a[2 * i + 1] = _mm256_unpackhi_epi16(x, y);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { b[4 * i + 2 * j] = _mm256_unpacklo_epi16(a[2 * i + j], a[2 * i + 4 + j]); b[4 * i + 2 * j + 1] = _mm256_unpackhi_epi16(a[2 * i + j], a[2 * i + 4 + j]); }
    for (int j = 0; j < 4; j++) { a[2 * j] = _mm256_unpacklo_epi16(b[j], b[4 + j]); a[2 * j + 1] = _mm256_unpackhi_epi16(b[j], b[4 + j]); }
    for (int j = 0; j < 8; j++) { _mm_store_si128((__m128i *)&m->tile[j], _mm256_castsi256_si128(a[j])); _mm_store_si128((__m128i *)&m->tile[j + 8], _mm256_extracti128_si256(a[j], 1)); }
#else
    (void)nib;
    for (int r = 0; r < TX_N; r++) for (int j = 0; j < 16; j++) m->tile[j].c[r] = m->row[r]->c[j];
#endif
}
static __attribute__((always_inline)) inline void tx_back(Tx *m, int nib) {
#ifdef MX_SIMD
    // only the four nodes on the way have changed
    const uint16_t *way = MX_WAY[nib];
    const __m128i t0 = _mm_load_si128((const __m128i *)&m->tile[way[0]]), t1 = _mm_load_si128((const __m128i *)&m->tile[way[1]]), t2 = _mm_load_si128((const __m128i *)&m->tile[way[2]]), t3 = _mm_load_si128((const __m128i *)&m->tile[way[3]]);
    // each a[i]: two rows by turns, over the four nodes
    const __m128i b0 = _mm_unpacklo_epi32(t0, t1), b1 = _mm_unpackhi_epi32(t0, t1), b2 = _mm_unpacklo_epi32(t2, t3), b3 = _mm_unpackhi_epi32(t2, t3);
    const __m128i a[4] = {_mm_unpacklo_epi64(b0, b2), _mm_unpackhi_epi64(b0, b2), _mm_unpacklo_epi64(b1, b3), _mm_unpackhi_epi64(b1, b3)};
    const __m256i p0 = _mm256_load_si256((const __m256i *)TX_PUT[nib][0]), p1 = _mm256_load_si256((const __m256i *)TX_PUT[nib][1]);
    const __mmask16 is = (__mmask16)(1 << way[0] | 1 << way[1] | 1 << way[2] | 1 << way[3]);
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
        __m256i *x = (__m256i *)m->row[2 * i], *y = (__m256i *)m->row[2 * i + 1];
        _mm256_mask_storeu_epi16(x, is, _mm256_permutexvar_epi16(p0, _mm256_castsi128_si256(a[i])));
        _mm256_mask_storeu_epi16(y, is, _mm256_permutexvar_epi16(p1, _mm256_castsi128_si256(a[i])));
    }
#else
    for (int r = 0; r < TX_N; r++) for (int k = 0; k < 4; k++) m->row[r]->c[MX_WAY[nib][k]] = m->tile[MX_WAY[nib][k]].c[r];
#endif
}

static const uint16_t TX_MOST[TX_N] __attribute__((aligned(16))) = {4, 15, 15, 15, 15, 15, 15, 15};   // as MX_MOST
static __attribute__((always_inline)) inline int tx_nibble(Tx *m, Coder *c, int byte, int half, int c0, int lq) {
    float *v0 = &m->v[0][((m->c4 & 255) * 8 + (uint32_t)half * 4) * TX_N], *u0 = &m->v[1][((m->c4 >> 8 & 255) * 8 + (uint32_t)half * 4) * TX_N], *q0 = &m->v[2][((m->c4 >> 16 & 255) * 8 + (uint32_t)half * 4) * TX_N];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
        uint16_t *t = m->tile[1 << k | (c0 & ((1 << k) - 1))].c;
        float *w = &m->w[(c0 | lq << 8) * TX_N], *v = v0 + k * TX_N, *u = u0 + k * TX_N, *q = q0 + k * TX_N;
        int dx;
#ifdef MX_SIMD
        const __m128i s = _mm_load_si128((const __m128i *)t), p16 = _mm_srli_epi16(s, 4);
        const __m256 p1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(p16)), _mm256_set1_ps(0.5f)), p0 = _mm256_sub_ps(_mm256_set1_ps(4096.0f), p1);
        __m256 x = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(p0))), _mm256_set1_ps(0x1p-23f));
        x = _mm256_blend_ps(x, _mm256_set1_ps(1.0f), 0x80);
        const __m256 vw = _mm256_load_ps(w), vv = _mm256_load_ps(v), vu = _mm256_load_ps(u), vq = _mm256_load_ps(q);
        const __m256 y = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(vw, vv), _mm256_add_ps(vu, vq)), x);
        const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
        dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_shuffle_ps(y2, y2, 1))) * 177.445678f);
#else
        float x[TX_N], y[TX_N];
        for (int j = 0; j < TX_N - 1; j++) {
            const float p1 = (float)(t[j] >> 4) + 0.5f, p0 = 4096.0f - p1;
            int32_t b1, b0;
            memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
            x[j] = (float)(b1 - b0) * 0x1p-23f;
        }
        x[TX_N - 1] = 1.0f;
        for (int j = 0; j < TX_N; j++) { const volatile float r = ((w[j] + v[j]) + (u[j] + q[j])) * x[j]; y[j] = r; }   // volatile: rounded here
        for (int h = TX_N / 2; h; h >>= 1) for (int j = 0; j < h; j++) y[j] += y[j + h];
        dx = (int)(y[0] * 177.445678f);
#endif
        dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
        const int p = squash(dx);
        const int bit = code(c, byte >> (7 - half * 4 - k) & 1, p);
        const float e = (float)((bit << 12) - p) * m->lr;
#ifdef MX_SIMD
        const __m256 ve = _mm256_set1_ps(e);
        _mm256_store_ps(w, _mm256_fmadd_ps(x, ve, vw)); _mm256_store_ps(v, _mm256_fmadd_ps(x, ve, vv));
        _mm256_store_ps(u, _mm256_fmadd_ps(x, ve, vu)); _mm256_store_ps(q, _mm256_fmadd_ps(x, ve, vq));
        const __m128i n = _mm_and_si128(s, _mm_set1_epi16(15)), d = _mm_sub_epi16(_mm_set1_epi16(bit ? 4095 : 0), p16);
        const __m128i rate = _mm256_castsi256_si128(_mm256_permutexvar_epi16(_mm256_castsi128_si256(n), _mm256_load_si256((const __m256i *)MX_RATE)));
        const __m128i np = _mm_add_epi16(p16, _mm_mulhrs_epi16(d, rate));
        _mm_store_si128((__m128i *)t, _mm_or_si128(_mm_slli_epi16(np, 4), _mm_min_epi16(_mm_add_epi16(n, _mm_set1_epi16(1)), _mm_load_si128((const __m128i *)TX_MOST))));
#else
        for (int j = 0; j < TX_N; j++) {
            w[j] = fmaf(x[j], e, w[j]); v[j] = fmaf(x[j], e, v[j]); u[j] = fmaf(x[j], e, u[j]); q[j] = fmaf(x[j], e, q[j]);
            const int n = t[j] & 15, o = t[j] >> 4;
            t[j] = (uint16_t)((o + ((((bit ? 4095 : 0) - o) * MX_RATE[n] + (1 << 14)) >> 15)) << 4 | (n < TX_MOST[j] ? n + 1 : TX_MOST[j]));
        }
#endif
        c0 = c0 << 1 | bit;
    }
    return c0;
}

typedef struct { uint32_t h[2][4]; int64_t ptr; int len, old; } __attribute__((aligned(16))) TxSoon;
static __attribute__((always_inline)) inline void tx_ready(Tx *m, const uint8_t *buf, int64_t j, TxSoon *q) {
    uint32_t c4 = 0;
    if (j >= 4) { memcpy(&c4, buf + j - 4, 4); c4 = __builtin_bswap32(c4); }
    else for (int64_t k = 0; k < j; k++) c4 = c4 << 8 | buf[k];
    if (j) mx_follow(&m->f, buf, j - 1, buf[j - 1], c4);
    q->ptr = m->f.ptr; q->len = m->f.len; q->old = mx_old(&m->f, buf);
    if (j) tx_came(m, j > 1 ? buf[j - 2] : 0, buf[j - 1]);
    tx_hash(c4, tx_past(m, c4), q->h[0]); tx_hash2(q->h[0], q->h[1], buf[j] >> 4);
    tx_fetch(m, q->h[0]); tx_fetch(m, q->h[1]);
}

// Codes the n bytes of buf, or decodes them into it.
static __attribute__((always_inline)) inline void tx_run(Coder *coder, uint8_t *buf, int64_t n, const int dec) {
    Tx *m = tx_new(n);
    Coder local = *coder, *const c = &local;
    local.dec = dec;
    TxSoon soon[MX_AHEAD];
    if (!dec) for (int64_t i = 0; i < MX_AHEAD - 1 && i < n; i++) tx_ready(m, buf, i, &soon[i]);
    for (int64_t i = 0; i < n; i++) {
        if (!(i & 255)) {                             // rounded step by step, as in mixcm.h
            const volatile float part = MX_COOL / (float)(MX_COOL + i), more = MX_LR1 * part, sum = TX_LR + more;
            m->lr = sum * (0.69314718f / 4096);
        }
        TxSoon *q = &soon[dec ? 0 : i % MX_AHEAD];
        int64_t ptr = m->f.ptr;
        int len = m->f.len, byte;
        if (!dec) {
            if (i + MX_AHEAD - 1 < n) tx_ready(m, buf, i + MX_AHEAD - 1, &soon[(i + MX_AHEAD - 1) % MX_AHEAD]);
            ptr = q->ptr; len = q->len;
        }
        int pb = len > 0 ? buf[ptr] | 256 : 0;
        const int old = dec ? mx_old(&m->f, buf) : q->old;
        MxGuess guess;
        const int far = len >= MX_LEN, hint = pb & 255, hit = far ? mx_expected(&m->f, c, m->c4, dec ? 0 : buf[i] == hint, hint, len, &guess) : -1;
        if (hit == 1) byte = hint;
        else {
            if (hit == 0) pb = 0;
            const int lq = pb ? 1 + (len >= 7) : 0;
            byte = dec ? 0 : buf[i];
            if (dec) { tx_hash(m->c4, tx_past(m, m->c4), q->h[0]); tx_fetch(m, q->h[0]); }
            tx_rows(m, q->h[0], 0, pb, len, old);
            tx_in(m, dec ? -1 : byte >> 4);
            int c0 = tx_nibble(m, c, byte, 0, 1, lq);
            tx_back(m, c0 & 15);
            if (dec) { tx_hash2(q->h[0], q->h[1], (uint32_t)c0 & 15); tx_fetch(m, q->h[1]); }
            tx_rows(m, q->h[1], 1 + (c0 & 15), pb, len, old);
            tx_in(m, dec ? -1 : byte & 15);
            c0 = tx_nibble(m, c, byte, 1, c0, lq);
            tx_back(m, c0 & 15);
            byte = c0 & 255;
        }
        if (far) mx_learned(&m->f, &guess, byte == hint);
        if (dec) tx_came(m, m->c4 & 255, (uint32_t)byte);
        m->c4 = m->c4 << 8 | (uint32_t)byte;
        m->as = MX_NEXT[2][m->as][byte];
        if (dec) { buf[i] = (uint8_t)byte; mx_follow(&m->f, buf, i, byte, m->c4); }
    }
#ifdef TX_TRAIN
    if (!dec && n >= 1 << 16 && getenv("TX_DUMP")) { FILE *f = fopen(getenv("TX_DUMP"), "ab"); fwrite(m->w, 4, 1024 * TX_N, f); fwrite(m->v[0], 4, 2048 * TX_N, f); fclose(f); }
#endif
    tx_free(m);
    *coder = local;
}
static void tx_code(Coder *c, uint8_t *buf, int64_t n) { if (c->dec) tx_run(c, buf, n, 1); else tx_run(c, buf, n, 0); }
