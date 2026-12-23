// A context-mixing coder for bytes whose best hints lie at fixed distances, as in machine code: there
// the byte two or four back often says more than the bytes since, and sorting by what follows misses it.
//
// Sixteen predictions for each bit: from the byte before; from thirteen hashed contexts, each a mask
// over the last eight bytes; from the byte that followed the longest recent match; and a bias. A
// counter is 16 bits: 12 of probability, 4 of count. The 15 counters of a nibble in one context, and
// a check, are one slot of 32 bytes, and the two slots that a hash may use share a cache line. The 16
// slots of a nibble are transposed once, so a bit reads and writes one vector. Two sets of weights,
// added, mix the predictions.
//
// Long matches are sent a byte at a time as one decision, "is it the predicted byte?".
// The plain version (-DDC_PLAIN) does the same arithmetic, with the same roundings.
#pragma once
#include <immintrin.h>
#include <pthread.h>
#include "bwtcm.h"
#if defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(DC_PLAIN)
#define MX_SIMD 1
#endif

enum { MX_H = 13, MX_MM = 14, MX_ESC = 8, MX_LEN = 6 };
#ifndef MX_LR
#define MX_LR 0.004f
#endif
#ifndef MX_LR1
#define MX_LR1 0.01f
#endif
#ifndef MX_TB
#define MX_TB 15
#endif
#ifndef MX_COOL
#define MX_COOL 16384
#endif
// The masks: over the last four bytes, over the four before those, and over the place modulo 4. A random search found
// them, on 25 programs and libraries of a Linux system and of Wine; none is in the benchmark.
static const uint32_t MX_A[16] __attribute__((aligned(64))) = {0xffff, 0xc0ff00, 0xffc7c7ff, 0xf8ff, 0xffc0, 0xfff8ff00, 0xffe0c7, 0xff0000, 0xe00000ff, 0xffc700e0, 0xc7f8, 0xf8, 0xf0c7ff};
static const uint32_t MX_B[16] __attribute__((aligned(64))) = {0, 0xff00ff00, 0, 0xc0ff, 0, 0, 0, 0, 0xc0ffc0, 0, 0, 0xffc700ff, 0xffff0000};
static const uint32_t MX_C[16] __attribute__((aligned(64))) = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0};
static uint16_t MX_RATE[16] __attribute__((aligned(64)));

static uint16_t MX_WAY[16][8] __attribute__((aligned(16)));    // a nibble's four nodes
static uint16_t MX_PUT[16][16] __attribute__((aligned(32)));   // and for each node, which of the four it is

typedef struct { uint16_t c[16]; } __attribute__((aligned(32))) MxSlot;            // c[0]: the check, or unused
typedef struct {
    MxSlot tile[16];                                  // node by node, the 16 predictions
    MxSlot *row[16];
    MxSlot idle;
    float w[1024 * 16] __attribute__((aligned(64))), v[256 * 8 * 16] __attribute__((aligned(64)));              // weights by the bits so far, and by the byte before
    MxSlot o1[256 * 17], mm[256 * 8 * 17];
    MxSlot *t;                                        // MX_H tables of 2^tb slots
    int32_t *at;                                      // where each hash of MX_LEN bytes was last
    int tb, ts, ab;                                   // ts: a hash's shift to a pair of slots
    int64_t ptr, pos;
    int len;
    Ctr e1[64 * 2], e2[65536], e3[256 * 64];
    float ew[64 * 4], lr;
    uint32_t ehist, c4, c8;
} Mx;

static inline uint32_t mx_mix(uint32_t h) { h ^= h >> 15; h *= 0x2C1B3C6Du; return h ^ h >> 13; }

static pthread_once_t mx_once = PTHREAD_ONCE_INIT;
static void mx_tables(void) {
    for (int i = 0; i < 16; i++) MX_RATE[i] = (uint16_t)(32768.0 / (i + 1.4));
    for (int v = 0; v < 16; v++) for (int k = 0; k < 4; k++) { MX_WAY[v][k] = (uint16_t)(1 << k | v >> (4 - k)); MX_PUT[v][MX_WAY[v][k]] = (uint16_t)k; }
}

#ifndef MX_UNBORN
#include "born_mx.h"
#endif
static Mx *mx_new(int64_t n) {
    Mx *m = aligned_alloc(64, (sizeof(Mx) + 63) / 64 * 64);
    memset(m, 0, sizeof *m);
    const int b = ilog2u((uint64_t)n) - 1;            // a slot for every 2 to 4 bytes, up to 64 K
    m->tb = b < 10 ? 10 : b > MX_TB ? MX_TB : b;
    m->ts = 33 - m->tb;
    m->ab = m->tb + 2;
    const size_t slots = (size_t)MX_H << m->tb;
    m->t = aligned_alloc(64, slots * sizeof(MxSlot));
    for (int i = 0; i < 16; i++) m->idle.c[i] = 2048 << 4;
    pthread_once(&mx_once, mx_tables);
    MxSlot fresh = m->idle;
    fresh.c[0] = 0;
    for (size_t i = 0; i < slots; i++) m->t[i] = fresh;
    for (int i = 0; i < 256 * 17; i++) m->o1[i] = fresh;
    for (int i = 0; i < 256 * 8 * 17; i++) m->mm[i] = fresh;
    for (int r = 0; r < 16; r++) m->row[r] = &m->idle;
    m->at = calloc((size_t)1 << m->ab, sizeof *m->at);
#ifndef MX_UNBORN
    for (int i = 0; i < 1024; i++) for (int j = 0; j < 16; j++) m->w[i * 16 + j] = BORN_MW[i >> 8][ilog2u((uint64_t)(i & 255 | 1)) - 1][j] / 1024.0f;
    for (int i = 0; i < 2048; i++) for (int j = 0; j < 16; j++) m->v[i * 16 + j] = BORN_MV[i & 7][j] / 1024.0f;
#else
    for (int i = 0; i < 1024 * 16; i++) m->w[i] = 0.15f;
    for (int i = 0; i < 256 * 8 * 16; i++) m->v[i] = 0.15f;
#endif
    for (int i = 0; i < 128; i++) m->e1[i] = CTR_INIT;
    for (int i = 0; i < 65536; i++) m->e2[i] = CTR_INIT;
    for (int i = 0; i < 256 * 64; i++) m->e3[i] = CTR_INIT;
    for (int i = 0; i < 64 * 4; i++) m->ew[i] = 0.4f;
    return m;
}
static void mx_free(Mx *m) { free(m->t); free(m->at); free(m); }

// Rows to columns, or back.
static inline void mx_turn(MxSlot *const *from, MxSlot *const *to) {
#ifdef MX_SIMD
    __m256i a[16], b[16];
    for (int i = 0; i < 8; i++) {
        const __m256i x = _mm256_load_si256((const __m256i *)from[i]), y = _mm256_load_si256((const __m256i *)from[i + 8]);
        a[2 * i] = _mm256_unpacklo_epi16(x, y); a[2 * i + 1] = _mm256_unpackhi_epi16(x, y);
    }
    // a[2i], a[2i+1]: lanes hold rows i and i + 8 in turn
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) {
        b[4 * i + 2 * j] = _mm256_unpacklo_epi16(a[2 * i + j], a[2 * i + 8 + j]);
        b[4 * i + 2 * j + 1] = _mm256_unpackhi_epi16(a[2 * i + j], a[2 * i + 8 + j]);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) {
        a[8 * i + 2 * j] = _mm256_unpacklo_epi16(b[4 * i + j], b[4 * i + 8 + j]);
        a[8 * i + 2 * j + 1] = _mm256_unpackhi_epi16(b[4 * i + j], b[4 * i + 8 + j]);
    }
    for (int j = 0; j < 8; j++) {
        b[2 * j] = _mm256_unpacklo_epi16(a[j], a[8 + j]);
        b[2 * j + 1] = _mm256_unpackhi_epi16(a[j], a[8 + j]);
    }
    for (int j = 0; j < 8; j++) {
        _mm256_store_si256((__m256i *)to[j], _mm256_permute2x128_si256(b[2 * j], b[2 * j + 1], 0x20));
        _mm256_store_si256((__m256i *)to[j + 8], _mm256_permute2x128_si256(b[2 * j], b[2 * j + 1], 0x31));
    }
#else
    MxSlot x[16];
    for (int i = 0; i < 16; i++) x[i] = *from[i];
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) to[j]->c[i] = x[i].c[j];
#endif
}

static inline int mx_len8(int l) { return l == 0 ? 0 : l < 8 ? 1 : l < 12 ? 2 : l < 16 ? 3 : l < 24 ? 4 : l < 32 ? 5 : l < 64 ? 6 : 7; }
static inline int mx_len64(int l) { return l < 16 ? l : l < 272 ? 16 + ((l - 16) >> 4) : 32 + (l >= 1024); }

static inline void mx_hash(const Mx *m, uint32_t *out) {
#ifdef MX_SIMD
    __m512i h = _mm512_mullo_epi32(_mm512_and_si512(_mm512_set1_epi32((int)m->c4), _mm512_load_si512(MX_A)), _mm512_set1_epi32((int)0x9E3779B1u));
    h = _mm512_add_epi32(h, _mm512_mullo_epi32(_mm512_and_si512(_mm512_set1_epi32((int)m->c8), _mm512_load_si512(MX_B)), _mm512_set1_epi32((int)0x85EBCA6Bu)));
    h = _mm512_add_epi32(h, _mm512_and_si512(_mm512_set1_epi32((int)((uint32_t)m->pos << 24)), _mm512_slli_epi32(_mm512_load_si512(MX_C), 24)));
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 15));
    h = _mm512_mullo_epi32(h, _mm512_set1_epi32(0x2C1B3C6D));
    _mm512_store_si512(out, _mm512_xor_si512(h, _mm512_srli_epi32(h, 13)));
#else
    for (int k = 0; k < 16; k++) out[k] = mx_mix((m->c4 & MX_A[k]) * 0x9E3779B1u + (m->c8 & MX_B[k]) * 0x85EBCA6Bu + (((uint32_t)m->pos & MX_C[k]) << 24));
#endif
}
static inline void mx_hash2(const uint32_t *h1, uint32_t *out, uint32_t nib) {
#ifdef MX_SIMD
    __m512i h = _mm512_add_epi32(_mm512_load_si512(h1), _mm512_set1_epi32((int)((nib + 1) * 0xC2B2AE35u)));
    h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 15));
    h = _mm512_mullo_epi32(h, _mm512_set1_epi32(0x2C1B3C6D));
    _mm512_store_si512(out, _mm512_xor_si512(h, _mm512_srli_epi32(h, 13)));
#else
    for (int k = 0; k < 16; k++) out[k] = mx_mix(h1[k] + (nib + 1) * 0xC2B2AE35u);
#endif
}
static inline void mx_fetch(const Mx *m, const uint32_t *h) {
    for (int k = 0; k < MX_H; k++) __builtin_prefetch(m->t + ((size_t)k << m->tb) + (h[k] >> m->ts) * 2, 1);
}

static inline void mx_rows(Mx *m, const uint32_t *h, int hi, int pb) {
    m->row[0] = &m->o1[(m->c4 & 255) * 17 + hi];
    m->row[MX_MM] = &m->mm[((pb & 255) * 8 + mx_len8(pb ? m->len : 0)) * 17 + hi];
    for (int k = 0; k < MX_H; k++) {
        const uint16_t chk = (uint16_t)(h[k] | 1);
        MxSlot *a = m->t + ((size_t)k << m->tb) + (h[k] >> m->ts) * 2;
        // the one with this check; else the one whose first counter has seen less, made fresh. Without branches.
        const int is0 = a->c[0] == chk, is1 = a[1].c[0] == chk, miss = !(is0 | is1);
        a += (!is0) & (is1 | ((a->c[1] & 15) > (a[1].c[1] & 15)));
#ifdef MX_SIMD
        _mm256_store_si256((__m256i *)a, _mm256_mask_mov_epi16(_mm256_load_si256((const __m256i *)a), (__mmask16)(0 - miss), _mm256_insert_epi16(_mm256_set1_epi16((short)(2048 << 4)), chk, 0)));
#else
        if (miss) { for (int i = 1; i < 16; i++) a->c[i] = 2048 << 4; a->c[0] = chk; }
#endif
        m->row[1 + k] = a;
    }
}
// The nibble's counters as columns, and back. nib: the nibble if it is known, as when encoding; then only
// the four nodes on its way are moved. Else -1.
static inline void mx_in(Mx *m, int nib) {
#ifdef MX_SIMD
    if (nib >= 0) {
        const __m128i pick = _mm_load_si128((const __m128i *)MX_WAY[nib]);
        __m128i a[8], b[8];
        #define MX_GET(i) _mm256_castsi256_si128(_mm256_permutexvar_epi16(_mm256_castsi128_si256(pick), _mm256_load_si256((const __m256i *)m->row[i])))
        for (int i = 0; i < 8; i++) a[i] = _mm_unpacklo_epi16(MX_GET(2 * i), MX_GET(2 * i + 1));   // two rows: node by node
        #undef MX_GET
        for (int i = 0; i < 4; i++) { b[2 * i] = _mm_unpacklo_epi32(a[2 * i], a[2 * i + 1]); b[2 * i + 1] = _mm_unpackhi_epi32(a[2 * i], a[2 * i + 1]); }
        for (int k = 0; k < 4; k++) {
            const __m128i lo = k & 1 ? _mm_unpackhi_epi64(b[k >> 1], b[2 + (k >> 1)]) : _mm_unpacklo_epi64(b[k >> 1], b[2 + (k >> 1)]);
            const __m128i hi = k & 1 ? _mm_unpackhi_epi64(b[4 + (k >> 1)], b[6 + (k >> 1)]) : _mm_unpacklo_epi64(b[4 + (k >> 1)], b[6 + (k >> 1)]);
            _mm256_store_si256((__m256i *)&m->tile[MX_WAY[nib][k]], _mm256_set_m128i(hi, lo));
        }
        return;
    }
#endif
    MxSlot *to[16];
    for (int i = 0; i < 16; i++) to[i] = &m->tile[i];
    mx_turn(m->row, to);
}
static inline void mx_back(Mx *m, int nib) {
#ifdef MX_SIMD
    if (nib >= 0) {
        const uint16_t *way = MX_WAY[nib];
        const __m256i t0 = _mm256_load_si256((const __m256i *)&m->tile[way[0]]), t1 = _mm256_load_si256((const __m256i *)&m->tile[way[1]]),
                      t2 = _mm256_load_si256((const __m256i *)&m->tile[way[2]]), t3 = _mm256_load_si256((const __m256i *)&m->tile[way[3]]);
        const __m256i a0 = _mm256_unpacklo_epi16(t0, t1), a1 = _mm256_unpackhi_epi16(t0, t1), a2 = _mm256_unpacklo_epi16(t2, t3), a3 = _mm256_unpackhi_epi16(t2, t3);
        const __m256i b[4] = {_mm256_unpacklo_epi32(a0, a2), _mm256_unpackhi_epi32(a0, a2), _mm256_unpacklo_epi32(a1, a3), _mm256_unpackhi_epi32(a1, a3)};
        // b[i]: in each half two rows of four nodes; every row is spread back over its slot
        const __m256i put = _mm256_load_si256((const __m256i *)MX_PUT[nib]);
        const __mmask16 is = (__mmask16)(1 << way[0] | 1 << way[1] | 1 << way[2] | 1 << way[3]);
        for (int i = 0; i < 4; i++) for (int q = 0; q < 4; q++) {
            const int r = (q >> 1) * 8 + 2 * i + (q & 1);
            _mm256_store_si256((__m256i *)m->row[r], _mm256_mask_permutexvar_epi16(_mm256_load_si256((const __m256i *)m->row[r]), is, _mm256_add_epi16(put, _mm256_set1_epi16((short)(4 * q))), b[i]));
        }
        return;
    }
#endif
    MxSlot *from[16];
    for (int i = 0; i < 16; i++) from[i] = &m->tile[i];
    m->idle.c[0] = 0;
    mx_turn(from, m->row);
}

// A prediction p of 4096 enters as log2(p / (1 - p)), roughly: a float's bits, read as an integer, are its
// logarithm with straight lines between the powers of 2. An exact one made no difference to the sizes.
static inline int mx_nibble(Mx *m, Coder *c, int byte, int half, int c0, int lq) {
    for (int k = 0; k < 4; k++) {
        uint16_t *t = m->tile[1 << k | (c0 & ((1 << k) - 1))].c;
        float *w = &m->w[(c0 | lq << 8) * 16], *v = &m->v[((m->c4 & 255) * 8 + (uint32_t)(half * 4 + k)) * 16];
        int dx;
#ifdef MX_SIMD
        const __m256i s = _mm256_load_si256((const __m256i *)t), p16 = _mm256_srli_epi16(s, 4);
        const __m512 p1 = _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(p16)), _mm512_set1_ps(0.5f)), p0 = _mm512_sub_ps(_mm512_set1_ps(4096.0f), p1);
        __m512 x = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_castps_si512(p1), _mm512_castps_si512(p0))), _mm512_set1_ps(0x1p-23f));
        x = _mm512_mask_mov_ps(x, 0x8000, _mm512_set1_ps(1.0f));
        const __m512 vw = _mm512_load_ps(w), vv = _mm512_load_ps(v);
        const __m512 y = _mm512_mul_ps(_mm512_add_ps(vw, vv), x);
        const __m256 y8 = _mm256_add_ps(_mm512_castps512_ps256(y), _mm512_extractf32x8_ps(y, 1));
        const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y8), _mm256_extractf128_ps(y8, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
        dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_shuffle_ps(y2, y2, 1))) * 177.445678f);   // to 256 of the natural logarithm
#else
        float x[16], y[16];
        for (int j = 0; j < 15; j++) {
            const float p1 = (float)(t[j] >> 4) + 0.5f, p0 = 4096.0f - p1;
            int32_t b1, b0;
            memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
            x[j] = (float)(b1 - b0) * 0x1p-23f;
        }
        x[15] = 1.0f;
        for (int j = 0; j < 16; j++) { const volatile float q = (w[j] + v[j]) * x[j]; y[j] = q; }   // volatile: rounded here
        for (int h = 8; h; h >>= 1) for (int j = 0; j < h; j++) y[j] += y[j + h];
        dx = (int)(y[0] * 177.445678f);
#endif
        dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
        const int p = squash(dx);
        const int bit = code(c, byte >> (7 - half * 4 - k) & 1, p);
        const float e = (float)((bit << 12) - p) * m->lr;
#ifdef MX_SIMD
        const __m512 ve = _mm512_set1_ps(e);
        _mm512_store_ps(w, _mm512_fmadd_ps(x, ve, vw));
        _mm512_store_ps(v, _mm512_fmadd_ps(x, ve, vv));
        const __m256i n = _mm256_and_si256(s, _mm256_set1_epi16(15));
        const __m256i d = _mm256_sub_epi16(_mm256_set1_epi16(bit ? 4095 : 0), p16);
        const __m256i np = _mm256_add_epi16(p16, _mm256_mulhrs_epi16(d, _mm256_permutexvar_epi16(n, _mm256_load_si256((const __m256i *)MX_RATE))));
        _mm256_store_si256((__m256i *)t, _mm256_or_si256(_mm256_slli_epi16(np, 4), _mm256_min_epi16(_mm256_add_epi16(n, _mm256_set1_epi16(1)), _mm256_set1_epi16(15))));
#else
        for (int j = 0; j < 16; j++) {
            w[j] = fmaf(x[j], e, w[j]); v[j] = fmaf(x[j], e, v[j]);
            const int n = t[j] & 15, o = t[j] >> 4;
            t[j] = (uint16_t)((o + ((((bit ? 4095 : 0) - o) * MX_RATE[n] + (1 << 14)) >> 15)) << 4 | (n < 15 ? n + 1 : 15));
        }
#endif
        c0 = c0 << 1 | bit;
    }
    return c0;
}

static inline int mx_expected(Mx *m, Coder *c, int is, int byte) {
    const int lq = mx_len64(m->len);
    Ctr *s[3] = {&m->e1[lq * 2 + ((m->c4 & 255) == (uint32_t)byte)], &m->e2[mx_mix(((uint32_t)byte << 16 | (m->c4 & 0xffff)) * 0x9E3779B1u) >> 16], &m->e3[(m->ehist & 255) * 64 + lq]};
    float x[4], *w = &m->ew[lq * 4], y = 0;
    for (int k = 0; k < 4; k++) { x[k] = k < 3 ? (float)STRETCH[*s[k] >> 20] / 256.0f : 1.0f; y = fmaf(w[k], x[k], y); }
    int d = (int)(y * 256);
    d = d < -2047 ? -2047 : d > 2047 ? 2047 : d;
    int p = squash(d);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    const int bit = code(c, is, p);
    const float e = (float)((bit << 12) - p) * (0.004f / 4096);
    for (int k = 0; k < 4; k++) w[k] = fmaf(e, x[k], w[k]);
    for (int k = 0; k < 3; k++) ctr_upd(s[k], bit, 255);
    m->ehist = m->ehist << 1 | (uint32_t)bit;
    return bit;
}

// The history after byte i.
static inline void mx_seen(Mx *m, const uint8_t *buf, int64_t i, int byte) {
    m->c8 = m->c8 << 8 | m->c4 >> 24;
    m->c4 = m->c4 << 8 | (uint32_t)byte;
    if (m->len > 0 && buf[m->ptr] == byte) { m->ptr++; m->len += m->len < 65535; } else m->len = 0;
    if (i + 1 >= MX_LEN) {
        int32_t *at = &m->at[mx_mix(m->c4 * 0x9E3779B1u + (m->c8 & 0xffff) * 0x85EBCA6Bu) >> (32 - m->ab)];
        if (!m->len && *at && !memcmp(buf + *at - MX_LEN, buf + i + 1 - MX_LEN, MX_LEN)) { m->len = MX_LEN; m->ptr = *at; }
        *at = (int32_t)(i + 1);
    }
}

// Codes the n bytes of buf, or decodes them into it.
static void mx_code(Coder *c, uint8_t *buf, int64_t n) {
    Mx *m = mx_new(n);
    enum { AHEAD = 4 };
    uint32_t h[AHEAD][2][16] __attribute__((aligned(64)));      // when encoding: the hashes of the next bytes, already on their way
    if (!c->dec) {
        for (int64_t i = 0; i < AHEAD - 1 && i < n; i++) {
            m->pos = i;
            mx_hash(m, h[i][0]); mx_hash2(h[i][0], h[i][1], buf[i] >> 4);
            m->c8 = m->c8 << 8 | m->c4 >> 24; m->c4 = m->c4 << 8 | buf[i];
        }
        m->c4 = m->c8 = 0;
    } else { mx_hash(m, h[0][0]); }
    for (int64_t i = 0; i < n; i++) {
        int pb = m->len > 0 ? buf[m->ptr] | 256 : 0, byte;
        if (!(i & 255)) {                             // it learns fast at first
            // each step is rounded by itself (volatile): fused, they would differ from one build to another
            const volatile float part = MX_COOL / (float)(MX_COOL + i), more = MX_LR1 * part, sum = MX_LR + more;
            m->lr = sum * (0.69314718f / 4096);
        }
        uint32_t (*g)[16] = h[c->dec ? 0 : i % AHEAD];
        if (!c->dec && i + AHEAD - 1 < n) {
            const int64_t j = i + AHEAD - 1;
            uint32_t (*q)[16] = h[j % AHEAD];
            const uint32_t c4 = m->c4, c8 = m->c8;
            uint64_t past;
            if (j >= 8) { memcpy(&past, buf + j - 8, 8); past = __builtin_bswap64(past); }
            else { past = 0; for (int64_t k = 0; k < j; k++) past = past << 8 | buf[k]; }
            m->c4 = (uint32_t)past; m->c8 = (uint32_t)(past >> 32); m->pos = j;
            mx_hash(m, q[0]); mx_hash2(q[0], q[1], buf[j] >> 4);
            mx_fetch(m, q[0]); mx_fetch(m, q[1]);
            m->c4 = c4; m->c8 = c8;
        }
        if (m->len >= MX_ESC && mx_expected(m, c, c->dec ? 0 : buf[i] == (pb & 255), pb & 255)) byte = pb & 255;
        else {
            if (m->len >= MX_ESC) pb = 0;             // that byte is ruled out
            const int lq = pb ? 1 + (m->len >= 7) : 0, dec = c->dec;
            byte = dec ? 0 : buf[i];
            if (dec) { m->pos = i; mx_hash(m, g[0]); }
            mx_rows(m, g[0], 0, pb);
            mx_in(m, dec ? -1 : byte >> 4);
            int c0 = mx_nibble(m, c, byte, 0, 1, lq);
            mx_back(m, dec ? -1 : byte >> 4);
            if (dec) mx_hash2(g[0], g[1], (uint32_t)c0 & 15);
            mx_rows(m, g[1], 1 + (c0 & 15), pb);
            mx_in(m, dec ? -1 : byte & 15);
            c0 = mx_nibble(m, c, byte, 1, c0, lq);
            mx_back(m, dec ? -1 : byte & 15);
            byte = c0 & 255;
        }
        if (c->dec) buf[i] = (uint8_t)byte;
        mx_seen(m, buf, i, byte);
        if (c->dec && m->len < MX_ESC) { m->pos = i + 1; mx_hash(m, h[0][0]); mx_fetch(m, h[0][0]); }
    }
#ifdef MX_TRAIN
    if (!c->dec && n >= 1 << 16 && getenv("MX_DUMP")) { FILE *f = fopen(getenv("MX_DUMP"), "ab"); fwrite(m->w, 4, 1024 * 16, f); fwrite(m->v, 4, 2048 * 16, f); fclose(f); }
#endif
    mx_free(m);
}
