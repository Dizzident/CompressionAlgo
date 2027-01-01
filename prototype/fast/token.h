// Tables, logs, JSON and code hold values, and most of them have been there before: this coder guesses whole tokens.
//
// A token is a run of letters, a number, or a run of other bytes up to the end of the line, of at most TK_LONG bytes. A number is
// a run of digits, and may have a point and more digits. Contexts such as "the column
// and the value above" each remember the last two tokens that came after them. They vote, and one decision says whether the winner
// is right. That takes the place of some forty decisions, so it is faster than coding bytes as well as smaller. What no
// context knows is spelled: a letter at a time by a mixing predictor that sees the token's place, and a number digit by digit,
// where each digit is told where the number expected would lie.
//
// The arithmetic is that of vectors of 8 and 16 lanes, a lane to a context. No multiplication and addition may be fused, so that every
// build agrees; that is what the pragma below is for.
#pragma once
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include "coder.h"
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(DC_PLAIN)
#define TK_SIMD 1
#elif defined(__AVX2__) && !defined(DC_PLAIN)
#define TK_HALF 1            // the same with vectors of half that length
#endif
#define TK_IN static __attribute__((always_inline)) inline

#ifndef TK_LR
#define TK_LR 0.0011f
#endif
#ifndef TK_CLR
#define TK_CLR 0.0005f
#endif
#ifndef TK_LIMIT
#define TK_LIMIT 30
#endif
#ifndef TK_MAIN
#define TK_MAIN 10000
#endif
#ifndef TK_FLOOR
#define TK_FLOOR 2
#endif
#ifndef TK_ASK
#define TK_ASK 32768
#endif
#ifndef TK_FIXED
#define TK_FIXED 120
#endif
#ifndef TK_QUICK
#define TK_QUICK 0.985f
#endif
#ifndef TK_FORM1
#define TK_FORM1 0.95f
#endif
#ifndef TK_FORM2
#define TK_FORM2 0.95f
#endif
#ifndef TK_FALL
#define TK_FALL 3
#endif
#ifndef TK_STEPLR
#define TK_STEPLR 0.01f
#endif
#ifndef TK_STEPAFTER
#define TK_STEPAFTER 4
#endif
#ifndef TK_STEPBORN
#define TK_STEPBORN 0.4f
#endif
#ifndef TK_SB
#define TK_SB 13
#endif
#ifdef TK_COUNTS
static long tk_counts[4];
#define QCOUNT(k) tk_counts[k]++
#else
#define QCOUNT(k) (void)0
#endif
#ifndef TK_GU
#define TK_GU 2
#endif
#ifndef TK_NOISE
#define TK_NOISE 3.4f
#endif
#ifndef TK_HL
#define TK_HL 0.025f
#endif
#ifndef TK_TB
#define TK_TB 14
#endif
#ifndef TK_GB
#define TK_GB 13
#endif
enum { TK_LONG = 40, TK_GUESSES = TK_GU, TK_T = 13, TK_A = 8, TK_SETS = 2048, TK_SMOOTH = 1024, TK_NUMS = 4096, TK_STARTS = 1 << 14, TK_COLS = 1 << 14 };
typedef float TkF __attribute__((vector_size(64)));
typedef int32_t TkI __attribute__((vector_size(64)));
typedef uint32_t TkU __attribute__((vector_size(64)));
typedef float TkF8 __attribute__((vector_size(32)));
typedef int32_t TkI8 __attribute__((vector_size(32)));
typedef uint32_t TkU8 __attribute__((vector_size(32)));
typedef float TkF4 __attribute__((vector_size(16)));

// ---- one of 16 symbols at once: half a letter, a digit, a length
// Each context has a row of 16 probabilities. Their logarithms are added up with weights, and what comes out is made a distribution
// again: for two symbols that is logistic mixing. So a letter takes two steps and a digit one, not nine and four. A float's bits, read
// as an integer, serve as its logarithm, and an integer read as a float's bits undoes exactly that.
typedef struct { uint16_t p[16]; } __attribute__((aligned(32))) TkSlot;   // 15 bits each. The bits on top, from the first: 4 how many times it was here, 4 how many times the same came in a row, 8 of the hash
typedef struct {
    TkSlot *t;
    int tb;
    float spent;                                          // what the last symbols cost, in bits
    float w[2][TK_SETS][TK_A] __attribute__((aligned(64))), conf[256][TK_A] __attribute__((aligned(64)));   // the weights: two sets' and what the 8 bits say, added up
#ifdef TK_TRAIN
    float used[2][TK_SETS], cused[256];
#endif
} TkBank;
static uint16_t TK_PACE[16];
static uint32_t TK_PACE4[16] __attribute__((aligned(64)));           // twice in each
typedef struct { uint32_t c1, c2, n, chk; } __attribute__((aligned(16))) TkGuess;       // the last two tokens; n: how often the first came << 2 | whether it did the last two times
typedef struct { uint32_t off, last; uint8_t len, cls, sep, more; } TkWord;   // last: which token it last was, and one more;   // more: a number's digits before the point; or whether the line ends
typedef struct { uint32_t above, back, right, was; } TkCol;   // a place in a line: the last token there; how many tokens before it the same one stood, how often that held
typedef struct { int yes, no, points; uint32_t same, rest, form[2]; int before; } TkNum;   // how often a float of 32 bits told the digits, and not; the digits after the point

static TkU TK_LANE, TK_SALT, TK_TURN;
static TkI TK_FROM[4], TK_LASTS, TK_KEPT;           // where each lane of a guess takes its context from; which lanes are kept in tables
static TkU8 TK_NEXT8;
static float TK_SQ[4096];
static pthread_once_t tk_once = PTHREAD_ONCE_INIT;
static void tk_tables(void) {
    for (int i = 0; i < 16; i++) { TK_LANE[i] = (uint32_t)i * 256; if (i < 8) TK_NEXT8[i] = (uint32_t)i; }
    for (int i = 0; i < 16; i++) { const int r = (int)(65536 / (i + 1.5)), least = 65536 / TK_LIMIT; TK_PACE[i] = (uint16_t)(i == 15 || r < least ? least : r); TK_PACE4[i] = TK_PACE[i] * 0x10001u; }
    for (int i = 0; i < 4096; i++) { const double p = floor(65536 / (1 + exp(-((i + 0.5) * 24 / 4096 - 12))) + 0.5); TK_SQ[i] = (float)(p < 1 ? 1 : p > 65535 ? 65535 : p); }
}

TK_IN uint32_t tk_h(uint32_t a, uint32_t b) { uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA6Bu; h ^= h >> 15; h *= 0xC2B2AE35u; return h ^ h >> 13; }
TK_IN uint32_t tk_h3(uint32_t a, uint32_t b, uint32_t c) { return tk_h(tk_h(a, b), c); }
TK_IN uint32_t tk_h4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return tk_h(tk_h3(a, b, c), d); }
TK_IN TkU tk_mix16(TkU h) { h ^= h >> 15; h *= 0x2C1B3C6Du; return h ^ h >> 13; }
TK_IN TkU8 tk_mix(TkU8 h) { h ^= h >> 15; h *= 0x2C1B3C6Du; return h ^ h >> 13; }
#ifdef TK_HALF
TK_IN __m256i tk_half(TkU x, int k) { union { TkU x; __m256i h[2]; } u; u.x = x; return u.h[k]; }
TK_IN TkU tk_two(__m256i a, __m256i b) { union { TkU x; __m256i h[2]; } u; u.h[0] = a; u.h[1] = b; return u.x; }
TK_IN __m256i tk_lanes16(__m256i of) { const __m256i b = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, (short)32768); return _mm256_cmpeq_epi16(_mm256_and_si256(of, b), b); }     // a mask's bits, as lanes
#endif
#ifdef TK_HALF
TK_IN TkU tk_all(uint32_t v) { const __m256i a = _mm256_set1_epi32((int)v); return tk_two(a, a); }
TK_IN TkF tk_allf(float v) { const __m256i a = _mm256_castps_si256(_mm256_set1_ps(v)); return (TkF)tk_two(a, a); }
#else
TK_IN TkU tk_all(uint32_t v) { return (TkU){} + v; }
TK_IN TkF tk_allf(float v) { return (TkF){} + v; }
#endif
// Where a is b, isn't b, or is larger than b; and the numbers of x at the places `at`.
#ifdef TK_HALF
#define TK_BOTH(f) tk_two(f(0), f(1))
TK_IN TkI tk_same(TkU a, TkU b) {
    #define F(k) _mm256_cmpeq_epi32(tk_half(a, k), tk_half(b, k))
    return (TkI)TK_BOTH(F);
    #undef F
}
TK_IN TkI tk_other(TkU a, TkU b) { return ~tk_same(a, b); }
TK_IN TkI tk_over(TkU a, TkU b) {
    #define F(k) _mm256_xor_si256(_mm256_cmpeq_epi32(_mm256_min_epu32(tk_half(a, k), tk_half(b, k)), tk_half(a, k)), _mm256_set1_epi32(-1))
    return (TkI)TK_BOTH(F);
    #undef F
}
TK_IN TkU tk_move(TkU x, TkI at) {
    const __m256 lo = _mm256_castsi256_ps(tk_half(x, 0)), hi = _mm256_castsi256_ps(tk_half(x, 1));
    #define F(k) _mm256_castps_si256(_mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, tk_half((TkU)at, k)), _mm256_permutevar8x32_ps(hi, tk_half((TkU)at, k)), _mm256_castsi256_ps(_mm256_slli_epi32(tk_half((TkU)at, k), 28))))
    return TK_BOTH(F);
    #undef F
}
#else
TK_IN TkI tk_same(TkU a, TkU b) { return (TkI)(a == b); }
TK_IN TkI tk_other(TkU a, TkU b) { return (TkI)(a != b); }
TK_IN TkI tk_over(TkU a, TkU b) { return (TkI)(a > b); }
TK_IN TkU tk_move(TkU x, TkI at) { return __builtin_shuffle(x, at); }
#endif
TK_IN TkF tk_where(TkI is, TkF x) { return (TkF)((TkI)x & is); }
TK_IN TkF tk_either(TkI is, TkF x, TkF y) { return (TkF)(((TkI)x & is) | ((TkI)y & ~is)); }
TK_IN TkU tk_pick(TkI is, TkU x, TkU y) { return (x & (TkU)is) | (y & ~(TkU)is); }
TK_IN float tk_sum(TkF x) {
    TkF8 a, b; memcpy(&a, &x, 32); memcpy(&b, (const char *)&x + 32, 32); a += b;
    TkF4 c, d; memcpy(&c, &a, 16); memcpy(&d, (const char *)&a + 16, 16); c += d;
    return (c[0] + c[2]) + (c[1] + c[3]);
}
TK_IN uint32_t tk_bits(TkI is) {
#ifdef TK_SIMD
    return _mm512_movepi32_mask((__m512i)is);
#elif defined TK_HALF
    return (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(tk_half((TkU)is, 0))) | (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(tk_half((TkU)is, 1))) << 8;
#else
    uint32_t k = 0;
    for (int i = 0; i < 16; i++) k |= (uint32_t)(is[i] & 1) << i;
    return k;
#endif
}
TK_IN int tk_count(TkI is) {
#ifdef TK_SIMD
    return __builtin_popcount(_mm512_movepi32_mask((__m512i)is));
#elif defined TK_HALF
    return __builtin_popcount(tk_bits(is));
#else
    int k = 0;
    for (int i = 0; i < 16; i++) k -= is[i];
    return k;
#endif
}
TK_IN TkF tk_gather(const float *t, TkU at) {
#ifdef TK_SIMD
    return (TkF)_mm512_i32gather_ps((__m512i)at, t, 4);
#elif defined TK_HALF
    uint32_t a[16] __attribute__((aligned(64)));
    memcpy(a, &at, 64);
    #define EIGHT(i) _mm256_castps_si256(_mm256_setr_ps(t[a[i]], t[a[i + 1]], t[a[i + 2]], t[a[i + 3]], t[a[i + 4]], t[a[i + 5]], t[a[i + 6]], t[a[i + 7]]))
    return (TkF)tk_two(EIGHT(0), EIGHT(8));
    #undef EIGHT
#else
    TkF x;
    for (int i = 0; i < 16; i++) x[i] = t[at[i]];
    return x;
#endif
}
TK_IN void tk_scatter(float *t, TkU at, TkF x) {
#ifdef TK_SIMD
    _mm512_i32scatter_ps(t, (__m512i)at, (__m512)x, 4);
#elif defined TK_HALF
    uint32_t a[16] __attribute__((aligned(64)));
    float y[16] __attribute__((aligned(64)));
    memcpy(a, &at, 64); memcpy(y, &x, 64);
#pragma GCC unroll 16
    for (int i = 0; i < 16; i++) t[a[i]] = y[i];
#else
    for (int i = 0; i < 16; i++) t[at[i]] = x[i];
#endif
}
// ln(p / (65536 - p)), roughly: a float's bits, read as an integer, are its logarithm with straight lines between the powers of 2.
TK_IN TkF8 tk_stretch8(TkF8 p) { const TkF8 q = 65536.0f - p; return __builtin_convertvector((TkI8)p - (TkI8)q, TkF8) * (0x1p-23f * 0.6931472f); }
TK_IN TkF8 tk_gather8(const float *t, TkU8 at) {
#ifdef TK_SIMD
    return (TkF8)_mm256_i32gather_ps(t, (__m256i)at, 4);
#elif defined TK_HALF
    uint32_t a[8] __attribute__((aligned(32)));
    memcpy(a, &at, 32);
    return (TkF8)_mm256_setr_ps(t[a[0]], t[a[1]], t[a[2]], t[a[3]], t[a[4]], t[a[5]], t[a[6]], t[a[7]]);
#else
    TkF8 x;
    for (int i = 0; i < 8; i++) x[i] = t[at[i]];
    return x;
#endif
}
TK_IN void tk_scatter8(float *t, TkU8 at, TkF8 x) {
#ifdef TK_SIMD
    _mm256_i32scatter_ps(t, (__m256i)at, (__m256)x, 4);
#elif defined TK_HALF
    uint32_t a[8] __attribute__((aligned(32)));
    float y[8] __attribute__((aligned(32)));
    memcpy(a, &at, 32); memcpy(y, &x, 32);
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) t[a[i]] = y[i];
#else
    for (int i = 0; i < 8; i++) t[at[i]] = x[i];
#endif
}
TK_IN TkF tk_stretch(TkF p) { const TkF q = 65536.0f - p; return __builtin_convertvector((TkI)p - (TkI)q, TkF) * (0x1p-23f * 0.6931472f); }
TK_IN float tk_squash(float d) { return TK_SQ[(int)((d + 12.0f) * (4096.0f / 24))]; }

// Codes one bit with p, the 16-bit probability that it is 1; as code() in coder.h.
TK_IN int tk_code(Coder *c, int bit, uint32_t p) {
    const uint64_t x1 = c->x1, x2 = c->x2, xmid = x1 + ((x2 - x1) >> 16) * p;
    if (c->dec) bit = c->x <= xmid;
    uint64_t lo = bit ? x1 : xmid + 1, hi = bit ? xmid : x2;
    while (__builtin_expect((lo ^ hi) >> 32 == 0, 0)) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo; c->x2 = hi;
    return bit;
}
TK_IN float tk_cost(uint32_t k) { const float a = (float)k, b = 65536.0f; int32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return (float)(y - x) * 0x1p-23f; }
// The mixed prediction d is corrected by what came of such ones in this context, and coded.
TK_IN int tk_decide(Coder *c, float *a, float d, float learn, int bit, float *error, float *spent) {
    d = d < -11.99f ? -11.99f : d > 11.99f ? 11.99f : d;
    const float p = tk_squash(d), z = (d < -7.99f ? -7.99f : d > 7.99f ? 7.99f : d) * 2.0f + 16.0f;
    const int at = (int)z;
    const float right = z - (float)at, left = 1.0f - right;
    if (__builtin_expect(a[32] == 0, 0)) for (int i = 0; i < 33; i++) a[i] = tk_squash((float)(i - 16) * 0.5f);
    const float q = ((a[at] * left + a[at + 1] * right) + p) * 0.5f;
    uint32_t k = (uint32_t)q;
    k = k < 6 ? 6 : k > 65530 ? 65530 : k;
    bit = tk_code(c, bit, k);
    if (spent) *spent += tk_cost(bit ? k : 65536 - k);
    const float t = bit ? 65536.0f : 0.0f;
    a[at] += (t - a[at]) * (learn * left); a[at + 1] += (t - a[at + 1]) * (learn * right);
    *error = (t - p) * (1.0f / 65536);
    return bit;
}

// A digit that nothing is known of, at once: a tenth of the range is each one's.
TK_IN int tk_even(Coder *c, int d) {
    const uint64_t part = (c->x2 - c->x1) / 10;
    if (__builtin_expect(part < 1u << 20, 0)) {           // the bounds lie close on both sides of a multiple of 2^32: bit by bit, which always works
        int v = 0;
        for (int z = 3; z >= 0; z--) v = v << 1 | tk_code(c, d >> z & 1, 32768);
        return v > 9 ? 9 : v;
    }
    if (c->dec) { const uint64_t q = (c->x - c->x1) / part; d = q > 9 ? 9 : (int)q; }
    uint64_t lo = c->x1 + part * (uint64_t)d, hi = lo + part - 1;
    while ((lo ^ hi) >> 32 == 0) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo; c->x2 = hi;
    return d;
}

// ---- what was learned beforehand, from other files (born.py)
enum { TK_BORN = 518 };
TK_IN int tk_alike(int which, int z, int s) {             // which sets of weights start alike
    if (!which) return !z ? (s < 160 ? s : 0) : s < 288 ? 160 + s : 448;
    return !z ? 449 + (s < 64 ? s : s >= 1024 && s < 1027 ? s - 960 : 0) : 516 + (s >= 1024);
}
#ifndef TK_UNBORN
#include "born_tk.h"
#ifndef FC_KEEP
#define FC_KEEP 0.99            // how much of what least squares know outlives the next number
#endif
#ifndef FC_FROM
#define FC_FROM 8
#endif
#include "forecast.h"
#include "relate.h"
#endif
static void tk_bank_init(TkBank *b, int tb, int which, TkSlot *t) {
    memset(b, 0, sizeof *b);
    b->tb = tb;
    b->t = t;
    for (size_t i = 0; i < (size_t)TK_A << tb; i++) for (int k = 0; k < 16; k++) b->t[i].p[k] = 2048;
#ifdef TK_UNBORN
    for (int z = 0; z < 2; z++) for (int s = 0; s < TK_SETS; s++) for (int i = 0; i < TK_A; i++) b->w[z][s][i] = 0.15f;
#else
    for (int z = 0; z < 2; z++) for (int s = 0; s < TK_SETS; s++) for (int i = 0; i < TK_A; i++) b->w[z][s][i] = (float)BORN_W[tk_alike(which, z, s)][i] / 1024.0f;
    for (int s = 0; s < 256; s++) for (int i = 0; i < TK_A; i++) b->conf[s][i] = (float)BORN_CONF[which][s][i] / 1024.0f;
#endif
}
#ifdef TK_TRAIN
static struct { TkBank text, digits; float p[16 * 256][2], g[3][TK_GUESSES][1024][16], gused[3][TK_GUESSES][1024], quick[2][64][2]; } TK_LEARNED;
#endif

TK_IN TkF8 tk_sums(const TkF *m) {                        // the sum of each of 8 rows
#ifdef TK_SIMD
    __m512 a[4], b[2];
    for (int i = 0; i < 4; i++) a[i] = _mm512_add_ps(_mm512_unpacklo_ps((__m512)m[i], (__m512)m[i + 4]), _mm512_unpackhi_ps((__m512)m[i], (__m512)m[i + 4]));
    for (int i = 0; i < 2; i++) b[i] = _mm512_add_ps(_mm512_unpacklo_ps(a[i], a[i + 2]), _mm512_unpackhi_ps(a[i], a[i + 2]));   // each quarter: rows i, i + 2, i + 4, i + 6
    const __m512 c = _mm512_add_ps(_mm512_shuffle_f32x4(b[0], b[1], 0x88), _mm512_shuffle_f32x4(b[0], b[1], 0xdd));   // quarters: b[0] twice, b[1] twice
    const __m512 d = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15), c);
    return (TkF8)_mm256_add_ps(_mm512_castps512_ps256(d), _mm512_extractf32x8_ps(d, 1));
#elif defined TK_HALF
    __m128 c[2][2];                                       // rows i, i + 2, i + 4, i + 6, by halves
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        __m256 a[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) { const __m256 x = _mm256_castsi256_ps(tk_half((TkU)m[i], f)), y = _mm256_castsi256_ps(tk_half((TkU)m[i + 4], f)); a[i] = _mm256_add_ps(_mm256_unpacklo_ps(x, y), _mm256_unpackhi_ps(x, y)); }
#pragma GCC unroll 2
        for (int i = 0; i < 2; i++) { const __m256 b = _mm256_add_ps(_mm256_unpacklo_ps(a[i], a[i + 2]), _mm256_unpackhi_ps(a[i], a[i + 2])); c[i][f] = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1)); }
    }
    const __m128 e = _mm_add_ps(c[0][0], c[0][1]), o = _mm_add_ps(c[1][0], c[1][1]);
    return (TkF8)_mm256_set_m128(_mm_unpackhi_ps(e, o), _mm_unpacklo_ps(e, o));
#else
    TkF8 x;
    for (int i = 0; i < 8; i++) {                         // added up in the same order as above
        float q[4];
        for (int k = 0; k < 4; k++) q[k] = (m[i][4 * k] + m[i][4 * k + 2]) + (m[i][4 * k + 1] + m[i][4 * k + 3]);
        x[i] = (q[0] + q[1]) + (q[2] + q[3]);
    }
    return x;
#endif
}
// The rows for the 8 contexts h. Two slots share a line of the cache: the one with this hash, or else the one that was used less often,
// which starts anew.
typedef struct {
    TkF L[TK_A];                                          // log2(16 p) for each symbol, roughly, times 2^23
    uint16_t row[TK_A][16] __attribute__((aligned(32)));  // the probabilities, without the bits on top
    uint32_t to[TK_A] __attribute__((aligned(32))), meta[TK_A] __attribute__((aligned(32))), check[TK_A] __attribute__((aligned(32)));   // where, how often and how often the same, and the hash's 8 bits
} TkRows;
TK_IN void tk_rows(const TkBank *b, TkU8 h, TkRows *r) {
    const TkI one = (TkI)((TkF){} + 2048.0f);
#ifdef TK_SIMD
    const __m256i i15 = _mm256_set1_epi32(15), i255 = _mm256_set1_epi32(255), check = _mm256_and_si256((__m256i)h, i255);
    const __m256i first = _mm256_or_si256(_mm256_and_si256(_mm256_srl_epi32((__m256i)h, _mm_cvtsi32_si128(32 - b->tb)), _mm256_set1_epi32(~1)), _mm256_sll_epi32((__m256i)TK_NEXT8, _mm_cvtsi32_si128(b->tb)));
    _Static_assert(sizeof(TkSlot) == 32, "places are kept in bytes");
    const char *const t = (const char *)b->t;
    uint32_t at[TK_A] __attribute__((aligned(32))), keep[TK_A] __attribute__((aligned(32))), fresh[TK_A] __attribute__((aligned(32)));
    const __m256i place = _mm256_slli_epi32(first, 5);
    _mm256_store_si256((__m256i *)at, place);
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) at[i] = _mm512_movepi16_mask(_mm512_load_si512(t + at[i]));   // the bits on top of both
    const __m256i both = _mm256_load_si256((const __m256i *)at), m0 = _mm256_and_si256(both, _mm256_set1_epi32(0xffff)), m1 = _mm256_srli_epi32(both, 16);
    const __mmask8 is0 = _mm256_cmpeq_epi32_mask(_mm256_srli_epi32(m0, 8), check), is1 = _mm256_cmpeq_epi32_mask(_mm256_srli_epi32(m1, 8), check);
    const __mmask8 way = (__mmask8)(~is0 & (is1 | _mm256_cmplt_epu32_mask(_mm256_and_si256(m1, i15), _mm256_and_si256(m0, i15)))), known = is0 | is1;
    _mm256_store_si256((__m256i *)r->to, _mm256_mask_add_epi32(place, way, place, _mm256_set1_epi32(32)));
    _mm256_store_si256((__m256i *)r->meta, _mm256_maskz_and_epi32(known, _mm256_mask_mov_epi32(m0, way, m1), i255));
    _mm256_store_si256((__m256i *)r->check, check);
    _mm256_store_si256((__m256i *)keep, _mm256_maskz_set1_epi32(known, 0x7fff7fff));
    _mm256_store_si256((__m256i *)fresh, _mm256_maskz_set1_epi32((__mmask8)~known, 2048 << 16 | 2048));
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) {
        const __m256i x = _mm256_or_si256(_mm256_and_si256(_mm256_load_si256((const __m256i *)(t + r->to[i])), _mm256_set1_epi32((int)keep[i])), _mm256_set1_epi32((int)fresh[i]));
        _mm256_store_si256((__m256i *)r->row[i], x);
        r->L[i] = (TkF)_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(x))), (__m512i)one));
    }
#elif defined TK_HALF
    const __m256i i15 = _mm256_set1_epi32(15), i255 = _mm256_set1_epi32(255), check = _mm256_and_si256((__m256i)h, i255);
    const __m256i first = _mm256_or_si256(_mm256_and_si256(_mm256_srl_epi32((__m256i)h, _mm_cvtsi32_si128(32 - b->tb)), _mm256_set1_epi32(~1)), _mm256_sll_epi32((__m256i)TK_NEXT8, _mm_cvtsi32_si128(b->tb)));
    _Static_assert(sizeof(TkSlot) == 32, "places are kept in bytes");
    const char *const t = (const char *)b->t;
    uint32_t at[TK_A] __attribute__((aligned(32))), keep[TK_A] __attribute__((aligned(32))), fresh[TK_A] __attribute__((aligned(32)));
    const __m256i place = _mm256_slli_epi32(first, 5);
    _mm256_store_si256((__m256i *)at, place);
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) at[i] = (uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_load_si256((const __m256i *)(t + at[i])), _mm256_load_si256((const __m256i *)(t + at[i]) + 1)), 0xd8));   // the bits on top of both
    const __m256i both = _mm256_load_si256((const __m256i *)at), m0 = _mm256_and_si256(both, _mm256_set1_epi32(0xffff)), m1 = _mm256_srli_epi32(both, 16);
    const __m256i is0 = _mm256_cmpeq_epi32(_mm256_srli_epi32(m0, 8), check), is1 = _mm256_cmpeq_epi32(_mm256_srli_epi32(m1, 8), check);
    const __m256i way = _mm256_andnot_si256(is0, _mm256_or_si256(is1, _mm256_cmpgt_epi32(_mm256_and_si256(m0, i15), _mm256_and_si256(m1, i15)))), known = _mm256_or_si256(is0, is1);
    _mm256_store_si256((__m256i *)r->to, _mm256_add_epi32(place, _mm256_and_si256(way, _mm256_set1_epi32(32))));
    _mm256_store_si256((__m256i *)r->meta, _mm256_and_si256(_mm256_and_si256(known, _mm256_blendv_epi8(m0, m1, way)), i255));
    _mm256_store_si256((__m256i *)r->check, check);
    _mm256_store_si256((__m256i *)keep, _mm256_and_si256(known, _mm256_set1_epi32(0x7fff7fff)));
    _mm256_store_si256((__m256i *)fresh, _mm256_andnot_si256(known, _mm256_set1_epi32(2048 << 16 | 2048)));
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) {
        const __m256i x = _mm256_or_si256(_mm256_and_si256(_mm256_load_si256((const __m256i *)(t + r->to[i])), _mm256_set1_epi32((int)keep[i])), _mm256_set1_epi32((int)fresh[i]));
        _mm256_store_si256((__m256i *)r->row[i], x);
        #define LOG(y) _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(y))), tk_half((TkU)one, 0))))
        r->L[i] = (TkF)tk_two(LOG(_mm256_castsi256_si128(x)), LOG(_mm256_extracti128_si256(x, 1)));
        #undef LOG
    }
#else
    for (uint32_t i = 0; i < TK_A; i++) {
        const uint32_t at = i << b->tb | (h[i] >> (32 - b->tb) & ~1u), check = h[i] & 255;
        const TkSlot *const two = b->t + at;
        uint32_t m0 = 0, m1 = 0;
        for (int k = 0; k < 16; k++) { m0 |= (uint32_t)(two[0].p[k] >> 15) << k; m1 |= (uint32_t)(two[1].p[k] >> 15) << k; }
        const uint32_t is0 = m0 >> 8 == check, is1 = m1 >> 8 == check, way = is0 ? 0 : is1 ? 1 : (m1 & 15) < (m0 & 15), known = is0 | is1;
        for (int k = 0; k < 16; k++) r->row[i][k] = known ? two[way].p[k] & 0x7fff : 2048;
        TkI p;
        for (int k = 0; k < 16; k++) p[k] = r->row[i][k];
        r->L[i] = __builtin_convertvector((TkI)__builtin_convertvector(p, TkF) - one, TkF);
        r->to[i] = (at + way) * 32; r->meta[i] = known ? (way ? m1 : m0) & 255 : 0; r->check[i] = check;
    }
#endif
}
// The rows learn that v came.
TK_IN void tk_came(TkBank *b, const TkRows *r, int v) {
#ifdef TK_SIMD
    const __m256i i15 = _mm256_set1_epi32(15), i1 = _mm256_set1_epi32(1), meta = _mm256_load_si256((const __m256i *)r->meta), n = _mm256_and_si256(meta, i15), same = _mm256_srli_epi32(meta, 4);
    const uint16_t *const c = r->row[0] + v;
    const __m128i was = _mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_cvtsi32_si128(c[0]), c[16], 1), c[32], 2), c[48], 3), c[64], 4), c[80], 5), c[96], 6), c[112], 7);
    const __mmask8 main = _mm_cmpgt_epu16_mask(was, _mm_set1_epi16(TK_MAIN)) | _mm256_testn_epi32_mask(n, n);
    const __m256i now = _mm256_mask_min_epu32(_mm256_srli_epi32(same, 2), main, _mm256_add_epi32(same, i1), i15);
    const __m256i pace = _mm512_castsi512_si256(_mm512_permutexvar_epi32(_mm512_castsi256_si512(n), _mm512_load_si512(TK_PACE4)));
    uint32_t top[TK_A] __attribute__((aligned(32))), by[TK_A] __attribute__((aligned(32))), up[TK_A] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)top, _mm256_or_si256(_mm256_or_si256(_mm256_min_epu32(_mm256_add_epi32(n, i1), i15), _mm256_slli_epi32(now, 4)), _mm256_slli_epi32(_mm256_load_si256((const __m256i *)r->check), 8)));
    _mm256_store_si256((__m256i *)by, pace);
    _mm256_store_si256((__m256i *)up, _mm256_srli_epi16(pace, 1));
    const __mmask16 at = (__mmask16)(1u << v);
    const __m256i high = _mm256_set1_epi16((short)0x8000), full = _mm256_set1_epi16(0x7fff);
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) {
        const __m256i p = _mm256_load_si256((const __m256i *)r->row[i]), q = _mm256_sub_epi16(p, _mm256_mulhi_epu16(p, _mm256_set1_epi32((int)by[i])));
        const __m256i x = _mm256_min_epu16(_mm256_mask_add_epi16(q, at, q, _mm256_set1_epi32((int)up[i])), full);
        _mm256_store_si256((__m256i *)((char *)b->t + r->to[i]), _mm256_mask_add_epi16(x, (__mmask16)top[i], x, high));
    }
#elif defined TK_HALF
    const __m256i i15 = _mm256_set1_epi32(15), i1 = _mm256_set1_epi32(1), meta = _mm256_load_si256((const __m256i *)r->meta), n = _mm256_and_si256(meta, i15), same = _mm256_srli_epi32(meta, 4);
    const uint16_t *const c = r->row[0] + v;
    const __m128i was = _mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_insert_epi16(_mm_cvtsi32_si128(c[0]), c[16], 1), c[32], 2), c[48], 3), c[64], 4), c[80], 5), c[96], 6), c[112], 7);
    const __m256i main = _mm256_or_si256(_mm256_cvtepi16_epi32(_mm_cmpgt_epi16(was, _mm_set1_epi16(TK_MAIN))), _mm256_cmpeq_epi32(n, _mm256_setzero_si256()));   // 15 bits
    const __m256i now = _mm256_blendv_epi8(_mm256_srli_epi32(same, 2), _mm256_min_epu32(_mm256_add_epi32(same, i1), i15), main);
    const __m256i pace = _mm256_castps_si256(_mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_load_ps((const float *)TK_PACE4), n), _mm256_permutevar8x32_ps(_mm256_load_ps((const float *)TK_PACE4 + 8), n), _mm256_castsi256_ps(_mm256_slli_epi32(n, 28))));
    uint32_t top[TK_A] __attribute__((aligned(32))), by[TK_A] __attribute__((aligned(32))), up[TK_A] __attribute__((aligned(32)));
    const __m256i tops = _mm256_or_si256(_mm256_or_si256(_mm256_min_epu32(_mm256_add_epi32(n, i1), i15), _mm256_slli_epi32(now, 4)), _mm256_slli_epi32(_mm256_load_si256((const __m256i *)r->check), 8));
    _mm256_store_si256((__m256i *)top, _mm256_or_si256(tops, _mm256_slli_epi32(tops, 16)));
    _mm256_store_si256((__m256i *)by, pace);
    _mm256_store_si256((__m256i *)up, _mm256_srli_epi16(pace, 1));
    const __m256i at = tk_lanes16(_mm256_set1_epi16((short)(1u << v))), full = _mm256_set1_epi16(0x7fff);
#pragma GCC unroll 8
    for (int i = 0; i < TK_A; i++) {
        const __m256i p = _mm256_load_si256((const __m256i *)r->row[i]), q = _mm256_sub_epi16(p, _mm256_mulhi_epu16(p, _mm256_set1_epi32((int)by[i])));
        const __m256i x = _mm256_min_epu16(_mm256_add_epi16(q, _mm256_and_si256(at, _mm256_set1_epi32((int)up[i]))), full);
        _mm256_store_si256((__m256i *)((char *)b->t + r->to[i]), _mm256_or_si256(x, _mm256_slli_epi16(tk_lanes16(_mm256_set1_epi32((int)top[i])), 15)));
    }
#else
    for (int i = 0; i < TK_A; i++) {
        const uint32_t n = r->meta[i] & 15, same = r->meta[i] >> 4, pace = TK_PACE[n];
        const uint32_t m = (n + (n < 15)) | (r->row[i][v] > TK_MAIN || !n ? same + (same < 15) : same >> 2) << 4 | r->check[i] << 8;
        for (int k = 0; k < 16; k++) {
            uint32_t p = r->row[i][k];
            p = p - (p * pace >> 16) + (k == v ? pace >> 1 : 0);
            b->t[r->to[i] / 32].p[k] = (uint16_t)((p > 0x7fff ? 0x7fff : p) | (m >> k & 1) << 15);
        }
    }
#endif
}
// Codes v, one of 16, with the contexts h and the sets of weights s0 and s1.
// more: what else is known, as one more row with a weight of its own, or NULL.
typedef struct { TkF p; float *weight; } TkMore;
TK_IN int tk_symbol_with(TkBank *b, Coder *c, TkU8 h, int v, int s0, int s1, const TkMore *more) {

    TkRows r;
    tk_rows(b, h, &r);
    const TkF *const L = r.L;
    const TkI one = (TkI)((TkF){} + 2048.0f);
    TkF8 *const w0 = (TkF8 *)b->w[0][s0], *const w1 = (TkF8 *)b->w[1][s1];
    TkU8 of;
    memcpy(&of, r.meta, 32);
    of = of * TK_A + TK_NEXT8;
    const TkF8 sure = tk_gather8(b->conf[0], of), w = (*w0 + *w1) + sure;
#ifdef TK_HALF
    float each[TK_A] __attribute__((aligned(32)));
    memcpy(each, &w, 32);
    #define BY(i) tk_allf(each[i]) * L[i]
#else
    #define BY(i) w[i] * L[i]
#endif
    TkF d = ((BY(0) + BY(1)) + (BY(2) + BY(3))) + ((BY(4) + BY(5)) + (BY(6) + BY(7)));
    #undef BY
    TkF also = {0};
    if (more) { also = __builtin_convertvector((TkI)more->p - one, TkF); d += tk_allf(*more->weight) * also; }
    const TkF most = (TkF){} + 50 * 0x1p23f;
#ifdef TK_HALF
    #define NEAR(k) _mm256_castps_si256(_mm256_max_ps(_mm256_set1_ps(-50 * 0x1p23f), _mm256_min_ps(_mm256_set1_ps(50 * 0x1p23f), _mm256_castsi256_ps(tk_half((TkU)d, k)))))
    (void)most;
    d = (TkF)tk_two(NEAR(0), NEAR(1));
    #undef NEAR
#else
    d = tk_either(d > most, most, d); d = tk_either(d < -most, -most, d);
#endif
    TkF P = (TkF)(__builtin_convertvector(d, TkI) + one);
    P = P * tk_allf(1.0f / tk_sum(P));
    const TkU F = (TkU)__builtin_convertvector(P * (float)(65536 - 16 * TK_FLOOR), TkI) + TK_FLOOR;
    uint32_t below[17] __attribute__((aligned(64)));      // how much of 65536 lies below each
#ifdef TK_SIMD
    __m512i G = _mm512_maskz_alignr_epi32(0xfffe, (__m512i)F, (__m512i)F, 15);
    G = _mm512_add_epi32(G, _mm512_maskz_alignr_epi32(0xfffe, G, G, 15));
    G = _mm512_add_epi32(G, _mm512_maskz_alignr_epi32(0xfffc, G, G, 14));
    G = _mm512_add_epi32(G, _mm512_maskz_alignr_epi32(0xfff0, G, G, 12));
    G = _mm512_add_epi32(G, _mm512_maskz_alignr_epi32(0xff00, G, G, 8));
    _mm512_store_si512(below, G);
#elif defined TK_HALF
    __m256i G[2];                                         // with each itself, so one place further on
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        __m256i x = tk_half(F, f);
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4)); x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
        G[f] = _mm256_add_epi32(x, _mm256_shuffle_epi32(_mm256_permute2x128_si256(x, x, 0x08), 0xff));
    }
    G[1] = _mm256_add_epi32(G[1], _mm256_permutevar8x32_epi32(G[0], _mm256_set1_epi32(7)));
    below[0] = 0;
    _mm256_storeu_si256((__m256i *)(below + 1), G[0]); _mm256_storeu_si256((__m256i *)(below + 9), G[1]);
#else
    for (uint32_t k = 0, sum = 0; k < 16; k++) { below[k] = sum; sum += F[k]; }
#endif
    below[16] = 65536;
    const uint64_t part = (c->x2 - c->x1) >> 16;
    if (__builtin_expect(part < 16, 0)) {                 // the bounds lie close on both sides of a multiple of 2^32: bit by bit, which always works
        int u = 0;
        for (int z = 3; z >= 0; z--) u = u << 1 | tk_code(c, v >> z & 1, 32768);
        v = u;
    } else {
        if (c->dec) {
            uint64_t q = (c->x - c->x1) / part;
            q = q > 65535 ? 65535 : q;
#ifdef TK_SIMD
            v = __builtin_popcount(_mm512_cmple_epu32_mask(G, _mm512_set1_epi32((int)q))) - 1;
#elif defined TK_HALF
            const __m256i Q = _mm256_set1_epi32((int)q);
            #define MORE(f) (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(G[f], Q)))
            v = __builtin_popcount(~(MORE(0) | MORE(1) << 8) & 0x7fff);
            #undef MORE
#else
            for (v = 15; below[v] > q; v--) {}
#endif
        }
        uint64_t lo = c->x1 + part * below[v], hi = v == 15 ? c->x2 : c->x1 + part * below[v + 1] - 1;
        while ((lo ^ hi) >> 32 == 0) {
            if (c->dec) c->x = c->x << 32 | coder_read(c);
            else coder_write(c, (uint32_t)(hi >> 32));
            lo <<= 32;
            hi = hi << 32 | 0xffffffffu;
        }
        c->x1 = lo; c->x2 = hi;
    }
    b->spent += tk_cost(below[v + 1] - below[v]);
    // ---- what is learned
#ifdef TK_TRAIN
    b->used[0][s0]++; b->used[1][s1]++; for (int i = 0; i < TK_A; i++) b->cused[r.meta[i]]++;
#endif
#ifdef TK_SIMD
    const TkF e = (TkF)_mm512_maskz_mov_ps((__mmask16)(1u << v), _mm512_set1_ps(1.0f)) - P;
#elif defined TK_HALF
    static const float HIT[32] __attribute__((aligned(64))) = {[16] = 1.0f};
    TkF e;
    memcpy(&e, HIT + 16 - v, 64);
    e -= P;
#else
    TkF e = -P;
    e[v] = 1.0f - P[v];
#endif
    TkF M[TK_A];
    for (int i = 0; i < TK_A; i++) M[i] = e * L[i];
    const TkF8 g = tk_sums(M), u = g * (TK_LR * 0x1p-23f);
    *w0 += u; *w1 += u;
    if (more) *more->weight += tk_sum(e * also) * (TK_STEPLR * 0x1p-23f);
    tk_scatter8(b->conf[0], of, sure + g * (TK_CLR * 0x1p-23f));
    tk_came(b, &r, v);
    return v;
}

TK_IN int tk_symbol(TkBank *b, Coder *c, TkU8 h, int v, int s0, int s1) { return tk_symbol_with(b, c, h, v, s0, s1, NULL); }

// ---- which contexts there are
// Of a guess: up to three of these, or the last so many tokens as one hash.
enum { G_0, G_T1, G_T2, G_T3, G_COL, G_ABOVE, G_FIRST, G_PFIRST, G_NP0, G_NP1, G_NP2, G_QV, G_MV, G_QN, G_N = 16 };
#ifndef TK_G
static const uint8_t TK_G[TK_T][4] = {{G_T1, G_MV}, {0, 0, 0, 2}, {G_T2, G_MV}, {0, 0, 0, 5}, {G_COL, G_FIRST}, {G_COL, G_NP1}, {G_T1, G_NP1, G_MV}, {0, 0, 0, 9}, {G_T2, G_NP2, G_MV}, {G_QV, G_NP1, G_T1}, {G_T1, G_FIRST, G_NP0}, {G_FIRST, G_NP0}, {G_NP0, G_NP2}};
#endif
// The last tokens, places and values that a context of a spelled letter may start from, and what of the letters so far it adds.
enum { V_0, V_T1, V_COL, V_O2, V_ABOVE, V_NP0, V_NP01, V_O3, V_T2, V_FIRSTCOL, V_COLNP0, V_COLABOVE, V_PLINECOL, V_T1NP1, V_T3, V_MV, V_QN, V_NP01COL, V_O4, V_T23, V_NP1COL, V_NP1, V_NP2COL, V_S };
enum { F_H = 1, F_UP = 2, F_CAND = 4, F_J = 8 };       // the letters so far; the letter above, and whether all were as above; the same for the best guess that failed; how many
typedef struct { uint8_t from, add; uint32_t last4, before4; } TkCtx;
#ifndef TK_S
static const TkCtx TK_S[TK_A] = {{V_0, F_H}, {V_COL, F_UP | F_J}, {V_0, F_J, 0xffff}, {V_0, 0, 0xdfdfdf}, {V_0, 0, 0xff}, {V_0, 0, ~0u}, {V_0, F_H | F_CAND}, {V_T2, F_H}};
#endif
typedef struct {
    TkBank text, digits;
    TkU8 sm[4], s4, s8, salt;                               // the contexts above as masks
    uint8_t sv[TK_A];
    float p[16 * 256] __attribute__((aligned(64)));   // how often a context is right, by what it remembers
    float g[3][TK_GUESSES][1024][16] __attribute__((aligned(64))), smooth[TK_GUESSES][TK_SMOOTH][33];
    TkNum num[TK_NUMS];
    uint16_t which[TK_NUMS];                               // their forecasts, in the order in which they first came: fore[which - 1]
    FcPlace *fore;
    uint32_t places;
    struct { float cost; uint32_t n; } noise[2 * TK_NUMS];   // what a digit cost lately, by where it is, and how many there were
    struct { uint32_t word, is; } start[TK_STARTS];         // the last word that began with these letters, and whether that was right
    float finish[5][256], finishes[256][33];
    uint32_t began[TK_NUMS];                               // the last number that began with these digits before its point
    float alike[1024], alikes[64][33];
    TkCol col[TK_COLS];
    struct { uint32_t word, run; } sure[1 << TK_SB];       // what came after the last two tokens, and how many times in a row
    uint32_t colrun[TK_COLS], numrun[TK_COLS];             // the same for a place in a line; and how many times in a row what was spelled there was a number
    float quick[5][64];                                    // how often such a run goes on
    TkGuess *t;
    int gb2;
    uint64_t *hash;                                        // the words' hashes and numbers
    TkWord *word;
    uint32_t words, room, slots;
    int64_t most;
} Tk;
TK_IN int64_t tk_takes(uint32_t room, uint32_t slots) { return 12 * ((int64_t)room + slots); }

TK_IN int tk_class(int b) { return ((b | 32) >= 'a' && (b | 32) <= 'z') || b >= 128 || b == '_' ? 1 : b >= '0' && b <= '9' ? 2 : 0; }
static uint32_t tk_word(Tk *m, const uint8_t *in, const uint8_t *p, int n, int sep) {
    uint64_t h = (uint64_t)n * 0x9E3779B97F4A7C15u;
    int i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t v; memcpy(&v, p + i, 8); h = (h ^ v) * 0x9FB21C651E98DF25u; h ^= h >> 32; }
    uint64_t v = 0;
    for (; i < n; i++) v = v << 8 | p[i];
    h = (h ^ v) * 0x9FB21C651E98DF25u; h ^= h >> 32;
    const uint32_t key = (uint32_t)h;
    uint32_t at = key & (m->slots - 1);
    for (; m->hash[at]; at = (at + 1) & (m->slots - 1)) {
        if (m->hash[at] >> 32 != key) continue;
        const uint32_t k = (uint32_t)m->hash[at];
        if (m->word[k].len == n && !memcmp(in + m->word[k].off, p, n)) return k;
    }
    const uint32_t k = ++m->words;
    m->hash[at] = (uint64_t)key << 32 | k;
    if (k + 1 >= m->room) { must(tk_takes(2 * m->room, m->slots) <= m->most); m->word = got(realloc(m->word, sizeof *m->word * (m->room *= 2))); }
    const int cls = tk_class(p[0]);
    int seps = 0, more = 0;
    if (cls == 0) { for (int j = 0; j < n; j++) seps += p[j] == sep; more = p[n - 1] == '\n'; }
    if (cls == 2) while (more < n && p[more] != '.') more++;
    m->word[k] = (TkWord){(uint32_t)(p - in), 0, (uint8_t)n, (uint8_t)cls, (uint8_t)seps, (uint8_t)more};
    if (k * 2 > m->slots) {
        const uint32_t old = m->slots;
        uint64_t *was = m->hash;
        must(tk_takes(m->room, 2 * m->slots) <= m->most);
        m->hash = got(calloc(m->slots *= 2, 8));
        for (uint32_t j = 0; j < old; j++) if (was[j]) {
            uint32_t a = (uint32_t)(was[j] >> 32) & (m->slots - 1);
            while (m->hash[a]) a = (a + 1) & (m->slots - 1);
            m->hash[a] = was[j];
        }
        free(was);
    }
    return k;
}

static pthread_once_t tk_once2 = PTHREAD_ONCE_INIT;
static void tk_lanes(void) {
    for (int i = 0; i < 16; i++) {
        TK_SALT[i] = (uint32_t)(i + 1) * 0x9E3779B1u; TK_TURN[i] = (uint32_t)(i + 15) % 16; TK_KEPT[i] = i < TK_T ? -1 : 0;
        for (int f = 0; f < 4; f++) TK_FROM[f][i] = i < TK_T ? TK_G[i][f] : 0;
        TK_LASTS[i] = TK_FROM[3][i] ? -1 : 0;
        TK_FROM[3][i] = TK_FROM[3][i] ? TK_FROM[3][i] - 1 : 0;
    }
}
// The slots of a guess as columns, and back. The last three lanes aren't kept in tables: they are z, a and b.
TK_IN void tk_recall(const TkGuess *t, TkU cx, int bits, TkGuess z, TkGuess a, TkGuess b, uint32_t *at, TkU *c1, TkU *c2, TkU *n, TkU *chk) {
    const TkU to = (cx >> (32 - bits)) + (TK_LANE >> 8 << bits), pair = to & ~1u;
    memcpy(at, &pair, 64);
#ifdef TK_SIMD
    __m512i r[2][4], u[4], v[2][4];
    #define PAIR(k) _mm256_load_si256((const __m256i *)(t + at[k]))
    #define TWICE(x) _mm256_broadcastsi128_si256(_mm_setr_epi32((int)(x).c1, (int)(x).c2, (int)(x).n, 0))
    #define ROWS(i, last) { const __m512i p = _mm512_inserti64x4(_mm512_castsi256_si512(PAIR(i)), PAIR(i + 4), 1), q = _mm512_inserti64x4(_mm512_castsi256_si512(PAIR(i + 8)), last, 1); r[0][i] = _mm512_shuffle_i32x4(p, q, 0x88); r[1][i] = _mm512_shuffle_i32x4(p, q, 0xdd); }
    ROWS(0, PAIR(12)) ROWS(1, TWICE(z)) ROWS(2, TWICE(a)) ROWS(3, TWICE(b))
    #undef ROWS
    #undef TWICE
    #undef PAIR
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++) {
        u[0] = _mm512_unpacklo_epi32(r[h][0], r[h][1]); u[1] = _mm512_unpackhi_epi32(r[h][0], r[h][1]); u[2] = _mm512_unpacklo_epi32(r[h][2], r[h][3]); u[3] = _mm512_unpackhi_epi32(r[h][2], r[h][3]);
        v[h][0] = _mm512_unpacklo_epi64(u[0], u[2]); v[h][1] = _mm512_unpackhi_epi64(u[0], u[2]); v[h][2] = _mm512_unpacklo_epi64(u[1], u[3]); v[h][3] = _mm512_unpackhi_epi64(u[1], u[3]);
    }
    const uint32_t odd = _mm512_test_epi32_mask((__m512i)to, _mm512_set1_epi32(1)), is0 = _mm512_cmpeq_epi32_mask(v[0][3], (__m512i)cx), is1 = _mm512_cmpeq_epi32_mask(v[1][3], (__m512i)cx);
    const uint32_t less = _mm512_cmplt_epu32_mask(v[1][2], v[0][2]), more = _mm512_cmplt_epu32_mask(v[0][2], v[1][2]);
    const __mmask16 up = (__mmask16)((~odd & ~is0 & (is1 | less)) | (odd & (is1 | (~is0 & ~more))));
    *c1 = (TkU)_mm512_mask_mov_epi32(v[0][0], up, v[1][0]); *c2 = (TkU)_mm512_mask_mov_epi32(v[0][1], up, v[1][1]); *n = (TkU)_mm512_mask_mov_epi32(v[0][2], up, v[1][2]); *chk = (TkU)_mm512_mask_mov_epi32(v[0][3], up, v[1][3]);
    _mm512_store_si512(at, _mm512_mask_add_epi32((__m512i)pair, up, (__m512i)pair, _mm512_set1_epi32(1)));
#elif defined TK_HALF
    const __m256i top = _mm256_set1_epi32((int)0x80000000);
    __m256i got[4][2];
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        __m256i r[2][4], v[2][4];
        #define PAIR(k) _mm256_load_si256((const __m256i *)(t + at[k]))
        #define TWICE(x) _mm256_broadcastsi128_si256(_mm_setr_epi32((int)(x).c1, (int)(x).c2, (int)(x).n, 0))
        #define ROWS(i, last) { const __m256i p = PAIR(8 * f + i), q = last; r[0][i] = _mm256_permute2x128_si256(p, q, 0x20); r[1][i] = _mm256_permute2x128_si256(p, q, 0x31); }
        ROWS(0, PAIR(8 * f + 4)) ROWS(1, f ? TWICE(z) : PAIR(5)) ROWS(2, f ? TWICE(a) : PAIR(6)) ROWS(3, f ? TWICE(b) : PAIR(7))
        #undef ROWS
        #undef TWICE
        #undef PAIR
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++) {
            const __m256i u0 = _mm256_unpacklo_epi32(r[h][0], r[h][1]), u1 = _mm256_unpackhi_epi32(r[h][0], r[h][1]), u2 = _mm256_unpacklo_epi32(r[h][2], r[h][3]), u3 = _mm256_unpackhi_epi32(r[h][2], r[h][3]);
            v[h][0] = _mm256_unpacklo_epi64(u0, u2); v[h][1] = _mm256_unpackhi_epi64(u0, u2); v[h][2] = _mm256_unpacklo_epi64(u1, u3); v[h][3] = _mm256_unpackhi_epi64(u1, u3);
        }
        const __m256i odd = _mm256_cmpeq_epi32(_mm256_and_si256(tk_half(to, f), _mm256_set1_epi32(1)), _mm256_set1_epi32(1)), x = tk_half(cx, f), n0 = _mm256_xor_si256(v[0][2], top), n1 = _mm256_xor_si256(v[1][2], top);
        const __m256i is0 = _mm256_cmpeq_epi32(v[0][3], x), is1 = _mm256_cmpeq_epi32(v[1][3], x), less = _mm256_cmpgt_epi32(n0, n1), more = _mm256_cmpgt_epi32(n1, n0);
        const __m256i up = _mm256_blendv_epi8(_mm256_andnot_si256(is0, _mm256_or_si256(is1, less)), _mm256_or_si256(is1, _mm256_andnot_si256(_mm256_or_si256(is0, more), _mm256_set1_epi32(-1))), odd);
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) got[k][f] = _mm256_blendv_epi8(v[0][k], v[1][k], up);
        _mm256_store_si256((__m256i *)at + f, _mm256_sub_epi32(tk_half(pair, f), up));
    }
    *c1 = tk_two(got[0][0], got[0][1]); *c2 = tk_two(got[1][0], got[1][1]); *n = tk_two(got[2][0], got[2][1]); *chk = tk_two(got[3][0], got[3][1]);
#else
    for (int k = 0; k < 16; k++) {
        TkGuess g = k == 13 ? z : k == 14 ? a : b;
        if (k < TK_T) {
            const TkGuess *const s = t + to[k], *const o = t + (to[k] ^ 1);
            const int other = s->chk != cx[k] && (o->chk == cx[k] || o->n < s->n);
            at[k] = to[k] ^ (uint32_t)other; g = other ? *o : *s;
        }
        (*c1)[k] = g.c1; (*c2)[k] = g.c2; (*n)[k] = g.n; (*chk)[k] = g.chk;
    }
#endif
}
TK_IN void tk_keep(TkGuess *t, const uint32_t *at, TkU c1, TkU c2, TkU n, TkU chk) {
#ifdef TK_SIMD
    const __m512i u0 = _mm512_unpacklo_epi32((__m512i)c1, (__m512i)c2), u1 = _mm512_unpackhi_epi32((__m512i)c1, (__m512i)c2), u2 = _mm512_unpacklo_epi32((__m512i)n, (__m512i)chk), u3 = _mm512_unpackhi_epi32((__m512i)n, (__m512i)chk);
    const __m512i r[4] = {_mm512_unpacklo_epi64(u0, u2), _mm512_unpackhi_epi64(u0, u2), _mm512_unpacklo_epi64(u1, u3), _mm512_unpackhi_epi64(u1, u3)};
    for (int j = 0; j < 4; j++) {
        _mm_store_si128((__m128i *)(t + at[j]), _mm512_castsi512_si128(r[j]));
        if (4 + j < TK_T) _mm_store_si128((__m128i *)(t + at[4 + j]), _mm512_extracti32x4_epi32(r[j], 1));
        if (8 + j < TK_T) _mm_store_si128((__m128i *)(t + at[8 + j]), _mm512_extracti32x4_epi32(r[j], 2));
        if (12 + j < TK_T) _mm_store_si128((__m128i *)(t + at[12 + j]), _mm512_extracti32x4_epi32(r[j], 3));
    }
#elif defined TK_HALF
#pragma GCC unroll 2
    for (int f = 0; f < 2; f++) {
        const __m256i a = tk_half(c1, f), b = tk_half(c2, f), c = tk_half(n, f), d = tk_half(chk, f);
        const __m256i u0 = _mm256_unpacklo_epi32(a, b), u1 = _mm256_unpackhi_epi32(a, b), u2 = _mm256_unpacklo_epi32(c, d), u3 = _mm256_unpackhi_epi32(c, d);
        const __m256i r[4] = {_mm256_unpacklo_epi64(u0, u2), _mm256_unpackhi_epi64(u0, u2), _mm256_unpacklo_epi64(u1, u3), _mm256_unpackhi_epi64(u1, u3)};
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            if (8 * f + j < TK_T) _mm_store_si128((__m128i *)(t + at[8 * f + j]), _mm256_castsi256_si128(r[j]));
            if (8 * f + 4 + j < TK_T) _mm_store_si128((__m128i *)(t + at[8 * f + 4 + j]), _mm256_extracti128_si256(r[j], 1));
        }
    }
#else
    for (int k = 0; k < TK_T; k++) t[at[k]] = (TkGuess){c1[k], c2[k], n[k], chk[k]};
#endif
}

static Tk *tk_new(int64_t n) {
    pthread_once(&tk_once, tk_tables);
    pthread_once(&tk_once2, tk_lanes);
    const int b = ilog2u((uint64_t)n) - 1, tb = b - 3 < 8 ? 8 : b - 3 > TK_TB ? TK_TB : b - 3, gb = b - 3 < 8 ? 8 : b - 3 > TK_GB ? TK_GB : b - 3;
    void *part[4];
    Tk *m = tables_new(4, (const size_t[]){sizeof(Tk), sizeof(TkSlot) * TK_A << tb, sizeof(TkSlot) * TK_A << (tb - 1), sizeof(TkGuess) * TK_T << gb}, part);
    tk_bank_init(&m->text, tb, 0, part[1]); tk_bank_init(&m->digits, tb - 1, 1, part[2]);
    m->gb2 = gb;
    m->t = part[3];
    for (int e = 0; e < 16; e++) for (int j = 0; j < 256; j++) {
#ifdef TK_UNBORN
        m->p[e * 256 + j] = 65536 * (j < 64 ? 0.7f : j < 128 ? 0.4f : j < 192 ? 0.3f : 0.5f);
#else
        m->p[e * 256 + j] = (float)BORN_RIGHT[e][j] * 256.0f + 128.0f;
#endif
    }
    for (int i = 0; i < 1024; i++) m->alike[i] = 32768;
    for (int z = 0; z < 5; z++) for (int i = 0; i < 64; i++) m->quick[z][i] = 65536.0f * ((float)i + 0.5f) / ((float)i + 1.5f);
    for (int z = 0; z < 5; z++) for (int i = 0; i < 256; i++) m->finish[z][i] = z < 4 ? 32768 : 49152;
    for (int z = 0; z < 3; z++) for (int k = 0; k < TK_GUESSES; k++) for (int s = 0; s < 1024; s++) for (int i = 0; i < 16; i++) {
#ifdef TK_UNBORN
        m->g[z][k][s][i] = 3.0f / 16 / 3;
#else
        m->g[z][k][s][i] = (float)BORN_G[k][z ? 50 + z : s < 51 ? s : 50][i] / 512.0f;
#endif
    }
    for (int i = 0; i < TK_A; i++) {
        for (int f = 0; f < 4; f++) m->sm[f][i] = TK_S[i].add >> f & 1 ? ~0u : 0;
        m->s4[i] = TK_S[i].last4; m->s8[i] = TK_S[i].before4; m->sv[i] = TK_S[i].from; m->salt[i] = (uint32_t)(i + 1) * 0x9E3779B1u;
    }
    m->slots = 1 << 12; m->hash = got(calloc(m->slots, 8));
    m->room = 1 << 11; m->word = got(calloc(m->room, sizeof *m->word));
    m->fore = got(aligned_alloc(64, TK_NUMS * sizeof *m->fore));      // 21 MB, but the system only gives what is written to
    return m;
}
static void tk_free(Tk *m) { free(m->hash); free(m->word); free(m->fore); free(m); }
static const double TK_TEN[42] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27, 1e28, 1e29, 1e30, 1e31, 1e32, 1e33, 1e34, 1e35, 1e36, 1e37, 1e38, 1e39, 1e40, 1e41};
// ---- by how much a number differs from the one above it
// Measured values have only so many steps: a position every two seconds, as a float with 6 decimals, changes by 31, 38, 30 or 15 in the last place, and seldom by anything else. Digit by
// digit that is learned again for each last digit. So each place keeps the last 15 steps that were new to it, and how often each came after which. They say how likely each digit is.
static int64_t tk_whole(const uint8_t *p, int len, int *points) {       // the digits of a number as one, or -1 if there are too many. In a damaged file they may be any bytes, so it is counted without a sign
    uint64_t v = 0;
    int k = 0;
    if (len > 18) return -1;
    for (; k < len && p[k] != '.'; k++) v = v * 10 + (uint64_t)(p[k] - '0');
    *points = k < len ? len - 1 - k : 0;
    for (k++; k < len; k++) v = v * 10 + (uint64_t)(p[k] - '0');
    return (int64_t)v;
}
enum { TK_PLACES = 18 };
typedef uint8_t TkB16 __attribute__((vector_size(16)));
// The numbers that may come: how likely each is, which are left (255), and their digits from the last on. all: how likely those that are left are together; none: that it's none of them
typedef struct { uint32_t count[16]; TkB16 left, digit[TK_PLACES]; uint32_t all, none; int on; } TkMay;
TK_IN int tk_none(TkB16 a) { uint64_t w[2]; memcpy(w, &a, 16); return !(w[0] | w[1]); }
// For a number of so many digits. False if it can't be one of them.
TK_IN int tk_may(const TkSteps *s, TkMay *y, int digits) {
    if (s->n < 2 || digits > TK_PLACES) return 0;
    const uint8_t *const o = s->often[s->was], *const all = s->often[16];
    uint32_t low[16] = {0}, high[16] = {0};
    uint8_t left[16] = {0};
    const int64_t over = (int64_t)TK_TEN[digits];
    y->all = 0;
    for (int k = 0; k < s->n - 1; k++) {
        const int64_t v = (int64_t)((uint64_t)s->last + (uint64_t)s->by[k]);
        const uint32_t count = o[k] * TK_STEPAFTER + all[k];
        if (v < 0 || v >= over || !count) continue;
        low[k] = (uint32_t)(v % 1000000000); high[k] = (uint32_t)(v / 1000000000);
        left[k] = 255; y->count[k] = count; y->all += count;
    }
    for (int i = 0; i < digits; i++) {
        uint32_t *const x = i < 9 ? low : high;
        uint8_t d[16];
        for (int k = 0; k < 16; k++) { const uint32_t q = x[k] / 10; d[k] = (uint8_t)(x[k] - q * 10); x[k] = q; }
        memcpy(&y->digit[i], d, 16);
    }
    memcpy(&y->left, left, 16);
    y->none = o[15] * TK_STEPAFTER + all[15] + 8;
    return y->all != 0;
}
// How likely each digit is at this place, going by those that are left.
TK_IN void tk_may_digit(const TkMay *y, int place, TkF *p) {
    uint32_t sum[16] __attribute__((aligned(64))) = {0}, left = 0;
    const TkB16 at = y->digit[place];
    { uint64_t w[2]; memcpy(w, &y->left, 16); left = w[0] ? (uint32_t)__builtin_ctzll(w[0]) >> 3 : 8 + ((uint32_t)__builtin_ctzll(w[1]) >> 3); }
    const uint8_t first = at[left];
    if (tk_none((TkB16)(at != (TkB16){} + first) & y->left)) sum[first] = y->all * 16;       // as with most digits in front
    else for (int k = (int)left; k < 15; k++) sum[at[k]] += (y->left[k] ? y->count[k] : 0) * 16;
    const uint32_t each = y->none * 16 / 10 + 1;
    const float by = 32768.0f / (float)(y->all * 16 + 10 * each + 6);
    static const uint32_t DIGITS[16] __attribute__((aligned(64))) = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    TkU a, is;
    memcpy(&a, sum, 64); memcpy(&is, DIGITS, 64);
    *p = __builtin_convertvector((TkI)(a + is * (each - 1) + 1), TkF) * by;
}
TK_IN void tk_may_came(TkMay *y, int place, int digit) {
    const TkB16 out = (TkB16)(y->digit[place] != (TkB16){} + (uint8_t)digit) & y->left;
    if (tk_none(out)) return;
    y->left &= ~out;
    y->all = 0;
    for (int k = 0; k < 15; k++) y->all += y->left[k] ? y->count[k] : 0;
    y->on = y->all != 0;
}
// The number at p came, and a context knew it, or not.
TK_IN void tk_stepped(TkSteps *s, const uint8_t *p, int len, int known) {
    int points = 0, k = 15;
    const int64_t v = tk_whole(p, len, &points);
    if (v >= 0 && s->n && points == s->points) {
        const int64_t by = v - s->last;
        for (k = 0; k < 15 && !(k < s->n - 1 && s->by[k] == by); k++) {}
        if (!known) for (int f = 0; f < 2; f++) { uint8_t *const o = s->often[f ? 16 : s->was]; if (++o[k] == 255) for (int i = 0; i < 16; i++) o[i] >>= 1; }
        if (k == 15) {
            const int to = s->n - 1 < 15 ? s->n++ - 1 : s->turn++ % 15;
            s->by[to] = by;
            for (int f = 0; f < 17; f++) s->often[f][to] = f == 16;
        }
    }
    s->was = (uint32_t)k;
    if (v < 0) { s->n = 0; return; }
    if (!s->n) { s->n = 1; s->weight = TK_STEPBORN; }
    s->last = v; s->points = points;
}
TK_IN FcPlace *tk_place(Tk *m, uint32_t slot) {
    if (__builtin_expect(!m->which[slot], 0)) {
        memset(&m->fore[m->places], 0, sizeof *m->fore);
        m->which[slot] = (uint16_t)++m->places;
    }
    return &m->fore[m->which[slot] - 1];
}

// The byte that parts the fields: the one that comes about equally often in every line.
static int tk_separator(const uint8_t *in, int64_t n) {
    static const int64_t MOST = 1 << 18;
    if (n > MOST) n = MOST;
    double s1[256] = {0}, s2[256] = {0}, lines = 0, best = 1e9;
    int32_t now[256] = {0};
    int sep = ',';
    for (int64_t i = 0; i < n; i++) {
        now[in[i]]++;
        if (in[i] != '\n') continue;
        lines++;
        for (int b = 0; b < 128; b++) if (now[b]) { s1[b] += now[b]; s2[b] += (double)now[b] * now[b]; }
        memset(now, 0, sizeof now);
    }
    if (lines < 8) return sep;
    for (int b = 0; b < 128; b++) {
        if (tk_class(b) || b == '\n' || s1[b] < lines) continue;
        const double mean = s1[b] / lines, var = s2[b] / lines - mean * mean, score = sqrt(var > 0 ? var : 0) / mean - 0.02 * log2(mean + 1);
        if (score < best) { best = score; sep = b; }
    }
    return sep;
}

TK_IN int tk_log(double v) { uint64_t b; memcpy(&b, &v, 8); return (int)(b >> 50) - (1023 << 2); }   // 4 log2(v), roughly, for v > 0
// Where the expected number lies, seen from the digit that comes next: in quarters of that digit's worth.
TK_IN int tk_where_in(double left, double per) { const double t = (left * per + 1.0) * 4.0; return t < 0 ? 0 : t > 47 ? 47 : (int)t; }
TK_IN int tk_doubt(double error, double per) { const int l = (tk_log(error * per + 1e-9) >> 2) + 5; return l < 0 ? 0 : l > 14 ? 14 : l; }

// A float of 32 bits is often written with 12 to 17 digits, and the first 9 of them settle it: the others follow.
// Given the n digits so far, of which `whole` stand before the point, writes the digits after the point to `out`, or returns 0.
static int tk_float(const uint8_t *digit, int n, int whole, uint8_t *out) {
    static const uint64_t TEN[20] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000, 100000000000000, 1000000000000000,
                                     10000000000000000, 100000000000000000, 1000000000000000000, 10000000000000000000u};
    uint64_t v = 0;
    int first = 0;
    while (first < n && digit[first] == '0') first++;
    if (n - first > 17 || n - whole > 20 || first == n) return 0;
    for (int i = first; i < n; i++) v = v * 10 + digit[i] - '0';
    const float f = (float)((double)(v * 100 + 49) / TK_TEN[n - whole + 2]);   // in the middle of what may follow
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const uint32_t m = (bits & 0x7fffff) | 0x800000;
    const int e = (int)(bits >> 23) - 150, down = e < 0 ? -e : 0, up = e > 0 ? e : 0;   // f = m 2^e
    int k = 16 - (whole - first - 1);
    if (e < -40 || e > 33 || k < 0 || k > 21) return 0;
    #define SCALED(k) ((unsigned __int128)m * ((unsigned __int128)TEN[(k) > 19 ? 19 : (k)] * TEN[(k) > 19 ? (k) - 19 : 0]) << up)
    unsigned __int128 x = SCALED(k);                       // f 10^k, times 2^down: 17 digits before the point
    if ((uint64_t)(x >> down) >= TEN[17]) { if (!k--) return 0; x = SCALED(k); }
    else if ((uint64_t)(x >> down) < TEN[16]) { if (++k > 21) return 0; x = SCALED(k); }
    #undef SCALED
    const uint64_t q = (uint64_t)(x >> down);
    const unsigned __int128 half = (unsigned __int128)TEN[k > 19 ? 19 : k] * TEN[k > 19 ? k - 19 : 0] << up >> 30;   // of the distance to the next double
    uint64_t best = 0;
    int d = 17;
    for (int j = 0; j <= 8; j++) {                         // the fewest digits that give the same double
        const uint64_t ten = TEN[j], c = q / ten, r = q - c * ten;
        const unsigned __int128 rest = ((unsigned __int128)r << down) | (x & (((unsigned __int128)1 << down) - 1)), middle = (unsigned __int128)ten << down;   // the rest and the middle, twice over
        const uint64_t c2 = c + (rest * 2 > middle || (rest * 2 == middle && (c & 1)));
        const unsigned __int128 y = (unsigned __int128)c2 * ten << down, off = y > x ? y - x : x - y;
        if (j && off > (m == 0x800000 && y < x ? half >> 1 : half)) break;
        best = c2; d = 17 - j;
    }

    int point = 17 - k;                                    // digits before the point
    if (best >= TEN[d]) { best /= 10; point++; }
    while (d > 0 && best % 10 == 0) { best /= 10; d--; }
    if (point < -3 || point >= d || point > 17) return 0;
    const int len = d - point;
    for (int i = len - 1; i >= 0; i--) { out[i] = (uint8_t)('0' + best % 10); best /= 10; }
    for (int i = whole; i < n; i++) if (i - whole >= len || out[i - whole] != digit[i]) return 0;
    return len;
}

TK_IN TkU8 tk_all8(uint32_t v) { return (TkU8){} + v; }

// Codes the n bytes of b, or decodes them into it. Returns what that takes: a number for each token and each field, the words, and their hashes, once more by half for when these move.
// Restoring gives up before it takes more than `most`.
TK_IN int64_t tk_run(Coder *coder, uint8_t *b, int64_t n, int64_t most_, int sep, const int dec) {
    Tk *m = tk_new(n);
    m->most = most_;
    Coder local = *coder, *const c = &local;
    local.dec = dec;
    uint32_t *id = got(malloc(sizeof *id * (size_t)(n + 1)));   // the tokens
    const int seen_bits = ilog2u((uint64_t)n) < 12 ? 10 : ilog2u((uint64_t)n) > 20 ? 18 : ilog2u((uint64_t)n) - 2;
    uint32_t *seen = got(calloc((size_t)1 << seen_bits, 4));
    int64_t i = 0, line = 0, prevend = 0, q = -1, mp = -1;
    uint32_t np[4] = {0}, first = 0, pfirst = 0, field = 0, infield = 0, nnum = 0, mhist = 0, qhist = 0;
    int mlen = 0, eqline = 0;
    TkU past = {0};                                        // lane k: the last k + 1 tokens as one hash
    Relate rel = {0};                                      // which token each field began with
    uint32_t *fields = NULL;
    {
        int end = 0, way = dec ? 0 : rl_choose(b, n, &end);
        if (code(c, way > 0, 1024)) {
            end = code(c, end == '\n', 3072) ? '\n' : '}';
            way--;
            int w = 0;
            for (int k = 2; k >= 0; k--) w = w << 1 | code(c, way >> k & 1, 2048);
            rl_new(&rel, n, end, rl_way(w));
            fields = got(malloc(sizeof *fields * (size_t)(n + 1)));
            fields[0] = 0;
        }
    }
    int64_t rowline = -1;
    FcRow row = {0};
    #define T(k) (i >= (k) ? id[i - (k)] : 0)
    for (int64_t at = 0; at < n; i++) {
        if (coder_over(c)) break;
        const int most = n - at < TK_LONG ? (int)(n - at) : TK_LONG;
        int len = 0, cls = 0;
        uint32_t me = 0;
        if (!dec) {
            const int b0 = b[at];
            cls = tk_class(b0); len = 1;
            if (cls) while (len < most && tk_class(b[at + len]) == cls) len++;
            if (cls == 2 && len + 1 < most && b[at + len] == '.' && tk_class(b[at + len + 1]) == 2) { len += 2; while (len < most && tk_class(b[at + len]) == 2) len++; }
            if (!cls) while (len < most && b[at + len - 1] != '\n' && !tk_class(b[at + len])) len++;
            me = tk_word(m, b, b + at, len, sep);
        }
        const uint32_t col = field << 4 | (infield < 15 ? infield : 15), cc = tk_h(col, 77) % TK_COLS, above = m->col[cc].above;
        const uint32_t qv = q >= 0 && q < prevend ? id[q] : 0, qn = q >= 0 && q + 1 < prevend ? id[q + 1] : 0, mv = mp >= 0 ? id[mp] : 0;
        const uint32_t t1 = T(1), t2 = T(2), t3 = T(3);
        const uint32_t back = m->col[cc].back && m->col[cc].back <= i ? id[i - m->col[cc].back] : 0;
        uint32_t kin = 0;                                  // what the relations between columns say
        if (rel.on && rel.ptr >= 0) { const int64_t k = (int64_t)fields[rel.who] + (i - fields[rel.cnt]); kin = k < i ? id[k] : 0; }
        // ---- what is all but certain costs one decision, and the contexts aren't asked
        const uint32_t two_ = tk_h(t1, t2) >> (32 - TK_SB), run1 = m->colrun[cc] > 63 ? 63 : m->colrun[cc], run2 = m->sure[two_].run > 63 ? 63 : m->sure[two_].run, sure2 = m->sure[two_].word;
        uint32_t bad = 0;
        int hit = 0;
        {
            float *const p1 = &m->quick[0][run1], *const p2 = &m->quick[1][run2];
            const float q1 = above ? *p1 : 0, q2 = sure2 ? *p2 : 0, top = q1 > q2 ? q1 : q2;
            const uint32_t who = q1 > q2 ? above : sure2;
            if (top > TK_QUICK * 65536 && m->word[who].len <= most) {
                QCOUNT(0);
                if (tk_code(c, who == me, top > 65500 ? 65500u : (uint32_t)top)) { me = who; hit = 2; QCOUNT(1); } else bad = who;
            }
        }
        // ---- the guess
        uint32_t slot[16] __attribute__((aligned(64)));
        TkU c1, c2, g, cx;
        uint32_t cand[TK_GUESSES];
        int nk = 0;
        if (!hit) {
        {
            const TkU f = {0, t1, t2, t3, col, above, first, pfirst, np[0], np[1], np[2], qv, mv, qn};
            cx = tk_move(f, TK_FROM[0]) * 0x9E3779B1u + tk_move(f, TK_FROM[1]) * 0x85EBCA6Bu + tk_move(f, TK_FROM[2]) * 0xC2B2AE35u;
            cx = tk_mix16((cx ^ cx >> 16) * 0x165667B1u + (tk_move(past, TK_FROM[3]) & (TkU)TK_LASTS) + TK_SALT);
            TkU chk;
            // each context's slot, or its neighbour, if that is the one, or was right less often
            tk_recall(m->t, cx, m->gb2, kin ? (TkGuess){kin, back != kin ? back : 0, (uint32_t)rel.conf << 2 | (uint32_t)(rel.hit > 3 ? 3 : rel.hit)} : (TkGuess){back, 0, m->col[cc].right << 2 | (m->col[cc].was & 3)}, (TkGuess){mv, 0, (uint32_t)(mlen > 15 ? 15 : mlen) << 2 | (mhist & 3)}, (TkGuess){qv, 0, (uint32_t)(eqline > 15 ? 15 : eqline) << 2 | (qhist & 3)}, slot, &c1, &c2, &g, &chk);
            const TkU ok = (TkU)(tk_same(chk, cx) | ~TK_KEPT);
            c1 &= ok; c2 &= ok; g &= ok;
            if (bad) { c1 &= (TkU)tk_other(c1, tk_all(bad)); c2 &= (TkU)tk_other(c2, tk_all(bad)); }
        }
        const TkU lane = TK_LANE + g;
        { TkF v1 = tk_where(tk_other(c1, tk_all(0)), tk_stretch(tk_gather(m->p, lane)) + 3.0f), v2 = tk_where(tk_other(c2, tk_all(0)), tk_stretch(tk_gather(m->p, lane + 64)) + 3.0f);
          // the tokens with the most votes
          uint32_t first_ = 0, second = 0;
          if (c1[0] && tk_count(tk_same(c1, tk_all(c1[0]))) == 16) {     // all agree
              first_ = c1[0];
              const TkI is2 = tk_other(c2, tk_all(0)) & tk_other(c2, tk_all(first_));
              if (!is2[0] || tk_count(tk_same(c2, tk_all(c2[0]))) != 16) goto count;
              second = c2[0];
          } else count: {
              uint32_t a[32] __attribute__((aligned(64)));
              memcpy(a, &c1, 64); memcpy(a + 16, &c2, 64);
              uint32_t left = tk_bits(tk_other(c1, tk_all(0))) | tk_bits(tk_other(c2, tk_all(0))) << 16;
              float high = first_ ? 1e9f : -1e9f, next = -1e9f;
              if (first_) left &= ~(0xffffu | tk_bits(tk_same(c2, tk_all(first_))) << 16);
              while (left) {                              // each token once
                  const uint32_t who = a[__builtin_ctz(left)];
                  const TkI i1 = tk_same(c1, tk_all(who)), i2 = tk_same(c2, tk_all(who));
                  left &= ~(tk_bits(i1) | tk_bits(i2) << 16);
                  const float v = tk_sum(tk_where(i1, v1) + tk_where(i2, v2));
                  const int top = v > high, mid = v > next;
                  second = top ? first_ : mid ? who : second; next = top ? high : mid ? v : next;
                  first_ = top ? who : first_; high = top ? v : high;
              }
          }
          for (int k = 0; k < TK_GUESSES && !hit; k++) {
            const uint32_t best = k ? second : first_;
            if (!best) break;
            cand[nk++] = best;
            const TkWord *w = &m->word[best];
            if (w->len > most) break;                     // it doesn't fit before the end
            const TkI is1 = tk_same(c1, tk_all(best)), is2 = tk_same(c2, tk_all(best)), none = tk_same(c1, tk_all(0));
            const TkU sx = TK_LANE + tk_pick(none, tk_all(192), g + (TkU)((((~is1) & 1) << 6) + ((~is1 & ~is2 & 1) << 6)));
            const TkF p = tk_gather(m->p, sx), 
                x = tk_stretch(p);
            const int s0 = w->cls * 17 + tk_count(is1), s1 = cc % 1024, s2 = t1 % 1024;
            TkF *w0 = (TkF *)m->g[0][k][s0], *w1 = (TkF *)m->g[1][k][s1], *w2 = (TkF *)m->g[2][k][s2];
            float e;
            hit = tk_decide(c, m->smooth[k][tk_h(best, col) % TK_SMOOTH], tk_sum(((w0[0] + w1[0]) + w2[0]) * x), 0.03f, best == me, &e, NULL);
            e *= TK_HL / 3;
            const TkF u = x * tk_allf(e);
            w0[0] += u; w1[0] += u; w2[0] += u;
            tk_scatter(m->p, sx, p + (tk_allf(hit ? 65529.0f : 7.0f) - p) * (1.0f / TK_FIXED));
            if (hit) me = best;
#ifdef TK_TRAIN
            for (int e = 0; e < 16; e++) TK_LEARNED.p[sx[e]][hit]++;
            TK_LEARNED.gused[0][k][s0]++; TK_LEARNED.gused[1][k][s1]++; TK_LEARNED.gused[2][k][s2]++;
#endif
          } }
        }
        // ---- what no context knew is spelled
        const uint32_t ab = qv ? qv : above;
        const TkWord up = ab ? m->word[ab] : (TkWord){0}, no = nk ? m->word[cand[0]] : (TkWord){0};
        const uint8_t *upp = b + up.off, *nop = b + no.off;
        TkU8 tv = {0};
        uint32_t h = 0;
        int eq = 1, ceq = 1;
        uint32_t *starts = NULL, tried[4], ntried = 0;
        #define LETTER(j) do {                                                                                                     \
            const int up_ = (j) < up.len ? upp[j] : 0, no_ = (j) < no.len ? nop[j] : 0;                                            \
            uint64_t w_ = 0;                                                                                                       \
            if (at + (j) >= 8) { memcpy(&w_, b + at + (j) - 8, 8); w_ = __builtin_bswap64(w_); }                                    \
            else for (int64_t k_ = 0; k_ < at + (j); k_++) w_ = w_ << 8 | b[k_];                                                   \
            ctx = tv + (tk_all8(h * 0x9E3779B1u) & m->sm[0]) + (tk_all8((uint32_t)(up_ | eq << 8 | ((j) < up.len) << 9) * 0x85EBCA6Bu) & m->sm[1]) \
                + (tk_all8((uint32_t)(no_ | ceq << 8 | ((j) < no.len) << 9) * 0xC2B2AE35u) & m->sm[2]) + (tk_all8((uint32_t)(j) * 0x27D4EB2Fu) & m->sm[3]) \
                + (m->s4 & (uint32_t)w_) * 0x165667B1u + (m->s8 & (uint32_t)(w_ >> 32)) * 0x9E3779B1u;                                \
            ctx = tk_mix(ctx);                                                                                                     \
        } while (0)
        TkU8 ctx;
        int top = 0;
        if (!hit) {
            const uint32_t o2 = tk_h(t1, t2), o3 = tk_h(o2, t3), o4 = tk_h(o3, T(4));
            const uint32_t val[V_S] = {0, t1, col, o2, above, np[0], tk_h(np[0], np[1]), o3, t2, tk_h(first, col), tk_h(col, np[0]), tk_h(col, above), tk_h(pfirst, col), tk_h(t1, np[1]), t3, mv, qn, tk_h3(np[0], np[1], col), o4, tk_h(t2, t3), tk_h(np[1], col), np[1], tk_h(np[2], col)};
            { uint32_t v[TK_A] __attribute__((aligned(32))); for (int k = 0; k < TK_A; k++) v[k] = val[m->sv[k]]; memcpy(&tv, v, 32); }
            tv = tv * 0x2545F491u + m->salt;
            LETTER(0);
            // the first: 3 for a number, and else the 4 bits on top, none of which are 3 but for a few marks
            const int b1 = dec ? 0 : b[at];
            float *const p = &m->quick[2][m->numrun[cc] > 63 ? 63 : m->numrun[cc]];
            if (*p > TK_FORM1 * 65536 && tk_code(c, cls == 2, *p > 65500 ? 65500u : (uint32_t)*p)) cls = 2;
            else {
                top = tk_symbol(&m->text, c, ctx, cls == 2 ? 15 : (b1 >> 4) == 15 ? 14 : b1 >> 4, nk ? no.cls : 3, 1024 + cc % 1024);
                if (dec) cls = top == 15 ? 2 : 0;
            }
            *p += ((cls == 2 ? 65536.0f : 0.0f) - *p) * 0.01f;
            m->numrun[cc] = cls == 2 ? m->numrun[cc] + 1 : 0;
        } else if (dec) { const TkWord w = m->word[me]; memcpy(b + at, b + w.off, w.len); len = w.len; cls = w.cls; }
        if (cls == 2) {
            // ---- a number: where it is, what is expected there
            const int neg = at > 0 && b[at - 1] == '-' && (m->word[t1].len > 1 || i < 2 || m->word[t2].cls != 2);
            const uint32_t slot = tk_h3(field, nnum++, 1) % TK_NUMS;
            TkNum *N = &m->num[slot];
            const double sg = neg ? -1 : 1;
            FcPlace *const at_ = tk_place(m, slot);
            FcSaid said = {0};
            if (line != rowline) { rowline = line; memset(&row, 0, sizeof row); }
            if (!hit) fc_say(at_, &row, &said);
            const double mu0 = said.say[said.best], mu1 = said.say[said.next];
            const float e0 = at_->err[said.best], e1 = at_->err[said.next];
            TkSteps *const S = &at_->steps;
            TkMay may;
            may.on = 0;
            if (!hit) {
                // ---- the digits before the point, then those after it; first how many
                int part[2] = {0};
                if (!dec) { while (part[0] < len && b[at + part[0]] != '.') part[0]++; part[1] = part[0] < len ? len - 1 - part[0] : 0; }
                const int upw = up.cls == 2 ? up.more : 0, now = no.cls == 2 ? no.more : 0, upf = up.cls == 2 && up.len > upw ? up.len - 1 - upw : 0, nof = no.cls == 2 && no.len > now ? no.len - 1 - now : 0;
                const int l0 = tk_log(fabs(mu0) + 1), g0 = tk_doubt(e0, 1 / (fabs(mu0) + 1));
                double P = 0;
                uint8_t digit[TK_LONG + 1], told[40];
                int ntold = 0, rest = 0, big = 0, nd = 0;               // big: the digits since the first that isn't 0
                uint32_t all = 0, *began = NULL;
                for (int f = 0; f < 2; f++) {
                    const uint32_t sl = slot << 1 | (uint32_t)f;
                    const uint8_t *upq = upp + (f ? upw + 1 : 0), *noq = nop + (f ? now + 1 : 0);
                    if (f && part[0] > 1) {               // is it the last number that began like this?
                        began = &m->began[all % TK_NUMS];
                        const TkWord w = m->word[*began];
                        if (*began && w.more == part[0] && w.len <= most && !(nk && *began == cand[0]) && !(nk > 1 && *began == cand[nk - 1]) && !memcmp(b + w.off, b + at, (size_t)part[0])) {
                            const uint32_t g = (N->same & 31) << 5 | (uint32_t)(part[0] > 7 ? 7 : part[0]) << 2 | (uint32_t)(w.len > part[0]) << 1 | (w.len - part[0] - 1 == N->points);
                            float *const p = &m->alike[g], e, d = tk_stretch((TkF){} + *p)[0];
                            const int is = tk_decide(c, m->alikes[slot % 64], d, 0.05f, *began == me, &e, NULL);
                            *p += ((is ? 65000.0f : 536.0f) - *p) * 0.06f;
                            N->same = N->same << 1 | (uint32_t)is;
                            if (is) { if (dec) memcpy(b + at, b + w.off, w.len); part[1] = w.len > part[0] ? w.len - part[0] - 1 : 0; break; }
                        }
                    }
                    const int usual = f ? N->points : N->before;
                    float *const form = &m->quick[3 + f][N->form[f] > 63 ? 63 : N->form[f]];
                    if (*form > TK_FORM2 * 65536 && (f || usual) && usual + (f ? part[0] + 1 : 0) <= most && tk_code(c, part[f] == usual, *form > 65500 ? 65500u : (uint32_t)*form)) {
                        part[f] = usual;
                        if (f && usual && dec) b[at + part[0]] = '.';
                    } else {
                        const uint32_t x0 = f ? (uint32_t)part[0] : (uint32_t)l0, x1 = f ? (uint32_t)upf : (uint32_t)upw, x2 = f ? (uint32_t)nof : (uint32_t)now;
                        const uint32_t v[TK_A] = {tk_h(sl, x1), f ? tk_h3(sl, (uint32_t)N->points, 9) : tk_h(x0, (uint32_t)g0), tk_h3(sl, x0, 1), sl, tk_h3(x1, x2, (uint32_t)f), tk_h3(sl, t1, t2), tk_h3(sl, np[0], 2), tk_h3(slot, m->word[t2].len, (uint32_t)f + 3)};
                        memcpy(&tv, v, 32);
                        ctx = tk_mix(tv * 0x2545F491u + m->salt + 0x51ED270Bu);
                        int left = dec ? 0 : part[f] - !f, sum = 0;
                        for (int k = 0; k < 3; k++) {
                            const int d = tk_symbol(&m->digits, c, ctx, left > 15 ? 15 : left, 1024 + (k ? 2 : f), 1024 + (int)(sl % 1024));
                            sum += d; left -= d;
                            if (d < 15) break;
                            ctx = tk_mix(ctx + 0x1000193u);
                        }
                        const int room = most - (f ? part[0] + 1 : 0);   // what is damaged may ask for more than there is
                        part[f] = f ? (sum > room ? room : sum) : (sum + 1 > room ? room : sum + 1);
                        if (part[f] < 0) part[f] = 0;
                        if (f && part[1] && dec) b[at + part[0]] = '.';
                    }
                    if (!f) may.on = tk_may(S, &may, part[0] + S->points);
                    if (f && part[1] != S->points) may.on = 0;
                    const int n_ = part[f], upn = f ? upf : upw, non = f ? nof : now;
                    const uint8_t *z = b + at + (f ? part[0] + 1 : 0);
                    int same = f ? eq : n_ == upn, csame = f ? ceq : n_ == non;
                    uint32_t hh = (uint32_t)n_;
                    const uint32_t v[TK_A] = {sl, tk_h((uint32_t)(n_ - upn), (uint32_t)f), sl, 1, 15, tk_h(sl, (uint32_t)n_), tk_h3(np[0], sl, 5), 6};
                    memcpy(&tv, v, 32);
                    tv = tv * 0x2545F491u + m->salt;
                    for (int j = 0; j < n_; j++) {
                        const double per = f ? TK_TEN[j + 1] : 1 / TK_TEN[n_ - 1 - j], place = f ? 1 / TK_TEN[j + 1] : TK_TEN[n_ - 1 - j];
                        const int up_ = j < upn ? upq[j] : 0, no_ = j < non ? noq[j] : 0, d0 = tk_doubt(e0, per);
                        const uint32_t q0 = (uint32_t)(tk_where_in(sg * mu0 - P, per) | d0 << 6);
                        const uint32_t a = (uint32_t)(up_ | same << 8) * 0x85EBCA6Bu, jj = (uint32_t)j * 0x27D4EB2Fu, H = hh * 0x9E3779B1u, Q0 = q0 * 0x165667B1u;
                        const uint32_t two = (uint32_t)((j ? z[j - 1] : 0) | (j > 1 ? z[j - 2] : 0) << 8 | (n_ - j) << 16) * 0xFD7046C5u;
                        // what a float of 32 bits would have here, where that has been so before or was never tried
                        if (f && !ntold && big >= 8 && N->no < 4) ntold = tk_float(digit, nd, part[0], told);
                        const int told_ = !ntold ? 10 : j < ntold ? told[j] - '0' : 0, sure = N->yes > 7 ? 7 : N->yes, wrong = N->no > 3 ? 3 : N->no;
                        if (told_ < 10 && !wrong && sure > 2 && !rest) {   // all the digits that remain?
                            int is = !dec, k = j;
                            if (!dec) for (; k < n_ && is; k++) is = z[k] - '0' == (k < ntold ? told[k] - '0' : 0);
                            float *const p = &m->finish[0][0] + 1024 + (N->rest & 255), e;
                            is = tk_decide(c, m->finishes[slot % 256], tk_stretch8((TkF8){} + *p)[0], 0.03f, is, &e, NULL);
                            *p += ((is ? 65400.0f : 136.0f) - *p) * 0.03f;
                            N->rest = N->rest << 1 | (uint32_t)is; rest = 1;
                            if (is) {
                                for (k = j; k < n_; k++) { const int d = k < ntold ? told[k] - '0' : 0; if (dec) b[at + part[0] + 1 + k] = (uint8_t)('0' + d); }
                                N->yes += N->yes < 100;
                                break;
                            }
                        }
                        // that, or else the second forecast
                        const uint32_t F = (uint32_t)(told_ | sure << 4 | wrong << 8 | (big > 11 ? 11 : big) << 12) * 0xB5297A4Du
                            + (told_ == 10 && at_->n >= FC_FROM ? (uint32_t)(tk_where_in(sg * mu1 - P, per) + 1 | tk_doubt(e1, per) << 6) * 0x9E3779B1u : 0);
                        const uint32_t place_ = (sl * 0x9E3779B1u + (uint32_t)(j < 15 ? j : 15) * 0x85EBCA6Bu) >> 19;
                        int k = dec ? 0 : z[j] - '0';
                        if (m->noise[place_].cost > TK_NOISE && told_ == 10 && ++m->noise[place_].n % 16) k = tk_even(c, k);   // now and then it is asked again
                        else {
                            m->digits.spent = 0;
                            ctx = tk_mix(tv + (TkU8){H, a + jj, a + jj, Q0, F, Q0 + jj, all * 0x9E3779B1u, two});
                            TkMore also;
                            also.weight = &S->weight;
                            const int place10 = (f ? 0 : S->points) + n_ - 1 - j, has = may.on;
                            if (has) tk_may_digit(&may, place10, &also.p);
                            k = tk_symbol_with(&m->digits, c, ctx, dec ? 0 : z[j] - '0', (j ? 1 : 0) + 2 * (same && j < upn) + (sure > 2 && told_ < 10 && !wrong ? 60 : 4 * d0), (int)(sl % 1024), has ? &also : NULL);
                            m->noise[place_].cost += (m->digits.spent - m->noise[place_].cost) * 0.05f;
                        }
                        const int d = k > 9 ? 9 : k;
                        if (may.on) tk_may_came(&may, (f ? 0 : S->points) + n_ - 1 - j, d);
                        if (dec) b[at + (f ? part[0] + 1 : 0) + j] = (uint8_t)('0' + d);
                        P += d * place;
                        digit[nd++] = (uint8_t)('0' + d); big += big || d;
                        if (told_ < 10 && told_ != d) ntold = 0;       // from 8 digits it is a guess, from 9 it is settled
                        if (told_ < 10 && big > 9) { if (told_ == d) { N->yes += N->yes < 100; if (N->yes > 20) N->no = 0; } else if (big < 15) { N->no++; N->yes /= 4; } }   // the last digits of a double are rounded in more than one way
                        same &= '0' + d == up_; csame &= '0' + d == no_;
                        hh = tk_h(hh, (uint32_t)d + 1); all = tk_h(all, (uint32_t)d + 1);
                    }
                    eq = same; ceq = csame;
                }
                len = part[0] + (part[1] ? 1 + part[1] : 0);
            }
            tk_stepped(S, b + at, len, hit);
            // ---- what it was
            double v = 0;
            uint32_t begin = 0;
            int points = 0;
            for (int j = 0; j < len; j++) { if (b[at + j] == '.') points = len - 1 - j; else if (!points) begin = tk_h(begin, b[at + j] - '0' + 1u); if (b[at + j] == '.') continue; if (j < 19) v = v * 10 + (b[at + j] - '0'); else if (!points) v *= 10; }
            { const int cut = len > 19 && points ? (points > len - 19 ? len - 19 : points) : 0; v = v / TK_TEN[points - cut] * sg; }
            if (hit) fc_passed(at_, &row, v); else fc_seen(at_, &row, &said, v);
            { const int before = points ? len - 1 - points : len, is0 = before == N->before, is1 = points == N->points;
              float *const p0 = &m->quick[3][N->form[0] > 63 ? 63 : N->form[0]], *const p1 = &m->quick[4][N->form[1] > 63 ? 63 : N->form[1]];
              *p0 += ((is0 ? 65536.0f : 0.0f) - *p0) * 0.01f; *p1 += ((is1 ? 65536.0f : 0.0f) - *p1) * 0.01f;
              N->form[0] = is0 ? N->form[0] + 1 : 0; N->form[1] = is1 ? N->form[1] + 1 : 0;
              N->before = before; N->points = points; }
            starts = &m->began[begin % TK_NUMS];
        } else if (!hit) {
            uint32_t last = 0;
            for (int j = 0;; j++) {
                if (cls == 1 && j < most && j < 7 && (0x5c >> j & 1)) {   // after 2, 3, 4 and 6 letters: is it the last word that began like this?
                    const uint32_t k = tk_h(h, 11) % TK_STARTS, who = m->start[k].word;
                    tried[ntried++] = k;
                    const TkWord w = m->word[who];
                    if (who && who != last && w.len >= j && w.len <= most && !(nk && who == cand[0]) && !(nk > 1 && who == cand[nk - 1]) && !memcmp(b + w.off, b + at, (size_t)j)) {
                        float *const p = &m->finish[ntried - 1][m->start[k].is & 255], e;
                        if (*p > TK_ASK) {
                            const int is = tk_decide(c, m->finishes[t1 % 256], tk_stretch8((TkF8){} + *p)[0], 0.03f, who == me, &e, NULL);
                            last = who;
                            if (is) { if (dec) memcpy(b + at, b + w.off, w.len); len = w.len; break; }
                        }
                    }
                }
                const int up_ = j < up.len ? upp[j] : 0, no_ = j < no.len ? nop[j] : 0, byte = dec ? 0 : b[at + j], know = eq && j < up.len;
                int hi = top;
                if (j) {
                    // an end takes the place of a value that a token of this kind doesn't have there: 0 in letters, and else 15
                    if (j == most) { if (dec) len = j; break; }
                    LETTER(j);
                    const int end = cls == 1 ? 0 : 15;
                    hi = tk_symbol(&m->text, c, ctx, j == len ? end : byte >> 4, 16 + ((up.len == j) << 3 | (j < 7 ? j : 7)) + 16 * cls, (know ? up_ >> 4 : up.len == j && eq ? 16 : 17) + 32 * cls);
                    if (hi == end) { len = j; break; }
                } else if (hi == 14) hi += tk_code(c, byte >> 4 == 15, 32768);
                const int lo = tk_symbol(&m->text, c, tk_mix(ctx + (uint32_t)(hi + 1) * 0xC2B2AE35u), byte & 15, 128 + (j ? 16 : 0) + hi, know && up_ >> 4 == hi ? 256 + (up_ & 15) : 272 + hi);
                const int v = hi << 4 | lo;
                if (dec) { b[at + j] = (uint8_t)v; if (!j) cls = tk_class(v) == 1; }
                eq &= v == up_; ceq &= v == no_;
                h = tk_h(h, (uint32_t)v + 1);
                if (v == '\n') { len = j + 1; break; }
            }
        }
        if (dec && !hit) me = tk_word(m, b, b + at, len, sep);
        id[i] = me;
        if (starts) *starts = me;
        for (uint32_t k = 0; k < ntried; k++) {
            const int is = m->start[tried[k]].word == me;
            float *const p = &m->finish[k][m->start[tried[k]].is & 255];
            *p += ((is ? 65000.0f : 536.0f) - *p) * 0.02f;
            m->start[tried[k]].is = m->start[tried[k]].is << 1 | (uint32_t)is; m->start[tried[k]].word = me;
        }
        const TkWord w = m->word[me];
        if (above) { const int ok = above == me; float *const p = &m->quick[0][run1]; *p += ((ok ? 65536.0f : 0.0f) - *p) * 0.01f; m->colrun[cc] = ok ? m->colrun[cc] + 1 : m->colrun[cc] >> TK_FALL; }
        { const int ok = sure2 == me; if (sure2) { float *const p = &m->quick[1][run2]; *p += ((ok ? 65536.0f : 0.0f) - *p) * 0.01f; } if (ok) m->sure[two_].run++; else { m->sure[two_].word = me; m->sure[two_].run >>= TK_FALL; } }
        // ---- the contexts learn
        if (hit != 2) { const TkI is1 = tk_same(c1, tk_all(me)), stay = tk_over(g, tk_all(7)) & tk_other(c1, tk_all(0)) & tk_other(c2, tk_all(me)), n1 = (TkI)(g >> 2);
          const TkU last = (g << 1) & 2, keep = (TkU)(is1 | stay);
          const TkU n2 = tk_pick(is1, (TkU)(n1 - tk_over(tk_all(15), (TkU)n1)), tk_pick(stay, (TkU)(n1 >> 1), tk_all(1)));
          const TkU new1 = tk_pick((TkI)keep, c1, tk_all(me)), new2 = tk_pick(is1, c2, tk_pick(stay, tk_all(me), c1)), new3 = n2 << 2 | last | (TkU)(is1 & 1);
          tk_keep(m->t, slot, new1, new2, new3, cx); }
        past = tk_move(past, (TkI)TK_TURN) * 0x2545F491u;
        past = (past & (TkU)tk_other(TK_LANE, tk_all(0))) + me; past = (past ^ past >> 15) * 0x85EBCA6Bu;
        m->word[me].last = (uint32_t)(i + 1);
        if (mp >= 0) { const int ok = mv == me; mhist = mhist << 1 | (uint32_t)ok; if (ok) { mlen++; mp++; } else { mlen = 0; if (!(mhist & 15)) mp = -1; else mp++; } }
        if (qv) { const int ok = qv == me; qhist = qhist << 1 | (uint32_t)ok; eqline = ok ? eqline + 1 : 0; }
        if (!w.cls && w.more) { q = line; prevend = line = i + 1; field = infield = nnum = 0; eqline = 0; pfirst = first; first = 0; memset(np, 0, sizeof np); }
        else {
            if (q >= 0) {
                if (w.sep) for (int k = w.sep; k > 0 && q < prevend; q++) k -= m->word[id[q]].sep;
                else if (q < prevend && !m->word[id[q]].sep) q++;
            }
            {
                TkCol *const p = &m->col[cc];
                p->above = me;
                const uint32_t far = w.last ? (uint32_t)(i + 1) - w.last : 0;
                const int ok = back && back == me;
                p->was = p->was << 1 | (uint32_t)ok;
                if (ok) p->right += p->right < 15;
                else if (p->right > 1 && back) p->right >>= 1;
                else { p->back = far; p->right = 0; }
            }
            for (int e = 1; e < w.sep && e < FC_K - 1; e++) fc_push(&row, 0, 0);     // an empty field may have had a number
            if (w.sep) { field += w.sep; infield = nnum = 0; } else infield++;
            if (w.cls) { if (!first) first = me; np[3] = np[2]; np[2] = np[1]; np[1] = np[0]; np[0] = me; }
        }
        { uint32_t *a = &seen[tk_h4(me, t1, t2, t3) >> (32 - seen_bits)]; if (mp < 0 && *a) { mp = *a; mlen = 0; mhist = 0; } *a = (uint32_t)(i + 1); }
        if (rel.on) for (int k = 0; k < len; k++) { const int32_t was = rel.cnt; rl_seen(&rel, b, at + k, b[at + k]); if (rel.cnt != was) fields[rel.cnt] = (uint32_t)(i + 1); }
        at += len;
    }
    #undef T
    #undef LETTER
#ifdef TK_COUNTS
    if (!dec) fprintf(stderr, "%ld tokens, %.2f asked quickly, %.4f of them wrong\n", (long)i, tk_counts[0] / (double)i, 1 - tk_counts[1] / (double)tk_counts[0]);
#endif
#ifdef TK_TRAIN
    if (!dec) {
        TK_LEARNED.text = m->text; TK_LEARNED.digits = m->digits; memcpy(TK_LEARNED.g, m->g, sizeof m->g);
        FILE *f = fopen(getenv("TK_TO"), "wb");
        fwrite(&TK_LEARNED, sizeof TK_LEARNED, 1, f); fclose(f);
    }
#endif
    const int64_t took = tk_takes(m->room, m->slots) + 4 * (i + (rel.on ? rel.cnt : 0));
    free(id); free(seen); free(fields); rl_free(&rel); tk_free(m);
    *coder = local;
    return took;
}
static int64_t tk_encode(Coder *c, uint8_t *b, int64_t n, int sep) { return tk_run(c, b, n, INT64_MAX, sep, 0); }
static void tk_decode(Coder *c, uint8_t *b, int64_t n, int64_t most, int sep) { must(tk_run(c, b, n, most, sep, 1) <= most); }
