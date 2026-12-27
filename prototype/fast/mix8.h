// One decision of the image and the sound coder: up to six counters and a bias, mixed in floating
// point. As dc_bit_at in dc.h, but eight lanes wide, and for counters that remember longer: how far
// one moves is found by a division, which is exact to the last bit on every processor.
#pragma once
#include <immintrin.h>
#include "bwtcm.h"

#define M8_EDGE 1500        // of 2^22: keeps the odds of a sure counter from running away
#define M8_BIAS 1.442695f
#define M8_RATE (177.445678f / 1073741824.0f)

// The counters are at[0 .. n), of which the last counts only if `all`; the weights w[0 .. 8) have the
// bias's at w[n]. All counters are read before any is written.
static inline __attribute__((always_inline)) int mix8(Coder *c, int bit, Ctr *const *at, const int n, int all, float *w, float rate, int most) {
#if defined(__AVX2__) && defined(__FMA__) && !defined(DC_PLAIN)
    const __m256i s = _mm256_setr_epi32((int)*at[0], (int)*at[1], (int)*at[2], n > 3 ? (int)*at[3] : 0, n > 4 && all ? (int)*at[4] : 0, 0, 0, 0);
    const __m256i prob = _mm256_srli_epi32(s, 10), cnt = _mm256_and_si256(s, _mm256_set1_epi32(1023));
    const __m256 pf = _mm256_cvtepi32_ps(prob), p1 = _mm256_add_ps(pf, _mm256_set1_ps(M8_EDGE)), p0 = _mm256_sub_ps(_mm256_set1_ps((1 << 22) + 2 * M8_EDGE), p1);
    const __m256 lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(p0)));
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), used = _mm256_cmpgt_epi32(_mm256_set1_epi32(all ? n : n - 1), lane), last = _mm256_cmpeq_epi32(_mm256_set1_epi32(n), lane);
    const __m256 x = _mm256_blendv_ps(_mm256_and_ps(_mm256_mul_ps(lo, _mm256_set1_ps(0x1p-23f)), _mm256_castsi256_ps(used)), _mm256_set1_ps(M8_BIAS), _mm256_castsi256_ps(last)), wv = _mm256_loadu_ps(w);
    const __m256 y = _mm256_mul_ps(x, wv);
    const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
    int dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_movehdup_ps(y2))) * 177.445678f);   // to 256 of the natural logarithm
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = SQUASH_T[dx + 2048];
    bit = code(c, bit, p);
    const float err = (float)((bit << 12) - p) * rate;
    _mm256_storeu_ps(w, _mm256_fmadd_ps(x, _mm256_set1_ps(err), wv));
    const __m256 step = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(bit ? (1 << 22) - 1 : 0), pf), _mm256_add_ps(_mm256_cvtepi32_ps(cnt), _mm256_set1_ps(1.5f)));
    const __m256i np = _mm256_add_epi32(prob, _mm256_cvttps_epi32(step)), nn = _mm256_min_epi32(_mm256_add_epi32(cnt, _mm256_set1_epi32(1)), _mm256_set1_epi32(most));
    const __m256i o = _mm256_or_si256(_mm256_slli_epi32(np, 10), nn);
    const __m128i l = _mm256_castsi256_si128(o);
    if (n > 4 && all) *at[4] = (Ctr)_mm_cvtsi128_si32(_mm256_extracti128_si256(o, 1));
    if (n > 3) *at[3] = (Ctr)_mm_extract_epi32(l, 3);
    *at[0] = (Ctr)_mm_cvtsi128_si32(l); *at[1] = (Ctr)_mm_extract_epi32(l, 1); *at[2] = (Ctr)_mm_extract_epi32(l, 2);
    return bit;
#else
    Ctr s[8] = {0};
    float x[8] = {0};
    volatile float y[8];                         // volatile: each step is rounded by itself, as above
    const int m = all ? n : n - 1;
    for (int j = 0; j < m; j++) {
        s[j] = *at[j];
        const float p1 = (float)(s[j] >> 10) + M8_EDGE, p0 = ((1 << 22) + 2 * M8_EDGE) - p1;
        int32_t b1, b0;
        memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
        x[j] = (float)(b1 - b0) * 0x1p-23f;
    }
    x[n] = M8_BIAS;
    for (int j = 0; j < 8; j++) y[j] = x[j] * w[j];
    for (int h = 4; h; h >>= 1) for (int j = 0; j < h; j++) y[j] = y[j] + y[j + h];
    int dx = (int)(y[0] * 177.445678f);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = squash(dx);
    bit = code(c, bit, p);
    const volatile float err = (float)((bit << 12) - p) * rate;
    for (int j = 0; j < 8; j++) w[j] = fmaf(x[j], err, w[j]);
    for (int j = m - 1; j >= 0; j--) {
        const int q = (int)(s[j] >> 10), k = (int)(s[j] & 1023);
        const volatile float step = (float)((bit ? (1 << 22) - 1 : 0) - q) / ((float)k + 1.5f);
        *at[j] = (Ctr)(q + (int)step) << 10 | (Ctr)(k + 1 < most ? k + 1 : most);
    }
    return bit;
#endif
}
