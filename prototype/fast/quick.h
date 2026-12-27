// Small loops that run everywhere, written so that no step waits for the one before: counting bytes,
// moving a byte within a list, and sorting numbers.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

// Adds how often each byte occurs to cnt. Four counts at once, as runs of one byte would wait for each other.
static void count_bytes(const uint8_t *in, int64_t n, int64_t *cnt) {
    uint32_t c[4][256] = {{0}};
    int64_t i = 0;
    while (i < n) {
        const int64_t stop = n - i < (1 << 30) ? n : i + (1 << 30);
        for (; i + 4 <= stop; i += 4) { c[0][in[i]]++; c[1][in[i + 1]]++; c[2][in[i + 2]]++; c[3][in[i + 3]]++; }
        for (; i < stop && stop == n; i++) c[0][in[i]]++;
        for (int b = 0; b < 256; b++) { cnt[b] += (int64_t)c[0][b] + c[1][b] + c[2][b] + c[3][b]; }
        memset(c, 0, sizeof c);
    }
}

#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && !defined(DC_PLAIN)
#define QUICK_VECTORS 1
static const uint8_t QUICK_AT[66] __attribute__((aligned(64))) = {   // 0, 0, 1, 2 .. 64: from 0 for "the one before", from 2 for "the next"
    0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64};
#elif defined(__AVX2__) && !defined(DC_PLAIN)
#define QUICK_HALF 1
static const uint8_t QUICK_IS[32] __attribute__((aligned(32))) = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
#endif

// Moves v, which is in the list T of 256, to its front, and returns where it was.
static inline int list_to_front(uint8_t *T, int v) {
#ifdef QUICK_VECTORS
    const __m512i x = _mm512_loadu_si512(T), all = _mm512_set1_epi8((char)v);
    const uint64_t m = _mm512_cmpeq_epi8_mask(x, all);
    if (m) {
        __m512i y = _mm512_mask_permutexvar_epi8(x, m ^ (m - 1), _mm512_loadu_si512(QUICK_AT), x);
        _mm512_storeu_si512(T, _mm512_mask_mov_epi8(y, 1, all));
        return (int)__builtin_ctzll(m);
    }
    int r = 64;
#elif defined QUICK_HALF
    const __m256i x = _mm256_loadu_si256((const __m256i *)T), all = _mm256_set1_epi8((char)v);
    const uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, all));
    if (m) {
        const int at = __builtin_ctz(m);
        const __m256i up = _mm256_alignr_epi8(x, _mm256_inserti128_si256(all, _mm256_castsi256_si128(x), 1), 15);        // each one place on, and v in front
        _mm256_storeu_si256((__m256i *)T, _mm256_blendv_epi8(up, x, _mm256_cmpgt_epi8(_mm256_load_si256((const __m256i *)QUICK_IS), _mm256_set1_epi8((char)at))));
        return at;
    }
    int r = 32;
#else
    int r = 0;
#endif
    while (T[r] != v) r++;
    memmove(T + 1, T, (size_t)r);
    T[0] = (uint8_t)v;
    return r;
}

// Moves the first of the list L of 256 back to place v.
static inline void list_from_front(uint8_t *L, int v) {
#ifdef QUICK_VECTORS
    if (v < 64) {
        const __m512i x = _mm512_loadu_si512(L);
        const __m512i y = _mm512_mask_permutexvar_epi8(x, (1ull << v) - 1, _mm512_loadu_si512(QUICK_AT + 2), x);
        _mm512_storeu_si512(L, _mm512_mask_broadcastb_epi8(y, 1ull << v, _mm512_castsi512_si128(x)));
        return;
    }
#elif defined QUICK_HALF
    if (v < 32) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)L), is = _mm256_load_si256((const __m256i *)QUICK_IS), at = _mm256_set1_epi8((char)v);
        const __m256i y = _mm256_blendv_epi8(x, _mm256_loadu_si256((const __m256i *)(L + 1)), _mm256_cmpgt_epi8(at, is));
        _mm256_storeu_si256((__m256i *)L, _mm256_blendv_epi8(y, _mm256_broadcastb_epi8(_mm256_castsi256_si128(x)), _mm256_cmpeq_epi8(at, is)));
        return;
    }
#endif
    const uint8_t first = L[0];
    memmove(L, L + 1, (size_t)v);
    L[v] = first;
}

// Sorts numbers, none of them NaN; or, for want >= 0, only far enough that the one at `want` is right.
static void sort_doubles(double *a, int64_t n, int64_t want) {
    while (n > 24) {
        const double p = a[0] < a[n / 2] ? (a[n / 2] < a[n - 1] ? a[n / 2] : a[0] < a[n - 1] ? a[n - 1] : a[0])
                                         : (a[0] < a[n - 1] ? a[0] : a[n / 2] < a[n - 1] ? a[n - 1] : a[n / 2]);
        int64_t i = 0, j = n - 1;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { const double t = a[i]; a[i++] = a[j]; a[j--] = t; }
        }
        if (want >= 0) {
            if (want <= j) n = j + 1;
            else if (want >= i) { a += i; n -= i; want -= i; }
            else return;
        } else if (j + 1 < n - i) { sort_doubles(a, j + 1, -1); a += i; n -= i; }
        else { sort_doubles(a + i, n - i, -1); n = j + 1; }
    }
    for (int64_t i = 1; i < n; i++) {
        const double t = a[i];
        int64_t j = i;
        for (; j > 0 && a[j - 1] > t; j--) a[j] = a[j - 1];
        a[j] = t;
    }
}
