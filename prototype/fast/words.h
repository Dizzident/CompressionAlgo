// Common English words as codes of one or two bytes, from a list of prose or of technical writing. Whether that pays is found by trial, on any data.
// The codes are made of the bytes from 128 on that the data uses least; where it does use one, an escape stands before it.
#include "quick.h"
#include "words_prose.h"
#include "words_tech.h"
#include <pthread.h>

enum { EN_ONES = 8, EN_K = 108, EN_LISTS = 2 };       // as in make_words.py
enum { EN_N = EN_ONES + EN_K * EN_K, EN_BYTES = 2 + EN_ONES + EN_K, EN_HASH = 1 << 16 };
static struct { const char *p; uint8_t n; } en_word[EN_LISTS][EN_N];
static uint16_t en_slot[EN_LISTS][EN_HASH];                     // a word's number + 1
static pthread_once_t en_once = PTHREAD_ONCE_INIT;

// Words are looked up whole: up to EN_MOST letters, small, in a field of 24 bytes that ends in zeros.
enum { EN_MOST = 23 };
static char en_text[EN_LISTS][EN_N][24];
static inline uint32_t en_hash(const uint64_t *w) {
    const uint64_t h = (w[0] ^ (w[1] * 0x9E3779B97F4A7C15ull) ^ (w[2] * 0xC2B2AE3D27D4EB4Full)) * 0x85EBCA6B9E3779B1ull;
    return (uint32_t)(h >> 48);
}
static void en_init(void) {
    static const char *const lists[EN_LISTS] = {WORDS_PROSE, WORDS_TECH};
    for (int l = 0; l < EN_LISTS; l++) {
        int k = 0;
        for (const char *p = lists[l]; *p && k < EN_N; k++) {
            const char *e = strchr(p, ' ');
            memcpy(en_text[l][k], p, (size_t)(e - p));
            uint64_t v[3];
            memcpy(v, en_text[l][k], sizeof v);
            uint32_t h = en_hash(v);
            while (en_slot[l][h]) h = (h + 1) % EN_HASH;
            en_slot[l][h] = (uint16_t)(k + 1);
            en_word[l][k].p = p; en_word[l][k].n = (uint8_t)(e - p);
            p = e + 1;
        }
    }
}

typedef struct { int list; uint8_t mask[16]; uint8_t code[EN_BYTES]; int16_t is[256]; } EnCodes;   // code: escape, capital, ones, groups
static void en_codes(EnCodes *c) {                    // from the mask
    int k = 0;
    memset(c->is, -1, sizeof c->is);
    for (int b = 0; b < 128 && k < EN_BYTES; b++) if (c->mask[b >> 3] >> (b & 7) & 1) { c->code[k] = (uint8_t)(128 + b); c->is[128 + b] = (int16_t)k++; }
}
// What en_choose() finds where none of them is used: all but the first ones.
static void en_usual(uint8_t *mask) { memset(mask, 255, 16); for (int b = 0; b < 128 - EN_BYTES; b++) mask[b >> 3] &= (uint8_t)~(1 << (b & 7)); }
static void en_choose(const uint8_t *in, int64_t n, EnCodes *c) {
    int64_t used[256] = {0};
    count_bytes(in, n, used);
    memset(c->mask, 255, 16);
    for (int drop = 128 - EN_BYTES; drop > 0; drop--) {   // the most used keep their meaning
        int top = -1;
        for (int b = 0; b < 128; b++) if ((c->mask[b >> 3] >> (b & 7) & 1) && (top < 0 || used[128 + b] > used[128 + top])) top = b;
        c->mask[top >> 3] &= (uint8_t)~(1 << (top & 7));
    }
    en_codes(c);
}

static inline int en_alpha(uint8_t c) { return (uint8_t)((c | 32) - 'a') < 26; }
// out has room for 2 n + 16. *covered: the bytes that were in words with a code.
static int64_t en_encode(const EnCodes *c, const uint8_t *in, int64_t n, uint8_t *out, int64_t *covered) {
    int64_t o = 0, got = 0;
    pthread_once(&en_once, en_init);
    for (int64_t i = 0; i < n;) {
        if (!en_alpha(in[i])) {
            if (c->is[in[i]] >= 0) out[o++] = c->code[0];
            out[o++] = in[i++];
            continue;
        }
        int64_t e = i + 1;
        int w = 0;
        uint64_t v[3];
#ifdef QUICK_VECTORS
        if (i + 32 <= n) {
            const __m256i x = _mm256_loadu_si256((const __m256i *)(in + i)), small = _mm256_set1_epi8(32);
            const uint32_t is = _mm256_cmplt_epu8_mask(_mm256_sub_epi8(_mm256_or_si256(x, small), _mm256_set1_epi8('a')), _mm256_set1_epi8(26));
            const int len = __builtin_ctz(~is | 1u << 31);
            e = i + len;
            if (len == 31) while (e < n && en_alpha(in[e])) e++;
            const uint32_t it = (1u << len) - 1, big = ~_mm256_test_epi8_mask(x, small) & it;
            if (big <= 1 && len > 1 && len <= EN_MOST) {   // no capital after the first letter
                const __m256i y = _mm256_maskz_or_epi32(0x3f, _mm256_maskz_mov_epi8(it, x), _mm256_maskz_mov_epi8(1, small));
                const __m128i lo = _mm256_castsi256_si128(y);
                v[0] = (uint64_t)_mm_cvtsi128_si64(lo); v[1] = (uint64_t)_mm_extract_epi64(lo, 1); v[2] = (uint64_t)_mm_cvtsi128_si64(_mm256_extracti128_si256(y, 1));
                for (uint32_t h = en_hash(v); (w = en_slot[c->list][h]); h = (h + 1) % EN_HASH)
                    if (!_mm256_mask_cmpneq_epi64_mask(7, y, _mm256_maskz_loadu_epi64(7, en_text[c->list][w - 1]))) break;
            }
        } else
#endif
        {
            int upper = 0;                            // a capital after the first letter
            for (; e < n && en_alpha(in[e]); e++) upper |= !(in[e] & 32);
            if (!upper && e - i > 1 && e - i <= EN_MOST) {
                memset(v, 0, sizeof v);
                memcpy(v, in + i, (size_t)(e - i));
                *(uint8_t *)v |= 32;
                for (uint32_t h = en_hash(v); (w = en_slot[c->list][h]); h = (h + 1) % EN_HASH)
                    if (!memcmp(en_text[c->list][w - 1], v, sizeof v)) break;
            }
        }
        if (w--) {
            if (!(in[i] & 32)) out[o++] = c->code[1];
            if (w < EN_ONES) out[o++] = c->code[2 + w];
            else {
                w -= EN_ONES;
                out[o++] = c->code[2 + EN_ONES + w / EN_K];
                out[o++] = c->code[2 + EN_ONES + w % EN_K];
            }
            got += e - i;
        } else { memcpy(out + o, in + i, e - i); o += e - i; }
        i = e;
    }
    *covered = got;
    return o;
}
static void en_decode(const EnCodes *c, const uint8_t *in, int64_t m, uint8_t *out, int64_t n) {
    pthread_once(&en_once, en_init);
    int cap = 0;
    int64_t o = 0;
    for (int64_t i = 0; i < m && o < n;) {
        const int k = c->is[in[i++]];
        if (k < 0) { out[o++] = in[i - 1]; continue; }
        if (k == 1) { cap = 1; continue; }
        if (k == 0) { if (i < m) out[o++] = in[i++]; continue; }
        int w = k - 2;
        if (w >= EN_ONES) {
            const int b = i < m ? c->is[in[i++]] - 2 - EN_ONES : -1;
            must(b >= 0);
            w = EN_ONES + (w - EN_ONES) * EN_K + b;
        }
        const int len = en_word[c->list][w].n;
        must(len <= n - o);
        memcpy(out + o, en_word[c->list][w].p, len);
        if (cap) out[o] ^= 32;
        cap = 0;
        o += len;
    }
    must(o == n);
}
