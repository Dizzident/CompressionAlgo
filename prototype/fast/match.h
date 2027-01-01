// What the predictor of lastcm.h stands on: matches, automata, and slots of counters.
//
// A match is the byte that followed the longest recent stretch that was the same. Where it is likely to go on, a byte is one decision, "is it
// the predicted byte?". The match before it is kept too, and goes on past a wrong byte as an alignment of genes does, since often only a name
// or a number was another. An automaton has 256 states, learned from other data (automaton.c), which stand for what the bytes so far say about
// the next eight. A counter is 16 bits: 12 of probability, 4 of count. The 15 counters of a half byte in one context, and a check, are one slot
// of 32 bytes, and the two slots that a hash may use share a cache line.
#pragma once
#include <immintrin.h>
#include <pthread.h>
#include "bwtcm.h"
#if defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(DC_PLAIN)
#define MX_SIMD 1
#elif defined(__AVX2__) && defined(__FMA__) && !defined(DC_PLAIN)
#define MX_HALF 1           // the same with vectors of half that length, and without its masks
#endif
#if defined(MX_SIMD) || defined(MX_HALF)
#define MX_ANY 1
#endif
#ifndef MX_FAR
#define MX_FAR 16             // that many bytes have to be the same
#endif
#ifndef MX_SPARSE
#define MX_SPARSE 3           // one place in 4 is noted, chosen by its last 4 bytes
#endif
#ifndef MX_LATE
#define MX_LATE 2
#endif
#ifndef MX_MOST
#define MX_MOST 22
#endif
#ifndef MX_SURE
#define MX_SURE 20
#endif
enum { MX_LEN = 4, MX_KEEP = 8, MX_MISS = 8, MX_COOL = 16384 };   // a match begins with 4 bytes; one of 8 is kept when it fails, until it has failed 8 times
#include "auto.h"
static uint8_t MX_NEXT[3][256][256];         // the first two learned from programs and text, and from programs; the third from text whose words are codes
typedef struct { uint16_t c[16]; } __attribute__((aligned(32))) MxSlot;            // c[0]: the check, or unused
// Places of 12 kinds of data that begin alike, in one cache line, each with 8 bits more of its hash: so that old data is only read where it
// most likely is the same.
typedef struct { int32_t at[12]; uint8_t is[12], spare[4]; } MxPlaces;
// A match that the packer names, see told.h: from byte `at` on as from `ptr`, which may lie outside of what this predictor has, up to `stop`
typedef struct { int64_t at, ptr, stop; } MxTold;
enum { MX_FBITS = 14, MX_FORMS = 1 << MX_FBITS, MX_FRATE = 30 };
typedef struct {                                      // the longest recent match, and whether its next byte is to be trusted
    MxPlaces *at, *line;                              // where each hash of MX_LEN bytes was last; the line for the next, by all but the newest of them
    int64_t ptr, ptr2;                                // ptr2: the last one that failed, as often only a name or a number was another
    int len, ab, len2, miss, fb;
    uint32_t *far;                                    // where some hashes of MX_FAR bytes were last: 28 bits, and 4 more of the hash
    int named;                                        // this is a part that is told of others. Then:
    const MxTold *told; int64_t due, stop, stop2;     // the next that is named, and where it begins; where the two matches have to end, if they were named
    uint64_t late[4];                                 // the hashes that are asked for MX_LATE bytes later, as the table takes long to come; 0: none
    Ctr e1[65536], e2[MX_FORMS];                      // how often it was right: by the next byte and the last two; by the form of the last bytes
    float ew[64 * 3];
    uint8_t *broke;                           // a bit for every 4 bytes: did a match end there? Or NULL
    uint32_t form;                            // form: of the last bytes, with each digit as the same sign
} MxMatch;

static inline uint32_t mx_mix(uint32_t h) { h ^= h >> 15; h *= 0x2C1B3C6Du; return h ^ h >> 13; }

enum { MX_RARES = 256 };
#define MX_FINE 7.5f
enum { MX_ODD = 24 * 32 };
static float MX_ODDS[MX_ODD];                                // for a counter by how far it is from 1, from 2^9 of 2^32 on, in 32 steps for each doubling
static uint32_t MX_RARE[MX_RARES];                            // how often it is not so, of 2^24
static pthread_once_t mx_once = PTHREAD_ONCE_INIT;
static void mx_tables(void) {
    for (int i = 0; i < MX_ODD; i++) { const double q = ldexp(1 + (i % 32 + 0.5) / 32, i / 32 + 9) / 4294967296.0; MX_ODDS[i] = q > 0.9996 ? -7.99f : (float)log(1 / q - 1); }
    for (int i = 0; i < MX_RARES; i++) { const int r = (int)(16777216.0 / (1.0 + exp((double)MX_FINE + (i + 0.5) / 32)) + 0.5); MX_RARE[i] = (uint32_t)(r < 1 ? 1 : r); }
    for (int k = 0; k < 3; k++) for (int i = 0; i < 65536; i++) {
        const char *h = AUTO_HEX[k] + 2 * i;
        MX_NEXT[k][i >> 8][i & 255] = (uint8_t)((h[0] <= '9' ? h[0] - '0' : h[0] - 'a' + 10) << 4 | (h[1] <= '9' ? h[1] - '0' : h[1] - 'a' + 10));
    }
}

static void mx_match_init(MxMatch *m, int ab, void *at, int fb, void *far) {   // at: 2^ab places, all 0; far: 2^fb
    m->ab = ab;
    m->at = at;
    m->fb = fb;
    m->far = far;
    m->due = m->stop = m->stop2 = INT64_MAX;
    for (int i = 0; i < 65536; i++) m->e1[i] = CTR_INIT;
    for (int i = 0; i < MX_FORMS; i++) m->e2[i] = CTR_INIT;
    for (int i = 0; i < 64 * 3; i++) m->ew[i] = 0.4f;
}

static inline int mx_len8(int l) { return l == 0 ? 0 : l < 8 ? 1 : l < 12 ? 2 : l < 16 ? 3 : l < 24 ? 4 : l < 32 ? 5 : l < 64 ? 6 : 7; }
static inline int mx_len64(int l) { return l < 16 ? l : l < 272 ? 16 + ((l - 16) >> 4) : 32 + (l >= 1024); }


// Of the pair of slots at a, the one for this check.
static __attribute__((always_inline)) inline MxSlot *mx_slot(MxSlot *a, uint16_t chk) {
    // the one with this check; else the one whose first counter has seen less, made fresh. Without branches.
    const int is0 = a->c[0] == chk, is1 = a[1].c[0] == chk, miss = !(is0 | is1);
    a += (!is0) & (is1 | ((a->c[1] & 15) > (a[1].c[1] & 15)));
#ifdef MX_SIMD
    _mm256_store_si256((__m256i *)a, _mm256_mask_mov_epi16(_mm256_load_si256((const __m256i *)a), (__mmask16)(0 - miss), _mm256_insert_epi16(_mm256_set1_epi16((short)(2048 << 4)), chk, 0)));
#else
    if (miss) { for (int i = 1; i < 16; i++) a->c[i] = 2048 << 4; a->c[0] = chk; }
#endif
    return a;
}
// The probability for a sum of logarithms, times 256 when multiplied by k. Bounded before it is made whole, which gives the same.
static __attribute__((always_inline)) inline int mx_squash(float y, float k) {
    float d = y * k;
    d = d < 2047.0f ? d : 2047.0f;
    d = d > -2047.0f ? d : -2047.0f;
    return SQUASH_T[(int)d + 2048];
}


// Is the next byte the one that followed the match? Asked only where that is likely; else the byte is coded as
// any other, and only the counters learn. Returns 1 or 0, or -1 if it was not asked; when encoding, `is` is the answer.
typedef struct { Ctr *s[2]; float x[3], *w, p; } MxGuess;
// In long repeats a byte is far surer than 12 bits can tell: at 4095 of 4096, each megabyte would cost 44 bytes. So from MX_FINE on, the logarithm goes on in steps of a 32nd, to 2^24
// A match breaks at the same places each time: at the number that every record has anew. By its length and the last two bytes nobody can tell where that is, and each time it cost 10 bits.
// So it is also counted by the form of the last 16 bytes, with each digit read as the same sign. That took the place of two other counters, by length and by the last answers.
static __attribute__((always_inline)) inline void mx_formed(MxMatch *m, int b) { m->form = (m->form + ((unsigned)(b - '0') < 10 ? 1u : (uint32_t)b + 2)) * (0x9E3779B1u << 2); }
static __attribute__((always_inline)) inline uint32_t mx_form(const MxMatch *m, uint32_t with, int bits) { return (m->form ^ m->form >> 15 ^ with) * 0x85EBCA6Bu >> (32 - bits); }
// The logarithm of a counter's odds, from the exponent and the first 5 bits of how far it is from 1, as a float has them. So it is as fine near 1 as anywhere, without a branch
static __attribute__((always_inline)) inline float mx_x(Ctr s) {
    const union { float f; uint32_t u; } far = {(float)(int64_t)(uint32_t)(~s | 1023)};
    return MX_ODDS[(far.u >> 18) - ((127 + 9) << 5)];
}
static __attribute__((always_inline)) inline int mx_asked(MxMatch *m, Coder *c, uint32_t c4, int is, int byte, int len, MxGuess *g, int trust) {
    const int lq = mx_len64(len);
    g->s[0] = &m->e1[mx_mix(((uint32_t)byte << 16 | (c4 & 0xffff)) * 0x9E3779B1u) >> 16]; g->s[1] = &m->e2[mx_form(m, 0, MX_FBITS)];
    float y = 0;
    g->w = &m->ew[lq * 3];
    for (int k = 0; k < 3; k++) { g->x[k] = k < 2 ? mx_x(*g->s[k]) : 1.0f; y = fmaf(g->w[k], g->x[k], y); }
    if (y >= MX_FINE) {
        const float at = (y - MX_FINE) * 32;
        const uint32_t rare = MX_RARE[at < MX_RARES - 1 ? (int)at : MX_RARES - 1];
        g->p = 4096 - (float)rare * (1.0f / 4096);
        return code_sure(c, is, rare);
    }
    int p = mx_squash(y, 256);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    g->p = (float)p;
    return p >= trust ? code(c, is, p) : -1;
}
static __attribute__((always_inline)) inline void mx_learned(MxMatch *m, const MxGuess *g, int bit) {
    const float e = ((float)(bit << 12) - g->p) * (0.004f / 4096);
    for (int k = 0; k < 3; k++) g->w[k] = fmaf(e, g->x[k], g->w[k]);
    ctr_upd(g->s[0], bit, 255); ctr_upd(g->s[1], bit, MX_FRATE);
}

// The byte that the match before would have next, and how sure that is.
static __attribute__((always_inline)) inline int mx_old(const MxMatch *m, const uint8_t *buf) { return m->len2 > 0 ? buf[m->ptr2] * 8 + 1 + (m->len2 >= 3) + (m->len2 >= 8) + (m->len2 >= 16) + (m->len2 >= 32) : 0; }
// A match is with the latest place where the last 4 bytes were the same. In text there nearly always is one, and it hides an older place where far more is the same.
#ifndef MX_YIELD
#define MX_YIELD 14           // a match that has held for so long stays the first one, and a longer one becomes the second
#endif
#ifndef MX_TOLD
#define MX_TOLD 48            // how far back two matches are compared
#endif
static int mx_same(const uint8_t *buf, int64_t p, int64_t end) {        // so many bytes before both are the same, up to MX_TOLD
    const int most = p < MX_TOLD ? (int)p : MX_TOLD;
    int k = 0;
    while (k < most && buf[p - 1 - k] == buf[end - 1 - k]) k++;
    return k;
}
static __attribute__((always_inline)) inline void mx_farther(MxMatch *m, const uint8_t *buf, int64_t end, uint64_t h, const int named) {
    uint32_t *const place = &m->far[h >> (64 - m->fb)];
    const uint32_t was = *place, check = (uint32_t)(h >> 4) << 28;
    const int64_t p = was & ((1u << 28) - 1);
    *place = check | (uint32_t)(end - MX_LATE);
    if (!p || (was ^ check) >> 28 || m->len >= MX_FAR || memcmp(buf + p + MX_LATE - MX_FAR, buf + end - MX_FAR, MX_FAR)) return;
    const int len = mx_same(buf, p + MX_LATE, end), now = m->len ? mx_same(buf, m->ptr, end) : 0;
    if (now >= len) { m->len = now; return; }              // the match is as good, but was only counted from where it was found
    if (m->len >= MX_YIELD) { if (m->len2 < len) { m->ptr2 = p + MX_LATE; m->len2 = len; m->miss = 0; if (named) m->stop2 = INT64_MAX; } return; }
    if (m->len >= MX_KEEP) { m->ptr2 = m->ptr; m->len2 = m->len; m->miss = 0; if (named) m->stop2 = m->stop; }
    m->ptr = p + MX_LATE; m->len = len;
    if (named) m->stop = INT64_MAX;
}
#ifndef MX_NAMED
#define MX_NAMED 64           // a match that is named counts as one that has held for so long
#endif
static __attribute__((noinline)) void mx_named(MxMatch *m) {
    const MxTold *const t = m->told++;
    if (m->len >= MX_KEEP) { m->ptr2 = m->ptr; m->len2 = m->len; m->miss = 0; m->stop2 = m->stop; }
    m->ptr = t->ptr; m->stop = t->stop; m->len = MX_NAMED;
    m->due = t[1].at;
}
static __attribute__((noinline)) void mx_swap(MxMatch *m) {     // a named one isn't in the tables, so it wouldn't be found again after bytes that differ
    const int64_t ptr = m->ptr, stop = m->stop;
    const int len = m->len;
    m->ptr = m->ptr2; m->len = m->len2; m->stop = m->stop2;
    m->ptr2 = ptr; m->len2 = len; m->stop2 = stop; m->miss = 0;
}
static __attribute__((always_inline)) inline uint64_t mx_farhash(const uint8_t *end) {
    uint64_t v[2];
    memcpy(v, end - 16, 16);
    v[0] *= 0x9E3779B97F4A7C15ull;
    v[1] = (v[0] ^ v[0] >> 32 ^ v[1]) * 0xC2B2AE3D27D4EB4Full;
    return (v[1] ^ v[1] >> 29) * 0x165667B19E3779F9ull | 1;
}
static __attribute__((always_inline)) inline void mx_follow_by(MxMatch *m, const uint8_t *buf, int64_t i, int byte, uint32_t c4, const int named) {
    if (m->len2 > 0) {                                // the one before goes on after a wrong byte, until there are too many
        if (buf[m->ptr2++] == byte) { m->len2 += m->len2 < 65535; if (m->len2 >= MX_KEEP) m->miss = 0; }
        else m->len2 = ++m->miss > MX_MISS ? 0 : 1;
        if (named && m->ptr2 >= m->stop2) m->len2 = 0;
    }
    if (m->len > 0 && buf[m->ptr] == byte) { m->ptr++; m->len += m->len < 65535; if (named && m->ptr >= m->stop) m->len = 0; }
    else {
        if (m->len >= MX_KEEP) { m->ptr2 = m->ptr + 1; m->len2 = !named || m->ptr2 < m->stop; m->miss = 0; if (named) m->stop2 = m->stop; if (m->broke) m->broke[i >> 5] |= (uint8_t)(1 << (i >> 2 & 7)); }
        m->len = 0;
    }
    if (i + 1 >= MX_LEN) {
        const uint32_t h = mx_mix(c4 * 0x9E3779B1u), k = (h & 0xffff) * 12 >> 16;
        const uint8_t is = (uint8_t)(h >> 24);
        MxPlaces *const to = m->line;
        if (!m->len && to->is[k] == is && to->at[k] && !memcmp(buf + to->at[k] - MX_LEN, buf + i + 1 - MX_LEN, MX_LEN)) { m->len = MX_LEN; m->ptr = to->at[k]; if (named) m->stop = INT64_MAX; }
        to->at[k] = (int32_t)(i + 1); to->is[k] = is;
        const uint64_t due = m->late[(i - MX_LATE) & 3];
        if (due && m->len < MX_SURE) mx_farther(m, buf, i + 1, due, named);
        uint64_t soon = 0;
        if (!(h >> 16 & MX_SPARSE) && i + 1 >= MX_FAR && i < 1 << 28 && m->len < MX_SURE) { soon = mx_farhash(buf + i + 1); __builtin_prefetch(&m->far[soon >> (64 - m->fb)], 1); }
        m->late[i & 3] = soon;
    }
    if (named) {
        if (m->stop2 != INT64_MAX && m->len2 >= MX_KEEP && m->len < m->len2) mx_swap(m);
        if (i + 1 == m->due) mx_named(m);
    }
    m->line = &m->at[mx_mix((c4 & 0xffffff) * 0x9E3779B1u) >> (32 - m->ab + 4)];
    __builtin_prefetch(m->line, 1);
}
static __attribute__((noinline)) void mx_follow_named(MxMatch *m, const uint8_t *buf, int64_t i, int byte, uint32_t c4) { mx_follow_by(m, buf, i, byte, c4, 1); }
// The matches after byte i, which was `byte`; c4 holds the last four bytes.
static __attribute__((always_inline)) inline void mx_follow(MxMatch *m, const uint8_t *buf, int64_t i, int byte, uint32_t c4) {
    if (__builtin_expect_with_probability(m->named, 0, 0.9999)) mx_follow_named(m, buf, i, byte, c4);
    else mx_follow_by(m, buf, i, byte, c4, 0);
}
