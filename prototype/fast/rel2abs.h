#pragma once
// rel2abs: fields that hold a position relative to their own place, found from statistics alone.
//
// A field is w bytes (w = 2 or 4, either byte order) that follows a byte from a learned set of
// contexts. If, after those contexts, field + position repeats far more often than the field
// itself, the field is a reference to something else in the data, stored relative to where it
// stands; the same target then appears under many different values. Storing field + position
// (mod 2^k, for fields whose value fits in k signed bits) makes every reference to one target
// the same bytes. Nothing here knows of any instruction set: the contexts, the width, the byte
// order, the scale (position / s, for word-addressed references) and k are all learned.
//
// The transform is a bijection: a field is changed only if it lies in the k-bit signed range, and
// the change maps that range onto itself. After a context byte the scan always jumps past the
// field, changed or not, so no field is read twice and each decision depends only on a context
// byte, which is never changed, and on whether its field is in range, which the change keeps.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define R2A_MAX 4
typedef struct {
    int w, be, s, ph, k;
    uint8_t mask[32];
} R2A;
typedef struct {
    int n;
    R2A t[R2A_MAX];
} R2AList;

static inline uint32_t r2a_get(const uint8_t *p, int w, int be) {
    if (w == 4) return be ? (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3]
                          : (uint32_t)p[3] << 24 | p[2] << 16 | p[1] << 8 | p[0];
    return be ? (uint32_t)(p[0] << 8 | p[1]) : (uint32_t)(p[1] << 8 | p[0]);
}
static inline void r2a_set(uint8_t *p, int w, int be, uint32_t v) {
    if (w == 4) {
        if (be) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
        else { p[3] = v >> 24; p[2] = v >> 16; p[1] = v >> 8; p[0] = v; }
    } else if (be) { p[0] = v >> 8; p[1] = v; }
    else { p[1] = v >> 8; p[0] = v; }
}
// sign-extends the low k bits of v to the field's 8w bits
static inline uint32_t r2a_sext(uint32_t v, int k, int W) {
    uint32_t m = W == 32 ? 0xffffffffu : (1u << W) - 1;
    if (k >= W) return v & m;
    uint32_t lo = v & ((1u << k) - 1);
    if (lo >> (k - 1)) lo |= ~((1u << k) - 1);
    return lo & m;
}

// dir = +1 encodes (relative -> absolute), -1 decodes. In place. Returns the fields changed.
static int64_t r2a_apply(uint8_t *b, int64_t n, const R2A *t, int dir) {
    int w = t->w, W = 8 * w, k = t->k, s = t->s, ph = t->ph, be = t->be;
    int64_t cnt = 0;
    for (int64_t i = 0; i + 1 + w <= n;) {
        uint8_t c = b[i];
        int64_t p = i + 1;
        if (!(t->mask[c >> 3] >> (c & 7) & 1) || (s > 1 && p % s != ph)) { i++; continue; }
        uint32_t v = r2a_get(b + p, w, be);
        i = p + w;   // a field after a context is never read again, changed or not
        if (r2a_sext(v, k, W) != v) continue;
        uint32_t off = (uint32_t)(p / s);
        uint32_t nv = r2a_sext(dir > 0 ? v + off : v - off, k, W);
        r2a_set(b + p, w, be, nv);
        cnt++;
    }
    return cnt;
}

// ---- discovery
#ifndef R2A_HB
#define R2A_HB 21
#endif
// the fewest signed bits (in steps of 2, index (k - 8) / 2) that hold v as a W-bit number
static inline int r2a_kidx(uint32_t v, int W) {
    int32_t x = (int32_t)(v << (32 - W));          // the field's sign at bit 31
    uint32_t m = (uint32_t)(x ^ (x >> 31)) >> (32 - W);
    int bits = m ? 33 - __builtin_clz(m) : 1;       // with the sign bit
    return bits <= 8 ? 0 : (bits - 7) / 2;
}
#define R2A_NK 13   // k = 8, 10, ..., 32

// One pass over all positions p with p % s == ph: for each context byte and each range class of the field, how many fields fewer there are that differ as value +
// position than as value (after the same context). That is how many more repeat, whatever their number is. Of long data, one value or place in `some` is looked at, and
// which ones is told by what they are: of each, all fields that hold it or none. Taken by where they stand, in windows, most targets were seen once and seemed not to
// repeat: the calls of a program of 900 KB went unnoticed, and it took 7% more.
// How far a reference may lead: the data may be a part of something larger.
static inline int64_t r2a_reach(int64_t n) { return (n < 1 << 26 ? n * 4 : 1 << 28) + (1 << 24); }
typedef uint32_t R2AWords __attribute__((vector_size(64)));
#if defined __AVX512F__ && !defined DC_PLAIN
#include <immintrin.h>
#endif
static inline __attribute__((always_inline)) uint32_t r2a_upto(const R2AWords *h, uint32_t most) {     // which of the 16 are no larger
#if defined __AVX512F__ && !defined DC_PLAIN
    return _mm512_cmple_epu32_mask((__m512i)*h, _mm512_set1_epi32((int)most));
#else
    const R2AWords bit = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768}, is = (R2AWords)(*h <= most) & bit;
    uint32_t a[16], all = 0;
    memcpy(a, &is, sizeof a);
    for (int q = 0; q < 16; q++) all |= a[q];
    return all;
#endif
}
static inline __attribute__((always_inline)) void r2a_count(const uint8_t *b, int64_t n, uint32_t some, const int w, const int be, const int s, int ph, uint64_t *bits, int64_t (*gain)[R2A_NK], int64_t *seen, const uint32_t *only) {
    const int W = 8 * w;
    const uint32_t most = UINT32_MAX / some, reach = (uint32_t)(r2a_reach(n) / s);
    const R2AWords by = (R2AWords){0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15} * (uint32_t)(4 / s);
    memset(bits, 0, (sizeof(uint64_t) << R2A_HB) / 64);
    for (int64_t p = 4; p + 68 <= n; p += 64) for (int j = 0; j < 4; j++) {
        if (s > 1 && (p + j) % s != ph) continue;
        R2AWords v, c, h[2];                                 // the fields at p + j, p + j + 4, and so on, and the bytes before them
        memcpy(&v, b + p + j, sizeof v); memcpy(&c, b + p + j - 4, sizeof c);
        c >>= 24;
        if (be) v = v >> 24 | (v >> 8 & 0xff00) | (v & 0xff00) << 8 | v << 24;
        if (w == 2) v = be ? v >> 16 : v & 0xffff;
        const R2AWords after = c * 0x85EBCA6Bu, top = c << 24;
        R2AWords a = v + (uint32_t)((p + j) / s) + by;
        if (w == 2) a &= 0xffff;
        h[0] = (v ^ top) * 0x9E3779B1u + after; h[0] = (h[0] ^ h[0] >> 15) * 0x2C1B3C6Du;
        h[1] = (a ^ top) * 0x9E3779B1u + after; h[1] = (h[1] ^ h[1] >> 15) * 0x297A2D39u;
        // Fields that lead far out of the data are no references. Behind some bytes most are such, and counted with the others they hid them.
        const R2AWords from = (w == 2 ? (v ^ 0x8000) - 0x8000 : v) + reach;
        uint32_t which = r2a_upto(&from, 2 * reach);
        if (only && which) { uint32_t ok = 0; for (int q = 0; q < 16; q++) ok |= only[c[q]] << q; which &= ok; }
        if (which) for (int k = 0; k < 2; k++) for (uint32_t l = r2a_upto(&h[k], most) & which; l; l &= l - 1) {
            const int q = __builtin_ctz(l);
            const uint32_t to = h[k][q] * some >> (32 - R2A_HB + 1) | (uint32_t)k << (R2A_HB - 1);          // half of the bits for each
            if (bits[to >> 6] >> (to & 63) & 1) continue;
            bits[to >> 6] |= 1ull << (to & 63);
            gain[c[q]][r2a_kidx(v[q], W)] += k ? -1 : 1;
            seen[c[q]]++;
        }
    }
}

#ifndef R2A_MIN
#define R2A_MIN 500
#endif
enum { R2A_ROUGH = 1 << 17, R2A_FINE = 1 << 19 };           // about how many values are looked at
typedef struct { int64_t gain[256][R2A_NK], more[256], seen[256]; uint32_t some; } R2ACount;      // more: all of the gain, for each context
static void r2a_look(const uint8_t *b, int64_t n, uint32_t some, const R2A *t, const uint32_t *only, uint64_t *bits, R2ACount *r) {
    memset(r, 0, sizeof *r);
    r->some = some;
    #define LOOP(w, be, s) r2a_count(b, n, some, w, be, s, t->ph, bits, r->gain, r->seen, only)      // each a loop of its own
    if (t->w == 4) { if (!t->be) LOOP(4, 0, 1); else if (t->s == 1) LOOP(4, 1, 1); else LOOP(4, 1, 2); }
    else if (t->be) LOOP(2, 1, 1); else LOOP(2, 0, 1);
    #undef LOOP
    for (int c = 0; c < 256; c++) for (int j = 0; j < R2A_NK; j++) r->more[c] += r->gain[c][j];
}
// The range of a transform whose contexts are known: the smallest k that keeps nearly all the gain, since a smaller range changes fewer fields that are not references.
// Returns how many more repeat for each byte looked at, or 0 if that isn't worth it.
static double r2a_range(const R2ACount *r, int64_t n, R2A *t) {
    int64_t gk[R2A_NK] = {0}, top = 0;
    for (int c = 0; c < 256; c++) if (t->mask[c >> 3] >> (c & 7) & 1) for (int j = 0; j < R2A_NK; j++) gk[j] += r->gain[c][j];
    for (int j = 0; j < R2A_NK; j++) { if (j) gk[j] += gk[j - 1]; top = gk[j] > top ? gk[j] : top; }
    int k = 0;
    while (gk[k] * 100 < top * 98) k++;
    t->k = 8 + 2 * k;
    return gk[k] > 0 && gk[k] * R2A_MIN >= n / r->some ? (double)gk[k] / (double)(n / r->some) : 0;
}
// How many fields after each byte could lead to a place in the data: by every so many-th.
static void r2a_near(const uint8_t *b, int64_t n, const R2A *t, int64_t most, int64_t *near) {
    const int64_t step = n / most | 1, reach = r2a_reach(n);
    memset(near, 0, sizeof(int64_t) * 256);
    for (int64_t p = 1; p + t->w <= n; p += step) {
        if (p % t->s != t->ph) continue;
        const uint32_t v = r2a_get(b + p, t->w, t->be);
        const int64_t x = t->w == 4 ? (int32_t)v : (int16_t)v;
        near[b[p - 1]] += x * t->s <= reach && -x * t->s <= reach;
    }
    for (int c = 0; c < 256; c++) near[c] *= step;
}
// Learns a transform from the data. A context is kept if field + position repeats clearly more often than the field. A rough look comes first, for all shapes. For the best
// one, those contexts that may be good are counted again, as exactly as can be: a sample of a quarter missed marks that saved 4% of a program.
static int r2a_discover(const uint8_t *b, int64_t n, R2AList *L, double *rate) {
    static const R2A shapes[] = {{4, 0, 1, 0}, {4, 1, 1, 0}, {2, 0, 1, 0}, {2, 1, 1, 0}, {4, 1, 2, 0}, {4, 1, 2, 1}};
    L->n = 0;
    if (n < 4096) return 0;
    int64_t near[256];
    uint64_t *const bits = malloc((sizeof(uint64_t) << R2A_HB) / 64);
    R2ACount r, first;
    uint32_t some = 1;
    while (n / some > R2A_ROUGH) some *= 2;
    double best = 0;
    for (int q = 0; q < (int)(sizeof shapes / sizeof *shapes); q++) {
        R2A t = shapes[q];
        r2a_look(b, n, some, &t, NULL, bits, &r);
        int any = 0;
        // Both numbers are of a sample, and among so many bytes and shapes some differ by chance: four times what is usual is none. (A recording took 19% more without that.)
        #define MAY(c) (r.more[c] >= 16 && r.more[c] * r.more[c] >= 16 * r.seen[c])
        for (int c = 0; c < 256; c++) any |= MAY(c);
        if (!any) continue;                                  // as in most data
        r2a_near(b, n, &t, 1 << 15, near);
        for (int c = 0; c < 256; c++) if (MAY(c) && r.more[c] * some * 8 >= near[c]) t.mask[c >> 3] |= 1 << (c & 7);
        #undef MAY
        const double is = r2a_range(&r, n, &t);
        if (is > best) { best = is; L->t[0] = t; L->n = 1; first = r; }
    }
    if (L->n) {
        R2A t = L->t[0];
        uint32_t only[256];
        int64_t all = 0;
        r2a_near(b, n, &t, 1 << 17, near);
        for (int c = 0; c < 256; c++) {
            const double d = (double)first.more[c] + 2 * sqrt((double)first.seen[c]);           // at the most
            only[c] = d * some >= 32 && d * some * 12 >= near[c];
            if (only[c]) all += near[c];
        }
        for (some = 1; all / some > R2A_FINE; some *= 2) {}
        r2a_look(b, n, some, &t, only, bits, &r);
        memset(t.mask, 0, sizeof t.mask);
        for (int c = 0; c < 256; c++) {
            const int64_t d = r.more[c];
            if (only[c] && d >= 16 && d * some >= 32 && d * some * 12 >= near[c] && (some == 1 || d * d >= 9 * r.seen[c])) t.mask[c >> 3] |= 1 << (c & 7);
        }
        const double is = r2a_range(&r, n, &t);
        if (is > 0) { best = is; L->t[0] = t; }
        *rate = best;
    }
    free(bits);
    return L->n;
}
