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
static inline uint32_t r2a_hash(uint64_t x) {
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    return (uint32_t)(x >> (64 - R2A_HB));
}
static inline int r2a_seen(uint64_t *bits, uint64_t key) {
    uint32_t h = r2a_hash(key);
    int r = bits[h >> 6] >> (h & 63) & 1;
    bits[h >> 6] |= 1ull << (h & 63);
    return r;
}
// the fewest signed bits (in steps of 2, index (k - 8) / 2) that hold v as a W-bit number
static inline int r2a_kidx(uint32_t v, int W) {
    int32_t x = (int32_t)(v << (32 - W));          // the field's sign at bit 31
    uint32_t m = (uint32_t)(x ^ (x >> 31)) >> (32 - W);
    int bits = m ? 33 - __builtin_clz(m) : 1;       // with the sign bit
    return bits <= 8 ? 0 : (bits - 7) / 2;
}
#define R2A_NK 13   // k = 8, 10, ..., 32

// One pass: for each context byte and each range class of the field, how many more fields repeat
// an earlier one (with the same context) as value + position than as value. Positions p % s == ph
// in the windows [at[j], at[j] + len), all in one table, since a target may be named in two.
static void r2a_count(const uint8_t *b, int64_t n, const int64_t *at, int nw, int64_t len, int w, int be, int s, int ph,
                      uint64_t *bits, int64_t (*gain)[R2A_NK], int64_t *cnt) {
    int W = 8 * w;
    memset(bits, 0, (sizeof(uint64_t) << R2A_HB) / 64);
    for (int j = 0; j < nw; j++) {
        int64_t p0 = at[j] > 0 ? at[j] : 1;
        p0 += ((ph - p0) % s + s) % s;
        for (int64_t p = p0; p < at[j] + len && p + w <= n; p += s) {
            uint8_t c = b[p - 1];
            uint32_t v = r2a_get(b + p, w, be);
            uint32_t a = r2a_sext(v + (uint32_t)(p / s), W, W);
            int r = r2a_seen(bits, (uint64_t)c << 33 | v), q = r2a_seen(bits, (uint64_t)c << 33 | 1ull << 32 | a);
            cnt[c]++;
            if (q != r) gain[c][r2a_kidx(v, W)] += q - r;
        }
    }
}

// Learns a transform from a sample of the data: up to `most` bytes in R2A_WIN windows spread
// evenly over it. A context is kept if field + position repeats clearly more often than the field.
#ifndef R2A_MIN
#define R2A_MIN 500
#endif
#ifndef R2A_WIN
#define R2A_WIN 8
#endif
static int r2a_discover(const uint8_t *b, int64_t n, int64_t most, R2AList *L, double *rate) {
    const int verbose = 0;
    L->n = 0;
    int64_t sn = n < most ? n : most;
    if (sn < 4096) return 0;
    int nw = n <= most ? 1 : R2A_WIN;
    int64_t len = sn / nw, at[R2A_WIN];
    for (int j = 0; j < nw; j++) at[j] = nw == 1 ? 0 : (n - len) * j / (nw - 1);
    uint64_t *bits = malloc((sizeof(uint64_t) << R2A_HB) / 64);
    typedef struct { int w, be, s; } Shape;
    static const Shape shapes[] = {{4, 0, 1}, {4, 1, 1}, {2, 0, 1}, {2, 1, 1}, {4, 1, 2}};
    int nsh = sizeof shapes / sizeof shapes[0];
    double bestscore = 0;
    for (int q = 0; q < nsh; q++) {
        Shape sh = shapes[q];
        int W = 8 * sh.w, nk = (W - 8) / 2 + 1;
        for (int ph = 0; ph < sh.s; ph++) {
            int64_t gain[256][R2A_NK], cnt[256] = {0};
            memset(gain, 0, sizeof gain);
            r2a_count(b, n, at, nw, len, sh.w, sh.be, sh.s, ph, bits, gain, cnt);
            R2A t = {sh.w, sh.be, sh.s, ph, W};
            memset(t.mask, 0, 32);
            int64_t gk[R2A_NK] = {0}, m = 0;
            for (int c = 0; c < 256; c++) {
                int64_t d = 0;
                for (int j = 0; j < nk; j++) d += gain[c][j];
                // clearly more repeats as absolute values, for a good share of the fields
                if (cnt[c] >= 32 && d >= 16 && d * 8 >= cnt[c]) {
                    t.mask[c >> 3] |= 1 << (c & 7);
                    m++;
                    for (int j = 0; j < nk; j++) gk[j] += gain[c][j];
                }
            }
            if (!m) continue;
            // the range: the smallest k that keeps nearly all the gain, since a smaller range
            // changes fewer fields that are not references
            for (int j = 1; j < nk; j++) gk[j] += gk[j - 1];
            int64_t top = 0;
            for (int j = 0; j < nk; j++) top = gk[j] > top ? gk[j] : top;
            int bj = nk - 1;
            for (int j = 0; j < nk; j++) if (gk[j] * 100 >= top * 98) { bj = j; break; }
            t.k = 8 + 2 * bj;
            if (verbose) {
                fprintf(stderr, "r2a: w%d %s s%d ph%d: %lld contexts, gain %lld at k=%d of %lld sampled; contexts", sh.w,
                        sh.be ? "BE" : "LE", sh.s, ph, (long long)m, (long long)gk[bj], t.k, (long long)sn);
                for (int c = 0; c < 256; c++) if (t.mask[c >> 3] >> (c & 7) & 1) fprintf(stderr, " %02x", c);
                fprintf(stderr, "\n");
            }
            // worth it: at least 1 field in R2A_MIN sampled bytes gains a repeat
            if (gk[bj] * R2A_MIN >= sn && gk[bj] > bestscore) { bestscore = (double)gk[bj]; L->t[0] = t; L->n = 1; *rate = bestscore / (double)sn; }
        }
    }
    free(bits);
    return L->n;
}
