// The binary arithmetic coder and the adaptive coder for residuals, shared by every fast path.
// The coder is the one proved in engine/coder: 32 bits, carry-less, one byte to end the stream.
#pragma once
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    uint32_t x1, x2, x;
    uint8_t *out;
    const uint8_t *in;
    int64_t o, ip, inlen;
    int dec;
} Coder;

static inline void coder_init_enc(Coder *c, uint8_t *out) {
    *c = (Coder){0, 0xffffffffu, 0, out, NULL, 0, 0, 0, 0};
}

static inline void coder_init_dec(Coder *c, const uint8_t *in, int64_t len) {
    *c = (Coder){0, 0xffffffffu, 0, NULL, in, 0, 0, len, 1};
    for (int k = 0; k < 4; k++) c->x = (c->x << 8) | (c->ip < c->inlen ? c->in[c->ip++] : 0);
}

static inline int64_t coder_finish(Coder *c) {
    c->out[c->o++] = (uint8_t)((c->x1 >> 24) + 1);
    return c->o;
}

// Codes one bit with p, the 12-bit probability that it is 1. When decoding, `bit` is ignored.
static inline int code(Coder *c, int bit, int p) {
    const uint32_t x1 = c->x1, x2 = c->x2, xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)p) >> 12);
    if (c->dec) bit = c->x <= xmid;
    // No branch depends on the bit, which would often be mispredicted.
    const uint32_t is = 0u - (uint32_t)(bit != 0);
    const uint32_t hi = (xmid & is) | (x2 & ~is), lo = (x1 & is) | ((xmid + 1) & ~is);
    const int k = __builtin_clz((lo ^ hi) | 1) & 24;  // the leading bits that are settled, in whole bytes: 0 to 3
    if (c->dec) {
        if (k) {
            uint32_t x = c->x;
            for (int b = 0; b < k; b += 8) x = x << 8 | (c->ip < c->inlen ? c->in[c->ip++] : 0);
            c->x = x;
        }
    } else {
        const uint32_t v = __builtin_bswap32(hi);
        memcpy(c->out + c->o, &v, 4);
        c->o += k >> 3;
    }
    c->x1 = lo << k;
    c->x2 = hi << k | ((1u << k) - 1);
    return bit;
}

// Codes a bit with an adaptive 16-bit probability.
static inline int code_p(Coder *c, int bit, uint16_t *s, int rate) {
    int p = *s >> 4;
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    if (bit) *s += (65535 - *s) >> rate; else *s -= *s >> rate;
    return bit;
}

static inline int ilog2u(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }

static inline uint64_t zigzag(int64_t v) { return v >= 0 ? (uint64_t)v << 1 : ((uint64_t)(-(v + 1)) << 1) | 1; }
static inline int64_t unzigzag(uint64_t u) { return (u & 1) ? -(int64_t)(u >> 1) - 1 : (int64_t)(u >> 1); }

// ---------------------------------------------------------------- residuals
// A value u is sent as its bit length k (0..63), by a binary tree whose probabilities depend on a
// context, then the two bits below the leading one with adaptive probabilities, then the rest as
// they are. The probabilities start where a geometric distribution around the context would put them.
#define RES_CTX 64
typedef struct {
    uint16_t len[RES_CTX][64];
    uint16_t top[RES_CTX][64][4];
} Res;

static inline void res_init(Res *r) {
    for (int i = 0; i < RES_CTX; i++) {
        for (int node = 1; node < 64; node++) {
            // the lengths below `node`'s subtree: is the next bit of k a 1, if k is near i?
            int depth = 31 - __builtin_clz((unsigned)node), lo = (node - (1 << depth)) << (6 - depth);
            int mid = lo + (1 << (5 - depth));   // the smallest k with this bit set
            int p = mid <= i ? 40000 : mid <= i + 1 ? 20000 : 6000;
            r->len[i][node] = (uint16_t)p;
        }
        for (int j = 0; j < 64; j++) for (int k = 0; k < 4; k++) r->top[i][j][k] = 30000;
    }
}

static inline uint64_t res_code(Res *r, Coder *c, int ctx, uint64_t u) {
    uint16_t *t = r->len[ctx];
    int k = c->dec ? 0 : ilog2u(u);
    int node = 1;
    for (int b = 5; b >= 0; b--) node = (node << 1) | code_p(c, (k >> b) & 1, &t[node], 4);
    k = node - 64;
    uint64_t v = 0;
    if (k > 0) {
        v = 1;
        int below = k - 1, adapt = below < 2 ? below : 2;
        for (int i = 0; i < adapt; i++) {
            int b = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code_p(c, b, &r->top[ctx][k][(i << 1) | (int)(v & 1)], 5);
        }
        for (int i = adapt; i < below; i++) {
            int b = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code(c, b, 2048);
        }
    }
    return v;
}
