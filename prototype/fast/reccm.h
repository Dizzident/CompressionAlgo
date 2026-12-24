// A context-mixing coder for bytes in records of R bytes. Each bit is predicted from two contexts,
// both with the byte's column: the byte at the same place in the record before, and the byte just
// before. The mixer's weights are kept apart for each column, so that it
// learns which columns are noise; a column that the predictor codes at more than 8 bits a byte is then
// sent as it is. Tried and dropped, on a star catalog: order 1 to 3, the column with the bytes two
// records up, the byte above with the one before it. Each cost time and made it larger.
#pragma once
#include "bwtcm.h"
#include "dc.h"

#define RC_NIN 3             // two contexts and a bias
#define RC_COLS 64           // records longer than this share the last columns' weights

#ifndef RC_TB
#define RC_TB 18
#endif
typedef struct {
    Ctr *t;                  // buckets of 16 counters, one for each context and nibble
    uint32_t tmask;          // the buckets' count - 1
    int32_t w[256 * RC_COLS * RC_NIN];
    int32_t cost[RC_COLS];   // each column's recent cost, 256ths of a bit a byte
} RecCM;

static int16_t RC_COST[4096];   // -log2(p / 4096) in 256ths of a bit

static void reccm_tables(void) {
    for (int p = 1; p < 4096; p++) RC_COST[p] = (int16_t)lrint(-256.0 * log2(p / 4096.0));
}

static void reccm_init(RecCM *m, int64_t n) {
    int b = ilog2u((uint64_t)(n > 1 ? n : 1)) + 1;   // about 2n buckets, at most 2^18 (16 MB)
    b = b < 10 ? 10 : b > RC_TB ? RC_TB : b;
    m->tmask = (1u << b) - 1;
    m->t = malloc(sizeof(Ctr) * 16 << b);
    for (int64_t i = 0; i < (int64_t)16 << b; i++) m->t[i] = CTR_INIT;
    for (int i = 0; i < 256 * RC_COLS * RC_NIN; i++) m->w[i] = i % RC_NIN == RC_NIN - 1 ? 0 : (1 << 16) / 2;
    for (int j = 0; j < RC_COLS; j++) m->cost[j] = 7 * 256;
}

static inline uint32_t rc_hash(uint32_t a, uint32_t b) {
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA6Bu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 13;
    return h;
}

// The hashes that byte i's counters are found by, for its first half and, if `byte` is known, its second.
static inline void rc_slots(const uint8_t *buf, int64_t i, int col, int R, uint32_t g[2][2], int byte) {
    const uint32_t c1 = i ? buf[i - 1] : 0, up = i >= R ? buf[i - R] : 0;
    g[0][0] = rc_hash(3, (uint32_t)col | up << 16); g[0][1] = rc_hash(6, (uint32_t)col | c1 << 16);
    if (byte >= 0) for (int k = 0; k < 2; k++) g[1][k] = rc_hash(g[0][k], 16u | (uint32_t)byte >> 4);
}

#ifndef RC_AHEAD
#define RC_AHEAD 6
#endif
// Codes the n bytes of buf, or decodes them into it, in records of R >= 1 bytes.
#ifndef RC_A
#define RC_A 255
#endif
#ifndef RC_B
#define RC_B 255
#endif
#ifndef RC_L0
#define RC_L0 48
#endif
#ifndef RC_L1
#define RC_L1 0
#endif
#ifndef RC_LC
#define RC_LC 65536
#endif
static __attribute__((always_inline)) inline void reccm_run_way(Coder *coder, uint8_t *buf, int64_t n, int R, const int dec) {
    Coder local = *coder, *const c = &local;      // in registers
    local.dec = dec;
    RecCM *m = malloc(sizeof *m);
    reccm_init(m, n);
    enum { AHEAD = RC_AHEAD };
    uint32_t at[AHEAD][2][2];
    int col = 0, rate = 48;
    int64_t rec = 0;
    for (int64_t i = 0; i < n; i++) {
        int byte = c->dec ? 0 : buf[i], c0 = 1;
        if (!(i & 255)) { rate = cooled(RC_L0, RC_L1, RC_LC, i); if (coder_over(c)) break; }
        int cs = col < RC_COLS ? col : RC_COLS - 1;
        // when encoding, the bytes to come are known: their counters are sent for early
        const int known = !c->dec && i >= AHEAD - 1;
        if (!c->dec && i + AHEAD - 1 < n) {
            const int64_t j = i + AHEAD - 1;
            uint32_t (*q)[2] = at[j % AHEAD];
            rc_slots(buf, j, (int)(j % R), R, q, buf[j]);
            for (int k = 0; k < 4; k++) __builtin_prefetch(&m->t[(size_t)(q[k >> 1][k & 1] & m->tmask) << 4], 1);
        }
        // A column of noise goes as it is, but every 8th record still goes through the predictor, to
        // see whether that has changed.
        if (m->cost[cs] > 8 * 256 && (rec & 7)) {
            c0 = code_byte(c, byte);
            buf[i] = (uint8_t)c0;
            if (++col == R) { col = 0; rec++; }
            continue;
        }
        uint32_t (*g)[2] = at[i % AHEAD];
        if (c->dec || !known) rc_slots(buf, i, col, R, g, c->dec ? -1 : byte);
        int bits = 0;
        for (int nib = 0; nib < 2; nib++) {
            Ctr *base[2];
            for (int k = 0; k < 2; k++) {
                const uint32_t h = nib && c->dec ? rc_hash(g[0][k], (uint32_t)c0) : g[nib][k];
                base[k] = &m->t[(size_t)(h & m->tmask) << 4];
                if (c->dec) __builtin_prefetch(base[k]);
            }
            for (int b = 0; b < 4; b++) {
                int node = nib ? (1 << b) | (c0 & ((1 << b) - 1)) : c0;
                Ctr *s0 = &base[0][node], *s1 = &base[1][node];
                int st[RC_NIN] = {STRETCH[ctr_p(*s0)], STRETCH[ctr_p(*s1)], 256};
                int32_t *w = &m->w[((uint32_t)c0 * RC_COLS + (uint32_t)cs) * RC_NIN];
                int64_t dot = (int64_t)w[0] * st[0] + (int64_t)w[1] * st[1] + (int64_t)w[2] * st[2];
                int dx = (int)(dot >> 16);
                dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
                int p = squash(dx);
                const int pf = p < 1 ? 1 : p > 4095 ? 4095 : p;
                int bit = code(c, (byte >> (7 - nib * 4 - b)) & 1, pf);
                bits += RC_COST[bit ? pf : 4096 - pf];
                int err = ((bit << 12) - p) * rate;
                for (int k = 0; k < RC_NIN; k++) w[k] += (st[k] * err) >> 14;
                ctr_upd(s0, bit, RC_A);
                ctr_upd(s1, bit, RC_B);
                c0 = c0 << 1 | bit;
            }
        }
        buf[i] = (uint8_t)c0;
        m->cost[cs] += (bits - m->cost[cs]) >> 3;
        if (++col == R) { col = 0; rec++; }
    }
    free(m->t);
    free(m);
    *coder = local;
}
static void reccm_run(Coder *c, uint8_t *buf, int64_t n, int R) { if (c->dec) reccm_run_way(c, buf, n, R, 1); else reccm_run_way(c, buf, n, R, 0); }
