// The coder for Burrows-Wheeler output: a byte is sent as "is it the last byte?", then "is it the
// one before?", then if neither, by its 8 bits with a small context-mixing predictor.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "coder.h"

// A counter that adapts fast while it has seen little: 22 bits of probability over 10 bits of
// count. Its rate is 1/(n + 1.5) until n reaches the limit.
typedef uint32_t Ctr;
#define CTR_INIT (1u << 31)
static int32_t RECIP[1024];
static inline int ctr_p(Ctr s) { return (int)(s >> 20); }   // 12 bits
static inline void ctr_upd(Ctr *s, int bit, int limit) {
    int n = (int)(*s & 1023);
    int32_t p = (int32_t)(*s >> 10), target = bit ? (1 << 22) - 1 : 0;
    p += (int32_t)(((int64_t)(target - p) * RECIP[n]) >> 16);
    if (n < limit) n++;
    *s = (uint32_t)p << 10 | (uint32_t)n;
}

// ---------------------------------------------------------------- logistic mixing
static int16_t STRETCH[4096];
static int16_t SQUASH_T[4096];   // squash of (i - 2048) / 256 * ... see squash()

static int squash(int d) {        // d in [-2047, 2047], 8 fractional bits; returns 12-bit probability
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return SQUASH_T[d + 2048];
}

static void bwtcm_tables(void) {
    for (int i = 0; i < 4096; i++) {
        double x = (i - 2048) / 256.0;
        int v = (int)(4096.0 / (1.0 + exp(-x)));
        SQUASH_T[i] = (int16_t)(v > 4095 ? 4095 : v < 1 ? 1 : v);
    }
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
        int v = squash(x);
        for (int j = pi; j <= v; j++) STRETCH[j] = (int16_t)x;
        pi = v + 1;
    }
    for (int j = pi; j < 4096; j++) STRETCH[j] = 2047;
    for (int n = 0; n < 1024; n++) RECIP[n] = (int32_t)(65536.0 / (n + 1.5));
}

// ---------------------------------------------------------------- the predictor of BWT output
#ifndef LIM1
#define LIM1 30
#endif
#ifndef LIM2
#define LIM2 30
#endif
#ifndef LIMR
#define LIMR 60
#endif
// Order 0 and a slow order 1 were inputs too; the mixer did better without them.
#define NIN 4
#define O2BITS 15
typedef struct {
    Ctr o1f[256 * 256];                         // order 1, adapting by count
    Ctr o2[(1 << O2BITS) * 16];                 // order 2, hashed with the nibble
    Ctr run[32 * 256 * 2];                      // run length of the last byte, and does the bit match it
    int32_t w[256 * NIN];
    uint16_t apm[256 * 33];
} Predictor;

static void predictor_init(Predictor *m) {
    for (int i = 0; i < 65536; i++) m->o1f[i] = CTR_INIT;
    for (int i = 0; i < (1 << O2BITS) * 16; i++) m->o2[i] = CTR_INIT;
    for (int i = 0; i < 32 * 256 * 2; i++) m->run[i] = CTR_INIT;
    for (int i = 0; i < 256 * NIN; i++) m->w[i] = (1 << 16) / 4;
    for (int c = 0; c < 256; c++)
        for (int j = 0; j < 33; j++) m->apm[c * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
}

static inline void upd(uint16_t *s, int bit, int rate) {
    if (bit) *s += (65535 - *s) >> rate; else *s -= *s >> rate;
}

// Codes one byte by its 8 bits. c1 and c2 are the two bytes before it, and run counts how many
// times in a row c1 has come.
static inline int bit_full(Predictor *m, Coder *c, int byte, int c1, int c2, int run) {
    int c0 = 1;
    int rq = run > 31 ? 31 : run;
    Ctr *t1f = &m->o1f[c1 << 8];
    uint32_t h2 = (uint32_t)((c2 << 8 | c1) * 2654435761u) >> 16;
    for (int b = 7; b >= 0; b--) {
        int expect = (c1 >> b) & 1;
        int prefix_ok = (c0 ^ (0x100 | c1) >> (b + 1)) == 0;   // so far equal to the last byte
        Ctr *sf = &t1f[c0];
        // the known bits of the current nibble behind a leading 1, and for the low nibble the high one
        int nib = c0, hsel = 0;
        if (b < 4) {
            nib = (c0 & ((1 << (3 - b)) - 1)) | (1 << (3 - b));
            hsel = ((c0 >> (3 - b)) & 15) + 1;
        }
        Ctr *s2 = &m->o2[((h2 + hsel * 0x9E37u) & ((1 << O2BITS) - 1)) * 16 + nib];
        Ctr *sr = &m->run[(rq * 256 + (prefix_ok ? 255 : c0 & 255)) * 2 + expect];
        int st[NIN] = {STRETCH[ctr_p(*sf)], STRETCH[ctr_p(*s2)], STRETCH[ctr_p(*sr)], 256}, ni = NIN;
        int32_t *w = &m->w[c0 * NIN];
        int64_t dot = 0;
        for (int k = 0; k < ni; k++) dot += (int64_t)w[k] * st[k];
        int dx = (int)(dot >> 16);
        dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
        int pm = squash(dx);
        int sx = dx + 2048;
        int lo = sx >> 7, wt = sx & 127;
        uint16_t *a = &m->apm[c1 * 33 + lo];
        int pa = (a[0] * (128 - wt) + a[1] * wt) >> 11;
        int p = (pm + 3 * pa) >> 2;
        p = p < 1 ? 1 : p > 4095 ? 4095 : p;
        int bit = code(c, (byte >> b) & 1, p);
        int err = ((bit << 12) - pm) * 6;
        for (int k = 0; k < ni; k++) w[k] += (st[k] * err) >> 10;
        ctr_upd(sf, bit, LIM1);
        ctr_upd(s2, bit, LIM2);
        ctr_upd(sr, bit, LIMR);
        upd(&a[0], bit, 6);
        upd(&a[1], bit, 6);
        c0 = (c0 << 1) | bit;
    }
    return c0 & 255;
}

// ---------------------------------------------------------------- a tree over the bytes
// The bytes that the rank flags leave go down a binary tree shaped by their counts (Huffman), so a
// common byte takes few decisions. Nodes are grouped four levels at a time, like nibbles, so that
// the order-2 counters of a group share a cache line.
#define TREE_MAXLEN 15
typedef struct {
    int16_t child[256][2];     // >= 0: an internal node; < 0: the leaf of byte -1 - v
    int16_t pair[256][2];      // for a node over exactly two leaves, their bytes; else -1
    uint8_t len[256];          // code length of each byte, 0 if it is never coded
    uint32_t code[256];
    uint8_t loc[256];          // place in its group of 4 levels, 1..15
    int16_t sid[256];          // the group: its top node
    int16_t up[256];           // the node above each leaf, by byte; -1 if the byte has none
    int16_t nup[256];          // the node above each internal node; -1 for the root
    // Each child packed for one load: bits 0-7 its node or byte, bit 8 set for a leaf, bits 9-12
    // its place in its group, bits 13-27 its group's offset in the order-2 table.
    uint32_t next[256][2];
    uint32_t root;
} Tree;

static inline uint32_t tree_pack(const Tree *T, int ch) {
    if (ch < 0) return 256u | (uint32_t)(-1 - ch);
    uint32_t sm = ((uint32_t)(T->sid[ch] + 1) * 0x9E37u) & ((1u << O2BITS) - 1);
    return (uint32_t)ch | (uint32_t)T->loc[ch] << 9 | sm << 13;
}

// Code lengths for counts, at most TREE_MAXLEN; flattens the counts until they fit.
static void tree_lengths(const int64_t *count, uint8_t *len) {
    int64_t c[256];
    for (int i = 0; i < 256; i++) c[i] = count[i];
    for (;;) {
        int64_t w[512];
        int par[512], alive[512], nn = 0, sym[256], ns = 0;
        for (int i = 0; i < 256; i++) if (c[i] > 0) { sym[ns] = i; w[nn] = c[i]; alive[nn] = 1; par[nn] = -1; nn++; ns++; }
        memset(len, 0, 256);
        if (ns == 0) return;
        if (ns == 1) { len[sym[0]] = 1; return; }
        int left = ns;
        while (left > 1) {
            int a = -1, b = -1;
            for (int i = 0; i < nn; i++) if (alive[i]) {
                if (a < 0 || w[i] < w[a]) { b = a; a = i; }
                else if (b < 0 || w[i] < w[b]) b = i;
            }
            alive[a] = alive[b] = 0;
            w[nn] = w[a] + w[b]; alive[nn] = 1; par[nn] = -1;
            par[a] = par[b] = nn;
            nn++;
            left--;
        }
        int top = 0;
        for (int i = 0; i < ns; i++) {
            int d = 0;
            for (int j = i; par[j] >= 0; j = par[j]) d++;
            len[sym[i]] = (uint8_t)d;
            top = d > top ? d : top;
        }
        if (top <= TREE_MAXLEN) return;
        for (int i = 0; i < 256; i++) if (c[i] > 0) c[i] = (c[i] >> 1) | 1;
    }
}

// The canonical codes for the lengths, and the tree they make.
static void tree_build(Tree *T, const uint8_t *len) {
    memcpy(T->len, len, 256);
    int first = -1;
    for (int i = 0; i < 256; i++) if (len[i] && first < 0) first = i;
    if (first < 0) first = 0;
    for (int n = 0; n < 256; n++) {
        T->child[n][0] = T->child[n][1] = (int16_t)(-1 - first);
        T->pair[n][0] = T->pair[n][1] = -1;
    }
    uint32_t code = 0;
    int nodes = 1, prev = 0;
    for (int i = 0; i < 256; i++) T->up[i] = T->nup[i] = -1;
    T->loc[0] = 1; T->sid[0] = 0;
    for (int l = 1; l <= TREE_MAXLEN; l++)
        for (int b = 0; b < 256; b++) {
            if (len[b] != l) continue;
            code <<= (l - prev);
            prev = l;
            T->code[b] = code;
            int n = 0;
            for (int d = 0; d < l; d++) {
                int bit = (code >> (l - 1 - d)) & 1;
                if (d == l - 1) { T->child[n][bit] = (int16_t)(-1 - b); T->up[b] = (int16_t)n; break; }
                if (T->child[n][bit] < 0 || T->child[n][bit] == -1 - first) {
                    int m = nodes++;
                    T->child[n][bit] = (int16_t)m;
                    T->nup[m] = (int16_t)n;
                    int dd = d + 1;
                    T->sid[m] = dd % 4 == 0 ? (int16_t)m : T->sid[n];
                    T->loc[m] = dd % 4 == 0 ? 1 : (uint8_t)(T->loc[n] * 2 + bit);
                }
                n = T->child[n][bit];
            }
            code++;
        }
    for (int n = 0; n < nodes; n++)
        for (int b = 0; b < 2; b++) T->next[n][b] = tree_pack(T, T->child[n][b]);
    T->root = tree_pack(T, 0);
    for (int n = 0; n < nodes; n++)
        if (T->child[n][0] < 0 && T->child[n][1] < 0) {
            T->pair[n][0] = (int16_t)(-1 - T->child[n][0]);
            T->pair[n][1] = (int16_t)(-1 - T->child[n][1]);
        }
}

// Whether every byte under a child is one of the two excluded ones.
static inline int tree_excluded(const Tree *T, int ch, int x0, int x1) {
    if (ch < 0) { int b = -1 - ch; return b == x0 || b == x1; }
    int p = T->pair[ch][0], q = T->pair[ch][1];
    return p >= 0 && (p == x0 || p == x1) && (q == x0 || q == x1);
}

// Codes a byte that is neither x0 (the last byte, c1) nor x1 down the tree. c2 is the byte before
// c1, and run counts how many times in a row c1 has come.
static inline int bit_tree(Predictor *m, Coder *c, const Tree *T, int byte, int c1, int c2, int x1, int run) {
    int rq = run > 31 ? 31 : run;
    Ctr *t1f = &m->o1f[c1 << 8];
    uint32_t h2 = (uint32_t)((c2 << 8 | c1) * 2654435761u) >> 16;
    int lb = c->dec ? 0 : T->len[byte];
    uint32_t cb = c->dec ? 0 : T->code[byte];
    int l1 = T->len[c1];
    uint32_t k1 = T->code[c1];
    int d = 0, prefix_ok = l1 > 0;
    uint32_t cur = T->root;
    // The nodes where a decision is known: above the leaf of c1, above that of x1, and above a node
    // whose two leaves are c1 and x1.
    int f0 = T->up[c1], f1 = T->up[x1], f2 = -1;
    if (f0 >= 0 && f0 == f1) { f2 = T->nup[f0]; f0 = f1 = -2; }
    for (;;) {
        int bit, n = (int)(cur & 255);
        if (n == f0 || n == f1 || n == f2) bit = tree_excluded(T, T->child[n][0], c1, x1);
        else {
            int expect = prefix_ok ? (int)((k1 >> (l1 - 1 - d)) & 1) : 0;
            Ctr *sf = &t1f[n];
            Ctr *s2 = &m->o2[((h2 + (cur >> 13)) & ((1 << O2BITS) - 1)) * 16 + ((cur >> 9) & 15)];
            Ctr *sr = &m->run[(rq * 256 + (prefix_ok ? 255 : n)) * 2 + expect];
            int st[NIN] = {STRETCH[ctr_p(*sf)], STRETCH[ctr_p(*s2)], STRETCH[ctr_p(*sr)], 256};
            int32_t *w = &m->w[n * NIN];
            int64_t dot = 0;
            for (int k = 0; k < NIN; k++) dot += (int64_t)w[k] * st[k];
            int dx = (int)(dot >> 16);
            dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
            int pm = squash(dx);
            int sx = dx + 2048;
            int lo = sx >> 7, wt = sx & 127;
            uint16_t *a = &m->apm[c1 * 33 + lo];
            int pa = (a[0] * (128 - wt) + a[1] * wt) >> 11;
            int p = (pm + 3 * pa) >> 2;
            p = p < 1 ? 1 : p > 4095 ? 4095 : p;
            bit = code(c, c->dec ? 0 : (int)((cb >> (lb - 1 - d)) & 1), p);
            int err = ((bit << 12) - pm) * 6;
            for (int k = 0; k < NIN; k++) w[k] += (st[k] * err) >> 10;
            ctr_upd(sf, bit, LIM1);
            ctr_upd(s2, bit, LIM2);
            ctr_upd(sr, bit, LIMR);
            upd(&a[0], bit, 6);
            upd(&a[1], bit, 6);
        }
        uint32_t nx = T->next[n][bit];
        if (prefix_ok) prefix_ok = d + 1 < l1 && (int)((k1 >> (l1 - 1 - d)) & 1) == bit;
        d++;
        if (nx & 256) return (int)(nx & 255);
        cur = nx;
    }
}

// Counts the bytes that the rank flags leave, as rank_code will meet them.
static void tree_count(const uint8_t *buf, int64_t n, int64_t *count) {
    int m0 = 0, m1 = 1;
    for (int64_t i = 0; i < n; i++) {
        int b = buf[i];
        if (b == m0) continue;
        if (b == m1) { m1 = m0; m0 = b; continue; }
        count[b]++;
        m1 = m0;
        m0 = b;
    }
}

// Codes the n bytes of `buf` (encoding) or fills them (decoding), each by its 8 bits.
static void predictor_code(Predictor *m, Coder *c, uint8_t *buf, int64_t n) {
    int c1 = 0, c2 = 0, run = 0;
    for (int64_t i = 0; i < n; i++) {
        int byte = bit_full(m, c, c->dec ? 0 : buf[i], c1, c2, run);
        if (c->dec) buf[i] = (uint8_t)byte;
        run = byte == c1 ? run + 1 : 0;
        c2 = c1;
        c1 = byte;
    }
}

// ---------------------------------------------------------------- the rank predictor
// Most bytes of BWT output repeat one of the last two distinct bytes. A byte is sent as: is it the
// last byte? If not, is it the one before? If not, its 8 bits by the predictor above. Each question is
// one binary decision, so a run costs one decision a byte, and the slow predictor runs on few bytes.
typedef struct {
    Predictor full;
    const Tree *tree;             // if set, the bytes that the flags leave go down this tree
    Ctr r0[32 * 256 * 4];         // is it m0: by run length, m0 and the last two answers
    Ctr r0b[4096];                // the same question, by the last 12 answers
    Ctr r1[256 * 256];            // is it m1: by m0 and m1
    Ctr r1b[256];                 // the same question, by its last 8 answers
    Ctr r2[256 * 8];              // is it one of the next six most recent bytes: by m0, and the tree
    Ctr r2b[64 * 8];              // the same, by the last answers
    int32_t w0[32 * 3], w1[16 * 3];
    uint16_t apm0[32 * 33];
} Rank;

static void rank_init(Rank *k) {
    predictor_init(&k->full);
    k->tree = NULL;
    for (int i = 0; i < 32 * 256 * 4; i++) k->r0[i] = CTR_INIT;
    for (int i = 0; i < 4096; i++) k->r0b[i] = CTR_INIT;
    for (int i = 0; i < 65536; i++) k->r1[i] = CTR_INIT;
    for (int i = 0; i < 256; i++) k->r1b[i] = CTR_INIT;
    for (int i = 0; i < 256 * 8; i++) k->r2[i] = CTR_INIT;
    for (int i = 0; i < 64 * 8; i++) k->r2b[i] = CTR_INIT;
    for (int i = 0; i < 32 * 3; i++) k->w0[i] = (1 << 16) / 2;
    for (int i = 0; i < 16 * 3; i++) k->w1[i] = (1 << 16) / 2;
    for (int c = 0; c < 32; c++)
        for (int j = 0; j < 33; j++) k->apm0[c * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
}


typedef struct {
    int m0, m1, run, c2, hist, h1, h2;
    uint8_t mtf[8];   // the last 8 distinct bytes, the latest first: mtf[0] = m0, mtf[1] = m1
} RankState;

// Codes a decision with two counters, averaged in the stretched domain.
static inline int code2(Coder *c, int bit, Ctr *a, Ctr *b, int la, int lb) {
    int p = squash((STRETCH[ctr_p(*a)] + STRETCH[ctr_p(*b)]) >> 1);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    ctr_upd(a, bit, la);
    ctr_upd(b, bit, lb);
    return bit;
}

static inline void mtf_push(RankState *s, int byte) {
    int r = 7;
    for (int j = 0; j < 8; j++) if (s->mtf[j] == byte) { r = j; break; }
    for (int j = r; j > 0; j--) s->mtf[j] = s->mtf[j - 1];
    s->mtf[0] = (uint8_t)byte;
}

static inline void rank_byte(Rank *k, RankState *s, Coder *c, uint8_t *buf, int64_t i) {
    int byte = c->dec ? 0 : buf[i];
    int rq = s->run > 31 ? 31 : s->run, m0 = s->m0, m1 = s->m1;
    Ctr *a = &k->r0[(rq * 256 + m0) * 4 + (s->hist & 3)], *b = &k->r0b[s->hist & 4095];
    int st[3] = {STRETCH[ctr_p(*a)], STRETCH[ctr_p(*b)], 256};
    int32_t *w = &k->w0[rq * 3];
    int64_t dot = (int64_t)w[0] * st[0] + (int64_t)w[1] * st[1] + (int64_t)w[2] * st[2];
    int dx = (int)(dot >> 16);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    int pm = squash(dx);
    int sx = dx + 2048, lo = sx >> 7, wt = sx & 127;
    uint16_t *ap = &k->apm0[rq * 33 + lo];
    int p = (pm + 3 * ((ap[0] * (128 - wt) + ap[1] * wt) >> 11)) >> 2;
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    int is0 = code(c, byte == m0, p);
    int err = ((is0 << 12) - pm) * 6;
    for (int j = 0; j < 3; j++) w[j] += (st[j] * err) >> 10;
    ctr_upd(a, is0, 30);
    ctr_upd(b, is0, 60);
    upd(&ap[0], is0, 6);
    upd(&ap[1], is0, 6);
    s->hist = (int)((unsigned)s->hist << 1) | is0;
    if (is0) {
        byte = m0;
        s->run++;
    } else {
        Ctr *r1 = &k->r1[m0 << 8 | m1], *r1b = &k->r1b[s->h1 & 255];
        int s1[3] = {STRETCH[ctr_p(*r1)], STRETCH[ctr_p(*r1b)], 256};
        int32_t *w1 = &k->w1[(s->h1 & 15) * 3];
        int64_t d1 = (int64_t)w1[0] * s1[0] + (int64_t)w1[1] * s1[1] + (int64_t)w1[2] * s1[2];
        int p1 = squash((int)(d1 >> 16));
        p1 = p1 < 1 ? 1 : p1 > 4095 ? 4095 : p1;
        int is1 = code(c, byte == m1, p1);
        int e1 = ((is1 << 12) - p1) * 4;
        for (int j = 0; j < 3; j++) w1[j] += (s1[j] * e1) >> 10;
        ctr_upd(r1, is1, 30);
        ctr_upd(r1b, is1, 60);
        s->h1 = (int)((unsigned)s->h1 << 1) | is1;
        if (is1) byte = m1;
        else {
#ifdef RANK8
            // is it mtf[2..7]? which: 3 decisions down a tree of 8 leaves, 2..7 used
            int r = 8;
            if (!c->dec) for (int j = 2; j < 8; j++) if (s->mtf[j] == byte) { r = j; break; }
            int in8 = code2(c, r < 8, &k->r2[m0 * 8], &k->r2b[(s->h2 & 63) * 8], 30, 60);
            s->h2 = (s->h2 << 1) | in8;
            if (in8) {
                int node = 1, v = r - 2 + 2;   // 2..7 as leaves 2..7 of a tree over 0..7
                for (int bb = 2; bb >= 0; bb--) {
                    int bit = (v >> bb) & 1;
                    bit = code2(c, bit, &k->r2[m0 * 8 + node], &k->r2b[(s->h2 & 63) * 8 + node], 30, 60);
                    node = (node << 1) | bit;
                }
                byte = s->mtf[node - 8];
            } else
#endif
            byte = k->tree ? bit_tree(&k->full, c, k->tree, byte, m0, s->c2, m1, s->run)
                           : bit_full(&k->full, c, byte, m0, s->c2, s->run);
        }
        s->c2 = m0;
        s->m1 = m0;
        s->m0 = byte;
        s->run = 0;
        mtf_push(s, byte);
    }
    if (c->dec) buf[i] = (uint8_t)byte;
}

static void rank_code(Rank *k, Coder *c, uint8_t *buf, int64_t n) {
    RankState s = {0, 1, 0, 0, 0, 0, 0, {0, 1, 2, 3, 4, 5, 6, 7}};
    for (int64_t i = 0; i < n; i++) {
        if (!(i & 1023) && coder_over(c)) return;
        rank_byte(k, &s, c, buf, i);
    }
}

// Two independent segments in turn, so that the processor works on one while the other waits.
static void rank_code2(Rank *ka, Coder *ca, uint8_t *ba, int64_t na, Rank *kb, Coder *cb, uint8_t *bb, int64_t nb) {
    RankState sa = {0, 1, 0, 0, 0, 0, 0, {0, 1, 2, 3, 4, 5, 6, 7}}, sb = sa;
    int64_t both = na < nb ? na : nb;
    for (int64_t i = 0; i < both; i++) {
        if (!(i & 1023) && (coder_over(ca) || coder_over(cb))) return;
        rank_byte(ka, &sa, ca, ba, i);
        rank_byte(kb, &sb, cb, bb, i);
    }
    for (int64_t i = both; i < na; i++) { if (!(i & 1023) && coder_over(ca)) return; rank_byte(ka, &sa, ca, ba, i); }
    for (int64_t i = both; i < nb; i++) { if (!(i & 1023) && coder_over(cb)) return; rank_byte(kb, &sb, cb, bb, i); }
}

