// Distance coding of BWT output: the other coder of the bwt path, which wins on most text.
//
// The output is read as runs of one byte. The decoder keeps the 256 byte values in the order in
// which they next occur, so at each run it knows the run's byte (the first in the order) and the
// next run's byte (the second). It is told only two numbers: after how many other bytes this one
// comes back (its rank, or never), and how long its run is. Each is a binary decision "is it 1?",
// then its bit length by unary, then the bits below the leading one; each decision is predicted by
// four counters, mixed: by byte, by the recent ranks and runs, by (byte, next byte), and by the
// decision alone. Where ranks run high, as in binary data, a rank is sent as 8 plain bits instead.
//
// The idea is that of distance coding (Binder) and of QLFC in bsc (Grebnov), which we measured at
// 4% to 6% smaller than the rank coder in bwtcm.h on text; this is our own model of it.
#pragma once
#include <immintrin.h>
#include "bwtcm.h"
#include "quick.h"

#define DC_RN 352    // rank decisions by byte: 0..89 by length, 96.. the plain bits
#define DC_LN 176    // run-length decisions by byte
#define DC_RM 41     // weight sets for ranks, by decision class
#define DC_LM 66     // and for runs
#define DC_NI 5      // four counters and a bias
#define DC_ESC 32    // the recent mean rank from which ranks go as plain bits

typedef struct {
    Ctr rc[256 * DC_RN], lc[256 * DC_LN];   // by byte: rows set up only for the bytes present
    Ctr rs[DC_RN], ls[DC_LN];               // by decision alone
    Ctr *rh, *lh;                           // hashed: by state, and by (byte, next byte)
    int hb;                                 // their size, 2^hb
    int32_t rw[DC_RM * 16 * DC_NI], lw[DC_LM * 16 * DC_NI];
} DC;

static inline uint32_t dc_h(uint32_t a, uint32_t b) {
    uint32_t h = (a + 0x9E3779B1u) * 0x85EBCA6Bu ^ (b * 0xC2B2AE35u);
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    return h ^ (h >> 13);
}

#ifndef DC_UNBORN
#include "born_dc.h"
#endif
#ifndef DC_SURE0
#define DC_SURE0 2      // how many decisions a prior counts for, in the counters by decision
#endif
#ifndef DC_SURE1
#define DC_SURE1 1      // and in those by byte
#endif
static void dc_init(DC *m, int64_t n) {
    int hb = ilog2u((uint64_t)n);
    hb = hb < 10 ? 10 : hb > 16 ? 16 : hb;
    if (!m->rh || m->hb != hb) {
        free(m->rh);
        free(m->lh);
        m->rh = malloc(sizeof(Ctr) << hb);
        m->lh = malloc(sizeof(Ctr) << hb);
        m->hb = hb;
    }
    for (int i = 0; i < 1 << hb; i++) m->rh[i] = m->lh[i] = CTR_INIT;
    for (int i = 0; i < DC_RN; i++) m->rs[i] = CTR_INIT;
    for (int i = 0; i < DC_LN; i++) m->ls[i] = CTR_INIT;
    for (int i = 0; i < DC_RM * 16 * DC_NI; i++) m->rw[i] = i % DC_NI == DC_NI - 1 ? 0 : (1 << 16) / 4;
    for (int i = 0; i < DC_LM * 16 * DC_NI; i++) m->lw[i] = i % DC_NI == DC_NI - 1 ? 0 : (1 << 16) / 4;
#ifndef DC_UNBORN
    for (int i = 0; i < DC_RN; i++) m->rs[i] = (Ctr)BORN_RS[i] << 16 | DC_SURE0;
    for (int i = 0; i < DC_LN; i++) m->ls[i] = (Ctr)BORN_LS[i] << 16 | DC_SURE0;
#ifndef DC_NOW
    for (int i = 0; i < DC_RM; i++) for (int j = 0; j < 16; j++) for (int k = 0; k < DC_NI; k++) m->rw[(i * 16 + j) * DC_NI + k] = BORN_RW[i][k];
    for (int i = 0; i < DC_LM; i++) for (int j = 0; j < 16; j++) for (int k = 0; k < DC_NI; k++) m->lw[(i * 16 + j) * DC_NI + k] = BORN_LW[i][k];
#endif
#endif
}
#ifdef DC_TRAIN
#include <stdio.h>
static void dc_dump(const DC *m) {
    FILE *f = fopen(getenv("DC_DUMP"), "ab");
    fwrite(m->rs, 4, DC_RN, f); fwrite(m->ls, 4, DC_LN, f); fwrite(m->rw, 4, DC_RM * 16 * DC_NI, f); fwrite(m->lw, 4, DC_LM * 16 * DC_NI, f); fclose(f);
}
#endif

static DC *dc_new(void) { return calloc(1, sizeof(DC)); }
static void dc_free(DC *m) {
    if (!m) return;
    free(m->rh);
    free(m->lh);
    free(m);
}

// One decision: four counters and a bias, mixed by the weights w. The weights learn slowly: on
// BWT output a fast mixer follows noise (a rate 4 times higher cost 4% on dickens).
#ifndef DC_LA
#define DC_LA 22
#endif
#ifndef DC_LB
#define DC_LB 250
#endif
#ifndef DC_LD
#define DC_LD 30
#endif
#ifndef DC_LE
#define DC_LE 10
#endif
#ifndef DC_L0
#define DC_L0 22
#endif
#ifndef DC_L1
#define DC_L1 0
#endif
#ifndef DC_LC
#define DC_LC 4096
#endif
// A mixer learns fast at first, then slower: 16 times the rate after i steps.
static inline int cooled(int last, int more, int64_t half, int64_t i) { return last + (int)(more * half / (half + i)); }
static inline int dc_bit_at(Coder *c, int bit, Ctr *a, Ctr *b, Ctr *d, Ctr *e, int32_t *w, int rate) {
#if defined(__AVX512VL__) && defined(__AVX512F__) && !defined(DC_PLAIN)
    // the same, four at a time
    const __m128i s = _mm_set_epi32((int)*e, (int)*d, (int)*b, (int)*a);
    const uint32_t pa = *a >> 20, pb = *b >> 20, pd = *d >> 20, pe = *e >> 20;
    const __m128i sv = _mm_set_epi32(STRETCH[pe], STRETCH[pd], STRETCH[pb], STRETCH[pa]), wv = _mm_loadu_si128((const __m128i *)w);
    const __m256i pr = _mm256_mul_epi32(_mm256_cvtepi32_epi64(sv), _mm256_cvtepi32_epi64(wv));
    const __m128i h2 = _mm_add_epi64(_mm256_castsi256_si128(pr), _mm256_extracti128_si256(pr, 1));
    int dx = (int)((_mm_cvtsi128_si64(h2) + _mm_extract_epi64(h2, 1) + (int64_t)w[4] * 256) >> 16);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    int p = SQUASH_T[dx + 2048];
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    const int err = ((bit << 12) - p) * rate;
    _mm_storeu_si128((__m128i *)w, _mm_add_epi32(wv, _mm_srai_epi32(_mm_mullo_epi32(sv, _mm_set1_epi32(err)), 16)));
    w[4] += (256 * err) >> 16;
    const __m128i cnt = _mm_and_si128(s, _mm_set1_epi32(1023)), prob = _mm_srli_epi32(s, 10);
    const __m128i r = _mm_set_epi32(RECIP[*e & 1023], RECIP[*d & 1023], RECIP[*b & 1023], RECIP[*a & 1023]);
    const __m256i mv = _mm256_srai_epi64(_mm256_mul_epi32(_mm256_cvtepi32_epi64(_mm_sub_epi32(_mm_set1_epi32(bit ? (1 << 22) - 1 : 0), prob)), _mm256_cvtepi32_epi64(r)), 16);
    const __m128i np = _mm_add_epi32(prob, _mm256_cvtepi64_epi32(mv));
    const __m128i lim = _mm_setr_epi32(DC_LA, DC_LB, DC_LD, DC_LE), nn = _mm_sub_epi32(cnt, _mm_cmplt_epi32(cnt, lim));
    const __m128i o = _mm_or_si128(_mm_slli_epi32(np, 10), nn);
    *a = (Ctr)_mm_cvtsi128_si32(o); *b = (Ctr)_mm_extract_epi32(o, 1); *d = (Ctr)_mm_extract_epi32(o, 2); *e = (Ctr)_mm_extract_epi32(o, 3);
    return bit;
#else
    int st[DC_NI] = {STRETCH[ctr_p(*a)], STRETCH[ctr_p(*b)], STRETCH[ctr_p(*d)], STRETCH[ctr_p(*e)], 256};
    int64_t dot = (int64_t)w[0] * st[0] + (int64_t)w[1] * st[1] + (int64_t)w[2] * st[2] + (int64_t)w[3] * st[3] +
                  (int64_t)w[4] * st[4];
    int dx = (int)(dot >> 16);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    int p = squash(dx);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    int err = ((bit << 12) - p) * rate;
    for (int j = 0; j < DC_NI; j++) w[j] += (st[j] * err) >> 16;
    // all are read before any is written, as above: b and d may be one counter
    Ctr na = *a, nb = *b, nd = *d, ne = *e;
    ctr_upd(&na, bit, DC_LA);
    ctr_upd(&nb, bit, DC_LB);
    ctr_upd(&nd, bit, DC_LD);
    ctr_upd(&ne, bit, DC_LE);
    *a = na; *b = nb; *d = nd; *e = ne;
    return bit;
#endif
}

static inline int dc_bit(Coder *c, int bit, Ctr *a, Ctr *b, Ctr *d, Ctr *e, int32_t *w) { return dc_bit_at(c, bit, a, b, d, e, w, 48); }

typedef struct {
    Coder *c;
    Ctr *cs, *ss, *hh;   // the byte's row, the row by decision, a hashed table
    int32_t *w;
    uint32_t hs, hp;     // slots by the state and by (byte, next byte)
    int mixsel, hbits, rate;
} DcCtx;

// The hashed counters of a run's decisions lie side by side from a slot that the run's context picks.
static inline int dc_node(DcCtx *x, int bit, int node, int mnode) {
    uint32_t mask = (1u << x->hbits) - 1;
    Ctr *a = &x->cs[node], *b = &x->hh[(x->hs + (uint32_t)node) & mask], *d = &x->hh[(x->hp + (uint32_t)node) & mask],
        *e = &x->ss[node];
    return dc_bit_at(x->c, bit, a, b, d, e, &x->w[(mnode * 16 + x->mixsel) * DC_NI], x->rate);
}

// A value v in 1..vmax: is it 1? Then its bit length e by unary, then the bits below the leading
// one: the top three down a tree for each e, the rest by e alone. Lengths from ecap on share
// their decisions.
static inline int dc_value(DcCtx *x, int v, int vmax, int ecap, int mant0, int low0, int mmant0) {
    if (dc_node(x, v == 1, 0, 0)) return 1;
    if (vmax <= 1) return 1;
    int emax = ilog2u((uint64_t)vmax), e = x->c->dec ? 2 : ilog2u((uint64_t)v);
    int k = 2;
    for (; k < emax; k++) {   // is the length more than k?
        int u = k - 1 < ecap ? k - 1 : ecap;
        if (!dc_node(x, e > k, u, u)) break;
    }
    e = k;
    int ec = e < ecap ? e : ecap, r = 1;
    for (int b = e - 2; b >= 0; b--) {
        int depth = e - 2 - b;
        int node = depth < 3 ? mant0 + (ec - 2) * 8 + r : low0 + ec;
        int mnode = mmant0 + (ec - 2) * 3 + (depth < 2 ? depth : 2);
        r = r << 1 | dc_node(x, (v >> b) & 1, node, mnode);
    }
    return r;
}

// Codes the n bytes of buf, or decodes them into it.
static void dc_code(DC *m, Coder *c, uint8_t *buf, int64_t n) {
    if (n <= 0) return;
    dc_init(m, n);
    uint8_t L[256];
    int live = 0;
    int32_t *rank = NULL;
    if (!c->dec) {
        // each run's rank, from the end: T holds the bytes seen so far by their next occurrence
        int64_t nr = 0;
        for (int64_t i = 0; i < n; i++) nr += i == 0 || buf[i] != buf[i - 1];
        rank = malloc(sizeof(int32_t) * nr);
        uint8_t T[256] = {0};
        int seen[256] = {0}, nt = 0;
        int64_t k = nr;
        for (int64_t i = n - 1; i >= 0;) {
            int ch = buf[i];
            while (i >= 0 && buf[i] == ch) i--;
            k--;
            int r;
            if (seen[ch]) {
                r = list_to_front(T, ch);
            } else {
                seen[ch] = 1;
                r = -1;   // never again
                for (int j = nt; j > 0; j--) T[j] = T[j - 1];
                nt++;
                T[0] = (uint8_t)ch;
            }
            rank[k] = r;
        }
        live = nt;
        memcpy(L, T, (size_t)nt);
    }
    // the bytes in their first order: how many, then each as one of those not yet named
    {
        int v = live - 1;
        for (int b = 7; b >= 0; b--) v = (v & ~(1 << b)) | code(c, (v >> b) & 1, 2048) << b;
        live = (v & 255) + 1;
        uint8_t used[256] = {0};
        for (int j = 0; j < live; j++) {
            int lo = 0, size = 256, ch = c->dec ? 0 : L[j];
            while (size > 1) {
                int half = size / 2, nl = 0, nh = 0;
                for (int q = lo; q < lo + half; q++) nl += !used[q];
                for (int q = lo + half; q < lo + size; q++) nh += !used[q];
                int p = (int)((int64_t)nh * 4096 / (nl + nh));
                p = p < 1 ? 1 : p > 4095 ? 4095 : p;
                int bit = nl == 0 ? 1 : nh == 0 ? 0 : code(c, ch >= lo + half, p);
                if (bit) lo += half;
                size = bit ? size - half : half;
            }
            L[j] = (uint8_t)lo;
            used[lo] = 1;
        }
        int rest = live;
        for (int q = 0; q < 256; q++) if (!used[q]) L[rest++] = (uint8_t)q;
        for (int j = 0; j < live; j++) {
#ifndef DC_UNBORN
            for (int i = 0; i < DC_RN; i++) m->rc[L[j] * DC_RN + i] = (Ctr)BORN_RS[i] << 16 | DC_SURE1;
            for (int i = 0; i < DC_LN; i++) m->lc[L[j] * DC_LN + i] = (Ctr)BORN_LS[i] << 16 | DC_SURE1;
#else
            for (int i = 0; i < DC_RN; i++) m->rc[L[j] * DC_RN + i] = CTR_INIT;
            for (int i = 0; i < DC_LN; i++) m->lc[L[j] * DC_LN + i] = CTR_INIT;
#endif
        }
    }
    uint8_t rhist[256] = {0}, lhist[256] = {0};
    int cr4 = 0, crun = 0, cr0 = 0, avg = 0;
    DcCtx x = {0};
    x.c = c;
    x.hbits = m->hb;
    int64_t pos = 0, k = 0;
    while (pos < n) {
        int ch = L[0], others = live - 1;
        if (others == 0) {   // the last byte left runs to the end
            if (c->dec) memset(buf + pos, ch, (size_t)(n - pos));
            break;
        }
        int next = L[1];
        if (!(k & 255)) x.rate = cooled(DC_L0, DC_L1, DC_LC, k);
        // its rank: 1..others, or others + 1 for never again
        int v = c->dec ? 0 : rank[k] < 0 ? others + 1 : rank[k];
        x.cs = &m->rc[ch * DC_RN];
        x.ss = m->rs;
        x.hh = m->rh;
        x.w = m->rw;
        x.hs = dc_h((uint32_t)(cr4 | crun << 8 | rhist[ch] << 12), 1);
        x.hp = dc_h((uint32_t)(ch | next << 8), 2);
        x.mixsel = rhist[ch] < 15 ? rhist[ch] : 15;
        if (avg >= DC_ESC) {
            int nb = ilog2u((uint64_t)others), r = 1;
            for (int b = nb - 1; b >= 0; b--) r = r << 1 | dc_node(&x, ((v - 1) >> b) & 1, 96 + r, 33 + (nb - 1 - b));
            v = r - (1 << nb) + 1;
        } else {
            v = dc_value(&x, v, others + 1, 9, 16, 80, 9);
        }
        avg = (avg * 124 + v * 4) >> 7;
        rhist[ch] = (uint8_t)(v == 1 ? 0 : ilog2u((uint64_t)v));
        if (v > others) {   // never again: it goes behind those left
            for (int j = 0; j < live - 1; j++) L[j] = L[j + 1];
            L[live - 1] = (uint8_t)ch;
            live--;
        } else {
            list_from_front(L, v);
        }
        // its length
        int64_t len = 0;
        if (!c->dec) while (pos + len < n && buf[pos + len] == ch) len++;
        x.cs = &m->lc[ch * DC_LN];
        x.ss = m->ls;
        x.hh = m->lh;
        x.w = m->lw;
        int vq = v > 7 ? 7 : v;
        x.hs = dc_h((uint32_t)(cr0 | crun << 3 | vq << 7 | lhist[ch] << 10), 3);
        x.hp = dc_h((uint32_t)(ch | L[0] << 8), 4);
        x.mixsel = lhist[ch] < 15 ? lhist[ch] : 15;
        int64_t room = n - pos;
        len = dc_value(&x, (int)len, room > INT32_MAX ? INT32_MAX : (int)room, 17, 24, 152, 18);
        lhist[ch] = (uint8_t)((lhist[ch] + 3 * ilog2u((uint64_t)len) + 1) >> 2);
        if (c->dec) memset(buf + pos, ch, (size_t)len);
        pos += len;
        k++;
        int rq = v - 1 < 3 ? v - 1 : 3;
        cr4 = ((cr4 << 2) | rq) & 0xff;
        crun = ((crun << 1) | (len < 3)) & 0xf;
        cr0 = ((cr0 << 1) | (v == 1)) & 7;
    }
    free(rank);
#ifdef DC_TRAIN
    if (!c->dec && n >= 1 << 16 && getenv("DC_DUMP")) dc_dump(m);
#endif
}
