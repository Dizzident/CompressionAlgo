// Sequential kernels for the prototype: a context-mixing arithmetic coder and the
// decoders whose every step depends on the step before (prediction, inverse BWT, MTF).
// Everything is integer arithmetic, so encoder and decoder agree bit for bit on any machine.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- logistic helpers
// Probabilities are 12-bit (0..4095). A logit d is scaled by 256 and clamped to +-2047.
static int squash_tab[4096];
static short stretch_tab[4096];
static int dt[1024];
static int ready = 0;

static int squash_calc(int d) {
    static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                              310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                              3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
    if (d > 2047) return 4095;
    if (d < -2047) return 1;
    int w = d & 127, i = (d >> 7) + 16;
    return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
}

static void init_tables(void) {
    if (ready) return;
    for (int d = -2048; d < 2048; d++) squash_tab[d + 2048] = squash_calc(d);
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
        int v = squash_calc(x);
        for (int i = pi; i <= v; i++) stretch_tab[i] = (short)x;
        pi = v + 1;
    }
    for (int i = pi; i < 4096; i++) stretch_tab[i] = 2047;
    for (int i = 0; i < 1024; i++) dt[i] = 16384 / (i + i + 3);
    ready = 1;
}

static inline int squash(int d) {
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return squash_tab[d + 2048];
}
static inline int stretch(int p) { return stretch_tab[p]; }

// An adaptive probability: 22 bits of p(1) above a 10-bit count, which sets the learning rate.
static inline int counter_p(uint32_t v) { return (int)(v >> 20); }
static inline void counter_update(uint32_t *s, int y, int limit) {
    uint32_t v = *s;
    int n = (int)(v & 1023);
    int p = (int)(v >> 10);
    if (n < limit) v++;
    else v = (v & 0xfffffc00u) | (uint32_t)limit;
    int64_t delta = (int64_t)((((int64_t)y << 22) - p) >> 3) * dt[n];
    v += (uint32_t)((uint64_t)delta & 0xfffffc00u);
    *s = v;
}

// ---------------------------------------------------------------- the predictor
// Contexts are hashed into one shared table of counters. Each context gets a bucket of 16 counters
// for each nibble of the byte, so that one cache line serves four bits.
#define NCTX 19          // hashed contexts, set at each byte
#define NIN (2 + NCTX + 2 + 1)   // order 0, order 1, hashed, two match inputs, bias
#define MATCH_MIN 6
#define MATCH_BITS 20
#define APM_N 33

typedef struct {
    uint32_t t0[256];
    uint32_t *t1;
    uint32_t *t;             // the shared table
    uint32_t ctx[NCTX];      // context hashes, set at the start of a byte
    uint32_t base[NCTX];     // bucket of each context for the current nibble
    int tbits;               // the table holds 2^tbits counters
    int known;               // how many of the order contexts were seen before, at this nibble
    uint32_t *slot[NIN];
    int x[NIN];
    int *w;                  // weight sets of the three mixers, NIN each
    int wsel1, wsel2, wsel3, p1, p2, p3;
    uint16_t *apm1, *apm2;   // refinement by order 1 and by hashed order 2
    int a1, a2, pmix;
    // match predictor
    const uint8_t *buf;      // bytes seen so far (the input when encoding, the output when decoding)
    int64_t pos;
    uint32_t *mtab;
    int64_t mptr;
    int mlen;
    int mbit;                // expected bit, or -1
    uint32_t msm[64 * 2];
    uint32_t *mslot;
    // records: a row length found from repeated distances between equal bytes
    int64_t cpos[256][4];
    int64_t rlen, rlen1, rlen2;
    int rcount1, rcount2;
    // words
    uint32_t word0, word1;
    // per-bit state
    int c0;                  // 1, then the bits of the current byte below a leading 1
    int bitpos;
    uint64_t hist;           // last 8 bytes
    int pr;
    int lr;
    int64_t nbits;           // bits coded so far
} Predictor;

static void set_buckets(Predictor *m);

static int predictor_init(Predictor *m, const uint8_t *buf, int64_t n, int lr) {
    memset(m, 0, sizeof *m);
    // About 1024 counters for each byte of input, between 2^16 and 2^26.
    int nb = 0;
    while (nb < 62 && (1ll << nb) < n) nb++;
    m->tbits = nb + 10 < 16 ? 16 : (nb + 10 > 26 ? 26 : nb + 10);
    m->t1 = malloc(sizeof(uint32_t) << 16);
    m->t = malloc(sizeof(uint32_t) << m->tbits);
    m->w = malloc(sizeof(int) * NIN * (768 + 2048 + 1024));
    m->apm1 = malloc(sizeof(uint16_t) * 65536 * APM_N);
    m->apm2 = malloc(sizeof(uint16_t) * 65536 * APM_N);
    m->mtab = calloc((size_t)1 << MATCH_BITS, sizeof(uint32_t));
    if (!m->t1 || !m->t || !m->w || !m->apm1 || !m->apm2 || !m->mtab) return 0;
    for (int i = 0; i < 256; i++) m->t0[i] = 1u << 31;
    for (int i = 0; i < 65536; i++) m->t1[i] = 1u << 31;
    for (size_t i = 0; i < ((size_t)1 << m->tbits); i++) m->t[i] = (i & 15) ? 1u << 31 : 0;
    for (int i = 0; i < 128; i++) m->msm[i] = 1u << 31;
    for (int i = 0; i < NIN * (768 + 2048 + 1024); i++) m->w[i] = 14000;
    for (int i = 0; i < 65536; i++)
        for (int j = 0; j < APM_N; j++) {
            uint16_t v = (uint16_t)(squash((j - 16) * 128) * 16);
            m->apm1[i * APM_N + j] = v;
            m->apm2[i * APM_N + j] = v;
        }
    for (int i = 0; i < 256; i++)
        for (int j = 0; j < 4; j++) m->cpos[i][j] = -1;
    m->buf = buf;
    m->c0 = 1;
    m->lr = lr;
    m->mbit = -1;
    set_buckets(m);
    return 1;
}

static void predictor_free(Predictor *m) {
    free(m->t1);
    free(m->t);
    free(m->w);
    free(m->apm1);
    free(m->apm2);
    free(m->mtab);
}

static inline uint32_t mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

static inline uint32_t hash2(uint32_t a, uint32_t b) { return mix32(a * 0x9E3779B1u + mix32(b + 0x632BE5ABu)); }

// The counters of every context for the nibble that starts now. Slot 0 of a bucket, which no bit
// uses, holds a check value: a bucket that belongs to another context is taken over only when it has
// seen less use than its neighbor, and is then cleared.
static void set_buckets(Predictor *m) {
    uint32_t nib = m->bitpos == 0 ? 0 : (uint32_t)m->c0;   // 16..31 once the high nibble is known
    uint32_t mask = (1u << (m->tbits - 4)) - 1;
    m->known = 0;
    for (int k = 0; k < NCTX; k++) {
        uint32_t h = hash2(m->ctx[k] + (uint32_t)k * 0x3C6EF372u, nib);
        uint32_t i = (h >> 4) & mask;
        uint32_t check = (h >> (m->tbits)) | 1u << 31 | (h & 15) << 26;
        uint32_t *b0 = &m->t[(size_t)i << 4], *b1 = &m->t[(size_t)(i ^ 1) << 4];
        if (b0[0] == check) { m->base[k] = i << 4; m->known += k < 8; continue; }
        if (b1[0] == check) { m->base[k] = (i ^ 1) << 4; m->known += k < 8; continue; }
        // Use counts of the first bit's counter decide which bucket to give up.
        uint32_t *v = (b0[1] & 1023) <= (b1[1] & 1023) ? b0 : b1;
        v[0] = check;
        for (int j = 1; j < 16; j++) v[j] = 1u << 31;
        m->base[k] = (uint32_t)(v - m->t);
    }
}

static inline int apm_refine(uint16_t *t, int ctx, int p, int *idx) {
    int sv = stretch(p) + 2048, j = sv >> 7, wt = sv & 127;
    int base = ctx * APM_N + j;
    *idx = base + (wt >> 6);
    return (t[base] * (128 - wt) + t[base + 1] * wt) >> 11;
}

static void predictor_predict(Predictor *m) {
    int c0 = m->c0;
    uint32_t c1 = (uint32_t)(m->hist & 0xff);
    int sub = m->bitpos < 4 ? c0 : (((c0 & ((1 << (m->bitpos - 4)) - 1)) | (1 << (m->bitpos - 4))));
    m->slot[0] = &m->t0[c0];
    m->slot[1] = &m->t1[(c1 << 8) | (uint32_t)c0];
    for (int k = 0; k < NCTX; k++) m->slot[2 + k] = &m->t[m->base[k] + (uint32_t)sub];
    for (int i = 0; i < 2 + NCTX; i++) m->x[i] = stretch(counter_p(*m->slot[i]));

    // The match predictor predicts the bit that followed the last occurrence of this context.
    m->mbit = -1;
    m->mslot = 0;
    m->x[2 + NCTX] = 0;
    m->x[3 + NCTX] = 0;
    if (m->mlen > 0) {
        int expected = m->buf[m->mptr];
        if (((expected | 256) >> (8 - m->bitpos)) == c0) {
            m->mbit = (expected >> (7 - m->bitpos)) & 1;
            int len = m->mlen > 31 ? 31 : m->mlen;
            m->mslot = &m->msm[len * 2 + m->mbit];
            m->x[2 + NCTX] = stretch(counter_p(*m->mslot));
            int conf = (len < 16 ? len * 32 : 512 + (len - 16) * 16);
            m->x[3 + NCTX] = m->mbit ? conf : -conf;
        }
    }
    m->x[NIN - 1] = 256;

    int sel = m->mlen == 0 ? 0 : (m->mlen < 16 ? 1 : 2);
    m->wsel1 = (sel * 256 + c0) * NIN;
    m->wsel2 = (768 + (int)c1 * 8 + m->bitpos) * NIN;
    int lenq = m->mlen == 0 ? 0 : (m->mlen < 8 ? 1 : (m->mlen < 16 ? 2 : 3));
    m->wsel3 = (768 + 2048 + ((m->known * 4 + lenq) * 8 + m->bitpos)) * NIN;
    int64_t dot1 = 0, dot2 = 0, dot3 = 0;
    for (int i = 0; i < NIN; i++) {
        dot1 += (int64_t)m->x[i] * m->w[m->wsel1 + i];
        dot2 += (int64_t)m->x[i] * m->w[m->wsel2 + i];
        dot3 += (int64_t)m->x[i] * m->w[m->wsel3 + i];
    }
    int d1 = (int)(dot1 >> 16), d2 = (int)(dot2 >> 16), d3 = (int)(dot3 >> 16);
    if (d3 > 2047) d3 = 2047;
    if (d3 < -2047) d3 = -2047;
    m->p3 = squash(d3);
    if (d1 > 2047) d1 = 2047;
    if (d1 < -2047) d1 = -2047;
    if (d2 > 2047) d2 = 2047;
    if (d2 < -2047) d2 = -2047;
    m->p1 = squash(d1);
    m->p2 = squash(d2);
    int p = squash((d1 + d2 + d3) / 3);
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    m->pmix = p;
    int q1 = apm_refine(m->apm1, (int)(c0 | c1 << 8), p, &m->a1);
    uint32_t h2 = (uint32_t)((hash2((uint32_t)(m->hist & 0xffff), (uint32_t)c0) >> 16) & 0xffff);
    int q2 = apm_refine(m->apm2, (int)h2, p, &m->a2);
    int pf = (2 * p + 3 * q1 + 3 * q2) >> 3;
    if (pf < 1) pf = 1;
    if (pf > 4095) pf = 4095;
    m->pr = pf;
}

static void predictor_update(Predictor *m, int y) {
    // The mixers start at rate lr, in eighths, and settle towards 3 as data comes in.
    int lr = 3 + (int)((int64_t)(m->lr - 3) * (1 << 18) / ((1 << 18) + m->nbits));
    m->nbits++;
    int e1 = ((y << 12) - m->p1) * lr, e2 = ((y << 12) - m->p2) * lr, e3 = ((y << 12) - m->p3) * lr;
    for (int i = 0; i < NIN; i++) {
        m->w[m->wsel1 + i] += (m->x[i] * e1) >> 13;  // lr is in eighths
        m->w[m->wsel2 + i] += (m->x[i] * e2) >> 13;
        m->w[m->wsel3 + i] += (m->x[i] * e3) >> 13;
    }
    int target = (y << 16) - y;
    m->apm1[m->a1] += (target - m->apm1[m->a1]) >> 7;
    m->apm2[m->a2] += (target - m->apm2[m->a2]) >> 7;
    for (int i = 0; i < 2; i++) counter_update(m->slot[i], y, 1023);
    for (int i = 2; i < 2 + NCTX; i++) counter_update(m->slot[i], y, 1023);
    if (m->mslot) counter_update(m->mslot, y, 255);
    if (m->mbit >= 0 && m->mbit != y) m->mlen = 0;

    m->c0 = (m->c0 << 1) | y;
    m->bitpos++;
    if (m->bitpos == 4) set_buckets(m);
    if (m->bitpos < 8) return;

    // A whole byte: advance the contexts and the match.
    int byte = m->c0 & 255;
    m->c0 = 1;
    m->bitpos = 0;
    m->hist = (m->hist << 8) | (uint64_t)byte;
    int64_t pos = ++m->pos;
    const uint8_t *buf = m->buf;

    // Row length: the distance between equal bytes, when it repeats.
    {
        int64_t *cp = m->cpos[byte];
        int64_t r = pos - 1 - cp[0];
        if (cp[0] >= 0 && cp[1] >= 0 && cp[2] >= 0 && r > 1 && r == cp[0] - cp[1] && r == cp[1] - cp[2] &&
            (r > 32 || (cp[3] >= 0 && r == cp[2] - cp[3]))) {
            if (r == m->rlen1) m->rcount1++;
            else if (r == m->rlen2) m->rcount2++;
            else if (m->rcount1 > m->rcount2) m->rlen2 = r, m->rcount2 = 1;
            else m->rlen1 = r, m->rcount1 = 1;
        }
        if (m->rcount1 > 15 && m->rlen != m->rlen1) m->rlen = m->rlen1, m->rcount1 = m->rcount2 = 0;
        if (m->rcount2 > 15 && m->rlen != m->rlen2) m->rlen = m->rlen2, m->rcount1 = m->rcount2 = 0;
        cp[3] = cp[2];
        cp[2] = cp[1];
        cp[1] = cp[0];
        cp[0] = pos - 1;
    }
    // Words: runs of letters, folded to lower case.
    {
        int c = byte;
        if (c >= 'A' && c <= 'Z') c += 32;
        if ((c >= 'a' && c <= 'z') || c >= 128) {
            m->word0 = (m->word0 + (uint32_t)c + 1) * 0x2F0F3A37u;
        } else if (m->word0) {
            m->word1 = m->word0;
            m->word0 = 0;
        }
    }

    uint64_t h = m->hist;
    uint32_t c1 = (uint32_t)(h & 0xff), c2 = (uint32_t)((h >> 8) & 0xff), c3 = (uint32_t)((h >> 16) & 0xff);
    uint32_t c4 = (uint32_t)((h >> 24) & 0xff);
    int k = 0;
    m->ctx[k++] = (uint32_t)(h & 0xffff);
    m->ctx[k++] = (uint32_t)(h & 0xffffff);
    m->ctx[k++] = (uint32_t)h;
    m->ctx[k++] = hash2((uint32_t)h, (uint32_t)((h >> 32) & 0xff));
    m->ctx[k++] = hash2((uint32_t)h, (uint32_t)((h >> 32) & 0xffff));
    m->ctx[k++] = hash2((uint32_t)h, (uint32_t)(h >> 32));
    {
        uint32_t a = 0, b = 0;
        for (int i = 9; i <= 20 && pos - i >= 0; i++) {
            if (i <= 12) a = hash2(a, buf[pos - i]);
            b = hash2(b, buf[pos - i]);
        }
        m->ctx[k++] = hash2((uint32_t)h, a);
        m->ctx[k++] = hash2((uint32_t)h ^ 0x55555555u, b);
    }
    m->ctx[k++] = hash2(m->word0, c1 * (m->word0 == 0));
    m->ctx[k++] = hash2(m->word0, m->word1);
    m->ctx[k++] = 0x1000000u | c2;
    m->ctx[k++] = 0x2000000u | c2 << 8 | c3;
    m->ctx[k++] = 0x3000000u | c3 << 8 | c4;
    m->ctx[k++] = 0x4000000u | (uint32_t)(pos & 3) << 8 | c1;
    m->ctx[k++] = 0x5000000u | (uint32_t)(pos & 3) << 16 | c4 << 8 | c2;
    if (m->rlen > 0 && pos >= 2 * m->rlen) {
        uint32_t up = buf[pos - m->rlen], upr = buf[pos - m->rlen + 1], upl = buf[pos - m->rlen - 1];
        uint32_t up2 = buf[pos - 2 * m->rlen];
        m->ctx[k++] = hash2(0x6000000u | up << 16 | upr << 8 | upl, (uint32_t)m->rlen);
        m->ctx[k++] = 0x7000000u | up << 8 | c1;
        m->ctx[k++] = hash2(0x8000000u | up << 8 | up2, (uint32_t)m->rlen);
        m->ctx[k++] = hash2(0x9000000u | up << 16 | upl << 8 | c1, (uint32_t)(m->rlen + 1));
    } else {
        m->ctx[k++] = 0x6000000u;
        m->ctx[k++] = 0x7000000u;
        m->ctx[k++] = 0x8000000u;
        m->ctx[k++] = 0x9000000u;
    }
    (void)k;  // k is NCTX here
    set_buckets(m);

    if (m->mlen > 0) {
        m->mlen++;
        m->mptr++;
    }
    if (m->pos >= MATCH_MIN) {
        uint64_t v = m->hist & ((1ull << (8 * MATCH_MIN)) - 1);
        uint32_t hh = mix32((uint32_t)v ^ mix32((uint32_t)(v >> 32))) >> (32 - MATCH_BITS);
        if (m->mlen == 0) {
            int64_t cand = m->mtab[hh];
            if (cand > 0) {
                int len = 0;
                while (len < 64 && cand - 1 - len >= 0 && m->buf[cand - 1 - len] == m->buf[m->pos - 1 - len]) len++;
                if (len >= MATCH_MIN) {
                    m->mlen = len;
                    m->mptr = cand;
                }
            }
        }
        m->mtab[hh] = (uint32_t)m->pos;
    }
}

// ---------------------------------------------------------------- arithmetic coder
// Returns the number of bytes written, or -1 if the output would not fit in cap.
int64_t cm_encode(const uint8_t *in, int64_t n, uint8_t *out, int64_t cap, int lr) {
    init_tables();
    Predictor m;
    if (!predictor_init(&m, in, n, lr)) return -2;
    uint32_t x1 = 0, x2 = 0xffffffffu;
    int64_t o = 0;
    for (int64_t i = 0; i < n; i++) {
        int c = in[i];
        for (int b = 7; b >= 0; b--) {
            int y = (c >> b) & 1;
            predictor_predict(&m);
            uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)m.pr) >> 12);
            if (y) x2 = xmid;
            else x1 = xmid + 1;
            predictor_update(&m, y);
            while (((x1 ^ x2) & 0xff000000u) == 0) {
                if (o >= cap) { predictor_free(&m); return -1; }
                out[o++] = (uint8_t)(x2 >> 24);
                x1 <<= 8;
                x2 = (x2 << 8) | 255;
            }
        }
    }
    // One byte ends the stream: the least top byte above x1's, which is still in the range since
    // the top bytes of x1 and x2 differ. The decoder reads zeros after the end.
    if (o >= cap) { predictor_free(&m); return -1; }
    out[o++] = (uint8_t)((x1 >> 24) + 1);
    predictor_free(&m);
    return o;
}

int cm_decode(const uint8_t *in, int64_t inlen, uint8_t *out, int64_t n, int lr) {
    init_tables();
    Predictor m;
    if (!predictor_init(&m, out, n, lr)) return -2;
    uint32_t x1 = 0, x2 = 0xffffffffu, x = 0;
    int64_t ip = 0;
    for (int k = 0; k < 4; k++) x = (x << 8) | (ip < inlen ? in[ip++] : 0);
    for (int64_t i = 0; i < n; i++) {
        int c = 0;
        for (int b = 0; b < 8; b++) {
            predictor_predict(&m);
            uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)m.pr) >> 12);
            int y = x <= xmid;
            if (y) x2 = xmid;
            else x1 = xmid + 1;
            c = (c << 1) | y;
            // The match predictor reads the output, so the byte has to be there before its last update.
            if (b == 7) out[i] = (uint8_t)c;
            predictor_update(&m, y);
            while (((x1 ^ x2) & 0xff000000u) == 0) {
                x1 <<= 8;
                x2 = (x2 << 8) | 255;
                x = (x << 8) | (ip < inlen ? in[ip++] : 0);
            }
        }
    }
    predictor_free(&m);
    return 0;
}

// ---------------------------------------------------------------- prediction decoders
static inline int64_t wrap(int64_t v, int bits, int is_signed) {
    if (bits >= 64) return v;
    uint64_t mask = (1ull << bits) - 1;
    if (!is_signed) return (int64_t)((uint64_t)v & mask);
    uint64_t half = 1ull << (bits - 1);
    return (int64_t)((((uint64_t)v + half) & mask)) - (int64_t)half;
}

// Blockwise linear prediction: x[t] = wrap(res[t] + (sum_j coef[b][j] * x[t-1-j]) >> shift[b]).
void lpc_decode(const int64_t *res, int64_t *out, int64_t n, const int32_t *coef, const int8_t *shift,
                int order, int64_t block, int bits, int is_signed) {
    for (int64_t t = 0; t < n; t++) {
        int64_t b = t / block;
        const int32_t *c = coef + b * order;
        int64_t acc = 0;
        for (int j = 0; j < order && j < t; j++) acc += (int64_t)c[j] * out[t - 1 - j];
        out[t] = wrap(res[t] + (acc >> shift[b]), bits, is_signed);
    }
}

// The median edge detector of LOCO-I on one plane of rows of `width` samples.
void med_decode(const int64_t *res, int64_t *out, int64_t n, int64_t width, int bits, int is_signed) {
    for (int64_t i = 0; i < n; i++) {
        int64_t pred;
        if (i < width) pred = i > 0 ? out[i - 1] : 0;
        else if (i % width == 0) pred = out[i - width];
        else {
            int64_t a = out[i - 1], b = out[i - width], c = out[i - width - 1];
            int64_t mx = a > b ? a : b, mn = a < b ? a : b;
            pred = c >= mx ? mn : (c <= mn ? mx : a + b - c);
        }
        out[i] = wrap(res[i] + pred, bits, is_signed);
    }
}

// ---------------------------------------------------------------- BWT and MTF
// Inverts the BWT of data+sentinel. L holds the n bytes of the last column without the
// sentinel, whose row is `sentinel`; `primary` is the row of the rotation that starts the data.
int ibwt(const uint8_t *L, int64_t n, int64_t sentinel, int64_t primary, uint8_t *out) {
    int64_t total = n + 1;
    int32_t *lf = malloc(sizeof(int32_t) * (size_t)total);
    if (!lf) return -2;
    int64_t count[257] = {0}, start[257];
    // Symbol 0 is the sentinel, and byte v is symbol v + 1.
    for (int64_t r = 0; r < total; r++) {
        int s = r == sentinel ? 0 : L[r < sentinel ? r : r - 1] + 1;
        count[s]++;
    }
    int64_t acc = 0;
    for (int s = 0; s < 257; s++) { start[s] = acc; acc += count[s]; }
    for (int64_t r = 0; r < total; r++) {
        int s = r == sentinel ? 0 : L[r < sentinel ? r : r - 1] + 1;
        lf[r] = (int32_t)start[s]++;
    }
    // The row of the rotation that starts with the sentinel ends with the last byte.
    int64_t row = 0;
    for (int64_t k = n - 1; k >= 0; k--) {
        if (row == sentinel) { free(lf); return -1; }
        out[k] = L[row < sentinel ? row : row - 1];
        row = lf[row];
    }
    free(lf);
    return row == primary ? 0 : -1;
}

void mtf_encode(const uint8_t *in, uint8_t *out, int64_t n) {
    uint8_t t[256];
    for (int i = 0; i < 256; i++) t[i] = (uint8_t)i;
    for (int64_t k = 0; k < n; k++) {
        uint8_t c = in[k];
        int i = 0;
        while (t[i] != c) i++;
        out[k] = (uint8_t)i;
        memmove(t + 1, t, (size_t)i);
        t[0] = c;
    }
}

void mtf_decode(const uint8_t *in, uint8_t *out, int64_t n) {
    uint8_t t[256];
    for (int i = 0; i < 256; i++) t[i] = (uint8_t)i;
    for (int64_t k = 0; k < n; k++) {
        int i = in[k];
        uint8_t c = t[i];
        out[k] = c;
        memmove(t + 1, t, (size_t)i);
        t[0] = c;
    }
}

// ---------------------------------------------------------------- GF(2) linear recurrences
// bits[i] = XOR over taps j of bits[i - j], for i >= L, given bits[0..L).
void lfsr_generate(uint8_t *bits, int64_t n, const int32_t *taps, int ntaps, int64_t L) {
    for (int64_t i = L; i < n; i++) {
        uint8_t v = 0;
        for (int k = 0; k < ntaps; k++) v ^= bits[i - taps[k]];
        bits[i] = v;
    }
}

// ---------------------------------------------------------------- grid coder
// Codes samples laid out as rows of W pixels of C channels. Each sample is predicted by a blend
// of predictors, weighted by how well each did at the neighboring samples, and corrected by the
// mean error in its context. The residual is then coded bit by bit, with contexts drawn from the
// neighborhood: its activity, its texture, the sizes of neighboring residuals, and the residual of
// the previous channel at the same pixel. One routine both encodes and decodes.

typedef struct {
    int decoding, overflow;
    uint32_t x1, x2, x;
    uint8_t *out;
    int64_t o, cap;
    const uint8_t *in;
    int64_t ip, inlen;
} Coder;

static int code_bit(Coder *c, int bit, int p) {
    uint32_t xmid = c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * (uint32_t)p) >> 12);
    if (c->decoding) bit = c->x <= xmid;
    if (bit) c->x2 = xmid;
    else c->x1 = xmid + 1;
    while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
        if (c->decoding) c->x = (c->x << 8) | (c->ip < c->inlen ? c->in[c->ip++] : 0);
        else if (c->o < c->cap) c->out[c->o++] = (uint8_t)(c->x2 >> 24);
        else c->overflow = 1;
        c->x1 <<= 8;
        c->x2 = (c->x2 << 8) | 255;
    }
    return bit;
}

#define G_NSTAT 20   // contexts fixed for the whole sample
#define G_NDYN 10    // contexts that follow the bits coded so far
#define G_NCTX (G_NSTAT + G_NDYN)
#define G_APM 4096
#define G_NIN (G_NCTX + 1)
#define G_TBITS 22
#define G_SETS 4096
#define G_NP 12
#define G_OLS 2        // online least-squares predictors
#define G_ON 18        // their largest number of terms

// An online least-squares predictor: the covariance of its terms decays by `lambda` at each sample,
// and the weights are solved again every `every` samples.
typedef struct {
    int n, every, count;
    double lambda, nu;
    double M[G_ON * G_ON], b[G_ON], w[G_ON], L[G_ON * G_ON];
} Ols;

static void ols_init(Ols *o, int n, double lambda, double nu, int every) {
    memset(o, 0, sizeof *o);
    o->n = n;
    o->lambda = lambda;
    o->nu = nu;
    o->every = every;
}

static double ols_predict(const Ols *o, const double *v) {
    double s = 0;
    for (int i = 0; i < o->n; i++) s += o->w[i] * v[i];
    return s;
}

static void ols_update(Ols *o, const double *v, double y) {
    int n = o->n;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) o->M[i * G_ON + j] = o->lambda * o->M[i * G_ON + j] + v[i] * v[j];
        o->b[i] = o->lambda * o->b[i] + v[i] * y;
    }
    if (++o->count < o->every) return;
    o->count = 0;
    // Cholesky factorization of M + nu I, then two triangular solves. Keep the old weights if it fails.
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = o->M[i * G_ON + j] + (i == j ? o->nu : 0);
            for (int k = 0; k < j; k++) sum -= o->L[i * G_ON + k] * o->L[j * G_ON + k];
            if (i == j) {
                if (sum <= 0) return;
                o->L[i * G_ON + i] = sqrt(sum);
            } else {
                o->L[i * G_ON + j] = sum / o->L[j * G_ON + j];
            }
        }
    }
    double t[G_ON];
    for (int i = 0; i < n; i++) {
        double sum = o->b[i];
        for (int k = 0; k < i; k++) sum -= o->L[i * G_ON + k] * t[k];
        t[i] = sum / o->L[i * G_ON + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double sum = t[i];
        for (int k = i + 1; k < n; k++) sum -= o->L[k * G_ON + i] * o->w[k];
        o->w[i] = sum / o->L[i * G_ON + i];
    }
}
#define G_NB 24  // causal neighbors in the least-squares predictor
#define G_K (G_NB + 3)   // then 3 terms from the previous channel

// The causal neighbors of the least-squares predictor, as (row, column) offsets.
static const int g_off[G_NB][2] = {{0, -1},  {-1, 0},  {-1, -1}, {-1, 1},  {0, -2},  {-2, 0},
                                   {-1, -2}, {-1, 2},  {-2, -1}, {-2, 1},  {0, -3},  {-2, -2},
                                   {-2, 2},  {-3, 0},  {0, -4},  {-1, -3}, {-1, 3},  {-3, -1},
                                   {-3, 1},  {-2, -3}, {-2, 3},  {-3, -2}, {-3, 2},  {-4, 0}};

typedef struct {
    uint32_t *t;
    int *w;
    uint32_t h[G_NCTX];
    int lr;
    uint16_t *apm;   // secondary estimation: 33 bins of probability for each context
    int apm_ctx, apm_idx;
    uint64_t ue[G_NDYN];   // the residual, zigzagged, that each of some predictors expects
    uint32_t dbase[G_NDYN];
} Grid;

static int grid_bit(Grid *g, Coder *c, int bit, int D) {
    uint32_t *slot[G_NCTX];
    int xs[G_NIN];
    for (int i = 0; i < G_NCTX; i++) {
        uint32_t h = mix32(g->h[i] * 0x2545F491u + (uint32_t)D * 0x9E3779B1u + (uint32_t)i * 0x632BE5ABu);
        slot[i] = &g->t[h >> (32 - G_TBITS)];
        xs[i] = stretch(counter_p(*slot[i]));
    }
    xs[G_NCTX] = 256;
    int *w = g->w + (D % G_SETS) * G_NIN;
    // A second mixer, whose weights are chosen by the decision and the local activity instead.
    int *w2 = g->w + G_SETS * G_NIN + (((D < 64 ? D : 64 + (D & 63)) * 16 + (g->apm_ctx & 15)) % G_SETS) * G_NIN;
    int64_t dot = 0, dot2 = 0;
    for (int i = 0; i < G_NIN; i++) {
        dot += (int64_t)xs[i] * w[i];
        dot2 += (int64_t)xs[i] * w2[i];
    }
    int d1 = (int)(dot >> 16), d2 = (int)(dot2 >> 16);
    if (d1 > 2047) d1 = 2047;
    if (d1 < -2047) d1 = -2047;
    if (d2 > 2047) d2 = 2047;
    if (d2 < -2047) d2 = -2047;
    int p1 = squash(d1), p2 = squash(d2);
    int p = squash((d1 + d2) >> 1);
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    // Refine the mixed probability by what it turned out to mean before in this context.
    int sv = stretch(p) + 2048, j = sv >> 7, wt = sv & 127;
    int base = ((g->apm_ctx * 64 + (D < 64 ? D : 32 + (D & 31))) % G_APM) * 33 + j;
    int pa = (g->apm[base] * (128 - wt) + g->apm[base + 1] * wt) >> 11;
    int pf = (p + 3 * pa) >> 2;
    if (pf < 1) pf = 1;
    if (pf > 4095) pf = 4095;
    bit = code_bit(c, bit, pf);
    int ai = base + (wt >> 6);
    g->apm[ai] += (((bit << 16) - bit) - g->apm[ai]) >> 6;
    int err = ((bit << 12) - p1) * g->lr, err2 = ((bit << 12) - p2) * g->lr;
    for (int i = 0; i < G_NIN; i++) {
        w[i] += (xs[i] * err) >> 13;
        w2[i] += (xs[i] * err2) >> 13;
    }
    for (int i = 0; i < G_NCTX; i++) counter_update(slot[i], bit, 255);
    return bit;
}

static inline int bitlen(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline int qlog(int64_t v) {
    int b = v > 0 ? bitlen((uint64_t)v) : 0;
    return b > 15 ? 15 : b;
}
static inline int cap(int v, int top) { return v > top ? top : v; }

// Where predictor q expects the residual, relative to the unary decision j.
static void grid_dyn_unary(Grid *g, int j) {
    for (int q = 0; q < G_NDYN; q++) {
        int zq = bitlen(g->ue[q]);
        int rel = zq < j ? 0 : (zq == j ? 1 : (zq == j + 1 ? 2 : 3));
        g->h[G_NSTAT + q] = g->dbase[q] | (uint32_t)rel << 8 | (uint32_t)cap(zq, 31) << 10;
    }
}

// Where predictor q expects the residual, relative to the leading bits v of a residual of length z
// whose bit `pos` comes next.
static void grid_dyn_bits(Grid *g, int z, int pos, uint64_t v) {
    for (int q = 0; q < G_NDYN; q++) {
        uint64_t e = g->ue[q];
        int zq = bitlen(e), rel;
        if (zq < z) rel = 0;
        else if (zq > z) rel = 1;
        else {
            int64_t d = (int64_t)(e >> (pos + 1)) - (int64_t)v;
            int nb = (int)((e >> pos) & 1);
            rel = d < -1 ? 2 : (d > 1 ? 3 : 4 + (int)(d + 1) * 2 + nb);
        }
        g->h[G_NSTAT + q] = g->dbase[q] | (uint32_t)rel << 8 | 1u << 13;
    }
}

// Codes u: its bit length in unary, then the bits below the leading one.
static uint64_t grid_code_u(Grid *g, Coder *c, uint64_t u, int maxz) {
    int z = c->decoding ? 0 : bitlen(u), got = 0;
    for (int j = 0; j < maxz; j++) {
        grid_dyn_unary(g, j);
        if (!grid_bit(g, c, z > j, j + 1)) break;
        got = j + 1;
    }
    z = got;
    if (z <= 1) return (uint64_t)z;
    uint64_t v = 1;
    int top = 0;
    for (int pos = z - 2; pos >= 0; pos--) {
        int bit = c->decoding ? 0 : (int)((u >> pos) & 1);
        int D = 64 + ((z * 40 + pos) << 1) + (pos < z - 2 ? top : 0);
        grid_dyn_bits(g, z, pos, v);
        bit = grid_bit(g, c, bit, D);
        if (pos == z - 2) top = bit;
        v = (v << 1) | (uint64_t)bit;
    }
    return v;
}

static int grid_run(Coder *c, int64_t *x, int64_t n, int64_t W, int C, int64_t lo, int64_t hi, int shift,
                    const int32_t *coef, const int8_t *csh, int64_t brows, int lr) {
    Grid g;
    g.lr = lr;
    g.t = malloc(sizeof(uint32_t) << G_TBITS);
    g.w = malloc(sizeof(int) * 2 * G_SETS * G_NIN);
    int32_t *err = calloc((size_t)(n > 0 ? n : 1) * G_NP, sizeof(int32_t));
    uint8_t *zs = calloc((size_t)(n > 0 ? n : 1), 1);
    int8_t *es = calloc((size_t)(n > 0 ? n : 1), 1);   // each residual, as a signed size
    g.apm = malloc(sizeof(uint16_t) * G_APM * 33);
    int nb = C * 16 * 64;
    int64_t *bsum = calloc((size_t)nb, sizeof(int64_t));
    int32_t *bcnt = calloc((size_t)nb, sizeof(int32_t));
    Ols *ols = malloc(sizeof(Ols) * (size_t)C * G_OLS);
    if (!g.t || !g.w || !err || !zs || !es || !g.apm || !bsum || !bcnt || !ols) return -2;
    for (int k = 0; k < C; k++) {
        ols_init(&ols[k * G_OLS + 0], (k > 0 ? 3 : 0) + 12, 0.998, 0.001, 4);
        ols_init(&ols[k * G_OLS + 1], (k > 0 ? 3 : 0) + 6, 0.99, 0.001, 2);
    }
    double span_d = (double)(hi - lo > 0 ? hi - lo : 1);
    for (int i = 0; i < G_APM; i++)
        for (int j = 0; j < 33; j++) g.apm[i * 33 + j] = (uint16_t)(squash((j - 16) * 128) * 16);
    for (size_t i = 0; i < ((size_t)1 << G_TBITS); i++) g.t[i] = 1u << 31;
    for (int i = 0; i < 2 * G_SETS * G_NIN; i++) g.w[i] = 12000;
    // The samples lie in [lo, hi]. Errors are shifted right by `shift` before measuring activity.
    int bits = bitlen((uint64_t)(hi - lo));
    int64_t row = W * C;

    for (int64_t s = 0; s < n; s++) {
        int64_t p = s / C, col = p % W, r = p / W;
        int k = (int)(s % C);
        int64_t iA = col > 0 ? s - C : -1;
        int64_t iB = r > 0 ? s - row : -1;
        int64_t iC = (r > 0 && col > 0) ? s - row - C : -1;
        int64_t iD = (r > 0 && col + 1 < W) ? s - row + C : -1;
        int64_t a = iA >= 0 ? x[iA] : (iB >= 0 ? x[iB] : 0);
        int64_t b = iB >= 0 ? x[iB] : a;
        int64_t cc = iC >= 0 ? x[iC] : b;
        int64_t d = iD >= 0 ? x[iD] : b;
        int64_t aa = col > 1 ? x[s - 2 * C] : a;
        int64_t bb = r > 1 ? x[s - 2 * row] : b;

        int64_t pr[G_NP];
        int np = 6;
        int64_t mx = a > b ? a : b, mn = a < b ? a : b;
        pr[0] = a + b - cc;
        pr[1] = cc >= mx ? mn : (cc <= mn ? mx : a + b - cc);
        pr[2] = a;
        pr[3] = b;
        pr[4] = (a + d) >> 1;
        pr[5] = a + d - b;
        if (k > 0) {
            int64_t X = x[s - 1];
            int64_t XA = iA >= 0 ? x[iA - 1] : (iB >= 0 ? x[iB - 1] : X);
            int64_t XB = iB >= 0 ? x[iB - 1] : XA;
            pr[6] = a + (X - XA);
            pr[7] = b + (X - XB);
            pr[8] = ((a + b) >> 1) + X - ((XA + XB) >> 1);
        } else {
            pr[6] = pr[7] = pr[8] = pr[1];
        }
        np = 9;
        {
            // Least squares, with weights fitted by the encoder for this block of rows and channel.
            int64_t blk = (r / brows) * C + k;
            const int32_t *q = coef + blk * G_K;
            int64_t acc = 0;
            for (int j = 0; j < G_NB; j++) {
                int64_t rr = r + g_off[j][0], cc2 = col + g_off[j][1];
                int64_t v = a;
                if (rr >= 0 && cc2 >= 0 && cc2 < W && (rr < r || cc2 < col)) v = x[(rr * W + cc2) * C + k];
                acc += (int64_t)q[j] * v;
            }
            if (k > 0) {
                int64_t X = x[s - 1];
                int64_t XA = iA >= 0 ? x[iA - 1] : (iB >= 0 ? x[iB - 1] : X);
                int64_t XB = iB >= 0 ? x[iB - 1] : XA;
                acc += (int64_t)q[G_NB] * X + (int64_t)q[G_NB + 1] * XA + (int64_t)q[G_NB + 2] * XB;
            }
            pr[9] = acc >> csh[blk];
        }
        // Online least squares, on samples scaled to about [-1, 1] around the left neighbor.
        double ov[G_ON];
        {
            int m = 0;
            for (int j = 0; j < 12; j++) {
                int64_t rr = r + g_off[j][0], cc2 = col + g_off[j][1];
                int64_t v = a;
                if (rr >= 0 && cc2 >= 0 && cc2 < W && (rr < r || cc2 < col)) v = x[(rr * W + cc2) * C + k];
                ov[m++] = (double)(v - a) / span_d;
            }
            if (k > 0) {
                int64_t X = x[s - 1];
                int64_t XA = iA >= 0 ? x[iA - 1] : (iB >= 0 ? x[iB - 1] : X);
                int64_t XB = iB >= 0 ? x[iB - 1] : XA;
                ov[m++] = (double)(X - XA) / span_d;
                ov[m++] = (double)(X - XB) / span_d;
                ov[m++] = (double)(XA - XB) / span_d;
            }
            for (int q = 0; q < G_OLS; q++) {
                Ols *o = &ols[k * G_OLS + q];
                double vv[G_ON];
                if (q == 0) {
                    memcpy(vv, ov, sizeof(double) * (size_t)o->n);
                } else {
                    for (int j = 0; j < 6; j++) vv[j] = ov[j];
                    if (k > 0) for (int j = 0; j < 3; j++) vv[6 + j] = ov[12 + j];
                }
                double f = ols_predict(o, vv) * span_d;
                if (!(f < 4e18)) f = 4e18;                       // so that rounding is defined
                if (f < -4e18) f = -4e18;
                int64_t v = a + (int64_t)llround(f);
                pr[10 + q] = v < lo ? lo : (v > hi ? hi : v);
            }
        }
        np = 12;
        __int128 num = 0, den = 0;
        int64_t smin = INT64_MAX, nearest = 0;
        for (int i = 0; i < np; i++) {
            int64_t S = 0;
            if (iA >= 0) S += err[iA * G_NP + i];
            if (iB >= 0) S += err[iB * G_NP + i];
            if (iC >= 0) S += err[iC * G_NP + i];
            if (iD >= 0) S += err[iD * G_NP + i];
            if (S < smin) { smin = S; nearest = pr[i]; }
            S >>= shift;
            __int128 wgt = ((__int128)1 << 40) / ((__int128)S * S + 1);
            num += wgt * pr[i];
            den += wgt;
        }
        int64_t pw = den ? (int64_t)(num / den) : nearest;   // all may be too far off to weigh anything
        int tex = (a > pw) | (b > pw) << 1 | (cc > pw) << 2 | (d > pw) << 3 | (aa > pw) << 4 | (bb > pw) << 5;
        int aq = qlog(smin >> shift);
        int bi = (k * 16 + aq) * 64 + tex;
        int64_t P = pw + (bcnt[bi] ? bsum[bi] / bcnt[bi] : 0);
        if (P < lo) P = lo;
        if (P > hi) P = hi;

        int zl = iA >= 0 ? zs[iA] : 0, zu = iB >= 0 ? zs[iB] : 0;
        int zd = iD >= 0 ? zs[iD] : 0, zul = iC >= 0 ? zs[iC] : 0;
        int zc = k > 0 ? zs[s - 1] : 0;
        uint32_t kk = (uint32_t)k;
        g.h[0] = kk;
        g.h[1] = kk | (uint32_t)aq << 8;
        g.h[2] = kk | (uint32_t)cap(zl, 15) << 8 | (uint32_t)cap(zu, 15) << 12;
        g.h[3] = kk | (uint32_t)cap(zc, 31) << 8 | (uint32_t)aq << 14 | (uint32_t)(k > 0) << 20;
        g.h[4] = kk | (uint32_t)tex << 8 | (uint32_t)cap(aq, 7) << 14;
        g.h[5] = kk | (uint32_t)cap(zl, 15) << 8 | (uint32_t)cap(zu, 15) << 12 | (uint32_t)cap(zd, 15) << 16 |
                 (uint32_t)cap(zul, 15) << 20;
        g.h[6] = kk | (uint32_t)qlog(llabs(a - b) >> shift) << 8 | (uint32_t)qlog(llabs(b - d) >> shift) << 12 |
                 (uint32_t)qlog(llabs(a - cc) >> shift) << 16 | (uint32_t)qlog(llabs(b - bb) >> shift) << 20;
        int level = qlog((P - lo) >> shift);
        int eA = iA >= 0 ? es[iA] : 0, eB = iB >= 0 ? es[iB] : 0, eC = iC >= 0 ? es[iC] : 0;
        int eD = iD >= 0 ? es[iD] : 0, eP = k > 0 ? es[s - 1] : 0;
        g.h[7] = kk | (uint32_t)level << 8 | (uint32_t)aq << 12;
        g.h[8] = kk | (uint32_t)(eA + 16) << 8 | (uint32_t)(eB + 16) << 13 | (uint32_t)(eC + 16) << 18;
        g.h[9] = kk | (uint32_t)(eP + 16) << 8 | (uint32_t)aq << 13 | (uint32_t)(eA + 16) << 17;
        g.h[10] = kk | (uint32_t)(eB + 16) << 8 | (uint32_t)(eD + 16) << 13 | (uint32_t)level << 18;
        {
            int64_t dl = (pr[9] - pw) >> shift;
            int sd = dl < 0 ? -qlog(-dl) : qlog(dl);
            g.h[11] = kk | (uint32_t)(sd + 16) << 8 | (uint32_t)aq << 13 | (uint32_t)tex << 17;
        }
        {
            int64_t S9 = 0;
            if (iA >= 0) S9 += err[iA * G_NP + 9];
            if (iB >= 0) S9 += err[iB * G_NP + 9];
            if (iC >= 0) S9 += err[iC * G_NP + 9];
            if (iD >= 0) S9 += err[iD * G_NP + 9];
            int64_t span = hi - lo + 1;
            int fine = (int)(((P - lo) * 32) / (span > 0 ? span : 1));
            g.h[12] = kk | (uint32_t)qlog(S9 >> shift) << 8 | (uint32_t)cap(zl, 15) << 12 | (uint32_t)cap(zu, 15) << 16;
            g.h[13] = kk | (uint32_t)fine << 8 | (uint32_t)qlog(S9 >> shift) << 14;
        }
        {
            // Exact values, at about 12 bits: the coder learns which values the data really takes.
            uint32_t ea = (uint32_t)((a - lo) >> shift), eb = (uint32_t)((b - lo) >> shift);
            uint32_t ep = (uint32_t)((P - lo) >> shift);
            g.h[14] = mix32(kk | ep << 8) ^ 0x1234567u;
            g.h[15] = mix32(mix32(kk | ea << 8) + eb) ^ 0x7654321u;
            uint32_t ex = k > 0 ? (uint32_t)((x[s - 1] - lo) >> shift) : 0;
            g.h[16] = mix32(mix32(kk | ep << 8) + ea) ^ 0x2468ACEu;
            g.h[17] = mix32(mix32(kk | ex << 8) + ep) ^ 0x13579BDu;
            uint32_t ex2 = k > 1 ? (uint32_t)((x[s - 2] - lo) >> shift) : 0;
            g.h[18] = mix32(mix32(mix32(kk | ex << 8) + ex2) + ep) ^ 0x0F0F0F0u;
            g.h[19] = mix32(mix32(kk | ex << 8) + ea) ^ 0x3C3C3C3u;
        }
        g.apm_ctx = k * 16 + aq;
        {
            // Online and block least squares, MED, gradient, left, above, and the three cross-channel ones.
            static const int dyn_pred[G_NDYN] = {10, 11, 9, 1, 0, 2, 3, 5, 6, 7};
            for (int q = 0; q < G_NDYN; q++) {
                int64_t e = pr[dyn_pred[q]] - P;
                g.ue[q] = e >= 0 ? (uint64_t)e << 1 : ((uint64_t)(-e) << 1) - 1;
                g.dbase[q] = kk | (uint32_t)q << 2 | (uint32_t)cap(aq, 7) << 16;
            }
        }

        uint64_t u = 0;
        if (!c->decoding) {
            int64_t e = x[s] - P;
            u = e >= 0 ? (uint64_t)e << 1 : ((uint64_t)(-e) << 1) - 1;
        }
        u = grid_code_u(&g, c, u, bits + 1);
        if (c->decoding) {
            int64_t e = (u & 1) ? -(int64_t)(u >> 1) - 1 : (int64_t)(u >> 1);
            x[s] = P + e;
        }
        zs[s] = (uint8_t)bitlen(u);
        {
            int64_t e = x[s] - P;
            int qe = e < 0 ? -qlog(-e >> shift) : qlog(e >> shift);
            es[s] = (int8_t)qe;
        }
        for (int q = 0; q < G_OLS; q++) {
            Ols *o = &ols[k * G_OLS + q];
            double vv[G_ON];
            if (q == 0) {
                memcpy(vv, ov, sizeof(double) * (size_t)o->n);
            } else {
                for (int j = 0; j < 6; j++) vv[j] = ov[j];
                if (k > 0) for (int j = 0; j < 3; j++) vv[6 + j] = ov[12 + j];
            }
            ols_update(o, vv, (double)(x[s] - a) / span_d);
        }
        for (int i = 0; i < np; i++) {
            int64_t e = llabs(x[s] - pr[i]);
            err[s * G_NP + i] = (int32_t)(e > (1 << 30) ? (1 << 30) : e);
        }
        bsum[bi] += x[s] - pw;
        if (++bcnt[bi] >= 255) {
            bsum[bi] /= 2;
            bcnt[bi] /= 2;
        }
    }
    free(g.t);
    free(g.w);
    free(err);
    free(zs);
    free(es);
    free(g.apm);
    free(bsum);
    free(bcnt);
    free(ols);
    return 0;
}

int64_t grid_encode(const int64_t *x, int64_t n, int64_t W, int C, int64_t lo, int64_t hi, int shift,
                    const int32_t *coef, const int8_t *csh, int64_t brows, uint8_t *out, int64_t cap_, int lr) {
    init_tables();
    Coder c = {0};
    c.x2 = 0xffffffffu;
    c.out = out;
    c.cap = cap_;
    int rc = grid_run(&c, (int64_t *)x, n, W, C, lo, hi, shift, coef, csh, brows, lr);
    if (rc) return rc;
    if (c.o < c.cap) c.out[c.o++] = (uint8_t)((c.x1 >> 24) + 1);
    else c.overflow = 1;
    return c.overflow ? -1 : c.o;
}

int grid_decode(const uint8_t *in, int64_t inlen, int64_t *x, int64_t n, int64_t W, int C, int64_t lo,
                int64_t hi, int shift, const int32_t *coef, const int8_t *csh, int64_t brows, int lr) {
    init_tables();
    Coder c = {0};
    c.decoding = 1;
    c.x2 = 0xffffffffu;
    c.in = in;
    c.inlen = inlen;
    for (int k = 0; k < 4; k++) c.x = (c.x << 8) | (c.ip < c.inlen ? c.in[c.ip++] : 0);
    return grid_run(&c, x, n, W, C, lo, hi, shift, coef, csh, brows, lr);
}
