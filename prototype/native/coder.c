// Sequential kernels for the prototype: a context-mixing arithmetic coder and the
// decoders whose every step depends on the step before (prediction, inverse BWT, MTF).
// Everything is integer arithmetic, so encoder and decoder agree bit for bit on any machine.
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

// ---------------------------------------------------------------- the model
#define HASH_BITS 22
#define NHASH 4          // orders 2, 3, 4, 6
#define NIN 8            // order 0, order 1, NHASH hashed orders, match, bias
#define MATCH_MIN 6
#define MATCH_BITS 20
static const int hash_orders[NHASH] = {2, 3, 4, 6};

typedef struct {
    uint32_t t0[256];
    uint32_t *t1;
    uint32_t *th[NHASH];
    uint32_t ctx[NHASH];     // hash of the last k bytes, at the start of a byte
    uint32_t *slot[NIN];
    int x[NIN];
    int *w;                  // weight sets, NIN each
    int wsel;
    // match model
    const uint8_t *buf;      // bytes seen so far (the input when encoding, the output when decoding)
    int64_t pos;
    uint32_t *mtab;
    int64_t mptr;
    int mlen;
    int mbit;                // expected bit, or -1
    uint32_t msm[64 * 2];
    uint32_t *mslot;
    // per-bit state
    int c0;                  // 1, then the bits of the current byte below a leading 1
    int bitpos;
    uint64_t hist;           // last 8 bytes
    int pr;
    int lr;
} Model;

static int model_init(Model *m, const uint8_t *buf, int lr) {
    memset(m, 0, sizeof *m);
    m->t1 = malloc(sizeof(uint32_t) << 16);
    m->w = malloc(sizeof(int) * NIN * 256 * 3);
    m->mtab = calloc((size_t)1 << MATCH_BITS, sizeof(uint32_t));
    int ok = m->t1 && m->w && m->mtab;
    for (int k = 0; k < NHASH; k++) {
        m->th[k] = malloc(sizeof(uint32_t) << HASH_BITS);
        ok = ok && m->th[k];
    }
    if (!ok) return 0;
    for (int i = 0; i < 256; i++) m->t0[i] = 1u << 31;
    for (int i = 0; i < 65536; i++) m->t1[i] = 1u << 31;
    for (int k = 0; k < NHASH; k++)
        for (size_t i = 0; i < ((size_t)1 << HASH_BITS); i++) m->th[k][i] = 1u << 31;
    for (int i = 0; i < 128; i++) m->msm[i] = 1u << 31;
    for (int i = 0; i < NIN * 256 * 3; i++) m->w[i] = 20000;
    m->buf = buf;
    m->c0 = 1;
    m->lr = lr;
    m->mbit = -1;
    return 1;
}

static void model_free(Model *m) {
    free(m->t1);
    free(m->w);
    free(m->mtab);
    for (int k = 0; k < NHASH; k++) free(m->th[k]);
}

static inline uint32_t mix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

static void model_predict(Model *m) {
    int c0 = m->c0;
    uint32_t c1 = (uint32_t)(m->hist & 0xff);
    m->slot[0] = &m->t0[c0];
    m->slot[1] = &m->t1[(c1 << 8) | (uint32_t)c0];
    for (int k = 0; k < NHASH; k++) {
        uint32_t h = mix32(m->ctx[k] + (uint32_t)c0 * 0x9E3779B1u) >> (32 - HASH_BITS);
        m->slot[2 + k] = &m->th[k][h];
    }
    for (int i = 0; i < 2 + NHASH; i++) m->x[i] = stretch(counter_p(*m->slot[i]));

    // The match model predicts the bit that followed the last occurrence of this context.
    m->mbit = -1;
    m->mslot = 0;
    m->x[2 + NHASH] = 0;
    if (m->mlen > 0) {
        int expected = m->buf[m->mptr];
        if (((expected | 256) >> (8 - m->bitpos)) == c0) {
            m->mbit = (expected >> (7 - m->bitpos)) & 1;
            int len = m->mlen > 31 ? 31 : m->mlen;
            m->mslot = &m->msm[len * 2 + m->mbit];
            m->x[2 + NHASH] = stretch(counter_p(*m->mslot));
        }
    }
    m->x[NIN - 1] = 256;

    int sel = m->mlen == 0 ? 0 : (m->mlen < 16 ? 1 : 2);
    m->wsel = (sel * 256 + c0) * NIN;
    int64_t dot = 0;
    for (int i = 0; i < NIN; i++) dot += (int64_t)m->x[i] * m->w[m->wsel + i];
    int p = squash((int)(dot >> 16));
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    m->pr = p;
}

static void model_update(Model *m, int y) {
    int err = ((y << 12) - m->pr) * m->lr;
    for (int i = 0; i < NIN; i++) m->w[m->wsel + i] += (m->x[i] * err) >> 13;  // lr is in eighths
    for (int i = 0; i < 2 + NHASH; i++) counter_update(m->slot[i], y, 1023);
    if (m->mslot) counter_update(m->mslot, y, 255);
    if (m->mbit >= 0 && m->mbit != y) m->mlen = 0;

    m->c0 = (m->c0 << 1) | y;
    m->bitpos++;
    if (m->bitpos < 8) return;

    // A whole byte: advance the contexts and the match.
    int byte = m->c0 & 255;
    m->c0 = 1;
    m->bitpos = 0;
    m->hist = (m->hist << 8) | (uint64_t)byte;
    m->pos++;
    for (int k = 0; k < NHASH; k++) {
        int ord = hash_orders[k];
        uint64_t mask = ord >= 8 ? ~0ull : ((1ull << (8 * ord)) - 1);
        uint64_t v = m->hist & mask;
        m->ctx[k] = mix32((uint32_t)v ^ mix32((uint32_t)(v >> 32) + (uint32_t)ord * 0x51ED27u));
    }
    if (m->mlen > 0) {
        m->mlen++;
        m->mptr++;
    }
    if (m->pos >= MATCH_MIN) {
        uint64_t v = m->hist & ((1ull << (8 * MATCH_MIN)) - 1);
        uint32_t h = mix32((uint32_t)v ^ mix32((uint32_t)(v >> 32))) >> (32 - MATCH_BITS);
        if (m->mlen == 0) {
            int64_t cand = m->mtab[h];
            if (cand > 0) {
                int len = 0;
                while (len < 64 && cand - 1 - len >= 0 && m->buf[cand - 1 - len] == m->buf[m->pos - 1 - len]) len++;
                if (len >= MATCH_MIN) {
                    m->mlen = len;
                    m->mptr = cand;
                }
            }
        }
        m->mtab[h] = (uint32_t)m->pos;
    }
}

// ---------------------------------------------------------------- arithmetic coder
// Returns the number of bytes written, or -1 if the output would not fit in cap.
int64_t cm_encode(const uint8_t *in, int64_t n, uint8_t *out, int64_t cap, int lr) {
    init_tables();
    Model m;
    if (!model_init(&m, in, lr)) return -2;
    uint32_t x1 = 0, x2 = 0xffffffffu;
    int64_t o = 0;
    for (int64_t i = 0; i < n; i++) {
        int c = in[i];
        for (int b = 7; b >= 0; b--) {
            int y = (c >> b) & 1;
            model_predict(&m);
            uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)m.pr) >> 12);
            if (y) x2 = xmid;
            else x1 = xmid + 1;
            model_update(&m, y);
            while (((x1 ^ x2) & 0xff000000u) == 0) {
                if (o >= cap) { model_free(&m); return -1; }
                out[o++] = (uint8_t)(x2 >> 24);
                x1 <<= 8;
                x2 = (x2 << 8) | 255;
            }
        }
    }
    for (int k = 0; k < 4; k++) {
        if (o >= cap) { model_free(&m); return -1; }
        out[o++] = (uint8_t)(x1 >> 24);
        x1 <<= 8;
    }
    model_free(&m);
    return o;
}

int cm_decode(const uint8_t *in, int64_t inlen, uint8_t *out, int64_t n, int lr) {
    init_tables();
    Model m;
    if (!model_init(&m, out, lr)) return -2;
    uint32_t x1 = 0, x2 = 0xffffffffu, x = 0;
    int64_t ip = 0;
    for (int k = 0; k < 4; k++) x = (x << 8) | (ip < inlen ? in[ip++] : 0);
    for (int64_t i = 0; i < n; i++) {
        int c = 0;
        for (int b = 0; b < 8; b++) {
            model_predict(&m);
            uint32_t xmid = x1 + (uint32_t)(((uint64_t)(x2 - x1) * (uint32_t)m.pr) >> 12);
            int y = x <= xmid;
            if (y) x2 = xmid;
            else x1 = xmid + 1;
            c = (c << 1) | y;
            // The match model reads the output, so the byte has to be there before its last update.
            if (b == 7) out[i] = (uint8_t)c;
            model_update(&m, y);
            while (((x1 ^ x2) & 0xff000000u) == 0) {
                x1 <<= 8;
                x2 = (x2 << 8) | 255;
                x = (x << 8) | (ip < inlen ? in[ip++] : 0);
            }
        }
    }
    model_free(&m);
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
