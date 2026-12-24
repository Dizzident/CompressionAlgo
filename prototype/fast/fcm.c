// An experiment in speed: a small context-mixing coder for bytes, run on segments in parallel.
// It measures how much ratio a coder fast enough for 100 MB/s keeps.
//
//   cc -O3 -march=native -pthread fcm.c -o fcm && ./fcm FILE...
//
// Each segment of the input is coded by its own predictor, so segments run on their own threads.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------------------------------------------------------------- logistic helpers
static int squash_tab[4096];
static short stretch_tab[4096];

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
    for (int d = -2048; d < 2048; d++) squash_tab[d + 2048] = squash_calc(d);
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
        int v = squash_calc(x);
        for (int i = pi; i <= v; i++) stretch_tab[i] = (short)x;
        pi = v + 1;
    }
    for (int i = pi; i < 4096; i++) stretch_tab[i] = 2047;
}

static inline int squash(int d) {
    d = d > 2047 ? 2047 : d < -2047 ? -2047 : d;
    return squash_tab[d + 2048];
}
static inline int stretch(int p) { return stretch_tab[p]; }

// ---------------------------------------------------------------- the binary arithmetic coder
typedef struct {
    uint32_t x1, x2, x;
    uint8_t *out;
    const uint8_t *in;
    int64_t o, ip, inlen;
} Coder;

static inline void enc_bit(Coder *c, int bit, int p) {
    uint32_t xmid = c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * (uint32_t)p) >> 12);
    if (bit) c->x2 = xmid; else c->x1 = xmid + 1;
    while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
        c->out[c->o++] = (uint8_t)(c->x2 >> 24);
        c->x1 <<= 8;
        c->x2 = (c->x2 << 8) | 255;
    }
}

static inline int dec_bit(Coder *c, int p) {
    uint32_t xmid = c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * (uint32_t)p) >> 12);
    int bit = c->x <= xmid;
    if (bit) c->x2 = xmid; else c->x1 = xmid + 1;
    while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
        c->x = (c->x << 8) | (c->ip < c->inlen ? c->in[c->ip++] : 0);
        c->x1 <<= 8;
        c->x2 = (c->x2 << 8) | 255;
    }
    return bit;
}

// ---------------------------------------------------------------- the predictor
// Probabilities are 16 bits. Order 1 is a direct table; orders 2, 3 and 5 are hashed, with a bucket
// of 16 probabilities for each nibble so that four bits share a cache line.
#ifndef HBITS
#define HBITS 22
#endif
#define NIN 6
typedef struct {
    uint16_t o0[256];
    uint16_t o1[65536];
    uint16_t *h;             // 3 hashed orders, 2^HBITS each
    uint16_t *slot[NIN];
    int st[NIN];
    int w[256 * NIN];
    uint32_t hash[3], base[3];
    int c0, c1, bitpos, pr, pm;
    uint32_t c4;
} Predictor;

static inline uint32_t mix32(uint32_t h) {
    h ^= h >> 16; h *= 0x7feb352dU; h ^= h >> 15; h *= 0x846ca68bU; h ^= h >> 16;
    return h;
}

static void predictor_init(Predictor *m) {
    memset(m, 0, sizeof *m);
    m->h = malloc(sizeof(uint16_t) << HBITS) ;
    for (int i = 0; i < (1 << HBITS); i++) m->h[i] = 32768;
    for (int i = 0; i < 256; i++) m->o0[i] = 32768;
    for (int i = 0; i < 65536; i++) m->o1[i] = 32768;
    for (int i = 0; i < 256 * NIN; i++) m->w[i] = 20000;
    m->c0 = 1;
    m->pr = 2048;
}

static void set_buckets(Predictor *m) {
    uint32_t mask = ((1u << HBITS) - 1) & ~15u;
    uint32_t nib = m->bitpos == 0 ? 0 : (uint32_t)m->c0 * 0x9E3779B1u;
    for (int i = 0; i < 3; i++) m->base[i] = (mix32(m->hash[i] + nib) & mask);
}

static inline int predictor_p(Predictor *m) {
    int c0 = m->c0;
    int k = m->bitpos - 4;   // index in the nibble's bucket: 1..15
    int ni = k < 0 ? c0 : (1 << k) | (c0 & ((1 << k) - 1));
    m->slot[0] = &m->o0[c0];
    m->slot[1] = &m->o1[(m->c1 << 8) | c0];
    for (int i = 0; i < 3; i++) m->slot[2 + i] = &m->h[m->base[i] + ni];
    int dot = 0;
    int *w = &m->w[c0 * NIN];
    for (int i = 0; i < 5; i++) {
        m->st[i] = stretch(*m->slot[i] >> 4);
        dot += m->st[i] * w[i];
    }
    m->st[5] = 256;
    dot += 256 * w[5];
    int p = squash(dot >> 16);
    m->pm = p;
    m->pr = p < 1 ? 1 : p > 4095 ? 4095 : p;
    return m->pr;
}

static inline void predictor_update(Predictor *m, int y) {
    // the mixer
    int err = (y << 12) - m->pm;
    int *w = &m->w[m->c0 * NIN];
    for (int i = 0; i < NIN; i++) w[i] += (m->st[i] * err) >> 14;
    // the counters
    for (int i = 0; i < 5; i++) {
        int v = *m->slot[i];
        if (y) v += (65536 - v) >> 4; else v -= v >> 4;
        *m->slot[i] = (uint16_t)v;
    }
    m->c0 = (m->c0 << 1) | y;
    m->bitpos++;
    if (m->bitpos == 8) {
        int c = m->c0 & 255;
        m->c4 = (m->c4 << 8) | (uint32_t)c;
        m->c1 = c;
        m->c0 = 1;
        m->bitpos = 0;
        m->hash[0] = (m->c4 & 0xffff) * 0x2F0F3D5Bu + 1;
        m->hash[1] = (m->c4 & 0xffffff) * 0x6F4F2A35u + 2;
        m->hash[2] = mix32(m->c4) * 0x3C6EF372u + (uint32_t)(m->c4 >> 0) + 3;
        set_buckets(m);
    } else if (m->bitpos == 4) {
        set_buckets(m);
    }
}

// ---------------------------------------------------------------- one segment
static int64_t seg_encode(const uint8_t *in, int64_t n, uint8_t *out) {
    Predictor *m = malloc(sizeof *m);
    predictor_init(m);
    set_buckets(m);
    Coder c = {0, 0xffffffffu, 0, out, NULL, 0, 0, 0};
    for (int64_t i = 0; i < n; i++) {
        int byte = in[i];
        for (int b = 7; b >= 0; b--) {
            int bit = (byte >> b) & 1;
            enc_bit(&c, bit, predictor_p(m));
            predictor_update(m, bit);
        }
    }
    out[c.o++] = (uint8_t)((c.x1 >> 24) + 1);
    free(m->h);
    free(m);
    return c.o;
}

static void seg_decode(const uint8_t *in, int64_t inlen, uint8_t *out, int64_t n) {
    Predictor *m = malloc(sizeof *m);
    predictor_init(m);
    set_buckets(m);
    Coder c = {0, 0xffffffffu, 0, NULL, in, 0, 0, inlen};
    for (int k = 0; k < 4; k++) c.x = (c.x << 8) | (c.ip < inlen ? in[c.ip++] : 0);
    for (int64_t i = 0; i < n; i++) {
        for (int b = 0; b < 8; b++) {
            int bit = dec_bit(&c, predictor_p(m));
            predictor_update(m, bit);
        }
        out[i] = (uint8_t)m->c1;
    }
    free(m->h);
    free(m);
}

// ---------------------------------------------------------------- segments on threads
typedef struct {
    const uint8_t *in;
    uint8_t *out;
    int64_t n, size;
} Job;

static void *enc_job(void *a) { Job *j = a; j->size = seg_encode(j->in, j->n, j->out); return NULL; }
static void *dec_job(void *a) { Job *j = a; seg_decode(j->in, j->size, j->out, j->n); return NULL; }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    init_tables();
    int segs[] = {1, 8, 16};
    for (int a = 1; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f) { perror(argv[a]); return 1; }
        fseek(f, 0, SEEK_END);
        int64_t n = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint8_t *in = malloc(n), *back = malloc(n);
        if (fread(in, 1, n, f) != (size_t)n) return 1;
        fclose(f);
        printf("%-60s %8lld", argv[a], (long long)n);
        for (int s = 0; s < 3; s++) {
            int k = segs[s];
            Job jobs[16];
            pthread_t th[16];
            int64_t per = (n + k - 1) / k, total = 0;
            for (int i = 0; i < k; i++) {
                int64_t start = i * per, len = start >= n ? 0 : (n - start < per ? n - start : per);
                jobs[i] = (Job){in + start, malloc(len + len / 2 + 64), len, 0};
            }
            double t0 = now();
            for (int i = 0; i < k; i++) pthread_create(&th[i], NULL, enc_job, &jobs[i]);
            for (int i = 0; i < k; i++) pthread_join(th[i], NULL);
            double t1 = now();
            for (int i = 0; i < k; i++) total += jobs[i].size + 4;
            Job djobs[16];
            for (int i = 0; i < k; i++) djobs[i] = (Job){jobs[i].out, back + i * per, jobs[i].n, jobs[i].size};
            double t2 = now();
            for (int i = 0; i < k; i++) pthread_create(&th[i], NULL, dec_job, &djobs[i]);
            for (int i = 0; i < k; i++) pthread_join(th[i], NULL);
            double t3 = now();
            int ok = memcmp(in, back, n) == 0;
            printf("  | %2d seg %8lld %6.1f MB/s %6.1f MB/s %s", k, (long long)total, n / (t1 - t0) / 1e6,
                   n / (t3 - t2) / 1e6, ok ? "ok" : "BAD");
            for (int i = 0; i < k; i++) free(jobs[i].out);
        }
        printf("\n");
        free(in);
        free(back);
    }
    return 0;
}
