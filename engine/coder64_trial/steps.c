// The C half of compare.sh: makes scripts of coder steps, and codes and decodes them with prototype/fast/coder.h.
//   steps gen SEED CASES MODE OPS        makes scripts (src/main.rt has the format)
//   steps e OPS STREAMS                  codes them
//   steps d OPS STREAMS VALUES           decodes them
//   steps hurt SEED STREAMS OUT          the same streams, damaged: bits turned, cut, longer, or all other bytes
#include "coder.h"
static uint64_t S;
static uint64_t rnd(void) { S += 0x9E3779B97F4A7C15ull; uint64_t z = S; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static uint64_t below(uint64_t n) { return rnd() % n; }
typedef struct { uint8_t kind, ctx; uint16_t p; uint64_t v; } __attribute__((packed)) Op;
static uint8_t *slurp(const char *f, int64_t *n) { FILE *h = fopen(f, "rb"); if (!h) exit(3); fseek(h, 0, SEEK_END); *n = ftell(h); rewind(h); uint8_t *b = malloc(*n + 1); if (fread(b, 1, *n, h) != (size_t)*n) exit(3); fclose(h); return b; }
static long tail[9], deep, near_, words2;
static uint64_t step(Coder *c, Res *r, const Op *o) {
    if (o->kind == 0) return (uint64_t)code(c, o->v != 0, o->p);
    if (o->kind == 1) return (uint64_t)code_byte(c, (int)(o->v & 255));
    return res_code(r, c, o->ctx, o->v);
}
static int width(uint64_t v) { return ilog2u(v); }
int main(int argc, char **argv) {
    static Res r;
    if (!strcmp(argv[1], "gen")) {
        S = strtoull(argv[2], 0, 0) * 1000003;
        const long cases = atol(argv[3]);
        const int mode0 = atoi(argv[4]);
        FILE *f = fopen(argv[5], "wb");
        static Op op[1 << 16];
        
        for (long q = 0; q < cases; q++) {
            const int mode = mode0 < 0 ? (int)below(7) : mode0;
            uint32_t n = mode == 5 ? (uint32_t)below(6) : mode == 3 ? 1 + (uint32_t)below(30000) : 1 + (uint32_t)below(300);
            Coder c;
            coder_init_enc(&c, 8);
            res_init(&r);
            for (uint32_t i = 0; i < n; i++) {
                Op *o = &op[i];
                *o = (Op){0, (uint8_t)below(64), (uint16_t)below(4096), 0};
                const uint64_t R = c.x2 - c.x1;
                if (!below(16)) { static const uint16_t odd[] = {0, 1, 2, 2047, 2048, 4094, 4095}; o->p = odd[below(7)]; }
                if (mode == 0 || mode == 5) { o->kind = !below(6) ? 1 : 0; o->v = o->kind ? below(256) : below(4096) < o->p; if (!below(50)) o->v ^= 1; }
                else if (mode == 1 || mode == 6) {      // keep a multiple of 2^32 between the bounds while they close in on it
                    const uint64_t M = ((c.x1 >> 32) + 1 + below((c.x2 >> 32) - (c.x1 >> 32))) << 32, low = M - c.x1;    // x1 < M <= x2
                    const uint64_t part = R >> 12;
                    if (R < (1ull << (13 + below(10))) && below(mode == 6 ? 2 : 8)) {     // close: anything may come now
                        near_++;
                        o->kind = !below(3); o->v = o->kind ? below(256) : below(2);
                        if (!o->kind && below(2)) { static const uint16_t odd[] = {0, 1, 2048, 4095}; o->p = odd[below(4)]; }
                    } else if (mode == 6 && R >> 8 && below(2)) {       // the byte whose part of the range holds it
                        o->kind = 1; const uint64_t b = (low + (below(2) ? 0 : -1)) / (R >> 8); o->v = b > 255 ? 255 : b;
                    } else {
                        // the split just above M, or just below it
                        const uint64_t at = part ? low / part : 2048;
                        int64_t p = (int64_t)at + (int64_t)below(4) - 1;
                        o->p = (uint16_t)(p < 0 ? 0 : p > 4095 ? 4095 : p);
                        o->v = c.x1 + part * o->p >= M;
                    }
                } else if (mode == 2) { o->kind = below(4) != 0; o->p = 2048; o->v = o->kind ? below(256) : below(2); }
                else if (mode == 3) { const int up = (int)(q & 1); o->p = up ? 4095 : (uint16_t)(q >> 1 & 1); o->v = up; if (!below(9000)) o->v ^= 1; }
                else { o->kind = below(5) ? 2 : (uint8_t)below(2); o->v = o->kind == 2 ? rnd() >> (1 + below(63)) : o->kind ? below(256) : below(2); o->ctx = (uint8_t)(below(3) ? width(o->v) % 64 : o->ctx); }
                const int64_t was = c.o;
                step(&c, &r, o);
                words2 += c.o - was >= 8;
                if (!((c.x1 ^ c.x2) >> 32)) { fprintf(stderr, "bounds with the same 32 bits\n"); return 1; }
                if (c.x2 - c.x1 < 4096) deep++;
            }
            const int64_t was = c.o; coder_finish(&c); tail[c.o - was]++; free(c.out);
            fwrite(&n, 4, 1, f); fwrite(op, sizeof *op, n, f);
        }
        fclose(f);
        fprintf(stderr, "ends of 0..8 bytes:"); for (int k = 0; k < 9; k++) fprintf(stderr, " %ld", tail[k]);
        fprintf(stderr, "; bounds closer than 4096: %ld; 8 bytes or more at one step: %ld\n", deep, words2);
        return 0;
    }
    int64_t no, ns, i = 0, j = 0;
    if (!strcmp(argv[1], "hurt")) {
        S = strtoull(argv[2], 0, 0);
        uint8_t *s = slurp(argv[3], &ns);
        FILE *f = fopen(argv[4], "wb");
        static uint8_t b[1 << 21];
        while (j < ns) {
            uint32_t n; memcpy(&n, s + j, 4); memcpy(b, s + j + 4, n); j += 4 + n;
            const int how = (int)below(6);
            if (how == 0 && n) b[below(n)] ^= (uint8_t)(1 << below(8));
            if (how == 1) n = (uint32_t)below(n + 1);
            if (how == 2) { const uint32_t more = 1 + (uint32_t)below(12); for (uint32_t k = 0; k < more; k++) b[n + k] = (uint8_t)(below(2) ? 255 : below(256)); n += more; }
            if (how == 3) for (uint32_t k = 0; k < n; k++) b[k] = (uint8_t)rnd();
            if (how == 4) memset(b, below(2) ? 255 : 0, n);
            if (how == 5 && n > 4) { const uint32_t a = (uint32_t)below(n - 4); memmove(b + a, b + a + 4, n - a - 4); n -= 4; }
            fwrite(&n, 4, 1, f); fwrite(b, 1, n, f);
        }
        return fclose(f);
    }
    uint8_t *ops = slurp(argv[2], &no);
    FILE *f = fopen(argv[1][0] == 'e' ? argv[3] : argv[4], "wb");
    uint8_t *s = argv[1][0] == 'd' ? slurp(argv[3], &ns) : NULL;
    
    long steps = 0, wrong = 0, over = 0, count = 0;
    while (i < no) {
        uint32_t n; memcpy(&n, ops + i, 4); i += 4;
        Coder c;
        res_init(&r);
        uint8_t *in = NULL;
        if (s) { uint32_t len; memcpy(&len, s + j, 4); in = malloc(len ? len : 1); memcpy(in, s + j + 4, len); j += 4 + len; coder_init_dec(&c, in, len); }   // of its own, so that reading beyond it is noticed
        else coder_init_enc(&c, 8);
        for (uint32_t k = 0; k < n; k++, i += sizeof(Op), steps++) {
            Op o; memcpy(&o, ops + i, sizeof o);
            const uint64_t v = o.v;
            if (s) o.v = rnd() & (o.kind == 1 ? 255 : 1);
            uint64_t got = step(&c, &r, &o);
            if (s) { wrong += got != v; if (coder_over(&c)) { got |= 1ull << 63; over++; } fwrite(&got, 8, 1, f); }
        }
        if (!s) { const uint32_t len = (uint32_t)coder_finish(&c); fwrite(&len, 4, 1, f); fwrite(c.out, 1, len, f); free(c.out); }
        free(in); count++;
    }
    fclose(f);
    fprintf(stderr, "%s: %ld scripts, %ld steps, %ld wrong values, %ld times read too far\n", argv[1], count, steps, wrong, over);
    return 0;
}
