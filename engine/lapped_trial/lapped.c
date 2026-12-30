// lapped make SEED COUNT CASES: writes made-up sound, coded by lap_block() and lap_rest() of prototype/fast/lapped.h. lapped back CASES OUT: decodes it, as lapped_decode() of
// prototype/fast/fast.c does. CASES and OUT are as in src/main.rt. `make` also writes the right samples to CASES.right.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
#include "made_sound.h"
static void w4(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void make(FILE *f, FILE *right) {
    Sound s = made_sound(-1);
    w4(f, (uint32_t)s.stream.n); w4(f, (uint32_t)s.N); w4(f, (uint32_t)s.runs);
    fwrite(s.trees.p, 1, 16, f); fwrite(s.spans.p, 1, s.spans.n, f); fwrite(s.stream.p, 1, (size_t)s.stream.n, f);
    fputc(1, right); fwrite(s.samples.p, 1, (size_t)s.samples.n, right);
    free_sound(&s);
}

static void back(const uint8_t *d, const uint8_t *in, int64_t size, int64_t N, int runs, Buf *out) {
    LapPredictor *m = malloc(sizeof *m);
    lap_predictor(m);
    const int64_t begun = out->n;
    jmp_buf fault;
    if (setjmp(fault)) { g_fault = NULL; out->n = begun; const uint8_t no = 0; put(out, &no, 1); return; }
    g_fault = &fault;
    for (int t = 0; t < 2; t++) {
        uint8_t depth[16];
        for (int i = 0; i < 16; i += 2) { uint8_t v = *d++; depth[i] = v & 15; depth[i + 1] = v >> 4; }
        int leaf = 0, node = 1;
        ztree_build(&m->zt[t], depth, &leaf, &node, 0, 16);
        must(node > 1);
    }
    const uint8_t yes = 1;
    put(out, &yes, 1);
    Coder c;
    coder_init_dec(&c, (uint8_t *)in, size);
    int16_t *q = malloc(2 * (N + 8 * LP_LONG)), *lev = malloc(2 * (N + 8 * LP_LONG)), *x = malloc(2 * N + 2), y[LP_POSTS];
    double *sum = calloc(N + 1, sizeof(double));
    int64_t at = 0;
    for (int i = 0; i < runs; i++) {
        uint32_t span[3];
        memcpy(span, d + 12 * i, 12);
        LapBlk *b = malloc(sizeof *b * (N / LP_SHORT + 3));
        int16_t *qq = q, *ll = lev;
        const int n = (int)span[1];
        must(n >= 1 && n <= N / LP_SHORT + 1);
        b[0] = (LapBlk){at + span[0], (uint8_t)(span[2] & 1), (uint8_t)(span[2] >> 1), 0};
        for (int j = 0; j < n; j++) {
            if (j) b[j] = (LapBlk){b[j - 1].c + (lp_m(b[j - 1].t) + lp_m(b[j - 1].r)) / 2, b[j - 1].r, b[j - 1].t, 0};
            must(b[j].c <= N && !coder_over(&c));
            lap_block(m, &c, b + j, y, ll, qq);
            qq += lp_m(b[j].t); ll += lp_m(b[j].t);
        }
        lap_synth(b, n, q, lev, sum, N);
        lap_rest(m, &c, sum, x, b->c, b[n - 1].c);
        put(out, x + b->c, 2 * (size_t)(b[n - 1].c - b->c));
        at = b[n - 1].c;
        free(b);
    }
    must(!coder_over(&c));
    g_fault = NULL;
    free(m); free(q); free(lev); free(x); free(sum);
}
int main(int argc, char **argv) {
    bwtcm_tables(); lap_init();
    if (!strcmp(argv[1], "make")) {
        seed(strtoull(argv[2], NULL, 10));
        char name[4096];
        snprintf(name, sizeof name, "%s.right", argv[4]);
        FILE *f = fopen(argv[4], "wb"), *r = fopen(name, "wb");
        for (int i = 0; i < atoi(argv[3]); i++) make(f, r);
        fclose(f); fclose(r);
        return 0;
    }
    int64_t n;
    uint8_t *d = slurp(argv[2], &n);
    Buf out = {0};
    for (int64_t i = 0; i + 12 <= n;) {
        uint32_t h[3];
        memcpy(h, d + i, 12);
        uint8_t *in = malloc(h[0] + 1);
        const int64_t from = i + 28 + 12 * (int64_t)h[2];
        memcpy(in, d + from, h[0]);
        back(d + i + 12, in, h[0], h[1], (int)h[2], &out);
        free(in);
        i = from + h[0];
    }
    FILE *f = fopen(argv[3], "wb");
    fwrite(out.p, 1, (size_t)out.n, f); fclose(f);
    return 0;
}
