// The same as src/main.rt, with `unpack` of prototype/fast/fast.c. Where the checksum is wrong, OUT gets the right one.
// With `code` as the only argument, it writes what fast.c's coders make of data: it reads a path's number, a parameter and the data's length, 4 bytes
// each, and the data, until there is no more, and answers each with a length and the bytes.
#define main fast_main
#include "fast.c"
#undef main
static uint32_t g_sum;           // set by the changed `unpack`, see compare.py
static int serve(void) {
    uint32_t q[3];
    while (fread(q, 4, 3, stdin) == 3) {
        uint8_t *const in = malloc(q[2] + 32);
        if (fread(in, 1, q[2], stdin) != q[2]) return 1;
        if (q[0] == PATH_GRID) {                                        // the rows of a picture, without the numbers in front and the bytes around them
            Buf b = {0};
            grid_encode(in, q[2], (GridCfg){.W = (int)(q[1] & 0xfffff) + 1, .C = (int)(q[1] >> 20 & 3) + 1, .sb = (int)(q[1] >> 22 & 1) + 1, .S = (int)(q[1] >> 23) + 1}, &b);
            Rd rd = {b.p, b.n, 0};
            for (int k = 0; k < 5; k++) get_u64(&rd);
            get_bytes(&rd, (int64_t)get_u64(&rd));
            const uint32_t size = (uint32_t)(b.n - rd.i);
            fwrite(&size, 4, 1, stdout); fwrite(b.p + rd.i, 1, size, stdout); fflush(stdout);
            free(b.p); free(in);
            continue;
        }
        Coder c;
        coder_init_enc(&c, 9 * (int64_t)q[2] + 65536);
        if (q[0] == PATH_FEW) { uint8_t val[4] = {0}; const int k = few_values(in, q[2], val); few_code(&c, in, q[2], val, k); }
        if (q[0] == PATH_BITS) bi_code(&c, in, q[2], (int)q[1]);
        if (q[0] == PATH_RANKS) {                                       // the gaps between the values, 8 bytes each
            Res *res = malloc(sizeof *res);
            res_init(res);
            for (uint32_t i = 0, a = 0, z = 0; i < q[2]; i += 8) {
                uint64_t d;
                memcpy(&d, in + i, 8);
                res_code(res, &c, (int)(a * 8 + z), d);
                z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
            }
            free(res);
        }
        const uint32_t size = (uint32_t)coder_finish(&c);
        fwrite(&size, 4, 1, stdout); fwrite(c.out, 1, size, stdout); fflush(stdout);
        free(c.out); free(in);
    }
    return 0;
}
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables();
    g_threads = 1;
    if (argc == 2) return serve();
    FILE *f = fopen(argv[1], "rb"), *o = fopen(argv[2], "wb");
    uint32_t n;
    int64_t most;
    while (fread(&n, 1, 4, f) == 4 && fread(&most, 1, 8, f) == 8) {
        uint8_t *in = malloc(n ? n : 1), *out = NULL;                   // just as long as it is, so that reading on is noticed
        int64_t m = 0;
        if (fread(in, 1, n, f) != n) return 1;
        const int32_t code = unpack(in, n, most, &out, &m);
        const uint32_t size = code == -2 ? 4 : code ? 0 : (uint32_t)m;
        fwrite(&code, 1, 4, o); fwrite(&size, 1, 4, o); fwrite(code == -2 ? (void *)&g_sum : (void *)out, 1, size, o);
        free(in); free(out);
    }
    return fclose(o) != 0;
}
