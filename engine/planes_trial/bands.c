// The same as src/main.rt, with grid_run() of prototype/fast/fast.c. With `e` in front it codes cases, whose streams are empty: behind each stand
// its samples, plane by plane, 4 bytes each. OUT then gets the cases with their streams and without the samples.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables();
    grid_tables();
    g_threads = 1;
    const int enc = argv[1][0] == 'e' && !argv[1][1];
    FILE *f = fopen(argv[1 + enc], "rb"), *o = fopen(argv[2 + enc], "wb");
    uint32_t q[6], b[8];
    PlaneState *known = NULL;
    int planes = 0;
    while (fread(q, 4, 6, f) == 6) {
        const int W = (int)q[1], C = (int)q[2];
        const int64_t rows = q[3];
        if (fread(b, 8, (size_t)C, f) != (size_t)C) return 1;
        GridJob g = {.rows = rows, .W = W, .C = C, .dec = !enc, .all = q[4], .after = known};
        for (int c = 0; c < C; c++) {
            g.lo[c] = (int)b[2 * c] - 262144; g.hi[c] = g.lo[c] + (int)b[2 * c + 1];
            g.x[c] = calloc((size_t)(rows * W) + 1, 4);
            if (enc && fread(g.x[c], 4, (size_t)(rows * W), f) != (size_t)(rows * W)) return 1;
        }
        uint8_t *const in = malloc(q[0] + 1);
        if (!enc) { if (fread(in, 1, q[0], f) != q[0]) return 1; g.buf = in; g.size = q[0]; }
        PlaneState *const kept = q[5] ? aligned_alloc(64, (size_t)C * sizeof *kept) : NULL;
        g.keep = kept;
        grid_run(&g);
        if (known) planes_free(known, planes);
        known = kept; planes = C;
        if (enc) {
            q[0] = (uint32_t)g.size;
            fwrite(q, 4, 6, o); fwrite(b, 8, (size_t)C, o); fwrite(g.buf, 1, q[0], o);
            free(g.buf);
        } else {
            fputc(!g.bad, o);
            if (!g.bad) for (int c = 0; c < C; c++) fwrite(g.x[c], 4, (size_t)(rows * W), o);
            else if (known) { planes_free(known, planes); known = NULL; }
        }
        for (int c = 0; c < C; c++) free(g.x[c]);
        free(in);
    }
    return fclose(o) != 0;
}
