// How many bytes grid_encode() of prototype/fast/fast.c takes for each picture in CASES, which are as src/main.rt has them, as a trial that doesn't look for hidden planes, and for
// good; and whether it found some.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    g_threads = 1;
    FILE *const f = fopen(argv[1], "rb");
    uint32_t q[6];
    while (fread(q, 4, 6, f) == 6) {
        uint8_t *const in = malloc(q[0] + 1);
        if (fread(in, 1, q[0], f) != q[0]) return 1;
        const GridCfg g = {.W = (int)q[1], .C = (int)q[2], .sb = (int)q[3], .S = 1, .o = q[4]};
        for (g_trial = 1; g_trial >= 0; g_trial--) {         // a trial doesn't look
            Buf b = {0};
            if (g.W) grid_encode(in, q[0], g, &b);
            printf("%lld ", (long long)b.n);
            free(b.p);
        }
        g_trial = 0;
        Buf b = {0};
        const int64_t rows = g.W ? (q[0] - g.o) / ((int64_t)g.W * g.C * g.sb) : 0;
        printf("%d\n", rows > 0 && g.C == 3 && g.sb == 1 && lattice_encode(in + g.o, g.W, rows, 1, &b));
        free(b.p);
        free(in);
    }
}
