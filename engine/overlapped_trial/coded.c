// coded SEED COUNT FOLDER [SAMPLES]: writes COUNT files with sound that a lossy codec might have left, as prototype/fast/lapped.h understands these: overlapping blocks of whole numbers times
// smooth curves of steps, long and short ones, with silence, noise or other sound between them, and bytes in front of the samples and behind them.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"

static int16_t near16(double v) { const double r = nearbyint(v); return (int16_t)(r > 32767 ? 32767 : r < -32768 ? -32768 : r); }

static void make(const char *name, int64_t most) {
    const int64_t N = most ? most : below(4) ? 8000 + below(60000) : below(9000);
    int16_t *x = calloc((size_t)N + 1, 2);
    const int noise = below(3) ? 0 : 1 << below(12);
    for (int64_t i = 0; i < N; i++) x[i] = (int16_t)(noise ? below(noise) - noise / 2 : 0);
    double *sum = calloc((size_t)N + 1, 8);
    LapBlk *b = malloc(sizeof *b * (size_t)(N / LP_SHORT + 3));
    int16_t *q = malloc(2 * (size_t)(N + 8 * LP_LONG)), *lev = malloc(2 * (size_t)(N + 8 * LP_LONG)), y[LP_POSTS];
    // the reach of the numbers at the low end and how fast it falls, the level of the steps, and how much blocks differ
    const double loud = 1 + below(60), fall = (1 + below(80)) / 10.0, change = below(20) / 10.0;
    const int level = 20 + below(70), stay = 1 + below(40), wrong = below(3) ? 0 : 1 + below(300);
    int64_t at = 0;
    while (N - at > 3 * LP_LONG) {
        int n = 0;
        const int64_t start = at + (below(3) ? LP_LONG + below(200) : below(20000)), last = below(3) ? N : start + below(N);
        int16_t *qq = q, *ll = lev;
        for (;; n++) {
            if (n) b[n] = (LapBlk){b[n - 1].c + (lp_m(b[n - 1].t) + lp_m(b[n - 1].r)) / 2, b[n - 1].r, b[n - 1].t, 0};
            else b[n] = (LapBlk){start, (uint8_t)below(2), (uint8_t)below(2), 0};
            const int t = b[n].t, M = lp_m(t), nx = LP_NX[t];
            if (b[n].c > last || b[n].c > N) break;
            b[n].r = (uint8_t)(below(stay) ? t : !t);
            const double here = loud * exp(change * (below(200) - 100) / 100.0);
            int v = level + below(9) - 4;
            for (int p = 0; p < LP_POSTS; p++) y[p] = -1;
            for (int p = 0; p < nx; p++) if (p == 0 || p == nx - 1 || !below(4)) {
                y[p] = (int16_t)(v < 0 ? 0 : v > 127 ? 127 : v);
                v += below(13) - 7;
            }
            lap_levels(y, t, ll);
            for (int k = 0; k < M; k++) {
                const double u = (1 + below(1 << 20)) / 1048577.0;
                const int a = (int)(-log(u) * here * exp(-fall * k / M));
                qq[k] = (int16_t)(a > 32767 ? 32767 : below(2) ? a : -a);
            }
            qq += M; ll += M;
        }
        if (n < 2) break;
        memset(sum, 0, (size_t)N * 8);
        lap_synth(b, n, q, lev, sum, N);
        for (int64_t i = 0; i < N; i++) if (sum[i] != 0) x[i] = near16(i < b->c || i >= b[n - 1].c ? x[i] + sum[i] : sum[i]);
        if (wrong) for (int64_t i = b->c; i < b[n - 1].c; i += 1 + below(wrong)) x[i] = (int16_t)(below(9) ? x[i] ^ 1 : below(65536));
        at = b[n - 1].c;
        if (!below(3)) break;
    }
    const uint8_t zero[64] = {0};
    FILE *f = fopen(name, "wb");
    const int head = below(3) ? 0 : below(3) ? 2 * below(32) : below(64);
    fwrite(zero, 1, (size_t)head, f);
    fwrite(x, 2, (size_t)N, f);
    fwrite(zero, 1, (size_t)(below(3) ? 0 : below(9)), f);
    fclose(f);
    free(x); free(sum); free(b); free(q); free(lev);
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    lap_init();
    seed(strtoull(argv[1], NULL, 10));
    for (int i = 0; i < atoi(argv[2]); i++) {
        char name[4096];
        snprintf(name, sizeof name, "%s/coded_%s_%d", argv[3], argv[1], i);
        make(name, argc > 4 ? atoll(argv[4]) : 0);
    }
    return 0;
}
