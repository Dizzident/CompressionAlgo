// An experiment: the Burrows-Wheeler transform, then a small context-mixing coder over its output,
// in independent segments. The transform sorts the bytes by what follows them, so bytes that
// come before alike text end up side by side, and a predictor of low order then predicts them well.
//
//   cc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -Ilib/libsais/include fbwt.c lib/libsais/src/libsais.c -o fbwt -lm
//   ./fbwt SEGMENTS THREADS FILE...
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "coder.h"
#include "libsais.h"

#include "bwtcm.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    bwtcm_tables();
    int S = atoi(argv[1]), T = atoi(argv[2]);
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        fseek(f, 0, SEEK_END);
        int64_t n = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint8_t *in = malloc(n), *bwt = malloc(n), *back = malloc(n), *dec = malloc(n);
        if (fread(in, 1, n, f) != (size_t)n) return 1;
        fclose(f);
        int32_t *A = malloc((n + 1) * sizeof(int32_t));
        int32_t r = 1;
        while (r < n / 16) r <<= 1;   // a sample of the primary index each r bytes, for parallel inversion
        int32_t nI = (int32_t)((n - 1) / r + 1);
        int32_t *I = malloc((nI + 1) * sizeof(int32_t));
        uint8_t **segbuf = malloc(S * sizeof *segbuf);
        int64_t *segsize = calloc(S, sizeof *segsize);
        int64_t per = (n + S - 1) / S;
        for (int s = 0; s < S; s++) segbuf[s] = malloc(per * 2 + 64);
        double best_c = 1e9, best_d = 1e9, tb = 0, tu = 0;
        int64_t total = 0;
        int ok = 1;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now();
            libsais_bwt_aux_omp(in, bwt, A, (int32_t)n, 0, NULL, r, I, T);
            double t1 = now();
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
            for (int s = 0; s < S; s++) {
                int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
                Coder c;
                coder_init_behind(&c, segbuf[s], 0, per * 2 + 64);
#ifdef RANK
                Rank *m = malloc(sizeof *m);
                rank_init(m);
                rank_code(m, &c, bwt + st, len);
#else
                Predictor *m = malloc(sizeof *m);
                predictor_init(m);
                predictor_code(m, &c, bwt + st, len);
#endif
                segsize[s] = coder_finish(&c); segbuf[s] = c.out;
                free(m);
            }
            double t2 = now();
            total = 0;
            for (int s = 0; s < S; s++) total += segsize[s] + 3;
            total += 4 * nI + 8;
            memset(dec, 0, n);
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
            for (int s = 0; s < S; s++) {
                int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
                Coder c;
                coder_init_dec(&c, segbuf[s], segsize[s]);
#ifdef RANK
                Rank *m = malloc(sizeof *m);
                rank_init(m);
                rank_code(m, &c, dec + st, len);
#else
                Predictor *m = malloc(sizeof *m);
                predictor_init(m);
                predictor_code(m, &c, dec + st, len);
#endif
                free(m);
            }
            double t3 = now();
            libsais_unbwt_aux_omp(dec, back, A, (int32_t)n, NULL, r, I, T);
            double t4 = now();
            ok &= memcmp(back, in, n) == 0;
            if (t2 - t0 < best_c) { best_c = t2 - t0; tb = t1 - t0; }
            if (t4 - t2 < best_d) { best_d = t4 - t2; tu = t4 - t3; }
        }
        const char *name = strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a];
        printf("%-18s %8lld  %6.1f MB/s (bwt %.1f ms)  %6.1f MB/s (unbwt %.1f ms)  %s\n", name, (long long)total,
               n / best_c / 1e6, tb * 1e3, n / best_d / 1e6, tu * 1e3, ok ? "ok" : "BAD");
        free(in); free(bwt); free(back); free(dec); free(A); free(I);
        for (int s = 0; s < S; s++) free(segbuf[s]);
        free(segbuf); free(segsize);
    }
    return 0;
}
