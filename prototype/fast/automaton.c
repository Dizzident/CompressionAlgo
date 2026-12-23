// automaton AHEAD ROUNDS FILE...: learns an automaton of 256 states over bytes, and prints it as hex.
//
// It starts as "the state is the last byte". Then each pair of a state and a byte, which is a set of histories, is
// described by how often each byte follows it at each of the next AHEAD places, and the pairs are put into 256 groups
// that predict alike (k-means on square roots, which is Hellinger's distance). The groups are the new states, and
// so on. This follows the causal states, or epsilon machines, of computational mechanics: histories are the
// same if they say the same about what comes. Nothing is told of what the bytes mean. Used by born.py.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { K = 256, PAIRS = 65536, MOST = 12, ROOM = 1 << 28 };
static const float FAR[MOST] = {1.0f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.35f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};   // what a place counts
static uint8_t *text, next_[K][256];
static int64_t from[4096];
static int files;

// The entropy of a byte after its state, in bits.
static double entropy(void) {
    static double c[K][256];
    double h = 0, all = 0;
    memset(c, 0, sizeof c);
    for (int f = 0; f < files; f++) for (int64_t i = from[f], s = 0; i < from[f + 1]; i++) { c[s][text[i]]++; s = next_[s][text[i]]; }
    for (int s = 0; s < K; s++) {
        double n = 0;
        for (int b = 0; b < 256; b++) n += c[s][b];
        for (int b = 0; b < 256; b++) if (c[s][b]) h -= c[s][b] * log2(c[s][b] / n);
        all += n;
    }
    return h / all;
}

int main(int argc, char **argv) {
    const int ahead = argc > 3 ? atoi(argv[1]) : 0, rounds = argc > 3 ? atoi(argv[2]) : 0, D = 256 * ahead;
    if (ahead < 1 || ahead > MOST || argc - 3 >= 4096) { fprintf(stderr, "usage: automaton AHEAD(1..%d) ROUNDS FILE...\n", MOST); return 2; }
    text = malloc(ROOM);
    int64_t N = 0;
    for (int i = 3; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        if (!f) { perror(argv[i]); return 1; }
        from[files++] = N;
        N += (int64_t)fread(text + N, 1, N + (1 << 21) <= ROOM ? 1 << 21 : 0, f);
        fclose(f);
    }
    from[files] = N;
    for (int s = 0; s < K; s++) for (int b = 0; b < 256; b++) next_[s][b] = (uint8_t)b;
    float *X = malloc(sizeof(float) * PAIRS * D), *C = malloc(sizeof(float) * K * D), *by = malloc(sizeof(float) * 256 * D), *any = malloc(sizeof(float) * D);
    double *W = malloc(sizeof(double) * PAIRS), least = 1e9;
    static uint8_t best[K][256];
    static int group[PAIRS];
    srand(1);
    for (int it = 0; it < rounds; it++) {
        memset(X, 0, sizeof(float) * PAIRS * D); memset(by, 0, sizeof(float) * 256 * D); memset(any, 0, sizeof(float) * D); memset(W, 0, sizeof(double) * PAIRS);
        for (int f = 0; f < files; f++) for (int64_t i = from[f], s = 0; i < from[f + 1] - ahead; i++) {
            const int q = (int)s << 8 | text[i];
            W[q]++;
            for (int h = 0; h < ahead; h++) { const int k = h * 256 + text[i + 1 + h]; X[(size_t)q * D + k]++; by[text[i] * D + k]++; any[k]++; }
            s = next_[s][text[i]];
        }
        // a pair that is rare is taken to be like its byte, and a rare byte like all
        #pragma omp parallel for
        for (int b = 0; b < 256; b++) {
            double n = 0;
            for (int k = 0; k < 256; k++) n += by[b * D + k];
            for (int k = 0; k < D; k++) by[b * D + k] = (float)((by[b * D + k] + 20 * any[k] / N) / (n + 20));
        }
        #pragma omp parallel for
        for (int q = 0; q < PAIRS; q++) {
            float *x = X + (size_t)q * D;
            const float *p = by + (q & 255) * D;
            for (int k = 0; k < D; k++) x[k] = sqrtf((x[k] + 16 * p[k]) / ((float)W[q] + 16)) * FAR[k >> 8];
        }
        if (it == 0) for (int k = 0; k < K; k++) memcpy(C + (size_t)k * D, X + (size_t)((k * 37 % 256) << 8 | k) * D, sizeof(float) * D);
        for (int q = 0; q < PAIRS; q++) group[q] = next_[q >> 8][q & 255];
        for (int r = 0; r < 12; r++) {
            if (r || it) {
                double n[K] = {0};
                memset(C, 0, sizeof(float) * K * D);
                #pragma omp parallel for schedule(dynamic, 4)
                for (int k = 0; k < K; k++) {
                    float *c = C + (size_t)k * D;
                    for (int q = 0; q < PAIRS; q++) if (group[q] == k && W[q]) {
                        const float w = (float)W[q], *x = X + (size_t)q * D;
                        n[k] += w;
                        for (int d = 0; d < D; d++) c[d] += w * x[d];
                    }
                    if (n[k]) for (int d = 0; d < D; d++) c[d] /= (float)n[k];
                }
                for (int k = 0; k < K; k++) if (!n[k]) {   // an empty group takes a pair that is common, by chance
                    int at = 0;
                    double most = -1;
                    for (int t = 0; t < 400; t++) {
                        const int q = rand() & 65535;
                        const double v = W[q] * ((rand() & 255) + 1);
                        if (v > most) { most = v; at = q; }
                    }
                    memcpy(C + (size_t)k * D, X + (size_t)at * D, sizeof(float) * D);
                }
            }
            #pragma omp parallel for schedule(dynamic, 256)
            for (int q = 0; q < PAIRS; q++) {
                const float *x = X + (size_t)q * D;
                float near = 1e30f;
                for (int k = 0; k < K; k++) {
                    const float *c = C + (size_t)k * D;
                    float s = 0;
                    for (int d = 0; d < D; d++) { const float e = x[d] - c[d]; s += e * e; }
                    if (s < near) { near = s; group[q] = k; }
                }
            }
        }
        for (int q = 0; q < PAIRS; q++) next_[q >> 8][q & 255] = (uint8_t)group[q];
        const double h = entropy();
        if (h < least) { least = h; memcpy(best, next_, sizeof best); }
    }
    fprintf(stderr, "%lld bytes, %.4f bits a byte after its state\n", (long long)N, least);
    for (int s = 0; s < K; s++) for (int i = 0; i < 256; i += 64) {
        printf("    \"");
        for (int b = i; b < i + 64; b++) printf("%02x", best[s][b]);
        printf("\"\n");
    }
    return 0;
}
