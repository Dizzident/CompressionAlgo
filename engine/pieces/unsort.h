// Undoes the sort as engine/circle does. What no sort gives is refused there, and libsais makes something of it, so that has to be refused here too. No
// packer writes it, so this is only about damaged data. fast.c is included before, changed to call this one.
static int unsort_checked(const uint8_t *t, uint8_t *out, int32_t *A, int32_t n, const int32_t *f, int32_t row, int32_t threads) {
    uint8_t *const u = malloc((size_t)n + 1), *const again = malloc((size_t)n + 1);
    const int fault = libsais_unbwt_omp(t, u, A, n, f, row, threads);
    int32_t *const B = malloc(((size_t)n + 1) * 4);
    const int circle = !fault && libsais_bwt(u, again, B, n, 0, NULL) == row && !memcmp(again, t, (size_t)n);
    memcpy(out, u, (size_t)n);                                           // not before: `out` may be t
    free(u); free(again); free(B);
    return !circle;
}
