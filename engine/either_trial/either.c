// Data that bwt_encode() of prototype/fast/fast.c packs, in a mode by chance. BIG=1: some have several parts.
static int unsort_checked(const unsigned char *t, unsigned char *out, int *A, int n, const int *f, int row, int threads);
#define main fast_main
#include "fast.c"
#undef main
#include "unsort.h"
#include "made_up.h"
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100);
    int64_t n = big ? (2 << 20) - 3 + below(size < 50 ? 100 : 3 << 20) : size < 8 ? below(120000) : size < 30 ? below(20000) : below(1 + below(3000));
    if (!below(12)) n = n / 4096 * 4096;
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    if (!below(3) && n) { const int64_t at = below(n); data(t + at, n - at); }
    g_threads = big ? 1 + below(9) : 1;
    g_most = INT64_MAX;
    Buf b = {0};
    const int mode = below(READ_END), wide = n < 1 << 16 ? 1 << 16 : (int)n;
    setenv("FAST_DC", below(2) ? "1" : "0", 1);
    bwt_encode(t, n, mode, 1 + (below(3) ? below(300) : below(wide)), n && below(2) ? t[below(n)] : below(256), n && below(2) ? t[below(n)] : below(256), &b);
    piece(all, &b, n);
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    free(t); free(b.p);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { bwt_decode(r, out, n); }
