// Data that mix_encode() of prototype/fast/fast.c packs by its last bytes, in one of the 10 ways by chance, and the way that mix_list() finds. BIG=1: some have several parts.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100);
    int64_t n = big ? (2 << 20) - 3 + below(size < 50 ? 100 : 3 << 20) : size < 8 ? below(120000) : size < 30 ? below(20000) : below(1 + below(3000));
    if (!below(12)) n = n / 4096 * 4096;
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    if (!below(3) && n) { const int64_t at = below(n); data(t + at, n - at); }
    g_threads = 1;
    g_most = INT64_MAX;
    const int suits = mix_list(t, n), way = below(3) ? suits : below(2 * LN_LISTS);
    g_threads = big ? 1 + below(below(4) ? 9 : 64) : 1;
    const int mib = big && below(6) ? 64 << below(6) : 0;       // the memory for parts that are told of each other
    g_held = 0; g_hold_most = (int64_t)mib << 20;
    Buf b = {0};
    put_u64(&b, (uint64_t)(READ_LAST + way));
    mix_encode(t, n, way, &b);
    piece(all, &b, n);
    w4(right, (uint32_t)n); w4(right, (uint32_t)way); w4(right, (uint32_t)(g_threads | mib << 8)); w4(right, (uint32_t)suits); put(right, t, (size_t)n);
    free(t); free(b.p);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { g_held = 0; g_hold_most = (int64_t)2 << 30; bwt_decode(r, out, n); }
