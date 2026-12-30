// Made-up records that path 6 packs, in up to 16 parts and in records of any length, and cm_decode of prototype/fast/fast.c.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
#include "records.h"
static void make(Buf *all, Buf *right, int big) {
    if (big) g_threads = below(4) ? 16 : 1;        // long data in several parts
    const int size = below(100);
    const int64_t n = big ? (1 << 20) + below(8 << 20) : size < 10 ? below(300000) : size < 50 ? below(20000) : below(1 + below(3000));
    uint8_t *t = malloc((size_t)n + 1);
    int R = data_in_records(t, n);
    if (!below(3)) { data(t, n); R = 1 + below(1 + below(1000)); }
    if (!below(40)) R = 1 + below(1 << 20);
    Buf b = {0};
    if (below(4)) in_records(t, n, R, below(2) ? 1 : 1 + below(16), &b); else cm_encode(t, n, R, &b);
    if (n < 100000) for (int k = 0; k < 3; k++) nudge(&b, 2, n);
    for (int k = below(3) * below(9); k > 0; k--) { const uint8_t c = (uint8_t)rnd(); put(&b, &c, 1); }
    piece(all, &b, n);
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    free(b.p); free(t);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { cm_decode(r, out, n); }
