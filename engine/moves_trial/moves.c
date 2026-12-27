// The C side of the trial of engine/places, engine/jumps and engine/links: made-up data whose distances or fields are moved by path 8, 19 or 20, and then
// stored as it is, and decompress_body. See ../pieces/made_up.h.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
#include "moves.h"
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100), way = below(3);
    int64_t n = big ? (1 << 20) + below(8 << 20) : size < 8 ? below(120000) : size < 50 ? below(20000) : below(1 + below(3000));
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    if (!below(3) && n) { const int64_t at = below(n); data(t + at, n - at); }
    if (way == 2 && below(3)) records(t, n);
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    Buf b = {0};
    if (way == 2 && !below(3)) {                                // for "hurt" alone: these are refused or not, but both ways the same
        Buf w = {0};
        if (link_it(t, n, &w, 1)) {
            put_u64(&w, PATH_STORE); put(&w, t, (size_t)n);
            piece(&g_wrong, &w, n);
        }
        free(w.p);
    }
    if (way == 0) place_it(t, n, &b); else if (way == 1) jump_it(t, n, &b); else link_it(t, n, &b, 0);
    const int64_t head = b.n - (way ? 0 : 32);
    put_u64(&b, PATH_STORE); put(&b, t, (size_t)n);
    if (n < 200000 && head) for (int k = 0; k < 4; k++) nudge(&b, head, n);
    for (int k = below(3) * below(9); k > 0; k--) { const uint8_t c = (uint8_t)rnd(); put(&b, &c, 1); }
    piece(all, &b, n);
    free(b.p); free(t);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { g_held = 0; g_hold_most = INT64_MAX; g_deep = 0; decompress_body(r, out, n, 0); }
