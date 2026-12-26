// The C side of the trial of engine/differences, engine/words and engine/decimals: made-up texts whose numbers or words are written another way by path 9,
// 11 or 21, and then stored as they are, and decompress_body. See ../pieces/made_up.h.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
#include "texts.h"
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100), way = below(3);
    const int64_t n = big ? (1 << 20) + below(8 << 20) : size < 8 ? below(120000) : size < 50 ? below(20000) : below(1 + below(3000));
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    Buf b = {0}, in = {0};
    int64_t head;
    if (!(way == 1 ? speak(t, n, &b, &in) : way == 0 ? differ(t, n, &b, &in) : shorten(t, n, &b, &in))) { b.n = 0; free(in.p); in.p = NULL; }
    head = way == 1 ? 2 : way == 0 ? b.n - 32 : b.n;
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    if (in.p) { put_u64(&b, (uint64_t)in.n); put_u64(&b, PATH_STORE); put(&b, in.p, (size_t)in.n); }
    else { head = 0; put_u64(&b, PATH_STORE); put(&b, t, (size_t)n); }
    if (n < 200000 && head) for (int k = 0; k < 4; k++) nudge(&b, head, n);
    if (n && in.p && n < 200000) for (int k = 0; k < 3; k++) {     // and with other marks, codes or digits in it, for "hurt" alone
        Buf w = {0};
        put(&w, b.p, (size_t)b.n);
        const uint8_t one = in.p[below(in.n + (in.n < 1)) * (in.n > 0)];
        if (in.n) for (int j = 1 + below(5); j; j--) w.p[w.n - 1 - below(in.n)] = below(2) ? one : (uint8_t)"0123456789-.\n \x80\xff"[below(16)];
        piece(&g_wrong, &w, n);
        free(w.p);
    }
    for (int k = below(3) * below(9); k > 0; k--) { const uint8_t c = (uint8_t)rnd(); put(&b, &c, 1); }
    piece(all, &b, n);
    free(b.p); free(in.p); free(t);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { g_held = 0; g_hold_most = INT64_MAX; g_deep = 0; decompress_body(r, out, n, 0); }
