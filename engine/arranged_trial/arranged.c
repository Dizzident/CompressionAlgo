// Data that bwt_encode() of prototype/fast/fast.c packs by sorting it, as it is, by columns or by fields. BIG=1: some have several segments.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100);
    int64_t n = big ? (1 << 20) - 3 + below(size < 50 ? 100 : 5 << 20) : size < 8 ? below(120000) : size < 30 ? below(20000) : below(1 + below(3000));
    if (!below(12)) n = n / 4096 * 4096;
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    if (!below(3) && n) { const int64_t at = below(n); data(t + at, n - at); }
    int mode = below(3), a = 0, b = 0, seps[3][2];
    if (mode == READ_COLUMNS) a = 1 + below(below(4) ? 40 : n < 1 << 16 ? 1 << 16 : (int)n);
    if (mode == READ_FIELDS) {
        if (separators(t, n, seps, 1)) { a = seps[0][0]; b = seps[0][1]; }
        else { a = n && below(4) ? t[below(n)] : below(256); b = n && below(4) ? t[below(n)] : below(256); }
    }
    Buf p = {0};
    if (mode == READ_BYTES) { put_u64(&p, 0); bwt_encode_raw(t, n, &p); } else bwt_encode(t, n, mode, a, a, b, &p);
    piece(all, &p, n);
    w4(right, (uint32_t)n); w4(right, (uint32_t)mode); w4(right, (uint32_t)a); w4(right, (uint32_t)b); put(right, t, (size_t)n);
    free(t); free(p.p);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { bwt_decode(r, out, n); }
