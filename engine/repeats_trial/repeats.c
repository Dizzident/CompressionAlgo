// Data that repeats_encode() of prototype/fast/repeats.h packs, and repeats made up by chance that no search would find, with bytes behind it.
// With PLAIN=1 only what repeats_encode() writes, and nothing behind it, for writes.py.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
// Repeats of every kind, also some that no packer writes but the format allows. wrong: one of them isn't allowed.
static void strange(uint8_t *t, int64_t n, Buf *out, int wrong) {
    RpNumbers *const m = rp_numbers();
    Coder c;
    const int count = below(40), at = wrong ? below(count + 1) : -1;
    Buf rest = {0};
    int64_t i = 0, k = 0;
    coder_init_enc(&c, 4 * 1000 + 64);
    for (; k < count && i < n; k++) {
        int64_t gap = below(3) ? below(1 + below(50)) : 0;
        if (gap >= n - i) gap = n - i - 1;
        if (i + gap == 0) { if (n < 2) break; gap = 1; }
        for (int64_t j = 0; j < gap; j++) t[i + j] = (uint8_t)rnd();
        put(&rest, t + i, (size_t)gap);
        i += gap;
        const int way = below(6);
        int64_t back = way == 0 ? 1 : way == 1 ? i : way == 2 && m->last && m->last <= i ? m->last : 1 + below(i), len = below(8) ? 1 + below(1 + below(90)) : n - i;
        if (len > n - i) len = n - i;
        for (int64_t j = 0; j < len; j++) t[i + j] = t[i + j - back];
        Repeat q = {(int32_t)gap, (int32_t)len, (int32_t)back};
        if (k == at) switch (below(5)) {
            case 0: q.back = (int32_t)(i + 1); break;
            case 1: q.len = (int32_t)(n - i + 1); break;
            case 2: q.len = 0; break;
            case 3: q.gap = (int32_t)(gap + n - i - len + 1 + below(2)); break;
            case 4: q.len = -1 - below(100); break;
        }
        rp_code(m, &c, &q);
        i += len;
    }
    const int64_t size = coder_finish(&c);
    put_u64(out, (uint64_t)k); put_u64(out, (uint64_t)size); put(out, c.out, (size_t)size);
    for (int64_t j = i; j < n; j++) t[j] = (uint8_t)rnd();
    put(&rest, t + i, (size_t)(n - i));
    put(out, rest.p, (size_t)rest.n);
    free(c.out); free(m); free(rest.p);
}
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100), plain = getenv("PLAIN") != NULL;
    int64_t n = big ? (1 << 20) + below(8 << 20) : size < 8 ? below(120000) : size < 40 ? below(20000) : below(1 + below(3000));
    uint8_t *t = malloc((size_t)n + 1);
    Buf b = {0};
    if (!plain && !big && below(2)) { memset(t, 0, (size_t)n + 1); strange(t, n, &b, 0); }
    else { data(t, n); if (!below(3) && n) { const int64_t at = below(n); data(t + at, n - at); } repeats_encode(t, n, &b); }
    for (int k = plain ? 0 : below(3) * below(9); k > 0; k--) { const uint8_t c = (uint8_t)rnd(); put(&b, &c, 1); }
    piece(all, &b, n);
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    free(b.p);
    if (!big && !below(4)) {                                    // for "hurt" alone: these are refused or not, but both ways the same
        Buf w = {0}; memset(t, 0, (size_t)n + 1); strange(t, n, &w, 1);
        piece(&g_wrong, &w, n); free(w.p);
    }
    free(t);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { repeats_decode(r, out, n); }
