// Data that bwt_encode() of prototype/fast/fast.c packs, in a mode by chance. BIG=1: some have several parts, which are told of each other if there is the
// room. -DLN_SPLIT=65536 -DLN_PART=8192 makes them short, for more of them in the same time.
static int unsort_checked(const unsigned char *t, unsigned char *out, int *A, int n, const int *f, int row, int threads);
static __thread int g_easy;                                                                   // 1: what came after the same values is used if it pays or not; 2: so are distances of words
#define AF_LEAST (g_easy & 1 ? 1 : 4096)
#define AF_PAYS (g_easy & 1 ? -1000 : 9)
#define BK_PAYS (g_easy & 2 ? -1000 : 10)
#define main fast_main
#include "fast.c"
#undef main
#include "unsort.h"
#include "made_up.h"
static int64_t room(int64_t n) { return (int64_t)(1 + n % 24) << 26; }                       // also in main.rt
// Rows of numbers, each of which goes by others: near to the last one, about as another one of its row, the sum of two, or one of a few that follow on each other.
static void numbers(uint8_t *t, int64_t n) {
    const int cols = 1 + below(below(3) ? 9 : 40), dot = below(4), wide = below(3) ? 0 : 6 + below(6), end = below(4) ? '\n' : '}', by = ",; \t"[below(4)];
    int64_t v[2][40] = {{0}}; int kind[40], a[40], b[40];
    uint32_t next[64];
    for (int k = 0; k < 64; k++) next[k] = (uint32_t)below(64) | (uint32_t)below(1 << 20) << 6;
    for (int k = 0; k < 40; k++) { kind[k] = below(9); a[k] = below(cols); b[k] = below(cols); v[0][k] = below(1 << (1 + below(29))); }
    int64_t i = 0;
    for (int row = 0; i < n; row++) {
        int64_t *const now = v[~row & 1], *const last = v[row & 1];
        for (int k = 0; k < cols && i < n; k++) {
            const int64_t x = a[k] < k ? now[a[k]] : last[a[k]], y = b[k] < k ? now[b[k]] : last[b[k]];
            now[k] = kind[k] < 2 ? last[k] + below(9) - 4 : kind[k] == 2 ? last[k] + 17 * k + below(3) : kind[k] == 3 ? (x + y) % 100000000000 : kind[k] == 4 ? (x - y) % 100000000000 : kind[k] == 5 ? x + below(5) :
                     kind[k] == 6 ? last[k] + x - last[a[k]] + below(2) : kind[k] == 7 ? (int64_t)(next[last[k] & 63] >> 6 << 6 | (next[last[k] & 63] & 63)) : below(1000000);
            char s[64];
            const int64_t u = now[k] < 0 ? -now[k] : now[k], ten = dot == 1 ? 10 : dot == 2 ? 100 : 1000;
            const int l = !dot ? sprintf(s, "%*lld", wide, (long long)now[k]) : sprintf(s, "%*s%lld.%0*lld", now[k] < 0 ? 0 : wide / 2, now[k] < 0 ? "-" : "", (long long)(u / ten), dot, (long long)(u % ten));
            for (int j = 0; j < l && i < n; j++) t[i++] = (uint8_t)s[j];
            if (i < n) t[i++] = (uint8_t)(k == cols - 1 ? end : by);
        }
        if (!below(50) && i < n) t[i++] = '#';
    }
}
// A picture: smooth, with edges and noise.
static void picture(uint8_t *t, int64_t n, int row, int pixel) {
    const int noise = 1 + below(below(2) ? 4 : 30), flat = below(3);
    for (int64_t i = 0; i < n; i++) {
        const int w = i % row >= pixel ? t[i - pixel] : 128, up = i >= row ? t[i - row] : w, c = i >= row && i % row >= pixel ? t[i - row - pixel] : up;
        t[i] = (uint8_t)(!below(500) ? below(256) : flat == 0 && below(9) ? up : (w + up - c + (w + up) / 2) / 2 + below(noise) - noise / 2);
    }
}
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100);
    int64_t n = big ? LN_SPLIT - 3 + below(size < 50 ? 100 : LN_SPLIT / 2 * 3) : size < 8 ? below(120000) : size < 30 ? below(20000) : below(1 + below(3000));
    if (!below(12)) n = n / 4096 * 4096;
    uint8_t *t = malloc((size_t)n + 1);
    const int way = below(12), pixel = way < 2 ? 1 : 2 + below(3), row = pixel * ((LN_NARROWEST + pixel - 1) / pixel + below(below(9) ? below(2) ? 100 : 2000 : LN_WIDEST / pixel - LN_NARROWEST / pixel - 1));
    if (way < 4 && below(8)) picture(t, n, row, pixel);
    else if (way < 9 && below(4)) numbers(t, n);
    else data(t, n);
    if (!below(way < 9 ? 9 : 3) && n) { const int64_t at = below(n); data(t + at, n - at); }
    if (big && below(4)) for (int k = 1 + below(60); k > 0; k--) {                         // what comes again far away
        const int64_t len = 20 + below(1 + below(below(3) ? 600 : 30000)), from = below(n - len), to = below(n - len);
        memmove(t + to, t + from, (size_t)len);
        if (!below(4)) t[to + below(len)] ^= 1;
    }
    g_threads = big ? 1 + below(below(6) ? 9 : 64) : 1;
    g_hold_most = room(n);
    g_most = INT64_MAX;
    g_easy = below(2) ? 0 : below(4);
    Buf b = {0};
    const int mode = way < 4 ? READ_LAST + LN_WIDE(pixel == 1 ? LN_PIXELS : LN_COLORS, row, pixel) : way < 9 && below(5) ? READ_LAST + LN_TEXT : below(READ_END), wide = n < 1 << 16 ? 1 << 16 : (int)n;
    setenv("FAST_DC", below(2) ? "1" : "0", 1);
    bwt_encode(t, n, mode, 1 + (below(3) ? below(300) : below(wide)), n && below(2) ? t[below(n)] : below(256), n && below(2) ? t[below(n)] : below(256), &b);
    piece(all, &b, n);
    if (big && b.n > 64) for (int k = 0; k < 3; k++) nudge(&b, 16, n);
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    free(t); free(b.p);
}
static void restore(Rd *r, uint8_t *out, int64_t n) { g_hold_most = room(n); bwt_decode(r, out, n); }
