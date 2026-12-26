// What the C side of several trials has in common, see pieces.py. A trial includes this after fast.c, and defines `make`, which packs one made-up piece
// of data, and `restore`, which is what its crate is compared with.
//  TRIAL make SEED COUNT CASES FILE...: writes COUNT pieces, some of them from the files. CASES.right gets the data, and CASES.wrong damaged pieces, if
//   `make` leaves any in g_wrong.
//  TRIAL back CASES OUT: restores them. CASES and OUT are as in src/main.rt.
static void make(Buf *all, Buf *right, int big);
static void restore(Rd *r, uint8_t *out, int64_t n);
#include "chance.h"
static Buf g_wrong;
static void w4(Buf *b, uint32_t v) { put(b, &v, 4); }
static uint8_t *g_file[64]; static int64_t g_long[64]; static int g_files;
// Data of a kind by chance.
static void data(uint8_t *t, int64_t n) {
    const int way = below(g_files ? 15 : 11);
    int64_t i = 0;
    if (way == 0) for (; i < n; i++) t[i] = (uint8_t)rnd();
    else if (way == 1) { int k = 1 + below(4), b = below(250); for (; i < n; i++) t[i] = (uint8_t)(b + below(k)); }
    else if (way == 2) while (i < n) { int64_t r = 1 + below(1 + below(3000)); uint8_t c = (uint8_t)(rnd() & rnd()); while (r-- && i < n) t[i++] = c; }
    else if (way == 3) { int p = 1 + below(300), bad = 1 + below(400); for (; i < n; i++) t[i] = i < p || !below(bad) ? (uint8_t)rnd() : t[i - p]; }
    else if (way == 4 || way == 5) {                            // rows of a table: a key, what goes by it, running numbers, sums, empty cells
        const int cells = 1 + below(below(3) ? 12 : 230), keys = 1 + below(60), empty = below(4) * 3, end = below(3) ? '\n' : '}', dot = below(4);
        const char by = ",\t;| "[below(5)];
        uint64_t run[256]; int kind[256];
        for (int k = 0; k < 256; k++) { run[k] = (uint64_t)rnd() >> below(31); kind[k] = below(10); if (!below(9)) run[k] = (uint64_t)rnd() << 32 | rnd(); }
        while (i < n) {
            const int key = below(keys); uint64_t was = 0, sum = 0;
            for (int k = 0; k < cells && i < n; k++) {
                char s[64]; int l;
                const int64_t v = kind[k] == 0 ? key : kind[k] == 1 ? key * 7919 % (100 + 37 * k) : kind[k] == 2 ? (int64_t)(run[k] += (uint64_t)k) : kind[k] == 3 ? (int64_t)sum : kind[k] == 4 ? (int64_t)(was - (uint64_t)below(100)) : kind[k] == 5 ? (int64_t)(0 - run[k]++) : below(1000);
                if (kind[k] == 9 || below(10) < empty) l = 0;
                else if (kind[k] == 8) l = sprintf(s, "%c%c%c", 'a' + key % 26, 'A' + key / 3, 'z' - key % 5);
                else if (dot && kind[k] & 1) l = sprintf(s, "%lld.%0*d", (long long)(v / 100), dot, (int)((uint64_t)v % 10));
                else l = sprintf(s, k & 1 ? "%lld" : "%05lld", (long long)v);
                was = (uint64_t)v; sum += (uint64_t)v;
                for (int j = 0; j < l && i < n; j++) t[i++] = (uint8_t)s[j];
                if (i < n) t[i++] = (uint8_t)(k == cells - 1 ? end : by);
            }
        }
    } else if (way == 6 || way == 7) {                          // records of fixed length
        int w = 2 + below(below(2) ? 30 : 400); uint32_t v[128]; for (int k = 0; k < 128; k++) v[k] = rnd() >> below(32);
        for (int64_t row = 0; i < n; row++) { if (!below(3000)) w = 2 + below(300); for (int k = 0; k < w && i < n; k++) { const int f = k / 4 % 128; if (!(k & 3)) v[f] += (uint32_t)(f % 3 ? f : below(5)); t[i++] = (uint8_t)(f % 5 == 4 ? 0 : v[f] >> 8 * (k & 3)); } }
    } else if (way == 8) while (i < n) {                          // stretches from far back, some with an error
        const int64_t from = i ? below(i) : 0, l = 1 + below(200); const int fresh = !i || !below(3);
        for (int64_t j = 0; j < l && i < n; j++, i++) t[i] = fresh ? (uint8_t)(below(4) ? 97 + below(26) : 32) : below(60) ? t[from + j < i ? from + j : 0] : (uint8_t)rnd();
    } else if (way == 9) { int c = below(3) ? below(256) : 0; memset(t, c, (size_t)n); if (n && below(2)) t[below(n)] = (uint8_t)rnd(); }
    else if (way == 10) { const char *const w[] = {"the ", "and\n", "0x1f", "1.25 ", "-17,", "\"id\":", "{", "}", "_a", "\xc3\xa9", "1999-12-31", "\t"}; while (i < n) for (const char *p = w[below(12)]; *p && i < n;) t[i++] = (uint8_t)*p++; }
    else { int f = below(g_files); int64_t at = g_long[f] > n ? below(g_long[f] - n) : 0; for (; i < n; i++) t[i] = g_file[f][(at + i) % g_long[f]]; }
}
// A piece: how long it is packed, how long it was, 0, and what it is packed as.
static void piece(Buf *to, const Buf *b, int64_t n) { w4(to, (uint32_t)b->n); w4(to, (uint32_t)n); w4(to, 0); put(to, b->p, (size_t)b->n); }
// The piece in b, of which one of the numbers in its first `head` bytes is another one, for "hurt" alone.
static void nudge(const Buf *b, int64_t head, int64_t n) {
    Rd r = {0}; r.p = b->p; r.n = head;
    int64_t from[512]; uint64_t v[512]; int many = 0;
    while (r.i < head && many < 512) { from[many] = r.i; v[many++] = get_u64(&r); }
    const int k = below(3) ? below(many) : below(many < 4 ? many : 4), way = below(12);
    const uint64_t x = way < 4 ? v[k] + 1 : way < 7 ? v[k] - 1 : way < 9 ? v[k] + 1 + (uint64_t)below(12) : way == 9 ? 0 : way == 10 ? v[k] * 2 : UINT64_MAX >> below(64);
    Buf w = {0};
    put(&w, b->p, (size_t)from[k]); put_u64(&w, x);
    const int64_t after = k + 1 < many ? from[k + 1] : r.i;
    put(&w, b->p + after, (size_t)(b->n - after));
    piece(&g_wrong, &w, n);
    free(w.p);
}
static void back(const uint8_t *d, int64_t size, int64_t n, Buf *out) {
    uint8_t *in = malloc((size_t)size + 1), *x = malloc((size_t)n + 1);
    memcpy(in, d, (size_t)size);
    const uint8_t no = 0, yes = 1;
    jmp_buf fault;
    if (setjmp(fault)) { g_fault = NULL; put(out, &no, 1); free(in); free(x); return; }
    g_fault = &fault;
    Rd r = {0};
    r.p = in; r.n = size;
    restore(&r, x, n);
    g_fault = NULL;
    put(out, &yes, 1); w4(out, (uint32_t)r.i); put(out, x, (size_t)n);
    free(in); free(x);
}
int main(int argc, char **argv) {
    bwtcm_tables();
    reccm_tables();
    if (!strcmp(argv[1], "make")) {
        seed(strtoull(argv[2], NULL, 10));
        for (int a = 5; a < argc && g_files < 64; a++) { g_file[g_files] = slurp(argv[a], &g_long[g_files]); g_files++; }
        Buf all = {0}, right = {0};
        for (int i = 0; i < atoi(argv[3]); i++) make(&all, &right, getenv("BIG") && atoi(getenv("BIG")));
        char name[4096];
        snprintf(name, sizeof name, "%s.right", argv[4]);
        FILE *f = fopen(argv[4], "wb"), *r = fopen(name, "wb");
        fwrite(all.p, 1, (size_t)all.n, f); fwrite(right.p, 1, (size_t)right.n, r);
        fclose(f); fclose(r);
        snprintf(name, sizeof name, "%s.wrong", argv[4]);
        f = fopen(name, "wb"); fwrite(g_wrong.p, 1, (size_t)g_wrong.n, f); fclose(f);
        return 0;
    }
    int64_t n;
    uint8_t *d = slurp(argv[2], &n);
    Buf out = {0};
    g_threads = 1;
    for (int64_t i = 0; i + 12 <= n;) {
        uint32_t h[3];
        memcpy(h, d + i, 12);
        back(d + i + 12, h[0], h[1], &out);
        i += 12 + h[0];
    }
    FILE *f = fopen(argv[3], "wb");
    fwrite(out.p, 1, (size_t)out.n, f); fclose(f);
    return 0;
}
