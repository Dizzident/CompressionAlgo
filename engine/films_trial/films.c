// The C side of the trial of engine/films: made-up films with sound and other data between their frames, some of them damaged, and what prototype/fast gives for them.
// What isn't a coded frame is only stored here. See compare.py.
#define V_WILD                                           // small frames with 32 states, and vectors that no search would find
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
static void w4(Buf *b, uint32_t v) { put(b, &v, 4); }
static uint32_t r4(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static Buf file(const char *path) {
    FILE *const f = fopen(path, "rb");
    if (!f) exit(3);
    fseek(f, 0, SEEK_END);
    Buf b = {0};
    const int64_t n = ftell(f);
    rewind(f);
    uint8_t *const p = malloc((size_t)n + 32);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) exit(3);
    fclose(f);
    b.p = p; b.n = n;
    return b;
}
static void save(const char *path, const Buf *b) {
    FILE *const f = fopen(path, "wb");
    if (!f || fwrite(b->p, 1, (size_t)b->n, f) != (size_t)b->n || fclose(f)) exit(3);
}
static void stored(Buf *out, const uint8_t *p, int64_t n) {
    if (!n) return;
    put_u64(out, (uint64_t)n + 1); put_u64(out, PATH_STORE); put(out, p, (size_t)n);
}
#include "filmed.h"
#include "recolored.h"
// A film as video_encode() writes it, without the number of its path, and what it has to give
static int64_t film(Buf *out, int size, int64_t *need) {
    Film f = film_made(size, NULL, 0);
    *need = f.need;
    if (g_harm == 1 && f.v.n) for (int i = 1 + below(3); i > 0; i--) { const int64_t p = below(f.v.n); f.v.p[p] ^= (uint8_t)(1 << below(8)); }
    if (g_harm == 2) { const int64_t a = f.at[below(f.count)]; for (int i = 1 + below(3); i > 0; i--) { const int64_t p = a + below(200); if (p < f.v.n) f.v.p[p] ^= (uint8_t)(1 << below(8)); } }
    const int64_t begun = out->n;
    film_form(&f, out);
    for (int t = 0, i = 0; t < f.frames; t++) { put_u64(out, (uint64_t)f.len[t]); put_u64(out, f.again[t] ? 0 : (uint64_t)(f.at[i + 1] - f.at[i]) * 2 + f.given[i]); i += !f.again[t]; }
    if (g_harm == 3) for (int i = 1 + below(2); i > 0; i--) { const int64_t a = begun + below(out->n - begun); out->p[a] ^= (uint8_t)(1 << below(8)); }
    put(out, f.v.p, (size_t)f.v.n);
    if (g_harm == 4 && f.low.n && below(2)) f.low.p[below(f.low.n)] ^= (uint8_t)(1 << below(8));
    if (g_harm == 4 && f.others.n > f.first) f.others.p[f.first + below(f.others.n - f.first)] ^= (uint8_t)(1 << below(8));
    if (g_harm == 4 && f.odd.n) { const int64_t a = below(f.odd.n); f.odd.p[a] ^= (uint8_t)(1 << below(8)); }
    stored(out, f.low.p, f.low.n);
    if (f.others.n > f.first) put(out, f.others.p + f.first, (size_t)(f.others.n - f.first));
    put_u64(out, (uint64_t)(f.sound ? f.odds + 1 : 0)); put(out, f.odd.p, (size_t)f.odd.n);
    for (int i = 0; i <= f.sound; i++) stored(out, f.part[i].p, f.part[i].n);
    put(out, f.in, (size_t)f.n);
    const int64_t n = f.n;
    film_free(&f);
    return n;
}
// The same for a film whose colors come from another one, which film() makes. Now and then what it comes from does so itself, which nothing may take
static int64_t colored(Buf *out, int size, int64_t *need) {
    Buf inner = {0}; int64_t m = film(&inner, size, need); inner.n -= m;
    Recolored f = recolored_made(inner.p + inner.n, m);
    if (!f.n) { put(out, inner.p, (size_t)(inner.n + m)); free(inner.p); return m; }
    if (g_harm && !below(25)) { put_u64(out, VIDEO_HIDDEN); put(out, f.notes.p, (size_t)f.notes.n); }           // two of these numbers and notes
    if (g_harm == 1 && below(2)) for (int i = 1 + below(2); i > 0; i--) f.notes.p[below(f.notes.n)] ^= (uint8_t)(1 << below(8));
    if (g_harm == 2 && below(2)) for (int i = 1 + below(2); i > 0; i--) f.part.p[below(f.part.n)] ^= (uint8_t)(1 << below(8));
    if (g_harm == 4 && below(3)) f.part.n = below(f.part.n) + 1;
    put_u64(out, VIDEO_HIDDEN); put(out, f.notes.p, (size_t)f.notes.n);
    put_u64(out, (uint64_t)f.part.n); stored(out, f.part.p, f.part.n);
    put_u64(out, !g_harm || below(100) ? PATH_VIDEO : PATH_STORE); put(out, inner.p, (size_t)inner.n);
    *need = f.part.n + (*need > f.planes ? *need : f.planes);
    put(out, f.all.p, (size_t)f.n);
    const int64_t n = f.n;
    recolored_free(&f); free(inner.p);
    return n;
}
// make SEED COUNT SIZE OUT: every second one is damaged. A file OUT.true has what each has to give without that, and in 4 bytes how much it is
static void make(char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]), size = atoi(argv[4]);
    Buf all = {0}, true_ = {0};
    for (int i = 0; i < count; i++) {
        Buf b = {0}; int64_t need = 0;
        g_harm = i & 1 ? 1 + below(7) : 0;
        const int side = below(4) ? size / 4 : size; int64_t n = below(3) ? film(&b, side, &need) : colored(&b, side, &need);
        b.n -= n;
        w4(&true_, (uint32_t)n); put(&true_, b.p + b.n, (size_t)n);
        uint64_t most = (uint64_t)1 << 31;
        if (g_harm == 5) { if (below(2)) b.n = below(b.n + 1); else if (below(2)) n = 1 + below(2 * n); else n += below(5) - 2; }
        if (g_harm == 6) most = (uint64_t)(need + below(5) - 3);
        if (g_harm == 7) for (int j = 1 + below(3); j > 0; j--) { const int64_t p = below(b.n); b.p[p] ^= (uint8_t)(1 << below(8)); }
        w4(&all, (uint32_t)n); w4(&all, (uint32_t)b.n); w4(&all, (uint32_t)most); w4(&all, (uint32_t)(most >> 32));
        put(&all, b.p, (size_t)b.n);
        free(b.p);
    }
    save(argv[5], &all);
    char name[4096];
    snprintf(name, sizeof name, "%s.true", argv[5]);
    save(name, &true_);
}
// back CASES OUT
static void back(char **argv) {
    const Buf d = file(argv[2]);
    Buf out = {0};
    int turn = 0;
    for (int64_t i = 0; i < d.n;) {
        const int64_t n = r4(d.p + i), size = r4(d.p + i + 4), most = (int64_t)r4(d.p + i + 8) | (int64_t)r4(d.p + i + 12) << 32;
        uint8_t *const p = malloc((size_t)size + 1), *const b = malloc((size_t)n + 32);
        memset(b, 0, (size_t)n);
        memcpy(p, d.p + i + 16, (size_t)size);
        Rd r = {p, size, 0};
        jmp_buf fault;
        g_threads = 1 + turn++ % 4;                              // that may make no difference
        g_held = 0; g_hold_most = most; g_nested = 0; g_deep = 0; g_block = n; g_rest = 0;
        uint8_t ok = 0;
        if (!setjmp(fault)) { g_fault = &fault; video_decode(&r, b, n, 0); ok = 1; }
        g_fault = NULL;
        put(&out, &ok, 1);
        if (ok) { w4(&out, (uint32_t)r.i); put(&out, b, (size_t)n); }
        free(b); free(p);
        i += 16 + size;
    }
    save(argv[3], &out);
}
int main(int argc, char **argv) {
    g_threads = 1;
    if (argc == 6 && !strcmp(argv[1], "make")) make(argv);
    else if (argc == 4 && !strcmp(argv[1], "back")) back(argv);
    else return 2;
    return 0;
}
