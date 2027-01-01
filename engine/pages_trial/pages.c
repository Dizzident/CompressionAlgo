// The C side of the trial of engine/pages: made-up pictures of black and white points within made-up text and those in files, some of them damaged, and what
// prototype/fast gives for them. See compare.py.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
#include "dots.h"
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
// What points_decode gives for the rest and what stands behind it, or NULL. `end` gets how many bytes of the latter it read.
static uint8_t *restored(const uint8_t *rest, int64_t left, const uint8_t *notes, int64_t size, int64_t n, int64_t *end) {
    Buf s = {0};
    put_u64(&s, (uint64_t)left);
    put_u64(&s, (uint64_t)(left + 1)); put_u64(&s, PATH_STORE); put(&s, rest, (size_t)left);      // the rest, stored
    const int64_t before = s.n;
    put(&s, notes, (size_t)size);
    uint8_t *const p = malloc((size_t)s.n), *b = calloc((size_t)n + 32, 1);
    memcpy(p, s.p, (size_t)s.n);
    Rd r = {p, s.n, 0};
    jmp_buf fault;
    g_held = 0; g_hold_most = ((int64_t)1 << 31) + left; g_nested = 0;
    volatile int ok = 0;
    if (!setjmp(fault)) { g_fault = &fault; points_decode(&r, b, n, 1); ok = 1; }
    g_fault = NULL;
    *end = r.i - before;
    free(p); free(s.p);
    if (!ok) { free(b); b = NULL; }
    return b;
}
// make SEED COUNT MOST OUT [FILE...]
static void make(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]);
    const int64_t most = atoll(argv[4]);
    Buf all = {0};
    for (int k = 0; k < count; k++) {
        Buf rest = {0}, notes = {0}, b = {0};
        PtList l = {0};
        const int harm = k & 1 ? 1 + below(4) : 0;
        if (argc > 6 && below(4)) {
            const Buf f = file(argv[6 + below(argc - 6)]);
            const int64_t from = below(3) ? 0 : below(f.n + 1), size = f.n - from < most ? f.n - from : most;
            put(&b, f.p + from, (size_t)(below(3) ? size : below(size + 1)));
            l = pt_find(b.p, b.n);
            free(f.p);
        }
        if (!l.n) { free(l.p); free(b.p); b = (Buf){0}; l = dotted(&b); }
        int64_t n = b.n;
        if (!l.n) { free(l.p); free(b.p); k--; continue; }
        dot_notes(b.p, n, l, &rest, &notes);
        if (!harm) {
            int64_t end;
            uint8_t *const x = restored(rest.p, rest.n, notes.p, notes.n, n, &end);
            if (!x || end != notes.n || memcmp(x, b.p, (size_t)n)) { fprintf(stderr, "case %d: C doesn't restore it\n", k); exit(5); }
            free(x);
        }
        if (harm == 1 && notes.n) { const int64_t near = notes.n < 40 ? notes.n : 40; for (int i = 1 + below(3); i > 0; i--) { const int64_t at = below(near); notes.p[at] ^= (uint8_t)(1 << below(8)); } }
        if (harm == 2 && notes.n) for (int i = 1 + below(3); i > 0; i--) { const int64_t at = below(notes.n); notes.p[at] ^= (uint8_t)(1 << below(8)); }
        if (harm == 3 && rest.n) for (int i = 1 + below(3); i > 0; i--) { const int64_t at = below(rest.n); rest.p[at] = below(2) ? (uint8_t)rnd() : (uint8_t)('0' + below(10)); }
        if (harm == 4) { if (below(2)) notes.n = below(notes.n + 1); else if (below(2)) n = 1 + below(2 * n); else n += below(5) - 2; if (n < 1) n = 1; }
        w4(&all, (uint32_t)n); w4(&all, (uint32_t)rest.n); w4(&all, (uint32_t)notes.n);
        put(&all, rest.p, (size_t)rest.n); put(&all, notes.p, (size_t)notes.n);
        free(rest.p); free(notes.p); free(l.p); free(b.p);
    }
    save(argv[5], &all);
}
// back CASES OUT
static void back(char **argv) {
    const Buf d = file(argv[2]);
    Buf out = {0};
    for (int64_t i = 0; i < d.n;) {
        const int64_t n = r4(d.p + i), left = r4(d.p + i + 4), size = r4(d.p + i + 8);
        int64_t end;
        uint8_t *const b = restored(d.p + i + 12, left, d.p + i + 12 + left, size, n, &end);
        const uint8_t ok = b != NULL;
        put(&out, &ok, 1);
        if (ok) { w4(&out, (uint32_t)end); put(&out, b, (size_t)n); }
        free(b);
        i += 12 + left + size;
    }
    save(argv[3], &out);
}
int main(int argc, char **argv) {
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    df_init();
    cs_tables();
    g_threads = 1;
    if (argc > 5 && !strcmp(argv[1], "make")) make(argc, argv);
    else if (argc == 4 && !strcmp(argv[1], "back")) back(argv);
    else return 2;
    return 0;
}
