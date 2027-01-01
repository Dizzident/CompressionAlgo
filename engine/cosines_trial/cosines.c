// The C side of the trial of engine/cosines: made-up pictures of cosines and those in files, some of them damaged, and what prototype/fast gives for them.
// See compare.py.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
#include "waved.h"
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
// The pictures that the packer finds in there. Returns 0 if there are none.
static int found_in(const uint8_t *in, int64_t n, Buf *rest, Buf *notes) {
    Buf out = {0};
    g_held = 0; g_hold_most = INT64_MAX / 4; g_need = 0; g_rest = 0;
    if (!cosines_encode(in, n, &out, 1)) return 0;
    Rd r = {out.p, out.n, 0};
    if (get_u64(&r) != PATH_COSINES) exit(4);
    const int64_t left = (int64_t)get_u64(&r), size = (int64_t)get_u64(&r);
    Rd q = {get_bytes(&r, size), size, 0};
    uint8_t *const b = calloc((size_t)left + 32, 1);
    decompress_body(&q, b, left, 1);
    put(rest, b, (size_t)left);
    put(notes, out.p + r.i, (size_t)(out.n - r.i));
    free(b); free(out.p);
    return 1;
}
// make SEED COUNT MOST OUT [FILE...]
static void make(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]);
    const int64_t most = atoll(argv[4]);
    Buf all = {0};
    for (int k = 0; k < count; k++) {
        Buf rest = {0}, notes = {0};
        const int harm = k & 1 ? 1 + below(4) : 0;
        int64_t n = 0;
        g_odd = harm == 1 ? 1 + below(60) : 0;
        if (argc > 6 && below(4)) {
            const Buf f = file(argv[6 + below(argc - 6)]);
            const int64_t from = below(3) ? 0 : below(f.n + 1), size = f.n - from < most ? f.n - from : most;
            n = below(3) ? size : below(size + 1);
            if (!found_in(f.p + from, n, &rest, &notes)) n = 0;
            free(f.p);
        }
        if (!n) n = waved(&rest, &notes, NULL);
        if (harm == 2 && notes.n) for (int i = 1 + below(3); i > 0; i--) { const int64_t at = below(notes.n); notes.p[at] ^= (uint8_t)(1 << below(8)); }
        if (harm == 3 && rest.n) for (int i = 1 + below(3); i > 0; i--) { const int64_t at = below(rest.n); rest.p[at] = (uint8_t)rnd(); }
        if (harm == 4) { if (below(2)) notes.n = below(notes.n + 1); else if (below(2)) n = 1 + below(2 * n); else n += below(5) - 2; if (n < 1) n = 1; }
        w4(&all, (uint32_t)n); w4(&all, (uint32_t)rest.n); w4(&all, (uint32_t)notes.n);
        put(&all, rest.p, (size_t)rest.n); put(&all, notes.p, (size_t)notes.n);
        free(rest.p); free(notes.p);
    }
    save(argv[5], &all);
}
// back CASES OUT
static void back(char **argv) {
    const Buf d = file(argv[2]);
    Buf out = {0};
    for (int64_t i = 0; i < d.n;) {
        const int64_t n = r4(d.p + i), left = r4(d.p + i + 4), size = r4(d.p + i + 8);
        Buf s = {0};
        put_u64(&s, (uint64_t)left);
        put_u64(&s, (uint64_t)(left + 1)); put_u64(&s, PATH_STORE); put(&s, d.p + i + 12, (size_t)left);      // the rest, stored
        const int64_t before = s.n;
        put(&s, d.p + i + 12 + left, (size_t)size);
        uint8_t *const p = malloc((size_t)s.n), *const b = calloc((size_t)n + 32, 1);
        memcpy(p, s.p, (size_t)s.n);
        Rd r = {p, s.n, 0};
        jmp_buf fault;
        g_held = 0; g_hold_most = ((int64_t)1 << 31) + left; g_nested = 0;
        uint8_t ok = 0;
        if (!setjmp(fault)) { g_fault = &fault; cosines_decode(&r, b, n, 1); ok = 1; }
        g_fault = NULL;
        put(&out, &ok, 1);
        if (ok) { w4(&out, (uint32_t)(r.i - before)); put(&out, b, (size_t)n); }
        free(b); free(p); free(s.p);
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
    dw_tables();
    g_threads = 1;
    if (argc > 5 && !strcmp(argv[1], "make")) make(argc, argv);
    else if (argc == 4 && !strcmp(argv[1], "back")) back(argv);
    else return 2;
    return 0;
}
