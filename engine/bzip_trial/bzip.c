// The C side of the trial of engine/bzip: blocks of bzip2 in files, whole and cut, moved by some bits, with tables of codes that no program would choose, and damaged; and what prototype/fast
// gives for them. See compare.py.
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
static void bits_of(Buf *b, int64_t *bit, uint64_t v, int k) {            // k bits at the end
    while (k--) {
        if (!(*bit & 7)) put(b, &(uint8_t){0}, 1);
        b->p[*bit >> 3] |= (uint8_t)((v >> k & 1) << (7 - (*bit & 7)));
        ++*bit;
    }
}
// The blocks of a file, put together in another way, some with other tables
static Buf moved(const Buf *f) {
    BzWork *const w = bz_work();
    Buf out = {0};
    int64_t bit = 0;
    uint32_t sum = 0;
    for (int k = below(40); k > 0; k--) bits_of(&out, &bit, rnd() & 255, 8);
    if (below(2)) { bits_of(&out, &bit, 0x425a68, 24); bits_of(&out, &bit, '1' + below(9), 8); }
    else if (below(2)) bits_of(&out, &bit, rnd() & 127, below(8));
    int blocks = 0;
    for (int64_t at = bz_find(f->p, f->n, 0); at >= 0 && blocks < 6; at = bz_find(f->p, f->n, at + 48)) {
        BzBlock b;
        if (!bz_open(w, f->p, f->n, at, &b)) continue;
        blocks++;
        if (below(2)) {                                  // other tables: lengths change places, spans take others
            bz_write(w, b.sum, b.tie, b.longest);
            if (below(2)) for (int i = 1 + below(6); i > 0; i--) { const int t = below(w->tables), x = below(w->alpha), y = below(w->alpha); const uint8_t l = w->len[t][x]; w->len[t][x] = w->len[t][y]; w->len[t][y] = l; }
            for (int i = below(9); i > 0; i--) w->pick[below(w->spans)] = (uint8_t)below(w->tables);
            b.longest = 0;
        }
        const int64_t bits = bz_write(w, b.sum, b.tie, b.longest);
        for (int64_t i = 0; i < bits; i++) bits_of(&out, &bit, w->bits[i >> 3] >> (7 - (i & 7)) & 1, 1);
        sum = bz_turn(sum) ^ b.sum;
        const int next = below(8);
        if (next < 3) { bits_of(&out, &bit, BZ_LAST, 48); bits_of(&out, &bit, below(4) ? sum : rnd(), 32); while (bit & 7) bits_of(&out, &bit, !below(20), 1); sum = 0; }
        if (next == 1) { bits_of(&out, &bit, 0x425a6839, 32); }
        if (next == 2 || next == 3) for (int i = below(50); i > 0; i--) bits_of(&out, &bit, rnd() & 1, 1);
    }
    if (below(3)) for (int k = below(20); k > 0; k--) bits_of(&out, &bit, rnd() & 255, 8);
    bz_free(w);
    return out;
}
// make SEED COUNT MOST OUT FILE...
static void make(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]);
    const int64_t most = atoll(argv[4]);
    Buf all = {0};
    for (int k = 0; k < count; k++) {
        Buf f = file(argv[6 + below(argc - 6)]);
        if (f.n > most) f.n = most;
        if (below(3)) { const Buf g = moved(&f); free(f.p); f = g; }
        if (!below(4) && f.n) f.n = below(f.n + 1);
        uint8_t *const in = malloc((size_t)f.n + 1);     // so that it ends where the memory does
        memcpy(in, f.p, (size_t)f.n);
        Buf out = {0};
        g_held = 0; g_hold_most = INT64_MAX / 4; g_need = 0; g_rest = 0; g_ends = 0; g_nested = 0;
        int64_t n = f.n;
        const int any = n && bz_encode(in, n, &out, 1, 0);
        free(in); free(f.p);
        if (!any) { w4(&all, 0); for (int i = 0; i < 6; i++) w4(&all, 0); free(out.p); continue; }
        Rd r = {out.p, out.n, 0};
        if (get_u64(&r) != PATH_SORTED) exit(4);
        int64_t found = (int64_t)get_u64(&r), size = (int64_t)get_u64(&r), room = ((int64_t)1 << 30) / 1024;
        Buf part[4] = {{0}};
        put(&part[0], get_bytes(&r, size), size);
        for (int i = 1; i < 4; i++) {
            const int64_t len = (int64_t)get_u64(&r);
            if (!len) continue;
            const int64_t packed = (int64_t)get_u64(&r);
            Rd q = {get_bytes(&r, packed), packed, 0};
            uint8_t *const b = calloc((size_t)len + 32, 1);
            decompress_body(&q, b, len, i > 1 ? 2 : 1);
            put(&part[i], b, len);
            free(b);
        }
        free(out.p);
        const int harm = k & 1 ? 1 + below(5) : 0;
        if (harm == 1 || harm == 2) { Buf *const p = &part[harm == 1 ? 0 : below(4)]; if (p->n) for (int i = 1 + below(3); i > 0; i--) p->p[below(p->n)] ^= (uint8_t)(1 << below(8)); }
        if (harm == 3) { Buf *const p = &part[below(4)]; if (p->n) p->n = below(2) ? below(p->n + 1) : p->n - 1; }
        if (harm == 4) n = below(2) ? n + below(5) - 2 : 1 + below(2 * n);
        if (harm == 5) { if (below(2)) found += below(3) - 1; else room = 24576 + below(3) - 1; }
        if (n < 1) n = 1;
        w4(&all, (uint32_t)n); w4(&all, (uint32_t)found);
        for (int i = 0; i < 4; i++) w4(&all, (uint32_t)part[i].n);
        w4(&all, (uint32_t)room);
        for (int i = 0; i < 4; i++) { put(&all, part[i].p, part[i].n); free(part[i].p); }
    }
    save(argv[5], &all);
}
// raw SEED COUNT MOST OUT FILE...: pieces of data as they are, each behind its length
static void raw(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]);
    const int64_t most = atoll(argv[4]);
    Buf all = {0};
    for (int k = 0; k < count; k++) {
        Buf f = file(argv[6 + below(argc - 6)]);
        if (f.n > most) f.n = most;
        if (below(3)) { const Buf g = moved(&f); free(f.p); f = g; }
        if (!below(4) && f.n) f.n = below(f.n + 1);
        if (!below(4)) for (int i = 1 + below(3); i > 0 && f.n; i--) f.p[below(f.n)] ^= (uint8_t)(1 << below(8));
        w4(&all, (uint32_t)f.n);
        put(&all, f.p, f.n);
        free(f.p);
    }
    save(argv[5], &all);
}
// open RAW OUT: what bz_encode makes of each: how much of the data that is, how many runs of blocks there are, and the notes and the three parts, each behind its length
static void opened(char **argv) {
    const Buf d = file(argv[2]);
    Buf all = {0};
    const int may_end = getenv("CUTS") != NULL;
    for (int64_t at = 0; at < d.n;) {
        const int64_t n = r4(d.p + at);
        uint8_t *const in = malloc((size_t)n + 1);       // so that it ends where the memory does
        memcpy(in, d.p + at + 4, (size_t)n);
        at += 4 + n;
        Buf out = {0};
        g_held = 0; g_hold_most = INT64_MAX / 4; g_need = 0; g_rest = 0; g_ends = 0; g_nested = 0;
        const int any = n && bz_encode(in, n, &out, 1, may_end);
        free(in);
        if (!any) { w4(&all, 0); w4(&all, 0); for (int i = 0; i < 4; i++) w4(&all, 0); free(out.p); continue; }
        Rd r = {out.p, out.n, 0};
        if (get_u64(&r) != PATH_SORTED) exit(4);
        w4(&all, (uint32_t)(g_ends ? g_ends : n));
        w4(&all, (uint32_t)get_u64(&r));
        const int64_t size = (int64_t)get_u64(&r);
        w4(&all, (uint32_t)size);
        put(&all, get_bytes(&r, size), size);
        for (int i = 1; i < 4; i++) {
            const int64_t len = (int64_t)get_u64(&r);
            w4(&all, (uint32_t)len);
            if (!len) continue;
            const int64_t packed = (int64_t)get_u64(&r);
            Rd q = {get_bytes(&r, packed), packed, 0};
            uint8_t *const b = calloc((size_t)len + 32, 1);
            decompress_body(&q, b, len, i > 1 ? 2 : 1);
            put(&all, b, len);
            free(b);
        }
        free(out.p);
    }
    save(argv[3], &all);
}
// back CASES OUT
static void back(char **argv) {
    const Buf d = file(argv[2]);
    Buf out = {0};
    for (int64_t i = 0; i < d.n;) {
        const int64_t n = r4(d.p + i), found = r4(d.p + i + 4), room = (int64_t)r4(d.p + i + 24) * 1024;
        int64_t len[4], held = 0;
        for (int k = 0; k < 4; k++) len[k] = r4(d.p + i + 8 + 4 * k);
        i += 28;
        Buf s = {0};
        put_u64(&s, (uint64_t)found); put_u64(&s, (uint64_t)len[0]); put(&s, d.p + i, len[0]);
        i += len[0];
        for (int k = 1; k < 4; k++) {
            put_u64(&s, (uint64_t)len[k]);
            if (!len[k]) continue;
            put_u64(&s, (uint64_t)(len[k] + 1)); put_u64(&s, PATH_STORE); put(&s, d.p + i, len[k]);
            i += len[k]; held += len[k];
        }
        uint8_t *const p = malloc((size_t)s.n), *const b = calloc((size_t)n + 1, 1);
        memcpy(p, s.p, (size_t)s.n);
        Rd r = {p, s.n, 0};
        jmp_buf fault;
        g_held = 0; g_hold_most = room + held; g_nested = 0;
        uint8_t ok = 0;
        if (!setjmp(fault)) { g_fault = &fault; bz_decode(&r, b, n, 1); ok = 1; }
        g_fault = NULL;
        put(&out, &ok, 1);
        if (ok) put(&out, b, n);
        free(b); free(p); free(s.p);
    }
    save(argv[3], &out);
}
int main(int argc, char **argv) {
    v_ready();
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    df_init();
    cs_tables();
    pthread_once(&bz_once, bz_tables);
    g_threads = 1;
    if (argc > 6 && !strcmp(argv[1], "make")) make(argc, argv);
    else if (argc > 6 && !strcmp(argv[1], "raw")) raw(argc, argv);
    else if (argc == 4 && !strcmp(argv[1], "open")) opened(argv);
    else if (argc == 4 && !strcmp(argv[1], "back")) back(argv);
    else return 2;
    return 0;
}
