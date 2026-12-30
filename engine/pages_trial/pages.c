// The C side of the trial of engine/pages: made-up pictures of black and white points within made-up text and those in files, some of them damaged, and what
// prototype/fast gives for them. See compare.py.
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
static void text(Buf *b, const char *s) { put(b, s, strlen(s)); }
static void figure(Buf *b, int v) {
    char s[32];
    snprintf(s, sizeof s, below(30) ? "%d" : "%0*d", below(30) ? v : 1 + below(9), v);
    text(b, s);
}
// Words, among them perhaps the width and the height, and other numbers.
static void words(Buf *b, int w, int h, const char *mark) {
    static const char *const some[] = {" /W ", " /H ", " ", "\n", " x ", " q\n", "<< /Length ", "\xc3\xa9", " 0 0 ", ",", " 1.5 ", " 65535 ", " 65536 ", " 123456 ", " 9999999 ", " 000012 ", "a", "-"};
    const int way = below(6);
    if (way == 5) return;
    for (int i = below(8); i > 0; i--) { if (below(3)) text(b, some[below(sizeof some / sizeof *some)]); else { text(b, " "); figure(b, below(70000)); } }
    if (way) {
        const int turned = below(2);
        text(b, " "); figure(b, turned ? h : w); text(b, " "); figure(b, turned ? w : h);
        for (int i = below(3) ? 0 : below(20); i > 0; i--) { text(b, " "); figure(b, 1 + below(300)); }
    }
    if (below(3)) text(b, mark);
}
// Rows of points, each like the one above but for a few.
static uint8_t *drawing(int w, int h) {
    const int R = pt_wide(w), noise = below(4) ? below(6) : 40, same = below(100), blank = below(3) ? 0 : below(4) ? 30 : 100;
    uint8_t *const d = calloc((size_t)h, (size_t)R);
    for (int y = 0; y < h; y++) {
        uint8_t *const p = d + (size_t)y * R;
        if (y && below(100) < same) { memcpy(p, p - R, (size_t)R); continue; }
        if (below(100) < blank) { if (!below(3)) memset(p, 255, (size_t)R); continue; }
        if (y) memcpy(p, p - R, (size_t)R);
        for (int k = y ? below(1 + noise) : 1 + below(1 + noise); k > 0; k--) {
            const int from = below(w), to = from + 1 + below(below(3) ? 9 : w);
            for (int x = from; x < to && x < w; x++) p[x >> 3] ^= (uint8_t)(128 >> (x & 7));
        }
    }
    return d;
}
// The bytes of a picture.
static void shown(Buf *b, PtPicture *p) {
    uint8_t *const d = drawing(p->w, p->h);
    const int R = pt_wide(p->w);
    p->tail = below(4);
    if (p->kind < PT_FAX) {
        for (int64_t i = 0; i < (int64_t)R * p->h; i++) if (p->kind) d[i] ^= 255; else if ((p->w & 7) && !below(50) && i % R == R - 1) d[i] ^= 1;
        put(b, d, (size_t)R * (size_t)p->h);
        p->raw = (int64_t)R * p->h;
        p->tail = below(9) ? 0 : p->tail;
    } else {
        const int64_t most = ((int64_t)p->w * 4 + 64) * p->h + 64;
        uint8_t *const t = malloc((size_t)most);
        int32_t *const all = malloc(((size_t)p->w + 8) * 2 * sizeof *all), *up = all, *now = all + p->w + 8;
        up[0] = up[1] = up[2] = up[3] = p->w;
        FxOut o = {t, 0, most, 0, 0};
        if ((p->w & 7)) for (int y = 0; y < p->h; y++) d[(int64_t)y * R + R - 1] &= (uint8_t)(0xff00 >> (p->w & 7));
        for (int y = 0; y < p->h; y++) { fx_changes(d + (int64_t)y * R, p->w, now); fx_write(&o, up, now, p->w, p->kind == PT_AHEAD); int32_t *const x = up; up = now; now = x; }
        if (!(p->tail & PT_BARE)) { fx_put(&o, 12, 1); fx_put(&o, 12, 1); }
        if (!o.have) p->tail &= ~PT_LOOSE;
        const int loose = o.have;
        if (loose) fx_put(&o, 8 - o.have, 0);
        p->raw = o.n - (loose && (p->tail & PT_LOOSE));
        put(b, t, (size_t)o.n);
        free(all); free(t);
    }
    free(d);
}
// Text with pictures, and where they are. Returns how many bytes of rows these have.
static PtList made(Buf *b) {
    PtList l = {0};
    static const char *const marks[] = {"\nstream\n", " ID ", "BI /IM true ID ", "\r\n", "12345678"};
    const char *const mark = marks[below(5)];
    const int count = 1 + (below(4) ? below(12) : below(3) ? 0 : below(300)), large = !below(60), kind = below(6);
    int w = 1 + below(200), h = 1 + below(60);
    if (!below(4)) text(b, marks[below(5)]);
    for (int k = 0; k < count; k++) {
        if (below(3)) { w = 1 + below(below(5) ? 200 : below(20) ? 3000 : 65535); if (!below(3)) w = (w + 7) & ~7; if (w > 65535) w = 65535; h = 1 + below(w > 3000 ? 9 : 60); }
        if (large && k < 6) { w = 8 * (1000 + below(3000)); h = 300 + below(900); }
        words(b, w, h, mark);
        if (!below(3) && k) for (int i = below(3); i > 0; i--) { text(b, mark); text(b, "more"); }
        PtPicture x = {.w = w, .h = h, .kind = kind < 4 ? kind : below(4)};
        if (l.n && !below(5)) {                                          // the same as one before
            const PtPicture *const o = &l.p[l.n - 1 - below(l.n < 40 ? l.n : 40)];
            Buf again = {0};
            put(&again, b->p + o->at, (size_t)o->raw);
            x = *o; x.same = 0; x.at = b->n;
            put(b, again.p, (size_t)again.n);
            free(again.p);
        } else {
            x.at = b->n;
            shown(b, &x);
        }
        if (x.raw) pt_add(&l, x, b->p);
    }
    words(b, w, h, mark);
    return l;
}
// The rest of the data, and what points_encode writes behind it.
static void coded(const uint8_t *in, int64_t n, const PtList l, Buf *rest, Buf *notes) {
    int64_t done = 0, parts = 0, rows = PT_PART;
    for (int64_t i = 0; i < l.n; i++) { put(rest, in + done, (size_t)(l.p[i].at - done)); done = l.p[i].at + l.p[i].raw; }
    put(rest, in + done, (size_t)(n - done));
    put(rest, "", 1); rest->n--;                                         // so that there is an address
    int64_t *const first = calloc((size_t)(l.n + 2), sizeof *first);
    for (int64_t i = 0; i < l.n; i++) { if (rows >= PT_PART) { first[parts++] = i; rows = 0; } if (!l.p[i].same) rows += (int64_t)pt_wide(l.p[i].w) * l.p[i].h; }
    first[parts] = l.n;
    PtNotes *const t = malloc(sizeof *t);
    Coder h;
    coder_init_enc(&h, 1 << 12);
    pt_notes(t);
    for (int64_t i = 0, gone = 0; i < l.n; i++) { PtPicture x = l.p[i]; x.at -= gone; gone += x.raw; pt_note(t, &h, &x, i, rest->p, rest->n); }
    coder_finish(&h);
    put_u64(notes, (uint64_t)l.n); put_u64(notes, (uint64_t)h.o); put(notes, h.out, (size_t)h.o);
    free(h.out); free(t);
    Buf streams = {0};
    for (int64_t k = 0; k < parts; k++) {
        int64_t all = 0, raw = 0;
        for (int64_t i = first[k]; i < first[k + 1]; i++) { raw += l.p[i].raw; if (!l.p[i].same) all += (int64_t)pt_wide(l.p[i].w) * l.p[i].h; }
        Coder c;
        coder_init_enc(&c, 1 << 16);
        PtCoder q = pt_coder(all);
        for (int64_t i = first[k]; i < first[k + 1]; i++) if (!l.p[i].same) pt_code(&q, &c, &l.p[i], (uint8_t *)in + l.p[i].at, n - l.p[i].at);
        pt_coder_done(&q);
        coder_finish(&c);
        put_u64(notes, (uint64_t)raw); put_u64(notes, (uint64_t)c.o);
        put(&streams, c.out, (size_t)c.o);
        free(c.out);
    }
    put(notes, streams.p, (size_t)streams.n);
    free(streams.p); free(first);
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
        if (!l.n) { free(l.p); free(b.p); b = (Buf){0}; l = made(&b); }
        int64_t n = b.n;
        if (!l.n) { free(l.p); free(b.p); k--; continue; }
        coded(b.p, n, l, &rest, &notes);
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
