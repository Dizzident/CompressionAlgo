// The C side of the trial of engine/tokens: made-up texts and pieces of files as tokens, some of them damaged, and what prototype/fast/token.h gives for them.
// See compare.py.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
#include <stdarg.h>
static void w4(Buf *b, uint32_t v) { put(b, &v, 4); }
static uint32_t r4(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void say(Buf *b, const char *format, ...) {
    char s[400];
    va_list a;
    va_start(a, format);
    vsnprintf(s, sizeof s, format, a);
    va_end(a);
    put(b, s, strlen(s));
}
static const char *const names[] = {"load", "store", "index", "the", "value", "of", "Error", "warning", "x", "timestamp", "id", "north", "a_b", "\xc3\xa9t\xc3\xa9", "GET", "status", "request", "requests", "requested", "reads"};
static double wave[8];
static int64_t stair[8];
// A number of some kind: a walk, a float of 32 bits with all its digits, one of few digits, a count, noise, or an odd one.
static void number(Buf *b, int kind, int k) {
    double *const v = &wave[k & 7];
    switch (kind) {
        case 0: *v += below(200) - 100; say(b, "%d", (int)*v); break;
        case 1: *v = *v * 0.9 + below(1000) / 77.0; say(b, "%.*g", 12 + k % 6, (double)(float)*v); break;
        case 2: *v += (below(200) - 100) / 100.0; say(b, "%.*f", 1 + k % 4, *v); break;
        case 3: *v += 1; say(b, "%ld", 1000 + (long)*v); break;
        case 4: say(b, "%u%u", rnd(), rnd()); break;
        case 5: say(b, "%.17g", rnd() / 1e6 / (1 + below(1000))); break;
        case 6: say(b, "0.%0*d", 1 + below(9), below(100)); break;
        case 7: for (int n = 1 + below(60); n > 0; n--) say(b, "%d", below(10)); if (below(2)) { say(b, "."); for (int n = below(60); n > 0; n--) say(b, "%d", below(10)); } break;
        case 8: say(b, "%.16g", (double)(float)(rnd() / 3e5)); break;
        case 9: say(b, "%d", below(3)); break;
        default: {                                        // a number that differs from the last one there by one of a few steps: small, with a point, or with up to 20 digits
            int64_t *const s = &stair[k & 7];
            const int points = kind == 11 ? 1 + k % 7 : kind == 12 ? 9 : 0, steps = 1 + (k * 5 + kind) % 18;
            if (!*s || *s < 0 || below(400) == 0) *s = kind == 12 ? (int64_t)(rnd() | 1) * 1000000007 : below(40) ? 1000 + below(1000000) : 9990;
            const int at = below(steps);
            *s += (at * at * 37 + at * 11 + k) % 90 - 30;
            if (*s < 0) *s = 0;
            int64_t ten = 1;
            for (int i = 0; i < points; i++) ten *= 10;
            if (points) say(b, "%lld.%0*lld", (long long)(*s / ten), points + (below(300) == 0), (long long)(*s % ten)); else say(b, "%lld", (long long)*s);
        }
    }
}
static void a_text(Buf *b, int64_t n) {
    const int way = below(7), cols = 1 + below(12), seps = below(4);
    int kinds[12];
    for (int i = 0; i < 12; i++) kinds[i] = below(13);
    memset(wave, 0, sizeof wave); memset(stair, 0, sizeof stair);
    const char *const sep = seps == 0 ? "," : seps == 1 ? "\t" : seps == 2 ? ";" : ", ";
    for (int row = 0; b->n < n; row++) {
        if (way == 0) for (int i = 0; i < cols; i++) { if (below(20)) number(b, kinds[i], i); say(b, "%s", i + 1 < cols ? sep : "\n"); }
        else if (way == 1) {
            say(b, "{\"id\": %d, \"%s\": \"%s\", \"v\": ", row, names[cols], names[below(20)]);
            number(b, kinds[0], 0);
            say(b, ", \"w\": [");
            for (int i = below(4); i >= 0; i--) { number(b, kinds[1], i); if (i) say(b, ", "); }
            say(b, "]}%s", below(10) ? "\n" : "");
        }
        else if (way == 2) { say(b, "2026-12-%02d %02d:%02d:%02d ", 1 + row / 500 % 28, row / 60 % 24, row % 60, below(60)); for (int i = below(8); i >= 0; i--) say(b, "%s ", names[below(20)]); number(b, kinds[2], 1); say(b, "\n"); }
        else if (way == 3) { for (int i = 2 + below(12); i > 0; i--) say(b, "%s%s", names[below(below(2) ? 20 : 5)], below(6) ? " " : "_-"); say(b, ".\n"); }
        else if (way == 4) { const int few = 1 + below(200), base = below(256); for (int i = 1 + below(300); i > 0; i--) { const uint8_t v = (uint8_t)(base + below(few)); put(b, &v, 1); } }
        else if (way == 5 && b->n > 100) { const int64_t l = 1 + below(200), d = 1 + below(b->n); for (int64_t i = 0; i < l; i++) { const uint8_t v = b->p[b->n - d]; put(b, &v, 1); } if (below(3) == 0) number(b, kinds[3], 2); if (below(9) == 0) say(b, "\n"); }
        else { say(b, "%*s%s %s(", 4 * below(4), "", names[below(20)], names[below(20)]); for (int i = below(3); i >= 0; i--) { say(b, "%s%d", names[below(9)], below(30)); if (i) say(b, ", "); } say(b, ") { return %d; }\n", below(100)); }
    }
    b->n = n;
}
static Buf file(const char *name) {
    Buf b = {0};
    FILE *f = fopen(name, "rb");
    if (!f) { perror(name); exit(1); }
    static uint8_t x[65536];
    for (size_t k; (k = fread(x, 1, sizeof x, f)) > 0;) put(&b, x, k);
    fclose(f);
    return b;
}
static void save(const char *name, const Buf *b) { FILE *f = fopen(name, "wb"); if (!f || fwrite(b->p, 1, (size_t)b->n, f) != (size_t)b->n || fclose(f)) { perror(name); exit(1); } }
// A text of up to `most` bytes: made up, or a piece of one of the files.
static Buf some_text(int64_t most, int files, char **file_names) {
    const int64_t n = 1 + below(below(3) ? most : below(3) ? most / 20 + 1 : 60);
    Buf t = {0};
    if (files > 0 && below(3)) {
        Buf f = file(file_names[below(files)]);
        if (f.n > 0) { const int64_t l = f.n < n ? f.n : n, at = below(f.n - l + 1); put(&t, f.p + at, (size_t)l); }
        free(f.p);
    }
    if (!t.n) a_text(&t, n);
    return t;
}
// make SEED COUNT MOST CASES [FILE...]: the cases, each up to MOST bytes; every second one is damaged
static void make(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int count = atoi(argv[3]);
    const int64_t most = atoll(argv[4]);
    Buf all = {0};
    for (int k = 0; k < count; k++) {
        Buf t = some_text(most, argc - 6, argv + 6);
        Buf s = {0};
        const int64_t took = tokens_encode(t.p, t.n, &s);
        Rd r = {s.p, s.n, 0};
        uint8_t sep = (uint8_t)get_u64(&r);
        const int64_t size = (int64_t)get_u64(&r);
        uint8_t *const p = s.p + r.i;
        if (p + size != s.p + s.n) abort();
        int64_t gives = t.n, has = size;
        const int harm = below(8);
        if (harm < 2 && size > 0) for (int i = 1 + below(3); i > 0; i--) p[below(size)] ^= (uint8_t)(1 + below(255));
        else if (harm == 2) { const int64_t from = below(size + 1); for (int64_t i = from; i < size; i++) p[i] = (uint8_t)rnd(); }
        else if (harm == 3) { if (below(2)) has = below(size + 1); else if (below(2)) gives = 1 + below(2 * gives); else sep = (uint8_t)rnd(); }
        const int64_t most = below(3) ? 3000000000 : took + (below(4) ? below(3) - 1 : below(200000) - 100000);       // often just enough, or one byte less
        put(&all, &sep, 1); w4(&all, (uint32_t)gives); w4(&all, (uint32_t)(most < 0 ? 0 : most)); w4(&all, (uint32_t)has); put(&all, p, (size_t)has);
        free(s.p); free(t.p);
    }
    save(argv[5], &all);
}
// back CASES OUT
static void back(char **argv) {
    const Buf d = file(argv[2]);
    Buf out = {0};
    for (int64_t i = 0; i < d.n;) {
        const int64_t n = r4(d.p + i + 1), most = r4(d.p + i + 5), size = r4(d.p + i + 9);
        Buf s = {0};
        put_u64(&s, d.p[i]); put_u64(&s, (uint64_t)size); put(&s, d.p + i + 13, (size_t)size);
        uint8_t *const b = calloc((size_t)n + 32, 1);
        Rd r = {s.p, s.n, 0};
        jmp_buf fault;
        g_held = 0; g_hold_most = most;
        uint8_t ok = 0;
        if (!setjmp(fault)) { g_fault = &fault; tokens_decode(&r, b, n); ok = 1; }
        g_fault = NULL;
        put(&out, &ok, 1);
        if (ok) put(&out, b, (size_t)n);
        free(b); free(s.p);
        i += 13 + size;
    }
    save(argv[3], &out);
}
// pack SEED COUNT MOST TEXTS STREAMS [FILE...]: texts, each with its length in front, and what C makes of them, with what restoring that takes in front, and its length
static void pack_texts(int argc, char **argv) {
    seed((uint64_t)atoll(argv[2]));
    const int64_t most = atoll(argv[4]);
    Buf texts = {0}, streams = {0};
    for (int k = atoi(argv[3]); k > 0; k--) {
        Buf t = some_text(most, argc - 7, argv + 7), s = {0};
        const int64_t took = tokens_encode(t.p, t.n, &s);
        w4(&texts, (uint32_t)t.n); put(&texts, t.p, (size_t)t.n);
        w4(&streams, (uint32_t)took); w4(&streams, (uint32_t)s.n); put(&streams, s.p, (size_t)s.n);
        free(t.p); free(s.p);
    }
    save(argv[5], &texts); save(argv[6], &streams);
}
int main(int argc, char **argv) {
    if (argc > 5 && !strcmp(argv[1], "make")) make(argc, argv);
    else if (argc == 4 && !strcmp(argv[1], "back")) back(argv);
    else if (argc > 6 && !strcmp(argv[1], "pack")) pack_texts(argc, argv);
    else return 2;
    return 0;
}
