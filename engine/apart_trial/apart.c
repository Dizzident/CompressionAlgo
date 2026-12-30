// The C side of the trial of paths 20, 21 and 22: what links.h, decimals.h and spelled.h of prototype/fast take each file apart into. See compare.py, which puts g_as_is into fast.c.
#define main fast_main
#include "fast.c"
#undef main
static void say(const uint8_t *p, int64_t n) { printf(" %lld:%08x", (long long)n, check_sum(p, n)); }
static void links(const uint8_t *in, int64_t n) {
    if (n < 1024 || looks_like_text(in, n)) return;
    LkChain *const c = got(malloc(LK_CHAINS * sizeof *c));
    const int chains = lk_find(in, n, c);
    if (chains) {                                            // from here on as in fast.c
        Buf o = {0}, *const out = &o;
        uint8_t *const moved = got(malloc((size_t)n + 1));
        memcpy(moved, in, (size_t)n);
        put_u64(out, PATH_LINKS);
        put_u64(out, (uint64_t)chains);
        for (int i = 0; i < chains; i++) {
            put_u64(out, (uint64_t)c[i].at); put_u64(out, (uint64_t)c[i].count); put_u64(out, (uint64_t)(c[i].step / 2 + c[i].big));
            for (int k = 0; k < lk_fields(&c[i]); k++) { put_u64(out, c[i].f[k].way); if (c[i].f[k].way > 2) { put_u64(out, c[i].f[k].of); put_u64(out, c[i].f[k].round); } }
            if (!c[i].step) put_u64(out, (uint64_t)c[i].rows);
            if (c[i].rows) { put_u64(out, (uint64_t)c[i].table); put_u64(out, (uint64_t)c[i].by); put_u64(out, c[i].to); put_u64(out, c[i].from); }
        }
        for (int i = 0; i < chains; i++) if (c[i].rows) lk_table(moved, &c[i], 0);
        for (int i = 0; i < chains; i++) lk_chain(moved, &c[i], 0);
        printf("20");
        say(o.p, o.n);
        say(moved, n);
        printf("\n");
        free(o.p); free(moved);
    }
    free(c);
}
static void decimals(const uint8_t *in, int64_t n) {
    DcWay way;
    const int mark = dc_find(in, n, &way) ? free_byte(in, n) : -1;
    if (mark < 0) return;
    uint8_t *const t = got(malloc((size_t)n * 2 + DC_ROOM));
    const int64_t m = dc_shorten(in, n, way, (uint8_t)mark, t);
    if (m < n) {
        Buf o = {0}, *const out = &o;
        put_u64(out, PATH_DECIMALS);
        put_u64(out, (uint64_t)(way.code * 2 + way.marks));
        put_u64(out, (uint64_t)mark);
        put_u64(out, (uint64_t)m);
        printf("21");
        say(o.p, o.n);
        say(t, m);
        printf("\n");
        free(o.p);
    }
    free(t);
}
static void texts(const uint8_t *in, int64_t n) {           // with g_as_is, compress_body() stores the parts, and counts how often it is asked for the data as it was
    Buf o = {0};
    g_as_is = 1; g_held = 0; g_hold_most = INT64_MAX / 4;
    if (spelled_encode(in, n, &o)) {
        Rd r = {o.p, o.n, 0};
        get_u64(&r);
        const int64_t many = (int64_t)get_u64(&r), cn = (int64_t)get_u64(&r);
        const uint8_t *const notes = get_bytes(&r, cn);
        printf("22 %lld %lld", (long long)many, (long long)get_u64(&r));
        say(notes, cn);
        for (int k = 0; k < 3; k++) {
            const int64_t len = (int64_t)get_u64(&r), size = len ? (int64_t)get_u64(&r) : 0;
            const uint8_t *const p = get_bytes(&r, size);
            say(len ? p + size - len : p, len);
        }
        printf(" %d\n", g_as_is > 1);
    }
    free(o.p);
}
int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        FILE *const f = fopen(argv[a], "rb");
        if (!f) return 1;
        fseek(f, 0, SEEK_END);
        const int64_t n = ftell(f);
        rewind(f);
        uint8_t *const in = got(malloc((size_t)n + 16));
        if ((int64_t)fread(in, 1, (size_t)n, f) != n) return 1;
        fclose(f);
        links(in, n);
        decimals(in, n);
        texts(in, n);
        printf("done\n");
        free(in);
    }
}
