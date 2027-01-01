// parts SEEDS: each thread goes on from what the first part has taught. The packer and the one who restores have to know the same then, to the last entry
// of each table. This packs made-up data in two parts, restores it, and compares all that both have learned after each part.
#define main fast_main
#include "fast.c"
#undef main
#ifndef KEPT_ON
#define KEPT_ON(m) ((m)->kept.on)
#endif
static uint64_t g_state;
static uint32_t any(void) { g_state = g_state * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(g_state >> 33); }
static void made(uint8_t *t, int64_t n) {                // new bytes, and stretches from before, some of them with an error
    const uint32_t kinds = 1 + any() % 256, longest = 2 + any() % 300, wrong = 1 + any() % 200, fresh = 1 + any() % 4;
    for (int64_t i = 0; i < n;) {
        const int64_t from = i ? (int64_t)(any() % (uint32_t)i) : 0;
        const int copy = i && any() % (fresh + 1);
        const int64_t l = 1 + any() % longest;
        for (int64_t j = 0; j < l && i < n; j++, i++) t[i] = !copy ? any() % 9 ? (uint8_t)(any() % kinds) : (uint8_t)",;\n0 "[any() % 5] : any() % wrong ? t[from + j] : (uint8_t)any();
    }
}
// Rows of numbers: some near to those before, some the sum of others, some with a companion; and records of the same length with rare ends, and names that come back from far before; or two clocks and a place that run through the same values again and again
static void rows(uint8_t *t, int64_t n) {
    char line[400];
    const int kind = (int)(any() % 5), every = 40 + (int)(any() % 60);
    long long x = 40000000 + any() % 1000000, step = 3 + any() % 900, sum = 0;
    int64_t i = 0;
    int runs[3][64]; for (int k = 0; k < 192; k++) runs[k / 64][k % 64] = (int)(any() % 10000);
    const int long_ = 20 + (int)(any() % 40);
    for (long long row = 0; i < n; row++) {
        x += step + (long long)(any() % 7) - 3; const long long a = any() % 1000, b = any() % 5000; sum += a;
        int l;
        if (kind == 0) l = sprintf(line, "%lld,%lld.%06lld,%lld,%lld,%lld\n", row, x / 1000000, x % 1000000, a, b, a + b);
        else if (kind == 1) l = sprintf(line, "%lld;%lld;%lld;%lld;%lld\n", a, sum, x, x + 5000 + (long long)(any() % 9), row * 7);
        else if (kind == 2) l = sprintf(line, "<item><name>place %05lld</name><at>%04lld</at></item>\n%s", row % 700 * 7919 % 100000, a, row % every == every - 1 ? "</part>\n<part>\n" : "");
        else if (kind == 4) l = sprintf(line, "%lld at %d.%02d, unit %d: %lld to %d%s\n", b, runs[0][row % long_] % 100, runs[0][row % long_] / 100, runs[1][row % (long_ - 7)], a, runs[2][(row + any() % 9 / 8) % long_], row % 11 ? "" : " late");
        else l = sprintf(line, "%08lld | user%05lld | %s | %lld.%02lld\n", row, (row * row) % 997 * 101, row % 3 ? "open" : "shut", x / 100, x % 100);
        for (int k = 0; k < l && i < n; k++) t[i++] = (uint8_t)line[k];
    }
}
// A picture: a tile that comes again, some pixels of it wrong, and rows taken whole from far above
static void drawn(uint8_t *t, int64_t n, int row, int pixel) {
    const uint32_t colors = 2 + any() % 60, wrong = 5 + any() % 200, high = 3 + any() % 40, wide = 4 + any() % 60;
    uint8_t *const tile = got(malloc((size_t)high * wide * 4));
    for (uint32_t i = 0; i < high * wide * 4; i++) tile[i] = (uint8_t)(any() % colors * 3);
    for (int64_t i = 0; i < n; i++) {
        const int64_t y = i / row, x = i % row;
        if (!x && y > 50 && any() % 20 == 0) {
            const int64_t from = (int64_t)(any() % (uint32_t)(y - 1)) * row;
            for (int k = 0; k < row && i < n; k++) t[i++] = t[from + k];
            i--; continue;
        }
        t[i] = any() % wrong ? tile[(y % high * wide + x / pixel % wide) * 4 + x % pixel] : (uint8_t)any();
    }
    free(tile);
}
static int g_wrong, g_on[7];
static void same(const void *a, const void *b, size_t size, const char *what, int list, int part) {
    if (!size || !memcmp(a, b, size)) return;
    size_t k = 0, all = 0;
    while (((const uint8_t *)a)[k] == ((const uint8_t *)b)[k]) k++;
    for (size_t j = k; j < size; j++) all += ((const uint8_t *)a)[j] != ((const uint8_t *)b)[j];
    if (g_wrong++ < 5) printf("list %d, after part %d: %s differs in %zu bytes, the first at %zu\n", list, part, what, all, k);
}
static void compare(const Ln *a, const Ln *b, int64_t n, int list, int part) {
    same(a->t, b->t, ((size_t)LN_D << a->tb) * sizeof *a->t, "the table of counters", list, part);
    same(a->last, b->last, (size_t)LN_L * sizeof *a->last << a->lb, "the table of last bytes", list, part);
    same(a->f.at, b->f.at, sizeof(int32_t) << (a->tb + 3), "the table of matches", list, part);
    same(a->f.far, b->f.far, sizeof(int32_t) << a->f.fb, "the table of long matches", list, part);
    if (a->y.steps) same(a->y.steps, b->y.steps, (size_t)(n >> LN_STEP) * sizeof(uint16_t), "the lengths of records", list, part);
    if (a->f.broke && b->f.broke) same(a->f.broke, b->f.broke, (size_t)(n >> 5) + 1, "where matches ended", list, part);
    else if (a->f.broke || b->f.broke) same("a", "b", 1, "whether the ends of matches are noted", list, part);
    const Relate *const r = &a->y.rel, *const q = &b->y.rel;
    if (r->on && q->on) {
        const size_t have = r->cnt < RL_KEPT ? (size_t)r->cnt : RL_KEPT;
        same(r->start, q->start, have * 4, "where fields begin", list, part); same(r->hash, q->hash, have * 4, "what fields were", list, part); same(r->at, q->at, have, "the columns", list, part);
        same(r->rows, q->rows, sizeof(int32_t) << RL_BITS, "the last rows", list, part); same(r->seen, q->seen, sizeof(int32_t) << RL_BITS, "the last fields", list, part);
    }
    if (a->y.back.on && b->y.back.on) same(a->y.back.start, b->y.back.start, ((size_t)12 << a->y.back.bits) + ((BK_WAYS * sizeof(BkEntry)) << a->y.back.tb), "the words from before", list, part);
    if (a->y.after.on && b->y.after.on) same(a->y.after.t, b->y.after.t, af_room(a->y.after.bits), "what came after the same values", list, part);
    static Ln x, y;                                      // and the rest, without what is only needed for a moment, and where things lie
    Ln *const both[2] = {&x, &y};
    memcpy(&x, a, sizeof x); memcpy(&y, b, sizeof y);
    for (int k = 0; k < 2; k++) {
        Ln *const m = both[k];
        m->f.line = (MxPlaces *)(m->f.line - m->f.at); m->f.at = NULL; m->f.far = NULL; m->f.broke = NULL;
        m->t = NULL; m->last = NULL; memset(m->row, 0, sizeof m->row); memset(m->held, 0, sizeof m->held);
        m->most = m->pause = m->paused = m->ahead = 0; m->y.buf = NULL; m->y.steps = NULL; m->opinion = NULL;
        m->y.back.start = m->y.back.hash = NULL; m->y.back.seen = NULL; m->y.back.tab = NULL;
        m->y.after.t = NULL; for (int j = 0; j < AF_KEYS; j++) m->y.after.at[j] = NULL;
        m->y.rel.start = m->y.rel.hash = NULL; m->y.rel.at = NULL; m->y.rel.rows = m->y.rel.seen = NULL;
    }
    same(&x, &y, sizeof x, "the rest", list, part);
}
// Short data, where another list has a say (opinion.h). Both sides have to know the same after it, of either list
static int opinions(int seeds) {
    static const int64_t edges[] = {1, OP_FEWEST - 1, OP_FEWEST, OP_FEWEST + 1, OP_BYTES - 1, OP_BYTES, OP_BYTES + 1};
    int64_t lost = 0, count = 0, asked = 0, takes[2] = {0};
    for (int seed = 0; seed < seeds; seed++) for (int list = 0; list < LN_LISTS; list++) {
        g_state = (uint64_t)(7000000 + seed * LN_LISTS + list) * 0x9E3779B97F4A7C15ull;
        const int64_t n = seed < 7 ? edges[seed] : 1 + any() % (seed & 1 ? OP_BYTES + 999 : 9999);
        uint8_t *const t = got(malloc((size_t)n)), *const o = got(calloc((size_t)n, 1));
        if (seed % 3) made(t, n); else rows(t, n);
        for (int brief = 0; brief < 2; brief++) {
            Coder c, d;
            Ln *const m = ln_new(n, n, list), *const w = ln_new(n, n, list);
            m->brief = w->brief = brief && OP_FOR(n);
            coder_init_enc(&c, 2 * n + 64);
            ln_code(&c, t, 0, n, m, list);
            const int64_t size = coder_finish(&c);
            coder_init_dec(&d, c.out, size);
            ln_code(&d, o, 0, n, w, list);
            compare(m, w, n, list, brief);
            lost += memcmp(t, o, (size_t)n) != 0; memset(o, 0, (size_t)n);
            if (OP_FOR(n)) takes[brief] += size;
            if (brief) { count++; asked += m->brief; }
            free(c.out); ln_free(m); ln_free(w);
        }
        free(t); free(o);
    }
    printf("%lld pieces, %lld with a second opinion, %lld lost, %d tables differ, %lld of 1000 bytes with it\n", (long long)count, (long long)asked, (long long)lost, g_wrong, (long long)(takes[1] * 1000 / takes[0]));
    return lost || g_wrong;
}
int main(int argc, char **argv) {
    bwtcm_tables();
    if (argc == 3 && !strcmp(argv[1], "opinions")) return opinions(atoi(argv[2]));
    int64_t lost = 0, count = 0;
    const int seeds = atoi(argv[argc - 1]);
    for (int seed = 0; seed < seeds + (seeds + 1) / 2; seed++) for (int kind = 0; kind < LN_ALL; kind++) {
        const int picture = kind >= LN_PIXELS;
        g_state = (uint64_t)(picture ? 1000000 + seed * 2 + kind : seed * LN_LISTS + kind) * 0x9E3779B97F4A7C15ull;
        const int64_t first = (int64_t)(1 + any() % (seed < seeds ? 8 : 80)) << LN_STEP, n = first + 1 + any() % (any() % 2 ? 400000 : 9000);
        uint8_t *const t = got(malloc((size_t)n)), *const o = got(calloc((size_t)n, 1));
        const int pixel = kind == LN_COLORS ? 2 + (int)(any() % 3) : 1, row = pixel * (LN_NARROWEST + (int)(any() % 900)), list = picture ? LN_WIDE(kind, row, pixel) : kind;
        if (picture && seed % 4) drawn(t, n, row, pixel); else if (seed < seeds) made(t, n); else rows(t, n);
        Coder c, d;
        Ln *m = ln_new(n, first, list), *w = ln_new(n, first, list);
        for (int part = 0; part < 2; part++) {
            const int64_t from = part ? first : 0, to = part ? n : first;
            if (part) { Ln *const m2 = ln_fork(m, first, n), *const w2 = ln_fork(w, first, n); compare(m2, w2, first, list, 0); ln_free(m); ln_free(w); m = m2; w = w2; }
            coder_init_enc(&c, 2 * (to - from));
            ln_code(&c, t, from, to, m, list);
            const int64_t size = coder_finish(&c);
            coder_init_dec(&d, c.out, size);
            ln_code(&d, o, from, to, w, list);
            compare(m, w, to, list, part);
            if (!part) { g_on[0] += m->y.nums.cols > 0; g_on[1] += m->y.near_on; g_on[2] += m->y.near.mates > 0; g_on[3] += m->y.back.on; g_on[4 + picture] += KEPT_ON(m); g_on[6] += m->y.after.on; }
            free(c.out);
        }
        lost += memcmp(t, o, (size_t)n) != 0; count++;
        ln_free(m); ln_free(w); free(t); free(o);
    }
    printf("switched on: relations %d, near numbers %d, companions %d, distances %d, kept distances %d, in pictures %d, values that come again %d\n", g_on[0], g_on[1], g_on[2], g_on[3], g_on[4], g_on[5], g_on[6]);
    printf("%lld pieces, %lld lost, %d tables differ\n", (long long)count, (long long)lost, g_wrong);
    return lost || g_wrong;
}
