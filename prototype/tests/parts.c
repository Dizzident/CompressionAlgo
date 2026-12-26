// parts SEEDS: each thread goes on from what the first part has taught. The packer and the one who restores have to know the same then, to the last entry
// of each table. This packs made-up data in two parts, restores it, and compares all that both have learned after each part.
#define main fast_main
#include "fast.c"
#undef main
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
static int g_wrong;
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
    const Relate *const r = &a->y.rel, *const q = &b->y.rel;
    if (r->on && q->on) {
        const size_t have = r->cnt < RL_KEPT ? (size_t)r->cnt : RL_KEPT;
        same(r->start, q->start, have * 4, "where fields begin", list, part); same(r->hash, q->hash, have * 4, "what fields were", list, part); same(r->at, q->at, have, "the columns", list, part);
        same(r->rows, q->rows, sizeof(int32_t) << RL_BITS, "the last rows", list, part); same(r->seen, q->seen, sizeof(int32_t) << RL_BITS, "the last fields", list, part);
    }
    static Ln x, y;                                      // and the rest, without what is only needed for a moment, and where things lie
    Ln *const both[2] = {&x, &y};
    memcpy(&x, a, sizeof x); memcpy(&y, b, sizeof y);
    for (int k = 0; k < 2; k++) {
        Ln *const m = both[k];
        m->f.line = (MxPlaces *)(m->f.line - m->f.at); m->f.at = NULL; m->f.far = NULL;
        m->t = NULL; m->last = NULL; memset(m->row, 0, sizeof m->row); memset(m->held, 0, sizeof m->held);
        m->most = m->pause = m->paused = 0; m->y.buf = NULL; m->y.steps = NULL;
        m->y.rel.start = m->y.rel.hash = NULL; m->y.rel.at = NULL; m->y.rel.rows = m->y.rel.seen = NULL;
    }
    same(&x, &y, sizeof x, "the rest", list, part);
}
int main(int argc, char **argv) {
    bwtcm_tables();
    int64_t lost = 0, count = 0;
    for (int seed = 0; seed < atoi(argv[argc - 1]); seed++) for (int list = 0; list < LN_LISTS; list++) {
        g_state = (uint64_t)(seed * LN_LISTS + list) * 0x9E3779B97F4A7C15ull;
        const int64_t first = (int64_t)(1 + any() % 8) << LN_STEP, n = first + 1 + any() % (any() % 2 ? 400000 : 9000);
        uint8_t *const t = got(malloc((size_t)n)), *const o = got(calloc((size_t)n, 1));
        made(t, n);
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
            free(c.out);
        }
        lost += memcmp(t, o, (size_t)n) != 0; count++;
        ln_free(m); ln_free(w); free(t); free(o);
    }
    printf("%lld pieces, %lld lost, %d tables differ\n", (long long)count, (long long)lost, g_wrong);
    return lost || g_wrong;
}
