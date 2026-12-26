// Data whose distances or fields are moved by path 8, 19 or 20 of fast.c, and what these paths then say of how that was done. A trial includes this after fast.c
// and chance.h.
static int some(int most) { return below(3) ? below(most) : below(1 + below(most)); }
// Path 8, with a way that by chance fits some of the data: every byte value may mark a field.
static void place_it(uint8_t *t, int64_t n, Buf *out) {
    R2A a = {0};
    a.w = below(2) ? 2 : 4; a.be = below(2); a.s = below(2) ? 1 : 1 + some(below(3) ? 9 : 70000); a.ph = some(a.s + (below(9) ? 0 : 5)); a.k = 1 + below(8 * a.w);
    if (below(3)) a.k = 8 * a.w - below(9);
    const int many = 1 + some(below(3) ? 6 : 200);
    for (int i = 0; i < many; i++) { const int c = n && below(3) ? t[below(n)] : below(256); a.mask[c >> 3] |= (uint8_t)(1 << (c & 7)); }
    if (a.ph > 1 << 20) a.ph = 0;
    r2a_apply(t, n, &a, +1);
    put_u64(out, PATH_REL); put_u64(out, a.w); put_u64(out, a.be); put_u64(out, a.s); put_u64(out, a.ph); put_u64(out, a.k); put(out, a.mask, 32);
}
// Path 19: the shapes that jp_discover() finds, or some by chance.
static void jump_it(uint8_t *t, int64_t n, Buf *out) {
    static Jump j[JP_MOST];
    double rate = 0;
    int many = below(4) ? 0 : jp_discover(t, n, j, &rate, 0);
    if (!many) {
        many = 1 + below(JP_MOST);
        for (int k = 0; k < many; k++) {
            memset(&j[k], 0, sizeof j[k]);
            j[k].shape = below(JP_COUNT);
            const JpShape *const s = &JP_SHAPES[j[k].shape];
            const int width = jp_width(s);
            j[k].bits = below(3) ? width - below(3) : 2 + below(width - 1);
            const int classes = 1 + some(below(3) ? 10 : JP_CLASSES);
            for (int z = 0; z < classes; z++) {
                int c = below(3) ? below(JP_CLASSES) : below(256);
                if (n >= 16 && below(4)) { const int x = jp_class(t + below((n - 8) / s->align + 1) * s->align % (n - 7), j[k].shape, s); if (x >= 0) c = x; }
                j[k].is[c >> 3] |= (uint8_t)(1 << (c & 7));
            }
        }
    }
    put_u64(out, PATH_JUMPS); put_u64(out, many);
    for (int k = 0; k < many; k++) {
        jp_apply(t, n, &j[k], 0);
        int classes = 0;
        for (int c = 0; c < JP_CLASSES; c++) classes += j[k].is[c >> 3] >> (c & 7) & 1;
        put_u64(out, j[k].shape); put_u64(out, j[k].bits); put_u64(out, classes);
        for (int c = 0, last = -1; c < JP_CLASSES; c++) if (j[k].is[c >> 3] >> (c & 7) & 1) { put_u64(out, c - last - 1); last = c; }
    }
}
static void put_chains(const LkChain *c, int chains, Buf *out) {
    put_u64(out, PATH_LINKS); put_u64(out, (uint64_t)chains);
    for (int i = 0; i < chains; i++) {
        put_u64(out, (uint64_t)c[i].at); put_u64(out, (uint64_t)c[i].count); put_u64(out, (uint64_t)(c[i].step / 2 + c[i].big));
        for (int k = 0; k < lk_fields(&c[i]); k++) { put_u64(out, c[i].f[k].way); if (c[i].f[k].way > 2) { put_u64(out, c[i].f[k].of); put_u64(out, c[i].f[k].round); } }
        if (!c[i].step) put_u64(out, (uint64_t)c[i].rows);
        if (c[i].rows) { put_u64(out, (uint64_t)c[i].table); put_u64(out, (uint64_t)c[i].by); put_u64(out, c[i].to); put_u64(out, c[i].from); }
    }
}
// Records that say how long they are, of things that follow each other, and a table of these, as in programs that say how to unwind; or rows.
static void records(uint8_t *t, int64_t n) {
    const int big = below(2);
    int64_t p = 4 * below(9), thing = below(1 << 24);
    if (below(3)) {
        const int step = (int[]){8, 12, 16, 24}[below(4)], apart = 1 << below(5);
        uint32_t end = rnd();
        for (; p + step <= n; p += step) {
            const uint32_t size = 1 + (uint32_t)below(1 + below(900)), at = (end + (uint32_t)apart - 1) & ~((uint32_t)apart - 1);
            for (int k = 0; k + 4 <= step; k += 4) lk_put(t + p + k, k == 0 ? at : k == 4 ? (step & 8 ? at + size : size) : (uint32_t)below(9) * 16, big);
            end = at + size;
        }
        return;
    }
    const int64_t all = n * 7 / 10, from = p; int64_t rows = (all + 7) & ~7ll;
    for (; p + 80 <= all;) {
        const uint32_t L = 12 + 4 * (uint32_t)below(1 + below(12)), size = 16 + 16 * (uint32_t)below(40);
        lk_put(t + p, L, big); lk_put(t + p + 4, (uint32_t)(p + 4 - from), big); lk_put(t + p + 8, (uint32_t)(thing - (p + 8)), big); lk_put(t + p + 12, size, big);
        for (uint32_t k = 12; k < L; k++) t[p + 4 + k] = (uint8_t)(k % 5);
        if (rows + 8 <= n && below(40)) { lk_put(t + rows, (uint32_t)thing - 12345, big); lk_put(t + rows + 4, (uint32_t)p - 777, big); rows += 8; }
        thing += size; p += 4 + L;
    }
}
// Path 20: the chains that lk_find() finds, whose fields may then follow in any way that can be undone; wrong: in any way at all, and across each other.
static int link_it(uint8_t *t, int64_t n, Buf *out, int wrong) {
    static LkChain c[LK_CHAINS];
    int chains = n >= 1024 ? lk_find(t, n, c) : 0;
    if (!chains) {                                              // rows need no signs of being some
        if (n < 40) return 0;
        memset(c, 0, sizeof *c); chains = 1; c[0].step = 4 * (1 + below(6)); c[0].big = below(2); c[0].at = below(n - 32); c[0].count = 1 + below((n - c[0].at) / c[0].step);
        if (c[0].count > n / 8 + 1) c[0].count = n / 8 + 1;
        for (int k = 0; k < lk_fields(&c[0]); k++) c[0].f[k] = (LkField){0};
        c[0].f[0].way = 1;
    } else
    for (int i = 0; i < chains; i++) {
        if (c[i].rows && below(5)) continue;
        if (below(2)) for (int k = 0; k < lk_fields(&c[i]); k++) {
            c[i].f[k] = (LkField){(uint8_t)below(LK_WAYS), 0, 0};
            if (c[i].f[k].way > 2) { c[i].f[k].of = (uint8_t)below(lk_fields(&c[i])); c[i].f[k].round = (uint8_t)below(LK_ROUNDS); }
        }
        for (int k = 0; k < lk_fields(&c[i]) && !wrong; k++) if (c[i].f[k].way == 6 && c[i].f[c[i].f[k].of].way == 6) c[i].f[k].way = 7;    // and not both of two fields from the other
    }
    if (wrong) {
        int64_t rows = 0, count = 0;
        for (int i = 0; i < chains; i++) { rows += c[i].rows; count += c[i].count; }
        for (int i = 0; i < chains; i++) {
            if (!below(3)) c[i].at += 4 * (below(9) - 4);
            if (!below(3) && !c[i].step && !c[i].rows && n / 8 > rows) { c[i].rows = 1 + below(n / 8 - rows); c[i].table = below(n - 8 * c[i].rows + 1); c[i].by = below(3); c[i].to = rnd(); c[i].from = rnd(); rows += c[i].rows; }
            if (!below(4)) { const int64_t was = c[i].count; c[i].count = 1 + below(was + 3); count += c[i].count - was; }
            if (c[i].at < 0) c[i].at = 0;
        }
        if (below(2) && chains < LK_CHAINS) { c[chains] = c[below(chains)]; c[chains].rows = 0; c[chains].at += 4 * below(4); chains++; }
    } else {
        for (int i = 0; i < chains; i++) if (c[i].rows) lk_table(t, &c[i], 0);
        for (int i = 0; i < chains; i++) lk_chain(t, &c[i], 0);
    }
    put_chains(c, chains, out);
    return 1;
}
