// The C side of the trial of engine/differences, engine/words, engine/wraps, engine/decimals and engine/counters: made-up texts whose numbers, words or line breaks are
// written another way by path 9, 11, 13, 21 or 33, and then stored as they are, and decompress_body. WAY=N makes only one kind of them, from 0 on: 9, 11, 21, 13, 33, and what nf_encode
// makes of a text, for engine/counters' other direction. See ../pieces/made_up.h.
#define main fast_main
#include "fast.c"
#undef main
#include "made_up.h"
#include "texts.h"
// The other way of path 33, "path" 98: a text, and what nf_encode makes of it.
static void store(uint8_t *t, int64_t n, Buf *all, Buf *right) {
    static NfState s;
    NfRules w;
    if (below(6)) counting(t, n);
    int good = n && some_rules(t, n, &w), k = 1 + below(4);
    uint8_t *z = malloc((size_t)n + 64);
    for (; good && k >= 0; k--) {                               // the last ones have marks and bytes in the text that don't fit each other, or rules that nobody found
        const int64_t m = nf_encode(&w, &s, t, n, z);
        Buf b = {0};
        put_u64(&b, 98); put_u64(&b, (uint64_t)n); put_rules(&b, &w, 1 + below(n)); put(&b, t, (size_t)n);
        if (all && m > 0) { w4(right, (uint32_t)m); put(right, z, (size_t)m); piece(all, &b, m); all = NULL; }
        else piece(&g_wrong, &b, m > 0 ? m : n + below(3));
        free(b.p);
        for (int j = below(30); j; j--) t[below(n)] = below(3) ? (uint8_t)"0123456789-.\n \x80\xff"[below(16)] : t[below(n)];
        if (!below(3)) { if (below(2)) w.mark = below(256); else w.minus = below(256); }
        if (!below(3)) w.rule[below(w.rules)] = (NfRule){below(2) ? w.rule[below(w.rules)].key : rnd(), (uint8_t)below(NF_OPS)};
        if (!below(6)) w.kind = below(NF_KINDS);
    }
    if (all) { Buf b = {0}; put_u64(&b, PATH_STORE); put(&b, t, (size_t)n); w4(right, (uint32_t)n); put(right, t, (size_t)n); piece(all, &b, n); free(b.p); }
    free(z);
}
static void make(Buf *all, Buf *right, int big) {
    const int size = below(100), way = getenv("WAY") ? atoi(getenv("WAY")) : below(6);
    const int64_t n = big ? (1 << 20) + below(8 << 20) : way == 3 && size < 60 ? 60000 + below(300000) : size < 8 ? below(120000) : size < 50 ? below(20000) : below(1 + below(3000));
    uint8_t *t = malloc((size_t)n + 1);
    data(t, n);
    if (way == 5) { store(t, n, all, right); free(t); return; }
    if (way == 4 && below(6)) counting(t, n);
    Buf b = {0}, in = {0};
    int64_t head;
    if (!(way == 3 ? unwrap(t, n, &b, &in) : way == 1 ? speak(t, n, &b, &in) : way == 0 ? differ(t, n, &b, &in) : way == 4 ? count_up(t, n, &b, &in) : shorten(t, n, &b, &in))) { b.n = 0; free(in.p); in.p = NULL; }
    head = way == 3 ? b.n - 2 * wr_parts(n) : way == 1 ? 2 : way == 0 ? b.n - 32 : b.n;
    if (way == 4 && head) { Rd r = {.p = b.p, .n = b.n}; for (int k = 0; k < 5; k++) get_u64(&r); head = r.i; }
    if (way == 3 && in.p && below(2)) {                          // the other way: what the packer makes of the text
        Buf w = {0};
        put_u64(&w, 99); put_u64(&w, (uint64_t)n); put(&w, b.p + 1, (size_t)b.n - 1);
        w4(right, (uint32_t)in.n); put(right, in.p, (size_t)in.n);
        put(&w, t, (size_t)n);
        if (n && below(2)) for (int k = 1 + below(4); k; k--) {  // and of one that may hold the mark, or has a rule that nobody found
            Buf x = {0};
            WrRule *r = malloc(sizeof *r * wr_parts(n));
            uint8_t *y = malloc((size_t)n), *z = malloc((size_t)n);
            memcpy(y, t, (size_t)n);
            for (int64_t p = 0; p < wr_parts(n); p++) { r[p].form = (uint8_t)below(8); r[p].width = (uint8_t)(below(9) ? rnd() : 0); }
            for (int j = below(30); j; j--) y[below(n)] = (uint8_t)" \n\r\x01\x02\x1f\x00\xa0"[below(8)];
            const int mark = below(32);
            const int64_t m = wr_take(r, mark, y, n, z);
            put_u64(&x, 99); put_u64(&x, (uint64_t)n); put_u64(&x, (uint64_t)mark); put_u64(&x, 0); put(&x, (uint8_t *)r, 2 * (size_t)wr_parts(n)); put(&x, y, (size_t)n);
            piece(&g_wrong, &x, m);
            free(x.p); free(r); free(y); free(z);
        }
        piece(all, &w, in.n);
        free(w.p); free(b.p); free(in.p); free(t);
        return;
    }
    w4(right, (uint32_t)n); put(right, t, (size_t)n);
    if (in.p) { if (way < 3) put_u64(&b, (uint64_t)in.n); put_u64(&b, PATH_STORE); put(&b, in.p, (size_t)in.n); }
    else { head = 0; put_u64(&b, PATH_STORE); put(&b, t, (size_t)n); }
    if (n < 200000 && head) for (int k = 0; k < 4; k++) nudge(&b, head, n);
    if (n && in.p && n < 200000) for (int k = 0; k < 3; k++) {     // and with other marks, codes or digits in it, for "hurt" alone
        Buf w = {0};
        put(&w, b.p, (size_t)b.n);
        const uint8_t one = in.p[below(in.n + (in.n < 1)) * (in.n > 0)];
        if (in.n) for (int j = 1 + below(5); j; j--) w.p[w.n - 1 - below(in.n)] = below(2) ? one : (uint8_t)"0123456789-.\n \x80\xff"[below(16)];
        piece(&g_wrong, &w, n);
        free(w.p);
    }
    if (way == 4 && head && n < 200000) for (int k = 0; k < 4; k++) { // a number that stays without its mark, often the first of a line, where nothing foretells it: with a few lengths, since C gives none
        Rd r = {.p = b.p, .n = b.n};
        get_u64(&r); get_u64(&r);
        const uint8_t mark = (uint8_t)get_u64(&r), *const d = b.p + b.n - in.n;
        const int first = below(4);
        int64_t at = below(in.n), left = in.n;
        while (left && !(d[at] == mark && (!first || !at || d[at - 1] == '\n' || d[at - 1] == '\r'))) { at = at + 1 < in.n ? at + 1 : 0; left--; }
        for (int j = -2; left && j < 4; j++) if (n + j > 0) {
            Buf w = {0};
            put(&w, b.p, (size_t)b.n);
            w.p[b.n - in.n + at] = '0';
            piece(&g_wrong, &w, n + j);
            free(w.p);
        }
    }
    for (int k = below(3) * below(9); k > 0; k--) { const uint8_t c = (uint8_t)rnd(); put(&b, &c, 1); }
    piece(all, &b, n);
    free(b.p); free(in.p); free(t);
}
static void restore(Rd *r, uint8_t *out, int64_t n) {
    const int64_t from = r->i;
    g_held = 0; g_hold_most = INT64_MAX; g_deep = 0;
    const uint64_t other = get_u64(r);
    if (other == 98) {
        const int64_t n_ = get_in(r, 1, LONGEST);
        static NfState s;
        NfRules t;
        t.rules = (int)get_in(r, NF_KINDS, NF_KINDS * NF_RULES + NF_KINDS - 1); t.kind = t.rules % NF_KINDS; t.rules /= NF_KINDS; t.mark = (int)get_in(r, 0, 255); t.minus = (int)get_in(r, 0, 255);
        get_in(r, 1, n_);
        const uint8_t *const by = get_bytes(r, 5 * t.rules);
        for (int k = 0; k < t.rules; k++) { const uint8_t *const b = by + 5 * k; must(b[4] < NF_OPS); t.rule[k] = (NfRule){(uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3], b[4]}; }
        must(r->n - r->i >= n_);
        uint8_t *z = malloc((size_t)n_);
        const int64_t m = nf_encode(&t, &s, get_bytes(r, n_), n_, z);
        must(m == n);
        memcpy(out, z, (size_t)n);
        free(z);
        return;
    }
    if (other != 99) { r->i = from; decompress_body(r, out, n, 0); return; }
    const uint64_t long_ = get_u64(r);
    must(long_ <= LONGEST);
    const int64_t size = (int64_t)long_, parts = wr_parts(size);
    const int mark = (int)(get_u64(r) & 31);
    must(get_u64(r) <= long_);
    must(r->n - r->i >= 2 * parts);
    WrRule *w = malloc(sizeof *w * (size_t)parts + 1);
    memcpy(w, get_bytes(r, 2 * parts), 2 * (size_t)parts);
    for (int64_t k = 0; k < parts; k++) w[k].form &= 7;
    uint8_t *z = malloc((size_t)size + 1);
    must(r->n - r->i >= size);
    const int64_t m = wr_take(w, mark, get_bytes(r, size), size, z);
    must(m == n);
    memcpy(out, z, (size_t)n);
    free(z); free(w);
}
