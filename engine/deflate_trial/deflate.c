// The C side of the trial of the crates that path 7 is made of: made-up cases, and what prototype/fast/undeflate.h gives for them. See compare.py.
#define main fast_main
#include "fast.c"
#undef main
#include "chance.h"
static void w4(Buf *b, uint32_t v) { put(b, &v, 4); }
static uint32_t r4(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static void case_(Buf *all, int kind, const Buf *b) { const uint8_t k = (uint8_t)kind; put(all, &k, 1); w4(all, (uint32_t)b->n); put(all, b->p, (size_t)b->n); }

// Counts of symbols: a few or many, all alike or so uneven that the tree gets deeper than it may.
static void make_huffman(Buf *all) {
    Buf b = {0};
    const int small = below(3) == 0, n = small ? 19 : below(4) ? 286 : 30, way = below(6);
    const uint8_t most = small ? 7 : 15;
    put(&b, &most, 1);
    w4(&b, (uint32_t)n);
    uint32_t x = 1, y = 1;
    int left = below(3) ? 1 + below(n) : 1 + below(40);
    for (int i = 0; i < n; i++) {
        uint32_t c = 0;
        if (way == 0) c = (uint32_t)below(3);
        else if (way == 1) c = below(4) ? 0 : (uint32_t)below(1 << below(24));
        else if (way == 2 && left > 0 && below(3)) { c = x; const uint32_t z = x + y; if (z < 1u << 26) { y = x; x = z; } left--; }     // Fibonacci's: the deepest tree
        else if (way == 3) c = (uint32_t)below(1 + below(1000));
        else if (way == 4 && left > 0 && below(4)) { c = x; if (x < 1u << 25 && below(3)) x *= 2; left--; }
        else if (way == 5) c = below(40) == 0;
        w4(&b, c);
    }
    case_(all, 1, &b);
    free(b.p);
}
// The lengths of some codes, proper or not.
static void make_lengths(Buf *all) {
    Buf b = {0};
    const int n = 1 + below(320), way = below(3);
    uint8_t l = 0;
    for (int i = 0; i < n; i++) {
        if (way == 0 || below(way == 1 ? 6 : 60) == 0) l = below(3) ? (uint8_t)below(16) : 0;
        put(&b, &l, 1);
    }
    case_(all, 2, &b);
    free(b.p);
}
// A text whose strings come back after any distance, near ones and those just at the edge of what a packer may reach.
static void make_text(uint8_t *t, int64_t n) {
    const int few = 1 + below(below(2) ? 4 : 200), base = below(256);
    for (int64_t p = 0; p < n;) {
        const int way = below(10);
        int64_t l = 1 + below(way < 6 ? 40 : 600);
        if (l > n - p) l = n - p;
        if (way < 5 && p > 0) {
            static const int edge[] = {32768, 32769, 32767, 32506, 32505, 32507, 65536, 4096, 4097, 1, 2, 3, 16384};
            const int64_t reach = p < 70000 ? p : 70000;
            int64_t d = below(3) == 0 ? edge[below(13)] + below(3) - 1 : below(2) ? 1 + below(reach) : 1 + below(1 + below(300));
            if (d < 1) d = 1;
            if (d > p) d = p;
            for (int64_t i = 0; i < l; i++) t[p + i] = t[p + i - d];
        } else if (way == 9) memset(t + p, below(256), (size_t)l);
        else for (int64_t i = 0; i < l; i++) t[p + i] = (uint8_t)(base + below(few));
        p += l;
    }
}
// What a decoder asks of a packer's habit while it goes through a stream: blocks, stored stretches, and tokens that are the ones foretold or others.
static void make_habit(Buf *all) {
    Buf b = {0};
    const int mode = 1 + below(13), how = mode < 10 ? below(4) ? 0 : below(3) : 0;
    const int64_t n = 1 + (below(4) ? below(3000) : below(200000));
    uint8_t *t = malloc((size_t)n);
    make_text(t, n);
    put(&b, &(uint8_t){(uint8_t)mode}, 1); put(&b, &(uint8_t){(uint8_t)how}, 1);
    w4(&b, 1 + (uint32_t)(below(2) ? below(300) : below(100000)));       // how far a block is looked at
    w4(&b, (uint32_t)n); put(&b, t, (size_t)n);
    const int wrong = below(3) ? 1 + below(200) : 1000000;
    for (int64_t k = 0; k < 2 * n + 2; k++) {
        uint8_t op = 0;
        if (below(wrong) == 0) op = (uint8_t)(1 + below(3));
        if (below(4000) == 0) op = 4;
        if (below(1 + (int)(n / 4)) == 0) op = 5;
        put(&b, &op, 1);
        if (op == 2 || op == 3) put(&b, &(uint8_t){(uint8_t)(below(4) ? below(12) : below(256))}, 1);
        if (op == 3) w4(&b, (uint32_t)below(32768));
        if (op == 4) w4(&b, (uint32_t)(below(3) ? below(50) : below(65536)));
        if (op == 5) {
            const int way = below(4);
            for (int i = 0; i < 320; i++) put(&b, &(uint8_t){(uint8_t)(way == 0 ? below(16) : way == 1 ? 1 + below(3) : way == 2 ? below(8) ? 0 : 1 + below(15) : i < 256 ? 8 : 5)}, 1);
        }
    }
    case_(all, 3, &b);
    free(b.p); free(t);
}
static void habit(const uint8_t *p, int64_t size, Buf *out) {
    const int mode = p[0], opt = mode >= 10;
    const int64_t span = r4(p + 2), n = r4(p + 6);
    uint8_t *t = malloc((size_t)n);
    memcpy(t, p + 10, (size_t)n);
    DfPred *P = calloc(1, sizeof *P);
    df_start(P, t, n, mode);
    P->how = p[1];
    DfBlk k = {.nl = 286, .nd = 30};
    memset(k.len, 8, sizeof k.len);
    int64_t seen = 0;
    for (int64_t i = 10 + n; i < size && P->p < n;) {
        const int op = p[i++];
        if (op == 4) {
            int64_t l = r4(p + i);
            i += 4;
            if (opt && P->p < seen) continue;            // the parse of least cost goes to the end of a block, and only then something else can come
            if (l > n - P->p) l = n - P->p;
            df_skip(P, l);
            seen = P->p;
            continue;
        }
        if (op == 5) { memcpy(k.len, p + i, 286); memcpy(k.len + 286, p + i + 286, 30); i += 320; continue; }
        if (opt && P->p >= seen) { seen = n - P->p < span ? n : P->p + span; df_block(P, &k, seen); }
        const uint32_t e = df_next(P);
        const int64_t left = n - P->p;
        uint32_t tok = t[P->p];
        w4(out, e);
        if (op == 0 && (e >> 16) <= 258 && (e >> 16) <= left && (e & 0xffff) < DF_WIN) tok = e;
        if (op == 2 || op == 3) {
            int l = p[i++] + 3;
            if (l > left) l = (int)left;
            if (l >= 3) {
                const int d = df_near(P, l);
                w4(out, (uint32_t)(d + 1));
                if (op == 3) tok = (uint32_t)l << 16 | r4(p + i);
                else if (d >= 0) tok = (uint32_t)l << 16 | (uint32_t)d;
            }
            if (op == 3) i += 4;
        }
        df_took(P, tok, tok == e);
    }
    w4(out, (uint32_t)P->p);
    if (!opt) { P->sets = NULL; P->link = NULL; }
    df_done(P);
    free(t);
}
// ---- whole streams
static uint8_t *g_streams; static int64_t g_streams_n;      // of zlib's, from compare.py: the length of each in 4 bytes, and then its bytes

// The runs of a header, written another way than zlib would, now and then.
static int odd_runs(const uint8_t *len, int nl, int n, uint16_t *op) {
    int no = 0;
    const int odd = below(3) ? below(30) + 1 : 1000, over = below(2);
    for (int at = 0; at < n;) {
        uint16_t e = df_run_at(len, at, over || at >= nl ? n : nl);
        if (below(odd) == 0) {
            int r = df_run_of(e);
            if ((e & 255) < 16) { }
            else if (below(2)) e = len[at];
            else if ((e & 255) == 16) { r = 3 + below(r - 2); e = (uint16_t)(16 | (r - 3) << 8); }
            else { r = 3 + below(r - 2); e = r < 11 ? (uint16_t)(17 | (r - 3) << 8) : (uint16_t)(18 | (r - 11) << 8); }
        }
        op[no++] = e;
        at += df_run_of(e);
    }
    return no;
}
static void bump(uint32_t *c, int n) { if (below(3) == 0) for (int i = 0; i < n; i++) if (c[i] || below(9) == 0) c[i] = 1 + (uint32_t)below(1 << below(12)); }
static void odd_header(DfBits *w, const DfBlk *k) {
    uint16_t op[640], code[19];
    uint32_t cnt[19] = {0};
    uint8_t cl[19];
    int no;
    if (below(2)) { no = df_runs(k->len, k->nl, op); no += df_runs(k->len + k->nl, k->nd, op + no); }
    else no = odd_runs(k->len, k->nl, k->nl + k->nd, op);
    for (int i = 0; i < no; i++) cnt[op[i] & 255]++;
    bump(cnt, 19);
    df_huffman(cnt, 19, 7, cl);
    int hc = 19;
    while (hc > 4 && !cl[DF_ORDER[hc - 1]]) hc--;
    if (below(4) == 0) hc += below(20 - hc);
    df_put(w, (uint32_t)(k->nl - 257), 5); df_put(w, (uint32_t)(k->nd - 1), 5); df_put(w, (uint32_t)(hc - 4), 4);
    for (int i = 0; i < hc; i++) df_put(w, cl[DF_ORDER[i]], 3);
    df_codes(cl, 19, code);
    for (int i = 0; i < no; i++) { const int y = op[i] & 255, x = y == 16 ? 2 : y == 17 ? 3 : y == 18 ? 7 : 0; df_put(w, code[y], cl[y]); df_put(w, (uint32_t)(op[i] >> 8), x); }
}
// A stream that a packer could have made that does as it likes.
static void odd_stream(Buf *out) {
    const int64_t n = below(3) ? below(4000) : below(8) ? below(80000) : 200000 + below(500000);
    uint8_t *t = malloc((size_t)n + 1);
    make_text(t, n);
    DfPred *P = calloc(1, sizeof *P);
    df_start(P, t, n, 1 + below(9));
    P->how = below(4) ? 0 : below(3);
    DfBits w = {malloc((size_t)(3 * n + 100000)), 0, 0, 0, 3 * n + 100000};
    uint32_t *tok = malloc((size_t)(n + 1) * 4);
    const int wrong = 1 + below(below(2) ? 1000 : 20), empty = below(20) == 0;
    for (;;) {
        DfBlk k = {.nl = 288, .nd = 32};
        const int type = below(9) == 0 ? 0 : 1 + (below(5) > 0);
        if (type == 0) {
            int64_t l = below(3) ? below(300) : below(65536);
            if (l > n - P->p) l = n - P->p;
            const int last = P->p + l == n && below(9);
            df_put(&w, (uint32_t)last, 3); df_flush(&w);
            const uint32_t h = (uint32_t)l | (~(uint32_t)l << 16);
            memcpy(w.out + w.o, &h, 4); memcpy(w.out + w.o + 4, t + P->p, (size_t)l); w.o += 4 + l;
            df_skip(P, l);
            if (last || (P->p == n && below(3))) break;
            continue;
        }
        const int64_t most = below(3) ? DF_FULL : empty ? below(3) : 1 + below(20000);
        int64_t m = 0;
        while (m < most && P->p < n) {
            const uint32_t e = df_next(P);
            uint32_t one = e;
            if (below(wrong) == 0 && P->p > 0) {
                const int64_t reach = P->p < DF_WIN ? P->p : DF_WIN, d = 1 + below(below(2) ? reach : 1 + below(reach));
                const int l = df_same(t + P->p, t + P->p - d, n - P->p < 258 ? (int)(n - P->p) : 258);
                one = l >= 3 && below(3) ? (uint32_t)(below(3) ? l : 3 + below(l - 2)) << 16 | (uint32_t)(d - 1) : t[P->p];
            }
            tok[m++] = one;
            df_took(P, one, one == e);
        }
        const int last = P->p == n && below(9);
        df_put(&w, (uint32_t)(last | type << 1), 3);
        if (type == 1) df_fixed(k.len);
        else {
            uint32_t cl[286], cd[30];
            uint8_t ld[30];
            df_count(tok, m, cl, cd);
            bump(cl, 286); bump(cd, 30);
            k.nl = (int16_t)df_huffman(cl, 286, 15, k.len); k.nd = (int16_t)df_huffman(cd, 30, 15, ld);
            if (k.nl < 257) k.nl = 257;
            if (below(6) == 0) k.nl += below(287 - k.nl);
            if (below(6) == 0) k.nd += below(31 - k.nd);
            memcpy(k.len + k.nl, ld, (size_t)k.nd);
            odd_header(&w, &k);
        }
        df_send(&w, &k, tok, m, 1);
        if (last || (P->p == n && below(3))) break;
    }
    if (w.fill & 7 && below(4) == 0) df_put(&w, (uint32_t)below(1 << (-w.fill & 7)), -w.fill & 7);
    df_flush(&w);
    if (w.o > 60 && below(12) == 0) w.o = 48 + below(w.o - 48);
    put(out, w.out, (size_t)w.o);
    P->sets = NULL; P->link = NULL;
    df_done(P); free(t); free(w.out); free(tok);
}
static void zlibs_stream(Buf *out) {
    int64_t i = 0, many = 0;
    for (; i < g_streams_n; i += 4 + r4(g_streams + i)) many++;
    if (!many) return;
    int64_t k = below(many);
    for (i = 0; k--; i += 4 + r4(g_streams + i)) { }
    put(out, g_streams + i + 4, r4(g_streams + i));
}
static void a_piece(Buf *to, const uint8_t *p, int64_t n) { w4(to, (uint32_t)n); put(to, p, (size_t)n); }
// One to three streams that share their notes, each as mode, strategy, room and text, and then the notes. And the same with something else in them.
static void make_streams(Buf *all) {
    DfPredictor *m = malloc(sizeof *m), *kept = malloc(sizeof *m);
    Coder c;
    df_predictor(m);
    coder_init_enc(&c, 40 << 20);
    Buf b = {0};
    int done = 0;
    for (int k = 1 + below(3); k; k--) {
        Buf in = {0};
        DfStream s = {.text = malloc(1)};                    // else a stream that begins with an empty stored block has memcpy() copy 0 bytes to NULL
        if (below(2)) odd_stream(&in); else zlibs_stream(&in);
        for (int j = 0; j < 32; j++) put(&in, "\0", 1);
        in.n -= 32;
        if (in.n && df_unpack(in.p, in.n, &s, 1 << 28) == 1 && s.nb && s.n) {
            DfPred *P = calloc(1, sizeof *P);
            int mode = 1 + below(13), how = below(3);
            if (below(3)) { const int found = df_choose(P, &s, below(2) ? 6 : below(14)); if (found > 0) mode = found; how = P->how; }
            P->how = how;
            const Coder was = c;
            *kept = *m;
            df_start(P, s.text, s.n, mode);
            if (df_code_stream(m, &c, P, &s, in.p, in.n, NULL)) {
                const uint8_t head[2] = {(uint8_t)mode, (uint8_t)P->how};
                put(&b, head, 2);
                w4(&b, (uint32_t)((s.bits + 7) / 8) + (below(3) ? 0 : below(3) ? (uint32_t)below(100) : (uint32_t)-below(1 + (int)((s.bits + 7) / 8))));
                a_piece(&b, s.text, s.n);
                done++;
            } else { coder_back(&c, &was); *m = *kept; }
            if (mode < 10) { free(P->sets); free(P->link); P->sets = NULL; P->link = NULL; }
            df_done(P);
        }
        df_free(&s); free(in.p);
    }
    const int64_t n = coder_finish(&c);
    if (done) {
        const uint8_t count = (uint8_t)done;
        Buf right = {0};
        put(&right, &count, 1); put(&right, b.p, (size_t)b.n);
        const int64_t head = right.n;
        put(&right, c.out, (size_t)n);
        case_(all, 4, &right);
        for (int k = below(5); k; k--) {                     // damaged ones: the notes, the text, the packer or the room
            Buf hurt = {0};
            put(&hurt, right.p, (size_t)right.n);
            const int way = below(8);
            if (way == 0 && n) hurt.n = head + below(n);
            else if (way == 1) hurt.p[1] = (uint8_t)(1 + below(13));
            else if (way == 2) hurt.p[2] = (uint8_t)below(3);
            else if (way == 3 && head > 11) hurt.p[11 + below(head - 11 < 200 ? head - 11 : 200)] ^= (uint8_t)(1 << below(8));      // of the first text, not of what comes behind it
            else if (n) for (int j = 1 + below(3); j; j--) hurt.p[head + below(below(2) ? n : n < 40 ? n : 40)] ^= (uint8_t)(1 << below(8));
            if (way != 3 || r4(right.p + 7) >= 200 || done == 1) case_(all, 4, &hurt);
            free(hurt.p);
        }
        free(right.p);
    }
    free(b.p); free(m); free(kept); free(c.out);
}
static void streams(const uint8_t *p, int64_t size, Buf *out) {
    int64_t at = 1;
    DfPredictor *const m = malloc(sizeof *m);
    df_predictor(m);
    const uint8_t *mode[3], *text[3];
    int64_t n[3], room[3];
    const int many = p[0];
    for (int k = 0; k < many; k++) { mode[k] = p + at; room[k] = r4(p + at + 2); n[k] = r4(p + at + 6); text[k] = p + at + 10; at += 10 + n[k]; }
    Coder c;
    coder_init_dec(&c, p + at, size - at);
    const uint8_t no = 0, yes = 1;
    for (int k = 0; k < many; k++) {
        DfPred *P = calloc(1, sizeof *P);
        DfStream s = {0};
        P->how = mode[k][1];
        uint8_t *t = malloc((size_t)n[k] + 1), *to = malloc((size_t)room[k] + 1);
        memcpy(t, text[k], (size_t)n[k]);
        jmp_buf fault;
        if (setjmp(fault)) { g_fault = NULL; out->n = 0; put(out, &no, 1); return; }     // whether it is seen here or at the end doesn't matter
        g_fault = &fault;
        df_start(P, t, n[k], mode[k][0]);
        DfBits w = {to, 0, 0, 0, room[k]};
        must(df_code_stream(m, &c, P, &s, NULL, 0, &w));
        g_fault = NULL;
        put(out, &yes, 1); a_piece(out, to, w.o);
        if (mode[k][0] < 10) { P->sets = NULL; P->link = NULL; }
        df_done(P); free(t); free(to); df_free(&s);
    }
    if (coder_over(&c)) { out->n = 0; put(out, &no, 1); }
    free(m);
}
// LZW: the bits of a symbol, the length of a block, the byte behind, the codes until a fresh start, and the most that it may take. Some symbols are too wide, as in a damaged stream.
static void make_lzw(Buf *all) {
    const int m = 2 + below(7), wide = below(8) == 0;
    const int64_t n = below(3) ? below(3000) : below(60000), every = below(3) ? 0 : below(2) ? 1 + below(5000) : 1 + below(12);
    uint8_t *const t = malloc((size_t)n + 1), head[3] = {(uint8_t)m, (uint8_t)(below(3) ? 255 : 1 + below(255)), (uint8_t)below(2)};
    make_text(t, n);
    for (int64_t i = 0; i < n; i++) if (!wide || below(20)) t[i] &= (uint8_t)((1 << m) - 1);
    LzStream s = {.text = t, .n = n, .every = every, .block = head[1], .spare = head[2]};
    uint8_t *const out = malloc((size_t)(4 * n + 4096));
    const int64_t took = lz_pack(&s, m, out, 4 * n + 4096);
    Buf b = {0};
    put(&b, head, 3);
    w4(&b, (uint32_t)every); w4(&b, 0);
    w4(&b, (uint32_t)(below(3) ? took + below(3) : below(2) ? took - 1 - below(3) : below((int)took + 1)));
    put(&b, t, (size_t)n);
    case_(all, 5, &b);
    free(b.p); free(t); free(out);
}
// The same by a habit and by notes, as they are there or made up: text, bits, block, spare, loose, habit, every, room, and the notes.
static void lzw_case(Buf *all, const LzStream *s, int m, int64_t most) {
    Buf b = {0};
    put(&b, (uint8_t[]){(uint8_t)m, (uint8_t)s->block, (uint8_t)s->spare, (uint8_t)s->loose, (uint8_t)s->habit}, 5);
    put(&b, &s->every, 8);
    w4(&b, (uint32_t)most); w4(&b, (uint32_t)s->notes);
    for (int64_t i = 0; i < s->notes; i++) { w4(&b, s->note[i].gap); w4(&b, (uint32_t)s->note[i].what | (uint32_t)s->note[i].code << 16); }
    put(&b, s->text, (size_t)s->n);
    case_(all, 9, &b);
    free(b.p);
}
static void make_noted(Buf *all) {
    const int m = 2 + below(7), clear = 1 << m;
    const int64_t n = below(4) ? below(600) : below(40000), room = 8 * n + 65536;
    uint8_t *const t = malloc((size_t)n + 1), *const out = malloc((size_t)room);
    make_text(t, n);
    if (below(2)) for (int64_t i = 0; i < n;) { const uint8_t v = (uint8_t)below(256); for (int k = 1 + below(below(3) ? 40 : 900); k && i < n; k--) t[i++] = v; }
    for (int64_t i = 0; i < n; i++) t[i] &= (uint8_t)(clear - 1);
    LzNote note[64];
    LzStream s = {.text = t, .n = n, .every = below(3) ? 0 : below(2) ? 1 + below(5000) : 1 + below(40), .spare = below(2), .loose = below(2), .habit = below(LZ_HABITS), .noted = 1, .note = note};
    s.block = below(3) ? 255 - s.loose : 1 + below(254);
    s.notes = below(4) ? below(6) : below(64);
    for (int64_t k = 0; k < s.notes; k++) {
        const int way = below(10), what = way < 4 ? LZ_FRESH : way < 7 ? LZ_OTHER : 2 + below(below(3) ? 3 : 200);
        note[k] = (LzNote){(uint32_t)below(below(3) ? 12 : 400), (uint16_t)what, (uint16_t)(what != LZ_OTHER ? 0 : below(3) == 0 ? below(clear) : below(6) ? clear + 2 + below(60) : below(4096))};
    }
    const int64_t all_notes = s.notes;
    int64_t took;
    while ((took = lz_pack(&s, m, out, room)) < 0 && s.notes) s.notes--;         // those before the one that makes no sense
    if (took < 0) { free(t); free(out); return; }
    lzw_case(all, &s, m, below(3) ? took + below(3) : below(2) ? took - 1 - below(3) : below((int)took + 1));
    if (s.notes < all_notes) { s.notes++; lzw_case(all, &s, m, room); s.notes--; }
    LzStream z = {0};
    if (took >= 16) { out[took] = 0; if (lz_unpack(out, took + 1, m, &z, 1 << 26) && z.noted) lzw_case(all, &z, m, took); }          // how the packer would note it
    lz_free(&z); free(t); free(out);
}
// What is noted about some streams, one after the other: how many, how many symbols are left for each, the room for the notes, and the notes.
static void make_said(Buf *all) {
    const int count = 1 + below(5);
    DfPredictor *const m = malloc(sizeof *m);
    df_predictor(m);
    Coder c = {0};
    coder_init_enc(&c, 1 << 16);
    int64_t largest = 0, most = 0;
    for (int k = 0; k < count; k++) {
        LzNote note[40];
        LzStream s = {.n = below(3) ? below(3000) : below(1 << 26), .every = below(3) ? 0 : below(5000), .block = 1 + below(254), .spare = below(2), .noted = below(4) > 0, .loose = below(2), .habit = below(LZ_HABITS), .note = note, .notes = below(3) ? below(6) : below(40)};
        if (below(12) && s.notes > lz_most_notes(s.n)) s.notes = lz_most_notes(s.n);
        for (int64_t i = 0; i < s.notes; i++) {
            const int way = below(6), what = way < 2 ? 0 : way < 4 ? 1 : 2 + below(below(3) ? 9 : below(40) ? 4095 : 5000);
            note[i] = (LzNote){(uint32_t)(below(3) ? below(50) : below(1 << 30) * 4u), (uint16_t)what, (uint16_t)(what != 1 ? 0 : below(60) ? below(4096) : below(5000))};
        }
        open_lzw(m, &c, &s, 0);
        if (s.n > largest) largest = s.n;
        if (s.noted && s.notes + 1 > most) most = s.notes + 1;
    }
    const int64_t size = coder_finish(&c);
    Buf b = {0};
    w4(&b, (uint32_t)count); w4(&b, (uint32_t)(below(8) ? largest : below((int)largest + 1))); w4(&b, (uint32_t)(below(8) ? 8 * most : below((int)(8 * most) + 1)));
    put(&b, c.out, (size_t)size);
    case_(all, 10, &b);
    for (int k = below(3); k && size; k--) { b.p[12 + below((int)size)] ^= (uint8_t)(1 << below(8)); case_(all, 10, &b); }
    free(b.p); free(c.out); free(m);
}
static void said(const uint8_t *p, int64_t size, Buf *out) {
    const int64_t count = r4(p), left = r4(p + 4), room = r4(p + 8);
    DfPredictor *const m = malloc(sizeof *m);
    df_predictor(m);
    Coder c = {0};
    coder_init_dec(&c, p + 12, size - 12);
    for (int64_t k = 0; k < count; k++) {
        LzStream s = {0};
        jmp_buf fault;
        const uint8_t no = 0, yes = 1;
        if (setjmp(fault)) { g_fault = NULL; put(out, &no, 1); free(m); return; }
        g_fault = &fault;
        g_held = 0; g_hold_most = room;
        open_lzw(m, &c, &s, left);
        g_fault = NULL;
        put(out, &yes, 1);
        put(out, &s.n, 8); put(out, &s.every, 8); w4(out, (uint32_t)s.block); put(out, (uint8_t[]){(uint8_t)s.spare, (uint8_t)s.noted, (uint8_t)s.loose, (uint8_t)s.habit}, 4); w4(out, (uint32_t)s.notes);
        for (int64_t i = 0; i < s.notes; i++) { w4(out, s.note[i].gap); w4(out, (uint32_t)s.note[i].what | (uint32_t)s.note[i].code << 16); }
        free(s.note);
    }
    free(m);
}
static void make_rows(Buf *all) {
    Buf b = {0};
    const uint8_t way = (uint8_t)below(5);
    const int w = 1 + below(below(2) ? 20 : 3000), pix = 1 + below(8);
    put(&b, &way, 1); w4(&b, (uint32_t)pix); w4(&b, (uint32_t)w);
    for (int i = 0; i < 2 * w; i++) { const uint8_t v = (uint8_t)(below(3) ? 100 + below(9) : below(256)); put(&b, &v, 1); }
    case_(all, 6, &b);
    free(b.p);
}
// In the next version of the C code the caller also says which bytes have to stay. Here none do.
typedef int64_t Walk13(FdNotes *, Coder *, const uint8_t *, int64_t, uint8_t *, int64_t, const FdStream *, int64_t, const FdIndex *, FdRule *, int, FdHole **, int64_t *);
typedef int64_t Walk15(FdNotes *, Coder *, const uint8_t *, int64_t, uint8_t *, int64_t, const FdStream *, int64_t, const FdIndex *, FdRule *, int, const int64_t *, int64_t, FdHole **, int64_t *);
static int64_t walked(FdNotes *m, Coder *c, const uint8_t *in, int64_t have, uint8_t *out, int64_t n, const FdStream *s, int64_t ns, const FdIndex *x, FdRule *rules, int nr, FdHole **holes, int64_t *nh) {
    return _Generic(&fd_walk, Walk13 *: ((Walk13 *)(void *)fd_walk)(m, c, in, have, out, n, s, ns, x, rules, nr, holes, nh), default: ((Walk15 *)(void *)fd_walk)(m, c, in, have, out, n, s, ns, x, rules, nr, NULL, 0, holes, nh));
}
// The bytes between streams, with numbers in them that follow from the streams, behind marks that also stand elsewhere. As it is stored: how many bytes, the room for the holes, the
// rules, what is left of the bytes, and the notes. And the same with something else in it.
static void make_holes(Buf *all) {
    const int ns = 3 + below(below(2) ? 6 : 60), marks = 1 + below(3);
    FdStream *const st = malloc((size_t)ns * sizeof *st);
    for (int k = 0; k < ns; k++) st[k] = (FdStream){(uint32_t)below(1 << 30) * 4 + 1 + (uint32_t)below(3), 48 + below(100000), 60 + below(1 << 20)};
    if (below(3) == 0) st[ns - 1].sum = st[0].sum;
    uint8_t mark[3][4];
    int kind[3][FD_LONGEST], far[3], many[3];
    for (int k = 0; k < 3; k++) {
        for (int j = 0; j < 4; j++) mark[k][j] = (uint8_t)(below(3) ? 80 + below(3) : below(256));
        kind[k][0] = FD_SUM; far[k] = 4 + below(below(2) ? 4 : 37); many[k] = 1 + below(3);
        for (int j = 1; j < 3; j++) kind[k][j] = 2 + below(2);
    }
    Buf d = {0};
    for (int k = 0; k < ns || below(3); k++) {
        for (int j = below(60); j; j--) put(&d, &(uint8_t){(uint8_t)(below(3) ? 80 + below(3) : below(256))}, 1);
        const int m = below(marks), w = below(8) || k >= ns ? k % ns : below(ns);
        put(&d, mark[m], 4);
        if (below(9) == 0) continue;
        for (int j = 4; j < far[m]; j++) put(&d, &(uint8_t){(uint8_t)(below(3) ? 0 : below(256))}, 1);
        for (int j = 0; j < many[m] && below(30); j++) w4(&d, fd_is(&st[w], kind[m][j]));
    }
    FdIndex x;
    FdRule rule[FD_RULES] = {{{0}}};
    fd_index(&x, st, ns);
    int rules = below(4) ? fd_find(d.p, d.n, st, ns, &x, rule) : 0;
    if (!rules) { rules = marks; for (int k = 0; k < rules; k++) { memcpy(rule[k].mark, mark[k], 4); rule[k].at = far[k]; rule[k].n = many[k]; for (int j = 0; j < many[k]; j++) rule[k].kind[j] = (uint8_t)kind[k][j]; } }
    FdNotes m;
    for (size_t i = 0; i < sizeof m / 2; i++) ((uint16_t *)&m)[i] = 32768;
    Coder c = {0};
    coder_init_enc(&c, d.n + 65536);
    uint8_t *const less = malloc((size_t)d.n + 32);
    const int64_t left = walked(&m, &c, d.p, d.n, less, d.n, st, ns, &x, rule, rules, NULL, NULL), size = coder_finish(&c);
    Buf b = {0};
    w4(&b, (uint32_t)d.n); w4(&b, below(6) ? 1 << 30 : (uint32_t)below(24 * ns));
    put(&b, &(uint8_t){(uint8_t)rules}, 1);
    for (int k = 0; k < rules; k++) { put(&b, rule[k].mark, 4); put(&b, &(uint8_t){(uint8_t)rule[k].at}, 1); put(&b, &(uint8_t){(uint8_t)rule[k].n}, 1); put(&b, rule[k].kind, 3); }
    w4(&b, (uint32_t)left); put(&b, less, (size_t)left);
    const int64_t head = b.n;
    put(&b, c.out, (size_t)size);
    case_(all, 8, &b);
    for (int k = below(5); k; k--) {
        Buf hurt = {0};
        put(&hurt, b.p, (size_t)b.n);
        const int way = below(6);
        if (way == 0) hurt.n = head + below((int)size + 1);
        else if (way == 1) { const uint32_t n = r4(b.p) + (uint32_t)below(9) - 4; memcpy(hurt.p, &n, 4); }
        else if (way == 2 && left) hurt.p[head - 1 - below((int)left)] ^= (uint8_t)(1 << below(8));
        else if (way == 3) hurt.p[9 + 9 * below(rules) + below(4)] ^= 1;
        else if (size) hurt.p[head + below((int)size)] ^= (uint8_t)(1 << below(8));
        if ((int32_t)r4(hurt.p) >= 0) case_(all, 8, &hurt);
        free(hurt.p);
    }
    free(st); free(d.p); free(x.slot); free(less); free(b.p); free(c.out);
}
// Which other stream it is, for one expected stream after the other: how many, these, and the notes. Also numbers that are longer than any may be, and damage.
static int64_t place_of(void) { const int64_t most = below(4) ? (int64_t)1 << below(31) : 2147483647; return below(3) ? below((int)most) : most - 1 - below(most < 3 ? (int)most : 3); }
static void make_jumps(Buf *all) {
    const int count = 1 + below(20);
    FdNotes m;
    for (size_t i = 0; i < sizeof m / 2; i++) ((uint16_t *)&m)[i] = 32768;
    Coder c = {0};
    coder_init_enc(&c, 1 << 16);
    Buf b = {0};
    w4(&b, (uint32_t)count);
    for (int k = 0; k < count; k++) {
        const int64_t next = below(6) ? place_of() : 2147483647;
        int64_t w = place_of();
        if (w == next) w = next ? next - 1 : 1;
        w4(&b, (uint32_t)next);
        if (below(40)) fd_jump(&m, &c, next, w); else for (int i = 0; i < 32; i++) code_p(&c, 1, &m.longer[i], 4);
    }
    const int64_t size = coder_finish(&c), head = b.n;
    put(&b, c.out, (size_t)size);
    case_(all, 11, &b);
    for (int k = below(4); k && size; k--) { b.p[head + below((int)size)] ^= (uint8_t)(1 << below(8)); case_(all, 11, &b); }
    free(b.p); free(c.out);
}
static void jumps(const uint8_t *p, int64_t size, Buf *out) {
    const int64_t count = r4(p);
    FdNotes m;
    for (size_t i = 0; i < sizeof m / 2; i++) ((uint16_t *)&m)[i] = 32768;
    Coder c = {0};
    coder_init_dec(&c, p + 4 + 4 * count, size - 4 - 4 * count);
    const uint8_t no = 0, yes = 1;
    jmp_buf fault;
    if (setjmp(fault)) { g_fault = NULL; put(out, &no, 1); return; }
    g_fault = &fault;
    for (int64_t k = 0; k < count; k++) {
        const int64_t w = fd_jump(&m, &c, r4(p + 4 + 4 * k), 0);
        must(w >= 0 && w < 2147483647);
        put(out, &yes, 1); w4(out, (uint32_t)w);
    }
    g_fault = NULL;
}
static void holes(const uint8_t *p, int64_t size, Buf *out) {
    const int64_t n = r4(p), rules = p[8];
    FdRule rule[FD_RULES] = {{{0}}};
    int64_t at = 9;
    for (int k = 0; k < rules; k++, at += 9) { memcpy(rule[k].mark, p + at, 4); rule[k].at = p[at + 4]; rule[k].n = p[at + 5]; memcpy(rule[k].kind, p + at + 6, 3); }
    const int64_t left = r4(p + at);
    uint8_t *const part = malloc((size_t)left + 1), *const all = malloc((size_t)n + 32);
    memcpy(part, p + at + 4, (size_t)left);
    at += 4 + left;
    FdNotes m;
    for (size_t i = 0; i < sizeof m / 2; i++) ((uint16_t *)&m)[i] = 32768;
    Coder c = {0};
    coder_init_dec(&c, p + at, size - at);
    FdHole *hole = NULL;
    int64_t nh = 0;
    g_held = 0; g_hold_most = r4(p + 4);
    const uint8_t no = 0, yes = 1;
    jmp_buf fault;
    if (setjmp(fault)) { g_fault = NULL; put(out, &no, 1); return; }
    g_fault = &fault;
    walked(&m, &c, part, left, all, n, NULL, INT32_MAX, NULL, rule, (int)rules, &hole, &nh);
    g_fault = NULL;
    put(out, &yes, 1); put(out, all, (size_t)n);
    for (int64_t h = 0; h < nh; h++) { w4(out, (uint32_t)hole[h].at); w4(out, (uint32_t)hole[h].stream); w4(out, (uint32_t)hole[h].rule); }
    free(part); free(all); free(hole);
}
static void back(int kind, const uint8_t *p, int64_t size, Buf *out) {
    if (kind == 1) {
        const int most = p[0], n = (int)r4(p + 1);
        uint32_t *c = malloc((size_t)n * 4);
        uint8_t *l = malloc((size_t)n);
        memcpy(c, p + 5, (size_t)n * 4);
        const int used = df_huffman(c, n, most, l);
        put(out, l, (size_t)n); w4(out, (uint32_t)used);
        free(c); free(l);
    } else if (kind == 2) {
        uint16_t op[640], code[320];
        const int k = df_runs(p, (int)size, op);
        for (int i = 0; i < k; i++) { put(out, &(uint8_t){(uint8_t)op[i]}, 1); put(out, &(uint8_t){(uint8_t)(op[i] >> 8)}, 1); }
        df_codes(p, (int)size, code);
        for (int i = 0; i < size; i++) w4(out, code[i]);
    } else if (kind == 3) habit(p, size, out);
    else if (kind == 4) streams(p, size, out);
    else if (kind == 5) {
        LzStream s = {.text = (uint8_t *)p + 15, .n = size - 15, .block = p[1], .spare = p[2]};
        memcpy(&s.every, p + 3, 8);
        const int64_t most = r4(p + 11);
        uint8_t *const to = malloc((size_t)most + 1);
        const int64_t n = lz_pack(&s, p[0], to, most);
        put(out, &(uint8_t){n >= 0}, 1);
        if (n > 0) put(out, to, (size_t)n);
        free(to);
    } else if (kind == 6) {
        const int64_t w = r4(p + 5);
        uint8_t *const to = malloc((size_t)w);
        fl_redo(p + 9, to, p + 9 + w, w, (int)r4(p + 1), p[0]);
        put(out, to, (size_t)w);
        free(to);
    } else if (kind == 7) w4(out, fd_sum(p, size));
    else if (kind == 8) holes(p, size, out);
    else if (kind == 9) {
        const int64_t notes = r4(p + 17), most = r4(p + 13);
        LzStream s = {.text = (uint8_t *)p + 21 + 8 * notes, .n = size - 21 - 8 * notes, .block = p[1], .spare = p[2], .loose = p[3], .habit = p[4], .noted = 1, .notes = notes, .note = malloc((size_t)(notes + 1) * sizeof(LzNote))};
        memcpy(&s.every, p + 5, 8);
        for (int64_t i = 0; i < notes; i++) s.note[i] = (LzNote){r4(p + 21 + 8 * i), (uint16_t)r4(p + 25 + 8 * i), (uint16_t)(r4(p + 25 + 8 * i) >> 16)};
        uint8_t *const to = malloc((size_t)most + 1);
        const int64_t n = lz_pack(&s, p[0], to, most);
        put(out, &(uint8_t){n >= 0}, 1);
        if (n > 0) put(out, to, (size_t)n);
        free(to); free(s.note);
    } else if (kind == 10) said(p, size, out);
    else if (kind == 11) jumps(p, size, out);
}
int main(int argc, char **argv) {
    df_init();
    if (argc == 6 && !strcmp(argv[1], "make")) {        // seed, count, where to, and the streams of zlib
        seed((uint64_t)atoll(argv[2]));
        Buf all = {0};
        FILE *z = fopen(argv[5], "rb");
        fseek(z, 0, SEEK_END); g_streams_n = ftell(z); rewind(z); g_streams = malloc((size_t)g_streams_n + 1);
        if (fread(g_streams, 1, (size_t)g_streams_n, z) != (size_t)g_streams_n) return 3;
        fclose(z);
        for (int k = atoi(argv[3]); k > 0; k--) { const int way = below(40); if (way < 6) make_huffman(&all); else if (way < 12) make_lengths(&all); else if (way < 14) make_habit(&all); else if (way < 20) make_streams(&all); else if (way < 22) make_lzw(&all); else if (way < 23) make_rows(&all); else if (way < 26) make_holes(&all); else if (way < 33) make_noted(&all); else if (way < 36) make_said(&all); else if (way < 39) make_jumps(&all); else { Buf b = {0}; for (int n = below(100); n; n--) put(&b, &(uint8_t){(uint8_t)below(256)}, 1); case_(&all, 7, &b); free(b.p); } }
        FILE *f = fopen(argv[4], "wb"); fwrite(all.p, 1, (size_t)all.n, f); fclose(f);
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "back")) {
        Buf in = {0}, out = {0};
        FILE *f = fopen(argv[2], "rb");
        fseek(f, 0, SEEK_END); in.n = ftell(f); rewind(f); in.p = malloc((size_t)in.n + 1);
        if (fread(in.p, 1, (size_t)in.n, f) != (size_t)in.n) return 3;
        fclose(f);
        for (int64_t i = 0; i < in.n;) {
            const int kind = in.p[i];
            const int64_t size = r4(in.p + i + 1);
            uint8_t *one = malloc((size_t)size + 1);                 // of its own, so that a look beyond it shows
            memcpy(one, in.p + i + 5, (size_t)size);
            Buf b = {0};
            back(kind, one, size, &b);
            w4(&out, (uint32_t)b.n); put(&out, b.p, (size_t)b.n);
            free(b.p); free(one);
            i += 5 + size;
        }
        f = fopen(argv[3], "wb"); fwrite(out.p, 1, (size_t)out.n, f); fclose(f);
        return 0;
    }
    return 2;
}
