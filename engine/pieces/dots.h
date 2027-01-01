// Made-up text with pictures of black and white points in it, and what prototype/fast makes of it. For pages_trial and inside_trial, behind fast.c and chance.h.
static void dot_text(Buf *b, const char *s) { put(b, s, strlen(s)); }
static void dot_number(Buf *b, int v) {
    char s[32];
    snprintf(s, sizeof s, below(30) ? "%d" : "%0*d", below(30) ? v : 1 + below(9), v);
    dot_text(b, s);
}
// Words, among them perhaps the width and the height, and other numbers.
static void dot_words(Buf *b, int w, int h, const char *mark) {
    static const char *const some[] = {" /W ", " /H ", " ", "\n", " x ", " q\n", "<< /Length ", "\xc3\xa9", " 0 0 ", ",", " 1.5 ", " 65535 ", " 65536 ", " 123456 ", " 9999999 ", " 000012 ", "a", "-"};
    const int way = below(6);
    if (way == 5) return;
    for (int i = below(8); i > 0; i--) { if (below(3)) dot_text(b, some[below(sizeof some / sizeof *some)]); else { dot_text(b, " "); dot_number(b, below(70000)); } }
    if (way) {
        const int turned = below(2);
        dot_text(b, " "); dot_number(b, turned ? h : w); dot_text(b, " "); dot_number(b, turned ? w : h);
        for (int i = below(3) ? 0 : below(20); i > 0; i--) { dot_text(b, " "); dot_number(b, 1 + below(300)); }
    }
    if (below(3)) dot_text(b, mark);
}
// Rows of points, each like the one above but for a few.
static uint8_t *dot_rows(int w, int h) {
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
static void dot_picture(Buf *b, PtPicture *p) {
    uint8_t *const d = dot_rows(p->w, p->h);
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
static PtList dotted(Buf *b) {
    PtList l = {0};
    static const char *const marks[] = {"\nstream\n", " ID ", "BI /IM true ID ", "\r\n", "12345678"};
    const char *const mark = marks[below(5)];
    const int count = 1 + (below(4) ? below(12) : below(3) ? 0 : below(300)), large = !below(60), kind = below(6);
    int w = 1 + below(200), h = 1 + below(60);
    if (!below(4)) dot_text(b, marks[below(5)]);
    for (int k = 0; k < count; k++) {
        if (below(3)) { w = 1 + below(below(5) ? 200 : below(20) ? 3000 : 65535); if (!below(3)) w = (w + 7) & ~7; if (w > 65535) w = 65535; h = 1 + below(w > 3000 ? 9 : 60); }
        if (large && k < 6) { w = 8 * (1000 + below(3000)); h = 300 + below(900); }
        dot_words(b, w, h, mark);
        if (!below(3) && k) for (int i = below(3); i > 0; i--) { dot_text(b, mark); dot_text(b, "more"); }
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
            dot_picture(b, &x);
        }
        if (x.raw) pt_add(&l, x, b->p);
    }
    dot_words(b, w, h, mark);
    return l;
}
// The rest of the data, and what points_encode writes behind it.
static void dot_notes(const uint8_t *in, int64_t n, const PtList l, Buf *rest, Buf *notes) {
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
