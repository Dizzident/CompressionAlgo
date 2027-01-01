// Made-up pictures of cosines for path 24, as engine/cosines and engine/inside are tested with. Needs chance.h.
static int g_odd;                                        // every so many numbers of the notes are changed, or 0
static void note(Buf *b, uint64_t v) {
    if (g_odd && !below(g_odd)) {
        const int way = below(6), up = below(33);        // one random number for each statement, as C doesn't say which operand comes first
        v = way == 0 ? v + 1 : way == 1 ? v - 1 : way == 2 ? 0 : way == 3 ? (uint64_t)below(200) : way == 4 ? v * 2 : (uint64_t)rnd() << up;
    }
    put_u64(b, v);
}
// A random table with codes for these symbols, and maybe others that it may have: 1 for sizes, 2 for runs, 4 for runs of blocks too.
static void a_table(Buf *b, const uint8_t used[256], int want) {
    int sym[256], n = 0, len[257] = {0}, leaves = 1;
    for (int s = 0; s < 256; s++) {
        const int may = want == 1 ? s <= 11 : want == 2 ? (s & 15) <= 10 && ((s & 15) || !s || s == 0xf0) : (s & 15) <= 10;
        const int is = used[s] || (want == 2 && !s) || (may && !below(want == 1 ? 3 : 6));
        if (is && (n < 12 || want > 1)) sym[n++] = s;
    }
    if (!n) sym[n++] = 0;
    for (int i = n - 1; i > 0; i--) { const int j = below(i + 1), t = sym[i]; sym[i] = sym[j]; sym[j] = t; }
    while (leaves < n + 1) { const int i = below(leaves), j = below(leaves), k = len[i] < len[j] || below(4) ? i : j; if (len[k] < 16) { len[k]++; len[leaves++] = len[k]; } }
    uint8_t count[16] = {0};
    int longest = 0;
    for (int i = 1; i < leaves; i++) if (len[i] > len[longest]) longest = i;
    for (int i = 0; i < leaves; i++) if (i != longest) count[len[i] - 1]++;
    put(b, count, 16);
    for (int i = 0; i < n; i++) { const uint8_t s = (uint8_t)sym[i]; put(b, &s, 1); }
}
static void junk(Buf *b, int n) { for (int i = 0; i < n; i++) { const uint8_t c = (uint8_t)(below(3) ? 32 + below(90) : below(256)); put(b, &c, 1); } }
// The numbers of a picture, whose blocks are somewhat like those before them.
static int16_t *wave_numbers(const CsNotes *c) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    const int64_t all = c->groups * o->n;
    int16_t *const x = calloc((size_t)all, 128);
    const int loud = 1 + below(below(8) ? 60 : 1000), rare = 1 + below(12), like = below(4), far = 1 + below(below(5) ? 30 : 1000), quiet = below(3) ? 0 : below(100), reach = 1 + below(63), hot = below(12) ? 0 : 1 + below(300), again = below(2) ? 0 : below(100);
    for (int64_t i = 0; i < all; i++) {
        int16_t *const y = x + 64 * i;
        if (i >= o->n && below(100) < again) { const int64_t back = below(3) ? o->n * (1 + below(4)) : below(2) ? o->n * c->across : 1 + below(i); memcpy(y, x + 64 * (i - (back > i ? i : back)), 128); continue; }
        const int64_t before = i - (below(2) ? o->n : o->n * c->across);
        if (before >= 0 && below(4) < like) memcpy(y, x + 64 * before, 128);
        const int dc = (before >= 0 ? x[64 * before] : 0) + below(2 * far) - far;
        y[0] = (int16_t)(dc < -1000 ? -1000 : dc > 1000 ? 1000 : dc);
        if (below(100) < quiet) { memset(y + 1, 0, 126); continue; }
        for (int z = 1; z <= reach; z++) if (!below(rare + z / 4)) { const int most = 1 + loud / (1 + z), v = below(2 * most + 1) - most; y[CS_ORDER[z]] = (int16_t)(v > 1023 ? 1023 : v < -1023 ? -1023 : v); }
        if (hot && !below(hot)) { const int z = below(64), far = 1024 + below(1000); y[z] = (int16_t)(below(2) ? far : -far); }       // some can't be written
    }
    return x;
}
static void bands_of(Buf *notes, const CsNotes *c, int bands, int way, int16_t *x, const uint8_t *before) {
    CsBand *const b = calloc((size_t)bands, sizeof *b);
    for (int k = 0; k < bands; k++) {
        cs_band(&b[k], c, bands, k, way, x, before);
        coder_init_enc(&b[k].coder, b[k].c.groups * CS_ORDERS[c->order].n * 1200);
        cs_band_code(&b[k]);
        coder_finish(&b[k].coder);
        cs_band_done(&b[k]);
        note(notes, (uint64_t)b[k].coder.o);
        put(notes, b[k].coder.out, (size_t)b[k].coder.o);
        free(b[k].coder.out);
    }
    free(b);
}
static void used_in(const int16_t *x, const CsNotes *c, uint8_t dc[2][256], uint8_t ac[2][256]) {     // which symbols a picture in one piece needs
    const CsOrder *const o = &CS_ORDERS[c->order];
    int last[4] = {0};
    for (int64_t g = 0; g < c->groups; g++) {
        if (c->every && g && g % c->every == 0) memset(last, 0, sizeof last);
        for (int j = 0; j < o->n; j++, x += 64) {
            const int s = cs_size(abs(x[0] - last[o->color[j]]));
            last[o->color[j]] = x[0];
            if (s < 12) dc[o->table[j]][s] = 1;
            int run = 0;
            for (int z = 1; z < 64; z++) { const int a = abs(x[CS_ORDER[z]]); if (!a) { run++; continue; } if (run > 15) ac[o->table[j]][0xf0] = 1; if (cs_size(a) < 11) ac[o->table[j]][(run & 15) << 4 | cs_size(a)] = 1; run = 0; }
        }
    }
}
// Adds a picture: to `rest` what stays of the data, to `out` the data as it is, and its notes. `n` isn't known yet: numbers up to it are made as if there were no end.
static void a_picture(Buf *rest, Buf *out, Buf *notes) {
    static uint8_t space[1 << 26];
    CsNotes c = {.order = below(CS_KINDS)};
    const CsOrder *const o = &CS_ORDERS[c.order];
    c.across = 2 + below(below(3) ? 12 : 40);
    int64_t down = 1 + below(below(3) ? 8 : 40);
    c.groups = c.across * down;
    const int in_passes = c.order < CS_IN_PASSES ? below(2) : !below(60);
    if (!in_passes && !below(3)) c.groups -= below(c.across);
    if (!below(40)) c.across = 2 + below(2 * c.groups);
    if (c.across > CS_WIDEST) c.across = CS_WIDEST;
    int16_t *const x = wave_numbers(&c);
    // the steps
    int64_t lists[2] = {-1, -1};
    Buf front = {0};
    for (int k = 0; k < 2; k++) if (below(5)) {
        junk(&front, below(6));
        lists[k] = out->n + front.n;
        const int least = 1 + below(12), more = below(5);
        for (int z = 0; z < 64; z++) { const int s = least + more * z / 4 + below(3); const uint8_t b = (uint8_t)(!below(3000) ? 0 : s > 255 ? 255 : s); put(&front, &b, 1); }
    }
    if (!below(12) && lists[0] >= 0) lists[1] = lists[0];
    int64_t tables[4] = {-1, -1, -1, -1};
    uint8_t dc[2][256] = {{0}}, ac[2][256] = {{0}};
    if (!in_passes) {
        c.every = below(3) ? 0 : 1 + below(c.groups); c.spare = below(128);
        used_in(x, &c, dc, ac);
        const int two = cs_two(o) || !below(5);
        if (!two) for (int s = 0; s < 256; s++) { dc[0][s] |= dc[1][s]; ac[0][s] |= ac[1][s]; }
        for (int k = 0; k < (two ? 4 : 2); k++) {
            junk(&front, below(8));
            if (!below(300)) (k & 1 ? ac : dc)[k >> 1][k & 1 ? 1 : 0] = 0;
            tables[k] = out->n + front.n;
            a_table(&front, k & 1 ? ac[k >> 1] : dc[k >> 1], 1 << (k & 1));
        }
    }
    junk(&front, below(20));
    put(rest, front.p, (size_t)front.n); put(out, front.p, (size_t)front.n); free(front.p);
    c.at = out->n;
    for (int k = 0; k < 4; k++) c.back[k] = tables[k] < 0 ? 0 : c.at - tables[k];
    for (int k = 0; k < 2; k++) c.back[4 + k] = lists[k] < 0 ? 0 : c.at - lists[k];
    int64_t gaps[CS_PASSES] = {0};
    int made = 0;
    if (in_passes) {
        // First numbers in one pass or by color, then the others in any parts, each maybe without some lower bits that come later.
        int low[4][2] = {{0}};
        #define PASS(k, f, t, m) do { if (c.passes < CS_PASSES) c.pass[c.passes++] = (CsPass){.color = k, .from = f, .to = t, .more = m}; } while (0)
        const int by_color = !below(3) && o->colors > 1, bits = below(3);
        for (int k = by_color ? 0 : 3; k < (by_color ? o->colors : 4); k++) PASS(k, 0, 0, 0);
        for (int k = 0; k < o->colors; k++) low[k][1] = below(4);
        for (int k = o->colors - 1; k >= 0; k--) for (int f = 1; f < 64;) { const int t = below(2) ? 63 : f + below(64 - f); PASS(k, f, t, 0); f = t + 1; if (!below(9)) break; }
        for (int b = 0; b < 4; b++) {
            if (b < bits) for (int k = by_color ? 0 : 3; k < (by_color ? o->colors : 4); k++) PASS(k, 0, 0, 1);
            for (int k = 0; k < o->colors; k++) if (b < low[k][1]) PASS(k, 1, 63, 1);
        }
        if (!below(20)) { CsPass *const p = &c.pass[below(c.passes)]; p->to = p->from ? p->from + below(64 - p->from) : 0; }
        c.cut[0] = below(o->wide); c.cut[1] = below(o->high);
        if (c.groups % c.across) c.across = 2;
        made = c.groups % c.across == 0;
        for (int k = 0; k < c.passes && made; k++) {
            CsPass *const p = &c.pass[k];
            Buf gap = {0};
            junk(&gap, below(10));
            uint8_t all[256];
            for (int s = 0; s < 256; s++) all[s] = p->from ? (s & 15) <= 10 : s <= 11;
            int64_t t[2] = {-1, -1};
            if (p->from || !p->more) {
                t[0] = out->n + gap.n; a_table(&gap, all, p->from ? 4 : 1);
                if (!p->from && below(2)) { junk(&gap, below(5)); t[1] = out->n + gap.n; a_table(&gap, all, 1); }
            }
            junk(&gap, below(10));
            if (!k) { put(rest, gap.p, (size_t)gap.n); put(out, gap.p, (size_t)gap.n); c.at += gap.n; for (int j = 4; j < 6; j++) if (c.back[j]) c.back[j] += gap.n; }
            else { gaps[k] = gap.n; put(rest, gap.p, (size_t)gap.n); put(out, gap.p, (size_t)gap.n); }
            free(gap.p);
            p->at = out->n;
            for (int j = 0; j < 2; j++) p->back[j] = t[j] < 0 ? 0 : p->at - t[j];
            CsTable w[2];
            const int64_t raw = c.order < CS_IN_PASSES && cp_tables(out->p + p->at, p->at, &c, k, w) ? cp_write(space, sizeof space, &c, k, w, x) : -1;
            if (raw <= 0) made = 0;
            else { p->raw = raw; put(out, space, (size_t)raw); }
        }
    } else {
        CsTable t[4];
        CsCodes codes;
        const int64_t raw = cs_codes(out->p + c.at, c.at, &c, t, &codes) ? cs_write(space, sizeof space, &codes, x, c.groups, c.every, c.spare) : -1;
        if (raw > 0) { made = 1; put(out, space, (size_t)raw); }
    }
    if (!made) junk(out, 100 + below(5000));             // it will be refused, unless by chance
    c.raw = out->n - c.at;
    const int64_t rows = cs_down(&c);
    const int bands = 1 + below(below(2) ? 1 : rows < CS_BANDS ? rows : CS_BANDS);
    note(notes, (uint64_t)(c.order + CS_KINDS * c.passes)); note(notes, (uint64_t)c.groups); note(notes, (uint64_t)c.across);
    if (c.passes) {
        note(notes, (uint64_t)(c.cut[0] * 2 + c.cut[1]));
        for (int k = 0; k < c.passes; k++) {
            const CsPass *const p = &c.pass[k];
            note(notes, (uint64_t)gaps[k]); note(notes, (uint64_t)(p->from * 64 + p->to)); note(notes, (uint64_t)(p->color * 2 + p->more));
            note(notes, (uint64_t)p->back[0]); note(notes, (uint64_t)p->back[1]);
        }
    } else {
        note(notes, (uint64_t)c.every); note(notes, (uint64_t)c.spare);
        for (int k = 0; k < 4; k++) note(notes, (uint64_t)c.back[k]);
    }
    for (int k = 4; k < 6; k++) note(notes, (uint64_t)c.back[k]);
    const int way = below(4);
    note(notes, (uint64_t)(4 * bands + way));
    if (c.back[4] && memchr(out->p + c.at - c.back[4], 0, 64)) c.back[4] = 0;
    if (c.back[5] && memchr(out->p + c.at - c.back[5], 0, 64)) c.back[5] = 0;
    bands_of(notes, &c, bands, way, x, out->p + c.at);
    free(x);
}
// Data with one or more pictures: what is left without them, and the notes that say what they were. Returns how many bytes it has, and gives them if `all` isn't NULL.
static int64_t waved(Buf *rest, Buf *notes, Buf *all) {
    Buf out = {0}, each = {0};
    const int many = below(4) ? 1 : 1 + below(4);
    int64_t at = 0, from[8], raw[8];
    for (int k = 0; k < many; k++) {
        if (k && !below(3)) {                            // one that was there before
            const int same = 1 + below(k);
            const int64_t was = rest->n;
            junk(rest, below(30));
            put(&out, rest->p + was, (size_t)(rest->n - was));
            note(&each, (uint64_t)(out.n - at)); note(&each, (uint64_t)same);
            from[k] = from[k - same]; raw[k] = raw[k - same];
            uint8_t *const copy = malloc((size_t)raw[k] + 1);
            memcpy(copy, out.p + from[k], (size_t)raw[k]);
            put(&out, copy, (size_t)raw[k]);
            free(copy);
            at = out.n;
            continue;
        }
        Buf one = {0};
        const int64_t out_was = out.n, rest_was = rest->n;
        a_picture(rest, &out, &one);
        // How much of the rest stands before it: with passes, some of it stands between them.
        Rd r = {one.p, one.n, 0};
        const int64_t kind = (int64_t)get_u64(&r);
        int64_t gap = rest->n - rest_was;
        if (kind / CS_KINDS && kind / CS_KINDS <= CS_PASSES) {
            get_u64(&r); get_u64(&r); get_u64(&r);
            int64_t between = 0;
            for (int j = 0; j < kind / CS_KINDS; j++) { between += (int64_t)get_u64(&r); for (int i = 0; i < 4; i++) get_u64(&r); }
            gap -= between;
        }
        if (gap < 0) gap = 0;
        note(&each, (uint64_t)gap); note(&each, 0);
        put(&each, one.p, (size_t)one.n);
        free(one.p);
        from[k] = out_was + gap; raw[k] = out.n - from[k];
        at = out.n;
    }
    note(notes, (uint64_t)many);
    put(notes, each.p, (size_t)each.n); free(each.p);
    const int64_t was = rest->n;
    junk(rest, below(200));
    put(&out, rest->p + was, (size_t)(rest->n - was));
    const int64_t n = out.n;
    if (all) *all = out; else free(out.p);
    return n;
}
