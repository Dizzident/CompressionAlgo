// Runs of symbols for path 22, by chance: of styles that no packer writes too.
static void any_bytes(Buf *b, int64_t n) { for (; n > 0; n--) { const uint8_t x = (uint8_t)(below(3) ? 32 + below(96) : below(256)); put(b, &x, 1); } }
static void any_style(SpRun *r) {
    memset(r, 0, sizeof *r);
    r->kind = below(5);
    r->between = below(2) ? 0 : below(SP_BETWEEN + 1);
    r->breaks = below(3) ? 1 + below(below(4) ? 3 : SP_BREAK) : 0;
    r->width = 1 + below(below(2) ? 80 : 6);
    for (int k = 0; k < r->between; k++) r->sep[k] = (uint8_t)below(256);
    for (int k = 0; k < r->breaks; k++) r->line[k] = (uint8_t)below(256);
}
// The path's number, how much stands in front of its parts, that, and the parts as they are, each behind its length.
static void spelt_out(const SpRun *runs, const int64_t *gaps, int64_t many, Buf *part, Buf *out) {
    DfPredictor *const m = malloc(sizeof *m);
    Coder c;
    SpRun was = {0};
    df_predictor(m);
    coder_init_enc(&c, many * 512 + 1024);
    for (int64_t k = 0; k < many; k++) { SpRun r = runs[k]; int64_t gap = gaps[k]; sp_note(m, &c, &r, &was, &gap); was = r; }
    const int64_t cn = coder_finish(&c), tail = below(2) ? part[2].n : 0;
    if (tail) { put(&part[0], part[2].p, (size_t)tail); part[2].n = 0; }
    Buf head = {0};
    put_u64(&head, (uint64_t)many); put_u64(&head, (uint64_t)cn); put(&head, c.out, (size_t)cn); put_u64(&head, (uint64_t)tail);
    const uint32_t path = PATH_SPELLED, size = (uint32_t)head.n;
    put(out, &path, 4); put(out, &size, 4); put(out, head.p, size);
    for (int k = 0; k < 3; k++) { const uint32_t len = (uint32_t)part[k].n; put(out, &len, 4); if (len) put(out, part[k].p, len); free(part[k].p); }
    free(head.p); free(c.out); free(m);
}
// Any stretches of the data, as characters of 16 bits.
static void spell_wide(const uint8_t *in, int64_t n, Buf *out) {
    enum { MOST = 40 };
    SpRun runs[MOST];
    int64_t gaps[MOST], done = 0, many = 0;
    Buf part[3] = {{0}};
    uint8_t *const t = malloc((size_t)(2 * n) + 64);
    for (const int want = 1 + below(MOST); many < want && done + 2 <= n;) {
        SpRun *const r = &runs[many];
        const int64_t gap = below(2) ? 0 : below(least(n - done - 1, 50)), room = (n - done - gap) / 2;
        memset(r, 0, sizeof *r);
        r->kind = SP_WIDE + below(2);
        r->first = r->count = 1 + below(below(2) ? least(room, 20) : room);
        gaps[many++] = gap;
        put(&part[0], in + done, (size_t)gap);
        put(&part[2], t, (size_t)sp_narrow(in + done + gap, r->count, r->kind, t));
        done += gap + 2 * r->count;
    }
    put(&part[0], in + done, (size_t)(n - done));
    free(t);
    spelt_out(runs, gaps, many, part, out);
}
// Runs of any style. In front stands how many bytes come out.
static void spell_any(Buf *out) {
    const int64_t many = 1 + below(below(4) ? 6 : 300);
    SpRun *const runs = calloc((size_t)many, sizeof *runs), r;
    int64_t *const gaps = calloc((size_t)many, 8), n = 0;
    Buf part[3] = {{0}};
    pthread_once(&sp_once, sp_tables);
    any_style(&r);
    for (int64_t k = 0; k < many; k++) {
        if (below(3)) any_style(&r);
        r.first = 1 + below(below(2) ? 9 : 200); r.count = r.first;
        if (r.breaks && below(2)) r.first = r.count = r.width;
        if (r.kind < SP_WIDE && r.breaks && below(4)) r.count += below(1 + r.width * (1 + below(6)));
        gaps[k] = below(3) ? below(20) : 0;
        any_bytes(&part[0], gaps[k]);
        if (r.kind >= SP_WIDE) {
            const int64_t from = part[2].n;
            const int odd = !below(4);                       // no UTF-8, or not the shortest
            for (int64_t i = 0; i < r.count; i++) {
                uint8_t c[3], in[2] = {(uint8_t)below(256), (uint8_t)(below(3) ? 0 : below(256))};
                if (odd) { c[0] = (uint8_t)below(256); c[1] = (uint8_t)below(256); c[2] = (uint8_t)below(256); put(&part[2], c, c[0] >= 0xe0 ? 3 : c[0] >= 0x80 ? 2 : 1); }
                else put(&part[2], c, (size_t)sp_narrow(in, 1, SP_WIDE, c));
            }
            (void)from;
        } else for (int64_t i = sp_size(&r); i > 0; i--) { const uint8_t x = (uint8_t)below(256); put(&part[1], &x, 1); }
        n += gaps[k] + sp_length(&r);
        runs[k] = r;
    }
    const int64_t end = below(2) ? below(200) : 0;
    any_bytes(&part[0], end);
    const uint32_t all = (uint32_t)(n + end);
    put(out, &all, 4);
    spelt_out(runs, gaps, many, part, out);
    free(runs); free(gaps);
}
