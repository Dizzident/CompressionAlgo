// pieces.h: a block whose parts are better packed by themselves, one after the other.
//
// That is so where they are unlike (cuts.h), and where the texts of packed streams would take more memory than the one who restores them may have: the first piece ends where OPEN_CAP is
// reached, and the next one starts with all of the room. If that is within a stream, the next one goes on in it, as data does that begins there (middle.h). The form: the number of pieces, and for each its length, its packed length and what compress_body() wrote for it. A piece isn't cut again.
enum { CP_MOST = 1 << 10 };
// Does a packed stream reach across this place? Then the part behind it couldn't be opened. If one block of the stream lies before it, open_encode() finds that out (g_runs_on), but not from less. Returns where it begins, or -1.
static int64_t cu_across(const uint8_t *in, int64_t n, int64_t at) {
    enum { NEAR = 1 << 17, WORK = 1 << 24 };             // the first block is hardly longer
    MiPlace *const p = got(malloc(sizeof *p));
    int64_t work = 0, found = -1;
    for (int64_t i = at > NEAR ? at - NEAR : 0; found < 0 && i + 80 < n && work < WORK; i++) {
        i = df_scan(in, i, n - 80);
        if (i >= at) break;
        if (!df_likely(in, n, i, 0)) continue;
        p->have = 0;
        const int how = mi_follow(in, n, 8 * i, 8 * at, p, &work);
        if (how == 1 || (how == 2 && p->bit > 8 * at)) found = i;
        else if (how == 2) i = ((p->bit + 7) >> 3) - 1;
    }
    free(p);
    return found;
}
// Such cuts are moved to before the stream, or left out if there is one already. Returns how many are left.
static int cu_apart(const uint8_t *in, int64_t n, int64_t *cut, int cuts) {
    int left = 0;
    for (int i = 0; i < cuts; i++) {
        const int64_t from = cu_across(in, n, cut[i]), at = from < 0 ? cut[i] : from - CU_HEAD;
        if (from < 0 ? !left || at > cut[left - 1] : at >= (left ? cut[left - 1] : 0) + CU_EACH) cut[left++] = at;
    }
    return left;
}

static __thread int g_piece;                             // within a piece
static void compress_pieces(const uint8_t *in, int64_t n, Buf *out, Plan *chosen) {
    const int64_t before = g_front;
    g_front = 0;
    if (g_piece) { compress_body(in, n, out, chosen, 0); return; }
    Buf all = {0}, one = {0};
    int64_t len[CP_MOST], size[CP_MOST];
    int64_t cut[CU_MOST];
    int k = 0, found = 0, cuts = 0, next = 0;                // cuts that were found, how many are left, and the next one
    int as_is = 0, uncut = 0;                                // whether this piece is packed once more, without what goes before it, or without cuts
    MiPlace *const into = got(malloc(sizeof *into));         // where a stream goes on that the last piece ended in
    into->bit = -1;
    g_piece = 1;
    for (int64_t at = 0; at < n || !k; k++) {
        one.n = g_ends = g_cuts = g_runs_on = 0;
        const int last = k >= CP_MOST - 1 - (cuts - next);   // then what is left is taken in one, or as it has been cut already
        while (next < cuts && cut[next] <= at) next++;
        const int64_t end = next < cuts ? cut[next] : n;
        uint8_t *x = NULL;
        int front = 0;
        const MiPlace was = *into;
        if (into->bit >= 0 && !as_is) {
            x = got(malloc((size_t)(end - at) + MI_BLOCK));
            front = mi_put(x, in + at, end - at, into);
            put_u64(&one, PATH_MIDDLE); put_u64(&one, (uint64_t)into->bit); put_u64(&one, in[at] & ((1u << into->bit) - 1)); put_u64(&one, (uint64_t)front);
        }
        const int64_t m = end - at + front, held = x ? m : 0;
        g_texts += held; g_held += held;
        if (x) need(need_of(m));
        into->bit = -1; g_into = into; g_into_at = 0;
        g_may_end = !last; g_whole = found || uncut || k + CU_MOST >= CP_MOST - 1;
        compress_body(x ? x : in + at, m, &one, k ? NULL : chosen, 0);
        g_may_end = g_whole = 0; g_into = NULL;
        g_texts -= held; g_held -= held;
        free(x);
        if (g_into_at != g_ends) into->bit = -1;
        if (x) {
            const int early = (g_ends && g_ends <= front) || (g_cuts && g_cut[0] <= front);        // a cut within what was put in
            if (early || one.n >= (g_ends ? g_ends - front : end - at)) {
                if (early) uncut = 1; else as_is = 1;
                *into = was;
                k--;
                continue;
            }
            if (g_ends) g_ends -= front;
            for (int i = 0; i < g_cuts; i++) g_cut[i] -= front;
        }
        if (g_cuts && at + g_cut[0] <= before) {         // what was put in is unlike the stream that it leads to, but without it the stream isn't opened: once more, with the other cuts only
            cuts = next = 0;
            for (int i = 0; i < g_cuts; i++) if (at + g_cut[i] > before) cut[cuts++] = at + g_cut[i];
            if (cuts) found = cuts; else uncut = 1;
            g_ends = 0;
            *into = was;
            k--;
            continue;
        }
        as_is = uncut = 0;
        if (g_cuts) { found = cuts = g_cuts; next = 0; for (int i = 0; i < cuts; i++) cut[i] = at + g_cut[i]; }
        len[k] = g_ends ? g_ends : end - at; size[k] = one.n;
        if (g_runs_on && next < cuts && at + len[k] == cut[next]) {       // that cut lies within a stream, and what is behind it couldn't be opened: once more without it
            for (int i = next; i + 1 < cuts; i++) cut[i] = cut[i + 1];
            cuts--; k--;
            g_ends = 0;
            *into = was;
            continue;
        }
        g_ends = 0;
        put(&all, one.p, one.n);
        at += len[k];
    }
    g_piece = 0;
    if (k > 1) {
        put_u64(out, PATH_CUT);
        put_u64(out, (uint64_t)k);
        if (chosen) *chosen = (Plan){PATH_CUT};
    }
    int64_t from = 0;
    for (int i = 0; i < k; from += size[i++]) {
        if (k > 1) { put_u64(out, (uint64_t)len[i]); put_u64(out, (uint64_t)size[i]); }
        put(out, all.p + from, size[i]);
        if (SWITCH("FAST_DEBUG") && k > 1) fprintf(stderr, "piece %d: %lld -> %lld by path %d\n", i, (long long)len[i], (long long)size[i], all.p[from]);
    }
    free(all.p); free(one.p); free(into);
}
static void pieces_decode(Rd *r, uint8_t *out, int64_t n) {
    must(!g_piece);
    const int k = (int)get_in(r, 2, CP_MOST);
    g_piece = 1;
    int64_t at = 0;
    for (int i = 0; i < k; i++) {
        const int64_t len = get_in(r, 1, n - at), size = (int64_t)get_u64(r);
        Rd q = {get_bytes(r, size), size};
        must(i < k - 1 || len == n - at);
        decompress_body(&q, out + at, len, 0);
        at += len;
    }
    g_piece = 0;
}
