// pieces.h: a block whose parts are better packed by themselves, one after the other.
//
// That is so where they are unlike (cuts.h), and where the texts of packed streams would take more memory than the one who restores them may have: the first piece ends where OPEN_CAP is
// reached, and the next one starts with all of the room. The form: the number of pieces, and for each its length, its packed length and what compress_body() wrote for it. A piece isn't cut again.
enum { CP_MOST = 1 << 10 };
static __thread int g_piece;                             // within a piece
static void compress_pieces(const uint8_t *in, int64_t n, Buf *out, Plan *chosen) {
    if (g_piece) { compress_body(in, n, out, chosen, 0); return; }
    Buf all = {0}, one = {0};
    int64_t len[CP_MOST], size[CP_MOST];
    int64_t cut[CU_MOST];
    int k = 0, found = 0, cuts = 0, next = 0;                // cuts that were found, how many are left, and the next one
    g_piece = 1;
    for (int64_t at = 0; at < n || !k; k++) {
        one.n = g_ends = g_cuts = g_runs_on = 0;
        const int last = k >= CP_MOST - 1 - (cuts - next);   // then what is left is taken in one, or as it has been cut already
        while (next < cuts && cut[next] <= at) next++;
        const int64_t end = next < cuts ? cut[next] : n;
        g_may_end = !last; g_whole = found || k + CU_MOST >= CP_MOST - 1;
        compress_body(in + at, end - at, &one, k ? NULL : chosen, 0);
        g_may_end = g_whole = 0;
        if (g_cuts) { found = cuts = g_cuts; next = 0; for (int i = 0; i < cuts; i++) cut[i] = at + g_cut[i]; }
        len[k] = g_ends ? g_ends : end - at; size[k] = one.n;
        if (g_runs_on && next < cuts && at + len[k] == cut[next]) {       // that cut lies within a stream, and what is behind it couldn't be opened: once more without it
            for (int i = next; i + 1 < cuts; i++) cut[i] = cut[i + 1];
            cuts--; k--;
            g_ends = 0;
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
    free(all.p); free(one.p);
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
