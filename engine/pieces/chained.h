// Tables for path 10, by chance: of shapes that no packer finds too. chain.h is changed for this, see chained.py.
static int chain_with(const ChTable *t, const ChGram *g, uint8_t *with) {      // any key column, and any partners: mostly ones that were read by then
    if (!below(4) || !t->nc) return -1;
    const int key = below(least(t->nc, 255));
    if (ch_wide(t->c[key].type) != 1) return -1;
    for (int j = 0; j < t->nc; j++) for (int k = 0; k < 4; k++) if (below(3)) {
        const int l = below(20) ? (j ? below(j) : key) : below(t->nc);
        if (l < 255 && ch_wide(t->c[l].type) == 1) with[j * 4 + k] = (uint8_t)(l + 1);
    }
    return key;
}
static int chain_lag(void) { return below(4) ? below(12) : below(1024); }
// The head, the three parts as they are, each behind its length, and the coded columns likewise.
static void chain_out(const Buf *head, const Buf *part, const Buf *code, Buf *out) {
    const uint32_t path = PATH_CHAIN, size = (uint32_t)head->n;
    put(out, &path, 4); put(out, &size, 4); put(out, head->p, size);
    for (int k = 0; k < 3; k++) { const uint32_t len = (uint32_t)part[k].n; put(out, &len, 4); if (len) put(out, part[k].p, len); }
    const uint32_t len = (uint32_t)code->n;
    put(out, &len, 4); put(out, code->p, len);
}
// What C's packer makes of the data, if it finds records in it.
static void chain_data(const uint8_t *in, int64_t n, Buf *out) {
    Buf b = {0};
    for (int k = 0; k < 3; k++) { free(g_blobs[k].p); g_blobs[k] = (Buf){0}; }
    g_chain = 1; g_blob = 0;
    const int64_t ok = ch_encode(in, n, &b);
    g_chain = 0;
    if (ok) chain_out(&(Buf){.p = b.p, .n = g_blob_at}, g_blobs, &(Buf){.p = b.p + g_blob_at, .n = b.n - g_blob_at}, out);
    free(b.p);
}
static void chain_word(Buf *pool, int own, int len) {
    uint8_t w[256];
    const int k = own ? 1 + below(below(4) ? 5 : 60) : len;
    for (int i = 0; i < k; i++) w[i] = (uint8_t)(below(2) ? 97 + below(26) : below(256));
    if (own) w[0] = (uint8_t)(k - 1);
    put(pool, w, (size_t)k);
}
// Any table. In front stands how many bytes come out.
static void chain_any(Buf *out) {
    ChGram g;
    memset(&g, 0, sizeof g);
    g.l = (ChLayout){1 + below(4), 1 + below(3), below(2), 1 + below(8)};
    const int h = g.l.p + g.l.w;
    g.nf = below(6) ? 1 + below(below(4) ? 6 : 40) : 0;
    for (int f = 0; f < g.nf; f++) { const int c = below(2) ? 0 : 1 + below(below(3) ? 9 : 60); g.f[f] = (ChField){!c, (uint8_t)c}; }
    for (int k = below(3) ? 0 : 1 + below(20); k > 0; k--) g.skip[below(256)] = (uint8_t)below(4);
    g.K = below(20) ? below(h + 1) : below(64);
    const int64_t m = below(3) ? below(below(2) ? 30 : 400) : 256 + below(1500), more = below(3) ? 0 : 1 + below(20);
    ChTable *const t = calloc(1, sizeof *t);
    Buf pool[CH_COLS], strs = {0}, words = {0}, other = {0}, head = {0};
    memset(pool, 0, sizeof pool);
    for (int f = -1; f < g.nf; f++) {
        const int str = f >= 0 && g.f[f].str;
        for (int rest = f < 0 ? g.l.p : str ? 1 : g.f[f].cnt; rest > 0 && t->nc < CH_COLS;) {
            const int j = t->nc++, way = t->nc > 400 ? 2 : below(8);
            ChCol *const q = &t->c[j];
            *q = (ChCol){.field = (int8_t)f, .off = (uint8_t)(below(9) ? 0 : below(256))};
            int from = -1;
            for (int k = 0; k < 4 && from < 0; k++) { const int l = j ? below(least(j, 256)) : 0; if (j && t->c[l].type == CH_DICT) from = l; }
            t->x[j] = calloc(1, 4 * (size_t)m + 1);
            if (str ? way < 4 : way == 0 && rest >= 4) {
                q->type = str ? CH_STR : CH_STEP; q->len = str ? 0 : 4; rest -= str ? 1 : 4;
                if (str) for (int64_t i = 0; i < m; i++) chain_word(&strs, 1, 0);
                else {
                    t->step[j] = below(4) ? (ChStep){(int64_t)below(1 << 30) << below(12), (int64_t)below(1 << 30) << below(20)} : (ChStep){(int64_t)((uint64_t)rnd() << 33 ^ rnd()), (int64_t)((uint64_t)rnd() << 33 ^ rnd())};
                    for (int64_t i = 0, k = below(1 << 24); i < m; i++, k = (k + below(9)) & 0xffffff) { for (int b = 0; b < 3; b++) t->x[j][b * m + i] = (uint8_t)(k >> (16 - 8 * b)); t->x[j][3 * m + i] = (uint8_t)(below(20) ? 0 : below(256)); }
                }
                continue;
            }
            if (!str && way < 4) { q->type = CH_RAW; q->len = 1; q->m = 256; rest--; }
            else {
                const int len = str ? 0 : t->nc > 400 ? rest : 1 + below(least(rest, below(2) ? 4 : 60)), own = str || !below(20);
                q->type = from >= 0 && below(2) ? CH_DROP : CH_DICT; q->src = (uint8_t)(from < 0 ? 0 : from); q->len = (uint8_t)(own ? 0 : len); q->m = 1 + below(below(8) ? below(8) ? 6 : 60 : 255);
                for (int v = 0; v < q->m; v++) {
                    const int64_t at = pool[j].n;
                    chain_word(&pool[j], own, len);
                    t->words[j][v].n = (int)(pool[j].n - at);
                }
                const uint8_t *p = pool[j].p;
                for (int v = 0; v < q->m; v++) { t->words[j][v].p = p; p += t->words[j][v].n; }
                if (q->type == CH_DROP) for (int v = 0; v < t->c[from].m; v++) t->map[j][v] = (uint8_t)below(q->m);
                rest -= str ? 1 : len;
            }
            if (q->type == CH_DROP) continue;
            const int stay = 1 + below(30), like = j && below(2) ? below(j) : -1, noisy = !below(4);
            for (int64_t i = 0, v = 0; i < m; i++) {                   // much like the row before, or as another column says, or noise
                if (like >= 0 && t->c[like].type != CH_STEP && below(10)) v = t->x[like][i] * 7 % q->m;
                else if (noisy || !below(stay)) v = below(q->m);
                t->x[j][i] = (uint8_t)v;
            }
        }
    }
    // where the records end, and the last three bits of that as the decoder works it out
    uint8_t *const ends = malloc((size_t)m + 1), *const odd = calloc(1, (size_t)(m + more) + 1);
    int64_t n = 0, a = 0, at[CH_COLS] = {0};
    int fixed = h;
    for (int f = 0; f < g.nf; f++) if (!g.f[f].str) fixed += g.f[f].cnt;
    for (int j = 0; j < t->nc; j++) if (t->c[j].type == CH_STR) { at[j] = a; for (int64_t i = 0; i < m; i++) a += 1 + strs.p[a]; }
    for (int64_t i = 0; i < m; i++) {
        int e = 0, end = fixed, first = 0;
        for (int j = 0; j < t->nc; j++) {
            const ChCol *const q = &t->c[j];
            if (q->field == 0 && e == g.l.p) e = h;
            int k = q->type == CH_STEP ? 4 : 1, b = t->x[j][i];
            if (q->type == CH_STEP) b = (uint8_t)(ch_at(&t->step[j], t->x[j][i] << 16 | t->x[j][m + i] << 8 | t->x[j][2 * m + i]) + t->x[j][3 * m + i]);
            if (q->type == CH_STR) { k = 1 + strs.p[at[j]]; b = k - 1; at[j] += k; }
            if (q->type == CH_DICT || q->type == CH_DROP) { const ChSpan w = t->words[j][q->type == CH_DROP ? t->map[j][t->x[q->src][i]] : t->x[j][i]]; k = w.n; b = w.p[0]; }
            if (!e) first = b;
            if (q->field >= 0 && g.f[q->field].str) end += k;
            e += k;
        }
        if (!g.nf) e = h;
        ends[i] = (uint8_t)(end & 7);
        const int64_t tot = ch_total(e - g.K, &g.l);
        n += e >= g.K && e - g.skip[first] <= tot ? tot : 0;
    }
    for (int k = 0; k < more; k++) odd[below(m + more)] = 1;
    int64_t odds = 0;
    for (int64_t i = 0; i < m + more; i++) odds += odd[i];
    for (int64_t i = 0; i < m + more && odds < more; i++) if (!odd[i]) { odd[i] = 1; odds++; }
    for (int k = 0; k < more; k++) {
        const int len = below(below(4) ? 40 : g.l.w > 1 ? 700 : 256), tot = (int)ch_total(len, &g.l);
        for (int i = 0; i < tot; i++) { const uint8_t b = i >= g.l.p && i < h ? (uint8_t)(len >> 8 * (g.l.be ? h - 1 - i : i - g.l.p)) : (uint8_t)below(256); put(&other, &b, 1); }
    }
    for (int k = below(2) ? 0 : below(50); k > 0; k--) { const uint8_t b = (uint8_t)below(256); put(&other, &b, 1); }
    n += other.n;
    // as in ch_encode()
    put_u64(&head, g.l.p); put_u64(&head, g.l.w); put_u64(&head, g.l.be); put_u64(&head, g.l.a); put_u64(&head, g.K); put_u64(&head, g.nf);
    for (int f = 0; f < g.nf; f++) put_u64(&head, g.f[f].cnt);
    int kinds = 0;
    for (int b = 0; b < 256; b++) kinds += g.skip[b] > 0;
    put_u64(&head, kinds);
    for (int b = 0; b < 256; b++) if (g.skip[b]) { put_u64(&head, b); put_u64(&head, g.skip[b]); }
    put_u64(&head, m + more); put_u64(&head, m);
    for (int64_t i = 0, last = 0; i < m + more; i++) if (odd[i]) { put_u64(&head, i - last); last = i; }
    put_u64(&head, t->nc);
    for (int j = 0; j < t->nc; j++) {
        const ChCol *const q = &t->c[j];
        put_u64(&head, q->type); put_u64(&head, q->field + 1); put_u64(&head, q->off); put_u64(&head, q->len);
        if (q->type == CH_DICT || q->type == CH_DROP) { put_u64(&head, q->m); put(&words, pool[j].p, (size_t)pool[j].n); }
        if (q->type == CH_DROP) { put_u64(&head, q->src); put(&words, t->map[j], (size_t)t->c[q->src].m); }
        if (q->type == CH_STEP) { put_u64(&head, zigzag(t->step[j].c)); put_u64(&head, zigzag(t->step[j].b)); }
    }
    Coder c;
    coder_init_enc(&c, m * t->nc * 5 + 1024);
    int lag = 0;
    g_chain = 2;
    ch_columns(t, &g, &c, ends, m, &lag);
    g_chain = 0;
    Buf code = {0};
    const int64_t size = coder_finish(&c);
    put_u64(&code, size); put(&code, c.out, (size_t)size);
    const uint32_t long_ = (uint32_t)n;
    put(out, &long_, 4);
    chain_out(&head, (Buf[3]){words, strs, other}, &code, out);
    for (int j = 0; j < t->nc; j++) free(pool[j].p);
    free(c.out); free(code.p); free(head.p); free(words.p); free(strs.p); free(other.p); free(ends); free(odd); ch_free(t);
}
