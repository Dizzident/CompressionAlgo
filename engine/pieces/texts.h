// Texts whose numbers, words or line breaks are written another way by path 9, 11, 13 or 21: what says so, but for the length, goes to `out`, and the changed text to `in`.
// 0 where the packer would say no. fast.c and made_up.h or chance.h are included before.
// Lines of numbers that change little, and other things between them.
static void amounts(uint8_t *t, int64_t n) {
    const int columns = 1 + below(12), places = below(3) ? below(4) : below(17), wide = below(4) ? 1000 : 1 << 30, odd = below(3) * 20;
    const char *const by[] = {" ", "  ", "\t", ",", " f(", ")", "e", ".", "-", "\\hskip"}, *const mid = by[below(10)];
    int64_t v[12];
    for (int k = 0; k < 12; k++) v[k] = below(wide) - below(wide);
    for (int64_t i = 0; i < n;) for (int k = 0; k < columns && i < n; k++) {
        char s[80];
        v[k] += below(3) ? 0 : below(30) - 14;
        int64_t ten = 1;
        for (int p = 0; p < places; p++) ten *= 10;
        int l = places && below(9) ? sprintf(s, "%s%lld.%0*lld", v[k] < 0 ? "-" : "", llabs(v[k]) / ten, places, llabs(v[k]) % ten) : sprintf(s, "%lld", (long long)v[k]);
        if (odd && !below(odd)) l = sprintf(s, "%s%0*d", below(2) ? "-" : "", 1 + below(18), below(200));
        l += sprintf(s + l, "%s", k == columns - 1 ? "\n" : below(20) ? mid : by[below(10)]);
        for (int j = 0; j < l && i < n; j++) t[i++] = (uint8_t)s[j];
    }
}
static int differ(uint8_t *t, int64_t n, Buf *out, Buf *in) {
    NumText w = {0};
    static NtState s;
    if (below(3)) amounts(t, n);
    nt_learn(t, n, &w);
    w.mode = 1 + below(3); w.K = below(3) ? 1 + below(3) : below(10);
    if (!below(4)) { int m; do m = below(256); while (nt_digit(m) || nt_space(m) || m == '-' || m == '.'); w.mark = m; }
    if (!below(4)) for (int k = below(9); k; k--) w.esc[below(256)] ^= 1;
    in->p = malloc(3 * (size_t)n + 64);
    in->n = nt_encode(&w, &s, t, n, in->p);
    if (in->n > nt_most(n)) return 0;                            // pack says no too
    put_u64(out, PATH_DIFF); put_u64(out, w.mode); put_u64(out, w.K); put_u64(out, w.mark);
    for (int b = 0; b < 256; b += 8) { uint8_t v = 0; for (int k = 0; k < 8; k++) v |= w.esc[b + k] << k; put(out, &v, 1); }
    return 1;
}
// Words of the lists, some with a capital, and others.
static void prose(uint8_t *t, int64_t n) {
    const int list = below(2), most = below(3) ? EN_N : 1 + below(300);
    pthread_once(&en_once, en_init);
    for (int64_t i = 0; i < n;) {
        const int w = below(most), len = below(20) ? en_word[list][w].n : below(en_word[list][w].n + 1), big = !below(6);
        for (int j = 0; j < len && i < n; j++) t[i++] = (uint8_t)(en_word[list][w].p[j] ^ (big && !j ? 32 : 0));
        if (i < n && below(30)) t[i++] = (uint8_t)" ,.\n-'"[below(6)];
        if (i < n && !below(40)) t[i++] = (uint8_t)(128 + below(128));
    }
}
static int speak(uint8_t *t, int64_t n, Buf *out, Buf *in) {
    EnCodes c;
    int64_t covered;
    if (below(3)) prose(t, n);
    en_choose(t, n, &c);
    c.list = below(2);
    if (below(2)) for (int k = 0; k < 9; k++) {                 // which bytes are codes doesn't matter, as long as there are so many
        const int a = below(128), b = below(128), x = c.mask[a >> 3] >> (a & 7) & 1, y = c.mask[b >> 3] >> (b & 7) & 1;
        if (x != y) { c.mask[a >> 3] ^= (uint8_t)(1 << (a & 7)); c.mask[b >> 3] ^= (uint8_t)(1 << (b & 7)); }
    }
    en_codes(&c);
    in->p = malloc(2 * (size_t)n + 32);
    in->n = en_encode(&c, t, n, in->p, &covered);
    if (in->n > n) return 0;
    put_u64(out, PATH_WORDS); put_u64(out, c.list); put(out, c.mask, 16);
    return 1;
}
// Decimals as programs print floats.
static void floats(uint8_t *t, int64_t n, int wide, int style, int digits) {
    double v = 1;
    const double up = pow(10, below(12) - 5);
    for (int64_t i = 0; i < n;) {
        char s[400];
        const int way = below(20);
        v = way < 9 ? (rnd() / 65536.0 - 30000) * up : way < 15 ? v + below(100) * up / 100 : way == 15 ? below(100) / 10.0 : way == 16 ? 0 : v;
        double x = wide ? v : (double)(float)v;
        if (!below(8)) x = strtod((snprintf(s, sizeof s, "%.*g", 1 + below(17), x), s), NULL);
        if (!below(12)) for (int k = below(6); k; k--) x = nextafter(x, below(2) ? INFINITY : -INFINITY);
        int l = style == 0 ? 0 : style == 1 ? snprintf(s, 60, "%.*g", digits, x) : snprintf(s, 60, "%.*f", digits, x);
        if (style == 0) for (int d = 15; d < 18; d++) { l = snprintf(s, 60, "%.*g", d, x); if (strtod(s, NULL) == x) break; }
        if (l > 59) l = 59;
        if (!below(25)) l += sprintf(s + l, "%d", below(100000));
        if (!below(40) && l) s[below(l)] = "0a._9"[below(5)];
        s[l++] = " ,\n;-:"[below(6)];
        for (int j = 0; j < l && i < n; j++) t[i++] = (uint8_t)s[j];
    }
}
static int shorten(uint8_t *t, int64_t n, Buf *out, Buf *in) {
    int code = below(DC_FORMS);
    if (below(5)) { const DcForm f = dc_form(code); floats(t, n, f.wide, f.style, f.digits); }
    if (!below(9)) code = below(DC_FORMS);
    const int mark = free_byte(t, n);
    if (mark < 0) return 0;
    const DcWay way = {code, below(2)};
    pthread_once(&dc_once, dc_tables);
    in->p = malloc(2 * (size_t)n + 64);
    in->n = dc_shorten(t, n, way, (uint8_t)mark, in->p);
    if (in->n >= n || in->n < 1) return 0;
    put_u64(out, PATH_DECIMALS); put_u64(out, way.code << 1 | way.marks); put_u64(out, mark);
    return 1;
}
// Paragraphs of words, wrapped to a width that changes now and then, with lines broken elsewhere, and long words, also over the end of a stretch.
static void wrapped(uint8_t *t, int64_t n) {
    int form = below(4), chars = below(2), width = 20 + below(below(2) ? 80 : 240), odd = 20 + below(3000);
    const int turns = below(2) ? 1 << 30 : odd;                       // so often another hand wrote what follows
    const int foreign = below(3) ? below(4) * 5 : 0;
    int64_t i = 0, col = 0;
    while (i < n) {
        if (!below(turns)) { form = below(4); chars = below(2); width = 20 + below(236); }
        const int edge = (i & (WR_PART - 1)) > WR_PART - 40 && below(4), many = edge ? 50 : foreign;     // a word over the end of a stretch
        const int long_ = below(4) ? 0 : below(3), l = edge ? 20 + below(50) : 1 + below(long_ == 2 && !below(300) ? 70000 : long_ && !below(20) ? 300 : 9);
        const int how = edge ? below(3) > 0 : below(odd) ? 0 : 1 + below(6);
        int wd = 0;
        const int64_t gap = i;
        for (int j = 0; j < 4; j++) if (i < n) t[i++] = ' ';           // where the gap goes
        const int64_t from = i;
        for (int j = 0; j < l && i < n; j++) {
            const int two = below(100) < many && j + 1 < l && i + 1 < n;
            if (two) { t[i++] = 0xc3; j++; }
            t[i++] = (uint8_t)(two ? 0x80 + below(64) : below(40) ? 'a' + below(26) : 33 + below(223));
        }
        for (int64_t j = from; j < i; j++) wd += !chars || (t[j] & 0xc0) != 0x80;
        const int over = col + 1 + wd > width, down = how == 1 ? !over : how == 2 ? 0 : over;
        const char *g = how == 3 ? "\n\n" : how == 4 ? "  " : how == 5 ? " \r\n \n" + below(4) : how == 6 ? "\t" : down ? WR_FORM[form] : " ";
        const int64_t k = (int64_t)strlen(g) < from - gap ? (int64_t)strlen(g) : from - gap;
        memcpy(t + gap, g, (size_t)k);
        memmove(t + gap + k, t + from, (size_t)(i - from));
        i -= from - gap - k;
        col = down || how == 3 || how == 5 ? wd : col + 1 + wd;
    }
}
static int unwrap(uint8_t *t, int64_t n, Buf *out, Buf *in) {
    int mark = 0;
    if (below(5)) wrapped(t, n);
    WrRule *r = calloc((size_t)wr_parts(n) + 1, sizeof *r);
    if (!wr_find(t, n, r, &mark) || !below(3) || (n > WR_PART && below(3))) {
        int64_t used[256] = {0};
        count_bytes(t, n, used);
        do mark = below(32); while (mark == '\n' || mark == '\r');
        for (int k = 0; k < 32 && (used[mark] || mark == '\n' || mark == '\r'); k++) mark = (mark + 1) % 32;
        if (used[mark] || mark == '\n' || mark == '\r') { free(r); return 0; }
        const int same = !below(4);
        for (int64_t p = 0; p < wr_parts(n); p++) {              // a rule doesn't have to be the best one
            WrRule x = {(uint8_t)below(8), (uint8_t)(below(4) ? 20 + below(100) : rnd())};
            wr_rule(t + p * WR_PART, n - p * WR_PART < 16384 ? n - p * WR_PART : 16384, &x);
            if (!x.width || !below(4)) x = (WrRule){(uint8_t)below(8), (uint8_t)(below(9) ? 20 + below(100) : below(3))};
            if (p && below(4)) { x = r[p - 1]; x.form ^= 4; }         // the next stretch may count another way
            r[p] = same && p ? r[0] : x;
        }
    }
    in->p = malloc((size_t)n + 1);
    in->n = wr_take(r, mark, t, n, in->p);
    put_u64(out, PATH_WRAP); put_u64(out, (uint64_t)mark); put_u64(out, (uint64_t)in->n); put(out, (uint8_t *)r, 2 * (size_t)wr_parts(n));
    free(r);
    return 1;
}
