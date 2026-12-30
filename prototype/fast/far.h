// far.h: long stretches of a large file that were in an earlier block already. Each block is packed by itself, so it knows nothing of the others, and what comes again after more than a
// block was packed again: archives of software hold the same files several times. Now such a stretch is taken out, and the block's list says from where in the file it is copied.
//
// The file is read once, from front to back, and each block gets what is left. Of all windows of 64 bytes, one in 32 is remembered, chosen by its content, so that the same data gives the same
// windows wherever it stands. The bytes decide in the end. An earlier place is read again to compare it, and the file may have been changed meanwhile. So each page has a checksum of what was read
// the first time, and what is copied is always what was packed.
//
// When restoring, the blocks write what they hold to its place in the file, in any order. The copies are made from the file itself, block by block, once all before them is there.
#ifndef FR_LEAST
#define FR_LEAST 512                                     // the shortest that is taken out
#endif
#ifndef FR_FAR
#define FR_FAR (1ll << 30)                               // from so far away a copy may have to wait for the disk, so there it has to be longer
#endif
#ifndef FR_LEAST_FAR
#define FR_LEAST_FAR (1 << 15)
#endif
#ifndef FR_MOST
#define FR_MOST (1 << 20)                                // copies in a block, which ends there: its list is held when it is restored
#endif
#ifndef FR_WINDOW
#define FR_WINDOW (4 << 20)
#endif
#ifndef FR_TABLE
#define FR_TABLE 25                                      // log2 of the most windows that are remembered
#endif
enum { FR_RATE = 5, FR_APART = 4096, FR_PART = 1 << 16, FR_SOME = 4096, FR_BACK = 1 << 17, FR_PAGE = 12 };     // FR_APART: a copy is from at least so far before. FR_PART: so much is copied at once
typedef struct { int64_t at, from, n; } FrCopy;          // n bytes of the file from `at` on are those from `from` on
typedef struct { FrCopy *c; int64_t some, begin, end, kept; uint32_t sum; } FrList;           // of the part of the file from begin to end, of which `kept` bytes are left. sum: of what is copied
typedef struct {
    const FbIn *f;
    int64_t n, at;                                       // where the next block begins
    int rate, bits, page;                                // log2: one window in so many is remembered, in a table of so many, and pages have so many bytes
    uint64_t *table, h, gear[256];                       // 48 bits: the place of a window's last byte, +1; 16 bits of its hash
    uint32_t *sums;
    uint8_t *w, *s;                                      // what is read, and an earlier place
    int64_t w0, w1, s0, s1, quiet;                       // before `quiet` there aren't 64 bytes for the hash
} Far;
static uint32_t fr_fold(uint32_t sum, uint32_t more) { return (sum << 7 | sum >> 25) * 0x9E3779B1u ^ more; }
static uint32_t fr_sum(uint32_t sum, const uint8_t *p, int64_t n) { return fr_fold(sum, check_sum(p, n)); }
static int64_t fr_least(int64_t apart) { return apart < FR_FAR ? FR_LEAST : FR_LEAST_FAR; }
static int64_t fr_open(Far *r, const FbIn *f, int64_t n, int64_t memory) {      // returns how much memory it takes
    *r = (Far){.f = f, .n = n, .rate = FR_RATE, .page = FR_PAGE, .quiet = 63};
    while (n >> r->page >> 24 && r->page < 20) r->page++;
    for (r->bits = 10; r->bits < FR_TABLE && (1ll << r->bits) < (n >> r->rate) / 2 * 3; r->bits++) {}
    while (r->bits > 10 && 8ll << r->bits > memory / 8) r->bits--;
    while (r->rate < 40 && (1ll << r->bits) < (n >> r->rate) / 2 * 3) r->rate++;
    uint64_t x = 1;
    for (int i = 0; i < 256; i++) {
        uint64_t z = x += 0x9E3779B97F4A7C15u;
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u; z = (z ^ z >> 27) * 0x94D049BB133111EBu;
        r->gear[i] = z ^ z >> 31;
    }
    const int64_t pages = (n >> r->page) + 1;
    r->table = got(calloc((size_t)1 << r->bits, sizeof *r->table));
    r->sums = got(malloc((size_t)pages * sizeof *r->sums));
    r->w = got(malloc(FR_WINDOW));
    r->s = got(malloc((2u << r->page) + (4 << FR_PAGE) + FR_SOME));
    return (8ll << r->bits) + pages * 4 + FR_WINDOW + (2 << r->page);
}
static void fr_close(Far *r) { free(r->table); free(r->sums); free(r->w); free(r->s); }
static int fr_load(Far *r, int64_t keep) {               // reads on, and keeps what is in the window from there on
    const int64_t whole = 1ll << r->page, was = r->w1;
    memmove(r->w, r->w + (keep - r->w0), (size_t)(was - keep));
    r->w0 = keep;
    r->w1 = keep + FR_WINDOW >= r->n ? r->n : (keep + FR_WINDOW) / whole * whole;
    if (!fb_get(r->f, r->w + (was - keep), r->w1 - was, was)) return 0;
    for (int64_t p = was; p < r->w1; p += whole) r->sums[p >> r->page] = check_sum(r->w + (p - keep), least(whole, r->w1 - p));
    return 1;
}
static const uint8_t *fr_have(Far *r, int64_t at, int64_t k) {       // k bytes of what was read before, or NULL if they have changed since
    if (at >= r->w0) return r->w + (at - r->w0);
    if (at >= r->s0 && at + k <= r->s1) return r->s + (at - r->s0);
    const int64_t whole = 1ll << r->page, from = at / whole * whole, to = least(least((at + k + whole - 1) / whole * whole + (3 << FR_PAGE) / whole * whole, r->w1), r->n);
    r->s0 = r->s1 = 0;
    if (!fb_get(r->f, r->s, to - from, from)) return NULL;
    int64_t p = from;
    while (p < to && r->sums[p >> r->page] == check_sum(r->s + (p - from), least(whole, to - p))) p += whole;
    if (p < at + k) return NULL;
    r->s0 = from; r->s1 = least(p, to);
    return r->s + (at - from);
}
static int64_t fr_same(const uint8_t *a, const uint8_t *b, int64_t n) {
    int64_t i = 0;
    for (uint64_t x, y; i + 8 <= n; i += 8) { memcpy(&x, a + i, 8); memcpy(&y, b + i, 8); if (x != y) return i + (__builtin_ctzll(x ^ y) >> 3); }
    while (i < n && a[i] == b[i]) i++;
    return i;
}
// The next block: what is left of it goes to `to`, which has room for 3/2 of `size`. 0: the file can't be read.
static int fr_block(Far *r, int64_t size, uint8_t *to, FrList *l) {
    const int64_t begin = r->at, n = r->n, parts = (n - begin + size / 2) / size, aim = parts > 1 ? (n - begin + parts - 1) / parts : size;       // as long as those that follow, so that none is left over that is short
    int64_t i = begin, done = begin, m = 0, end = begin + aim, room = 0, no = 0, no_to = 0;      // no: a stretch from so far before that is too short, up to no_to
    int full = 0;
    *l = (FrList){.begin = begin};
    #define KEEP(x) do { const int64_t k_ = (x) - done; if (k_ > 0) { memcpy(to + m, r->w + (done - r->w0), (size_t)k_); m += k_; done += k_; } } while (0)
    #define LOAD(from) do { if (!fr_load(r, from)) return 0; } while (0)
    for (;;) {
        if (i == end) { if (full || n - end >= size + size / 2 - aim) break; end = INT64_MAX; }
        if (i == r->w1) {
            if (i == n) break;
            KEEP(i - FR_BACK);                           // a stretch may begin before the window that is found
            LOAD(done);
        }
        const uint8_t *const w = r->w - r->w0;
        const int64_t stop = least(r->w1, end);
        uint64_t h = r->h;
        for (; i < stop; i++) { h = (h << 1) + r->gear[w[i]]; if (!(h >> (64 - r->rate))) break; }
        r->h = h;
        if (i == stop) continue;
        i++;                                             // the window's last byte is the one before i
        if (i <= r->quiet || !(h + r->gear[w[i - 1]])) continue;                    // one byte over and over costs nothing
        const uint64_t x = (h ^ h >> 29) * 0xD6E8FEB86659FD93u, tag = x << 48;
        uint64_t *const e = &r->table[x >> (64 - r->bits)], was = *e;
        const int64_t p = (int64_t)(was << 16 >> 16), apart = i - p;
        if (!p || (was ^ tag) >> 48) { *e = tag | (uint64_t)i; continue; }          // the first place stays
        if (p > begin || apart < FR_APART || (apart == no && i <= no_to)) continue;       // what this block holds itself costs it little
        int64_t a = i, b = i;
        while (a > done && a > apart) {
            const int64_t k = least(least(a - done, a - apart), FR_SOME);
            const uint8_t *const q = fr_have(r, a - k - apart, k), *const g = r->w + (a - k - r->w0);
            int64_t same = 0;
            while (q && same < k && q[k - 1 - same] == g[k - 1 - same]) same++;
            a -= same;
            if (same < k) break;
        }
        if (i - a < 32) { if (a == i) *e = tag | (uint64_t)i; continue; }           // another window with the same hash
        const int64_t c = least(FR_PART, apart), few = fr_least(apart);
        int64_t mark = a;
        uint32_t s = 0;
        for (;;) {
            for (; b - mark >= c; mark += c) s = fr_sum(s, r->w + (mark - r->w0), c);
            if (b == r->w1) {
                if (b == n) break;
                KEEP(a);
                LOAD(b - a < few ? a : mark);
            }
            const int64_t k = least(r->w1 - b, FR_SOME);
            const uint8_t *const q = fr_have(r, b - apart, k);
            const int64_t same = q ? fr_same(r->w + (b - r->w0), q, k) : 0;
            b += same;
            if (same < k) break;
        }
        if (b - a < few) { no = apart; no_to = b; continue; }
        for (; b - mark >= c; mark += c) s = fr_sum(s, r->w + (mark - r->w0), c);
        if (b > mark) s = fr_sum(s, r->w + (mark - r->w0), b - mark);
        KEEP(a);
        if (l->some == room) l->c = got(realloc(l->c, (size_t)(room = room ? 2 * room : 64) * sizeof *l->c));
        l->sum = fr_fold(l->sum, s);
        l->c[l->some++] = (FrCopy){a, a - apart, b - a};
        i = done = b;
        r->quiet = b + 63;
        full = l->some == FR_MOST;
        if (full) end = b; else if (end < INT64_MAX) end = b + (aim - m);
    }
    KEEP(i);
    #undef KEEP
    #undef LOAD
    r->at = l->end = i;
    l->kept = m;
    return 1;
}

// The list as it is stored: how many, the checksum of what they copy, and of each how far it is from the last one, how long it is, and how much farther or nearer its source is.
typedef struct { uint16_t p[3][64]; int64_t at, apart; } FrCode;
static FrCopy fr_code(Coder *c, FrCode *t, FrCopy s) {
    const int64_t d = s.at - s.from - t->apart, gap = tl_number(c, s.at - t->at, t->p[0], 6), n = tl_number(c, s.n - 1, t->p[1], 6), z = tl_number(c, d < 0 ? -2 * d - 1 : 2 * d, t->p[2], 6);
    s.at = (int64_t)((uint64_t)t->at + (uint64_t)gap); s.n = (int64_t)((uint64_t)n + 1);
    t->apart = (int64_t)((uint64_t)t->apart + (z & 1 ? ~((uint64_t)z >> 1) : (uint64_t)z >> 1));
    s.from = (int64_t)((uint64_t)s.at - (uint64_t)t->apart);
    t->at = (int64_t)((uint64_t)s.at + (uint64_t)s.n);
    return s;
}
static FrCode fr_new(int64_t begin) {
    FrCode t = {.at = begin};
    for (int k = 0; k < 3; k++) for (int i = 0; i < 64; i++) t.p[k][i] = 2048;
    return t;
}
static void fr_write(const FrList *l, Buf *out) {
    put_u64(out, (uint64_t)l->some);
    put(out, &l->sum, 4);
    Coder c;
    coder_init_enc(&c, l->some * 32 + 64);
    FrCode t = fr_new(l->begin);
    for (int64_t k = 0; k < l->some; k++) fr_code(&c, &t, l->c[k]);
    const int64_t m = coder_finish(&c);
    put(out, c.out, m);
    free(c.out);
}
static int fr_read(const uint8_t *in, int64_t len, FrList *l) {      // l has begin, end and kept already. 0: no such list can be
    jmp_buf fault;
    FrCopy *volatile held = NULL;
    if (setjmp(fault)) { g_fault = NULL; free(held); l->c = NULL; return 0; }
    g_fault = &fault;
    Rd r = {in, len, 0};
    l->some = (int64_t)get_u64(&r);
    must(l->some >= 1 && l->some <= FR_MOST && r.n - r.i >= 4);
    memcpy(&l->sum, in + r.i, 4);
    r.i += 4;
    held = l->c = got(malloc((size_t)l->some * sizeof *l->c));
    Coder c;
    coder_init_dec(&c, in + r.i, len - r.i);
    FrCode t = fr_new(l->begin);
    int64_t gone = 0;
    for (int64_t k = 0, at = l->begin; k < l->some; k++) {
        const FrCopy s = l->c[k] = fr_code(&c, &t, (FrCopy){0});
        must(s.at >= at && s.at < l->end && s.n >= 1 && s.n <= l->end - s.at && s.from >= 0 && s.from <= s.at - FR_APART);
        at = s.at + s.n;
        gone += s.n;
    }
    must(!coder_over(&c));                                   // a list that was cut off reads zeros behind its end
    g_fault = NULL;
    if (gone + l->kept != l->end - l->begin) { free(l->c); l->c = NULL; return 0; }
    return 1;
}
// What a block holds, to or from its places in the file: calls DO(place, where it is among what is kept, length) for each piece
#define FR_PIECES(l, DO) do { \
    int64_t at_ = (l)->begin, has_ = 0; \
    for (int64_t k_ = 0; k_ <= (l)->some; k_++) { \
        const int64_t to_ = k_ < (l)->some ? (l)->c[k_].at : (l)->end; \
        if (to_ > at_) DO(at_, has_, to_ - at_); \
        has_ += to_ - at_; \
        at_ = k_ < (l)->some ? to_ + (l)->c[k_].n : to_; \
    } } while (0)
// Copies in the file `out`, or if there is `as`, compares both places there. 1; 0: something is wrong with the data; -1: with reading or writing
static int fr_copy(int out, const FbIn *as, const FrList *l) {
    uint8_t *const x = got(malloc(2 * FR_PART)), *const y = x + FR_PART;
    uint32_t sum = 0;
    int ok = 1;
    for (int64_t k = 0; ok == 1 && k < l->some; k++) {
        const FrCopy s = l->c[k];
        const int64_t c = least(FR_PART, s.at - s.from);
        uint32_t of = 0;
        for (int64_t i = 0; ok == 1 && i < s.n; i += c) {
            const int64_t m = least(c, s.n - i);
            if (as) ok = !fb_get(as, x, m, s.from + i) || !fb_get(as, y, m, s.at + i) ? -1 : !memcmp(x, y, (size_t)m);
            else ok = !fb_read(out, x, m, s.from + i) || !fb_write(out, x, m, s.at + i) ? -1 : 1;
            of = fr_sum(of, x, m);
        }
        sum = fr_fold(sum, of);
    }
    free(x);
    return ok == 1 ? sum == l->sum : ok;
}
