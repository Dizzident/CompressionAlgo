// unbzip.h: bzip2 undone. Its streams are blocks of up to 900 KB, each sorted, coded and marked by itself, so one can be opened wherever its mark is met, at any bit, also behind the start of the data.
//
// What a block takes follows from its text, but for the six tables of codes and the choice between them for each 50 symbols. The program that made nearly all of these files finds them in four rounds from a fixed start,
// and so do we. Where that gives others, they are kept as they were. A block counts only if it comes out the same, bit by bit.
#include <libsais.h>
enum { BZ_MOST = 900000, BZ_SPAN = 50, BZ_SYMS = 258, BZ_TABLES = 6, BZ_SPANS = BZ_MOST / BZ_SPAN + 2, BZ_BITS = (BZ_MOST + 2) * 5 / 2 + (1 << 16), BZ_WORK = 24 << 20 };
#define BZ_MARK 0x314159265359ull                        // of a block
#define BZ_LAST 0x177245385090ull                        // behind the last one

typedef struct { const uint8_t *in; int64_t n, at; } BzBits;             // the first bit is the highest one of a byte
static inline uint64_t bz_look(const BzBits *b) {        // the next 57 bits or more, at the top
    const int64_t p = b->at >> 3;
    uint64_t v = 0;
    if (__builtin_expect(p + 8 <= b->n, 1)) { memcpy(&v, b->in + p, 8); v = __builtin_bswap64(v); }
    else for (int k = 0; k < 8; k++) v = v << 8 | (p + k < b->n ? b->in[p + k] : 0);
    return v << (b->at & 7);
}
static inline uint32_t bz_take(BzBits *b, int k) { const uint32_t v = (uint32_t)(bz_look(b) >> (64 - k)); b->at += k; return v; }

typedef struct { uint8_t *p; int64_t n; uint64_t acc; int have; } BzOut;
static inline void bz_put(BzOut *o, int k, uint32_t v) {                 // at most 32
    o->acc = o->acc << k | v; o->have += k;
    while (o->have >= 32) { const uint32_t w = __builtin_bswap32((uint32_t)(o->acc >> (o->have - 32))); memcpy(o->p + o->n, &w, 4); o->n += 4; o->have -= 32; }
}

typedef struct {
    uint8_t *run, *col, *bits;                           // the block with its repeats shortened (twice, so that it can be read from anywhere round to there), sorted, and packed
    int32_t *order;
    uint16_t *sym;
    int nrun, nsym, alpha, tables, spans;
    uint8_t len[BZ_TABLES][BZ_SYMS], pick[BZ_SPANS];
} BzWork;
static uint32_t bz_crc[4][256];
static pthread_once_t bz_once = PTHREAD_ONCE_INIT;
static void bz_tables(void) {
    for (int i = 0; i < 256; i++) { uint32_t c = (uint32_t)i << 24; for (int k = 0; k < 8; k++) c = c << 1 ^ (c >> 31 ? 0x04c11db7u : 0); bz_crc[0][i] = c; }
    for (int t = 1; t < 4; t++) for (int i = 0; i < 256; i++) bz_crc[t][i] = bz_crc[t - 1][i] << 8 ^ bz_crc[0][bz_crc[t - 1][i] >> 24];
}
static uint32_t bz_sum(uint32_t c, const uint8_t *p, int64_t n) {
    for (; n >= 4; p += 4, n -= 4) { uint32_t v; memcpy(&v, p, 4); c ^= __builtin_bswap32(v); c = bz_crc[3][c >> 24] ^ bz_crc[2][c >> 16 & 255] ^ bz_crc[1][c >> 8 & 255] ^ bz_crc[0][c & 255]; }
    while (n--) c = c << 8 ^ bz_crc[0][c >> 24 ^ *p++];
    return c;
}
static BzWork *bz_work(void) {                           // NULL if there is no memory
    BzWork *w = malloc(sizeof *w);
    if (!w) return NULL;
    w->run = malloc(2 * BZ_MOST + 64); w->col = malloc(BZ_MOST + 64); w->bits = malloc(BZ_BITS + 64); w->order = malloc((BZ_MOST + 64) * sizeof *w->order); w->sym = malloc((BZ_MOST + 64) * sizeof *w->sym);
    if (w->run && w->col && w->bits && w->order && w->sym) return w;
    free(w->run); free(w->col); free(w->bits); free(w->order); free(w->sym); free(w);
    return NULL;
}
static void bz_free(BzWork *w) { if (w) { free(w->run); free(w->col); free(w->bits); free(w->order); free(w->sym); free(w); } }

// Four to 255 equal bytes are written as four and how many more there are. Shortens t until `most` bytes are reached, and returns how much of t that took.
static int64_t bz_shorten(const uint8_t *t, int64_t n, int most, uint8_t *run, int *nrun) {
    int64_t i = 0;
    int k = 0;
    while (i < n && k < most) {
        const uint8_t c = t[i];
        int64_t j = i + 1;
        const int64_t end = n - i < 255 ? n : i + 255;
        while (j < end && t[j] == c) j++;
        const int m = (int)(j - i);
        for (int e = 0; e < (m < 4 ? m : 4); e++) run[k++] = c;
        if (m >= 4) run[k++] = (uint8_t)(m - 4);
        i = j;
    }
    *nrun = k;
    return i;
}
// And back. Returns the length of the text, or -1 if the program would have written it in another way. to may be NULL, for the sum alone.
static int64_t bz_lengthen(const uint8_t *run, int nrun, uint8_t *to, uint32_t *sum) {
    uint8_t some[4096];
    int64_t n = 0;
    int last = -1, was = 255, k = 0;
    uint32_t c = 0xffffffffu;
    for (int i = 0; i < nrun;) {
        const uint8_t b = run[i];
        int m = 1;
        while (m < 4 && i + m < nrun && run[i + m] == b) m++;
        i += m;
        if (m == 4) { if (i >= nrun || run[i] > 251) return -1; m += run[i++]; }
        if (b == last && was != 255) return -1;
        last = b; was = m;
        if (to) memset(to + n, b, (size_t)m);
        else { if (k + m > (int)sizeof some) { c = bz_sum(c, some, k); k = 0; } memset(some + k, b, (size_t)m); k += m; }
        n += m;
    }
    if (sum) *sum = ~(to ? bz_sum(c, to, n) : bz_sum(c, some, k));
    return n;
}

// Sorts all rotations of w->run into w->col, their last bytes. *row: where the block itself stands, the first of *ties if it repeats itself as a whole.
// The suffixes of a string that begins with its least rotation are in the same order as its rotations.
static int bz_sort(BzWork *w, int *row, int *ties) {
    const int n = w->nrun;
    uint8_t *const s = w->run;
    memcpy(s + n, s, (size_t)n);
    int i = 0, j = 1, k = 0;
    while (i < n && j < n && k < n) {
        if (s[i + k] == s[j + k]) { k++; continue; }
        if (s[i + k] > s[j + k]) i += k + 1; else j += k + 1;
        if (i == j) j++;
        k = 0;
    }
    const int from = i < j ? i : j, each = k == n ? abs(i - j) : n, many = n / each, own = (n - from) % each;
    const uint8_t *const t = s + from;
    if (each == 1) w->order[0] = 0;
    else if (libsais(t, w->order, each, 0, NULL)) return 0;
    *ties = many;
    for (int r = 0; r < each; r++) {
        const int p = w->order[r];
        if (p == own) *row = r * many;
        const uint8_t c = t[p ? p - 1 : each - 1];
        if (many == 1) w->col[r] = c; else memset(w->col + (int64_t)r * many, c, (size_t)many);
    }
    return 1;
}
// How recently each byte of w->col was seen, as symbols; runs of the last one as numbers. used: which bytes there are
static void bz_ranks(BzWork *w, uint8_t used[256]) {
    uint8_t list[256], at[256];
    int m = 0, z = 0, k = 0;
    memset(used, 0, 256);
    for (int i = 0; i < w->nrun; i++) used[w->col[i]] = 1;
    for (int b = 0; b < 256; b++) if (used[b]) { at[b] = (uint8_t)m; list[m] = (uint8_t)m; m++; }
    uint16_t *const sym = w->sym;
    for (int i = 0; i < w->nrun; i++) {
        const uint8_t c = at[w->col[i]];
        if (c == list[0]) { z++; continue; }
        for (; z; z = (z - 1) >> 1) sym[k++] = !(z & 1);
        uint8_t was = list[0];
        int j = 1;
        list[0] = c;
        for (;; j++) { const uint8_t x = list[j]; list[j] = was; if (x == c) break; was = x; }
        sym[k++] = (uint16_t)(j + 1);
    }
    for (; z; z = (z - 1) >> 1) sym[k++] = !(z & 1);
    sym[k++] = (uint16_t)(m + 1);
    w->nsym = k; w->alpha = m + 2;
}

// The lengths of codes by how often each symbol occurs. Which of two equal nodes goes first decides about them, so the heap has to work in just this way.
static void bz_lengths(uint8_t *len, const int *often, int alpha, int longest) {
    int64_t weight[2 * BZ_SYMS + 2];                     // how often, and how deep the tree below is in the lowest 8 bits
    int heap[BZ_SYMS + 2], above[2 * BZ_SYMS + 2];
    for (int i = 0; i < alpha; i++) weight[i + 1] = (int64_t)(often[i] ? often[i] : 1) << 8;
    for (;;) {
        int nodes = alpha, m = 0, deep = 0;
        heap[0] = 0; weight[0] = 0;
        #define BZ_UP(z) do { int zz = (z); const int x = heap[zz]; while (weight[x] < weight[heap[zz >> 1]]) { heap[zz] = heap[zz >> 1]; zz >>= 1; } heap[zz] = x; } while (0)
        #define BZ_DOWN() do { int zz = 1; const int x = heap[1]; for (;;) { int y = zz << 1; if (y > m) break; if (y < m && weight[heap[y + 1]] < weight[heap[y]]) y++; if (weight[x] < weight[heap[y]]) break; heap[zz] = heap[y]; zz = y; } heap[zz] = x; } while (0)
        for (int i = 1; i <= alpha; i++) { above[i] = -1; heap[++m] = i; BZ_UP(m); }
        while (m > 1) {
            const int a = heap[1]; heap[1] = heap[m--]; BZ_DOWN();
            const int b = heap[1]; heap[1] = heap[m--]; BZ_DOWN();
            above[a] = above[b] = ++nodes;
            const int64_t x = weight[a] & 255, y = weight[b] & 255;
            weight[nodes] = ((weight[a] & ~255ll) + (weight[b] & ~255ll)) | (1 + (x > y ? x : y));
            above[nodes] = -1; heap[++m] = nodes; BZ_UP(m);
        }
        #undef BZ_UP
        #undef BZ_DOWN
        for (int i = 1; i <= alpha; i++) { int d = 0; for (int k = i; above[k] >= 0; k = above[k]) d++; len[i - 1] = (uint8_t)d; deep |= d > longest; }
        if (!deep) return;
        for (int i = 1; i <= alpha; i++) weight[i] = (1 + (weight[i] >> 8) / 2) << 8;
    }
}
// The tables, and which one each 50 symbols take: first each table is good at a range of symbols, then four times each 50 take the best one, and each table is made for those that took it.
static void bz_choose(BzWork *w, int longest) {
    const int n = w->nsym, alpha = w->alpha, T = w->tables = n < 200 ? 2 : n < 600 ? 3 : n < 1200 ? 4 : n < 2400 ? 5 : 6;
    int often[BZ_SYMS] = {0}, left = n, from = 0;
    for (int i = 0; i < n; i++) often[w->sym[i]]++;
    for (int p = T; p > 0; p--) {
        const int share = left / p;
        int to = from - 1, has = 0;
        while (has < share && to < alpha - 1) has += often[++to];
        if (to > from && p != T && p != 1 && (T - p) % 2 == 1) has -= often[to--];
        for (int v = 0; v < alpha; v++) w->len[p - 1][v] = v >= from && v <= to ? 0 : 15;
        from = to + 1; left -= has;
    }
    w->spans = (n + BZ_SPAN - 1) / BZ_SPAN;
    for (int round = 0; round < 4; round++) {
        static __thread int took[BZ_TABLES][BZ_SYMS];
        uint64_t cost[BZ_SYMS];                          // of a symbol in all tables, 10 bits each: 50 times 20 bits at the most
        memset(took, 0, sizeof took);
        for (int v = 0; v < alpha; v++) { cost[v] = 0; for (int t = 0; t < T; t++) cost[v] |= (uint64_t)w->len[t][v] << (10 * t); }
        for (int s = 0; s < w->spans; s++) {
            const uint16_t *const p = w->sym + s * BZ_SPAN, *const e = s == w->spans - 1 ? w->sym + n : p + BZ_SPAN;
            uint64_t all = 0;
            for (const uint16_t *q = p; q < e; q++) all += cost[*q];
            int best = 0, least_ = 1 << 20;
            for (int t = 0; t < T; t++) { const int c = (int)(all >> (10 * t) & 1023); if (c < least_) { least_ = c; best = t; } }
            w->pick[s] = (uint8_t)best;
            for (const uint16_t *q = p; q < e; q++) took[best][*q]++;
        }
        for (int t = 0; t < T; t++) bz_lengths(w->len[t], took[t], alpha, longest);
    }
}
static int bz_read_tables(BzWork *w, BzBits *b, int alpha) {             // 1 if they are such
    w->tables = (int)bz_take(b, 3); w->spans = (int)bz_take(b, 15);
    if (w->tables < 2 || w->tables > BZ_TABLES || w->spans < 1 || w->spans > BZ_SPANS) return 0;
    uint8_t list[BZ_TABLES] = {0, 1, 2, 3, 4, 5};
    for (int s = 0; s < w->spans; s++) {
        const int j = __builtin_clzll(~bz_look(b) | 1);
        if (j >= w->tables) return 0;
        b->at += j + 1;
        const uint8_t t = list[j];
        memmove(list + 1, list, (size_t)j);
        w->pick[s] = list[0] = t;
    }
    for (int t = 0; t < w->tables; t++) {
        int l = (int)bz_take(b, 5);
        for (int v = 0; v < alpha; v++) {
            while (bz_take(b, 1)) { l += bz_take(b, 1) ? -1 : 1; if (l < 1 || l > 20) return 0; }
            if (l < 1 || l > 20) return 0;
            w->len[t][v] = (uint8_t)l;
        }
    }
    return b->at <= 8 * b->n;
}
static void bz_codes(const uint8_t *len, int alpha, uint32_t *code) {
    uint32_t c = 0;
    for (int l = 1; l <= 20; l++, c <<= 1) for (int v = 0; v < alpha; v++) if (len[v] == l) code[v] = c++;
}
// Packs w->run, with the tables that are there, or those that the program would choose, with codes of up to `longest` bits. Returns the bits, or 0 if that can't be. The block's row is the tie-th of those that are the same.
static int64_t bz_write(BzWork *w, uint32_t sum, int tie, int longest) {
    int row = 0, ties = 0;
    uint8_t used[256];
    if (w->nrun < 1 || !bz_sort(w, &row, &ties) || tie >= ties) return 0;
    bz_ranks(w, used);
    if (longest) bz_choose(w, longest);
    else if (w->spans != (w->nsym + BZ_SPAN - 1) / BZ_SPAN) return 0;
    BzOut o = {w->bits, 0, 0, 0};
    bz_put(&o, 24, BZ_MARK >> 24); bz_put(&o, 24, BZ_MARK & 0xffffff); bz_put(&o, 32, sum); bz_put(&o, 25, (uint32_t)(row + tie));
    uint32_t any = 0;
    for (int b = 0; b < 256; b++) if (used[b]) any |= 0x8000u >> (b >> 4);
    bz_put(&o, 16, any);
    for (int g = 0; g < 16; g++) if (any & 0x8000u >> g) { uint32_t m = 0; for (int b = 0; b < 16; b++) m = m << 1 | used[16 * g + b]; bz_put(&o, 16, m); }
    bz_put(&o, 3, (uint32_t)w->tables); bz_put(&o, 15, (uint32_t)w->spans);
    uint8_t list[BZ_TABLES] = {0, 1, 2, 3, 4, 5};
    for (int s = 0; s < w->spans; s++) {
        int j = 0;
        while (list[j] != w->pick[s]) j++;
        memmove(list + 1, list, (size_t)j);
        list[0] = w->pick[s];
        bz_put(&o, j + 1, (1u << (j + 1)) - 2);
    }
    uint32_t code[BZ_TABLES][BZ_SYMS] = {{0}};
    for (int t = 0; t < w->tables; t++) {
        int l = w->len[t][0];
        bz_put(&o, 5, (uint32_t)l);
        for (int v = 0; v < w->alpha; v++) {
            for (; l < w->len[t][v]; l++) bz_put(&o, 2, 2);
            for (; l > w->len[t][v]; l--) bz_put(&o, 2, 3);
            bz_put(&o, 1, 0);
        }
        bz_codes(w->len[t], w->alpha, code[t]);
        for (int v = 0; v < w->alpha; v++) if (code[t][v] >> w->len[t][v]) return 0;       // no code has room for that many symbols
    }
    for (int i = 0; i < w->nsym; i++) { const int t = w->pick[i / BZ_SPAN], v = w->sym[i]; bz_put(&o, w->len[t][v], code[t][v]); }
    const int64_t bits = 8 * o.n + o.have;
    for (int k = 0; k < 4; k++) bz_put(&o, 8, 0);
    return bits;
}

// What a block is, beside its text: the length of that, its sum, how its tables are found (codes of up to `longest` bits, or 0: as they are kept), and which of the rows that are the same it stands in
typedef struct { int64_t end, tables, tables_end, n; uint32_t sum; int longest, tie; } BzBlock;
// Opens the block whose mark is at `bit` into w->run. Returns 1 if packing gives the same bits again.
static int bz_open(BzWork *w, const uint8_t *in, int64_t n, int64_t bit, BzBlock *k) {
    BzBits b = {in, n, bit + 48};
    if (bit + 48 + 57 + 16 > 8 * n) return 0;
    k->sum = bz_take(&b, 32);
    if (bz_take(&b, 1)) return 0;                        // a trick of the first versions, for data that sorted slowly
    const int row = (int)bz_take(&b, 24);
    uint8_t seq[256];
    int m = 0;
    const uint32_t any = bz_take(&b, 16);
    for (int g = 0; g < 16; g++) if (any & 0x8000u >> g) { const uint32_t v = bz_take(&b, 16); for (int x = 0; x < 16; x++) if (v & 0x8000u >> x) seq[m++] = (uint8_t)(16 * g + x); }
    if (!m) return 0;
    const int alpha = m + 2;
    k->tables = b.at;
    if (!bz_read_tables(w, &b, alpha)) return 0;
    k->tables_end = b.at;
    enum { QUICK = 10 };
    static __thread uint16_t quick[BZ_TABLES][1 << QUICK];               // the symbol and the length of its code, for short ones
    static __thread uint16_t name[BZ_TABLES][BZ_SYMS];
    static __thread uint32_t limit[BZ_TABLES][22];
    static __thread int first[BZ_TABLES][22];
    for (int t = 0; t < w->tables; t++) {
        uint32_t c = 0;
        int i = 0;
        memset(quick[t], 0, sizeof quick[t]);
        for (int l = 1; l <= 20; l++, c <<= 1) {
            first[t][l] = i - (int)c;
            for (int v = 0; v < alpha; v++) if (w->len[t][v] == l) {
                name[t][i++] = (uint16_t)v;
                if (c >> l) return 0;
                if (l <= QUICK) for (uint32_t x = c << (QUICK - l); x < (c + 1) << (QUICK - l); x++) quick[t][x] = (uint16_t)(v << 5 | l);
                c++;
            }
            limit[t][l] = c << (20 - l);                 // below that, codes have at most l bits
        }
    }
    int32_t *const next = w->order;
    int often[257] = {0}, many = 0, i = 0;
    int64_t z = 0, each = 1;
    uint8_t list[256];
    memcpy(list, seq, (size_t)m);
    for (;; i++) {
        if (i / BZ_SPAN >= w->spans || b.at > 8 * n) return 0;
        const int t = w->pick[i / BZ_SPAN];
        const uint32_t x = (uint32_t)(bz_look(&b) >> 44);
        int v = quick[t][x >> (20 - QUICK)], l = v & 31;
        if (l) v >>= 5;
        else {
            l = QUICK + 1;
            while (l <= 20 && x >= limit[t][l]) l++;
            if (l > 20) return 0;
            v = name[t][(int)(x >> (20 - l)) + first[t][l]];
        }
        b.at += l;
        if (v < 2) { z += each << v; each <<= 1; if (z > BZ_MOST) return 0; continue; }
        if (z) { if (many + z > BZ_MOST) return 0; for (int64_t e = 0; e < z; e++) next[many++] = list[0]; often[list[0] + 1] += (int)z; z = 0; }
        each = 1;
        if (v == alpha - 1) break;
        if (many >= BZ_MOST) return 0;
        const uint8_t c = list[v - 1];
        memmove(list + 1, list, (size_t)(v - 1));
        list[0] = c;
        next[many++] = c; often[c + 1]++;
    }
    if (b.at > 8 * n || row >= many) return 0;
    k->end = b.at;
    for (int c = 0; c < 256; c++) often[c + 1] += often[c];
    for (int e = 0; e < many; e++) next[often[next[e] & 255]++] |= (int32_t)((uint32_t)e << 8);
    uint32_t p = (uint32_t)next[row] >> 8;
    for (int e = 0; e < many; e++) { const uint32_t v = (uint32_t)next[p]; w->run[e] = (uint8_t)v; p = v >> 8; }
    w->nrun = many;
    uint32_t sum;
    k->n = bz_lengthen(w->run, many, NULL, &sum);
    if (k->n < 1 || sum != k->sum) return 0;
    // The row is found by sorting; which one of those that are the same, only by the block. So it is packed once with the tie to look, and compared
    static __thread uint8_t len[BZ_TABLES][BZ_SYMS]; OWN(uint8_t, pick, BZ_SPANS);
    const int tables = w->tables, spans = w->spans;
    memcpy(len, w->len, sizeof len); memcpy(pick, w->pick, (size_t)spans);
    int own = 0, ties = 0;
    if (!bz_sort(w, &own, &ties) || row < own || row >= own + ties) return 0;
    k->tie = row - own;
    for (k->longest = 17;; k->longest = k->longest == 17 ? 20 : 0) {     // versions before 1.0.3 had codes of up to 20 bits
        if (!k->longest) { w->tables = tables; w->spans = spans; memcpy(w->len, len, sizeof len); memcpy(w->pick, pick, (size_t)spans); }
        const int64_t bits = bz_write(w, k->sum, k->tie, k->longest);
        if (bits == k->end - bit) {
            const BzBits have = {in, n, bit}, made = {w->bits, BZ_BITS, 0};
            int64_t at = 0;
            int same = 1;
            for (; same && at + 56 <= bits; at += 56) {
                const BzBits x = {in, n, have.at + at}, y = {made.in, made.n, at};
                same = (bz_look(&x) ^ bz_look(&y)) >> 8 == 0;
            }
            for (; same && at < bits; at++) { const BzBits x = {in, n, have.at + at}, y = {made.in, made.n, at}; same = (bz_look(&x) ^ bz_look(&y)) >> 63 == 0; }
            if (same) return 1;
        }
        if (!k->longest) return 0;
    }
}

// The next mark of a block from bit `from` on, or -1. At least five whole bytes of it lie in the data as they are, shifted in one of eight ways, and two of them at each fourth place.
static uint8_t bz_maybe[1 << 13];
static pthread_once_t bz_maybe_once = PTHREAD_ONCE_INIT;
static void bz_maybes(void) {
    for (int s = 0; s < 8; s++) for (int k = 0; k < 4; k++) {            // s bits of the mark lie in the byte before
        const uint64_t v = BZ_MARK << 16 << s;
        const uint32_t a = (uint32_t)(v >> (56 - 8 * k)) & 255, b = (uint32_t)(v >> (48 - 8 * k)) & 255, x = a | b << 8;
        bz_maybe[x >> 3] |= (uint8_t)(1 << (x & 7));
    }
}
static int64_t bz_find(const uint8_t *in, int64_t n, int64_t from) {
    pthread_once(&bz_maybe_once, bz_maybes);
    for (int64_t p = (from >> 3) & ~3ll; p + 2 <= n; p += 4) {
        const uint32_t x = in[p] | in[p + 1] << 8;
        if (__builtin_expect(!(bz_maybe[x >> 3] >> (x & 7) & 1), 1)) continue;
        for (int64_t at = 8 * p - 32 > from ? 8 * p - 32 : from; at <= 8 * p && at + 48 <= 8 * n; at++) { const BzBits b = {in, n, at}; if (bz_look(&b) >> 16 == BZ_MARK) return at; }
    }
    return -1;
}
