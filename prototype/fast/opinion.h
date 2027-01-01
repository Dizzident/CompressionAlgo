// A second opinion: another list of contexts that learns the same data beside the one that codes it, and has a say wherever a bit is coded. Weights that are
// learned from the data weigh the two. No list learns enough from short data, and two together take 1% to 5% less than the better one. More contexts in one list
// didn't do that. It takes its time, so it is for short data only, which is a small part of all there is. What the list that codes is sure of, it codes alone.
// There are two such lists, for texts and for all else. A search picked their contexts, to go with the others and not to be good alone.
// Included by lastcm.h, before the function that codes.
#ifndef OP_BYTES
#define OP_BYTES (1 << 17)   // up to so many bytes. With 1 MB, 126 files took 0.65% less on average instead of 0.24%, but 30% more work to pack and 52% to restore, instead of 1.5% and 2%
#endif
#ifndef OP_FEWEST
#define OP_FEWEST 2048       // and from so many on
#endif
#define OP_FOR(n) ((n) >= OP_FEWEST && (n) <= OP_BYTES && (n) < LN_SPLIT)
#ifndef OP_LR
#define OP_LR 0.002f         // how fast the two weights are learned
#endif
#ifndef OP_BORN
#define OP_BORN 0.6f         // both, at first
#endif
#ifndef OP_SURE
#define OP_SURE 0.9f         // from this probability on, the list that codes asks alone
#endif
enum { OP_ODDS = 1 << 13 };
static uint16_t OP_P[OP_ODDS];                               // of 65536: the probability at 256ths of a power of 2 for the odds, from -16
static void op_tables(void) {                                // the same everywhere: products of these numbers and powers of 2
    static const double by[8] = {1.4142135623730951, 1.189207115002721, 1.0905077326652577, 1.0442737824274138, 1.0218971486541166, 1.0108892860517005, 1.0054299011128027, 1.0027112750502025};
    for (int i = 0; i < OP_ODDS; i++) {
        double odds = 1;
        for (int b = 0; b < 8; b++) if (i >> (7 - b) & 1) odds *= by[b];
        for (int k = i >> 8; k > 16; k--) odds *= 2;
        for (int k = i >> 8; k < 16; k++) odds *= 0.5;
        const int p = (int)(65536 * (odds / (odds + 1)));
        OP_P[i] = (uint16_t)(p < 1 ? 1 : p > 65535 ? 65535 : p);
    }
}
static inline int op_squash(float y) {
    const float at = y * 256.0f + 4096.0f;
    return OP_P[at > 0.0f ? at < (float)(OP_ODDS - 1) ? (int)at : OP_ODDS - 1 : 0];
}
static inline int op_code(Coder *c, int bit, int p) {        // code() with 16 bits for p
    const uint64_t x1 = c->x1, x2 = c->x2, xmid = x1 + ((x2 - x1) >> 16) * (uint32_t)p;
    if (c->dec) bit = c->x <= xmid;
    uint64_t lo = bit ? x1 : xmid + 1, hi = bit ? xmid : x2;
    while (__builtin_expect((lo ^ hi) >> 32 == 0, 0)) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo; c->x2 = hi;
    return bit;
}
typedef struct Opinion {
    LnMid mid;                                               // what it says of each node of the half byte
    LnSoon soon[LN_AHEAD];
    LnKnown l;
    LnBits bits;
    Ln *m;                                                   // its tables. The match and most of what came before are those of the list that codes
    int pb, len, old, p, cand;                               // p: its answer to the question, of 4096
    uint32_t yes;
    float w[2], v[2];                                        // the weights of both, for bits and for questions
    float st, s0, s1;
    int16_t *a0, *a1;
    float *b0;
    uint16_t *h0, *h1;
    // what it needs to know of the past beside that. For texts: the word before the last one, how long this one is; and how far this line and the one before were moved in, and what they began with
    uint32_t l2, letters, left, first, left1, first1, begins;
    // for other data: as in LnPast; the last four bytes that weren't 0, and how many came since; what came after the last three bytes; and records, which only the list for tables knows
    uint32_t twice, form, let, full, since, step, into;
    uint16_t *steps;
    uint16_t after3[65536];
} Opinion;
#define OP_THREE(c4) (((c4) & 0xffffff) * 0x9E3779B1u >> 16)

// Byte i is b. y: before it knows
LN_IN void op_seen(Opinion *s, const LnPast *y, int64_t i, int b, const int text) {
    const uint32_t k = LN_KIND[b];
    if (text) {
        if (k & LN_LETTER) s->letters++; else if (y->let) { s->l2 = y->l1; s->letters = 0; }
        if (b == '\n') { s->left1 = s->left; s->first1 = s->first; s->left = s->first = 0; s->begins = 1; }
        else if (s->begins) { if (b == ' ' || b == '\t') s->left++; else { s->first = (uint32_t)b; s->begins = 0; } }
        return;
    }
    uint16_t *const a = &s->after3[OP_THREE(y->c4)];
    *a = (uint16_t)(*a << 8 | b);
    s->full = b ? s->full << 8 | (uint32_t)b : s->full; s->since = b ? 0 : s->since + 1;
    s->twice = s->twice << 2 | (uint32_t)(y->c4 >> 24 == (uint32_t)b) << 1 | (b == 0); s->form = s->form << 4 | LN_FORM[b];
    s->let = k & LN_LETTER ? ln_2(s->let, (uint32_t)b | 32) : 0;
    s->into = s->into + 1 == s->step ? 0 : s->into + 1;
    if (!((i + 1) & ((1 << LN_STEP) - 1))) { s->step = s->steps[(i + 1) >> LN_STEP]; s->into = (uint32_t)((i + 1) % s->step); }
}
LN_IN void op_features(const Opinion *s, const LnPast *y, const uint8_t *buf, int64_t i, LnSoon *q, const int text) {
    q->c4 = y->c4; q->c8 = y->c8;
    uint32_t rel[8] __attribute__((aligned(32))) = {0};
    if (text) {
        const uint32_t field = y->field, into = (uint32_t)(i - y->fat[y->cur][field]);
        const uint32_t f[16] __attribute__((aligned(64))) = {0x1000000, 0x2000000, y->let + 3, 0x3000000, y->ind2[y->c4 & 0xffff] + 0x4000000u, 0x5000000, ln_2(s->left1 << 8 | s->left, s->first1 << 8 | s->first), ln_2(field << 16 | into, 6),
            y->let + 0x8000000, y->signs + 0x9000000, 0xa000000, ln_2(y->let, s->l2)};
        memcpy(q->f, f, 64);
        q->by1 = y->cls & 255; q->by2 = (s->letters < 15 ? s->letters : 15) << 4 | (y->cls & 15);
    } else {
        const uint32_t c4 = y->c4, l = c4 & 255, l2 = c4 >> 8 & 255, T = y->beat, L = s->step, place = s->into | L << 12;
        const int64_t up = i - L, r1 = i - T, r2 = r1 - T;
        const uint32_t a = up >= 0 ? buf[up] : 0, e = r1 >= 0 ? buf[r1] : 0, e2 = r2 >= 0 ? buf[r2] : 0, el = r1 > 0 ? buf[r1 - 1] : 0, em = r1 > 1 ? buf[r1 - 2] : 0;
        const uint32_t on = (uint32_t)((int)(e << 8 | el) + (int8_t)(l - el)) >> 8 & 255, both = ((l - el) & 255) | ((l2 - em) & 255) << 8 | T << 16, since = s->since < 15 ? s->since : 15, twice = s->twice & 0xffff;
        const uint32_t f[16] __attribute__((aligned(64))) = {twice + 0x1000000, s->after3[OP_THREE(c4)] + 0x2000000u, ((twice & 255) | T << 8) + 0x3000000, ((s->full & 0xffff) | since << 16) + 0x4000000,
            (e | e2 << 8 | T << 16) + 0x5000000, place + 0x6000000, ((uint32_t)i & 3) + 0x7000000, both + 0x8000000, twice + 0x9000000, 0xa000000, s->let + 0xb000000, 0xc000000};
        memcpy(q->f, f, 64);
        rel[0] = a; rel[2] = on; rel[5] = a; rel[7] = on;
        q->by1 = s->form >> 4 & 255; q->by2 = s->twice & 255;
    }
    for (int k = 0; k < 8; k++) q->rel[k] = rel[k] * 0x101u;
    q->told = q->field = q->back = 0;
}
// What does it know, and is it `cand`? (-1: isn't asked.) f: the match
LN_IN void op_look(Opinion *s, LnSoon *q, const MxMatch *f, int first, int len, int old, int cand) {
    Ln *const m = s->m;
    ln_known(m, q, &s->l, LN_EVEN, 0);
    s->old = old; s->len = len; s->pb = first; s->cand = cand;
    if (cand < 0) return;
    s->yes = ln_who(&s->l, cand) & s->l.on1;
    const int match = first && (first & 255) == cand, set = (__builtin_popcount(s->yes) * 4 + (match ? 1 + (len >= 12) + (len >= 32) : 0)) * 16 + (int)(m->hist & 15);
    s->a0 = m->aw[set]; s->a1 = m->a1[m->c4 & 255]; s->b0 = m->ab[set];
    s->h0 = &m->hint[m->as << 8 | (uint32_t)cand]; s->h1 = &m->formed[mx_form(f, (uint32_t)match * 0x9E37u, LN_HBITS)];
    s->s0 = (float)STRETCH[*s->h0 >> 4] * (1 / 177.445678f); s->s1 = (float)STRETCH[*s->h1 >> 4] * (1 / 177.445678f);
    s->st = (float)ln_ask(&s->l, s->yes, s->a0, s->a1) * 0x1p-24f + s->b0[0] + m->a1b[cand] + (s->b0[1] * s->s0 + s->b0[2] * s->s1);
    const int p = mx_squash(s->st, 177.445678f);
    s->p = p < 1 ? 1 : p > 4095 ? 4095 : p;
}
// Not this byte: it was asked for
LN_IN void op_not(Opinion *s, int byte) { if (s->pb && (s->pb & 255) == byte) s->pb = 0; s->l.on1 &= ~ln_who(&s->l, byte); }
// What does it say of the first half? out: 256 + a byte that was ruled out, or 0
LN_IN void op_first(Opinion *s, const LnSoon *q, int out) {
    s->bits = (LnBits){0, s->pb ? 1 + (s->len >= 7) : 0, out, q->by1, q->by2};
#ifdef MX_ANY
    s->l.y1 = ln_odds(s->l.one); s->l.y2 = ln_odds(s->l.two);
#else
    for (int j = 0; j < 8; j++) { s->l.y1[j] = ln_odds(s->l.one[j]); s->l.y2[j] = ln_odds(s->l.two[j]); }
#endif
    ln_rows(s->m, q->x + LN_L, q->o[0] + LN_L, 0, s->pb, s->len, s->old);
    ln_nibble(s->m, NULL, &s->l, &s->bits, 0, 1, out, 1, &s->mid);
}
// It learns the first half (c0: with a 1 in front) and says what it thinks of the second
LN_IN void op_next(Opinion *s, LnSoon *q, int c0, const int dec) {
    s->bits.byte = (c0 & 15) << 4;
    ln_nibble(s->m, NULL, &s->l, &s->bits, 0, 1, s->bits.out, 2, &s->mid);
    if (dec) ln_second(s->m, q, (uint32_t)c0 & 15);
    ln_rows(s->m, q->h2, q->o[1], 1 + (c0 & 15), s->pb, s->len, s->old);
    ln_nibble(s->m, NULL, &s->l, &s->bits, 1, c0, s->bits.out, 1, &s->mid);
}
// A byte that it wasn't asked for
LN_IN void op_pass(Opinion *s, int byte) { Ln *const m = s->m; m->c4 = m->c4 << 8 | (uint32_t)byte; m->as = MX_NEXT[0][m->as][byte]; }
// It learns the byte. hit: 1 if the question was all it took
LN_IN void op_learn(Opinion *s, const LnSoon *q, int byte, int hit) {
    Ln *const m = s->m;
    if (hit != 1) { s->bits.byte = byte; ln_nibble(m, NULL, &s->l, &s->bits, 1, 16 | byte >> 4, s->bits.out, 2, &s->mid); }
    op_pass(s, byte);
    const uint32_t ok = ln_who(&s->l, byte);
    if (s->cand >= 0) {
        const int right = byte == s->cand;
        const float er = ((float)right - (float)s->p / 4096) * LN_ALR;
        ln_answered(&s->l, er, s->a0, s->a1);
        s->b0[0] += er; m->a1b[s->cand] += er; s->b0[1] += er * s->s0; s->b0[2] += er * s->s1;
        *s->h0 = (uint16_t)(right ? *s->h0 + ((65535 - *s->h0) >> 5) : *s->h0 - (*s->h0 >> 5)); *s->h1 = (uint16_t)(right ? *s->h1 + ((65535 - *s->h1) >> LN_HRATE) : *s->h1 - (*s->h1 >> LN_HRATE));
        m->hist = m->hist << 1 | (uint32_t)right;
    }
    if (hit != 1) ln_runs(&s->l, byte, ok, 1);
    else if (!(++m->turn & 3)) ln_runs(&s->l, byte, ok, 0);
    ln_remember(m, q, &s->l, byte, ok, LN_EVEN);
}
// The four bits of a half, of which the list that codes says `fine`. Returns 16 + them. known: the node after which the last bit is known, as 1 - `no`; or 0
LN_IN int op_bits(Opinion *s, Coder *c, const float *fine, int nib, int known, int no) {
    int at = 1;
    for (int z = 0; z < 4; z++) {
        if (z == 3 && at == known) return at << 1 | (~no & 1);
        const float a = fine[at], b = s->mid.fine[at];
        const int p = op_squash(s->w[0] * a + s->w[1] * b), is = op_code(c, nib >> (3 - z) & 1, p);
        const float e = ((float)is - (float)p / 65536) * OP_LR;
        s->w[0] += e * a; s->w[1] += e * b;
        at = at << 1 | is;
    }
    return at;
}
static void ln_say_steps(Coder *c, const uint8_t *buf, int64_t from, int64_t n, uint16_t **steps);
static Opinion *op_new(Coder *c, const uint8_t *buf, int64_t n, int text) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, op_tables);
    Opinion *const s = got(aligned_alloc(64, (sizeof(Opinion) + 63) / 64 * 64));
    memset(s, 0, sizeof *s);
    s->m = ln_new(n, n, text ? LN_TEXTS : LN_OTHERS);
    s->w[0] = s->w[1] = s->v[0] = s->v[1] = OP_BORN; s->begins = 1;
    if (!text) { ln_say_steps(c, buf, 0, n, &s->steps); s->step = s->steps[0]; }
    return s;
}
static void op_free(Opinion *s) {
    if (!s) return;
    free(s->steps);
    ln_free(s->m); free(s);
}
