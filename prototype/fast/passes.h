// Pictures of cosines that are stored in several passes: first a rough one of the first numbers of all blocks, then some of the others, a further bit of these, and so on, so that a
// page can show something early. Many on the web are.
//
// What a pass holds isn't read from any header, but found by trial. It has its own table right before it, it ends where a whole number of blocks does, with ones for the bits that
// are left over, and all passes have to agree on how many blocks there are. The numbers are put together and coded as those of any other picture. How passes are made from them
// leaves a packer no choice but one, for which all do the same: how many blocks without anything new are joined.
#pragma once
#include "cosines.h"

// A segment ends where a 255 is followed by neither 0 nor a mark. Pads with ones are right if they are all that is left.
static int cp_ended(CsBits *b) { cs_fill(b); const int64_t left = cs_left(b); return left >= 0 && left < 8 && (!left || (b->v >> (64 - left)) == (1u << left) - 1); }
// The first pass over numbers from..to of a color, whose blocks go to x one after the other. Returns whether there are `blocks` of them. If not, x is as it was: all 0 from `from` on.
static int cp_read(const uint8_t *u, int64_t m, const CsTable *t, int from, int to, int64_t blocks, int16_t *x) {
    CsBits b = {u, m, 0, 0, 0};
    int64_t k = 0;
    while (k < blocks) {
        int64_t run = 0;                                  // of blocks that end here, this one too
        int right = 1;
        for (int z = from; z <= to; z++) {
            cs_fill(&b);
            const int rs = cs_symbol(&b, t), r = rs >> 4, s = rs & 15;
            if (!(right = rs >= 0)) break;
            if (!s && r < 15) { run = (int64_t)1 << r; if (r) { run += (int64_t)(b.v >> (64 - r)); b.v <<= r; b.have -= r; } break; }
            z += r;
            if (!(right = z < to + (s > 0))) break;
            if (s) x[64 * k + CS_ORDER[z]] = (int16_t)cs_number(&b, s);
        }
        if (!right || cs_left(&b) < 0) break;
        k += run ? run : 1;
        if (cs_left(&b) < 8 && cp_ended(&b)) { if (k == blocks) return 1; break; }
    }
    for (int64_t i = 0; i <= k && i < blocks; i++) for (int z = from; z < 64; z++) x[64 * i + CS_ORDER[z]] = 0;
    return 0;
}
// A pass with one more bit of numbers from..to of `blocks` blocks. Those that were 0 may become 1 or -1. Returns 0 if it can't be that.
static int cp_refine(const uint8_t *u, int64_t m, const CsTable *t, int from, int to, int64_t blocks, int16_t *x) {
    CsBits b = {u, m, 0, 0, 0};
    int64_t run = 0;                                      // of blocks without new ones
    for (int64_t k = 0; k < blocks; k++, x += 64) {
        int z = from;
        #define CP_BIT(q) ({ cs_fill(q); const int v_ = (int)((q)->v >> 63); (q)->v <<= 1; (q)->have--; v_; })
        #define CP_MORE(y) ((y) = (int16_t)((y) < 0 ? 2 * (y) - CP_BIT(&b) : 2 * (y) + CP_BIT(&b)))
        for (; !run && z <= to; z++) {
            cs_fill(&b);
            const int rs = cs_symbol(&b, t);
            int r = rs >> 4, fresh = 0;
            if (rs < 0 || (rs & 15) > 1) return 0;
            if (rs & 15) fresh = CP_BIT(&b) ? 1 : -1;
            else if (r < 15) { cs_fill(&b); run = (int64_t)1 << r; if (r) { run += (int64_t)(b.v >> (64 - r)); b.v <<= r; b.have -= r; } break; }
            for (; z <= to; z++) {
                int16_t *const y = &x[CS_ORDER[z]];
                if (*y) CP_MORE(*y); else if (--r < 0) break;
            }
            if (fresh) { if (z > to) return 0; x[CS_ORDER[z]] = (int16_t)fresh; }
            if (cs_left(&b) < 0) return 0;
        }
        if (run) { for (; z <= to; z++) { int16_t *const y = &x[CS_ORDER[z]]; if (*y) CP_MORE(*y); } run--; }
        if (cs_left(&b) < 0) return 0;
    }
    return !run && cp_ended(&b);
}
// The first pass over the first numbers: groups of blocks in turns. One number for each block goes to x. Returns the groups, or -1.
static int64_t cp_firsts(const uint8_t *u, int64_t m, const CsOrder *o, const CsTable *const t[2], int64_t most, int16_t *x) {
    CsBits b = {u, m, 0, 0, 0};
    int last[3] = {0};
    for (int64_t g = 0; g < most; ) {
        for (int j = 0; j < o->n; j++) {
            cs_fill(&b);
            const int s = cs_symbol(&b, t[o->table[j]]);
            if (s < 0) return -1;
            int *const l = &last[o->color[j]];
            *l += cs_number(&b, s);
            if (*l < -CS_DEEPEST || *l > CS_DEEPEST || cs_left(&b) < 0) return -1;
            *x++ = (int16_t)*l;
        }
        g++;
        if (cs_left(&b) < 8 && cp_ended(&b)) return g;
    }
    return -1;
}

// ---------------------------------------------------------------- writing them again
typedef struct { uint8_t *out; int64_t at, most; uint64_t v; int have, bad; } CpBits;
static inline void cp_put(CpBits *w, unsigned bits, int l) {
    w->v = w->v << l | bits; w->have += l;
    while (w->have >= 8) {
        const uint8_t b = (uint8_t)(w->v >> (w->have - 8));
        if (w->at + 2 > w->most && (w->at >= w->most || b == 255)) { w->bad = 1; w->have = 0; return; }
        w->out[w->at++] = b;
        if (b == 255) w->out[w->at++] = 0;
        w->have -= 8;
    }
}
static inline void cp_symbol(CpBits *w, const CsTable *t, int s) { if (!t->len[s]) w->bad = 1; else cp_put(w, t->code[s], t->len[s]); }
static inline void cp_bits(CpBits *w, uint64_t bits, int l) { if (l > 32) { cp_put(w, (unsigned)(bits >> 32) & ((1u << (l - 32)) - 1), l - 32); l = 32; } cp_put(w, (unsigned)bits, l); }
typedef struct { int64_t run; int bits; uint8_t bit[1100]; } CpRun;        // blocks without anything new, and the further bits of what they have
static void cp_flush(CpBits *w, const CsTable *t, CpRun *r) {
    if (!r->run) return;
    const int l = 63 - __builtin_clzll((unsigned long long)r->run);
    cp_symbol(w, t, l << 4);
    if (l) cp_put(w, (unsigned)(r->run - ((int64_t)1 << l)), l);
    for (int i = 0; i < r->bits; i++) cp_put(w, r->bit[i], 1);
    r->run = r->bits = 0;
}
// The sizes of a block's numbers without their `low` lower bits, in their order; which of them aren't 0, and which are 1.
typedef struct { uint64_t any, ones; int16_t a[64]; } CpSizes;
static inline void cp_sizes(const int16_t *x, int low, CpSizes *to) {
#if defined(__AVX512BW__) && !defined(DC_PLAIN)
    const __m512i u = _mm512_loadu_si512(x), v = _mm512_loadu_si512(x + 32), one = _mm512_set1_epi16(1);
    const __m128i by = _mm_cvtsi32_si128(low);
    uint32_t any[2], ones[2];
    for (int k = 0; k < 2; k++) {
        const __m512i a = _mm512_srl_epi16(_mm512_abs_epi16(_mm512_permutex2var_epi16(u, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const void *)(CS_ORDER + 32 * k))), v)), by);
        _mm512_storeu_si512(to->a + 32 * k, a);
        any[k] = _mm512_test_epi16_mask(a, a); ones[k] = _mm512_cmpeq_epi16_mask(a, one);
    }
    to->any = any[0] | (uint64_t)any[1] << 32; to->ones = ones[0] | (uint64_t)ones[1] << 32;
#elif defined(__AVX2__) && !defined(DC_PLAIN)
    // Which aren't 0, as they lie there. Only for those the size is told, since nobody asks for the others.
    static const uint8_t PLACE[64] = {0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11, 18, 24, 31, 40, 44, 53,
        10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63};      // of each number in CS_ORDER
    const __m128i by = _mm_cvtsi32_si128(low);
    uint64_t left = 0;
    #define NONE(i) _mm256_cmpeq_epi16(_mm256_srl_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i *)x + (i))), by), _mm256_setzero_si256())
    for (int k = 0; k < 2; k++) left |= (uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(NONE(2 * k), NONE(2 * k + 1)), 0xd8)) << 32 * k;
    #undef NONE
    to->any = to->ones = 0;
    for (; left; left &= left - 1) {
        const int i = __builtin_ctzll(left), z = PLACE[i], a = abs(x[i]) >> low;
        to->a[z] = (int16_t)a; to->any |= (uint64_t)1 << z; to->ones |= (uint64_t)(a == 1) << z;
    }
#else
    to->any = to->ones = 0;
    for (int z = 0; z < 64; z++) { const int a = abs(x[CS_ORDER[z]]) >> low; to->a[z] = (int16_t)a; to->any |= (uint64_t)(a > 0) << z; to->ones |= (uint64_t)(a == 1) << z; }
#endif
}
// Where the numbers of a block are: x has the blocks in groups, as they take turns. A pass over one color goes by rows, and leaves out what only fills up the last group.
typedef struct { const CsNotes *c; const CsOrder *o; int64_t wide, high; int color, first; } CpPlace;
static CpPlace cp_place(const CsNotes *c, int color) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    CpPlace p = {c, o, c->across, cs_down(c), color, 0};
    while (o->color[p.first] != color) p.first++;
    if (!color) { p.wide = c->across * o->wide - c->cut[0]; p.high = cs_down(c) * o->high - c->cut[1]; }
    return p;
}
static inline int64_t cp_at(const CpPlace *p, int64_t bx, int64_t by) {
    if (p->color) return 64 * ((by * p->c->across + bx) * p->o->n + p->first);
    return 64 * ((by / p->o->high * p->c->across + bx / p->o->wide) * p->o->n + by % p->o->high * p->o->wide + bx % p->o->wide);
}
// How many bits of what a pass holds came later.
static int cp_later(const CsNotes *c, int p) {
    int low = 0;
    for (int k = p + 1; k < c->passes; k++) if (c->pass[k].more && !c->pass[k].from == !c->pass[p].from && c->pass[k].color == c->pass[p].color) low++;
    return low;
}
static int cp_tables(const uint8_t *before, int64_t have, const CsNotes *c, int p, CsTable t[2]) {     // the tables of a pass, from the bytes before it
    const CsPass *const s = &c->pass[p];
    if (s->from ? s->back[1] : s->more) return !s->back[0] && !s->back[1];
    if (s->back[0] < 1 || s->back[0] > have || s->back[1] < 0 || s->back[1] > have || !cs_table(before - s->back[0], s->back[0], 1, s->from ? 4 : 1, &t[0])) return 0;
    if (s->from) return 1;
    if (!s->back[1]) { t[1] = t[0]; return 1; }
    return cs_table(before - s->back[1], s->back[1], 1, 1, &t[1]) > 0;
}
static int64_t cp_write(uint8_t *out, int64_t most, const CsNotes *c, int p, const CsTable t[2], const int16_t *x) {
    const CsPass *const s = &c->pass[p];
    const CsOrder *const o = &CS_ORDERS[c->order];
    const int low = cp_later(c, p);
    CpBits w = {.out = out, .most = most};
    if (!s->from && s->color < 3) {
        const CpPlace at = cp_place(c, s->color);
        for (int64_t i = 0, last = 0; i < at.wide * at.high && !w.bad; i++) {
            const int y = x[cp_at(&at, i % at.wide, i / at.wide)] >> low;
            if (s->more) { cp_put(&w, (unsigned)y & 1, 1); continue; }
            const int d = y - (int)last, z = cs_size(abs(d));
            last = y;
            if (z > 11) return -1;
            cp_symbol(&w, &t[0], z);
            if (z) cp_put(&w, (unsigned)(d < 0 ? d + (1 << z) - 1 : d), z);
        }
    } else if (!s->from) {
        int last[3] = {0};
        for (int64_t g = 0; g < c->groups && !w.bad; g++) for (int j = 0; j < o->n; j++, x += 64) {
            const int y = x[0] >> low;
            if (s->more) { cp_put(&w, (unsigned)y & 1, 1); continue; }
            const int d = y - last[o->color[j]], z = cs_size(abs(d));
            last[o->color[j]] = y;
            if (z > 11) return -1;
            cp_symbol(&w, &t[o->table[j]], z);
            if (z) cp_put(&w, (unsigned)(d < 0 ? d + (1 << z) - 1 : d), z);
        }
    } else {
        const CpPlace at = cp_place(c, s->color);
        const uint64_t range = (s->to < 63 ? ((uint64_t)1 << (s->to + 1)) - 1 : ~(uint64_t)0) & ~(((uint64_t)1 << s->from) - 1);
        const int two = !s->color && o->wide == 2;
        CpRun r = {0};
        CpSizes y;
        for (int64_t by = 0; by < at.high && !w.bad; by++) {
            const int16_t *const row = x + cp_at(&at, 0, by);
            for (int64_t bx = 0; bx < at.wide; bx++) {
                const int16_t *const from = row + 64 * ((bx >> two) * o->n + (bx & two));
                cp_sizes(from, low, &y);
                const uint64_t fresh = (s->more ? y.ones : y.any) & range;
                const int end = fresh ? 63 - __builtin_clzll(fresh) : 0;       // after it nothing new comes
                int zeros = 0, last = s->from - 1, l = 0;
                uint64_t more = 0;                        // l further bits of numbers that were there before. They are behind the next symbol
                for (uint64_t left = y.any & range; left; left &= left - 1) {
                    const int z = __builtin_ctzll(left), a = y.a[z];
                    zeros += z - last - 1; last = z;
                    for (; zeros > 15 && z <= end; zeros -= 16) { cp_flush(&w, t, &r); cp_symbol(&w, t, 0xf0); cp_bits(&w, more, l); more = 0; l = 0; }
                    if (s->more && a > 1) { more = more << 1 | (a & 1); l++; continue; }
                    const int size = cs_size(a), minus = from[CS_ORDER[z]] < 0;
                    if (size > 10) return -1;
                    cp_flush(&w, t, &r);
                    cp_symbol(&w, t, zeros << 4 | size);
                    if (s->more) cp_put(&w, !minus, 1); else cp_put(&w, (unsigned)(minus ? (1 << size) - 1 - a : a), size);
                    cp_bits(&w, more, l);
                    more = 0; l = zeros = 0;
                }
                if (last < s->to || zeros || l) {
                    while (l--) r.bit[r.bits++] = more >> l & 1;
                    if (++r.run == 0x7fff || r.bits > 937) cp_flush(&w, t, &r);
                }
            }
        }
        cp_flush(&w, t, &r);
    }
    if (w.have) cp_put(&w, (1u << (8 - w.have)) - 1, 8 - w.have);
    return w.bad ? -1 : w.at;
}

// ---------------------------------------------------------------- finding them
enum { CP_NEAR = 24, CP_FEWEST = 32, CS_SINGLE = 4 };      // codes start at most so far behind their table, or behind the pass before if they have none; the fewest blocks; and which of CS_ORDERS is of single blocks
typedef struct { const uint8_t *in; int64_t n; CsBytes b; int64_t from; } CpData;
static int64_t cp_end(const uint8_t *in, int64_t n, int64_t at) {      // where a segment ends that starts here
    while (at < n) {
        const uint8_t *const p = memchr(in + at, 255, (size_t)(n - at));
        if (!p || p + 1 >= in + n) return n;
        if (p[1]) return p - in;
        at = p - in + 2;
    }
    return n;
}
static int cp_load(CpData *d, int64_t at) {              // the segment from there; 0 if none can start there
    if (at + 2 >= d->n || (d->in[at] == 255 && d->in[at + 1])) return 0;
    if (d->from != at) { cs_bytes(d->in, d->n, at, INT64_MAX, &d->b); d->from = at; }
    return !d->b.marks && d->b.m > 0 && d->b.end < d->n;
}
static int64_t cp_table(const uint8_t *in, int64_t n, int64_t after, int may, CsTable *t, int *len) {      // a table right behind there, or -1
    for (int64_t j = after; j < after + 8 && j + 17 <= n; j++) if ((*len = cs_table(in + j, n - j, 1, may, t))) return j;
    return -1;
}
static const int8_t CP_TO[] = {63, 5, 2, 8, 12, 18, 9, 3, 1, 4, 6, 7, 14, 20, 27};        // up to which number a pass goes, the usual ones first
typedef struct { int16_t *a[3], *firsts, *own[3]; int64_t blocks[3]; } CpNumbers;      // the numbers of each color, block after block; the first ones in groups, or if each color had its own pass, by color
// How the blocks of the first color, `have` of them in a pass of their own, may lie in `groups` groups: in full rows, of which the last column and the last row may be left out if they
// only fill up a group. Gives the next such way after c->across and c->cut, or 0. These are 0 at first.
static int cp_shape(CsNotes *c, int64_t have) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    int cut = c->across ? c->cut[1] * o->wide + c->cut[0] + 1 : 0;
    for (int64_t w = c->across ? c->across : 2; w <= c->groups && w <= CS_WIDEST; w++, cut = 0) if (c->groups % w == 0) for (; cut < o->wide * o->high; cut++) {
        const int x = cut % o->wide, y = cut / o->wide;
        if ((w * o->wide - x) * (c->groups / w * o->high - y) == have) { c->across = w; c->cut[0] = x; c->cut[1] = y; return 1; }
    }
    return 0;
}
// How likely such a way is. A block's first cosine down the block tells how it gets darker or lighter from top to bottom, and that agrees with the blocks above and below it, if they are
// that. So it is across. If there is nothing to tell by, pictures are rather square than long.
static double cp_likely(const CsNotes *c, const CpNumbers *x) {
    const CpPlace p = cp_place(c, 0);
    const int64_t step = 1 + p.wide * p.high / 20000 * 2;
    double both[2] = {0}, in[2] = {1, 1}, out[2] = {1, 1};
    #define CP_FIRST(bx, by) (x->own[0] ? x->own[0][(by) * p.wide + (bx)] : x->firsts[cp_at(&p, bx, by) / 64])
    for (int64_t i = p.wide; i < p.wide * (p.high - 1); i += step) {
        const int64_t bx = i % p.wide, by = i / p.wide;
        const int16_t *const y = x->a[0] + 64 * i;
        if (!bx || bx == p.wide - 1 || !(y[1] | y[8])) continue;
        const double d[2] = {CP_FIRST(bx - 1, by) - CP_FIRST(bx + 1, by), CP_FIRST(bx, by - 1) - CP_FIRST(bx, by + 1)}, v[2] = {y[1], y[8]};
        for (int k = 0; k < 2; k++) { both[k] += d[k] * v[k]; in[k] += v[k] * v[k]; out[k] += d[k] * d[k]; }
    }
    #undef CP_FIRST
    return both[0] / sqrt(in[0] * out[0]) + both[1] / sqrt(in[1] * out[1]) - 0.01 * fabs(log2((double)p.wide / (double)p.high));
}
static void cp_choose(CsNotes *c, const CpNumbers *x, int orders) {      // orders: which may be tried, a bit for each
    CsNotes best = *c;
    double top = -9;
    for (int k = 0; k < CS_IN_PASSES; k++) if (orders >> k & 1) {
        CsNotes is = *c;
        is.order = k; is.across = 0;
        while (cp_shape(&is, x->blocks[0])) { const double l = cp_likely(&is, x); if (l > top) { top = l; best = is; } }
    }
    *c = best;
}
// The passes from the second on, with their codes `far` behind their tables. a: the numbers of each color, block after block. firsts: the first ones, in groups. Returns 1 if there
// is no further table behind the last one that fits.
static int cp_follow(CpData *d, CsFinder *f, CsNotes *c, CpNumbers *x, int far, int late) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    int next[3] = {1, 1, 1}, finer[3] = {0};               // the first number of each color that no pass had, and how many passes had a further bit
    for (int k = 0; k < o->colors; k++) { const CpPlace p = cp_place(c, k); x->blocks[k] = p.wide * p.high; x->a[k] = got(calloc((size_t)x->blocks[k], 128)); }
    int16_t *const was = got(malloc((size_t)x->blocks[0] * 128));      // blocks as they were before a try
    int64_t end = c->pass[c->passes - 1].at + c->pass[c->passes - 1].raw;
    int whole = 0, bits_more = 0;
    while (c->passes < CS_PASSES && f->budget > 0) {
        CsPass *const q = &c->pass[c->passes];
        CsTable t;
        int len = 0, fits = 0;
        const int64_t place = cp_table(d->in, d->n, end, 4, &t, &len);
        if (place >= 0) {
            const int64_t s = place + len + far;
            // A pass can often be read as one of another color as well. So those that are more likely go first: the rest of the color before it, or if that was the usual first bit of
            // the first color, one without any; then the others that aren't complete; then further bits, for the color that had the fewest. `late` turns the first of these around.
            const CsPass *const before = &c->pass[c->passes - 1];
            int pick[8], picks = 0;
            #define CP_PICK(when) for (int k = o->colors - 1; k >= 0; k--) if (when) pick[picks++] = k
            if (next[0] == 1) pick[picks++] = 0;
            else {
                const int on = before->from && !before->more && next[before->color] < 64 && (before->color || before->to != 5) != late;
                CP_PICK(on && k == before->color);
                CP_PICK(next[k] == 1);
                CP_PICK(next[k] > 1 && next[k] < 64 && !(on && k == before->color));
                for (int least = 0; least < CS_PASSES && picks < 6; least++) CP_PICK(next[k] == 64 && finer[k] == least);
            }
            #undef CP_PICK
            if (cp_load(d, s)) for (int k = 0; k < picks && !fits; k++) {
                const int color = pick[k];
                int16_t *const y = x->a[color];
                f->budget -= d->b.m / 16 + 64;
                if (next[color] > 63) {
                    memcpy(was, y, (size_t)x->blocks[color] * 128);
                    fits = cp_refine(d->b.u, d->b.m, &t, 1, 63, x->blocks[color], y);
                    if (fits) { *q = (CsPass){.at = s, .color = color, .from = 1, .to = 63, .more = 1}; finer[color]++; }
                    else memcpy(y, was, (size_t)x->blocks[color] * 128);
                } else for (size_t i = 0; i < sizeof CP_TO && !fits; i++) {
                    // Where there are few numbers, more than one range may fit. The usual first one of the first color is up to 5, and any other up to the end.
                    const int to = CP_TO[i < 2 && !color && next[0] == 1 && !late ? 1 - i : i];
                    if (to < next[color] || !cp_read(d->b.u, d->b.m, &t, next[color], to, x->blocks[color], y)) continue;
                    *q = (CsPass){.at = s, .color = color, .from = next[color], .to = to};
                    next[color] = to + 1; fits = 1;
                }
            }
            q->back[0] = s - place;
        } else for (int64_t s = end; s < end + CP_NEAR && !fits; s++) {     // without a table: a further bit of each first number, just as they are
            const int color = c->pass[0].color < 3 ? bits_more % o->colors : 3;
            const int64_t bits = color < 3 ? x->blocks[color] : c->groups * o->n;
            if (!cp_load(d, s) || d->b.m != (bits + 7) / 8) continue;
            const int spare = (int)(8 * d->b.m - bits);
            if ((d->b.u[d->b.m - 1] & ((1 << spare) - 1)) != (1 << spare) - 1) continue;
            *q = (CsPass){.at = s, .color = color, .more = 1}; fits = 1; bits_more++;
        }
        if (!fits) { whole = place < 0; break; }
        q->raw = d->b.end - q->at;
        c->passes++;
        end = q->at + q->raw;
    }
    free(was);
    return whole;
}
// The further bits of the first numbers.
static void cp_more(CpData *d, const CsNotes *c, CpNumbers *x) {
    for (int k = 1; k < c->passes; k++) if (!c->pass[k].from && c->pass[k].more && cp_load(d, c->pass[k].at)) {
        const int color = c->pass[k].color;
        const int64_t bits = color < 3 ? x->blocks[color] : c->groups * CS_ORDERS[c->order].n;
        int16_t *const y = color < 3 ? x->own[color] : x->firsts;
        for (int64_t i = 0; i < bits; i++) y[i] = (int16_t)(2 * y[i] + (d->b.u[i >> 3] >> (7 - (i & 7)) & 1));
    }
}
static void cp_free(CpNumbers *x) { free(x->firsts); for (int k = 0; k < 3; k++) { free(x->a[k]); free(x->own[k]); } *x = (CpNumbers){.firsts = NULL}; }
// How many blocks or groups there are from any of several starts on: the codes are read from one of them, and from another only until it is in step with that.
typedef struct { const CsOrder *o; const CsTable *t[2]; int to; } CpHow;       // o: groups of first numbers; else blocks with their numbers from 1 to `to`
typedef struct { int64_t left[256], count[256], all; int n; } CpSeen;           // the bits left after each of the first steps, and how many blocks there were by then
static int64_t cp_step(CsBits *b, const CpHow *h) {      // how many more; 0 if it is wrong
    if (h->o) {
        for (int j = 0; j < h->o->n; j++) { cs_fill(b); const int s = cs_symbol(b, h->t[h->o->table[j]]); if (s < 0) return 0; cs_number(b, s); }
        return 1;
    }
    for (int z = 1; z <= h->to; z++) {
        cs_fill(b);
        const int rs = cs_symbol(b, h->t[0]), q = rs >> 4, s = rs & 15;
        if (rs < 0) return 0;
        if (!s && q < 15) { const int64_t run = ((int64_t)1 << q) + (q ? (int64_t)(b->v >> (64 - q)) : 0); b->v <<= q; b->have -= q; return run; }
        z += q;
        if (z > h->to || (!s && z == h->to)) return 0;
        cs_number(b, s);
    }
    return 1;
}
static int64_t cp_all(const uint8_t *u, int64_t m, const CpHow *h, CpSeen *s) {      // all of it. Returns the bytes read
    CsBits b = {u, m, 0, 0, 0};
    int64_t count = 0;
    s->all = -1; s->n = 0;
    for (;;) {
        const int64_t more = cp_step(&b, h), left = cs_left(&b);
        if (!more || left < 0) return b.at;
        count += more;
        if (s->n < 256) { s->left[s->n] = left; s->count[s->n++] = count; }
        if (left < 8 && cp_ended(&b)) { s->all = count; return m; }
    }
}
enum { CP_WRONG = -1, CP_APART = -2 };
static int64_t cp_from(const uint8_t *u, int64_t m, const CpHow *h, const CpSeen *s) {     // from another start. CP_APART if it doesn't get in step with that one soon
    CsBits b = {u, m, 0, 0, 0};
    int64_t count = 0;
    for (int i = 0; i < s->n;) {
        const int64_t more = cp_step(&b, h), left = cs_left(&b);
        if (!more || left < 0) return CP_WRONG;
        count += more;
        if (left < 8 && cp_ended(&b)) return count;
        while (i < s->n && s->left[i] > left) i++;
        if (i < s->n && s->left[i] == left) return s->all < 0 ? CP_WRONG : s->all - s->count[i] + count;
    }
    return CP_APART;
}
// The same for each of the bytes at..at + CP_NEAR as a start, in a segment that ends at `end`.
static void cp_counts(CsFinder *f, CpData *d, int64_t at, int64_t end, const CpHow *h, int64_t count[CP_NEAR]) {
    enum { SEEN = 6 };
    CpSeen s[SEEN];                                       // what is in step with one that is wrong is wrong as well. A wrong start may give a whole number of blocks by chance
    int seen = 0;
    for (int k = 0; k < CP_NEAR; k++) count[k] = -1;
    if (!cp_load(d, at)) return;
    int64_t off = 0;
    for (int k = 0; k < CP_NEAR && at + k < end && f->budget > 0; k++) {
        if (k) { if (d->in[at + k - 1] == 255) continue; off++; }     // a 0 behind a 255 is no start
        const uint8_t *const u = d->b.u + off;
        const int64_t m = d->b.m - off;
        if (m < 1) return;
        int64_t c = CP_APART;
        for (int i = seen; i-- && i >= seen - SEEN && c == CP_APART;) c = cp_from(u, m, h, &s[i % SEEN]);
        if (c == CP_APART) { CpSeen *const new = &s[seen++ % SEEN]; f->budget -= 16 + cp_all(u, m, h, new); c = new->all; }
        count[k] = c > 0 ? c : -1;
    }
}
// The first numbers of each color in a pass of its own: their tables, where the codes may start and end, how many blocks there are from each start, and marks between table and codes.
typedef struct { CsTable t[3]; int64_t place[3], s[3], e[3], count[3][CP_NEAR]; int skip; } CpApart;
static int cp_three(CsFinder *f, CpData *d, int64_t start, int64_t end, CpApart *a) {         // the first is from start, the last table and end on. Returns whether there are three
    a->t[0] = f->t[f->have - 1]; a->place[0] = f->place[f->have - 1]; a->s[0] = start; a->e[0] = end; a->skip = 0;
    for (int k = 0; k < 3; k++) {
        if (k) {
            int len;
            if ((a->place[k] = cp_table(d->in, d->n, a->e[k - 1], 1, &a->t[k], &len)) < 0) return 0;
            int64_t s = a->place[k] + len;
            for (a->skip = 0; a->skip < 4 && d->in[s] == 255 && s + 2 < d->n && d->in[s + 1]; a->skip += 2) s += 2;
            a->s[k] = s;
            if ((a->e[k] = cp_end(d->in, d->n, s)) >= d->n) return 0;
        }
        cp_counts(f, d, a->s[k], a->e[k], &(CpHow){.o = &CS_ORDERS[CS_SINGLE], .t = {&a->t[k], &a->t[k]}}, a->count[k]);
    }
    return 1;
}
static int cp_apart(CpData *d, const CpApart *a, int far, CsNotes *c, CpNumbers *x) {         // the numbers, if codes start so far behind the tables. Returns whether they may
    const CsOrder *const one = &CS_ORDERS[CS_SINGLE];
    const int64_t n0 = a->count[0][far], n1 = a->count[1][far];
    if (n0 < CP_FEWEST || n1 < 4 || a->count[2][far] != n1 || n0 > 4 * n1 || n0 < n1 || n0 > cs_most(d->n - a->s[0], 1)) return 0;
    *c = (CsNotes){.at = a->s[0] + far, .groups = n1, .passes = 3};
    for (c->order = 0; c->order < CS_SINGLE && !cp_shape(c, n0); c->order++) c->across = 0;
    int right = c->order < CS_SINGLE;
    for (int k = 0; k < 3 && right; k++) {
        const int64_t at = a->s[k] + far, count = a->count[k][far];
        x->own[k] = got(malloc((size_t)count * 2 + 64));
        right = cp_load(d, at) && cp_firsts(d->b.u, d->b.m, one, (const CsTable *[2]){&a->t[k], &a->t[k]}, count, x->own[k]) == count;
        c->pass[k] = (CsPass){.at = at, .raw = a->e[k] - at, .color = k, .back = {at - a->place[k]}};
    }
    if (!right) cp_free(x);
    return right;
}
// The first numbers in groups, from those by color. Those of blocks that only fill up a group aren't in such passes. They are as their neighbors, which costs least.
static void cp_join(const CsNotes *c, CpNumbers *x) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    x->firsts = got(malloc((size_t)(c->groups * o->n) * 2 + 64));
    for (int k = 0; k < o->colors; k++) {
        const CpPlace p = cp_place(c, k);
        const int64_t wide = c->across * (k ? 1 : o->wide), high = cs_down(c) * (k ? 1 : o->high);
        for (int64_t by = 0; by < high; by++) for (int64_t bx = 0; bx < wide; bx++)
            x->firsts[cp_at(&p, bx, by) / 64] = x->own[k][(by < p.high ? by : p.high - 1) * p.wide + (bx < p.wide ? bx : p.wide - 1)];
    }
}
// Is a picture in passes behind the last table, which ends at `after`? Then its notes, and its numbers in f->x.
static int cs_passes(CsFinder *f, const uint8_t *in, int64_t n, int64_t after, CsNotes *c) {
    if (f->have < 1 || !(f->t[f->have - 1].may & 1)) return 0;
    CsTable t;
    int64_t place = -1, start = -1;
    int len = 0;
    // The second pass is behind the first, with its own table. If there is none, neither is this.
    for (int64_t s = after, e = -1; s < after + CP_NEAR && s + 64 < n && place < 0; s++) {
        if (in[s] == 255 && in[s + 1]) { e = -1; s++; continue; }
        if (e >= 0) continue;
        e = cp_end(in, n, s);
        if (e - s >= CP_FEWEST / 16 && (place = cp_table(in, n, e, 5, &t, &len)) >= 0) start = s;
    }
    if (place < 0) return 0;
    const int64_t end = cp_end(in, n, start);
    CpData d = {.in = in, .n = n, .from = -1}, first = d;
    CpNumbers x = {.firsts = NULL}, now = {.firsts = NULL};
    d.b.u = got(malloc((size_t)n + 32)); first.b.u = got(malloc((size_t)n + 32));
    memset(c, 0, sizeof *c);
    int whole = 0, apart = 0;
    if (t.may & 1) {
        CpApart *const three = got(malloc(sizeof *three));
        const int are = cp_three(f, &d, start, end, three);
        for (int far = 0; far < CP_NEAR && are && !whole; far++) {       // a start that is a little early may fit these three. Only the right one fits those behind them
            CsNotes one;
            if (!cp_apart(&d, three, far, &one, &now)) continue;
            whole = cp_follow(&d, f, &one, &now, three->skip + far, 0);
            if (one.passes > c->passes) { *c = one; cp_free(&x); x = now; now = (CpNumbers){.firsts = NULL}; }
            cp_free(&now);
        }
        free(three);
        if (c->passes) {
            cp_more(&d, c, &x);
            cp_choose(c, &x, (1 << CS_SINGLE) - 1);
            cp_join(c, &x);
            apart = 1;
        }
    }
    // How many groups the first pass has, for each order of colors and each start.
    int64_t groups[CS_IN_PASSES][CP_NEAR];
    int read = 0;
    int64_t each[CP_NEAR];                                 // how many numbers there are if they all have the same table. That holds for any order of colors
    CpHow how[CS_IN_PASSES];
    for (int k = 0; k < CS_IN_PASSES && !apart && t.may & 4; k++) {
        const CsOrder *const o = &CS_ORDERS[k];
        const int two = o->table[o->n - 1];
        how[k] = (CpHow){.o = o, .t = {&f->t[f->have - 1 - (two && f->have > 1)], &f->t[f->have - 1]}};
        for (int i = 0; i < CP_NEAR; i++) groups[k][i] = -1;
        if (how[k].t[0] == how[k].t[1]) {
            if (!read++) cp_counts(f, &first, start, end, &(CpHow){.o = &CS_ORDERS[CS_SINGLE], .t = {how[k].t[0], how[k].t[0]}}, each);
            for (int i = 0; i < CP_NEAR; i++) if (each[i] > 0 && each[i] % o->n == 0) groups[k][i] = each[i] / o->n;
        } else if (how[k].t[0]->may & 1) cp_counts(f, &first, start, end, &how[k], groups[k]);
    }
    // Where the codes start can't be seen, as a start that is a little early mostly gives some blocks too many. But all passes have them equally far behind their tables, and only
    // the right one fits them all. Whichever fits most of them is taken.
    int64_t s = place + len;
    while (s < place + len + 4 && in[s] == 255 && s + 1 < n && in[s + 1]) s += 2;
    const int64_t last = cp_end(in, n, s);
    for (size_t i = 0; i < sizeof CP_TO && !whole && f->budget > 0 && last < n && !apart && t.may & 4; i++) {
        int64_t blocks[CP_NEAR];
        cp_counts(f, &d, s, last, &(CpHow){.t = {&t}, .to = CP_TO[i]}, blocks);
        for (int far = 0; far < CP_NEAR && !whole; far++) for (int order = 0; order < CS_IN_PASSES && blocks[far] >= CP_FEWEST && !whole; order++) for (int k = 0; k < CP_NEAR && !whole; k++) {
            const CsOrder *const o = &CS_ORDERS[order];
            const int64_t have = blocks[far], all = groups[order][k], at = start + k;
            const int in_one = o->wide * o->high;
            if (all < 1 || all * in_one < have || all * in_one > 2 * have + 8 || (in_one == 1 && all != have) || all > cs_most(n - start, o->n)) continue;
            int again = 0;
            for (int j = 0; j < k; j++) again |= groups[order][j] == all;
            if (again) continue;
            CsNotes is = {.at = at, .order = order, .groups = all, .passes = 1};
            if (!cp_shape(&is, have)) continue;
            is.pass[0] = (CsPass){.at = at, .raw = end - at, .color = 3};
            for (int j = 0; j < 2; j++) if (!j || how[order].t[0] != how[order].t[1]) is.pass[0].back[j] = at - f->place[how[order].t[j] - f->t];
            for (int late = 0, reached = 3; late < 2 && !whole && reached > 2; late++) {
                CsNotes one = is;
                whole = cp_follow(&d, f, &one, &now, (int)(s - place) - len + far, late);
                reached = one.passes;
                if (one.passes > c->passes) { *c = one; cp_free(&x); x = now; now = (CpNumbers){.firsts = NULL}; }
                cp_free(&now);
            }
        }
    }
    int found = c->passes > 1;
    if (found && !apart) {
        const int64_t all = c->groups * CS_ORDERS[c->order].n;
        x.firsts = got(malloc((size_t)all * 2 + 64));
        found = cp_load(&first, c->at) && cp_firsts(first.b.u, first.b.m, &CS_ORDERS[c->order], how[c->order].t, c->groups, x.firsts) == c->groups;
        if (found) { cp_more(&d, c, &x); cp_choose(c, &x, 1 << c->order); }
    }
    if (found) {
        // All together, in groups as they take turns.
        const CsOrder *const o = &CS_ORDERS[c->order];
        const int64_t all = c->groups * o->n;
        free(f->x.x);
        int16_t *const y = f->x.x = got(calloc((size_t)all, 128));
        f->x.room = all;
        for (int k = 0; k < o->colors; k++) {
            const CpPlace p = cp_place(c, k);
            int largest = 0;                              // the coder takes numbers of up to 10 bits, as there are in other pictures
            for (int64_t i = 0; i < 64 * x.blocks[k]; i++) largest |= abs(x.a[k][i]);
            found &= largest < 1024;
            for (int64_t i = 0; i < x.blocks[k]; i++) memcpy(y + cp_at(&p, i % p.wide, i / p.wide), x.a[k] + 64 * i, 128);
            free(x.a[k]); x.a[k] = NULL;
        }
        for (int64_t i = 0; i < all; i++) { y[64 * i] = x.firsts[i]; found &= abs(x.firsts[i]) <= CS_DEEPEST; }
        // Each has to come out as it was.
        const CsPass *const e = &c->pass[c->passes - 1];
        c->raw = e->at + e->raw - c->at;
        for (int k = 0; k < c->passes && found; k++) {
            const CsPass *const q = &c->pass[k];
            CsTable w[2];
            found = cp_tables(in + q->at, q->at, c, k, w) && cp_write(d.b.u, n, c, k, w, y) == q->raw && !memcmp(d.b.u, in + q->at, (size_t)q->raw);
            if (SWITCH("FAST_DEBUG") && !found) fprintf(stderr, "  pass %d of %d isn't as it was\n", k, c->passes);
        }
        if (SWITCH("FAST_DEBUG") && found) { fprintf(stderr, "  passes"); for (int k = 0; k < c->passes; k++) fprintf(stderr, " %d:%d-%d%s", c->pass[k].color, c->pass[k].from, c->pass[k].to, c->pass[k].more ? "+" : ""); fprintf(stderr, "\n"); }
        if (found) { f->budget += 4 * c->raw + (1 << 15); cs_lists(f, in, c); }
    }
    cp_free(&x);
    free(d.b.u); free(d.b.mark); free(first.b.u); free(first.b.mark);
    return found;
}
