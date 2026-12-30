// Drawings held as blocks of cosines (cosines.h): paper and ink, and blocks that come again.
#pragma once

// ---------------------------------------------------------------- from coarse to fine
// A photograph has few of the finer numbers, and those that it has are best foretold from the still finer ones, so cs_block() goes from the last number to the first. A drawing is made of
// paper and ink, two levels with sharp edges between them, and has nearly all 63 numbers. There the coarse ones foretell the fine ones, with size and sign: turned back into the 64 points,
// they give a blurred picture of the block. If each point is set to the level it is nearer to, and the outcome is turned into cosines again, its finer numbers are a good guess at those
// that are still to come. The coarser ones no longer agree then, though they are known. So they are put back, and the points are set to two levels once more.
//
// This is for the blocks whose last number is far back. Where there are few, a drawing's blocks are no different, and since the last one is told first, both sides know which way to go.
//
// All of it is done in whole numbers that wrap around, so every version finds the same, for damaged input too. A point has 4096 steps to a step of brightness.
enum { DW_ZONES = 6, DW_FAR = 8, DW_L = CS_LEVELS, DW_LONG = 40 };        // DW_LONG: with this last number or a later one, a block goes from coarse to fine
typedef struct {
    CsRow within[2][64][CS_PARTS][DW_L], tail[2][8][CS_PARTS][64];                                      // by the numbers around it in the block; by where the last one is
    CsRow own[2][DW_ZONES][CS_PARTS][DW_L][DW_FAR], usual[2][DW_ZONES][CS_PARTS][DW_L][DW_FAR];         // by the guess with the block's own two levels, with those that are usual
    CsRow cut[2][DW_ZONES][CS_PARTS][DW_L][DW_L], place[2][64][CS_PARTS][DW_L];                         // by what lies beyond the usual levels; and the usual guess at each place
    CsRow beside[2][DW_ZONES][CS_PARTS][DW_L][16];                                                      // the own guess with the two numbers before
    Ctr s_own[2][DW_ZONES][DW_FAR][2 * DW_L], s_usual[2][DW_ZONES][DW_FAR][2 * DW_L], s_cut[2][DW_ZONES][2 * DW_L], s_all[2][DW_ZONES][512], s_edge[2][DW_ZONES][2 * DW_L];     // signs
    Ctr s_size[2][DW_ZONES][12][2 * DW_L];
    Ctr low[2][64][12][4], l_own[2][DW_ZONES][12][4][16], l_usual[2][DW_ZONES][12][4][16], l_cut[2][DW_ZONES][12][4][16];                                                       // lower bits
    CsW w[2][32][CS_PARTS];
    float w_low[2][12][8], w_sign[2][DW_ZONES][8];
    int32_t hi[3], lo[3];                                // the two levels that are usual here, by color
} Drawn;
static int16_t DW_COS[64][64] __attribute__((aligned(64)));        // cosine i at a point, times 4096
static int16_t DW_KNOWN[64][64][64] __attribute__((aligned(64)));  // by z: what a single point becomes at all 64 if only the numbers before z are kept, times 2048
static void dw_tables(void) {                             // several threads may ask for them at once
#pragma omp critical(drawn)
    if (!DW_COS[0][0]) {
        static const int32_t H[9] = {4096, 4017, 3784, 3406, 2896, 2276, 1567, 799, 0};      // the cosine of k / 16 of half a turn, times 4096
        for (int i = 0; i < 64; i++) for (int j = 0; j < 64; j++) {
            int64_t v = 1;
            for (int d = 0; d < 2; d++) {
                const int u = d ? i >> 3 : i & 7, x = d ? j >> 3 : j & 7, a = (2 * x + 1) * u & 31, b = a > 16 ? 32 - a : a;
                v *= u ? b > 8 ? -H[16 - b] : H[b] : H[4];
            }
            DW_COS[i][j] = (int16_t)((v + (1 << 13)) >> 14);  // each of the two has a half with it
        }
        static int32_t sum[64][64];
        memset(sum, 0, sizeof sum);
        for (int z = 0; z < 64; z++) for (int a = 0; a < 64; a++) {
            const int16_t *const s = DW_COS[CS_ORDER[z]];
            for (int b = 0; b < 64; b++) { DW_KNOWN[z][a][b] = (int16_t)(sum[a][b] >> 13); sum[a][b] += (int32_t)s[a] * s[b]; }
        }
    }
}
static void dw_new(Drawn *m) {
    Ctr *const c = (Ctr *)m;
    for (size_t i = 0; i < offsetof(Drawn, w) / sizeof(Ctr); i++) c[i] = CTR_INIT;
    float *const w = (float *)m->w;
    const size_t n = (offsetof(Drawn, hi) - offsetof(Drawn, w)) / sizeof(float), one = sizeof m->w / sizeof(float);
    for (size_t i = 0; i < n; i++) w[i] = i < one ? i / 4 % 8 < CS_IN_ ? 0.25f : 0 : i % 8 < CS_IN_ ? 0.25f : 0;
    for (int k = 0; k < 3; k++) { m->hi[k] = 127 * 4096; m->lo[k] = -128 * 4096; }
}
static inline int32_t dw_minus(int32_t a, int32_t b) { return (int32_t)((uint32_t)a - (uint32_t)b); }
static inline void dw_nearer(int32_t *a, int32_t b) { *a = (int32_t)((uint32_t)*a + (uint32_t)(dw_minus(b, *a) / 8)); }
// The two levels of a block, the means of the points above and below the middle, and how far the points are from them, in 64ths of the distance between the two
typedef struct { int32_t hi, lo, mid, between; int off; } DwLook;
static inline __attribute__((always_inline)) DwLook dw_look(const int32_t *t) {
    int32_t hi = t[0], lo = t[0], n = 0;
    for (int j = 1; j < 64; j++) { hi = t[j] > hi ? t[j] : hi; lo = t[j] < lo ? t[j] : lo; }
    DwLook l = {.mid = (int32_t)(((int64_t)hi + lo) >> 1)};
    uint32_t up = 0, all = 0, off = 0;
    for (int j = 0; j < 64; j++) { const int32_t on = -(t[j] > l.mid), v = t[j] >> 5; n -= on; up += (uint32_t)(v & on); all += (uint32_t)v; }
    l.hi = n ? (int32_t)up / n * 32 : l.mid; l.lo = (int32_t)(all - up) / (64 - n) * 32;        // the lowest point is never above the middle
    for (int j = 0; j < 64; j++) { const int32_t d = dw_minus(t[j] > l.mid ? l.hi : l.lo, t[j]); off += (d < 0 ? 0u - (uint32_t)d : (uint32_t)d) >> 6; }
    l.between = dw_minus(l.hi, l.lo);
    l.off = l.between >= 4096 ? (int)(((uint64_t)off * 64) / (uint32_t)l.between) : 64;
    return l;
}
// Which of the points are above `mid`, a bit for each
static inline __attribute__((always_inline)) uint64_t dw_above(const int32_t *t, int32_t mid) {
    uint64_t on = 0;
#if defined(__AVX512F__) && !defined(DC_PLAIN)
    for (int j = 0; j < 4; j++) on |= (uint64_t)_mm512_cmpgt_epi32_mask(_mm512_load_si512(t + 16 * j), _mm512_set1_epi32(mid)) << 16 * j;
#elif defined(__AVX2__) && !defined(DC_PLAIN)
    for (int j = 0; j < 8; j++) on |= (uint64_t)(uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_load_si256((const __m256i *)(t + 8 * j)), _mm256_set1_epi32(mid)))) << 8 * j;
#else
    for (int j = 0; j < 64; j++) on |= (uint64_t)(t[j] > mid) << j;
#endif
    return on;
}
// The points with what `at` would be if it were set to its two levels, but for the numbers before z, which are as they are. A single point is its share in the known numbers and the rest
// of it, and since the first number is among them, those of all 64 are 1 and 0: so either level's points will do, and the fewer are taken.
static inline __attribute__((always_inline)) void dw_again(int32_t *to, const int32_t *t, const int32_t *at, int32_t mid, int32_t between, int z) {
    int16_t v[64] __attribute__((aligned(64)));
    uint64_t on = dw_above(at, mid);
    const int few = __builtin_popcountll(on) <= 32;
    if (!few) on = ~on;
    for (int j = 0; j < 64; j++) v[j] = (int16_t)((on >> j & 1) * 2048);
    const int16_t (*const known)[64] = DW_KNOWN[z];
    for (; on; on &= on - 1) { const int16_t *const k = known[__builtin_ctzll(on)]; for (int i = 0; i < 64; i++) v[i] = (int16_t)(v[i] - k[i]); }
    const int32_t d = (between >> 8) * (few ? 1 : -1);
    for (int j = 0; j < 64; j++) to[j] = (int32_t)((uint32_t)t[j] + (uint32_t)((int32_t)((uint32_t)d * (uint32_t)(int32_t)v[j]) >> 3));
}
// A sum over the points as a guess at number i, 128 times, in the steps it is rounded to
static inline int dw_say(int64_t sum, uint32_t inverse) {
    const int64_t v = sum >> 17;
    return cs_rounded((uint32_t)(int32_t)(v < -(1 << 29) ? -(1 << 29) : v > 1 << 29 ? 1 << 29 : v), inverse);
}
static inline int dw_level(int e) { return cs_level((abs(e) + 32) >> 6); }
// Where the guess lies, seen from the middle of what is still possible, in quarters of what the next bit decides
static inline int dw_at(int v, int half, int b) { const int d = (v - half * 128) >> (b + 5); return d < -8 ? 0 : d > 7 ? 15 : d + 8; }
static void dw_block(Drawn *m, Coder *c, const CsPlane *p, int16_t *x, int past, CsEdges *edges) {
    static const uint8_t FAR[24] = {0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 7};
    const int k = p->color > 0;
    const int32_t hi = m->hi[p->color], lo = m->lo[p->color], mid = (int32_t)(((int64_t)hi + lo) >> 1);
    int32_t now[64] __attribute__((aligned(64))), t[64] __attribute__((aligned(64))), t1[64] __attribute__((aligned(64)));       // the points; as last looked at; and set to two levels
    const uint32_t first = (uint32_t)(x[0] * p->step[0]) * (uint32_t)DW_COS[0][0];
    for (int j = 0; j < 64; j++) now[j] = (int32_t)first;
    int16_t in[120] = {0};
    int seen = 0;
    DwLook look, own;
    for (int z = 1; z <= past; z++) {
        const int i = CS_ORDER[z], u = i & 7, v = i >> 3, q = v * 10 + u + 22, zone = CS_ZONE[i], edge = !v || !u, n = abs(x[i]), size = c->dec ? 0 : cs_size(n);
        const int16_t *const s = DW_COS[i];
        if (z & 1) {                                     // every second number: each waits for the last then. It costs 0.9% and saves a third of the time
            memcpy(t, now, sizeof t);
            look = dw_look(t);
            dw_again(t1, t, t, look.mid, look.between, z);
            own = dw_look(t1);
        }
        int32_t s1 = 0, s2 = 0;
        uint32_t s3 = 0;
        for (int j = 0; j < 64; j++) { s1 += t1[j] > own.mid ? s[j] : 0; s2 += t[j] > mid ? s[j] : 0; }
        for (int j = 0; j < 64; j++) { const int32_t d = t[j] > hi ? dw_minus(hi, t[j]) : t[j] < lo ? dw_minus(lo, t[j]) : 0; s3 += (uint32_t)(d >> 6) * (uint32_t)(int32_t)s[j]; }
        const int e1 = dw_say((int64_t)own.between * s1, p->inverse[i]), e2 = dw_say((int64_t)dw_minus(hi, lo) * s2, p->inverse[i]), e3 = dw_say((int64_t)(int32_t)s3 * 64, p->inverse[i]);
        const int l1 = dw_level(e1), l2 = dw_level(e2), l3 = dw_level(e3), ci = cs_level(in[q]), far = FAR[own.off < 23 ? own.off : 23];
        const int before = (u ? abs(x[i - 1]) : 0), above = (v ? abs(x[i - 8]) : 0), two = (before < 3 ? before : 3) * 4 + (above < 3 ? above : 3);
        const int set = zone + 8 * (seen < 1 ? 0 : seen < 4 ? 1 : seen < 12 ? 2 : 3);
        int g = 0;
        for (int part = 0; part < CS_PARTS; part++) {
            CsRow *const to[7] = {&m->beside[k][zone][part][l1][two], &m->within[k][i][part][ci], &m->tail[k][z / 8][part][past], &m->own[k][zone][part][l1][far],
                                  &m->usual[k][zone][part][l2][far], &m->cut[k][zone][part][l3][ci], &m->place[k][i][part][l2]};
            g = part * 4 + cs_four(c, size - part * 4, !part && z == past, to, 7, &m->w[k][set][part]);        // the last one isn't 0
            if (g < part * 4 + 4) break;
        }
        if (!g) { x[i] = 0; continue; }
        seen++;
        const int b11 = g < 11 ? g : 11, e = edge ? cs_rounded(v ? edges->side[v] : edges->up[u], p->inverse[i]) : 0;
        #define HALF(l) ((l) < 2 ? 0 : (l) < 5 ? 1 : (l) < 8 ? 2 : 3)
        Ctr *const as[5] = {&m->s_own[k][zone][far][2 * l1 + (e1 < 0)], &m->s_usual[k][zone][far][2 * l2 + (e2 < 0)], &m->s_cut[k][zone][2 * l3 + (e3 < 0)],
                            &m->s_all[k][zone][(HALF(l1) * 2 + (e1 < 0)) * 64 + (HALF(l2) * 2 + (e2 < 0)) * 8 + HALF(l3) * 2 + (e3 < 0)],
                            edge ? &m->s_edge[k][zone][2 * dw_level(e) + (e < 0)] : &m->s_size[k][zone][b11][2 * l1 + (e1 < 0)]};
        #undef HALF
        const int minus = cs_mix(c, x[i] < 0, as, 5, m->w_sign[k][zone]), g1 = minus ? -e1 : e1, g2 = minus ? -e2 : e2, g3 = minus ? -e3 : e3;
        int r = 1;
        for (int b = g - 2; b >= 0; b--) {
            const int nth = g - 2 - b, half = (2 * r + 1) << b;
            if (nth > 3) { r = r << 1 | code(c, n >> b & 1, 2048); continue; }
            Ctr *const to[4] = {&m->low[k][i][b11][nth], &m->l_own[k][zone][b11][nth][dw_at(g1, half, b)], &m->l_usual[k][zone][b11][nth][dw_at(g2, half, b)], &m->l_cut[k][zone][b11][nth][dw_at(g3, half, b)]};
            r = r << 1 | cs_mix(c, n >> b & 1, to, 4, m->w_low[k][b11]);
        }
        const int y = minus ? -r : r;
        x[i] = (int16_t)y;
        in[q + 1] = (int16_t)(in[q + 1] + 2 * r); in[q + 10] = (int16_t)(in[q + 10] + 2 * r);
        in[q + 11] = (int16_t)(in[q + 11] + r); in[q + 2] = (int16_t)(in[q + 2] + r); in[q + 20] = (int16_t)(in[q + 20] + r);
        const uint32_t ys = (uint32_t)(y * p->step[i]), root = (uint32_t)CS_ROOT * ys;
        if (v) edges->up[u] -= root;
        if (u) edges->side[v] -= root;
        for (int j = 0; j < 64; j++) now[j] = (int32_t)((uint32_t)now[j] + ys * (uint32_t)(int32_t)s[j]);
    }
    look = dw_look(now);
    if (look.between > 30 * 4096 && look.off < 17) { dw_nearer(&m->hi[p->color], look.hi); dw_nearer(&m->lo[p->color], look.lo); }
}
// Which way a picture is to go. In drawings the points of a busy block are 1 to 5 64ths of the distance between its two levels away from them, in photographs 12 to 18, and up to 11 it is
// better to go from coarse to fine: so it was with 81 of 82 pictures. x: the numbers of n blocks of the first color, one every `every`.
static int dw_drawn(const int16_t *x, int64_t n, int64_t every, const uint8_t *step) {
    int64_t off = 0, all = 0;
    if (!step) return 0;                                 // without the steps, the points are wrong
    for (int64_t k = 0; k < n; k++, x += 64 * every) {
        int32_t t[64] __attribute__((aligned(64))) = {0};
        int nz = 0;
        for (int z = 0; z < 64; z++) if (x[CS_ORDER[z]]) {
            const int16_t *const s = DW_COS[CS_ORDER[z]];
            const uint32_t y = (uint32_t)(x[CS_ORDER[z]] * step[z]);
            nz += z > 0;
            for (int j = 0; j < 64; j++) t[j] = (int32_t)((uint32_t)t[j] + y * (uint32_t)(int32_t)s[j]);
        }
        if (nz) { const int counts = nz < 4 ? nz + 2 : nz; off += (int64_t)counts * (nz < 4 ? 12 : dw_look(t).off); all += counts; }        // three numbers say nothing about levels
    }
    return off < 11 * all;
}

// ---------------------------------------------------------------- blocks that come again
// Of the busy blocks of a drawing, a fifth to a half are the same as one before, in all 64 numbers: grid lines, borders, letters. Which one mostly follows from the blocks to the left and
// above: it is the one that came after these two when they last came together. If it isn't, it is said by how far back it is among those that were new or said so.
typedef struct {
    int32_t *id;                                         // for each block, where the first is that is the same
    int32_t *where, *next;                               // by the numbers, where they were last; and by the two blocks beside it
    int32_t *list, *listed;                              // the busy ones; and where in that list a block is, by its id
    int64_t n;
    int mask, past, past2;
    int32_t as; Ctr *silent;                             // the block that the two beside it point to, if that wasn't asked, and what learns from it
    Ctr as_next[2][2][8], again[2][4], far[32], top[33][4];
} DwSeen;
enum { DW_SLOTS = 256 };
static void dw_seen_new(DwSeen *d, const CsPlane *p) {
    const size_t all = (size_t)((p->wide + 2) * (p->high + 1));
    size_t slots = DW_SLOTS;
    while (slots < all) slots *= 2;
    memset(d, 0, sizeof *d);
    d->mask = (int)slots - 1;
    d->id = got(calloc(all, 4)); d->list = got(calloc(all, 4)); d->listed = got(calloc(all, 4)); d->where = got(calloc(slots, 4)); d->next = got(calloc(slots, 4));
    Ctr *const c = &d->as_next[0][0][0];
    for (size_t i = 0; i < (sizeof *d - offsetof(DwSeen, as_next)) / sizeof *c; i++) c[i] = CTR_INIT;
}
static void dw_seen_done(DwSeen *d) { free(d->id); free(d->where); free(d->next); free(d->list); free(d->listed); }
static inline uint32_t dw_hash(const int16_t *x) {
    uint64_t h = 0, v[16];
    memcpy(v, x, sizeof v);
    for (int i = 0; i < 16; i++) { h = (h ^ v[i]) * 0x9e3779b97f4a7c15u; h ^= h >> 29; }
    return (uint32_t)(h >> 32);
}
static inline int dw_alike(const CsPlane *p, int64_t a, int64_t b) { return !memcmp(p->x + 64 * a, p->x + 64 * b, 128); }
// Is the block at `at` the same as one before? Then no more needs to be said, and 1 is returned.
static int dw_same(DwSeen *d, Coder *c, const CsPlane *p, int64_t at) {
    const int32_t l = d->id[at - 1], a = d->id[at - p->row];
    int32_t *const next = &d->next[((uint32_t)l * 0x9e3779b1u ^ (uint32_t)a * 0x85ebca6bu) >> 7 & (uint32_t)d->mask];
    const int64_t as = *next;
    const int k = p->color > 0;
    int64_t from = 0;
    *next = (int32_t)at;
    if (as && d->id[as - 1] == l && d->id[as - p->row] == a) {
        // An empty block is as cheap by itself, unless this is nearly sure. It learns all the same, see dw_note().
        Ctr *const says = &d->as_next[k][p->past[as] > 0][d->past];
        if (!p->past[as] && ctr_p(*says) < 3700) { d->silent = says; d->as = (int32_t)as; }
        else {
            const int same = cs_bit(c, !c->dec && dw_alike(p, as, at), says);
            d->past = (d->past * 2 + same) & 7;
            if (same) from = as;
        }
    }
    if (!from && d->n) {
        int64_t far = 0;
        if (!c->dec) {
            const int64_t w = d->where[dw_hash(p->x + 64 * at) & (uint32_t)d->mask];
            if (w && dw_alike(p, w, at) && d->listed[d->id[w]]) far = d->n + 1 - d->listed[d->id[w]];
        }
        const int again = cs_bit(c, far > 0, &d->again[k][d->past2]);
        d->past2 = (d->past2 * 2 + again) & 3;
        if (again) {
            const int size = c->dec ? 0 : 31 - __builtin_clz((unsigned)far);
            int node = 1;
            for (int b = 4; b >= 0; b--) node = node << 1 | cs_bit(c, size >> b & 1, &d->far[node]);
            const int g = node - 32;
            int64_t r = 1;
            for (int b = g - 1; b >= 0; b--) r = r << 1 | (g - 1 - b < 2 ? cs_bit(c, (int)(far >> b & 1), &d->top[g][r & 3]) : code(c, (int)(far >> b & 1), 2048));
            if (r > d->n) { c->ip = c->inlen + 64; r = 1; }        // damaged: see coder_over()
            from = d->list[d->n - r];
            d->list[d->n++] = (int32_t)from; d->listed[d->id[from]] = (int32_t)d->n;
        }
    }
    if (!from) return 0;
    d->silent = NULL;
    if (c->dec) memcpy(p->x + 64 * at, p->x + 64 * from, 128);
    d->id[at] = d->id[from]; p->past[at] = p->past[from];
    return 1;
}
// After a block that was coded by its numbers
static void dw_note(DwSeen *d, const CsPlane *p, int64_t at) {
    int32_t *const w = &d->where[dw_hash(p->x + 64 * at) & (uint32_t)d->mask];
    const int same = *w && dw_alike(p, *w, at);
    if (d->silent) { const int as = dw_alike(p, d->as, at); ctr_upd(d->silent, as, CS_MOST); d->past = (d->past * 2 + as) & 7; d->silent = NULL; }
    d->id[at] = same ? d->id[*w] : (int32_t)at;
    *w = (int32_t)at;
    int some = 0;
    for (int i = 1; i < 64; i++) some += p->x[64 * at + i] != 0;
    if (some >= 3 && !same) { d->list[d->n++] = (int32_t)at; d->listed[at] = (int32_t)d->n; }
}
// Whether that pays: one in 64 of the busy blocks has to come again. x: as above.
static int dw_copies(const int16_t *x, int64_t n, int64_t every) {
    enum { SLOTS = 1 << 14 };
    uint32_t *const was = got(calloc(SLOTS, sizeof *was));
    int64_t busy = 0, again = 0;
    for (int64_t k = 0; k < n; k++, x += 64 * every) {
        int nz = 0;
        for (int i = 1; i < 64; i++) nz += x[i] != 0;
        if (nz < 4) continue;
        const uint32_t h = dw_hash(x) | 1;
        busy++; again += was[h >> 18] == h; was[h >> 18] = h;
    }
    free(was);
    return again > 4 && again * 64 > busy;
}
