// The packer for vid.h. Nothing in here has to be the same on another machine, but it gives the same bytes for any number of threads.
#pragma once
#include "vid.h"
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=fast")
#ifdef __clang__
#pragma clang fp contract(fast) reassociate(off)
#endif

static struct { int sets, its, re, lam, idle, go; double gain, keep, life, more, ridge, smooth, new_bits, on_bits, time_bits; double floor; int look, again, second, say, each, each1, part, parts, few, fewer, learn, places_units; double sure, places, places_each, places_worth, places_bits, others, round, margin, move; } VO = {.few = V_FEW, .fewer = V_FEWER, .each = 16, .each1 = 8, .part = 1024, .parts = 16, .sets = 40, .its = 4, .re = 2, .lam = 4, .idle = 8, .go = 3, .gain = 0.5, .smooth = 6, .keep = 0.4, .life = 2, .more = 2, .ridge = 1e-5, .floor = 0.2, .look = 768, .again = 32, .second = 2, .sure = 0.008, .new_bits = 7, .on_bits = 1.5, .time_bits = 0.001, .learn = 16, .places_units = 64, .places = 0.008, .places_each = 0.0005, .places_worth = 0.005, .places_bits = 1000, .others = 0.01, .round = 0.03, .margin = 2, .move = 1};

// The loops over rows are tasks for the threads of one team, so each ends as soon as its rows are done. With a parallel loop for each, all threads had to show up at its end, those included that did
// nothing and had no processor because other programs had it: then 16 threads took longer than one. (libgomp shares nothing if there are more than 64 tasks for each thread.)
#define V_SHARE _Pragma("omp taskloop num_tasks(16 * threads) default(shared) if (threads > 1)")

// ---------------------------------------------------------------- vectors
enum { V_ROWS = 8 };                                     // of units, which are done one after the other
enum { VP_W = V_UNIT + 2, VP_ST = 32 };                  // a unit with a sample more on each side
// Samples of the frame before from (x8, y8) on, in eighths of a pixel, times 1 << fine: w x h of them, and by the simple filter also those one further on each side
static inline __attribute__((always_inline)) void v_beside_(const VPlane *p, const uint16_t *s, int x8, int y8, int fine, int16_t *restrict mid, int16_t *restrict all, const int w, const int h) {
    const int x = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - w - 2) - 1, y = (y8 >> 3) - 1, fx = x8 & 7, fy = y8 & 7; const int8_t *const a = VF[fx], *const b = VF[fy];
    const uint16_t *l[V_UNIT + 3]; int16_t t[V_UNIT + 3][V_UNIT + 2]; const int16_t gx = (int16_t)(fx << 12), gy = (int16_t)(fy << 12);
    for (int j = 0; j < h + 3; j++) l[j] = s + (int64_t)v_clamp(y + j, 0, p->H - 1) * p->st + x;
    for (int j = 0; j < h + 3; j++) for (int o = 0; o <= 2; o += 2) for (int i = o; i < o + w; i++) { const int16_t u = (int16_t)(l[j][i] << fine), v = (int16_t)(l[j][i + 1] << fine), d = (int16_t)(v - u); t[j][i] = (int16_t)(u + (((d * gx >> 14) + 1) >> 1)); }
    for (int j = 0; j < h + 2; j++) for (int o = 0; o <= 2; o += 2) for (int i = o; i < o + w; i++) { const int16_t u = t[j][i], d = (int16_t)(t[j + 1][i] - u); all[j * VP_ST + i] = (int16_t)(u + (((d * gy >> 14) + 1) >> 1)); }
    int32_t f[V_UNIT + 3][V_UNIT]; const int down = 10 - fine, half = 1 << down >> 1;
    for (int j = 0; j < h + 3; j++) for (int i = 0; i < w; i++) f[j][i] = a[0] * l[j][i] + a[1] * l[j][i + 1] + a[2] * l[j][i + 2] + a[3] * l[j][i + 3];
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) { const int v = (b[0] * f[j][i] + b[1] * f[j + 1][i] + b[2] * f[j + 2][i] + b[3] * f[j + 3][i] + half) >> down; mid[j * w + i] = (int16_t)(v < 0 ? 0 : v > 32767 ? 32767 : v); }
}
// For the search in quarters of a pixel: nine places around c, in each direction so many quarters apart, which share what they can. Returns the least cost, and its vector in c
static inline __attribute__((always_inline)) void v_across(const VPlane *p, const uint16_t *s, int x8, int y, int lines, int32_t (*restrict t)[V_UNIT], const int w) {
    const int x = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - w - 2) - 1; const int8_t *const a = VF[x8 & 7]; const int a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    for (int j = 0; j < lines; j++) { const uint16_t *restrict l = s + (int64_t)v_clamp(y + j, 0, p->H - 1) * p->st + x; for (int i = 0; i < w; i++) t[j][i] = a0 * l[i] + a1 * l[i + 1] + a2 * l[i + 2] + a3 * l[i + 3]; }
}
static inline __attribute__((always_inline)) uint32_t v_differs(const int32_t (*restrict t)[V_UNIT], const int8_t *b, const uint16_t *restrict q, int64_t st, int ff, const int w, const int h) {
    const int b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], half = 1024 >> ff >> 1; uint32_t s = 0;
    for (int j = 0; j < h; j++, q += st) for (int i = 0; i < w; i++) s += (uint32_t)abs((q[i] << ff) - ((b0 * t[j][i] + b1 * t[j + 1][i] + b2 * t[j + 2][i] + b3 * t[j + 3][i] + half) >> (10 - ff)));
    return s;
}
static inline int v_mvcost(int x, int y) { return ilog2u((uint32_t)abs(x)) + ilog2u((uint32_t)abs(y)); }
static inline __attribute__((always_inline)) int64_t v_around_(const VPlane *p, const uint16_t *now, const uint16_t *was, int x0, int y0, VMv *at, int step, int64_t best, int64_t lam, int ff, const int w, const int h) {
    const VMv c = *at; const int from = (y0 << 3) + (c.y - step) * 2, to = from + 4 * step; int32_t t[3][V_UNIT + 5][V_UNIT];
    for (int u = 0; u < 3; u++) v_across(p, was, (x0 << 3) + (c.x + (u - 1) * step) * 2, (from >> 3) - 1, (to >> 3) - (from >> 3) + h + 3, t[u], w);
    for (int v = -1; v <= 1; v++) for (int u = -1; u <= 1; u++) {
        if (step == 1 && !u && !v) continue;
        const VMv m = {(int16_t)(c.x + u * step), (int16_t)(c.y + v * step)}; const int y8 = (y0 << 3) + m.y * 2;
        const int64_t cost = (int64_t)v_differs((const int32_t (*)[V_UNIT])t[u + 1] + ((y8 >> 3) - (from >> 3)), VF[y8 & 7], now + (int64_t)y0 * p->st + x0, p->st, ff, w, h) + (lam * v_mvcost(m.x, m.y) << ff);
        if (cost < best) best = cost, *at = m;
    }
    return best;
}
static int64_t v_around(const VPlane *p, const uint16_t *now, const uint16_t *was, int x0, int y0, VMv *at, int step, int64_t best, int64_t lam, int ff, int w, int h) {
    return w == V_UNIT && h == V_UNIT ? v_around_(p, now, was, x0, y0, at, step, best, lam, ff, V_UNIT, V_UNIT) : v_around_(p, now, was, x0, y0, at, step, best, lam, ff, w, h);
}
enum { VP_LEVELS = 4 };
typedef struct { int n; VPlane p[VP_LEVELS]; uint16_t *s[VP_LEVELS], *mem[VP_LEVELS]; } VPyr;       // the first plane, halved again and again
static void v_pyr_new(const VShape *h, VPyr *y) {
    *y = (VPyr){.n = 1}; y->p[0] = h->p[0];
    while (y->n < VP_LEVELS && y->p[y->n - 1].W >= 128 && y->p[y->n - 1].H >= 128) {
        VPlane *const p = &y->p[y->n]; const VPlane *q = p - 1;
        *p = (VPlane){.W = q->W / 2, .H = q->H / 2, .st = (q->W / 2 + 2 * V_PAD + 31) & ~31};
        y->mem[y->n] = got(aligned_alloc(64, (size_t)p->st * (size_t)(p->H + 1) * 2)); y->s[y->n] = y->mem[y->n] + V_PAD; y->n++;
    }
}
static void v_pyr_free(VPyr *y) { for (int l = 1; l < y->n; l++) free(y->mem[l]); }
static void v_pyr_fill(VPyr *y, uint16_t *s, int threads) {
    y->s[0] = s;
    for (int l = 1; l < y->n; l++) {
        const VPlane *p = &y->p[l], *q = p - 1;
V_SHARE
        for (int j = 0; j < p->H; j++) {
            const uint16_t *restrict a = y->s[l - 1] + (int64_t)2 * j * q->st, *restrict b = a + q->st; uint16_t *restrict o = y->s[l] + (int64_t)j * p->st;
            for (int i = 0; i < p->W; i++) o[i] = (uint16_t)((a[2 * i] + a[2 * i + 1] + b[2 * i] + b[2 * i + 1] + 2) >> 2);
            for (int i = 1; i <= V_PAD; i++) o[-i] = o[0];
            for (int i = p->W; i < p->st - V_PAD; i++) o[i] = o[p->W - 1];
        }
    }
}
static int v_sad(const VPlane *p, const uint16_t *a, const uint16_t *b, int x, int y, int u, int v, int w, int h) {
    if (u < -V_PAD || u + w > p->W + V_PAD || v < -V_PAD || v + h > p->H + V_PAD) return 1 << 30;
    const uint16_t *restrict c = a + (int64_t)y * p->st + x; const int64_t st = p->st;
#if VK_WIDE
    if (w == V_UNIT && h == V_UNIT && v >= 0 && v + h <= p->H) {
        const uint16_t *restrict d = b + (int64_t)v * st + u; __m512i t = _mm512_setzero_si512(); const __m512i one = _mm512_set1_epi16(1);
        #define V_TWO(p) _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p))), _mm256_loadu_si256((const __m256i *)((p) + st)), 1)
        for (int j = 0; j < V_UNIT; j += 2, c += 2 * st, d += 2 * st) t = _mm512_dpwssd_epi32(t, _mm512_abs_epi16(_mm512_sub_epi16(V_TWO(c), V_TWO(d))), one);
        #undef V_TWO
        return _mm512_reduce_add_epi32(t);
    }
#elif VK_TWICE
    if (w == V_UNIT && h == V_UNIT && v >= 0 && v + h <= p->H) {
        const uint16_t *restrict d = b + (int64_t)v * st + u; __m256i t = _mm256_setzero_si256(); const __m256i one = _mm256_set1_epi16(1);
        for (int j = 0; j < V_UNIT; j++, c += st, d += st) t = VK_DOT(t, _mm256_abs_epi16(_mm256_sub_epi16(V2_LOAD(c), V2_LOAD(d))), one);
        __m128i z = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)); z = _mm_add_epi32(z, _mm_shuffle_epi32(z, 0x4e)); return _mm_cvtsi128_si32(_mm_add_epi32(z, _mm_shuffle_epi32(z, 0xb1)));
    }
#endif
    uint32_t s = 0;
    for (int j = 0; j < h; j++, c += st) {
        const uint16_t *restrict d = b + (int64_t)v_clamp(v + j, 0, p->H - 1) * st + u;
        if (w == V_UNIT) for (int i = 0; i < V_UNIT; i++) s += (uint32_t)abs(c[i] - d[i]);
        else for (int i = 0; i < w; i++) s += (uint32_t)abs(c[i] - d[i]);
    }
    return (int)s;
}
static int v_is_copy(const VShape *h, const VFrame *f, const VFrame *r, int ux, int uy, VMv m) {
    if (m.x & 3 || m.y & 3) return 0;
    for (int k = 0; k < h->planes; k++) {
        const VPlane *p = &h->p[k]; const int uw = V_UNIT >> p->sx, uh = V_UNIT >> p->sy, x0 = ux * uw, y0 = uy * uh;
        if ((m.x >> p->sx) & 3 || (m.y >> p->sy) & 3 || (p->sx && m.x & 1) || (p->sy && m.y & 1)) return 0;
        const int dx = m.x >> p->sx >> 2, dy = m.y >> p->sy >> 2;
        int ex = x0 + dx; ex = ex < -V_PAD ? -V_PAD : ex > p->W + V_PAD - uw ? p->W + V_PAD - uw : ex;
        for (int y = y0; y < y0 + uh && y < p->H; y++) {
            const int ey = y + dy < 0 ? 0 : y + dy >= p->H ? p->H - 1 : y + dy;
            if (memcmp(f->s[k] + (int64_t)y * p->st + x0, r->s[k] + (int64_t)ey * p->st + ex, (size_t)(x0 + uw < p->W ? uw : p->W - x0) * 2)) return 0;
        }
    }
    return 1;
}
// Exact repeats. On screens, windows and text move by any distance, and then are there again to the bit. So cells of 8 x 8 samples that aren't as before are looked for in all of the frame before,
// by a hash. to[c]: the vector that most cells share, of those at which this one is the same. has[c]: there is one. Returns how many cells of 1024 have one, of those that were looked for
enum { VQ = 8, VQ_BITS = 20, VQ_BANDS = 16, VQ_PAIRS = 1 << 14, VQ_EACH = 16, VQ_VOTES = 1 << 16 };
typedef struct { int cell; VMv v; } VPair;
static const uint32_t VQ_X[VQ] = {0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD3A2646D, 0xFD7046C5, 0xB55A4F09}, VQ_Y[VQ] = {0x2545F491, 0x4F6CDD1D, 0x9FB21C65, 0xE6546B65, 0x5851F42D, 0x7F4A7C15, 0x1B873593, 0xCC9E2D51};
static void v_hash_line(const uint16_t *restrict s, int n, uint32_t *restrict o) {       // of the 8 samples from each on
    for (int x = 0; x < n; x++) o[x] = s[x] * VQ_X[0] + s[x + 1] * VQ_X[1] + s[x + 2] * VQ_X[2] + s[x + 3] * VQ_X[3] + s[x + 4] * VQ_X[4] + s[x + 5] * VQ_X[5] + s[x + 6] * VQ_X[6] + s[x + 7] * VQ_X[7];
}
static inline uint32_t v_hash_mix(uint32_t v) { return (v ^ v >> 15) * 0x2C1B3C6Du; }
static inline uint32_t v_vote(VMv v) { return ((uint32_t)(uint16_t)v.x * 40503u ^ (uint32_t)(uint16_t)v.y * 2654435761u >> 11) % VQ_VOTES; }
static int v_repeats(const VShape *h, const VFrame *f, const VFrame *r, VMv *to, uint8_t *has, int threads) {
    const VPlane *const p = &h->p[0]; const int st = p->st, W = p->W, cw = W / VQ, ch = p->H / VQ, cells = cw * ch, tops = p->H - VQ + 1;
    int *const next = got(malloc((size_t)cells * sizeof *next)), *const head = got(malloc(65536 * sizeof *head)); uint32_t *const key = got(malloc((size_t)cells * sizeof *key));
    uint64_t *const map = got(calloc((size_t)1 << (VQ_BITS - 6), 8)); int some = 0, found = 0;
    memset(head, -1, 65536 * sizeof *head); memset(has, 0, (size_t)cells);
V_SHARE
    for (int cy = 0; cy < ch; cy++) for (int cx = 0; cx < cw; cx++) {
        const int c = cy * cw + cx; const uint16_t *const s = f->s[0] + (int64_t)cy * VQ * st + cx * VQ, *const q = r->s[0] + (int64_t)cy * VQ * st + cx * VQ;
        int same = 1, across = 1, down = 1; uint32_t k = 0;
        for (int j = 0; j < VQ; j++) { const uint16_t *const l = s + (int64_t)j * st; same &= !memcmp(l, q + (int64_t)j * st, VQ * 2); down &= !memcmp(l, s, VQ * 2); for (int i = 1; i < VQ; i++) across &= l[i] == l[0]; }
        next[c] = -2;                                    // as before, or as many others are
        if (same | across | down) continue;
        for (int j = 0; j < VQ; j++) { uint32_t l; v_hash_line(s + (int64_t)j * st, 1, &l); k += l * VQ_Y[j]; }
        key[c] = v_hash_mix(k); next[c] = -1;
    }
    for (int c = 0; c < cells; c++) if (next[c] == -1) { const uint32_t k = key[c]; map[k >> (38 - VQ_BITS)] |= 1ull << (k >> (32 - VQ_BITS) & 63); next[c] = head[k & 65535]; head[k & 65535] = c; some++; }
    if (some) {
        VPair *const pair = got(malloc((size_t)VQ_BANDS * VQ_PAIRS * sizeof *pair)); int pairs[VQ_BANDS];
V_SHARE
        for (int band = 0; band < VQ_BANDS; band++) {
            uint32_t *const line = got(malloc((size_t)W * (VQ + 1) * 4)), *const k = line + (size_t)W * VQ; uint8_t *const many = got(calloc((size_t)cells, 1)); int n = 0;
            const int y0 = (int)((int64_t)tops * band / VQ_BANDS), y1 = (int)((int64_t)tops * (band + 1) / VQ_BANDS);
            for (int y = y0; y < y1 + VQ - 1 && n < VQ_PAIRS; y++) {
                v_hash_line(r->s[0] + (int64_t)y * st, W - VQ + 1, line + (size_t)(y % VQ) * (size_t)W);
                const int top = y - VQ + 1; if (top < y0) continue;
                const uint32_t *restrict l[VQ]; for (int j = 0; j < VQ; j++) l[j] = line + (size_t)((top + j) % VQ) * (size_t)W;
                for (int x = 0; x <= W - VQ; x++) k[x] = v_hash_mix(l[0][x] * VQ_Y[0] + l[1][x] * VQ_Y[1] + l[2][x] * VQ_Y[2] + l[3][x] * VQ_Y[3] + l[4][x] * VQ_Y[4] + l[5][x] * VQ_Y[5] + l[6][x] * VQ_Y[6] + l[7][x] * VQ_Y[7]);
                for (int x = 0; x <= W - VQ; x++) {
                    const uint32_t v = k[x];
                    if (__builtin_expect(!(map[v >> (38 - VQ_BITS)] >> (v >> (32 - VQ_BITS) & 63) & 1), 1)) continue;
                    for (int c = head[v & 65535]; c >= 0 && n < VQ_PAIRS; c = next[c]) if (key[c] == v && many[c] < VQ_EACH) many[c]++, pair[band * VQ_PAIRS + n++] = (VPair){c, {(int16_t)(x - c % cw * VQ), (int16_t)(top - c / cw * VQ)}};
                }
            }
            pairs[band] = n; free(line); free(many);
        }
        uint32_t *const votes = got(calloc(VQ_VOTES, 4)), *const best = got(calloc((size_t)cells, 4));
        for (int band = 0; band < VQ_BANDS; band++) for (int i = 0; i < pairs[band]; i++) votes[v_vote(pair[band * VQ_PAIRS + i].v)]++;
        for (int band = 0; band < VQ_BANDS; band++) for (int i = 0; i < pairs[band]; i++) {
            const VPair q = pair[band * VQ_PAIRS + i]; const uint32_t v = votes[v_vote(q.v)];
            if (v > best[q.cell]) { found += !has[q.cell]; best[q.cell] = v; has[q.cell] = 1; to[q.cell] = q.v; }
        }
        free(votes); free(best); free(pair);
    }
    free(next); free(head); free(key); free(map);
    return some ? (int)((int64_t)found * 1024 / some) : 0;
}
// A vector costs about 10 bits if it's unlike those around it, and what it tells is worth less than the search says, since the samples nearby tell much of that too. So a unit takes a neighbor's vector,
// or the one it had in the frame before, unless its own is so much better. Some rows at a time, which know the vectors above them as they were before.
// Errors count as at least half a step from one value to the next, however many bits samples have: sensors count light, so in the dark even 14 bits have errors of a few steps. When this was half a step of 8 bits, and what
// the search and the weights take for small went by the depth too, movement was lost there: a dark film with a lamp took 20% more than one with 13 bits. 93 clips with more than 8 bits take 0.3% less by this, sita with 10 bits 5% less.
// But where nearly everything stands still, a vector that differs has no neighbors to share its price with, so there it's half a step of 8 bits. In pages of text 99.5% of the units are copies, in films of cameras at most 1.4%
static int64_t v_one(const VPlane *p, const uint16_t *now, const uint16_t *was, int x0, int y0, VMv m, int ff, int w, int h) {
    int32_t t[V_UNIT + 3][V_UNIT]; const int y8 = (y0 << 3) + m.y * 2;
    v_across(p, was, (x0 << 3) + m.x * 2, (y8 >> 3) - 1, h + 3, t, w);
    return (int64_t)v_differs((const int32_t (*)[V_UNIT])t, VF[y8 & 7], now + (int64_t)y0 * p->st + x0, p->st, ff, w, h);
}
static double v_says(VMv m, VMv g) {                     // about how many bits a vector takes
    const int dx = abs(m.x - g.x), dy = abs(m.y - g.y);
    return (dx ? 1 + 2 * ilog2u((uint32_t)dx) : 0.6) + (dy ? 1 + 2 * ilog2u((uint32_t)dy) : 0.6);
}
static void v_smooth(const VShape *h, VFrame *f, const VFrame *r, int threads) {
    const VPlane *const p = &h->p[0]; const int uw = h->uw, uh = h->uh, ff = h->ff; int still = 0; for (int b = 0; b < uw * uh; b++) still += f->copy[b] != 0;
    const double least = (double)(1 << ff << (still * (int64_t)32 >= uw * uh * (int64_t)31 ? h->bits - 8 : 0)) * 0.5;
    VMv *const own = got(malloc((size_t)(uw * uh) * sizeof *own)); memcpy(own, f->mv, (size_t)(uw * uh) * sizeof *own);
V_SHARE
    for (int part = 0; part < uh; part += V_ROWS) for (int y = part; y < uh && y < part + V_ROWS; y++) for (int x = 0; x < uw; x++) {
        const int b = y * uw + x, x0 = x * V_UNIT, y0 = y * V_UNIT, w = x0 + V_UNIT <= p->W ? V_UNIT : p->W - x0, hh = y0 + V_UNIT <= p->H ? V_UNIT : p->H - y0;
        if (f->copy[b]) continue;
        const VMv *const up = y == part ? own : f->mv; const VMv g = v_guess(up, f->mv, uw, x, y); VMv at[6]; int n = 0;
        at[n++] = own[b]; at[n++] = g; if (x) at[n++] = f->mv[b - 1]; if (y) at[n++] = up[b - uw]; if (y && x + 1 < uw) at[n++] = up[b - uw + 1]; if (!r->first) at[n++] = r->mv[b];
        int64_t s = v_one(p, f->s[0], r->s[0], x0, y0, own[b], ff, w, hh); const double mean = (double)s / (w * hh), each = VO.smooth * (mean > least ? mean : least);
        double best = (double)s + each * v_says(own[b], g); int to = 0;
        for (int i = 1; i < n; i++) {
            int is = 0; for (int j = 0; j < i; j++) is |= at[j].x == at[i].x && at[j].y == at[i].y;
            if (is) continue;
            const int64_t v = v_one(p, f->s[0], r->s[0], x0, y0, at[i], ff, w, hh); const double c = (double)v + each * v_says(at[i], g);
            if (c < best) best = c, to = i, s = v;
        }
        f->mv[b] = at[to]; if (to && !s) f->copy[b] = (uint8_t)v_is_copy(h, f, r, x, y, at[to]);
    }
    free(own);
}
typedef struct { int age, had; } VLuck;                  // frames since the last search for repeats, and what it found
static int64_t v_motion(const VShape *h, VFrame *f, const VFrame *r, const VPyr *a, const VPyr *b, VLuck *luck, int threads) {     // returns how much the frame before differs, with the vectors
    const int lam = VO.lam; int64_t all = 0;
    VMv *up = NULL;
    for (int l = a->n - 1; l >= 0; l--) {
        const VPlane *p = &a->p[l]; const int cw = (p->W + V_UNIT - 1) / V_UNIT, ch = (p->H + V_UNIT - 1) / V_UNIT;
        VMv *const cur = got(calloc((size_t)(cw * ch), sizeof *cur));
        const int pw = l + 1 < a->n ? (a->p[l + 1].W + V_UNIT - 1) / V_UNIT : 0, ph = l + 1 < a->n ? (a->p[l + 1].H + V_UNIT - 1) / V_UNIT : 0;
V_SHARE
        for (int y = 0; y < ch; y++) for (int x = 0; x < cw; x++) {
            const int x0 = x * V_UNIT, y0 = y * V_UNIT, w = x0 + V_UNIT <= p->W ? V_UNIT : p->W - x0, hh = y0 + V_UNIT <= p->H ? V_UNIT : p->H - y0;
            if (!l) { f->copy[y * h->uw + x] = (uint8_t)v_is_copy(h, f, r, x, y, (VMv){0, 0}); if (f->copy[y * h->uw + x]) continue; }
            int best = 1 << 30, bx = 0, by = 0;
            #define V_TRY(u, v) { const int uu = (u), vv = (v), s = v_sad(p, a->s[l], b->s[l], x0, y0, x0 + uu, y0 + vv, w, hh) + lam * v_mvcost(uu, vv); if (s < best) { best = s; bx = uu; by = vv; } }
            V_TRY(0, 0)
            if (!up) { for (int v = -8; v <= 8; v++) for (int u = -8; u <= 8; u++) V_TRY(u, v) }
            else {
                int seen[9][2], n = 0;
                for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
                    const int qx = x / 2 + i, qy = y / 2 + j; if (qx < 0 || qy < 0 || qx >= pw || qy >= ph) continue;
                    const VMv m = up[qy * pw + qx]; int is = 0;
                    for (int z = 0; z < n; z++) is |= seen[z][0] == m.x && seen[z][1] == m.y;
                    if (is) continue;
                    seen[n][0] = m.x; seen[n++][1] = m.y;
                    V_TRY(2 * m.x, 2 * m.y)
                }
                for (int t = 0, ox = 0, oy = 0; t < 2; t++) {      // the second time only what wasn't tried before
                    const int cx = bx, cy = by; for (int v = -2; v <= 2; v++) for (int u = -2; u <= 2; u++) if ((u || v) && (!t || abs(cx + u - ox) > 2 || abs(cy + v - oy) > 2)) V_TRY(cx + u, cy + v)
                    if (cx == bx && cy == by) break;
                    ox = cx; oy = cy;
                }
            }
            cur[y * cw + x] = (VMv){(int16_t)bx, (int16_t)by};
        }
        free(up); up = cur;
    }
    const VPlane *p = &h->p[0]; const int ff = h->ff, cw = p->W / VQ, ch = p->H / VQ;
    // Nothing of a camera's picture is ever there again. So where no unit is as before, and the last search has found nothing, there is one in 8 frames only
    VMv *to = NULL; uint8_t *has = NULL; int still = 0;
    for (int b0 = 0; b0 < h->uw * h->uh; b0++) still += f->copy[b0];
    if (cw && ch && still < h->uw * h->uh && (still * 16 >= h->uw * h->uh || luck->had > 4 || ++luck->age >= 8)) {
        to = got(malloc((size_t)(cw * ch) * sizeof *to)); has = got(malloc((size_t)(cw * ch)));
        luck->had = v_repeats(h, f, r, to, has, threads); luck->age = 0;
        if (!luck->had) free(to), free(has), to = NULL, has = NULL;
    }
V_SHARE
    for (int y = 0; y < h->uh; y++) for (int x = 0; x < h->uw; x++) {
        const int b0 = y * h->uw + x;
        VMv m = {0, 0};
        if (!f->copy[b0]) {
            const int x0 = x * V_UNIT, y0 = y * V_UNIT, w = x0 + V_UNIT <= p->W ? V_UNIT : p->W - x0, hh = y0 + V_UNIT <= p->H ? V_UNIT : p->H - y0;
            m = up[b0];
            if (has) {                                   // the vectors of its cells and of those around it
                int best = v_sad(p, f->s[0], r->s[0], x0, y0, x0 + m.x, y0 + m.y, w, hh) + lam * v_mvcost(m.x, m.y);
                for (int j = -1; j < 3; j++) for (int i = -1; i < 3; i++) {
                    const int cx = x * 2 + i, cy = y * 2 + j; if (cx < 0 || cy < 0 || cx >= cw || cy >= ch) continue;
                    const VMv v = to[cy * cw + cx]; if (!has[cy * cw + cx] || abs(v.x) > 2040 || abs(v.y) > 2040 || (v.x == m.x && v.y == m.y)) continue;
                    const int s = v_sad(p, f->s[0], r->s[0], x0, y0, x0 + v.x, y0 + v.y, w, hh) + lam * v_mvcost(v.x, v.y);
                    if (s < best) best = s, m = v;
                }
            }
            m.x = (int16_t)(m.x * 4); m.y = (int16_t)(m.y * 4);
            f->copy[b0] = (uint8_t)v_is_copy(h, f, r, x, y, m);
            if (!f->copy[b0]) {
                int64_t best = 1ll << 60;
                for (int step = 2; step >= 1; step--) best = v_around(p, f->s[0], r->s[0], x0, y0, &m, step, best, lam, ff, w, hh);
                __atomic_fetch_add(&all, best, __ATOMIC_RELAXED);
            }
        }
        f->mv[b0] = m;
    }
    v_smooth(h, f, r, threads);
#ifdef V_WILD                                            // for tests: some vectors that no search would find, up to the longest that may be sent
    for (int b0 = 0; b0 < h->uw * h->uh; b0++) {
        const uint32_t z = (uint32_t)(b0 * 2654435761u + (uint32_t)f->s[0][b0] * 40503u) ^ (uint32_t)(b0 * 48271u >> 7);
        if (z % 16 == 0) f->mv[b0] = (VMv){(int16_t)((int)(z >> 4 & 1023) - 512), (int16_t)((int)(z >> 14 & (z >> 30 ? 1023 : 16382)) - (z >> 30 ? 512 : 8191))}, f->copy[b0] = 0;
    }
#endif
    free(up); free(to); free(has);
    return all;
}

// ---------------------------------------------------------------- sets of weights
enum { V_PICK = 35, V_COV = (V_PICK + 1) * (V_PICK + 2) / 2, V_COV_ALL = (V_IN + 1) * (V_IN + 2) / 2 };       // the most inputs that a plane takes beside the base; sums of products of so many, and of all
enum { V_BYS = V_PICK + 2 * (V_ROUND - 5), V_COV_BY = (V_BYS + 1) * (V_BYS + 2) / 2 };        // and of those with weights by places
#ifdef __AVX512F__                                       // as many floats as fit into a vector here, since the compiler makes poor code of wider ones
enum { V_FLOATS = 16 };
#elif defined(__AVX__)
enum { V_FLOATS = 8 };
#else
enum { V_FLOATS = 4 };
#endif
typedef float VF16 __attribute__((vector_size(64)));
typedef float VFs __attribute__((vector_size(4 * V_FLOATS))); typedef int32_t VIs __attribute__((vector_size(4 * V_FLOATS)));
static int v_picks(uint64_t use, int base, uint8_t *at) { int K = 0; for (use &= ~(1ull << base); use; use &= use - 1) at[K++] = (uint8_t)__builtin_ctzll(use); return K; }       // the inputs of a plane but the base
static inline int v_at(int i, int j, int K) { return i * (2 * K + 1 - i) / 2 + j; }      // i <= j <= K: products of K inputs and the value itself
static int v_solve(const float *c, int K, double *w) {
    double M[V_IN][V_IN + 1], tr = 0;
    for (int i = 0; i < K; i++) tr += c[v_at(i, i, K)];
    const double r = tr / K * VO.ridge + 0.05;
    for (int i = 0; i < K; i++) { for (int j = 0; j <= i; j++) M[i][j] = c[v_at(j, i, K)]; M[i][i] += r; M[i][K] = c[v_at(i, K, K)]; }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j <= i; j++) { double s = M[i][j]; for (int k = 0; k < j; k++) s -= M[i][k] * M[j][k]; if (i == j) { if (s <= 1e-9) return 0; M[i][i] = sqrt(s); } else M[i][j] = s / M[j][j]; }
        double s = M[i][K]; for (int k = 0; k < i; k++) s -= M[i][k] * M[k][K]; M[i][K] = s / M[i][i];
    }
    for (int i = K - 1; i >= 0; i--) { double s = M[i][K]; for (int k = i + 1; k < K; k++) s -= M[k][i] * w[k]; w[i] = s / M[i][i]; }
    return 1;
}
#pragma GCC push_options
#pragma GCC optimize ("fast-math")
#ifdef __clang__
#pragma clang fp contract(fast) reassociate(on)
#endif
static float v_quad(const float *restrict c, const float *restrict w, int K) {      // the squared errors with weights w
    float s = 0; const float *q = c;
    for (int i = 0; i < K; i++) { float r = 0.5f * w[i] * q[0]; for (int h = 1; h < K - i; h++) r += w[i + h] * q[h]; s += 2 * w[i] * (r - q[K - i]); q += K + 1 - i; }
    s += q[0];
    return s < 0 ? 0 : s;
}
enum { V_WAYS = V_SETS / V_FLOATS };
static inline __attribute__((always_inline)) int v_int(const void *p) { int v; memcpy(&v, p, 4); return v; }
// Vectors of whole numbers of 16 bits: V_PAIRS adds up the products of two next to each other, V_TIMES gives a product less its lowest 15 bits
#if defined(__AVX512BW__) && !defined(VK_PLAIN)
enum { V_SHORTS = 32 };
typedef __m512i VI;
#define V_ILOAD(p) _mm512_loadu_si512((const void *)(p))
#define V_ISTORE(p, v) _mm512_storeu_si512((void *)(p), v)
#define V_IALL(x) _mm512_set1_epi16((short)(x))
#define V_ITWO(p) _mm512_set1_epi32(v_int(p))
#define V_ISUB _mm512_sub_epi16
#define V_ILEFT(v, n) _mm512_sll_epi16(v, _mm_cvtsi32_si128(n))
#define V_TIMES _mm512_mulhrs_epi16
#define V_IWITHIN(v, m) _mm512_max_epi16(_mm512_min_epi16(v, m), _mm512_sub_epi16(_mm512_setzero_si512(), m))
#define V_PAIRS _mm512_madd_epi16
#ifdef __AVX512VNNI__
#define V_IADD(s, a, b) _mm512_dpwssd_epi32(s, a, b)
#else
#define V_IADD(s, a, b) _mm512_add_epi32(s, _mm512_madd_epi16(a, b))
#endif
#define V_IFLOAT(s) (VFs)_mm512_cvtepi32_ps(s)
#define V_INONE _mm512_setzero_si512()
#define V_IPLUS _mm512_add_epi32
static inline __attribute__((always_inline)) void v_down(VFs a, VFs b, float *restrict to0, float *restrict to1) {     // each vector has four sums, in four parts
    __m512 s = _mm512_add_ps(_mm512_shuffle_f32x4((__m512)a, (__m512)b, 0x44), _mm512_shuffle_f32x4((__m512)a, (__m512)b, 0xee));
    s = _mm512_mul_ps(_mm512_add_ps(s, _mm512_shuffle_f32x4(s, s, 0xb1)), _mm512_set1_ps(1 / 1024.0f));
    _mm_storeu_ps(to0, _mm512_castps512_ps128(s)); _mm_storeu_ps(to1, _mm512_extractf32x4_ps(s, 2));
}
static inline __attribute__((always_inline)) void v_short_by(const float *c, float by, int16_t *to) {      // 32 of them
    const __m512 m = _mm512_set1_ps(by);
    _mm256_storeu_si256((__m256i *)to, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(c), m)))); _mm256_storeu_si256((__m256i *)(to + 16), _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(c + 16), m))));
}
static inline __attribute__((always_inline)) void v_rest_by(const float *c, float by, const int16_t *to, int16_t *rest) {      // what 32 of them lose by that, times 32768
    const __m512 b = _mm512_set1_ps(by), more = _mm512_set1_ps(32768);
    for (int i = 0; i < 32; i += 16) _mm256_storeu_si256((__m256i *)(rest + i), _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(more, _mm512_fmsub_ps(_mm512_loadu_ps(c + i), b, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(to + i)))))))));
}
static inline __attribute__((always_inline)) VI v_lines_of(const int16_t *l, int st, int v, const int N) {      // vector v of a unit whose lines are N wide, st from line to line
    #define V_HALF(j) _mm256_loadu_si256((const __m256i *)(l + (j) * st))
    #define V_QUARTER(j) _mm_loadu_si128((const __m128i *)(l + (j) * st))
    if (N == 16) return _mm512_inserti64x4(_mm512_castsi256_si512(V_HALF(2 * v)), V_HALF(2 * v + 1), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(V_QUARTER(4 * v)), V_QUARTER(4 * v + 1), 1)), _mm256_inserti128_si256(_mm256_castsi128_si256(V_QUARTER(4 * v + 2)), V_QUARTER(4 * v + 3), 1), 1);
}
static inline __attribute__((always_inline)) VFs v_root(VFs v) { return (VFs)_mm512_sqrt_ps((__m512)v); }
static inline __attribute__((always_inline)) VFs v_from16(const uint16_t *p) { return (VFs)_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p))); }
static inline __attribute__((always_inline)) void v_to16(int16_t *p, VFs v) { _mm256_storeu_si256((__m256i *)p, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32((__m512)v))); }
#elif defined(__AVX2__) && !defined(VK_PLAIN)
enum { V_SHORTS = 16 };
typedef __m256i VI;
#define V_ILOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define V_ISTORE(p, v) _mm256_storeu_si256((__m256i *)(p), v)
#define V_IALL(x) _mm256_set1_epi16((short)(x))
#define V_ITWO(p) _mm256_set1_epi32(v_int(p))
#define V_ISUB _mm256_sub_epi16
#define V_ILEFT(v, n) _mm256_sll_epi16(v, _mm_cvtsi32_si128(n))
#define V_TIMES _mm256_mulhrs_epi16
#define V_IWITHIN(v, m) _mm256_max_epi16(_mm256_min_epi16(v, m), _mm256_sub_epi16(_mm256_setzero_si256(), m))
#define V_PAIRS _mm256_madd_epi16
#define V_IADD(s, a, b) VK_DOT(s, a, b)
#define V_IFLOAT(s) (VFs)_mm256_cvtepi32_ps(s)
#define V_INONE _mm256_setzero_si256()
#define V_IPLUS _mm256_add_epi32
static inline __attribute__((always_inline)) void v_down(VFs a, VFs b, float *restrict to0, float *restrict to1) {
    const __m256 s = _mm256_mul_ps(_mm256_add_ps(_mm256_permute2f128_ps((__m256)a, (__m256)b, 0x20), _mm256_permute2f128_ps((__m256)a, (__m256)b, 0x31)), _mm256_set1_ps(1 / 1024.0f));
    _mm_storeu_ps(to0, _mm256_castps256_ps128(s)); _mm_storeu_ps(to1, _mm256_extractf128_ps(s, 1));
}
static inline __attribute__((always_inline)) void v_short_by(const float *c, float by, int16_t *to) {
    const __m256 m = _mm256_set1_ps(by); __m256i v[4]; for (int i = 0; i < 4; i++) v[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(c + 8 * i), m));
    for (int i = 0; i < 2; i++) _mm256_storeu_si256((__m256i *)(to + 16 * i), _mm256_permute4x64_epi64(_mm256_packs_epi32(v[2 * i], v[2 * i + 1]), 0xD8));
}
static inline __attribute__((always_inline)) void v_rest_by(const float *c, float by, const int16_t *to, int16_t *rest) {
    const __m256 b = _mm256_set1_ps(by), more = _mm256_set1_ps(32768);
    #define V_REST8(i) _mm256_cvtps_epi32(_mm256_mul_ps(more, _mm256_fmsub_ps(_mm256_loadu_ps(c + (i)), b, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(to + (i))))))))
    for (int i = 0; i < 32; i += 16) _mm256_storeu_si256((__m256i *)(rest + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(V_REST8(i), V_REST8(i + 8)), 0xd8));
    #undef V_REST8
}
static inline __attribute__((always_inline)) VI v_lines_of(const int16_t *l, int st, int v, const int N) {
    if (N == 16) return _mm256_loadu_si256((const __m256i *)(l + v * st));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(l + 2 * v * st))), _mm_loadu_si128((const __m128i *)(l + (2 * v + 1) * st)), 1);
}
static inline __attribute__((always_inline)) VFs v_root(VFs v) { return (VFs)_mm256_sqrt_ps((__m256)v); }
static inline __attribute__((always_inline)) VFs v_from16(const uint16_t *p) { return (VFs)_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p))); }
static inline __attribute__((always_inline)) void v_to16(int16_t *p, VFs v) { const __m256i i = _mm256_cvtps_epi32((__m256)v); _mm_storeu_si128((__m128i *)p, _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1))); }
#else
enum { V_SHORTS = 2 * V_FLOATS };
typedef int16_t VI __attribute__((vector_size(4 * V_FLOATS)));
static inline __attribute__((always_inline)) VI v_iload(const void *p) { VI v; memcpy(&v, p, sizeof v); return v; }
static inline __attribute__((always_inline)) VI v_iall(int x) { VI v; for (int i = 0; i < V_SHORTS; i++) v[i] = (int16_t)x; return v; }
static inline __attribute__((always_inline)) VI v_itwo(const int16_t *p) { VI v; for (int i = 0; i < V_SHORTS; i++) v[i] = p[i & 1]; return v; }
static inline __attribute__((always_inline)) VI v_times(VI a, VI b) { VI v; for (int i = 0; i < V_SHORTS; i++) v[i] = (int16_t)(((a[i] * b[i] >> 14) + 1) >> 1); return v; }
static inline __attribute__((always_inline)) VI v_iwithin(VI a, VI m) { VI v; for (int i = 0; i < V_SHORTS; i++) v[i] = a[i] > m[i] ? m[i] : a[i] < -m[i] ? (int16_t)-m[i] : a[i]; return v; }
static inline __attribute__((always_inline)) VI v_ipairs(VI a, VI b) { VIs v; for (int i = 0; i < V_FLOATS; i++) v[i] = a[2 * i] * b[2 * i] + a[2 * i + 1] * b[2 * i + 1]; return (VI)v; }
#define V_ILOAD(p) v_iload(p)
#define V_ISTORE(p, v) do { const VI v_ = v; memcpy(p, &v_, sizeof v_); } while (0)
#define V_IALL(x) v_iall(x)
#define V_ITWO(p) v_itwo(p)
#define V_ISUB(a, b) (VI)((VUs)(a) - (VUs)(b))
#define V_ILEFT(v, n) (VI)((VUs)(v) << (uint16_t)(n))
#define V_TIMES v_times
#define V_IWITHIN v_iwithin
#define V_PAIRS v_ipairs
#define V_IADD(s, a, b) (VI)((VIs)(s) + (VIs)v_ipairs(a, b))
#define V_IFLOAT(s) __builtin_convertvector((VIs)(s), VFs)
#define V_INONE (VI){0}
#define V_IPLUS(a, b) (VI)((VIs)(a) + (VIs)(b))
typedef uint16_t VUs __attribute__((vector_size(4 * V_FLOATS)));
static inline __attribute__((always_inline)) void v_down(VFs a, VFs b, float *restrict to0, float *restrict to1) { for (int c = 0; c < 4; c++) { float s = 0, t = 0; for (int e = c; e < V_FLOATS; e += 4) s += a[e], t += b[e]; to0[c] = s * (1 / 1024.0f); to1[c] = t * (1 / 1024.0f); } }
static inline __attribute__((always_inline)) void v_short_by(const float *c, float by, int16_t *to) { for (int i = 0; i < 32; i++) to[i] = (int16_t)lrintf(c[i] * by); }
static inline __attribute__((always_inline)) void v_rest_by(const float *c, float by, const int16_t *to, int16_t *rest) { for (int i = 0; i < 32; i++) rest[i] = (int16_t)lrintf((c[i] * by - (float)to[i]) * 32768); }
static inline __attribute__((always_inline)) VI v_lines_of(const int16_t *l, int st, int v, const int N) { int16_t o[V_SHORTS]; for (int i = 0; i < V_SHORTS; i++) o[i] = l[(v * V_SHORTS + i) / N * st + (v * V_SHORTS + i) % N]; return v_iload(o); }
static inline __attribute__((always_inline)) VFs v_root(VFs v) { for (int i = 0; i < V_FLOATS; i++) v[i] = sqrtf(v[i]); return v; }
static inline __attribute__((always_inline)) VFs v_from16(const uint16_t *p) { VFs v; for (int i = 0; i < V_FLOATS; i++) v[i] = p[i]; return v; }
static inline __attribute__((always_inline)) void v_to16(int16_t *p, VFs v) { for (int i = 0; i < V_FLOATS; i++) p[i] = (int16_t)lrintf(v[i] > 32767 ? 32767 : v[i]); }
#endif
static inline __attribute__((always_inline)) VFs v_fs(const float *p) { VFs v; memcpy(&v, p, sizeof v); return v; }
// Sums of two next to each other, and of four, of two vectors in turn
#if defined(__AVX512F__)
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30) + __builtin_shufflevector(a, b, 1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29) + __builtin_shufflevector(a, b, 2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31); }
#elif defined(__AVX__)
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 8, 2, 10, 4, 12, 6, 14) + __builtin_shufflevector(a, b, 1, 9, 3, 11, 5, 13, 7, 15); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 1, 8, 9, 4, 5, 12, 13) + __builtin_shufflevector(a, b, 2, 3, 10, 11, 6, 7, 14, 15); }
#else
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 4, 2, 6) + __builtin_shufflevector(a, b, 1, 5, 3, 7); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shufflevector(a, b, 0, 1, 4, 5) + __builtin_shufflevector(a, b, 2, 3, 6, 7); }
#endif
// Products of the inputs of units with each other, weighted and summed. In memory they are 16 bits each, so that the largest one of a unit just fits: q[place], times by[unit] each. V_COVS: how many from unit to unit.
// Where a step of that is too rough, by[] is negative, and what is left of each product stands `rest` further on, times 32768. It is on screens, where inputs differ much and errors are close to nothing
enum { V_ONE = 1024, V_COVS = (V_COV + 32) & ~31, V_COVS_ALL = (V_COV_ALL + 32) & ~31 };
typedef struct { int16_t *q; float *by; int64_t rest; } VCov;
#ifndef V_ROUGH
#define V_ROUGH 2.0f                                     // what a sample may cost by its error is about 1
#endif
static void v_cov_two(float *restrict to, const int16_t *restrict q, float by, const int16_t *restrict r, float by2, int n) { for (int i = 0; i < n; i++) to[i] += by * (float)q[i] + by2 * (float)r[i]; }
static void v_cov_add(float *restrict to, const int16_t *restrict q, float by, int64_t rest, int n) { if (by < 0) v_cov_two(to, q, -by, q + rest, by * (-1 / 32768.0f), n); else for (int i = 0; i < n; i++) to[i] += by * (float)q[i]; }
static void v_cov_add2(float *restrict to, const int16_t *restrict q, float by, const int16_t *restrict r, float by2, int64_t rest, int n) { if (by < 0 || by2 < 0) v_cov_add(to, q, by, rest, n), v_cov_add(to, r, by2, rest, n); else v_cov_two(to, q, by, r, by2, n); }
// Weights of many sets for that, two inputs together: the value itself counts as an input with weight -1. `first` has the one whose line it is, and all others count twice, since each product is there once
typedef struct { VI first[V_IN][V_WAYS], pair[V_IN + 2][V_WAYS]; VFs w[V_IN][V_WAYS]; } VQuads;
static void v_quads_new(VQuads *t, const float *w, int each, int K, int sets) {       // w[j * each + i]: weight i of set j
    memset(t, 0, sizeof *t);
    for (int j = 0; j < sets; j++) {
        int16_t v[V_IN + 2]; for (int i = 0; i < K; i++) v[i] = (int16_t)lrintf(w[j * each + i] * V_ONE);
        v[K] = -V_ONE; v[K + 1] = 0;
        for (int i = 0; i < K; i++) { int16_t *const o = (int16_t *)t->first[i] + 2 * j; o[0] = v[i]; o[1] = (int16_t)(2 * v[i + 1]); ((float *)t->w[i])[j] = v[i] * (1.0f / V_ONE / V_ONE); }
        for (int i = 0; i <= K; i++) { int16_t *const o = (int16_t *)t->pair[i] + 2 * j; o[0] = (int16_t)(2 * v[i]); o[1] = (int16_t)(2 * v[i + 1]); }
    }
}
#define V_SADD(s, a, b) (VIs)V_IADD((VI)(s), a, b)       // for sums that are kept as numbers of 32 bits: as VI, the compiler copies them twice for each product in a loop
static inline __attribute__((always_inline)) void v_quads_(const int16_t *restrict q, float by, const VQuads *restrict t, int K, const int from, const int n, VFs *restrict out) {
    VFs s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
    for (int i = 0; i < K; i++) {
        VIs a0, a1 = {0}, a2 = a1, a3 = a1, b0 = a1, b1 = a1, b2 = a1, b3 = a1; const VI x = V_ITWO(q), *const o = t->first[i] + from; int h = 2; const int m = K + 1 - i;
        a0 = (VIs)V_PAIRS(x, o[0]); if (n > 1) a1 = (VIs)V_PAIRS(x, o[1]); if (n > 2) a2 = (VIs)V_PAIRS(x, o[2]); if (n > 3) a3 = (VIs)V_PAIRS(x, o[3]);
        for (const VI (*p)[V_WAYS] = (const VI (*)[V_WAYS])(t->pair[i + 2] + from); h < m; h += 4, p += 4) {
            const VI y = V_ITWO(q + h);
            b0 = V_SADD(b0, y, p[0][0]); if (n > 1) b1 = V_SADD(b1, y, p[0][1]); if (n > 2) b2 = V_SADD(b2, y, p[0][2]); if (n > 3) b3 = V_SADD(b3, y, p[0][3]);
            if (h + 2 >= m) break;
            const VI z = V_ITWO(q + h + 2);
            a0 = V_SADD(a0, z, p[2][0]); if (n > 1) a1 = V_SADD(a1, z, p[2][1]); if (n > 2) a2 = V_SADD(a2, z, p[2][2]); if (n > 3) a3 = V_SADD(a3, z, p[2][3]);
        }
        const VFs *const w = t->w[i] + from;
        s0 += w[0] * V_IFLOAT((VI)(a0 + b0)); if (n > 1) s1 += w[1] * V_IFLOAT((VI)(a1 + b1)); if (n > 2) s2 += w[2] * V_IFLOAT((VI)(a2 + b2)); if (n > 3) s3 += w[3] * V_IFLOAT((VI)(a3 + b3));
        q += m;
    }
    const float v = (float)q[0];
    out[from] = by * (s0 + v); if (n > 1) out[from + 1] = by * (s1 + v); if (n > 2) out[from + 2] = by * (s2 + v); if (n > 3) out[from + 3] = by * (s3 + v);
}
static void v_quads(const int16_t *q, float by, int64_t rest, const VQuads *t, int K, int sets, VFs *out) {
    if (by < 0) {
        VFs more[V_WAYS]; v_quads(q, -by, 0, t, K, sets, out); v_quads(q + rest, by * (-1 / 32768.0f), 0, t, K, sets, more);
        for (int v = 0; v < (sets + V_FLOATS - 1) / V_FLOATS; v++) out[v] += more[v];
        return;
    }
    for (int v = 0, left = (sets + V_FLOATS - 1) / V_FLOATS; left > 0; v += 4, left -= 4)
        if (left == 1) v_quads_(q, by, t, K, v, 1, out); else if (left == 2) v_quads_(q, by, t, K, v, 2, out); else if (left == 3) v_quads_(q, by, t, K, v, 3, out); else v_quads_(q, by, t, K, v, 4, out);
}
// The products of a unit as 16 bits each. large: the largest one
static inline __attribute__((always_inline)) void v_sums_to(int16_t *restrict to, int64_t rest, float *by, float *c, float large, int len) {
    for (int i = len; i < ((len + 31) & ~31); i++) c[i] = 0;
    const float each = large > 0 ? 32767 / large : 0;    // no product is larger than those of an input with itself
    for (int i = 0; i < len; i += 32) v_short_by(c + i, each, to + i);
    *by = large / 32767;
    if (*by <= V_ROUGH) return;
    for (int i = 0; i < len; i += 32) v_rest_by(c + i, each, to + i, to + rest + i);
    *by = -*by;
}
// The products of a unit. root: what each of its samples counts, as the square root times 1 << (bits + 5). Two lines of the table and four columns at once. A step of 8 bits, with weight 1, is 32 here,
// so that what is added up in one place of a vector fits into 32 bits
static inline __attribute__((always_inline)) void v_sums_(int16_t *restrict to, int64_t rest, float *by, const int16_t (*restrict Z)[V_UNIT * V_UNIT], const int16_t *restrict root, int K, const int N) {
    int16_t y[V_IN + 4][V_UNIT * V_UNIT] __attribute__((aligned(64))); const VI most = V_IALL(8160), none = V_INONE;
    float c[V_COV_ALL + 32], sum[2][V_IN + 4 + V_FLOATS], large = 0;         // sums of two rows, which may end with some that are not wanted
    for (int i = 0; i <= K; i++) for (int n = 0; n < N; n += V_SHORTS) V_ISTORE(y[i] + n, V_IWITHIN(V_TIMES(V_ILOAD(Z[i] + n), V_ILOAD(root + n)), most));
    for (int i = K + 1; i < K + 4; i++) for (int n = 0; n < N; n += V_SHORTS) V_ISTORE(y[i] + n, none);
    for (int i = 0; i <= K; i += 2) {
        const int16_t *const y0 = y[i], *const y1 = y[i + 1];
        for (int h = i; h <= K; h += 4) {
            VIs a0 = {0}, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (int n = 0; n < N; n += V_SHORTS) {
                const VI u = V_ILOAD(y0 + n), v = V_ILOAD(y1 + n), z0 = V_ILOAD(y[h] + n), z1 = V_ILOAD(y[h + 1] + n), z2 = V_ILOAD(y[h + 2] + n), z3 = V_ILOAD(y[h + 3] + n);
                a0 = V_SADD(a0, z0, u); a1 = V_SADD(a1, z1, u); a2 = V_SADD(a2, z2, u); a3 = V_SADD(a3, z3, u); b0 = V_SADD(b0, z0, v); b1 = V_SADD(b1, z1, v); b2 = V_SADD(b2, z2, v); b3 = V_SADD(b3, z3, v);
            }
            v_down(v_four(v_both(V_IFLOAT((VI)a0), V_IFLOAT((VI)a1)), v_both(V_IFLOAT((VI)a2), V_IFLOAT((VI)a3))), v_four(v_both(V_IFLOAT((VI)b0), V_IFLOAT((VI)b1)), v_both(V_IFLOAT((VI)b2), V_IFLOAT((VI)b3))), sum[0] + h, sum[1] + h);
        }
        for (int q = 0; q < 2 && i + q <= K; q++) {
            float *const l = c + v_at(i + q, i + q, K); const float *const s = sum[q] + i + q; const int n = K + 1 - i - q;
            for (int h = 0; h < n; h += V_FLOATS) memcpy(l + h, s + h, V_FLOATS * 4);
            if (s[0] > large) large = s[0];
        }
    }
    v_sums_to(to, rest, by, c, large, (K + 1) * (K + 2) / 2);
}
static void v_sums(int16_t *restrict to, int64_t rest, float *by, const int16_t (*restrict Z)[V_UNIT * V_UNIT], const int16_t *restrict root, int K, int N) {
    if (N == 256) v_sums_(to, rest, by, Z, root, K, 256); else if (N == 128) v_sums_(to, rest, by, Z, root, K, 128); else if (N == 64) v_sums_(to, rest, by, Z, root, K, 64); else v_sums_(to, rest, by, Z, root, K, N);
}
// Up to four units with a value and all inputs for each, and where their products go
typedef struct { int n, unit[4]; int16_t Z[4][V_PICK + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[4][V_UNIT * V_UNIT] __attribute__((aligned(64))); } VFour;
#if VK_WIDE
// Of units with 64 or 128 samples, four at once: each has a part of every vector, so that not much is left to add up in the end
static inline __attribute__((always_inline)) void v_sums_four_(const VFour *f, const VCov *cov, int K, const int N) {
    int16_t y[V_PICK + 5][4 * N] __attribute__((aligned(64))); const VI most = V_IALL(8160), none = V_INONE; float c[4][V_COV + 32], sum[4][2][V_PICK + 5 + V_FLOATS], large[4] = {0};
    for (int i = 0; i <= K; i++) for (int n = 0; n < N; n += V_SHORTS) {
        VI v[4]; for (int u = 0; u < 4; u++) v[u] = V_IWITHIN(V_TIMES(V_ILOAD(f->Z[u][i] + n), V_ILOAD(f->root[u] + n)), most);
        const VI a = _mm512_shuffle_i32x4(v[0], v[1], 0x44), b = _mm512_shuffle_i32x4(v[2], v[3], 0x44), d = _mm512_shuffle_i32x4(v[0], v[1], 0xee), e = _mm512_shuffle_i32x4(v[2], v[3], 0xee); int16_t *const o = y[i] + 4 * n;
        V_ISTORE(o, _mm512_shuffle_i32x4(a, b, 0x88)); V_ISTORE(o + 32, _mm512_shuffle_i32x4(a, b, 0xdd)); V_ISTORE(o + 64, _mm512_shuffle_i32x4(d, e, 0x88)); V_ISTORE(o + 96, _mm512_shuffle_i32x4(d, e, 0xdd));
    }
    for (int i = K + 1; i < K + 4; i++) for (int n = 0; n < 4 * N; n += V_SHORTS) V_ISTORE(y[i] + n, none);
    for (int i = 0; i <= K; i += 2) {
        const int16_t *const y0 = y[i], *const y1 = y[i + 1];
        for (int h = i; h <= K; h += 4) {
            VIs a0 = {0}, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            #pragma GCC unroll 16
            for (int n = 0; n < 4 * N; n += V_SHORTS) {
                const VI u = V_ILOAD(y0 + n), v = V_ILOAD(y1 + n), z0 = V_ILOAD(y[h] + n), z1 = V_ILOAD(y[h + 1] + n), z2 = V_ILOAD(y[h + 2] + n), z3 = V_ILOAD(y[h + 3] + n);
                a0 = V_SADD(a0, z0, u); a1 = V_SADD(a1, z1, u); a2 = V_SADD(a2, z2, u); a3 = V_SADD(a3, z3, u); b0 = V_SADD(b0, z0, v); b1 = V_SADD(b1, z1, v); b2 = V_SADD(b2, z2, v); b3 = V_SADD(b3, z3, v);
            }
            const VFs by = (VFs){0} + 1 / 1024.0f; const __m512 a = (__m512)(by * v_four(v_both(V_IFLOAT((VI)a0), V_IFLOAT((VI)a1)), v_both(V_IFLOAT((VI)a2), V_IFLOAT((VI)a3)))), b = (__m512)(by * v_four(v_both(V_IFLOAT((VI)b0), V_IFLOAT((VI)b1)), v_both(V_IFLOAT((VI)b2), V_IFLOAT((VI)b3))));
            #define V_PART(u) _mm_storeu_ps(sum[u][0] + h, _mm512_extractf32x4_ps(a, u)); _mm_storeu_ps(sum[u][1] + h, _mm512_extractf32x4_ps(b, u));
            V_PART(0) V_PART(1) V_PART(2) V_PART(3)
        }
        for (int q = 0; q < 2 && i + q <= K; q++) for (int u = 0; u < 4; u++) {
            float *const l = c[u] + v_at(i + q, i + q, K); const float *const s = sum[u][q] + i + q; const int n = K + 1 - i - q;
            for (int h = 0; h < n; h += V_FLOATS) memcpy(l + h, s + h, V_FLOATS * 4);
            if (s[0] > large[u]) large[u] = s[0];
        }
    }
    for (int u = 0; u < 4; u++) v_sums_to(cov->q + (size_t)f->unit[u] * V_COVS, cov->rest, &cov->by[f->unit[u]], c[u], large[u], (K + 1) * (K + 2) / 2);
}
static void v_sums_four(const VFour *f, const VCov *cov, int K, int N) { if (N == 64) v_sums_four_(f, cov, K, 64); else v_sums_four_(f, cov, K, 128); }
#endif
static void v_sums_of(VFour *f, const VCov *cov, int K, int N, int last) {        // of those that wait, if there are four of them or it's the last call
    if (f->n < 4 && !last) return;
#if VK_WIDE
    if (f->n == 4 && N <= 128) { v_sums_four(f, cov, K, N); f->n = 0; return; }
#endif
    for (int i = 0; i < f->n; i++) v_sums(cov->q + (size_t)f->unit[i] * V_COVS, cov->rest, &cov->by[f->unit[i]], (const int16_t (*)[V_UNIT * V_UNIT])f->Z[i], f->root[i], K, N);
    f->n = 0;
}
#pragma GCC pop_options
#ifdef __clang__
#pragma clang fp contract(fast) reassociate(off)
#endif
// The samples nearby that a plane takes, two by two: each with the one after it in its line, if that is taken too. By lines, the one of the unit first; end: of those that are at most so many lines up
typedef struct { int n, end[5]; int8_t x[V_NEAR], at[V_NEAR][2]; } VTogether;
// And their weights, by columns, for each set, for each of `turns` units side by side, which begin at another place each, and for each line mod ny
typedef struct VNearOf_ { VTogether two; int ny, turns; int32_t *w; size_t room; } VNearOf;
#if VK_TWICE
#define V_IN_LANES(x, N) ((N) == 16 ? ((x) & 3) | ((x) & 4) << 1 | ((x) & 8) >> 1 : (x))       // where the weights of a column are: first of 0 to 3 and 8 to 11, then the others, as the values of a line come together
#else
#define V_IN_LANES(x, N) (x)
#endif
static int v_turns_of(int N, int nx) { int n = 1; while (n * N % nx) n++; return n; }
static int32_t *v_near_room(const VFrame *f, int k, VNearOf *o, int N, int ny) {
    o->ny = ny; o->turns = v_turns_of(N, f->nx[k]); const size_t all = (size_t)(f->sets[k] * o->turns * ny) * (size_t)(o->two.n + 1) * 64;
    if (all > o->room) free(o->w), o->w = got(aligned_alloc(64, all)), o->room = all;
    return o->w;
}
static void v_near_of(const VShape *h, const VFrame *f, int k, VNearOf *o, int changes) {      // changes: only what the places change
    static const int16_t none[V_PLACES]; const int N = V_UNIT >> h->p[k].sx, nx = f->nx[k], ny = f->ny[k], by = nx * ny > 1; VTogether *const g = &o->two; g->n = 0;
    for (int up = 0; up < 5; up++) {
        const int from = g->n;
        for (int x = -V_FAR; x < 5; x++) {
            int i = 0; while (i < V_NEAR && !(f->use[k] >> i & 1 && VN[i][0] == x && VN[i][1] == -up)) i++;
            const int n = g->n; if (i == V_NEAR) continue;
            if (n > from && g->x[n - 1] == x - 1 && g->at[n - 1][1] < 0) { g->at[n - 1][1] = (int8_t)i; continue; }
            g->x[n] = (int8_t)x; g->at[n][0] = (int8_t)i; g->at[n][1] = -1; g->n++;
        }
        g->end[up] = g->n;
    }
    int32_t *to = v_near_room(f, k, o, N, ny);
    for (int j = 0; j < f->sets[k]; j++) for (int z = 0; z < o->turns; z++) for (int l = 0; l < ny; l++) for (int i = 0; i < g->n; i++, to += 16) {
        const int a = g->at[i][0], b = g->at[i][1], wa = changes ? 0 : f->w[k][j][a], wb = changes || b < 0 ? 0 : f->w[k][j][b]; const int16_t *const da = by ? f->place[k]->w[j][a] + l * nx : none, *const db = by && b >= 0 ? f->place[k]->w[j][b] + l * nx : none;
        for (int x = 0, p = z * N % nx; x < 16; x++) { to[V_IN_LANES(x, N)] = V_AS_TWO(wa + da[p], wb + db[p]); if (++p == nx) p = 0; }
    }
}
// The same for what the places change of the samples around in plane z, from two lines below on: as if the unit began two lines further down
static void v_around_of(const VShape *h, const VFrame *f, int k, int z, VNearOf *o) {
    const int sx = h->p[k].sx, N = V_UNIT >> sx, nx = f->nx[k], ny = f->ny[k], many = v_round_of(h, k); VTogether *const g = &o->two; g->n = 0;
    for (int up = 0; up < 5; g->end[up++] = g->n) for (int x = -2; x < 3; x += 2, g->n++) {
        g->x[g->n] = (int8_t)x; for (int c = 0; c < 2; c++) { int i = 0; while (i < many && !(VR[i][0] == x + c && VR[i][1] == 2 - up)) i++; g->at[g->n][c] = (int8_t)(i < many ? i : x + c || up != 2 ? -1 : V_ROUND); }        // V_ROUND: the place itself, from which the others are counted
    }
    int32_t *to = v_near_room(f, k, o, N, ny);
    for (int j = 0; j < f->sets[k]; j++) {
        int16_t w[V_ROUND + 2][V_PLACES] = {{0}}; memcpy(w[1], f->round[k]->w[j][z], sizeof f->round[k]->w[j][z]);          // the first one stays 0
        for (int p = 0; p < nx * ny; p++) { int sum = 0; for (int i = 0; i < many; i++) sum += w[1 + i][p]; w[1 + V_ROUND][p] = (int16_t)-sum; }
        for (int t = 0; t < o->turns; t++) for (int l = 0; l < ny; l++) for (int i = 0; i < g->n; i++, to += 16) {
            const int16_t *const a = w[1 + g->at[i][0]] + l * nx, *const b = w[1 + g->at[i][1]] + l * nx;
            for (int x = 0, p = t * N % nx; x < 16; x++) { to[V_IN_LANES(x, N)] = V_AS_TWO(a[p], b[p]); if (++p == nx) p = 0; }
        }
    }
}
#if VK_TWICE
// Adds to the sums of M lines at once, so that these stay in registers: a and b, each with half of the columns. g: weights of each line. above: how many lines of the band are above the first one; what lies above the band
// is in the sums already. each: how many samples a line has for one of the unit
static inline __attribute__((always_inline)) void v_add_twice(const VTogether *o, const __m256i *const *g, const uint16_t *s, int64_t ss, __m256i *a, __m256i *b, int above, const int M, const int N, const int each) {
    for (int up = 0, i = 0; up < 5; up++) for (; i < o->end[up]; i++) {
        const uint16_t *const p = s + o->x[i] - up * ss;
        #pragma GCC unroll 4
        for (int j = 0; j < M; j++) {
            if (above + j < up) continue;
            const uint16_t *const l = p + j * ss;
            if (N == 16) { const __m256i x = V2_LOAD(l), y = V2_LOAD(l + 1); V_ADD(a[j], _mm256_unpacklo_epi16(x, y), g[j][2 * i]) V_ADD(b[j], _mm256_unpackhi_epi16(x, y), g[j][2 * i + 1]) }
            else if (each == 2) V_ADD(a[j], V2_LOAD(l), g[j][2 * i])
            else V_ADD(a[j], V_TWO(V_SMALL(l), V_SMALL(l + 1)), g[j][2 * i])
        }
    }
}
#endif
#if VK_WIDE
#define V_I2(i) (uint16_t)(i), (uint16_t)((i) + 1)
#define V_X(x) {V_I2(x), V_I2((x) + 1), V_I2((x) + 2), V_I2((x) + 3), V_I2((x) + 4), V_I2((x) + 5), V_I2((x) + 6), V_I2((x) + 7), V_I2((x) + 8), V_I2((x) + 9), V_I2((x) + 10), V_I2((x) + 11), V_I2((x) + 12), V_I2((x) + 13), V_I2((x) + 14), V_I2((x) + 15)}
#define V_X2(x) {V_I2(x), V_I2((x) + 2), V_I2((x) + 4), V_I2((x) + 6), V_I2((x) + 8), V_I2((x) + 10), V_I2((x) + 12), V_I2((x) + 14)}
static const uint16_t V_FROM[2][V_FAR + 5][32] __attribute__((aligned(64))) = {{V_X(0), V_X(1), V_X(2), V_X(3), V_X(4), V_X(5), V_X(6), V_X(7), V_X(8), V_X(9), V_X(10), V_X(11), V_X(12), V_X(13), V_X(14)}, {[V_FAR - 2] = V_X2(V_FAR - 2), [V_FAR] = V_X2(V_FAR), [V_FAR + 2] = V_X2(V_FAR + 2)}};       // each column with the next one, from some place in the line on. Then for eight columns that have two samples each
// Adds to the sums of eight lines at once, so that these and the lines that they take from stay in registers. w: weights by columns for lines that are `at` and so on mod ny, where rows says how many of these differ: 1, 2,
// or 0 for any. first: these are the first lines of a band, and what lies above it is in the sums already. ups: from so many lines, their own one included
#define V_8(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7)
static inline __attribute__((always_inline)) void v_add_wide(const VTogether *o, const __m512i *w, int at, int ny, const uint16_t *s, int64_t ss, __m512i *t, const int first, const int rows, const int ups, const uint16_t (*from)[32]) {
    #define V_IN_LINE(j) _mm512_loadu_si512(s - V_FAR + (j) * ss)
    #define V_LN(j) const __m512i l##j = V_IN_LINE(j); VIs t##j = (VIs)t[j];
    V_8(V_LN)
    const __m512i none = _mm512_setzero_si512(), u1 = first ? none : V_IN_LINE(-1), u2 = first ? none : V_IN_LINE(-2), u3 = first ? none : V_IN_LINE(-3), u4 = first || ups < 5 ? none : V_IN_LINE(-4); const int n = o->n; int i = 0;
    const __m512i *g[8]; if (!rows) for (int j = 0; j < 8; j++) g[j] = w + (at + j) % ny * n;
    #define V_W(j) (rows == 1 || (rows == 2 && !((j) & 1)) ? g0 : rows ? g1 : g[j][i])
    #define V_MAC(j, l) t##j = V_SADD(t##j, _mm512_permutexvar_epi16(x, l), V_W(j));
    #define V_UP(up, a, b, c, d, more) for (; i < o->end[up]; i++) { const __m512i x = _mm512_load_si512(from[V_FAR + o->x[i]]), g0 = rows ? w[i] : none, g1 = rows == 2 ? w[n + i] : none; if (!first || up < 1) { V_MAC(0, a) } if (!first || up < 2) { V_MAC(1, b) } if (!first || up < 3) { V_MAC(2, c) } V_MAC(3, d) more }
    V_UP(0, l0, l1, l2, l3, V_MAC(4, l4) V_MAC(5, l5) V_MAC(6, l6) V_MAC(7, l7))
    V_UP(1, u1, l0, l1, l2, V_MAC(4, l3) V_MAC(5, l4) V_MAC(6, l5) V_MAC(7, l6))
    V_UP(2, u2, u1, l0, l1, V_MAC(4, l2) V_MAC(5, l3) V_MAC(6, l4) V_MAC(7, l5))
    V_UP(3, u3, u2, u1, l0, V_MAC(4, l1) V_MAC(5, l2) V_MAC(6, l3) V_MAC(7, l4))
    if (ups > 4) V_UP(4, u4, u3, u2, u1, V_MAC(4, l0) V_MAC(5, l1) V_MAC(6, l2) V_MAC(7, l3))
    #define V_BACK(j) t[j] = (__m512i)t##j;
    V_8(V_BACK)
}
#endif
// Adds to t, with N from line to line, what these weights make of the samples that a unit sees. each: how many samples a line has for one of the unit; those above the first line are there
static void v_add_by(const VNearOf *o, int set, int u, int y0, const uint16_t *s, int64_t ss, int32_t *restrict t, int N, int lines, int each, const int ups) {
    const VTogether *const g = &o->two; const int ny = o->ny, n = g->n; const int32_t *const w = o->w + (size_t)((set * o->turns + u % o->turns) * ny * n) * 16;
#if VK_WIDE
    for (int j = 0; j < lines; j += 8) {
        __m512i a[8]; for (int i = 0; i < 8; i++) a[i] = N == 16 ? _mm512_load_si512(t + (j + i) * 16) : _mm512_castsi256_si512(_mm256_load_si256((const __m256i *)(t + (j + i) * 8)));
        #define V_ADDS(rows) if (ups == 5) v_add_wide(g, (const __m512i *)w, y0 + j, ny, s + j * ss, ss, a, 0, rows, 5, V_FROM[each == 2]); else v_add_wide(g, (const __m512i *)w, y0 + j, ny, s + j * ss, ss, a, 0, rows, 4, V_FROM[each == 2])
        if (ny == 1) { V_ADDS(1); } else if (ny == 2 && !((y0 + j) & 1)) { V_ADDS(2); } else { V_ADDS(0); }
        for (int i = 0; i < 8; i++) if (N == 16) _mm512_store_si512(t + (j + i) * 16, a[i]); else _mm256_store_si256((__m256i *)(t + (j + i) * 8), _mm512_castsi512_si256(a[i]));
    }
#elif VK_TWICE
    for (int j = 0; j < lines; j += 4) {
        __m256i a[4], b[4]; const __m256i *at[4];
        for (int i = 0; i < 4; i++) {
            const int32_t *const l = t + (j + i) * N; at[i] = (const __m256i *)w + (size_t)((y0 + j + i) % ny * n) * 2;
            if (N == 16) a[i] = _mm256_permute2x128_si256(V2_LOAD(l), V2_LOAD(l + 8), 0x20), b[i] = _mm256_permute2x128_si256(V2_LOAD(l), V2_LOAD(l + 8), 0x31); else a[i] = V2_LOAD(l);
        }
        if (N == 16) v_add_twice(g, at, s + j * ss, ss, a, b, 4, 4, 16, 1); else if (each == 2) v_add_twice(g, at, s + j * ss, ss, a, b, 4, 4, 8, 2); else v_add_twice(g, at, s + j * ss, ss, a, b, 4, 4, 8, 1);
        for (int i = 0; i < 4; i++) { int32_t *const l = t + (j + i) * N; if (N == 16) V2_STORE(l, _mm256_permute2x128_si256(a[i], b[i], 0x20)), V2_STORE(l + 8, _mm256_permute2x128_si256(a[i], b[i], 0x31)); else V2_STORE(l, a[i]); }
    }
#else
    for (int j = 0; j < lines; j++) for (int up = 0, i = 0; up < ups; up++) for (; i < g->end[up]; i++) {
        const uint16_t *restrict const l = s + (j - up) * ss + g->x[i]; const int32_t *restrict const y = w + (size_t)((y0 + j) % ny * n + i) * 16; int32_t *restrict const to = t + j * N;
        for (int x = 0; x < N; x++) to[x] = (int32_t)((uint32_t)to[x] + (uint32_t)((int16_t)y[x] * (int16_t)l[x * each]) + (uint32_t)((y[x] >> 16) * (int16_t)l[x * each + 1]));
    }
#endif
}
// What the places changed in a plane of the frame before
typedef struct { int rounds; VNearOf near, around[2]; } VChanged;
static const VChanged *v_changed(const VShape *h, const VFrame *r, int k, VChanged *o) {
    if (!r || v_places(r, k) < 2) return NULL;
    v_near_of(h, r, k, &o->near, 1); o->rounds = r->rounds[k]; for (int z = 0; z < o->rounds; z++) v_around_of(h, r, k, z, &o->around[z]);
    return o;
}
// That goes off the value of a unit, by the set that it had then. So units are sorted, and weights found, by what is left of it. s: its first sample as v_gather() has them, with VP_ST from line to line
static void v_take_off(const VBandOf *a, int k, int row, int u, const int16_t *s, const VChanged *o, int16_t *restrict z, int N, int uh) {
    const int set = a->r->set[k][row * a->h->uw + u], x0 = u * N, y0 = row * uh, sx = a->h->p[k].sx, fine = 15 - a->h->bits; int32_t t[V_UNIT * V_UNIT] __attribute__((aligned(64))) = {0};
    for (int i = 0; i < o->rounds; i++) {
        const int end = a->y0 + a->lines < a->H ? a->y0 + a->lines : a->H, there = y0 >= 2 && y0 + uh + 2 <= end; uint16_t them[V_UNIT + 4][32] __attribute__((aligned(64)));      // else as v_line() has them
        if (!there) for (int j = 0; j < uh + 4; j++) memcpy(them[j], v_line(a, i, y0 + j - 2) + (x0 << sx) - V_FAR, sizeof them[j]);
        v_add_by(&o->around[i], set, u, y0, there ? v_line(a, i, y0 + 2) + (x0 << sx) : them[4] + V_FAR, there ? a->h->p[i].st : 32, t, N, uh, 1 << sx, 5);
    }
    if (o->rounds) for (int i = 0; i < N * uh; i++) t[i] = (int32_t)((uint32_t)t[i] << fine);
    v_add_by(&o->near, set, u, y0, (const uint16_t *)s, VP_ST, t, N, uh, 1, 4);
    for (int i = 0; i < N * uh; i++) { const int v = z[i] - ((t[i] + 128) >> 8); z[i] = (int16_t)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }
}
// The inputs of a unit, less that of the base, times 1 << (15 - bits), so that the largest difference just fits into 16 bits; the last is the value itself. What is outside of the picture is 0
static inline __attribute__((always_inline)) void v_gather_(VBandOf *a, int q, int row, int u, const uint8_t *at, int K, int16_t (*restrict Z)[V_UNIT * V_UNIT], const VChanged *changed, const int N, const int uh) {
    const VShape *const h = a->h; const int k = a->k + q; const VPlane *const p = &h->p[k]; const VFrame *const f = a->f, *const r = a->r; const VInputs n = v_inputs(f, k); const int64_t st = p->st;
    const int x0 = u * N, y0 = row * uh, fine = 15 - h->bits, far = fine - h->ff, vs = N * uh / V_SHORTS, w = x0 + N <= p->W ? N : p->W - x0, lines = y0 + uh <= p->H ? uh : p->H - y0; const VMv m = f->mv[row * h->uw + u];
    // First all that they are made of, with VP_ST from line to line: samples nearby, from three lines above on, those of the frame before, and its errors
    int16_t base[V_UNIT * V_UNIT] __attribute__((aligned(64))), near[V_UNIT + 3][VP_ST] __attribute__((aligned(64))), edge[V_UNIT][VP_ST], moved[VP_W * VP_ST], errors[V_UNIT + 2][VP_ST], first[V_UNIT * V_UNIT]; const int16_t *left = near[3];
    static const int16_t none[V_UNIT * V_UNIT] __attribute__((aligned(64)));
    const uint16_t *line[V_UNIT + 3];
    for (int j = 0; j < uh + 3; j++) {
        const int y = y0 + j - 3 < p->H ? y0 + j - 3 : p->H - 1; const uint16_t *const l = line[j] = (y >= 0 ? f->s[k] + y * st : r ? r->s[k] : a->m->grey) + x0;
        for (int x = 0; x < VP_ST; x += V_SHORTS) V_ISTORE(near[j] + x, V_ILEFT(V_ILOAD(l - V_FAR + x), fine));
    }
    if (x0 < V_FAR) { for (int j = 0; j < uh; j++) for (int i = 0; i < V_FAR + N; i++) edge[j][i] = (int16_t)((x0 + i < V_FAR ? line[j + 2][i - V_FAR + 3] : line[j + 3][i - V_FAR]) << fine); left = edge[0]; }
    #define V_EACH(value) for (int v = 0; v < vs; v++) V_ISTORE(z + v * V_SHORTS, value)
    if (r) {
        v_beside_(p, r->s[k], x0 * 8 + (m.x * 2 >> p->sx), y0 * 8 + (m.y * 2 >> p->sy), fine, base, moved, N, uh);
        const int ex = v_there_x(p, x0, m, N), ey = v_there_y(p, y0, m);
        for (int j = 0; j < uh + 2; j++) { const int16_t *const l = r->e[k] + v_clamp(ey + j - 1, 0, p->H - 1) * st + ex - 1; for (int x = 0; x < N + 2; x += V_SHORTS) V_ISTORE(errors[j] + x, V_ILEFT(V_ILOAD(l + x), far)); }
    } else { int16_t *const z = base; V_EACH(v_lines_of(left + V_FAR - 1, VP_ST, v, N)); }
    const uint16_t *const g[2] = {n.beside ? v_guide(a, 0, x0, y0) : NULL, n.again ? v_guide(a, 1, x0, y0) : NULL};
    for (int c = 0; c <= K; c++) {
        const int i = c < K ? at[c] : -1; int16_t *restrict z = Z[c]; const int16_t *l, *b = base;
        if (i < 0) l = near[3] + V_FAR;
        else if (i < V_NEAR) l = (VN[i][1] ? near[3 + VN[i][1]] : left) + V_FAR + VN[i][0];
        else if (i < VI_BEFORE) l = moved + (1 + VT9[i - VI_THEN][1]) * VP_ST + 1 + VT9[i - VI_THEN][0];
        else if (i < VI_ACROSS) l = errors[1 + VE[i - VI_BEFORE][1]] + 1 + VE[i - VI_BEFORE][0], b = none;
        else {
            if (i >= VI_BESIDE) { const int z0 = i >= VI_AGAIN; const int8_t *const to = VB[i - (z0 ? VI_AGAIN : VI_BESIDE)]; const int16_t *const own = (const int16_t *)g[z0], *const o = own + to[1] * VG_ST + to[0]; V_EACH(V_ILEFT(V_ISUB(v_lines_of(o, VG_ST, v, N), v_lines_of(own, VG_ST, v, N)), fine)); }
            else if (i > VI_ACROSS) { int16_t *const o = first; for (int j = 0; j < lines; j++) memcpy(o + j * N, f->e[1] + (y0 + j) * st + x0, (size_t)N * 2); V_EACH(V_ILEFT(V_ILOAD(o + v * V_SHORTS), far)); }
            else {
                const VPlane *const l0 = &h->p[0];
                for (int j = 0; j < lines; j++) {
                    const int y = y0 + j; const int16_t *restrict const e0 = f->e[0] + ((int64_t)y << p->sy) * l0->st + ((int64_t)x0 << p->sx), *restrict const e1 = ((y << p->sy) + p->sy) < l0->H ? e0 + (p->sy ? l0->st : 0) : e0; int16_t *restrict const o = first + j * N;
                    if (p->sx) for (int x = 0; x < N; x++) o[x] = (int16_t)((e0[2 * x] + e0[2 * x + 1] + e1[2 * x] + e1[2 * x + 1] + 2) >> 2); else for (int x = 0; x < N; x++) o[x] = (int16_t)((e0[x] + e1[x] + 1) >> 1);
                }
                V_EACH(V_ILEFT(V_ILOAD(first + v * V_SHORTS), far));
            }
            goto cut;
        }
        V_EACH(V_ISUB(v_lines_of(l, VP_ST, v, N), V_ILOAD(b + v * V_SHORTS)));
        if (i < 0 && changed) { if (x0 < V_FAR) for (int j = 0; j < uh; j++) memcpy(near[3 + j], edge[j], V_FAR * 2); v_take_off(a, k, row, u, near[3] + V_FAR, changed, z, N, uh); }
    cut:
        if (w < N || lines < uh) for (int j = 0; j < uh; j++) for (int x = j < lines ? w : 0; x < N; x++) z[j * N + x] = 0;
    }
}
// -> how many samples it has with those outside of the picture, which are 0
static int v_gather(VBandOf *a, int q, int row, int u, const uint8_t *at, int K, int16_t (*Z)[V_UNIT * V_UNIT], const VChanged *changed) {       // changed: NULL if no places do
    if (a->N == 16) { if (a->uh == 16) v_gather_(a, q, row, u, at, K, Z, changed, 16, 16); else v_gather_(a, q, row, u, at, K, Z, changed, 16, 8); } else if (a->uh == 16) v_gather_(a, q, row, u, at, K, Z, changed, 8, 16); else v_gather_(a, q, row, u, at, K, Z, changed, 8, 8);
    return a->N * a->uh;
}
static inline int v_inside(const VBandOf *a, int row, int u, int *w, int *lines) { const int x = a->W - u * a->N, y = a->H - row * a->uh; *w = x < a->N ? x : a->N; *lines = y < a->uh ? y : a->uh; return *w * *lines; }      // samples of a unit within the picture
// Weights for the samples of a unit, as roots: less where errors are large anyway, and those cost more bits. That is told by the errors around a sample, the nearer ones above all, since its own one is what is to
// become smaller: if it counted too, each unit would keep to the weights that it has. -> the mean of what they count is n over this
#pragma GCC push_options
#pragma GCC optimize ("no-math-errno", "no-trapping-math")
static inline __attribute__((always_inline)) float v_care_(const int16_t (*restrict Z)[V_UNIT * V_UNIT], const float *w, int K, int bits, int wd, int hh, int16_t *restrict root, const int N, const int uh) {
    uint16_t t[V_UNIT + 4][V_UNIT + 4], three[V_UNIT + 4][V_UNIT], five[V_UNIT + 4][V_UNIT], b3[V_UNIT * V_UNIT] __attribute__((aligned(64))), b5[V_UNIT * V_UNIT] __attribute__((aligned(64))), own[V_UNIT * V_UNIT] __attribute__((aligned(64)));
    float heavy = 0; for (int i = 0; i < K; i++) if (fabsf(w[i]) > heavy) heavy = fabsf(w[i]);
    int up = heavy < 3.9f ? 13 : 11;                     // e: errors, where a step of 8 bits is 1 << (up - 8)
    for (;; up = 11) {
        VI by[V_IN]; for (int i = 0; i < K; i++) by[i] = V_IALL(lrintf(w[i] * (float)(1 << up)));
        const VI value = V_IALL(1 << up);
        for (int n = 0; n < N * uh; n += V_SHORTS) {
            VI e = V_TIMES(V_ILOAD(Z[K] + n), value); for (int i = 0; i < K; i++) e = V_ISUB(e, V_TIMES(V_ILOAD(Z[i] + n), by[i]));
            V_ISTORE(own + n, e);
        }
        uint16_t most = 0; for (int n = 0; n < N * uh; n++) { const int16_t e = (int16_t)own[n]; const uint16_t z = (uint16_t)(e < 0 ? -e : e); own[n] = z; most = z > most ? z : most; }
        if (most <= 2621 || up == 11) break;             // so that 25 of them fit into 16 bits. Larger ones are asked for on a rougher scale
    }
    for (int n = 0; n < N * uh; n++) own[n] = own[n] < 2621 ? own[n] : 2621;
    for (int y = 0; y < hh; y++) {
        uint16_t *restrict const r = t[y + 2] + 2;
        memcpy(r, own + y * N, (size_t)N * 2); r[N] = r[N + 1] = 0;
        for (int i = 1; i <= 2; i++) r[-i] = r[i < wd ? i : 0], r[wd - 1 + i] = r[wd - 1 - i >= 0 ? wd - 1 - i : wd - 1];       // as if mirrored at the edges
    }
    for (int y = 0; y < hh; y++) {
        const uint16_t *restrict const r = t[y + 2] + 2; uint16_t *restrict const o3 = three[y + 2], *restrict const o5 = five[y + 2];
        for (int x = 0; x < N; x++) { const uint16_t z = (uint16_t)(r[x - 1] + r[x] + r[x + 1]); o3[x] = z; o5[x] = (uint16_t)(z + r[x - 2] + r[x + 2]); }
    }
    for (int i = 1; i <= 2; i++) {
        const int a = 2 + (i < hh ? i : 0), b = 2 + (hh - 1 - i >= 0 ? hh - 1 - i : hh - 1);
        memcpy(three[2 - i], three[a], sizeof three[0]); memcpy(five[2 - i], five[a], sizeof five[0]); memcpy(three[hh + 1 + i], three[b], sizeof three[0]); memcpy(five[hh + 1 + i], five[b], sizeof five[0]);
    }
    for (int y = 0; y < hh; y++) {
        const uint16_t (*const a)[V_UNIT] = (const uint16_t (*)[V_UNIT])three + y, (*const b)[V_UNIT] = (const uint16_t (*)[V_UNIT])five + y; uint16_t *restrict const o3 = b3 + y * N, *restrict const o5 = b5 + y * N;
        for (int x = 0; x < N; x++) o3[x] = (uint16_t)(a[1][x] + a[2][x] + a[3][x]), o5[x] = (uint16_t)(b[0][x] + b[1][x] + b[2][x] + b[3][x] + b[4][x]);
    }
    const float step = 1.0f / (float)(1 << (up - 8)), c5 = 0.45f / 14 * step, c3 = 0.4f / 14 * step, c1 = -0.85f / 14 * step, add = bits > 8 ? 0.0626f : (float)VO.floor, one = 1 << 13; float s = 0;      // all as if values had 8 bits. With more, errors may be smaller than a step of these, down to where the largest root just fits into 16 bits
    if (hh < uh) for (int n = hh * N; n < N * uh; n++) b5[n] = b3[n] = own[n] = 65535;
    float g[V_UNIT * V_UNIT];
    for (int n = 0; n < N * uh; n += V_FLOATS) { const VFs e = c5 * v_from16(b5 + n) + c3 * v_from16(b3 + n) + c1 * v_from16(own + n), z = 1 / (add + e * e); memcpy(g + n, &z, sizeof z); v_to16(root + n, v_root(z) * one); }
    if (wd == N && hh == uh) { VFs v = {0}; for (int n = 0; n < N * uh; n += V_FLOATS) v += v_fs(g + n); for (int i = 0; i < V_FLOATS; i++) s += v[i]; }
    else for (int y = 0; y < hh; y++) for (int x = 0; x < wd; x++) s += g[y * N + x];
    return s / (float)(1 << 2 * (bits - 8));
}
#pragma GCC pop_options
static float v_care(const int16_t (*Z)[V_UNIT * V_UNIT], const float *w, int K, const VBandOf *a, int wd, int hh, int16_t *root) {
    const int b = a->h->bits;
    return a->N == 16 ? a->uh == 16 ? v_care_(Z, w, K, b, wd, hh, root, 16, 16) : v_care_(Z, w, K, b, wd, hh, root, 16, 8) : a->uh == 16 ? v_care_(Z, w, K, b, wd, hh, root, 8, 16) : v_care_(Z, w, K, b, wd, hh, root, 8, 8);
}
// The least of what the sets cost with what it takes to say so (the first one, if several are alike), and by how much the next one costs more. l, u, t: the sets of the units to the left, above and
// before, or -1, which are said in fewer bits. Those to the left and above may be gone. second: that next one, if it's wanted
static inline __attribute__((always_inline)) float v_minf(VFs v) {
#if defined(__AVX512F__)
    return _mm512_reduce_min_ps((__m512)v);
#elif defined(__AVX__)
    __m128 m = _mm_min_ps(_mm256_castps256_ps128((__m256)v), _mm256_extractf128_ps((__m256)v, 1)); m = _mm_min_ps(m, _mm_movehl_ps(m, m)); return _mm_cvtss_f32(_mm_min_ss(m, _mm_shuffle_ps(m, m, 1)));
#else
    float m = v[0]; for (int i = 1; i < V_FLOATS; i++) if (v[i] < m) m = v[i];
    return m;
#endif
}
static inline __attribute__((always_inline)) int v_mini(VIs v) {
#if defined(__AVX512F__)
    return _mm512_reduce_min_epi32((__m512i)v);
#elif defined(__AVX2__)
    __m128i m = _mm_min_epi32(_mm256_castsi256_si128((__m256i)v), _mm256_extracti128_si256((__m256i)v, 1)); m = _mm_min_epi32(m, _mm_shuffle_epi32(m, 0x4e)); return _mm_cvtsi128_si32(_mm_min_epi32(m, _mm_shuffle_epi32(m, 1)));
#else
    int m = v[0]; for (int i = 1; i < V_FLOATS; i++) if (v[i] < m) m = v[i];
    return m;
#endif
}
#define V_ELSE(is, a, b) (((VIs)(a) & (is)) | ((VIs)(b) & ~(is)))
static const int32_t V_COUNT[16] __attribute__((aligned(64))) = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
// says: 1e30 for those that aren't there
static inline __attribute__((always_inline)) int v_least(const VFs *restrict cost, const VFs *restrict says, float gain, int sets, int l, int u, int t, float *loss, int *second) {
    VFs a = (VFs){0} + 1e30f, a2 = a; VIs at = {0}, at2 = at, mine; const VFs none = {0}, one = none + 1, more = none + 2.5f; const VIs l_ = (VIs){0} + (l < sets ? l : -1), u_ = (VIs){0} + (u < sets ? u : -1), t_ = (VIs){0} + t; const int n = (sets + V_FLOATS - 1) / V_FLOATS;
    memcpy(&mine, V_COUNT, sizeof mine);
    for (int i = 0; i < n; i++, mine += V_FLOATS) {
        const VIs is = cost[i] > none; const VFs say = (VFs)V_ELSE((mine == l_) | (mine == u_), one, V_ELSE(mine == t_, more, says[i])), z = gain * (VFs)((VIs)cost[i] & is) + say;
        const VIs less = z < a; const VFs other = (VFs)V_ELSE(less, a, z); const VIs next = other < a2; if (second) at2 = V_ELSE(next, V_ELSE(less, at, mine), at2);
        a = (VFs)V_ELSE(less, z, a); at = V_ELSE(less, mine, at); a2 = (VFs)V_ELSE(next, other, a2);
    }
    const float m1 = v_minf(a); const VIs same = a == none + m1; const int best = v_mini(V_ELSE(same, at, (VIs){0} + 0x7fffffff));
    const VIs own = at == (VIs){0} + best; const VFs others = (VFs)V_ELSE(own, a2, a); const float m2 = v_minf(others); *loss = m2 - m1;
    if (second) *second = v_mini(V_ELSE(others == none + m2, V_ELSE(own, at2, at), (VIs){0} + 0x7fffffff));
    return best;
}
static double v_wcost(const float *w, const float *was, int K) {      // about how many bits a set takes, as changes from another
    double b = 0, m = 0;
    for (int i = 0; i < K; i++) m += fabs(w[i] - was[i]) * 256;
    m = m / K + 0.1;
    const double th = m / (1 + m), a = -log2(1 - th), c = -log2(th);
    for (int i = 0; i < K; i++) { const double d = fabs(w[i] - was[i]) * 256; b += a + d * c + (d > 0); }
    return b + 5;
}
enum { V_TEAM = 8, V_SHARED = 140 };                     // the most threads that share a frame, and about how many units of it each has at the least
enum { V_HEAVY = 12, V_HEAVY_BY = 30 };                  // the weights of a set without their signs add up to less than this, so that errors stay small and each fits what v_side() takes; their changes by places
// Which inputs a plane takes, for so many frames. More of them foretell better, but each has its weights in every set, and takes time. On some of the units: those that are as busy as each other get weights
// for all inputs together. Then one input after the other goes, always the one that is missed the least, as long as it saves less than it costs. What is left without one, and the weights of the others then,
// follow from the inverse of the products, which changes little each time
enum { V_KINDS = 16 };
typedef struct { double M[V_IN][V_IN], w[V_IN], left, n; } VKind;
static int v_invert(double (*M)[V_IN], int K) {
    for (int p = 0; p < K; p++) {
        const double d = M[p][p]; if (!(d > 1e-12)) return 0;
        M[p][p] = 1; for (int j = 0; j < K; j++) M[p][j] /= d;
        for (int i = 0; i < K; i++) if (i != p) { const double c = M[i][p]; M[i][p] = 0; for (int j = 0; j < K; j++) M[i][j] -= c * M[p][j]; }
    }
    return 1;
}
// Takes inputs away until only those of `to` are left, or if that is 0, until each of them saves more than `price` in bits for each sample. -> the bits a sample that this costs in all
static double v_without(VKind *kind, int kinds, double seen, const uint8_t *at, int K, uint64_t *use, uint64_t to, double price) {
    double cost = 0;
    for (;;) {
        double fewest = 0; int is = -1, kept = 0;
        for (int i = 0; i < K; i++) if (*use >> at[i] & 1) {
            kept++;
            if (to >> at[i] & 1) continue;
            double b = 0; for (int j = 0; j < kinds; j++) b += kind[j].n * 0.5 * log2(1 + kind[j].w[i] * kind[j].w[i] / (kind[j].M[i][i] * kind[j].left));
            if (is < 0 || b < fewest) fewest = b, is = i;
        }
        if (is < 0 || (!to && fewest / seen > price && kept <= V_PICK)) return cost;
        cost += fewest / seen;
        for (int j = 0; j < kinds; j++) {
            VKind *const d = &kind[j]; const double by = 1 / d->M[is][is], w = d->w[is]; const double *restrict row = d->M[is]; d->left += w * w * by;
            for (int i = 0; i < K; i++) if (i != is && *use >> at[i] & 1) { const double c = d->M[i][is] * by; double *restrict m = d->M[i]; d->w[i] -= c * w; for (int l = 0; l < K; l++) m[l] -= c * row[l]; }
        }
        *use &= ~(1ull << at[is]);
    }
}
// had: those that it takes now, 0 if new sets have to be sent anyway. enough: whether there was enough to look at
// Numbers from 0 on in order
static void v_sort(float *x, int n) {
    if (n < 256) { for (int gap = n / 2; gap; gap /= 2) for (int i = gap; i < n; i++) { const float z = x[i]; int j = i; for (; j >= gap && x[j - gap] > z; j -= gap) x[j] = x[j - gap]; x[j] = z; } return; }
    uint32_t *const a = got(malloc((size_t)n * 8)), *const b = a + n; memcpy(a, x, (size_t)n * 4);
    for (int turn = 0; turn < 4; turn++) {               // by their bits, 8 at a time
        const uint32_t *const from = turn & 1 ? b : a; uint32_t *const to = turn & 1 ? a : b; int at[257] = {0};
        for (int i = 0; i < n; i++) at[(from[i] >> 8 * turn & 255) + 1]++;
        for (int i = 0; i < 256; i++) at[i + 1] += at[i];
        for (int i = 0; i < n; i++) to[at[from[i] >> 8 * turn & 255]++] = from[i];
    }
    memcpy(x, a, (size_t)n * 4); free(a);
}
static uint64_t v_choose(const VShape *h, VFrame *f, const VFrame *r, int k, int frames, uint64_t had, int *enough, VRoom *rooms, int threads) {
    const int base = v_base(f->first), q = h->two && k == 2, units = h->uw * h->uh; const uint64_t may = v_may(h, k, f->first);
    int live = 0, n = 0; for (int b = 0; b < units; b++) live += !f->copy[b];
    *enough = live >= 32;
    if (!*enough) return had ? had : may & (0xffffull | 1ull << VI_BEFORE | ((1ull << V_THEN) - 1) << VI_THEN | 3ull << VI_ACROSS);
    uint8_t at[V_IN]; const int K = v_picks(may, base, at), len = (K + 1) * (K + 2) / 2, each = live / VO.look + 1;
    f->use[k] = may; v_uses(f, k);
    int *const some = got(malloc((size_t)(live / each + 1) * sizeof *some)); for (int b = 0, c = 0; b < units; b++) if (!f->copy[b]) { if (c % each == c / each * 7 % each) some[n++] = b; c++; }
    const VCov cov = {got(aligned_alloc(64, (size_t)n * V_COVS_ALL * 2 * sizeof *cov.q)), got(malloc((size_t)n * sizeof *cov.by)), (int64_t)n * V_COVS_ALL}; float *const busy = got(malloc((size_t)n * sizeof *busy)); int *const size = got(calloc((size_t)n, sizeof *size)); uint8_t *const set = got(calloc((size_t)n, 1));
    float guess[V_IN] = {0};
    for (int again = 0; again < 2; again++) {            // all units alike, for the first guess, which says where little is to be expected of the samples
        const int by = again ? 1 : 3;
V_SHARE
        for (int c = 0; c < n; c += by) {
            int16_t Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT]; const int b = some[c], y = b / h->uw, x = b % h->uw; int wd, hh;
            VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
            size[c] = v_inside(&a, y, x, &wd, &hh); if (wd <= 0 || hh <= 0) { size[c] = 0; busy[c] = 0; cov.by[c] = 0; memset(cov.q + (size_t)c * V_COVS_ALL, 0, V_COVS_ALL * sizeof *cov.q); continue; }
            const int N = v_gather(&a, q, y, x, at, K, Z, NULL);
            if (again) busy[c] = (float)size[c] / v_care((const int16_t (*)[V_UNIT * V_UNIT])Z, guess, K, &a, wd, hh, root); else for (int i = 0; i < V_UNIT * V_UNIT; i++) root[i] = 1 << 13;
            v_sums(cov.q + (size_t)c * V_COVS_ALL, cov.rest, &cov.by[c], (const int16_t (*)[V_UNIT * V_UNIT])Z, root, K, N);
        }
        if (again) break;
        float all[V_COV_ALL] = {0}; for (int c = 0; c < n; c += by) v_cov_add(all, cov.q + (size_t)c * V_COVS_ALL, cov.by[c], cov.rest, len);
        double w[V_IN], sum = 0; if (v_solve(all, K, w)) for (int i = 0; i < K; i++) sum += fabs(w[i]); else sum = V_HEAVY;
        if (sum < V_HEAVY) for (int i = 0; i < K; i++) guess[i] = (float)w[i];
    }
    const int kinds = n / 24 + 1 < V_KINDS ? n / 24 + 1 : V_KINDS;
    float *const sorted = got(malloc((size_t)n * sizeof *sorted)); memcpy(sorted, busy, (size_t)n * sizeof *sorted);
    v_sort(sorted, n);
    for (int c = 0; c < n; c++) while (set[c] < kinds - 1 && busy[c] >= sorted[(int64_t)n * (set[c] + 1) / kinds]) set[c]++;
    float (*const sum)[V_COV_ALL] = got(malloc(V_KINDS * sizeof *sum)); VQuads *const W = got(aligned_alloc(64, sizeof *W));
    for (int it = 0; it < 4; it++) {                     // which units are alike
        memset(sum, 0, V_KINDS * sizeof *sum);
        for (int c = 0; c < n; c++) v_cov_add(sum[set[c]], cov.q + (size_t)c * V_COVS_ALL, cov.by[c], cov.rest, len);
        if (it == 3) break;
        float all[V_KINDS][V_IN];
        for (int j = 0; j < kinds; j++) { double w[V_IN], heavy = 0; int ok = v_solve(sum[j], K, w); if (ok) for (int i = 0; i < K; i++) heavy += fabs(w[i]); ok &= heavy < V_HEAVY; for (int i = 0; i < K; i++) all[j][i] = ok ? (float)w[i] : guess[i]; }
        v_quads_new(W, all[0], V_IN, K, kinds);
V_SHARE
        for (int c = 0; c < n; c++) { VFs cost[V_WAYS]; v_quads(cov.q + (size_t)c * V_COVS_ALL, cov.by[c], cov.rest, W, K, kinds, cost); int best = 0; for (int j = 1; j < kinds; j++) if (((float *)cost)[j] < ((float *)cost)[best]) best = j; set[c] = (uint8_t)best; }
    }
    VKind *const kind = got(malloc(2 * V_KINDS * sizeof *kind)); int real = 0; double seen = 0; uint64_t use = may, old = may;
    for (int j = 0; j < kinds; j++) {
        VKind *const d = &kind[real]; const float *const c = sum[j]; double tr = 0; d->n = 0;
        for (int i = 0; i < n; i++) if (set[i] == j) d->n += size[i];
        for (int i = 0; i < K; i++) tr += c[v_at(i, i, K)];
        for (int i = 0; i < K; i++) { for (int l = 0; l < K; l++) d->M[i][l] = c[v_at(i < l ? i : l, i < l ? l : i, K)]; d->M[i][i] += tr / K * VO.ridge + 0.05; }
        if (d->n < 1 || !v_invert(d->M, K)) continue;
        d->left = c[len - 1]; for (int i = 0; i < K; i++) { double w = 0; for (int l = 0; l < K; l++) w += d->M[i][l] * c[v_at(l, K, K)]; d->w[i] = w; d->left -= w * c[v_at(i, K, K)]; }
        if (d->left < 1e-3 * d->n) d->left = 1e-3 * d->n;
        seen += d->n; real++;
    }
    // what an input costs, in bits for each sample: its weights in each set, for the first frame and for the changes after it, and the time for it, which is worth some bits too
    const double all = (double)live * (h->p[k].sx ? V_UNIT / 2 : V_UNIT) * (h->p[k].sy ? V_UNIT / 2 : V_UNIT) * frames, sets = live / 8 < VO.sets ? live / 8 : VO.sets, price = sets * (VO.new_bits + VO.on_bits * (frames - 1)) / all + VO.time_bits;
    memcpy(kind + V_KINDS, kind, V_KINDS * sizeof *kind);
    const double lost = v_without(kind, real, seen, at, K, &use, 0, price); int taken = __builtin_popcountll(use) - 1;
    if (had) {                                           // new sets have to pay for all weights that are sent again. And others look better than they are, since they were chosen by just these units
        const double now = v_without(kind + V_KINDS, real, seen, at, K, &old, had, price) + (__builtin_popcountll(had) - 1) * price;
        if (VO.say > 1) fprintf(stderr, "plane %d: %.5f bits a sample with the inputs as they are, %.5f with others, and %.5f to say so\n", k, now, lost + taken * price, sets * taken * VO.new_bits / all);
        if (now < lost + taken * price + sets * taken * VO.new_bits / all + VO.sure) use = had;
    }
    if (!real) use = had ? had : may & (0xffffull | 1ull << VI_BEFORE | ((1ull << V_THEN) - 1) << VI_THEN | 3ull << VI_ACROSS);
    if (VO.say > 1 && use != had) {
        fprintf(stderr, "plane %d takes %d of %d inputs%s, for %d frames:", k, taken, K, f->first ? " in its first frame" : "", frames);
        for (int i = 0; i < V_IN; i++) if (use >> i & 1) { if (i < VI_THEN) fprintf(stderr, " %d,%d", VN[i][0], VN[i][1]); else if (i < VI_BEFORE) fprintf(stderr, " t%d,%d", VT9[i - VI_THEN][0], VT9[i - VI_THEN][1]); else if (i < VI_ACROSS) fprintf(stderr, " e%d,%d", VE[i - VI_BEFORE][0], VE[i - VI_BEFORE][1]); else if (i < VI_BESIDE) fprintf(stderr, " %c", 'x' + i - VI_ACROSS); else fprintf(stderr, " %c%d,%d", i < VI_AGAIN ? 'f' : 'g', VB[(i - VI_BESIDE) % V_BESIDE][0], VB[(i - VI_BESIDE) % V_BESIDE][1]); }
        fprintf(stderr, "\n");
    }
    free(kind); free(sum); free(W); free(sorted); free(set); free(size); free(busy); free(cov.q); free(cov.by); free(some);
    return use;
}
// v_solve() for up to V_BY sets, each in a lane of its own. -> which of them have a solution
#if defined(__AVX512F__)
enum { V_BY = 8 };
#elif defined(__AVX__)
enum { V_BY = 4 };
#else
enum { V_BY = 2 };
#endif
typedef double VDs __attribute__((vector_size(8 * V_BY))); typedef int64_t VLs __attribute__((vector_size(8 * V_BY)));
static inline __attribute__((always_inline)) VDs v_rootd(VDs v) {
#if defined(__AVX512F__)
    return (VDs)_mm512_sqrt_pd((__m512d)v);
#elif defined(__AVX__)
    return (VDs)_mm256_sqrt_pd((__m256d)v);
#else
    for (int i = 0; i < V_BY; i++) v[i] = sqrt(v[i]);
    return v;
#endif
}
static void v_solves(const float *c, int each, int n, int K, double *w, int wide, uint8_t *ok) {     // c[l * each], w[l * wide]: of set l
    const int len = (K + 1) * (K + 2) / 2 - 1; VDs A[V_COV_BY], x[V_BYS], by[V_BYS], tr = {0}; VLs bad = {0};
    for (int e = 0; e < len; e++) { VDs v; for (int l = 0; l < V_BY; l++) v[l] = c[(l < n ? l : 0) * each + e]; A[e] = v; }
    for (int i = 0; i < K; i++) tr += A[v_at(i, i, K)];
    tr = tr * (VO.ridge / K) + 0.05;
    for (int i = 0; i < K; i++) A[v_at(i, i, K)] += tr;
    for (int j = 0; j < K; j++) {                        // row by row, each from its diagonal on. The last column is what the inputs have in common with the value
        VDs *const a = A + v_at(j, j, K), *t = a + (K + 1 - j); const int m = K + 1 - j; const VLs none = a[0] <= 1e-9; bad |= none;
        by[j] = 1 / v_rootd((VDs)(((VLs)a[0] & ~none) | ((VLs)((VDs){0} + 1) & none)));
        for (int i = 1; i < m; i++) a[i] *= by[j];
        for (int k = 1; k < m - 1; k++) { const VDs f = a[k]; for (int i = k; i < m; i++) t[i - k] -= f * a[i]; t += m - k; }
    }
    for (int i = K - 1; i >= 0; i--) { const VDs *const a = A + v_at(i, i, K); VDs z = a[K - i]; for (int k = i + 1; k < K; k++) z -= a[k - i] * x[k]; x[i] = z * by[i]; }
    for (int l = 0; l < n; l++) { ok[l] = !bad[l]; for (int i = 0; i < K; i++) w[l * wide + i] = x[i][l]; }
}
enum { V_NONE = 255 };
typedef struct { float more; int set; } VNext;           // the set that came second for a unit, if that was close, and by how many bits more it is said in
typedef struct { float w[V_SETS][V_IN], (*sum)[V_COV]; int idle[V_SETS], pause, left, due, calm; int seen, by_due, by_pause, joined, looked, look; int16_t by[V_NEAR][V_PLACES], around[2][V_ROUND][V_PLACES]; VNext *next; } VLearn;       // the packer's own notes of a plane: weights without the base; sums of the frames before; for how many of them nobody took a set; how many go by between tries of new ones, and until the next; next: the other set of each unit, see v_again()
// Units that are as in the frame before have the set that the decoder will take for them
static void v_same_sets(const VShape *h, VFrame *f, int k) { uint8_t *const set = f->set[k]; for (int b = 0; b < h->uw * h->uh; b++) if (f->copy[b]) set[b] = b % h->uw ? set[b - 1] : b >= h->uw ? set[b - h->uw] : 0; }
// Sets go on from frame to frame. New ones may join them, which have to save more than they cost. That is tried again and again, as long as some do; more: now in any case, 2: since the frame before was the first of a film after all. Returns how many did
static int v_sets(const VShape *h, VFrame *f, const VFrame *r, int k, int more, VLearn *L, VRoom *rooms, const VCov *cov, const VChanged *changed, int frames, int threads) {
    const int q = h->two && k == 2, base = v_base(f->first), must_new = f->first || !r || r->first; const uint64_t had = must_new ? 0 : r->use[k];       // q: the second one of its band
    int live = 0; for (int b = 0; b < h->uw * h->uh; b++) live += !f->copy[b];
    const int burst = live > 2 * L->seen;                // much more of the picture moves than when they were chosen
    L->look = must_new || more || burst;
    if (L->look || L->due <= 0) {
        int enough; f->use[k] = v_choose(h, f, r, k, burst ? 1 : frames, had, &enough, rooms, threads); L->seen = live;
        L->calm = must_new || more || f->use[k] != had ? 0 : L->calm + 1; L->due = !enough ? 0 : VO.again << (L->calm < 2 ? L->calm : 2);
        // Those of the first frame that isn't alone may be of little use for the next ones: a film may begin with a picture that stands still or has less noise, and the errors of a frame that is alone are of
        // another kind. So where most of the picture moves, there is a look at them again soon
        if (enough && (must_new || more > 1) && !f->first && 2 * live >= h->uw * h->uh) L->due = VO.second - 1;
    } else f->use[k] = had, L->due--;
#ifdef V_WILD                                            // for tests: inputs that nobody would choose, and others at any time
    const uint32_t z = ((uint32_t)frames * 2654435761u ^ (uint32_t)f->s[k][h->p[k].st + 3] * 40503u ^ (uint32_t)k << 20) * 48271u;
    if (z >> 28 < 6) {
        uint64_t any = (z | 1) * 0x9e3779b97f4a7c15ull; any = (any ^ any >> 29 ^ any << 17) & v_may(h, k, f->first) & ~(1ull << base);
        while (__builtin_popcountll(any) > V_PICK) any &= any - 1;
        f->use[k] = any | 1ull << base;
    }
#endif
    v_uses(f, k);
    const int fresh = f->anew[k] = (uint8_t)(f->use[k] != had);
    uint8_t at[V_IN]; const int K = v_picks(f->use[k], base, at), len = (K + 1) * (K + 2) / 2, units = h->uw * h->uh, before = fresh ? 0 : r->sets[k];
    more = more || fresh || L->left <= 0;
    const int tried = more;
    if (!more) L->left--;
    uint8_t *const set = f->set[k];
    float (*was)[V_IN] = got(malloc(sizeof L->w));
    memcpy(was, L->w, sizeof L->w);
    float guess[V_IN] = {0};
    if (fresh) {                                         // a first guess: one set for some of the units, without what the places changed before, and with it
        const int each = units / 400 + 1, rows = h->uh, ways = changed ? 2 : 1; const VChanged *const by[2] = {NULL, changed};
        float (*const all)[V_COV] = got(calloc((size_t)ways, sizeof *all)), (*const part)[V_COV] = got(calloc((size_t)(rows * ways), sizeof *part));
V_SHARE
        for (int y = 0; y < rows; y++) {
            int16_t Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT], c[2 * V_COVS]; float each1; int wd, hh;
            VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
            for (int i = 0; i < V_UNIT * V_UNIT; i++) root[i] = 1 << 13;
            for (int x = y * 7 % each; x < h->uw; x += each) {
                if (f->copy[y * h->uw + x] || v_inside(&a, y, x, &wd, &hh) <= 0 || wd <= 0) continue;
                for (int o = 0; o < ways; o++) { const int N = v_gather(&a, q, y, x, at, K, Z, by[o]); v_sums(c, V_COVS, &each1, (const int16_t (*)[V_UNIT * V_UNIT])Z, root, K, N); v_cov_add(part[y * ways + o], c, each1, V_COVS, len); }
            }
        }
        float left[2] = {0}, w[2][V_IN] = {{0}};
        for (int o = 0; o < ways; o++) {
            for (int y = 0; y < rows; y++) for (int i = 0; i < len; i++) all[o][i] += part[y * ways + o][i];
            double v[V_IN], sum = 0;
            if (v_solve(all[o], K, v)) for (int i = 0; i < K; i++) sum += fabs(v[i]); else sum = V_HEAVY;
            if (sum < V_HEAVY) for (int i = 0; i < K; i++) w[o][i] = (float)v[i];
            left[o] = v_quad(all[o], w[o], K);
        }
        if (changed && left[1] >= left[0]) changed = NULL;                      // that belonged to other weights. In films by a camera it left 3 to 4 times as much of the first plane in the first frame that had one before it, and half as much of the colors
        memcpy(guess, w[changed != NULL], sizeof guess);
        free(all); free(part);
    }
    float *const busy = got(calloc((size_t)units, sizeof *busy));
V_SHARE
    for (int y = 0; y < h->uh; y++) {
        VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2); VFour four; four.n = 0; const int some = a.N * a.uh;
        for (int x = 0; x < h->uw; x++) {
            const int b = y * h->uw + x;
            if (f->copy[b]) continue;
            int wd, hh; const int inside = v_inside(&a, y, x, &wd, &hh);
            if (wd <= 0 || hh <= 0) { cov->by[b] = 0; memset(cov->q + (size_t)b * V_COVS, 0, V_COVS * sizeof *cov->q); continue; }        // the picture ends before it in this plane
            int16_t (*const Z)[V_UNIT * V_UNIT] = four.Z[four.n], *const root = four.root[four.n]; four.unit[four.n++] = b;
            v_gather(&a, q, y, x, at, K, Z, changed);
            busy[b] = (float)inside / v_care((const int16_t (*)[V_UNIT * V_UNIT])Z, fresh ? guess : was[r->set[k][b]], K, &a, wd, hh, root);
            v_sums_of(&four, cov, K, some, some > 128);
        }
        v_sums_of(&four, cov, K, some, 1);
    }
    int sets = before; uint8_t new[V_SETS] = {0};
    if (more) {                                          // sets to begin with: units that are as busy as each other
        float *sorted = got(malloc((size_t)units * sizeof *sorted)); int c = 0;
        for (int b = 0; b < units; b++) if (!f->copy[b]) sorted[c++] = busy[b];
        v_sort(sorted, c);
        const int want = c / 8 < 1 ? 1 : c / 8 < VO.sets ? c / 8 : VO.sets; int some = 0, place[V_SETS];
        for (int j = before; j < V_SETS && some < want; j++) place[some++] = j, sets = j + 1;
        for (int j = 0; j < before && some < want; j++) if (L->idle[j] >= VO.idle) place[some++] = j;
        for (int m = 0; m < some; m++) { const int j = place[m]; new[j] = 1; L->idle[j] = 0; memcpy(L->w[j], guess, sizeof guess); memset(L->sum[j], 0, sizeof L->sum[j]); }
        float ends[V_SETS]; for (int m = 0; m < some - 1; m++) ends[m] = sorted[(int64_t)c * (m + 1) / some];
        for (int b = 0; b < units && some; b++) { int m = 0; if (!f->copy[b]) for (int n = some - 1; n; ) { const int half = n / 2; if (busy[b] >= ends[m + half]) m += half + 1, n -= half + 1; else n = half; } set[b] = (uint8_t)place[m]; }
        free(sorted);
        more = some > 0;
    }
    float (*now)[V_COV] = got(malloc(V_SETS * sizeof *now)); int count[V_SETS];
    uint8_t *const old = got(malloc((size_t)units)), *const mine = got(malloc((size_t)units)); int *const unit = got(malloc((size_t)units * sizeof *unit)); float *const loss = got(malloc((size_t)units * sizeof *loss));
    const float gain = (float)VO.gain;
    const int turns = more ? 2 * VO.its : VO.re + 1;
    static const float none[V_IN];
    // In large frames, all turns but the last look at some of the units only, others each time
    int part = 1;
    while (part < VO.parts && live / part > VO.part) part *= 2;
    uint8_t *const when = got(malloc((size_t)units)); for (int y = 0; y < h->uh; y++) for (int x = 0; x < h->uw; x++) when[y * h->uw + x] = (uint8_t)(x + 3 * y);
    int known = 0, asked = 0; const int some = V_ROWS * h->uw; int *const start = got(malloc((size_t)(units / some + 1) * sizeof *start)); VFs (*costs)[V_WAYS] = NULL; VQuads *const W = got(aligned_alloc(64, sizeof *W));       // known: `costs` holds what each set costs in this turn, for each unit that is asked
    for (int it = !more; it < turns; it++) {
        const int by = it < turns - 1 ? part : 1, nexts = it == turns - 1 && (fresh || v_places(r, k) > 1);
        #define V_ASKED(b) (!((when[b] + it) & (by - 1)) & !f->copy[b])      // by: a power of 2
        if (it) {                                        // each unit takes the set that costs the least, saying so included
            memcpy(old, it > 1 || fresh ? set : r->set[k], (size_t)units);
            if (!more && it == 1) memcpy(set, old, (size_t)units);
            VFs said[V_WAYS] = {0}; float *const says = (float *)said; int num[V_SETS] = {0}; for (int b = 0; b < units; b++) if (!f->copy[b]) num[old[b]]++;
            for (int j = 0; j < V_SETS; j++) says[j] = j >= sets ? 1e30f : 1 + log2f((float)(live + sets) / (float)(num[j] + 1));       // about how many bits it takes to name a set that isn't one of the neighbors'
            v_quads_new(W, L->w[0], V_IN, K, sets);
            if (!known) { asked = 0; for (int from = 0; from < units; from += some) { start[from / some] = asked; for (int b = from; b < units && b < from + some; b++) asked += V_ASKED(b); } }
            const int keep = more && it >= 2;            // sets may go in this turn
            if (keep && !costs) costs = got(aligned_alloc(64, (size_t)units * sizeof *costs + 64));
V_SHARE
            for (int from = 0; from < units; from += some) for (int b = from, c = start[from / some]; b < units && b < from + some; b++) {
                const int l = b % h->uw ? set[b - 1] : -1, u = b >= from + h->uw ? set[b - h->uw] : b >= h->uw ? old[b - h->uw] : -1, t = fresh ? -1 : r->set[k][b];
                if (f->copy[b]) { set[b] = (uint8_t)(l >= 0 ? l : u >= 0 ? u : 0); continue; }
                if (!V_ASKED(b)) continue;
                VFs one[V_WAYS], *const cost = keep ? costs[c] : one; c++;
                if (!known) v_quads(cov->q + (size_t)b * V_COVS, cov->by[b], cov->rest, W, K, sets, cost);
                if (!nexts) { set[b] = (uint8_t)v_least(cost, said, gain, sets, l, u, t, &loss[b], NULL); continue; }
                int second; const int first = v_least(cost, said, gain, sets, l, u, t, &loss[b], &second); set[b] = (uint8_t)first; const int close = loss[b] < (float)VO.margin;
                L->next[b] = (VNext){close ? loss[b] - gain * (((float *)cost)[second] - ((float *)cost)[first]) : 0, close ? second : V_NONE};
            }
            if (more && it >= 2) {                       // new sets that save less than they cost go, some at a time, as others save more then
                float save[V_SETS] = {0}; for (int b = 0; b < units; b++) if (V_ASKED(b)) save[set[b]] += loss[b];
                for (int j = 0; j < sets; j++) save[j] *= (float)by;
                double z[V_SETS]; int bad[V_SETS], n_bad = 0;
                for (int j = 0; j < sets; j++) if (new[j]) {
                    z[j] = VO.life * save[j] - v_wcost(L->w[j], j < before ? was[j] : none, K);
                    if (z[j] >= 0) continue;
                    int i = n_bad++; for (; i && z[bad[i - 1]] > z[j]; i--) bad[i] = bad[i - 1];
                    bad[i] = j;
                }
                int go = (n_bad + VO.go - 1) / VO.go; if (go >= sets) go = sets - 1;
                if (go) {
                    uint8_t to[V_SETS]; for (int j = 0; j < V_SETS; j++) to[j] = (uint8_t)j;
                    uint8_t gone[V_SETS] = {0}; for (int i = 0; i < go; i++) gone[bad[i]] = 1;
                    known = 1; for (int j = 0; j < before; j++) if (gone[j]) memcpy(L->w[j], was[j], sizeof none), new[j] = 0, known = 0;       // its old weights are back, whose costs aren't known
                    int m = before; for (int j = before; j < sets; j++) if (!gone[j]) { if (m < j) memcpy(L->w[m], L->w[j], sizeof none); to[j] = (uint8_t)m++; }
                    for (int j = m; j < sets; j++) new[j] = 0;
                    if (sets > before) sets = m;
                    for (int b = 0; b < units; b++) set[b] = to[set[b]];
                    if (known) for (int c = 0; c < asked; c++) { float *const o = (float *)costs[c]; for (int j = before; j < V_SETS; j++) if (!gone[j]) o[to[j]] = o[j]; }
                    it--;                                // this turn again
                    continue;
                }
            }
        }
        known = 0;
        int first[V_SETS + 1] = {0};                     // the units of each set, one after the other
        memset(count, 0, sizeof count); for (int b = 0; b < units; b++) { mine[b] = V_ASKED(b) ? set[b] : 255; if (mine[b] < V_SETS) count[mine[b]]++; }
        for (int j = 0; j < V_SETS; j++) first[j + 1] = first[j] + count[j];
        for (int b = 0; b < units; b++) if (mine[b] < V_SETS) unit[first[mine[b]]++] = b;
        for (int j = V_SETS; j; j--) first[j] = first[j - 1];
        first[0] = 0;
        int todo[V_SETS], n_todo = 0; for (int j = 0; j < sets; j++) if (count[j] && (it || new[j])) todo[n_todo++] = j;
V_SHARE
        for (int z = 0; z < n_todo; z += V_BY) {
            float with[V_BY][V_COV]; double w[V_BY][V_IN]; uint8_t ok[V_BY]; const int some = n_todo - z < V_BY ? n_todo - z : V_BY;
            for (int l = 0; l < some; l++) {
                const int j = todo[z + l]; float *const c = now[j]; memset(c, 0, (size_t)len * 4); int m = first[j];
                for (; m + 1 < first[j + 1]; m += 2) v_cov_add2(c, cov->q + (size_t)unit[m] * V_COVS, cov->by[unit[m]], cov->q + (size_t)unit[m + 1] * V_COVS, cov->by[unit[m + 1]], cov->rest, len);
                if (m < first[j + 1]) v_cov_add(c, cov->q + (size_t)unit[m] * V_COVS, cov->by[unit[m]], cov->rest, len);
                if (by > 1) for (int i = 0; i < len; i++) c[i] *= (float)by;
                for (int i = 0; i < len; i++) with[l][i] = c[i] + (fresh ? 0 : (float)VO.keep * L->sum[j][i]);
            }
            v_solves(with[0], V_COV, some, K, w[0], V_IN, ok);
            for (int l = 0; l < some; l++) {
                const int j = todo[z + l]; const float *const c = now[j]; float v[V_IN] = {0}; double sum = 0;
                if (!ok[l]) continue;
                for (int i = 0; i < K; i++) { v[i] = (float)(rint(w[l][i] * 256) / 256); sum += fabs(v[i]); }
                if (!(sum < V_HEAVY)) continue;
                if (!new[j] && VO.gain * VO.more * (v_quad(c, was[j], K) - v_quad(c, v, K)) < v_wcost(v, was[j], K)) memcpy(L->w[j], was[j], sizeof v);      // not worth sending
                else memcpy(L->w[j], v, sizeof v);
            }
        }
    }
    for (int j = 0; j < sets; j++) {                     // for the frames to come
        L->idle[j] = count[j] ? 0 : L->idle[j] + 1;
        for (int i = 0; i < len; i++) L->sum[j][i] = (fresh ? 0 : (float)VO.keep * L->sum[j][i]) + (count[j] ? now[j][i] : 0);
        int16_t *const w = f->w[k][j]; int sum = 0;
        memset(w, 0, sizeof f->w[k][j]);
        for (int c = 0; c < K; c++) { const int i = at[c]; w[i] = (int16_t)lrintf(L->w[j][c] * 256); if (i < VI_BEFORE) sum += w[i]; }
        w[base] = (int16_t)(256 - sum);
    }
    f->sets[k] = sets; v_same_sets(h, f, k);
    free(costs); free(W); free(start); free(when); free(now); free(old); free(mine); free(unit); free(loss); free(busy); free(was);
    int joined = 0; for (int j = 0; j < sets; j++) joined += new[j];
    if (tried) L->left = L->pause = fresh || joined > 1 ? 0 : joined ? L->pause : L->pause < 4 ? 2 * L->pause + 1 : 7;
    return joined;
}

// ---------------------------------------------------------------- places
static void v_no_places(VFrame *f, int k) { f->nx[k] = f->ny[k] = 1; f->rounds[k] = 0; }
// See VPlaces. Sets take over what they have there from the frame before, and new ones have nothing yet
static void v_places_on(VFrame *f, const VFrame *r, int k, const VLearn *L) {        // new sets begin with what all of them have in common
    v_no_places(f, k); if (f->anew[k]) return;
    f->nx[k] = r->nx[k]; f->ny[k] = r->ny[k]; const int P = v_places(f, k); if (P < 2) return;
    v_place_room(f, k); memcpy(f->place[k]->move, r->place[k]->move, V_PLACES);
    for (int j = 0; j < f->sets[k]; j++) memcpy(f->place[k]->w[j], j < r->sets[k] ? r->place[k]->w[j] : L->by, sizeof L->by);
    f->rounds[k] = r->rounds[k]; if (!f->rounds[k]) return;
    v_round_room(f, k); for (int j = 0; j < f->sets[k]; j++) memcpy(f->round[k]->w[j], j < r->sets[k] ? r->round[k]->w[j] : L->around, sizeof L->around);
}
// The errors of a unit, as v_gather() has values, and what each of its samples counts, see v_care(). 0 if it isn't there as a whole, or something beside or above it isn't
static int v_own(const VShape *h, const VFrame *f, int k, int row, int u, int16_t (*E)[V_UNIT * V_UNIT], int16_t *root) {
    const VPlane *const p = &h->p[k]; const int N = V_UNIT >> p->sx, uh = V_UNIT >> p->sy, x0 = u * N, y0 = row * uh, far = 15 - h->bits - h->ff;
    if (f->copy[row * h->uw + u] || x0 < V_FAR || y0 < 3 || x0 + N > p->W || y0 + uh > p->H) return 0;
    for (int j = 0; j < uh; j++) { const int16_t *restrict const e = f->e[k] + (int64_t)(y0 + j) * p->st + x0; for (int i = 0; i < N; i++) E[0][j * N + i] = (int16_t)(e[i] * (1 << far)); }
    const VBandOf a = {.h = h, .N = N, .uh = uh}; static const float none[1]; v_care((const int16_t (*)[V_UNIT * V_UNIT])E, none, 0, &a, N, uh, root);
    return 1;
}
// Part q of 16 columns as numbers: of one line, or 8 of this one and 8 of another, `next` further on
static inline __attribute__((always_inline)) VFs v_columns16(const uint16_t *p, int q, const int N, int64_t next) {
#ifdef __AVX512F__
    if (N == 8) return (VFs)_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p)), _mm_loadu_si128((const __m128i *)(p + next)), 1)));
#endif
    return v_from16(p + q * V_FLOATS + (N == 8 && q * V_FLOATS >= 8 ? next - 8 : 0));
}
// Samples of plane z around a unit of plane k as v_line() gives them, from two lines above it to two below, and from four columns before it on. Where that plane has two for each of these, the second ones are apart
enum { VA_OUT = 4, VA_ST = V_UNIT + 2 * VA_OUT };
typedef struct { int two; uint16_t s[2][V_UNIT + 4][VA_ST]; } VAround;
static void v_outside(const VShape *h, VFrame *f, int k, int z, int row, int u, VAround *o) {
    const VPlane *const p = &h->p[k]; const int sx = p->sx, N = V_UNIT >> sx; const VBandOf a = {.h = h, .f = f, .y0 = (row & ~1) * V_UNIT, .lines = 2 * V_UNIT, .H = p->H};
    o->two = sx;
    for (int j = 0; j < V_UNIT + 4; j++) {
        const uint16_t *restrict const l = v_line(&a, z, row * V_UNIT + j - 2) + ((int64_t)u * N << sx) - ((int64_t)VA_OUT << sx);
        if (sx) for (int x = 0; x < N + 2 * VA_OUT; x++) o->s[0][j][x] = l[2 * x], o->s[1][j][x] = l[2 * x + 1]; else memcpy(o->s[0][j], l, sizeof o->s[0][j]);
    }
}
static inline const uint16_t *v_of(const VAround *o, int x, int y) { return o->s[x & 1 & o->two][y + 2] + VA_OUT + (o->two ? x >> 1 : x); }        // from the unit's first sample on, x and y further in that plane
// Is there a period in what the errors of a plane have in common with samples nearby, and with those around in the planes before? By some of the units, for all sets together: the sums of their products for each
// column mod 24 and line mod 12, from which those for every period follow
enum { VC_X = 24, VC_Y = 12, VC_NEAR = 8, VC_IN = 16, V_WIDTH = 16, V_WIDTHS = V_WIDTH / V_FLOATS };
static const int8_t VC_THERE[2][8][2] = {{{-1, 0}, {0, -1}, {1, 0}, {0, 1}, {1, -1}, {-1, -1}, {-2, 0}, {0, -2}}, {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {2, 0}, {-2, 0}, {1, -1}, {1, 1}}};      // of the first plane, and where it has two samples for one
static double v_period_saves(const float *cell, int all_, int D, int nx, int ny) {        // by how much the squares of the errors would be less, by the first D of all inputs. cell: of each column and line all_ + 1 lines of all_ + 1
    double all = 0;
    for (int p = 0; p < nx * ny; p++) {
        double c[VC_IN][VC_IN + 1] = {{0}}, w[VC_IN];
        for (int y = p / nx; y < VC_Y; y += ny) for (int x = p % nx; x < VC_X; x += nx) { const float *restrict a = cell + (size_t)((y * VC_X + x) * (all_ + 1) * (all_ + 1)); for (int i = 0; i < D; i++, a += all_ + 1) { for (int l = i; l < D; l++) c[i][l] += a[l]; c[i][D] += a[all_]; } }
        double b[VC_IN]; for (int i = 0; i < D; i++) { b[i] = c[i][D]; c[i][i] += 30; }
        int ok = 1;
        for (int i = 0; i < D && ok; i++) {              // Cholesky, by rows
            for (int l = 0; l < i; l++) for (int m = i; m <= D; m++) c[i][m] -= c[l][i] * c[l][m];
            if (!(c[i][i] > 1e-9)) { ok = 0; break; }
            const double by = 1 / sqrt(c[i][i]); for (int m = i; m <= D; m++) c[i][m] *= by;
        }
        if (!ok) continue;
        for (int i = D - 1; i >= 0; i--) { w[i] = c[i][D]; for (int l = i + 1; l < D; l++) w[i] -= c[i][l] * w[l]; w[i] /= c[i][i]; }
        for (int i = 0; i < D; i++) all += b[i] * w[i];
    }
    return all;
}
#ifdef V_WILD
static uint32_t v_wild(const VFrame *f, int k, int more) { uint32_t z = (uint32_t)more * 2654435761u + (uint32_t)k; for (int i = 0; i < 16; i++) z = (z ^ f->s[k][i * 5 + 1]) * 48271u + (z >> 15); return (z ^ z >> 13) * 2654435761u; }      // numbers for tests, from the samples
#endif
static void v_period(const VShape *h, VFrame *f, int k) {
    static const uint8_t WAYS[][2] = {{2, 1}, {3, 1}, {4, 1}, {6, 1}, {8, 1}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {6, 2}, {8, 2}, {1, 3}, {2, 3}, {3, 3}, {4, 3}, {1, 4}, {2, 4}, {3, 4}, {4, 4}};
    enum { PAIRS = (VC_IN + 1) * (VC_IN + 2) / 2, Q = V_WIDTHS };
    const VPlane *const p = &h->p[k]; const int N = V_UNIT >> p->sx, uh = V_UNIT >> p->sy, units = h->uw * h->uh, each = units / 200 + 1, two = N == 8; const int64_t st = p->st;       // two: a vector has 8 columns of two lines
    v_no_places(f, k); const uint64_t near = f->use[k] & ((1ull << V_NEAR) - 1);
#ifdef V_WILD                                            // for tests: periods that nobody would choose
    const uint32_t wild = v_wild(f, k, units);
    if (wild >> 30) { int nx = 1 + (int)((wild >> 8) % V_COLS); const int ny = 1 + (int)((wild >> 16) % V_ROWS_OF); while (nx * ny > V_PLACES) nx--; if (nx * ny > 1) { f->nx[k] = nx; f->ny[k] = ny; f->rounds[k] = v_even(nx) ? v_rounds(h, k) : 0; v_place_room(f, k); memset(f->place[k], 0, offsetof(VPlaces, pair)); return; } }
#endif
    if (!(near & (near - 1))) return;
    const int own = __builtin_ctzll(near); const int64_t o0 = VN[own][1] * st + VN[own][0]; int64_t o[VC_IN]; int D = 0; for (uint64_t use = near & (near - 1); use && D < VC_NEAR; use &= use - 1) { const int i = __builtin_ctzll(use); o[D++] = VN[i][1] * st + VN[i][0]; }
    const int others = v_rounds(h, k), four = others > 1 ? 4 : 8, here = D; D += others * four;
    const size_t size = VC_Y * 3 * PAIRS * 64; VFs (*const sum)[3][PAIRS][Q] = got(aligned_alloc(64, size)); memset(sum, 0, size); int64_t n = 0;     // by lines mod 12, by the unit's first column / 8 mod 3
    const VFs none = {0}, one = none + 1 / (8192.0f * (float)(1 << (h->bits > 8 ? h->bits - 8 : 0))), own_ = none + 1 / (8192.0f * 128), half = none + 32768;
    for (int c = 0; c < units; c++) if (c % each == c / each * 7 % each) {
        int16_t E[1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT]; const int row = c / h->uw, u = c % h->uw, x0 = u * N, y0 = row * uh; if (!v_own(h, f, k, row, u, E, root)) continue;
        for (int i = 0; i < N * uh; i++) E[0][i] = (int16_t)(E[0][i] ^ -32768);
        VAround around[2]; for (int z = 0; z < others; z++) v_outside(h, f, k, z, row, u, &around[z]);
        for (int j = 0; j < uh; j += 1 + two) for (int q = 0; q < Q; q++) {
            const uint16_t *const a = f->s[k] + (y0 + j) * st + x0; VFs z[VC_IN + 1], *to = &sum[(y0 + j) % VC_Y][x0 / 8 % 3][0][q];
            #define V_16(p, next) (two ? v_columns16(p, q, 8, next) : v_columns16(p, q, 16, 0))
            const VFs by = V_16((const uint16_t *)root + j * N, N), scale = by * one, b = V_16(a + o0, st);
            for (int l = 0; l < here; l++) z[l] = (V_16(a + o[l], st) - b) * scale;
            for (int l = here; l < D; l++) { const VAround *const o = &around[(l - here) / four]; const int8_t *const to = VC_THERE[p->sx][(l - here) % four]; z[l] = (V_16(v_of(o, to[0], j + to[1]), VA_ST) - V_16(v_of(o, 0, j), VA_ST)) * scale; }
            z[D] = (V_16((const uint16_t *)E[0] + j * N, N) - half) * by * own_;
            for (int l = 0; l <= D; l++) for (int m = l; m <= D; m++, to += Q) *to += z[l] * z[m];
        }
        n += N * uh;
    }
    float *const cell = got(calloc((size_t)(VC_X * VC_Y * (D + 1) * (D + 1)), sizeof *cell));
    for (int y = 0; y < VC_Y; y += 1 + two) for (int x = 0; x < 3; x++) for (int l = 0, i = 0; l <= D; l++) for (int m = l; m <= D; m++, i++) for (int z = 0; z < V_WIDTH; z++) cell[(((y + (two ? z / 8 : 0)) * VC_X + (x * 8 + z % N) % VC_X) * (D + 1) + l) * (D + 1) + m] += ((const float *)sum[y][x][i])[z];
    free(sum);
    // By those nearby alone, and by all of them. The other planes are only asked, which takes time, if they say more in all: some of it for every place alike
    double most[2] = {0}, whole[2] = {0}; int best[2] = {-1, -1};
    for (int more = 0; more <= (others > 0); more++) {
        const int d = more ? D : here; const double before = v_period_saves(cell, D, d, 1, 1);
        for (int i = 0; i < (int)(sizeof WAYS / sizeof *WAYS); i++) {
            const int nx = WAYS[i][0], ny = WAYS[i][1], P = nx * ny, tables = (nx < 4 ? nx : 4) * ny; if (more && !v_even(nx)) continue;
            const double saves = (v_period_saves(cell, D, d, nx, ny) - before - 3.0 * d * P) / (double)(n + 1) - VO.places_each * tables;
            if (VO.say > 1) fprintf(stderr, "%s%dx%d %.4f", i ? ", " : more ? "period with others: " : "period: ", nx, ny, saves);
            if (saves > most[more] * 1.05 + 0.001) most[more] = saves, best[more] = i;
        }
        whole[more] = most[more] + before / (double)(n + 1);
        if (VO.say > 1) fprintf(stderr, "; plane %d, %lld samples%s, %.4f in all\n", k, (long long)n, f->first ? ", first" : "", whole[more]);
    }
    free(cell);
    const int more = most[1] >= VO.places && whole[1] > whole[0] + VO.others, i = best[more]; if (i < 0 || most[more] < VO.places) return;
    f->nx[k] = WAYS[i][0]; f->ny[k] = WAYS[i][1]; f->rounds[k] = more ? others : 0; v_place_room(f, k); memset(f->place[k]->move, 0, V_PLACES); memset(f->place[k]->w, 0, sizeof f->place[k]->w);
}
// The sums of products by places for some units of a set: of the samples nearby that it takes, less the first one, of those around in the planes before, less the one in the middle, and of the errors. Of every other unit
// from `half` on. to[place][]. acc: room
typedef struct { int k, near, rounds, many, D, len; int64_t o0, o[V_NEAR]; } VNearby;       // how many nearby; of how many planes, and how many of each; all together
#ifdef __AVX512F__
#define V_FMA(s, a, b) (VFs)_mm512_fmadd_ps((__m512)(a), (__m512)(b), (__m512)(s))
#else
#define V_FMA(s, a, b) ((s) + (a) * (b))
#endif
// Products of all pairs of D + 1 inputs, for each of ny places with m vectors each, added to acc[pair][place]
static inline __attribute__((always_inline)) void v_products_(const float (*F)[V_UNIT * V_UNIT], int D, const int ny, const int m, const int *from, VFs *acc) {
    enum { Q = V_WIDTHS };
    for (int i = 0; i <= D; i++) {
        const VFs *const v = (const VFs *)(const void *)F[i]; VFs x[V_UNIT * Q]; if (m) for (int z = 0; z < ny * m * Q; z++) x[z] = v[z];
        for (int l = i; l <= D; l++, acc += ny * Q) {
            const VFs *const w = (const VFs *)(const void *)F[l];
            if (m) {
                #pragma GCC unroll 16
                for (int r = 0; r < ny * Q; r++) {
                    const int at = r / Q * m * Q + r % Q; VFs t = acc[r];
                    #pragma GCC unroll 16
                    for (int z = 0; z < m; z++) t = V_FMA(t, x[at + z * Q], w[at + z * Q]);
                    acc[r] = t;
                }
            } else for (int r = 0; r < ny; r++) for (int q = 0; q < Q; q++) { VFs t = acc[r * Q + q]; for (int z = from[r]; z < from[r + 1]; z++) t = V_FMA(t, v[z * Q + q], w[z * Q + q]); acc[r * Q + q] = t; }
        }
    }
}
static void v_products(const float (*F)[V_UNIT * V_UNIT], int D, int ny, const int *from, VFs *acc) {
    const int all = from[ny];
    #define V_EVEN(ny_, m_) if (ny == ny_ && all == (ny_) * (m_)) { v_products_(F, D, ny_, m_, from, acc); return; }
    V_EVEN(1, 16) V_EVEN(1, 8) V_EVEN(1, 4) V_EVEN(2, 8) V_EVEN(2, 4) V_EVEN(2, 2) V_EVEN(4, 4) V_EVEN(4, 2) V_EVEN(4, 1)
    v_products_(F, D, ny, 0, from, acc);
}
static void v_learn_sums(const VShape *h, VFrame *f, const VNearby *g, const int *list, int n, int half, float *to, VFs *acc) {
    enum { WIDE = V_WIDTH, Q = V_WIDTHS };
    const int k = g->k, D = g->D, len = g->len; const VPlane *const p = &h->p[k]; const int nx = f->nx[k], ny = f->ny[k], N = V_UNIT >> p->sx, uh = V_UNIT >> p->sy, kinds = nx == 3 || nx == 6 ? 3 : 1; const int64_t st = p->st;
    memset(acc, 0, (size_t)(kinds * ny * len * Q) * sizeof *acc);
    for (int m = half; m < n; m += 2) {
        int16_t E[1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT]; float F[V_BYS + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))); const int row = list[m] / h->uw, u = list[m] % h->uw, x0 = u * N, y0 = row * uh;
        if (!v_own(h, f, k, row, u, E, root)) continue;
        const uint16_t *const S = f->s[k] + y0 * st + x0; const VFs none = {0}, one = none + 1 / (8192.0f * (float)(1 << (h->bits > 8 ? h->bits - 8 : 0))), own = none + 1 / (8192.0f * 128), half_ = none + 32768; int from[V_ROWS_OF + 1], c = 0;      // (a step of 8 bits is 1)
        for (int i = 0; i < N * uh; i++) E[0][i] = (int16_t)(E[0][i] ^ -32768);
        VAround around[2]; for (int z = 0; z < g->rounds; z++) v_outside(h, f, k, z, row, u, &around[z]);
        #define V_OF_UNIT(way) for (int r = 0; r < ny; r++) {    /* lines of the same place one after the other */ \
            from[r] = c; \
            for (int y = (r + y0 * (ny - 1)) % ny; y < uh && (way == 16 || y + ny < uh); y += way == 16 ? ny : 2 * ny, c++) for (int q = 0; q < Q; q++) { \
                VFs *const w = (VFs *)(void *)(F[0] + c * WIDE) + q; enum { NEXT = V_UNIT * V_UNIT / V_FLOATS }; const uint16_t *const a = S + y * st; \
                const VFs by = v_columns16((const uint16_t *)root + y * way, q, way, ny * way), scale = by * one, b = v_columns16(a + g->o0, q, way, ny * st); \
                for (int l = 0; l < g->near; l++) w[l * NEXT] = (v_columns16(a + g->o[l], q, way, ny * st) - b) * scale; \
                for (int z = 0; z < g->rounds; z++) { \
                    const VFs c0 = v_columns16(v_of(&around[z], 0, y), q, way, ny * VA_ST); \
                    for (int i = 0; i < g->many; i++) w[(g->near + z * g->many + i) * NEXT] = (v_columns16(v_of(&around[z], VR[i][0], y + VR[i][1]), q, way, ny * VA_ST) - c0) * scale; \
                } \
                w[D * NEXT] = (v_columns16((const uint16_t *)E[0] + y * way, q, way, ny * way) - half_) * by * own; \
            } \
        }
        if (N == 16) { V_OF_UNIT(16) } else { V_OF_UNIT(8) }
        from[ny] = c;
        v_products((const float (*)[V_UNIT * V_UNIT])F, D, ny, from, acc + (kinds == 1 ? 0 : u % 3) * len * ny * Q);
    }
    memset(to, 0, (size_t)(nx * ny * len) * sizeof *to);
    for (int kind = 0; kind < kinds; kind++) for (int r = 0; r < ny; r++) for (int x = 0; x < WIDE; x++) {
        float *restrict o = to + (r * nx + (kind * N + x % N) % nx) * len; const float *const a = (const float *)(acc + (kind * len * ny + r) * Q) + x;
        for (int i = 0; i < len; i++) o[i] += a[i * ny * WIDE];
    }
}
// What the weights of these sets change by for each place, from the errors that are left now. For so many frames to come. A set that is seen seldom, or none, says less about itself than all of them do together: so each one is
// taken with some units of the average set besides. How many, and whether it's worth it, is asked of the units that it wasn't learned from. -> which sets have others now
// How much less the changes d leave than those of before. by_log: bits go by the logarithm of the errors, so half of them saves more than half as much as nearly all of them. That matters where much can be saved, as from
// other planes: then this is what is there now by the logarithm of now to then, which is nearly the difference if that is small
static double v_less(const float *c, const float (*was)[V_BYS], const float (*d)[V_BYS], int P, int len, int D, int by_log) {
    double s = 0;
    for (int p = 0; p < P; p++) { const double now = v_quad(c + p * len, was[p], D), then = v_quad(c + p * len, d[p], D); if (!by_log) s += now - then; else if (now > 0) s += now * log(now / (then > now / 64 ? then : now / 64)); }
    return s;
}
static int v_solved(const float *c, const float *more, float by, int P, int len, int D, float (*d)[V_BYS]) {       // for all places. more: the average set, `by` units of it
    int all = 1;
    for (int p = 0; p < P; p += V_BY) {
        float with[V_BY * V_COV_BY]; double w[V_BY][V_BYS]; uint8_t ok[V_BY]; const int some = P - p < V_BY ? P - p : V_BY;
        for (int l = 0; l < some; l++) for (int i = 0; i < len; i++) with[l * len + i] = (c ? c[(p + l) * len + i] : 0) + by * more[(p + l) * len + i];
        v_solves(with, len, some, D, w[0], V_BYS, ok);
        for (int l = 0; l < some; l++) { all &= ok[l]; for (int i = 0; i < D; i++) d[p + l][i] = ok[l] ? (float)(rint(w[l][i] * 256) / 256) : 0; }
    }
    return all;
}
// The sums that are learned from: of each set those of both halves of its units, for each place, and of the average set. n, c: how many units of a set were asked, of how many
typedef struct { const VFrame *f; const float *cov, *all; const uint8_t *at; const int *n, *c; int k, own, near, P, D, len, frames, threads, by_log; } VLearned;
// was: the changes that the sets have, and get. d0: those for all together. -> about how many bits that saves, less what it takes to say so
static double v_changes(const VLearned *s, float (*was)[V_PLACES][V_BYS], float (*d0)[V_BYS], int *ok0, uint64_t *others) {
    static const float WITH[] = {4, 32}; enum { WAYS = sizeof WITH / sizeof *WITH };
    const VFrame *const f = s->f; const int k = s->k, sets = f->sets[k], P = s->P, D = s->D, len = s->len, threads = s->threads; const size_t one = (size_t)P * (size_t)len; double sum = 0;
    *others = 0; *ok0 = v_solved(NULL, s->all, 1, P, len, D, d0);
    float (*const best)[V_PLACES][V_BYS] = got(malloc((size_t)sets * sizeof *best)), *const boths = got(malloc(one * (size_t)threads * sizeof *boths)); double *const saves = got(calloc((size_t)sets, sizeof *saves));
V_SHARE
    for (int j = 0; j < sets; j++) if (s->n[j] > 1) {
        const float *const a = s->cov + (size_t)j * 2 * one, *const b = a + one; const float (*const had)[V_BYS] = (const float (*)[V_BYS])was[j]; int way = -1;
        for (int i = 0; i < WAYS; i++) {
            float d[V_PLACES][V_BYS]; double less = 0; int ok = v_solved(a, s->all, WITH[i], P, len, D, d); less += v_less(b, had, (const float (*)[V_BYS])d, P, len, D, s->by_log); ok &= v_solved(b, s->all, WITH[i], P, len, D, d); less += v_less(a, had, (const float (*)[V_BYS])d, P, len, D, s->by_log);
            if (ok && less > saves[j]) saves[j] = less, way = i;
        }
        if (way >= 0) { float *const both = boths + one * (size_t)omp_get_thread_num(); for (size_t i = 0; i < one; i++) both[i] = a[i] + b[i]; if (!v_solved(both, s->all, WITH[way], P, len, D, best[j])) saves[j] = 0; }
        if (VO.say > 2) fprintf(stderr, "[%d: %d units, way %d, %.1f] ", j, s->n[j], way, saves[j]);
    }
    for (int j = 0; j < sets; j++) {
        const float *const a = s->cov + (size_t)j * 2 * one, *const b = a + one; const int n = s->n[j]; const double by = n ? VO.gain * s->frames * s->c[j] / n : 0;
        const float (*const had)[V_BYS] = (const float (*)[V_BYS])was[j], (*take)[V_BYS] = NULL; double most = 0;
        // its own ones, those of all sets, and those that the set before it has now
        const float (*const ways[3])[V_BYS] = {saves[j] > 0 ? (const float (*)[V_BYS])best[j] : NULL, *ok0 ? (const float (*)[V_BYS])d0 : NULL, j ? (const float (*)[V_BYS])was[j - 1] : NULL};
        for (int i = 0; i < 3; i++) if (ways[i] && (i || by > 0)) {
            const double gets = !i ? saves[j] : n ? v_less(a, had, ways[i], P, len, D, s->by_log) + v_less(b, had, ways[i], P, len, D, s->by_log) : 0; double says = 0; for (int ph = 0; ph < P; ph++) says += v_wcost(ways[i][ph], was[j][ph], D);
            double heavy = 0; for (int ph = 0; ph < P; ph++) { double z = 0; for (int l = 0; l < D; l++) z += fabs(ways[i][ph][l]); if (z > heavy) heavy = z; }
            if (heavy < V_HEAVY_BY && by * gets - says > most) most = by * gets - says, take = ways[i];
        }
        if (!take) continue;
        *others |= 1ull << j; sum += most; memmove(was[j], take, (size_t)P * sizeof was[j][0]);
    }
    free(best); free(boths); free(saves);
    return sum;
}
static uint64_t v_learn(const VShape *h, VFrame *f, int k, VLearn *L, int frames, int threads) {
    const VPlane *const p = &h->p[k]; const int nx = f->nx[k], ny = f->ny[k], P = nx * ny, N = V_UNIT >> p->sx, uh = V_UNIT >> p->sy, units = h->uw * h->uh, sets = f->sets[k];
    const uint64_t near = f->use[k] & ((1ull << V_NEAR) - 1); const int fresh = f->anew[k], round = fresh && f->rounds[k]; if (round) v_round_room(f, k), memset(f->round[k]->w, 0, sizeof f->round[k]->w);
    if (P < 2 || sets < 1 || !(near & (near - 1))) return round ? ~0ull : 0;
    const int own = __builtin_ctzll(near), many = v_round_of(h, k); VNearby g = {.k = k, .rounds = f->rounds[k], .many = many, .o0 = VN[own][1] * (int64_t)p->st + VN[own][0]};
    uint8_t at[V_NEAR]; for (uint64_t use = near & (near - 1); use; use &= use - 1) { const int i = __builtin_ctzll(use); at[g.near] = (uint8_t)i; g.o[g.near++] = VN[i][1] * (int64_t)p->st + VN[i][0]; }
    const int D = g.D = g.near + g.rounds * many, len = g.len = (D + 1) * (D + 2) / 2, most = units / 128 > VO.places_units ? units / 128 : VO.places_units; VPlaces *const pl = f->place[k];
    VRound *const ro = g.rounds ? f->round[k] : NULL;
    // which units: of each set so many at the most, from everywhere
    int *const list = got(malloc((size_t)units * sizeof *list)), start[V_SETS + 1] = {0}, n[V_SETS], c[V_SETS];
    #define V_WHOLE(b) (!f->copy[b] && (b) % h->uw * N >= V_FAR && (b) / h->uw * uh >= 3 && ((b) % h->uw + 1) * N <= p->W && ((b) / h->uw + 1) * uh <= p->H)
    for (int b = 0; b < units; b++) if (V_WHOLE(b)) start[f->set[k][b] + 1]++;
    for (int j = 0; j < sets; j++) c[j] = start[j + 1], start[j + 1] += start[j];
    { int to[V_SETS]; memcpy(to, start, sizeof to); for (int b = 0; b < units; b++) if (V_WHOLE(b)) list[to[f->set[k][b]]++] = b; }
    for (int j = 0; j < sets; j++) { int *const l = list + start[j]; n[j] = c[j] < most ? c[j] : most; for (int i = 0; i < n[j]; i++) l[i] = l[(int64_t)i * c[j] / n[j]]; }
    const size_t one = (size_t)P * (size_t)len; float *const cov = got(malloc((size_t)sets * 2 * one * sizeof *cov)), *const all = got(calloc(one, sizeof *all)); float (*const was)[V_PLACES][V_BYS] = got(calloc((size_t)sets, sizeof *was));
    for (int j = 0; j < sets; j++) for (int ph = 0; ph < P; ph++) {
        for (int i = 0; i < g.near; i++) was[j][ph][i] = (float)pl->w[j][at[i]][ph] / 256;
        for (int i = g.near; i < D; i++) was[j][ph][i] = (float)ro->w[j][(i - g.near) / many][(i - g.near) % many][ph] / 256;
    }
    const size_t vectors = (size_t)(3 * ny * len) * V_WIDTHS; VFs *const accs = got(aligned_alloc(64, vectors * (size_t)threads * sizeof *accs));      // room of each thread
V_SHARE
    for (int j = 0; j < sets; j++) if (n[j]) {
        VFs *const acc = accs + vectors * (size_t)omp_get_thread_num();
        for (int half = 0; half < 2; half++) {
            float *const to = cov + ((size_t)j * 2 + (size_t)half) * one; v_learn_sums(h, f, &g, list + start[j], n[j], half, to, acc);
            // as if there were no changes yet: the errors are then larger by what these take off
            for (int ph = 0; ph < P; ph++) {
                float *const o = to + ph * len; const float *const d = was[j][ph]; double e = 0, by[V_BYS];
                for (int i = 0; i < D; i++) { double t = 0; for (int l = 0; l < D; l++) t += o[l < i ? v_at(l, i, D) : v_at(i, l, D)] * d[l]; by[i] = t; e += d[i] * (2 * o[v_at(i, D, D)] + t); }
                for (int i = 0; i < D; i++) o[v_at(i, D, D)] += (float)by[i];
                o[len - 1] += (float)e;
            }
        }
    }
    free(accs);
    double seen = 0;
    for (int j = 0; j < sets; j++) if (n[j]) { const float by = (float)c[j] / (float)n[j]; seen += c[j]; const float *const a = cov + (size_t)j * 2 * one, *const b = a + one; for (size_t i = 0; i < one; i++) all[i] += (a[i] + b[i]) * by; }
    uint64_t others = 0; float d0[V_PLACES][V_BYS]; int ok0 = 0, rounds = fresh && !(seen > 0) ? 0 : g.rounds, all_of = D;
    if (seen > 0) {
        for (size_t i = 0; i < one; i++) all[i] /= (float)seen;           // of one unit of the average set
        VLearned s = {.f = f, .cov = cov, .all = all, .at = at, .n = n, .c = c, .k = k, .own = own, .near = g.near, .P = P, .D = D, .len = len, .frames = frames, .threads = threads, .by_log = g.rounds > 0};
        double saves = v_changes(&s, was, d0, &ok0, &others);
        if (fresh && rounds) {                           // are those around in the other planes worth their time?
            const int K = g.near, less = (K + 1) * (K + 2) / 2; float (*const was0)[V_PLACES][V_BYS] = got(calloc((size_t)sets, sizeof *was0)), d1[V_PLACES][V_BYS]; int ok1; uint64_t others0; double saves0;
            for (size_t a = 0; a <= (size_t)sets * 2; a++) for (int ph = 0; ph < P; ph++) {        // the sums without them, in the same room
                const float *const from = (a < (size_t)sets * 2 ? cov + a * one : all) + ph * len; float *const to = a < (size_t)sets * 2 ? cov + (a * (size_t)P + (size_t)ph) * (size_t)less : all + ph * less;
                for (int i = 0; i <= K; i++) for (int l = i; l <= K; l++) to[v_at(i, l, K)] = from[v_at(i < K ? i : D, l < K ? l : D, D)];
            }
            s.D = K; s.len = less; saves0 = v_changes(&s, was0, d1, &ok1, &others0);
            const double worth = VO.round * frames * seen * N * uh;
            if (VO.say > 1) fprintf(stderr, "around: plane %d, %.0f bits, %.0f without, has to be worth %.0f\n", k, saves, saves0, worth);
#ifdef V_WILD
            if (v_wild(f, k, units + 1) >> 31)
#else
            if (saves < saves0 + worth)
#endif
                rounds = 0, all_of = K, ok0 = ok1, others = others0, memcpy(d0, d1, sizeof d0), memcpy(was, was0, (size_t)sets * sizeof *was);
            free(was0);
        }
        // as the frames have them
        if (ok0) for (int ph = 0; ph < P; ph++) {
            int sum = 0; for (int i = 0; i < g.near; i++) { const int v = (int)lrintf(d0[ph][i] * 256); L->by[at[i]][ph] = (int16_t)v; sum += v; }
            L->by[own][ph] = (int16_t)-sum; for (int i = g.near; i < all_of; i++) L->around[(i - g.near) / many][(i - g.near) % many][ph] = (int16_t)lrintf(d0[ph][i] * 256);
        }
        for (int j = 0; j < sets; j++) if (others >> j & 1) for (int ph = 0; ph < P; ph++) {
            int sum = 0; for (int i = 0; i < g.near; i++) { const int v = (int)lrintf(was[j][ph][i] * 256); pl->w[j][at[i]][ph] = (int16_t)v; sum += v; }
            pl->w[j][own][ph] = (int16_t)-sum; for (int i = g.near; i < all_of; i++) ro->w[j][(i - g.near) / many][(i - g.near) % many][ph] = (int16_t)lrintf(was[j][ph][i] * 256);
        }
    }
    free(list); free(cov); free(all); free(was); f->rounds[k] = rounds;
#ifdef V_WILD                                            // and changes: small ones, for some sets large ones
    for (int j = 0; j < sets; j++) {
        uint32_t z = v_wild(f, k, frames * 64 + j); if (!(z >> 30)) continue;
        const int far = z >> 24 & 15 ? 40 : 350; others |= 1ull << j;
        #define V_ANY (z = z * 48271u + 11, z >> 28 ? (int)((z >> 8) % (uint32_t)(2 * far + 1)) - far : 0)
        for (int ph = 0; ph < P; ph++) { int sum = 0; for (int i = 0; i < g.near; i++) { const int v = V_ANY; pl->w[j][at[i]][ph] = (int16_t)v; sum += v; } pl->w[j][own][ph] = (int16_t)-sum; }
        for (int i = 0; i < f->rounds[k] * many; i++) for (int ph = 0; ph < P; ph++) ro->w[j][i / many][i % many][ph] = (int16_t)V_ANY;
    }
#endif
    if (VO.say > 1) fprintf(stderr, "learn: plane %d, %dx%d, %d inputs, around in %d planes, %d of %d sets have others, for %d frames\n", k, nx, ny, g.near, f->rounds[k], __builtin_popcountll(others), sets, frames);
    return fresh && f->rounds[k] ? ~0ull : others;           // at the edges of a band v_line() gives other lines than v_guide(), also to sets without changes
}
// ---------------------------------------------------------------- distributions, and the samples
static inline int v_bin(int off);
enum { VH_BINS = 144, VD_ALL = VK_SHAPES * VK_IDS };
static void v_costs(float (*VC)[VH_BINS]) {              // bits for a value by how far off it is, for each shape and width
    for (int s = 0; s < VK_SHAPES; s++) {
        const VkShape *const sh = &VT.shape[s]; const float far = (float)(31 - log2((sh->low + 32768 - sh->high) / 2.0));
        for (int i = 0; i < VK_IDS; i++) for (int b = 0; b < VH_BINS; b++) {
            const double mid = b < 32 ? b * 16 + 8 : (8 + (b - 32) % 8 + 0.5) * (double)(1 << ((b - 32) / 8 + 6)); const int off = mid < (1 << 23) ? (int)mid : 1 << 23;
            const int f = vk_odds(sh, (int64_t)off + 128, vk_delta(i)) - vk_odds(sh, (int64_t)off - 128, vk_delta(i));
            VC[s * VK_IDS + i][b] = f > 0 ? (float)(15 - log2(f)) : far;
        }
    }
}
static inline int v_bin(int off) {                       // off: the value less its prediction, in 256ths
    const uint32_t a = (uint32_t)abs(off); if (a < 512) return (int)(a >> 4);
    const int l = ilog2u(a) - 1, i = 32 + (l - 9) * 8 + (int)(a >> (l - 3) & 7); return i < VH_BINS ? i : VH_BINS - 1;
}
typedef struct { uint8_t *p; int64_t n, room; int bad; int64_t most, *sum; } VOut;       // bad: something in it would be refused, see v_allowed(), or if most isn't 0, all groups together took more than that, and the rest is missing
static void v_sum(VOut *o, int64_t n) { if (o->most) __atomic_fetch_add(o->sum, n, __ATOMIC_RELAXED); }
static void v_out(VOut *o, const void *p, int64_t n) { if (o->n + n > o->room) { o->room = 2 * (o->n + n) + 4096; o->p = got(realloc(o->p, (size_t)o->room)); } memcpy(o->p + o->n, p, (size_t)n); o->n += n; }
// What the packer keeps of a frame besides: how far each value is above the lower end of where it was foretold, in 256ths, and then its odds; how large the errors are around it in the frame before; with what the running sum of each line begins
enum { VE_PAD = 176 };                                   // before and after each line, so that a line that hasn't begun or is over can be asked for its odds, which are 0 there
struct VNearOf_; typedef struct { int32_t *off[V_PLANES]; uint16_t *sum[V_PLANES], *start[V_PLANES]; int64_t st[V_PLANES]; int32_t *mem[V_PLANES]; const struct VNearOf_ *near[V_PLANES]; } VPlans;
typedef struct { uint16_t *a, *r; uint8_t *bin, *level; uint32_t (*hist)[V_LEVELS][VH_BINS], (*by)[V_LEVELS][VH_BINS]; int64_t st; void *mem; } VWork;       // room of one thread: errors and running sums of a band and the two lines above it; classes of samples of a line; counts for each way to look at the errors nearby
static void v_plans_new(const VShape *h, VPlans *pl) {
    for (int k = 0; k < h->planes; k++) {
        const VPlane *const p = &h->p[k]; pl->st[k] = (p->W + 2 * VE_PAD + 15) & ~15;
        const size_t n = (size_t)pl->st[k] * (size_t)(h->uh * (V_UNIT >> p->sy));      // whole units
        pl->mem[k] = got(aligned_alloc(64, (n * 4 + 63) & ~(size_t)63)); memset(pl->mem[k], 0, n * 4); pl->off[k] = pl->mem[k] + VE_PAD;
        pl->sum[k] = got(calloc(n, 2)); pl->start[k] = got(malloc((size_t)p->H * 2));
    }
}
static void v_plans_free(const VShape *h, VPlans *pl) { for (int k = 0; k < h->planes; k++) free(pl->mem[k]), free(pl->sum[k]), free(pl->start[k]); }
static void v_work_new(const VShape *h, VWork *w) {
    w->st = (h->p[0].W + 64 + 31) & ~31; const size_t lines = (size_t)w->st * (V_BAND + 2) * 2, one = (size_t)w->st;
    const size_t all = (2 * lines + 2 * one + sizeof *w->hist * V_CARES + 63) & ~(size_t)63; char *const m = w->mem = got(aligned_alloc(64, all)); memset(m, 0, all); w->by = NULL;        // vectors also read what lies right of the picture, and it is thrown away
    w->hist = (void *)m; w->a = (uint16_t *)(m + sizeof *w->hist * V_CARES) + 2 * w->st + 32; w->r = w->a + w->st * (V_BAND + 2); w->bin = (uint8_t *)(m + sizeof *w->hist * V_CARES + 2 * lines); w->level = w->bin + one;
}
#if VK_TWICE
// The rest of the predictions of a unit, and what they are off by: of M lines at once, see v_add_twice(). w: weights by columns for lines that are `at` and so on mod ny. eu: errors of the plane that shares the band
typedef struct { __m256i most, half, round, w_a; __m128i down, up; } VRest;
static inline __attribute__((always_inline)) void v_lines_twice(const VTogether *o, const __m256i *w, int at, int ny, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int64_t us, int16_t *e, int64_t es, const VRest *z, int above, const int M, const int N) {
    __m256i a[4], b[4]; const __m256i zero = _mm256_setzero_si256(), shift = _mm256_set1_epi32(128); const __m256i *g[4];
    #pragma GCC unroll 4
    for (int j = 0; j < M; j++) {
        g[j] = w + (size_t)((at + j) % ny * o->n) * 2;
        if (N == 16) { const __m256i b0 = V2_LOAD(base + j * st), b1 = V2_LOAD(base + j * st + 8); a[j] = _mm256_permute2x128_si256(b0, b1, 0x20); b[j] = _mm256_permute2x128_si256(b0, b1, 0x31); } else a[j] = V2_LOAD(base + j * st);
    }
    v_add_twice(o, g, s, ss, a, b, above, M, N, 1);
    #pragma GCC unroll 4
    for (int j = 0; j < M; j++) {
        #define V_REST(t) _mm256_min_epi32(_mm256_max_epi32(t, zero), z->most)
        #define V_EU(x) _mm256_sra_epi32(_mm256_add_epi32(z->round, _mm256_madd_epi16(x, z->w_a)), z->up)
        if (N == 16) {
            if (eu) { const __m256i x = V2_LOAD(eu + j * us); a[j] = _mm256_add_epi32(a[j], V_EU(_mm256_unpacklo_epi16(x, zero))); b[j] = _mm256_add_epi32(b[j], V_EU(_mm256_unpackhi_epi16(x, zero))); }
            const __m256i v = V2_LOAD(s + j * ss), d0 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_unpacklo_epi16(v, zero), 8), V_REST(a[j])), d1 = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_unpackhi_epi16(v, zero), 8), V_REST(b[j]));
            V2_STORE(e + j * es, _mm256_packs_epi32(_mm256_sra_epi32(_mm256_add_epi32(d0, z->half), z->down), _mm256_sra_epi32(_mm256_add_epi32(d1, z->half), z->down)));
            const __m256i o0 = _mm256_sub_epi32(d0, shift), o1 = _mm256_sub_epi32(d1, shift);
            V2_STORE(base + j * st, _mm256_permute2x128_si256(o0, o1, 0x20)); V2_STORE(base + j * st + 8, _mm256_permute2x128_si256(o0, o1, 0x31));
        } else {
            if (eu) a[j] = _mm256_add_epi32(a[j], V_EU(_mm256_cvtepu16_epi32(V_SMALL(eu + j * us))));
            const __m256i d = _mm256_sub_epi32(_mm256_slli_epi32(_mm256_cvtepu16_epi32(V_SMALL(s + j * ss)), 8), V_REST(a[j])), r = _mm256_sra_epi32(_mm256_add_epi32(d, z->half), z->down);
            _mm_storeu_si128((__m128i *)(e + j * es), _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1))); V2_STORE(base + j * st, _mm256_sub_epi32(d, shift));
        }
    }
}
static void v_errors_of(const VNearOf *o, int set, int turn, int at, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int64_t us, int wa, int16_t *e, int64_t es, int above, int lines, int ff, int top, int N) {
    const VTogether *const g = &o->two; const int ny = o->ny; const __m256i *const w = (const __m256i *)o->w + (size_t)((set * o->turns + turn) * ny * g->n) * 2;
    const VRest z = {_mm256_set1_epi32(top), _mm256_set1_epi32(1 << (8 - ff) >> 1), _mm256_set1_epi32(1 << ff >> 1), _mm256_set1_epi32((uint16_t)wa), _mm_cvtsi32_si128(8 - ff), _mm_cvtsi32_si128(ff)};
    #define V_LINES(M, N) v_lines_twice(g, w, at + j, ny, s + j * ss, ss, base + j * st, st, eu ? eu + j * us : NULL, us, e + j * es, es, &z, above + j, M, N)
    int j = 0; for (; j + 4 <= lines; j += 4) if (N == 16) V_LINES(4, 16); else V_LINES(4, 8);
    for (; j < lines; j++) if (N == 16) V_LINES(1, 16); else V_LINES(1, 8);
}
#endif
#if VK_WIDE
// The rest of the predictions of a unit, and what they are off by: of eight lines at once, see v_add_wide(). eu: errors of the plane that shares the band
typedef struct { __m512i most, half, round, w_a; __m128i down, up; } VRest;
static inline __attribute__((always_inline)) void v_rest_of(__m512i t, const uint16_t *s, int32_t *base, const int16_t *eu, int16_t *e, const VRest *z, int N) {
    if (eu) t = _mm512_add_epi32(t, _mm512_sra_epi32(_mm512_dpwssd_epi32(z->round, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)eu)), z->w_a), z->up));
    t = _mm512_min_epi32(_mm512_max_epi32(t, _mm512_setzero_si512()), z->most);
    const __m512i d = _mm512_sub_epi32(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)s)), 8), t), r = _mm512_sra_epi32(_mm512_add_epi32(d, z->half), z->down), o = _mm512_sub_epi32(d, _mm512_set1_epi32(128));
    if (N == 16) _mm256_storeu_si256((__m256i *)e, _mm512_cvtepi32_epi16(r)), _mm512_storeu_si512(base, o); else _mm_storeu_si128((__m128i *)e, _mm256_cvtepi32_epi16(_mm512_castsi512_si256(r))), _mm256_storeu_si256((__m256i *)base, _mm512_castsi512_si256(o));
}
static inline __attribute__((always_inline)) void v_eight(const VTogether *o, const __m512i *w, int at, int ny, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int64_t us, int16_t *e, int64_t es, const VRest *z, int N, const int first, const int rows) {
    #define V_BASE_OF(j) _mm512_loadu_si512(base + (j) * st),
    __m512i t[8] = {V_8(V_BASE_OF)};
    v_add_wide(o, w, at, ny, s, ss, t, first, rows, 4, V_FROM[0]);
    #define V_REST(j) v_rest_of(t[j], s + (j) * ss, base + (j) * st, eu ? eu + (j) * us : NULL, e + (j) * es, z, N);
    V_8(V_REST)
}
static void v_errors_of(const VNearOf *o, int set, int turn, int at, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int64_t us, int wa, int16_t *e, int64_t es, int above, int lines, int ff, int top, int N) {
    const VTogether *const g = &o->two; const int ny = o->ny, n = g->n; const __m512i *const w = (const __m512i *)o->w + (size_t)((set * o->turns + turn) * ny * n);
    const VRest z = {_mm512_set1_epi32(top), _mm512_set1_epi32(1 << (8 - ff) >> 1), _mm512_set1_epi32(1 << ff >> 1), _mm512_set1_epi32((uint16_t)wa), _mm_cvtsi32_si128(8 - ff), _mm_cvtsi32_si128(ff)};
    int j = 0;
    for (; j + 8 <= lines; j += 8) {
        #define V_EIGHT(first, rows) v_eight(g, w, at + j, ny, s + j * ss, ss, base + j * st, st, eu ? eu + j * us : NULL, us, e + j * es, es, &z, N, first, rows)
        const int rows = ny == 1 ? 1 : ny == 2 && !((at + j) & 1) ? 2 : 0;
        if (above + j) { if (rows == 1) V_EIGHT(0, 1); else if (rows) V_EIGHT(0, 2); else V_EIGHT(0, 0); } else if (rows == 1) V_EIGHT(1, 1); else if (rows) V_EIGHT(1, 2); else V_EIGHT(1, 0);
    }
    for (; j < lines; j++) {                             // the picture ends within the unit
        __m512i t = _mm512_loadu_si512(base + j * st); const __m512i *const to = w + (at + j) % ny * n;
        for (int up = 0, i = 0; up < 4 && up <= above + j; up++) { const __m512i l = _mm512_loadu_si512(s - V_FAR + (j - up) * ss); for (; i < g->end[up]; i++) t = _mm512_dpwssd_epi32(t, _mm512_permutexvar_epi16(_mm512_load_si512(V_FROM[0][V_FAR + g->x[i]]), l), to[i]); }
        v_rest_of(t, s + j * ss, base + j * st, eu ? eu + j * us : NULL, e + j * es, &z, N);
    }
}
#endif
// Predictions of a row of units, and errors. All samples are there, so that these don't wait for each other, but the ones that are left of the picture stand for the first of the line above
enum { V_EDGE = 16 };
typedef struct { int k, q, row, from, lines; uint16_t edge[V_UNIT + 3][V_EDGE + 64]; } VRowOf;
static int v_row_of(const VBandOf *a, int q, int i, VRowOf *o) {       // 0 if the picture ends above it
    const VFrame *const f = a->f; const int k = o->k = a->k + q, from = o->from = i * a->uh; const VPlane *const p = &a->h->p[k]; o->q = q; o->row = a->row + i;
    o->lines = a->uh < p->H - a->y0 - from ? a->uh : p->H - a->y0 - from; if (o->lines <= 0) return 0;
    // The first units, with three lines above them and what stands for the samples left of the picture: that three samples on in the line above, and again if that is left of it too. Above the band
    // the first sample of a line goes on
    for (int j = -3; j < o->lines; j++) {
        #define V_ROW_IN(in) ((in) < 0 ? a->up[q][-1 - (in)] : f->s[k] + (int64_t)(a->y0 + (in)) * p->st)
        memcpy(o->edge[j + 3] + V_EDGE, V_ROW_IN(from + j), 56 * 2);
        for (int x = 1; x <= V_FAR; x++) { int y = from + j, z = -x; while (z < 0 && y >= 0) z += 3, y--; o->edge[j + 3][V_EDGE - x] = V_ROW_IN(y)[z]; }
    }
    return 1;
}
// v_unit() without the sums
static void v_unit_alone(VBandOf *a, int q, int row, int u, int32_t *base, int64_t st) {
#if VK_WIDE
    const int left = a->H - row * a->uh, lines = left < a->uh ? left : a->uh, n = ((lines + 1) / 2 + 3) & ~3; uint16_t sum[1];
    if (a->N == 16) v_unit_lines(a, q, row, u, base, NULL, sum, NULL, st, (lines + 3) & ~3, 0, 1, 0); else v_unit_lines(a, q, row, u, base, base + n * st, sum, sum, st, n, 0, 0, 0);
#else
    uint16_t sum[V_UNIT * V_UNIT]; v_unit(a, q, row, u, base, sum, st);
#endif
}
// Of one unit. off, sum: see VPlans, with st from line to line; e: its errors, with es
static void v_foretell(VBandOf *a, const VRowOf *o, int u, const VPlans *pl, int32_t *off, uint16_t *sum, int64_t st, int16_t *e, int64_t es) {
    const VShape *const h = a->h; const VFrame *const f = a->f; const int k = o->k, q = o->q, N = a->N, ff = h->ff, from = o->from, lines = o->lines, x0 = u * N, y0 = a->y0 + from, set = f->set[k][o->row * h->uw + u], most = ((1 << h->bits) - 1) << 8; const VPlane *const p = &h->p[k];
    if (sum) v_unit(a, q, o->row, u, off, sum, st); else v_unit_alone(a, q, o->row, u, off, st);
    const int16_t *const w = f->w[k][set], *const eu = q ? f->e[1] + (int64_t)y0 * p->st + x0 : NULL; const int wa = q ? w[VI_ACROSS + 1] : 0;
    const uint16_t *const s0 = x0 < V_FAR ? o->edge[3] + V_EDGE + x0 : f->s[k] + (int64_t)y0 * p->st + x0; const int64_t ss = x0 < V_FAR ? (int64_t)(o->edge[1] - o->edge[0]) : p->st;
#if VK_WIDE || VK_TWICE
    const VNearOf *const near = pl->near[k]; v_errors_of(near, set, u % near->turns, y0 % near->ny, s0, ss, off, st, eu, p->st, wa, e, es, from, lines, ff, most, N);
#else
    (void)pl; const int down = 8 - ff, half = 1 << down >> 1, round = 1 << ff >> 1, wd = x0 + N < p->W ? N : p->W - x0, by = v_places(f, k) > 1;
    for (int j = 0; j < lines; j++) {
        int32_t *restrict to = off + j * st; const uint16_t *restrict s = s0 + j * ss; int32_t t[V_UNIT]; int16_t es_[V_UNIT];
        for (int x = 0; x < N; x++) t[x] = to[x];
        if (by) {
            const int16_t (*const d)[V_PLACES] = (const int16_t (*)[V_PLACES])f->place[k]->w[set]; const int nx = f->nx[k], line = (y0 + j) % f->ny[k] * nx;
            for (int z = 0; z < V_NEAR; z++) if (f->use[k] >> z & 1 && VN[z][1] + from + j >= 0) { const uint16_t *restrict c = s + VN[z][1] * ss + VN[z][0]; for (int x = 0; x < N; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(d[z][line + (x0 + x) % nx] * c[x])); }
        }
        for (int z = 0; z < V_NEAR; z++) if (w[z] && (!VN[z][1] || VN[z][1] + from + j >= 0)) { const uint16_t *restrict c = s + VN[z][1] * ss + VN[z][0]; const int v = w[z]; if (N == 16) for (int x = 0; x < 16; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); else for (int x = 0; x < 8; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); }
        if (eu) for (int x = 0; x < N; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)((wa * eu[j * p->st + x] + round) >> ff));
        for (int x = 0; x < N; x++) { const int P = t[x] < 0 ? 0 : t[x] > most ? most : t[x], v = s[x]; es_[x] = (int16_t)((v << ff) + ((half - P) >> down)); to[x] = (v << 8) - P - 128; }
        memcpy(e + j * es, es_, (size_t)wd * 2);
    }
#endif
}
static void v_errors(VBandOf *a, int q, int i, VPlans *pl, uint64_t only) {        // only: units with these sets
    VRowOf o; if (!v_row_of(a, q, i, &o)) return;
    const VShape *const h = a->h; VFrame *const f = a->f; const int k = o.k, N = a->N, y0 = a->y0 + o.from; const VPlane *const p = &h->p[k]; const uint8_t *const copy = f->copy + o.row * h->uw; const int64_t st = pl->st[k];
    for (int u = 0; u < h->uw; u++) {
        const int x0 = u * N, wd = x0 + N < p->W ? N : p->W - x0; int16_t *const e = f->e[k] + (int64_t)y0 * p->st + x0;
        if (copy[u]) for (int j = 0; j < o.lines; j++) memset(e + (int64_t)j * p->st, 0, (size_t)wd * 2);
        else if (only >> f->set[k][o.row * h->uw + u] & 1) v_foretell(a, &o, u, pl, pl->off[k] + y0 * st + x0, pl->sum[k] + y0 * st + x0, st, e, p->st);
    }
    for (int j = 0; j < o.lines; j++) v_line_ends(h, f, k, y0 + j, 0);
}
// What the squares of a unit's errors count: each over how large those around it are, 5 x 5 of them, where the lines of the unit are as if mirrored at its first and last one. -> about how many bits they take
#pragma GCC push_options
#pragma GCC optimize ("no-math-errno", "no-trapping-math")
static inline __attribute__((always_inline)) float v_added(float *restrict o, int wd, const int N) { for (int x = wd; x < N; x++) o[x] = 0; for (int n = N / 2; n; n /= 2) for (int x = 0; x < n; x++) o[x] += o[x + n]; return o[0]; }
static inline __attribute__((always_inline)) float v_counts_(const int16_t *restrict e, int64_t st, int wd, int lines, float least, float (*restrict by)[V_UNIT], const int N) {
    float sq[V_UNIT][V_UNIT + 16], row[V_UNIT + 4][V_UNIT], all[V_UNIT] = {0};
    for (int j = 0; j < lines; j++) { const int16_t *restrict const l = e + j * st - 2; float *restrict const s = sq[j]; for (int x = 0; x < N; x++) s[x] = (float)l[x] * (float)l[x]; for (int x = N; x < N + 4; x++) s[x] = (float)l[x] * (float)l[x]; }
    for (int j = 0; j < lines; j++) { const float *restrict const s = sq[j]; float *restrict const r = row[j + 2]; for (int x = 0; x < N; x++) r[x] = s[x] + s[x + 1] + s[x + 2] + s[x + 3] + s[x + 4]; }
    for (int i = 1; i <= 2; i++) memcpy(row[2 - i], row[2 + (i < lines ? i : 0)], sizeof *row), memcpy(row[lines + 1 + i], row[2 + (lines - 1 - i >= 0 ? lines - 1 - i : lines - 1)], sizeof *row);
    for (int j = 0; j < lines; j++) {
        float *restrict const b = by[j]; const float *restrict const s = sq[j] + 2, *restrict const r = row[j];
        for (int x = 0; x < N; x++) { const float v = 0.7213f * 25 / (least + r[x] + r[V_UNIT + x] + r[2 * V_UNIT + x] + r[3 * V_UNIT + x] + r[4 * V_UNIT + x]); b[x] = v; all[x] += v * s[x]; }
    }
    return v_added(all, wd, N);
}
static float v_counts(const int16_t *e, int64_t st, int wd, int lines, float least, float (*by)[V_UNIT], int N) { return N == 16 ? v_counts_(e, st, wd, lines, least, by, 16) : v_counts_(e, st, wd, lines, least, by, 8); }
static inline __attribute__((always_inline)) float v_counted_(const int16_t (*restrict e)[V_UNIT], const float (*restrict by)[V_UNIT], int wd, int lines, const int N) {
    float all[V_UNIT] = {0}; for (int j = 0; j < lines; j++) for (int x = 0; x < N; x++) { const float v = (float)e[j][x]; all[x] += v * v * by[j][x]; }
    return v_added(all, wd, N);
}
static float v_counted(const int16_t (*e)[V_UNIT], const float (*by)[V_UNIT], int wd, int lines, int N) { return N == 16 ? v_counted_(e, by, wd, lines, 16) : v_counted_(e, by, wd, lines, 8); }
#pragma GCC pop_options
// v_sets() sorts units before it's known what changes by place, or by what the set of the frame before changes. With that of its own, the set that came second may be better, so units where that was close try both
static void v_again(VBandOf *a, int q, int i, VPlans *pl, const VNext *next) {
    const VShape *const h = a->h; VFrame *const f = a->f; const int row = a->row + i, uw = h->uw; const uint8_t *const copy = f->copy + row * uw; next += (size_t)row * uw; int any = 0; for (int u = 0; u < uw && !any; u++) any = !copy[u] && next[u].set != V_NONE;
    VRowOf o; if (!any || !v_row_of(a, q, i, &o)) return;
    const int k = o.k, N = a->N, y0 = a->y0 + o.from; const VPlane *const p = &h->p[k]; uint8_t *const set = f->set[k] + row * uw; const int64_t st = pl->st[k]; any = 0;
    for (int u = 0; u < uw; u++) {
        const int x0 = u * N, wd = x0 + N < p->W ? N : p->W - x0; if (copy[u] || next[u].set == V_NONE || wd <= 0) continue;
        int16_t *const to = f->e[k] + (int64_t)y0 * p->st + x0, e[V_UNIT][V_UNIT]; int32_t *const was = pl->off[k] + y0 * st + x0, off[V_UNIT][V_UNIT] __attribute__((aligned(64))); float by[V_UNIT][V_UNIT];
        const float cost = v_counts(to, p->st, wd, o.lines, (float)(1 << 2 * h->ff), by, N); const uint8_t took = set[u];
        set[u] = (uint8_t)next[u].set; v_foretell(a, &o, u, pl, off[0], NULL, V_UNIT, e[0], V_UNIT);
        if (v_counted((const int16_t (*)[V_UNIT])e, (const float (*)[V_UNIT])by, wd, o.lines, N) + next[u].more + (float)VO.move >= cost) { set[u] = took; continue; }
        any = 1;
        for (int j = 0; j < o.lines; j++) if (N == 16) memcpy(was + j * st, off[j], 16 * 4); else memcpy(was + j * st, off[j], 8 * 4);
        for (int j = 0; j < o.lines; j++) if (wd == 16) memcpy(to + j * p->st, e[j], 16 * 2); else if (wd == 8) memcpy(to + j * p->st, e[j], 8 * 2); else memcpy(to + j * p->st, e[j], (size_t)wd * 2);
    }
    if (any) for (int j = 0; j < o.lines; j++) v_line_ends(h, f, k, y0 + j, 0);
}
static void v_starts(const VShape *h, const VFrame *f, const VFrame *r, int k, uint16_t *start) {
    const VPlane *const p = &h->p[k]; const int uh = V_UNIT >> p->sy; int s = f->first ? 16 << h->ff : 4 * v_cap(r->e[k][2]);
    for (int y = 0; y < p->H; y++) { const int16_t *const e = f->e[k] + (int64_t)y * p->st; start[y] = (uint16_t)s; if (f->copy[y / uh * h->uw]) s = 0; else for (int x = 0; x < 3; x++) s += v_cap(e[x]) - (s >> 2); }
}
// The errors of a plane of a band and their running sums, with what stands beside them
static void v_lines(const VBandOf *a, int q, const VPlans *pl, VWork *w) {
    const VShape *const h = a->h; const VFrame *const f = a->f; const int k = a->k + q, W = a->W, uh = a->uh, N = a->N; const VPlane *const p = &h->p[k];
    for (int j = -2; j < a->lines && a->y0 + j < p->H; j++) {
        uint16_t *const A = w->a + j * w->st, *const R = w->r + j * w->st; const int y = a->y0 + j; const int16_t *restrict const e = j < 0 ? a->upe[q][-1 - j] : f->e[k] + (int64_t)y * p->st;
#if VK_WIDE
        for (int x = -8; x < W + 8; x += 32) _mm512_storeu_si512(A + x, v_caps(e + x));
#elif VK_TWICE
        for (int x = -8; x < W + 8; x += 16) V2_STORE(A + x, v_caps(e + x));
#else
        for (int x = -8; x < W + 8; x++) A[x] = (uint16_t)v_cap(e[x]);
#endif
        if (y < 0) { memcpy(R - 8, a->run[q][-1 - j] - 8, (size_t)(W + 16) * 2); continue; }
        const uint8_t *const copy = f->copy + y / uh * h->uw; int s = pl->start[k][y];
        if (VK_WIDE && j >= 0) { memcpy(A - 3, A - w->st, 6); continue; }
        for (int u = 0; u * N < W; u++) {
            const int x1 = u * N + N < W ? u * N + N : W;
            if (copy[u]) { memset(R + u * N, 0, (size_t)(x1 - u * N) * 2); s = 0; }
            else for (int x = u * N; x < x1; x++) s += A[x] - (s >> 2), R[x] = (uint16_t)s;
        }
        v_ends(R, W, 8, 8);
        if (j >= 0) memcpy(A - 3, A - w->st, 6), R[-1] = pl->start[k][y];
    }
#if VK_WIDE                                              // of all lines at once
    const int lines = a->lines < p->H - a->y0 ? a->lines : p->H - a->y0; const uint8_t *const copy = f->copy + a->row * h->uw; const uint16_t *const begin = pl->start[k] + a->y0; uint16_t s[32] __attribute__((aligned(64)));
    for (int j = 0; j < 32; j++) s[j] = VK_LANE[j] < lines ? begin[VK_LANE[j]] : 0;
    __m512i r = _mm512_load_si512(s);
    for (int x = 0; x < W; x += 16) {
        __m512i v[16]; __m256i o[32]; uint32_t gone[2];
        v_turn_in(w->a + x, w->a + 16 * w->st + x, w->st, v);
        for (int i = 0; i < 2; i++) {
            const int u = x / N + (N == 8 ? i : 0), c = u < h->uw ? copy[u] : 1, d = u < h->uw && a->row + 1 < h->uh ? copy[h->uw + u] : 1;
            gone[i] = a->uh == 16 ? v_of_lanes(c ? 65535 : 0, d ? 65535 : 0) : v_of_lanes((c ? 255 : 0) | (d ? 65280 : 0), 0);
        }
        for (int i = 0; i < 16; i++) r = _mm512_maskz_add_epi16(~gone[i >> 3], _mm512_sub_epi16(r, _mm512_srli_epi16(r, 2)), v[i]), v[i] = r;
        v_turn_out(v, o);
        for (int j = 0; j < lines; j++) _mm256_storeu_si256((__m256i *)(w->r + j * w->st + x), o[j]);
    }
    for (int j = 0; j < lines; j++) { uint16_t *const R = w->r + j * w->st; v_ends(R, W, 0, 8); R[-1] = begin[j]; }
#endif
}
typedef int32_t VI16 __attribute__((vector_size(64))); typedef uint16_t VU16 __attribute__((vector_size(32))); typedef uint8_t VB16 __attribute__((vector_size(16)));
static inline VI16 v_wide(const uint16_t *p) { VU16 v; memcpy(&v, p, sizeof v); return __builtin_convertvector(v, VI16); }
#if VK_TWICE
static void v_levels(const VkCare *c, const VWork *w, int j, const uint16_t *sum, uint8_t *o, int from, int W) {     // what doesn't fit into 16 bits is as good as 65535
    const uint16_t *const a0 = w->a + j * w->st, *const a1 = a0 - w->st, *const a2 = a1 - w->st, *const r0 = w->r + j * w->st, *const r1 = r0 - w->st, *const r2 = r1 - w->st; const __m256i zero = _mm256_setzero_si256();
    #define V_BY(x, w) _mm256_mullo_epi16(x, _mm256_set1_epi16(w))
    for (int x = from; x < W; x += 16) {
        const __m256i s0 = _mm256_adds_epu16(_mm256_add_epi16(_mm256_mulhi_epu16(_mm256_slli_epi16(V2_LOAD(sum + x), 2), _mm256_set1_epi16((short)(c->k << 10))), _mm256_set1_epi16(4)), V_BY(V2_LOAD(a0 + x - 1), c->a1));
        const __m256i s1 = _mm256_adds_epu16(V_BY(V2_LOAD(a0 + x - 2), c->a2), V_BY(V2_LOAD(r0 + x - 1), c->r0)), s2 = _mm256_adds_epu16(V_BY(V2_LOAD(a1 + x), c->c), V_BY(_mm256_add_epi16(V2_LOAD(a1 + x - 1), V2_LOAD(a1 + x + 1)), c->d));
        const __m256i s3 = _mm256_adds_epu16(V_BY(V2_LOAD(r1 + x + 2), c->r1), _mm256_adds_epu16(V_BY(V2_LOAD(a2 + x), c->g), V_BY(V2_LOAD(r2 + x + 4), c->r2))), s = _mm256_adds_epu16(_mm256_adds_epu16(s0, s1), _mm256_adds_epu16(s2, s3));
        const __m256i l = _mm256_and_si256(_mm256_packs_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpacklo_epi16(s, zero))), 20), _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpackhi_epi16(s, zero))), 20)), _mm256_set1_epi16(127));
        _mm_storeu_si128((__m128i *)(o + x), _mm_sub_epi8(_mm_packus_epi16(_mm256_castsi256_si128(l), _mm256_extracti128_si256(l, 1)), _mm_set1_epi8(V_LEVEL)));
    }
}
#else
static void v_levels(const VkCare *c, const VWork *w, int j, const uint16_t *sum, uint8_t *o, int from, int W) {
    const uint16_t *const a0 = w->a + j * w->st, *const a1 = a0 - w->st, *const a2 = a1 - w->st, *const r0 = w->r + j * w->st, *const r1 = r0 - w->st, *const r2 = r1 - w->st; const VI16 most = (VI16){0} + 65535;
    for (int x = from; x < W; x += 16) {
        VI16 s = (v_wide(sum + x) * c->k >> 4) + 4 + v_wide(a0 + x - 1) * c->a1 + v_wide(a0 + x - 2) * c->a2 + v_wide(r0 + x - 1) * c->r0 + v_wide(a1 + x) * c->c + (v_wide(a1 + x - 1) + v_wide(a1 + x + 1)) * c->d + v_wide(r1 + x + 2) * c->r1 + v_wide(a2 + x) * c->g + v_wide(r2 + x + 4) * c->r2;
        const VI16 big = s > most; s = (s & ~big) | (most & big);
        const VB16 l = __builtin_convertvector(((VI16)__builtin_convertvector(s, VF16) >> 20 & 127) - V_LEVEL, VB16);
        memcpy(o + x, &l, 16);
    }
}
#endif
static void v_bins(const int32_t *off, uint8_t *o, int from, int W) {
    for (int x = from; x < W; x += 16) {
        VI16 a; memcpy(&a, off + x, sizeof a); a += 128; const VI16 neg = a < 0; a = (a ^ neg) - neg;
        const VI16 few = a < 512, l = ((VI16)__builtin_convertvector(a, VF16) >> 20) - 1056, big = l > VH_BINS - 1, i = (few & a >> 4) | (~few & ((big & (VH_BINS - 1)) | (~big & l)));
        const VB16 b = __builtin_convertvector(i, VB16); memcpy(o + x, &b, 16);
    }
}
// The best shape, and the best width for each level, for some counts, of which each stands for so many samples. was: those of the frame before, or NULL. Returns about how many bits all takes
static inline float v_cost(const float *restrict g, const float *restrict c, int n) { VF16 s = {0}; for (int b = 0; b < n; b += 16) { VF16 x, y; memcpy(&x, g + b, sizeof x); memcpy(&y, c + b, sizeof y); s += x * y; } float z = 0; for (int i = 0; i < 16; i++) z += s[i]; return z; }
static double v_fit(const uint32_t (*hist)[VH_BINS], float each, const float (*VC)[VH_BINS], const uint8_t *was, int only, int *shape, uint8_t *id) {      // only: the one shape to try, or -1
    double all[VK_SHAPES] = {0}, least = 1e300; uint8_t to[VK_SHAPES][128] = {{0}};
    for (int l = 0; l < V_LEVELS; l++) {
        float g[VH_BINS] __attribute__((aligned(64))); uint32_t any = 0; int n = 0;
        for (int b = 0; b < VH_BINS; b++) g[b] = (float)hist[l][b] * each, any += hist[l][b];
        for (int b = 0; b < VH_BINS; b++) if (hist[l][b]) n = b + 1;
        for (int s = only < 0 ? 0 : only; s < (only < 0 ? VK_SHAPES : only + 1); s++) {
            const int is = was ? was[l + V_LEVEL] : l ? to[s][l + V_LEVEL - 1] : VK_IDS - 1; int best = is; float m = 1e30f;
            #define V_FIT(i) { const int at = i; if (at >= 0 && at < VK_IDS) { const int d = abs(at - is); const float z = v_cost(g, VC[s * VK_IDS + at], n) + (d ? 3.5f + 1.5f * (float)ilog2u((uint32_t)d) : 0.4f); if (z < m) m = z, best = at; } }
            if (any) { V_FIT(is) for (int i = 4; i < VK_IDS; i += 8) V_FIT(i) for (int by = 4; by; by >>= 1) { const int c = best; V_FIT(c - by) V_FIT(c + by) } all[s] += m; }
            to[s][l + V_LEVEL] = (uint8_t)best;
        }
    }
    if (only >= 0) *shape = only, least = all[only]; else for (int s = 0; s < VK_SHAPES; s++) if (all[s] < least) least = all[s], *shape = s;
    memcpy(id, to[*shape], 128);
    return least;
}
// The same with widths that move by places: counts for each place of a plane, or of two. move[]: how far those of the frame before did, or V_FIXED if one doesn't, and then how far they do now
enum { V_FIXED = 1000 };
static double v_fit_by(const uint32_t (*hist)[V_LEVELS][VH_BINS], int places, float each, const float (*VC)[VH_BINS], const uint8_t *was, int *shape, uint8_t *id, int *move) {
    uint32_t (*const all)[VH_BINS] = got(calloc(V_LEVELS, sizeof *all)); float (*const g)[V_LEVELS][VH_BINS] = got(aligned_alloc(64, (size_t)places * sizeof *g)); int n[V_LEVELS] = {0};
    for (int c = 0; c < places; c++) for (int l = 0; l < V_LEVELS; l++) for (int b = 0; b < VH_BINS; b++) { const uint32_t z = hist[c][l][b]; all[l][b] += z; g[c][l][b] = (float)z * each; if (z && b >= n[l]) n[l] = b + 1; }
    int s0 = 0, moved[2 * V_PLACES]; uint8_t to[128]; v_fit((const uint32_t (*)[VH_BINS])all, each, VC, was, -1, &s0, to); memcpy(moved, move, (size_t)places * sizeof *moved);
    double least = 1e300; int m[2 * V_PLACES], far = 8; for (int c = 0; c < places; c++) { m[c] = moved[c] == V_FIXED ? 0 : moved[c]; if (m[c]) far = 2; }      // far: steps to begin with. Those of the frame before are nearly right
    for (int s = s0; s < VK_SHAPES && s < s0 + 3; s++) {  // each place alone has lighter ends than all together. What is good for one shape is nearly so for the next
        uint8_t is[128]; double cost = 0; memcpy(is, to, sizeof is);
        for (int turn = 0; turn < 2; turn++) {
            for (int c = 0; c < places; c++) if (moved[c] != V_FIXED) {
                float best = 1e30f; int at = m[c];
                #define V_MOVE(i) { const int d_ = i; if (abs(d_) <= 40) { float z = d_ != moved[c] ? 4 : 0; for (int l = 0; l < V_LEVELS; l++) if (n[l]) z += v_cost(g[c][l], VC[s * VK_IDS + vk_within(is[l + V_LEVEL] + d_)], n[l]); if (z < best) best = z, at = d_; } }
                V_MOVE(m[c]) for (int by = far; by; by >>= 1) { const int c_ = at; V_MOVE(c_ - by) V_MOVE(c_ + by) }
                m[c] = at;
            }
            cost = 0;
            for (int l = 0; l < V_LEVELS; l++) if (n[l]) {
                const int from = was ? was[l + V_LEVEL] : l ? is[l + V_LEVEL - 1] : VK_IDS - 1; float best = 1e30f; int at = is[l + V_LEVEL];
                #define V_WIDTH(i) { const int i_ = i, d_ = abs(i_ - from); if (i_ >= 0 && i_ < VK_IDS) { float z = d_ ? 3.5f + 1.5f * (float)ilog2u((uint32_t)d_) : 0.4f; for (int c = 0; c < places; c++) z += v_cost(g[c][l], VC[s * VK_IDS + vk_within(i_ + m[c])], n[l]); if (z < best) best = z, at = i_; } }
                V_WIDTH(at) V_WIDTH(from) for (int by = turn ? 1 : 4; by; by >>= 1) { const int c_ = at; V_WIDTH(c_ - by) V_WIDTH(c_ + by) }
                is[l + V_LEVEL] = (uint8_t)at; cost += best;
            }
            far = 2;
        }
        memcpy(to, is, sizeof to);
        if (cost >= least) break;
        least = cost, *shape = s, memcpy(id, is, sizeof is), memcpy(move, m, (size_t)places * sizeof *m);
    }
#ifdef V_WILD
    for (int c = 0; c < places; c++) if (moved[c] != V_FIXED) { const uint32_t z = (all[9][1] * 2654435761u + (uint32_t)c * 40503u) * 48271u; if (z >> 30 == 1) move[c] = (int)((z >> 12) % 61) - 30; }
#endif
    free(all); free(g);
    return least;
}
// The odds of the samples of a line, and where they begin: from << 16 | how many. 0 for one that isn't in the stream; with the highest bit if its value follows as it is
// moves: for V_AHEAD_OF samples from the first of the line on what comes to the widths, see VkIn, which goes on with a period of nx; or NULL
enum { V_AHEAD_OF = 32 + V_COLS };
static double v_symbols(const VShape *h, const VkShape *sh, const uint8_t *id, const uint8_t *copy, int N, int W, const uint8_t *level, int32_t *line, const uint16_t *moves, int nx) {
    uint32_t *const o = (uint32_t *)line; double bits = 0;
    (void)h;
#if VK_WIDE
    const __m512i T0 = _mm512_loadu_si512(id), T1 = _mm512_loadu_si512(id + 64), c0 = _mm512_loadu_si512(sh->c0), c0b = _mm512_loadu_si512(sh->c0 + 32), c1 = _mm512_loadu_si512(sh->c1), c1b = _mm512_loadu_si512(sh->c1 + 32);
    const __m512i bias = _mm512_set1_epi16(VK_NO_MOVE), wide = _mm512_set1_epi16(VK_NO_MOVE + VK_IDS - 1), eight = _mm512_set1_epi16(V_LEVEL); const __m512 far = _mm512_set1_ps(1 << 26), near = _mm512_set1_ps(-(1 << 26));
    for (int x = 0; x < W; x += 32) {
        const __m512i is = _mm512_maskz_permutex2var_epi8(0x5555555555555555ull, T0, _mm512_add_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(level + x))), eight), T1);
        const __m512i dw = _mm512_slli_epi16(moves ? _mm512_min_epi16(_mm512_max_epi16(_mm512_add_epi16(is, _mm512_loadu_si512(moves + x % nx)), bias), wide) : _mm512_add_epi16(is, bias), 4);       // the upper half of a float
        const __m512 da = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(dw)), 16)), db = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(dw, 1)), 16));
        const __m512 pa = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(line + x)), da), pb = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(line + x + 16)), db);
        const __m512i za = _mm512_srai_epi32(_mm512_cvttps_epi32(_mm512_min_ps(_mm512_max_ps(pa, near), far)), 8), zb = _mm512_srai_epi32(_mm512_cvttps_epi32(_mm512_min_ps(_mm512_max_ps(pb, near), far)), 8);
        const __m512i z0 = _mm512_packs_epi32(za, zb), z1 = _mm512_packs_epi32(_mm512_add_epi32(za, _mm512_cvttps_epi32(da)), _mm512_add_epi32(zb, _mm512_cvttps_epi32(db)));
        __m512i lo = VK_ODDS(z0), n = _mm512_sub_epi16(VK_ODDS(z1), lo); const __mmask32 none = _mm512_testn_epi16_mask(n, n), below = _mm512_movepi16_mask(z0);
        if (none) {
            n = _mm512_mask_mov_epi16(n, none & below, _mm512_set1_epi16((short)sh->low)); n = _mm512_mask_mov_epi16(n, none & ~below, _mm512_set1_epi16((short)(32768 - sh->high)));
            lo = _mm512_mask_mov_epi16(lo, none & below, _mm512_set1_epi16((short)0x8000)); lo = _mm512_mask_mov_epi16(lo, none & ~below, _mm512_set1_epi16((short)(0x8000 | sh->high)));
        }
        _mm512_storeu_si512(o + x, _mm512_unpacklo_epi16(n, lo)); _mm512_storeu_si512(o + x + 16, _mm512_unpackhi_epi16(n, lo));
    }
    for (int u = 0; u * N < W; u++) if (copy[u]) memset(o + u * N, 0, (size_t)N * 4);
    if (VO.say) for (int x = 0; x < W; x++) if (o[x]) bits += 15 - log2(o[x] & 32767) + (o[x] >> 31 ? 16 : 0);
    memset(o + W, 0, 32 * 4);
    return bits;
#endif
#if VK_TWICE
    float all[VK_IDS + 1], by[256] = {0}; for (int i = 0; i < VK_IDS; i++) all[i] = (float)vk_delta(i);
    int32_t ids[256] = {0}; for (int l = 0; l < V_LEVELS; l++) ids[l] = id[l + V_LEVEL], by[l] = all[ids[l]];             // units that are copied have no level of their own, but an old one or 0
    const __m256 far = _mm256_set1_ps(1 << 26), near = _mm256_set1_ps(-(1 << 26)); const V2 raw = _mm256_set1_epi16((short)0x8000);
    for (int x = 0; x < W; x += 16) {
        const __m128i l = _mm_loadu_si128((const __m128i *)(level + x));
        __m256 da, db;
        if (moves) {
            float t[16]; for (int i = 0; i < 16; i++) t[i] = all[vk_within(ids[level[x + i]] + moves[x % nx + i] - VK_NO_MOVE)];
            da = _mm256_loadu_ps(t); db = _mm256_loadu_ps(t + 8);
        } else da = _mm256_i32gather_ps(by, _mm256_cvtepu8_epi32(l), 4), db = _mm256_i32gather_ps(by, _mm256_cvtepu8_epi32(_mm_srli_si128(l, 8)), 4);
        const __m256 pa = _mm256_mul_ps(_mm256_cvtepi32_ps(V2_LOAD(line + x)), da), pb = _mm256_mul_ps(_mm256_cvtepi32_ps(V2_LOAD(line + x + 8)), db);
        const V2 za = _mm256_srai_epi32(_mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(pa, near), far)), 8), zb = _mm256_srai_epi32(_mm256_cvttps_epi32(_mm256_min_ps(_mm256_max_ps(pb, near), far)), 8);
        const V2 z0 = _mm256_packs_epi32(za, zb), z1 = _mm256_packs_epi32(_mm256_add_epi32(za, _mm256_cvttps_epi32(da)), _mm256_add_epi32(zb, _mm256_cvttps_epi32(db)));
        V2 lo, hi; vk_odds_twice(sh, z0, z1, &lo, &hi);
        V2 n = _mm256_sub_epi16(hi, lo); const V2 none = _mm256_cmpeq_epi16(n, _mm256_setzero_si256()); lo = _mm256_add_epi16(lo, _mm256_set1_epi16(16384));
        if (_mm256_movemask_epi8(none)) {
            const V2 below = _mm256_srai_epi16(z0, 15);
            n = _mm256_blendv_epi8(n, _mm256_blendv_epi8(_mm256_set1_epi16((short)(32768 - sh->high)), _mm256_set1_epi16((short)sh->low), below), none);
            lo = _mm256_blendv_epi8(lo, _mm256_or_si256(raw, _mm256_andnot_si256(below, _mm256_set1_epi16((short)sh->high))), none);
        }
        V2_STORE(o + x, _mm256_unpacklo_epi16(n, lo)); V2_STORE(o + x + 8, _mm256_unpackhi_epi16(n, lo));
    }
    for (int u = 0; u * N < W; u++) if (copy[u]) memset(o + u * N, 0, (size_t)N * 4);
    if (VO.say) for (int x = 0; x < W; x++) if (o[x]) bits += 15 - log2(o[x] & 32767) + (o[x] >> 31 ? 16 : 0);
    memset(o + W, 0, 32 * 4);
    return bits;
#endif
    for (int u = 0; u * N < W; u++) {
        const int x0 = u * N, x1 = x0 + N < W ? x0 + N : W;
        if (copy[u]) { memset(o + x0, 0, (size_t)(x1 - x0) * 4); continue; }
        for (int x = x0; x < x1; x++) {
            const int delta = vk_delta(vk_within(id[level[x] + V_LEVEL] + (moves ? moves[x % nx] - VK_NO_MOVE : 0))), lo = vk_odds(sh, line[x], delta), hi = vk_odds(sh, (int64_t)line[x] + 256, delta);
            o[x] = hi > lo ? (uint32_t)lo << 16 | (uint32_t)(hi - lo) : line[x] < 0 ? 1u << 31 | (uint32_t)sh->low : 1u << 31 | (uint32_t)sh->high << 16 | (uint32_t)(32768 - sh->high);
        }
        if (VO.say) for (int x = x0; x < x1; x++) bits += 15 - log2(o[x] & 32767) + (o[x] >> 31 ? 16 : 0);
    }
    memset(o + W, 0, 32 * 4);
    return bits;
}
#if VK_WIDE
static inline __attribute__((always_inline)) void v_turn_lines(const uint32_t *const *p, int t, __m512i *o) {      // as v_turn_dwords(), of lines anywhere
    __m512i a[16], b[16];
    for (int i = 0; i < 8; i++) { const __m512i x = _mm512_loadu_si512(p[2 * i] + t), y = _mm512_loadu_si512(p[2 * i + 1] + t); a[2 * i] = _mm512_unpacklo_epi32(x, y); a[2 * i + 1] = _mm512_unpackhi_epi32(x, y); }
    for (int i = 0; i < 16; i += 4) b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]), b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]), b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]), b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
    for (int i = 0; i < 4; i++) {
        const __m512i x = _mm512_shuffle_i32x4(b[i], b[4 + i], 0x88), y = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0x88), z = _mm512_shuffle_i32x4(b[i], b[4 + i], 0xdd), w = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0xdd);
        o[i] = _mm512_shuffle_i32x4(x, y, 0x88); o[8 + i] = _mm512_shuffle_i32x4(x, y, 0xdd); o[4 + i] = _mm512_shuffle_i32x4(z, w, 0x88); o[12 + i] = _mm512_shuffle_i32x4(z, w, 0xdd);
    }
}
// The next states, of 16 lanes. A quotient by floats is off by one at the most, which the remainder shows
static inline __attribute__((always_inline)) __m512i v_next(__m512i x, __m512i v, __m512i n, __mmask16 is) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i q = _mm512_cvttps_epu32(_mm512_mul_ps(_mm512_cvtepu32_ps(x), _mm512_div_ps(_mm512_set1_ps(1), _mm512_cvtepi32_ps(n)))), r = _mm512_sub_epi32(x, _mm512_mullo_epi32(q, n));
    const __mmask16 less = _mm512_movepi32_mask(r); q = _mm512_mask_sub_epi32(q, less, q, one); r = _mm512_mask_add_epi32(r, less, r, n);
    const __mmask16 more = _mm512_cmpge_epi32_mask(r, n); q = _mm512_mask_add_epi32(q, more, q, one); r = _mm512_mask_sub_epi32(r, more, r, n);
    return _mm512_mask_add_epi32(x, is, _mm512_slli_epi32(q, 15), _mm512_add_epi32(r, _mm512_and_si512(_mm512_srli_epi32(v, 16), _mm512_set1_epi32(32767))));
}
static uint8_t *v_rans_wide(const uint32_t *const *o, const uint16_t *const *s, int to, uint32_t *state, uint8_t *w) {
    uint32_t y[32] __attribute__((aligned(64))); for (int j = 0; j < 32; j++) y[VK_LANE[j]] = state[j];
    __m512i x0 = _mm512_load_si512(y), x1 = _mm512_load_si512(y + 16); const __m512i low = _mm512_set1_epi32(32767);
    uint16_t at[32] __attribute__((aligned(64))); for (int j = 0; j < 32; j++) at[j] = (uint16_t)(2 * VK_LANE[j]);
    const __m512i words = _mm512_load_si512(at);         // the lower half of each lane, in the order of words
    for (int t = ((to + 15) & ~15) - 16; t >= 0; t -= 16) {
        __m512i a[16], b[16]; v_turn_lines(o, t, a); v_turn_lines(o + 16, t, b);
        for (int i = 15; i >= 0; i--) {
            const __m512i v0 = a[i], v1 = b[i], n0 = _mm512_and_si512(v0, low), n1 = _mm512_and_si512(v1, low);
            uint32_t raw = _mm512_movepi32_mask(v0) | (uint32_t)_mm512_movepi32_mask(v1) << 16;
            if (__builtin_expect(raw != 0, 0)) { raw = v_of_lanes(raw & 65535, raw >> 16); for (; raw; raw &= ~(1u << (31 - __builtin_clz(raw)))) w -= 2, memcpy(w, &s[VK_LANE[31 - __builtin_clz(raw)]][t + i], 2); }
            const __mmask16 is0 = _mm512_test_epi32_mask(n0, n0), is1 = _mm512_test_epi32_mask(n1, n1), out0 = _mm512_mask_cmpge_epu32_mask(is0, _mm512_srli_epi32(x0, 17), n0), out1 = _mm512_mask_cmpge_epu32_mask(is1, _mm512_srli_epi32(x1, 17), n1);
            const uint32_t out = v_of_lanes(out0, out1); const int n = __builtin_popcount(out);
            w -= 2 * n; _mm512_mask_storeu_epi16(w, _bzhi_u32(~0u, (unsigned)n), _mm512_maskz_compress_epi16(out, _mm512_permutex2var_epi16(x0, words, x1)));
            x0 = _mm512_mask_srli_epi32(x0, out0, x0, 16); x1 = _mm512_mask_srli_epi32(x1, out1, x1, 16);
            x0 = v_next(x0, v0, n0, is0); x1 = v_next(x1, v1, n1, is1);
        }
    }
    _mm512_store_si512(y, x0); _mm512_store_si512(y + 16, x1); for (int j = 0; j < 32; j++) state[j] = y[VK_LANE[j]];
    return w;
}
#endif
#if VK_TWICE
static uint8_t V_LAST[256][16] __attribute__((aligned(16)));         // of eight words those whose bit is set, moved to the end
static void v_last(void) { for (int m = 0; m < 256; m++) for (int i = 7, n = 7; i >= 0; i--) if (m >> i & 1) V_LAST[m][2 * n] = (uint8_t)(2 * i), V_LAST[m][2 * n + 1] = (uint8_t)(2 * i + 1), n--; }
static inline __attribute__((always_inline)) void v_turn_lines8(const uint32_t *const *p, int t, V2 *o) {        // 8 lines of 8 numbers each: vector i has number i of each line
    V2 a[8], b[8];
    for (int i = 0; i < 4; i++) { const V2 x = V2_LOAD(p[2 * i] + t), y = V2_LOAD(p[2 * i + 1] + t); a[2 * i] = _mm256_unpacklo_epi32(x, y); a[2 * i + 1] = _mm256_unpackhi_epi32(x, y); }
    for (int i = 0; i < 8; i += 4) b[i] = _mm256_unpacklo_epi64(a[i], a[i + 2]), b[i + 1] = _mm256_unpackhi_epi64(a[i], a[i + 2]), b[i + 2] = _mm256_unpacklo_epi64(a[i + 1], a[i + 3]), b[i + 3] = _mm256_unpackhi_epi64(a[i + 1], a[i + 3]);
    for (int i = 0; i < 4; i++) o[i] = _mm256_permute2x128_si256(b[i], b[4 + i], 0x20), o[4 + i] = _mm256_permute2x128_si256(b[i], b[4 + i], 0x31);
}
// o, s: lines in the order of the states. The last bit of a state doesn't matter for its quotient by more than one, and the remainder shows that
static uint8_t *v_rans_twice(const uint32_t *const *o, const uint16_t *const *s, int to, uint32_t *state, uint8_t *w) {
    static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, v_last);
    V2 x[4]; for (int g = 0; g < 4; g++) x[g] = V2_LOAD(state + 8 * g);
    const V2 low = _mm256_set1_epi32(32767), words = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1), one = _mm256_set1_epi32(1), none = _mm256_setzero_si256();
    for (int t = ((to + 7) & ~7) - 8; t >= 0; t -= 8) {
        V2 a[4][8]; for (int g = 0; g < 4; g++) v_turn_lines8(o + 8 * g, t, a[g]);
        for (int i = 7; i >= 0; i--) {
            if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_or_si256(a[0][i], a[1][i]), _mm256_or_si256(a[2][i], a[3][i])))), 0))
                for (int j = 31; j >= 0; j--) if (o[j][t + i] >> 31) w -= 2, memcpy(w, &s[j][t + i], 2);
            for (int g = 3; g >= 0; g--) {
                const V2 v = a[g][i], n = _mm256_and_si256(v, low), is = _mm256_cmpgt_epi32(n, none); V2 y = x[g];
                const V2 out = _mm256_andnot_si256(_mm256_cmpgt_epi32(n, _mm256_srli_epi32(y, 17)), is); const int m = _mm256_movemask_ps(_mm256_castsi256_ps(out));
                _mm_storeu_si128((__m128i *)(w - 16), _mm_shuffle_epi8(_mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_shuffle_epi8(y, words), 8)), _mm_load_si128((const __m128i *)V_LAST[m]))); w -= 2 * __builtin_popcount((unsigned)m);
                y = _mm256_srlv_epi32(y, _mm256_and_si256(out, _mm256_set1_epi32(16)));
                V2 q = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(y, 1)), _mm256_div_ps(_mm256_set1_ps(2), _mm256_cvtepi32_ps(n)))), r = _mm256_sub_epi32(y, _mm256_mullo_epi32(q, n));
                const V2 less = _mm256_srai_epi32(r, 31); q = _mm256_add_epi32(q, less); r = _mm256_add_epi32(r, _mm256_and_si256(less, n));
                const V2 fits = _mm256_cmpgt_epi32(n, r); q = _mm256_add_epi32(q, _mm256_andnot_si256(fits, one)); r = _mm256_sub_epi32(r, _mm256_andnot_si256(fits, n));
                x[g] = _mm256_blendv_epi8(y, _mm256_add_epi32(_mm256_slli_epi32(q, 15), _mm256_add_epi32(r, _mm256_and_si256(_mm256_srli_epi32(v, 16), low))), is);
            }
        }
    }
    for (int g = 0; g < 4; g++) V2_STORE(state + 8 * g, x[g]);
    return w;
}
#endif
// The stream of a frame, from the last sample to the first; the result ends where the room does
static uint8_t *v_rans(const VShape *h, const VFrame *f, const VPlans *pl, int64_t coded, uint8_t **from, int64_t *bytes) {
    const int64_t room = coded * 8 + 256; uint8_t *const out = got(malloc((size_t)room)), *const end = out + room, *w = end;
    const int many = f->states; uint32_t x[VK_LANES]; for (int j = 0; j < VK_LANES; j++) x[j] = 1 << 16;
    for (int b = h->bands - 1; b >= 0; b--) for (int last = h->planes - 1, first; last >= 0; last = first - 1) {
        first = h->two && last == 2 ? 1 : last;
        const int two = last > first, lines = V_BAND >> h->p[last].sy, W = h->p[last].W, y0 = b * lines; static const uint32_t none[65536 + 4096];
        const uint32_t *o[VK_LANES]; const uint16_t *s[VK_LANES]; int to = 0;       // by lanes
        for (int l = 0; l < VK_LANES; l++) {
            const int k = two && l < 16 ? first : last, y = y0 + (two ? l & 15 : l), lag = two ? 4 * (l & 15) + 4 * (l >> 4) : 4 * l; o[l] = none; s[l] = f->s[k];
            if (y >= h->p[k].H || (!two && l >= lines)) continue;
            o[l] = (const uint32_t *)pl->off[k] + y * pl->st[k] - lag; s[l] = f->s[k] + (int64_t)y * h->p[k].st - lag; if (W + lag > to) to = W + lag;
        }
#if VK_WIDE
        if (many == VK_LANES) { w = v_rans_wide(o, s, to, x, w); continue; }
#elif VK_TWICE
        if (many == VK_LANES) {
            const uint32_t *in[VK_LANES]; const uint16_t *of[VK_LANES]; for (int j = 0; j < VK_LANES; j++) in[j] = o[VK_LANE[j]], of[j] = s[VK_LANE[j]];
            w = v_rans_twice(in, of, to, x, w); continue;
        }
#endif
        for (int t = to - 1; t >= 0; t--) {
            uint32_t v[VK_LANES], raw = 0, any = 0;
            for (int j = 0; j < VK_LANES; j++) v[j] = o[VK_LANE[j]][t], raw |= (v[j] >> 31) << j, any |= v[j];
            if (any) for (int from = VK_LANES - many; from >= 0; from -= many) {       // the turns, from the last to the first
                if (raw) for (int j = from + many - 1; j >= from; j--) if (raw >> j & 1) w -= 2, memcpy(w, &s[VK_LANE[j]][t], 2);
                for (int j = from + many - 1; j >= from; j--) if (v[j]) {
                    const uint32_t n = v[j] & 32767; uint32_t z = x[j - from];
                    if (z >> 17 >= n) { w -= 2; const uint16_t e = (uint16_t)z; memcpy(w, &e, 2); z >>= 16; }
                    x[j - from] = ((z / n) << 15) + z % n + (v[j] >> 16 & 32767);
                }
            }
        }
    }
    for (int j = many - 1; j >= 0; j--) w -= 4, memcpy(w, &x[j], 4);
    must(w >= out);
    *from = w; *bytes = end - w;
    return out;
}
// About how many bits the samples of plane k0 + q take with the errors that it has now, by some of its bands: those that v_looked() names. P: its places, or 1 to say what it would take without widths of their own
static int v_looked(const VShape *h, int k, int band) { const int64_t many = ((int64_t)h->p[k].W * h->p[k].H >> 18) + 1, most = h->bands / 4 > 1 ? h->bands / 4 : 1, step = many < most ? many : most; return band % step == step / 2; }
static double v_takes(const VShape *h, VFrame *now, const VFrame *was, int k0, int q, int P, const VPlans *pl, VRoom *room, VWork *work, const float (*VC)[VH_BINS], int threads) {
    const int k = k0 + q, nx = P > 1 ? now->nx[k] : 1, ny = P > 1 ? now->ny[k] : 1, care = was ? was->care[k0] : 2; int some = 0; for (int b = 0; b < h->bands; b++) some += v_looked(h, k, b);
    const float each = (float)h->bands / (float)some;
    v_starts(h, now, was, k, pl->start[k]);
    for (int i = 0; i < threads; i++) { if (!work[i].by) work[i].by = got(malloc(2 * V_PLACES * sizeof *work[i].by)); memset(work[i].by, 0, (size_t)P * sizeof *work[i].by); }
V_SHARE
    for (int b = 0; b < h->bands; b++) {
        if (!v_looked(h, k, b)) continue;
        VWork *const w = &work[omp_get_thread_num()]; VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, b);
        v_lines(&a, q, pl, w);
        for (int j = 0; j < a.lines && a.y0 + j < a.H; j++) {
            const int y = a.y0 + j; const int64_t at = y * pl->st[k]; const uint8_t *const copy = now->copy + y / a.uh * h->uw; uint32_t (*const g)[V_LEVELS][VH_BINS] = w->by + y % ny * nx;
            for (int u = 0; u * a.N < a.W; u++) if (!copy[u]) {
                const int x0 = u * a.N, x1 = x0 + a.N < a.W ? x0 + a.N : a.W;
                v_bins(pl->off[k] + at, w->bin, x0, x1); v_levels(&V_CARE[care], w, j, pl->sum[k] + at, w->level, x0, x1);
                for (int x = x0; x < x1; x++) g[x % nx][w->level[x]][w->bin[x]]++;
            }
        }
    }
    for (int i = 1; i < threads; i++) for (int c = 0; c < P; c++) for (int l = 0; l < V_LEVELS; l++) for (int b = 0; b < VH_BINS; b++) work[0].by[c][l][b] += work[i].by[c][l][b];
    int shape, move[2 * V_PLACES] = {0}; uint8_t ids[128];
    return P > 1 ? v_fit_by((const uint32_t (*)[V_LEVELS][VH_BINS])work[0].by, P, each, VC, NULL, &shape, ids, move) : v_fit((const uint32_t (*)[VH_BINS])work[0].by[0], each, VC, NULL, -1, &shape, ids);
}
static double VS[4][V_PLANES + 4];                      // for reports, if VO.say: bytes by plane, for first and other frames
// Frames that depend on nothing before them. size[t]: how many bytes each takes
// Another way to pack all bytes of a frame, for screens, whose text and lines come again and again. Returns how many bytes it makes, or 0 if they aren't fewer than `below`
static int64_t v_plain(const uint8_t *in, int64_t n, int64_t below, int depth, uint8_t **out);
enum { V_SECOND = -2, V_AS_FILM = 99 };                  // as depth: the first frame isn't packed at all, only to see what the second one takes. (-1: without v_plain().) V_AS_FILM: without it too, but else in full
// A frame whose stream is being coded: what tells of it, and the stream
typedef struct { uint8_t *head, *own, *body; uint32_t n; int64_t size; } VDone;
static int64_t v_put(VOut *out, VDone *d) {
    const int64_t before = out->n;
    v_out(out, &d->n, 4); v_out(out, d->head, d->n); v_out(out, d->body, d->size); free(d->head); free(d->own); d->own = NULL;
    return out->n - before;
}
static void v_known(const VShape *h, VFrame *f, int k, VNearOf *near) { v_pairs_of(h, f, k); if (VK_WIDE || VK_TWICE) v_near_of(h, f, k, near, 0); }       // to foretell a plane
static void v_encode_group(const uint8_t *in, const int64_t *from, const VShape *h, const VLayout *l, int64_t bytes, int frames, const float (*VC)[VH_BINS], VOut *out, int64_t *took, uint8_t *given, int depth, int threads) {
    const int uh = h->uh, units = h->uw * uh, bands = h->bands;
    VFrame *const f = got(malloc(2 * sizeof *f)); VPyr y[2]; VRoom *room = got(malloc((size_t)threads * sizeof *room)); VSide side; VLearn *const L = got(calloc((size_t)h->planes, sizeof *L)); VPlans odds[2]; VWork *const work = got(malloc((size_t)threads * sizeof *work));
    for (int i = 0; i < 2; i++) v_frame_new(h, &f[i]), v_pyr_new(h, &y[i]);
    for (int i = 0; i < threads; i++) v_room_new(h, &room[i]), v_work_new(h, &work[i]);
    for (int k = 0; k < h->planes; k++) L[k].sum = got(calloc(V_SETS, sizeof *L[k].sum)), L[k].next = got(malloc((size_t)units * sizeof *L[k].next));
    // A stream has one order from its last sample to its first. So with threads that share the frames, it is coded beside the work on the next frame, and there are odds of two frames
    VNearOf near[V_PLANES] = {{{0}}}; VChanged changed[V_PLANES] = {{0}};
    const int beside = threads > 1; VDone done[2] = {{0}};
    for (int i = 0; i <= beside; i++) v_plans_new(h, &odds[i]);
    const VCov cov = {got(aligned_alloc(64, (size_t)units * V_COVS * 2 * sizeof *cov.q)), got(malloc((size_t)units * sizeof *cov.by)), (int64_t)units * V_COVS};
    int64_t last = 0, differed = 0; int cut = 0; VLuck luck = {8, 0};
    for (int t = 0; t < frames; t++) {
        if (out->most && __atomic_load_n(out->sum, __ATOMIC_RELAXED) > out->most) { out->bad = 1; while (frames > t) frames--, took[frames] = 0, given[frames] = 0; break; }
        VFrame *const now = &f[t & 1]; const VFrame *const was = t ? &f[~t & 1] : NULL;
        now->first = !was; given[t] = 0;
        VPlans pl = odds[beside & t]; for (int k = 0; k < h->planes; k++) pl.near[k] = &near[k]; VDone *const d = &done[t & 1]; double about = 0;
V_SHARE
        for (int b = 0; b < bands; b++) v_get_band(h, l, now, b, in + from[t]);
        v_pyr_fill(&y[t & 1], now->s[0], threads);
        memset(now->copy, 0, (size_t)units);
        if (depth == V_SECOND && !t) {
            v_side_new(&side); v_given_side(h, now); took[0] = 0; given[0] = 1;
V_SHARE
            for (int b = 0; b < bands; b++) v_given_band(h, now, b);
            continue;
        }
        // Where the scene changes, new sets are looked for at once, and for the next frame again, since the one with the cut had no use for the frame before.
        // A cut between the first two is only seen in the third one: a film may begin with a title that stands still, whose repeats aren't here
        const int64_t differs = was ? v_motion(h, now, was, &y[t & 1], &y[~t & 1], &luck, threads) : 0; const int late = t == 2 && differed / 4 > differs, cut_was = cut | late; int added = 0;
        cut = t > 1 && differs > differed + differed / 2; differed = differs;
        int64_t coded = 0;
        for (int k = 0; k < h->planes; k++) {
            const VPlane *const p = &h->p[k]; const int N = V_UNIT >> p->sx, high = V_UNIT >> p->sy;
            for (int r = 0; r < uh; r++) for (int u = 0; u < h->uw; u++) if (!now->copy[r * h->uw + u]) { const int w = (u + 1) * N < p->W ? N : p->W - u * N, m = (r + 1) * high < p->H ? high : p->H - r * high; if (w > 0 && m > 0) coded += w * m; }
        }
        now->states = coded < VO.fewer ? 1 : coded < VO.few ? 8 : VK_LANES;
#ifdef V_WILD                                            // for tests: small frames never get as many otherwise
        now->states = (int[]){VK_LANES, 8, 1}[coded % 3];
#endif
        double part[V_PLANES] = {0};
        for (int k0 = 0, planes; k0 < h->planes; k0 += planes) {      // planes that share their bands
            planes = h->two && k0 ? 2 : 1;
            for (int q = 0; q < planes; q++) {
                const int k = k0 + q, joined = v_sets(h, now, was, k, late ? 2 : cut | cut_was, &L[k], room, &cov, v_changed(h, was, k, &changed[k]), cut || !t ? 1 : frames - t, threads); added += joined; v_places_on(now, was, k, &L[k]); v_known(h, now, k, &near[k]);
                uint64_t only = ~0ull; double before = 0; int part = 0;       // 1: only the bands that v_takes() looks at, 2: only the others
                for (int again = 0; ; again++) {
V_SHARE
                    for (int r = 0; r < uh; r++) { if (part && v_looked(h, k, r / 2) != (part == 1)) continue; VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, r / 2); v_errors(&a, q, r & 1, &pl, only); }
                    if (depth < 0 || again > 1 || (again && !part)) break;
                    if (again) {                         // least squares say what is good for the few large errors. Is it for all of them?
                        const double after = v_takes(h, now, was, k0, q, v_places(now, k), &pl, room, work, VC, threads);
                        if (VO.say > 1) fprintf(stderr, "places of plane %d: %.0f bits without, %.0f with them\n", k, before, after);
                        if (after + VO.places_bits < before * (1 - VO.places_worth)) part = 2; else v_no_places(now, k), v_known(h, now, k, &near[k]);
                        continue;
                    }
                    VLearn *const l = &L[k]; if (now->anew[k]) {      // a period stays, and is looked for again at a cut, or after a while
                        if (l->look || t - l->looked >= 64) v_period(h, now, k), l->looked = t; else if (v_places(was, k) > 1) { now->nx[k] = was->nx[k]; now->ny[k] = was->ny[k]; now->rounds[k] = was->rounds[k]; v_place_room(now, k); memset(now->place[k], 0, offsetof(VPlaces, pair)); }
                        l->by_pause = 1; l->by_due = 0; l->joined = 0; memset(l->by, 0, sizeof l->by); memset(l->around, 0, sizeof l->around); }
                    l->joined += joined; if (v_places(now, k) < 2 || (l->by_due-- > 0 && 4 * l->joined < now->sets[k])) break;
                    l->joined = 0;
                    l->by_pause = l->by_pause < VO.learn ? 2 * l->by_pause : VO.learn; l->by_due = l->by_pause - 1;
#ifndef V_WILD
                    if (now->anew[k]) before = v_takes(h, now, was, k0, q, 1, &pl, room, work, VC, threads), part = 1;
#endif
                    only = v_learn(h, now, k, l, now->first ? 1 : l->by_pause < frames - t ? l->by_pause : frames - t, threads);
                    if (!only) { if (part) v_no_places(now, k), v_known(h, now, k, &near[k]); break; }
                    v_known(h, now, k, &near[k]);
                }
                if (v_places(now, k) > 1) {
V_SHARE
                    for (int r = 0; r < uh; r++) { VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, r / 2); v_again(&a, q, r & 1, &pl, L[k].next); }
                    v_same_sets(h, now, k);
                }
                v_starts(h, now, was, k0 + q, pl.start[k0 + q]);
            }
            // How often a value is how far off, for each level: first by each way to look at the errors nearby, in large frames for some of the lines, and then for all of them by the best way
            const int each = coded < 1 << 20 ? VO.each1 : VO.each; double bits[V_CARES]; uint8_t ids[V_CARES][128]; int shape[V_CARES], best = 0;
            const int p0 = v_places(now, k0), p1 = planes > 1 ? v_places(now, k0 + 1) : 0, by_place = p0 > 1 || p1 > 1; const size_t counts = (size_t)(p0 + p1) * sizeof *work->by; int move[2 * V_PLACES];
            for (int all = each == 1; all < 2; all++) {
                const int c0 = all && each > 1 ? best : 0, c1 = all && each > 1 ? best + 1 : V_CARES, by = all ? coded < 1 << 20 ? 1 : 2 : each;
                for (int i = 0; i < threads; i++) memset(work[i].hist + c0, 0, (size_t)(c1 - c0) * sizeof *work[i].hist);
                if (by_place && all) for (int i = 0; i < threads; i++) { if (!work[i].by) work[i].by = got(malloc(2 * V_PLACES * sizeof *work[i].by)); memset(work[i].by, 0, counts); }
V_SHARE
                for (int b = 0; b < bands; b++) {
                    VWork *const w = &work[omp_get_thread_num()]; VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, b);
                    for (int q = 0; q < planes; q++) {
                        v_lines(&a, q, &pl, w);
                        for (int j = b % by; j < a.lines && a.y0 + j < a.H; j += by) {
                            const int y = a.y0 + j; const int64_t at = y * pl.st[k0 + q]; const uint8_t *const copy = now->copy + y / a.uh * h->uw;
                            for (int u = 0, u1; u * a.N < a.W; u = u1 + 1) {
                                while (u * a.N < a.W && copy[u]) u++;
                                for (u1 = u; u1 * a.N < a.W && !copy[u1]; ) u1++;
                                const int x0 = u * a.N, x1 = u1 * a.N < a.W ? u1 * a.N : a.W;
                                v_bins(pl.off[k0 + q] + at, w->bin, x0, x1);
                                for (int c = c0; c < c1; c++) {
                                    v_levels(&V_CARE[c], w, j, pl.sum[k0 + q] + at, w->level, x0, x1);
                                    if (by_place && all) {
                                        const int nx = now->nx[k0 + q]; uint32_t (*const g)[V_LEVELS][VH_BINS] = w->by + q * p0 + y % now->ny[k0 + q] * nx;
                                        for (int x = x0; x < x0 + nx; x++) { uint32_t (*const o)[VH_BINS] = g[x % nx]; for (int z = x; z < x1; z += nx) o[w->level[z]][w->bin[z]]++; }
                                    } else for (int x = x0; x < x1; x++) w->hist[c][w->level[x]][w->bin[x]]++;
                                }
                            }
                        }
                    }
                }
                for (int i = 1; i < threads; i++) for (int c = c0; c < c1; c++) for (int j = 0; j < V_LEVELS; j++) for (int b = 0; b < VH_BINS; b++) work[0].hist[c][j][b] += work[i].hist[c][j][b];
                if (by_place && all) {
                    for (int i = 1; i < threads; i++) for (int c = 0; c < p0 + p1; c++) for (int j = 0; j < V_LEVELS; j++) for (int b = 0; b < VH_BINS; b++) work[0].by[c][j][b] += work[i].by[c][j][b];
                    for (int c = 0; c < p0 + p1; c++) { const int q = c >= p0; move[c] = v_places(now, k0 + q) > 1 ? now->place[k0 + q]->move[c - q * p0] : V_FIXED; }
                    bits[best] = v_fit_by((const uint32_t (*)[V_LEVELS][VH_BINS])work[0].by, p0 + p1, (float)by, VC, was ? was->id[k0] : NULL, &shape[best], ids[best], move);
                    for (int c = 0; c < p0 + p1; c++) { const int q = c >= p0; if (v_places(now, k0 + q) > 1) now->place[k0 + q]->move[c - q * p0] = (int8_t)move[c]; }
                    break;
                }
V_SHARE
                for (int c = c0; c < c1; c++) bits[c] = v_fit((const uint32_t (*)[VH_BINS])work[0].hist[c], (float)by, VC, was ? was->id[k0] : NULL, was && c1 - c0 > 1 ? was->shape[k0] : -1, &shape[c], ids[c]);
                if (c1 - c0 > 1) for (int c = 1; c < V_CARES; c++) if (bits[c] < bits[best]) best = c;
                if (all && was && c1 - c0 > 1) bits[best] = v_fit((const uint32_t (*)[VH_BINS])work[0].hist[best], (float)by, VC, was->id[k0], -1, &shape[best], ids[best]);      // the ways were compared by one shape
            }
            about += bits[best] / 8;
            for (int q = 0; q < planes; q++) now->care[k0 + q] = (uint8_t)best, now->shape[k0 + q] = (uint8_t)shape[best], memcpy(now->id[k0 + q], ids[best], 128);
V_SHARE
            for (int b = 0; b < bands; b++) {            // the odds of the samples
                VWork *const w = &work[omp_get_thread_num()]; VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, b);
                for (int q = 0; q < planes; q++) {
                    v_lines(&a, q, &pl, w); double z = 0; const int by = v_places(now, k0 + q) > 1, nx = now->nx[k0 + q]; uint16_t moves[V_AHEAD_OF];
                    for (int j = 0; j < a.lines && a.y0 + j < a.H; j++) {
                        const int y = a.y0 + j; const int64_t at = y * pl.st[k0 + q];
                        const uint8_t *const copy = now->copy + y / a.uh * h->uw;
                        for (int u = 0, u1; u * a.N < a.W; u = u1 + 1) {
                            while (u * a.N < a.W && copy[u]) u++;
                            for (u1 = u; u1 * a.N < a.W && !copy[u1]; ) u1++;
                            v_levels(&V_CARE[best], w, j, pl.sum[k0 + q] + at, w->level, u * a.N, u1 * a.N < a.W ? u1 * a.N : a.W);
                        }
                        if (by) for (int x = 0; x < V_AHEAD_OF; x++) moves[x] = (uint16_t)(VK_NO_MOVE + now->place[k0 + q]->move[y % now->ny[k0 + q] * nx + x % nx]);
                        z += v_symbols(h, &VT.shape[now->shape[k0]], now->id[k0], copy, a.N, a.W, w->level, pl.off[k0 + q] + at, by ? moves : NULL, nx);
                    }
                    if (VO.say)
#pragma omp critical (v_say)
                        part[k0 + q] += z;
                }
            }
        }
        if (beside) {
_Pragma("omp taskwait")
            if (t && done[~t & 1].own) last = took[t - 1] = v_put(out, &done[~t & 1]), v_sum(out, last);
        }
        Coder c; coder_init_enc(&c, units * 4 + 4096);
        if (!was) v_side_new(&side);
        const VSide side_was = side;
        if (!v_allowed(h, now)) out->bad = 1;
        v_side(&c, h, now, was, &side);
        const uint32_t n = (uint32_t)coder_finish(&c); d->n = n; d->head = c.out;
        const double large = n + 1.25 * about + 1000;    // surely more than it takes
        const int alone = !beside || (large > (double)(bytes / 64) && large > 2 * (double)last);        // whether it goes by itself, or another way is tried, depends on what it takes
_Pragma("omp task default(shared) firstprivate(now, pl, coded, d) if (!alone)")
        d->own = v_rans(h, now, &pl, coded, &d->body, &d->size);
        const int64_t before = out->n;
        if (alone) took[t] = v_put(out, d);
        if (SWITCH("FAST_DEBUG") && added && was && !was->first) fprintf(stderr, "frame %d: %d sets more, %d %d %d\n", t, added, now->sets[0], now->sets[1], now->sets[2]);
        uint8_t *p = NULL; int64_t m = 0;
        if (alone && depth != V_AS_FILM && took[t] > bytes / 64 && took[t] > 2 * last) m = v_plain(in + from[t], bytes, took[t] + v_aside(l, bytes), depth, &p);       // a first one, or one that is much unlike the one before
        if (alone) last = took[t];
        if (m) {
            out->n = before; v_out(out, p, m); took[t] = m; given[t] = 1;
            side = side_was;
            v_given_side(h, now);
V_SHARE
            for (int b = 0; b < bands; b++) v_given_band(h, now, b);
        }
        free(p);
        if (alone) v_sum(out, took[t]);
        if (VO.say) { for (int k = 0; k < h->planes; k++) VS[now->first][k] += part[k] / 8; VS[now->first][V_PLANES] += n; }
        if (VO.say > 1) fprintf(stderr, "frame %d: %.0f %.0f %.0f, side %u, sets %d %d %d, care %d %d, shape %d %d%s\n", t, part[0] / 8, part[1] / 8, part[2] / 8, n, now->sets[0], now->sets[1], now->sets[2], now->care[0], now->care[1], now->shape[0], now->shape[1], now->states < 32 ? now->states < 8 ? ", one state" : ", 8 states" : "");
    }
_Pragma("omp taskwait")
    if (done[(frames - 1) & 1].own) took[frames - 1] = v_put(out, &done[(frames - 1) & 1]);
    for (int i = 0; i < 2; i++) v_frame_free(&f[i]), v_pyr_free(&y[i]);
    for (int i = 0; i < threads; i++) v_room_free(&room[i]), free(work[i].mem), free(work[i].by);
    for (int k = 0; k < h->planes; k++) free(L[k].sum), free(L[k].next), free(near[k].w), free(changed[k].near.w), free(changed[k].around[0].w), free(changed[k].around[1].w);
    for (int i = 0; i <= beside; i++) v_plans_free(h, &odds[i]);
    free(f); free(L); free(work); free(room); free(cov.q); free(cov.by);
}
// A whole video. Groups of frames are packed side by side as far as the memory for it isn't much more than that for the frames themselves: threads that share a frame often wait for each other
static int64_t v_holds_packing(const VShape *h) {        // about
    int64_t n = 0;
    for (int k = 0; k < h->planes; k++) n += (int64_t)h->p[k].st * h->p[k].H;
    return 2 * (v_frame_size(h) + v_placed(h)) + n * 17 + (int64_t)h->uw * h->uh * (V_COVS * 4 + 4 + h->planes * (int)sizeof(VNext)) + (4 << 20);
}
static int64_t v_encode(const uint8_t *in, const int64_t *from, const VShape *h, const VLayout *l, int64_t bytes, int frames, int group, VOut *out, int64_t *at, uint8_t *given, int depth, int threads) {
    v_ready();
    float (*const VC)[VH_BINS] = got(malloc(VD_ALL * sizeof *VC)); v_costs(VC);
    const int groups = (frames + group - 1) / group, levels = omp_get_max_active_levels();
    const int64_t fit = 1 + (from[frames - 1] - from[0]) / v_holds_packing(h);
    const int most = threads < groups ? threads : groups, side = fit < most ? (int)fit : most;
    // those that share a frame wait for each other often, and more of them take longer: 16 only reached half the speed of 8, and with small frames less than 4 did
    const int parts = (h->uw * h->uh + V_SHARED - 1) / V_SHARED, team = parts < V_TEAM ? parts : V_TEAM;
    if (threads > team * side) threads = team * side;
    VOut *const part = got(calloc((size_t)groups, sizeof *part)); int64_t sum = 0;
    for (int g = 0; g < groups; g++) part[g].most = out->most, part[g].sum = &sum;
    // the threads that share the frames are one level, and those that pack the streams of bytes another. But within its trials none start more: starting them took 13 times as long as the work
    const int deep = omp_get_active_level() + (threads > 1) + 1;
    if (levels < deep) omp_set_max_active_levels(deep);
    int next = 0;
#pragma omp parallel num_threads(threads)
#pragma omp single
    for (int i = 0; i < side; i++)
#pragma omp task default(shared) if (side > 1)
        for (int g; (g = __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED)) < groups; ) {
            const int a = g * group, m = frames - a < group ? frames - a : group;
            v_encode_group(in, from + a, h, l, bytes, m, (const float (*)[VH_BINS])VC, &part[g], at + a + 1, given + a, depth, threads);
        }
    omp_set_max_active_levels(levels);
    at[0] = out->n;
    for (int t = 1; t <= frames; t++) at[t] += at[t - 1];
    for (int g = 0; g < groups; g++) { if (part[g].n) v_out(out, part[g].p, part[g].n); free(part[g].p); out->bad |= part[g].bad; }
    free(part); free(VC);
    return out->n;
}
#pragma GCC pop_options
#ifdef __clang__
#pragma clang fp contract(off) reassociate(off)
#endif
