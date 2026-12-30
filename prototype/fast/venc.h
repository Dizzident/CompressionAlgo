// The packer for vid.h. Nothing in here has to be the same on another machine, but it gives the same bytes for any number of threads.
#pragma once
#include "vid.h"
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=fast")

static struct { int sets, its, re, lam, idle, go; double gain, keep, life, more, ridge, smooth, new_bits, on_bits, time_bits; double floor; int look, again, say, each, each1, part, few, fewer; } VO = {.few = V_FEW, .fewer = V_FEWER, .each = 4, .each1 = 4, .part = 2048, .sets = 40, .its = 4, .re = 3, .lam = 4, .idle = 4, .go = 3, .gain = 0.5, .smooth = 6, .keep = 0.4, .life = 2, .more = 2, .ridge = 1e-5, .floor = 0.2, .look = 768, .again = 32, .new_bits = 7, .on_bits = 1.5, .time_bits = 0.001};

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
// or the one it had in the frame before, unless its own is so much better. Some rows at a time, which know the vectors above them as they were before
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
    const VPlane *const p = &h->p[0]; const int uw = h->uw, uh = h->uh, ff = h->ff; const double least = (double)(1 << ff << (h->bits - 8)) * 0.5;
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
    const int lam = VO.lam << (h->bits - 8); int64_t all = 0;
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
static inline __attribute__((always_inline)) VI v_lines_of(const int16_t *l, int st, int v, const int N) { int16_t o[V_SHORTS]; for (int i = 0; i < V_SHORTS; i++) o[i] = l[(v * V_SHORTS + i) / N * st + (v * V_SHORTS + i) % N]; return v_iload(o); }
static inline __attribute__((always_inline)) VFs v_root(VFs v) { for (int i = 0; i < V_FLOATS; i++) v[i] = sqrtf(v[i]); return v; }
static inline __attribute__((always_inline)) VFs v_from16(const uint16_t *p) { VFs v; for (int i = 0; i < V_FLOATS; i++) v[i] = p[i]; return v; }
static inline __attribute__((always_inline)) void v_to16(int16_t *p, VFs v) { for (int i = 0; i < V_FLOATS; i++) p[i] = (int16_t)lrintf(v[i] > 32767 ? 32767 : v[i]); }
#endif
static inline __attribute__((always_inline)) VFs v_fs(const float *p) { VFs v; memcpy(&v, p, sizeof v); return v; }
// Sums of two next to each other, and of four, of two vectors in turn
#if defined(__AVX512F__)
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 16, 2, 18, 4, 20, 6, 22, 8, 24, 10, 26, 12, 28, 14, 30}) + __builtin_shuffle(a, b, (VIs){1, 17, 3, 19, 5, 21, 7, 23, 9, 25, 11, 27, 13, 29, 15, 31}); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 1, 16, 17, 4, 5, 20, 21, 8, 9, 24, 25, 12, 13, 28, 29}) + __builtin_shuffle(a, b, (VIs){2, 3, 18, 19, 6, 7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31}); }
#elif defined(__AVX__)
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 8, 2, 10, 4, 12, 6, 14}) + __builtin_shuffle(a, b, (VIs){1, 9, 3, 11, 5, 13, 7, 15}); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 1, 8, 9, 4, 5, 12, 13}) + __builtin_shuffle(a, b, (VIs){2, 3, 10, 11, 6, 7, 14, 15}); }
#else
static inline __attribute__((always_inline)) VFs v_both(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 4, 2, 6}) + __builtin_shuffle(a, b, (VIs){1, 5, 3, 7}); }
static inline __attribute__((always_inline)) VFs v_four(VFs a, VFs b) { return __builtin_shuffle(a, b, (VIs){0, 1, 4, 5}) + __builtin_shuffle(a, b, (VIs){2, 3, 6, 7}); }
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
static inline __attribute__((always_inline)) void v_quads_(const int16_t *restrict q, float by, const VQuads *restrict t, int K, const int from, const int n, VFs *restrict out) {
    VFs s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
    for (int i = 0; i < K; i++) {
        VI a0, a1 = V_INONE, a2 = V_INONE, a3 = V_INONE, b0 = V_INONE, b1 = V_INONE, b2 = V_INONE, b3 = V_INONE; const VI x = V_ITWO(q), *const o = t->first[i] + from; int h = 2; const int m = K + 1 - i;
        a0 = V_PAIRS(x, o[0]); if (n > 1) a1 = V_PAIRS(x, o[1]); if (n > 2) a2 = V_PAIRS(x, o[2]); if (n > 3) a3 = V_PAIRS(x, o[3]);
        for (const VI (*p)[V_WAYS] = (const VI (*)[V_WAYS])(t->pair[i + 2] + from); h < m; h += 4, p += 4) {
            const VI y = V_ITWO(q + h);
            b0 = V_IADD(b0, y, p[0][0]); if (n > 1) b1 = V_IADD(b1, y, p[0][1]); if (n > 2) b2 = V_IADD(b2, y, p[0][2]); if (n > 3) b3 = V_IADD(b3, y, p[0][3]);
            if (h + 2 >= m) break;
            const VI z = V_ITWO(q + h + 2);
            a0 = V_IADD(a0, z, p[2][0]); if (n > 1) a1 = V_IADD(a1, z, p[2][1]); if (n > 2) a2 = V_IADD(a2, z, p[2][2]); if (n > 3) a3 = V_IADD(a3, z, p[2][3]);
        }
        const VFs *const w = t->w[i] + from;
        s0 += w[0] * V_IFLOAT(V_IPLUS(a0, b0)); if (n > 1) s1 += w[1] * V_IFLOAT(V_IPLUS(a1, b1)); if (n > 2) s2 += w[2] * V_IFLOAT(V_IPLUS(a2, b2)); if (n > 3) s3 += w[3] * V_IFLOAT(V_IPLUS(a3, b3));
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
            VI a0 = none, a1 = none, a2 = none, a3 = none, b0 = none, b1 = none, b2 = none, b3 = none;
            for (int n = 0; n < N; n += V_SHORTS) {
                const VI u = V_ILOAD(y0 + n), v = V_ILOAD(y1 + n), z0 = V_ILOAD(y[h] + n), z1 = V_ILOAD(y[h + 1] + n), z2 = V_ILOAD(y[h + 2] + n), z3 = V_ILOAD(y[h + 3] + n);
                a0 = V_IADD(a0, z0, u); a1 = V_IADD(a1, z1, u); a2 = V_IADD(a2, z2, u); a3 = V_IADD(a3, z3, u); b0 = V_IADD(b0, z0, v); b1 = V_IADD(b1, z1, v); b2 = V_IADD(b2, z2, v); b3 = V_IADD(b3, z3, v);
            }
            v_down(v_four(v_both(V_IFLOAT(a0), V_IFLOAT(a1)), v_both(V_IFLOAT(a2), V_IFLOAT(a3))), v_four(v_both(V_IFLOAT(b0), V_IFLOAT(b1)), v_both(V_IFLOAT(b2), V_IFLOAT(b3))), sum[0] + h, sum[1] + h);
        }
        for (int q = 0; q < 2 && i + q <= K; q++) {
            float *const l = c + v_at(i + q, i + q, K); const float *const s = sum[q] + i + q; const int n = K + 1 - i - q;
            for (int h = 0; h < n; h += V_FLOATS) memcpy(l + h, s + h, V_FLOATS * 4);
            if (s[0] > large) large = s[0];
        }
    }
    const int len = (K + 1) * (K + 2) / 2; for (int i = len; i < ((len + 31) & ~31); i++) c[i] = 0;
    const float each = large > 0 ? 32767 / large : 0;    // no product is larger than those of an input with itself
    for (int i = 0; i < len; i += 32) v_short_by(c + i, each, to + i);
    *by = large / 32767;
    if (*by <= V_ROUGH) return;
    for (int i = 0; i < len; i++) to[rest + i] = (int16_t)lrintf((c[i] * each - (float)to[i]) * 32768);
    for (int i = len; i < ((len + 31) & ~31); i++) to[rest + i] = 0;
    *by = -*by;
}
static void v_sums(int16_t *restrict to, int64_t rest, float *by, const int16_t (*restrict Z)[V_UNIT * V_UNIT], const int16_t *restrict root, int K, int N) {
    if (N == 256) v_sums_(to, rest, by, Z, root, K, 256); else if (N == 128) v_sums_(to, rest, by, Z, root, K, 128); else v_sums_(to, rest, by, Z, root, K, 64);
}
#pragma GCC pop_options
// The inputs of a unit, less that of the base, times 1 << (15 - bits), so that the largest difference just fits into 16 bits; the last is the value itself. What is outside of the picture is 0
static inline __attribute__((always_inline)) void v_gather_(VBandOf *a, int q, int row, int u, const uint8_t *at, int K, int16_t (*restrict Z)[V_UNIT * V_UNIT], const int N, const int uh) {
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
    cut:
        if (w < N || lines < uh) for (int j = 0; j < uh; j++) for (int x = j < lines ? w : 0; x < N; x++) z[j * N + x] = 0;
    }
}
// -> how many samples it has with those outside of the picture, which are 0
static int v_gather(VBandOf *a, int q, int row, int u, const uint8_t *at, int K, int16_t (*Z)[V_UNIT * V_UNIT]) {
    if (a->N == 16) { if (a->uh == 16) v_gather_(a, q, row, u, at, K, Z, 16, 16); else v_gather_(a, q, row, u, at, K, Z, 16, 8); } else if (a->uh == 16) v_gather_(a, q, row, u, at, K, Z, 8, 16); else v_gather_(a, q, row, u, at, K, Z, 8, 8);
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
    const float step = 1.0f / (float)(1 << (up - 8)), c5 = 0.45f / 14 * step, c3 = 0.4f / 14 * step, c1 = -0.85f / 14 * step, add = (float)VO.floor, one = 1 << 13; float s = 0;      // all as if values had 8 bits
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
// before, or -1, which are said in fewer bits. Those to the left and above may be gone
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
static inline __attribute__((always_inline)) int v_least(const VFs *restrict cost, const VFs *restrict says, float gain, int sets, int l, int u, int t, float *loss) {
    VFs a = (VFs){0} + 1e30f, a2 = a; VIs at = {0}, mine; const VFs none = {0}, one = none + 1, more = none + 2.5f; const VIs l_ = (VIs){0} + (l < sets ? l : -1), u_ = (VIs){0} + (u < sets ? u : -1), t_ = (VIs){0} + t; const int n = (sets + V_FLOATS - 1) / V_FLOATS;
    memcpy(&mine, V_COUNT, sizeof mine);
    for (int i = 0; i < n; i++, mine += V_FLOATS) {
        const VIs is = cost[i] > none; const VFs say = (VFs)V_ELSE((mine == l_) | (mine == u_), one, V_ELSE(mine == t_, more, says[i])), z = gain * (VFs)((VIs)cost[i] & is) + say;
        const VIs less = z < a; const VFs other = (VFs)V_ELSE(less, a, z); const VIs next = other < a2;
        a = (VFs)V_ELSE(less, z, a); at = V_ELSE(less, mine, at); a2 = (VFs)V_ELSE(next, other, a2);
    }
    const float m1 = v_minf(a); const VIs same = a == none + m1; const int best = v_mini(V_ELSE(same, at, (VIs){0} + 0x7fffffff));
    *loss = v_minf((VFs)V_ELSE(at == (VIs){0} + best, a2, a)) - m1; return best;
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
enum { V_HEAVY = 12 };                                   // the weights of a set without their signs add up to less than this, so that errors stay small and each fits what v_side() takes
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
            const int N = v_gather(&a, q, y, x, at, K, Z);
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
    if (had) {                                           // new sets have to pay for all weights that are sent again
        const double now = v_without(kind + V_KINDS, real, seen, at, K, &old, had, price) + (__builtin_popcountll(had) - 1) * price;
        if (VO.say > 1) fprintf(stderr, "plane %d: %.5f bits a sample with the inputs as they are, %.5f with others, and %.5f to say so\n", k, now, lost + taken * price, sets * taken * VO.new_bits / all);
        if (now < lost + taken * price + sets * taken * VO.new_bits / all) use = had;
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
static void v_solves(const float (*c)[V_COV], int n, int K, double (*w)[V_IN], uint8_t *ok) {
    const int len = (K + 1) * (K + 2) / 2 - 1; VDs A[V_COV], x[V_PICK], by[V_PICK], tr = {0}; VLs bad = {0};
    for (int e = 0; e < len; e++) { VDs v; for (int l = 0; l < V_BY; l++) v[l] = c[l < n ? l : 0][e]; A[e] = v; }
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
    for (int l = 0; l < n; l++) { ok[l] = !bad[l]; for (int i = 0; i < K; i++) w[l][i] = x[i][l]; }
}
typedef struct { float w[V_SETS][V_IN], (*sum)[V_COV]; int idle[V_SETS], pause, left, due, calm; int seen; } VLearn;       // the packer's own notes of a plane: weights without the base; sums of the frames before; for how many of them nobody took a set; how many go by between tries of new ones, and until the next
// Sets go on from frame to frame. New ones may join them, which have to save more than they cost. That is tried again and again, as long as some do; more: now in any case. Returns how many did
static int v_sets(const VShape *h, VFrame *f, const VFrame *r, int k, int more, VLearn *L, VRoom *rooms, const VCov *cov, int frames, int threads) {
    const int q = h->two && k == 2, base = v_base(f->first), must_new = f->first || !r || r->first; const uint64_t had = must_new ? 0 : r->use[k];       // q: the second one of its band
    int live = 0; for (int b = 0; b < h->uw * h->uh; b++) live += !f->copy[b];
    const int burst = live > 2 * L->seen;                // much more of the picture moves than when they were chosen
    if (must_new || more || burst || L->due <= 0) {
        int enough; f->use[k] = v_choose(h, f, r, k, burst ? 1 : frames, had, &enough, rooms, threads); L->seen = live;
        L->calm = must_new || more || f->use[k] != had ? 0 : L->calm + 1; L->due = !enough ? 0 : VO.again << (L->calm < 2 ? L->calm : 2);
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
    if (fresh) {                                         // a first guess: one set for some of the units
        float *all = got(calloc(V_COV, sizeof *all)); const int each = units / 400 + 1, rows = h->uh;
        float (*part)[V_COV] = got(calloc((size_t)rows, sizeof *part));
V_SHARE
        for (int y = 0; y < rows; y++) {
            int16_t Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT], c[2 * V_COVS]; float each1; int wd, hh;
            VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
            for (int i = 0; i < V_UNIT * V_UNIT; i++) root[i] = 1 << 13;
            for (int x = y * 7 % each; x < h->uw; x += each) { if (f->copy[y * h->uw + x] || v_inside(&a, y, x, &wd, &hh) <= 0 || wd <= 0) continue; const int N = v_gather(&a, q, y, x, at, K, Z); v_sums(c, V_COVS, &each1, (const int16_t (*)[V_UNIT * V_UNIT])Z, root, K, N); v_cov_add(part[y], c, each1, V_COVS, len); }
        }
        for (int y = 0; y < rows; y++) for (int i = 0; i < len; i++) all[i] += part[y][i];
        double w[V_IN], sum = 0;
        if (v_solve(all, K, w)) for (int i = 0; i < K; i++) sum += fabs(w[i]); else sum = V_HEAVY;
        if (sum < V_HEAVY) for (int i = 0; i < K; i++) guess[i] = (float)w[i];
        free(all); free(part);
    }
    float *const busy = got(calloc((size_t)units, sizeof *busy));
V_SHARE
    for (int y = 0; y < h->uh; y++) {
        int16_t Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), root[V_UNIT * V_UNIT];
        VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
        for (int x = 0; x < h->uw; x++) {
            const int b = y * h->uw + x;
            if (f->copy[b]) continue;
            int wd, hh; const int inside = v_inside(&a, y, x, &wd, &hh);
            if (wd <= 0 || hh <= 0) { cov->by[b] = 0; memset(cov->q + (size_t)b * V_COVS, 0, V_COVS * sizeof *cov->q); continue; }        // the picture ends before it in this plane
            const int N = v_gather(&a, q, y, x, at, K, Z);
            busy[b] = (float)inside / v_care((const int16_t (*)[V_UNIT * V_UNIT])Z, fresh ? guess : was[r->set[k][b]], K, &a, wd, hh, root);
            v_sums(cov->q + (size_t)b * V_COVS, cov->rest, &cov->by[b], (const int16_t (*)[V_UNIT * V_UNIT])Z, root, K, N);
        }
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
    while (part < 8 && live / part > VO.part) part *= 2;
    uint8_t *const when = got(malloc((size_t)units)); for (int y = 0; y < h->uh; y++) for (int x = 0; x < h->uw; x++) when[y * h->uw + x] = (uint8_t)(x + 3 * y);
    int known = 0, asked = 0; const int some = V_ROWS * h->uw; int *const start = got(malloc((size_t)(units / some + 1) * sizeof *start)); VFs (*costs)[V_WAYS] = NULL; VQuads *const W = got(aligned_alloc(64, sizeof *W));       // known: `costs` holds what each set costs in this turn, for each unit that is asked
    for (int it = !more; it < turns; it++) {
        const int by = it < turns - 1 ? part : 1;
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
                set[b] = (uint8_t)v_least(cost, said, gain, sets, l, u, t, &loss[b]);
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
            v_solves((const float (*)[V_COV])with, some, K, w, ok);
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
    f->sets[k] = sets;
    for (int b = 0; b < units; b++) if (f->copy[b]) set[b] = b % h->uw ? set[b - 1] : b >= h->uw ? set[b - h->uw] : 0;     // as the decoder will have it
    free(costs); free(W); free(start); free(when); free(now); free(old); free(mine); free(unit); free(loss); free(busy); free(was);
    int joined = 0; for (int j = 0; j < sets; j++) joined += new[j];
    if (tried) L->left = L->pause = fresh || joined > 1 ? 0 : joined ? L->pause : L->pause < 4 ? 2 * L->pause + 1 : 7;
    return joined;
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
typedef struct { int32_t *off[V_PLANES]; uint16_t *sum[V_PLANES], *start[V_PLANES]; int64_t st[V_PLANES]; int32_t *mem[V_PLANES]; } VPlans;
typedef struct { uint16_t *a, *r; uint8_t *bin, *level; uint32_t (*hist)[V_LEVELS][VH_BINS]; int64_t st; void *mem; } VWork;       // room of one thread: errors and running sums of a band and the two lines above it; classes of samples of a line; counts for each way to look at the errors nearby
static void v_plans_new(const VShape *h, VPlans *pl) {
    for (int k = 0; k < h->planes; k++) {
        const VPlane *const p = &h->p[k]; pl->st[k] = (p->W + 2 * VE_PAD + 15) & ~15;
        const size_t n = (size_t)pl->st[k] * (size_t)p->H;
        pl->mem[k] = got(aligned_alloc(64, (n * 4 + 63) & ~(size_t)63)); memset(pl->mem[k], 0, n * 4); pl->off[k] = pl->mem[k] + VE_PAD;
        pl->sum[k] = got(calloc(n, 2)); pl->start[k] = got(malloc((size_t)p->H * 2));
    }
}
static void v_plans_free(const VShape *h, VPlans *pl) { for (int k = 0; k < h->planes; k++) free(pl->mem[k]), free(pl->sum[k]), free(pl->start[k]); }
static void v_work_new(const VShape *h, VWork *w) {
    w->st = (h->p[0].W + 64 + 31) & ~31; const size_t lines = (size_t)w->st * (V_BAND + 2) * 2, one = (size_t)w->st;
    const size_t all = (2 * lines + 2 * one + sizeof *w->hist * V_CARES + 63) & ~(size_t)63; char *const m = w->mem = got(aligned_alloc(64, all)); memset(m, 0, all);        // vectors also read what lies right of the picture, and it is thrown away
    w->hist = (void *)m; w->a = (uint16_t *)(m + sizeof *w->hist * V_CARES) + 2 * w->st + 32; w->r = w->a + w->st * (V_BAND + 2); w->bin = (uint8_t *)(m + sizeof *w->hist * V_CARES + 2 * lines); w->level = w->bin + one;
}
#if VK_WIDE || VK_TWICE
// Samples nearby two by two: the line they are in, and from where on in it; what is the other one (0: the next, 1: the sample three lines above, 2: the one before it in the line above that); then which weights
static const int8_t V_BY_TWO[8][5] = {{0, -3, 0, 2, 1}, {0, -1, 1, 0, 13}, {1, -3, 0, 14, 7}, {1, -1, 0, 4, 3}, {1, 1, 0, 5, 8}, {1, 3, 2, 15, 12}, {2, -2, 0, 11, 9}, {2, 0, 0, 6, 10}};
static uint32_t v_by_two(const int16_t *w, int i, int c) {     // for a line with c others above it in the band
    const int8_t *const at = V_BY_TWO[i]; const int lo = at[0], hi = at[2] == 1 ? 3 : at[2] == 2 ? 2 : lo;
    return (lo <= c ? (uint16_t)w[at[3]] : 0) | (uint32_t)(hi <= c ? (uint16_t)w[at[4]] : 0) << 16;
}
#endif
#if VK_WIDE || VK_TWICE
// The other samples nearby that a plane takes, two by two: each with the one after it in its line, if that is taken too
typedef struct { int n; int8_t x[V_NEAR], up[V_NEAR], at[V_NEAR][2]; } VAlso;       // where the first of the two is; which weights
static void v_also(uint64_t use, VAlso *o) {
    o->n = 0;
    for (int up = 0; up < 4; up++) for (int x = -V_FAR; x < 5; x++) {
        int i = 16; while (i < V_NEAR && !(use >> i & 1 && VN[i][0] == x && VN[i][1] == -up)) i++;
        const int n = o->n; if (i == V_NEAR) continue;
        if (n && o->up[n - 1] == up && o->x[n - 1] == x - 1 && o->at[n - 1][1] < 0) { o->at[n - 1][1] = (int8_t)i; continue; }
        o->x[n] = (int8_t)x; o->up[n] = (int8_t)up; o->at[n][0] = (int8_t)i; o->at[n][1] = -1; o->n++;
    }
}
static inline int v_also_by(const int16_t *w, const VAlso *o, int i) { return (int)((uint16_t)w[o->at[i][0]] | (uint32_t)(o->at[i][1] < 0 ? 0 : (uint16_t)w[o->at[i][1]]) << 16); }
#endif
#if VK_TWICE
// The rest of the predictions of a unit, and what they are off by. eu: errors of the plane that shares the band
static inline __attribute__((always_inline)) void v_errors_twice(const int16_t *w, const VAlso *also, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int wa, int16_t *e, int64_t es, int from, int lines, int ff, int top, const int N) {
    const __m256i most = _mm256_set1_epi32(top), zero = _mm256_setzero_si256(), half = _mm256_set1_epi32(1 << (8 - ff) >> 1), round = _mm256_set1_epi32(1 << ff >> 1), w_a = _mm256_set1_epi32((uint16_t)wa), shift = _mm256_set1_epi32(128); const __m128i down = _mm_cvtsi32_si128(8 - ff), up = _mm_cvtsi32_si128(ff);
    __m256i W[4][8], A[V_NEAR]; for (int c = 0; c < 4; c++) for (int i = 0; i < 8; i++) W[c][i] = _mm256_set1_epi32((int)v_by_two(w, i, c));
    for (int i = 0; i < also->n; i++) A[i] = _mm256_set1_epi32(v_also_by(w, also, i));
    for (int j = 0; j < lines; j++, s += ss, base += st, e += es) {
        const int c = from + j < 3 ? from + j : 3; const __m256i *const g = W[c]; const uint16_t *const s1 = c > 0 ? s - ss : s, *const s2 = c > 1 ? s - 2 * ss : s, *const s3 = c > 2 ? s - 3 * ss : s; const uint16_t *const row[4] = {s, s1, s2, s3};
        #define V_REST(t) _mm256_min_epi32(_mm256_max_epi32(t, zero), most)
        if (N == 16) {                                   // 0 to 3 and 8 to 11 first, then the others
            const __m256i b0 = V2_LOAD(base), b1 = V2_LOAD(base + 8); __m256i t0 = _mm256_permute2x128_si256(b0, b1, 0x20), t1 = _mm256_permute2x128_si256(b0, b1, 0x31);
            #pragma GCC unroll 8
            for (int i = 0; i < 8; i++) {
                const uint16_t *const p = row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]; const __m256i x = V2_LOAD(p), y = V2_LOAD(!V_BY_TWO[i][2] ? p + 1 : V_BY_TWO[i][2] == 1 ? s3 : s2 + 2);
                V_ADD(t0, _mm256_unpacklo_epi16(x, y), g[i]) V_ADD(t1, _mm256_unpackhi_epi16(x, y), g[i])
            }
            for (int i = 0; i < also->n; i++) if (also->up[i] <= c) { const uint16_t *const p = row[also->up[i]] + also->x[i]; const __m256i x = V2_LOAD(p), y = V2_LOAD(p + 1); V_ADD(t0, _mm256_unpacklo_epi16(x, y), A[i]) V_ADD(t1, _mm256_unpackhi_epi16(x, y), A[i]) }
            if (eu) { const __m256i x = V2_LOAD(eu + j * es); t0 = _mm256_add_epi32(t0, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(x, zero), w_a)), up)); t1 = _mm256_add_epi32(t1, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpackhi_epi16(x, zero), w_a)), up)); }
            t0 = V_REST(t0); t1 = V_REST(t1);
            const __m256i v = V2_LOAD(s), v0 = _mm256_unpacklo_epi16(v, zero), v1 = _mm256_unpackhi_epi16(v, zero);
            V2_STORE(e, _mm256_add_epi16(_mm256_sll_epi16(v, up), _mm256_packs_epi32(_mm256_sra_epi32(_mm256_sub_epi32(half, t0), down), _mm256_sra_epi32(_mm256_sub_epi32(half, t1), down))));
            const __m256i o0 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_slli_epi32(v0, 8), t0), shift), o1 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_slli_epi32(v1, 8), t1), shift);
            V2_STORE(base, _mm256_permute2x128_si256(o0, o1, 0x20)); V2_STORE(base + 8, _mm256_permute2x128_si256(o0, o1, 0x31));
        } else {
            __m256i t = V2_LOAD(base);
            #pragma GCC unroll 8
            for (int i = 0; i < 8; i++) { const uint16_t *const p = row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]; const __m128i x = V_SMALL(p), y = V_SMALL(!V_BY_TWO[i][2] ? p + 1 : V_BY_TWO[i][2] == 1 ? s3 : s2 + 2); V_ADD(t, V_TWO(x, y), g[i]) }
            for (int i = 0; i < also->n; i++) if (also->up[i] <= c) { const uint16_t *const p = row[also->up[i]] + also->x[i]; V_ADD(t, V_TWO(V_SMALL(p), V_SMALL(p + 1)), A[i]) }
            if (eu) t = _mm256_add_epi32(t, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_cvtepu16_epi32(V_SMALL(eu + j * es)), w_a)), up));
            t = V_REST(t);
            const __m256i v = _mm256_cvtepu16_epi32(V_SMALL(s)), d = _mm256_sra_epi32(_mm256_sub_epi32(half, t), down);
            _mm_storeu_si128((__m128i *)e, _mm_add_epi16(_mm_sll_epi16(V_SMALL(s), up), _mm_packs_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1)))); V2_STORE(base, _mm256_sub_epi32(_mm256_sub_epi32(_mm256_slli_epi32(v, 8), t), shift));
        }
    }
}
#endif
#if VK_WIDE
// The rest of the predictions of a unit, and what they are off by. eu: errors of the plane that shares the band
static inline __attribute__((always_inline)) void v_errors_wide(const int16_t *w, const VAlso *also, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int wa, int16_t *e, int64_t es, int from, int lines, int ff, int top, const int N) {
    #define V_I2(i) (uint16_t)(i), (uint16_t)((i) + 1)
    static const uint16_t P0[32] __attribute__((aligned(64))) = {V_I2(0), V_I2(1), V_I2(2), V_I2(3), V_I2(4), V_I2(5), V_I2(6), V_I2(7), V_I2(8), V_I2(9), V_I2(10), V_I2(11), V_I2(12), V_I2(13), V_I2(14), V_I2(15)};
    const __m512i two = _mm512_load_si512(P0), most = _mm512_set1_epi32(top), zero = _mm512_setzero_si512(), half = _mm512_set1_epi32(1 << (8 - ff) >> 1), round = _mm512_set1_epi32(1 << ff >> 1), w_a = _mm512_set1_epi32((uint16_t)wa), shift = _mm512_set1_epi32(128); const __m128i down = _mm_cvtsi32_si128(8 - ff), up = _mm_cvtsi32_si128(ff);
    __m512i W[4][8], A[V_NEAR];                          // W: for lines with so many others above them in the band
    for (int c = 0; c < 4; c++) for (int i = 0; i < 8; i++) W[c][i] = _mm512_set1_epi32((int)v_by_two(w, i, c));
    for (int i = 0; i < also->n; i++) A[i] = _mm512_set1_epi32(v_also_by(w, also, i));
    for (int j = 0; j < lines; j++, s += ss, base += st, e += es) {
        const int c = from + j < 3 ? from + j : 3; const __m512i *const g = W[c]; const uint16_t *const s1 = c > 0 ? s - ss : s, *const s2 = c > 1 ? s - 2 * ss : s, *const s3 = c > 2 ? s - 3 * ss : s; const uint16_t *const row[4] = {s, s1, s2, s3};
        __m512i t = _mm512_loadu_si512(base);
        for (int i = 0; i < 8; i++) {
            __m512i v;
            if (!V_BY_TWO[i][2]) v = _mm512_permutexvar_epi16(two, _mm512_loadu_si512(row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]));
            else v = _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]))), _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(V_BY_TWO[i][2] == 1 ? s3 : s2 + 2))), 16));
            t = _mm512_dpwssd_epi32(t, v, g[i]);
        }
        for (int i = 0; i < also->n; i++) if (also->up[i] <= c) t = _mm512_dpwssd_epi32(t, _mm512_permutexvar_epi16(two, _mm512_loadu_si512(row[also->up[i]] + also->x[i])), A[i]);
        if (eu) t = _mm512_add_epi32(t, _mm512_sra_epi32(_mm512_dpwssd_epi32(round, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(eu + j * es))), w_a), up));
        t = _mm512_min_epi32(_mm512_max_epi32(t, zero), most);
        const __m512i v = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)s)), d = _mm512_add_epi32(_mm512_sll_epi32(v, up), _mm512_sra_epi32(_mm512_sub_epi32(half, t), down)), o = _mm512_sub_epi32(_mm512_sub_epi32(_mm512_slli_epi32(v, 8), t), shift);
        if (N == 16) _mm256_storeu_si256((__m256i *)e, _mm512_cvtepi32_epi16(d)), _mm512_storeu_si512(base, o); else _mm_storeu_si128((__m128i *)e, _mm256_cvtepi32_epi16(_mm512_castsi512_si256(d))), _mm256_storeu_si256((__m256i *)base, _mm512_castsi512_si256(o));
    }
}
#endif
// Predictions of a row of units, and errors. All samples are there, so that these don't wait for each other, but the ones that are left of the picture stand for the first of the line above
static void v_errors(VBandOf *a, int q, int i, VPlans *pl) {
    const VShape *const h = a->h; VFrame *const f = a->f; const int k = a->k + q, row = a->row + i, N = a->N, ff = h->ff, down = 8 - ff, half = 1 << down >> 1, round = 1 << ff >> 1, most = ((1 << h->bits) - 1) << 8, from = i * a->uh;
    const VPlane *const p = &h->p[k]; const uint8_t *const copy = f->copy + row * h->uw; const int64_t st = pl->st[k];
    const int lines = a->uh < p->H - a->y0 - from ? a->uh : p->H - a->y0 - from;
    if (lines <= 0) return;
    uint16_t *const S = f->s[k] + (int64_t)(a->y0 + from) * p->st; int16_t *const E = f->e[k] + (int64_t)(a->y0 + from) * p->st;
    // The first units, with three lines above them and what stands for the samples left of the picture: that three samples on in the line above, and again if that is left of it too. Above the band
    // the first sample of a line goes on
    enum { V_EDGE = 16 }; uint16_t edge[V_UNIT + 3][V_EDGE + 64];
    for (int j = -3; j < lines; j++) {
        #define V_ROW_IN(in) ((in) < 0 ? a->up[q][-1 - (in)] : f->s[k] + (int64_t)(a->y0 + (in)) * p->st)
        memcpy(edge[j + 3] + V_EDGE, V_ROW_IN(from + j), 56 * 2);
        for (int x = 1; x <= V_FAR; x++) { int y = from + j, z = -x; while (z < 0 && y >= 0) z += 3, y--; edge[j + 3][V_EDGE - x] = V_ROW_IN(y)[z]; }
    }
#if VK_WIDE || VK_TWICE
    VAlso also; v_also(f->use[k], &also);
#endif
    for (int u = 0; u < h->uw; u++) {
        const int x0 = u * N, wd = x0 + N < p->W ? N : p->W - x0;
        if (copy[u]) { for (int j = 0; j < lines; j++) memset(E + (int64_t)j * p->st + x0, 0, (size_t)wd * 2); continue; }
        int32_t *const base = pl->off[k] + (int64_t)(a->y0 + from) * st + x0; uint16_t *const sum = pl->sum[k] + (int64_t)(a->y0 + from) * st + x0;
        v_unit(a, q, row, u, base, sum, st);
        const int16_t *const w = f->w[k][f->set[k][row * h->uw + u]]; const uint16_t *const s0 = x0 < V_FAR ? edge[3] + V_EDGE + x0 : S + x0; const int64_t ss = x0 < V_FAR ? (int64_t)(edge[1] - edge[0]) : p->st;
#if VK_WIDE || VK_TWICE
        const int wa = q ? w[VI_ACROSS + 1] : 0;
        if (N == 16) V_WIDE(v_errors)(w, &also, s0, ss, base, st, q ? f->e[1] + (int64_t)(a->y0 + from) * p->st + x0 : NULL, wa, E + x0, p->st, from, lines, ff, most, 16);
        else V_WIDE(v_errors)(w, &also, s0, ss, base, st, q ? f->e[1] + (int64_t)(a->y0 + from) * p->st + x0 : NULL, wa, E + x0, p->st, from, lines, ff, most, 8);
        continue;
#endif
        for (int j = 0; j < lines; j++) {
            int32_t *restrict o = base + j * st; const uint16_t *restrict s = s0 + j * ss; int16_t *restrict e = E + (int64_t)j * p->st + x0; int32_t t[V_UNIT];
            for (int x = 0; x < N; x++) t[x] = o[x];
            for (int z = 0; z < V_NEAR; z++) if (w[z] && (!VN[z][1] || VN[z][1] + from + j >= 0)) { const uint16_t *restrict c = s + VN[z][1] * ss + VN[z][0]; const int v = w[z]; if (N == 16) for (int x = 0; x < 16; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); else for (int x = 0; x < 8; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); }
            if (q) { const int wa = w[VI_ACROSS + 1]; const int16_t *const eu = f->e[1] + (int64_t)(a->y0 + from + j) * p->st + x0; for (int x = 0; x < N; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)((wa * eu[x] + round) >> ff)); }
            int16_t es[V_UNIT];
            for (int x = 0; x < N; x++) { const int P = t[x] < 0 ? 0 : t[x] > most ? most : t[x], v = s[x]; es[x] = (int16_t)((v << ff) + ((half - P) >> down)); o[x] = (v << 8) - P - 128; }
            memcpy(e, es, (size_t)wd * 2);
        }
    }
    for (int j = 0; j < lines; j++) v_line_ends(h, f, k, a->y0 + from + j, 0);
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
// The odds of the samples of a line, and where they begin: from << 16 | how many. 0 for one that isn't in the stream; with the highest bit if its value follows as it is
static double v_symbols(const VShape *h, const VkShape *sh, const uint8_t *id, const uint8_t *copy, int N, int W, const uint8_t *level, int32_t *line) {
    uint32_t *const o = (uint32_t *)line; double bits = 0;
    (void)h;
#if VK_WIDE
    const __m512i T0 = _mm512_loadu_si512(id), T1 = _mm512_loadu_si512(id + 64), c0 = _mm512_loadu_si512(sh->c0), c0b = _mm512_loadu_si512(sh->c0 + 32), c1 = _mm512_loadu_si512(sh->c1), c1b = _mm512_loadu_si512(sh->c1 + 32);
    const __m512i bias = _mm512_set1_epi16(1040), eight = _mm512_set1_epi16(V_LEVEL); const __m512 far = _mm512_set1_ps(1 << 26), near = _mm512_set1_ps(-(1 << 26));
    for (int x = 0; x < W; x += 32) {
        const __m512i dw = _mm512_slli_epi16(_mm512_add_epi16(_mm512_maskz_permutex2var_epi8(0x5555555555555555ull, T0, _mm512_add_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(level + x))), eight), T1), bias), 4);       // the upper half of a float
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
    float by[256] = {0}; for (int l = 0; l < V_LEVELS; l++) by[l] = (float)vk_delta(id[l + V_LEVEL]);      // units that are copied have no level of their own, but an old one or 0
    const __m256 far = _mm256_set1_ps(1 << 26), near = _mm256_set1_ps(-(1 << 26)); const V2 raw = _mm256_set1_epi16((short)0x8000);
    for (int x = 0; x < W; x += 16) {
        const __m128i l = _mm_loadu_si128((const __m128i *)(level + x));
        const __m256 da = _mm256_i32gather_ps(by, _mm256_cvtepu8_epi32(l), 4), db = _mm256_i32gather_ps(by, _mm256_cvtepu8_epi32(_mm_srli_si128(l, 8)), 4);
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
            const int delta = vk_delta(id[level[x] + V_LEVEL]), lo = vk_odds(sh, line[x], delta), hi = vk_odds(sh, (int64_t)line[x] + 256, delta);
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
static double VS[4][V_PLANES + 4];                      // for reports, if VO.say: bytes by plane, for first and other frames
// Frames that depend on nothing before them. size[t]: how many bytes each takes
// Another way to pack all bytes of a frame, for screens, whose text and lines come again and again. Returns how many bytes it makes, or 0 if they aren't fewer than `below`
static int64_t v_plain(const uint8_t *in, int64_t n, int64_t below, int depth, uint8_t **out);
enum { V_SECOND = -2 };                                  // as depth: the first frame isn't packed at all, only to see what the second one takes. (-1: without v_plain())
// A frame whose stream is being coded: what tells of it, and the stream
typedef struct { uint8_t *head, *own, *body; uint32_t n; int64_t size; } VDone;
static int64_t v_put(VOut *out, VDone *d) {
    const int64_t before = out->n;
    v_out(out, &d->n, 4); v_out(out, d->head, d->n); v_out(out, d->body, d->size); free(d->head); free(d->own); d->own = NULL;
    return out->n - before;
}
static void v_encode_group(const uint8_t *in, const int64_t *from, const VShape *h, const VLayout *l, int64_t bytes, int frames, const float (*VC)[VH_BINS], VOut *out, int64_t *took, uint8_t *given, int depth, int threads) {
    const int uh = h->uh, units = h->uw * uh, bands = h->bands;
    VFrame *const f = got(malloc(2 * sizeof *f)); VPyr y[2]; VRoom *room = got(malloc((size_t)threads * sizeof *room)); VSide side; VLearn *const L = got(calloc((size_t)h->planes, sizeof *L)); VPlans odds[2]; VWork *const work = got(malloc((size_t)threads * sizeof *work));
    for (int i = 0; i < 2; i++) v_frame_new(h, &f[i]), v_pyr_new(h, &y[i]);
    for (int i = 0; i < threads; i++) v_room_new(h, &room[i]), v_work_new(h, &work[i]);
    for (int k = 0; k < h->planes; k++) L[k].sum = got(calloc(V_SETS, sizeof *L[k].sum));
    // A stream has one order from its last sample to its first. So with threads that share the frames, it is coded beside the work on the next frame, and there are odds of two frames
    const int beside = threads > 1; VDone done[2] = {{0}};
    for (int i = 0; i <= beside; i++) v_plans_new(h, &odds[i]);
    const VCov cov = {got(aligned_alloc(64, (size_t)units * V_COVS * 2 * sizeof *cov.q)), got(malloc((size_t)units * sizeof *cov.by)), (int64_t)units * V_COVS};
    int64_t last = 0, differed = 0; int cut = 0; VLuck luck = {8, 0};
    for (int t = 0; t < frames; t++) {
        if (out->most && __atomic_load_n(out->sum, __ATOMIC_RELAXED) > out->most) { out->bad = 1; while (frames > t) frames--, took[frames] = 0, given[frames] = 0; break; }
        VFrame *const now = &f[t & 1]; const VFrame *const was = t ? &f[~t & 1] : NULL;
        now->first = !was; given[t] = 0;
        VPlans pl = odds[beside & t]; VDone *const d = &done[t & 1]; double about = 0;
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
        // Where the scene changes, new sets are looked for at once, and for the next frame again, since the one with the cut had no use for the frame before
        const int64_t differs = was ? v_motion(h, now, was, &y[t & 1], &y[~t & 1], &luck, threads) : 0; const int cut_was = cut; int added = 0;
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
                added += v_sets(h, now, was, k0 + q, cut | cut_was, &L[k0 + q], room, &cov, cut || !t ? 1 : frames - t, threads);
V_SHARE
                for (int r = 0; r < uh; r++) { VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, r / 2); v_errors(&a, q, r & 1, &pl); }
                v_starts(h, now, was, k0 + q, pl.start[k0 + q]);
            }
            // How often a value is how far off, for each level: first by each way to look at the errors nearby, in large frames for some of the lines, and then for all of them by the best way
            const int each = coded < 1 << 20 ? VO.each1 : VO.each; double bits[V_CARES]; uint8_t ids[V_CARES][128]; int shape[V_CARES], best = 0;
            for (int all = each == 1; all < 2; all++) {
                const int c0 = all && each > 1 ? best : 0, c1 = all && each > 1 ? best + 1 : V_CARES, by = all ? coded < 1 << 20 ? 1 : 2 : each;
                for (int i = 0; i < threads; i++) memset(work[i].hist + c0, 0, (size_t)(c1 - c0) * sizeof *work[i].hist);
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
                                    for (int x = x0; x < x1; x++) w->hist[c][w->level[x]][w->bin[x]]++;
                                }
                            }
                        }
                    }
                }
                for (int i = 1; i < threads; i++) for (int c = c0; c < c1; c++) for (int j = 0; j < V_LEVELS; j++) for (int b = 0; b < VH_BINS; b++) work[0].hist[c][j][b] += work[i].hist[c][j][b];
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
                    v_lines(&a, q, &pl, w); double z = 0;
                    for (int j = 0; j < a.lines && a.y0 + j < a.H; j++) {
                        const int y = a.y0 + j; const int64_t at = y * pl.st[k0 + q];
                        const uint8_t *const copy = now->copy + y / a.uh * h->uw;
                        for (int u = 0, u1; u * a.N < a.W; u = u1 + 1) {
                            while (u * a.N < a.W && copy[u]) u++;
                            for (u1 = u; u1 * a.N < a.W && !copy[u1]; ) u1++;
                            v_levels(&V_CARE[best], w, j, pl.sum[k0 + q] + at, w->level, u * a.N, u1 * a.N < a.W ? u1 * a.N : a.W);
                        }
                        z += v_symbols(h, &VT.shape[now->shape[k0]], now->id[k0], copy, a.N, a.W, w->level, pl.off[k0 + q] + at);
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
        if (alone && took[t] > bytes / 64 && took[t] > 2 * last) m = v_plain(in + from[t], bytes, took[t] + v_aside(l, bytes), depth, &p);       // a first one, or one that is much unlike the one before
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
    for (int i = 0; i < threads; i++) v_room_free(&room[i]), free(work[i].mem);
    for (int k = 0; k < h->planes; k++) free(L[k].sum);
    for (int i = 0; i <= beside; i++) v_plans_free(h, &odds[i]);
    free(f); free(L); free(work); free(room); free(cov.q); free(cov.by);
}
// A whole video. Groups of frames are packed side by side as far as the memory for it isn't much more than that for the frames themselves: threads that share a frame often wait for each other
static int64_t v_holds_packing(const VShape *h) {        // about
    int64_t n = 0;
    for (int k = 0; k < h->planes; k++) n += (int64_t)h->p[k].st * h->p[k].H;
    return 2 * v_frame_size(h) + n * 17 + (int64_t)h->uw * h->uh * (V_COVS * 4 + 4) + (4 << 20);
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
    if (levels < omp_get_active_level() + 2) omp_set_max_active_levels(omp_get_active_level() + 2);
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
