// The packer for vid.h. Nothing in here has to be the same on another machine, but it gives the same bytes for any number of threads.
#pragma once
#include "vid.h"
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=fast")

static struct { int sets, its, re, lam, idle, go; double gain, keep, life, more, ridge; int say, each, each1, part, few, fewer; } VO = {.few = V_FEW, .fewer = V_FEWER, .each = 4, .each1 = 4, .part = 2048, .sets = 40, .its = 4, .re = 3, .lam = 4, .idle = 4, .go = 3, .gain = 0.6, .keep = 0.4, .life = 3, .more = 4, .ridge = 1e-5};

// The loops over rows are tasks for the threads of one team, so each ends as soon as its rows are done. With a parallel loop for each, all threads had to show up at its end, those included that did
// nothing and had no processor because other programs had it: then 16 threads took longer than one. (libgomp shares nothing if there are more than 64 tasks for each thread.)
#define V_SHARE _Pragma("omp taskloop num_tasks(16 * threads) default(shared) if (threads > 1)")

// ---------------------------------------------------------------- vectors
enum { VP_W = V_UNIT + 2, VP_ST = 32 };                  // a unit with a sample more on each side
// Samples of the frame before from (x8, y8) on, in eighths of a pixel: w x h of them, and by the simple filter also those one further on each side
static void v_beside(const VPlane *p, const uint16_t *s, int x8, int y8, int w, int h, float *restrict mid, float *restrict all) {
    const int x = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - w - 2) - 1, y = (y8 >> 3) - 1, fx = x8 & 7, fy = y8 & 7; float t[V_UNIT + 3][V_UNIT + 2]; const int8_t *const a = VF[fx], *const b = VF[fy];
    const uint16_t *l[V_UNIT + 3];
    for (int j = 0; j < h + 3; j++) l[j] = s + (int64_t)v_clamp(y + j, 0, p->H - 1) * p->st + x;
    for (int j = 0; j < h + 3; j++) for (int i = 0; i < w + 2; i++) t[j][i] = (float)((8 - fx) * l[j][i] + fx * l[j][i + 1]);
    for (int j = 0; j < h + 2; j++) for (int i = 0; i < w + 2; i++) all[j * VP_ST + i] = ((float)(8 - fy) * t[j][i] + (float)fy * t[j + 1][i]) * (1 / 64.0f);
    for (int j = 0; j < h + 3; j++) for (int i = 0; i < w; i++) t[j][i] = (float)(a[0] * l[j][i] + a[1] * l[j][i + 1] + a[2] * l[j][i + 2] + a[3] * l[j][i + 3]);
    for (int j = 0; j < h; j++) for (int i = 0; i < w; i++) mid[j * w + i] = ((float)b[0] * t[j][i] + (float)b[1] * t[j + 1][i] + (float)b[2] * t[j + 2][i] + (float)b[3] * t[j + 3][i]) * (1 / 1024.0f);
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
        const uint16_t *restrict d = b + (int64_t)v * st + u; __m512i t = _mm512_setzero_si512();
        for (int j = 0; j < V_UNIT; j += 2, c += 2 * st, d += 2 * st) {
            const __m512i m = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)c)), _mm256_loadu_si256((const __m256i *)(c + st)), 1), n = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)d)), _mm256_loadu_si256((const __m256i *)(d + st)), 1);
            t = _mm512_dpwssd_epi32(t, _mm512_sub_epi16(_mm512_max_epu16(m, n), _mm512_min_epu16(m, n)), _mm512_set1_epi16(1));
        }
        return _mm512_reduce_add_epi32(t);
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
                for (int t = 0; t < 2; t++) { const int cx = bx, cy = by; for (int v = -2; v <= 2; v++) for (int u = -2; u <= 2; u++) if (u || v) V_TRY(cx + u, cy + v) if (cx == bx && cy == by) break; }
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
#ifdef V_WILD                                            // for tests: some vectors that no search would find, up to the longest that may be sent
        const uint32_t z = (uint32_t)(b0 * 2654435761u + (uint32_t)f->s[0][b0] * 40503u) ^ (uint32_t)(b0 * 48271u >> 7);
        if (z % 16 == 0) m = (VMv){(int16_t)((int)(z >> 4 & 1023) - 512), (int16_t)((int)(z >> 14 & (z >> 30 ? 1023 : 16382)) - (z >> 30 ? 512 : 8191))}, f->copy[b0] = 0;
#endif
        f->mv[b0] = m;
    }
    free(up); free(to); free(has);
    return all;
}

// ---------------------------------------------------------------- sets of weights
enum { V_COV = (V_IN + 1) * (V_IN + 2) / 2 };
#ifdef __AVX512F__                                       // as many floats as fit into a vector here, since the compiler makes poor code of wider ones
enum { V_FLOATS = 16 };
#elif defined(__AVX__)
enum { V_FLOATS = 8 };
#else
enum { V_FLOATS = 4 };
#endif
typedef float VF16 __attribute__((vector_size(64)));
typedef float VFs __attribute__((vector_size(4 * V_FLOATS))); typedef int32_t VIs __attribute__((vector_size(4 * V_FLOATS)));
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
// The same for many sets at once: W[i] holds weight i of each
enum { V_WAYS = V_SETS / V_FLOATS };
static inline __attribute__((always_inline)) void v_quads_(const float *restrict q, const VFs (*restrict W)[V_WAYS], int K, const int from, const int n, VFs *restrict out) {
    VFs s[V_WAYS];
    for (int v = 0; v < n; v++) s[v] = (VFs){0};
    for (int i = 0; i < K; i++) {
        VFs a[V_WAYS], b[V_WAYS]; int h = 1;
        for (int v = 0; v < n; v++) a[v] = 0.5f * q[0] * W[i][from + v] - q[K - i], b[v] = (VFs){0};
        for (; h + 1 < K - i; h += 2) for (int v = 0; v < n; v++) a[v] += q[h] * W[i + h][from + v], b[v] += q[h + 1] * W[i + h + 1][from + v];
        if (h < K - i) for (int v = 0; v < n; v++) a[v] += q[h] * W[i + h][from + v];
        for (int v = 0; v < n; v++) s[v] += W[i][from + v] * (a[v] + b[v]);
        q += K + 1 - i;
    }
    for (int v = 0; v < n; v++) out[from + v] = 2 * s[v] + q[0];
}
static void v_quads(const float *c, const VFs (*W)[V_WAYS], int K, int sets, VFs *out) {
    for (int v = 0, left = (sets + V_FLOATS - 1) / V_FLOATS; left > 0; v += 4, left -= 4)
        if (left == 1) v_quads_(c, W, K, v, 1, out); else if (left == 2) v_quads_(c, W, K, v, 2, out); else if (left == 3) v_quads_(c, W, K, v, 3, out); else v_quads_(c, W, K, v, 4, out);
}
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
// Products of the inputs with each other, weighted by gw and summed. Two lines of the table and four columns at once
static inline __attribute__((always_inline)) void v_sums_(float *restrict to, float (*restrict Z)[V_UNIT * V_UNIT], const float *restrict gw, int K, const int N) {
    float y[2][V_UNIT * V_UNIT] __attribute__((aligned(64)));
    for (int i = 0; i <= K; i += 2) {
        float *const l0 = to + v_at(i, i, K) - i, *const l1 = i < K ? to + v_at(i + 1, i + 1, K) - i - 1 : NULL;
        for (int n = 0; n < N; n += V_FLOATS) { const VFs g = v_fs(gw + n), a = v_fs(Z[i] + n) * g; memcpy(y[0] + n, &a, sizeof a); if (l1) { const VFs b = v_fs(Z[i + 1] + n) * g; memcpy(y[1] + n, &b, sizeof b); } }
        int h = i;
        for (; h <= K && (h <= i || (K + 1 - h) % 4); h++) {
            VFs a = {0}, b = {0}; for (int n = 0; n < N; n += V_FLOATS) { const VFs z = v_fs(Z[h] + n); a += z * v_fs(y[0] + n); if (l1) b += z * v_fs(y[1] + n); }
            float s = 0, t = 0; for (int n = 0; n < V_FLOATS; n++) s += a[n], t += b[n];
            l0[h] = s; if (h > i) l1[h] = t;
        }
        for (; h <= K; h += 4) {
            VFs a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
            for (int n = 0; n < N; n += V_FLOATS) {
                const VFs u = v_fs(y[0] + n), v = v_fs(y[1] + n), z0 = v_fs(Z[h] + n), z1 = v_fs(Z[h + 1] + n), z2 = v_fs(Z[h + 2] + n), z3 = v_fs(Z[h + 3] + n);
                a0 += z0 * u; a1 += z1 * u; a2 += z2 * u; a3 += z3 * u; b0 += z0 * v; b1 += z1 * v; b2 += z2 * v; b3 += z3 * v;
            }
            const VFs a = v_four(v_both(a0, a1), v_both(a2, a3)), b = v_four(v_both(b0, b1), v_both(b2, b3));
            for (int c = 0; c < 4; c++) { float s = 0, t = 0; for (int e = c; e < V_FLOATS; e += 4) s += a[e], t += b[e]; l0[h + c] = s; l1[h + c] = t; }
        }
    }
}
static void v_sums(float *restrict to, float (*restrict Z)[V_UNIT * V_UNIT], float *restrict gw, int K, int N) {
    if (N == 256) v_sums_(to, Z, gw, K, 256); else if (N == 128) v_sums_(to, Z, gw, K, 128); else if (N == 64) v_sums_(to, Z, gw, K, 64);
    else { const int M = (N + 15) & ~15; for (int i = 0; i <= K; i++) for (int n = N; n < M; n++) Z[i][n] = 0; for (int n = N; n < M; n++) gw[n] = 0; v_sums_(to, Z, gw, K, M); }
}
#pragma GCC pop_options
// The inputs of a unit, less that of the base, in pixels; the last is the value itself
static inline __attribute__((always_inline)) int v_gather_(const VBandOf *a, int q, int row, int u, float (*Z)[V_UNIT * V_UNIT], const int w) {
    const VShape *const h = a->h; const int k = a->k + q; const VPlane *const p = &h->p[k]; const VInputs n = v_inputs(k, a->f->first); const VFrame *const f = a->f, *const r = a->r;
    const int x0 = u * a->N, y0 = row * a->uh; const float ef = 1.0f / (float)(1 << h->ff);
    int N = 0; const VMv m = f->mv[row * h->uw + u]; float g[VP_W * VP_ST], mid[V_UNIT * V_UNIT]; const int ex = r ? v_there_x(p, x0, m, a->N) : 0, ey = r ? v_there_y(p, y0, m) : 0;
    if (r) v_beside(p, r->s[k], x0 * 8 + (m.x * 2 >> p->sx), y0 * 8 + (m.y * 2 >> p->sy), a->N, a->uh, mid, g);
    for (int j = 0; j < a->uh && y0 + j < p->H; j++, N += w) {
        const int y = y0 + j; const uint16_t *s[4]; for (int i = 0; i < 4; i++) s[i] = y - i >= 0 ? f->s[k] + (int64_t)(y - i) * p->st : r ? r->s[k] : a->m->grey;
        const float *const c = g + (j + 1) * VP_ST + 1, *const o = mid + j * a->N;
        float base[V_UNIT], left[V_UNIT + 3];
        for (int i = -3; i < w; i++) left[i + 3] = x0 + i < 0 ? s[1][i + 3] : s[0][x0 + i];
        if (r) memcpy(base, o, (size_t)w * 4); else for (int i = 0; i < w; i++) base[i] = left[i + 2];
        int K = 0;
        for (int i = 0; i < n.near; i++) {
            if (i == n.base) continue;
            float *restrict z = Z[K++] + N;
            if (i < V_LEFT) { const float *l = left + 3 + VN[i][0]; for (int x = 0; x < w; x++) z[x] = l[x] - base[x]; }
            else { const uint16_t *l = s[-VN[i][1]] + x0 + VN[i][0]; for (int x = 0; x < w; x++) z[x] = l[x] - base[x]; }
        }
        for (int i = 1; i < n.then; i++) { const float *l = c + VT9[i][1] * VP_ST + VT9[i][0]; float *restrict z = Z[K++] + N; for (int x = 0; x < w; x++) z[x] = l[x] - base[x]; }
        if (n.before) { const int16_t *l = r->e[k] + (int64_t)v_clamp(ey + j, 0, p->H - 1) * p->st + ex; float *restrict z = Z[K++] + N; for (int x = 0; x < w; x++) z[x] = l[x] * ef; }
        if (n.across) {
            const VPlane *const l0 = &h->p[0]; const int16_t *const e0 = f->e[0] + ((int64_t)y << p->sy) * l0->st, *const e1 = ((y << p->sy) + p->sy) < l0->H ? e0 + (p->sy ? l0->st : 0) : e0;
            float *restrict z = Z[K++] + N;
            for (int i = 0; i < w; i++) { const int x = x0 + i; z[i] = (p->sx ? (e0[2 * x] + e0[2 * x + 1] + e1[2 * x] + e1[2 * x + 1] + 2) >> 2 : (e0[x] + e1[x] + 1) >> 1) * ef; }
            if (n.across > 1) { const int16_t *l = f->e[1] + (int64_t)y * p->st + x0; float *restrict y1 = Z[K++] + N; for (int i = 0; i < w; i++) y1[i] = l[i] * ef; }
        }
        float *restrict z = Z[K] + N;
        for (int i = 0; i < w; i++) z[i] = s[0][x0 + i] - base[i];
    }
    return N;
}
static int v_gather(const VBandOf *a, int q, int row, int u, float (*Z)[V_UNIT * V_UNIT]) {
    const int w = u * a->N + a->N <= a->W ? a->N : a->W - u * a->N;
    return w == 16 ? v_gather_(a, q, row, u, Z, 16) : w == 8 ? v_gather_(a, q, row, u, Z, 8) : v_gather_(a, q, row, u, Z, w);
}
// Weights for the samples of a unit: less where a first prediction errs nearby
static void v_care(float (*restrict Z)[V_UNIT * V_UNIT], const float *w, int K, int wd, int N, float least, float *restrict gw) {
    float e[V_UNIT * V_UNIT];
    for (int n = 0; n < N; n++) e[n] = Z[K][n];
    for (int i = 0; i < K; i++) { const float v = w[i]; const float *restrict z = Z[i]; for (int n = 0; n < N; n++) e[n] -= v * z[n]; }
    float t[V_UNIT + 2][V_UNIT + 2]; const int hh = N / wd;
    for (int y = 0; y < hh; y++) { float *r = t[y + 1] + 1; for (int x = 0; x < wd; x++) r[x] = fabsf(e[y * wd + x]); r[-1] = r[0]; r[wd] = r[wd - 1]; }
    memcpy(t[0], t[1], sizeof t[0]); memcpy(t[hh + 1], t[hh], sizeof t[0]);
    for (int y = 0; y < hh; y++) { const float *a = t[y] + 1, *b = t[y + 1] + 1, *c = t[y + 2] + 1; float *restrict o = gw + y * wd;
        for (int x = 0; x < wd; x++) { const float s = (a[x - 1] + a[x] + a[x + 1] + b[x - 1] + b[x] + b[x + 1] + c[x - 1] + c[x] + c[x + 1]) * (1 / 9.0f); o[x] = 1 / (least + s * s); } }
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
typedef struct { float w[V_SETS][V_IN], (*sum)[V_COV]; int idle[V_SETS], pause, left; } VLearn;       // the packer's own notes of a plane: weights without the base; sums of the frames before; for how many of them nobody took a set; how many go by between tries of new ones, and until the next
// Sets go on from frame to frame. New ones may join them, which have to save more than they cost. That is tried again and again, as long as some do; more: now in any case. Returns how many did
static int v_sets(const VShape *h, VFrame *f, const VFrame *r, int k, int more, VLearn *L, VRoom *rooms, float *cov, int threads) {
    const VInputs n = v_inputs(k, f->first); const int q = h->two && k == 2;       // the second one of its band
    const int K = n.all - 1, len = (K + 1) * (K + 2) / 2, units = h->uw * h->uh, fresh = f->first || !r || r->first, before = fresh ? 0 : r->sets[k];
    more = more || fresh || L->left <= 0;
    const int tried = more;
    if (!more) L->left--;
    const float least = (float)(1 << 2 * (h->bits - 8));
    uint8_t *const set = f->set[k];
    float (*was)[V_IN] = got(malloc(sizeof L->w));
    memcpy(was, L->w, sizeof L->w);
    float guess[V_IN] = {0};
    if (fresh) {                                         // a first guess: one set for some of the units
        float *all = got(calloc(V_COV, sizeof *all)); const int each = units / 400 + 1, rows = h->uh;
        float (*part)[V_COV] = got(calloc((size_t)rows, sizeof *part));
V_SHARE
        for (int y = 0; y < rows; y++) {
            float Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), gw[V_UNIT * V_UNIT], c[V_COV];
            VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
            for (int i = 0; i < V_UNIT * V_UNIT; i++) gw[i] = 1;
            for (int x = y * 7 % each; x < h->uw; x += each) { if (f->copy[y * h->uw + x]) continue; const int N = v_gather(&a, q, y, x, Z); if (N) v_sums(c, Z, gw, K, N); else continue; for (int i = 0; i < len; i++) part[y][i] += c[i]; }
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
        float Z[V_IN + 1][V_UNIT * V_UNIT] __attribute__((aligned(64))), gw[V_UNIT * V_UNIT];
        VBandOf a; v_band(&a, h, f, r, &rooms[omp_get_thread_num()], k - q, y / 2);
        for (int x = 0; x < h->uw; x++) {
            const int b = y * h->uw + x;
            if (f->copy[b]) continue;
            const int N = v_gather(&a, q, y, x, Z), wd = x * a.N + a.N <= a.W ? a.N : a.W - x * a.N;
            v_care(Z, fresh ? guess : was[r->set[k][b]], K, wd, N, least, gw);
            v_sums(cov + (size_t)b * V_COV, Z, gw, K, N);
            if (more) { float s = 0; for (int i = 0; i < N; i++) s += gw[i]; busy[b] = (float)N / s; }
        }
    }
    int sets = before; uint8_t new[V_SETS] = {0};
    if (more) {                                          // sets to begin with: units that are as busy as each other
        float *sorted = got(malloc((size_t)units * sizeof *sorted)); int c = 0;
        for (int b = 0; b < units; b++) if (!f->copy[b]) sorted[c++] = busy[b];
        for (int gap = c / 2; gap; gap /= 2) for (int i = gap; i < c; i++) { const float z = sorted[i]; int j = i; for (; j >= gap && sorted[j - gap] > z; j -= gap) sorted[j] = sorted[j - gap]; sorted[j] = z; }
        const int want = c / 8 < 1 ? 1 : c / 8 < VO.sets ? c / 8 : VO.sets; int some = 0, place[V_SETS];
        for (int j = before; j < V_SETS && some < want; j++) place[some++] = j, sets = j + 1;
        for (int j = 0; j < before && some < want; j++) if (L->idle[j] >= VO.idle) place[some++] = j;
        for (int m = 0; m < some; m++) { const int j = place[m]; new[j] = 1; L->idle[j] = 0; memcpy(L->w[j], guess, sizeof guess); memset(L->sum[j], 0, sizeof L->sum[j]); }
        for (int b = 0; b < units && some; b++) { int m = 0; if (!f->copy[b]) while (m < some - 1 && busy[b] >= sorted[(int64_t)c * (m + 1) / some]) m++; set[b] = (uint8_t)place[m]; }
        free(sorted);
        more = some > 0;
    }
    float (*now)[V_COV] = got(malloc(V_SETS * sizeof *now)); int count[V_SETS];
    uint8_t *const old = got(malloc((size_t)units)); float *const loss = got(malloc((size_t)units * sizeof *loss));
    const float gain = (float)VO.gain;
    const int turns = more ? 2 * VO.its : VO.re + 1;
    static const float none[V_IN];
    // In large frames, all turns but the last look at some of the units only, others each time
    int live = 0, part = 1; for (int b = 0; b < units; b++) live += !f->copy[b];
    while (part < 8 && live / part > VO.part) part *= 2;
    for (int it = !more; it < turns; it++) {
        const int by = it < turns - 1 ? part : 1;
        #define V_ASKED(b) (!f->copy[b] && !((unsigned)((b) % h->uw + 3 * ((b) / h->uw) + it) % (unsigned)by))
        if (it) {                                        // each unit takes the set that costs the least, saying so included
            memcpy(old, it > 1 || fresh ? set : r->set[k], (size_t)units);
            VFs W[V_IN][V_WAYS] = {0};
            for (int j = 0; j < sets; j++) for (int i = 0; i < K; i++) ((float *)W[i])[j] = L->w[j][i];
V_SHARE
            for (int b = 0; b < units; b++) {
                if (!V_ASKED(b)) continue;
                const int l = b % h->uw ? old[b - 1] : -1, u = b >= h->uw ? old[b - h->uw] : -1, t = fresh ? -1 : r->set[k][b];
                float m1 = 1e30f, m2 = 1e30f; int best = 0;
                VFs cost[V_WAYS];
                v_quads(cov + (size_t)b * V_COV, W, K, sets, cost);
                for (int j = 0; j < sets; j++) { const float e = ((float *)cost)[j], z = gain * (e < 0 ? 0 : e) + (j == l || j == u ? 1.5f : j == t ? 2.5f : 5); if (z < m1) m2 = m1, m1 = z, best = j; else if (z < m2) m2 = z; }
                set[b] = (uint8_t)best; loss[b] = m2 - m1;
            }
            if (more && it >= 2) {                       // new sets that save less than they cost go, some at a time, as others save more then
                float save[V_SETS] = {0}; for (int b = 0; b < units; b++) if (V_ASKED(b)) save[set[b]] += loss[b] * (float)by;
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
                    for (int j = 0; j < before; j++) if (gone[j]) memcpy(L->w[j], was[j], sizeof none), new[j] = 0;
                    int m = before; for (int j = before; j < sets; j++) if (!gone[j]) { if (m < j) memcpy(L->w[m], L->w[j], sizeof none); to[j] = (uint8_t)m++; }
                    for (int j = m; j < sets; j++) new[j] = 0;
                    if (sets > before) sets = m;
                    for (int b = 0; b < units; b++) set[b] = to[set[b]];
                    it--;                                // this turn again
                    continue;
                }
            }
        }
        memset(count, 0, sizeof count); for (int b = 0; b < units; b++) if (V_ASKED(b)) count[set[b]]++;
V_SHARE
        for (int j = 0; j < sets; j++) {
            if (!count[j] || (!it && !new[j])) continue;
            float *const c = now[j]; memset(c, 0, (size_t)len * 4);
            for (int b = 0; b < units; b++) if (set[b] == j && V_ASKED(b)) { const float *restrict q = cov + (size_t)b * V_COV; for (int i = 0; i < len; i++) c[i] += q[i]; }
            if (by > 1) for (int i = 0; i < len; i++) c[i] *= (float)by;
            float with[V_COV]; for (int i = 0; i < len; i++) with[i] = c[i] + (fresh ? 0 : (float)VO.keep * L->sum[j][i]);
            double w[V_IN]; float v[V_IN] = {0};
            if (!v_solve(with, K, w)) continue;
            double sum = 0;
            for (int i = 0; i < K; i++) { v[i] = (float)(rint(w[i] * 256) / 256); sum += fabs(v[i]); }
            if (!(sum < V_HEAVY)) continue;
            if (!new[j] && VO.gain * VO.more * (v_quad(c, was[j], K) - v_quad(c, v, K)) < v_wcost(v, was[j], K)) memcpy(L->w[j], was[j], sizeof v);      // not worth sending
            else memcpy(L->w[j], v, sizeof v);
        }
    }
    for (int j = 0; j < sets; j++) {                     // for the frames to come
        L->idle[j] = count[j] ? 0 : L->idle[j] + 1;
        for (int i = 0; i < len; i++) L->sum[j][i] = (fresh ? 0 : (float)VO.keep * L->sum[j][i]) + (count[j] ? now[j][i] : 0);
        int16_t *const w = f->w[k][j]; int sum = 0;
        memset(w, 0, sizeof f->w[k][j]);
        for (int i = 0, c = 0; i < n.all; i++) if (i != n.base) { w[i] = (int16_t)lrintf(L->w[j][c++] * 256); if (i < n.near + n.then) sum += w[i]; }
        w[n.base] = (int16_t)(256 - sum);
    }
    f->sets[k] = sets;
    for (int b = 0; b < units; b++) if (f->copy[b]) set[b] = b % h->uw ? set[b - 1] : b >= h->uw ? set[b - h->uw] : 0;     // as the decoder will have it
    free(now); free(old); free(loss); free(busy); free(was);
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
typedef struct { uint8_t *p; int64_t n, room; int bad; } VOut;       // bad: something in it would be refused, see v_allowed()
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
        pl->sum[k] = got(malloc(n * 2)); pl->start[k] = got(malloc((size_t)p->H * 2));
    }
}
static void v_plans_free(const VShape *h, VPlans *pl) { for (int k = 0; k < h->planes; k++) free(pl->mem[k]), free(pl->sum[k]), free(pl->start[k]); }
static void v_work_new(const VShape *h, VWork *w) {
    w->st = (h->p[0].W + 64 + 31) & ~31; const size_t lines = (size_t)w->st * (V_BAND + 2) * 2, one = (size_t)w->st;
    char *const m = w->mem = got(aligned_alloc(64, (2 * lines + 2 * one + sizeof *w->hist * V_CARES + 63) & ~(size_t)63));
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
#if VK_TWICE
// The rest of the predictions of a unit, and what they are off by. eu: errors of the plane that shares the band
static inline __attribute__((always_inline)) void v_errors_twice(const int16_t *w, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int wa, int16_t *e, int64_t es, int from, int lines, int ff, int top, const int N) {
    const __m256i most = _mm256_set1_epi32(top), zero = _mm256_setzero_si256(), half = _mm256_set1_epi32(1 << (8 - ff) >> 1), round = _mm256_set1_epi32(1 << ff >> 1), w_a = _mm256_set1_epi32((uint16_t)wa), shift = _mm256_set1_epi32(128); const __m128i down = _mm_cvtsi32_si128(8 - ff), up = _mm_cvtsi32_si128(ff);
    __m256i W[4][8]; for (int c = 0; c < 4; c++) for (int i = 0; i < 8; i++) W[c][i] = _mm256_set1_epi32((int)v_by_two(w, i, c));
    for (int j = 0; j < lines; j++, s += ss, base += st, e += es) {
        const int c = from + j < 3 ? from + j : 3; const __m256i *const g = W[c]; const uint16_t *const s1 = c > 0 ? s - ss : s, *const s2 = c > 1 ? s - 2 * ss : s, *const s3 = c > 2 ? s - 3 * ss : s; const uint16_t *const row[3] = {s, s1, s2};
        #define V_REST(t) _mm256_min_epi32(_mm256_max_epi32(t, zero), most)
        if (N == 16) {                                   // 0 to 3 and 8 to 11 first, then the others
            const __m256i b0 = V2_LOAD(base), b1 = V2_LOAD(base + 8); __m256i t0 = _mm256_permute2x128_si256(b0, b1, 0x20), t1 = _mm256_permute2x128_si256(b0, b1, 0x31);
            #pragma GCC unroll 8
            for (int i = 0; i < 8; i++) {
                const uint16_t *const p = row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]; const __m256i x = V2_LOAD(p), y = V2_LOAD(!V_BY_TWO[i][2] ? p + 1 : V_BY_TWO[i][2] == 1 ? s3 : s2 + 2);
                V_ADD(t0, _mm256_unpacklo_epi16(x, y), g[i]) V_ADD(t1, _mm256_unpackhi_epi16(x, y), g[i])
            }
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
static inline __attribute__((always_inline)) void v_errors_wide(const int16_t *w, const uint16_t *s, int64_t ss, int32_t *base, int64_t st, const int16_t *eu, int wa, int16_t *e, int64_t es, int from, int lines, int ff, int top, const int N) {
    #define V_I2(i) (uint16_t)(i), (uint16_t)((i) + 1)
    static const uint16_t P0[32] __attribute__((aligned(64))) = {V_I2(0), V_I2(1), V_I2(2), V_I2(3), V_I2(4), V_I2(5), V_I2(6), V_I2(7), V_I2(8), V_I2(9), V_I2(10), V_I2(11), V_I2(12), V_I2(13), V_I2(14), V_I2(15)};
    const __m512i two = _mm512_load_si512(P0), most = _mm512_set1_epi32(top), zero = _mm512_setzero_si512(), half = _mm512_set1_epi32(1 << (8 - ff) >> 1), round = _mm512_set1_epi32(1 << ff >> 1), w_a = _mm512_set1_epi32((uint16_t)wa), shift = _mm512_set1_epi32(128); const __m128i down = _mm_cvtsi32_si128(8 - ff), up = _mm_cvtsi32_si128(ff);
    __m512i W[4][8];                                     // for lines with so many others above them in the band
    for (int c = 0; c < 4; c++) for (int i = 0; i < 8; i++) W[c][i] = _mm512_set1_epi32((int)v_by_two(w, i, c));
    for (int j = 0; j < lines; j++, s += ss, base += st, e += es) {
        const int c = from + j < 3 ? from + j : 3; const __m512i *const g = W[c]; const uint16_t *const s1 = c > 0 ? s - ss : s, *const s2 = c > 1 ? s - 2 * ss : s, *const s3 = c > 2 ? s - 3 * ss : s; const uint16_t *const row[3] = {s, s1, s2};
        __m512i t = _mm512_loadu_si512(base);
        for (int i = 0; i < 8; i++) {
            __m512i v;
            if (!V_BY_TWO[i][2]) v = _mm512_permutexvar_epi16(two, _mm512_loadu_si512(row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]));
            else v = _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(row[V_BY_TWO[i][0]] + V_BY_TWO[i][1]))), _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(V_BY_TWO[i][2] == 1 ? s3 : s2 + 2))), 16));
            t = _mm512_dpwssd_epi32(t, v, g[i]);
        }
        if (eu) t = _mm512_add_epi32(t, _mm512_sra_epi32(_mm512_dpwssd_epi32(round, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(eu + j * es))), w_a), up));
        t = _mm512_min_epi32(_mm512_max_epi32(t, zero), most);
        const __m512i v = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)s)), d = _mm512_add_epi32(_mm512_sll_epi32(v, up), _mm512_sra_epi32(_mm512_sub_epi32(half, t), down)), o = _mm512_sub_epi32(_mm512_sub_epi32(_mm512_slli_epi32(v, 8), t), shift);
        if (N == 16) _mm256_storeu_si256((__m256i *)e, _mm512_cvtepi32_epi16(d)), _mm512_storeu_si512(base, o); else _mm_storeu_si128((__m128i *)e, _mm256_cvtepi32_epi16(_mm512_castsi512_si256(d))), _mm256_storeu_si256((__m256i *)base, _mm512_castsi512_si256(o));
    }
}
#endif
// Predictions of a row of units, and errors. All samples are there, so that these don't wait for each other, but the ones that are left of the picture stand for the first of the line above
static void v_errors(const VBandOf *a, int q, int i, VPlans *pl) {
    const VShape *const h = a->h; VFrame *const f = a->f; const int k = a->k + q, row = a->row + i, N = a->N, ff = h->ff, down = 8 - ff, half = 1 << down >> 1, round = 1 << ff >> 1, most = ((1 << h->bits) - 1) << 8, from = i * a->uh;
    const VPlane *const p = &h->p[k]; const uint8_t *const copy = f->copy + row * h->uw; const VInputs n = v_inputs(k, f->first); const int64_t st = pl->st[k];
    const int lines = a->uh < p->H - a->y0 - from ? a->uh : p->H - a->y0 - from;
    if (lines <= 0) return;
    uint16_t *const S = f->s[k] + (int64_t)(a->y0 + from) * p->st; int16_t *const E = f->e[k] + (int64_t)(a->y0 + from) * p->st;
    uint16_t edge[V_UNIT + 3][V_UNIT + 16];              // the lines of the first unit, and three above it
    for (int j = -3; j < lines; j++) {
        const int in = from + j; const uint16_t *const s = in < 0 ? a->up[q][-1 - in] : S + (int64_t)j * p->st, *const l = in < 0 ? s - 3 : in ? s - p->st : a->up[q][0];
        memcpy(edge[j + 3], l, 6); memcpy(edge[j + 3] + 3, s, (V_UNIT + 8) * 2);
    }
    for (int u = 0; u < h->uw; u++) {
        const int x0 = u * N, wd = x0 + N < p->W ? N : p->W - x0;
        if (copy[u]) { for (int j = 0; j < lines; j++) memset(E + (int64_t)j * p->st + x0, 0, (size_t)wd * 2); continue; }
        int32_t *const base = pl->off[k] + (int64_t)(a->y0 + from) * st + x0; uint16_t *const sum = pl->sum[k] + (int64_t)(a->y0 + from) * st + x0;
        v_unit(a, q, row, u, base, sum, st);
        const int16_t *const w = f->w[k][f->set[k][row * h->uw + u]]; const uint16_t *const s0 = u ? S + x0 : edge[3] + 3; const int64_t ss = u ? p->st : (int64_t)(edge[1] - edge[0]);
#if VK_WIDE || VK_TWICE
        const int wa = q ? w[n.near + n.then + n.before + 1] : 0;
        if (N == 16) V_WIDE(v_errors)(w, s0, ss, base, st, q ? f->e[1] + (int64_t)(a->y0 + from) * p->st + x0 : NULL, wa, E + x0, p->st, from, lines, ff, most, 16);
        else V_WIDE(v_errors)(w, s0, ss, base, st, q ? f->e[1] + (int64_t)(a->y0 + from) * p->st + x0 : NULL, wa, E + x0, p->st, from, lines, ff, most, 8);
        continue;
#endif
        for (int j = 0; j < lines; j++) {
            int32_t *restrict o = base + j * st; const uint16_t *restrict s = s0 + j * ss; int16_t *restrict e = E + (int64_t)j * p->st + x0; int32_t t[V_UNIT];
            for (int x = 0; x < N; x++) t[x] = o[x];
            for (int z = 0; z < V_NEAR; z++) if (z < V_LEFT || VN[z][1] + from + j >= 0) { const uint16_t *restrict c = s + VN[z][1] * ss + VN[z][0]; const int v = w[z]; if (N == 16) for (int x = 0; x < 16; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); else for (int x = 0; x < 8; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)(v * c[x])); }
            if (q) { const int wa = w[n.near + n.then + n.before + 1]; const int16_t *const eu = f->e[1] + (int64_t)(a->y0 + from + j) * p->st + x0; for (int x = 0; x < N; x++) t[x] = (int32_t)((uint32_t)t[x] + (uint32_t)((wa * eu[x] + round) >> ff)); }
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
static double v_fit(const uint32_t (*hist)[VH_BINS], float each, const float (*VC)[VH_BINS], const uint8_t *was, int *shape, uint8_t *id) {
    double all[VK_SHAPES] = {0}, least = 1e300; uint8_t to[VK_SHAPES][128] = {{0}};
    for (int l = 0; l < V_LEVELS; l++) {
        float g[VH_BINS] __attribute__((aligned(64))); uint32_t any = 0; int n = 0;
        for (int b = 0; b < VH_BINS; b++) g[b] = (float)hist[l][b] * each, any += hist[l][b];
        for (int b = 0; b < VH_BINS; b++) if (hist[l][b]) n = b + 1;
        for (int s = 0; s < VK_SHAPES; s++) {
            const int is = was ? was[l + V_LEVEL] : l ? to[s][l + V_LEVEL - 1] : VK_IDS - 1; int best = is; float m = 1e30f;
            #define V_FIT(i) { const int at = i; if (at >= 0 && at < VK_IDS) { const int d = abs(at - is); const float z = v_cost(g, VC[s * VK_IDS + at], n) + (d ? 3.5f + 1.5f * (float)ilog2u((uint32_t)d) : 0.4f); if (z < m) m = z, best = at; } }
            if (any) { V_FIT(is) for (int i = 4; i < VK_IDS; i += 8) V_FIT(i) for (int by = 4; by; by >>= 1) { const int c = best; V_FIT(c - by) V_FIT(c + by) } all[s] += m; }
            to[s][l + V_LEVEL] = (uint8_t)best;
        }
    }
    for (int s = 0; s < VK_SHAPES; s++) if (all[s] < least) least = all[s], *shape = s;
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
static void v_encode_group(const uint8_t *in, const int64_t *from, const VShape *h, const VLayout *l, int64_t bytes, int frames, const float (*VC)[VH_BINS], VOut *out, int64_t *took, uint8_t *given, int depth, int threads) {
    const int uh = h->uh, units = h->uw * uh, bands = h->bands;
    VFrame *const f = got(malloc(2 * sizeof *f)); VPyr y[2]; VRoom *room = got(malloc((size_t)threads * sizeof *room)); VSide side; VLearn *const L = got(calloc((size_t)h->planes, sizeof *L)); VPlans pl; VWork *const work = got(malloc((size_t)threads * sizeof *work));
    for (int i = 0; i < 2; i++) v_frame_new(h, &f[i]), v_pyr_new(h, &y[i]);
    for (int i = 0; i < threads; i++) v_room_new(h, &room[i]), v_work_new(h, &work[i]);
    for (int k = 0; k < h->planes; k++) L[k].sum = got(calloc(V_SETS, sizeof *L[k].sum));
    v_plans_new(h, &pl);
    float *const cov = got(aligned_alloc(64, ((size_t)units * V_COV * 4 + 63) & ~(size_t)63));
    int64_t last = 0, differed = 0; int cut = 0; VLuck luck = {8, 0};
    for (int t = 0; t < frames; t++) {
        VFrame *const now = &f[t & 1]; const VFrame *const was = t ? &f[~t & 1] : NULL;
        now->first = !was; given[t] = 0;
V_SHARE
        for (int b = 0; b < bands; b++) v_get_band(h, l, now, b, in + from[t]);
        v_pyr_fill(&y[t & 1], now->s[0], threads);
        memset(now->copy, 0, (size_t)units);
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
                added += v_sets(h, now, was, k0 + q, cut | cut_was, &L[k0 + q], room, cov, threads);
V_SHARE
                for (int r = 0; r < uh; r++) { VBandOf a; v_band(&a, h, now, was, &room[omp_get_thread_num()], k0, r / 2); v_errors(&a, q, r & 1, &pl); }
                v_starts(h, now, was, k0 + q, pl.start[k0 + q]);
            }
            // How often a value is how far off, for each level: first by each way to look at the errors nearby, in large frames for some of the lines, and then for all of them by the best way
            const int each = coded < 1 << 20 ? VO.each1 : VO.each; double bits[V_CARES]; uint8_t ids[V_CARES][128]; int shape[V_CARES], best = 0;
            for (int all = each == 1; all < 2; all++) {
                const int c0 = all && each > 1 ? best : 0, c1 = all && each > 1 ? best + 1 : V_CARES, by = all ? 1 : each;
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
                for (int c = c0; c < c1; c++) bits[c] = v_fit((const uint32_t (*)[VH_BINS])work[0].hist[c], (float)by, VC, was ? was->id[k0] : NULL, &shape[c], ids[c]);
                if (c1 - c0 > 1) for (int c = 1; c < V_CARES; c++) if (bits[c] < bits[best]) best = c;
            }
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
        uint8_t *body; int64_t size; uint8_t *const own = v_rans(h, now, &pl, coded, &body, &size);
        Coder c; coder_init_enc(&c, units * 4 + 4096);
        if (!was) v_side_new(&side);
        const VSide side_was = side;
        if (!v_allowed(h, now)) out->bad = 1;
        v_side(&c, h, now, was, &side);
        const uint32_t n = (uint32_t)coder_finish(&c);
        const int64_t before = out->n;
        v_out(out, &n, 4); v_out(out, c.out, n); free(c.out);
        v_out(out, body, size); free(own);
        took[t] = out->n - before;
        if (SWITCH("FAST_DEBUG") && added && was && !was->first) fprintf(stderr, "frame %d: %d sets more, %d %d %d\n", t, added, now->sets[0], now->sets[1], now->sets[2]);
        uint8_t *p = NULL; int64_t m = 0;
        if (took[t] > bytes / 64 && took[t] > 2 * last) m = v_plain(in + from[t], bytes, took[t], depth, &p);       // a first one, or one that is much unlike the one before
        last = took[t];
        if (m) {
            out->n = before; v_out(out, p, m); took[t] = m; given[t] = 1;
            side = side_was;
            v_given_side(h, now);
V_SHARE
            for (int b = 0; b < bands; b++) v_given_band(h, now, b);
        }
        free(p);
        if (VO.say) { for (int k = 0; k < h->planes; k++) VS[now->first][k] += part[k] / 8; VS[now->first][V_PLANES] += n; }
        if (VO.say > 1) fprintf(stderr, "frame %d: %.0f %.0f %.0f, side %u, sets %d %d %d, care %d %d, shape %d %d%s\n", t, part[0] / 8, part[1] / 8, part[2] / 8, n, now->sets[0], now->sets[1], now->sets[2], now->care[0], now->care[1], now->shape[0], now->shape[1], now->states < 32 ? now->states < 8 ? ", one state" : ", 8 states" : "");
    }
    for (int i = 0; i < 2; i++) v_frame_free(&f[i]), v_pyr_free(&y[i]);
    for (int i = 0; i < threads; i++) v_room_free(&room[i]), free(work[i].mem);
    for (int k = 0; k < h->planes; k++) free(L[k].sum);
    v_plans_free(h, &pl);
    free(f); free(L); free(work); free(room); free(cov);
}
// A whole video. Groups of frames are packed side by side as far as the memory for it isn't much more than that for the frames themselves: threads that share a frame often wait for each other
static int64_t v_holds_packing(const VShape *h) {        // about
    int64_t n = 0;
    for (int k = 0; k < h->planes; k++) n += (int64_t)h->p[k].st * h->p[k].H;
    return 2 * v_frame_size(h) + n * 13 + (int64_t)h->uw * h->uh * V_COV * 4 + (4 << 20);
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
    VOut *const part = got(calloc((size_t)groups, sizeof *part));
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
    for (int g = 0; g < groups; g++) v_out(out, part[g].p, part[g].n), free(part[g].p), out->bad |= part[g].bad;
    free(part); free(VC);
    return out->n;
}
#pragma GCC pop_options
