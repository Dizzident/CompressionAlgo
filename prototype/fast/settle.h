// A second look at where frames are, by what comes again from one to the next.
//
// frames.h trusts edges: a frame begins where rows are unlike those above. A white page has no edges there, and stronger ones elsewhere. But what stays the same from one frame to the next
// tells how far apart the two are, to the byte; and where that likeness begins and ends, since the sound between frames isn't the same twice. All starts are then chosen together: the ones
// where the edges of all frames, that likeness, and the distances between them fit best in sum.
#pragma once
// (included by frames.h)

enum { VF_SPOTS = 24, VF_SPOT = 64, VF_CHOICES = 28, VF_BESIDE = 6, VF_OFTEN = 6 };
typedef struct { int64_t at[VF_SPOTS]; int n; } VfSpots;     // places in a frame, relative to its beginning, where samples differ most from their neighbors
static void vf_spots(const VfData *d, int64_t x, int64_t S, VfSpots *s) {
    enum { SEEN = 72 };
    int busy[VF_SPOTS]; uint64_t at = 0; const int W = d->wide, dx = d->dx > W ? d->dx : W;
    s->n = 0;
    if (S < 4 * VF_SPOT || x < 0 || x + S + 2 > d->n) return;
    const int R = d->R; const int64_t end = S - VF_SPOT - R - 2 > 0 ? S : 0;       // a row is above each if they are higher than that
    const int odd = vf_parity(d, x, 4096) ^ (int)(W == 2 ? x & 1 : 0);
    for (int k = 0; k < SEEN; k++) {
        at += 0x9E3779B97F4A7C15u;
        const int64_t p = ((int64_t)((unsigned __int128)at * (uint64_t)(S - VF_SPOT - dx - 2) >> 64) & ~(int64_t)(W - 1)) + dx + odd; int across = 0, down = 0;
        for (int i = 0; i < VF_SPOT; i += W) { const int e = vf_dif(d, x + p + i, x + p + i - dx); across += e < 24 ? e : 24; }     // one hard edge isn't worth more than some soft ones
        if (end) { const int64_t q = p + VF_SPOT + R + 2 < end ? p + R : p - R; if (q >= 0) for (int i = 0; i < VF_SPOT; i += W) { const int e = vf_dif(d, x + p + i, x + q + i); down += e < 24 ? e : 24; } }
        const int b = across + down + 4 * (across < down ? across : down);       // a line down the picture doesn't tell one row from the next
        int j = s->n < VF_SPOTS ? s->n++ : b > busy[VF_SPOTS - 1] ? VF_SPOTS - 1 : -1;
        if (j < 0) continue;
        for (; j && busy[j - 1] < b; j--) busy[j] = busy[j - 1], s->at[j] = s->at[j - 1];
        busy[j] = b; s->at[j] = p;
    }
}
static inline int vf_spot(const VfData *d, const uint8_t *restrict a, const uint8_t *restrict b) {      // the sum of differences over a spot, as if samples had 8 bits
    int s = 0;
    if (d->wide == 1) { for (int i = 0; i < VF_SPOT; i++) s += abs(a[i] - b[i]); return s; }
    uint16_t x[VF_SPOT / 2], y[VF_SPOT / 2]; memcpy(x, a, VF_SPOT); memcpy(y, b, VF_SPOT);
    for (int i = 0; i < VF_SPOT / 2; i++) { const int v = abs(x[i] - y[i]) >> d->sh; s += v < 255 ? v : 255; }
    return 2 * s;
}
// Of samples of two bytes, four in each part of 64 bits
#if defined(__AVX512BW__)
static inline __m512i vf_words(__m512i x, __m512i y, __m128i sh, __m512i most, __m512i none) { return _mm512_sad_epu8(_mm512_min_epu16(_mm512_srl_epi16(_mm512_or_si512(_mm512_subs_epu16(x, y), _mm512_subs_epu16(y, x)), sh), most), none); }
#elif defined(__AVX2__)
static inline __m256i vf_words(__m256i x, __m256i y, __m128i sh, __m256i most, __m256i none) { return _mm256_sad_epu8(_mm256_min_epu16(_mm256_srl_epi16(_mm256_or_si256(_mm256_subs_epu16(x, y), _mm256_subs_epu16(y, x)), sh), most), none); }
#endif
// The same for m places of b in a row, 256 at most
static inline void vf_spot_each(const VfData *d, const uint8_t *restrict a, const uint8_t *restrict b, int m, int32_t *restrict v) {
    int j = 0;
#if defined(__AVX512BW__)                                    // four sums in a vector, each in 16 of 64 bits
    if (d->wide == 1) for (const __m512i x = _mm512_loadu_si512(a); j + 4 <= m; j += 4) {
        #define VF_ONE(k) _mm512_sad_epu8(x, _mm512_loadu_si512(b + j + (k)))
        const __m512i s = _mm512_or_si512(_mm512_or_si512(VF_ONE(0), _mm512_slli_epi64(VF_ONE(1), 16)), _mm512_or_si512(_mm512_slli_epi64(VF_ONE(2), 32), _mm512_slli_epi64(VF_ONE(3), 48)));
        const __m256i t = _mm256_add_epi64(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)); const __m128i u = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        _mm_storeu_si128((__m128i *)(v + j), _mm_cvtepu16_epi32(_mm_add_epi64(u, _mm_unpackhi_epi64(u, u))));
        #undef VF_ONE
    }
    else for (const __m512i x = _mm512_loadu_si512(a), most = _mm512_set1_epi16(255), none = _mm512_setzero_si512(); j + 4 <= m; j += 4) {        // (32 samples of 255 at most)
        const __m128i sh = _mm_cvtsi32_si128(d->sh);
        #define VF_ONE(k) vf_words(x, _mm512_loadu_si512(b + j + (k)), sh, most, none)
        const __m512i s = _mm512_or_si512(_mm512_or_si512(VF_ONE(0), _mm512_slli_epi64(VF_ONE(1), 16)), _mm512_or_si512(_mm512_slli_epi64(VF_ONE(2), 32), _mm512_slli_epi64(VF_ONE(3), 48)));
        const __m256i t = _mm256_add_epi64(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)); const __m128i u = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        _mm_storeu_si128((__m128i *)(v + j), _mm_cvtepu16_epi32(_mm_slli_epi64(_mm_add_epi64(u, _mm_unpackhi_epi64(u, u)), 1)));
        #undef VF_ONE
    }
#elif defined(__AVX2__)
    if (d->wide == 1) for (const __m256i x = _mm256_loadu_si256((const __m256i *)a), y = _mm256_loadu_si256((const __m256i *)(a + 32)); j + 4 <= m; j += 4) {
        #define VF_ONE(k) _mm256_add_epi64(_mm256_sad_epu8(x, _mm256_loadu_si256((const __m256i *)(b + j + (k)))), _mm256_sad_epu8(y, _mm256_loadu_si256((const __m256i *)(b + j + (k) + 32))))
        const __m256i t = _mm256_or_si256(_mm256_or_si256(VF_ONE(0), _mm256_slli_epi64(VF_ONE(1), 16)), _mm256_or_si256(_mm256_slli_epi64(VF_ONE(2), 32), _mm256_slli_epi64(VF_ONE(3), 48)));
        const __m128i u = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        _mm_storeu_si128((__m128i *)(v + j), _mm_cvtepu16_epi32(_mm_add_epi64(u, _mm_unpackhi_epi64(u, u))));
        #undef VF_ONE
    }
    else for (const __m256i x = _mm256_loadu_si256((const __m256i *)a), y = _mm256_loadu_si256((const __m256i *)(a + 32)), most = _mm256_set1_epi16(255), none = _mm256_setzero_si256(); j + 4 <= m; j += 4) {        // (32 samples of 255 at most)
        const __m128i sh = _mm_cvtsi32_si128(d->sh);
        #define VF_ONE(k) _mm256_add_epi64(vf_words(x, _mm256_loadu_si256((const __m256i *)(b + j + (k))), sh, most, none), vf_words(y, _mm256_loadu_si256((const __m256i *)(b + j + (k) + 32)), sh, most, none))
        const __m256i t = _mm256_or_si256(_mm256_or_si256(VF_ONE(0), _mm256_slli_epi64(VF_ONE(1), 16)), _mm256_or_si256(_mm256_slli_epi64(VF_ONE(2), 32), _mm256_slli_epi64(VF_ONE(3), 48)));
        const __m128i u = _mm_add_epi64(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        _mm_storeu_si128((__m128i *)(v + j), _mm_cvtepu16_epi32(_mm_slli_epi64(_mm_add_epi64(u, _mm_unpackhi_epi64(u, u)), 1)));
        #undef VF_ONE
    }
#endif
    for (; j < m; j++) v[j] = vf_spot(d, a, b + j);
}
// How unlike a frame at x what lies D bytes on is: about 64 log2(1 + the mean difference), as the mean over the spots
static float vf_apart(const VfData *d, const VfSpots *s, int64_t x, int64_t D) {
    float c = 0; int n = 0;
    for (int k = 0; k < s->n; k++) { const int64_t p = x + s->at[k], q = p + D; if (q >= 0 && q + VF_SPOT + 2 <= d->n) c += 64 * log2f(1 + (float)vf_spot(d, d->in + p, d->in + q) / 16), n++; }
    return n * 2 >= VF_SPOTS ? c / (float)n : 1e9f;
}
// The distance from lo on, of w, at which a frame at x comes again; *had: how unlike it is there, *usual: at the other distances. sum: if there, how unlike it is at each is added
static int64_t vf_link(const VfData *d, const VfSpots *s, int64_t x, int64_t lo, int64_t w, float *had, float *usual, float *sum) {
    if (x + lo < 0) { w += x + lo; lo = -x; }
    int64_t most = 0; for (int k = 0; k < s->n; k++) if (s->at[k] > most) most = s->at[k];
    if (x + lo + w + most + VF_SPOT + 2 > d->n) w = d->n - x - lo - most - VF_SPOT - 2;
    *had = *usual = 0;
    if (s->n < VF_SPOTS / 2 || w < 16) return -1;
    float *const c = got(calloc((size_t)w, sizeof *c)); int32_t v[256]; double all = 0; int64_t is = 0;
    for (int k = 0; k < s->n; k++) {
        const uint8_t *const a = d->in + x + s->at[k], *const b = a + lo;
        for (int64_t i = 0; i < w; i += 256) { const int m = w - i < 256 ? (int)(w - i) : 256; vf_spot_each(d, a, b + i, m, v); for (int j = 0; j < m; j++) { const float e = 1 + (float)v[j] / 16; int32_t u; memcpy(&u, &e, 4); c[i + j] += (float)(u - (127 << 23)) * (64.f / (1 << 23)); } }     // about log2
    }
    for (int64_t i = 0; i < w; i++) { all += c[i]; if (c[i] < c[is]) is = i; }
    if (sum) for (int64_t i = 0; i < w; i++) sum[i] += c[i] / (float)s->n;
    *had = vf_apart(d, s, x, lo + is); *usual = (float)(all / (double)w / s->n);
    free(c);
    return lo + is;
}

// For each of w places from `at` on: how much less like what lies D bytes off the m bytes behind it are than those before it
static void vf_parts(const VfData *d, int64_t at, int64_t w, int64_t D, int m, float *u) {
    int32_t *const s = got(malloc((size_t)(w + 2 * m + 1) * sizeof *s)); const int W = d->wide;
    const int64_t from = at - m; const int odd = vf_parity(d, from > 0 ? from : 0, 4096);
    s[0] = 0;
    for (int64_t i = 0; i < w + 2 * m; i++) {
        const int64_t p = from + i, q = p + D; int v = 48;
        if (p >= 0 && q >= 0 && p + W <= d->n && q + W <= d->n) v = W == 1 || (p & 1) == odd ? vf_dif(d, p, q) : 0;
        s[i + 1] = s[i] + vf_cost(v);
    }
    for (int64_t i = 0; i < w; i++) u[i] = (float)((s[i + 2 * m] - s[i + m]) - (s[i + m] - s[i])) * (float)W;
    free(s);
}
typedef struct { int64_t x; float good, sum; int from; } VfChoice;
typedef struct { int64_t lo, w, x_; float *g; VfSpots spots; int64_t next; float had, usual, sure; VfChoice c[VF_CHOICES]; int n; } VfPlace;      // a frame that begins at lo or up to w later, how good each place is, and how far the next one is

static void vf_choose(VfPlace *p, int64_t x, float fine) {   // one more place to choose from, unless it is there. fine: what the best has
    if (x < p->lo || x >= p->lo + p->w) return;
    for (int i = 0; i < p->n; i++) if (p->c[i].x == x) return;
    const float g = p->g[x - p->lo];
    if (p->n == VF_CHOICES && p->c[VF_CHOICES - 1].good > g) return;
    int j = p->n < VF_CHOICES ? p->n++ : VF_CHOICES - 1;
    for (; j && p->c[j - 1].good < g; j--) p->c[j] = p->c[j - 1];
    p->c[j] = (VfChoice){x, g, 0, -1}; (void)fine;
}
// The starts x[] of m frames with H rows, each within `rows` rows of where it is said to be. Returns how well they fit, as the mean of all; *link: how many of the distances are sure
static double vf_settle(const VfData *d, VfHalf q, int H, int64_t *x, int m, int rows, int *link) {
    const int phase = d->dx == 4 * d->wide ? 2 * d->wide : d->dx, R = d->R, W = d->wide, edge = R < 512 ? R : 512; const int64_t S = vf_half_size(q, H), reach = (int64_t)rows * R;
    VfPlace *const p = got(calloc((size_t)m, sizeof *p)); float *const best = got(malloc((size_t)m * sizeof *best)); int64_t last = 0; *link = 0;
    int32_t *const e = got(malloc((size_t)(R + 16) * sizeof *e)); float *const side = got(malloc((size_t)R * sizeof *side));
    for (int i = 0; i < m; i++) {
        VfPlace *const a = p + i; a->lo = x[i] - reach > 0 ? x[i] - reach : 0; a->w = x[i] + reach + 1 - a->lo;
        if (a->lo + a->w + S > d->n) a->w = d->n - S - a->lo + 1;
        if (a->w < 1) { a->w = 0; a->next = -1; continue; }
        a->g = got(malloc((size_t)a->w * sizeof(float)));
        // the edges of the picture itself
        float *const u = got(malloc((size_t)a->w * sizeof *u));
        vf_change(d, a->lo + R, a->w, u); for (int64_t j = 0; j < a->w; j++) a->g[j] = -u[j];
        vf_change(d, a->lo + (int64_t)H * R, a->w, u); for (int64_t j = 0; j < a->w; j++) a->g[j] += u[j];
        const int step = H / 200 + 1, some = (H - 4) / step;
        vf_seam(d, (x[i] / R + 2) * R, some, step, e);
        vf_sides(d, e, some, (float)step, side);
        for (int64_t j = 0, c = a->lo % R; j < a->w; j++, c = c + 1 < R ? c + 1 : 0) a->g[j] += side[c];
        // how far the next one is
        a->next = -1;
        if (i + 1 < m) {
            vf_spots(d, x[i], S, &a->spots);
            const int64_t D = x[i + 1] - x[i];
            if (last && llabs(last - D) <= 2 * reach) {      // the same distance again?
                float other = 0; const float is = vf_apart(d, &a->spots, x[i], last);
                for (int k = 1; k <= 8; k++) other += vf_apart(d, &a->spots, x[i], last + (k & 1 ? 1 : -1) * (int64_t)(k * k * 7 * W + (k > 4 ? k * R : 0))) / 8;
                if (is < 24 && is * 4 < other && other < 1e8f) a->next = last, a->had = is, a->usual = other;
            }
            if (a->next < 0) a->next = vf_link(d, &a->spots, x[i], D - 2 * reach, 4 * reach + 1, &a->had, &a->usual, NULL);
            if (a->next < S || a->usual < 32 || a->had > 0.8f * a->usual) a->next = -1;
            else last = a->next, a->sure = 1 - 2 * a->had / a->usual, ++*link;      // a picture that moves isn't exactly the same some samples on, and what stays is
        }
        free(u);
    }
    // where the likeness of two frames begins and ends
    float *const u = got(malloc((size_t)(2 * reach + 1) * sizeof *u));
    for (int i = 0; i + 1 < m; i++) {
        VfPlace *const a = p + i, *const b = a + 1;
        if (a->next < 0) continue;
        const float much = a->sure > 0.5f ? 1 : a->sure > 0.125f ? 2 * a->sure : 0.25f;          // what moves is alike elsewhere
        if (a->w) { vf_parts(d, a->lo + S, a->w, a->next, edge, u); for (int64_t j = 0; j < a->w; j++) a->g[j] += much * u[j]; }
        if (b->w) { vf_parts(d, b->lo, b->w, -a->next, edge, u); for (int64_t j = 0; j < b->w; j++) b->g[j] -= much * u[j]; }
    }
    free(u); free(e); free(side);
    float usual = 0; int some = 0;
    for (int i = 0; i < m; i++) {
        VfPlace *const a = p + i; const int odd = W == 2 && a->w ? vf_parity(d, x[i], 4096) : 0;
        if (W == 2) for (int64_t j = 0; j < a->w; j++) if (((a->lo + j) & 1) != odd) a->g[j] = -1e6f;
        // the best places: at most one in each stretch of some samples
        const int64_t part = 8 * d->dx;
        for (int64_t j = 0; j < a->w; j += part) { int64_t is = j; for (int64_t k = j; k < j + part && k < a->w; k++) if (a->g[k] > a->g[is]) is = k; if (a->n < VF_CHOICES / 2 || a->g[is] > a->c[VF_CHOICES / 2 - 1].good) { if (a->n >= VF_CHOICES / 2) a->n = VF_CHOICES / 2 - 1; vf_choose(a, a->lo + is, 0); } }
        best[i] = a->n ? a->c[0].good : 0;
        if (a->n) usual += best[i], some++;
    }
    usual = some ? usual / (float)some : 0; if (usual < 1) usual = 1;
    // the samples beside the best, those at the right distance from the best of the frames beside them, and where they were said to be
    for (int i = 0; i < m; i++) { const int64_t c[3] = {p[i].n ? p[i].c[0].x : x[i], p[i].n > 1 ? p[i].c[1].x : x[i], x[i]}; for (int k = 0; k < 3; k++) for (int o = -1; o <= 1; o++) vf_choose(p + i, c[k] + o * W, 0); }
    for (int i = 0; i + 1 < m; i++) if (p[i].next > 0) for (int k = 0, n = p[i].n; k < n && k < 6; k++) vf_choose(p + i + 1, p[i].c[k].x + p[i].next, 0);
    for (int i = m - 2; i >= 0; i--) if (p[i].next > 0) for (int k = 0, n = p[i + 1].n; k < n && k < 6; k++) vf_choose(p + i, p[i + 1].c[k].x - p[i].next, 0);
    // distances that are there again and again are likelier than others
    int64_t often[VF_OFTEN]; int many[VF_OFTEN] = {0}, kinds = 0;
    for (int i = 0; i + 1 < m; i++) { const int64_t D = x[i + 1] - x[i]; int k = 0; while (k < kinds && often[k] != D) k++; if (k == kinds) { if (kinds == VF_OFTEN) { k--; if (--many[k] > 0) continue; } else kinds++; often[k] = D; many[k] = 0; } many[k]++; for (; k && many[k] > many[k - 1]; k--) { const int64_t D_ = often[k]; often[k] = often[k - 1]; often[k - 1] = D_; const int c = many[k]; many[k] = many[k - 1]; many[k - 1] = c; } }
    while (kinds && (many[kinds - 1] < 4 || many[kinds - 1] * 4 < m)) kinds--;
    // the best way through all of them
    #define VF_IN(a, y) ((y) >= (a)->lo && (y) < (a)->lo + (a)->w)
    for (int i = 0; i < m; i++) for (int k = 0; k < p[i].n; k++) {
        VfChoice *const c = &p[i].c[k]; float top = -1e30f; int from = -1;
        if (i) for (int l = 0; l < p[i - 1].n; l++) {
            const VfPlace *const a = p + i - 1; const int64_t D = c->x - a->c[l].x; float s = a->c[l].sum;
            if (D < S) s -= 1e6f;                            // frames don't overlap
            else if (a->next > 0 && D != a->next && a->sure > 0) { const float f = (vf_apart(d, &a->spots, x[i - 1], D) - a->had) / (a->usual - a->had); s -= usual * a->sure * (0.1f + 0.4f * (f < 0 ? 0 : f < 1 ? f : 1)); }
            int k_ = 0; while (k_ < kinds && often[k_] != D) k_++;
            if (kinds && k_ == kinds) s -= 0.05f * usual;
            if (a->next > 0 && (D - a->next) % phase) s -= 0.2f * usual;       // whatever moves, a color stays that color
            // A dark line beside the picture has two edges, and either will do, but the same one in all frames: what is around the start has to look the same
            float e[2 * VF_BESIDE + 1], mean = 0, un = 0; int is[2 * VF_BESIDE + 1], some_ = 0;
            for (int o = 0; o <= 2 * VF_BESIDE; o++) { const int64_t y = a->c[l].x + (o - VF_BESIDE) * W, z = c->x + (o - VF_BESIDE) * W; is[o] = VF_IN(a, y) && VF_IN(p + i, z); e[o] = is[o] ? a->g[y - a->lo] - p[i].g[z - p[i].lo] : 0; mean += e[o]; some_ += is[o]; }
            for (int o = 0; o <= 2 * VF_BESIDE; o++) if (is[o]) un += fabsf(e[o] - mean / (float)some_);
            s -= un * 0.5f / (float)some_;
            if (s > top) top = s, from = l;
        }
        c->from = from; c->sum = c->good + (from >= 0 ? top : 0);
    }
    #undef VF_IN
    double fit = 0;
    for (int i = m - 1, k = -1; i >= 0; i--) {
        if (k < 0) { k = 0; for (int l = 1; l < p[i].n; l++) if (p[i].c[l].sum > p[i].c[k].sum) k = l; }
        if (!p[i].n) { x[i] = -1; k = -1; continue; }
        x[i] = p[i].c[k].x; fit += p[i].c[k].good; k = p[i].c[k].from;
    }
    for (int i = 0; i < m; i++) free(p[i].g);
    free(p); free(best);
    return some ? fit / some : 0;
}
