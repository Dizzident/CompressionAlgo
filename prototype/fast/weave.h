// Lines of samples, put back where they were, 64 bytes at a time.
//
// The planes of a frame may take turns within a line: U Y V Y, B G R, or both colors behind the first plane. Then together they fill cells of 2 to 8 bytes, again and again. Each sample is widened to the distance from one
// of its plane to the next and moved to its place there, and the planes are put together by an or. Cells of 3 and 6 bytes are made as 4 and 8, and then moved together. The same makes the order in which samples without
// bytes of their own follow each other (see VWords), and a second step packs their bits. What the loops in vid.h do one by one is the reference, and does all that isn't found here.
#pragma once
#if VK_WIDE
typedef struct { int n, k[V_PLANES], up[V_PLANES], dx[V_PLANES], cell, each, turned; int64_t first; __m512i turn; } VWeave;       // planes, how far each sample is moved up, and what it's widened to; bytes of a cell, and of what a vector holds of them; the first byte
typedef struct { __m512i turn; const VWords *w; } VPack;
// Which planes fill cells together with plane k. Returns them by bits, or 0 if some bytes of the cells are left over, or if values are looked up in tables
static int v_weave_new(const VShape *h, const VLayout *l, int k, VWeave *o) {
    const int unit = l->w.some ? 2 : 1, wide = l->w.some ? 2 : l->wide, swap = !l->w.some && l->w.swap; int is = 0, bytes = 0; uint32_t filled = 0;
    *o = (VWeave){.first = l->at[k]};
    for (int j = 0; j < h->planes; j++) {
        const int64_t d = l->at[j] - l->at[k]; const int far = l->dx[j] > l->dx[k] ? l->dx[j] : l->dx[k];
        if (l->line[j] != l->line[k] || h->p[j].H != h->p[k].H || d >= far || d <= -far) continue;
        if (l->map[j] && l->map[j]->shift < 0) return 0;
        is |= 1 << j; o->k[o->n++] = j; if (l->at[j] < o->first) o->first = l->at[j];
        if (l->dx[j] * unit > o->cell) o->cell = l->dx[j] * unit;
    }
    const int cell = o->cell, lane = cell == 3 ? 4 : cell == 6 ? 8 : cell;
    if ((cell <= wide && !l->w.some) || (lane != 2 && lane != 4 && lane != 8)) return 0;       // a plane that has its lines for itself is only copied
    for (int i = 0; i < o->n; i++) {
        const int j = o->k[i], dx = l->dx[j] * unit, at = (int)(l->at[j] - o->first) * unit;
        if (cell % dx || at >= dx || (dx & (dx - 1) && dx != cell)) return 0;
        for (int x = at; x < cell; x += dx) for (int b = 0; b < wide; b++) bytes++, filled |= 1u << (x + b);
        o->up[i] = 8 * at + (l->map[j] ? l->map[j]->shift : 0); o->dx[i] = dx == cell ? lane : dx;
    }
    if (bytes != cell || filled != (1u << cell) - 1) return 0;
    uint8_t turn[64]; o->each = 64 / lane * cell; o->turned = swap || lane != cell;
    for (int i = 0; i < 64; i++) turn[i] = (uint8_t)(((i / cell * lane + i % cell) ^ swap) & 63);
    o->turn = _mm512_loadu_si512(turn);
    return is;
}
static inline __attribute__((always_inline)) void v_store_some(uint8_t *to, __m512i v, int64_t left, int each) {     // the first `each` bytes, but no more than are left. The others may be written if they belong to the same line, and come later
    if (left >= 64) _mm512_storeu_si512(to, v); else _mm512_mask_storeu_epi8(to, _bzhi_u64(~0ull, (unsigned)(left < each ? left : each)), v);
}
// So many bytes of a line, from a cell on. s: where that begins in each plane
static inline void v_weave(const VWeave *w, const uint16_t *const *s, int64_t bytes, uint8_t *restrict to) {
    const int n = w->n, each = w->each; __m128i up[V_PLANES]; const uint16_t *p[V_PLANES]; for (int i = 0; i < n; i++) up[i] = _mm_cvtsi32_si128(w->up[i]), p[i] = s[i];
    for (int64_t at = 0; at < bytes; at += each) {
        __m512i v = _mm512_setzero_si512();
        for (int i = 0; i < n; i++) {
            __m512i x;
            if (w->dx[i] == 2) x = _mm512_sll_epi16(_mm512_loadu_si512(p[i]), up[i]), p[i] += 32;
            else if (w->dx[i] == 4) x = _mm512_sll_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)p[i])), up[i]), p[i] += 16;
            else x = _mm512_sll_epi64(_mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)p[i])), up[i]), p[i] += 8;
            v = _mm512_or_si512(v, x);
        }
        v_store_some(to + at, w->turned ? _mm512_permutexvar_epi8(w->turn, v) : v, bytes - at, each);
    }
}
// Which byte of what is packed goes where. Of 32 samples, four and four are put together in 64 bits, or their upper 8 bits and the others apart, those from byte 64 on
static void v_pack_new(const VWords *w, VPack *o) {
    const int bits = w->packed, k = bits == 12 ? 2 : 4, order = w->order, turn = order == VP_HIGH2 ? 1 : order == VP_HIGH4 || order == VP_LOW4 ? 3 : 0, each = bits / 2, size = k * bits / 8; uint8_t at[64] = {0};
    if (w->three) for (int i = 0; i < 64; i++) at[i] = (uint8_t)(w->swap ? i ^ 3 : i);
    else for (int i = 0; i < 4 * bits; i++) {
        const int x = i ^ turn, g = i / size * 2 * k, j = i % size;
        if (order < VP_APART) at[i] = (uint8_t)(x / each * 8 + (order == VP_LOW || order == VP_LOW4 ? x % each : each - 1 - x % each));
        else if (order == VP_APART) at[i] = (uint8_t)(j < k ? g + 2 * j : 64 + g + j - k);
        else at[i] = (uint8_t)(j == 1 ? 64 + g : g + j);
    }
    o->turn = _mm512_loadu_si512(at); o->w = w;
}
#define VW48(a) {a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8), a(9), a(10), a(11), a(12), a(13), a(14), a(15)}
#define VW_ONE(i) 3 * (i), 3 * (i) + 1
#define VW_TWO(i) 3 * (i) + 2, 0
static void v_pack(const VPack *o, const uint16_t *restrict x, int n, uint8_t *restrict to) {      // as v_group_out(). It looks at up to 64 samples behind these
    static const uint16_t ONE[32] __attribute__((aligned(64))) = VW48(VW_ONE), TWO[32] __attribute__((aligned(64))) = VW48(VW_TWO);
    const VWords *const w = o->w; const __m512i turn = o->turn;
    if (w->three) {
        const __m512i by = _mm512_set1_epi32(1 | 1024 << 16), same = _mm512_set1_epi32((int)w->same), one = _mm512_load_si512(ONE), two = _mm512_load_si512(TWO); const __m128i low = _mm_cvtsi32_si128(w->low);
        for (int i = 0, bytes = n / 3 * 4; i < bytes; i += 64, x += 48) {
            const __m512i a = _mm512_loadu_si512(x), b = _mm512_loadu_si512(x + 32);
            const __m512i v = _mm512_or_si512(_mm512_madd_epi16(_mm512_permutex2var_epi16(a, one, b), by), _mm512_slli_epi32(_mm512_maskz_permutex2var_epi16(0x55555555, a, two, b), 20));
            v_store_some(to + i, _mm512_permutexvar_epi8(turn, _mm512_or_si512(_mm512_sll_epi32(v, low), same)), bytes - i, 64);
        }
        return;
    }
    const int bits = w->packed, each = 4 * bits, bytes = n * bits / 8, z = bits - 8;
    if (w->order < VP_APART) {
        const int low = w->order == VP_LOW || w->order == VP_LOW4; const __m512i by = _mm512_set1_epi32(low ? 1 | 1 << (bits + 16) : 1 << bits | 1 << 16), first = _mm512_set1_epi64(0xffffffff); const __m128i up = _mm_cvtsi32_si128(2 * bits);
        for (int i = 0; i < bytes; i += each, x += 32) {
            const __m512i m = _mm512_madd_epi16(_mm512_loadu_si512(x), by), a = _mm512_and_si512(m, first), b = _mm512_srli_epi64(m, 32);
            v_store_some(to + i, _mm512_permutexvar_epi8(turn, low ? _mm512_or_si512(a, _mm512_sll_epi64(b, up)) : _mm512_or_si512(_mm512_sll_epi64(a, up), b)), bytes - i, each);
        }
        return;
    }
    const __m512i some = _mm512_set1_epi16((short)((1 << z) - 1)), by = _mm512_set1_epi32(1 | 1 << (z + 16)); const __m128i down = _mm_cvtsi32_si128(z), on = _mm_cvtsi32_si128(32 - 2 * z);
    for (int i = 0; i < bytes; i += each, x += 32) {
        const __m512i v = _mm512_loadu_si512(x), m = _mm512_madd_epi16(_mm512_and_si512(v, some), by);
        v_store_some(to + i, _mm512_permutex2var_epi8(_mm512_srl_epi16(v, down), turn, bits == 12 ? m : _mm512_or_si512(m, _mm512_srl_epi64(m, on))), bytes - i, each);
    }
}
// How many bytes of a line these planes fill, or 0 if one of them ends within a cell
static int64_t v_weave_line(const VShape *h, const VLayout *l, const VWeave *w) {
    int64_t is = 0;
    for (int i = 0; i < w->n; i++) { const int64_t n = (int64_t)h->p[w->k[i]].W * l->dx[w->k[i]] * (l->w.some ? 2 : 1); if (n % w->cell || (i && n != is)) return 0; is = n; }
    return is;
}
// Lines of a band. Returns, by bits, the planes that are where they belong then. If samples don't have bytes of their own, all of them are or none, as lines that belong together share words
static int v_weave_band(const VShape *h, const VLayout *l, const VFrame *f, int band, uint8_t *to) {
    VWeave w[V_PLANES]; int64_t bytes[V_PLANES], words = 0; int n = 0, done = 0; const int all = (1 << h->planes) - 1, some = l->w.some;
    for (int k = 0; k < h->planes; k++) {
        const int is = done >> k & 1 ? 0 : v_weave_new(h, l, k, &w[n]); if (!is || !(bytes[n] = v_weave_line(h, l, &w[n]))) continue;
        if (some && (w[n].first % some || bytes[n] / 2 % some)) return 0;
        done |= is; words += bytes[n++] / 2;
    }
    if (some && (done != all || words != l->line[0])) return 0;
    uint16_t x[V_SOME + 64]; VPack o; if (some) v_pack_new(&l->w, &o), memset(x + V_SOME, 0, 128);
    for (int g = 0; g < n; g++) {
        const VWeave *const v = &w[g]; const int k = v->k[0], lines = V_BAND >> h->p[k].sy, plain = v->cell == 2 && !v->up[0];
        for (int y = band * lines; y < (band + 1) * lines && y < h->p[k].H; y++) {
            const uint16_t *s[V_PLANES]; for (int i = 0; i < v->n; i++) s[i] = f->s[v->k[i]] + (int64_t)y * h->p[v->k[i]].st;
            if (!some) { v_weave(v, s, bytes[g], to + v->first + y * l->line[k]); continue; }
            uint8_t *const line = to + v_in_bytes(l, y * l->line[k] + v->first);
            for (int64_t c = 0; c < bytes[g] / 2; c += V_SOME) {
                const int m = bytes[g] / 2 - c < V_SOME ? (int)(bytes[g] / 2 - c) : V_SOME;
                if (!plain) { v_weave(v, s, 2 * m, (uint8_t *)x); for (int i = 0; i < v->n; i++) s[i] += V_SOME / l->dx[v->k[i]]; }
                v_pack(&o, plain ? s[0] + c : x, m, line + v_in_bytes(l, c));
            }
        }
    }
    return done;
}
#endif
