// video.h: frames of video that lie in the data as they are. They are found by what their samples are like (frames.h), taken out and coded by themselves (venc.h, vid.h). What is left,
// so the headers, the marks between frames and the sound, is packed as if the frames had never been there.
//
// Some frames depend on each other, those of a group. Each group begins with a frame that is coded alone, and can be restored without the others.
#include "vid.h"
#include "venc.h"
#include "frames.h"
#include "hidden.h"
#include "samples.h"
#include "between.h"

// What lies between the frames, in pieces that need no more memory than blocks without video do
static int64_t video_parts(int64_t n) {
    const int64_t part = g_block > LONGEST_BLOCK ? 16 << 20 : 32 << 20;      // a long block leaves less memory for it
    return n < part + part / 2 ? n > 0 : (n + part / 2) / part;
}
enum { VIDEO_DEEP = 4 };                                 // so many may hold each other
static void video_rest_usual(const uint8_t *in, int64_t n, Buf *out, int depth, const void *more) {
    (void)more;
    g_film |= 1 << depth;
    compress_body(in, n, out, NULL, depth);
    g_film &= ~(1 << depth);
}
static void video_rest(const uint8_t *in, int64_t n, int64_t held, Buf *out, int depth) {
    enum { AGAIN = 1 << 20 };                            // may there be another in it, with frames of another size?
    const int64_t parts = video_parts(n), was = g_held; const int large = g_large;
    holds(held);
    g_texts += held;                                     // what was gathered is there beside the block, like the texts of streams that were opened
    g_large = 0; g_films++;
    for (int64_t k = 0; k < parts; k++) {
        const int64_t a = (int64_t)((__int128)n * k / parts), e = (int64_t)((__int128)n * (k + 1) / parts);
        Buf b = {0};
        need(need_of(e - a)); working(need_of(e - a));   // if that is too much already, video_encode() takes all back
        const int over = g_over; g_over = 0;
        if (e - a >= AGAIN) video_or(in + a, e - a, &b, depth, video_rest_usual, NULL);
        else video_rest_usual(in + a, e - a, &b, depth, NULL);
        if (g_over) {                                    // restoring it would take too much memory in a long block. That is rare, since most paths ask before
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "between them: %lld bytes would take too much memory\n", (long long)(e - a));
            b.n = 0;
            encode_plan(in + a, e - a, (Plan){PATH_BYTES}, &b);
        }
        g_over = over;
        put_u64(out, (uint64_t)b.n); put(out, b.p, b.n);
        free(b.p);
    }
    g_large = large; g_films--; g_held = was; g_texts -= held;
}
static void video_rest_back(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int64_t parts = video_parts(n);
    deeper();
    for (int64_t k = 0; k < parts; k++) {
        const int64_t a = (int64_t)((__int128)n * k / parts), e = (int64_t)((__int128)n * (k + 1) / parts), m = (int64_t)get_u64(r);
        Rd q = {get_bytes(r, m), m, 0};
        must(m > 0);                                     // one may hold another, but deeper() ends that
        decompress_body(&q, out + a, e - a, depth);
    }
    g_nested--;
}

// What paths tell those that they hold. A frame may be packed on any thread, also on one that was told nothing. So that this makes no difference, all begins there as for a file
typedef struct { Found given; int no_tokens, no_decimals, no_counters, no_ranks, no_bits, no_turn, prose, rest, spelled, piece, may_end, rows, trial, film, films, large, over; int64_t most, need, held, hold_most, block, texts; } VTold;
static VTold v_told(void) {
    return (VTold){g_given, g_no_tokens, g_no_decimals, g_no_counters, g_no_ranks, g_no_bits, g_no_turn, g_prose, g_rest, g_spelled, g_piece, g_may_end, g_rows_known, g_trial, g_film, g_films, g_large, g_over, g_most, g_need, g_held, g_hold_most, g_block, g_texts};
}
static void v_tell(VTold t) {
    g_given = t.given; g_no_tokens = t.no_tokens; g_no_decimals = t.no_decimals; g_no_counters = t.no_counters; g_no_ranks = t.no_ranks; g_no_bits = t.no_bits; g_no_turn = t.no_turn; g_prose = t.prose; g_rest = t.rest;
    g_spelled = t.spelled; g_piece = t.piece; g_may_end = t.may_end; g_rows_known = t.rows; g_trial = t.trial; g_film = t.film; g_films = t.films; g_large = t.large; g_over = t.over;
    g_most = t.most; g_need = t.need; g_held = t.held; g_hold_most = t.hold_most; g_block = t.block; g_texts = t.texts;
    g_known.n = g_like.n = 0;                            // what was found for the next call only. video_encode() forgets it, too
}
// Packs some of the frames' samples by the usual paths, so that restoring them takes no more than `most` where there is a choice, and returns what it takes
static int64_t v_usual(const uint8_t *in, int64_t n, int depth, int64_t most, Buf *out) {
    const VTold was = v_told();
    v_tell((VTold){.film = 1 << depth, .films = VIDEO_DEEP, .most = INT64_MAX, .hold_most = least(most, hold_limit(n))});
    working(need_of(n));
    compress_body(in, n, out, NULL, depth);
    const int64_t took = g_need - NEED_LEAST;
    v_tell(was);
    return took;
}
// A whole frame, if zstd says that there is a chance, which takes some milliseconds
static int64_t video_plain_holds(int64_t n) { return 8 * n + (1 << 20); }                // the most that restoring one may take
static void video_holds(int64_t more) { need(more); holds(more); g_held -= more; }       // for a while
static int64_t v_plain(const uint8_t *in, int64_t n, int64_t below, int depth, uint8_t **out) {
    const int64_t quick = depth < 0 ? n : quick_size(in, n);  // (depth < 0: not to be tried)
    if (quick * 4 > below * 7 || quick * 20 > n * 9) return 0;               // it made 0.4 to 1.7 of `below` for screens and drawn pictures, and 0.03 to 0.37 of all
    Buf b = {0};
    if (v_usual(in, n, depth, video_plain_holds(n), &b) > video_plain_holds(n) || b.n >= below - below / 32) { free(b.p); return 0; }
    *out = b.p;
    return b.n;
}
static void put_some(Buf *b, const uint8_t *p, int64_t n) { if (n > 0) put(b, p, n); }
// How many threads may decode it: so many as there is memory for, and no more than there are frames, since each of them belongs to one thread at a time. The one who restores counts some for each; `more` is what they take beyond that
static int video_threads(const VShape *h, int threads, int64_t *more) {
    for (int t = threads; t > 1; t--) {
        *more = v_holds(h, t) - v_holds(h, 1) - (int64_t)(threads - 1) * NEED_THREAD;
        if (*more <= 0 || room_try(*more)) return t;
    }
    *more = 0;
    return 1;
}
// Which values occur in a plane. seen[]: how often, in some lines of some frames, or if `all`, whether at all in any
enum { VO_SOME = 1 << 20 };
#define VO_LEAST 0.05
static void video_values(const uint8_t *in, const VFound *f, int k, int all, uint32_t *seen) {
    const VLayout *const l = &f->l; const VPlane *const p = &f->h.p[k]; const int64_t samples = (int64_t)f->frames * p->W * p->H, each = all || samples <= VO_SOME ? 1 : samples / VO_SOME;
    const int swap = l->w.swap, dx = l->dx[k]; const int64_t line = v_in_bytes(l, l->line[k]);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (all)
    for (int t = 0; t < f->frames; t++) {
        uint32_t *const s = all ? got(calloc(1 << 16, sizeof *s)) : seen;
        for (int64_t y = t * (int64_t)0x9E3779B1 % each; y < p->H; y += each) {
            const uint8_t *const g = in + f->from[t] + y * line;
            if (l->w.some) for (int64_t x = 0, c = l->at[k]; x < p->W; x++, c += dx) s[v_sample(&l->w, g, c)]++;
            else if (l->wide == 1) for (int64_t x = 0, c = l->at[k]; x < p->W; x++, c += dx) s[g[c]]++;
            else for (int64_t x = 0, c = l->at[k]; x < p->W; x++, c += dx) s[swap ? g[c] << 8 | g[c + 1] : g[c] | g[c + 1] << 8]++;
        }
        if (all) {
            for (int v = 0; v < 1 << 16; v++) if (s[v]) __atomic_store_n(&seen[v], 1, __ATOMIC_RELAXED);
            free(s);
        }
    }
}
// How many bits a sample takes less if the values that never occur are left out: as many as of those near it do. (Below the least one and above the greatest one none are missed)
static double video_gain(const uint32_t *often, const uint32_t *seen, int low) {
    enum { NEAR = 8 };
    double gain = 0, all = 0; int many = 0, a = 0, b = ((1 << 16) >> low) - 1;
    #define VO_AT(v) ((v) >= a && (v) <= b && seen[(v) << low] != 0)
    while (a < b && !seen[a << low]) a++;
    while (b > a && !seen[b << low]) b--;
    for (int v = a; v < a + NEAR; v++) many += VO_AT(v);
    for (int v = a; v <= b; v++) {
        many += VO_AT(v + NEAR) - VO_AT(v - NEAR - 1);
        if (often[v << low]) { const int from = v - NEAR > a ? v - NEAR : a, to = v + NEAR < b ? v + NEAR : b; gain += often[v << low] * log2((double)(to - from + 1) / (many ? many : 1)); all += often[v << low]; }
    }
    #undef VO_AT
    return all ? gain / all : 0;
}
static void v_map_set(VMap *m, int shift) {              // from value[] and `used`
    int r = 0; m->shift = shift;
    for (int v = 0; v < 1 << 16; v++) { while (r + 1 < m->used && m->value[r + 1] <= v) r++; m->rank[v] = (uint16_t)r; }
    for (int i = m->used; i < 1 << 14; i++) m->value[i] = m->value[m->used - 1];
}
static VMap *v_map_shift(int z, int most) {              // z bits at the bottom that are always 0
    VMap *const m = got(calloc(1, sizeof *m)); m->used = (most >> z) + 1;
    for (int i = 0; i < m->used; i++) m->value[i] = (uint16_t)(i << z);
    v_map_set(m, z);
    return m;
}
static int64_t video_maps(const VLayout *l) { int64_t c = 0; for (int k = 0; k < V_PLANES; k++) c += l->map[k] && (!k || l->map[k] != l->map[k - 1]); return c * (int64_t)sizeof(VMap); }
static int video_may_odd(const VLayout *l) { int any = 0; for (int k = 0; k < V_PLANES; k++) any |= l->map[k] != NULL; return any && !l->aside && !l->w.some && l->wide == 2; }
static void video_unmake(struct VMade *m);
static void video_unmap(VLayout *l) { for (int k = V_PLANES - 1; k >= 0; k--) { if (!k || l->map[k] != l->map[k - 1]) free((void *)l->map[k]); l->map[k] = NULL; } }
static void video_free(VFound *f) { video_unmake(f->made); video_unmap(&f->l); free(f->from); *f = (VFound){0}; }
static void video_map_put(Buf *out, const VLayout *l, int k) {
    const VMap *const m = l->map[k];
    if (!m || (k && m == l->map[k - 1])) { put_u64(out, m != NULL); return; }
    put_u64(out, (uint64_t)m->used); put_u64(out, m->value[0]);
    for (int i = 1; i < m->used; ) { const int gap = m->value[i] - m->value[i - 1]; int c = 1; while (i + c < m->used && m->value[i + c] - m->value[i + c - 1] == gap) c++; put_u64(out, (uint64_t)gap); put_u64(out, (uint64_t)c); i += c; }
}
static const VMap *video_map_get(Rd *r, const VMap *before, int bits, int most) {
    const int used = (int)get_in(r, 0, 1 << bits);
    if (used < 2) { must(!used || before); return used ? before : NULL; }
    VMap *const m = (VMap *)hold(sizeof *m);
    int v = (int)get_in(r, 0, most), even = 1, step = 0; m->value[0] = (uint16_t)v; m->used = used;
    for (int i = 1; i < used; ) {
        const int gap = (int)get_in(r, 1, most), c = (int)get_in(r, 1, used - i);
        must((int64_t)gap * c <= most - v);
        even &= !step || gap == step; step = gap;
        for (int j = 0; j < c; j++) m->value[i++] = (uint16_t)(v += gap);
    }
    v_map_set(m, even && !m->value[0] && !(step & (step - 1)) ? __builtin_ctz((unsigned)step) : -1);
    return m;
}
// All but one sample in VO_ODD may be 0 at the bottom. Cameras put others in place of dead ones, as the mean of four neighbors with two bits more. Even few of them would double the values that can occur, so what they
// have more goes beside the coder. Returns how many bits are 0 in all others, or 0 if there are none like that, or too many
enum { VO_ODD = 1024 };
static int video_odd(const uint8_t *in, const VFound *f, int k, const uint32_t *often, int z, int top) {
    int64_t all = 0, has[17] = {0}, less = 0, odd = 0; int q = 0; const VPlane *const p = &f->h.p[k];
    for (int v = 0; v < 1 << 16; v++) all += often[v], has[v ? __builtin_ctz((unsigned)v) : 16] += often[v];
    while (q < 8 && (less += has[q]) * VO_ODD < all) q++;
    if (q <= z || top - q < 2 || top - q > 14 || f->l.w.some) return 0;
#pragma omp parallel for num_threads(g_threads) reduction(+ : odd)
    for (int t = 0; t < f->frames; t++) for (int y = 0; y < p->H; y++) {
        const uint8_t *const g = in + f->from[t] + f->l.at[k] + y * f->l.line[k] + f->l.w.swap; int s = 0;
        for (int x = 0; x < p->W; x++) s += (g[(int64_t)x * f->l.dx[k]] & ((1 << q) - 1)) != 0;
        odd += s;
    }
    return odd && odd * VO_ODD < (int64_t)f->frames * p->W * p->H ? q : 0;
}
// The finder judged the number of bits by a few places. All samples have to fit, by themselves or by their ranks. 0 if they don't
static int video_bits(const uint8_t *in, VFound *f) {
    const VLayout *const l = &f->l; uint32_t any[V_PLANES] = {0}; const int planes = f->h.planes;
    if (l->wide == 2) for (int k = 0; k < planes; k++) {
        const VPlane *const p = &f->h.p[k]; const int dx = l->dx[k], swap = l->w.swap; uint32_t all = 0;
#pragma omp parallel for num_threads(g_threads) reduction(| : all)
        for (int t = 0; t < f->frames; t++) for (int y = 0; y < p->H; y++) {
            uint32_t a = 0;
            if (l->w.some) {
                const uint8_t *const q = in + f->from[t] + y * v_in_bytes(l, l->line[k]); uint16_t s[V_SOME];
                for (int64_t c = 0, n = l->line[k]; c < n; c += V_SOME) {
                    int first, at; const int m = n - c < V_SOME ? (int)(n - c) : V_SOME, some = v_words_some(&f->h, l, k, (int)c, &first, &at); if (!some) continue;
                    v_group_in(&l->w, q + v_in_bytes(l, c), m, s); for (int i = 0; i < some; i++) a |= s[at + i * dx];
                }
            } else {
                const uint8_t *const q = in + f->from[t] + l->at[k] + y * l->line[k];
                if (dx == 2) for (int x = 0; x < p->W; x++) { uint16_t v; memcpy(&v, q + 2 * x, 2); a |= v; }
                else for (int x = 0; x < p->W; x++) a |= q[(int64_t)x * dx] | (uint32_t)q[(int64_t)x * dx + 1] << 8;
                if (swap) a = __builtin_bswap16((uint16_t)a);
            }
            all |= a;
        }
        any[k] = all;
    }
    uint32_t *const often = got(malloc(2 * sizeof *often << 16)), *const seen = often + (1 << 16); int bits = 8, ok = 1, full = 0, tops = 0;
    for (int k = 0; k < planes; k++) {
        const int z = any[k] ? __builtin_ctz(any[k]) : 0, top = l->wide == 1 ? 8 : any[k] ? ilog2u(any[k]) : 1, most = (1 << top) - 1; VMap *m = NULL;
        memset(often, 0, 2 * sizeof *often << 16);
        video_values(in, f, k, 0, often);
        int odd = l->wide == 2 ? video_odd(in, f, k, often, z, top) : 0;
        if (odd && video_gain(often, often, odd) > VO_LEAST) odd = 0;                // most values never occur. Then ranks are better, and one of the few that do is a rare one
        double gain = odd ? 0 : video_gain(often, often, z);
        const int one = top > 14 && any[k] >> z == 1;    // a single value, or nearly: a plane that says how much shines through often has the greatest one everywhere
        if (odd) m = v_map_shift(odd, most), f->odd = 1;
        else if (gain > VO_LEAST || top - z > 14 || one) {
            video_values(in, f, k, 1, seen);
            int used = 0; for (int v = 0; v < 1 << 16; v++) used += seen[v] != 0;
            gain = video_gain(often, seen, z);
            if (used == 1 && top > 14) seen[0] = 1, used = 2;        // a map has two of them at least
            if (used > 1 && used <= 1 << 14 && (gain > VO_LEAST || top - z > 14 || one)) {
                m = got(calloc(1, sizeof *m));
                for (int v = 0; v < 1 << 16; v++) if (seen[v]) m->value[m->used++] = (uint16_t)v;
                v_map_set(m, -1);
            }
        }
        if (!m && z && top - z <= 14 && any[k] >> z > 1) m = v_map_shift(z, most);
        full |= !m && top > 14; tops = top > tops ? top : tops;
        const VMap *const was = k ? l->map[k - 1] : NULL;
        if (m && was && was->used == m->used && !memcmp(was->value, m->value, sizeof m->value)) free(m), f->l.map[k] = was; else f->l.map[k] = m;
        const int b = f->l.map[k] ? ilog2u((uint32_t)f->l.map[k]->used - 1) : top; if (b > bits) bits = b;
        if (SWITCH("FAST_DEBUG") && f->l.map[k]) fprintf(stderr, "plane %d has %d values, %s, %.3f bits\n", k, f->l.map[k]->used, f->l.map[k]->shift < 0 ? "ranked" : "shifted", gain);
    }
    free(often);
    int even = !(f->pad & 1); for (int k = 0; k < planes; k++) even &= !((l->at[k] | l->line[k] | l->dx[k]) & 1);
    if (full && even && l->wide == 2 && !l->w.some) {   // more bits than the video coder takes, and all in use
        video_unmap(&f->l);
        VMap *const m = v_map_shift(tops - 14, (1 << tops) - 1);
        for (int k = 0; k < planes; k++) f->l.map[k] = m;
        f->l.aside = tops - 14; bits = 14; f->sure = 0;  // (the lowest bits, which don't go through the video coder, may not be noise after all)
    }
    if (bits > 14) ok = 0;
    f->h.bits = bits; f->h.ff = v_point(bits);
    return ok;
}
// Samples that the maps don't have, among those of m frames that the coder packed: how many samples lie between one and the next, plane by plane, and what each has more than the one that was coded
static int64_t video_odds(const uint8_t *in, const VFound *f, const int64_t *from, const uint8_t *given, int m, Buf *out) {
    int64_t many = 0, i = 0, was = -1;
    for (int t = 0; t < m; t++) for (int k = 0; k < f->h.planes; k++) {
        const VPlane *const p = &f->h.p[k]; const VMap *const map = f->l.map[k];
        if (given[t] || !map) { i += (int64_t)p->W * p->H; continue; }
        for (int y = 0; y < p->H; y++) {
            const uint8_t *const g = in + from[t] + f->l.at[k] + y * f->l.line[k];
            for (int x = 0; x < p->W; x++, i++) {
                uint16_t v; memcpy(&v, g + (int64_t)x * f->l.dx[k], 2); if (f->l.w.swap) v = __builtin_bswap16(v);
                const int more = v - map->value[map->rank[v]]; if (more) put_u64(out, (uint64_t)(i - was - 1)), put_u64(out, (uint64_t)more), was = i, many++;
            }
        }
    }
    return many;
}
static void video_odds_back(Rd *r, int64_t odds, const VShape *h, const VLayout *l, const int64_t *from, int m, uint8_t *out) {
    int64_t each = 0, i = -1; for (int k = 0; k < h->planes; k++) each += (int64_t)h->p[k].W * h->p[k].H;
    for (; odds; odds--) {
        i += 1 + get_in(r, 0, each * m); const int more = (int)get_in(r, 1, 255); must(i < each * m);
        int64_t at = i % each; int k = 0; while (at >= (int64_t)h->p[k].W * h->p[k].H) at -= (int64_t)h->p[k].W * h->p[k].H, k++;
        uint8_t *const g = out + from[i / each] + l->at[k] + at / h->p[k].W * l->line[k] + at % h->p[k].W * l->dx[k];
        uint16_t v; memcpy(&v, g, 2); if (l->w.swap) v = __builtin_bswap16(v); v = (uint16_t)(v + more); if (l->w.swap) v = __builtin_bswap16(v); memcpy(g, &v, 2);
    }
}
// Those bits that the video coder doesn't take, of all samples of a frame, the padding included: the first ones at the bottom of a byte
static uint64_t video_low_mask(const VLayout *l) { return 0x0001000100010001u * (((1u << l->aside) - 1) << (l->w.swap ? 8 : 0)); }
static void video_low(const uint8_t *in, int64_t bytes, const VLayout *l, uint8_t *to) {
    const uint64_t mask = video_low_mask(l); const int z = l->aside, down = l->w.swap ? 8 : 0; int64_t i = 0; uint32_t some = 0; int has = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t x; memcpy(&x, in + i, 8); x = (x & mask) >> down;
        some |= (uint32_t)(x | x >> (16 - z) | x >> 2 * (16 - z) | x >> 3 * (16 - z)) << has & ((1u << 4 * z) - 1) << has; has += 4 * z;
        if (has == 8) *to++ = (uint8_t)some, some = 0, has = 0;
    }
    for (; i + 2 <= bytes; i += 2) { uint16_t v; memcpy(&v, in + i, 2); some |= (uint32_t)(v >> down & ((1 << z) - 1)) << has; has += z; if (has == 8) *to++ = (uint8_t)some, some = 0, has = 0; }
    if (has) *to = (uint8_t)some;
}
static void video_low_back(const uint8_t *from, int64_t bytes, const VLayout *l, uint8_t *out) {
    const uint64_t mask = video_low_mask(l); const int z = l->aside, up = l->w.swap ? 8 : 0; int64_t i = 0; uint32_t some = 0; int has = 0;
    for (; i + 8 <= bytes; i += 8) {
        if (!has) some = *from++, has = 8;
        uint64_t x; memcpy(&x, out + i, 8); const uint64_t v = some & ((1u << 4 * z) - 1); x |= (v | v << (16 - z) | v << 2 * (16 - z) | v << 3 * (16 - z)) << up & mask;
        memcpy(out + i, &x, 8); some >>= 4 * z; has -= 4 * z;
    }
    for (; i + 2 <= bytes; i += 2) { if (!has) some = *from++, has = 8; uint16_t v; memcpy(&v, out + i, 2); v |= (uint16_t)((some & ((1 << z) - 1)) << up); memcpy(out + i, &v, 2); some >>= z; has -= z; }
}
// A sample of a frame, and n of them in a row
static inline int video_at(const VLayout *l, const uint8_t *p, int k, int64_t y, int64_t x) {
    const int64_t at = l->at[k] + y * l->line[k] + x * l->dx[k];
    int v;
    if (l->w.some) v = v_sample(&l->w, p + v_in_bytes(l, at - at % l->w.some), at % l->w.some);
    else v = l->wide == 1 ? p[at] : l->w.swap ? p[at] << 8 | p[at + 1] : p[at] | p[at + 1] << 8;
    return l->map[k] ? l->map[k]->rank[v] : v;
}
static void video_row(const VLayout *l, const uint8_t *p, int k, int64_t y, int64_t x, int n, uint16_t *to) { for (int i = 0; i < n; i++) to[i] = (uint16_t)video_at(l, p, k, y, x + i); }
// Do the planes and what is left at the end of rows (pad) cover all bytes of a frame, and none of them twice? If some belonged to nothing, they would keep what stood in the memory before.
// Planes that lie in the same rows have as many of them, all equally long, so one row tells for all. What such planes take is one part of the frame, and the parts lie one behind the other. (Where samples don't have bytes of their own, they count, and not bytes)
static int video_covers(const VShape *h, const VLayout *l, int pad, int64_t size) {
    const int one = l->w.some ? 1 : l->wide; int order[V_PLANES]; int64_t end = 0;
    for (int k = 0; k < h->planes; k++) { int j = k; for (; j && l->at[order[j - 1]] > l->at[k]; j--) order[j] = order[j - 1]; order[j] = k; }
    for (int i = 0; i < h->planes;) {
        const int first = order[i], H = h->p[first].H, more = i ? 0 : pad; const int64_t at = l->at[first], line = l->line[first];
        if (at != end || line < more || line > V_PLANES * (2 << 16) + 15 || (more && (H != h->p[0].H || line != l->line[0]))) return 0;
        uint8_t *const taken = got(calloc((size_t)line + 1, 1)); int64_t all = more; int ok = 1;
        for (int b = 1; b <= more; b++) taken[line - b] = 1;
        for (; i < h->planes && l->at[order[i]] < at + line && ok; i++) {
            const int k = order[i], W = h->p[k].W, dx = l->dx[k]; uint8_t *const row = taken + (l->at[k] - at);
            if (h->p[k].H != H || l->line[k] != line || l->at[k] - at + (int64_t)(W - 1) * dx + one > line) { ok = 0; break; }
            for (int x = 0; x < W; x++) for (int b = 0; b < one; b++) ok &= !row[(int64_t)x * dx + b], row[(int64_t)x * dx + b] = 1;
            all += (int64_t)W * one;
        }
        free(taken);
        if (!ok || all != line) return 0;
        end = at + line * H;
    }
    return end == size;
}
static int video_fits(const VFound *f, int64_t n) {
    const int64_t W = f->h.p[0].W, H = f->h.p[0].H;
    int ok = f->frames > 0 && f->bytes >= 256 && f->bytes <= n && W >= 16 && H >= 16 && W <= 1 << 16 && H <= 1 << 16 && (W + 256) * (H + 8) <= 16 * f->bytes && vf_order_is(f->from, f->frames, f->bytes, n);        // as video_decode() asks for
    for (int k = 0; k < f->h.planes; k++) ok &= f->h.p[k].W > 0 && f->h.p[k].H > 0;
    const int64_t maps = (V_PLANES + 1) * (int64_t)sizeof(VMap), work = v_holds(&f->h, 1) + maps, plain = video_plain_holds(f->bytes) + maps;     // maps: tables that it may get, which the reader holds beside either
    return ok && video_covers(&f->h, &f->l, f->pad, f->l.w.some ? f->bytes / f->l.w.bytes * f->l.w.some : f->bytes) && g_held + (work > plain ? work : plain) <= g_hold_most;       // 8K with 4:4:4 is too large
}
// About how many bits the differences of n samples take: all as large as their mean, or most 0 and few large ones
static double video_run_takes(const int *r, int n) {
    int sum = 0, some = 0; for (int i = 0; i < n; i++) sum += abs(r[i]), some += r[i] != 0;
    if (!some) return 0;
    const double all = n * log2(1 + 5.4 / n * sum), few = n * log2(n) - some * log2(some) - (some < n ? (n - some) * log2(n - some) : 0) + some * log2(5.4 * sum / some);
    return all < few ? all : few;
}
// Where was each cell of 8 x 8 samples of the first plane in the frame before? By the search for exact repeats that the coder has. Where samples changed here and there, few cells are the same, so the others take the vector of one
// beside them, some times in a row
typedef struct { VMv *to; uint8_t *has; int across, down; } VMoved;
static VMoved video_moved(const uint8_t *in, const VFound *f, int t) {
    const int W = f->h.p[0].W, H = f->h.p[0].H, across = W / VQ, down = H / VQ, cells = across * down;
    const VMoved m = {got(calloc((size_t)cells, sizeof(VMv))), got(calloc((size_t)cells, 1)), across, down};
    uint16_t *const s = got(malloc((size_t)W * (size_t)H * 2 * sizeof *s)); uint8_t *const had = got(malloc((size_t)cells));
    VShape h = {.planes = 1}; h.p[0] = (VPlane){.W = W, .H = H, .st = W}; const VFrame was = {.s = {s}}, now = {.s = {s + (int64_t)W * H}};
    for (int k = 0; k < 2; k++) for (int y = 0; y < H; y++) video_row(&f->l, in + f->from[t - 1 + k], 0, y, 0, W, s + ((int64_t)k * H + y) * W);
    v_repeats(&h, &now, &was, m.to, m.has, g_threads);
    for (int turn = 0; turn < 4; turn++) {
        memcpy(had, m.has, (size_t)cells);
        for (int c = 0; c < cells; c++) {
            const int x = c % across, by = had[c] ? 0 : x && had[c - 1] ? -1 : c >= across && had[c - across] ? -across : x + 1 < across && had[c + 1] ? 1 : c + across < cells && had[c + across] ? across : 0;
            if (by) m.has[c] = 1, m.to[c] = m.to[c + by];
        }
    }
    free(s); free(had);
    return m;
}
enum { VIDEO_RUN = 32 };                                 // samples that are looked at in one place
static int video_narrow(const VFound *f) { return f->h.p[0].W <= VIDEO_RUN; }      // then that says nothing
// What a frame would take, about: from short runs of samples in all of them, by the samples around each or by the same place in the frame before, whichever is better there. moves: or where that was before, in
// a few of the frames
static double video_guess(const uint8_t *in, const VFound *f, int moves) {
    enum { RUN = VIDEO_RUN, RUNS = 1024 };
    const VLayout *const l = &f->l; int64_t upto[V_PLANES], all = 0; double bits = 0; uint64_t x = 0; int runs = 0, of = 0; VMoved moved = {0}; const int pairs = moves && f->frames > 5 ? 4 : f->frames - 1;
    for (int k = 0; k < f->h.planes; k++) upto[k] = all += (int64_t)f->h.p[k].W * f->h.p[k].H;
    for (int i = 0; i < RUNS; i++) {
        x += 0x9E3779B97F4A7C15u; const uint64_t a = (x ^ x >> 31) * 0xBF58476D1CE4E5B9u, b = (a ^ a >> 29) * 0x94D049BB133111EBu;
        const int64_t place = (int64_t)((a >> 32) * (uint64_t)all >> 32); int k = 0; while (place >= upto[k]) k++;
        const VPlane *const p = &f->h.p[k], *const o = &f->h.p[0]; if (p->W < RUN + 1 || p->H < 2) continue;
        const int t = 1 + (int)((2 * ((int64_t)i * pairs / RUNS) + 1) * (f->frames - 1) / (2 * pairs)), with = k && o->W == p->W && o->H == p->H; int e[2][3][RUN];      // with: colors that lie where the first plane does, may differ less from that
        const int64_t row = 1 + (int64_t)((b >> 32) * (uint64_t)(p->H - 1) >> 32), col = (int64_t)((b & 0xffffffff) * (uint64_t)(p->W - RUN) >> 32);
        if (moves && t != of) free(moved.to), free(moved.has), moved = video_moved(in, f, t), of = t;
        int64_t then = row, there = col; int ways = 2;
        if (moved.down) {
            const int64_t x = ((col + RUN / 2) << p->sx) / VQ, y = (row << p->sy) / VQ, c = least(y, moved.down - 1) * moved.across + least(x, moved.across - 1);
            then += moved.to[c].y >> p->sy; there += moved.to[c].x >> p->sx; ways += moved.has[c] && then >= 0 && then < p->H && there >= 0 && there + RUN < p->W;
        }
        for (int q = 0; q <= with; q++) {
            uint16_t is[RUN + 1], up[RUN + 1], was[RUN + 1]; const int j = q ? 0 : k;
            video_row(l, in + f->from[t], j, row, col, RUN + 1, is); video_row(l, in + f->from[t], j, row - 1, col, RUN + 1, up); video_row(l, in + f->from[t - 1], j, row, col, RUN + 1, was);
            for (int m = 0; m < RUN; m++) {
                const int v = is[m + 1], le = is[m], u = up[m + 1], g = le + u - up[m], low = le < u ? le : u, high = le < u ? u : le;
                e[q][0][m] = v - (g < low ? low : g > high ? high : g); e[q][1][m] = v - was[m + 1];
            }
            if (ways == 3) { video_row(l, in + f->from[t - 1], j, then, there, RUN + 1, was); for (int m = 0; m < RUN; m++) e[q][2][m] = is[m + 1] - was[m + 1]; }
        }
        double least = 1e30;
        for (int w = 0; w < ways; w++) {
            double c = video_run_takes(e[0][w], RUN);
            if (with) { int less[RUN]; for (int m = 0; m < RUN; m++) less[m] = e[0][w][m] - e[1][w][m]; const double other = video_run_takes(less, RUN); if (other < c) c = other; }
            if (c < least) least = c;
        }
        bits += least; runs++;
    }
    free(moved.to); free(moved.has);
    return runs ? bits / runs / RUN / 8 * (double)all : 0;
}
typedef struct { double guess, quick, all, near; } VLook;        // of a frame: about what a film takes, zstd at its fastest, and all its bytes. near: what the film takes of a small part, against the path for pictures
// No part shows what comes again from far away, or what sorting all of it makes of flat areas. But then zstd at its fastest saves much, too. If the film takes less than a fifth of the data: does zstd save so
// much of what the film saves, counted in bits? film: what it takes of a frame.
// VIDEO_NEARLY by the guess: then the usual paths have the first turn. They won for 18 of 20 such films. For the other two video_or() tries the film then.
// VIDEO_HALF by what the film took in the end: then they have a turn as well. They won for 73 of 91 such ones. (All counts from here on are for 279 to 298 clips of up to 16 MB, of two scenes from nature, one of a person, a
// drawn film, and made-up ones where text, drawings and photos move)
#define VIDEO_NEARLY 0.8
#define VIDEO_HALF 0.5
static int video_repeats(const VLook *look, double film, double much) { return film * 5 < look->all && log(look->all / look->quick) > much * log(look->all / film); }
// Much that isn't video looks like it to the finder: tables, code, sets of small pictures, all with rows that are equally long. There the same bytes come again, and zstd at its fastest makes far less of a
// frame than a film would take: for 243 clips and films the guess was at most 1.3 times as much as it, and for 37 of 45 other files, that the finder took for films, 1.6 to 10 times.
// It refuses photos that move as a whole, too, since the guess doesn't see that (13 made-up clips). Those come second, see video_worth()
// given, as: the data as the usual paths get it. If the colors were made from fewer samples, `in` holds those, and zstd makes far less of them
static int video_hopeless(const uint8_t *in, const VFound *f, const uint8_t *given, const VFound *as, VLook *look) {
    if (f->frames < 2) return 1;                      // nothing to compare
    enum { MOST = 4 << 20 };
    const int a = f->frames / 2; int b = a + 1; while (b < f->frames && as->from[b] + as->bytes - as->from[a] <= MOST) b++;
    const double guess = video_guess(in, f, 0) + (double)v_aside(&f->l, f->bytes), quick = (double)quick_size(given + as->from[a], as->from[b - 1] + as->bytes - as->from[a]) / (b - a);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "frames of %lld bytes, %d x %d, %d of them: about %.0f as video, and %.0f at the fastest\n", (long long)f->bytes, f->h.p[0].W, f->h.p[0].H, f->frames, guess, quick);
    look->guess = guess; look->quick = quick; look->all = (double)as->bytes;
    return guess > 1.4 * quick + (double)f->bytes / 256 + 100;
}
// If that doesn't tell, a part of some frames is packed both ways: from a place such that half of all change is where more changes. If the usual paths are better there, they may still be worse for all that
// stands still, and then a second part counts as well, from where half of the detail is.
enum { VB_TIMES = 5, VB_PLACES = 9, VB_ALL = VB_TIMES * VB_PLACES };
static int vb_middle(const double *w) {                  // -1 if all are 0
    int at[VB_ALL]; double all = 0, so_far = 0;
    for (int i = 0; i < VB_ALL; i++) { int j = i; for (; j && w[at[j - 1]] > w[i]; j--) at[j] = at[j - 1]; at[j] = i; all += w[i]; }
    for (int i = 0; i < VB_ALL && all > 0; i++) if ((so_far += w[at[i]]) * 2 >= all) return at[i];
    return -1;
}
enum { VIDEO_GROUP = 64, VIDEO_GROUP_LONG = 256 };       // the frames of a group: video_group()
typedef struct { double film, usual; int all, far; } VPart;       // what a frame takes, on average over a group; all: were all of the usual paths tried? far: they are far better
// What the lowest bits of T frames take that the video coder doesn't, in bytes for each: nothing in planes where they are always the same. So it is in the fourth channel of RGBA, which made the film 4 to 10% too large in the trial
static double video_low_takes(const uint8_t *x, int T, int64_t bytes, const VShape *h, const VLayout *o) {
    double bits = 0;
    for (int k = 0; k < h->planes; k++) {
        const int64_t m = (int64_t)h->p[k].W * h->p[k].H; int64_t many[4] = {0};
        for (int t = 0; t < T; t++) { const uint8_t *const p = x + t * bytes + o->at[k] + o->w.swap; for (int64_t i = 0; i < m; i++) many[p[2 * i] & ((1 << o->aside) - 1)]++; }
        for (int v = 0; v < 4; v++) if (many[v]) bits += (double)many[v] * log2((double)(m * T) / (double)many[v]);
    }
    return bits / 8 / T;
}
// A part of T frames. paths: 0 for the one for pictures only, 1 for all of them unless that one is better already, and 2 for all. hidden: what the colors were made from, if it's known
static VPart video_part(const uint8_t *in, const VFound *f, int T, int W, int H, int place, int paths, int depth, const Lattice *hidden) {
    const VShape *const h = &f->h; const VLayout *const l = &f->l; const int unit = l->w.some ? l->w.packed ? 16 / l->w.some * l->w.bytes : 16 : 0, one = unit || h->planes == 1 || l->dx[0] > l->wide, other = !l->aside && (unit || l->w.swap || video_maps(l));
    const int t0 = (int)((int64_t)(place / VB_PLACES) * (f->frames - T) / (VB_TIMES - 1)), x0 = (h->p[0].W - W) * (place % 3) / 2 & ~1, y0 = (h->p[0].H - H) * (place / 3 % 3) / 2 & ~1, group = f->frames < VIDEO_GROUP ? f->frames : VIDEO_GROUP;
    const int colors = one ? (int)(l->line[0] / h->p[0].W) / l->wide : 1, pictured = !unit && colors <= 4 && (one || !h->p[h->planes - 1].sx);
    if (!paths && !pictured) return (VPart){0};
    int size[V_PLANES][2]; VLayout o = {.wide = l->wide, .aside = l->aside, .w.swap = l->aside && l->w.swap}; int64_t bytes = 0, *const from = got(malloc((size_t)(2 * T + 1) * sizeof *from)), *const at = from + T;
    for (int k = 0; k < h->planes; k++) {
        if (l->aside) o.map[k] = l->map[k];              // both ways get whole samples then, since what is put aside may not be noise after all
        const VPlane *const p = &h->p[k];
        size[k][0] = p->sx ? (W + 1) / 2 : W; size[k][1] = p->sy ? (H + 1) / 2 : H;
        o.at[k] = bytes; o.dx[k] = l->wide; o.line[k] = (int64_t)size[k][0] * l->wide; bytes += o.line[k] * size[k][1];
    }
    // What lies between frames shifts the rows, and the colors in turn. Then the usual paths may lose what they gain where all rows line up (twice as much with colors made from fewer ones), so some of it stays: as much as tells
    // whether they line up
    enum { SHIFT = 48 }; int *const more = got(calloc((size_t)T, sizeof *more)); uint8_t *const given = got(malloc((size_t)T));
    for (int t = 1; t < T; t++) { const int64_t a = f->from[t0 + t - 1] + f->bytes, line = v_in_bytes(l, l->line[0]), over = (f->from[t0 + t] - a) % line; more[t] = (int)(over < 2 * SHIFT ? over : over % SHIFT + SHIFT); }
    uint8_t *const x = got(calloc((size_t)(bytes + 2 * SHIFT) * (size_t)T + 32, 1)), *to = x;
    for (int t = 0; t < T; t++) for (int k = 0; k < h->planes; k++) {
        const VPlane *const p = &h->p[k];
        for (int y = 0; y < size[k][1]; y++) {
            if (other) { uint16_t s[1024]; video_row(l, in + f->from[t0 + t], k, y + (y0 >> p->sy), x0 >> p->sx, size[k][0], s); for (int i = 0; i < size[k][0]; i++) for (int b = 0; b < l->wide; b++) *to++ = (uint8_t)(s[i] >> 8 * b); continue; }
            const uint8_t *const g = in + f->from[t0 + t] + l->at[k] + (int64_t)(y + (y0 >> p->sy)) * l->line[k] + (int64_t)(x0 >> p->sx) * l->dx[k];
            for (int i = 0; i < size[k][0]; i++) for (int b = 0; b < l->wide; b++) *to++ = g[(int64_t)i * l->dx[k] + b];
        }
    }
    for (int t = 0; t < T; t++) from[t] = t * bytes;
    const VShape c = v_shape(h->planes, h->bits, size);
    VOut v = {0}; Buf b = {0}; int64_t first = bytes;       // first: how long the first frame is for the usual paths
    const double low = l->aside ? video_low_takes(x, T, bytes, &c, &o) : 0;
    v_encode(x, from, &c, &o, bytes, T, T, &v, at, given, paths ? depth : -1, g_threads);
    const double begins = (double)at[1] + low, goes_on = (double)(at[T] - at[1]) / (T - 1) + low;
    if (one) {                                           // all planes in the same rows: as they are, and of words whole ones
        const int64_t line = v_in_bytes(l, l->line[0]), wide = unit ? line * W / h->p[0].W / unit * unit : line / h->p[0].W * W, skip = unit ? line * x0 / h->p[0].W / unit * unit : line / h->p[0].W * x0;
        to = x; first = H * wide;
        for (int t = 0; t < T; t++) {
            memcpy(to, in + f->from[t0 + t] - more[t], (size_t)more[t]); to += more[t];
            for (int y = 0; y < H; y++, to += wide) memcpy(to, in + f->from[t0 + t] + (y + y0) * line + skip, (size_t)wide);
        }
    } else {
        int64_t all = 0; for (int t = 1; t < T; t++) all += more[t];
        for (int t = T - 1; t > 0 && all; t--) {
            memmove(x + from[t] + all, x + from[t], (size_t)bytes); all -= more[t]; to += more[t];
            memcpy(x + from[t] + all, in + f->from[t0 + t] - more[t], (size_t)more[t]);
        }
    }
    // Of the usual paths, the one for pictures costs a tenth of trying them all, and it may be far better already. (Videos had at most 1.12 times as much as it makes, and 1.26 times as much as the best path)
    const double least = bytes < 98304 ? (double)bytes * 500 / 98304 : 500;                 // a frame has weights and distributions of its own
    double picture = 0;
    if (pictured) {
        const VTold was = v_told(); const int64_t samples = (to - x) / l->wide; GridCfg g = {.W = W, .C = colors, .sb = l->wide, .S = samples >> 18 ? (int)(samples >> 18) : 1};       // in the same parts on any number of threads: small ones made it 2.5% larger
        if (colors > 1) { GridCfg flat = g; flat.W *= colors; flat.C = 1; if (grid_fits(x, to - x, flat, 4096) < grid_fits(x, to - x, g, 4096)) g = flat; }      // the finder may have another idea of a pixel than the usual paths, as where each byte comes twice
        g_trial = 1; g_need = 0;
        grid_encode(x, to - x, g, &b);
        v_tell(was); picture = (double)(b.n + 1) / T; b.n = 0;
        if (hidden) {                                    // (from so few pixels, the lattice isn't found well enough)
            Lattice same = *hidden;
            if (lattice_code(&same, x, W, (int64_t)H * T, 1, &b) && (double)b.n < picture * T) picture = (double)b.n / T;
            b.n = 0;
        }
    }
    // The first frame takes more than those after it, in either way, since those may repeat parts of it. It counts as often as in a group
    VPart is = {.film = paths ? (begins + (group - 1) * goes_on) / group : goes_on, .usual = picture, .far = picture > 0 && goes_on > 1.2 * picture + least};
    is.all = picture <= 0 || (!is.far && (paths == 2 || (paths && is.film < 1.02 * picture)));
    if (is.all) {
        v_usual(x, to - x, depth, INT64_MAX, &b); const double together = (double)b.n; double alone = together / T; b.n = 0;
        // Do the frames share much? If not, as those of cameras, all take as much as the first one, which spares a quarter of the work. The film tells it, or zstd at its fastest, which looks back half a MiB
        if (goes_on < 0.75 * begins || quick_size(x, to - x) < 0.95 * T * (double)quick_size(x, first)) { v_usual(x, first, depth, INT64_MAX, &b); alone = (double)b.n < together ? (double)b.n : together; }
        const double next = (together - alone) / (T - 1), all = (alone + (group - 1) * next) / group;
        if (picture <= 0 || all < is.usual) is.usual = all;
        if (alone < begins) is.film = (alone + (group - 1) * goes_on) / group;             // a frame may be packed so in a film, too
        is.far = is.film > 1.4 * all + least;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "the usual paths make %.0f of the first frame, and %.0f of each one after it\n", alone, next);
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "video or not: %.0f and %.0f, %.0f as a picture, so %.0f against %.0f for a part of a frame of %lld, %d x %d from %d, %d in frame %d\n", begins, goes_on, picture, is.film, is.usual, (long long)(to - x) / T, W, H, x0, y0, t0);
    free(x); free(v.p); free(b.p); free(from); free(more); free(given);
    return is;
}
// Were the three colors of each pixel made from others (lattice.h)? The usual paths use it if all pixels lie one behind the other, or most of them. It's looked for where they would look, so that it comes out as there
static int video_hidden(const uint8_t *in, int64_t n, const VFound *f, Lattice *hidden) {
    const VLayout *const l = &f->l; const int W = f->h.p[0].W, last = f->frames - 1; int same = 0;
    if (f->h.planes != 3 || l->wide != 1 || l->dx[0] != 3 || l->line[0] != 3 * (int64_t)W || W > GRID_WIDEST) return 0;
    for (int t = 0; t <= last; t++) same += (f->from[last] - f->from[t]) % 3 == 0;
    const int64_t at = f->from[last] % (3 * W), pixels = (n - at) / (3 * W) * W;
    return same * 10 >= f->frames * 9 && lt_find(in + at, pixels, W, hidden) && lt_reduce(in + at, pixels, W, hidden);
}
enum { VIDEO_WHOLE = 16 << 20 };                         // data that isn't longer may be packed both ways
#define VIDEO_OPEN 0.95                                  // from here on the small part leaves it open: the usual paths won for 8 of 10 clips. Below it they did for 110 of 279, and all but 2 of these are found when the film is packed
#define VIDEO_OPEN_COLORS 0.9                            // the same for data that is too large to be packed both ways, if the colors of a pixel lie side by side. They may have been made from fewer samples, and only a larger part tells that
// Whether a film is better: 0 for no, 1 for yes, and 2 if it's better to pack all of it and see (`whole`)
static int video_better(const uint8_t *in, int64_t n, const VFound *f, int depth, int whole, VLook *look) {
    const VPlane *const p = &f->h.p[0]; const VLayout *const l = &f->l; const int large = f->bytes / ((int64_t)p->W * p->H) * 3 * 1024 * 512 * 16 < n ? 2 : 1;
    const int W = p->W < 512 * large ? p->W : 512 * large, H = p->H < 256 * large ? p->H : 256 * large; double change[VB_ALL] = {0}, detail[VB_ALL];
    int T = 3 * 512 * 256 * large * large / (W * H); T = T > VIDEO_GROUP ? VIDEO_GROUP : T; if (T > f->frames) T = f->frames;       // of small frames more
    for (int i = 0; i < VB_ALL; i++) {
        const int t = (int)((int64_t)(i / VB_PLACES) * (f->frames - T) / (VB_TIMES - 1)), x = (p->W - W) * (i % 3) / 2 & ~1, y = (p->H - H) * (i / 3 % 3) / 2 & ~1; int s = 0, z = 0;
        for (int a = 0; a < 16; a++) for (int b = 0; b < 16; b++) {
            const int row_ = y + (a * H + a * 5 % 16 * H / 16) / 16, col_ = x + (b * W + a * 7 % 16 * W / 16) / 16, row = row_ ? row_ : 1, col = col_ ? col_ : 1; const uint8_t *const o = in + f->from[t];
            const int v = video_at(l, o, 0, row, col), le = video_at(l, o, 0, row, col - 1), up = video_at(l, o, 0, row - 1, col), g = le + up - video_at(l, o, 0, row - 1, col - 1), low = le < up ? le : up, high = le < up ? up : le;
            z += abs(v - (g < low ? low : g > high ? high : g));
            s += abs(v - video_at(l, in + f->from[t + 1], 0, row, col));
        }
        change[i] = log2(1 + 5.4 / 256 * s); detail[i] = log2(1 + 5.4 / 256 * z);          // about what such differences take
    }
    const int most = vb_middle(detail), other = most < 0 ? VB_ALL / 2 : most, first = vb_middle(change), place[2] = {first < 0 ? other : first, other};
    // First a smaller part, which is enough where the path for pictures is far better, as in stacks of them from scanners (1.6 to 2.6 times as much). Where the lowest bits are put aside, another of the usual paths is the best one
    // mostly, so that it tells nothing
    Lattice hidden;
    const VPart part = l->aside ? video_part(in, f, T, W, H, place[0], 1, depth, NULL) : video_part(in, f, f->frames < 3 ? f->frames : 3, W < 256 ? W : 256, H < 128 ? H : 128, place[0], 0, depth, whole && video_hidden(in, n, f, &hidden) ? &hidden : NULL);
    if (part.far) return 0;
    look->near = part.usual > 0 ? part.film / part.usual : 0;
    if (whole) return 2;
    if (!l->aside && look->near < (l->dx[0] < 3 * l->wide ? VIDEO_OPEN : VIDEO_OPEN_COLORS) && !video_repeats(look, look->guess, VIDEO_HALF)) return 1;
    // Then a larger one with all paths, which takes a third to a half as long as packing the film
    VPart is[2] = {l->aside ? part : video_part(in, f, T, W, H, place[0], 1, depth, NULL), {0, 0, 1, 0}};
    if (is[0].far) return 0;
    if (is[0].film >= 0.98 * is[0].usual && first >= 0 && first != other) for (int paths = 0; paths < 3 && is[1].usual <= 0; paths += 2) is[1] = video_part(in, f, T, W, H, other, paths, depth, NULL);       // (0: some have no path for pictures)
    while (is[0].film + is[1].film < 1.02 * (is[0].usual + is[1].usual)) {      // (weights and distributions are sent for so little here that it can only be better than this)
        const int k = !is[0].all ? 0 : !is[1].all ? 1 : 2; if (k == 2) return 1;
        is[k] = video_part(in, f, T, W, H, place[k], 2, depth, NULL);
        if (is[k].far && !k) return 0;
    }
    return 0;
}
// How many frames a group should have. The first one takes more than the others: about as much for camera clips with much in motion, two times as much where most stands still, and more than ten
// times on a screen. So that this isn't more than 1% of the whole, groups are longer then. Both are estimated from samples of the first plane: by those around each in the frame, and by the
// same place in the frame before.
static int video_group(const uint8_t *in, const VFound *f) {
    enum { RUN = 64 };
    const VPlane *const p = &f->h.p[0]; const VLayout *const l = &f->l; const int pairs = f->frames - 1 < 32 ? f->frames - 1 : 32;
    if (p->W < RUN + 2) return VIDEO_GROUP;
    double bits[2] = {0, 0}; uint64_t x = 0;
    for (int k = 0; k < pairs; k++) {
        const int t = (int)((int64_t)k * (f->frames - 1) / pairs);
        for (int i = 0; i < 128; i++) {
            x += 0x9E3779B97F4A7C15u;
            const int64_t y = 1 + (int64_t)((x >> 32) * (uint64_t)(p->H - 1) >> 32), c = (int64_t)((x * 0x5851F42D4C957F2Du >> 32) * (uint64_t)(p->W - RUN - 1) >> 32);
            uint16_t was[RUN + 1], is[RUN + 1], above[RUN + 1]; int s = 0, z = 0;
            video_row(l, in + f->from[t], 0, y, c, RUN + 1, was); video_row(l, in + f->from[t + 1], 0, y, c, RUN + 1, is); video_row(l, in + f->from[t + 1], 0, y - 1, c, RUN + 1, above);
            for (int j = 1; j <= RUN; j++) {
                const int v = is[j], a = is[j - 1], u = above[j], g = a + u - above[j - 1], low = a < u ? a : u, high = a < u ? u : a;
                s += abs(v - (g < low ? low : g > high ? high : g)); z += abs(v - was[j]);
            }
            bits[0] += log2(1 + 5.4 / RUN * s); bits[1] += log2(1 + 5.4 / RUN * z);          // what values with such differences take, about: 2 e times the mean one
        }
    }
    if (bits[1] <= 0) return VIDEO_GROUP_LONG;           // nothing changes at all
    const double first = 1.2 * bits[0], more = first - bits[1];                               // (the estimate is as much too low)
    const int group = more * 100 > bits[1] * VIDEO_GROUP_LONG ? VIDEO_GROUP_LONG : (int)(more * 100 / bits[1]);
    return group > VIDEO_GROUP ? group : VIDEO_GROUP;
}
// Whatever was found: if zstd at its fastest makes as little of some of them in a row, then these are no frames. (Of 172 blocks of real videos it made 1.26 to 45 times as much)
static int video_likely(const uint8_t *in, const VFound *f, const int64_t *from, const int64_t *at, int frames) {
    const int64_t some = least(f->bytes * frames / 8, 8 << 20); const int a = frames / 2; int b = a + 1;
    while (b < frames && (b - a + 1) * f->bytes <= some) b++;
    const int64_t quick = quick_size(in + from[a], from[b - 1] + f->bytes - from[a]);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "frames %d to %d of %d: %lld bytes, and %lld at the fastest\n", a, b, frames, (long long)(at[b] - at[a]), (long long)quick);
    return at[b] - at[a] + (b - a) * v_aside(&f->l, f->bytes) < quick + 1000;
}
// What was found may be frames, or one picture, of which these are parts. Then it doesn't help to have seen the one before. All samples with one color at each place, so in the middle of them, a part of three frames tells
static int video_goes_on(const uint8_t *in, const VFound *f) {
    enum { SIDE = 384 };
    const VLayout *const l = &f->l; const int T = f->frames < 3 ? f->frames : 3, W = f->h.p[0].W < SIDE ? f->h.p[0].W : SIDE, H = f->h.p[0].H < SIDE ? f->h.p[0].H : SIDE, x0 = (f->h.p[0].W - W) / 2 & ~1, y0 = (f->h.p[0].H - H) / 2 & ~1;
    const int size[V_PLANES][2] = {{W, H}}, bits = f->h.bits < 14 ? f->h.bits : 14; const VShape h = v_shape(1, bits, size); const VLayout o = {.line = {2 * W}, .dx = {2}, .wide = 2}; const int64_t bytes = 2 * (int64_t)W * H;
    uint16_t *const x = got(calloc((size_t)(bytes * T) + 64, 1)); int64_t from[3], at[4]; uint8_t given[3]; VOut v = {0};
    for (int t = 0; t < T; t++) {
        from[t] = t * bytes; uint16_t *const to = x + (int64_t)t * W * H;
        for (int y = 0; y < H; y++) video_row(l, in + f->from[(f->frames - T) / 2 + t], 0, y + y0, x0, W, to + (int64_t)y * W);
        for (int64_t i = 0; i < (int64_t)W * H; i++) to[i] = (uint16_t)(to[i] >> (f->h.bits - bits) & ((1 << bits) - 1));
    }
    v_encode((const uint8_t *)x, from, &h, &o, bytes, T, T, &v, at, given, -1, g_threads); free(x); free(v.p);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "frames or one picture? %lld for the first one, and %.0f for each after it\n", (long long)at[1], (double)(at[T] - at[1]) / (T - 1));
    return (double)(at[T] - at[1]) < 0.97 * (double)at[1] * (T - 1);
}
// Does it take less with a plane for each place of a cell than by the path for pictures? Four parts of it tell. That path has rows as they are, or two of them in one, so that colors lie under each other. It's better where
// noise is larger than the difference between the colors, and for sensors whose cells are turned, with green in every second row
static int video_cells(const uint8_t *in, const VFound *f) {
    enum { PARTS = 4, SIDE = 256, DOWN = 512 };
    const VLayout *const l = &f->l; const int R = 2 * f->h.p[0].W, rows = 2 * f->h.p[0].H, W = R < SIDE ? R : SIDE, H = rows < DOWN ? rows : DOWN, wide = l->wide; const int64_t m = (int64_t)W * H * wide; int64_t cells = 0, one = 0, two = 0;
    const int size[V_PLANES][2] = {{W / 2, H / 2}, {W / 2, H / 2}, {W / 2, H / 2}, {W / 2, H / 2}}; const VShape h = v_shape(4, f->h.bits, size); VLayout o = {.wide = wide};
    for (int k = 0; k < 4; k++) {
        const int64_t half = l->line[0] / 2, unit = l->w.some ? 1 : wide;
        o.at[k] = ((l->at[k] >= half ? W : 0) + (l->at[k] % half >= unit)) * wide; o.line[k] = 2 * (int64_t)W * wide; o.dx[k] = 2 * wide;
    }
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(+ : cells, one, two)
    for (int part = 0; part < PARTS; part++) {
        uint8_t *const x = got(calloc((size_t)m + 64, 1)); uint16_t s[SIDE / 2]; const int x0 = (f->h.p[0].W - W / 2) * (2 * (part * 2 % PARTS + part / 2) + 1) / (2 * PARTS), y0 = (f->h.p[0].H - H / 2) * (2 * part + 1) / (2 * PARTS);
        for (int k = 0; k < 4; k++) for (int y = 0; y < H / 2; y++) {
            video_row(l, in + f->from[0], k, y + y0, x0, W / 2, s);
            for (int i = 0; i < W / 2; i++) for (int b = 0; b < wide; b++) x[o.at[k] + y * o.line[k] + (int64_t)i * o.dx[k] + b] = (uint8_t)(s[i] >> 8 * b);
        }
        const int64_t from = 0; int64_t at[2]; uint8_t given; VOut v = {0}; Buf b = {0}; const VTold was = v_told();
        v_encode(x, &from, &h, &o, m, 1, 1, &v, at, &given, -1, 1); cells += v.n; free(v.p);
        v_tell((VTold){.trial = 1, .most = INT64_MAX, .hold_most = INT64_MAX});
        grid_encode(x, m, (GridCfg){.W = W, .C = 1, .sb = wide, .S = 1}, &b); one += b.n; b.n = 0;
        grid_encode(x, m, (GridCfg){.W = W, .C = 2, .sb = wide, .S = 1}, &b); two += b.n;
        v_tell(was); free(b.p); free(x);
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "one picture in cells: %lld, and %lld or %lld by the path for pictures, for %d parts of %lld bytes\n", (long long)cells, (long long)one, (long long)two, PARTS, (long long)m);
    return cells <= one && cells <= two;
}
// ---------------------------------------------------------------- colors that were made from fewer samples (hidden.h)
// The film that they were made from takes the place of each frame, and all else stays as it is: a smaller file, which is packed like any other. It's restored at the end of the place that the larger one
// has. From there on each frame is brought to its place, the first one first: what is still needed always lies behind that, so it takes no memory besides.
enum { VIDEO_HIDDEN = V_PLANES + 1, HC_ROWS = 64 };      // instead of the number of planes. How many rows a thread makes at a time
typedef struct { uint32_t *at; uint8_t *is; int n, room; } HcOdd;       // the bytes of a frame that the colors made from it don't give: where, and what they are
typedef struct VMade { HcFilm h; VFound f; uint8_t *x; int64_t n; HcOdd *odd; } VMade;           // the smaller film: x with n bytes, of which f are the frames. odd: for each of them, or NULL
static void video_unmake(VMade *m) {
    if (!m) return;
    for (int i = 0; m->odd && i < m->f.frames; i++) free(m->odd[i].at), free(m->odd[i].is);
    free(m->odd); free(m->x); video_free(&m->f); free(m);
}
static int video_odd_same(const HcOdd *o) { return o->n && o->n == o[-1].n && !memcmp(o->at, o[-1].at, (size_t)o->n * sizeof *o->at) && !memcmp(o->is, o[-1].is, (size_t)o->n); }       // as in the frame before
static VShape hc_shape(const HcFilm *h) { int size[V_PLANES][2] = {{h->W, h->H}}; for (int k = 1; k < V_PLANES; k++) size[k][0] = hc_cells(h->W, h->sx), size[k][1] = hc_cells(h->H, h->sy); return v_shape(3 + hc_ninth(h), 8, (const int (*)[2])size); }
static VLayout hc_layout(const HcFilm *h) {
    const int64_t cells = hc_cells(h->W, h->sx), first = hc_first(h), all = cells * hc_cells(h->H, h->sy); VLayout l = {.wide = 1};
    for (int k = 0; k < 3 + hc_ninth(h); k++) l.at[k] = k ? first + (k - 1) * all : 0, l.line[k] = k ? cells : h->W + h->pad, l.dx[k] = 1;
    return l;
}
// How many bytes may colors come out otherwise that were made from fewer samples? What was made from half as many takes half as much, about. With each of these bytes for one, more than 0.6 of all that is never worth it
static double video_odd_most(const uint8_t *in, const VFound *f) { return 0.6 * (0.2 * (double)quick_size(in + f->from[0], f->bytes) + video_guess(in, f, 0) * (f->frames - 1)); }
// The film that f's colors were made from, or NULL. exact: with what comes out otherwise, and with all that lies between the frames. If not: only the frames
static VMade *video_made(const uint8_t *in, int64_t n, const VFound *f, int exact) {
    if (f->frames < 2 || f->mosaic || SWITCH("COLORS_AS_THEY_ARE")) return NULL;
    HcBack *const t = got(malloc(sizeof *t)); VMade *const v = got(calloc(1, sizeof *v)); const HcFilm *const h = &v->h; const int frames = f->frames; const int64_t *const from = f->from;
    if (!hc_find(in, f, &v->h, t, video_odd_most) || hc_size(h) >= f->bytes) { free(t); free(v); return NULL; }
    const int64_t m = hc_size(h); int64_t end = 0;
    VFound *const g = &v->f; *g = (VFound){.h = hc_shape(h), .l = hc_layout(h), .bytes = m, .frames = frames, .pad = h->pad, .sure = f->sure, .kind = "hidden", .from = got(malloc((size_t)(frames + 1) * sizeof *g->from))};
    for (int i = 0; i < frames; i++) { g->from[i] = end + (exact ? from[i] - (i ? from[i - 1] + f->bytes : 0) : 0); end = g->from[i] + m; }
    v->n = end + (exact ? n - from[frames - 1] - f->bytes : 0);
    uint8_t *const x = v->x = got(malloc((size_t)v->n + 32)); if (exact) v->odd = got(calloc((size_t)frames, sizeof *v->odd));
    if (exact) memcpy(x + end, in + from[frames - 1] + f->bytes, (size_t)(v->n - end));
#pragma omp parallel num_threads(g_threads)
    {
        int32_t *const add = got(malloc((size_t)(h->W + 2) * 3 * sizeof *add)); uint8_t *const back = got(malloc((size_t)f->bytes));
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < frames; i++) {
            const uint8_t *const o = in + from[i]; uint8_t *const to = x + g->from[i];
            hc_frame_in(h, t, o, to, NULL);
            if (!exact) continue;
            const int64_t gap = i ? from[i - 1] + f->bytes : 0; HcOdd *const q = v->odd + i; memcpy(to - (from[i] - gap), in + gap, (size_t)(from[i] - gap));
            hc_part_out(h, to, back, 0, h->H, add);
            for (int64_t p = 0; p < f->bytes; p += 256) {
                const int64_t e = p + 256 < f->bytes ? p + 256 : f->bytes; if (!memcmp(o + p, back + p, (size_t)(e - p))) continue;
                for (int64_t j = p; j < e; j++) if (o[j] != back[j]) {
                    if (q->n == q->room) q->room = q->room * 2 + 256, q->at = got(realloc(q->at, (size_t)q->room * sizeof *q->at)), q->is = got(realloc(q->is, (size_t)q->room));
                    q->at[q->n] = (uint32_t)j; q->is[q->n++] = o[j];
                }
            }
        }
        free(add); free(back);
    }
    free(t);
    int64_t odds = 0; for (int i = 0; i < frames && exact; i++) if (!i || !video_odd_same(v->odd + i)) odds += v->odd[i].n;
    // Each of the others takes about a byte (0.35 to 1.5). A first frame takes at least a fifth of what zstd makes of it at its fastest, and that is all where nothing moves
    const double gain = odds ? 0.2 * (double)(quick_size(in + from[0], f->bytes) - quick_size(x + g->from[0], m)) + (video_guess(in, f, 0) - video_guess(x, g, 0)) * (frames - 1) : 1;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "hidden colors: %lld bytes come out otherwise, and the film takes about %.0f less\n", (long long)odds, gain);
    if ((double)odds >= gain || !video_fits(g, v->n)) { video_unmake(v); return NULL; }
    return v;
}
static void hc_table_put(Buf *b, const int32_t *a, int n) { for (int i = 0; i < n; i++) put_u64(b, zigzag(a[i] - (i ? a[i - 1] : 0))); }
static void hc_table_get(Rd *r, int32_t *a, int n, int room, int low) {          // where there is no entry, the last one stands
    const int64_t most = (int64_t)HC_Y / 2 << low; int64_t v = 0;     // three of these numbers together have 32 bits at the most
    for (int i = 0; i < room; i++) { if (i < n) { v += unzigzag(get_in(r, 0, 4 * most)); must(v >= -most && v < 2 * most); } a[i] = (int32_t)v; }
}
// What makes f of the smaller film, which has to follow. What is held for it is counted until the caller takes that back
static void video_made_out(const VFound *f, Buf *out, int depth) {
    const HcFilm *const h = &f->made->h; const HcOdd *const odd = f->made->odd;
    put_u64(out, PATH_VIDEO); put_u64(out, VIDEO_HIDDEN); put_u64(out, (uint64_t)(h->sx * 2 + h->sy)); put_u64(out, (uint64_t)(h->fill + 1));
    put_u64(out, (uint64_t)h->W); put_u64(out, (uint64_t)h->H); put_u64(out, (uint64_t)h->bytes); put_u64(out, (uint64_t)h->pad); put_u64(out, (uint64_t)h->line); put_u64(out, (uint64_t)h->dx);
    for (int k = 0; k < (h->fill < 0 ? 3 : 4); k++) put_u64(out, (uint64_t)h->at[k]);
    put_u64(out, (uint64_t)h->n[0]); put_u64(out, (uint64_t)h->n[1]); put_u64(out, (uint64_t)h->ny); put_u64(out, (uint64_t)h->low); put_u64(out, (uint64_t)h->maps);
    put_u64(out, (uint64_t)f->frames);
    #define HC_GAP(i) (f->from[i] - ((i) ? f->from[(i) - 1] + f->bytes : 0))
    for (int i = 0; i < f->frames; ) { const int64_t gap = HC_GAP(i); int c = 1; while (i + c < f->frames && HC_GAP(i + c) == gap) c++; put_u64(out, (uint64_t)gap); put_u64(out, (uint64_t)c); i += c; }
    #undef HC_GAP
    // The tables, how many bytes of each frame are otherwise (1: the same ones as in the frame before), where they are, and what they are
    Buf q = {0}, at = {0}, is = {0};
    for (int c = 0; c < 3; c++) for (int k = 0; k < 2; k++) hc_table_put(&q, h->add[c][k], h->n[k]);
    hc_table_put(&q, h->y, h->ny); put_some(&q, h->map, h->maps);
    for (int i = 0; i < f->frames; i++) {
        const HcOdd *const o = odd + i; const int again = i && video_odd_same(o);
        put_u64(&q, again ? 1 : o->n ? (uint64_t)o->n + 1 : 0);
        for (int j = 0; j < o->n && !again; j++) put_u64(&at, o->at[j] - (j ? o->at[j - 1] : 0));
        if (!again) put_some(&is, o->is, o->n);
    }
    put_some(&q, at.p, at.n); put_some(&q, is.p, is.n); free(at.p); free(is.p);
    put_u64(out, (uint64_t)q.n);
    const int64_t before = out->n; video_rest(q.p, q.n, q.n, out, depth);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "what makes the colors: %lld -> %lld\n", (long long)q.n, (long long)(out->n - before));
    holds(q.n); g_texts += q.n;                          // it's there until the end
    video_holds(h->bytes);                               // and one frame at a time
    free(q.p);
}
// What the second of two frames takes in a small part: W x H samples of every plane, from x0, y0 on
static int64_t video_takes(const uint8_t *in, const VFound *f, int t, int x0, int y0, int W, int H) {
    const int planes = f->h.planes, size[V_PLANES][2] = {{W, H}, {W, H}, {W, H}, {W, H}}; const VShape h = v_shape(planes, f->h.bits, size); const int64_t plane = 2 * (int64_t)W * H, bytes = plane * planes, from[2] = {0, bytes};
    VLayout o = {.wide = 2}; VOut v = {0}; int64_t at[3]; uint8_t given[2]; uint16_t *const x = got(malloc((size_t)bytes * 2)), *to = x;
    for (int k = 0; k < planes; k++) o.at[k] = k * plane, o.dx[k] = 2, o.line[k] = 2 * (int64_t)W;
    for (int i = 0; i < 2 * planes; i++) for (int y = 0; y < H; y++, to += W) video_row(&f->l, in + f->from[t + i / planes], i % planes, y0 + y, x0, W, to);
    v_encode((const uint8_t *)x, from, &h, &o, bytes, 2, 2, &v, at, given, -1, 1); free(x); free(v.p);
    return at[2] - at[1];
}
// A film of a sensor may have one plane, in which colors take turns, or one for each place of a cell. In 30 films, four took 2.7% less to 1.1% more, by noise and scene. 2 or 4 small parts tell: they chose what was better
// for 27 of these, and lost 0.26% at most with the others. In all that took 0.65% less than one plane, where 0.67% was possible, and four for every film took 0.46% less. No more than a sixteenth of all samples are packed
// for it. Returns what the better way takes, as a part of what one plane does
static double video_apart(const uint8_t *in, int64_t n, VFound *f) {
    enum { SIDE = VF_SMALL_WHOLE < 1 << 20 ? 64 : 192, PARTS = 4 };         // at the corners; smaller ones for tests
    const VLayout *const l = &f->l; const int W = f->h.p[0].W, H = f->h.p[0].H, S = W < SIDE ? W : SIDE, D = H < SIDE ? H : SIDE; const int64_t may = (int64_t)W * H * f->frames / (16 * 4 * S * D); const int parts = may < 2 * PARTS ? 2 : PARTS;
    if (!f->mosaic || f->h.planes != 1 || f->pad || (W | H) & 1 || W < 64 || H < 64 || f->frames < 2 || may < 2) return 1;
    int64_t green[2] = {0}, one = 0, four = 0; uint64_t at = 0;
    for (int k = 0; k < 1 << 12; k++) {                  // which two places of a cell are alike?
        const uint8_t *const p = in + f->from[(int64_t)k * f->frames >> 12]; const int64_t y = vp_any(&at, H / 2) * 2, x = vp_any(&at, W / 2) * 2;
        green[0] += abs(video_at(l, p, 0, y, x) - video_at(l, p, 0, y + 1, x + 1)); green[1] += abs(video_at(l, p, 0, y, x + 1) - video_at(l, p, 0, y + 1, x));
    }
    VFound c; vp_lay(&c, W, H, 1, f->h.bits, green[1] < green[0], 0); free(c.from);      // one byte for each sample
    for (int k = 0; k < 4; k++) c.l.at[k] = l->at[0] + c.l.at[k] % W * l->dx[0] + c.l.at[k] / W * l->line[0], c.l.line[k] = 2 * l->line[0], c.l.dx[k] = 2 * l->dx[0];
    c.l.wide = l->wide; c.l.w = l->w; c.l.aside = l->aside; c.bytes = f->bytes; c.frames = f->frames; c.from = f->from; c.mosaic = 1;
    int is = video_fits(&c, n), shared = 1; uint32_t *const often = got(malloc(sizeof *often << 16));
    if (l->wide == 2 && !l->aside) for (int k = 0; k < 4 && shared; k++) {               // sensors may have a gain for each color, so that values are missing in its plane that others have
        memset(often, 0, sizeof *often << 16);
        for (int i = 0; i < 1 << 16; i++) often[video_at(&c.l, in + f->from[(int64_t)i * f->frames >> 16], k, vp_any(&at, H / 2), vp_any(&at, W / 2))]++;
        shared = video_gain(often, often, 0) < 2 * VO_LEAST;
    }
    free(often);
    if (shared) for (int k = 0; k < 4; k++) c.l.map[k] = l->map[0]; else is = is && video_bits(in, &c);
    if (is) {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(+ : one, four)
        for (int i = 0; i < 2 * parts; i++) {
            const int k = i / 2, x = k == 0 || k == 3 ? (W - S) / 2 : 0, y = k % 2 ? (H - D) / 2 : 0, t = (int)((int64_t)(f->frames - 2) * (2 * k + 1) / (2 * parts));
            if (i % 2) four += video_takes(in, &c, t, x, y, S / 2, D / 2); else one += video_takes(in, f, t, 2 * x, 2 * y, S, D);
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "a sensor: %lld in one plane, %lld in four (%+.2f%%), %d parts\n", (long long)one, (long long)four, 100 * ((double)four / (double)one - 1), parts);
        is = SWITCH("FOUR") ? atoi(getenv("FOUR")) : four < one;
    }
    if (!shared) video_unmap(is ? &f->l : &c.l);
    if (is) *f = c;
    return is ? (double)four / (double)one : 1;
}
static int video_none(const uint8_t *in, int64_t n, Buf *out, int depth) {
    if (!g_large || depth) return 0;
    put_u64(out, PATH_VIDEO); put_u64(out, 0);           // no frames after all, so all of it lies between them
    video_rest(in, n, 0, out, depth);
    return 1;
}
// What zstd makes of all of it, if it looks for repeats however far they lie apart
static int64_t video_far(const uint8_t *in, int64_t n, int level, int far) {
    ZSTD_CCtx *const c = got(ZSTD_createCCtx()); const size_t cap = ZSTD_compressBound((size_t)n); void *const z = got(malloc(cap));
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level); if (far) ZSTD_CCtx_setParameter(c, ZSTD_c_windowLog, 27), ZSTD_CCtx_setParameter(c, ZSTD_c_enableLongDistanceMatching, 1);
    const size_t size = ZSTD_compress2(c, z, cap, in, (size_t)n);
    ZSTD_freeCCtx(c); free(z);
    return ZSTD_isError(size) ? n : (int64_t)size;
}
#ifndef VIDEO_DOUBTS
#define VIDEO_DOUBTS 0                                   // 1 for tests: all films are packed after the usual paths, as if an estimate had spoken against them
#endif
// Is a film worth its time that comes second? limit: what the usual paths made. Not if that is less than 0.55 of what all frames but the first take by the guess that knows what moves: wherever the film was better, on one
// thread or 4 (382 cases), it was at least 0.85 of it. Nor by the second frame, if all others are like it: each takes at least 0.8 of that, or of the guess if that is less, and the first one at least a fifth of what zstd
// makes of it at its fastest. There the usual paths had made at least 1.29 times as much
static int video_worth(const uint8_t *in, const VFound *f, int64_t limit) {
    const double each = video_guess(in, f, 1);
    if ((double)limit < 0.55 * each * (f->frames - 1)) return VIDEO_DOUBTS;
    VOut v = {0}; int64_t at[3]; uint8_t given[2]; v_encode(in, f->from, &f->h, &f->l, f->bytes, 2, 2, &v, at, given, V_SECOND, g_threads); free(v.p);
    const double first = 0.2 * (double)quick_size(in + f->from[0], f->bytes), other = (double)v.n;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "worth it? %.0f and %.0f for each of %d, against %lld (guess: %.0f)\n", first, other, f->frames - 1, (long long)limit, each);
    return VIDEO_DOUBTS || first + 0.8 * (other < each ? other : each) * (f->frames - 1) <= (double)limit;
}
// Packs frames as a film. Returns 0 if they are none, or if it's no good, -1 if an estimate spoke against it, 1 if it's done, and 2 if the usual paths may still be better.
// limit: if it isn't 0, no estimate is asked, but it may take no more than that
static int video_film(const uint8_t *all, int64_t whole_n, VFound *of, Buf *out, int depth, int64_t limit) {
    const int64_t start = out->n, held = g_held, texts = g_texts;
    const int over = g_over, decided = (g_large && !depth) || SWITCH("VIDEO_ALWAYS"), whole = whole_n <= VIDEO_WHOLE && !g_large;
    const VMade *const made = of->made; const uint8_t *const in = made ? made->x : all; const int64_t n = made ? made->n : whole_n; VFound *const found = made ? &of->made->f : of;       // from here on, the film that is packed
    if (!limit && !video_bits(in, found)) return 0;
    VFound f = *found; VLook look = {0}; int is = 1;
    if (!decided && f.frames == 1 && !limit) is = video_cells(in, &f);
    if (!decided && !limit && f.frames > 1) {
        const int no = video_hopeless(in, &f, all, of, &look), late = VIDEO_DOUBTS || (!no && !f.sure && (whole || f.l.dx[0] >= 3 * f.l.wide) && video_repeats(&look, look.guess, VIDEO_NEARLY));
        is = no || late ? 0 : f.sure && !video_narrow(&f) ? 1 : video_better(in, n, &f, depth, whole, &look);      // (planes may be too narrow for the guess: then it said nothing. If no part tells anything either, both ways are packed)
        if (!is && (whole || no || late)) return -1;
    }
    if (!is) return 0;
    look.near *= video_apart(in, n, found); f = *found;
    // a frame that is the same as the one before it isn't coded at all: screens and drawn pictures often stand still, and cameras' at another rate have some twice
    int64_t *const at = got(malloc((size_t)(2 * f.frames + 1) * sizeof *at)), *const from = at + f.frames + 1;
    // The estimates look at some frames only, and where those were blank, 3 MB were packed to five times of what the usual paths made of them. A film that takes more than zstd at its fastest has lost already
    VOut v = {.most = limit ? limit : !decided && whole && f.frames > 1 ? quick_size(all, whole_n) : 0}; const int64_t low = v_aside(&f.l, f.bytes); uint8_t *const given = got(malloc((size_t)f.frames * 2)), *const again = given + f.frames; int givens = 0, frames = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int t = 0; t < f.frames; t++) again[t] = t && !memcmp(in + f.from[t], in + f.from[t - 1], (size_t)f.bytes);
    for (int t = 0; t < f.frames; t++) if (!again[t]) from[frames++] = f.from[t];
    if (limit && frames > 1) {
        const VFound they = {.h = f.h, .l = f.l, .from = from, .frames = frames, .bytes = f.bytes};
        if (!video_worth(in, &they, limit)) { free(at); free(given); return 0; }
    }
    const int usual = video_group(in, &f), groups = (frames + usual / 2) / usual, group = groups < 2 ? frames : (frames + groups - 1) / groups;
    v_encode(in, from, &f.h, &f.l, f.bytes, frames, group, &v, at, given, limit && f.frames == 1 ? V_AS_FILM : depth, g_threads);
    for (int t = 0; t < frames; t++) givens += given[t];
    if (SWITCH("VIDEO_SIZES")) for (int t = 0; t < frames; t++) fprintf(stderr, "size %d %d %lld\n", frames, t, (long long)(at[t + 1] - at[t]));
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "video: %d frames of %lld bytes, %d are repeated, %s, %d x %d, %d bits, from %lld, groups of %d, %d the usual way: %lld -> %lld\n", f.frames, (long long)f.bytes, f.frames - frames, f.kind, f.h.p[0].W, f.h.p[0].H, f.h.bits, (long long)f.from[0], group, givens, (long long)f.bytes * f.frames, (long long)v.n);
    if (v.bad) { free(v.p); free(at); free(given); return 0; }
    int both = limit || (is == 2 && (look.near >= VIDEO_OPEN || (look.near <= 0 && video_narrow(&f)) || video_repeats(&look, (double)v.n / f.frames, VIDEO_HALF)));
    if (is == 2 && !both) {                              // or if zstd finds much that repeats, however far apart: so for 61 of 188 more films. They won for 35 of these, and for 2 of the others. And for all of 26 sets of small pictures
        const int64_t far = video_far(all, whole_n, 3, 1); const double film = (double)(v.n + low * frames) + (double)(n - f.bytes * f.frames) * (double)(at[1] - at[0]) / (double)f.bytes;
        both = far * 2 < whole_n && (double)far < 2 * film;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "with far repeats %lld, against a film of about %.0f\n", (long long)far, film);
    }
    if (frames == 1 && f.frames > 1 && whole && !decided) both = 1;       // all frames are the same picture: then the film only spares the repeats, and the usual paths do that too
    if (f.frames == 1 && !both && !decided) both = video_far(in, n, -5, 1) * 14 < video_far(in, n, -5, 0) * 13;       // no part shows whether much of a picture comes again. zstd at its fastest does, with a look for long repeats and without
    const int64_t lows = low * (frames - givens);
    int ok = (v.n + lows < of->bytes * f.frames / 8 * 7 && (both || video_likely(in, &f, from, at, frames))) || decided;
    if (ok) {
        g_given.have = g_no_bits = g_no_turn = 0;        // this was for all of the data, and not for the rest
        if (made) video_made_out(of, out, depth);
        video_holds(v_holds(&f.h, 1) + video_maps(&f.l));
        if (givens) video_holds(video_plain_holds(f.bytes));
        put_u64(out, PATH_VIDEO);
        const VPlane *const p = &f.h.p[0], *const q = f.h.planes > 1 ? &f.h.p[1] : p;
        put_u64(out, (uint64_t)f.h.planes); put_u64(out, (uint64_t)f.h.bits); put_u64(out, (uint64_t)(f.l.wide * 4 + q->sx * 2 + q->sy));
        const VWords *const w = &f.l.w; if (f.l.wide == 2) put_u64(out, w->packed ? 22 + 3 * (uint64_t)w->order + (uint64_t)(w->packed - 10) / 2 : w->three ? 2 + (uint64_t)w->swap + (uint64_t)w->low + (w->same >> (w->low ? 0 : 30)) * 4 : f.l.aside ? 18 + (uint64_t)w->swap + 2 * (uint64_t)(f.l.aside - 1) : (uint64_t)w->swap);
        for (int k = 0; k < f.h.planes && !low; k++) video_map_put(out, &f.l, k);
        Buf odd_ = {0}; if (video_may_odd(&f.l)) put_u64(out, (uint64_t)(f.odd ? video_odds(in, &f, from, given, frames, &odd_) : 0));
        put_u64(out, (uint64_t)p->W); put_u64(out, (uint64_t)p->H); put_u64(out, (uint64_t)f.bytes); put_u64(out, (uint64_t)f.pad);
        for (int k = 0; k < f.h.planes; k++) { put_u64(out, (uint64_t)f.l.at[k]); put_u64(out, (uint64_t)f.l.line[k]); put_u64(out, (uint64_t)f.l.dx[k]); }
        put_u64(out, (uint64_t)f.frames); put_u64(out, (uint64_t)group);
        for (int t = 0, i = 0; t < f.frames; t++) { put_u64(out, (uint64_t)(f.from[t] - (t ? f.from[t - 1] + f.bytes : 0))); put_u64(out, again[t] ? 0 : (uint64_t)(at[i + 1] - at[i]) * 2 + given[i]); i += !again[t]; }
        put(out, v.p, v.n);
        if (lows) {
            uint8_t *const part = got(malloc((size_t)lows)); int *const many = got(malloc((size_t)(frames + 1) * sizeof *many)); many[0] = 0;
            for (int t = 0; t < frames; t++) many[t + 1] = many[t] + !given[t];
#pragma omp parallel for num_threads(g_threads) schedule(static)
            for (int t = 0; t < frames; t++) if (!given[t]) video_low(in + from[t], f.bytes, &f.l, part + low * many[t]);
            video_rest(part, lows, lows + video_maps(&f.l), out, depth);           // the map is still there when they are restored
            free(part); free(many);
        }
        put_some(out, odd_.p, odd_.n); free(odd_.p);
        // what lies between: sound in one stream, all else in another
        const int gaps = f.frames + 1;
        int64_t *const gap = got(malloc((size_t)gaps * 2 * sizeof *gap)), *const len = gap + gaps, had[2] = {0, 0}, was = -1;
        BtPiece *const piece = got(malloc((size_t)gaps * sizeof *piece)); BtForm form;
        for (int t = 0; t < gaps; t++) { gap[t] = t ? f.from[t - 1] + f.bytes : 0; len[t] = (t < f.frames ? f.from[t] : n) - gap[t]; }
        const int sound = bt_find(in, gap, len, gaps, piece, &form);
        Buf part[2] = {{0}, {0}}, odd = {0}; int64_t odds = 0;
        for (int t = 0; t < gaps; t++) {
            const uint8_t *const g = in + gap[t]; const BtPiece q = piece[t];
            put_some(&part[0], g, q.from); put_some(&part[1], g + q.from, q.to - q.from); put_some(&part[0], g + q.to, len[t] - q.to);
            if (f.pad && t < f.frames) for (int y = 0; y < p->H; y++) put(&part[0], in + f.from[t] + (int64_t)(y + 1) * f.l.line[0] - f.pad, f.pad);        // what is left of each row
            if (!sound || !len[t]) continue;
            const int64_t after = q.to ? len[t] - q.to : 0; const int same = len[t] == was ? q.from == had[0] && after == had[1] && q.to : !q.to;     // as in the last gap of that length, or none
            if (!same) { put_u64(&odd, (uint64_t)t); put_u64(&odd, (uint64_t)q.from); put_u64(&odd, (uint64_t)(q.to - q.from)); odds++; }
            if (q.to) was = len[t], had[0] = q.from, had[1] = after;
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "between them: %lld bytes, and %lld of sound, %d channels of %d bytes\n", (long long)part[0].n, (long long)part[1].n, sound ? form.c : 0, sound ? form.w : 0);
        put_u64(out, (uint64_t)(sound ? odds + 1 : 0)); put_some(out, odd.p, odd.n);
        for (int k = 0; k <= sound; k++) {
            if (k) g_sound.w = form.w, g_sound.c = form.c;
            video_rest(part[k].p, part[k].n, part[0].n + part[1].n, out, depth);
            g_sound.c = 0;
        }
        free(part[0].p); free(part[1].p);
        free(gap); free(piece); free(odd.p);
    }
    free(v.p); free(at); free(given);
    ok = ok && !g_over;                                  // what lies between the frames takes too much memory
    if (!ok) out->n = start;
    g_over = over; g_held = held; g_texts = texts;
    return ok && both ? 2 : ok;
}
// ---------------------------------------------------------------- one picture
// What the path for pictures codes may also be a film of one frame. The path learns while it codes, from sample to sample, and knows more in the end; the film says at its front what it goes by, and takes a sixth of the
// time, or a 20th to a 50th of it to restore. Of 107 pictures the film was smaller for 60: photos, drawings and measurements, most of them by 1 to 18%. It was larger where few colors come again and again, or where the
// path sees through the lattice that made the colors. The smaller one of both took 3.6% less than the path did.
enum { PF_LEAST = 3 << 15, PF_SMALL = 3 << 16, PF_MIDDLE = 1 << 20 };         // bytes, for which it is tried. Pixels: smaller ones are packed both ways, which takes less time than to ask first; and up to where smaller parts have to do
// What parts of it take as a film, against the path for pictures: up to PF_SURE the film isn't doubted, and from PF_NEVER on it isn't tried. That was right for 106 of the 107, and the other one took 2.1% more. (65 were
// packed one way only.) Where a sample takes fewer bits than PF_NOISY, the parts tell less: the path makes much of what it has seen before, and there it has seen little
#define PF_NOISY 2.45
#define PF_SURE(noisy, small) ((noisy) ? (small) ? 0.98 : 1.0 : 0.945)
#define PF_NEVER(noisy) ((noisy) ? 1.02 : 1.05)
#define PF_HOPELESS 1.1
#define PF_CHANCE 5.5                                    // bits a byte: what takes more is hardly a picture, and never was smaller as a film
typedef struct { const uint8_t *in; int64_t n; GridCfg g; int swap; } Picture;         // swap: samples have their high byte first
static void picture_lay(VFound *f, GridCfg g, int swap, int W, int H, int64_t *from) {
    int size[V_PLANES][2]; for (int k = 0; k < V_PLANES; k++) size[k][0] = W, size[k][1] = H;
    const int64_t line = (int64_t)W * g.C * g.sb;
    *f = (VFound){.h = v_shape(g.C, 8 * g.sb, size), .l = {.wide = g.sb, .w = {.swap = swap}}, .bytes = line * H, .frames = 1, .from = from, .kind = "one picture", .dx = g.C * g.sb};
    for (int k = 0; k < g.C; k++) f->l.at[k] = (g.C > 2 && k < 2 ? 1 - k : k) * g.sb, f->l.line[k] = line, f->l.dx[k] = g.C * g.sb;       // green first
}
// Four parts of a picture, laid together as a small one of 2 w x 2 h pixels
static uint8_t *picture_parts(const Picture *p, int64_t rows, int w, int h) {
    const int pixel = p->g.C * p->g.sb; const int64_t line = (int64_t)p->g.W * pixel, row = 2 * (int64_t)w * pixel; uint8_t *const x = got(malloc((size_t)row * 2 * h + 64));
    for (int part = 0; part < 4; part++) {
        const int64_t x0 = (int64_t)(p->g.W - w) * (2 * (part * 2 % 4 + part / 2) + 1) / 8, y0 = (rows - h) * (2 * part + 1) / 8;
        for (int y = 0; y < h; y++) memcpy(x + (part / 2 * h + y) * row + part % 2 * w * pixel, p->in + p->g.o + (y0 + y) * line + x0 * pixel, (size_t)w * pixel);
    }
    return x;
}
// They say what both make of it: a film of p as so many times what the path for pictures takes for q. bits: what that takes for a sample
static double picture_near(const Picture *p, const Picture *q, int64_t rows, int side, double *bits) {
    const int w = p->g.W / 2 < side ? p->g.W / 2 : side, h = rows / 2 < side ? (int)rows / 2 : side; int64_t takes[2] = {0, 0}; const VTold was = v_told();
#pragma omp parallel for num_threads(g_threads < 2 ? 1 : 2) schedule(static, 1)
    for (int way = 0; way < 2; way++) {
        const Picture *const a = way ? p : q; const int64_t m = 4 * (int64_t)w * h * a->g.C * a->g.sb; uint8_t *const x = picture_parts(a, rows, w, h);
        const VTold mine = v_told(); v_tell((VTold){.trial = way, .most = INT64_MAX, .hold_most = was.hold_most});
        if (!way) { Buf b = {0}; grid_encode(x, m, (GridCfg){.W = 2 * w, .C = a->g.C, .sb = a->g.sb, .S = 1}, &b); takes[0] = b.n; free(b.p); }
        else {
            int64_t from = 0, at[2]; uint8_t given; VFound f; VOut v = {0}; picture_lay(&f, a->g, a->swap, 2 * w, 2 * h, &from);
            if (video_bits(x, &f)) v_encode(x, &from, &f.h, &f.l, m, 1, 1, &v, at, &given, V_AS_FILM, 1), takes[1] = v.n + v_aside(&f.l, m), free(v.p); else takes[1] = INT64_MAX;
            video_unmap(&f.l);
        }
        v_tell(mine); free(x);
    }
    v_tell(was);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "one picture: four parts of %d x %d take %lld, and %lld as a film\n", w, h, (long long)takes[0], (long long)takes[1]);
    *bits = (double)takes[0] * 8 / (4 * (double)w * h * p->g.C);
    return (double)takes[1] / (double)takes[0];
}
// Which way to pack it: 0 if the path for pictures is better, 1 if the film is, 2: both ways
static int picture_ways(const Picture *p, const Picture *q, int64_t rows) {
    double bits;
    if (picture_near(p, q, rows, 64, &bits) >= PF_HOPELESS) return 0;            // a look at small parts, which takes little time. What was smaller as a film had 1.096 at the most there
    const int small = p->g.W * rows < PF_MIDDLE; const double near = picture_near(p, q, rows, small ? 128 : 192, &bits); const int noisy = bits >= PF_NOISY;
    return near >= PF_NEVER(noisy) ? 0 : near <= PF_SURE(noisy, small) ? 1 : 2;
}
// Packs p as a film. q: the same picture, as the path for pictures would get it, and promise: the bits a byte that it took in trials. Returns 0 if that is better, 1 if it is packed, and 2 if the path may still be better
static int picture_film(const Picture *p, const Picture *q, double promise, Buf *out, int depth) {
    const GridCfg g = p->g; const int64_t n = p->n, line = (int64_t)g.W * g.C * g.sb, rows = least((n - g.o) / line, (q->n - q->g.o) / ((int64_t)q->g.W * q->g.C * q->g.sb));
    if (g_trial || n < PF_LEAST || promise > PF_CHANCE || g.o > n || g.W < 32 || rows < 32 || rows > 1 << 16 || g_films >= VIDEO_DEEP || g_film >> depth & 1 || g_held + (g_large ? 0 : n + 4096 + need_of(n)) > g_hold_most) return 0;
    int64_t from = g.o; VFound f; picture_lay(&f, g, p->swap, g.W, (int)rows, &from);
    if (SWITCH("VIDEO_NEVER") || !video_fits(&f, n)) return 0;
    const int ways = SWITCH("VIDEO_ALWAYS") ? 1 : g.W * rows < PF_SMALL ? 2 : picture_ways(p, q, rows);
    if (ways && g.C == 3 && g.sb == 1) { Lattice L; if (lt_find(p->in + g.o, g.W * rows, g.W, &L) && lt_reduce(p->in + g.o, g.W * rows, g.W, &L)) return 0; }       // it had other colors before, which the path for pictures finds
    const int is = ways && video_bits(p->in, &f) && video_film(p->in, n, &f, out, depth, INT64_MAX);
    video_unmap(&f.l);
    return is ? ways : 0;
}
static int picture_as_film(const uint8_t *in, int64_t n, GridCfg g, double promise, Buf *out, int depth) { const Picture p = {in, n, g, 0}; return picture_film(&p, &p, promise, out, depth); }
// The path gets the ranks of its samples among those that occur, t, in one byte or two
static int picture_of_ranks(const uint8_t *in, int64_t n, const Ranks *k, const uint8_t *t, int64_t m, GridCfg g, double promise, Buf *out, int depth) {
    if (k->w != 2 || k->order || (m != k->words && m != 2 * k->words)) return 0;
    const int each = (int)(m / k->words); if (g.o % each || g.C * g.sb % each) return 0;
    GridCfg as = g; as.C = g.C * g.sb / each; as.sb = 2; as.o = k->head + g.o / each * 2;
    return picture_film(&(Picture){in, n, as, k->swap}, &(Picture){t, m, g, 0}, promise, out, depth);
}
// Returns 0 if there is no film, or if an estimate spoke against it (*doubt holds it then), 1 if it is packed as one, and 2 if the usual paths may still be better.
// limit: if it isn't 0, the film in *doubt is packed, whatever the estimates said, but only as long as it takes no more than that
static int video_encode(const uint8_t *in, int64_t n, Buf *out, int depth, VFound *doubt, int64_t limit) {
    if (SWITCH("VIDEO_NEVER") && !depth) return 0;
    if (g_trial || g_films >= VIDEO_DEEP || g_film >> depth & 1 || g_held + (g_large ? 0 : n + 4096 + need_of(n)) > g_hold_most) return 0;
    VFound f = {0}, still = {0};
    if (limit) f = *doubt, *doubt = (VFound){0};
    int is = limit || vf_find(in, n, &f, &still);
    const int covers = f.mosaic && (double)f.bytes * f.frames > 0.95 * (double)still.bytes;       // a sensor's film with a plane for each place of a cell takes as little as one long picture. Stripes of a photo leave some of it out
    if (still.frames && !(video_fits(&f, n) && (covers || video_goes_on(in, &f)))) { video_free(&f); f = still; } else video_free(&still);
    is = is && (limit || video_fits(&f, n));
    if (is) g_known.n = g_like.n = 0;
    if (is && !limit) hc_align(in, n, &f), f.made = video_made(in, n, &f, 1);
    if (is) is = video_film(in, n, &f, out, depth, limit);
    if (is < 0) { *doubt = f; return 0; }
    video_free(&f);
    return is ? is : video_none(in, n, out, depth);
}
// Is it video, as far as these frames tell? For a film that is too long for both ways. Some of them are enough to see what their colors were made from
static int video_says(const uint8_t *in, int64_t n, VFound *f) {
    enum { SOME = 32 << 20 };
    hc_align(in, n, f);
    VFound some = *f; const int64_t fit = SOME / f->bytes; if (some.frames > 3 && some.frames > fit) some.frames = fit > 3 ? (int)fit : 3;
    some.from += (f->frames - some.frames) / 2;
    VMade *const m = video_made(in, n, &some, 0); const uint8_t *const x = m ? m->x : in; VFound *const g = m ? &m->f : f; VLook look = {0};
    const int is = video_bits(x, g) && !video_hopeless(x, g, in, m ? &some : f, &look) && (g->sure || video_better(x, m ? m->n : n, g, 0, 0, &look));
    video_unmake(m);
    return is;
}
// Packs a film, or by `usual` if there is none, or both ways if either may take less: what the usual paths gain from repeats that lie far apart, no part shows. In sets of small pictures that move, they made a third
// of it. If an estimate spoke against the film, they go first, and it has its turn after them. (On several threads they cut the data into pieces, and may make much more of it.) Returns whether it's a film
static int video_or(const uint8_t *in, int64_t n, Buf *out, int depth, VideoUsual *usual, const void *more) {
    const int64_t start = out->n; const VTold before = v_told(); VFound doubt = {0}; const int is = video_encode(in, n, out, depth, &doubt, 0);
    if (is == 1) return 1;
    if (!is) usual(in, n, out, depth, more);
    const int film = is != 0, over = g_over; const int64_t takes = out->n - start;
    if (!film && !doubt.frames) return 0;
    const VTold after = v_told(); Buf one = {0}; put(&one, out->p + start, takes);       // the one that was packed, and now the other
    out->n = start; v_tell(before);
    int other = 1; if (film) usual(in, n, out, depth, more); else other = video_encode(in, n, out, depth, &doubt, over ? INT64_MAX : takes) != 0;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "all of it: %lld as video, and %lld by the usual paths\n", (long long)(film ? takes : other ? out->n - start : -1), (long long)(film ? out->n - start : takes));
    const int first = !other || (!over == !g_over ? takes < out->n - start : !over);        // (over: restoring that would take too much memory)
    if (first) { out->n = start; put(out, one.p, one.n); v_tell(after); }
    free(one.p); video_free(&doubt);
    return first == film;
}
// The frames that were packed by the usual paths, some at once as far as the memory goes that is counted for more threads
static void video_given(const uint8_t *data, const int64_t *at, int frames, const uint8_t *given, int givens, uint8_t *out, const int64_t *from, int64_t bytes, int depth) {
    const int64_t fit = 1 + (g_threads - 1) * NEED_THREAD / video_plain_holds(bytes), room = least(video_plain_holds(bytes), g_hold_most - g_held);
    const int most = givens < g_threads ? givens : g_threads, side = fit < most ? (int)fit : most, deep = g_deep, piece = g_piece, spelled = g_spelled;
    int bad = 0;
#pragma omp parallel for num_threads(side) schedule(dynamic, 1) if (side > 1)
    for (int t = 0; t < frames; t++) {
        if (!given[t]) continue;
        jmp_buf leave, *const outer = g_fault; const int nested = g_nested; const int64_t held = g_held, all = g_hold_most, block = g_block;
        g_fault = &leave; g_held = 0; g_hold_most = room; g_deep = deep; g_piece = piece; g_spelled = spelled; g_block = 0;        // which other threads don't know
        if (!setjmp(leave)) {
            Rd q = {data + at[t], at[t + 1] - at[t], 0};
            must(q.p[0] != PATH_VIDEO);                  // as in video_rest_back()
            deeper();
            decompress_body(&q, out + from[t], bytes, depth);
        } else __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
        g_fault = outer; g_nested = nested; g_held = held; g_hold_most = all; g_deep = deep; g_piece = piece; g_spelled = spelled; g_block = block;
    }
    must(!bad);
}
static void video_decode(Rd *r, uint8_t *out, int64_t n, int depth);
static void video_made_back(Rd *r, uint8_t *out, int64_t n, int depth) {
    HcFilm *const h = got(malloc(sizeof *h)); const int cells = (int)get_in(r, 0, 3); *h = (HcFilm){.sx = cells >> 1, .sy = cells & 1};
    h->fill = (int)get_in(r, 0, 256) - 1; h->W = (int)get_in(r, 16, 1 << 16); h->H = (int)get_in(r, 16, 1 << 16); h->bytes = get_in(r, 256, n / 2);
    h->pad = (int)get_in(r, 0, 15); h->line = get_in(r, 1, h->bytes); h->dx = (int)get_in(r, 1, 16);
    const int W = h->W, H = h->H, planes = h->fill < 0 ? 3 : 4; const int64_t bytes = h->bytes; int full[V_PLANES][2]; VLayout l = {.wide = 1};
    must(h->line >= (int64_t)(W - 1) * h->dx + 1 + h->pad);
    for (int k = 0; k < planes; k++) {
        h->at[k] = (int)get_in(r, 0, bytes); l.at[k] = h->at[k]; l.line[k] = h->line; l.dx[k] = h->dx; full[k][0] = W; full[k][1] = H;
        must(h->at[k] + (H - 1) * h->line + (int64_t)(W - 1) * h->dx + 1 <= bytes && (!h->pad || h->at[k] < h->line));
    }
    for (int k = 0; k < 2; k++) h->n[k] = (int)get_in(r, 1, HC_WIDE);
    h->ny = (int)get_in(r, 1, HC_MOST); h->low = (int)get_in(r, 0, HC_LOW); h->maps = (int)get_in(r, 0, 256); must(h->maps != 1);
    const VShape all = v_shape(planes, 8, (const int (*)[2])full); must(video_covers(&all, &l, h->pad, bytes));       // so the colors fill all of a frame
    const int64_t m = hc_size(h), less = bytes - m; must(less > 0);
    const int frames = (int)get_in(r, 2, n / bytes); int64_t *const from = got(malloc((size_t)frames * sizeof *from)), end = 0;
    for (int i = 0; i < frames; ) {
        const int64_t gap = get_in(r, 0, n); int c = (int)get_in(r, 1, frames - i);
        for (; c; c--, i++) { must(gap <= n - bytes - end); from[i] = end + gap; end = from[i] + bytes; }
    }
    const int64_t some = get_in(r, 1, n); uint8_t *const part = hold(some); video_rest_back(r, part, some, depth);
    Rd q = {part, some, 0};
    for (int c = 0; c < 3; c++) for (int k = 0; k < 2; k++) hc_table_get(&q, h->add[c][k], h->n[k], HC_WIDE, h->low);
    hc_table_get(&q, h->y, h->ny, HC_MOST, h->low); must(h->maps <= some - q.i); memcpy(h->map, part + q.i, (size_t)h->maps); q.i += h->maps;
    int32_t *const odd = got(malloc((size_t)frames * sizeof *odd)); int64_t odds = 0;
    for (int i = 0; i < frames; i++) { const int64_t c = get_in(&q, 0, bytes + 1); odd[i] = (int32_t)c - 1; if (c > 1) odds += c - 1; must(c != 1 || i); }       // -1: none, 0: as in the frame before
    must(odds <= some - q.i);
    const uint8_t *is = part + some - odds;
    // The film that they were made from, at the end. That one can't hold another
    must(get_u64(r) == PATH_VIDEO && r->i < r->n && r->p[r->i] >= 1 && r->p[r->i] <= V_PLANES);        // a film that isn't made like that itself
    deeper(); video_decode(r, out + less * frames, n - less * frames, depth); g_nested--;
    uint8_t *const copy = hold(m);
    for (int a = 0; a < frames; ) {                      // so many frames at once as end before the first byte that is still needed. The last ones lie where they go to
        const int64_t gap = a ? from[a - 1] + bytes : 0, until = gap + less * (frames - a); int b = a;
        while (b < frames && from[b] + bytes <= until) b++;
        const int one = b == a, parts = (H + HC_ROWS - 1) / HC_ROWS;
        if (one) { b++; memmove(out + gap, out + until, (size_t)(from[a] - gap)); memcpy(copy, out + from[a] + less * (frames - a), (size_t)m); }
#pragma omp parallel num_threads(g_threads)
        {
            int32_t *const add = got(malloc((size_t)(W + 2) * 3 * sizeof *add));
#pragma omp for collapse(2) schedule(dynamic, 1)
            for (int i = a; i < b; i++) for (int k = 0; k < parts; k++) {
                const int64_t by = less * (frames - i), was = i ? from[i - 1] + bytes : 0;
                if (!k && !one) memcpy(out + was, out + was + by, (size_t)(from[i] - was));
                hc_part_out(h, one ? copy : out + from[i] + by, out + from[i], k * HC_ROWS, k + 1 < parts ? (k + 1) * HC_ROWS : H, add);
            }
            free(add);
        }
        a = b;
    }
    free(copy); g_held -= m;
    int64_t first = q.i; const uint8_t *first_is = is; int many = 0;
    for (int i = 0; i < frames; i++) {
        if (odd[i] < 0) { many = 0; continue; }
        if (odd[i]) many = odd[i], first = q.i, first_is = is, is += many;
        Rd p = {part, some - odds, first}; int64_t at = 0;
        for (int j = 0; j < many; j++) { at += get_in(&p, 0, bytes - 1 - at); out[from[i] + at] = first_is[j]; }
        if (odd[i]) q.i = p.i;
    }
    free(odd); free(part); g_held -= some; free(from); free(h);
}
static void video_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int planes = (int)get_in(r, 0, VIDEO_HIDDEN);
    if (!planes) { video_rest_back(r, out, n, depth); return; }
    if (planes == VIDEO_HIDDEN) { video_made_back(r, out, n, depth); return; }
    const int bits = (int)get_in(r, 8, 14), form = (int)get_in(r, 4, 11), wide = form >> 2, sx = form >> 1 & 1, sy = form & 1, how_ = wide == 2 ? (int)get_in(r, 0, 21 + 3 * VP_ORDERS) : 0, packed = how_ > 21, aside = !packed && how_ > 17 ? (how_ - 18) / 2 + 1 : 0, how = aside ? how_ & 1 : packed ? 0 : how_;
    VWords w = packed ? v_packed(10 + (how_ - 22) % 3 * 2, (how_ - 22) / 3) : (VWords){.three = how > 1, .swap = how & 1, .low = how > 1 ? how - 2 & 2 : 0, .same = how > 1 ? (uint32_t)(how - 2 >> 2) << (how - 2 & 2 ? 0 : 30) : 0, .some = how > 1 ? 3 : 0, .bytes = 4};
    must((!aside || bits == 14) && (w.packed == 12 || w.order != VP_MIDDLE));
    must(bits <= (w.three ? 10 : packed ? w.packed : 8 * wide) && !(w.some && sy) && (planes == 3 || !(sy | (sx && wide > 1))));      // only three planes have rows of two sizes, and only hidden.h makes four planes with cells
    const VMap *map[V_PLANES] = {NULL};
    if (aside) { must((g_held += (int64_t)sizeof(VMap)) <= g_hold_most); map[0] = v_map_shift(aside, (1 << (14 + aside)) - 1); for (int k = 1; k < planes; k++) map[k] = map[0]; }
    else for (int k = 0; k < planes; k++) map[k] = video_map_get(r, k ? map[k - 1] : NULL, bits, w.three ? 1023 : (1 << (packed ? w.packed : 8 * wide)) - 1);
    VLayout l = {.wide = wide, .w = w, .aside = aside}; const int one = w.some ? 1 : wide;
    for (int k = 0; k < planes; k++) l.map[k] = map[k];
    const int64_t odds = video_may_odd(&l) ? get_in(r, 0, n) : 0;
    const int W = (int)get_in(r, 16, 1 << 16), H = (int)get_in(r, 16, 1 << 16);
    const int64_t bytes = get_in(r, 256, n), room = w.some ? bytes / w.bytes * w.some : bytes;     // (Where samples don't have bytes of their own, they count, and not bytes)
    must((int64_t)W * H <= bytes && (W + 256) * (int64_t)(H + 8) <= 16 * bytes);
    int size[V_PLANES][2];
    for (int k = 0; k < planes; k++) { size[k][0] = k && sx ? (W + 1) / 2 : W; size[k][1] = k && sy ? (H + 1) / 2 : H; }
    const int pad = (int)get_in(r, 0, 15);
    const VShape h = v_shape(planes, bits, size);
    must(!w.some || (bytes % w.bytes == 0 && !pad));
    for (int k = 0; k < planes; k++) {
        l.at[k] = get_in(r, 0, room); l.line[k] = get_in(r, 1, room); l.dx[k] = (int)get_in(r, one, w.some ? 4 : 16);
        must(l.line[k] >= (int64_t)(size[k][0] - 1) * l.dx[k] + one);
        must(l.at[k] + (int64_t)(size[k][1] - 1) * l.line[k] + (int64_t)(size[k][0] - 1) * l.dx[k] + one <= room);
        must(!w.some || (l.at[k] + (int64_t)(size[k][0] - 1) * l.dx[k] < l.line[0] && l.line[k] == l.line[0] && l.line[0] % w.some == 0 && l.line[0] * H == room));         // as v_words_out() needs it
    }
    must(video_covers(&h, &l, pad, room));
    for (int k = 0; k < planes; k++) must(!aside || !((l.at[k] | l.line[k] | l.dx[k] | pad) & 1));       // what is put aside are the bits of whole words
    const int frames = (int)get_in(r, 1, n / bytes), group = (int)get_in(r, 1, frames);
    int64_t *const from = got(malloc((size_t)(3 * frames + 1) * sizeof *from)), *const coded = from + frames, *const at = coded + frames, end = 0;
    uint8_t *const given = got(malloc((size_t)frames)); int givens = 0, k = 0;       // k: frames that aren't repeated. coded[]: where those begin
    int *const as = got(malloc((size_t)frames * sizeof *as));       // which of those each frame is the same as
    at[0] = 0;
    for (int t = 0; t < frames; t++) {
        const int64_t gap = get_in(r, 0, n - end);
        from[t] = end + gap;
        must(from[t] <= n - bytes);
        end = from[t] + bytes;
        const int64_t len = get_in(r, 0, (r->n - r->i) * 2 + 1);
        if (!len) { must(k); as[t] = k - 1; continue; }
        must(len > 1);
        given[k] = len & 1; givens += given[k];
        at[k + 1] = at[k] + (len >> 1); coded[k] = from[t]; as[t] = k++;
        must(at[k] <= r->n - r->i);
    }
    const uint8_t *const data = get_bytes(r, at[k]);
    must(v_holds(&h, 1) <= g_hold_most - g_held);
    if (givens) video_given(data, at, k, given, givens, out, coded, bytes, depth);
    int64_t more = 0; const int threads = video_threads(&h, (int)least(g_threads, k), &more), good = v_decode(data, at, &h, &l, k, group, out, coded, given, threads);
    if (more > 0) room_more(-more);
    if (!good) bad_stream();
    if (aside && k > givens) {
        const int64_t each = v_aside(&l, bytes), all = each * (k - givens); uint8_t *const low = hold(all); int *const many = got(malloc((size_t)(k + 1) * sizeof *many)); many[0] = 0;
        for (int t = 0; t < k; t++) many[t + 1] = many[t] + !given[t];
        video_rest_back(r, low, all, depth);
#pragma omp parallel for num_threads(g_threads) schedule(static)
        for (int t = 0; t < k; t++) if (!given[t]) video_low_back(low + each * many[t], bytes, &l, out + coded[t]);
        free(low); free(many); g_held -= all;
    }
    video_odds_back(r, odds, &h, &l, coded, k, out);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int t = 0; t < frames; t++) if (coded[as[t]] != from[t]) memcpy(out + from[t], out + coded[as[t]], (size_t)bytes);
    free(given); free(as);
    const int64_t maps = video_maps(&l);
    for (int k = 0; k < planes; k++) if (!k || map[k] != map[k - 1]) free((void *)map[k]);
    g_held -= maps;
    // what lies between them
    const int gaps = frames + 1; const int64_t others = get_in(r, 0, (int64_t)gaps + 1) - 1, sound = others >= 0;
    BtPiece *const piece = got(calloc((size_t)gaps, sizeof *piece));
    int64_t left[2] = {0, 0}, had[2] = {0, 0}, was = -1, seen = 0, next = seen < others ? get_in(r, 0, frames) : gaps;
    for (int t = 0; t < gaps; t++) {
        const int64_t len = (t < frames ? from[t] : n) - (t ? from[t - 1] + bytes : 0);
        if (sound && len) {
            if (t == next) {
                piece[t].from = get_in(r, 0, len); piece[t].to = piece[t].from + get_in(r, 0, len - piece[t].from);
                next = ++seen < others ? get_in(r, t + 1, frames) : gaps;
            } else if (len == was) piece[t] = (BtPiece){had[0], len - had[1]};
            if (piece[t].to) was = len, had[0] = piece[t].from, had[1] = len - piece[t].to;
        }
        left[1] += piece[t].to - piece[t].from; left[0] += len - (piece[t].to - piece[t].from);
    }
    must(seen >= others);
    left[0] += (int64_t)pad * H * frames;
    uint8_t *part[2] = {NULL, NULL}; int64_t took[2] = {0, 0};
    for (int k = 0; k <= sound; k++) part[k] = hold(left[k]), video_rest_back(r, part[k], left[k], depth);
    for (int t = 0; t < gaps; t++) {
        uint8_t *const g = out + (t ? from[t - 1] + bytes : 0); const int64_t len = (t < frames ? from[t] : n) - (g - out); const BtPiece q = piece[t];
        memcpy(g, part[0] + took[0], (size_t)q.from); took[0] += q.from;
        if (q.to > q.from) memcpy(g + q.from, part[1] + took[1], (size_t)(q.to - q.from)), took[1] += q.to - q.from;
        memcpy(g + q.to, part[0] + took[0], (size_t)(len - q.to)); took[0] += len - q.to;
        if (pad && t < frames) for (int y = 0; y < H; y++) memcpy(out + from[t] + (int64_t)(y + 1) * l.line[0] - pad, part[0] + took[0], (size_t)pad), took[0] += pad;
    }
    free(part[0]); free(part[1]); free(piece); free(from);
}
