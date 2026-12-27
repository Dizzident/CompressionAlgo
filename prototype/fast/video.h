// video.h: frames of video that lie in the data as they are. They are found by what their samples are like (frames.h), taken out and coded by themselves (venc.h, vid.h). What is left,
// so the headers, the marks between frames and the sound, is packed as if the frames had never been there.
//
// Some frames depend on each other, those of a group. Each group begins with a frame that is coded alone, and can be restored without the others.
#include "vid.h"
#include "venc.h"
#include "frames.h"
#include "between.h"

// What lies between the frames, in pieces that need no more memory than blocks without video do
static int64_t video_parts(int64_t n) {
    const int64_t part = g_block > LONGEST_BLOCK ? 16 << 20 : 32 << 20;      // a long block leaves less memory for it
    return n < part + part / 2 ? n > 0 : (n + part / 2) / part;
}
static int video_encode(const uint8_t *in, int64_t n, Buf *out, int depth);
enum { VIDEO_DEEP = 4 };                                 // so many may hold each other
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
        const int film = e - a >= AGAIN && video_encode(in + a, e - a, &b, depth);
        g_film |= 1 << depth;
        if (!film) compress_body(in + a, e - a, &b, NULL, depth);
        g_film &= ~(1 << depth);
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
typedef struct { Found given; int no_tokens, no_decimals, no_ranks, no_bits, no_turn, prose, rest, spelled, piece, may_end, rows, trial, film, films, large, over; int64_t most, need, held, hold_most, block, texts; } VTold;
static VTold v_told(void) {
    return (VTold){g_given, g_no_tokens, g_no_decimals, g_no_ranks, g_no_bits, g_no_turn, g_prose, g_rest, g_spelled, g_piece, g_may_end, g_rows_known, g_trial, g_film, g_films, g_large, g_over, g_most, g_need, g_held, g_hold_most, g_block, g_texts};
}
static void v_tell(VTold t) {
    g_given = t.given; g_no_tokens = t.no_tokens; g_no_decimals = t.no_decimals; g_no_ranks = t.no_ranks; g_no_bits = t.no_bits; g_no_turn = t.no_turn; g_prose = t.prose; g_rest = t.rest;
    g_spelled = t.spelled; g_piece = t.piece; g_may_end = t.may_end; g_rows_known = t.rows; g_trial = t.trial; g_film = t.film; g_films = t.films; g_large = t.large; g_over = t.over;
    g_most = t.most; g_need = t.need; g_held = t.held; g_hold_most = t.hold_most; g_block = t.block; g_texts = t.texts;
    g_known.n = g_like.n = 0;                            // what was found for the next call only. video_encode() forgets it, too
}
// Packs some of the frames' samples by the usual paths, and returns what restoring them takes
static int64_t v_usual(const uint8_t *in, int64_t n, int depth, Buf *out) {
    const VTold was = v_told();
    v_tell((VTold){.film = 1 << depth, .films = VIDEO_DEEP, .most = INT64_MAX, .hold_most = hold_limit(n)});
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
    const int64_t quick = quick_size(in, n);
    if (quick * 10 > below * 17 || quick * 20 > n * 9) return 0;         // it made 0.9 to 1.4 of `below` for screens and drawn pictures, and 0.10 to 0.40 of all
    Buf b = {0};
    if (v_usual(in, n, depth, &b) > video_plain_holds(n) || b.n >= below - below / 32) { free(b.p); return 0; }
    *out = b.p;
    return b.n;
}
static void put_some(Buf *b, const uint8_t *p, int64_t n) { if (n > 0) put(b, p, n); }
// How many threads may decode it: so many as there is memory for. The one who restores counts some for each; `more` is what they take beyond that
static int video_threads(const VShape *h, int threads, int64_t *more) {
    for (int t = threads; t > 1; t--) {
        *more = v_holds(h, t) - v_holds(h, 1) - (int64_t)(threads - 1) * NEED_THREAD;
        if (*more <= 0 || room_try(*more)) return t;
    }
    *more = 0;
    return 1;
}
// The finder judged the number of bits by a few places. All samples have to fit
static int video_bits(const uint8_t *in, const VFound *f) {
    if (f->l.wide == 1) return 8;
    uint32_t any = 0;
#pragma omp parallel for num_threads(g_threads) reduction(| : any)
    for (int t = 0; t < f->frames; t++) for (int k = 0; k < f->h.planes; k++) for (int y = 0; y < f->h.p[k].H; y++) {
        const uint8_t *const p = in + f->from[t] + f->l.at[k] + y * f->l.line[k]; const int W = f->h.p[k].W, dx = f->l.dx[k]; uint32_t a = 0;
        if (dx == 2) for (int x = 0; x < W; x++) { uint16_t v; memcpy(&v, p + 2 * x, 2); a |= v; }
        else for (int x = 0; x < W; x++) a |= p[(int64_t)x * dx] | (uint32_t)p[(int64_t)x * dx + 1] << 8;
        any |= a;
    }
    return any ? ilog2u(any) : 1;
}
// Do the planes and what is left at the end of rows cover all bytes of a frame, and none of them twice?
static int video_fits(const VFound *f, int64_t n) {
    const int64_t W = f->h.p[0].W, H = f->h.p[0].H;
    int64_t all = (int64_t)f->pad * H; int ok = f->frames > 1 && f->bytes >= 256 && f->bytes <= n / 2 && W >= 16 && H >= 16 && W <= 1 << 16 && H <= 1 << 16 && (W + 256) * (H + 8) <= 16 * f->bytes && vf_order_is(f->from, f->frames, f->bytes, n);        // as video_decode() asks for
    for (int k = 0; k < f->h.planes; k++) {
        const VPlane *const p = &f->h.p[k]; const int64_t row = (int64_t)(p->W - 1) * f->l.dx[k] + f->l.wide;
        ok &= p->W > 0 && p->H > 0 && f->l.line[k] >= row && f->l.at[k] + (p->H - 1) * f->l.line[k] + row <= f->bytes;
        all += (int64_t)p->W * p->H * f->l.wide;
    }
    const int64_t work = v_holds(&f->h, 1), plain = video_plain_holds(f->bytes);
    return ok && all == f->bytes && g_held + (work > plain ? work : plain) <= g_hold_most;       // 8K with 4:4:4 is too large
}
// Rows that are all equally long are found in other data, too, like stacks of pictures and tables. So a part of three frames is packed both ways: from a place such that half of all change is where
// more changes. If the usual paths are better there, they may still be worse for all that stands still, and then a second part counts as well, from where half of the detail is.
enum { VB_TIMES = 5, VB_PLACES = 9, VB_ALL = VB_TIMES * VB_PLACES };
static int vb_middle(const double *w) {                  // -1 if all are 0
    int at[VB_ALL]; double all = 0, so_far = 0;
    for (int i = 0; i < VB_ALL; i++) { int j = i; for (; j && w[at[j - 1]] > w[i]; j--) at[j] = at[j - 1]; at[j] = i; all += w[i]; }
    for (int i = 0; i < VB_ALL && all > 0; i++) if ((so_far += w[at[i]]) * 2 >= all) return at[i];
    return -1;
}
// Both sizes of a part, and whether the usual paths are far better. all: with all of them, and not only the one for pictures
static int video_part(const uint8_t *in, const VFound *f, int T, int W, int H, int place, int all, int depth, double *film, double *usual) {
    const VShape *const h = &f->h; const VLayout *const l = &f->l; const int one = h->planes == 1 || l->dx[0] > l->wide;
    const int t0 = (int)((int64_t)(place / VB_PLACES) * (f->frames - T) / (VB_TIMES - 1)), x0 = (h->p[0].W - W) * (place % 3) / 2 & ~1, y0 = (h->p[0].H - H) * (place / 3 % 3) / 2 & ~1;
    int size[V_PLANES][2]; VLayout o = {.wide = l->wide}; int64_t bytes = 0, from[3] = {0}, at[4] = {0};
    for (int k = 0; k < h->planes; k++) {
        const VPlane *const p = &h->p[k];
        size[k][0] = p->sx ? (W + 1) / 2 : W; size[k][1] = p->sy ? (H + 1) / 2 : H;
        o.at[k] = bytes; o.dx[k] = l->wide; o.line[k] = (int64_t)size[k][0] * l->wide; bytes += o.line[k] * size[k][1];
    }
    uint8_t *const x = got(calloc((size_t)(bytes * T) + 32, 1)), *to = x;
    for (int t = 0; t < T; t++) for (int k = 0; k < h->planes; k++) {
        const VPlane *const p = &h->p[k];
        for (int y = 0; y < size[k][1]; y++) {
            const uint8_t *const g = in + f->from[t0 + t] + l->at[k] + (int64_t)(y + (y0 >> p->sy)) * l->line[k] + (int64_t)(x0 >> p->sx) * l->dx[k];
            for (int i = 0; i < size[k][0]; i++) for (int b = 0; b < l->wide; b++) *to++ = g[(int64_t)i * l->dx[k] + b];
        }
    }
    for (int t = 0; t < T; t++) from[t] = t * bytes;
    const VShape c = v_shape(h->planes, h->bits, size);
    VOut v = {0}; Buf b = {0};
    uint8_t given[3];
    v_encode(x, from, &c, &o, bytes, T, T, &v, at, given, depth, g_threads);
    const double is = T > 1 ? (double)(at[T] - at[1]) / (T - 1) : (double)at[1];
    if (one) {                                           // all planes in the same rows: as they are
        const int64_t line = l->line[0], wide = line / h->p[0].W * W, skip = line / h->p[0].W * x0;
        to = x;
        for (int t = 0; t < T; t++) for (int y = 0; y < H; y++, to += wide) memcpy(to, in + f->from[t0 + t] + (y + y0) * line + skip, (size_t)wide);
    }
    // Of the usual paths, the one for pictures costs a tenth of trying them all, and it may be far better already. (Videos had at most 1.12 times as much as it makes, and 1.26 times as much as the best path)
    int64_t picture = 0; const int colors = one ? (int)(l->line[0] / h->p[0].W) / l->wide : 1;
    if (colors <= 4 && (one || size[0][0] == size[h->planes - 1][0])) {
        const VTold was = v_told();
        g_trial = 1; g_need = 0;
        encode_plan(x, to - x, (Plan){PATH_GRID, .grid = {.W = W, .C = colors, .sb = l->wide}}, &b);
        v_tell(was); picture = b.n; b.n = 0;
    }
    int far = picture && is > 1.2 * (double)picture / T + 500;
    if (!picture || (all && !far)) { v_usual(x, to - x, depth, &b); far = is > 1.4 * (double)b.n / T + 500; }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "video or not: %.0f, %.0f as a picture, %.0f bytes for a part of a frame of %lld, %d x %d from %d, %d in frame %d\n", is, (double)picture / T, (double)b.n / T, (long long)(to - x) / T, W, H, x0, y0, t0);
    *film += is; *usual += (double)(b.n ? b.n : picture) / T;
    free(x); free(v.p); free(b.p);
    return far;
}
static int video_better(const uint8_t *in, int64_t n, const VFound *f, int depth) {
    const VPlane *const p = &f->h.p[0]; const VLayout *const l = &f->l; const int T = f->frames < 3 ? f->frames : 3, large = f->bytes / ((int64_t)p->W * p->H) * 3 * 1024 * 512 * 16 < n ? 2 : 1;
    const int W = p->W < 512 * large ? p->W : 512 * large, H = p->H < 256 * large ? p->H : 256 * large; double change[VB_ALL] = {0}, detail[VB_ALL];
    #define VB_AT(p) (l->wide == 1 ? (p)[0] : (p)[0] | (p)[1] << 8)
    for (int i = 0; i < VB_ALL; i++) {
        const int t = (int)((int64_t)(i / VB_PLACES) * (f->frames - T) / (VB_TIMES - 1)), x = (p->W - W) * (i % 3) / 2 & ~1, y = (p->H - H) * (i / 3 % 3) / 2 & ~1; int s = 0, z = 0;
        for (int a = 0; a < 16; a++) for (int b = 0; b < 16; b++) {
            const int row = y + (a * H + a * 5 % 16 * H / 16) / 16, col = x + (b * W + a * 7 % 16 * W / 16) / 16; const int64_t at = l->at[0] + (row ? row : 1) * l->line[0] + (int64_t)(col ? col : 1) * l->dx[0];
            const uint8_t *const o = in + f->from[t] + at; const int v = VB_AT(o), le = VB_AT(o - l->dx[0]), up = VB_AT(o - l->line[0]), g = le + up - VB_AT(o - l->dx[0] - l->line[0]), low = le < up ? le : up, high = le < up ? up : le;
            z += abs(v - (g < low ? low : g > high ? high : g));
            if (T > 1) s += abs(v - VB_AT(in + f->from[t + 1] + at));
        }
        change[i] = log2(1 + 5.4 / 256 * s); detail[i] = log2(1 + 5.4 / 256 * z);          // about what such differences take
    }
    #undef VB_AT
    const int most = vb_middle(detail), other = most < 0 ? VB_ALL / 2 : most, first = vb_middle(change); double film = 0, usual = 0;
    // First smaller parts, which are enough where the usual paths are far better, as in stacks of pictures from scanners (1.6 to 2.6 times as much)
    for (int w = 256, h = 128, last = 0; !last; w *= 2, h *= 2) {
        last = w >= W && h >= H; film = usual = 0;
        if (video_part(in, f, T, w < W ? w : W, h < H ? h : H, first < 0 ? other : first, last, depth, &film, &usual)) return 0;
    }
    if (film >= 0.98 * usual && first >= 0 && first != other) video_part(in, f, T, W, H, other, 1, depth, &film, &usual);
    return film < 1.02 * usual;                          // (weights and distributions are sent for so little here that it can only be better than this)
}
// How many frames a group should have. The first one takes more than the others: about as much for camera clips with much in motion, two times as much where most stands still, and more than ten
// times on a screen. So that this isn't more than 1% of the whole, groups are longer then. Both are estimated from samples of the first plane: by those around each in the frame, and by the
// same place in the frame before.
enum { VIDEO_GROUP = 64, VIDEO_GROUP_LONG = 256 };
static int video_group(const uint8_t *in, const VFound *f) {
    enum { RUN = 64 };
    const VPlane *const p = &f->h.p[0]; const int pairs = f->frames - 1 < 32 ? f->frames - 1 : 32; const int64_t dx = f->l.dx[0], line = f->l.line[0];
    if (p->W < RUN + 2) return VIDEO_GROUP;
    double bits[2] = {0, 0}; uint64_t x = 0;
    #define VG_AT(p, o) (f->l.wide == 1 ? (p)[o] : (p)[o] | (p)[(o) + 1] << 8)
    for (int k = 0; k < pairs; k++) {
        const int t = (int)((int64_t)k * (f->frames - 1) / pairs);
        for (int i = 0; i < 128; i++) {
            x += 0x9E3779B97F4A7C15u;
            const int64_t y = 1 + (int64_t)((x >> 32) * (uint64_t)(p->H - 1) >> 32), at = f->l.at[0] + y * line + dx * (int64_t)(1 + ((x * 0x5851F42D4C957F2Du >> 32) * (uint64_t)(p->W - RUN - 1) >> 32));
            const uint8_t *const was = in + f->from[t] + at, *const is = in + f->from[t + 1] + at; int s = 0, z = 0;
            for (int j = 0; j < RUN; j++) {
                const int64_t o = j * dx; const int v = VG_AT(is, o), l = VG_AT(is, o - dx), u = VG_AT(is, o - line), g = l + u - VG_AT(is, o - dx - line), low = l < u ? l : u, high = l < u ? u : l;
                s += abs(v - (g < low ? low : g > high ? high : g)); z += abs(v - VG_AT(was, o));
            }
            bits[0] += log2(1 + 5.4 / RUN * s); bits[1] += log2(1 + 5.4 / RUN * z);          // what values with such differences take, about: 2 e times the mean one
        }
    }
    #undef VG_AT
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
    return at[b] - at[a] < quick + 1000;
}
static int video_none(const uint8_t *in, int64_t n, Buf *out, int depth) {
    if (!g_large || depth) return 0;
    put_u64(out, PATH_VIDEO); put_u64(out, 0);           // no frames after all, so all of it lies between them
    video_rest(in, n, 0, out, depth);
    return 1;
}
static int video_encode(const uint8_t *in, int64_t n, Buf *out, int depth) {
    if (g_trial || g_films >= VIDEO_DEEP || g_film >> depth & 1 || g_held + (g_large ? 0 : n + 4096 + need_of(n)) > g_hold_most) return 0;
    const int64_t start = out->n;
    const int over = g_over;
    VFound f = {0};
    int is = vf_find(in, n, &f) && video_fits(&f, n);
    if (is) g_known.n = g_like.n = 0;
    else free(f.from), f.from = NULL;
    if (is && f.l.wide == 2) {
        const int bits = video_bits(in, &f);
        if (bits > 14) free(f.from), f = (VFound){0}, is = 0;
        else if (bits > f.h.bits) f.h.bits = bits, f.h.ff = v_point(bits);
    }
    if (is && !f.sure && !SWITCH("VIDEO_ALWAYS") && !video_better(in, n, &f, depth)) free(f.from), f = (VFound){0}, is = 0;
    if (!is) return video_none(in, n, out, depth);
    // a frame that is the same as the one before it isn't coded at all: screens and drawn pictures often stand still, and cameras' at another rate have some twice
    int64_t *const at = got(malloc((size_t)(2 * f.frames + 1) * sizeof *at)), *const from = at + f.frames + 1;
    VOut v = {0}; uint8_t *const given = got(malloc((size_t)f.frames * 2)), *const again = given + f.frames; int givens = 0, frames = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int t = 0; t < f.frames; t++) again[t] = t && !memcmp(in + f.from[t], in + f.from[t - 1], (size_t)f.bytes);
    for (int t = 0; t < f.frames; t++) if (!again[t]) from[frames++] = f.from[t];
    const int usual = video_group(in, &f), groups = (frames + usual / 2) / usual, group = groups < 2 ? frames : (frames + groups - 1) / groups;
    v_encode(in, from, &f.h, &f.l, f.bytes, frames, group, &v, at, given, depth, g_threads);
    for (int t = 0; t < frames; t++) givens += given[t];
    if (SWITCH("VIDEO_SIZES")) for (int t = 0; t < frames; t++) fprintf(stderr, "size %d %d %lld\n", frames, t, (long long)(at[t + 1] - at[t]));
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "video: %d frames of %lld bytes, %d are repeated, %s, %d x %d, %d bits, from %lld, groups of %d, %d the usual way: %lld -> %lld\n", f.frames, (long long)f.bytes, f.frames - frames, f.kind, f.h.p[0].W, f.h.p[0].H, f.h.bits, (long long)f.from[0], group, givens, (long long)f.bytes * f.frames, (long long)v.n);
    if (v.bad) { free(v.p); free(at); free(given); free(f.from); return video_none(in, n, out, depth); }
    const int ok = (v.n < f.bytes * f.frames / 8 * 7 && video_likely(in, &f, from, at, frames)) || (g_large && !depth) || SWITCH("VIDEO_ALWAYS");
    if (ok) {
        g_given.have = g_no_bits = g_no_turn = 0;        // this was for all of the data, and not for the rest
        video_holds(v_holds(&f.h, 1));
        if (givens) video_holds(video_plain_holds(f.bytes));
        put_u64(out, PATH_VIDEO);
        const VPlane *const p = &f.h.p[0], *const q = f.h.planes > 1 ? &f.h.p[1] : p;
        put_u64(out, (uint64_t)f.h.planes); put_u64(out, (uint64_t)f.h.bits); put_u64(out, (uint64_t)(f.l.wide * 4 + q->sx * 2 + q->sy));
        put_u64(out, (uint64_t)p->W); put_u64(out, (uint64_t)p->H); put_u64(out, (uint64_t)f.bytes); put_u64(out, (uint64_t)f.pad);
        for (int k = 0; k < f.h.planes; k++) { put_u64(out, (uint64_t)f.l.at[k]); put_u64(out, (uint64_t)f.l.line[k]); put_u64(out, (uint64_t)f.l.dx[k]); }
        put_u64(out, (uint64_t)f.frames); put_u64(out, (uint64_t)group);
        for (int t = 0, i = 0; t < f.frames; t++) { put_u64(out, (uint64_t)(f.from[t] - (t ? f.from[t - 1] + f.bytes : 0))); put_u64(out, again[t] ? 0 : (uint64_t)(at[i + 1] - at[i]) * 2 + given[i]); i += !again[t]; }
        put(out, v.p, v.n);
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
        for (int k = 0; k <= sound; k++) video_rest(part[k].p, part[k].n, part[0].n + part[1].n, out, depth);
        free(part[0].p); free(part[1].p);
        free(gap); free(piece); free(odd.p);
    }
    free(v.p); free(at); free(given); free(f.from);
    if (ok && g_over) {                                  // what lies between the frames takes too much memory
        out->n = start; g_over = over;
        return video_none(in, n, out, depth);
    }
    g_over = over;
    return ok;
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
// Each byte of a frame belongs to one sample, or to what is left of a row. In a made-up file some may belong to none, and would keep what stood in the memory before.
static void video_covers(const VLayout *l, int planes, int (*size)[2], int H, int pad, int64_t bytes) {
    must(bytes <= g_hold_most - g_held);                 // for a moment, before the frames that decoding holds, which are larger
    uint8_t *const taken = got(calloc((size_t)bytes, 1)); int64_t all = (int64_t)pad * H; uint8_t twice = 0;
    for (int k = 0; k < planes; k++) {
        const int W = size[k][0], wide = l->wide, dx = l->dx[k];
        all += (int64_t)W * size[k][1] * wide;
        for (int y = 0; y < size[k][1]; y++) {
            uint8_t *const at = taken + l->at[k] + y * l->line[k];
            for (int b = 0; b < wide; b++) for (int64_t x = 0; x < W; x++) { twice |= at[x * dx + b]; at[x * dx + b] = 1; }
        }
    }
    if (pad) for (int y = 1; y <= H; y++) for (int b = 1; b <= pad; b++) { twice |= taken[y * l->line[0] - b]; taken[y * l->line[0] - b] = 1; }
    free(taken);
    must(all == bytes && !twice);
}
static void video_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int planes = (int)get_in(r, 0, V_PLANES);
    if (!planes) { video_rest_back(r, out, n, depth); return; }
    const int bits = (int)get_in(r, 8, 14), form = (int)get_in(r, 4, 11), wide = form >> 2, sx = form >> 1 & 1, sy = form & 1;
    must(bits <= 8 * wide && (planes == 3 || !(form & 3)));       // only three planes come in two sizes
    const int W = (int)get_in(r, 16, 1 << 16), H = (int)get_in(r, 16, 1 << 16);
    const int64_t bytes = get_in(r, 256, n / 2);         // there are two frames at least, so what is held for some isn't much more than the data
    must((int64_t)W * H <= bytes && (W + 256) * (int64_t)(H + 8) <= 16 * bytes);
    int size[V_PLANES][2];
    for (int k = 0; k < planes; k++) { size[k][0] = k && sx ? (W + 1) / 2 : W; size[k][1] = k && sy ? (H + 1) / 2 : H; }
    const int pad = (int)get_in(r, 0, 15);
    const VShape h = v_shape(planes, bits, size);
    VLayout l = {.wide = wide};
    for (int k = 0; k < planes; k++) {
        l.at[k] = get_in(r, 0, bytes); l.line[k] = get_in(r, 1, bytes); l.dx[k] = (int)get_in(r, wide, 16);
        must(l.line[k] >= (int64_t)(size[k][0] - 1) * l.dx[k] + wide);
        must(l.at[k] + (int64_t)(size[k][1] - 1) * l.line[k] + (int64_t)(size[k][0] - 1) * l.dx[k] + wide <= bytes);
    }
    if (pad) must(l.line[0] * H <= bytes && l.line[0] >= pad);
    video_covers(&l, planes, size, H, pad, bytes);
    const int frames = (int)get_in(r, 2, n / bytes), group = (int)get_in(r, 1, frames);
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
    int64_t more = 0; const int threads = video_threads(&h, g_threads, &more), good = v_decode(data, at, &h, &l, k, group, out, coded, given, threads);
    if (more > 0) room_more(-more);
    if (!good) bad_stream();
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int t = 0; t < frames; t++) if (coded[as[t]] != from[t]) memcpy(out + from[t], out + coded[as[t]], (size_t)bytes);
    free(given); free(as);
    // what lies between them
    const int gaps = frames + 1; const int64_t odds = get_in(r, 0, (int64_t)gaps + 1) - 1, sound = odds >= 0;
    BtPiece *const piece = got(calloc((size_t)gaps, sizeof *piece));
    int64_t left[2] = {0, 0}, had[2] = {0, 0}, was = -1, seen = 0, next = seen < odds ? get_in(r, 0, frames) : gaps;
    for (int t = 0; t < gaps; t++) {
        const int64_t len = (t < frames ? from[t] : n) - (t ? from[t - 1] + bytes : 0);
        if (sound && len) {
            if (t == next) {
                piece[t].from = get_in(r, 0, len); piece[t].to = piece[t].from + get_in(r, 0, len - piece[t].from);
                next = ++seen < odds ? get_in(r, t + 1, frames) : gaps;
            } else if (len == was) piece[t] = (BtPiece){had[0], len - had[1]};
            if (piece[t].to) was = len, had[0] = piece[t].from, had[1] = len - piece[t].to;
        }
        left[1] += piece[t].to - piece[t].from; left[0] += len - (piece[t].to - piece[t].from);
    }
    must(seen >= odds);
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
