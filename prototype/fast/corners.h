#pragma once
// Lists of triangles. The surface of a thing is stored as triples of numbers, each of which says at which place in another list the corner of a triangle
// is found. Most triangles lie against earlier ones, so they share an edge with them, and run along it the other way. Here the edges are kept that have a
// triangle on one side only. For each corner they give a few guesses, beside the highest number yet plus one and the corners of the last triangles. The lists
// are taken out of the data, and of each corner only a byte is left, which says which guess is right, or else how far it is below the highest number,
// without counting the guesses. What doesn't fit in the byte is stored apart.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
enum { CN_RUNS = 1 << 12, CN_KEEP = 4, CN_NEAR = 2, CN_GUESSES = 32, CN_SEEN = 64, CN_EVERY = 1024, CN_LOOK = 4 };
#ifndef CN_LEAST
#define CN_LEAST 64          // triangles in a list
#endif
#define CN_NONE 0xffffffffu
typedef struct { int64_t at, count; uint32_t size; int wide, step; } CnRun;  // triangles, one every `step` bytes, of three numbers of `wide` bytes, all below `size`
typedef struct { uint32_t when, to[CN_KEEP], from[CN_KEEP]; } CnVertex;     // the open edges that lead from it and to it, the newest first
typedef struct { CnVertex *v; uint32_t now, last[3], old[3]; int64_t top, fresh; } CnState;   // now: goes up with each surface, so that nothing has to be cleared; fresh: corners that were seen

static inline uint32_t cn_get(const uint8_t *p, int wide) { uint32_t v = 0; if (wide == 2) { uint16_t h; memcpy(&h, p, 2); v = h; } else memcpy(&v, p, 4); return v; }
static inline void cn_put(uint8_t *p, int wide, uint32_t v) { if (wide == 2) { const uint16_t h = (uint16_t)v; memcpy(p, &h, 2); } else memcpy(p, &v, 4); }
static inline CnVertex *cn_vertex(CnState *s, uint32_t a) {
    CnVertex *const v = &s->v[a];
    if (v->when != s->now) { memset(v, 255, sizeof *v); v->when = s->now; s->fresh++; }
    return v;
}
static void cn_start(CnState *s) { s->now++; s->top = -1; for (int k = 0; k < 3; k++) s->last[k] = s->old[k] = CN_NONE; }
// Is x among the guesses? All that aren't there yet are CN_NONE, so that isn't taken for one either. The width is fixed for the compiler to compare many at once.
static inline int cn_among(const uint32_t *g, uint32_t x) { int is = 0; for (int i = 0; i < CN_GUESSES; i++) is |= g[i] == x; return is; }
// The guesses for corner k of t, all different, and none of them a corner that it has already: at most 1 + 12 + 3 + 12.
static int cn_guesses(CnState *s, const uint32_t *t, int k, uint32_t low, uint32_t *g) {
    int n = 0;
    const uint32_t t0 = k > 0 ? t[0] : CN_NONE, t1 = k > 1 ? t[1] : CN_NONE;
    memset(g, 255, CN_GUESSES * sizeof *g);
    #define CN_ADD(x) do { const uint32_t x_ = (x); if (x_ != t0 && x_ != t1 && !cn_among(g, x_)) g[n++] = x_; } while (0)
    if (s->top + 1 <= (int64_t)low) CN_ADD((uint32_t)(s->top + 1));
    if (k == 1) { const CnVertex *const a = cn_vertex(s, t0); for (int i = 0; i < CN_KEEP; i++) CN_ADD(a->from[i]); }
    if (k == 2) {
        const CnVertex *const a = cn_vertex(s, t0), *const b = cn_vertex(s, t1);
        for (int i = 0; i < CN_KEEP; i++) for (int j = 0; j < CN_KEEP; j++) if (a->to[i] == b->from[j]) CN_ADD(a->to[i]);     // it closes both edges
        for (int i = 0; i < CN_KEEP; i++) { CN_ADD(a->to[i]); CN_ADD(b->from[i]); }
    }
    for (int i = 3; i--;) CN_ADD(s->last[i]);
    if (!k) for (int i = 3; i--;) CN_ADD(s->old[i]);
    if (s->last[0] != CN_NONE) {                                 // along the border from the last triangle
        const CnVertex *const v[3] = {cn_vertex(s, s->last[0]), cn_vertex(s, s->last[1]), cn_vertex(s, s->last[2])};
        for (int j = 0; j < CN_NEAR; j++) for (int i = 3; i--;) { CN_ADD(v[i]->to[j]); CN_ADD(v[i]->from[j]); }
    }
    #undef CN_ADD
    return n;
}
static inline void cn_take(uint32_t *l, int i) { for (; i < CN_KEEP - 1; i++) l[i] = l[i + 1]; l[CN_KEEP - 1] = CN_NONE; }
static inline void cn_give(uint32_t *l, uint32_t v) { for (int i = CN_KEEP - 1; i; i--) l[i] = l[i - 1]; l[0] = v; }
static void cn_learn(CnState *s, const uint32_t *t) {
    for (int k = 0; k < 3; k++) {
        const uint32_t a = t[k], b = t[(k + 1) % 3];
        if (a == b) continue;
        CnVertex *const u = cn_vertex(s, a), *const v = cn_vertex(s, b);
        int i = 0, j = 0;
        while (i < CN_KEEP && u->from[i] != b) i++;
        if (i < CN_KEEP) {                                       // the other side of an open edge
            cn_take(u->from, i);
            while (j < CN_KEEP && v->to[j] != a) j++;
            if (j < CN_KEEP) cn_take(v->to, j);
        } else { cn_give(u->to, b); cn_give(v->from, a); }
    }
    for (int k = 0; k < 3; k++) { s->old[k] = s->last[k]; s->last[k] = t[k]; if (t[k] > s->top) s->top = t[k]; }
}
static inline int cn_first(const uint32_t *t) { return (t[0] | t[1] | t[2]) < 4 && t[0] + t[1] + t[2] == 3 && t[0] != t[1] && t[1] != t[2] && t[0] != t[2]; }   // 0, 1 and 2, or 3, 0 and 0, which has two alike
// What stands for v, and back. All numbers up to `low`, which is all bits, have one, so nothing takes more room.
static uint32_t cn_code(const CnState *s, const uint32_t *g, int n, uint32_t low, uint32_t v) {
    const uint32_t d = ((uint32_t)s->top - v) & low;
    uint32_t c = d + (uint32_t)n;
    for (int i = 0; i < n; i++) { if (g[i] == v) return (uint32_t)i; c -= (((uint32_t)s->top - g[i]) & low) < d; }
    return c;
}
static uint32_t cn_value(const CnState *s, const uint32_t *g, int n, uint32_t low, uint32_t c) {
    if (c < (uint32_t)n) return g[c];
    uint32_t by[CN_GUESSES], d = c -= (uint32_t)n;               // by how much each is below the highest. All of them up to d have been left out
    for (int i = 0; i < CN_GUESSES; i++) by[i] = ((uint32_t)s->top - g[i]) & low;
    for (uint32_t was = 0, now;; was = now) {
        now = 0;
        for (int i = 0; i < CN_GUESSES; i++) now += (i < n) & (by[i] <= d);
        d = c + now;
        if (now <= was) break;
    }
    return ((uint32_t)s->top - d) & low;
}
// The bytes for a number: up to CN_FAR as it is, else with the lower 16 bits in `far`, or all of them where that is not enough.
enum { CN_FAR = 192 };
typedef struct { uint8_t *code, *far; const uint8_t *code_end, *far_end; } CnBytes;
static inline void cn_write(CnBytes *y, uint32_t c) {
    if (c < CN_FAR) { *y->code++ = (uint8_t)c; return; }
    c -= CN_FAR;
    const int all = c >> 16 >= 255 - CN_FAR;
    *y->code++ = (uint8_t)(all ? 255 : CN_FAR + (c >> 16));
    cn_put(y->far, 2, c & 0xffff); y->far += 2;
    if (all) { cn_put(y->far, 2, c >> 16); y->far += 2; }
}
static inline int cn_over(const CnBytes *y, int more) { return y->far_end - y->far < more; }
static inline uint32_t cn_next(CnBytes *y, int *bad) {
    const uint32_t c = *y->code++, all = c == 255;
    if (c < CN_FAR) return c;
    if (cn_over(y, all ? 4 : 2)) { *bad = 1; return 0; }
    uint32_t v = cn_get(y->far, 2) | (all ? cn_get(y->far + 2, 2) : c - CN_FAR) << 16;
    y->far += all ? 4 : 2;
    return v + CN_FAR;
}
// Codes the corners of a list, or restores them. s->v has room for r->size. Returns 0 for data that no packer writes.
static int cn_run(uint8_t *b, const CnRun *r, CnState *s, CnBytes *y, int back, const uint8_t **between) {
    const uint32_t low = r->wide == 2 ? 0xffff : 0xffffffffu;
    const int gap = r->step - 3 * r->wide;
    uint8_t *p = b + r->at;
    int bad = 0;
    if (back && y->code_end - y->code < 3 * r->count) return 0;
    cn_start(s);
    for (int64_t i = 0; i < r->count; i++, p += r->step) {
        uint32_t t[3], g[CN_GUESSES];
        for (int k = 0; k < 3; k++) {
            const int n = cn_guesses(s, t, k, low, g);
            if (back) { t[k] = cn_value(s, g, n, low, cn_next(y, &bad)); if (bad) return 0; }
            else t[k] = cn_get(p + k * r->wide, r->wide);
            if (t[k] >= r->size) return 0;
            if (back) cn_put(p + k * r->wide, r->wide, t[k]); else cn_write(y, cn_code(s, g, n, low, t[k]));
        }
        if (back && i + 1 < r->count) for (int j = 0; j < gap; j++) p[3 * r->wide + j] = *(*between)++;     // what lies between them
        if (cn_first(t) && s->top > 2) cn_start(s);               // the next surface
        cn_learn(s, t);
    }
    return 1;
}
static inline int64_t cn_end(const CnRun *r) { return r->at + (r->count - 1) * r->step + 3 * r->wide; }
static int cn_sound(const CnRun *r, int64_t n) {
    return (r->wide == 2 || r->wide == 4) && r->step >= 3 * r->wide && r->step <= 3 * r->wide + 4 && r->count > 0 && r->count <= n / r->step + 1 && r->size > 0 && r->size <= 3 * r->count
        && r->at >= 0 && r->at <= n - 3 * r->wide - (r->count - 1) * r->step;
}

static inline int cn_read(const uint8_t *b, int64_t p, int wide, uint32_t *t) {          // returns whether its corners are all different
    for (int k = 0; k < 3; k++) t[k] = cn_get(b + p + k * wide, wide);
    return t[0] != t[1] && t[1] != t[2] && t[0] != t[2];
}
// Do so many triples from p on look like triangles that share edges?
static int cn_seems(const uint8_t *b, int64_t p, int wide, int step) {
    uint32_t t[CN_SEEN][3];
    int bad = 0, shared = 0, runs = 0, fresh = 0;
    for (int i = 0; i < CN_SEEN; i++) {
        bad += !cn_read(b, p + (int64_t)i * step, wide, t[i]);
        if (wide == 4 && (t[i][0] | t[i][1] | t[i][2]) >> 26) return 0;
        if (bad > 1 + i / 16) return 0;
    }
    uint32_t was[256];
    memset(was, 255, sizeof was);
    for (int i = 0; i < CN_SEEN; i++) for (int k = 0; k < 3; k++) { uint32_t *const w = &was[t[i][k] * 0x9E3779B1u >> 24]; fresh += *w != t[i][k]; *w = t[i][k]; }
    if (fresh < CN_SEEN / 3) return 0;                          // a surface has half as many corners as triangles
    uint64_t seen[256] = {0};                                     // edges by their hash, 0 for none, which would be from 0 to 0
    for (int i = 0; i < CN_SEEN; i++) {
        int is = 0;
        for (int k = 0; k < 3; k++) { const uint32_t u = t[i][k], v = t[i][(k + 1) % 3]; is |= seen[(v * 0x9E3779B1u ^ u * 0x85EBCA6Bu) >> 24] == ((uint64_t)v << 32 | u); }
        for (int k = 0; k < 3; k++) { const uint32_t u = t[i][k], v = t[i][(k + 1) % 3]; seen[(u * 0x9E3779B1u ^ v * 0x85EBCA6Bu) >> 24] = (uint64_t)u << 32 | v; }
        shared += is;
        runs += i && t[i][0] == t[i - 1][0] && t[i][1] == t[i - 1][1] && t[i][2] == t[i - 1][2];
    }
    return shared >= CN_SEEN / 8 && runs < CN_SEEN / 8;
}
// Does a list start at p whose corners are counted from 0 on, each when it is first named?
static int cn_begins(const uint8_t *b, int64_t p, int wide, int step) {
    uint32_t t[3], top = 3;
    int bad = 0;
    for (int i = 1; i < CN_SEEN; i++) {
        bad += !cn_read(b, p + (int64_t)i * step, wide, t);
        const uint32_t was = top;
        for (int k = 0; k < 3; k++) if (t[k] > top) top = t[k];
        if (top > 2 * was + 64) return 0;
        bad += top > was + 3;                                     // here and there a number is left out
        if (bad > 1 + i / 16) return 0;
    }
    return top >= CN_SEEN / 4;
}
// The list that starts with the triangle at p. Its count is 0 if there is none. s has room for `room` corners, and gets more if need be.
static CnRun cn_grow(const uint8_t *b, int64_t n, int64_t p, int wide, int step, CnState *s, int64_t *room, int64_t *work) {
    CnRun r = {p, 0, 0, wide, step};
    uint32_t t[3];
    const int64_t all = (n - 3 * wide - p) / step + 1;
    cn_start(s); s->fresh = 0;
    int64_t good = 0, shared = 0, last = -1, fresh = 0;
    uint32_t bad = 0, high = 0, size = 0;
    for (int64_t i = 0; i < all && *work > 0; i++, --*work) {
        uint32_t g[CN_GUESSES];
        int is = 0;
        cn_read(b, p + i * step, wide, t);
        const uint32_t top = t[0] > t[1] ? t[0] > t[2] ? t[0] : t[2] : t[1] > t[2] ? t[1] : t[2];
        if (wide == 4 && top > 2 * (int64_t)high + 4096) break;
        if (top >= *room) {
            const int64_t more = wide == 2 ? 65536 : 2 * (int64_t)top + 1024;
            s->v = got(realloc(s->v, (size_t)more * sizeof *s->v)); memset(s->v + *room, 0, (size_t)(more - *room) * sizeof *s->v); *room = more;
        }
        for (int k = 0; k < 3; k++) {
            const int c = cn_guesses(s, t, k, wide == 2 ? 0xffff : 0xffffffffu, g);
            for (int j = 0; j < c; j++) if (g[j] == t[k]) { is += k || !j; good++; shared += k && t[k] <= s->top; }
            if (t[k] > high) high = t[k];
        }
        if (is) { last = i; size = high + 1; fresh = s->fresh; }
        bad = bad << 1 | !is;
        if (__builtin_popcount(bad) > 24) break;
        if ((i & 255) == 255 && (good * 10 < 6 * i || fresh * 4 < i)) return r;                 // not worth the time
        if (cn_first(t) && s->top > 2) cn_start(s);
        cn_learn(s, t);
    }
    if (++last >= CN_LEAST && good * 10 >= 9 * last && shared * 4 >= last && fresh * 3 >= last && size <= 3 * last) { r.count = last; r.size = size; }     // 3 of 10 numbers are among the guesses
    return r;
}
typedef uint16_t CnWords __attribute__((vector_size(32)));
// Are there three words in a row, from one of the 32 bytes on, that are at most 3 and not all 0?
static inline int cn_low(const uint8_t *b) {
    CnWords v[6];
    for (int i = 0; i < 6; i++) memcpy(&v[i], b + i, 32);
    const CnWords is = (CnWords)(((v[0] | v[2] | v[4]) - 1) < 3) | (CnWords)(((v[1] | v[3] | v[5]) - 1) < 3);
    uint64_t w[4];
    memcpy(w, &is, 32);
    return (w[0] | w[1] | w[2] | w[3]) != 0;
}
static int cn_find(const uint8_t *b, int64_t n, CnRun *runs) {                      // CN_RUNS of them at the most
    static const uint8_t WAYS[3][3] = {{2, 6, 2}, {4, 12, 4}, {4, 13, 1}};           // the width, the step, and the step to the next place to look; 13: with a byte that says 3 before each
    int count = 0;
    int64_t from = 0, work = 1024 + n / 2, tried = 256 + n / 256, room = 0;             // the triangles that may be followed for nothing, with a good reason and with a weak one
    CnState s = {0};
    for (int64_t x = 0; x < n && count < CN_RUNS; x += CN_EVERY) {
        CnRun best = {0};
        const int64_t at = x < from ? from : x;
        // May the first triangle of all be here, with corners from 0 to 3? Then the three words from there on are no more than 3, and not all 0.
        for (int64_t q = at; q < x + CN_EVERY && !best.count && work > 0; q += 32) {
            if (q + 48 <= n && !cn_low(b + q)) continue;
            for (int64_t p = q; p < q + 32 && p < x + CN_EVERY && p + CN_SEEN * 6 <= n && !best.count && work > 0; p++) {
                uint64_t v; memcpy(&v, b + p, 8);
                uint32_t t[3];
                if (v & 0x0000fffcfffcfffcull || !(v << 16)) continue;
                if (cn_read(b, p, 2, t) && cn_begins(b, p, 2, 6)) best = cn_grow(b, n, p, 2, 6, &s, &room, &work);
                if (!(v & 0xfffffffcfffffffcull) && cn_read(b, p, 4, t)) for (int step = 12; step < 14 && !best.count && p + CN_SEEN * step <= n; step++)
                    if (cn_begins(b, p, 4, step)) best = cn_grow(b, n, p, 4, step, &s, &room, &work);
            }
        }
        if (!(x / CN_EVERY % CN_LOOK)) for (int w = 0; w < 3 && !best.count; w++) {
            const int wide = WAYS[w][0], step = WAYS[w][1];
            for (int64_t p = at + (step == 13), end = p + step; p < end && !best.count && tried > 0; p += WAYS[w][2]) {
                if (p + CN_SEEN * step > n) break;
                if (step == 13) { int is = 1; for (int i = 0; i < 8; i++) is &= b[p - 1 + 13 * i] == b[p - 1]; if (!is) continue; }
                if (cn_seems(b, p, wide, step)) {
                    int64_t left = n;
                    best = cn_grow(b, n, p, wide, step, &s, &room, &left);
                    if (!best.count) tried -= n - left;
#ifdef CN_SAY
                    static int fails, sum; if (!best.count) fails++, sum += n - left, fprintf(stderr, "fail %d at %ld wide %d: %ld triangles, in all %d\n", fails, (long)p, wide, (long)(n - left), sum);
#endif
                }
            }
        }
        if (!best.count) continue;
        // The next surface looks like more of this one for a while, even if it starts between two triangles
        const int64_t end = cn_end(&best), look = best.at + (best.count > CN_LEAST + CN_SEEN ? best.count - CN_SEEN : CN_LEAST) * best.step;
        for (int64_t p = look + 1; p < end && p + CN_SEEN * best.step <= n; p++) {
            uint32_t t[3];
            if ((p - best.at) % best.step && cn_read(b, p, best.wide, t) && cn_first(t) && cn_begins(b, p, best.wide, best.step)) { best.count = (p - best.at) / best.step; break; }
        }
        runs[count++] = best;
        from = cn_end(&best);
        x = from / CN_EVERY * CN_EVERY - CN_EVERY;                  // the next one may start right there
    }
    free(s.v);
    return count;
}
