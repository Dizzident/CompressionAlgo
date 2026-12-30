// What the parts of long data are told of each other.
//
// Several threads code long data, each its own part, and none sees what the others have. So what comes again in another part would have to be learned anew: on 16 threads, archives
// took 8% more than on one. But the packer has all of it. It looks for stretches that are in another part too and says so: "from here on it goes on as from there". That becomes the
// match, as if the predictor had found it by itself.
//
// No place is named that isn't at least TL_APART nearer to the start of its part. So when the parts are restored side by side, they seldom wait for each other, and the one that is
// the farthest behind never does: any number of threads can restore them, one by turns. The packer has no need to wait at all. (With a table that all parts share and fill in step,
// files got 1% smaller still, but restoring took 40% longer, for the waiting.)
#pragma once
#include <pthread.h>
#include <stddef.h>
#ifndef TL_WORTH
#define TL_WORTH 64             // the shortest stretch that is named, in bytes, where a byte takes one bit: naming it takes 2 to 5 bytes, and well known data hardly more
#endif
#ifndef TL_NEAR
#define TL_NEAR 4096            // how far a place may be from where one of the last few would go on, to be named by that
#endif
#ifndef TL_CHEAP
#define TL_CHEAP 16             // and by how much it may be shorter
#endif
#ifndef TL_THREADS
#define TL_THREADS 6            // for the search. They wait for each other after each round, so more of them take longer
#endif
enum {
    TL_STEP = 1 << 12, TL_APART = TL_STEP + 64,                        // what is told comes before each so many bytes. With 16 KB, 9 MB of a table that came 5 times took 1.42 MB, not 0.60
    TL_LEAST = 32, TL_MOST = 512,                                      // the shortest stretch is between these
    TL_ROUND = 1 << 16, TL_OWN = 19, TL_ALL = 22, TL_SPARSE = 3, TL_SOON = 12, TL_KEPT = 4
};
typedef struct { int32_t at, from; int part; } Told;                   // byte `at` of this part goes on as byte `from` of that part
typedef struct { Told *p; int64_t n, room; } ToldList;
typedef struct {
    int parts; int64_t first;                                          // part 0 is the one that all others go on from
    uint8_t *arena; int64_t start[MAXJOBS + 2], len[MAXJOBS + 2];      // where the bytes of each part begin, with a copy of part 0 before them
} Parts;
typedef struct { int64_t apart[TL_KEPT]; int part[TL_KEPT]; } ToldLast;                  // the last few that were named, the newest first; part 0: none

static int64_t tl_layout(Parts *a) {                                   // from parts, first and len: where all begin. Returns the length of the arena
    int64_t o = 64;
    for (int k = 1; k < a->parts; k++) { a->start[k] = o + a->first; o += (a->first + a->len[k] + 127) / 64 * 64; }
    return o;
}
static void tl_tell(ToldList *l, int64_t at, int64_t from, int part) {
    if (l->n == l->room) { l->room = 2 * l->room + 64; l->p = got(realloc(l->p, (size_t)l->room * sizeof *l->p)); }
    l->p[l->n++] = (Told){(int32_t)at, (int32_t)from, part};
}
static void tl_last(ToldLast *r, int by, int64_t apart, int part) {    // it takes the place of entry `by`, or if that is -1, of the oldest, and comes to the front
    for (int i = by < 0 ? TL_KEPT - 1 : by; i > 0; i--) { r->apart[i] = r->apart[i - 1]; r->part[i] = r->part[i - 1]; }
    r->apart[0] = apart; r->part[0] = part;
}
static int tl_nearest(const ToldLast *r, int64_t apart, int part) {    // the one that this is named by, or -1
    int64_t best = TL_NEAR;
    int by = -1;
    for (int i = 0; i < TL_KEPT; i++) if (r->part[i] == part && llabs(apart - r->apart[i]) < best) { best = llabs(apart - r->apart[i]); by = i; }
    return by;
}

// ---------------------------------------------------------------- where is it the same?
// A round takes TL_ROUND bytes of each part. They are looked up among what all parts had before that round, and then join it. So the outcome doesn't depend on the threads.
typedef struct { uint32_t at, own, all; } ToldPlace;                   // where 16 bytes begin, and their entries in the two tables
typedef struct {
    uint32_t *own;                                                     // where the first part and this one had them last, + 1
    ToldPlace *place;
    int many, shortest;
    int64_t skip, end;                                                 // the predictor has a match up to `skip`; `end`: where the last one that was named stopped being the same
    ToldLast last;
} ToldFinder;
static inline uint32_t tl_four(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return mx_mix(v * 0x9E3779B1u); }
static int tl_places(const uint8_t *in, int64_t from, int64_t to, ToldPlace *p) {        // one place in 4, chosen by its first 4 bytes, so that the same ones are taken wherever they come
    int n = 0;
    for (int64_t i = from; i < to; i++) { p[n].at = (uint32_t)i; n += !(tl_four(in + i) >> 16 & TL_SPARSE); }
    for (int k = 0; k < n; k++) { const uint64_t h = mx_farhash(in + p[k].at + 16); p[k].own = (uint32_t)(h >> (64 - TL_OWN)); p[k].all = (uint32_t)(h >> (64 - TL_ALL)); }
    return n;
}
static int64_t tl_same(const uint8_t *a, const uint8_t *b, int64_t most) {               // how many bytes; 0 if less than 16
    int64_t k = 0;
    if (most < 16 || memcmp(a, b, 16)) return 0;
    while (k + 8 <= most) { uint64_t x, y; memcpy(&x, a + k, 8); memcpy(&y, b + k, 8); if (x != y) return k + (__builtin_ctzll(x ^ y) >> 3); k += 8; }
    while (k < most && a[k] == b[k]) k++;
    return k;
}
static void tl_search(const Parts *a, int k, ToldFinder *f, const uint32_t *all, int64_t from, int64_t to, ToldList *l) {
    const uint8_t *const in = a->arena + a->start[k], *const base = in - a->first;
    const int64_t n = a->len[k];
    f->many = tl_places(in, from, least(to, n - 16), f->place);
    for (int e = 0; e < f->many; e++) {
        if (e + TL_SOON < f->many) { __builtin_prefetch(&f->own[f->place[e + TL_SOON].own], 1); __builtin_prefetch(&all[f->place[e + TL_SOON].all]); }
        const int64_t i = f->place[e].at;
        uint32_t *const own = &f->own[f->place[e].own];
        const int64_t mine = (int64_t)*own - 1;
        *own = (uint32_t)(i + a->first) + 1;
        if (i < f->skip) continue;
        const uint32_t v = all[f->place[e].all];
        int z = (int)(v & 63) + 1;
        int64_t q = v >> 6, far = 0;
        if (v && z != k && q + TL_APART <= i) far = tl_same(a->arena + a->start[z] + q, in + i, least(n - i, a->len[z] - q));
        for (int x = 0; x < TL_KEPT; x++) {                            // one of the last few that goes on after a gap is named in fewer bits
            const int y = f->last.part[x];
            const int64_t w = i - f->last.apart[x], more = y && w >= 0 ? tl_same(a->arena + a->start[y] + w, in + i, least(n - i, a->len[y] - w)) : 0;
            if (more && more + TL_CHEAP > far) { far = more; z = y; q = w; }
        }
        if (!far) continue;
        const int64_t near = mine >= 0 ? tl_same(base + mine, in + i, n - i) : 0;
        // The predictor finds that by itself. Where it ends, the other place may still go on, and is named then if that pays. When it was named at once for being longer, a map whose
        // lines come again and again took 34% more on 8 threads.
        if (near) { f->skip = i + near; continue; }
        const uint8_t *const there = a->arena + a->start[z];
        int64_t back = 0;
        while (back < q && i - back > f->end + 1 && i - back > 1 && there[q - back - 1] == in[i - back - 1]) back++;
        const int64_t apart = i - q;
        const int by = tl_nearest(&f->last, apart, z);
        if (far + back < (by < 0 ? f->shortest : f->shortest / 2)) continue;
        const int goes_on = by == 0 && f->last.apart[0] == apart && i - back - f->end <= MX_MISS;        // the predictor keeps to it for so long
        f->skip = f->end = i + far;
        if (!goes_on) { tl_last(&f->last, by, apart, z); tl_tell(l, i - back, q - back, z); }
    }
}
static void tl_note(const ToldFinder *f, int k, uint32_t *all) {       // of several, the one farthest from its part's start stays, whoever comes first
    for (int e = 0; e < f->many; e++) {
        if (e + TL_SOON < f->many) __builtin_prefetch(&all[f->place[e + TL_SOON].all], 1);
        uint32_t *const p = &all[f->place[e].all], v = f->place[e].at << 6 | (uint32_t)(k - 1);        // a part has less than 2^26 bytes, and there are 64 at most
        uint32_t was = __atomic_load_n(p, __ATOMIC_RELAXED);
        while (was < v && !__atomic_compare_exchange_n(p, &was, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
}
static void tl_find(const Parts *a, int shortest, ToldList *lists) {
    int64_t longest = 0;
    for (int k = 1; k < a->parts; k++) { lists[k] = (ToldList){0}; if (a->len[k] > longest) longest = a->len[k]; }
    void *part[2];
    uint32_t *const tables = tables_new(2, (const size_t[]){(size_t)4 << TL_ALL, (size_t)4 << TL_OWN}, part), *const all = part[0], *const start = part[1];
    ToldPlace *const some = got(malloc((TL_ROUND + 1) * sizeof *some));
    const uint8_t *const p = a->arena + a->start[1] - a->first;
    for (int64_t i = 0; i < a->first - 16; i += TL_ROUND) {
        const int many = tl_places(p, i, least(i + TL_ROUND, a->first - 16), some);
        for (int e = 0; e < many; e++) start[some[e].own] = some[e].at + 1;
    }
    free(some);
    ToldFinder f[MAXJOBS + 2];
#pragma omp parallel num_threads((int)least(g_threads, TL_THREADS)) if (g_threads > 1)
    {
#pragma omp for schedule(dynamic, 1)
        for (int k = 1; k < a->parts; k++) {
            f[k] = (ToldFinder){.own = got(malloc((size_t)4 << TL_OWN)), .place = got(malloc((TL_ROUND + 1) * sizeof(ToldPlace))), .shortest = shortest};
            memcpy(f[k].own, start, (size_t)4 << TL_OWN);
        }
        for (int64_t r = 0; r < longest; r += TL_ROUND) {
#pragma omp for schedule(dynamic, 1)
            for (int k = 1; k < a->parts; k++) tl_search(a, k, &f[k], all, r, r + TL_ROUND, &lists[k]);
#pragma omp for schedule(dynamic, 1)
            for (int k = 1; k < a->parts; k++) tl_note(&f[k], k, all);
        }
    }
    for (int k = 1; k < a->parts; k++) { free(f[k].own); free(f[k].place); }
    free(tables);
}

// ---------------------------------------------------------------- how it is said
typedef struct { uint16_t more[2], kept[TL_KEPT], gap[32], far[2][64]; ToldLast before; int some; } ToldCode;      // some: was there one before the last step?
static void tl_code_new(ToldCode *t) {
    *t = (ToldCode){.some = 0};
    uint16_t *const p = t->more;
    for (size_t i = 0; i < offsetof(ToldCode, before) / sizeof *p; i++) p[i] = 2048;
}
static int tl_bit(Coder *c, int bit, uint16_t *p) {
    bit = code(c, bit, *p < 32 ? 32 : *p > 4064 ? 4064 : *p);
    *p = (uint16_t)(bit ? *p + ((4096 - *p) >> 4) : *p - (*p >> 4));
    return bit;
}
static int64_t tl_number(Coder *c, int64_t v, uint16_t *p, int deep) {        // how many bits it has comes first, in `deep` bits
    const int bits = c->dec ? 0 : ilog2u((uint64_t)v);
    int node = 1;
    for (int i = deep - 1; i >= 0; i--) node = node * 2 + tl_bit(c, bits >> i & 1, &p[node]);
    node -= 1 << deep;
    if (node < 2) return node;
    uint64_t x = 1;
    for (int i = node - 2; i >= 0; i--) x = x << 1 | (uint64_t)code(c, (int)(v >> i) & 1, 2048);
    return (int64_t)x;
}
// What concerns the TL_STEP bytes of part k from `step` on: those of l from *next on, or when restoring, all that get into l. Returns 0 if a place can't be.
static int tl_say(Coder *c, const Parts *a, int k, int64_t step, ToldList *l, int64_t *next, ToldCode *t) {
    const int64_t end = least(step + TL_STEP, a->len[k] - 1);          // a match begins with the byte after one that is coded here, and before the part's end
    int64_t at = step;
    int some = 0;
    while (at < end) {
        const Told *const s = !c->dec && *next < l->n && l->p[*next].at <= end ? &l->p[*next] : NULL;
        if (!tl_bit(c, s != NULL, &t->more[some || t->some])) break;
        const int64_t gap = tl_number(c, s ? s->at - at - 1 : 0, t->gap, 5), is = s ? s->at - s->from : 0;
        int by = s ? tl_nearest(&t->before, is, s->part) : -1, part = 0;
        for (int i = 0; ; i++) {
            if (i == TL_KEPT) { by = -1; break; }
            if (tl_bit(c, by == i, &t->kept[i])) { by = i; break; }
        }
        int64_t apart;
        if (by < 0) {
            for (int i = 5; i >= 0; i--) part = part * 2 + code(c, s ? (s->part - 1) >> i & 1 : 0, 2048);
            part++;
            apart = tl_number(c, is, t->far[0], 6);
        } else {
            const int64_t d = is - t->before.apart[by], z = tl_number(c, d < 0 ? -2 * d - 1 : 2 * d, t->far[1], 6);
            part = t->before.part[by];
            apart = t->before.apart[by] + (z & 1 ? -(z >> 1) - 1 : z >> 1);
        }
        at += gap + 1;
        if (c->dec) {
            if (at > end || part < 1 || part >= a->parts || part == k || apart < TL_APART || apart > at || at - apart >= a->len[part]) return 0;
            tl_tell(l, at, at - apart, part);
        }
        tl_last(&t->before, by, apart, part);
        some = 1; (*next)++;
    }
    t->some = some;
    return 1;
}
// As the predictor of part k takes them, whose place 0 is where its copy of the first part begins
static void tl_matches(const Parts *a, int k, const ToldList *l, MxTold *to) {
    const int64_t off = a->start[k] - a->first;
    for (int64_t i = 0; i < l->n; i++) {
        const Told *const t = &l->p[i];
        to[i] = (MxTold){a->first + t->at, a->start[t->part] + t->from - off, a->start[t->part] + a->len[t->part] - off};
    }
    to[l->n].at = INT64_MAX;
}

// ---------------------------------------------------------------- packing and restoring
// The bytes that it takes to restore the parts: all are begun before the first of them ends.
static int64_t tl_takes(int64_t n, int64_t first, int parts) {
    const int64_t all = n + (parts + 1) * (first + 256);               // the arena, whose place then the data take, to put the first part's places back
    const int64_t most = (n - first) / (parts - 1) + (parts << LN_STEP);          // the longest part
    return all + parts * (ln_takes(n, first + most) + (1ll << 18));    // what is told of a step takes 0.2 MB at the most
}
static void tl_pack(const Parts *a, const Ln *m, int list, int shortest, Buf *b) {        // the arena is full; b[k] gets part k
    ToldList told[MAXJOBS + 2];
    tl_find(a, shortest, told);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int k = 1; k < a->parts; k++) {
        const int64_t end = a->first + a->len[k];
        Ln *const own = ln_fork(m, a->first, end);
        MxTold *const matches = got(malloc((size_t)(told[k].n + 1) * sizeof *matches));
        tl_matches(a, k, &told[k], matches);
        own->f.named = 1; own->f.told = matches; own->f.due = matches->at;
        Coder c;
        coder_init_enc(&c, 2 * a->len[k]);
        ToldCode t;
        tl_code_new(&t);
        int64_t next = 0, at = 0;
        do {
            tl_say(&c, a, k, at, &told[k], &next, &t);
            own->pause = a->first + (at += TL_STEP);
            ln_code(&c, a->arena + a->start[k] - a->first, a->first, end, own, list);
        } while (own->paused);
        b[k].n = coder_finish(&c); b[k].p = c.out;
        ln_free(own); free(matches); free(told[k].p);
    }
}
typedef struct {
    Ln *own; Coder c; ToldCode code; ToldList told; MxTold *matches; int64_t room;
    int64_t done, need[MAXJOBS + 2];                                   // so many bytes are there; and so many of each other part have to be, before it goes on
    int busy, over;
} Restored;
static void tl_needs(const Parts *a, int k, Restored *p, int64_t ptr, int64_t more) {        // a match at place ptr, which may go on for so many bytes
    const int64_t at = ptr + a->start[k] - a->first;
    int z = 1;
    while (z + 1 < a->parts && at >= a->start[z + 1] - a->first) z++;
    const int64_t upto = least(at - a->start[z] + more + 1, a->len[z]);
    if (z != k && upto > p->need[z]) p->need[z] = upto;
}
static int tl_prepare(const Parts *a, int k, Restored *p) {            // what is told before the next step, and what that needs. 0: it can't be
    int64_t next = 0;
    p->told.n = 0;                                                     // those before are used up
    if (!tl_say(&p->c, a, k, p->done, &p->told, &next, &p->code)) return 0;
    if (p->told.n + 1 > p->room) { p->room = 2 * p->told.n + 64; free(p->matches); p->matches = got(malloc((size_t)p->room * sizeof *p->matches)); }
    tl_matches(a, k, &p->told, p->matches);
    MxMatch *const f = &p->own->f;
    f->told = p->matches; f->due = p->matches->at;
    for (int64_t i = 0; i < p->told.n; i++) tl_needs(a, k, p, p->matches[i].ptr, p->done + TL_STEP - p->told.p[i].at);
    if (f->len > 0) tl_needs(a, k, p, f->ptr, TL_STEP);
    if (f->len2 > 0) tl_needs(a, k, p, f->ptr2, TL_STEP);
    return 1;
}
static int tl_next(const Parts *a, const Restored *all, int mine) {    // the same part again, whose tables are near, or else the one that is the farthest behind; 0: all have to wait
    int k = 0;
    for (int j = 0; j < a->parts; j++) {
        const int i = j ? j : mine;
        const Restored *const p = &all[i];
        if (!i || p->busy || p->over || (k && p->done >= all[k].done)) continue;
        int ready = 1;
        for (int z = 1; z < a->parts && ready; z++) ready = all[z].done >= p->need[z];
        if (ready && !j) return i;
        if (ready) k = i;
    }
    return k;
}
static int tl_restore(const Parts *a, const Ln *m, const uint8_t *first, int list, const uint8_t *const *from, const int64_t *size) {        // into the arena. 0: it can't be
    Restored *const all = got(calloc((size_t)a->parts, sizeof *all));
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t moved = PTHREAD_COND_INITIALIZER;
    int bad = 0, left = a->parts - 1;
#pragma omp parallel num_threads((int)least(g_threads, a->parts - 1)) if (g_threads > 1)
    {
        int mine = 0;
        pthread_mutex_lock(&lock);
        while (left && !bad) {
            const int k = tl_next(a, all, mine);
            if (!k) { pthread_cond_wait(&moved, &lock); continue; }
            Restored *const p = &all[mine = k];
            p->busy = 1;
            pthread_mutex_unlock(&lock);
            uint8_t *const y = a->arena + a->start[k] - a->first;
            int fine = 1, over = 0;
            if (!p->own) {
                memcpy(y, first, (size_t)a->first);
                coder_init_dec(&p->c, from[k], size[k]);
                p->own = ln_fork(m, a->first, a->first + a->len[k]);
                p->own->f.named = 1;
                tl_code_new(&p->code);
            } else {
                p->own->pause = a->first + p->done + TL_STEP;
                ln_code(&p->c, y, a->first, a->first + a->len[k], p->own, list);
                over = !p->own->paused;
                fine = !coder_over(&p->c);
                pthread_mutex_lock(&lock);                             // others may wait for this
                if (fine) p->done = over ? a->len[k] : p->own->paused - a->first;
                pthread_cond_broadcast(&moved);
                pthread_mutex_unlock(&lock);
            }
            if (fine && !over) fine = tl_prepare(a, k, p);
            if (over) { ln_free(p->own); free(p->matches); free(p->told.p); p->own = NULL; p->matches = NULL; p->told.p = NULL; }
            pthread_mutex_lock(&lock);
            p->busy = 0; p->over = over; left -= over; bad |= !fine;
            pthread_cond_broadcast(&moved);
        }
        pthread_mutex_unlock(&lock);
    }
    for (int k = 1; k < a->parts; k++) if (all[k].own) { ln_free(all[k].own); free(all[k].matches); free(all[k].told.p); }
    free(all);
    return !bad;
}
