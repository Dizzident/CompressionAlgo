// Fields foretold by relations between columns, as a database would state them: "this field is what column 5 held in the last row whose column
// 2 was the same as here", "it is the same as column 3 of this row", or "as column 7 of the row before". Contexts of the last bytes can't say
// that where other fields lie between. Nothing is told in advance: where a field turns out to be one that was seen before, the columns in which
// that row agrees with this one are tried as keys from then on, and those that hold are kept.
//
// What ends a field is one byte, or any of a set, and a trial on a window of the data chooses it. So this serves tables, but also JSON,
// markup and logs, whose lines or objects are rows as well.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "match.h"
#ifndef RL_PAYS
#define RL_PAYS 6            // relations are used from so many bytes foretold in 1024 on, that aren't clear without them
#endif
#ifndef RL_HOPE
#define RL_HOPE -80
#endif
#ifndef RL_CLEAR
#define RL_CLEAR 10
#endif
#ifndef RL_FROM
#define RL_FROM 4096
#endif
#ifndef RL_KEEP
#define RL_KEEP 20           // log2 of how many fields are remembered, the last ones: 9 MiB. All of them could take 9 times as much as the data, and that for each thread
#endif
#define RL_IN static __attribute__((always_inline)) inline

enum { RL_COLS = 200, RL_C = 4, RL_PREV = 254, RL_THIS = 255, RL_BITS = 17, RL_LEAST = 40, RL_NEW = 50, RL_FIRM = 60, RL_WAYS = 5, RL_KEPT = 1 << RL_KEEP, RL_IN_KEPT = RL_KEPT - 1 };
typedef struct { uint8_t k, s, score, used; } RlRule;    // the field is that of column s, in the last row with the same in column k; or in this row, or the one before
typedef struct {
    int on, end, by;                           // what ends a row, and a field
    int col, cols, conf, hit;                  // cols: how many the last row had; conf, hit: of the rule that foretells: how well it holds, how many bytes were right
    int32_t cnt, row, prev, who;               // fields so far; the first of this row, and of the one before, or -1; the one that this one should be
    int64_t from, ptr;                         // where this field began; where the byte is that should come next, or -1
    uint32_t h, turn;
    uint32_t *start, *hash; uint8_t *at;       // each of the last RL_KEPT fields: where it began, what it was, in which column
    int32_t *rows, *seen;                      // by column and value: the last such row; by value: the last such field; + 1
    int32_t what[RL_C];                        // the fields that the rules of this column point at, or -1
    RlRule rule[RL_COLS][RL_C];
} Relate;

RL_IN uint32_t rl_hash(uint32_t a, uint32_t b) { return mx_mix(mx_mix(a * 0x9E3779B1u + b + 1) + b * 0x85EBCA6Bu); }
RL_IN int rl_ends(int b, int by) {             // does b end a field? by: the byte that does, or 0 for a set: all but letters, digits and what often joins them
    if (by) return b == by;
    const int word = (uint32_t)((b | 32) - 'a') < 26 || (uint32_t)(b - '0') < 10 || b >= 128 || b == '_';
    return !word && b != '.' && b != '-' && b != '/' && b != '+' && b != ' ';
}
RL_IN int32_t rl_place(int32_t field) { return field & RL_IN_KEPT; }
RL_IN size_t rl_room(int64_t n) { return (size_t)(n + 1 < RL_KEPT ? n + 1 : RL_KEPT); }      // for data of n bytes
static int rl_way(int w) { return w < RL_WAYS - 1 ? ",\t;|"[w] : 0; }
static void rl_new(Relate *r, int64_t n, int end, int by) {
    memset(r, 0, sizeof *r);
    r->on = 1; r->end = end; r->by = by; r->ptr = -1; r->prev = -1;
    r->start = got(malloc(4 * rl_room(n))); r->hash = got(malloc(4 * rl_room(n))); r->at = got(malloc(rl_room(n)));
    r->rows = got(calloc(1 << RL_BITS, 4)); r->seen = got(calloc(1 << RL_BITS, 4));
    for (int j = 0; j < RL_C; j++) r->what[j] = -1;
}
static void rl_free(Relate *r) { if (r->on) { free(r->start); free(r->hash); free(r->at); free(r->rows); free(r->seen); r->on = 0; } }
// Goes on from a on its own, for data that ends at n.
static void rl_fork(Relate *r, const Relate *a, int64_t n) {
    if (!a->on) return;
    const size_t all = rl_room(n), have = rl_room(a->cnt) < all ? rl_room(a->cnt) : all;
    #define COPY(to, size, count, all) r->to = got(malloc((size) * (all))); memcpy(r->to, a->to, (size) * (count))
    COPY(start, 4, have, all); COPY(hash, 4, have, all); COPY(at, 1, have, all); COPY(rows, 4, 1 << RL_BITS, 1 << RL_BITS); COPY(seen, 4, 1 << RL_BITS, 1 << RL_BITS);
    #undef COPY
}
// The rule that holds best, of those whose field begins with what has come of this one, up to byte i. That field began before this one, so all
// that is read lies before byte i.
static void rl_pick(Relate *r, const uint8_t *buf, int64_t i) {
    const size_t have = (size_t)(i - r->from);
    int best = -1, most = RL_LEAST;
    for (int j = 0; j < RL_C; j++) if (r->what[j] >= 0 && r->rule[r->col][j].score > most && (!have || !memcmp(buf + r->start[rl_place(r->what[j])], buf + r->from, have))) { most = r->rule[r->col][j].score; best = j; }
    r->who = best < 0 ? -1 : r->what[best];
    r->ptr = best < 0 ? -1 : (int64_t)r->start[rl_place(r->who)] + (int64_t)have;
    r->conf = most >> 4;
}
static void rl_begin(Relate *r, const uint8_t *buf, int64_t i) {     // a field begins at i
    r->from = i; r->h = 0; r->hit = 0;
    for (int j = 0; j < RL_C; j++) {
        const RlRule q = r->rule[r->col][j];
        int32_t row = -1;
        r->what[j] = -1;
        if (!q.used) continue;
        if (q.k == RL_THIS) row = r->row;
        else if (q.k == RL_PREV) row = r->prev;
        else if (q.k < r->col) {
            const uint32_t v = r->hash[rl_place(r->row + q.k)];
            row = r->rows[rl_hash(v, q.k) >> (32 - RL_BITS)] - 1;
            if (row >= 0 && (row <= r->cnt - RL_KEPT || row + q.k >= r->cnt || r->at[rl_place(row + q.k)] != q.k || r->hash[rl_place(row + q.k)] != v)) row = -1;
        }
        if (row >= 0 && row + q.s < r->cnt && r->at[rl_place(row + q.s)] == q.s) r->what[j] = row + q.s;
    }
    rl_pick(r, buf, i);
}
static void rl_offer(Relate *r, int k, int s) {     // a rule that would have been right here: it takes the place of the worst, unless that is firm
    RlRule *const q = r->rule[r->col];
    int low = 0;
    for (int j = 0; j < RL_C; j++) {
        if (!q[j].used) { low = j; break; }
        if (q[j].k == k && q[j].s == s) return;
        if (q[j].score < q[low].score) low = j;
    }
    if (!q[low].used || q[low].score <= RL_FIRM) q[low] = (RlRule){(uint8_t)k, (uint8_t)s, RL_NEW, 1};
}
static __attribute__((noinline)) void rl_done(Relate *r, const uint8_t *buf, int64_t i, int b) {     // byte i, b, ended a field
    const int c = r->col, me = r->cnt++;
    const uint32_t v = r->h;
    r->start[rl_place(me)] = (uint32_t)r->from; r->hash[rl_place(me)] = v; r->at[rl_place(me)] = (uint8_t)c;
    int right = 0;
    for (int j = 0; j < RL_C; j++) if (r->what[j] >= 0) {
        uint8_t *const s = &r->rule[c][j].score;
        if (r->hash[rl_place(r->what[j])] == v) { *s = (uint8_t)(*s + ((255 - *s + 7) >> 3)); right = 1; }
        else *s = (uint8_t)(*s - ((*s + 3) >> 2));
    }
    if (i > r->from) {
        int32_t *const slot = &r->seen[rl_hash(v, RL_COLS) >> (32 - RL_BITS)];
        const int32_t q = *slot - 1;
        *slot = me + 1;
        if (!right && q >= 0 && q - RL_COLS > me - RL_KEPT && r->hash[rl_place(q)] == v) {      // its whole row is remembered
            const int s = r->at[rl_place(q)];
            const int32_t row = q - s;
            if (row == r->row) rl_offer(r, RL_THIS, s);
            else {
                if (row == r->prev) rl_offer(r, RL_PREV, s);
                int m = 0, key = -1;                      // one of the columns that agree, each as likely
                for (int k = 0; k < c; k++) if (r->hash[rl_place(r->row + k)] && r->hash[rl_place(row + k)] == r->hash[rl_place(r->row + k)] && r->at[rl_place(row + k)] == k) { m++; if ((r->turn++ * 0x9E3779B1u >> 16) % (unsigned)m == 0) key = k; }
                if (key >= 0) rl_offer(r, key, s);
            }
        }
    }
    if (b == r->end || c == RL_COLS - 1) {
        for (int k = 0; k <= c; k++) if (r->hash[rl_place(r->row + k)]) r->rows[rl_hash(r->hash[rl_place(r->row + k)], (uint32_t)k) >> (32 - RL_BITS)] = r->row + 1;
        r->prev = r->row; r->cols = c + 1; r->row = r->cnt; r->col = 0;
    } else r->col++;
    rl_begin(r, buf, i + 1);
}
RL_IN void rl_seen(Relate *r, const uint8_t *buf, int64_t i, int b) {    // byte i was b
    if (rl_ends(b, r->by) || b == r->end) { rl_done(r, buf, i, b); return; }
    r->h = (r->h + (uint32_t)b + 1) * 0x9E3779B1u; r->h ^= r->h >> 15;
    if (r->ptr >= 0) { if (buf[r->ptr] == b) { r->ptr++; r->hit++; } else rl_pick(r, buf, i + 1); }
}
// The byte that should come next, or 0; and above it, how surely, below 32
RL_IN uint32_t rl_next(const Relate *r, const uint8_t *buf) {
    if (r->ptr < 0) return 0;
    int b = buf[r->ptr];
    if (r->by && (b == r->by || b == r->end)) b = r->col == r->cols - 1 ? r->end : r->by;
    return (uint32_t)b | (uint32_t)(r->conf * 2 + (r->hit > 0)) << 8;
}

// Of 1024 bytes, how many would be foretold rightly that the last byte after the same 4 doesn't foretell as well? *worth: these, less twice the wrong ones.
static int rl_share(const uint8_t *in, int64_t n, int end, int by, int *worth) {
    Relate *const r = got(malloc(sizeof *r));
    uint8_t *const last = got(calloc(1 << 16, 1));
    rl_new(r, n, end, by);
    int64_t right = 0, wrong = 0;
    uint32_t c4 = 0;
    for (int64_t i = 0; i < n; i++) {
        uint8_t *const l = &last[c4 * 0x9E3779B1u >> 16];
        if (r->ptr >= 0) { const int e = (int)(rl_next(r, in) & 255); if (*l != e) { right += e == in[i]; wrong += e != in[i]; } }
        *l = in[i]; c4 = c4 << 8 | in[i];
        rl_seen(r, in, i, in[i]);
    }
    rl_free(r); free(r); free(last);
    *worth = (int)((right - 2 * wrong) * 1024 / (n + 1));
    return right * 1024 >= RL_PAYS * n && right * 5 >= wrong * 6 ? 1 : 0;
}
// 0 if the relations don't pay, or 1 + which way to end fields; *end: what ends rows
static int rl_choose(const uint8_t *in, int64_t n, int *end) {
    enum { SHORT = 1 << 14, LONG = 1 << 16 };
    if (n < RL_FROM) return 0;
    const int64_t w = n < LONG ? n : LONG;
    in += (n - w) / 2;
    int64_t count[256] = {0};
    for (int64_t i = 0; i < w; i++) count[in[i]]++;
    *end = count['\n'] > w / 3000 ? '\n' : '}';
    if (count[*end] < 4) return 0;
    int64_t all = 0;                                     // what the set ends
    for (int b = 0; b < 256; b++) all += b != *end && rl_ends(b, 0) ? count[b] : 0;
    int may[RL_WAYS], ways = 0, best = 0, most = 0;
    for (int k = 0; k < RL_WAYS; k++) {
        const int64_t ends = rl_way(k) ? count[rl_way(k)] : all;
        if (ends < 2 * count[*end]) continue;
        if (!rl_way(k) && ways && count[rl_way(may[0])] == all) continue;      // the same fields again
        may[ways++] = k;
    }
    for (int i = 0; i < ways; i++) {
        const int by = rl_way(may[i]);
        int worth, pays = 0;
        if (w > SHORT) {
            pays = rl_share(in, SHORT, *end, by, &worth);
            if (worth < RL_HOPE) continue;               // hopeless: most prose and code
        }
        if (!(pays && ways == 1 && worth >= RL_CLEAR)) pays = rl_share(in, w, *end, by, &worth);
        if (pays && (!best || worth > most)) { best = 1 + may[i]; most = worth; }
    }
    return best;
}
