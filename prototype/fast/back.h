// Words foretold by how far back they last stood.
//
// Records repeat more than their text. "The third number is the one that stood 40 words ago, the next is that of 2 words ago" holds for each of
// them, though all their numbers are new. So each word is noted as a distance: how many words ago the same one stood, or 0 if it is new. These
// distances are a text too, of a few signs that come again and again, and the last three or six of them foretell the next. That names the word.
//
// Nothing is told in advance. A word is letters, digits, points, dashes and lines below; all that isn't is a gap.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "match.h"
#define BK_IN static __attribute__((always_inline)) inline

#ifndef BK_TAB
#define BK_TAB 16                              // log2 of the entries of each context, at most
#endif
#ifndef BK_PAYS
#define BK_PAYS 10                             // of the bytes that are hard to foretell, so many of 100 have to be won
#endif
// Contexts: the last six distances, and the last three. BK_BITS: log2 of the words that are remembered, at most, so a distance has as many bits
#define BK_QUIET 3                              // an entry that said something else each time, so often in a row, isn't believed until it was right once
enum { BK_WAYS = 2, BK_BITS = 16, BK_GAP = 3 };
typedef struct { uint16_t d; uint8_t check, after, n, miss; } BkEntry;     // the distance that came; whose entry it is; the byte behind the word; how often in a row; how often in a row it changed
typedef struct {
    int on, bits, tb, hit, way;                // bits, tb: log2 of the words remembered, and of the entries; hit: how many bytes of this word were right; way: whose word is foretold
    int gaps, gap;                             // how many bytes of a gap have come, up to BK_GAP; and the last one
    uint32_t cnt, h;                           // words so far; the hash of this one
    int64_t from, ptr;                         // where this one began, or -1; where the byte is that should come next, or -1
    int64_t to[BK_WAYS]; uint32_t key[BK_WAYS]; BkEntry e[BK_WAYS];      // where the foretold words begin, or -1; and what is known of them.
    uint64_t past[2];                          // the last eight distances, the newest in the lowest bits of the first
    uint32_t *start, *hash; int32_t *seen;     // of the last words: where they began, and what they were; by what they were: the last such word + 1
    BkEntry *tab;
} Back;

BK_IN int bk_word(int b) {                     // is b part of a word?
    static const uint64_t is[4] = {0x03ff600000000000, 0x07fffffe87fffffe, ~0ull, ~0ull};
    return is[b >> 6] >> (b & 63) & 1;
}
BK_IN uint32_t bk_mix(uint64_t x) { x *= 0x9E3779B97F4A7C15ull; x ^= x >> 32; x *= 0xD6E8FEB86659FD93ull; return (uint32_t)(x >> 32); }
static int bk_bits(int64_t n) { const int b = ilog2u((uint64_t)n) - 2; return b < 8 ? 8 : b > BK_BITS ? BK_BITS : b; }
static int bk_tab(int64_t n) { const int b = ilog2u((uint64_t)n) - 3; return b < 7 ? 7 : b > BK_TAB ? BK_TAB : b; }
static size_t bk_room(int64_t n) { return ((size_t)12 << bk_bits(n)) + ((BK_WAYS * sizeof(BkEntry)) << bk_tab(n)); }     // for data of n bytes
static void bk_parts(Back *y, void *all) {
    const size_t w = (size_t)1 << y->bits;
    y->start = all; y->hash = y->start + w; y->seen = (int32_t *)(y->hash + w); y->tab = (BkEntry *)(y->seen + w);
}
static void bk_new(Back *y, int64_t n) {
    memset(y, 0, sizeof *y);
    y->on = 1; y->bits = bk_bits(n); y->tb = bk_tab(n); y->from = y->ptr = -1;
    bk_parts(y, got(calloc(bk_room(n), 1)));
    for (int o = 0; o < BK_WAYS; o++) y->to[o] = -1;
}
static void bk_free(Back *y) { if (y->on) { free(y->start); y->on = 0; } }
static void bk_fork(Back *y, const Back *a) {  // goes on from a on its own, y being a copy of it
    if (!a->on) return;
    const size_t all = ((size_t)12 << a->bits) + ((BK_WAYS * sizeof(BkEntry)) << a->tb);
    bk_parts(y, memcpy(got(malloc(all)), a->start, all));
    y->from = y->ptr = -1; y->hit = 0; y->gaps = 0;                    // its bytes don't follow on those of a
    for (int o = 0; o < BK_WAYS; o++) y->to[o] = -1;
}
BK_IN BkEntry *bk_entry(const Back *y, int o) { return &y->tab[((size_t)o << y->tb) + (y->key[o] >> (32 - y->tb))]; }
// Which words may begin here, behind this gap?
BK_IN void bk_look(Back *y) {
    const uint64_t gap = (uint64_t)(y->gap | y->gaps << 8) << 48;
    y->key[0] = bk_mix((y->past[0] ^ gap * 5) + (y->past[1] & 0xffffffff) * 0xC2B2AE3D27D4EB4Full);
    y->key[1] = bk_mix((y->past[0] & 0xffffffffffff) | gap);
    for (int o = 0; o < BK_WAYS; o++) {
        const BkEntry e = *bk_entry(y, o);
        y->e[o] = e;
        y->to[o] = e.check == (y->key[o] & 255) && e.d && e.d <= y->cnt ? (int64_t)y->start[(y->cnt - e.d) & ((1u << y->bits) - 1)] : -1;
    }
}
// The one that is surest, of those that begin with what has come of this word, up to byte i
BK_IN void bk_pick(Back *y, const uint8_t *buf, int64_t i) {
    const size_t have = y->from < 0 ? 0 : (size_t)(i - y->from);
    int most = -1;
    y->ptr = -1;
    for (int o = 0; o < BK_WAYS; o++) if (y->to[o] >= 0 && y->e[o].n > most && y->e[o].miss < BK_QUIET && (!have || !memcmp(buf + y->to[o], buf + y->from, have))) { most = y->e[o].n; y->way = o; y->ptr = y->to[o] + (int64_t)have; }
}
static __attribute__((noinline)) void bk_done(Back *y, int b) {      // b came behind a word
    const uint32_t me = y->cnt++, all = (1u << y->bits) - 1, v = y->h;
    int32_t *const slot = &y->seen[v >> (32 - y->bits)];
    const int64_t last = (int64_t)*slot - 1;
    const uint16_t d = last >= 0 && (int64_t)me - last <= (int64_t)all && y->hash[last & all] == v ? (uint16_t)(me - last) : 0;
    *slot = (int32_t)(me + 1); y->start[me & all] = (uint32_t)y->from; y->hash[me & all] = v;
    for (int o = 0; o < BK_WAYS; o++) {
        BkEntry *const e = bk_entry(y, o);
        const uint8_t check = (uint8_t)y->key[o];
        const int is = e->check == check, same = is && e->d == d;
        *e = (BkEntry){d, check, (uint8_t)b, (uint8_t)(same ? e->n + (e->n < 7) : 0), (uint8_t)(same ? 0 : is ? e->miss + (e->miss < 15) : 0)};
    }
    y->past[1] = y->past[1] << 16 | y->past[0] >> 48; y->past[0] = y->past[0] << 16 | d;
    y->from = -1; y->gaps = 0; y->gap = 0;
}
BK_IN void bk_seen(Back *y, const uint8_t *buf, int64_t i, int b) {  // byte i was b
    if (bk_word(b)) {
        if (y->from < 0) {
            if (y->gaps == BK_GAP && y->ptr < 0) { bk_look(y); bk_pick(y, buf, i); }
            y->from = i; y->h = 0; y->hit = 0;
        }
        y->h = (y->h + (uint32_t)b + 1) * 0x9E3779B1u; y->h ^= y->h >> 15;
        if (y->ptr >= 0) { if (buf[y->ptr] == b) { y->ptr++; y->hit++; } else bk_pick(y, buf, i + 1); }
        return;
    }
    if (y->from >= 0) bk_done(y, b);
    const int again = y->gaps && y->gap == b;
    y->gaps += y->gaps < BK_GAP; y->gap = b; y->hit = 0;
    if (again && y->gaps == BK_GAP) { y->ptr = -1; return; }          // in a row of blanks or lines, no word is foretold before one begins
    bk_look(y); bk_pick(y, buf, i + 1);
}
// The byte that should come next, or 0; and above it, how surely, below 32
BK_IN uint32_t bk_next(const Back *y, const uint8_t *buf) {
    if (y->ptr < 0) return 0;
    const int b = buf[y->ptr], o = y->way;
    return (uint32_t)(bk_word(b) ? b : y->e[o].after) | (uint32_t)(o * 16 + y->e[o].n * 2 + (y->hit > 0)) << 8;
}

// Hard bytes are those that the last one after the same 4 doesn't foretell. Of 100, how many are foretold by distances, less twice the wrong ones?
static int bk_worth(const uint8_t *in, int64_t n) {
    enum { LOOKED = 1 << 16 };
    const int64_t w = n < LOOKED ? n : LOOKED;
    in += (n - w) / 2;
    Back y;
    uint8_t *const last = got(calloc(1 << 16, 1));
    bk_new(&y, w);
    int64_t right = 0, wrong = 0, hard = 0; uint32_t c4 = 0;
    for (int64_t i = 0; i < w; i++) {
        uint8_t *const l = &last[c4 * 0x9E3779B1u >> 16];
        const uint32_t e = bk_next(&y, in);
        if (e && *l != (e & 255) && y.e[y.way].n) { right += (e & 255) == in[i]; wrong += (e & 255) != in[i]; }
        hard += *l != in[i]; *l = in[i]; c4 = c4 << 8 | in[i];
        bk_seen(&y, in, i, in[i]);
    }
    bk_free(&y); free(last);
    return (int)((right - 2 * wrong) * 100 / (hard + 1));
}
