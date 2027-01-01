// Numbers that follow from the packed streams. Archives keep a checksum of each text and both of its lengths, before the stream, after it, or in a list at the end.
// They can't be foretold from what stands around them, so they cost their full size, though the decoder can work them out.
//
// No format is known here. The checksums of all streams (CRC-32, as nearly everything uses) are looked for in the bytes between the streams. Where some are found, a rule says
// how to know such a place: which four bytes stand how far before it in most cases, and which of the lengths come after the checksum. The bytes at these places are taken out.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "coder.h"

enum { FD_RULES = 6, FD_LONGEST = 3, FD_FAR = 40, FD_FEWEST = 3, FD_WORTH = 48 };   // the last: how many bytes have to go, as the rules take some too
enum { FD_SUM = 1, FD_PACKED = 2, FD_TEXT = 3 };         // the checksum, the length of the stream, and that of its text, each as 4 bytes, the low one first
typedef struct { uint32_t sum; int64_t packed, text; } FdStream;
typedef struct { uint8_t mark[4], kind[FD_LONGEST]; int at, n; int64_t next; } FdRule;     // the numbers begin `at` bytes after the start of the mark
typedef struct { int64_t at, stream; int rule; } FdHole;
typedef struct { uint16_t is[FD_RULES][8], other[FD_RULES], longer[32]; } FdNotes;
// How far away another stream is than the one that was expected: how long that number is, by questions that learn, and then its bits below the highest.
static int64_t fd_jump(FdNotes *m, Coder *c, int64_t next, int64_t w) {
    const uint64_t u = c->dec ? 0 : zigzag(w - next);
    int bits = 0;
    while (bits < 32 && code_p(c, bits < 31 && u >> (bits + 1) != 0, &m->longer[bits], 4)) bits++;
    must(bits < 32);
    uint64_t v = 1;
    for (int b = bits - 1; b >= 0; b--) v = v << 1 | (uint64_t)code(c, (int)(u >> b & 1), 2048);
    return next + unzigzag(v);
}

static uint32_t fd_table[8][256];
static void fd_init(void) {
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xedb88320u : 0); fd_table[0][i] = c; }
    for (int t = 1; t < 8; t++) for (int i = 0; i < 256; i++) fd_table[t][i] = fd_table[t - 1][i] >> 8 ^ fd_table[0][fd_table[t - 1][i] & 255];
}
static pthread_once_t fd_once = PTHREAD_ONCE_INIT;
static uint32_t fd_sum(const uint8_t *p, int64_t n) {
    pthread_once(&fd_once, fd_init);
    uint32_t c = ~0u;
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        v ^= c;
        c = fd_table[7][v & 255] ^ fd_table[6][v >> 8 & 255] ^ fd_table[5][v >> 16 & 255] ^ fd_table[4][v >> 24 & 255] ^ fd_table[3][v >> 32 & 255] ^ fd_table[2][v >> 40 & 255] ^ fd_table[1][v >> 48 & 255] ^ fd_table[0][v >> 56];
    }
    while (n-- > 0) c = c >> 8 ^ fd_table[0][(c ^ *p++) & 255];
    return ~c;
}
static inline uint32_t fd_is(const FdStream *s, int kind) { return kind == FD_SUM ? s->sum : (uint32_t)(kind == FD_PACKED ? s->packed : s->text); }
static inline int fd_fits(const FdRule *r, const FdStream *s, const uint8_t *p) {
    for (int k = 0; k < r->n; k++) if (memcmp(p + 4 * k, (uint32_t[1]){fd_is(s, r->kind[k])}, 4)) return 0;
    return 1;
}
// Which stream has which checksum.
typedef struct { int32_t *slot; int bits; } FdIndex;
static inline uint32_t fd_slot(const FdIndex *x, uint32_t sum) { return sum * 2654435761u >> (32 - x->bits); }
static void fd_index(FdIndex *x, const FdStream *s, int64_t ns) {
    x->bits = 4;
    while ((1ll << x->bits) < 4 * ns) x->bits++;
    x->slot = got(malloc(sizeof(int32_t) << x->bits));
    memset(x->slot, -1, sizeof(int32_t) << x->bits);
    for (int64_t i = ns - 1; i >= 0; i--) {               // of streams with the same text, all are in, the first of them last
        uint32_t h = fd_slot(x, s[i].sum);
        while (x->slot[h] >= 0) h = (h + 1) & ((1u << x->bits) - 1);
        x->slot[h] = (int32_t)i;
    }
}
static int64_t fd_which(const FdIndex *x, const FdStream *s, uint32_t sum) {
    for (uint32_t h = fd_slot(x, sum); x->slot[h] >= 0; h = (h + 1) & ((1u << x->bits) - 1)) if (s[x->slot[h]].sum == sum) return x->slot[h];
    return -1;
}
// The rules for the bytes between the streams. Returns how many there are.
static int fd_find(const uint8_t *p, int64_t n, const FdStream *s, int64_t ns, const FdIndex *x, FdRule *rules) {
    typedef struct { int64_t at, stream; } Hit;
    Hit *hit = NULL;
    int64_t hits = 0, cap = 0, last = -4;
    int nr = 0;
    for (int64_t i = 0; i + 4 <= n; i++) {
        uint32_t v;
        memcpy(&v, p + i, 4);
        if (v == 0 || i < last + 4) continue;
        const int64_t w = fd_which(x, s, v);
        if (w < 0) continue;
        if (hits == cap) { cap = cap * 2 + 256; hit = got(realloc(hit, (size_t)cap * sizeof *hit)); }
        hit[hits++] = (Hit){i, w};
        last = i;
    }
    while (hits >= FD_FEWEST && nr < FD_RULES) {
        // The mark that most of the first few places have in common.
        FdRule best = {.n = 1};
        int64_t most = 0;
        for (int64_t h = 0; h < hits && h < 8; h++) for (int d = 4; d <= FD_FAR && d <= hit[h].at; d++) {
            const uint8_t *const m = p + hit[h].at - d;
            int64_t same = 0;
            for (int64_t k = 0; k < hits && k < 256; k++) same += hit[k].at >= d && !memcmp(p + hit[k].at - d, m, 4);
            if (same > most) { most = same; memcpy(best.mark, m, 4); best.at = d; }
        }
        if (most < FD_FEWEST) break;
        int64_t left = 0, mine = 0, there = 0, after[FD_LONGEST][4] = {{0}};
        for (int64_t k = 0; k < hits; k++) {
            if (hit[k].at < best.at || memcmp(p + hit[k].at - best.at, best.mark, 4)) { hit[left++] = hit[k]; continue; }
            mine++;
            for (int f = 1; f < FD_LONGEST && hit[k].at + 4 * f + 4 <= n; f++) for (int kind = FD_PACKED; kind <= FD_TEXT; kind++)
                after[f][kind] += !memcmp(p + hit[k].at + 4 * f, (uint32_t[1]){fd_is(&s[hit[k].stream], kind)}, 4);
        }
        hits = left;
        best.kind[0] = FD_SUM;
        for (int f = 1; f < FD_LONGEST; f++) {
            const int kind = after[f][FD_PACKED] >= after[f][FD_TEXT] ? FD_PACKED : FD_TEXT;
            if (after[f][kind] * 10 < mine * 9) break;
            best.kind[best.n++] = (uint8_t)kind;
        }
        for (int64_t i = 0; i + 4 <= n; i++) there += !memcmp(p + i, best.mark, 4);
        if (there <= 4 * mine) rules[nr++] = best;       // else it is no mark
    }
    free(hit);
    return nr;
}
// Goes through the bytes between the streams, and takes the numbers out that follow from these, or, when decoding, leaves holes for them: `in` has what is left of them then, and
// `out` gets n bytes. Returns how many bytes there are without the numbers. Both sides see the same bytes before each mark, so only whether it is one is noted.
// `fixed`: places among all the bytes, in order, that have to stay when packing, since the decoder needs them before it fills the holes.
static int64_t fd_walk(FdNotes *m, Coder *c, const uint8_t *in, int64_t have, uint8_t *out, int64_t n, const FdStream *s, int64_t ns, const FdIndex *x, FdRule *rules, int nr, const int64_t *fixed, int64_t nf, FdHole **holes, int64_t *nh) {
    const int dec = c->dec;
    int64_t i = 0, o = 0, q = 0, cap = 0, hole = -1;      // read, written, and the place among all the bytes
    int len = 0, clean = 0, was = 0;
    uint32_t seen = 0, marks[FD_RULES];
    for (int r = 0; r < nr; r++) { memcpy(&marks[r], rules[r].mark, 4); rules[r].next = 0; }
    while (q < n) {
        if (q == hole) {
            if (dec) { memset(out + q, 0, (size_t)len); } else i += len;
            q += len; hole = -1; clean = 0;
            continue;
        }
        if (dec) must(i < have);
        const uint8_t b = in[i++];
        if (dec) out[q] = b; else out[o++] = b;
        q++; clean++;
        seen = seen >> 8 | (uint32_t)b << 24;
        if (clean < 4 || hole >= 0) continue;
        for (int r = 0; r < nr; r++) if (seen == marks[r]) {
            FdRule *const u = &rules[r];
            const int64_t at = q - 4 + u->at;
            int64_t w = u->next;
            int is = 0;                                   // 0: none, 1: of the next stream, 2: of another
            while (nf && *fixed < q) { fixed++; nf--; }       // behind us; q never falls, but `at` may
            int stays = 0;
            for (int64_t f = 0; f < nf && fixed[f] < at + 4 * u->n; f++) stays |= fixed[f] >= at;
            if (!dec && !stays && at + 4 * u->n <= n) {
                if (w < ns && fd_fits(u, &s[w], in + at)) is = 1;
                else {
                    uint32_t v;
                    memcpy(&v, in + at, 4);
                    w = fd_which(x, s, v);
                    is = w >= 0 && fd_fits(u, &s[w], in + at) ? 2 : 0;
                }
            }
            if (!code_p(c, is > 0, &m->is[r][was], 4)) { was = was << 1 & 7; break; }
            was = (was << 1 & 7) | 1;
            if (code_p(c, is == 2, &m->other[r], 4)) w = fd_jump(m, c, u->next, w);
            must(w >= 0 && w < ns && at + 4 * u->n <= n);
            u->next = w + 1;
            hole = at; len = 4 * u->n;
            if (dec) {
                must(!coder_over(c));
                must((g_held += (int64_t)sizeof **holes) <= g_hold_most);
                if (*nh == cap) { cap = cap * 2 + 256; *holes = got(realloc(*holes, (size_t)cap * sizeof **holes)); }
                (*holes)[(*nh)++] = (FdHole){at, w, r};
            }
            break;
        }
    }
    if (dec) must(i == have);
    return dec ? i : o;
}
