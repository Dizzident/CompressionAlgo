// LZW undone. The other packer whose streams lie inside data, mostly in small pictures: codes of 3 to
// 12 bits, in blocks that say their length. Most writers are greedy, so the output follows from what is
// inside and from a few habits: after how many codes they start afresh, and how long their blocks are.
// Others start afresh when it suits them, or now and then use a shorter string than they could. What
// can't be foretold is noted. A stream counts as one only if packing it again gives the same bytes.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { LZ_FRESH = 0, LZ_OTHER = 1, LZ_SHORTER = 1 };        // a note: a fresh start where none was foretold, or none where one was; another code; or a string that is so many symbols shorter, plus LZ_SHORTER
// Habits: the longest string, by the older or the newer code if two stand for it; none but single symbols; or just runs of one symbol, as was usual while LZW was patented. The last kind knows
// only the runs of the symbol that came first after a fresh start, and starts afresh for a run wherever that takes fewer codes, and else when codes are about to get wider.
enum { LZ_LONGEST = 0, LZ_NEWEST = 1, LZ_SINGLE = 2, LZ_RUNS = 3, LZ_HABITS = 4 };
typedef struct { uint32_t gap; uint16_t what, code; } LzNote;                // after so many more codes
typedef struct {
    uint8_t *text; int64_t n, cap;
    int64_t len;               // the bytes of its blocks, without the 0 that ends them
    int64_t every;             // the codes between two fresh starts, or 0
    int block;                 // the length of every block but the last
    int spare;                 // whether a byte of 0 follows the last code
    int loose;                 // whether a block ends only after a whole code, and so may be a byte longer
    int noted, habit;          // whether there are notes, and what the writer does by habit then
    LzNote *note; int64_t notes, noteroom;
    uint16_t *code; int64_t codes, coderoom;             // all codes, as they were read
} LzStream;
static inline int64_t lz_most_notes(int64_t n) { return n / 4 + 16; }
static void lz_free(LzStream *s) { free(s->text); free(s->note); free(s->code); }

// The blocks of data one after the other. Returns their bytes, or -1 if they don't end in a 0 or vary in length.
static int64_t lz_join(const uint8_t *in, int64_t n, uint8_t **data, LzStream *s) {
    int64_t i = 0, k = 0;
    int least = 256, most = 0;
    while (i < n && in[i]) {
        if (i + 1 + in[i] >= n) return -1;
        if (in[i + 1 + in[i]] || !i) { least = in[i] < least ? in[i] : least; most = in[i] > most ? in[i] : most; }
        else if (in[i] > most) return -1;
        if (most > least + 1) return -1;
        k += in[i]; i += 1 + in[i];
    }
    if (i >= n || k < 16) return -1;
    s->block = least; s->loose = most > least;
    s->len = i;
    *data = malloc(k + 8);
    memset(*data + k, 0, 8);
    for (int64_t a = 0, b = 0; a < i; a += 1 + in[a]) { memcpy(*data + b, in + a + 1, in[a]); b += in[a]; }
    return k;
}

#define LZ_BYTE(b) do { if (!room) { if (o >= most) return -1; out[o++] = (uint8_t)size; room = size; } if (o >= most) return -1; out[o++] = (uint8_t)(b); room--; } while (0)
// With `loose`, a block ends after a whole code, once it has s->block bytes. If room is 0, no block is open, or its length is right already.
#define LZ_CODE(c) do { acc |= (uint64_t)(c) << fill; fill += w; while (fill >= 8) { LZ_BYTE(acc); acc >>= 8; fill -= 8; } if (s->loose && room && size - room >= s->block) { out[o - (size - room) - 1] = (uint8_t)(size - room); room = 0; } } while (0)

// The strings that a writer knows: by the code of all symbols but the last, and that one.
typedef struct { uint32_t key[1 << 14], age; uint16_t val[1 << 14], len[4097]; } LzTable;       // keys of another age are free places, so starting afresh takes no time
static void lz_forget(LzTable *t) { if (t->age % 4095 == 0) { memset(t->key, 0, sizeof t->key); t->age = 0; } t->age++; }
static inline uint32_t lz_place(const LzTable *t, int prefix, int symbol) {      // where the string is, or a free place for it
    const uint32_t k = t->age << 20 | (uint32_t)prefix << 8 | (uint32_t)symbol;
    uint32_t h = ((k & 0xfffff) * 2654435761u) >> 18;
    while (t->key[h] >> 20 == t->age && t->key[h] != k) h = (h + 1) & ((1 << 14) - 1);
    return h;
}
// The code of the longest string at `at` that has no more than `most` symbols. *len: how many it has
static inline int lz_longest(const LzTable *t, const uint8_t *text, int64_t at, int64_t n, int64_t most, int *len) {
    int c = text[at];
    int64_t i = at + 1;
    const int64_t end = n - at > most ? at + most : n;
    for (; i < end; i++) { const uint32_t h = lz_place(t, c, text[i]); if (t->key[h] >> 20 != t->age) break; c = t->val[h]; }
    *len = (int)(i - at);
    return c;
}
// Goes through s->text as the writer did. With `real`, the codes as they were read, it writes the notes, no more than `limit`; else it goes by them and packs into out.
// Returns the bytes, or the number of notes; -1 if there are too many, or if they make no sense.
static __attribute__((always_inline)) inline int64_t lz_walk(LzStream *s, int m, uint8_t *out, int64_t most, const uint16_t *real, int64_t limit) {
    OWN(LzTable, t, 1);
    const int clear = 1 << m, size = s->loose ? s->block + 1 : s->block, habit = s->habit, few = m < 3 ? 9 : clear - 2;
    uint64_t acc = 0;
    int fill = 0, w = m + 1, next = clear + 2, old = -1, skipped = 0;
    int64_t o = 0, room = 0, codes = 0, at = 0, q = 0, k = 0, since = 0;     // q: of the real codes; k: of the notes; since: codes since the last note
    int64_t start = 0, run = 0, longest = 0;            // where the run of like symbols at `at` begins and ends; the longest run that is known, of `symbol`
    int first = 0, plain = 0, symbol = -1;              // in the run after a fresh start; in one that is written symbol by symbol
    const int64_t n = s->n;
#define LZ_NOTE(a, b) do { if (k >= limit) return -1; s->note[k++] = (LzNote){(uint32_t)since, (uint16_t)(a), (uint16_t)(b)}; since = 0; } while (0)
    lz_forget(t);
    for (int i = 0; i < clear; i++) t->len[i] = 1;
    if (!real) LZ_CODE(clear); else q = 1;
    while (1) {
        const int due = !real && k < s->notes && s->note[k].gap == since, what = due ? s->note[k].what : -1;
        int foretold = s->every && codes == s->every && !skipped && at < n;
        if (habit == LZ_RUNS && at < n) {
            if (at == run) { start = at; while (run < n && s->text[run] == s->text[at]) run++; first = plain = 0; }
            const int begins = at == start;
            if (!codes) { first = begins; plain = !begins; longest = 0; }
            else if (!skipped && codes >= few && (begins || plain)) foretold = 1;
            else if (begins && run - at > 1) {
                const int64_t r = run - at, known = longest > 1 && s->text[at] == symbol;
                int64_t k2 = 1;
                while (k2 * (k2 + 1) < 2 * r) k2++;     // the codes that it takes after a fresh start
                foretold = !skipped && 1 + k2 < (known ? (r + longest - 1) / longest : r);
                plain = !known;
            }
        }
        const int fresh = real ? real[q] == clear : foretold ^ (what == LZ_FRESH);
        if (what == LZ_FRESH || (real && fresh != foretold)) {
            if (real) LZ_NOTE(LZ_FRESH, 0); else { k++; since = 0; }
            if (foretold) { skipped = 1; continue; }
        }
        if (fresh) {
            if (!real) LZ_CODE(clear);
            lz_forget(t);
            w = m + 1; next = clear + 2; codes = 0; old = -1; skipped = 0; q++;
            continue;
        }
        if (at >= n) break;
        int len = 0, c = lz_longest(t, s->text, at, n, habit == LZ_SINGLE ? 1 : habit != LZ_RUNS ? INT32_MAX : first ? run - at : plain || s->text[at] != symbol || !longest ? 1 : longest < run - at ? longest : run - at, &len);
        if (real ? real[q] != c : due) {
            if (real) {
                const int is = real[q], l = is < clear ? 1 : is == next ? t->len[old] + 1 : t->len[is];
                int l2 = 0;
                if (l < len && lz_longest(t, s->text, at, n, l, &l2) == is) LZ_NOTE(LZ_SHORTER + len - l, 0); else LZ_NOTE(LZ_OTHER, is);
                c = is; len = l;
            } else {
                if (what == LZ_OTHER) {
                    c = s->note[k].code;
                    if (c >= clear + 2 ? c > next || (c == next && old < 0) || c > 4095 : c >= clear) return -1;
                    len = c < clear ? 1 : c == next ? t->len[old] + 1 : t->len[c];
                } else c = lz_longest(t, s->text, at, n, len - (what - LZ_SHORTER) < 1 ? 1 : len - (what - LZ_SHORTER), &len);
                if (len > n - at) return -1;
                k++; since = 0;
            }
            since--;                                    // this code comes after the note
        }
        if (!real) LZ_CODE(c);
        if (first) { symbol = s->text[at]; longest++; }
        q++; codes++; since++;
        at += len;
        if (at < n && next < 4096) {
            const uint32_t h = lz_place(t, c, s->text[at]);
            if (t->key[h] >> 20 != t->age || habit == LZ_NEWEST) { t->key[h] = t->age << 20 | (uint32_t)c << 8 | s->text[at]; t->val[h] = (uint16_t)next; }
            t->len[next] = (uint16_t)(len + 1);
        }
        old = c;
        if (next <= 4096) { if (next == 1 << w && w < 12) w++; next++; }       // the width follows the reader's table, which is one behind
    }
    if (real) return k;
    if (k < s->notes) return -1;
    LZ_CODE(clear + 1);
    if (fill) LZ_BYTE(acc);
    if (s->spare) LZ_BYTE(0);
    if (room) out[o - (size - room) - 1] = (uint8_t)(size - room);
    return o;
#undef LZ_NOTE
}
static int64_t lz_pack_noted(const LzStream *s, int m, uint8_t *out, int64_t most) { return lz_walk((LzStream *)s, m, out, most, NULL, 0); }
// Tells what the writer did by the habit that takes the fewest notes, if they are few enough to be worth it.
static int lz_note(LzStream *s, int m, int64_t every) {
    int64_t limit = s->len / 8 + 1, count = -1;
    if (limit > lz_most_notes(s->n)) limit = lz_most_notes(s->n);
    int habit = 0;
    int64_t often = 0;
    if (limit + 1 > s->noteroom) { s->noteroom = limit + 1; free(s->note); s->note = malloc((size_t)s->noteroom * sizeof *s->note); }
    s->noted = 1;
    for (int i = 0; i <= 2 * LZ_HABITS; i++) {          // each habit, with a regular number of codes and without; then once more the best one
        const int last = i == 2 * LZ_HABITS;
        if (last && count < 0) break;
        s->habit = last ? habit : i % LZ_HABITS; s->every = last ? often : i < LZ_HABITS ? every : 0;
        const int64_t k = lz_walk(s, m, NULL, 0, s->code, last ? count : limit);
        if (last) s->notes = k;
        else if (k >= 0) { count = limit = k; habit = s->habit; often = s->every; if (limit) limit--; }
    }
    if (count < 0) s->noted = 0;
    return s->noted;
}

// Packs s->text with symbols of m bits into out. Returns the bytes, or -1 past `most`.
static int64_t lz_pack(const LzStream *s, int m, uint8_t *out, int64_t most) {
    if (s->noted) return lz_pack_noted(s, m, out, most);
    OWN(LzTable, t, 1);
    const int clear = 1 << m;
    uint64_t acc = 0;
    int fill = 0, w = m + 1, next = clear + 2;
    int64_t o = 0, room = 0, codes = 0;            // room: what is left of the block
    const int size = s->loose ? s->block + 1 : s->block;
    const int64_t total = s->n;
    LZ_CODE(clear);
    lz_forget(t);
    int64_t i = 0;
    int prefix = total ? s->text[i++] : -1;
    while (prefix >= 0) {
        int found = 0;
        uint32_t h = 0;
        while (i < total) {
            h = lz_place(t, prefix, s->text[i]);
            found = t->key[h] >> 20 == t->age;
            if (!found) break;
            prefix = t->val[h]; i++;
        }
        LZ_CODE(prefix);
        codes++;
        if (i >= total) prefix = -1;
        else {
            if (next < 4096) { t->key[h] = t->age << 20 | (uint32_t)prefix << 8 | s->text[i]; t->val[h] = (uint16_t)next; }
            prefix = s->text[i++];
        }
        // the width follows the reader's table, which is one behind
        if (next <= 4096) { if (next == 1 << w && w < 12) w++; next++; }
        if (codes == s->every && prefix >= 0) {
            LZ_CODE(clear);
            lz_forget(t);
            w = m + 1; next = clear + 2; codes = 0;
        }
    }
    LZ_CODE(clear + 1);
    if (fill) LZ_BYTE(acc);
    if (s->spare) LZ_BYTE(0);
    if (room) out[o - (size - room) - 1] = (uint8_t)(size - room);   // the last block is shorter
    return o;
}

// Unpacks the blocks at in[0], whose symbols have m bits. Returns 1 if they are such a stream.
static int lz_unpack(const uint8_t *in, int64_t n, int m, LzStream *s, int64_t most) {
    static __thread uint16_t prev[4096], size[4096];
    static __thread uint8_t last[4096], head[4096];
    uint8_t *data;
    const int clear = 1 << m;
    int64_t k = lz_join(in, n, &data, s), bit = 0, codes = 0;
    if (k < 0) return 0;
    int w = m + 1, next = clear + 2, old = -1, ok = 0;
    for (int i = 0; i < clear; i++) { prev[i] = 0; size[i] = 1; last[i] = head[i] = (uint8_t)i; }
    s->n = 0; s->every = 0; s->codes = 0; s->noted = 0;
    if (8 * k / (m + 1) + 2 > s->coderoom) { s->coderoom = 8 * k / (m + 1) + 2; free(s->code); s->code = malloc((size_t)s->coderoom * 2); }
    int uneven = 0;
    while (bit + w <= 8 * k) {
        uint32_t v;
        memcpy(&v, data + (bit >> 3), 4);
        int c = (int)(v >> (bit & 7) & ((1u << w) - 1));
        bit += w;
        s->code[s->codes++] = (uint16_t)c;
        if (c == clear) {
            if (codes) { if (s->every && s->every != codes) uneven = 1; else s->every = codes; }
            w = m + 1; next = clear + 2; old = -1; codes = 0;
            continue;
        }
        if (s->codes == 1) break;                       // the first one is a fresh start
        if (c == clear + 1) { s->spare = (int)(k - ((bit + 7) >> 3)); ok = s->spare <= 1; break; }
        if (old < 0 ? c >= clear : c > next || (c == next && next >= 4096)) break;
        if (old >= 0 && next < 4096) {
            prev[next] = (uint16_t)old; size[next] = (uint16_t)(size[old] + 1); head[next] = head[old];
            last[next] = c == next ? head[old] : head[c];
            next++;
            if (next == 1 << w && w < 12) w++;
        } else if (old >= 0 && c >= next) break;
        int l = size[c];
        if (s->n + l > most) break;
        if (s->n + l > s->cap) { s->cap = (s->n + l) * 2 + 4096; s->text = realloc(s->text, s->cap + 32); }
        for (int j = l - 1, x = c; j >= 0; j--) { s->text[s->n + j] = last[x]; x = prev[x]; }
        s->n += l; codes++; old = c;
    }
    free(data);
    if (!ok || !s->n) return 0;
    uint8_t *again = malloc(s->len + 1);
    ok = !uneven && !s->loose && lz_pack(s, m, again, s->len) == s->len && !memcmp(again, in, s->len);
    if (!ok && lz_note(s, m, s->every)) ok = lz_pack(s, m, again, s->len) == s->len && !memcmp(again, in, s->len);
    free(again);
    return ok;
}
