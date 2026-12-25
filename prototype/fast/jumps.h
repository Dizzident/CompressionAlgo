#pragma once
// Distances inside instruction words, stored as places.
//
// rel2abs.h finds distances that are whole bytes behind a byte that marks them, as x86 has them. Most other processors have words of 4 bytes,
// or of 2 and 2, with the distance to where a call or a jump goes in some of the bits and what it does in the others. Two calls of one function
// then never look alike. With its own place added, the distance becomes the place that it leads to, which is the same for both.
//
// Which bits those are differs, so JP_SHAPES lists the shapes that occur. Nothing says which processor a program is for: a shape is taken if
// value + place repeats far more often than the value, and the words that it applies to are those whose other bits have shown that. A word's
// own change leaves these bits, its class, as they are, and values out of range aren't changed, so it can be undone.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JP_IN static inline __attribute__((always_inline))
enum { JP_CLASSES = 1 << 12, JP_MOST = 4, JP_PAIR = 9 };
typedef struct {
    uint8_t align, big, unit;                               // where words begin, their byte order, and how many bytes, as a power of 2, the value counts
    uint8_t at[4], len[4];                                  // the value's parts, the lowest first: from which bit of the word on, and how many
    uint8_t c1, n1, c2, n2;                                 // and the class's
    uint8_t after;                                          // it is tried only if the shape before, by so many, gave a hint
} JpShape;
static const JpShape JP_SHAPES[] = {
    {4, 0, 2, {0}, {24}, 24, 8, 0, 0, 0}, {4, 0, 2, {0}, {26}, 26, 6, 0, 0, 1}, {4, 0, 2, {0}, {16}, 26, 6, 0, 0, 2},
    {4, 1, 2, {0}, {24}, 24, 8, 0, 0, 0}, {4, 1, 2, {0}, {16}, 26, 6, 0, 0, 1},
    {4, 0, 2, {2}, {24}, 26, 6, 0, 2, 0}, {4, 1, 2, {2}, {24}, 26, 6, 0, 2, 0},
    {2, 0, 1, {16, 0}, {11, 11}, 27, 5, 11, 5, 0},          // two words of 2 bytes, 11 bits in each
    {2, 0, 1, {21, 20, 12, 31}, {10, 1, 8, 1}, 0, 12, 0, 0, 0},
    {2, 0, 0, {0}, {32}, 0, 0, 0, 0, 0},                    // JP_PAIR: 20 bits in the first word and 12 in the next, which has a sign of its own
    {4, 0, 12, {29, 5}, {2, 19}, 24, 5, 31, 1, 0},          // pages of 4 KB
};
enum { JP_COUNT = sizeof JP_SHAPES / sizeof JP_SHAPES[0] };
_Static_assert(JP_COUNT == 11, "a new shape needs a line in jp_apply_at() and jp_try()");
typedef struct { int shape, bits; uint8_t is[JP_CLASSES / 8]; } Jump;      // the classes; and the value is changed if it fits so many bits, with its sign

JP_IN uint32_t jp_part(uint32_t v, int at, int len) { return v >> at & (uint32_t)((1ull << len) - 1); }
JP_IN uint32_t jp_word(const uint8_t *p, int big) {
    uint32_t v;
    memcpy(&v, p, 4);
    return big ? __builtin_bswap32(v) : v;
}
JP_IN int jp_size(int shape) { return shape == JP_PAIR ? 8 : 4; }
// The word's class, or -1 if it has none.
JP_IN int jp_class(const uint8_t *p, int shape, const JpShape *s) {
    const uint32_t v = jp_word(p, s->big);
    if (shape != JP_PAIR) return (int)(jp_part(v, s->c1, s->n1) | jp_part(v, s->c2, s->n2) << s->n1);
    const uint32_t w = jp_word(p + 4, 0);                    // the next word works on the register that this one sets, and both are of 4 bytes
    return (v & w & 3) == 3 && (v >> 7 & 31) && (v >> 7 & 31) == (w >> 15 & 31) ? (int)((v >> 2 & 31) | (w >> 2 & 31) << 5) : -1;
}
JP_IN uint32_t jp_get(const uint8_t *p, int shape, const JpShape *s) {
    const uint32_t v = jp_word(p, s->big);
    if (shape == JP_PAIR) return (v & 0xfffff000u) + (uint32_t)((int32_t)jp_word(p + 4, 0) >> 20);
    uint32_t x = 0;
    for (int k = 0, to = 0; k < 4 && s->len[k]; to += s->len[k++]) x |= jp_part(v, s->at[k], s->len[k]) << to;
    return x;
}
JP_IN void jp_store(uint8_t *p, uint32_t v, int big) { if (big) v = __builtin_bswap32(v); memcpy(p, &v, 4); }
JP_IN void jp_put(uint8_t *p, int shape, const JpShape *s, uint32_t x) {
    uint32_t v = jp_word(p, s->big);
    if (shape == JP_PAIR) {
        const uint32_t low = x & 0xfff, high = x - (uint32_t)((int32_t)(x << 20) >> 20);
        jp_store(p, (v & 0xfff) | high, 0); jp_store(p + 4, (jp_word(p + 4, 0) & 0xfffff) | low << 20, 0);
        return;
    }
    for (int k = 0, from = 0; k < 4 && s->len[k]; from += s->len[k++]) {
        const uint32_t mask = (uint32_t)((1ull << s->len[k]) - 1);
        v = (v & ~(mask << s->at[k])) | (x >> from & mask) << s->at[k];
    }
    jp_store(p, v, s->big);
}
JP_IN int jp_width(const JpShape *s) { return s->len[0] + s->len[1] + s->len[2] + s->len[3]; }
JP_IN uint32_t jp_sign(uint32_t x, int bits) { return (uint32_t)((int32_t)(x << (32 - bits)) >> (32 - bits)); }

// Adds each word's place, or takes it away again. `from` is where b lies in the data. Words may overlap, and then changing one can change what
// another looks like. So the places are added from the end to the start, and taken away from the start to the end: each step is undone while
// all bytes are as they were just after it, so whether its word is changed is decided on the same ones, but for the value, which has no say.
JP_IN void jp_apply_by(uint8_t *b, int64_t n, int64_t from, const Jump *j, int shape, int back) {
    const JpShape *const s = &JP_SHAPES[shape];
    const int width = jp_width(s);
    const int64_t words = n < jp_size(shape) ? 0 : (n - jp_size(shape)) / s->align + 1;
    for (int64_t k = 0; k < words; k++) {
        const int64_t i = (back ? k : words - 1 - k) * s->align;
        const int c = jp_class(b + i, shape, s);
        if (c < 0 || !(j->is[c >> 3] >> (c & 7) & 1)) continue;
        const uint32_t x = jp_sign(jp_get(b + i, shape, s), width), place = (uint32_t)((from + i) >> s->unit);
        if (jp_sign(x, j->bits) == x) jp_put(b + i, shape, s, jp_sign(back ? x - place : x + place, j->bits));
    }
}
static __attribute__((noinline)) void jp_apply_at(uint8_t *b, int64_t n, int64_t from, const Jump *j, int back) {
    switch (j->shape) {                                     // code of its own for each shape
    #define ONE(k) case k: if (back) jp_apply_by(b, n, from, j, k, 1); else jp_apply_by(b, n, from, j, k, 0); return;
    ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7) ONE(8) ONE(9) ONE(10)
    #undef ONE
    }
}
static void jp_apply(uint8_t *b, int64_t n, const Jump *j, int back) { jp_apply_at(b, n, 0, j, back); }

#ifndef JP_SAMPLE
#define JP_SAMPLE (1 << 17)
#endif
#ifndef JP_LEAST
#define JP_LEAST 1000        // one value in so many bytes has to repeat that didn't before
#endif
#ifndef JP_RARE
#define JP_RARE 500ll        // a class has at least one word in so many
#endif
#ifndef JP_SHARE
#define JP_SHARE 3           // and that has to be so for one in so many words of a class
#endif
enum { JP_WINDOWS = 8, JP_SEEN = 18, JP_PAGES = 12 };
JP_IN int jp_seen(uint64_t *seen, uint64_t key) {
    key *= 0x9E3779B97F4A7C15ull; key ^= key >> 29; key *= 0xBF58476D1CE4E5B9ull;
    const uint32_t h = (uint32_t)(key >> (64 - JP_SEEN));
    const int was = seen[h >> 6] >> (h & 63) & 1;
    seen[h >> 6] |= 1ull << (h & 63);
    return was;
}
// How many more values repeat with their place added, in the windows; and for which classes and range.
JP_IN int jp_try_by(const uint8_t *b, int windows, int64_t len, const int64_t *at, int shape, Jump *j, uint64_t *seen, int32_t *count) {
    const JpShape *const s = &JP_SHAPES[shape];
    const int size = jp_size(shape), width = jp_width(s);
    int64_t words = 0;
    memset(count, 0, sizeof(int32_t) * JP_CLASSES);
    for (int w = 0; w < windows; w++) for (int64_t i = 0; i + size <= len; i += s->align, words++) { const int c = jp_class(b + w * len + i, shape, s); if (c >= 0) count[c]++; }
    int few = 1, id[JP_CLASSES / 8], ids = 0;
    for (int c = 0; c < JP_CLASSES; c++) { if (count[c] >= 24 && count[c] * JP_RARE >= words && ids < JP_CLASSES / 8 - 1) { id[ids] = c; count[c] = ids++; few = 0; } else count[c] = -1; }
    if (few) return 0;
    int32_t (*const gain)[17] = calloc((size_t)ids, sizeof *gain), *const all = calloc((size_t)ids, sizeof *all);
    memset(seen, 0, (size_t)1 << (JP_SEEN - 3));
    for (int w = 0; w < windows; w++) for (int64_t i = 0; i + size <= len;) {
        const int c = jp_class(b + w * len + i, shape, s), k = c < 0 ? -1 : count[c];
        if (k < 0) { i += s->align; continue; }
        const uint32_t x = jp_sign(jp_get(b + w * len + i, shape, s), width), a = x + (uint32_t)((at[w] + i) >> s->unit), size_of = x ^ (uint32_t)((int32_t)x >> 31);
        const int before = jp_seen(seen, (uint64_t)k << 33 | x), after = jp_seen(seen, (uint64_t)k << 33 | 1ull << 32 | (width < 32 ? a & ((1u << width) - 1) : a));
        all[k]++;
        gain[k][size_of ? (33 - __builtin_clz(size_of)) / 2 : 0] += after - before;     // it needs at most twice so many bits
        i += size;
    }
    int64_t by[17] = {0}, top = 0;
    j->shape = shape;
    memset(j->is, 0, sizeof j->is);
    for (int k = 0; k < ids; k++) {
        int64_t d = 0;
        for (int r = 0; r < 17; r++) d += gain[k][r];
        if (d < 16 || d * JP_SHARE < all[k]) continue;       // a clear gain, for a good share of the class
        j->is[id[k] >> 3] |= (uint8_t)(1 << (id[k] & 7));
        for (int r = 0; r < 17; r++) by[r] += gain[k][r];
    }
    free(gain); free(all);
    for (int r = 1; r < 17; r++) by[r] += by[r - 1];
    for (int r = 0; r < 17; r++) top = by[r] > top ? by[r] : top;
    int r = 0;
    while (r < 16 && by[r] * 100 < top * 98) r++;            // the smallest range with nearly all of it: fewer words are changed that only look like one
    j->bits = 2 * r + 2 < width ? 2 * r + 2 : width;
    return (int)top;
}
// Each shape has code of its own, in which where its bits are is known.
static __attribute__((noinline)) int jp_try(const uint8_t *b, int windows, int64_t len, const int64_t *at, int shape, Jump *j, uint64_t *seen, int32_t *count) {
    switch (shape) {
    #define ONE(k) case k: return jp_try_by(b, windows, len, at, k, j, seen, count);
    ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7) ONE(8) ONE(9)
    #undef ONE
    }
    return 0;
}
// Pages are named again and again either way, but with fewer names if the place is added. They are looked at only where another shape has shown
// that these are instructions: the classes for which the values take a tenth less of the bits that telling them apart takes.
static int jp_pages(const uint8_t *b, int windows, int64_t len, const int64_t *at, int shape, Jump *j) {
    const JpShape *const s = &JP_SHAPES[shape];
    const int classes = 1 << (s->n1 + s->n2);
    uint16_t *const seen = calloc(2 << 16, sizeof *seen);
    int64_t *const cost = calloc((size_t)classes * 2, sizeof *cost), all = 0;
    int32_t *const count = calloc((size_t)classes, sizeof *count);
    j->shape = shape; j->bits = jp_width(s);
    memset(j->is, 0, sizeof j->is);
    for (int w = 0; w < windows; w++) for (int64_t i = 0; i + 4 <= len; i += 4) {
        const int c = jp_class(b + w * len + i, shape, s);
        const uint32_t x = jp_get(b + w * len + i, shape, s), a = (x + (uint32_t)((at[w] + i) >> s->unit)) & ((1u << j->bits) - 1);
        for (int k = 0; k < 2; k++) {
            uint16_t *const t = &seen[(((k ? a : x) * 0x9E3779B1u ^ (uint32_t)c * 0x85EBCA6Bu) >> 16) + ((uint32_t)k << 16)];
            cost[2 * c + k] += *t ? 32 - __builtin_clz((uint32_t)count[c] / *t + 1) : 32 - __builtin_clz((uint32_t)count[c] + 1) + 8;
            *t = (uint16_t)(*t + (*t < 65535));
        }
        count[c]++;
    }
    for (int c = 0; c < classes; c++) if (count[c] * 200ll >= windows * len / 4 && cost[2 * c + 1] * 10 < cost[2 * c] * 9) { j->is[c >> 3] |= (uint8_t)(1 << (c & 7)); all += cost[2 * c] - cost[2 * c + 1]; }
    free(seen); free(cost); free(count);
    return all * 100 > windows * len;                        // one bit in 100 bytes
}
// Finds up to JP_MOST shapes in a sample, each after the ones before it have been applied. Returns how many.
static int jp_discover(const uint8_t *in, int64_t n, Jump *found, double *rate, int verbose) {
    if (n < 4096) return 0;
    const int windows = n > JP_SAMPLE ? JP_WINDOWS : 1;
    const int64_t len = n > JP_SAMPLE ? JP_SAMPLE / JP_WINDOWS : n;
    int64_t at[JP_WINDOWS];
    uint8_t *const b = malloc((size_t)(windows * len));
    uint64_t *const seen = malloc((size_t)1 << (JP_SEEN - 3));
    int32_t *const count = malloc(sizeof(int32_t) * JP_CLASSES);
    for (int w = 0; w < windows; w++) { at[w] = windows == 1 ? 0 : (n - len) * w / (windows - 1) & ~(int64_t)3; memcpy(b + w * len, in + at[w], (size_t)len); }
    const int64_t least = windows * len / JP_LEAST > 16 ? windows * len / JP_LEAST : 16;
    uint32_t left = (1u << JP_COUNT) - 1;
    int many = 0;
    int64_t hint[JP_COUNT] = {0};
    while (many < JP_MOST && left) {
        int64_t most = 0;
        for (int k = 0; k < JP_COUNT; k++) if (left >> k & 1) {
            Jump j;
            if (JP_SHAPES[k].unit == JP_PAGES) continue;
            if (!many && JP_SHAPES[k].after && hint[k - JP_SHAPES[k].after] * 3 < least) { left &= ~(1u << k); continue; }
            const int64_t g = hint[k] = jp_try(b, windows, len, at, k, &j, seen, count);
            if (g < least) { left &= ~(1u << k); continue; }  // what doesn't help now won't help later
            if (verbose) fprintf(stderr, "jumps: shape %d, %lld more repeat, %d bits\n", k, (long long)g, j.bits);
            if (g > most) { most = g; found[many] = j; }
        }
        if (!most) break;
        for (int w = 0; w < windows; w++) jp_apply_at(b + w * len, len, at[w], &found[many], 0);
        left &= ~(1u << found[many].shape);
        *rate += (double)most / (double)(windows * len);
        many++;
    }
    for (int k = 0; k < JP_COUNT && many && many < JP_MOST; k++) if (JP_SHAPES[k].unit == JP_PAGES && jp_pages(b, windows, len, at, k, &found[many])) {
        if (verbose) fprintf(stderr, "jumps: pages, shape %d\n", k);
        many++;
    }
    free(b); free(seen); free(count);
    return many;
}
