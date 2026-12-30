// What came after the same values.
//
// In a file of records, a field often runs through the same values again: a schedule that repeats, points that several edges share, a clock that shows
// .96 after .78 each time. What stands before it in the text says little then, since other numbers in between differ. So this looks for the last time
// when the same field, after the same values, stood where we are now, and says what came then. A field is known by what its line looked like up to
// here, with each number read as just "a number".
//
// The words of a line may tell what kind of a line it is, or they may be values themselves, which change from line to line. So one of the two keys goes by
// the words, and the other reads each as just "a word". When both went by them, a field behind a state such as "open" or "shut" took 1.9 bits, not 0.5.
//
// Two such keys are looked up for each byte, except after a letter and in runs of the same mark. What they say takes the place of a context each, as long
// as there is something, and it may be the better guess where a match goes on.
#pragma once
#include <stdint.h>
#include <string.h>
#define AF_IN static __attribute__((always_inline)) inline
#ifndef AF_LEAST
#define AF_LEAST 4096
#endif
#ifndef AF_LOOKED
#define AF_LOOKED (1 << 15)
#endif
#ifndef AF_DIGITS
#define AF_DIGITS 8
#endif
#define AF_KEYS 2
#ifndef AF_BITS
#define AF_BITS 17
#endif
#ifndef AF_FIELDS
#define AF_FIELDS 12
#endif
#ifndef AF_PAYS
#define AF_PAYS 9
#endif
enum { AF_MOST = 31 };
typedef struct { uint16_t check; uint8_t b, run; } AfPlace;
typedef struct {
    int on, in, bits, byte;                          // in: what kind of a token the last bytes are, 0: none is open
    uint32_t form, last, last2;                // what this line looks like so far, with each word as "a word"; and all of the last one, and of the one before
    uint32_t line, before;                     // the same with the words themselves, for this line and the last one
    uint32_t token, base[AF_KEYS];             // the token so far, and what the keys have besides
    uint32_t say[AF_KEYS];                     // the byte that comes | 64 + 2 * how often in a row it did << 16, or 0
    AfPlace *at[AF_KEYS], *t; uint16_t check[AF_KEYS];       // where it's learned; the keys' tables, one after the other
    uint32_t was[1 << AF_FIELDS][2], had[1 << AF_FIELDS];    // by field: its last value, and the one before; and by the words, too, the last value
} After;
AF_IN uint32_t af_hash(uint32_t a, uint32_t b) { a = (a ^ b) * 0x9E3779B1u; return a ^ a >> 15; }
#define AF_16(x) x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x
#define AF_LETTERS 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0
static const uint8_t AF_CLASS[256] = {AF_16(0), AF_16(0), AF_16(0), 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, AF_LETTERS, AF_LETTERS, AF_16(2), AF_16(2), AF_16(2), AF_16(2), AF_16(2), AF_16(2), AF_16(2), AF_16(2)};
AF_IN size_t af_room(int bits) { return (size_t)AF_KEYS * sizeof(AfPlace) << bits; }
// At a place that needn't be the begin of a line
static void af_begin(After *a) {
    a->in = a->byte = 0; a->form = a->last = a->last2 = a->line = a->before = a->token = 0;
    for (int k = 0; k < AF_KEYS; k++) { a->base[k] = a->say[k] = a->check[k] = 0; a->at[k] = NULL; }
}
static void af_new(After *a, int bits) { memset(a, 0, sizeof *a); a->on = 1; a->bits = bits; a->t = got(calloc(af_room(bits), 1)); }
static void af_free(After *a) { if (a->on) { free(a->t); a->on = 0; } }
static void af_fork(After *y, const After *a) { if (a->on) { y->t = memcpy(got(malloc(af_room(a->bits))), a->t, af_room(a->bits)); af_begin(y); } }
// Where a field may begin: what the keys have besides the field's own bytes
AF_IN void af_open(After *a) {
    const uint32_t *const w = a->was[a->form >> (32 - AF_FIELDS)];
    a->base[0] = af_hash(af_hash(a->form, w[0]) ^ w[1] * 0x85EBCA6Bu, a->last2);
    a->base[1] = af_hash(af_hash(a->line, a->had[a->line >> (32 - AF_FIELDS)]), a->before);
    a->token = 0;
}
AF_IN void af_close(After *a) {
    uint32_t *const w = a->was[a->form >> (32 - AF_FIELDS)];
    w[1] = w[0]; w[0] = a->had[a->line >> (32 - AF_FIELDS)] = a->token;
    a->form = af_hash(a->form, a->in == 1 ? 5 : 6); a->line = af_hash(a->line, a->in == 1 ? 5 : a->token);
}
AF_IN void af_learn(AfPlace *p, uint32_t check, int b) {
    const AfPlace e = *p;
    const int same = e.check == check, right = same && e.b == b, stays = right || (same && e.run > 3);
    *p = (AfPlace){(uint16_t)check, stays ? e.b : (uint8_t)b, (uint8_t)(right ? e.run + (e.run < AF_MOST) : stays ? 2 : 1)};
}
// Byte b comes
AF_IN void af_seen(After *a, int b) {
    if (a->at[0])
#pragma GCC unroll 2
        for (int k = 0; k < AF_KEYS; k++) af_learn(a->at[k], a->check[k], b);
    const int c = AF_CLASS[b];
    if (!c && b == a->byte) { if (a->at[0]) for (int k = 0; k < AF_KEYS; k++) { a->at[k] = NULL; a->say[k] = 0; } return; }
    a->byte = b;
    if (c != a->in) {
        if (a->in) { af_close(a); if (c) af_open(a); }
        a->in = c;
    }
    if (c == 2) {
        a->token = af_hash(a->token, (uint32_t)b + 1);
        if (a->at[0])
#pragma GCC unroll 2
            for (int k = 0; k < AF_KEYS; k++) { a->at[k] = NULL; a->say[k] = 0; }
        return;
    }
    if (c) a->token = af_hash(a->token, (uint32_t)b + 1);
    else {
        a->form = af_hash(a->form, (uint32_t)b + 1); a->line = af_hash(a->line, (uint32_t)b + 1);
        if (b == '\n') { a->last2 = a->last; a->last = a->form; a->before = a->line; a->form = a->line = 0; }
        af_open(a);
    }
#pragma GCC unroll 2
    for (int k = 0; k < AF_KEYS; k++) {
        const uint32_t h = (a->base[k] ^ a->token) * 0x9E3779B1u;
        AfPlace *const p = a->at[k] = &a->t[((size_t)k << a->bits) + (h >> (32 - a->bits))];
        const uint32_t check = a->check[k] = (uint16_t)((h ^ h >> 15) | 1);
        a->say[k] = p->check == check ? p->b | (uint32_t)(64 + 2 * p->run) << 16 : 0;
    }
}
// Hard bytes are those that the last one after the same 4 doesn't foretell. Of 100, how many does this foretell, less twice the wrong ones? What came after the same 8 bytes is known without it
static int af_worth(const uint8_t *in, int64_t n) {
    const int64_t w = n < AF_LOOKED ? n : AF_LOOKED;
    in += (n - w) / 2;
    int64_t digits = 0;
    for (int64_t i = 0; i < w; i++) digits += (uint8_t)(in[i] - '0') < 10;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "digits: %.1f of 100, %lld bytes\n", 100.0 * (double)digits / (double)w, (long long)n);
    if (digits * AF_DIGITS < w) return 0;                  // this is for numbers: where they are rare it gained little, for a tenth more work
    After *const y = got(malloc(sizeof *y));
    uint8_t *const last = got(calloc(1 << 16, 1));
    uint16_t *const far = got(calloc(1 << 14, sizeof *far));
    af_new(y, 13);
    int64_t right = 0, wrong = 0, hard = 0; uint64_t c8 = 0;
    for (int64_t i = 0; i < w; i++) {
        const int b = in[i];
        const uint64_t h = c8 * 0x9E3779B97F4A7C15ull;
        uint8_t *const l = &last[(uint32_t)c8 * 0x9E3779B1u >> 16];
        uint16_t *const f = &far[h >> 50]; const uint16_t check = (uint16_t)(h >> 34 & 0xFF00);
        const uint32_t e = y->say[0] ? y->say[0] : y->say[1];
        const int known = *f && (*f & 0xFF00) == check && (*f & 255) == (e & 255);
        if (e && *l != (e & 255) && !known) { right += (e & 255) == (uint32_t)b; wrong += (e & 255) != (uint32_t)b; }
        hard += *l != b; *l = (uint8_t)b; *f = (uint16_t)(check | b); c8 = c8 << 8 | (uint64_t)b;
        af_seen(y, b);
    }
    af_free(y); free(y); free(last); free(far);
    const int worth = hard * 16 < w ? 0 : (int)((right - 2 * wrong) * 100 / (hard + 1));       // where nearly all is known, a tenth more work would save next to nothing
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "after the same values: %d, %lld right and %lld wrong of %lld, %lld bytes\n", worth, (long long)right, (long long)wrong, (long long)hard, (long long)n);
    return worth;
}
