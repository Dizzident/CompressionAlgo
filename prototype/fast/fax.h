#pragma once
// Pictures of black and white points as fax machines pack them (ITU-T T.6): each row is told by where its colours change, seen from the row
// above. There is one way to write a row, so the packed bits follow from the points, and whoever has these can write the same bits again.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { FX_WIDEST = 1 << 16 };
// The codes of runs, as (bits, value): 0 .. 63, then 64 .. 1728 in steps of 64, for white and for black, and 1792 .. 2560 for both.
typedef struct { uint8_t bits; uint16_t code; } FxCode;
static const FxCode FX_RUN[2][64 + 27] = {
    {{8,0x35},{6,0x7},{4,0x7},{4,0x8},{4,0xb},{4,0xc},{4,0xe},{4,0xf},{5,0x13},{5,0x14},{5,0x7},{5,0x8},{6,0x8},{6,0x3},{6,0x34},{6,0x35},
     {6,0x2a},{6,0x2b},{7,0x27},{7,0xc},{7,0x8},{7,0x17},{7,0x3},{7,0x4},{7,0x28},{7,0x2b},{7,0x13},{7,0x24},{7,0x18},{8,0x2},{8,0x3},{8,0x1a},
     {8,0x1b},{8,0x12},{8,0x13},{8,0x14},{8,0x15},{8,0x16},{8,0x17},{8,0x28},{8,0x29},{8,0x2a},{8,0x2b},{8,0x2c},{8,0x2d},{8,0x4},{8,0x5},{8,0xa},
     {8,0xb},{8,0x52},{8,0x53},{8,0x54},{8,0x55},{8,0x24},{8,0x25},{8,0x58},{8,0x59},{8,0x5a},{8,0x5b},{8,0x4a},{8,0x4b},{8,0x32},{8,0x33},{8,0x34},
     {5,0x1b},{5,0x12},{6,0x17},{7,0x37},{8,0x36},{8,0x37},{8,0x64},{8,0x65},{8,0x68},{8,0x67},{9,0xcc},{9,0xcd},{9,0xd2},{9,0xd3},{9,0xd4},{9,0xd5},
     {9,0xd6},{9,0xd7},{9,0xd8},{9,0xd9},{9,0xda},{9,0xdb},{9,0x98},{9,0x99},{9,0x9a},{6,0x18},{9,0x9b}},
    {{10,0x37},{3,0x2},{2,0x3},{2,0x2},{3,0x3},{4,0x3},{4,0x2},{5,0x3},{6,0x5},{6,0x4},{7,0x4},{7,0x5},{7,0x7},{8,0x4},{8,0x7},{9,0x18},
     {10,0x17},{10,0x18},{10,0x8},{11,0x67},{11,0x68},{11,0x6c},{11,0x37},{11,0x28},{11,0x17},{11,0x18},{12,0xca},{12,0xcb},{12,0xcc},{12,0xcd},{12,0x68},{12,0x69},
     {12,0x6a},{12,0x6b},{12,0xd2},{12,0xd3},{12,0xd4},{12,0xd5},{12,0xd6},{12,0xd7},{12,0x6c},{12,0x6d},{12,0xda},{12,0xdb},{12,0x54},{12,0x55},{12,0x56},{12,0x57},
     {12,0x64},{12,0x65},{12,0x52},{12,0x53},{12,0x24},{12,0x37},{12,0x38},{12,0x27},{12,0x28},{12,0x58},{12,0x59},{12,0x2b},{12,0x2c},{12,0x5a},{12,0x66},{12,0x67},
     {10,0xf},{12,0xc8},{12,0xc9},{12,0x5b},{12,0x33},{12,0x34},{12,0x35},{13,0x6c},{13,0x6d},{13,0x4a},{13,0x4b},{13,0x4c},{13,0x4d},{13,0x72},{13,0x73},{13,0x74},
     {13,0x75},{13,0x76},{13,0x77},{13,0x52},{13,0x53},{13,0x54},{13,0x55},{13,0x5a},{13,0x5b},{13,0x64},{13,0x65}}};
static const FxCode FX_LONG[13] = {{11,0x8},{11,0xc},{11,0xd},{12,0x12},{12,0x13},{12,0x14},{12,0x15},{12,0x16},{12,0x17},{12,0x1c},{12,0x1d},{12,0x1e},{12,0x1f}};
static const FxCode FX_SIDE[7] = {{7,0x2},{6,0x2},{3,0x2},{1,0x1},{3,0x3},{6,0x3},{7,0x3}};    // 3 to the left .. 3 to the right of the change above

typedef struct { const uint8_t *b; int64_t n, at; } FxIn;                    // at: in bits; beyond the end there are zeros
static inline uint32_t fx_peek(const FxIn *r) {                              // the next 25 bits or more, from the top
    const int64_t p = r->at >> 3;
    uint32_t v = 0;
    if (p + 4 <= r->n) { memcpy(&v, r->b + p, 4); v = __builtin_bswap32(v); }
    else for (int i = 0; i < 4; i++) v = v << 8 | (p + i < r->n ? r->b[p + i] : 0);
    return v << (r->at & 7);
}
typedef struct { int16_t run[2][1 << 13]; uint8_t bits[2][1 << 13]; } FxTable;   // by the next 13 bits: the run, or -1
static FxTable *fx_table(void) {
    FxTable *const t = malloc(sizeof *t);
    if (!t) return t;
    memset(t->run, -1, sizeof t->run); memset(t->bits, 0, sizeof t->bits);
    for (int c = 0; c < 2; c++) for (int i = 0; i < 64 + 27 + 13; i++) {
        const FxCode k = i < 91 ? FX_RUN[c][i] : FX_LONG[i - 91];
        const int run = i < 64 ? i : (i - 63) * 64, low = 13 - k.bits;
        for (int j = 0; j < 1 << low; j++) { t->run[c][k.code << low | j] = (int16_t)run; t->bits[c][k.code << low | j] = k.bits; }
    }
    return t;
}
static inline int fx_run(const FxTable *t, FxIn *r, int c) {                 // a run of colour c, or -1
    int all = 0;
    for (;;) {
        const uint32_t v = fx_peek(r) >> 19;
        const int run = t->run[c][v];
        if (run < 0) return -1;
        r->at += t->bits[c][v]; all += run;
        if (run < 64) return all;
        if (all > FX_WIDEST) return -1;
    }
}
// One row: from the changes of the row above to those of this one, both ended by the width four times. 1 if there was one, 0 if there is none.
static int fx_row(const FxTable *t, FxIn *r, const int32_t *up, int32_t *to, int w) {
    int a = -1, c = 0, m = 0, k = 0;                                         // k: the first change above that is right of a, and to the other colour
    while (a < w) {
        while (k > 0 && up[k - 1] > a) k--;
        while (up[k] < w && (up[k] <= a || (k & 1) != c)) k++;
        const int b1 = up[k], b2 = b1 < w ? up[k + 1] : w;
        const uint32_t v = fx_peek(r);
        int side;
        if (v >> 31) { side = 0; r->at += 1; }
        else if (v >> 29 == 3) { side = 1; r->at += 3; }
        else if (v >> 29 == 2) { side = -1; r->at += 3; }
        else if (v >> 29 == 1) {                                             // two runs are written out
            r->at += 3;
            const int from = a < 0 ? 0 : a, x = fx_run(t, r, c);
            if (x < 0) return 0;
            const int y = fx_run(t, r, !c);
            if (y < 0 || from + x + y > w || (!x && a >= 0) || (!y && from + x < w) || x + y == 0) return 0;     // only the first run and the last may be empty
            to[m++] = from + x; to[m++] = from + x + y;
            a = from + x + y;
            continue;
        }
        else if (v >> 28 == 1) { r->at += 4; a = b2; continue; }              // the row above has a run that this one passes by
        else if (v >> 26 == 3) { side = 2; r->at += 6; }
        else if (v >> 26 == 2) { side = -2; r->at += 6; }
        else if (v >> 25 == 3) { side = 3; r->at += 7; }
        else if (v >> 25 == 2) { side = -3; r->at += 7; }
        else return 0;
        const int x = b1 + side;
        if (x <= a || x > w) return 0;                                       // so each change is further on than the last, and there are at most w
        to[m++] = x; a = x; c = !c;
    }
    to[m] = to[m + 1] = to[m + 2] = to[m + 3] = w;
    return r->at <= r->n * 8;
}
typedef struct { uint8_t *b; int64_t n, most; uint64_t bits; int have; } FxOut;
static inline void fx_put(FxOut *o, int bits, uint32_t v) {
    o->bits = o->bits << bits | v; o->have += bits;
    while (o->have >= 8) { o->have -= 8; if (o->n < o->most) o->b[o->n] = (uint8_t)(o->bits >> o->have); o->n++; }
}
static inline void fx_put_run(FxOut *o, int c, int run) {
    while (run >= 2560 + 64) { fx_put(o, 12, 0x1f); run -= 2560; }
    if (run >= 1792) { const FxCode k = FX_LONG[(run - 1792) / 64]; fx_put(o, k.bits, k.code); run &= 63; }
    else if (run >= 64) { const FxCode k = FX_RUN[c][63 + run / 64]; fx_put(o, k.bits, k.code); run &= 63; }
    fx_put(o, FX_RUN[c][run].bits, FX_RUN[c][run].code);
}
// There are two ways that writers have. Both pass by a run of the row above that has nothing below it. But some look ahead first: if the change
// that comes then would have to be written out as a run anyway, or only after so many passes, they write the run at once.
enum { FX_PASSES = 6 };
static void fx_write(FxOut *o, const int32_t *up, const int32_t *now, int w, int ahead) {
    int a = -1, c = 0, k = 0, m = 0;
    while (a < w) {
        while (k > 0 && up[k - 1] > a) k--;
        while (up[k] < w && (up[k] <= a || (k & 1) != c)) k++;
        const int b1 = up[k], b2 = b1 < w ? up[k + 1] : w;
        while (now[m] < w && (now[m] <= a || (m & 1) != c)) m++;
        const int a1 = now[m], a2 = a1 < w ? now[m + 1] : w;
        int side = a1 - b1;
        if (b2 < a1) {
            int j = k + 2, many = 1;
            if (ahead) { while (up[j - 1] < w && up[j] < w && up[j + 1] < a1 && many < FX_PASSES) { j += 2; many++; } side = a1 - (up[j - 1] < w ? up[j] : w); }
            if (!ahead || (many < FX_PASSES && side >= -3 && side <= 3)) { fx_put(o, 4, 1); a = b2; continue; }
            side = 9;
        }
        if (side >= -3 && side <= 3) { fx_put(o, FX_SIDE[side + 3].bits, FX_SIDE[side + 3].code); a = a1; c = !c; }
        else { fx_put(o, 3, 1); fx_put_run(o, c, a1 - (a < 0 ? 0 : a)); fx_put_run(o, !c, a2 - a1); a = a2; }
    }
}
// Where the colours of a row change, first from 0 (white) to 1. `to` has room for w + 4.
static int fx_changes(const uint8_t *row, int w, int32_t *to) {
    int m = 0, c = 0;
    for (int x = 0; x < w;) {
        const int bit = row[x >> 3] >> (7 - (x & 7)) & 1;
        if (bit != c) { to[m++] = x; c = bit; }
        const uint8_t same = c ? 0xff : 0;                                   // whole bytes of the same colour are passed by
        if (!(x & 7) && row[x >> 3] == same) { do x += 8; while (x < w && row[x >> 3] == same); }
        else x++;
    }
    to[m] = to[m + 1] = to[m + 2] = to[m + 3] = w;
    return m;
}
static void fx_paint(uint8_t *row, const int32_t *at, int w) {               // the row starts white
    for (int k = 0; at[k] < w; k += 2) {
        const int x = at[k], y = at[k + 1];
        if (x >= y) continue;
        const int i = x >> 3, j = (y - 1) >> 3;
        const uint8_t first = (uint8_t)(0xff >> (x & 7)), last = (uint8_t)(0xff << (7 - ((y - 1) & 7)));
        if (i == j) row[i] |= first & last;
        else { row[i] |= first; memset(row + i + 1, 0xff, (size_t)(j - i - 1)); row[j] |= last; }
    }
}
