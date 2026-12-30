// Numbers in text that come near to what is expected of them.
//
// A ship's track goes on as "24.621099, 24.621117, 24.621134". Nobody can foretell such a number as a whole, which is what arith.h tries. But its first digits are all but certain,
// and the others lie around those of the last row's number, or of that and the last step. So a digit's context is the digit that stands there in the expected number, the size of the
// next one, and whether what has come so far is more than expected, less, or the same: for "1997" when "2003" is expected, the digits after the 1 tend to be large.
//
// Numbers are known by which of their row they are. For each, it is kept how many of the last digits were wrong of late. Where that is all of them, as with names in digits, there is no context.
#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "arith.h"
#define NE_IN static __attribute__((always_inline)) inline

enum { NE_COLS = 256, NE_MOST = 17, NE_SURE = 3 };           // NE_SURE: so many quarters of a digit at least have to have been right
typedef struct {
    int64_t last, step;                                      // the last row's number without its point, and what it was more than the one before
    uint8_t dec, len, known;                                 // digits after the point; all digits; 0: none was there, 2: a step too
    uint8_t err[3];                                          // how many digits at the end were wrong, in quarters: as the last number again, with the step, and by its companion
    int8_t size[3], sign[3];
    char e[3][24];                                           // these three as text
    int64_t want;                                            // the third
} NeCol;
// Columns that go together: the packer has found that this number follows another one of its row closely, though not exactly. It rises by as much as that one did, or in the same
// proportion, or is about the same. The companion stands before it in the row; if after it, or as NE_SAME_LAST, the last row's is meant.
enum { NE_MATES = 128, NE_RISES = 1, NE_GROWS = 2, NE_SAME = 3, NE_SAME_LAST = 4 };
typedef struct { uint8_t how, by; } NeMate;
typedef struct {
    uint32_t context[2];                                     // for the next byte: by which number of the row it is, with the step; and by how precise the better one of the two is. Or 0
    uint32_t n;                                              // numbers in this row so far
    int in, dot, digits, neg, before, at, pre[3];            // in: a number is being read; dot: the digits after its point, or -1; pre: how much more what has come is than expected
    int64_t v;
    int mates, stop;                                         // numbers in a row of a table with companions, or 0; what ends a row
    NeMate mate[NE_MATES];
    NeCol col[NE_COLS];
} Near;

static void ne_write(NeCol *c, int o, int64_t x) {
    char t[24];
    int k = 0;
    uint64_t u = (uint64_t)(x < 0 ? -x : x);
    for (int left = c->len; k < 22 && (u || left > 0); left--) {
        if (c->dec && k == c->dec) t[k++] = '.';
        t[k++] = (char)('0' + u % 10); u /= 10;
    }
    for (int i = 0; i < k; i++) c->e[o][i] = t[k - 1 - i];
    c->size[o] = (int8_t)k; c->sign[o] = x < 0;
}
static int ne_quarters(int64_t x) {                          // of digits: 0 for 0, 4 for 1, 5 from 2 on, 6 from 5 on, 8 for 10
    uint64_t u = (uint64_t)(x < 0 ? -x : x);
    int k = 0;
    if (!u) return 0;
    while (u >= 10) { u /= 10; k += 4; }
    return k + 4 + (u >= 5 ? 2 : u >= 2);
}
static int64_t ne_scaled(int64_t x, int from, int to) {       // digits after the point
    for (; from < to; from++) x = (int64_t)((uint64_t)x * 10);
    for (; from > to; from--) x /= 10;
    return x;
}
static __attribute__((noinline)) void ne_by_mate(Near *y) {  // what its companion says about the number that comes next
    NeCol *const c = &y->col[y->n];
    const NeMate m = y->mate[y->n];
    const NeCol *const j = &y->col[m.by];
    c->size[2] = 0;
    if (!c->known || j->known < 2) return;
    int64_t e = c->last;
    if (m.how == NE_RISES) e = (int64_t)((uint64_t)e + (uint64_t)ne_scaled(j->step, j->dec, c->dec));
    else if (m.how == NE_GROWS) {
        const int64_t x = j->last, was = x - j->step, a = e < 0 ? -e : e, b = x < 0 ? -x : x, d = was < 0 ? -was : was;
        if (d && a < 1ll << 31 && b < 1ll << 31) { const int64_t q = (a * b + d / 2) / d; e = ((e < 0) ^ (x < 0) ^ (was < 0)) ? -q : q; }
    } else e = ne_scaled(m.how == NE_SAME ? j->last : j->last - j->step, j->dec, c->dec);
    if (e > 1000000000000000000 || e < -1000000000000000000) return;
    c->want = e;
    ne_write(c, 2, e);
}
static __attribute__((noinline)) void ne_end(Near *y) {      // a number is complete: what is expected of the next row's
    NeCol *const c = &y->col[y->n < NE_COLS ? y->n : NE_COLS - 1];
    const int64_t v = y->neg ? -y->v : y->v;
    const int dec = y->dot < 0 ? 0 : y->dot;
    y->in = 0; y->n++;
    if (y->digits > NE_MOST) { c->known = 0; return; }
    if (c->known && c->dec == dec) {
        const int64_t step = v - c->last;
        const int a = ne_quarters(step), b = ne_quarters(step - c->step);
        if (c->size[2]) { const int d = ne_quarters(v - c->want); c->err[2] = (uint8_t)(c->err[2] == 255 ? d : (c->err[2] * 3 + d + 2) / 4); }
        c->err[0] = (uint8_t)(c->known < 2 ? a : (c->err[0] * 3 + a + 2) / 4);
        c->err[1] = (uint8_t)(c->known < 2 ? b : (c->err[1] * 3 + b + 2) / 4);
        c->step = step; c->known = 2;
    } else { c->step = 0; c->known = 1; c->err[0] = c->err[1] = 0; c->err[2] = 255; }
    c->last = v; c->dec = (uint8_t)dec; c->len = (uint8_t)y->digits;
    c->size[2] = 0;
    ne_write(c, 0, v);
    ne_write(c, 1, v + c->step);
    if (y->n < (uint32_t)y->mates && y->mate[y->n].how) ne_by_mate(y);
}
// Is the companion's word taken, where only one has a say? Unless it has been clearly worse than the last number with its step
NE_IN int ne_first(const NeCol *c) { return c->size[2] && c->err[2] <= c->err[1] + 2; }
// The context for the byte after `at` bytes of a number, by way o
NE_IN uint32_t ne_of(const Near *y, const NeCol *c, int o, int kind) {
    if (4 * c->len - c->err[o] < NE_SURE) return 0;
    const int at = y->at, size = c->size[o];
    if (at >= size) return 0x51000000u | (uint32_t)(y->pre[o] + 4) << 8 | (uint32_t)kind;
    const int d = c->e[o][at], next = at + 1 < size ? c->e[o][at + 1] : ' ', after = size - at;
    int far = 4 * (after - (c->dec && c->dec < after)) - c->err[o];
    far = kind ? far < -12 ? 0 : far > 12 ? 24 : far + 12 : after < 15 ? after : 15;
    return 0x52000000u ^ (uint32_t)(y->in ? y->pre[o] + 4 : 120 + (y->before == ' ') + 2 * (y->before == '-')) << 16 ^ (uint32_t)(d & 15) << 12
        ^ (uint32_t)(next >= '0' ? (next - '0') / 4 : 7) << 8 ^ (uint32_t)(far * 2 + kind) ^ (kind ? 0 : y->n << 24);
}
NE_IN void ne_seen(Near *y, int b) {
    const int digit = b >= '0' && b <= '9';
    if (!digit && !(b == '.' && y->in && y->dot < 0)) {
        if (y->in) ne_end(y);
        if (b == y->stop) { y->n = 0; if (y->mates && y->mate[0].how) ne_by_mate(y); }
        y->before = b; y->at = 0;
        const NeCol *const c = &y->col[y->n < NE_COLS ? y->n : NE_COLS - 1];
        y->context[0] = c->known && (b | 32) - 'a' >= 26u ? ne_of(y, c, ne_first(c) ? 2 : 1, 0) : 0;       // the number may begin here
        y->context[1] = 0;
        return;
    }
    const NeCol *const c = &y->col[y->n < NE_COLS ? y->n : NE_COLS - 1];
    if (!y->in) { y->in = 1; y->v = 0; y->digits = 0; y->dot = -1; y->neg = y->before == '-'; y->pre[0] = y->pre[1] = y->pre[2] = 0; y->at = 0; }
    if (digit) { y->v = y->digits <= NE_MOST ? y->v * 10 + (b - '0') : y->v; y->digits++; y->dot += y->dot >= 0; } else y->dot = 0;
    if (!c->known) { y->context[0] = y->context[1] = 0; y->at++; return; }
    for (int o = 0; o < 2 + (y->mates > 0); o++) {
        const int x = y->at < c->size[o] ? c->e[o][y->at] : 0;
        if (!x || (x == '.') == digit) y->pre[o] = 99;       // it has another number of digits
        else if (digit && y->pre[o] < 90) { const int p = y->pre[o] * 10 + (b - x); y->pre[o] = p > 2 ? 3 : p < -2 ? -3 : p; }
    }
    y->at++;
    const int mate = c->size[2] && c->err[2] < 255, one = ne_first(c) ? 2 : 1;
    int by = c->err[0] < c->err[1] ? 0 : 1;
    if (mate && c->err[2] <= c->err[by]) by = 2;
    y->context[0] = c->sign[one] == y->neg ? ne_of(y, c, one, 0) : 0;
    y->context[1] = c->sign[by] == y->neg ? ne_of(y, c, by, 1) : 0;
}
static void ne_begin(Near *y) { y->n = 0; y->in = y->at = y->before = 0; y->context[0] = y->context[1] = 0; }      // at a place that needn't be the begin of a row

// How many of 100 bits that digits take would be saved? By small counts of the digits after each context, in a window: after the usual contexts, and after these two as well.
enum { NE_PAYS = 3, NW_BITS = 12, NW_WAYS = 7 };
static inline float ne_log2(float x) { uint32_t u; memcpy(&u, &x, 4); return (float)u * (1.0f / (1 << 23)) - 126.94f; }      // about
static int ne_worth(const uint8_t *in, int64_t n, const Near *like) {
    enum { LOOKED = 1 << 16 };
    const int64_t w = n < LOOKED ? n : LOOKED;
    in += (n - w) / 2;
    int64_t digits = 0;
    for (int64_t i = 0; i < w; i++) digits += (uint8_t)(in[i] - '0') < 10;
    if (digits * 10 < w) return 0;
    uint16_t (*const t)[16] = got(calloc((size_t)NW_WAYS << NW_BITS, sizeof *t));      // of 10 digits, and their sum
    Near *const y = got(calloc(1, sizeof *y));
    y->stop = like->stop; y->mates = like->mates; memcpy(y->mate, like->mate, sizeof y->mate);
    uint32_t c4 = 0, whole = 0;                              // whole: what has come of this number
    float usual = 0, with = 0;
    for (int64_t i = 0; i < w; i++) {
        const int b = in[i], d = b - '0', digit = (uint8_t)d < 10;
        if (digit) {
            const NeCol *const c = &y->col[y->n < NE_COLS ? y->n : NE_COLS - 1];
            const int at = y->in ? y->at : 0;
            const uint32_t above = c->known && at < c->size[0] ? (uint32_t)c->e[0][at] : 0;
            const uint32_t h[NW_WAYS] = {c4 & 0xffff, whole, c4 & 0xffffff, c4 ^ y->n * 0x9E3779B1u, y->n * 32 + (uint32_t)at + above * 65536, y->context[0], y->context[1]};
            float p[NW_WAYS], long_ = 0;                     // long_: after the longest of the first four that has been there twice
            for (int k = 0; k < NW_WAYS; k++) {
                uint16_t *const q = t[((size_t)k << NW_BITS) + ((h[k] + (uint32_t)k) * 0x9E3779B1u >> (32 - NW_BITS))];
                p[k] = ((float)q[d] + 0.1f) / ((float)q[10] + 1.0f);
                if (k < 4 && (!k || q[10] > 1)) long_ = p[k];
                q[d]++; q[10]++;
            }
            const float two = long_ + p[4];
            const int a = h[5] != 0, z = h[6] != 0;
            usual -= ne_log2(two / 2);
            with -= ne_log2((two + (a ? p[5] : 0) + (z ? p[6] : 0)) / (float)(2 + a + z));
        }
        whole = digit ? (whole + (uint32_t)b + 1) * 0x9E3779B1u : 0;
        c4 = c4 << 8 | (uint32_t)b; ne_seen(y, b);
    }
    free(t); free(y);
    return usual > 0 ? (int)(100 * (usual - with) / usual) : 0;
}

// About log2(|x| + 1)
static inline float ne_far(double x) { return ne_log2((float)fabs(x) + 1.0f); }
// The companion of each column, if it has one: how far would its numbers be from what each other column says, in bits? Returns the bits saved.
static float ne_mates(const ArTable *t, NeMate *mate) {
    const int cols = t->cols, m = t->rows;
    memset(mate, 0, NE_MATES * sizeof *mate);
    if (!cols) return 0;
    double *const v = got(malloc((size_t)cols * (size_t)m * sizeof *v));
    int *const dec = got(malloc((size_t)cols * sizeof *dec)); float all = 0;
    for (int c = 0; c < cols; c++) {
        dec[c] = 0;
        for (int i = 0; i < m; i++) { const ArNum *const x = &t->num[i * cols + c]; if (x->dec < 10 && x->dec > dec[c]) dec[c] = x->dec; }
        for (int i = 0; i < m; i++) { const ArNum *const x = &t->num[i * cols + c]; v[c * m + i] = x->dec < 10 ? (double)(int64_t)x->v * (double)AR_TEN[dec[c] - x->dec] : 0; }
    }
    for (int c = 0; c < cols; c++) {
        const double *const z = v + c * m;
        float last = 0, step = 0;
        for (int i = 2; i < m; i++) { last += ne_far(z[i] - z[i - 1]); step += ne_far(z[i] - 2 * z[i - 1] + z[i - 2]); }
        const float base = last < step ? last : step; float best = base - 0.2f * (float)m - 24;       // telling it takes 10 bits
        if (best <= 0) continue;
        for (int j = 0; j < cols; j++) if (j != c) {
            const double *const o = v + j * m, up = dec[c] >= dec[j] ? (double)AR_TEN[dec[c] - dec[j]] : 1.0 / (double)AR_TEN[dec[j] - dec[c]];
            const int lag = j > c; float rises = 0, grows = 0, same = 0, late = 0;
            for (int i = 2; i < m; i++) {
                const double x = o[i - lag], y = o[i - lag - 1 + (i - lag < 1)];
                rises += ne_far(z[i] - z[i - 1] - (x - y) * up);
                grows += ne_far(z[i] - (y != 0 ? z[i - 1] * x / y : z[i - 1]));
                same += ne_far(z[i] - x * up); late += ne_far(z[i] - y * up);
            }
            #define TRY(e, h) if ((e) < best) { best = e; mate[c] = (NeMate){h, (uint8_t)j}; }
            TRY(rises, NE_RISES) TRY(grows, NE_GROWS) TRY(same, NE_SAME) if (!lag) TRY(late, NE_SAME_LAST)
            #undef TRY
        }
        if (mate[c].how) all += (base - best) * (float)t->all / (float)m;
    }
    free(v); free(dec);
    return all;
}
