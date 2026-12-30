// Pictures held as blocks of 8 by 8 cosines, whose sizes were rounded and then written in Huffman codes, as cameras and web pages have them.
//
// The codes are undone, and the numbers coded anew, each foretold from the blocks around it. Going back is exact, as such codes leave a packer no choice. No header is read:
// a table of codes is known by its shape (how many codes there are of each length, and then what each stands for), the start of the numbers and the order of the colors by trial,
// since any other gives an impossible code soon, the width by how alike the rows are, and the steps to which the sizes were rounded by how well the blocks then fit together.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "mix8.h"

typedef struct { int n, may; uint8_t sym[256], len[256]; uint16_t code[256], look[1024]; int32_t most[18], first[17]; } CsTable;    // look: length << 8 | symbol for codes of up to 10 bits
static const uint8_t CS_ORDER[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

// Is there a table of codes at p, with `fewest` of them or more? Returns its length, or 0. t->may: 1 if it can be one for sizes alone, 2 for runs of zeros with a size, 4 for these and
// runs of blocks without any. One of those in `want` has to be possible.
static int cs_table(const uint8_t *p, int64_t have, int fewest, int want, CsTable *t) {
    if (have < 18 || p[0] > 1 || p[1] > 3 || p[2] > 7) return 0;
    int n = 0, code = 0;
    for (int l = 1; l <= 16; l++) { n += p[l - 1]; code = code << 1; code += p[l - 1]; if (n > 256 || code > (1 << l) - 1) return 0; }   // the code of all ones stays free
    if (n < fewest || have < 16 + n || code < 1 << 15) return 0;      // a real one uses half of what there is, or more. One that starts a byte early doesn't
    uint8_t seen[256] = {0};
    int sizes = 1, runs = 1, blocks = 1;
    for (int i = 0; i < n; i++) {
        const int s = p[16 + i];
        if (seen[s]++) return 0;
        sizes &= s <= 11;
        blocks &= (s & 15) <= 10;
        runs &= (s & 15) <= 10 && ((s & 15) || s == 0 || s == 0xf0);
    }
    const int may = (sizes && n <= 12) | (runs && seen[0]) << 1 | blocks << 2;
    if (!(may & want)) return 0;
    memset(t, 0, sizeof *t);
    t->n = n; t->may = may;
    int i = 0;
    code = 0;
    for (int l = 1; l <= 16; l++) {
        t->first[l] = i - code;
        for (int k = 0; k < p[l - 1]; k++, i++, code++) {
            const int s = p[16 + i];
            t->sym[i] = (uint8_t)s; t->len[s] = (uint8_t)l; t->code[s] = (uint16_t)code;
            if (l <= 10) for (int j = 0; j < 1 << (10 - l); j++) t->look[code << (10 - l) | j] = (uint16_t)(l << 8 | s);
        }
        t->most[l] = p[l - 1] ? code << (16 - l) : -1;     // codes of this length are below it, as 16 bits
        code <<= 1;
    }
    t->most[17] = INT32_MAX;
    return 16 + n;
}
// The numbers' bytes, without the 0 after each 255. The bits come from the high one down. There are 16 readable bytes after the last.
typedef struct { const uint8_t *p; int64_t n, at; uint64_t v; int have; } CsBits;
static inline void cs_fill(CsBits *b) {                  // to 56 bits or more
    if (b->at < b->n + 8) { uint64_t w; memcpy(&w, b->p + b->at, 8); b->v |= __builtin_bswap64(w) >> b->have; }
    b->at += (63 - b->have) >> 3; b->have |= 56;
}
static inline int64_t cs_left(const CsBits *b) { return 8 * (b->n - b->at) + b->have; }
static inline int cs_symbol(CsBits *b, const CsTable *t) {      // -1 if it is none
    const uint32_t v = (uint32_t)(b->v >> 48);
    int l = t->look[v >> 6] >> 8, s = t->look[v >> 6] & 255;
    if (!l) {
        for (l = 11; l <= 16 && (int32_t)v >= t->most[l]; l++);
        if (l > 16) return -1;
        s = t->sym[(v >> (16 - l)) + t->first[l]];
    }
    b->v <<= l; b->have -= l;
    return s;
}
static inline int cs_number(CsBits *b, int size) {
    if (!size) return 0;
    const int v = (int)(b->v >> (64 - size));
    b->v <<= size; b->have -= size;
    return v < 1 << (size - 1) ? v - (1 << size) + 1 : v;
}
// The order of colors in each group of blocks, and which of the two pairs of tables each has. What is made for printing has a fourth color, black, which is as fine as the first.
typedef struct { uint8_t n, colors, wide, high; uint8_t color[10], table[10]; } CsOrder;
static const CsOrder CS_ORDERS[] = {
    {6, 3, 2, 2, {0, 0, 0, 0, 1, 2}, {0, 0, 0, 0, 1, 1}}, {3, 3, 1, 1, {0, 1, 2}, {0, 1, 1}}, {4, 3, 2, 1, {0, 0, 1, 2}, {0, 0, 1, 1}}, {4, 3, 1, 2, {0, 0, 1, 2}, {0, 0, 1, 1}},
    {1, 1, 1, 1, {0}, {0}}, {3, 3, 1, 1, {0, 1, 2}, {0, 0, 0}}, {6, 3, 2, 2, {0, 0, 0, 0, 1, 2}, {0, 0, 0, 0, 0, 0}},
    {4, 4, 1, 1, {0, 1, 2, 3}, {0, 1, 1, 0}}, {10, 4, 2, 2, {0, 0, 0, 0, 1, 2, 3, 3, 3, 3}, {0, 0, 0, 0, 1, 1, 0, 0, 0, 0}},
    {4, 4, 1, 1, {0, 1, 2, 3}, {0, 0, 0, 0}},
};
static inline int cs_fine(int color) { return color == 0 || color == 3; }
static inline int cs_two(const CsOrder *o) { for (int j = 0; j < o->n; j++) if (o->table[j]) return 1; return 0; }     // needs both pairs of tables
enum { CS_IN_PASSES = 7 };                               // the first ones, of up to three colors, may also come in passes
enum { CS_KINDS = sizeof CS_ORDERS / sizeof *CS_ORDERS, CS_ENDS = 256, CS_DEEPEST = 8191 };
typedef struct { const CsOrder *o; const CsTable *dc[2], *ac[2]; } CsCodes;
typedef struct { int16_t *x; int64_t room, groups, every, used; int end, spare; } CsNumbers;    // every: groups between two marks, or 0; used: bytes; end: CS_WRONG and so on; spare: the last bits
enum { CS_WRONG, CS_BROKEN, CS_WHOLE, CS_MANY };         // it ends at an impossible code; within a group, for want of bytes; where a group ends; or after `most` groups
// More groups than that aren't taken, as each block takes 128 bytes of memory, and somewhat more while it is coded: a picture of 250 million points takes 750 MB.
#ifndef CS_ROOM
#define CS_ROOM (6 << 20)
#endif
static int64_t cs_most(int64_t bytes, int blocks) { return (bytes / 2 + (1 << 19) < CS_ROOM ? bytes / 2 + (1 << 19) : CS_ROOM) / blocks; }
// Reads up to `most` groups of blocks from u, whose parts end at mark[..] and at m. Block k has its 64 numbers at x + 64 * k, in rows; the first is the whole one, not the difference.
// Stops at an impossible code. `ends`: how many bits were left after each of the first groups.
static void cs_read(const uint8_t *u, int64_t m, const int64_t *mark, int64_t marks, const CsCodes *t, int64_t most, CsNumbers *to, int64_t *ends) {
    const CsOrder *const o = t->o;
    to->groups = to->every = to->used = 0; to->end = to->spare = 0;
    for (int64_t part = 0; part <= marks; part++) {
        const int64_t from = part ? mark[part - 1] : 0;
        const int64_t before = to->groups;
        CsBits b = {u + from, (part < marks ? mark[part] : m) - from, 0, 0, 0};
        int last[4] = {0};
        for (;;) {
            const int64_t k = to->groups * o->n;
            to->used = from + b.at;
            if (k + o->n > to->room) { to->room = to->room * 2 + 1024; to->x = got(realloc(to->x, (size_t)to->room * 64 * sizeof(int16_t))); }
            for (int j = 0; j < o->n; j++) {
                int16_t *const x = to->x + 64 * (k + j);
                memset(x, 0, 64 * sizeof *x);
                cs_fill(&b);
                const int s = cs_symbol(&b, t->dc[o->table[j]]), color = o->color[j];
                if (s < 0) { to->end = cs_left(&b) < 16 ? CS_BROKEN : CS_WRONG; return; }
                last[color] += cs_number(&b, s);
                if (last[color] < -CS_DEEPEST || last[color] > CS_DEEPEST) return;
                x[0] = (int16_t)last[color];
                const CsTable *const ac = t->ac[o->table[j]];
                for (int z = 1; z < 64; z++) {
                    cs_fill(&b);
                    const int rs = cs_symbol(&b, ac);
                    if (rs <= 0) { if (!rs) break; to->end = cs_left(&b) < 16 ? CS_BROKEN : CS_WRONG; return; }
                    z += rs >> 4;
                    if (rs == 0xf0) { if (z >= 63) return; continue; }
                    if (z > 63) { to->end = cs_left(&b) < 0 ? CS_BROKEN : CS_WRONG; return; }
                    x[CS_ORDER[z]] = (int16_t)cs_number(&b, rs & 15);
                }
                if (cs_left(&b) < 0) { to->end = CS_BROKEN; return; }
            }
            const int64_t left = cs_left(&b);
            to->groups++;
            if (ends && !part && to->groups <= CS_ENDS) ends[to->groups - 1] = left;
            cs_fill(&b);
            to->spare = left & 7 ? (int)(b.v >> (64 - (left & 7))) : 0;
            if (left < 8) break;
            if (to->groups >= most) { to->end = CS_MANY; return; }
        }
        if (part < marks) {                               // before a mark, the byte is filled up with ones, and there is always the same number of groups
            const int64_t now = to->groups - before;
            if (!part) to->every = now;
            const int left = (int)(cs_left(&b) & 7);
            if (now != to->every || to->spare != (1 << left) - 1) return;
        } else to->end = !marks || to->groups - before <= to->every ? CS_WHOLE : CS_WRONG;
    }
}
// Writes them again, with the 0 after each 255 and the marks. Returns the bytes, or -1 if it would be more than `most` or has no code.
static int64_t cs_write(uint8_t *out, int64_t most, const CsCodes *t, const int16_t *x, int64_t groups, int64_t every, int spare) {
    const CsOrder *const o = t->o;
    uint64_t v = 0;
    int have = 0, last[4] = {0};
    int64_t at = 0;
#define CS_PUT(bits, l) do { v = v << (l) | (uint64_t)(bits); have += (l); } while (0)
#define CS_OUT() do { while (have >= 8) { const uint8_t b_ = (uint8_t)(v >> (have - 8)); if (at + 2 > most) { if (at >= most || b_ == 255) return -1; } out[at++] = b_; if (b_ == 255) out[at++] = 0; have -= 8; } } while (0)
    for (int64_t g = 0; g < groups; g++) {
        if (every && g && g % every == 0) {
            if (have) { const int fill = 8 - have; CS_PUT((1u << fill) - 1, fill); CS_OUT(); }
            if (at + 2 > most) return -1;
            out[at++] = 255; out[at++] = (uint8_t)(0xd0 + (g / every - 1) % 8);
            memset(last, 0, sizeof last);
        }
        for (int j = 0; j < o->n; j++, x += 64) {
            const int d = x[0] - last[o->color[j]], a = d < 0 ? -d : d, s = a ? 32 - __builtin_clz((unsigned)a) : 0;
            const CsTable *c = t->dc[o->table[j]];
            if (s > 11 || !c->len[s]) return -1;
            last[o->color[j]] = x[0];
            CS_PUT(c->code[s], c->len[s]);
            if (s) CS_PUT((unsigned)(d < 0 ? d + (1 << s) - 1 : d), s);
            CS_OUT();
            c = t->ac[o->table[j]];
            int run = 0, past = 63;
            while (past > 0 && !x[CS_ORDER[past]]) past--;
            for (int z = 1; z <= past; z++) {
                const int y = x[CS_ORDER[z]];
                if (!y) { run++; continue; }
                for (; run > 15; run -= 16) { if (!c->len[0xf0]) return -1; CS_PUT(c->code[0xf0], c->len[0xf0]); CS_OUT(); }
                const int q = 32 - __builtin_clz((unsigned)(y < 0 ? -y : y));
                if (q > 10 || !c->len[run << 4 | q]) return -1;
                CS_PUT(c->code[run << 4 | q], c->len[run << 4 | q]);
                CS_PUT((unsigned)(y < 0 ? y + (1 << q) - 1 : y), q);
                CS_OUT();
                run = 0;
            }
            if (past < 63) { if (!c->len[0]) return -1; CS_PUT(c->code[0], c->len[0]); CS_OUT(); }
        }
    }
    if (have) { const int fill = 8 - have; CS_PUT((unsigned)spare & ((1u << fill) - 1), fill); CS_OUT(); }
#undef CS_PUT
#undef CS_OUT
    return at;
}

#define CS_RATE (6 * M8_RATE)                            // how fast the weights learn
#define CS_MOST 255                                      // and up to where the counters count
// As mix8(), for up to seven counters, with the bias last.
static inline __attribute__((always_inline)) int cs_mix(Coder *c, int bit, Ctr *const *at, const int n, float *w) {
#if defined(__AVX2__) && defined(__FMA__) && !defined(DC_PLAIN)
    const __m256i s = _mm256_setr_epi32((int)*at[0], (int)*at[1], (int)*at[2], n > 3 ? (int)*at[3] : 0, n > 4 ? (int)*at[4] : 0, n > 5 ? (int)*at[5] : 0, n > 6 ? (int)*at[6] : 0, 0);
    const __m256i prob = _mm256_srli_epi32(s, 10), cnt = _mm256_and_si256(s, _mm256_set1_epi32(1023));
    const __m256 pf = _mm256_cvtepi32_ps(prob), p1 = _mm256_add_ps(pf, _mm256_set1_ps(M8_EDGE)), p0 = _mm256_sub_ps(_mm256_set1_ps((1 << 22) + 2 * M8_EDGE), p1);
    const __m256 lo = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(p1), _mm256_castps_si256(p0)));
    const __m256 some = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
    const __m256 x = _mm256_blend_ps(_mm256_and_ps(_mm256_mul_ps(lo, _mm256_set1_ps(0x1p-23f)), some), _mm256_set1_ps(M8_BIAS), 0x80), wv = _mm256_loadu_ps(w);
    const __m256 y = _mm256_mul_ps(x, wv);
    const __m128 y4 = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps(y, 1)), y2 = _mm_add_ps(y4, _mm_movehl_ps(y4, y4));
    int dx = (int)(_mm_cvtss_f32(_mm_add_ss(y2, _mm_movehdup_ps(y2))) * 177.445678f);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = SQUASH_T[dx + 2048];
    bit = code(c, bit, p);
    _mm256_storeu_ps(w, _mm256_fmadd_ps(x, _mm256_set1_ps((float)((bit << 12) - p) * CS_RATE), wv));
    const __m256 step = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(bit ? (1 << 22) - 1 : 0), pf), _mm256_add_ps(_mm256_cvtepi32_ps(cnt), _mm256_set1_ps(1.5f)));
    const __m256i np = _mm256_add_epi32(prob, _mm256_cvttps_epi32(step)), nn = _mm256_min_epi32(_mm256_add_epi32(cnt, _mm256_set1_epi32(1)), _mm256_set1_epi32(CS_MOST));
    uint32_t o[8];
    _mm256_storeu_si256((__m256i *)o, _mm256_or_si256(_mm256_slli_epi32(np, 10), nn));
    for (int j = n - 1; j >= 0; j--) *at[j] = o[j];
    return bit;
#else
    Ctr s[8] = {0};
    float x[8] = {0};
    volatile float y[8];                         // volatile: each step is rounded by itself, as above
    for (int j = 0; j < n; j++) {
        s[j] = *at[j];
        const float p1 = (float)(s[j] >> 10) + M8_EDGE, p0 = ((1 << 22) + 2 * M8_EDGE) - p1;
        int32_t b1, b0;
        memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
        x[j] = (float)(b1 - b0) * 0x1p-23f;
    }
    x[7] = M8_BIAS;
    for (int j = 0; j < 8; j++) y[j] = x[j] * w[j];
    for (int h = 4; h; h >>= 1) for (int j = 0; j < h; j++) y[j] = y[j] + y[j + h];
    int dx = (int)(y[0] * 177.445678f);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    const int p = squash(dx);
    bit = code(c, bit, p);
    const volatile float err = (float)((bit << 12) - p) * CS_RATE;
    for (int j = 0; j < 8; j++) w[j] = fmaf(x[j], err, w[j]);
    for (int j = n - 1; j >= 0; j--) {
        const int q = (int)(s[j] >> 10), k = (int)(s[j] & 1023);
        const volatile float step = (float)((bit ? (1 << 22) - 1 : 0) - q) / ((float)k + 1.5f);
        *at[j] = (Ctr)(q + (int)step) << 10 | (Ctr)(k + 1 < CS_MOST ? k + 1 : CS_MOST);
    }
    return bit;
#endif
}

// ---------------------------------------------------------------- coding the numbers
// A number is coded by its size, 0 to 11 bits, as answers to "is it more than 0, 1, 2, ..?", and then its lower bits and its sign. What is known before does not change
// with the answers, so four of them are foretold at once. One by one, each would wait for the one before.
enum { CS_IN_ = 7, CS_PARTS = 3, CS_SETS = 64 };
typedef struct { Ctr c[4]; } __attribute__((aligned(16))) CsRow;    // the counters of four answers
typedef struct { float w[8][4]; } __attribute__((aligned(64))) CsW; // and their weights, of seven counters and a bias
static inline int cs_size(int a) { return a ? 32 - __builtin_clz((unsigned)a) : 0; }
enum { CS_LEVELS = 12 };                                 // 0 1 2 3 4 5-6 7-9 10-14 15-23 24-39 40-79 80-: finer than the size
static uint8_t CS_LEVEL[128];
static void cs_tables(void) {
    for (int a = 0; a < 128; a++) CS_LEVEL[a] = (uint8_t)(a < 5 ? a : a < 7 ? 5 : a < 10 ? 6 : a < 15 ? 7 : a < 24 ? 8 : a < 40 ? 9 : a < 80 ? 10 : 11);
}
static inline int cs_level(int a) { return CS_LEVEL[a < 127 ? a : 127]; }
typedef struct { CsRow around[CS_LEVELS], within[CS_LEVELS], other[CS_LEVELS], count[32], exact[64], tail[64]; } CsRows;    // of one place in the block
typedef struct {
    CsRows rows[2][64][CS_PARTS];                        // sizes up to 4, 8 and 12
    CsRow both[2][6][CS_PARTS][CS_LEVELS][CS_LEVELS];
    CsRow dc[4][4][2][64];
    Ctr last[4][3][64][64];                              // where the last number is
    Ctr low[2][64][12][4], awaited[2][2][12][20], begun[1 << 14];                               // lower bits: by the size; by the value that is to be expected; by all numbers before
    Ctr edge[2][64][3][CS_LEVELS], beside[2][64][9], inner[2][64][27], big[2][64][3][12];       // signs: by the step over the edge; by the blocks beside it; the finer numbers; the size
    Ctr dc_low[2][16][8], dc_sign[2][3];
    CsW w[2][CS_SETS][CS_PARTS], w_dc[2][4];             // the weights
    float w_low[2][12][8], w_sign[2][3][8], w_last[3][64][8];
} CsPredictor;
static void cs_new(CsPredictor *m) {
    Ctr *const c = (Ctr *)m;
    for (size_t i = 0; i < offsetof(CsPredictor, w) / sizeof(Ctr); i++) c[i] = CTR_INIT;
    float *const w = (float *)m->w;
    const size_t n = (sizeof *m - offsetof(CsPredictor, w)) / sizeof(float), one = (sizeof m->w + sizeof m->w_dc) / sizeof(float);
    for (size_t i = 0; i < n; i++) w[i] = i < one ? i / 4 % 8 < CS_IN_ ? 0.25f : 0 : i % 8 < CS_IN_ ? 0.25f : 0;
}
// The size of a number from `from` to 4: how many of the four questions are answered with yes, from `from` on. `size` is it when coding.
static inline __attribute__((always_inline)) int cs_four(Coder *c, int size, const int from, CsRow *const *at, const int n, CsW *w) {
    int32_t p[4] __attribute__((aligned(16)));
#if defined(__AVX512VL__) && defined(__AVX512F__) && !defined(DC_PLAIN)
    #define ROW(j) _mm_load_si128((const __m128i *)at[j]->c)
    const __m128i none = _mm_setzero_si128();
    const __m512i s0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(ROW(1), ROW(0))), _mm256_set_m128i(ROW(3), ROW(2)), 1);
    const __m512i s1 = n > 4 ? _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(ROW(5), ROW(4))), _mm256_set_m128i(none, ROW(6)), 1) : _mm512_setzero_si512();
    #undef ROW
    const __m512 edge = _mm512_set1_ps(M8_EDGE), all = _mm512_set1_ps((1 << 22) + 2 * M8_EDGE), part = _mm512_set1_ps(0x1p-23f);
    const __m512 f0 = _mm512_cvtepi32_ps(_mm512_srli_epi32(s0, 10)), f1 = _mm512_cvtepi32_ps(_mm512_srli_epi32(s1, 10)), a0 = _mm512_add_ps(f0, edge), a1 = _mm512_add_ps(f1, edge);
    const __m512 x0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_castps_si512(a0), _mm512_castps_si512(_mm512_sub_ps(all, a0)))), part);
    __m512 x1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_castps_si512(a1), _mm512_castps_si512(_mm512_sub_ps(all, a1)))), part);
    x1 = _mm512_mask_mov_ps(n > 4 ? x1 : _mm512_setzero_ps(), 0xf000, _mm512_set1_ps(M8_BIAS));
    const __m512 w0 = _mm512_load_ps(w->w[0]), w1 = _mm512_load_ps(w->w[4]), y = _mm512_fmadd_ps(x0, w0, _mm512_mul_ps(x1, w1));
    const __m256 y2 = _mm256_add_ps(_mm512_castps512_ps256(y), _mm512_extractf32x8_ps(y, 1));
    const __m128 y1 = _mm_mul_ps(_mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1)), _mm_set1_ps(177.445678f));
    const __m128i dx = _mm_add_epi32(_mm_cvttps_epi32(_mm_max_ps(_mm_min_ps(y1, _mm_set1_ps(2047.0f)), _mm_set1_ps(-2047.0f))), _mm_set1_epi32(2048));
    _mm_store_si128((__m128i *)p, dx);
#elif defined(__AVX2__) && defined(__FMA__) && !defined(DC_PLAIN)
    #define TWO(j) _mm256_set_m128i(_mm_load_si128((const __m128i *)at[(j) + 1]->c), _mm_load_si128((const __m128i *)at[j]->c))
    const __m256i s[4] = {TWO(0), TWO(2), n > 4 ? TWO(4) : _mm256_setzero_si256(), n > 4 ? _mm256_zextsi128_si256(_mm_load_si128((const __m128i *)at[6]->c)) : _mm256_setzero_si256()};
    #undef TWO
    __m256 f[4], x[4], w_[4];
#pragma GCC unroll 4
    for (int h = 0; h < 4; h++) {
        f[h] = _mm256_cvtepi32_ps(_mm256_srli_epi32(s[h], 10)); w_[h] = _mm256_load_ps(w->w[2 * h]);
        const __m256 a = _mm256_add_ps(f[h], _mm256_set1_ps(M8_EDGE)), b = _mm256_sub_ps(_mm256_set1_ps((1 << 22) + 2 * M8_EDGE), a);
        x[h] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_castps_si256(a), _mm256_castps_si256(b))), _mm256_set1_ps(0x1p-23f));
    }
    if (n <= 4) x[2] = x[3] = _mm256_setzero_ps();
    x[3] = _mm256_blend_ps(x[3], _mm256_set1_ps(M8_BIAS), 0xf0);
    const __m256 y2 = _mm256_add_ps(_mm256_fmadd_ps(x[0], w_[0], _mm256_mul_ps(x[2], w_[2])), _mm256_fmadd_ps(x[1], w_[1], _mm256_mul_ps(x[3], w_[3])));
    const __m128 y1 = _mm_mul_ps(_mm_add_ps(_mm256_castps256_ps128(y2), _mm256_extractf128_ps(y2, 1)), _mm_set1_ps(177.445678f));
    _mm_store_si128((__m128i *)p, _mm_add_epi32(_mm_cvttps_epi32(_mm_max_ps(_mm_min_ps(y1, _mm_set1_ps(2047.0f)), _mm_set1_ps(-2047.0f))), _mm_set1_epi32(2048)));
#else
    float x[8][4] = {{0}};
    volatile float y[8];                                 // volatile: each step is rounded by itself, as above
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) {
            if (j < n) {
                const float p1 = (float)(at[j]->c[i] >> 10) + M8_EDGE, p0 = ((1 << 22) + 2 * M8_EDGE) - p1;
                int32_t b1, b0;
                memcpy(&b1, &p1, 4); memcpy(&b0, &p0, 4);
                x[j][i] = (float)(b1 - b0) * 0x1p-23f;
            }
            if (j == 7) x[j][i] = M8_BIAS;
            y[j] = x[j][i] * w->w[j][i];
        }
        for (int j = 0; j < 4; j++) y[j] = fmaf(x[j][i], w->w[j][i], y[j + 4]);        // rounded once, as above
        for (int h = 2; h; h >>= 1) for (int j = 0; j < h; j++) y[j] = y[j] + y[j + h];
        const volatile float z = y[0] * 177.445678f;
        p[i] = (int)(z < 2047.0f ? z > -2047.0f ? z : -2047.0f : 2047.0f) + 2048;
    }
#endif
    int g = from;
    for (; g < 4; g++) {
        const int q = SQUASH_T[p[g]], bit = code(c, size > g, q);
       
        if (!bit) break;
    }
    const int asked = (2 << (g < 4 ? g : 3)) - (1 << from);     // the answers up to g - 1 were yes, that at g was no
#if defined(__AVX512VL__) && defined(__AVX512F__) && !defined(DC_PLAIN)
    // The table has numbers of 16 bits, and is read from one before, which is there as dx is 1 or more.
    const __m128i er = _mm_maskz_sub_epi32((__mmask8)asked, _mm_maskz_set1_epi32((__mmask8)((1 << g) - 1), 4096), _mm_setr_epi32(SQUASH_T[p[0]], SQUASH_T[p[1]], SQUASH_T[p[2]], SQUASH_T[p[3]]));
    const __m512 e = _mm512_broadcast_f32x4(_mm_mul_ps(_mm_cvtepi32_ps(er), _mm_set1_ps(CS_RATE)));
    _mm512_store_ps(w->w[0], _mm512_fmadd_ps(x0, e, w0)); _mm512_store_ps(w->w[4], _mm512_fmadd_ps(x1, e, w1));
    const __mmask16 on = (__mmask16)(asked * 0x1111);
    const __m512 aim = _mm512_maskz_mov_ps((__mmask16)(((1 << g) - 1) * 0x1111), _mm512_set1_ps((1 << 22) - 1)), half = _mm512_set1_ps(1.5f);
    const __m512i low = _mm512_set1_epi32(1023), one = _mm512_set1_epi32(1), most = _mm512_set1_epi32(CS_MOST);
    #define LEARN(s, f) ({ const __m512i n_ = _mm512_and_si512(s, low); \
        const __m512i q_ = _mm512_add_epi32(_mm512_srli_epi32(s, 10), _mm512_cvttps_epi32(_mm512_div_ps(_mm512_sub_ps(aim, f), _mm512_add_ps(_mm512_cvtepi32_ps(n_), half)))); \
        _mm512_mask_or_epi32(s, on, _mm512_slli_epi32(q_, 10), _mm512_min_epi32(_mm512_add_epi32(n_, one), most)); })
    const __m512i t0 = LEARN(s0, f0);
    _mm_store_si128((__m128i *)at[0]->c, _mm512_castsi512_si128(t0)); _mm_store_si128((__m128i *)at[1]->c, _mm512_extracti32x4_epi32(t0, 1));
    _mm_store_si128((__m128i *)at[2]->c, _mm512_extracti32x4_epi32(t0, 2)); _mm_store_si128((__m128i *)at[3]->c, _mm512_extracti32x4_epi32(t0, 3));
    if (n > 4) {
        const __m512i t1 = LEARN(s1, f1);
        _mm_store_si128((__m128i *)at[4]->c, _mm512_castsi512_si128(t1)); _mm_store_si128((__m128i *)at[5]->c, _mm512_extracti32x4_epi32(t1, 1)); _mm_store_si128((__m128i *)at[6]->c, _mm512_extracti32x4_epi32(t1, 2));
    }
    #undef LEARN
#elif defined(__AVX2__) && defined(__FMA__) && !defined(DC_PLAIN)
    // those asked are from `from` to g, and before g they were answered with yes
    const __m128i lane = _mm_setr_epi32(0, 1, 2, 3), yes4 = _mm_cmpgt_epi32(_mm_set1_epi32(g), lane), on4 = _mm_and_si128(_mm_cmpgt_epi32(lane, _mm_set1_epi32(from - 1)), _mm_cmpgt_epi32(_mm_set1_epi32(g + 1), lane));
    const __m128i er = _mm_and_si128(_mm_sub_epi32(_mm_and_si128(yes4, _mm_set1_epi32(4096)), _mm_setr_epi32(SQUASH_T[p[0]], SQUASH_T[p[1]], SQUASH_T[p[2]], SQUASH_T[p[3]])), on4);
    const __m128 e4 = _mm_mul_ps(_mm_cvtepi32_ps(er), _mm_set1_ps(CS_RATE));
    const __m256 e = _mm256_set_m128(e4, e4), aim = _mm256_and_ps(_mm256_castsi256_ps(_mm256_broadcastsi128_si256(yes4)), _mm256_set1_ps((1 << 22) - 1));
    const __m256i on = _mm256_broadcastsi128_si256(on4);
#pragma GCC unroll 4
    for (int h = 0; h < 4; h++) {
        _mm256_store_ps(w->w[2 * h], _mm256_fmadd_ps(x[h], e, w_[h]));
        if (2 * h >= n) continue;
        const __m256i n_ = _mm256_and_si256(s[h], _mm256_set1_epi32(1023));
        const __m256i q_ = _mm256_add_epi32(_mm256_srli_epi32(s[h], 10), _mm256_cvttps_epi32(_mm256_div_ps(_mm256_sub_ps(aim, f[h]), _mm256_add_ps(_mm256_cvtepi32_ps(n_), _mm256_set1_ps(1.5f)))));
        const __m256i t = _mm256_blendv_epi8(s[h], _mm256_or_si256(_mm256_slli_epi32(q_, 10), _mm256_min_epi32(_mm256_add_epi32(n_, _mm256_set1_epi32(1)), _mm256_set1_epi32(CS_MOST))), on);
        _mm_store_si128((__m128i *)at[2 * h]->c, _mm256_castsi256_si128(t));
        if (2 * h + 1 < n) _mm_store_si128((__m128i *)at[2 * h + 1]->c, _mm256_extracti128_si256(t, 1));
    }
#else
    for (int i = 0; i < 4; i++) if (asked >> i & 1) {
        const volatile float e = (float)((i < g ? 4096 : 0) - SQUASH_T[p[i]]) * CS_RATE;
        for (int j = 0; j < 8; j++) w->w[j][i] = fmaf(x[j][i], e, w->w[j][i]);
        for (int j = 0; j < n; j++) {
            const int q = (int)(at[j]->c[i] >> 10), k = (int)(at[j]->c[i] & 1023);
            const volatile float step = (float)((i < g ? (1 << 22) - 1 : 0) - q) / ((float)k + 1.5f);
            at[j]->c[i] = (Ctr)(q + (int)step) << 10 | (Ctr)(k + 1 < CS_MOST ? k + 1 : CS_MOST);
        }
    }
#endif
    return g;
}

// ---------------------------------------------------------------- a block
// One color: its blocks in rows, with a frame of empty ones above, to the left and to the right. `past` has where the last number of each block is, `off` how far the first was from what
// was expected.
typedef struct { int16_t *x; uint8_t *past, *off; int64_t wide, high, row; uint8_t step[64]; uint32_t inverse[64]; int color; } CsPlane;
#define CS_ROOT 181                                      // 128 times the square root of 2
#define CS_8(...) __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__, __VA_ARGS__
static const int16_t CS_WEST[64] = {CS_8(0, -1, -1, -1, -1, -1, -1, -1)};       // so that nothing is taken from over the edge
static const int16_t CS_EAST[64] = {CS_8(-1, -1, -1, -1, -1, -1, -1, 0)};
static const uint8_t CS_ZONE[64] = {0, 0, 1, 1, 2, 3, 3, 3, 0, 1, 1, 2, 3, 3, 4, 4, 1, 1, 2, 3, 3, 4, 4, 4, 1, 2, 3, 3, 4, 4, 4, 5, 2, 3, 3, 4, 4, 4, 5, 5, 3, 3, 4, 4, 4, 5, 5, 5, 3, 4, 4, 4, 5, 5, 5, 5, 3, 4, 4, 5, 5, 5, 5, 5};
static inline int cs_bit(Coder *c, int bit, Ctr *s) {
    int p = ctr_p(*s);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    ctr_upd(s, bit, CS_MOST);
    return bit;
}
// The value that makes the picture go on without a step over the edge to the block before, 128 times, times the rounding step: `up` for the edge above, for each number of the
// first row, `side` for the one to the left, for each of the first column. Of this block, only what is known is taken away, as it comes. Sums wrap.
typedef struct { uint32_t up[8], side[8]; } CsEdges;
static void cs_edges(CsEdges *e, const int16_t *a, const int16_t *l, const uint8_t *step) {
    for (int u = 0; u < 8; u++) e->up[u] = 128u * (uint32_t)(a[u] * step[u]);
    for (int v = 1; v < 8; v++) for (int u = 0; u < 8; u++) e->up[u] += (uint32_t)((v & 1 ? -CS_ROOT : CS_ROOT) * (a[8 * v + u] * step[8 * v + u]));
    for (int v = 0; v < 8; v++) {
        uint32_t s = 128u * (uint32_t)(l[8 * v] * step[8 * v]);
        for (int u = 1; u < 8; u++) s += (uint32_t)((u & 1 ? -CS_ROOT : CS_ROOT) * (l[8 * v + u] * step[8 * v + u]));
        e->side[v] = s;
    }
}
#define CS_SIGN(v) (((v) > 0) + 2 * ((v) < 0))
static inline int cs_rounded(uint32_t s, uint32_t inverse) { const int e = (int)(((int64_t)(int32_t)s * inverse) >> 32); return e < -(1 << 20) ? -(1 << 20) : e > 1 << 20 ? 1 << 20 : e; }
#include "drawn.h"
static void cs_block(CsPredictor *m, Drawn *drawn, Coder *c, const CsPlane *p, const CsPlane *cross, int64_t bx, int64_t by) {
    const int64_t at = (by + 1) * p->row + bx + 1;
    int16_t *const x = p->x + 64 * at;
    const int16_t *const l = x - 64, *const a = x - 64 * p->row, *const al = a - 64, *const ar = a + 64, *const o = cross ? cross->x + 64 * at : NULL;
    const int k = p->color > 0, pl = p->past[at - 1], pa = p->past[at - p->row], po = cross ? cross->past[at] : p->past[at - p->row + 1];
    // Where its last number is.
    int past = 0;
    if (!c->dec) for (int z = 63; z > 0; z--) if (x[CS_ORDER[z]]) { past = z; break; }
    {
        Ctr *const s0 = m->last[0][p->color][(pl + pa) / 2], *const s1 = m->last[1][p->color][pl], *const s2 = m->last[2][p->color][pa], *const s3 = m->last[3][p->color][po];
        int node = 1;
        for (int b = 5; b >= 0; b--) {
            Ctr *const s[4] = {s0 + node, s1 + node, s2 + node, s3 + node};
            node = node << 1 | cs_mix(c, past >> b & 1, s, 4, m->w_last[p->color][node]);
        }
        past = node - 64;
    }
    p->past[at] = (uint8_t)past;
    if (past < DW_LONG) drawn = NULL;
    CsEdges edges;
    cs_edges(&edges, a, l, p->step);
    if (past && !drawn) {
        // What the blocks around have there, for all places at once.
        int16_t s[80], near_[64], beside[64];
        memset(s, 0, 16); memset(s + 72, 0, 16);
        for (int i = 0; i < 64; i++) { const int16_t t = (int16_t)(abs(a[i]) + abs(l[i])); s[8 + i] = t; near_[i] = (int16_t)(2 * t + abs(al[i]) + abs(ar[i])); }
        for (int i = 0; i < 64; i++) beside[i] = (int16_t)(s[i] + s[16 + i] + (s[7 + i] & CS_WEST[i]) + (s[9 + i] & CS_EAST[i]));
        if (o) for (int i = 0; i < 64; i++) beside[i] = (int16_t)(4 * abs(o[i]) + beside[i] / 4);
        // Its numbers from the last one to the first, so that each knows the finer ones around it: twice the next ones each way, and those beyond; and, up to 3, the next three.
        int16_t in[120] = {0};
        uint8_t few[120] = {0};
        int seen = 0;
        uint32_t begun = (uint32_t)past * 2 + (uint32_t)k;
        for (int z = past; z > 0; z--) {
            const int i = CS_ORDER[z], u = i & 7, v = i >> 3, q = v * 10 + u + 22;
            const int cn = cs_level(near_[i]), ci = cs_level(in[q]), cs = (seen < 7 ? seen : 7) * 4 + (past - z > 9 ? 3 : past - z > 3 ? 2 : past - z > 0);
            int e = 0, co;
            if (!v || !u) { e = cs_rounded(v ? edges.side[v] : edges.up[u], p->inverse[i]); co = cs_level((abs(e) + 32) >> 6); }
            else co = cs_level(beside[i]);
            const int ex = few[q + 1] * 16 + few[q + 10] * 4 + few[q + 11], set = (!v || !u ? 6 + !v : CS_ZONE[i]) + 8 * (z == past - 1 ? 0 : seen < 3 ? 1 : seen < 8 ? 2 : 3);
            const int t = abs(x[i]), size = c->dec ? 0 : cs_size(t);
            int g = 0;
            for (int part = 0; part < CS_PARTS; part++) {
                CsRows *const r = &m->rows[k][i][part];
                CsRow *const to[7] = {&r->around[cn], &r->within[ci], &m->both[k][CS_ZONE[i]][part][cn][ci], &r->count[cs], &r->other[co], &r->exact[ex], &r->tail[past]};
                g = part * 4 + cs_four(c, size - part * 4, !part && z == past, to, 7, &m->w[k][set + 32 * (z & 1)][part]);     // the last one isn't 0
                if (g < part * 4 + 4) break;
            }
            if (!g) { x[i] = 0; continue; }
            seen++;
            int r = 1;
            // The lower bits: the first two are foretold, the others are as good as noise.
            const int edge = !v || !u, b11 = g < 11 ? g : 11;
            const int want = edge ? (abs(e) + 64) >> 7 : (abs(a[i]) + abs(l[i]) + 1) >> 1, more = cs_size(want) - g;
            for (int b = g - 2; b >= 0; b--) {
                const int nth = g - 2 - b, so_far = want >> (b + 1);
                if (nth > 1) { r = r << 1 | code(c, t >> b & 1, 2048); continue; }
                const int as = more ? (more > 0) * 18 : r == so_far ? (want >> b & 1) * 4 + (b ? want >> (b - 1) & 1 : 0) * 2 + 1 : r < so_far ? 2 : 10;
                Ctr *const to[3] = {&m->low[k][i][b11][nth], &m->awaited[k][edge][b11][as], &m->begun[((begun + (uint32_t)(z << 12 | g << 8) + (uint32_t)r) * 0x2c1b3c6du) >> 18]};
                r = r << 1 | cs_mix(c, t >> b & 1, to, 3, m->w_low[k][b11]);
            }
            // The sign: only at the edges can much be known of it.
            int minus;
            if (!edge) minus = code(c, x[i] < 0, 2048);
            else {
                const int way = e > 16 ? 1 : e < -16 ? 2 : 0;
                Ctr *const to[4] = {&m->edge[k][i][way][way ? cs_level((abs(e) + 32) >> 6) : 0], &m->beside[k][i][CS_SIGN(a[i]) + 3 * CS_SIGN(l[i])],
                                    &m->inner[k][i][CS_SIGN(u < 7 ? x[i + 1] : 0) + 3 * CS_SIGN(v < 7 ? x[i + 8] : 0) + 9 * CS_SIGN(u < 7 && v < 7 ? x[i + 9] : 0)], &m->big[k][i][way][b11]};
                minus = cs_mix(c, x[i] < 0, to, 4, m->w_sign[k][way]);
            }
            const int y = minus ? -r : r;
            x[i] = (int16_t)y;
            in[q - 1] += (int16_t)(2 * r); in[q - 10] += (int16_t)(2 * r); in[q - 11] += (int16_t)r; in[q - 2] += (int16_t)r; in[q - 20] += (int16_t)r;
            few[q] = (uint8_t)(r < 3 ? r : 3);
            begun = (begun + (uint32_t)(y * 64 + z)) * 0x9e3779b1u;
            const uint32_t t2 = (uint32_t)(CS_ROOT * (y * p->step[i]));
            if (v) edges.up[u] -= t2;
            if (u) edges.side[v] -= t2;
        }
    }
    // The first number, which is how bright the block is. If it goes from coarse to fine, this comes before the others. The calmer of the two blocks beside it counts for more.
    const int has_l = bx > 0, has_a = by > 0;
    const int el = has_l ? cs_rounded(edges.side[0], p->inverse[0]) : 0, ea = has_a ? cs_rounded(edges.up[0], p->inverse[0]) : 0;
    int e = has_l ? el : ea, far = 0, calm = 0;
    if (has_l && has_a) {
        int64_t cl = 8, ca = 8;
        for (int v = 1; v < 8; v++) { cl += p->step[v] * (abs(l[v]) + (drawn ? 0 : abs(x[v]))); ca += p->step[8 * v] * (abs(a[8 * v]) + (drawn ? 0 : abs(x[8 * v]))); }
        cl = cl < 32767 ? cl : 32767; ca = ca < 32767 ? ca : 32767;
        cl *= cl; ca *= ca;
        e = (int)((el * ca + ea * cl) / (cl + ca)); far = abs(el - ea) >> 7;
    }
    for (int v = 1; v < 4; v++) calm += (drawn ? 0 : abs(x[v]) + abs(x[8 * v])) + abs(l[v]) + abs(a[8 * v]);
    const int want = (e + (e < 0 ? -64 : 64)) / 128, d = x[0] - want, t = abs(d), size = c->dec ? 0 : cs_size(t);
    const int c0 = (cs_size(far) < 7 ? cs_size(far) : 7) + 8 * (cs_size(calm) < 7 ? cs_size(calm) : 7), c1 = (p->off[at - 1] + p->off[at - p->row]) / 2, c2 = cross ? cross->off[at] : p->off[at - p->row + 1];
    int g = 0;
    for (int part = 0; part < 4; part++) {
        CsRow *const to[4] = {&m->dc[part][0][k][c0], &m->dc[part][1][k][c1], &m->dc[part][2][k][c2], &m->dc[part][3][k][past]};
        g = part * 4 + cs_four(c, size - part * 4, 0, to, 4, &m->w_dc[k][part]);
        if (g < part * 4 + 4) break;
    }
    p->off[at] = (uint8_t)g;
    int r = g > 0;
    for (int b = g - 2; b >= 0; b--) r = r << 1 | cs_bit(c, t >> b & 1, &m->dc_low[k][g < 15 ? g : 15][g - 2 - b < 7 ? g - 2 - b : 7]);
    if (g && cs_bit(c, d < 0, &m->dc_sign[k][el > ea + 256 ? 1 : ea > el + 256 ? 2 : 0])) r = -r;
    x[0] = (int16_t)(want + r);
    if (drawn) dw_block(drawn, c, p, x, past, &edges);
}
static void cs_plane(CsPlane *p, int64_t wide, int64_t high, int color, const uint8_t *step) {      // step: 64 bytes in the order of CS_ORDER, or NULL
    const size_t all = (size_t)((wide + 2) * (high + 1));
    *p = (CsPlane){.wide = wide, .high = high, .row = wide + 2, .color = color};
    p->x = got(calloc(all, 64 * sizeof(int16_t))); p->past = got(calloc(all, 1)); p->off = got(calloc(all, 1));
    for (int z = 0; z < 64; z++) {
        const uint32_t s = step ? step[z] : 1;
        p->step[CS_ORDER[z]] = (uint8_t)s; p->inverse[CS_ORDER[z]] = s == 1 ? UINT32_MAX : (uint32_t)((1ull << 32) / s + 1);
    }
}
static void cs_plane_done(CsPlane *p) { free(p->x); free(p->past); free(p->off); }

// ---------------------------------------------------------------- finding them
enum { CS_PASSES = 24 };
typedef struct { int64_t at, raw, back[2]; int color, from, to, more; } CsPass;        // see passes.h. back: how far before it its tables are; more: whether it has a further bit of numbers
typedef struct {
    int64_t at, raw;                                     // where the codes start, and how many bytes they take
    int64_t back[6];                                     // how far before that the tables are, dc and ac by turns, and the two lists of steps; 0 if there is none
    int64_t across, groups, every;
    int order, spare;
    int passes, cut[2];                                  // 0 passes: all numbers of a block are together. cut: by how many blocks the first color is narrower and lower than its groups
    CsPass pass[CS_PASSES];
} CsNotes;
static int64_t cs_down(const CsNotes *c) { return (c->groups + c->across - 1) / c->across; }
// Blocks in the order of the stream, to and from the planes. The last row may break off.
static void cs_lay(const CsNotes *c, int16_t *x, CsPlane *p, int back) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    for (int64_t g = 0; g < c->groups; g++) {
        const int64_t mx = g % c->across, my = g / c->across;
        for (int j = 0; j < o->n; j++, x += 64) {
            CsPlane *const q = &p[o->color[j]];
            const int fine = cs_fine(o->color[j]), i = o->color[j] == 3 ? j - (o->n - o->wide * o->high) : j;
            const int64_t bx = fine ? mx * o->wide + i % o->wide : mx, by = fine ? my * o->high + i / o->wide : my;
            int16_t *const y = q->x + 64 * ((by + 1) * q->row + bx + 1);
            if (back) memcpy(x, y, 128); else memcpy(y, x, 128);
        }
    }
}
// How many groups may be in a row. A block's first cosine down the block tells how it gets darker or lighter from top to bottom, and that agrees with the blocks above and below it only
// if they are that. In drawings most blocks say nothing about it, but there the likeness to the block above has a sharp peak. The widths with most of both come first; returns how many.
enum { CS_WIDTHS = 8, CS_WIDEST = 4096 };
static int cs_across(const CsOrder *o, const int16_t *x, int64_t groups, int64_t to[CS_WIDTHS]) {
    enum { SOME = 8192 };
    const int64_t most = groups / 2 < CS_WIDEST ? groups / 2 : CS_WIDEST;
    const int two = o->high == 2;                         // then one of the two neighbors is in the group itself
    int32_t *const v = got(malloc((size_t)groups * 3 * sizeof *v)), *const u = v + groups, *const first = u + groups;
    for (int64_t i = 0; i < groups; i++) { v[i] = x[64 * o->n * i + 8]; u[i] = x[64 * (o->n * i + (two ? o->wide : 0))]; first[i] = x[64 * o->n * i]; }
    int64_t *const like = got(malloc((size_t)(most + 2) * sizeof *like));      // the mean difference to the first block of the group w before, in 256ths
    for (int64_t w = 1; w <= most + 1 && w < groups; w++) {
        const int64_t some = groups - w < SOME ? groups - w : SOME, from = w + (groups - w - some) / 2;
        int64_t sum = 0;
        for (int64_t i = from; i < from + some; i++) sum += abs(first[i] - first[i - w]);
        like[w] = 256 * sum / some;
    }
    double top[CS_WIDTHS];
    int n = 0;
    for (int64_t w = 2; w <= most; w++) {
        int64_t from = w, end = two ? groups : groups - w, both = 0, in = 0, out = 0, say = 0;
        if (end - from > SOME) { from += (end - from - SOME) / 2; end = from + SOME; }
        const int32_t *const above = u - w, *const below = two ? u : u + w;
        for (int64_t i = from; i < end; i++) { const int32_t d = above[i] - below[i]; both += (int64_t)v[i] * d; in += (int64_t)v[i] * v[i]; out += (int64_t)d * d; say += (v[i] != 0) & (d != 0); }
        const double beside = (double)(like[w - 1] + like[w + 1]) / 2;
        double s = (beside - (double)like[w]) / (beside + 64);
        if (both > 0) s += (double)both / sqrt((double)in * (double)out) * (double)say / (double)(say + 30);
        if (s < 0.05 || (n == CS_WIDTHS && s <= top[n - 1])) continue;
        int k = n < CS_WIDTHS ? n++ : n - 1;
        for (; k && top[k - 1] < s; k--) { top[k] = top[k - 1]; to[k] = to[k - 1]; }
        top[k] = s; to[k] = w;
    }
    while (n && top[n - 1] * 2 < top[0]) n--;
    free(v); free(like);
    return n;
}
// Which 64 bytes before the codes are the steps of a color: those with which the first number of each block is closest to what its neighbors ask for.
static int64_t cs_steps(const uint8_t *in, int64_t from, int64_t to, const CsPlane *p) {
    enum { BLOCKS = 192, TEAM = 16, TEAMS = 2 * BLOCKS / TEAM };
    struct { float by, first, d[8]; } all[2][BLOCKS];      // what a block asks for, from the left and from above. by: the largest number of it
    int n[2] = {0}, teams = 0, side[TEAMS + 2];
    const int64_t blocks = p->wide * p->high;
    for (int k = 0; k < BLOCKS; k++) {
        const int64_t at = blocks * k / BLOCKS, bx = at % p->wide, by = at / p->wide;
        const int16_t *const x = p->x + 64 * ((by + 1) * p->row + bx + 1);
        for (int way = 0; way < 2; way++) if (way ? by : bx) {
            const int16_t *const y = way ? x - 64 * p->row : x - 64;
            const int s = way ? 8 : 1;
            __typeof__(all[0][0]) b = {.first = (float)(y[0] - x[0])};
            for (int v = 1; v < 8; v++) { b.d[v] = (float)(((v & 1 ? -y[v * s] : y[v * s]) - x[v * s]) * CS_ROOT) / 128; b.by = fmaxf(b.by, fabsf(b.d[v])); }
            int j = n[way]++;
            for (; j && all[way][j - 1].by < b.by; j--) all[way][j] = all[way][j - 1];
            all[way][j] = b;
        }
    }
    if (n[0] + n[1] < 8) return 0;
    // In teams of 16, which are done at once. Those with the largest numbers first, since wrong steps cost most there, and a sum that is too large already ends early.
    _Alignas(64) float d[TEAMS + 2][8][TEAM];
    memset(d, 0, sizeof d);
    for (int k = 0; k < BLOCKS; k += TEAM) for (int way = 0; way < 2; way++) if (k < n[way]) {
        for (int i = 0; i < TEAM && k + i < n[way]; i++) { d[teams][0][i] = all[way][k + i].first; for (int v = 1; v < 8; v++) d[teams][v][i] = all[way][k + i].d[v]; }
        side[teams++] = way;
    }
    int place[2][8] = {{0}};
    for (int z = 0; z < 64; z++) { const int i = CS_ORDER[z]; if (i < 8) place[0][i] = z; if (!(i & 7)) place[1][i >> 3] = z; }
    int64_t least = INT64_MAX, best = 0, zero = INT64_MAX;                    // zero: the first one from q on
    for (int64_t q = to - 1; q > to - 64 && q >= from; q--) if (!in[q]) zero = q;
    for (int64_t q = to - 63; q >= from; q--) {            // the first one is none at all
        const int none = q == to - 63;
        float r[2][8];
        if (none) for (int v = 0; v < 8; v++) r[0][v] = r[1][v] = 1;
        else {
            if (!in[q]) zero = q;
            if (zero < q + 64) continue;
            const float whole = 1.0f / in[q];
            for (int v = 1; v < 8; v++) { r[0][v] = in[q + place[0][v]] * whole; r[1][v] = in[q + place[1][v]] * whole; }
        }
        int64_t cost = 0;
        for (int k = 0; k < teams && cost < least; k++) {
            const float *const w = r[side[k]];
            float e[TEAM];
            int32_t is[TEAM], sum = 0;                     // the bits of a number as a float are about its logarithm
            for (int i = 0; i < TEAM; i++) e[i] = d[k][0][i];
            for (int v = 1; v < 8; v++) for (int i = 0; i < TEAM; i++) e[i] += d[k][v][i] * w[v];
            for (int i = 0; i < TEAM; i++) { const float a = fabsf(e[i]); e[i] = (a < 255 ? a : 255) + 1; }
            memcpy(is, e, sizeof is);
            for (int i = 0; i < TEAM; i++) sum += (is[i] - 0x3f800000) >> 8;
            cost += sum;
        }
        if (none) least = cost * 100 / 97;
        else if (cost < least) { least = cost; best = q; }
    }
    return best;
}
static int cs_codes(const uint8_t *before, int64_t have, const CsNotes *c, CsTable t[4], CsCodes *to) {      // the tables, from the bytes before the codes
    to->o = &CS_ORDERS[c->order];
    for (int k = 0; k < 4; k++) {
        if (k > 1 && !c->back[k]) { t[k] = t[k - 2]; continue; }
        if (c->back[k] < 1 || c->back[k] > have || !cs_table(before - c->back[k], c->back[k], 1, 1 << (k & 1), &t[k])) return 0;
    }
    to->dc[0] = &t[0]; to->ac[0] = &t[1]; to->dc[1] = &t[2]; to->ac[1] = &t[3];
    return 1;
}
typedef struct { uint8_t *u; int64_t *mark, m, marks, room, end; } CsBytes;
// The bytes from `at` on without what the codes don't need, up to the first 255 that is something else, and up to `most` of them. end: where they end; 1 if that is where all ends.
static int cs_bytes(const uint8_t *in, int64_t n, int64_t at, int64_t most, CsBytes *b) {
    b->m = b->marks = 0;
    while (at < n && b->m < most) {
        const uint8_t *const p = memchr(in + at, 255, (size_t)(n - at));
        int64_t len = p ? p - (in + at) : n - at;
        if (len > most - b->m) len = most - b->m;
        memcpy(b->u + b->m, in + at, (size_t)len);
        b->m += len; at += len;
        if (at >= n || b->m >= most) break;
        if (at + 1 < n && !in[at + 1]) { b->u[b->m++] = 255; at += 2; continue; }
        if (at + 1 < n && in[at + 1] == 0xd0 + b->marks % 8) {
            if (b->marks >= b->room) { b->room = b->room * 2 + 64; b->mark = got(realloc(b->mark, (size_t)b->room * sizeof *b->mark)); }
            b->mark[b->marks++] = b->m; at += 2; continue;
        }
        memset(b->u + b->m, 0, 16);
        b->end = at;
        return at + 1 >= n;
    }
    memset(b->u + b->m, 0, 16);
    b->end = at;
    return 1;
}
typedef struct { CsTable t[4]; int64_t place[4], after, until, budget; int have; CsBytes bytes; CsNumbers x; uint8_t *again; } CsFinder;       // budget: how many more bytes may be read in vain
static CsFinder cs_finder(int64_t n) { return (CsFinder){.budget = n / 2 + (1 << 19)}; }
static void cs_finder_done(CsFinder *f) { free(f->bytes.u); free(f->bytes.mark); free(f->x.x); free(f->again); }
#ifndef CS_FEWEST
#define CS_FEWEST 64                                     // groups * blocks: less isn't worth the notes
#endif
// Codes get in step by themselves, so a start that is a little early shows only in how many groups there are. How many bytes later do they make whole rows? 0 if nowhere.
static int64_t cs_later(const CsBytes *b, const CsCodes *t, const int64_t *ends, int64_t groups, int64_t across) {
    CsNumbers y = {0};
    int64_t to = 0;
    for (int64_t q = 1; q < 64 && q < b->m && !to; q++) {
        int64_t later[CS_ENDS];
        cs_read(b->u + q, b->m - q, NULL, 0, t, 48, &y, later);
        for (int64_t j = y.groups < 48 ? 0 : 40; j < y.groups && !to; j++) for (int64_t i = 0; i < CS_ENDS && i < groups; i++) if (ends[i] == later[j]) { if ((groups - i + j) % across == 0) to = q; break; }
    }
    free(y.x);
    return to;
}
static void cs_lists(const CsFinder *f, const uint8_t *in, CsNotes *c) {       // where the steps are
    const CsOrder *const o = &CS_ORDERS[c->order];
    CsPlane p[4];
    enum { BEFORE = 2048 };                                 // of 750 pictures the steps were 2.6 KB before the codes at most, but for three small ones, where chance found them
    const int64_t farthest = least(1 << 17, (1 << 13) + 16 * c->raw);
    const int64_t down = cs_down(c);
    int64_t from = f->place[0] > BEFORE ? f->place[0] - BEFORE : 0;
    if (c->at - from > farthest) from = c->at - farthest;     // the oldest table may be a chance find tens of megabytes back: a search from there took minutes
    for (int k = 0; k < o->colors; k++) cs_plane(&p[k], cs_fine(k) ? c->across * o->wide : c->across, cs_fine(k) ? down * o->high : down, k, NULL);
    cs_lay(c, f->x.x, p, 0);
    for (int k = 0; k < o->colors && k < 2; k++) { const int64_t q = cs_steps(in, from, c->at, &p[k]); c->back[4 + k] = q ? c->at - q : 0; }
    for (int k = 0; k < o->colors; k++) cs_plane_done(&p[k]);
}
static int cs_passes(CsFinder *f, const uint8_t *in, int64_t n, int64_t after, CsNotes *c);        // in passes.h
// Do codes start at `at`? Then the notes, but for the steps.
static int cs_starts(CsFinder *f, const uint8_t *in, int64_t n, int64_t at, CsNotes *c) {
    enum { PROBE = 1024, MORE = 16384, GROUPS = 24 };
    CsBytes *const b = &f->bytes;
    if (in[at] == 255 && (at + 1 >= n || in[at + 1])) return 0;
    int ready = 0;
    static const int8_t PAIRS[2][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}};
    for (int order = 0; order < CS_KINDS; order++) {
        const CsOrder *const o = &CS_ORDERS[order];
        const int two = cs_two(o);
        for (int way = 0; way < (two ? 2 : 3); way++) {
            int t[4], ok = 1;
            if (f->have < (two || way ? 4 : 2)) continue;
            for (int k = 0; k < 4; k++) t[k] = two ? PAIRS[way][k] : k & 1 ? (way ? way : f->have - 1) : (way ? 0 : f->have - 2);
            for (int k = 0; k < 4; k++) ok &= f->t[t[k]].may >> (k & 1) & 1;
            if (!ok || f->t[t[1]].n < 4) continue;       // with fewer, zeros are a picture too
            if (!ready) {
                if (!b->u) { b->u = got(malloc((size_t)n + 32)); f->again = got(malloc((size_t)n + 32)); }
                cs_bytes(in, n, at, PROBE, b);
                if (b->m < 16) return 0;
                ready = 1;
            }
            const CsCodes codes = {o, {&f->t[t[0]], &f->t[t[2]]}, {&f->t[t[1]], &f->t[t[3]]}};
            cs_read(b->u, b->m, b->mark, b->marks, &codes, GROUPS, &f->x, NULL);
            f->budget -= 16 + f->x.used;
            if (f->x.end == CS_WRONG || (f->x.end == CS_BROKEN && b->m < PROBE && b->end < n)) continue;
            // It may be. Then all of it has to be, or all that there is where the data was cut.
            if (n - at > MORE) {
                cs_bytes(in, n, at, MORE, b);
                cs_read(b->u, b->m, b->mark, b->marks, &codes, cs_most(b->m, o->n), &f->x, NULL);
                f->budget -= f->x.used;
                if (f->x.end == CS_WRONG || f->x.end == CS_MANY) { cs_bytes(in, n, at, PROBE, b); continue; }
            }
            const int cut = cs_bytes(in, n, at, INT64_MAX, b);
            int64_t ends[CS_ENDS], wide[CS_WIDTHS], from = at;
            cs_read(b->u, b->m, b->mark, b->marks, &codes, cs_most(b->m, o->n), &f->x, ends);
            if (f->x.end == CS_WRONG || f->x.end == CS_MANY || (f->x.end == CS_BROKEN && !cut) || f->x.groups * o->n < CS_FEWEST) { f->budget -= f->x.used; cs_bytes(in, n, at, PROBE, b); continue; }
            // The sharpest width that makes whole rows, from here on or from a little later.
            const int widths = cs_across(o, f->x.x, f->x.groups, wide);
            int64_t across = widths ? wide[0] : f->x.groups < CS_WIDEST ? f->x.groups : CS_WIDEST;
            if (f->x.end == CS_WHOLE && !f->x.every) for (int k = 0; k < widths; k++) {
                if (f->x.groups % wide[k] == 0) { across = wide[k]; break; }
                const int64_t skip = cs_later(b, &codes, ends, f->x.groups, wide[k]);
                if (!skip) continue;
                for (int64_t q = 0; q < skip; q++) from += in[from] == 255 ? 2 : 1;        // so many bytes later, counted as they are
                cs_bytes(in, n, from, INT64_MAX, b);
                cs_read(b->u, b->m, b->mark, b->marks, &codes, cs_most(b->m, o->n), &f->x, NULL);
                if (f->x.end != CS_WHOLE) return 0;
                across = wide[k];
                break;
            }
            *c = (CsNotes){.at = from, .across = across, .groups = f->x.groups, .every = f->x.every, .order = order, .spare = f->x.spare};
            for (int k = 0; k < (two ? 4 : 2); k++) c->back[k] = from - f->place[t[k]];
            c->raw = cs_write(f->again, n - from, &codes, f->x.x, c->groups, c->every, c->spare);
            return c->raw >= 64 && !memcmp(f->again, in + from, (size_t)c->raw);
        }
    }
    return 0;
}
// The next place from i on where a table of codes may be: those of up to 8 bits take a quarter of what there is, or more, and leave some.
static inline int cs_may(const uint8_t *p) {
    const int of = p[0] * 128 + p[1] * 64 + p[2] * 32 + p[3] * 16 + p[4] * 8 + p[5] * 4 + p[6] * 2 + p[7];
    return of >= 64 && of < 256;
}
static int64_t cs_next(const uint8_t *in, int64_t n, int64_t i) {
#ifdef MX_ANY
    // For each of the five the bytes are shifted by one, so that all are compared at once with their bounds.
  #ifdef MX_SIMD
    #define UPTO(k, most) _mm512_cmple_epu8_mask(_mm512_loadu_si512(in + i + k), _mm512_set1_epi8(most))
  #else
    #define UPTO32(k, most) ({ const __m256i x_ = _mm256_loadu_si256((const __m256i *)(in + i + (k))); (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(x_, _mm256_set1_epi8(most)), x_)); })
    #define UPTO(k, most) (UPTO32(k, most) | (uint64_t)UPTO32(32 + (k), most) << 32)
  #endif
    for (; i + 72 < n; i += 64) {
        uint64_t is = UPTO(0, 1) & UPTO(1, 3);
        if (!is || !(is &= UPTO(2, 7) & UPTO(3, 15) & UPTO(4, 31))) continue;
        for (; is; is &= is - 1) if (cs_may(in + i + __builtin_ctzll(is))) return i + __builtin_ctzll(is);
    }
    #undef UPTO
#endif
    for (; i + 18 < n; i++) if (cs_may(in + i)) return i;
    return n;
}
// The next picture from `from` on. Returns 0 if there is none.
static int cs_find(CsFinder *f, const uint8_t *in, int64_t n, int64_t from, CsNotes *c) {
    enum { REACH = 300 };
    f->have = 0; f->after = f->until = -1;
    for (int64_t i = from; i < n;) {
        // A table with a single code is common in zeros, so it counts only right behind another one.
        CsTable t;
        int64_t next = -1;
        int len = 0;
        if (f->have && i == f->after) for (int64_t j = i; j < i + 6 && j + 17 <= n; j++) if (in[j] <= 1 && (len = cs_table(in + j, n - j, 1, 3, &t))) { next = j; break; }
        if (next < 0) { next = cs_next(in, n, i); if (next < n) len = cs_table(in + next, n - next, 2, 3, &t); }
        // After the last table, the codes may start. What comes next may look like a table by chance, so it is tried there too.
        if (f->have >= 2) for (; f->after < next + len && f->after < f->until && f->after + 64 < n && f->budget > 0; f->after++) if (cs_starts(f, in, n, f->after, c)) {
            if (next < n && c->at + c->raw > next && c->at + c->raw < next + len + REACH) continue;        // the rest of the tables, which can be read as codes, too
            f->budget += 4 * c->raw + (1 << 15);
            cs_lists(f, in, c);                           // not before: up to 300 finds in a row may have been thrown away
            return 1;
        }
        if (next >= n) return 0;
        if (!len) { i = next + 1; continue; }
        if (f->have == 4) { memmove(f->place, f->place + 1, 3 * sizeof *f->place); memmove(f->t, f->t + 1, 3 * sizeof *f->t); f->have = 3; }
        f->place[f->have] = next; f->t[f->have++] = t;
        i = f->after = next + len; f->until = i + REACH;
        if (f->budget > 0 && cs_passes(f, in, n, i, c)) return 1;
    }
    return 0;
}

// ---------------------------------------------------------------- a picture in bands
// A large one is coded in several bands, each by itself, so that they can be done at the same time. How many depends on its size alone.
enum { CS_BANDS = 16 };
#ifndef CS_BAND
#define CS_BAND (1 << 19)
#endif
typedef struct { CsNotes c; CsPlane p[4]; CsPredictor *m; Drawn *drawn; int copies; Coder coder; int16_t *x; int bad; } CsBand;
static int cs_bands(const CsNotes *c) {
    const int64_t b = 1 + c->raw / CS_BAND, most = (cs_down(c) + 7) / 8;
    return (int)(b < most ? b < CS_BANDS ? b : CS_BANDS : most < CS_BANDS ? most : CS_BANDS);
}
// What a band's planes take, with the frame around each, which counts for a narrow picture: those of the largest band. 130 bytes to a block, and up to 28 for DwSeen.
static int64_t cs_band_takes(const CsNotes *c, int bands) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    const int64_t down = (cs_down(c) + bands - 1) / bands;
    int64_t all = 0;
    for (int j = 0; j < o->colors; j++) all += 158 * ((c->across * (cs_fine(j) ? o->wide : 1) + 2) * (down * (cs_fine(j) ? o->high : 1) + 1));
    return all;
}
// And with all numbers, what coding a picture takes, one band at a time.
static int64_t cs_takes(const CsNotes *c, int bands) { return 128 * (c->groups * CS_ORDERS[c->order].n) + cs_band_takes(c, bands); }
// Whether to go from coarse to fine (1) and whether to look for blocks that come again (2), see drawn.h. x: all numbers, before: as below.
static int cs_way(const CsNotes *c, const int16_t *x, const uint8_t *before) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    const int64_t sparse = 1 + c->groups / 1024;
    dw_tables();
    return dw_drawn(x, (c->groups + sparse - 1) / sparse, sparse * o->n, c->back[4] ? before - c->back[4] : NULL) + 2 * dw_copies(x, c->groups, o->n);
}
// Band k. x: all numbers, in the order of the stream; before: what stands before the codes, up to there.
static void cs_band(CsBand *b, const CsNotes *c, int bands, int k, int way, int16_t *x, const uint8_t *before) {
    const CsOrder *const o = &CS_ORDERS[c->order];
    const int64_t down = cs_down(c), from = down * k / bands, to = down * (k + 1) / bands;
    memset(b, 0, sizeof *b);
    b->c = *c;
    b->c.groups = (to * c->across < c->groups ? to * c->across : c->groups) - from * c->across;
    b->x = x + 64 * o->n * from * c->across;
    b->m = got(aligned_alloc(64, sizeof *b->m));
    if (way & 1) b->drawn = got(aligned_alloc(64, sizeof *b->drawn));
    b->copies = way >> 1;
    for (int j = 0; j < o->colors; j++) {
        const int fine = cs_fine(j);
        const int64_t back = c->back[fine ? 4 : 5];
        cs_plane(&b->p[j], fine ? c->across * o->wide : c->across, fine ? (to - from) * o->high : to - from, fine ? 0 : j, back ? before - back : NULL);
    }
}
static void cs_band_code(CsBand *b) {                    // either way
    const int colors = CS_ORDERS[b->c.order].colors;
    cs_new(b->m);
    if (b->drawn) dw_new(b->drawn);
    if (!b->coder.dec) cs_lay(&b->c, b->x, b->p, 0);
    for (int j = 0; j < colors && !b->bad; j++) {
        const CsPlane *const p = &b->p[j];
        DwSeen seen;
        if (b->copies) dw_seen_new(&seen, p);
        for (int64_t by = 0; by < p->high && !b->bad; by++) {
            for (int64_t bx = 0; bx < p->wide; bx++) {
                const int64_t at = (by + 1) * p->row + bx + 1;
                if (b->copies && dw_same(&seen, &b->coder, p, at)) continue;
                cs_block(b->m, b->drawn, &b->coder, p, j == 2 ? &b->p[1] : NULL, bx, by);
                if (b->copies) dw_note(&seen, p, at);
            }
            b->bad = b->coder.dec && coder_over(&b->coder);
        }
        if (b->copies) dw_seen_done(&seen);
    }
    if (b->coder.dec) cs_lay(&b->c, b->x, b->p, 1);
}
static void cs_band_done(CsBand *b) { for (int j = 0; j < 4; j++) cs_plane_done(&b->p[j]); free(b->m); free(b->drawn); }
