// Deflate undone. Data often holds streams that were deflated already, in archives, documents and
// installers. Those bytes look random, yet all of them follow from the text inside and from the habits
// of the program that packed it. This finds such streams by trying to unpack at every byte, without
// looking for the header of any format. Then it does as the packer did, and notes only where the
// packer did something else. Two habits cover the packers in use:
//   chains   the hash chains of zlib and its like, with the limits of one of its levels;
//   optimal  a parse of least cost, where the prices are the code lengths of the block itself. They
//            are sent before the tokens. The packer worked with prices close to these, whatever its
//            search was like.
// Both ways run the same prediction of the next token. Needs coder.h.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

typedef struct {
    int64_t bit, body;         // where its header and its first token start, in bits from the stream's start
    int64_t tok; int32_t n;    // its first token and how many there are; for a stored block n is its length
    int64_t end;               // where its text ends
    uint8_t type, last;        // 0 stored, 1 fixed, 2 dynamic
    int16_t nl, nd;            // how many code lengths there are of each kind
    uint8_t len[288 + 32];     // the code lengths, literals and lengths first
} DfBlk;
typedef struct {
    uint8_t *text; int64_t n, cap;
    uint32_t *tok; int64_t nt, tcap;     // a literal, or length << 16 | (distance - 1)
    DfBlk *blk; int nb, bcap;
    int64_t bits;              // how many bits of the input the tokens take
    int whole, open;           // the last block has ended; the last block was cut before its end
} DfStream;

static const uint16_t DF_LEN[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t DF_LENX[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t DF_DIST[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t DF_DISTX[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
static const uint8_t DF_ORDER[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
static uint8_t DF_LSLOT[259];           // the slot of a length
static uint16_t DF_KRAFT[4096];         // what four lengths of 3 bits take of 128

typedef uint8_t v16 __attribute__((vector_size(16)));
typedef uint16_t v8h __attribute__((vector_size(16)));
static v16 DF_MOVE[8];                  // makes room in front by closing the gap at i

static void df_tables(void) {
    for (int i = 0; i < 8; i++) for (int j = 0; j < 8; j++) { int from = j == 0 ? 0 : j <= i ? j - 1 : j; DF_MOVE[i][2 * j] = (uint8_t)(2 * from); DF_MOVE[i][2 * j + 1] = (uint8_t)(2 * from + 1); }
    for (int l = 3; l < 259; l++) for (int i = 0; i < 29; i++) if (DF_LEN[i] <= l) DF_LSLOT[l] = (uint8_t)i;
    for (int v = 0; v < 4096; v++) for (int i = 0; i < 4; i++) { int l = v >> (3 * i) & 7; if (l) DF_KRAFT[v] += 128 >> l; }
}
static inline int df_dslot(int d) {     // of a distance less 1
    if (d < 4) return d;
    int h = 31 - __builtin_clz((unsigned)d);
    return 2 * h + (d >> (h - 1) & 1);
}

// The next bits of the input at bit b, at least 57 of them; zeros past the end.
static inline uint64_t df_peek(const uint8_t *in, int64_t n, int64_t b) {
    int64_t i = b >> 3;
    uint64_t v = 0;
    if (i + 8 <= n) memcpy(&v, in + i, 8);
    else if (i < n) memcpy(&v, in + i, n - i);
    return v >> (b & 7);
}

// ---------------------------------------------------------------- unpacking
// Decoding by a table of 2^DF_TB entries, symbol << 4 | length. Longer codes, which are rare, go by
// the first code of each length.
#define DF_TB 10
typedef struct { uint16_t t[1 << DF_TB], sym[288]; int32_t first[17], at[17]; } DfTab;

static inline uint32_t df_rev(uint32_t c, int l) {
    c = (c & 0x5555) << 1 | (c >> 1 & 0x5555);
    c = (c & 0x3333) << 2 | (c >> 2 & 0x3333);
    c = (c & 0x0f0f) << 4 | (c >> 4 & 0x0f0f);
    c = (c & 0x00ff) << 8 | (c >> 8 & 0x00ff);
    return c >> (16 - l);
}

// Returns 0 if the lengths make no proper code. One code alone is allowed, as deflate has it.
static int df_table(const uint8_t *len, int n, DfTab *T) {
    int cnt[17] = {0}, next[17], code = 0, used = 0, left = 1;
    for (int i = 0; i < n; i++) cnt[len[i]]++;
    cnt[0] = 0;
    for (int l = 1; l <= 15; l++) { left = 2 * left - cnt[l]; if (left < 0) return 0; used += cnt[l]; }
    if (left > 0 && used > 1) return 0;     // so the tables are built only for what is likely a stream
    int at = 0;
    for (int l = 1; l <= 15; l++) {
        code = (code + cnt[l - 1]) << 1;
        next[l] = code; T->first[l] = code; T->at[l] = at;
        at += cnt[l];
    }
    T->first[16] = 1 << 30; T->at[16] = at;
    if (left > 0) memset(T->t, 0, sizeof T->t);
    int fill[17];
    memcpy(fill, T->at, sizeof fill);
    for (int i = 0; i < n; i++) {
        int l = len[i];
        if (!l) continue;
        T->sym[fill[l]++] = (uint16_t)i;
        uint32_t r = df_rev((uint32_t)next[l]++, l);
        if (l <= DF_TB) for (uint32_t k = r; k < 1u << DF_TB; k += 1u << l) T->t[k] = (uint16_t)(i << 4 | l);
        else T->t[r & ((1 << DF_TB) - 1)] = 15;    // a longer code
    }
    return 1;
}
static inline int df_sym(const DfTab *T, uint64_t v) {   // symbol << 4 | length, or 0
    int e = T->t[v & ((1 << DF_TB) - 1)];
    if (e != 15) return e;
    uint32_t r = df_rev((uint32_t)v & 0x7fff, 15);
    for (int l = DF_TB + 1; l <= 15; l++) {
        int c = (int)(r >> (15 - l)) - T->first[l];
        if (c >= 0 && c < T->at[l + 1] - T->at[l]) return T->sym[T->at[l] + c] << 4 | l;
    }
    return 0;
}

// Reads the code lengths of a dynamic block from bit b, after its type. Returns the bit after them, or -1.
static int64_t df_lengths(const uint8_t *in, int64_t n, int64_t b, uint8_t *len, int *nl, int *nd) {
    uint64_t v = df_peek(in, n, b);
    int hl = (int)(v & 31) + 257, hd = (int)(v >> 5 & 31) + 1, hc = (int)(v >> 10 & 15) + 4;
    if (hl > 286 || hd > 30) return -1;
    uint8_t cl[19] = {0};
    b += 14;
    v = df_peek(in, n, b) & ((1ull << (3 * hc)) - 1);
    if (DF_KRAFT[v & 4095] + DF_KRAFT[v >> 12 & 4095] + DF_KRAFT[v >> 24 & 4095] + DF_KRAFT[v >> 36 & 4095] + DF_KRAFT[v >> 48] != 128) return -1;
    for (int i = 0; i < hc; i++) cl[DF_ORDER[i]] = (uint8_t)(v >> (3 * i) & 7);
    b += 3 * hc;
    uint8_t T[128];                      // symbol << 3 | length
    int cnt[8] = {0}, next[8], code = 0, i = 0;
    for (int k = 0; k < 19; k++) cnt[cl[k]]++;
    cnt[0] = 0;
    for (int l = 1; l < 8; l++) { code = (code + cnt[l - 1]) << 1; next[l] = code; }
    // the codes of one length after another, each time doubling what is there
    uint8_t rev[19];
    uint32_t of[8] = {0};
    for (int k = 0; k < 19; k++) if (cl[k]) { rev[k] = (uint8_t)df_rev((uint32_t)next[cl[k]]++, cl[k]); of[cl[k]] |= 1u << k; }
    memset(T, 0, sizeof T);
    for (int l = 1; l < 8; l++) {
        for (uint32_t m = of[l]; m; m &= m - 1) { const int k = __builtin_ctz(m); T[rev[k]] = (uint8_t)(k << 3 | l); }
        if (l < 7) memcpy(T + (1 << l), T, (size_t)1 << l);
    }
    int32_t room = 1 << 15;                          // the share of the code space that is left: data that is no stream soon asks for more
    while (i < hl + hd) {
        v = df_peek(in, n, b);
        int e = T[v & 127], l = e & 7, s = e >> 3;
        b += l; v >>= l;
        if (s < 16) {
            if (s && i < hl && (room -= 1 << (15 - s)) < 0) return -1;
            len[i++] = (uint8_t)s;
            continue;
        }
        int rep, x = 0;
        if (s == 16) { if (!i) return -1; x = len[i - 1]; rep = 3 + (int)(v & 3); b += 2; }
        else if (s == 17) { rep = 3 + (int)(v & 7); b += 3; }
        else { rep = 11 + (int)(v & 127); b += 7; }
        if (i + rep > hl + hd) return -1;
        if (x && i + rep <= hl && (room -= rep << (15 - x)) < 0) return -1;
        while (rep--) len[i++] = (uint8_t)x;
    }
    if (b > 8 * n || len[256] == 0) return -1;
    *nl = hl; *nd = hd;
    return b;
}
static void df_fixed(uint8_t *len) {
    for (int i = 0; i < 288; i++) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
    for (int i = 288; i < 320; i++) len[i] = 5;
}

static DfTab DF_FIXED[2];
static void df_init(void) {
    uint8_t len[320];
    df_tables();
    df_fixed(len);
    df_table(len, 288, &DF_FIXED[0]);
    df_table(len + 288, 32, &DF_FIXED[1]);
}

static void df_free(DfStream *s) { free(s->text); free(s->tok); free(s->blk); memset(s, 0, sizeof *s); }

// Unpacks the stream at in[0], up to `most` bytes of text. Returns 1 if there is one, whole or up to
// where the input ends.
static int df_unpack(const uint8_t *in, int64_t n, DfStream *s, int64_t most) {
    DfTab TL, TD;
    const DfTab *L, *D;
    int64_t b = 0;
    s->n = s->nt = 0; s->nb = 0; s->whole = s->open = 0; s->bits = 0;
    for (;;) {
        if (b + 3 > 8 * n) return s->nb > 0;
        uint64_t v = df_peek(in, n, b);
        if (s->nb == s->bcap) { s->bcap = s->bcap * 2 + 16; s->blk = realloc(s->blk, s->bcap * sizeof *s->blk); }
        DfBlk *k = &s->blk[s->nb];
        k->bit = b; k->tok = s->nt; k->n = 0; k->type = (uint8_t)(v >> 1 & 3); k->last = (uint8_t)(v & 1); k->nl = 288; k->nd = 32;
        b += 3;
        if (k->type == 3) return 0;
        if (k->type == 0) {
            if (v >> 3 & ((1u << (-b & 7)) - 1)) return 0;      // the spare bits are 0 in every packer
            b = (b + 7) & ~7ll;
            v = df_peek(in, n, b);
            int64_t len = v & 0xffff;
            if (b + 32 > 8 * n) return s->nb > 0;
            if ((v & 0xffff) != (~v >> 16 & 0xffff)) return 0;
            b += 32;
            if ((b >> 3) + len > n) return s->nb > 0;
            if (s->n + len > s->cap) { s->cap = (s->n + len) * 2 + 65536; s->text = got(realloc(s->text, s->cap + 32)); }
            if (len) memcpy(s->text + s->n, in + (b >> 3), len);
            s->n += len; b += 8 * len;
            k->body = b; k->n = (int32_t)len; k->end = s->n;
            s->nb++; s->bits = b;
            if (k->last) { s->whole = 1; return 1; }
            continue;
        }
        if (k->type == 2) {
            int nl, nd;
            b = df_lengths(in, n, b, k->len, &nl, &nd);
            if (b < 0) return s->nb > 0 && k->bit + 2300 > 8 * n;
            k->nl = (int16_t)nl; k->nd = (int16_t)nd;
            if (!df_table(k->len, k->nl, &TL) || !df_table(k->len + k->nl, k->nd, &TD)) return 0;
            L = &TL; D = &TD;
        } else { L = &DF_FIXED[0]; D = &DF_FIXED[1]; }
        k->body = b;
        s->nb++;
        for (;;) {
            if (s->n + 258 > s->cap) { s->cap = s->cap * 2 + 65536; s->text = got(realloc(s->text, s->cap + 32)); }
            if (s->nt == s->tcap) { s->tcap = s->tcap * 2 + 32768; s->tok = got(realloc(s->tok, s->tcap * sizeof *s->tok)); }
            v = df_peek(in, n, b);
            int e = df_sym(L, v), l = e & 15, y = e >> 4;
            if (!l) return 0;
            if (b + l > 8 * n) goto cut;
            if (y < 256) { s->text[s->n++] = (uint8_t)y; s->tok[s->nt++] = (uint32_t)y; b += l; continue; }
            if (y == 256) { b += l; break; }
            if (y > 285) return 0;
            y -= 257;
            v >>= l;
            int ln = DF_LEN[y] + (int)(v & ((1 << DF_LENX[y]) - 1));
            if (y == 27 && ln == 258) return 0;  // a second way to write 258, which no packer uses
            l += DF_LENX[y]; v >>= DF_LENX[y];
            e = df_sym(D, v);
            if (!(e & 15) || e >> 4 > 29) return 0;
            y = e >> 4; v >>= e & 15; l += e & 15;
            int64_t d = DF_DIST[y] + (int64_t)(v & ((1 << DF_DISTX[y]) - 1));
            l += DF_DISTX[y];
            if (b + l > 8 * n) goto cut;
            if (d > s->n || s->n > most) return 0;
            uint8_t *t = s->text + s->n;
            for (int i = 0; i < ln; i++) t[i] = t[i - d];
            s->n += ln;
            s->tok[s->nt++] = (uint32_t)ln << 16 | (uint32_t)(d - 1);
            b += l;
        }
        k->n = (int32_t)(s->nt - k->tok); k->end = s->n;
        s->bits = b;
        if (k->last) { s->whole = 1; return 1; }
        continue;
    cut:
        k->n = (int32_t)(s->nt - k->tok); k->end = s->n;
        s->bits = b; s->open = 1;
        return 1;
    }
}

// ---------------------------------------------------------------- packing
// The code lengths that zlib gives n symbols of these counts, none over `most`: Huffman's, where the
// flatter tree goes first among equal counts. Returns the number of symbols up to the last one used.
static int df_huffman(const uint32_t *count, int n, int most, uint8_t *len) {
    int heap[2 * 288 + 2], hl = 0, hm = 2 * n + 1, top = -1, dad[2 * 288 + 2], node = n;
    uint32_t f[2 * 288 + 2];
    uint8_t dep[2 * 288 + 2] = {0};
    int L[2 * 288 + 2];
#define DF_LESS(a, b) (f[a] < f[b] || (f[a] == f[b] && dep[a] <= dep[b]))
#define DF_DOWN(k0) do { int k = (k0), v = heap[k], j = k << 1; \
        while (j <= hl) { if (j < hl && DF_LESS(heap[j + 1], heap[j])) j++; if (DF_LESS(v, heap[j])) break; heap[k] = heap[j]; k = j; j <<= 1; } \
        heap[k] = v; } while (0)
    for (int i = 0; i < n; i++) { f[i] = count[i]; L[i] = 0; if (count[i]) heap[++hl] = top = i; }
    while (hl < 2) { int k = top < 2 ? ++top : 0; heap[++hl] = k; f[k] = 1; }
    for (int i = hl / 2; i >= 1; i--) DF_DOWN(i);
    do {
        int a = heap[1];
        heap[1] = heap[hl--];
        DF_DOWN(1);
        int b = heap[1];
        heap[--hm] = a; heap[--hm] = b;
        f[node] = f[a] + f[b];
        dep[node] = (uint8_t)((dep[a] >= dep[b] ? dep[a] : dep[b]) + 1);
        dad[a] = dad[b] = node;
        heap[1] = node++;
        DF_DOWN(1);
    } while (hl >= 2);
    heap[--hm] = heap[1];
    int bl[17] = {0}, over = 0, h, end = 2 * n + 1;
    L[heap[hm]] = 0;
    for (h = hm + 1; h < end; h++) {
        int k = heap[h], b = L[dad[k]] + 1;
        if (b > most) { b = most; over++; }
        L[k] = b;
        if (k < n) bl[b]++;
    }
    if (over) {
        do {
            int b = most - 1;
            while (!bl[b]) b--;
            bl[b]--; bl[b + 1] += 2; bl[most]--;
            over -= 2;
        } while (over > 0);
        for (int b = most; b; b--) for (int k = bl[b]; k;) { int m = heap[--h]; if (m >= n) continue; L[m] = b; k--; }
    }
    for (int i = 0; i < n; i++) len[i] = (uint8_t)L[i];
    return top + 1;
#undef DF_LESS
#undef DF_DOWN
}

// The code lengths of n symbols as runs, as zlib and 7-Zip write them: symbol | extra bits << 8.
static int df_runs(const uint8_t *len, int n, uint16_t *op) {
    int prev = -1, next = len[0], count = 0, max = next ? 7 : 138, min = next ? 4 : 3, k = 0;
    for (int i = 0; i < n; i++) {
        int cur = next;
        next = i + 1 < n ? len[i + 1] : 255;
        if (++count < max && cur == next) continue;
        if (count < min) while (count--) op[k++] = (uint16_t)cur;
        else if (cur) {
            if (cur != prev) { op[k++] = (uint16_t)cur; count--; }
            op[k++] = (uint16_t)(16 | (count - 3) << 8);
        } else if (count <= 10) op[k++] = (uint16_t)(17 | (count - 3) << 8);
        else op[k++] = (uint16_t)(18 | (count - 11) << 8);
        count = 0; prev = cur;
        if (!next) max = 138, min = 3;
        else if (cur == next) max = 6, min = 3;
        else max = 7, min = 4;
    }
    return k;
}

typedef struct { uint8_t *out; uint64_t acc; int fill; int64_t o, most; } DfBits;   // `most`: the bytes that there is room for
static inline void df_put(DfBits *w, uint32_t v, int n) {   // up to 32 bits
    w->acc |= (uint64_t)v << w->fill;
    w->fill += n;
    if (w->fill >= 32) { must(w->o + 4 <= w->most); memcpy(w->out + w->o, &w->acc, 4); w->o += 4; w->acc >>= 32; w->fill -= 32; }
}
static void df_flush(DfBits *w) {       // up to a whole byte
    while (w->fill > 0) { must(w->o < w->most); w->out[w->o++] = (uint8_t)w->acc; w->acc >>= 8; w->fill -= 8; }
    w->fill = 0; w->acc = 0;
}
static void df_codes(const uint8_t *len, int n, uint16_t *code) {   // bits reversed, ready to send
    int cnt[16] = {0}, next[16], c = 0;
    for (int i = 0; i < n; i++) cnt[len[i]]++;
    cnt[0] = 0;
    for (int l = 1; l <= 15; l++) { c = (c + cnt[l - 1]) << 1; next[l] = c; }
    for (int i = 0; i < n; i++) code[i] = len[i] ? (uint16_t)df_rev((uint32_t)next[len[i]]++, len[i]) : 0;
}
static void df_send(DfBits *w, const DfBlk *k, const uint32_t *tok, int64_t n, int end) {
    uint16_t cl[288], cd[32] = {0};        // a damaged stream may name a distance that has no code
    uint32_t lc[259], ll[259];           // code and bits of a length, extra bits included
    df_codes(k->len, k->nl, cl); df_codes(k->len + k->nl, k->nd, cd);
    for (int l = 3; l < 259; l++) {
        int s = DF_LSLOT[l], y = 257 + s, b = y < k->nl ? k->len[y] : 0;
        lc[l] = (y < k->nl ? cl[y] : 0) | (uint32_t)(l - DF_LEN[s]) << b; ll[l] = (uint32_t)(b + DF_LENX[s]);
    }
    for (int64_t i = 0; i < n; i++) {
        uint32_t t = tok[i];
        if (t < 65536) { df_put(w, cl[t], k->len[t]); continue; }
        int d = (int)(t & 0xffff), s = df_dslot(d);
        df_put(w, lc[t >> 16], (int)ll[t >> 16]);
        df_put(w, cd[s] | (uint32_t)(d + 1 - DF_DIST[s]) << k->len[k->nl + s], k->len[k->nl + s] + DF_DISTX[s]);
    }
    if (end) df_put(w, cl[256], k->len[256]);
}

// ---------------------------------------------------------------- predicting the next token
typedef struct { uint16_t good, lazy, nice, chain; } DfLevel;
static const DfLevel DF_LEVEL[10] = {   // of zlib; up to level 3 a match is taken as soon as it is found
    {0, 0, 0, 0}, {4, 4, 8, 4}, {4, 5, 16, 8}, {4, 6, 32, 32}, {4, 4, 16, 16}, {8, 16, 32, 32},
    {8, 16, 128, 128}, {8, 32, 128, 256}, {32, 128, 258, 1024}, {32, 258, 258, 4096}};
enum { DF_PLAIN, DF_LONGER, DF_RUNS, DF_HOWS };   // all matches; none of 5 bytes or less, as for pictures (levels 4 to 9); only runs of one byte
#define DF_WIN 32768
#define DF_FAR (DF_WIN - 262)           // zlib's farthest match
#define DF_MODES 14                     // 1 to 9: chains; 10 to 13: optimal, where matches over 32 to 258 end the search

// Where the strings of 3 to 8 bytes stood last: for each length a table of sets, the 8 strings seen
// last in each, newest first, with 16 bits of their hash.
#define DF_LV 6
#ifndef DF_SB
#define DF_SB 13                        // bits of a set's index
#endif
typedef struct { uint16_t tag[8], at[8]; } DfSet;
#define DF_LONG 4
typedef struct {                        // the matches at a place. 0 for a distance where there is none
    uint16_t d[8];                      // the distance of the nearest match of 3, 4, .. 8 bytes; two more to fill
    uint8_t slot[8];                    // and the slot of each, 31 for none
    uint32_t nl;                        // how many follow, for the lengths after 8
    struct { uint16_t l, d; } far[DF_LONG];   // up to length l the nearest one is at distance d
} __attribute__((aligned(16))) DfNear;

#ifndef DF_DEEP                       // from this of zlib's levels on, matches are found by chains of longer strings
#define DF_DEEP 4
#endif
#ifndef DF_TAIL
#define DF_TAIL 8
#endif
typedef struct { int32_t at; uint32_t nth; } DfHead;       // where a hash of 3 bytes was seen last, and how often so far
typedef struct { uint16_t back[3], nth; } DfLink;         // how far back the same 8, 5 and 4 bytes stood, 0 for too far; the place's number in zlib's chain
enum { DF_MARK = 128, DF_MARKS = 20000 / DF_MARK + 1 };
struct DfPiece;
typedef struct DfPred {
    const uint8_t *t; int64_t n;
    int64_t base;              // what is added to the places in the tables, so that those of the stream before are too far back to be seen
    int64_t p, ins;            // the next token's place; where the next string is entered
    int mode;
    int how;                   // the strategy that zlib was asked for, which holds for the streams started after it is set
    DfHead head[32768]; int32_t prev[DF_WIN];
    int32_t head_of[3][32768]; DfLink link_of[DF_WIN];
    int pl, pd;                // the match at p, if it is known already: its length and distance less 1; -1 if not
    // optimal parse
    DfSet *sets; uint16_t *link;   // where strings stood last; how far back the same 8 bytes stood, for each place
    DfNear *near_, *own; int32_t *best; uint32_t *pick;   // of the block: matches, and the room for them; least cost from here to its end, first token
    int64_t from, cap, swept;  // where the block starts; how many places these hold; where the last sweep was
    int32_t lp[256], np[259], dp[30];
    uint8_t dc[DF_WIN + 1];    // the price of each distance; that of 0 is more than any
    int64_t work;
    // for choosing the habit
    int marked, usual, usual_of;   // the best trial so far has its marks; what share of the tokens, of 1024, the habit chosen last got wrong; which one that was
    int32_t mark[DF_MARKS], now[DF_MARKS];   // how many tokens the best trial had wrong after 128, 256, and so on; and this one
    // what other threads foretell, see df_go_ahead() and df_wave()
    int side;                  // so many threads may look ahead. 0 or 1: none
    int most, pieces, turn, had, missed, waves;      // for how many there is room; of the last look ahead: its pieces, and the one that p is in; how many tokens it knew, and how many not; does this stream's table of matches come in waves?
    int64_t next, ready;       // the next step in that piece; how far they went
    struct DfPiece *piece;     // one for each thread
    DfNear *wide; int64_t low, high, room;     // the matches from `low` to `high`, and for how many places there is room
    int warm;                  // only the tables are of interest
} DfPred;
// Steps of a thread that looks ahead: at place `at` of its piece, with this match known already, the token is this one, and so much work it took.
typedef struct { int32_t at; uint32_t tok, work; int16_t pl; uint16_t pd; } DfStep;
typedef struct DfPiece { DfPred *by; DfStep *step; DfNear *none; int64_t from, count; } DfPiece;

static inline uint32_t df_hash(const uint8_t *t) { return ((uint32_t)t[0] << 10 ^ (uint32_t)t[1] << 5 ^ t[2]) & 32767; }
static inline int df_same(const uint8_t *a, const uint8_t *b, int max) {   // how many bytes are the same, up to max
    int l = 0;
    while (l + 8 <= max) {
        uint64_t x, y;
        memcpy(&x, a + l, 8); memcpy(&y, b + l, 8);
        if (x != y) return l + (__builtin_ctzll(x ^ y) >> 3);
        l += 8;
    }
    while (l < max && a[l] == b[l]) l++;
    return l;
}
static inline uint64_t df_eight(const uint8_t *t) { uint64_t x; memcpy(&x, t, 8); return x; }
static inline uint32_t df_hash_of(uint64_t x, int k) {     // of the first 8, 5 or 4 bytes
    static const uint8_t cut[3] = {0, 24, 32};
    return (uint32_t)((x << cut[k]) * 0x9E3779B97F4A7C15u >> 49);
}
static inline void df_enter(DfPred *P, int64_t to) {   // every string before `to`
    if (to > P->n - 2) to = P->n - 2;
    const int deep = P->mode >= DF_DEEP;
    if (deep && P->ins < to - DF_WIN) P->ins = to - DF_WIN;            // from farther back nothing is taken. That happens after a look ahead
    for (; P->ins < to; P->ins++) {
        const int64_t i = P->ins;
        const int32_t at = (int32_t)(P->base + i);
        DfHead *const h = &P->head[df_hash(P->t + i)];
        P->prev[i & (DF_WIN - 1)] = h->at; h->at = at;
        if (!deep || i + 8 > P->n) continue;
        const uint64_t x = df_eight(P->t + i);
        DfLink l = {.nth = (uint16_t)++h->nth};
        for (int k = 0; k < 3; k++) {
            int32_t *const last = &P->head_of[k][df_hash_of(x, k)];
            const int32_t d = at - *last;
            l.back[k] = d < DF_WIN ? (uint16_t)d : 0; *last = at;
        }
        P->link_of[i & (DF_WIN - 1)] = l;
    }
}

// zlib's search at p: along the chain, for something longer than `best`.
static int df_along(DfPred *P, int64_t p, int best, int *dist) {
    const DfLevel v = DF_LEVEL[P->mode];
    const uint8_t *t = P->t, *s = t + p;
    if (p + 3 > P->n) return 2;
    df_enter(P, p);
    int64_t c = P->head[df_hash(s)].at - P->base;     // -1 or 0 for none, as zlib has it
    int max = P->n - p < 258 ? (int)(P->n - p) : 258, nice = v.nice < max ? v.nice : max, chain = v.chain, got = best;
    if (c <= 0 || p - c > DF_FAR) return best;
    if (best >= v.good) chain >>= 2;
    if (got >= max) return best;
    do {
        P->work++;
        if (t[c + got] == s[got] && t[c + got - 1] == s[got - 1] && t[c] == s[0]) {
            int l = df_same(t + c, s, max);
            if (l > got) { got = l; *dist = (int)(p - c - 1); if (l >= nice) break; }
        }
        c = P->prev[c & (DF_WIN - 1)] - P->base;
    } while (c > 0 && p - c < DF_FAR && --chain);
    return got;
}
// The same, without going along the chain. What zlib finds is the longest match among the first `chain` places of it, and of these the nearest, or the first one of `nice` bytes.
// So look where the same 8 bytes stood; if there is nothing, where the same 5 did, then the same 4, and only then for 3. Each place knows its number in zlib's chain, which
// tells whether zlib would have come that far..
static int df_deep(DfPred *P, int64_t p, int best, int *dist) {
    static const int least[3] = {8, 5, 4}, most[3] = {258, 7, 4};
    const DfLevel v = DF_LEVEL[P->mode];
    const uint8_t *t = P->t, *s = t + p;
    df_enter(P, p);
    const DfHead h = P->head[df_hash(s)];
    const int64_t first = h.at - P->base, low = p - DF_FAR;
    const int max = P->n - p < 258 ? (int)(P->n - p) : 258, nice = v.nice < max ? v.nice : max, chain = best >= v.good ? v.chain >> 2 : v.chain;
    if (first <= 0 || first < low || best >= max) return best;
    const uint64_t x = df_eight(s);
    int got = best;
    // Of 8 bytes and more. A better match than one of `got` bytes at c also has the 8 bytes that end with the next one, and all 8 in between: go on by those that stood farthest back.
    int64_t c = P->head_of[0][df_hash_of(x, 0)] - P->base;
    int by = 0, look = got >= 8;                       // the chain is that of the 8 bytes `by` further on
    while (c > 0 && (c > low || (c == low && c == first))) {
        const uint64_t y = df_eight(t + c) ^ x;
        P->work++;
        if (!(y & 0xffffff) && (uint16_t)(h.nth - P->link_of[c & (DF_WIN - 1)].nth) >= chain) break;       // else it is in another of zlib's chains, and only shares the hash of more bytes
        if (!y && t[c + got] == s[got]) {
            const int m = df_same(t + c, s, max);
            if (m > got) {
                got = m; *dist = (int)(p - c - 1); look = 1;
                if (m >= nice) return m;
            }
        }
        if (look && !y) {
            look = 0;
            int far = P->link_of[(c + by) & (DF_WIN - 1)].back[0];
            const int same = df_same(t + c, s, got), last = same - 8 < P->ins - 1 - c ? same - 8 : (int)(P->ins - 1 - c);
            for (int i = 0; i <= last && far; i++) {
                const int d = P->link_of[(c + i) & (DF_WIN - 1)].back[0];
                if (!d || d > far) { far = d; by = i; }
            }
            if (!far) break;
            const int j = got - 7;
            if (c + j <= P->ins && p + got < P->n) {
                int64_t q = P->head_of[0][df_hash_of(df_eight(s + j), 0)] - P->base;
                for (int i = 0; i < DF_TAIL && q - j >= c; i++) { const int d = P->link_of[q & (DF_WIN - 1)].back[0]; q = d ? q - d : -1; }
                if (q - j < c - far) { c = q - j; by = j; continue; }
            }
            c -= far;
            continue;
        }
        const int d = P->link_of[(c + by) & (DF_WIN - 1)].back[0];
        if (!d) break;
        c -= d;
    }
    if (got > best) return got;
    for (int k = 1; k < 3; k++) {
        if (best >= most[k]) return best;
        c = P->head_of[k][df_hash_of(x, k)] - P->base;
        while (c > 0 && (c > low || (c == low && c == first))) {
            const DfLink l = P->link_of[c & (DF_WIN - 1)];
            const uint64_t y = df_eight(t + c) ^ x;
            P->work++;
            if (!(y & 0xffffff) && (uint16_t)(h.nth - l.nth) >= chain) break;
            const int m = __builtin_ctzll(y | 1ull << 63) >> 3;
            if (m > got && m >= least[k]) { got = m; *dist = (int)(p - c - 1); if (m >= most[k]) return m; }
            if (!l.back[k]) break;
            c -= l.back[k];
        }
        if (got > best) return got;
    }
    if (best >= 3) return best;
    c = first;
    for (int left = chain; left; left--) {
        P->work++;
        if (t[c] == s[0] && t[c + 1] == s[1] && t[c + 2] == s[2]) { *dist = (int)(p - c - 1); return 3; }
        c = P->prev[c & (DF_WIN - 1)] - P->base;
        if (c <= 0 || p - c >= DF_FAR) break;
    }
    return best;
}
static int df_longest(DfPred *P, int64_t p, int best, int *dist) {
#ifdef DF_CHECK
    if (P->mode >= DF_DEEP && p + 8 <= P->n) {
        int d1 = *dist, d2 = *dist, a = df_along(P, p, best, &d1), b = df_deep(P, p, best, &d2);
        if (a != b || d1 != d2) { fprintf(stderr, "level %d at %lld, best %d: %d %d, but %d %d\n", P->mode, (long long)p, best, a, d1, b, d2); abort(); }
    }
#endif
    return P->mode >= DF_DEEP && p + 8 <= P->n ? df_deep(P, p, best, dist) : df_along(P, p, best, dist);
}

static uint32_t df_chain_next(DfPred *P) {
    const DfLevel v = DF_LEVEL[P->mode];
    int64_t p = P->p;
    if (P->how == DF_RUNS) {
        const int l = p > 0 ? df_same(P->t + p, P->t + p - 1, P->n - p < 258 ? (int)(P->n - p) : 258) : 0;
        return l >= 3 ? (uint32_t)l << 16 : P->t[p];
    }
    int l = P->pl, d = P->pd;
    if (P->mode <= 3) {
        l = df_longest(P, p, 2, &d);
        return l >= 3 ? (uint32_t)l << 16 | (uint32_t)d : P->t[p];
    }
    if (l < 0) { l = df_longest(P, p, 2, &d); if ((l == 3 && d >= 4096) || (l <= 5 && P->how == DF_LONGER)) l = 2; }
    if (l < 3) { P->pl = -1; return P->t[p]; }
    int d2 = 0, l2 = l < v.lazy && p + 1 < P->n ? df_longest(P, p + 1, l, &d2) : l;
    if (l2 > l) { P->pl = l2; P->pd = d2; return P->t[p]; }   // the match after this byte is better
    P->pl = -1;
    return (uint32_t)l << 16 | (uint32_t)d;
}
static void df_chain_took(DfPred *P, uint32_t tok, int right) {
    int l = tok >> 16 ? (int)(tok >> 16) : 1;
    if (!right) P->pl = -1;
    if (P->how != DF_RUNS && P->mode <= 3 && l > 1) {         // the strings inside a long match are not entered
        df_enter(P, P->p + 1);
        if (l > DF_LEVEL[P->mode].lazy) P->ins = P->p + l;
    }
    P->p += l;
}

#if defined(__AVX2__) && !defined(__AVX512VBMI2__) && !defined(DC_PLAIN)
#define DF_HALF 1
#define DF_M(k) {(k) > -1 ? -1 : 0, (k) > -1 ? -1 : 1, (k) > 0 ? 0 : 2, (k) > 0 ? 1 : 3, (k) > 1 ? 2 : 4, (k) > 1 ? 3 : 5, (k) > 2 ? 4 : 6, (k) > 2 ? 5 : 7, \
    (k) > 3 ? 6 : 8, (k) > 3 ? 7 : 9, (k) > 4 ? 8 : 10, (k) > 4 ? 9 : 11, (k) > 5 ? 10 : 12, (k) > 5 ? 11 : 13, (k) > 6 ? 12 : 14, (k) > 6 ? 13 : 15}
static const int8_t DF_UP[8][16] __attribute__((aligned(16))) = {DF_M(0), DF_M(1), DF_M(2), DF_M(3), DF_M(4), DF_M(5), DF_M(6), DF_M(7)};    // moves numbers up to the k-th one place on, over it
#undef DF_M
#endif
#define DF_SWEEP 16384                  // after so many places, strings that are out of reach are taken out
static void df_sweep(DfPred *P, int64_t p) {
#ifdef DF_HALF
    for (int64_t i = 0; i < (int64_t)DF_LV << DF_SB; i++) {
        __m256i *const at = (__m256i *)&P->sets[i];
        const __m256i v = _mm256_load_si256(at), age = _mm256_sub_epi16(_mm256_set1_epi16((short)p), v), old = _mm256_cmpeq_epi16(_mm256_max_epu16(age, _mm256_set1_epi16((short)(DF_WIN + 1))), age);
        _mm256_store_si256(at, _mm256_andnot_si256(_mm256_permute2x128_si256(old, old, 0x11), v));
    }
#else
    typedef uint16_t v32h __attribute__((vector_size(64)));
    for (int64_t i = 0; i < (int64_t)DF_LV << DF_SB; i += 2) {
        v32h v, age;
        memcpy(&v, &P->sets[i], 64);
        age = (uint16_t)p - v;                          // of the places; the tags are kept or cleared by them
        const v32h by = {8, 9, 10, 11, 12, 13, 14, 15, 32, 33, 34, 35, 36, 37, 38, 39, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39};
        const v32h zero = {0};
        v32h old = (v32h)(age > DF_WIN);
        v &= ~__builtin_shuffle(old, zero, by);
        memcpy(&P->sets[i], &v, 64);
    }
#endif
}

// Finds the matches at every place up to `to`. Nothing here depends on a guess of the processor's
// until 8 bytes match.
static __attribute__((noinline)) void df_find(DfPred *P, int64_t to) {
    const uint8_t *t = P->t;
    const int64_t n = P->n;
    // the hashes of a few places at a time, so that their sets are on the way before they are needed
    enum { AHEAD = 32 };
    uint32_t set[AHEAD][8];
    uint16_t tags[AHEAD][8];
    while (P->ins < to) {
        const int64_t p0 = P->ins;
        if (p0 >= P->swept + DF_SWEEP) { P->swept = p0; df_sweep(P, p0); }
        const int m = to - p0 < AHEAD ? (int)(to - p0) : AHEAD;
        P->ins += m;
        for (int i = 0; i < m; i++) {
            uint64_t A = 0;
            memcpy(&A, t + p0 + i, p0 + i + 8 <= n ? 8 : n - p0 - i);
#ifdef __AVX512VBMI2__
            const __m512i h = _mm512_mullo_epi64(_mm512_sllv_epi64(_mm512_set1_epi64((long long)A), _mm512_setr_epi64(40, 32, 24, 16, 8, 0, 0, 0)), _mm512_set1_epi64((long long)0x9E3779B97F4A7C15ull));
            const __m512i base = _mm512_setr_epi64(0, 1 << DF_SB, 2 << DF_SB, 3 << DF_SB, 4 << DF_SB, 5 << DF_SB, 0, 0);
            _mm256_storeu_si256((__m256i *)set[i], _mm512_cvtepi64_epi32(_mm512_add_epi64(_mm512_srli_epi64(h, 64 - DF_SB), base)));
            _mm_storeu_si128((__m128i *)tags[i], _mm_max_epu16(_mm512_cvtepi64_epi16(_mm512_srli_epi64(h, 32)), _mm_set1_epi16(1)));
#else
            for (int j = 0; j < DF_LV; j++) {
                uint64_t h = (A << (40 - 8 * j)) * 0x9E3779B97F4A7C15ull;
                set[i][j] = (uint32_t)(h >> (64 - DF_SB)) + ((uint32_t)j << DF_SB);
                const uint16_t tag = (uint16_t)(h >> 32);
                tags[i][j] = tag ? tag : 1;              // 0 is for none
            }
#endif
#pragma GCC unroll 8
            for (int j = 0; j < DF_LV; j++) __builtin_prefetch(&P->sets[set[i][j]], 1);
        }
        for (int i = 0; i < m; i++) {
            const int64_t p = p0 + i;
            DfNear *r = &P->near_[p - P->from];
            DfSet *const S = P->sets;
            const uint32_t *at = set[i];
#ifdef __AVX512VBMI2__
            // Two sets in each register: the tags of one, its places, the tags of the other, its places. What
            // comes before the string that is found moves up by one, over its old place, and the string goes
            // in front. Without a find the last one drops out.
#define DF_PAIR(k) _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((__m256i *)&S[at[2 * (k)]])), _mm256_load_si256((__m256i *)&S[at[2 * (k) + 1]]), 1)
#define DF_BACK(k, v) (_mm256_store_si256((__m256i *)&S[at[2 * (k)]], _mm512_castsi512_si256(v)), _mm256_store_si256((__m256i *)&S[at[2 * (k) + 1]], _mm512_extracti64x4_epi64(v, 1)))
            const __m512i here = _mm512_set1_epi16((short)p), tg = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)tags[i]));
            const __m512i a = DF_PAIR(0), b = DF_PAIR(1), c = DF_PAIR(2);
#define DF_TAG(j) _mm512_mask_shuffle_epi8(here, 0x0000ffff0000ffffull, tg, _mm512_setr_epi64(0x0100010001000100ll + (j) * 0x0202020202020202ll, 0x0100010001000100ll + (j) * 0x0202020202020202ll, 0, 0, \
                0x0302030203020302ll + (j) * 0x0202020202020202ll, 0x0302030203020302ll + (j) * 0x0202020202020202ll, 0, 0))
            const __m512i na = DF_TAG(0), nb = DF_TAG(2), nc = DF_TAG(4);
            const uint64_t low = 0x0001000100010001ull, end = low << 7;
            const uint64_t h = (_mm512_cmpeq_epi16_mask(a, na) & 0x00ff00ffu) | (uint64_t)(_mm512_cmpeq_epi16_mask(b, nb) & 0x00ff00ffu) << 32, h2 = _mm512_cmpeq_epi16_mask(c, nc) & 0x00ff00ffu;
            const uint64_t g = h | end, g2 = h2 | end, one = g & ~(g - low), one2 = g2 & ~(g2 - low);    // the find, or the last
            const uint64_t mv = (g ^ (g - low)) * 0x101, mv2 = (g2 ^ (g2 - low)) * 0x101;               // up to there
            DF_BACK(0, _mm512_mask_blend_epi16((__mmask32)mv, a, _mm512_alignr_epi8(a, na, 14)));
            DF_BACK(1, _mm512_mask_blend_epi16((__mmask32)(mv >> 32), b, _mm512_alignr_epi8(b, nb, 14)));
            DF_BACK(2, _mm512_mask_blend_epi16((__mmask32)mv2, c, _mm512_alignr_epi8(c, nc, 14)));
            // the distances, 0 where nothing was found
            const uint64_t f = (one & h) << 8, f2 = (one2 & h2) << 8;
#define DF_DISTS(v, find, last) _mm512_castsi512_si128(_mm512_maskz_compress_epi16((__mmask32)(last), _mm512_maskz_sub_epi16((__mmask32)(find), here, v)))
            __m128i d6 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(DF_DISTS(a, f, one << 8), DF_DISTS(b, f >> 32, one >> 24)), DF_DISTS(c, f2, one2 << 8));
            d6 = _mm_and_si128(d6, _mm_setr_epi16(-1, -1, -1, -1, -1, -1, 0, 0));
            _mm_store_si128((__m128i *)r->d, _mm_maskz_mov_epi16(_mm_cmple_epu16_mask(d6, _mm_set1_epi16((short)DF_WIN)), d6));
#undef DF_PAIR
#undef DF_BACK
#undef DF_TAG
#undef DF_DISTS
#elif defined DF_HALF
            const __m128i here = _mm_cvtsi32_si128((int)(p & 65535));
#pragma GCC unroll 6
            for (int j = 0; j < DF_LV; j++) {
                __m256i *const e = (__m256i *)&S[at[j]];
                const __m256i v = _mm256_load_si256(e);
                const __m128i tag = _mm_cvtsi32_si128(tags[i][j]);
                const uint32_t is = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi16(_mm256_castsi256_si128(v), _mm_broadcastw_epi16(tag)));
                const int k = __builtin_ctz(is | 0x4000) >> 1;          // the find, or the last
                const uint32_t d = is ? (uint16_t)((uint32_t)p - S[at[j]].at[k]) : 0;
                r->d[j] = d <= DF_WIN ? (uint16_t)d : 0;
                _mm256_store_si256(e, _mm256_or_si256(_mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)DF_UP[k]))), _mm256_set_m128i(here, tag)));
            }
            r->d[6] = r->d[7] = 0;
#else
            for (int j = 0; j < DF_LV; j++) {
                DfSet *e = &S[at[j]];
                int k = 0;
                while (k < 7 && e->tag[k] != tags[i][j]) k++;
                uint32_t d = e->tag[k] == tags[i][j] ? (uint16_t)((uint32_t)p - e->at[k]) : 0;
                r->d[j] = d <= DF_WIN ? (uint16_t)d : 0;
                for (; k > 0; k--) { e->tag[k] = e->tag[k - 1]; e->at[k] = e->at[k - 1]; }
                e->tag[0] = tags[i][j]; e->at[0] = (uint16_t)p;
            }
            r->d[6] = r->d[7] = 0;
#endif
            if (__builtin_expect(p + 8 > n, 0)) for (int j = 0; j < DF_LV; j++) if (p + 3 + j > n) r->d[j] = 0;
#ifdef __AVX512VBMI2__
            {   // the slot of x >= 2 is in the first bits of x as a float: its exponent and the bit after the leading one
                const __m256i x = _mm256_cvtepu16_epi32(_mm_sub_epi16(_mm_load_si128((const __m128i *)r->d), _mm_set1_epi16(1)));
                const __m256i e = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(x)), 22), _mm256_set1_epi32(254));
                _mm_storel_epi64((__m128i *)r->slot, _mm256_cvtepi32_epi8(_mm256_max_epi32(e, _mm256_min_epi32(x, _mm256_set1_epi32(1)))));
            }
#elif defined DF_HALF
            {
                const __m256i x = _mm256_cvtepu16_epi32(_mm_sub_epi16(_mm_loadu_si128((const __m128i *)r->d), _mm_set1_epi16(1)));
                const __m256i e = _mm256_max_epi32(_mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(x)), 22), _mm256_set1_epi32(254)), _mm256_min_epi32(x, _mm256_set1_epi32(1)));
                const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1));
                _mm_storel_epi64((__m128i *)r->slot, _mm_packus_epi16(w, w));
            }
#else
            for (int j = 0; j < 8; j++) r->slot[j] = r->d[j] ? (uint8_t)df_dslot(r->d[j] - 1) : 31;
#endif
            uint32_t d = r->d[DF_LV - 1];
            P->link[p & 65535] = (uint16_t)d;
            r->nl = 0;
            if (d && !P->warm) {                           // from one place with these 8 bytes to the one before
                const int max = n - p < 258 ? (int)(n - p) : 258;
                int got = 8, k = 0;
                for (int tries = 0; ; ) {
                    if (got == max || t[p - d + got] != t[p + got]) goto next;
                    int l = df_same(t + p - d, t + p, max);
                    if (l > got) { got = l; r->far[k].l = (uint16_t)l; r->far[k].d = (uint16_t)d; if (++k == DF_LONG || l == max) break; }
                next:;
                    uint32_t step = P->link[(p - d) & 65535];
                    if (!step || (d += step) > DF_WIN || ++tries == 64) break;
                }
                r->nl = (uint32_t)k;
            }
        }
    }
}

static void df_start(DfPred *P, const uint8_t *t, int64_t n, int mode);
static void df_pieces(DfPred *P);
#ifndef DF_LOOK
#define DF_LOOK (1 << 17)               // other threads look ahead if so much of the text is left, or more
#endif
enum { DF_EACH = DF_LOOK > 1 << 17 ? DF_LOOK : 1 << 17, DF_PAST = 1024 };        // each of them so far at most, and so far into the piece of the next one
// The matches from `from` to `end`, for the optimal parse, and as many beyond as the threads find at once. What is found at a place depends only on the 32 KB before it.
static __attribute__((noinline)) void df_wave(DfPred *P, int64_t from, int64_t end) {
    while (P->high < end) {
        const int64_t keep = P->high > from ? P->high - from : 0, rest = P->n - P->high;
        int64_t each = (rest + P->side - 1) / P->side;
        each = each < DF_LOOK / 2 ? DF_LOOK / 2 : each > DF_EACH ? DF_EACH : each;
        const int64_t found = each * P->side < rest ? each * P->side : rest, pieces = (found + each - 1) / each;
        if (keep + found > P->room) {
            DfNear *const more = got(aligned_alloc(64, (size_t)((keep + found) * (int64_t)sizeof *more + 63) / 64 * 64));
            if (keep) memcpy(more, P->wide + (from - P->low), (size_t)keep * sizeof *more);
            free(P->wide); P->wide = more; P->room = keep + found;
        } else if (keep) memmove(P->wide, P->wide + (from - P->low), (size_t)keep * sizeof *P->wide);
        const int64_t start = P->high;
        P->low = start - keep;
        df_pieces(P);
        for (int k = 0; k < pieces; k++) {
            DfPiece *const a = &P->piece[k];
            if (!a->by) a->by = got(calloc(1, sizeof *a->by));
            if (!a->none) a->none = got(aligned_alloc(64, DF_WIN * sizeof *a->none));
            if (!a->by->sets) { a->by->sets = got(aligned_alloc(64, sizeof(DfSet) * DF_LV << DF_SB)); a->by->link = got(malloc(sizeof(uint16_t) * 65536)); }
        }
#pragma omp parallel for num_threads(P->side) schedule(dynamic, 1)
        for (int k = 0; k < pieces; k++) {
            DfPiece *const a = &P->piece[k];
            DfPred *const W = a->by;
            const int64_t s = start + k * each, e = s + each < start + found ? s + each : start + found;
            df_start(W, P->t, P->n, P->mode);
            W->near_ = a->none; W->from = W->ins = W->swept = s > DF_WIN ? s - DF_WIN : 0;
            W->warm = 1; df_find(W, s); W->warm = 0;
            W->near_ = P->wide + (s - P->low); W->from = s;
            df_find(W, e);
        }
        P->high = start + found;
    }
    P->near_ = P->wide + (from - P->low); P->from = from; P->ins = end;
}

// Takes up a block, whose code lengths are known, and whose text ends at `end`: from its end back to
// here, the token that starts the cheapest way to the end.
static __attribute__((noinline)) void df_block(DfPred *P, const DfBlk *k, int64_t end) {
    static const int FAST[4] = {32, 64, 128, 258};
    const int fast = FAST[P->mode - 10];
    // A token can reach beyond what was looked at last. Then the strings that it skipped are entered first.
    if (end < P->p) end = P->p;
    const int64_t from = P->ins < P->p ? P->ins : P->p, n = end - from;
    if (n + 300 > P->cap) {
        P->cap = n + n / 4 + 65536;
        free(P->own); free(P->best); free(P->pick);
        P->own = P->waves ? NULL : got(malloc(P->cap * sizeof *P->own)); P->best = got(malloc(P->cap * sizeof *P->best)); P->pick = got(malloc(P->cap * sizeof *P->pick));
    }
    if (P->waves) df_wave(P, from, end);
    else {
        if (!P->own) P->own = got(malloc(P->cap * sizeof *P->own));      // the stream before had waves
        P->near_ = P->own; P->from = from;
        df_find(P, end);
    }
    int32_t lp[256], np[259], dp[30];
    for (int i = 0; i < 256; i++) lp[i] = k->len[i] ? k->len[i] : 12;
    for (int l = 3; l < 259; l++) { int y = 257 + DF_LSLOT[l], v = y < k->nl ? k->len[y] : 0; np[l] = (v ? v : 12) + DF_LENX[DF_LSLOT[l]]; }
    for (int i = 0; i < 30; i++) { int v = i < k->nd ? k->len[k->nl + i] : 0; dp[i] = (v ? v : 12) + DF_DISTX[i]; memset(P->dc + DF_DIST[i], dp[i], (i < 29 ? DF_DIST[i + 1] : DF_WIN + 1) - DF_DIST[i]); }
    int32_t *best = P->best;
    uint32_t *pick = P->pick;
    const uint8_t *t = P->t + from, *dc = P->dc;
    P->dc[0] = 255;
    best[n] = 0;
    for (int64_t i = n + 1; i < n + 260; i++) best[i] = 1 << 28;
#ifdef __AVX512VBMI2__
    __m256i ahead = _mm256_set1_epi32(1 << 28);        // the costs from 3 to 10 places on
    const __m256i lens = _mm256_setr_epi32(np[3], np[4], np[5], np[6], np[7], np[8], 0, 0);
    uint8_t ds[32];
    for (int i = 0; i < 32; i++) ds[i] = i < 30 ? (uint8_t)dp[i] : 255;
    const __m256i dists = _mm256_loadu_si256((const __m256i *)ds);
#endif
    for (int64_t p = n - 1; p >= 0; p--) {
        const DfNear *r = &P->near_[p];
        // the cheapest of the matches of 3 to 8 bytes, and of these the shortest and the longest
        const int32_t lit = best[p + 1] + lp[t[p]];
        int32_t m;
        uint32_t same;
#ifdef __AVX512VBMI2__
        ahead = _mm256_alignr_epi32(ahead, _mm256_set1_epi32(best[p + 3]), 7);
        // the last two are none, and must never win, not even where every way to the end is cut off
        const __m256i v = _mm256_mask_add_epi32(_mm256_set1_epi32(INT32_MAX), 0x3f, _mm256_add_epi32(ahead, lens), _mm256_cvtepu8_epi32(_mm256_castsi256_si128(_mm256_permutexvar_epi8(_mm256_castsi128_si256(_mm_loadl_epi64((const __m128i *)r->slot)), dists))));
        __m128i u = _mm_min_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        u = _mm_min_epi32(u, _mm_unpackhi_epi64(u, u));
        u = _mm_min_epi32(u, _mm_shuffle_epi32(u, 1));
        m = _mm_cvtsi128_si32(u);
        same = _mm256_cmpeq_epi32_mask(v, _mm256_broadcastd_epi32(u));
#else
        int32_t v[6];
        m = 1 << 30; same = 0;
        for (int l = 3; l < 9; l++) { v[l - 3] = best[p + l] + np[l] + (r->d[l - 3] ? dc[r->d[l - 3]] : 255); if (v[l - 3] < m) m = v[l - 3]; }
        for (int l = 0; l < 6; l++) same |= (uint32_t)(v[l] == m) << l;
#endif
        int32_t b = m < lit ? m : lit;
        const int l1 = __builtin_ctz(same), l2 = 31 - __builtin_clz(same);
        const uint32_t w1 = (uint32_t)(l1 + 3) << 16 | (uint32_t)(r->d[l1] - 1), wn = (uint32_t)(l2 + 3) << 16 | (uint32_t)(r->d[l2] - 1);
        uint32_t w = lit <= m ? t[p] : w1, w2 = m <= lit ? wn : t[p];
        if (r->nl) {
            const int L = r->far[r->nl - 1].l;
            if (L > fast) {
                int d = r->far[r->nl - 1].d;
                w = w2 = (uint32_t)L << 16 | (uint32_t)(d - 1);
                b = p + L <= n ? best[p + L] + np[L] + dc[d] : 1 << 28;
            } else {
                for (int l = 9, j = 0; j < r->nl; j++) for (; l <= r->far[j].l; l++) {
                    int32_t v = best[p + l] + np[l] + dc[r->far[j].d];
                    if (v > b) continue;
                    w2 = (uint32_t)l << 16 | (uint32_t)(r->far[j].d - 1);
                    if (v < b) { w = w2; b = v; }
                }
                P->work += L;
            }
        }
        if (w != w2) {
            // Two ways that cost the same. A packer that works forward keeps, at each place, the first
            // token that got there at the least cost, so where the two ways meet, the one that comes
            // from farther back wins. Long matches can lead beyond the block, where nothing is known.
#define DF_STEP(x) ((x) >> 16 ? (int64_t)((x) >> 16) : 1)
            int64_t a = p + DF_STEP(w), c = p + DF_STEP(w2), pa = p, pc = p;
            while (a != c && (a < c ? a : c) < n) { if (a < c) { pa = a; a += DF_STEP(pick[a]); } else { pc = c; c += DF_STEP(pick[c]); } }
            if (pc < pa) w = w2;
        }
        best[p] = b; pick[p] = w;
    }
}

static void df_start(DfPred *P, const uint8_t *t, int64_t n, int mode) {
    P->ready = 0; P->pieces = P->had = P->missed = 0; P->low = P->high = 0;
    P->waves = mode >= 10 && P->side > 1 && n >= DF_LOOK;
    P->base += P->n + DF_WIN + 1;
    if (P->base + n >= INT32_MAX) { memset(P->head, 0, sizeof P->head); memset(P->head_of, 0, sizeof P->head_of); P->base = DF_WIN + 1; }
    P->t = t; P->n = n; P->p = P->ins = 0; P->mode = mode; P->pl = -1; P->work = 0;
    if (mode >= 10 && !P->waves) {
        if (!P->sets) { P->sets = aligned_alloc(64, sizeof(DfSet) * DF_LV << DF_SB); P->link = malloc(sizeof(uint16_t) * 65536); }
        memset(P->sets, 0, sizeof(DfSet) * DF_LV << DF_SB);
        P->swept = 0;
        memset(P->link, 0, sizeof(uint16_t) * 65536);
    }
}
static void df_done(DfPred *P) {
    for (int k = 0; P->piece && k < P->most; k++) { if (P->piece[k].by) df_done(P->piece[k].by); free(P->piece[k].step); free(P->piece[k].none); }
    free(P->piece); free(P->wide); free(P->sets); free(P->link); free(P->own); free(P->best); free(P->pick); free(P);
}
static void df_pieces(DfPred *P) {
    if (P->piece && P->most >= P->side) return;
    P->piece = got(realloc(P->piece, (size_t)P->side * sizeof *P->piece));
    memset(P->piece + P->most, 0, (size_t)(P->side - P->most) * sizeof *P->piece);
    P->most = P->side;
}
// The next token depends on the text, the place, and whether a match is known there already, if every string before is entered: from level 4 of zlib's on. So a stream's tokens can be
// foretold from any place on, if the 32 KB before it are entered first. It isn't known what stood there, but after a few tokens such a walk nearly always is on the way that a walk
// from the start would take. That is what other threads do here. Where the stream then has another token, or none was foretold with what is known here, the search is made as usual.
static void df_walk(DfPiece *a, const DfPred *P, int64_t to, int first) {
    DfPred *const W = a->by;
    W->how = P->how;
    df_start(W, P->t, P->n, P->mode);
    W->p = a->from;
    if (first) { W->pl = P->pl; W->pd = P->pd; }
    int64_t m = 0;
    for (; W->p < to; m++) {
        const int64_t was = W->work;
        DfStep *const s = &a->step[m];
        s->at = (int32_t)(W->p - a->from); s->pl = (int16_t)W->pl; s->pd = (uint16_t)W->pd;
        s->tok = df_chain_next(W);
        s->work = (uint32_t)(W->work - was);
        df_chain_took(W, s->tok, 1);
    }
    a->step[m] = (DfStep){INT32_MAX, 0, 0, (int16_t)W->pl, (uint16_t)W->pd};
    a->count = m;
}
static __attribute__((noinline)) void df_go_ahead(DfPred *P) {
    const int64_t rest = P->n - P->p;
    int64_t each = (rest + P->side - 1) / P->side;
    each = each < DF_LOOK / 2 ? DF_LOOK / 2 : each > DF_EACH ? DF_EACH : each;
    df_pieces(P);
    P->pieces = (int)((rest + each - 1) / each < P->side ? (rest + each - 1) / each : P->side);
    P->turn = 0; P->next = 0; P->had = P->missed = 0;
    P->ready = P->pieces * each < rest ? P->p + P->pieces * each : P->n;
    for (int k = 0; k < P->pieces; k++) {
        DfPiece *const a = &P->piece[k];
        if (!a->by) a->by = got(calloc(1, sizeof *a->by));
        if (!a->step) a->step = got(malloc((DF_EACH + DF_PAST + 2) * sizeof *a->step));
        a->from = P->p + k * each;
    }
#pragma omp parallel for num_threads(P->side) schedule(dynamic, 1)
    for (int k = 0; k < P->pieces; k++) {
        const int64_t to = P->piece[k].from + each + DF_PAST;
        df_walk(&P->piece[k], P, to < P->n ? to : P->n, !k);
    }
}
// Is the token foretold? Then it is in tok, and P goes on as if it had searched itself.
static inline int df_foretold(DfPred *P, uint32_t *tok) {
    if (P->p >= P->ready) {
        if (P->n - P->p < DF_LOOK || P->missed * 4 > P->had + 1000) return 0;     // little is left, or most is something else
        df_go_ahead(P);
    }
    for (;;) {
        const DfPiece *const a = &P->piece[P->turn];
        const int64_t at = P->p - a->from;
        while (P->next < a->count && a->step[P->next].at < at) P->next++;
        const DfStep *const s = &a->step[P->next];
        if (P->next < a->count && s->at == at && s->pl == P->pl && (P->pl < 0 || s->pd == P->pd)) {
            *tok = s->tok; P->work += s->work; P->pl = s[1].pl; P->pd = s[1].pd;
            P->next++; P->had++;
            return 1;
        }
        if (P->turn + 1 == P->pieces || P->p < P->piece[P->turn + 1].from) { P->missed++; return 0; }
        P->turn++; P->next = 0;
    }
}
static inline uint32_t df_next(DfPred *P) {
    uint32_t tok;
    if (P->mode >= 10) return P->pick[P->p - P->from];
    if (P->side > 1 && P->mode >= DF_DEEP && P->how != DF_RUNS && df_foretold(P, &tok)) return tok;
    return df_chain_next(P);
}
static inline void df_took(DfPred *P, uint32_t tok, int right) {
    if (P->mode < 10) { df_chain_took(P, tok, right); return; }
    P->p += tok >> 16 ? tok >> 16 : 1;
}
static void df_skip(DfPred *P, int64_t n) {   // a stored block
    if (P->mode >= 10) { DfBlk k = {.nl = 288, .nd = 32}; df_fixed(k.len); df_block(P, &k, P->p + n); }
    P->p += n; P->pl = -1;
}
// The distance of the nearest match of length l at p, less 1, or -1.
static int df_near(DfPred *P, int l) {
    const uint8_t *t = P->t, *s = t + P->p;
    if (P->p + l > P->n) return -1;
    if (P->mode >= 10) {
        const DfNear *r = &P->near_[P->p - P->from];
        int d = l <= 8 ? r->d[l - 3] : 0;
        for (int j = 0; l > 8 && !d && j < r->nl; j++) if (l <= r->far[j].l) d = r->far[j].d;
        return d - 1;
    }
    df_enter(P, P->p);
    int64_t c = P->head[df_hash(s)].at - P->base;
    while (c >= 0 && P->p - c <= DF_WIN) {
        if (c < P->p && df_same(t + c, s, l) == l) return (int)(P->p - c - 1);   // the string at p itself may be entered already
        int64_t e = P->prev[c & (DF_WIN - 1)] - P->base;
        c = e < c ? e : -1;
    }
    return -1;
}

// ---------------------------------------------------------------- coding what was not predicted
typedef struct {
    uint16_t right[2][256], lit[2], near_[2], slot[2][32], ln[2][512];
    uint16_t num[11][64], flag[38], op[4][8], len[2][17][32], cl[32];
    uint8_t was[320];          // the code lengths of the block before
} DfPredictor;
static void df_predictor(DfPredictor *m) {
    uint16_t *p = (uint16_t *)m;
    for (size_t i = 0; i < offsetof(DfPredictor, was) / 2; i++) p[i] = 32768;
    for (int k = 0; k < 2; k++) for (int i = 0; i < 256; i++) m->right[k][i] = 60000;
    for (int i = 0; i < 320; i++) m->was[i] = i < 144 ? 8 : i < 288 ? 9 : 5;
}
static uint64_t df_num(DfPredictor *m, Coder *c, int ctx, uint64_t v) {   // a number: its bit length, then its bits
    int k = c->dec ? 0 : ilog2u(v), node = 1;
    for (int b = 5; b >= 0; b--) { if (node < 64) node = node << 1 | code_p(c, k >> b & 1, &m->num[ctx][node], 4); }
    k = node - 64;
    uint64_t r = k > 0;
    for (int b = k - 2; b >= 0; b--) r = r << 1 | (uint64_t)code(c, (int)(v >> b & 1), 2048);
    return r;
}
static inline int df_flag(DfPredictor *m, Coder *c, int ctx, int bit) { return code_p(c, bit, &m->flag[ctx], 4); }

// A token that was predicted as `e`.
static uint32_t df_code_token(DfPredictor *m, Coder *c, DfPred *P, uint32_t e, uint32_t tok, uint32_t *hist) {
    const int k = P->mode >= 10, el = e >= 65536;
    int right = code_p(c, tok == e, &m->right[k][(*hist & 63) << 1 | el], 5);
    *hist = *hist << 1 | (uint32_t)!right;
    int64_t left = P->n - P->p;
    if (right) {                         // where no way leads to the end of a block, what is foretold may be no token at all
        if (c->dec && el) must(e >> 16 <= 258 && (e & 0xffff) < DF_WIN && e >> 16 <= left);
        return e;
    }
    if (el) { if (code_p(c, tok < 65536, &m->lit[k], 4)) return P->t[P->p]; }   // a literal can only be the byte that is there
    int l = (int)(tok >> 16), node = 1;
    for (int b = 7; b >= 0; b--) node = node << 1 | code_p(c, (l - 3) >> b & 1, &m->ln[k][el * 256 + node], 4);
    l = node - 256 + 3;
    if (l > left) { must(!c->dec); l = (int)left; }
    int d = df_near(P, l), dd = (int)(tok & 0xffff);
    if (d >= 0 && code_p(c, dd == d, &m->near_[k], 4)) return (uint32_t)l << 16 | (uint32_t)d;
    int s = c->dec ? 0 : df_dslot(dd);
    node = 1;
    for (int b = 4; b >= 0; b--) node = node << 1 | code_p(c, s >> b & 1, &m->slot[k][node], 4);
    s = node - 32;
    if (s > 29) s = 29;
    int x = 0;
    for (int b = DF_DISTX[s] - 1; b >= 0; b--) x = x << 1 | code(c, (dd + 1 - DF_DIST[s]) >> b & 1, 2048);
    return (uint32_t)l << 16 | (uint32_t)(DF_DIST[s] - 1 + x);
}

// The code lengths of a block, in the context of the block before.
static void df_code_lengths(DfPredictor *m, Coder *c, DfBlk *k) {
    const uint64_t nl = df_num(m, c, 0, (uint64_t)(k->nl - 257)), nd = df_num(m, c, 1, (uint64_t)(k->nd - 1));
    k->nl = (int16_t)(257 + (nl < 29 ? nl : 29));      // more only in damaged data
    k->nd = (int16_t)(1 + (nd < 29 ? nd : 29));
    for (int i = 0; i < k->nl + k->nd; i++) {
        int d = i >= k->nl, was = m->was[d ? 288 + i - k->nl : i], node = 1;
        for (int b = 3; b >= 0; b--) node = node << 1 | code_p(c, k->len[i] >> b & 1, &m->len[d][was][node], 4);
        k->len[i] = (uint8_t)(node - 16);
    }
}
static void df_remember(DfPredictor *m, const DfBlk *k) {
    memset(m->was, 0, sizeof m->was);
    memcpy(m->was, k->len, k->nl); memcpy(m->was + 288, k->len + k->nl, k->nd);
}

// How the code lengths len[at..n) go on in the shortest way, as zlib and most others write them: a length, or a run of what came before (16) or of zeros (17, 18).
static uint16_t df_run_at(const uint8_t *len, int at, int n) {
    int r = 1;
    while (at + r < n && r < 138 && len[at + r] == len[at]) r++;
    if (len[at] == 0) return r >= 11 ? (uint16_t)(18 | (r - 11) << 8) : r >= 3 ? (uint16_t)(17 | (r - 3) << 8) : 0;
    return at > 0 && len[at - 1] == len[at] && r >= 3 ? (uint16_t)(16 | ((r < 6 ? r : 6) - 3) << 8) : len[at];
}
static inline int df_run_of(uint16_t op) { return (op & 255) < 16 ? 1 : (op >> 8) + ((op & 255) == 18 ? 11 : 3); }
// The runs of a header that isn't written as zlib would: whether they go on from the first code's lengths into the second's, as libdeflate has it, and then each one that isn't
// the longest. When coding, `op` holds them; when decoding, they are put there. Returns how many there are.
static int df_code_runs(DfPredictor *m, Coder *c, const DfBlk *k, uint16_t *op, int no) {
    const int n = k->nl + k->nd;
    int over = 0, left = 0;
    if (!c->dec) for (int i = 0, at = 0; i < no; at += df_run_of(op[i++])) if (at < k->nl && at + df_run_of(op[i]) > k->nl) over = 1;
    over = df_flag(m, c, 14, over);
    no = 0;
    for (int at = 0; at < n; no++) {
        const uint16_t e = df_run_at(k->len, at, over || at >= k->nl ? n : k->nl);
        uint16_t o = c->dec ? e : op[no];
        if (df_flag(m, c, 32 + left, o != e)) {
            int kind = (o & 255) < 16 ? 0 : (o & 255) - 15, node = 1;
            for (int b = 1; b >= 0; b--) node = node << 1 | code_p(c, kind >> b & 1, &m->op[(e & 255) < 16 ? 0 : (e & 255) - 15][node], 4);
            kind = node - 4;
            int more = o >> 8;
            const int bits = kind == 0 ? 0 : kind == 1 ? 2 : kind == 2 ? 3 : 7;
            int r = 0;
            for (int b = bits - 1; b >= 0; b--) r = r << 1 | code(c, more >> b & 1, 2048);
            o = kind ? (uint16_t)((15 + kind) | r << 8) : k->len[at];
            left = 1;
        } else left = 0;
        const int r = df_run_of(o);
        if (c->dec) {                         // it has to say what the lengths are
            must(r <= n - at && ((o & 255) != 16 || at > 0));
            for (int i = 0; i < r; i++) must(k->len[at + i] == ((o & 255) < 16 ? o : (o & 255) == 16 ? k->len[at - 1] : 0));
            op[no] = o;
        }
        at += r;
    }
    return no;
}

// The header of a dynamic block. When coding, it is read from the input at the block's bit; when
// decoding, it is written to w. Returns 0 if it can't be read (only when coding).
static int df_code_header(DfPredictor *m, Coder *c, const DfBlk *k, const uint8_t *in, int64_t n, DfBits *w) {
    uint16_t op[330];
    uint32_t cnt[19] = {0};
    uint8_t cl[19], got[19] = {0};
    int no = df_runs(k->len, k->nl, op), h = 0;
    no += df_runs(k->len + k->nl, k->nd, op + no);
    if (!c->dec) {
        int64_t b = k->bit + 13;
        uint64_t v = df_peek(in, n, b);
        h = (int)(v & 15) + 4;
        b += 4; v = df_peek(in, n, b);
        for (int i = 0; i < h; i++) got[DF_ORDER[i]] = (uint8_t)(v >> (3 * i) & 7);
        b += 3 * h;
        uint16_t code[19], is[330];
        df_codes(got, 19, code);
        int ni = 0, same = 1;
        for (int at = 0; at < k->nl + k->nd; ni++) {
            const uint32_t bits = (uint32_t)df_peek(in, n, b);
            int s = 0;
            while (s < 19 && (!got[s] || (bits & ((1u << got[s]) - 1)) != code[s])) s++;
            if (s == 19) return 0;
            const int x = s == 16 ? 2 : s == 17 ? 3 : s == 18 ? 7 : 0;
            is[ni] = (uint16_t)(s | (bits >> got[s] & ((1u << x) - 1)) << 8);
            b += got[s] + x;
            at += df_run_of(is[ni]);
            same &= ni < no && is[ni] == op[ni];
        }
        if (b != k->body) return 0;
        if (!df_flag(m, c, 13, same && ni == no)) df_code_runs(m, c, k, is, ni);
        memcpy(op, is, sizeof op);
        no = ni;
    } else if (!df_flag(m, c, 13, 0)) no = df_code_runs(m, c, k, op, 0);
    for (int i = 0; i < no; i++) cnt[op[i] & 255]++;
    df_huffman(cnt, 19, 7, cl);
    int hc = 19;
    while (hc > 4 && !cl[DF_ORDER[hc - 1]]) hc--;
    if (!c->dec) {
        int as = h == hc && !memcmp(got, cl, 19);
        df_flag(m, c, 8, as);
        if (!as) {
            for (int b2 = 3; b2 >= 0; b2--) code_p(c, (h - 4) >> b2 & 1, &m->flag[16 + b2], 4);
            for (int i = 0; i < h; i++) for (int b2 = 2, node = 1; b2 >= 0; b2--) node = node << 1 | code_p(c, got[DF_ORDER[i]] >> b2 & 1, &m->cl[node], 5);
        }
        return 1;
    }
    if (!df_flag(m, c, 8, 0)) {
        memset(cl, 0, 19);
        hc = 0;
        for (int b2 = 3; b2 >= 0; b2--) hc |= code_p(c, 0, &m->flag[16 + b2], 4) << b2;
        hc += 4;
        for (int i = 0; i < hc; i++) { int node = 1; for (int b2 = 2; b2 >= 0; b2--) node = node << 1 | code_p(c, 0, &m->cl[node], 5); cl[DF_ORDER[i]] = (uint8_t)(node - 8); }
    }
    df_put(w, (uint32_t)(k->nl - 257), 5); df_put(w, (uint32_t)(k->nd - 1), 5); df_put(w, (uint32_t)(hc - 4), 4);
    for (int i = 0; i < hc; i++) df_put(w, cl[DF_ORDER[i]], 3);
    uint16_t code[19];
    df_codes(cl, 19, code);
    for (int i = 0; i < no; i++) {
        int s = op[i] & 255, x = s == 16 ? 2 : s == 17 ? 3 : s == 18 ? 7 : 0;
        df_put(w, code[s] | (uint32_t)(op[i] >> 8) << cl[s], cl[s] + x);
    }
    return 1;
}

static void df_count(const uint32_t *tok, int64_t n, uint32_t *cl, uint32_t *cd) {
    memset(cl, 0, 286 * sizeof *cl); memset(cd, 0, 30 * sizeof *cd);
    for (int64_t i = 0; i < n; i++) { uint32_t t = tok[i]; if (t < 65536) cl[t]++; else { cl[257 + DF_LSLOT[t >> 16]]++; cd[df_dslot((int)(t & 0xffff))]++; } }
    cl[256] = 1;
}

// Codes a stream, whose text is known to both sides. When decoding, writes the stream to w.
// Returns 0 if the stream can't be coded (only when coding).
#ifndef DF_SPAN
#define DF_SPAN (1 << 18)               // a block's text is parsed so much at a time, since that takes 56 times as much memory
#endif
#define DF_FULL 16383                   // the tokens of a block of zlib's, unless it is the last
static int df_code_stream(DfPredictor *m, Coder *c, DfPred *P, DfStream *s, const uint8_t *in, int64_t n, DfBits *w) {
    const int opt = P->mode >= 10, dec = c->dec;
    uint32_t hist = 0;
    for (int b = 0;; b++) {
        must(!coder_over(c));
        DfBlk one = {.nl = 288, .nd = 32}, *k = dec ? &one : &s->blk[b];
        const int more = !dec && b + 1 < s->nb;
        int cut = !dec && !more && s->open, type = k->type;
        type = df_flag(m, c, 0, type >> 1) ? 2 : df_flag(m, c, 1, type & 1);
        k->type = (uint8_t)type;
        k->last = (uint8_t)df_flag(m, c, 2 + (P->p < P->n), k->last);
        if (type == 0) {
            int64_t len = (int64_t)df_num(m, c, 2, (uint64_t)k->n);
            if (dec) must(len >= 0 && len <= 65535);
            if (len > P->n - P->p) len = P->n - P->p;
            if (dec) {
                df_put(w, k->last, 3); df_flush(w);
                must(4 + len <= w->most - w->o);
                uint32_t h = (uint32_t)len | (~(uint32_t)len << 16);
                memcpy(w->out + w->o, &h, 4); memcpy(w->out + w->o + 4, P->t + P->p, len);
                w->o += 4 + len;
            }
            df_skip(P, len);
        } else {
            if (dec) df_put(w, k->last | (uint32_t)type << 1, 3);
            if (type == 1) df_fixed(k->len);
            else if (opt) { df_code_lengths(m, c, k); if (!df_code_header(m, c, k, in, n, w)) return 0; df_remember(m, k); }
            // the block ends after DF_FULL tokens or with the text, or else its size is sent
            int64_t most = INT64_MAX, i = 0, end = P->n;
            int whole = !dec && k->end == P->n;
            if (!opt && df_flag(m, c, 4, !dec && (k->n == DF_FULL || (whole && k->n < DF_FULL)))) most = DF_FULL;
            else if (!df_flag(m, c, 5, whole)) {
                most = (int64_t)df_num(m, c, 3, (uint64_t)(opt ? k->end - P->p : k->n));
                if (opt && most < end - P->p) end = P->p + most;
            }
            int64_t seen = opt ? P->p : INT64_MAX;       // how far the parse of least cost goes
            if (opt) most = INT64_MAX;
            uint32_t *tok = dec ? NULL : s->tok + k->tok;
            for (; i < most && P->p < end; i++) {
                if (!(i & 1023)) must(!coder_over(c));
                if (P->p >= seen) { seen = end - P->p < DF_SPAN ? end : P->p + DF_SPAN; df_block(P, k, seen); }
                uint32_t e = df_next(P), t = df_code_token(m, c, P, e, dec ? 0 : tok[i], &hist);
                df_took(P, t, t == e);
                if (dec) {
                    if (i >= s->tcap) { s->tcap = s->tcap * 2 + 32768; s->tok = got(realloc(s->tok, s->tcap * sizeof *s->tok)); }
                    s->tok[i] = t;
                } else if (P->work > ((opt ? seen : P->p) << 8) + (1 << 20)) return 0;   // too slow for what it is worth; the best parse is of a whole block at once
            }
            if (P->p >= P->n) cut = df_flag(m, c, 6, cut);
            if (type == 2 && !opt) {     // the code lengths follow from the tokens
                uint32_t cl[286], cd[30];
                DfBlk g = *k;
                uint8_t ld[30];
                df_count(dec ? s->tok : tok, i, cl, cd);
                g.nl = (int16_t)df_huffman(cl, 286, 15, g.len);
                g.nd = (int16_t)df_huffman(cd, 30, 15, ld);
                memcpy(g.len + g.nl, ld, g.nd);
                if (df_flag(m, c, 7, !dec && g.nl == k->nl && g.nd == k->nd && !memcmp(g.len, k->len, g.nl + g.nd))) {
                    k->nl = g.nl; k->nd = g.nd;
                    memcpy(k->len, g.len, g.nl + g.nd);
                } else df_code_lengths(m, c, k);
                if (!df_code_header(m, c, k, in, n, w)) return 0;
                df_remember(m, k);
            }
            if (dec) df_send(w, k, s->tok, i, !cut);
        }
        if (k->last || cut) break;
        if (P->p >= P->n && !df_flag(m, c, 9, more)) break;
    }
    // the rest of the last byte
    int spare = dec ? -w->fill & 7 : (int)(-s->bits & 7), v = dec ? 0 : (int)(df_peek(in, n, s->bits) & ((1u << spare) - 1));
    if (!spare) { if (dec) df_flush(w); return 1; }
    if (df_flag(m, c, 10, v != 0)) { int r = 0; for (int b = spare - 1; b >= 0; b--) r = r << 1 | code(c, v >> b & 1, 2048); v = r; }
    if (dec) { df_put(w, (uint32_t)v, spare); df_flush(w); }
    return 1;
}

// How many of the first tokens are those of the block that middle.h puts before a stream. They say nothing about its habit.
static inline int64_t df_made(const DfStream *s) {
    const int64_t n = s->nb > 1 && s->blk[0].type == 2 ? s->blk[0].n : 0;
    if (n < 1 << 15 || n > (1 << 15) + 7 || s->blk[0].end != n) return 0;
    const uint8_t *const t = s->text + n - (1 << 15);
    return t[0] == 0 && t[1] == 128 && t[2] == 1 && t[256] == 0 && t[257] == 129 && t[32766] == 127 && t[32767] == 255 ? n : 0;
}
// How many of the stream's first tokens this habit gets wrong, or more than `bound`: then it stops, and also where it falls clearly behind the best trial before.
static int df_trial(DfPred *P, DfStream *s, int mode, int most, int bound) {
    int wrong = 0, seen = 0;
    df_start(P, s->text, s->n, mode);
    for (int b = 0; b < s->nb && seen < most; b++) {
        DfBlk *k = &s->blk[b];
        if (k->type == 0 || (!b && df_made(s))) { df_skip(P, k->n); continue; }
        if (k->type == 1) df_fixed(k->len);
        for (int i = 0; i < k->n && seen < most && P->p < k->end;) {
            int64_t end = k->end;
            if (mode >= 10) {            // only as far as it is looked at, and on from there if its tokens are long. (In pieces of 8 KB it came to other tokens near their ends, and the choice was worse by 2% of a file)
                const int64_t e = P->p + 16 * (int64_t)(most - seen) + 512;
                if (e < end) end = e;
                df_block(P, k, end);
            }
            for (; i < k->n && seen < most && P->p < end; i++) {
                uint32_t e = df_next(P), t = s->tok[k->tok + i];
                if (e != t && ++wrong > bound) return wrong;
                df_took(P, t, e == t);
                if (!(++seen % DF_MARK)) {
                    const int at = seen / DF_MARK - 1, best = P->mark[at];
                    P->now[at] = wrong;
                    if (P->marked && wrong > best && (int64_t)(wrong - best - 12) * (wrong - best - 12) > 9 * (int64_t)(wrong + best) && wrong - best > 12) return bound + 1;
                }
            }
        }
    }
    if (wrong < bound || !P->marked) { memcpy(P->mark, P->now, sizeof P->mark); P->marked = 1; }
    return wrong;
}
// zlib's levels 4 to 9 differ only in how long they look, so the start of a stream may fit all of them nearly as well. For a long one it pays to find the right one, as it
// leaves nothing to note.
static int df_level(DfPred *P, DfStream *s, int mode) {
    if (mode < 4 || mode > 9 || P->how == DF_RUNS || s->nt < 8192) return mode;
    const int most = s->nt < 32 * 3000 ? 3000 : s->nt > 32 * 20000 ? 20000 : (int)(s->nt / 32);
    P->marked = 0;
    int best = df_trial(P, s, mode, most, most), found = mode;
    for (int t = 9; t >= 4 && best > 0; t--) if (t != mode) {
        const int w = df_trial(P, s, t, most, best);
        if (w < best) { best = w; found = t; }
    }
    return found;
}
// The habit that fits the stream best, starting from the last one, or -1 if none does. Leaves the strategy in P->how.
static int df_choose(DfPred *P, DfStream *s, int last) {
    static const uint8_t order[DF_MODES - 1] = {6, 10, 9, 1, 13, 5, 8, 7, 4, 3, 2, 11, 12};
    const int64_t from = df_made(s), have = s->nt - from;
    const uint32_t *const tok = s->tok + from;
    int most = have < 3000 ? (int)have : 3000, best = most * (have < 30000 ? 2 : 3) / 5, mode = -1, how = P->how;   // the start is the hardest part of a long one
    int matches = 0, brief = 0;
    P->marked = 0;
    for (int i = 0; i < most; i++) { matches += tok[i] >> 16 != 0; brief += tok[i] >> 16 && tok[i] >> 16 <= 5; }
    const int longer = brief * 16 < matches;             // hardly any of 5 bytes or less: then try zlib's setting for that first, else not at all
    const int was = P->how == DF_LONGER && !longer ? DF_PLAIN : P->how;
    if (longer && P->how != DF_LONGER) {
        static const uint8_t levels[6] = {6, 9, 4, 8, 7, 5};
        P->how = DF_LONGER;
        for (int i = 0; i < 6; i++) {
            const int w = df_trial(P, s, levels[i], most, best);
            if (w < best || (w == best && mode < 0)) { best = w; mode = levels[i]; how = DF_LONGER; }
            if (mode >= 0 && best * 100 <= most) { P->how = how; return df_level(P, s, mode); }
        }
    }
    int full = 0;
    for (int i = -1; i < 2 * DF_MODES; i++) {
        int t, h = DF_PLAIN;
        if (i < 0) { t = last; h = was; }
        else if (i < DF_MODES - 1) t = order[i];
        else if (i < 2 * DF_MODES - 2) { t = order[i - DF_MODES + 1]; h = DF_LONGER; if (t < 4 || t > 9 || !longer || was != DF_LONGER) continue; }
        else if (i == 2 * DF_MODES - 2) { t = 1; h = DF_RUNS; }
        else break;
        if (i >= 0 && t == last && h == was) continue;
        if (t > 10 && mode < 10) continue;   // a variant of a habit that does not fit
        P->how = h;
        int w = df_trial(P, s, t, most, best);
        if (w < best || (w == best && mode < 0)) { best = w; mode = t; how = h; }
        if (mode >= 0 && best * 100 <= most) break;
        // The streams of a file mostly come from the same program. If the habit was the best for the last one that was searched for in full and fits this one as well, it is taken.
        if (i < 0 && mode >= 0 && P->usual_of == (t | h << 8) + 1 && (int64_t)best * 1024 <= (int64_t)most * P->usual * 5 / 4 + 2048) { P->how = how; return mode; }
        full = i > 0;
    }
    if (full && mode >= 0 && most >= 500) { P->usual_of = (mode | how << 8) + 1; P->usual = (int)((int64_t)best * 1024 / most); }
    P->how = how;
    return df_level(P, s, mode);
}

// Whether a stream may start at byte i, for i + 20 < n: a proper header of a dynamic block, or, if
// `fixed`, anything that says it is a block of fixed codes.
static inline int df_likely(const uint8_t *in, int64_t n, int64_t i, int fixed) {
    const int a = in[i];
    if ((a & 6) == 2) return fixed;
    if ((a & 6) != 4 || a > 0xef || (in[i + 1] & 31) > 29) return 0;
    uint64_t v;
    memcpy(&v, in + i + 1, 8);
    const int hc = (int)(v >> 5 & 15) + 4;
    v = v >> 9 | (uint64_t)(in[i + 9] & 3) << 55;
    v &= (1ull << (3 * hc)) - 1;
    return DF_KRAFT[v & 4095] + DF_KRAFT[v >> 12 & 4095] + DF_KRAFT[v >> 24 & 4095] + DF_KRAFT[v >> 36 & 4095] + DF_KRAFT[v >> 48] == 128;
}

// The next place from i on, up to `end` <= n - 80, where df_likely says yes or that looks like the start
// of an LZW stream; or `end`. Eight places at once.
static int64_t df_scan(const uint8_t *in, int64_t i, int64_t end) {
#ifdef __AVX512VBMI__
    // the 8 bytes from 2 on after each place, where the lengths of the code's own code lie from bit 1
    uint8_t ix[64];
    for (int p = 0; p < 8; p++) for (int j = 0; j < 8; j++) ix[8 * p + j] = (uint8_t)(p + 2 + j);
    const __m512i idx = _mm512_loadu_si512(ix), seven = _mm512_set1_epi8(7);
    const __m512i s0 = _mm512_set1_epi64((long long)(1ull | 4ull << 8 | 7ull << 16 | 10ull << 24 | 13ull << 32 | 16ull << 40 | 19ull << 48 | 22ull << 56));
    const __m512i s1 = _mm512_add_epi8(s0, _mm512_set1_epi8(24)), s2 = _mm512_set1_epi64((long long)(49ull | 52ull << 8 | 55ull << 16 | 63ull << 24 | 63ull << 32 | 63ull << 40 | 63ull << 48 | 63ull << 56));
    const __m512i n0 = _mm512_set1_epi64(0x0706050403020100ll), n1 = _mm512_add_epi8(n0, _mm512_set1_epi8(8)), n2 = _mm512_set1_epi64((long long)0x7f7f7f7f7f121110ull);
    const __m512i take = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 64, 32, 16, 8, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0));   // of 128
    const __m128i six = _mm_set1_epi8(6), four = _mm_set1_epi8(4);
    for (; i < end; i += 8) {
        const __m512i all = _mm512_loadu_si512(in + i), x = _mm512_permutexvar_epi8(idx, all);
        const __m128i a = _mm512_castsi512_si128(all), b = _mm_bsrli_si128(a, 1), c = _mm_bsrli_si128(a, 2);
        // the type is 2, and there are not too many codes; or the look of LZW: 2 to 8, then the code for a fresh start
        uint32_t m = _mm_cmpeq_epi8_mask(_mm_and_si128(a, six), four) & _mm_cmplt_epu8_mask(a, _mm_set1_epi8((char)0xf0)) & _mm_cmplt_epu8_mask(_mm_and_si128(b, _mm_set1_epi8(31)), _mm_set1_epi8(30)) & 255;
        const __m128i start = _mm_shuffle_epi8(_mm_setr_epi8(0, 0, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0), a), mask = _mm_shuffle_epi8(_mm_setr_epi8(0, 0, 7, 15, 31, 63, 127, -1, -1, 0, 0, 0, 0, 0, 0, 0), a);
        uint32_t z = _mm_cmple_epu8_mask(a, _mm_set1_epi8(8)) & _mm_cmpge_epu8_mask(a, _mm_set1_epi8(2)) & _mm_cmpeq_epi8_mask(_mm_and_si128(c, mask), start) & 255;
        if (m) {
            const __m512i hc = _mm512_cvtepu8_epi64(_mm_add_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 5), _mm_set1_epi8(7)), _mm_slli_epi16(_mm_and_si128(c, _mm_set1_epi8(1)), 3)), four));
            const __m512i h = _mm512_shuffle_epi8(hc, _mm512_set_epi64(0x0808080808080808ll, 0, 0x0808080808080808ll, 0, 0x0808080808080808ll, 0, 0x0808080808080808ll, 0));
            __m512i sum = _mm512_sad_epu8(_mm512_maskz_shuffle_epi8(_mm512_cmplt_epu8_mask(n0, h), take, _mm512_and_si512(_mm512_multishift_epi64_epi8(s0, x), seven)), _mm512_setzero_si512());
            sum = _mm512_add_epi64(sum, _mm512_sad_epu8(_mm512_maskz_shuffle_epi8(_mm512_cmplt_epu8_mask(n1, h), take, _mm512_and_si512(_mm512_multishift_epi64_epi8(s1, x), seven)), _mm512_setzero_si512()));
            sum = _mm512_add_epi64(sum, _mm512_sad_epu8(_mm512_maskz_shuffle_epi8(_mm512_cmplt_epu8_mask(n2, h), take, _mm512_and_si512(_mm512_multishift_epi64_epi8(s2, x), seven)), _mm512_setzero_si512()));
            m &= _mm512_cmpeq_epi64_mask(sum, _mm512_set1_epi64(128));
        }
        if (m | z) { i += __builtin_ctz(m | z); return i < end ? i : end; }
    }
    return end;
#elif defined(__AVX2__) && !defined(DC_PLAIN)
    // the same tests for 32 places at once, but for the lengths of the codes: those are only added up where the rest is right
    const __m256i start_ = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0)), mask_ = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 7, 15, 31, 63, 127, -1, -1, 0, 0, 0, 0, 0, 0, 0));
    #define UPTO(x, most) ({ const __m256i x_ = (x); _mm256_cmpeq_epi8(_mm256_min_epu8(x_, _mm256_set1_epi8((char)(most))), x_); })
    for (; i < end; i += 32) {
        const __m256i a = _mm256_loadu_si256((const __m256i *)(in + i)), b = _mm256_loadu_si256((const __m256i *)(in + i + 1)), c = _mm256_loadu_si256((const __m256i *)(in + i + 2));
        const __m256i two = _mm256_cmpeq_epi8(_mm256_and_si256(a, _mm256_set1_epi8(6)), _mm256_set1_epi8(4));
        const __m256i few = _mm256_and_si256(UPTO(a, 0xef), UPTO(_mm256_and_si256(b, _mm256_set1_epi8(31)), 29));
        const __m256i lzw = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(c, _mm256_shuffle_epi8(mask_, a)), _mm256_shuffle_epi8(start_, a)), UPTO(_mm256_sub_epi8(a, _mm256_set1_epi8(2)), 6));
        const uint32_t z = (uint32_t)_mm256_movemask_epi8(lzw);
        for (uint32_t m = z | (uint32_t)_mm256_movemask_epi8(_mm256_and_si256(two, few)); m; m &= m - 1) {
            const int k = __builtin_ctz(m);
            if ((z >> k & 1) || df_likely(in, end + 80, i + k, 0)) return i + k < end ? i + k : end;
        }
    }
    #undef UPTO
    return end;
#else
    for (; i < end; i++) {
        const int a = in[i];
        if (((a & 6) == 4 && df_likely(in, end + 80, i, 0)) || (a >= 2 && a <= 8 && (in[i + 2] & ((2 << a) - 1) & 255) == (1 << a & 255))) return i;
    }
    return end;
#endif
}
