// LZW undone. The other packer whose streams lie inside data, mostly in small pictures: codes of 3 to
// 12 bits, in blocks that say their length. It is greedy, so its output follows from what is inside
// and from two habits: after how many codes it starts afresh, and how long its blocks are. A stream
// counts as one only if packing it again gives the same bytes.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *text; int64_t n, cap;
    int64_t len;               // the bytes of its blocks, without the 0 that ends them
    int64_t every;             // the codes between two fresh starts
    int block;                 // the length of every block but the last
    int spare;                 // whether a byte of 0 follows the last code
} LzStream;

// The blocks of data one after the other. Returns their bytes, or -1 if they don't end in a 0 or vary in length.
static int64_t lz_join(const uint8_t *in, int64_t n, uint8_t **data, LzStream *s) {
    int64_t i = 0, k = 0;
    s->block = in[0];
    while (i < n && in[i]) {
        if (i + 1 + in[i] >= n || (in[i + 1 + in[i]] && in[i] != s->block) || in[i] > s->block) return -1;
        k += in[i]; i += 1 + in[i];
    }
    if (i >= n || k < 16) return -1;
    s->len = i;
    *data = malloc(k + 8);
    memset(*data + k, 0, 8);
    for (int64_t a = 0, b = 0; a < i; a += 1 + in[a]) { memcpy(*data + b, in + a + 1, in[a]); b += in[a]; }
    return k;
}

// Packs s->text with symbols of m bits into out. Returns the bytes, or -1 past `most`.
static int64_t lz_pack(const LzStream *s, int m, uint8_t *out, int64_t most) {
    enum { SLOTS = 1 << 14 };
    static __thread uint32_t key[SLOTS];           // prefix << 8 | symbol, plus 1
    static __thread uint16_t val[SLOTS];
    const int clear = 1 << m;
    uint64_t acc = 0;
    int fill = 0, w = m + 1, next = clear + 2;
    int64_t o = 0, room = 0, codes = 0;            // room: what is left of the block
    const int64_t total = s->n;
#define LZ_BYTE(b) do { if (!room) { if (o >= most) return -1; out[o++] = (uint8_t)s->block; room = s->block; } if (o >= most) return -1; out[o++] = (uint8_t)(b); room--; } while (0)
#define LZ_CODE(c) do { acc |= (uint64_t)(c) << fill; fill += w; while (fill >= 8) { LZ_BYTE(acc); acc >>= 8; fill -= 8; } } while (0)
    LZ_CODE(clear);
    memset(key, 0, sizeof key);
    int64_t i = 0;
    int prefix = total ? s->text[i++] : -1;
    while (prefix >= 0) {
        int found = 0;
        uint32_t h = 0, k = 0;
        while (i < total) {
            k = ((uint32_t)prefix << 8 | s->text[i]) + 1;
            h = (k * 2654435761u) >> 18;
            while (key[h] && key[h] != k) h = (h + 1) & (SLOTS - 1);
            found = key[h] == k;
            if (!found) break;
            prefix = val[h]; i++;
        }
        LZ_CODE(prefix);
        codes++;
        if (i >= total) prefix = -1;
        else {
            if (next < 4096) { key[h] = k; val[h] = (uint16_t)next; }
            prefix = s->text[i++];
        }
        // the width follows the reader's table, which is one behind
        if (next <= 4096) { if (next == 1 << w && w < 12) w++; next++; }
        if (codes == s->every && prefix >= 0) {
            LZ_CODE(clear);
            memset(key, 0, sizeof key);
            w = m + 1; next = clear + 2; codes = 0;
        }
    }
    LZ_CODE(clear + 1);
    if (fill) LZ_BYTE(acc);
    if (s->spare) LZ_BYTE(0);
    if (room) out[o - (s->block - room) - 1] = (uint8_t)(s->block - room);   // the last block is shorter
    return o;
#undef LZ_BYTE
#undef LZ_CODE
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
    s->n = 0; s->every = 0;
    while (bit + w <= 8 * k) {
        uint32_t v;
        memcpy(&v, data + (bit >> 3), 4);
        int c = (int)(v >> (bit & 7) & ((1u << w) - 1));
        bit += w;
        if (c == clear) {
            if (codes) { if (s->every && s->every != codes) break; s->every = codes; }
            w = m + 1; next = clear + 2; old = -1; codes = 0;
            continue;
        }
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
    ok = lz_pack(s, m, again, s->len) == s->len && !memcmp(again, in, s->len);
    free(again);
    return ok;
}
