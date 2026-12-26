// Numbers written out in text, stored as how much they differ from the number before in the same place.
//
// A typesetter writes the same space at every gap of a line; a table's columns change little from row
// to row. The value repeats or nearly so, but its digits stand between other text, where contexts of
// bytes don't see it. "The same place" is one of three: after the same byte, after the same two bytes,
// or in the same field of the line. The mark that starts a difference is the rarest byte; where the
// data has it, it is doubled. Reader and writer keep the same table of last values.
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct { int mode, K, mark; uint8_t esc[256]; } NumText;
typedef struct { int64_t v; int places; } NtLast;
enum { NT_BYTE = 1, NT_TWO = 2, NT_FIELD = 3 };

static inline int nt_digit(int b) { return (unsigned)b - '0' < 10; }
static inline int nt_space(int b) { return b == ' ' || b == '\t' || b == '\n'; }

// Learns the mark, and the bytes after which digits are codes of one width and not amounts.
static void nt_learn(const uint8_t *d, int64_t n, NumText *t) {
    int64_t freq[256] = {0}, cnt[256][8];
    memset(cnt, 0, sizeof cnt);
    for (int64_t i = 0; i < n; i++) freq[d[i]]++;
    for (int64_t i = 1; i < n; i++) if (nt_digit(d[i]) && !nt_digit(d[i - 1])) {
        int64_t j = i;
        while (j < n && nt_digit(d[j]) && j - i < 7) j++;
        cnt[d[i - 1]][j - i]++;
        i = j;
    }
    t->mark = 0;
    for (int b = 1; b < 256; b++)
        if (!nt_digit(b) && b != '-' && b != '.' && !nt_space(b) && freq[b] < freq[t->mark]) t->mark = b;
    for (int b = 0; b < 256; b++) {
        int64_t sum = 0, top = 0;
        for (int k = 1; k < 8; k++) { sum += cnt[b][k]; top = cnt[b][k] > top ? cnt[b][k] : top; }
        t->esc[b] = sum >= 16 && top * 100 >= sum * 95 && b != '-' && b != ' ';
    }
    t->esc['.'] = 1;
}

// Is there a number at i that is stored as a difference? Its end, value and decimal places.
static inline int64_t nt_number(const NumText *t, const uint8_t *d, int64_t n, int64_t i, int prev, NtLast *x) {
    int64_t j = i, digits = 0, v = 0;
    const int minus = d[i] == '-';
    if (!minus && !nt_digit(d[i])) return 0;
    if (t->mode == NT_FIELD ? !nt_space(prev) : nt_digit(prev) || t->esc[prev]) return 0;
    j += minus;
    const int64_t s = j;
    while (j < n && nt_digit(d[j]) && digits < 10) { v = v * 10 + d[j++] - '0'; digits++; }
    if (!digits || digits > 9 || (digits > 1 && d[s] == '0')) return 0;
    x->places = 0;
    if (t->mode == NT_FIELD) {
        if (j + 1 < n && d[j] == '.' && nt_digit(d[j + 1])) {
            for (j++; j < n && nt_digit(d[j]) && digits < 16; digits++, x->places++) v = v * 10 + d[j++] - '0';
            if (digits > 15) return 0;
        }
        if (j < n && !nt_space(d[j])) return 0;
    }
    if ((!x->places && digits < t->K) || (minus && !v)) return 0;
    x->v = minus ? -v : v;
    return j;
}
static inline int nt_write(uint8_t *o, int64_t v, int places) {
    uint8_t b[24];
    int k = 0, m = 0;
    uint64_t u = v < 0 ? -(uint64_t)v : (uint64_t)v;
    if (v < 0) o[m++] = '-';
    do { b[k++] = (uint8_t)('0' + u % 10); u /= 10; if (k == places) b[k++] = '.'; } while (u || (places && k <= places + 1));
    while (k) o[m++] = b[--k];
    return m;
}

typedef struct { NtLast last[65536]; int field; } NtState;
static inline NtLast *nt_place(const NumText *t, NtState *s, int prev, int prev2) {
    return &s->last[t->mode == NT_FIELD ? s->field : t->mode == NT_TWO ? prev | prev2 << 8 : prev];
}
static inline void nt_step(NtState *s, int b, int prev) {   // which field the next byte is in
    if (b == '\n') s->field = 0;
    else if (nt_space(b) && !nt_space(prev) && s->field < 255) s->field++;
}

// So long the text with differences may be. A difference may take a digit more than the number: in 9 of 1,175 files that this is for, it got 1.6% longer at most.
static int64_t nt_most(int64_t n) { return n + n / 16; }
// out needs 2 n + 32 bytes. Returns the size.
static int64_t nt_encode(const NumText *t, NtState *s, const uint8_t *d, int64_t n, uint8_t *out) {
    int64_t o = 0;
    int prev = '\n', prev2 = 0;
    s->field = 0;
    for (int b = 0; b < 65536; b++) s->last[b].places = -1;
    for (int64_t i = 0; i < n;) {
        NtLast x;
        const int64_t j = nt_number(t, d, n, i, prev, &x);
        if (j) {
            NtLast *l = nt_place(t, s, prev, prev2);
            if (l->places == x.places) { out[o++] = (uint8_t)t->mark; o += nt_write(out + o, x.v - l->v, 0); }
            else { memcpy(out + o, d + i, j - i); o += j - i; }
            *l = x;
            prev2 = j - i > 1 ? d[j - 2] : prev; prev = d[j - 1];
            i = j;
            continue;
        }
        const int b = d[i++];
        out[o++] = (uint8_t)b;
        if (b == t->mark) out[o++] = (uint8_t)b;
        nt_step(s, b, prev);
        prev2 = prev; prev = b;
    }
    return o;
}
static void nt_decode(const NumText *t, NtState *s, const uint8_t *in, int64_t m, uint8_t *out, int64_t n) {
    int64_t o = 0;
    int prev = '\n', prev2 = 0;
    s->field = 0;
    for (int b = 0; b < 65536; b++) s->last[b].places = -1;
    for (int64_t i = 0; i < m && o < n;) {
        NtLast x;
        int64_t j;
        int b = in[i];
        if (b == t->mark && i + 1 < m && in[i + 1] != t->mark) {
            NtLast *l = nt_place(t, s, prev, prev2);
            must(l->places >= 0);                        // else no number was here, and there is nothing to add to
            int64_t v = 0;
            const int minus = in[++i] == '-';
            for (i += minus; i < m && nt_digit(in[i]); i++) v = (int64_t)((uint64_t)v * 10 + in[i] - '0');
            l->v = (int64_t)((uint64_t)l->v + (minus ? -(uint64_t)v : (uint64_t)v));
            uint8_t w[32];
            const int k = nt_write(w, l->v, l->places > 0 ? l->places & 15 : 0);
            must(k <= n - o);
            memcpy(out + o, w, k);
            o += k;
            prev2 = k > 1 ? w[k - 2] : prev; prev = w[k - 1];
        } else if ((j = nt_number(t, in, m, i, prev, &x)) && j - i <= n - o) {
            *nt_place(t, s, prev, prev2) = x;
            memcpy(out + o, in + i, j - i);
            o += j - i;
            prev2 = j - i > 1 ? in[j - 2] : prev; prev = in[j - 1];
            i = j;
        } else {
            i += 1 + (b == t->mark);
            out[o++] = (uint8_t)b;
            nt_step(s, b, prev);
            prev2 = prev; prev = b;
        }
    }
    must(o == n);
}
