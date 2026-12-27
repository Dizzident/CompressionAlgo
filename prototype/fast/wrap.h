// Text that a program wrapped to a width, with its line breaks taken out again.
//
// Such a break stands where the next word would not have fitted, so it can be worked out from the words:
// where the rule says "break", the data has a plain space instead. A break where the rule has none stays
// as it is, and a space where the rule wants a break becomes a byte that the data does not use. The width,
// and how a break is written, are counted from the data, for each stretch of it, as a file may hold texts
// from more than one hand. If the rule explains little, nothing is done.
#pragma once
#include <stdint.h>
#include <string.h>
#include "quick.h"

// A rule. form: 1 for a space before the newline, 2 for a carriage return, 4 for a width in characters of
// UTF-8 and not in bytes. width: 0 for no rule.
typedef struct { uint8_t form, width; } WrRule;
static const char *const WR_FORM[4] = {"\n", " \n", "\r\n", " \r\n"};
static const int WR_LEN[4] = {1, 2, 2, 3};
enum { WR_MOST = 255 };
#ifndef WR_PART
#define WR_PART (1 << 16)    // a rule for so many bytes
#endif
#ifndef WR_LOOK
#define WR_LOOK (1 << 14)    // found from so many of them
#endif
#ifndef WR_PAYS
#define WR_PAYS 1000         // breaks taken out, for so many bytes
#endif

// Is there a gap at in[i], between two words of a line or of a paragraph? 1: a space, 2: a break.
static inline int wr_gap(const uint8_t *in, int64_t n, int64_t i, int form) {
    if (in[i] == ' ' && i + 1 < n && in[i + 1] > 32) return 1;
    const int l = WR_LEN[form & 3];
    const char *f = WR_FORM[form & 3];
    if (in[i] != (uint8_t)f[0] || i + l >= n || in[i + l] <= 32) return 0;
    for (int k = 1; k < l; k++) if (in[i + k] != (uint8_t)f[k]) return 0;
    return 2;
}
// The end of the word at in[i], and its width in characters.
static inline int64_t wr_word(const uint8_t *in, int64_t n, int64_t i, int64_t *w) {
    const int64_t s = i;
    int64_t more = 0;
    for (; i < n && in[i] > 32; i++) more += (in[i] & 0xc0) == 0x80;
    *w = i - s - more;
    return i;
}

// The rule for a stretch, from in[0 .. n), and how many breaks it saves there.
static int64_t wr_rule(const uint8_t *in, int64_t n, WrRule *r) {
    int64_t forms[4] = {0}, breaks = 0, spaces = 0, best = 0;
    *r = (WrRule){0, 0};
    for (const uint8_t *p = in, *const end = in + n; p < end && (p = memchr(p, '\n', (size_t)(end - p))); p++) {
        const int64_t i = p - in;
        if (i + 1 >= n || in[i + 1] <= 32) continue;
        const int cr = i > 0 && in[i - 1] == '\r', sp = i > cr && in[i - 1 - cr] == ' ';
        forms[cr * 2 + sp]++; breaks++;
    }
    if (breaks < 8 || breaks * 1000 < n) return 0;
    for (int f = 1; f < 4; f++) if (forms[f] > forms[r->form]) r->form = (uint8_t)f;
    // gaps by where the next word would end: by width in bytes, and in characters
    int32_t at[2][3][WR_MOST + 1] = {{{0}}};
    for (int64_t i = 0, col = 0, less = 0; i < n;) {   // less: what the width in characters is smaller by
        const int g = in[i] > 32 ? 0 : wr_gap(in, n, i, r->form);
        if (!g && in[i] <= 32) { if (in[i] == '\n') col = less = 0; else col++; i++; continue; }
        const int64_t b = i + (g == 0 ? 0 : g == 1 ? 1 : WR_LEN[r->form]);
        int64_t wide;
        i = wr_word(in, n, b, &wide);
        const int64_t t = col + 1 + i - b, u = t - less - (i - b - wide);
        if (g) { at[0][g][t < WR_MOST ? t : WR_MOST]++; at[1][g][u < WR_MOST ? u : WR_MOST]++; spaces += g == 1; }
        if (g == 2) { col = i - b; less = i - b - wide; }
        else { col = g ? t : t - 1; less += i - b - wide; }
    }
    if (spaces < 4 * breaks) return 0;               // lines of a table, not of words
    const int form = r->form;
    for (int k = 0; k < 2; k++) {
        int64_t right = 0, wrong = 0;
        for (int t = WR_MOST; t > 20; t--) {         // width t - 1
            right += at[k][2][t]; wrong += at[k][1][t];
            if (right - 2 * wrong > best) { best = right - 2 * wrong; r->width = (uint8_t)(t - 1); r->form = (uint8_t)(form | k << 2); }
        }
    }
    return best;
}

static inline int64_t wr_parts(int64_t n) { return (n + WR_PART - 1) / WR_PART; }
// Finds the rules, one for each WR_PART bytes, and the byte that marks a space against them. Returns 0 if it isn't worth it.
static int wr_find(const uint8_t *in, int64_t n, WrRule *r, int *mark) {
    int64_t saved = 0, seen = 0;
    for (int64_t k = 0; k < wr_parts(n); k++) {
        const int64_t s = k * WR_PART, end = s + WR_PART < n ? s + WR_PART : n;
        // a sample from its middle, that starts with a line
        int64_t a = end - s > WR_LOOK ? s + (end - s - WR_LOOK) / 2 : s, m = end - s > WR_LOOK ? WR_LOOK : end - s;
        const uint8_t *p = a ? memchr(in + a, '\n', (size_t)m) : in - 1;
        r[k] = (WrRule){0, 0};
        if (!p) { seen += m; continue; }
        const int64_t skip = p + 1 - (in + a);
        const int64_t b = wr_rule(p + 1, m - skip, &r[k]);
        if (b * WR_PAYS < m) r[k] = (WrRule){0, 0}; else saved += b;
        seen += m;
    }
    if (SWITCH("FAST_DEBUG") && saved) { fprintf(stderr, "wrapped: %lld breaks in %lld bytes by the rules;", (long long)saved, (long long)seen); for (int64_t k = 0; k < wr_parts(n); k++) fprintf(stderr, " %d/%d", r[k].form, r[k].width); fprintf(stderr, "\n"); }
    if (saved < 8 || saved * WR_PAYS < seen) return 0;
    int64_t used[256] = {0};
    count_bytes(in, n, used);
    *mark = 0;
    for (int b = 1; b < 32 && !*mark; b++) if (!used[b] && b != '\t' && b != '\n' && b != '\r') *mark = b;
    return *mark > 0;
}

// Takes the breaks out; out has room for n bytes. Returns how many there are.
static int64_t wr_take(const WrRule *rules, int mark, const uint8_t *in, int64_t n, uint8_t *out) {
    int64_t o = 0, wd;
    for (int64_t i = 0, col = 0; i < n;) {           // col: in what the rule at hand counts
        const WrRule r = rules[i / WR_PART];
        const int wide = r.form >> 2, g = in[i] > 32 || !r.width ? 0 : wr_gap(in, n, i, r.form);
        if (g) {
            const int64_t l = g == 1 ? 1 : WR_LEN[r.form & 3], b = i + l, e = wr_word(in, n, b, &wd);
            if (!wide) wd = e - b;
            const int rule = col + 1 + wd > r.width;
            if (g == 2 && !rule) { memcpy(out + o, in + i, (size_t)l); o += l; }
            else out[o++] = g == 1 && rule ? (uint8_t)mark : ' ';
            memcpy(out + o, in + b, (size_t)(e - b));
            o += e - b; i = e; col = g == 1 ? col + 1 + wd : wd;
        } else { col = in[i] == '\n' ? 0 : col + (!wide || (in[i] & 0xc0) != 0x80); out[o++] = in[i++]; }
    }
    return o;
}
// Puts them back: the m bytes of in become the n of out.
static void wr_put(const WrRule *rules, int mark, const uint8_t *in, int64_t m, uint8_t *out, int64_t n) {
    int64_t o = 0, wd;
    for (int64_t i = 0, col = 0; i < m && o < n;) {
        const WrRule r = rules[o / WR_PART];
        const int c = in[i], wide = r.form >> 2;
        // A word after a mark, or after a break that stayed, is measured by the rule at that gap, as wr_take() does, also where a stretch ends within it.
        const int kept = c <= 32 && c != mark && r.width && wr_gap(in, m, i, r.form) == 2;
        if (c == mark || kept) {
            const int64_t l = kept ? WR_LEN[r.form & 3] : 1, e = wr_word(in, m, i + l, &wd), len = e - (i + l);
            if (o + l + len > n) bad_stream();
            memcpy(out + o, in + i, (size_t)(l + len));
            if (!kept) out[o] = ' ';
            if (!wide) wd = len;
            col = kept ? wd : col + 1 + wd;
            o += l + len; i = e;
            continue;
        }
        if (c == ' ' && r.width && i + 1 < m && in[i + 1] > 32) {
            const int64_t e = wr_word(in, m, i + 1, &wd), len = e - (i + 1), l = WR_LEN[r.form & 3];
            if (!wide) wd = len;
            const int rule = col + 1 + wd > r.width;
            if (o + (rule ? l : 1) + len > n) bad_stream();
            if (rule) { memcpy(out + o, WR_FORM[r.form & 3], (size_t)l); o += l; col = wd; }
            else { out[o++] = ' '; col += 1 + wd; }
            memcpy(out + o, in + i + 1, (size_t)len);
            o += len; i = e;
        } else { col = c == '\n' ? 0 : col + (!wide || (c & 0xc0) != 0x80); out[o++] = (uint8_t)c; i++; }
    }
    must(o == n);
}
