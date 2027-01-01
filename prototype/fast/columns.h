// The columns of a table in text, by which its fields are numbered. A field ends at each sign, so a row with more words in one column, or with a comma in its quoted numbers, had more
// fields than the row above, and all that followed was compared with the wrong ones. Here the commonest sign of a line, outside of quotes, is taken for what stands between columns.
// Once CL_STEADY lines in a row agree on how many there are, each column has CL_WIDE numbers of its own, and it stays so until a line differs. Tables take 1% to 2% less by that.
#pragma once
#include <stdint.h>
#include <string.h>
enum { CL_STEADY = 8, CL_WIDE = 8 };                  // by chance, some lines of a log have as many of a sign one after another too
typedef struct {
    uint8_t often[128];                               // how often each sign was in this line
    uint32_t top, by, quoted;                         // the commonest one so far; the one that counts; whether this is in quotes
    uint32_t col, cols, into;                         // the column; how many the last line had; and how many fields into its column this is
    uint32_t steady, wide;                            // how many lines before this one had as many as the one before them; the numbers for each column, or 0 where this is no table
} Columns;
// A field has ended at b. field: the number of the next one. Returns what it is instead.
static __attribute__((always_inline)) inline uint32_t cl_seen(Columns *c, int b, uint32_t field) {
    if (b == '\n') {
        c->steady = c->col < 2 || c->col != c->cols ? 0 : c->steady + (c->steady < CL_STEADY);
        if (c->steady < CL_STEADY) { c->wide = 0; c->by = c->often[c->top] >= 2 ? c->top : c->by; }
        else c->wide = 256 / (c->col + 1) < CL_WIDE ? 256 / (c->col + 1) : CL_WIDE;
        if (c->wide < 2) c->wide = 0;                 // too many columns
        c->cols = c->col; c->col = c->quoted = c->top = c->into = 0;
        memset(c->often, 0, sizeof c->often);
        return field;
    }
    c->into++;
    if (b == '"') c->quoted ^= 1;
    else if (!c->quoted && b != ' ') {
        const uint32_t s = (uint32_t)b & 127;         // what is above that ends no field
        c->often[s] += c->often[s] < 255; c->top = c->often[s] > c->often[c->top] ? s : c->top;
        if (s == c->by) { c->col += c->col < 255; c->into = 0; }
    }
    if (!c->wide) return field;
    const uint32_t f = c->col * c->wide + (c->into < c->wide ? c->into : c->wide - 1);
    return f < 255 ? f : 255;
}
