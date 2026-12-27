// Pictures whose rows were stored as differences before they were packed. Each row then begins with a byte that says which of five ways it was: as it
// is, or less the byte to the left, the one above, the mean of both, or whichever of three neighbors is nearest to left + above - above left. PNG
// does so, and PDF and others can. What is left is small but looks like noise, and depends on each row's way. So the ways are undone, and kept apart.
//
// Nothing here looks for a file's header. The length of the rows is the first at which every row begins with 0 to 4, and a pixel has as many bytes as
// make a sample of the picture smallest with a fast compressor.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "coder.h"

enum { FL_WAYS = 5, FL_ROWS = 8, FL_SHORTEST = 16, FL_LONGEST = 1 << 18, FL_FEWEST = 1 << 14 };   // rows, bytes in a row, bytes in all
enum { FL_LOOK = 1 << 22, FL_SAMPLE = 1 << 20 };          // how far the ways are undone to find out about the pixels, and how much of that is packed

static inline int fl_nearest(int a, int b, int c) {
    const int p = b - c, q = a - c, pa = abs(p), pb = abs(q), pc = abs(p + q);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}
// One row of w bytes, with `up` above it, for pixels of `pix` bytes: from differences to values. Each byte needs only those before it, so it also works for the start of a row.
static void fl_undo(const uint8_t *in, uint8_t *out, const uint8_t *up, int64_t w, int pix, int way) {
    const int64_t head = pix < w ? pix : w;
    int64_t i = 0;
    if (way == 0) memcpy(out, in, (size_t)w);
    else if (way == 1) { for (; i < head; i++) out[i] = in[i]; for (; i < w; i++) out[i] = (uint8_t)(in[i] + out[i - pix]); }
    else if (way == 2) for (; i < w; i++) out[i] = (uint8_t)(in[i] + up[i]);
    else if (way == 3) { for (; i < head; i++) out[i] = (uint8_t)(in[i] + (up[i] >> 1)); for (; i < w; i++) out[i] = (uint8_t)(in[i] + ((out[i - pix] + up[i]) >> 1)); }
    else { for (; i < head; i++) out[i] = (uint8_t)(in[i] + up[i]); for (; i < w; i++) out[i] = (uint8_t)(in[i] + fl_nearest(out[i - pix], up[i], up[i - pix])); }
}
static void fl_redo(const uint8_t *in, uint8_t *restrict out, const uint8_t *up, int64_t w, int pix, int way) {
    const int64_t head = pix < w ? pix : w;
    int64_t i = 0;
    if (way == 0) memcpy(out, in, (size_t)w);
    else if (way == 1) { for (; i < head; i++) out[i] = in[i]; for (; i < w; i++) out[i] = (uint8_t)(in[i] - in[i - pix]); }
    else if (way == 2) for (; i < w; i++) out[i] = (uint8_t)(in[i] - up[i]);
    else if (way == 3) { for (; i < head; i++) out[i] = (uint8_t)(in[i] - (up[i] >> 1)); for (; i < w; i++) out[i] = (uint8_t)(in[i] - ((in[i - pix] + up[i]) >> 1)); }
    else { for (; i < head; i++) out[i] = (uint8_t)(in[i] - up[i]); for (; i < w; i++) out[i] = (uint8_t)(in[i] - fl_nearest(in[i - pix], up[i], up[i - pix])); }
}

// What a sample of the first `have` bytes at p takes with zstd's fastest level: as they are, which is best for what is drawn, or, for rows of w bytes with pixels of `pix`,
// what is left of them when each is foretold from its neighbors, which tells more of a photo.
static int64_t fl_takes(const uint8_t *p, int64_t have, int64_t w, int pix) {
    const int64_t piece = have < FL_SAMPLE ? have : FL_SAMPLE / 16, pieces = have < FL_SAMPLE ? 1 : 16, all = piece * pieces, room = (int64_t)ZSTD_compressBound((size_t)all);
    uint8_t *const some = got(malloc((size_t)(all + room)));
    int64_t least = INT64_MAX / 8;
    for (int left = 0; left < (w ? 2 : 1); left++) {
        for (int64_t k = 0; k < pieces; k++) {
            const int64_t at = pieces > 1 ? (have - piece) / (pieces - 1) * k : 0;
            uint8_t *restrict const to = some + k * piece;
            if (!left) { memcpy(to, p + at, (size_t)piece); continue; }
            const int64_t edge = at >= w + pix ? 0 : w + pix - at < piece ? w + pix - at : piece;
            memset(to, 0, (size_t)edge);
            const uint8_t *const here = p + at, *const a = here - pix, *const b = here - w, *const c = here - w - pix;
            for (int64_t i = edge; i < piece; i++) {
                const int16_t lo = a[i] < b[i] ? a[i] : b[i], hi = a[i] < b[i] ? b[i] : a[i], e = (int16_t)(a[i] + b[i] - c[i]);
                to[i] = (uint8_t)(here[i] - (e < lo ? lo : e > hi ? hi : e));
            }
        }
        const size_t took = ZSTD_compress(some + all, (size_t)room, some, (size_t)all, 1);
        if (!ZSTD_isError(took) && (int64_t)took < least) least = (int64_t)took;
    }
    free(some);
    return least;
}
// The rows of a text of n bytes: how long they are without the first byte, and how many bytes a pixel has. `whole`: it ends where a row does. Returns 0 if it isn't such a picture.
static int64_t fl_find(const uint8_t *t, int64_t n, int whole, int *pixel) {
    if (n < FL_FEWEST || t[0] >= FL_WAYS) return 0;
    for (int64_t row = FL_SHORTEST + 1; row <= n / FL_ROWS && row <= FL_LONGEST; row++) {
        if (whole && n % row) continue;
        const int64_t rows = n / row, w = row - 1;
        int64_t y = 0, some = 0;
        while (y < rows && t[y * row] < FL_WAYS) some += t[y++ * row] != 0;
        if (y < rows) continue;
        const int64_t tall = FL_LOOK / row < rows ? FL_LOOK / row + 1 : rows;
        uint8_t *const undone = got(malloc((size_t)(tall * w + w))), *const none = undone + tall * w;
        // Of 44 pictures the pixels took 1.05 times as much at most, and what is none takes far more. Many programs leave all rows as they are (way 0), so that there is nothing to undo.
        // Mostly those are drawings, which take less among all other texts: as pictures of their own, an archive of manuals took 5% more. But for a photo it made 2.4 times as much
        // not to see that it is one, so it has to save a quarter
        int64_t least = fl_takes(t, tall * row, 0, 0) / 4 * (some * 16 < rows ? 3 : 5);
        memset(none, 0, (size_t)w);
        *pixel = 0;
        for (int pix = 1; pix <= 8; pix++) if (w % pix == 0) {
            for (y = 0; y < tall; y++) fl_undo(t + y * row + 1, undone + y * w, y ? undone + (y - 1) * w : none, w, pix, t[y * row]);
            const int64_t takes = fl_takes(undone, tall * w, w, pix);
            if (takes < least) { least = takes; *pixel = pix; }
        }
        free(undone);
        return *pixel ? w : 0;
    }
    return 0;
}
