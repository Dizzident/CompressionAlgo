// Films of a sensor that frames.h took for something else, as for colors of four samples, or for rows twice as long. It compares neighbors, and fine detail makes those as unlike as two colors are. Where frames begin is
// right, or nearly: a sample or two too early cost at most 0.1%. So only the rows have to be found.
#pragma once
#include "still.h"

static inline int vc_sample(const VLayout *l, const uint8_t *p, int64_t i) {       // the i-th from p on
    if (l->w.some) return v_sample(&l->w, p + i / l->w.some * l->w.bytes, i % l->w.some);
    return l->wide == 1 ? p[i] : l->w.swap ? p[2 * i] << 8 | p[2 * i + 1] : p[2 * i] | p[2 * i + 1] << 8;
}
// How many samples has a row? In a cell of 2 x 2, take the two greens less the others. In cells side by side, that has the same sign nearly always: 0.96 to 1 of it stayed when 8 were added up, in weak light, too, and about 0.3
// would by chance. It's so as well where rows are taken for half as long as they are, since the two halves of a picture take turns then. But the greens are alike, too: they differed by 0.13 to 0.68 of what neighbors in a row
// or in a column do. In 400 other films, no diagonal had less than 0.84. Returns 0 if it's no sensor
static int vc_rows(const uint8_t *in, const VFound *v) {
    enum { SPOTS = 1024, EACH = 16 };
    const VLayout *const l = &v->l; const int one = l->w.some ? 1 : l->wide; const int64_t line = l->line[0] / one, all = l->w.some ? v->bytes / l->w.bytes * l->w.some : v->bytes / one;
    for (int part = 1; part <= 2; part++) {
        const int64_t R = line / part; if (line % part || R % 2 || R < 64 || R > 1 << 16 || all % (2 * R) || (l->w.some && R % l->w.some)) continue;
        int64_t same = 0, size = 0, green[2] = {0}, beside = 0, below = 0; uint64_t at = 0;
        for (int k = 0; k < SPOTS; k++) {
            const int64_t s = vp_any(&at, all / R / 2) * 2 * R + vp_any(&at, (R - EACH) / 2 + 1) * 2; const uint8_t *const p = in + v->from[(int64_t)k * v->frames / SPOTS]; int sum = 0;
            for (int64_t i = s; i < s + EACH; i += 2) {
                const int a = vc_sample(l, p, i), b = vc_sample(l, p, i + 1), c = vc_sample(l, p, i + R), d = vc_sample(l, p, i + R + 1), is = a + d - b - c;
                sum += is; size += abs(is); green[0] += 2 * abs(a - d); green[1] += 2 * abs(b - c); beside += abs(a - b) + abs(c - d); below += abs(a - c) + abs(b - d);
            }
            same += abs(sum);
        }
        const int64_t least = green[0] < green[1] ? green[0] : green[1], other = beside < below ? beside : below;
        VF_SAY("   cells of a sensor in rows of %lld? the same sign: %.2f, greens differ by %.2f\n", (long long)R, (double)same / (double)(size + 1), (double)least / (double)(other + 1));
        if (same * 10 > size * 7 && least * 4 < other * 3) return (int)R;
    }
    return 0;
}
// What was found is laid out anew if it's a film of a sensor
static void vc_film(const uint8_t *in, VFound *v) {
    const int R = v->mosaic || v->frames < 2 ? 0 : vc_rows(in, v); if (!R) return;
    const VLayout l = v->l; const int64_t bytes = v->bytes, all = l.w.some ? bytes / l.w.bytes * l.w.some : bytes / l.wide; const int one = l.w.some ? 1 : l.wide;
    vf_lay(v, VK_GRAY, R * one, one, (int)(all / R), v->h.bits); v->l.wide = l.wide; v->l.w = l.w; v->bytes = bytes; v->mosaic = 1;
}
