// Made-up notes for path 27 of films whose colors come from planes with fewer samples (hidden.h), as engine/recolored and engine/inside are tested with. Any film may be the smaller one, however its own frames lie:
// here its bytes are taken for planes of other sizes. What it gives is worked out here once more, one pixel after the other, by what hidden.h says and not by its code. Needs chance.h.
typedef struct { int64_t n, planes; Buf notes, part, all; } Recolored;
static void recolored_free(Recolored *f) { free(f->notes.p); free(f->part.p); free(f->all.p); }
static int32_t shade_of(int64_t sum, int low, int top) { double v = floor((double)sum / (double)(1 << low)); return (int32_t)(v < 0 ? 0 : v > top ? top : v); }
// Numbers from least to most, each some way from the one before it, as C writes them
static void any_table(Buf *part, int32_t *to, int n, int room, int low) {
    const int64_t least = -((int64_t)512 << low), most = ((int64_t)1024 << low) - 1; const int way = below(4); int64_t v = 0;
    for (int i = 0; i < room; i++) {
        if (i < n) {
            const int64_t was = v;
            if (way == 0) v = least + (int64_t)(((uint64_t)rnd() << 20 ^ rnd()) % (uint64_t)(most - least + 1));
            else if (way == 1) v += (1 << low) * (int64_t)(i ? 1 : -below(300));
            else if (way == 2) v += (int64_t)below((4 << low) + 1) - (i ? 0 : (int64_t)200 << low);
            else v += (int64_t)below((6 << low) + 1) - (3 << low);
            if (v < least) v = least;
            if (v > most) v = most;
            if (!below(400)) v = below(2) ? least : most;
            if (v - was > (int64_t)1024 << low) v = was + ((int64_t)1024 << low);        // no step is longer
            if (was - v > (int64_t)1024 << low) v = was - ((int64_t)1024 << low);
            const int64_t d = v - was; put_u64(part, d < 0 ? (uint64_t)(-d) * 2 - 1 : (uint64_t)d * 2);
        }
        to[i] = (int32_t)v;
    }
}
// Returns nothing if the film x of m bytes has no room for frames
static Recolored recolored_made(const uint8_t *x, int64_t m) {
    Recolored f = {0}; int sx, sy, W, H, fill, pad, dx, planes, ninth, n[2], tries = 0; int64_t at[4] = {0}, line, bytes, small; int cw, ch;
    do {
        if (tries++ > 40) return f;
        sx = below(3) > 0; sy = below(3) > 0; W = 16 + below(below(2) ? 8 : 40); H = 16 + below(below(2) ? 8 : 40); fill = below(3) ? -1 : below(256); pad = below(3) ? 0 : 1 + below(15); planes = 3 + (fill >= 0);
        for (int k = 0; k < 2; k++) n[k] = 1 + below(below(4) ? 256 : 512);
        ninth = n[0] > 256 || n[1] > 256;
        int order[4] = {0, 1, 2, 3}; for (int i = planes - 1; i > 0; i--) { const int j = below(i + 1), t = order[i]; order[i] = order[j]; order[j] = t; }
        const int form = below(5);
        if (form < 3) { dx = planes; line = (int64_t)W * planes + pad; bytes = line * H; for (int k = 0; k < planes; k++) at[k] = order[k]; }                                       // the colors of a pixel beside each other
        else if (form == 3) { dx = 1; line = (int64_t)W * planes + pad; bytes = line * H; for (int k = 0; k < planes; k++) at[k] = (int64_t)order[k] * W; }                          // a row of each after the other
        else { dx = 1; pad = 0; line = W; bytes = (int64_t)W * H * planes; for (int k = 0; k < planes; k++) at[k] = (int64_t)order[k] * W * H; }                                      // a plane after the other
        cw = sx ? (W + 1) / 2 : W; ch = sy ? (H + 1) / 2 : H;
        small = (int64_t)(W + pad) * H + (2 + ninth) * (int64_t)cw * ch;
    } while (small >= bytes || 2 * small > m);
    const int most = (int)(m / small), frames = 2 + below(most - 1 < 8 ? most - 1 : 8), ny = 1 + below(256), low = below(3) ? below(19) : 0, maps = below(3) ? 0 : 2 + below(255), top = maps ? maps - 1 : 255;
    const int64_t less = bytes - small, size = m + less * frames; f.n = size; f.planes = small;
    // where the frames are, the first numbers, the gaps in runs that may be shorter than they could be
    int64_t *const gap = calloc((size_t)frames + 1, sizeof *gap), over = m - small * frames;
    if (below(3)) { const int64_t one = below(2) ? over / (frames + 1) : below(over / frames + 1); for (int i = 0; i < frames; i++) gap[i] = one, over -= one; if (below(2) && over) { const int64_t v = below(over + 1); gap[0] += v; } }
    else for (int i = 0; i < frames && over; i++) gap[i] = below(2) ? 0 : below(over + 1), over -= gap[i];
    Buf *const b = &f.notes;
    put_u64(b, (uint64_t)(sx * 2 + sy)); put_u64(b, (uint64_t)(fill + 1)); put_u64(b, (uint64_t)W); put_u64(b, (uint64_t)H); put_u64(b, (uint64_t)bytes); put_u64(b, (uint64_t)pad); put_u64(b, (uint64_t)line); put_u64(b, (uint64_t)dx);
    for (int k = 0; k < planes; k++) put_u64(b, (uint64_t)at[k]);
    put_u64(b, (uint64_t)n[0]); put_u64(b, (uint64_t)n[1]); put_u64(b, (uint64_t)ny); put_u64(b, (uint64_t)low); put_u64(b, (uint64_t)maps); put_u64(b, (uint64_t)frames);
    for (int i = 0; i < frames;) { int c = 1; while (i + c < frames && gap[i + c] == gap[i]) c++; c = below(4) ? c : 1 + below(c); put_u64(b, (uint64_t)gap[i]); put_u64(b, (uint64_t)c); i += c; }
    // the tables
    static int32_t add[3][2][512], light[256]; uint8_t map[256];
    for (int c = 0; c < 3; c++) for (int k = 0; k < 2; k++) any_table(&f.part, add[c][k], n[k], 512, low);
    any_table(&f.part, light, ny, 256, low);
    for (int i = 0; i < maps; i++) map[i] = (uint8_t)below(256);
    put(&f.part, map, (size_t)maps);
    // the film
    uint8_t *const o = calloc((size_t)size + 1, 1); int64_t from = 0, to = 0;
    Buf where = {0}, is = {0}; int32_t had[64]; uint8_t what[64]; int many = 0;
    for (int i = 0; i < frames; i++) {
        memcpy(o + to, x + from, (size_t)gap[i]); from += gap[i]; to += gap[i];
        const uint8_t *const y = x + from, *const u = y + (int64_t)(W + pad) * H, *const v = u + (int64_t)cw * ch, *const e = v + (int64_t)cw * ch;
        for (int r = 0; r < H; r++) {
            for (int c = 0; c < W; c++) {
                const int64_t q = (int64_t)(sy ? r / 2 : r) * cw + (sx ? c / 2 : c); const int more = ninth ? e[q] : 0, a = u[q] + 256 * (more % 2), d = v[q] + 256 * (more / 2 % 2);
                for (int k = 0; k < 3; k++) { const int32_t s = shade_of((int64_t)light[y[(int64_t)r * (W + pad) + c]] + add[k][0][a] + add[k][1][d], low, top); o[to + at[k] + r * line + (int64_t)c * dx] = maps ? map[s] : (uint8_t)s; }
                if (fill >= 0) o[to + at[3] + r * line + (int64_t)c * dx] = (uint8_t)fill;
            }
            for (int p = 0; p < pad; p++) o[to + (r + 1) * line - pad + p] = y[(int64_t)r * (W + pad) + W + p];
        }
        // what comes out otherwise: nothing, the same as before, or other bytes, some of them at one place twice
        const int way = below(4);
        if (way == 0 && i) put_u64(&f.part, 1);
        else if (way < 2) { put_u64(&f.part, 0); many = 0; }
        else {
            many = 1 + below(below(3) ? 5 : 64); int64_t p = 0;
            for (int j = 0; j < many; j++) {
                const int64_t rest = bytes - 1 - p, d = !below(20) ? 0 : !below(200) ? rest : below(1 + (rest < 1 + 2 * bytes / many ? rest : 1 + 2 * bytes / many));
                p += d; put_u64(&where, (uint64_t)d); had[j] = (int32_t)p; what[j] = (uint8_t)below(256); put(&is, &what[j], 1);
            }
            put_u64(&f.part, (uint64_t)many + 1);
        }
        for (int j = 0; j < many; j++) o[to + had[j]] = what[j];
        from += small; to += bytes;
    }
    memcpy(o + to, x + from, (size_t)(m - from));
    put(&f.part, where.p, (size_t)where.n); put(&f.part, is.p, (size_t)is.n);
    put(&f.all, o, (size_t)size);
    free(o); free(gap); free(where.p); free(is.p);
    if (f.part.n > f.n) { recolored_free(&f); return (Recolored){0}; }     // which would never be worth it, and isn't allowed
    return f;
}
