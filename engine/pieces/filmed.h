// Made-up films for path 27, as engine/films and engine/inside are tested with. Needs chance.h, and that compare.py puts v_plain() in the place of the one in video.h.
static int g_given_often;
static int64_t v_plain(const uint8_t *in, int64_t n, int64_t limit, int depth, uint8_t **out) {     // compare.py puts it in the place of the one in video.h
    if (!g_given_often || below(g_given_often)) return 0;
    Buf b = {0};
    put_u64(&b, PATH_STORE); put(&b, in, (size_t)n);
    *out = b.p;
    return b.n;
}

typedef struct { VShape h; VLayout l; int64_t bytes; int pad; VMap *own[V_PLANES]; } Kind;
// Which values may occur in a plane: some by chance, or all numbers whose lowest bits are 0
static VMap *some_values(int bits, int most) {
    VMap *const m = calloc(1, sizeof *m); int used = 2 + below(below(2) ? 1 << bits : 300), z = -1;
    if (used > 1 << bits) used = 1 << bits;
    if (below(3)) {
        const int far = most / used; int v = below(4) ? 0 : below(1 + most / 2), same = !below(3) ? 1 + below(1 + far) : 0;
        for (int i = 0; i < used && v <= most; i++) m->value[m->used++] = (uint16_t)v, v += same ? same : below(9) ? 1 + below(1 + 2 * far) : 1 + below(300);
        if (m->used < 2) m->value[0] = (uint16_t)below(most), m->value[1] = (uint16_t)most, m->used = 2;
        int even = !m->value[0]; const int step = m->value[1] - m->value[0];
        for (int i = 1; i < m->used; i++) even &= m->value[i] - m->value[i - 1] == step;
        if (even && !(step & (step - 1))) z = __builtin_ctz((unsigned)step);
    } else {
        z = below(8); m->used = 1 + most >> z; if (m->used > used) m->used = used;
        for (int i = 0; i < m->used; i++) m->value[i] = (uint16_t)(i << z);
    }
    v_map_set(m, z);
    return m;
}
static Kind kind(int size) {
    Kind k = {0};
    const int way = below(9), form = way > 6 ? 2 + below(2) : below(6), planes = form == 3 || form == 4 ? 3 : (int[]){1, 3, 3, 3, 4}[below(5)], wide = way > 4 ? 2 : 1 + below(2);       // way: 3 to 5 have tables, 6 puts bits aside, 7 and 8 share their bytes
    if (way == 7) k.l.w = (VWords){.three = 1, .swap = below(2), .low = 2 * below(2), .some = 3, .bytes = 4}, k.l.w.same = (uint32_t)below(4) << (k.l.w.low ? 0 : 30);
    if (way == 8) { const int of = 10 + 2 * below(3); k.l.w = v_packed(of, below(of == 12 ? VP_ORDERS : VP_MIDDLE)); }
    if (wide == 2 && way < 7) k.l.w.swap = !below(3);
    if (way == 6) k.l.aside = 1 + below(2);
    const int room = way == 7 ? 10 : way == 8 ? k.l.w.packed : 8 * wide, bits = way == 6 ? 14 : room == 8 ? 8 : 8 + (below(4) > 0) * below((room < 14 ? room : 14) - 7), one = way > 6 ? 1 : wide;
    int W = 16 + below(size), H = 16 + below(size), sx = 0, sy = 0;
    if (!below(4)) W = W + 15 & ~15;
    if (!below(4)) H = H + 15 & ~15;
    if (form == 3) W = W + 1 & ~1, sx = 1;                       // Y U Y V
    if (form == 4) sx = sy = 1;                                 // the second and third plane sample by sample
    if (form < 2 && planes == 3) sx = below(3) > 0, sy = below(3) > 0;
    if (form < 2 && planes == 4 && wide == 1) sx = below(3) > 0;      // as hidden.h makes them
    while ((int64_t)(W + 256) * (H + 8) > 16 * (int64_t)W * H * one) W++, W += W & (form == 3), H++;
    if (way > 6) while (W * (form == 3 ? 2 : planes) % k.l.w.some) W += 1 + (form == 3);
    int s[V_PLANES][2];
    for (int i = 0; i < planes; i++) { s[i][0] = i && sx ? (W + 1) / 2 : W; s[i][1] = i && sy ? (H + 1) / 2 : H; }
    k.h = v_shape(planes, bits, s);
    k.l.wide = wide;
    k.pad = way > 6 || below(3) ? 0 : below(16); if (way == 6) k.pad &= ~1;
    if (form == 2) {                                            // all planes sample by sample
        for (int i = 0; i < planes; i++) k.l.at[i] = i * one, k.l.dx[i] = planes * one, k.l.line[i] = (int64_t)W * planes * one + k.pad;
        k.bytes = k.l.line[0] * H;
    } else if (form == 3) {
        const int first = below(2);
        for (int i = 0; i < 3; i++) k.l.at[i] = (int[]){first, 1 - first, 3 - first}[i] * one, k.l.dx[i] = (i ? 4 : 2) * one, k.l.line[i] = (int64_t)W * 2 * one + k.pad;
        k.bytes = k.l.line[0] * H;
    } else {
        for (int i = 0; i < planes; i++) {
            k.l.at[i] = k.bytes; k.l.dx[i] = wide; k.l.line[i] = (int64_t)s[i][0] * wide + (i ? 0 : k.pad);
            if (form == 4 && i) k.l.dx[i] = 2 * wide, k.l.line[i] *= 2, k.bytes += i == 1 ? wide : k.l.line[i] * s[i][1] - wide;
            else k.bytes += k.l.line[i] * s[i][1];
        }
    }
    if (way > 6) k.bytes = k.bytes / k.l.w.some * k.l.w.bytes;
    if (way == 6) { k.own[0] = v_map_shift(k.l.aside, (1 << (14 + k.l.aside)) - 1); for (int i = 0; i < planes; i++) k.l.map[i] = k.own[0]; }
    else if (way > 2 && way < 6 || (way > 6 && !below(3))) for (int i = 0; i < planes; i++) {
        const int new = below(4);
        if (new > 1) k.l.map[i] = k.own[i] = some_values(bits, (1 << room) - 1); else if (new && i) k.l.map[i] = k.l.map[i - 1];
    }
    return k;
}
static void kind_free(Kind *k) { for (int i = 0; i < V_PLANES; i++) free(k->own[i]), k->own[i] = NULL; }
enum { TEX = 256 };
static uint16_t g_tex[TEX][TEX];
static void texture(void) {                                      // values of 16 bits, smooth or not
    static float a[TEX][TEX], b[TEX][TEX];
    for (int y = 0; y < TEX; y++) for (int x = 0; x < TEX; x++) a[y][x] = (float)below(65536);
    const int soft = below(4);
    for (int i = 0; i < soft; i++) {
        for (int y = 0; y < TEX; y++) for (int x = 0; x < TEX; x++) b[y][x] = (a[y][x] + a[y][(x + 1) % TEX] + a[(y + 1) % TEX][x] + a[(y + 1) % TEX][(x + 1) % TEX]) / 4;
        memcpy(a, b, sizeof a);
    }
    const int flat = below(4) ? 0 : 1 + below(3);
    for (int y = 0; y < TEX; y++) for (int x = 0; x < TEX; x++) g_tex[y][x] = (uint16_t)(flat ? (int)a[y][x] >> (16 - flat) << (16 - flat) : (int)a[y][x]);
}
static void frame_into(uint8_t *to, const Kind *k, int t, int mx, int my, int noise, int still, int wild, int odd) {
    uint16_t *const row = k->l.w.some ? malloc((size_t)(k->bytes / k->l.w.bytes * k->l.w.some) * 2) : NULL;
    for (int i = 0; i < k->h.planes; i++) {
        const VPlane *const p = &k->h.p[i]; const VMap *const m = k->l.map[i]; const int top = m ? m->used - 1 : (1 << k->h.bits) - 1;
        for (int y = 0; y < p->H; y++) for (int x = 0; x < p->W; x++) {
            const int X = x << p->sx, Y = y << p->sy, stands = X < still;
            const int u = (X * 4 + (stands ? 0 : mx * t)) >> 2, v = (Y * 4 + (stands ? 0 : my * t)) >> 2;
            int s = g_tex[(v + i * 7) & (TEX - 1)][(u + i * 3) & (TEX - 1)] * (top + 1) >> 16;
            if (!stands && noise) s += below(noise) - noise / 2;
            if (wild && !below(wild)) s = below(2) ? 0 : top;
            s = s < 0 ? 0 : s > top ? top : s;
            if (m) {
                const int r = s, next = r < top ? m->value[r + 1] : m->shift < 0 ? 1 << 16 : (top + 1) << m->shift; s = m->value[r];      // (with even steps, a value above the last one has no rank. The packer makes no such tables)
                if (odd && !below(odd) && !row && k->l.wide == 2 && !k->l.aside && next - s > 1) s += 1 + below(next - s - 1 < 255 ? next - s - 1 : 255);
                if (k->l.aside) s |= below(1 << k->l.aside);
            }
            const int64_t at = k->l.at[i] + y * k->l.line[i] + x * k->l.dx[i];
            if (row) { row[at] = (uint16_t)s; continue; }
            uint8_t *const q = to + at; const int swap = k->l.w.swap;
            q[swap] = (uint8_t)s; if (k->l.wide == 2) q[!swap] = (uint8_t)(s >> 8);
        }
    }
    if (row) for (int64_t a = 0, n = k->bytes / k->l.w.bytes * k->l.w.some; a < n; a += k->l.line[0]) for (int64_t c = 0; c < k->l.line[0]; c += V_SOME) {
        uint8_t some[V_SOME * 2 + 16]; const int m = k->l.line[0] - c < V_SOME ? (int)(k->l.line[0] - c) : V_SOME;
        v_group_out(&k->l.w, row + a + c, m, some); memcpy(to + v_in_bytes(&k->l, a + c), some, (size_t)v_in_bytes(&k->l, m));
    }
    free(row);
}
static int g_harm;                                       // 1 to 4: where a film is damaged, or something else for none
typedef struct { Kind k; int frames, count, group, sound; int64_t first; int64_t n, need, odds, *from, *len, *at; uint8_t *in, *given, *again; VOut v; Buf part[2], odd, low, others; } Film;       // low: the bits that were put aside; others: samples that the tables don't have, after how many there are
// A film, and all that video_encode() would write of it. Of `front` bytes in front of the first frame, `first` has the first ones; then nothing else is between the frames.
static Film film_made(int size, const uint8_t *first, int64_t front) {
    Film f = {.k = kind(size)};
    if (front) while (f.k.pad) kind_free(&f.k), f.k = kind(size);
    const Kind *const k = &f.k;
    const int frames = f.frames = below(9) ? 2 + below(below(3) ? 6 : 20) : 1, gaps = frames + 1, form = below(5), one = below(200);
    int64_t *const from = f.from = malloc((size_t)frames * 2 * sizeof *from), *const len = f.len = malloc((size_t)gaps * sizeof *len), n = 0;
    f.at = malloc((size_t)(frames + 1) * sizeof *f.at);
    for (int t = 0; t < gaps; t++) {
        len[t] = !form ? 0 : form == 1 ? one : form == 2 ? (t & 1) * one : form == 3 ? below(200) : below(3) ? one : below(600);
        if (front) len[t] = t ? 0 : front;
        n += len[t];
        if (t < frames) from[t] = n, n += k->bytes;
    }
    uint8_t *const in = f.in = malloc((size_t)n + 64);
    for (int64_t i = 0; i < n; i++) in[i] = (uint8_t)below(256);
    if (front) memcpy(in, first, (size_t)front);
    int mx = below(33) - 16, my = below(33) - 16, noise = below(3) ? below(6) << (k->h.bits - 8) : below(1 << k->h.bits), still = below(2) ? below(k->h.p[0].W) : 0, wild = below(4) ? 0 : 1 + below(300), odd = below(3) ? 0 : 1 + below(3000);
    const int often = below(3) ? 1 + below(6) : 0;
    texture();
    for (int t = 0; t < frames; t++) {
        if (t && often && !below(often)) { const int64_t was = from[t - 1]; memcpy(in + from[t], in + was, (size_t)k->bytes); continue; }
        if (t && !below(9)) texture(), mx = below(33) - 16;
        frame_into(in + from[t], k, t, mx, my, noise, still, wild, odd);
    }
    f.given = malloc((size_t)frames * 2); f.again = f.given + frames;
    int64_t *const own = from + frames;
    for (int t = 0; t < frames; t++) { f.again[t] = t && !memcmp(in + from[t], in + from[t - 1], (size_t)k->bytes); if (!f.again[t]) own[f.count++] = from[t]; }
    f.group = below(3) ? f.count : 1 + below(f.count);
    g_given_often = below(3) ? 0 : 1 + below(3);
    v_encode(in, own, &k->h, &k->l, k->bytes, f.count, f.group, &f.v, f.at, f.given, 1, 1);
    if (f.v.bad) exit(5);
    f.need = v_holds(&k->h, 1) + video_maps(&k->l);
    for (int t = 0; t < f.count && k->l.aside; t++) if (!f.given[t]) {
        const int64_t some = v_aside(&k->l, k->bytes); uint8_t *const low = calloc((size_t)some + 8, 1);
        video_low(in + own[t], k->bytes, &k->l, low); put(&f.low, low, (size_t)some); free(low);
    }
    if (video_may_odd(&k->l)) {
        const VFound as = {.h = k->h, .l = k->l}; Buf b = {0}; const int64_t many = video_odds(in, &as, own, f.given, f.count, &b);
        put_u64(&f.others, (uint64_t)many); f.first = f.others.n; put(&f.others, b.p, (size_t)b.n); free(b.p);
    }
    // what lies between
    f.sound = !front && below(3) > 0; const int64_t before = below(20), behind = below(20);
    int64_t had[2] = {0, 0}, was = -1, g = 0;
    for (int t = 0; t < gaps; t++) {
        int64_t a = 0, e = 0;
        if (f.sound && below(8) && len[t] >= before + behind) a = before, e = len[t] - behind;
        else if (f.sound && len[t] && below(3)) a = below(len[t] + 1), e = a + below(len[t] - a + 1);
        if (!e) a = 0;
        if (g_harm == 3 && !below(20)) a = e = 0;
        put(&f.part[0], in + g, (size_t)a); put(&f.part[1], in + g + a, (size_t)(e - a)); put(&f.part[0], in + g + e, (size_t)(len[t] - e));
        if (k->pad && t < frames) for (int y = 0; y < k->h.p[0].H; y++) put(&f.part[0], in + from[t] + (int64_t)(y + 1) * k->l.line[0] - k->pad, (size_t)k->pad);
        g += len[t] + k->bytes;
        if (!f.sound || !len[t]) continue;
        const int64_t after = e ? len[t] - e : 0; const int same = len[t] == was ? a == had[0] && after == had[1] && e : !e;
        if (!same) { put_u64(&f.odd, (uint64_t)t); put_u64(&f.odd, (uint64_t)a); put_u64(&f.odd, (uint64_t)(e - a)); f.odds++; }
        if (e) was = len[t], had[0] = a, had[1] = after;
    }
    f.n = n;
    return f;
}
// The first notes, up to those of each frame
static void film_form(const Film *f, Buf *out) {
    const Kind *const k = &f->k;
    const VPlane *const p = &k->h.p[0], *const q = k->h.planes > 1 ? &k->h.p[1] : p;
    put_u64(out, (uint64_t)k->h.planes); put_u64(out, (uint64_t)k->h.bits); put_u64(out, (uint64_t)(k->l.wide * 4 + q->sx * 2 + q->sy));
    const VWords *const w = &k->l.w; const int aside = k->l.aside;
    if (k->l.wide == 2) put_u64(out, w->packed ? 22 + 3 * (uint64_t)w->order + (uint64_t)(w->packed - 10) / 2 : w->three ? 2 + (uint64_t)w->swap + (uint64_t)w->low + (w->same >> (w->low ? 0 : 30)) * 4 : aside ? 18 + (uint64_t)w->swap + 2 * (uint64_t)(aside - 1) : (uint64_t)w->swap);
    for (int i = 0; i < k->h.planes && !aside; i++) video_map_put(out, &k->l, i);
    if (f->others.n) put(out, f->others.p, (size_t)f->first);
    put_u64(out, (uint64_t)p->W); put_u64(out, (uint64_t)p->H); put_u64(out, (uint64_t)k->bytes); put_u64(out, (uint64_t)k->pad);
    for (int i = 0; i < k->h.planes; i++) { put_u64(out, (uint64_t)k->l.at[i]); put_u64(out, (uint64_t)k->l.line[i]); put_u64(out, (uint64_t)k->l.dx[i]); }
    put_u64(out, (uint64_t)f->frames); put_u64(out, (uint64_t)f->group);
}
static void film_free(Film *f) { kind_free(&f->k); free(f->low.p); free(f->others.p); free(f->from); free(f->len); free(f->at); free(f->in); free(f->given); free(f->v.p); free(f->part[0].p); free(f->part[1].p); free(f->odd.p); }
