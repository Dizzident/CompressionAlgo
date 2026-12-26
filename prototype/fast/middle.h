// middle.h: data that begins in the middle of a deflated stream, as the second block of a large archive does, or the second part of a split one.
//
// Nothing says where in it a block of the stream begins, but the header of one is rarely met by chance, so every bit may be tried. What can't be known are the 32 KB of text before it,
// which the stream goes on to copy from. But they needn't be: any text will do that gives the same stream when it is packed again. So something is made up: a block that holds 32 KB and
// ends at the same bit of a byte is put before the place, and then this is a stream as any other. Its text is wrong in places, but the same ones on the way back.
//
// The packer took the longest match, or nearly. So the made-up text must not hold longer ones than the real one, and no three bytes in it come twice: it counts, 128 low values and
// then 128 high ones. With zeros, a wrong habit was chosen for one of the first four files.
enum { MI_LEAST = 1 << 22, MI_REACH = 1 << 18, MI_TRIAL = 3 << 19 };       // shorter data isn't tried; how far a start is looked for; how much of the stream is read to be sure
#ifndef MI_FROM
#define MI_FROM MI_LEAST
#endif
// Such a block, which ends at bit `to` of a byte. Returns how many whole bytes it takes; the rest of its bits are in the next one.
enum { MI_BLOCK = 33 << 10 };                            // room for it
static int mi_made(uint8_t *out, int to) {
    // The lengths of the codes: 8 for the bytes, but 9 for the last two of them, for the end and for 258 bytes again, which isn't used; and two distances of 1.
    static const uint8_t OWN[19] = {[16] = 1, [8] = 2, [9] = 3, [1] = 4, [18] = 4};      // and how long those are themselves
    uint8_t len[320] = {0};
    uint16_t code[320], own[19];
    DfBits w = {.out = out, .most = MI_BLOCK};
    for (int i = 0; i < 254; i++) len[i] = 8;
    len[254] = len[255] = len[256] = len[285] = 9; len[286] = len[287] = 1;
    df_codes(len, 286, code); df_codes(OWN, 19, own);
    #define OWN_(s) df_put(&w, own[s], OWN[s])
    df_put(&w, 4, 3); df_put(&w, 286 - 257, 5); df_put(&w, 2 - 1, 5); df_put(&w, 18 - 4, 4);
    for (int i = 0; i < 18; i++) df_put(&w, OWN[DF_ORDER[i]], 3);
    OWN_(8);
    for (int i = 0; i < 42; i++) { OWN_(16); df_put(&w, 3, 2); }     // six more
    OWN_(8); OWN_(9); OWN_(9); OWN_(9); OWN_(18); df_put(&w, 28 - 11, 7); OWN_(9); OWN_(1); OWN_(1);
    #undef OWN_
    const int head = w.fill & 7;
    for (int i = (to - head - 9) & 7; i > 0; i--) df_put(&w, code[255], 9);       // each moves the end by a bit
    for (int i = 0; i < 1 << 14; i++) { df_put(&w, code[i & 127], 8); df_put(&w, code[128 + (i >> 7)], len[128 + (i >> 7)]); }
    df_put(&w, code[256], 9);
    const int n = (int)(w.o + (w.fill >> 3));
    df_flush(&w);
    if (w.o == n) out[n] = 0;
    return n;
}
// A place in the data where a block of a stream begins, and the text before it, if that is known. blocks.h can tell, as it has the whole file: it follows the stream to there.
typedef struct { int64_t bit; int have, users; uint8_t text[1 << 15]; } MiPlace;           // bit -1: none; have -1: not known. Bits count from where the data begins
// An empty block that ends at bit `to` of a byte. Its header can be written in lengths of any remainder.
static void mi_empty(DfBits *w, int to) {
    for (int h = 18; h < 20; h++) for (int z = 0; z < 4; z++) {
        if (((w->fill + 40 + 3 * h + 2 * z) & 7) != to) continue;
        // the lengths' own codes: 1 bit for a run of zeros, 2 for a zero and for a one. They stand at 2, 3 and 17 in the order
        df_put(w, 4, 3); df_put(w, 0, 5); df_put(w, 1, 5); df_put(w, (uint32_t)h - 4, 4);
        for (int i = 0; i < h; i++) df_put(w, i == 2 ? 1 : i == 3 || i == 17 ? 2 : 0, 3);
        for (int i = 0; i < z; i++) df_put(w, 1, 2);
        df_put(w, 0, 1); df_put(w, 138 - 11, 7); df_put(w, 0, 1); df_put(w, (uint32_t)(118 - z) - 11, 7);
        for (int i = 0; i < 3; i++) df_put(w, 3, 2);       // the end of the block, and two distances
        df_put(w, 0, 1);
        return;
    }
}
// What goes before the place: that text as it is, between two empty blocks. The first is there to be found, and the second moves the end to the right bit. Without the text, one is made up.
static int mi_before(uint8_t *out, const MiPlace *p) {
    if (p->have < 0) return mi_made(out, (int)(p->bit & 7));
    DfBits w = {.out = out, .most = MI_BLOCK};
    mi_empty(&w, 0);
    df_put(&w, 0, 8); df_put(&w, (uint32_t)p->have, 16); df_put(&w, (uint32_t)p->have ^ 0xffff, 16);
    df_flush(&w);
    memcpy(out + w.o, p->text, (size_t)p->have);
    w.o += p->have;
    mi_empty(&w, (int)(p->bit & 7));
    const int n = (int)(w.o + (w.fill >> 3));
    df_flush(&w);
    if (w.o == n) out[n] = 0;
    return n;
}
// `in` from there on behind it, up to `m` bytes of it. Returns the length of what was put in.
static int mi_put(uint8_t *out, const uint8_t *in, int64_t m, const MiPlace *p) {
    const int to = (int)(p->bit & 7), k = mi_before(out, p);
    const uint8_t *const from = in + (p->bit >> 3);
    memcpy(out + k + 1, from + 1, (size_t)(m - 1));
    out[k] = (uint8_t)(out[k] | (from[0] >> to << to));
    return k;
}
static int64_t mi_find(const uint8_t *in, int64_t n) {   // the first bit of such a block, or -1
    if (n < MI_FROM) return -1;
    const int64_t reach = 8 * (n / 2 < MI_REACH ? n / 2 : MI_REACH);
    // The codes of a stream look like noise, with all bytes about as frequent. Most other data is ruled out by that.
    int64_t count[256] = {0}, same = 0;
    for (int64_t i = 0; i < reach / 8; i++) count[in[i]]++;
    for (int i = 0; i < 256; i++) same += count[i] * count[i];
    if (same * 256 > 2 * (reach / 8) * (reach / 8 + 256)) return -1;
    uint8_t *trial = NULL;
    int64_t at = -1;
    DfStream s = {0};
    for (int64_t b = 0; b < reach && at < 0; b++) {
        const uint64_t v = df_peek(in, n, b);
        if ((v & 6) != 4 || (v >> 3 & 31) > 29 || (v >> 8 & 31) > 29) continue;
        const uint64_t l = df_peek(in, n, b + 17) & ((1ull << (3 * ((v >> 13 & 15) + 4))) - 1);
        if (DF_KRAFT[l & 4095] + DF_KRAFT[l >> 12 & 4095] + DF_KRAFT[l >> 24 & 4095] + DF_KRAFT[l >> 36 & 4095] + DF_KRAFT[l >> 48] != 128) continue;
        uint8_t len[320];
        int nl, nd;
        if (df_lengths(in, n, b + 3, len, &nl, &nd) < 0) continue;
        // One header may be chance. Another one where the block ends isn't.
        if (!trial) trial = got(malloc(MI_TRIAL + MI_BLOCK));
        const int64_t m = n - (b >> 3) < MI_TRIAL ? n - (b >> 3) : MI_TRIAL, k = m + mi_put(trial, in, m, &(MiPlace){.bit = b, .have = -1});
        memset(trial + k, 0, 16);
        if (df_unpack(trial, k, &s, 1 << 28) && (s.nb > 2 || s.whole)) at = b;
    }
    // Is this where the stream starts? Then it asks for no text before that, and will be found without help.
    if (at >= 0 && !(at & 7)) {
        const int64_t m = n - (at >> 3) < MI_TRIAL ? n - (at >> 3) : MI_TRIAL;
        memcpy(trial, in + (at >> 3), (size_t)m);
        memset(trial + m, 0, 16);
        if (df_unpack(trial, m, &s, 1 << 28) && (s.nb > 1 || s.whole)) at = -1;
    }
    df_free(&s); free(trial);
    return at;
}
// Unpacks a stream from bit b on, where one of its blocks begins, and keeps only the last 32 KB of the text, which p holds up to there. Returns 1 when it comes to a block at bit `until`
// or behind it, and puts that in p->bit; 2 if the stream ends before, and that is there; and 0 if this is no stream, or the data ends. *work counts the bytes of text.
static int mi_follow(const uint8_t *in, int64_t n, int64_t b, int64_t until, MiPlace *p, int64_t *work) {
    enum { BACK = 1 << 15, ROOM = 1 << 18 };
    uint8_t *const t = got(malloc(BACK + ROOM + (1 << 16) + 300));
    int64_t o = p->have > 0 ? p->have : 0;
    int how = 0;
    memcpy(t, p->text, (size_t)o);
    for (;;) {
        if (b >= until) { how = 1; break; }
        if (b + 3 > 8 * n) break;
        uint64_t v = df_peek(in, n, b);
        const int last = v & 1, type = v >> 1 & 3;
        DfTab TL, TD;
        const DfTab *L = &DF_FIXED[0], *D = &DF_FIXED[1];
        b += 3;
        if (type == 3) break;
        if (type == 0) {
            b = (b + 7) & ~7ll;
            if (b + 32 > 8 * n) break;
            v = df_peek(in, n, b);
            const int64_t len = v & 0xffff, from = (b >> 3) + 4;
            if (len != (int64_t)(~v >> 16 & 0xffff) || from + len > n) break;
            memcpy(t + o, in + from, (size_t)len);
            o += len; b = 8 * (from + len); *work += len;
        } else {
            if (type == 2) {
                uint8_t len[320];
                int nl, nd;
                b = df_lengths(in, n, b, len, &nl, &nd);
                if (b < 0 || !df_table(len, nl, &TL) || !df_table(len + nl, nd, &TD)) break;
                L = &TL; D = &TD;
            }
            int end = 0;
            for (;;) {
                if (o > BACK + ROOM) { memmove(t, t + o - BACK, BACK); *work += o - BACK; o = BACK; }
                v = df_peek(in, n, b);
                int e = df_sym(L, v), l = e & 15, y = e >> 4;
                if (!l || b + l > 8 * n) break;
                if (y < 256) { t[o++] = (uint8_t)y; b += l; continue; }
                if (y == 256) { b += l; end = 1; break; }
                if ((y -= 257) > 28) break;
                v >>= l;
                const int ln = DF_LEN[y] + (int)(v & ((1 << DF_LENX[y]) - 1));
                l += DF_LENX[y]; v >>= DF_LENX[y];
                e = df_sym(D, v);
                if (!(e & 15) || e >> 4 > 29) break;
                y = e >> 4; v >>= e & 15; l += (e & 15) + DF_DISTX[y];
                const int64_t d = DF_DIST[y] + (int64_t)(v & ((1 << DF_DISTX[y]) - 1));
                if (b + l > 8 * n || d > o) break;
                if (d >= 8) for (int i = 0; i < ln; i += 8) memcpy(t + o + i, t + o + i - d, 8);
                else for (int i = 0; i < ln; i++) t[o + i] = t[o + i - d];
                o += ln; b += l;
            }
            if (!end) break;
        }
        if (o > BACK + ROOM) { memmove(t, t + o - BACK, BACK); *work += o - BACK; o = BACK; }
        if (last) { how = 2; break; }
    }
    *work += o;
    if (how) { p->bit = b; p->have = (int)(o < BACK ? o : BACK); memcpy(p->text, t + o - p->have, (size_t)p->have); }
    free(t);
    return how;
}
// The data begins with the block before, at whose place `last` is, and goes on with a part of this one from byte `from` on. If a stream reaches from one into the other,
// p gets the first place in this one where a block of it begins, and the text before.
static void mi_enter(const uint8_t *in, int64_t n, int64_t from, const MiPlace *last, MiPlace *p) {
    MiPlace *const w = got(malloc(sizeof *w));
    int64_t i = 0, work = 0;
    int how = 0;
    if (last->bit >= 0 && last->have >= 0) {
        *w = *last;
        how = mi_follow(in, n, last->bit, 8 * from, w, &work);
        i = how == 2 ? (w->bit + 7) >> 3 : (last->bit >> 3) + 1;
    }
    for (; how != 1 && i + 80 < n && work < 8 * from + (1 << 24); i++) {        // it begins in the block before
        i = df_scan(in, i, n - 80);
        if (i >= from) break;
        if (!df_likely(in, n, i, 0)) continue;
        w->have = 0;
        how = mi_follow(in, n, 8 * i, 8 * from, w, &work);
        if (how == 2) i = ((w->bit + 7) >> 3) - 1;
    }
    if (how == 1 && w->have > 0) { w->bit -= 8 * from; w->users = p->users; *p = *w; }
    free(w);
}
static int mi_encode(const uint8_t *in, int64_t n, const MiPlace *place, Buf *out, Plan *chosen) {        // 1 if that made it smaller
    const MiPlace found = {.bit = place ? -1 : mi_find(in, n), .have = -1};
    if (!place) place = &found;
    const int64_t b = place->bit, at = b >> 3;
    if (b < 0) return 0;
    uint8_t *const x = got(malloc((size_t)n + MI_BLOCK));
    memcpy(x, in, (size_t)at);
    const int k = mi_put(x + at, in, n - at, place);
    const int64_t m = n + k, was = out->n;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "begins within a stream, whose next block is at bit %lld, after %d bytes of text\n", (long long)b, place->have);
    put_u64(out, PATH_MIDDLE);
    put_u64(out, (uint64_t)b);
    put_u64(out, in[at] & ((1u << (b & 7)) - 1));
    put_u64(out, (uint64_t)k);
    g_texts = m;                                         // the copy with the made-up block
    need(need_of(m));
    compress_body(x, m, out, chosen, 0);
    g_texts = 0;
    free(x);
    if (out->n - was < n - n / 64) return 1;
    out->n = was;
    return 0;
}
static void mi_decode(Rd *r, uint8_t *out, int64_t n) {
    const int64_t b = get_in(r, 0, 8 * n - 1), at = b >> 3;
    const int to = (int)(b & 7), low = (int)get_in(r, 0, (1 << to) - 1), k = (int)get_in(r, 0, MI_BLOCK);
    uint8_t *const x = got(malloc((size_t)(n + k) + 1));
    must(r->i < r->n && r->p[r->i] != PATH_MIDDLE);
    decompress_body(r, x, n + k, 0);
    memcpy(out, x, (size_t)at);
    memcpy(out + at, x + at + k, (size_t)(n - at));
    out[at] = (uint8_t)(out[at] >> to << to | low);
    free(x);
}
