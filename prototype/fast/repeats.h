// repeats.h: data that nothing foretells but its own repeats, such as pictures and archives that are already packed.
//
// Each repeat is taken out, and what is left stands there as it is: where that could be packed, the predictor of last bytes does better on all of the data, since it knows of repeats itself.
// The form: the number of repeats, how long the coded numbers are, the numbers, and the rest. A repeat is three numbers: how many bytes come before it, how long it is, and how far back it
// was, or 0 if that is as far as for the one before.
enum { RP_LEAST = 8, RP_BITS = 20, RP_DEEP = 1 << 20, RP_FAR = 1 << 22 };
typedef struct { int32_t gap, len, back; } Repeat;
typedef struct { Repeat *r; int64_t count, room, rest; } Repeats;
static inline uint64_t rp_word(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
// What a repeat costs is about 3 bytes and what says how far back it was.
static inline int rp_pays(int64_t len, int64_t back, int same) { return len * 8 > (same ? 14 : 20 + ilog2u((uint64_t)back)); }
static inline int rp_kept(uint64_t hash) { return !(hash >> 24 & 15); }
static Repeats rp_find(const uint8_t *in, int64_t n) {
    Repeats f = {.rest = n};
    if (n < 2 * RP_LEAST) return f;
    int bits = ilog2u((uint64_t)n) - 1;
    bits = bits < 8 ? 8 : bits > RP_BITS ? RP_BITS : bits;
    // Where words were last, plus 1. In data that nothing foretells each place is a new word, so this holds no more than the last 17 MiB, and the first few surely. So longer data has a second table
    // for every 16th word, chosen by the word itself, which reaches back over all of a block. 9 MiB that came again after 20 were missed without it.
    int32_t *const at = got(calloc((size_t)1 << bits, sizeof *at)), *const wide = n > RP_FAR ? got(calloc((size_t)1 << RP_BITS, sizeof *wide)) : NULL;
    int64_t from = 0, back = 0;                                                       // up to where all is told
    for (int64_t i = 0; i + RP_LEAST <= n;) {
        const uint64_t v = rp_word(in + i), hash = v * 0x9E3779B97F4A7C15ull;
        int32_t *const place = &at[hash >> (64 - bits)];
        int64_t p = (int64_t)*place - 1;
        *place = (int32_t)(i + 1);
        if (wide && rp_kept(hash)) { int32_t *const q = &wide[hash >> (64 - RP_BITS)]; if (p < 0 || rp_word(in + p) != v) p = (int64_t)*q - 1; *q = (int32_t)(i + 1); }
        if (p < 0 || rp_word(in + p) != v) { i++; continue; }
        int64_t a = i, e = i + RP_LEAST;
        while (a > from && a - (i - p) > 0 && in[a - 1] == in[a - 1 - (i - p)]) a--;
        while (e + 8 <= n && rp_word(in + e) == rp_word(in + e - (i - p))) e += 8;
        while (e < n && in[e] == in[e - (i - p)]) e++;
        if (!rp_pays(e - a, i - p, i - p == back)) { i++; continue; }
        if (f.count == f.room) f.r = got(realloc(f.r, (size_t)(f.room = f.room * 2 + 64) * sizeof *f.r));
        back = i - p;
        f.r[f.count++] = (Repeat){(int32_t)(a - from), (int32_t)(e - a), (int32_t)back};
        f.rest -= e - a;
        for (int64_t k = i + 1; k < e && k + RP_LEAST <= n; k += e - i > 64 ? 4 : 1) {
            const uint64_t hash = rp_word(in + k) * 0x9E3779B97F4A7C15ull;
            at[hash >> (64 - bits)] = (int32_t)(k + 1);
            if (wide && rp_kept(hash)) wide[hash >> (64 - RP_BITS)] = (int32_t)(k + 1);
        }
        i = from = e;
    }
    free(at); free(wide);
    return f;
}
typedef struct { Res gap, len, back; int64_t last; } RpNumbers;
static inline void rp_code(RpNumbers *m, Coder *c, Repeat *r) {
    r->gap = (int32_t)res_code(&m->gap, c, 0, (uint64_t)r->gap);
    r->len = (int32_t)res_code(&m->len, c, 0, (uint64_t)r->len);
    const int64_t told = (int64_t)res_code(&m->back, c, 0, r->back == m->last ? 0 : (uint64_t)r->back);
    r->back = (int32_t)(told ? told : m->last);
    m->last = r->back;
}
static RpNumbers *rp_numbers(void) {
    RpNumbers *const m = got(malloc(sizeof *m));
    res_init(&m->gap); res_init(&m->len); res_init(&m->back);
    m->last = 0;
    return m;
}
// Would `size` bytes, which a plan took for all, be less without the repeats?
static int repeats_help(const uint8_t *in, int64_t n, int64_t size) {
    const Repeats f = rp_find(in, n);
    free(f.r);
    return f.count && 4 * f.count + 16 + f.rest < size;
}
static void repeats_encode(const uint8_t *in, int64_t n, Buf *out) {
    Repeats f = rp_find(in, n);
    RpNumbers *const m = rp_numbers();
    Coder c;
    coder_init_enc(&c, 4 * f.count + 64);
    for (int64_t k = 0; k < f.count; k++) { Repeat q = f.r[k]; rp_code(m, &c, &q); }
    const int64_t size = coder_finish(&c);
    put_u64(out, (uint64_t)f.count); put_u64(out, (uint64_t)size);
    put(out, c.out, size);
    int64_t from = 0;
    for (int64_t k = 0; k < f.count; k++) { put(out, in + from, f.r[k].gap); from += (int64_t)f.r[k].gap + f.r[k].len; }
    put(out, in + from, n - from);
    free(c.out); free(m); free(f.r);
}
static void repeats_decode(Rd *r, uint8_t *out, int64_t n) {
    const int64_t count = get_in(r, 0, n), size = (int64_t)get_u64(r);
    const uint8_t *const numbers = get_bytes(r, size);
    RpNumbers *const m = rp_numbers();
    Coder c;
    coder_init_dec(&c, numbers, size);
    int64_t i = 0;
    for (int64_t k = 0; k < count; k++) {
        const uint64_t gap = res_code(&m->gap, &c, 0, 0), len = res_code(&m->len, &c, 0, 0), told = res_code(&m->back, &c, 0, 0);
        must(!coder_over(&c) && len >= 1 && len <= (uint64_t)(n - i) && gap <= (uint64_t)(n - i) - len);
        memcpy(out + i, get_bytes(r, (int64_t)gap), (size_t)gap);
        i += (int64_t)gap;
        const uint64_t back = told ? told : (uint64_t)m->last;
        must(back >= 1 && back <= (uint64_t)i);
        m->last = (int64_t)back;
        if (back >= len) memcpy(out + i, out + i - back, (size_t)len);
        else for (uint64_t j = 0; j < len; j++) out[i + (int64_t)j] = out[i + (int64_t)(j - back)];
        i += (int64_t)len;
    }
    memcpy(out + i, get_bytes(r, n - i), (size_t)(n - i));
    free(m);
}
