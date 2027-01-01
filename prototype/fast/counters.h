// counters.h: numbers in lines of text, each place with a rule of its own.
//
// Many texts count: the number of a line goes up by one, a time by a step, an angle by nearly the same from line to line, and a line that names another one mostly means the one before. A
// reader sees that at once, and so does a spreadsheet, but contexts of bytes only see digits that never came in this order. So each number has a place: told by how many numbers come before it
// in its line and the two bytes before it, or only by those two, or by all the text since the last number. Trials say which of these three suits a text. For a place where that pays, what is
// written is only how far the number is from the one that its rule foretells. How it was written, with zeros in front or without those at its end, is foretold as well, and checked: a number
// that the rule wouldn't give back byte by byte stays as it is, behind a mark. The rules go by places and not by formats, so nothing here knows what kind of file it is. numtext.h does the
// same for all numbers alike, and only between blanks.
#pragma once
enum { NF_IS, NF_LAST, NF_STEP, NF_BESIDE, NF_ALONG, NF_OPS };       // as it is; less the one a line above; less what the last step leads to; less the one before it in the line; its step less the step of that one
enum { NF_IDS = 512, NF_RULES = 64, NF_ORDER = 63, NF_DIGITS = 17, NF_HASH = 2048 };
typedef struct { uint32_t key; uint8_t op; } NfRule;       // which place it is for
// What a place is told by: how many numbers come before it in the line and the two bytes before it, only those two bytes, or all that stands between it and the last number, up to eight bytes.
enum { NF_LINES, NF_BYTES, NF_WORDS, NF_KINDS };
typedef struct { NfRule rule[NF_RULES]; int rules, kind, mark, minus; } NfRules;       // two bytes that the text doesn't have: `mark` before a number that stays, `minus` before a difference below 0
typedef struct { int64_t v, step; uint8_t places, pad, trim, seen, op; } NfPlace;    // the last number without its point, and by how much it rose; its decimal places; digits before the point at least; without zeros at the end
typedef struct { NfPlace p[NF_IDS]; uint32_t key[NF_IDS]; uint16_t hash[NF_HASH]; uint64_t last; int ids, order, kind, beside; int64_t beside_v, beside_step; } NfState;       // beside: the places of the number before in the line, or -1
typedef struct { int64_t v; int len, places, digits, lead, zero; } NfNumber;     // lead: zeros in front; zero: one at the end
static const int64_t NF_TEN[18] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000, 100000000000000,
    1000000000000000, 10000000000000000, 100000000000000000};

static inline int nf_inside(int b) { return (unsigned)(b - '0') < 10 || (unsigned)((b | 32) - 'a') < 26 || b == '_' || b == '.' || b >= 128; }       // digits behind it are part of something else
static inline int nf_starts(const uint8_t *d, int64_t n, int64_t i, int prev) { return !nf_inside(prev) && (nt_digit(d[i]) || (d[i] == '-' && prev != '-' && i + 1 < n && nt_digit(d[i + 1]))); }
static inline int nf_read(const uint8_t *d, int64_t n, NfNumber *x) {      // what starts here. Its length, or 0 if it has too many digits, or is -0
    const int minus = d[0] == '-';
    int64_t j = minus, v = 0;
    int k = 0;
    while (j < n && nt_digit(d[j])) { if (++k > NF_DIGITS) return 0; v = v * 10 + d[j++] - '0'; }
    if (!k) return 0;
    *x = (NfNumber){.digits = k, .lead = k > 1 && d[minus] == '0'};
    if (j + 1 < n && d[j] == '.' && nt_digit(d[j + 1])) {
        const int64_t from = ++j;
        while (j < n && nt_digit(d[j])) { if (++k > NF_DIGITS) return 0; v = v * 10 + d[j++] - '0'; }
        x->places = (int)(j - from); x->zero = d[j - 1] == '0';
    }
    if (minus && !v) return 0;
    x->v = minus ? -v : v;
    return x->len = (int)j;
}
static inline int nf_rough(const uint8_t *d) { return 1 + (d[0] == '-'); }     // so much of one that nf_read() refuses goes on as other bytes: up to its first digit, and what follows is inside then
static inline int nf_print(uint8_t *o, int64_t v, const NfPlace *p) {      // at most 40 bytes
    uint8_t b[48];
    int k = 0, m = 0, digits = 0, places = p->places;
    uint64_t u = v < 0 ? -(uint64_t)v : (uint64_t)v;
    if (v < 0) o[m++] = '-';
    if (p->trim) while (places && u % 10 == 0) { u /= 10; places--; }
    if (places) { for (int i = 0; i < places; i++) { b[k++] = (uint8_t)('0' + u % 10); u /= 10; } b[k++] = '.'; }
    do { b[k++] = (uint8_t)('0' + u % 10); u /= 10; digits++; } while (u || digits < p->pad);
    while (k) o[m++] = b[--k];
    return m;
}
static void nf_begin(NfState *s, int kind) { memset(s->hash, 0, sizeof s->hash); s->ids = s->order = 0; s->kind = kind; s->beside = -1; s->last = '\n'; }
static inline void nf_byte(NfState *s, int b) {                 // that isn't part of a number that has a place
    s->last = s->last << 8 | (uint64_t)(nt_digit(b) ? '0' : b);
    if (b == '\n' || b == '\r') { s->order = 0; s->beside = -1; }
}
static inline NfPlace *nf_place(NfState *s, const NfRules *r) {      // the place of a number that starts now, or NULL if there are too many
    const int order = s->order < NF_ORDER ? s->order : NF_ORDER;
    s->order++;
    const uint32_t key = s->kind == NF_WORDS ? (uint32_t)((s->last * 0x9E3779B97F4A7C15ull ^ s->last >> 29) * 0xD6E8FEB86659FD93ull >> 32) : (uint32_t)(s->last & 0xffff) | (s->kind == NF_LINES ? (uint32_t)order << 16 : 0);
    uint32_t h = key * 0x9E3779B1u >> 21;
    for (; s->hash[h]; h = (h + 1) & (NF_HASH - 1)) if (s->key[s->hash[h] - 1] == key) return &s->p[s->hash[h] - 1];
    if (s->ids == NF_IDS) return NULL;
    NfPlace *const p = &s->p[s->ids];
    s->key[s->ids] = key; s->hash[h] = (uint16_t)++s->ids;
    *p = (NfPlace){0};
    if (r) for (int k = 0; k < r->rules; k++) if (r->rule[k].key == key) p->op = r->rule[k].op;
    return p;
}
static inline int nf_foretell(const NfState *s, const NfPlace *p, int op, int64_t *v) {      // 0 if nothing can be
    if (!p->seen) return 0;
    if (op == NF_LAST) { *v = p->v; return 1; }
    if (op == NF_STEP) { *v = p->v + p->step; return 1; }
    if (s->beside != p->places) return 0;
    *v = op == NF_BESIDE ? s->beside_v : p->v + s->beside_step;
    return 1;
}
static inline int nf_scaled(const NfPlace *p, const NfNumber *x, int64_t *v) {       // with as many decimal places as numbers had here
    const int up = p->places - x->places;
    if (up < 0 || (up && llabs(x->v) >= NF_TEN[NF_DIGITS - up])) return 0;
    *v = x->v * NF_TEN[up];
    return 1;
}
static inline void nf_learn(NfState *s, NfPlace *p, const NfNumber *x) {
    int64_t v = x->v;
    int fits = p->seen;
    if (fits && x->places > p->places) {
        const int up = x->places - p->places;
        fits = llabs(p->v) < NF_TEN[NF_DIGITS - up] && llabs(p->step) < NF_TEN[NF_DIGITS - up];
        if (fits) { p->v *= NF_TEN[up]; p->step *= NF_TEN[up]; p->places = (uint8_t)x->places; p->trim = 1; }
    } else if (fits && x->places < p->places) { fits = nf_scaled(p, x, &v); if (fits) p->trim = 1; }
    else if (fits && x->zero) p->trim = 0;
    if (!fits) { *p = (NfPlace){.v = v, .places = (uint8_t)x->places, .op = p->op}; }
    if (x->lead) p->pad = (uint8_t)x->digits; else if (x->digits < p->pad) p->pad = 0;
    p->step = fits ? v - p->v : 0;                       // both have 17 digits at the most
    p->v = v; p->seen = 1;
    s->beside_v = v; s->beside_step = p->step; s->beside = p->places;
}
// Writes the text with its rules, which may take up to n bytes, or returns -1 if it would take more.
static int64_t nf_encode(const NfRules *r, NfState *s, const uint8_t *d, int64_t n, uint8_t *out) {
    int64_t o = 0;
    int prev = '\n';
    nf_begin(s, r->kind);
    for (int64_t i = 0; i < n;) {
        if (o >= n) return -1;
        if (!nf_starts(d, n, i, prev)) {
            prev = out[o++] = d[i++];
            nf_byte(s, prev);
            continue;
        }
        NfPlace *const p = nf_place(s, r);
        NfNumber x;
        const int k = nf_read(d + i, n - i, &x);
        int done = 0;
        if (p && p->op) {
            int64_t v, is;
            uint8_t w[48];
            if (k && nf_foretell(s, p, p->op, &is) && nf_scaled(p, &x, &v) && nf_print(w, v, p) == k && !memcmp(w, d + i, (size_t)k)) {
                const int64_t by = v - is;                   // of at most 17 digits less the sum of two such
                const int m = nt_write(w, llabs(by), 0), all = m + (by < 0);
                if (all <= k && all <= n - o) {
                    if (by < 0) out[o++] = (uint8_t)r->minus;
                    memcpy(out + o, w, (size_t)m);
                    o += m; done = 1;
                }
            }
            if (!done) out[o++] = (uint8_t)r->mark;
        }
        const int len = k ? k : nf_rough(d + i);
        if (!done) {
            if (len > n - o) return -1;
            memcpy(out + o, d + i, (size_t)len);
            o += len;
        }
        if (k && p) nf_learn(s, p, &x);
        s->last = '0'; prev = d[i + len - 1];
        i += len;
    }
    return o;
}
// Gives the text back. What the packer never writes ends in bad_stream().
static void nf_decode(const NfRules *r, NfState *s, const uint8_t *in, int64_t m, uint8_t *out, int64_t n) {
    int64_t o = 0, i = 0;
    int prev = '\n';
    nf_begin(s, r->kind);
    while (i < m) {
        must(o < n);
        const int b = in[i];
        if (b != r->mark && b != r->minus && !nf_starts(in, m, i, prev)) {
            out[o++] = (uint8_t)b; i++;
            nf_byte(s, prev = b);
            continue;
        }
        must(!nf_inside(prev));
        NfPlace *const p = nf_place(s, r);
        NfNumber x;
        int k;
        if (p && p->op && b != r->mark) {
            int64_t is, by = 0;
            int digits = 0;
            must(nf_foretell(s, p, p->op, &is));
            const int minus = b == r->minus;
            for (i += minus; i < m && nt_digit(in[i]); i++) { must(++digits <= NF_DIGITS + 1); by = by * 10 + in[i] - '0'; }
            must(digits > 0);
            uint8_t w[48];
            k = nf_print(w, minus ? is - by : is + by, p);
            must(k <= n - o && nf_starts(w, k, 0, prev) && nf_read(w, k, &x) == k);
            memcpy(out + o, w, (size_t)k);
        } else {
            must(b != r->minus && (b != r->mark || (p && p->op)));
            i += b == r->mark;
            must(i < m && nf_starts(in, m, i, prev));
            const int len = nf_read(in + i, m - i, &x);
            k = len ? len : nf_rough(in + i);
            must(k <= n - o);
            memcpy(out + o, in + i, (size_t)k);
            i += k;
            if (!len) { o += k; s->last = '0'; prev = out[o - 1]; continue; }
        }
        if (p) nf_learn(s, p, &x);
        o += k;
        s->last = '0'; prev = out[o - 1];
    }
    must(o == n);
}

// Which rules pay, by an estimate. As it is, a number costs the digits from the first on that differs from the one above; or else, as with every rule, a value costs what its share of the
// values of its place and rule comes to, or its size.
typedef struct { uint32_t tag, times; } NfSeen;
typedef struct { float cost[NF_OPS]; uint32_t all; } NfCost;
enum { NF_CELLS = 1 << 17, NF_WINDOW = 1 << 15, NF_WINDOWS = 4 };
static inline float nf_lg(uint32_t x) { union { float f; uint32_t u; } a = {.f = (float)x}; const float m = (float)(a.u & 0x7fffff) * 0x1p-23f; return (float)(int)((a.u >> 23) - 127) + m * (1.3425f - 0.3425f * m); }      // within 0.01
static inline float nf_value(NfSeen *seen, const NfCost *c, int id, int op, int64_t v) {
    const uint64_t h = ((uint64_t)v * 0x9E3779B97F4A7C15ull ^ (uint64_t)(id * NF_OPS + op + 1) * 0xD6E8FEB86659FD93ull) * 0xff51afd7ed558ccdull;
    NfSeen *const e = &seen[h >> 47];
    const uint32_t tag = (uint32_t)h | 1;
    const uint64_t u = (uint64_t)llabs(v) + 1;
    const float size = 2.5f + 1.6f * nf_lg(u > 1u << 30 ? 1u << 30 : (uint32_t)u) + (u > 1u << 30 ? 1.6f * (float)(33 - __builtin_clzll(u)) : 0);
    float r = size + 0.5f;
    if (e->tag == tag) { r = nf_lg(2 * c->all + 4) - nf_lg(2 * e->times + 1); if (r > size) r = size; } else *e = (NfSeen){tag, 0};
    e->times++;
    return r;
}
static void nf_count(NfState *s, NfCost *c, NfSeen *seen, const uint8_t *d, int64_t n) {
    int prev = '\n';
    s->order = 0; s->beside = -1; s->last = '\n';
    for (int64_t i = 0; i < n;) {
        if (!nf_starts(d, n, i, prev)) {
            nf_byte(s, prev = d[i++]);
            continue;
        }
        NfPlace *const p = nf_place(s, NULL);
        NfNumber x;
        const int k = nf_read(d + i, n - i, &x), len = k ? k : nf_rough(d + i);
        if (k && p) {
            const int id = (int)(p - s->p);
            uint8_t w[48];
            int64_t v = 0, is;
            const int fits = p->seen && nf_scaled(p, &x, &v);
            const int m = fits ? nf_print(w, v, p) : 0, right = m == k && !memcmp(w, d + i, (size_t)k);
            int same = 0;
            if (p->seen) { uint8_t up[48]; const int l = nf_print(up, p->v, p); while (same < l && same < k && up[same] == d[i + same]) same++; if (same == k && l == k) same = 99; }
            const float digits = same == 99 ? 0.6f : 1.1f + 3.1f * (float)(k - same), value = nf_value(seen, &c[id], id, 0, x.v), plain = digits < value ? digits : value;
            c[id].cost[0] += plain;
            for (int op = 1; op < NF_OPS; op++) c[id].cost[op] += right && nf_foretell(s, p, op, &is) ? nf_value(seen, &c[id], id, op, v - is) : plain + 4;
            c[id].all++;
            nf_learn(s, p, &x);
        }
        s->last = '0'; prev = d[i + len - 1];
        i += len;
    }
}
// Finds the rules for this text for each kind of places, what the numbers seem to take with them, and which share of that the rules save. Returns 0 if neither pays.
static int nf_find(const uint8_t *d, int64_t n, NfRules r[NF_KINDS], double takes[NF_KINDS], double saves[NF_KINDS]) {
    for (int k = 0; k < NF_KINDS; k++) r[k].rules = 0;
    if (n < 256) return 0;
    int64_t digits = 0;
    for (int64_t i = 0; i < n; i++) digits += (uint8_t)(d[i] - '0') < 10;       // alone, so that it takes next to nothing for all the data that has few
    if (digits * 20 < n) return 0;
    uint8_t has[256] = {0};
    for (int64_t i = 0; i < n; i++) has[d[i]] = 1;
    int mark = -1, minus = -1;
    for (const char *q = "~^`|@#$!%&;{}\\?*<>=+[]"; *q && mark < 0; q++) if (!has[(uint8_t)*q]) { if (minus < 0) minus = (uint8_t)*q; else mark = (uint8_t)*q; }
    for (int b = 255; b >= 128 && mark < 0; b--) if (!has[b]) { if (minus < 0) minus = b; else mark = b; }
    if (mark < 0) return 0;
    NfState *const s = got(malloc(sizeof *s));
    NfCost *const c = got(malloc(NF_IDS * sizeof *c));
    NfSeen *const seen = got(malloc(NF_CELLS * sizeof *seen));
    for (int kind = 0; kind < NF_KINDS; kind++) {
        memset(c, 0, NF_IDS * sizeof *c); memset(seen, 0, NF_CELLS * sizeof *seen);
        nf_begin(s, kind);
        int64_t looked = 0;
        if (n <= NF_WINDOW * (NF_WINDOWS + 1)) { nf_count(s, c, seen, d, n); looked = n; }
        else for (int k = 0; k < NF_WINDOWS; k++) {
            int64_t at = (n - NF_WINDOW) / (NF_WINDOWS - 1) * k;
            for (int j = 0; k && j < 4096 && d[at - 1] != '\n' && d[at - 1] != '\r'; j++) at++;       // lines go on from there
            const int64_t len = n - at < NF_WINDOW ? n - at : NF_WINDOW;
            nf_count(s, c, seen, d + at, len);
            looked += len;
        }
        NfRule *const rule = r[kind].rule;
        float saved[NF_RULES];
        int rules = 0;
        double all = 0, whole = 0;
        for (int id = 0; id < s->ids; id++) {
            int op = 0;
            float least = c[id].cost[0] * 1.1f - 40;
            whole += c[id].cost[0];
            for (int k = 1; k < NF_OPS; k++) if (c[id].cost[k] < least) { least = c[id].cost[k]; op = k; }
            if (!op) continue;
            const float save = c[id].cost[0] - least;
            int to = rules;
            if (to == NF_RULES) { to = 0; for (int k = 1; k < NF_RULES; k++) if (saved[k] < saved[to]) to = k; if (saved[to] >= save) continue; all -= saved[to]; } else rules++;
            saved[to] = save; all += save;
            rule[to] = (NfRule){s->key[id], (uint8_t)op};
        }
        if (all < 8e-3 * (double)looked || all < 0.037 * whole) rules = 0;      // less than a thousandth of the text, or so little that it never won
        r[kind].rules = rules; r[kind].kind = kind; r[kind].mark = mark; r[kind].minus = minus;
        takes[kind] = whole - all; saves[kind] = all / (whole + 1);
    }
    free(s); free(c); free(seen);
    return r[NF_LINES].rules || r[NF_BYTES].rules || r[NF_WORDS].rules;
}
