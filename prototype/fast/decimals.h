// Decimals with digits that say nothing. A program that keeps 10.970438 as a 32-bit float and prints it as a double writes 10.970438003540039:
// 17 digits, of which 8 say something. The others can be worked out again, but to a predictor each is a surprise. So each number is written with
// as few digits as lead to the same float, and the decoder prints it as that program did.
//
// Which form the numbers of a text have (32 or 64 bits, and how many digits or places are printed) is found by trying it on a sample. Those that
// don't come out exactly keep their digits and get a mark before them; or if they are most, the others get it. More marks in a row say that the
// double was some steps of its last bit off: 0.30000000000000004 is one after 0.3, as sums are, and as some programs read decimals. The mark is a
// byte that the text doesn't have. A number is `digits.digits` with neither letters, digits, points nor _ around it, so that both sides find the
// same ones.
//
// All is worked out in whole numbers, exactly, and rounds like IEEE 754 and C: to the nearest, and to the even one of two as near.
enum { DC_DIGITS = 19, DC_PLACES = 22, DC_STYLES = 33, DC_FORMS = 2 * DC_STYLES, DC_ROOM = 48, DC_WINDOW = 1 << 9, DC_WINDOWS = 64, DC_NEAR = 4, DC_MARKS = 2 + 2 * DC_NEAR };
typedef struct { int wide, style, digits; } DcForm;          // wide: 64 bits; style: 0: as few digits as give the double back, 1: so many digits, without zeros at the end, 2: so many places
typedef struct { uint64_t m; int k; } DcNumber;              // m / 10^k
typedef struct { uint64_t m; int e; } DcFloat;               // m * 2^e, where m has 53 bits; or 0
typedef unsigned __int128 DcWide;

static const uint64_t DC_TEN[20] = {1ull, 10ull, 100ull, 1000ull, 10000ull, 100000ull, 1000000ull, 10000000ull, 100000000ull, 1000000000ull, 10000000000ull, 100000000000ull,
    1000000000000ull, 10000000000000ull, 100000000000000ull, 1000000000000000ull, 10000000000000000ull, 100000000000000000ull, 1000000000000000000ull, 10000000000000000000ull};
static DcForm dc_form(int code) {
    const int c = code % DC_STYLES;
    return (DcForm){code >= DC_STYLES, c == 0 ? 0 : c <= 10 ? 1 : 2, c == 0 ? 0 : c <= 10 ? c + 7 : c - 10};    // 8 to 17 digits, or 1 to 22 places
}
static int dc_bits(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }

// The float next to m / 10^k, of 24 or 53 bits. Text can't hold one so small or so large that its exponent wouldn't fit.
static DcFloat dc_float(DcNumber x, int wide) {
    if (!x.m) return (DcFloat){0, 0};
    uint64_t five = 1;
    for (int i = 0; i < x.k; i++) five *= 5;                 // up to 5^22, of 52 bits
    const int want = wide ? 53 : 24, up = 55 + dc_bits(five) - dc_bits(x.m), s = up > 0 ? up : 0;       // so that the quotient has 55 bits or more, and no more than 64
    const DcWide a = (DcWide)x.m << s;
    const uint64_t q = (uint64_t)(a / five), rest = (uint64_t)(a % five);
    int cut = dc_bits(q) - want;
    const uint64_t low = q & ((1ull << cut) - 1), half = 1ull << (cut - 1);
    uint64_t m = q >> cut;
    m += low > half || (low == half && (rest || (m & 1)));
    if (m >> want) { m >>= 1; cut++; }                       // rounded up to a power of 2
    return (DcFloat){m << (53 - want), cut - s - x.k - (53 - want)};
}
// w * 10^places, rounded; or no, if that has too many digits.
static int dc_scaled(DcFloat w, int places, uint64_t *to) {
    if (places < 0 || places > DC_PLACES || w.e > 11) return 0;
    DcWide a = (DcWide)w.m;
    for (int p = places; p > 0; p -= 11) a *= DC_TEN[p < 11 ? p : 11];                                // 10^22 has 74 bits, so this has 127
    if (w.e >= 0) {
        if (a >> (64 - w.e)) return 0;
        a <<= w.e;
    } else if (w.e <= -128) a = 0;
    else {
        const DcWide low = a & (((DcWide)1 << -w.e) - 1), half = (DcWide)1 << (-w.e - 1);
        a >>= -w.e;
        a += low > half || (low == half && (a & 1));
    }
    if (a >= DC_TEN[DC_DIGITS]) return 0;
    *to = (uint64_t)a;
    return 1;
}
// The number of so many digits that is next to w, without zeros at the end but for the first place. It has to have a place.
static int dc_digits(DcFloat w, int digits, DcNumber *x) {
    if (!w.m) { *x = (DcNumber){0, 1}; return 1; }
    int top = ((w.e + 52) * 1233) >> 12;                     // of 10^top, the power of ten below it; or it is one more
    if (!dc_scaled(w, digits - 1 - top, &x->m)) return 0;
    if (x->m >= DC_TEN[digits] && !dc_scaled(w, digits - 1 - ++top, &x->m)) return 0;
    x->k = digits - 1 - top;
    if (x->k < 1) return 0;
    while (x->k > 1 && x->m % 10 == 0) { x->m /= 10; x->k--; }
    return 1;
}
static int dc_same(DcFloat a, DcFloat b) { return a.m == b.m && a.e == b.e; }
static int dc_write(DcNumber x, uint8_t *to) {
    uint8_t d[DC_ROOM];
    int n = 0, o = 0;
    for (uint64_t m = x.m; m || n <= x.k; m /= 10) d[n++] = (uint8_t)('0' + m % 10);
    while (n) { if (n == x.k) to[o++] = '.'; to[o++] = d[--n]; }
    return o;
}
// w as the program prints it, or 0 if that has no places. At most DC_ROOM bytes.
static int dc_print(DcFloat w, DcForm f, uint8_t *to) {
    DcNumber x;
    if (f.style == 2) { x.k = f.digits; return dc_scaled(w, f.digits, &x.m) ? dc_write(x, to) : 0; }
    if (!w.m) return 0;
    int d = f.style ? f.digits : 15;                         // what 15 digits give back has no shorter way that they don't show
    while (dc_digits(w, d, &x)) {
        if (f.style || d == 17 || dc_same(dc_float(x, 1), w)) return x.k == 1 && x.m % 10 == 0 ? 0 : dc_write(x, to);
        d++;
    }
    return 0;
}
// The fewest digits that lead to w.
static int dc_short(DcFloat w, int wide, DcNumber *x) {
    for (int d = wide ? 15 : 6; d <= (wide ? 17 : 9); d++) if (dc_digits(w, d, x) && dc_same(dc_float(*x, wide), w)) return 1;
    return 0;
}

// ---- in a text
static uint8_t DC_IN[256];                                   // 1: a digit, 2: another byte that no number may stand next to
static pthread_once_t dc_once = PTHREAD_ONCE_INIT;
static void dc_tables(void) {
    for (int b = 0; b < 128; b++) DC_IN[b] = b >= '0' && b <= '9' ? 1 : (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_' || b == '.' ? 2 : 0;
}
// The word that begins at i ends at *end. Is it a number of at most 19 digits, written as numbers are?
static int dc_read(const uint8_t *in, int64_t n, int64_t i, int64_t *end, DcNumber *x) {
    int64_t e = i, point = -1;
    int ok = 1;
    uint64_t m = 0;
    for (; e < n && DC_IN[in[e]]; e++) {
        if (DC_IN[in[e]] == 1) m = m * 10 + (uint64_t)(in[e] - '0');       // too many digits are left out below
        else if (in[e] == '.' && point < 0) point = e;
        else ok = 0;
    }
    *end = e;
    if (!ok || point <= i || point + 1 == e || e - i > DC_PLACES + 2 || (in[i] == '0' && point > i + 1)) return 0;
    int64_t first = i;
    while (first < e && (in[first] == '0' || in[first] == '.')) first++;
    if (e - first - (first < point) > DC_DIGITS - 1) return 0;                 // 10^18 and less fits
    x->m = m; x->k = (int)(e - point - 1);
    return 1;
}

// How a number is written: 0: with digits enough for its float, 1: as it was, which is also what comes from it, 2: as it was, and something else would
// come from it; 3 and more: from digits for a float that is some steps off, by +1, -1, +2, -2 and so on.
enum { DC_ENOUGH, DC_SAFE, DC_KEPT, DC_OFF };
static DcFloat dc_step(DcFloat w, int kind) {                // for the kinds from DC_OFF on
    const int k = kind - DC_OFF, by = k & 1 ? -(k / 2 + 1) : k / 2 + 1;
    w.m += (uint64_t)(int64_t)by;
    return w;
}
static int dc_is(DcFloat w, DcForm f, const uint8_t *t, int len) {
    uint8_t u[DC_ROOM];
    return dc_print(w, f, u) == len && !memcmp(u, t, (size_t)len);
}
static int dc_kind(const uint8_t *t, int len, DcNumber x, DcForm f, uint8_t *to, int *m) {
    uint8_t u[DC_ROOM];
    DcNumber y;
    const DcFloat w = dc_float(x, f.wide);
    const int l = dc_print(w, f, u), same = l == len && !memcmp(u, t, (size_t)len);
    if (same && dc_short(w, f.wide, &y) && (*m = dc_write(y, to)) < len) return DC_ENOUGH;
    if (len >= 16 && (f.style == 0 || (f.style == 1 && f.digits >= 16))) {       // a few steps off?
        const DcFloat d = f.wide ? w : dc_float(x, 1);
        DcFloat v = w;
        if (!f.wide ? dc_short(w, 0, &y) : dc_digits(w, 13, &y)) {
            if (f.wide) v = dc_float(y, 1);
            const int64_t by = (int64_t)(d.m - v.m);
            if (v.e == d.e && by && by >= -DC_NEAR && by <= DC_NEAR && dc_is(d, f, t, len) && (*m = dc_write(y, to)) < len) return DC_OFF + (by > 0 ? 2 * (int)by - 2 : -2 * (int)by - 1);
        }
    }
    return same || !l ? DC_SAFE : DC_KEPT;
}

// What a sample says of the forms: finds the best one, and whether the numbers of that form are the ones to mark.
typedef struct { int code, marks; } DcWay;
static int dc_marks(int kind, int marks) { return kind >= DC_OFF ? kind - DC_OFF + 2 : marks ? kind == DC_ENOUGH : kind == DC_KEPT; }
typedef struct { DcNumber x; const uint8_t *t; int len, zeros, digits; } DcSeen;
static int dc_find(const uint8_t *in, int64_t n, DcWay *way) {
    pthread_once(&dc_once, dc_tables);
    enum { MOST = 1 << 11, TRIED = 3 };
    if (n < 256) return 0;
    const int windows = n <= DC_WINDOW * DC_WINDOWS ? 1 : DC_WINDOWS;
    const int64_t each = windows == 1 ? n : DC_WINDOW;
    DcSeen *const s = got(malloc(MOST * sizeof *s));
    int count = 0, longs = 0;
    int64_t bytes = 0, votes[DC_FORMS] = {0};
    for (int w = 0; w < windows && count < MOST; w++) {
        int64_t i = windows == 1 ? 0 : (n - each) / (windows - 1) * w;
        const int64_t e = i + each, from = i;
        if (i) while (i < e && DC_IN[in[i]]) i++;            // not from the middle of a word
        while (i < e && count < MOST) {
            if (!DC_IN[in[i]]) { i++; continue; }
            int64_t end;
            DcSeen *const q = &s[count];
            if (dc_read(in, n, i, &end, &q->x)) {
                q->t = in + i; q->len = (int)(end - i);
                q->zeros = 0; while (in[end - 1 - q->zeros] == '0') q->zeros++;
                q->digits = 0; for (uint64_t m = q->x.m; m; m /= 10) q->digits++;
                longs += q->digits >= 8;
                count++;
            }
            i = end;
        }
        bytes += i - from;
    }
    // each long number votes for the forms that give it back from fewer digits
    if (longs >= 8 && longs * 10 >= count) for (int i = 0, step = longs / 256 + 1, k = 0; i < count; i++) {
        const DcSeen *const q = &s[i];
        if (q->digits < 8 || k++ % step) continue;
        for (int wide = 0; wide < 2; wide++) {
            if (wide && q->digits < 15) break;
            const int codes[3] = {0, q->digits <= 17 ? q->digits - 7 : -1, q->x.k + 10};
            for (int c = 0; c < 3; c++) if (codes[c] >= 0) {
                const int code = codes[c] + wide * DC_STYLES;
                uint8_t t[DC_ROOM];
                int m = 0;
                const int kind = dc_kind(q->t, q->len, q->x, dc_form(code), t, &m);
                if ((kind == DC_ENOUGH || kind >= DC_OFF) && q->len - q->zeros > m) votes[code] += q->len - q->zeros - m;
            }
        }
    }
    double best = 0;
    for (int r = 0; r < TRIED; r++) {
        int code = 0;
        for (int c = 1; c < DC_FORMS; c++) if (votes[c] > votes[code]) code = c;
        if (votes[code] < 16) break;
        votes[code] = 0;
        const DcForm f = dc_form(code);
        int64_t saved = 0, kinds[DC_OFF + 2 * DC_NEAR] = {0};
        for (int i = 0; i < count; i++) {
            uint8_t t[DC_ROOM];
            int m = 0;
            const int kind = dc_kind(s[i].t, s[i].len, s[i].x, f, t, &m);
            kinds[kind]++;
            if ((kind == DC_ENOUGH || kind >= DC_OFF) && s[i].len - s[i].zeros > m) saved += s[i].len - s[i].zeros - m;
        }
        const int marks = kinds[DC_KEPT] > kinds[DC_ENOUGH];
        int64_t by[DC_MARKS] = {0};
        double bits = 0;
        for (int k = 0; k < DC_OFF + 2 * DC_NEAR; k++) by[dc_marks(k, marks)] += kinds[k];
        for (int k = 0; k < DC_MARKS; k++) if (by[k]) bits -= (double)by[k] * log2((double)by[k] / count);
        const double gain = 3.3 * (double)saved - 1.5 * bits;
        if (gain > best) { best = gain; *way = (DcWay){code, marks}; }
    }
    free(s);
    return best / 8 >= (double)bytes / 100 && best / 8 * (double)n / (double)bytes >= 32;
}
// The text with short numbers; to has room for 2 * n bytes. Returns its length.
static int64_t dc_shorten(const uint8_t *in, int64_t n, DcWay way, uint8_t mark, uint8_t *to) {
    const DcForm f = dc_form(way.code);
    int64_t o = 0;
    for (int64_t i = 0; i < n;) {
        if (!DC_IN[in[i]]) { to[o++] = in[i++]; continue; }
        int64_t end;
        DcNumber x;
        if (dc_read(in, n, i, &end, &x)) {
            uint8_t t[DC_ROOM];
            int m = 0;
            const int kind = dc_kind(in + i, (int)(end - i), x, f, t, &m);
            for (int k = dc_marks(kind, way.marks); k; k--) to[o++] = mark;
            if (kind == DC_ENOUGH || kind >= DC_OFF) { memcpy(to + o, t, (size_t)m); o += m; i = end; continue; }
        }
        memcpy(to + o, in + i, (size_t)(end - i)); o += end - i; i = end;
    }
    return o;
}
// And back. Returns whether that came to n bytes.
static int dc_lengthen(const uint8_t *in, int64_t m, DcWay way, uint8_t mark, uint8_t *to, int64_t n) {
    pthread_once(&dc_once, dc_tables);
    const DcForm f = dc_form(way.code);
    int64_t o = 0;
    for (int64_t i = 0; i < m;) {
        int marks = 0;
        while (i < m && in[i] == mark) { marks++; i++; }
        if (i >= m || marks >= DC_MARKS) return 0;
        if (!DC_IN[in[i]]) { if (marks || o >= n) return 0; to[o++] = in[i++]; continue; }
        int64_t end;
        DcNumber x;
        if (dc_read(in, m, i, &end, &x) && marks != !way.marks) {
            uint8_t t[DC_ROOM];
            DcFloat w = dc_float(x, f.wide);
            if (marks > 1) w = dc_step(w, marks - 2 + DC_OFF);
            const int len = dc_print(w, f, t);
            if (len) { if (o + len > n) return 0; memcpy(to + o, t, (size_t)len); o += len; i = end; continue; }
        }
        if (o + (end - i) > n) return 0;
        memcpy(to + o, in + i, (size_t)(end - i)); o += end - i; i = end;
    }
    return o == n;
}
