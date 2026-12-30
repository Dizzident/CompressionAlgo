// Bytes that a text spells out: base64 as in certificates, mail and pictures within pages, hexadecimal digits, and lists such as 0x1f, 0x8b, 0x08.
// A letter of base64 holds 6 bits of the bytes, so nothing in them lies where a predictor looks for it, and what is packed in them can't be opened.
// So the bytes are coded as what they are, apart from the text around them.
//
// A run is a row of symbols, 6 bits or a pair of digits each, with the same text between all of them, or none, and another one after every so many:
// the line break. All of that is found from the run itself. Only what comes out exactly when it is spelled again is taken.
//
// Text of 16 bits a character is the same thing the other way round: every second byte says next to nothing, and all that is made for text doesn't
// see that it is some. Such a run is written in UTF-8, each 16 bits as a character of its own, so any sequence comes back.
enum { SP_64, SP_LOWER, SP_UPPER, SP_WIDE, SP_WIDE_HIGH, SP_KINDS, SP_CHARS = 32, SP_GAP = 16, SP_AGAIN = 8, SP_LETTERS = 128, SP_PAIRS = 48, SP_BETWEEN = 8, SP_BREAK = 48, SP_NEXT = 32, SP_WIDTH = 16, SP_SHORT = 1 << 10 };
typedef struct {
    int64_t at, count, first, width;                         // where it begins; its symbols; those in the first line, and in each one after it
    int kind, between, breaks;                               // the lengths of the text between symbols and between lines
    uint8_t sep[SP_BETWEEN], line[SP_BREAK];
} SpRun;
static uint8_t SP_OF[SP_WIDE][256];                         // what a byte stands for, or 255
static char SP_AS[SP_WIDE][65] = {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", "0123456789abcdef", "0123456789ABCDEF"};
static uint8_t SP_ROWS[2][16] __attribute__((aligned(16)));       // the same for vectors of 32 bytes: for the lower half of a letter, a bit for each upper half
static uint8_t SP_SET[2][128] __attribute__((aligned(64)));  // 128 for the letters of base64, and for hexadecimal digits
static pthread_once_t sp_once = PTHREAD_ONCE_INIT;
static void sp_tables(void) {
    memset(SP_OF, 255, sizeof SP_OF);
    for (int k = 0; k < SP_WIDE; k++) for (int i = 0; SP_AS[k][i]; i++) { SP_OF[k][(uint8_t)SP_AS[k][i]] = (uint8_t)i; SP_SET[k > 0][(uint8_t)SP_AS[k][i]] = 128; }
    for (int k = 0; k < 2; k++) for (int v = 0; v < 128; v++) if (SP_SET[k][v]) SP_ROWS[k][v & 15] |= (uint8_t)(1 << (v >> 4));
}
static int sp_chars(int kind) { return kind == SP_64 ? 1 : 2; }
// How many symbols follow from p on, up to `most`; *end: where the last one ends.
static int64_t sp_take(const uint8_t *in, int64_t n, int64_t p, const SpRun *r, int64_t most, int64_t *end) {
    const uint8_t *const of = SP_OF[r->kind];
    int64_t c = 0;
    *end = p;
    if (r->kind == SP_64) { while (c < most && p < n && of[in[p]] < 64) { c++; p++; } *end = p; return c; }
    while (c < most && p + 2 <= n && (of[in[p]] | of[in[p + 1]]) < 16) {
        *end = p + 2; c++;
        p += 2 + r->between;
        if (p > n || memcmp(in + p - r->between, r->sep, (size_t)r->between)) break;
    }
    return c;
}
// The text between two lines, from e on: up to the last byte that is no symbol, with never more than two that are in between.
static int sp_break(const uint8_t *in, int64_t n, int64_t e, const SpRun *r) {
    if (r->between) {                                        // before the next pair that has the text between symbols after it
        for (int k = 1; k <= SP_BREAK && e + k + 2 + r->between <= n; k++) {
            const uint8_t *const p = in + e + k;
            if ((SP_OF[r->kind][p[0]] | SP_OF[r->kind][p[1]]) < 16 && SP_OF[r->kind][p[-1]] == 255 && !memcmp(p + 2, r->sep, (size_t)r->between)) return k;
        }
        return 0;
    }
    int last = -1, gap = 0;
    for (int k = 0; k < SP_BREAK - 1 && e + k < n; k++) {
        if (SP_OF[SP_64][in[e + k]] == 255) { last = k; gap = 0; } else if (++gap > 2) break;
    }
    return last < 0 ? 0 : last + 1 + (in[e + last] == '\\' && e + last + 1 < n);     // the letter after a backslash belongs to it
}
static void sp_single(SpRun *r) { r->first = r->count; r->width = 0; r->breaks = 0; memset(r->line, 0, SP_BREAK); }
// Reads the run whose first symbol is at p. Returns where it ends, or 0 if there is none that is worth it.
static int64_t sp_read(const uint8_t *in, int64_t n, int64_t p, SpRun *r) {
    int64_t end, e;
    r->at = p; r->width = 0; r->breaks = 0; memset(r->line, 0, SP_BREAK);
    r->first = r->count = sp_take(in, n, p, r, INT64_MAX, &end);
    if (r->first < 1) return 0;
    const int b = sp_break(in, n, end, r);
    if (b) {
        int64_t w = sp_take(in, n, end + b, r, INT64_MAX, &e);
        const int again = e + b <= n && !memcmp(in + e, in + end, (size_t)b);
        if (!again && w <= r->first) w = r->first;           // the last line
        if ((again || w == r->first) && (r->kind == SP_64 ? w >= SP_WIDTH && !(w % 4) && !(r->first % 4) : w >= 4)) {      // whole groups of 4 letters, so that bytes begin where lines do
            memcpy(r->line, in + end, (size_t)b);
            r->breaks = b; r->width = w;
            for (;;) {
                if (end + b > n || memcmp(in + end, r->line, (size_t)b)) break;
                const int64_t c = sp_take(in, n, end + b, r, w + 1, &e);
                if (c > w || !c) break;
                const int part = c < w && r->kind == SP_64 && (r->count + c) % 4 && !(e < n && in[e] == '=');     // perhaps the next word
                if (part) break;
                r->count += c; end = e;
                if (c < w) break;
            }
            if (r->count == r->first) sp_single(r);
        }
    }
    return end;
}
// The bits of the symbols; to has room for them. Returns the number of bytes, or -1 if the last symbol holds bits that aren't 0.
static int64_t sp_bytes(const uint8_t *in, const SpRun *r, uint8_t *to) {
    const uint8_t *const of = SP_OF[r->kind];
    int64_t p = r->at, o = 0, left = r->first;
    uint32_t bits = 0;
    int have = 0;
    for (int64_t c = 0; c < r->count; c++, left--) {
        if (!left) { p += r->breaks - r->between; left = r->width; }
        if (r->kind != SP_64) { to[o++] = (uint8_t)(of[in[p]] << 4 | of[in[p + 1]]); p += 2 + r->between; continue; }
        bits = bits << 6 | of[in[p++]]; have += 6;
        if (have >= 8) { have -= 8; to[o++] = (uint8_t)(bits >> have); }
    }
    return have && (bits & ((1u << have) - 1)) ? -1 : o;
}
static int64_t sp_size(const SpRun *r) { return r->kind == SP_64 ? r->count / 4 * 3 + (r->count % 4 ? r->count % 4 - 1 : 0) : r->count; }
static int64_t sp_length(const SpRun *r) {                   // of its text
    if (r->kind >= SP_WIDE) return 2 * r->count;
    const int64_t lines = r->count > r->first ? (r->count - r->first + r->width - 1) / r->width : 0;
    return r->count * sp_chars(r->kind) + (r->count - 1 - lines) * r->between + lines * r->breaks;
}
static void sp_spell(const uint8_t *b, const SpRun *r, uint8_t *to) {
    const char *const as = SP_AS[r->kind];
    int64_t left = r->first;
    uint32_t bits = 0;
    int have = 0;
    const int64_t size = sp_size(r);
    for (int64_t c = 0, i = 0; c < r->count; c++, left--) {
        if (!left) { memcpy(to, r->line, (size_t)r->breaks); to += r->breaks; left = r->width; }
        else if (c && r->between) { memcpy(to, r->sep, (size_t)r->between); to += r->between; }
        if (r->kind != SP_64) { *to++ = (uint8_t)as[b[i] >> 4]; *to++ = (uint8_t)as[b[i++] & 15]; continue; }
        if (have < 6) { bits = bits << 8 | (i < size ? b[i] : 0); i++; have += 8; }
        have -= 6; *to++ = (uint8_t)as[bits >> have & 63];
    }
}

// Is it what it looks like? Digits alone are numbers. Letters can also be a gene, a protein or names without spaces, whose letters are more regular
// than the bytes that they would stand for. In real base64 it is the other way round, or both are random. And the pixels of a plain area can all lie
// among the letters: then each third one is alike.
typedef struct { int count[3][64], bytes[256], letters, digits, n; } SpTally;     // letters: 6 bits each by their place mod 3; or pairs with hexadecimal letters
static double sp_entropy(const int *count, int kinds, double n) {      // with what so few make it seem less
    double h = 0;
    int some = 0;
    for (int k = 0; k < kinds; k++) if (count[k]) { h -= count[k] * log2(count[k] / n); some++; }
    return n > 0 ? h / n + (some - 1) * 0.7213475 / n : 0;
}
static void sp_look(const uint8_t *in, const SpRun *r, SpTally *y) {
    enum { LOOK = 1 << 12 };
    const uint8_t *const of = SP_OF[r->kind];
    int64_t p = r->at, left = r->first;
    uint32_t bits = 0;
    for (int n = 0; n < r->count && n < LOOK; n++, left--, y->n++) {
        if (!left) { p += r->breaks - r->between; left = r->width; }
        if (r->kind != SP_64) {
            const int large = (of[in[p]] > 9) + (of[in[p + 1]] > 9);
            y->letters += large > 0; y->digits += large < 2;
            p += 2 + r->between;
            continue;
        }
        const uint8_t v = of[in[p++]];
        y->count[n % 3][v]++;
        bits = bits << 6 | v;
        if ((n & 3) == 3) { y->bytes[bits >> 16 & 255]++; y->bytes[bits >> 8 & 255]++; y->bytes[bits & 255]++; }
    }
}
static int sp_likely(const SpTally *y, int kind) {
    if (kind != SP_64) return y->letters * 8 >= y->n && y->digits * 8 >= y->n;
    int all[64] = {0}, kinds = 0, large = 0, small = 0, digits = 0, bytes = 0;
    double third = 0;
    for (int k = 0; k < 3; k++) {
        int n = 0;
        for (int v = 0; v < 64; v++) { n += y->count[k][v]; all[v] += y->count[k][v]; }
        third += sp_entropy(y->count[k], 64, n) / 3;
    }
    for (int v = 0; v < 256; v++) bytes += y->bytes[v];
    for (int v = 0; v < 64; v++) { kinds += all[v] > 0; if (v < 26) large += all[v]; else if (v < 52) small += all[v]; else if (v < 62) digits += all[v]; }
    const double letters = sp_entropy(all, 64, y->n);
    return kinds >= 32 && digits * 64 > y->n && large * 32 > y->n && small * 32 > y->n && 0.75 * sp_entropy(y->bytes, 256, bytes) < letters + 0.1 && third > letters - 0.1 - 64.0 / y->n;
}
static int sp_alone(const uint8_t *in, const SpRun *r) { SpTally y = {{{0}}}; sp_look(in, r, &y); return sp_likely(&y, r->kind); }
// Which of 64 bytes are letters of base64, and which are hexadecimal digits.
static void sp_masks(const uint8_t *in, uint64_t *letters, uint64_t *digits) {
#ifdef MX_SIMD
    const __m512i x = _mm512_loadu_si512(in);
    const uint64_t low = ~(uint64_t)_mm512_movepi8_mask(x);
    *letters = low & _mm512_movepi8_mask(_mm512_permutex2var_epi8(_mm512_load_si512(SP_SET[0]), x, _mm512_load_si512(SP_SET[0] + 64)));
    *digits = low & _mm512_movepi8_mask(_mm512_permutex2var_epi8(_mm512_load_si512(SP_SET[1]), x, _mm512_load_si512(SP_SET[1] + 64)));
#elif defined MX_HALF
    const __m256i low = _mm256_set1_epi8(15), bit = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0)), none = _mm256_setzero_si256();
    const __m256i row0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)SP_ROWS[0])), row1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)SP_ROWS[1]));
    *letters = *digits = 0;
#pragma GCC unroll 2
    for (int k = 0; k < 64; k += 32) {
        const __m256i x = _mm256_loadu_si256((const __m256i *)(in + k)), a = _mm256_and_si256(x, low), b = _mm256_shuffle_epi8(bit, _mm256_and_si256(_mm256_srli_epi16(x, 4), low));
        *letters |= (uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(row0, a), b), none)) << k;
        *digits |= (uint64_t)(uint32_t)~_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(row1, a), b), none)) << k;
    }
#else
    *letters = *digits = 0;
    for (int k = 0; k < 64; k++) if (in[k] < 128) { *letters |= (uint64_t)(SP_SET[0][in[k]] >> 7) << k; *digits |= (uint64_t)(SP_SET[1][in[k]] >> 7) << k; }
#endif
}
// The next run from *i on, or 0; *i is where to look for another.
static int sp_find(const uint8_t *in, int64_t n, int64_t *i, SpRun *r) {
    const uint8_t *const of = SP_OF[SP_64];
    int64_t p = *i;                                          // before it all is done
    memset(r, 0, sizeof *r);
    for (int64_t q = p & ~63ll; q + 64 <= n;) {
        uint64_t letters, digits;
        sp_masks(in + q, &letters, &digits);
        if (q < p) { letters &= ~0ull << (p - q); digits &= ~0ull << (p - q); }
        int64_t a = -1, e;
        if (__builtin_expect((~letters - 0x0001000100010001ull) & letters & 0x8000800080008000ull, 0)) for (int k = 0; k < 64 && a < 0; k += 16) {       // 16 letters in a row: are there 32?
            if ((letters >> k & 0xffff) != 0xffff) continue;
            a = q + k; e = a + 16;
            while (a > p && of[in[a - 1]] < 64) a--;
            while (e < n && e < a + SP_NEXT && of[in[e]] < 64) e++;
            if (e < a + SP_NEXT) a = -1;
        }
        if (a >= 0) {
            if (a > p && in[a - 1] == '\\') a++;             // that of an escape
            r->kind = SP_64; r->between = 0;
            sp_take(in, n, a, r, INT64_MAX, &e);
            for (int k = SP_LOWER; k <= SP_UPPER && r->kind == SP_64; k++) {      // or are they digits?
                int64_t x = a;
                while (x < e && SP_OF[k][in[x]] < 16) x++;
                if (x == e && !((e - a) & 1)) r->kind = k;
            }
            const int64_t end = sp_read(in, n, a, r);
            if (end && r->count >= (r->kind != SP_64 ? SP_PAIRS : SP_LETTERS) && sp_alone(in, r)) { *i = end; return 1; }
            p = end > e ? end : e;                           // all of it: a protein in lines isn't read again from each line
            q = p & ~63ll;
            continue;
        }
        const uint64_t pairs = digits & digits >> 1 & ~(digits >> 2) & ~(digits << 1) & ~0ull >> 2;
        int64_t next = q + 64;
        if (__builtin_expect(_mm_popcnt_u64(pairs) >= 6, 0)) for (int per = 3; per <= 2 + SP_BETWEEN; per++) {      // a list: the same text again and again, with two digits between
            const uint64_t t = pairs & pairs >> per & pairs >> 2 * per;
            if (!t) continue;
            int64_t s = q + __builtin_ctzll(t);
            if (memcmp(in + s + 2, in + s + per + 2, (size_t)(per - 2)) || s + 3 * per > n || memcmp(in + s + 2, in + s + 2 * per + 2, (size_t)(per - 2))) continue;
            r->between = per - 2;
            memcpy(r->sep, in + s + 2, (size_t)r->between);
            #define SP_HEX(b) ((b) < 128 && SP_SET[1][b])
            const int64_t from = s;
            while (s - per >= p && s > from - 64 * per && SP_HEX(in[s - per]) && SP_HEX(in[s - per + 1]) && !memcmp(in + s - r->between, r->sep, (size_t)r->between)) s -= per;
            r->kind = SP_LOWER;
            for (int64_t x = s; x + 1 < n && x < s + 64 * per; x += per) if ((in[x] >= 'A' && in[x] <= 'F') || (in[x + 1] >= 'A' && in[x + 1] <= 'F')) { r->kind = SP_UPPER; break; }
            #undef SP_HEX
            const int64_t end = sp_read(in, n, s, r);
            if (end && r->count >= SP_PAIRS) {
                if (sp_alone(in, r)) { *i = end; return 1; }
                p = end; next = p & ~63ll;                   // a list, but of something else: on behind it
            }
            r->between = 0;
            memset(r->sep, 0, SP_BETWEEN);            // or the next run seems to be of another style
            break;
        }
        q = next;
    }
    *i = n;
    return 0;
}

// Leaves out letters at the end that aren't whole bytes, and says whether the run comes out as it was. b has room for its bytes, t for its text.
static int sp_exact(const uint8_t *in, SpRun *r, uint8_t *b, uint8_t *t) {
    if (r->kind == SP_64) {
        r->count -= r->count % 4 == 1;
        if (r->count <= r->first) sp_single(r);
        if (sp_bytes(in, r, b) < 0) { r->count -= r->count % 4; if (r->count <= r->first) sp_single(r); }
    }
    if (sp_bytes(in, r, b) != sp_size(r)) return 0;
    sp_spell(b, r, t);
    return !memcmp(t, in + r->at, (size_t)sp_length(r));
}
// ---- wide characters
static uint32_t sp_wide(const uint8_t *p, int kind) { return kind == SP_WIDE ? (uint32_t)(p[0] | p[1] << 8) : (uint32_t)(p[1] | p[0] << 8); }
static int64_t sp_narrow(const uint8_t *in, int64_t count, int kind, uint8_t *to) {        // to has room for 3 bytes each
    uint8_t *const from = to;
    for (int64_t i = 0; i < count; i++) {
        const uint32_t v = sp_wide(in + 2 * i, kind);
        if (v < 0x80) *to++ = (uint8_t)v;
        else if (v < 0x800) { *to++ = (uint8_t)(0xc0 | v >> 6); *to++ = (uint8_t)(0x80 | (v & 63)); }
        else { *to++ = (uint8_t)(0xe0 | v >> 12); *to++ = (uint8_t)(0x80 | (v >> 6 & 63)); *to++ = (uint8_t)(0x80 | (v & 63)); }
    }
    return to - from;
}
// And back; returns how many of the n bytes that took, or -1 if there were too few. What isn't UTF-8 gives something, but never reads or writes elsewhere.
static int64_t sp_widen(const uint8_t *b, int64_t n, int64_t count, int kind, uint8_t *to) {
    int64_t i = 0;
    for (int64_t c = 0; c < count; c++) {
        if (i >= n) return -1;
        uint32_t v = b[i++];
        if (v >= 0xe0) { if (i + 2 > n) return -1; v = (v & 15) << 12 | (b[i] & 63u) << 6 | (b[i + 1] & 63u); i += 2; }
        else if (v >= 0x80) { if (i + 1 > n) return -1; v = (v & 31) << 6 | (b[i] & 63u); i++; }
        to[2 * c + (kind != SP_WIDE)] = (uint8_t)v; to[2 * c + (kind == SP_WIDE)] = (uint8_t)(v >> 8);
    }
    return i;
}
// How far a row of characters goes on from p: few beyond those that UTF-8 writes in 2 bytes, and never two zeros in a row.
static int64_t sp_row(const uint8_t *in, int64_t n, int64_t p, int kind, int by) {
    int64_t good = 0;
    uint32_t bad = 0;                                        // which of the last 8 were large
    int zero = 0;
    for (int64_t c = 0;; c++) {
        const int64_t at = p + by * 2 * c;
        if (at < 0 || at + 2 > n) return good;
        const uint32_t v = sp_wide(in + at, kind);
        bad = (bad << 1 | (v >= 0x800)) & 255;
        if (__builtin_popcount(bad) > 2 || (!v && zero)) return good;
        zero = !v;
        if (v && v < 0x800) good = c + 1;
    }
}
// Is it text? Numbers have neither spaces nor so few signs of control.
static int sp_text(const uint8_t *in, int64_t count, int kind) {
    int64_t spaces = 0, control = 0, letters = 0, large = 0;
    const int64_t n = count < 1 << 12 ? count : 1 << 12;
    for (int64_t i = 0; i < n; i++) {
        const uint32_t v = sp_wide(in + 2 * i, kind);
        spaces += v == ' ' || v == '\n'; control += v < 32 && v != '\n' && v != '\r' && v != '\t'; letters += (v | 32) - 'a' < 26 || (v >= 0xc0 && v < 0x800); large += v >= 0x800;
    }
    return spaces * 64 >= n && control * 16 <= n && letters * 3 >= n && large * 16 <= n;
}
// How many characters to add from p on, where more rows of text follow, each after a break of a few: the zeros, lengths and flags between the texts of a
// program are written as characters too, so that all its messages are one run.
static int64_t sp_rows(const uint8_t *in, int64_t n, int64_t p, int kind, int by) {
    int64_t all = 0;
    for (int j = 0; j <= SP_GAP; j++) {
        const int64_t at = p + by * 2 * (all + j), last = at + by * 2 * (SP_AGAIN - 1);
        if (at < 0 || at + 2 > n || last < 0 || last + 2 > n) break;
        int letters = 0, few = 0;
        for (int k = 0; k < SP_AGAIN; k++) {
            const uint32_t v = sp_wide(in + at + by * 2 * k, kind);
            letters += (v | 32) - 'a' < 26 || (v >= 0xc0 && v < 0x800); few += v < 0x800 && v >= 32;
        }
        if (letters * 2 < SP_AGAIN || few < SP_AGAIN) continue;
        all += j + sp_row(in, n, at, kind, by);
        j = -1;
    }
    return all;
}
static int sp_find_wide(const uint8_t *in, int64_t n, int64_t *i, SpRun *r) {
    int64_t p = *i;
    memset(r, 0, sizeof *r);
    for (int64_t q = (p + 63) & ~63ll; q + 66 <= n;) {
        // how many bytes are the same as the one 2 before, of each half
        uint64_t same = 0, zeros = 0, blanks = 0;
#ifdef MX_SIMD
        const __m512i x = _mm512_loadu_si512(in + q);
        same = _mm512_cmpeq_epi8_mask(x, _mm512_loadu_si512(in + q + 2)); zeros = _mm512_testn_epi8_mask(x, x); blanks = _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8(' '));
#elif defined MX_HALF
#pragma GCC unroll 2
        for (int k = 0; k < 64; k += 32) {
            const __m256i x = _mm256_loadu_si256((const __m256i *)(in + q + k));
            #define WHERE(y) (uint64_t)(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) << k
            same |= WHERE(_mm256_loadu_si256((const __m256i *)(in + q + k + 2))); zeros |= WHERE(_mm256_setzero_si256()); blanks |= WHERE(_mm256_set1_epi8(' '));
            #undef WHERE
        }
#else
        for (int k = 0; k < 64; k++) { same |= (uint64_t)(in[q + k] == in[q + k + 2]) << k; zeros |= (uint64_t)!in[q + k] << k; blanks |= (uint64_t)(in[q + k] == ' ') << k; }
#endif
        if (__builtin_expect(!((blanks & zeros >> 1) | (zeros & blanks >> 1)), 1)) { q += 64; continue; }       // not even one space: samples of a picture or a sound
        const int even = (int)_mm_popcnt_u64(same & 0x5555555555555555ull), odd = (int)_mm_popcnt_u64(same) - even;
        if (__builtin_expect((even < 22 || odd > 12) && (odd < 22 || even > 12), 1)) { q += 64; continue; }
        // the byte that stays is the high one, in front of the other or behind it
        int64_t best = 0, end = 0;
        for (int kind = SP_WIDE; kind <= SP_WIDE_HIGH; kind++) {
            const int64_t at = q + ((odd > even) != (kind == SP_WIDE)), from = p + ((at - p) & 1);
            int64_t back = at - from > 1 << 16 ? 1 << 15 : (at - from) / 2;
            const int64_t before = back ? sp_row(in + at - 2 * back, 2 * back, 2 * back - 2, kind, -1) : 0, a = at - 2 * before, count = before + sp_row(in, n, at, kind, 1);
            int64_t spaces = 0;
            for (int64_t c = 0; c < count && c < 1 << 10; c++) spaces += sp_wide(in + a + 2 * c, kind) == ' ';
            if (a + 2 * count > end) end = a + 2 * count;
            if (count >= SP_CHARS && spaces > best && sp_text(in + a, count, kind)) { best = spaces; r->kind = kind; r->at = a; r->count = count; }
        }
        if (best) {
            int64_t room = (r->at - p) / 2;
            if (room > 1 << 15) room = 1 << 15;
            const int64_t before = sp_rows(in + r->at - 2 * room, 2 * room, 2 * room - 2, r->kind, -1);
            r->count += before + sp_rows(in, n, r->at + 2 * r->count, r->kind, 1);
            r->at -= 2 * before;
            r->first = r->count &= ~1ll;                     // whole groups of 4 bytes, so that what is left stays aligned
            *i = r->at + 2 * r->count;
            return 1;
        }
        if (end > p) p = end;
        q = q + 64 > end ? q + 64 : (end + 63) & ~63ll;
    }
    *i = n;
    return 0;
}

// Can it be a run at all, whose text isn't longer than n?
static int sp_sound(const SpRun *r, int64_t n) {
    return r->first >= 1 && r->count >= r->first && r->count <= n && (r->kind < SP_WIDE || r->count == r->first) && (r->count == r->first || (r->breaks && r->width >= 1 && r->width <= n)) && sp_length(r) <= n;
}

static void sp_note(DfPredictor *m, Coder *c, SpRun *r, const SpRun *was, int64_t *gap) {
    *gap = (int64_t)df_num(m, c, 0, (uint64_t)*gap);
    if (!df_flag(m, c, 0, r->kind == was->kind && r->between == was->between && !memcmp(r->sep, was->sep, SP_BETWEEN) && r->breaks == was->breaks && r->width == was->width && !memcmp(r->line, was->line, SP_BREAK))) {
        r->kind = (int)df_num(m, c, 1, (uint64_t)r->kind);
        r->between = (int)df_num(m, c, 2, (uint64_t)r->between);
        r->breaks = (int)df_num(m, c, 2, (uint64_t)r->breaks);
        r->width = (int64_t)df_num(m, c, 3, (uint64_t)r->width);
        must(r->kind >= 0 && r->kind < SP_KINDS && r->between >= 0 && r->between <= SP_BETWEEN && r->breaks >= 0 && r->breaks <= SP_BREAK);
        for (int k = 0; k < r->between; k++) r->sep[k] = (uint8_t)df_num(m, c, 4, r->sep[k]);
        for (int k = 0; k < r->breaks; k++) r->line[k] = (uint8_t)df_num(m, c, 4, r->line[k]);
    } else if (c->dec) { const SpRun z = *was; r->kind = z.kind; r->between = z.between; r->breaks = z.breaks; r->width = z.width; memcpy(r->sep, z.sep, SP_BETWEEN); memcpy(r->line, z.line, SP_BREAK); }
    if (df_flag(m, c, 1, r->breaks > 0)) {
        if (df_flag(m, c, 2, r->first == r->width)) r->first = r->width; else r->first = (int64_t)df_num(m, c, 5, (uint64_t)r->first);
        const int64_t more = (int64_t)df_num(m, c, 6, (uint64_t)(r->count - r->first));
        if (c->dec) must(r->first >= 0 && more >= 0 && more <= INT64_MAX - r->first);
        r->count = r->first + more;
    } else r->first = r->count = (int64_t)df_num(m, c, 7, (uint64_t)r->count);
}
