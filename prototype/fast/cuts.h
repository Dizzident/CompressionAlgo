// cuts.h: where a block of binary data is better packed as several, one after the other (pieces.h).
//
// A program holds code, tables, names and constants, and each wants another path, other marks for its addresses, or another list of contexts. As one block they get one
// of each. A cut pays where two sets of counts say the bytes on both sides more briefly than one does, by more than what is lost: strings that occur on both sides have
// to be learned twice. Both are known for all cuts after one pass: how often each byte occurs in each of up to 256 stretches, and for each string of 4 bytes, and of 16, the
// stretch where it was seen last. A string whose last place lies before a cut and the next one after it is a tie, and costs CU_TIE or CU_LONG bits.
// Whole numbers only, so that every build decides alike. Whoever restores needs none of this.
#ifndef CU_EACH
#define CU_EACH (3 << 20)         // bytes for each cut, at least: a piece more is a search for its path more
#define CU_SURE (64 << 10)        // bytes that a cut has to save, by the counts. (A build for tests sets both lower.)
#endif
enum {
    CU_MOST = 24, CU_K = 256, CU_STEP = 4096,
    CU_TIE = 12, CU_LONG = 12,    // bits that a string of 4 bytes, and one of 16, is worth where it was seen. In what repeats at length, one begins at each byte
    CU_FEWER = 4,                 // of the strings, one in so many is looked at, and in long data one in more
    CU_HASH = 15, CU_LONGHASH = 18,
    CU_HEAD = 1024, CU_TAIL = 64, // bytes that a cut stays away from what looks like a packed stream
    CU_ONE = 16,                  // parts of a bit
};
// CU_ONE * log2 of G(n + 1/16) / G(1/16) and of G(n + 16) / G(16): what n bytes of one value, and n in all, take when each is guessed by the counts so far.
// Each n up to CU_NEAR, then every 64th.
enum { CU_NEAR = 1 << 12, CU_FAR = CU_STEP * CU_K / 64 + 2 };
static int32_t cu_near[2][CU_NEAR], cu_far[2][CU_FAR];
static pthread_once_t cu_once = PTHREAD_ONCE_INIT;
static void cu_tables(void) {
    for (int t = 0; t < 2; t++) {
        const double a = t ? 16. : 1. / 16;
        int sign;
        const double none = lgamma_r(a, &sign);
        for (int i = 0; i < CU_NEAR; i++) cu_near[t][i] = (int32_t)((lgamma_r(i + a, &sign) - none) * (CU_ONE / M_LN2));
        for (int i = 0; i < CU_FAR; i++) cu_far[t][i] = (int32_t)((lgamma_r(i * 64. + a, &sign) - none) * (CU_ONE / M_LN2));
    }
}
static inline int32_t cu_log(int t, int32_t n) {
    const int32_t far = cu_far[t][n >> 6], next = cu_far[t][(n >> 6) + 1];
    return n < CU_NEAR ? cu_near[t][n & (CU_NEAR - 1)] : far + ((next - far) * (n & 63) >> 6);
}
typedef struct { int from, to, at; int64_t whole, left, right; } CuPart;       // stretches from .. to, and the best cut within
// What a stretch takes: to[c] - from[c] bytes of the value c, `all` in total.
static int64_t cu_takes(const int32_t *from, const int32_t *to, int64_t all) {
    int64_t own = 0;
#if defined __AVX512F__ && !defined DC_PLAIN
    __m512i sum = _mm512_setzero_si512();                    // of 256 numbers below 2^26, at most: they are parts of `all`, whose own is below 2^30
    for (int c = 0; c < 256; c += 16) {
        const __m512i n = _mm512_sub_epi32(_mm512_loadu_si512(to + c), _mm512_loadu_si512(from + c)), at = _mm512_srli_epi32(n, 6);
        const __mmask16 far = _mm512_cmpge_epi32_mask(n, _mm512_set1_epi32(CU_NEAR));
        __m512i v = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), ~far, n, cu_near[0], 4);
        if (far) {
            const __m512i one = _mm512_mask_i32gather_epi32(v, far, at, cu_far[0], 4), two = _mm512_mask_i32gather_epi32(v, far, at, cu_far[0] + 1, 4);
            v = _mm512_mask_add_epi32(v, far, one, _mm512_srai_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(two, one), _mm512_and_si512(n, _mm512_set1_epi32(63))), 6));
        }
        sum = _mm512_add_epi32(sum, v);
    }
    own = _mm512_reduce_add_epi32(sum);
#elif defined __AVX2__ && !defined DC_PLAIN
    __m256i sum = _mm256_setzero_si256();
    for (int c = 0; c < 256; c += 8) {
        const __m256i n = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(to + c)), _mm256_loadu_si256((const __m256i *)(from + c)));
        const __m256i far = _mm256_cmpgt_epi32(n, _mm256_set1_epi32(CU_NEAR - 1));
        const __m256i v = _mm256_i32gather_epi32(cu_near[0], _mm256_andnot_si256(far, n), 4);
        if (_mm256_movemask_epi8(far)) for (int k = 0; k < 8; k++) { const int32_t m = to[c + k] - from[c + k]; if (m >= CU_NEAR) own += cu_log(0, m); }
        sum = _mm256_add_epi32(sum, v);
    }
    int32_t part[8];
    _mm256_storeu_si256((__m256i *)part, sum);
    for (int k = 0; k < 8; k++) own += part[k];
#else
    for (int c = 0; c < 256; c++) own += cu_log(0, to[c] - from[c]);
#endif
    return cu_log(1, (int32_t)all) - own;
}
// The best cut of a part, if any: count[k] has the counts of all stretches before k.
static void cu_split(const int32_t (*count)[256], const int32_t *ties, const uint8_t *noise, CuPart *p) {
    int64_t best = p->whole;
    p->at = 0;
    for (int k = p->from + 1; k < p->to; k++) if (!noise[k - 1] || !noise[k]) {
        const int64_t left = cu_takes(count[p->from], count[k], (int64_t)(k - p->from) * CU_STEP), right = cu_takes(count[k], count[p->to], (int64_t)(p->to - k) * CU_STEP), takes = left + right + (int64_t)ties[k] * CU_FEWER * CU_ONE;
        if (takes < best) { best = takes; p->at = k; p->left = left; p->right = right; }
    }
    p->whole = p->whole - best;                              // from here on: what the cut saves
}
// Numbers that were measured: the differences between neighbors take less than the bytes do. How often each occurs may change from place to place, but one predictor of
// numbers suits all of it. In programs the differences take more.
static int cu_smooth(const uint8_t *in, int64_t step, int K) {
    enum { LOOKED = 1024 };
    static const int32_t none[256];
    int64_t raw = 0;
    for (int d = 0; d <= 4; d++) {
        int32_t count[256] = {0};
        for (int k = 0; k < K; k++) {
            const uint8_t *const p = in + k * step;
            if (d) for (int i = d; i < LOOKED; i++) count[(uint8_t)(p[i] - p[i - d])]++;
            else for (int i = 0; i < LOOKED; i++) count[p[i]]++;
        }
        const int64_t takes = cu_takes(none, count, (int64_t)K * (LOOKED - d));
        if (!d) raw = takes; else if (takes * 100 < raw * 95) return 1;
    }
    return 0;
}
// Counts the ties, by where they begin and end. Not all strings are looked at, but one of so many, and which ones is told by what is in them: of a string, all places or
// none. Taken by place instead, the repeats of a table went unseen, and a library took twice as much.
static inline void cu_tie(uint32_t *last, int bits, uint32_t h, int k, int32_t *ties, int takes) {
    const uint32_t is = h << bits | (uint32_t)(k + 1);       // the string's other bits and its stretch, from 1 on
    uint32_t *const e = &last[h >> (32 - bits)];
    if (*e && (*e ^ is) >> 9 == 0) { ties[*e & 511] += takes; ties[k + 1] -= takes; }
    *e = is;
}
static void cu_ties(const uint8_t *in, int64_t n, int64_t step, int K, int32_t *ties) {
    typedef uint32_t Words __attribute__((vector_size(64)));
    const uint32_t some = (uint32_t)(step / CU_STEP * CU_FEWER), most = UINT32_MAX / some;
    uint32_t *const last = got(calloc(((size_t)1 << CU_HASH) + ((size_t)1 << CU_LONGHASH), sizeof *last)), *const far = last + (1 << CU_HASH);
    for (int k = 0; k < K; k++) {
        const int64_t end = k == K - 1 ? n - 79 : (k + 1) * step;
        for (int64_t i = k * step; i < end; i += 64) for (int j = 0; j < 4; j++) {
            Words v[4], h, l;
            for (int q = 0; q < 4; q++) memcpy(&v[q], in + i + j + 4 * q, sizeof v[q]);
            h = v[0] * 0x9E3779B1u;
            l = ((h ^ h >> 15) + v[1]) * 0x85EBCA6Bu; l = ((l ^ l >> 13) + v[2]) * 0xC2B2AE35u; l = ((l ^ l >> 16) + v[3]) * 0x27D4EB2Fu;
            for (uint32_t left = r2a_upto(&h, most); left; left &= left - 1) cu_tie(last, CU_HASH, h[__builtin_ctz(left)] * some, k, ties, CU_TIE);
            for (uint32_t left = r2a_upto(&l, most); left; left &= left - 1) cu_tie(far, CU_LONGHASH, l[__builtin_ctz(left)] * some, k, ties, CU_LONG);
        }
    }
    free(last);
    ties[0] = 0;
}
// Where between the stretches before and after a cut the bytes change: up to there, those on the left tell them best, and those on the right after it.
static int64_t cu_border(const uint8_t *in, const int32_t *from, const int32_t *at, const int32_t *to, int64_t step, int k) {
    int64_t all[2] = {0}, sum = 0, most = 0, best = (k - 1) * step;
    int32_t more[256];                                       // what a byte takes more by the counts on the right than by those on the left
    for (int c = 0; c < 256; c++) { all[0] += at[c] - from[c]; all[1] += to[c] - at[c]; }
    for (int c = 0; c < 256; c++) more[c] = (int32_t)(CU_ONE * (log2((at[c] - from[c] + 1. / 16) / (double)(all[0] + 16)) - log2((to[c] - at[c] + 1. / 16) / (double)(all[1] + 16))));
    for (int64_t i = (k - 1) * step; i < (k + 1) * step; i += 16) {
        if (sum > most) { most = sum; best = i; }
        for (int j = 0; j < 16; j++) sum += more[in[i + j]];
    }
    return best > (k - 1) * step ? best : k * step;
}
// A cut next to a packed stream keeps off it: a stream that lacks its first or last bytes, or what stands before it, isn't opened any more. One archive took 23% more for 6 bytes.
static int64_t cu_clear(int64_t at, const uint8_t *noise, int k, int K) {
    if (noise[k] || (k + 1 < K && noise[k + 1])) return at > 2 * CU_HEAD ? at - CU_HEAD : at;
    return noise[k - 1] ? at + CU_TAIL : at;
}
// Pieces are packed and restored one after the other, and in each one thread alone begins (LN_FIRST). So with many threads a cut makes the file smaller but slower: a program of 6 MB took
// 40% longer on 8. This is how long m bytes take, in bytes for one thread. All cuts together may add a tenth. On one thread they add nothing, as in a large archive, whose blocks have one each.
static int64_t cu_lasts(int64_t m) {
    if (m < LN_SPLIT || g_threads < 2) return m;
    const int64_t first = least(LN_FIRSTMOST, m / LN_FIRST < LN_PART ? LN_PART : m / LN_FIRST);
    return first + (m - first) / g_threads;
}
// Cuts of the n bytes, in order. Returns how many.
static int cu_find(const uint8_t *in, int64_t n, int64_t *cut) {
    if (n < CU_EACH || looks_like_text(in, n)) return 0;
    pthread_once(&cu_once, cu_tables);
    int64_t step = CU_STEP;
    while (n / step > CU_K) step *= 2;
    const int K = (int)(n / step);                           // of each stretch, CU_STEP bytes are looked at. What is left over belongs to the last
    if (cu_smooth(in, step, K)) return 0;
    int32_t (*const count)[256] = got(calloc((size_t)K + 1, sizeof *count)), ties[CU_K + 2] = {0};
    for (int k = 0; k < K; k++) {
        const uint8_t *const p = in + k * step;
        memcpy(count[k + 1], count[k], sizeof *count);
        for (int i = 0; i < CU_STEP; i++) count[k + 1][p[i]]++;
    }
    cu_ties(in, n, step, K, ties);
    for (int k = 1; k <= K; k++) ties[k] += ties[k - 1];     // [k]: across a cut before stretch k
    // Packed streams look like noise. One that is cut may not be opened any more, and an archive took more than twice as much. So noise isn't cut from noise.
    uint8_t noise[CU_K];
    for (int k = 0; k < K; k++) noise[k] = cu_takes(count[k], count[k + 1], CU_STEP) > CU_STEP * 8 * CU_ONE / 20 * 19;
    CuPart part[CU_MOST + 1];
    int parts = 1, cuts = 0;
    const int64_t may_last = cu_lasts(n) / 10 * 11;
    int64_t lasts = cu_lasts(n);
    part[0] = (CuPart){0, K};
    part[0].whole = cu_takes(count[0], count[K], (int64_t)K * CU_STEP);
    cu_split(count, ties, noise, &part[0]);
    while (parts <= CU_MOST) {
        int b = 0;
        for (int i = 1; i < parts; i++) if (part[i].whole > part[b].whole) b = i;
        const CuPart p = part[b];
        if (!p.at || p.whole * (step / CU_STEP) <= (int64_t)CU_SURE * 8 * CU_ONE) break;
        const int64_t left = (int64_t)(p.at - p.from) * step, right = p.to == K ? n - p.at * step : (int64_t)(p.to - p.at) * step, more = cu_lasts(left) + cu_lasts(right) - cu_lasts(left + right);
        if (lasts + more > may_last) { part[b].whole = 0; continue; }          // another cut may be cheaper
        lasts += more;
        part[b] = (CuPart){p.from, p.at, 0, p.left}; part[parts] = (CuPart){p.at, p.to, 0, p.right};
        cu_split(count, ties, noise, &part[b]); cu_split(count, ties, noise, &part[parts]);
        parts++;
        const int64_t at = cu_clear(cu_border(in, count[p.from], count[p.at], count[p.to], step, p.at), noise, p.at, K);
        int i = cuts++;
        for (; i && cut[i - 1] > at; i--) cut[i] = cut[i - 1];
        cut[i] = at;
        if (cuts >= CU_MOST || cuts >= n / CU_EACH) break;
    }
    free(count);
    return cuts;
}
static __thread int g_cuts;                                  // what compress_body() found when it ended at the first of these: where the others are
static __thread int64_t g_cut[CU_MOST];
static __thread int g_whole;                                 // a piece that such a cut has made: it isn't cut again
