// A fast engine: it reads the content, picks a way to code it, and codes it on many threads.
//
//   ./fetch.sh
//   cc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -Ilib/libsais/include fast.c lib/libsais/src/libsais.c -o fast -lzstd -lm
//   ./fast c IN OUT          compress
//   ./fast c IN OUT 700M     the same into parts of that size at most: OUT.001, OUT.002, ..
//   ./fast d IN OUT          decompress. IN may also be the first part, or the name without its number
//   ./fast bench FILE...     both, in memory, on all threads, with the round trip checked
//   ./fast bench1 FILE...    the same on one thread
//   ./fast batch T FILE...   all files at once, T at a time, each on one thread: the throughput
//
// Paths, chosen by trying them on a sample, never by a file's name or format:
//   numbers  words of w bytes in c channels: linear prediction refit per block, a sign-sign LMS
//            stage, and an adaptive coder for the residuals
//   grid     rows of pixels: a median predictor with bias correction, residuals coded by context
//   bwt      the Burrows-Wheeler transform, then a rank and context-mixing coder (bwtcm.h)
//   bytes    the last bytes foretell the next one (lastcm.h)
//   repeats  what is noise but for its repeats, such as packed files (repeats.h)
// Every path splits its work into independent segments, which run on their own threads.
// A product and a sum may be rounded once or twice, as the processor has it and the compiler likes. Both sides have to compute the same, whatever they were built for, so: always twice.
// It costs nothing: packing took 2.8% fewer cycles so. What is meant to be rounded once says fma().
#pragma GCC optimize ("fp-contract=off")
#ifdef __clang__
#pragma clang fp contract(off)
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
// Switches for experiments, read from the environment only in a build with -DFAST_SWITCHES.
#ifdef FAST_SWITCHES
#define SWITCH(name) getenv(name)
#else
#define SWITCH(name) ((const char *)0)
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zstd.h>

#include "mix8.h"
#include "bwtcm.h"
#include "coder.h"
#include "reccm.h"
#include "dc.h"
#include "token.h"
#include "lastcm.h"
#include "bitcm.h"
#include "asked.h"
#include "few.h"
#include "lattice.h"
#include "undeflate.h"
#include "unlzw.h"
#include "unbzip.h"
#include "rel2abs.h"
#include "jumps.h"
#include "links.h"
#include "decimals.h"
#include "spelled.h"
#include "filters.h"
#include "fields.h"
#ifndef R2A_ALSO
#define R2A_ALSO (depth < 4 && bytes)
#endif
#ifndef JP_ALSO
#define JP_ALSO 1
#endif
#include "numtext.h"
#include "counters.h"
#include "libsais.h"

#define MAXJOBS 64
enum { PATH_STORE = 0, PATH_BYTES = 1, PATH_NUM = 2, PATH_GRID = 3, PATH_BWT = 4, PATH_TEXT = 5, PATH_CM = 6, PATH_OPEN = 7, PATH_REL = 8, PATH_DIFF = 9, PATH_CHAIN = 10, PATH_WORDS = 11, PATH_FEW = 12, PATH_WRAP = 13, PATH_BITS = 14, PATH_UNIT = 15, PATH_TURN = 16, PATH_TOKENS = 17, PATH_RANKS = 18, PATH_JUMPS = 19, PATH_LINKS = 20, PATH_DECIMALS = 21, PATH_SPELLED = 22, PATH_PIECES = 23, PATH_COSINES = 24, PATH_MIDDLE = 25, PATH_CUT = 26, PATH_VIDEO = 27, PATH_SORTED = 28, PATH_POINTS = 29, PATH_ASKED = 30, PATH_VECTORS = 31, PATH_CORNERS = 32, PATH_COUNTERS = 33, PATH_CALIBRATED = 34 };
static const char *PATH_NAMES[] = {"store", "bytes", "numbers", "grid", "bwt", "text", "records", "streams unpacked", "places", "differences", "chained records", "words", "few values", "unwrapped", "rows of bits", "hidden units", "words turned", "tokens", "ranks", "places in words", "linked records", "decimals", "spelled bytes", "pieces", "pictures of cosines", "from the middle of a stream", "cut where streams end", "video", "sorted blocks", "pictures of points", "few colors", "vectors of length 1", "corners of triangles", "numbers by place", "calibrated"};
static int g_threads = 1;   // threads for one file
static inline int64_t least(int64_t a, int64_t b) { return a < b ? a : b; }
// For sorting, whose threads wait for each other very often: with as many as the processor has, on one that also runs other programs, one of them is
// always waiting for its turn, and sorting took eight times as long.
static int sort_threads(void) { return g_threads < 8 ? g_threads : 8; }
#define ZSTD_LEVEL 7

// ---------------------------------------------------------------- buffers
typedef struct {
    uint8_t *p;
    int64_t n, cap;
} Buf;

static void put(Buf *b, const void *src, int64_t n) {
    if (!n) return;
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 1024;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, src, n);
    b->n += n;
}
static void put_u64(Buf *b, uint64_t v) {  // a varint
    uint8_t t[10];
    int k = 0;
    do { t[k++] = (uint8_t)((v & 127) | (v > 127 ? 128 : 0)); v >>= 7; } while (v);
    put(b, t, k);
}
typedef struct {
    const uint8_t *p;
    int64_t n, i;
} Rd;
static uint64_t get_u64(Rd *r) {
    uint64_t v = 0;
    int s = 0;
    while (r->i < r->n && s < 64) {
        uint8_t c = r->p[r->i++];
        v |= (uint64_t)(c & 127) << s;
        s += 7;
        if (!(c & 128)) break;
    }
    return v;
}
// The same, but anything outside lo..hi is damage; and the next `size` bytes, which have to be there.
static int64_t get_in(Rd *r, int64_t lo, int64_t hi) {
    const int64_t v = (int64_t)get_u64(r);
    must(v >= lo && v <= hi);
    return v;
}
static const uint8_t *get_bytes(Rd *r, int64_t size) {
    must(size >= 0 && size <= r->n - r->i);
    r->i += size;
    return r->p + r->i - size;
}

static inline int64_t wrap(int64_t v, int bits) {
    if (bits >= 64) return v;
    int64_t m = (int64_t)1 << bits;
    v &= m - 1;
    return v >= m / 2 ? v - m : v;
}

// The threads that help know what the one that calls them is doing: else it would depend on who gets the work which coder takes it.
static void run_one(void *(*fn)(void *), void *arg, int trial) {
    const int before = g_trial;
    g_trial = trial;
    fn(arg);
    g_trial = before;
}
static void run_all(void *(*fn)(void *), void *args, size_t size, int n) {
    const int trial = g_trial;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int i = 0; i < n; i++) run_one(fn, (char *)args + i * size, trial);
}

// ---------------------------------------------------------------- bytes
// How long the bytes get by their repeats and how often each comes, for trials: zstd is quick to say it. Nothing of it is ever written.
static void bytes_measure(const uint8_t *in, int64_t n, Buf *out) {
    const size_t cap = ZSTD_compressBound((size_t)n);
    uint8_t *const tmp = got(malloc(cap));
    const size_t z = ZSTD_compress(tmp, cap, in, (size_t)n, ZSTD_LEVEL);
    put_u64(out, z);
    put(out, tmp, (int64_t)z);
    free(tmp);
}

// ---------------------------------------------------------------- bwt
typedef struct {
    uint8_t *x;              // the segment of the transform
    int64_t n;
    uint8_t *buf;            // when packing, the job makes it, and whoever takes it frees it
    int64_t size;
    int dec;
    const Tree *tree;
    int dc;                  // coded by distance coding (dc.h), not by ranks
    int bad;                 // set if there was too little to decode from
} BwtJob;

static void *bwt_job(void *a) {
    BwtJob *j = a;
    if (j->dc) {
        DC *d = dc_new();
        Coder c;
        if (j->dec) coder_init_dec(&c, j->buf, j->size);
        else coder_init_enc(&c, 2 * j->n);
        dc_code(d, &c, j->x, j->n);
        j->bad = coder_over(&c);
        if (!j->dec) { j->size = coder_finish(&c); j->buf = c.out; }
        dc_free(d);
        return NULL;
    }
    Rank *m = malloc(sizeof *m);
    rank_init(m);
    m->tree = j->tree;
    Coder c;
    if (j->dec) coder_init_dec(&c, j->buf, j->size);
    else coder_init_enc(&c, 2 * j->n);
    rank_code(m, &c, j->x, j->n);
    j->bad = coder_over(&c);
    if (!j->dec) { j->size = coder_finish(&c); j->buf = c.out; }
    free(m);
    return NULL;
}

// Two segments on one thread, in turn.
static void *bwt_job2(void *a) {
    BwtJob *j = a;
    if (j[0].dc || j[1].dc) {
        bwt_job(&j[0]);
        bwt_job(&j[1]);
        return NULL;
    }
    Rank *m = malloc(2 * sizeof *m);
    rank_init(&m[0]);
    rank_init(&m[1]);
    m[0].tree = j[0].tree;
    m[1].tree = j[1].tree;
    Coder c[2];
    for (int k = 0; k < 2; k++) {
        if (j[k].dec) coder_init_dec(&c[k], j[k].buf, j[k].size);
        else coder_init_enc(&c[k], 2 * j[k].n);
    }
    rank_code2(&m[0], &c[0], j[0].x, j[0].n, &m[1], &c[1], j[1].x, j[1].n);
    for (int k = 0; k < 2; k++) { j[k].bad = coder_over(&c[k]); if (!j[k].dec) { j[k].size = coder_finish(&c[k]); j[k].buf = c[k].out; } }
    free(m);
    return NULL;
}

// Codes the segments: two to a thread when there are more segments than threads.
static void bwt_run(BwtJob *jobs, int S) {
    if (S >= 2 * g_threads && S % 2 == 0) {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int i = 0; i < S / 2; i++) bwt_job2(&jobs[2 * i]);
    } else {
        run_all(bwt_job, jobs, sizeof *jobs, S);
    }
}

// Segments of the transform to code apart. The transform puts alike contexts side by side, so a predictor
// that starts afresh loses little: 4 segments of a MiB cost 0.3% against 1, and 16 cost 1%.
static int bwt_segments(int64_t n) {
    int64_t s = n >> 20;
    return s < 1 ? 1 : s > 16 ? 16 : (int)s;
}

double g_bwt_s[2];
static double now(void);
// The code lengths of the tree, each coded in the context of the one before.
static void tree_put(const uint8_t *len, Buf *out) {
    Res *r = malloc(sizeof *r);
    res_init(r);
    Coder c;
    coder_init_enc(&c, 1024);
    for (int i = 0, prev = 0; i < 256; i++) { res_code(r, &c, prev, len[i]); prev = len[i]; }
    int64_t size = coder_finish(&c);
    put_u64(out, size);
    put(out, c.out, size);
    free(c.out); free(r);
}

static void tree_get(Rd *rd, uint8_t *len) {
    int64_t size = get_u64(rd);
    Res *r = malloc(sizeof *r);
    res_init(r);
    Coder c;
    coder_init_dec(&c, get_bytes(rd, size), size);
    for (int i = 0, prev = 0; i < 256; i++) {
        uint32_t v = res_code(r, &c, prev, 0);
        len[i] = (uint8_t)(v > TREE_MAXLEN ? 0 : v);
        prev = len[i];
    }
    free(r);
    // The codes must fill the tree: 2^-len add up to 1, unless there is only one byte, whose code is as long as 1, or none.
    int64_t sum = 0, some = 0;
    for (int i = 0; i < 256; i++) if (len[i]) { sum += (int64_t)1 << (TREE_MAXLEN - len[i]); some++; }
    must(sum == (int64_t)1 << TREE_MAXLEN || !some || (some == 1 && sum == (int64_t)1 << (TREE_MAXLEN - 1)));
}

#ifndef TREE_MAX_AVG
#define TREE_MAX_AVG 650   // hundredths of a decision a byte
#endif

// Which coder for the transform t: distance coding, unless ranks code samples of it in less than
// 4/5 of its size. A small transform is its own sample. Distance coding was smaller on every
// whole dataset that takes this path but one (sum, +0.8%), yet on 8K samples, where its predictors
// have learned less, it lost on three of them by up to 14%. Ranks win by far where the bytes
// before predict the next byte, as in the plain transform of kennedy.xls (distance coding +65%).
#ifndef DC_SAMPLE
#define DC_SAMPLE 8192
#endif
// Set while analysis codes windows, which are only measured: the bwt path takes distance coding
// unasked, and the numbers path its plain residual coder.
static int bwt_choose(const uint8_t *t, int64_t n, int S, int64_t per, const Tree *tree) {
    if (getenv("FAST_DC")) return atoi(getenv("FAST_DC"));
    if (g_trial) return 1;
    int64_t at[2] = {0, (S / 2) * per}, len[2];
    int k = n <= 2 * DC_SAMPLE ? 1 : 2;
    if (k == 1) len[0] = n;
    else for (int i = 0; i < 2; i++) len[i] = at[i] + DC_SAMPLE <= n ? DC_SAMPLE : n - at[i];
    int64_t size[2] = {0, 0};
    uint8_t *x = malloc((size_t)(k == 1 ? n : DC_SAMPLE) + 1);
    for (int i = 0; i < k; i++)
        for (int coder = 0; coder < 2; coder++) {
            memcpy(x, t + at[i], (size_t)len[i]);
            BwtJob j = {x, len[i], NULL, 0, 0, tree, coder};
            bwt_job(&j);
            size[coder] += j.size;
            free(j.buf);
        }
    free(x);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "choose: n %lld ranks %lld dc %lld\n", (long long)n, (long long)size[0], (long long)size[1]);
    return size[1] * 4 <= size[0] * 5 + 64;   // 16 bytes say nothing: the samples may be all but empty
}

static void bwt_encode_raw(const uint8_t *in, int64_t n, Buf *out) {
    int32_t *A = malloc((n + 1) * sizeof(int32_t));
    uint8_t *t = malloc(n + 1);
    double tb0 = now();
    const int32_t row = libsais_bwt_omp(in, t, A, (int32_t)n, 0, NULL, sort_threads());
    if (row < 0) got(NULL);                              // no memory to sort
    g_bwt_s[0] += now() - tb0;
    free(A);
    int S = bwt_segments(n);
    put_u64(out, (uint64_t)row);
    if (g_trial) {                                       // the margins between ways were found while the rows of up to 16 more places stood here, which is 1% of a window. Without them
        int32_t r = 2;                                   // sorting won races that it loses on all of the data, by up to 20%. So a trial still counts them
        while (r < n / 16) r <<= 1;
        const int64_t more = (n - 1) / r;
        put_u64(out, (uint64_t)__builtin_ctz((unsigned)r));
        for (int64_t k = 1; k <= more; k++) put_u64(out, (uint64_t)(n * k / (more + 1)));
    }
    put_u64(out, S);
    BwtJob *jobs = calloc(S, sizeof *jobs);
    int64_t per = (n + S - 1) / S;
    int64_t count[256] = {0};
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
        tree_count(t + st, len, count);
    }
    uint8_t lens[256];
    tree_lengths(count, lens);
    int64_t tot = 0, bits = 0;
    for (int i = 0; i < 256; i++) { tot += count[i]; bits += count[i] * lens[i]; }
    // The tree pays where its codes are short. Where they are near 8 bits, the flat 8 decisions of
    // the byte are as few and faster, since each needs no lookup to find the next.
    int use_tree = bits <= TREE_MAX_AVG * tot / 100;
    Tree *tree = NULL;
    if (use_tree) {
        tree = malloc(sizeof *tree);
        tree_build(tree, lens);
    }
    int dc = bwt_choose(t, n, S, per, tree);
    if (SWITCH("FAST_DEBUG"))
        fprintf(stderr, "tree: %lld escapes of %lld, %.2f decisions each%s; %s\n", (long long)tot, (long long)n,
                tot ? (double)bits / tot : 0.0, use_tree ? "" : ", not used", dc ? "distance coding" : "ranks");
    put_u64(out, dc ? 2 : use_tree);
    if (use_tree && !dc) tree_put(lens, out);
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
        jobs[s] = (BwtJob){t + st, len, NULL, 0, 0, dc ? NULL : tree, dc};
    }
    tb0 = now();
    bwt_run(jobs, S);
    g_bwt_s[1] += now() - tb0;
    for (int s = 0; s < S; s++) {
        put_u64(out, jobs[s].size);
        put(out, jobs[s].buf, jobs[s].size);
        free(jobs[s].buf);
    }
    free(jobs); free(t); free(tree);
}

static void bwt_decode_raw(Rd *rd, uint8_t *out, int64_t n) {
    must(n <= INT32_MAX);
    // Only the row of the whole text. With the rows of more places libsais can start on several threads at once, but it needs them only below
    // 1 MiB, and what it makes of wrong ones depends on the number of threads: a check on 16 threads would pass, and restoring on 2 would fail.
    const int32_t row = (int32_t)get_in(rd, n > 0, n);
    int S = (int)get_in(rd, 1, MAXJOBS);
    must(S >= bwt_segments(n));                        // a weight in bwtcm.h grows a little with each decision that was certain, and has room for 2^26 of them
    Tree *tree = NULL;
    uint64_t how = get_in(rd, 0, 2);
    int dc = how == 2;
    if (how == 1) {
        uint8_t lens[256];
        tree_get(rd, lens);
        tree = malloc(sizeof *tree);
        tree_build(tree, lens);
    }
    uint8_t *t = got(malloc(n + 1));
    BwtJob *jobs = calloc(S, sizeof *jobs);
    int64_t per = (n + S - 1) / S;
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
        int64_t size = get_u64(rd);
        jobs[s] = (BwtJob){t + (len ? st : 0), len, (uint8_t *)get_bytes(rd, size), size, 1, tree, dc};
    }
    bwt_run(jobs, S);
    for (int s = 0; s < S; s++) must(!jobs[s].bad);
    int32_t *A = got(malloc((n + 1) * sizeof(int32_t)));
    // libsais follows links from row to row, and leaves two of them out: those of the rows where the text ends. Only what is
    // damaged gets to them too early, and then they have to lead somewhere. The second comes before all rows with the last byte.
    int64_t below = 0;
    for (int64_t i = 0; i < n; i++) below += t[i] < t[0];
    A[0] = A[n ? 1 + below : 0] = 0;
    uint8_t *const to = (uintptr_t)out & 1 ? t : out;        // it writes two bytes at a time, so not to an odd address, where a piece of a block may begin
    must(!libsais_unbwt_omp(t, to, A, (int32_t)n, NULL, row, sort_threads()));
    if (to != out) memcpy(out, to, (size_t)n);
    free(A); free(t); free(jobs); free(tree);
}

// Records of L bytes, read column by column: the first byte of each record, then the second, and
// so on, then the bytes after the last whole record. L = 0 or 1 is the bytes as they are.
static void columns(const uint8_t *in, uint8_t *out, int64_t n, int L, int inverse) {
    int64_t rows = n / L, k = 0;
    for (int c = 0; c < L; c++)
        for (int64_t r = 0; r < rows; r++, k++) {
            if (inverse) out[r * L + c] = in[k];
            else out[k] = in[r * L + c];
        }
    memcpy(out + k, in + k, n - k);
}

// Records ended by the byte R, made of fields ended by the byte F (or R), read field by field: all
// first fields, then all second fields, and so on. Each field keeps the byte that ended it, so a
// reader that knows where each column starts can follow the records. Fields past the 64th of a
// record stay in the last column.
#define MAXF 64
static void field_lengths(const uint8_t *in, int64_t n, int R, int F, int64_t *len) {
    int k = 0;
    memset(len, 0, MAXF * sizeof *len);
    for (int64_t i = 0; i < n; i++) {
        len[k]++;
        if (in[i] == R) k = 0; else if (in[i] == F && k < MAXF - 1) k++;
    }
}

static void fields(const uint8_t *in, uint8_t *out, int64_t n, int R, int F, const int64_t *len) {
    int64_t at[MAXF];
    at[0] = 0;
    for (int j = 1; j < MAXF; j++) at[j] = at[j - 1] + len[j - 1];
    int k = 0;
    for (int64_t i = 0; i < n; i++) {
        out[at[k]++] = in[i];
        if (in[i] == R) k = 0; else if (in[i] == F && k < MAXF - 1) k++;
    }
}

static void unfields(const uint8_t *t, uint8_t *out, int64_t n, int R, int F, const int64_t *len) {
    int64_t at[MAXF];
    at[0] = 0;
    for (int j = 1; j < MAXF; j++) at[j] = at[j - 1] + len[j - 1];
    int k = 0;
    for (int64_t i = 0; i < n; i++) {
        must(at[k] < n);
        uint8_t b = t[at[k]++];
        out[i] = b;
        if (b == R) k = 0; else if (b == F && k < MAXF - 1) k++;
    }
}

// How the bwt path reads the data first: as it is, by columns of records of L bytes, or by fields.
enum { READ_BYTES = 0, READ_COLUMNS = 1, READ_FIELDS = 2, READ_LAST = 3, READ_BACK = READ_LAST + LN_LISTS, READ_END = READ_BACK + LN_LISTS };

// READ_LAST and up: not sorted at all, but coded byte by byte by the predictor of lastcm.h, with one of its lists of contexts. That takes up to
// twice as long, so on more than 64 KB it is used only where two windows say that it is smaller than LN_PAYS thousandths of sorting; if the
// first is over by more than LN_FAR, the second isn't asked.
#ifndef TEXT_SURE
#define TEXT_SURE 5
#endif
#ifndef LN_PAYS
#define LN_PAYS 935
#endif
#ifndef LN_TABLE
#define LN_TABLE 975          // the same against a picture, which takes about as long as the predictor does
#endif
#ifndef LN_FAR
#define LN_FAR 65
#endif
// Sorting gains more from more data than the predictor does if the data is text: novels are at 890 to 930 on the windows, and at 930 to 1070 in the
// end. And the time that the predictor takes goes by the bytes, not by what is left of them. So for text, or with the list for it, the limit is
// LN_PROSE if it saves LN_SAVES thousandths of the bytes themselves, and else LN_DENSE: XML that sorting brings to 8% isn't worth it.
#ifndef LN_PROSE
#define LN_PROSE 880
#endif
#ifndef LN_DENSE
#define LN_DENSE 820
#endif
#ifndef LN_SAVES
#define LN_SAVES 50
#endif
// Text has next to no bytes below 32 but the ends of lines and tabs. Samples of 12 bits had 1.8% where they were taken for text.
static int control_bytes(const uint8_t *in, int64_t n, int one_in) {   // is more than one byte in so many one that no text has?
    int odd = 0, all = 0;
    for (int64_t i = 0, step = n / 4096 + 1; i < n; i += step, all++) odd += in[i] < 32 && in[i] != '\n' && in[i] != '\r' && in[i] != '\t';
    return odd * one_in > all;
}
static int looks_like_text(const uint8_t *in, int64_t n) { return !control_bytes(in, n, 500); }
// Does text hold a part that is none, but packed or a picture? In noise half of the bytes are above 127, which some languages have too, and a tenth below 32, which none has.
static int text_with_noise(const uint8_t *in, int64_t n) {
    enum { PART = 2048 };
    if (n < 4 * PART || !looks_like_text(in, n)) return 0;
    for (int64_t i = 0; i + PART <= n; i += PART) {
        int high = 0, low = 0;
        for (int k = 0; k < PART; k++) { high += in[i + k] >> 7; low += in[i + k] < 32; }
        if (high * 4 > PART && low * 16 > PART) return 1;
    }
    return 0;
}
// Tables of numbers: a third of the bytes or more are digits.
static int mostly_digits(const uint8_t *in, int64_t n) {
    int digits = 0, all = 0;
    for (int64_t i = 0, step = n / 4099 + 1; i < n; i += step, all++) digits += (uint8_t)(in[i] - '0') < 10;
    return digits * 3 > all;
}
// And in those with nothing else in them, nearly all other bytes are of three kinds: what separates the fields and rows, points or signs. Samples
// of 12 bits whose high part stays 3 have a third of digits too, but others of all kinds.
static int only_numbers(const uint8_t *in, int64_t n) {
    int count[256] = {0}, all = 0, most = 0;
    for (int64_t i = 0, step = n / 4099 + 1; i < n; i += step, all++) count[in[i]]++;
    for (int c = '0'; c <= '9'; c++) { most += count[c]; count[c] = 0; }
    for (int k = 0; k < 3; k++) {
        int top = 0;
        for (int c = 0; c < 256; c++) if (count[c] > count[top]) top = c;
        most += count[top];
        count[top] = 0;
    }
    return most * 10 > all * 9;
}
// Samples can look like text too: 12 bits each with a high part that stays the same, or a dark picture. But at some short distance they are close
// in value: 0.06 to 0.30 of what two bytes of the data differ by at random. For letters and digits, in any script, that was 0.35 or more.
static int smooth(const uint8_t *in, int64_t n) {
    enum { PLACES = 4096, FAR = 16 };
    if (n < 2 * PLACES) return 0;
    int64_t at_random = 0, least = INT64_MAX;
    #define PLACE(i) (FAR + (n - FAR) * (i) / PLACES)
    for (int i = 0; i < PLACES; i++) at_random += abs(in[PLACE(i)] - in[PLACE((i * 1237 + 511) % PLACES)]);
    for (int d = 1; d <= FAR; d++) {
        int64_t sum = 0;
        for (int i = 0; i < PLACES; i++) sum += abs(in[PLACE(i)] - in[PLACE(i) - d]);
        if (sum < least) least = sum;
    }
    #undef PLACE
    return least * 10 < at_random * 3;
}
// Long data is coded in parts by several threads. Each part would have to learn everything anew, so there is first one that all others go on from,
// each with a copy of the predictor, as if its bytes came right after. The parts begin where i & 4095 is 0, as rows of 2^k bytes mostly do.
#ifndef LN_SPLIT
#define LN_SPLIT (2 << 20)    // from this many bytes on
#endif
#ifndef LN_PART
#define LN_PART (1 << 18)     // the shortest part
#endif
#ifndef LN_BEARS
#define LN_BEARS 10000        // packed bytes for each part: with 800, what is drawn takes up to 45% more on 16 threads
#endif
#ifndef LN_FEWPARTS
#define LN_FEWPARTS 1         // if fewer than two pay
#endif
#ifndef LN_FIRST
#define LN_FIRST 16           // the first part is this fraction, but at most LN_FIRSTMOST
#endif
#ifndef LN_FIRSTMOST
#define LN_FIRSTMOST (1 << 19)       // only one thread works on it. 2 MB made files 0.4% smaller, and both ways took 6% to 12% longer
#endif
enum { LN_GRAIN = 1 << LN_STEP };
#include "told.h"
static int64_t ln_part(int64_t n, int64_t first, int parts, int k) {     // where part k begins, of 0 to parts; part 0 is the first
    if (!k) return 0;
    const int64_t at = first + (n - first) / LN_GRAIN * (k - 1) / (parts - 1) * LN_GRAIN;
    return k == parts ? n : at;
}
// The first part is taken from all over the data, in `places` pieces of the same length, so that it is like whatever comes later. They come from where the
// parts begin, so no part is broken by them. This puts them in front of the rest, or back.
#ifndef LN_PLACES
#define LN_PLACES 1
#endif
#ifndef LN_WORTH
#define LN_WORTH 500          // packed bytes for each place
#endif
static void ln_gather(uint8_t *to, const uint8_t *in, int64_t n, int64_t first, int64_t places, int back) {
    const int64_t c = first / places, rest = n - first;
    int64_t at = 0, r = 0;                                // in the data, and in the rest
    for (int64_t k = 0; k <= places; k++) {
        const int64_t end = k == places ? rest : rest / LN_GRAIN * k / places * LN_GRAIN;
        memcpy(back ? to + at : to + first + r, back ? in + first + r : in + at, (size_t)(end - r));
        at += end - r; r = end;
        if (k == places) break;
        memcpy(back ? to + at : to + k * c, back ? in + k * c : in + at, (size_t)c);
        at += c;
    }
}
// Where the size to beat is known, coding stops once it is passed. What was written until then is still longer than that, so whoever set this
// throws it away, as it would have with all of it.
static __thread int64_t g_most = INT64_MAX;
static int works(int64_t work);
static void working(int64_t work);
static void ln_encode(const uint8_t *in, int64_t n, int list, Buf *out) {
    int parts = 1;
    int64_t first = n;
    if (n >= LN_SPLIT) {
        if (g_threads > 1) {
            first = n / LN_FIRST < LN_PART ? LN_PART : n / LN_FIRST > LN_FIRSTMOST ? LN_FIRSTMOST : n / LN_FIRST / LN_GRAIN * LN_GRAIN;
            const int64_t most = (n - first) / LN_PART;
            parts = 1 + (int)(most < g_threads ? most : g_threads);
        }
    }
    // Each place breaks what came before off, so there is but one where the first part comes down to next to nothing.
    int64_t places = parts > 2 && LN_PLACES ? parts - 1 : 1;
    while (places > 1 && first / places < LN_GRAIN) places /= 2;
    first = parts > 1 ? first / places / LN_GRAIN * places * LN_GRAIN : first;
    Buf b[MAXJOBS + 1] = {{0}};
    const int64_t most = g_most;
    #define PART(k, m, buf, from, to) do { \
        Coder c; coder_init_enc(&c, 2 * ((to) - (from))); \
        ln_code(&c, buf, from, to, m, list); b[k].n = coder_finish(&c); b[k].p = c.out; } while (0)
    uint8_t *x = got(malloc((size_t)first + 1)), *const gathered = places > 1 ? got(malloc((size_t)n + 1)) : NULL;
    const uint8_t *const as_is = in;
    if (places > 1) { ln_gather(gathered, in, n, first, places, 0); in = gathered; }
    memcpy(x, in, (size_t)first);
    Ln *m = ln_new(n, first, list);
    m->most = most;
    m->brief = OP_FOR(n);
    PART(0, m, x, 0, first);
    if (places > 1 && b[0].n < places * LN_WORTH) {
        in = as_is; places = 1;
        ln_free(m); free(b[0].p);
        memcpy(x, in, (size_t)first);
        m = ln_new(n, first, list);
        m->most = most;
        PART(0, m, x, 0, first);
    }
    const int over = b[0].n > most;
    // Each part more takes some 50 bytes. Where 2.2 MB took 2.8 KB, seven of them made that 14% more, so there are only as many as pay: the rest will
    // take about half as much for each byte as the first part, which had to learn. Where not even two pay, one thread does all of it.
    if (parts > 1) {
        const double pay = (double)b[0].n / 2 * (double)(n - first) / (double)first / LN_BEARS;
        if (parts - 1 > pay) parts = pay < 2 ? LN_FEWPARTS : 1 + (int)pay;
        if (parts == 1) {                                 // all of it in one go
            in = as_is; first = n; places = 1;
            ln_free(m); free(b[0].p); free(x);
            x = got(malloc((size_t)n + 1));
            memcpy(x, in, (size_t)n);
            m = ln_new(n, n, list);
            m->most = most;
            PART(0, m, x, 0, n);
        }
    }
    // The parts are told of each other, if there is the memory to restore all at once. What holds this may take as many bytes again, which isn't counted yet, see text_by()
    const int64_t takes = parts > 2 ? tl_takes(n, first, parts) + n + 64 : 0;
    const int told = parts > 2 && works(takes);
    if (told) working(takes);
    if (n >= LN_SPLIT) {
        put_u64(out, parts);
        if (parts > 1) { put_u64(out, first / LN_GRAIN); put_u64(out, places); put_u64(out, told); }
    }
#ifdef LN_SHOW
    if (n >= LN_SPLIT) fprintf(stderr, "PARTS %d of %lld, first %lld took %lld\n", parts, (long long)n, (long long)first, (long long)b[0].n);
#endif
    if (told && !over) {
        Parts a = {.parts = parts, .first = first};
        for (int k = 1; k < parts; k++) a.len[k] = ln_part(n, first, parts, k + 1) - ln_part(n, first, parts, k);
        a.arena = got(malloc((size_t)tl_layout(&a)));
#pragma omp parallel for num_threads((int)least(g_threads, 8)) schedule(static)
        for (int k = 1; k < parts; k++) { memcpy(a.arena + a.start[k] - first, in, (size_t)first); memcpy(a.arena + a.start[k], in + ln_part(n, first, parts, k), (size_t)a.len[k]); }
        const double shortest = TL_WORTH * (double)first / (8 * (double)b[0].n + 1);        // where bytes take next to nothing, those that come again do too
        tl_pack(&a, m, list, shortest < TL_LEAST ? TL_LEAST : shortest > TL_MOST ? TL_MOST : (int)shortest, b);
        free(a.arena);
    }
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (parts > 2 && !told)
    for (int k = 1; k < parts; k++) {
        if (over || told) continue;
        const int64_t at = ln_part(n, first, parts, k), len = ln_part(n, first, parts, k + 1) - at;
        uint8_t *const y = got(malloc((size_t)(first + len) + 1));
        memcpy(y, in, (size_t)first); memcpy(y + first, in + at, (size_t)len);
        Ln *const own = ln_fork(m, first, first + len);
        PART(k, own, y, first, first + len);
        ln_free(own); free(y);
    }
    #undef PART
    ln_free(m); free(x); free(gathered);
    for (int k = 0; k < parts; k++) put_u64(out, b[k].n);
    for (int k = 0; k < parts; k++) { put(out, b[k].p, b[k].n); free(b[k].p); }
}
static void ln_decode(Rd *rd, uint8_t *out, int64_t n, int list) {
    must(n <= INT32_MAX);                              // the matches are kept in 32 bits
    int parts = 1;
    int64_t first = n, places = 1;
    int told = 0;
    if (n >= LN_SPLIT) {
        parts = (int)get_in(rd, 1, MAXJOBS + 1);
        if (parts > 1) {
            first = get_in(rd, 1, LN_FIRSTMOST / LN_GRAIN) * LN_GRAIN;       // each thread has a copy of what it taught
            places = get_in(rd, 1, first / LN_GRAIN);
            must((n - first) / LN_GRAIN >= parts - 1 && first / LN_GRAIN % places == 0);
            told = (int)get_in(rd, 0, 1);
            must(!told || (parts > 2 && works(tl_takes(n, first, parts))));
        }
    }
    int64_t size[MAXJOBS + 1];
    const uint8_t *from[MAXJOBS + 1];
    for (int k = 0; k < parts; k++) size[k] = (int64_t)get_u64(rd);
    for (int k = 0; k < parts; k++) from[k] = get_bytes(rd, size[k]);
    int bad = 0;
    Coder c;
    coder_init_dec(&c, from[0], size[0]);
    Ln *const m = ln_new(n, first, list);
    m->brief = OP_FOR(n);
    ln_code(&c, out, 0, first, m, list);
    if (coder_over(&c)) bad = 1;
    else if (told) {
        Parts a = {.parts = parts, .first = first};
        for (int k = 1; k < parts; k++) a.len[k] = ln_part(n, first, parts, k + 1) - ln_part(n, first, parts, k);
        a.arena = got(malloc((size_t)tl_layout(&a)));
        bad = !tl_restore(&a, m, out, list, from, size);
        for (int k = 1; k < parts && !bad; k++) memcpy(out + ln_part(n, first, parts, k), a.arena + a.start[k], (size_t)a.len[k]);
        free(a.arena);
    } else {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(|:bad) if (parts > 2 && g_threads > 1)
        for (int k = 1; k < parts; k++) {
            const int64_t at = ln_part(n, first, parts, k), len = ln_part(n, first, parts, k + 1) - at;
            uint8_t *const y = got(malloc((size_t)(first + len) + 1));
            memcpy(y, out, (size_t)first);
            Coder d;
            coder_init_dec(&d, from[k], size[k]);
            Ln *const own = ln_fork(m, first, first + len);
            ln_code(&d, y, first, first + len, own, list);
            memcpy(out + at, y + first, (size_t)len);
            bad |= coder_over(&d);
            ln_free(own); free(y);
        }
    }
    ln_free(m);
    must(!bad);
    if (places > 1) {
        uint8_t *const gathered = got(malloc((size_t)n + 1));
        memcpy(gathered, out, (size_t)n);
        ln_gather(out, gathered, n, first, places, 1);
        free(gathered);
    }
}
// Numbers mostly have their lowest byte first, so what is easiest to guess of them comes last. From the end to the start it comes first, and tells
// something of the rest. So some programs and tables are coded backward: that is what lists from LN_LISTS on mean.
static void turn_round(uint8_t *to, const uint8_t *from, int64_t n) {
    for (int64_t i = 0; i < n; i++) to[i] = from[n - 1 - i];
}
static void turn_in_place(uint8_t *p, int64_t n) {
    for (int64_t i = 0; i < n / 2; i++) { const uint8_t t = p[i]; p[i] = p[n - 1 - i]; p[n - 1 - i] = t; }
}
// On short data the same bytes are often coded twice: to compare, and then as a part of something else. So the last few results are kept.
enum { KEPT = 4, KEPT_MOST = 1 << 16 };
typedef struct { int64_t n, size; int list, trial; uint64_t h; uint8_t in[KEPT_MOST], out[KEPT_MOST]; } Coded;      // no pointers, so that all of it goes with its thread
static __thread unsigned g_coded_turn;
static Coded *coded_here(void) { OWN(Coded, coded, KEPT); return coded; }
static uint64_t mix_hash(const uint8_t *in, int64_t n) {
    uint64_t h = 0;
    for (int64_t i = 0; i + 8 <= n; i += 8) { uint64_t v; memcpy(&v, in + i, 8); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 32; }
    return h;
}
static void mix_keep(const uint8_t *in, int64_t n, int list, const uint8_t *packed, int64_t size) {
    if (size > KEPT_MOST) return;
    Coded *const k = coded_here() + g_coded_turn++ % KEPT;
    k->n = n; k->size = size; k->list = list; k->trial = g_trial && OP_FOR(n); k->h = mix_hash(in, n);
    memcpy(k->in, in, (size_t)n); memcpy(k->out, packed, (size_t)size);
}
static void mix_encode(const uint8_t *in, int64_t n, int list, Buf *out) {
#ifdef LN_TRAIN                                       // for born.py: what the last stage gets of a file
    if (n > 1 << 16 && getenv("LN_STREAM")) { FILE *f = fopen(getenv("LN_STREAM"), "wb"); fwrite(in, 1, n, f); fclose(f); }
#endif
    const uint64_t h = n <= KEPT_MOST ? mix_hash(in, n) : 0;
    if (n <= KEPT_MOST && g_coded_turn) for (const Coded *k = coded_here(), *const end = k + KEPT; k < end; k++)
        if (k->n == n && k->size && k->list == list && k->trial == (g_trial && OP_FOR(n)) && k->h == h && !memcmp(k->in, in, (size_t)n)) { put(out, k->out, k->size); return; }
    const int64_t from = out->n;
    if (list < LN_LISTS || list >= LN_WIDE(0, 1, 1)) ln_encode(in, n, list, out);
    else {
        uint8_t *const back = got(malloc((size_t)n + 1));
        turn_round(back, in, n);
        ln_encode(back, n, list - LN_LISTS, out);
        free(back);
    }
    if (n <= KEPT_MOST && out->n - from <= g_most) mix_keep(in, n, list, out->p + from, out->n - from);
}
#ifndef MX_WINDOW
#define MX_WINDOW (1 << 14)
#endif
// Which list of contexts suits the data, and whether to code it backward, from 16 pieces of 1 KB: all nine ways code 4 of the pieces, and those that
// come close then all 16. They do so side by side, and whoever is too far behind on the way drops out, so nine take no longer than five did.
#define LN_LONGDATA (8 << 20)
#define LN_MIXED (1 << 20)     // what isn't text, but has a list for text, goes to the predictor from here on: it won on all 6 of that length
#ifndef LN_PIECES            // places that are asked which list is best; 8 and 12 made files 0.14% and 0.06% larger
#define LN_PIECES 16
#endif
#ifndef LN_BACK
#define LN_BACK 5            // backward has to win by so many thousandths in the end
#endif
#ifndef LN_TRIALPART         // the tables are for so small a part of the pieces: with an 8th, the wrong list won for some tables
#define LN_TRIALPART 2
#endif
// Who drops out after so many 16ths: forward, whoever is so many thousandths behind the best; backward, all but so many of those that lead all forward ones.
// The first two are for the 4 pieces, the others for all. Of tables with 255 and 256 bytes a row, 4 KB put the right list third, 14 behind, and the wrong
// one took 21% more. So up to 20 behind, a list stays in for the second stage, which starts anew: in one go, with the 4 pieces first, that list lost.
typedef struct { int after, behind, back; } MixDrop;
#ifndef LN_DROPS
#define LN_DROPS {{8, 30, 1}, {16, 20, 1}, {8, 10, 1}, {16, 0, 1}}
#endif
// Where the data is long, more is at stake and the race is a small part of the work. There a list that was 34 thousandths behind after 2 KB, which are 32 bytes, was out, and the one that
// won took 17% more for all of a program. Over 632 files from 128 KB on, wider margins gain 0.12% on average.
#ifndef LN_LONGDROPS
#define LN_LONGDROPS {{8, 60, 2}, {16, 40, 2}, {8, 20, 1}, {16, 0, 1}}
#endif
#ifndef LN_LONGER
#define LN_LONGER (1 << 18)
#endif
#ifndef LN_CLOSE
#define LN_CLOSE (1 << 19)
#ifndef LN_CLOSEBY
#define LN_CLOSEBY 16
#endif
#define LN_CLOSEDROPS {{4, 20, 1}, {8, 0, 1}, {11, 0, 1}, {16, 0, 1}}
#endif
enum { MIX_WAYS = 2 * LN_LISTS };
// Lets the ways in `left` code the m bytes of t[0], or t[1] for those that go backward. Returns who is left, and the best. If that is all the data (`all`),
// what the best one made of it is kept, so it needn't be coded again.
#ifndef LN_BACK1
#define LN_BACK1 3           // and by so many after the first stage: with 0, nearly every other race had a second one for a backward way that lost it. With 10, one that led by 8 was out, which took 23% less in the end
#endif
#ifndef LN_HASTY
#define LN_HASTY (1 << 20)   // both only for data that is shorter than this. For longer data the race takes little of the time, and they once chose a list that took 0.9% more of 25 MB
#endif
#ifndef LN_LATE
#define LN_LATE 10
#endif
#ifndef MIX_APART
#define MIX_APART 24           // nobody is out for so few bytes: where a piece begins with zeros, 24 against 28 bytes say nothing
#endif
static unsigned mix_race(uint8_t *const t[2], int64_t m, int64_t tables, const MixDrop *drop, int drops, int back_by, unsigned left, int *best, const uint8_t *all, int apart, int late) {
    struct { Ln *m; Coder c; int64_t takes; int done; } way[MIX_WAYS] = {{0}};
    for (int d = 0; d < drops; d++) {
        const int64_t to = m * drop[d].after / 16;
        const int end = d == drops - 1;
        int64_t first = INT64_MAX / 2000;                                // the best forward one so far
        const unsigned wait = late && !d ? left >> LN_LISTS << LN_LISTS : 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int k = 0; k < MIX_WAYS; k++) if ((left & ~wait) >> k & 1) {
            const int list = k % LN_LISTS;
            if (!way[k].m) { way[k].m = ln_new(tables, tables, list); coder_init_enc(&way[k].c, 2 * m); }
            if (!way[k].done) {                                          // short data ends before the first pause
                way[k].m->pause = to < 1 ? 1 : to < m ? to : INT64_MAX;
                ln_code(&way[k].c, t[k / LN_LISTS], 0, m, way[k].m, list);
                way[k].done = !way[k].m->paused;
                way[k].takes = way[k].done ? coder_finish(&way[k].c) : way[k].c.o;
            }
            int gone;                                                    // whoever is out by now, whatever the others do, makes room at once
#pragma omp critical(mix_race)
            {
                if (k < LN_LISTS && way[k].takes < first) first = way[k].takes;
                gone = (way[k].takes - apart) * 1000 > first * (1000 + (k < LN_LISTS ? drop[d].behind : 0));
            }
            if (gone) { ln_free(way[k].m); free(way[k].c.out); way[k].m = NULL; }
        }
        for (int k = 0; k < MIX_WAYS; k++) if (!way[k].m && !(wait >> k & 1)) left &= ~(1u << k);
        int64_t ahead = INT64_MAX;                                       // the best forward one, which always goes on, and the best of all
        for (int k = 0; k < LN_LISTS; k++) if ((left >> k & 1) && way[k].takes < ahead) { ahead = way[k].takes; *best = k; }
        const int lead = *best;
        int64_t least = ahead;
        unsigned back = 0;
        for (int go = 0, last = -1; ; go++) {
            int who = -1;
            for (int k = LN_LISTS; k < MIX_WAYS; k++)
                if ((left & ~back & ~wait) >> k & 1 && way[k].takes * 1000 <= ahead * (1000 - (end ? back_by : 0)) + (end ? 0 : apart * 1000) && (who < 0 || way[k].takes < way[who].takes)) who = k;
            if (who < 0 || (go >= drop[d].back && (end || last < 0 || way[who].takes > way[last].takes + apart))) break;
            if (go < drop[d].back) last = who;
            back |= 1u << who;
            if (way[who].takes < least) { least = way[who].takes; *best = who; }
        }
        for (int k = 0; k < MIX_WAYS; k++) if (way[k].m && k != lead && !(k < LN_LISTS ? (way[k].takes - (end ? 0 : apart)) * 1000 <= least * (1000 + drop[d].behind) : back >> k & 1)) {
            left &= ~(1u << k);
            ln_free(way[k].m); free(way[k].c.out); way[k].m = NULL;
        }
        if (SWITCH("FAST_DEBUG")) { fprintf(stderr, "race after %lld of %lld:", (long long)to, (long long)m); for (int k = 0; k < MIX_WAYS; k++) if (way[k].takes) fprintf(stderr, " %d%s %lld%s", k % LN_LISTS, k < LN_LISTS ? "" : " back", (long long)way[k].takes, k == *best ? " <" : way[k].m ? "" : " out"); fprintf(stderr, "\n"); }
        // Backward only those that lead forward, or nearly: in 190 files that was so for 42 of 46 lists that won backward in the end
        for (int k = LN_LISTS; k < MIX_WAYS; k++) if (wait >> k & 1 && !(way[k - LN_LISTS].m && way[k - LN_LISTS].takes * 1000 <= ahead * (1000 + LN_LATE) + apart * 1000)) left &= ~(1u << k);
        if (!(left & (left - 1)) && !all) break;
    }
    if (all && !OP_FOR(m)) {                                // with a second opinion it is coded once more
        Buf b = {0};
        put_u64(&b, way[*best].c.o); put(&b, way[*best].c.out, way[*best].c.o);   // as ln_encode() writes one part
        mix_keep(all, m, *best, b.p, b.n);
        free(b.p);
    }
    for (int k = 0; k < MIX_WAYS; k++) if (way[k].m) { ln_free(way[k].m); free(way[k].c.out); }
    return left;
}
// Where the pieces lie, in order: evenly, not by the bytes but by how many of them differ from the one before. Half of some programs is
// nothing but zeros, which every list foretells.
static void mix_places(const uint8_t *in, int64_t n, int64_t size, int pieces, int64_t *at) {
    enum { LOOKED = 4096 };
    const int64_t blocks = n / size, looked = blocks < LOOKED ? blocks : LOOKED;
    uint32_t sum[LOOKED + 1];
    sum[0] = 0;
    for (int64_t k = 0; k < looked; k++) {
        const uint8_t *const p = in + blocks * k / looked * size;
        uint32_t differ = 0;
        for (int64_t i = 1; i < size; i++) differ += p[i] != p[i - 1];
        sum[k + 1] = sum[k] + differ + (uint32_t)size / 64;
    }
    int64_t k = 0, least = 0;
    for (int j = 0; j < pieces; j++) {
        const double want = (double)sum[looked] * (2 * j + 1) / (2 * pieces);
        while (k < looked - 1 && sum[k + 1] <= want) k++;
        const int64_t block = blocks * k / looked, next = blocks * (k + 1) / looked;
        int64_t to = (int64_t)(((double)block + (want - sum[k]) / (sum[k + 1] - sum[k]) * (double)(next - block)) * (double)size) - size / 2;
        const int64_t last = n - (pieces - j) * size;    // and room for the others
        if (to < least) to = least;
        if (to > last) to = last;
        at[j] = to & ~(int64_t)3;
        least = at[j] + size;
    }
}
static int mix_list(const uint8_t *in, int64_t n) {
#ifdef LN_LIST
    return LN_LIST;
#endif
    // Some lists learn more from longer pieces. On 24 blocks of 16 MB and more, 64 pieces of 1 KB chose lists that took 1.4% more than the best, up to 16%,
    // and with 4 KB it was 0.3%. On 22 of 2 to 4 MB it went from 1.0% to 0.3%. In between, the 64 pieces do as well as longer ones.
    enum { FIRST = 1024, LONG = 4096, MOST = 64 };
    const int PIECE = n >= 2 * LN_LONGDATA || (n >= LN_LONGDATA / 4 && n < LN_LONGDATA / 2) ? LONG : FIRST;
    static const MixDrop drops[2][4] = {LN_DROPS, LN_LONGDROPS};
    const MixDrop *const drop = drops[n >= LN_LONGER];
    if (n <= 0) return 0;
    const int pieces = n >= LN_LONGDATA / 2 ? MOST : LN_PIECES;          // a file of many files needs more to be known
    uint8_t *const space = malloc(4 * LONG * MOST), *const t[2] = {space, space + 2 * LONG * MOST};
    unsigned left = ((1u << MIX_WAYS) - 1) & ~(1u << (LN_TEXT + LN_LISTS));      // text is never better backward
    int best = 0;
    if (n <= PIECE * pieces) {
#ifndef LN_WHOLE             // for data of up to 16 KB; dropping them after an 8th, 50 behind, took 0.36% more for 294 small files
#define LN_WHOLE {{4, 50, 2}, {8, 20, 1}, {12, 10, 1}, {16, 0, 1}}
#endif
        static const MixDrop whole[4] = LN_WHOLE;
        memcpy(t[0], in, (size_t)n); turn_round(t[1], in, n);
        mix_race(t, n, n, whole, 4, LN_BACK, left, &best, in, 0, 1);
        free(space);
        return best;
    }
    int64_t at[MOST];
    for (int stage = 0; stage < 2 && (left & (left - 1)); stage++) {
        const int piece = stage || n >= 2 * LN_LONGDATA ? PIECE : FIRST;           // with 1 KB in the first round, the right one was out before the second
        if (!stage || PIECE != FIRST) mix_places(in, n, piece, pieces, at);
        int64_t m = 0;
        for (int part = 0; part < 2; part++) for (int k = 0; k < pieces; k++) {
            if (stage ? (k / 4 % 2 != part) : (part || k % 4 != 2)) continue;     // then all of them, by fours: neighbors tell how long a row is
            memcpy(t[0] + m, in + at[k], piece);
            turn_round(t[1] + m, t[0] + m, piece);                       // each turned, but in the same order
            m += piece;
        }
        if (stage && n >= LN_CLOSE) {
            static const MixDrop close[] = LN_CLOSEDROPS;
            int64_t more[2 * MOST];
            mix_places(in, n, piece, 2 * pieces, more);
            for (int k = 0; k < 2 * pieces; k += 2) {
                memcpy(t[0] + m, in + more[k], piece);
                turn_round(t[1] + m, t[0] + m, piece);
                m += piece;
            }
            left = mix_race(t, m, piece * pieces / LN_TRIALPART, close, sizeof close / sizeof *close, LN_BACK, left, &best, NULL, LN_CLOSEBY, 0);
            break;
        }
        left = mix_race(t, m, piece * pieces / LN_TRIALPART, drop + 2 * stage, 2, stage ? LN_BACK : n < LN_HASTY ? LN_BACK1 : 0, left, &best, NULL, n >= LN_LONGER ? MIX_APART : 0, !stage && n < LN_HASTY);
    }
    free(space);
    return best;
}
#ifndef LN_CLEAR
#define LN_CLEAR 30           // so much below the limit, in thousandths, the first window settles it
#endif
static __thread int g_prose;                            // 1 while what is coded was text, but had its line breaks or some of its numbers replaced by bytes that no text has
static __thread int g_unsure;                           // 1 if mix_pays() leaves it to its caller to try both ways on all of the data
struct Plan;
static int mix_pays(const uint8_t *in, int64_t n, const struct Plan *pl);
static __thread struct { const uint8_t *p; int64_t n; int list; } g_picture;       // for which data is it known whether the neighbors of pixels may win, and with which list
static int picture_early(const uint8_t *in, int64_t n, int usual);

static void bwt_encode(const uint8_t *in, int64_t n, int mode, int L, int R, int F, Buf *out) {
    if (mode == READ_BYTES && !g_trial && n > 0) {
        const int64_t start = out->n, most = g_most;
        g_most = INT64_MAX;                           // the choice is made as always
        g_unsure = 0;
        int mix = n > 1 << 16 ? mix_pays(in, n, NULL) : READ_LAST + (looks_like_text(in, n) ? LN_TEXT : mix_list(in, n));
        const int both = g_unsure;
        if (both) mix = READ_LAST + LN_TEXT;
        g_most = most;
        if (mix && !g_prose) {                        // of any other data it would be asked in the end
            const int list = picture_early(in, n, mix - READ_LAST);
            if (list) { put_u64(out, READ_LAST + list); mix_encode(in, n, list, out); return; }
        }
        if (mix) { put_u64(out, mix); mix_encode(in, n, mix - READ_LAST, out); }
        if (mix > READ_LAST + LN_TEXT || (mix && !both && n > 1 << 16)) return;      // of what isn't text, sorting never did better
        Buf b = {0};
        put_u64(&b, READ_BYTES);
        bwt_encode_raw(in, n, &b);
        if (!mix || b.n < out->n - start) { out->n = start; put(out, b.p, b.n); }
        free(b.p);
        return;
    }
    put_u64(out, mode);
    if (mode >= READ_LAST) { mix_encode(in, n, mode - READ_LAST, out); return; }
    if (mode == READ_BYTES) { bwt_encode_raw(in, n, out); return; }
    uint8_t *t = malloc(n + 1);
    if (mode == READ_COLUMNS) {
        put_u64(out, L);
        columns(in, t, n, L, 0);
    } else {
        int64_t len[MAXF];
        field_lengths(in, n, R, F, len);
        put_u64(out, R); put_u64(out, F);
        int used = MAXF;
        while (used > 1 && !len[used - 1]) used--;
        put_u64(out, used);
        for (int j = 0; j < used; j++) put_u64(out, len[j]);
        fields(in, t, n, R, F, len);
    }
    bwt_encode_raw(t, n, out);
    free(t);
}

static void bwt_decode(Rd *rd, uint8_t *out, int64_t n) {
    const int mode = (int)get_in(rd, READ_BYTES, READ_LAST + LN_WIDE(LN_ALL, LN_WIDEST, 4));
    if (mode >= READ_END) {                            // a picture, by the neighbors of its pixels
        const int list = mode - READ_LAST, row = list >> 6, pixel = (list >> 4 & 3) + 1;
        must((LN_KINDOF(list) == LN_PIXELS && pixel == 1) || (LN_KINDOF(list) == LN_COLORS && pixel > 1));
        must(row >= LN_NARROWEST && row <= LN_WIDEST && row % pixel == 0);
        ln_decode(rd, out, n, list);
        return;
    }
    if (mode == READ_BYTES) { bwt_decode_raw(rd, out, n); return; }
    if (mode >= READ_LAST) {
        const int back = mode >= READ_BACK;
        ln_decode(rd, out, n, mode - (back ? READ_BACK : READ_LAST));
        if (back) turn_in_place(out, n);
        return;
    }
    uint8_t *t = got(malloc(n + 1));
    if (mode == READ_COLUMNS) {
        int L = (int)get_in(rd, 1, n < 1 << 16 ? 1 << 16 : n < INT32_MAX ? n : INT32_MAX);
        bwt_decode_raw(rd, t, n);
        columns(t, out, n, L, 1);
    } else {
        int R = (int)get_u64(rd), F = (int)get_u64(rd), used = (int)get_in(rd, 1, MAXF);
        int64_t len[MAXF] = {0};
        for (int j = 0; j < used; j++) len[j] = get_in(rd, 0, n);
        bwt_decode_raw(rd, t, n);
        unfields(t, out, n, R, F, len);
    }
    free(t);
}

// ---------------------------------------------------------------- numbers
#define BLOCK 4096
#define MAXP 64
#define LMS 16

typedef struct {
    int p, bits, dec, C;
    int64_t **x;             // the C channels of this segment
    int64_t n;
    uint8_t *buf;            // coefficients, then the coded residuals
    int64_t size;
    int bad;                 // set if there was too little to decode from
    int64_t room;            // of buf, when packing. It may move when it gets longer
} NumJob;

// A channel leans on the prediction errors, at the same moment, of up to NXMAX channels before it.
#define NXMAX 15
static inline int num_nx(int ch) { return ch < NXMAX ? ch : NXMAX; }

// Solves (M + ridge) w = b by Cholesky, for p unknowns; M is filled in its lower triangle.
static void solve_ls(double *M, const double *b, int p, double *w, double small) {
    double L[MAXP * MAXP];
    double tr = 0;
    for (int i = 0; i < p; i++) tr += M[i * p + i];
    double ridge = small ? tr / (p ? p : 1) * small + 1e-3 : 0;
    for (int i = 0; i < p; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = M[i * p + j] + (i == j ? ridge : 0);
            for (int k = 0; k < j; k++) sum -= L[i * p + k] * L[j * p + k];
            if (i == j) L[i * p + i] = sqrt(sum > 1e-12 ? sum : 1e-12);
            else L[i * p + j] = sum / L[j * p + j];
        }
    }
    double y[MAXP];
    for (int i = 0; i < p; i++) {
        double sum = b[i];
        for (int k = 0; k < i; k++) sum -= L[i * p + k] * y[k];
        y[i] = sum / L[i * p + i];
    }
    for (int i = p - 1; i >= 0; i--) {
        double sum = y[i];
        for (int k = i + 1; k < p; k++) sum -= L[k * p + i] * w[k];
        w[i] = sum / L[i * p + i];
    }
}

// Least squares is not what misses cost: a miss of 1000 takes a few bits more than one of 10, not 10,000 times as many. One odd row, such as a
// header or a line that was cut, could spoil the weights of 4096. So where some misses are far larger than most, the weights are fitted
// again, with each row counting less the farther it was missed, and kept if the misses' logarithms add up to less.
#define FB_AGAIN 2             // how often, at most
#define FB_WIDE 2              // a row missed by so many typical misses counts half
#define FB_TAILS 1.4           // where the mean square says so many bits more than the mean logarithm; it is 0.9 for a bell curve
enum { FB_MOST = 1 << 14 };
static __attribute__((noinline)) void fit_again(const int64_t *x, int64_t *const *E, int nx, int64_t s, int64_t e, int pp, double *w) {
    const int64_t n = e - s, row = (n + 15) / 16 * 16;
    const int p = pp + nx;
    float *const V = got(aligned_alloc(64, sizeof(float) * (size_t)(row * (p + 3)))), *const y = V + p * row, *const r = y + row, *const by = r + row;   // the inputs, each in a row; what they foretell; the misses; the weights of samples
    for (int j = 0; j < pp; j++) for (int64_t t = 0; t < n; t++) V[j * row + t] = s + t - 1 - j >= 0 ? (float)x[s + t - 1 - j] : 0;
    for (int m = 0; m < nx; m++) for (int64_t t = 0; t < n; t++) V[(pp + m) * row + t] = (float)E[-1 - m][s + t];
    for (int64_t t = 0; t < n; t++) y[t] = (float)x[s + t];
    double least = 0, now[MAXP];
    memcpy(now, w, sizeof(double) * p);
    for (int pass = 0;; pass++) {
        memcpy(r, y, sizeof(float) * (size_t)n);
        for (int i = 0; i < p; i++) { const float c = (float)now[i], *const v = V + i * row; for (int64_t t = 0; t < n; t++) r[t] -= c * v[t]; }
        double cost = 0, square = 0;
#pragma omp simd reduction(+ : cost, square) simdlen(32)
        for (int64_t t = 0; t < n; t++) {
            const float a = 1 + fabsf(r[t]);
            int32_t k;
            memcpy(&k, &a, 4);
            cost += (float)k * 0x1p-23f; square += a * a;     // log2, with straight lines between the powers of 2
        }
        cost = cost / (double)n - 127;
        if (pass && !(cost < least)) break;
        memcpy(w, now, sizeof(double) * p);
        least = cost;
        if (pass == FB_AGAIN || !(0.5 * log2(square / (double)n) - cost > FB_TAILS)) break;
        const float narrow = (float)(1 / (exp2(cost) * FB_WIDE));        // a typical miss, which a few far ones hardly move
        for (int64_t t = 0; t < n; t++) { const float u = r[t] * narrow; by[t] = 1 / (1 + u * u); }
        double M[MAXP * MAXP] = {0}, b[MAXP];
        for (int i = 0; i < p; i++) {
            const float *const v = V + i * row;
            for (int64_t t = 0; t < n; t++) r[t] = v[t] * by[t];
            for (int j = 0; j <= i + 1; j++) {                // the last is what they foretell
                const float *const u = j <= i ? V + j * row : y;
                double sum = 0;
#pragma omp simd reduction(+ : sum) simdlen(32)
                for (int64_t t = 0; t < n; t++) sum += (double)r[t] * u[t];
                if (j <= i) M[i * p + j] = sum; else b[i] = sum;
            }
        }
        solve_ls(M, b, p, now, 1e-4);
    }
    free(V);
}
// Fits the p weights of the samples before, and the nx of the errors of the channels before at the
// same moment (E[-1], E[-2], ...), over samples [s, e).
static void fit_block(const int64_t *x, int64_t *const *E, int nx, int64_t s, int64_t e, int p, int16_t *q, int8_t *sh) {
    double M[MAXP * MAXP] = {0}, b[MAXP] = {0};
    int pp = p;
    p += nx;
    int64_t big = 0;
    for (int64_t t = s > pp ? s - pp - 1 : 0; t < e; t++) big |= x[t] < 0 ? ~x[t] : x[t];
    if (pp && big < 1 << 20 && e - s <= 1 << 12) {
        // Nearly the same sum is one step down and to the right of each: only the first column is added up, and all is exact.
        #define FB_AT(t) ((t) >= 0 ? x[t] : 0)
        int64_t A[MAXP + 1];
        for (int j = 0; j < pp + 1; j++) A[j] = 0;
        const int64_t from = s > pp ? s : pp + 1 < e ? pp + 1 : e;    // from here on no index is below 0
        for (int j = 0; j <= pp; j++) {
            int64_t sum = 0;
            const int64_t *y = x - j;
            for (int64_t t = from; t < e; t++) sum += (int64_t)(int32_t)x[t] * (int32_t)y[t];
            for (int64_t t = s; t < from; t++) sum += x[t] * FB_AT(t - j);
            A[j] = sum;                                               // x[t] x[t - j], over the block
        }
        for (int j = 0; j < pp; j++) b[j] = (double)A[j + 1];
        for (int j = 0; j < pp; j++) {                                // the lag j, along its diagonal
            int64_t sum = A[j];
            for (int i = 0; i + j < pp; i++) {
                sum += FB_AT(s - 1 - i) * FB_AT(s - 1 - i - j) - FB_AT(e - 1 - i) * FB_AT(e - 1 - i - j);
                M[(i + j) * p + i] = (double)sum;
            }
        }
        #undef FB_AT
        for (int m = 0; m < nx; m++) {
            const int64_t *v = E[-1 - m];
            double *row = M + (pp + m) * p;
            for (int j = 0; j < pp; j++) {
                double sum = 0;
                #pragma omp simd reduction(+ : sum) simdlen(32)
                for (int64_t t = s > j ? s : j + 1; t < e; t++) sum += (double)v[t] * (double)x[t - 1 - j];
                row[j] = sum;
            }
            for (int q2 = 0; q2 <= m; q2++) {
                const int64_t *u = E[-1 - q2];
                double sum = 0;
                #pragma omp simd reduction(+ : sum) simdlen(32)
                for (int64_t t = s; t < e; t++) sum += (double)v[t] * (double)u[t];
                row[pp + q2] = sum;
            }
            double sum = 0;
            #pragma omp simd reduction(+ : sum) simdlen(32)
            for (int64_t t = s; t < e; t++) sum += (double)v[t] * (double)x[t];
            b[pp + m] = sum;
        }
    } else for (int64_t t = s; t < e; t++) {
        double v[MAXP];
        for (int j = 0; j < pp; j++) v[j] = t - 1 - j >= 0 ? (double)x[t - 1 - j] : 0.0;
        for (int m = 0; m < nx; m++) v[pp + m] = (double)E[-1 - m][t];
        double y = (double)x[t];
        for (int i = 0; i < p; i++) {
            b[i] += v[i] * y;
            for (int j = 0; j <= i; j++) M[i * p + j] += v[i] * v[j];
        }
    }
    double w[MAXP];
    solve_ls(M, b, p, w, 1e-4);
    if (p && e - s >= 64 && e - s <= FB_MOST) fit_again(x, E, nx, s, e, pp, w);
    double top = 0;
    for (int i = 0; i < p; i++) top = fabs(w[i]) > top ? fabs(w[i]) : top;
    int s2 = top < 1 ? 14 : 14 - (int)ceil(log2(top + 1e-9));
    if (s2 < 0) s2 = 0;
    for (int i = 0; i < p; i++) {
        double v = isfinite(w[i]) ? round(w[i] * (1 << s2)) : 0;
        q[i] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
    }
    *sh = (int8_t)s2;
}

// The first stage's prediction of sample t of channel ch, with weights q and shift sh. The other channels' errors at that time stand at `at` in E.
static inline int64_t num_pred1(int64_t *const *X, int64_t *const *E, int64_t at, int ch, int64_t t, const int16_t *q, int p,
                                int nx, int sh) {
    uint64_t acc = 0;                                 // words of 8 bytes may wrap: then the prediction is poor, but the same both ways
    const int64_t lim = t < p ? t : p;
    for (int k = 0; k < lim; k++) acc += (uint64_t)q[k] * (uint64_t)X[ch][t - 1 - k];
    for (int m = 0; m < nx; m++) acc += (uint64_t)q[p + m] * (uint64_t)E[ch - 1 - m][at];
    return (int64_t)(acc + (((uint64_t)1 << sh) >> 1)) >> sh;
}

// A filter as in Monkey's Audio: it predicts its input from the last `order` inputs, saturated to
// 16 bits, and moves each weight by a fixed step toward reducing the error, larger after inputs
// that were large for their time.
#define NN_WIN 4096
typedef struct {
    int order, shift, avg, pos;
    int16_t *w, *in, *dm;    // weights; the inputs; the steps for each input
} NNF;

static void nnf_init(NNF *f, int order, int shift) {
    f->order = order; f->shift = shift; f->avg = 0; f->pos = order;
    f->w = calloc(order, sizeof(int16_t));
    f->in = calloc(order + NN_WIN, sizeof(int16_t));
    f->dm = calloc(order + NN_WIN, sizeof(int16_t));
}
static void nnf_free(NNF *f) { free(f->w); free(f->in); free(f->dm); }

static inline int32_t nnf_pred(const NNF *f) {
    const int16_t *a = f->in + f->pos - f->order, *w = f->w;
    uint32_t s = 0;                                   // may wrap
    for (int k = 0; k < f->order; k++) s += (uint32_t)((int32_t)a[k] * w[k]);
    return (int32_t)(s + (1u << (f->shift - 1))) >> f->shift;
}

// After the filter's error `out` on input `in` is known.
static inline void nnf_update(NNF *f, int64_t in, int64_t out) {
    int16_t *d = f->dm + f->pos - f->order, *w = f->w;
    if (out > 0) for (int k = 0; k < f->order; k++) w[k] = (int16_t)(uint16_t)((uint16_t)w[k] - (uint16_t)d[k]);
    else if (out < 0) for (int k = 0; k < f->order; k++) w[k] = (int16_t)(uint16_t)((uint16_t)w[k] + (uint16_t)d[k]);
    const uint64_t far = in < 0 ? 0 - (uint64_t)in : (uint64_t)in;
    int64_t a = far > (uint64_t)1 << 40 ? (int64_t)1 << 40 : (int64_t)far;   // beyond that all are alike
    int s = in < 0 ? 1 : -1;
    int16_t dv = (int16_t)(a > (int64_t)f->avg * 3 ? 32 * s : a > (int64_t)f->avg * 4 / 3 ? 16 * s : a > 0 ? 8 * s : 0);
    f->avg += (int)(((a > 1 << 24 ? 1 << 24 : a) - f->avg) / 16);
    if (f->pos == f->order + NN_WIN) {   // slide the window back
        memmove(f->in, f->in + NN_WIN, f->order * sizeof(int16_t));
        memmove(f->dm, f->dm + NN_WIN, f->order * sizeof(int16_t));
        f->pos = f->order;
    }
    f->dm[f->pos] = dv;
    f->dm[f->pos - 1] >>= 1;
    f->dm[f->pos - 2] >>= 1;
    if (f->order >= 8) f->dm[f->pos - 8] >>= 1;
    f->in[f->pos] = (int16_t)(in > 32767 ? 32767 : in < -32768 ? -32768 : in);
    f->pos++;
}

// The job's buffer starts with the weights: for each block, for each channel, a byte with the
// shift and whether the channel leans on the channels before (bit 6), then its weights as int16.
// The residuals of the numbers path. Its magnitude's bit length k is coded against the length k0
// that the recent mean size suggests: is it k0? if not, longer or shorter? then by how much, one
// step at a time. Each decision mixes two counters: by the mean size, and by a coarser mean size
// with how far the two predictions (with the filters and without) disagree. The two bits below
// the leading one, and the sign, have adaptive probabilities of their own; the sign's context is
// the sign of that disagreement and of the last residual. Against res_code alone this is 1% to
// 1.6% smaller on audio, temperature, the X-ray and the weather data; most decisions are the
// first one, so it is not much slower.
typedef struct {
    Ctr a[64 * 64], b[16 * 8 * 64];
    int32_t w[64 * 3];
    Res r;                   // for the bits below the leading one
    uint16_t sg[64];         // the sign
    int64_t last;            // the last residual
} NumRes;

static void numres_init(NumRes *m) {
    for (int i = 0; i < 64 * 64; i++) m->a[i] = CTR_INIT;
    for (int i = 0; i < 16 * 8 * 64; i++) m->b[i] = CTR_INIT;
    for (int i = 0; i < 64 * 3; i++) m->w[i] = i % 3 == 2 ? 0 : (1 << 16) / 2;
    res_init(&m->r);
    for (int i = 0; i < 64; i++) m->sg[i] = 32768;
    m->last = 0;
}

#ifndef NR_A
#define NR_A 255
#endif
#ifndef NR_B
#define NR_B 255
#endif
#ifndef NR_L
#define NR_L 24
#endif
static __attribute__((always_inline)) inline int numres_bit(NumRes *m, Coder *c, int bit, int node, int ca, int cb) {
    Ctr *x = &m->a[ca * 64 + node], *y = &m->b[cb * 64 + node];
    int st[3] = {STRETCH[ctr_p(*x)], STRETCH[ctr_p(*y)], 256};
    int32_t *w = &m->w[node * 3];
    int64_t dot = (int64_t)w[0] * st[0] + (int64_t)w[1] * st[1] + (int64_t)w[2] * st[2];
    int dx = (int)(dot >> 16);
    dx = dx < -2047 ? -2047 : dx > 2047 ? 2047 : dx;
    int p = squash(dx);
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    int err = ((bit << 12) - p) * NR_L;
    for (int j = 0; j < 3; j++) w[j] += (st[j] * err) >> 16;
    ctr_upd(x, bit, NR_A);
    ctr_upd(y, bit, NR_B);
    return bit;
}

// Codes res, or decodes it, given ctx (0..63, the recent mean size) and dd, how far the other
// prediction is from the one used.
static __attribute__((always_inline)) inline int64_t numres_code(NumRes *m, Coder *c, int64_t res, int ctx, int64_t dd) {
    uint64_t ad = dd < 0 ? 0 - (uint64_t)dd : (uint64_t)dd;
    int dq = ad == 0 ? 0 : ilog2u(ad) > 7 ? 7 : ilog2u(ad);
    int cq = ctx >> 2 < 15 ? ctx >> 2 : 15, cb = cq * 8 + dq;
    uint64_t mag = c->dec ? 0 : (uint64_t)(res < 0 ? -res : res);
    int k = c->dec ? 0 : ilog2u(mag), k0 = ctx - 2;
    k0 = k0 < 0 ? 0 : k0 > 63 ? 63 : k0;
    if (!numres_bit(m, c, k == k0, 0, ctx, cb)) {
        int up = k0 == 0 ? 1 : k0 == 63 ? 0 : numres_bit(m, c, k > k0, 1, ctx, cb);
        int lim = up ? 63 - k0 : k0, step = 1;
        while (step < lim && numres_bit(m, c, (up ? k - k0 : k0 - k) > step, 2 + up * 24 + (step < 23 ? step : 23), ctx, cb))
            step++;
        k = up ? k0 + step : k0 - step;
    } else {
        k = k0;
    }
    uint64_t v = 0;
    if (k > 0) {
        v = 1;
        int below = k - 1, adapt = below < 2 ? below : 2;
        for (int i = 0; i < adapt; i++) {
            int b = c->dec ? 0 : (int)((mag >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code_p(c, b, &m->r.top[ctx][k][(i << 1) | (int)(v & 1)], 5);
        }
        for (int i = adapt; i < below; i++) {
            int b = c->dec ? 0 : (int)((mag >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code(c, b, 2048);
        }
    }
    int64_t out = (int64_t)v;
    if (v) {
        int sx = (dd > 0) - (dd < 0), sp = (m->last > 0) - (m->last < 0);
        int si = (sx + 1) * 3 + sp + 1 + 9 * (cq < 6 ? cq : 6);
        if (code_p(c, res < 0, &m->sg[si], 6)) out = -out;
    }
    m->last = out;
    return out;
}

static __attribute__((always_inline)) inline void num_run_way(NumJob *j, const int dec) {
    int p = j->p, bits = j->bits, C = j->C;
    int64_t nb = (j->n + BLOCK - 1) / BLOCK, per = 0;
    int off[65];
    for (int ch = 0; ch < C; ch++) { off[ch] = (int)per; per += p + num_nx(ch); }
    int16_t *coef = calloc(nb * per + 1, sizeof(int16_t));
    int8_t *shift = calloc(nb * C + 1, 1);
    uint8_t *use = calloc(nb * C + 1, 1);
    int64_t **E = malloc(C * sizeof *E);               // each channel's errors of the first stage; restoring needs only those of one time
    for (int ch = 0; ch < C; ch++) { E[ch] = calloc(dec ? 1 : j->n + 1, sizeof(int64_t)); if (dec && !E[ch]) j->bad = 1; }
    const int wide = bits > 16 && bits <= 32;          // the filters below take 16 bits, so then the lowest of the errors are left out; 31: no filters
    int64_t head = 0; uint8_t low[64] = {0};
    if (!dec) {
        uint8_t *h = j->buf + (wide ? C : 0);
        for (int64_t b = 0; b < nb; b++) {
            int64_t s = b * BLOCK, e = s + BLOCK < j->n ? s + BLOCK : j->n;
            for (int ch = 0; ch < C; ch++) {
                int nx = num_nx(ch);
                int16_t *q = &coef[b * per + off[ch]];
                int8_t sh0;
                int16_t q0[MAXP];
                fit_block(j->x[ch], E + ch, 0, s, e, p, q0, &sh0);
                double s0 = 0, s1 = 0;
                for (int64_t t = s; t < e; t++) {
                    double d = (double)sub64(j->x[ch][t], num_pred1(j->x, E, t, ch, t, q0, p, 0, sh0));
                    s0 += d * d;
                }
                int with = 0;
                if (nx) {
                    int8_t sh1;
                    int16_t q1[MAXP];
                    fit_block(j->x[ch], E + ch, nx, s, e, p, q1, &sh1);
                    for (int64_t t = s; t < e; t++) {
                        double d = (double)sub64(j->x[ch][t], num_pred1(j->x, E, t, ch, t, q1, p, nx, sh1));
                        s1 += d * d;
                    }
                    // about half a bit a sample for each halving of the squared error, against
                    // 16 bits a weight
                    double gain = 0.5 * (double)(e - s) * log2((s0 + 1) / (s1 + 1));
                    if (gain > 16.0 * nx) {
                        with = 1;
                        memcpy(q, q1, (p + nx) * sizeof *q);
                        shift[b * C + ch] = sh1;
                    }
                }
                if (!with) { memcpy(q, q0, p * sizeof *q); shift[b * C + ch] = sh0; }
                use[b * C + ch] = (uint8_t)with;
                int n2 = with ? nx : 0;
                for (int64_t t = s; t < e; t++)
                    E[ch][t] = sub64(j->x[ch][t], num_pred1(j->x, E, t, ch, t, q, p, n2, shift[b * C + ch]));
                *h++ = (uint8_t)(shift[b * C + ch] | with << 6);
                for (int k = 0; k < p + n2; k++) { *h++ = (uint8_t)q[k]; *h++ = (uint8_t)((uint16_t)q[k] >> 8); }
            }
        }
        if (wide) for (int ch = 0; ch < C; ch++) {
            uint64_t sum = 0; for (int64_t t = 0; t < j->n; t++) sum += (uint64_t)(E[ch][t] < 0 ? -E[ch][t] : E[ch][t]);
            const uint64_t mean = sum / (uint64_t)(j->n + 1); const int z = ilog2u(mean) - 8;
            low[ch] = j->buf[ch] = (uint8_t)(bits > 24 ? 31 : mean < 64 || z > 30 ? 30 : z < 0 ? 0 : z);        // 30: they see nothing. In a channel that hardly sounds they would only add noise
        }
        if (wide && SWITCH("FAST_DEBUG") && !g_trial) { fprintf(stderr, "numbers of %d bits, left out in the filters:", bits); for (int ch = 0; ch < C; ch++) fprintf(stderr, " %d", low[ch]); fprintf(stderr, "\n"); }
        head = h - j->buf;
    } else {
        const uint8_t *h = j->buf, *const stop = h + j->size;
        if (wide) for (int ch = 0; ch < C; ch++) { if (h < stop && *h < 32) low[ch] = *h++; else j->bad = 1; }
        for (int64_t b = 0; b < nb && !j->bad; b++)
            for (int ch = 0; ch < C; ch++) {
                int v = h < stop ? *h++ : 0;
                shift[b * C + ch] = (int8_t)(v & 63);
                use[b * C + ch] = (uint8_t)(v >> 6 & 1);
                int n2 = use[b * C + ch] ? num_nx(ch) : 0;
                int16_t *q = &coef[b * per + off[ch]];
                if (stop - h < 2 * (p + n2)) { j->bad = 1; break; }
                for (int k = 0; k < p + n2; k++) { q[k] = (int16_t)(h[0] | h[1] << 8); h += 2; }
            }
        head = h - j->buf;
        if (j->bad) j->n = 0;
    }
    Res *r = malloc(C * sizeof *r);
    for (int ch = 0; ch < C; ch++) res_init(&r[ch]);
    // Analysis codes small windows many times, and only measures them: there the plain coder,
    // which is cheaper to set up.
    int plain = g_trial;
    NumRes *nr = plain ? NULL : malloc(C * sizeof *nr);
    if (!plain) for (int ch = 0; ch < C; ch++) numres_init(&nr[ch]);
    Coder c;
    if (dec) coder_init_dec(&c, j->buf + head, j->size - head);
    else coder_init_behind(&c, j->buf, head, j->room);
    c.dec = dec;
    int32_t (*lw)[LMS] = calloc(C, sizeof *lw);
    int64_t (*e1)[LMS] = calloc(C, sizeof *e1);
#ifndef NN1
#define NN1 256
#endif
#ifndef NN1S
#define NN1S 13
#endif
#ifndef NN2
#define NN2 32
#endif
#ifndef NN2S
#define NN2S 10
#endif
    const int use_nn = bits <= 32 && low[0] < 31;        // (31: no filters)
    NNF (*nn)[2] = calloc(C, sizeof *nn);
    if (use_nn) for (int ch = 0; ch < C; ch++) { nnf_init(&nn[ch][0], NN1, NN1S); nnf_init(&nn[ch][1], NN2, NN2S); }
    // the recent sizes of the errors with the filters and without, to choose between them
    int64_t (*nc)[2] = calloc(C, sizeof *nc);
    uint32_t *avg = malloc(C * sizeof *avg);
    for (int ch = 0; ch < C; ch++) avg[ch] = 16 * 16;
    for (int64_t t = 0; t < j->n; t++) {
        if (dec && !(t & 255) && coder_over(&c)) break;
        for (int ch = 0; ch < C; ch++) {
            int64_t *x = j->x[ch];
            int64_t bi = (t / BLOCK) * C + ch;
            int n2 = use[bi] ? num_nx(ch) : 0;
            int64_t pred1 = num_pred1(j->x, E, dec ? 0 : t, ch, t, &coef[(t / BLOCK) * per + off[ch]], p, n2, shift[bi]);
            uint64_t sum2 = 0;                        // may wrap, as in num_pred1
            for (int k = 0; k < LMS; k++) sum2 += (uint64_t)(int64_t)lw[ch][k] * (uint64_t)e1[ch][k];
            const int64_t acc2 = (int64_t)(sum2 + 8192);
            const int64_t pn1 = use_nn ? (int64_t)nnf_pred(&nn[ch][0]) * (1ll << low[ch]) : 0, pn2 = use_nn ? (int64_t)nnf_pred(&nn[ch][1]) * (1ll << low[ch]) : 0;
            int64_t pred_no = add64(pred1, acc2 >> 14), pred_nn = add64(pred_no, pn1 + pn2);
            int64_t pred = use_nn && nc[ch][1] <= nc[ch][0] ? pred_nn : pred_no;
            int ctx = ilog2u(avg[ch] >> 2);
            if (ctx >= RES_CTX) ctx = RES_CTX - 1;
            int64_t res;
            if (!plain) {
                int64_t dd = sub64(pred == pred_nn ? pred_no : pred_nn, pred);
                if (!dec) {
                    res = wrap(sub64(x[t], pred), bits);
                    numres_code(&nr[ch], &c, res, ctx, dd);
                } else {
                    res = numres_code(&nr[ch], &c, 0, ctx, dd);
                    x[t] = wrap(add64(pred, res), bits);
                }
            } else if (!dec) {
                res = wrap(sub64(x[t], pred), bits);
                res_code(&r[ch], &c, ctx, zigzag(res));
            } else {
                res = unzigzag(res_code(&r[ch], &c, ctx, 0));
                x[t] = wrap(add64(pred, res), bits);
            }
            uint64_t mag = res < 0 ? 0 - (uint64_t)res : (uint64_t)res;
            uint32_t a = (uint32_t)(mag > (1u << 26) ? (1u << 26) : mag) * 16;
            avg[ch] += a / 8 - avg[ch] / 8;
            int64_t err1 = sub64(x[t], pred1);
            E[ch][dec ? 0 : t] = err1;
            if (use_nn) {
                int64_t a0 = sub64(x[t], pred_no), a1 = sub64(x[t], pred_nn);
                a0 = a0 < 0 ? sub64(0, a0) : a0;
                a1 = a1 < 0 ? sub64(0, a1) : a1;
#ifndef NCR
#define NCR 5
#endif
                nc[ch][0] = add64(nc[ch][0], sub64((int64_t)((uint64_t)a0 << 4), nc[ch][0]) >> NCR);
                nc[ch][1] = add64(nc[ch][1], sub64((int64_t)((uint64_t)a1 << 4), nc[ch][1]) >> NCR);
                int64_t e2 = sub64(err1, pn1);
                nnf_update(&nn[ch][0], err1 >> low[ch], e2);
                nnf_update(&nn[ch][1], e2 >> low[ch], sub64(e2, pn2));
            }
            int sg = (res > 0) - (res < 0);
            for (int k = 0; k < LMS; k++) lw[ch][k] = (int32_t)((uint32_t)lw[ch][k] + (uint32_t)(8 * sg * ((e1[ch][k] > 0) - (e1[ch][k] < 0))));
            memmove(&e1[ch][1], &e1[ch][0], (LMS - 1) * sizeof e1[ch][0]);
            e1[ch][0] = err1;
        }
    }
    if (!dec) { j->size = coder_finish(&c); j->buf = c.out; }
    else j->bad |= coder_over(&c);
    for (int ch = 0; ch < C; ch++) free(E[ch]);
    if (use_nn) for (int ch = 0; ch < C; ch++) { nnf_free(&nn[ch][0]); nnf_free(&nn[ch][1]); }
    free(nn);
    free(nc);
    free(E); free(r); free(lw); free(e1); free(avg); free(coef); free(shift); free(use); free(nr);
}
static void num_run(NumJob *j) { if (j->dec) num_run_way(j, 1); else num_run_way(j, 0); }
static void *num_job(void *a) { num_run(a); return NULL; }

typedef struct {
    int w, c, p, S;
    int64_t o;
    int dec;                 // 0, or 1 + k: floats of w bytes that are decimals of k places
} NumCfg;
// Whole numbers have 4 bytes at most (analyze() tries no others). Decimals stay below 10^15, and what a derived column takes off does too, so 52 bits hold them. It has to be less than 64:
// numres_code() couldn't tell a difference of -2^63 from another.
static int num_bits(const NumCfg *g) { return g->dec ? 52 : 8 * g->w; }

// Floats that are short decimals, such as 996.52, read as the integers they are times 10^k: an
// integer stands for a float only if dividing it by 10^k gives back the same bits. The others are
// exceptions, sent as they are; in their place the integer before is coded.
static const double POW10[] = {1, 10, 100, 1e3, 1e4, 1e5, 1e6};
static inline int dec_from(const uint8_t *s, int w, int k, int64_t *out) {
    uint64_t u = 0;
    for (int b = 0; b < w; b++) u |= (uint64_t)s[b] << (8 * b);
    double v;
    if (w == 8) memcpy(&v, &u, 8);
    else { uint32_t u32 = (uint32_t)u; float f; memcpy(&f, &u32, 4); v = f; }
    double sv = v * POW10[k];
    if (!(sv > -1e15 && sv < 1e15)) return 0;
    int64_t i = llround(sv);
    uint64_t back;
    if (w == 8) { double d = (double)i / POW10[k]; memcpy(&back, &d, 8); }
    else { float f = (float)((double)i / POW10[k]); uint32_t b32; memcpy(&b32, &f, 4); back = b32; }
    if (back != u) return 0;
    *out = i;
    return 1;
}
static inline void dec_to(int64_t i, int w, int k, uint8_t *d) {
    uint64_t u;
    if (w == 8) { double v = (double)i / POW10[k]; memcpy(&u, &v, 8); }
    else { float f = (float)((double)i / POW10[k]); uint32_t b32; memcpy(&b32, &f, 4); u = b32; }
    for (int b = 0; b < w; b++) d[b] = (uint8_t)(u >> (8 * b));
}

// Bits at the bottom that are the same in nearly all words of a channel, as in sound of 24 bits in words of 32: how many, and what they are. Words that have others, such as those of a header, are
// sent as they are, and in their place stands the word before
typedef struct { int least, any; uint8_t z[64]; uint32_t is[64]; } NumLow;
static int64_t num_low(int64_t **X, const NumCfg *g, int64_t rows, NumLow *l) {        // returns how many words are odd
    enum { SPOTS = 32, SPOT = 32 };
    *l = (NumLow){0};
    if (g->dec || g->w < 2 || rows < 64) return 0;
    int64_t odd = 0; l->least = 31;
    for (int ch = 0; ch < g->c; ch++) {
        const int64_t *const x = X[ch]; int64_t many[65] = {0}; int z = 8 * g->w - 8;       // many[k]: words that have k bits right
        // each bit as in three of five words or more, since any one of them may be odd
        const uint64_t a = (uint64_t)x[rows / 6], b = (uint64_t)x[rows / 3], m = (uint64_t)x[rows / 2], e = (uint64_t)x[rows / 3 * 2], f = (uint64_t)x[rows / 6 * 5], s1 = a ^ b ^ m, c1 = (a & b) | (m & (a ^ b)), s2 = s1 ^ e ^ f, c2 = (s1 & e) | (f & (s1 ^ e)), ref = (c1 & c2) | (s2 & (c1 | c2));
        #define NUM_RIGHT(v) (__builtin_ctzll(((uint64_t)(v) ^ ref) | (uint64_t)1 << 63))
        #define NUM_LEAST(of) ({ int k_ = 0; for (int64_t n_ = 0; k_ < z && (n_ += many[k_]) <= (of) / 128; ) k_++; k_; })
        for (int s = 0; s < SPOTS && many[0] <= SPOTS * SPOT / 128; s++) { const int64_t from = rows < SPOTS * SPOT ? (rows - SPOT) * s / SPOTS : (rows - SPOT) / (SPOTS + 1) * (s + 1); for (int i = 0; i < SPOT; i++) many[NUM_RIGHT(x[from + i])]++; }
        z = NUM_LEAST(SPOTS * SPOT);
        if (z) {
            memset(many, 0, sizeof many); int64_t moves = 0, bad = 0, best = 0; int is = 0;
            for (int64_t t = 0; t < rows; t++) many[NUM_RIGHT(x[t])]++, moves += t && x[t] != x[t - 1];
            z = NUM_LEAST(rows); for (int k = 0; k < z; k++) bad += many[k];
            if (bad) {                                       // each bit is saved wherever the value changes, and each odd word is sent, which costs far more than a rare value does in a column of a table
                bad = 0; for (int k = 1; k <= z; k++) { bad += many[k - 1]; const int64_t gain = k * moves - bad * (8 * g->w + 12); if (gain > best) best = gain, is = k; }
                z = is;
            }
            for (int k = 0; k < z; k++) odd += many[k];
        }
        #undef NUM_RIGHT
        #undef NUM_LEAST
        l->z[ch] = (uint8_t)z; l->is[ch] = (uint32_t)ref & (uint32_t)(((uint64_t)1 << z) - 1); l->any |= z; if (z < l->least) l->least = z;
    }
    return odd;
}
// Reads the words of [o, o + rows * w * c) into channel arrays.
static int64_t **num_split(const uint8_t *in, NumCfg g, int64_t rows) {
    int64_t **X = malloc(g.c * sizeof *X);
    int bits = 8 * g.w;
    for (int ch = 0; ch < g.c; ch++) {
        X[ch] = malloc((rows + 1) * sizeof(int64_t));
        for (int64_t t = 0; t < rows; t++) {
            const uint8_t *s = in + g.o + (t * g.c + ch) * g.w;
            if (g.dec) {
                if (!dec_from(s, g.w, g.dec - 1, &X[ch][t])) X[ch][t] = t ? X[ch][t - 1] : 0;
                continue;
            }
            uint64_t u = 0;
            for (int b = 0; b < g.w; b++) u |= (uint64_t)s[b] << (8 * b);
            X[ch][t] = wrap((int64_t)u, bits);
        }
    }
    return X;
}

// The tree that codes a residual's bit length z. Every node asks "is z at least t?", so a decision
// means the same in every context, and the lengths that the plane has most are near the root: two
// or three decisions, where a balanced tree takes four or five. It is stored as its leaves' depths.
#define ZLEAF 64
typedef struct { uint8_t t[32], kid[32][2]; } ZTree;

static int ztree_build(ZTree *z, const uint8_t *depth, int *leaf, int *node, int d, int leaves) {
    if (*leaf >= leaves - 1 || depth[*leaf] <= d || *node >= 31) return ZLEAF + (*leaf < leaves ? (*leaf)++ : leaves - 1);
    int me = (*node)++;
    z->kid[me][0] = (uint8_t)ztree_build(z, depth, leaf, node, d + 1, leaves);
    z->t[me] = (uint8_t)*leaf;
    z->kid[me][1] = (uint8_t)ztree_build(z, depth, leaf, node, d + 1, leaves);
    return me;
}

// The depths of the best such tree for these counts, by dynamic programming over ranges of leaves.
static void ztree_depths(const int64_t *cnt, int leaves, uint8_t *depth) {
    int64_t cost[32][32], sum[33] = {0};
    int cut[32][32];
    for (int i = 0; i < leaves; i++) { sum[i + 1] = sum[i] + cnt[i] + 1; cost[i][i] = 0; depth[i] = 0; }
    for (int len = 2; len <= leaves; len++)
        for (int i = 0; i + len <= leaves; i++) {
            int j = i + len - 1;
            cost[i][j] = INT64_MAX;
            for (int k = i; k < j; k++)
                if (cost[i][k] + cost[k + 1][j] < cost[i][j]) { cost[i][j] = cost[i][k] + cost[k + 1][j]; cut[i][j] = k; }
            cost[i][j] += sum[j + 1] - sum[i];
        }
    int st[64][2], sp = 0;
    st[sp][0] = 0; st[sp++][1] = leaves - 1;
    while (sp) {
        int i = st[--sp][0], j = st[sp][1];
        if (i == j) continue;
        for (int k = i; k <= j; k++) depth[k]++;
        st[sp][0] = i; st[sp++][1] = cut[i][j];
        st[sp][0] = cut[i][j] + 1; st[sp++][1] = j;
    }
}

#include "lapped.h"
#include "derive.h"

static int lapped_encode(const uint8_t *in, int64_t n, NumCfg g, Buf *out);
enum { IN_EDGE = 5 };                                   // the depth of the bytes around rows. They hold no rows themselves: 60 levels of them would take 2 MB each where pages are large
static void rest_encode(const uint8_t *in, int64_t n, Buf *out);
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth);
static void lapped_decode(Rd *r, uint8_t *out, int64_t n);

static inline int64_t word_at(const uint8_t *s, int w) {
    uint64_t u = 0;
    for (int b = 0; b < w; b++) u |= (uint64_t)s[b] << (8 * b);
    return wrap((int64_t)u, 8 * w);
}

// Where the rows of a table begin. After a header that is no whole number of rows long, the first columns would be those of
// the next row, and what some columns say about another would come at the wrong time. For each split of the row, the steps of
// the columns before it are taken a row later. The determinant of the steps' covariance shrinks with every
// linear relation between them, of two columns or of many, so the split with the least is where the rows begin.
static int64_t row_start(const uint8_t *in, int64_t n, NumCfg g) {
    enum { ROWS = 1024, MOST = 64 };
    const int c = g.c;
    const int64_t rows = (n - g.o) / (g.w * c), look = rows - 2 < ROWS ? rows - 2 : ROWS;
    if (c < 2 || c > MOST || look < 256 || look < 8 * c || g.o + (int64_t)g.w * c > n / 4) return g.o;
    const uint8_t *const at = in + g.o + (rows - look - 2) / 2 * g.w * c;
    float *d = malloc(sizeof(float) * c * (look + 1));
    double *same = malloc(sizeof(double) * 3 * c * c), *next = same + c * c, *L = next + c * c;
    for (int k = 0; k < c; k++) {
        float *x = d + k * (look + 1);
        double mean = 0, var = 0;
        for (int64_t t = 0; t <= look; t++) {
            x[t] = (float)wrap(sub64(word_at(at + ((t + 1) * c + k) * g.w, g.w), word_at(at + (t * c + k) * g.w, g.w)), 8 * g.w);
            mean += fabs(x[t]);
        }
        const float far = (float)(6 * mean / (double)(look + 1));   // a few jumps would outweigh all the rest
        for (int64_t t = 0; t <= look; t++) { x[t] = x[t] > far ? far : x[t] < -far ? -far : x[t]; var += (double)x[t] * x[t]; }
        const float unit = var > 0 ? (float)(1 / sqrt(var)) : 0;
        for (int64_t t = 0; t <= look; t++) x[t] *= unit;
    }
    for (int i = 0; i < c; i++) for (int j = 0; j < c; j++) {
        const float *x = d + i * (look + 1), *y = d + j * (look + 1);
        float a = 0, b = 0;
#pragma omp simd reduction(+ : a, b)
        for (int64_t t = 0; t < look; t++) { a += x[t] * y[t]; b += x[t + 1] * y[t]; }
        same[i * c + j] = a; next[i * c + j] = b;             // i a row after j
    }
    double least = 0, none = 0;
    int best = 0;
    for (int r = 0; r < c; r++) {
        double sum = 0;                                       // the logarithm of the determinant, by Cholesky
        for (int i = 0; i < c; i++) for (int j = 0; j <= i; j++) {
            double v = i == j ? 1 + 1e-5 : i >= r && j < r ? next[j * c + i] : same[i * c + j];
            for (int k = 0; k < j; k++) v -= L[i * c + k] * L[j * c + k];
            if (i == j) { v = v > 1e-6 ? v : 1e-6; sum += log2(v); L[i * c + i] = sqrt(v); }
            else L[i * c + j] = v / L[j * c + j];
        }
        if (!r) none = least = sum;
        else if (sum < least) { least = sum; best = r; }
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "row start: %d of %d, %.2f bits a row less\n", best, c, (none - least) / 2);
    int64_t o = none - least > 0.015 ? g.o + (int64_t)best * g.w : g.o;
    // rows of a header: the steps out of them are far larger than any in the table, and in many columns at once
    int64_t skip = 0;
    int far[64] = {0};
    for (int k = 0; k < c; k++) {
        double most = 0;
        for (int64_t t = 0; t < look; t++) {
            const double v = fabs((double)wrap(sub64(word_at(at + ((t + 1) * c + k) * g.w, g.w), word_at(at + (t * c + k) * g.w, g.w)), 8 * g.w));
            most = v > most ? v : most;
        }
        for (int64_t t = 0; t < 64; t++) {
            const uint8_t *const p = in + o + (t * c + k) * g.w;
            if (fabs((double)wrap(sub64(word_at(p + c * g.w, g.w), word_at(p, g.w)), 8 * g.w)) > 8 * most + 16) far[t]++;
        }
    }
    for (int64_t t = 0; t < 64; t++) if (far[t] * 4 >= c) skip = t + 1;
    free(d); free(same);
    return o + skip * c * g.w;
}

static __thread int g_rows_known;              // a table from text, whose rows begin at 0
static uint8_t *hold(int64_t n);
static void holds(int64_t more);
static int num_parts(int64_t samples) { return samples >> 22 < MAXJOBS ? (int)(samples >> 22) : MAXJOBS; }    // at least so many, so that each takes 100 MB of memory at most to restore
static void num_encode(const uint8_t *in, int64_t n, NumCfg g, Buf *out) {
    if (g.o > n) g.o = 0;                                  // as in grid_encode()
    if (g.c >= 2 && !g_trial && !g_rows_known) g.o = row_start(in, n, g);
    if (g.w == 2 && g.c == 1 && !g.dec && !g_trial && lapped_encode(in, n, g, out)) return;
    int64_t rows = (n - g.o) / (g.w * g.c);
    int64_t tail = g.o + rows * g.w * g.c;
    if (g.S < num_parts(rows * g.c)) g.S = num_parts(rows * g.c);
    int64_t **X = num_split(in, g, rows);
    NumLow low; int64_t odd = num_low(X, &g, rows, &low);
    const int bits = num_bits(&g) - low.least;
    put_u64(out, g.w + 16 * !!low.any); put_u64(out, g.c); put_u64(out, g.p); put_u64(out, g.S); put_u64(out, g.o);
    put_u64(out, g.dec);
    if (low.any) {
        for (int ch = 0; ch < g.c; ch++) put_u64(out, low.z[ch] | (uint64_t)low.is[ch] << 5);
        put_u64(out, odd);
        int64_t step[64] = {0};                              // how far apart neighbors are, on average
        if (odd) for (int ch = 0; ch < g.c; ch++) { for (int64_t t = 1; t < rows; t++) step[ch] += llabs(X[ch][t] - X[ch][t - 1]); step[ch] /= rows; }
        for (int64_t i = 0, last = 0; i < rows * g.c && odd; i++) {
            const int ch = (int)(i % g.c); int64_t *const x = &X[ch][i / g.c];
            if (!(((uint64_t)*x ^ low.is[ch]) & (((uint64_t)1 << low.z[ch]) - 1))) continue;
            put_u64(out, i - last); last = i; odd--;
            put(out, in + g.o + i * g.w, g.w);
            // the same one with the usual low bits, or the one before if it is far from that, as in a header
            const int64_t was = i >= g.c ? x[-1] : low.is[ch], as = (int64_t)((((uint64_t)*x >> low.z[ch]) << low.z[ch]) | low.is[ch]);
            *x = llabs(as - was) <= 8 * step[ch] ? as : was;
        }
        for (int ch = 0; ch < g.c; ch++) for (int64_t t = 0; t < rows; t++) X[ch][t] >>= low.z[ch];
    }
    if (g.dec) {   // the exceptions: how many, then each one's distance from the last, and its bytes
        int64_t ne = 0, last = 0, v;
        for (int64_t i = 0; i < rows * g.c; i++) ne += !dec_from(in + g.o + i * g.w, g.w, g.dec - 1, &v);
        put_u64(out, ne);
        for (int64_t i = 0; i < rows * g.c; i++)
            if (!dec_from(in + g.o + i * g.w, g.w, g.dec - 1, &v)) {
                put_u64(out, i - last);
                last = i;
                put(out, in + g.o + i * g.w, g.w);
            }
    }
    // the bytes around the words: the leading ones, then the trailing ones
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    memcpy(edge, in, g.o);
    memcpy(edge + g.o, in + tail, n - tail);
    rest_encode(edge, g.o + (n - tail), out);
    free(edge);
    {   // the channels that others give, the last first, while all it needs is as it was
        Derived dv[DV_MAXC];
        int nd = g_trial || g.c < 3 ? 0 : dv_find(X, g.c, rows, dv);
        if (g.c >= 3) put_u64(out, nd);
        for (int i = 0; i < nd; i++) {
            const Derived *d = &dv[i];
            put(out, &d->y, 1); put(out, &d->k, 1); put(out, &d->deg, 1); put(out, d->p, d->k);
            put(out, d->mid, 4 * d->k); put(out, d->inv, 4 * d->k); put(out, d->w, 4 * d->nt);
        }
        for (int i = nd - 1; i >= 0; i--) dv_apply(&dv[i], X, 0, rows, -1, bits);
        const int64_t held = g_held;
        for (int ch = 0; ch < g.c; ch++) {   // the values of those with gaps, as the distances between them
            int64_t *v, m = 0;
            int given = 0;
            for (int i = 0; i < nd; i++) given |= dv[i].y == ch;
            if (!g_trial && !given && g_held + 8 * (rows < 1 << 20 ? rows : (1 << 20) + 1) <= g_hold_most) m = dv_ranks(X[ch], rows, &v, bits);
            put_u64(out, m);
            if (!m) continue;
            holds(8 * m);
            put_u64(out, zigzag(v[0]));
            Res *res = malloc(sizeof *res);
            Coder c;
            res_init(res);
            coder_init_enc(&c, m * 12);
            for (int64_t i = 1, a = 0, z = 0; i < m; i++) {
                res_code(res, &c, (int)(a * 8 + z), (uint64_t)(v[i] - v[i - 1] - 1));
                z = a; a = ilog2u((uint64_t)(v[i] - v[i - 1] - 1)); a = a > 7 ? 7 : a;
            }
            int64_t size = coder_finish(&c);
            put_u64(out, size); put(out, c.out, size);
            free(c.out); free(res); free(v);
        }
        g_held = held;
    }
    int nj = g.S;
    NumJob *jobs = calloc(nj, sizeof *jobs);
    int64_t per = (rows + g.S - 1) / g.S;
    for (int s = 0; s < g.S; s++) {
        int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per);
        NumJob *j = &jobs[s];
        int64_t **xs = malloc(g.c * sizeof *xs);
        for (int ch = 0; ch < g.c; ch++) xs[ch] = X[ch] + st;
        const int64_t room = g.c * (len * (8 + 3) + (len / BLOCK + 1) * (2 * (g.p + NXMAX) + 1)) + 128;     // what comes before the coded part takes no more than its share of it
        *j = (NumJob){g.p, bits, 0, g.c, xs, len, got(malloc((size_t)room)), 0};
        j->room = room;
    }
    run_all(num_job, jobs, sizeof *jobs, nj);
    for (int i = 0; i < nj; i++) {
        put_u64(out, jobs[i].size);
        put(out, jobs[i].buf, jobs[i].size);
        free(jobs[i].buf);
        free(jobs[i].x);
    }
    for (int ch = 0; ch < g.c; ch++) free(X[ch]);
    free(X);
    free(jobs);
}

// A segment, back to bytes. Its values take 8 bytes each and as much again while they are coded, so each segment gets its room only while it is worked on.
typedef struct { NumJob j; const NumCfg *g; const NumLow *low; int64_t **vals; const int64_t *nv; const Derived *dv; int nd; uint8_t *out; } NumBack;
static void *num_back(void *a) {
    NumBack *const b = a;
    const NumCfg g = *b->g;
    const int64_t len = b->j.n;
    const int bits = b->j.bits;
    int64_t *X[64];
    for (int ch = 0; ch < g.c; ch++) if (!(X[ch] = malloc((size_t)(len + 1) * sizeof(int64_t)))) b->j.bad = 1;
    b->j.x = X;
    if (!b->j.bad) num_run(&b->j);
    if (!b->j.bad) {
        for (int ch = 0; ch < g.c; ch++) if (b->nv[ch]) {
            const int64_t zero = dv_rank0(b->nv[ch], bits), last = b->nv[ch] - 1;
            for (int64_t t = 0; t < len; t++) { const int64_t k = add64(X[ch][t], zero); X[ch][t] = b->vals[ch][k < 0 ? 0 : k > last ? last : k]; }
        }
        for (int i = 0; i < b->nd; i++) dv_apply(&b->dv[i], X, 0, len, 1, bits);
        for (int ch = 0; ch < g.c; ch++) for (int64_t t = 0; t < len; t++) {
            const uint64_t u = (uint64_t)X[ch][t] << b->low->z[ch] | b->low->is[ch];
            uint8_t *const d = b->out + (t * g.c + ch) * g.w;
            if (g.dec) dec_to(X[ch][t], g.w, g.dec - 1, d);
            else for (int k = 0; k < g.w; k++) d[k] = (uint8_t)(u >> (8 * k));
        }
    }
    for (int ch = 0; ch < g.c; ch++) free(X[ch]);
    return NULL;
}
static void num_decode(Rd *r, uint8_t *out, int64_t n) {
    NumCfg g;
    const int form = (int)get_in(r, 0, 31); g.w = form & 15;
    if (!form) { lapped_decode(r, out, n); return; }
    g.c = (int)get_in(r, 1, 64); g.p = (int)get_in(r, 0, MAXP - NXMAX - 1); g.S = (int)get_in(r, 1, MAXJOBS); g.o = get_in(r, 0, n);
    g.dec = (int)get_in(r, 0, sizeof POW10 / sizeof *POW10);
    must(g.dec ? form == 4 || form == 8 : g.w >= 1 && g.w <= 4);
    NumLow low = {0};
    if (form & 16) {
        low.least = 32;
        for (int ch = 0; ch < g.c; ch++) {
            const uint64_t v = get_u64(r); const int z = (int)(v & 31);
            must(z <= 8 * g.w - 8 && !(v >> 5 >> z));
            low.z[ch] = (uint8_t)z; low.is[ch] = (uint32_t)(v >> 5); low.least = z < low.least ? z : low.least;
        }
    }
    int64_t rows = (n - g.o) / (g.w * g.c);
    must(g.S >= num_parts(rows * g.c));
    int64_t ne = 0, *epos = NULL;
    const uint8_t *eraw = NULL;
    if (g.dec || form & 16) {
        const int64_t room = (r->n - r->i) / (1 + g.w), words = rows * g.c;
        ne = get_in(r, 0, room < words ? room : words);           // no word is one twice
        epos = got(malloc((ne + 1) * sizeof *epos));
        uint8_t *raw = got(malloc(ne * g.w + 1));
        for (int64_t e = 0, last = 0; e < ne; e++) {
            last += get_in(r, 0, rows * g.c - 1 - last);
            epos[e] = last;
            memcpy(raw + e * g.w, get_bytes(r, g.w), g.w);
        }
        eraw = raw;
    }
    int64_t tail = g.o + rows * g.w * g.c;
    uint8_t *edge = got(malloc(g.o + (n - tail) + 1));
    decompress_body(r, edge, g.o + (n - tail), IN_EDGE);
    memcpy(out, edge, g.o);
    memcpy(out + tail, edge + g.o, n - tail);
    free(edge);
    Derived dv[DV_MAXC];
    int nd = g.c >= 3 ? (int)get_in(r, 0, DV_MAXC) : 0;
    for (int i = 0; i < nd; i++) {
        Derived *d = &dv[i];
        memset(d, 0, sizeof *d);
        const uint8_t *p = get_bytes(r, 3);
        d->y = p[0]; d->k = p[1]; d->deg = p[2];
        must(d->y < g.c && d->k >= 1 && d->k <= 3 && d->deg <= DV_DEG);
        d->nt = dv_terms(d->k, d->deg);
        must(d->nt <= DV_TERMS);
        p = get_bytes(r, d->k + 8 * d->k + 4 * d->nt);
        memcpy(d->p, p, d->k); p += d->k;
        for (int k = 0; k < d->k; k++) must(d->p[k] < g.c);
        memcpy(d->mid, p, 4 * d->k); memcpy(d->inv, p + 4 * d->k, 4 * d->k); memcpy(d->w, p + 8 * d->k, 4 * d->nt);
    }
    int64_t **vals = calloc(g.c, sizeof *vals), *nv = calloc(g.c, sizeof *nv);
    for (int ch = 0; ch < g.c; ch++) {
        nv[ch] = get_in(r, 0, rows < (1 << 20) + 1 ? rows : (1 << 20) + 1);
        if (!nv[ch]) continue;
        int64_t *v = vals[ch] = (int64_t *)hold(8 * nv[ch]);
        v[0] = unzigzag(get_u64(r));
        int64_t size = (int64_t)get_u64(r);
        Res *res = malloc(sizeof *res);
        Coder c;
        res_init(res);
        coder_init_dec(&c, get_bytes(r, size), size);
        for (int64_t i = 1, a = 0, z = 0; i < nv[ch]; i++) {
            uint64_t d = res_code(res, &c, (int)(a * 8 + z), 0);
            v[i] = add64(v[i - 1], (int64_t)(1 + d));
            z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
        }
        must(!coder_over(&c));
        free(res);
    }
    NumBack *const jobs = got(calloc((size_t)g.S, sizeof *jobs));
    const int64_t per = (rows + g.S - 1) / g.S;
    for (int s = 0; s < g.S; s++) {
        const int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per), size = (int64_t)get_u64(r);
        jobs[s] = (NumBack){{g.p, num_bits(&g) - low.least, 1, g.c, NULL, len, (uint8_t *)get_bytes(r, size), size}, &g, &low, vals, nv, dv, nd, out + g.o + (len ? st : 0) * g.c * g.w};
        must((len + BLOCK - 1) / BLOCK * g.c * (1 + 2 * g.p) <= size);   // the weights
    }
    run_all(num_back, jobs, sizeof *jobs, g.S);
    for (int s = 0; s < g.S; s++) must(!jobs[s].j.bad);
    free(jobs);
    for (int ch = 0; ch < g.c; ch++) free(vals[ch]);
    free(vals); free(nv);
    for (int64_t e = 0; e < ne; e++) memcpy(out + g.o + epos[e] * g.w, eraw + e * g.w, g.w);
    free(epos); free((void *)eraw);
}

// Samples that are a lossy codec's output, as the blocks that they came from, then what the blocks
// leave of them, then the samples that no block explains, as numbers.
static int lapped_encode(const uint8_t *in, int64_t n, NumCfg g, Buf *out) {
    static __thread int inside;                    // the samples left over are coded as they are
    const int64_t begun = out->n;
    int64_t N = (n - g.o) / 2;
    if (inside || N < 8 * LP_LONG) return 0;
    int16_t *x = malloc(2 * N + 2);
    memcpy(x, in + g.o, 2 * N);
    LapBlk *blk = malloc(sizeof(LapBlk) * (N / LP_GRID + 64));
    int run[65], runs = lap_find(x, N, blk, run, 64), cnt = run[runs];
    int64_t got = 0, total = 0;
    for (int i = 0; i < runs; i++) got += blk[run[i + 1] - 1].c - blk[run[i]].c;
    for (int i = 0; i < cnt; i++) total += lp_m(blk[i].t);
    if (got < N / 8) { free(x); free(blk); return 0; }
    int16_t *q = malloc(2 * total), *lev = malloc(2 * total), *y = malloc(2 * LP_POSTS * cnt);
    lap_analyze(x, N, blk, cnt, q, lev, y);
    double *sum = calloc(N, sizeof(double));
    lap_synth(blk, cnt, q, lev, sum, N);
    LapPredictor *m = malloc(sizeof *m);
    lap_predictor(m);
    int64_t hist[2][16] = {{0}};
    uint8_t depth[2][16];
    int16_t *qq = q;
    for (int i = 0; i < cnt; qq += lp_m(blk[i++].t)) {
        int end = lp_m(blk[i].t);
        while (end > 0 && qq[end - 1] == 0) end--;
        for (int k = 0; k < end; k++) hist[blk[i].t][ilog2u((uint64_t)abs(qq[k]))]++;
    }
    put_u64(out, 0); put_u64(out, g.o); put_u64(out, runs);
    for (int t = 0; t < 2; t++) {
        int leaf = 0, node = 1;
        ztree_depths(hist[t], 16, depth[t]);
        ztree_build(&m->zt[t], depth[t], &leaf, &node, 0, 16);
        for (int i = 0; i < 16; i += 2) { uint8_t v = (uint8_t)(depth[t][i] | depth[t][i + 1] << 4); put(out, &v, 1); }
    }
    Coder c;
    coder_init_enc(&c, total * 3 + cnt * 200 + N * 5);
    int64_t at = 0, left = 0;
    qq = q;
    int16_t *ll = lev;
    for (int i = 0; i < runs; i++) {
        LapBlk *b = blk + run[i];
        int k = run[i + 1] - run[i];
        put_u64(out, b->c - at); put_u64(out, k); put_u64(out, b->l * 2 + b->t);
        for (int j = 0; j < k; j++) {
            lap_block(m, &c, b + j, y + (int64_t)LP_POSTS * (run[i] + j), ll, qq);
            qq += lp_m(b[j].t); ll += lp_m(b[j].t);
        }
        lap_rest(m, &c, sum, x, b->c, b[k - 1].c);
        memmove(x + left, x + at, 2 * (b->c - at));
        left += b->c - at;
        at = b[k - 1].c;
    }
    memmove(x + left, x + at, 2 * (N - at));
    left += N - at;
    int64_t size = coder_finish(&c);
    put_u64(out, size); put(out, c.out, size);
    // Pure tones with hardly any noise look like it as well. Does it pay? A piece of the longest run as numbers tells
    int longest = 0;
    #define RUN(i) (blk[run[(i) + 1] - 1].c - blk[run[i]].c)
    for (int i = 1; i < runs; i++) if (RUN(i) > RUN(longest)) longest = i;
    const int64_t piece = RUN(longest) < 1 << 17 ? RUN(longest) : 1 << 17;
    #undef RUN
    Buf plain = {0};
    inside = 1; num_encode(in + g.o + 2 * (int64_t)blk[run[longest]].c, 2 * piece, (NumCfg){2, 1, g.p, 1, 0, 0}, &plain); inside = 0;
    const int pays = (double)size * (double)piece < (double)plain.n * (double)got;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lapped: %d runs, %d blocks, %ld of %ld samples in %ld bytes; as numbers, %ld take %ld%s\n", runs, cnt, (long)got, (long)N, (long)size, (long)piece, (long)plain.n, pays ? "" : ": not taken");
    free(plain.p);
    if (!pays) { out->n = begun; free(c.out); free(m); free(sum); free(q); free(lev); free(y); free(blk); free(x); return 0; }
    // the bytes around the samples, then the samples left over
    int64_t tail = g.o + 2 * N;
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    memcpy(edge, in, g.o);
    memcpy(edge + g.o, in + tail, n - tail);
    rest_encode(edge, g.o + (n - tail), out);
    inside = 1;
    num_encode((uint8_t *)x, 2 * left, (NumCfg){2, 1, g.p, left > 65536 ? g.S : 1, 0, 0}, out);
    inside = 0;
    free(edge); free(c.out); free(m); free(sum); free(q); free(lev); free(y); free(blk); free(x);
    return 1;
}

static void lapped_decode(Rd *r, uint8_t *out, int64_t n) {
    lap_init();
    deeper();
    int64_t o = get_in(r, 0, n), N = (n - o) / 2, room = 0;
    int runs = (int)get_in(r, 1, 64);
    int64_t cnt = 0;
    LapPredictor *m = malloc(sizeof *m);
    lap_predictor(m);
    for (int t = 0; t < 2; t++) {
        uint8_t depth[16];
        for (int i = 0; i < 16; i += 2) { uint8_t v = *get_bytes(r, 1); depth[i] = v & 15; depth[i + 1] = v >> 4; }
        int leaf = 0, node = 1;
        ztree_build(&m->zt[t], depth, &leaf, &node, 0, 16);
        must(node > 1);                               // there is a root
    }
    int64_t start[65];
    int num[65], first[65];
    // centers are LP_SHORT samples apart, or more
    for (int i = 0; i < runs; i++) { start[i] = get_in(r, 0, N); num[i] = (int)get_in(r, 1, N / LP_SHORT + 1 < INT32_MAX ? N / LP_SHORT + 1 : INT32_MAX); first[i] = (int)get_in(r, 0, 3); room += num[i]; }
    int64_t size = get_u64(r);
    Coder c;
    coder_init_dec(&c, get_bytes(r, size), size);
    LapBlk *blk = got(malloc(sizeof(LapBlk) * (room + 1)));
    int16_t *q = got(malloc(2 * (N + 8 * LP_LONG))), *lev = got(malloc(2 * (N + 8 * LP_LONG))), *x = got(malloc(2 * N + 2)), y[LP_POSTS];
    double *sum = got(calloc(N + 1, sizeof(double)));
    int64_t at = 0, left = 0;
    for (int i = 0; i < runs; i++) {
        LapBlk *b = blk + cnt;
        int16_t *qq = q, *ll = lev;
        b[0] = (LapBlk){at + start[i], (uint8_t)(first[i] & 1), (uint8_t)(first[i] >> 1), 0};
        for (int j = 0; j < num[i]; j++) {
            if (j) b[j] = (LapBlk){b[j - 1].c + (lp_m(b[j - 1].t) + lp_m(b[j - 1].r)) / 2, b[j - 1].r, b[j - 1].t, 0};
            must(b[j].c <= N && !coder_over(&c));     // so q and lev have room
            lap_block(m, &c, b + j, y, ll, qq);
            qq += lp_m(b[j].t); ll += lp_m(b[j].t);
        }
        cnt += num[i];
        lap_synth(b, num[i], q, lev, sum, N);
        lap_rest(m, &c, sum, x, b->c, b[num[i] - 1].c);
        left += b->c - at;
        at = b[num[i] - 1].c;
    }
    must(!coder_over(&c));
    left += N - at;
    free(sum); free(q); free(lev); free(m);           // 6 times the data, before more is taken
    int64_t tail = o + 2 * N;
    uint8_t *edge = got(malloc(o + (n - tail) + 1));
    decompress_body(r, edge, o + (n - tail), IN_EDGE);
    memcpy(out, edge, o);
    memcpy(out + tail, edge + o, n - tail);
    int16_t *more = got(malloc(2 * left + 2)), *mm = more;
    num_decode(r, (uint8_t *)more, 2 * left);
    g_nested--;
    at = 0;
    for (int i = 0, k = 0; i <= runs; i++) {
        int64_t to = i < runs ? blk[k].c : N;
        memcpy(x + at, mm, 2 * (to - at));
        mm += to - at;
        if (i < runs) { k += num[i]; at = blk[k - 1].c; }
    }
    memcpy(out + o, x, 2 * N);
    free(more); free(edge); free(x); free(blk);
}

// ---------------------------------------------------------------- grid
// A band of rows, all planes, pixel by pixel. Each plane is predicted by a blend of five simple
// predictors, each weighted by how wrong it was just around the pixel. The residual is coded in a
// context of the errors nearby and, for the planes after the first, of the first plane's residual
// at the same pixel, which also corrects the prediction's bias.
// The least-squares predictor's inputs: 4 pixels of this row, from two to the left on, then 35 of the five rows above; the last few
// are of the planes before.
#define GLEFT 4
#define GUPS 35
#define GSP (GLEFT + GUPS)
#define GK (GSP + 6)
#define GPAD 8             // pixels that a row is lengthened by on each side
static const int8_t GUP[GUPS][2] = {   // rows up, and pixels to the right
    {1, -5}, {1, -4}, {1, -3}, {1, -2}, {1, -1}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5},
    {2, -4}, {2, -3}, {2, -2}, {2, -1}, {2, 0}, {2, 1}, {2, 2}, {2, 3}, {2, 4},
    {3, -3}, {3, -2}, {3, -1}, {3, 0}, {3, 1}, {3, 2}, {3, 3},
    {4, -2}, {4, -1}, {4, 0}, {4, 1}, {4, 2},
    {5, -1}, {5, 0}, {5, 1}
};
#define GRIDGE 1e-6        // of the fit, against the inputs' mean square
#define GSTEP 4            // the fit reads every so many rows
#define OLS_ROWS 64        // rows a set of its weights covers, or more: at least so many pixels
#define OLS_PIXELS 65536
#define OLS_Q 12           // fractional bits of its weights
#include "pixel.h"
typedef struct {
    int32_t *x[4];           // the band's rows of each plane
    int64_t rows;
    int W, C, lo[4], hi[4], dec;
    uint8_t *buf;
    int64_t size;
    int bad;                 // set if there was too little to decode from
    const struct PlaneState *after;    // starts with what was learned there; or NULL
    struct PlaneState *keep; // where to leave the state; or NULL
    int64_t all;             // the samples of a plane, of all bands
} GridJob;

static inline int med(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    return c >= mx ? mn : c <= mn ? mx : a + b - c;
}

// 256 log2(x) for x below 65536
static int32_t LOG2T[65536];
#define LOG2_256(x) LOG2T[x]
static void grid_tables(void) {
    for (int x = 1; x < 65536; x++) LOG2T[x] = (int32_t)lrint(256.0 * log2((double)x));
}

// The weights of the least-squares predictor for some rows of plane ch, all inputs as differences from the pixel to the left. For the
// planes after the first, also how the planes before change at this pixel. The fit is held to the weights
// before, so that what doesn't matter stays as it is and costs nothing to send.
static void grid_fit(const GridJob *g, int ch, int64_t y0, int64_t y1, const int32_t *was, int32_t *qw) {
    enum { RUN = 256 };
    const int W = g->W, np = ch < 2 ? ch : 2, K = GSP + 3 * np;
    const int64_t step = (y1 - y0) * W < 1 << 13 ? 1 : GSTEP;             // every so many rows
    OWN2(float, z, GK + 1, RUN);   // the inputs, then the target
    double part[GK][GK + 1] = {{0}};
    for (int64_t y = y0 ? y0 : 1; y < y1; y += step) {
        const int32_t *const row = g->x[ch] + y * W, *up[8] = {row};
        for (int k = 1; k < 8; k++) up[k] = y >= k ? row - k * W : up[k - 1];
        for (int x = 6, m; x + 6 < W; x += m) {
            m = W - 6 - x < RUN ? W - 6 - x : RUN;
            const int32_t *const a = row + x - 1;
#define FILL(to, from) { const int32_t *const q_ = (from); float *const t_ = (to); for (int i = 0; i < m; i++) t_[i] = (float)(q_[i] - a[i]); }
            for (int k = 0; k < GLEFT; k++) FILL(z[k], row + x - 2 - k)
            for (int k = 0; k < GUPS; k++) FILL(z[GLEFT + k], up[GUP[k][0]] + x + GUP[k][1])
            FILL(z[K], row + x)
#undef FILL
            for (int p = 0; p < np; p++) {
                const int32_t *const pr = g->x[p] + y * W + x;
                for (int i = 0; i < m; i++) { z[GSP + 3 * p][i] = (float)(pr[i] - pr[i - 1]); z[GSP + 3 * p + 1][i] = (float)(pr[i] - pr[i - W]); z[GSP + 3 * p + 2][i] = (float)(pr[i + 1] - pr[i]); }
            }
            for (int k = 0; k < K; k++) {
                const float *const u = z[k];
                for (int h = k; h <= K; h++) {
                    const float *const v = z[h];
                    float sum = 0;
#pragma omp simd reduction(+ : sum) simdlen(32) aligned(u, v : 64)
                    for (int i = 0; i < m; i++) sum += u[i] * v[i];
                    part[k][h] += sum;
                }
            }
        }
    }
    for (int k = 0; k < K; k++) for (int h = 0; h < k; h++) part[k][h] = part[h][k];
    double M[MAXP * MAXP], b[MAXP], w[MAXP] = {0}, tr = 0;
    for (int i = 0; i < K; i++) tr += part[i][i];
    const double ridge = tr / K * GRIDGE + 1e-3;
    for (int i = 0; i < K; i++) {
        b[i] = part[i][K];
        for (int j = 0; j < K; j++) b[i] -= part[i][j] * was[j] / (1 << OLS_Q);
        for (int j = 0; j <= i; j++) M[i * K + j] = part[i][j] + (i == j ? ridge : 0);
    }
    if (tr > 0) solve_ls(M, b, K, w, 0);
    for (int i = 0; i < GK; i++) {
        const double v = i >= K ? 0 : isfinite(w[i]) ? was[i] + round(w[i] * (1 << OLS_Q)) : was[i];   // no answer: as before
        qw[i] = (int32_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
    }
}

// Codes a band. Each plane of a row in turn, so that the planes after the first know the whole row of those before.
typedef struct PlaneState {
    Pixels px;
    Res wres;                // codes the changes of the predictor's weights
    int32_t ow[GK];          // these, OLS_Q fractional bits
    int32_t less;            // their sum, for the pixel to the left that all inputs are less
    int32_t *pad;            // this row and the seven above, each lengthened by its first and last pixel
    int32_t *above;          // the part of the prediction that the rows above give, for each pixel of the row
    float *val[4];           // the last rows' pixels, as floats and lengthened likewise
    float *left[2];          // what the prediction left of this row's, and of those above
    PxF4 *miss[2];           // how far off each expert was
    PxF nw[3];               // a second predictor's weights, which learns from pixel to pixel what the first one leaves
    void *mem;
} PlaneState;
static void plane_tables(PlaneState *P, int W) {
    const size_t row = (size_t)(W + 2 * GPAD) * 4, size[] = {row * 8, (size_t)W * 4, row, row, row, row, row, row, row * 4, row * 4};
    void *part[10];
    P->mem = tables_new(10, size, part);
    P->pad = part[0]; P->above = part[1];
    for (int k = 0; k < 4; k++) P->val[k] = part[2 + k];
    for (int k = 0; k < 2; k++) { P->left[k] = part[6 + k]; P->miss[k] = part[8 + k]; }
}
static void planes_free(PlaneState *ps, int C) { for (int ch = 0; ch < C; ch++) { free(ps[ch].mem); px_free(&ps[ch].px); } free(ps); }
static int64_t grid_set(int64_t W) { return W * OLS_ROWS >= OLS_PIXELS ? OLS_ROWS : (OLS_PIXELS + W - 1) / W; }    // the rows that share the predictor's weights
static __attribute__((always_inline)) inline void grid_run_way(GridJob *g, const int dec) {
    const int W = g->W, C = g->C;
    const int64_t len = W + 2 * GPAD;
    PlaneState *ps = got(aligned_alloc(64, (size_t)C * sizeof *ps));
    memset(ps, 0, (size_t)C * sizeof *ps);
    px_tables();
    for (int ch = 0; ch < C; ch++) {
        PlaneState *P = &ps[ch];
        if (g->after) { *P = g->after[ch]; px_fork(&P->px, &g->after[ch].px); }
        else { px_init(&P->px, g->hi[ch] - g->lo[ch] + 1, g->all); res_init(&P->wres); }
        plane_tables(P, W);
        for (int64_t i = 0; i < len * 8; i++) P->pad[i] = g->lo[ch];
    }
    Coder c;
    if (dec) coder_init_dec(&c, g->buf, g->size);
    else coder_init_enc(&c, g->rows * W * C * 4);
    c.dec = dec;
    const int64_t set = grid_set(W);
    for (int64_t y = 0; y < g->rows; y++)
        for (int ch = 0; ch < C; ch++) {
            PlaneState *P = &ps[ch];
            const int lo = g->lo[ch], hi = g->hi[ch], span = hi - lo + 1, np = ch < 2 ? ch : 2;
            if (y % set == 0) {
                int32_t qw[GK];
                if (!dec) grid_fit(g, ch, y, y + set < g->rows ? y + set : g->rows, P->ow, qw);
                P->less = 0;
                for (int k = 0; k < GSP + 3 * np; k++) {
                    const int cx = k < GSP ? k / 2 : k - GSP + GSP / 2;
                    if (!dec) res_code(&P->wres, &c, cx, zigzag(qw[k] - P->ow[k]));
                    else {
                        const int64_t w = P->ow[k] + unzigzag(res_code(&P->wres, &c, cx, 0));
                        qw[k] = (int32_t)(w > 32767 ? 32767 : w < -32768 ? -32768 : w);
                    }
                    P->ow[k] = qw[k];
                    if (k < GSP) P->less += qw[k];
                }
            }
            int32_t *const cur = P->pad + (y & 7) * len + GPAD, *const last = P->pad + ((y - 1) & 7) * len + GPAD;
            float *const v0 = P->val[y & 3] + GPAD, *const v1 = P->val[(y - 1) & 3] + GPAD, *const v2 = P->val[(y - 2) & 3] + GPAD;
            float *const r0 = P->left[y & 1] + GPAD, *const r1 = P->left[~y & 1] + GPAD;
            PxF4 *const m0 = P->miss[y & 1] + GPAD, *const m1 = P->miss[~y & 1] + GPAD;
            if (y) {
                // the row above is known now; at the second row it stands for those that aren't there
                for (int i = 1; i <= GPAD; i++) { last[-i] = last[0]; last[W - 1 + i] = last[W - 1]; }
                if (y == 1) for (int k = 1; k < 8; k++) memcpy(P->pad + k * len, last - GPAD, len * sizeof(int32_t));
                for (int i = 0; i < len; i++) v1[i - GPAD] = (float)last[i - GPAD];
                if (y == 1) memcpy(v2 - GPAD, v1 - GPAD, len * 4);
                for (int i = 1; i <= GPAD; i++) r1[W - 1 + i] = r1[W - 1];
                memset(P->above, 0, W * sizeof(int32_t));
                for (int k = 0; k < GUPS; k++) {
                    const int32_t *restrict from = P->pad + ((y - GUP[k][0]) & 7) * len + GPAD + GUP[k][1];
                    int32_t *restrict to = P->above;
                    const uint32_t w = (uint32_t)P->ow[GLEFT + k];
                    for (int x = 0; x < W; x++) to[x] = (int32_t)((uint32_t)to[x] + w * (uint32_t)from[x]);
                }
                for (int i = 1; i <= GPAD; i++) cur[-i] = last[0];
            }
            for (int i = 1; i <= GPAD; i++) { v0[-i] = (float)cur[-i]; r0[-i] = 0; }
            int32_t *const row = g->x[ch] + y * W;
            const int32_t *const q0 = np > 0 ? g->x[0] + y * W : NULL, *const q1 = np > 1 ? g->x[1] + y * W : NULL;
            const float *o0[2] = {NULL}, *o1[2] = {NULL};
            for (int p = 0; p < np; p++) {
                PlaneState *const Q = &ps[ch - 1 - p];
                float *const q = Q->left[y & 1] + GPAD;
                for (int i = 0; i < 4; i++) q[W + i] = q[W - 1];
                o0[p] = q; o1[p] = Q->left[~y & 1] + GPAD;
            }
            const int32_t *const ow = P->ow, wide = P->px.steps > 2;
            // the pixels to the left, and what was left of them: kept in registers, as they were written one by one a moment ago
            PxF8 west;
            PxF4 wleft = {0};
            PxI4 wrow;                             // the pixels from five to two to the left, whole
            memcpy(&west, v0 - 8, 32); memcpy(&wrow, cur - 5, 16);
            const PxU4 wown = {(uint32_t)ow[3], (uint32_t)ow[2], (uint32_t)ow[1], (uint32_t)ow[0]};
            _Static_assert(GLEFT == 4, "one register");
            int a = cur[-1];
            for (int x = 0; x < W; x++) {
                if (dec && !(x & 1023) && coder_over(&c)) goto over;
                const int b = y ? last[x] : a, cc = y ? last[x - 1] : a;
                float ls = (float)a;
                int best;
                if (y) {                           // sums of 32 bits that may wrap: what is left of them fits
                    uint32_t acc = (uint32_t)P->above[x] - (uint32_t)P->less * (uint32_t)a;
                    const PxU4 far = (PxU4)wrow * wown, two = far + __builtin_shufflevector(far, far, 2, 3, 0, 1);
                    acc += two[0] + two[1];
                    if (np > 0) {
                        const int32_t v = q0[x], pb = q0[x - W], pa = x ? q0[x - 1] : pb, pc = x + 1 < W ? q0[x + 1] : v;
                        acc += (uint32_t)ow[GSP] * (uint32_t)(v - pa) + (uint32_t)ow[GSP + 1] * (uint32_t)(v - pb) + (uint32_t)ow[GSP + 2] * (uint32_t)(pc - v);
                    }
                    if (np > 1) {
                        const int32_t v = q1[x], pb = q1[x - W], pa = x ? q1[x - 1] : pb, pc = x + 1 < W ? q1[x + 1] : v;
                        acc += (uint32_t)ow[GSP + 3] * (uint32_t)(v - pa) + (uint32_t)ow[GSP + 4] * (uint32_t)(v - pb) + (uint32_t)ow[GSP + 5] * (uint32_t)(pc - v);
                    }
                    ls += (float)(int32_t)acc * (1.0f / (1 << OLS_Q));
                    ls = ls < (float)(lo - span) ? (float)(lo - span) : ls > (float)(hi + span) ? (float)(hi + span) : ls;
                }
                // what the second predictor adds
                PxF in[3] = {{0}};
                float add = 0, norm = 1;
                if (y) {
                    PxF8 north; PxF4 q[4];
                    memcpy(&north, v1 + x - 3, 32);
                    in[0] = PX_JOIN(west, north) - PX_BY(ls);
                    memcpy(&q[0], v2 + x - 1, 16); q[1] = wleft; memcpy(&q[2], r1 + x - 1, 16);
                    q[0] -= ls;
                    if (np > 0) memcpy(&q[3], o0[0] + x - 1, 16); else q[3] = (PxF4){0};
                    in[1] = PX_JOIN(__builtin_shufflevector(q[0], q[1], 0, 1, 2, 3, 4, 5, 6, 7), __builtin_shufflevector(q[2], q[3], 0, 1, 2, 3, 4, 5, 6, 7));
                    PxF sum = in[0] * P->nw[0] + in[1] * P->nw[1], sq = in[0] * in[0] + in[1] * in[1];
                    if (np > 0) {
                        memcpy(&q[0], o1[0] + x - 1, 16);
                        if (np > 1) { memcpy(&q[1], o0[1] + x - 1, 16); memcpy(&q[2], o1[1] + x - 1, 16); } else q[1] = q[2] = (PxF4){0};
                        q[3] = (PxF4){0};
                        in[2] = PX_JOIN(__builtin_shufflevector(q[0], q[1], 0, 1, 2, 3, 4, 5, 6, 7), __builtin_shufflevector(q[2], q[3], 0, 1, 2, 3, 4, 5, 6, 7));
                        sum += in[2] * P->nw[2]; sq += in[2] * in[2];
                    }
                    const PxF4 both = px_sums(sum, sq);
                    add = both[0]; norm += both[2];
                }
                float on = ls + add;
                on = on < (float)lo ? (float)lo : on > (float)hi ? (float)hi : on;
                best = (int)(on - (float)lo + 0.5f);
                const PxF4 center = (PxF4){ls, on, (float)med(a, b, cc), (float)(a + b - cc)} - (float)lo;
                const PxF4 near = ((m0[x - 1] + m1[x - 1]) + (m1[x] + m1[x + 1])) + 1.0f;
                // how much goes on: two classes to each doubling
                const float busy = near[1] + near[2] * 0.25f;
                int32_t bi;
                memcpy(&bi, &busy, 4);
                int act = (bi >> 22) - (127 << 1);
                act = act < 0 ? 0 : act >= PX_ACTS ? PX_ACTS - 1 : act;
                const int from = dec ? 0 : row[x] - lo, v = wide ? px_code(&P->px, &c, from, center, near, act, best, 1) : px_code(&P->px, &c, from, center, near, act, best, 0);
                m0[x] = px_size((float)v - center);
                cur[x] = v + lo;
                if (dec) row[x] = v + lo;
                v0[x] = (float)(v + lo);
                r0[x] = v0[x] - ls;
                wrow = __builtin_shufflevector(wrow, (PxI4){a}, 1, 2, 3, 4); a = v + lo;
                west = __builtin_shufflevector(west, (PxF8){v0[x]}, 1, 2, 3, 4, 5, 6, 7, 8); wleft = __builtin_shufflevector(wleft, (PxF4){r0[x]}, 1, 2, 3, 4);
                if (y) {
                    const float by = PX_LINEAR * (v0[x] - (ls + add)) / (norm + 32.0f);
                    P->nw[0] += in[0] * PX_BY(by); P->nw[1] += in[1] * PX_BY(by);
                    if (np > 0) P->nw[2] += in[2] * PX_BY(by);
                }
            }
            m0[W] = m0[W - 1];
        }
over:
    if (!dec) { g->size = coder_finish(&c); g->buf = c.out; }
    else g->bad = coder_over(&c);
    if (g->keep) { memcpy(g->keep, ps, (size_t)C * sizeof *ps); free(ps); } else planes_free(ps, C);
}
// Two functions, as in one the calls that only packing makes take registers from restoring: 10% more instructions.
static __attribute__((noinline)) void grid_pack(GridJob *g) { grid_run_way(g, 0); }
static __attribute__((noinline)) void grid_restore(GridJob *g) { grid_run_way(g, 1); }
static void grid_run(GridJob *g) { if (g->dec) grid_restore(g); else grid_pack(g); }

// The planes P, each W to a row, in S bands that each have their own coder. Before them comes a first one, and they all start with what was learned
// there: starting anew, 16 bands of a small picture took 13% more.
#ifndef GRID_PART
#define GRID_PART 32
#endif
#ifndef GRID_LEAST
#define GRID_LEAST 16384
#endif
static int64_t grid_first(int W, int64_t rows, int S) {   // how many rows that has
    const int64_t few = rows / GRID_PART, least = (GRID_LEAST + W - 1) / W, first = few < least ? least : few;
    return S > 1 && first < rows ? first : rows;
}
static void planes_bands(int32_t **P, GridJob *jobs, int S, int64_t rows) {   // jobs: S + 1, with all that is the same for them, and buf
    const int W = jobs[0].W, C = jobs[0].C;
    const int64_t first = jobs[0].rows, per = (rows - first + S - 1) / S;
    PlaneState *const ps = first < rows ? got(aligned_alloc(64, (size_t)C * sizeof *ps)) : NULL;
    for (int ch = 0; ch < C; ch++) jobs[0].x[ch] = P[ch];
    jobs[0].keep = ps;
    grid_run(&jobs[0]);
    if (!ps) return;
    if (!jobs[0].bad) {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int s = 0; s < S; s++) {
            GridJob *const j = &jobs[1 + s];
            const int64_t at = first + s * per < rows ? first + s * per : rows;
            j->rows = rows - at < per ? rows - at : per; j->after = ps;
            for (int ch = 0; ch < C; ch++) j->x[ch] = P[ch] + at * W;
            grid_run(j);
        }
    }
    planes_free(ps, C);
}
static void planes_encode(int32_t **P, int C, int W, int64_t rows, int S, Buf *out) {
    int64_t px = rows * W;
    int lo[4], hi[4];
    for (int ch = 0; ch < C; ch++) {
        lo[ch] = 1 << 30; hi[ch] = -(1 << 30);
        for (int64_t i = 0; i < px; i++) {
            lo[ch] = P[ch][i] < lo[ch] ? P[ch][i] : lo[ch];
            hi[ch] = P[ch][i] > hi[ch] ? P[ch][i] : hi[ch];
        }
        if (px == 0) lo[ch] = hi[ch] = 0;
        put_u64(out, zigzag(lo[ch])); put_u64(out, zigzag(hi[ch]));
    }
    const int64_t first = grid_first(W, rows, S), per = (rows - first + S - 1) / S;
    const int nj = first < rows ? S + 1 : 1;
    GridJob *jobs = got(calloc(nj, sizeof *jobs));
    for (int s = 0; s < nj; s++) {
        jobs[s] = (GridJob){.W = W, .C = C, .all = px, .rows = first};
        memcpy(jobs[s].lo, lo, sizeof lo); memcpy(jobs[s].hi, hi, sizeof hi);
    }
    planes_bands(P, jobs, S, rows);
    for (int i = 0; i < nj; i++) {
        put_u64(out, jobs[i].size);
        put(out, jobs[i].buf, jobs[i].size);
        free(jobs[i].buf);
    }
    free(jobs);
}

static void planes_decode(Rd *r, int32_t **P, int C, int W, int64_t rows, int S) {
    int lo[4] = {0}, hi[4] = {0};
    for (int ch = 0; ch < C; ch++) {
        // samples of 16 bits, or a difference of two
        enum { FAR = 1 << 18 };
        const int64_t l = unzigzag(get_u64(r)), h = unzigzag(get_u64(r));
        must(l >= -FAR && l <= h && h <= FAR);
        lo[ch] = (int)l; hi[ch] = (int)h;
    }
    const int64_t first = grid_first(W, rows, S);
    const int nj = first < rows ? S + 1 : 1;
    GridJob *jobs = got(calloc(nj, sizeof *jobs));
    for (int s = 0; s < nj; s++) {
        const int64_t size = (int64_t)get_u64(r);
        jobs[s] = (GridJob){.W = W, .C = C, .all = rows * W, .rows = first, .dec = 1, .buf = (uint8_t *)get_bytes(r, size), .size = size};
        memcpy(jobs[s].lo, lo, sizeof lo); memcpy(jobs[s].hi, hi, sizeof hi);
    }
    planes_bands(P, jobs, S, rows);
    int bad = 0;
    for (int i = 0; i < nj; i++) bad |= jobs[i].bad;
    free(jobs);
    must(!bad);
}

// Channels that were computed from three others (lattice.h): codes those others. Returns 0, with
// nothing written, if the pixels do not look like that.
static int lattice_code(Lattice *found, const uint8_t *rgb, int W, int64_t rows, int S, Buf *out);
static int lattice_encode(const uint8_t *rgb, int W, int64_t rows, int S, Buf *out) {
    Lattice L;
    int64_t px = rows * W;
    return lt_find(rgb, px, W, &L) && lt_reduce(rgb, px, W, &L) && lattice_code(&L, rgb, W, rows, S, out);
}
static int lattice_code(Lattice *found, const uint8_t *rgb, int W, int64_t rows, int S, Buf *out) {     // with a map that was found there, or in more of it
    Lattice L = *found;
    int64_t px = rows * W;
    int32_t *K[3], *Q[3] = {NULL};
    for (int i = 0; i < 3; i++) K[i] = malloc((px + 1) * sizeof(int32_t));
    int64_t bad = lt_split(rgb, px, W, &L, K);
    for (int i = 0; i < 3; i++) if (L.n[i] > LT_WIDEST) bad = px;
    for (int c = 0; c < 3; c++) { if (!(fabs(L.b[c]) < 2047)) bad = px; for (int i = 0; i < 3; i++) if (!(fabs(L.M[c][i]) < 2047)) bad = px; }
    int ok = bad * 33 < px;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lattice: %lld of %lld pixels are not made by a point\n", (long long)bad, (long long)px);
    if (ok) {
        LtUps u[3] = {{0}};
        for (int i = 1; i < 3; i++) u[i] = lt_ups(K[i], W, rows);
        if (!u[1].on || !u[2].on || u[1].px != u[2].px || u[1].py != u[2].py) u[1].on = u[2].on = 0;
        put_u64(out, 1);
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < 3; i++) put_u64(out, zigzag(llrint(L.M[c][i] * 1048576)));
            put_u64(out, zigzag(llrint(L.b[c] * 1048576)));
        }
        for (int i = 0; i < 3; i++) { put_u64(out, zigzag(L.lo[i])); put_u64(out, L.n[i]); }
        put_u64(out, u[1].on);
        if (u[1].on) {
            put_u64(out, u[1].py * 2 + u[1].px);
            for (int i = 1; i < 3; i++) { put_u64(out, u[i].h); put_u64(out, u[i].v); put_u64(out, u[i].d); }
            int cw = (W + 1 - u[1].px) / 2;
            int64_t ch = (rows + 1 - u[1].py) / 2;
            for (int i = 1; i < 3; i++) {
                Q[i] = malloc((cw * ch + 1) * sizeof(int32_t));
                for (int64_t y = 0; y < ch; y++) for (int x = 0; x < cw; x++) Q[i][y * cw + x] = K[i][(2 * y + u[1].py) * W + 2 * x + u[1].px];
            }
            lt_agree(rgb, &L, K, Q, u, W, rows);
            int64_t at = out->n;
            planes_encode(K, 1, W, rows, S, out);
            int64_t at2 = out->n;
            planes_encode(Q + 1, 2, cw, ch, S > 1 ? (S + 1) / 2 : 1, out);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lattice: first plane %lld, small planes %lld\n", (long long)(at2 - at), (long long)(out->n - at2));
        } else planes_encode(K, 3, W, rows, S, out);
        Coder c;
        coder_init_enc(&c, px * 24 + 65536);
        lt_side(&c, &L, (uint8_t *)rgb, K, Q, u, W, rows);
        int64_t sn = coder_finish(&c);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lattice: the rest %lld\n", (long long)sn);
        put_u64(out, sn);
        put(out, c.out, sn);
        free(c.out);
    }
    for (int i = 0; i < 3; i++) { free(K[i]); free(Q[i]); }
    lt_free(&L);
    return ok;
}

static int64_t lt_number(Rd *r) { const int64_t v = unzigzag(get_u64(r)); must(v >= -(1ll << 31) && v <= 1ll << 31); return v; }
static void lattice_decode(Rd *r, uint8_t *rgb, int32_t **K, int W, int64_t rows, int S) {
    Lattice L;
    LtUps u[3] = {{0}};
    int32_t *Q[3] = {NULL};
    memset(&L, 0, sizeof L);
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < 3; i++) L.M[c][i] = (double)lt_number(r) / 1048576;
        L.b[c] = (double)lt_number(r) / 1048576;
    }
    for (int i = 0; i < 3; i++) {
        const int64_t lo = unzigzag(get_u64(r));
        must(lo >= -(1 << 20) && lo <= 1 << 20);
        L.lo[i] = (int)lo; L.n[i] = (int)get_in(r, 1, LT_WIDEST);
    }
    u[1].on = u[2].on = (int)get_in(r, 0, 1);
    if (u[1].on) {
        must(W >= 16 && rows >= 32);                  // as lt_ups() has it
        int par = (int)get_in(r, 0, 3);
        for (int i = 1; i < 3; i++) {
            u[i].py = par >> 1; u[i].px = par & 1;
            u[i].h = (int)get_in(r, 0, LT_H - 1); u[i].v = (int)get_in(r, 0, LT_H - 1); u[i].d = (int)get_in(r, 0, LT_D - 1);
        }
        int cw = (W + 1 - u[1].px) / 2;
        int64_t ch = (rows + 1 - u[1].py) / 2;
        for (int i = 1; i < 3; i++) Q[i] = got(malloc((cw * ch + 1) * sizeof(int32_t)));
        planes_decode(r, K, 1, W, rows, S);
        planes_decode(r, Q + 1, 2, cw, ch, S > 1 ? (S + 1) / 2 : 1);
    } else planes_decode(r, K, 3, W, rows, S);
    Coder c;
    int64_t sn = (int64_t)get_u64(r);
    coder_init_dec(&c, get_bytes(r, sn), sn);
    lt_side(&c, &L, rgb, K, Q, u, W, rows);
    for (int i = 1; i < 3; i++) free(Q[i]);
    lt_free(&L);
}

typedef struct {
    int W, C, sb, S;
    int64_t o;
} GridCfg;
enum { GRID_WIDEST = 1 << 15 };                         // pixels a row. Each takes 92 bytes to work with, however few rows there are

static void grid_encode(const uint8_t *in, int64_t n, GridCfg g, Buf *out) {
    if (g.o > n) g.o = 0;                                  // no caller should ask for that, but it would write past the end of the edge
    int64_t rowbytes = (int64_t)g.W * g.C * g.sb, rows = (n - g.o) / rowbytes;
    int64_t tail = g.o + rows * rowbytes;
    put_u64(out, g.W); put_u64(out, g.C); put_u64(out, g.sb); put_u64(out, g.S); put_u64(out, g.o);
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    memcpy(edge, in, g.o);
    memcpy(edge + g.o, in + tail, n - tail);
    rest_encode(edge, g.o + (n - tail), out);
    free(edge);
    int64_t px = rows * g.W;
    if (g.C == 3 && g.sb == 1) {
        if (!g_trial && lattice_encode(in + g.o, g.W, rows, g.S, out)) return;
        put_u64(out, 0);
    }
    int32_t *P[4];
    for (int ch = 0; ch < g.C; ch++) P[ch] = malloc((px + 1) * sizeof(int32_t));
    for (int64_t i = 0; i < px; i++) {
        int v[4];
        for (int ch = 0; ch < g.C; ch++) {
            const uint8_t *s = in + g.o + (i * g.C + ch) * g.sb;
            v[ch] = g.sb == 2 ? s[0] | s[1] << 8 : s[0];
        }
        if (g.C == 3) {
            P[0][i] = v[1]; P[1][i] = v[0]; P[2][i] = v[2];
        } else for (int ch = 0; ch < g.C; ch++) P[ch][i] = v[ch];
    }
    planes_encode(P, g.C, g.W, rows, g.S, out);
    for (int ch = 0; ch < g.C; ch++) free(P[ch]);
}

static void grid_decode(Rd *r, uint8_t *out, int64_t n) {
    GridCfg g;
    g.W = (int)get_in(r, 1, GRID_WIDEST); g.C = (int)get_in(r, 1, 4); g.sb = (int)get_in(r, 1, 2); g.S = (int)get_in(r, 1, MAXJOBS); g.o = get_in(r, 0, n);
    int64_t rowbytes = (int64_t)g.W * g.C * g.sb, rows = (n - g.o) / rowbytes;
    int64_t tail = g.o + rows * rowbytes;
    uint8_t *edge = got(malloc(g.o + (n - tail) + 1));
    decompress_body(r, edge, g.o + (n - tail), IN_EDGE);
    memcpy(out, edge, g.o);
    memcpy(out + tail, edge + g.o, n - tail);
    free(edge);
    int64_t px = rows * g.W;
    int32_t *P[4];
    for (int ch = 0; ch < g.C; ch++) P[ch] = got(malloc((px + 1) * sizeof(int32_t)));
    int hidden = g.C == 3 && g.sb == 1 ? (int)get_u64(r) : 0;
    if (hidden) lattice_decode(r, out + g.o, P, g.W, rows, g.S);
    else planes_decode(r, P, g.C, g.W, rows, g.S);
    for (int64_t i = 0; i < px && !hidden; i++) {
        int v[4];
        if (g.C == 3) {
            v[0] = P[1][i]; v[1] = P[0][i]; v[2] = P[2][i];
        } else for (int ch = 0; ch < g.C; ch++) v[ch] = P[ch][i];
        for (int ch = 0; ch < g.C; ch++) {
            uint8_t *d = out + g.o + (i * g.C + ch) * g.sb;
            d[0] = (uint8_t)v[ch];
            if (g.sb == 2) d[1] = (uint8_t)(v[ch] >> 8);
        }
    }
    for (int ch = 0; ch < g.C; ch++) free(P[ch]);
}

// ---------------------------------------------------------------- analysis
// Strong periods of the data read as words of w bytes (1 or 2), in bytes, by autocorrelation:
// the sum over P positions from `at` of x[i] x[i + l] for each lag l, with the mean taken out.
// A period is a local peak; the strongest come first.
static int periods_of(const uint8_t *in, int64_t n, int64_t at, int w, int *out, int k) {
    enum { P = 8192, LAGS = 8192 };
    int64_t cnt = n / w, first = at / w;
    int64_t P_ = P / w, L = (w == 1 ? LAGS / 2 : LAGS) / w;
    if (first + P_ + L > cnt) L = cnt - first - P_;
    if (L < 16) return 0;
    int64_t len = P_ + L;
    int16_t *x = malloc(len * sizeof *x);          // 16 bits: products of pairs are quick to add up
    double mean = 0, top = 1;
    for (int64_t i = 0; i < len; i++) {
        const uint8_t *s = in + (first + i) * w;
        x[i] = w == 2 ? (int16_t)(s[0] | s[1] << 8) : s[0];
        mean += x[i];
    }
    mean /= len;
    for (int64_t i = 0; i < len; i++) top = fabs(x[i] - mean) > top ? fabs(x[i] - mean) : top;
    double scale = top > 510 ? 510 / top : 1;     // keeps each sum of 8192 products in 32 bits
    for (int64_t i = 0; i < len; i++) x[i] = (int16_t)lrint((x[i] - mean) * scale);
    int64_t *ac = malloc((L + 1) * sizeof(int64_t));
    const int64_t lags = L < len - P_ ? L + 1 : len - P_ + 1;
    int64_t l0 = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && !defined(DC_PLAIN)
    for (; l0 + 4 <= lags && P_ % 32 == 0; l0 += 4) {      // four lags at once
        __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
        const int16_t *y = x + l0;
        for (int64_t i = 0; i < P_; i += 32) {
            const __m512i a = _mm512_loadu_si512(x + i);
            s0 = _mm512_dpwssd_epi32(s0, a, _mm512_loadu_si512(y + i));
            s1 = _mm512_dpwssd_epi32(s1, a, _mm512_loadu_si512(y + i + 1));
            s2 = _mm512_dpwssd_epi32(s2, a, _mm512_loadu_si512(y + i + 2));
            s3 = _mm512_dpwssd_epi32(s3, a, _mm512_loadu_si512(y + i + 3));
        }
        ac[l0] = _mm512_reduce_add_epi32(s0); ac[l0 + 1] = _mm512_reduce_add_epi32(s1);
        ac[l0 + 2] = _mm512_reduce_add_epi32(s2); ac[l0 + 3] = _mm512_reduce_add_epi32(s3);
    }
#elif defined(__AVX2__) && !defined(DC_PLAIN)
    for (; l0 + 4 <= lags && P_ % 32 == 0; l0 += 4) {
        __m256i s[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
        const int16_t *y = x + l0;
        for (int64_t i = 0; i < P_; i += 16) {
            const __m256i a = _mm256_loadu_si256((const __m256i *)(x + i));
#pragma GCC unroll 4
            for (int j = 0; j < 4; j++) s[j] = _mm256_add_epi32(s[j], _mm256_madd_epi16(a, _mm256_loadu_si256((const __m256i *)(y + i + j))));
        }
        const __m256i two = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
        const __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(two), _mm256_extracti128_si256(two, 1));
        ac[l0] = _mm_cvtsi128_si32(sum); ac[l0 + 1] = _mm_extract_epi32(sum, 1); ac[l0 + 2] = _mm_extract_epi32(sum, 2); ac[l0 + 3] = _mm_extract_epi32(sum, 3);
    }
#endif
    for (int64_t l = l0; l < lags; l++) {
        int32_t sum = 0;
        for (int64_t i = 0; i < P_; i++) sum += x[i] * x[i + l];
        ac[l] = sum;
    }
    int found = 0;
    if (ac[0] > 0)
        for (int j = 0; j < k; j++) {
            int best = 0;
            for (int64_t l = 2; l < L; l++) {
                if (!(ac[l] > ac[l - 1] && ac[l] >= ac[l + 1] && ac[l] > 0)) continue;
                int dup = 0;
                for (int i = 0; i < found; i++) dup |= out[i] == l * w;
                if (!dup && (!best || ac[l] > ac[best])) best = (int)l;
            }
            if (!best) break;
            out[found++] = best * w;
        }
    free(x); free(ac);
    return found;
}

// Periods of bytes and of 16-bit words, at the start and in the middle (the start may be a header,
// or a dark edge of a picture), strongest first, without repeats.
// What was found of the same bytes a moment ago. Several paths ask the same of the same data, often from other places in memory
typedef struct { uint64_t of; int64_t n; int what, got, v[16]; } Noted;
static __thread Noted g_noted[8];
static __thread unsigned g_noted_turn;
static uint64_t sum_of(const uint8_t *in, int64_t n) {       // of all bytes, in four rows side by side
    uint64_t h[4] = {1, 2, 3, 4};
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; k++) { uint64_t v; memcpy(&v, in + i + 8 * k, 8); h[k] = (h[k] ^ v) * 0x9E3779B97F4A7C15ull; h[k] ^= h[k] >> 32; }
    uint64_t all = (uint64_t)n;
    for (int k = 0; k < 4; k++) { all = (all ^ h[k]) * 0xC2B2AE3D27D4EB4Full; all ^= all >> 29; }
    for (; i < n; i++) all = (all ^ in[i]) * 0x9E3779B97F4A7C15ull;
    return all ^ all >> 32;
}
static Noted *noted_before(uint64_t of, int64_t n, int what) {     // *got is -1 if it has to be found
    for (int k = 0; k < 8; k++) if (g_noted[k].of == of && g_noted[k].n == n && g_noted[k].what == what) return &g_noted[k];
    Noted *const a = &g_noted[g_noted_turn++ % 8];
    *a = (Noted){of, n, what, -1, {0}};
    return a;
}
static int find_periods(const uint8_t *in, int64_t n, int *out, int k);
static int byte_periods(const uint8_t *in, int64_t n, int *out, int k) {
    Noted *const a = noted_before(sum_of(in, n), n, k);
    if (a->got < 0) a->got = find_periods(in, n, a->v, k);
    memcpy(out, a->v, (size_t)a->got * sizeof *out);
    return a->got;
}
static int find_periods(const uint8_t *in, int64_t n, int *out, int k) {
    int64_t mid = (n / 2 - 8192) & ~(int64_t)7;
    if (mid < 0) mid = 0;
    int lists[4][16], len[4];
    len[0] = periods_of(in, n, mid, 1, lists[0], k);
    len[1] = periods_of(in, n, mid, 2, lists[1], k);
    len[2] = periods_of(in, n, 0, 1, lists[2], k);
    len[3] = periods_of(in, n, 0, 2, lists[3], k);
    int found = 0;
    for (int r = 0; r < k; r++)
        for (int l = 0; l < 4; l++) {
            if (r >= len[l] || found >= 16) continue;
            int v = lists[l][r], dup = 0;
            for (int j = 0; j < found; j++) dup |= out[j] == v;
            if (!dup) out[found++] = v;
        }
    return found;
}

static __thread struct { int64_t n; int np, p[16]; } g_known;   // what the caller found for the same data; n is 0 if nothing

// Bits a byte to code the sample as first differences of the shape, roughly.
static double shape_cost(const uint8_t *in, int64_t n, int w, int c) {
    int64_t rows = n / (w * c);
    if (rows < 64) return 1e30;
    double cost = 0;
    for (int ch = 0; ch < c; ch++) {
        int64_t sum = 0;
#define SHAPE(T, U)                                                                          \
        {                                                                                    \
            U prev = 0;                                                                      \
            for (int64_t t = 0; t < rows; t++) {                                             \
                U v;                                                                         \
                memcpy(&v, in + (t * c + ch) * w, w);                                        \
                const T d = (T)(U)(v - prev);                                                \
                prev = v;                                                                    \
                sum += ilog2u((uint64_t)(d < 0 ? (U)(0 - (U)d) : (U)d)) + 1;                 \
            }                                                                                \
        }
        if (w == 1) SHAPE(int8_t, uint8_t) else if (w == 2) SHAPE(int16_t, uint16_t) else if (w == 4) SHAPE(int32_t, uint32_t) else SHAPE(int64_t, uint64_t)
#undef SHAPE
        cost += (double)sum;
    }
    return cost / (double)(rows * w * c);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

// Where words of the shape begin, after leading bytes that don't fit it, or 0. A row costs about
// the bit length of its first differences, and a leading byte about 3 bits; the start minimizes
// the total. Then rows far outside what the body does, close after it, go to the header too.
static int64_t body_start(const uint8_t *in, int64_t n, int w, int c) {
    int64_t limit = n < (1 << 16) ? n : (1 << 16), rows = limit / (w * c);
    if (rows < 256) return 0;
    double *cost = malloc(rows * sizeof(double)), *top = malloc(rows * sizeof(double));
    int64_t prev[64];
    for (int ch = 0; ch < c; ch++) prev[ch] = word_at(in + ch * w, w);
    for (int64_t t = 0; t < rows; t++) {
        cost[t] = 0; top[t] = 0;
        for (int ch = 0; ch < c; ch++) {
            int64_t v = word_at(in + (t * c + ch) * w, w), d = wrap(v - prev[ch], 8 * w);
            prev[ch] = v;
            double ad = fabs((double)d);
            cost[t] += ilog2u((uint64_t)ad) + 1;
            top[t] = ad > top[t] ? ad : top[t];
        }
    }
    double per_row = 3.0 * w * c, g = 0, bestg = 0;
    int64_t j = 0;
    for (int64_t t = 0; t < rows - 128; t++) {
        g += cost[t] - per_row;
        if (g > bestg) { bestg = g; j = t + 1; }
    }
    double after = 0;
    for (int64_t t = j; t < j + 128 && t < rows; t++) after += cost[t] / 128;
    int64_t result = 0;
    if (j >= 4 && bestg >= 8 * 256 && after <= 0.75 * per_row) {
        int64_t half = rows - rows / 2;
        double *q = malloc(half * sizeof(double));
        memcpy(q, top + rows / 2, half * sizeof(double));
        sort_doubles(q, half, -1);
        double outlier = 8 * q[(int64_t)(0.99 * (half - 1))] + 16;
        free(q);
        for (int64_t t = j; t < rows; t++) {
            if (top[t] <= outlier) continue;
            if (t - j > 1024) break;
            j = t + 1;
        }
        result = j * w * c;
    }
    free(cost); free(top);
    return result;
}

// ---------------------------------------------------------------- numbers written as text
// Records end with byte R. In each record, numbers written in decimal, such as -8.02 or 0042, are
// read as integers: the k-th number of every record makes column k, which the numbers path codes.
// The rest of the text, with a byte that the input never holds in place of each number, is coded
// by the bwt path. A column has the decimals that most of its numbers have, and the width that most
// of those with a leading zero have; a number that would not be written back the same way stays in
// the text as it is.
#define TMAXC 64
#define TMAXD 9
static int segments(int64_t samples, int lanes);

static int text_render(int64_t v, int wI, int wF, char *s) {
    int k = 0, nd = 0;
    char d[24];
    if (v < 0) { s[k++] = '-'; v = -v; }
    do { d[nd++] = (char)('0' + v % 10); v /= 10; } while (v);
    int f = wF > 0 ? wF : 0;
    while (nd < f + wI) d[nd++] = '0';
    for (int i = nd - 1; i >= f; i--) s[k++] = d[i];
    if (wF > 0) { s[k++] = '.'; for (int i = f - 1; i >= 0; i--) s[k++] = d[i]; }
    return k;
}

// The number at in[i], if one starts there: its length, value, digits before the point and after.
static int text_token(const uint8_t *in, int64_t i, int64_t end, int64_t *v, int *wI, int *wF) {
    int64_t j = i;
    int neg = 0;
    if (in[j] == '-') { neg = 1; j++; }
    if (j >= end || in[j] < '0' || in[j] > '9') return 0;
    const int64_t a = j;
    uint64_t val = 0;                                 // may wrap: a number with more than TMAXD digits isn't used
    while (j < end && in[j] >= '0' && in[j] <= '9') val = val * 10 + (uint64_t)(in[j++] - '0');
    int ni = (int)(j - a), nf = -1;
    if (j + 1 < end && in[j] == '.' && in[j + 1] >= '0' && in[j + 1] <= '9') {
        int64_t b = ++j;
        while (j < end && in[j] >= '0' && in[j] <= '9') val = val * 10 + (uint64_t)(in[j++] - '0');
        nf = (int)(j - b);
    }
    if (ni + (nf > 0 ? nf : 0) > TMAXD) return 0;
    *v = neg ? -(int64_t)val : (int64_t)val;
    *wI = ni;
    *wF = nf;
    return (int)(j - i);
}

// A byte that stands for the numbers: one that the input never holds, nor ends its rows with. Or -1, so that the text is coded as it is: if there
// is none, or if rows would end with a digit. Numbers hold those too, and the decoder would find other rows than the encoder.
static int text_free_byte(const uint8_t *in, int64_t n, int R) {
    uint8_t seen[256] = {0};
    if (R >= '0' && R <= '9') return -1;
    for (int64_t i = 0; i < n; i++) seen[in[i]] = 1;
    seen[R] = 1;
    for (int b = 1; b < 256; b++) if (!seen[b]) return b;
    return seen[0] ? -1 : 0;
}

// So many numbers the table may have. Each takes a digit and the byte behind it, so a full table has fewer. But a single line with 64 numbers made it that wide for all rows, however short:
// 2 MB of text took 238 MiB to restore, and a block could have taken 16 GiB. Now the table is as wide as it may be, and numbers further to the right stay in the text.
static int64_t text_most(int64_t n) { return n / 2 + 128; }

// The text with a P for each number, and the numbers by row and column.
typedef struct { int32_t *M; uint8_t *sk; int64_t k, rows; int fI[TMAXC], fF[TMAXC], ncol; } TextParts;
static void text_split(const uint8_t *in, int64_t n, int R, int P, TextParts *out) {
    int *const fI = out->fI, *const fF = out->fF, ncol = 0;
    int64_t rows = 1;
    for (int64_t i = 0; i < n; i++) rows += in[i] == R;
    const int most = rows * TMAXC <= text_most(n) ? TMAXC : (int)(text_most(n) / rows);
    // first pass: the forms of the numbers in each column
    {
        static __thread int64_t cF[TMAXC][TMAXD + 2], cW[TMAXC][TMAXD + 1];
        memset(cF, 0, sizeof cF);
        memset(cW, 0, sizeof cW);
        int jj = 0;
        int64_t st = 0;
        for (int64_t i = 0; i < n;) {
            if (in[i] == R) { i++; jj = 0; st = i; continue; }
            int64_t v;
            int wI, wF, len = 0;
            if (jj < most && (i == st || in[i - 1] < '0' || in[i - 1] > '9')) len = text_token(in, i, n, &v, &wI, &wF);
            if (!len) { i++; continue; }
            cF[jj][wF + 1]++;
            if (wI > 1 && in[i + (in[i] == '-')] == '0') cW[jj][wI]++;
            jj++;
            if (jj > ncol) ncol = jj;
            i += len;
        }
        for (int c = 0; c < ncol; c++) {
            int bf = 0, bw = 1;
            for (int x = 1; x < TMAXD + 2; x++) if (cF[c][x] > cF[c][bf]) bf = x;
            for (int x = 2; x <= TMAXD; x++) if (cW[c][x] > cW[c][bw]) bw = x;
            fF[c] = bf - 1;
            fI[c] = cW[c][bw] ? bw : 1;
        }
    }
    int32_t *M = got(malloc((size_t)rows * ncol * sizeof(int32_t) + 1));
    uint8_t *sk = malloc(n + 1);
    int64_t k = 0, r = 0, start = 0;
    int j = 0;
    for (int64_t i = 0; i < n;) {
        if (in[i] == R) {
            for (int c = j; c < ncol; c++) M[r * ncol + c] = r ? M[(r - 1) * ncol + c] : 0;
            sk[k++] = in[i++];
            r++; j = 0; start = i;
            continue;
        }
        int64_t v;
        int wI, wF, len = 0;
        if (j < ncol && (i == start || in[i - 1] < '0' || in[i - 1] > '9'))
            len = text_token(in, i, n, &v, &wI, &wF);
        if (len) {
            char t[32];
            if (text_render(v, fI[j], fF[j], t) == len && !memcmp(t, in + i, len)) {
                M[r * ncol + j++] = (int32_t)v;
                sk[k++] = (uint8_t)P;
                i += len;
                continue;
            }
            // as it is: the digits and the sign, but not the point, so that no number starts inside
            int64_t e = i + 1;
            while (e < i + len && in[e] >= '0' && in[e] <= '9') e++;
            while (i < e) sk[k++] = in[i++];
            continue;
        }
        sk[k++] = in[i++];
    }
    for (int c = j; c < ncol; c++) M[r * ncol + c] = r ? M[(r - 1) * ncol + c] : 0;
    out->M = M; out->sk = sk; out->k = k; out->ncol = ncol;
    out->rows = r + 1;                                // not all that were counted: a point that ends rows is also in numbers
}
// How many of the columns follow from others.
static int text_derived(const uint8_t *in, int64_t n, int R) {
    const int P = text_free_byte(in, n, R);
    if (P < 0) return 0;
    TextParts t;
    text_split(in, n, R, P, &t);
    int nd = 0;
    if (t.ncol >= 3 && t.ncol <= DV_MAXC) {
        int64_t *X[TMAXC];
        Derived dv[DV_MAXC];
        for (int c = 0; c < t.ncol; c++) { X[c] = malloc(8 * (size_t)t.rows); for (int64_t r = 0; r < t.rows; r++) X[c][r] = t.M[r * t.ncol + c]; }
        nd = dv_find(X, t.ncol, t.rows, dv);
        g_like.C = t.ncol; g_like.n = nd; g_like.rows = t.rows;
        memcpy(g_like.d, dv, sizeof(Derived) * (size_t)nd);
        for (int c = 0; c < t.ncol; c++) free(X[c]);
    }
    free(t.M); free(t.sk);
    return nd;
}
static void text_encode(const uint8_t *in, int64_t n, int R, Buf *out) {
    int P = text_free_byte(in, n, R);
    put_u64(out, R);
    put_u64(out, (uint64_t)(P + 1));
    if (P < 0) { bwt_encode_raw(in, n, out); return; }
    TextParts t;
    text_split(in, n, R, P, &t);
    const int *const fI = t.fI, *const fF = t.fF, ncol = t.ncol;
    const int64_t rows = t.rows, k = t.k;
    int32_t *const M = t.M;
    uint8_t *const sk = t.sk;
    put_u64(out, ncol);
    for (int c = 0; c < ncol; c++) { put_u64(out, fI[c]); put_u64(out, fF[c] + 1); }
    put_u64(out, k);
    bwt_encode_raw(sk, k, out);
    if (ncol) {
        uint8_t *b = malloc((size_t)rows * ncol * 4 + 1);
        for (int64_t t = 0; t < rows; t++)
            for (int c = 0; c < ncol; c++) {
                uint32_t u = (uint32_t)M[t * ncol + c];
                uint8_t *p = b + (t * ncol + c) * 4;
                p[0] = u; p[1] = u >> 8; p[2] = u >> 16; p[3] = u >> 24;
            }
        NumCfg g = {4, ncol, 2, segments(rows, ncol), 0};
        g_rows_known = 1;
        num_encode(b, rows * ncol * 4, g, out);
        g_rows_known = 0;
        free(b);
    }
    free(M); free(sk);
}

static void text_decode(Rd *rd, uint8_t *out, int64_t n) {
    int R = (int)get_u64(rd), P = (int)get_in(rd, 0, 256) - 1;
    if (P < 0) { bwt_decode_raw(rd, out, n); return; }
    int ncol = (int)get_in(rd, 0, TMAXC), fI[TMAXC], fF[TMAXC];
    for (int c = 0; c < ncol; c++) { fI[c] = (int)get_in(rd, 0, TMAXD); fF[c] = (int)get_in(rd, 0, TMAXD + 1) - 1; }
    int64_t k = get_in(rd, 0, n);                     // a number takes one byte here
    uint8_t *sk = got(malloc(k + 1));
    bwt_decode_raw(rd, sk, k);
    int64_t rows = 1;
    for (int64_t i = 0; i < k; i++) rows += sk[i] == R;
    must(rows * ncol <= text_most(n));
    uint8_t *b = NULL;
    if (ncol) {
        b = got(malloc((size_t)rows * ncol * 4 + 1));
        num_decode(rd, b, rows * ncol * 4);
    }
    int64_t o = 0, r = 0, i = 0;
    int j = 0;
    for (; i < k && o < n; i++) {
        if (sk[i] == R) { out[o++] = (uint8_t)R; r++; j = 0; continue; }
        if (sk[i] != P) { out[o++] = sk[i]; continue; }
        must(j < ncol);
        const uint8_t *p = b + (r * ncol + j) * 4;
        int32_t v = (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
        char t[32];
        int len = text_render(v, fI[j], fF[j], t);
        must(len <= n - o);
        memcpy(out + o, t, len);
        o += len;
        j++;
    }
    must(o == n && i == k);                              // else some of what is given back would never have been written
    free(sk); free(b);
}

typedef struct Plan {
    int path;
    NumCfg num;
    GridCfg grid;
    int mode, L, R, F;   // bwt: how to read the data first (see bwt_encode); records: L bytes each
    int rows;            // from analyze(): 1 if a picture whose pixels have an even number of bytes came near in the trials
} Plan;

// The path for records: bytes coded by context mixing (reccm.h), in segments of whole records, of
// at least 256K each, since a predictor that starts afresh loses more here than after the transform.
static void cm_encode(const uint8_t *in, int64_t n, int R, Buf *out) {
    int S = segments(n, 1);
    if (S > n / 262144) S = (int)(n / 262144);
    if (S < 1) S = 1;
    int64_t per = (n / S + R - 1) / R * R;
    uint8_t *buf[16];
    int64_t size[16];
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int k = 0; k < S; k++) {
        int64_t st = k * per, len = st >= n ? 0 : (n - st < per || k == S - 1 ? n - st : per);
        uint8_t *work = malloc(len + 1);
        memcpy(work, in + st, len);
        Coder c;
        coder_init_enc(&c, 2 * len);
        reccm_run(&c, work, len, R);
        size[k] = coder_finish(&c); buf[k] = c.out;
        free(work);
    }
    put_u64(out, R);
    put_u64(out, S);
    for (int k = 0; k < S; k++) put_u64(out, size[k]);
    for (int k = 0; k < S; k++) { put(out, buf[k], size[k]); free(buf[k]); }
}

static void cm_decode(Rd *r, uint8_t *out, int64_t n) {
    int R = (int)get_in(r, 1, 1 << 20), S = (int)get_in(r, 1, 16), bad[16];
    must(n / S <= 1 << 28);                              // a weight in reccm.h grows a little with each decision that was certain, and has room for so many
    int64_t per = (n / S + R - 1) / R * R, size[16];
    const uint8_t *at[16];
    for (int k = 0; k < S; k++) size[k] = get_u64(r);
    for (int k = 0; k < S; k++) at[k] = get_bytes(r, size[k]);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int k = 0; k < S; k++) {
        int64_t st = k * per, len = st >= n ? 0 : (n - st < per || k == S - 1 ? n - st : per);
        Coder c;
        coder_init_dec(&c, at[k], size[k]);
        reccm_run(&c, out + (len ? st : 0), len, R);
        bad[k] = coder_over(&c);
    }
    for (int k = 0; k < S; k++) must(!bad[k]);
}

static void encode_plan(const uint8_t *in, int64_t n, Plan pl, Buf *out);

// Codes a sample with each candidate plan and keeps the smallest. The candidates come from the
// periods of the bytes and the cheapest ways to read them as words.
// Pairs of bytes (R, F) such that most records ended by R hold the same number k >= 1 of F, as the
// records predictor of the Python engine finds them, best first by share * log2(k + 2).
static int separators(const uint8_t *in, int64_t n, int (*out)[2], int most) {
    int64_t sn = n < (1 << 16) ? n : (1 << 16);
    int64_t freq[256] = {0};
    count_bytes(in, sn, freq);
    int frequent[16], nf = 0;
    int used[256] = {0};
    for (int j = 0; j < 16; j++) {
        int best = -1;
        for (int v = 0; v < 256; v++) if (!used[v] && freq[v] >= 8 && (best < 0 || freq[v] > freq[best])) best = v;
        if (best < 0) break;
        used[best] = 1;
        frequent[nf++] = best;
    }
    typedef struct { double score; int r, f; } Found;
    Found found[16 * 16];
    int nfound = 0;
    int idx[256];
    for (int v = 0; v < 256; v++) idx[v] = -1;
    for (int j = 0; j < nf; j++) idx[frequent[j]] = j;
    // hists[r][f][k]: how many records that end in r have k of f
    int (*hists)[16][65] = calloc(16, sizeof *hists), since[16][16] = {{0}};
    typedef int V16 __attribute__((vector_size(64)));
    static const int one[31] = {[15] = 1};             // from 15 - b on: 1 at b
    V16 total = {0};
    for (int64_t i = 0; i < sn; i++) {
        const int b = idx[in[i]];
        if (b < 0) continue;
        V16 was, add;
        memcpy(&was, since[b], sizeof was); memcpy(&add, one + 15 - b, sizeof add);
        was = total - was;
        for (int j = 0; j < 16; j++) hists[b][j][was[j] < 64 ? was[j] : 64]++;
        total += add;
        memcpy(since[b], &total, sizeof total);
    }
    for (int ri = 0; ri < nf; ri++) {
        int r = frequent[ri], nrec = (int)freq[r];
        int (*hist)[65] = hists[ri];
        if (nrec < 8) continue;
        for (int fi = 0; fi < nf; fi++) {
            if (fi == ri) continue;
            int k = 1;
            for (int v = 1; v < 64; v++) if (hist[fi][v] > hist[fi][k]) k = v;
            double share = (double)hist[fi][k] / nrec;
            if (share >= 0.9) found[nfound++] = (Found){share * log2(k + 2), r, frequent[fi]};
        }
    }
    for (int i = 0; i < nfound; i++) for (int j = i + 1; j < nfound; j++)
        if (found[j].score > found[i].score) { Found t = found[i]; found[i] = found[j]; found[j] = t; }
    free(hists);
    int m = nfound < most ? nfound : most;
    for (int i = 0; i < m; i++) { out[i][0] = found[i].r; out[i][1] = found[i].f; }
    return m;
}

#ifndef TRIAL_A
#define TRIAL_A 2560
#endif
#ifndef TRIAL_WHOLE
#define TRIAL_WHOLE (1 << 18)
#endif
#ifndef TRIAL_CLOSE
#define TRIAL_CLOSE 140
#endif
#ifndef TRIAL_PART
#define TRIAL_PART 6         // but those take no more than such a part of the data: short data isn't coded many times over. An eighth cost it some wrong choices
#endif
#ifndef TRIAL_B
#define TRIAL_B 16384
#endif
#ifndef GRID_LEARNS
#define GRID_LEARNS 5
#endif
#ifndef WORD_H
#define WORD_H (1 << 15)
#endif
#ifndef TRIAL_KEEP
#define TRIAL_KEEP 3
#endif
#ifndef TRIAL_NEAR
#define TRIAL_NEAR 125
#endif
// An estimate of what the bwt path spends on n bytes read in the given way, at a small part of the
// cost of coding them: after the transform, the cost of each byte's move-to-front rank under
// adaptive counts, by how large the rank before was. In bits, times 256.
static int64_t bwt_proxy(const uint8_t *in, int64_t n, int mode, int L, int R, int F) {
    uint8_t *t = malloc(n + 1), *b = malloc(n + 1);
    const uint8_t *src = in;
    if (mode == READ_COLUMNS) { columns(in, t, n, L, 0); src = t; }
    else if (mode == READ_FIELDS) {
        int64_t len[MAXF];
        field_lengths(in, n, R, F, len);
        fields(in, t, n, R, F, len);
        src = t;
    }
    int32_t *A = malloc((n + 1) * sizeof(int32_t));
    libsais_bwt(src, b, A, (int32_t)n, 0, NULL);
    free(A);
    uint8_t mtf[256];
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    uint32_t cnt[4][256], tot[4];
    for (int c = 0; c < 4; c++) { for (int i = 0; i < 256; i++) cnt[c][i] = 1; tot[c] = 256; }
    int64_t cost = 0;
    int ctx = 0;
    for (int64_t i = 0; i < n; i++) {
        const int r = list_to_front(mtf, b[i]);
        cost += LOG2_256(tot[ctx]) - LOG2_256(cnt[ctx][r]);
        cnt[ctx][r] += 32;
        tot[ctx] += 32;
        if (tot[ctx] > 60000) {
            tot[ctx] = 0;
            for (int j = 0; j < 256; j++) { cnt[ctx][j] = (cnt[ctx][j] + 1) >> 1; tot[ctx] += cnt[ctx][j]; }
        }
        ctx = r == 0 ? 0 : r < 3 ? 1 : r < 16 ? 2 : 3;
    }
    free(t); free(b);
    return cost;
}

double g_stage[6];
static __thread int g_no_bits, g_no_turn;   // 1 if the next call to compress_body isn't to try rows of bits, or to turn words round
static __thread double g_promise;     // bits a byte that the way chosen last took in the windows of its trial
static __thread double g_best_cost;   // of the plan that analyze chose, in bits a byte in its trials
static double now(void);

// A cheap estimate of what the grid path makes of a window: the bits of each sample's distance from
// the median edge detector's guess.
static int64_t grid_proxy(const uint8_t *in, int64_t n, GridCfg g) {
    const int64_t st = (int64_t)g.C * g.sb, row = st * g.W;
    int64_t bits = 0, seen = 0;
    uint8_t used[256] = {0};
    for (int64_t y = 1; (y + 1) * row <= n && seen < 6000; y++) {
        const uint8_t *r = in + y * row;
        const int64_t m = row < 6000 ? row : 6000;
        for (int64_t i = st; i + g.sb <= m; i += g.sb, seen++) {
            int a, b, c, x;
            if (g.sb == 1) { x = r[i]; a = r[i - st]; b = r[i - row]; c = r[i - row - st]; used[x] = 1; }
            else { int16_t v[4]; memcpy(v, r + i, 2); memcpy(v + 1, r + i - st, 2); memcpy(v + 2, r + i - row, 2); memcpy(v + 3, r + i - row - st, 2); x = v[0]; a = v[1]; b = v[2]; c = v[3]; }
            const int hi = a > b ? a : b, lo = a > b ? b : a, p = c >= hi ? lo : c <= lo ? hi : a + b - c, d = x > p ? x - p : p - x;
            bits += 32 - __builtin_clz((unsigned)d * 2 + 1);
        }
    }
    if (g.sb == 1 && seen) {                      // where only some of the values between the least and the largest occur, an error is cheaper by that
        int lo = 256, hi = 0, k = 0;
        for (int v = 0; v < 256; v++) if (used[v]) { k++; hi = v; if (lo == 256) lo = v; }
        const int64_t less = (int64_t)(log2((double)(hi - lo + 1) / k) * (double)seen);
        bits = bits - less > seen ? bits - less : seen;
    }
    return seen ? bits * (n / g.sb) / seen / 8 : n;
}
#include "sound.h"
#include "turn.h"

// How far back the values are most alike, in words of w bytes, for up to `most` distances over 16: for a picture, the pixel above. A smooth
// one repeats no bytes, so its periods may miss that. Compares some hundred pairs of neighbors with all that lie before.
static int alike(const uint8_t *in, int64_t n, int w, int o, int *lag, int most) {
    enum { FAR = 4096, SPOTS = 320 };
    const int64_t m = (n - o) / w;
    if (m < 4 * FAR) return 0;
    OWN(float, sum, FAR + 1); OWN(int32_t, v, FAR + 2);
    memset(sum, 0, (FAR + 1) * sizeof *sum);
    uint64_t at = 0;
    for (int k = 0; k < SPOTS; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + o + (int64_t)((unsigned __int128)at * (uint64_t)(m - FAR - 2) >> 64) * w;
        if (w == 1) for (int i = 0; i < FAR + 2; i++) v[i] = p[i];
        else for (int i = 0; i < FAR + 2; i++) { int16_t x; memcpy(&x, p + 2 * i, 2); v[i] = x; }
        const int32_t a = v[FAR], b = v[FAR + 1];
        int64_t all = 0;
        for (int i = FAR - 256; i < FAR; i++) all += abs(v[i] - a);
        const float unit = 1.0f / (float)(all + 256);          // each spot counts the same, bright or dark
        for (int i = 0; i < FAR; i++) sum[i] += (float)(abs(v[i] - a) + abs(v[i + 1] - b)) * unit;
    }
    int found = 0;                                    // sum[FAR - L] is for the distance L
    float had[8];
    for (int L = 17; L < FAR; L++) {
        const float s = sum[FAR - L];
        if (s >= sum[FAR - L + 1] || s > sum[FAR - L - 1] || (found == most && s >= had[found - 1])) continue;
        int k = found < most ? found++ : found - 1;
        for (; k && had[k - 1] > s; k--) { had[k] = had[k - 1]; lag[k] = lag[k - 1]; }
        had[k] = s; lag[k] = L;
    }
    return found;
}

// The same for longer rows, of 4096 to 32768 words, if there would be 128 of them: at fewer spots, and in 16 bits.
static int alike_far(const uint8_t *in, int64_t n, int w, int o, int *lag, int most) {
    enum { NEAR = 4096, FAREST = 1 << 15, SPOTS = 128 };
    const int64_t m = (n - o) / w;
    if (m / 128 < NEAR + 64) return 0;
    const int far = m / 128 < FAREST ? (int)(m / 128) : FAREST, looked = far - NEAR;       // looked: distances. sum[i] is for far - i
    uint16_t *const sum = got(calloc((size_t)looked + 1, 2)), *const v = got(malloc(((size_t)far + 2) * 2));
    uint64_t at = 0;
    for (int k = 0; k < SPOTS; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + o + (int64_t)((unsigned __int128)at * (uint64_t)(m - far - 2) >> 64) * w;
        if (w == 1) for (int i = 0; i < looked + 2; i++) v[i] = p[i]; else memcpy(v, p, ((size_t)looked + 2) * 2);
        uint16_t near[256], a, b;
        if (w == 1) { a = p[far]; b = p[far + 1]; for (int i = 0; i < 256; i++) near[i] = p[far - 256 + i]; } else { memcpy(&a, p + 2 * far, 2); memcpy(&b, p + 2 * far + 2, 2); memcpy(near, p + 2 * (far - 256), 512); }
        const uint16_t turn = w == 1 ? 0 : 0x8000;             // samples have a sign
        a ^= turn; b ^= turn;
        uint32_t all = 0;
        for (int i = 0; i < 256; i++) { const uint16_t x = near[i] ^ turn; all += (uint32_t)(x > a ? x - a : a - x); }
        const uint32_t scale = (1u << 22) / ((all >> 8) + 1);  // each spot counts the same, bright or dark: 64 for a usual difference
        const uint16_t by = (uint16_t)(scale < 65535 ? scale : 65535);
        for (int i = 0; i < looked; i++) {
            const uint16_t x = v[i] ^ turn, y = v[i + 1] ^ turn, d = x > a ? x - a : a - x, e = y > b ? y - b : b - y;
            const uint16_t s = (uint16_t)((uint32_t)(uint16_t)((d >> 1) + (e >> 1) + (d & e & 1)) * by >> 16);
            sum[i] = (uint16_t)(sum[i] + (s < 511 ? s : 511));
        }
    }
    int found = 0, had[8];
    for (int i = looked - 1; i > 0; i--) {                     // the shortest first
        const int s = sum[i];
        if (s >= sum[i + 1] || s > sum[i - 1] || (found == most && s >= had[found - 1]) || i == looked - 1) continue;
        int k = found < most ? found++ : found - 1;
        for (; k && had[k - 1] > s; k--) { had[k] = had[k - 1]; lag[k] = lag[k - 1]; }
        had[k] = s; lag[k] = far - i;
    }
    free(sum); free(v);
    return found;
}

// How well rows of W pixels fit all of the data: bits a pixel for what the median predictor leaves, of pixels from everywhere.
// A few rows can't tell: there, two rows taken as one look better as often as not.
static double grid_fits(const uint8_t *in, int64_t n, GridCfg g, int look) {
    const int64_t st = (int64_t)g.C * g.sb, row = st * g.W, room = (n - g.o - row - st) / g.sb - 2;
    if (room < 4096) return 1e30;
    float sum = 0, both = 0;                                  // of what is left, and of that less what is left of the value before: another channel's
    uint64_t at = 0;
    for (int i = 0; i < look; i++) {
        at += 0x9E3779B97F4A7C15u;                            // the golden ratio of all: evenly spread, in no step with the rows
        const uint8_t *p = in + g.o + row + st + g.sb + (int64_t)((unsigned __int128)at * (uint64_t)room >> 64) * g.sb;
        int e[2];
        for (int k = 0; k < (g.C > 1 ? 2 : 1); k++, p -= g.sb) {
            int a, b, c, x;
            if (g.sb == 1) { x = p[0]; a = p[-st]; b = p[-row]; c = p[-row - st]; }
            else { int16_t v[4]; memcpy(v, p, 2); memcpy(v + 1, p - st, 2); memcpy(v + 2, p - row, 2); memcpy(v + 3, p - row - st, 2); x = v[0]; a = v[1]; b = v[2]; c = v[3]; }
            e[k] = x - med(a, b, c);
        }
        sum += tu_log((float)e[0]);
        if (g.C > 1) both += tu_log((float)(e[0] - e[1]));
    }
    if (g.C > 1 && both < sum) sum = (sum + both * (float)(g.C - 1)) / (float)g.C;
    return sum / (float)look + 3.0 * (double)row / (double)n;       // the first row has none above it, for about 3 bits a pixel
}

// With several channels: at which of them a pixel begins. What is left of a value after its neighbors is alike in the channels of one pixel,
// so it differs most from one value to the next where two pixels meet.
static int grid_phase(const uint8_t *in, int64_t n, GridCfg g) {
    enum { LOOK = 1 << 14 };
    const int64_t st = (int64_t)g.C * g.sb, row = st * g.W, room = (n - g.o - row - 2 * st) / st - 1;
    if (g.C < 2 || room < 512) return 0;
    float sum[4] = {0};
    uint64_t at = 0;
    for (int i = 0; i < LOOK / g.C; i++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *p = in + g.o + row + st + (int64_t)((unsigned __int128)at * (uint64_t)room >> 64) * st;
        int e[5];
        for (int k = 0; k <= g.C; k++, p += g.sb) {
            int a, b, c, x;
            if (g.sb == 1) { x = p[0]; a = p[-st]; b = p[-row]; c = p[-row - st]; }
            else { uint16_t v[4]; memcpy(v, p, 2); memcpy(v + 1, p - st, 2); memcpy(v + 2, p - row, 2); memcpy(v + 3, p - row - st, 2); x = v[0]; a = v[1]; b = v[2]; c = v[3]; }
            e[k] = x - med(a, b, c);
        }
        for (int k = 0; k < g.C; k++) sum[k] += tu_log((float)(e[k + 1] - e[k]));
    }
    int most = g.C - 1;                                       // the last channel, unless another stands out
    for (int k = 0; k < g.C; k++) if (sum[k] > sum[most] * 1.01f) most = k;
    return (most + 1) % g.C;
}

static __thread struct { int w, c; } g_sound;     // for sound that was between the frames of a video: bytes to a sample, and channels
#ifndef WINDOWS
#define WINDOWS 3
#endif
static void encode_plan(const uint8_t *in, int64_t n, Plan pl, Buf *out);
#ifndef PAIR_AHEAD
#define PAIR_AHEAD 10          // thousandths: two channels learn slower, and a sample is short. As one they have to take so much less there. Over 22 sounds this costs nothing, and where it hung by 11 bytes, all of it took 6% less
#endif
// What a piece of the data takes with a plan: a 16th of it, from 64 to 256 KiB, or a part of that, from two fifths of it on
static int64_t piece_takes(const uint8_t *in, int64_t n, Plan p, int part) {
    int64_t piece = n / 16 < 1 << 18 ? n / 16 : 1 << 18; if (piece < 1 << 16) piece = 1 << 16;
    piece /= part;
    const int64_t o = p.path == PATH_NUM ? p.num.o : p.path == PATH_GRID ? p.grid.o : 0, row = p.path == PATH_NUM ? p.num.w * p.num.c : p.path == PATH_GRID ? (int64_t)p.grid.W * p.grid.C * p.grid.sb : p.path == PATH_BWT && p.mode == READ_COLUMNS ? p.L : 1;
    if (piece < 4 * row) piece = 4 * row;
    if (n - o < 2 * piece) return INT64_MAX / 4;
    if (p.path == PATH_NUM) p.num.o = 0;
    if (p.path == PATH_GRID) p.grid.o = 0;
    Buf b = {0}; const int64_t from = o + (n - o - piece) * 2 / 5 / row * row, len = piece / row * row;
    g_trial = 1; encode_plan(in + from, len, p, &b); g_trial = 0;
    const int64_t takes = (int64_t)((double)b.n * (double)piece / (double)len); free(b.p);
    return takes;
}
// Bytes that are equally common may still tell of each other, as in a signal that wanders through all values. Do they, at one of a few distances? Pairs of their upper halves are counted in 16 places
#ifndef PR_CLEAR
#define PR_CLEAR(all) (400 + 0.06 * (double)(all))        // chi-squared of 256 kinds of pairs: noise has 225, and seldom more than 330. The rest is about what half a percent less would show
#endif
static int pairs_tell(const uint8_t *in, int64_t n) {
    static const uint8_t back[] = {1, 2, 3, 4, 6, 8, 12, 16};
    const int64_t some = n < 1 << 17 ? (n - 16) / 16 : 4096;
    double most = 0; int where = 0;
    for (int k = 0; k < 8; k++) {
        uint32_t seen[256] = {0}, first[16] = {0}, second[16] = {0};
        for (int p = 0; p < 16; p++) {
            const uint8_t *const x = in + 16 + (n - 16 - some) / 15 * p;
            for (int64_t i = 0; i < some; i++) seen[(x[i - back[k]] & 0xF0) | x[i] >> 4]++;
        }
        for (int i = 0; i < 256; i++) { first[i >> 4] += seen[i]; second[i & 15] += seen[i]; }
        double sum = 0;
        for (int i = 0; i < 256; i++) { const double as = (double)first[i >> 4] * second[i & 15] / (double)(some * 16); if (as > 0) sum += (seen[i] - as) * (seen[i] - as) / as; }
        if (sum > most) most = sum, where = back[k];
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "equally common bytes: pairs %d apart have %.0f, for %lld bytes%s\n", where, most, (long long)n, most > PR_CLEAR(some * 16) ? ", so they aren't stored" : "");
    return most > PR_CLEAR(some * 16);
}
static __thread double g_beat;        // for the next call of analyze: only numbers and pictures are of use, and only if they take less than so many bits a byte
#ifndef BEAT_FAR
#define BEAT_FAR 1.15                 // on the first windows, they may take so many times that
#endif
static Plan analyze(const uint8_t *in, int64_t n) {
    const double beat = g_beat;
    g_beat = 0;
    if (n < 4096) { g_best_cost = 1e30; return (Plan){PATH_BYTES}; }
    {
        // Data that is already compressed: bytes about equally common, and nothing that zstd at its
        // fastest finds. Then no trial can win, and they would cost as much as all the rest.
        double h = 0;
        for (int all = 0; all < 2 && (!all || h >= 7.9); all++) {   // a sample tells for most data
            int64_t cnt[256] = {0}, m = n;
            if (!all && n >= 1 << 17) { m = 1 << 16; for (int k = 0; k < 16; k++) count_bytes(in + (n - 4096) / 15 * k, 4096, cnt); }
            else count_bytes(in, n, cnt);
            h = 0;
            for (int b = 0; b < 256; b++) if (cnt[b]) h -= (double)cnt[b] / m * log2((double)cnt[b] / m);
            if (m == n) break;
        }
        if (h >= 7.99) {
            size_t cap = ZSTD_compressBound(n);
            void *z = malloc(cap);
            size_t zn = ZSTD_compress(z, cap, in, n, 1);
            free(z);
            if (!ZSTD_isError(zn) && (int64_t)zn * 100 >= n * 99 && !pairs_tell(in, n)) return (Plan){PATH_STORE};
        }
    }
    double ts = now();
    int64_t sn = n < (1 << 16) ? n : (1 << 16);
    int periods[16];
    int np = g_known.n == n ? g_known.np : byte_periods(in, n, periods, 6);
    if (g_known.n == n) memcpy(periods, g_known.p, sizeof periods);
    g_stage[0] += now() - ts; ts = now();
    int strides[32], ns = 0;
    int fixed[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (int i = 0; i < 8; i++) strides[ns++] = fixed[i];
    for (int i = 0; i < np; i++) if (periods[i] <= 512) strides[ns++] = periods[i];
    typedef struct { double cost; int w, c, at; } Cand;
    Cand cand[256];
    int nc = 0;
    int ws[] = {1, 2, 4, 8};
    int64_t cn = n < (1 << 13) ? n : (1 << 13);
    for (int i = 0; i < ns; i++) for (int k = 0; k < 4; k++) {
        int st = strides[i], w = ws[k];
        if (st % w || st / w > 64) continue;
        int dup = 0;
        for (int j = 0; j < nc; j++) dup |= cand[j].w == w && cand[j].c == st / w;
        // in the middle, past any header, on a whole number of rows from the start
        int64_t at = (n / 2 - cn / 2) / st * st;
        if (!dup) cand[nc++] = (Cand){shape_cost(in + at, cn, w, st / w), w, st / w, 0};
    }
    for (int i = 0; i < nc; i++) for (int j = i + 1; j < nc; j++)
        if (cand[j].cost < cand[i].cost) { Cand t = cand[i]; cand[i] = cand[j]; cand[j] = t; }
    // Loud sound looks like noise there, whatever its shape is. sound.h asks at several places, and if none of the first three does about as well, that is one more. Only so are words of 3 bytes tried
    int tried = 3; SoShape named = {0};
    if (n >= SO_LEAST && !g_sound.c) {
        static const uint8_t bytes[] = {1, 2, 3, 4, 6, 8, 12}; SoShape more = so_best(in, n); SoWords words; double first = 1e30;
        if (more.c == 1 && so_pair(in + more.at, n - more.at, more.w)) more.c = 2;
        double far = more.w >= 3 && more.cost < 7 ? 1.25 : 0.99;       // bytes that are looked at one by one seem to take as little as three together, if one of them is always 0, but they take more
        for (int i = 0; i < 3 && i < nc; i++) if (cand[i].w == more.w && cand[i].at == more.at && cand[i].c > more.c && cand[i].c % more.c == 0 && far < 1.03) far = 1.03;     // the same samples in longer rows
        so_words(in, n, 1, 0, &words);
        for (int i = 0; i < 7; i++) { const double cost = so_cost(&words, bytes[i]); if (cost < first) first = cost; }
        for (int i = 0; i < 3 && i < nc && more.cost < far * first; i++) if (cand[i].w > 1) { so_words(in, n, cand[i].w, 0, &words); const double cost = so_cost(&words, cand[i].c); if (cost < first) first = cost; }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "sound: %.3f bits a byte with %d bytes x%d from %d, and %.3f without%s\n", more.cost, more.w, more.c, more.at, first, more.cost < far * first ? ", so it is tried" : "");
        if (more.cost < far * first && nc < 256) { more.at += so_first(in + more.at, n - more.at, more.w, more.c) * more.w; const int at = nc < 3 ? nc : 3; memmove(cand + at + 1, cand + at, (size_t)(nc++ - at) * sizeof *cand); cand[at] = (Cand){0, more.w, more.c, more.at}; tried = at + 1; named = more; }
        else for (int i = 0; i < 3 && i < nc; i++) if (cand[i].w == more.w && cand[i].c == more.c && cand[i].at == more.at) named = more;
    }
    g_stage[1] += now() - ts; ts = now();
    Plan trials[48];
    int nt = 0;
    if (!beat) { trials[nt++] = (Plan){PATH_BYTES}; trials[nt++] = (Plan){PATH_BWT}; }
    for (int k = 0, tried = 0; k < np && tried < 3 && !beat; k++)
        if (periods[k] >= 3 && periods[k] <= 4096) {
            trials[nt++] = (Plan){PATH_BWT, .mode = READ_COLUMNS, .L = periods[k]};
            tried++;
        }
    int seps[3][2];
    const int nsep = beat ? 0 : separators(in, n, seps, 3);
    g_stage[2] += now() - ts; ts = now();
    for (int i = 0; i < nsep; i++) trials[nt++] = (Plan){PATH_BWT, .mode = READ_FIELDS, .R = seps[i][0], .F = seps[i][1]};
    for (int i = 0; i < nsep; i++) {
        int dup = 0;
        for (int j = 0; j < i; j++) dup |= seps[j][0] == seps[i][0];
        if (!dup && (seps[i][0] < '0' || seps[i][0] > '9')) trials[nt++] = (Plan){PATH_TEXT, .R = seps[i][0]};
    }
    GridCfg grids[2] = {{0}};                         // the rows of pixels that fit best, with one channel and with more
    double grid_cost[2] = {1e29, 1e29};
    int hint = 0, hint_end = 0;                       // which plans are only there since sound.h says so
    for (int i = 0; i < nc && i < tried; i++) {
        int w = cand[i].w, c = cand[i].c;
        if (i == 3) hint = hint_end = nt;
        if (w > 4) continue;
        const int bytes = w == 1 && c == 1;   // as numbers in a row, the bwt path does them better; but they may be a gray picture
        int64_t starts[1] = {body_start(in + cand[i].at, n - cand[i].at, w, c) + cand[i].at};
        for (int si = 0; si < 1; si++) {
            int64_t o = starts[si];
            if (o > n / 4) o = 0;
            if (!bytes) trials[nt++] = (Plan){PATH_NUM, {w, c, 2, 1, o}};
            if (c == 1 && !bytes) trials[nt++] = (Plan){PATH_NUM, {w, c, 16, 1, o}};
            if ((i == 3 || (named.c && w == named.w && cand[i].at == named.at)) && c == 2 && w > 1) trials[nt++] = (Plan){PATH_NUM, {w, 1, 16, 1, o}};       // where two channels are alike and the tones pure, one long filter over both is better
            if (i == 3) hint_end = nt;
            // rows of pixels: a period that is a multiple of the stride
            if (w <= 2 && c <= 4) {
                int lags[8];
                int nl = alike(in, n, w, (int)(o % w), lags, 4);
                const int st = w * c;
                nl += alike_far(in, n, w, (int)(o % w), lags + nl, 4);
                for (int k = 0; k < np + nl; k++) {
                    const int row = k < np ? periods[k] : lags[k - np] * w;
                    if (row % st || row / st < 16 || row / st > GRID_WIDEST) continue;
                    const GridCfg g = {row / st, c, w, 1, o};
                    GridCfg *const grid = &grids[c > 1];
                    double *const least = &grid_cost[c > 1];
                    if (grid_fits(in, n, g, 256) / w > *least * 1.25 + 0.05) continue;      // a glance is enough for most
                    const double cost = grid_fits(in, n, g, 4096) / w;
                    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "grid of %d x%d, %d bytes: %.3f bits\n", g.W, c, w, cost);
                    if (cost < *least || (cost == *least && g.W * g.C < grid->W * grid->C)) { *least = cost; *grid = g; }
                }
            }
        }
    }
    if (g_sound.c) {                                       // as in the list, or once more
        int is = 0; for (int i = 0; i < nt; i++) is |= trials[i].path == PATH_NUM && trials[i].num.w == g_sound.w && trials[i].num.c == g_sound.c && !trials[i].num.o;
        if (!is) trials[nt++] = (Plan){PATH_NUM, {g_sound.w, g_sound.c, 2, 1, 0}};
    }
    if (grids[1].W) grids[1].o += (int64_t)grid_phase(in, n, grids[1]) * grids[1].sb;
    for (int k = 0; k < 2; k++) if (grids[k].W && nt < 46 && grid_cost[k] < grid_cost[!k] * 1.3) trials[nt++] = (Plan){PATH_GRID, .grid = grids[k]};
    // Floats that are short decimals: in any shape of 4- or 8-byte words, the fewest places for which
    // 95% of a sample from the middle is exact.
    for (int i = 0; i < nc && nt < 46; i++) {
        int w = cand[i].w, c = cand[i].c;
        if (w != 4 && w != 8) continue;
        int64_t m = n / (w * c) / 2 * (w * c), cnt = 512;
        if (cnt * w > n - m) cnt = (n - m) / w;
        if (cnt < 64) continue;
        for (int k = 0; k <= 6; k++) {
            int64_t ok = 0, v;
            for (int64_t t = 0; t < 64; t++) ok += dec_from(in + m + t * w, w, k, &v);
            if (ok < 60) continue;   // a quick look first
            ok = 0;
            for (int64_t t = 0; t < cnt; t++) ok += dec_from(in + m + t * w, w, k, &v);
            if (ok * 100 >= cnt * 95) {
                trials[nt++] = (Plan){PATH_NUM, {w, c, 2, 1, 0, k + 1}};
                break;
            }
        }
    }
    // Each plan codes two windows of the body, past the longest header that any plan found: one
    // near the start and one past the middle, each starting on the plan's own grid of words. All
    // plans code small windows; the best few code larger ones. zstd gains less than the others
    // as the data grows, so it must win clearly.
    g_stage[3] += now() - ts; ts = now();
    if (!nt) { g_best_cost = 1e30; return (Plan){PATH_BYTES}; }
    int64_t sizes[48], early[48] = {0}, soon = 0;             // early: in the first round, and the best of those
    int order[48];
    for (int i = 0; i < nt; i++) order[i] = i;
    static const int look[2] = {TRIAL_A, TRIAL_B};
    int64_t omax = 0;
    for (int i = 0; i < nt; i++) {
        int64_t o = trials[i].path == PATH_NUM ? trials[i].num.o : trials[i].path == PATH_GRID ? trials[i].grid.o : 0;
        if (i >= hint && i < hint_end) continue;
        omax = o > omax ? o : omax;
    }
    // Not at a half: rows and records often divide the data evenly, and both windows would show the same part of one,
    // such as the black margin of two pictures. Nor at the start, where a header is that no plan foresaw.
    static const double where[2][3] = {{0.03, 0.618}, {0.03, 0.36, 0.69}};
    double wx[3]; for (int k = 0; k < WINDOWS; k++) wx[k] = where[WINDOWS - 2][k];
    if (SWITCH("T_W")) sscanf(SWITCH("T_W"), "%lf/%lf/%lf", wx, wx + 1, wx + 2);
    int64_t win[WINDOWS];
    for (int k = 0; k < WINDOWS; k++) win[k] = omax + (int64_t)(wx[k] * (double)(n - omax));
    for (int round = 0; round < 2; round++) {
        int count = nt;
        if (round == 1) {
            // only those that came near in the first round; a grid may have been slower to learn, or numbers than a grid. The ways of reading for the bwt path
            // are close to each other, and an estimate will choose between them, so they don't take the places of the rest.
            int rest[48], nr = 0, kept = 0, others = 0, ways = 0;
            for (int q = 0; q < nt; q++) {
                const int i = order[q], path = trials[i].path, slow = path == PATH_GRID || (path == PATH_NUM && trials[order[0]].path == PATH_GRID);
                const int far = (double)sizes[i] * 100 > (double)sizes[order[0]] * (slow ? TRIAL_NEAR + 40 : TRIAL_NEAR);
                if (q && (far || (path == PATH_BWT ? ways >= TRIAL_KEEP : others + (ways > 0) >= TRIAL_KEEP))) { rest[nr++] = i; continue; }
                if (path == PATH_BWT) ways++; else others++;
                order[kept++] = i;
            }
            count = kept;
            for (int q = 0; q < nr; q++) order[kept++] = rest[q];
        }
        int64_t half = (int64_t)look[round] * 2 / WINDOWS;
        if (half > (n - omax) / (2 * WINDOWS)) half = (n - omax) / (2 * WINDOWS);
        if (round == 1 && half > (n - omax) / (TRIAL_PART * WINDOWS)) half = (n - omax) / (TRIAL_PART * WINDOWS);
        if (round == 1) {
            // Ways of reading the data for the bwt path differ only before the transform, so a
            // cheap estimate ranks them: only the best goes on to be coded. If no other path is
            // left, nothing needs coding.
            int nb = 0, bestb = -1, first = -1;
            (void)first;
            int64_t bestp = 0, pr[48];
            for (int q = 0; q < count; q++) if (trials[order[q]].path == PATH_BWT) nb++;
            if (nb >= 2) {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
                for (int q = 0; q < count; q++) {
                    Plan p = trials[order[q]];
                    if (p.path != PATH_BWT) continue;
                    int64_t stride = p.mode == READ_COLUMNS ? p.L : 1;
                    int64_t h = half < (n - omax) / WINDOWS ? half : (n - omax) / WINDOWS;
                    const int64_t *const at = win;
                    int64_t cost = 0;
                    for (int k = 0; k < WINDOWS; k++) {
                        int64_t st = (at[k] + stride - 1) / stride * stride;
                        int64_t len = st + h <= n ? h : n - st;
                        if (len > 0) cost += bwt_proxy(in + st, len, p.mode, p.L, p.R, p.F);
                    }
                    pr[q] = cost;
                    if (SWITCH("FAST_DEBUG")) {
                        char d[128];
                        void describe(Plan p, char *s);
                        describe(p, d);
                        fprintf(stderr, "  proxy %-36s %8lld (round 1 %lld)\n", d, (long long)(cost / 2048),
                                (long long)sizes[order[q]]);
                    }
                }
                for (int q = 0; q < count; q++) {
                    if (trials[order[q]].path != PATH_BWT) continue;
                    if (first < 0) first = q;
                    if (bestb < 0 || pr[q] < bestp) { bestb = order[q]; bestp = pr[q]; }
                }
                // Within 0.5% of the best they are as good, and the plain transform is the simplest.
                // Within 3% the estimate can't tell, and coding decides. Beyond, they are out.
                int plain = -1;
                for (int q = 0; q < count; q++)
                    if (trials[order[q]].path == PATH_BWT && trials[order[q]].mode == READ_BYTES &&
                        pr[q] * 200 <= bestp * 201) plain = q;
                int kept = 0;
                for (int q = 0; q < count; q++) {
                    int i = order[q];
                    if (trials[i].path != PATH_BWT) { order[kept++] = i; continue; }
                    int keep = plain >= 0 ? q == plain
                             : i == bestb || (pr[q] * 100 <= bestp * 103 && pr[q] * 200 > bestp * 201);
                    if (keep) order[kept++] = i;
                }
                // the plans dropped go after those kept, so that order stays a permutation
                int k2 = kept;
                for (int i = 0; i < nt; i++) {
                    int seen = 0;
                    for (int j = 0; j < k2; j++) seen |= order[j] == i;
                    if (!seen) order[k2++] = i;
                }
                count = kept;
            }
            if (count == 1) break;
        }
        // In the first round too, only the best way of reading for the bwt path is coded: the others
        // are taken to be larger by as much as the estimate says.
        int64_t guess0[48];
        int lead = -1;
        if (round == 0) {
            for (int q = 0; q < count; q++) {
                const int i = order[q];
                const Plan p = trials[i];
                if (p.path != PATH_BWT) continue;
                const int64_t stride = p.mode == READ_COLUMNS ? p.L : 1;
                int64_t h = half > 4 * stride ? half : 4 * stride, coded = 0, cost = 0;
                if (h > (n - omax) / WINDOWS) h = (n - omax) / WINDOWS;
                const int64_t *const at = win;
                for (int k = 0; k < WINDOWS; k++) {
                    const int64_t st = (at[k] + stride - 1) / stride * stride, len = st + h <= n ? h : n - st;
                    if (len > 0) { cost += bwt_proxy(in + st, len, p.mode, p.L, p.R, p.F); coded += len; }
                }
                guess0[i] = coded ? (int64_t)((double)cost * (WINDOWS * half) / coded) + 1 : INT64_MAX / 4;
                if (lead < 0 || guess0[i] < guess0[lead]) lead = i;
            }
        }
        #define TRIAL_LATER(i) (trials[i].path == PATH_GRID || (round == 0 && (i) >= hint && (i) < hint_end))
        for (int later = 0; later < 2; later++) {
        int64_t least = INT64_MAX / 4; int numbers = 0;     // of the others: the best size, and is it one of numbers?
        if (later) for (int q = 0; q < count; q++) if (!TRIAL_LATER(order[q]) && sizes[order[q]] < least) least = sizes[order[q]], numbers = trials[order[q]].path == PATH_NUM;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int q = 0; q < count; q++) {
            int i = order[q];
            Plan p = trials[i];
            if (TRIAL_LATER(i) != later) continue;
            const int grids = p.path == PATH_GRID;
            if (later && !grids && !numbers && named.cost * (double)(WINDOWS * half) / 8 > (double)least * 5 / 4) { sizes[i] = INT64_MAX / 4; continue; }     // (the estimate is good for sound, and much too high for other data)
            if (lead >= 0 && p.path == PATH_BWT && i != lead) { sizes[i] = INT64_MAX / 4; continue; }
            Buf b = {0};
            int64_t stride = p.path == PATH_NUM ? p.num.w * p.num.c
                           : p.path == PATH_GRID ? (int64_t)p.grid.W * p.grid.C * p.grid.sb
                           : p.path == PATH_BWT && p.mode == READ_COLUMNS ? p.L : 1;
            int64_t o = p.path == PATH_NUM ? p.num.o : p.path == PATH_GRID ? p.grid.o : 0;
            if (p.path == PATH_NUM) p.num.o = 0;
            if (p.path == PATH_GRID) p.grid.o = 0;
            int64_t h = half > 4 * stride ? half : 4 * stride;   // a grid needs a few rows
            if (named.c && p.path == PATH_NUM && p.num.w == named.w && p.num.c == named.c && o == named.at && h < 256 * stride) h = 256 * stride < TRIAL_B ? 256 * stride : TRIAL_B;      // each channel has as much to learn, whatever their number is
            if (h > (n - omax) / WINDOWS) h = (n - omax) / WINDOWS;
            const int64_t *const at = win;
            int64_t coded = 0, first = 0, firsts = 0;            // first: what the first rows take. They alone may take more than all of the windows
            if (grids) {                           // slow, so only if it may win
                int64_t guess = 0;
                for (int k = 0; k < WINDOWS; k++) {
                    int64_t st = at[k] <= o ? o : o + (at[k] - o + stride - 1) / stride * stride, len = st + h <= n ? h : n - st;
                    if (len > 0) { guess += grid_proxy(in + st, len, p.grid); coded += len; }
                }
                if (coded && least < INT64_MAX / 8 && guess * (WINDOWS * half) / coded > least * 5 / 4) { sizes[i] = INT64_MAX / 4; continue; }
                coded = 0;
            }
            for (int k = 0; k < WINDOWS; k++) {
                int64_t st = at[k] <= o ? o : o + (at[k] - o + stride - 1) / stride * stride;
                int64_t len = st + h <= n ? h : n - st;
                if (len <= 0) continue;
                g_trial = 1;
                encode_plan(in + st, len, p, &b);
                if (grids && len >= 3 * stride && len < 24 * stride) {   // the first row has none above it, and there are few rows here: it counts as in all of the data
                    Buf f = {0};
                    encode_plan(in + st, stride, p, &f);
                    coded -= stride; first += f.n; firsts++;
                    free(f.p);
                }
                g_trial = 0;
                coded += len;
            }
            const int64_t rest = b.n > first ? b.n - first : 0;
            sizes[i] = coded ? rest * (WINDOWS * half) / coded : INT64_MAX / 4;   // per byte coded
            if (firsts) sizes[i] += (int64_t)((double)(WINDOWS * half) / (double)(n - o) * ((double)first / firsts - (double)rest / coded * stride));
            if (p.path == PATH_BYTES) sizes[i] += sizes[i] / 16;
            if (p.path == PATH_CM) sizes[i] += sizes[i] * 2 / 25;
            if (p.path == PATH_GRID) sizes[i] -= sizes[i] * GRID_LEARNS / 100;   // it has the most to learn
            free(b.p);
        }
        }
        if (lead >= 0) for (int i = 0; i < nt; i++)
            if (trials[i].path == PATH_BWT && i != lead) sizes[i] = (int64_t)((double)sizes[lead] * guess0[i] / guess0[lead]);
        for (int x = 0; x < count; x++) for (int y = x + 1; y < count; y++)
            if (sizes[order[y]] < sizes[order[x]]) { int t = order[x]; order[x] = order[y]; order[y] = t; }
        if (round == 0) memcpy(early, sizes, (size_t)nt * sizeof *early), soon = sizes[order[0]];
        // Records that no plan codes in under 4 bits a byte are tried with context mixing, which
        // is slower and pays only there.
        if (round == 0 && beat && (double)sizes[order[0]] * 8 > BEAT_FAR * beat * (double)(WINDOWS * half)) { g_best_cost = 1e30; return (Plan){PATH_BYTES}; }
        if (round == 0 && !beat && sizes[order[0]] * 2 >= WINDOWS * half && nt < 46) {
            int first = nt, g = np ? periods[0] : 0;
            for (int k = 1; k < np && k < 3; k++) { int a = g, b = periods[k]; while (b) { int t = a % b; a = b; b = t; } g = a; }
            if (g >= 2 && g <= 64) trials[nt++] = (Plan){PATH_CM, .L = g};
            for (int k = 0; k < np && nt < first + 2; k++)
                if (periods[k] >= 2 && periods[k] <= 64 && periods[k] != g) trials[nt++] = (Plan){PATH_CM, .L = periods[k]};
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
            for (int i = first; i < nt; i++) {
                Buf b = {0};
                int64_t stride = trials[i].L, h = half;
                if (h > (n - omax) / WINDOWS) h = (n - omax) / WINDOWS;
                const int64_t *const at = win;
            int64_t coded = 0;
                for (int k = 0; k < WINDOWS; k++) {
                    int64_t st = (at[k] + stride - 1) / stride * stride, len = st + h <= n ? h : n - st;
                    if (len <= 0) continue;
                    encode_plan(in + st, len, trials[i], &b);
                    coded += len;
                }
                sizes[i] = coded ? b.n * (WINDOWS * half) / coded : INT64_MAX / 4;
                sizes[i] += sizes[i] * 2 / 25;   // it gains less from larger blocks, and is slower
                free(b.p);
            }
            for (int i = first; i < nt; i++) order[i] = i;
            count = nt;
            for (int x = 0; x < count; x++) for (int y = x + 1; y < count; y++)
                if (sizes[order[y]] < sizes[order[x]]) { int t = order[x]; order[x] = order[y]; order[y] = t; }
        }
        // Two or more rows of a picture taken as one look nearly as good in a small window: if a row
        // that fits a whole number of times into the best one is within 4% of it, it is the row.
        for (int x = 1; x < count && trials[order[0]].path == PATH_GRID; x++) {
            const Plan a = trials[order[0]], b = trials[order[x]];
            if (b.path != PATH_GRID || b.grid.C != a.grid.C || b.grid.sb != a.grid.sb || b.grid.W >= a.grid.W || a.grid.W % b.grid.W) continue;
            if (sizes[order[x]] * 25 > sizes[order[0]] * 26) continue;
            const int t = order[0]; order[0] = order[x]; order[x] = t;
        }
        g_promise = g_best_cost = (double)sizes[order[0]] * 8 / (double)(WINDOWS * half);
        // Of short data, windows hold too few rows to tell how a picture goes on, and numbers begin anew in each. So plans that come close code all of it.
        // The cost stays that of the windows, since it is compared with others of windows.
        if (round == 1 && n <= TRIAL_WHOLE && trials[order[0]].path == PATH_GRID) {
            int near = 1;
            while (near < count && near < 4 && (trials[order[near]].path == PATH_GRID || trials[order[near]].path == PATH_NUM) && sizes[order[near]] * 100 <= sizes[order[0]] * TRIAL_CLOSE) near++;
            int64_t all[4];
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
            for (int q = 0; q < near; q++) {
                Buf b = {0};
                g_trial = 1;
                if (near > 1) encode_plan(in, n, trials[order[q]], &b);
                g_trial = 0;
                all[q] = b.n;
                free(b.p);
            }
            int won = 0;
            for (int q = 1; q < near; q++) if (all[q] < all[won]) won = q;
            const int t = order[0]; order[0] = order[won]; order[won] = t;
        }
        g_stage[4 + round] += now() - ts; ts = now();
    }
    int best = order[0];
    // Sound has much to learn in windows as short as that, so if it's to be numbers at all, then as it is
    if (g_sound.c && trials[best].path == PATH_NUM) {
        int is = -1; for (int i = 0; i < nt; i++) if (trials[i].path == PATH_NUM && trials[i].num.w == g_sound.w && trials[i].num.c == g_sound.c && (is < 0 || sizes[i] < sizes[is])) is = i;
        if (is >= 0 && (double)sizes[is] < 1.1 * (double)sizes[best]) best = is;
    }
    // In windows as short as that many channels look like none, since each has as much to learn. A longer piece tells
    if (!g_sound.c && n >= 1 << 18 && (trials[best].path == PATH_NUM || named.c)) {
        int which[2] = {best}, c = 1; int64_t takes[2];
        // the shape that sound.h names: if its rows are long, so that windows hold few, or if a picture or another shape was hardly better
        const int is_named = trials[best].path == PATH_NUM && trials[best].num.w == named.w && trials[best].num.c == named.c && trials[best].num.o == named.at;
        if (named.c && !is_named) for (int i = 0; i < nt; i++) if (trials[i].path == PATH_NUM && !trials[i].num.dec && trials[i].num.w == named.w && trials[i].num.c == named.c && trials[i].num.o == named.at) {
            const double ratio = sizes[i] == early[i] ? (double)early[i] / (double)soon : (double)sizes[i] / (double)sizes[best];       // (the first: it was left out)
            const int numbers = trials[best].path == PATH_NUM;       // then the estimate was lower for the shape that was named. Else it's only good within 10% for sound
            if ((numbers || named.cost < 1.12 * g_best_cost) && ratio < (named.w * named.c >= 12 ? 1.4 : numbers || trials[best].path == PATH_GRID ? 1.05 : 0)) which[c++] = i;
            break;
        }
        for (int part = n >= 3 << 20 ? 4 : 1; part && c > 1; part = part > 1 && (double)takes[0] < 1.3 * (double)takes[1] && (double)takes[1] < 1.3 * (double)takes[0]) {      // a quarter of it is enough where one is far better
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
            for (int k = 0; k < c; k++) takes[k] = piece_takes(in, n, trials[which[k]], part);
            best = which[takes[1] < takes[0]];
            if (SWITCH("FAST_DEBUG")) for (int k = 0; k < c; k++) fprintf(stderr, "on a longer piece, plan %d takes %lld%s\n", which[k], (long long)takes[k], which[k] == best ? "  <" : "");
        }
    }
    if (SWITCH("FAST_FORCE") && atoi(SWITCH("FAST_FORCE")) < nt) best = atoi(SWITCH("FAST_FORCE"));   // for experiments
    if (SWITCH("FAST_DEBUG")) {
        void describe(Plan p, char *s);
        for (int i = 0; i < nt; i++) {
            char d[128];
            describe(trials[i], d);
            fprintf(stderr, "  trial %-36s %8lld%s\n", d, (long long)sizes[i], i == best ? "  <" : "");
        }
        fprintf(stderr, "  periods:");
        for (int i = 0; i < np; i++) fprintf(stderr, " %d", periods[i]);
        fprintf(stderr, "\n");
    }
    if (trials[best].path == PATH_NUM && !trials[best].num.dec) {
        // two channels that are alike look like one there
        if (trials[best].num.c == 1 && trials[best].num.w > 1 && trials[best].num.w < 8 && so_pair(in + trials[best].num.o, n - trials[best].num.o, trials[best].num.w)) {
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "these are two channels\n");
            Plan way[3] = {trials[best], trials[best], trials[best]};
            way[0].num.c = way[2].num.c = 2; way[0].num.p = 2;           // mostly it is so. But some, with a voice that is the same in both, are better as one
            // Which of them comes first is found before they are tried. With right and the left after it as a pair, a sound after a short header was taken as one, and took 16% more
            way[0].num.o = way[2].num.o += so_first(in + way[0].num.o, n - way[0].num.o, way[0].num.w, 2) * way[0].num.w;
            const int ways = trials[best].num.p == 2 ? 2 : 3, part = n >= 3 << 20 ? 4 : 1;
            int64_t takes[3]; int least = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
            for (int k = 0; k < ways; k++) takes[k] = piece_takes(in, n, way[k], part);
            if (ways > 2 && takes[2] < takes[0]) least = 2;
            if ((double)takes[1] * 1000 < (double)takes[least] * (1000 - PAIR_AHEAD)) least = 1;
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "as two channels %lld, as one %lld, two with order %d %lld\n", (long long)takes[0], (long long)takes[1], trials[best].num.p, ways > 2 ? (long long)takes[2] : 0ll);
            trials[best] = way[least];
        }
        const int k = so_first(in + trials[best].num.o, n - trials[best].num.o, trials[best].num.w, trials[best].num.c);
        if (SWITCH("FAST_DEBUG") && k) fprintf(stderr, "rows begin %d samples later\n", k);
        trials[best].num.o += k * trials[best].num.w;
    }
    #define GRID_ROWS 1.35       // at most so many times the best: it was 1.43 and more for sound, and 1.22 for scans with a sign
    for (int i = 0; i < nt; i++) if (trials[i].path == PATH_GRID && trials[i].grid.C * trials[i].grid.sb % 2 == 0 && (double)early[i] <= GRID_ROWS * (double)soon) trials[best].rows = 1;
    return trials[best];
}

#ifndef SEG_LEAST
#define SEG_LEAST 16384
#endif
// The number of segments: one on one thread; else enough to fill the threads, none under SEG_LEAST samples.
static int segments(int64_t samples, int lanes) {
    if (g_threads <= 1) return 1;
    int s = (16 + lanes - 1) / lanes;
    int64_t most = samples / SEG_LEAST;
    if (s > most) s = (int)most;
    return s < 1 ? 1 : s;
}

static uint32_t check_sum(const uint8_t *p, int64_t n);
// Where a trial came to code all of the data, what it wrote, so that it needn't be coded again. It is known again by its place, its length and
// its checksum: other data may come to stand at the same place.
static __thread struct { const uint8_t *in; int64_t n, m; int by; uint32_t sum; Buf b; } g_kept;    // by: TEXT_TOKENS and so on, or -R for a table of numbers; m: the length with codes, or what tokens take
static void keep(const uint8_t *in, int64_t n, int64_t m, int by, Buf b) {
    free(g_kept.b.p);
    g_kept.in = in; g_kept.n = n; g_kept.m = m; g_kept.by = by; g_kept.b = b;
    g_kept.sum = b.p ? check_sum(in, n) : 0;
}
static void keep_none(void) { keep(NULL, 0, 0, 0, (Buf){0}); }
static int kept(const uint8_t *in, int64_t n, int by) { return g_kept.b.p && g_kept.in == in && g_kept.n == n && g_kept.by == by && g_kept.sum == check_sum(in, n); }
static void repeats_encode(const uint8_t *in, int64_t n, Buf *out);
static void encode_plan(const uint8_t *in, int64_t n, Plan pl, Buf *out) {
    put_u64(out, pl.path);
    if (pl.path == PATH_BYTES) { if (g_trial) bytes_measure(in, n, out); else repeats_encode(in, n, out); }
    else if (pl.path == PATH_STORE) put(out, in, n);
    else if (pl.path == PATH_BWT) bwt_encode(in, n, pl.mode, pl.L, pl.R, pl.F, out);
    else if (pl.path == PATH_TEXT) {
        if (kept(in, n, -pl.R)) { put(out, g_kept.b.p, g_kept.b.n); keep_none(); } else text_encode(in, n, pl.R, out);
    }
    else if (pl.path == PATH_CM) cm_encode(in, n, pl.L, out);
    else if (pl.path == PATH_NUM) {
        int64_t rows = (n - pl.num.o) / (pl.num.w * pl.num.c);
        pl.num.S = segments(rows, pl.num.c);
        num_encode(in, n, pl.num, out);
    } else {
        int64_t rows = (n - pl.grid.o) / ((int64_t)pl.grid.W * pl.grid.C * pl.grid.sb);
        pl.grid.S = segments(rows * pl.grid.W, 1);
        if (pl.grid.S > rows / 8) pl.grid.S = rows / 8 > 0 ? (int)(rows / 8) : 1;
        grid_encode(in, n, pl.grid, out);
    }
}

static double now(void);
double g_analysis_s = 0;
// What wins on short windows may not on long data: sorting sees all of it, and gets better with every doubling, while the predictor has learned most early.
// So long data is tried on two windows of a 96th of it, and on the quarters of the same windows. Two doublings of the same data show the step, and 6.6 more are left up to all of it.
// A step shrinks on the way, so 0.4 of it is taken for each. Over 74 blocks of 16 MB this loses 0.04% to the right choices.
// Before, the two lengths were taken from different places and the whole step was taken five times: where the data changed between them that went far off, and lost 7%.
typedef struct { const uint8_t *in; int64_t n; int list, text; const void *codes; } LongRun;
// What a thread knows of the data that it packs. A trial on another thread has to know the same, or chance decides what is chosen.
typedef struct { int prose, piece, rest, film, films, over; int64_t held, most, block, need; } Known;
static Known known_here(void);
static void know(Known k);
static int64_t long_takes(const LongRun *r, int way, const uint8_t *in, int64_t n);
static double long_share(const LongRun *r) {           // what way 0 takes of all, as a part of what way 1 does
    enum { PLACES = 2, RUNS = PLACES * 2 * 5 };
    const int64_t w = r->n / 96 / 4096 * 4096;
    int64_t size[RUNS], all[2] = {0}, cut[2] = {0};
    const Known here = known_here();
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int k = 0; k < RUNS; k++) {                   // the whole windows first
        const int before = g_trial, way = k & 1, place = k / 2 % PLACES, part = k / (2 * PLACES);
        know(here);
        const uint8_t *const x = r->in + (r->n - w) * (4 * place + 1) / 8 / 4096 * 4096;
        g_trial = r->list >= 0;
        size[k] = part ? long_takes(r, way, x + w / 4 * (part - 1), w / 4) : long_takes(r, way, x, w);
        g_trial = before;
    }
    know(here);                                        // what a trial takes counts for nothing
    for (int k = 0; k < RUNS; k++) (k < 2 * PLACES ? all : cut)[k & 1] += size[k];
    g_promise = (double)all[0] * 8 / (double)(PLACES * w);
    const double a = (double)cut[0] / (double)cut[1], b = (double)all[0] / (double)all[1], end = b + (b - a) / 2 * 6.6 * 0.4;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "long: %.3f on quarters of a 96th, %.3f on all of it, so %.3f in the end\n", a, b, end);
    return end;
}
// Is the predictor so much smaller that it pays for its time? The rival is sorting, or the plan pl for numbers, records or a picture.
static __thread int g_far;                             // 1 if mix_pays() found the predictor far behind
static int mix_pays(const uint8_t *in, int64_t n, const Plan *pl) {
    enum { WINDOW = MX_WINDOW, FIRST = WINDOW / 4 };
    const int picture = pl && pl->path == PATH_GRID;
    const int64_t stride = !pl || pl->path == PATH_BYTES ? 1 : pl->path == PATH_CM || pl->path == PATH_BWT ? pl->L : picture ? (int64_t)pl->grid.W * pl->grid.C * pl->grid.sb : (int64_t)pl->num.w * pl->num.c,
        o = !pl ? 0 : picture ? pl->grid.o : pl->path == PATH_NUM ? pl->num.o : 0;
    const int before = g_trial, text = !pl && (g_prose || looks_like_text(in, n));
    Plan rival = pl ? *pl : (Plan){PATH_BWT};
    if (rival.path == PATH_NUM) rival.num.o = 0;
    if (picture) rival.grid.o = 0;
    g_far = 0;
    if (stride > 1 << 13 && picture) {                     // a few rows at a time tell of long ones; the predictor of last bytes gains 3 to 5% more over all of them
        enum { ROWS = 8, PLACES = 4 };
        const int64_t rows = (n - o) / stride;
        if (rows < 4 * ROWS * PLACES) return READ_BYTES;
        const int list = mix_list(in, n);
        int64_t size[2] = {0};
        g_trial = 1;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int k = 0; k < 2 * PLACES; k++) {
            const int outer = g_trial;
            const uint8_t *const p = in + o + (rows - ROWS) * (2 * (k / 2) + 1) / (2 * PLACES) * stride;
            Buf b = {0};
            g_trial = 1;
            if (k & 1) mix_encode(p, ROWS * stride, list, &b); else encode_plan(p, ROWS * stride, rival, &b);
            g_trial = outer;
#pragma omp atomic
            size[k & 1] += b.n;
            free(b.p);
        }
        g_trial = before;
        g_promise = (double)size[0] * 8 / (double)(PLACES * ROWS * stride);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "mixing: by rows, last bytes take %.3f of the picture with list %d\n", (double)size[1] / (double)size[0], list);
        return size[1] * 100 < size[0] * 102 ? READ_LAST + list : READ_BYTES;
    }
    if (stride * 8 > FIRST) return READ_BYTES;
    Buf a = {0}, b = {0};
    int far = 0, list = text ? LN_TEXT : LN_TABLES;   // the likeliest one, for a first look
    int64_t other[2] = {0}, last[2] = {0};
    double small = 0;
    g_trial = 1;
    if (pl) {                                         // sound and the like are far off, and one small window tells
        encode_plan(in + o + (n / 2 - o) / stride * stride, FIRST / stride * stride, rival, &a);
        mix_encode(in + n / 2, FIRST / stride * stride, list, &b);
        far = b.n * 1000 > a.n * (LN_PAYS + 3 * LN_FAR);
        small = (double)a.n * 8 / (double)(FIRST / stride * stride);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "mixing: on one small window %.3f of the plan\n", (double)b.n / (double)a.n);
    } else if (!text) {                               // what isn't text took from 0.1 to 0.87 of sorting, on 90 files, and as much as sorting or less on 160 long blocks
        list = mix_list(in, n);
        if (list != LN_TEXT || n >= LN_MIXED) { g_trial = before; return READ_LAST + list; }
        // Text with pictures in it, or tables of texts: two windows said 0.84 to 0.94 where it was 0.76 to 0.9 of all, on 16 of 23. So both ways are tried on all of it.
        g_trial = before; g_promise = 0; g_unsure = 1;
        return READ_BYTES;
    }
    int limit = LN_PAYS, seen = 0, clear = 0;
    for (int k = 0; k < 2 && !far && !clear; k++) {
        const int64_t at = o + (n / 4 + k * (n / 2) - WINDOW / 2 - o) / stride * stride, m = WINDOW / stride * stride;   // the first often settles it
        a.n = b.n = 0;
        if (pl) encode_plan(in + at, m, rival, &a); else bwt_encode_raw(in + at, m, &a);
        mix_encode(in + at, m, list, &b);
        other[k] = a.n; last[k] = b.n;
        const int prose = !pl && (text || list == LN_TEXT);
        limit = prose ? LN_PROSE : picture ? LN_TABLE : LN_PAYS;
        far = (last[0] + last[1]) * 1000 > (other[0] + other[1]) * (limit + (prose ? LN_FAR / 3 : LN_FAR));
        seen++;
        if (pl && !k && !far) {                       // now the best list, with which the first window is coded again
            const int was = list;
            list = mix_list(in, n);
            if (list != was) { b.n = 0; mix_encode(in + at, m, list, &b); last[0] = b.n; }
        }
        clear = !prose && last[0] * 1000 < other[0] * (LN_PAYS - LN_CLEAR);   // prose gains less further on
    }
    g_trial = before;
    if (limit == LN_PROSE && (other[0] + other[1] - last[0] - last[1]) * 1000 < seen * WINDOW * LN_SAVES) limit = LN_DENSE;
    g_far = far;
    int pays = !far && (last[0] + last[1]) * 1000 < (other[0] + other[1]) * limit;
    g_promise = seen ? (double)(other[0] + other[1]) * 8 / (double)(seen * (WINDOW / stride * stride)) : small;       // where the small window has settled it, that's all that is known
    // On long data a 32nd of it tells more than two windows: those had once cost a sixth of the size of 42 MB, and of 31 MB a seventh.
    if (!pl && n >= LN_LONGDATA && pays) pays = long_share(&(LongRun){in, n, list, 0, NULL}) * limit > 1000;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "mixing: %s %lld, by last bytes %.3f of it with list %d, for %lld bytes\n", pl ? "the plan" : "sorting", (long long)(other[0] + other[1]), (double)(last[0] + last[1]) / (double)(other[0] + other[1] + 1), list, (long long)n);
    free(a.p); free(b.p);
    return pays ? READ_LAST + list : READ_BYTES;
}

// Does the predictor of last bytes, on all of the data, take less than the `size` bytes that another way took? Then b holds what it made, and pl is its plan.
// With `look`, it has to come near in a small window first. It has to win by LN_TABLE, as it takes longer to unpack.
#ifndef LN_LOOK
#define LN_LOOK 1500         // in 4 KB it may take so many thousandths of what the other way takes of all, which has learned more by then
#endif
#ifndef WORDS_ELSE
#define WORDS_ELSE 94        // codes for words have to leave so many hundredths where the data isn't text: its predictor loses its grip on the rest
#endif
#ifndef LN_FEWEST
#define LN_FEWEST 64            // bytes, for which it is tried at all
#endif
static int mix_beats(const uint8_t *in, int64_t n, int64_t size, int look, Buf *b, Plan *pl) {
    enum { FIRST = MX_WINDOW / 4 };
    const int64_t most = g_most;
    const int before = g_trial;
    b->n = 0;
    if (look && n > 1 << 16) {                            // short data is soon done
        g_trial = 1;
        mix_encode(in + (n - FIRST) / 2 / 4 * 4, FIRST, LN_TABLES, b);
        g_trial = before;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "against last bytes: %lld of %lld, and in a window %.3f of that\n", (long long)size, (long long)n, (double)b->n * (double)n / ((double)size * FIRST));
        if ((double)b->n * (double)n * 1000 > (double)size * FIRST * LN_LOOK) return 0;
        b->n = 0;
    }
    *pl = (Plan){PATH_BWT, .mode = READ_LAST + mix_list(in, n)};
    g_most = size * LN_TABLE / 1000;
    encode_plan(in, n, *pl, b);
    const int wins = b->n <= g_most;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "against last bytes: %lld, with list %d %lld\n", (long long)size, pl->mode - READ_LAST, (long long)b->n);
    g_most = most;
    return wins;
}

// Data that isn't the same all over can fool the few windows that the choice was made by. But whatever is coded, all of it takes less than the same number of windows would, since more
// is learned. So if windows by last bytes, from all over the data, take less than the plan has taken for all of it, the choice was wrong, and last bytes are tried on all of it.
// To code such windows takes time, so there have to be signs of it: all of the data took nearly as much, by the byte, as the windows that the choice was made by, or more.
#ifndef SU_PART
#define SU_PART 256                                       // each window is so many-th of the data
#endif
#ifndef SU_NOISE
#define SU_NOISE 7.5                                      // bits a byte: nothing helps there. With 6.5, recordings of an earthquake and of gravitational waves took 7% and 5% more
#endif
#define SU_NEAR 0.8
#ifndef SU_FROM
#define SU_FROM (1 << 16)            // shorter data was compared on all of it
#endif
// The windows can't know what is learned over all of the data, which counts for more the shorter it is: a table of 258 KB took 24% less by last bytes, where they had promised 0.5% more
#ifndef SU_HOPE
#define SU_HOPE 1.12
#endif
#ifndef SU_BRIEF
#define SU_BRIEF (1 << 20)
#endif
#ifndef SU_SHORT
#define SU_SHORT 1.0                 // up to 256 KB the windows are an eighth of the data and more, so the sign has to be clearer
#endif
// Where sorting or tokens were chosen for less than 512 KB, two windows have mostly said that last bytes take less, but not enough less for what they cost. These here then only rule out what is hopeless:
// they promised 8%, 10% and 14% more for two page descriptions and the text of a PDF, which took 15% to 20% less. For 18% more and beyond, nothing came of it. And all of these are full of
// digits, 10% to 41% of the bytes, of which sorting knows no arithmetic. For prose, with up to 4%, sorting stays the better choice, and even to ask took half as much time as all the rest
#ifndef SU_SMALL
#define SU_SMALL (1 << 19)
#define SU_SMALL_NEAR 0.5
#define SU_SMALL_HOPE 1.3
#define SU_DIGITS 8                  // of 100 bytes
#endif
enum { SU_WINDOWS = 8, SU_LEAST = 1 << 12 };
static int last_after_all(const uint8_t *in, int64_t n, int64_t size, double promise, int limit, int sorted, Buf *b, Plan *pl) {
    const double took = (double)size * 8 / (double)n;
    int64_t digits = 0;
    if (sorted && n < SU_SMALL) for (int64_t i = 0; i < n; i++) digits += (uint8_t)(in[i] - '0') < 10;
    const int small = digits * 100 >= n * SU_DIGITS;
    if (n < SU_FROM || took > SU_NOISE || took < (small ? SU_SMALL_NEAR : n < 1 << 18 ? SU_SHORT : SU_NEAR) * promise || promise <= 0 || SWITCH("NO_SURPRISE")) return 0;
    const int64_t w = (n / SU_PART > SU_LEAST ? n / SU_PART : SU_LEAST) / 4096 * 4096, most = g_most;
    const int list = mix_list(in, n), before = g_trial;
    const double enough = (double)size * limit / 1000 * (double)(w * SU_WINDOWS) / (double)n * (small ? SU_SMALL_HOPE : n < SU_BRIEF ? SU_HOPE : 1);       // from there on they don't promise less
    int64_t sum = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int i = 0; i < SU_WINDOWS; i++) {
        const int outer = g_trial, k = i * 3 % SU_WINDOWS;                   // the first few come from all over the data too
        int64_t so_far;
#pragma omp atomic read
        so_far = sum;
        if ((double)so_far > enough) continue;
        Buf a = {0};
        g_trial = 1;
        mix_encode(in + (n - w) * (2 * k + 1) / (2 * SU_WINDOWS) / 4096 * 4096, w, list, &a);
        g_trial = outer;
#pragma omp atomic
        sum += a.n;
        free(a.p);
    }
    g_trial = before;
    const double windows = (double)sum * (double)n / (double)(w * SU_WINDOWS);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "surprise: %lld of %lld bytes, and by windows of last bytes %.3f of that\n", (long long)size, (long long)n, windows / (double)size);
    if ((double)sum > enough) return 0;
    *pl = (Plan){PATH_BWT, .mode = READ_LAST + list};
    g_most = size * limit / 1000;
    encode_plan(in, n, *pl, b);
    const int wins = b->n <= g_most;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "surprise: %lld by last bytes, so %s\n", (long long)b->n, wins ? "these" : "no change");
    g_most = most;
    return wins;
}

// Is this a picture whose pixels are drawn and not taken, so that they are mostly the same as a neighbor? Then its list of contexts, with the length of a row and of a pixel, or else 0.
// Rows are as long as the distance at which the edges, where a byte isn't the same as the one before, stand below each other.
#ifndef PX_EDGES
#define PX_EDGES 50                                     // so many edges of 1000 have to go on in the next row
#endif
#ifndef PX_HOPE
#define PX_HOPE 1100                                    // in windows it may take so many thousandths of what a usual list takes in the same ones
#endif
#define PX_OTHER 950                                    // or so many where another kind of way won
#ifndef PX_EASY
#define PX_EASY 0.02                                    // and a little more where it takes less than so many bytes for each: to try it on all of the data takes no time there, and windows that nearly pack to nothing tell little
#endif
#ifndef PX_DOUBT
#define PX_DOUBT 975                                    // or so many where the rows are in doubt
#endif
#ifndef PX_CLEAR
#define PX_CLEAR 1000                                   // with so many, the usual list isn't even tried on all of the data. In 385 pictures that cost 1.1 KB of 9.6 MB
#ifndef PX_CERTAIN
#define PX_CERTAIN 955                                  // or so many where the rows are in doubt
#endif
#endif
#define PX_TABLE 200                                    // and so many where the rows are short
#ifndef PX_ALIKE
#define PX_ALIKE 0.7                                    // rows with so many of the most edges that go on are good ones
#endif
#ifndef PX_BEFORE
#define PX_BEFORE 850                                   // with so many of what the coder for soft pictures takes, that isn't tried on all of the data
#endif
#define PX_SURE 250                                     // with so many edges that go on, all windows are looked at
#ifndef PX_BEHIND
#define PX_BEHIND 1050                                     // and with more than so many in the first window, no others are looked at
#endif
enum { PX_PLACES = 16, PX_SPAN = 1024, PX_LEAST = 512, PX_ROWS = 4, PX_VOTED = 4, PX_NARROW = 100 };
static double picture_on(const uint8_t *in, int64_t n, int64_t T, int pixel) {      // how many of the edges go on where rows have T bytes
    const int64_t from = T + pixel, rest = n - from, span = rest < PX_SPAN * PX_PLACES ? rest / PX_PLACES : PX_SPAN;
    if (T < LN_NARROWEST || T > LN_WIDEST || T % pixel || n < PX_ROWS * T || span < 1) return 0;
    int64_t edges = 0, on = 0;
    for (int j = 0; j < PX_PLACES; j++) {
        const uint8_t *const p = in + from + (rest - span) * j / (PX_PLACES - 1), *const u = p - T;
        for (int64_t i = 0; i < span; i++) { const int edge = p[i] != p[i - pixel]; edges += edge; on += edge & (p[i] == u[i]) & (p[i - pixel] == u[i - pixel]); }
    }
    return (double)on / (double)(edges + 16);
}
// Rows by their edges: the same eight bytes around an edge come back a row later. Each of some edges votes for the distances to where they do, and the rarer they are, the more a vote counts.
static int rows_by_edges(const uint8_t *in, int64_t n, int pixel, int *rows, int most) {
    enum { EDGES = 64, REACH = LN_WIDEST, SEARCH = 4096, COMMON = 64 };
    if (n < 256) return 0;
    uint32_t *const votes = got(calloc(REACH + 1, sizeof *votes));
    uint8_t *const same = got(malloc(REACH + 8));
    for (int k = 0; k < EDGES; k++) {
        int64_t at = 4 + (n - 16) * k / EDGES;
        const int64_t end = least(at + SEARCH, n - 8);
        while (at < end && in[at] == in[at - pixel]) at++;
        const int reach = (int)least(REACH, n - 4 - at);
        if (at >= end || reach < LN_NARROWEST) continue;
        const uint8_t *const p = in + at - 4;
        const uint8_t a = p[0], b = p[3], c = p[4], d = p[7];
        for (int i = 0; i < reach; i++) same[i] = (p[i] == a) & (p[i + 3] == b) & (p[i + 4] == c) & (p[i + 7] == d);
        memset(same, 0, 1); memset(same + reach, 0, 8);
        int found = 0, where[COMMON];
        for (int i = 0; i < reach && found < COMMON; i += 8) {
            uint64_t v;
            memcpy(&v, same + i, 8);
            for (; v && found < COMMON; v &= v - 1) {
                const int by = i + (__builtin_ctzll(v) >> 3);
                if (by >= LN_NARROWEST && !memcmp(p, p + by, 8)) where[found++] = by;
            }
        }
        for (int i = 0; i < found && found < COMMON; i++) votes[where[i]] += 1024 / found;
    }
    int count = 0;
    for (; count < most; count++) {
        int best = 0;
        for (int i = LN_NARROWEST; i <= REACH; i++) if (votes[i] > votes[best] && i % pixel == 0) best = i;
        if (!best) break;
        rows[count] = best; votes[best] = 0;
    }
    free(votes); free(same);
    return count;
}
static int find_picture(const uint8_t *in, int64_t n, int *sure);
static int picture_list(const uint8_t *in, int64_t n, int *sure) {       // *sure: 1 where many edges go on
    uint64_t of = sum_of(in, n);
    if (g_known.n == n) for (int k = 0; k < g_known.np; k++) of = (of ^ (uint64_t)(g_known.p[k] + 1)) * 0x9E3779B97F4A7C15ull;     // these are taken from the caller then
    Noted *a = noted_before(of, n, g_known.n == n ? 101 : 100);
    if (a->got < 0) {
        int is = 0;
        const int got = find_picture(in, n, &is);
        a = noted_before(of, n, g_known.n == n ? 101 : 100);             // that asks for periods, so this may lie elsewhere now
        a->got = got; a->v[0] = is;
    }
    *sure = a->v[0];
    return a->got;
}
static int find_picture(const uint8_t *in, int64_t n, int *sure) {
    int rows[16 + PX_VOTED], count = 0, best = 0, pixel = 1;
    int64_t differ[5] = {0};                            // from the byte so far before: the least of it tells how long a pixel is
    for (int j = 0; j < PX_PLACES; j++) {
        const int64_t span = n - 4 < PX_SPAN * PX_PLACES ? (n - 4) / PX_PLACES : PX_SPAN;
        const uint8_t *const p = in + 4 + (n - 4 - span) * j / (PX_PLACES - 1);
        for (int z = 1; z <= 4; z++) for (int64_t i = 0; i < span; i++) differ[z] += p[i] != p[i - z];
    }
    for (int z = 2; z <= 4; z++) if (differ[z] * 100 < differ[pixel] * (pixel == 1 ? 80 : 98)) pixel = z;
    if (g_known.n == n) { count = g_known.np; memcpy(rows, g_known.p, sizeof g_known.p); } else count = byte_periods(in, n, rows, 8);
    count += rows_by_edges(in, n, pixel, rows + count, PX_VOTED);
    // Where shapes are round, their edges go to the left or right from row to row, and the row seems a pixel longer or shorter. It is in the middle of these.
    double most = 0, part[16 + PX_VOTED];
    for (int k = 0; k < count; k++) {
        double on[7], full = 0;
        const int T = rows[k];
        part[k] = 0;
        if (T % pixel || picture_on(in, n, T, pixel) * 2 < most) continue;
        for (int i = 0; i < 7; i++) on[i] = picture_on(in, n, T + (i - 3) * pixel, pixel);
        for (int i = 1; i < 6; i++) { const double all = on[i - 1] + 2 * on[i] + on[i + 1]; if (all > full) { full = all; rows[k] = T + (i - 3) * pixel; } }
        part[k] = full / 4;
        most = full / 4 > most ? full / 4 : most;
    }
    // Several rows are nearly as good as one, so the shortest of the good ones is the row.
    for (int k = 0; k < count; k++) if (part[k] > PX_ALIKE * most && (!best || rows[k] < best)) best = rows[k];
    *sure = 0;
    if (!best) return 0;
    for (int q = 8; q > 1; q--) if (best % q == 0 && best / q % pixel == 0) {
        const int T = best / q;
        if (picture_on(in, n, T - pixel, pixel) + 2 * picture_on(in, n, T, pixel) + picture_on(in, n, T + pixel, pixel) > 4 * PX_ALIKE * most) { best = T; break; }
    }
    most = picture_on(in, n, best, pixel);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "picture: rows of %d bytes, pixels of %d, %.3f of the edges go on, for %lld bytes\n", best, pixel, most, (long long)n);
    *sure = most * 1000 >= PX_SURE;
    if (best < PX_NARROW && most * 1000 < PX_TABLE) return 0;       // records and tables have so short rows, but pictures don't
    return most * 1000 < PX_EDGES ? 0 : LN_WIDE(pixel == 1 ? LN_PIXELS : LN_COLORS, best, pixel);
}
// What windows take by the neighbors, against a usual list in the same ones, since both begin anew there. 0 where the data is too short for that. *part: the bytes of the neighbors for each byte of the data.
static double picture_share(const uint8_t *in, int64_t n, int list, int usual, int sure, double *part) {
    enum { PLACES = 4, LEAST = 1 << 13, ROWS = 12 };
    const int64_t row = list >> 6, w = (LEAST > ROWS * row ? (LEAST + row - 1) / row : ROWS) * row;
    const int before = g_trial;
    if (n < 4 * PLACES * w) return 0;
    int64_t sum = 0, theirs = 0;
    int seen = 0;
    g_trial = 1;
    for (int from = 0; from < PLACES; from = seen) {     // the first one often settles it, but may be an empty part of a real picture
        const int to = from || sure ? PLACES : 1;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int k = 2 * from; k < 2 * to; k++) {
            const int outer = g_trial, place = (k >> 1) + PLACES / 2 & (PLACES - 1);
            Buf a = {0};
            g_trial = 1;
            mix_encode(in + (n / row - w / row) * (2 * place + 1) / (2 * PLACES) * row, w, k & 1 ? usual : list, &a);
            g_trial = outer;
#pragma omp atomic
            *(k & 1 ? &theirs : &sum) += a.n;
            free(a.p);
        }
        seen = to;
        if (sum * 1000 > theirs * PX_BEHIND) break;
    }
    g_trial = before;
    *part = (double)sum / (double)(seen * w);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "picture: %d windows take %.3f of the usual list %d\n", seen, (double)sum / (double)theirs, usual);
    return (double)sum / (double)theirs;
}
// What is known of the data at p, as of when its usual list was chosen: PX_NO, or that the neighbors may win. So nobody asks twice.
// The same windows with the list for pictures alone, each byte's share of what it would take. Once they are sure to have more than `most` in the end, the rest isn't looked at: photos and measurements
// go a way of their own, which that list seldom comes near.
static double picture_part(const uint8_t *in, int64_t n, int list, double most) {
    enum { PLACES = 4, LEAST = 1 << 13, ROWS = 12 };
    const int64_t row = list >> 6, w = (LEAST > ROWS * row ? (LEAST + row - 1) / row : ROWS) * row;
    if (n < 4 * PLACES * w) return 0;
    const int before = g_trial;
    int64_t sum = 0;
    g_trial = 1;
    for (int k = 0; k < PLACES && (double)sum <= most * (double)(PLACES * w); k++) {
        const int place = k + PLACES / 2 & (PLACES - 1);
        Buf a = {0};
        mix_encode(in + (n / row - w / row) * (2 * place + 1) / (2 * PLACES) * row, w, list, &a);
        sum += a.n;
        free(a.p);
    }
    g_trial = before;
    return (double)sum / (double)(PLACES * w);
}
static int picture_early(const uint8_t *in, int64_t n, int usual) {
    double part = 0;
    int sure = 0;
    const int list = n >= PX_LEAST ? picture_list(in, n, &sure) : 0;
    const double share = list ? picture_share(in, n, list, usual, sure, &part) : 1;
    g_picture.p = in; g_picture.n = n;
    g_picture.list = share * 1000 > (!sure ? PX_DOUBT : part < PX_EASY ? PX_HOPE * 5 / 4 : PX_HOPE) ? 0 : list;
    if (!share || share * 1000 > (sure ? PX_CLEAR : PX_CERTAIN)) return 0;
    g_picture.list = 0;                                   // it is taken at once
    return list;
}
// The same question before the coder for soft pictures packs all of it by the plan pl. It packs the same windows, whole rows of its own.
static int picture_before(const uint8_t *in, int64_t n, const Plan *pl) {
    enum { PLACES = 4, LEAST = 1 << 13, ROWS = 12 };
    int sure = 0;
    const int list = picture_list(in, n, &sure), before = g_trial;
    const int64_t o = pl->grid.o, stride = (int64_t)pl->grid.W * pl->grid.C * pl->grid.sb, most = LEAST > ROWS * (list >> 6) ? LEAST : ROWS * (list >> 6), w = (most + stride - 1) / stride * stride;
    if (!list || !sure || n - o < 4 * PLACES * w) return 0;
    Plan rival = *pl;
    rival.grid.o = 0;
    int64_t sum = 0, theirs = 0;
    g_trial = 1;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int k = 0; k < 2 * PLACES; k++) {
        const int outer = g_trial;
        const uint8_t *const p = in + o + ((n - o) / stride - w / stride) * (2 * (k >> 1) + 1) / (2 * PLACES) * stride;
        Buf a = {0};
        g_trial = 1;
        if (k & 1) encode_plan(p, w, rival, &a); else mix_encode(p, w, list, &a);
        g_trial = outer;
#pragma omp atomic
        *(k & 1 ? &theirs : &sum) += a.n;
        free(a.p);
    }
    g_trial = before;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "picture: before the grid, windows take %.3f of it, for %lld bytes\n", (double)sum / (double)theirs, (long long)n);
    return sum * 1000 < theirs * PX_BEFORE ? list : 0;
}
// Does that take less than the `size` bytes that the way *pl took? If so, *pl tells how. As mix_beats().
static int picture_beats(const uint8_t *in, int64_t n, int64_t size, Buf *b, Plan *pl) {
    int sure = 0;
    const int knows = g_picture.p == in && g_picture.n == n, list = knows ? g_picture.list : picture_list(in, n, &sure);
    const int64_t most = g_most;
    g_picture.p = NULL;
    if (!list) return 0;
    if (!knows) {
        const double took = (double)size / (double)n;
        double part = pl->path == PATH_BWT ? 0 : picture_part(in, n, list, 1.5 * took);
        if (part > 1.5 * took) return 0;
        if (pl->path == PATH_BWT || part > took) {
            const double share = picture_share(in, n, list, LN_EVEN, sure, &part);
            if (share * 1000 > (pl->path != PATH_BWT ? PX_OTHER : sure ? PX_HOPE : PX_DOUBT)) return 0;
        }
    }
    *pl = (Plan){PATH_BWT, .mode = READ_LAST + list};
    g_most = size - 1;
    encode_plan(in, n, *pl, b);
    const int wins = b->n <= g_most;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "picture: %lld by neighbors, %lld another way\n", (long long)b->n, (long long)size);
    g_most = most;
    return wins;
}

// The same for pictures of few colors, by questions about whole pixels.
static int64_t quick_size(const uint8_t *in, int64_t n);
static int asked_beats(const uint8_t *in, int64_t n, int64_t size, Buf *b, Plan *pl) {
    int most = 0, sure = 0, deep = 1;
    if (n < AK_FEWEST) return 0;
    for (int64_t i = 0, to; i < n && most < 1 << AK_DEEPEST; i = to) for (to = least(n, i + 4096); i < to; i++) most |= in[i];
    if (most >= 1 << AK_DEEPEST) return 0;
    while (most >> deep) deep++;
    const int list = picture_list(in, n, &sure), T = list >> 6;
    if (T < AK_LEAST || LN_KINDOF(list) != LN_PIXELS) return 0;
    Coder c;
    coder_init_enc(&c, n + 4096);
    ak_code(&c, (uint8_t *)in, n, T, deep);
    const int64_t took = coder_finish(&c);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "asked: %lld for rows of %d, %lld another way, %lld bytes\n", (long long)took, T, (long long)size, (long long)n);
    if (took + 8 < size) { put_u64(b, PATH_ASKED); put_u64(b, T); put_u64(b, deep); put_u64(b, took); put(b, c.out, took); *pl = (Plan){PATH_ASKED}; }
    free(c.out);
    return took + 8 < size;
}

#include "room.h"
#ifndef TIE_FROM
#define TIE_FROM 4096
#endif
static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth);
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth);
#ifndef LONGEST_BLOCK
#define LONGEST_BLOCK (1 << 26)                         // of what is packed at once. blocks.h cuts files into about half of that
#endif
enum { LONGEST_FILM = 1 << 29 };                        // but blocks of video are longer, since each has to begin with a frame that is coded alone
enum { LONGEST = 1 << 30 };                             // and of each thing that it holds. Places in the data have 32 bits, with a sign
enum { DEEPEST = 64 };                                  // the packer needs about a dozen
static __thread int g_large;                             // this block was made longer than others for a video
static __thread int g_film, g_films;                     // bit d: what is packed at depth d is what a video left, and was searched for another. How many videos hold this data
static __thread int g_deep;                              // how many paths hold the one that is restored now
// A block may take no more than it says, and neither may a frame that is packed like other data. So what restoring works with is counted too, and not only what paths hold
static __thread int g_over;                              // the packer has written something that takes more, which is packed another way then
static int works(int64_t work) { return g_held + work <= g_hold_most; }
static uint8_t *hold(int64_t n) {
    must(n >= 0 && n <= LONGEST + 32 && (g_held += n) <= g_hold_most);
    return got(calloc((size_t)n + 32, 1));               // zeros cost nothing where the system gives fresh pages
}

// Data that holds packed streams, opened: what lies between them, the texts of the deflated ones and
// the symbols of the LZW ones are coded apart, each as data of its own, with a note of how each
// packer's choices differ from the expected ones. Returns 0 if there are none.
#ifndef OPEN_CAP
#define OPEN_CAP (192ll << 20)
#endif
// What the paths within a block are restored into. A made-up file could ask for any number of these, each of them small enough, so there is a limit for all together: about 1.6 GB, for
// blocks of up to 32 MiB. The packer counts in the same way (holds), and a block's number of MiB covers what it found. Before the paths could go beyond the limit, the packer adds no more
// of them (layers_fit), so no file that it writes is refused. One path holds 6 times its data at the most, and OPEN_CAP. Numbers written as text are looked at where they are chosen.
#ifndef HOLD_ROOM
#define HOLD_ROOM (7 * OPEN_CAP)
#endif
static __thread int g_no_tokens, g_no_decimals, g_no_counters;
static __thread int g_pixels;                           // the depth of the picture that is packed: a large one is tried by its colors one level deeper than other data
// A block of video may be longer than the 48 MiB that others have at the most. It is in memory twice, packed and restored, so that much less is left for the rest.
static int64_t hold_limit(int64_t n) { return 8 * (n < 32 << 20 ? n : 32 << 20) + HOLD_ROOM - (n > LONGEST_BLOCK ? 2 * (n - LONGEST_BLOCK / 4 * 3) : 0); }
static int64_t open_cap(void) { return g_block > LONGEST_BLOCK ? OPEN_CAP / 3 : OPEN_CAP; }
static int layers_fit(int64_t n) { return g_held + (g_block > LONGEST_BLOCK ? 14 * n + 7 * open_cap() : 6 * n + OPEN_CAP) + 4096 <= g_hold_most; }
static void holds(int64_t more) {                        // until this call of compress_body() ends
    g_held += more;
    const int64_t all = NEED_LEAST + 2 * g_block + g_held;
    if (all > g_need) g_need = all;
}
static void working(int64_t work) {                      // for a while, beside what is held
    if (NEED_LEAST + 2 * g_block + g_held + work > g_need) g_need = NEED_LEAST + 2 * g_block + g_held + work;
    if (!works(work)) g_over = 1;
#ifdef HELD_LOG
    fprintf(stderr, "W %lld 0 0\n", (long long)(g_held + work));
#endif
}
static void compress_inner(const uint8_t *in, int64_t n, int64_t held, Buf *out, Plan *chosen, int depth) {    // held: by the path that this is in
    const int64_t was = g_held;
    holds(held);
    working(need_of(n));
    compress_body(in, n, out, chosen, depth);
    g_held = was;
}
// What zstd at its fastest makes of it, which sees repeats that lie far apart.
static int64_t quick_size(const uint8_t *in, int64_t n) {
    const size_t cap = ZSTD_compressBound((size_t)n);
    void *const z = got(malloc(cap));
    const size_t size = ZSTD_compress(z, cap, in, (size_t)n, 1);
    free(z);
    return ZSTD_isError(size) ? n : (int64_t)size;
}
// Do windows by last bytes, one percent less already though they learn from the start, promise less than `size` for all of it? This tells noise from what only looks like it.
static int noise_yields(const uint8_t *in, int64_t n, int64_t size) {
    enum { WINDOW = 1 << 14, PLACES = 4 };
    if (n <= 1 << 16) return 1;                            // that is soon tried
    int64_t often[256] = {0};
    for (int64_t i = 0; i < n; i++) often[in[i]]++;
    double bits = 0;                                       // a byte, if only that is known: in real noise nearly 8
    for (int i = 0; i < 256; i++) if (often[i]) bits += (double)often[i] * log2((double)n / (double)often[i]);
    bits /= (double)n;
    if (bits > 7.975) return 0;
    const int before = g_trial, list = mix_list(in, n);
    int64_t took = 0;
    Buf b = {0};
    g_trial = 1;
    for (int k = 0; k < PLACES; k++) { b.n = 0; mix_encode(in + (n - WINDOW) / PLACES * k + (n - WINDOW) / (2 * PLACES), WINDOW, list, &b); took += b.n; }
    g_trial = before;
    free(b.p);
    return (double)took / (PLACES * WINDOW) < 0.99 * (double)size / (double)n;
}
// What another path leaves over: the bytes in front of the rows of a table and behind them. As they are, sorted, or by the last bytes.
static void rest_encode(const uint8_t *in, int64_t n, Buf *out) {
    if (g_trial) { bytes_measure(in, n, out); return; }
    const int64_t from = out->n, most = g_most;
    encode_plan(in, n, (Plan){PATH_STORE}, out);
    if (n < LN_FEWEST) return;
    Buf b = {0};
    Plan p;
    g_most = INT64_MAX;
    if (n <= 1 << 16) {
        encode_plan(in, n, (Plan){PATH_BWT}, &b);
        if (b.n < out->n - from) { out->n = from; put(out, b.p, b.n); }
    }
    if (n <= 1 << 14) {                                    // mostly it's some hundred bytes, for which a race between the lists would cost more than all else
        p = (Plan){PATH_BWT, .mode = READ_LAST + LN_TABLES};
        b.n = 0;
        encode_plan(in, n, p, &b);
        if (b.n < out->n - from) { out->n = from; put(out, b.p, b.n); }
    } else if (noise_yields(in, n, out->n - from) && mix_beats(in, n, out->n - from, 0, &b, &p)) { out->n = from; put(out, b.p, b.n); }
    free(b.p);
    g_most = most;
}
#include "repeats.h"
#ifndef OPEN_PIECE
#define OPEN_PIECE (4ll << 20)             // the shortest piece that may end because of it: such a piece can take as long as a whole block
#endif
enum { OPEN_MOST = 16, OPEN_FLAT = 256, OPEN_ROOM = 1 << 26 };
// As much text is unpacked as this many times the input, and more from a small one, since drawings pack to almost nothing. But no more than OPEN_CAP in all: whoever restores the
// file has to hold it, and gets by with 2 GB of memory.
static inline int64_t open_most(int64_t n) { return OPEN_MOST * n >= OPEN_ROOM ? OPEN_MOST * n : OPEN_FLAT * n < OPEN_ROOM ? OPEN_FLAT * n : OPEN_ROOM; }
#define OPEN_WASTE(i) (32 * (i) + (16 << 20)) // how much may be unpacked for nothing up to byte i, or a stream of many blocks that
                                           // no habit fits is unpacked anew from each block. Real files stay under 8 i + 11 MB.
                                           // Beyond it, no stream is tried from its middle; far beyond it, none at all
#define OPEN_LZW 0                         // the habit that stands for LZW; the others are those of undeflate.h
static int open_mode(DfPredictor *m, Coder *c, int mode, int last) {
    if (df_flag(m, c, 11, mode == last)) return last;
    int node = 1;
    for (int b = 3; b >= 0; b--) node = node << 1 | code_p(c, mode >> b & 1, &m->flag[16 + node], 4);
    return node & 15;
}
#define LZ_ROOM(notes) (((notes) + 1) * (int64_t)sizeof(LzNote))       // it is given back after each stream. At most twice as many bytes as symbols, for which 6 times as many were claimed
static void open_lzw(DfPredictor *m, Coder *c, LzStream *s, int64_t left) {      // left: the symbols that there still are, for whoever restores
    s->n = (int64_t)df_num(m, c, 6, (uint64_t)s->n);
    must(!c->dec || (s->n >= 0 && s->n <= left));
    s->every = (int64_t)df_num(m, c, 7, (uint64_t)s->every);
    s->block = (int)(255 - (uint32_t)df_num(m, c, 7, (uint64_t)(255 - s->block)));
    s->spare = df_flag(m, c, 12, s->spare);
    if (!df_flag(m, c, 34, s->noted)) { s->noted = s->loose = 0; return; }
    s->noted = 1;
    s->loose = df_flag(m, c, 35, s->loose);
    const int high = df_flag(m, c, 36, s->habit >> 1);
    s->habit = high << 1 | df_flag(m, c, 37, s->habit & 1);
    s->notes = (int64_t)df_num(m, c, 8, (uint64_t)s->notes);
    if (c->dec) { must(s->notes >= 0 && s->notes <= lz_most_notes(s->n) && works(LZ_ROOM(s->notes))); s->note = got(malloc((size_t)LZ_ROOM(s->notes))); }
    for (int64_t i = 0; i < s->notes; i++) {
        LzNote *const t = &s->note[i];
        const uint64_t gap = df_num(m, c, 9, t->gap), what = df_num(m, c, 10, t->what), code = what == LZ_OTHER ? df_num(m, c, 8, t->code) : 0;
        if (c->dec) { must(gap <= UINT32_MAX && what <= 4096 && code <= 4095); *t = (LzNote){(uint32_t)gap, (uint16_t)what, (uint16_t)code}; }
    }
}
// Some streams come in pieces, with a few other bytes before each: PNG cuts them every 8 KB or so. A stream that breaks off, and has four bytes
// before it that come again later, may be one. What lies between two pieces is as long everywhere, and which length it has shows when all of it unpacks.
enum { CUT_MARK = 4, CUT_MOST = 1 << 21, CUT_SHORT = 256, CUT_GAP = 32, CUT_MEAN = 64 };   // the longest and the shortest piece, the most between them, and the least length on average
typedef struct { int64_t at, n; } CutPiece;
typedef struct { CutPiece *p; int n, cap, gap; Buf whole; } Cut;
static int64_t cut_next(const uint8_t *in, int64_t n, int64_t from, const uint8_t *mark) {   // where those four bytes come next, or -1
    const int64_t to = from + CUT_MOST < n ? from + CUT_MOST : n;
    for (int64_t i = from; i + CUT_MARK <= to; i++) {
        const uint8_t *const p = memchr(in + i, mark[0], (size_t)(to - CUT_MARK + 1 - i));
        if (!p) return -1;
        i = p - in;
        if (!memcmp(p, mark, CUT_MARK)) return i;
    }
    return -1;
}
static int cut_seen(const uint8_t *in, int64_t i, int64_t to) {
    for (int z = 0; z <= 2; z += 2) if (i - z >= CUT_MARK) {
        const int64_t at = cut_next(in, to, i + CUT_SHORT, in + i - z - CUT_MARK);
        if (at >= 0) return 1;
    }
    return 0;
}
static void cut_free(Cut *c) { free(c->p); free(c->whole.p); memset(c, 0, sizeof *c); }
// The stream at i, put together from its pieces, and unpacked. Returns 0 if there is none. *waste: what was unpacked in vain.
static int cut_join(const uint8_t *in, int64_t n, int64_t i, DfStream *s, int64_t most, Cut *c, int64_t *waste) {
    static const uint8_t before[2] = {2, 0}, between[] = {8, 4, 0, 12, 2, 6, 16};    // two bytes of zlib's own may come first
    for (int z = 0; z < 2; z++) {
        const int64_t m = i - before[z] - CUT_MARK;
        if (m < 0) continue;
        const uint8_t *const mark = in + m;
        if (mark[0] == mark[1] && mark[1] == mark[2] && mark[2] == mark[3]) continue;
        const int64_t first = cut_next(in, n, i + CUT_SHORT, mark);
        if (first < 0) continue;
        for (int g = 0; g < (int)sizeof between; g++) {
            int64_t at = i, next = first, enough = 1 << 18;
            int close = 0;                                // 1 where two marks are closer than what lies between pieces: the stream has to end before that
            c->n = 0; c->whole.n = 0; c->gap = between[g] + CUT_MARK;
            for (;;) {
                while (at >= 0 && c->whole.n < enough) {
                    int64_t end = next >= 0 ? next - between[g] : at + CUT_MOST < n ? at + CUT_MOST : n;
                    if (end < at) { close = 1; at = -1; break; }
                    if (c->n == c->cap) { c->cap = c->cap * 2 + 64; c->p = got(realloc(c->p, (size_t)c->cap * sizeof *c->p)); }
                    c->p[c->n++] = (CutPiece){at, end - at};
                    put(&c->whole, in + at, (size_t)(end - at));
                    at = next < 0 ? -1 : next + CUT_MARK;
                    if (at >= 0) next = cut_next(in, n, at, mark);
                }
                const int opened = df_unpack(c->whole.p, c->whole.n, s, most);
                const int all = c->p[c->n - 1].at + c->p[c->n - 1].n == n;       // a stream may stop before its end only where the data does
                if (opened && (s->whole || (at < 0 && !close && all))) {
                    int64_t left = (s->bits + 7) >> 3;            // now only the pieces that it is made of
                    int k = 0;
                    while (left > c->p[k].n) left -= c->p[k++].n;
                    c->p[k].n = left; c->n = k + 1;
                    int joins = k > 0;                            // each piece has to begin where the one before it and what lies between them end
                    for (int j = 1; j <= k; j++) joins &= c->p[j].at - c->gap == c->p[j - 1].at + c->p[j - 1].n;
                    if (joins && (int64_t)CUT_MEAN * c->n <= (s->bits + 7) >> 3) return 1;
                    break;
                }
                *waste += s->n + 1000 * (int64_t)s->nb;
                if (!opened || at < 0) break;
                enough *= 4;
            }
        }
    }
    return 0;
}

// Which streams came in pieces, which were pictures, and how each row of those was stored: notes of their own, so that files without either look as they did before.
typedef struct { uint16_t flag[5], num[4][64], way[FL_WAYS + 1][8]; } FlNotes;
static void fl_notes(FlNotes *m) { uint16_t *const p = (uint16_t *)m; for (size_t i = 0; i < sizeof *m / 2; i++) p[i] = 32768; }
static int64_t fl_num(FlNotes *m, Coder *c, int ctx, int64_t v) {      // below 2^32
    int k = c->dec ? 0 : ilog2u((uint64_t)v), node = 1;
    for (int b = 5; b >= 0; b--) node = node << 1 | code_p(c, k >> b & 1, &m->num[ctx][node], 4);
    k = node - 64;
    must(k <= 33);
    int64_t r = k > 0;
    for (int b = k - 2; b >= 0; b--) r = r << 1 | code(c, (int)(v >> b & 1), 2048);
    return r;
}
static int fl_way(FlNotes *m, Coder *c, int last, int way) {
    int node = 1;
    for (int b = 2; b >= 0; b--) node = node << 1 | code_p(c, way >> b & 1, &m->way[last][node], 4);
    return node & 7;
}
static void cut_notes(FlNotes *m, Coder *c, Cut *cut, int *how, int64_t most) {     // cut->n is 0 or 1 if the stream is whole; most: the bytes that it lies in
    const int runs = *how == DF_RUNS;                                  // which strategy its packer had
    *how = code_p(c, *how != DF_PLAIN, &m->flag[2], 4) ? DF_LONGER + code_p(c, runs, &m->flag[3], 4) : DF_PLAIN;
    if (!code_p(c, cut->n > 1, &m->flag[0], 4)) { cut->n = 0; return; }
    cut->gap = (int)fl_num(m, c, 0, cut->gap);
    const int64_t pieces = fl_num(m, c, 1, cut->n);
    must(pieces > 1 && pieces <= INT32_MAX / 32 && cut->gap >= CUT_MARK && cut->gap <= CUT_GAP && (pieces - 1) * cut->gap <= most);
    if (c->dec) must((g_held += pieces * (int64_t)sizeof *cut->p) <= g_hold_most);
    int64_t last = -1;
    for (int64_t k = 0; k < pieces; k++) {
        if (k == cut->cap) { cut->cap = cut->cap * 2 + 64; cut->p = got(realloc(cut->p, (size_t)cut->cap * sizeof *cut->p)); }
        if (!(k & 255)) must(!coder_over(c));
        if (code_p(c, !c->dec && cut->p[k].n == last, &m->flag[1], 4)) { must(last >= 0); cut->p[k].n = last; }
        else cut->p[k].n = fl_num(m, c, 2, cut->p[k].n);
        last = cut->p[k].n;
    }
    cut->n = (int)pieces;
}
// The pictures: those with rows of the same length are one, each below the last.
enum { FL_MOST = 64 };
typedef struct { int64_t w, took; int pix; Buf b; } FlPart;
typedef struct { int64_t from, to, n; } Place;               // where a run of what lies between the streams went
static void open_place(Buf *b, int64_t from, int64_t to, int64_t n) {
    must((g_held += (int64_t)sizeof(Place)) <= g_hold_most);
    put(b, &(Place){from, to, n}, sizeof(Place));
}
// A place in the data where a block of a stream begins, and the text before it, if that is known. blocks.h can tell, as it has the whole file: it follows the stream to there.
typedef struct { int64_t bit; int have, users; uint8_t text[1 << 15]; } MiPlace;           // bit -1: none; have -1: not known. Bits count from where the data begins
static __thread MiPlace *g_into;           // if asked for: where a stream goes on behind the end that compress_body() chose within it,
static __thread int64_t g_into_at;         // and which end that was
static __thread int g_may_end;             // for the next call of compress_body() only: it may take less than all of the data,
static __thread int64_t g_ends;            // and says here where that ends, if not at the end
static __thread int g_runs_on;             // whether a packed stream goes on behind the end
// The bytes of a packed text are like noise, unless the text repeats so much that it's far longer. Here and there numbers pass for a stream, and to take those out gains nothing and shifts all numbers behind them. But their
// bytes are no noise: some values come more often. Blocks of fixed codes and stored ones may be like the text, so they don't tell
static int open_is_numbers(const uint8_t *in, const DfStream *s) {
    const int64_t n = s->bits >> 3, m = n < 4096 ? n : 4096;
    if (s->n > 4 * n) return 0;
    for (int64_t k = 0; k < s->nb; k++) if (s->blk[k].type != 2) return 0;
    for (int64_t at = 0;; at += (n - m) / 2 + 1) {         // in three places: a part that repeats a lot isn't like noise either, nor is the block that middle.h puts in front
        int64_t often[256] = {0}, same = 0;                // pairs of bytes that are the same
        if (at > n - m) at = n - m;
        for (int64_t i = at; i < at + m; i++) same += often[in[i]]++;
        if (same * 256 <= m * (m - 1) + 2048) return 0;    // twice as many as in noise
        if (at == n - m) return 1;
    }
}
// What lies between the streams isn't packed any deeper than the data that held them. So within a stream it keeps its depth, and the ways that are tried there.
static int open_depth(int depth, int part) { return part || !depth ? depth + 1 : depth; }
enum { OPEN_REST = 8 };                                // bit d + 8 of g_rest: what is packed at depth d is what open_encode() left at the same depth, so it doesn't look again
static __thread int g_rest;                            // bit d: what is packed at depth d is what a search left. Without its codes it may look as if there were more, but none is taken from it
#include "side.h"
static int open_encode(const uint8_t *in, int64_t n, Buf *out, int depth, int may_end) {
    if (g_rest >> (OPEN_REST + depth) & 1) return 0;
    DfStream s = {0};
    LzStream z = {0};
    DfPred *P = NULL;
    DfPredictor *m = NULL, *kept = NULL;
    Coder c;
    Buf part[3] = {{0}}, coded = {0};      // the rest, the texts, the symbols
    int64_t done = 0, packed = 0;          // up to where the input is taken; the bytes in streams
    int64_t waste = 0, refused = 0;        // and the end of the streams that were of no use
    int found = 0, last = 6, habit = 6, deflated = 0;
    Cut cut = {0};
    FlPart pic[FL_MOST];
    int pics = 0, cuts = 0;
    int64_t pixels = 0, streams = 0, pieces = 0, joints = 0;     // of streams that come in more than one
    int64_t noted = -1;                                     // the most notes that one stream of LZW has
    const int64_t most = open_cap();
    int64_t *fixed = NULL, nfixed = 0;                      // the bytes between the streams that open_decode() needs early
    FdStream *stream = NULL;
    FlNotes fm;
    Coder fc = {0};
    fl_notes(&fm);
    for (int64_t i = 0; i + 20 < n; i++) {
        // blocks of fixed codes can't be told from other data by a look, so they are tried only near a stream
        const int near_one = deflated && i - done < 1024;
        if (!near_one && i < n - 80) { i = df_scan(in, i, n - 80); }
        const int a = in[i];
        int mode = -1;
        if (a >= 2 && a <= 8 && in[i + 1] && ((in[i + 2] | in[i + 3] << 8) & ((2 << a) - 1)) == 1 << a) {
            // a symbol size, a block's length and the code for a fresh start
            if (lz_unpack(in + i + 1, n - i - 1, a, &z, least(OPEN_MOST * n, most - part[1].n - pixels) - part[2].n)) { mode = OPEN_LZW; i++; }
        }
        if (mode < 0) {
            if (!df_likely(in, n, i, near_one)) continue;
            if (waste > OPEN_WASTE(i) && (i < refused || waste > 16 * OPEN_WASTE(i))) continue;
            const int64_t room = least(open_most(n), most - part[2].n) - part[1].n - pixels;
            int opened = df_unpack(in + i, n - i, &s, room) && s.n <= room;
            cut.n = 0;
            // Bytes from between two pieces often pass for codes, so a stream that seems whole is looked at too, if what stands before it comes again within it.
            if ((!opened && s.n >= 4096) || (opened && cut_seen(in, i, i + (s.bits >> 3)))) {
                const int joined = cut_join(in, n, i, &s, room, &cut, &waste);
                if (!joined) { cut.n = 0; df_unpack(in + i, n - i, &s, room); }
                opened = (opened || joined) && s.n <= room;
            }
            if (!opened && s.n > room && may_end && room < most / 4 * 3 && i >= OPEN_PIECE && n - i >= OPEN_PIECE) { n = g_ends = i; break; }
            // A stream whose text alone is too long is taken up to the end of a block in it. The next piece begins with the block after that (middle.h).
            if (!opened && s.n > room && may_end) {
                int k = s.nb - 1;                              // the first block that is left to the next piece
                while (k > 1 && n - i - (s.blk[k].bit >> 3) < OPEN_PIECE) k--;
                const int64_t len = k > 1 ? s.blk[k].bit >> 3 : 0;
                if (len >= OPEN_PIECE) {
                    n = g_ends = i + len;
                    if (g_into) {
                        const int64_t end = s.blk[k - 1].end;
                        g_into->bit = s.blk[k].bit & 7; g_into->have = (int)least(end, 1 << 15); g_into_at = n;
                        memcpy(g_into->text, s.text + end - g_into->have, (size_t)g_into->have);
                    }
                    i--;
                    continue;
                }
            }
            const int64_t to = i + (s.bits >> 3);
            if (to > refused) refused = to;                // unless it is used
            waste += s.n + 1000 * (int64_t)s.nb;
            if (!opened || s.bits < 8 * 48 || s.nt < 16) continue;
            if (!cut.n && open_is_numbers(in + i, &s)) continue;
        }
        if (!m) {
            P = got(calloc(1, sizeof *P)); m = got(malloc(sizeof *m)); kept = got(malloc(sizeof *m));
            df_predictor(m);
            coder_init_enc(&c, 2 * n + 65536);
            coder_init_enc(&fc, n + 65536);
        }
        if (mode < 0 && (mode = df_choose(P, &s, habit)) < 0) { waste += 200000; continue; }
        if (may_end) g_runs_on = mode != OPEN_LZW && !s.whole;             // the last one tells
        const Coder was = c;
        *kept = *m;
        df_num(m, &c, 4, (uint64_t)(i - done));
        open_mode(m, &c, mode, last);
        int64_t len;
        if (mode == OPEN_LZW) {
            open_lzw(m, &c, &z, 0);
            if (z.noted && z.notes > noted) noted = z.notes;
            len = z.len;
            put(&part[2], z.text, z.n);
        } else {
            df_num(m, &c, 5, (uint64_t)s.n);
            P->side = omp_in_parallel() ? 1 : g_threads;
            df_start(P, s.text, s.n, mode);
            const int coded = df_code_stream(m, &c, P, &s, cut.n ? cut.whole.p : in + i, cut.n ? cut.whole.n : n - i, NULL);
            P->side = 1;                                     // the trials for the next one stop early
            if (!coded) { coder_back(&c, &was); *m = *kept; continue; }
            len = cut.n ? cut.p[cut.n - 1].at + cut.p[cut.n - 1].n - i : (s.bits + 7) >> 3;
            int how = P->how;
            cut_notes(&fm, &fc, &cut, &how, n - i);
            cuts += cut.n > 0 || how;
            if (cut.n > 1) { pieces += cut.n; joints += cut.n - 1; }
            if (!(streams & (streams + 1))) stream = got(realloc(stream, (size_t)(2 * streams + 2) * sizeof *stream));
            stream[streams++] = (FdStream){fd_sum(s.text, s.n), (s.bits + 7) >> 3, s.n};
            int pix = 0, k = 0;
            const int64_t w = fl_find(s.text, s.n, s.whole, &pix), rows = w ? s.n / (w + 1) : 0;
            while (k < pics && (pic[k].w != w || pic[k].pix != pix)) k++;
            if (code_p(&fc, w && k < FL_MOST, &fm.flag[4], 4)) {
                fl_num(&fm, &fc, 3, k);
                if (k == pics) { pic[pics++] = (FlPart){.w = w, .pix = pix}; fl_num(&fm, &fc, 2, w); fl_num(&fm, &fc, 0, pix); }
                Buf *const b = &pic[k].b;
                if (b->n + w * rows > b->cap) { b->cap = b->n + w * rows + b->cap / 2; b->p = got(realloc(b->p, (size_t)b->cap)); }
                uint8_t *const none = got(calloc(1, (size_t)w));
                int way = FL_WAYS;
                for (int64_t y = 0; y < rows; y++) {
                    const uint8_t *const row = s.text + y * (w + 1);
                    way = fl_way(&fm, &fc, way, row[0]);
                    fl_undo(row + 1, b->p + b->n, y ? b->p + b->n - w : none, w, pix, way);
                    b->n += w;
                }
                free(none);
                pixels += w * rows;
                put(&part[1], s.text + rows * (w + 1), (size_t)(s.n - rows * (w + 1)));
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  picture: %lld rows of %lld, pixels of %d\n", (long long)rows, (long long)w, pix);
            } else put(&part[1], s.text, s.n);
            deflated++; habit = mode; refused = 0; waste -= s.n + 1000 * (int64_t)s.nb;
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  stream at %lld: %lld bytes, text %lld, habit %d, notes %lld\n", (long long)i, (long long)len, (long long)(mode ? s.n : z.n), mode, (long long)(c.o - was.o));
        put(&part[0], in + done, i - done);
        if (mode == OPEN_LZW) {                             // how wide its symbols are, which open_decode() reads before it closes the holes. If that is also the last byte of a checksum, this has to stay
            if (!(nfixed & (nfixed + 1))) fixed = got(realloc(fixed, (size_t)(2 * nfixed + 2) * sizeof *fixed));
            fixed[nfixed++] = part[0].n - 1;
        }
        for (int k = 1; k < cut.n && mode != OPEN_LZW; k++) put(&part[0], in + cut.p[k].at - cut.gap, (size_t)cut.gap);
        done = i + len; packed += len;
        i = done - 1;
        found++; last = mode;
    }
    int ok = 0;
    if (found) {
        int64_t cn = coder_finish(&c);
        put(&part[0], in + done, n - done);
        const int64_t fn = coder_finish(&fc);
        if (cn < packed / 2) {
            ok = 1;
            // Numbers between the streams that follow from them.
            FdRule rule[FD_RULES];
            const int64_t rest = part[0].n;
            Coder gc = {0};
            int rules = 0;
            int64_t gn = 0;
            if (streams >= FD_FEWEST) {
                FdIndex x;
                fd_index(&x, stream, streams);
                rules = fd_find(part[0].p, rest, stream, streams, &x, rule);
                if (rules) {
                    FdNotes gm;
                    for (size_t i = 0; i < sizeof gm / 2; i++) ((uint16_t *)&gm)[i] = 32768;
                    coder_init_enc(&gc, rest + 65536);
                    uint8_t *const less = got(malloc((size_t)rest + 32));
                    const int64_t left = fd_walk(&gm, &gc, part[0].p, rest, less, rest, stream, streams, &x, rule, rules, fixed, nfixed, NULL, NULL);
                    gn = coder_finish(&gc);
                    if (rest - left < gn + FD_WORTH) { rules = 0; free(less); }
                    else { free(part[0].p); part[0] = (Buf){.p = less, .n = left, .cap = rest + 32}; }
                }
                free(x.slot);
            }
            const int more = cuts || pics || rules;
            put_u64(out, more ? PATH_PIECES : PATH_OPEN);
            put_u64(out, found);
            put_u64(out, cn);
            put(out, c.out, cn);
            if (more) {
                put_u64(out, fn); put(out, fc.out, fn); put_u64(out, pics); put_u64(out, rules);
                if (rules) {
                    put_u64(out, rest);
                    for (int k = 0; k < rules; k++) { put(out, rule[k].mark, 4); put_u64(out, rule[k].at); put_u64(out, rule[k].n); put(out, rule[k].kind, rule[k].n); }
                    put_u64(out, gn); put(out, gc.out, gn);
                    if (SWITCH("FAST_DEBUG")) for (int k = 0; k < rules; k++) fprintf(stderr, "  numbers: %d of them, %d after %02x%02x%02x%02x, notes %lld, %lld -> %lld\n", rule[k].n, rule[k].at, rule[k].mark[0], rule[k].mark[1], rule[k].mark[2], rule[k].mark[3], (long long)gn, (long long)rest, (long long)part[0].n);
                }
            }
            free(gc.out);
            for (int k = 0; k < 4 && SWITCH("FAST_DUMP") && !more; k++) {    // for engine/restore, which does the same in Rattle
                char nm[512];
                snprintf(nm, sizeof nm, k < 3 ? "%s%d.%d" : "%s%d.notes", SWITCH("FAST_DUMP"), depth, k);
                FILE *f = fopen(nm, "wb");
                if (k < 3) fwrite(part[k].p, 1, part[k].n, f); else fwrite(c.out, 1, cn, f);
                fclose(f);
                if (k == 3) printf("opened %d %lld %d\n", depth, (long long)n, found);
            }
            int64_t texts = 0, longest = 0;
            for (int k = 0; k < 3 + pics; k++) { const int64_t l = k < 3 ? part[k].n : pic[k - 3].b.n; texts += l; longest = l > longest ? l : longest; }
            g_texts += texts;
            need(need_of(longest));
            const int64_t held = texts + rest + 6 * (rest - part[0].n)        // with the bytes that have holes, and 24 bytes for each hole of 4 or more
                + pieces * (int64_t)sizeof(CutPiece) + (rules ? streams * (int64_t)sizeof *stream + (found + joints + 1) * (int64_t)sizeof(Place) : 0);     // as open_decode() counts them
            g_held += held; working(LZ_ROOM(noted)); g_held -= held;
            const int64_t room = texts + 10 * longest - 10 * n;
            if (room > 0) room_more(room);
            SdJob job[3 + FL_MOST];
            int jobs = 0;
            const SdState now = sd_state();
            for (int k = 0; k < 3; k++) if (part[k].n) {
                SdJob *const j = &job[jobs++];
                *j = (SdJob){.in = part[k].p, .n = part[k].n, .held = held, .depth = open_depth(depth, k), .with = now};
                if (j->depth == depth) j->with.rest |= 1 << (OPEN_REST + depth);
            }
            for (int k = 0; k < pics; k++) {
                SdJob *const j = &job[jobs++];
                *j = (SdJob){.in = pic[k].b.p, .n = pic[k].b.n, .held = held, .depth = depth + 1, .with = now};
                j->with.no_tokens = j->with.no_decimals = 1;      // they are no text
                j->with.pixels = depth + 1;
            }
            sd_pack(job, jobs);
            for (int k = 0, i = 0; k < 3 + pics; k++) {
                const int64_t is = k < 3 ? part[k].n : pic[k - 3].b.n;
                put_u64(out, is);
                if (!is) continue;
                const Buf *const b = &job[i++].out;
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  opened: notes %lld; %s %d: %lld -> %lld by path %d\n", (long long)cn, k < 3 ? "part" : "pictures", k < 3 ? k : (int)pic[k - 3].w, (long long)is, (long long)b->n, b->p[0]);
                put_u64(out, b->n);
                put(out, b->p, b->n);
                free(b->p);
            }
            if (room > 0) room_more(-room);
            g_texts -= texts;
        }
    }
    if (m) { df_done(P); free(m); free(kept); free(c.out); free(fc.out); }
    for (int k = 0; k < pics; k++) free(pic[k].b.p);
    cut_free(&cut); free(stream); free(fixed);
    df_free(&s);
    lz_free(&z); free(coded.p);
    for (int k = 0; k < 3; k++) free(part[k].p);
    return ok;
}
static void open_decode(Rd *r, uint8_t *out, int64_t n, int depth, int more) {
    const int64_t found = (int64_t)get_u64(r), cn = (int64_t)get_u64(r);
    const uint8_t *notes = get_bytes(r, cn);
    FlNotes fm;
    Coder fc = {0};
    FlPart pic[FL_MOST] = {{0}};
    int pics = 0;
    Cut cut = {0};
    Buf text = {0};
    FdRule rule[FD_RULES] = {{{0}}};
    int rules = 0;
    int64_t rest = 0, gn = 0, streams = 0, holes = 0;
    const uint8_t *numbers = NULL;
    FdStream *stream = NULL;
    FdHole *hole = NULL;
    Buf place = {0};                                        // where each run of the rest went
    fl_notes(&fm);
    if (more) {
        const int64_t fn = (int64_t)get_u64(r);
        coder_init_dec(&fc, get_bytes(r, fn), fn);
        pics = (int)get_in(r, 0, FL_MOST);
        rules = (int)get_in(r, 0, FD_RULES);
        if (rules) {
            rest = get_in(r, 0, n);
            for (int k = 0; k < rules; k++) {
                memcpy(rule[k].mark, get_bytes(r, 4), 4);
                rule[k].at = (int)get_in(r, 4, FD_FAR); rule[k].n = (int)get_in(r, 1, FD_LONGEST);
                memcpy(rule[k].kind, get_bytes(r, rule[k].n), (size_t)rule[k].n);
                for (int f = 0; f < rule[k].n; f++) must(rule[k].kind[f] >= FD_SUM && rule[k].kind[f] <= FD_TEXT);
            }
            gn = (int64_t)get_u64(r);
            numbers = get_bytes(r, gn);
        }
    }
    uint8_t *part[3];
    int64_t at = 0, took[3] = {0}, lens[3], texts = 0;     // the packer opens no more than open_cap()
    for (int k = 0; k < 3; k++) {
        const int64_t len = lens[k] = get_in(r, 0, k ? open_cap() : n);   // not open_most(n): a piece may have ended early, and n is less than what the packer went by
        must(!k || (texts += len) <= open_cap());
        part[k] = hold(len);
        if (!len) continue;
        const int64_t size = (int64_t)get_u64(r);
        Rd q = {get_bytes(r, size), size, 0};
        decompress_body(&q, part[k], len, open_depth(depth, k));
    }
    if (rules) {                                            // the numbers that follow from the streams are filled in at the end
        FdNotes gm;
        for (size_t i = 0; i < sizeof gm / 2; i++) ((uint16_t *)&gm)[i] = 32768;
        Coder gc = {0};
        coder_init_dec(&gc, numbers, gn);
        uint8_t *const all = hold(rest);
        fd_walk(&gm, &gc, part[0], lens[0], all, rest, NULL, INT32_MAX, NULL, rule, rules, NULL, 0, &hole, &holes);
        free(part[0]);
        part[0] = all; lens[0] = rest;
    }
    for (int k = 0; k < pics; k++) {
        const int64_t len = get_in(r, 1, open_cap()), size = (int64_t)get_u64(r);
        must((texts += len) <= open_cap());
        pic[k].b.p = hold(len); pic[k].b.n = len;
        Rd q = {get_bytes(r, size), size, 0};
        decompress_body(&q, pic[k].b.p, len, depth + 1);
    }
    DfPred *P = got(calloc(1, sizeof *P));
    P->side = omp_in_parallel() ? 1 : g_threads;
    DfPredictor *m = got(malloc(sizeof *m));
    DfStream s = {0};
    Coder c;
    df_predictor(m);
    coder_init_dec(&c, notes, cn);
    int last = 6;
    for (int64_t f = 0; f < found; f++) {
        const int64_t gap = (int64_t)df_num(m, &c, 4, 0);
        must(!coder_over(&c) && gap >= 0 && gap <= lens[0] - took[0] && gap <= n - at);
        memcpy(out + at, part[0] + took[0], gap);
        if (rules) open_place(&place, took[0], at, gap);
        at += gap; took[0] += gap;
        last = open_mode(m, &c, 0, last);
        if (last == OPEN_LZW) {
            LzStream z = {0};
            open_lzw(m, &c, &z, lens[2] - took[2]);
            must(at > 0 && out[at - 1] >= 2 && out[at - 1] <= 8 && z.block >= 1 && z.block + z.loose <= 255);
            z.text = part[2] + took[2];
            const int64_t len = lz_pack(&z, out[at - 1], out + at, n - at);
            free(z.note);
            must(len >= 16);                          // open_encode() takes none that are shorter
            at += len;
            took[2] += z.n;
        } else {
            const int64_t tn = (int64_t)df_num(m, &c, 5, 0);
            must(tn >= 0 && last < DF_MODES);
            cut.n = 0;
            const uint8_t *t = part[1] + took[1];
            int64_t taken = tn;                             // of the texts
            if (more) {
                cut_notes(&fm, &fc, &cut, &P->how, n - at);
                if (code_p(&fc, 0, &fm.flag[4], 4)) {      // a picture: its rows as they were stored
                    const int64_t k = fl_num(&fm, &fc, 3, 0);
                    must(k < pics);
                    if (!pic[k].w) { pic[k].w = fl_num(&fm, &fc, 2, 0); pic[k].pix = (int)fl_num(&fm, &fc, 0, 0); }
                    const int64_t w = pic[k].w, rows = tn / (w + 1);
                    must(w > 0 && rows >= FL_ROWS && pic[k].pix > 0 && pic[k].pix <= 8 && w * rows <= pic[k].b.n - pic[k].took);
                    taken = tn - rows * (w + 1);
                    must(taken <= lens[1] - took[1]);
                    text.n = 0;
                    if (tn + 32 > text.cap) { free(text.p); text.cap = tn + tn / 2 + 32; text.p = got(malloc((size_t)text.cap)); }
                    uint8_t *const none = got(calloc(1, (size_t)w));
                    int way = FL_WAYS;
                    for (int64_t y = 0; y < rows; y++) {
                        const uint8_t *const row = pic[k].b.p + pic[k].took;
                        way = fl_way(&fm, &fc, way, 0);
                        must(way < FL_WAYS);
                        text.p[y * (w + 1)] = (uint8_t)way;
                        fl_redo(row, text.p + y * (w + 1) + 1, y ? row - w : none, w, pic[k].pix, way);
                        pic[k].took += w;
                    }
                    free(none);
                    memcpy(text.p + rows * (w + 1), t, (size_t)taken);
                    t = text.p;
                }
                must(!coder_over(&fc));
            }
            must(taken <= lens[1] - took[1]);
            df_start(P, t, tn, last);
            if (rules) {
                must((g_held += (int64_t)sizeof *stream) <= g_hold_most);
                if (!(streams & (streams + 1))) stream = got(realloc(stream, (size_t)(2 * streams + 2) * sizeof *stream));
                stream[streams++] = (FdStream){fd_sum(t, tn), 0, tn};
            }
            if (cut.n) {
                int64_t all = 0;
                for (int k = 0; k < cut.n; k++) { must(cut.p[k].n <= n - at - all); all += cut.p[k].n; }
                cut.whole.n = 0;
                if (all + 8 > cut.whole.cap) { free(cut.whole.p); cut.whole.cap = all + all / 2 + 8; cut.whole.p = got(malloc((size_t)cut.whole.cap)); }
                DfBits w = {cut.whole.p, 0, 0, 0, all + 8};
                must(df_code_stream(m, &c, P, &s, NULL, 0, &w) && w.o == all && all >= 48);
                if (rules) stream[streams - 1].packed = all;
                const uint8_t *from = cut.whole.p;
                for (int k = 0; k < cut.n; k++) {
                    if (k) {
                        must(cut.gap <= lens[0] - took[0] && cut.gap <= n - at);
                        memcpy(out + at, part[0] + took[0], (size_t)cut.gap);
                        if (rules) open_place(&place, took[0], at, cut.gap);
                        took[0] += cut.gap; at += cut.gap;
                    }
                    must(cut.p[k].n <= n - at);
                    memcpy(out + at, from, (size_t)cut.p[k].n);
                    from += cut.p[k].n; at += cut.p[k].n;
                }
                took[1] += taken;
                continue;
            }
            DfBits w = {out + at, 0, 0, 0, n - at};
            must(df_code_stream(m, &c, P, &s, NULL, 0, &w) && w.o >= 48);
            if (rules) stream[streams - 1].packed = w.o;
            took[1] += taken; at += w.o;
        }
    }
    must(!coder_over(&c) && n - at == lens[0] - took[0]);
    memcpy(out + at, part[0] + took[0], n - at);
    if (rules) open_place(&place, took[0], at, n - at);
    const Place *here = (const Place *)place.p;
    for (int64_t h = 0; h < holes; h++) {
        const FdRule *const u = &rule[hole[h].rule];
        must(hole[h].stream < streams);
        for (int b = 0; b < 4 * u->n; b++) {
            const int64_t q = hole[h].at + b;
            while (q >= here->from + here->n) here++;       // the last one goes to the end of the rest
            out[here->to + (q - here->from)] = (uint8_t)(fd_is(&stream[hole[h].stream], u->kind[b / 4]) >> (8 * (b % 4)));
        }
    }
    free(place.p); free(stream); free(hole);
    df_done(P); free(m); df_free(&s);
    for (int k = 0; k < 3; k++) free(part[k]);
    for (int k = 0; k < pics; k++) free(pic[k].b.p);
    cut_free(&cut); free(text.p);
}

// Data that holds blocks of bzip2 (unbzip.h), opened: what lies between them, their texts, and the tables of those whose packer chose others. Blocks that follow each other are a run. It begins and ends at any bit; what
// other bits its first and last byte have is kept with the rest. All of it is found again from the notes, and then the blocks are packed side by side.
typedef struct { int64_t from, n, kept; int longest, tie, run; } BzPiece;                 // the text of a block, and where its tables are kept
typedef struct { int64_t gap; uint32_t sum; int shift, last, over; } BzRun;               // sum: the one of the stream before its first block. last: the stream ends behind it. over: bits of its last byte, if not
typedef struct { uint8_t *p; int64_t bits, n; uint32_t sum; BzBlock k; int ok; } BzMade;
static uint32_t bz_turn(uint32_t c) { return c << 1 | c >> 31; }
static int bz_fresh(const uint8_t *before, int64_t n, int shift) { return !shift && n >= 4 && !memcmp(before + n - 4, "BZh", 3) && before[n - 1] >= '1' && before[n - 1] <= '9' ? before[n - 1] - '0' : 0; }
#define BZ_PAYS 20000                                     // at most as many bytes of text for each byte that a block takes: 200 bytes may hold 180 MB, all of which would be packed to save 200. Logs of one line reach 5,400
static int bz_encode(const uint8_t *in, int64_t n, Buf *out, int depth, int may_end) {
    int64_t at = bz_find(in, n, 0);
    if (at < 0) return 0;
    pthread_once(&bz_once, bz_tables);
    Buf part[3] = {{0}}, coded = {0}, list = {0}, tables = {0};          // the rest, the texts, the tables; and what is known of each block
    const int64_t room = least(open_most(n), open_cap()), whole = n;
    const int threads = g_threads > 1 ? g_threads : 1, batch = threads > 1 ? 2 * threads : 1;
    BzMade *const made = got(calloc((size_t)batch, sizeof *made));
    int64_t *const mark = got(malloc((size_t)batch * sizeof *mark));
    int full = 0, few = 0;
    while (at >= 0 && !full) {
        int k = 0;
        for (; k < batch && at >= 0; k++) { mark[k] = at; at = bz_find(in, n, at + 48); }
        #pragma omp parallel num_threads(threads < k ? threads : k)
        {
            BzWork *const w = bz_work();
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < k; i++) {
                BzMade *const m = &made[i];
                m->ok = w && bz_open(w, in, n, mark[i], &m->k) && m->k.n - (1 << 20) <= BZ_PAYS * ((m->k.end - mark[i]) >> 3);
                if (!w) {
                    #pragma omp atomic write
                    few = 1;
                }
                if (m->ok) { m->n = w->nrun; m->p = malloc((size_t)w->nrun); if (m->p) memcpy(m->p, w->run, (size_t)w->nrun); else m->ok = 0; }
            }
            bz_free(w);
        }
        for (int i = 0; i < k; i++) {
            BzMade *const m = &made[i];
            const int64_t *const was = list.n ? (const int64_t *)(list.p + list.n - (int64_t)(sizeof(int64_t) + sizeof(BzBlock))) : NULL;
            const int64_t end = was ? ((const BzBlock *)(was + 1))->end : 0;
            full |= m->ok && part[1].n + m->k.n > room;
            if (m->ok && !full && (mark[i] == end || mark[i] >> 3 >= (end + 7) >> 3)) {
                if (part[1].n + m->k.n + 1 > part[1].cap) { part[1].cap = part[1].n + m->k.n + part[1].cap / 2 + 1; part[1].p = got(realloc(part[1].p, (size_t)part[1].cap)); }
                bz_lengthen(m->p, (int)m->n, part[1].p + part[1].n, NULL);
                part[1].n += m->k.n;
                put(&list, &mark[i], sizeof *mark); put(&list, &m->k, sizeof m->k);
            }
            free(m->p); m->p = NULL;
        }
    }
    free(made); free(mark);
    if (few && !list.n) got(NULL);
    const int64_t blocks = list.n / (int64_t)(sizeof(int64_t) + sizeof(BzBlock));
    int64_t *const bit = got(malloc((size_t)(blocks + 1) * sizeof *bit));
    BzBlock *const b = got(malloc((size_t)(blocks + 1) * sizeof *b));
    for (int64_t k = 0; k < blocks; k++) { const uint8_t *const p = list.p + k * (int64_t)(sizeof *bit + sizeof *b); memcpy(&bit[k], p, sizeof *bit); memcpy(&b[k], p + sizeof *bit, sizeof *b); }
    free(list.p);
    if (full && may_end && blocks && b[blocks - 1].end >> 3 >= OPEN_PIECE && n - (b[blocks - 1].end >> 3) >= OPEN_PIECE) n = g_ends = b[blocks - 1].end >> 3;       // the next piece goes on with the next block
    int64_t found = 0, cn = 0;
    if (blocks) {
        FlNotes m;
        Coder c;
        fl_notes(&m);
        coder_init_enc(&c, 64 * blocks + 65536);
        uint8_t *const run = got(malloc(BZ_MOST + 64));
        int64_t done = 0, text = 0;
        for (int64_t k = 0, e; k < blocks; k = e, found++) {
            int64_t left = 0;
            for (e = k; e < blocks && (e == k || bit[e] == b[e - 1].end); e++) left += b[e].n;
            const int64_t from = bit[k] >> 3;
            const int shift = (int)(bit[k] & 7);
            put(&part[0], in + done, from - done);
            if (shift) put(&part[0], &(uint8_t){(uint8_t)(in[from] & ~(0xff >> shift))}, 1);
            fl_num(&m, &c, 0, from - done);
            fl_num(&m, &c, 3, shift);
            const int fresh = bz_fresh(in + done, from - done, shift);
            int level = fresh, nr;
            if (!level) {                                                // the least that the first block fits into, if another one follows
                bz_shorten(part[1].p + text, b[k].n, BZ_MOST, run, &nr);
                level = e > k + 1 ? (nr + 19) / 100000 : 9;
                level = level < 1 ? 1 : level > 9 ? 9 : level;
                fl_num(&m, &c, 3, level);
            }
            fl_num(&m, &c, 1, left);
            uint32_t sum = 0;
            for (int64_t j = k; j < e; j++) {
                const int64_t rule = bz_shorten(part[1].p + text, left, 100000 * level - 19, run, &nr);
                if (!code_p(&c, rule == b[j].n, &m.flag[0], 4)) fl_num(&m, &c, 2, b[j].n);
                if (!code_p(&c, b[j].longest == 17, &m.flag[1], 4) && !code_p(&c, b[j].longest == 20, &m.flag[2], 4)) {
                    const int64_t was = tables.n;
                    for (int64_t x = b[j].tables; x < b[j].tables_end; x += 8) {
                        const BzBits y = {in, whole, x};
                        const int64_t some = b[j].tables_end - x;
                        put(&tables, &(uint8_t){(uint8_t)(bz_look(&y) >> 56 & (some < 8 ? 0xff << (8 - some) : 0xff))}, 1);
                    }
                    fl_num(&m, &c, 2, tables.n - was);
                }
                if (code_p(&c, b[j].tie > 0, &m.flag[3], 4)) fl_num(&m, &c, 2, b[j].tie);
                sum = bz_turn(sum) ^ b[j].sum;
                text += b[j].n; left -= b[j].n;
            }
            const int64_t end = b[e - 1].end;
            BzBits z = {in, n, end};
            int last = end + 80 <= 8 * n && bz_look(&z) >> 16 == BZ_LAST;
            uint32_t sums = 0;
            if (last) {
                z.at += 48; sums = bz_take(&z, 32);
                last = (z.at & 7) == 0 || (bz_look(&z) >> (56 + (z.at & 7))) == 0;
                last &= !fresh || sums == sum;
                last &= e == blocks || (z.at + 7) >> 3 <= bit[e] >> 3;                 // what looks like the sum may be where the next block begins
            }
            done = last ? (z.at + 7) >> 3 : end >> 3;
            if (code_p(&c, last, &m.flag[4], 4)) {
                if (!fresh) { for (int64_t j = e - 1; j >= k; j--) { sums ^= b[j].sum; sums = sums >> 1 | sums << 31; } fl_num(&m, &c, 2, sums); }
            } else {
                const int over = done < n ? (int)(end & 7) : 0;          // but where the data was cut, it ends with the bits that its last byte still has
                fl_num(&m, &c, 3, over);
                if (over) { put(&part[0], &(uint8_t){(uint8_t)(in[done] & 0xff >> over)}, 1); done++; }
            }
        }
        free(run);
        put(&part[0], in + done, n - done);
        cn = coder_finish(&c);
        part[2] = tables;
        put_u64(out, PATH_SORTED);
        put_u64(out, (uint64_t)found); put_u64(out, (uint64_t)cn);
        put(out, c.out, cn);
        free(c.out);
        int64_t texts = 0, longest = 0;
        for (int k = 0; k < 3; k++) { texts += part[k].n; longest = part[k].n > longest ? part[k].n : longest; }
        const int64_t held = texts + blocks * (int64_t)sizeof(BzPiece) + found * (int64_t)sizeof(BzRun), was = g_held;       // as bz_decode() counts them
        g_texts += texts;
        need(need_of(longest));
        holds(held); working(BZ_WORK);
        g_held = was;
        const int64_t more = texts + 10 * longest - 10 * n;
        if (more > 0) room_more(more);
        for (int k = 0; k < 3; k++) {
            put_u64(out, (uint64_t)part[k].n);
            if (!part[k].n) continue;
            coded.n = 0;
            compress_inner(part[k].p, part[k].n, held, &coded, NULL, k ? depth + 1 : depth);           // the rest is as before, but for these blocks
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "sorted: %lld blocks in %lld runs, notes %lld; part %d: %lld -> %lld by path %d\n", (long long)blocks, (long long)found, (long long)cn, k, (long long)part[k].n, (long long)coded.n, coded.p[0]);
            put_u64(out, (uint64_t)coded.n);
            put(out, coded.p, coded.n);
        }
        if (more > 0) room_more(-more);
        g_texts -= texts;
    }
    free(bit); free(b); free(coded.p);
    for (int k = 0; k < 3; k++) free(part[k].p);
    return found > 0;
}
static void bz_append(uint8_t *out, int64_t n, int64_t *at, const uint8_t *p, int64_t bits) {          // what goes beyond n bytes is dropped; so is what p has behind its bits, which is 0
    const int s = (int)(*at & 7);
    int64_t o = *at >> 3;
    const int64_t bytes = (bits + 7) >> 3, end = (*at + bits + 7) >> 3;
    if (!s) memcpy(out + o, p, (size_t)least(bytes, n - o));
    else {
        for (int64_t i = 0; i <= bytes && o < end && o < n; i++, o++) out[o] = (uint8_t)((i ? p[i - 1] << (8 - s) : out[o]) | (i < bytes ? p[i] >> s : 0));
    }
    *at += bits;
}
static void bz_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    pthread_once(&bz_once, bz_tables);
    const int64_t found = get_in(r, 1, n), cn = (int64_t)get_u64(r);
    const uint8_t *const notes = get_bytes(r, cn);
    uint8_t *part[3];
    int64_t lens[3], took[3] = {0};
    for (int k = 0; k < 3; k++) {
        const int64_t len = lens[k] = get_in(r, 0, k == 1 ? open_cap() : k ? n + 8 * found : n + 2 * found);
        part[k] = hold(len);
        if (!len) continue;
        const int64_t size = (int64_t)get_u64(r);
        Rd q = {get_bytes(r, size), size, 0};
        decompress_body(&q, part[k], len, k ? depth + 1 : depth);
    }
    must(works(BZ_WORK) && (g_held += found * (int64_t)sizeof(BzRun)) <= g_hold_most);
    BzRun *const run = got(malloc((size_t)found * sizeof *run));
    BzPiece *piece = NULL;
    int64_t pieces = 0;
    uint8_t *const some = got(malloc(BZ_MOST + 64));
    FlNotes m;
    Coder c;
    fl_notes(&m);
    coder_init_dec(&c, notes, cn);
    for (int64_t f = 0; f < found; f++) {
        BzRun *const u = &run[f];
        *u = (BzRun){.gap = fl_num(&m, &c, 0, 0)};
        u->shift = (int)fl_num(&m, &c, 3, 0);
        must(u->shift >= 0 && u->shift < 8 && u->gap <= lens[0] - took[0] - (u->shift > 0));
        const int fresh = bz_fresh(part[0] + took[0], u->gap, u->shift), level = fresh ? fresh : (int)fl_num(&m, &c, 3, 0);
        must(!u->shift || !(part[0][took[0] + u->gap] & 0xff >> u->shift));             // the block's first bits go there
        took[0] += u->gap + (u->shift > 0);
        int64_t left = fl_num(&m, &c, 1, 0);
        must(level >= 1 && level <= 9 && left > 0 && left <= lens[1] - took[1]);
        while (left) {
            must(!coder_over(&c) && (g_held += (int64_t)sizeof *piece) <= g_hold_most);
            if (!(pieces & (pieces + 1))) piece = got(realloc(piece, (size_t)(2 * pieces + 2) * sizeof *piece));
            BzPiece *const p = &piece[pieces++];
            int nr;
            *p = (BzPiece){.from = took[1], .run = (int)f, .kept = -1};
            p->n = code_p(&c, 0, &m.flag[0], 4) ? bz_shorten(part[1] + took[1], left, 100000 * level - 19, some, &nr) : fl_num(&m, &c, 2, 0);
            must(p->n > 0 && p->n <= left);
            p->longest = code_p(&c, 0, &m.flag[1], 4) ? 17 : code_p(&c, 0, &m.flag[2], 4) ? 20 : 0;
            if (!p->longest) { const int64_t kept = fl_num(&m, &c, 2, 0); must(kept <= lens[2] - took[2]); p->kept = took[2]; took[2] += kept; }
            const int64_t tie = code_p(&c, 0, &m.flag[3], 4) ? fl_num(&m, &c, 2, 0) : 0;
            must(tie <= BZ_MOST);
            p->tie = (int)tie;
            took[1] += p->n; left -= p->n;
        }
        u->last = code_p(&c, 0, &m.flag[4], 4);
        if (u->last) u->sum = fresh ? 0 : (uint32_t)fl_num(&m, &c, 2, 0);
        else { u->over = (int)fl_num(&m, &c, 3, 0); must(u->over >= 0 && u->over < 8 && (u->over > 0) <= lens[0] - took[0]); must(!u->over || !(part[0][took[0]] & ~(0xff >> u->over))); took[0] += u->over > 0; }
    }
    must(!coder_over(&c) && took[1] == lens[1] && took[2] == lens[2]);
    free(some);
    const int threads = g_threads > 1 ? g_threads : 1, batch = threads > 1 ? 2 * threads : 1;
    BzMade *const made = got(calloc((size_t)batch, sizeof *made));
    int64_t bit = 0, rest = 0, f = -1;
    uint32_t sum = 0;
    int cut = 0;
    for (int64_t k = 0; k < pieces; k += batch) {
        const int some_ = (int)least(batch, pieces - k);
        int few = 0;
        #pragma omp parallel num_threads(threads < some_ ? threads : some_)
        {
            BzWork *const w = bz_work();
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < some_; i++) {
                const BzPiece *const p = &piece[k + i];
                BzMade *const o = &made[i];
                const uint8_t *const t = part[1] + p->from;
                o->ok = w && bz_shorten(t, p->n, BZ_MOST, w->run, &w->nrun) == p->n;
                if (!w) {
                    #pragma omp atomic write
                    few = 1;
                }
                if (!o->ok) continue;
                o->sum = ~bz_sum(0xffffffffu, t, p->n);
                if (!p->longest) {
                    uint8_t used[256] = {0};
                    int alpha = 2;
                    for (int x = 0; x < w->nrun; x++) used[w->run[x]] = 1;
                    for (int x = 0; x < 256; x++) alpha += used[x];
                    BzBits y = {part[2], lens[2], 8 * p->kept};
                    if (!bz_read_tables(w, &y, alpha)) { o->ok = 0; continue; }
                }
                o->bits = bz_write(w, o->sum, p->tie, p->longest);
                o->p = o->bits ? malloc((size_t)(o->bits + 7) / 8) : NULL;
                if (o->p) memcpy(o->p, w->bits, (size_t)(o->bits + 7) / 8); else o->ok = 0;
            }
            bz_free(w);
        }
        int ok = 1;
        for (int i = 0; i < some_; i++) ok &= made[i].ok;
        for (int i = 0; i < some_ && ok; i++) {
            const BzPiece *const p = &piece[k + i];
            if (p->run != f) {                                           // what lies before the run
                f = p->run;
                const BzRun *const u = &run[f];
                ok = !cut && !(bit & 7) && u->gap + (u->shift > 0) <= n - (bit >> 3);
                if (!ok) break;
                memcpy(out + (bit >> 3), part[0] + rest, (size_t)(u->gap + (u->shift > 0)));
                rest += u->gap + (u->shift > 0); bit += 8 * u->gap + u->shift; sum = u->sum;
            }
            ok = !cut && bit <= 8 * n;
            if (!ok) break;
            bz_append(out, n, &bit, made[i].p, made[i].bits);
            sum = bz_turn(sum) ^ made[i].sum;
            if (bit > 8 * n) { cut = 1; ok = bit - 8 * n < 8; bit = 8 * n; }
            if (k + i + 1 == pieces || p[1].run != f) {                  // and what lies behind it
                const BzRun *const u = &run[f];
                if (u->last) {
                    uint8_t end[10];
                    for (int x = 0; x < 6; x++) end[x] = (uint8_t)(BZ_LAST >> (40 - 8 * x));
                    for (int x = 0; x < 4; x++) end[6 + x] = (uint8_t)(sum >> (24 - 8 * x));
                    ok = !cut && bit + 80 <= 8 * n;
                    if (ok) { bz_append(out, n, &bit, end, 80); bit = (bit + 7) & ~7ll; }
                } else if (u->over) {
                    ok = !cut && (bit & 7) == u->over && bit < 8 * n;
                    if (ok) { out[bit >> 3] = (uint8_t)((out[bit >> 3] & ~(0xff >> u->over)) | (part[0][rest] & 0xff >> u->over)); rest++; bit = (bit + 7) & ~7ll; }
                }
            }
        }
        for (int i = 0; i < batch; i++) { free(made[i].p); made[i].p = NULL; }
        if (few) got(NULL);
        must(ok);
    }
    must(!(bit & 7) && n - (bit >> 3) == lens[0] - rest);
    memcpy(out + (bit >> 3), part[0] + rest, (size_t)(lens[0] - rest));
    free(made); free(run); free(piece);
    for (int k = 0; k < 3; k++) free(part[k]);
}

// Text that spells out bytes, or bytes that spell out text, taken apart: what lies between, and the bytes or the text of all runs in a row, each coded as data of its own. Returns 0 if
// there are too few.
enum { SP_DEEP = 3, SP_SHARE = 8, SP_NOTES = 33, SP_WIDE_NOTES = 90, SP_FEWEST = 1 << 12 };
static int spelled_encode(const uint8_t *in, int64_t n, Buf *out) {
    pthread_once(&sp_once, sp_tables);
    if (n < SP_LETTERS || g_spelled >= SP_DEEP) return 0;
    Buf runs = {0}, part[3] = {{0}}, coded = {0};
    uint8_t *t = NULL, *b = NULL;
    int64_t i = 0, spelled = 0, many = 0, room = 0, lists = 0;
    const int64_t start = out->n;
    SpRun r;
    SpTally shorts = {{{0}}};
    while (sp_find_wide(in, n, &i, &r)) put(&runs, &r, sizeof r);
    const int wide = runs.n > 0;                           // then the rest isn't looked through for other runs; the text itself is, when it is coded
    for (i = 0; !wide && sp_find(in, n, &i, &r);) {
        const int64_t len = i - r.at;
        if (len > room) { room = len * 2; free(t); free(b); t = got(malloc((size_t)room + SP_BREAK)); b = got(malloc((size_t)room + SP_BREAK)); }
        if (!sp_exact(in, &r, b, t)) continue;
        if (r.kind == SP_64 && r.count < SP_SHORT) sp_look(in, &r, &shorts);
        put(&runs, &r, sizeof r);
    }
    free(t);
    // One short run says little of whether it is base64 or names without spaces, but all of them together do.
    const int drop = shorts.n && !sp_likely(&shorts, SP_64);
    int64_t done = 0;
    for (int64_t k = 0; k < runs.n; k += (int64_t)sizeof r) {
        memcpy(&r, runs.p + k, sizeof r);
        if (drop && r.kind == SP_64 && r.count < SP_SHORT) continue;
        put(&part[0], in + done, r.at - done);
        if (wide) {
            if (3 * r.count > room) { room = 3 * r.count; free(b); b = got(malloc((size_t)room)); }
            put(&part[2], b, sp_narrow(in + r.at, r.count, r.kind, b));
        } else put(&part[1], b, sp_bytes(in, &r, b));
        done = r.at + sp_length(&r);
        spelled += sp_length(&r); lists += r.between > 0;
        memcpy(runs.p + many++ * (int64_t)sizeof r, &r, sizeof r);
    }
    free(b);
    int ok = many && (wide ? spelled * 64 >= n : spelled >= SP_FEWEST || spelled * 16 >= n);
    if (ok) {
        put(&part[0], in + done, n - done);
        const int64_t tail = part[2].n * SP_SHARE < part[0].n ? part[2].n : 0;         // little text learns more behind the rest than alone
        if (tail) { put(&part[0], part[2].p, tail); part[2].n = 0; }
        DfPredictor *const m = got(malloc(sizeof *m));
        Coder c;
        df_predictor(m);
        coder_init_enc(&c, many * 512 + 1024);
        SpRun was = {0};
        int64_t at = 0;
        for (int64_t k = 0; k < many; k++) {
            memcpy(&r, runs.p + k * (int64_t)sizeof r, sizeof r);
            int64_t gap = r.at - at;
            sp_note(m, &c, &r, &was, &gap);
            at = r.at + sp_length(&r); was = r;
        }
        const int64_t cn = coder_finish(&c);
        const int small = n <= (lists ? 1 << 18 : 1 << 16);              // tried both ways
        if (wide ? cn * SP_WIDE_NOTES > tail + part[2].n : !small && cn * SP_NOTES > part[1].n) ok = 0;       // many short runs: their notes take more than they gain
        else {
            put_u64(out, PATH_SPELLED);
            put_u64(out, (uint64_t)many);
            put_u64(out, (uint64_t)cn);
            put(out, c.out, cn);
            put_u64(out, (uint64_t)tail);
            g_spelled++;
            for (int k = 0; k < 3; k++) {
                put_u64(out, (uint64_t)part[k].n);
                if (!part[k].n) continue;
                coded.n = 0;
                compress_inner(part[k].p, part[k].n, part[0].n + part[1].n + part[2].n, &coded, NULL, 0);
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "spelled: %lld runs, notes %lld; part %d: %lld -> %lld by path %d\n", (long long)many, (long long)cn, k, (long long)part[k].n, (long long)coded.n, coded.p[0]);
                put_u64(out, (uint64_t)coded.n);
                put(out, coded.p, coded.n);
            }
            g_spelled--;
        }
        free(c.out); free(m);
        // A list gains least, short data has little to learn from, and texts of many languages lose what lay between them: is it better as it was?
        if (ok && (small || (wide && cn * 100 > out->n - start))) {
            const int before = g_spelled;
            coded.n = 0;
            g_spelled = SP_DEEP;
            compress_body(in, n, &coded, NULL, 0);
            g_spelled = before;
            if (coded.n <= out->n - start) { out->n = start; put(out, coded.p, coded.n); }
        }
    }
    free(runs.p); free(coded.p);
    for (int k = 0; k < 3; k++) free(part[k].p);
    return ok;
}
static void spelled_decode(Rd *r, uint8_t *out, int64_t n) {
    const int64_t many = get_in(r, 1, (uint64_t)n), cn = (int64_t)get_u64(r);
    const uint8_t *const notes = get_bytes(r, cn);
    uint8_t *part[3];
    int64_t lens[3], took[3] = {0}, at = 0;
    const int64_t tail = get_in(r, 0, (uint64_t)n * 2);
    pthread_once(&sp_once, sp_tables);
    must(++g_spelled <= SP_DEEP);
    for (int k = 0; k < 3; k++) {
        const int64_t len = lens[k] = get_in(r, 0, (uint64_t)n * (k == 1 ? 1 : 2));      // text takes 3 bytes for 2 at the most
        part[k] = hold(len);
        if (!len) continue;
        const int64_t size = (int64_t)get_u64(r);
        Rd q = {get_bytes(r, size), size, 0};
        decompress_body(&q, part[k], len, 0);
    }
    g_spelled--;
    must(tail <= lens[0] && (!tail || !lens[2]));
    const uint8_t *const text = tail ? part[0] + (lens[0] -= tail) : part[2];
    if (tail) lens[2] = tail;
    DfPredictor *const m = got(malloc(sizeof *m));
    Coder c;
    df_predictor(m);
    coder_init_dec(&c, notes, cn);
    SpRun was = {0};
    for (int64_t k = 0; k < many; k++) {
        SpRun z = {0};
        int64_t gap = 0;
        sp_note(m, &c, &z, &was, &gap);
        must(!coder_over(&c) && gap >= 0 && gap <= lens[0] - took[0] && gap <= n - at);
        memcpy(out + at, part[0] + took[0], (size_t)gap);
        at += gap; took[0] += gap;
        must(sp_sound(&z, n - at));
        if (z.kind >= SP_WIDE) {
            const int64_t used = sp_widen(text + took[2], lens[2] - took[2], z.count, z.kind, out + at);
            must(used >= 0);
            took[2] += used;
        } else {
            must(sp_size(&z) <= lens[1] - took[1]);
            sp_spell(part[1] + took[1], &z, out + at);
            took[1] += sp_size(&z);
        }
        at += sp_length(&z);
        was = z;
    }
    must(took[1] == lens[1] && took[2] == lens[2] && n - at == lens[0] - took[0]);
    memcpy(out + at, part[0] + took[0], (size_t)(n - at));
    free(m);
    for (int k = 0; k < 3; k++) free(part[k]);
}

// A checksum of the data, 4 bytes in the stream: should a predictor ever have a fault, or the stream be damaged, the decoder
// says so, and doesn't hand out wrong bytes. Each step is one to one, so a change within 8 bytes always changes the 64 bits.
static uint32_t check_sum(const uint8_t *p, int64_t n) {
    const uint64_t K = 0x9E3779B97F4A7C15u;
    uint64_t h[4] = {(uint64_t)n, 1, 2, 3}, w;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; k++) { memcpy(&w, p + i + 8 * k, 8); h[k] = (h[k] ^ w) * K; h[k] ^= h[k] >> 32; }
    for (; i < n; i++) { h[0] = (h[0] ^ p[i]) * K; h[0] ^= h[0] >> 32; }
    for (int k = 1; k < 4; k++) { h[0] = (h[0] ^ h[k]) * K; h[0] ^= h[0] >> 32; }
    return (uint32_t)h[0];
}

#include "cuts.h"
#include "middle.h"
#include "pieces.h"
typedef void VideoUsual(const uint8_t *in, int64_t n, Buf *out, int depth, const void *more);        // how the caller packs what isn't video
static int video_or(const uint8_t *in, int64_t n, Buf *out, int depth, VideoUsual *usual, const void *more);        // video.h
static void encode_plan(const uint8_t *in, int64_t n, Plan p, Buf *out);
typedef struct { const MiPlace *place; Plan *chosen; } PackMore;
static void pack_usual(const uint8_t *in, int64_t n, Buf *out, int depth, const void *more) {
    const PackMore *const m = more; (void)depth;
#ifndef NEED_TIGHT                                       // a build for tests: what the paths within others count has to be enough by itself
    need(need_of(n));
#endif
    const int64_t start = out->n;
    if (!mi_encode(in, n, m->place, out, m->chosen)) compress_pieces(in, n, out, m->chosen);
    if (g_over) {                                        // paths within paths, which together take more than any block may. Most ask before
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "restoring that would take too much memory\n");
        out->n = start; g_held = 0; g_need = 0; g_over = 0;
        need(need_of(n));
        encode_plan(in, n, (Plan){PATH_BYTES}, out);
        if (m->chosen) *m->chosen = (Plan){PATH_BYTES};
    }
    if (n <= LONGEST_BLOCK && !works(need_of(n))) g_over = 1;       // no path asks for that itself, since there is always so much. Only tests allow less
}
// Length, checksum and data. Returns the checksum.
static uint32_t pack(const uint8_t *in, int64_t n, const MiPlace *place, Buf *out, Plan *chosen) {        // place: see middle.h; NULL: not looked for yet
    if (n > (g_large ? LONGEST_FILM : LONGEST_BLOCK)) { fprintf(stderr, "so much at once can't be restored\n"); exit(1); }        // blocks.h cuts files before they get here
    g_block = n; g_texts = 0; g_need = 0;
    g_held = 0; g_hold_most = hold_limit(n); g_over = 0;
    put_u64(out, n);
    const uint32_t sum = check_sum(in, n);
    put(out, &sum, 4);
    if (video_or(in, n, out, 0, pack_usual, &(PackMore){place, chosen})) {        // it takes less memory for its size, and has said how much
        if (chosen) *chosen = (Plan){PATH_VIDEO};
    }
    if (g_over) { fprintf(stderr, "so much at once can't be restored\n"); exit(1); }        // six times what lies between frames in one piece always fits
    return sum;
}
static int64_t compress(const uint8_t *in, int64_t n, Buf *out, Plan *chosen) {
    put(out, "FST5", 4);
    pack(in, n, NULL, out, chosen);
    return out->n;
}
static void encode_plan(const uint8_t *in, int64_t n, Plan p, Buf *out);
#include "chain.h"
#include "points.h"
#include "cosines.h"
#include "passes.h"
#include "words.h"
#include "wrap.h"
#include "rank.h"
#include "unit.h"
#include "calib.h"
static __thread int g_no_calib, g_no_chain;      // that way was tried
#include "vectors.h"
#include "corners.h"

// Data of few values, if it has little order beyond what few.h sees, near or far. Returns whether it coded it.
static int few_encode(const uint8_t *in, int64_t n, Buf *out) {
    uint8_t val[4];
    const int k = n >= 1 << 15 ? few_values(in, n, val) : 0;
    if (k < 3) return 0;
    enum { WINDOW = 1 << 14 };
    uint8_t *x = malloc(n + 1);
    memcpy(x, in, n);
    Coder c;
    coder_init_enc(&c, n);
    few_code(&c, x + (n - WINDOW) / 2, WINDOW, val, k);
    int ok = coder_finish(&c) * 5 > WINDOW;           // 1.6 bits each or more
    if (ok) {
        coder_again(&c);
        few_code(&c, x, n, val, k);
        const int64_t size = coder_finish(&c);
        const size_t cap = ZSTD_compressBound(n);
        void *z = malloc(cap);
        const size_t zn = ZSTD_compress(z, cap, in, n, 1);   // sees repeats that lie far apart
        free(z);
        ok = ZSTD_isError(zn) || (int64_t)zn > size;
        if (ok) { put_u64(out, PATH_FEW); put_u64(out, k); put(out, val, k); put_u64(out, size); put(out, c.out, size); }
    }
    free(x); free(c.out);
    return ok;
}

// Rows of bits, if samples of them are smaller than sorted, by columns or not: two, and more of long data, which may change on the way. Returns whether it coded them.
#ifndef BI_PAYS
#define BI_PAYS 92
#endif
static int bits_encode(const uint8_t *in, int64_t n, Buf *out) {
    const int L = bi_find(in, n);
    if (!L) return 0;
    const int64_t window = n < 1 << 16 ? n / 2 : 1 << 15;
    uint8_t *x = malloc(n + 1);
    Coder c;
    coder_init_enc(&c, 2 * n);
    int64_t bits = 0, sorted[2] = {0, 0};
    const int before = g_trial;
    g_trial = 1;
    const int places = n < 4 << 20 ? 2 : n < 32 << 20 ? (int)(n >> 21) : 16;
    for (int k = 0; k < places; k++) {
        const uint8_t *p = in + (n - window) * (1 + 2 * k) / (2 * places);
        memcpy(x, p, window);
        coder_again(&c);
        bi_code(&c, x, window, L);
        bits += coder_finish(&c);
        for (int j = 0; j < 2; j++) {
            Buf t = {0};
            bwt_encode(p, window, j ? READ_COLUMNS : READ_BYTES, L, 0, 0, &t);
            sorted[j] += t.n;
            free(t.p);
        }
    }
    g_trial = before;
    const int64_t least = sorted[0] < sorted[1] ? sorted[0] : sorted[1];
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "bits: rows of %d, %lld, sorted %lld and by columns %lld\n", L, (long long)bits, (long long)sorted[0], (long long)sorted[1]);
    const int ok = bits * 100 < least * BI_PAYS;
    if (ok) {
        memcpy(x, in, n);
        coder_again(&c);
        bi_code(&c, x, n, L);
        const int64_t size = coder_finish(&c);
        put_u64(out, PATH_BITS); put_u64(out, L); put_u64(out, size); put(out, c.out, size);
    }
    free(x); free(c.out);
    return ok;
}

// Do numbers written in text cost less as differences? Tries the ways on two windows, by estimate.
// Returns the data so stored, and its size; or NULL. With no size it only sets *share, what they take of sorting the data as it is.
#ifndef DIFF_H
#define DIFF_H (1 << 15)
#endif
#ifndef DIFF_DROP
#define DIFF_DROP 100
#endif
static uint8_t *diff_encode(const uint8_t *in, int64_t n, Plan pl, NumText *best, int64_t *size) {
    int64_t runs = 0;
    for (int64_t i = 1; i < n; i++) runs += nt_digit(in[i]) & nt_digit(in[i - 1]);
    if (n < 4096 || runs * 50 < n) return NULL;
    const int64_t h = n / 2 < DIFF_H ? n / 2 : DIFF_H, at[2] = {n / 4 - h / 2 > 0 ? n / 4 - h / 2 : 0, n - n / 4 - h / 2 + h <= n ? n - n / 4 - h / 2 : n - h};
    static const int ways[][2] = {{NT_BYTE, 3}, {NT_BYTE, 2}, {NT_TWO, 2}, {NT_FIELD, 2}};
    NtState *s = malloc(sizeof *s);
    uint8_t *t = malloc(3 * h + 64);
    int64_t plain = 0, first = 0, least = INT64_MAX;
    for (int k = 0; k < 2; k++) { plain += bwt_proxy(in + at[k], h, pl.mode, pl.L, pl.R, pl.F); if (!k) first = plain; }
    NumText w = {0};
    nt_learn(in, n, &w);
    for (int i = 0; i < 4; i++) {
        int64_t cost = 0;
        w.mode = ways[i][0]; w.K = ways[i][1];
        for (int k = 0; k < 2; k++) {
            cost += bwt_proxy(t, nt_encode(&w, s, in + at[k], h, t), READ_BYTES, 1, 0, 0);
            if (!k && cost * 100 > first * DIFF_DROP) { cost = INT64_MAX / 200; break; }   // hopeless
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  differences, way %d %d: %.4f\n", w.mode, w.K, (double)cost / plain);
        if (cost < least) { least = cost; *best = w; }
    }
    free(t);
    t = NULL;
    if (size && least * 100 < plain * 98) {
        t = malloc(3 * n + 64);
        *size = nt_encode(best, s, in, n, t);
    }
    free(s);
    return t;
}
// Is there another way to read the words of the data for which the trials find a clearly better predictor? If so, turned
// holds the data as read that way. g_known has the data's periods. If the trials were run at all, as_is gets what they chose for
// the data as it is, with its cost, and when turned pays, other gets that of the turned data.
#ifndef RK_PAYS
#define RK_PAYS 1.01          // a tie goes to the ranks, which are fewer bytes
#endif
#define RK_HOPE 0.78          // ranks are tried if they seem to take less than this of the plan without them. In 40 tables and grids it was 0.74 at most
#define RK_WINDOW (1 << 17)
#define RK_FEWER 0.3          // of pixels of four bytes even less: one lost 9% that seemed to gain
#define RK_SURE 0.5           // so much of what windows of a picture gain counts
#define RK_WIDE (1 << 19)     // the windows for them: a 16th of the picture, up to this
#define RK_ORDERED 0.985      // another order of colors of one byte has to take less than this on windows: where it was 0.996, all of the picture took 15% more
#ifndef RK_LONG
#define RK_LONG (1 << 20)     // of larger pictures windows are coded too: one with soft shading lost 5%
#endif
#ifndef RK_COLORS
#define RK_COLORS (1 << 16)
#endif
#define RK_CLEAR 0.8          // colors of three bytes that take less than this with a fast compressor, list and all, gained in 38 of 42 pictures, and lost 5% at the most
#define RK_NEVER 0.95         // and above this they never gained
#define RK_FOURTH 0.03        // of four bytes they didn't if the list alone takes this much of the picture
// The values that occur, as the distances between them.
static void ranks_list(const Ranks *k, Buf *out) {
    if (k->order == 3) { for (int64_t i = 0; i < k->m; i++) put(out, &k->v[i], k->w); return; }      // in an order that isn't theirs. Little-endian
    Res *res = malloc(sizeof *res);
    Coder c;
    res_init(res);
    coder_init_enc(&c, k->m * 12);
    for (int64_t i = 1, a = 0, z = 0; i < k->m; i++) {
        const uint64_t d = k->v[i] - k->v[i - 1] - 1;
        res_code(res, &c, (int)(a * 8 + z), d);
        z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
    }
    const int64_t size = coder_finish(&c);
    put_u64(out, k->v[0]); put_u64(out, size); put(out, c.out, size);
    free(c.out); free(res);
}
typedef struct { Plan p; double cost; int have; } Found;
static __thread Found g_given;   // what the trials chose, for the next call to compress_body only
static __thread int g_no_ranks;
static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth);
// What the data takes with a plan.
// What n bytes from `at` on take by a plan that was found on all of the data. Its rows go on there, so what stood before the first row becomes the rest of the row that the window begins in.
// (With the start as it was, the rows were shifted, and the grid's edge was longer than the window: it was written past the end of its memory.)
static int64_t phase_at(int64_t o, int64_t at, int64_t n, int64_t row) {
    const int64_t left = ((o - at) % row + row) % row;
    return left <= n ? left : 0;
}
static int64_t size_given(const uint8_t *data, int64_t at, int64_t n, Found plan, int depth) {
    const uint8_t *const in = data + at;
    if (plan.p.path == PATH_GRID) plan.p.grid.o = phase_at(plan.p.grid.o, at, n, (int64_t)plan.p.grid.W * plan.p.grid.C * plan.p.grid.sb);
    if (plan.p.path == PATH_NUM) plan.p.num.o = phase_at(plan.p.num.o, at, n, (int64_t)plan.p.num.w * plan.p.num.c);
    Buf b = {0};
    Plan p;
    const int before = g_no_ranks;
    g_no_ranks = 1;
    g_given = plan;
    g_known.n = 0;
    compress_body(in, n, &b, &p, depth);
    g_no_ranks = before;
    g_known.n = 0;
    free(b.p);
    return b.n;
}
static int turn_pays(const uint8_t *in, int64_t n, uint8_t **turned, Turn *best, Found *as_is, Found *other) {
    Turn t[4];
    const int nt = tu_find(in, n, g_known.p, g_known.np, t);
    if (!nt) return 0;
    if (!as_is->have) { as_is->p = analyze(in, n); as_is->cost = g_best_cost; as_is->have = 1; }
    const double before = as_is->cost;
    const int heard = as_is->p.path == PATH_NUM && !as_is->p.num.dec && so_turned(in, n, as_is->p.num.w, (int)(as_is->p.num.o % as_is->p.num.w), 0);       // do the words look like sound as they are?
    double least = before * 0.98;
    int b = -1; int64_t asis = 0;                              // what a longer piece takes as it is
    uint8_t *u = malloc(n + 1);
    for (int i = 0; i < nt; i++) {
        if (t[i].near && as_is->p.path != PATH_NUM) continue;
        tu_take(in, n, &t[i], u);
        g_beat = before;
        const Plan p = analyze(u, n);
        double cost = g_best_cost;
        if (p.path == PATH_NUM && n >= 1 << 18 && cost > 0.9 * before && cost < 1.4 * before && (heard || so_turned(u, n, t[i].w, 0, 0))) {       // windows are too short for numbers to tell that, and may not have had the same length
            if (!asis) asis = piece_takes(in, n, as_is->p, 1);
            cost = before * (double)piece_takes(u, n, p, 1) / (double)asis;
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "turned: words of %d from %d%s: %.3f -> %.3f bits, by a piece %.3f\n", t[i].w, t[i].skip, t[i].swap ? ", high byte first" : "", before, g_best_cost, cost);
        if (cost < least && p.path != PATH_BYTES && p.path != PATH_BWT) { least = cost; b = i; *other = (Found){p, cost, 1}; }
    }
    if (b < 0) { free(u); return 0; }
    if (b != nt - 1) tu_take(in, n, &t[b], u);
    *turned = u;
    *best = t[b];
    return 1;
}

// ---- tokens (token.h)
static int64_t tokens_encode(const uint8_t *in, int64_t n, Buf *out) {             // returns what restoring that takes
    uint8_t *x = malloc(n + 1);
    memcpy(x, in, n);
    const int sep = tk_separator(in, n);
    Coder c;
    coder_init_enc(&c, 2 * n + 4096);
    const int64_t took = tk_encode(&c, x, n, sep);
    const int64_t size = coder_finish(&c);
    put_u64(out, sep); put_u64(out, size);
    put(out, c.out, size);
    free(x); free(c.out);
    return took;
}
static void tokens_decode(Rd *r, uint8_t *out, int64_t n) {
    const int sep = (int)get_in(r, 0, 255);
    const int64_t size = (int64_t)get_u64(r);
    must(n <= (int64_t)1 << 31);                      // places in the data have 32 bits
    Coder c;
    coder_init_dec(&c, get_bytes(r, size), size);
    tk_decode(&c, out, n, g_hold_most - g_held, sep);
    must(!coder_over(&c));
}
// Which way is best for text of any kind? Coding a few short windows each way tells: by tokens (token.h), by the predictor of lastcm.h, by that
// predictor once common words are codes (words.h), or by none of these, but sorted. On short windows, two of them look other than they are.
// Tokens learn slowly, so they win in the end where they take less than TK_LAST hundredths of what the predictor does. And the lists of words
// help most at first, so only half of what they save is counted.
//
// The first three take 2 to 5 times as long to decode as what is sorted, so they have to be under TK_PAYS hundredths of it. Code, logs and
// markup are at 50 to 80. Prose is closer, and does better with its line breaks and words taken out first, so mix_pays() decides on that.
#ifndef TK_PAYS
#define TK_PAYS 80
#endif
#ifndef TK_LAST
#define TK_LAST 106.5
#endif
#ifndef TK_CLOSE
#define TK_CLOSE 5       // within so many hundredths of that, a window of TK_FAR bytes decides, by TK_THEN
#endif
#ifndef TK_THEN_LONG
#define TK_THEN_LONG 108
#endif
#ifndef TK_THEN
#define TK_THEN 103
#endif
#define TK_K1 3              // from this many hundredths above TK_PAYS on, one window tells that it isn't reached; TK_K2: two
#define TK_K2 1
#ifndef TK_WINDOW
#define TK_WINDOW 5120       // the first windows of text; 4096 and 3072 did a little worse for the time they save
#endif
#ifndef TK_OUT
#define TK_OUT 115           // tokens that take more than so many hundredths of the predictor on the first window aren't tried on others, but for tables of numbers
#endif
#ifndef LAST_OUT
#define LAST_OUT 95          // nor the predictor without codes for words, if with them it takes less than this
#endif
#ifndef TK_FIRST
#define TK_FIRST 1.45        // a table that takes more than this on TK_FAR bytes doesn't catch up
#endif
#define TK_DERIVED 150       // tables that take up to so many hundredths of the others on 64 KB may still win, if columns follow from others
#ifndef TK_AWAY
#define TK_AWAY 1.3          // a table that takes so many times what the others' windows promise is given up on
#endif
#ifndef TK_CATCH
#define TK_CATCH 107
#endif
#ifndef TK_NEAR
#define TK_NEAR 1.15
#endif
enum { TK_FAR = 1 << 15 };
enum { TEXT_NOT, TEXT_ALL, TEXT_TOKENS, TEXT_LAST, TEXT_WORDS };    // TEXT_ALL: all have to be tried, as for short data
// en_encode() by several threads: cut where no word goes on, each part comes out as it would in one go.
static int64_t en_encode_all(const EnCodes *c, const uint8_t *in, int64_t n, uint8_t *out, int64_t *covered) {
    enum { PART = 1 << 20 };
    const int64_t parts = n / PART;
    if (g_threads < 2 || parts < 2) return en_encode(c, in, n, out, covered);
    int64_t *const at = got(malloc(sizeof(int64_t) * 3 * (size_t)(parts + 1))), *const len = at + parts + 1, *const have = len + parts + 1;
    at[0] = 0; at[parts] = n;
    for (int64_t k = 1; k < parts; k++) { int64_t i = k * PART; while (i < n && en_alpha(in[i])) i++; at[k] = i; }
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1)
    for (int64_t k = 0; k < parts; k++) { have[k] = 0; len[k] = at[k + 1] > at[k] ? en_encode(c, in + at[k], at[k + 1] - at[k], out + 2 * at[k], &have[k]) : 0; }
    int64_t m = 0;
    *covered = 0;
    for (int64_t k = 0; k < parts; k++) { memmove(out + m, out + 2 * at[k], (size_t)len[k]); m += len[k]; *covered += have[k]; }
    free(at);
    return m;
}
static int64_t words_last(const EnCodes *c, const uint8_t *in, int64_t n, Buf *out) {   // returns the length with codes
    uint8_t *t = malloc(2 * n + 32);
    int64_t covered;
    const int64_t m = en_encode_all(c, in, n, t, &covered);
    mix_encode(t, m, 0, out);
    free(t);
    return m;
}
static int64_t text_takes(int by, const EnCodes *codes, const uint8_t *in, int64_t n) {
    Buf a = {0};
    if (by == TEXT_TOKENS) tokens_encode(in, n, &a); else if (by == TEXT_LAST) mix_encode(in, n, 0, &a); else words_last(codes, in, n, &a);
    free(a.p);
    return a.n;
}
// The same for all of the data. The smaller one of the two is kept: this, or the table that was kept before and took `table` bytes.
static int64_t text_whole(int by, const EnCodes *codes, const uint8_t *in, int64_t n, int64_t table) {
    Buf a = {0};
    int64_t m = n;
    if (by == TEXT_TOKENS) m = tokens_encode(in, n, &a); else if (by == TEXT_LAST) mix_encode(in, n, 0, &a); else m = words_last(codes, in, n, &a);
    const int64_t size = a.n;
    if (size <= table && (m <= n || by == TEXT_TOKENS)) keep(in, n, m, by, a); else free(a.p);
    return size;
}
static int text_best(const uint8_t *in, int64_t n, EnCodes *codes) {
    static const int64_t W = TK_WINDOW;
    keep_none();
    if (n < 64 || n > (int64_t)1 << 30) return TEXT_NOT;
#ifdef TK_ALWAYS                                      // to test them on data of every kind
    return TEXT_TOKENS;
#endif
    if (!looks_like_text(in, n)) return TEXT_NOT;
    const int digits = mostly_digits(in, n);
    if (n >= 8 * W && smooth(in, n) && !(digits && only_numbers(in, n))) return TEXT_NOT;      // columns of 0 and 1 are smooth too
    if (n >= 1024) {                                  // the list that makes it shortest
        uint8_t u[2 * 2048 + 32];
        const int64_t h = n / 8 < 2048 ? n / 8 : 2048;
        int64_t len[EN_LISTS] = {0}, covered;
        en_choose(in, n, codes);
        for (codes->list = 0; codes->list < EN_LISTS; codes->list++) for (int k = 0; k < 8; k++) len[codes->list] += en_encode(codes, in + (n - h) / 7 * k, h, u, &covered);
        codes->list = len[1] < len[0];
        if (len[codes->list] * 100 > 8 * h * 97) codes->list = -1;
    } else codes->list = -1;
#ifdef LN_TRAIN                                       // the starts are learned from text as it is: with codes they came out 0.15% worse
    if (!getenv("LN_STREAM")) codes->list = -1;
#endif
    if (n < 8 * W) return TEXT_ALL;
    int64_t size = 0, last = 0, words = 0, sorted = 0, coded = 0;
    int seps[3][2], no_tokens = 0, no_last = 0;       // which can't win any more
    const int before = g_trial;
    g_trial = 1;
    for (int k = 0; k < 4; k++) {
        const int64_t least = codes->list >= 0 && words < last ? words : last;
        if (k == 1 && least * 100 > sorted * (TK_PAYS + TK_K1) && size * 100 > sorted * (TK_PAYS + TK_K1)) break;    // clear enough
        if (k == 2 && (least * 100 < sorted * (TK_PAYS - 10) || least * 100 > sorted * (TK_PAYS + TK_K2)) && (n >= TK_FAR * 3 || size * 100 > last * (TK_LAST + 8) || size * 100 < last * (TK_LAST - 8))) break;   // a longer window decides on tokens
        coded += W;
        const uint8_t *const p = in + (n - W) * (1 + 2 * (2 * k % 4 + k / 2)) / 8;   // the first, third, second and fourth of four
        Buf t = {0}, u = {0}, f = {0}, l = {0}, e = {0};
        if (!no_tokens) tokens_encode(p, W, &t);
        if (!no_last) mix_encode(p, W, 0, &l);
        if (codes->list >= 0) words_last(codes, p, W, &e);
        // One that is out is taken to be as far behind as it was.
        if (no_tokens) t.n = (int64_t)((double)size / (double)(codes->list >= 0 ? words : last) * (double)(codes->list >= 0 ? e.n : l.n));
        if (no_last) l.n = (int64_t)((double)last / (double)words * (double)e.n);
        if (codes->list >= 0) {                       // sorted, it would have the codes too
            uint8_t *const x = malloc(2 * W + 32);
            int64_t covered;
            const int64_t m = en_encode(codes, p, W, x, &covered);
            bwt_encode(x, m, READ_BYTES, 1, 0, 0, &u);
            free(x);
        } else bwt_encode(p, W, READ_BYTES, 1, 0, 0, &u);
        const int fields = separators(p, W, seps, 1);
        if (fields) bwt_encode(p, W, READ_FIELDS, 1, seps[0][0], seps[0][1], &f);
        size += t.n; last += l.n; words += e.n;
        sorted += fields && f.n < u.n ? f.n : u.n;
        free(t.p); free(u.p); free(f.p); free(l.p); free(e.p);
        if (!k) {
            no_tokens = !digits && size * 100 > last * TK_OUT;
            no_last = no_tokens && codes->list >= 0 && words * 100 < last * LAST_OUT;
            if (no_tokens && (codes->list < 0 || no_last) && (no_last ? words : last) * 100 < sorted * (TK_PAYS - 15)) break;
        }
    }
    g_trial = before;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: of sorting, windows take %.3f by tokens, %.3f by last bytes, %.3f with codes for words\n", (double)size / (double)sorted, (double)last / (double)sorted, (double)words / (double)sorted);
    int by = TEXT_LAST;
    int64_t known = 0;                                // what TK_FAR bytes in the middle take that way, if tried
    int64_t took = last;                              // on the windows
    double least = (double)last;                      // in the end
    if (codes->list >= 0 && words < last) { by = TEXT_WORDS; took = words; least = (double)(last + words) / 2; }
    if ((double)size * 100 < least * TK_LAST) { by = TEXT_TOKENS; took = size; }
    // Tokens go to tables of numbers even if they aren't ahead of sorting by as much: of 160 files, three came out 2 to 9% smaller for it, none larger.
    const int64_t enough = digits ? sorted * 100 : sorted * TK_PAYS;
    if (took * 100 >= sorted * TK_PAYS && size * 100 >= enough) return TEXT_NOT;      // whatever a longer window says
    // Where it's close, a longer window decides, on which they have learned most. In tables of numbers always: there tokens took from 0.45 to 1.34 of
    // the predictor on 8 KB and yet won in the end. So they win if they are near on 32 KB, and one more step like that from 8 KB would bring
    // them below the predictor. In mixed files that step says nothing: without the limit, two of 123 came out 14 and 30% larger.
    if (n >= TK_FAR * 3 && (digits || fabs((double)size * 100 / least - TK_LAST) < (coded > 2 * W ? TK_CLOSE : 8))) {
        const uint8_t *const q = in + (n - TK_FAR) / 2;
        Buf t = {0}, l = {0};
        g_trial = !OP_FOR(n);                         // a second opinion is asked only if all of the text will ask one
        tokens_encode(q, TK_FAR, &t);
        const int coded_words = codes->list >= 0 && words < last;
        if (coded_words) words_last(codes, q, TK_FAR, &l); else mix_encode(q, TK_FAR, 0, &l);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: close, at %.3f; on a longer window tokens take %.3f of the predictor\n", (double)size / least, (double)t.n / (double)l.n);
        const double now = (double)t.n / (double)l.n, at_first = (double)size / (double)(coded_words ? words : last);
        int tokens = digits ? now * 100 < TK_CATCH && now * now < at_first : now * 100 < TK_THEN;
        if (tokens && digits && now > 1) {            // that they'd catch up is a bet: of three, two won 3 and 9% and one lost 11%. Twice as much shows which
            const uint8_t *const z = in + (n - 2 * TK_FAR) / 2;
            const double then = (double)text_takes(TEXT_TOKENS, codes, z, 2 * TK_FAR) / (double)text_takes(coded_words ? TEXT_WORDS : TEXT_LAST, codes, z, 2 * TK_FAR);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: a bet, and on twice as much %.4f\n", then);
            tokens = then * 100 < (n < 1 << 19 ? TK_THEN : TK_THEN_LONG);      // on long texts they have more time to learn
        }
        g_trial = before;
        by = tokens ? TEXT_TOKENS : coded_words ? TEXT_WORDS : TEXT_LAST;
        took = tokens ? size : by == TEXT_WORDS ? words : last;
        known = tokens ? t.n : l.n;
        free(t.p); free(l.p);
    }
    if (n < TK_FAR * 3 && fabs((double)size * 100 / least - TK_LAST) < 8) {      // too short for that window: then all of it tells
        const int other = codes->list >= 0 && words < last ? TEXT_WORDS : TEXT_LAST;
        const int64_t whole = text_whole(TEXT_TOKENS, codes, in, n, INT64_MAX);
        by = text_whole(other, codes, in, n, whole) < whole ? other : TEXT_TOKENS;
        took = by == TEXT_TOKENS ? size : other == TEXT_WORDS ? words : last;
    }
    if (took * 100 >= (by == TEXT_TOKENS ? enough : sorted * TK_PAYS)) return TEXT_NOT;
    // Tables of numbers learn their columns slowly, so they are compared on more, and once more where it's close: what comes near on
    // 64 KB may be far ahead by the end, or stay where it is.
    int R = 0;                                        // what separates the rows that did best
    double was = 0;                                   // what it took on half as much, as a part of what the others did
    for (int64_t h = TK_FAR;; h *= 2) {
        if (h > n) h = n;
        const uint8_t *const q = in + (n - h) / 2;
        const int ns = R ? 1 : separators(q, h, seps, 3);
        if (R) seps[0][0] = R;
        int64_t table = INT64_MAX;
        for (int i = 0; i < ns; i++) {
            int dup = 0;
            for (int j = 0; j < i; j++) dup |= seps[j][0] == seps[i][0];
            if (dup) continue;
            Buf a = {0};
            text_encode(q, h, seps[i][0], &a);
            if (a.n < table) { table = a.n; R = seps[i][0]; }
            if (h == n && table == a.n) keep(in, n, n, -R, a); else free(a.p);
        }
        if (!ns || (double)table > TK_AWAY * (double)took * (double)h / (double)coded) return by;     // far off already
        g_trial |= h < n && !OP_FOR(n);
        const int64_t whole = h == TK_FAR && known ? known : h == n ? text_whole(by, codes, in, n, table) : text_takes(by, codes, q, h);
        g_trial = before;
        const double now = (double)table / (double)whole;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: on %lld KB a table of numbers takes %.3f of that\n", (long long)h >> 10, now);
        if (h == TK_FAR) {
            if (now > TK_FIRST) return by;
            was = now;
            continue;
        }
        // Where a part hardly tells them apart, all of it has to (1 MB at most): one table was 0.98 of the others on 128 KB, and 1.11 of them in the end.
        if (now < 1 && now > 0.95 && h < n && h < 1 << 20) { h = (n < 1 << 20 ? n + 1 : 1 << 20) / 2; was = 0; continue; }
        if (now < 1) { g_given = (Found){.have = 1, .p = (Plan){PATH_TEXT, .R = R}, .cost = (double)table * 8 / (double)h}; return TEXT_NOT; }
        if (h == n) return by;
        // It learns more slowly. Where it's close, or catches up so fast that it may get ahead, more is tried: of 60 made-up tables, those that won
        // in the end needed no more than another step like the last one.
        if (h == 1 << 16 && now < TK_NEAR) { was = now; continue; }
        if (h == 1 << 16 && now >= TK_AWAY) was = 0;
        if (was > 0 && h < 1 << 18 && now - (was - now) < 1) { was = now; continue; }
        // Columns that follow from others are found from 2,048 rows on, and trials do without: then more is tried, and with them.
        int64_t lines = 1;
        for (int64_t i = 0; i < h; i++) lines += q[i] == R;
        const int64_t want = h / lines * 2300, H = want > n ? n : want < 1 << 17 ? 1 << 17 : want;
        const uint8_t *const p = in + (n - H) / 2;
        if (now * 100 > TK_DERIVED || h >= H || H > 1 << 18 || H > n || !text_derived(p, H, R)) return by;
        Buf t = {0};
        text_encode(p, H, R, &t);
        const double rival = (double)whole * (double)H / (double)h * 0.95;      // it gets somewhat better on more
        const int better = (double)t.n < rival;
        const double cost = (double)t.n * 8 / (double)H;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: with derived columns, on %lld KB it takes %.3f\n", (long long)H >> 10, (double)t.n / rival);
        free(t.p);
        if (!better) { g_like.n = 0; return by; }
        g_given = (Found){.have = 1, .p = (Plan){PATH_TEXT, .R = R}, .cost = cost};
        return TEXT_NOT;
    }
}
// Which list of words, and which bytes stand for them. For texts without any bytes from 128 on these are always the same, so that is only said: of a short text's 1,000 bytes, the 16 were 1.6%.
static void words_say(const EnCodes *codes, Buf *out) {
    uint8_t usual[16];
    en_usual(usual);
    const int is = !memcmp(codes->mask, usual, 16);
    put_u64(out, (uint64_t)(codes->list + (is ? EN_LISTS : 0)));
    if (!is) put(out, codes->mask, 16);
}
// Stores the text in one of these ways.
static void text_by(int by, const EnCodes *codes, const uint8_t *in, int64_t n, Buf *out) {
    if (by == TEXT_WORDS && !works(7 * (2 * n + 32))) by = TEXT_LAST;
    if (by == TEXT_TOKENS) {
        const int have = kept(in, n, by);
        Buf b = have ? g_kept.b : (Buf){0};
        const int64_t took = have ? g_kept.m : tokens_encode(in, n, &b);
        const int fits = works(took);                        // very many words take more than the 6 bytes for each byte that all paths may
        if (fits) { need(took); working(took); put_u64(out, PATH_TOKENS); put(out, b.p, b.n); }
        if (have) keep_none(); else free(b.p);
        if (fits) return;
        by = TEXT_LAST;
    }
    if (kept(in, n, by)) {
        if (by == TEXT_WORDS) { put_u64(out, PATH_WORDS); words_say(codes, out); put_u64(out, g_kept.m); working(g_kept.m + need_of(g_kept.m)); }
        put_u64(out, PATH_BWT); put_u64(out, READ_LAST);
        put(out, g_kept.b.p, g_kept.b.n);
        keep_none();
        return;
    }
    if (by == TEXT_WORDS) {
        uint8_t *t = malloc(2 * n + 32);
        int64_t covered;
        const int64_t m = en_encode_all(codes, in, n, t, &covered);
        if (m <= n) {                                        // else it would take more memory to restore than a block may. No file was seen for which that is so
            put_u64(out, PATH_WORDS); words_say(codes, out); put_u64(out, m);
            working(m + need_of(m));
            put_u64(out, PATH_BWT); put_u64(out, READ_LAST);
            mix_encode(t, m, 0, out);
            free(t);
            return;
        }
        free(t);
    }
    put_u64(out, PATH_BWT); put_u64(out, READ_LAST);
    mix_encode(in, n, 0, out);
}

// A byte that doesn't occur, for marks: a sign if there is one, or else one that isn't a sign of control; or -1.
static int free_byte(const uint8_t *in, int64_t n) {
    uint8_t is[256] = {0};
    for (int64_t i = 0; i < n; i++) is[in[i]] = 1;
    for (const char *c = "~^`|@#$%&*!?;=+"; *c; c++) if (!is[(uint8_t)*c]) return *c;
    for (int b = 255; b >= 128; b--) if (!is[b]) return b;
    return -1;
}
static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth);
static Known known_here(void) { return (Known){g_prose, g_piece, g_rest, g_film, g_films, g_over, g_held, g_hold_most, g_block, g_need}; }
static void know(Known k) {
    g_prose = k.prose; g_piece = k.piece; g_rest = k.rest; g_film = k.film; g_films = k.films;
    g_over = k.over; g_held = k.held; g_hold_most = k.most; g_block = k.block; g_need = k.need;
}
static int64_t long_takes(const LongRun *r, int way, const uint8_t *in, int64_t n) {
    Buf a = {0};
    if (r->list >= 0) { if (way) mix_encode(in, n, r->list, &a); else bwt_encode_raw(in, n, &a); }
    else if (way) text_by(r->text, r->codes, in, n, &a);
    else { const int before = g_no_tokens; g_no_tokens = 1; compress_body(in, n, &a, NULL, 0); g_no_tokens = before; }
    free(a.p);
    return a.n;
}
#ifdef TK_ALWAYS
#define TK_FORCED 1
#else
#define TK_FORCED 0
#endif
#ifndef LOOK_FIRST
#define LOOK_LITTLE 0.2
#define LOOK_FIRST 1.6
#define LOOK_LESS 0.7
#endif
#ifndef LOOK_LONG
#define LOOK_LONG 0.5
#endif
#ifndef LOOK_DRAWN
#define LOOK_DRAWN 0.7
#endif
#ifndef LOOK_ZSTD
#define LOOK_ZSTD 2.1
#endif
// ---------------------------------------------------------------- pictures of cosines
// Their codes are taken out of the data and coded anew. The rest is packed as if they had never been there.
static int cosines_encode(const uint8_t *in, int64_t n, Buf *out, int depth) {
    if (g_rest >> depth & 1) return 0;
    typedef struct { int64_t at, raw; } Seen;
    CsFinder f = cs_finder(n);
    CsNotes c;
    Buf rest = {0}, notes = {0};
    Seen *seen = NULL;
    int64_t found = 0, done = 0, raw = 0;
    for (int64_t from = 0; cs_find(&f, in, n, from, &c); from = c.at + c.raw) {
        int64_t same = 0;                                  // the same picture as one before?
        for (int64_t k = found; k-- > 0 && !same;) if (seen[k].raw == c.raw && !memcmp(in + seen[k].at, in + c.at, (size_t)c.raw)) same = found - k;
        if (c.groups > CS_ROOM / CS_ORDERS[c.order].n) continue;    // one limit for both sides, which doesn't go by the bytes: a large picture may be nearly empty
        const int64_t was = notes.n, takes = same ? 0 : cs_takes(&c, cs_bands(&c));
        if (g_held + n + takes > g_hold_most || !works(need_of(n) + n + takes)) continue;    // restoring wouldn't be allowed that much, see cosines_decode()
        int way = 0;
        put_u64(&notes, (uint64_t)(c.at - done));
        put_u64(&notes, (uint64_t)same);
        if (!same) {
            const int bands = cs_bands(&c);
            way = cs_way(&c, f.x.x, in + c.at);
            CsBand *const b = got(calloc((size_t)bands, sizeof *b));
            put_u64(&notes, (uint64_t)(c.order + CS_KINDS * c.passes)); put_u64(&notes, (uint64_t)c.groups); put_u64(&notes, (uint64_t)c.across);
            if (c.passes) {
                put_u64(&notes, (uint64_t)(c.cut[0] * 2 + c.cut[1]));
                int64_t at = c.at;
                for (int k = 0; k < c.passes; k++) {
                    const CsPass *const p = &c.pass[k];
                    put_u64(&notes, (uint64_t)(p->at - at)); put_u64(&notes, (uint64_t)(p->from * 64 + p->to)); put_u64(&notes, (uint64_t)(p->color * 2 + p->more));
                    put_u64(&notes, (uint64_t)p->back[0]); put_u64(&notes, (uint64_t)p->back[1]);
                    at = p->at + p->raw;
                }
            } else {
                put_u64(&notes, (uint64_t)c.every); put_u64(&notes, (uint64_t)c.spare);
                for (int k = 0; k < 4; k++) put_u64(&notes, (uint64_t)c.back[k]);
            }
            for (int k = 4; k < 6; k++) put_u64(&notes, (uint64_t)c.back[k]);
            put_u64(&notes, (uint64_t)(bands * 4 + way));
            need(n + takes);                               // the numbers, and once more for those of the band that is coded
            if (NEED_LEAST + g_held + n + takes > g_need) g_need = NEED_LEAST + g_held + n + takes;
            working(n + takes);
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1 && bands > 1)
            for (int k = 0; k < bands; k++) {
                cs_band(&b[k], &c, bands, k, way, f.x.x, in + c.at);
                coder_init_enc(&b[k].coder, b[k].c.groups * CS_ORDERS[c.order].n * 1200);
                cs_band_code(&b[k]);
                coder_finish(&b[k].coder);
                cs_band_done(&b[k]);
            }
            for (int k = 0; k < bands; k++) { put_u64(&notes, (uint64_t)b[k].coder.o); put(&notes, b[k].coder.out, (size_t)b[k].coder.o); free(b[k].coder.out); }
            free(b);
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  cosines at %lld: %lld groups, %lld in a row, order %d, %d passes, way %d, %lld -> %lld\n", (long long)c.at, (long long)c.groups, (long long)c.across, c.order, c.passes, way, (long long)c.raw, (long long)(notes.n - was));
        if (notes.n - was + 8 > c.raw - c.raw / 16) { notes.n = was; continue; }        // the usual way takes a twentieth off
        put(&rest, in + done, (size_t)(c.at - done));
        for (int k = 1; k < c.passes && !same; k++) { const int64_t end = c.pass[k - 1].at + c.pass[k - 1].raw; put(&rest, in + end, (size_t)(c.pass[k].at - end)); }      // what lies between them
        done = c.at + c.raw;
        if (!(found & (found + 1))) seen = got(realloc(seen, (size_t)(2 * found + 2) * sizeof *seen));
        seen[found++] = (Seen){c.at, c.raw};
        raw += c.raw;
    }
    cs_finder_done(&f); free(seen);
    if (raw * 1000 < n) found = 0;                         // to take them out shifts all that follows. 82 bytes of quiet sound that passed for a picture made the file 2.6 times as large
    if (found) {
        put(&rest, in + done, (size_t)(n - done));
        put_u64(out, PATH_COSINES);
        put_u64(out, (uint64_t)rest.n);
        Buf b = {0};
        g_rest |= 1 << depth;
        compress_inner(rest.p, rest.n, rest.n, &b, NULL, depth);
        g_rest &= ~(1 << depth);
        put_u64(out, (uint64_t)b.n); put(out, b.p, (size_t)b.n);
        put_u64(out, (uint64_t)found); put(out, notes.p, (size_t)notes.n);
        free(b.p);
    }
    free(rest.p); free(notes.p);
    return found > 0;
}
static void cosines_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    typedef struct { int64_t at, raw; } Seen;
    const int64_t left = get_in(r, 1, n), size = (int64_t)get_u64(r);
    Rd q = {get_bytes(r, size), size, 0};
    must(size > 0 && q.p[0] != PATH_COSINES);              // not one in the other for ever
    deeper();
    uint8_t *const rest = hold(left);
    decompress_body(&q, rest, left, depth);
    const int64_t found = get_in(r, 1, n / 64);
    Seen *const seen = got(malloc((size_t)found * sizeof *seen));
    int64_t at = 0, took = 0;
    for (int64_t i = 0; i < found; i++) {
        const int64_t gap = get_in(r, 0, left - took);
        must(gap <= n - at);
        memcpy(out + at, rest + took, (size_t)gap);
        at += gap; took += gap;
        const int64_t same = get_in(r, 0, i);
        if (same) {
            seen[i] = seen[i - same];
            must(seen[i].raw <= n - at);
            memcpy(out + at, out + seen[i].at, (size_t)seen[i].raw);
        } else {
            const int first = (int)get_in(r, 0, CS_KINDS * (CS_PASSES + 1) - 1);
            CsNotes c = {.at = at, .order = first % CS_KINDS, .passes = first / CS_KINDS};
            const CsOrder *const o = &CS_ORDERS[c.order];
            int64_t gaps[CS_PASSES] = {0};
            c.groups = get_in(r, 1, CS_ROOM / o->n); c.across = get_in(r, 2, CS_WIDEST);
            if (c.passes) {
                const int cut = (int)get_in(r, 0, 3);
                c.cut[0] = cut >> 1; c.cut[1] = cut & 1;
                must(c.order < CS_IN_PASSES && c.groups % c.across == 0 && c.cut[0] < o->wide && c.cut[1] < o->high);
                for (int k = 0; k < c.passes; k++) {
                    CsPass *const p = &c.pass[k];
                    gaps[k] = get_in(r, 0, k ? n : 0);
                    const int span = (int)get_in(r, 0, 4095), of = (int)get_in(r, 0, 7);
                    p->from = span >> 6; p->to = span & 63; p->color = of >> 1; p->more = of & 1;
                    must((p->color < o->colors || (!p->from && p->color == 3)) && (p->from ? p->from <= p->to : !p->to));
                    p->back[0] = get_in(r, 0, n); p->back[1] = get_in(r, 0, n);
                }
            } else {
                c.every = get_in(r, 0, c.groups); c.spare = (int)get_in(r, 0, 127);
                for (int k = 0; k < 4; k++) c.back[k] = get_in(r, 0, at);
            }
            for (int k = 4; k < 6; k++) { c.back[k] = get_in(r, 0, at); must(!c.back[k] || (c.back[k] >= 64 && !memchr(out + at - c.back[k], 0, 64))); }
            CsTable t[4];
            CsCodes codes;
            must(c.passes || cs_codes(out + at, at, &c, t, &codes));
            const int ways = (int)get_in(r, 4, 4 * (cs_down(&c) < CS_BANDS ? cs_down(&c) : CS_BANDS) + 3), bands = ways >> 2, way = ways & 3;
            if (way & 1) dw_tables();
            must(cs_takes(&c, bands) <= g_hold_most - g_held);      // nothing else is held meanwhile
            CsBand *const b = got(calloc((size_t)bands, sizeof *b));
            int16_t *const x = got(malloc((size_t)(c.groups * o->n) * 64 * sizeof *x));
            const uint8_t *from[CS_BANDS];
            int64_t long_[CS_BANDS];
            for (int k = 0; k < bands; k++) { long_[k] = (int64_t)get_u64(r); from[k] = get_bytes(r, long_[k]); }
            const int64_t one = cs_band_takes(&c, bands), side = one <= NEED_THREAD ? g_threads : 1 + (g_threads - 1) * (int64_t)NEED_THREAD / one;        // each more takes what is counted for a thread
#pragma omp parallel for num_threads((int)side) schedule(dynamic, 1) if (side > 1 && bands > 1)
            for (int k = 0; k < bands; k++) {
                cs_band(&b[k], &c, bands, k, way, x, out + at);
                coder_init_dec(&b[k].coder, from[k], long_[k]);
                cs_band_code(&b[k]);
                cs_band_done(&b[k]);
            }
            int bad = 0;
            for (int k = 0; k < bands; k++) bad |= b[k].bad;
            must(!bad);
            free(b);
            int64_t end = at;
            if (!c.passes) {
                const int64_t raw = cs_write(out + at, n - at, &codes, x, c.groups, c.every, c.spare);
                must(raw > 0);
                end += raw;
            } else for (int k = 0; k < c.passes; k++) {
                must(gaps[k] <= left - took && gaps[k] <= n - end);
                memcpy(out + end, rest + took, (size_t)gaps[k]);
                end += gaps[k]; took += gaps[k];
                must(cp_tables(out + end, end, &c, k, t));
                const int64_t raw = cp_write(out + end, n - end, &c, k, t, x);
                must(raw > 0);
                end += raw;
            }
            seen[i] = (Seen){at, end - at};
            free(x);
        }
        at += seen[i].raw;
    }
    must(left - took == n - at);
    memcpy(out + at, rest + took, (size_t)(n - at));
    free(seen); free(rest);
    g_nested--;
}
// ---------------------------------------------------------------- pictures of points
// Pictures of black and white points (points.h) are taken out of the data and coded by themselves. The rest is packed first, and tells most of where they were and how large.
enum { POINTS_REST = 16 };                              // bit d + 16 of g_rest: what is packed at depth d is what a search for these left
static int points_encode(const uint8_t *in, int64_t n, Buf *out, int depth) {
    if (n < 256 || g_rest >> (POINTS_REST + depth) & 1) return 0;
    PtList l = pt_find(in, n);
    int64_t raw = 0, done = 0, loose = 0;
    for (int64_t i = 0; i < l.n; i++) { raw += l.p[i].raw; if (l.p[i].kind < PT_FAX) loose += l.p[i].same ? 0 : l.p[i].raw; }
    if (raw * 1000 < n || raw < 64 || g_held + 2 * n + 4096 > g_hold_most) { free(l.p); return 0; }     // to take them out shifts all that follows
    Buf rest = {0}, notes = {0}, coded = {0}, plain = {0};
    for (int64_t i = 0; i < l.n; i++) {
        put(&rest, in + done, (size_t)(l.p[i].at - done));
        done = l.p[i].at + l.p[i].raw;
        if (l.p[i].kind < PT_FAX && !l.p[i].same && plain.n < 1 << 16) put(&plain, in + l.p[i].at, (size_t)l.p[i].raw);
    }
    put(&rest, in + done, (size_t)(n - done));
    // The parts: each has about as many points, and a predictor of its own.
    int64_t *const first = got(malloc((size_t)(l.rows / PT_PART + 2) * sizeof *first));
    int64_t parts = 0, rows = PT_PART;
    for (int64_t i = 0; i < l.n; i++) { if (rows >= PT_PART) { first[parts++] = i; rows = 0; } if (!l.p[i].same) rows += (int64_t)pt_wide(l.p[i].w) * l.p[i].h; }
    first[parts] = l.n;
    Coder *const c = got(calloc((size_t)parts, sizeof *c));
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1 && parts > 1)
    for (int64_t k = 0; k < parts; k++) {
        coder_init_enc(&c[k], 1 << 16);
        int64_t all = 0;
        for (int64_t i = first[k]; i < first[k + 1]; i++) if (!l.p[i].same) all += (int64_t)pt_wide(l.p[i].w) * l.p[i].h;
        PtCoder q = pt_coder(all);
        for (int64_t i = first[k]; i < first[k + 1]; i++) if (!l.p[i].same) pt_code(&q, &c[k], &l.p[i], (uint8_t *)in + l.p[i].at, n - l.p[i].at);
        pt_coder_done(&q);
        coder_finish(&c[k]);
    }
    int64_t size = 0;
    for (int64_t k = 0; k < parts; k++) size += c[k].o;
    // Packed rows take a twentieth less than they are with other data, and rows of bits what their last bytes tell.
    int64_t usual = (raw - loose) * 94 / 100;
    if (plain.n) { Buf t = {0}; mix_encode(plain.p, plain.n, 0, &t); usual += (int64_t)((double)t.n * (double)loose / (double)plain.n); free(t.p); }
    const int pays = size * 100 < usual * 97 && (usual - size) * 1024 > n;
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "points: %lld pictures of %lld bytes, %lld of rows, %lld parts -> %lld, else about %lld\n", (long long)l.n, (long long)raw, (long long)l.rows, (long long)parts, (long long)size, (long long)usual);
    if (pays) {
        PtNotes *const t = got(malloc(sizeof *t));
        Coder h;
        coder_init_enc(&h, 1 << 12);
        pt_notes(t);
        for (int64_t i = 0, gone = 0; i < l.n; i++) { PtPicture x = l.p[i]; x.at -= gone; gone += x.raw; pt_note(t, &h, &x, i, rest.p, rest.n); }
        coder_finish(&h);
        free(t);
        put_u64(out, PATH_POINTS); put_u64(out, (uint64_t)rest.n);
        Buf b = {0};
        g_rest |= 1 << (POINTS_REST + depth);
        compress_inner(rest.p, rest.n, rest.n, &b, NULL, depth);
        g_rest &= ~(1 << (POINTS_REST + depth));
        put_u64(out, (uint64_t)b.n); put(out, b.p, (size_t)b.n);
        free(b.p);
        put_u64(out, (uint64_t)l.n); put_u64(out, (uint64_t)h.o); put(out, h.out, (size_t)h.o);
        free(h.out);
        for (int64_t k = 0; k < parts; k++) {
            int64_t all = 0;
            for (int64_t i = first[k]; i < first[k + 1]; i++) all += l.p[i].raw;
            put_u64(out, (uint64_t)all); put_u64(out, (uint64_t)c[k].o);
        }
        for (int64_t k = 0; k < parts; k++) put(out, c[k].out, (size_t)c[k].o);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "points: notes of %lld\n", (long long)h.o);
    }
    for (int64_t k = 0; k < parts; k++) free(c[k].out);
    free(c); free(first); free(rest.p); free(notes.p); free(coded.p); free(plain.p); free(l.p);
    return pays;
}
static void points_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int64_t left = get_in(r, 0, n), size = (int64_t)get_u64(r);
    Rd q = {get_bytes(r, size), size, 0};
    must(size > 0 && q.p[0] != PATH_POINTS);               // not one in the other for ever
    deeper();
    uint8_t *const rest = hold(left);
    if (left) decompress_body(&q, rest, left, depth);
    const int64_t found = get_in(r, 1, n / 8 + 1);
    PtPicture *const p = got(calloc((size_t)found, sizeof *p));
    PtNotes *const t = got(malloc(sizeof *t));
    Coder h;
    const int64_t noted = (int64_t)get_u64(r);
    coder_init_dec(&h, get_bytes(r, noted), noted);
    pt_notes(t);
    typedef struct { int64_t first, end, at, raw, size, rows; const uint8_t *from; int bad; } Part;
    Part *x = NULL;
    int64_t all = 0, parts = 0, rows = PT_PART;
    for (int64_t i = 0; i < found; i++) {
        if (rows >= PT_PART) {
            if (!(parts & (parts + 1))) x = got(realloc(x, (size_t)(2 * parts + 2) * sizeof *x));
            x[parts++] = (Part){.first = i};
            rows = 0;
        }
        pt_note(t, &h, &p[i], i, rest, left);
        must(!coder_over(&h));
        x[parts - 1].end = i + 1;
        if (!p[i].same) { const int64_t more = (int64_t)pt_wide(p[i].w) * p[i].h; rows += more; all += more; must(all <= pt_most_rows(n)); }
        x[parts - 1].rows = rows;
    }
    free(t);
    int64_t gone = 0;
    for (int64_t k = 0; k < parts; k++) { x[k].raw = get_in(r, 0, n - left - gone); x[k].size = (int64_t)get_u64(r); x[k].at = gone; gone += x[k].raw; }
    must(gone == n - left);
    for (int64_t k = 0; k < parts; k++) x[k].from = get_bytes(r, x[k].size);
    // A picture is as much further on in the data than in the rest as all pictures before it take. How much that is, each part knows of those before it, and finds of its own.
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1 && parts > 1)
    for (int64_t k = 0; k < parts; k++) {
        Coder c;
        coder_init_dec(&c, x[k].from, x[k].size);
        PtCoder w = pt_coder(x[k].rows);
        int64_t done = 0;
        for (int64_t i = x[k].first; i < x[k].end && !x[k].bad; i++) {
            const int64_t most = x[k].raw - done;
            p[i].at += x[k].at + done;
            const int64_t raw = p[i].same ? p[i].raw : pt_code(&w, &c, &p[i], out + p[i].at, most);
            if (raw < 0 || raw > most) { x[k].bad = 1; break; }
            p[i].raw = raw;
            done += raw;
        }
        if (done != x[k].raw) x[k].bad = 1;
        pt_coder_done(&w);
    }
    for (int64_t k = 0; k < parts; k++) must(!x[k].bad);
    int64_t at = 0, took = 0;
    for (int64_t i = 0; i < found; i++) {
        memcpy(out + at, rest + took, (size_t)(p[i].at - at));
        took += p[i].at - at;
        if (p[i].same) { const PtPicture *const o = &p[i - p[i].same]; must(o->raw == p[i].raw); memcpy(out + p[i].at, out + o->at, (size_t)o->raw); }
        at = p[i].at + p[i].raw;
    }
    memcpy(out + at, rest + took, (size_t)(n - at));
    free(x); free(p); free(rest);
    g_nested--;
}
// Pictures, streams of bzip2 and of deflate, opened: returns 0 if there are none, or if the data takes less as it is.
static int packed_encode(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth, int may_end) {
    const int64_t start = out->n;
    for (int kind = 0; kind < 3; kind++) {
        const int ok = !kind ? cosines_encode(in, n, out, depth) : kind == 1 ? bz_encode(in, n, out, depth, may_end) : open_encode(in, n, out, depth, may_end);
        if (ok && (!kind || out->n - start <= (g_ends ? g_ends : n))) {
            if (chosen) *chosen = (Plan){(int[]){PATH_COSINES, PATH_SORTED, PATH_OPEN}[kind]};
            return 1;
        }
        out->n = start; g_ends = 0;
    }
    return 0;
}
// Vectors of length 1 without their last number. The rest of the data is packed as if they had never been any. Returns 0 if there are none.
static __thread int g_looked;                            // for which of them the data of the next call to compress_layer has been searched: 1 vectors, 2 also triangles
static int vectors_encode(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
    if (!works(2 * n + (int64_t)(UV_RUNS * sizeof(UvRun)))) return 0;
    const int64_t start = out->n;
    UvRun *const r = got(malloc(UV_RUNS * sizeof *r));
    const int count = uv_find(in, n, r);
    if (count) {
        uint8_t *const t = got(malloc((size_t)n + 32));
        memcpy(t, in, (size_t)n);
        put_u64(out, PATH_VECTORS);
        put_u64(out, (uint64_t)count);
        int64_t from = 0;
        for (int i = 0; i < count; i++) {
            uv_run(t, &r[i], 0);
            put_u64(out, (uint64_t)(r[i].at - from)); put_u64(out, (uint64_t)r[i].count); put_u64(out, (uint64_t)(r[i].step * 4 + r[i].k - 1));
            from = r[i].at;
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "vectors: %lld of %d numbers from %lld on, one every %d bytes\n", (long long)r[i].count, r[i].k, (long long)r[i].at, r[i].step);
        }
        g_known.n = 0;
        g_looked = 1;
        compress_inner(t, n, n, out, chosen, depth);
        free(t);
    }
    free(r);
    if (out->n - start > n) out->n = start;                 // undone
    return out->n > start;
}
// Does a window of the list take less as triangles than as it is? Records of 16-bit numbers can look as if they shared edges, since some fields come back in the next one. In 9,000 files of a
// system there were 6 real lists, which took up to 0.57 of what they took before, and 47 others, which took 1.2 and more.
static int corners_pay(const uint8_t *in, const CnRun *r, const uint8_t *code, const uint8_t *far) {
    enum { WINDOW = 1024 };
    const int64_t w = least(r->count, WINDOW), from = (r->count - w) / 2;
    const int before = g_trial;
    int64_t skip = 0, len = 0;
    for (int64_t j = 0; j < 3 * (from + w); j++) *(j < 3 * from ? &skip : &len) += code[j] < CN_FAR ? 0 : code[j] == 255 ? 4 : 2;
    Buf raw = {0}, tri = {0};
    g_trial = 1;
    mix_encode(in + r->at + from * r->step, w * r->step, LN_TABLES, &raw);
    mix_encode(code + 3 * from, 3 * w, LN_TABLES, &tri);
    if (len) mix_encode(far + skip, len, LN_TABLES, &tri);
    g_trial = before;
    free(raw.p); free(tri.p);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "triangles: %lld from %lld on, one every %d bytes, with %u corners, take %.3f in a window\n", (long long)r->count, (long long)r->at, r->step, r->size, (double)tri.n / (double)raw.n);
    return tri.n * 5 < raw.n * 4;
}
// Lists of triangles, by the edges that they share. Returns 0 if there are none.
static int corners_encode(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
    if (n < 1024 || looks_like_text(in, n)) return 0;
    const int64_t start = out->n;
    CnRun *const r = got(malloc(CN_RUNS * sizeof *r));
    int count = cn_find(in, n, r);
    int64_t size = 0, from = 0, corners = 0;
    for (int i = 0; i < count; i++) { if (r[i].size > size) size = r[i].size; corners += 3 * r[i].count; }
    size *= sizeof(CnVertex);
    if (count && works(size + need_of(n) + n + 5 * corners)) {
        uint8_t *const rest = got(malloc((size_t)n + 32)), *const code = got(malloc((size_t)corners + 32)), *const far = got(malloc((size_t)corners * 4 + 32));
        CnState s = {.v = got(calloc((size_t)size, 1))};
        CnBytes y = {code, far, code + corners, far + 4 * corners};
        uint8_t *to = rest;
        int kept = 0;
        for (int i = 0; i < count; i++) {
            const CnBytes was = y;
            must(cn_run((uint8_t *)in, &r[i], &s, &y, 0, NULL));   // which it only reads then
            if (corners_pay(in, &r[i], was.code, was.far)) r[kept++] = r[i]; else y = was;
        }
        free(s.v);
        count = kept; corners = y.code - code; size = 0;
        for (int i = 0; i < count; i++) size = size > (int64_t)(r[i].size * sizeof(CnVertex)) ? size : (int64_t)(r[i].size * sizeof(CnVertex));
        if (count) { put_u64(out, PATH_CORNERS); put_u64(out, (uint64_t)count); }
        for (int i = 0; i < count; i++) {
            const CnRun *const v = &r[i];
            memcpy(to, in + from, (size_t)(v->at - from)); to += v->at - from;
            for (int64_t k = 1; k < v->count; k++) for (int j = 3 * v->wide; j < v->step; j++) *to++ = in[v->at + (k - 1) * v->step + j];
            put_u64(out, (uint64_t)(v->at - from)); put_u64(out, (uint64_t)v->count); put_u64(out, v->size); put_u64(out, (uint64_t)(v->wide / 2 * 8 + v->step - 3 * v->wide));
            from = cn_end(v);
        }
        memcpy(to, in + from, (size_t)(n - from)); to += n - from;
        const int64_t m[3] = {corners, y.far - far, to - rest}, held = size + corners + m[1];
        if (count) put_u64(out, (uint64_t)m[1]);
        const uint8_t *const part[3] = {code, far, rest};
        for (int k = 0; k < 3 && count; k++) if (m[k]) {
            const int64_t before = out->n;
            g_known.n = 0; g_looked = 2;
            compress_inner(part[k], m[k], held, out, k < 2 ? NULL : chosen, k < 2 ? depth + 1 : depth);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "triangles: %s, %lld -> %lld\n", k == 2 ? "the rest" : k ? "far ones" : "corners", (long long)m[k], (long long)(out->n - before));
        }
        free(rest); free(code); free(far);
    }
    free(r);
    if (out->n - start > n) out->n = start;                 // undone
    return out->n > start;
}
// Numbers in text by the rules of their places, see counters.h, if a window gets smaller that way.
#ifndef NF_LEAST
#define NF_LEAST 1024
#endif
#ifndef NF_TRIAL
#define NF_TRIAL (1 << 16)
#endif
static int64_t counters_takes(const uint8_t *d, int64_t n, int *way) {      // by the way that is given, or by the better one of both
    if (*way) return text_takes(*way, NULL, d, n);
    const int64_t a = text_takes(TEXT_LAST, NULL, d, n), b = text_takes(TEXT_TOKENS, NULL, d, n);
    *way = a < b ? TEXT_LAST : TEXT_TOKENS;
    return a < b ? a : b;
}
static int counters_encode(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
    NfRules all[NF_KINDS];
    double takes[NF_KINDS], saves[NF_KINDS];
    if (n < NF_LEAST || !nf_find(in, n, all, takes, saves)) return 0;
    int on[NF_KINDS];
    double least = 0;
    for (int k = 0; k < NF_KINDS; k++) if (all[k].rules && (!least || takes[k] < least)) least = takes[k];
    for (int k = 0; k < NF_KINDS; k++) on[k] = all[k].rules && takes[k] <= 1.4 * least;     // what is close is tried
    NfState *const s = got(malloc(sizeof *s));
    uint8_t *const t = got(malloc((size_t)n + 64));
    // Long text shows in its first part what it takes to learn the numbers, and further on what comes after that. If those leave a doubt, two other parts are asked.
    const int many = n > NF_TRIAL ? 2 : 1;
    int64_t W = n > NF_TRIAL ? NF_TRIAL / 2 : n, seen = 0, m = -1, had = 0, has[NF_KINDS] = {0};
    int by = 0, good = 0, way = 0;
    const int trial = g_trial;
    g_trial = 1;
    for (int k = 0; k < many; k++, W = NF_TRIAL) {
        const int64_t half = W / 2;
        const uint8_t *q = in;
        uint8_t *parts = NULL;
        if (W < n) {
            int64_t at[2] = {k ? n / 4 : 0, k ? n - half : n / 2};
            q = parts = got(malloc((size_t)W));
            for (int j = 0; j < 2; j++) {
                for (int i = 0; at[j] && i < 4096 && at[j] + half < n && in[at[j] - 1] != '\n'; i++) at[j]++;      // from the start of a line, if one is near
                memcpy(parts + j * half, in + at[j], (size_t)half);
            }
        }
        had += counters_takes(q, W, &way);
        for (int left = NF_KINDS; left--;) {            // what seems best goes first. If it is far off, the others don't get a try
            int w = -1;
            for (int j = 0; j < NF_KINDS; j++) if (on[j] == 1 && (w < 0 || takes[j] < takes[w])) w = j;
            if (w < 0) break;
            on[w] = 2;
            m = nf_encode(&all[w], s, q, W, t);
            int other = saves[w] > 0.5 ? TEXT_NOT : way;    // where most of the numbers go, it may be another way that suits the rest
            if (m > 0) has[w] += counters_takes(t, m, &other) + 5 * all[w].rules * W / n; else on[w] = 0;
            if (on[w] && has[w] * 100 > had * 102) for (int j = 0; j < NF_KINDS; j++) if (on[j] == 1) on[j] = 0;
        }
        free(parts);
        by = 0;
        for (int w = 1; w < NF_KINDS; w++) if (on[w] && (!on[by] || has[w] < has[by])) by = w;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "numbers by place: %d rules %s, a window of %lld had %lld, has %lld\n", all[by].rules, by == NF_LINES ? "in lines" : by == NF_BYTES ? "by two bytes" : "by words", (long long)(seen += W), (long long)had, (long long)has[by]);
        good = on[by] && has[by] * 1000 < had * (many > 1 ? 975 : 990);
        if (!on[by] || has[by] * 100 < had * 94 || has[by] * 100 > had * 99) break;      // from here on the other parts never changed it
        for (int w = 0; w < NF_KINDS; w++) on[w] = on[w] && w == by;
    }
    g_trial = trial;
    const NfRules *const r = &all[by];
    if (good) { m = nf_encode(r, s, in, n, t); good = m > 0; }
    free(s);
    if (good) {
        put_u64(out, PATH_COUNTERS); put_u64(out, (uint64_t)(NF_KINDS * r->rules + r->kind)); put_u64(out, (uint64_t)r->mark); put_u64(out, (uint64_t)r->minus); put_u64(out, (uint64_t)m);
        for (int k = 0; k < r->rules; k++) { const uint32_t key = r->rule[k].key; put(out, (const uint8_t[]){(uint8_t)(key >> 24), (uint8_t)(key >> 16), (uint8_t)(key >> 8), (uint8_t)key, r->rule[k].op}, 5); }
        g_no_counters = 1;
        compress_inner(t, m, m, out, chosen, depth);
        g_no_counters = 0;
    }
    free(t);
    return good;
}
static int picture_as_film(const uint8_t *in, int64_t n, GridCfg g, double promise, Buf *out, int depth);
static int picture_of_ranks(const uint8_t *in, int64_t n, const Ranks *k, const uint8_t *t, int64_t m, GridCfg g, double promise, Buf *out, int depth);
// A picture of numbers whose sign was taken out, if it isn't a film of several frames: as one frame, or as any picture
typedef struct { Found is; Plan *chosen; } Torn;
static void torn_usual(const uint8_t *in, int64_t n, Buf *out, int depth, const void *more) {
    const Torn *const t = more;
    const int64_t start = out->n;
    const int film = picture_as_film(in, n, t->is.p.grid, t->is.cost, out, depth);
    if (film && t->chosen) *t->chosen = (Plan){PATH_VIDEO};
    if (film == 1) return;
    Buf b = {0};
    Plan p;
    g_given = t->is;
    compress_inner(in, n, 0, &b, &p, depth);
    if (!film || b.n < out->n - start) { out->n = start; put(out, b.p, b.n); if (t->chosen) *t->chosen = p; }
    free(b.p);
}
static void compress_layer(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
    g_picture.p = NULL;                                   // other data may have been at the same place
    const int looked = g_looked;
    g_looked = 0;
    const int may_end = g_may_end;
    g_may_end = 0;
    if (depth < 3 && !layers_fit(n)) depth = 3;
    if (depth < 2 && !g_no_tokens && points_encode(in, n, out, depth)) {
        if (chosen) *chosen = (Plan){PATH_POINTS};
        return;
    }
    if (depth < 2 && !g_no_tokens && !g_no_decimals && spelled_encode(in, n, out)) {
        if (chosen) *chosen = (Plan){PATH_SPELLED};
        return;
    }
    if (depth < 2 && few_encode(in, n, out)) {       // before the trials for text, which such data can do without
        if (chosen) *chosen = (Plan){PATH_FEW};
        return;
    }
    if (!g_trial && !g_prose && n >= PX_LEAST && !looks_like_text(in, n)) {     // a table of digits has few different bytes, too, but it takes 6 to 14% less in other ways
        // A picture of few colors. All the ways below would take five times as long as this one, and of 57 pictures where it came to less than half of what zstd takes at its fastest,
        // they only did better on 2, by 133 bytes of 336,464. Otherwise it is asked again after them.
        Buf b = {0};
        Plan p;
        const int good = asked_beats(in, n, n, &b, &p) && b.n * 2 < quick_size(in, n);
        if (good) { put(out, b.p, b.n); if (chosen) *chosen = p; }
        free(b.p);
        if (good) return;
    }
    DcWay way;
    if (depth < 2 && !g_no_tokens && !g_no_decimals && dc_find(in, n, &way)) {     // numbers with digits that say nothing
        const int mark = free_byte(in, n);
        if (mark >= 0) {
            uint8_t *const t = got(malloc((size_t)n * 2 + DC_ROOM));
            const int64_t m = dc_shorten(in, n, way, (uint8_t)mark, t);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "decimals: form %d, %s marked, %lld -> %lld\n", way.code, way.marks ? "these" : "others", (long long)n, (long long)m);
            if (m < n) {
                put_u64(out, PATH_DECIMALS);
                put_u64(out, (uint64_t)(way.code * 2 + way.marks));
                put_u64(out, (uint64_t)mark);
                put_u64(out, (uint64_t)m);
                g_no_decimals = 1;
                compress_inner(t, m, m, out, chosen, depth);
                g_no_decimals = 0;
                free(t);
                return;
            }
            free(t);
        }
    }
    EnCodes codes = {0};
    // What is packed within a text is opened first: with a picture of 57 KB in 5.8 MB, the ways for text took all of it, and 25% more.
    if (depth < 2 && !g_no_tokens && text_with_noise(in, n) && packed_encode(in, n, out, chosen, depth, may_end)) return;
    if (depth < 2 && !g_no_tokens && !g_no_counters && counters_encode(in, n, out, chosen, depth)) return;
    int text = depth < 2 && !g_no_tokens ? text_best(in, n, &codes) : TEXT_NOT;
    if (text && n >= LN_LONGDATA && long_share(&(LongRun){in, n, -1, text, &codes}) < 1) text = TEXT_NOT;
    if (text) {
        // Short text: all could be tried in full, but most of it never wins. Tokens and tables pay where many bytes are digits, and what follows
        // below for text without numbers only where a program wrapped the lines. There it does better than the ways here.
        int skip = 1 << TEXT_ALL, rest = 1;
        if (text == TEXT_ALL && n >= 512) {
            int64_t digits = 0;
            for (int64_t i = 0; i < n; i++) digits += (uint8_t)(in[i] - '0') < 10;
            if (digits * 7 < n) {
                WrRule w[(1 << 16) / WR_PART + 1];
                int mark;
                skip |= 1 << TEXT_TOKENS;
                rest = n >= 4096 && n <= 1 << 16 && wr_find(in, n, w, &mark);
                if (rest) skip |= 1 << TEXT_LAST | 1 << TEXT_WORDS;
            }
            if (codes.list >= 0 && n > 3 << 13 && !(skip >> TEXT_WORDS & 1)) {     // with codes for words, or without: a window tells
                const int64_t W = 1 << 13;
                Buf l = {0}, e = {0};
                mix_encode(in + (n - W) / 2, W, 0, &l); words_last(&codes, in + (n - W) / 2, W, &e);
                skip |= 1 << (l.n < e.n ? TEXT_WORDS : TEXT_LAST);
                free(l.p); free(e.p);
            }
        }
        Buf best = {0};
        for (int by = TEXT_TOKENS; by <= TEXT_WORDS; by++) {
            if (text == TEXT_ALL ? (by == TEXT_WORDS && codes.list < 0) || (skip >> by & 1) : by != text) continue;
            Buf t = {0};
            g_most = best.n ? best.n : INT64_MAX;
            text_by(by, &codes, in, n, &t);
            g_most = INT64_MAX;
            if (!best.n || t.n < best.n) { free(best.p); best = t; } else free(t.p);
        }
        if (!best.n) { g_no_tokens = 1; compress_body(in, n, out, chosen, depth); g_no_tokens = 0; return; }
        const Plan is = {best.p[0]};
        if (text != TEXT_ALL ? best.n < n / 2 || TK_FORCED : !rest && best.n < n - n / 8) {
            put(out, best.p, best.n);
            free(best.p);
            if (chosen) *chosen = is;
            return;
        }
        const int64_t from = out->n;
        g_no_tokens = 1;
        compress_body(in, n, out, chosen, depth);
        g_no_tokens = 0;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "text: %lld, else %lld\n", (long long)best.n, (long long)(out->n - from));
        if (best.n * 1000 < (out->n - from) * (n < TIE_FROM ? 1000 : 985)) {    // these take longer to decode, so a tie goes to the others. In a few KB that is no time
            out->n = from;
            put(out, best.p, best.n);
            if (chosen) *chosen = is;
        }
        free(best.p);
        return;
    }
    const int64_t start = out->n;
    Found as_is = g_given, other = {.have = 0};
    g_given.have = 0;
    if (depth > 1 && few_encode(in, n, out)) {
        if (chosen) *chosen = (Plan){PATH_FEW};
        return;
    }
    const uint8_t *const as_given = in;               // what is stored if nothing helps, whatever has been done to it by then
    const int bits_out = g_no_bits, turn_out = g_no_turn;
    g_no_bits = g_no_turn = 0;                        // for this call only
    if (!bits_out && bits_encode(in, n, out)) {
        if (chosen) *chosen = (Plan){PATH_BITS};
        if (!g_trial && n <= 1 << 16) {                 // on 513 KB of a fax the first look was good, and all of it wasn't
            Buf b = {0};
            Plan p;
            const int wins = mix_beats(in, n, out->n - start, 1, &b, &p);
            if (wins) { out->n = start; put(out, b.p, b.n); if (chosen) *chosen = p; }
            free(b.p);
            if (wins) return;
        }
        if (depth >= 2 || n < 4096) return;
        // A table of numbers looks like rows of bits too. If the trials call for a predictor of numbers, it has to lose for real.
        const int64_t bits = out->n - start;
        Turn t;
        uint8_t *u = NULL;
        g_known.np = byte_periods(in, n, g_known.p, 6);
        g_known.n = n;
        int again = turn_pays(in, n, &u, &t, &as_is, &other);
        free(u);
        if (!as_is.have) { as_is.p = analyze(in, n); as_is.cost = g_best_cost; as_is.have = 1; }
        const int path = as_is.p.path;
        again |= path != PATH_BWT && path != PATH_BYTES && path != PATH_TEXT && as_is.cost * (double)n / 8 < 1.5 * (double)bits;
        g_known.n = 0;
        if (again) {
            Buf b = {0};
            Plan p;
            g_no_bits = 1;
            g_given = as_is;
            compress_body(in, n, &b, &p, depth);
            if (b.n < bits) {
                out->n = start;
                put(out, b.p, b.n);
                if (chosen) *chosen = p;
            }
            free(b.p);
        }
        return;
    }
    if (depth < 2 && cosines_encode(in, n, out, depth)) {
        if (chosen) *chosen = (Plan){PATH_COSINES};
        return;
    }
    const int64_t uncut = may_end && !g_whole && (g_cuts = cu_apart(in, n, g_cut, cu_find(in, n, g_cut))) ? g_cut[0] : 0;
    if (uncut) n = uncut;                                    // the first piece, which goes on below, and the rest later
    if (depth < 2 && bz_encode(in, n, out, depth, may_end)) {
        if (out->n - start <= (g_ends ? g_ends : n)) {
            if (uncut && !g_ends) g_ends = uncut;
            if (chosen) *chosen = (Plan){PATH_SORTED};
            return;
        }
        out->n = start; g_ends = 0;
    }
    if (depth < 2 && open_encode(in, n, out, depth, may_end)) {
        if (out->n - start <= (g_ends ? g_ends : n)) {
            if (uncut && !g_ends) g_ends = uncut;
            if (chosen) *chosen = (Plan){PATH_OPEN};
            return;
        }
        out->n = start;   // undone for nothing: as it was is smaller
    }
    if (may_end) g_ends = uncut;
    if (depth < 2 && looked < 1 && !as_is.have && vectors_encode(in, n, out, chosen, depth)) return;
    if (depth < 2 && looked < 2 && !as_is.have && corners_encode(in, n, out, chosen, depth)) return;
    {   // records that say how long they are, if that is well below an estimate of the bwt path
        Buf b = {0};
        double guess = 0;
        if (depth < 2 && !g_no_chain && ch_encode(in, n, &b, &guess)) {
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "chain: %lld bytes, against about %.0f\n", (long long)b.n, guess);
            int wins = b.n < guess * CH_WINS;
            if (wins && guess < n / 4) {   // the estimate is of windows, and data that repeats this much does better as a whole
                Buf w = {0};
                const Plan p = analyze(in, n);
                g_most = b.n;
                encode_plan(in, n, p, &w);
                g_most = INT64_MAX;
                wins = b.n < w.n;
                if (!wins) {
                    put(out, w.p, w.n);
                    if (chosen) *chosen = p;
                    free(w.p); free(b.p);
                    return;
                }
                free(w.p);
            }
            Buf w = {0};
            Plan p;
            if (wins && mix_beats(in, n, b.n, 1, &w, &p)) {       // then such records explain little, and something else may explain more: in floats some bytes look like lengths
                Buf o = {0};
                Plan q;
                g_no_chain = 1;
                compress_inner(in, n, n, &o, &q, depth);
                g_no_chain = 0;
                const int other = o.n < w.n;
                put(out, other ? o.p : w.p, other ? o.n : w.n);
                if (chosen) *chosen = other ? q : p;
                free(o.p); free(w.p); free(b.p);
                return;
            }
            free(w.p);
            if (wins) {
                put_u64(out, PATH_CHAIN);
                put(out, b.p, b.n);
                free(b.p);
                if (chosen) *chosen = (Plan){PATH_CHAIN};
                return;
            }
        }
        free(b.p);
    }
    const int table = as_is.have && as_is.p.path == PATH_TEXT;          // that was compared with what follows, or with better
    if (depth < 2 && n >= 4096 && !table && !mostly_digits(in, n)) {   // text wrapped to a width: rows of a table may be about as long as each other
        WrRule *w = malloc(sizeof *w * wr_parts(n));
        int mark;
        const int yes = wr_find(in, n, w, &mark);
        if (yes) {
            uint8_t *t = malloc(n + 1);
            const int64_t m = wr_take(w, mark, in, n, t);
            put_u64(out, PATH_WRAP);
            put_u64(out, mark); put_u64(out, m);
            put(out, (const uint8_t *)w, 2 * wr_parts(n));
            g_prose = 1;
            compress_inner(t, m, m, out, chosen, 2);
            g_prose = 0;
            free(t);
            if (out->n - start > n + 1) {
                out->n = start;
                if (chosen) *chosen = (Plan){PATH_STORE};
                encode_plan(in, n, (Plan){PATH_STORE}, out);
            }
        }
        free(w);
        if (yes) return;
    }
    if (depth < 3 && n >= 1024 && !table) {   // common words as codes
        EnCodes c = {0};
        int64_t m[EN_LISTS] = {0}, got = 0;
        uint8_t *t[EN_LISTS] = {0};
        int text = n <= 1 << 16;
        if (!text) {                                  // words at all? The codes don't matter for that
            enum { PLACE = 2048 };
            uint8_t u[2 * PLACE + 32];
            int64_t g, sum = 0;
            for (c.list = 0; c.list < EN_LISTS; c.list++) for (int k = 0; k < 8; k++) { en_encode(&c, in + (n - PLACE) / 7 * k, PLACE, u, &g); sum += g; }
            text = sum * 20 > EN_LISTS * 8 * PLACE;
        }
        if (text) en_choose(in, n, &c);
        if (text && n > 1 << 16) {                                  // is it worth reading it all? Asks eight places
            enum { PLACE = 2048 };
            uint8_t u[2 * PLACE + 32];
            int64_t g, len[EN_LISTS] = {0};
            for (c.list = 0; c.list < EN_LISTS; c.list++) for (int k = 0; k < 8; k++) { len[c.list] += en_encode(&c, in + (n - PLACE) / 7 * k, PLACE, u, &g); }
            for (int l = 0; l < EN_LISTS; l++) if (len[l] * 100 > len[!l] * 107) m[l] = INT64_MAX / 64;   // the other list is it
        }
        for (c.list = 0; text && c.list < EN_LISTS; c.list++) {
            if (m[c.list]) continue;
            int64_t g;
            t[c.list] = malloc(2 * n + 32);
            m[c.list] = en_encode_all(&c, in, n, t[c.list], &g);
            if (g > got) got = g;
        }
        if (got * 10 > n) {
            const int64_t h = n / 2 < WORD_H ? n / 2 : WORD_H, at[2] = {n / 4 > h / 2 ? n / 4 - h / 2 : 0, n - h - (n / 4 > h / 2 ? n / 4 - h / 2 : 0)};
            const int64_t least = m[0] < m[1] ? m[0] : m[1];
            int64_t plain = 0, low = INT64_MAX;
            int best = 0;
            uint8_t *u = malloc(2 * h + 32);
            for (int k = 0; k < 2; k++) plain += bwt_proxy(in + at[k], h, READ_BYTES, 1, 0, 0);
            for (c.list = 0; c.list < EN_LISTS; c.list++) if (m[c.list] * 20 < least * 21) {   // much longer is worse for sure
                int64_t cost = 0, g;
                for (int k = 0; k < 2; k++) cost += bwt_proxy(u, en_encode(&c, in + at[k], h, u, &g), READ_BYTES, 1, 0, 0);
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "words: list %d, %lld -> %lld, by estimate %.4f\n", c.list, (long long)n, (long long)m[c.list], (double)cost / plain);
                if (cost < low) { low = cost; best = c.list; }
            }
            free(u);
            const int text_too = g_prose || !control_bytes(in, n, 8), both = !g_trial && n <= 1 << 16 && !g_prose && !looks_like_text(in, n);
            if (m[best] <= n && low * 100 < plain * (text_too || both ? 98 : WORDS_ELSE)) {   // the predictor for what isn't text gains less by them; short data is tried without them too
                c.list = best;
                free(t[!best]);
                put_u64(out, PATH_WORDS);
                words_say(&c, out);
                put_u64(out, m[best]);
                compress_inner(t[best], m[best], m[best], out, chosen, got * TEXT_SURE > n ? 4 : 3);
                free(t[best]);
                if (both) {
                    Buf b = {0};
                    Plan p;
                    if (mix_beats(in, n, out->n - start, 0, &b, &p)) { out->n = start; put(out, b.p, b.n); if (chosen) *chosen = p; }
                    free(b.p);
                }
                if (out->n - start > n + 1) {
                    out->n = start;
                    if (chosen) *chosen = (Plan){PATH_STORE};
                    encode_plan(in, n, (Plan){PATH_STORE}, out);
                }
                return;
            }
            if (low * 100 < plain * 98) {                 // nearly worth it: then what else it could be, as numbers or a table, isn't looked for either way
                for (int l = 0; l < EN_LISTS; l++) free(t[l]);
                compress_body(in, n, out, chosen, 3);
                return;
            }
        }
        for (int l = 0; l < EN_LISTS; l++) free(t[l]);
    }
    double t0 = now();
    uint8_t *turned = NULL;
    const int below = depth < 2 ? 2 : 3;
    for (int kind = 0; kind < (depth < 2 ? 3 : depth == 2 && g_pixels == 2 && n >= FL_FEW ? 2 : 0) && !g_no_ranks; kind++) {      // colors of 3 or 4 bytes as numbers, those of one byte in an order that suits the picture, and numbers that were rounded twice as their ranks among the values that occur
        Ranks k;
        int64_t m;
        double about;
        int sign = 0;
        uint8_t *t = kind == 0 ? rk_colors(in, n, &k, &m, &about) : kind == 1 ? rk_order(in, n, &k, &m, &about) : rk_find(in, n, &k, &m, &about, &sign);
        if (!t && sign) {                             // pairs are torn apart by their sign alone. The paths for numbers know of signs, only those for pictures don't
            if (!as_is.have) { as_is.p = analyze(in, n); as_is.cost = g_best_cost; as_is.have = 1; }
            const int swapped = sign > 1;             // then the trials couldn't see a picture
            sign = 2;
            if (as_is.p.rows || swapped) t = rk_find(in, n, &k, &m, &about, &sign);
        }
        const int colors = kind < 2;
        if (t) {
            int sure = 0;                             // 1: they pay, -1: they don't
            int64_t list_takes = 0;
            if (colors) {
                Buf list = {0};
                ranks_list(&k, &list);
                free(list.p);
                list_takes = list.n;
            }
            if (kind == 0) {                          // a fast compressor settles it for 64 of 67 pictures. With a fourth byte that is mostly the same, pixels are foretold well as they are
                const double plain = (double)quick_size(in, n), short_ranks = (double)(quick_size(t, m) + list_takes);
                sure = short_ranks > RK_NEVER * plain || (k.w == 4 && (double)list_takes > RK_FOURTH * plain) ? -1 : k.w == 3 && n < RK_LONG && short_ranks < RK_CLEAR * plain;
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "colors: %lld of %d bytes, zstd %.0f -> %.0f with a list of %lld: %s\n", (long long)k.m, k.w, plain, short_ranks, (long long)list_takes, sure > 0 ? "taken" : sure ? "not taken" : "unclear");
            }
            Found ranked = {0};
            int64_t on_windows = -1;                  // what two windows take in the order that was chosen
            Ranks scaled;
            uint8_t *const u = kind == 0 && sure >= 0 ? rk_rescale(t, &k, &scaled) : NULL;
            if (u) {                                  // closer isn't always better: the bytes of a color say something too. So both orders are tried
                const Found by_scale = {.p = analyze(u, m), .cost = g_best_cost, .have = 1};
                ranked = (Found){.p = analyze(t, m), .cost = g_best_cost, .have = 1};
                const int64_t b = m / k.words, words = k.words < RK_COLORS / k.w ? k.words : RK_COLORS / k.w;
                const int places = words < k.words ? 2 : 1;
                int64_t takes[2] = {0};
                for (int q = 0; q < places; q++) {
                    const int64_t at = (k.words - words) * (1 + 2 * q) / 4 * b;
                    takes[0] += size_given(t, at, words * b, ranked, below);
                    takes[1] += size_given(u, at, words * b, by_scale, below);
                }
                const int64_t more = k.w * k.m - list_takes;
                const int better = (double)(takes[0] - takes[1]) * (double)k.words / (double)(places * words) > (double)more;
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "scale: on windows %lld -> %lld bytes, the list takes %lld more: %s\n", (long long)takes[0], (long long)takes[1], (long long)more, better ? "taken" : "not taken");
                on_windows = takes[better];
                free(better ? t : u); free(better ? k.v : scaled.v);
                if (better) { t = u; k = scaled; ranked = by_scale; list_takes += more; }
            }
            if (!as_is.have && !sure) { as_is.p = analyze(in, n); as_is.cost = g_best_cost; as_is.have = 1; }
            const double before = as_is.cost * (double)n;
            int pays = sure ? sure > 0 : colors || k.torn || about < before * RK_HOPE;
            if (k.torn) {
                ranked = (Found){.p = analyze(t, m), .cost = g_best_cost, .have = 1};
                pays = ranked.p.path == PATH_GRID && ranked.cost * (double)m < before * 0.9;
                sure = pays ? 1 : -1;
            }
            int both = 0;
            if (pays && !sure) {
                if (!ranked.have) ranked = (Found){.p = analyze(t, m), .cost = g_best_cost, .have = 1};
                // The trials don't show how much is learned from more data, so two longer windows are coded both ways, to the end.
                const int64_t most = kind == 1 ? (k.words / 16 < RK_WIDE ? k.words / 16 : RK_WIDE) : (kind ? RK_WINDOW : RK_COLORS) / k.w, words = k.words < most ? k.words : most, b = m / k.words;
                int64_t plain = 0, short_ranks = 0;
                for (int q = 0; q < (words < k.words ? 2 : 1); q++) {
                    const int64_t at = (k.words - words) * (1 + 2 * q) / 4;
                    plain += size_given(in, k.head + at * k.w, words * k.w, as_is, depth);
                    if (on_windows < 0) short_ranks += size_given(t, at * b, words * b, ranked, below);
                }
                if (on_windows >= 0) short_ranks = on_windows;
                // Large grids have too few rows there, so if the trials are clear and the windows aren't, all is coded both ways.
                pays = colors || ranked.cost * (double)m < before * 0.9;      // for colors the trials say too little
                both = pays && (double)short_ranks > (double)plain * RK_PAYS;
                if (colors) {                         // the windows are taken for all of it, though more is learned from more data in both ways. And the list counts
                    pays = (double)(plain - short_ranks) * (double)k.words / (double)(words < k.words ? 2 * words : words) * (k.w == 4 ? RK_FEWER : RK_SURE) > (double)list_takes;
                    if (kind == 1) pays = (double)short_ranks < RK_ORDERED * (double)plain;
                    both = 0;
                }
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "ranks: %lld words of %d from %lld, %lld values: %.0f -> about %.0f bytes; on a window %lld -> %lld\n", (long long)k.words, k.w, (long long)k.head, (long long)k.m, before / 8, about / 8, (long long)plain, (long long)short_ranks);
            }
            // Sound in words of 4 bytes may have so few values that it passes for colors. In order of size they are numbers again, whose filters may do far better
            Ranks as_numbers;
            int64_t size_numbers;
            uint8_t *const v = pays && colors ? rk_find(in, n, &as_numbers, &size_numbers, &about, &(int){1}) : NULL;
            if (v) {
                // They may also be wider: the halves of numbers of 8 bytes that were rounded twice have few values too, and passed for colors, which took 31% more
                const Found by_size = {.p = analyze(v, size_numbers), .cost = g_best_cost, .have = 1};
                if (!ranked.have) ranked = (Found){.p = analyze(t, m), .cost = g_best_cost, .have = 1};
                const int64_t window = n < RK_COLORS ? n : RK_COLORS;
                const int places = window < n ? 2 : 1;
                Buf list = {0}, other_list = {0};
                ranks_list(&k, &list); ranks_list(&as_numbers, &other_list);
                double takes[2] = {0};
                for (int q = 0; q < places; q++) for (int o = 0; o < 2; o++) {                  // the same bytes in both ways
                    const Ranks *const r = o ? &as_numbers : &k;
                    const int64_t each = (o ? size_numbers : m) / r->words, words = window / r->w < r->words ? window / r->w : r->words, at = (r->words - words) * (1 + 2 * q) / 4;
                    takes[o] += (double)size_given(o ? v : t, at * each, words * each, o ? by_size : ranked, below) * (double)r->words / (double)words / places;
                }
                const int better = takes[0] - takes[1] > (double)(other_list.n - list.n);
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "ranks: in order of size, %d bytes from %lld in place of %d from %lld, about %.0f -> %.0f bytes: %s\n", as_numbers.w, (long long)as_numbers.head, k.w, (long long)k.head, takes[0], takes[1], better ? "taken" : "not taken");
                free(list.p); free(other_list.p);
                if (better) { free(t); free(k.v); t = v; k = as_numbers; m = size_numbers; ranked = by_size; }
                if (!better) { free(v); free(as_numbers.v); }
            }
            Buf as_film = {0};                        // of the numbers as they are: a film has ranks of its own
            const int film = pays && kind == 2 && depth < 2 && ranked.have && ranked.p.path == PATH_GRID ? picture_of_ranks(in, n, &k, t, m, ranked.p.grid, ranked.cost, &as_film, depth) : 0;
            if (film == 1) { both = 0; put(out, as_film.p, as_film.n); if (chosen) *chosen = (Plan){PATH_VIDEO}; }
            else if (pays) {
                put_u64(out, PATH_RANKS);
                put_u64(out, k.w << 3 | k.order << 1 | k.swap); put_u64(out, k.head); put_u64(out, k.words); put_u64(out, k.m);
                ranks_list(&k, out);
                const int64_t rest = n - k.words * k.w;
                uint8_t *const edge = malloc(rest + 1);        // what comes before and after
                memcpy(edge, in, k.head);
                memcpy(edge + k.head, in + k.head + k.words * k.w, rest - k.head);
                g_known.n = 0;
                if (k.torn) {                         // without a sign, scans are films of slices
                    const int64_t was = g_held;
                    holds(m > rest ? m : rest);
                    if (video_or(t, m, out, below, torn_usual, &(Torn){ranked, chosen}) && chosen) *chosen = (Plan){PATH_VIDEO};
                    g_held = was;
                } else {
                    g_given = ranked;
                    compress_inner(t, m, m > rest ? m : rest, out, chosen, below);
                }
                Plan p;
                compress_inner(edge, rest, m > rest ? m : rest, out, &p, below);
                free(edge);
                if (film && as_film.n < out->n - start) { out->n = start; put(out, as_film.p, as_film.n); if (chosen) *chosen = (Plan){PATH_VIDEO}; }
            }
            free(as_film.p);
            if (both) {
                Buf b = {0};
                Plan p;
                g_no_ranks = 1;
                g_given = as_is;
                compress_body(in, n, &b, &p, depth);
                g_no_ranks = 0;
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "ranks: both ways, %lld -> %lld\n", (long long)b.n, (long long)(out->n - start));
                if (b.n < out->n - start) {
                    out->n = start;
                    put(out, b.p, b.n);
                    if (chosen) *chosen = p;
                }
                free(b.p);
            }
            free(k.v); free(t);
            if (pays) return;
        }
    }
    ClFound cl;
    if (depth < 2 && n >= CL_LEAST && !table && !g_no_calib && cl_find(in, n, &cl)) {      // whole numbers that were calibrated and stored as floats, either end first and from any byte on. What comes next may turn halves of floats round
        if (!as_is.have) { as_is.p = analyze(in, n); as_is.cost = g_best_cost; as_is.have = 1; }
        const int64_t N = cl.c.W * cl.c.H, rest = n - 4 * N;
        const Found k = {.p = analyze(cl.k, 2 * N), .cost = g_best_cost, .have = 1}, off = {.p = analyze(cl.off, cl.c.wide ? 2 * N : N), .cost = g_best_cost, .have = 1};
        const double before = as_is.cost * 4 * (double)N, after = k.cost * 2 * (double)N + off.cost * (double)(cl.c.wide ? 2 * N : N) + 8 * 1.5 * (double)(cl.c.W + 4 * cl.c.far);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "calibrated: about %.0f bytes, %.0f of them for whole numbers by %d and %.0f for last places, and %.0f as it is by %d\n", after / 8, k.cost * (double)N / 4, k.p.path, off.cost * (double)(cl.c.wide ? 2 * N : N) / 8, before / 8, as_is.p.path);
        if (after < 1.1 * before) {
            const int below = depth < 2 ? 2 : 3;
            const int64_t begun = out->n;
            put_u64(out, PATH_CALIBRATED);
            put_u64(out, cl.c.wide << 1 | cl.c.be); put_u64(out, cl.c.M); put_u64(out, zigzag(cl.c.E)); put_u64(out, cl.c.a); put_u64(out, cl.c.b); put_u64(out, cl.c.q);
            put_u64(out, cl.c.head); put_u64(out, cl.c.W); put_u64(out, cl.c.H); put_u64(out, zigzag(cl.c.low)); put_u64(out, cl.c.far);
            uint8_t *const d = got(malloc((size_t)rest + 64));
            memcpy(d, in, (size_t)cl.c.head);
            memcpy(d + cl.c.head, in + cl.c.head + 4 * N, (size_t)(rest - cl.c.head));
            const int64_t held = cl.m + (cl.c.wide ? 4 : 3) * N + rest;      // all at once
            g_known.n = 0;
            compress_inner(cl.notes, cl.m, held, out, NULL, below);
            g_given = k;
            compress_inner(cl.k, 2 * N, held, out, chosen, below);
            g_given = off;
            compress_inner(cl.off, cl.c.wide ? 2 * N : N, held, out, NULL, below);
            compress_inner(d, rest, held, out, NULL, below);
            free(d); cl_drop(&cl);
            if (after > 0.5 * before) {                   // the trials don't know of all that the other ways may do in the end, which can be a third less
                Buf b = {0};
                Plan p;
                g_no_calib = 1;
                g_given = as_is;
                compress_inner(in, n, n, &b, &p, depth);
                g_no_calib = 0;
                if (b.n < out->n - begun) { out->n = begun; put(out, b.p, b.n); if (chosen) *chosen = p; }
                free(b.p);
            }
            free(turned);
            return;
        }
        cl_drop(&cl);
    }
    if (depth < 2 && n >= 4096) {   // numbers that start between two words, or have their high byte first
        Turn t;
        g_known.np = byte_periods(in, n, g_known.p, 6);
        g_known.n = n;
        if (!turn_out && turn_pays(in, n, &turned, &t, &as_is, &other)) {
            put_u64(out, PATH_TURN);
            put_u64(out, t.w); put_u64(out, t.swap); put_u64(out, t.skip);
            if (n <= 1 << 16) {                       // too short for the trials to be sure of: both ways, then
                Buf b = {0};
                Plan p;
                g_known.n = 0;
                g_given = other;
                compress_inner(turned, n, n, out, chosen, depth + 1);
                g_no_turn = g_no_bits = 1;
                g_given = as_is;
                compress_body(in, n, &b, &p, depth);
                if (b.n <= out->n - start) {
                    out->n = start;
                    put(out, b.p, b.n);
                    if (chosen) *chosen = p;
                }
                free(b.p); free(turned);
                return;
            }
            in = turned;
            as_is = other;
            holds(n);
            working(need_of(n));
            depth++;
        }
    }
    if (depth < 2 && n >= 4096) {   // floats that are whole numbers of a hidden unit
        UnCol c[UN_MOST];
        int R = 0, head = 0;
        int nc = un_find(in, n, g_known.p, g_known.np, &R, &head, c);
        uint8_t *t = nc ? got(malloc(2 * n + 1024)) : NULL;
        const int64_t m = nc ? un_take(in, n, R, head, c, nc, t) : 0;
        if (m > n) { nc = 0; free(t); }                      // many values that are none: that saves nothing, and takes more memory to restore
        if (nc) {
            put_u64(out, PATH_UNIT);
            put_u64(out, R); put_u64(out, head); put_u64(out, nc); put_u64(out, m);
            for (int i = 0; i < nc; i++) {
                put_u64(out, c[i].at); put_u64(out, c[i].div << 4 | c[i].w | c[i].step << 1 | c[i].off); put_u64(out, c[i].nb);
                put_u64(out, zigzag(c[i].low)); put_u64(out, c[i].top);
                put(out, &c[i].u, 8);
            }
            if (SWITCH("FAST_DEBUG")) for (int i = 0; i < nc; i++) fprintf(stderr, "unit: records of %d from %d, at %d %d bytes: unit %.17g div %d, step %d, off %d, %d bytes, top %lld\n", R, head, c[i].at, c[i].w, c[i].u, c[i].div, c[i].step, c[i].off, c[i].nb, (long long)c[i].top);
            g_known.n = 0;
            compress_inner(t, m, m, out, chosen, 2);
            free(t); free(turned);
            return;
        }
    }
    g_promise = as_is.have ? as_is.cost : 0;
    Plan pl = depth == 4 || g_prose ? (Plan){PATH_BWT} : as_is.have ? as_is.p : analyze(in, n);   // 4: known to be text
    const double hope = g_promise / 8;                    // what the plan took in the trials, in bytes for each byte
    g_known.n = 0;
    g_analysis_s += now() - t0;
    if (chosen) *chosen = pl;
    uint8_t *moved = NULL;
    R2AList L = {0};
    Jump jumps[JP_MOST];
    const int bytes = pl.path == PATH_BWT || pl.path == PATH_BYTES, binary = depth < 4 && (bytes || pl.path == PATH_CM) && !looks_like_text(in, n);
    if (binary && n >= 1024) {                  // records that lead to the next, with fields that follow from the last one
        LkChain *const c = got(malloc(LK_CHAINS * sizeof *c));
        const int chains = lk_find(in, n, c);
        if (SWITCH("FAST_DEBUG")) for (int i = 0; i < chains; i++) fprintf(stderr, "links: %lld records of %d from %lld%s, ways %d %d %d %d %d %d, a table of %lld at %lld\n", (long long)c[i].count, c[i].step, (long long)c[i].at, c[i].big ? ", high byte first" : "", c[i].f[0].way, c[i].f[1].way, c[i].f[2].way, c[i].f[3].way, c[i].f[4].way, c[i].f[5].way, (long long)c[i].rows, (long long)c[i].table);
        if (chains) {
            moved = got(malloc((size_t)n + 1));
            memcpy(moved, in, (size_t)n);
            put_u64(out, PATH_LINKS);
            put_u64(out, (uint64_t)chains);
            for (int i = 0; i < chains; i++) {
                put_u64(out, (uint64_t)c[i].at); put_u64(out, (uint64_t)c[i].count); put_u64(out, (uint64_t)(c[i].step / 2 + c[i].big));
                for (int k = 0; k < lk_fields(&c[i]); k++) { put_u64(out, c[i].f[k].way); if (c[i].f[k].way > 2) { put_u64(out, c[i].f[k].of); put_u64(out, c[i].f[k].round); } }
                if (!c[i].step) put_u64(out, (uint64_t)c[i].rows);
                if (c[i].rows) { put_u64(out, (uint64_t)c[i].table); put_u64(out, (uint64_t)c[i].by); put_u64(out, c[i].to); put_u64(out, c[i].from); }
            }
            for (int i = 0; i < chains; i++) if (c[i].rows) lk_table(moved, &c[i], 0);
            for (int i = 0; i < chains; i++) lk_chain(moved, &c[i], 0);
            in = moved;
        }
        free(c);
    }
    double near = 0, far = 0;                             // how many more values repeat as places, for each byte looked at
    const int may = binary && !(pl.path == PATH_BWT && pl.mode == READ_COLUMNS);  // in a table whose columns are read one by one, numbers that grow evenly look like places, and changing them breaks the columns
    if (R2A_ALSO && may) r2a_discover(in, n, &L, &near);
    const int many = may && JP_ALSO ? jp_discover(in, n, jumps, &far, SWITCH("FAST_DEBUG") != NULL) : 0;
    if (SWITCH("FAST_DEBUG") && (many || L.n)) fprintf(stderr, "places: whole bytes %.5f, in words %.5f, for plan %d, read %d, %lld bytes\n", near, far, pl.path, pl.mode, (long long)n);
    const int placed = L.n || many;
    if (L.n && near >= far) {
        // fields that say how far away something is, stored as where it is instead
        R2A *t = &L.t[0];
        if (!moved) { moved = malloc(n + 1); memcpy(moved, in, n); }
        r2a_apply(moved, n, t, +1);
        in = moved;
        put_u64(out, PATH_REL);
        put_u64(out, t->w); put_u64(out, t->be); put_u64(out, t->s); put_u64(out, t->ph); put_u64(out, t->k);
        put(out, t->mask, 32);
    } else if (many) {                                    // the same for distances that are only some of the bits of a word
        if (!moved) { moved = malloc(n + 1); memcpy(moved, in, n); }
        put_u64(out, PATH_JUMPS);
        put_u64(out, many);
        for (int k = 0; k < many; k++) {
            const Jump *const j = &jumps[k];
            jp_apply(moved, n, j, 0);
            int classes = 0;
            for (int c = 0; c < JP_CLASSES; c++) classes += j->is[c >> 3] >> (c & 7) & 1;
            put_u64(out, j->shape); put_u64(out, j->bits); put_u64(out, classes);
            for (int c = 0, last = -1; c < JP_CLASSES; c++) if (j->is[c >> 3] >> (c & 7) & 1) { put_u64(out, c - last - 1); last = c; }
        }
        in = moved;
    }
    const int64_t whole = n;
    NumText nt;
    int64_t tn;
    uint8_t *diff = !placed && pl.path == PATH_BWT && pl.mode != READ_COLUMNS ? diff_encode(in, n, pl, &nt, &tn) : NULL;
    if (diff && (tn > nt_most(n) || g_held + tn > g_hold_most || !works(tn + need_of(tn)))) { free(diff); diff = NULL; }
    if (diff) holds(tn), working(need_of(tn));
    const int prose = g_prose;
    if (diff) {
        g_prose |= looks_like_text(in, n);            // the differences are bytes of all kinds, but most of it is still text
        pl = (Plan){PATH_BWT};
        if (chosen) *chosen = pl;
        put_u64(out, PATH_DIFF);
        put_u64(out, nt.mode); put_u64(out, nt.K); put_u64(out, nt.mark);
        for (int b = 0; b < 256; b += 8) {
            uint8_t v = 0;
            for (int k = 0; k < 8; k++) v |= nt.esc[b + k] << k;
            put(out, &v, 1);
        }
        put_u64(out, tn);
        free(moved);
        in = moved = diff; n = tn;
    }
    // The trials see small windows, so they miss what comes again far away, and zstd sees it even at its fastest. That matters where little is left of the data: in pictures that are
    // drawn, and tables. There plain bytes go first if zstd comes near what the trials promise for a special plan, and if they take less than 0.7 of the promise, the plan isn't tried on
    // all of the data: it won in none of 85 such cases. Of photos and sound the promise is up to 3 times too high, and says nothing.
    int64_t quick = -1;
    Buf early = {0};
    const Plan plain = {PATH_BWT};
    if (!g_trial && n >= 4096 && hope > 0 && hope < LOOK_LITTLE && pl.path != PATH_STORE && !(pl.path == PATH_BWT && (pl.mode == READ_BYTES || pl.mode >= READ_LAST))) {
        quick = quick_size(in, n);
        if ((double)quick < LOOK_FIRST * hope * (double)n) {
            const double promised = g_promise;
            encode_plan(in, n, plain, &early);
            g_promise = promised;
            if ((double)early.n < LOOK_LESS * hope * (double)n) { pl = plain; if (chosen) *chosen = pl; }
        }
    }
    // A picture with short rows may be a table, of which the trials saw too little.
    const int read_as = pl.path == PATH_BYTES || (pl.path == PATH_BWT && pl.mode == READ_COLUMNS);     // the same, but these are rivals to plain sorting too
    g_far = 0;
    if (!g_trial && n > 1 << 16 && (pl.path == PATH_CM || pl.path == PATH_NUM || pl.path == PATH_GRID || (read_as && !g_prose && !looks_like_text(in, n)))) {
        const int drawn = pl.path == PATH_GRID ? picture_before(in, n, &pl) : 0;
        const int mode = drawn ? READ_LAST + drawn : mix_pays(in, n, &pl);
        if (mode) pl = (Plan){PATH_BWT, .mode = n >= LN_LONGDATA ? 0 : mode};      // sorting may do better still on long data, and is asked then
        if (mode && chosen) *chosen = pl;
    }
    const int no_rival = read_as && g_far;
    int settled = early.n && pl.path == PATH_BWT && pl.mode == READ_BYTES;
    if (early.n && pl.path == PATH_BWT && pl.mode >= READ_LAST) {                          // the same list as it has?
        Buf h = {0};
        put_u64(&h, PATH_BWT); put_u64(&h, (uint64_t)pl.mode);
        settled = early.n > h.n && !memcmp(early.p, h.p, (size_t)h.n);
        free(h.p);
    }
    // Below, plain sorting or the predictor gets a second look on all of the data. It won 29 of 33 of those in 183 files and lost the others by 2% at most, so where it's sure to come, it has the first turn: if it keeps what
    // the trials promised of the other way, that one isn't packed at all. Of pictures only if zstd at its fastest is far below the promise, which it never is for photos. The other way may also do far better than was promised,
    // the more so the longer the data: for cubes of numbers, 1 MB, plain sorting kept 0.82 of the promise, and columns would have kept 0.59. So beyond 64 KB it has to keep half of it
    if (!g_trial && !early.n && n >= 4096 && hope > 0 && !no_rival) {
        int first = pl.path == PATH_BYTES || (pl.path == PATH_BWT && pl.mode != READ_BYTES && pl.mode < READ_LAST);
        if (pl.path == PATH_GRID) { if (quick < 0) quick = quick_size(in, n); first = (double)quick < LOOK_DRAWN * hope * (double)n; }
        if (first) {
            const double promised = g_promise; const int was = g_prose;
            g_prose = prose;
            encode_plan(in, n, plain, &early);
            g_prose = was; g_promise = promised;
            if ((double)early.n <= (n <= 1 << 16 ? 1 : LOOK_LONG) * hope * (double)n) { settled = 1; pl = plain; if (chosen) *chosen = pl; }
        }
    }
    const int64_t begun = out->n;
    if (settled) { put(out, early.p, early.n); free(early.p); }
    else {
        const int64_t most = g_most;
        const int film = pl.path == PATH_GRID && depth < 2 ? picture_as_film(in, n, pl.grid, 8 * hope, out, depth) : 0;
        if (film && chosen) *chosen = (Plan){PATH_VIDEO};
        if (film == 1 && !early.n && out->n - start <= n / 2) { free(moved); free(turned); return; }        // no doubt about it. What is asked below helped none of 36 such pictures, and took a third of the time that small ones take
        if (film != 1) {
            Buf b = {0};
            if (early.n && early.n < most) g_most = early.n;
            encode_plan(in, n, pl, film ? &b : out);
            g_most = most;
            if (film && b.n < out->n - begun) { out->n = begun; put(out, b.p, b.n); if (chosen) *chosen = pl; }
            free(b.p);
        }
    }
    const double promise = g_promise;
    g_prose = prose;
    int look = n >= 4096 && (pl.path == PATH_BYTES || (pl.path == PATH_BWT && pl.mode != READ_BYTES && pl.mode < READ_LAST));
    if (!g_trial && n >= 4096 && (out->n - begun) * 10 < n * 3 && (pl.path == PATH_GRID || (look && no_rival))) {
        // Drawn pictures, such as those of a screen, are full of the same letters and signs. Photos aren't, and for them zstd at its fastest takes
        // two to five times as much as the plan. Where it comes nearer, sorting often does better than either, unless it is all noise.
        if (quick < 0) quick = quick_size(in, n);
        look = (double)quick < LOOK_ZSTD * (double)(out->n - begun);
    } else if (no_rival) look = 0;
    if (!settled && (look || early.n)) {
        // These win in a window wherever there is a table, and lose more than others where there is none: a table in a
        // source file, say. So they have to win over all of the data too.
        Buf b = early;
        g_most = out->n - begun;
        if (!b.n) encode_plan(in, n, plain, &b);
        g_most = INT64_MAX;
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "second look: %lld, plain %lld, of %lld, path %d mode %d early %d hope %.4f quick %lld\n", (long long)(out->n - begun), (long long)b.n, (long long)n, pl.path, pl.mode, settled || early.n > 0, hope, (long long)quick);
        if (b.n < out->n - begun) {
            out->n = begun;
            put(out, b.p, b.n);
            pl = plain;
            if (chosen) *chosen = pl;
        }
        free(b.p);
    }
    if (!g_trial && n >= LN_FEWEST && n <= 1 << 16 && !prose && (pl.path == PATH_BYTES || pl.path == PATH_CM || pl.path == PATH_NUM || pl.path == PATH_GRID || (pl.path == PATH_BWT && pl.mode == READ_COLUMNS))) {
        Buf b = {0};                                      // longer data was compared before, in windows
        Plan p;
        if (mix_beats(in, n, out->n - begun, 1, &b, &p)) { out->n = begun; put(out, b.p, b.n); pl = p; if (chosen) *chosen = pl; }
        free(b.p);
    }
    if (!g_trial && !(out->p[begun] == PATH_BWT && out->p[begun + 1] >= READ_LAST)) {
        Buf b = {0};
        Plan p;
        if (last_after_all(in, n, out->n - begun, promise, pl.path == PATH_BWT && pl.mode == READ_BYTES ? (prose || looks_like_text(in, n) ? LN_PROSE : LN_PAYS) : LN_TABLE, pl.path == PATH_TEXT || (pl.path == PATH_BWT && pl.mode == READ_BYTES), &b, &p)) {
            out->n = begun; put(out, b.p, b.n); pl = p; if (chosen) *chosen = pl;
        }
        free(b.p);
    }
    if (!g_trial && !prose && n >= PX_LEAST) {
        Buf b = {0};
        Plan p = pl;
        if (picture_beats(in, n, out->n - begun, &b, &p)) { out->n = begun; put(out, b.p, b.n); pl = p; if (chosen) *chosen = pl; }
        b.n = 0;
        if (asked_beats(in, n, out->n - begun, &b, &p)) { out->n = begun; put(out, b.p, b.n); pl = p; if (chosen) *chosen = pl; }
        free(b.p);
    }
    if (out->n - start > n / 2 || pl.path == PATH_BYTES) {
        // The trials see small windows, so they miss repeats that lie far apart. What is mostly noise takes less without them.
        Buf b = {0};
        Plan p = {PATH_BYTES};
        const int knows = pl.path == PATH_BWT && pl.mode >= READ_LAST, as_bytes = pl.path == PATH_BYTES;
        const int64_t took = out->n - begun;                // windows see no far repeats either, so they are compared with this
        if (!as_bytes && repeats_help(in, n, out->n - begun)) {
            encode_plan(in, n, p, &b);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "repeats: %lld instead of %lld\n", (long long)b.n, (long long)(out->n - begun));
            if (b.n < out->n - begun) { out->n = begun; put(out, b.p, b.n); pl = p; }
        }
        const int64_t quick = g_trial || knows ? 0 : quick_size(in, n);
        if (!g_trial && !knows && (pl.path == PATH_BYTES || pl.path == PATH_BWT || pl.path == PATH_STORE || quick * 39 / 40 + 16 < took) && (quick < took || noise_yields(in, n, took)) && mix_beats(in, n, out->n - begun, 0, &b, &p)) { out->n = begun; put(out, b.p, b.n); pl = p; }
        if (chosen) *chosen = pl;
        free(b.p);
    }
    n = whole;
    if (out->n - start > n + 1) {  // never larger than stored
        out->n = start;
        pl.path = PATH_STORE;
        if (chosen) *chosen = pl;
        encode_plan(as_given, n, pl, out);
    }
    free(moved); free(turned);
}
#include "video.h"
// How much of the data comes again somewhere, of 1024: every 64th place is noted, and 16 windows of 2 KB are looked up there. That takes about one instruction for each byte.
static int comes_again(const uint8_t *in, int64_t n) {
    enum { EACH = 64, LOOKS = 16, LONG = 2048 };
    const int bits = ilog2u((uint64_t)(n / EACH));
    uint32_t *const at = got(calloc((size_t)1 << bits, 4));
    for (int64_t i = 0; i + 16 <= n; i += EACH) at[mx_farhash(in + i + 16) >> (64 - bits)] = (uint32_t)(i + 1);
    int64_t again = 0;
    for (int k = 0; k < LOOKS; k++) {
        const int64_t from = (n - LONG) / LOOKS * k + (n - LONG) / (2 * LOOKS), to = from + LONG;
        for (int64_t i = from, done = from; i + 16 <= to; i++) {
            const int64_t p = (int64_t)at[mx_farhash(in + i + 16) >> (64 - bits)] - 1;
            if (p < 0 || p == i || memcmp(in + p, in + i, 16) || !memcmp(in + i, in + i + 1, 15)) continue;       // runs of one byte are nothing new
            int64_t a = i, b = i + 16;
            while (a > done && p - (i - a) > 0 && in[a - 1] == in[p - (i - a) - 1]) a--;
            while (b < to && p + (b - i) < n && in[b] == in[p + (b - i)]) b++;
            again += b - a;
            done = b; i = b - 1;
        }
    }
    free(at);
    return (int)(again * 1024 / (LOOKS * LONG));
}
// Whoever finds rows of bits, records, words or packed streams compares them with a few windows, and those don't see what comes again farther away. That matters in three cases. What takes
// very little is mostly drawn or a table, and full of the same signs: of 260 such choices on real data, bytes did better on 12 by 4% to 47%, and 9 of these took less than a tenth.
// And where most of the data comes again: DNA with a period took 38 times what it does by its bytes, and a cut deflate stream that came twice took both copies (both made up, and found by
// the port to Rattle). And numbers and pictures are foretold from what is next to them, so there a quarter is enough: a piece of a program with 4 MB of tables took 1,787,493 bytes, and 911,750 as bytes.
// There zstd at its fastest looks at all of it. If it comes near, the ways for bytes are tried.
static void second_look(const uint8_t *in, int64_t n, Buf *out, int64_t start, Plan *chosen, int depth) {
    const int path = out->p[start];
    const int64_t took = out->n - start;
    if (n <= 1 << 12 || path == PATH_STORE || path == PATH_BYTES || path == PATH_BWT || path == PATH_WORDS || path == PATH_TOKENS || path == PATH_JUMPS) return;
    const int little = took * 10 < n;
    const int near = path == PATH_NUM || path == PATH_GRID || path == PATH_VIDEO;       // (one picture as a film)
    if (!little && ((depth && !near) || n <= 1 << 16 || comes_again(in, n) < (near ? 256 : 600))) return;
    const size_t cap = ZSTD_compressBound((size_t)n);
    void *const z = got(malloc(cap));
    ZSTD_CCtx *const c = got(ZSTD_createCCtx());
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 1);
    ZSTD_CCtx_setParameter(c, ZSTD_c_enableLongDistanceMatching, 1);
    ZSTD_CCtx_setParameter(c, ZSTD_c_windowLog, ilog2u((uint64_t)n) < 27 ? ilog2u((uint64_t)n) : 27);
    const size_t quick = ZSTD_compress2(c, z, cap, in, (size_t)n);
    ZSTD_freeCCtx(c); free(z);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "second look: path %d takes %lld, zstd %lld\n", path, (long long)took, (long long)quick);
    if (ZSTD_isError(quick) || (double)quick >= (little || near ? 1.6 : 1) * (double)took) return;
    for (int way = 0; way < 2; way++) {
        const Plan p = way ? (Plan){PATH_BYTES} : (Plan){PATH_BWT, .mode = READ_BYTES};
        Buf b = {0};
        encode_plan(in, n, p, &b);
        if (b.n < out->n - start) { out->n = start; put(out, b.p, b.n); if (chosen) *chosen = p; }
        free(b.p);
    }
}
static void body_usual(const uint8_t *in, int64_t n, Buf *out, int depth, const void *more) {
    Plan *const chosen = *(Plan *const *)more;
    const int64_t held = g_held, start = out->n;
    const int may_end = g_may_end;                       // then the first g_ends bytes may be all that is packed
    const int64_t ends = g_ends;
    if (!may_end) g_ends = 0;                              // else it's what a call further out has said of its own data, which nothing in here may take for this data's, or take back
    compress_layer(in, n, out, chosen, depth);
    g_held = held;
    if (!g_trial && out->n > start) second_look(in, may_end && g_ends ? g_ends : n, out, start, chosen, depth);
    if (!may_end) g_ends = ends;
}
static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
#ifdef HELD_LOG
    fprintf(stderr, "P %lld %d %lld\n", (long long)n, depth, (long long)g_held);
#endif
    const int64_t held = g_held;
    if (depth != 1) body_usual(in, n, out, depth, &chosen);
    else if (video_or(in, n, out, depth, body_usual, &chosen) && chosen) *chosen = (Plan){PATH_VIDEO};       // within a stream that was opened. pack() asks for the others
    g_held = held;
}

// Returns 0, or -1 if this is no stream of ours, -2 if what comes out isn't what went in, or -3 if an older version made it. Then *outp is NULL.
static int unpack(const uint8_t *in, int64_t len, int64_t most, uint8_t **outp, int64_t *np) {        // what pack() wrote
    Rd r = {in, len, 0};
    *outp = NULL;
    *np = 0;
    if (len < 5) return -1;
    const int64_t n = (int64_t)get_u64(&r);
    if (r.n - r.i < 4 || n < 0 || n > LONGEST_FILM || (n > LONGEST_BLOCK && (r.n - r.i < 5 || in[r.i + 4] != PATH_VIDEO))) return -1;
    uint32_t sum;
    memcpy(&sum, in + r.i, 4);
    r.i += 4;
    uint8_t *const out = malloc(n + 32);
    if (!out) return -5;
    jmp_buf fault;                       // where damaged data leads: what the decoders held is lost, and nothing is given
    if (setjmp(fault)) { g_fault = NULL; free(out); return g_short ? -5 : -1; }
    g_fault = &fault;
    g_nested = 0; g_deep = 0; g_spelled = 0; g_piece = 0;
    g_block = n;
    g_held = 0; g_hold_most = least(most - NEED_LEAST - 2 * n, hold_limit(n));      // most: what the block says that it takes
    decompress_body(&r, out, n, 0);
    g_fault = NULL;
    if (check_sum(out, n) != sum) { free(out); return -2; }
    *outp = out;
    *np = n;
    return 0;
}
static int decompress(const uint8_t *in, int64_t len, uint8_t **outp, int64_t *np) {
    *outp = NULL;
    *np = 0;
    if (len >= 9 && !memcmp(in, "FST", 3) && in[3] >= '1' && in[3] <= '4') return -3;
    if (len < 9 || memcmp(in, "FST5", 4)) return -1;
    return unpack(in + 4, len - 4, INT64_MAX, outp, np);
}
// `depth` is as in compress_body(), and 4 within a path that holds what encode_plan() wrote. It doesn't grow with every path, so how many hold each other is counted too: a made-up file
// could otherwise go on until the stack is full.
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int64_t held = g_held;
    must(++g_deep <= DEEPEST && n <= LONGEST);
#ifdef HELD_LOG                                         // a build for tests: the packer has to count at least as much at each of these
    fprintf(stderr, "D %lld %d %lld\n", (long long)n, depth, (long long)g_held);
#endif
    const int64_t path = (int64_t)get_u64(r);
    must(depth < IN_EDGE || path == PATH_STORE || path == PATH_BWT);
    must(path == PATH_VIDEO || works(need_of(n)));       // frames say themselves what they take
    if (path == PATH_STORE) memcpy(out, get_bytes(r, n), n);
    else if (path == PATH_BYTES) repeats_decode(r, out, n);
    else if (path == PATH_BWT) bwt_decode(r, out, n);
    else if (path == PATH_TEXT) text_decode(r, out, n);
    else if (path == PATH_CM) cm_decode(r, out, n);
    else if (path == PATH_NUM) num_decode(r, out, n);
    else if (path == PATH_GRID) grid_decode(r, out, n);
    else if ((path == PATH_OPEN || path == PATH_PIECES) && depth < 2) open_decode(r, out, n, depth, path == PATH_PIECES);
    else if (path == PATH_COSINES && depth < 2) cosines_decode(r, out, n, depth);
    else if (path == PATH_POINTS && depth < 2) points_decode(r, out, n, depth);
    else if (path == PATH_VIDEO && depth < 3) video_decode(r, out, n, depth);
    else if (path == PATH_MIDDLE && !depth) mi_decode(r, out, n);
    else if (path == PATH_CUT && !depth) pieces_decode(r, out, n);
    else if (path == PATH_CHAIN && depth < 4) ch_decode(r, out, n);
    else if (path == PATH_TOKENS) tokens_decode(r, out, n);
    else if (path == PATH_BITS) {
        const int L = (int)get_in(r, 8, BI_MAX);
        const int64_t size = (int64_t)get_u64(r);
        Coder c;
        coder_init_dec(&c, get_bytes(r, size), size);
        bi_code(&c, out, n, L);
        must(!coder_over(&c));
    }
    else if (path == PATH_ASKED) {
        const int64_t T = get_in(r, AK_LEAST, LN_WIDEST);
        const int deep = (int)get_in(r, 1, 8);
        const int64_t size = (int64_t)get_u64(r);
        Coder c;
        coder_init_dec(&c, get_bytes(r, size), size);
        ak_code(&c, out, n, T, deep);
        must(!coder_over(&c));
    }
    else if (path == PATH_FEW) {
        uint8_t val[4] = {0};
        const int k = (int)get_in(r, 1, 4);
        memcpy(val, get_bytes(r, k), k);
        const int64_t size = (int64_t)get_u64(r);
        Coder c;
        coder_init_dec(&c, get_bytes(r, size), size);
        few_code(&c, out, n, val, k);
        must(!coder_over(&c));
    }
    else if (path == PATH_WORDS && depth < 3) {
        EnCodes c;
        const int form = (int)get_in(r, 0, 2 * EN_LISTS - 1);
        c.list = form % EN_LISTS;
        if (form < EN_LISTS) memcpy(c.mask, get_bytes(r, 16), 16); else en_usual(c.mask);
        en_codes(&c);
        const int64_t m = get_in(r, 0, n);
        uint8_t *d = hold(m);
        decompress_body(r, d, m, 3);
        en_decode(&c, d, m, out, n);
        free(d);
    }
    else if (path == PATH_TURN && depth < 2) {
        Turn t;
        t.w = (int)get_u64(r); t.swap = (int)get_u64(r) & 1; t.skip = (int)get_u64(r);
        if ((t.w != 2 && t.w != 3 && t.w != 4 && t.w != 8) || t.skip < 0 || t.skip >= t.w || t.skip > n) bad_stream();
        uint8_t *d = hold(n);
        decompress_body(r, d, n, depth + 1);
        tu_give(d, n, &t, out);
        free(d);
    }
    else if (path == PATH_RANKS && depth < 3) {
        Ranks k;
        const int form = (int)get_in(r, 0, 71);
        k.w = form >> 3; k.swap = form & 1; k.order = form >> 1 & 3;
        if (k.w < 1 || (k.w > 4 && k.w != 8) || (k.w & 1 && (form & 7) != 0 && (form & 7) != 6) || (k.order == 3 ? k.swap || k.w == 2 || k.w == 8 : k.w == 1)) bad_stream();
        k.head = get_in(r, 0, n);
        k.words = get_in(r, 0, (n - k.head) / k.w);
        k.m = get_in(r, 1, k.w == 1 ? 256 : RK_MOST);
        k.v = got(malloc(sizeof *k.v * k.m));
        if (k.order == 3) { const uint8_t *const list = get_bytes(r, k.m * k.w); for (int64_t i = 0; i < k.m; i++) { k.v[i] = 0; memcpy(&k.v[i], list + i * k.w, k.w); } }
        else {
            k.v[0] = get_u64(r);
            const int64_t size = (int64_t)get_u64(r);
            Res *res = got(malloc(sizeof *res));
            Coder c;
            res_init(res);
            coder_init_dec(&c, get_bytes(r, size), size);
            for (int64_t i = 1, a = 0, z = 0; i < k.m; i++) {
                const uint64_t d = res_code(res, &c, (int)(a * 8 + z), 0);
                k.v[i] = k.v[i - 1] + 1 + d;
                z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
            }
            if (coder_over(&c)) bad_stream();
            free(res);
        }
        const int64_t m = k.words * (k.m > 256 ? 2 : 1), rest = n - k.words * k.w;
        uint8_t *d = hold(m > rest ? m : rest);
        decompress_body(r, d, m, depth < 2 ? 2 : 3);
        rk_give(d, &k, out);
        decompress_body(r, d, rest, depth < 2 ? 2 : 3);
        memcpy(out, d, k.head);
        memcpy(out + k.head + k.words * k.w, d + k.head, rest - k.head);
        free(d); free(k.v);
    }
    else if (path == PATH_UNIT && depth < 2) {
        const int64_t R = (int64_t)get_u64(r), head = (int64_t)get_u64(r), nc = (int64_t)get_u64(r), m = (int64_t)get_u64(r);
        if (R < 4 || R > 512 || head < 0 || head >= R || head > n || nc < 1 || nc > UN_MOST || m < 0 || m > n) bad_stream();
        UnCol c[UN_MOST];
        for (int i = 0, from = 0; i < nc; i++) {
            c[i].at = (int)get_in(r, from, R);
            const int f = (int)get_u64(r);
            c[i].div = f >> 4 & 1; c[i].w = f & 12; c[i].step = f >> 1 & 1; c[i].off = f & 1;
            c[i].nb = (int)get_u64(r);
            c[i].low = unzigzag(get_u64(r)); c[i].top = (int64_t)get_u64(r);
            if (r->n - r->i < 8 || (c[i].w != 4 && c[i].w != 8) || c[i].nb < 1 || c[i].nb > 8 || c[i].at < from || c[i].at + c[i].w > R) bad_stream();
            memcpy(&c[i].u, r->p + r->i, 8);
            must(c[i].u > 0 && c[i].u <= DBL_MAX);
            r->i += 8;
            from = c[i].at + c[i].w;
        }
        uint8_t *d = hold(m);
        decompress_body(r, d, m, 2);
        un_give(d, m, (int)R, (int)head, c, (int)nc, out, n);
        free(d);
    }
    else if (path == PATH_CALIBRATED && depth < 2) {
        Calib c;
        c.be = (int)get_in(r, 0, 3); c.wide = c.be >> 1; c.be &= 1; c.M = (int)get_in(r, 1, 23); c.E = (int)unzigzag(get_in(r, 0, 1000)); c.a = (int)get_in(r, 0, 12); c.b = (int)get_in(r, 0, 12); c.q = (int)get_in(r, 0, CL_Q);
        c.head = get_in(r, 0, n); c.W = get_in(r, 1, 1 << 16); c.H = get_in(r, 1, n / 4);
        must(c.W * c.H <= (n - c.head) / 4);
        c.low = unzigzag(get_in(r, 0, 1 << 30)); c.far = get_in(r, 0, c.W * c.H);
        const int64_t N = c.W * c.H, rest = n - 4 * N, knots = cl_wide(&c) * cl_high(&c), m = 4 * (c.W + knots + c.far);
        must(m <= n);
        uint8_t *const notes = hold(m), *const k = hold((c.wide ? 4 : 3) * N), *const d = hold(rest);
        decompress_body(r, notes, m, depth < 2 ? 2 : 3);
        decompress_body(r, k, 2 * N, depth < 2 ? 2 : 3);
        decompress_body(r, k + 2 * N, c.wide ? 2 * N : N, depth < 2 ? 2 : 3);
        int32_t *const G = (int32_t *)notes + c.W;
        for (int64_t i = cl_wide(&c); i < knots; i++) G[i] = (int32_t)((uint32_t)G[i] + (uint32_t)G[i - cl_wide(&c)]);
        cl_give(&c, (const uint32_t *)notes, G, (const uint8_t *)(G + knots), k, k + 2 * N, out + c.head);
        free(k); free(notes);
        decompress_body(r, d, rest, depth < 2 ? 2 : 3);
        memcpy(out, d, (size_t)c.head);
        memcpy(out + c.head + 4 * N, d + c.head, (size_t)(rest - c.head));
        free(d);
    }
    else if (path == PATH_WRAP && depth < 2) {
        const int mark = (int)(get_u64(r) & 31);
        const int64_t m = (int64_t)get_u64(r), parts = wr_parts(n);
        if (m < 0 || m > n || r->n - r->i < 2 * parts) bad_stream();
        WrRule *w = got(malloc(sizeof *w * parts));
        memcpy(w, get_bytes(r, 2 * parts), 2 * parts);
        for (int64_t k = 0; k < parts; k++) w[k].form &= 7;
        uint8_t *d = hold(m);
        decompress_body(r, d, m, 2);
        wr_put(w, mark, d, m, out, n);
        free(d); free(w);
    }
    else if (path == PATH_DIFF && depth < 4) {
        NumText t;
        t.mode = (int)get_in(r, NT_BYTE, NT_FIELD); t.K = (int)get_in(r, 0, 9); t.mark = (int)get_in(r, 0, 255);
        const uint8_t *esc = get_bytes(r, 32);
        for (int b = 0; b < 256; b++) t.esc[b] = esc[b / 8] >> (b % 8) & 1;
        const int64_t m = get_in(r, 0, nt_most(n));
        uint8_t *d = hold(m);
        NtState *s = got(malloc(sizeof *s));
        decompress_body(r, d, m, 4);
        nt_decode(&t, s, d, m, out, n);
        free(d); free(s);
    }
    else if (path == PATH_COUNTERS && depth < 2) {
        NfRules t;
        t.rules = (int)get_in(r, NF_KINDS, NF_KINDS * NF_RULES + NF_KINDS - 1); t.kind = t.rules % NF_KINDS; t.rules /= NF_KINDS; t.mark = (int)get_in(r, 0, 255); t.minus = (int)get_in(r, 0, 255);
        const int64_t m = get_in(r, 1, n);
        const uint8_t *const by = get_bytes(r, 5 * t.rules);
        for (int k = 0; k < t.rules; k++) { const uint8_t *const b = by + 5 * k; must(b[4] < NF_OPS); t.rule[k] = (NfRule){(uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3], b[4]}; }
        uint8_t *const d = hold(m);
        NfState *const s = got(malloc(sizeof *s));
        decompress_body(r, d, m, depth);
        nf_decode(&t, s, d, m, out, n);
        free(d); free(s);
    }
    else if (path == PATH_REL && depth < 4) {
        R2A t = {0};
        t.w = (int)get_in(r, 2, 4); t.be = (int)get_in(r, 0, 1); t.s = (int)get_in(r, 1, 1 << 20); t.ph = (int)get_in(r, 0, 1 << 20); t.k = (int)get_in(r, 1, 8 * t.w);
        must(t.w != 3);
        memcpy(t.mask, get_bytes(r, 32), 32);
        decompress_body(r, out, n, 4);
        r2a_apply(out, n, &t, -1);
    }
    else if (path == PATH_JUMPS && depth < 4) {
        Jump j[JP_MOST];
        const int many = (int)get_in(r, 1, JP_MOST);
        for (int k = 0; k < many; k++) {
            j[k].shape = (int)get_in(r, 0, JP_COUNT - 1); j[k].bits = (int)get_in(r, 2, jp_width(&JP_SHAPES[j[k].shape]));
            memset(j[k].is, 0, sizeof j[k].is);
            const int classes = (int)get_in(r, 1, JP_CLASSES);
            for (int z = 0, c = -1; z < classes; z++) { c += 1 + (int)get_in(r, 0, JP_CLASSES - 1); must(c < JP_CLASSES); j[k].is[c >> 3] |= (uint8_t)(1 << (c & 7)); }
        }
        decompress_body(r, out, n, 4);
        for (int k = many; k--;) jp_apply(out, n, &j[k], 1);
    }
    else if (path == PATH_VECTORS && depth < 2) {
        const int count = (int)get_in(r, 1, UV_RUNS);
        UvRun *const v = (UvRun *)hold(count * (int64_t)sizeof *v);
        int64_t from = 0, all = 0;
        for (int i = 0; i < count; i++) {
            v[i].at = from += get_in(r, 0, n); v[i].count = get_in(r, 1, n);
            const int form = (int)get_in(r, 0, UV_FAR * 4 + 3);
            v[i].step = form / 4; v[i].k = form % 4 + 1;
            must(uv_sound(&v[i], n) && (all += v[i].count) <= n / 4);            // they lie apart, so there can't be more
        }
        decompress_body(r, out, n, depth);
        for (int i = count; i--;) uv_run(out, &v[i], 1);
        free(v);
    }
    else if (path == PATH_CORNERS && depth < 2) {
        const int count = (int)get_in(r, 1, CN_RUNS);
        CnRun *const v = (CnRun *)hold(count * (int64_t)sizeof *v);
        int64_t from = 0, corners = 0, size = 0, taken = 0;
        for (int i = 0; i < count; i++) {
            v[i].at = from + get_in(r, 0, n - from); v[i].count = get_in(r, 1, n); v[i].size = (uint32_t)get_in(r, 1, UINT32_MAX);
            const int form = (int)get_in(r, 0, 23);
            v[i].wide = form / 8 * 2; v[i].step = form % 8 + 3 * v[i].wide;
            must(cn_sound(&v[i], n));
            from = cn_end(&v[i]);
            corners += 3 * v[i].count; taken += 3 * v[i].count * v[i].wide;
            if (v[i].size > size) size = v[i].size;
        }
        const int64_t room = size * (int64_t)sizeof(CnVertex), fars = get_in(r, 0, 4 * corners), rest = n - taken;
        CnState s = {.v = (CnVertex *)hold(room)};
        uint8_t *const code = hold(corners), *const far = fars ? hold(fars) : NULL;
        decompress_body(r, code, corners, depth + 1);
        if (fars) decompress_body(r, far, fars, depth + 1);
        if (rest) decompress_body(r, out + taken, rest, depth);       // at the end of its place, so that what is put in between has room
        const uint8_t *next = out + taken;
        CnBytes y = {code, far, code + corners, far + fars};
        memset(s.v, 0, (size_t)room);
        from = 0;
        for (int i = 0; i < count; i++) {
            memmove(out + from, next, (size_t)(v[i].at - from)); next += v[i].at - from;
            must(cn_run(out, &v[i], &s, &y, 1, &next));
            from = cn_end(&v[i]);
        }
        free(s.v); free(code); free(far); free(v);
    }
    else if (path == PATH_LINKS && depth < 4) {
        const int chains = (int)get_in(r, 1, LK_CHAINS);
        LkChain *const c = got(malloc(LK_CHAINS * sizeof *c));
        int64_t count = 0, rows = 0;
        memset(c, 0, LK_CHAINS * sizeof *c);
        for (int i = 0; i < chains; i++) {
            c[i].at = get_in(r, 0, n - 1); c[i].count = get_in(r, 1, n / 8 + 1); c[i].big = (int)get_in(r, 0, 4 * LK_MOST / 2 + 1);
            c[i].step = c[i].big / 2 * 4; c[i].big &= 1;
            for (int k = 0; k < lk_fields(&c[i]); k++) {
                c[i].f[k].way = (uint8_t)get_in(r, 0, LK_WAYS - 1);
                if (c[i].f[k].way > 2) { c[i].f[k].of = (uint8_t)get_in(r, 0, (uint64_t)lk_fields(&c[i]) - 1); c[i].f[k].round = (uint8_t)get_in(r, 0, LK_ROUNDS - 1); }
            }
            c[i].rows = c[i].step ? 0 : get_in(r, 0, n / 8);
            if (c[i].rows) { c[i].table = get_in(r, 0, n - 8 * c[i].rows); c[i].by = (int)get_in(r, 0, LK_FIELDS - 1); c[i].to = (uint32_t)get_in(r, 0, UINT32_MAX); c[i].from = (uint32_t)get_in(r, 0, UINT32_MAX); }
            must((count += c[i].count) <= n / 8 + 1 && (rows += c[i].rows) <= n / 8);
        }
        decompress_body(r, out, n, 3);
        // The last step of packing is undone first, so that this holds for any chains, also if they lay across each other.
        for (int i = chains; i--;) { must(lk_sound(out, n, &c[i])); lk_chain(out, &c[i], 1); }
        for (int i = chains; i--;) if (c[i].rows) { must(lk_sound(out, n, &c[i])); lk_table(out, &c[i], 1); }
        free(c);
    }
    else if (path == PATH_SPELLED && depth < 2) spelled_decode(r, out, n);
    else if (path == PATH_SORTED && depth < 2) bz_decode(r, out, n, depth);
    else if (path == PATH_DECIMALS && depth < 2) {
        const int code = (int)get_in(r, 0, 2 * DC_FORMS - 1), mark = (int)get_in(r, 0, 255);
        const int64_t m = get_in(r, 1, n - 1);
        uint8_t *const t = hold(m);
        decompress_body(r, t, m, depth);
        must(dc_lengthen(t, m, (DcWay){code >> 1, code & 1}, (uint8_t)mark, out, n));
        free(t);
    }
    else bad_stream();
    g_held = held;
    g_deep--;
}

// ---------------------------------------------------------------- command line
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint8_t *slurp(const char *path, int64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(*n + 1);
    if (fread(b, 1, *n, f) != (size_t)*n) exit(1);
    fclose(f);
    return b;
}

#include "blocks.h"

void describe(Plan p, char *s) {
    if (p.path == PATH_NUM && p.num.dec) sprintf(s, "decimals %d-bit x%d, %d places, order %d%s", 8 * p.num.w, p.num.c, p.num.dec - 1, p.num.p, p.num.o ? " +header" : "");
    else if (p.path == PATH_NUM) sprintf(s, "numbers %d-bit x%d, order %d%s", 8 * p.num.w, p.num.c, p.num.p, p.num.o ? " +header" : "");
    else if (p.path == PATH_GRID) sprintf(s, "grid %d px x%d, %d-bit%s", p.grid.W, p.grid.C, 8 * p.grid.sb, p.grid.o ? " +header" : "");
    else if (p.path == PATH_BWT && p.mode == READ_COLUMNS) sprintf(s, "bwt, columns of %d", p.L);
    else if (p.path == PATH_CM) sprintf(s, "records of %d, mixed", p.L);
    else if (p.path == PATH_BWT && p.mode == READ_FIELDS) sprintf(s, "bwt, records by %d, fields by %d", p.R, p.F);
    else if (p.path == PATH_TEXT) sprintf(s, "text numbers, records by %d", p.R);
    else sprintf(s, "%s", PATH_NAMES[p.path]);
}

static const char *base(const char *p) { return strrchr(p, '/') ? strrchr(p, '/') + 1 : p; }

typedef struct {
    uint8_t *in, *back;
    int64_t n, m;
    Buf out;
    Plan plan;
    double tc, td;
    int ok;
} Item;

static void item_run(Item *it) {
    double t0 = now();
    compress(it->in, it->n, &it->out, &it->plan);
    double t1 = now();
    it->ok = !decompress(it->out.p, it->out.n, &it->back, &it->m);
    double t2 = now();
    it->ok = it->ok && it->m == it->n && !memcmp(it->in, it->back, it->n);
    it->tc = t1 - t0;
    it->td = t2 - t1;
}

#ifndef LARGE_BACK
#define LARGE_BACK (packed || (argc >= 4 && !strcmp(argv[1], "d")))
#endif
int main(int argc, char **argv) {
    const char *packed = NULL;                           // in the process that checks it
    if (argc >= 5 && !strcmp(argv[1], "c") && !strcmp(argv[2], "--check")) {
        argv[2] = argv[1]; argv++; argc--;
        packed = fb_begin_check();                       // before any thread is there
    }
#ifdef M_MMAP_THRESHOLD
    // Large tables go back to the system when they're freed. By itself, glibc soon keeps them, and where tables grow that leaves holes: a block that named 90 MB took 103. Found by the port to Rattle.
    if (LARGE_BACK) mallopt(M_MMAP_THRESHOLD, 1 << 17);
#endif
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    df_init();
    cs_tables();
    g_threads = omp_get_max_threads();
    if (packed) { fb_as = argv[2]; return unpack_file(packed, NULL); }
    if (argc >= 4 && !strcmp(argv[1], "c")) return pack_file(argv[2], argv[3], argc > 4 ? argv[4] : NULL);
    if (argc >= 4 && !strcmp(argv[1], "d")) return unpack_file(argv[2], argv[3]);
    if (argc >= 3 && (!strcmp(argv[1], "bench") || !strcmp(argv[1], "bench1"))) {
        if (!strcmp(argv[1], "bench1")) g_threads = 1;
        int bad = 0;
        for (int a = 2; a < argc; a++) {
            Item it = {0};
            it.in = slurp(argv[a], &it.n);
            double tc = 1e9, td = 1e9;
            for (int rep = 0; rep < 3; rep++) {   // best of 3, as the machine may be busy
                it.out.n = 0;
                item_run(&it);
                tc = it.tc < tc ? it.tc : tc;
                td = it.td < td ? it.td : td;
                if (!it.ok) break;
                free(it.back);
                it.back = NULL;
            }
            bad |= !it.ok;
            char d[128];
            describe(it.plan, d);
            printf("%-20s %9lld %9lld  %7.1f MB/s  %7.1f MB/s  %s  %s\n", base(argv[a]), (long long)it.n,
                   (long long)it.out.n, it.n / tc / 1e6, it.n / td / 1e6, it.ok ? "ok" : "BAD", d);
            fflush(stdout);
            free(it.in); free(it.back); free(it.out.p);
        }
        if (SWITCH("FAST_DEBUG")) {
            extern double g_stage[6];
            extern double g_bwt_s[2];
            fprintf(stderr, "bwt: transform %.1f ms, coding %.1f ms (trials included)\n", g_bwt_s[0] * 1e3, g_bwt_s[1] * 1e3);
            fprintf(stderr, "analysis: %.1f ms; periods %.1f, shapes %.1f, separators %.1f, starts %.1f, round 1 %.1f, round 2 %.1f\n",
                    g_analysis_s * 1e3, g_stage[0] * 1e3, g_stage[1] * 1e3, g_stage[2] * 1e3, g_stage[3] * 1e3,
                    g_stage[4] * 1e3, g_stage[5] * 1e3);
        }
        return bad;
    }
    if (argc >= 4 && !strcmp(argv[1], "batch")) {
        int T = atoi(argv[2]), nf = argc - 3;
        g_threads = 1;
        Item *items = calloc(nf, sizeof *items);
        int64_t total = 0, packed = 0;
        for (int i = 0; i < nf; i++) { items[i].in = slurp(argv[3 + i], &items[i].n); total += items[i].n; }
        // compress all, then decompress all, so the two throughputs are apart
        double t0 = now();
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
        for (int i = 0; i < nf; i++) {
            double s = now();
            compress(items[i].in, items[i].n, &items[i].out, &items[i].plan);
            items[i].tc = now() - s;
        }
        double t1 = now();
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
        for (int i = 0; i < nf; i++) {
            double s = now();
            items[i].ok = !decompress(items[i].out.p, items[i].out.n, &items[i].back, &items[i].m);
            items[i].td = now() - s;
        }
        double t2 = now();
        int bad = 0;
        for (int i = 0; i < nf; i++) {
            Item *it = &items[i];
            it->ok = it->ok && it->m == it->n && !memcmp(it->in, it->back, it->n);
            bad |= !it->ok;
            packed += it->out.n;
            char d[128];
            describe(it->plan, d);
            printf("%-20s %9lld %9lld  %7.1f MB/s  %7.1f MB/s  %s  %s\n", base(argv[3 + i]), (long long)it->n,
                   (long long)it->out.n, it->n / it->tc / 1e6, it->n / it->td / 1e6, it->ok ? "ok" : "BAD", d);
        }
        printf("batch of %d on %d threads: %lld -> %lld bytes, compress %.1f MB/s, decompress %.1f MB/s, %s\n", nf, T,
               (long long)total, (long long)packed, total / (t1 - t0) / 1e6, total / (t2 - t1) / 1e6,
               bad ? "SOME BAD" : "all ok");
        return bad;
    }
    fprintf(stderr, "usage: fast c [--check] IN OUT [SIZE OF PARTS] | fast d IN OUT | fast bench FILE... | fast bench1 FILE... | fast batch T FILE...\n");
    return 2;
}
