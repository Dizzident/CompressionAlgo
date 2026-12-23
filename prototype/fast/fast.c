// A fast engine: it reads the content, picks a way to code it, and codes it on many threads.
//
//   ./fetch.sh
//   cc -O3 -march=native -fopenmp -DLIBSAIS_OPENMP -Ilib/libsais/include fast.c lib/libsais/src/libsais.c -o fast -lzstd -lm
//   ./fast c IN OUT          compress
//   ./fast d IN OUT          decompress
//   ./fast bench FILE...     both, in memory, on all threads, with the round trip checked
//   ./fast bench1 FILE...    the same on one thread
//   ./fast batch T FILE...   all files at once, T at a time, each on one thread: the throughput
//
// Paths, chosen by trying them on a sample, never by a file's name or format:
//   numbers  words of w bytes in c channels: linear prediction refit per block, a sign-sign LMS
//            stage, and an adaptive coder for the residuals
//   grid     rows of pixels: a median predictor with bias correction, residuals coded by context
//   bwt      the Burrows-Wheeler transform, then a rank and context-mixing coder (bwtcm.h)
//   bytes    zstd at a level that keeps 100 MB/s
// Every path splits its work into independent segments, which run on their own threads.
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
#include "mixtx.h"
#include "bitcm.h"
#include "few.h"
#include "lattice.h"
#include "undeflate.h"
#include "unlzw.h"
#include "rel2abs.h"
#include "numtext.h"
#include "libsais.h"

#define MAXJOBS 64
enum { PATH_STORE = 0, PATH_BYTES = 1, PATH_NUM = 2, PATH_GRID = 3, PATH_BWT = 4, PATH_TEXT = 5, PATH_CM = 6, PATH_OPEN = 7, PATH_REL = 8, PATH_DIFF = 9, PATH_CHAIN = 10, PATH_WORDS = 11, PATH_FEW = 12, PATH_WRAP = 13, PATH_BITS = 14, PATH_UNIT = 15, PATH_TURN = 16 };
static const char *PATH_NAMES[] = {"store", "bytes", "numbers", "grid", "bwt", "text", "records", "streams unpacked", "places", "differences", "chained records", "words", "few values", "unwrapped", "rows of bits", "hidden units", "words turned"};
static int g_threads = 1;   // threads for one file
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
    while (r->i < r->n) {
        uint8_t c = r->p[r->i++];
        v |= (uint64_t)(c & 127) << s;
        s += 7;
        if (!(c & 128)) break;
    }
    return v;
}

static inline int64_t wrap(int64_t v, int bits) {
    if (bits >= 64) return v;
    int64_t m = (int64_t)1 << bits;
    v &= m - 1;
    return v >= m / 2 ? v - m : v;
}

static void run_all(void *(*fn)(void *), void *args, size_t size, int n) {
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int i = 0; i < n; i++) fn((char *)args + i * size);
}

// ---------------------------------------------------------------- bytes: zstd
static void bytes_encode(const uint8_t *in, int64_t n, Buf *out) {
    size_t cap = ZSTD_compressBound(n);
    uint8_t *tmp = malloc(cap);
    size_t z = ZSTD_compress(tmp, cap, in, n, ZSTD_LEVEL);
    put_u64(out, z);
    put(out, tmp, z);
    free(tmp);
}
static void bytes_decode(Rd *r, uint8_t *out, int64_t n) {
    int64_t z = get_u64(r);
    ZSTD_decompress(out, n, r->p + r->i, z);
    r->i += z;
}

// ---------------------------------------------------------------- bwt
typedef struct {
    uint8_t *x;              // the segment of the transform
    int64_t n;
    uint8_t *buf;
    int64_t size;
    int dec;
    const Tree *tree;
    int dc;                  // coded by distance coding (dc.h), not by ranks
} BwtJob;

static void *bwt_job(void *a) {
    BwtJob *j = a;
    if (j->dc) {
        DC *d = dc_new();
        Coder c;
        if (j->dec) coder_init_dec(&c, j->buf, j->size);
        else coder_init_enc(&c, j->buf);
        dc_code(d, &c, j->x, j->n);
        if (!j->dec) j->size = coder_finish(&c);
        dc_free(d);
        return NULL;
    }
    Rank *m = malloc(sizeof *m);
    rank_init(m);
    m->tree = j->tree;
    Coder c;
    if (j->dec) coder_init_dec(&c, j->buf, j->size);
    else coder_init_enc(&c, j->buf);
    rank_code(m, &c, j->x, j->n);
    if (!j->dec) j->size = coder_finish(&c);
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
        else coder_init_enc(&c[k], j[k].buf);
    }
    rank_code2(&m[0], &c[0], j[0].x, j[0].n, &m[1], &c[1], j[1].x, j[1].n);
    for (int k = 0; k < 2; k++) if (!j[k].dec) j[k].size = coder_finish(&c[k]);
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

// Segments of the transform to code apart. The transform puts alike contexts side by side, so a model
// that starts afresh loses little: 4 segments of a MiB cost 0.3% against 1, and 16 cost 1%.
static int bwt_segments(int64_t n) {
    int64_t s = n >> 20;
    return s < 1 ? 1 : s > 16 ? 16 : (int)s;
}

double g_bwt_s[2];
static double now(void);
// The code lengths of the tree, each coded in the context of the one before.
static void tree_put(const uint8_t *len, Buf *out) {
    uint8_t tmp[1024];
    Res *r = malloc(sizeof *r);
    res_init(r);
    Coder c;
    coder_init_enc(&c, tmp);
    for (int i = 0, prev = 0; i < 256; i++) { res_code(r, &c, prev, len[i]); prev = len[i]; }
    int64_t size = coder_finish(&c);
    put_u64(out, size);
    put(out, tmp, size);
    free(r);
}

static void tree_get(Rd *rd, uint8_t *len) {
    int64_t size = get_u64(rd);
    Res *r = malloc(sizeof *r);
    res_init(r);
    Coder c;
    coder_init_dec(&c, rd->p + rd->i, size);
    for (int i = 0, prev = 0; i < 256; i++) {
        uint32_t v = res_code(r, &c, prev, 0);
        len[i] = (uint8_t)(v > TREE_MAXLEN ? 0 : v);
        prev = len[i];
    }
    rd->i += size;
    free(r);
}

#ifndef TREE_MAX_AVG
#define TREE_MAX_AVG 650   // hundredths of a decision a byte
#endif

// Which coder for the transform t: distance coding, unless ranks code samples of it in less than
// 4/5 of its size. A small transform is its own sample. Distance coding was smaller on every
// whole dataset that takes this path but one (sum, +0.8%), yet on 8K samples, where its models
// have learned less, it lost on three of them by up to 14%. Ranks win by far where the bytes
// before predict the next byte, as in the plain transform of kennedy.xls (distance coding +65%).
#ifndef DC_SAMPLE
#define DC_SAMPLE 8192
#endif
// Set while analysis codes windows, which are only measured: the bwt path takes distance coding
// unasked, and the numbers path its plain residual coder.
static __thread int g_trial;
static int bwt_choose(const uint8_t *t, int64_t n, int S, int64_t per, const Tree *tree) {
    if (getenv("FAST_DC")) return atoi(getenv("FAST_DC"));
    if (g_trial) return 1;
    int64_t at[2] = {0, (S / 2) * per}, len[2];
    int k = n <= 2 * DC_SAMPLE ? 1 : 2;
    if (k == 1) len[0] = n;
    else for (int i = 0; i < 2; i++) len[i] = at[i] + DC_SAMPLE <= n ? DC_SAMPLE : n - at[i];
    int64_t size[2] = {0, 0};
    uint8_t *buf = malloc((size_t)(2 * (k == 1 ? n : DC_SAMPLE) + 64));
    uint8_t *x = malloc((size_t)(k == 1 ? n : DC_SAMPLE) + 1);
    for (int i = 0; i < k; i++)
        for (int coder = 0; coder < 2; coder++) {
            memcpy(x, t + at[i], (size_t)len[i]);
            BwtJob j = {x, len[i], buf, 0, 0, tree, coder};
            bwt_job(&j);
            size[coder] += j.size;
        }
    free(buf);
    free(x);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "choose: n %lld ranks %lld dc %lld\n", (long long)n, (long long)size[0], (long long)size[1]);
    return size[1] * 4 <= size[0] * 5 + 64;   // 16 bytes say nothing: the samples may be all but empty
}

static void bwt_encode_raw(const uint8_t *in, int64_t n, Buf *out) {
    int32_t r = 2;
    while (r < n / 16) r <<= 1;   // the primary index every r bytes, for inversion on many threads
    int32_t nI = (int32_t)((n - 1) / r + 1);
    int32_t *I = malloc((nI + 1) * sizeof(int32_t)), *A = malloc((n + 1) * sizeof(int32_t));
    uint8_t *t = malloc(n + 1);
    double tb0 = now();
    libsais_bwt_aux_omp(in, t, A, (int32_t)n, 0, NULL, r, I, g_threads);
    g_bwt_s[0] += now() - tb0;
    free(A);
    int S = bwt_segments(n);
    put_u64(out, (uint64_t)__builtin_ctz((unsigned)r));
    for (int i = 0; i < nI; i++) put_u64(out, (uint64_t)I[i]);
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
        jobs[s] = (BwtJob){t + st, len, malloc(len * 2 + 64), 0, 0, dc ? NULL : tree, dc};
    }
    tb0 = now();
    bwt_run(jobs, S);
    g_bwt_s[1] += now() - tb0;
    for (int s = 0; s < S; s++) {
        put_u64(out, jobs[s].size);
        put(out, jobs[s].buf, jobs[s].size);
        free(jobs[s].buf);
    }
    free(jobs); free(t); free(I); free(tree);
}

static void bwt_decode_raw(Rd *rd, uint8_t *out, int64_t n) {
    int32_t r = 1 << get_u64(rd);
    int32_t nI = (int32_t)((n - 1) / r + 1);
    int32_t *I = malloc((nI + 1) * sizeof(int32_t));
    for (int i = 0; i < nI; i++) I[i] = (int32_t)get_u64(rd);
    int S = (int)get_u64(rd);
    Tree *tree = NULL;
    uint64_t how = get_u64(rd);
    int dc = how == 2;
    if (how == 1) {
        uint8_t lens[256];
        tree_get(rd, lens);
        tree = malloc(sizeof *tree);
        tree_build(tree, lens);
    }
    uint8_t *t = malloc(n + 1);
    BwtJob *jobs = calloc(S, sizeof *jobs);
    int64_t per = (n + S - 1) / S;
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= n ? 0 : (n - st < per ? n - st : per);
        int64_t size = get_u64(rd);
        jobs[s] = (BwtJob){t + st, len, (uint8_t *)rd->p + rd->i, size, 1, tree, dc};
        rd->i += size;
    }
    bwt_run(jobs, S);
    int32_t *A = malloc((n + 1) * sizeof(int32_t));
    libsais_unbwt_aux_omp(t, out, A, (int32_t)n, NULL, r, I, g_threads);
    free(A); free(t); free(I); free(jobs); free(tree);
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
        uint8_t b = t[at[k]++];
        out[i] = b;
        if (b == R) k = 0; else if (b == F && k < MAXF - 1) k++;
    }
}

// How the bwt path reads the data first: as it is, by columns of records of L bytes, or by fields.
enum { READ_BYTES = 0, READ_COLUMNS = 1, READ_FIELDS = 2, READ_MIX = 3, READ_SLIM = 4 };

// READ_MIX: not sorted at all, but coded byte by byte by the mixing model of mixcm.h. That takes about twice as
// long, so on more than 64 KB it is used only where two windows say that it saves at least (100 - MX_PAYS)%.
#ifndef TEXT_SURE
#define TEXT_SURE 5
#endif
// Which of them pays for its time, from two windows: the slim model of mixtx.h if it is so much smaller than sorting, and
// the full one if it is smaller still. In thousandths. Where the slim one falls short by no more than TX_FAR, as it may for a
// program, the full one is asked too, at first on one window; it then has to be smaller by MX_ALONE than sorting.
#ifndef TX_PAYS
#define TX_PAYS 895
#endif
#ifndef TX_FAR
#define TX_FAR 65
#endif
#ifndef MX_ALONE
#define MX_ALONE 860
#endif
#ifndef MX_PAYS
#define MX_PAYS 970
#endif
static void mix_encode(const uint8_t *in, int64_t n, int slim, Buf *out) {
    uint8_t *x = malloc(n + 1), *b = malloc(2 * n + 64);
    memcpy(x, in, n);
    Coder c;
    coder_init_enc(&c, b);
    if (slim) tx_code(&c, x, n); else mx_code(&c, x, n);
    const int64_t size = coder_finish(&c);
    put_u64(out, size);
    put(out, b, size);
    free(x); free(b);
}
#ifndef MX_WINDOW
#define MX_WINDOW (1 << 14)
#endif
static int mix_pays(const uint8_t *in, int64_t n) {
    enum { WINDOW = MX_WINDOW };
    Buf a = {0}, b = {0}, d = {0};
    const int before = g_trial;
    int far = 0;
    int64_t first = 0;                                // what the slim one takes for the first window
    g_trial = 1;
    for (int k = 0; k < 2 && !far; k++) {
        const uint8_t *p = in + n / 4 + k * (n / 2) - WINDOW / 2;   // the first often settles it
        bwt_encode_raw(p, WINDOW, &a);
        mix_encode(p, WINDOW, 1, &b);
        if (!k) first = b.n;
        far = b.n * 1000 > a.n * (TX_PAYS + TX_FAR);
    }
    g_trial = before;
    const int slim = !far && b.n * 1000 < a.n * TX_PAYS;
    int full = !far;
    for (int k = 0; k < 2 && full; k++) {
        mix_encode(in + n / 4 + k * (n / 2) - WINDOW / 2, WINDOW, 0, &d);
        if (!slim && !k) full = d.n * 1000 < first * MX_PAYS - first * 50;
    }
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "mixing: sorting %lld, slim %.3f, full %.3f of it, for %lld bytes\n", (long long)a.n, (double)b.n / a.n, (double)d.n / a.n, (long long)n);
    full = full && d.n * 1000 < b.n * MX_PAYS && (slim || d.n * 1000 < a.n * MX_ALONE);
    free(a.p); free(b.p); free(d.p);
    return full ? READ_MIX : slim ? READ_SLIM : READ_BYTES;
}

static void bwt_encode(const uint8_t *in, int64_t n, int mode, int L, int R, int F, Buf *out) {
    if (mode == READ_BYTES && !g_trial && n > 0) {
        const int64_t start = out->n;
#ifdef TX_TRAIN
        if (getenv("TX_STREAM") && n > 1 << 16) { FILE *f = fopen(getenv("TX_STREAM"), "ab"); fwrite(in, 1, n, f); fclose(f); }
#endif
        const int mix = n <= 1 << 16 ? READ_MIX : mix_pays(in, n);
        if (mix) { put_u64(out, mix); mix_encode(in, n, mix == READ_SLIM, out); }
        if (mix && n > 1 << 16) return;
        Buf b = {0};
        put_u64(&b, READ_BYTES);
        bwt_encode_raw(in, n, &b);
        if (!mix || b.n < out->n - start) { out->n = start; put(out, b.p, b.n); }
        free(b.p);
        return;
    }
    put_u64(out, mode);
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
    int mode = (int)get_u64(rd);
    if (mode == READ_BYTES) { bwt_decode_raw(rd, out, n); return; }
    if (mode == READ_MIX || mode == READ_SLIM) {
        const int64_t size = (int64_t)get_u64(rd);
        Coder c;
        coder_init_dec(&c, rd->p + rd->i, size);
        if (mode == READ_SLIM) tx_code(&c, out, n); else mx_code(&c, out, n);
        rd->i += size;
        return;
    }
    uint8_t *t = malloc(n + 1);
    if (mode == READ_COLUMNS) {
        int L = (int)get_u64(rd);
        bwt_decode_raw(rd, t, n);
        columns(t, out, n, L, 1);
    } else {
        int R = (int)get_u64(rd), F = (int)get_u64(rd), used = (int)get_u64(rd);
        int64_t len[MAXF] = {0};
        for (int j = 0; j < used && j < MAXF; j++) len[j] = (int64_t)get_u64(rd);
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

// The first stage's prediction of sample t of channel ch, with weights q and shift sh.
static inline int64_t num_pred1(int64_t *const *X, int64_t *const *E, int ch, int64_t t, const int16_t *q, int p,
                                int nx, int sh) {
    uint64_t acc = 0;                                 // words of 8 bytes may wrap: then the prediction is poor, but the same both ways
    const int64_t lim = t < p ? t : p;
    for (int k = 0; k < lim; k++) acc += (uint64_t)q[k] * (uint64_t)X[ch][t - 1 - k];
    for (int m = 0; m < nx; m++) acc += (uint64_t)q[p + m] * (uint64_t)E[ch - 1 - m][t];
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
    int32_t s = 0;
    for (int k = 0; k < f->order; k++) s += (int32_t)a[k] * w[k];
    return (s + (1 << (f->shift - 1))) >> f->shift;
}

// After the filter's error `out` on input `in` is known.
static inline void nnf_update(NNF *f, int64_t in, int64_t out) {
    int16_t *d = f->dm + f->pos - f->order, *w = f->w;
    if (out > 0) for (int k = 0; k < f->order; k++) w[k] = (int16_t)(uint16_t)((uint16_t)w[k] - (uint16_t)d[k]);
    else if (out < 0) for (int k = 0; k < f->order; k++) w[k] = (int16_t)(uint16_t)((uint16_t)w[k] + (uint16_t)d[k]);
    int64_t a = in < 0 ? -in : in;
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
    uint64_t ad = (uint64_t)(dd < 0 ? -dd : dd);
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
    int64_t **E = malloc(C * sizeof *E);               // each channel's errors of the first stage
    for (int ch = 0; ch < C; ch++) E[ch] = calloc(j->n + 1, sizeof(int64_t));
    int64_t head = 0;
    if (!dec) {
        uint8_t *h = j->buf;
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
                    double d = (double)(j->x[ch][t] - num_pred1(j->x, E, ch, t, q0, p, 0, sh0));
                    s0 += d * d;
                }
                int with = 0;
                if (nx) {
                    int8_t sh1;
                    int16_t q1[MAXP];
                    fit_block(j->x[ch], E + ch, nx, s, e, p, q1, &sh1);
                    for (int64_t t = s; t < e; t++) {
                        double d = (double)(j->x[ch][t] - num_pred1(j->x, E, ch, t, q1, p, nx, sh1));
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
                    E[ch][t] = j->x[ch][t] - num_pred1(j->x, E, ch, t, q, p, n2, shift[b * C + ch]);
                *h++ = (uint8_t)(shift[b * C + ch] | with << 6);
                for (int k = 0; k < p + n2; k++) { *h++ = (uint8_t)q[k]; *h++ = (uint8_t)((uint16_t)q[k] >> 8); }
            }
        }
        head = h - j->buf;
    } else {
        const uint8_t *h = j->buf;
        for (int64_t b = 0; b < nb; b++)
            for (int ch = 0; ch < C; ch++) {
                int v = *h++;
                shift[b * C + ch] = (int8_t)(v & 63);
                use[b * C + ch] = (uint8_t)(v >> 6 & 1);
                int n2 = use[b * C + ch] ? num_nx(ch) : 0;
                int16_t *q = &coef[b * per + off[ch]];
                for (int k = 0; k < p + n2; k++) { q[k] = (int16_t)(h[0] | h[1] << 8); h += 2; }
            }
        head = h - j->buf;
    }
    uint8_t *body = j->buf + head;
    Res *r = malloc(C * sizeof *r);
    for (int ch = 0; ch < C; ch++) res_init(&r[ch]);
    // Analysis codes small windows many times, and only measures them: there the plain coder,
    // which is cheaper to set up.
    int plain = g_trial;
    NumRes *nr = plain ? NULL : malloc(C * sizeof *nr);
    if (!plain) for (int ch = 0; ch < C; ch++) numres_init(&nr[ch]);
    Coder c;
    if (dec) coder_init_dec(&c, body, j->size - head);
    else coder_init_enc(&c, body);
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
    int use_nn = bits <= 16;
    NNF (*nn)[2] = calloc(C, sizeof *nn);
    if (use_nn) for (int ch = 0; ch < C; ch++) { nnf_init(&nn[ch][0], NN1, NN1S); nnf_init(&nn[ch][1], NN2, NN2S); }
    // the recent sizes of the errors with the filters and without, to choose between them
    int64_t (*nc)[2] = calloc(C, sizeof *nc);
    uint32_t *avg = malloc(C * sizeof *avg);
    for (int ch = 0; ch < C; ch++) avg[ch] = 16 * 16;
    for (int64_t t = 0; t < j->n; t++) {
        for (int ch = 0; ch < C; ch++) {
            int64_t *x = j->x[ch];
            int64_t bi = (t / BLOCK) * C + ch;
            int n2 = use[bi] ? num_nx(ch) : 0;
            int64_t pred1 = num_pred1(j->x, E, ch, t, &coef[(t / BLOCK) * per + off[ch]], p, n2, shift[bi]);
            uint64_t sum2 = 0;                        // may wrap, as in num_pred1
            for (int k = 0; k < LMS; k++) sum2 += (uint64_t)(int64_t)lw[ch][k] * (uint64_t)e1[ch][k];
            const int64_t acc2 = (int64_t)sum2;
            int32_t pn1 = use_nn ? nnf_pred(&nn[ch][0]) : 0, pn2 = use_nn ? nnf_pred(&nn[ch][1]) : 0;
            int64_t pred_no = pred1 + ((acc2 + 8192) >> 14), pred_nn = pred_no + pn1 + pn2;
            int64_t pred = use_nn && nc[ch][1] <= nc[ch][0] ? pred_nn : pred_no;
            int ctx = ilog2u(avg[ch] >> 2);
            if (ctx >= RES_CTX) ctx = RES_CTX - 1;
            int64_t res;
            if (!plain) {
                int64_t dd = (pred == pred_nn ? pred_no : pred_nn) - pred;
                if (!dec) {
                    res = wrap(x[t] - pred, bits);
                    numres_code(&nr[ch], &c, res, ctx, dd);
                } else {
                    res = numres_code(&nr[ch], &c, 0, ctx, dd);
                    x[t] = wrap(pred + res, bits);
                }
            } else if (!dec) {
                res = wrap(x[t] - pred, bits);
                res_code(&r[ch], &c, ctx, zigzag(res));
            } else {
                res = unzigzag(res_code(&r[ch], &c, ctx, 0));
                x[t] = wrap(pred + res, bits);
            }
            uint64_t mag = (uint64_t)(res < 0 ? -res : res);
            uint32_t a = (uint32_t)(mag > (1u << 26) ? (1u << 26) : mag) * 16;
            avg[ch] += a / 8 - avg[ch] / 8;
            int64_t err1 = x[t] - pred1;
            E[ch][t] = err1;
            if (use_nn) {
                int64_t a0 = x[t] - pred_no, a1 = x[t] - pred_nn;
                a0 = a0 < 0 ? -a0 : a0;
                a1 = a1 < 0 ? -a1 : a1;
#ifndef NCR
#define NCR 5
#endif
                nc[ch][0] += ((a0 << 4) - nc[ch][0]) >> NCR;
                nc[ch][1] += ((a1 << 4) - nc[ch][1]) >> NCR;
                int64_t e2 = err1 - pn1;
                nnf_update(&nn[ch][0], err1, e2);
                nnf_update(&nn[ch][1], e2, e2 - pn2);
            }
            int sg = (res > 0) - (res < 0);
            for (int k = 0; k < LMS; k++) lw[ch][k] += 8 * sg * ((e1[ch][k] > 0) - (e1[ch][k] < 0));
            memmove(&e1[ch][1], &e1[ch][0], (LMS - 1) * sizeof e1[ch][0]);
            e1[ch][0] = err1;
        }
    }
    if (!dec) j->size = head + coder_finish(&c);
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
    if (c < 3 || c > MOST || look < 256 || look < 8 * c || g.o + (int64_t)g.w * c > n / 4) return g.o;
    const uint8_t *const at = in + g.o + (rows - look - 2) / 2 * g.w * c;
    float *d = malloc(sizeof(float) * c * (look + 1));
    double *same = malloc(sizeof(double) * 3 * c * c), *next = same + c * c, *L = next + c * c;
    for (int k = 0; k < c; k++) {
        float *x = d + k * (look + 1);
        double mean = 0, var = 0;
        for (int64_t t = 0; t <= look; t++) {
            x[t] = (float)wrap(word_at(at + ((t + 1) * c + k) * g.w, g.w) - word_at(at + (t * c + k) * g.w, g.w), 8 * g.w);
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
            const double v = fabs((double)wrap(word_at(at + ((t + 1) * c + k) * g.w, g.w) - word_at(at + (t * c + k) * g.w, g.w), 8 * g.w));
            most = v > most ? v : most;
        }
        for (int64_t t = 0; t < 64; t++) {
            const uint8_t *const p = in + o + (t * c + k) * g.w;
            if (fabs((double)wrap(word_at(p + c * g.w, g.w) - word_at(p, g.w), 8 * g.w)) > 8 * most + 16) far[t]++;
        }
    }
    for (int64_t t = 0; t < 64; t++) if (far[t] * 4 >= c) skip = t + 1;
    free(d); free(same);
    return o + skip * c * g.w;
}

static void num_encode(const uint8_t *in, int64_t n, NumCfg g, Buf *out) {
    if (g.c >= 3 && !g_trial) g.o = row_start(in, n, g);
    if (g.w == 2 && g.c == 1 && !g.dec && !g_trial && lapped_encode(in, n, g, out)) return;
    int64_t rows = (n - g.o) / (g.w * g.c);
    int64_t tail = g.o + rows * g.w * g.c;
    put_u64(out, g.w); put_u64(out, g.c); put_u64(out, g.p); put_u64(out, g.S); put_u64(out, g.o);
    put_u64(out, g.dec);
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
    bytes_encode(edge, g.o + (n - tail), out);
    free(edge);
    int64_t **X = num_split(in, g, rows);
    {   // the channels that others give, the last first, while all it needs is as it was
        Derived dv[DV_MAXC];
        int nd = g_trial || g.c < 3 ? 0 : dv_find(X, g.c, rows, dv);
        if (g.c >= 3) put_u64(out, nd);
        for (int i = 0; i < nd; i++) {
            const Derived *d = &dv[i];
            put(out, &d->y, 1); put(out, &d->k, 1); put(out, &d->deg, 1); put(out, d->p, d->k);
            put(out, d->mid, 4 * d->k); put(out, d->inv, 4 * d->k); put(out, d->w, 4 * d->nt);
        }
        for (int i = nd - 1; i >= 0; i--) dv_apply(&dv[i], X, 0, rows, -1, g.dec ? 64 : 8 * g.w);
        for (int ch = 0; ch < g.c; ch++) {   // the values of those with gaps, as the distances between them
            int64_t *v, m = 0;
            int given = 0;
            for (int i = 0; i < nd; i++) given |= dv[i].y == ch;
            if (!g_trial && !given) m = dv_ranks(X[ch], rows, &v, g.dec ? 64 : 8 * g.w);
            put_u64(out, m);
            if (!m) continue;
            put_u64(out, zigzag(v[0]));
            Res *res = malloc(sizeof *res);
            uint8_t *b = malloc(m * 12 + 16);
            Coder c;
            res_init(res);
            coder_init_enc(&c, b);
            for (int64_t i = 1, a = 0, z = 0; i < m; i++) {
                res_code(res, &c, (int)(a * 8 + z), (uint64_t)(v[i] - v[i - 1] - 1));
                z = a; a = ilog2u((uint64_t)(v[i] - v[i - 1] - 1)); a = a > 7 ? 7 : a;
            }
            int64_t size = coder_finish(&c);
            put_u64(out, size); put(out, b, size);
            free(b); free(res); free(v);
        }
    }
    int nj = g.S;
    NumJob *jobs = calloc(nj, sizeof *jobs);
    int64_t per = (rows + g.S - 1) / g.S;
    for (int s = 0; s < g.S; s++) {
        int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per);
        NumJob *j = &jobs[s];
        int64_t **xs = malloc(g.c * sizeof *xs);
        for (int ch = 0; ch < g.c; ch++) xs[ch] = X[ch] + st;
        *j = (NumJob){g.p, g.dec ? 64 : 8 * g.w, 0, g.c, xs, len,
                      malloc(g.c * (len * (8 + 3) + (len / BLOCK + 1) * (2 * (g.p + NXMAX) + 1)) + 64), 0};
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

static void num_decode(Rd *r, uint8_t *out, int64_t n) {
    NumCfg g;
    g.w = (int)get_u64(r);
    if (!g.w) { lapped_decode(r, out, n); return; }
    g.c = (int)get_u64(r); g.p = (int)get_u64(r); g.S = (int)get_u64(r); g.o = (int64_t)get_u64(r);
    g.dec = (int)get_u64(r);
    int64_t rows = (n - g.o) / (g.w * g.c);
    int64_t ne = 0, *epos = NULL;
    const uint8_t *eraw = NULL;
    if (g.dec) {
        ne = get_u64(r);
        epos = malloc((ne + 1) * sizeof *epos);
        uint8_t *raw = malloc(ne * g.w + 1);
        for (int64_t e = 0, last = 0; e < ne; e++) {
            last += get_u64(r);
            epos[e] = last;
            memcpy(raw + e * g.w, r->p + r->i, g.w);
            r->i += g.w;
        }
        eraw = raw;
    }
    int64_t tail = g.o + rows * g.w * g.c;
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    bytes_decode(r, edge, g.o + (n - tail));
    memcpy(out, edge, g.o);
    memcpy(out + tail, edge + g.o, n - tail);
    free(edge);
    Derived dv[DV_MAXC];
    int nd = g.c >= 3 ? (int)get_u64(r) : 0;
    for (int i = 0; i < nd; i++) {
        Derived *d = &dv[i];
        memset(d, 0, sizeof *d);
        const uint8_t *p = r->p + r->i;
        d->y = p[0]; d->k = p[1]; d->deg = p[2];
        memcpy(d->p, p + 3, d->k); p += 3 + d->k;
        d->nt = dv_terms(d->k, d->deg);
        memcpy(d->mid, p, 4 * d->k); memcpy(d->inv, p + 4 * d->k, 4 * d->k); memcpy(d->w, p + 8 * d->k, 4 * d->nt);
        r->i += 3 + d->k + 8 * d->k + 4 * d->nt;
    }
    int64_t **vals = calloc(g.c, sizeof *vals), *nv = calloc(g.c, sizeof *nv);
    for (int ch = 0; ch < g.c; ch++) {
        nv[ch] = (int64_t)get_u64(r);
        if (!nv[ch]) continue;
        int64_t *v = vals[ch] = malloc(sizeof(int64_t) * nv[ch]);
        v[0] = unzigzag(get_u64(r));
        int64_t size = (int64_t)get_u64(r);
        Res *res = malloc(sizeof *res);
        Coder c;
        res_init(res);
        coder_init_dec(&c, r->p + r->i, size);
        r->i += size;
        for (int64_t i = 1, a = 0, z = 0; i < nv[ch]; i++) {
            uint64_t d = res_code(res, &c, (int)(a * 8 + z), 0);
            v[i] = v[i - 1] + 1 + (int64_t)d;
            z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
        }
        free(res);
    }
    int nj = g.S;
    NumJob *jobs = calloc(nj, sizeof *jobs);
    int64_t **X = malloc(g.c * sizeof *X);
    for (int ch = 0; ch < g.c; ch++) X[ch] = malloc((rows + 1) * sizeof(int64_t));
    int64_t per = (rows + g.S - 1) / g.S;
    for (int s = 0; s < g.S; s++) {
        int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per);
        NumJob *j = &jobs[s];
        int64_t size = get_u64(r);
        int64_t **xs = malloc(g.c * sizeof *xs);
        for (int ch = 0; ch < g.c; ch++) xs[ch] = X[ch] + st;
        *j = (NumJob){g.p, g.dec ? 64 : 8 * g.w, 1, g.c, xs, len, (uint8_t *)r->p + r->i, size};
        r->i += size;
    }
    run_all(num_job, jobs, sizeof *jobs, nj);
    for (int i = 0; i < nj; i++) free(jobs[i].x);
    for (int ch = 0; ch < g.c; ch++) {
        if (nv[ch]) {
            const int64_t zero = dv_rank0(nv[ch], g.dec ? 64 : 8 * g.w);
            for (int64_t t = 0; t < rows; t++) {
                const int64_t k = X[ch][t] + zero;
                X[ch][t] = vals[ch][k < 0 ? 0 : k >= nv[ch] ? nv[ch] - 1 : k];
            }
        }
        free(vals[ch]);
    }
    free(vals); free(nv);
    for (int i = 0; i < nd; i++) dv_apply(&dv[i], X, 0, rows, 1, g.dec ? 64 : 8 * g.w);
    for (int ch = 0; ch < g.c; ch++) {
        for (int64_t t = 0; t < rows; t++) {
            uint64_t u = (uint64_t)X[ch][t];
            uint8_t *d = out + g.o + (t * g.c + ch) * g.w;
            if (g.dec) { dec_to(X[ch][t], g.w, g.dec - 1, d); continue; }
            for (int b = 0; b < g.w; b++) d[b] = (uint8_t)(u >> (8 * b));
        }
        free(X[ch]);
    }
    for (int64_t e = 0; e < ne; e++) memcpy(out + g.o + epos[e] * g.w, eraw + e * g.w, g.w);
    free(epos); free((void *)eraw);
    free(X);
    free(jobs);
}

// Samples that are a lossy codec's output, as the blocks that they came from, then what the blocks
// leave of them, then the samples that no block explains, as numbers.
static int lapped_encode(const uint8_t *in, int64_t n, NumCfg g, Buf *out) {
    static __thread int inside;                    // the samples left over are coded as they are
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
    LapModel *m = malloc(sizeof *m);
    lap_model(m);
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
    uint8_t *buf = malloc(total * 3 + cnt * 200 + N * 5 + 64);
    Coder c;
    coder_init_enc(&c, buf);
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
    put_u64(out, size); put(out, buf, size);
    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lapped: %d runs, %d blocks, %ld of %ld samples in %ld bytes\n", runs, cnt, (long)got, (long)N, (long)size);
    // the bytes around the samples, then the samples left over
    int64_t tail = g.o + 2 * N;
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    memcpy(edge, in, g.o);
    memcpy(edge + g.o, in + tail, n - tail);
    bytes_encode(edge, g.o + (n - tail), out);
    inside = 1;
    num_encode((uint8_t *)x, 2 * left, (NumCfg){2, 1, g.p, left > 65536 ? g.S : 1, 0, 0}, out);
    inside = 0;
    free(edge); free(buf); free(m); free(sum); free(q); free(lev); free(y); free(blk); free(x);
    return 1;
}

static void lapped_decode(Rd *r, uint8_t *out, int64_t n) {
    lap_init();
    int64_t o = (int64_t)get_u64(r), N = (n - o) / 2;
    int runs = (int)get_u64(r), cnt = 0, room = 0;
    LapModel *m = malloc(sizeof *m);
    lap_model(m);
    for (int t = 0; t < 2; t++) {
        uint8_t depth[16];
        for (int i = 0; i < 16; i += 2) { uint8_t v = r->p[r->i++]; depth[i] = v & 15; depth[i + 1] = v >> 4; }
        int leaf = 0, node = 1;
        ztree_build(&m->zt[t], depth, &leaf, &node, 0, 16);
    }
    int64_t start[65];
    int num[65], first[65];
    for (int i = 0; i < runs; i++) { start[i] = (int64_t)get_u64(r); num[i] = (int)get_u64(r); first[i] = (int)get_u64(r); room += num[i]; }
    int64_t size = get_u64(r);
    Coder c;
    coder_init_dec(&c, r->p + r->i, size);
    r->i += size;
    LapBlk *blk = malloc(sizeof(LapBlk) * (room + 1));
    int16_t *q = malloc(2 * (N + 8 * LP_LONG)), *lev = malloc(2 * (N + 8 * LP_LONG)), *x = malloc(2 * N + 2), y[LP_POSTS];
    double *sum = calloc(N, sizeof(double));
    int64_t at = 0, left = 0;
    for (int i = 0; i < runs; i++) {
        LapBlk *b = blk + cnt;
        int16_t *qq = q, *ll = lev;
        b[0] = (LapBlk){at + start[i], (uint8_t)(first[i] & 1), (uint8_t)(first[i] >> 1), 0};
        for (int j = 0; j < num[i]; j++) {
            if (j) b[j] = (LapBlk){b[j - 1].c + (lp_m(b[j - 1].t) + lp_m(b[j - 1].r)) / 2, b[j - 1].r, b[j - 1].t, 0};
            lap_block(m, &c, b + j, y, ll, qq);
            qq += lp_m(b[j].t); ll += lp_m(b[j].t);
        }
        cnt += num[i];
        lap_synth(b, num[i], q, lev, sum, N);
        lap_rest(m, &c, sum, x, b->c, b[num[i] - 1].c);
        left += b->c - at;
        at = b[num[i] - 1].c;
    }
    left += N - at;
    int64_t tail = o + 2 * N;
    uint8_t *edge = malloc(o + (n - tail) + 1);
    bytes_decode(r, edge, o + (n - tail));
    memcpy(out, edge, o);
    memcpy(out + tail, edge + o, n - tail);
    int16_t *more = malloc(2 * left + 2), *mm = more;
    num_decode(r, (uint8_t *)more, 2 * left);
    at = 0;
    for (int i = 0, k = 0; i <= runs; i++) {
        int64_t to = i < runs ? blk[k].c : N;
        memcpy(x + at, mm, 2 * (to - at));
        mm += to - at;
        if (i < runs) { k += num[i]; at = blk[k - 1].c; }
    }
    memcpy(out + o, x, 2 * N);
    free(more); free(edge); free(sum); free(x); free(q); free(lev); free(blk); free(m);
}

// ---------------------------------------------------------------- grid
// A band of rows, all planes, pixel by pixel. Each plane is predicted by a blend of five simple
// predictors, each weighted by how wrong it was just around the pixel. The residual is coded in a
// context of the errors nearby and, for the planes after the first, of the first plane's residual
// at the same pixel, which also corrects the prediction's bias.
#define NPRED 6
// The least-squares predictor's inputs: 4 pixels of this row, from two to the left on, then 35 of the five rows above; the last few
// are of the planes before.
#define GLEFT 4
#define GUPS 35
#define GSP (GLEFT + GUPS)
#define GK (GSP + 4)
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
#define OLS_ROWS 64        // rows a set of its weights covers
#define OLS_Q 12           // fractional bits of its weights
#define GCTX 16
typedef struct {
    int32_t *x[4];           // the band's rows of each plane
    int64_t rows;
    int W, C, lo[4], hi[4], dec;
    uint8_t *buf;
    int64_t size;
    ZTree zt[4];
} GridJob;

static inline int med(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    return c >= mx ? mn : c <= mn ? mx : a + b - c;
}

// Codes a residual u >= 0: its bit length z by the plane's tree, then the two bits
// below the leading one, then the rest as they are. Each adaptive decision mixes three counters,
// one from each context, with weights for that decision in context ca (on the photos and mr,
// 0.6% to 0.8% smaller than weights for the decision alone).
#ifndef RADAPT
#define RADAPT 3             // bits below the leading one with adaptive probabilities
#endif
#define RNODES (32 + 32 * (1 << RADAPT))
#ifndef HBITS
#define HBITS 22             // the most entries of the hashed context: 16 MB
#endif
typedef struct {
    Ctr ta[64 * RNODES], tb[128 * 5 * RNODES], tc[64 * 9 * RNODES];
    float w[RNODES * 64 * 8];   // mixing weights by decision and context ca: five, the bias's, and none
    Ctr *th;                 // a fourth context, of exact values, hashed, shared by the planes
    uint32_t hb, hb2;        // this sample's slots
    int rate;                // the mixer's, 16 times
    int two;                 // a second hashed context: for the third plane, the second's exact value
    int tn;                  // the decisions of the tree for the bit length: those below tn
    int hbits;               // log2 of the entries of th
    ZTree zt;
    uint8_t ra[64], rb[128 * 5], rc[64 * 9];   // which rows of ta, tb, tc and w are set up
} ResMix;

#ifndef GR_L0
#define GR_L0 7
#endif
#ifndef GR_W0
#define GR_W0 100
#endif
#ifndef GR_LIM
#define GR_LIM 120
#endif
#ifndef GR_L1
#define GR_L1 0
#endif
#ifndef GR_LC
#define GR_LC 32768
#endif
// Rows of the tables are set up when first used: analysis codes small windows, which use few.
static void resmix_init(ResMix *r, int two) {
    r->two = two;
    r->rate = GR_L0 + GR_L1;
    memset(r->ra, 0, sizeof r->ra);
    memset(r->rb, 0, sizeof r->rb);
    memset(r->rc, 0, sizeof r->rc);
    r->th = NULL;
    r->hb = 0;
}

static __attribute__((always_inline)) inline int resmix_bit(ResMix *r, Coder *c, int bit, int node, int ca, int cb, int cc) {
    const int hn = node < r->tn ? node : r->tn + ((node - 32) & 15);
    Ctr *const at[5] = {&r->ta[ca * RNODES + node], &r->tb[cb * RNODES + node], &r->tc[cc * RNODES + node], &r->th[r->hb + hn], &r->th[r->hb2 + hn]};
    return mix8(c, bit, at, 5, r->two, &r->w[(ca * RNODES + node) * 8], (float)r->rate * M8_RATE, GR_LIM);
}

static inline void resmix_rows(ResMix *r, int ca, int cb, int cc) {
    if (__builtin_expect(!r->ra[ca], 0)) {
        r->ra[ca] = 1;
        for (int i = 0; i < RNODES; i++) r->ta[ca * RNODES + i] = CTR_INIT;
        float *w = &r->w[ca * RNODES * 8];
        for (int i = 0; i < RNODES * 8; i++) w[i] = i % 8 >= 4 + r->two ? 0 : GR_W0 / (100.0f * (float)(4 + r->two));
    }
    if (__builtin_expect(!r->rb[cb], 0)) {
        r->rb[cb] = 1;
        for (int i = 0; i < RNODES; i++) r->tb[cb * RNODES + i] = CTR_INIT;
    }
    if (__builtin_expect(!r->rc[cc], 0)) {
        r->rc[cc] = 1;
        for (int i = 0; i < RNODES; i++) r->tc[cc * RNODES + i] = CTR_INIT;
    }
}

static __attribute__((always_inline)) inline uint32_t resmix_code(ResMix *r, Coder *c, uint32_t u, int ca, int cb, int cc) {
    resmix_rows(r, ca, cb, cc);
    int z = c->dec ? 0 : ilog2u(u), node = 1;
    while (node < ZLEAF) node = r->zt.kid[node][resmix_bit(r, c, z >= r->zt.t[node], node, ca, cb, cc)];
    z = node - ZLEAF;
    if (z <= 0) return 0;
    uint32_t v = 1;
    int below = z - 1, adapt = below < RADAPT ? below : RADAPT;
    for (int i = 0; i < adapt; i++) {
        int bit = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
        v = (v << 1) | (uint32_t)resmix_bit(r, c, bit, 32 + (z & 31) * (1 << RADAPT) + (int)v, ca, cb, cc);
    }
    for (int i = adapt; i < below; i++) {
        int bit = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
        v = (v << 1) | (uint32_t)code(c, bit, 2048);
    }
    return v;
}

typedef struct {
    ResMix res;
    int depth;               // levels of the tree for the bit length of a residual
    int32_t bsum[GCTX * 4 * 7], bcnt[GCTX * 4 * 7];
    int32_t ow[GK];          // weights of the least-squares predictor, OLS_Q fractional bits
    Res wres;                // codes the changes of those weights
    int32_t *perr[2];        // NPRED errors a pixel, for this row and the one above
    int32_t *ferr[2];        // the final residual's size, the same
    int32_t *pad;            // this row and the seven above, each lengthened by its first and last pixel
    int32_t *above;          // the part of the least-squares prediction that the rows above give, for each pixel of the row
    int32_t less;            // the weights' sum, for the pixel to the left that all inputs are less
} PlaneState;

// 2^40 / s^2 for s below 4096, and 2^16 / n for the bias counts: tables instead of divisions.
// 256 log2(x) for x below 65536
static int32_t LOG2T[65536];
#define LOG2_256(x) LOG2T[x]
static int64_t INVSQ[4096];
static int32_t INV64[65];
static void grid_tables(void) {
    for (int s = 1; s < 4096; s++) INVSQ[s] = ((int64_t)1 << 40) / ((int64_t)s * s) + 1;
    for (int n = 1; n <= 64; n++) INV64[n] = (1 << 16) / n;
    for (int x = 1; x < 65536; x++) LOG2T[x] = (int32_t)lrint(256.0 * log2((double)x));
}
static inline int64_t inv_sq(int64_t s) {
    int k = 0;
    while (s >= 4096) { s >>= 1; k++; }
    return (INVSQ[s] >> (2 * k)) + 1;
}

// The weights of the least-squares predictor for some rows of plane ch, all inputs as differences from the pixel to the left. For the
// planes after the first, also how the planes before change at this pixel. The fit is held to the weights
// before, so that what doesn't matter stays as it is and costs nothing to send.
static void grid_fit(const GridJob *g, int ch, int64_t y0, int64_t y1, const int32_t *was, int32_t *qw) {
    enum { RUN = 256 };
    const int W = g->W, np = ch < 2 ? ch : 2, K = GSP + 2 * np;
    const int64_t step = (y1 - y0) * W < 1 << 13 ? 1 : GSTEP;             // every so many rows
    static __thread float z[GK + 1][RUN] __attribute__((aligned(64)));   // the inputs, then the target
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
                for (int i = 0; i < m; i++) { z[GSP + 2 * p][i] = (float)(pr[i] - pr[i - 1]); z[GSP + 2 * p + 1][i] = (float)(pr[i] - pr[i - W]); }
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

static __attribute__((always_inline)) inline void grid_run_way(GridJob *g, const int dec) {
    int W = g->W, C = g->C;
    PlaneState *ps = malloc(C * sizeof *ps);
    (void)RES_CTX;
    // about four entries for each sample, so that the trials' small windows set up small tables
    int hbits = ilog2u((uint32_t)(g->rows * W * C < (1 << 30) ? g->rows * W * C : (1 << 30))) + 3;
    hbits = hbits < 12 ? 12 : hbits > HBITS ? HBITS : hbits;
    Ctr *th = malloc(sizeof(Ctr) << hbits);
    for (int i = 0; i < 1 << hbits; i++) th[i] = CTR_INIT;
    for (int ch = 0; ch < C; ch++) {
        resmix_init(&ps[ch].res, ch >= 2);
        int zmax = ilog2u((uint32_t)(2 * (g->hi[ch] - g->lo[ch]) + 1));
        ps[ch].depth = ilog2u((uint32_t)zmax);
        ps[ch].res.th = th;
        ps[ch].res.hbits = hbits;
        ps[ch].res.tn = 1 << ps[ch].depth;
        ps[ch].res.zt = g->zt[ch];
        memset(ps[ch].bsum, 0, sizeof ps[ch].bsum);
        memset(ps[ch].ow, 0, sizeof ps[ch].ow);
        res_init(&ps[ch].wres);
        memset(ps[ch].bcnt, 0, sizeof ps[ch].bcnt);
        for (int k = 0; k < 2; k++) {
            ps[ch].perr[k] = calloc((size_t)(W + 2) * NPRED, sizeof(int32_t));
            ps[ch].ferr[k] = calloc(W + 2, sizeof(int32_t));
        }
        ps[ch].pad = malloc((size_t)(W + 2 * GPAD) * 8 * sizeof(int32_t));
        ps[ch].above = malloc((size_t)W * sizeof(int32_t));
    }
    Coder c;
    if (dec) coder_init_dec(&c, g->buf, g->size);
    else coder_init_enc(&c, g->buf);
    c.dec = dec;
    for (int64_t y = 0; y < g->rows; y++) {
        if (y % OLS_ROWS == 0)
            for (int ch = 0; ch < C; ch++) {
                PlaneState *P = &ps[ch];
                int32_t qw[GK];
                if (!dec) grid_fit(g, ch, y, y + OLS_ROWS < g->rows ? y + OLS_ROWS : g->rows, P->ow, qw);
                P->less = 0;
                for (int k = 0; k < GSP + 2 * (ch < 2 ? ch : 2); k++) {
                    const int cx = k < GSP ? k / 2 : k - GSP + GSP / 2;
                    if (!dec) res_code(&P->wres, &c, cx, zigzag(qw[k] - P->ow[k]));
                    else qw[k] = P->ow[k] + (int32_t)unzigzag(res_code(&P->wres, &c, cx, 0));
                    P->ow[k] = qw[k];
                    if (k < GSP) P->less += qw[k];
                }
            }
        for (int ch = 0; ch < C; ch++) {
            PlaneState *P = &ps[ch];
            P->res.rate = cooled(GR_L0, GR_L1, GR_LC, y * W);
            const int64_t len = W + 2 * GPAD;
            if (y) {
                // the row above is known now; at the second row it stands for those that aren't there
                int32_t *last = P->pad + ((y - 1) & 7) * len;
                for (int i = 0; i < GPAD; i++) { last[i] = last[GPAD]; last[GPAD + W + i] = last[GPAD + W - 1]; }
                if (y == 1) for (int k = 1; k < 8; k++) memcpy(P->pad + k * len, last, len * sizeof(int32_t));
                int32_t *cur = P->pad + (y & 7) * len;
                memset(P->above, 0, W * sizeof(int32_t));
                for (int k = 0; k < GUPS; k++) {
                    const int32_t *restrict from = P->pad + ((y - GUP[k][0]) & 7) * len + GPAD + GUP[k][1];
                    int32_t *restrict to = P->above;
                    const uint32_t w = (uint32_t)P->ow[GLEFT + k];
                    for (int x = 0; x < W; x++) to[x] = (int32_t)((uint32_t)to[x] + w * (uint32_t)from[x]);
                }
                const int32_t first = last[GPAD];
                for (int i = 0; i < GPAD; i++) cur[i] = first;
            } else for (int i = 0; i < GPAD; i++) P->pad[i] = g->lo[ch];
        }
        for (int x = 0; x < W; x++) {
            int e0 = 0;   // the first plane's residual at this pixel
            for (int ch = 0; ch < C; ch++) {
                PlaneState *P = &ps[ch];
                int32_t *row = g->x[ch] + y * W, *up = y ? row - W : NULL;
                int lo = g->lo[ch], hi = g->hi[ch], span = hi - lo + 1;
                int a = x ? row[x - 1] : (up ? up[x] : lo);
                int b = up ? up[x] : a;
                int cc = up && x ? up[x - 1] : b;
                int d = up && x + 1 < W ? up[x + 1] : b;
                int pr[NPRED];
                pr[0] = a;
                pr[1] = b;
                pr[2] = a + b - cc;
                pr[3] = (a + d + 1) >> 1;
                pr[4] = med(a, b, cc);
                pr[5] = a;
                if (y) {                           // sums of 32 bits that may wrap: what is left of them fits
                    const int32_t *const cur = P->pad + (y & 7) * (int64_t)(W + 2 * GPAD) + GPAD + x;
                    uint32_t acc = (uint32_t)P->above[x] - (uint32_t)P->less * (uint32_t)a;
                    for (int k = 0; k < GLEFT; k++) acc += (uint32_t)P->ow[k] * (uint32_t)cur[-2 - k];
                    for (int p = 0; p < ch && p < 2; p++) {
                        const int32_t *const q = g->x[p] + y * W + x;
                        const int32_t v = q[0], pb = q[-W], pa = x ? q[-1] : pb;
                        acc += (uint32_t)P->ow[GSP + 2 * p] * (uint32_t)(v - pa) + (uint32_t)P->ow[GSP + 2 * p + 1] * (uint32_t)(v - pb);
                    }
                    const int64_t o = a + (int64_t)((int32_t)(acc + (1u << (OLS_Q - 1))) >> OLS_Q);
                    pr[5] = (int)(o < lo - span ? lo - span : o > hi + span ? hi + span : o);
                }
                int32_t *pe = P->perr[y & 1], *pu = P->perr[(y & 1) ^ 1];
                int32_t *fe = P->ferr[y & 1], *fu = P->ferr[(y & 1) ^ 1];
                int64_t num = 0, den = 0;
                for (int k = 0; k < NPRED; k++) {
                    int64_t s = 1 + (x ? pe[(x - 1) * NPRED + k] : 0);
                    if (y) {
                        s += pu[x * NPRED + k];
                        s += x ? pu[(x - 1) * NPRED + k] : 0;
                        s += x + 1 < W ? pu[(x + 1) * NPRED + k] : 0;
                    }
                    int64_t wgt = inv_sq(s);
                    num += wgt * pr[k];
                    den += wgt;
                }
                int pred = (int)((num + den / 2) / den);
                int E = (x ? fe[x - 1] : 0) + (y ? fu[x] + (x ? fu[x - 1] : 0) + (x + 1 < W ? fu[x + 1] : 0) : 0);
                int act = abs(a - cc) + abs(b - cc) + abs(d - b);
                int q = ilog2u((uint32_t)(E + act / 2));
                if (q >= GCTX) q = GCTX - 1;
                int gq = 0, e0q = 3;
                if (ch) {
                    int m = abs(e0);
                    gq = m == 0 ? 0 : m < 3 ? 1 : m < 8 ? 2 : 3;
                    e0q = e0 < -7 ? 0 : e0 < -2 ? 1 : e0 < 0 ? 2 : e0 == 0 ? 3 : e0 < 3 ? 4 : e0 < 8 ? 5 : 6;
                }
                int bc = ((q * 4) + (a > b) * 2 + (b > d)) * 7 + e0q;
                pred += (int)(((int64_t)P->bsum[bc] * INV64[P->bcnt[bc]]) >> 16);
                pred = pred < lo ? lo : pred > hi ? hi : pred;
                int ca = q * 4 + gq;   // < 64
                // the texture: which neighbors lie above the prediction, with the activity
                int cb = ((a > pred) | (b > pred) << 1 | (cc > pred) << 2 | (d > pred) << 3) * 8 + (q >> 1);
                int ew = x ? fe[x - 1] : 0, en = y ? fu[x] : 0;
                int qw = ew == 0 ? 0 : ew < 2 ? 1 : ew < 4 ? 2 : ew < 8 ? 3 : ew < 16 ? 4 : ew < 32 ? 5 : ew < 64 ? 6 : 7;
                int qn = en == 0 ? 0 : en < 2 ? 1 : en < 4 ? 2 : en < 8 ? 3 : en < 16 ? 4 : en < 32 ? 5 : en < 64 ? 6 : 7;
                int ccx = qw * 8 + qn;
#ifndef GDIS
#define GDIS 1
#endif
#if GDIS
                {   // how far the least-squares predictor is from the blend: where they disagree, the
                    // error is larger and leans toward it
                    int dd = pr[5] - pred, ad = dd < 0 ? -dd : dd;
                    int dq = ad == 0 ? 0 : ad < 3 ? 1 : ad < 8 ? 2 : ad < 24 ? 3 : 4;
                    dq = dd < 0 ? 9 - dq : dq;
                    if (dq == 9) dq = 0;
                    ccx = ccx * 9 + dq;
                }
#endif
#ifndef GDIS2
#define GDIS2 1
#endif
#if GDIS2
                {
                    int sp;
#if GDIS2 == 1
                    sp = abs(pr[4] - pred);
#else
                    int mx = pr[0], mn = pr[0];
                    for (int k = 1; k < NPRED; k++) { mx = pr[k] > mx ? pr[k] : mx; mn = pr[k] < mn ? pr[k] : mn; }
                    sp = (mx - mn) / 2;
#endif
                    cb = cb * 5 + (sp == 0 ? 0 : sp < 3 ? 1 : sp < 8 ? 2 : sp < 24 ? 3 : 4);
                }
#endif
                {
                    uint32_t hh;
#ifndef HCTX
#define HCTX 2
#endif
#if HCTX == 1
                    hh = (uint32_t)pred * 0x9E3779B1u;
#elif HCTX == 2
                    hh = (uint32_t)(pred + ch * 0x10000) * 0x9E3779B1u;
                    for (int p = 0; p < ch; p++) hh = (hh ^ (uint32_t)g->x[p][y * W + x]) * 0x85EBCA6Bu;
#elif HCTX == 3
                    hh = (uint32_t)pred * 0x9E3779B1u ^ (uint32_t)(a - pred) * 0xC2B2AE35u;
                    for (int p = 0; p < ch; p++) hh = (hh ^ (uint32_t)g->x[p][y * W + x]) * 0x85EBCA6Bu;
#elif HCTX == 5
                    hh = (uint32_t)pred * 0x9E3779B1u;
                    for (int p = 0; p < ch; p++) hh = (hh ^ (uint32_t)g->x[p][y * W + x]) * 0x85EBCA6Bu;
                    hh = (hh ^ (uint32_t)((x & 1) | (y & 1) << 1)) * 0xC2B2AE35u;
#elif HCTX == 6
                    hh = (uint32_t)pred * 0x9E3779B1u;
                    for (int p = 0; p < ch; p++) hh = (hh ^ (uint32_t)g->x[p][y * W + x]) * 0x85EBCA6Bu;
                    hh = (hh ^ (uint32_t)(a - pred + 512) << 10) * 0xC2B2AE35u;
#elif HCTX == 7
                    hh = (uint32_t)pred * 0x9E3779B1u;
                    for (int p = 0; p < ch; p++) hh = (hh ^ (uint32_t)(g->x[p][y * W + x] - (x ? g->x[p][y * W + x - 1] : 0) + 512)) * 0x85EBCA6Bu;
#elif HCTX == 4
                    hh = (uint32_t)(pred - a) * 0x9E3779B1u;
                    if (ch) hh = (hh ^ (uint32_t)(e0 + 1024) ^ (uint32_t)(g->x[ch - 1][y * W + x] - pred) << 12) * 0x85EBCA6Bu;
#endif
                    hh ^= hh >> 15;
                    hh *= 0x2C1B3C6Du;
                    hh ^= hh >> 13;
                    {
                        uint32_t sz = (uint32_t)P->res.tn + 16, ns = (1u << P->res.hbits) / sz;
                        P->res.hb = (uint32_t)(((uint64_t)hh * ns) >> 32) * sz;
                        if (ch >= 2) {
                            uint32_t h2 = (uint32_t)(pred + 3 + ch * 0x10000) * 0x9E3779B1u;
                            h2 = (h2 ^ (uint32_t)g->x[ch - 1][y * W + x]) * 0x85EBCA6Bu;
                            h2 ^= h2 >> 15;
                            h2 *= 0x2C1B3C6Du;
                            h2 ^= h2 >> 13;
                            P->res.hb2 = (uint32_t)(((uint64_t)h2 * ns) >> 32) * sz;
                        }
                    }
                }
                int e, v;
                if (!dec) {
                    v = row[x];
                    e = v - pred;
                    if (e < -span / 2) e += span; else if (e > (span - 1) / 2) e -= span;
#ifdef GRID_PLAIN
                    res_code(&P->wres, &c, 16 + ca % 48, zigzag(e));
#else
                    resmix_code(&P->res, &c, (uint32_t)zigzag(e), ca, cb, ccx);
#endif
                } else {
#ifdef GRID_PLAIN
                    e = (int)unzigzag(res_code(&P->wres, &c, 16 + ca % 48, 0));
#else
                    e = (int)unzigzag(resmix_code(&P->res, &c, 0, ca, cb, ccx));
#endif
                    v = pred + e;
                    if (v < lo) v += span; else if (v > hi) v -= span;
                    row[x] = v;
                }
                for (int k = 0; k < NPRED; k++) pe[x * NPRED + k] = abs(v - pr[k]);
                fe[x] = abs(e);
                P->pad[(y & 7) * (int64_t)(W + 2 * GPAD) + GPAD + x] = v;
                P->bsum[bc] += e;
                if (++P->bcnt[bc] >= 64) { P->bsum[bc] /= 2; P->bcnt[bc] /= 2; }
                if (ch == 0) e0 = e;
            }
        }
    }
    if (!dec) g->size = coder_finish(&c);
    for (int ch = 0; ch < C; ch++)
    {
        for (int k = 0; k < 2; k++) { free(ps[ch].perr[k]); free(ps[ch].ferr[k]); }
        free(ps[ch].pad); free(ps[ch].above);
    }
    free(ps);
    free(th);
}
static void grid_run(GridJob *g) { if (g->dec) grid_run_way(g, 1); else grid_run_way(g, 0); }
static void *grid_job(void *a) { grid_run(a); return NULL; }

// The planes P, each W to a row, in S bands that each have their own coder.
static void planes_encode(int32_t **P, int C, int W, int64_t rows, int S, Buf *out) {
    int64_t px = rows * W;
    int lo[4], hi[4];
    ZTree zt[4];
    for (int ch = 0; ch < C; ch++) {
        lo[ch] = 1 << 30; hi[ch] = -(1 << 30);
        for (int64_t i = 0; i < px; i++) {
            lo[ch] = P[ch][i] < lo[ch] ? P[ch][i] : lo[ch];
            hi[ch] = P[ch][i] > hi[ch] ? P[ch][i] : hi[ch];
        }
        if (px == 0) lo[ch] = hi[ch] = 0;
        put_u64(out, zigzag(lo[ch])); put_u64(out, zigzag(hi[ch]));
        // what the tree is shaped by: the errors of the median predictor, on one row in four
        int64_t cnt[32] = {0};
        for (int64_t y = 1; y < rows; y += 4)
            for (int x = 1; x < W; x++) {
                const int32_t *q = P[ch] + y * W + x;
                cnt[ilog2u((uint32_t)zigzag(q[0] - med(q[-1], q[-W], q[-W - 1])))]++;
            }
        int leaves = ilog2u((uint32_t)(2 * (hi[ch] - lo[ch]) + 1)) + 1;
        for (int i = leaves; i < 32; i++) cnt[leaves - 1] += cnt[i];
        uint8_t depth[32];
        ztree_depths(cnt, leaves, depth);
        put(out, depth, leaves);
        int leaf = 0, node = 1;
        memset(&zt[ch], 0, sizeof zt[ch]);
        ztree_build(&zt[ch], depth, &leaf, &node, 0, leaves);
    }
    int nj = S;
    GridJob *jobs = calloc(nj, sizeof *jobs);
    int64_t per = (rows + S - 1) / S;
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per);
        GridJob *j = &jobs[s];
        *j = (GridJob){{0}, len, W, C, {0}, {0}, 0, malloc(len * W * C * 4 + 64), 0};
        for (int ch = 0; ch < C; ch++) { j->x[ch] = P[ch] + st * W; j->lo[ch] = lo[ch]; j->hi[ch] = hi[ch]; j->zt[ch] = zt[ch]; }
    }
    run_all(grid_job, jobs, sizeof *jobs, nj);
    for (int i = 0; i < nj; i++) {
        put_u64(out, jobs[i].size);
        put(out, jobs[i].buf, jobs[i].size);
        free(jobs[i].buf);
    }
    free(jobs);
}

static void planes_decode(Rd *r, int32_t **P, int C, int W, int64_t rows, int S) {
    int lo[4], hi[4];
    ZTree zt[4];
    for (int ch = 0; ch < C; ch++) {
        lo[ch] = (int)unzigzag(get_u64(r)); hi[ch] = (int)unzigzag(get_u64(r));
        int leaves = ilog2u((uint32_t)(2 * (hi[ch] - lo[ch]) + 1)) + 1, leaf = 0, node = 1;
        memset(&zt[ch], 0, sizeof zt[ch]);
        ztree_build(&zt[ch], r->p + r->i, &leaf, &node, 0, leaves);
        r->i += leaves;
    }
    int nj = S;
    GridJob *jobs = calloc(nj, sizeof *jobs);
    int64_t per = (rows + S - 1) / S;
    for (int s = 0; s < S; s++) {
        int64_t st = s * per, len = st >= rows ? 0 : (rows - st < per ? rows - st : per);
        int64_t size = get_u64(r);
        GridJob *j = &jobs[s];
        *j = (GridJob){{0}, len, W, C, {0}, {0}, 1, (uint8_t *)r->p + r->i, size};
        for (int ch = 0; ch < C; ch++) { j->x[ch] = P[ch] + st * W; j->lo[ch] = lo[ch]; j->hi[ch] = hi[ch]; j->zt[ch] = zt[ch]; }
        r->i += size;
    }
    run_all(grid_job, jobs, sizeof *jobs, nj);
    free(jobs);
}

// Channels that were computed from three others (lattice.h): codes those others. Returns 0, with
// nothing written, if the pixels do not look like that.
static int lattice_encode(const uint8_t *rgb, int W, int64_t rows, int S, Buf *out) {
    Lattice L;
    int64_t px = rows * W;
    if (!lt_find(rgb, px, W, &L) || !lt_reduce(rgb, px, W, &L)) return 0;
    int32_t *K[3], *Q[3] = {NULL};
    for (int i = 0; i < 3; i++) K[i] = malloc((px + 1) * sizeof(int32_t));
    int64_t bad = lt_split(rgb, px, W, &L, K);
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
        uint8_t *side = malloc(px * 24 + 65536);
        coder_init_enc(&c, side);
        lt_side(&c, &L, (uint8_t *)rgb, K, Q, u, W, rows);
        int64_t sn = coder_finish(&c);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "lattice: the rest %lld\n", (long long)sn);
        put_u64(out, sn);
        put(out, side, sn);
        free(side);
    }
    for (int i = 0; i < 3; i++) { free(K[i]); free(Q[i]); }
    lt_free(&L);
    return ok;
}

static void lattice_decode(Rd *r, uint8_t *rgb, int32_t **K, int W, int64_t rows, int S) {
    Lattice L;
    LtUps u[3] = {{0}};
    int32_t *Q[3] = {NULL};
    memset(&L, 0, sizeof L);
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < 3; i++) L.M[c][i] = (double)unzigzag(get_u64(r)) / 1048576;
        L.b[c] = (double)unzigzag(get_u64(r)) / 1048576;
    }
    for (int i = 0; i < 3; i++) { L.lo[i] = (int)unzigzag(get_u64(r)); L.n[i] = (int)get_u64(r); }
    u[1].on = u[2].on = (int)get_u64(r);
    if (u[1].on) {
        int par = (int)get_u64(r);
        for (int i = 1; i < 3; i++) {
            u[i].py = par >> 1; u[i].px = par & 1;
            u[i].h = (int)get_u64(r); u[i].v = (int)get_u64(r); u[i].d = (int)get_u64(r);
        }
        int cw = (W + 1 - u[1].px) / 2;
        int64_t ch = (rows + 1 - u[1].py) / 2;
        for (int i = 1; i < 3; i++) Q[i] = malloc((cw * ch + 1) * sizeof(int32_t));
        planes_decode(r, K, 1, W, rows, S);
        planes_decode(r, Q + 1, 2, cw, ch, S > 1 ? (S + 1) / 2 : 1);
    } else planes_decode(r, K, 3, W, rows, S);
    Coder c;
    int64_t sn = (int64_t)get_u64(r);
    coder_init_dec(&c, r->p + r->i, sn);
    r->i += sn;
    lt_side(&c, &L, rgb, K, Q, u, W, rows);
    for (int i = 1; i < 3; i++) free(Q[i]);
    lt_free(&L);
}

typedef struct {
    int W, C, sb, S;
    int64_t o;
} GridCfg;

static void grid_encode(const uint8_t *in, int64_t n, GridCfg g, Buf *out) {
    int64_t rowbytes = (int64_t)g.W * g.C * g.sb, rows = (n - g.o) / rowbytes;
    int64_t tail = g.o + rows * rowbytes;
    put_u64(out, g.W); put_u64(out, g.C); put_u64(out, g.sb); put_u64(out, g.S); put_u64(out, g.o);
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    memcpy(edge, in, g.o);
    memcpy(edge + g.o, in + tail, n - tail);
    bytes_encode(edge, g.o + (n - tail), out);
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
            // YCoCg-R: lossless, and on the photos 0.5% to 1.6% smaller than G, R-G, B-G (and
            // than JPEG 2000's transform, or Cg before Co)
            int co = v[0] - v[2], t = v[2] + (co >> 1), cg = v[1] - t;
            P[0][i] = t + (cg >> 1); P[1][i] = co; P[2][i] = cg;
        } else for (int ch = 0; ch < g.C; ch++) P[ch][i] = v[ch];
    }
    planes_encode(P, g.C, g.W, rows, g.S, out);
    for (int ch = 0; ch < g.C; ch++) free(P[ch]);
}

static void grid_decode(Rd *r, uint8_t *out, int64_t n) {
    GridCfg g;
    g.W = (int)get_u64(r); g.C = (int)get_u64(r); g.sb = (int)get_u64(r); g.S = (int)get_u64(r); g.o = (int64_t)get_u64(r);
    int64_t rowbytes = (int64_t)g.W * g.C * g.sb, rows = (n - g.o) / rowbytes;
    int64_t tail = g.o + rows * rowbytes;
    uint8_t *edge = malloc(g.o + (n - tail) + 1);
    bytes_decode(r, edge, g.o + (n - tail));
    memcpy(out, edge, g.o);
    memcpy(out + tail, edge + g.o, n - tail);
    free(edge);
    int64_t px = rows * g.W;
    int32_t *P[4];
    for (int ch = 0; ch < g.C; ch++) P[ch] = malloc((px + 1) * sizeof(int32_t));
    int hidden = g.C == 3 && g.sb == 1 ? (int)get_u64(r) : 0;
    if (hidden) lattice_decode(r, out + g.o, P, g.W, rows, g.S);
    else planes_decode(r, P, g.C, g.W, rows, g.S);
    for (int64_t i = 0; i < px && !hidden; i++) {
        int v[4];
        if (g.C == 3) {
            int t = P[0][i] - (P[2][i] >> 1), b = t - (P[1][i] >> 1);
            v[0] = b + P[1][i]; v[1] = P[2][i] + t; v[2] = b;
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
static int byte_periods(const uint8_t *in, int64_t n, int *out, int k) {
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

// A byte the input never holds, or -1.
static int text_free_byte(const uint8_t *in, int64_t n) {
    uint8_t seen[256] = {0};
    for (int64_t i = 0; i < n; i++) seen[in[i]] = 1;
    for (int b = 1; b < 256; b++) if (!seen[b]) return b;
    return seen[0] ? -1 : 0;
}

static void text_encode(const uint8_t *in, int64_t n, int R, Buf *out) {
    int P = text_free_byte(in, n);
    put_u64(out, R);
    put_u64(out, (uint64_t)(P + 1));
    if (P < 0) { bwt_encode_raw(in, n, out); return; }
    int fI[TMAXC], fF[TMAXC], ncol = 0;
    int64_t rows = 1;
    for (int64_t i = 0; i < n; i++) rows += in[i] == R;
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
            if (jj < TMAXC && (i == st || in[i - 1] < '0' || in[i - 1] > '9')) len = text_token(in, i, n, &v, &wI, &wF);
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
    int32_t *M = malloc((size_t)rows * TMAXC * sizeof(int32_t));
    uint8_t *sk = malloc(n + 1);
    int64_t k = 0, r = 0, start = 0;
    int j = 0;
    for (int64_t i = 0; i < n;) {
        if (in[i] == R) {
            for (int c = j; c < TMAXC; c++) M[r * TMAXC + c] = r ? M[(r - 1) * TMAXC + c] : 0;
            sk[k++] = in[i++];
            r++; j = 0; start = i;
            continue;
        }
        int64_t v;
        int wI, wF, len = 0;
        if (j < TMAXC && (i == start || in[i - 1] < '0' || in[i - 1] > '9'))
            len = text_token(in, i, n, &v, &wI, &wF);
        if (len) {
            char t[32];
            if (text_render(v, fI[j], fF[j], t) == len && !memcmp(t, in + i, len)) {
                M[r * TMAXC + j++] = (int32_t)v;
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
    for (int c = j; c < TMAXC; c++) M[r * TMAXC + c] = r ? M[(r - 1) * TMAXC + c] : 0;
    put_u64(out, ncol);
    for (int c = 0; c < ncol; c++) { put_u64(out, fI[c]); put_u64(out, fF[c] + 1); }
    put_u64(out, k);
    bwt_encode_raw(sk, k, out);
    if (ncol) {
        uint8_t *b = malloc((size_t)rows * ncol * 4 + 1);
        for (int64_t t = 0; t < rows; t++)
            for (int c = 0; c < ncol; c++) {
                uint32_t u = (uint32_t)M[t * TMAXC + c];
                uint8_t *p = b + (t * ncol + c) * 4;
                p[0] = u; p[1] = u >> 8; p[2] = u >> 16; p[3] = u >> 24;
            }
        NumCfg g = {4, ncol, 2, segments(rows, ncol), 0};
        num_encode(b, rows * ncol * 4, g, out);
        free(b);
    }
    free(M); free(sk);
}

static void text_decode(Rd *rd, uint8_t *out, int64_t n) {
    int R = (int)get_u64(rd), P = (int)get_u64(rd) - 1;
    if (P < 0) { bwt_decode_raw(rd, out, n); return; }
    int ncol = (int)get_u64(rd), fI[TMAXC], fF[TMAXC];
    for (int c = 0; c < ncol; c++) { fI[c] = (int)get_u64(rd); fF[c] = (int)get_u64(rd) - 1; }
    int64_t k = get_u64(rd);
    uint8_t *sk = malloc(k + 1);
    bwt_decode_raw(rd, sk, k);
    int64_t rows = 1;
    for (int64_t i = 0; i < k; i++) rows += sk[i] == R;
    uint8_t *b = NULL;
    if (ncol) {
        b = malloc((size_t)rows * ncol * 4 + 1);
        num_decode(rd, b, rows * ncol * 4);
    }
    int64_t o = 0, r = 0;
    int j = 0;
    for (int64_t i = 0; i < k && o < n; i++) {
        if (sk[i] == R) { out[o++] = (uint8_t)R; r++; j = 0; continue; }
        if (sk[i] != P) { out[o++] = sk[i]; continue; }
        const uint8_t *p = b + (r * ncol + j) * 4;
        int32_t v = (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
        char t[32];
        int len = text_render(v, fI[j], fF[j], t);
        if (o + len > n) len = (int)(n - o);
        memcpy(out + o, t, len);
        o += len;
        j++;
    }
    free(sk); free(b);
}

typedef struct {
    int path;
    NumCfg num;
    GridCfg grid;
    int mode, L, R, F;   // bwt: how to read the data first (see bwt_encode); records: L bytes each
} Plan;

// The path for records: bytes coded by context mixing (reccm.h), in segments of whole records, of
// at least 256K each, since a model that starts afresh loses more here than after the transform.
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
        buf[k] = malloc(2 * len + 64);
        Coder c;
        coder_init_enc(&c, buf[k]);
        reccm_run(&c, work, len, R);
        size[k] = coder_finish(&c);
        free(work);
    }
    put_u64(out, R);
    put_u64(out, S);
    for (int k = 0; k < S; k++) put_u64(out, size[k]);
    for (int k = 0; k < S; k++) { put(out, buf[k], size[k]); free(buf[k]); }
}

static void cm_decode(Rd *r, uint8_t *out, int64_t n) {
    int R = (int)get_u64(r), S = (int)get_u64(r);
    int64_t per = (n / S + R - 1) / R * R, size[16], at[16];
    for (int k = 0; k < S; k++) size[k] = get_u64(r);
    for (int k = 0; k < S; k++) { at[k] = r->i; r->i += size[k]; }
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
    for (int k = 0; k < S; k++) {
        int64_t st = k * per, len = st >= n ? 0 : (n - st < per || k == S - 1 ? n - st : per);
        Coder c;
        coder_init_dec(&c, r->p + at[k], size[k]);
        reccm_run(&c, out + st, len, R);
    }
}

static void encode_plan(const uint8_t *in, int64_t n, Plan pl, Buf *out);

// Codes a sample with each candidate plan and keeps the smallest. The candidates come from the
// periods of the bytes and the cheapest ways to read them as words.
// Pairs of bytes (R, F) such that most records ended by R hold the same number k >= 1 of F, as the
// records model of the Python engine finds them, best first by share * log2(k + 2).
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
#define TRIAL_A 4096
#endif
#ifndef TRIAL_B
#define TRIAL_B 16384
#endif
#ifndef GRID_LEARNS
#define GRID_LEARNS 9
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
static __thread double g_best_cost;   // of the plan that analyze chose, in bits a byte in its trials
static double now(void);

// A cheap estimate of what the grid path makes of a window: the bits of each sample's distance from
// the median edge detector's guess.
static int64_t grid_proxy(const uint8_t *in, int64_t n, GridCfg g) {
    const int64_t st = (int64_t)g.C * g.sb, row = st * g.W;
    int64_t bits = 0, seen = 0;
    for (int64_t y = 1; (y + 1) * row <= n && seen < 6000; y++) {
        const uint8_t *r = in + y * row;
        const int64_t m = row < 6000 ? row : 6000;
        for (int64_t i = st; i + g.sb <= m; i += g.sb, seen++) {
            int a, b, c, x;
            if (g.sb == 1) { x = r[i]; a = r[i - st]; b = r[i - row]; c = r[i - row - st]; }
            else { int16_t v[4]; memcpy(v, r + i, 2); memcpy(v + 1, r + i - st, 2); memcpy(v + 2, r + i - row, 2); memcpy(v + 3, r + i - row - st, 2); x = v[0]; a = v[1]; b = v[2]; c = v[3]; }
            const int hi = a > b ? a : b, lo = a > b ? b : a, p = c >= hi ? lo : c <= lo ? hi : a + b - c, d = x > p ? x - p : p - x;
            bits += 32 - __builtin_clz((unsigned)d * 2 + 1);
        }
    }
    return seen ? bits * (n / g.sb) / seen / 8 : n;
}
#include "turn.h"

// How far back the values are most alike, in words of w bytes, for up to `most` distances over 16: for a picture, the pixel above. A smooth
// one repeats no bytes, so its periods may miss that. Compares some hundred pairs of neighbors with all that lie before.
static int alike(const uint8_t *in, int64_t n, int w, int o, int *lag, int most) {
    enum { FAR = 4096, SPOTS = 320 };
    const int64_t m = (n - o) / w;
    if (m < 4 * FAR) return 0;
    static __thread float sum[FAR + 1];
    static __thread int32_t v[FAR + 2];
    memset(sum, 0, sizeof sum);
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

// How well rows of W pixels fit all of the data: bits a pixel for what the median predictor leaves, of pixels from everywhere.
// A few rows can't tell: there, two rows taken as one look better as often as not.
static double grid_fits(const uint8_t *in, int64_t n, GridCfg g, int look) {
    const int64_t st = (int64_t)g.C * g.sb, row = st * g.W, room = (n - g.o - row - st) / g.sb - 1;
    if (room < 4096) return 1e30;
    float sum = 0;
    uint64_t at = 0;
    for (int i = 0; i < look; i++) {
        at += 0x9E3779B97F4A7C15u;                            // the golden ratio of all: evenly spread, in no step with the rows
        const uint8_t *p = in + g.o + row + st + (int64_t)((unsigned __int128)at * (uint64_t)room >> 64) * g.sb;
        int a, b, c, x;
        if (g.sb == 1) { x = p[0]; a = p[-st]; b = p[-row]; c = p[-row - st]; }
        else { int16_t v[4]; memcpy(v, p, 2); memcpy(v + 1, p - st, 2); memcpy(v + 2, p - row, 2); memcpy(v + 3, p - row - st, 2); x = v[0]; a = v[1]; b = v[2]; c = v[3]; }
        sum += tu_log((float)(x - med(a, b, c)));
    }
    return sum / (float)look + 3.0 * (double)row / (double)n;       // the first row has none above it, for about 3 bits a pixel
}

#ifndef WINDOWS
#define WINDOWS 3
#endif
static Plan analyze(const uint8_t *in, int64_t n) {
    if (n < 4096) return (Plan){PATH_BYTES};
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
            if (!ZSTD_isError(zn) && (int64_t)zn * 100 >= n * 99) return (Plan){PATH_STORE};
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
    typedef struct { double cost; int w, c; } Cand;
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
        if (!dup) cand[nc++] = (Cand){shape_cost(in + at, cn, w, st / w), w, st / w};
    }
    for (int i = 0; i < nc; i++) for (int j = i + 1; j < nc; j++)
        if (cand[j].cost < cand[i].cost) { Cand t = cand[i]; cand[i] = cand[j]; cand[j] = t; }
    g_stage[1] += now() - ts; ts = now();
    Plan trials[48];
    int nt = 0;
    trials[nt++] = (Plan){PATH_BYTES};
    trials[nt++] = (Plan){PATH_BWT};
    for (int k = 0, tried = 0; k < np && tried < 3; k++)
        if (periods[k] >= 3 && periods[k] <= 4096) {
            trials[nt++] = (Plan){PATH_BWT, .mode = READ_COLUMNS, .L = periods[k]};
            tried++;
        }
    int seps[3][2];
    int nsep = separators(in, n, seps, 3);
    g_stage[2] += now() - ts; ts = now();
    for (int i = 0; i < nsep; i++) trials[nt++] = (Plan){PATH_BWT, .mode = READ_FIELDS, .R = seps[i][0], .F = seps[i][1]};
    for (int i = 0; i < nsep; i++) {
        int dup = 0;
        for (int j = 0; j < i; j++) dup |= seps[j][0] == seps[i][0];
        if (!dup) trials[nt++] = (Plan){PATH_TEXT, .R = seps[i][0]};
    }
    GridCfg grid = {0};                               // the rows of pixels that fit best
    double grid_cost = 1e29;
    for (int i = 0; i < nc && i < 3; i++) {
        int w = cand[i].w, c = cand[i].c;
        if (w == 1 && c == 1) continue;   // bytes: the bwt path does that better
        if (w > 4) continue;
        int64_t starts[1] = {body_start(in, n, w, c)};
        for (int si = 0; si < 1; si++) {
            int64_t o = starts[si];
            if (o > n / 4) o = 0;
            trials[nt++] = (Plan){PATH_NUM, {w, c, 2, 1, o}};
            if (c == 1) trials[nt++] = (Plan){PATH_NUM, {w, c, 16, 1, o}};
            // rows of pixels: a period that is a multiple of the stride
            if (w <= 2 && c <= 4) {
                int lags[4];
                const int nl = alike(in, n, w, (int)(o % w), lags, 4), st = w * c;
                for (int k = 0; k < np + nl; k++) {
                    const int row = k < np ? periods[k] : lags[k - np] * w;
                    if (row % st || row / st < 16) continue;
                    const GridCfg g = {row / st, c, w, 1, o};
                    if (grid_fits(in, n, g, 256) / w > grid_cost * 1.25 + 0.05) continue;      // a glance is enough for most
                    const double cost = grid_fits(in, n, g, 4096) / w;
                    if (SWITCH("FAST_DEBUG")) fprintf(stderr, "grid of %d x%d, %d bytes: %.3f bits\n", g.W, c, w, cost);
                    if (cost < grid_cost || (cost == grid_cost && g.W * g.C < grid.W * grid.C)) { grid_cost = cost; grid = g; }
                }
            }
        }
    }
    if (grid.W && nt < 46) trials[nt++] = (Plan){PATH_GRID, .grid = grid};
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
    int64_t sizes[48];
    int order[48];
    for (int i = 0; i < nt; i++) order[i] = i;
    static const int look[2] = {TRIAL_A, TRIAL_B};
    int64_t omax = 0;
    for (int i = 0; i < nt; i++) {
        int64_t o = trials[i].path == PATH_NUM ? trials[i].num.o : trials[i].path == PATH_GRID ? trials[i].grid.o : 0;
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
            // only those that came near in the first round; a grid may have been slower to learn. The ways of reading for the bwt path
            // are close to each other, and an estimate will choose between them, so they don't take the places of the rest.
            int rest[48], nr = 0, kept = 0, others = 0, ways = 0;
            for (int q = 0; q < nt; q++) {
                const int i = order[q], path = trials[i].path, far = (double)sizes[i] * 100 > (double)sizes[order[0]] * (path == PATH_GRID ? TRIAL_NEAR + 40 : TRIAL_NEAR);
                if (q && (far || (path == PATH_BWT ? ways >= TRIAL_KEEP : others + (ways > 0) >= TRIAL_KEEP))) { rest[nr++] = i; continue; }
                if (path == PATH_BWT) ways++; else others++;
                order[kept++] = i;
            }
            count = kept;
            for (int q = 0; q < nr; q++) order[kept++] = rest[q];
        }
        int64_t half = (int64_t)look[round] * 2 / WINDOWS;
        if (half > (n - omax) / (2 * WINDOWS)) half = (n - omax) / (2 * WINDOWS);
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
        for (int grids = 0; grids < 2; grids++) {
        int64_t least = INT64_MAX / 4;             // of the others
        if (grids) for (int q = 0; q < count; q++) if (trials[order[q]].path != PATH_GRID && sizes[order[q]] < least) least = sizes[order[q]];
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (g_threads > 1)
        for (int q = 0; q < count; q++) {
            int i = order[q];
            Plan p = trials[i];
            if ((p.path == PATH_GRID) != grids) continue;
            if (lead >= 0 && p.path == PATH_BWT && i != lead) { sizes[i] = INT64_MAX / 4; continue; }
            Buf b = {0};
            int64_t stride = p.path == PATH_NUM ? p.num.w * p.num.c
                           : p.path == PATH_GRID ? (int64_t)p.grid.W * p.grid.C * p.grid.sb
                           : p.path == PATH_BWT && p.mode == READ_COLUMNS ? p.L : 1;
            int64_t o = p.path == PATH_NUM ? p.num.o : p.path == PATH_GRID ? p.grid.o : 0;
            if (p.path == PATH_NUM) p.num.o = 0;
            if (p.path == PATH_GRID) p.grid.o = 0;
            int64_t h = half > 4 * stride ? half : 4 * stride;   // a grid needs a few rows
            if (h > (n - omax) / WINDOWS) h = (n - omax) / WINDOWS;
            const int64_t *const at = win;
            int64_t coded = 0;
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
                if (grids && len >= 3 * stride && len < 24 * stride) {   // the first row has none above it, and there are few rows here: it doesn't count
                    Buf f = {0};
                    encode_plan(in + st, stride, p, &f);
                    b.n -= f.n; coded -= stride;
                    free(f.p);
                }
                g_trial = 0;
                coded += len;
            }
            sizes[i] = coded ? b.n * (WINDOWS * half) / coded : INT64_MAX / 4;   // per byte coded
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
        // Records that no plan codes in under 4 bits a byte are tried with context mixing, which
        // is slower and pays only there.
        if (round == 0 && sizes[order[0]] * 2 >= WINDOWS * half && nt < 46) {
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
        g_best_cost = (double)sizes[order[0]] * 8 / (double)(WINDOWS * half);
        g_stage[4 + round] += now() - ts; ts = now();
    }
    int best = order[0];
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
    return trials[best];
}

// The number of segments: one on one thread; else enough to fill the threads, none under 16K samples.
static int segments(int64_t samples, int lanes) {
    if (g_threads <= 1) return 1;
    int s = (16 + lanes - 1) / lanes;
    int64_t most = samples / 16384;
    if (s > most) s = (int)most;
    return s < 1 ? 1 : s;
}

static void encode_plan(const uint8_t *in, int64_t n, Plan pl, Buf *out) {
    put_u64(out, pl.path);
    if (pl.path == PATH_BYTES) bytes_encode(in, n, out);
    else if (pl.path == PATH_STORE) put(out, in, n);
    else if (pl.path == PATH_BWT) bwt_encode(in, n, pl.mode, pl.L, pl.R, pl.F, out);
    else if (pl.path == PATH_TEXT) text_encode(in, n, pl.R, out);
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
static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth);
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth);

// Data that holds packed streams, opened: what lies between them, the texts of the deflated ones and
// the symbols of the LZW ones are coded apart, each as data of its own, with a note of how each
// packer's choices differ from the expected ones. Returns 0 if there are none.
#define OPEN_MOST 16                       // as much text as this many times the input is unpacked
#define OPEN_WASTE(i) (32 * (i) + (16 << 20)) // how much may be unpacked for nothing up to byte i, or a stream of many blocks that
                                           // no habit fits is unpacked anew from each block. Real files stay under 8 i + 11 MB.
                                           // Beyond it, no stream is tried from its middle; far beyond it, none at all
#define OPEN_LZW 0                         // the habit that stands for LZW; the others are those of undeflate.h
static int open_mode(DfModel *m, Coder *c, int mode, int last) {
    if (df_flag(m, c, 11, mode == last)) return last;
    int node = 1;
    for (int b = 3; b >= 0; b--) node = node << 1 | code_p(c, mode >> b & 1, &m->flag[16 + node], 4);
    return node & 15;
}
static void open_lzw(DfModel *m, Coder *c, LzStream *s) {
    s->n = (int64_t)df_num(m, c, 6, (uint64_t)s->n);
    s->every = (int64_t)df_num(m, c, 7, (uint64_t)s->every);
    s->block = 255 - (int)df_num(m, c, 7, (uint64_t)(255 - s->block));
    s->spare = df_flag(m, c, 12, s->spare);
}
static int open_encode(const uint8_t *in, int64_t n, Buf *out, int depth) {
    DfStream s = {0};
    LzStream z = {0};
    DfPred *P = NULL;
    DfModel *m = NULL, *kept = NULL;
    Coder c;
    Buf part[3] = {{0}}, coded = {0};      // the rest, the texts, the symbols
    int64_t done = 0, packed = 0;          // up to where the input is taken; the bytes in streams
    int64_t waste = 0, refused = 0;        // and the end of the streams that were of no use
    int found = 0, last = 6, habit = 6, deflated = 0;
    for (int64_t i = 0; i + 20 < n; i++) {
        // blocks of fixed codes can't be told from other data by a look, so they are tried only near a stream
        const int near_one = deflated && i - done < 1024;
        if (!near_one && i < n - 80) { i = df_scan(in, i, n - 80); }
        const int a = in[i];
        int mode = -1;
        if (a >= 2 && a <= 8 && in[i + 1] && ((in[i + 2] | in[i + 3] << 8) & ((2 << a) - 1)) == 1 << a) {
            // a symbol size, a block's length and the code for a fresh start
            if (lz_unpack(in + i + 1, n - i - 1, a, &z, OPEN_MOST * n - part[2].n)) { mode = OPEN_LZW; i++; }
        }
        if (mode < 0) {
            if (!df_likely(in, n, i, near_one)) continue;
            if (waste > OPEN_WASTE(i) && (i < refused || waste > 16 * OPEN_WASTE(i))) continue;
            const int opened = df_unpack(in + i, n - i, &s, OPEN_MOST * n - part[1].n);
            const int64_t to = i + (s.bits >> 3);
            if (to > refused) refused = to;                // unless it is used
            waste += s.n + 1000 * (int64_t)s.nb;
            if (!opened || s.bits < 8 * 48 || s.nt < 16) continue;
        }
        if (!m) {
            P = calloc(1, sizeof *P); m = malloc(sizeof *m); kept = malloc(sizeof *m);
            df_model(m);
            coder_init_enc(&c, malloc(2 * n + 65536));
        }
        if (mode < 0 && (mode = df_choose(P, &s, habit)) < 0) { waste += 200000; continue; }
        const Coder was = c;
        *kept = *m;
        df_num(m, &c, 4, (uint64_t)(i - done));
        open_mode(m, &c, mode, last);
        int64_t len;
        if (mode == OPEN_LZW) {
            open_lzw(m, &c, &z);
            len = z.len;
            put(&part[2], z.text, z.n);
        } else {
            df_num(m, &c, 5, (uint64_t)s.n);
            df_start(P, s.text, s.n, mode);
            if (!df_code_stream(m, &c, P, &s, in + i, n - i, NULL)) { c = was; *m = *kept; continue; }
            len = (s.bits + 7) >> 3;
            put(&part[1], s.text, s.n);
            deflated++; habit = mode; refused = 0; waste -= s.n + 1000 * (int64_t)s.nb;
        }
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  stream at %lld: %lld bytes, text %lld, habit %d, notes %lld\n", (long long)i, (long long)len, (long long)(mode ? s.n : z.n), mode, (long long)(c.o - was.o));
        put(&part[0], in + done, i - done);
        done = i + len; packed += len;
        i = done - 1;
        found++; last = mode;
    }
    int ok = 0;
    if (found) {
        int64_t cn = coder_finish(&c);
        put(&part[0], in + done, n - done);
        if (cn < packed / 2) {
            ok = 1;
            put_u64(out, PATH_OPEN);
            put_u64(out, found);
            put_u64(out, cn);
            put(out, c.out, cn);
            for (int k = 0; k < 4 && SWITCH("FAST_DUMP"); k++) {    // for engine/restore, which does the same in Rattle
                char nm[512];
                snprintf(nm, sizeof nm, k < 3 ? "%s%d.%d" : "%s%d.notes", SWITCH("FAST_DUMP"), depth, k);
                FILE *f = fopen(nm, "wb");
                if (k < 3) fwrite(part[k].p, 1, part[k].n, f); else fwrite(c.out, 1, cn, f);
                fclose(f);
                if (k == 3) printf("opened %d %lld %d\n", depth, (long long)n, found);
            }
            for (int k = 0; k < 3; k++) {
                put_u64(out, part[k].n);
                if (!part[k].n) continue;
                coded.n = 0;
                compress_body(part[k].p, part[k].n, &coded, NULL, depth + 1);
                if (SWITCH("FAST_DEBUG")) fprintf(stderr, "  opened: notes %lld; part %d: %lld -> %lld by path %d\n", (long long)cn, k, (long long)part[k].n, (long long)coded.n, coded.p[0]);
                put_u64(out, coded.n);
                put(out, coded.p, coded.n);
            }
        }
    }
    if (m) { df_done(P); free(m); free(kept); free(c.out); }
    df_free(&s);
    free(z.text); free(coded.p);
    for (int k = 0; k < 3; k++) free(part[k].p);
    return ok;
}
static void open_decode(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int64_t found = (int64_t)get_u64(r), cn = (int64_t)get_u64(r);
    const uint8_t *notes = r->p + r->i;
    uint8_t *part[3];
    int64_t at = 0, took[3] = {0};
    r->i += cn;
    for (int k = 0; k < 3; k++) {
        const int64_t len = (int64_t)get_u64(r);
        part[k] = malloc(len + 32);
        if (!len) continue;
        const int64_t size = (int64_t)get_u64(r);
        Rd q = {r->p + r->i, size, 0};
        decompress_body(&q, part[k], len, depth + 1);
        r->i += size;
    }
    DfPred *P = calloc(1, sizeof *P);
    DfModel *m = malloc(sizeof *m);
    DfStream s = {0};
    Coder c;
    df_model(m);
    coder_init_dec(&c, notes, cn);
    int last = 6;
    for (int64_t f = 0; f < found; f++) {
        const int64_t gap = (int64_t)df_num(m, &c, 4, 0);
        memcpy(out + at, part[0] + took[0], gap);
        at += gap; took[0] += gap;
        last = open_mode(m, &c, 0, last);
        if (last == OPEN_LZW) {
            LzStream z = {0};
            open_lzw(m, &c, &z);
            z.text = part[2] + took[2];
            at += lz_pack(&z, out[at - 1], out + at, n - at);
            took[2] += z.n;
        } else {
            const int64_t tn = (int64_t)df_num(m, &c, 5, 0);
            df_start(P, part[1] + took[1], tn, last);
            DfBits w = {out + at, 0, 0, 0};
            df_code_stream(m, &c, P, &s, NULL, 0, &w);
            took[1] += tn; at += w.o;
        }
    }
    memcpy(out + at, part[0] + took[0], n - at);
    df_done(P); free(m); df_free(&s);
    for (int k = 0; k < 3; k++) free(part[k]);
}

// A checksum of the data, 4 bytes in the stream: should a model ever have a fault, or the stream be damaged, the decoder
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

static int64_t compress(const uint8_t *in, int64_t n, Buf *out, Plan *chosen) {
    put(out, "FST3", 4);
    put_u64(out, n);
    const uint32_t sum = check_sum(in, n);
    put(out, &sum, 4);
    compress_body(in, n, out, chosen, 0);
    return out->n;
}
static void encode_plan(const uint8_t *in, int64_t n, Plan p, Buf *out);
#include "chain.h"
#include "words.h"
#include "wrap.h"
#include "unit.h"

// Data of few values, if it has little order beyond what few.h sees, near or far. Returns whether it coded it.
static int few_encode(const uint8_t *in, int64_t n, Buf *out) {
    uint8_t val[4];
    const int k = n >= 1 << 15 ? few_values(in, n, val) : 0;
    if (k < 3) return 0;
    enum { WINDOW = 1 << 14 };
    uint8_t *x = malloc(n + 1), *b = malloc(n + 64);
    memcpy(x, in, n);
    Coder c;
    coder_init_enc(&c, b);
    few_code(&c, x + (n - WINDOW) / 2, WINDOW, val, k);
    int ok = coder_finish(&c) * 5 > WINDOW;           // 1.6 bits each or more
    if (ok) {
        coder_init_enc(&c, b);
        few_code(&c, x, n, val, k);
        const int64_t size = coder_finish(&c);
        const size_t cap = ZSTD_compressBound(n);
        void *z = malloc(cap);
        const size_t zn = ZSTD_compress(z, cap, in, n, 1);   // sees repeats that lie far apart
        free(z);
        ok = ZSTD_isError(zn) || (int64_t)zn > size;
        if (ok) { put_u64(out, PATH_FEW); put_u64(out, k); put(out, val, k); put_u64(out, size); put(out, b, size); }
    }
    free(x); free(b);
    return ok;
}

// Rows of bits, if two samples of them are smaller than sorted, by columns or not. Returns whether it coded them.
#ifndef BI_PAYS
#define BI_PAYS 92
#endif
static int bits_encode(const uint8_t *in, int64_t n, Buf *out) {
    const int L = bi_find(in, n);
    if (!L) return 0;
    const int64_t window = n < 1 << 16 ? n / 2 : 1 << 15;
    uint8_t *x = malloc(n + 1), *b = malloc(2 * n + 64);
    Coder c;
    int64_t bits = 0, sorted[2] = {0, 0};
    const int before = g_trial;
    g_trial = 1;
    for (int k = 0; k < 2; k++) {
        const uint8_t *p = in + (n - window) * (1 + 2 * k) / 4;
        memcpy(x, p, window);
        coder_init_enc(&c, b);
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
        coder_init_enc(&c, b);
        bi_code(&c, x, n, L);
        const int64_t size = coder_finish(&c);
        put_u64(out, PATH_BITS); put_u64(out, L); put_u64(out, size); put(out, b, size);
    }
    free(x); free(b);
    return ok;
}

// Do numbers written in text cost less as differences? Tries the ways on two windows, by estimate.
// Returns the data so stored, and its size; or NULL.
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
    if (least * 100 < plain * 98) {
        t = malloc(3 * n + 64);
        *size = nt_encode(best, s, in, n, t);
    }
    free(s);
    return t;
}
// Is there another way to read the words of the data for which the trials find a clearly better model? If so, turned
// holds the data as read that way. g_known has the data's periods. If the trials were run at all, as_is gets what they chose for
// the data as it is, with its cost, and when turned pays, other gets that of the turned data.
typedef struct { Plan p; double cost; int have; } Found;
static __thread Found g_given;   // what the trials chose, for the next call to compress_body only
static int turn_pays(const uint8_t *in, int64_t n, uint8_t **turned, Turn *best, Found *as_is, Found *other) {
    Turn t[3];
    const int nt = tu_find(in, n, g_known.p, g_known.np, t);
    if (!nt) return 0;
    as_is->p = analyze(in, n);
    as_is->cost = g_best_cost;
    as_is->have = 1;
    const double before = g_best_cost;
    double least = before * 0.98;
    int b = -1;
    uint8_t *u = malloc(n + 1);
    for (int i = 0; i < nt; i++) {
        tu_take(in, n, &t[i], u);
        const Plan p = analyze(u, n);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "turned: words of %d from %d%s: %.3f -> %.3f bits\n", t[i].w, t[i].skip, t[i].swap ? ", high byte first" : "", before, g_best_cost);
        if (g_best_cost < least && p.path != PATH_BYTES && p.path != PATH_BWT) { least = g_best_cost; b = i; *other = (Found){p, g_best_cost, 1}; }
    }
    if (b < 0) { free(u); return 0; }
    if (b != nt - 1) tu_take(in, n, &t[b], u);
    *turned = u;
    *best = t[b];
    return 1;
}

static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {
    const int64_t start = out->n;
    Found as_is = g_given, other = {.have = 0};
    g_given.have = 0;
    if (few_encode(in, n, out)) {
        if (chosen) *chosen = (Plan){PATH_FEW};
        return;
    }
    const uint8_t *const as_given = in;               // what is stored if nothing helps, whatever has been done to it by then
    const int bits_out = g_no_bits, turn_out = g_no_turn;
    g_no_bits = g_no_turn = 0;                        // for this call only
    if (!bits_out && bits_encode(in, n, out)) {
        if (chosen) *chosen = (Plan){PATH_BITS};
        if (depth >= 2 || n < 4096) return;
        // A table of numbers looks like rows of bits too. If the trials call for a model of numbers, it has to lose for real.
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
    if (depth < 2 && open_encode(in, n, out, depth)) {
        if (out->n - start <= n) {
            if (chosen) *chosen = (Plan){PATH_OPEN};
            return;
        }
        out->n = start;   // undone for nothing: as it was is smaller
    }
    {   // records that say how long they are, if that is well below an estimate of the bwt path
        Buf b = {0};
        if (depth < 2 && ch_encode(in, n, &b)) {
            const int64_t h = n / 2 < 1 << 16 ? n / 2 : 1 << 16;
            const double guess = (double)(bwt_proxy(in, h, READ_BYTES, 1, 0, 0) + bwt_proxy(in + n - h, h, READ_BYTES, 1, 0, 0)) / 2048 * n / (2 * h);
            if (SWITCH("FAST_DEBUG")) fprintf(stderr, "chain: %lld bytes, against about %.0f\n", (long long)b.n, guess);
            int wins = b.n < guess * 0.93;
            if (wins && guess < n / 4) {   // the estimate is of windows, and data that repeats this much does better as a whole
                Buf w = {0};
                const Plan p = analyze(in, n);
                encode_plan(in, n, p, &w);
                wins = b.n < w.n;
                if (!wins) {
                    put(out, w.p, w.n);
                    if (chosen) *chosen = p;
                    free(w.p); free(b.p);
                    return;
                }
                free(w.p);
            }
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
    if (depth < 2 && n >= 4096) {   // text wrapped to a width
        WrRule *w = malloc(sizeof *w * wr_parts(n));
        int mark;
        const int yes = wr_find(in, n, w, &mark);
        if (yes) {
            uint8_t *t = malloc(n + 1);
            const int64_t m = wr_take(w, mark, in, n, t);
            put_u64(out, PATH_WRAP);
            put_u64(out, mark); put_u64(out, m);
            put(out, (const uint8_t *)w, 2 * wr_parts(n));
            compress_body(t, m, out, chosen, 2);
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
    if (depth < 3 && n >= 1024) {   // common words as codes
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
            m[c.list] = en_encode(&c, in, n, t[c.list], &g);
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
            if (low * 100 < plain * 98) {
                c.list = best;
                free(t[!best]);
                put_u64(out, PATH_WORDS);
                put_u64(out, c.list);
                put(out, c.mask, 16);
                put_u64(out, m[best]);
                compress_body(t[best], m[best], out, chosen, got * TEXT_SURE > n ? 4 : 3);
                free(t[best]);
                if (out->n - start > n + 1) {
                    out->n = start;
                    if (chosen) *chosen = (Plan){PATH_STORE};
                    encode_plan(in, n, (Plan){PATH_STORE}, out);
                }
                return;
            }
        }
        for (int l = 0; l < EN_LISTS; l++) free(t[l]);
    }
    double t0 = now();
    uint8_t *turned = NULL;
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
                compress_body(turned, n, out, chosen, depth + 1);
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
            depth++;
        }
    }
    if (depth < 2 && n >= 4096) {   // floats that are whole numbers of a hidden unit
        UnCol c[UN_MOST];
        int R = 0, head = 0;
        const int nc = un_find(in, n, g_known.p, g_known.np, &R, &head, c);
        if (nc) {
            uint8_t *t = malloc(2 * n + 1024);
            const int64_t m = un_take(in, n, R, head, c, nc, t);
            put_u64(out, PATH_UNIT);
            put_u64(out, R); put_u64(out, head); put_u64(out, nc); put_u64(out, m);
            for (int i = 0; i < nc; i++) {
                put_u64(out, c[i].at); put_u64(out, c[i].div << 4 | c[i].w | c[i].step << 1 | c[i].off); put_u64(out, c[i].nb);
                put_u64(out, zigzag(c[i].low)); put_u64(out, c[i].top);
                put(out, &c[i].u, 8);
            }
            if (SWITCH("FAST_DEBUG")) for (int i = 0; i < nc; i++) fprintf(stderr, "unit: records of %d from %d, at %d %d bytes: unit %.17g div %d, step %d, off %d, %d bytes, top %lld\n", R, head, c[i].at, c[i].w, c[i].u, c[i].div, c[i].step, c[i].off, c[i].nb, (long long)c[i].top);
            g_known.n = 0;
            compress_body(t, m, out, chosen, 2);
            free(t); free(turned);
            return;
        }
    }
    Plan pl = depth == 4 ? (Plan){PATH_BWT} : as_is.have ? as_is.p : analyze(in, n);   // 4: known to be text
    g_known.n = 0;
    g_analysis_s += now() - t0;
    if (chosen) *chosen = pl;
    uint8_t *moved = NULL;
    R2AList L = {0};
    if (depth < 4 && (pl.path == PATH_BWT || pl.path == PATH_BYTES) && r2a_discover(in, n, 1 << 16, &L, 0)) {
        // fields that say how far away something is, stored as where it is instead
        R2A *t = &L.t[0];
        moved = malloc(n + 1);
        memcpy(moved, in, n);
        r2a_apply(moved, n, t, +1);
        in = moved;
        put_u64(out, PATH_REL);
        put_u64(out, t->w); put_u64(out, t->be); put_u64(out, t->s); put_u64(out, t->ph); put_u64(out, t->k);
        put(out, t->mask, 32);
    }
    const int64_t whole = n;
    NumText nt;
    int64_t tn;
    uint8_t *diff = !moved && pl.path == PATH_BWT && pl.mode != READ_COLUMNS ? diff_encode(in, n, pl, &nt, &tn) : NULL;
    if (diff) {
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
    const int64_t begun = out->n;
    encode_plan(in, n, pl, out);
    if (n >= 4096 && (pl.path == PATH_BYTES || (pl.path == PATH_BWT && pl.mode != READ_BYTES))) {
        // These win in a window wherever there is a table, and lose more than others where there is none: a table in a
        // source file, say. So they have to win over all of the data too.
        Buf b = {0};
        const Plan plain = {PATH_BWT};
        encode_plan(in, n, plain, &b);
        if (SWITCH("FAST_DEBUG")) fprintf(stderr, "second look: %lld, plain %lld\n", (long long)(out->n - begun), (long long)b.n);
        if (b.n < out->n - begun) {
            out->n = begun;
            put(out, b.p, b.n);
            pl = plain;
            if (chosen) *chosen = pl;
        }
        free(b.p);
    }
    if (out->n - start > n / 2 && pl.path != PATH_BYTES && pl.path != PATH_STORE) {
        // The trials see small windows, so they miss repeats that lie far apart. If zstd at its
        // fastest, which sees them, does better than the plan, the bytes path is used instead.
        size_t cap = ZSTD_compressBound(n);
        void *z = malloc(cap);
        size_t zn = ZSTD_compress(z, cap, in, n, 1);
        free(z);
        if (!ZSTD_isError(zn) && (int64_t)zn * 39 / 40 + 16 < out->n - start) {   // its level 7 is about 2.5% smaller
            out->n = begun;
            pl = (Plan){PATH_BYTES};
            if (chosen) *chosen = pl;
            encode_plan(in, n, pl, out);
        }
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

// Returns 0, or -1 if this is no stream of ours, or -2 if what comes out isn't what went in. Then *outp is NULL.
static int decompress(const uint8_t *in, int64_t len, uint8_t **outp, int64_t *np) {
    Rd r = {in, len, 0};
    *outp = NULL;
    *np = 0;
    if (len < 9 || memcmp(in, "FST3", 4)) return -1;
    r.i = 4;
    int64_t n = get_u64(&r);
    if (r.n - r.i < 4) return -1;
    uint32_t sum;
    memcpy(&sum, in + r.i, 4);
    r.i += 4;
    uint8_t *out = malloc(n + 32);
    decompress_body(&r, out, n, 0);
    if (check_sum(out, n) != sum) { free(out); return -2; }
    *outp = out;
    *np = n;
    return 0;
}
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {
    int path = (int)get_u64(r);
    if (path == PATH_STORE) memcpy(out, r->p + r->i, n);
    else if (path == PATH_BYTES) bytes_decode(r, out, n);
    else if (path == PATH_BWT) bwt_decode(r, out, n);
    else if (path == PATH_TEXT) text_decode(r, out, n);
    else if (path == PATH_CM) cm_decode(r, out, n);
    else if (path == PATH_NUM) num_decode(r, out, n);
    else if (path == PATH_GRID) grid_decode(r, out, n);
    else if (path == PATH_OPEN && depth < 2) open_decode(r, out, n, depth);
    else if (path == PATH_CHAIN) ch_decode(r, out, n);
    else if (path == PATH_BITS) {
        const int L = (int)get_u64(r);
        const int64_t size = (int64_t)get_u64(r);
        Coder c;
        coder_init_dec(&c, r->p + r->i, size);
        if (L >= 8 && L <= BI_MAX) bi_code(&c, out, n, L);
        r->i += size;
    }
    else if (path == PATH_FEW) {
        uint8_t val[4] = {0};
        const int k = (int)get_u64(r) & 7;
        for (int i = 0; i < k && i < 4; i++) val[i] = r->p[r->i + i];
        r->i += k;
        const int64_t size = (int64_t)get_u64(r);
        Coder c;
        coder_init_dec(&c, r->p + r->i, size);
        few_code(&c, out, n, val, k);
        r->i += size;
    }
    else if (path == PATH_WORDS && depth < 3) {
        EnCodes c;
        c.list = (int)(get_u64(r) % EN_LISTS);
        memcpy(c.mask, r->p + r->i, 16);
        r->i += 16;
        en_codes(&c);
        const int64_t m = (int64_t)get_u64(r);
        uint8_t *d = malloc(m + 32);
        decompress_body(r, d, m, 3);
        en_decode(&c, d, m, out, n);
        free(d);
    }
    else if (path == PATH_TURN && depth < 2) {
        Turn t;
        t.w = (int)get_u64(r); t.swap = (int)get_u64(r) & 1; t.skip = (int)get_u64(r);
        if ((t.w != 2 && t.w != 4 && t.w != 8) || t.skip < 0 || t.skip >= t.w || t.skip > n) return;
        uint8_t *d = calloc(n + 32, 1);
        decompress_body(r, d, n, depth + 1);
        tu_give(d, n, &t, out);
        free(d);
    }
    else if (path == PATH_UNIT && depth < 2) {
        const int64_t R = (int64_t)get_u64(r), head = (int64_t)get_u64(r), nc = (int64_t)get_u64(r), m = (int64_t)get_u64(r);
        if (R < 4 || R > 512 || head < 0 || head >= R || head > n || nc < 1 || nc > UN_MOST || m < 0 || m > 2 * n + 1024) return;
        UnCol c[UN_MOST];
        for (int i = 0, from = 0; i < nc; i++) {
            c[i].at = (int)get_u64(r);
            const int f = (int)get_u64(r);
            c[i].div = f >> 4 & 1; c[i].w = f & 12; c[i].step = f >> 1 & 1; c[i].off = f & 1;
            c[i].nb = (int)get_u64(r);
            c[i].low = unzigzag(get_u64(r)); c[i].top = (int64_t)get_u64(r);
            if (r->n - r->i < 8 || (c[i].w != 4 && c[i].w != 8) || c[i].nb < 1 || c[i].nb > 8 || c[i].at < from || c[i].at + c[i].w > R) return;
            memcpy(&c[i].u, r->p + r->i, 8);
            r->i += 8;
            from = c[i].at + c[i].w;
        }
        uint8_t *d = calloc(m + 32, 1);
        decompress_body(r, d, m, 2);
        un_give(d, m, (int)R, (int)head, c, (int)nc, out, n);
        free(d);
    }
    else if (path == PATH_WRAP && depth < 2) {
        const int mark = (int)(get_u64(r) & 31);
        const int64_t m = (int64_t)get_u64(r), parts = wr_parts(n);
        if (m < 0 || m > n || r->n - r->i < 2 * parts) return;
        WrRule *w = malloc(sizeof *w * parts);
        memcpy(w, r->p + r->i, 2 * parts);
        r->i += 2 * parts;
        for (int64_t k = 0; k < parts; k++) w[k].form &= 7;
        uint8_t *d = calloc(m + 32, 1);
        decompress_body(r, d, m, 2);
        wr_put(w, mark, d, m, out, n);
        free(d); free(w);
    }
    else if (path == PATH_DIFF) {
        NumText t;
        t.mode = (int)get_u64(r); t.K = (int)get_u64(r); t.mark = (int)get_u64(r) & 255;
        for (int b = 0; b < 256; b++) t.esc[b] = r->p[r->i + b / 8] >> (b % 8) & 1;
        r->i += 32;
        const int64_t m = (int64_t)get_u64(r);
        uint8_t *d = malloc(m + 32);
        NtState *s = malloc(sizeof *s);
        decompress_body(r, d, m, 2);
        nt_decode(&t, s, d, m, out, n);
        free(d); free(s);
    }
    else if (path == PATH_REL) {
        R2A t = {0};
        t.w = (int)get_u64(r); t.be = (int)get_u64(r); t.s = (int)get_u64(r); t.ph = (int)get_u64(r); t.k = (int)get_u64(r);
        memcpy(t.mask, r->p + r->i, 32);
        r->i += 32;
        decompress_body(r, out, n, 2);
        r2a_apply(out, n, &t, -1);
    }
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

static void spit(const char *path, const uint8_t *b, int64_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, n, f) != (size_t)n) { perror(path); exit(1); }
    fclose(f);
}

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

int main(int argc, char **argv) {
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    df_init();
    g_threads = omp_get_max_threads();
    if (argc >= 4 && !strcmp(argv[1], "c")) {
        int64_t n;
        uint8_t *in = slurp(argv[2], &n);
        Buf out = {0};
        compress(in, n, &out, NULL);
        spit(argv[3], out.p, out.n);
        free(in); free(out.p);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "d")) {
        int64_t len, n;
        uint8_t *in = slurp(argv[2], &len), *out;
        const int fault = decompress(in, len, &out, &n);
        if (fault) {
            fprintf(stderr, fault == -1 ? "not a stream of ours\n" : "the data doesn't match its checksum, so nothing was written\n");
            return 1;
        }
        spit(argv[3], out, n);
        free(in); free(out);
        return 0;
    }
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
    fprintf(stderr, "usage: fast c IN OUT | fast d IN OUT | fast bench FILE... | fast bench1 FILE... | fast batch T FILE...\n");
    return 2;
}
