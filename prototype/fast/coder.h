// The binary arithmetic coder and the adaptive coder for residuals, shared by every fast path.
// The coder is carry-less like the one proved in engine/coder, but it isn't that one: its bounds have 64 bits
// and not 32, so the proof doesn't cover it.
#pragma once
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

// The numbers of a, or of a and then b, at the places `at`, each a vector of the type T. Only GCC has a function for places that aren't known to the compiler.
#ifndef __clang__
#define MOVED(T, a, at) ((T)__builtin_shuffle(a, at))
#define MOVED2(T, a, b, at) ((T)__builtin_shuffle(a, b, at))
#else
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#define MOVED(T, a, at) (sizeof((a)[0]) == 4 ? (T)_mm512_permutexvar_epi32((__m512i)(at), (__m512i)(a)) : (T)_mm512_permutexvar_epi8((__m512i)(at), (__m512i)(a)))
#define MOVED2(T, a, b, at) (sizeof((a)[0]) == 4 ? (T)_mm512_permutex2var_epi32((__m512i)(a), (__m512i)(at), (__m512i)(b)) : (T)_mm512_permutex2var_epi8((__m512i)(a), (__m512i)(at), (__m512i)(b)))
#else
#define MOVED(T, a, at) ({ const T a_ = (a); const __typeof__(at) i_ = (at); T r_; enum { N_ = sizeof(T) / sizeof(a_[0]) }; for (int k_ = 0; k_ < N_; k_++) r_[k_] = a_[i_[k_] & (N_ - 1)]; r_; })
#define MOVED2(T, a, b, at) ({ const T a_ = (a), b_ = (b); const __typeof__(at) i_ = (at); T r_; enum { N_ = sizeof(T) / sizeof(a_[0]) }; \
    for (int k_ = 0; k_ < N_; k_++) { const unsigned j_ = (unsigned)i_[k_] & (2 * N_ - 1); r_[k_] = j_ < N_ ? a_[j_] : b_[j_ - N_]; } r_; })
#endif
#endif

// ---------------------------------------------------------------- damaged data
// A decoder that reads what no encoder writes leaves by a jump to decompress(), which then gives nothing back. That is
// never done within a parallel region: a job there only stops, or keeps to its bounds, and whoever started it looks.
static __thread jmp_buf *g_fault;
static __thread int g_nested;     // decoders within decoders
// fast.c may be compiled in two parts, so that each gets the compiler that does better with it: the predictor of the last bytes, which takes most of the time, is lastbytes.c then, and
// the rest has -DAPART. What both parts need is here.
#ifdef LAST_BYTES
_Noreturn __attribute__((cold, visibility("hidden"))) void bad_stream(void);
extern __attribute__((visibility("hidden"))) int g_short;
#else
#ifdef APART
#define BOTH_PARTS __attribute__((visibility("hidden")))
#else
#define BOTH_PARTS static
#endif
_Noreturn BOTH_PARTS __attribute__((cold, noinline)) void bad_stream(void) {
    if (g_fault) longjmp(*g_fault, 1);
    abort();
}
BOTH_PARTS int g_short;               // 1 if there wasn't enough memory
#endif
static inline void must(int ok) { if (__builtin_expect(!ok, 0)) bad_stream(); }
static inline void deeper(void) { must(++g_nested <= 16); }         // no encoder nests more than a few
static __thread int64_t g_held, g_hold_most;             // bytes for what paths hold within a block, see hold()
static inline void *got(void *p);
// Tables that a function keeps for each thread, all zero at first. As thread-local arrays, 6.6 MB in all, the system cleared them whenever a thread started, needed or not, which took 2.6 ms for each:
// on 16 threads, small files took longer than on one. These come when they are first used, and go with the thread.
typedef struct Own { struct Own *next; } Own;
static pthread_key_t g_own;
static pthread_once_t g_own_once = PTHREAD_ONCE_INIT;
static void own_free(void *p) { for (Own *o = p, *next; o; o = next) { next = o->next; free(o); } }
static void own_key(void) { if (pthread_key_create(&g_own, own_free)) abort(); }
static __attribute__((noinline, cold)) void *own_new(void **at, size_t bytes) {
    pthread_once(&g_own_once, own_key);
    Own *const o = got(aligned_alloc(64, (bytes + 64 + 63) / 64 * 64));
    memset(o, 0, (bytes + 64 + 63) / 64 * 64);
    o->next = pthread_getspecific(g_own);
    if (pthread_setspecific(g_own, o)) abort();
    return *at = (char *)o + 64;
}
#define OWN(T, name, n) static __thread void *name##_own; T *const name = name##_own ? name##_own : own_new(&name##_own, (size_t)(n) * sizeof(T))
#define OWN2(T, name, n, m) static __thread void *name##_own; T (*const name)[m] = name##_own ? name##_own : own_new(&name##_own, (size_t)(n) * (m) * sizeof(T))
static inline void *got(void *p) { if (__builtin_expect(!p, 0)) { g_short = 1; bad_stream(); } return p; }     // for sizes that the stream names

// Sums that damaged or odd data may take out of range: they wrap, the same way everywhere.
static inline int64_t add64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t sub64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }

// The tables of a predictor, all in one block, each at a multiple of 64 bytes and all 0. Large pages of 2 MB can then cover it: where each
// table has a block of its own, few do, and the processor has to look up where a page is many times for each byte.
static void *tables_new(int count, const size_t *size, void **part) {
    size_t all = 0;
    for (int i = 0; i < count; i++) all += (size[i] + 63) / 64 * 64;
    const size_t page = all < (size_t)1 << 20 ? 64 : (size_t)1 << 21;
    char *const p = aligned_alloc(page, (all + page - 1) / page * page);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
#ifdef MADV_HUGEPAGE
    if (page > 64) madvise(p, (all + page - 1) / page * page, MADV_HUGEPAGE);
#endif
    memset(p, 0, all);
    all = 0;
    for (int i = 0; i < count; i++) { part[i] = p + all; all += (size[i] + 63) / 64 * 64; }
    return p;
}
static inline int ilog2u(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }

typedef struct {
    uint64_t x1, x2, x;      // the bounds, and when decoding, what was read
    uint8_t *out;            // from malloc(). It moves when it gets longer, so it is to be taken from here once all is coded, and freed
    const uint8_t *in;
    int64_t o, ip;
    union {
        int64_t inlen;       // when decoding
        int64_t room;        // when coding, of `out`: always 8 bytes more than are written, for the end. With a place of its own, restoring pictures took 10% more instructions
    };
    int dec;
} Coder;

// Has the decoder read further than any encoder's output has it read? One reads 8 bytes at first and then as many as the
// encoder had written, which ends with 1 to 4 more. Asked now and then, so that what is damaged doesn't go on for long.
static inline int coder_over(const Coder *c) { return c->ip > c->inlen + 8; }

// How much odd data takes at the worst isn't known, so `room` is only what it should take. When that is used up, it gets more. A build with -DCODER_SMALL gives too little every time,
// which shows whoever keeps to an old place.
static __attribute__((cold, noinline)) uint8_t *coder_more(uint8_t *out, int64_t room) { return got(realloc(out, (size_t)room)); }
static inline void coder_init_behind(Coder *c, uint8_t *out, int64_t o, int64_t room) {       // behind the first o bytes of what malloc() gave
#ifdef CODER_SMALL
    room = o + 8; out = coder_more(out, room);
#endif
    *c = (Coder){.x2 = ~0ull, .out = out, .o = o, .room = room};
}
static inline void coder_init_enc(Coder *c, int64_t room) { coder_init_behind(c, got(malloc((size_t)room + 64)), 0, room + 64); }
static inline void coder_again(Coder *c) { *c = (Coder){.x2 = ~0ull, .out = c->out, .room = c->room}; }        // from the start, in the same place
static inline void coder_back(Coder *c, const Coder *was) {                                   // to where it was
    uint8_t *const out = c->out;
    const int64_t room = c->room;
    *c = *was; c->out = out; c->room = room;
}
static inline void coder_write(Coder *c, uint32_t v) {
    if (__builtin_expect(c->o + 12 > c->room, 0)) { c->room = 2 * c->room + 64; c->out = coder_more(c->out, c->room); }
    v = __builtin_bswap32(v);
    memcpy(c->out + c->o, &v, 4);
    c->o += 4;
}

// The next 4 bytes, with zeros after the end.
static inline uint32_t coder_read(Coder *c) {
    uint32_t v = 0;
    if (__builtin_expect(c->ip + 4 <= c->inlen, 1)) { memcpy(&v, c->in + c->ip, 4); v = __builtin_bswap32(v); }
    else for (int k = 0; k < 4; k++) v = v << 8 | (c->ip + k < c->inlen ? c->in[c->ip + k] : 0);
    c->ip += 4;
    return v;
}
static inline void coder_init_dec(Coder *c, const uint8_t *in, int64_t len) {
    *c = (Coder){.x2 = ~0ull, .in = in, .inlen = len, .dec = 1};
    c->x = coder_read(c);
    c->x = c->x << 32 | coder_read(c);
}

// The end: as few bytes as leave the decoder, which reads zeros after them, within the bounds.
static inline int64_t coder_finish(Coder *c) {
    for (int k = 1; k <= 8; k++) {
        const uint64_t low = k < 8 ? ~0ull >> 8 * k : 0, v = (c->x1 + low) & ~low;
        if (v < c->x1 || v > c->x2) continue;
        for (int b = 0; b < k; b++) c->out[c->o++] = (uint8_t)(v >> (56 - 8 * b));
        break;
    }
    return c->o;
}

// Codes one bit with p, the 12-bit probability that it is 1. When decoding, `bit` is ignored.
// The bounds have 64 bits, so 32 are settled at a time, which is rare enough for a branch.
static inline int code(Coder *c, int bit, int p) {
    const uint64_t x1 = c->x1, x2 = c->x2, xmid = x1 + ((x2 - x1) >> 12) * (uint32_t)p;
    uint64_t lo, hi;
    if (c->dec) {
        // Two ways, which the empty asm keeps apart. Most bits are likely ones, and then what follows starts before this one is known. Without
        // the jump all of it would wait: unpacking took 10% longer, and up to 60% for chained records and pictures.
        if (c->x <= xmid) { __asm__ volatile(""); bit = 1; lo = x1; hi = xmid; } else { __asm__ volatile(""); bit = 0; lo = xmid + 1; hi = x2; }
    } else { lo = bit ? x1 : xmid + 1; hi = bit ? xmid : x2; }        // here the bit is known, so no jump, which could be mispredicted
    while (__builtin_expect((lo ^ hi) >> 32 == 0, 0)) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo;
    c->x2 = hi;
    return bit;
}
// The same for a bit that is all but certainly 1: `rare` of 2^24 is the probability that it is not
static inline int code_sure(Coder *c, int bit, uint32_t rare) {
    const uint64_t x1 = c->x1, x2 = c->x2, xmid = x2 - ((x2 - x1) >> 24) * rare - 1;       // less 1, since the bounds may be closer than 2^24, and then there would be no room for a 0
    uint64_t lo, hi;
    if (c->dec) {
        // Two ways, which the empty asm keeps apart. Most bits are likely ones, and then what follows starts before this one is known. Without
        // the jump all of it would wait: unpacking took 10% longer, and up to 60% for chained records and pictures.
        if (c->x <= xmid) { __asm__ volatile(""); bit = 1; lo = x1; hi = xmid; } else { __asm__ volatile(""); bit = 0; lo = xmid + 1; hi = x2; }
    } else { lo = bit ? x1 : xmid + 1; hi = bit ? xmid : x2; }        // here the bit is known, so no jump, which could be mispredicted
    while (__builtin_expect((lo ^ hi) >> 32 == 0, 0)) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo;
    c->x2 = hi;
    return bit;
}

// Codes 8 bits of which nothing is known, at once: a 256th of the range is each value's. When decoding, `byte` is ignored.
static inline int code_byte(Coder *c, int byte) {
    const uint64_t part = (c->x2 - c->x1) >> 8;
    if (__builtin_expect(!part, 0)) {   // the bounds lie close on both sides of a multiple of 2^32: bit by bit, which always works
        int v = 1;
        while (v < 256) v = v << 1 | code(c, byte >> (7 - ilog2u(v) + 1) & 1, 2048);
        return v & 255;
    }
    if (c->dec) { const uint64_t b = (c->x - c->x1) / part; byte = b > 255 ? 255 : (int)b; }
    uint64_t lo = c->x1 + part * (uint64_t)byte, hi = lo + part - 1;
    while ((lo ^ hi) >> 32 == 0) {
        if (c->dec) c->x = c->x << 32 | coder_read(c);
        else coder_write(c, (uint32_t)(hi >> 32));
        lo <<= 32;
        hi = hi << 32 | 0xffffffffu;
    }
    c->x1 = lo;
    c->x2 = hi;
    return byte;
}

// Codes a bit with an adaptive 16-bit probability.
static inline int code_p(Coder *c, int bit, uint16_t *s, int rate) {
    int p = *s >> 4;
    p = p < 1 ? 1 : p > 4095 ? 4095 : p;
    bit = code(c, bit, p);
    if (bit) *s += (65535 - *s) >> rate; else *s -= *s >> rate;
    return bit;
}

static inline uint64_t zigzag(int64_t v) { return v >= 0 ? (uint64_t)v << 1 : ((uint64_t)(-(v + 1)) << 1) | 1; }
static inline int64_t unzigzag(uint64_t u) { return (u & 1) ? -(int64_t)(u >> 1) - 1 : (int64_t)(u >> 1); }

// ---------------------------------------------------------------- residuals
// A value u is sent as its bit length k (0..63), by a binary tree whose probabilities depend on a
// context, then the two bits below the leading one with adaptive probabilities, then the rest as
// they are. The probabilities start where a geometric distribution around the context would put them.
#define RES_CTX 64
typedef struct {
    uint16_t len[RES_CTX][64];
    uint16_t top[RES_CTX][64][4];
} Res;

static inline void res_init(Res *r) {
    for (int i = 0; i < RES_CTX; i++) {
        for (int node = 1; node < 64; node++) {
            // the lengths below `node`'s subtree: is the next bit of k a 1, if k is near i?
            int depth = 31 - __builtin_clz((unsigned)node), lo = (node - (1 << depth)) << (6 - depth);
            int mid = lo + (1 << (5 - depth));   // the smallest k with this bit set
            int p = mid <= i ? 40000 : mid <= i + 1 ? 20000 : 6000;
            r->len[i][node] = (uint16_t)p;
        }
        for (int j = 0; j < 64; j++) for (int k = 0; k < 4; k++) r->top[i][j][k] = 30000;
    }
}

static inline uint64_t res_code(Res *r, Coder *c, int ctx, uint64_t u) {
    uint16_t *t = r->len[ctx];
    int k = c->dec ? 0 : ilog2u(u);
    int node = 1;
    for (int b = 5; b >= 0; b--) node = (node << 1) | code_p(c, (k >> b) & 1, &t[node], 4);
    k = node - 64;
    uint64_t v = 0;
    if (k > 0) {
        v = 1;
        int below = k - 1, adapt = below < 2 ? below : 2;
        for (int i = 0; i < adapt; i++) {
            int b = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code_p(c, b, &r->top[ctx][k][(i << 1) | (int)(v & 1)], 5);
        }
        for (int i = adapt; i < below; i++) {
            int b = c->dec ? 0 : (int)((u >> (below - 1 - i)) & 1);
            v = (v << 1) | (uint64_t)code(c, b, 2048);
        }
    }
    return v;
}
