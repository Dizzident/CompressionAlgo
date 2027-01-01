// Video without loss: frames of one or more planes, each sample foretold from those around it and from where it was in the frame before.
//
// The packer does the thinking. Every unit of 16 x 16 pixels has a vector, and in each plane one of up to 64 sets of weights: a sample's prediction is the
// sum of its inputs times these. The sets are found by least squares over all units that take them, and only what changes from frame to frame
// is sent. So are the distributions that go with how large the errors were nearby and in the frame before.
// The decoder learns nothing: it multiplies whole numbers and looks up tables, so it is fast and the same on every machine.
//
// A frame is decoded in bands of 32 lines, see vkern.h. A band needs the one above it, and the bands of the frame before that its vectors reach. So many frames can be decoded
// at once, each some bands behind the one before it. In a frame with few samples to code, the lines share 8 states or a single one, since 32 of them have too much to say for themselves.
#pragma once
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include "coder.h"
#include "vkern.h"
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#ifdef __clang__
#pragma clang fp contract(off)
#endif

enum { V_UNIT = 16, V_PAD = 64, V_PLANES = 4, V_SETS = 64, V_NEAR = 36, V_THEN = 9, V_BEFORE = 5, V_BESIDE = 8, V_AGAIN = 4, V_ROUND = 29, V_BAND = 32, V_CARES = 8 };
enum { VI_THEN = V_NEAR, VI_BEFORE = VI_THEN + V_THEN, VI_ACROSS = VI_BEFORE + V_BEFORE, VI_BESIDE = VI_ACROSS + 2, VI_AGAIN = VI_BESIDE + V_BESIDE, V_IN = VI_AGAIN + V_AGAIN };      // where each kind of inputs begins
_Static_assert(V_IN == 64, "the inputs of a plane are told by 64 bits");
enum { V_NEED = 16 * (64 + 64) + 64, V_FEW = 1 << 19, V_FEWER = 1 << 16 };       // bytes of the stream that a block may take or look at; with fewer samples to code than these, a frame has 8 states, and only one
typedef struct { int W, H, sx, sy, st; } VPlane;         // sx, sy: 1 where it has half as many samples as the first. st: from line to line in memory
typedef struct { int planes, bits, uw, uh, bands, two, ff; VPlane p[V_PLANES]; } VShape;     // units across and down; two: the second and third plane have half as many lines, and share their bands; ff: bits after the point of errors
typedef struct { int16_t x, y; } VMv;                    // quarters of a pixel
// The weights of a set as vectors take them: two words each, for two samples side by side
typedef struct {
    int32_t here, side, line, second;                    // for the errors of the frame before and of the first plane at the same place; those to the right and to the left; below and above; that of the second plane
    int32_t beside[6], again[6];                         // lines beside, of the first plane and of the second one: from 2 before a sample on and from there on, in its line; the same in the line above; from there on two above, and below
    int32_t up[3][6];                                    // samples in lines above, from 1 to 3 lines up: from 6, 4, 2 before, 0, 2 and 4 after
} VBy;
// Weights may also go by where a sample is within a small period of nx columns and ny lines. Pictures that were stretched on their way have samples of other kinds there, and interlaced ones have lines of other times.
// Each set then has changes of its weights nearby for each place. What these add up to comes off the weight of the first one that the plane takes, so that every place has the same sum. And the widths of the
// distributions move by so many steps
enum { V_PLACES = 16, V_COLS = 8, V_ROWS_OF = 4 };       // the most: nx * ny, nx, ny
typedef struct {
    int8_t move[V_PLACES];
    int16_t w[V_SETS][V_NEAR][V_PLACES];                 // the changes. (Vectors may read 8 of them from any place on, and so what follows here as well)
    _Alignas(64) uint32_t pair[V_SETS + 1][VK_SLOTS][V_PLACES];       // weights with these, as those of the frame below; the last ones are 0
} VPlaces;
// A camera sees one color at each place, and makes up the others from those around it. So what a plane has in common with those before it goes by places too, and reaches as far as the camera looked: to 5 x 5 samples
// around the same place, each less the one there. Where the first plane has two samples for one, these are 6 x 5, from two before the first of the two on.
// two: these weights and those for all places together, for two samples side by side: by the line, the plane, and the column. Three of them for each of five lines, from two before the place on, and one before those in its line
enum { V_TWOS = 16 };
typedef struct {
    int16_t w[V_SETS][2][V_ROUND][V_PLACES];             // the changes
    _Alignas(64) int32_t two[V_SETS][V_ROWS_OF][2][V_TWOS][V_COLS];
} VRound;
typedef struct {                                         // a frame as the decoder keeps it
    uint16_t *s[V_PLANES];                               // samples
    int16_t *e[V_PLANES];                                // less their predictions
    uint16_t *run[V_PLANES];                             // running sums of the errors in the last line of a band, and in the one above it
    VMv *mv;
    uint8_t *copy, *set[V_PLANES];                       // of each unit: is it as in the frame before; its sets of weights
    int sets[V_PLANES], first, states;                   // first: nothing before it is used; states: 32, 8 or 1, see vkern.h
    int16_t w[V_PLANES][V_SETS][V_IN];
    uint64_t use[V_PLANES]; uint8_t anew[V_PLANES];      // which inputs a plane takes, by bits; the weights of the others are 0. anew: others than in the frame before
    int ups[V_PLANES]; int8_t up[V_PLANES][V_NEAR];      // those of them that are in lines above
    int more[V_PLANES]; int8_t with[V_PLANES][VK_MORE][2];        // further pairs of samples nearby, see vkern.h
    int8_t upper[V_PLANES][VK_SLOTS][3]; int uppers[V_PLANES][3];        // of these and the fixed ones those in lines above, the highest first: which weight, how many lines up, and where the first sample is; and how many are at least 1, 2 and 3 lines up
    uint32_t pair[V_PLANES][V_SETS + 1][VK_SLOTS];       // weights of the samples nearby as the decoder takes them; the last ones are 0
    VBy by[V_PLANES][V_SETS];                            // the others, as v_unit() does
    int nx[V_PLANES], ny[V_PLANES]; VPlaces *place[V_PLANES];            // the period of the places, 1 and 1 if there are none; what goes by them, once there were any
    int rounds[V_PLANES]; VRound *round[V_PLANES];       // of how many planes before it the samples around go by places, or 0; their weights
    uint8_t care[V_PLANES], shape[V_PLANES], id[V_PLANES][128];          // how errors nearby count, the shape of the distributions, and how narrow the one of each level is
    uint16_t xh[VK_LANES], xl[VK_LANES];                 // where decoding is
    const uint8_t *in, *end; uint8_t tail[2 * V_NEED + 64]; int in_tail, bad;
    int *need;                                           // of each band: the last one that it needs of the frame before
    void *mem;
} VFrame;

// ---------------------------------------------------------------- where the inputs are
// Samples nearby. The decoder takes them two by two: 16, and 4 more that come with them, and then 8 pairs of which it takes those that are used
static const int8_t VN[V_NEAR][2] = {{-1, 0}, {-2, 0}, {-3, 0}, {0, -1}, {-1, -1}, {1, -1}, {0, -2}, {-2, -1}, {2, -1}, {-1, -2}, {1, -2}, {-2, -2}, {2, -2}, {0, -3}, {-3, -1}, {3, -1}, {-4, 0}, {-4, -1}, {-3, -2}, {-1, -3},
                                     {-5, 0}, {-6, 0}, {-7, 0}, {-8, 0}, {-9, 0}, {-10, 0}, {-5, -1}, {-6, -1}, {-4, -2}, {-5, -2}, {4, -2}, {3, -2}, {-2, -3}, {-3, -3}, {2, -3}, {1, -3}};
enum { V_PAIRED = V_NEAR - 2 * VK_MORE, V_FAR = 10 };    // where those 8 pairs begin; how far to the left one may be
static const int8_t V_WITH[VK_MORE][2] = {{5, 0}, {7, 0}, {9, 0}, {9, 1}, {12, 2}, {4, 2}, {14, 3}, {10, 3}};       // where they are for the decoder: steps back, lines up
static const int8_t VE[V_BEFORE][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};       // errors of the frame before
static const int8_t VT9[V_THEN][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
static const int8_t VB[V_BESIDE][2] = {{-1, 0}, {0, -1}, {1, 0}, {0, 1}, {1, -1}, {-1, -1}, {-2, 0}, {0, -2}};      // samples of the first plane around the same place, each less the one there: where that one changes, the colors often do too
static const int8_t VR[V_ROUND][2] = {{-2, -2}, {-1, -2}, {0, -2}, {1, -2}, {2, -2}, {-2, -1}, {-1, -1}, {0, -1}, {1, -1}, {2, -1}, {-2, 0}, {-1, 0}, {1, 0}, {2, 0}, {-2, 1}, {-1, 1}, {0, 1}, {1, 1}, {2, 1}, {-2, 2}, {-1, 2}, {0, 2}, {1, 2}, {2, 2},
                                      {3, -2}, {3, -1}, {3, 0}, {3, 1}, {3, 2}};       // those that go by places
// After those come samples of the frame before and its errors, the errors of the first and the second plane at the same place, and what is beside it in the first plane and, for the third and the fourth, in the second one.
// All that a plane can take, by bits
static inline uint64_t v_may(const VShape *h, int k, int first) {
    uint64_t m = (1ull << V_NEAR) - 1;
    if (!first) m |= ((1ull << (V_THEN + V_BEFORE)) - 1) << VI_THEN;
    if (k) m |= (k > 1 ? 3ull : 1ull) << VI_ACROSS;
    if (k) m |= ((1ull << V_BESIDE) - 1) << VI_BESIDE;
    if (k > 1 && !(h->p[k].sx | h->p[k].sy)) m |= ((1ull << V_AGAIN) - 1) << VI_AGAIN;
    return m;
}
static inline int v_base(int first) { return first ? 0 : VI_THEN; }        // the one whose weight is what the others nearby and in the frame before leave of 256. It's always there
typedef struct { int around, across, beside, again; } VInputs;       // which of the errors around, of the other planes' errors; how many samples beside
static inline VInputs v_inputs(const VFrame *f, int k) {
    const uint64_t m = f->use[k];
    return (VInputs){(int)(m >> (VI_BEFORE + 1)) & ((1 << (V_BEFORE - 1)) - 1), (int)(m >> VI_ACROSS) & 3, m >> VI_BESIDE & ((1 << V_BESIDE) - 1) ? V_BESIDE : 0, m >> VI_AGAIN ? V_AGAIN : 0};
}
static inline int v_places(const VFrame *f, int k) { return f->nx[k] * f->ny[k]; }
static void v_place_room(VFrame *f, int k) { if (!f->place[k]) f->place[k] = got(aligned_alloc(64, sizeof *f->place[k])), memset(f->place[k], 0, sizeof *f->place[k]); }
// Of how many planes the samples around may go by places: of the first one, and of the second if all are alike. None if there are fewer lines; how many samples; and where the first of two is
static inline int v_rounds(const VShape *h, int k) { return !k || h->p[k].sy ? 0 : k > 1 && !h->p[k].sx ? 2 : 1; }
static inline int v_round_of(const VShape *h, int k) { return h->p[k].sx ? V_ROUND : V_ROUND - 5; }
static inline int v_two_x(int i) { return i < 15 ? i % 3 * 2 - 2 : -4; }
static inline int v_two_y(int i) { return i < 15 ? i / 3 - 2 : 0; }
static void v_round_room(VFrame *f, int k) { if (!f->round[k]) f->round[k] = got(aligned_alloc(64, sizeof *f->round[k])), memset(f->round[k], 0, sizeof *f->round[k]); }
static void v_uses(VFrame *f, int k) { f->ups[k] = 0; for (int i = 0; i < V_NEAR; i++) if (f->use[k] >> i & 1 && VN[i][1]) f->up[k][f->ups[k]++] = (int8_t)i; }

// ---------------------------------------------------------------- distributions
// How much the errors nearby count, of which each plane of a frame takes one line: those to the left, the running sum of that line, above, beside that, running, two above, running, and around the same place in the frame before
static const VkCare V_CARE[V_CARES] = {{6, 2, 2, 4, 2, 2, 2, 1, 8}, {32, 8, 0, 24, 8, 0, 4, 0, 4}, {4, 2, 2, 4, 2, 2, 2, 2, 16}, {12, 2, 3, 8, 2, 2, 2, 1, 48}, {2, 0, 3, 2, 0, 3, 0, 3, 16}, {8, 4, 2, 10, 6, 1, 4, 1, 4}, {6, 2, 3, 4, 2, 2, 2, 2, 4}, {16, 4, 1, 16, 4, 0, 0, 0, 0}};
static struct { VkShape shape[VK_SHAPES]; uint16_t mod[V_COLS + 1][V_COLS + V_UNIT]; } VT;    // mod[n][i]: i mod n
static void v_wide_tables(void);
static void v_tables(void) { v_wide_tables(); for (int i = 0; i < VK_SHAPES; i++) vk_shape(&VT.shape[i], i); for (int n = 1; n <= V_COLS; n++) for (int i = 0; i < V_COLS + V_UNIT; i++) VT.mod[n][i] = (uint16_t)(i % n); }
static void v_ready(void) { static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, v_tables); }

// ---------------------------------------------------------------- frames
static int v_point(int bits) { return bits < 10 ? 4 : 14 - bits; }
static VShape v_shape(int planes, int bits, const int (*size)[2]) {
    VShape h = {.planes = planes, .bits = bits, .ff = v_point(bits)};
    h.uw = (size[0][0] + V_UNIT - 1) / V_UNIT; h.uh = (size[0][1] + V_UNIT - 1) / V_UNIT; h.bands = (h.uh + 1) / 2;
    for (int k = 0; k < planes; k++) {
        VPlane *const p = &h.p[k];
        p->W = size[k][0]; p->H = size[k][1];
        p->sx = k && p->W < size[0][0]; p->sy = k && p->H < size[0][1];
        p->st = (p->W + 2 * V_PAD + 31) & ~31;
    }
    h.two = planes == 3 && h.p[1].sy;
    return h;
}
static int64_t v_frame_size(const VShape *h) {
    int64_t n = 0;
    for (int k = 0; k < h->planes; k++) n += (int64_t)h->p[k].st * (h->p[k].H + 8) * 4 + 256 + h->uw * h->uh + 64;
    return n + (int64_t)h->uw * h->uh * 5 + h->bands * 4 + 320;
}
static void v_frame_new(const VShape *h, VFrame *f) {
    memset(f, 0, sizeof *f);
    char *m = f->mem = got(calloc(1, (size_t)v_frame_size(h) + 64));      // new memory is cleared as it's first used, and so by all threads and not by one before they start
    #define V_TAKE(to, type, count) { m = (char *)(((uintptr_t)m + 63) & ~(uintptr_t)63); to = (type *)m; m += (size_t)(count) * sizeof(type); }
    const int units = h->uw * h->uh;
    for (int k = 0; k < h->planes; k++) {
        const VPlane *p = &h->p[k]; const size_t n = (size_t)p->st * (p->H + 1);
        V_TAKE(f->s[k], uint16_t, n) f->s[k] += V_PAD;
        V_TAKE(f->e[k], int16_t, n) f->e[k] += V_PAD;
        V_TAKE(f->run[k], uint16_t, 2 * p->st) f->run[k] += V_PAD;
        V_TAKE(f->set[k], uint8_t, units)
    }
    V_TAKE(f->mv, VMv, units) V_TAKE(f->need, int, h->bands) V_TAKE(f->copy, uint8_t, units)
    for (int k = 0; k < V_PLANES; k++) f->nx[k] = f->ny[k] = 1;
}
static void v_frame_free(VFrame *f) { for (int k = 0; k < V_PLANES; k++) free(f->place[k]), free(f->round[k]), f->place[k] = NULL, f->round[k] = NULL; free(f->mem); f->mem = NULL; }

// ---------------------------------------------------------------- samples of the frame before, between its pixels
// A vector ends between pixels. The sample there is made of 4 x 4 around it, by a filter of 4 places each way, and the ones beside it of 2 x 2 each. As all of these are among the same 16, their weights are put together
// first, and the samples themselves are only multiplied once.
static const int8_t VF[8][4] = {{0, 32, 0, 0}, {-1, 29, 5, -1}, {-2, 27, 8, -1}, {-3, 23, 14, -2}, {-2, 18, 18, -2}, {-2, 14, 23, -3}, {-1, 8, 27, -2}, {-1, 5, 29, -1}};       // in 32nds, for each eighth of a pixel
static inline int v_short(int v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }
static void v_sixteen(const int16_t *w, int n, int fx, int fy, int16_t *to) {      // from n weights in 256ths of the sample and those beside it, those of the 16, in 4096ths. They add up to the same
    int32_t t[4][4]; int sum = 0, all = 0;
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) t[j][i] = w[0] * VF[fy][j] * VF[fx][i] + 32;
    for (int q = 1; q < n; q++) { const int i = VT9[q][0] + 1, j = VT9[q][1] + 1, v = 16 * w[q]; t[j][i] += v * (8 - fy) * (8 - fx); t[j][i + 1] += v * (8 - fy) * fx; t[j + 1][i] += v * fy * (8 - fx); t[j + 1][i + 1] += v * fy * fx; }
    for (int q = 0; q < n; q++) all += w[q];
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) t[j][i] >>= 6, sum += t[j][i];
    t[1 + (fy > 3)][1 + (fx > 3)] += 16 * all - sum;
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) to[4 * j + i] = (int16_t)v_short(t[j][i]);
}

// ---------------------------------------------------------------- a band
enum { VB_WIDE = 256, VB_BACK = 160, VB_ST = VB_WIDE + VB_BACK, VB_TOP = VB_WIDE / 4 - 1, VG_PAD = 8, VG_ST = VB_WIDE + 32 };        // what is known before decoding is made for so many samples of each line at a time, and kept until the last line has passed it
// The same weights by places. A line is 4 samples behind the one above it, so all lanes are at the same x mod 4, and in the entry for four samples each line stands that many further back as it is lower: which place
// an entry is for depends on the step mod 4 and on the step / 4 mod ny alone. There is a table for each of these
enum { V_TABLES = 16, V_MOVES = V_COLS * (V_COLS - 1) };
typedef struct {
    uint32_t w[V_TABLES][4][VK_SLOTS * VK_WL];
    uint16_t move[V_MOVES + VK_STEPS][VK_LANES];         // what comes to the widths of the lanes of a step, by words. It starts again after `turn` of them
    int32_t at[2][V_ROWS_OF][VK_STEPS];                  // where the weights of the steps of a block are, for lanes 0 to 15 and the others, by the line mod ny that its first step has
    uint8_t order[2][V_PLACES][4 * V_TABLES];            // for which places the entries of a unit are, for all tables one after the other: by plane and by the unit, counted from the left of the picture, mod `turns`
    int turn, many, tables[2], turns[2], nx[2], ny[2], each;       // how many of the tables are in use, and how many a plane needs
} VTables;
typedef struct {                                         // room for one thread
    int32_t (*base)[VB_ST]; uint16_t (*sum)[VB_ST];      // of each line of a band: predictions without the samples nearby; how large the errors are around in the frame before
    uint32_t (*wt)[VK_SLOTS * VK_WL];                    // weights by lines and by 4 samples, from the last to the first: of two rows of units in two planes
    uint16_t (*top)[8];                                  // what the lines above the band say of the errors in its first two, by steps
    VkIn *in; VkOut *out; VkWave *wave;
    uint8_t *busy, *part, *marks[2];                     // of each block, from -1 on: samples of it are in the stream; not all of them. The same by 4 samples, for each row of units
    uint16_t *grey, *first, *fourth[2]; int16_t *flat;   // what stands above the first line
    uint16_t *guide[3];                                  // lines of the first and of the second plane beside a part of a band, from two above it to one below, and the errors of the first plane, see v_guide()
    VTables *by;                                         // for bands with weights by places
    void *mem;
} VRoom;
typedef struct {                                         // a band of a plane, or of two, and what is above it
    const VShape *h; VFrame *f; const VFrame *r; VRoom *m;       // r: the frame before, NULL if nothing before is used
    int k, planes, row, y0, N, uh, lines, W, H, two, by; // the first plane and how many; the first row of units; the size of a unit; lines of each plane; by: weights go by places
    int guided[3];                                       // for which part of it the room has lines of other planes
    const uint16_t *up[2][3], *run[2][2]; const int16_t *upe[2][2];      // samples, running sums and errors of the lines above, from the last one on
} VBandOf;
static int64_t v_room_size(const VShape *h) {
    const int64_t W = (int64_t)h->uw * V_UNIT + 2 * V_PAD + 64;
    return ((int64_t)V_BAND * VB_ST * 6 + 4 * 4 * VK_SLOTS * VK_WL + 16 * (VB_WIDE + 32) + (int64_t)sizeof(VkIn) + (int64_t)sizeof(VkOut) + (int64_t)sizeof(VkWave) + W / 2 + 512 + W * 2 * 5 + 3 * (V_BAND + 3) * VG_ST * 2 + 4096) | 63;
}
static void v_room_new(const VShape *h, VRoom *r) {
    const size_t W = (size_t)h->uw * V_UNIT + 2 * V_PAD + 64;
    char *m = r->mem = got(aligned_alloc(64, (size_t)v_room_size(h) + 1)); r->by = NULL;
    memset(m, 0, (size_t)v_room_size(h));
    r->base = (void *)m; m += sizeof *r->base * V_BAND; r->sum = (void *)m; m += sizeof *r->sum * V_BAND; r->wt = (void *)m; m += sizeof *r->wt * 4; r->top = (void *)m; m += sizeof *r->top * (VB_WIDE + 32);
    r->in = (void *)m; m += sizeof *r->in; r->out = (void *)m; m += sizeof *r->out; r->wave = (void *)m; m += sizeof *r->wave;
    V_TAKE(r->busy, uint8_t, W / 8 + 64) V_TAKE(r->part, uint8_t, W / 8 + 64) V_TAKE(r->marks[0], uint8_t, W / 32 + 64) V_TAKE(r->marks[1], uint8_t, W / 32 + 64)
    V_TAKE(r->grey, uint16_t, W) V_TAKE(r->first, uint16_t, W) V_TAKE(r->fourth[0], uint16_t, W) V_TAKE(r->fourth[1], uint16_t, W) V_TAKE(r->flat, int16_t, W)
    for (int z = 0; z < 3; z++) V_TAKE(r->guide[z], uint16_t, (V_BAND + 3) * VG_ST)
    must(m <= (char *)r->mem + v_room_size(h));
    const int far = 4 << h->ff;                          // above the first line of all: grey, and errors of 4
    for (size_t i = 0; i < W; i++) r->grey[i] = (uint16_t)(1 << (h->bits - 1)), r->flat[i] = (int16_t)far, r->first[i] = (uint16_t)(4 * far);
    r->grey += V_PAD; r->flat += V_PAD; r->first += V_PAD; for (int i = 0; i < 2; i++) r->fourth[i] += V_PAD;
}
static void v_room_by(VRoom *r) { r->by = got(aligned_alloc(64, (sizeof *r->by + 63) & ~(size_t)63)); r->by->each = 0; memset(r->by->order, 0, sizeof r->by->order); }       // for decoding. Most of it isn't touched before there are places
static void v_room_free(VRoom *r) { free(r->by); free(r->mem); }
static inline __attribute__((always_inline)) int v_cap(int e) { e = abs(e); return e < VK_ERR ? e : VK_ERR; }           // an error as those around it see it

static void v_band(VBandOf *a, const VShape *h, VFrame *f, const VFrame *r, VRoom *m, int k, int band) {
    const VPlane *const p = &h->p[k];
    *a = (VBandOf){.h = h, .f = f, .r = f->first ? NULL : r, .m = m, .k = k, .planes = h->two && k ? 2 : 1, .row = 2 * band, .N = V_UNIT >> p->sx, .uh = V_UNIT >> p->sy, .W = p->W, .H = p->H, .two = h->two && k, .by = v_places(f, k) > 1 || (h->two && k && v_places(f, k + 1) > 1), .guided = {-1, -1, -1}};
    a->y0 = a->row * a->uh; a->lines = 2 * a->uh;
    for (int q = 0; q < a->planes; q++) {
        for (int i = 0; i < 3; i++) a->up[q][i] = a->y0 ? f->s[k + q] + (int64_t)(a->y0 - 1 - i) * p->st : a->r ? a->r->s[k + q] : m->grey;
        for (int i = 0; i < 2; i++) a->upe[q][i] = a->y0 ? f->e[k + q] + (int64_t)(a->y0 - 1 - i) * p->st : a->r ? a->r->e[k + q] : m->flat;
        for (int i = 0; i < 2; i++) a->run[q][i] = a->y0 ? f->run[k + q] + (int64_t)i * p->st : a->r ? m->fourth[q] : m->first;
        if (!a->y0 && a->r) { const int16_t *const e = a->r->e[k + q]; for (int x = -V_PAD / 2; x < p->W + V_PAD / 2; x++) m->fourth[q][x] = (uint16_t)(4 * v_cap(e[x])); }
    }
}
static inline __attribute__((always_inline)) void v_mac(int32_t *restrict a, const int16_t *restrict s, int w, int n) { for (int i = 0; i < n; i++) a[i] = (int32_t)((uint32_t)a[i] + (uint32_t)(w * s[i])); }
static inline int v_clamp(int x, int least, int most) { return x < least ? least : x > most ? most : x; }
// Lines of plane z beside a part of a band, by the mean of its samples where it has more: from two above the band to one below. That one isn't decoded yet, so it's as the last one, and those
// above the picture are as the first. For z = 2 the errors of the first plane, which has more samples then
static void v_guide_part(VBandOf *a, int z, int part) {
    const int errors = z == 2; const VPlane *const l = &a->h->p[errors ? 0 : z]; const int end = a->y0 + a->lines < a->H ? a->y0 + a->lines : a->H, sx = l->W > a->W, sy = l->H > a->H, from = part * VB_WIDE - VG_PAD, most = ((l->W + V_PAD) >> sx) - from, n = most < VG_ST ? most : VG_ST;
    a->guided[z] = part;
    for (int j = -2; j <= a->lines; j++) {
        const int y = v_clamp(a->y0 + j, 0, end - 1); const uint16_t *restrict u = (errors ? (const uint16_t *)a->f->e[0] : a->f->s[z]) + ((int64_t)y << sy) * l->st + (int64_t)from * (1 << sx), *restrict w = sy && 2 * y + 1 < l->H ? u + l->st : u; uint16_t *restrict to = a->m->guide[z] + (2 + j) * VG_ST;
        if (!sx && errors) { for (int x = 0; x < n; x++) to[x] = (uint16_t)(((int16_t)u[x] + (int16_t)w[x] + 1) >> 1); continue; }
        if (!sx) { memcpy(to, u, (size_t)n * 2); continue; }
#if VK_WIDE
        const __m512i ones = _mm512_set1_epi16(1), two = _mm512_set1_epi32(2);
        for (int x = 0; x < n; x += 16) _mm256_storeu_si256((__m256i *)(to + x), _mm512_cvtepi32_epi16(_mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(_mm512_loadu_si512(u + 2 * x), ones), _mm512_madd_epi16(_mm512_loadu_si512(w + 2 * x), ones)), two), 2)));
#elif VK_TWICE
        const __m256i ones = _mm256_set1_epi16(1), two = _mm256_set1_epi32(2);
        for (int x = 0; x < n; x += 16) {
            __m256i m[2]; for (int i = 0; i < 2; i++) m[i] = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(V2_LOAD(u + 2 * x + 16 * i), ones), _mm256_madd_epi16(V2_LOAD(w + 2 * x + 16 * i), ones)), two), 2);
            V2_STORE(to + x, _mm256_permute4x64_epi64(_mm256_packus_epi32(m[0], m[1]), 0xD8));
        }
#else
        for (int x = 0; x < n; x++) to[x] = (uint16_t)((u[2 * x] + u[2 * x + 1] + w[2 * x] + w[2 * x + 1] + 2) >> 2);
#endif
    }
}
// What stands in plane z where a unit begins that has its first sample at x0 and y0: from two samples and lines before it to one line and two samples after it, with VG_ST from line to line
static inline const uint16_t *v_guide(VBandOf *a, int z, int x0, int y0) {
    const int part = x0 / VB_WIDE; if (a->guided[z] != part) v_guide_part(a, z, part);
    return a->m->guide[z] + (2 + y0 - a->y0) * VG_ST + VG_PAD + x0 - part * VB_WIDE;
}
// A line of a plane as a band of another one after it sees it. Those below the band aren't decoded yet, so they are as if mirrored at its last one: then they are at the same place of a period of two. Above the picture, too
static inline const uint16_t *v_line(const VBandOf *a, int z, int y) {
    const int end = a->y0 + a->lines < a->H ? a->y0 + a->lines : a->H;
    return a->f->s[z] + (int64_t)v_clamp(y < 0 ? -y : y < end ? y : 2 * (end - 1) - y, 0, end - 1) * a->h->p[z].st;
}
// The weights of such inputs, for each place, and that of the sample at the same place, which makes them differences
static inline void v_guide_weights(const int16_t *w, int n, int16_t *to) { int sum = 0; for (int i = 0; i < V_BESIDE; i++) to[i] = i < n ? w[i] : 0, sum += to[i]; to[V_BESIDE] = (int16_t)-sum; }
#define V_AS_TWO(x, y) ((int32_t)((uint32_t)(uint16_t)(x) | (uint32_t)(uint16_t)(y) << 16))
static void v_by(const int16_t *w, int ff, VBy *o) {
    const int16_t *const we = w + VI_BEFORE, *const wa = w + VI_ACROSS; const int fine = 1 << (4 - ff);
    o->here = V_AS_TWO(v_short(we[0] * fine), v_short(wa[0] * fine)); o->side = V_AS_TWO(v_short(we[1] * fine), v_short(we[2] * fine)); o->line = V_AS_TWO(v_short(we[3] * fine), v_short(we[4] * fine)); o->second = V_AS_TWO(wa[1], 0);
    for (int z = 0; z < 2; z++) {
        int16_t g[V_BESIDE + 1]; v_guide_weights(w + (z ? VI_AGAIN : VI_BESIDE), z ? V_AGAIN : V_BESIDE, g); int32_t *const to = z ? o->again : o->beside;
        to[0] = V_AS_TWO(g[6], g[0]); to[1] = V_AS_TWO(g[V_BESIDE], g[2]); to[2] = V_AS_TWO(0, g[5]); to[3] = V_AS_TWO(g[1], g[4]); to[4] = V_AS_TWO(g[7], 0); to[5] = V_AS_TWO(g[3], 0);
    }
    int16_t up[3][12] = {{0}}; for (int i = 0; i < V_NEAR; i++) if (VN[i][1]) up[-1 - VN[i][1]][6 + VN[i][0]] = w[i];
    memcpy(o->up, up, sizeof up);
}
static void v_twos(const VShape *h, VFrame *f, int k) { // those that go by places
    VRound *const o = f->round[k]; const int nx = f->nx[k], P = v_places(f, k), sx = h->p[k].sx, many = v_round_of(h, k);
    for (int j = 0; j < f->sets[k]; j++) for (int z = 0; z < f->rounds[k]; z++) {
        const int16_t *const w = f->w[k][j] + (z ? VI_AGAIN : VI_BESIDE); int16_t all[6][6] = {{0}}; int sum = 0;
        for (int i = 0; i < (z ? V_AGAIN : V_BESIDE); i++) {
            const int x = VB[i][0], v = w[i]; int16_t *const to = all[x < -1 ? 5 : VB[i][1] + 2]; sum += v;
            if (sx) to[x < -1 ? 0 : 2 * x + 2] = (int16_t)(v >> 1), to[x < -1 ? 1 : 2 * x + 3] = (int16_t)(v - (v >> 1)); else all[VB[i][1] + 2][x + 2] = (int16_t)v;       // half of it for each of two
        }
        if (sx) all[2][3] = (int16_t)-(sum >> 1);
        for (int p = 0; p < P; p++) {
            int16_t t[6][6]; int left = 0; memcpy(t, all, sizeof t); for (int i = 0; i < many; i++) t[VR[i][1] + 2][VR[i][0] + 2] = (int16_t)(t[VR[i][1] + 2][VR[i][0] + 2] + o->w[j][z][i][p]);
            for (int i = 0; i < 36; i++) left += t[i / 6][i % 6];
            t[2][2] = (int16_t)-left;
            for (int i = 0; i < V_TWOS; i++) { const int32_t two = V_AS_TWO(t[i / 3][i % 3 * 2], t[i / 3][i % 3 * 2 + 1]); int32_t *const to = o->two[j][p / nx][z][i]; for (int x = p % nx; x < V_COLS; x += nx) to[x] = two; }
        }
    }
}
static void v_bys(const VShape *h, VFrame *f, int k) { for (int j = 0; j < f->sets[k]; j++) v_by(f->w[k][j], h->ff, &f->by[k][j]); if (f->rounds[k]) v_twos(h, f, k); }
// Where a unit's errors are in the frame before, by whole samples
static inline int v_there_x(const VPlane *p, int x, VMv m, int N) { return v_clamp(x + (((m.x >> p->sx) + 2) >> 2), 1 - V_PAD, p->W + V_PAD - N - 1); }
static inline int v_there_y(const VPlane *p, int y, VMv m) { return y + (((m.y >> p->sy) + 2) >> 2); }
// What the changes by places make of the lines above a band, for the first lines of a unit
static void v_ups_by(const VBandOf *a, int q, int u, int32_t *restrict base, int64_t st) {
    const VFrame *const f = a->f; const int k = a->k + q, N = a->N, x0 = u * N, nx = f->nx[k], ny = f->ny[k]; const int16_t (*const d)[V_PLACES] = (const int16_t (*)[V_PLACES])f->place[k]->w[f->set[k][a->row * a->h->uw + u]];
    for (int j = 0; j < 3 && a->y0 + j < a->H; j++) for (int c = 0; c < f->ups[k]; c++) {
        const int i = f->up[k][c]; if (VN[i][1] + j >= 0) continue;
        const uint16_t *restrict const s = a->up[q][-1 - VN[i][1] - j] + x0 + VN[i][0]; const int16_t *restrict const w = d[i] + (a->y0 + j) % ny * nx; int32_t *restrict const o = base + j * st;
        for (int x = 0; x < N; x++) o[x] = (int32_t)((uint32_t)o[x] + (uint32_t)(w[(x0 + x) % nx] * (int16_t)s[x]));
    }
}
// All that is known of a unit before its band is decoded: its predictions but for the samples nearby that belong to the band, and sums of the errors around in the frame before
static inline __attribute__((always_inline)) void v_unit_(VBandOf *a, int q, int row, int u, int32_t *restrict base, uint16_t *restrict sum, int64_t st, const int N) {
    const VShape *const h = a->h; const int k = a->k + q; const VPlane *const p = &h->p[k]; const VFrame *const f = a->f, *const r = a->r;
    const int uh = a->uh, y0 = row * uh, x0 = u * N, b = row * h->uw + u, ff = h->ff, lines = uh < p->H - y0 ? uh : p->H - y0, round = 1 << ff >> 1, x8 = x0 * 8 + (f->mv[b].x * 2 >> p->sx), y8 = y0 * 8 + (f->mv[b].y * 2 >> p->sy);
    const VInputs n = v_inputs(f, k); const int16_t *const w = f->w[k][f->set[k][b]], *const wt = w + VI_THEN, *const we = w + VI_BEFORE, *const wa = w + VI_ACROSS;
    const VMv m = f->mv[b]; const int ex = r ? v_there_x(p, x0, m, N) : 0, ey = r ? v_there_y(p, y0, m) : 0;
    int16_t of[16]; const int sx = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - N - 2) - 1, sy = (y8 >> 3) - 1, fine = 4 - ff;
    if (r) v_sixteen(wt, V_THEN, x8 & 7, y8 & 7, of);
    const uint16_t *g[2]; int16_t wg[2][V_BESIDE + 1]; const int rounds = f->rounds[k], has[2] = {rounds ? 0 : n.beside, rounds ? 0 : n.again};
    for (int z = 0; z < 2; z++) if (has[z]) g[z] = v_guide(a, z, x0, y0), v_guide_weights(w + (z ? VI_AGAIN : VI_BESIDE), has[z], wg[z]);
    for (int j = 0; j < lines; j++) {
        int32_t t[V_UNIT], *restrict o = base + j * st;
        for (int i = 0; i < N; i++) t[i] = 8;
        if (r) {
            for (int i = 0; i < 16; i++) v_mac(t, (const int16_t *)r->s[k] + (int64_t)v_clamp(sy + j + (i >> 2), 0, p->H - 1) * p->st + sx + (i & 3), of[i], N);
            for (int i = 0; i < V_BEFORE; i++) if (we[i]) v_mac(t, r->e[k] + (int64_t)v_clamp(ey + j + VE[i][1], 0, p->H - 1) * p->st + ex + VE[i][0], v_short(we[i] * (1 << fine)), N);
        }
        if (n.across & 1) {                              // the first plane's errors, by the mean where it has more samples
            const VPlane *const z = &h->p[0]; const int y = y0 + j; const int16_t *const e0 = f->e[0] + ((int64_t)y << p->sy) * z->st + ((int64_t)x0 << p->sx), *const e1 = ((y << p->sy) + p->sy) < z->H ? e0 + (p->sy ? z->st : 0) : e0;
            int16_t v[V_UNIT];
            if (p->sx) for (int i = 0; i < N; i++) v[i] = (int16_t)((e0[2 * i] + e0[2 * i + 1] + e1[2 * i] + e1[2 * i + 1] + 2) >> 2);
            else for (int i = 0; i < N; i++) v[i] = (int16_t)((e0[i] + e1[i] + 1) >> 1);
            v_mac(t, v, v_short(wa[0] * (1 << fine)), N);
        }
        for (int i = 0; i < N; i++) o[i] = t[i] >> 4;
        if (n.across & 2 && !a->two) { const int16_t *const v = f->e[1] + (int64_t)(y0 + j) * p->st + x0; for (int i = 0; i < N; i++) o[i] = (int32_t)((uint32_t)o[i] + (uint32_t)((wa[1] * v[i] + round) >> ff)); }
        for (int z = 0; z < 2; z++) if (has[z]) { const int16_t *const s = (const int16_t *)g[z] + j * VG_ST; for (int i = 0; i < has[z]; i++) v_mac(o, s + VB[i][1] * VG_ST + VB[i][0], wg[z][i], N); v_mac(o, s, wg[z][V_BESIDE], N); }
        for (int z = 0; z < rounds; z++) for (int i = 0; i < 15 + p->sx; i++) {
            const int32_t *const by = f->round[k]->two[f->set[k][b]][(y0 + j) % f->ny[k]][z][i]; const int16_t *const s = (const int16_t *)v_line(a, z, y0 + j + v_two_y(i)) + ((int64_t)x0 << p->sx) + v_two_x(i);
            for (int x = 0; x < N; x++) o[x] = (int32_t)((uint32_t)o[x] + (uint32_t)((int16_t)by[x % V_COLS] * s[x << p->sx]) + (uint32_t)((by[x % V_COLS] >> 16) * s[(x << p->sx) + 1]));
        }
        if (row == a->row && j < 3) for (int c = 0; c < f->ups[k]; c++) { const int i = f->up[k][c]; if (VN[i][1] + j < 0) v_mac(o, (const int16_t *)a->up[q][-1 - VN[i][1] - j] + x0 + VN[i][0], w[i], N); }
    }
    if (row == a->row && v_places(f, k) > 1) v_ups_by(a, q, u, base, st);
    if (!r) { for (int j = 0; j < lines; j++) memset(sum + j * st, 0, (size_t)N * 2); return; }
    uint16_t c[V_UNIT + 2][V_UNIT + 2];
    for (int j = 0; j < lines + 2; j++) { const int16_t *restrict e = r->e[k] + (int64_t)v_clamp(ey + j - 1, 0, p->H - 1) * p->st + ex - 1; for (int i = 0; i < N + 2; i++) c[j][i] = (uint16_t)v_cap(e[i]); }
    for (int j = 0; j < lines; j++) {
        uint16_t *restrict o = sum + j * st; const uint16_t *restrict c0 = c[j], *restrict c1 = c[j + 1], *restrict c2 = c[j + 2];
        for (int i = 0; i < N; i++) o[i] = (uint16_t)(c0[i] + 2 * c0[i + 1] + c0[i + 2] + 2 * (c1[i] + 2 * c1[i + 1] + c1[i + 2]) + c2[i] + 2 * c2[i + 1] + c2[i + 2]);
    }
}
#if VK_WIDE
// The same with vectors. They hold 16 samples of a line, or 8 of each of two: of both planes that share a band, or of the upper and the lower half of a unit
#define VW16(a) {a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8), a(9), a(10), a(11), a(12), a(13), a(14), a(15)}
static struct { int16_t of[64][5][32] __attribute__((aligned(64))); } VM;        // for each place between pixels: how much each of the 16 samples gets of 9 weights, two weights together
static void v_wide_tables(void) {
    for (int fy = 0; fy < 8; fy++) for (int fx = 0; fx < 8; fx++) for (int q = 0; q < 10; q++) for (int s = 0; s < 16; s++) {
        const int i = s & 3, j = s >> 2; int v = 0;
        if (!q) v = VF[fy][j] * VF[fx][i];
        else if (q < V_THEN) { const int x = i - VT9[q][0] - 1, y = j - VT9[q][1] - 1; if (x >= 0 && x < 2 && y >= 0 && y < 2) v = 16 * (y ? fy : 8 - fy) * (x ? fx : 8 - fx); }
        VM.of[fy * 8 + fx][q >> 1][2 * s + (q & 1)] = (int16_t)v;
    }
}
static inline __m256i v_sixteen_wide(const int16_t *w, int fx, int fy) {      // as v_sixteen() with 9 weights
    __m512i t = _mm512_set1_epi32(32);
    for (int q = 0; q < 5; q++) { uint32_t two = (uint16_t)w[2 * q]; if (q < 4) two |= (uint32_t)(uint16_t)w[2 * q + 1] << 16; t = _mm512_dpwssd_epi32(t, _mm512_load_si512(VM.of[fy * 8 + fx][q]), _mm512_set1_epi32((int)two)); }
    t = _mm512_srai_epi32(t, 6);
    int all = 0; for (int q = 0; q < V_THEN; q++) all += w[q];
    const int at = 4 * (1 + (fy > 3)) + 1 + (fx > 3);
    t = _mm512_mask_add_epi32(t, (__mmask16)(1u << at), t, _mm512_set1_epi32(16 * all - _mm512_reduce_add_epi32(t)));
    return _mm512_cvtsepi32_epi16(t);
}
static inline __m512i v_caps(const int16_t *e) { return _mm512_min_epu16(_mm512_abs_epi16(_mm512_loadu_si512(e)), _mm512_set1_epi16(VK_ERR)); }
// Which words make two samples side by side, the first one `o` places from where a line was loaded: of 16, or of 8 and 8. Then others: the one at the same place, or one there and one of another line
#define VT_W(i, a, b) (uint16_t)((i) + (a)), (uint16_t)((i) + (b))
#define VT_16(a, b) {VT_W(0, a, b), VT_W(1, a, b), VT_W(2, a, b), VT_W(3, a, b), VT_W(4, a, b), VT_W(5, a, b), VT_W(6, a, b), VT_W(7, a, b), VT_W(8, a, b), VT_W(9, a, b), VT_W(10, a, b), VT_W(11, a, b), VT_W(12, a, b), VT_W(13, a, b), VT_W(14, a, b), VT_W(15, a, b)}
#define VT_88(a, b) {VT_W(0, a, b), VT_W(1, a, b), VT_W(2, a, b), VT_W(3, a, b), VT_W(4, a, b), VT_W(5, a, b), VT_W(6, a, b), VT_W(7, a, b), VT_W(16, a, b), VT_W(17, a, b), VT_W(18, a, b), VT_W(19, a, b), VT_W(20, a, b), VT_W(21, a, b), VT_W(22, a, b), VT_W(23, a, b)}
enum { VT_0, VT_2, VT_4, VT_6, VT_8, VT_10, VT_SIDE, VT_HERE, VT_LINE, VT_ALL };
static const uint16_t V_TURN[2][VT_ALL][32] __attribute__((aligned(64))) = {{VT_88(0, 1), VT_88(2, 3), VT_88(4, 5), VT_88(6, 7), VT_88(8, 9), VT_88(10, 11), VT_88(2, 0), VT_88(1, 32), VT_88(1, 33)}, {VT_16(0, 1), VT_16(2, 3), VT_16(4, 5), VT_16(6, 7), VT_16(8, 9), VT_16(10, 11), VT_16(2, 0), VT_16(1, 32), VT_16(1, 33)}};
static const uint16_t V_ON[32] __attribute__((aligned(64))) = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 31};     // one word on
#define V_TURNS(which) const __m512i which##_ = _mm512_load_si512(V_TURN[one][which]);
#define V_GET(p, q) (one ? _mm512_loadu_si512(p) : _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p))), _mm256_loadu_si256((const __m256i *)(q)), 1))
#define V_TURNED(which, x) _mm512_permutexvar_epi16(which##_, x)
#define V_WS(x, y) (same ? _mm512_set1_epi32(x) : _mm512_mask_set1_epi32(_mm512_set1_epi32(x), 0xFF00, y))
// Lines that a unit takes of another place, one or two of them: where each begins, and from one line to the next
typedef struct { const uint16_t *p, *q; int64_t st; } VLines;
// Those that aren't all in the picture: the first and the last one go on. y: which one the first is
static VLines v_edge_lines(const uint16_t *p, const uint16_t *q, int64_t st, int y, int y2, int n, int high, uint16_t (*to)[32]) {
    for (int j = 0; j < n; j++) memcpy(to[j], p + v_clamp(y + j, 0, high) * st, 64), memcpy(to[n + j], q + v_clamp(y2 + j, 0, high) * st, 64);
    return (VLines){to[0], to[n], 32};
}
// Lines at the same place in another plane of the frame, from line y on, and as many `next` lines below
static inline VLines v_lines_in(const uint16_t *s, int64_t st, int y, int next, int n, int high, uint16_t (*to)[32]) {
    if (y + next + n - 1 > high) return v_edge_lines(s, s, st, y, y + next, n, high, to);
    return (VLines){s + y * st, s + (y + next) * st, st};
}
// What the samples in three lines above a band add to the first lines of a unit
static inline __attribute__((always_inline)) void v_ups_wide(const uint16_t *const *up, const VBy *by, int x0, int32_t *restrict base, int64_t st, const int one) {
    V_TURNS(VT_0) V_TURNS(VT_2) V_TURNS(VT_4) V_TURNS(VT_6) V_TURNS(VT_8) V_TURNS(VT_10)
    #define V_BASE(j) (one ? _mm512_loadu_si512(base + (j) * st) : _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(base + (j) * st))))
    __m512i t0 = V_BASE(0), t1 = V_BASE(1), t2 = V_BASE(2); __m512i l = _mm512_loadu_si512(up[0] + x0 - 6), v = V_TURNED(VT_0, l);
    #define V_BY(t, i, o) t = _mm512_dpwssd_epi32(t, v, _mm512_set1_epi32(by->up[i][o]));
    V_BY(t0, 0, 0) V_BY(t1, 1, 0) v = V_TURNED(VT_2, l); V_BY(t0, 0, 1) V_BY(t1, 1, 1) V_BY(t2, 2, 1) v = V_TURNED(VT_4, l); V_BY(t0, 0, 2) V_BY(t1, 1, 2) V_BY(t2, 2, 2)
    v = V_TURNED(VT_6, l); V_BY(t0, 0, 3) V_BY(t1, 1, 3) V_BY(t2, 2, 3) v = V_TURNED(VT_8, l); V_BY(t0, 0, 4) V_BY(t1, 1, 4) V_BY(t2, 2, 4) v = V_TURNED(VT_10, l); V_BY(t1, 1, 5)
    l = _mm512_loadu_si512(up[1] + x0 - 6);
    v = V_TURNED(VT_0, l); V_BY(t0, 1, 0) v = V_TURNED(VT_2, l); V_BY(t0, 1, 1) V_BY(t1, 2, 1) v = V_TURNED(VT_4, l); V_BY(t0, 1, 2) V_BY(t1, 2, 2)
    v = V_TURNED(VT_6, l); V_BY(t0, 1, 3) V_BY(t1, 2, 3) v = V_TURNED(VT_8, l); V_BY(t0, 1, 4) V_BY(t1, 2, 4) v = V_TURNED(VT_10, l); V_BY(t0, 1, 5)
    l = _mm512_loadu_si512(up[2] + x0 - 6);
    v = V_TURNED(VT_2, l); V_BY(t0, 2, 1) v = V_TURNED(VT_4, l); V_BY(t0, 2, 2) v = V_TURNED(VT_6, l); V_BY(t0, 2, 3) v = V_TURNED(VT_8, l); V_BY(t0, 2, 4)
    if (one) _mm512_storeu_si512(base, t0), _mm512_storeu_si512(base + st, t1), _mm512_storeu_si512(base + 2 * st, t2);
    else _mm256_storeu_si256((__m256i *)base, _mm512_castsi512_si256(t0)), _mm256_storeu_si256((__m256i *)(base + st), _mm512_castsi512_si256(t1)), _mm256_storeu_si256((__m256i *)(base + 2 * st), _mm512_castsi512_si256(t2));
}
// The same with weights that go by places
static inline __attribute__((always_inline)) void v_ups_places(const VBandOf *a, int q, int set, int x0, int32_t *restrict base, int64_t st, const int one) {
    const VFrame *const f = a->f; const int k = a->k + q, nx = f->nx[k], ny = f->ny[k]; const uint32_t (*const w)[V_PLACES] = (const uint32_t (*)[V_PLACES])f->place[k]->pair[set]; V_TURNS(VT_0)
    const __m512i x = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(VT.mod[nx] + x0 % nx)));
    for (int j = 0; j < 3; j++) {
        __m512i t = V_BASE(j); const __m512i at = _mm512_add_epi32(x, _mm512_set1_epi32((a->y0 + j) % ny * nx)); const int n = f->uppers[k][j];
        for (int c = 0; c < n; c++) { const int8_t *const i = f->upper[k][c]; t = _mm512_dpwssd_epi32(t, V_TURNED(VT_0, _mm512_loadu_si512(a->up[q][i[1] - 1 - j] + x0 + i[2])), _mm512_permutexvar_epi32(at, _mm512_load_si512(w[i[0]]))); }
        if (one) _mm512_storeu_si512(base + j * st, t); else _mm256_storeu_si256((__m256i *)(base + j * st), _mm512_castsi512_si256(t));
    }
}
// A unit reads 37 lines of the frame before, and too many streams are too much for the processor to see them. So they are fetched so many samples ahead, and what will be written is fetched to be written.
// Of the cycles that a film with 4K takes that is 14%, and with fewer samples it makes no difference
enum { V_AHEAD = 128 };
#define V_SOON(p) _mm_prefetch((const char *)((p) + V_AHEAD), _MM_HINT_T0);
#define V_LATER(p) _mm_prefetch((const char *)((p) + (y0 + j) * ps + x0), _MM_HINT_ET0);
// n: lines, a multiple of 4. two: 8 samples of a line of both planes, else of the upper and the lower half, or with `one` 16. to, too, sums, sums2: where the two go, `st` from line to line; summed: whether the sums do
static inline __attribute__((always_inline)) void v_unit_lines(VBandOf *a, int q, int row, int u, int32_t *restrict to, int32_t *restrict too, uint16_t *restrict sums, uint16_t *restrict sums2, int64_t st, const int n, const int two, const int one, const int summed) {
    const int same = !two;                               // both have the same weights
    const VShape *const h = a->h; const int k = a->k + q; const VPlane *const p = &h->p[k]; VFrame *const f = a->f; const VFrame *const r = a->r;
    const int N = one ? 16 : 8, y0 = row * a->uh, x0 = u * N, b = row * h->uw + u, high = p->H - 1, next = two ? 0 : n; const int64_t ps = p->st;       // next: how many lines the second is below the first
    const VMv m = f->mv[b]; const VBy *const w = &f->by[k][f->set[k][b]], *const w2 = two ? &f->by[k + 1][f->set[k + 1][b]] : w; const uint64_t use = f->use[k] | (two ? f->use[k + 1] : 0);
    __m512i t[V_UNIT]; uint16_t below[2 * V_UNIT][32];
    V_TURNS(VT_0) V_TURNS(VT_2)
    // the first plane's error at the same place
    const int across = use >> VI_ACROSS & 1; VLines c = {0};
    if (across && (p->sx | p->sy)) c.p = v_guide(a, 2, x0, y0), c.st = VG_ST, c.q = c.p + next * c.st;
    else if (across) c = v_lines_in((const uint16_t *)f->e[0] + x0, ps, y0, next, n, high, below);
    if (r) {
        // samples of the frame before, 4 x 4 of them for each
        const int x8 = x0 * 8 + (m.x * 2 >> p->sx), y8 = y0 * 8 + (m.y * 2 >> p->sy), sx = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - N - 2) - 1, sy = (y8 >> 3) - 1, ex = v_there_x(p, x0, m, N) - 1, ey = v_there_y(p, y0, m) - 1;
        const int16_t *const wt = f->w[k][f->set[k][b]] + VI_THEN, *const wt2 = two ? f->w[k + 1][f->set[k + 1][b]] + VI_THEN : wt; uint16_t edge[2 * (V_UNIT + 3)][32];
        const uint16_t *const s = r->s[k] + sx, *const s2 = two ? r->s[k + 1] + sx : s, *const e = (const uint16_t *)r->e[k] + ex, *const e2 = two ? (const uint16_t *)r->e[k + 1] + ex : e;
        VLines l = {s + sy * ps, s2 + (sy + next) * ps, ps}; if (sy < 0 || sy + next + n + 2 > high) l = v_edge_lines(s, s2, ps, sy, sy + next, n + 3, high, edge);
        int32_t of[2][8] __attribute__((aligned(32))); _mm256_store_si256((__m256i *)of[0], v_sixteen_wide(wt, x8 & 7, y8 & 7)); if (!same) _mm256_store_si256((__m256i *)of[1], v_sixteen_wide(wt2, x8 & 7, y8 & 7));
        const __m512i eight = _mm512_set1_epi32(8), o0 = V_WS(of[0][0], of[1][0]), o1 = V_WS(of[0][1], of[1][1]), o2 = V_WS(of[0][2], of[1][2]), o3 = V_WS(of[0][3], of[1][3]), o4 = V_WS(of[0][4], of[1][4]), o5 = V_WS(of[0][5], of[1][5]), o6 = V_WS(of[0][6], of[1][6]), o7 = V_WS(of[0][7], of[1][7]);
        #define V_LINE(i, j) { V_SOON(l.p + (j) * l.st) if (two) V_SOON(l.q + (j) * l.st) const __m512i v = V_GET(l.p + (j) * l.st, l.q + (j) * l.st); a##i = V_TURNED(VT_0, v); b##i = V_TURNED(VT_2, v); }
        #define V_DP(x, y, z) _mm512_dpwssd_epi32(x, y, z)
        #define V_TAPS(i, j, z, y) V_DP(V_DP(V_DP(V_DP(V_DP(V_DP(V_DP(V_DP(eight, a##i, o0), b##i, o1), a##j, o2), b##j, o3), a##z, o4), b##z, o5), a##y, o6), b##y, o7)
        __m512i a0, a1, a2, a3, b0, b1, b2, b3; V_LINE(0, 0) V_LINE(1, 1) V_LINE(2, 2)
        for (int j = 0; j < n; j += 4) { V_LINE(3, j + 3) t[j] = V_TAPS(0, 1, 2, 3); V_LINE(0, j + 4) t[j + 1] = V_TAPS(1, 2, 3, 0); V_LINE(1, j + 5) t[j + 2] = V_TAPS(2, 3, 0, 1); V_LINE(2, j + 6) t[j + 3] = V_TAPS(3, 0, 1, 2); }
        // its errors, and sums of how large they are
        l = (VLines){e + ey * ps, e2 + (ey + next) * ps, ps}; if (ey < 0 || ey + next + n + 1 > high) l = v_edge_lines(e, e2, ps, ey, ey + next, n + 2, high, edge);
        V_TURNS(VT_SIDE) V_TURNS(VT_HERE) V_TURNS(VT_LINE) const __m512i on = _mm512_load_si512(V_ON), most = _mm512_set1_epi16(VK_ERR), w_here = V_WS(w->here, w2->here), w_side = V_WS(w->side, w2->side), w_line = V_WS(w->line, w2->line), none = _mm512_setzero_si512();
        #define V_BLUR(to, x) { const __m512i v_ = _mm512_min_epu16(_mm512_abs_epi16(x), most), d_ = _mm512_add_epi16(v_, _mm512_permutexvar_epi16(on, v_)); to = _mm512_add_epi16(d_, _mm512_permutexvar_epi16(on, d_)); }
        __m512i up = V_GET(l.p, l.q), at = V_GET(l.p + l.st, l.q + l.st), h0, h1; V_BLUR(h0, up) V_BLUR(h1, at) h0 = _mm512_add_epi16(h0, h1);
        #define V_ERRORS(C) for (int j = 0; j < n; j++) { \
            V_SOON(l.p + (j + 2) * l.st) if (two) V_SOON(l.q + (j + 2) * l.st) \
            const __m512i down = V_GET(l.p + (j + 2) * l.st, l.q + (j + 2) * l.st), v = V_DP(V_DP(V_DP(t[j], _mm512_permutex2var_epi16(at, VT_HERE_, C), w_here), V_TURNED(VT_SIDE, at), w_side), _mm512_permutex2var_epi16(down, VT_LINE_, up), w_line); __m512i h2, sum; \
            t[j] = _mm512_srai_epi32(v, 4); V_BLUR(h2, down) h1 = _mm512_add_epi16(h1, h2); sum = _mm512_add_epi16(h0, h1); h0 = h1; h1 = h2; up = at; at = down; \
            if (!summed) ; else if (one) _mm256_storeu_si256((__m256i *)(sums + j * st), _mm512_castsi512_si256(sum)); else _mm_storeu_si128((__m128i *)(sums + j * st), _mm512_castsi512_si128(sum)), _mm_storeu_si128((__m128i *)(sums2 + j * st), _mm512_extracti32x4_epi32(sum, 2)); }
        if (across) V_ERRORS(V_GET(c.p + j * c.st, c.q + j * c.st)) else V_ERRORS(none)
    } else {
        const __m512i eight = _mm512_set1_epi32(8), w_here = V_WS(w->here, w2->here), none = _mm512_setzero_si512(); V_TURNS(VT_HERE)
        for (int j = 0; j < n; j++) {
            t[j] = across ? _mm512_srai_epi32(V_DP(eight, _mm512_permutex2var_epi16(none, VT_HERE_, V_GET(c.p + j * c.st, c.q + j * c.st)), w_here), 4) : none;
            if (summed) memset(sums + j * st, 0, (size_t)N * 2); if (summed && !one) memset(sums2 + j * st, 0, (size_t)N * 2);
        }
    }
    if (!a->two && use >> VI_ACROSS & 2) {               // that of the second plane
        const __m512i by = V_WS(w->second, w2->second), round = _mm512_set1_epi32(1 << h->ff >> 1); const __m128i down = _mm_cvtsi32_si128(h->ff); const VLines l = v_lines_in((const uint16_t *)f->e[1] + x0, ps, y0, next, n, high, below);
        for (int j = 0; j < n; j++) t[j] = _mm512_add_epi32(t[j], _mm512_sra_epi32(V_DP(round, V_TURNED(VT_0, V_GET(l.p + j * l.st, l.q + j * l.st)), by), down));
    }
    for (int z = 0; z < f->rounds[k]; z++) {             // what is around in the planes before, by places. They have 16 samples in each line of a unit, whose halves are `next` lines apart if this one has 8
        const int32_t (*const by)[2][V_TWOS][V_COLS] = (const int32_t (*)[2][V_TWOS][V_COLS])f->round[k]->two[f->set[k][b]]; __m512i v[(V_UNIT + 4) * 3]; V_TURNS(VT_4)
        const int ny = f->ny[k], half = one ? 0 : next; const uint16_t *line[V_UNIT + 4]; for (int j = 0; j < n + half + 4; j++) line[j] = v_line(a, z, y0 + j - 2) + (one ? x0 : 2 * x0);
        #define V_THEM(j, i) V_GET(line[j] + (i), line[(j) + half] + (i))
        for (int j = 0; j < n + 4; j++) {
            __m512i *const to = v + 3 * j;
            if (one) { const __m512i l = V_THEM(j, -2); to[0] = V_TURNED(VT_0, l); to[1] = V_TURNED(VT_2, l); to[2] = V_TURNED(VT_4, l); } else to[0] = V_THEM(j, -2), to[1] = V_THEM(j, 0), to[2] = V_THEM(j, 2);
        }
        #define V_LOAD8(p) _mm256_load_si256((const __m256i *)(p))
        #define V_ROUNDS(BY) for (int j = 0; j < n; j++) { \
            const int32_t (*const y)[V_COLS] = by[(y0 + j) % ny][z], (*const y2)[V_COLS] = by[(y0 + j + half) % ny][z]; (void)y2; __m512i o = t[j]; \
            _Pragma("GCC unroll 15") for (int i = 0; i < 15; i++) o = V_DP(o, v[3 * j + i], BY(i)); \
            t[j] = one ? o : V_DP(o, V_THEM(j + 2, -4), BY(15)); }
        #define V_ALIKE(i) _mm512_broadcast_i64x4(V_LOAD8(y[i]))
        #define V_UNLIKE(i) _mm512_inserti64x4(_mm512_castsi256_si512(V_LOAD8(y[i])), V_LOAD8(y2[i]), 1)
        if (half % ny) V_ROUNDS(V_UNLIKE) else V_ROUNDS(V_ALIKE)      // with three lines in a period both halves don't begin at the same one
    }
    for (int z = 0; z < 2; z++) if (!f->rounds[k] && (z ? use >> VI_AGAIN : use >> VI_BESIDE & ((1 << V_BESIDE) - 1))) {        // lines beside, from two above to one below
        const uint16_t *const g = v_guide(a, z, x0, y0) - 2, *const g2 = g + next * VG_ST; const int32_t *const y = z ? w->again : w->beside, *const y2 = z ? w2->again : w2->beside;
        const __m512i g0 = V_WS(y[0], y2[0]), g1 = V_WS(y[1], y2[1]), g3 = V_WS(y[2], y2[2]), g4 = V_WS(y[3], y2[3]), g5 = V_WS(y[4], y2[4]), g6 = V_WS(y[5], y2[5]);
        #define V_BESIDES(j, i0, i1, i2, i3) { a##i3 = V_GET(g + ((j) + 1) * VG_ST, g2 + ((j) + 1) * VG_ST); b##i3 = V_TURNED(VT_2, a##i3); a##i3 = V_TURNED(VT_0, a##i3); t[j] = V_DP(V_DP(V_DP(V_DP(V_DP(V_DP(t[j], a##i2, g0), b##i2, g1), a##i1, g3), b##i1, g4), b##i0, g5), b##i3, g6); }
        #define V_FIRST(i, j) { const __m512i v = V_GET(g + (j) * VG_ST, g2 + (j) * VG_ST); a##i = V_TURNED(VT_0, v); b##i = V_TURNED(VT_2, v); }
        __m512i a0, a1, a2, a3, b0, b1, b2, b3; V_FIRST(0, -2) V_FIRST(1, -1) V_FIRST(2, 0) (void)a0;
        for (int j = 0; j < n; j += 4) { V_BESIDES(j, 0, 1, 2, 3) V_BESIDES(j + 1, 1, 2, 3, 0) V_BESIDES(j + 2, 2, 3, 0, 1) V_BESIDES(j + 3, 3, 0, 1, 2) }
    }
    if (summed) for (int j = 0; j < (two || one ? n : 2 * n); j++) { V_LATER(f->s[k]) V_LATER(f->e[k]) if (two) { V_LATER(f->s[k + 1]) V_LATER(f->e[k + 1]) } }
    for (int j = 0; j < n; j++) { if (one) _mm512_storeu_si512(to + j * st, t[j]); else _mm256_storeu_si256((__m256i *)(to + j * st), _mm512_castsi512_si256(t[j])), _mm256_storeu_si256((__m256i *)(too + j * st), _mm512_extracti64x4_epi64(t[j], 1)); }
    if (row == a->row) for (int z = 0; z <= two; z++) { if (v_places(f, k + z) > 1) v_ups_places(a, q + z, f->set[k + z][b], x0, z ? too : to, st, one); else v_ups_wide(a->up[q + z], z ? w2 : w, x0, z ? too : to, st, one); }
}
// Lines of a unit by fours, so that no line is written that no unit has. Those of another unit below the picture don't matter
#ifdef V_CHECK                                           // both ways have to say the same
static __attribute__((noinline)) void v_unit_check(VBandOf *a, int q, int row, int u, const int32_t *base, const uint16_t *sum, int64_t st) {
    int32_t o[V_UNIT * V_UNIT]; uint16_t s[V_UNIT * V_UNIT]; const int N = a->N, left = a->H - row * a->uh, lines = left < a->uh ? left : a->uh;
    if (N == 16) v_unit_(a, q, row, u, o, s, N, 16); else v_unit_(a, q, row, u, o, s, N, 8);
    for (int j = 0; j < lines; j++) must(!memcmp(o + j * N, base + j * st, (size_t)N * 4) && !memcmp(s + j * N, sum + j * st, (size_t)N * 2));
}
#else
#define v_unit_check(...) (void)0
#endif
static void v_unit(VBandOf *a, int q, int row, int u, int32_t *base, uint16_t *sum, int64_t st) {
    const int left = a->H - row * a->uh, lines = left < a->uh ? left : a->uh;
    if (lines <= 0) return;
    if (a->N == 16) v_unit_lines(a, q, row, u, base, NULL, sum, NULL, st, (lines + 3) & ~3, 0, 1, 1);
    else { const int n = ((lines + 1) / 2 + 3) & ~3; v_unit_lines(a, q, row, u, base, base + n * st, sum, sum + n * st, st, n, 0, 0, 1); }
    v_unit_check(a, q, row, u, base, sum, st);
}
// Both planes that share a band at once, if they have units of 8 samples. The second one is 16 lines farther on, see v_band_wave()
#define V_BOTH_AT_ONCE(a) ((a)->planes == 2 && (a)->N == 8)
static void v_unit_both(VBandOf *a, int row, int u, int32_t *base, uint16_t *sum, int64_t st) {
    const int left = a->H - row * a->uh, lines = left < a->uh ? left : a->uh;
    if (lines <= 0) return;
    v_unit_lines(a, 0, row, u, base, base + 16 * st, sum, sum + 16 * st, st, (lines + 3) & ~3, 1, 0, 1);
    v_unit_check(a, 0, row, u, base, sum, st); v_unit_check(a, 1, row, u, base + 16 * st, sum + 16 * st, st);
}
#elif VK_TWICE
static void v_wide_tables(void) {}
static inline __m256i v_caps(const int16_t *e) { return _mm256_min_epu16(_mm256_abs_epi16(V2_LOAD(e)), _mm256_set1_epi16(VK_ERR)); }
// Of 16 samples, the first vector has 0 to 3 and 8 to 11, the second one the others, until they are stored. Of 8 there is only one
static inline __attribute__((always_inline)) void v_unit_twice_(VBandOf *a, int q, int row, int u, int32_t *restrict base, uint16_t *restrict sum, int64_t st, const int N) {
    const VShape *const h = a->h; const int k = a->k + q; const VPlane *const p = &h->p[k]; const VFrame *const f = a->f, *const r = a->r;
    const int uh = a->uh, y0 = row * uh, x0 = u * N, b = row * h->uw + u, ff = h->ff, lines = uh < p->H - y0 ? uh : p->H - y0, high = p->H - 1, fine = 4 - ff; const int64_t ps = p->st;
    const VInputs n = v_inputs(f, k); const int16_t *const w = f->w[k][f->set[k][b]], *const wt = w + VI_THEN, *const we = w + VI_BEFORE, *const wa = w + VI_ACROSS; const VMv m = f->mv[b]; const __m256i zero = _mm256_setzero_si256();
    __m256i rows[V_UNIT + 3][4], of[4][2], wb = zero, wc = zero, wd[2] = {zero, zero};      // samples of the frame before, two and two; their weights; those of the errors before and across; that of the second plane's error
    const int16_t *eb[V_UNIT + 2];
    #define V_SMALL(p) _mm_loadu_si128((const __m128i *)(p))
    #define V_TWO(x, y) _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(x, y)), _mm_unpackhi_epi16(x, y), 1)
    if (r) {
        const int x8 = x0 * 8 + (m.x * 2 >> p->sx), y8 = y0 * 8 + (m.y * 2 >> p->sy), sx = v_clamp(x8 >> 3, 1 - V_PAD, p->W + V_PAD - N - 2) - 1, sy = (y8 >> 3) - 1, ex = v_there_x(p, x0, m, N), ey = v_there_y(p, y0, m);
        int16_t o[16]; v_sixteen(wt, V_THEN, x8 & 7, y8 & 7, o);
        for (int j = 0; j < 4; j++) for (int i = 0; i < 2; i++) { int32_t two; memcpy(&two, o + 4 * j + 2 * i, 4); of[j][i] = _mm256_set1_epi32(two); }
        const uint16_t *const s = r->s[k] + sx;
        for (int j = 0; j < lines + 3; j++) {
            const uint16_t *const l = s + (int64_t)v_clamp(sy + j, 0, high) * ps;
            if (N == 16) { const __m256i v0 = V2_LOAD(l), v1 = V2_LOAD(l + 1), v2 = V2_LOAD(l + 2), v3 = V2_LOAD(l + 3); rows[j][0] = _mm256_unpacklo_epi16(v0, v1); rows[j][1] = _mm256_unpacklo_epi16(v2, v3); rows[j][2] = _mm256_unpackhi_epi16(v0, v1); rows[j][3] = _mm256_unpackhi_epi16(v2, v3); }
            else { const __m128i v0 = V_SMALL(l), v1 = V_SMALL(l + 1), v2 = V_SMALL(l + 2), v3 = V_SMALL(l + 3); rows[j][0] = V_TWO(v0, v1); rows[j][1] = V_TWO(v2, v3); }
        }
        for (int j = 0; j < lines + 2; j++) eb[j] = r->e[k] + (int64_t)v_clamp(ey + j - 1, 0, high) * ps + ex;
        wb = _mm256_set1_epi32((uint16_t)v_short(we[0] * (1 << fine)));
        for (int i = 0; i < 2; i++) wd[i] = _mm256_set1_epi32((int)((uint32_t)(uint16_t)v_short(we[2 * i + 1] * (1 << fine)) | (uint32_t)(uint16_t)v_short(we[2 * i + 2] * (1 << fine)) << 16));       // those of the errors around
    }
    const int places = row == a->row && v_places(f, k) > 1, up = row == a->row && !places ? 3 : 0;
    if (n.across & 1) wb = _mm256_or_si256(wb, _mm256_set1_epi32((int)((uint32_t)(uint16_t)v_short(wa[0] * (1 << fine)) << 16)));
    if (n.across & 2) wc = _mm256_set1_epi32((uint16_t)wa[1]);
    const VPlane *const z = &h->p[0]; const int16_t *const first = f->e[0] + ((int64_t)y0 << p->sy) * z->st + ((int64_t)x0 << p->sx); const __m128i down = _mm_cvtsi32_si128(ff); const __m256i round = _mm256_set1_epi32(1 << ff >> 1);
    // lines beside the unit, two places at a time: each with the one after it in its line, or with the one below that
    static const int AT[5][2] = {{-2, -1}, {0, 1}, {-VG_ST - 1, -VG_ST}, {-VG_ST + 1, VG_ST}, {-2 * VG_ST, -2 * VG_ST}}; static const int8_t OF[5][2] = {{6, 0}, {8, 2}, {5, 1}, {4, 3}, {7, -1}};
    const int rounds = f->rounds[k]; const uint16_t *g[2]; __m256i wg[2][5]; const int has[2] = {rounds ? 0 : n.beside, rounds ? 0 : n.again};
    for (int q0 = 0; q0 < 2; q0++) if (has[q0]) {
        int16_t o[V_BESIDE + 1]; g[q0] = v_guide(a, q0, x0, y0); v_guide_weights(w + (q0 ? VI_AGAIN : VI_BESIDE), has[q0], o);
        for (int i = 0; i < 5; i++) wg[q0][i] = _mm256_set1_epi32((int)((uint32_t)(uint16_t)o[OF[i][0]] | (uint32_t)(uint16_t)(OF[i][1] < 0 ? 0 : o[OF[i][1]]) << 16));
    }
    for (int j = 0; j < lines; j++) {
        __m256i t = _mm256_set1_epi32(8), t1 = t;
        #define V_ADD(t, x, w) t = VK_DOT(t, x, w);
        if (r) {
            V_ADD(t, rows[j][0], of[0][0]) V_ADD(t, rows[j][1], of[0][1]) V_ADD(t, rows[j + 1][0], of[1][0]) V_ADD(t, rows[j + 1][1], of[1][1]) V_ADD(t, rows[j + 2][0], of[2][0]) V_ADD(t, rows[j + 2][1], of[2][1]) V_ADD(t, rows[j + 3][0], of[3][0]) V_ADD(t, rows[j + 3][1], of[3][1])
            if (N == 16) { V_ADD(t1, rows[j][2], of[0][0]) V_ADD(t1, rows[j][3], of[0][1]) V_ADD(t1, rows[j + 1][2], of[1][0]) V_ADD(t1, rows[j + 1][3], of[1][1]) V_ADD(t1, rows[j + 2][2], of[2][0]) V_ADD(t1, rows[j + 2][3], of[2][1]) V_ADD(t1, rows[j + 3][2], of[3][0]) V_ADD(t1, rows[j + 3][3], of[3][1]) }
        }
        if (r || (n.across & 1)) {
            const int16_t *const e0 = first + ((int64_t)j << p->sy) * z->st, *const e1 = (n.across & 1) && p->sy && ((y0 + j) << 1) + 1 < z->H ? e0 + z->st : e0;
            if (N == 16) {
                const __m256i v = r ? V2_LOAD(eb[j + 1]) : zero; __m256i c = zero;
                if ((n.across & 1) && !p->sx) { c = V2_LOAD(e0); if (e1 != e0) { const __m256i sign = _mm256_set1_epi16((short)-32768); c = _mm256_xor_si256(_mm256_avg_epu16(_mm256_xor_si256(c, sign), _mm256_xor_si256(V2_LOAD(e1), sign)), sign); } }
                else if (n.across & 1) { int16_t o[16]; for (int i = 0; i < 16; i++) o[i] = (int16_t)((e0[2 * i] + e0[2 * i + 1] + e1[2 * i] + e1[2 * i + 1] + 2) >> 2); c = V2_LOAD(o); }
                V_ADD(t, _mm256_unpacklo_epi16(v, c), wb) V_ADD(t1, _mm256_unpackhi_epi16(v, c), wb)
            } else {
                __m256i v = r ? _mm256_cvtepu16_epi32(V_SMALL(eb[j + 1])) : zero;
                if (n.across & 1) {
                    __m256i c;
                    if (p->sx) { const __m256i ones = _mm256_set1_epi16(1); c = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(V2_LOAD(e0), ones), _mm256_madd_epi16(V2_LOAD(e1), ones)), _mm256_set1_epi32(2)), 2); }
                    else c = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(_mm256_cvtepi16_epi32(V_SMALL(e0)), _mm256_cvtepi16_epi32(V_SMALL(e1))), _mm256_set1_epi32(1)), 1);
                    v = _mm256_or_si256(v, _mm256_slli_epi32(c, 16));
                }
                V_ADD(t, v, wb)
            }
        }
        if (n.around) for (int i = 0; i < 2; i++) {
            const int16_t *const x = i ? eb[j + 2] : eb[j + 1] + 1, *const y = i ? eb[j] : eb[j + 1] - 1;
            if (N == 16) { const __m256i x0_ = V2_LOAD(x), y0_ = V2_LOAD(y); V_ADD(t, _mm256_unpacklo_epi16(x0_, y0_), wd[i]) V_ADD(t1, _mm256_unpackhi_epi16(x0_, y0_), wd[i]) }
            else { const __m128i x0_ = V_SMALL(x), y0_ = V_SMALL(y); V_ADD(t, V_TWO(x0_, y0_), wd[i]) }
        }
        t = _mm256_srai_epi32(t, 4); if (N == 16) t1 = _mm256_srai_epi32(t1, 4);
        if (n.across & 2 && !a->two) {
            const int16_t *const v = f->e[1] + (int64_t)(y0 + j) * ps + x0;
            if (N == 16) { const __m256i e = V2_LOAD(v); t = _mm256_add_epi32(t, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpacklo_epi16(e, zero), wc)), down)); t1 = _mm256_add_epi32(t1, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_unpackhi_epi16(e, zero), wc)), down)); }
            else t = _mm256_add_epi32(t, _mm256_sra_epi32(_mm256_add_epi32(round, _mm256_madd_epi16(_mm256_cvtepu16_epi32(V_SMALL(v)), wc)), down));
        }
        for (int q0 = 0; q0 < 2; q0++) if (has[q0]) {
            const uint16_t *const l = g[q0] + j * VG_ST; const int pairs = has[q0] > 7 ? 5 : 4;
            #pragma GCC unroll 5
            for (int i = 0; i < pairs; i++) {
                if (N == 16) { const __m256i x = V2_LOAD(l + AT[i][0]), y = V2_LOAD(l + AT[i][1]); V_ADD(t, _mm256_unpacklo_epi16(x, y), wg[q0][i]) V_ADD(t1, _mm256_unpackhi_epi16(x, y), wg[q0][i]) }
                else { const __m128i x = V_SMALL(l + AT[i][0]), y = V_SMALL(l + AT[i][1]); V_ADD(t, V_TWO(x, y), wg[q0][i]) }
            }
        }
        for (int z0 = 0; z0 < rounds; z0++) {            // what is around in the planes before, by places. They have 16 samples in each line of a unit
            const int32_t (*const by)[V_COLS] = (const int32_t (*)[V_COLS])f->round[k]->two[f->set[k][b]][(y0 + j) % f->ny[k]][z0]; const uint16_t *l[5]; for (int i = 0; i < 5; i++) l[i] = v_line(a, z0, y0 + j + i - 2) + (N == 16 ? x0 : 2 * x0);
            #pragma GCC unroll 15
            for (int i = 0; i < 15; i++) {
                #define V_TWICE4(p) _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(p)))
                const uint16_t *const s = l[i / 3] + v_two_x(i);
                if (N == 16) { const __m256i s0 = V2_LOAD(s), s1 = V2_LOAD(s + 1); V_ADD(t, _mm256_unpacklo_epi16(s0, s1), V_TWICE4(by[i])) V_ADD(t1, _mm256_unpackhi_epi16(s0, s1), V_TWICE4(by[i] + 4)) }
                else V_ADD(t, V2_LOAD(s), _mm256_load_si256((const __m256i *)by[i]))
            }
            if (N == 8) V_ADD(t, V2_LOAD(l[2] - 4), _mm256_load_si256((const __m256i *)by[15]))
        }
        if (j < up) for (int c = 0; c < f->ups[k]; c++) {
            const int i = f->up[k][c]; if (VN[i][1] + j >= 0) continue;
            const uint16_t *const v = a->up[q][-1 - VN[i][1] - j] + x0 + VN[i][0]; const __m256i by = _mm256_set1_epi32((uint16_t)w[i]);
            if (N == 16) { const __m256i x = V2_LOAD(v); V_ADD(t, _mm256_unpacklo_epi16(x, zero), by) V_ADD(t1, _mm256_unpackhi_epi16(x, zero), by) } else V_ADD(t, _mm256_cvtepu16_epi32(V_SMALL(v)), by)
        }
        if (N == 16) { V2_STORE(base + j * st, _mm256_permute2x128_si256(t, t1, 0x20)); V2_STORE(base + j * st + 8, _mm256_permute2x128_si256(t, t1, 0x31)); } else V2_STORE(base + j * st, t);
    }
    if (places) {                                        // the lines above, with weights that go by places
        const int nx = f->nx[k], ny = f->ny[k]; const uint32_t (*const v)[V_PLACES] = (const uint32_t (*)[V_PLACES])f->place[k]->pair[f->set[k][b]]; const uint16_t *const mod = VT.mod[nx] + x0 % nx;
        const __m256i x = _mm256_cvtepu16_epi32(V_SMALL(mod)), y = _mm256_cvtepu16_epi32(V_SMALL(mod + 8)), at0 = N == 16 ? _mm256_permute2x128_si256(x, y, 0x20) : x, at1 = _mm256_permute2x128_si256(x, y, 0x31);
        for (int j = 0; j < 3 && j < lines; j++) {
            int32_t *const o = base + j * st; const int line = (a->y0 + j) % ny * nx, n_ = f->uppers[k][j]; __m256i t = V2_LOAD(o), t1 = zero;
            if (N == 16) { const __m256i o1 = V2_LOAD(o + 8); t1 = _mm256_permute2x128_si256(t, o1, 0x31); t = _mm256_permute2x128_si256(t, o1, 0x20); }
            for (int c = 0; c < n_; c++) {
                const int8_t *const i = f->upper[k][c]; const uint16_t *const l = a->up[q][i[1] - 1 - j] + x0 + i[2]; const __m256i by = V2_LOAD(v[i[0]] + line);
                if (N == 16) { const __m256i s0 = V2_LOAD(l), s1 = V2_LOAD(l + 1); V_ADD(t, _mm256_unpacklo_epi16(s0, s1), _mm256_permutevar8x32_epi32(by, at0)) V_ADD(t1, _mm256_unpackhi_epi16(s0, s1), _mm256_permutevar8x32_epi32(by, at1)) }
                else V_ADD(t, V_TWO(V_SMALL(l), V_SMALL(l + 1)), _mm256_permutevar8x32_epi32(by, at0))
            }
            if (N == 16) { V2_STORE(o, _mm256_permute2x128_si256(t, t1, 0x20)); V2_STORE(o + 8, _mm256_permute2x128_si256(t, t1, 0x31)); } else V2_STORE(o, t);
        }
    }
    if (!r) { for (int j = 0; j < lines; j++) memset(sum + j * st, 0, (size_t)N * 2); return; }
    __m256i c0 = zero, c1 = zero;
    for (int j = 0; j < lines + 2; j++) {
        const __m256i m0 = v_caps(eb[j]), c2 = _mm256_add_epi16(_mm256_add_epi16(v_caps(eb[j] - 1), v_caps(eb[j] + 1)), _mm256_add_epi16(m0, m0));
        if (j > 1) {
            const __m256i s = _mm256_add_epi16(_mm256_add_epi16(c0, c2), _mm256_add_epi16(c1, c1));
            if (N == 16) V2_STORE(sum + (j - 2) * st, s); else _mm_storeu_si128((__m128i *)(sum + (j - 2) * st), _mm256_castsi256_si128(s));
        }
        c0 = c1; c1 = c2;
    }
}
static void v_unit(VBandOf *a, int q, int row, int u, int32_t *base, uint16_t *sum, int64_t st) { if (a->N == 16) v_unit_twice_(a, q, row, u, base, sum, st, 16); else v_unit_twice_(a, q, row, u, base, sum, st, 8); }
#else
static void v_wide_tables(void) {}
static void v_unit(VBandOf *a, int q, int row, int u, int32_t *base, uint16_t *sum, int64_t st) { if (a->N == 16) v_unit_(a, q, row, u, base, sum, st, 16); else v_unit_(a, q, row, u, base, sum, st, 8); }
#endif
#ifndef V_BOTH_AT_ONCE
#define V_BOTH_AT_ONCE(a) 0
static inline void v_unit_both(VBandOf *a, int row, int u, int32_t *base, uint16_t *sum, int64_t st) { (void)a; (void)row; (void)u; (void)base; (void)sum; (void)st; }
#endif
// A unit that is as in the frame before
static void v_same(VBandOf *a, int q, int row, int u, int32_t *base, uint16_t *sum, int64_t st) {
    const int k = a->k + q, N = a->N, uh = a->uh, y0 = row * uh, x0 = u * N; const VPlane *const p = &a->h->p[k]; const VMv m = a->f->mv[row * a->h->uw + u];
    const int x = v_clamp(x0 + (m.x >> p->sx >> 2), -V_PAD, p->W + V_PAD - N), dy = m.y >> p->sy >> 2, n = x0 + N < p->W ? N : p->W - x0;
    for (int j = 0; j < uh && y0 + j < p->H; j++) {
        const uint16_t *restrict s = a->r->s[k] + (int64_t)v_clamp(y0 + j + dy, 0, p->H - 1) * p->st + x;
        memcpy(a->f->s[k] + (int64_t)(y0 + j) * p->st + x0, s, (size_t)n * 2); memset(a->f->e[k] + (int64_t)(y0 + j) * p->st + x0, 0, (size_t)n * 2);
        int32_t *restrict o = base + j * st; for (int i = 0; i < N; i++) o[i] = s[i] << 8;
        memset(sum + j * st, 0, (size_t)N * 2);
    }
}
// Beyond both ends of a line, its first and last values go on
static inline void v_ends(uint16_t *s, int W, int left, int right) { for (int i = 1; i <= left; i++) s[-i] = s[0]; for (int i = W; i < W + right; i++) s[i] = s[W - 1]; }
static void v_line_ends(const VShape *h, VFrame *f, int k, int y, int samples) {
    const VPlane *const p = &h->p[k];
    if (samples) v_ends(f->s[k] + (int64_t)y * p->st, p->W, V_PAD, p->st - V_PAD - p->W);
    v_ends((uint16_t *)f->e[k] + (int64_t)y * p->st, p->W, V_PAD, p->st - V_PAD - p->W);
}

// ---------------------------------------------------------------- a band of 32 lines at once
static inline int v_lag_of(const VBandOf *a, int l) { return a->two ? 4 * (l & 15) + 4 * (l >> 4) : 4 * l; }        // how many steps a line is behind the first
static inline int v_line_of(const VBandOf *a, int l) { return a->two ? l & 15 : l; }
// Which blocks hold samples of units that are in the stream, and which any others. Returns how many there are, beside the one before the first
static int v_blocks(const VBandOf *a, uint8_t *busy, uint8_t *part) {
    const VShape *const h = a->h; const int N = a->N, W = a->W, lines = a->H - a->y0 < a->lines ? a->H - a->y0 : a->lines, last = 4 * (a->lines - 1) + 4 * (a->planes - 1), n = (W + last + 15) >> 4;
    memset(busy, 0, (size_t)n + 3); memset(part, lines < a->lines, (size_t)n + 3);
    for (int i = 0; i < 2 && a->row + i < h->uh; i++) {
        const uint8_t *const copy = a->f->copy + (a->row + i) * h->uw; const int from = i * a->uh, to = (i + 1) * a->uh < lines ? (i + 1) * a->uh : lines;
        if (from >= to) break;
        for (int u = 0, v; u < h->uw && u * N < W; u = v) {
            for (v = u + 1; v < h->uw && copy[v] == copy[u]; v++) {}
            const int x1 = v * N < W ? v * N : W, b0 = (u * N + 4 * from) >> 4, b1 = (x1 - 1 + 4 * (to - 1) + 4 * (a->planes - 1)) >> 4;
            memset((copy[u] ? part : busy) + 1 + b0, 1, (size_t)(b1 - b0 + 1));
        }
    }
    for (int b = -1; b < n; b++) if (16 * b < last || 16 * b + 15 >= W) part[b + 1] = 1;
    return n;
}
// The weights of a plane as the decoder takes them, two by two
static void v_pairs_of(const VShape *h, VFrame *f, int k) {
    v_uses(f, k);
    // the further pairs of the planes that share their bands
    const uint64_t any = f->use[k] | (h->two && k ? f->use[3 - k] : 0); int n = 0; struct { int now, was, up; } of[VK_SLOTS];
    for (int i = 0; i < VK_PAIRS; i++) of[i].now = VK_AT[i][2], of[i].was = VK_AT[i][3], of[i].up = VK_AT[i][1];
    of[VK_PAIRS].now = VI_ACROSS + 1; of[VK_PAIRS].up = 0;
    for (int i = 0; i < VK_MORE; i++) if (any >> (V_PAIRED + 2 * i) & 3) { of[VK_PAIRS + 1 + n].now = V_PAIRED + 2 * i; of[VK_PAIRS + 1 + n].was = V_PAIRED + 2 * i + 1; of[VK_PAIRS + 1 + n].up = V_WITH[i][1]; memcpy(f->with[k][n++], V_WITH[i], 2); }
    f->more[k] = n; n += VK_PAIRS + 1;
    for (int up = 3, m = 0; up; f->uppers[k][--up] = m) for (int i = 0; i < n; i++) if (of[i].up == up && (f->use[k] >> of[i].now | f->use[k] >> of[i].was) & 1) { f->upper[k][m][0] = (int8_t)i; f->upper[k][m][1] = (int8_t)up; f->upper[k][m++][2] = VN[of[i].was][0]; }
    const int places = v_places(f, k) > 1;
    for (int j = 0; j < f->sets[k]; j++) {
        const int16_t *const w = f->w[k][j];
        for (int i = 0; i < n; i++) {
            const int one = i == VK_PAIRS; const uint16_t now = one ? 0 : (uint16_t)w[of[i].now], was = (uint16_t)w[one ? of[i].now : of[i].was]; f->pair[k][j][i] = (uint32_t)now << 16 | was;
            if (!places) continue;
            uint32_t *restrict const to = f->place[k]->pair[j][i]; if (one) { for (int p = 0; p < V_PLACES; p++) to[p] = was; continue; }
            const int16_t *restrict const dn = f->place[k]->w[j][of[i].now], *restrict const dw = f->place[k]->w[j][of[i].was];
            for (int p = 0; p < V_PLACES; p++) to[p] = (uint32_t)(uint16_t)(now + dn[p]) << 16 | (uint16_t)(was + dw[p]);
        }
    }
    v_bys(h, f, k);
}
static void v_pairs(const VShape *h, VFrame *f) { for (int k = 0; k < h->planes; k++) v_pairs_of(h, f, k); }
// The weights of a unit, or 0 where there are none
static inline void v_weights(const VBandOf *a, int q, int i, int u, uint32_t *to, int each) {      // to: where its last samples are
    const VShape *const h = a->h; const int k = a->k + q, row = a->row + i, b = row * h->uw + u; const uint32_t *const w = a->f->pair[k][row < h->uh && u < h->uw && !a->f->copy[b] ? a->f->set[k][b] : V_SETS];
    const int n = VK_PAIRS + 1 + a->f->more[k];
    if (each == 4) for (int j = 0; j < n; j++) for (int z = 0; z < 4; z++) to[j * VK_WL + z] = w[j]; else for (int j = 0; j < n; j++) to[j * VK_WL] = to[j * VK_WL + 1] = w[j];
}
// By places: those of all units from u on that share 16 entries of each table which the plane needs, since writing them one by one would touch each line of the cache many times. to: these entries in the first table
static void v_weights_by(const VBandOf *a, int q, int i, int u, uint32_t *to, int each) {
    enum { NEXT = 4 * VK_SLOTS * VK_WL };                // from table to table
    const VShape *const h = a->h; const VFrame *const f = a->f; const VTables *const t = a->m->by; const int k = a->k + q, row = a->row + i, n = VK_PAIRS + 1 + f->more[k], tables = t->tables[q], some = 16 / each;
    const uint32_t (*w[8])[V_PLACES]; const uint8_t *order[8];   // of each unit; the last one comes first in the tables
    const int b = row * h->uw + u, there = row < h->uh ? h->uw - u : 0, turns = t->turns[q]; const VPlaces *const p = f->place[k];
    for (int z = some - 1, v = 0, at = u % turns; z >= 0; z--, v++) { w[z] = p->pair[v < there && !f->copy[b + v] ? f->set[k][b + v] : V_SETS]; order[z] = t->order[q][at]; if (++at == turns) at = 0; }
#if VK_WIDE
    for (int r = 0; r < tables; r += 4) {                // four tables at once: what is written beyond the last one goes to one that isn't in use
        __m512i is[4];                                   // a vector has four entries of each of them, from one unit or from two
        for (int z = 0; z < 4; z++) {
            if (each == 4) { is[z] = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(order[z] + 4 * r))); continue; }
            const __m128i x = _mm_loadl_epi64((const __m128i *)(order[2 * z] + 2 * r)), y = _mm_or_si128(_mm_loadl_epi64((const __m128i *)(order[2 * z + 1] + 2 * r)), _mm_set1_epi8(16)); is[z] = _mm512_cvtepu8_epi32(_mm_unpacklo_epi16(x, y));
        }
        uint32_t *o = to + r * NEXT;
        #define V_ROW16(z) _mm512_load_si512(w[z][l])
        #define V_OF(z) (each == 4 ? _mm512_permutexvar_epi32(is[z], V_ROW16(z)) : _mm512_permutex2var_epi32(V_ROW16(2 * (z)), is[z], V_ROW16(2 * (z) + 1)))
        for (int l = 0; l < n; l++, o += VK_WL) {
            const __m512i v0 = V_OF(0), v1 = V_OF(1), v2 = V_OF(2), v3 = V_OF(3), x0 = _mm512_shuffle_i32x4(v0, v1, 0x44), x1 = _mm512_shuffle_i32x4(v0, v1, 0xee), y0 = _mm512_shuffle_i32x4(v2, v3, 0x44), y1 = _mm512_shuffle_i32x4(v2, v3, 0xee);
            _mm512_storeu_si512(o, _mm512_shuffle_i32x4(x0, y0, 0x88)); _mm512_storeu_si512(o + NEXT, _mm512_shuffle_i32x4(x0, y0, 0xdd)); _mm512_storeu_si512(o + 2 * NEXT, _mm512_shuffle_i32x4(x1, y1, 0x88)); _mm512_storeu_si512(o + 3 * NEXT, _mm512_shuffle_i32x4(x1, y1, 0xdd));
        }
    }
#elif VK_TWICE
    // 8 entries of a unit at once, of two tables or of four
    const int wide = t->nx[q] * t->ny[q] > 8, step = 8 / each; __m256i is[8][V_TABLES / 2];
    for (int z = 0; z < some; z++) for (int r = 0; r < tables; r += step) is[z][r / step] = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(order[z] + r * each)));
    for (int l = 0; l < n; l++) for (int z = 0; z < some; z++) {
        const __m256i a = V2_LOAD(w[z][l]), b = wide ? V2_LOAD(w[z][l] + 8) : a; uint32_t *o = to + l * VK_WL + z * each;
        for (int r = 0; r < tables; r += step, o += step * NEXT) {
            const __m256i i = is[z][r / step]; __m256i v = _mm256_permutevar8x32_epi32(a, i);
            if (wide) v = _mm256_blendv_epi8(v, _mm256_permutevar8x32_epi32(b, i), _mm256_cmpgt_epi32(i, _mm256_set1_epi32(7)));
            const __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
            if (each == 4) _mm_storeu_si128((__m128i *)o, lo), _mm_storeu_si128((__m128i *)(o + NEXT), hi);
            else _mm_storel_epi64((__m128i *)o, lo), _mm_storeh_pd((double *)(void *)(o + NEXT), _mm_castsi128_pd(lo)), _mm_storel_epi64((__m128i *)(o + 2 * NEXT), hi), _mm_storeh_pd((double *)(void *)(o + 3 * NEXT), _mm_castsi128_pd(hi));
        }
    }
#else
    for (int l = 0; l < n; l++) for (int r = 0; r < tables; r++) for (int z = 0; z < 16; z++) to[r * NEXT + l * VK_WL + z] = w[z / each][l][order[z / each][r * each + z % each]];
#endif
}
// What is the same for all blocks of a band
static VTables *v_tables_by(const VBandOf *a) {
    VTables *const t = a->m->by; const VFrame *const f = a->f; const int each = a->N / 4; int nx[2], ny[2]; for (int z = 0; z < 2; z++) nx[z] = f->nx[a->k + (a->two ? z : 0)], ny[z] = f->ny[a->k + (a->two ? z : 0)];
    if (each != t->each || memcmp(nx, t->nx, sizeof nx) || memcmp(ny, t->ny, sizeof ny)) {
        t->each = each; memcpy(t->nx, nx, sizeof nx); memcpy(t->ny, ny, sizeof ny);
        t->turn = nx[0]; while (t->turn % nx[1]) t->turn += nx[0];
        t->many = 0;
        for (int z = 0; z < 2; z++) {
            const int X = nx[z], Y = ny[z], steps = X < 4 ? X : 4; t->tables[z] = steps * Y; if (steps * Y > t->many) t->many = steps * Y;
            for (int l = 0; l < Y; l++) for (int s = 0; s < VK_STEPS; s++) t->at[z][l][s] = ((s & 3) % X * Y + (l + (s >> 2)) % Y) * 4 * VK_SLOTS * VK_WL - (s >> 2);
            t->turns[z] = 1; while (4 * each * t->turns[z] % X || each * t->turns[z] % Y) t->turns[z]++;
            for (int u = 0; u < t->turns[z]; u++) for (int r = 0; r < steps; r++) for (int l = 0; l < Y; l++) for (int i = 0; i < each; i++) {
                const int c = u * each + each - 1 - i;       // which four samples, from the left of the picture on
                t->order[z][u][(r * Y + l) * each + i] = (uint8_t)((4 * c + r) % X + X * ((l + (c + z) * (Y - 1)) % Y));        // line l - c, and one less for the second plane, mod ny
            }
        }
    }
    for (int j = 0; j < VK_LANES; j++) {
        const int l = VK_LANE[j], z = a->two && l >= 16, k = a->k + z, line = a->two ? l & 15 : l, lag = a->two ? 4 * (l & 15) + 4 * z : 4 * l, X = nx[z]; const int8_t *const move = X * ny[z] > 1 ? f->place[k]->move + (a->y0 + line) % ny[z] * X : NULL;
        for (int i = 0, x = lag * (X - 1) % X; i < t->turn; i++) { t->move[i][j] = (uint16_t)(VK_NO_MOVE + (move ? move[x] : 0)); if (++x == X) x = 0; }       // (- lag, mod nx)
    }
    for (int i = 0; i < VK_STEPS; i++) memcpy(t->move[t->turn + i], t->move[i], sizeof *t->move);
    return t;
}
static void v_block_by(const VBandOf *a, int b, VkIn *in) {     // in->w[] point to the first table
    const VTables *const t = a->m->by;
    #define V_REST_OF(x, n) ((n) & ((n) - 1) ? (uint32_t)(x) % (uint32_t)(n) : (uint32_t)(x) & (uint32_t)((n) - 1))
    for (int z = 0; z < 2; z++) in->at[z] = t->at[z][V_REST_OF(a->y0 + 4 * b + 4 * V_ROWS_OF * 3, t->ny[z])];        // b is -1 or more, and the added number is one that each ny goes into
    in->move = t->move + V_REST_OF(16 * b + 16 * t->turn, t->turn);
}
static void v_tops(const VBandOf *a, const VkCare *c, uint16_t (*restrict top)[8], int from, int to) {       // for steps
    memset(top, 0, (size_t)(to - from) * sizeof *top);
    for (int q = 0; q < a->planes; q++) {
        const int16_t *const e1 = a->upe[q][0], *const e2 = a->upe[q][1]; const uint16_t *const r1 = a->run[q][0], *const r2 = a->run[q][1]; const int lag = 4 * q;
        for (int x = from - lag < 0 ? 0 : from - lag; x < a->W && x < to - lag; x++) { const int s = c->c * v_cap(e1[x]) + c->d * (v_cap(e1[x - 1]) + v_cap(e1[x + 1])) + c->r1 * r1[x + 2] + c->g * v_cap(e2[x]) + c->r2 * r2[x + 4]; top[x + lag - from][4 * q] = (uint16_t)(s < 65535 ? s : 65535); }
        for (int x = from - lag - 4 < 0 ? 0 : from - lag - 4; x < a->W && x < to - lag - 4; x++) { const int s = c->g * v_cap(e1[x]) + c->r2 * r1[x + 4]; top[x + lag + 4 - from][4 * q + 1] = (uint16_t)(s < 65535 ? s : 65535); }
    }
}
static void v_block_in(const VBandOf *a, const VRoom *m, int b, int first, const VkCare *c) {      // first: the step whose x is at VB_BACK in the lines
    VkIn *const in = m->in;
    for (int j = 0; j < VK_LANES; j++) {
        const int l = VK_LANE[j], at = VB_BACK + 16 * b - first - v_lag_of(a, l); const int32_t *const p = m->base[l] + at; const uint16_t *const s = m->sum[l] + at;
        for (int i = 0; i < 16; i++) in->base[i][l] = p[i], in->near[i][j] = (uint16_t)((s[i] * c->k >> 4) + 4);
    }
    for (int i = 0; i < 16; i++) for (int j = 0; j < 8; j++) { const int s = in->near[i][j] + m->top[16 * b + i - first + (first ? 0 : 16)][j]; in->near[i][j] = (uint16_t)(s < 65535 ? s : 65535); }
    in->full = !m->part[b + 1];
    for (int i = 0; i < 16; i++) in->coded[i] = in->full ? ~0u : 0, in->left[i] = in->right[i] = 0;
    if (!in->full) for (int j = 0; j < VK_LANES; j++) {
        const int l = VK_LANE[j], line = v_line_of(a, l), row = a->row + line / a->uh;
        if (a->y0 + line >= a->H) continue;
        const uint8_t *const copy = a->f->copy + row * a->h->uw;
        for (int i = 0; i < 16; i++) { const int x = 16 * b + i - v_lag_of(a, l); if (x < 0) in->left[i] |= 1u << j; else if (x >= a->W) in->right[i] |= 1u << j; else if (!copy[x / a->N]) in->coded[i] |= 1u << j; }
    }
    if (b < 1) for (int q = 0; q < a->planes; q++) for (int i = 0; i < 16; i++) {
        const int x = 16 * b + i - 4 * q + 3; if (x >= 3) break;
        in->lead[i][q][0] = a->up[q][0][x]; in->lead[i][q][1] = (uint16_t)v_cap(a->upe[q][0][x]); in->lead[i][q][2] = a->run[q][0][x];
    }
    // weights go down by one place with each 4 samples of a line, so that the next line, 4 samples behind, finds its own one place further up
    const int g = VB_TOP - (4 * b - first / 4), half = a->two ? 8 : 16; uint32_t (*const wt)[VK_SLOTS * VK_WL] = a->by ? m->by->w[0] : m->wt;
    if (a->two) for (int i = 0; i < 4; i++) in->w[i] = wt[i] + g + (i & 1) * half + (i >> 1);
    else for (int i = 0; i < 4; i++) in->w[i] = wt[i >> 1] + g + (i >> 1) * half + (i & 1) * 8;
    if (a->by) v_block_by(a, b, in);
}
static void v_block_out(const VBandOf *a, const VRoom *m, int b) {
    const VkOut *const out = m->out;
    for (int j = 0; j < VK_LANES; j++) {
        const int l = VK_LANE[j], line = v_line_of(a, l), k = a->k + (a->two && l >= 16), x = 16 * b - v_lag_of(a, l); const VPlane *const p = &a->h->p[k];
        if (a->y0 + line >= a->H || x <= -16 || x >= a->W) continue;
        uint16_t *const s = a->f->s[k] + (int64_t)(a->y0 + line) * p->st + x; int16_t *const e = a->f->e[k] + (int64_t)(a->y0 + line) * p->st + x;
        for (int i = 0; i < 16; i++) s[i] = out->v[i][j], e[i] = out->e[i][j];
        if (line >= a->lines - 2) { uint16_t *const r = a->f->run[k] + (int64_t)(a->lines - 1 - line) * p->st + x; for (int i = 0; i < 16; i++) r[i] = out->r[i][j]; }
    }
}
#if VK_WIDE
// ---------------- the same with vectors
static inline __attribute__((always_inline)) void v_turn_dwords(const int32_t *p, int64_t st, __m512i *o) {      // 16 lines of 16, st apart, to 16 columns
    __m512i a[16], b[16];
    for (int i = 0; i < 8; i++) { const __m512i x = _mm512_loadu_si512(p + 2 * i * st), y = _mm512_loadu_si512(p + (2 * i + 1) * st); a[2 * i] = _mm512_unpacklo_epi32(x, y); a[2 * i + 1] = _mm512_unpackhi_epi32(x, y); }
    for (int i = 0; i < 16; i += 4) b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]), b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]), b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]), b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]);
    for (int i = 0; i < 4; i++) {
        const __m512i x = _mm512_shuffle_i32x4(b[i], b[4 + i], 0x88), y = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0x88), z = _mm512_shuffle_i32x4(b[i], b[4 + i], 0xdd), w = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0xdd);
        o[i] = _mm512_shuffle_i32x4(x, y, 0x88); o[8 + i] = _mm512_shuffle_i32x4(x, y, 0xdd); o[4 + i] = _mm512_shuffle_i32x4(z, w, 0x88); o[12 + i] = _mm512_shuffle_i32x4(z, w, 0xdd);
    }
}
static inline __attribute__((always_inline)) void v_turn_eight(__m512i *a) {      // 8 x 8 words in each quarter
    __m512i b[8];
    for (int i = 0; i < 4; i++) b[2 * i] = _mm512_unpacklo_epi16(a[2 * i], a[2 * i + 1]), b[2 * i + 1] = _mm512_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
    for (int i = 0; i < 8; i += 4) a[i] = _mm512_unpacklo_epi32(b[i], b[i + 2]), a[i + 1] = _mm512_unpackhi_epi32(b[i], b[i + 2]), a[i + 2] = _mm512_unpacklo_epi32(b[i + 1], b[i + 3]), a[i + 3] = _mm512_unpackhi_epi32(b[i + 1], b[i + 3]);
    for (int i = 0; i < 4; i++) b[2 * i] = _mm512_unpacklo_epi64(a[i], a[i + 4]), b[2 * i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 4]);
    memcpy(a, b, sizeof b);
}
#define V_ROW(n, r) (4 * (n) + ((r) & 3) + 16 * ((r) >> 2))            // the lane of word 8 n + r
static inline __attribute__((always_inline)) void v_turn_in(const uint16_t *p, const uint16_t *p16, int64_t st, __m512i *o) {      // 16 words of each lane, those from 16 on begin at p16, to 16 steps
    __m512i a[2][8];
    #define V_FROM(l) (const __m256i *)(((l) < 16 ? p : p16) + ((l) & 15) * st)
    for (int g = 0; g < 2; g++) {
        for (int r = 0; r < 8; r++) a[g][r] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(V_FROM(V_ROW(2 * g, r)))), _mm256_loadu_si256(V_FROM(V_ROW(2 * g + 1, r))), 1);
        v_turn_eight(a[g]);
    }
    for (int i = 0; i < 8; i++) o[i] = _mm512_shuffle_i64x2(a[0][i], a[1][i], 0x88), o[8 + i] = _mm512_shuffle_i64x2(a[0][i], a[1][i], 0xdd);
}
static inline __attribute__((always_inline)) void v_turn_out(const void *in, __m256i *rows) {      // back
    __m512i a[2][8]; const __m512i x = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), y = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    for (int g = 0; g < 2; g++) { for (int i = 0; i < 8; i++) a[g][i] = _mm512_load_si512((const char *)in + 64 * (8 * g + i)); v_turn_eight(a[g]); }
    for (int r = 0; r < 8; r++) {
        const __m512i v = _mm512_permutex2var_epi64(a[0][r], x, a[1][r]), w = _mm512_permutex2var_epi64(a[0][r], y, a[1][r]);
        rows[V_ROW(0, r)] = _mm512_castsi512_si256(v); rows[V_ROW(1, r)] = _mm512_extracti64x4_epi64(v, 1); rows[V_ROW(2, r)] = _mm512_castsi512_si256(w); rows[V_ROW(3, r)] = _mm512_extracti64x4_epi64(w, 1);
    }
}
#endif
#if VK_WIDE || VK_TWICE
// Bits of each four samples of the two rows of units: are they in the stream? From the last to the first, as the weights are
static void v_marks(const VBandOf *a, uint8_t *const *marks) {
    const VShape *const h = a->h; const int each = a->N / 4, W4 = (a->W + 3) / 4, T = W4 + 63;
    for (int i = 0; i < 2; i++) {
        memset(marks[i], 0, (size_t)(T + 80) / 8);
        if (a->row + i < h->uh) for (int u = 0; u < h->uw && u * each < W4; u++) if (!a->f->copy[(a->row + i) * h->uw + u]) {
            const int most = u * each + each < W4 ? u * each + each : W4, B = T - most + 1; uint16_t v; memcpy(&v, marks[i] + (B >> 3), 2); v |= (uint16_t)(((1 << (most - u * each)) - 1) << (B & 7)); memcpy(marks[i] + (B >> 3), &v, 2);
        }
    }
}
static inline uint32_t v_fours(uint32_t x) { return (x & 0xF) | (x & 0xF0) << 4 | (x & 0xF00) << 8 | (x & 0xF000) << 12; }
static inline uint32_t v_of_lanes(uint32_t low, uint32_t high) { return v_fours(low) | v_fours(high) << 4; }     // 16 lanes each, to words
static void v_block_masks(const VBandOf *a, uint8_t *const *marks, int b, VkIn *in) {
    const int W4 = (a->W + 3) / 4, T = W4 + 63, lines = a->H - a->y0 < a->lines ? a->H - a->y0 : a->lines, off = a->two ? 1 : 16, over = a->W & 3;
    const uint32_t is = a->two ? v_of_lanes((1u << lines) - 1, (1u << lines) - 1) : v_of_lanes(lines < 16 ? (1u << lines) - 1 : 65535, lines < 17 ? 0 : (1u << (lines - 16)) - 1);
    for (int g = 0; g < 4; g++) {
        uint32_t c[2], l[2], r[2], e[2];
        for (int i = 0; i < 2; i++) {
            const int P = 4 * b + g - i * off, B = T - P; uint32_t x, y;
            if (a->two) { memcpy(&x, marks[0] + (B >> 3), 4); memcpy(&y, marks[1] + (B >> 3), 4); c[i] = ((x >> (B & 7)) & 255) | ((y >> (B & 7)) & 65280); }
            else { memcpy(&x, marks[i] + (B >> 3), 4); c[i] = x >> (B & 7) & 65535; }
            l[i] = P < 0 ? 65535 : P > 14 ? 0 : 65535u << (P + 1) & 65535; r[i] = P < W4 ? 0 : P - W4 > 14 ? 65535 : (2u << (P - W4)) - 1; e[i] = P - W4 + 1 >= 0 && P - W4 + 1 < 16 ? 1u << (P - W4 + 1) : 0;
        }
        const uint32_t coded = v_of_lanes(c[0], c[1]) & is, left = v_of_lanes(l[0], l[1]) & is, right = v_of_lanes(r[0], r[1]) & is, end = v_of_lanes(e[0], e[1]) & is;
        for (int k = 0; k < 4; k++) { const uint32_t beyond = over && k >= over ? end : 0; in->coded[4 * g + k] = coded & ~beyond; in->left[4 * g + k] = left; in->right[4 * g + k] = right | beyond; }
    }
}
static void v_tops_wide(const VBandOf *a, const VkCare *c, uint16_t (*restrict top)[8], int from, int to) {
    const __m256i k0 = _mm256_set1_epi16(c->c), k1 = _mm256_set1_epi16(c->d), k2 = _mm256_set1_epi16(c->r1), k3 = _mm256_set1_epi16(c->g), k4 = _mm256_set1_epi16(c->r2), most = _mm256_set1_epi16(VK_ERR), zero = _mm256_setzero_si256();
    #define V_L(p) _mm256_loadu_si256((const __m256i *)(p))
    #define V_C(p) _mm256_min_epu16(_mm256_abs_epi16(V_L(p)), most)
    for (int t = from; t < to; t += 16) {
        __m256i s[4] = {zero, zero, zero, zero};
        for (int q = 0; q < a->planes; q++) {
            const int16_t *const e1 = a->upe[q][0], *const e2 = a->upe[q][1]; const uint16_t *const r1 = a->run[q][0], *const r2 = a->run[q][1]; const int x = t - 4 * q, y = x - 4;
            if (x > -16 && x < a->W) s[2 * q] = _mm256_adds_epu16(_mm256_adds_epu16(_mm256_adds_epu16(_mm256_mullo_epi16(V_C(e1 + x), k0), _mm256_mullo_epi16(_mm256_add_epi16(V_C(e1 + x - 1), V_C(e1 + x + 1)), k1)), _mm256_mullo_epi16(V_L(r1 + x + 2), k2)), _mm256_adds_epu16(_mm256_mullo_epi16(V_C(e2 + x), k3), _mm256_mullo_epi16(V_L(r2 + x + 4), k4)));
            if (y > -16 && y < a->W) s[2 * q + 1] = _mm256_adds_epu16(_mm256_mullo_epi16(V_C(e1 + y), k3), _mm256_mullo_epi16(V_L(r1 + y + 4), k4));
        }
        const __m256i a0 = _mm256_unpacklo_epi16(s[0], s[1]), a1 = _mm256_unpackhi_epi16(s[0], s[1]), b0 = _mm256_unpacklo_epi16(s[2], s[3]), b1 = _mm256_unpackhi_epi16(s[2], s[3]);
        const __m256i x0 = _mm256_unpacklo_epi32(a0, zero), x1 = _mm256_unpackhi_epi32(a0, zero), x2 = _mm256_unpacklo_epi32(a1, zero), x3 = _mm256_unpackhi_epi32(a1, zero), y0 = _mm256_unpacklo_epi32(b0, zero), y1 = _mm256_unpackhi_epi32(b0, zero), y2 = _mm256_unpacklo_epi32(b1, zero), y3 = _mm256_unpackhi_epi32(b1, zero);
        const __m256i o[8] = {_mm256_unpacklo_epi64(x0, y0), _mm256_unpackhi_epi64(x0, y0), _mm256_unpacklo_epi64(x1, y1), _mm256_unpackhi_epi64(x1, y1), _mm256_unpacklo_epi64(x2, y2), _mm256_unpackhi_epi64(x2, y2), _mm256_unpacklo_epi64(x3, y3), _mm256_unpackhi_epi64(x3, y3)};
        for (int i = 0; i < 8; i++) _mm_storeu_si128((__m128i *)top[t - from + i], _mm256_castsi256_si128(o[i])), _mm_storeu_si128((__m128i *)top[t - from + 8 + i], _mm256_extracti128_si256(o[i], 1));
    }
}
static inline __attribute__((always_inline)) void v_block_rest(const VBandOf *a, const VRoom *m, int b, int first, VkIn *in) {     // all but the predictions and the errors nearby
    in->full = !m->part[b + 1];
    if (!in->full) v_block_masks(a, m->marks, b, in);
    if (b < 1) for (int q = 0; q < a->planes; q++) for (int i = 0; i < 16; i++) {
        const int s = 16 * b + i - 4 * q + 3; if (s >= 3) break;
        in->lead[i][q][0] = a->up[q][0][s]; in->lead[i][q][1] = (uint16_t)v_cap(a->upe[q][0][s]); in->lead[i][q][2] = a->run[q][0][s];
    }
    const int g = VB_TOP - (4 * b - first / 4); uint32_t (*const wt)[VK_SLOTS * VK_WL] = a->by ? m->by->w[0] : m->wt;
    if (a->two) for (int i = 0; i < 4; i++) in->w[i] = wt[i] + g + (i & 1) * 8 + (i >> 1);
    else for (int i = 0; i < 4; i++) in->w[i] = wt[i >> 1] + g + (i >> 1) * 16 + (i & 1) * 8;
    if (a->by) v_block_by(a, b, in);
}
#endif
#if VK_WIDE
static void v_block_in_wide(const VBandOf *a, const VRoom *m, int b, int first, const VkCare *c) {
    VkIn *const in = m->in; const int at = VB_BACK + 16 * b - first, at16 = at - (a->two ? 4 : 64); __m512i x[16];
    v_turn_dwords(m->base[0] + at, VB_ST - 4, x); for (int i = 0; i < 16; i++) _mm512_store_si512(in->base[i], x[i]);
    v_turn_dwords(m->base[16] + at16, VB_ST - 4, x); for (int i = 0; i < 16; i++) _mm512_store_si512(in->base[i] + 16, x[i]);
    v_turn_in(m->sum[0] + at, m->sum[16] + at16, VB_ST - 4, x);
    const __m512i k = _mm512_set1_epi16((short)(c->k << 10)), four = _mm512_set1_epi16(4); const uint16_t (*const top)[8] = (const uint16_t (*)[8])m->top + (16 * b - first + (first ? 0 : 16));
    for (int i = 0; i < 16; i++) _mm512_store_si512(in->near[i], _mm512_adds_epu16(_mm512_add_epi16(_mm512_mulhi_epu16(_mm512_slli_epi16(x[i], 2), k), four), _mm512_zextsi128_si512(_mm_loadu_si128((const __m128i *)top[i]))));
    v_block_rest(a, m, b, first, in);
}
static void v_block_out_wide(const VBandOf *a, const VRoom *m, int b) {
    __m256i v[32], e[32]; const int inner = 16 * b >= 4 * 32 && 16 * b + 16 <= a->W && a->y0 + a->lines <= a->H;
    v_turn_out(m->out->v, v); v_turn_out(m->out->e, e);
    for (int q = 0; q < a->planes; q++) {
        const int k = a->k + q, st = a->h->p[k].st, x0 = 16 * b - 4 * q; uint16_t *const s0 = a->f->s[k] + (int64_t)a->y0 * st; int16_t *const e0 = a->f->e[k] + (int64_t)a->y0 * st;
        for (int l = 0; l < a->lines; l++) {
            const int x = x0 - 4 * l;
            if (!inner && (a->y0 + l >= a->H || x <= -16 || x >= a->W)) continue;
            _mm256_storeu_si256((__m256i *)(s0 + (int64_t)l * st + x), v[16 * q + l]); _mm256_storeu_si256((__m256i *)(e0 + (int64_t)l * st + x), e[16 * q + l]);
        }
        for (int l = a->lines - 2; l < a->lines; l++) {
            const int x = x0 - 4 * l, j = (a->two ? q ? 28 : 24 : 28) + (l & 3); uint16_t *const r = a->f->run[k] + (int64_t)(a->lines - 1 - l) * st + x;
            if (a->y0 + l < a->H && x > -16 && x < a->W) for (int i = 0; i < 16; i++) r[i] = m->out->r[i][j];
        }
    }
}
#define V_WIDE(f) f##_wide
#elif VK_TWICE
static inline __attribute__((always_inline)) void v_turn_dwords(const int32_t *p, int64_t st, int32_t *to) {      // 8 lines of 16, st apart, to 8 lanes of 16 steps
    for (int g = 0; g < 2; g++, p += 8, to += 8 * VK_LANES) {
        __m256i a[8], b[8];
        for (int i = 0; i < 4; i++) { const __m256i x = V2_LOAD(p + 2 * i * st), y = V2_LOAD(p + (2 * i + 1) * st); a[2 * i] = _mm256_unpacklo_epi32(x, y); a[2 * i + 1] = _mm256_unpackhi_epi32(x, y); }
        for (int i = 0; i < 8; i += 4) b[i] = _mm256_unpacklo_epi64(a[i], a[i + 2]), b[i + 1] = _mm256_unpackhi_epi64(a[i], a[i + 2]), b[i + 2] = _mm256_unpacklo_epi64(a[i + 1], a[i + 3]), b[i + 3] = _mm256_unpackhi_epi64(a[i + 1], a[i + 3]);
        for (int i = 0; i < 4; i++) V2_STORE(to + i * VK_LANES, _mm256_permute2x128_si256(b[i], b[4 + i], 0x20)), V2_STORE(to + (4 + i) * VK_LANES, _mm256_permute2x128_si256(b[i], b[4 + i], 0x31));
    }
}
static inline __attribute__((always_inline)) void v_turn_eight(__m256i *a) {      // 8 x 8 words in each half
    __m256i b[8];
    for (int i = 0; i < 4; i++) b[2 * i] = _mm256_unpacklo_epi16(a[2 * i], a[2 * i + 1]), b[2 * i + 1] = _mm256_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
    for (int i = 0; i < 8; i += 4) a[i] = _mm256_unpacklo_epi32(b[i], b[i + 2]), a[i + 1] = _mm256_unpackhi_epi32(b[i], b[i + 2]), a[i + 2] = _mm256_unpacklo_epi32(b[i + 1], b[i + 3]), a[i + 3] = _mm256_unpackhi_epi32(b[i + 1], b[i + 3]);
    for (int i = 0; i < 4; i++) b[2 * i] = _mm256_unpacklo_epi64(a[i], a[i + 4]), b[2 * i + 1] = _mm256_unpackhi_epi64(a[i], a[i + 4]);
    memcpy(a, b, sizeof b);
}
static void v_block_in_twice(const VBandOf *a, const VRoom *m, int b, int first, const VkCare *c) {
    VkIn *const in = m->in; const int at = VB_BACK + 16 * b - first; const __m256i k = _mm256_set1_epi16((short)(c->k << 10)), four = _mm256_set1_epi16(4); __m256i x[4][8];
    #define V_AT(l) (at - (a->two ? 4 * ((l) & 15) + 4 * ((l) >> 4) : 4 * (l)))
    for (int g = 0; g < 4; g++) v_turn_dwords(m->base[8 * g] + V_AT(8 * g), VB_ST - 4, in->base[0] + 8 * g);
    for (int g = 0; g < 4; g++) { for (int r = 0; r < 8; r++) { const int l = VK_LANE[8 * g + r]; x[g][r] = V2_LOAD(m->sum[l] + V_AT(l)); } v_turn_eight(x[g]); }
    const uint16_t (*const top)[8] = (const uint16_t (*)[8])m->top + (16 * b - first + (first ? 0 : 16));
    for (int i = 0; i < 16; i++) {
        const int j = i & 7; const __m256i s0 = i < 8 ? _mm256_permute2x128_si256(x[0][j], x[1][j], 0x20) : _mm256_permute2x128_si256(x[0][j], x[1][j], 0x31), s1 = i < 8 ? _mm256_permute2x128_si256(x[2][j], x[3][j], 0x20) : _mm256_permute2x128_si256(x[2][j], x[3][j], 0x31);
        V2_STORE(in->near[i], _mm256_adds_epu16(_mm256_add_epi16(_mm256_mulhi_epu16(_mm256_slli_epi16(s0, 2), k), four), _mm256_inserti128_si256(_mm256_setzero_si256(), V_SMALL(top[i]), 0)));
        V2_STORE(in->near[i] + 16, _mm256_add_epi16(_mm256_mulhi_epu16(_mm256_slli_epi16(s1, 2), k), four));
    }
    v_block_rest(a, m, b, first, in);
}
static void v_block_out_twice(const VBandOf *a, const VRoom *m, int b) {
    const VkOut *const out = m->out; const int inner = 16 * b >= 4 * 32 && 16 * b + 16 <= a->W && a->y0 + a->lines <= a->H;
    for (int g = 0; g < 4; g++) {
        __m256i v[8], e[8]; for (int i = 0; i < 8; i++) v[i] = _mm256_loadu2_m128i((const __m128i *)(out->v[i + 8] + 8 * g), (const __m128i *)(out->v[i] + 8 * g)), e[i] = _mm256_loadu2_m128i((const __m128i *)(out->e[i + 8] + 8 * g), (const __m128i *)(out->e[i] + 8 * g));
        v_turn_eight(v); v_turn_eight(e);
        for (int r = 0; r < 8; r++) {
            const int l = VK_LANE[8 * g + r], line = v_line_of(a, l), k = a->k + (a->two && l >= 16), x = 16 * b - v_lag_of(a, l), st = a->h->p[k].st;
            if (!inner && (a->y0 + line >= a->H || x <= -16 || x >= a->W)) continue;
            V2_STORE(a->f->s[k] + (int64_t)(a->y0 + line) * st + x, v[r]); V2_STORE(a->f->e[k] + (int64_t)(a->y0 + line) * st + x, e[r]);
            if (line >= a->lines - 2) { uint16_t *const o = a->f->run[k] + (int64_t)(a->lines - 1 - line) * st + x; for (int i = 0; i < 16; i++) o[i] = out->r[i][8 * g + r]; }
        }
    }
}
#define V_WIDE(f) f##_twice
#define v_tops_twice v_tops_wide
#else
#define V_WIDE(f) f
#endif
// The next block may take V_NEED bytes. Near the end of the stream it reads from a copy of the rest, with 0 after it
static void v_enough(VFrame *f, VkWave *w) {
    if (f->end - w->in >= V_NEED) return;
    if (!f->in_tail) { const int64_t left = f->end - w->in; memcpy(f->tail, w->in, (size_t)left); memset(f->tail + left, 0, sizeof f->tail - (size_t)left); w->in = f->tail; f->end = f->tail + left; f->in_tail = 1; }
    else if (w->in > f->end) w->in = f->end, f->bad = 1;
}
static void v_plane(const VBandOf *a, VkPlane *p) {
    p->shape = &VT.shape[a->f->shape[a->k]]; p->care = V_CARE[a->f->care[a->k]]; p->top = (1 << a->h->bits) - 1; p->ff = a->h->ff; p->two = a->two; p->states = a->f->states; memcpy(p->id, a->f->id[a->k], sizeof p->id); p->more = a->f->more[a->k]; memcpy(p->with, a->f->with[a->k], sizeof p->with); p->places = a->by;
    if (!VK_WIDE || p->states == 1) vk_plane(p);
}
static void v_band_wave(VBandOf *a) {
    const VShape *const h = a->h; VFrame *const f = a->f; VRoom *const m = a->m; const int N = a->N, per = VB_WIDE / N, each = N / 4;
    const int n = v_blocks(a, m->busy, m->part); const uint8_t *const busy = m->busy + 1; const VkCare *const c = &V_CARE[f->care[a->k]];
    VkPlane vp; v_plane(a, &vp); uint32_t (*const wt)[VK_SLOTS * VK_WL] = a->by ? v_tables_by(a)->w[0] : m->wt; const int tables = a->by ? 4 * m->by->many : 4;
    VkWave *const w = m->wave; memcpy(w->xh, f->xh, sizeof w->xh); memcpy(w->xl, f->xl, sizeof w->xl); w->in = f->in;
#if VK_WIDE || VK_TWICE
    v_marks(a, m->marks);
#endif
    int gap = 1;
    for (int part = 0, b = -1; b < n; part++) {
        // what is known before
        for (int l = 0; l < V_BAND; l++) { memcpy(m->base[l], m->base[l] + VB_WIDE, VB_BACK * sizeof(int32_t)); memcpy(m->sum[l], m->sum[l] + VB_WIDE, VB_BACK * sizeof(uint16_t)); }
        for (int i = 0; i < tables; i++) if (a->two || (i & 3) < 2) for (int j = 0; j < VK_PAIRS + 1 + vp.more; j++) {      // 16 lines need as many entries of the part before, or one more in the second plane; the lower 16 are as much further behind
            uint32_t *const t = wt[i] + j * VK_WL; if (!part) memset(t + VB_TOP + 1, 0, 40 * sizeof *t); else if (a->two || !(i & 1)) memcpy(t + VB_TOP + 1, t, 16 * sizeof *t); else memcpy(t + VB_TOP + 1, t, 32 * sizeof *t);
        }
        for (int q = 0; q < a->planes; q++) for (int i = 0; i < 2; i++) for (int u = part * per; u < (part + 1) * per; u++) {
            const int row = a->row + i, l = q * 16 + i * a->uh, x = VB_BACK + (u - part * per) * N;
            uint32_t *const to = wt[a->two ? 2 * q + i : i] + VB_TOP - (u - part * per + 1) * each + 1;
            if (!a->by || v_places(f, a->k + q) < 2) v_weights(a, q, i, u, to, each); else if (!(u * each & 15)) v_weights_by(a, q, i, u, to + each - 16, each);
            if (row >= h->uh || u >= h->uw) { for (int j = 0; j < a->uh; j++) memset(m->base[l + j] + x, 0, (size_t)N * 4), memset(m->sum[l + j] + x, 0, (size_t)N * 2); continue; }
            if (f->copy[row * h->uw + u]) v_same(a, q, row, u, m->base[l] + x, m->sum[l] + x, VB_ST); else if (!V_BOTH_AT_ONCE(a)) v_unit(a, q, row, u, m->base[l] + x, m->sum[l] + x, VB_ST); else if (!q) v_unit_both(a, row, u, m->base[l] + x, m->sum[l] + x, VB_ST);
        }
        const int first = part * VB_WIDE;
        V_WIDE(v_tops)(a, c, m->top, first ? first : -16, first + VB_WIDE);
        for (; b < first / 16 + 16 && b < n; b++) {
            if (b < 0 ? !busy[0] : !busy[b] && !busy[b + 1]) {       // neither this one nor the next holds anything that is coded
                gap = 1;
                for (int q = 0; q < a->planes; q++) for (int i = 0; i < 2; i++) {
                    const int x = 16 * b - 4 * (a->lines - 1 - i) - 4 * q, x0 = x < 0 ? 0 : x, x1 = x + 16 < a->W ? x + 16 : a->W;
                    if (x0 < x1) memset(f->run[a->k + q] + (int64_t)i * h->p[a->k + q].st + x0, 0, (size_t)(x1 - x0) * 2);
                }
                continue;
            }
            if (gap) vk_start(w), gap = 0;
            V_WIDE(v_block_in)(a, m, b, first, c);
#ifdef V_CHECK                                           // both ways have to say the same
            { static __thread VkIn in[1]; memcpy(in, m->in, sizeof *in); v_block_in(a, m, b, first, c); if (in->full) memcpy(in->coded, m->in->coded, 3 * sizeof in->coded); must(!memcmp(in, m->in, sizeof *in)); }
#endif
            v_enough(f, w);
            vk_block(&vp, m->in, w, m->out);
            V_WIDE(v_block_out)(a, m, b);
        }
    }
    memcpy(f->xh, w->xh, sizeof w->xh); memcpy(f->xl, w->xl, sizeof w->xl); f->in = w->in;
}

static void v_band_dec(VBandOf *a) {
    v_band_wave(a);
    const VShape *const h = a->h;
    for (int q = 0; q < a->planes; q++) {
        const int k = a->k + q; const VPlane *const p = &h->p[k];
        for (int y = a->y0; y < a->y0 + a->lines && y < p->H; y++) v_line_ends(h, a->f, k, y, 1);
        for (int i = 0; i < 2; i++) v_ends(a->f->run[k] + (int64_t)i * p->st, p->W, V_PAD / 2, V_PAD / 2);
    }
}

// ---------------------------------------------------------------- what is sent beside the samples
enum { V_LEVEL = 8, V_LEVELS = 112 };                    // the levels of vk_level() for sums of 4 to 65535
typedef struct { uint16_t none, sign, len[25], top[25]; } VNum;
typedef struct {                                         // odds of bits, kept from frame to frame within a group
    VNum mv[2][3], weight[V_PLANES][2], id[V_PLANES], sets;
    uint16_t anew, use[2][5];
    VNum move[V_PLANES], change[V_PLANES][2], around[V_PLANES][2]; uint16_t round, places, changes[V_PLANES], changed[V_PLANES][2];
    uint16_t copy[3], same[V_PLANES][4], above[V_PLANES][4], then[V_PLANES][2], set[V_PLANES][V_SETS], still[V_PLANES], states[2], care[V_PLANES][V_CARES], shape[V_PLANES][VK_SHAPES];
} VSide;
#ifndef V_MOST
#define V_MOST 8192
#endif
static int v_guides_fit(const int16_t *w) {              // the weights of a plane beside add up to what fits too
    int sum[2] = {0}; for (int i = VI_BESIDE; i < V_IN; i++) sum[i >= VI_AGAIN] += w[i];
    return abs(sum[0]) < 2 * V_MOST && abs(sum[1]) < 2 * V_MOST;
}
static inline int v_even(int nx) { return !(nx & (nx - 1)); }          // vectors hold whole periods
// The weights of all places fit
static int v_places_fit(const VShape *h, const VFrame *f, int k) {
    const int P = v_places(f, k), many = v_round_of(h, k); int ok = 1; if (P < 2) return 1;
    for (int i = 0; i < P; i++) ok &= abs(f->place[k]->move[i]) < VK_IDS;
    for (int j = 0; j < f->sets[k]; j++) for (int z = 0; z < f->rounds[k]; z++) {        // the one at the place itself takes what is left of 0, see v_twos()
        int all = 0; for (int i = 0; i < (z ? V_AGAIN : V_BESIDE); i++) all += f->w[k][j][(z ? VI_AGAIN : VI_BESIDE) + i];
        if (h->p[k].sx) all -= all >> 1;
        for (int p = 0; p < P; p++) { int sum = all; for (int i = 0; i < many; i++) sum += f->round[k]->w[j][z][i][p]; ok &= abs(sum) < 4 * V_MOST; }
    }
    if (!(f->use[k] & ((1ull << V_NEAR) - 1))) return ok;
    const int own = __builtin_ctzll(f->use[k]);
    for (int j = 0; j < f->sets[k]; j++) for (int i = 0; i < P; i++) ok &= abs(f->w[k][j][own] + f->place[k]->w[j][own][i]) < 4 * V_MOST;
    return ok;
}
// Are the vectors and weights of a frame within what v_side() takes back? The packer asks before it writes them, so that no stream is ever made that can't be restored
static int v_allowed(const VShape *h, const VFrame *f) {
    int ok = 1;
    if (!f->first) for (int b = 0; b < h->uw * h->uh; b++) ok &= abs(f->mv[b].x) < V_MOST && abs(f->mv[b].y) < V_MOST;
    for (int k = 0; k < h->planes; k++) {
        const int base = v_base(f->first); const uint64_t use = f->use[k];
        ok &= f->sets[k] > 0 && f->sets[k] <= V_SETS && !(use & ~v_may(h, k, f->first)) && use >> base & 1;
        for (int j = 0; j < f->sets[k] && ok; j++) {
            int sum = 0;
            for (int i = 0; i < V_IN; i++) if (i != base) { ok &= use >> i & 1 ? abs(f->w[k][j][i]) < V_MOST : !f->w[k][j][i]; if (i < VI_BEFORE) sum += f->w[k][j][i]; }
            ok &= abs(sum) < 2 * V_MOST && f->w[k][j][base] == 256 - sum && v_guides_fit(f->w[k][j]);
        }
        const int P = v_places(f, k); ok &= f->nx[k] >= 1 && f->nx[k] <= V_COLS && f->ny[k] >= 1 && f->ny[k] <= V_ROWS_OF && P <= V_PLACES && v_places_fit(h, f, k);
        for (int j = 0; j < f->sets[k] && P > 1; j++) for (int p = 0; p < P; p++) {
            const uint64_t near = use & ((1ull << V_NEAR) - 1); const int own = near ? __builtin_ctzll(near) : -1; const int16_t (*const d)[V_PLACES] = (const int16_t (*)[V_PLACES])f->place[k]->w[j]; int sum = 0;
            for (int i = 0; i < V_NEAR; i++) if (i != own) ok &= near >> i & 1 ? abs(d[i][p]) < V_MOST : !d[i][p], sum += d[i][p];
            ok &= abs(sum) < 2 * V_MOST && (own < 0 || d[own][p] == -sum);
        }
        ok &= !f->rounds[k] || (P > 1 && f->rounds[k] == v_rounds(h, k) && v_even(f->nx[k]));
        for (int j = 0; j < f->sets[k] && P > 1; j++) for (int z = 0; z < f->rounds[k]; z++) for (int i = 0; i < V_ROUND; i++) for (int p = 0; p < P; p++) ok &= abs(f->round[k]->w[j][z][i][p]) < (i < v_round_of(h, k) ? V_MOST : 1);
    }
    return ok;
}
static void v_side_new(VSide *s) { uint16_t *p = (uint16_t *)s; for (size_t i = 0; i < sizeof *s / 2; i++) p[i] = 32768; }
static inline int v_bit(Coder *c, int bit, uint16_t *p) {
    const int q = *p >> 4;
    bit = code(c, bit, q < 24 ? 24 : q > 4072 ? 4072 : q);
    *p = (uint16_t)(bit ? *p + ((65535 - *p) >> 5) : *p - (*p >> 5));
    return bit;
}
static int v_num(Coder *c, int v, VNum *n) {             // a number with a sign, below 2^25
    if (v_bit(c, !v, &n->none)) return 0;
    const int neg = v_bit(c, v < 0, &n->sign);
    const int m = v < 0 ? -v : v, len = m ? ilog2u((uint32_t)m) - 1 : 0;
    int l = 0, is = 1;
    while (l < 24 && v_bit(c, len > l, &n->len[l])) l++;
    for (int i = l - 1; i >= 0; i--) is = is << 1 | (i == l - 1 ? v_bit(c, m >> i & 1, &n->top[l]) : code(c, m >> i & 1, 2048));
    return neg ? -is : is;
}
static VMv v_guess(const VMv *up, const VMv *mv, int uw, int x, int y) {        // the middle one of three neighbors' vectors. up: those of the row above, where they aren't in mv
    const VMv none = {0, 0}, l = x ? mv[y * uw + x - 1] : none, u = y ? up[(y - 1) * uw + x] : l, r = y ? (x + 1 < uw ? up[(y - 1) * uw + x + 1] : x ? up[(y - 1) * uw + x - 1] : u) : l;
    #define V_MID(a, b, c) ((a) > (b) ? ((b) > (c) ? (b) : (a) > (c) ? (c) : (a)) : ((a) > (c) ? (a) : (b) > (c) ? (c) : (b)))
    return (VMv){(int16_t)V_MID(l.x, u.x, r.x), (int16_t)V_MID(l.y, u.y, r.y)};
}
static int v_three(Coder *c, int v, uint16_t *p) { int node = 1; for (int i = 2; i >= 0; i--) node = node * 2 + v_bit(c, v >> i & 1, &p[node]); return node & 7; }
// The places of a plane, and what its weights change by there. r: the frame before if the plane takes the same inputs as in that one, or NULL
static void v_side_places(Coder *c, const VShape *h, VFrame *f, const VFrame *r, int k, VSide *s) {
    const int dec = c->dec, may = v_rounds(h, k), many = v_round_of(h, k); if (dec) f->rounds[k] = 0;
    if (r) f->nx[k] = r->nx[k], f->ny[k] = r->ny[k];
    else if (v_bit(c, v_places(f, k) > 1, &s->places)) {
        int n = (f->ny[k] - 1) * V_COLS + f->nx[k] - 1, is = 0; for (int i = 4; i >= 0; i--) is |= code(c, n >> i & 1, 2048) << i;
        f->nx[k] = is % V_COLS + 1; f->ny[k] = is / V_COLS + 1; must(v_places(f, k) > 1 && v_places(f, k) <= V_PLACES);
    } else f->nx[k] = f->ny[k] = 1;
    const int P = v_places(f, k), old = r ? r->sets[k] : 0; if (P < 2) return;
    if (dec) v_place_room(f, k);
    if (r) f->rounds[k] = r->rounds[k]; else if (may && v_even(f->nx[k])) f->rounds[k] = v_bit(c, f->rounds[k] > 0, &s->round) ? may : 0;
    const int rounds = f->rounds[k]; if (dec && rounds) v_round_room(f, k);
    static const int16_t flat[2][V_ROUND][V_PLACES]; VRound *const o = rounds ? f->round[k] : NULL; const VRound *const had = rounds && r ? r->round[k] : NULL;
    #define V_HAD(j) ((j) < old ? had->w[j] : (j) ? o->w[(j) - 1] : flat)
    VPlaces *const p = f->place[k]; const VPlaces *const was = r ? r->place[k] : NULL; const uint64_t near = f->use[k] & ((1ull << V_NEAR) - 1); const int own = near ? __builtin_ctzll(near) : 0;
    for (int i = 0; i < P; i++) { const int is = was ? was->move[i] : 0, v = v_num(c, p->move[i] - is, &s->move[k]) + is; must(abs(v) < VK_IDS); p->move[i] = (int8_t)v; }
    // Which sets have others than before? New ones are told by the set before them, and the first one by none. Unused places hold 0 everywhere
    static const int16_t none[V_NEAR][V_PLACES]; uint64_t is = 0;
    #define V_WAS(j) ((j) < old ? was->w[j] : (j) ? p->w[(j) - 1] : none)
    if (!dec) for (int j = 0; j < f->sets[k]; j++) is |= (uint64_t)(memcmp(p->w[j], V_WAS(j), sizeof p->w[0]) || (rounds && memcmp(o->w[j], V_HAD(j), sizeof o->w[0]))) << j;
    const int any = v_bit(c, is != 0, &s->changes[k]);
    for (int j = 0; j < f->sets[k]; j++) {
        const int16_t (*const from)[V_PLACES] = (const int16_t (*)[V_PLACES])V_WAS(j);
        if (!any || !v_bit(c, (int)(is >> j & 1), &s->changed[k][j < old])) { if (dec) { memcpy(p->w[j], from, sizeof p->w[0]); if (rounds) memcpy(o->w[j], V_HAD(j), sizeof o->w[0]); } continue; }
        if (dec) memset(p->w[j], 0, sizeof p->w[0]);
        for (int i = 0; i < P; i++) {
            int sum = 0;
            for (uint64_t use = near & (near - 1); use; use &= use - 1) {       // all but the first
                const int z = __builtin_ctzll(use), v = v_num(c, p->w[j][z][i] - from[z][i], &s->change[k][j < old]) + from[z][i];
                must(abs(v) < V_MOST); p->w[j][z][i] = (int16_t)v; sum += v;
            }
            must(abs(sum) < 2 * V_MOST); if (dec && near) p->w[j][own][i] = (int16_t)-sum;
        }
        const int16_t (*const back)[V_ROUND][V_PLACES] = rounds ? (const int16_t (*)[V_ROUND][V_PLACES])V_HAD(j) : NULL;
        for (int z = 0; z < rounds; z++) for (int i = 0; i < many; i++) for (int x = 0; x < P; x++) { const int v = v_num(c, o->w[j][z][i][x] - back[z][i][x], &s->around[k][j < old]) + back[z][i][x]; must(abs(v) < V_MOST); o->w[j][z][i][x] = (int16_t)v; }
    }
}
// All of a frame but its samples. f holds it when packing, and gets it when unpacking; r is the frame before, NULL for the first of a group.
static void v_side(Coder *c, const VShape *h, VFrame *f, const VFrame *r, VSide *s) {
    const int dec = c->dec, uw = h->uw, uh = h->uh, first = f->first;
    f->states = v_bit(c, f->states < 32, &s->states[0]) ? v_bit(c, f->states < 8, &s->states[1]) ? 1 : 8 : 32;
    memset(f->need, 0, (size_t)h->bands * sizeof *f->need);
    if (!first) for (int y = 0; y < uh; y++) {
        int down = 0;
        for (int x = 0; x < uw; x++) {
            const int b = y * uw + x; const VMv g = v_guess(f->mv, f->mv, uw, x, y);
            VMv *const m = &f->mv[b];
            const int near = x ? abs(m[-1].x - g.x) + abs(m[-1].y - g.y) : 0, cx = near ? near > 4 ? 2 : 1 : 0;
            f->copy[b] = (uint8_t)v_bit(c, f->copy[b], &s->copy[(x ? f->copy[b - 1] : 0) + (y ? f->copy[b - uw] : 0)]);
            const int dx = v_num(c, m->x - g.x, &s->mv[0][cx]), dy = v_num(c, m->y - g.y, &s->mv[1][dx ? abs(dx) > 4 ? 2 : 1 : 0]);
            *m = (VMv){(int16_t)(g.x + dx), (int16_t)(g.y + dy)};
            if (dec) must(abs(m->x) < V_MOST && abs(m->y) < V_MOST);
            for (int sy = 0; sy < 2; sy++) {             // 2 lines below it are read, in the other planes too
                if (sy && !(h->planes > 1 && h->p[1].sy)) break;
                const int n = V_UNIT >> sy, last = ((y * n * 8 + (m->y * 2 >> sy) >> 3) + n + 1) / n;
                if (last > down) down = last;
            }
        }
        down = (down < uh ? down : uh - 1) / 2; if (down > f->need[y / 2]) f->need[y / 2] = down;
    } else if (dec) memset(f->copy, 0, (size_t)(uw * uh));
    for (int k = 0; k < h->planes; k++) {
        const int base = v_base(first);
        f->anew[k] = !r || first || r->first || v_bit(c, f->anew[k], &s->anew);       // other inputs than in the frame before, and so new sets
        const int old = f->anew[k] ? 0 : r->sets[k];
        if (old) f->use[k] = r->use[k];
        else {
            uint64_t m = 1ull << base;
            for (uint64_t may = v_may(h, k, first) & ~m; may; may &= may - 1) { const int i = __builtin_ctzll(may); m |= (uint64_t)v_bit(c, f->use[k] >> i & 1, &s->use[first][i < V_PAIRED ? 0 : i < V_NEAR ? 1 : i < VI_BEFORE ? 2 : i < VI_BESIDE ? 3 : 4]) << i; }
            f->use[k] = m;
        }
        const int sets = v_num(c, f->sets[k] - old, &s->sets) + old;
        must(sets > 0 && sets <= V_SETS); f->sets[k] = sets;
        for (int j = 0; j < sets; j++) {
            int16_t *const w = f->w[k][j]; const int16_t *const was = j < old ? r->w[k][j] : NULL;
            if (was && v_bit(c, !dec && !memcmp(w, was, sizeof f->w[k][j]), &s->still[k])) { if (dec) memcpy(w, was, sizeof f->w[k][j]); continue; }
            int sum = 0;
            if (dec) memset(w, 0, sizeof f->w[k][j]);
            for (uint64_t use = f->use[k] & ~(1ull << base); use; use &= use - 1) {
                const int i = __builtin_ctzll(use);
                const int is = was ? was[i] : 0, v = v_num(c, w[i] - is, &s->weight[k][!was]) + is;
                if (dec) { must(abs(v) < V_MOST); w[i] = (int16_t)v; }
                if (i < VI_BEFORE) sum += v;
            }
            if (dec) { must(abs(sum) < 2 * V_MOST && v_guides_fit(w)); w[base] = (int16_t)(256 - sum); }
        }
        v_side_places(c, h, f, old ? r : NULL, k, s);
        uint8_t *const set = f->set[k]; const uint8_t *const was = old ? r->set[k] : NULL;
        for (int y = 0; y < uh; y++) for (int x = 0; x < uw; x++) {
            const int b = y * uw + x, v = set[b];
            if (f->copy[b]) { set[b] = x ? set[b - 1] : y ? set[b - uw] : 0; continue; }
            const int l = x ? set[b - 1] : 0, u = y ? set[b - uw] : l, t = was ? was[b] : -1;
            if (v_bit(c, v == l, &s->same[k][(l == u) * 2 + (l == t)])) { set[b] = (uint8_t)l; continue; }
            if (u != l && v_bit(c, v == u, &s->above[k][u == t])) { set[b] = (uint8_t)u; continue; }
            if (t >= 0 && t != l && t != u && v_bit(c, v == t, &s->then[k][0])) { must(t < sets); set[b] = (uint8_t)t; continue; }
            int node = 1;
            for (int i = 5; i >= 0; i--) node = node * 2 + v_bit(c, v >> i & 1, &s->set[k][node]);
            set[b] = (uint8_t)(node & 63);
            must(set[b] < sets);
        }
        if (h->two && k == 2) { if (dec) f->care[2] = f->care[1], f->shape[2] = f->shape[1], memcpy(f->id[2], f->id[1], sizeof f->id[2]), must(v_places_fit(h, f, 2)); continue; }       // the bands are shared
        f->care[k] = (uint8_t)v_three(c, f->care[k], s->care[k]); f->shape[k] = (uint8_t)v_three(c, f->shape[k], s->shape[k]);
        if (dec) memset(f->id[k], 0, sizeof f->id[k]);
        for (int i = V_LEVEL; i < V_LEVEL + V_LEVELS; i++) {
            const int is = r ? r->id[k][i] : i > V_LEVEL ? f->id[k][i - 1] : VK_IDS - 1, d = v_num(c, f->id[k][i] - is, &s->id[k]) + is;
            must(d >= 0 && d < VK_IDS); f->id[k][i] = (uint8_t)d;
        }
        if (dec) must(v_places_fit(h, f, k));
    }
}

// ---------------------------------------------------------------- a whole video, decoded
// Samples that don't have bytes of their own lie in groups, `some` samples in `bytes` bytes. three: a word of 32 bits holds three of 10 bits, the first one from bit `low` on, and two bits that are always `same`.
// Capture cards write that, and film scanners. swap: the high byte of a word comes first. packed: samples of so many bits follow each other without gaps, as cameras write what their sensors see. In `order`:
// VP_HIGH: the high bits come first, VP_LOW: the low ones. VP_HIGH2, VP_HIGH4 and VP_LOW4: so, in words of 2 or 4 bytes that are then written the other way round. VP_APART: the upper 8 bits of each sample of a group,
// then the others of all of them. VP_MIDDLE: those of two samples between their upper ones
enum { VP_HIGH, VP_LOW, VP_HIGH2, VP_HIGH4, VP_LOW4, VP_APART, VP_MIDDLE, VP_ORDERS };
typedef struct { int three, swap, low; uint32_t same; int some, bytes, packed, order; } VWords;
static inline VWords v_packed(int bits, int order) {
    const int turn = order == VP_HIGH2 ? 2 : order == VP_HIGH4 || order == VP_LOW4 ? 4 : 1;
    return (VWords){.some = (bits == 12 ? 2 : 4) * turn, .bytes = (bits == 12 ? 3 : bits / 2) * turn, .packed = bits, .order = order};
}
// Many values may never occur in a plane: 8 bits are often kept as 10, 10 as 16, or they were stretched to a larger range. A sample is then told by how many of those that occur are smaller, its rank.
// shift: ranks are what is above so many bits, which are always 0; or -1, and then the tables tell. Values that don't occur have the rank of the next smaller one that does
typedef struct { int used, shift; uint16_t rank[1 << 16], value[1 << 14]; } VMap;
// The planes of a frame within its bytes: of each the first sample, the bytes from a sample to the next, and from a line to the next. If samples don't have bytes of their own: not bytes, but samples
typedef struct { int64_t at[V_PLANES], line[V_PLANES]; int dx[V_PLANES], wide; VWords w; const VMap *map[V_PLANES]; int aside; } VLayout;       // map: NULL if all values are taken as they are
// aside: so many bits at the bottom of each sample of 16 aren't coded here, since they are noise. All maps leave them out then
static inline int64_t v_aside(const VLayout *l, int64_t bytes) { return l->aside ? (bytes / 2 * l->aside + 7) / 8 : 0; }        // what they take of a frame
static void v_ranks(const VMap *m, uint16_t *restrict s, int n) {
    if (!m) return;
    const int z = m->shift; const uint16_t *restrict r = m->rank;
    if (z >= 0) for (int x = 0; x < n; x++) s[x] = (uint16_t)(s[x] >> z); else for (int x = 0; x < n; x++) s[x] = r[s[x]];
}
static void v_values(const VMap *m, const uint16_t *restrict s, uint16_t *restrict to, int n) {
    const int z = m ? m->shift : 0; const uint16_t *restrict v = z < 0 ? m->value : NULL;
    if (z >= 0) for (int x = 0; x < n; x++) to[x] = (uint16_t)(s[x] << z); else for (int x = 0; x < n; x++) to[x] = v[s[x] & ((1 << 14) - 1)];
}
enum { V_SOME = 768 };                                   // samples at a time: whole words, and as many of each plane, however they take turns
static inline int64_t v_in_bytes(const VLayout *l, int64_t line) { return l->w.some ? line / l->w.some * l->w.bytes : line; }       // `line` counts samples if they don't have bytes of their own
// The c-th sample of a line
static inline int v_sample(const VWords *w, const uint8_t *p, int64_t c) {
    if (w->three) { uint32_t v; memcpy(&v, p + c / 3 * 4, 4); if (w->swap) v = __builtin_bswap32(v); return (int)(v >> w->low >> c % 3 * 10 & 1023); }
    const int bits = w->packed, z = bits - 8, k = bits == 12 ? 2 : 4, j = (int)(c % k);
    if (w->order >= VP_APART) {
        const uint8_t *const g = p + c / k * (k * bits / 8), *const more = g + (w->order == VP_APART ? k : 1); uint32_t v = more[0];
        if (bits == 14) v |= (uint32_t)more[1] << 8 | (uint32_t)more[2] << 16;
        return g[w->order == VP_APART ? j : 2 * j] << z | (int)(v >> z * j & ((1u << z) - 1));
    }
    const int turn = w->order == VP_HIGH2 ? 1 : w->order == VP_HIGH4 || w->order == VP_LOW4 ? 3 : 0, at = (int)(c * bits & 7), last = at + bits > 16; const int64_t i = c * bits >> 3; const uint32_t mask = (1u << bits) - 1;
    const uint32_t a = p[i ^ turn], b = p[(i + 1) ^ turn], d = last ? p[(i + 2) ^ turn] : 0;
    return (int)(w->order == VP_LOW || w->order == VP_LOW4 ? (a | b << 8 | d << 16) >> at & mask : (a << 16 | b << 8 | d) >> (24 - at - bits) & mask);
}
// n samples from the beginning of a group on, and back
static void v_group_in(const VWords *w, const uint8_t *restrict p, int n, uint16_t *restrict x) {
    if (w->three) {
        for (int i = 0; i < n / 3; i++) {
            uint32_t v; memcpy(&v, p + 4 * i, 4);
            if (w->swap) v = __builtin_bswap32(v);
            v >>= w->low;
            x[3 * i] = v & 1023; x[3 * i + 1] = v >> 10 & 1023; x[3 * i + 2] = v >> 20 & 1023;
        }
        return;
    }
    const int bits = w->packed, bytes = n * bits / 8, order = w->order; int i = 0;
    if (order < VP_APART) {
        uint8_t t[V_SOME * 14 / 8]; const uint64_t mask = (1u << bits) - 1;
        if (order == VP_HIGH2) { for (int k = 0; k < bytes / 2; k++) { uint16_t v; memcpy(&v, p + 2 * k, 2); v = __builtin_bswap16(v); memcpy(t + 2 * k, &v, 2); } p = t; }
        else if (order != VP_HIGH && order != VP_LOW) { for (int k = 0; k < bytes / 4; k++) { uint32_t v; memcpy(&v, p + 4 * k, 4); v = __builtin_bswap32(v); memcpy(t + 4 * k, &v, 4); } p = t; }
        const int low = order == VP_LOW || order == VP_LOW4, each = bits / 2;
        for (; i / 4 * each + 8 <= bytes; i += 4) {
            uint64_t v; memcpy(&v, p + i / 4 * each, 8);
            if (low) { x[i] = (uint16_t)(v & mask); x[i + 1] = (uint16_t)(v >> bits & mask); x[i + 2] = (uint16_t)(v >> 2 * bits & mask); x[i + 3] = (uint16_t)(v >> 3 * bits & mask); }
            else { v = __builtin_bswap64(v); x[i] = (uint16_t)(v >> (64 - bits)); x[i + 1] = (uint16_t)(v >> (64 - 2 * bits) & mask); x[i + 2] = (uint16_t)(v >> (64 - 3 * bits) & mask); x[i + 3] = (uint16_t)(v >> (64 - 4 * bits) & mask); }
        }
        const VWords as = {.packed = bits, .order = low ? VP_LOW : VP_HIGH};
        for (; i < n; i++) x[i] = (uint16_t)v_sample(&as, p, i);
        return;
    }
    for (; i < n; i++) x[i] = (uint16_t)v_sample(w, p, i);
}
static void v_group_out(const VWords *w, const uint16_t *restrict x, int n, uint8_t *restrict to) {
    if (w->three) {
        for (int i = 0; i < n / 3; i++) {
            uint32_t v = ((uint32_t)x[3 * i] | (uint32_t)x[3 * i + 1] << 10 | (uint32_t)x[3 * i + 2] << 20) << w->low | w->same;
            if (w->swap) v = __builtin_bswap32(v);
            memcpy(to + 4 * i, &v, 4);
        }
        return;
    }
    const int bits = w->packed, bytes = n * bits / 8, order = w->order; const uint64_t mask = (1u << bits) - 1;
    if (order < VP_APART) {
        uint8_t t[V_SOME * 14 / 8 + 8]; const int low = order == VP_LOW || order == VP_LOW4, each = bits / 2;
        for (int i = 0; i < n; i += 4) {                 // of two samples in 3 bytes there may be an odd number of pairs: then the others are 0
            const uint64_t a = x[i] & mask, b = x[i + 1] & mask, c = i + 2 < n ? x[i + 2] & mask : 0, d = i + 2 < n ? x[i + 3] & mask : 0;
            const uint64_t v = low ? a | b << bits | c << 2 * bits | d << 3 * bits : __builtin_bswap64(a << (64 - bits) | b << (64 - 2 * bits) | c << (64 - 3 * bits) | d << (64 - 4 * bits));
            memcpy(t + i / 4 * each, &v, 8);
        }
        if (order == VP_HIGH2) for (int k = 0; k < bytes / 2; k++) { uint16_t v; memcpy(&v, t + 2 * k, 2); v = __builtin_bswap16(v); memcpy(to + 2 * k, &v, 2); }
        else if (order != VP_HIGH && order != VP_LOW) for (int k = 0; k < bytes / 4; k++) { uint32_t v; memcpy(&v, t + 4 * k, 4); v = __builtin_bswap32(v); memcpy(to + 4 * k, &v, 4); }
        else memcpy(to, t, (size_t)bytes);
        return;
    }
    const int z = bits - 8, k = bits == 12 ? 2 : 4, size = k * bits / 8;
    for (int i = 0; i < n; i += k, to += size) {
        uint32_t v = 0;
        for (int j = 0; j < k; j++) { const uint32_t s = x[i + j] & (uint32_t)mask; to[order == VP_APART ? j : 2 * j] = (uint8_t)(s >> z); v |= (s & ((1u << z) - 1)) << z * j; }
        uint8_t *const more = to + (order == VP_APART ? k : 1);
        more[0] = (uint8_t)v; if (bits == 14) more[1] = (uint8_t)(v >> 8), more[2] = (uint8_t)(v >> 16);
    }
}
// Those of a plane among the V_SOME samples of a line from the c-th on: how many, which of the plane is the first, and where it is
static inline int v_words_some(const VShape *h, const VLayout *l, int k, int c, int *first, int *at) {
    const int dx = l->dx[k], from = (int)l->at[k], a = c > from ? (c - from + dx - 1) / dx : 0; *first = a; *at = from + a * dx - c;
    const int m = *at < V_SOME ? (V_SOME - *at + dx - 1) / dx : 0, left = h->p[k].W - a; return m < left ? m : left > 0 ? left : 0;
}
static void v_words_out(const VShape *h, const VLayout *l, const uint16_t *const *s, uint8_t *to) {        // a line
    const int n = (int)l->line[0];
    uint16_t x[V_SOME] = {0};
    for (int c = 0; c < n; c += V_SOME) {
        for (int k = 0; k < h->planes; k++) {
            int first, at; const int dx = l->dx[k], m = v_words_some(h, l, k, c, &first, &at); if (!m) continue;
            uint16_t a[V_SOME]; uint16_t *restrict b = x + at;
            v_values(l->map[k], s[k] + first, a, m);
            for (int i = 0; i < m; i++) b[i * dx] = a[i];
        }
        v_group_out(&l->w, x, n - c < V_SOME ? n - c : V_SOME, to + v_in_bytes(l, c));
    }
}
static void v_words_in(const VShape *h, const VLayout *l, uint16_t *const *s, const uint8_t *from) {
    const int n = (int)l->line[0];
    uint16_t x[V_SOME];
    for (int c = 0; c < n; c += V_SOME) {
        v_group_in(&l->w, from + v_in_bytes(l, c), n - c < V_SOME ? n - c : V_SOME, x);
        for (int k = 0; k < h->planes; k++) {
            int first, at; const int dx = l->dx[k], m = v_words_some(h, l, k, c, &first, &at); if (!m) continue;
            uint16_t *restrict a = s[k] + first; const uint16_t *restrict b = x + at;
            for (int i = 0; i < m; i++) a[i] = b[i * dx];
            v_ranks(l->map[k], a, m);
        }
    }
}
#include "weave.h"
static void v_put_band(const VShape *h, const VLayout *l, const VFrame *f, int band, uint8_t *to) {
#if VK_WIDE
    const int done = v_weave_band(h, l, f, band, to); if (done == (1 << h->planes) - 1) return;
#else
    const int done = 0;
#endif
    if (l->w.some) {
        for (int y = band * V_BAND; y < (band + 1) * V_BAND && y < h->p[0].H; y++) {
            const uint16_t *s[V_PLANES]; for (int k = 0; k < h->planes; k++) s[k] = f->s[k] + (int64_t)y * h->p[k].st;
            v_words_out(h, l, s, to + v_in_bytes(l, l->line[0]) * y);
        }
        return;
    }
    const int swap = l->w.swap;
    for (int k = 0; k < h->planes; k++) {
        if (done >> k & 1) continue;
        const VPlane *p = &h->p[k]; const VMap *const map = l->map[k]; const int lines = V_BAND >> p->sy, dx = l->dx[k];
        for (int y = band * lines; y < (band + 1) * lines && y < p->H; y++) for (int c = 0, W; c < p->W; c += W) {     // a line, or if its samples aren't as they were, some at a time
            const uint16_t *restrict s = f->s[k] + (int64_t)y * p->st + c; uint8_t *restrict o = to + l->at[k] + y * l->line[k] + (int64_t)c * dx; uint16_t t[V_SOME];
            W = p->W - c;
            if (map || swap) { if (W > V_SOME) W = V_SOME; v_values(map, s, t, W); if (swap) for (int x = 0; x < W; x++) t[x] = __builtin_bswap16(t[x]); s = t; }
            if (l->wide == 2) { if (dx == 2) memcpy(o, s, (size_t)W * 2); else for (int x = 0; x < W; x++) { o[(int64_t)x * dx] = (uint8_t)s[x]; o[(int64_t)x * dx + 1] = (uint8_t)(s[x] >> 8); } }
            else if (dx == 1) for (int x = 0; x < W; x++) o[x] = (uint8_t)s[x];
            else for (int x = 0; x < W; x++) o[(int64_t)x * dx] = (uint8_t)s[x];
        }
    }
}
static void v_get_band(const VShape *h, const VLayout *l, VFrame *f, int band, const uint8_t *from) {
    if (l->w.some) {
        for (int y = band * V_BAND; y < (band + 1) * V_BAND && y < h->p[0].H; y++) {
            uint16_t *s[V_PLANES]; for (int k = 0; k < h->planes; k++) s[k] = f->s[k] + (int64_t)y * h->p[k].st;
            v_words_in(h, l, s, from + v_in_bytes(l, l->line[0]) * y);
            for (int k = 0; k < h->planes; k++) v_ends(s[k], h->p[k].W, V_PAD, h->p[k].st - V_PAD - h->p[k].W);
        }
        return;
    }
    const int swap = l->w.swap;
    for (int k = 0; k < h->planes; k++) {
        const VPlane *p = &h->p[k]; const int lines = V_BAND >> p->sy;
        for (int y = band * lines; y < (band + 1) * lines && y < p->H; y++) {
            uint16_t *restrict s = f->s[k] + (int64_t)y * p->st; const uint8_t *restrict o = from + l->at[k] + y * l->line[k]; const int dx = l->dx[k], W = p->W;
            if (l->wide == 2) { if (dx == 2) memcpy(s, o, (size_t)W * 2); else for (int x = 0; x < W; x++) s[x] = (uint16_t)(o[(int64_t)x * dx] | o[(int64_t)x * dx + 1] << 8); }
            else if (dx == 1) for (int x = 0; x < W; x++) s[x] = o[x];
            else for (int x = 0; x < W; x++) s[x] = o[(int64_t)x * dx];
            if (swap) for (int x = 0; x < W; x++) s[x] = __builtin_bswap16(s[x]);
            v_ranks(l->map[k], s, W);
            v_ends(s, W, V_PAD, p->st - V_PAD - W);
        }
    }
}
// Samples of a frame that came by other ways may have more bits than the video in damaged data. The kernels would each make something else of them
static int v_band_fits(const VShape *h, const VFrame *f, int band) {
    uint32_t any = 0;
    for (int k = 0; k < h->planes; k++) {
        const VPlane *p = &h->p[k]; const int lines = V_BAND >> p->sy;
        for (int y = band * lines; y < (band + 1) * lines && y < p->H; y++) { const uint16_t *restrict s = f->s[k] + (int64_t)y * p->st; uint16_t a = 0; for (int x = 0; x < p->W; x++) a |= s[x]; any |= a; }
    }
    return !(any >> h->bits);
}
// A frame that wasn't packed here, but is known as a whole. The next one looks at errors, so they are those of a simple predictor: the middle one of the samples to the left and above, and
// what the gradient says. Its samples have to be there up to this band.
static void v_given_band(const VShape *h, VFrame *f, int band) {
    for (int k = 0; k < h->planes; k++) {
        const VPlane *p = &h->p[k]; const int lines = V_BAND >> p->sy;
        for (int y = band * lines; y < (band + 1) * lines && y < p->H; y++) {
            const uint16_t *restrict s = f->s[k] + (int64_t)y * p->st, *restrict u = y ? s - p->st : s; int16_t *restrict e = f->e[k] + (int64_t)y * p->st;
            for (int x = 0; x < p->W; x++) {
                const int l = s[x - 1], o = y ? u[x] : l, c = y ? u[x - 1] : l, low = l < o ? l : o, high = l < o ? o : l, g = l + o - c;
                e[x] = (int16_t)((s[x] - (g < low ? low : g > high ? high : g)) * (1 << h->ff));
            }
            v_line_ends(h, f, k, y, 0);
        }
    }
}
static void v_given_side(const VShape *h, VFrame *f) {   // what would have been sent beside its samples
    const size_t units = (size_t)h->uw * (size_t)h->uh;
    f->first = 1;
    f->states = VK_LANES;
    for (int k = 0; k < h->planes; k++) f->sets[k] = 0, f->care[k] = f->shape[k] = 0, memset(f->id[k], VK_IDS / 2, sizeof f->id[k]), memset(f->set[k], 0, units), f->nx[k] = f->ny[k] = 1, f->rounds[k] = 0;
    memset(f->copy, 0, units); memset(f->mv, 0, units * sizeof *f->mv); memset(f->need, 0, (size_t)h->bands * sizeof *f->need);
}
// Who works on what. Each frame counts the bands that are done, what is beside its samples included, and belongs to one thread at a time. A thread only takes a band for which all is there that it
// needs. The first frame that isn't complete always has one, however far its vectors reach, so the threads never wait for each other in a circle.
typedef struct { int frames, bands, ring, lag, group, first, *done, *busy; const VFrame *f; } VWave;
static int v_take(VWave *w, int *band) {                  // a frame and its next band, for this thread; -1 if there is none now, -2 if all is done
    int old = __atomic_load_n(&w->first, __ATOMIC_ACQUIRE);
    while (old < w->frames && __atomic_load_n(&w->done[old], __ATOMIC_ACQUIRE) > w->bands) if (__atomic_compare_exchange_n(&w->first, &old, old + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) old++;
    if (old == w->frames) return -2;
    const int end = old + w->ring - 1 < w->frames ? old + w->ring - 1 : w->frames;       // the place of the next one is still in use
    for (int64_t had = -1;;) {                           // the one that is the furthest behind in the wave: band r of frame t has its turn at t lag + r
        int64_t least = INT64_MAX; int t = -1;
        for (int i = old; i < end; i++) {
            const int d = __atomic_load_n(&w->done[i], __ATOMIC_RELAXED); const int64_t turn = ((int64_t)i * w->lag + d) * w->ring + (i - old);
            if (d <= w->bands && turn > had && turn < least && !__atomic_load_n(&w->busy[i], __ATOMIC_RELAXED)) least = turn, t = i;
        }
        if (t < 0) return -1;
        had = least;
        if (__atomic_exchange_n(&w->busy[t], 1, __ATOMIC_ACQUIRE)) continue;
        const int r = __atomic_load_n(&w->done[t], __ATOMIC_RELAXED) - 1, before = t ? __atomic_load_n(&w->done[t - 1], __ATOMIC_ACQUIRE) : 0;
        if (r < 0 ? !t || before >= 1 : r < w->bands && (t % w->group == 0 || before >= w->f[t % w->ring].need[r] + 2)) { *band = r; return t; }
        __atomic_store_n(&w->busy[t], 0, __ATOMIC_RELEASE);
    }
}
static void v_done(VWave *w, int t, int band) { __atomic_store_n(&w->done[t], band + 2, __ATOMIC_RELEASE); __atomic_store_n(&w->busy[t], 0, __ATOMIC_RELEASE); }
#ifndef V_LAG
#define V_LAG 2                                          // (tests set it to 1, so that bands wait for each other more often)
#endif
// How far each frame is behind the one before it, in bands, so that there is work for all threads; and how many frames are held for that
static int v_lag(const VShape *h, int threads) { const int l = (h->bands + threads - 1) / threads; return threads < 2 ? h->bands : V_LAG < 2 || l < V_LAG ? V_LAG : l; }
static int v_ring(const VShape *h, int threads) { return threads < 2 ? 2 : h->bands / v_lag(h, threads) + 2; }
enum { V_FRAME = 96 << 10, V_PLACED = 150 << 10, V_ROUNDED = 372 << 10, V_TABLED = 692 << 10 };      // what a frame takes beside its samples, what each of its planes takes by places, for those nearby and for those around in others, and the tables of a thread. Fixed, as they decide which films are refused, whatever is added to them
_Static_assert(sizeof(VFrame) <= V_FRAME && sizeof(VPlaces) <= V_PLACED && sizeof(VRound) <= V_ROUNDED && sizeof(VTables) + 64 <= V_TABLED, "they have to grow, which changes the format");
static int64_t v_placed(const VShape *h) { int64_t n = 0; for (int k = 0; k < h->planes; k++) n += (int64_t)V_PLACED + (v_rounds(h, k) ? (int64_t)V_ROUNDED : 0); return n; }
static int64_t v_holds(const VShape *h, int threads) { return v_ring(h, threads) * (v_frame_size(h) + (int64_t)V_FRAME + v_placed(h)) + threads * (v_room_size(h) + (int64_t)V_TABLED); }        // bytes that decoding takes beside what goes in and out
// frames of it, in groups that start afresh. from[t]: where frame t is within `to`. at[t]: where its data are within `in`, at[frames]: the end. given[t]: it is there already. 0 if they are damaged
static int v_decode(const uint8_t *in, const int64_t *at, const VShape *h, const VLayout *l, int frames, int group, uint8_t *to, const int64_t *from, const uint8_t *given, int threads) {
    v_ready();
    const int bands = h->bands, ring = v_ring(h, threads);
    VFrame *const f = got(calloc((size_t)ring, sizeof *f)); VRoom *const room = got(calloc((size_t)threads, sizeof *room));
    int *const done = got(calloc((size_t)frames * 2, sizeof *done));
    VWave wave = {frames, bands, ring, v_lag(h, threads), group, 0, done, done + frames, f};
    for (int i = 0; i < ring; i++) v_frame_new(h, &f[i]);
    for (int i = 0; i < threads; i++) v_room_new(h, &room[i]), v_room_by(&room[i]);
    VSide side;
    int bad = 0;
#pragma omp parallel num_threads(threads) if (threads > 1)
    for (int idle = 0;;) {
        VRoom *const m = &room[omp_get_thread_num()];
        int band; const int t = v_take(&wave, &band);
        if (t == -2) break;
        if (t < 0) { if (++idle > 200) sched_yield(); else __builtin_ia32_pause(); continue; }
        idle = 0;
        VFrame *const now = &f[t % ring]; const VFrame *const was = t % group ? &f[(t - 1) % ring] : NULL;
        const uint8_t *const data = in + at[t], *const end = in + at[t + 1];
        if (band < 0) {
            if (!was) v_side_new(&side);
            if (given[t]) v_given_side(h, now);
            else if (!__atomic_load_n(&bad, __ATOMIC_RELAXED)) {
                jmp_buf leave, *const outer = g_fault;
                g_fault = &leave;
                if (!setjmp(leave)) {
                    uint32_t n;
                    must(end - data >= 4); memcpy(&n, data, 4); must(n <= end - data - 4);
                    Coder c; coder_init_dec(&c, data + 4, n);
                    now->first = !was;
                    v_side(&c, h, now, was, &side);
                    v_pairs(h, now);
                    const uint8_t *q = data + 4 + n;
                    must(end - q >= 4 * now->states);
                    for (int i = 0; i < now->states; i++, q += 4) memcpy(&now->xl[i], q, 2), memcpy(&now->xh[i], q + 2, 2);
                    now->in = q; now->end = end; now->in_tail = now->bad = 0;
                } else __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                g_fault = outer;
            }
        } else {
            if (given[t]) {
                v_get_band(h, l, now, band, to + from[t]);
                if (!v_band_fits(h, now, band)) __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                v_given_band(h, now, band);
            }
            else if (!__atomic_load_n(&bad, __ATOMIC_RELAXED)) {
                for (int k = 0; k < h->planes; k++) { VBandOf a; v_band(&a, h, now, was, m, k, band); if (a.y0 < a.H) v_band_dec(&a); k += a.planes - 1; }
                if (band == bands - 1) {                 // all of it has to be used up, and to end where the packer began
                    int ok = !now->bad && now->in == now->end;
                    for (int i = 0; i < now->states; i++) ok &= now->xh[i] == 1 && now->xl[i] == 0;
                    if (!ok) __atomic_store_n(&bad, 1, __ATOMIC_RELAXED);
                }
                v_put_band(h, l, now, band, to + from[t]);
            }
        }
        v_done(&wave, t, band);
    }
    for (int i = 0; i < ring; i++) v_frame_free(&f[i]);
    for (int i = 0; i < threads; i++) v_room_free(&room[i]);
    free(f); free(room); free(done);
    return !bad;
}
#pragma GCC pop_options
