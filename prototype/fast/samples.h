// Samples that don't have bytes of their own. Capture cards write three of 10 bits into a word of 32 (v210, r210, v410; scanners of film do so, too), and hardware puts those of 10 or 12 bits into the upper
// part of 16 (P010). What tells is that some bits of every such word are always the same, wherever one looks, and that the others change. No header is needed for that, nor where the first word begins.
//
// Then the upper 8 bits of all samples make a copy in which frames.h finds the frames as in any other video. Sound between them may have any length, so words may begin at another place after it: the copy is
// made of runs, within which all words keep to it.
#pragma once
#include "frames.h"
#include "mosaic.h"

typedef struct { int size; uint32_t mask, same; VWords w; int top, fine; } VsForm;      // size: bytes of a word, 0 if it's none. mask: the bits that are always as in `same`, as four bytes are read. top: the bits of a sample, those below it included. fine: nearly all samples have so many fewer
enum { VS_SPOTS = 96, VS_WORDS = 15, VS_RUN = 4096, VS_NEAR = 180 };

static inline uint32_t vs_at(const uint8_t *p) { uint32_t w; memcpy(&w, p, 4); return w; }
static inline int vs_ones(uint32_t v) { return __builtin_popcount(v); }
// How much n values differ from those 1, 2, 3 or 4 before, whichever is least
static int64_t vs_rough(const int *v, int n) {
    int64_t best = INT64_MAX;
    for (int d = 1; d < 5; d++) { int64_t s = 0; for (int i = 4; i < n; i++) s += abs(v[i] - v[i - d]); if (s < best) best = s; }
    return best;
}
// Three samples in a word? One byte in four has two bits at its upper or lower end that are always the same, and for most spots only one of the four does. (Dark pictures of 8 bits have such bits in all four, samples
// of 16 bits in two.) Which way round the word is, the samples tell: each has bits of two bytes, and only together do these change little from one sample to the next
static VsForm vs_three(const uint8_t *in, int64_t n) {
    static const uint32_t masks[4] = {3u << 30, 3u << 30, 3, 3};              // form: 1: the high byte comes first; 2: the two bits are the lowest
    int many[4][5] = {{0}}, value[4][4] = {{0}}, ones[4][32] = {{0}}, zeros[4][32] = {{0}}, spots = 0, best = -1, is[4] = {0}; int64_t rough[4] = {0}; uint64_t at = 0;
    for (int k = 0; k < (spots < VS_SPOTS / 4 ? 16 * VS_SPOTS : VS_SPOTS); k++) {       // more of them if most of a page is blank
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (int64_t)((unsigned __int128)at * (uint64_t)(n - 128) >> 64);
        uint32_t o[4] = {0}, a[4] = {~0u, ~0u, ~0u, ~0u};
        for (int c = 0; c < 4; c++) for (int i = 0; i < VS_WORDS; i++) { const uint32_t w = vs_at(p + c + 4 * i); o[c] |= w; a[c] &= w; }
        if (vs_ones(o[0] ^ a[0]) < 12) continue;         // one color, or nearly
        spots++;
        for (int f = 0; f < 4; f++) {
            int c_ = 0, one = 0; uint32_t x = 0, y = 0;
            for (int c = 0; c < 4; c++) {
                const uint32_t x_ = f & 1 ? __builtin_bswap32(o[c]) : o[c], y_ = f & 1 ? __builtin_bswap32(a[c]) : a[c];
                if (!((x_ ^ y_) & masks[f])) c_++, one = c, x = x_, y = y_;
            }
            many[f][c_]++;
            if (c_ != 1) continue;
            value[f][(x & masks[f]) >> (f & 2 ? 0 : 30)]++;
            for (int b = 0; b < 32; b++) ones[f][b] += x >> b & 1, zeros[f][b] += !(y >> b & 1);
            int v[3 * VS_WORDS];
            for (int i = 0; i < VS_WORDS; i++) { uint32_t w = vs_at(p + one + 4 * i); if (f & 1) w = __builtin_bswap32(w); w >>= f & 2; for (int j = 0; j < 3; j++) v[3 * i + j] = (int)(w >> 10 * j & 1023); }
            rough[f] += vs_rough(v, 3 * VS_WORDS);
        }
    }
    for (int f = 0; f < 4; f++) {
        const int one = many[f][1], low = f & 2; int v = 0, ok = one >= 8 && one * 8 >= spots && many[f][0] * 4 <= spots;
        for (int i = 1; i < 4; i++) if (value[f][i] > value[f][v]) v = i;
        ok = ok && value[f][v] * 8 >= one * 7;
        for (int i = 0; i < 3 && ok; i++) {              // in each of the three most bits change, else these are numbers that don't get large
            int free = 0; for (int b = low + 10 * i; b < low + 10 * i + 10; b++) free += (ones[f][b] < zeros[f][b] ? ones[f][b] : zeros[f][b]) * 24 >= one;
            ok = free >= 8;
        }
        if (!ok) continue;
        is[f] = v;                                       // the one that fewer spots speak against, and of two such ones the smoother one
        const int less = best < 0 ? 9 : many[best][0] - many[f][0];
        if (less > 1 || (less >= -1 && (double)rough[f] / one < (double)rough[best] / many[best][1])) best = f;
    }
    if (best < 0) return (VsForm){0};
    const int swap = best & 1, low = best & 2; const uint32_t same = (uint32_t)is[best] << (low ? 0 : 30);
    return (VsForm){4, swap ? __builtin_bswap32(masks[best]) : masks[best], swap ? __builtin_bswap32(same) : same, {.three = 1, .swap = swap, .low = low, .same = same, .some = 3, .bytes = 4}, 10};
}
// Samples that use all 16 bits: one byte of each pair is noise then, and the other one changes little from sample to sample. Which one is noise, or -1 if that can't be told? n: samples
enum { VS_FULL = 16 };
static int vs_noise(const uint8_t *p, int n, int64_t rough[2]) {
    int v[256]; for (int odd = 0; odd < 2; odd++) { for (int i = 0; i < n; i++) v[i] = p[2 * i + odd]; rough[odd] = vs_rough(v, n); }
    const int is = rough[1] > rough[0]; return rough[is] >= 48 * (n - 4) && rough[!is] * 3 < rough[is] ? is : -1;          // (between random bytes it's 85)
}
// Which byte of each pair is the low one? That with more bits that are always 0 at the bottom, or if the high ones are always small, the other one. seen: is there enough to say so?
static int vs_lower(const uint8_t *p, int bits, int *zeros, int *seen) {
    if (bits == VS_FULL) { int64_t rough[2]; const int is = vs_noise(p, 2 * VS_WORDS, rough); *zeros = 0; *seen = is >= 0; return is > 0; }
    uint32_t o[2] = {0}, a[2] = {255, 255}, sum[2] = {0};
    for (int i = 0; i < 4 * VS_WORDS; i++) o[i & 1] |= p[i], a[i & 1] &= p[i], sum[i & 1] += p[i];
    const int z0 = o[0] ? __builtin_ctz(o[0]) : 8, z1 = o[1] ? __builtin_ctz(o[1]) : 8, is = bits ? sum[1] >= sum[0] : z1 > z0;
    *zeros = is ? z1 : z0;
    *seen = vs_ones(o[0] ^ a[0]) + vs_ones(o[1] ^ a[1]) >= 6;
    return is;
}
// Does the high byte of a sample come before the low one? Where a high byte is less than those around it, its low byte is more likely to be large: the sample is close to the others then. Which of the two bytes
// beside a low one goes with it more? (Seen even if the picture has as much grain as a step of the high byte.) Samples of other kinds may lie between them, with other values, so only those a multiple of 4 apart
// are looked at together
// -> -1 if that isn't clear
static int vs_swapped(const uint8_t *in, int64_t n, int bits) {
    enum { SPOTS = 128, LONG = 2 * VS_WORDS };
    double both[2][5] = {{0}}, square[2][5] = {{0}}, most[2] = {0}; uint64_t at = 0;
    for (int tries = 0; tries < 192; tries++) {              // until it's clear
        for (int k = 0; k < SPOTS; k++) {
            at += 0x9E3779B97F4A7C15u;
            const uint8_t *const p = in + 2 + (int64_t)((unsigned __int128)at * (uint64_t)(n - 128) >> 64); int z, seen; const int is = vs_lower(p, bits, &z, &seen);
            if (!seen) continue;
            for (int s = 0; s < 2; s++) for (int lag = 1; lag < 5; lag++) for (int kind = 0; kind < 4; kind++) {
                int a = 0, less = 0, lows = 0, sq = 0, m = 0;
                for (int i = lag + kind; i < LONG - lag; i += 4) {
                    const uint8_t *const l = p + is + 2 * i, *const h = l + (s ? -1 : 1); const int d = h[-2 * lag] + h[2 * lag] - 2 * h[0];
                    if (d >= -4 && d <= 4) a += d * l[0], less += d, lows += l[0], sq += d * d, m++;
                }
                if (m > 1) both[s][lag] += a - (double)less * lows / m, square[s][lag] += sq - (double)less * less / m;
            }
        }
        most[0] = most[1] = 0;                           // where nothing goes together, these are about as large as low bytes are apart, 70 or so, however many there are
        for (int s = 0; s < 2; s++) for (int lag = 1; lag < 5; lag++) { const double is = square[s][lag] > 0 ? both[s][lag] / sqrt(square[s][lag]) : 0; if (is > most[s]) most[s] = is; }
        if (fabs(most[1] - most[0]) > 500) break;
    }
    VF_SAY("a low byte goes with the high one after it by %.0f, with that before it by %.0f\n", most[0], most[1]);
    if (bits == VS_FULL && fabs(most[1] - most[0]) < 300) {      // under so much noise it can't be told, and costs nothing either way. But most samples begin at even places
        int odd = 0;
        for (int k = 0; k < SPOTS; k++) { at += 0x9E3779B97F4A7C15u; int64_t rough[2]; const int is = vs_noise(in + ((int64_t)((unsigned __int128)at * (uint64_t)(n - 128) >> 64) & ~1), LONG, rough); odd += is < 0 ? 0 : is ? 1 : -1; }
        return odd > 0;
    }
    return bits && bits < VS_FULL && fabs(most[1] - most[0]) < 300 ? -1 : most[1] > most[0];
}
// How many bits are 0 at the bottom of the samples in nearly all of the data in which two are? Colors may have more bits than the first plane, and be rare. Reads all of it
static int vs_low(const uint8_t *in, int64_t n) {
    enum { LONG = 4096 };
    int64_t many[18] = {0}; int low = 8;                     // for low bytes at even places, and for those at odd ones
#pragma omp parallel for num_threads(g_threads) schedule(static) reduction(+ : many) if (n > 1 << 24)
    for (int64_t x = 0; x < n / LONG; x++) {
        uint32_t o = 0; for (int i = 0; i < LONG / 4; i++) o |= vs_at(in + x * LONG + 4 * i);
        o |= o >> 16;
        for (int odd = 0; odd < 2; odd++, o >>= 8) for (int l = o & 255 ? __builtin_ctz(o & 255) : 8; l > 1; l--) many[9 * odd + l]++;
    }
    const int64_t *const m = many[11] > many[2] ? many + 9 : many;
    while (low > 2 && m[low] * 64 < m[2] * 63) low--;
    VF_SAY("bits that are 0 at the bottom: 8 in %lld of %lld pieces, 6 in %lld, 4 in %lld\n", (long long)m[8], (long long)m[2], (long long)m[6], (long long)m[4]);
    return low;
}
static VsForm vs_dark(const uint8_t *in, int64_t n, VsRun **out, int64_t *runs);
// Samples of 16 bits that are 0 at the bottom, or whose high byte comes first? (Those of at most 14 bits with the low one first are found as they are)
static VsForm vs_two(const uint8_t *in, int64_t n) {
    int zeros = 0, spots = 0, low = 0, bare[2] = {0}, other = 0; uint32_t any[2] = {0}; uint64_t at = 0;
    const int wide = vf_wide(in, n), bits = wide > 8 ? wide : 0;    // always small high bytes. (If one of both is always 0, it may be the low one)
    for (int k = 0; k < VS_SPOTS; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + 2 + (int64_t)((unsigned __int128)at * (uint64_t)(n - 128) >> 64);
        int z, seen; const int is = vs_lower(p, bits, &z, &seen);
        if (!wide) { uint8_t o[2] = {0}, a[2] = {255, 255}; for (int i = 0; i < 4 * VS_WORDS; i++) o[i & 1] |= p[i], a[i & 1] &= p[i]; if (o[0] != a[0] || o[1] != a[1]) { if (!o[0] != !o[1]) bare[((p - in) & 1) ^ !o[1]]++; else other++; } }
        if (!seen && (wide != 8 || z < 8)) continue;         // (a byte that is always 0 tells enough)
        spots++; zeros += z >= 2;
        if (z >= 2 || bits) for (int i = 0; i < 4 * VS_WORDS; i++) any[(i & 1) != is] |= p[i];
    }
    // In the dark, one of the two is always 0 and the other one small, which isn't seen above
    if (bare[0] + bare[1] >= 16 && other * 7 <= bare[0] + bare[1]) { VF_SAY("one byte of two is 0: at even places in %d spots, at odd ones in %d, in %d not\n", bare[0], bare[1], other); return (VsForm){2, bare[0] > bare[1] ? 0x00FF00FF : 0xFF00FF00, 0, {0}, 8}; }
    if (spots < 16) return (VsForm){0};
    if (zeros * 8 >= spots * 7) low = vs_low(in, n);
    const int top = any[1] ? 8 + ilog2u(any[1]) : any[0] ? ilog2u(any[0]) : 0;
    if (top < 8 || (!bits && low < 2)) return (VsForm){0};
    int swap = low < 8 ? vs_swapped(in, n, bits) : 0;        // if the low byte is always 0, that can't be told
    if (swap < 0) { VsRun *run; int64_t runs; swap = vs_dark(in, n, &run, &runs).w.swap; free(run); }
    if (!swap && (bits || top <= 14)) return (VsForm){0};
    const uint32_t m = low ? (1u << low) - 1 : 0, h = bits ? 0xC000 : 0, w = m | h;
    return (VsForm){2, (swap ? (uint32_t)__builtin_bswap16((uint16_t)w) : w) * 0x10001u, 0, {.swap = swap}, bits ? 14 : 16};
}
static VsForm vs_full(const uint8_t *in, int64_t n) {
    enum { LONG = 64 };
    int spots = 0, noise = 0, no = 0, high = 0; uint64_t at = 0;
    for (int k = 0; k < VS_SPOTS; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (int64_t)((unsigned __int128)at * (uint64_t)(n - 2 * LONG) >> 64); int64_t rough[2]; const int is = vs_noise(p, LONG, rough);
        if (is < 0 && rough[0] < 8 * (LONG - 4) && rough[1] < 8 * (LONG - 4)) continue;       // one color, or nearly
        // Where the one that changes little does so by more than 1 at a time, the other one has to be noise. That isn't so for two kinds of samples in turn, as in YUYV
        const int64_t less = rough[0] < rough[1] ? rough[0] : rough[1];
        spots++; noise += is >= 0; no += is < 0 && less > (LONG - 4) * 3 / 2;
        if (is >= 0) for (int i = !is; i < 2 * LONG; i += 2) high |= p[i];
    }
    VF_SAY("one byte of two is noise in %d of %d places, and can't be in %d\n", noise, spots, no);
    if (noise < 16 || noise * 4 < spots || no * 16 > spots || !(high >> 6)) return (VsForm){0};       // samples of 14 bits and less were looked for already
    return (VsForm){2, 0, 0, {.swap = vs_swapped(in, n, VS_FULL)}, 16};
}
// Samples of 10, 12 or 14 bits without gaps between them? Of the bytes of a group some hold the upper bits of a sample and change little from group to group, and others are noise. Which these are repeats after 3, 5 or
// 7 bytes, or in words of 2 or 4 after 2 or 4 times as many, and not after 8. That refuses nearly all other data. Then it's the order of bits in which samples are the most like those before them, wherever groups begin
static double vs_order(const uint8_t *in, int64_t n, int bits, int order, const int64_t *place, int spots, int slight) {       // how unlike they are, from 0 to 1, or if small differences are to count as much as large ones, how many bits that takes. place: where to look, or NULL
    enum { LONG = 48 };
    const VWords w = v_packed(bits, order); double sum = 0; uint64_t at = 0;
    for (int k = 0; k < spots; k++) {
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (place ? place[k] : (int64_t)((unsigned __int128)at * (uint64_t)(n - VS_NEAR) >> 64)); int64_t least = INT64_MAX;
        for (int o = 0; o < w.bytes; o++) { uint16_t x[LONG]; int v[LONG]; v_group_in(&w, p + o, LONG, x); for (int i = 0; i < LONG; i++) v[i] = x[i]; const int64_t r = vs_rough(v, LONG); if (r < least) least = r; }
        sum += slight ? log2((double)(least + 1)) : (double)least / ((LONG - 4) << bits);
    }
    return sum / spots;
}
// In groups of P bytes, are `some` of these noise from group to group, and `some` others much more alike?
static inline int vs_period(const uint8_t *p, const int P, const int times, const int some) {
    uint16_t s[28] = {0}; int least = 1 << 16, most = 0, high = 0, low = 0;
    for (int t = 0; t < times; t++) for (int i = 0; i < P; i++) s[i] = (uint16_t)(s[i] + abs(p[t * P + i] - p[(t + 1) * P + i]));
    for (int i = 0; i < P; i++) { if (s[i] < least) least = s[i]; if (s[i] > most) most = s[i]; }
    if (most < 56 * times || 4 * least >= most) return 0;    // tells enough for nearly all data
    for (int i = 1; i < P; i++) { int j = i; const uint16_t x = s[i]; for (; j && s[j - 1] > x; j--) s[j] = s[j - 1]; s[j] = x; }
    for (int i = 0; i < some; i++) low += s[i], high += s[P - 1 - i];
    return high >= 56 * times * some && low * 4 < high;      // noise: 85 for each
}
static VsForm vs_packed(const uint8_t *in, int64_t n) {
    enum { SOME = VS_SPOTS / 4 };
    int spots = 0, like[4] = {0}, bits = 0, best = 0; double least = 1, next = 1; uint64_t at = 0; int64_t place[3][SOME];
    for (int k = 0; k < (spots < 32 ? 4 : 1) * VS_SPOTS; k++) {        // where a picture has little grain, few places tell
        at += 0x9E3779B97F4A7C15u;
        const uint8_t *const p = in + (int64_t)((unsigned __int128)at * (uint64_t)(n - VS_NEAR) >> 64);
        const int is[4] = {vs_period(p, 20, 7, 4), vs_period(p, 12, 11, 4), vs_period(p, 28, 5, 4), vs_period(p, 8, 16, 2)};          // for 10, 12 and 14 bits, and for samples of whole bytes
        spots += is[0] | is[1] | is[2] | is[3];
        for (int f = 0; f < 3; f++) if (is[f] && !is[3]) { if (like[f] < SOME) place[f][like[f]] = p - in; like[f]++; }
    }
    VF_SAY("without gaps: 10 bits in %d of %d places, 12 in %d, 14 in %d\n", like[0], spots, like[1], like[2]);
    for (int f = 0; f < 3; f++) for (int order = 0; order < VP_ORDERS && like[f] >= 16 && like[f] * 2 >= spots; order++) {
        if (order == VP_MIDDLE && f != 1) continue;
        const double is = vs_order(in, n, 10 + 2 * f, order, place[f], like[f] < SOME ? like[f] : SOME, 0);      // where that was seen: elsewhere may be other data
        VF_SAY("   %d bits, order %d: %.4f\n", 10 + 2 * f, order, is);
        const int twin = order == VP_MIDDLE && best == VP_APART;                   // nearly the same: one is the other with the lower bits of its neighbor
        if (is < least) { if (!twin) next = least; least = is; bits = 10 + 2 * f; best = order; } else if (is < next && !twin) next = is;
    }
    if (least > 0.06 || least * 3.2 > next) return (VsForm){0};     // text and programs are up to 2.1 times as smooth in one order as in others, and pictures 5 to 16 times, or 3.5 if they are full of grain
    if (best >= VP_APART && bits == 12) best = vs_order(in, n, 12, VP_APART, NULL, 16 * VS_SPOTS, 1) <= vs_order(in, n, 12, VP_MIDDLE, NULL, 16 * VS_SPOTS, 1) ? VP_APART : VP_MIDDLE;
    const VWords w = v_packed(bits, best);
    return (VsForm){w.bytes, 0, 0, w, bits};
}
// Where groups begin may change from frame to frame, too, by what lies between them. As above: the bytes with the upper bits of samples tell it, for pieces of 512 bytes
static int64_t vs_phases(const uint8_t *in, int64_t n, const VsForm *f, VsRun **out) {
    enum { LONG = 512, PRICE = 4 * 85 * LONG / 5 };
    const int P = f->size, some = f->w.some, bits = f->w.packed, order = f->w.order, low = order == VP_LOW || order == VP_LOW4, turn = order == VP_HIGH2 ? 1 : order == VP_HIGH4 || order == VP_LOW4 ? 3 : 0; int top[16], tops = 0;      // the bytes of a group that hold the upper 8 bits of a sample
    for (int i = 0; i < some; i++) if (order >= VP_APART) top[tops++] = order == VP_APART ? i : 2 * i; else if ((i + low) * bits % 8 == 0) top[tops++] = ((i + low) * bits / 8 - low) ^ turn;
    const int64_t m = (n - P) / LONG; uint32_t *const change = got(malloc((size_t)(m + 1) * sizeof *change)); uint8_t *const by = got(malloc((size_t)m + 1)); int64_t cost[28] = {0}, runs = 0;      // for each piece: which kinds are better reached from another one, and from which
    for (int64_t k = 0; k < m; k++) {
        const uint8_t *const p = in + LONG * k; uint32_t s[28] = {0}, turned = 0; int had = 0;
        for (int i = 0, c = (int)(LONG * k % P); i < LONG; i++) { s[c] += (uint32_t)abs(p[i] - p[i + P]); if (++c == P) c = 0; }
        for (int c = 1; c < P; c++) if (cost[c] < cost[had]) had = c;
        const int64_t other = cost[had] + PRICE;
        for (int c = 0; c < P; c++) {                        // groups that begin at places c, c + P, ...
            if (other < cost[c]) cost[c] = other, turned |= 1u << c;
            for (int j = 0; j < tops; j++) cost[c] += s[(c + top[j]) % P];
        }
        change[k] = turned; by[k] = (uint8_t)had;
    }
    int kind = 0; for (int c = 1; c < P; c++) if (cost[c] < cost[kind]) kind = c;
    const int last = kind;
    for (int64_t k = m; k-- > 0;) { const int is = kind; if (change[k] >> kind & 1) kind = by[k]; by[k] = (uint8_t)is; }
    free(change);
    VsRun *run = NULL; int64_t room = 0;
    for (int64_t k = 0; k < m; k++) {
        if (k && by[k] == by[k - 1]) continue;
        if (runs == room) run = got(realloc(run, (size_t)(room = 2 * room + 64) * sizeof *run));
        run[runs++] = (VsRun){LONG * k + (by[k] - LONG * k % P + P) % P, 0, 0};
    }
    if (!runs) run = got(malloc(sizeof *run)), run[runs++] = (VsRun){last, 0, 0};
    for (int64_t i = 0; i < runs; i++) { const int64_t end = i + 1 < runs ? run[i + 1].from : n; run[i].bytes = end > run[i].from ? (end - run[i].from) / P * P : 0; }
    free(by); *out = run;
    return runs;
}
// Samples of 16 bits may begin at even places in some frames and at odd ones in others, if what lies between them has an odd length. Runs of either kind: which byte of each pair is noise tells it, for pieces of 512 bytes.
// To change from one kind to the other has a price, since single pieces may look like the wrong one
static int64_t vs_turns(const uint8_t *in, int64_t n, const VsForm *f, VsRun **out) {
    enum { LONG = 256, PRICE = 6 * 85 * LONG };
    const int64_t m = n / (2 * LONG); uint8_t *const by = got(malloc((size_t)m + 1)); int64_t cost[2] = {0, 0}, runs = 0;      // by: for both kinds, where the least way to it came from
    for (int64_t k = 0; k < m; k++) {
        const uint8_t *const p = in + 2 * LONG * k; int64_t rough[2];
        for (int odd = 0; odd < 2; odd++) {              // by the best of four distances, as vs_rough()
            uint32_t best = UINT32_MAX;
            for (int d = 1; d < 5; d++) { uint32_t a = 0; for (int i = 0; i < LONG - 4; i++) { const int x = p[2 * i + odd] - p[2 * (i + d) + odd]; a += (uint32_t)(x < 0 ? -x : x); } if (a < best) best = a; }
            rough[odd] = best;
        }
        const int to0 = cost[1] + PRICE < cost[0], to1 = cost[0] + PRICE < cost[1]; const int64_t a = to0 ? cost[1] + PRICE : cost[0], b = to1 ? cost[0] + PRICE : cost[1];
        by[k] = (uint8_t)(to0 | to1 << 1); cost[0] = a + rough[0]; cost[1] = b + rough[1];       // kind 0: the bytes at even places change little
    }
    int kind = cost[1] < cost[0]; const int last = kind;
    for (int64_t k = m; k-- > 0;) { const int is = kind; kind ^= by[k] >> kind & 1; by[k] = (uint8_t)is; }
    VsRun *run = NULL; int64_t room = 0;
    for (int64_t k = 0; k < m; k++) {
        if (k && by[k] == by[k - 1]) continue;
        if (runs == room) run = got(realloc(run, (size_t)(room = 2 * room + 64) * sizeof *run));
        run[runs++] = (VsRun){2 * LONG * k + (by[k] ^ !f->w.swap), 0, 0};           // a sample begins with the byte that changes little, or right before it
    }
    if (!runs) run = got(malloc(sizeof *run)), run[runs++] = (VsRun){last ^ !f->w.swap, 0, 0};
    for (int64_t i = 0; i < runs; i++) run[i].bytes = ((i + 1 < runs ? run[i + 1].from : n) - run[i].from) / 2 * 2;
    free(by); *out = run;
    return runs;
}
// How many bits nearly all samples have. A bright spot may have more, and what lies between frames, too. one: how many samples of a hundred may have more
static int vs_top(const uint8_t *in, const VsRun *run, int64_t runs, const VsForm *f, int one) {
    int64_t many[9] = {0}, all = 0; uint64_t at = 0; int top = 8;
    for (int k = 0; k < 1 << 14; k++) {
        at += 0x9E3779B97F4A7C15u;
        const VsRun *const r = &run[(int64_t)((unsigned __int128)at * (uint64_t)runs >> 64)]; if (r->bytes < 4096) continue;
        const int64_t i = (int64_t)((unsigned __int128)(at * 0x5851F42D4C957F2Du) * (uint64_t)(r->bytes / f->size) >> 64) * f->size; const int h = f->w.packed ? v_sample(&f->w, in + r->from + i, k % f->w.some) >> 8 : in[r->from + i + !f->w.swap];
        many[h ? ilog2u((uint32_t)h) : 0]++; all++;
    }
    for (; top > 0 && many[top] * 100 < all * one; top--) many[top - 1] += many[top];
    return 8 + top;
}
static VsForm vs_look(const uint8_t *in, int64_t n) {        // takes some microseconds
    if (n < VF_SMALLEST) return (VsForm){0};
    const VsForm f = vs_three(in, n);
    return f.size ? f : vs_two(in, n);
}
// How many bytes from p on keep to it
static int64_t vs_far(const uint8_t *p, int64_t n, uint32_t mask, uint32_t same) {
    int64_t i = 0;
    for (; i + 256 <= n; i += 256) { uint32_t bad = 0; for (int j = 0; j < 64; j++) bad |= (vs_at(p + i + 4 * j) ^ same) & mask; if (bad) break; }
    while (i + 4 <= n && !((vs_at(p + i) ^ same) & mask)) i += 4;
    return i;
}
// Do some longer pieces keep to it, too? It takes long to find all runs if there are none
static int vs_likely(const uint8_t *in, int64_t n, const VsForm *f) {
    enum { PIECES = 32, LONG = 1024 };
    int c = 0; uint64_t at = 0;
    for (int k = 0; k < PIECES; k++) {
        at += 0x9E3779B97F4A7C15u;
        const int64_t p = (int64_t)((unsigned __int128)at * (uint64_t)(n - LONG - 8) >> 64); int is = 0;
        for (int o = 0; o < f->size && !is; o++) is = vs_far(in + p + o, LONG, f->mask, f->same) >= LONG - 4;
        c += is;
    }
    return c * 4 >= PIECES;
}
// Its runs. Returns how many
static int64_t vs_runs(const uint8_t *in, int64_t n, const VsForm *f, VsRun **out) {
    enum { FAR = 8 };
    const int step = f->size; int64_t next[4] = {0, 1, 2, 3}, runs = 0, room = 0; VsRun *run = NULL;
    for (;;) {
        int c = 0; for (int i = 1; i < step; i++) if (next[i] < next[c]) c = i;
        const int64_t a = next[c];
        if (a + VS_RUN > n) break;
        int64_t far = vs_far(in + a, n - a, f->mask, f->same);
        if (far < VS_RUN) {                              // none that begins before that is any longer
            const uint32_t bad = (vs_at(in + a + far) ^ f->same) & f->mask;
            next[c] = a + far + (step == 2 && !(bad >> 16) ? 2 : 4);
            continue;
        }
        if (step == 2 && a + far + 2 <= n && !(((uint32_t)(in[a + far] | in[a + far + 1] << 8) ^ f->same) & f->mask & 0xFFFF)) far += 2;        // a last word of two bytes
        if (runs == room) run = got(realloc(run, (size_t)(room = 2 * room + 64) * sizeof *run));
        int64_t from = a;
        #define VS_KEEPS(p) (!((vs_at(in + (p)) ^ f->same) & f->mask))
        // Some words of a frame may keep to it at another place, too, as black rows do. So if it goes on into runs that are far shorter, those aren't any
        int64_t r = runs, back = a;
        for (;;) {
            const int64_t stop = r ? run[r - 1].from + run[r - 1].bytes : 0;
            while (back - step >= stop && VS_KEEPS(back - step)) back -= step;
            if (!r || back - step < 0 || back - step >= stop || !VS_KEEPS(back - step)) break;
            if (a + far - back < FAR * run[r - 1].bytes) {   // or if it goes on over all of one
                const int64_t to = run[r - 1].from + VS_RUN / 16; int64_t t = back; while (t > to && t >= step && VS_KEEPS(t - step)) t -= step;
                if (t > to) break;
            }
            r--;
        }
        if (r < runs) { if (run[r].from + step <= back) run[r].bytes = (run[r].bytes < back - run[r].from ? run[r].bytes : back - run[r].from) / step * step, r++; runs = r; from = back; }
        else if (runs) {                                 // what lies between two frames may keep to both of them, if it's silence. Then they meet in the middle of it. But after a run that is far longer, it's the end of that
            VsRun *const was = &run[runs - 1]; const int64_t end = was->from + was->bytes;
            while (from - step >= was->from + VS_RUN && VS_KEEPS(from - step)) from -= step;
            if (from < end) {
                from += (was->bytes >= FAR * (a + far - from) ? end - from + step - 1 : (end - from) / 2) / step * step;
                if (from < end) was->bytes = (from - was->from) / step * step;
                if (from >= a + far) { for (int i = 0; i < step; i++) { next[i] = a + far; while ((next[i] - i) % step) next[i]++; } continue; }     // nothing is left of it
            }
        }
        #undef VS_KEEPS
        run[runs++] = (VsRun){from, 0, a + far - from};
        for (int i = 0; i < step; i++) { next[i] = a + far; while ((next[i] - i) % step) next[i]++; }
    }
    *out = run;
    return runs;
}
// The upper 8 bits of all samples of a run
static void vs_copy(const uint8_t *restrict p, int64_t bytes, const VsForm *f, uint8_t *restrict to) {
    const int swap = f->w.swap, low = f->w.low, down = f->top - 8 - f->fine;
    if (f->w.packed) {
        const int64_t n = bytes / f->size * f->w.some;
        for (int64_t c = 0; c < n; c += V_SOME) {
            uint16_t x[V_SOME]; const int m = n - c < V_SOME ? (int)(n - c) : V_SOME; v_group_in(&f->w, p + c / f->w.some * f->size, m, x);
            for (int i = 0; i < m; i++) { const int v = x[i] >> down; to[c + i] = (uint8_t)(v < 255 ? v : 255); }
        }
        return;
    }
    if (f->size == 4) {
        if (swap) for (int64_t i = 0; i < bytes / 4; i++) { const uint32_t w = __builtin_bswap32(vs_at(p + 4 * i)) >> low; to[3 * i] = (uint8_t)(w >> 2); to[3 * i + 1] = (uint8_t)(w >> 12); to[3 * i + 2] = (uint8_t)(w >> 22); }
        else for (int64_t i = 0; i < bytes / 4; i++) { const uint32_t w = vs_at(p + 4 * i) >> low; to[3 * i] = (uint8_t)(w >> 2); to[3 * i + 1] = (uint8_t)(w >> 12); to[3 * i + 2] = (uint8_t)(w >> 22); }
    } else for (int64_t i = 0; i < bytes / 2; i++) { uint16_t v; memcpy(&v, p + 2 * i, 2); if (swap) v = __builtin_bswap16(v); v = (uint16_t)(v >> down); to[i] = v < 255 ? (uint8_t)v : 255; }
}
#include "cells.h"
// How unlike a word and another are
static int vs_differ(const uint8_t *a, const uint8_t *b, const VsForm *f) {
    uint8_t x[4], y[4]; int s = 0; vs_copy(a, f->size, f, x); vs_copy(b, f->size, f, y);
    for (int i = 0; i < f->size - 1; i++) s += abs(x[i] - y[i]);          // a sample of two bytes, or three in four
    return s;
}
// By chance, some words of sound before a frame or after it may keep to it, too, and many if it's quiet. What lies between two pieces of sound are whole frames, so the shortest ones say how much there is too much in the
// others. Samples of a picture are like those near them, or like those at the same place in another frame: that tells where it is. Pieces: runs with at most `gap` bytes between them. Returns how long the shortest ones are,
// or 0 if most of the data doesn't lie in pieces like that
static int64_t vs_trim(const uint8_t *in, const VsForm *f, VsRun *run, int64_t runs, int gap) {
    enum { OVER = 2048, PART = 64, SEEN = 32, UNLIKE = 24, NEAR = 32 };
    typedef struct { int64_t first, last, bytes; } Piece;    // runs right beside each other, but for a mark
    const int size = f->size, next = 4 * size; int64_t each = 0, most = 0, all = 0, cut = 0, m = 0; if (runs < 3) return 0;
    Piece *const p = got(malloc((size_t)runs * sizeof *p));
    for (int64_t j = 0; j < runs; all += run[j++].bytes) { if (!j || run[j].from - run[j - 1].from - run[j - 1].bytes > gap) p[m++] = (Piece){j, j, 0}; p[m - 1].last = j; p[m - 1].bytes += run[j].bytes; }
    for (int k = 0; k < SEEN && k < m && m > 2; k++) {
        const int64_t long_ = p[m <= SEEN ? k : (int64_t)k * (m - 1) / (SEEN - 1)].bytes;
        for (int by = 1; by <= 8 && long_ / by >= 256 * PART; by++) {       // pieces may hold 2 frames and 3 in turn: the longest that fits
            const int64_t is = long_ / by, over = is / PART < OVER ? is / PART : OVER; int64_t good = 0, least = is; int fit = 0;
            for (int64_t j = 0; j < m; j++) { const int64_t c = (p[j].bytes + is / 2) / is; if (c && llabs(p[j].bytes - c * is) < over) { good += p[j].bytes; fit++; if (p[j].bytes / c < least) least = p[j].bytes / c; } }
            if (fit > 2 && good > most + all / 64) most = good, each = least / size * size;
        }
    }
    if (m < 3 || most * 4 < all * 3) { free(p); return 0; }
    #define VS_OVER(j) (p[j].bytes - (p[j].bytes + each / 2) / each * each)
    int64_t same = 0, exact = 0; while (same < m && (VS_OVER(same) || p[same].bytes < each / 2)) same++;      // one of which that is certain
    for (int64_t j = 0; j < m; j++) exact += !VS_OVER(j) && p[j].bytes >= each / 2;
    for (int64_t j = 0; j < m; j++) {
        const int64_t over = VS_OVER(j);
        if (over <= 0 || over >= (each / PART < OVER ? each / PART : OVER) || p[j].bytes < each / 2) { if (!over && p[j].bytes >= each / 2) same = j; continue; }
        VsRun *const x = &run[p[j].first], *const y = &run[p[j].last]; if (x->bytes < 2 * over + next || y->bytes < 2 * over + next) continue;
        const uint8_t *const first = in + x->from, *const last = in + y->from + y->bytes - over, *const a = same < m ? in + run[p[same].first].from : NULL, *const z = same < m ? in + run[p[same].last].from + run[p[same].last].bytes : NULL;
        #define VS_WORD(q, step, there) ({ const int d_ = vs_differ(q, (q) + (step), f), e_ = same < m ? vs_differ(q, there, f) : d_; d_ < e_ ? d_ : e_; })
        #define VS_COST(s) ({ int64_t c_ = 0; for (int64_t i = 0; i < over; i += size) c_ += i < (s) ? VS_WORD(last + i, -next, z + i - (s)) : VS_WORD(first + i, next, a + i - (s)); c_; })
        int64_t is = 0, had = 0, sum = 0, lo = 0, hi = over;
        for (int64_t i = 0; i < over; i += size) sum += VS_WORD(last + i, -next, z + i - over) + VS_WORD(first + i, next, a + i);
        if (over > 2 * NEAR * size) {                        // first by what is beside them alone
            int64_t cost = 0; for (int64_t s = 0; s < over; s += size) { cost += vs_differ(last + s, last + s - next, f) - vs_differ(first + s, first + s + next, f); if (cost < had) had = cost, is = s + size; }
            lo = is - NEAR * size > 0 ? is - NEAR * size : 0; hi = is + NEAR * size < over ? is + NEAR * size : over;
        }
        had = INT64_MAX;
        for (int64_t s = lo; s <= hi; s += size) { const int64_t cost = VS_COST(s); if (cost < had) had = cost, is = s; }      // so much of it before the picture
        #undef VS_COST
        #undef VS_WORD
        if ((exact < 2 || p[j].first < p[j].last) && sum - had < UNLIKE * (over / size < NEAR ? over / size : NEAR) && (gap < 0 || sum > had)) continue;       // all of that looks like the picture, and frames may be longer than the shortest one
        x->from += is; x->bytes -= is; y->bytes -= over - is; cut += over;
    }
    #undef VS_OVER
    free(p);
    if (cut) VF_SAY("%lld bytes of sound keep to it; frames, or some at a time, have %lld\n", (long long)cut, (long long)each);
    return each;
}
static uint32_t vs_any(const uint8_t *in, const VsRun *run, int64_t runs) {        // all bits that any sample of two bytes has, as they are read
    uint32_t any = 0;
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) reduction(| : any) if (runs > 1)
    for (int64_t i = 0; i < runs; i++) { uint32_t a = 0; for (int64_t j = 0; j < run[i].bytes / 4; j++) a |= vs_at(in + run[i].from + 4 * j); any |= a; }
    return (any | any >> 16) & 0xFFFF;
}
// A frame lies within one run. If what is right before or after them doesn't keep to it, by how many bytes are they off? The least that is right for the most of them, in whole words, and after
// which the kinds of samples come in the same order. at[]: where they are
static int64_t vs_shift(const VsRun *run, int64_t runs, const int64_t *at, int m, int64_t all, int unit) {
    enum { SOME = 64 };
    const int some = m < SOME ? m : SOME; int64_t lo[SOME], hi[SOME], best = 0, i = 0; int c = 0, most = 0;
    for (int k = 0; k < some; k++) {
        const int64_t is = at[m <= SOME ? k : (int)((int64_t)k * (m - 1) / (SOME - 1))];
        while (i + 1 < runs && run[i + 1].from <= is + all / 2) i++;
        const int64_t a = run[i].from - is, b = a + run[i].bytes - all; if (b < a) continue;
        lo[c] = (a + (a > 0 ? unit - 1 : 0)) / unit * unit; hi[c] = (b - (b < 0 ? unit - 1 : 0)) / unit * unit; c++;
    }
    for (int k = -1; k < 2 * c; k++) {                       // 0 first
        const int64_t s = k < 0 ? 0 : k & 1 ? hi[k / 2] : lo[k / 2]; int fit = 0;
        for (int j = 0; j < c; j++) fit += lo[j] <= s && s <= hi[j];
        if (fit > most || (fit == most && llabs(s) < llabs(best))) most = fit, best = s;
    }
    return best;
}
// Where a frame of `all` bytes begins that is about at x, but not before `from` or after `to`: words that keep to it, whose first ones are like the row below or those after them, and the last ones like the row above or those before them. -1 if
// there is none
static int64_t vs_exact(const uint8_t *in, int64_t n, const VsForm *f, int64_t x, int64_t all, int64_t row, int64_t last, int64_t from, int64_t to) {
    enum { NEAR = 64 };
    const int size = f->size; const int64_t z = x + all; int lo = -NEAR, hi = NEAR, is = 0; int64_t cost = 0, had = 0;
    if (all < 4 * NEAR * size + 2 * row || all < 4 * NEAR * size + 2 * last) return -1;
    #define VS_BAD(p) ((p) < 0 || (p) + size > n || ((size == 4 ? vs_at(in + (p)) ^ f->same : (uint32_t)(in[p] | in[(p) + 1] << 8) ^ (f->same & 0xFFFF)) & (size == 4 ? f->mask : f->mask & 0xFFFF)))
    for (int i = NEAR - 1; i >= lo; i--) if (x + (int64_t)i * size < from || VS_BAD(x + (int64_t)i * size)) lo = i + 1;
    for (int i = -NEAR; i < hi; i++) if (x + (int64_t)(i + 1) * size > to || VS_BAD(z + (int64_t)i * size)) hi = i;
    #undef VS_BAD
    if (lo > hi) return -1;
    if (is < lo) is = lo; else if (is > hi) is = hi;
    const int first = is;                                    // from there on to both sides: the nearest of those that are as good
    #define VS_LEAST(p, a, b) ({ const uint8_t *const p_ = in + (p); const int d_ = vs_differ(p_, p_ + (a), f), e_ = vs_differ(p_, p_ + (b), f); d_ < e_ ? d_ : e_; })
    #define VS_STEP(k) (VS_LEAST(z + (int64_t)(k) * size, -last, -4 * size) - VS_LEAST(x + (int64_t)(k) * size, row, 4 * size))       // one word less before it, and one more behind it
    for (int k = first; k < hi; k++) { cost += VS_STEP(k); if (cost < had) had = cost, is = k + 1; }
    cost = 0;
    for (int k = first - 1; k >= lo; k--) { cost -= VS_STEP(k); if (cost < had) had = cost, is = k; }
    #undef VS_LEAST
    #undef VS_STEP
    return x + (int64_t)is * size;
}
// Between two pieces of sound are whole frames. So once it's known how long those are, they can only be there. Returns how many, or 0 if most of the data isn't so
static int vs_between(const uint8_t *in, int64_t n, const VsForm *f, const VsRun *run, int64_t runs, int64_t all, int64_t row, int64_t last, int64_t **out) {
    int64_t *const at = got(malloc((size_t)(n / all + 2) * sizeof *at)), had = 0, good = 0; int m = 0, pieces = 0;
    for (int64_t j = 0, k; j < runs; j = k) {
        for (k = j + 1; k < runs && run[k].from - run[k - 1].from - run[k - 1].bytes <= VF_GAP; k++) ;
        const int64_t from = run[j].from, bytes = run[k - 1].from + run[k - 1].bytes - from, c = (bytes + VF_GAP) / all; had += bytes;
        if (!c || bytes - c * all > (c + 4) * VF_GAP) continue;
        good += bytes; pieces++;
        const int64_t left = bytes < c * all ? 2 * VF_GAP : 0;   // (else the others have to fit in there, too)
        for (int64_t i = 0, end = from - left, r = j; i < c; i++) {
            const int64_t about = from + (bytes - all) * i / (c > 1 ? c - 1 : 1); while (r + 1 < k && run[r + 1].from <= about + all / 2) r++;       // words begin where those of the run do that it's in
            const int64_t is = vs_exact(in, n, f, run[r].from + (about - run[r].from) / f->size * f->size, all, row, last, end > from + i * all - left ? end : from + i * all - left, from + bytes - (c - i) * all + left);
            if (is >= 0) at[m++] = is, end = is + all;
        }
    }
    if (pieces < 3 || good * 4 < had * 3 || m < 2) { free(at); return 0; }
    *out = at;
    return m;
}
// If each run holds as many frames, or a multiple of that, then a frame is as long as that part of it, and begins where that does. So neither black rows nor marks deceive. each: how long most runs are, or some times that
static int vs_fill(const uint8_t *in, const VsForm *f, const VsRun *run, int64_t runs, int64_t each, int k, VFound *v) {
    enum { MOST = 64, OVER = 64 };
    const int size = f->size, H = v->h.p[0].H, kind = vf_kind(v), R = v->q.R, sure = v->sure; int many[MOST + 1] = {0}, c = 1, odd = 0, seen = 0; int64_t all = 0;
    for (int64_t j = 0, i = 0; j < runs; j++) {              // frames whose middle is in it
        const int64_t t = (run[j].bytes + each / 2) / each; int m = 0; while (i < v->frames && v->from[i] + v->bytes / 2 < run[j].to + run[j].bytes / size * k) i++, m++;
        all += t; if (t && m % t == 0 && m / t <= MOST) many[m / t] += (int)t;
    }
    for (int j = 2; j <= MOST; j++) if (many[j] > many[c]) c = j;
    const int64_t whole = each / c; if (many[c] * 2 <= all || each % c || whole % size || all * c > INT32_MAX / 2) return 0;
    VFound w = *v; int h = H + H / 2 + 4;                    // the most rows that fit: black ones may have been left out
    for (; h >= H - 4 && h > 0; h--) { vf_lay(&w, kind, R, 1, h, 0); if (w.bytes % k == 0 && w.bytes / k * size <= whole) break; }
    const int64_t S = w.bytes / k * size, over = whole - S; if (h < H - 4 || h < 1 || over >= OVER) return 0;
    int64_t *const at = got(malloc((size_t)(all * c + 1) * sizeof *at)), cost[OVER / 2 + 1] = {0}, shift = 0; int m = 0;
    for (int64_t j = 0; j < runs; j++) for (int64_t i = 0, t = (run[j].bytes + each / 2) / each * c; i < t; i++) if ((i + 1) * whole <= run[j].bytes) at[m++] = run[j].from + i * whole;
    if (over) {                                              // a mark that keeps to it, before the picture or after it: those words that are the least like it
        const int64_t row = (int64_t)w.l.line[0] / k * size * (1 + v->mosaic), last = (int64_t)w.l.line[w.h.planes - 1] / k * size * (1 + v->mosaic);         // (the same color)
        for (int i = 0; i < 64 && i < m; i++) {
            const uint8_t *const a = in + at[m <= 64 ? i : (int64_t)i * (m - 1) / 63], *const z = a + S;
            #define VS_LEAST(p, a, b) ({ const int d_ = vs_differ(p, (p) + (a), f), e_ = vs_differ(p, (p) + (b), f); d_ < e_ ? d_ : e_; })
            int64_t sum = 0; for (int64_t s = 0; s < over; s += size) sum += VS_LEAST(a + s, row, 4 * size);
            cost[0] += sum; for (int64_t s = 0; s < over; s += size) sum += VS_LEAST(z + s, -last, -4 * size) - VS_LEAST(a + s, row, 4 * size), cost[s / size + 1] += sum;
            #undef VS_LEAST
        }
        for (int64_t s = 0; s <= over; s += size) if (cost[s / size] < cost[shift / size]) shift = s;
    }
    if (v->kind[0] == 'u' || v->kind[0] == 'y') {            // of two colors and two of the first plane in turn, some words farther on others come first
        for (int64_t j = 0, i = 0; j < runs; j++) for (; i < v->frames && v->from[i] + v->bytes / 2 < run[j].to + run[j].bytes / size * k; i++) {
            const int64_t d = v->from[i] - run[j].to, part = whole / size * k; if (d < 0) continue;
            odd += (int)((d - d / part * part - shift / size * k) & 1); seen++;
        }
        if (2 * odd > seen) vf_lay(&w, kind == VK_UYVY ? VK_YUYV : VK_UYVY, R, 1, h, 0);
    }
    VF_SAY("   %d frames of %lld bytes, %d to each %lld, instead of %d of %lld; %d rows instead of %d, %lld bytes over, %lld before it\n", m, (long long)S, c, (long long)each, v->frames, (long long)(v->bytes / k * size), h, H, (long long)over, (long long)shift);
    free(v->from); for (int i = 0; i < m; i++) at[i] += shift;
    w.from = at; w.frames = m; w.sure = sure; w.bytes = S; *v = w;
    return m > 1;
}
// Are these words pairs of samples with a byte each (VfPaired)?
static int vs_pairs(const uint8_t *in, const VsForm *f, const VsRun *run, int64_t runs, int64_t bytes) {
    enum { SPOTS = 4096, LONG = 36 };
    const int hi = !f->w.swap; int64_t i = 0, before = 0; VfPaired c = {{0}}; if (((f->mask | f->mask >> 16) >> 8 * !hi) & 255) return 0;          // (samples with bits at the bottom that never change have 2 bytes)
    for (int64_t k = 0; k < SPOTS; k++) {
        const int64_t at = (int64_t)((__int128)bytes * k / SPOTS); while (i + 1 < runs && before + run[i].bytes <= at) before += run[i++].bytes;
        if (at - before + 2 * LONG < run[i].bytes) vf_paired(&c, in + run[i].from + (at - before) / 2 * 2, LONG, hi);
    }
    return vf_are_pairs(&c);
}
// Samples of up to 14 bits, of which nearly all have at most 8: does the high byte come first? That may as well be the low byte of the sample before. But where a bright spot begins or ends, or values go from 255 to 256, half as
// many samples are far from the one before them if each has its own two bytes
static VsForm vs_dark(const uint8_t *in, int64_t n, VsRun **out, int64_t *runs) {
    enum { SOME = 16, MOST = 1 << 22 };
    VsForm f[2] = {{2, 0xC000C000, 0, {.swap = 0}, 14}, {2, 0x00C000C0, 0, {.swap = 1}, 14}}; VsRun *run[2]; int64_t m[2]; double far[2] = {0};
    for (int s = 0; s < 2; s++) {
        int64_t c = 0, all = 0; run[s] = NULL; m[s] = vs_likely(in, n, &f[s]) ? vs_runs(in, n, &f[s], &run[s]) : 0;
        for (int i = 0; i < SOME && i < m[s]; i++) {
            const VsRun *const r = &run[s][m[s] <= SOME ? i : i * (m[s] - 1) / (SOME - 1)]; const int64_t k = (r->bytes < MOST ? r->bytes : MOST) / 2; const VfTwo *const w = (const VfTwo *)(in + r->from); all += k;
            for (int64_t j = 1; j < k; j++) { const uint16_t a = s ? __builtin_bswap16(w[j - 1]) : w[j - 1], b = s ? __builtin_bswap16(w[j]) : w[j]; c += abs(a - b) >= 128; }
        }
        far[s] = m[s] ? (double)c / (double)(all + 1) : 1;
    }
    const int is = far[1] < far[0]; VF_SAY("samples far from the one before them: %.6f, or %.6f if the high byte comes first\n", far[0], far[1]);
    free(run[!is]); *out = run[is]; *runs = m[is];
    return f[is];
}
// A word before a frame or after it may keep to it by chance, and then a frame seems to begin there. But samples are unlike those before them where rows begin, and in all frames alike. at[]: where they begin. Those that
// aren't as the most of them move by up to 2 words, if they can. row: bytes to the next one, of H. same: how many words farther on the kinds of samples come in the same order
static void vs_edges(const uint8_t *in, int64_t n, const VsForm *f, int64_t *at, int m, int64_t all, int64_t row, int H, int same) {
    enum { FAR = 2, WAYS = 2 * FAR + 1, ROWS = 256, SAME = 4 };
    const int size = f->size; int many[WAYS] = {0}, usual = 0, any = 0, moved = 0;
    #define VS_IS(p) ((p) >= 0 && (p) + size <= n && !(((size == 2 ? (uint32_t)(in[p] | in[(p) + 1] << 8) : vs_at(in + (p))) ^ f->same) & (size == 2 ? f->mask & 0xFFFF : f->mask)))
    for (int t = 0; t < m && !any; t++) any = (VS_IS(at[t] - size) && (!t || at[t - 1] + all <= at[t] - size)) || (VS_IS(at[t] + all) && (t + 1 == m || at[t] + all + size <= at[t + 1]));
    if (!any || H < 16 || same > SAME) return;               // none has such a word beside it
    int64_t (*const edge)[WAYS + SAME] = got(calloc((size_t)m, sizeof *edge));       // from FAR words before the place where it begins on
#pragma omp parallel for num_threads(g_threads) schedule(static) if (m > 64)
    for (int t = 0; t < m; t++) for (int j = 0, rows = H < ROWS ? H : ROWS; j < rows; j++) {
        const int64_t p = at[t] + (1 + (int64_t)j * (H - 2) / rows) * row; if (p < 16 * size || p + 16 * size > n) continue;
        for (int i = 0; i < WAYS - 1 + same; i++) { const uint8_t *const q = in + p + (int64_t)(i - FAR) * size; edge[t][i] += vs_differ(q, q - same * size, f); }
    }
    #define VS_EDGE(t, a, b) ({ int64_t s_ = 0; for (int i = (a); i < (b); i++) s_ += edge[t][i]; s_; })         // of the words from a on, up to b
    #define VS_BEST(t) ({ int is_ = FAR; for (int k = 0; k < WAYS; k++) if (VS_EDGE(t, k, k + same) > VS_EDGE(t, is_, is_ + same)) is_ = k; is_; })
    for (int t = 0; t < m; t++) many[VS_BEST(t)]++;
    for (int k = 1; k < WAYS; k++) if (many[k] > many[usual]) usual = k;
    for (int t = 0; t < m; t++) {
        const int is = VS_BEST(t), by = is - usual, c = abs(by) < same ? abs(by) : same; if (!by) continue;
        // those that only one of both has: twice as much there
        const int64_t now = by > 0 ? VS_EDGE(t, usual, usual + c) : VS_EDGE(t, usual + same - c, usual + same), then = by > 0 ? VS_EDGE(t, is + same - c, is + same) : VS_EDGE(t, is, is + c); if (then < 2 * now) continue;
        const int64_t to = at[t] + (int64_t)by * size; int ok = to >= (t ? at[t - 1] + all : 0) && to + all <= (t + 1 < m ? at[t + 1] : n);
        for (int i = 0; i < abs(by) && ok; i++) ok = VS_IS(by < 0 ? to + i * size : at[t] + all + i * size);
        if (ok) at[t] = to, moved++;
    }
    #undef VS_IS
    #undef VS_EDGE
    #undef VS_BEST
    if (moved) VF_SAY("   %d of %d frames begin some words farther on, as their edges say\n", moved, m);
    free(edge);
}
// still: one picture, if there are no frames, unless one was found before
static int vs_find(const uint8_t *in, int64_t n, VsForm f, VFound *v, VFound *still) {
    const int full = !f.mask;                            // all bits are in use, so none tells where samples begin
    if (!full && !vs_likely(in, n, &f)) return 0;
    VsRun *run; int64_t runs = f.w.packed ? vs_phases(in, n, &f, &run) : full ? vs_turns(in, n, &f, &run) : vs_runs(in, n, &f, &run), bytes = 0, m = 0; const int k = f.w.some ? f.w.some : 1;
    if (full) f.top = vs_top(in, run, runs, &f, 2);
    else if (f.size == 2) {
        uint32_t any = vs_any(in, run, runs);
        if (!(any & 255) || !(any >> 8)) {               // one byte of each is always 0, so they may as well begin a byte later. Does more keep to that?
            VsRun *other; const int later = any > 255; int64_t more = 0; f = (VsForm){2, later ? 0xFF00FF00 : 0x00FF00FF, 0, {0}, 0}; const int64_t c = vs_runs(in, n, &f, &other);
            for (int64_t i = 0; i < runs; i++) more -= run[i].bytes;
            for (int64_t i = 0; i < c; i++) more += other[i].bytes;
            if (more > 0) free(run), run = other, runs = c, any = vs_any(in, run, runs); else free(other);
            f.mask = any > 255 ? 0x00FF00FF : 0xFF00FF00;
            // In the dark, only a lamp may have more than 8 bits, and cuts frames in two. Do 14 leave them whole?
            int64_t is = 0, all = 0, m2 = 0; for (int64_t i = 0; i < runs; i++) is += run[i].bytes;
            const VsForm g = vs_dark(in, n, &other, &m2); for (int64_t i = 0; i < m2; i++) all += other[i].bytes;
            if (all > is && (m2 < runs || all - is > n / 50)) free(run), run = other, runs = m2, f = g, any = vs_any(in, run, runs); else free(other);
        }
        if (f.w.swap) any = __builtin_bswap16((uint16_t)any);
        f.top = any >> 8 ? ilog2u(any) : 8;              // how many bits they have
    }
    int64_t each = full ? 0 : vs_trim(in, &f, run, runs, -1);       // with a mark before each frame, that's a run
    if (!each && !full) each = vs_trim(in, &f, run, runs, VF_GAP);
    if (each) { int64_t c = 0; for (int64_t i = 0; i < runs; i++) if (run[i].bytes >= each / 2) run[c++] = run[i]; if (c < runs) VF_SAY("%lld of %lld runs are far shorter than %lld\n", (long long)(runs - c), (long long)runs, (long long)each); runs = c; }     // silence keeps to it, too
    for (int64_t i = 0; i < runs; i++) run[i].to = m, bytes += run[i].bytes, m += run[i].bytes / f.size * k;
    VF_SAY("words of %d bytes, %s first, %d bits, but for %08x: %lld runs with %lld of %lld bytes\n", f.size, f.w.swap ? "high" : "low", f.top, f.mask, (long long)runs, (long long)bytes, (long long)n);
    if (bytes < n / 2 || (!full && f.size == 2 && vs_pairs(in, &f, run, runs, bytes))) { free(run); return 0; }
    if (!full && f.size == 2) { const int most = vs_top(in, run, runs, &f, 1); if (most < f.top) f.fine = f.top - most; }          // sensors count light, so that all but the brightest places have small numbers
    if (f.fine) VF_SAY("nearly all of them have %d bits\n", f.top - f.fine);
    uint8_t *const x = got(malloc((size_t)m + 64));
#pragma omp parallel for num_threads(g_threads) schedule(dynamic, 1) if (n > 1 << 24)
    for (int64_t i = 0; i < runs; i++) vs_copy(in + run[i].from, run[i].bytes, &f, x + run[i].to);
    memset(x + m, 0, 64);
    VfSeen seen; int ok = vm_among(x, m, run, runs, k, v, &seen);
    if (still && !still->frames && (!ok || vp_doubtful(v))) vp_words(in, n, &f, run, runs, x, m, still);
    free(x);
    if (ok && k > 1) ok = v->q.whole == VF_ALONE && v->l.at[v->h.planes - 1] < v->l.dx[v->h.planes - 1] && v->l.line[0] % k == 0 && !v->pad;     // rows begin with a group, and hold all colors
    if (!ok) { free(run); free(v->from); *v = (VFound){0}; return 0; }
    // from samples of the copy to bytes of the data
    const int filled = each && vs_fill(in, &f, run, runs, each, k, v);
    const int64_t size = v->bytes, all = filled ? size : size / k * f.size; int c = 0, turned = 0; int64_t end = 0, i = 0;
    if (!filled) for (int t = 0; t < v->frames; t++) {
        const int64_t s = v->from[t], middle = s + size / 2;
        while (i + 1 < runs && run[i + 1].to <= middle) i++;
        const int64_t d = s - run[i].to; int off = (int)((d % k + k) % k); if (off > k / 2) off -= k;       // no group begins there: one beside it does
        v->from[t] = run[i].from + (d - off) / k * f.size; turned += off;
    }
    const int mixed = v->kind[0] == 'u' || v->kind[0] == 'y', turn = v->q.whole == VF_PAIRS || mixed ? 2 : v->dx; int64_t by = 0, *at = NULL;
    const int placed = runs > 2 && !filled && !full ? vs_between(in, n, &f, run, runs, all, (int64_t)v->l.line[0] / k * f.size, (int64_t)v->l.line[v->h.planes - 1] / k * f.size, &at) : 0;
    if (placed) {
        int odd = 0, same = 0, moved = 0;                    // of two colors and two of the first plane in turn, some words farther on others come first
        for (int t = 0, i_ = 0; t < v->frames; t++) { while (i_ + 1 < placed && at[i_ + 1] <= v->from[t] + all / 2) i_++; const int64_t d = at[i_] - v->from[t]; if (llabs(d) < all / 2) odd += d / f.size & 1, same += !(d / f.size & 1), moved += d != 0; }
        VF_SAY("   between the pieces of sound there are %d frames; %d of %d weren't found right there\n", placed, moved, v->frames);
        if (mixed && odd > same) { const int sure = v->sure; vf_lay(v, v->kind[0] == 'u' ? VK_YUYV : VK_UYVY, v->q.R, 1, v->h.p[0].H, 0); v->sure = sure; }
        free(v->from); v->from = at; v->frames = placed;
    } else if (!filled && !full) by = vs_shift(run, runs, v->from, v->frames, all, f.size * (turn == k ? 1 : turn));
    free(run);
    if (by) VF_SAY("   frames are %lld bytes farther on\n", (long long)by);
    for (int t = 0; t < v->frames; t++) v->from[t] += by;
    if (!full && !f.w.packed) vs_edges(in, n, &f, v->from, v->frames, all, (int64_t)v->l.line[0] / k * f.size, v->h.p[0].H, mixed ? 4 : f.size == 4 ? 1 : v->mosaic ? 2 : v->l.dx[0]);
    for (int t = 0; t < v->frames; t++) {
        const int64_t is = v->from[t];
        if (is < end || is + all > n || (!full && vs_far(in + is, all, f.mask, f.same) < all / 4 * 4)) { VF_SAY("   frame %d at %lld doesn't keep to it\n", t, (long long)is); continue; }
        v->from[c++] = is; end = is + all;
    }
    if (turned) VF_SAY("   frames were %d samples off in all\n", turned);
    v->frames = c; v->bytes = all;
    if (c < 2) { free(v->from); *v = (VFound){0}; return 0; }
    const int top = f.top < 14 ? f.top : 14, sure = v->sure;                 // video_bits() counts them again
    if (f.size == 2) vf_lay(v, vf_kind(v), 2 * v->q.R, 2, v->h.p[0].H, top); else v->l.wide = 2, v->h.bits = top, v->h.ff = v_point(top);
    v->l.w = f.w; v->sure = sure;
    return 1;
}
static int vf_find_most(const uint8_t *in, int64_t n, VFound *v, VFound *still) {
    const VsForm f = vs_look(in, n); int dx, bits = 0;
    if (f.size && vs_find(in, n, f, v, still)) return 1;
    VfSeen seen = {0}; const int found = vm_among(in, n, NULL, 0, 1, v, &seen);
    if (f.size || n < VF_SMALL_WHOLE) return found;
    vf_smooth(in, n, 1, &dx, &bits);
    if (!bits && still && !still->frames && (!found || vp_doubtful(v))) vp_bytes(in, n, still);
    if (!bits || (found && v->sure && vf_even(v) && v->bytes > 4 * VF_FAR && !vm_rows(in, n, 2, bits - 8, &seen))) return found;
    // Colors in turn are easier to see in the upper 8 bits of samples, and only there if a row has more than VF_FAR bytes: else it is taken for a frame. The way that would cost less is right
    VFound other = {0};
    if (!vs_find(in, n, (VsForm){2, 0xC000C000u, 0, {0}, bits}, &other, still)) return found;
    if (found && !(other.mosaic && other.frames * other.bytes >= v->frames * v->bytes / 4 * 3)) {
        const double had = vf_worth(&(VfData){in, n, v->q.R, 2, v->dx, bits - 8}, v, &other), has = vf_worth(&(VfData){in, n, other.q.R, 2, other.dx, bits - 8}, &other, v);
        VF_SAY("   %d frames of %lld bytes (%.2f, sure %d), or %d of %lld (%.2f)\n", v->frames, (long long)v->bytes, had, v->sure, other.frames, (long long)other.bytes, has);
        if (has > 0.99 * had) { free(other.from); return 1; }
    }
    free(v->from); *v = other;
    return 1;
}
// Where that finds none, or few, samples may use all 16 bits, or have no gaps between them
static int vf_find_any(const uint8_t *in, int64_t n, VFound *v, VFound *still) {
    const int found = vf_find_most(in, n, v, still);
    if (n < VF_SMALL_WHOLE || (found && v->frames * v->bytes >= n / 10 * 9)) return found;
    VsForm f = vs_full(in, n); VFound other = {0};
    if (!f.size) f = vs_packed(in, n);
    if (!f.size || !vs_find(in, n, f, &other, still)) return found;
    VF_SAY("   %d frames of %lld bytes, and %d of %lld read another way\n", v->frames, (long long)v->bytes, other.frames, (long long)other.bytes);
    if (found && other.frames * other.bytes < v->frames * v->bytes + n / 16) { free(other.from); return 1; }
    free(v->from); *v = other;
    return 1;
}
// still: if it isn't NULL, one picture may be all that there is. If there are frames as well, it's up to the caller which of them is right
static int vf_find(const uint8_t *in, int64_t n, VFound *v, VFound *still) {
    const int found = vf_find_any(in, n, v, still);
    if (found) vc_film(in, v);
    if (found || !still || !still->frames) return found;
    *v = *still; *still = (VFound){0};
    return 1;
}
