// Distances that are right where all else fails.
//
// The longest match knows most bytes, but not those at which it breaks off. In a file of records these come at the same places each time, and there
// the last record would have known: in a map, "</Folder>" follows after five times "<Placemark>", as it did 8,100 bytes ago. So a few distances are
// kept, not for how long they match, but for how often they were right at bytes that nobody else foretold. New ones are found there too: how far
// back did that byte last follow on the same four, at such a place? Everything else costs nothing: a distance needs no care from byte to byte.
//
// Such a distance has a say only where a long match is about to be believed, and foretells another byte. Which of the two was right more often, when
// these two bytes stood against each other?
#pragma once
#include <stdint.h>
#include <string.h>
#define KP_IN static __attribute__((always_inline)) inline

enum { KP_WAYS = 4, KP_BITS = 16, KP_SEEN = 12, KP_PAIR = 12, KP_RATE = 4, KP_LEAST = 8, KP_SLEEP = 7, KP_SPAN = 1 << 16 };
typedef struct {
    int64_t back[KP_WAYS];                     // the distances, 0: none
    uint16_t right[KP_WAYS];                   // how often each was right at dear bytes, of 65536
    int best, on, awake, saved, sleeps;        // saved: how many bytes more than the match they foretold in this stretch; sleeps: stretches to go
    uint16_t pair[1 << KP_PAIR];               // by what it says and what the match says: how often it is right
    uint32_t seen[1 << KP_SEEN]; uint8_t often[1 << KP_SEEN];       // distances found lately, and how often
    int32_t at[1 << KP_BITS];                  // where a dear byte last followed on the same four, + 1
} Kept;
static void kp_new(Kept *k) {
    memset(k, 0, sizeof *k);
    for (int a = 0; a < 1 << KP_PAIR; a++) k->pair[a] = 32768;
}
// At the end of a stretch of data: where they saved too little, they sleep through the next few
static void kp_wake(Kept *k, int64_t i) {
    if (i && k->awake && k->saved < KP_LEAST) { k->awake = 0; k->sleeps = KP_SLEEP; }
    else if (!k->awake && !--k->sleeps) k->awake = 1;
    k->saved = 0;
}
KP_IN int kp_next(const Kept *k, const uint8_t *buf, int64_t i) { const int64_t d = k->back[k->best]; return d && d <= i ? buf[i - d] : -1; }
KP_IN uint16_t *kp_pair(Kept *k, int kept, int other) { return &k->pair[(uint32_t)(kept << 9 | other) * 0x9E3779B1u * 0xC2B2AE35u >> (32 - KP_PAIR)]; }
KP_IN void kp_learn(Kept *k, uint16_t *pair, int kept, int other, int b, int used) {
    if (used) k->saved += (kept == b) - (other == b);
    *pair = (uint16_t)(kept == b ? *pair + ((65535 - *pair) >> 3) : *pair - (*pair >> 3));
}
// Byte i was b, and nobody had foretold it
static __attribute__((noinline)) void kp_dear(Kept *k, const uint8_t *buf, int64_t i, int b) {
    if (i < 8) return;
    uint32_t c; memcpy(&c, buf + i - 4, 4);
    int32_t *const slot = &k->at[((c * 0x9E3779B1u ^ (uint32_t)b * 0x85EBCA6Bu) * 0xC2B2AE35u) >> (32 - KP_BITS)];
    const int64_t d = *slot ? i + 1 - *slot : 0;
    int have = 0, worst = 0;
    for (int w = 0; w < KP_WAYS; w++) {
        const int64_t e = k->back[w];
        if (e && e <= i) k->right[w] = (uint16_t)(buf[i - e] == b ? k->right[w] + ((65535 - k->right[w]) >> KP_RATE) : k->right[w] - (k->right[w] >> KP_RATE));
        have |= e == d;
        if (!e || (k->back[worst] && k->right[w] < k->right[worst])) worst = w;
    }
    if (d && !have) {
        const uint32_t x = (uint32_t)d * 0x9E3779B1u >> (32 - KP_SEEN);
        if (k->seen[x] == (uint32_t)d) k->often[x] = (uint8_t)(k->often[x] + (k->often[x] < 255)); else { k->seen[x] = (uint32_t)d; k->often[x] = 1; }
        if (!k->back[worst] || k->often[x] >= 2 || k->right[worst] < 6500) { k->back[worst] = d; k->right[worst] = k->often[x] >= 3 ? 26000 : 13000; }
    }
    *slot = (int32_t)(i + 1);
    k->best = 0;
    for (int w = 1; w < KP_WAYS; w++) if (k->right[w] > k->right[k->best] && k->back[w]) k->best = w;
}
