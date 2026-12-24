// A coder for data of at most four byte values with little order in it, such as sequences of DNA letters:
// two decisions a symbol, each from three counters (the last 2, 5 and 9 symbols) and a mixer. Sorting
// takes three times as long there and finds no more.
#pragma once
#include "bwtcm.h"

enum { FEW_K = 3 };
static const int FEW_O[FEW_K] = {2, 5, 9}, FEW_R[FEW_K] = {7, 6, 4};

// The values of the data, in order, if they are at most four; else 0.
static int few_values(const uint8_t *in, int64_t n, uint8_t *val) {
    int k = 0;
    int8_t is[256] = {0};
    for (int64_t i = 0; i < n; i++) if (!is[in[i]]) { if (k == 4) return 0; is[in[i]] = 1; k++; }
    k = 0;
    for (int b = 0; b < 256; b++) if (is[b]) val[k++] = (uint8_t)b;
    return k;
}

static __attribute__((always_inline)) inline void few_code_way(Coder *coder, uint8_t *buf, int64_t n, const uint8_t *val, int k, const int dec) {
    Coder local = *coder, *const c = &local;      // in registers
    local.dec = dec;
    uint16_t *t[FEW_K];
    int32_t w[4][FEW_K];
    uint8_t of[256] = {0};
    for (int i = 0; i < k; i++) of[val[i]] = (uint8_t)i;
    for (int j = 0; j < FEW_K; j++) {
        const int64_t m = (int64_t)4 << 2 * FEW_O[j];
        t[j] = malloc(m * sizeof **t);
        for (int64_t i = 0; i < m; i++) t[j][i] = 32768;
        for (int i = 0; i < 4; i++) w[i][j] = 22000;
    }
    uint32_t h = 0;
    for (int64_t i = 0; i < n; i++) {
        if (!(i & 1023) && coder_over(c)) break;
        uint16_t *q[FEW_K];
        for (int j = 0; j < FEW_K; j++) q[j] = t[j] + ((h & ((1u << 2 * FEW_O[j]) - 1)) << 2);
        const int s = c->dec ? 0 : of[buf[i]];
        int r = 1;
        for (int b = 1; b >= 0; b--) {
            int st[FEW_K];
            int64_t d = 0;
            for (int j = 0; j < FEW_K; j++) { st[j] = STRETCH[q[j][r] >> 4]; d += (int64_t)w[r][j] * st[j]; }
            const int p = squash((int)(d >> 16)), bit = code(c, s >> b & 1, p), e = ((bit << 12) - p) * 2;
            for (int j = 0; j < FEW_K; j++) {
                w[r][j] += (st[j] * e) >> 12;
                q[j][r] = (uint16_t)(q[j][r] + (((bit ? 65535 : 0) - q[j][r]) >> FEW_R[j]));
            }
            r = r << 1 | bit;
        }
        r &= 3;
        if (c->dec) buf[i] = val[r < k ? r : 0];
        h = h << 2 | (uint32_t)r;
    }
    for (int j = 0; j < FEW_K; j++) free(t[j]);
    *coder = local;
}
static void few_code(Coder *c, uint8_t *buf, int64_t n, const uint8_t *val, int k) { if (c->dec) few_code_way(c, buf, n, val, k, 1); else few_code_way(c, buf, n, val, k, 0); }
