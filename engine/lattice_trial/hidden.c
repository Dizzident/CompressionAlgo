// The same as src/main.rt, with lt_side() of prototype/fast/lattice.h. `hidden e SEED COUNT OUT` makes pictures up instead, and writes OUT, the cases, and
// OUT.rgb, their channels.
#define main fast_main
#include "fast.c"
#undef main
static uint32_t g_seed;
static uint32_t rnd(uint32_t n) { return (uint32_t)(((uint64_t)lt_rand(&g_seed) * n) >> 32); }
static int near0(int n) { return rnd(3) ? 0 : (int)rnd((uint32_t)(2 * n + 1)) - n; }

// A plane that is smooth, noisy or of one color, with n values from lo on, and now and then one outside.
static void made(int32_t *p, int W, int64_t rows, int lo, int n) {
    const int kind = (int)rnd(3), out = (int)rnd(4) == 0, a = (int)rnd(5) - 2, b = (int)rnd(5) - 2, at = (int)rnd((uint32_t)n);
    for (int64_t y = 0; y < rows; y++) for (int x = 0; x < W; x++) {
        int v = kind == 0 ? at + a * x / 2 + b * (int)y / 2 + near0(1) : kind == 1 ? (int)rnd((uint32_t)n) : at;
        v = v < 0 ? 0 : v >= n ? n - 1 : v;
        if (out && !rnd(50)) v += (int)rnd(200) - 100;
        p[y * W + x] = lo + v;
    }
}

int main(int argc, char **argv) {
    bwtcm_tables();
    g_threads = 1;
    const int enc = argv[1][0] == 'e' && !argv[1][1];
    FILE *f = enc ? NULL : fopen(argv[1], "rb"), *o = fopen(argv[enc ? 4 : 2], "wb"), *colors = NULL;
    int left = 0;
    if (enc) {
        char name[4096];
        g_seed = (uint32_t)atoi(argv[2]) * 2654435761u | 1; left = atoi(argv[3]);
        snprintf(name, sizeof name, "%s.rgb", argv[4]);
        colors = fopen(name, "wb");
    }
    uint32_t q[12], lows[3], sizes[3];
    int64_t m[12];
    for (;;) {
        Lattice L;
        LtUps u[3] = {{0}};
        int32_t *K[3], *Q[3] = {NULL};
        memset(&L, 0, sizeof L);
        if (enc) {
            if (!left--) break;
            static const int widths[] = {16, 17, 18, 31, 64, 101}, few[] = {1, 2, 3, 7, 16};
            q[3] = rnd(4) != 0;
            q[1] = (uint32_t)(q[3] || rnd(2) ? widths[rnd(6)] : few[rnd(5)]);
            q[2] = q[3] ? 32 + rnd(20) : rnd(60);
            for (int k = 4; k < 12; k++) q[k] = 0;
            if (q[3]) {
                q[4] = rnd(2); q[5] = rnd(2);
                for (int i = 0; i < 2; i++) { q[6 + 3 * i] = rnd(LT_H); q[7 + 3 * i] = rnd(LT_H); q[8 + 3 * i] = rnd(LT_D); }
            }
            for (int k = 0; k < 9; k++) m[k] = (int64_t)rnd(1 << 22) - (1 << 21);
            for (int k = 9; k < 12; k++) m[k] = (int64_t)rnd(400 << 20) - (70 << 20);
            for (int k = 0; k < 12; k++) if (!rnd(40)) m[k] = k & 1 ? -(1ll << 31) : 1ll << 31;
            for (int k = 0; k < 3; k++) { const int lo = rnd(8) ? (int)rnd(300) - 200 : (int)rnd(2 << 20) - (1 << 20); lows[k] = (uint32_t)lo + (1u << 31); sizes[k] = rnd(10) ? 1 + rnd(300) : 1; }
        } else {
            if (fread(q, 4, 12, f) != 12) break;
            if (fread(m, 8, 12, f) != 12 || fread(lows, 4, 3, f) != 3 || fread(sizes, 4, 3, f) != 3) return 1;
        }
        const int W = (int)q[1];
        const int64_t rows = q[2], px = rows * W;
        for (int c = 0; c < 3; c++) { for (int i = 0; i < 3; i++) L.M[c][i] = (double)m[3 * c + i] / 1048576; L.b[c] = (double)m[9 + c] / 1048576; }
        for (int i = 0; i < 3; i++) { L.lo[i] = (int)(lows[i] - (1u << 31)); L.n[i] = (int)sizes[i]; K[i] = calloc((size_t)px + 1, 4); }
        for (int i = 1; i < 3; i++) u[i] = (LtUps){(int)q[3], (int)q[4], (int)q[5], (int)q[3 + 3 * i], (int)q[4 + 3 * i], (int)q[5 + 3 * i]};
        const int cw = (W + 1 - u[1].px) / 2;
        const int64_t ch = (rows + 1 - u[1].py) / 2, half = cw * ch;
        for (int i = 1; i < 3; i++) Q[i] = calloc((size_t)half + 1, 4);
        uint8_t *const rgb = calloc((size_t)px * 3 + 1, 1);
        Coder c;
        if (enc) {
            for (int i = 0; i < 3; i++) if (!i || !q[3]) made(K[i], W, rows, L.lo[i], L.n[i]);
            for (int i = 1; i < 3 && q[3]; i++) {
                made(Q[i], cw, ch, L.lo[i], L.n[i]);
                const int noise = (int)rnd(3) * 20, far = rnd(4) ? 3 : 100000;
                for (int64_t y = 0; y < rows; y++) for (int x = 0; x < W; x++) {
                    K[i][y * W + x] = lt_fill(&u[i], Q[i], cw, ch, y, x);
                    if ((((y ^ u[i].py) & 1) || ((x ^ u[i].px) & 1)) && rnd(100) < (uint32_t)noise) K[i][y * W + x] += near0(far);
                }
            }
            for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) {
                L.dev[a][i] = calloc((size_t)L.n[i], 2);
                const int far = rnd(4) ? 40 : 32767;
                for (int v = 0; v < L.n[i]; v++) L.dev[a][i][v] = (int16_t)near0(far);
            }
            lt_tables(&L);
            // A decoder takes the ends of the tables for what is outside of them. What is coded has to be inside, but the planes in OUT stay as they are.
            int32_t *was[3];
            for (int i = 0; i < 3; i++) {
                was[i] = K[i]; K[i] = malloc((size_t)px * 4 + 4);
                for (int64_t t = 0; t < px; t++) { const int k = was[i][t] - L.lo[i]; K[i][t] = L.lo[i] + (k < 0 ? 0 : k >= L.n[i] ? L.n[i] - 1 : k); }
            }
            // the channels are as a decoder makes them, but for some pixels
            const uint32_t odd = rnd(3) * 30;
            for (int64_t t = 0; t < px; t++) {
                const int k[3] = {K[0][t], K[1][t], K[2][t]};
                for (int a = 0; a < 3; a++) rgb[3 * t + a] = (uint8_t)(lt_out(&L, a, k) + (rnd(1000) < odd ? (int)rnd(256) : 0));
            }
            coder_init_enc(&c, px * 40 + 100000);
            lt_side(&c, &L, rgb, K, Q, u, W, rows);
            for (int i = 0; i < 3; i++) { free(K[i]); K[i] = was[i]; }
            q[0] = (uint32_t)coder_finish(&c);
            fwrite(q, 4, 12, o); fwrite(m, 8, 12, o); fwrite(lows, 4, 3, o); fwrite(sizes, 4, 3, o);
        }
        for (int i = 0; i < 3; i++) {
            int32_t *const p = i && q[3] ? Q[i] : K[i];
            const int64_t n = i && q[3] ? half : px;
            uint32_t from = 1u << 31, v;
            if (enc) {
                for (int64_t t = 0; t < n; t++) if (!t || (uint32_t)p[t] + (1u << 31) < from) from = (uint32_t)p[t] + (1u << 31);
                fwrite(&from, 4, 1, o);
                for (int64_t t = 0; t < n; t++) { v = (uint32_t)p[t] + (1u << 31) - from; fwrite(&v, 4, 1, o); }
            } else {
                if (fread(&from, 4, 1, f) != 1) return 1;
                for (int64_t t = 0; t < n; t++) { if (fread(&v, 4, 1, f) != 1) return 1; p[t] = (int32_t)(from + v - (1u << 31)); }
            }
        }
        if (enc) { fwrite(c.out, 1, q[0], o); free(c.out); fwrite(rgb, 3, (size_t)px, colors); }
        else {
            uint8_t *const in = malloc(q[0] + 1);
            if (fread(in, 1, q[0], f) != q[0]) return 1;
            coder_init_dec(&c, in, q[0]);
            jmp_buf fault;
            g_fault = &fault;
            if (setjmp(fault)) fputc(0, o);
            else { lt_side(&c, &L, rgb, K, Q, u, W, rows); fputc(1, o); fwrite(rgb, 3, (size_t)px, o); }
            free(in);
        }
        for (int i = 0; i < 3; i++) { free(K[i]); free(Q[i]); }
        free(rgb); lt_free(&L);
    }
    return fclose(o) != 0;
}
