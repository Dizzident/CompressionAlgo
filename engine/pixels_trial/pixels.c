// The same as src/main.rt, with px_code() of prototype/fast/pixel.h. With `e` in front it codes cases, whose streams are empty: behind each
// sample's 40 bytes stand 4 more, its value. OUT then gets the cases with their streams and without the values.
#include "pixel.h"
int main(int argc, char **argv) {
    px_tables();
    const int enc = argv[1][0] == 'e' && !argv[1][1];
    FILE *f = fopen(argv[1 + enc], "rb"), *o = fopen(argv[2 + enc], "wb");
    uint32_t q[4];
    while (fread(q, 4, 4, f) == 4) {
        const int each = enc ? 11 : 10;
        uint32_t *const s = malloc((size_t)q[3] * 4 * each + 4);
        if (fread(s, 4 * each, q[3], f) != q[3]) return 1;
        uint8_t *const in = malloc(q[0] + 1);
        if (fread(in, 1, q[0], f) != q[0]) return 1;
        Pixels x;
        px_init(&x, (int)q[1] + 1, q[2]);
        Coder c;
        if (enc) coder_init_enc(&c, 100); else coder_init_dec(&c, in, q[0]);
        c.dec = !enc;
        uint32_t *const v = malloc((size_t)q[3] * 4 + 4);
        for (uint32_t i = 0; i < q[3]; i++) {
            const uint32_t *const a = s + (size_t)i * each;
            PxF4 center, near;
            memcpy(&center, a, 16); memcpy(&near, a + 4, 16);
            const int from = enc ? (int)a[10] : 0;
            v[i] = (uint32_t)(x.steps > 2 ? px_code(&x, &c, from, center, near, (int)a[8], (int)a[9], 1) : px_code(&x, &c, from, center, near, (int)a[8], (int)a[9], 0));
        }
        if (enc) {
            q[0] = (uint32_t)coder_finish(&c);
            fwrite(q, 4, 4, o);
            for (uint32_t i = 0; i < q[3]; i++) fwrite(s + (size_t)i * each, 4, 10, o);
            fwrite(c.out, 1, q[0], o);
            free(c.out);
        } else { fwrite(v, 4, q[3], o); fputc(coder_over(&c), o); }
        free(v); free(in); free(s); px_free(&x);
    }
    return fclose(o) != 0;
}
