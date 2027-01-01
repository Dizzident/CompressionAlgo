// The same as src/main.rt, with ak_code() of prototype/fast/asked.h.
#include "asked.h"
int main(int argc, char **argv) {
    bwtcm_tables();
    FILE *f = fopen(argv[1], "rb"), *o = fopen(argv[2], "wb");
    uint32_t q[5];
    while (fread(q, 4, 5, f) == 5) {
        const int64_t n = q[3];
        uint8_t *const in = malloc((size_t)q[4] + 1), *const all = malloc((size_t)n + 1);
        if (fread(in, 1, q[4], f) != q[4]) return 1;
        Coder c;
        if (q[0]) {
            coder_init_enc(&c, n + 4096);
            ak_code(&c, in, n, q[1], (int)q[2]);
            const uint32_t size = (uint32_t)coder_finish(&c), out = size + 1;
            fwrite(&out, 4, 1, o); fputc(1, o); fwrite(c.out, 1, size, o);
            free(c.out);
        } else {
            coder_init_dec(&c, in, q[4]);
            ak_code(&c, all, n, q[1], (int)q[2]);
            const int over = coder_over(&c);
            const uint32_t out = over ? 1 : (uint32_t)n + 1;
            fwrite(&out, 4, 1, o); fputc(!over, o);
            if (!over) fwrite(all, 1, (size_t)n, o);
        }
        free(in); free(all);
    }
    return fclose(o) != 0;
}
