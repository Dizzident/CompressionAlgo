// The same as src/main.rt, with num_run() of prototype/fast/fast.c. With `e` in front, TABLES OUT, it codes tables instead: each has four numbers of 4
// bytes in front, as the cases do but without the length, and then its numbers, row by row, 8 bytes each. OUT gets the cases.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables();
    g_threads = 1;
    const int enc = argv[1][0] == 'e' && !argv[1][1];
    FILE *f = fopen(argv[1 + enc], "rb"), *o = fopen(argv[2 + enc], "wb");
    uint32_t size = 0, q[4];
    while ((enc || fread(&size, 4, 1, f) == 1) && fread(q, 4, 4, f) == 4) {
        const int C = (int)q[0];
        const int64_t rows = q[3];
        int64_t *X[64], *all = malloc((size_t)(rows * C + 1) * 8);
        for (int c = 0; c < C; c++) X[c] = calloc((size_t)rows + 1, 8);
        NumJob j = {(int)q[1], (int)q[2], !enc, C, X, rows, NULL, size, 0};
        if (enc) {
            if (fread(all, 8, (size_t)(rows * C), f) != (size_t)(rows * C)) return 1;
            for (int64_t t = 0; t < rows; t++) for (int c = 0; c < C; c++) X[c][t] = wrap(all[t * C + c], j.bits);
            j.room = C * (rows * 11 + (rows / BLOCK + 1) * (2 * (j.p + NXMAX) + 1)) + 64;
            j.buf = malloc((size_t)j.room);
            num_run(&j);
            size = (uint32_t)j.size;
            fwrite(&size, 4, 1, o); fwrite(q, 4, 4, o); fwrite(j.buf, 1, size, o);
        } else {
            j.buf = malloc(size ? size : 1);
            if (fread(j.buf, 1, size, f) != size) return 1;
            num_run(&j);
            fputc(!j.bad, o);
            for (int64_t t = 0; t < rows && !j.bad; t++) for (int c = 0; c < C; c++) fwrite(&X[c][t], 8, 1, o);
        }
        for (int c = 0; c < C; c++) free(X[c]);
        free(all); free(j.buf);
    }
    return fclose(o) != 0;
}
