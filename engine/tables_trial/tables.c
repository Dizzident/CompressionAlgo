// The same as src/main.rt, with num_decode() of prototype/fast/fast.c. With `e` in front, TABLES OUT, it packs tables with num_encode() instead: each has seven
// numbers of 4 bytes in front, how many bytes it has and the parts of NumCfg, w, c, p, S, o and dec. OUT gets the cases, without how much their
// lists may take. compare.py makes the changed fast.c,
// where the bytes around the rows stand as they are, behind a 0, and lapped blocks aren't taken.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables();
    g_threads = 1;
    const int enc = argv[1][0] == 'e' && !argv[1][1];
    FILE *const f = fopen(argv[1 + enc], "rb"), *const o = fopen(argv[2 + enc], "wb");
    uint32_t q[7];
    while (fread(q, 4, enc ? 7 : 2, f) == (size_t)(enc ? 7 : 2)) {
        const uint32_t size = enc ? q[0] : q[1];
        int64_t most = INT64_MAX;                                       // for the lists of values
        if (!enc && fread(&most, 8, 1, f) != 1) return 1;
        g_held = 0; g_hold_most = most;
        uint8_t *const in = malloc(size + 1);
        if (fread(in, 1, size, f) != size) return 1;
        if (enc) {
            const NumCfg g = {(int)q[1], (int)q[2], (int)q[3], (int)q[4], q[5], (int)q[6]};
            Buf b = {0};
            g_rows_known = 1;
            num_encode(in, size, g, &b);
            const uint32_t head[2] = {size, (uint32_t)b.n};
            fwrite(head, 4, 2, o); fwrite(b.p, 1, (size_t)b.n, o);
            free(b.p);
        } else {
            uint8_t *const out = calloc((size_t)q[0] + 32, 1);
            Rd r = {in, size, 0};
            jmp_buf fault;
            if (setjmp(fault)) fputc(0, o);
            else {
                g_fault = &fault;
                num_decode(&r, out, q[0]);
                const uint32_t end = (uint32_t)r.i;
                fputc(1, o); fwrite(&end, 4, 1, o); fwrite(out, 1, q[0], o);
            }
            g_fault = NULL;
            free(out);
        }
        free(in);
    }
    return fclose(o) != 0;
}
