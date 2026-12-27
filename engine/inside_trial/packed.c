// `packed CASES BLOCKS` packs each of the texts in CASES with prototype/fast/fast.c, and writes the blocks to BLOCKS, both with 4 bytes for the length in
// front. Between the length and the block, 8 bytes say how much memory C says that it takes. It says how often each path was met.
//  packed.py makes the changed fast.c.
#define main fast_main
#include "fast.c"
#undef main
static int64_t g_count[29];        // how often each path was met, and sound that went through a codec
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {
    Rd q = *r;
    g_count[get_u64(&q)] += g_lapped_whole;
    taken_body(r, out, n, depth);
}
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables();
    g_threads = 1;
    FILE *const f = fopen(argv[1], "rb"), *const o = fopen(argv[2], "wb");
    uint32_t n;
    while (fread(&n, 1, 4, f) == 4) {
        uint8_t *const in = malloc(n + 32);
        if (fread(in, 1, n, f) != n) return 1;
        Buf b = {0};
        g_lapped_whole = 0;                                                    // packers restore parts too, which don't count
        pack(in, n, NULL, &b, NULL);
        g_lapped_whole = 1;
        const int64_t most = (((g_need > fb_takes(n) ? g_need : fb_takes(n)) >> 20) + 1) << 20;                // as blocks.h counts it
        uint8_t *out = NULL;
        int64_t m = 0;
        if (unpack(b.p, b.n, most, &out, &m) || m != n || memcmp(in, out, n)) { fprintf(stderr, "C can't restore what it packed\n"); return 1; }
        const uint32_t size = (uint32_t)b.n;
        fwrite(&size, 1, 4, o); fwrite(&most, 1, 8, o); fwrite(b.p, 1, size, o);
        free(in); free(out); free(b.p);
    }
    for (int k = 0; k < 29; k++) if (g_count[k]) printf("%d:%lld ", k, (long long)g_count[k]);
    printf("\n");
    return fclose(o) != 0;
}
