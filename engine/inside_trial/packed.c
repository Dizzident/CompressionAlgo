// `packed CASES BLOCKS` packs each of the texts in CASES with prototype/fast/fast.c, and writes the blocks to BLOCKS, both with 4 bytes for the length in
// front. Where a path holds what another one packed, and that one isn't ported yet, the data stands there as it is instead (path 0). So what C's
// packers write for the ported paths stays as they wrote it. Between the length and the block, 8 bytes say how much memory C says that it takes.
//  packed.py makes the changed fast.c.
#define main fast_main
#include "fast.c"
#undef main
static Buf g_made;                 // the block so far
static int64_t g_from;             // up to where it has been taken from C's
static int g_whole = 1;             // whether what is read now is taken as a whole, or not at all
static int64_t g_count[28];        // how often each path was met, and sound that went through a codec
static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {
    const int64_t at = r->i;
    Rd q = *r;
    const int64_t path = (int64_t)get_u64(&q);
    if (!g_whole) g_count[path]++;
    if (g_whole || path == PATH_TURN || path == PATH_RANKS || path == PATH_UNIT || path == PATH_NUM || path == PATH_GRID || path == PATH_REL || path == PATH_JUMPS || path == PATH_LINKS ||
        path == PATH_DIFF || path == PATH_WORDS || path == PATH_WRAP || path == PATH_DECIMALS || path == PATH_TEXT) { taken_body(r, out, n, depth); return; }
    put(&g_made, r->p + g_from, (size_t)(at - g_from));
    g_whole = 1;
    taken_body(r, out, n, depth);
    g_whole = 0;
    if (path == PATH_STORE || path == PATH_BYTES || path == PATH_BWT || path == PATH_FEW || path == PATH_BITS || path == PATH_CM) put(&g_made, r->p + at, (size_t)(r->i - at));
    else { put_u64(&g_made, PATH_STORE); put(&g_made, out, (size_t)n); }
    g_from = r->i;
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
        pack(in, n, NULL, &b, NULL);
        const int64_t most = ((g_need >> 20) + 1) << 20;                // as blocks.h counts it
        Rd head = {b.p, b.n, 0};
        get_u64(&head); get_bytes(&head, 4);
        g_made.n = 0; g_from = 0; g_whole = 0;
        uint8_t *out = NULL;
        int64_t m = 0;
        if (unpack(b.p, b.n, most, &out, &m) || m != n || memcmp(in, out, n)) { fprintf(stderr, "C can't restore what it packed\n"); return 1; }
        put(&g_made, b.p + g_from, (size_t)(b.n - g_from));
        const uint32_t size = (uint32_t)g_made.n;
        fwrite(&size, 1, 4, o); fwrite(&most, 1, 8, o); fwrite(g_made.p, 1, size, o);
        g_whole = 1;
        free(in); free(out); free(b.p);
    }
    for (int k = 0; k < 28; k++) if (g_count[k]) printf("%d:%lld ", k, (long long)g_count[k]);
    printf("\n");
    return fclose(o) != 0;
}
