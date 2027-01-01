// made_up chain FILE LENGTH RECORDS COLUMNS       a file that says it holds so many records, with columns of single bytes that are all 0. The checksum is wrong
// made_up cosines FILE LENGTH GROUPS ACROSS BANDS   a valid file with one camera picture of empty blocks
// made_up lzw FILE SYMBOLS NOTES                   40 bytes, with a stream of LZW that says it has so many symbols and notes. There are no symbols
// Files that no packer writes, to see what restoring takes for them. All are from the port to Rattle.
#define main fast_main
#include "fast.c"
#undef main

static void begin(Buf *b, int64_t n, uint32_t sum) { put(b, "FST5", 4); put_u64(b, (uint64_t)n); put(b, &sum, 4); }

static void chain(Buf *b, int64_t n, int64_t m, int columns) {
    ChGram g = {.l = {1, 1, 0, 1}, .nf = 0};
    ChTable *t = got(calloc(1, sizeof *t));
    uint8_t *const zeros = got(calloc(1, (size_t)m + 1)), *const ends = got(calloc(1, (size_t)m + 1));
    begin(b, n, 0);
    put_u64(b, PATH_CHAIN);
    const int64_t head[] = {1, 1, 0, 1, 0, 0, 0, m, m, columns};
    for (int k = 0; k < 10; k++) put_u64(b, (uint64_t)head[k]);
    t->nc = columns;
    for (int j = 0; j < columns; j++) {
        put_u64(b, CH_RAW); put_u64(b, 0); put_u64(b, 0); put_u64(b, 1);
        t->c[j] = (ChCol){.type = CH_RAW, .field = -1, .len = 1}; t->x[j] = zeros;
    }
    for (int k = 0; k < 3; k++) put_u64(b, 0);
    Coder c; int lag = 0;
    coder_init_enc(&c, 1 << 20);
    ch_columns(t, &g, &c, ends, m, &lag);
    const int64_t size = coder_finish(&c);
    put_u64(b, (uint64_t)size); put(b, c.out, (size_t)size);
}

static int cosines(Buf *b, int64_t n, int64_t groups, int64_t across, int bands) {
    uint8_t *const out = got(calloc((size_t)n + 32, 1));
    out[0] = 1; out[17] = 1;                              // two tables of one code each, and a byte between them and the codes
    const int64_t at = 35;
    CsNotes c = {.at = at, .order = 4, .groups = groups, .across = across, .back = {35, 18}};
    CsTable t[4]; CsCodes codes;
    if (!cs_codes(out + at, at, &c, t, &codes)) return 1;
    int16_t *const x = got(calloc((size_t)groups * 64, 2));
    c.raw = cs_write(out + at, n - at, &codes, x, groups, 0, 0);
    if (c.raw < 0) return 1;
    const int64_t left = n - c.raw;
    uint8_t *const rest = got(calloc((size_t)left + 32, 1));
    memcpy(rest, out, (size_t)at); memcpy(rest + at, out + at + c.raw, (size_t)(left - at));
    Buf in = {0};
    begin(b, n, check_sum(out, n));
    put_u64(b, PATH_COSINES); put_u64(b, (uint64_t)left);
    g_held = 0; g_hold_most = hold_limit(n); g_rest = 1;
    compress_body(rest, left, &in, NULL, 0);
    put_u64(b, (uint64_t)in.n); put(b, in.p, (size_t)in.n);
    const int64_t head[] = {1, at, 0, 4, groups, across, 0, 0, c.back[0], c.back[1], c.back[2], c.back[3], c.back[4], c.back[5], bands * 4};
    for (int k = 0; k < 15; k++) put_u64(b, (uint64_t)head[k]);
    for (int k = 0; k < bands; k++) {
        CsBand *const d = got(calloc(1, sizeof *d));
        cs_band(d, &c, bands, k, 0, x, out + at);
        coder_init_enc(&d->coder, 1 << 24);
        cs_band_code(d); coder_finish(&d->coder); cs_band_done(d);
        put_u64(b, (uint64_t)d->coder.o); put(b, d->coder.out, (size_t)d->coder.o);
        free(d->coder.out); free(d);
    }
    return 0;
}

static void lzw(Buf *b, int64_t symbols, int64_t notes) {
    DfPredictor *const m = got(malloc(sizeof *m));
    Coder c;
    df_predictor(m);
    coder_init_enc(&c, 1 << 24);
    df_num(m, &c, 4, 1); open_mode(m, &c, OPEN_LZW, 6);
    df_num(m, &c, 6, (uint64_t)symbols); df_num(m, &c, 7, 0); df_num(m, &c, 7, 0);
    const int flags[] = {12, 34, 35, 36, 37};
    for (int k = 0; k < 5; k++) df_flag(m, &c, flags[k], k == 1);          // it has notes, and no habits
    df_num(m, &c, 8, (uint64_t)notes);
    for (int64_t i = 0; i < notes; i++) { df_num(m, &c, 9, 0); df_num(m, &c, 10, 0); }
    const int64_t size = coder_finish(&c);
    begin(b, 40, 0);
    put_u64(b, PATH_OPEN); put_u64(b, 1); put_u64(b, (uint64_t)size); put(b, c.out, (size_t)size);
    put_u64(b, 1); put_u64(b, 2); put_u64(b, PATH_STORE); put(b, "\x08", 1);     // the byte before the stream; then no texts and no symbols
    put_u64(b, 0); put_u64(b, 0);
}

int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables(); lap_init(); g_threads = 1;
    Buf b = {0};
    if (argc == 5 && !strcmp(argv[1], "lzw")) lzw(&b, atoll(argv[3]), atoll(argv[4]));
    else if (argc == 6 && !strcmp(argv[1], "chain")) chain(&b, atoll(argv[3]), atoll(argv[4]), atoi(argv[5]));
    else if (argc != 7 || cosines(&b, atoll(argv[3]), atoll(argv[4]), atoll(argv[5]), atoi(argv[6]))) return 1;
    FILE *const f = fopen(argv[2], "wb");
    return !f || fwrite(b.p, 1, (size_t)b.n, f) != (size_t)b.n || fclose(f);
}
