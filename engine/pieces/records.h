// Records whose columns are of several kinds, some of them noise, and path 6 for them in any number of parts: cm_encode makes more than one part of large
// data only. After fast.c and chance.h.
static int data_in_records(uint8_t *t, int64_t n) {
    const int R = below(8) ? 1 + below(1 + below(200)) : 1 + below(1 + below(70000));
    int kind[256], more[256]; uint8_t at[256];
    for (int k = 0; k < 256; k++) { kind[k] = below(7); more[k] = below(8); at[k] = (uint8_t)rnd(); }
    for (int64_t i = 0; i < n; i++) {
        const int k = (int)(i % R) & 255;
        const uint8_t above = i >= R ? t[i - R] : 0, before = i ? t[i - 1] : 0;
        if (!below(5000)) kind[k] = below(7);
        t[i] = kind[k] <= 1 ? (uint8_t)rnd() : kind[k] == 2 ? at[k] : kind[k] == 3 ? (uint8_t)(above + more[k]) : kind[k] == 4 ? (uint8_t)(before * 7 + 3)
             : kind[k] == 5 ? (below(4) ? above : (uint8_t)rnd()) : (uint8_t)(rnd() & rnd() & 15);
    }
    return R;
}
static void in_records(const uint8_t *t, int64_t n, int R, int S, Buf *out) {
    const int64_t per = (n / S + R - 1) / R * R;
    Buf all = {0};
    put_u64(out, R); put_u64(out, S);
    for (int k = 0; k < S; k++) {
        const int64_t st = k * per, len = st >= n ? 0 : (n - st < per || k == S - 1 ? n - st : per);
        uint8_t *work = malloc(len + 1);
        Coder c;
        memcpy(work, t + (len ? st : 0), len);
        coder_init_enc(&c, 2 * len + 64);
        reccm_run(&c, work, len, R);
        const int64_t size = coder_finish(&c);
        put_u64(out, size); put(&all, c.out, size);
        free(c.out); free(work);
    }
    put(out, all.p, all.n);
    free(all.p);
}
