// A tree by chance, as 8 bytes.
static void put_tree(ZTree *z, Buf *b) {
    int64_t hist[16];
    uint8_t depth[16];
    const int way = below(4);
    for (int i = 0; i < 16; i++) hist[i] = way == 0 ? 1 : way == 1 ? 1 << (15 - i) : way == 2 ? below(1000) : 1 << below(16);
    ztree_depths(hist, 16, depth);
    int leaf = 0, node = 1;
    ztree_build(z, depth, &leaf, &node, 0, 16);
    for (int i = 0; i < 16; i += 2) { uint8_t v = (uint8_t)(depth[i] | depth[i + 1] << 4); put(b, &v, 1); }
}
// Made-up sound, coded by lap_block() and lap_rest() of prototype/fast/lapped.h. The spans are three numbers for each run: where its first block lies after
// the last one before, how many blocks it has, and what the first is.
typedef struct { Buf trees, spans, stream, samples; int runs; int64_t N, left; } Sound;
// most: how many samples there are, or -1 if that is up to chance.
static Sound made_sound(int64_t most) {
    LapPredictor *m = malloc(sizeof *m);
    lap_predictor(m);
    Sound s = {0};
    for (int t = 0; t < 2; t++) put_tree(&m->zt[t], &s.trees);
    s.runs = 1 + (below(3) ? 0 : below(5));
    LapBlk *blk = calloc(4096, sizeof *blk);
    int num[8], cnt = 0;
    int64_t at = 0;
    const int stay = 1 + below(12), gap = below(3) ? 1 : 3000;
    for (int i = 0; i < s.runs; i++) {
        const int64_t room = most < 0 ? gap : most - at + 1;
        const int start = below(gap < room ? gap : room), first = below(4), n = 1 + below(below(2) ? 12 : 60);
        LapBlk *b = blk + cnt;
        for (num[i] = 0; num[i] < n; num[i]++) {
            const int j = num[i];
            if (j) b[j] = (LapBlk){b[j - 1].c + (lp_m(b[j - 1].t) + lp_m(b[j - 1].r)) / 2, b[j - 1].r, b[j - 1].t, 0};
            else b[j] = (LapBlk){at + start, (uint8_t)(first & 1), (uint8_t)(first >> 1), 0};
            if (most >= 0 && b[j].c > most) break;
            b[j].r = below(stay) ? b[j].t : !b[j].t;
        }
        const uint32_t span[3] = {(uint32_t)start, (uint32_t)num[i], (uint32_t)first};
        put(&s.spans, span, 12);
        s.left += start;
        at = b[num[i] - 1].c;
        cnt += num[i];
    }
    const int64_t N = s.N = most < 0 ? at + (below(2) ? 0 : below(2000)) : most;
    s.left += N - at;
    double *sum = calloc((size_t)N + 1, 8);
    int16_t *x = calloc((size_t)N + 1, 2), *q = malloc(2 * 64 * LP_LONG), *lev = malloc(2 * 64 * LP_LONG), y[LP_POSTS];
    Coder c;
    coder_init_enc(&c, 1 << 23);
    const int loud = below(6), posts = 1 + below(4), wrong = below(5), high = 40 + below(88);
    for (int i = 0, k = 0; i < s.runs; i++) {
        LapBlk *b = blk + k;
        int16_t *qq = q, *ll = lev;
        for (int j = 0; j < num[i]; j++) {
            const int t = b[j].t, M = lp_m(t), end = below(3) ? below(M + 1) : below(9) ? 0 : M;
            for (int p = 0; p < LP_POSTS; p++) y[p] = (int16_t)(p == 0 || p == LP_NX[t] - 1 || !below(posts) ? (below(20) ? high - below(high < 30 ? high : 30) : below(128)) : -1);
            for (int p = 0; p < M; p++) {
                const int bits = p < end ? below(loud == 5 ? 16 : 2 + 2 * loud) * !!below(4) : 0, v = bits ? 1 << (bits - 1) | below(1 << (bits - 1)) : 0;
                qq[p] = (int16_t)(below(2) ? v : -v);
            }
            lap_block(m, &c, b + j, y, ll, qq);
            qq += M; ll += M;
        }
        lap_synth(b, num[i], q, lev, sum, N);
        for (int64_t p = b->c; p < b[num[i] - 1].c; p++) {
            const double r = nearbyint(sum[p]);
            const int v = r > 32767 ? 32767 : r < -32768 ? -32768 : (int)r;
            x[p] = (int16_t)(v + (wrong == 0 ? 0 : below(wrong == 1 ? 100 : 3) ? 0 : wrong == 4 ? below(65536) : below(7) - 3));
        }
        lap_rest(m, &c, sum, x, b->c, b[num[i] - 1].c);
        put(&s.samples, x + b->c, 2 * (size_t)(b[num[i] - 1].c - b->c));
        k += num[i];
    }
    const int64_t size = coder_finish(&c);
    put(&s.stream, c.out, (size_t)size);
    free(m); free(blk); free(sum); free(x); free(q); free(lev); free(c.out);
    return s;
}
static void free_sound(Sound *s) { free(s->trees.p); free(s->spans.p); free(s->stream.p); free(s->samples.p); }
