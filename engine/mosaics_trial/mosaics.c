// The C side of the trial of engine/mosaics: the pictures of cosines that prototype/fast finds in data, one line for each. See compare.py.
#define main fast_main
#include "fast.c"
#undef main
static uint32_t sum(const uint8_t *p, int64_t n) {
    uint32_t s = 0x811c9dc5;
    for (int64_t i = 0; i < n; i++) s = (s ^ p[i]) * 0x01000193;
    return s;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    bwtcm_tables();
    reccm_tables();
    grid_tables();
    df_init();
    cs_tables();
    dw_tables();
    g_hold_most = 1LL << 40;
    g_threads = 1;
    FILE *const f = fopen(argv[1], "rb"), *const to = fopen(argv[2], "w");
    if (!f || !to) return 3;
    uint32_t n;
    double all = 0;
    while (fread(&n, 4, 1, f) == 1) {
        uint8_t *const in = calloc((size_t)n + 64, 1);
        if (fread(in, 1, n, f) != n) return 3;
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        CsFinder s = cs_finder(n);
        CsNotes c;
        for (int64_t from = 0; cs_find(&s, in, n, from, &c); from = c.at + c.raw) {
            #define SAY(v) fprintf(to, "%lld ", (long long)(v))
            SAY(c.at); SAY(c.raw); SAY(c.order); SAY(c.groups); SAY(c.across); SAY(c.every); SAY(c.spare);
            for (int k = 0; k < 6; k++) SAY(c.back[k]);
            SAY(c.passes); SAY(c.cut[0]); SAY(c.cut[1]);
            for (int k = 0; k < c.passes; k++) { const CsPass *const p = &c.pass[k]; SAY(p->at); SAY(p->raw); SAY(p->color); SAY(p->from); SAY(p->to); SAY(p->more); SAY(p->back[0]); SAY(p->back[1]); }
            uint32_t sum = 0x811c9dc5;
            for (int64_t i = 0; i < c.groups * CS_ORDERS[c.order].n * 64; i++) sum = (sum ^ (uint16_t)s.x.x[i]) * 0x01000193;
            SAY(sum);
            fprintf(to, "\n");
        }
        cs_finder_done(&s);
        Buf out = {0};
        if (cosines_encode(in, n, &out, 0)) {
            Rd r = {out.p, out.n, 0};
            get_u64(&r); get_u64(&r); get_u64(&r);
            const long long count = (long long)get_u64(&r);
            fprintf(to, "1 %lld %lld %lld %u %u \n", count, (long long)g_left.n, (long long)(r.n - r.i), sum(g_left.p, g_left.n), sum(r.p + r.i, r.n - r.i));
        }
        free(out.p);
        clock_gettime(CLOCK_MONOTONIC, &b);
        all += (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
        fprintf(to, "-\n");
        free(in);
    }
    printf("%.0f\n", all);
    return fclose(to) ? 3 : 0;
}
