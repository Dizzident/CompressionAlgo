// The C side of the trial of path 25: entry SIZE FILE... says the same by middle.h of prototype/fast.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    const int64_t size = atoll(argv[1]);
    df_init();
    MiPlace *last = malloc(sizeof *last), *p = malloc(sizeof *p);
    for (int a = 2; a < argc; a++) {
        FILE *const f = fopen(argv[a], "rb");
        fseek(f, 0, SEEK_END);
        const int64_t all = ftell(f);
        rewind(f);
        uint8_t *const in = malloc((size_t)all + 80);
        if ((int64_t)fread(in, 1, (size_t)all, f) != all) return 1;
        fclose(f);
        printf("file\n");
        for (int64_t at = 0; at < all; at += size) {         // from here on as in fb_place()
            const int64_t m = least(size, all - at), before = at ? size : 0, some = m < 4 * MI_REACH ? m : 4 * MI_REACH;
            uint8_t *const d = got(malloc((size_t)m)), *const x = got(malloc((size_t)(before + some)));
            memcpy(d, in + at, (size_t)m);
            memcpy(x, in + at - before, (size_t)(before + some));
            p->bit = mi_find(d, m); p->have = -1;
            if (at && p->bit >= 0) mi_enter(x, before + some, before, last, p);
            printf("%lld", (long long)at);
            if (p->bit >= 0) {
                if (p->have < 0) printf(" bit %lld, text not known", (long long)p->bit);
                else printf(" bit %lld, text %d:%08x", (long long)p->bit, p->have, check_sum(p->text, p->have));
                const int64_t b = p->bit >> 3;
                uint8_t *const y = got(malloc((size_t)m + MI_BLOCK));
                memcpy(y, d, (size_t)b);
                const int k = mi_put(y + b, d, m - b, p);
                printf(", %lld %d %d, %lld:%08x", (long long)p->bit, d[b] & ((1 << (p->bit & 7)) - 1), k, (long long)(m + k), check_sum(y, m + k));
                free(y);
            }
            printf("\n");
            free(d); free(x);
            MiPlace *const t = last; last = p; p = t;
        }
        free(in);
    }
    free(last); free(p);
    return 0;
}
