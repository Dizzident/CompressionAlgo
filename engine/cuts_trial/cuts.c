// The C side of the trial of cuts: cuts THREADS FILE... says where cuts.h of prototype/fast cuts the first 32 MiB of each file.
#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    g_threads = atoi(argv[1]);
    for (int a = 2; a < argc; a++) {
        FILE *const f = fopen(argv[a], "rb");
        uint8_t *const in = malloc((1 << 25) + 80);
        const int64_t n = (int64_t)fread(in, 1, 1 << 25, f);
        int64_t cut[CU_MOST];
        const int k = cu_find(in, n, cut);
        printf("cuts");
        for (int i = 0; i < k; i++) printf(" %lld", (long long)cut[i]);
        printf("\n");
        free(in); fclose(f);
    }
}
