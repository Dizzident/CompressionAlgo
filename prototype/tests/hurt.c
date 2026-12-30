// hurt LIST SEED COUNT [START]: damages the packed files that LIST names, one in each line, and restores them within this process. That takes a hundredth of the time that a program run for each would.
// With START, the bytes of each file from the 5th to that one are changed one after the other, COUNT times each, and otherwise COUNT files are changed anywhere. Meant to be built with sanitizers.
// 200 at a time are restored by a child, since what the decoder leaves behind when it gives up isn't freed.
#define main fast_main
#include "fast.c"
#undef main
#include <signal.h>
#include <sys/wait.h>

enum { FILES = 20000, BATCH = 200, LARGEST = 200000, SECONDS = 40 };
static uint8_t *file[FILES];
static int64_t size[FILES];
static char name[FILES][300];
static int files;
static uint64_t z;
static uint32_t rnd(uint32_t n) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return n ? (uint32_t)((z * 0x9e3779b97f4a7c15ull) >> 32) % n : 0; }
static void late(int s) { (void)s; (void)!write(2, "no end\n", 7); _exit(77); }
static int64_t place(int64_t n) { const int64_t most[3] = {n - 4, 60, 600}, k = most[rnd(3)]; return 4 + rnd((uint32_t)(k < n - 4 ? k : n - 4)); }     // mostly near the start, where the settings are
static int64_t hurt(uint8_t *x, int64_t n, int64_t room) {
    for (int k = 1 + rnd(3); k; k--) {
        const int64_t p = place(n), q = place(n);
        int64_t m = 1 + rnd(12);
        if (m > n - p) m = n - p;
        switch (rnd(10)) {
        case 0: case 1: x[p] = (uint8_t)rnd(256); break;
        case 2: x[p] ^= 1 << rnd(8); break;
        case 3: for (int i = 0; i < m; i++) x[p + i] = (uint8_t)rnd(256); break;
        case 4: memset(x + p, 255, m); break;
        case 5: memset(x + p, 0, m); break;
        case 6: if (n + m < room) { memmove(x + p + m, x + p, n - p); for (int i = 0; i < m; i++) x[p + i] = (uint8_t)rnd(256); n += m; } break;
        case 7: if (n - m > 40) { memmove(x + p, x + p + m, n - p - m); n -= m; } break;
        case 8: memmove(x + p, x + q, m < n - q ? m : n - q); break;
        default: {                                       // a piece of another file
            const int f = rnd(files); const int64_t a = rnd((uint32_t)size[f]); int64_t l = 1 + rnd(200);
            if (l > size[f] - a) l = size[f] - a;
            if (l > n - p) l = n - p;
            memcpy(x + p, file[f] + a, l);
        }
        }
    }
    return !rnd(12) && n > 60 ? 40 + rnd((uint32_t)(n - 40)) : n;
}
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    FILE *const list = fopen(argv[1], "r");
    const uint64_t seed = strtoull(argv[2], NULL, 10);
    const long start = argc > 4 ? atol(argv[4]) : 0;
    long count = atol(argv[3]), bad = 0;
    while (list && files < FILES && fgets(name[files], sizeof name[0], list)) {
        name[files][strcspn(name[files], "\n")] = 0;
        FILE *const f = fopen(name[files], "rb");
        if (!f) return 2;
        file[files] = malloc(LARGEST); size[files] = fread(file[files], 1, LARGEST, f); fclose(f);
        if (size[files] >= 60 && size[files] < LARGEST) files++;
    }
    if (!files) return 2;
    if (start) count *= files * (start - 4);
    bwtcm_tables(); signal(SIGALRM, late);
    for (long b = 0; b < count; b += BATCH) {
        int p[2];
        long it, last = -1;
        fflush(stdout);
        if (pipe(p)) return 2;
        const pid_t child = fork();
        if (!child) {
            for (it = b; it < b + BATCH && it < count; it++) {
                (void)!write(p[1], &it, sizeof it);
                z = (seed << 40 ^ (uint64_t)it * 0x9e3779b97f4a7c15ull) | 1; for (int i = 0; i < 4; i++) rnd(0);
                const int k = start ? (int)(it % files) : (int)rnd(files);
                int64_t n = size[k], on;
                uint8_t *const x = malloc(n + 4096), *y, *out;
                memcpy(x, file[k], n);
                if (start) { const int64_t at = 4 + it / files % (start - 4); if (at < n) x[at] = (uint8_t)(x[at] + 1 + rnd(255)); }
                else n = hurt(x, n, n + 4096);
                y = malloc(n); memcpy(y, x, n); free(x);           // of the right length, so that a byte read behind it shows
                alarm(SECONDS);
                if (!decompress(y, n, &out, &on)) free(out);
                alarm(0);
                free(y);
            }
            _exit(0);
        }
        close(p[1]);
        while (read(p[0], &it, sizeof it) == sizeof it) last = it;
        close(p[0]);
        int status;
        waitpid(child, &status, 0);
        if (status) { bad++; printf("attempt %ld, status %x%s%s\n", last, status, start ? ", " : "", start ? name[last % files] : ""); }
    }
    printf("%ld attempts on %d files, %ld batches broke off\n", count, files, bad);
    return bad > 0;
}
