// The sorting library must keep to its memory, also with several threads. Version 2.9.1 didn't: with 8 threads it wrote a few bytes behind the notes
// of its threads, for about one text in 2,000. That is only seen if nothing is left free behind them, so malloc() leaves nothing here.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { PAGE = 4096, ZONE = 4096 };
typedef struct { void *from; size_t n; } Note;
static int outside;
static void *tight(size_t n) {                           // the library takes the first page's start that is 2 bytes or more from here. This is as far from one as can be
    uint8_t *const from = malloc(n + 3 * PAGE + ZONE);
    if (!from) return NULL;
    uint8_t *const at = (uint8_t *)(((uintptr_t)from + sizeof(Note) + PAGE) / PAGE * PAGE + PAGE - 1);
    memcpy(at - sizeof(Note), &(Note){from, n}, sizeof(Note));
    memset(at + n, 0xC3, ZONE);
    return at;
}
static void look(void *p) {
    if (!p) return;
    Note a;
    memcpy(&a, (uint8_t *)p - sizeof a, sizeof a);
    for (int i = 0; i < ZONE; i++) outside += ((uint8_t *)p)[a.n + i] != 0xC3;
    free(a.from);
}
#define malloc tight
#define free look
#include "libsais.c"
#undef malloc
#undef free

static uint64_t state;
static uint32_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 20); }

int main(int argc, char **argv) {                        // sorting FIRST COUNT KINDS WORDS LONGEST THREADS
    enum { MOST = 1 << 20 };
    if (argc != 7) return 2;
    const int first = atoi(argv[1]), texts = atoi(argv[2]), kinds = atoi(argv[3]), count = atoi(argv[4]), longest = atoi(argv[5]), threads = atoi(argv[6]);
    uint8_t *in = malloc(MOST), *one = malloc(MOST), *many = malloc(MOST), *back = malloc(MOST), *words = malloc((size_t)count * 32);
    int32_t *A = malloc((MOST + 1) * 4L), *I = malloc(64 * 4), *J = malloc(64 * 4), *length = malloc((size_t)count * 4);
    int wrong = 0;
    for (int q = first; q < first + texts; q++) {
        state = (uint64_t)q * 0x9E3779B97F4A7C15ull | 1;
        for (int i = 0; i < 9; i++) rnd();
        const int32_t n = MOST / 2 + (int32_t)(rnd() % (MOST / 2));
        for (int i = 0; i < count; i++) { length[i] = 1 + (int)(rnd() % (unsigned)longest); for (int j = 0; j < 32; j++) words[i * 32 + j] = (uint8_t)(32 + rnd() % (unsigned)kinds); }
        for (int i = 0; i < n;) { const int w = (int)(rnd() % (unsigned)count); for (int j = 0; j < length[w] && i < n; j++) in[i++] = words[w * 32 + j]; }
        int32_t r = 2;
        while (r < n / 16) r <<= 1;
        const int rows = (n - 1) / r + 1, before = outside;
        wrong += libsais_bwt_aux(in, one, A, n, 0, NULL, r, I) != 0;
        wrong += libsais_bwt_aux_omp(in, many, A, n, 0, NULL, r, J, threads) != 0;
        wrong += memcmp(one, many, (size_t)n) || memcmp(I, J, (size_t)rows * 4);
        wrong += libsais_unbwt_aux_omp(many, back, A, n, NULL, r, J, threads) || memcmp(in, back, (size_t)n);
        if (outside > before) printf("text %d: %d bytes outside\n", q, outside - before);
    }
    printf("%d wrong, %d bytes outside\n", wrong, outside);
    return wrong || outside;
}
