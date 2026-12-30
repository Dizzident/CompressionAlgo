// The C side of the trial of the finder of frames: frames FILE... says the same by frames.h of prototype/fast. Built with -DVF_LOUD it also says why.
#define _GNU_SOURCE
#include <stdio.h>
#ifdef VF_LOUD
#define VF_SAY(...) fprintf(stderr, __VA_ARGS__)
#endif
#define main fast_main
#include "fast.c"
#undef main
// The next version of the C code also says whether it is a still picture; here nobody asks.
typedef int Find3(const uint8_t *, int64_t, VFound *);
typedef int Find4(const uint8_t *, int64_t, VFound *, VFound *);
static int find(const uint8_t *in, int64_t n, VFound *v) { return _Generic(&vf_find, Find3 *: ((Find3 *)(void *)vf_find)(in, n, v), default: ((Find4 *)(void *)vf_find)(in, n, v, NULL)); }
int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        FILE *const f = fopen(argv[a], "rb");
        fseek(f, 0, SEEK_END);
        const int64_t n = ftell(f);
        rewind(f);
        uint8_t *const in = malloc((size_t)n + 1);           // not one byte more, so that reading behind it is seen
        if ((int64_t)fread(in, 1, (size_t)n, f) != n) return 1;
        fclose(f);
        VFound v = {0};
        if (!find(in, n, &v)) printf("none\n");
        else {
            printf("%s row %d wide %d apart %d rows %d bits %d bytes %lld spare %d sure %d frames %d", v.kind, v.q.R, v.q.wide, v.dx, v.h.p[0].H, v.h.bits, (long long)v.bytes, v.pad, v.sure != 0, v.frames);
            for (int k = 0; k < v.h.planes; k++) printf(" [%dx%d at %lld step %d row %lld]", v.h.p[k].W, v.h.p[k].H, (long long)v.l.at[k], v.l.dx[k], (long long)v.l.line[k]);
            printf(":");
            for (int i = 0; i < v.frames; i++) printf(" %lld", (long long)v.from[i]);
            printf("\n");
            free(v.from);
        }
        free(in);
    }
    return 0;
}
