// Put before the engine's sources: at the call of pread() that CHANGE_AT names, the file that is read changes as CHANGE says: "x AT LENGTH ..." turns the bits of such stretches, "s SIZE" cuts it or makes it longer
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <unistd.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
static ssize_t changing_pread(int fd, void *to, size_t n, off_t at) {
    static int calls;
    const char *const when = getenv("CHANGE_AT"), *what = getenv("CHANGE"), *const name = getenv("CHANGE_FILE");
    if (when && what && name && __atomic_add_fetch(&calls, 1, __ATOMIC_SEQ_CST) == atoi(when)) {
        const int f = open(name, O_RDWR); long a, b; int used;
        if (*what == 's') { if (ftruncate(f, atol(what + 2))) abort(); }
        else for (what++; sscanf(what, "%ld %ld%n", &a, &b, &used) == 2; what += used) {
            unsigned char *const p = malloc((size_t)b);
            if (pread(f, p, (size_t)b, a) != b) abort();
            for (long i = 0; i < b; i++) p[i] ^= 0x55;
            if (pwrite(f, p, (size_t)b, a) != b) abort();
            free(p);
        }
        close(f);
        fprintf(stderr, "[changed]");
    }
    return pread(fd, to, n, at);
}
#define pread changing_pread
