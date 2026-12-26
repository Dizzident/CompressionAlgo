// peak PROGRAM ARGS.. : runs a program and says how much memory it had at its peak, in KiB, and its seconds. Python can't tell for a small one, as the system counts the memory of
// the process that starts another as that one's, too, and Python has 30 MB and more.
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
int main(int argc, char **argv) {
    struct timespec a, b;
    struct rusage u;
    int status;
    if (argc < 2) return 2;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const pid_t p = fork();
    if (p < 0) return 2;
    if (!p) { execvp(argv[1], argv + 1); _exit(127); }
    if (wait4(p, &status, 0, &u) != p) return 2;
    clock_gettime(CLOCK_MONOTONIC, &b);
    fprintf(stderr, "peak %ld KiB %.3f s\n", u.ru_maxrss, (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) / 1e9);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
