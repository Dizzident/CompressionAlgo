// blocks.h: files of any size. A large file is cut into blocks, and each is packed by itself, as a small file is. So the memory that it takes depends on the size of the blocks and on how
// many are packed at once, and not on the file. Blocks are read, packed and written while others still are, and each has its own checksum.
//
// The format: "FSTB" and the file's length; for each block its packed length, how many MiB of memory restoring it takes, how long its list of copies is (far.h), and the block, as after the
// "FST5" of a small file: length, checksum, data. If it has a list, that comes before the block, after the length of the part of the file that both make up and the list's checksum. After the
// last block there is a 0, and a checksum of four numbers for each block: its checksum, the MiB, and the length of that part and the list's checksum, or two zeros. A file that is one block is
// packed as "FST5", as ever.
//
// The blocks are all as long as each other, up to a byte. But where a file holds video, they begin where frames do, and they are longer, since each has to begin with a frame that is coded alone.
//
// Either may be split into parts, OUT.001 and so on, all of the same size but the last. They are slices and nothing more: joined, they are the packed file.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef FILE_BLOCK
#define FILE_BLOCK (32ll << 20)
#endif
#ifndef FILE_PART
#define FILE_PART 1024                                   // the smallest part
#endif
enum { FILMS_AT_ONCE = 4 };                              // as many blocks of video are restored at the same time, with at least two threads each
#ifndef FILM_BLOCK
#define FILM_BLOCK (256ll << 20)
#endif
static int64_t fb_from(int64_t n, int64_t blocks, int64_t k) { return (int64_t)((__int128)n * k / blocks); }

// The name of a part. No printf, since a signal may ask for it.
static void fb_name(char *to, const char *base, int k) {
    const size_t n = strlen(base);
    int digits = 3;
    for (int q = 1000; digits < 9 && k >= q; q *= 10) digits++;
    memcpy(to, base, n);
    to[n] = '.'; to[n + 1 + digits] = 0;
    for (int d = digits; d > 0; d--, k /= 10) to[n + d] = (char)('0' + k % 10);
}
enum { FB_NAME = 16 };                                   // what it adds
// The highest part of that name that there is, or 0; -1 if the folder can't be listed. An unrelated file may have such a name: log.2024 beside log.001.
static int fb_last(const char *base) {
    const char *const slash = strrchr(base, '/'), *const own = slash ? slash + 1 : base;
    char *const dir = slash ? strndup(base, (size_t)(slash - base) + 1) : strdup("."), *const is = got(malloc(strlen(own) + FB_NAME));
    DIR *const d = opendir(got(dir));
    int last = 0;
    for (struct dirent *e; d && (e = readdir(d));) {
        if (strncmp(e->d_name, own, strlen(own)) || e->d_name[strlen(own)] != '.' || strlen(e->d_name) > strlen(own) + 10) continue;
        const int k = atoi(e->d_name + strlen(own) + 1);
        if (k <= last) continue;
        fb_name(is, own, k);
        if (!strcmp(is, e->d_name)) last = k;
    }
    if (d) closedir(d); else last = -1;
    free(dir); free(is);
    return last;
}

static int fb_read(int fd, void *to, int64_t n, int64_t at) {        // all of it, or 0
    for (uint8_t *p = to; n > 0;) {
        const ssize_t k = pread(fd, p, (size_t)(n < 1 << 30 ? n : 1 << 30), at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { if (!k) errno = EIO; return 0; }   // it has got shorter
        p += k; at += k; n -= k;
    }
    return 1;
}
static int fb_write(int fd, const void *from, int64_t n, int64_t at) {     // at < 0: where the last one ended
    for (const uint8_t *p = from; n > 0;) {
        const size_t some = (size_t)(n < 1 << 30 ? n : 1 << 30);
        const ssize_t k = at < 0 ? write(fd, p, some) : pwrite(fd, p, some, at);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return 0;
        p += k; n -= k;
        if (at >= 0) at += k;
    }
    return 1;
}

// What is read: a file, or the parts of one. There may be more parts than files that can be open at once, so each is opened when it is needed.
typedef struct { int fd, parts; int64_t n, *from; char *base; } FbIn;
static int fb_say(const char *what) { perror(what); return 1; }
static int fb_open(FbIn *in, const char *name, int joined) {         // joined: parts count as one file. Says itself what is wrong
    struct stat st;
    *in = (FbIn){.fd = -1};
    const size_t len = strlen(name);
    const int there = !stat(name, &st), first = len > 4 && !strcmp(name + len - 4, ".001");
    if (joined && (first || !there)) {
        in->base = got(strndup(name, first ? len - 4 : len));
        char *const part = got(malloc(len + FB_NAME));
        const int last = fb_last(in->base);
        int64_t longest = 0, some = 0;
        in->from = got(malloc(sizeof *in->from));
        for (int k = 0; fb_name(part, in->base, k + 1), !stat(part, &st); k++) {
            some = st.st_size;
            if (!k) longest = some;
            in->from[k] = in->n;
            in->from = got(realloc(in->from, (size_t)(k + 2) * sizeof *in->from));
            in->from[k + 1] = in->n += some;
            in->parts = k + 1;
        }
        // All parts but the last are as long as the first. So after a shorter one there are no more, and what has a higher number is something else.
        if (last > in->parts && !(in->parts > 1 && some < longest)) {
            fprintf(stderr, "%s is missing", part);
            fb_name(part, in->base, last);
            fprintf(stderr, ", unless %s is something else. Then it has to be moved away\n", part);
            return 0;
        }
        if (in->parts) { free(part); return 1; }
        free(part);
    }
    if (joined && !first) {
        char *const part = got(malloc(len + FB_NAME));
        fb_name(part, name, 1);
        if (!access(part, F_OK)) fprintf(stderr, "there are parts of a %s too. This is the file itself, and %s stands for the parts\n", name, part);
        free(part);
    }
    in->fd = open(name, O_RDONLY);
    if (in->fd < 0 || fstat(in->fd, &st)) { fb_say(name); return 0; }
    if (!S_ISREG(st.st_mode)) { fprintf(stderr, "%s: not a file\n", name); return 0; }
    in->n = st.st_size;
    return 1;
}
static int fb_get(const FbIn *in, uint8_t *to, int64_t n, int64_t at) {
    if (!in->parts) return fb_read(in->fd, to, n, at);
    int low = 0, high = in->parts;
    while (high - low > 1) { const int mid = (low + high) / 2; if (in->from[mid] <= at) low = mid; else high = mid; }
    char *const part = got(malloc(strlen(in->base) + FB_NAME));
    int ok = 1;
    for (int k = low; ok && n > 0; k++) {
        if (k >= in->parts) { errno = EIO; ok = 0; break; }
        const int64_t some = in->from[k + 1] - at < n ? in->from[k + 1] - at : n;
        fb_name(part, in->base, k + 1);
        const int fd = open(part, O_RDONLY);
        ok = fd >= 0 && fb_read(fd, to, some, at - in->from[k]);
        if (fd >= 0) close(fd);
        to += some; at += some; n -= some;
    }
    free(part);
    return ok;
}
static void fb_close(FbIn *in) { if (in->fd >= 0) close(in->fd); free(in->from); free(in->base); }

// What is written stands under another name until all of it is right, so a file that can't be restored leaves nothing behind, and an older file of that name stays.
static char *volatile fb_part, *fb_one;                  // that name, and room for the name of a part of it
static volatile int fb_parts;                            // 0: not split
static void fb_drop(void) {
    if (!fb_part) return;
    if (!fb_parts) unlink(fb_part);
    for (int k = 1; k <= fb_parts; k++) { fb_name(fb_one, fb_part, k); unlink(fb_one); }
    fb_part = NULL;
}
static void fb_stop(int s) { fb_drop(); signal(s, SIG_DFL); raise(s); }
typedef struct { int fd, plain; int64_t part, room; char *to; } FbOut;         // plain: a file, and not a pipe or a device. part: how long each part is, or 0; room: what is left of this one
static int fb_next(FbOut *o) {                           // begins a part
    if (o->fd >= 0 && close(o->fd)) return 0;
    fb_name(fb_one, fb_part, ++fb_parts);
    o->fd = open(fb_one, O_WRONLY | O_CREAT | O_EXCL, 0666);
    o->room = o->part;
    return o->fd >= 0;
}
static int fb_create(FbOut *o, const char *to, int64_t part) {
    struct stat st;
    *o = (FbOut){.fd = -1, .plain = 1, .part = part};
    const int there = !part && !stat(to, &st);
    if (there && !S_ISREG(st.st_mode)) { o->plain = 0; o->fd = open(to, O_WRONLY); return o->fd >= 0; }
    o->to = there ? realpath(to, NULL) : strdup(to);     // through a link
    if (!o->to) return 0;
    char *const name = got(malloc(strlen(o->to) + 32));
    sprintf(name, "%s.part%ld", o->to, (long)getpid());
    fb_one = got(malloc(strlen(name) + FB_NAME));
    atexit(fb_drop);
    signal(SIGINT, fb_stop); signal(SIGTERM, fb_stop); signal(SIGHUP, fb_stop); signal(SIGABRT, fb_stop); signal(SIGPIPE, fb_stop);
    if (part) { fb_part = name; return fb_next(o); }
    o->fd = open(name, O_RDWR | O_CREAT | O_EXCL, there ? st.st_mode & 0777 : 0666);
    if (o->fd < 0) { free(name); return 0; }
    fb_part = name;
    return 1;
}
static int fb_add(FbOut *o, const uint8_t *p, int64_t n) {           // behind what is there
    if (!o->part) return fb_write(o->fd, p, n, -1);
    while (n > 0) {
        if (!o->room && !fb_next(o)) return 0;
        const int64_t some = n < o->room ? n : o->room;
        if (!fb_write(o->fd, p, some, -1)) return 0;
        p += some; n -= some; o->room -= some;
    }
    return 1;
}
static int fb_rename(const char *from, const char *to) { // but never over a file that is there
#ifdef RENAME_NOREPLACE
    if (!renameat2(AT_FDCWD, from, AT_FDCWD, to, RENAME_NOREPLACE)) return 1;
    if (errno != EINVAL && errno != ENOSYS) return 0;    // else not every file system has that
#endif
    struct stat st;
    if (!lstat(to, &st)) { errno = EEXIST; return 0; }
    return !rename(from, to);
}
// `c --check`: another process, begun before anything is packed, restores the packed file and compares it with the original before it gets its name. So it finds what anyone would find who
// restores it later: it shares nothing with the packer.
static int fb_checker = -1;                              // where that process waits for the name of the packed file
static pid_t fb_checker_is;
static char *fb_begin_check(void) {                      // gives that name in the new process, and NULL in this one
    int way[2];
    if (pipe(way) || (fb_checker_is = fork()) < 0) { perror("the check"); exit(1); }
    if (fb_checker_is) { close(way[0]); fb_checker = way[1]; return NULL; }
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    close(way[1]);
    Buf name = {0};
    char some[256];
    for (ssize_t k; (k = read(way[0], some, sizeof some)) > 0;) put(&name, some, k);
    if (!name.n) exit(1);                                // nothing was packed
    put(&name, "", 1);
    return (char *)name.p;
}
static int fb_check(const FbOut *o) {
    if (!o->plain) { fprintf(stderr, "only a packed file can be checked, not a pipe or a device\n"); return 0; }
    signal(SIGPIPE, SIG_IGN);
    malloc_trim(0);                                      // the other one goes by the memory that is free
    int how = 1;
    const int said = write(fb_checker, fb_part, strlen(fb_part)) == (ssize_t)strlen(fb_part) && !close(fb_checker);
    if (!said || waitpid(fb_checker_is, &how, 0) != fb_checker_is) { perror("the check"); return 0; }
    if (WIFSIGNALED(how)) fprintf(stderr, "the check was stopped by signal %d, so the packed file isn't kept\n", WTERMSIG(how));
    return !how;
}
static int fb_finish(FbOut *o, int ok) {                 // -1: the check failed, and has said why
    if (o->fd >= 0 && close(o->fd)) ok = 0;
    if (ok && fb_checker >= 0 && !fb_check(o)) { fb_drop(); free(o->to); return -1; }
    if (ok && o->plain && !o->part) ok = !rename(fb_part, o->to);
    if (ok && o->part) {
        char *const name = got(malloc(strlen(o->to) + FB_NAME));
        int k = 1;
        for (; ok && k <= fb_parts; k++) { fb_name(fb_one, fb_part, k); fb_name(name, o->to, k); ok = fb_rename(fb_one, name); }
        if (!ok) { const int e = errno; for (k -= 2; k > 0; k--) { fb_name(name, o->to, k); unlink(name); } errno = e; }      // those that have their name already are of no use alone
        free(name);
    }
    if (ok) fb_part = NULL;
    const int e = errno;
    fb_drop();
    errno = e;
    free(o->to);
    return ok;
}

#include "far.h"
// Blocks come in any order, and are written in theirs. Those that are too far ahead wait before they begin, so that not many are held.
typedef struct { MiPlace p; uint8_t *in; int64_t n; } FbPlace;             // a block, and where a stream goes on in it
typedef struct { pthread_mutex_t lock; pthread_cond_t moved; Buf *held; int64_t next, room; FbOut *to; int bad, why; FbPlace **place; FrList *lists; int copying; } FbQueue;
static int fb_turn(FbQueue *q, int64_t k) {              // may block k begin?
    pthread_mutex_lock(&q->lock);
    while (k >= q->next + q->room && !q->bad) pthread_cond_wait(&q->moved, &q->lock);
    const int ok = !q->bad;
    pthread_mutex_unlock(&q->lock);
    return ok;
}
static void fb_fail(FbQueue *q, int fault) {             // the first fault counts
    const int why = errno;
    pthread_mutex_lock(&q->lock);
    if (!q->bad) { q->bad = fault; q->why = why; }
    pthread_cond_broadcast(&q->moved);
    pthread_mutex_unlock(&q->lock);
    room_off();
}
// Where a stream goes on in block k, for packing. It depends on where one goes on in the block before, so that is found first; packing doesn't wait for more than that.
static void fb_done(FbQueue *q, FbPlace *p) {            // the block itself and the one behind it use it
    pthread_mutex_lock(&q->lock);
    const int gone = --p->p.users == 0;
    pthread_mutex_unlock(&q->lock);
    if (gone) { free(p->in); free(p); }
}
static FbPlace *fb_place(FbQueue *q, uint8_t *in, int64_t m, int64_t k) {
    FbPlace *const b = got(malloc(sizeof *b)), *last = NULL;
    MiPlace *const p = &b->p;
    b->in = in; b->n = m;
    p->bit = mi_find(in, m); p->have = -1; p->users = 2;
    if (k) {
        pthread_mutex_lock(&q->lock);
        while (!q->place[k - 1] && !q->bad) pthread_cond_wait(&q->moved, &q->lock);
        last = q->place[k - 1];
        pthread_mutex_unlock(&q->lock);
    }
    if (last && p->bit >= 0) {
        const int64_t some = m < 4 * MI_REACH ? m : 4 * MI_REACH, before = last->n;
        uint8_t *const x = got(malloc((size_t)(before + some)));
        memcpy(x, last->in, (size_t)before); memcpy(x + before, in, (size_t)some);
        mi_enter(x, before + some, before, &last->p, p);
        free(x);
    }
    if (last) fb_done(q, last);
    pthread_mutex_lock(&q->lock);
    q->place[k] = b;
    pthread_cond_broadcast(&q->moved);
    pthread_mutex_unlock(&q->lock);
    return b;
}
// Block k has written what it holds. The copies of a block need all blocks before it, so whoever finds the next one ready makes them for it, and for those behind it that are ready too.
static void fb_copies(FbQueue *q, int64_t k, FrList l, const FbIn *as) {
    pthread_mutex_lock(&q->lock);
    l.begin = -1;                                        // it is there
    q->lists[k % q->room] = l;
    if (!q->copying) {
        q->copying = 1;
        for (FrList *h; (h = &q->lists[q->next % q->room])->begin && !q->bad;) {
            const FrList now = *h;
            *h = (FrList){0};
            pthread_mutex_unlock(&q->lock);
            const int ok = now.some ? fr_copy(q->to->fd, as, &now) : 1, why = errno;
            free(now.c);
            room_list_gone(now.some * (int64_t)sizeof *now.c);
            pthread_mutex_lock(&q->lock);
            if (ok < 1 && !q->bad) { q->bad = ok ? as ? 5 : 1 : 3; q->why = why; room_off(); }
            q->next++;
            pthread_cond_broadcast(&q->moved);
        }
        q->copying = 0;
    }
    pthread_mutex_unlock(&q->lock);
}
static void fb_put(FbQueue *q, int64_t k, Buf b) {
    pthread_mutex_lock(&q->lock);
    q->held[k % q->room] = b;
    for (Buf *h; (h = &q->held[q->next % q->room])->p && !q->bad; q->next++) {
        if (!fb_add(q->to, h->p, h->n)) { q->bad = 1; q->why = errno; room_off(); }      // or a block may wait for the turn of one that has given up
        free(h->p); h->p = NULL;
        room_more(-h->n);
    }
    pthread_cond_broadcast(&q->moved);
    pthread_mutex_unlock(&q->lock);
}

// How much memory can be had: what the system has left, and what the groups that this process is in may still take.
static int64_t fb_number(const char *file, const char *before) {
    FILE *f = fopen(file, "r");
    char line[256];
    int64_t v = -1;
    if (!f) return -1;
    while (v < 0 && fgets(line, sizeof line, f)) if (!strncmp(line, before, strlen(before)) && sscanf(line + strlen(before), "%" SCNd64, &v) != 1) v = -1;
    fclose(f);
    return v;
}
static int64_t fb_memory(void) {
    int64_t least = fb_number("/proc/meminfo", "MemAvailable:");
    least = least < 0 ? (int64_t)1 << 32 : least * 1024;
    char group[1024], name[1200];
    FILE *f = fopen("/proc/self/cgroup", "r");
    int known = 0;
    while (f && !known && fgets(group, sizeof group, f)) known = !strncmp(group, "0::/", 4);
    if (f) fclose(f);
    if (!known) return least;
    group[strcspn(group, "\n")] = 0;
    for (char *end; (end = strrchr(group + 3, '/')); *end = 0) {
        snprintf(name, sizeof name, "/sys/fs/cgroup%s/memory.max", group + 3);
        const int64_t most = fb_number(name, "");
        snprintf(name, sizeof name, "/sys/fs/cgroup%s/memory.current", group + 3);
        const int64_t has = fb_number(name, "");
        snprintf(name, sizeof name, "/sys/fs/cgroup%s/memory.stat", group + 3);
        const int64_t files = fb_number(name, "file ");  // copies of what is on the disk, which make way
        if (most >= 0 && has >= 0 && most - has + (files > 0 ? files : 0) < least) least = most - has + (files > 0 ? files : 0);
    }
    return least > 0 ? least : 0;
}
// The least that a block of n bytes says it takes. A long one is a video, and that tells what its frames take
static int64_t fb_takes(int64_t n) { return NEED_LEAST + 2 * n + (n > LONGEST_BLOCK ? 0 : need_of(n)); }
#ifdef NEED_TIGHT                                        // see pack_usual()
#define FB_LEAST(n) g_need
#else
#define FB_LEAST(n) (g_need > fb_takes(n) ? g_need : fb_takes(n))
#endif
// How many blocks at once, if one takes so many bytes. Threads that are left over work within the blocks.
static int fb_at_once(int64_t blocks, int64_t one) {
    g_room.used = g_room.next = g_room.lists = 0; g_room.busy = g_room.waiting = g_room.off = 0;       // a file before this one may have ended early
    g_room.most = fb_memory() / 4 * 3;
    const int64_t fit = g_room.most / one, most = g_threads < blocks ? g_threads : blocks;
    const int k = (int)(fit < 1 ? 1 : fit < most ? fit : most);
    g_threads /= k;
    omp_set_max_active_levels(k > 1 ? 2 : 1);         // threads within blocks, but none within trials that run side by side already: starting them took 13 times as long as the work
    return k;
}

// Where to cut the file: places 0 to *blocks. Large ones are those for video, which compress_body() then has to know
// Is there video from there on? Where does a frame begin? *bytes: how long one has to be, 0 if that isn't known, or -1 if in addition it's clear that a film is better. Returns -1 if the usual paths are, and -2 if values near
// each other are alike, but no video was found
static int fb_film(const FbIn *f, int64_t n, int64_t at, int64_t most, int64_t *first, int64_t *bytes) {
    const int64_t m = n - at < most ? n - at : most, some = 1 << 20;
    uint8_t *const x = got(malloc((size_t)m + 1));
    VFound v = {0};
    g_held = 0; g_hold_most = hold_limit(FILM_BLOCK / 2 * 3);                       // as in the longest block that it may get into
    int best, bits, is = m >= 8 * some;
    static const uint8_t where[3] = {49, 118, 197};      // of 256, and not of 4: if frames are a multiple of 4, each quarter ends where one does, and there may be black rows
    for (int k = 0; k < 3 && is; k++) is = fb_get(f, x + k * some, some, at + (m - some) / 256 * where[k]);        // before all of it is read: are values near each other alike at all?
    const int alike = m < 8 * some || (is && (vf_smooth(x, 3 * some, 1, &best, &bits) || vs_look(x, 3 * some).size || vs_full(x, 3 * some).size || vs_packed(x, 3 * some).size));
    vf_open = (at > 0) + 2 * (at + m < n);
    is = alike && fb_get(f, x, m, at) && vf_find(x, m, &v, NULL) && video_fits(&v, m) && (*bytes <= 0 || v.bytes == *bytes);
    vf_open = 0;
    if (is && !*bytes && !video_says(x, m, &v)) is = -1;
    if (is) { *first = at + v.from[0]; *bytes = v.bytes; }
    video_free(&v); free(x);
    return is ? is : -2 * alike;
}
static int64_t *fb_cuts(const FbIn *f, int64_t n, int64_t size, int64_t *blocks) {
    const int64_t usual = n < size + size / 2 ? 1 : (n + size / 2) / size, film = SWITCH("FILM_BLOCK") ? atoll(SWITCH("FILM_BLOCK")) : FILM_BLOCK;
    int64_t bytes = 0, at = 0, *cut = got(malloc((size_t)(usual + 2) * sizeof *cut)), k = 0;
    cut[0] = 0;
    int found = 0, tries = 0, refused = 0;               // a film may be black at first, and then nothing says how long its rows are. But if the usual paths are better at two places, no third one is asked
    // If a look holds fewer than 5 frames, that isn't clear either, since most pictures come again some rows higher or lower: then more is needed. (Of 364 looks at 13 clips each, 78% found frames where they are with 4 of them in view, and 85% with 8)
    enum { SOME = FILM_BLOCK / 2, MORE = FILM_BLOCK / 2 * 3 };
    for (int longer = 0; usual > 1 && !found && refused < 2 && tries < 4; tries++) {
        const int64_t from = n / 4 * tries; bytes = 0; int is = fb_film(f, n, from, SOME, &at, &bytes);
        if (n - from > SOME && (is == -2 ? !longer++ : is && 5 * bytes > SOME)) {
            int64_t begin = 0, size = is > 0 ? -1 : 0; const int then = fb_film(f, n, from, MORE, &begin, &size);
            if (then > 0 || is < 0) is = then, at = begin, bytes = size;
        }
        found = is > 0; refused += is == -1;
    }
    if (found) {
        const int64_t spans = (n + film / 2) / film < 1 ? 1 : (n + film / 2) / film, few = 3 * bytes + bytes / 2 + (1 << 18), look = few < 4 * VF_SMALL_WHOLE ? 4 * VF_SMALL_WHOLE : few;
        int64_t late = fb_from(n, spans, 1) / 4 * 3, some = 0; if (late + look > n) late = n > look ? n - look : 0;
        int was = tries == 1 || fb_film(f, n, late, look, &some, &bytes) > 0;                           // the frames of a block are found even if three of four are black
        for (int last = 0; !last;) {                         // what is left is shared out anew each time, so that no block gets longer than one and a half of `film`, or 5/4 and a frame
            const int64_t begin = cut[k], left = (n - begin + film / 2) / film;
            int64_t to = left < 2 ? n : begin + (n - begin) / left, from = 0; int is = 0;
            last = left < 2;
            for (int j = 0; j < 8 && !is; j++) {             // there, or before that, if it is black there
                from = (!last ? to : n > look ? n - look : 0) - (to - begin) / 16 * j;
                if (from <= begin) { is = was && !j; break; }          // there is no more than that of the last block, and it begins with frames
                is = fb_film(f, n, from, look, &from, &bytes) > 0;
            }
            if (is && !last) to = from;
            const int64_t len = to - begin, parts = was && is ? 1 : len < size + size / 2 ? 1 : (len + size / 2) / size;
            cut = got(realloc(cut, (size_t)(k + parts + 2) * sizeof *cut));
            for (int64_t j = 1; j <= parts; j++) cut[++k] = begin + fb_from(len, parts, j);
            was = is;
        }
    } else for (; k < usual; k++) cut[k + 1] = fb_from(n, usual, k + 1);
    *blocks = k;
    return cut;
}

static int64_t fb_size(const char *s) {                  // "100M"; -1 if it isn't a size
    char *end;
    errno = 0;
    const long long v = strtoll(s, &end, 10);
    const char *const unit = "KMGT", *const u = *end ? strchr(unit, *end & ~32) : NULL;
    const int up = u ? 10 * (int)(u - unit + 1) : 0;
    if (errno || end == s || v < 1 || (*end && (!u || end[1])) || v > INT64_MAX >> up) return -1;
    return (int64_t)v << up;
}
// Short data keeps few threads busy, and others get in the way while they wait: with 16 of them on 8 cores, 240 KB of text took 25% longer than on one.
enum { FEW_THREADS = 8, FEW_BYTES = 1 << 20 };
static int fb_threads_for(int64_t n) { return n < FEW_BYTES && g_threads > FEW_THREADS ? FEW_THREADS : g_threads; }
static int pack_file(const char *from, const char *to, const char *parts) {     // parts: how long each part of the packed file may be, or NULL
    FbIn f;
    const int64_t part = parts ? fb_size(parts) : 0;
    if (parts && part < FILE_PART) { fprintf(stderr, "%s: parts are at least %d bytes long, given as 700M or 4G\n", parts, FILE_PART); return 1; }
    const int last = part ? fb_last(to) : 0;
    if (last < 0) { fprintf(stderr, "the folder of %s can't be listed, so nobody knows whether there are older parts in it\n", to); return 1; }
    if (last) {
        char *const is = got(malloc(strlen(to) + FB_NAME));
        fb_name(is, to, last);
        fprintf(stderr, "there is %s: a part of an older %s, or something else with such a name. It has to be moved away, or the packed file needs another name\n", is, to);
        free(is);
        return 1;
    }
    struct stat older;
    if (part && !stat(to, &older)) { fprintf(stderr, "there is an older %s, which has to go first: restoring would take it, and not the parts\n", to); return 1; }
    if (!fb_open(&f, from, 0)) return 1;
    const int64_t n = f.n, size = SWITCH("FILE_BLOCK") ? atoll(SWITCH("FILE_BLOCK")) : FILE_BLOCK;
    int64_t blocks, *const cut = fb_cuts(&f, n, size, &blocks);
    FbOut o;
    if (blocks == 1) {
        uint8_t *const in = got(malloc((size_t)n + 1));
        if (!fb_get(&f, in, n, 0)) return fb_say(from);
        fb_close(&f);
        Buf out = {0};
        g_large = n > size + size / 2;
        g_threads = fb_threads_for(n);
        compress(in, n, &out, NULL);
        free(in); free(cut);
        if (!fb_create(&o, to, part)) return fb_say(to);
        const int there = fb_add(&o, out.p, out.n);
        free(out.p);
        const int ok = fb_finish(&o, there);
        return ok > 0 ? 0 : ok < 0 ? 1 : fb_say(to);
    }
    int64_t longest = 0;
    for (int64_t k = 0; k < blocks; k++) if (cut[k + 1] - cut[k] > longest) longest = cut[k + 1] - cut[k];
    const int film = longest > size + size / 2;
    Far far = {0};
    const int64_t seen = film ? 0 : fr_open(&far, &f, n, fb_memory());         // blocks of video are cut where frames begin
    const int threads = g_threads, at_once = fb_at_once(blocks, (film ? 5 * longest / 2 : 10 * longest) + NEED_THREAD);
    if (film) g_threads = (threads + at_once - 1) / at_once;        // there are few of them, so many threads would be left over
    else blocks = n / size + n / FR_LEAST / FR_MOST + 2;            // at the most. Where they end shows on the way
    g_room.most -= seen;
    Buf head = {0};
    put(&head, "FSTB", 4);
    put_u64(&head, (uint64_t)n);
    if (!fb_create(&o, to, part)) return fb_say(to);
    FbQueue q = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, got(calloc((size_t)at_once * 2, sizeof(Buf))), 0, at_once * 2, &o, 0, 0, got(calloc((size_t)blocks, sizeof(FbPlace *))), NULL, 0};
    uint32_t *const sums = got(calloc((size_t)blocks, 16));
    int64_t begun = 0, scanned = 0, made = 0;
    int all_of_it = 0;
    if (!fb_add(&o, head.p, head.n)) { fb_finish(&o, 0); return fb_say(to); }
#pragma omp parallel num_threads(at_once)
    for (;;) {
        int64_t k;
#pragma omp atomic capture
        k = begun++;
        if ((film && k >= blocks) || !fb_turn(&q, k)) break;
        int64_t m = film ? cut[k + 1] - cut[k] : size + size / 2; const int large = m > size + size / 2;
        const int64_t room = (large ? 5 * m / 2 : film ? 10 * m : 11 * size) + g_threads * NEED_THREAD;        // of video, the frames take a part of their size
        room_enter(room, k);
        uint8_t *in = NULL;
        FrList l = {0};
        int there = 1;
        if (film) there = fb_get(&f, in = got(malloc((size_t)m + 1)), m, cut[k]);
        else {                                           // the file is searched from front to back
            pthread_mutex_lock(&q.lock);
            while (scanned != k && !q.bad) pthread_cond_wait(&q.moved, &q.lock);
            const int more = !q.bad && !all_of_it;
            pthread_mutex_unlock(&q.lock);
            if (more) {
                there = fr_block(&far, size, in = got(malloc((size_t)m + 1)), &l);
                m = l.kept;
                in = got(realloc(in, (size_t)m + 1));
            }
            pthread_mutex_lock(&q.lock);
            scanned = k + 1;
            all_of_it |= far.at == n;
            pthread_cond_broadcast(&q.moved);
            pthread_mutex_unlock(&q.lock);
            if (!more) { room_leave(room, 0); break; }
        }
        Buf b = {0}, all = {0};
        if (there) {
            FbPlace *const p = fb_place(&q, in, m, k);
            uint32_t *const s = sums + 4 * k;
            Buf list = {0};
            g_large = large;
            s[0] = pack(in, m, &p->p, &b, NULL);
            g_large = 0;
            fb_done(&q, p);
            if (l.some) { fr_write(&l, &list); s[2] = (uint32_t)(l.end - l.begin); s[3] = check_sum(list.p, list.n); free(l.c); }
            s[1] = (uint32_t)((FB_LEAST(m) + l.some * (int64_t)sizeof(FrCopy) * 3) >> 20) + 1;
            put_u64(&all, (uint64_t)b.n);
            put_u64(&all, s[1]);
            put_u64(&all, (uint64_t)list.n);
            if (list.n) { put_u64(&all, (uint64_t)(l.end - l.begin)); put(&all, &s[3], 4); put(&all, list.p, list.n); }
            put(&all, b.p, b.n);
            free(b.p); free(list.p);
            #pragma omp atomic
            made++;
        } else { free(in); fb_fail(&q, 2); }
        room_leave(room, all.n);
        if (there) fb_put(&q, k, all);
    }
    if (made && q.place[made - 1] && !q.bad) fb_done(&q, q.place[made - 1]);
    if (!film) fr_close(&far);
    Buf tail = {0};
    put_u64(&tail, 0);
    const uint32_t sum = check_sum((const uint8_t *)sums, made * 16);
    put(&tail, &sum, 4);
    if (!q.bad && !fb_add(&o, tail.p, tail.n)) { q.bad = 1; q.why = errno; }
    free(tail.p);
    const int ok = fb_finish(&o, !q.bad);
    if (q.bad) errno = q.why;
    free(q.held); free(q.place); free(sums); free(head.p); free(cut); fb_close(&f);
    return ok > 0 ? 0 : ok < 0 ? 1 : fb_say(q.bad == 2 ? from : to);
}

// Of so many threads, those for which there is memory: each more takes some.
static int fb_threads(int threads, int64_t most, int64_t one) {
    const int64_t fit = 1 + (most > one ? (most - one) / NEED_THREAD : 0);
    return threads < fit ? threads : (int)fit;
}
static const char *fb_as;                                // the file that the packed one is only compared with
static int fb_fault(int fault) {
    if (fb_as && fault != -5) {
        fprintf(stderr, "%s: what was packed doesn't give this file again, so it isn't kept. Either the file was changed meanwhile, or the packer has a fault: please keep the file, and report it\n", fb_as);
        return 1;
    }
    fprintf(stderr, fault == -1 ? "not a stream of ours\n" : fault == -3 ? "made by an older version, which has to restore it\n" : fault == -5 ? "not enough memory\n"
                    : fault == -4 ? "the end of the packed file, or its last part, is missing, so nothing was written\n"
                    : "the data doesn't match its checksum, so nothing was written\n");
    return 1;
}
static int fb_same(const FbIn *f, const uint8_t *p, int64_t n, int64_t at) {      // 1, or 0 if it differs, or -1 if it can't be read
    enum { SOME = 1 << 18 };
    uint8_t *const is = got(malloc(SOME));
    int same = 1;
    for (int64_t i = 0; same == 1 && i < n; i += SOME) {
        const int64_t k = n - i < SOME ? n - i : SOME;
        same = !fb_get(f, is, k, at + i) ? -1 : !memcmp(is, p + i, (size_t)k);
    }
    free(is);
    return same;
}
static int unpack_file(const char *from, const char *to) {   // to: NULL if it is only compared with the file fb_as
    FbIn f, as = {.fd = -1};
    if (!to && !fb_open(&as, fb_as, 0)) return 1;
    if (!fb_open(&f, from, 1)) return 1;
    const int64_t len = f.n;
    uint8_t first[32] = {0};
    FbOut o;
    if (!fb_get(&f, first, len < 32 ? len : 32, 0)) return fb_say(from);
    if (len < 4 || memcmp(first, "FSTB", 4)) {
        uint8_t *out;
        int64_t n;
        if (len < 9 || memcmp(first, "FST5", 4)) return fb_fault(decompress(first, len < 32 ? len : 32, &out, &n));      // says why not, from the beginning alone
        Rd h = {first, len < 32 ? len : 32, 4};
        const int64_t is = (int64_t)get_u64(&h);                               // it doesn't say what it takes, so for the worst case
        if (is < 0 || is > (first[h.i + 4] == PATH_VIDEO ? LONGEST_FILM : LONGEST_BLOCK) || len > is + (1 << 20)) return fb_fault(-1);        // before all of it is read: what doesn't get smaller is stored
        uint8_t *const in = got(malloc((size_t)len + 1));
        if (!fb_get(&f, in, len, 0)) return fb_say(from);
        fb_close(&f);
        if (is > 0) {
            const int64_t most = fb_memory() / 4 * 3, one = is > LONGEST_BLOCK ? 2 * is + hold_limit(is) : 3 * is + 6 * least(open_most(is), OPEN_CAP);
            g_threads = fb_threads(fb_threads_for(is), most, one); g_room.most = most; g_room.used = one + (g_threads - 1) * NEED_THREAD;
        }
        const int fault = decompress(in, len, &out, &n);
        free(in);
        if (fault) return fb_fault(fault);
        if (!to) { const int same = n == as.n ? fb_same(&as, out, n, 0) : 0; return same > 0 ? 0 : same ? fb_say(fb_as) : fb_fault(-2); }
        if (!fb_create(&o, to, 0) || !fb_finish(&o, fb_add(&o, out, n))) return fb_say(to);
        free(out);
        return 0;
    }
    // Where the blocks are, how long they get and whether all are there, before any is restored.
    Rd r = {first, len < 32 ? len : 32, 4};
    const int64_t n = (int64_t)get_u64(&r);
    if (n < 1 || (!to && n != as.n)) return fb_fault(-1);
    typedef struct { int64_t place, size, takes, at, end, is, list; uint32_t sum; } FbBlock;       // where its packed form is, and its part of the file; how much of that it holds, and how long its list is
    FbBlock *of = NULL;
    uint32_t *sums = NULL, sum;
    int64_t pos = r.i, blocks = 0, room = 0, far = 0;
    for (int64_t at = 0;; blocks++) {
        uint8_t b[64] = {0};
        if (pos + 5 > len) return fb_fault(-4);
        const int64_t some = len - pos < 64 ? len - pos : 64;
        if (!fb_get(&f, b, some, pos)) return fb_say(from);
        Rd h = {b, some, 0};
        const int64_t m = (int64_t)get_u64(&h);
        if (!m) { pos += h.i; if (at != n) return fb_fault(-2); break; }
        const int64_t mib = (int64_t)get_u64(&h), list = (int64_t)get_u64(&h);
        if (m < 5 || mib < 0 || mib > 1 << 20 || list < 0 || list > 32ll * FR_MOST || at == n) return fb_fault(-2);
        if (blocks == room) { of = got(realloc(of, (size_t)(room = room ? 2 * room : 64) * sizeof *of)); sums = got(realloc(sums, (size_t)room * 16)); }
        FbBlock *const o = &of[blocks];
        uint32_t *const s = sums + 4 * blocks;
        *o = (FbBlock){.at = at, .takes = mib, .size = m, .list = list};
        s[1] = (uint32_t)mib; s[2] = s[3] = 0;
        int64_t span = 0;
        if (list) {
            span = (int64_t)get_u64(&h);
            if (span < 1 || span > n - at || h.n - h.i < 4) return fb_fault(-2);
            memcpy(&s[3], b + h.i, 4); h.i += 4;
            s[2] = (uint32_t)span;
            far = 1;
        }
        o->place = pos + h.i;
        if (m > len - o->place - list) return fb_fault(-4);
        if (!fb_get(&f, b, least(64, len - o->place - list), o->place + list)) return fb_say(from);
        h = (Rd){b, least(64, len - o->place - list), 0};
        o->is = (int64_t)get_u64(&h);
        if (o->is < !list || o->is > LONGEST_FILM || o->is > (list ? span : n - at) || h.n - h.i < 4) return fb_fault(-2);
        if (m > o->is + (1 << 20)) return fb_fault(-2);   // the claim counts as much for the packed form as for the data, and what doesn't get smaller is stored
        if (mib << 20 <= fb_takes(o->is)) return fb_fault(-2);     // no block says less, and by this goes how many are restored at once
        memcpy(&s[0], b + h.i, 4);
        at = o->end = at + (list ? span : o->is);
        pos = o->place + list + m;
    }
    if (len - pos < 4) return fb_fault(-4);
    if (!fb_get(&f, (uint8_t *)&sum, 4, pos)) return fb_say(from);
    if (len - pos != 4 || sum != check_sum((const uint8_t *)sums, blocks * 16)) return fb_fault(-2);
    int64_t middle = 0, longest = 0, dearest = 0;
    for (int64_t k = 0; k < blocks; k++) middle += (of[k].takes << 20) / blocks, longest = of[k].is > longest ? of[k].is : longest, dearest = of[k].takes << 20 > dearest ? of[k].takes << 20 : dearest;
    // A long one is a video. All threads can work on it, but they wait for each other at its end, and while it is written. So there are some of those at once, too, if there is memory for all
    // their threads: with t of them about t + 2 frames are held, and it says what two take
    const int film = longest > LONGEST_BLOCK, films = (int)least(least(g_threads / 2 > 1 ? g_threads / 2 : 1, FILMS_AT_ONCE), blocks), all = g_threads, each = (all + films - 1) / films;
    if (film) middle = dearest;
    const int at_once = film ? fb_at_once(films, dearest + each * (dearest - fb_takes(longest)) / 2 + 1) : fb_at_once(blocks, middle + 1);
    if (film) g_threads = (all + at_once - 1) / at_once;
    g_threads = fb_threads(g_threads, g_room.most / at_once, middle);
    if (!to) o = (FbOut){.fd = -1, .plain = 1};
    else if (!fb_create(&o, to, 0)) return fb_say(to);
    int pipe = -1;                                       // nothing can be read again from there, but copies need that. So the file is made elsewhere first
    if (to && far && !o.plain) {
        const char *const dir = getenv("TMPDIR") && *getenv("TMPDIR") ? getenv("TMPDIR") : "/var/tmp";
        pipe = o.fd;
        o.fd = open(dir, O_RDWR | O_TMPFILE, 0600);
        if (o.fd < 0) return fb_say(dir);
        o.plain = 1;
    }
    if (to && o.plain && fallocate(o.fd, 0, 0, n) && errno == ENOSPC) { fb_finish(&o, 0); errno = ENOSPC; return fb_say(to); }
    FbQueue q = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, got(calloc((size_t)at_once * 2, sizeof(Buf))), 0, o.plain && !far ? INT64_MAX / 2 : at_once * 2, &o, 0, 0, NULL, got(calloc((size_t)at_once * 2, sizeof(FrList))), 0};
#pragma omp parallel for num_threads(at_once) schedule(dynamic, 1)
    for (int64_t k = 0; k < blocks; k++) {
        if (!fb_turn(&q, k)) continue;
        const FbBlock b = of[k];
        const int64_t room = (b.takes << 20) + (g_threads - 1) * NEED_THREAD;
        room_enter(room, k);
        uint8_t *const in = got(malloc((size_t)(b.list + b.size) + 1)), *out = NULL;
        FrList l = {.begin = b.at, .end = b.end, .kept = b.is};
        int64_t is = 0;
        const int there = fb_get(&f, in, b.list + b.size, b.place);
        int fault = there && b.list && (check_sum(in, b.list) != sums[4 * k + 3] || !fr_read(in, b.list, &l)) ? -2 : 0;
        if (there && !fault) fault = unpack(in + b.list, b.size, b.takes << 20, &out, &is);
        free(in);
        if (!there) fb_fail(&q, 2);
        else if (fault || is != b.is) fb_fail(&q, fault == -5 ? 4 : 3);
        else if (to && !o.plain) { room_leave(room, is); fb_put(&q, k, (Buf){.p = out, .n = is}); continue; }
        else {
            int ok = 1;
            #define DO(at, has, n) do { if (ok == 1) ok = !to ? fb_same(&as, out + (has), n, at) : fb_write(o.fd, out + (has), n, at) ? 1 : -1; } while (0)
            FR_PIECES(&l, DO);
            #undef DO
            if (ok < 1) fb_fail(&q, !ok ? 3 : to ? 1 : 5);
        }
        free(out);
        room_leave_list(room, far ? l.some * (int64_t)sizeof *l.c : 0);
        if (far) fb_copies(&q, k, l, to ? NULL : &as);
    }
    if (pipe >= 0 && !q.bad) {
        uint8_t *const x = got(malloc(1 << 20));
        for (int64_t i = 0; i < n && !q.bad; i += 1 << 20) if (!fb_read(o.fd, x, least(1 << 20, n - i), i) || !fb_write(pipe, x, least(1 << 20, n - i), -1)) { q.bad = 1; q.why = errno; }
        free(x);
    }
    if (pipe >= 0) { if (close(pipe) && !q.bad) { q.bad = 1; q.why = errno; } o.plain = 0; }
    const int ok = to ? fb_finish(&o, !q.bad) : !q.bad;
    if (q.bad) errno = q.why;
    free(q.held); free(q.lists); free(of); free(sums); fb_close(&f);
    return ok ? 0 : q.bad == 5 ? fb_say(fb_as) : q.bad == 3 ? fb_fault(-2) : q.bad == 4 ? fb_fault(-5) : fb_say(q.bad == 2 ? from : to);
}
