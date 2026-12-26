// blocks.h: files of any size. A large file is cut into blocks, and each is packed by itself, as a small file is. So the memory that it takes depends on the size of the blocks and on how
// many are packed at once, and not on the file. Blocks are read, packed and written while others still are, and each has its own checksum.
//
// The format: "FSTB", the file's length and the number of blocks; for each block its packed length, how many MiB of memory restoring it takes, and the block, as after the "FST5" of a
// small file: length, checksum, data; and at the end a checksum of all their checksums, in order, and then of all these numbers of MiB. The blocks are all as long as each other, up to a byte. A file that is one block is packed as "FST5", as ever.
//
// Either may be split into parts, OUT.001 and so on, all of the same size but the last. They are slices and nothing more: joined, they are the packed file.
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef FILE_BLOCK
#define FILE_BLOCK (32ll << 20)
#endif
#ifndef FILE_PART
#define FILE_PART 1024                                   // the smallest part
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
    o->fd = open(name, O_WRONLY | O_CREAT | O_EXCL, there ? st.st_mode & 0777 : 0666);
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
static int fb_finish(FbOut *o, int ok) {
    if (o->fd >= 0 && close(o->fd)) ok = 0;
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

// Blocks come in any order, and are written in theirs. Those that are too far ahead wait before they begin, so that not many are held.
typedef struct { pthread_mutex_t lock; pthread_cond_t moved; Buf *held; int64_t next, room; FbOut *to; int bad, why; MiPlace **place; } FbQueue;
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
static void fb_done(FbQueue *q, MiPlace *p) {            // the block itself and the one behind it use it
    pthread_mutex_lock(&q->lock);
    const int gone = --p->users == 0;
    pthread_mutex_unlock(&q->lock);
    if (gone) free(p);
}
static MiPlace *fb_place(FbQueue *q, const FbIn *f, const uint8_t *in, int64_t m, int64_t at, int64_t before, int64_t k) {
    MiPlace *const p = got(malloc(sizeof *p)), *last = NULL;
    p->bit = mi_find(in, m); p->have = -1; p->users = 2;
    if (k) {
        pthread_mutex_lock(&q->lock);
        while (!q->place[k - 1] && !q->bad) pthread_cond_wait(&q->moved, &q->lock);
        last = q->place[k - 1];
        pthread_mutex_unlock(&q->lock);
    }
    if (last && p->bit >= 0) {
        const int64_t some = m < 4 * MI_REACH ? m : 4 * MI_REACH;
        uint8_t *const x = got(malloc((size_t)(before + some)));
        if (fb_get(f, x, before, at - before)) { memcpy(x + before, in, (size_t)some); mi_enter(x, before + some, before, last, p); }
        free(x);
    }
    if (last) fb_done(q, last);
    pthread_mutex_lock(&q->lock);
    q->place[k] = p;
    pthread_cond_broadcast(&q->moved);
    pthread_mutex_unlock(&q->lock);
    return p;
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
// How many blocks at once, if one takes so many bytes. Threads that are left over work within the blocks.
static int fb_at_once(int64_t blocks, int64_t one) {
    g_room.used = g_room.next = 0; g_room.busy = g_room.waiting = g_room.off = 0;       // a file before this one may have ended early
    g_room.most = fb_memory() / 4 * 3;
    const int64_t fit = g_room.most / one, most = g_threads < blocks ? g_threads : blocks;
    const int k = (int)(fit < 1 ? 1 : fit < most ? fit : most);
    g_threads /= k;
    omp_set_max_active_levels(2);
    return k;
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
    const int64_t n = f.n, size = SWITCH("FILE_BLOCK") ? atoll(SWITCH("FILE_BLOCK")) : FILE_BLOCK, blocks = n < size + size / 2 ? 1 : (n + size / 2) / size;
    FbOut o;
    if (blocks == 1) {
        uint8_t *const in = got(malloc((size_t)n + 1));
        if (!fb_get(&f, in, n, 0)) return fb_say(from);
        fb_close(&f);
        Buf out = {0};
        compress(in, n, &out, NULL);
        free(in);
        if (!fb_create(&o, to, part) || !fb_finish(&o, fb_add(&o, out.p, out.n))) return fb_say(to);
        free(out.p);
        return 0;
    }
    const int at_once = fb_at_once(blocks, 10 * (n / blocks) + NEED_THREAD);
    Buf head = {0};
    put(&head, "FSTB", 4);
    put_u64(&head, (uint64_t)n);
    put_u64(&head, (uint64_t)blocks);
    if (!fb_create(&o, to, part)) return fb_say(to);
    FbQueue q = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, got(calloc((size_t)at_once * 2, sizeof(Buf))), 0, at_once * 2, &o, 0, 0, got(calloc((size_t)blocks, sizeof(MiPlace *)))};
    uint32_t *const sums = got(malloc((size_t)blocks * 8)), *const takes = sums + blocks;
    if (!fb_add(&o, head.p, head.n)) { fb_finish(&o, 0); return fb_say(to); }
#pragma omp parallel for num_threads(at_once) schedule(dynamic, 1)
    for (int64_t k = 0; k < blocks; k++) {
        if (!fb_turn(&q, k)) continue;
        const int64_t at = fb_from(n, blocks, k), m = fb_from(n, blocks, k + 1) - at, room = 10 * m + g_threads * NEED_THREAD;
        room_enter(room, k);
        uint8_t *const in = got(malloc((size_t)m + 1));
        const int there = fb_get(&f, in, m, at);
        Buf b = {0}, all = {0};
        if (there) {
            MiPlace *const p = fb_place(&q, &f, in, m, at, k ? at - fb_from(n, blocks, k - 1) : 0, k);
            sums[k] = pack(in, m, p, &b, NULL);
            fb_done(&q, p);
        }
        free(in);
        if (there) {
            put_u64(&all, (uint64_t)b.n);
            put_u64(&all, takes[k] = (uint32_t)(g_need >> 20) + 1);
            put(&all, b.p, b.n);
            free(b.p);
        } else fb_fail(&q, 2);
        room_leave(room, all.n);
        if (there) fb_put(&q, k, all);
    }
    const uint32_t sum = check_sum((const uint8_t *)sums, blocks * 8);
    if (!q.bad && !fb_add(&o, (const uint8_t *)&sum, 4)) { q.bad = 1; q.why = errno; }
    const int ok = fb_finish(&o, !q.bad);
    if (q.bad) errno = q.why;
    free(q.held); free(q.place); free(sums); free(head.p); fb_close(&f);
    return ok ? 0 : fb_say(q.bad == 2 ? from : to);
}

// Of so many threads, those for which there is memory: each more takes some.
static int fb_threads(int threads, int64_t most, int64_t one) {
    const int64_t fit = 1 + (most > one ? (most - one) / NEED_THREAD : 0);
    return threads < fit ? threads : (int)fit;
}
static int fb_fault(int fault) {
    fprintf(stderr, fault == -1 ? "not a stream of ours\n" : fault == -3 ? "made by an older version, which has to restore it\n" : fault == -5 ? "not enough memory\n"
                    : fault == -4 ? "the end of the packed file, or its last part, is missing, so nothing was written\n"
                    : "the data doesn't match its checksum, so nothing was written\n");
    return 1;
}
static int unpack_file(const char *from, const char *to) {
    FbIn f;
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
        if (is < 0 || is > LONGEST_BLOCK || len > is + (1 << 20)) return fb_fault(-1);        // before all of it is read: what doesn't get smaller is stored
        uint8_t *const in = got(malloc((size_t)len + 1));
        if (!fb_get(&f, in, len, 0)) return fb_say(from);
        fb_close(&f);
        if (is > 0 && is <= LONGEST_BLOCK) g_threads = fb_threads(g_threads, fb_memory() / 4 * 3, 3 * is + 6 * least(open_most(is), OPEN_CAP));
        const int fault = decompress(in, len, &out, &n);
        free(in);
        if (fault) return fb_fault(fault);
        if (!fb_create(&o, to, 0) || !fb_finish(&o, fb_add(&o, out, n))) return fb_say(to);
        free(out);
        return 0;
    }
    // Where the blocks are, how long they get and whether all are there, before any is restored.
    Rd r = {first, len < 32 ? len : 32, 4};
    const int64_t n = (int64_t)get_u64(&r), blocks = (int64_t)get_u64(&r);
    if (n < 0 || blocks < 2 || blocks > n || (n - 1) / blocks >= LONGEST_BLOCK) return fb_fault(-1);
    if (blocks > len / 6) return fb_fault(-4);
    int64_t *const place = got(malloc((size_t)blocks * 3 * sizeof *place)), *const size = place + blocks, *const takes = size + blocks, pos = r.i;
    uint32_t *const sums = got(malloc((size_t)blocks * 8)), sum;
    for (int64_t k = 0; k < blocks; k++) {
        uint8_t b[32] = {0};
        if (pos + 6 > len) return fb_fault(-4);
        const int64_t some = len - pos < 32 ? len - pos : 32;
        if (!fb_get(&f, b, some, pos)) return fb_say(from);
        Rd h = {b, some, 0};
        const int64_t m = (int64_t)get_u64(&h), mib = (int64_t)get_u64(&h), at = h.i;
        if (m < 5 || mib < 0 || mib > 1 << 20) return fb_fault(-2);
        if (m > len - pos - at) return fb_fault(-4);
        const int64_t is = (int64_t)get_u64(&h);
        if (is != fb_from(n, blocks, k + 1) - fb_from(n, blocks, k) || h.n - h.i < 4) return fb_fault(-2);
        if (m > is + (1 << 20)) return fb_fault(-2);      // the claim counts as much for the packed form as for the data, and what doesn't get smaller is stored
        if (mib << 20 <= NEED_LEAST + 2 * is + need_of(is)) return fb_fault(-2);        // no block takes less, and by this goes how many are restored at once
        memcpy(&sums[k], b + h.i, 4);
        place[k] = pos + at; size[k] = m; takes[k] = mib; sums[blocks + k] = (uint32_t)mib;
        pos += at + m;
    }
    if (len - pos < 4) return fb_fault(-4);
    if (!fb_get(&f, (uint8_t *)&sum, 4, pos)) return fb_say(from);
    if (len - pos != 4 || sum != check_sum((const uint8_t *)sums, blocks * 8)) return fb_fault(-2);
    int64_t middle = 0;
    for (int64_t k = 0; k < blocks; k++) middle += (takes[k] << 20) / blocks;
    const int at_once = fb_at_once(blocks, middle + 1);
    g_threads = fb_threads(g_threads, g_room.most / at_once, middle);
    if (!fb_create(&o, to, 0)) return fb_say(to);
    if (o.plain && fallocate(o.fd, 0, 0, n) && errno == ENOSPC) { fb_finish(&o, 0); errno = ENOSPC; return fb_say(to); }
    FbQueue q = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, got(calloc((size_t)at_once * 2, sizeof(Buf))), 0, o.plain ? INT64_MAX / 2 : at_once * 2, &o, 0, 0, NULL};
#pragma omp parallel for num_threads(at_once) schedule(dynamic, 1)
    for (int64_t k = 0; k < blocks; k++) {
        if (!fb_turn(&q, k)) continue;
        const int64_t at = fb_from(n, blocks, k), want = fb_from(n, blocks, k + 1) - at, m = size[k];
        const int64_t room = (takes[k] << 20) + (g_threads - 1) * NEED_THREAD;
        room_enter(room, k);
        uint8_t *const in = got(malloc((size_t)m + 1)), *out = NULL;
        int64_t is = 0;
        const int there = fb_get(&f, in, m, place[k]), fault = there ? unpack(in, m, takes[k] << 20, &out, &is) : 0;
        free(in);
        if (!there) fb_fail(&q, 2);
        else if (fault || is != want) fb_fail(&q, fault == -5 ? 4 : 3);
        else if (!o.plain) { room_leave(room, is); fb_put(&q, k, (Buf){.p = out, .n = is}); continue; }
        else if (!fb_write(o.fd, out, is, at)) fb_fail(&q, 1);
        free(out);
        room_leave(room, 0);
    }
    const int ok = fb_finish(&o, !q.bad);
    if (q.bad) errno = q.why;
    free(q.held); free(place); free(sums); fb_close(&f);
    return ok ? 0 : q.bad == 3 ? fb_fault(-2) : q.bad == 4 ? fb_fault(-5) : fb_say(q.bad == 2 ? from : to);
}
