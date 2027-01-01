// room.h: the memory that the blocks of a large file (blocks.h) share, and what restoring a block takes.
//
// Most data takes 6 or 7 times its size, either way. Packed streams that are opened, and pictures, may take far more, and that shows only once they are found. So a block that goes on to
// open something asks for more, and waits while there is none. If all blocks wait, one of them goes ahead. What restoring will take is noted for the one who does it.
#include <pthread.h>
static struct { pthread_mutex_t lock; pthread_cond_t moved; int64_t most, used, next, lists; int busy, waiting, off; } g_room = {.lock = PTHREAD_MUTEX_INITIALIZER, .moved = PTHREAD_COND_INITIALIZER};      // most 0: nobody counts
// Block k begins, after those before it. If it takes more than there is, it goes ahead alone: when no other is at work, and none of the lists below waits. Those wait for blocks before k only
static void room_enter(int64_t bytes, int64_t k) {
    pthread_mutex_lock(&g_room.lock);
    while (!g_room.off && (k != g_room.next || (g_room.used + bytes > g_room.most && (g_room.busy || g_room.lists)))) pthread_cond_wait(&g_room.moved, &g_room.lock);
    g_room.busy++; g_room.used += bytes; g_room.next = k + 1;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}
static void room_more(int64_t bytes) {                   // it takes more, or less
    if (!g_room.most) return;
    pthread_mutex_lock(&g_room.lock);
    if (bytes > 0) {
        g_room.waiting++;
        while (g_room.used + bytes > g_room.most && g_room.waiting < g_room.busy) pthread_cond_wait(&g_room.moved, &g_room.lock);
        g_room.waiting--;
    }
    g_room.used += bytes;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}
static int room_try(int64_t bytes) {                     // more for a while, if nobody has to wait for it. room_more() gives it back
    pthread_mutex_lock(&g_room.lock);
    const int ok = g_room.used + bytes <= g_room.most;
    if (ok) g_room.used += bytes;
    pthread_mutex_unlock(&g_room.lock);
    return ok;
}
static void room_leave(int64_t bytes, int64_t kept) {    // `kept` of them wait to be written, and go by room_more()
    pthread_mutex_lock(&g_room.lock);
    g_room.busy--; g_room.used -= bytes - kept;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}
// What a block copies from earlier ones waits until all of those are written, when the block itself is done. Until 2026-12-29 its list was not counted then: with many threads and a slow disk, 20 full lists could
// have taken half a gigabyte that nobody counted
static void room_leave_list(int64_t bytes, int64_t list) {
    pthread_mutex_lock(&g_room.lock);
    g_room.busy--; g_room.used -= bytes - list; g_room.lists += list;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}
static void room_list_gone(int64_t list) {
    pthread_mutex_lock(&g_room.lock);
    g_room.used -= list; g_room.lists -= list;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}
static void room_off(void) {                             // something failed: nobody has to wait any more
    pthread_mutex_lock(&g_room.lock);
    g_room.off = 1;
    pthread_cond_broadcast(&g_room.moved);
    pthread_mutex_unlock(&g_room.lock);
}

// What restoring takes: the block and its packed form, the texts that are held, and what is worked on at the time.
#define NEED_LEAST (40ll << 20)
#define NEED_THREAD (48ll << 20)                         // for each thread more
static __thread int64_t g_block, g_texts, g_need;        // the size of the block; of the texts of streams that hold what is packed now; the most so far
static inline int64_t need_of(int64_t n) { return 6 * n; }                   // measured: 1.1 to 6
static void need(int64_t work) {
    const int64_t all = NEED_LEAST + 2 * g_block + g_texts + work;
    if (all > g_need) g_need = all;
}
