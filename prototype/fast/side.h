// side.h: data sets that one path holds, packed at the same time.
//
// The streams that a file holds are opened into a few data sets, and each of them is packed as if it were a file. Much of that is work for one thread: which way is best is tried step by
// step. So other threads do the same for the other data sets meanwhile. What a call of compress_body() goes by is kept for each thread, and handed on here. The result is the same as in turn.
static __thread int g_spelled;                         // how many of these this is in
static __thread int g_whole;                                 // a piece that such a cut has made: it isn't cut again
static __thread int g_piece;                             // within a piece
static int64_t fb_memory(void);                        // see blocks.h
typedef struct { int64_t held, hold_most, block, texts; int large, film, films, no_tokens, no_decimals, no_counters, pixels, trial, prose, rest, whole, piece, spelled; } SdState;
static SdState sd_state(void) {
    return (SdState){g_held, g_hold_most, g_block, g_texts, g_large, g_film, g_films, g_no_tokens, g_no_decimals, g_no_counters, g_pixels, g_trial, g_prose, g_rest, g_whole, g_piece, g_spelled};
}
static void sd_go_by(const SdState *s) {
    g_held = s->held; g_hold_most = s->hold_most; g_block = s->block; g_texts = s->texts; g_large = s->large; g_film = s->film; g_films = s->films; g_no_tokens = s->no_tokens;
    g_no_decimals = s->no_decimals; g_no_counters = s->no_counters; g_pixels = s->pixels; g_trial = s->trial; g_prose = s->prose; g_rest = s->rest; g_whole = s->whole; g_piece = s->piece; g_spelled = s->spelled;
}
typedef struct { const uint8_t *in; int64_t n, held; int depth; SdState with; Buf out; int64_t need; int over; } SdJob;
enum { SD_SIDE = 3, SD_LEAST = 1 << 16 };              // so many threads more, each with helpers of its own; and data that is worth one
static int g_side;                                     // how many there are now
typedef struct { SdJob *job; int jobs, next; } SdList;
static void sd_one(SdJob *j) {
    sd_go_by(&j->with);
    compress_inner(j->in, j->n, j->held, &j->out, NULL, j->depth);
}
static void *sd_work(void *of) {
    SdList *const l = of;
    for (int k; (k = __atomic_fetch_add(&l->next, 1, __ATOMIC_RELAXED)) < l->jobs;) {
        SdJob *const j = &l->job[k];
        g_need = 0; g_over = 0;
        sd_one(j);
        j->need = g_need; j->over = g_over;
    }
    return NULL;
}
static void sd_pack(SdJob *job, int jobs) {
    const SdState was = sd_state();
    int large = 0, side = 0;
    int64_t all = 0, most = 0;
    for (int k = 0; k < jobs; k++) { large += job[k].n >= SD_LEAST; all += job[k].n; if (job[k].n > most) most = job[k].n; }
    pthread_t t[SD_SIDE];
    SdList l = {job, jobs, 0};
    if (large > 1 && g_threads > 1 && !omp_in_parallel() && 11 * (all - most) < fb_memory() / 2) {
        for (int k = 1; k < large && k <= SD_SIDE; k++) {
            if (__atomic_add_fetch(&g_side, 1, __ATOMIC_RELAXED) > SD_SIDE || pthread_create(&t[side], NULL, sd_work, &l)) { __atomic_sub_fetch(&g_side, 1, __ATOMIC_RELAXED); break; }
            side++;
        }
    }
    const int64_t need = g_need;
    const int over = g_over;
    sd_work(&l);
    for (int k = 0; k < side; k++) { pthread_join(t[k], NULL); __atomic_sub_fetch(&g_side, 1, __ATOMIC_RELAXED); }
    g_need = need; g_over = over;
    for (int k = 0; k < jobs; k++) { if (job[k].need > g_need) g_need = job[k].need; g_over |= job[k].over; }
    sd_go_by(&was);
}
