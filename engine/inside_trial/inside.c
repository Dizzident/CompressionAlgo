// The same as src/main.rt, with `unpack` of prototype/fast/fast.c. Where the checksum is wrong, OUT gets the right one.
// With `code` as the only argument, it writes what fast.c's coders make of data: it reads a path's number, a parameter and the data's length, 4 bytes
// each, and the data, until there is no more, and answers each with a length and the bytes.
static int unsort_checked(const unsigned char *t, unsigned char *out, int *A, int n, const int *f, int row, int threads);
#define main fast_main
#include "fast.c"
#undef main
#include "unsort.h"
#include "chance.h"
#include "sound.h"
#include "moves.h"
#include "texts.h"
#include "lines.h"
#include "records.h"
static uint32_t g_sum;           // set by the changed `unpack`, see compare.py
static void answer(const Buf *b, int64_t from) {
    const uint32_t size = (uint32_t)(b->n - from);
    fwrite(&size, 4, 1, stdout); fwrite(b->p + from, 1, size, stdout); fflush(stdout);
}
static int serve(void) {
    uint32_t q[3];
    while (fread(q, 4, 3, stdin) == 3) {
        uint8_t *const in = malloc(q[2] + 32);
        if (fread(in, 1, q[2], stdin) != q[2]) return 1;
        if (q[0] == PATH_GRID) {                                        // the rows of a picture, without the numbers in front and the bytes around them
            Buf b = {0};
            grid_encode(in, q[2], (GridCfg){.W = (int)(q[1] & 0xfffff) + 1, .C = (int)(q[1] >> 20 & 3) + 1, .sb = (int)(q[1] >> 22 & 1) + 1, .S = (int)(q[1] >> 23) + 1}, &b);
            Rd rd = {b.p, b.n, 0};
            for (int k = 0; k < 5; k++) get_u64(&rd);
            get_bytes(&rd, (int64_t)get_u64(&rd));
            answer(&b, rd.i);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_BYTES || q[0] == PATH_BWT) {                   // the parameter is what chance starts from
            Buf b = {0};
            seed(q[1]);
            if (q[0] == PATH_BYTES) repeats_encode(in, q[2], &b);
            else {
                setenv("FAST_DC", below(2) ? "1" : "0", 1);
                bwt_encode(in, q[2], below(READ_END), 1 + below(below(3) ? 300 : 1 << 16), q[2] && below(2) ? in[below(q[2])] : below(256), q[2] && below(2) ? in[below(q[2])] : below(256), &b);
            }
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_CM) {                                          // in records of any length, and in any number of parts
            Buf b = {0};
            seed(q[1]);
            in_records(in, q[2], below(8) ? 1 + below(1 + below(200)) : 1 + below(1 << 20), below(2) ? 1 : 1 + below(16), &b);
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_NUM) {                                         // sound of so many samples as the first 4 bytes say, with no path and no bytes around it
            uint32_t most;
            memcpy(&most, in, 4);
            seed(q[1]);
            Sound s = made_sound(most);
            Buf b = {0};
            const uint32_t left = (uint32_t)s.left;                     // how many samples no run covers, then what stands behind the number of the first one
            put(&b, &left, 4);
            put_u64(&b, (uint64_t)s.runs); put(&b, s.trees.p, 16);
            for (int i = 0; i < 3 * s.runs; i++) { uint32_t v; memcpy(&v, s.spans.p + 4 * i, 4); put_u64(&b, v); }
            put_u64(&b, (uint64_t)s.stream.n); put(&b, s.stream.p, (size_t)s.stream.n);
            answer(&b, 0);
            free_sound(&s); free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_REL || q[0] == PATH_JUMPS || q[0] == PATH_LINKS) {     // what was done to the data, and then the changed data
            Buf b = {0};
            seed(q[1]);
            if (q[0] == PATH_REL) place_it(in, q[2], &b);
            else if (q[0] == PATH_JUMPS) jump_it(in, q[2], &b);
            else { if (!below(3)) records(in, q[2]); link_it(in, q[2], &b, !below(3)); }
            put(&b, in, q[2]);
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_TEXT) {                                        // no data: any text of this kind, behind its length. Data: that as such text
            Buf b = {0};
            seed(q[1]);
            uint32_t m = 0;
            if (!q[2]) { put(&b, &m, 4); m = (uint32_t)line_up(&b); memcpy(b.p, &m, 4); } else text_encode(in, q[2], below(4) ? '\n' : in[below(q[2])], &b);
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_DIFF || q[0] == PATH_WORDS || q[0] == PATH_WRAP || q[0] == PATH_DECIMALS) {  // how long the changed text is, what says how it was changed, and that text; or nothing
            Buf b = {0}, t = {0};
            seed(q[1]);
            for (int k = 0; k < 20 && !t.n; k++) {
                uint32_t m = 0;
                free(b.p); free(t.p); b = (Buf){0}; t = (Buf){0};
                put(&b, &m, 4);
                if (!(q[0] == PATH_WORDS ? speak(in, q[2], &b, &t) : q[0] == PATH_WRAP ? unwrap(in, q[2], &b, &t) : q[0] == PATH_DIFF ? differ(in, q[2], &b, &t) : shorten(in, q[2], &b, &t))) { t.n = 0; continue; }
                m = (uint32_t)t.n;
                memcpy(b.p, &m, 4);
            }
            if (t.n) put(&b, t.p, (size_t)t.n); else b.n = 0;
            answer(&b, 0);
            free(b.p); free(t.p); free(in);
            continue;
        }
        Coder c;
        coder_init_enc(&c, 9 * (int64_t)q[2] + 65536);
        if (q[0] == PATH_FEW) { uint8_t val[4] = {0}; const int k = few_values(in, q[2], val); few_code(&c, in, q[2], val, k); }
        if (q[0] == PATH_BITS) bi_code(&c, in, q[2], (int)q[1]);
        if (q[0] == PATH_RANKS) {                                       // the gaps between the values, 8 bytes each
            Res *res = malloc(sizeof *res);
            res_init(res);
            for (uint32_t i = 0, a = 0, z = 0; i < q[2]; i += 8) {
                uint64_t d;
                memcpy(&d, in + i, 8);
                res_code(res, &c, (int)(a * 8 + z), d);
                z = a; a = ilog2u(d); a = a > 7 ? 7 : a;
            }
            free(res);
        }
        const int64_t size = coder_finish(&c);
        answer(&(Buf){.p = c.out, .n = size}, 0);
        free(c.out); free(in);
    }
    return 0;
}
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables(); lap_init();
    g_threads = 1;
    if (argc == 2) return serve();
    FILE *f = fopen(argv[1], "rb"), *o = fopen(argv[2], "wb");
    uint32_t n;
    int64_t most;
    while (fread(&n, 1, 4, f) == 4 && fread(&most, 1, 8, f) == 8) {
        uint8_t *in = malloc(n ? n : 1), *out = NULL;                   // just as long as it is, so that reading on is noticed
        int64_t m = 0;
        if (fread(in, 1, n, f) != n) return 1;
        const int32_t code = unpack(in, n, most, &out, &m);
        const uint32_t size = code == -2 ? 4 : code ? 0 : (uint32_t)m;
        fwrite(&code, 1, 4, o); fwrite(&size, 1, 4, o); fwrite(code == -2 ? (void *)&g_sum : (void *)out, 1, size, o);
        free(in); free(out);
    }
    return fclose(o) != 0;
}
