// The same as src/main.rt, with `unpack` of prototype/fast/fast.c. Where the checksum is wrong, OUT gets the right one.
// With `code` as the only argument, it writes what fast.c's coders make of data: it reads a path's number, a parameter and the data's length, 4 bytes
// each, and the data, until there is no more, and answers each with a length and the bytes.
static int unsort_checked(const unsigned char *t, unsigned char *out, int *A, int n, const int *f, int row, int threads);
#define V_WILD                   // see filmed.h
#define main fast_main
#include "fast.c"
#undef main
#include "unsort.h"
#include "chance.h"
#include "made_sound.h"
#include "moves.h"
#include "texts.h"
#include "lines.h"
#include "records.h"
#include "spelt.h"
#include "chained.h"
#include "waved.h"
#include "dots.h"
#include "filmed.h"
#include "recolored.h"
#include "shapes.h"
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
        if (q[0] == PATH_VECTORS || q[0] == PATH_CORNERS) {             // runs of vectors in the data, and then the changed data; or lists of triangles: what is held for them, and four parts, see shapes.h
            Buf b = {0};
            seed(q[1]);
            if (q[0] == PATH_VECTORS) { if (shape_vectors(in, q[2], &b)) put(&b, in, q[2]); } else shape_corners(in, q[2], &b);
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
        if (q[0] == 1000 + PATH_COUNTERS) {                             // so much text with numbers that go by the ones before them
            Buf b = {0};
            seed(q[1]);
            counting(in, q[2]);
            put(&b, in, q[2]);
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_DIFF || q[0] == PATH_WORDS || q[0] == PATH_WRAP || q[0] == PATH_DECIMALS || q[0] == PATH_COUNTERS) {  // how long the changed text is, what says how it was changed, and that text; or nothing
            Buf b = {0}, t = {0};
            seed(q[1]);
            for (int k = 0; k < 20 && !t.n; k++) {
                uint32_t m = 0;
                free(b.p); free(t.p); b = (Buf){0}; t = (Buf){0};
                put(&b, &m, 4);
                if (!(q[0] == PATH_WORDS ? speak(in, q[2], &b, &t) : q[0] == PATH_WRAP ? unwrap(in, q[2], &b, &t) : q[0] == PATH_DIFF ? differ(in, q[2], &b, &t) : q[0] == PATH_COUNTERS ? count_up(in, q[2], &b, &t) : shorten(in, q[2], &b, &t))) { t.n = 0; continue; }
                m = (uint32_t)t.n;
                memcpy(b.p, &m, 4);
            }
            if (t.n) put(&b, t.p, (size_t)t.n); else b.n = 0;
            answer(&b, 0);
            free(b.p); free(t.p); free(in);
            continue;
        }
        if (q[0] == PATH_TOKENS) {                                      // what C's packer makes of the data
            Buf b = {0};
            tokens_encode(in, q[2], &b);
            answer(&b, 0);
            free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_SPELLED) {                                     // no data: runs of any style, behind how many bytes they make. Data: what C's packer makes of it, or any stretches of it
            Buf b = {0}, a = {0};
            seed(q[1]);
            g_parts_stored = 1; g_spelled = 0; g_block = q[2]; g_held = 0; g_hold_most = hold_limit(q[2]);
            if (!q[2]) spell_any(&a);
            else if (below(2) && spelled_encode(in, q[2], &b)) {
                Rd rd = {b.p, b.n, 0};
                const uint32_t path = (uint32_t)get_u64(&rd);
                const int64_t from = rd.i;
                get_u64(&rd); get_bytes(&rd, (int64_t)get_u64(&rd)); get_u64(&rd);
                const uint32_t head = (uint32_t)(rd.i - from);
                put(&a, &path, 4); put(&a, &head, 4); put(&a, b.p + from, head);
                for (int k = 0; k < 3; k++) {
                    const uint32_t len = (uint32_t)get_u64(&rd);
                    put(&a, &len, 4);
                    if (len) put(&a, get_bytes(&rd, (int64_t)get_u64(&rd)), len);
                }
            } else spell_wide(in, q[2], &a);
            answer(&a, 0);
            free(a.p); free(b.p); free(in);
            continue;
        }
        if (q[0] == PATH_CHAIN) {                                       // no data: any table of columns, behind how many bytes it makes. Data: what C's packer makes of it, or nothing
            Buf a = {0};
            seed(q[1]);
            if (q[2]) chain_data(in, q[2], &a); else chain_any(&a);
            answer(&a, 0);
            free(a.p); free(in);
            continue;
        }
        if (q[0] == PATH_COSINES) {                                     // data with made-up pictures, what is left without them, and their notes, the first two behind their lengths
            Buf a = {0}, rest = {0}, notes = {0}, all = {0};
            seed(q[1]);
            g_odd = below(4) ? 0 : 1 + below(60);
            const uint32_t n = (uint32_t)waved(&rest, &notes, &all), left = (uint32_t)rest.n;
            put(&a, &n, 4); put(&a, all.p, n); put(&a, &left, 4); put(&a, rest.p, left); put(&a, notes.p, (size_t)notes.n);
            answer(&a, 0);
            free(a.p); free(rest.p); free(notes.p); free(all.p); free(in);
            continue;
        }
        if (q[0] == PATH_POINTS) {                                      // the same for pictures of black and white points
            Buf a = {0}, rest = {0}, notes = {0}, all = {0};
            seed(q[1]);
            PtList l = {0};
            while (!l.n || all.n > 1 << 20) { free(l.p); free(all.p); all = (Buf){0}; l = dotted(&all); }
            dot_notes(all.p, all.n, l, &rest, &notes);
            const uint32_t n = (uint32_t)all.n, left = (uint32_t)rest.n;
            put(&a, &n, 4); put(&a, all.p, n); put(&a, &left, 4); put(&a, rest.p, left); put(&a, notes.p, (size_t)notes.n);
            answer(&a, 0);
            free(a.p); free(rest.p); free(notes.p); free(all.p); free(l.p); free(in);
            continue;
        }
        if (q[0] == PATH_VIDEO) {                                       // a made-up film, with the data in front of its frames if there are any: all of it, what unpacking it takes, the first notes,
            Buf a = {0}, form = {0}, odd = {0};                         // of each frame how far it is from the one before it and how it is coded, and the bytes of that, and then what lies between them
            seed(q[1]);
            Film f = film_made(q[2] ? 8 : below(4) ? 20 : 70, in, q[2]);
            film_form(&f, &form);
            put_u64(&odd, (uint64_t)(f.sound ? f.odds + 1 : 0)); put(&odd, f.odd.p, (size_t)f.odd.n);
            const uint32_t head[] = {(uint32_t)f.n, (uint32_t)f.need, (uint32_t)form.n, (uint32_t)odd.n, (uint32_t)f.frames, (uint32_t)f.low.n, (uint32_t)(f.others.n - f.first)};
            put(&a, head, sizeof head); put(&a, f.in, (size_t)f.n); put(&a, form.p, (size_t)form.n); put(&a, odd.p, (size_t)odd.n);
            put(&a, f.low.p, (size_t)f.low.n); if (f.others.n) put(&a, f.others.p + f.first, head[6]);      // the bits that were put aside, and the samples that the tables don't have
            for (int t = 0, i = 0; t < f.frames; t++) {
                const uint32_t kind = f.again[t] ? 0 : 2 + f.given[i], at = kind == 3 ? 1 : 0, say[] = {(uint32_t)f.len[t], kind, kind ? (uint32_t)(f.at[i + 1] - f.at[i]) - at : 0};
                put(&a, say, sizeof say);
                if (kind) put(&a, f.v.p + f.at[i++] + at, say[2]);     // one that is packed in another way is there as it is
            }
            for (int i = 0; i < 2; i++) { const uint32_t m = (uint32_t)f.part[i].n; put(&a, &m, 4); put(&a, f.part[i].p, m); }
            answer(&a, 0);
            film_free(&f); free(a.p); free(form.p); free(odd.p); free(in);
            continue;
        }
        if (q[0] == 1000 + PATH_VIDEO) {                                // the data is a film. Another one whose colors come from it: the first notes, the tables and lists, all of it, and what a frame's planes take. Or nothing
            Buf a = {0};
            seed(q[1]);
            Recolored f = recolored_made(in, q[2]);
            if (f.n) { const Buf *const of[] = {&f.notes, &f.part, &f.all}; for (int i = 0; i < 3; i++) { const uint32_t m = (uint32_t)of[i]->n; put(&a, &m, 4); put(&a, of[i]->p, m); } const uint32_t m = (uint32_t)f.planes; put(&a, &m, 4); }
            answer(&a, 0);
            if (f.n) recolored_free(&f);
            free(a.p); free(in);
            continue;
        }
        if (q[0] == PATH_MIDDLE) {                                      // how long the made-up block is, and the data with it, as if a stream's block began at bit q[1]
            MiPlace *const p = calloc(1, sizeof *p);
            const int64_t at = q[1] >> 3;
            seed(q[1] ^ q[2] << 7);
            *p = (MiPlace){.bit = q[1], .have = below(3) ? (int)below((1 << 15) + 1) : -1};
            for (int i = 0; i < p->have; i++) p->text[i] = in[below(q[2])];
            uint8_t *const x = calloc(1, 4 + (size_t)q[2] + MI_BLOCK);
            memcpy(x + 4, in, (size_t)at);
            const uint32_t k = (uint32_t)mi_put(x + 4 + at, in, q[2] - at, p);
            memcpy(x, &k, 4);
            Buf b = {0};
            put(&b, x, 4 + (size_t)q[2] + k);
            answer(&b, 0);
            free(b.p); free(x); free(p); free(in);
            continue;
        }
        if (q[0] == PATH_OPEN) {                                        // which path it is, what stands in front of the parts, and the parts as they are; or nothing
            Buf b = {0}, a = {0};
            g_parts_stored = 1; g_block = q[2]; g_held = 0; g_hold_most = hold_limit(q[2]);
            if (open_encode(in, q[2], &b, 0, 0)) {
                Rd rd = {b.p, b.n, 0};
                const uint32_t path = (uint32_t)get_u64(&rd);
                const int64_t from = rd.i;
                int64_t pics = 0;
                get_u64(&rd); get_bytes(&rd, (int64_t)get_u64(&rd));
                if (path == PATH_PIECES) {
                    get_bytes(&rd, (int64_t)get_u64(&rd));
                    pics = (int64_t)get_u64(&rd);
                    const int64_t rules = (int64_t)get_u64(&rd);
                    if (rules) get_u64(&rd);
                    for (int64_t k = 0; k < rules; k++) { get_bytes(&rd, 4); get_u64(&rd); get_bytes(&rd, (int64_t)get_u64(&rd)); }
                    if (rules) get_bytes(&rd, (int64_t)get_u64(&rd));
                }
                const uint32_t head = (uint32_t)(rd.i - from);
                put(&a, &path, 4); put(&a, &head, 4); put(&a, b.p + from, head);
                for (int64_t k = 0; k < 3 + pics; k++) {
                    const uint32_t len = (uint32_t)get_u64(&rd);
                    put(&a, &len, 4);
                    if (len) put(&a, get_bytes(&rd, (int64_t)get_u64(&rd)), len);
                }
            }
            answer(&a, 0);
            free(a.p); free(b.p); free(in);
            continue;
        }
        Coder c;
        coder_init_enc(&c, 9 * (int64_t)q[2] + 65536);
        if (q[0] == PATH_FEW) { uint8_t val[4] = {0}; const int k = few_values(in, q[2], val); few_code(&c, in, q[2], val, k); }
        if (q[0] == PATH_BITS) bi_code(&c, in, q[2], (int)q[1]);
        if (q[0] == PATH_ASKED) ak_code(&c, in, q[2], q[1] & 0x1ffff, (int)(q[1] >> 17));  // the pixels of a row, and from bit 17 on how many bits a color has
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
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables();
    dw_tables(); lap_init();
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
