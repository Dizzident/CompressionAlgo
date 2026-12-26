// The C half of compare.sh for the steps that prototype/fast/token.h has of its own: tk_code, tk_even and tk_symbol, mixed with those of coder.h.
//   tokens SEED CASES OPS STREAMS VALUES OPS2 DAMAGED VALUES2
// makes scripts (src/main.rt has the format), codes and decodes them, damages the streams and decodes those too. tk_symbol is the real one, with its
// contexts and weights. It learns while it decodes, so what is damaged gives it other shares, and OPS2 has those.
#include "coder.h"
static uint64_t S;
static uint64_t rnd(void) { S += 0x9E3779B97F4A7C15ull; uint64_t z = S; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull; z = (z ^ z >> 27) * 0x94D049BB133111EBull; return z ^ z >> 31; }
static uint64_t under(uint64_t n) { return rnd() % n; }
static uint16_t shares[16];
static int aim;                          // let the next symbol be the one whose share holds the multiple of 2^32 between the bounds
static long bitwise, least = 65536;
static void watch(const uint32_t *b, int *v, const Coder *c) {       // compare.sh puts a call of this into its copy of token.h, where the shares are known
    for (int k = 0; k < 16; k++) { const long d = (long)b[k + 1] - (long)b[k]; if (d < least) least = d; shares[k] = (uint16_t)b[k]; }
    const uint64_t part = (c->x2 - c->x1) >> 16;
    if (part < 16) bitwise++;
    else if (aim && !c->dec) { const uint64_t q = ((((c->x1 >> 32) + 1) << 32) - c->x1) / part; int k = 15; while (b[k] > q) k--; *v = k; }
}
#define TK_WATCH(b, v, c) watch(b, v, c)
#include "token.h"
typedef struct { uint8_t kind, ctx; uint16_t p; uint64_t v; } __attribute__((packed)) Op;
enum { TB = 6 };
typedef struct { TkBank *b; TkSlot *t; } Bank;
static Bank bank(void) { return (Bank){aligned_alloc(64, sizeof(TkBank)), aligned_alloc(64, sizeof(TkSlot) * (TK_A << TB))}; }
static void again(Bank to, Bank from) { memcpy(to.b, from.b, sizeof(TkBank)); memcpy(to.t, from.t, sizeof(TkSlot) * (TK_A << TB)); to.b->t = to.t; }
static uint32_t ctx[1024][8]; static int s0[1024], s1[1024];
static uint64_t step(Coder *c, Bank a, const Op *o, int i) {
    if (o->kind == 0) return (uint64_t)code(c, o->v != 0, o->p);
    if (o->kind == 1) return (uint64_t)code_byte(c, (int)(o->v & 255));
    if (o->kind == 3) return (uint64_t)tk_code(c, o->v != 0, o->p);
    if (o->kind == 4) return (uint64_t)tk_even(c, (int)o->v);
    TkU8 h; memcpy(&h, ctx[i], 32);
    return (uint64_t)tk_symbol(a.b, c, h, (int)o->v, s0[i], s1[i]);
}
static void keep(FILE *f, const Op *o) { fwrite(o, sizeof *o, 1, f); if (o->kind == 5) fwrite(shares, sizeof shares, 1, f); }
int main(int argc, char **argv) {
    static Op op[1024];
    FILE *f[6];
    for (int k = 0; k < 6; k++) if (!(f[k] = fopen(argv[3 + k], "wb"))) return 3;
    const long cases = atol(argv[2]);
    long wrong = 0, over = 0, steps = 0;
    S = strtoull(argv[1], 0, 0) * 1000003;
    tk_tables();
    Bank start = bank(), a = bank();
    for (long q = 0; q < cases; q++) {
        tk_bank_init(start.b, TB, (int)under(2), start.t);
        const int odd = (int)under(4), few = 1 + (int)under(20);
        const float big = odd == 1 ? 1 : odd == 2 ? 30 : 1e6f;
        if (odd) for (int z = 0; z < 2; z++) for (int s = 0; s < TK_SETS; s++) for (int i = 0; i < TK_A; i++) start.b->w[z][s][i] = ((float)under(2001) - 1000) / 1000 * big;
        again(a, start);
        const uint32_t n = 1 + (uint32_t)under(600);
        Coder c; coder_init_enc(&c, 8);
        fwrite(&n, 4, 1, f[0]);
        for (uint32_t i = 0; i < n; i++) {
            Op *o = &op[i];
            const uint64_t R = c.x2 - c.x1, low = (((c.x1 >> 32) + 1) << 32) - c.x1;
            static const uint8_t kinds[] = {5, 5, 5, 5, 5, 3, 3, 4, 0, 1};
            *o = (Op){.kind = kinds[under(10)]};
            aim = under(4) != 0;
            if (o->kind == 0) { o->p = (uint16_t)under(4096); o->v = under(2); }
            else if (o->kind == 1) o->v = under(256);
            else if (o->kind == 3) {
                const uint64_t part = R >> 16;
                int64_t p = aim && part ? (int64_t)(low / part) + (int64_t)under(4) - 1 : (int64_t)under(65536);
                o->p = (uint16_t)(p < 0 ? 0 : p > 65535 ? 65535 : p); o->v = aim && part ? c.x1 + part * o->p >= c.x1 + low : under(2);
            } else if (o->kind == 4) { const uint64_t d = R / 10 ? low / (R / 10) : 0; o->v = !aim ? under(10) : d > 9 ? 9 : d; }
            else {
                for (int k = 0; k < 8; k++) ctx[i][k] = (uint32_t)(under(few) * 0x9E3779B97F4A7C15ull >> 20) + (uint32_t)k;
                s0[i] = (int)under(few); s1[i] = (int)under(few); o->v = under(under(2) ? 16 : 3);
            }
            o->v = step(&c, a, o, (int)i);
            if (!((c.x1 ^ c.x2) >> 32)) { fprintf(stderr, "bounds with the same 32 bits\n"); return 1; }
            keep(f[0], o); steps++;
        }
        uint32_t size = (uint32_t)coder_finish(&c);
        uint8_t *s = malloc(size + 16);
        memcpy(s, c.out, size); free(c.out);
        for (int hurt = 0; hurt < 2; hurt++) {
            if (hurt) {
                const int how = (int)under(5);
                if (how == 0) s[under(size)] ^= (uint8_t)(1 << under(8));
                if (how == 1) size = (uint32_t)under(size + 1);
                if (how == 2) { const uint32_t more = 1 + (uint32_t)under(12); for (uint32_t k = 0; k < more; k++) s[size + k] = (uint8_t)(under(2) ? 255 : under(256)); size += more; }
                if (how == 3) for (uint32_t k = (uint32_t)under(size); k < size; k++) s[k] = (uint8_t)rnd();
                if (how == 4) memset(s, under(2) ? 255 : 0, size);
                fwrite(&n, 4, 1, f[3]);
            }
            fwrite(&size, 4, 1, f[hurt ? 4 : 1]); fwrite(s, 1, size, f[hurt ? 4 : 1]);
            uint8_t *in = malloc(size ? size : 1); memcpy(in, s, size);          // of its own, so that reading beyond it is noticed
            Coder d; coder_init_dec(&d, in, size);
            again(a, start);
            for (uint32_t i = 0; i < n; i++) {
                Op o = op[i]; o.v = 0;
                uint64_t got = step(&d, a, &o, (int)i);
                if (hurt) keep(f[3], &o); else { wrong += got != op[i].v; over += coder_over(&d); }
                if (coder_over(&d)) got |= 1ull << 63;
                fwrite(&got, 8, 1, f[hurt ? 5 : 2]);
            }
            free(in);
        }
        free(s);
    }
    for (int k = 0; k < 6; k++) fclose(f[k]);
    free(start.b); free(start.t); free(a.b); free(a.t);
    fprintf(stderr, "%ld steps, %ld symbols bit by bit, least share %ld, %ld wrong values, %ld times read too far\n", steps, bitwise, least, wrong, over);
    return wrong || over || least < 1;
}
