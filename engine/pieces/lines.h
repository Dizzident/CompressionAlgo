// Text whose numbers stand in a table (path 5), made up from the inside: the forms of the columns, the text with its marks, and any numbers. Returns
// how long the text is, and puts the rest of the block behind `out`. fast.c and chance.h are included before.
static int64_t line_up(Buf *out) {
    const int ncol = below(5) ? below(6) : below(TMAXC + 1), R = below(20) ? below(256) : below(1000), P = below(30) ? below(256) : R & 255, most = below(9) ? 60 : 2000;
    int fI[TMAXC], fF[TMAXC];
    put_u64(out, below(20) ? (uint64_t)R : (uint64_t)R + ((uint64_t)rnd() << 32));     // only the low 32 bits count
    put_u64(out, (uint64_t)P + 1); put_u64(out, (uint64_t)ncol);
    for (int c = 0; c < ncol; c++) {
        fI[c] = below(3) ? 1 : below(TMAXD + 1); fF[c] = below(3) ? below(4) - 1 : below(TMAXD + 2) - 1;
        put_u64(out, (uint64_t)fI[c]); put_u64(out, (uint64_t)fF[c] + 1);
    }
    uint8_t *const sk = malloc(4 * TMAXC * 2001);
    int64_t k = 0, rows = 1;
    const int each = below(4) ? ncol : below(TMAXC), full = below(3);
    for (int l = below(most); l > 0; l--) {
        const int has = full ? each : below(each + 1);
        for (int c = 0; c < has && (c < ncol || !below(3000)); c++) { sk[k++] = (uint8_t)P; if (below(9)) sk[k++] = (uint8_t)(below(3) ? ' ' : below(256)); }
        sk[k++] = (uint8_t)R;
    }
    for (int64_t i = 0; i < k; i++) rows += sk[i] == R;
    uint8_t *const b = malloc((size_t)rows * ncol * 4 + 1);
    const int bits = 1 + below(32), slow = below(2);
    for (int64_t i = 0; i < rows * ncol; i++) {
        uint32_t v = rnd() >> (32 - bits);
        if (slow && i >= ncol) { memcpy(&v, b + 4 * (i - ncol), 4); v += (uint32_t)(below(9) - 4); }
        else if (below(2)) v = -v;
        if (!below(50)) v = 1u << 31;
        memcpy(b + 4 * i, &v, 4);
    }
    int64_t n = 0;
    int j = 0;
    for (int64_t i = 0, r = 0; i < k; i++) {                // how long the text is
        char t[32];
        int32_t v;
        if (sk[i] == R) { n++; r++; j = 0; continue; }
        if (sk[i] != P) { n++; continue; }
        if (j >= ncol) { n += 3; continue; }
        memcpy(&v, b + 4 * (r * ncol + j), 4);
        n += text_render(v, fI[j], fF[j], t); j++;
    }
    put_u64(out, (uint64_t)k);
    bwt_encode_raw(sk, k, out);
    if (ncol) {
        g_rows_known = 1;
        num_encode(b, rows * ncol * 4, (NumCfg){4, ncol, below(4), segments(rows, ncol), 0}, out);
        g_rows_known = 0;
    }
    free(b); free(sk);
    return n;
}
