// Made-up vectors of length 1 and lists of triangles in any data, and what vectors.h and corners.h of prototype/fast make of them. For inside_trial, behind fast.c and chance.h.

// k floats whose squares add up to 1 or nearly so, or now and then some that no vector has.
static void shape_vector(uint8_t *p, int k) {
    float x[4];
    double s = 0;
    for (int j = 0; j < k; j++) { x[j] = below(12) ? (float)(below(2001) - 1000) / (1 + below(1000)) : 0; s += (double)x[j] * x[j]; }
    s = s > 0 ? sqrt(s) : 1;
    for (int j = 0; j < k; j++) x[j] = (float)(x[j] / s);
    if (!below(3)) for (int j = 0; j < k; j++) x[j] = roundf(x[j] * 1e4f) / 1e4f;                    // as a text gives them
    if (!below(4)) { uint32_t v; memcpy(&v, &x[k - 1], 4); v += (uint32_t)(below(41) - 20); memcpy(&x[k - 1], &v, 4); }
    if (!below(20)) {
        static const uint32_t odd[] = {0, 0x80000000u, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffffffff, 1, 0x807fffff, 0x00800000, 0x7f7fffff, 0x3f7fffff, 0x3f800001, 0x33800000, 0x1f800000};
        memcpy(&x[below(k)], &odd[below(sizeof odd / sizeof *odd)], 4);
    }
    memcpy(p, x, 4 * (size_t)k);
}
static int shape_order(const void *a, const void *b) { const int64_t x = ((const UvRun *)a)->at, y = ((const UvRun *)b)->at; return (x > y) - (x < y); }
// Runs anywhere, also one over the other. Most of them get vectors first. Then what says where they are, and the data as the packer changes it, in place.
static int shape_vectors(uint8_t *in, int64_t n, Buf *out) {
    if (n < 8) return 0;
    enum { MOST = 300 };
    UvRun r[MOST];
    int count = 0;
    const int most = 1 + below(below(5) ? 6 : MOST), thin = below(4) ? 1 : 30;
    int64_t left = n / 4;
    for (int t = 0; t < 3 * most && count < most && left; t++) {
        UvRun v = {0, 0, 0, 2 + below(3)};
        v.step = 4 * v.k + (below(3) ? 4 * below(6) : below(2) ? below(20) : below(UV_FAR - 4 * v.k + 1));
        const int64_t room = n - 4 * v.k;
        if (room < 0) continue;
        const int64_t all = room / v.step + 1;
        v.count = below(3) ? all : 1 + below(all);
        if (v.count > left / thin + 1) v.count = 1 + below(left / thin + 1);
        if (v.count > left) v.count = left;
        const int64_t free_ = room - (v.count - 1) * v.step;
        v.at = below(5) ? below(free_ + 1) : below(2) ? 0 : free_;
        must(uv_sound(&v, n));
        left -= v.count;
        r[count++] = v;
    }
    if (!count) return 0;
    qsort(r, (size_t)count, sizeof *r, shape_order);
    if (below(8)) for (int i = 0; i < count; i++) if (below(8)) for (int64_t j = 0; j < r[i].count; j++) if (below(30)) shape_vector(in + r[i].at + j * r[i].step, r[i].k);
    put_u64(out, (uint64_t)count);
    int64_t from = 0;
    for (int i = 0; i < count; i++) {
        uv_run(in, &r[i], 0);
        put_u64(out, (uint64_t)(r[i].at - from)); put_u64(out, (uint64_t)r[i].count); put_u64(out, (uint64_t)(r[i].step * 4 + r[i].k - 1));
        from = r[i].at;
    }
    return 1;
}

// A list of triangles with numbers below the size: a surface whose triangles share edges, a strip, or any numbers.
static void shape_triangles(uint8_t *in, const CnRun *r) {
    const uint32_t size = r->wide == 2 && r->size > 65536 ? 65536 : r->size;
    const int kind = below(5), odd = below(3) ? 1 + below(200) : 1 << 30, again = 1 + below(400);
    uint32_t (*const t)[3] = malloc((size_t)r->count * sizeof *t);
    int64_t top = -1;
    for (int64_t i = 0; i < r->count; i++) {
        uint32_t *const v = t[i];
        if (kind == 0 || !below(odd)) for (int k = 0; k < 3; k++) v[k] = (uint32_t)below(size);
        else if (kind == 1) for (int k = 0; k < 3; k++) v[k] = (uint32_t)((i + k) % size);                            // a strip
        else if (!i || (!below(again) && size > 3)) {
            const int turn = below(3);
            for (int k = 0; k < 3; k++) v[k] = (uint32_t)((k + turn) % 3 % size);
            if (!below(9) && size > 3) v[0] = 3, v[1] = v[2] = 0;                                                      // looks like a first one, and isn't
            top = 2;
        } else {                                                                                                       // on an edge of an earlier one, the other way round
            const uint32_t *const u = t[i - 1 - below(i < 40 ? i : below(5) ? 3 : 40)];
            const int e = below(3), turn = below(3);
            uint32_t three[3] = {u[(e + 1) % 3], u[e], 0};
            const uint32_t *const w = t[i - 1 - below(i < 60 ? i : 60)];
            three[2] = below(2) ? (uint32_t)((top + 1) % size) : below(4) ? w[below(3)] : (uint32_t)below(size);
            for (int k = 0; k < 3; k++) v[k] = three[(k + turn) % 3];
        }
        if (below(300) == 0 && size == 65536 && r->wide == 2) v[below(3)] = 65535;
        for (int k = 0; k < 3; k++) if (v[k] > top) top = v[k];
        for (int k = 0; k < 3; k++) cn_put(in + r->at + i * r->step + k * r->wide, r->wide, v[k]);
    }
    free(t);
}
// Lists anywhere, one behind the other. What says where they are, and the three parts, each behind its length.
static int shape_corners(uint8_t *in, int64_t n, Buf *out) {
    enum { MOST = 200 };
    CnRun r[MOST];
    Buf head = {0}, rest = {0};
    int count = 0;
    const int most = 1 + below(below(5) ? 4 : MOST), small = below(4) ? 1 : 40;
    int64_t from = 0, corners = 0;
    uint32_t size = 0;
    while (count < most) {
        CnRun v = {from, 0, 0, 2 + 2 * below(2), 0};
        v.step = 3 * v.wide + (below(2) ? 0 : below(5));
        const int64_t room = n - from - 3 * v.wide;
        if (room < 0) break;
        const int64_t all = room / v.step + 1;
        v.count = below(3) ? 1 + below(all / small + 1) : 1 + below(least(all, 5));
        if (v.count > all) v.count = all;
        const int64_t free_ = room - (v.count - 1) * v.step;
        v.at += below(3) ? below(free_ / (1 + below(20)) + 1) : below(4) ? 0 : free_;
        v.size = (uint32_t)(below(3) ? 1 + below(3 * v.count) : 1 + below(v.count / 2 + 1));
        if (!below(9)) v.size = (uint32_t)(3 * v.count);
        must(cn_sound(&v, n));
        shape_triangles(in, &v);
        r[count++] = v; from = cn_end(&v); corners += 3 * v.count;
        if (v.size > size) size = v.size;
    }
    if (!count) return 0;
    uint8_t *const code = malloc((size_t)corners + 32), *const far = malloc((size_t)corners * 4 + 32);
    CnState s = {.v = calloc(size, sizeof(CnVertex))};
    CnBytes y = {code, far, code + corners, far + 4 * corners};
    put_u64(&head, (uint64_t)count);
    from = 0;
    for (int i = 0; i < count; i++) {
        const CnRun *const v = &r[i];
        must(cn_run(in, v, &s, &y, 0, NULL));
        put(&rest, in + from, (size_t)(v->at - from));
        for (int64_t k = 1; k < v->count; k++) put(&rest, in + v->at + (k - 1) * v->step + 3 * v->wide, (size_t)(v->step - 3 * v->wide));
        put_u64(&head, (uint64_t)(v->at - from)); put_u64(&head, (uint64_t)v->count); put_u64(&head, v->size); put_u64(&head, (uint64_t)(v->wide / 2 * 8 + v->step - 3 * v->wide));
        from = cn_end(v);
    }
    put(&rest, in + from, (size_t)(n - from));
    must(y.code == code + corners);
    const uint32_t need = (uint32_t)(count * 32 + size * 36 + corners + (y.far - far));       // what restoring holds for these
    put(out, &need, 4);
    const Buf part[4] = {head, {.p = code, .n = corners}, {.p = far, .n = y.far - far}, rest};
    for (int k = 0; k < 4; k++) { const uint32_t m = (uint32_t)part[k].n; put(out, &m, 4); if (m) put(out, part[k].p, m); }
    free(s.v); free(code); free(far); free(head.p); free(rest.p);
    return 1;
}
