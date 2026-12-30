"""Made-up tables as PATH_NUM of prototype/fast/fast.c sends them, for compare.py here and in engine/inside_trial. What the coders would have written
is made up too: any bytes give some numbers, if there are enough."""

import struct


def u(v):
    b = b""
    while v > 127:
        b += bytes([v & 127 | 128])
        v >>= 7
    return b + bytes([v])


def some_float(r):
    way = r.random()
    if way < 0.7:
        return struct.pack("<f", r.choice([0, 1, -1, 0.01, 100, 1e-6, r.uniform(-3, 3), r.uniform(-1000, 1000)]))
    if way < 0.85:
        return struct.pack("<f", r.choice([float("nan"), float("inf"), float("-inf"), 1e38, -1e38, 1e-45, -0.0, 1e15, 1e10]))
    return r.randbytes(4)


def coded(r, size):
    way = r.random()
    if way < 0.6:
        return r.randbytes(size)
    if way < 0.8:
        return b"\xff" * size
    return b"".join(r.choice([b"\xff" * 50, r.randbytes(9)]) for _ in range(size // 20 + 1))[: size + 1]


def terms(k, deg):
    n = 1
    for i in range(1, k + 1):
        n = n * (deg + i) // i
    return n


def width(r):
    """How many places the decimals have, plus 1, or 0 for whole numbers, and how many bytes a number takes."""
    dec = r.choice([0, 0, 1, 2, 3, 4, 5, 6, 7])
    return dec, r.choice([4, 8]) if dec else r.choice([1, 2, 3, 4])


def frame(r, n, head, w, columns, dec, edge, put=u):
    """All of it but the path's number, for n bytes. `edge` gives the packed bytes that stand around the rows, and `put` writes a number."""
    rows = (n - head) // (w * columns)
    order, parts = r.choice([0, 1, 5, 48]), r.choice([1, 1, 2, 5, 64])
    all_ = rows * columns
    told = not dec and r.random() < 0.4  # the lowest bits of the words of each column
    out = put(w + 16 * told) + put(columns) + put(order) + put(parts) + put(head) + put(dec)
    bits = 52 if dec else 8 * w
    if told:
        most = 8 * w - 8
        low = [r.choice([most, most, most // 2, r.randint(0, most), 0 if r.random() < 0.3 else most]) for _ in range(columns)]
        bits -= min(low)
        for z in low:
            z += r.random() < 0.001
            out += put(z + 32 * r.choice([0, (1 << z) - 1, r.randrange(1 << z), 1 << z if r.random() < 0.002 else 0]))
    if dec or told:
        places, last = r.choice([0, 0, 1, 5, 40]) if all_ else 0, 0
        if 0 < all_ < 100 and r.random() < 0.1:  # as many as there are numbers, or one more
            places = all_ + r.randrange(2)
        out += put(places)
        for _ in range(places):
            d = min(r.choice([0, 1, 5, all_ // 40, all_ // 3]), all_ - 1 - last)
            last += d
            out += put(d) + r.randbytes(w)
    out += edge(n - rows * w * columns)
    if columns >= 3:
        few = r.choice([0, 1, 1, 3, 32])
        out += put(few)
        for _ in range(few):
            k = r.randint(1, 3)
            deg = r.randint(0, {1: 8, 2: 8, 3: 4}[k])
            out += bytes([r.randrange(columns), k, deg]) + bytes(r.randrange(columns) for _ in range(k))
            out += b"".join(some_float(r) for _ in range(2 * k + terms(k, deg)))
    for _ in range(columns):
        m = min(r.choice([0, 0, 0, 1, 2, 30, 129, 300, rows]), rows)
        out += put(m)
        if m:
            out += put(r.choice([0, 1, 2, 300, r.randrange(1 << 20), r.randrange(1 << 64)]))
            d = coded(r, m * 9 + 40)
            out += put(len(d)) + d
    per, left = (rows + parts - 1) // parts, rows
    for _ in range(parts):
        some, d = min(left, per), b""
        if 16 < bits <= 32:  # how many bits the filters leave out in each column, where 31 for the first says that there are none
            d += bytes(r.choice([0, 8, 30, 31, r.randrange(32)]) if r.random() < 0.9997 else r.randrange(256) for _ in range(columns))
        for _ in range((some + 4095) // 4096):
            for c in range(columns):
                more = min(c, 15) if r.random() < 0.3 else 0
                d += bytes([r.choice([0, 10, 14, 14, 63]) | (64 if more else 0) | r.choice([0, 0, 128])])
                d += b"".join(struct.pack("<h", r.choice([0, 0, 1, -1, 1000, -16384, 32767, r.randrange(-32768, 32768)])) for _ in range(order + more))
        d += coded(r, some * columns * 9 + 40)
        out += put(len(d)) + d
        left -= some
    return out
