"""compare.py FROM TO COUNT [FILE...]: for each seed from FROM to TO, makes COUNT videos that aren't packed, in any of nine layouts, with nothing, marks or sound between their frames, and
damages some. `frames` and frames.h of prototype/fast say which frames lie in them. Then they do that with the files, if any. Stops at the first difference.

TMPDIR says where the files go; see engine/pieces/pieces.py for FAST, C, CFLAGS and RATTLE."""

import collections
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

WIDE, HIGH = 480, 400  # of the pictures that frames are cut from
KINDS = ["420", "422", "444", "gray", "nv12", "bgr", "bgra", "uyvy", "yuyv"]
BETWEEN = ["nothing", "nothing", "marks", "sound", "sounds", "sounds", "still"]


def picture(rnd, noise):
    """Waves, edges and patches, and four times with other noise."""
    waves = [(rnd.uniform(0.004, 0.2), rnd.uniform(0.004, 0.2), rnd.uniform(0, 6), rnd.uniform(4, 25)) for _ in range(4)]
    a = [[x * p + s for x in range(WIDE)] for p, _, s, _ in waves]
    boxes = [(rnd.randrange(WIDE), rnd.randrange(HIGH), rnd.randrange(4, 120), rnd.randrange(4, 90), rnd.randrange(-50, 50)) for _ in range(30)]
    rows = []
    for y in range(HIGH):
        line = [128.0] * WIDE
        for (_, q, _, h), w in zip(waves, a):
            s = y * q
            line = [v + h * math.sin(u + s) for v, u in zip(line, w)]
        for x0, y0, w, h, v in boxes:
            if y0 <= y < y0 + h:
                line[x0 : x0 + w] = [u + v for u in line[x0 : x0 + w]]
        rows.append([bytes(min(255, max(0, int(v + e))) for v, e in zip(line, rnd.choices(noise, k=WIDE))) for _ in range(4)])
    return rows


def cut(rnd, p, w, h, x, y):
    return [rnd.choice(p[y + j])[x : x + w] for j in range(h)]


def mixed(planes):
    """The samples of some planes in turn."""
    n = len(planes)
    out = bytearray(n * len(planes[0]))
    for i, p in enumerate(planes):
        out[i::n] = p
    return bytes(out)


def frame(rnd, kind, pics, w, h, x, y, pad):
    y1 = cut(rnd, pics[0], w, h, x, y)
    small, low = kind in ("420", "nv12"), kind in ("420", "nv12", "422", "uyvy", "yuyv")
    u, v = (cut(rnd, p, w // 2 if low else w, h // 2 if small else h, x // 2, y // 2) for p in pics[1:3])
    if kind in ("420", "422", "444"):
        return b"".join(y1 + u + v)
    if kind == "gray":
        return b"".join(y1)
    if kind == "nv12":
        return b"".join(y1) + mixed([b"".join(u), b"".join(v)])
    if kind == "bgr":
        return b"".join(mixed(r) + bytes(pad) for r in zip(y1, cut(rnd, pics[0], w, h, x + 1, y), v))
    if kind == "bgra":
        return mixed([b"".join(y1), b"".join(cut(rnd, pics[0], w, h, x + 1, y)), b"".join(v), b"\xff" * (w * h)])
    y1, u, v = (b"".join(p) for p in (y1, u, v))
    return mixed([u, y1[::2], v, y1[1::2]] if kind == "uyvy" else [y1[::2], u, y1[1::2], v])


def deeper(rnd, b, bits):
    """As samples of two bytes with so many bits, the lowest of them noise."""
    k = bits - 8
    low = int.from_bytes(b.translate(bytes(i << k & 255 for i in range(256))), "big") | int.from_bytes(rnd.randbytes(len(b)).translate(bytes(i & (1 << k) - 1 for i in range(256))), "big")
    return mixed([low.to_bytes(len(b), "big"), b.translate(bytes(i >> 8 - k for i in range(256)))])


def sound(rnd, n):
    a, f = rnd.choice([300, 3000, 12000]), rnd.uniform(0.02, 0.2)
    return b"".join(int(a * math.sin(i * f) + rnd.gauss(0, 100)).to_bytes(2, "little", signed=True) for i in range(n // 2))


def video(rnd, pics):
    kind, between = rnd.choice(KINDS), rnd.choice(BETWEEN)
    bits = rnd.choice([8, 8, 8, 10, 12]) if kind in KINDS[:4] else 8
    w, h, many = rnd.randrange(160, 320, 4), rnd.randrange(100, 240, 4), rnd.randrange(8, 26)
    pad = -3 * w % 4 if kind == "bgr" else 0
    dx, dy = (0, 0) if between == "still" else (rnd.randrange(-5, 6), rnd.randrange(-3, 4))
    x, y = (0 if v > 0 else room if v < 0 else room // 2 for v, room in ((dx, WIDE - w - 2), (dy, HIGH - h)))
    fixed, out = sound(rnd, rnd.randrange(200, 5000, 2)), [rnd.randbytes(rnd.choice([0, 13, 512, 4000]))]
    for _ in range(many):
        b = frame(rnd, kind, pics, w, h, x, y, pad)
        x, y = min(max(x + dx, 0), WIDE - w - 2), min(max(y + dy, 0), HIGH - h)
        out += [b"FRAME\n" if between == "marks" else b"", deeper(rnd, b, bits) if bits > 8 else b]
        out.append(fixed if between == "sound" else sound(rnd, rnd.randrange(100, 9000, 2)) if between == "sounds" and rnd.random() < 0.7 else b"")
    return kind, b"".join(out) + rnd.randbytes(rnd.choice([0, 7, 3000]))


def damaged(rnd, d):
    way, d = rnd.randrange(6), bytearray(d)
    if way == 0:
        d = d[rnd.randrange(len(d) // 2) :][: rnd.randrange(131072, len(d) // 2 + 131073)]
    elif way == 1:
        for _ in range(rnd.randrange(1, 3000)):
            d[rnd.randrange(len(d))] = rnd.randrange(256)
    elif way == 2:
        for _ in range(rnd.randrange(1, 20)):
            x = rnd.randrange(len(d))
            del d[x : x + rnd.randrange(1, 9000)]
    elif way == 3:
        k = rnd.randrange(20000, max(20001, len(d) // 3))
        d = (d[:k] * (len(d) // k + 1))[: len(d)]
    elif way == 4:
        d = d[: rnd.randrange(300, 200000)]
    return bytes(d)


def main(first, last, count, *files):
    c, rattle = programs("frames")
    found, size, alike = collections.Counter(), 0, 0

    def compare(name, where):
        a, b = (subprocess.run([str(p), name], check=True, capture_output=True, text=True).stdout for p in (c, rattle))
        if a != b:
            sys.exit(f"{where}: C and here\n{a[:300]}\n{b[:300]}")
        return a.split()[0]

    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, last + 1):
            rnd = random.Random(seed)
            noise = [round(rnd.gauss(0, rnd.choice([0.3, 1, 3]))) for _ in range(997)]
            pics = [picture(rnd, noise) for _ in range(3)]
            for _ in range(count):
                kind, d = video(rnd, pics)
                whole = rnd.random() < 0.6
                d = d if whole else damaged(rnd, d)
                Path(f"{folder}/it").write_bytes(d)
                was = compare(f"{folder}/it", f"seed {seed}, {kind}")
                found[was] += 1
                alike += whole and was == kind
                size += len(d)
    for name in files:
        found[compare(name, name)] += 1
    print(f"{sum(found.values())} files, {size} bytes of them made up: C and the port find the same frames in each. " + ", ".join(f"{k}: {v}" for k, v in found.most_common()) + f"; as they were made: {alike}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
