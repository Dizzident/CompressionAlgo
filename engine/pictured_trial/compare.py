"""compare.py FROM TO COUNT: packs COUNT made-up pictures for each seed from FROM to TO with engine/pictured, which is told how the pixels stand in every other one, and finds that out by itself in the
rest. The program restores each and compares. The sizes are printed next to those of grid_encode() of prototype/fast/fast.c, which is always told. TMPDIR says where the files go. C and RATTLE may
name programs that are there already. With SAY=1, those that take clearly more than C's are listed. With DEEP=50, half of the pictures are photos that were stored as brightness and two colors before,
and it is printed how many of these are packed as such by both."""

import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")  # or another version of the C code
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/pictured_trial/pictured_trial")


def build(to):
    sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
    subprocess.run(["nice", "cc", "-O2", "-march=native", "-ffp-contract=off", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}", f"-I{sais}/include", "-Wno-unknown-pragmas", "-w",
                    Path(__file__).parent / "pictures.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def picture(r):
    """How the pixels stand in it, and the bytes."""
    count, wide = r.choice([1, 1, 2, 3, 3, 3, 4]), r.choice([1, 1, 2])
    width = r.choice([1, 2, 3, 7, 15, 16, 17, 33, 64, 100, 211, 256, 500, 1024])
    top = 255 if wide == 1 else r.choice([255, 1023, 4095, 65535])
    if r.random() < 0.1:
        top = r.choice([0, 1, 15, 100])
    rows = min(r.choice([0, 1, 2, 3, 9, 40, 100, 300, 900]), 60000 // width // count + 1)
    head = r.choice([0, 0, 0, 1, 2, 15, 54, 128, 1000])
    kind, noise, alike = r.randrange(5), r.choice([0, 0.5, 2, 8, 40]) * top / 255, r.choice([0.2, 1, 1])
    waves = [(r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1), r.uniform(0, 6)) for _ in range(3)]
    tint = [r.uniform(0.5, 1.2) for _ in range(count)]
    out, before = bytearray(r.randbytes(head) if r.random() < 0.5 else bytes(head)), None
    for y in range(rows):
        row = []
        for x in range(width):
            if kind == 0:  # noise
                base = r.uniform(0, top)
            elif kind == 1 or not (x or y):  # waves
                base = top * (0.5 + 0.15 * sum(math.sin(a * x + b * y + c) for a, b, c in waves))
            elif kind == 2:  # areas of one color
                base = None if r.random() < 0.97 else r.uniform(0, top)
            elif kind == 3:  # lines of a text
                base = top if (x * 7 + (y // 5) * 13) % 11 < 6 or y % 9 > 5 else 0
            else:  # a slope with an edge
                base = top * ((x + y) / (width + rows)) * (0.5 if x * 3 > width + y else 1)
            shared = r.gauss(0, 1) * noise
            for c in range(count):
                if base is None:
                    v = row[-count] if x and (not before or r.random() < 0.7) else before[len(row)] if before else top // 2
                elif c == 3:
                    v = top if base > top / 3 else 0
                else:
                    v = base * tint[c] + shared * alike + r.gauss(0, 1) * noise * (1 - alike)
                row.append(min(max(int(v), 0), top))
        out += struct.pack(f"<{len(row)}{'B' if wide == 1 else 'H'}", *row)
        before = row
    if r.random() < 0.3:
        out += r.randbytes(r.randrange(200))
    return (width, count, wide, head), bytes(out)


def photo(r):
    """Channels that were computed from a brightness and two colors, which may have been stored at half the width and height."""
    a, b, c, d, e = r.choice([(1, 1.402, -0.344136, -0.714136, 1.772), (1.164383, 1.596027, -0.391762, -0.812968, 2.017232), (1.3584, 1.8215, -0.4302, -0.9271, 2.2179)])
    width, rows, half = r.randrange(200, 420), r.randrange(180, 320), r.choice([0, 1, 2])
    waves = [(r.uniform(-0.04, 0.04), r.uniform(-0.04, 0.04), r.uniform(0, 6)) for _ in range(9)]
    grain = r.uniform(1, 6)

    def plane(k, w, h, step, high, noise):
        return [[128 + high * sum(math.sin(p * x * step + q * y * step + o) for p, q, o in waves[k : k + 3]) / 3 + r.gauss(0, noise) for x in range(w)] for y in range(h)]

    light = [[round(v) for v in row] for row in plane(0, width, rows, 1, 90, grain)]
    colors, out = [], bytearray()
    for k in (3, 6):
        if not half:
            colors.append([[round(v) - 128 for v in row] for row in plane(k, width, rows, 1, 50, grain / 3)])
            continue
        small = [[round(v) - 128 for v in row] for row in plane(k, width // 2 + 1, rows // 2 + 1, 2, 50, grain / 3)]
        full = []
        for y in range(rows):
            row = []
            for x in range(width):
                i, j = y // 2, x // 2
                if half == 1 or not (x % 2 or y % 2):  # the same color for four pixels
                    row.append(small[i][j])
                else:  # the mean of the two or four nearest
                    l = [small[i][j], small[min(i + y % 2, rows // 2)][j], small[i][min(j + x % 2, width // 2)], small[min(i + y % 2, rows // 2)][min(j + x % 2, width // 2)]]
                    row.append((sum(l) + 2) // 4)
            full.append(row)
        colors.append(full)
    for y in range(rows):
        for l, u, v in zip(light[y], colors[0][y], colors[1][y]):
            for x in (a * l + b * v, a * l + c * u + d * v, a * l + e * u):
                out.append(min(max(math.floor(x + 0.5), 0), 255))
    return (width, 3, 1, 0), bytes(out)


def png(r, shape, d):
    """The same picture as a PNG file, whose rows are filtered in all the ways there are."""
    width, count, wide, head = shape
    row, step = width * count * wide, count * wide
    rows = (len(d) - head) // row
    before, out = bytes(row), bytearray()
    ways = [r.randrange(5)] if r.random() < 0.3 else range(5)
    for y in range(rows):
        now = d[head + y * row : head + (y + 1) * row]
        best = None
        for way in ways:
            text = bytearray([way])
            for i, v in enumerate(now):
                a, b, c = now[i - step] if i >= step else 0, before[i], before[i - step] if i >= step else 0
                p = a + b - c
                near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
                text.append(v - (0, a, b, (a + b) // 2, near)[way] & 255)
            cost = sum(min(v, 256 - v) for v in text[1:])
            if best is None or cost < best[0]:
                best = cost, text
        out += best[1]
        before = now
    text = zlib.compress(bytes(out), r.choice([1, 6, 9]))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    size = r.choice([8192, 65536, 1 << 30])
    parts = b"".join(chunk(b"IDAT", text[i : i + size]) for i in range(0, len(text), size))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", width, rows, 8 * wide, (0, 0, 4, 2, 6)[count], 0, 0, 0)) + parts + chunk(b"IEND", b"")


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/pictured_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "pictures")
    if not c.exists():
        build(c)
    sums, worse, none = {"told": [0, 0, 0], "found": [0, 0, 0]}, Counter(), 0
    deep, hidden = int(os.environ.get("DEEP") or 0), Counter()
    for seed in range(first, last + 1):
        r = random.Random(seed)
        made = [photo(r) if deep and r.randrange(100) < deep else picture(r) for _ in range(count)]
        for told in (True, False):
            cases = [struct.pack("<6I", len(d), *(s if told else (0, 0, 0, 0)), 0) + d for s, d in made]
            (folder / "cases").write_bytes(b"".join(cases))
            p = subprocess.run([RATTLE, folder / "cases"], capture_output=True, text=True)
            assert p.returncode == 0, (seed, p.returncode, p.stderr[-2000:], str(folder))
            lines = p.stdout.splitlines()
            if told:
                sizes = [tuple(map(int, l.split())) for l in subprocess.run([c, folder / "cases"], check=True, capture_output=True, text=True).stdout.splitlines()]
            assert len(lines) == len(made) == len(sizes), (seed, len(lines), len(made), len(sizes))
            for k, (line, (shape, d), (_, size, there)) in enumerate(zip(lines, made, sizes)):
                if line.endswith("no picture"):
                    none += 1
                    continue
                own = tuple(map(int, line.split()[1:5]))
                ours, name = int(line.split()[7]), "told" if told else "found"
                hidden[f"{'both' if there else 'only here'}" if line.endswith("hidden") else "only C" if there else "none"] += 1
                sums[name] = [a + b for a, b in zip(sums[name], (len(d), ours, size))]
                if ours > size * 1.03 + 50:
                    worse[f"{name}, {'the same shape' if own[:3] == shape[:3] else 'another shape'}"] += 1
                    if os.environ.get("SAY"):
                        print(f"seed {seed}, picture {k}: {len(d)} bytes, {shape}: {size}; packed as {own}: {ours}")
    shutil.rmtree(folder)
    for name, (raw, ours, theirs) in sums.items():
        print(f"{name}: {raw} bytes of pictures all came back from {ours} bytes. C takes {theirs}")
    print(f"{none} seen as no picture. Clearly larger than C's:", dict(worse), "Hidden planes were found by:", dict(hidden))


if __name__ == "__main__":
    main()
