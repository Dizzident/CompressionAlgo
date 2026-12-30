"""compare.py FROM TO COUNT: tests engine/planes with COUNT made-up pictures for each seed from FROM to TO. Stops at the first difference.

grid_run() of prototype/fast/fast.c codes one or two bands of each, and then it and engine/planes decode them, whole or damaged: they have to give the same
samples, or both nothing. TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")  # or another version of the C code
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/planes_trial/planes_trial")


def build(to):
    sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-ffp-contract=off", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}", f"-I{sais}/include",
                    "-Wno-unknown-pragmas", "-w", Path(__file__).parent / "bands.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def picture(r):
    """One or two bands: for each what it is, and its samples."""
    width = r.choice([1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 200, 1024, 1500])
    planes = r.choice([1, 2, 3, 3, 4])
    top = r.choice([0, 1, 15, 100, 255, 255, 255, 256, 1023, 4095, 65535, 65535, 524288])
    rows = min(r.choice([0, 1, 2, 3, 5, 8, 9, 40, 70, 300]), 20000 // width // planes + 1)
    low = [r.randint(-262144, 262144 - top) if top > 65535 or r.random() < 0.2 else 0 for _ in range(planes)]
    size = r.choice([0, 1, 3, 10, 100]) * (top / 255)
    kind = r.randrange(5)
    slope = [(r.gauss(0, 1) * top / 60, r.gauss(0, 1) * top / 60, r.random() * top) for _ in range(planes)]
    lines, before = [], None
    for y in range(rows):
        line = []
        for c in range(planes):
            now = []
            for x in range(width):
                if kind == 0:
                    v = r.randint(0, top)
                elif kind == 1:  # noise that begins where the pixels nearby are
                    a = now[-1] if x else before[c][0] if before else top // 2
                    b = before[c][x] if before else a
                    v = (a + b) / 2 + r.gauss(0, 1) * size
                elif kind == 2:  # a plane in space
                    v = slope[c][0] * x + slope[c][1] * y + slope[c][2] + r.gauss(0, 1) * size / 10
                elif kind == 3:  # areas of one color
                    v = now[-1] if x and r.random() < 0.95 else before[c][x] if before and r.random() < 0.9 else r.randint(0, top)
                else:  # planes alike
                    v = line[0][x] + r.gauss(0, 1) * size / 5 if c else (now[-1] if x else top / 2) + r.gauss(0, 1) * size
                now.append(min(max(int(v), 0), top))
            line.append(now)
        lines.append(line)
        before = line
    cut = r.randint(0, rows) if r.random() < 0.4 else rows
    every = r.choice([rows * width, rows * width, 1 << 22])
    out = []
    for first, last in [(0, cut), (cut, rows)] if cut < rows else [(0, rows)]:
        head = struct.pack("<6I", 0, width, planes, last - first, every, last < rows) + b"".join(struct.pack("<2I", low[c] + 262144, top) for c in range(planes))
        out.append(head + b"".join(struct.pack(f"<{width}i", *(v + low[c] for v in lines[y][c])) for c in range(planes) for y in range(first, last)))
    return out


def head(case):
    size, width, planes, rows, _, _ = struct.unpack_from("<6I", case)
    return size, 24 + 8 * planes, 4 * width * planes * rows


def hurt(r, case):
    size, start, _ = head(case)
    d = bytearray(case[start:])
    way = r.randrange(4)
    if way == 0 and d:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 1:
        del d[r.randrange(len(d) + 1) :]
    if way == 2:
        d = bytearray(r.randbytes(len(d)))
    if way == 3:
        at = r.randrange(len(d) + 1)
        d[at : at + r.choice([1, 4, 100])] = r.randbytes(r.choice([0, 1, 4, 100]))
    return struct.pack("<I", len(d)) + case[4:start] + bytes(d)


def split(d):
    i = 0
    while i < len(d):
        size, start, _ = head(d[i : i + 24])
        yield d[i : i + start + size]
        i += start + size


def run(command, folder):
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    return (folder / "out").read_bytes()


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/planes_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "bands")
    if not c.exists():
        build(c)
    good = refused = samples = 0
    for seed in range(first, last + 1):
        r = random.Random(seed)
        made = [b for _ in range(count) for b in picture(r)]
        (folder / "made").write_bytes(b"".join(made))
        subprocess.run([c, "e", folder / "made", folder / "cases"], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        cases = list(split((folder / "cases").read_bytes()))
        assert len(cases) == len(made)
        whole = [r.random() < 0.6 for _ in cases]
        cases = [case if whole[k] else hurt(r, case) for k, case in enumerate(cases)]
        (folder / "cases").write_bytes(b"".join(cases))
        a, b, i, sound = run(c, folder), run(RATTLE, folder), 0, True
        for k, case in enumerate(cases):
            _, start, more = head(case)
            n = 1 + more if a[i] else 1
            if a[i : i + n] != b[i : i + n]:
                (folder / "different").write_bytes(b"".join(cases[max(k - 1, 0) : k + 1]))
                at = next(q for q in range(n) if a[i + q : i + q + 1] != b[i + q : i + q + 1])
                raise SystemExit(f"seed {seed}, band {k}, {struct.unpack_from('<6I', case)}, {'whole' if whole[k] else 'damaged'}: C says {a[i]}, Rattle {b[i]}, and they differ from sample "
                                 f"{(at - 1) // 4} on; see {folder}/different")
            sound = whole[k] and (sound or k == 0 or not struct.unpack_from("<6I", cases[k - 1])[5])
            if sound:
                assert a[i] and a[i + 1 : i + n] == made[k][start:], "C gives other samples"
            good, refused, samples, i = good + a[i], refused + (not a[i]), samples + n // 4, i + n
        assert i == len(a) == len(b)
    shutil.rmtree(folder)
    print(f"C and Rattle agree on {good + refused} bands: {refused} refused, {good} the same {samples} samples")


main()
