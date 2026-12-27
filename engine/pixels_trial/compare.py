"""compare.py FROM TO COUNT: tests engine/pixels with COUNT made-up planes for each seed from FROM to TO. Stops at the first difference.

px_code() of prototype/fast/pixel.h codes each, and then it and engine/pixels decode it, whole or damaged: they have to give the same samples.
TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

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
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/pixels_trial/pixels_trial")


def build(to):
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-ffp-contract=off", f"-I{FAST}", "-w", Path(__file__).parent / "pixels.c", "-o", to, "-lm"], check=True)


def plane(r):
    """The largest value, how many samples the tables are made for, and the samples: what is known of each, and its value."""
    hi = r.choice([0, 1, 14, 15, 16, 100, 254, 255, 256, 257, 1000, 4095, 4096, 40000, 65535, 65536, 65537, 100000, 524288])
    count = r.choice([0, 1, 3, 100, 1000, 3000])
    wild = r.random() < 0.15
    spread = r.choice([0, 1, 3, 20, 300, 20000])
    jump = r.choice([0, 0.001, 0.05, 0.5])
    grid = r.choice([1, 1, 2, 16, 256])
    now, samples = r.randint(0, hi), []
    for _ in range(count):
        v = r.randint(0, hi) if r.random() < jump else min(max(now + round(r.gauss(0, 1) * spread), 0), hi)
        v = v // grid * grid
        around = [now + r.gauss(0, 1) * spread * k for k in (0.3, 0.3, 1, 2)] if not wild else [r.uniform(-hi - 1, 2 * hi + 1) for _ in range(4)]
        near = [1 + abs(r.gauss(0, 1)) * spread * k * 4 for k in (0.3, 0.3, 1, 2)] if not wild else [1 + r.choice([0, r.random(), r.uniform(0, 8 * hi)]) for _ in range(4)]
        best = min(max(int(around[1] + 0.5), 0), hi) if around[1] > 0 else 0
        act = r.randrange(40) if wild else min(int(near[1]).bit_length() * 2, 39)
        samples.append(struct.pack("<8f3I", *around, *near, act, best, v))
        now = v
    return struct.pack("<4I", 0, hi, r.choice([count, count, 0, 1 << 20, (1 << 32) - 1]), count) + b"".join(samples)


def hurt(r, case):
    _, hi, every, count = struct.unpack_from("<4I", case)
    start = 16 + 40 * count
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
    return struct.pack("<4I", len(d), hi, every, count) + case[16:start] + bytes(d)


def split(d):
    i = 0
    while i < len(d):
        size, _, _, count = struct.unpack_from("<4I", d, i)
        n = 16 + 40 * count + size
        yield d[i : i + n]
        i += n


def run(command, folder):
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True)
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    return (folder / "out").read_bytes()


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/pixels_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "pixels")
    if not c.exists():
        build(c)
    planes = samples = damaged = size = 0
    for seed in range(first, last + 1):
        r = random.Random(seed)
        made = [plane(r) for _ in range(count)]
        (folder / "planes").write_bytes(b"".join(made))
        subprocess.run([c, "e", folder / "planes", folder / "cases"], check=True)
        cases = list(split((folder / "cases").read_bytes()))
        whole = [r.random() < 0.5 for _ in range(count)]
        cases = [case if whole[k] else hurt(r, case) for k, case in enumerate(cases)]
        (folder / "cases").write_bytes(b"".join(cases))
        a, b, i = run(c, folder), run(RATTLE, folder), 0
        for k, case in enumerate(cases):
            bytes_, hi, _, n = struct.unpack_from("<4I", case)
            x, y = a[i : i + 4 * n + 1], b[i : i + 4 * n + 1]
            if x != y:
                (folder / "different").write_bytes(case)
                at = next(q for q in range(4 * n + 1) if x[q : q + 1] != y[q : q + 1])
                raise SystemExit(f"seed {seed}, plane {k}: up to {hi}, {n} samples, {'whole' if whole[k] else 'damaged'}: they differ from sample {at // 4} on; see {folder}/different")
            if whole[k]:
                assert struct.unpack(f"<{n}I", x[:-1]) == tuple(struct.unpack_from("<I", made[k], 16 + 44 * q + 40)[0] for q in range(n)), "C gives other samples"
            i += 4 * n + 1
            planes, samples, damaged, size = planes + 1, samples + n, damaged + (not whole[k]), size + bytes_
        assert i == len(a) == len(b)
    shutil.rmtree(folder)
    print(f"C and Rattle agree on {planes} planes, {damaged} of them damaged, with {samples} samples in {size} bytes")


main()
