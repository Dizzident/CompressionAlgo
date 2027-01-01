"""compare.py FROM TO COUNT: tests engine/colors with COUNT made-up pictures for each seed from FROM to TO. Stops at the first difference.

ak_code() of prototype/fast/asked.h and engine/colors write each picture, and have to write the same. Then both restore the stream, whole or damaged: they have to give the same
pixels, or both none. TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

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
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/colors_trial/colors_trial")


def build(to):
    sane = os.environ.get("CFLAGS", "-O1 -fsanitize=address,undefined").split()
    subprocess.run(["nice", "cc", *sane, "-march=native", "-ffp-contract=off", f"-I{FAST}", "-w", Path(__file__).parent / "colors.c", "-o", to, "-lm"], check=True)


def picture(r):
    """How long a row is, how many bits a color has, and the pixels: areas, frames, letters that come again, lines, patterns and noise."""
    deep = r.randrange(1, 9)
    top = (1 << deep) - 1
    row = r.choice([80, 81, 90, 95, 96, 97, 100, 128, 200, 320, 500, 1000])
    if r.random() < 0.04:
        row = r.choice([5000, 65535, 65536])
    n = r.choice([0, 1, 15, 16, 17, row - 1, row, 3 * row, 2000, 5000, 20000, 60000]) + r.randrange(3)
    if r.random() < 0.03:
        n = r.randrange(200000, 900000)
    high = n // row + 1
    d = bytearray([r.choice([0, 0, top, r.randrange(top + 1)])]) * (high * row)
    some = [r.randrange(top + 1) for _ in range(r.choice([1, 2, 3, 6, 40]))]
    letters = [[bytes(r.choice(some[:3]) for _ in range(9)) for _ in range(11)] for _ in range(r.choice([1, 5, 30]))]
    for _ in range(r.choice([0, 1, 5, 20, 60, 400])):
        way, x, y, c = r.randrange(7), r.randrange(row), r.randrange(high), r.choice(some)
        w, h = r.randrange(1, r.choice([4, 40, row])), r.randrange(1, r.choice([3, 20, high + 1]))
        for k in range(h):
            at, end = (y + k) * row + x, (y + k + 1) * row
            if at >= len(d):
                break
            m = min(w, end - at)
            if way < 2:
                d[at : at + m] = bytes([c]) * m
            elif way == 2:
                d[at] = d[at + m - 1] = c
            elif way == 3:
                for p in range(x, row - 9, 10):
                    if k < 11:
                        d[(y + k) * row + p : (y + k) * row + p + 9] = r.choice(letters)[k] if r.random() < 0.02 else letters[(p // 10 * 7 + y) % len(letters)][k]
            elif way == 4:
                d[at : at + m] = bytes((c, some[0])[(p + k) % 2] for p in range(m))
            elif way == 5:
                d[at : at + m] = bytes(r.randrange(top + 1) for _ in range(m))
            else:
                d[at : at + m] = bytes(min(top, (p + k) >> 2 & top) for p in range(m))
    return row, deep, bytes(d[:n])


def hurt(r, d, n):
    d, way = bytearray(d), r.randrange(5)
    if way == 0 and d:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 1:
        del d[r.randrange(len(d) + 1) :]
    if way == 2:
        d = bytearray(r.randbytes(len(d)))
    if way == 3:
        at = r.randrange(len(d) + 1)
        d[at : at + r.choice([1, 4, 100])] = r.randbytes(r.choice([0, 1, 4, 100]))
    if way == 4:
        n = max(0, n + r.choice([-1, 1, 17, 1000]))
    return bytes(d), n


def run(command, folder, cases):
    (folder / "cases").write_bytes(b"".join(struct.pack("<5I", *head, len(d)) + d for *head, d in cases))
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True)
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    out, i, answers = (folder / "out").read_bytes(), 0, []
    while i < len(out):
        size = struct.unpack_from("<I", out, i)[0]
        answers.append(out[i + 4 : i + 4 + size])
        i += 4 + size
    assert len(answers) == len(cases), command
    return answers


def both(c, folder, cases, seed, what):
    a, b = run(c, folder, cases), run(RATTLE, folder, cases)
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            (folder / "different").write_bytes(struct.pack("<5I", *cases[k][:4], len(cases[k][4])) + cases[k][4])
            at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
            raise SystemExit(f"seed {seed}, picture {k}, {what}, {cases[k][:4]}: {len(x)} and {len(y)} bytes part at {at}; see {folder}/different")
    return a


def main():
    first, last, count = map(int, sys.argv[1:])
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "colors")
    if not c.exists():
        build(c)
    pictures = pixels = size = damaged = refused = 0
    for seed in range(first, last + 1):
        r = random.Random(seed)
        made = [picture(r) for _ in range(count)]
        streams = both(c, folder, [(1, row, deep, len(d), d) for row, deep, d in made], seed, "written")
        whole = both(c, folder, [(0, row, deep, len(d), s[1:]) for (row, deep, d), s in zip(made, streams)], seed, "restored")
        for (_, _, d), x in zip(made, whole):
            assert x == b"\1" + d, "C gives other pixels"
        bad = [(0, row, deep, *reversed(hurt(r, s[1:], len(d)))) for (row, deep, d), s in zip(made, streams)]
        none = both(c, folder, bad, seed, "damaged")
        pictures, pixels, size = pictures + count, pixels + sum(len(d) for _, _, d in made), size + sum(len(s) - 1 for s in streams)
        damaged, refused = damaged + count, refused + sum(x == b"\0" for x in none)
    shutil.rmtree(folder)
    print(f"C and Rattle write the same for {pictures} pictures with {pixels} pixels, {size} bytes, and restore them; of {damaged} damaged streams they give the same, and refuse {refused}")


main()
