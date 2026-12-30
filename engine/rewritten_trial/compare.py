"""compare.py FROM TO COUNT: for each seed from FROM to TO, has `rewritten_trial` rewrite COUNT made-up files of the kinds that `rewritten` looks for, and restore them. Prints how many files of each
kind each path rewrote. RATTLE names the program; without it, it is built."""

import collections
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORDS = """the of and to in is that for it was with as his on be at by this had not are but from or have an they which one you were all her she there would their we him been has when who will no more
if out so up said what its about than into them can only other time new some could these two may first then do any like my now over such our man me even most made after also did many off before must
well back through years much where your way down should because long each just state those people too mister how little good world make very year still see work life men day get here old between both
government house country against system president nation development information""".split()


def prose(rnd):
    """English words, in lines of nearly the same length."""
    words, wide, out, line = rnd.sample(WORDS, rnd.randrange(60, len(WORDS))), rnd.randrange(50, 100), bytearray(), ""
    end = rnd.choice(["\n", "\n", "\r\n"])
    for _ in range(rnd.choice([3000, 15000, 40000])):
        word = words[min(int(rnd.expovariate(0.03)), len(words) - 1)]
        word = word.capitalize() if rnd.random() < 0.08 else word
        word += rnd.choice([",", "."]) if rnd.random() < 0.1 else ""
        if len(line) + len(word) + 1 > wide or rnd.random() < 0.004:
            out += (line + end + (end if rnd.random() < 0.05 else "")).encode()
            line = word
        else:
            line += " " * bool(line) + word
    return bytes(out)


def program(rnd):
    """Instructions, of which some call a function by how far away it is: in 32 bits behind a byte, or in the lower part of a word."""
    kinds = [rnd.randbytes(rnd.randrange(1, 7)) for _ in range(200)]
    count, whole, start = rnd.choice([3000, 12000, 50000]), rnd.random() < 0.6, rnd.choice([0, 400, 4096])
    functions, out = [rnd.randrange(count * 4) // 16 * 16 for _ in range(rnd.randrange(20, 500))], bytearray(rnd.randbytes(start))
    if rnd.random() < 0.5:
        kinds = [k.ljust(4, b"\0")[:4] for k in kinds]
    code, bits = rnd.choice([0xE8, 0xE9]), rnd.choice([24, 26])
    for _ in range(count):
        if rnd.random() < 0.15:
            to = functions[min(int(rnd.expovariate(0.05)), len(functions) - 1)]
            if whole:
                out += bytes([code]) + struct.pack("<i", to - (len(out) + 5))
            else:
                out += bytes(-len(out) % 4) + struct.pack("<I", 0x94 << 24 | (to - len(out)) // 4 % (1 << bits - 2))
        else:
            out += kinds[min(int(rnd.expovariate(0.03)), len(kinds) - 1)]
    return bytes(out)


def rising(rnd):
    """Numbers in a text that rise from one to the next."""
    form, step, v, out = rnd.choice(["%010d 00000 n \n", "%d 0 R\n", "id=%d;\n", "[%d, "]), rnd.choice([5, 300, 20000]), rnd.randrange(10**6), []
    for _ in range(rnd.choice([2000, 9000, 30000])):
        v += rnd.randrange(1, step)
        out.append(form % v)
    return "".join(out).encode()


def measured(rnd):
    """Records with floats that are whole numbers of a unit, and some that are none."""
    cols = []
    for _ in range(rnd.randint(1, 4)):
        kind = rnd.choice("ddffbi") if cols or rnd.random() < 0.3 else rnd.choice("df")
        unit = rnd.choice([math.pi / 180 / 3600, 0.0254, 0.3048 / 12, 1 / 7, rnd.random() * 10 ** rnd.randint(-6, 3), 0.01, 1 / 60])
        cols.append((kind, unit, rnd.random() < 0.4, rnd.randint(50, 10 ** rnd.randint(3, 6)), rnd.random() < 0.3, rnd.choice([0, 0, 0, 0.003])))
    out, walk = bytearray(rnd.randbytes(rnd.choice([0, 0, 8, 37]))), [0] * len(cols)
    for t in range(rnd.choice([600, 3000, 20000])):
        for j, (kind, unit, near, top, divides, odd) in enumerate(cols):
            walk[j] = walk[j] + rnd.randint(-20, 20) if near else rnd.randint(-top, top)
            v = walk[j] / (1 / unit) if divides else walk[j] * unit
            if rnd.random() < odd:
                v = rnd.choice([-0.0, 0.0, 1e300 if kind == "d" else 1e30, float("nan"), rnd.random()])
            out += bytes([rnd.randrange(7)]) if kind == "b" else struct.pack("<i", t * 3 + rnd.randrange(5)) if kind == "i" else struct.pack("<" + kind, v)
    return bytes(out + rnd.randbytes(rnd.choice([0, 0, 5])))


def rounded(rnd):
    """Numbers that were rounded twice, or only begin anywhere, with the high byte first or the low one."""
    form, cols, twice = rnd.choice("hHiIqfd"), rnd.choice([1, 1, 2, 3]), rnd.random() < 0.6
    walk, size, bend, order = [rnd.randint(-300, 300) for _ in range(cols)], rnd.choice([3, 8, 30]), rnd.choice([0, 0, 3]), rnd.choice("<<>")
    out = bytearray(rnd.randbytes(rnd.choice([0, 0, 1, 3, 8, 70, 1100])))
    for t in range(rnd.choice([3000, 12000, 60000]) // cols):
        for c in range(cols):
            walk[c] += rnd.randint(-size, size) + round(bend * math.sin(t / 30))
            v = walk[c]
            if twice:
                v = round(v * 50 / 9) if form in "hHiIq" else v / 18 if form == "d" else v * 0.37
            if form in "HI":
                v %= 1 << (16 if form == "H" else 32)
            out += struct.pack(order + form, max(-32768, min(32767, v)) if form == "h" else v)
    return bytes(out + rnd.randbytes(rnd.choice([0, 0, 1, 5, 900])))


def drawn(rnd):
    """A picture of few colors, whose names say nothing about which ones are alike, though those next to each other mostly are."""
    wide = rnd.choice([1, 3, 3, 3, 4, 4])
    W, H = (rnd.choice([1024, 1300]), 1030) if wide == 1 else (rnd.randrange(60, 500), rnd.randrange(60, 400))
    count, bend, noise = rnd.choice([9, 40, 200, 256 if wide == 1 else 600]), [rnd.uniform(0.002, 0.06) for _ in range(4)], rnd.choice([0, 0.02, 0.2])
    alpha = rnd.choice([None, 0, 255])
    if wide == 1:
        colors = [bytes([v]) for v in rnd.sample(range(256), count)]
    else:
        colors = [rnd.randbytes(3) + (b"" if wide == 3 else rnd.randbytes(1) if alpha is None else bytes([alpha])) for _ in range(count)]
    across, down = [math.sin(x * bend[0]) + math.sin(x * bend[1]) for x in range(W)], [math.sin(y * bend[2]) + math.sin(y * bend[3]) for y in range(H)]
    step, out = (count - 1) / 8, bytearray(rnd.randbytes(rnd.choice([0, 0, 1, 2, 54, 1100])))
    for a in down:
        out += b"".join([colors[int((4 + a + b) * step + (rnd.random() < noise and rnd.random()))] for b in across])
    return bytes(out + rnd.randbytes(rnd.choice([0, 0, 1, 5, 900])))


def turned(rnd):
    """Sound whose high bytes come first, in words of 2, 3 or 4 bytes, behind a head of any length and with an end that may be cut."""
    w, channels = rnd.choice([2, 3, 3, 4]), rnd.choice([1, 2, 2, 3, 6])
    top, noise = (1 << 8 * w - 1) - 1, rnd.choice([0, 1, 30, 1000])
    waves = [[(rnd.uniform(0.001, 0.2), rnd.random() * 6, rnd.random()) for _ in range(rnd.randrange(1, 5))] for _ in range(channels)]
    out = bytearray(rnd.randbytes(rnd.choice([0, 0, 1, 2, 44, rnd.randrange(100)])))
    loud = rnd.choice([0.9, 0.3, 0.02])
    for t in range(rnd.choice([4000, 30000, 60000]) // channels):
        for wave in waves:
            v = sum(a * math.sin(t * f + p) for f, p, a in wave) / sum(a for _, _, a in wave)
            out += max(-top, min(top, int(v * loud * top) + rnd.randint(-noise, noise))).to_bytes(w, "big", signed=True)
    return bytes(out[: len(out) - rnd.choice([0, 0, 1, 2])])


KINDS = {f.__name__: f for f in (prose, program, rising, measured, rounded, drawn, turned)}


def made(rnd):
    """The name of a kind, and a file of it."""
    name = rnd.choice(list(KINDS))
    return name, KINDS[name](rnd)


def main():
    first, last, count = map(int, sys.argv[1:4])
    program_ = os.environ.get("RATTLE")
    if not program_:
        subprocess.run(["bazel", "build", "--jobs=3", "//engine/rewritten_trial"], cwd=ROOT, check=True)
        program_ = str(ROOT / "bazel-bin/engine/rewritten_trial/rewritten_trial")
    paths, files = collections.Counter(), collections.Counter()
    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, last + 1):
            rnd, names = random.Random(seed), []
            for i in range(count):
                name, data = made(rnd)
                files[name] += 1
                names.append(f"{folder}/{i}.{name}")
                Path(names[-1]).write_bytes(data)
            out = subprocess.run([program_, *names], capture_output=True, text=True)
            if out.returncode:
                sys.exit(f"seed {seed}: {out.stderr or out.stdout[-300:]}")
            for name, path, form in re.findall(r"\.(\w+): way \d path (\d+)(?: form (\d+))?", out.stdout):
                paths[name, path + (f" with words of {int(form) >> 3} and order {int(form) >> 1 & 3}" if form else "")] += 1
    for name in KINDS:
        print(f"{name}: {files[name]} files,", ", ".join(f"{n} by path {p}" for (k, p), n in sorted(paths.items()) if k == name))


if __name__ == "__main__":
    main()
