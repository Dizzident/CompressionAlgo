"""packed.py COUNT FILE...: tests that engine/inside restores what the packers of prototype/fast/fast.c write, for the paths that are ported so far.

It takes COUNT pieces of each file, and as many made-up texts of kinds that these paths are for. C packs each. Where a path that isn't ported holds a
part, that part stands there as it is instead (see packed.c). Then `unpack` of engine/inside has to give the piece again.

C may name a program that an earlier run left in TMPDIR, and RATTLE the driver src/main.rt."""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "engine" / "pieces"))
from pieces import build, once  # noqa: E402

RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/inside_trial/inside_trial")
NAMES = {
    0: "STORE", 1: "BYTES", 2: "NUM", 3: "GRID", 4: "BWT", 5: "TEXT", 6: "CM", 8: "REL", 9: "DIFF", 11: "WORDS", 12: "FEW", 13: "WRAP", 14: "BITS", 15: "UNIT", 16: "TURN", 18: "RANKS",
    19: "JUMPS", 20: "LINKS", 21: "DECIMALS", 27: "NUM with sound from a codec",
}


def changed(text):
    """fast.c, but what is called for each packed part is packed.c's."""
    head = "static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {\n    const int64_t held"
    text = once(text, head, head.replace("decompress_body", "taken_body"))
    text = once(text, "    lap_init();\n    deeper();", "    lap_init(); g_count[27] += !g_whole;\n    deeper();")
    return once(text, "static void num_encode(", "static int64_t g_count[28];\nstatic int g_whole;\nstatic void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth);\nstatic void num_encode(")


def walk(r, n, step):
    v = r.randrange(-1000, 1000)
    for _ in range(n):
        v += r.randrange(-step, step + 1)
        yield v


def made(r):
    """A text of a kind that one of the ported paths is for."""
    kind, n = r.randrange(12), r.choice([5000, 20000, 60000])
    front = r.randbytes(r.choice([0, 0, 1, 3, 8]))
    if kind == 0:  # floats that are whole numbers of a unit, alone or in records
        f, u = r.choice("fd"), r.choice([0.1, 0.01, 1 / 3, 1 / 1024, 2.5e-7, 12.5])
        w = 4 if f == "f" else 8
        if r.random() < 0.5:
            return front[: w - 1] + b"".join(struct.pack("<" + f, v * u) for v in walk(r, n // w, 50))
        return b"".join(struct.pack("<I" + f + f, i * 3, a * u, b * u) for i, (a, b) in enumerate(zip(walk(r, n // 12, 50), walk(r, n // 12, 3))))
    if kind == 1:  # few of the numbers that there could be, rounded twice
        some = sorted({int(v * 73.7) & 0xFFFF for v in walk(r, 2000, 9)})
        out = []
        for v in walk(r, n // 2, 4):
            out.append(some[abs(v) % len(some)])
        return front + struct.pack(r.choice("<>") + f"{len(out)}H", *out)
    if kind == 2:  # numbers with the high byte first, or that begin between two words
        w = r.choice("hiq")
        return front + b"".join(struct.pack(">" + w, v % 30000) for v in walk(r, n // struct.calcsize(w), 300))
    if kind == 3:
        return bytes(r.choices(b"ACGT"[: r.randrange(3, 5)], k=n * 3))
    if kind == 4:  # words
        words = [bytes(r.choices(b"etaoinshrdlu", k=r.randrange(1, 9))) for _ in range(300)]
        return b"".join(words[int(300 * r.random() ** 3)] + r.choice([b" ", b" ", b" ", b", ", b".\n"]) for _ in range(n // 6))
    if kind == 5:  # nothing but noise, and parts of it again
        out = r.randbytes(n // 2)
        while len(out) < n:
            at = r.randrange(len(out))
            out += r.randbytes(r.randrange(200)) + out[at : at + r.randrange(20, 3000)]
        return out
    if kind == 6:  # machine code whose calls say how far away one of some functions is, in words of 4 bytes
        words, calls, big = [r.randrange(1 << 32) for _ in range(300)], sorted(r.randrange(n) for _ in range(40)), r.choice("<>")
        code = [0x94000000 | (calls[int(40 * r.random() ** 2)] - i) & 0x3FFFFFF if r.random() < 0.15 else words[int(300 * r.random() ** 3)] for i in range(n)]
        return front[:4] + struct.pack(f"{big}{n}I", *code)
    if kind == 7:  # lines of numbers as text, each much like the one above it
        places, gap, columns = r.choice([0, 0, 1, 2, 4]), r.choice([" ", "  ", "\t", ","]), [walk(r, n // 20, 10 ** r.randrange(1, 4)) for _ in range(r.randrange(1, 6))]
        return "".join(gap.join(f"{(v + 5000) / 10**places:.{places}f}" for v in row) + "\n" for row in zip(*columns)).encode()
    if kind == 8:  # floats of 32 bits as a program prints them that takes them for 64
        up, style = r.choice([1, 100, 0.01]), r.choice([".17g", ".9g", ".8f", "r"])
        numbers = (struct.unpack("f", struct.pack("f", v / 1000 * up))[0] for v in walk(r, n // 12, 400))
        return "".join((repr(x) if style == "r" else format(x, style)) + r.choice(" ,\n") for x in numbers).encode()
    if kind == 11:  # prose that somebody wrapped to a width, and now and then somebody else to another one
        words = ["".join(r.choices("etaoinshrdlu\u00e9\u00fc", k=r.randrange(1, 11))) for _ in range(300)]
        out = b""
        while len(out) < 4 * n:
            end, width, line, by_bytes = r.choice(["\n", "\n", " \n", "\r\n", " \r\n"]), r.randrange(40, 120), "", r.random() < 0.5
            for _ in range(r.choice([100, 3000, 20000])):
                w = words[int(300 * r.random() ** 3)]
                if len((line + " " + w).encode() if by_bytes else line + " " + w) > width or r.random() < 0.002:
                    out, line = out + (line + end).encode(), w
                else:
                    line = line + " " + w if line else w
            out += (line + end + end).encode()
        return out[: 4 * n]
    if kind == 10:  # records with columns of noise
        row = r.choice([12, 21, 28, 48, 128])
        noisy, up = [r.random() < 0.4 for _ in range(row)], [r.choice([0, 0, 1, 3]) for _ in range(row)]
        above, out = bytearray(r.randbytes(row)), b""
        while len(out) < 4 * n:
            above = bytearray(r.randrange(256) if noisy[k] else (above[k] + up[k] + (r.random() < 0.05)) % 256 for k in range(row))
            out += above
        return out
    row, line, out = r.choice([20, 33, 100, 216]), 0, b""  # black shapes on white
    while len(out) < n:
        for _ in range(r.choice([0, 0, 0, 1])):
            a, b = sorted(r.randrange(8 * row + 1) for _ in range(2))
            line ^= (1 << b) - (1 << a)
        out += line.to_bytes(row, "big")
    return out[:n]


def main():
    count, files = int(sys.argv[1]), sys.argv[2:]
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/inside_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "packed")
    if not c.exists():
        build(Path(__file__).parent / "packed.c", c, changed, ["-O2"])
    all_paths, total = {}, 0
    for name in ["made up"] + files:
        r = random.Random(name)
        whole = Path(name).read_bytes() if name in files else b""
        texts = []
        for _ in range(count):
            size = min(r.choice([5000, 40000, 100000, 400000]), len(whole))
            at = r.randrange(len(whole) - size + 1)
            texts.append(whole[at : at + size] if whole else made(r))
        (folder / "texts").write_bytes(b"".join(struct.pack("<I", len(t)) + t for t in texts))
        said = subprocess.run([c, folder / "texts", folder / "blocks"], check=True, capture_output=True, text=True).stdout
        subprocess.run([RATTLE, folder / "blocks", folder / "out"], check=True)
        out, i = (folder / "out").read_bytes(), 0
        for k, t in enumerate(texts):
            code, n = struct.unpack_from("<iI", out, i)
            if code or out[i + 8 : i + 8 + n] != t:
                raise SystemExit(f"{name}, text {k}: Rattle says {code}, {n} bytes; see {folder}")
            i += 8 + n
        total += len(texts)
        for part in said.split():
            p, times = map(int, part.split(":"))
            all_paths[p] = all_paths.get(p, 0) + times
    shutil.rmtree(folder)
    print(f"{total} texts came back. C chose " + ", ".join(f"{NAMES[p]} {all_paths[p]} times" for p in NAMES if p in all_paths) + f", and other paths {sum(v for p, v in all_paths.items() if p not in NAMES)} times")


main()
