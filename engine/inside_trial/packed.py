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
FAST = ROOT / "prototype" / "fast"
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/inside_trial/inside_trial")
NAMES = {0: "STORE", 2: "NUM", 3: "GRID", 12: "FEW", 14: "BITS", 15: "UNIT", 16: "TURN", 18: "RANKS"}


def build(to):
    src = to.parent / "packed_src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for f in [*FAST.glob("*.h"), *FAST.glob("*.c"), Path(__file__).parent / "packed.c"]:
        shutil.copy(f, src)
    text = (src / "fast.c").read_text()
    head = "static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {\n    const int64_t held"
    assert text.count(head) == 1, "fast.c has changed, so packed.py has to"
    text = text.replace(head, head.replace("decompress_body", "taken_body"))
    # The bytes around a table or a picture stand there as they are, and lapped blocks aren't ported yet.
    for times, old, new in [
        (3, "    rest_encode(edge, g.o + (n - tail), out);\n", "    put_u64(out, 0); put(out, edge, (size_t)(g.o + (n - tail)));\n"),
        (2, "    decompress_body(r, edge, g.o + (n - tail), IN_EDGE);\n", "    decompress_body(r, edge, g.o + (n - tail), 4);\n"),
    ]:
        assert text.count(old) == times, f"fast.c has changed, so packed.py has to: {old}"
        text = text.replace(old, new)
    start, end = text.index("static void num_encode("), text.rindex("static int lapped_encode(")
    part = text[start:end]
    for old, new in [
        ("    if (g.w == 2 && g.c == 1 && !g.dec && !g_trial && lapped_encode(in, n, g, out)) return;\n", ""),
    ]:
        assert part.count(old) == 1, f"fast.c has changed, so packed.py has to: {old}"
        part = part.replace(old, new)
    (src / "fast.c").write_text(text[:start] + "static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth);\n" + part + text[end:])
    sais = FAST / "lib/libsais"
    subprocess.run(["nice", "cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{sais}/include", "-Wno-unknown-pragmas", "-w",
                    src / "packed.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def walk(r, n, step):
    v = r.randrange(-1000, 1000)
    for _ in range(n):
        v += r.randrange(-step, step + 1)
        yield v


def made(r):
    """A text of a kind that one of the ported paths is for."""
    kind, n = r.randrange(5), r.choice([5000, 20000, 60000])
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
        build(c)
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
