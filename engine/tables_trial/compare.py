"""compare.py FROM TO COUNT: tests engine/tables with COUNT made-up tables for each seed from FROM to TO. Stops at the first difference.

num_encode() of prototype/fast/fast.c packs about half of them, and the others are frames whose parts are made up here. Some of both are damaged. Then
num_decode() and engine/tables restore them: they have to give the same bytes and to stop at the same place, or both nothing. Some may take only so
much memory for their lists of values. TMPDIR says where the files
go. C and RATTLE may name programs that are there already."""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from frames import frame, width

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")  # or another version of the C code
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/tables_trial/tables_trial")
CHANGES = [
    ("    rest_encode(edge, g.o + (n - tail), out);\n", "    put_u64(out, 0); put(out, edge, (size_t)(g.o + (n - tail)));\n"),
    ("    decompress_body(r, edge, g.o + (n - tail), IN_EDGE);\n", "    must(!get_u64(r)); memcpy(edge, get_bytes(r, g.o + (n - tail)), (size_t)(g.o + (n - tail)));\n"),
    ("    if (!form) { lapped_decode(r, out, n); return; }\n", "    must(form);\n"),
    ("    if (g.w == 2 && g.c == 1 && !g.dec && !g_trial && lapped_encode(in, n, g, out)) return;\n", ""),
]


def build(to):
    src = to.parent / "tables_src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for f in [*FAST.glob("*.h"), *FAST.glob("*.c"), Path(__file__).parent / "tables.c"]:
        shutil.copy(f, src)
    text = (src / "fast.c").read_text()
    start, end = text.index("static void num_encode("), text.rindex("static int lapped_encode(")
    part = text[start:end]
    for old, new in CHANGES:
        assert part.count(old) == 1, ("fast.c has changed, so compare.py has to", old)
        part = part.replace(old, new)
    (src / "fast.c").write_text(text[:start] + part + text[end:])
    sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{sais}/include", "-Wno-unknown-pragmas", "-w",
                    src / "tables.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def walks(r, columns, rows, most):
    """Columns that wander, and some that others give."""
    steps = [min(most, r.choice([0, 1, 5, 100, 5000, 1 << 20, 1 << 40])) for _ in range(columns)]
    x = []
    for c in range(columns):
        way = r.random()
        if c and way < 0.3:  # a polynomial of one or two others
            a, b = r.choice(x), r.choice(x)
            p, q, k = r.uniform(-2, 2), r.uniform(-2, 2), r.uniform(-1e-3, 1e-3)
            x.append([max(-most, min(most - 1, round(p * v + q * w + k * v * w))) for v, w in zip(a, b)])
        elif way < 0.5:  # few of the values that there could be
            some = sorted(r.randrange(-most, most) // r.choice([1, 1 << 20]) for _ in range(r.choice([3, 40, 200, 900])))
            at, l = 0, []
            for _ in range(rows):
                at = max(0, min(len(some) - 1, at + r.randint(-2, 2)))
                l.append(some[at])
            x.append(l)
        else:
            v, l = r.randrange(-most, most), []
            for _ in range(rows):
                v = v + r.randint(-steps[c], steps[c]) if r.random() > 0.0005 else r.randrange(-most, most)
                v = (v + most) % (2 * most) - most
                l.append(v)
            x.append(l)
    return x


def table(r):
    """A table for num_encode(), with its parts of NumCfg."""
    columns, dec = r.choice([1, 2, 3, 3, 4, 5, 8, 20, 64]), r.choice([0, 0, 1, 2, 3, 7])
    w = r.choice([4, 8]) if dec else r.choice([1, 2, 2, 3, 4, 4])
    rows = r.choice([0, 1, 7, 300, 600, 2000, 5000]) // (1 + columns // 8)
    order = r.choice([0, 1, 8, 16, 32, 48])
    x = walks(r, columns, rows, 10 ** r.choice([2, 5, 9]) if dec else 1 << (8 * w - 1))
    if not dec and r.random() < 0.4:  # words whose lowest bits are the same but in a few
        odd = r.choice([0, 0.001, 0.005, 0.01])
        for l in x:
            z = r.choice([8 * w - 8, r.randrange(8 * w)])
            is_, short = r.choice([0, r.randrange(1 << z)]), r.random() < 0.5
            l[:] = [v if r.random() < odd else ((v if short else v >> z) << z | is_) for v in l]
    out = b""
    for t in range(rows):
        for l in x:
            if dec:
                v = l[t] / 10 ** (dec - 1)
                if r.random() < 0.003:
                    v = r.choice([float("nan"), float("inf"), -0.0, 1 / 3, 1e300 if w == 8 else 1e30, -5e-324])
                out += struct.pack("<d" if w == 8 else "<f", v)
            else:
                out += (l[t] % (1 << (8 * w))).to_bytes(w, "little")
    head, tail = r.choice([0, 0, 1, 7, 100]), r.randrange(w * columns)
    out = r.randbytes(head) + out + r.randbytes(tail)
    return struct.pack("<7I", len(out), w, columns, order, r.choice([1, 1, 2, 3, 16, 64]), head, dec) + out


def made(r):
    """A case whose parts are made up."""
    columns, (dec, w) = r.choice([1, 2, 3, 3, 4, 5, 8, 33, 64]), width(r)
    rows = r.choice([0, 1, 2, 9, 60, 60, 300, 4096, 4097]) // (1 + columns // 6)
    head = r.choice([0, 0, 1, 50])
    n = head + rows * w * columns + r.randrange(w * columns)
    out = frame(r, n, head, w, columns, dec, lambda m: b"\0" + r.randbytes(m))
    return struct.pack("<2I", n, len(out)) + out


def hurt(r, case):
    n, _ = struct.unpack_from("<2I", case)
    d = bytearray(case[8:])
    way = r.randrange(6)
    if way == 0:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 1:
        del d[r.randrange(len(d) + 1) :]
    if way == 2:
        at = r.randrange(len(d) + 1)
        d[at : at + r.choice([1, 4, 100, 1 << 20])] = r.randbytes(r.choice([0, 1, 4, 100, 3000]))
    if way == 3:
        n = max(0, n + r.choice([-9, -1, 1, 8, 1000]))
    if way == 4:  # near the front, where the numbers stand
        d[r.randrange(min(len(d), 40))] = r.choice([0, 1, 2, 3, 4, 7, 8, 16, 32, 48, 49, 64, 65, 127, 128, 255])
    if way == 5:
        d[r.randrange(min(len(d), 400))] = r.randrange(256)
    return struct.pack("<2I", n, len(d)) + bytes(d)


def split(d):
    i = 0
    while i < len(d):
        n = struct.unpack_from("<I", d, i + 4)[0]
        yield d[i : i + 8 + n]
        i += 8 + n


def limited(r, case):
    """The case with how many bytes its lists of values may take: mostly enough."""
    room = (1 << 63) - 1 if r.random() < 0.6 else r.choice([0, 7, 8, 9, r.randrange(300), 8 * r.randrange(300), 8 * r.randrange(3000) + r.randint(-1, 1) % 8, r.randrange(1 << 18)])
    return case[:8] + struct.pack("<Q", room) + case[8:]


def run(command, folder):
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:], str(folder))
    return (folder / "out").read_bytes()


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/tables_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "tables")
    if not c.exists():
        build(c)
    good = refused = size = 0
    for seed in range(first, last + 1):
        r = random.Random(seed)
        tables = [table(r) for _ in range(count // 2)]
        (folder / "made").write_bytes(b"".join(tables))
        subprocess.run([c, "e", folder / "made", folder / "cases"], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        cases = list(split((folder / "cases").read_bytes()))
        assert len(cases) == len(tables)
        cases += [made(r) for _ in range(count - len(cases))]
        whole = {k for k in range(count) if r.random() < 0.5}
        cases = [case if k in whole else hurt(r, case) for k, case in enumerate(cases)]
        cases = [limited(r, case) for case in cases]
        whole &= {k for k, case in enumerate(cases) if case[8:16] == struct.pack("<Q", (1 << 63) - 1)}
        (folder / "cases").write_bytes(b"".join(cases))
        a, b, i = run(c, folder), run(RATTLE, folder), 0
        for k, case in enumerate(cases):
            n = 5 + struct.unpack_from("<I", case)[0] if a[i] else 1
            if a[i : i + n] != b[i : i + n]:
                at = next(q for q in range(n) if a[i + q : i + q + 1] != b[i + q : i + q + 1])
                (folder / "different").write_bytes(case)
                raise SystemExit(f"seed {seed}, case {k}, {'whole' if k in whole else 'damaged'}: C says {a[i]}, Rattle {b[i]}, and they differ from byte {at - 5} on; see {folder}/different")
            if k in whole and k < len(tables):
                assert a[i] and a[i + 5 : i + n] == tables[k][28:], (seed, k, "C doesn't restore what it wrote")
            good, refused, size, i = good + a[i], refused + (not a[i]), size + n, i + n
        assert i == len(a) == len(b)
    shutil.rmtree(folder)
    print(f"C and Rattle agree on {good + refused} tables of {size} bytes: {refused} refused, {good} the same bytes")


if __name__ == "__main__":
    main()
