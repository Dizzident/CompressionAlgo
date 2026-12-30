"""compare.py FROM TO COUNT: tests engine/samples with COUNT made-up tables of numbers for each seed from FROM to TO. Stops at the first difference.

num_run() of prototype/fast/fast.c codes each, and then it and engine/samples decode it, whole or damaged: they have to give the same numbers,
or both nothing. The numbers of each that isn't refused are then written again, behind the same weights: that has to be what C wrote, where nothing is damaged, and has to give
the same numbers in any case. TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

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
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/samples_trial/samples_trial")


def build(to):
    sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}", f"-I{sais}/include", "-Wno-unknown-pragmas", "-w",
                    Path(__file__).parent / "segments.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def table(r):
    columns = r.choice([1, 1, 1, 2, 3, 4, 8, 17, 64])
    order = r.choice([0, 1, 2, 8, 16, 32, 48])
    bits = r.choice([8, 16, 16, 32, 52, 24, 24, r.randint(8, 32), r.randint(17, 32)])
    rows = r.choice([0, 1, 2, 5, 40, 300, 3000, 4095, 4096, 4097, 9000])
    if columns > 4:
        rows = min(rows, 300 if r.random() < 0.9 else 4100)
    steps = [r.choice([0, 1, 5, 100, 5000, 1 << 20, 1 << 40, 1 << 62]) for _ in range(columns)]
    lean = [r.random() < 0.3 for _ in range(columns)]
    now, out, way = [0] * columns, [], [0] * columns
    for t in range(rows):
        for c in range(columns):
            s = steps[c]
            way[c] = way[c] * 9 // 10 + r.randint(-s, s) if s else 0
            now[c] = now[c - 1] + r.randint(-3, 3) if lean[c] and c else now[c] + way[c]
            if r.random() < 0.001:
                now[c] = r.randrange(1 << 64)
        out += [((v + (1 << 63)) % (1 << 64)) - (1 << 63) for v in now]
    return struct.pack("<4I", columns, order, bits, rows) + struct.pack(f"<{len(out)}q", *out)


def hurt(r, case):
    n, *q = struct.unpack_from("<5I", case)
    d = bytearray(case[20:])
    way = r.randrange(7)
    if way == 0 and d:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 1:
        del d[r.randrange(len(d) + 1) :]
    if way == 2:
        at = r.randrange(len(d) + 1)
        d[at : at + r.choice([1, 4, 100, 1 << 20])] = r.randbytes(r.choice([0, 1, 4, 100, 3000]))
    if way == 3:  # more rows than there are
        q[3] += r.choice([1, 10, 300])
    if way == 4:  # other weights
        for k in range(min(len(d), (2 * q[1] + 1) * q[0])):
            if r.random() < 0.1:
                d[k] = r.randrange(256)
    if way == 5:
        q[2] = r.choice([8, 16, 17, 24, 32, 52])
    if way == 6:  # how many bits the filters leave out
        for k in range(min(len(d), q[0])):
            if r.random() < 0.3:
                d[k] = r.choice([0, 8, 30, 31, r.randrange(34)])
    return struct.pack("<5I", len(d), *q) + bytes(d)


def split(d):
    i = 0
    while i < len(d):
        n = struct.unpack_from("<I", d, i)[0]
        yield d[i : i + 20 + n]
        i += 20 + n


def run(command, folder, *more):
    options = {"ASAN_OPTIONS": "detect_leaks=0"}
    p = subprocess.run([command, folder / "cases", folder / "out", *more], capture_output=True, text=True, env={**os.environ, **options})
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    return (folder / "out").read_bytes()


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/samples_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "segments")
    if not c.exists():
        build(c)
    good = refused = same = 0
    took = [0, 0]
    for seed in range(first, last + 1):
        r = random.Random(seed)
        tables = [table(r) for _ in range(count)]
        (folder / "tables").write_bytes(b"".join(tables))
        subprocess.run([c, "e", folder / "tables", folder / "cases"], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        cases = list(split((folder / "cases").read_bytes()))
        whole = [k for k in range(count) if r.random() < 0.4]
        cases = [case if k in whole else hurt(r, case) for k, case in enumerate(cases)]
        (folder / "cases").write_bytes(b"".join(cases))
        a, b, i = run(c, folder), run(RATTLE, folder, folder / "again"), 0
        again, at = (folder / "again").read_bytes(), 0
        for k, case in enumerate(cases):
            _, columns, order, bits, rows = struct.unpack_from("<5I", case)
            n = 1 + 8 * columns * rows if a[i] else 1
            if a[i : i + n] != b[i : i + n]:
                at = next(q for q in range(n) if a[i + q : i + q + 1] != b[i + q : i + q + 1])
                (folder / "different").write_bytes(case)
                raise SystemExit(f"seed {seed}, table {k}: {columns} columns, order {order}, {bits} bits, {rows} rows, {'whole' if k in whole else 'damaged'}: C says {a[i]}, Rattle {b[i]}, "
                                 f"and they differ from row {(at - 1) // 8 // columns}, column {(at - 1) // 8 % columns} on; see {folder}/different")
            if k in whole:
                assert a[i], "C refuses what it wrote"
                m = (1 << bits) - 1
                assert all((x ^ y) & m == 0 for x, y in zip(struct.unpack(f"<{columns * rows}Q", a[i + 1 : i + n]), struct.unpack(f"<{columns * rows}Q", tables[k][16:]))), "C gives other numbers"
            if a[i]:
                size = struct.unpack_from("<I", again, at)[0]
                if k in whole and again[at + 4 : at + 4 + size] != case[20:]:
                    raise SystemExit(f"seed {seed}, table {k}: {columns} columns, order {order}, {bits} bits, {rows} rows: C writes {len(case) - 20} bytes, Rattle others, {size}")
                at, same = at + 4 + size, same + (k in whole)
                size = struct.unpack_from("<I", again, at)[0]
                if k in whole:
                    took = [took[0] + len(case) - 20, took[1] + size]
                    if os.environ.get("SIZES"):
                        head = (rows + 4095) // 4096 * columns * (1 + 2 * order) + (columns if 16 < bits <= 32 else 0)
                        print(f"{columns} columns, order {order}, {bits} bits, {rows} rows: C {len(case) - 20}, own weights {size}, {'the same weights' if again[at + 4 : at + 4 + head] == case[20 : 20 + head] else ''}")
                at += 4 + size
            good, refused, i = good + a[i], refused + (not a[i]), i + n
        assert i == len(a) == len(b)
    shutil.rmtree(folder)
    print(f"C and Rattle agree on {good + refused} tables: {refused} refused, {good} the same numbers; {same} of them were written again as C did. With C's weights these take {took[0]} bytes, with those of `fitted` {took[1]}")


main()
