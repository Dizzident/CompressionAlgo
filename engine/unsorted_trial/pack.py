"""pack.py FROM TO COUNT [FILE...]: packs COUNT made-up files for each seed from FROM to TO, and the given ones, all with blocks of bzip2 in them, with `fast c` of engine/fast. Some are within archives,
hold archives or blocks themselves, or are damaged or cut. Restores each with that program and with the one of prototype/fast, and what C packs with both. All have to give the file, and the packer
may not refuse a path. Only what C packs by a form that the port doesn't know yet may be refused here; these are counted and named. Says for how many the first block goes by path 28, and how large all are. RATTLE and C name the two programs, and FAST is the folder of another version of
the C code, see engine/pack_trial/compare.py. C has to know path 28."""

import bz2
import io
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "bzip_trial"))
from compare import text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")
C, RATTLE = os.environ.get("C"), os.environ.get("RATTLE")
if not RATTLE:
    subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/fast"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    RATTLE = ROOT / "bazel-bin/engine/fast/fast"
if not C:
    held = tempfile.TemporaryDirectory()  # until the end of the program
    sais, C = ROOT / "prototype/fast/lib/libsais", Path(held.name) / "fast_c"
    subprocess.run(["nice", "cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-D_GNU_SOURCE", f"-I{FAST}", f"-I{sais}/include", "-w", FAST / "fast.c",
                    sais / "src/libsais.c", "-o", C, "-lzstd", "-lm"], check=True)


def tar(r, parts):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as t:
        for k, p in enumerate(parts):
            i = tarfile.TarInfo(f"part{k}")
            i.size = len(p)
            t.addfile(i, io.BytesIO(p))
    return out.getvalue()


def zipped(r, parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for k, p in enumerate(parts):
            z.writestr(f"part{k}", p, r.choice([zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2]))
    return out.getvalue()


def made(r):
    one = lambda: bz2.compress(text(r), r.randrange(1, 10))  # noqa: E731
    many = lambda: [r.choice([one, one, lambda: text(r)[:300000]])() for _ in range(r.randrange(1, 5))]  # noqa: E731
    kind = r.randrange(11)
    if kind == 0:
        return "nothing packed", bz2.compress(b"", r.randrange(1, 10)) * r.randrange(1, 4)
    if kind == 1:
        return "one byte packed", bz2.compress(r.randbytes(1), r.randrange(1, 10))
    if kind == 2:
        return "one", one()
    if kind == 3:
        return "joined", b"".join(one() for _ in range(r.randrange(2, 6)))
    if kind == 4:
        return "tar", tar(r, many())
    if kind == 5:
        return "zip", zipped(r, many())
    if kind == 6:
        return "a packed tar", bz2.compress(tar(r, many()), r.randrange(1, 10))
    if kind == 7:
        return "a packed zip", bz2.compress(zipped(r, many()), r.randrange(1, 10))
    if kind == 8:
        return "packed twice", bz2.compress(one(), r.randrange(1, 10))
    d = bytearray(one() + r.randbytes(r.choice([0, 7])) + one())
    if kind == 9:
        for _ in range(r.choice([1, 1, 4])):
            d[r.randrange(len(d))] ^= 1 << r.randrange(8)
        return "damaged", bytes(d)
    a = r.randrange(len(d))
    return "cut", bytes(d[a : r.randrange(a, len(d) + 1)])


def path(packed):
    """The path of the first block: behind the lengths and the checksum."""
    at = 4
    for _ in range(4 if packed[:4] == b"FSTB" else 0):
        while packed[at] > 127:
            at += 1
        at += 1
    while packed[at] > 127:
        at += 1
    return packed[at + 5] if len(packed) > at + 5 else None


def main(first, last, count, *files):
    kinds, by, sizes, unknown = Counter(), Counter(), [0, 0, 0], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def run(*args, may=False):
            x = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=1800)
            if may and x.returncode == 1 and x.stderr.strip() + x.stdout.strip() == "damaged":
                return False
            if x.returncode or (args[1] == "c" and args[0] == RATTLE and x.stdout + x.stderr):
                keep()
                sys.exit(f"{name}: {args}: exit {x.returncode} {x.stdout[-500:]}{x.stderr[-500:]}")
            return True

        def keep():
            if "KEEP" in os.environ:
                Path(os.environ["KEEP"]).write_bytes(d)

        def all_of_them():
            for seed in range(first, last + 1):
                r = random.Random(seed)
                for k in range(count):
                    yield seed, k, *made(r), r.choice([1, 1, 4])
            for f in files:
                yield f, 0, "given", Path(f).read_bytes(), 1

        for seed, k, kind, d, jobs in all_of_them():
            if "ONLY" in os.environ and os.environ["ONLY"] != f"{seed},{k}":
                continue
            name = f"seed {seed}, file {k} ({kind}, {len(d)} bytes, {jobs} threads)"
            (tmp / "d").write_bytes(d)
            os.environ["OMP_NUM_THREADS"] = str(jobs)
            run(RATTLE, "c", "-v", tmp / "d", tmp / "a", jobs)
            run(C, "c", tmp / "d", tmp / "b")
            for p in "ab":
                for program in (RATTLE, C):
                    if not run(program, "d", tmp / p, tmp / "x", may=p == "b" and program == RATTLE):
                        unknown.append(name)
                    elif (tmp / "x").read_bytes() != d:
                        keep()
                        sys.exit(f"{name}: {program} doesn't restore {p}")
            a, b = [(tmp / p).read_bytes() for p in "ab"]
            if "SAY" in os.environ and len(a) > len(b) * 1.01 + 8:
                print(f"{name}: {len(a)} bytes, {len(b)} with C, by paths {path(a)} and {path(b)}")
            kinds[kind] += 1
            by[path(a) == 28, path(b) == 28] += 1
            for i, n in enumerate((len(d), len(a), len(b))):
                sizes[i] += n
    print(f"{sum(kinds.values())} files came back from both: {dict(kinds)}. By path 28 go {by[True, True]} with both, {by[True, False]} only here, {by[False, True]} only with C. {sizes[0]} bytes take {sizes[1]}, and {sizes[2]} with C")
    print(f"{len(unknown)} files of C are refused here: {'; '.join(unknown[:20])}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
