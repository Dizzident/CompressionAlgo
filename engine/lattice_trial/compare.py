"""compare.py FROM TO COUNT: tests engine/lattice with COUNT made-up pictures for each seed from FROM to TO. Stops at the first difference.

lt_side() of prototype/fast/lattice.h codes them, and then it and engine/lattice restore them, whole or damaged: they have to give the same channels, or
both nothing. TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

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
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/lattice_trial/lattice_trial")


def build(to):
    sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-ffp-contract=off", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}", f"-I{sais}/include",
                    "-Wno-unknown-pragmas", "-w", Path(__file__).parent / "hidden.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def parts(d, i):
    """Of the case at place i: the size of its stream, where the stream begins, and how many bytes its channels take."""
    size, width, rows, on, py, px = struct.unpack_from("<6I", d, i)
    pixels = width * rows
    half = (width + 1 - px) // 2 * ((rows + 1 - py) // 2) if on else pixels
    return size, 48 + 96 + 24 + 4 * (3 + pixels + 2 * half), 3 * pixels


def hurt(r, case):
    """Damages the stream, or the planes."""
    size, start, colors = parts(case, 0)
    froms = {168, 172 + 4 * colors // 3, (172 + 4 * colors // 3 + start) // 2}  # the least values of planes, which are never far from 0
    d, front = bytearray(case[start:]), bytearray(case[:start])
    way = r.randrange(5)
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
        for _ in range(r.randint(1, 20)):
            at = 168 + 4 * r.randrange((start - 168) // 4)
            if at not in froms:
                front[at : at + 4] = struct.pack("<I", r.randrange(1 << r.choice([4, 18])))
    front[:4] = struct.pack("<I", len(d))
    return bytes(front + d)


def run(command, folder):
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    return (folder / "out").read_bytes()


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/lattice_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "hidden")
    if not c.exists():
        build(c)
    good = refused = pixels = 0
    for seed in range(first, last + 1):
        r = random.Random(seed)
        subprocess.run([c, "e", str(seed), str(count), folder / "cases"], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        d, colors, cases, i = (folder / "cases").read_bytes(), (folder / "cases.rgb").read_bytes(), [], 0
        while i < len(d):
            size, start, _ = parts(d, i)
            cases.append(d[i : i + start + size])
            i += start + size
        assert len(cases) == count
        whole = [r.random() < 0.6 for _ in cases]
        cases = [case if whole[k] else hurt(r, case) for k, case in enumerate(cases)]
        (folder / "cases").write_bytes(b"".join(cases))
        a, b, i, at = run(c, folder), run(RATTLE, folder), 0, 0
        for k, case in enumerate(cases):
            more = parts(case, 0)[2]
            n = 1 + more if a[i] else 1
            if a[i : i + n] != b[i : i + n]:
                (folder / "different").write_bytes(case)
                q = next(q for q in range(n) if a[i + q : i + q + 1] != b[i + q : i + q + 1])
                raise SystemExit(f"seed {seed}, picture {k}, {struct.unpack_from('<12I', case)}, {'whole' if whole[k] else 'damaged'}: C says {a[i]}, Rattle {b[i]}, and they differ from "
                                 f"pixel {(q - 1) // 3} on; see {folder}/different")
            assert not whole[k] or a[i] and a[i + 1 : i + n] == colors[at : at + more], f"seed {seed}, picture {k}: C gives another picture"
            good, refused, pixels, i, at = good + a[i], refused + (not a[i]), pixels + n // 3, i + n, at + more
        assert i == len(a) == len(b)
    shutil.rmtree(folder)
    print(f"C and Rattle agree on {good + refused} pictures: {refused} refused, {good} the same {pixels} pixels")


main()
