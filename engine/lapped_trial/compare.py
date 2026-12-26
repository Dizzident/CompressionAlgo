"""compare.py FROM TO COUNT: tests engine/lapped with COUNT made-up sounds for each seed from FROM to TO. Stops at the first difference.

lapped.c codes each with prototype/fast/lapped.h, and then that and engine/lapped decode it, whole and damaged: they have to give the same samples, or both
nothing. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see engine/pieces/pieces.py."""

import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

C, RATTLE = programs("lapped")


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=900)
    if r.returncode:
        sys.exit(f"{args}: exit {r.returncode}\n{r.stderr[-3000:]}")


def cases(d):
    """(numbers, trees, spans, stream) of each case."""
    i = 0
    while i < len(d):
        size, n, runs = struct.unpack_from("<3I", d, i)
        at = i + 28 + 12 * runs
        yield n, d[i + 12 : i + 28], [list(struct.unpack_from("<3I", d, i + 28 + 12 * k)) for k in range(runs)], d[at : at + size]
        i = at + size


def hurt(r, case):
    n, trees, spans, d = case
    trees, spans, d = bytearray(trees), [list(s) for s in spans], bytearray(d)
    way = r.randrange(8)
    if way in (0, 1) and d:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 2:
        del d[r.randrange(len(d) + 1) :]
    if way == 3:
        d = bytearray(r.randbytes(len(d)))
    if way == 4:
        at = r.randrange(len(d) + 1)
        d[at : at + r.choice([1, 4, 100])] = r.randbytes(r.choice([0, 1, 4, 100]))
    if way == 5:
        trees[r.randrange(16)] = r.choice([0, 0x11, 0xFF, r.randrange(256)])
    if way == 6:
        s = r.choice(spans)
        k = r.randrange(3)
        s[k] = [r.randrange(n + 1), r.randint(1, n // 128 + 1), r.randrange(4)][k]
    if way == 7:
        n = r.choice([0, 1, 127, 128, r.randrange(n + 1), n + 1000])
        for s in spans:
            s[0], s[1] = min(s[0], n), min(s[1], n // 128 + 1)
    return n, trees, spans, d


def pack(case):
    n, trees, spans, d = case
    return struct.pack("<3I", len(d), n, len(spans)) + bytes(trees) + b"".join(struct.pack("<3I", *s) for s in spans) + bytes(d)


def main(first, last, count):
    total = refused = samples = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            run(C, "make", seed, count, tmp / "whole")
            r = random.Random(seed)
            all_of_them = list(cases((tmp / "whole").read_bytes()))
            (tmp / "hurt").write_bytes(b"".join(pack(hurt(r, c)) for c in all_of_them))
            for what in "whole", "hurt":
                run(C, "back", tmp / what, tmp / "c")
                run(RATTLE, tmp / what, tmp / "rattle")
                a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
                if a != b or what == "whole" and a != (tmp / "whole.right").read_bytes():
                    keep = Path(os.environ.get("TMPDIR", "/tmp")) / f"lapped_{seed}_{what}"
                    keep.write_bytes((tmp / what).read_bytes())
                    sys.exit(f"seed {seed}, {what}: they differ, see {keep}")
                # how many were refused can't be told from the bytes alone, so C is asked for each of a few
                samples += len(a) // 2
                total += count
            for c in list(cases((tmp / "hurt").read_bytes()))[:3]:
                (tmp / "one").write_bytes(pack(c))
                run(RATTLE, tmp / "one", tmp / "out")
                refused += (tmp / "out").read_bytes() == b"\0"
    print(f"seeds {first} to {last}: {total} sounds agree, half of them damaged, {samples} samples; of 3 damaged ones for each seed {refused} were refused")


main(*map(int, sys.argv[1:]))
