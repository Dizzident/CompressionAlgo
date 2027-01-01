"""compare.py FROM TO COUNT FILE...: tests engine/mosaics with COUNT pieces of the files for each seed from FROM to TO. Stops at the first difference.

C and the crate have to find the same pictures of cosines in each, written in the same way, with the same numbers. Most pieces begin where a file does, some are cut, and some
have a few bytes damaged. MOST says how many bytes are taken of a file at most. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see
engine/pieces/pieces.py."""

import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import once, programs  # noqa: E402


def noted(text):
    """fast.c, but it keeps what is left of data without its pictures of cosines, instead of packing it, and takes the plain one of the four ways to code a picture (way 0), as the crate does."""
    text = once(text, "static int cosines_encode(", "static Buf g_left;\nstatic int cosines_encode(")
    text = once(text, "            way = cs_way(&c, f.x.x, in + c.at);\n", "")
    return once(text, "        g_rest |= 1 << depth;\n        compress_inner(rest.p, rest.n, rest.n, &b, NULL, depth);\n", "        g_left.n = 0; put(&g_left, rest.p, (size_t)rest.n);\n")


C, RATTLE = programs("mosaics", noted)


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{args[:3]}: exit {r.returncode}\n{r.stderr[-3000:]}")
    return int(r.stdout)


def piece(r, files, most):
    d = r.choice(files).read_bytes()
    if r.random() < 0.3:
        d = d[r.randrange(len(d) + 1) :]
    d = bytearray(d[:most])
    if r.random() < 0.3:
        d = d[: r.randrange(len(d) + 1)]
    if d and r.random() < 0.2:
        for _ in range(r.randrange(1, 4)):
            d[r.randrange(len(d))] = r.randrange(256)
    return bytes(d)


def alike(x, y):
    """Whether two lines differ only in how many groups of a picture in passes are in a row. If there is next to nothing on it, only the last bit of a logarithm decides between two
    widths, such as 282 by 376 and 376 by 282."""
    x, y = x.split(), y.split()
    if len(x) == len(y) == 6:
        return x[:3] + x[4:5] == y[:3] + y[4:5]
    return len(x) == len(y) and len(x) > 17 and x[:4] + x[5:14] + x[16:-1] == y[:4] + y[5:14] + y[16:-1]


def answers(path):
    return path.read_text().split("-\n")[:-1]


def main(first, last, count, *files):
    files = [Path(f) for f in files]
    most = int(os.environ.get("MOST", 1 << 22))
    pictures = passes = size = other = notes = 0
    times = [0, 0]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            r = random.Random(seed)
            cases = [piece(r, files, most) for _ in range(count)] if count else [f.read_bytes()[:most] for f in files]
            (tmp / "cases").write_bytes(b"".join(struct.pack("<I", len(d)) + d for d in cases))
            times[0] += run(C, tmp / "cases", tmp / "c")
            times[1] += run(RATTLE, tmp / "cases", tmp / "rattle")
            a, b = answers(tmp / "c"), answers(tmp / "rattle")
            if len(a) != len(cases) or len(b) != len(cases):
                sys.exit(f"seed {seed}: {len(cases)} pieces, {len(a)} and {len(b)} answers")
            for k, (x, y) in enumerate(zip(a, b)):
                if x != y and x.count("\n") == y.count("\n") and all(v == w or alike(v, w) for v, w in zip(x.split("\n"), y.split("\n"))):
                    other += 1
                elif x != y:
                    if "KEEP" in os.environ:
                        Path(os.environ["KEEP"]).write_bytes(cases[k])
                    x, y = x.split("\n"), y.split("\n")
                    at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)) - 1)
                    print(f"seed {seed}, piece {k} of {len(cases[k])} bytes, picture {at} ({len(x) - 1} and {len(y) - 1} in all)\nC      {x[at]}\nRattle {y[at]}")
                    if "ALL" not in os.environ:
                        sys.exit(1)
                    x = []
                lines = [v.split() for v in a[k].split("\n")[:-1]]
                if lines and len(lines[-1]) == 6:
                    v = lines.pop()
                    notes += int(v[3])
                pictures += len(lines)
                passes += sum(int(v[13]) > 0 for v in lines)
                size += sum(int(v[1]) for v in lines)
    print(f"C and Rattle find the same {pictures} pictures, {passes} of them in passes, with {size} bytes; those that get smaller become {notes} bytes; in {other} pieces another width was as likely; {times[0]} and {times[1]} ms")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
