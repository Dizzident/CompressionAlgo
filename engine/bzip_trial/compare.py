"""compare.py FROM TO COUNT [FILE...]: tests engine/bzip with COUNT pieces of data for each seed from FROM to TO, which hold blocks of bzip2. They are taken of the files, and of texts that Python packs
for each seed. Stops at the first difference.

C takes the blocks apart and puts two of three pieces together in another way first: moved by some bits, cut, with other tables. It damages every second one. Then bz_decode of prototype/fast and the
crate have to restore the same, or both to refuse. MOST says how many bytes are taken of a file at most. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see
engine/pieces/pieces.py."""

import bz2
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

C, RATTLE = programs("bzip")


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{args[:6]}: exit {r.returncode}\n{r.stderr[-3000:]}")


def text(r):
    """A text in which much, little or nothing comes again, also as a whole."""
    n = r.choice([1, 2, 5, 60, 900, 7000, 130000, 260000, 1000000])
    way = r.randrange(7)
    if way == 0:
        return bytes([r.randrange(256)]) * n
    if way == 1:
        return r.randbytes(n)
    if way == 2:
        one = r.randbytes(r.randrange(1, 60))
        return (one * (n // len(one) + 1))[:n] if r.randrange(2) else one * (n // len(one) + 1)
    if way == 3:
        return b"".join(bytes([r.randrange(4)]) * r.choice([1, 2, 3, 4, 5, 9, 254, 255, 256, 600]) for _ in range(n // 50 + 1))
    letters = r.randbytes(r.randrange(2, 30))
    words = [bytes(r.choice(letters) for _ in range(r.randrange(1, 12))) for _ in range(300)]
    return b" ".join(r.choice(words) for _ in range(n // 6 + 1))


def packed(r, path):
    out = b""
    for _ in range(r.choice([1, 1, 1, 2, 3])):
        out += r.randbytes(r.choice([0, 0, 1, 30])) + bz2.compress(text(r), r.randrange(1, 10))
    path.write_bytes(out + r.randbytes(r.choice([0, 0, 9])))
    return path


def cases(d):
    i = 0
    while i < len(d):
        n, _, a, b, c, e, _ = struct.unpack_from("<7I", d, i)
        yield n, d[i : i + 28 + a + b + c + e]
        i += 28 + a + b + c + e


def answers(d, sizes):
    i = 0
    for n in sizes:
        k = 1 + n if d[i : i + 1] == b"\1" else 1
        yield d[i : i + k]
        i += k


def main(first, last, count, *files):
    good = refused = none = size = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            r = random.Random(seed)
            made = [packed(r, tmp / f"made{k}") for k in range(6)]
            some = r.sample(files, min(6, len(files)))
            run(C, "make", seed, count, os.environ.get("MOST", 1 << 22), tmp / "cases", *made, *some)
            run(C, "back", tmp / "cases", tmp / "c")
            run(RATTLE, tmp / "cases", tmp / "rattle")
            all_of_them = list(cases((tmp / "cases").read_bytes()))
            sizes = [n for n, _ in all_of_them]
            a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
            for k, (n, x, y) in enumerate(zip(sizes, answers(a, sizes), answers(b, sizes))):
                if x != y:
                    at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
                    if "KEEP" in os.environ:
                        Path(os.environ["KEEP"]).write_bytes(all_of_them[k][1])
                    sys.exit(f"seed {seed}, case {k}: answers of {len(x)} and {len(y)} bytes part at {at}\nC      {x[at : at + 40]!r}\nRattle {y[at : at + 40]!r}")
                none += n == 0
                good += n > 0 and x[:1] == b"\1"
                refused += n > 0 and x[:1] == b"\0"
                size += len(x) - 1
    print(f"C and Rattle agree on {good + refused + none} pieces: {none} without blocks, {refused} refused, {good} restored to the same {size} bytes")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
