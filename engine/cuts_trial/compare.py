"""compare.py FROM TO COUNT [FILE...]: for each seed from FROM to TO, makes COUNT pieces of data out of unlike parts, and asks `cuts` and cuts.h of prototype/fast where to cut them, for one thread
and for four: what is packed by more threads is cut less. Then it does that with the files, if any. Both have to give the same places. Stops at the first difference.

TMPDIR says where the files go; see engine/pieces/pieces.py for FAST, C, CFLAGS and RATTLE."""

import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402


def part(rnd):
    """Some 100 KB to 3 MB that have byte values and strings of their own."""
    n, kind = int(100_000 * 30 ** rnd.random()), rnd.randrange(7)
    few = bytes(rnd.choice(rnd.randbytes(rnd.choice([3, 20, 60, 200]))) for _ in range(256))
    if kind == 0:
        return rnd.randbytes(n)
    if kind == 1:
        return bytes([rnd.randrange(256)]) * n
    if kind == 2:  # a packed stream, which no cut may come close to
        return zlib.compress(rnd.randbytes(n).translate(few), 6)
    if kind == 3:  # words of few bytes
        words = [rnd.randbytes(rnd.randint(2, 12)).translate(few) for _ in range(rnd.choice([30, 1000]))]
        return b"".join(rnd.choices(words, k=n // 7))
    if kind == 4:  # rows with a counter
        row = rnd.randbytes(rnd.randint(4, 40))
        return b"".join(i.to_bytes(4, "little") + row for i in range(n // (len(row) + 4)))
    return rnd.randbytes(n).translate(few)


def made(rnd):
    parts = [part(rnd) for _ in range(rnd.randint(1, 5))]
    return b"".join(rnd.choices(parts, k=rnd.randint(3, 14)))[: 40 << 20]


def main(first, last, count, *files):
    c, rattle = programs("cuts")
    cut = pieces = 0

    def compare(names, where):
        nonlocal cut, pieces
        said = [
            subprocess.run([str(p), jobs, *names], check=True, capture_output=True, text=True).stdout.splitlines() for p in (c, rattle) for jobs in "14"
        ]
        assert all(len(x) == len(names) for x in said)
        for name, *four in zip(names, *said):
            if four[:2] != four[2:]:
                sys.exit(f"{where}, {name}: C on one thread and on four, and here\n" + "\n".join(four))
            for x in four[:2]:
                cut += len(x.split()) > 1
                pieces += len(x.split())

    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, last + 1):
            rnd = random.Random(seed)
            for i in range(count):
                Path(f"{folder}/{i}").write_bytes(made(rnd))
                compare([f"{folder}/{i}"], f"seed {seed}")
    for i in range(0, len(files), 20):
        compare(files[i : i + 20], "files")
    print(f"{(last - first + 1) * count + len(files)} files, for one thread and for four: C and the port cut each at the same places; {cut} times there are cuts, and {pieces} pieces in all")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
