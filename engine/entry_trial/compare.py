"""compare.py FROM TO COUNT [FILE...]: for each seed from FROM to TO, makes COUNT archives and cuts them into blocks of 4 MiB or a little more. For each block, `entry` and middle.h of prototype/fast
say where a stream from the block before goes on in it, what the text before that is, and what path 25 puts there. Then they do that with the files, if any. Stops at the first difference.

TMPDIR says where the files go; see engine/pieces/pieces.py for FAST, C, CFLAGS and RATTLE."""

import random
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

LEAST = 4 << 20


def text(rnd, n):
    """Words, numbers, bytes of few values, noise, or runs."""
    kind, out = rnd.randrange(6), []
    words = [rnd.randbytes(rnd.randint(2, 11)).translate(bytes(97 + i % 26 for i in range(256))) for _ in range(rnd.choice([50, 3000, 40000]))]
    while n > 0:
        out.append([b" ".join(rnd.choices(words, k=9000)), b",".join(b"%d" % x for x in rnd.choices(range(1 << rnd.choice([9, 20])), k=9000)), rnd.randbytes(40000).translate(bytes(i % 11 for i in range(256))),
                    rnd.randbytes(50000), bytes(rnd.randrange(1, 9000)) + rnd.randbytes(100), rnd.randbytes(20000) + b" ".join(rnd.choices(words, k=5000))][kind if rnd.random() < 0.9 else rnd.randrange(6)])
        n -= len(out[-1])
    return b"".join(out)


def packed(rnd, most):
    """A stream, by zlib with any settings, maybe with blocks that end before they are full."""
    c = zlib.compressobj(rnd.choice([1, 4, 6, 6, 9]), 8, -15, rnd.choice([8, 8, 9, 6]), rnd.choice([0, 0, 0, 0, 1, 2, 4]))
    out, size = [], 0
    while size < most:
        out.append(c.compress(text(rnd, 300000)) + (c.flush(rnd.choice([1, 2, 3])) if rnd.random() < 0.05 else b""))
        size += len(out[-1])
    return b"".join(out) + c.flush()


def archive(rnd):
    """Long streams and short ones, with a few bytes between them."""
    out, size = [], 0
    while size < 2.5 * LEAST:
        out.append(rnd.randbytes(rnd.choice([0, 30, 1000])) + packed(rnd, rnd.choice([100, 30000, 3 << 20, 9 << 20])))
        size += len(out[-1])
    return b"".join(out)


def main(first, last, count, *files):
    c, rattle = programs("entry")
    known = unknown = blocks = 0

    def compare(name, size, where):
        nonlocal known, unknown, blocks
        a, b = (subprocess.run([str(p), str(size), name], check=True, capture_output=True, text=True).stdout.splitlines() for p in (c, rattle))
        for x, y in zip(a, b):
            if x != y:
                sys.exit(f"{where}, {name}, blocks of {size}: C and here\n{x}\n{y}")
            blocks += x != "file"
            known += bool(re.search(r"text \d", x))
            unknown += "not known" in x
        assert len(a) == len(b)

    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, last + 1):
            rnd = random.Random(seed)
            for _ in range(count):
                Path(f"{folder}/it").write_bytes(archive(rnd)[rnd.choice([0, rnd.randrange(3 << 20)]) :])
                compare(f"{folder}/it", LEAST + rnd.choice([0, 1, rnd.randrange(1 << 19)]), f"seed {seed}")
    for name in files:
        compare(name, LEAST, "files")
    print(f"{blocks} blocks: C and the port say the same of each. In {known} a stream goes on whose text is known, and in {unknown} one whose text isn't")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
