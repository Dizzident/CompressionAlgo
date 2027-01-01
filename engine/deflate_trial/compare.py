"""compare.py FROM TO COUNT: tests the crates that path 7 is made of with COUNT made-up cases for each seed from FROM to TO. Stops at the first difference.

undeflate.h of prototype/fast and the crates have to give the same. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see
engine/pieces/pieces.py."""

import os
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

KINDS = {1: "Huffman's lengths", 2: "runs and codes", 3: "a packer's next tokens", 4: "streams", 5: "LZW", 6: "rows of pixels", 7: "checksums", 8: "numbers between streams", 9: "LZW by notes", 10: "what is noted of LZW", 11: "which other stream"}
C, RATTLE = programs("deflate")


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=900)
    if r.returncode:
        sys.exit(f"{args}: exit {r.returncode}\n{r.stderr[-3000:]}")


def text(r, n):
    """Words, runs, and what was there before, from any distance."""
    t = bytearray()
    few = r.randrange(2, r.choice([4, 30, 257]))
    while len(t) < n:
        way = r.randrange(5)
        k = r.randrange(1, r.choice([12, 60, 700]))
        if way < 2 and t:
            d = r.randrange(1, min(len(t), r.choice([30, 4000, 33000])) + 1)
            for _ in range(k):
                t.append(t[-d])
        elif way == 2:
            t += bytes([r.randrange(256)]) * k
        else:
            t += bytes(r.randrange(few) for _ in range(k))
    return bytes(t[:n])


def streams(seed, count):
    """Streams of zlib's, in all its ways."""
    r = random.Random(seed)
    out = bytearray()
    for _ in range(count):
        t = text(r, r.choice([100, 3000, 30000, 150000]) * r.randrange(1, 11) // 10)
        c = zlib.compressobj(r.randrange(0, 10), zlib.DEFLATED, -15, r.randrange(1, 10), r.choice([0, 0, 0, 1, 2, 3, 4]))
        s, i = b"", 0
        while i < len(t):
            k = len(t) if r.random() < 0.5 else r.randrange(1, len(t) + 1)
            s += c.compress(t[i : i + k])
            i += k
            if r.random() < 0.3:
                s += c.flush(r.choice([zlib.Z_SYNC_FLUSH, zlib.Z_FULL_FLUSH, zlib.Z_PARTIAL_FLUSH, zlib.Z_BLOCK]))
        s += c.flush()
        out += struct.pack("<I", len(s)) + s
    return bytes(out)


def cases(d):
    i = 0
    while i < len(d):
        kind, size = struct.unpack_from("<BI", d, i)
        yield kind, d[i + 5 : i + 5 + size]
        i += 5 + size


def answers(d):
    i = 0
    while i < len(d):
        size = struct.unpack_from("<I", d, i)[0]
        yield d[i + 4 : i + 4 + size]
        i += 4 + size


def main(first, last, count):
    seen, refused = Counter(), 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            (tmp / "zlib").write_bytes(streams(seed, 60))
            run(C, "make", seed, count, tmp / "cases", tmp / "zlib")
            run(C, "back", tmp / "cases", tmp / "c")
            run(RATTLE, tmp / "cases", tmp / "rattle")
            a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
            all_of_them = list(cases((tmp / "cases").read_bytes()))
            if a != b:
                for k, (case, x, y) in enumerate(zip(all_of_them, answers(a), answers(b))):
                    if x != y:
                        at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
                        sys.exit(
                            f"seed {seed}, case {k}, {KINDS[case[0]]}: answers of {len(x)} and {len(y)} bytes part at {at}\n"
                            f"C      {x[at : at + 40].hex()}\nRattle {y[at : at + 40].hex()}\ncase   {case[1][:200].hex()}"
                        )
                sys.exit(f"seed {seed}: another number of answers")
            seen.update(k for k, _ in all_of_them)
            refused += sum(k in (4, 5, 8, 9, 10) and x[:1] == b"\0" or k == 11 and len(x) % 5 == 1 for (k, _), x in zip(all_of_them, answers(a)))
    print("C and Rattle agree on " + ", ".join(f"{n} cases of {KINDS[k]}" for k, n in sorted(seen.items())) + f"; {refused} of the streams, LZW and numbers refused")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]))
