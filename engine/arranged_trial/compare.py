"""compare.py FROM TO COUNT: packs COUNT made-up pieces of data for each seed from FROM to TO by sorting them, with engine/arranged and with prototype/fast. Both have to write the same.
What Rattle writes has to come back in Rattle, and in C where C writes something else. Then it says how many are different: none may be. The settings: see engine/pieces/pieces.py."""

import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import cases, pack, programs, run, spent  # noqa: E402

ORDERS = ["as it is", "by columns", "by fields"]


def number(d, i):
    v = shift = 0
    while True:
        v, shift, i = v | (d[i] & 127) << shift, shift + 7, i + 1
        if d[i - 1] < 128:
            return v, i


def coded(d, n):
    """Which of the three ways to code sorted bytes the piece says."""
    mode, i = number(d, 0)
    for _ in range(mode == 1):
        _, i = number(d, i)
    if mode == 2:
        for _ in range(2):
            _, i = number(d, i)
        used, i = number(d, i)
        for _ in range(used):
            _, i = number(d, i)
    for _ in range(2):
        _, i = number(d, i)
    return number(d, i)[0]


def data(d):
    i = 0
    while i < len(d):
        n, mode, a, b = struct.unpack_from("<4I", d, i)
        yield mode, a, b, d[i + 16 : i + 16 + n]
        i += 16 + n


def packed(d):
    i = 0
    while i < len(d):
        (size,) = struct.unpack_from("<I", d, i)
        yield d[i + 4 : i + 4 + size]
        i += 4 + size


first, last, count = map(int, sys.argv[1:])
c, rattle = programs("arranged")
total = size = other = 0
orders, ways, sizes = [0] * 3, [0] * 3, [0, 0]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for seed in range(first, last + 1):
        run(c, "make", seed, count, tmp / "whole", *os.environ.get("FILES", "").split())
        run(rattle, tmp / "whole.right", tmp / "rattle")
        differ = []
        all_of_them = list(zip(cases((tmp / "whole").read_bytes()), data((tmp / "whole.right").read_bytes()), packed((tmp / "rattle").read_bytes()), strict=True))
        assert len(all_of_them) == count
        for k, ((n, x), (mode, a, b, d), y) in enumerate(all_of_them):
            assert n == len(d)
            total, size = total + 1, size + n
            orders[mode] += 1
            ways[coded(x, n)] += 1
            sizes[0], sizes[1] = sizes[0] + len(x), sizes[1] + len(y)
            if x != y:
                at = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
                print(f"seed {seed}, case {k}, n {n}, {ORDERS[mode]} {a} {b}: {len(x)} bytes in C, {len(y)} here, the first difference at {at}")
                differ.append((d, y))
        other += len(differ)
        if differ:
            (tmp / "differ").write_bytes(b"".join(pack((len(d), y)) for d, y in differ))
            run(c, "back", tmp / "differ", tmp / "back")
            back, i = (tmp / "back").read_bytes(), 0
            for d, _ in differ:
                assert back[i] == 1 and back[i + 5 : i + 5 + len(d)] == d, "C doesn't restore it"
                i += 5 + len(d)
print(f"seeds {first} to {last}: {total} pieces, {size} bytes, which C packs to {sizes[0]} and Rattle to {sizes[1]}; {other} are packed in another way. "
      + ", ".join(f"{k} {v}" for k, v in zip(ORDERS, orders)) + f"; without a tree {ways[0]}, with one {ways[1]}, as runs {ways[2]}. Seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
sys.exit(1 if other else 0)
