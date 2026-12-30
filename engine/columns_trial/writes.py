"""writes.py FROM TO COUNT: packs COUNT made-up pieces of data for each seed from FROM to TO by path 6, with engine/columns and with prototype/fast. Both have to write the same, if they
make as many parts. The settings: see engine/pieces/pieces.py."""

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import cases, programs, run, spent  # noqa: E402


def number(d, i):
    v = shift = 0
    while True:
        v |= (d[i] & 127) << shift
        shift += 7
        i += 1
        if d[i - 1] < 128:
            return v, i


def packed(d):
    i = 0
    while i < len(d):
        two = []
        for _ in range(2):
            (size,) = struct.unpack_from("<I", d, i)
            two.append(d[i + 4 : i + 4 + size])
            i += 4 + size
        yield two


first, last, count = map(int, sys.argv[1:])
c, rattle = programs("columns")
total = size = parts = other = 0
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for seed in range(first, last + 1):
        run(c, "make", seed, count, tmp / "whole")
        run(rattle, tmp / "whole", tmp / "rattle", "pack")
        for k, ((n, x), two) in enumerate(zip(cases((tmp / "whole").read_bytes()), packed((tmp / "rattle").read_bytes()), strict=True)):
            many = number(x, number(x, 0)[1])[0]
            if many not in (1, max(1, min(16, n // 262144))):
                continue
            y = two[many > 1]
            total, size, parts = total + 1, size + n, parts + (many > 1)
            if x[: len(y)] != y or not y:
                other += 1
                at = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
                print(f"seed {seed}, case {k}, n {n}, {many} parts: {len(x)} bytes in C, {len(y)} here, the first difference at {at}")
print(f"seeds {first} to {last}: {total} pieces, {size} bytes, {parts} of them in several parts; {other} are packed in another way. Seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
sys.exit(1 if other else 0)
