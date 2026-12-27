"""writes.py FROM TO COUNT: packs COUNT made-up pieces of data for each seed from FROM to TO by taking their repeats out, with engine/repeats and with prototype/fast. Both have to write the same,
and what Rattle writes has to come back. The settings: see engine/pieces/pieces.py."""

import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import cases, programs, run, spent  # noqa: E402


def packed(d):
    i = 0
    while i < len(d):
        (size,) = struct.unpack_from("<I", d, i)
        yield d[i + 4 : i + 4 + size]
        i += 4 + size


first, last, count = map(int, sys.argv[1:])
os.environ["PLAIN"] = "1"
c, rattle = programs("repeats")
total = size = other = less = 0
sizes = [0, 0]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for seed in range(first, last + 1):
        run(c, "make", seed, count, tmp / "whole", *os.environ.get("FILES", "").split())
        run(rattle, tmp / "whole.right", tmp / "rattle", "pack")
        for k, ((n, x), y) in enumerate(zip(cases((tmp / "whole").read_bytes()), packed((tmp / "rattle").read_bytes()), strict=True)):
            total, size, less = total + 1, size + n, less + (len(x) < n)
            sizes[0], sizes[1] = sizes[0] + len(x), sizes[1] + len(y)
            if x != y:
                other += 1
                at = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
                print(f"seed {seed}, case {k}, n {n}: {len(x)} bytes in C, {len(y)} here, the first difference at {at}")
print(f"seeds {first} to {last}: {total} pieces, {size} bytes, which C packs to {sizes[0]} and Rattle to {sizes[1]}; {other} are packed in another way, {less} got smaller. "
      + "Seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
sys.exit(1 if other else 0)
