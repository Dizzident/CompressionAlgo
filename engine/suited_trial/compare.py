"""compare.py FROM TO COUNT: packs COUNT made-up pieces of data for each seed from FROM to TO by path 4, by last bytes, with engine/either and with prototype/fast. Both have to write the same,
but for texts (way 0, and way 5, from the end to the start): there C may switch on ways to foretell that take a search, which this packer leaves out (see engine/switches). These are counted apart.
What Rattle writes has to come back in Rattle, and in C where C writes something else. Then it says how many others are different: none may be.
The settings: see engine/pieces/pieces.py."""

import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import cases, pack, programs, run, spent  # noqa: E402


def data(d):
    i = 0
    while i < len(d):
        n, way, jobs, suits = struct.unpack_from("<4I", d, i)
        yield way, jobs, suits, d[i + 16 : i + 16 + n]
        i += 16 + n


def packed(d):
    i = 0
    while i < len(d):
        suits, size = struct.unpack_from("<2I", d, i)
        yield suits, d[i + 8 : i + 8 + size]
        i += 8 + size


first, last, count = map(int, sys.argv[1:])
c, rattle = programs("suited")
total = size = other = chosen = texts = 0
ways = [0] * 10
sizes = [0, 0]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for seed in range(first, last + 1):
        run(c, "make", seed, count, tmp / "whole", *os.environ.get("FILES", "").split())
        run(rattle, tmp / "whole.right", tmp / "rattle")
        differ = []
        all_of_them = list(zip(cases((tmp / "whole").read_bytes()), data((tmp / "whole.right").read_bytes()), packed((tmp / "rattle").read_bytes()), strict=True))
        assert len(all_of_them) == count
        for k, ((n, a), (way, jobs, suits, d), (mine, b)) in enumerate(all_of_them):
            assert n == len(d)
            total, size = total + 1, size + n
            ways[way] += 1
            sizes[0], sizes[1] = sizes[0] + len(a), sizes[1] + len(b)
            if suits != mine:
                chosen += 1
                print(f"seed {seed}, case {k}, n {n}: way {suits} suits it in C, and {mine} here")
            if a != b:
                at = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                texts += way % 5 == 0
                if way % 5:
                    print(f"seed {seed}, case {k}, n {n}, way {way}, {jobs % 256} threads, {jobs // 256} MiB: {len(a)} bytes in C, {len(b)} here, the first difference at {at}")
                    other += 1
                differ.append((d, b))
        if differ:
            (tmp / "differ").write_bytes(b"".join(pack((len(d), b)) for d, b in differ))
            run(c, "back", tmp / "differ", tmp / "back")
            back, i = (tmp / "back").read_bytes(), 0
            for d, _ in differ:
                assert back[i] == 1 and back[i + 5 : i + 5 + len(d)] == d, "C doesn't restore it"
                i += 5 + len(d)
print(f"seeds {first} to {last}: {total} pieces, {size} bytes, which C packs to {sizes[0]} and Rattle to {sizes[1]}; {texts} texts and {other} others are packed in another way, and another way suits {chosen}. By way: {ways}. Seconds: "
      + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
sys.exit(1 if other or chosen else 0)
