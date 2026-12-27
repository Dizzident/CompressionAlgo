"""memory.py FILE...: how much memory each block takes to restore, against what it says that it takes. C packs the files, and each block is then restored by itself, by engine/fast and by C with one
thread. For each path this prints the worst block of each program: how much it took, and how much the block says. A file of one block says nothing: there the least counts that any block of its length may say, but not for
the paths that hold unpacked streams, pictures or films, which say more. Short blocks tell little, since each says 32 MiB more than its data needs. So give it files, or files put together, of far more than 32 MiB.
SAY=1 prints every block. RATTLE and C name the two programs, as for compare.py. RATTLES names more programs to measure, with colons between them."""

import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from compare import blocks, number, programs


def put(value):
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    return bytes(out) + bytes([value])


def takes(program, packed, out):
    """How many MiB the program takes at most to restore the file."""
    pid = os.posix_spawn(str(program), [str(program), "d", str(packed), str(out)], dict(os.environ, OMP_NUM_THREADS="1"))
    _, status, use = os.wait4(pid, 0)
    assert status == 0, (program, packed, status)
    return use.ru_maxrss / 1024


def main():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rattle, c = programs(folder)
        one, two = folder / "packed", folder / "out"
        runs = [("Rattle", rattle), ("C", c)] + [(Path(p).name, p) for p in os.environ.get("RATTLES", "").split(":") if p]
        one.write_bytes(b"")
        worst, count, bad = defaultdict(dict), defaultdict(int), 0
        for name in sys.argv[1:]:
            subprocess.run([str(c), "c", name, str(one)], check=True, capture_output=True, env=dict(os.environ, OMP_NUM_THREADS="4"))
            for n, check, inside, mib in blocks(one.read_bytes()):
                path = number(inside, 0)[0]
                mib = mib or (0 if path in (7, 23, 24, 27) else 33 + n // 131072)
                (folder / "block").write_bytes(b"FST5" + put(n) + check + inside)
                count[path] += 1
                for who, program in runs:
                    took = takes(program, folder / "block", two)
                    much = 0 < mib < took
                    bad += much
                    if os.environ.get("SAY") or much:
                        print(f"{Path(name).name}: {n} bytes by path {path}: {who} takes {took:.0f} MiB, the block says {mib or 'nothing'}" + (". TOO MUCH" if much else ""), flush=True)
                    if who not in worst[path] or took / (mib or 2048) > worst[path][who][0] / (worst[path][who][1] or 2048):
                        worst[path][who] = (took, mib, n)
        for path in sorted(worst):
            print(f"path {path}, {count[path]} blocks: " + "; ".join(f"{who} {a:.0f} MiB of {b or '?'} for {n / 1e6:.1f} MB" for who, (a, b, n) in worst[path].items()))
        print(f"{bad} times more than a block says")


main()
