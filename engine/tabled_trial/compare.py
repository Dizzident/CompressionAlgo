"""compare.py FROM TO COUNT: packs COUNT made-up tables for each seed from FROM to TO with engine/tabled, which has to find out by itself how the numbers stand in them. The program restores each and
compares. The sizes are printed next to those of num_encode() of prototype/fast/fast.c, which is told. TMPDIR says where the files go. C and RATTLE may name programs that are there already."""

import importlib.util
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/tabled_trial/tabled_trial")


def tables():
    """The module that makes tables up and builds the C program."""
    folder = ROOT / "engine/tables_trial"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("tables_trial", folder / "compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/tabled_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    made, folder = tables(), Path(tempfile.mkdtemp())
    c = Path(os.environ.get("C") or folder / "tables")
    if not c.exists():
        made.build(c)
    ours = theirs = raw = same = none = 0
    worse = Counter()
    for seed in range(first, last + 1):
        r = random.Random(seed)
        cases = [made.table(r) for _ in range(count)]
        cases = [case for case in cases if len(case) > 28 + 1024]
        (folder / "made").write_bytes(b"".join(cases))
        subprocess.run([c, "e", folder / "made", folder / "c"], check=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        packed = list(made.split((folder / "c").read_bytes()))
        (folder / "cases").write_bytes(b"".join(case[:4] + case[28:] for case in cases))
        p = subprocess.run([RATTLE, folder / "cases"], capture_output=True, text=True)
        assert p.returncode == 0, (seed, p.returncode, p.stderr[-2000:], str(folder))
        lines = p.stdout.splitlines()
        assert len(lines) == len(cases) == len(packed), (seed, len(lines), len(cases))
        for k, (line, case, b) in enumerate(zip(lines, cases, packed)):
            n, w, columns, order, _, head, dec = struct.unpack("<7I", case[:28])
            if line.endswith("no table"):
                none += 1
                continue
            _, w2, columns2, order2, head2, dec2, _, size = map(int, line.split())
            size += 1  # for the path's number, which C has in front too
            raw, ours, theirs = raw + n, ours + size, theirs + len(b) - 8
            found = (w, columns) == (w2, columns2)
            same += found
            if size > (len(b) - 8) * 1.05 + 100:
                worse["found" if found else "not found"] += 1
                if os.environ.get("SAY"):
                    print(f"seed {seed}, table {k}: {n} bytes, {columns} of {w} bytes, order {order}, {head} in front, {dec}: {len(b) - 8}; packed as {columns2} of {w2}, order {order2}, {head2} in front, {dec2}: {size}")
    shutil.rmtree(folder)
    print(f"{raw} bytes of tables all came back from {ours} bytes. C takes {theirs}, knowing how they were made. {same} were seen as they were made, {none} as no table")
    print("clearly larger than C's:", dict(worse))


main()
