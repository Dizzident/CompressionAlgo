"""opens.py FROM TO COUNT [FILE...]: tests engine/unsorted with COUNT pieces of data for each seed from FROM to TO, made as in engine/bzip_trial/compare.py, some with a few wrong bits. Stops at the
first difference: bz_encode of prototype/fast has to find the same blocks and to write the same notes and parts. RATTLE also restores each piece from them. C and RATTLE may name programs that are there
already, and FAST the folder of another version of the C code, see engine/pieces/pieces.py. The C side is that of engine/bzip_trial, and it has to know path 28."""

import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "bzip_trial"))
from compare import packed, run  # noqa: E402
from pieces import ROOT, programs  # noqa: E402

RATTLE = os.environ.get("RATTLE")
if not RATTLE:
    subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/unsorted_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    RATTLE = ROOT / "bazel-bin/engine/unsorted_trial/unsorted_trial"
C = programs("bzip")[0]
NAMES = ["end", "runs", "notes", "rest", "texts", "tables"]


def pieces(d):
    i = 0
    while i < len(d):
        one = list(struct.unpack_from("<2I", d, i))
        i += 8
        for _ in range(4):
            n = struct.unpack_from("<I", d, i)[0]
            one.append(d[i + 4 : i + 4 + n])
            i += 4 + n
        yield one


def main(first, last, count, *files):
    none = some = size = runs = tables = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            r = random.Random(seed)
            made = [packed(r, tmp / f"made{k}") for k in range(6)]
            given = r.sample(files, min(6, len(files)))
            run(C, "raw", seed, count, os.environ.get("MOST", 1 << 22), tmp / "raw", *made, *given)
            run(C, "open", tmp / "raw", tmp / "c")
            run(RATTLE, tmp / "raw", tmp / "rattle")
            a, b = [list(pieces((tmp / x).read_bytes())) for x in ("c", "rattle")]
            assert len(a) == len(b) == count, (len(a), len(b))
            for k, (x, y) in enumerate(zip(a, b)):
                for name, v, w in zip(NAMES, x, y):
                    if v != w:
                        if "KEEP" in os.environ:
                            Path(os.environ["KEEP"]).write_bytes((tmp / "raw").read_bytes())
                        sys.exit(f"seed {seed}, piece {k}: {name} differ: {v if isinstance(v, int) else (len(v), v[:40])} in C, {w if isinstance(w, int) else (len(w), w[:40])} in Rattle")
                none += x[1] == 0
                some += x[1] > 0
                runs += x[1]
                size += len(x[4])
                tables += len(x[5]) > 0
    print(f"C and Rattle agree on {some + none} pieces: {none} without blocks, and {some} with {runs} runs of blocks, whose texts have {size} bytes; in {tables} of them tables are kept")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
