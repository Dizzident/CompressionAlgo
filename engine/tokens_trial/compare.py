"""compare.py FROM TO COUNT [FILE...]: tests engine/tokens with COUNT made-up texts and pieces of the files for each seed from FROM to TO. Stops at the first difference.

C packs each of them as tokens and damages every second stream. A third of them may take only about as much memory as they need. Then token.h of prototype/fast and the crate have to restore the same, or both to refuse. MOST
says how many bytes a text has at most. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see engine/pieces/pieces.py."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

C, RATTLE = programs("tokens")


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{args[:6]}: exit {r.returncode}\n{r.stderr[-3000:]}")


def cases(d):
    i = 0
    while i < len(d):
        sep, n, most, size = struct.unpack_from("<BIII", d, i)
        yield sep, n, most, d[i + 13 : i + 13 + size]
        i += 13 + size


def answers(d, sizes):
    i = 0
    for n in sizes:
        k = n if d[i : i + 1] == b"\1" else 0
        yield d[i : i + 1 + k]
        i += 1 + k


def main(first, last, count, *files):
    good = refused = size = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            run(C, "make", seed, count, os.environ.get("MOST", 30000), tmp / "cases", *files)
            run(C, "back", tmp / "cases", tmp / "c")
            run(RATTLE, tmp / "cases", tmp / "rattle")
            all_of_them = list(cases((tmp / "cases").read_bytes()))
            sizes = [n for _, n, *_ in all_of_them]
            a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
            for k, (x, y) in enumerate(zip(answers(a, sizes), answers(b, sizes))):
                if x != y:
                    at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
                    if "KEEP" in os.environ:
                        Path(os.environ["KEEP"]).write_bytes(struct.pack("<BIII", *all_of_them[k][:3], len(all_of_them[k][3])) + all_of_them[k][3])
                    sys.exit(f"seed {seed}, case {k}: answers of {len(x)} and {len(y)} bytes part at {at}\nbefore {x[max(at - 60, 0) : at]!r}\nC      {x[at : at + 40]!r}\nRattle {y[at : at + 40]!r}")
                good += x[:1] == b"\1"
                refused += x[:1] != b"\1"
                size += len(x) - 1
            if len(a) != len(b):
                sys.exit(f"seed {seed}: answers of another length")
    print(f"C and Rattle agree on {good + refused} streams: {refused} refused, {good} restored to the same {size} bytes")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
