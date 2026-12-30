"""compare.py FROM TO COUNT [FILE...]: tests engine/pages with COUNT made-up pictures of black and white points for each seed from FROM to TO, and with those that the packer finds in the files.
Stops at the first difference.

C codes the points of each and damages every second one. Then points_decode of prototype/fast and the crate have to restore the same, or both to refuse. MOST says how many
bytes are taken of a file at most. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see engine/pieces/pieces.py."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import programs  # noqa: E402

C, RATTLE = programs("pages")


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{args[:6]}: exit {r.returncode}\n{r.stderr[-3000:]}")


def cases(d):
    i = 0
    while i < len(d):
        n, rest, notes = struct.unpack_from("<III", d, i)
        yield n, d[i : i + 12 + rest + notes]
        i += 12 + rest + notes


def answers(d, sizes):
    i = 0
    for n in sizes:
        k = 5 + n if d[i : i + 1] == b"\1" else 1
        yield d[i : i + k]
        i += k


def main(first, last, count, *files):
    good = refused = sound = size = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            run(C, "make", seed, count, os.environ.get("MOST", 1 << 22), tmp / "cases", *files)
            run(C, "back", tmp / "cases", tmp / "c")
            run(RATTLE, tmp / "cases", tmp / "rattle")
            all_of_them = list(cases((tmp / "cases").read_bytes()))
            sizes = [n for n, _ in all_of_them]
            a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
            for k, (x, y) in enumerate(zip(answers(a, sizes), answers(b, sizes))):
                if x != y:
                    at = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
                    if "KEEP" in os.environ:
                        Path(os.environ["KEEP"]).write_bytes(all_of_them[k][1])
                    sys.exit(f"seed {seed}, case {k}: answers of {len(x)} and {len(y)} bytes part at {at}\nC      {x[at : at + 40]!r}\nRattle {y[at : at + 40]!r}")
                good += x[:1] == b"\1"
                refused += x[:1] != b"\1"
                sound += x[:1] == b"\1" and not k & 1
                size += len(x) - 1
            if len(a) != len(b):
                sys.exit(f"seed {seed}: answers of another length")
    print(f"C and Rattle agree on {good + refused} pictures: {refused} refused, {good} restored to the same {size} bytes, {sound} of them of the {(good + refused + 1) // 2} without damage")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
