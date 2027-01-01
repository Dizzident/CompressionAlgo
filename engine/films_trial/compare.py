"""compare.py FROM TO COUNT [SIZE]: tests engine/films with COUNT made-up films for each seed from FROM to TO, of frames of up to SIZE rows and columns, or 200. Stops at the first difference.

C codes the frames of each and damages every second one. Then video_decode of prototype/fast, with 1 to 4 threads, and the crate have to restore the same, or both to refuse.
Those without damage have to come back as they were. Of some, the colors come from another film, as hidden.h says; what these give is worked out once more in pieces/recolored.h. TMPDIR says where the files go. C and RATTLE may name programs that are there already, see engine/pieces/pieces.py."""

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import films_made, once, programs  # noqa: E402


def change(text):
    """What isn't a coded frame is only stored. And films.c says which frames are packed in another way."""
    text = once(text, "    const int64_t path = (int64_t)get_u64(r);\n    must(depth < IN_EDGE", "    const int64_t path = (int64_t)get_u64(r);\n    must(path == PATH_STORE);\n    must(depth < IN_EDGE")
    return films_made(text)


C, RATTLE = programs("films", change)


def run(*args):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{args[:6]}: exit {r.returncode}\n{r.stderr[-3000:]}")


def cases(d):
    i = 0
    while i < len(d):
        n, notes = struct.unpack_from("<II", d, i)
        yield n, d[i : i + 16 + notes]
        i += 16 + notes


def answers(d, sizes):
    i = 0
    for n in sizes:
        k = 5 + n if d[i : i + 1] == b"\1" else 1
        yield d[i : i + k]
        i += k


def pieces_of(d):
    i = 0
    while i < len(d):
        n = struct.unpack_from("<I", d, i)[0]
        yield d[i + 4 : i + 4 + n]
        i += 4 + n


def keep(case):
    if "KEEP" in os.environ:
        Path(os.environ["KEEP"]).write_bytes(case)


def number(v):
    out = b""
    while v > 127:
        out += bytes([v & 127 | 128])
        v >>= 7
    return out + bytes([v])


def beyond():
    """Three frames, of which the first is as long as all notes behind that number. So the two after it, which are the same, stand in its bytes, and there are too few."""
    same = bytes(4)
    rest = same + bytes(100)
    notes = b"".join(map(number, [1, 8, 4, 0, 16, 16, 256, 0, 0, 16, 1, 3, 1, 0, 2 * len(rest)])) + rest
    return struct.pack("<IIQ", 768, len(notes), 1 << 40) + notes


def main(first, last, count, side=200):
    good = refused = size = colored = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            run(C, "make", seed, count, side, tmp / "cases")
            if seed == first:
                with open(tmp / "cases", "ab") as f:
                    f.write(beyond())
            run(C, "back", tmp / "cases", tmp / "c")
            run(RATTLE, tmp / "cases", tmp / "rattle")
            all_of_them = list(cases((tmp / "cases").read_bytes()))
            sizes = [n for n, _ in all_of_them]
            a, b, was = ((tmp / name).read_bytes() for name in ("c", "rattle", "cases.true"))
            wanted = pieces_of(was)
            for k, (x, y) in enumerate(zip(answers(a, sizes), answers(b, sizes))):
                if x != y:
                    part = next((i for i, (v, w) in enumerate(zip(x, y)) if v != w), min(len(x), len(y)))
                    keep(all_of_them[k][1])
                    sys.exit(f"seed {seed}, case {k}: answers of {len(x)} and {len(y)} bytes part at {part}\nC      {x[part : part + 40]!r}\nRattle {y[part : part + 40]!r}")
                true = next(wanted, x[5:])
                if true != x[5:] and not k & 1:
                    part = next((i for i, (v, w) in enumerate(zip(x[5:], true)) if v != w), min(len(x) - 5, len(true)))
                    keep(all_of_them[k][1])
                    sys.exit(f"seed {seed}, case {k}: a film without damage doesn't come back. Of {len(true)} bytes there are {len(x) - 5}, and {part} right ones in front")
                good += x[:1] == b"\1"
                refused += x[:1] != b"\1"
                size += len(x) - 1
                colored += x[:1] == b"\1" and all_of_them[k][1][16:17] == b"\5"
            if len(a) != len(b):
                sys.exit(f"seed {seed}: answers of another length")
    print(f"C and Rattle agree on {good + refused} films: {refused} refused, {good} restored to the same {size} bytes, and of these {colored} have colors that come from a smaller film")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:5]))
