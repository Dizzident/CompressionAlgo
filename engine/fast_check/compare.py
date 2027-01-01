"""compare.py C_PROGRAM [SEED [FILE...]]: tests `fast_check` with files that the C program packs, five made-up ones and those that are named.

The original has to pass, whether what was packed is one file or in parts. Changed originals (a byte, the length, all of it) have to give the exit code 4, and what can't be
read 5. A packed file that was damaged, cut or made longer may pass just when the C program restores the original from it too, and otherwise has to give 1 or 3.
Nothing may be written. Stops with 1 if anything went otherwise.

Build it with `bazel build //engine/fast_check`, or name another program in RATTLE. Set TMPDIR if /tmp is small: one of the made-up files has 80 MiB."""

import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATTLE = os.environ.get("RATTLE") or str(ROOT / "bazel-bin/engine/fast_check/fast_check")
C = sys.argv[1]
r = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
tried = bad = 0


def run(*args, threads=4):
    return subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))


def state(folder):
    return {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in Path(folder).iterdir()}


def expect(what, codes, *args):
    """fast_check has to end with one of these codes, and to leave the folder as it is."""
    global tried, bad
    before = state(".")
    p = run(RATTLE, *args, threads=1 + tried % 4)  # so many blocks at once
    fine = p.returncode in codes and state(".") == before
    tried, bad = tried + 1, bad + (not fine)
    print("  " if fine else "BAD", what, "->", p.returncode, p.stderr.strip()[:300])


def harmed(what, packed):
    """What is packed was damaged, in a way that needn't matter: some bytes at the end say nothing."""
    Path("again").unlink(missing_ok=True)
    p = run(C, "d", packed, "again")
    same = p.returncode == 0 and Path("again").exists() and Path("again").read_bytes() == Path("file").read_bytes()
    Path("again").unlink(missing_ok=True)
    expect(what + (", which C restores" if same else ""), [0] if same else [1, 3], packed, "file")


def other(what, data):
    Path("other").write_bytes(data)
    expect(what, [4], "packed", "other")


def one(name, data):
    print(name, len(data))
    Path("file").write_bytes(data)
    p = run(C, "c", "file", "packed")
    if p.returncode:
        raise SystemExit(f"C can't pack {name}: {p.stderr}")
    packed = Path("packed").read_bytes()
    expect("the same", [0], "packed", "file")
    if data:
        for at in sorted({0, len(data) // 2, r.randrange(len(data)), len(data) - 1}):
            other(f"byte {at} changed", data[:at] + bytes([data[at] ^ 1 << r.randrange(8)]) + data[at + 1 :])
        other("the last byte gone", data[:-1])
        other("half of it", data[: len(data) // 2])
        other("empty", b"")
        other("twice", data + data)
    other("one byte more", data + b"\0")
    for i in range(10):
        q = bytearray(packed)
        at = min(i, len(q) - 1) if i < 5 else r.randrange(len(q))
        q[at] ^= 1 << r.randrange(8)
        Path("harmed").write_bytes(q)
        harmed(f"packed byte {at} of {len(q)} changed", "harmed")
    for at in sorted({0, 3, len(packed) // 2, len(packed) - 1}):
        Path("harmed").write_bytes(packed[:at])
        harmed(f"packed file cut to {at} bytes", "harmed")
    Path("harmed").write_bytes(packed + b"\0")
    harmed("packed file one byte longer", "harmed")
    each = max(1, len(packed) // 3)
    parts = [packed[i : i + each] for i in range(0, len(packed), each)]
    for k, p in enumerate(parts, 1):
        Path(f"parts.{k:03}").write_bytes(p)
    expect("in parts", [0], "parts", "file")
    expect("in parts, by the first", [0], "parts.001", "file")
    os.rename("parts.002", "away")
    expect("a part missing", [5], "parts", "file")
    os.rename("away", "parts.002")
    os.remove(f"parts.{len(parts):03}")
    harmed("the last part missing", "parts")
    for p in Path(".").glob("parts.*"):
        p.unlink()


named = [Path(f).resolve() for f in sys.argv[3:]]
C, RATTLE = os.path.abspath(C), os.path.abspath(RATTLE)
with tempfile.TemporaryDirectory() as t:
    os.chdir(t)
    one("nothing", b"")
    one("one byte", b"a")
    one("words", b" ".join(r.choice([b"some", b"words", b"in", b"any", b"order"]) for _ in range(30000)))
    one("noise", r.randbytes(100000))
    some = [r.randbytes(1 << 20) for _ in range(5)]
    one("several blocks with copies from earlier ones", b"".join(some + [r.choice(some) for _ in range(75)]))
    for f in named:
        one(f.name, f.read_bytes())
    print("other calls")
    expect("no packed file", [5], "none", "file")
    expect("no original", [5], "packed", "none")
    expect("a folder as the original", [5], "packed", ".")
    expect("a folder as the packed file", [5], ".", "file")
    if os.geteuid():
        os.chmod("file", 0)
        expect("may not be read", [5], "packed", "file")
        os.chmod("file", 0o600)
    expect("one name", [2], "packed")
    expect("no name", [2])
    expect("its version", [0], "--version")
    expect("the other way round", [1, 3], "file", "packed")
    os.chdir("/")
print(tried, "tried,", bad, "went wrong")
sys.exit(bad > 0)
