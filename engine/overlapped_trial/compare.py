"""compare.py FROM TO COUNT: makes COUNT sounds for each seed from FROM to TO, as a lossy codec might have left them (coded.c), packs each with engine/fast and with C, and restores each with both. All have
to come back. Prints how many bytes they take, and for how many each program has taken the blocks of the codec. RATTLE and C may name programs that are there already, FAST is the folder of another version
of the C code, and TMPDIR says where the files go. The sounds that take over 1% more than with C are listed with SAY=1."""

import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/fast/fast")


def build(source, to):
    sais = ROOT / "prototype/fast/lib/libsais"
    subprocess.run(["nice", "cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}", f"-I{ROOT}/engine/pieces", f"-I{sais}/include", "-w", source, sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"],
                   check=True)


def number(d, at):
    value = shift = 0
    while True:
        value |= (d[at] & 127) << shift
        shift += 7
        at += 1
        if d[at - 1] < 128:
            return value, at


def blocks(d):
    """Whether a packed sound is held as the blocks of a codec: a table (path 2) whose first number, how many bytes a value has, is 0."""
    _, at = number(d, 4)
    path, at = number(d, at + 4)
    return path == 2 and d[at] == 0


def main():
    first, last, count = map(int, sys.argv[1:4])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/fast"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    folder = Path(tempfile.mkdtemp())
    coded, c = folder / "coded", Path(os.environ.get("C") or folder / "c")
    build(Path(__file__).parent / "coded.c", coded)
    if not c.exists():
        build(FAST / "fast.c", c)
    here = dict(os.environ, OMP_NUM_THREADS="1")
    raw, sums, found = 0, [0, 0], Counter()
    for seed in range(first, last + 1):
        subprocess.run([coded, str(seed), str(count), folder], check=True)
        for k in range(count):
            name = folder / f"coded_{seed}_{k}"
            d, sizes, held = name.read_bytes(), [], []
            for who in (RATTLE, c):
                p = subprocess.run([who, "c", name, folder / "packed"], capture_output=True, env=here)
                assert p.returncode == 0, (seed, k, str(who), p.stderr[-500:], str(folder))
                packed = (folder / "packed").read_bytes()
                sizes.append(len(packed))
                held.append(blocks(packed))
                for back in (RATTLE, c):
                    (folder / "back").unlink(missing_ok=True)
                    p = subprocess.run([back, "d", folder / "packed", folder / "back"], capture_output=True, env=here)
                    assert p.returncode == 0 and (folder / "back").read_bytes() == d, (seed, k, f"packed by {who}, not restored by {back}", p.stderr[-500:], str(folder))
            raw += len(d)
            sums = [a + b for a, b in zip(sums, sizes)]
            found[{(True, True): "both", (True, False): "only here", (False, True): "only C", (False, False): "none"}[tuple(held)]] += 1
            if os.environ.get("SAY") and sizes[0] > sizes[1] * 1.01 + 20:
                print(f"seed {seed}, sound {k}: {len(d)} bytes to {sizes[0]}, by C {sizes[1]}")
            name.unlink()
    shutil.rmtree(folder)
    print(f"seeds {first} to {last}: {(last - first + 1) * count} sounds of {raw} bytes all came back from both. They take {sums[0]}, and {sums[1]} by C. As the blocks of a codec, by:", dict(found))


if __name__ == "__main__":
    main()
