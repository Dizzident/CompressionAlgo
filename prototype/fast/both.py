"""Compares the two decoders of opened streams, the C engine's and the one in Rattle (engine/opened).

    bazel build //engine/restore                        # from the repository's root, once
    uv run python fast/both.py real                     # on the 25 datasets and the wide set
    uv run python fast/both.py made COUNT [SEED]        # on made-up streams

A debug build of the C engine dumps the notes and parts of each input that it opens, and engine/restore, a driver around engine/opened, puts the input together from them.
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import forge  # noqa: E402
import wide  # noqa: E402

RESTORE = HERE.parent.parent / "bazel-bin/engine/restore/restore"
DEBUG = HERE / "lib" / "fast-debug"


def build() -> None:
    subprocess.run(["cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-DFAST_SWITCHES", f"-I{HERE}/lib/libsais/include", "-w",
                    str(HERE / "fast.c"), str(HERE / "lib/libsais/src/libsais.c"), "-o", str(DEBUG), "-lzstd", "-lm"], check=True)


def compare(data: bytes) -> tuple[int, str] | None:
    """How many streams were opened and what went wrong, or None if there are none."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "in").write_bytes(data)
        c = subprocess.run([DEBUG, "c", f"{d}/in", f"{d}/packed"], capture_output=True, text=True, timeout=100,
                           env=dict(os.environ, OMP_NUM_THREADS="1", FAST_DUMP=f"{d}/x"))
        line = next((words for words in map(str.split, c.stdout.splitlines()) if words[:2] == ["opened", "0"]), None)
        if c.returncode or not line:
            return (0, f"the C engine: exit {c.returncode}") if c.returncode else None
        r = subprocess.run([RESTORE, f"{d}/x0", line[2], line[3], f"{d}/back"], capture_output=True, text=True, timeout=100)
        if r.returncode:
            return int(line[3]), f"exit {r.returncode} {r.stderr[-300:]}"
        return int(line[3]), "" if Path(d, "back").read_bytes() == data else "other bytes"


def main() -> None:
    build()
    if sys.argv[1] == "real":
        jobs = {n: wide.place(n).read_bytes for n in wide.names() + wide.old_names()}
    else:
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        jobs = {k: (lambda k=k: forge.deflated(np.random.default_rng([seed, k]), 6000)) for k in range(int(sys.argv[2]))}
    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(lambda make: compare(make()), jobs.values())))
    opened = {n: g for n, g in got.items() if g}
    wrong = {n: g[1] for n, g in opened.items() if g[1]}
    print(f"{len(jobs)} inputs, {len(opened)} with streams, {sum(g[0] for g in opened.values())} streams, {len(wrong)} differ")
    for n, why in wrong.items():
        print(f"  {n}: {why}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
