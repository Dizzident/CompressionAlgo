"""Compares the application in Rattle (engine/app) with the Python engine: it has to restore what Python packed.

    bazel build //engine/app                                # from the repository's root
    uv run python port.py [--size BYTES] [--whole]

Each of the 34 datasets is packed with each model that is ported, by each back end in turn, from a piece of its middle. `--whole` packs whole
datasets as the engine would, with every model, and counts how many need one that isn't ported.
"""

import argparse
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import datasets
from engine import codec
from engine.models import BY_ID

APP = Path(__file__).resolve().parent.parent / "bazel-bin/engine/app/app"
PORTED = (1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 16)


def restored(blob: bytes) -> tuple[int, bytes, str]:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "packed").write_bytes(blob)
        r = subprocess.run([APP, "d", f"{d}/packed", f"{d}/out"], capture_output=True, text=True, timeout=600)
        return r.returncode, Path(d, "out").read_bytes() if r.returncode == 0 else b"", r.stderr.strip()[-200:]


def blobs(name: str, size: int, whole: bool):
    data = datasets.load(name)
    if whole:
        yield name, data, codec.compress(data)
        return
    middle = max(0, len(data) // 2 - size // 2)
    data = data[middle:middle + size]
    for model in PORTED:
        for group in codec.candidates(data, [BY_ID[model]], keep=1).values():
            for back in codec.ALL_BACKENDS:
                group[0].coded = []
                group[0].code((codec.STORE, back))
                if all(back in c or i in group[0].model.coded_streams for i, c in enumerate(group[0].coded)):
                    yield f"{name}, {BY_ID[model].name}, {codec.BACKEND_NAMES[back]}", data, group[0].blob(len(data), (back,))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=40000)
    p.add_argument("--whole", action="store_true")
    a = p.parse_args()

    def one(name: str) -> list[tuple[str, str]]:
        out = []
        for what, data, blob in blobs(name, a.size, a.whole):
            code, back, said = restored(blob)
            out.append((what, "same" if back == data and code == 0 else said if code == 3 else f"exit {code} {said}"))
        return out

    with ThreadPoolExecutor(4) as pool:
        rows = [r for part in pool.map(one, datasets.DATASETS) for r in part]
    print(f"{len(rows)} blobs, {sum(r[1] == 'same' for r in rows)} restored to the same bytes")
    if not a.whole:
        print("  " + ", ".join(f"{model} {count}" for model, count in Counter(r[0].split(", ")[1] for r in rows).items()))
    for why, count in Counter(r[1].split(" needs ")[-1] for r in rows if r[1] != "same").most_common():
        print(f"  {count} x {why}, first {next(r[0] for r in rows if r[1].endswith(why))}")


if __name__ == "__main__":
    main()
