"""Compares the application in Rattle (engine/app) with the Python engine: each has to restore what the other packed.

    bazel build //engine/app //engine/trial                 # from the repository's root
    uv run python port.py [--pack] [--size BYTES] [--whole]

Each of the 34 datasets is packed with each predictor that is ported, by each back end in turn, from a piece of its middle. `--whole` packs whole
datasets as the engine would, with every predictor, and counts how many need one that isn't ported. `--pack` goes the other way: the application
packs each piece in every way that it has, or whole datasets in the one that it picks, and Python restores them.
"""

import argparse
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import datasets
from engine import codec
from engine.predictors import BY_ID

APP = Path(__file__).resolve().parent.parent / "bazel-bin/engine/app/app"
TRIAL = APP.parent.parent / "trial/trial"
PORTED = (1, 2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18)


def restored(blob: bytes) -> tuple[int, bytes, str]:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "packed").write_bytes(blob)
        r = subprocess.run([APP if blob[0] & codec.CHECKED else TRIAL, "d", f"{d}/packed", f"{d}/out"], capture_output=True, text=True, timeout=600)
        return r.returncode, Path(d, "out").read_bytes() if r.returncode == 0 else b"", r.stderr.strip()[-200:]


def blobs(name: str, size: int, whole: bool):
    data = datasets.load(name)
    if whole:
        yield name, data, codec.compress(data)
        return
    middle = max(0, len(data) // 2 - size // 2)
    data = data[middle:middle + size]
    for predictor in PORTED:
        for group in codec.candidates(data, [BY_ID[predictor]], keep=1).values():
            for back in codec.ALL_BACKENDS:
                group[0].coded = []
                group[0].code((codec.STORE, back))
                if all(back in c or i in group[0].predictor.coded_streams for i, c in enumerate(group[0].coded)):
                    yield f"{name}, {BY_ID[predictor].name}, {codec.BACKEND_NAMES[back]}", data, group[0].blob(len(data), (back,))


def restored_here(blob: bytes, data: bytes) -> str:
    try:
        return "same" if codec.decompress(blob) == data else "other bytes"
    except Exception as e:  # whatever it stumbles over, the blob is wrong
        return repr(e)[:80]


def packed(name: str, data: bytes, whole: bool) -> list[tuple[str, str]]:
    """What the application makes of the data, restored by Python: in every way it has, or for `whole` in the one that it picks."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "data").write_bytes(data)
        Path(d, "out").mkdir()
        said = subprocess.run([APP, "c", f"{d}/data", f"{d}/out/0"] if whole else [TRIAL, f"{d}/data", f"{d}/out"],
                              capture_output=True, text=True, timeout=900)
        if said.returncode or said.stderr:
            return [(f"{name}, packing", f"exit {said.returncode} {said.stderr.strip()[:200]}")]
        blobs = [Path(d, "out", str(i)).read_bytes() for i in range(len(list(Path(d, "out").iterdir())))]
    return [(f"{name}, {BY_ID[b[0] & 127].name if b[0] & 127 else 'stored'}", restored_here(b, data)) for b in blobs]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=40000)
    p.add_argument("--whole", action="store_true")
    p.add_argument("--pack", action="store_true", help="the other way around: the application packs, and Python restores")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()

    def one(name: str) -> list[tuple[str, str]]:
        out = []
        if a.pack:
            data = datasets.load(name)
            middle = max(0, len(data) // 2 - a.size // 2)
            return packed(name, data if a.whole else data[middle:middle + a.size], a.whole)
        for what, data, blob in blobs(name, a.size, a.whole):
            code, back, said = restored(blob)
            out.append((what, "same" if back == data and code == 0 else said if code == 3 else f"exit {code} {said}"))
        return out

    with ThreadPoolExecutor(a.j) as pool:
        rows = [r for part in pool.map(one, datasets.DATASETS) for r in part]
    print(f"{len(rows)} blobs, {sum(r[1] == 'same' for r in rows)} restored to the same bytes")
    if a.pack or not a.whole:
        print("  " + ", ".join(f"{predictor} {count}" for predictor, count in Counter(r[0].split(", ")[1] for r in rows).items()))
    for why, count in Counter(r[1].split(" needs ")[-1] for r in rows if r[1] != "same").most_common():
        print(f"  {count} x {why}, first {next(r[0] for r in rows if r[1].endswith(why))}")


if __name__ == "__main__":
    main()
