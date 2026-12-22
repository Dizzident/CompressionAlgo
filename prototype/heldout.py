"""Checks that tuning on the benchmark carries over, on data the benchmark does not contain.

    uv run python heldout.py

- three Kodak photos, against JPEG XL;
- the Canterbury files outside the benchmark;
- the second MiB of each Silesia file, whose first MiB is in the benchmark.

The general tools are xz, zstd, brotli and 7-Zip's PPMd. Every one of our blobs is decoded and
compared.
"""

import lzma
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import SLICE, canterbury, rgb, silesia
from engine import compress, decompress
from specialists import jxl, run_size

PHOTOS = ["kodim02", "kodim03", "kodim05"]
TEXTS = ["alice29.txt", "asyoulik.txt", "cp.html", "fields.c", "grammar.lsp", "lcet10.txt", "plrabn12.txt",
         "xargs.1"]
SILESIA = ["dickens", "webster", "reymont", "xml", "samba", "mozilla", "ooffice", "nci", "osdb", "x-ray", "mr",
           "sao"]
# Images in the second MiB, as (width, channels, bytes per sample, start of the first whole row).
SILESIA_IMAGES = {"mr": (512, 1, 2, (9092 - SLICE) % 1024), "x-ray": (1900, 1, 2, (-SLICE) % 3800)}


def load(case: str) -> bytes:
    kind, name = case.split(":")
    if kind == "photo":
        return rgb(f"{name}.png")[:SLICE]
    if kind == "canterbury":
        return canterbury(name)
    return silesia(name)[SLICE:2 * SLICE]


def measure(case: str) -> tuple[str, int, int, str, int]:
    kind, name = case.split(":")
    data = load(case)
    blob = compress(data)
    assert decompress(blob) == data, case
    tools = {}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        if kind == "photo":
            tools["JPEG XL"] = jxl(data, 768, 3, 1, tmp)
        else:
            src = tmp / "in.bin"
            src.write_bytes(data)
            tools["xz"] = len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
            tools["zstd -22"] = run_size(["zstd", "--ultra", "-22", "-q", "-c", str(src)])
            tools["brotli 11"] = run_size(["brotli", "-q", "11", "-w", "24", "-c", str(src)])
            if shutil.which("7z"):
                archive = tmp / "out.7z"
                subprocess.run(["7z", "a", "-t7z", "-m0=PPMd:mem=1g:o=32", "-mx=9", str(archive), str(src)],
                               check=True, capture_output=True)
                tools["7z PPMd"] = archive.stat().st_size
            if kind == "silesia" and name in SILESIA_IMAGES:
                *layout, start = SILESIA_IMAGES[name]
                pixels = jxl(data[start:], *layout, tmp)
                if pixels is not None:
                    tools["JPEG XL"] = pixels + len(lzma.compress(data[:start], preset=9 | lzma.PRESET_EXTREME))
    size, tool = min((v, k) for k, v in tools.items() if v)
    return case, len(data), len(blob), tool, size


def main() -> None:
    cases = ([f"photo:{n}" for n in PHOTOS] + [f"canterbury:{n}" for n in TEXTS] +
             [f"silesia:{n}" for n in SILESIA])
    met = 0
    with ProcessPoolExecutor(10) as pool:
        for case, n, ours, tool, size in pool.map(measure, cases):
            margin = 100 * (ours - size) / size
            met += margin <= 0.5
            print(f"{case:22} {n:>9,}  ours {ours:>9,}  best {tool:10} {size:>9,}  {margin:+.1f}%", flush=True)
    print(f"Within 0.5% of the best tool, or better: {met} of {len(cases)}.")


if __name__ == "__main__":
    main()
