"""Checks that tuning on the benchmark carries over, on files the benchmark does not contain.

    uv run python heldout.py

Three Kodak photos against JPEG XL, and the Canterbury files outside the benchmark against xz, zstd,
brotli and 7-Zip's PPMd. Every one of our blobs is decoded and compared.
"""

import lzma
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import DOWNLOADS, rgb
from engine import compress, decompress
from specialists import jxl, run_size

PHOTOS = ["kodim02", "kodim03", "kodim05"]
TEXTS = ["alice29.txt", "asyoulik.txt", "cp.html", "fields.c", "grammar.lsp", "lcet10.txt", "plrabn12.txt",
         "xargs.1"]


def canterbury(name: str) -> bytes:
    with zipfile.ZipFile(DOWNLOADS / "canterbury.zip") as z:
        return z.read(next(n for n in z.namelist() if n.endswith("corpora/canterbury/" + name)))


def measure(name: str) -> tuple[str, int, int, str, int]:
    photo = name in PHOTOS
    data = rgb(f"{name}.png")[:1 << 20] if photo else canterbury(name)
    blob = compress(data)
    assert decompress(blob) == data, name
    tools = {}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        if photo:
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
    size, tool = min((v, k) for k, v in tools.items() if v)
    return name, len(data), len(blob), tool, size


def main() -> None:
    with ProcessPoolExecutor(8) as pool:
        for name, n, ours, tool, size in pool.map(measure, PHOTOS + TEXTS):
            print(f"{name:14} {n:>9,}  ours {ours:>9,}  best {tool:10} {size:>9,}  {100 * (ours - size) / size:+.1f}%")


if __name__ == "__main__":
    main()
