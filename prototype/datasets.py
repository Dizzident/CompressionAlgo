"""The test data: up to the first MiB of each source, across many kinds of data.

Run fetch_corpus.py first. Synthetic data is generated here, deterministically.
"""

import csv
import hashlib
import io
import math
import random
import struct
import subprocess
import wave
import zipfile
from functools import cache
from pathlib import Path

import numpy as np

DOWNLOADS = Path(__file__).resolve().parent / "corpus" / "downloads"
SLICE = 1 << 20
CANTERBURY = "lean-zip-benchmark-c0a635509312a94642fe616f8a750cae8ead3052/corpora/canterbury/"


def silesia(name: str) -> bytes:
    with zipfile.ZipFile(DOWNLOADS / f"silesia-{name}.zip") as z:
        return z.read(name)


def canterbury(name: str) -> bytes:
    with zipfile.ZipFile(DOWNLOADS / "canterbury.zip") as z:
        return z.read(CANTERBURY + name)


def ecoli() -> bytes:
    lines = (DOWNLOADS / "ecoli.fasta").read_bytes().splitlines()
    return b"".join(line.strip().upper() for line in lines if not line.startswith(b">"))


def rgb(name: str) -> bytes:
    # ffmpeg only decodes the PNG into raw 8-bit RGB pixels, row by row.
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(DOWNLOADS / name), "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout


def audio(clips: list[str]) -> bytes:
    out = b""
    for clip in clips:
        with wave.open(str(DOWNLOADS / f"esc50-{clip}")) as w:
            out += w.readframes(w.getnframes())
    return out


@cache
def jena_rows() -> tuple[bytes, list[list[float]]]:
    with zipfile.ZipFile(DOWNLOADS / "jena_climate.csv.zip") as z:
        text = z.read("jena_climate_2009_2016.csv")
    rows = list(csv.reader(io.StringIO(text.decode())))[1:]
    return text, [[float(v) for v in row[1:]] for row in rows]


def jena_column_int16(col: int) -> bytes:
    return np.array([round(r[col] * 100) for r in jena_rows()[1]], "<i2").tobytes()


def jena_all_int32() -> bytes:
    return np.array([[round(v * 100) for v in r] for r in jena_rows()[1]], "<i4").tobytes()


def jena_pressure_float64() -> bytes:
    return np.array([r[0] for r in jena_rows()[1]], "<f8").tobytes()


# ---------------------------------------------------------------- synthetic
def hash_stream(n: int) -> bytes:
    """Cryptographically random bytes, SHA-256 in counter mode: no predictor here can predict them."""
    return b"".join(hashlib.sha256(i.to_bytes(8, "little")).digest() for i in range(-(-n // 32)))[:n]


def lcg32(n: int) -> bytes:
    x, out = 2024, np.empty(n // 4, np.uint32)
    for i in range(len(out)):
        out[i] = x
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF  # Numerical Recipes
    return out.tobytes()


def lfsr64(n: int) -> bytes:
    bits = np.zeros(8 * n, np.uint8)
    state = 0xACE1ACE1ACE1ACE1
    for i in range(64):
        bits[i] = (state >> i) & 1
    # x^64 + x^63 + x^61 + x^60 + 1, a maximal-length polynomial
    for i in range(64, len(bits)):
        bits[i] = bits[i - 64] ^ bits[i - 63] ^ bits[i - 61] ^ bits[i - 60]
    return np.packbits(bits, bitorder="little").tobytes()


def two_sines(n: int) -> bytes:
    t = np.arange(n // 2)
    return np.rint(12000 * np.sin(t * 0.013) + 7000 * np.sin(t * 0.0317 + 1)).astype("<i2").tobytes()


def noisy_sine(n: int) -> bytes:
    t = np.arange(n // 2)
    noise = np.random.default_rng(5).normal(0, 40, len(t))
    return np.rint(12000 * np.sin(t * 0.013) + noise).astype("<i2").tobytes()


def cubic(n: int) -> bytes:
    t = np.arange(n // 4, dtype=np.int64)
    return ((3 * t ** 3 - 50 * t ** 2 + 7 * t - 9) & 0xFFFFFFFF).astype("<u4").tobytes()


def timestamps(n: int) -> bytes:
    rng = np.random.default_rng(9)
    gaps = 1000 + rng.integers(-20, 21, n // 8)
    return (1_766_000_000_000 + np.cumsum(gaps)).astype("<i8").tobytes()


def oscillator(n: int) -> bytes:
    t = np.arange(n // 8) * 0.001
    return (np.exp(-0.05 * t) * np.cos(2 * math.pi * 3 * t) * 9.81).astype("<f8").tobytes()


# name: (kind, loader)
DATASETS = {
    "dickens": ("text: English", lambda: silesia("dickens")),
    "webster": ("text: dictionary", lambda: silesia("webster")),
    "reymont": ("document: PDF", lambda: silesia("reymont")),
    "xml": ("markup: XML", lambda: silesia("xml")),
    "samba": ("source code (tar)", lambda: silesia("samba")),
    "mozilla": ("executables (tar)", lambda: silesia("mozilla")),
    "ooffice": ("executable: DLL", lambda: silesia("ooffice")),
    "sum": ("executable: SPARC", lambda: canterbury("sum")),
    "nci": ("database: chemistry text", lambda: silesia("nci")),
    "osdb": ("database: MySQL binary", lambda: silesia("osdb")),
    "kennedy.xls": ("spreadsheet: Excel", lambda: canterbury("kennedy.xls")),
    "jena.csv": ("table: weather CSV", lambda: jena_rows()[0]),
    "x-ray": ("image: 12-bit X-ray", lambda: silesia("x-ray")),
    "mr": ("image: 16-bit MRI (DICOM)", lambda: silesia("mr")),
    "kodim23": ("image: RGB photo", lambda: rgb("kodim23.png")),
    "kodim01": ("image: RGB photo", lambda: rgb("kodim01.png")),
    "ptt5": ("image: 1-bit fax", lambda: canterbury("ptt5")),
    "audio-tonal": ("audio: bells, siren, birds", lambda: audio(["1-13571-A-46.wav", "1-31482-A-42.wav",
                                                                 "1-100038-A-14.wav"])),
    "audio-noisy": ("audio: rain, fire, sea", lambda: audio(["1-17367-A-10.wav", "1-17150-A-12.wav",
                                                             "1-28135-A-11.wav"])),
    "temperature": ("sensor: int16 series", lambda: jena_column_int16(1)),
    "weather-14ch": ("sensor: 14 int32 channels", jena_all_int32),
    "pressure-f64": ("floats: measured, f64", jena_pressure_float64),
    "sao": ("floats: star catalog", lambda: silesia("sao")),
    "oscillator-f64": ("floats: smooth formula, f64", lambda: oscillator(SLICE)),
    "timestamps": ("integers: int64 clock", lambda: timestamps(SLICE)),
    "ecoli": ("DNA: E. coli genome", ecoli),
    "dickens.zip": ("already compressed", lambda: (DOWNLOADS / "silesia-dickens.zip").read_bytes()),
    "random": ("random: SHA-256 stream", lambda: hash_stream(SLICE)),
    "mt19937": ("generator: Mersenne Twister", lambda: random.Random(42).randbytes(SLICE)),
    "lcg32": ("generator: LCG", lambda: lcg32(SLICE)),
    "lfsr64": ("generator: shift register", lambda: lfsr64(SLICE)),
    "two-sines": ("formula: 2 sines, int16", lambda: two_sines(SLICE)),
    "noisy-sine": ("formula: sine + noise, int16", lambda: noisy_sine(SLICE)),
    "cubic": ("formula: cubic, int32", lambda: cubic(SLICE)),
}


# Generated here rather than measured. They test ideas, but don't count toward the goal.
SYNTHETIC = {"random", "mt19937", "lcg32", "lfsr64", "two-sines", "noisy-sine", "cubic", "oscillator-f64",
             "timestamps"}


def load(name: str) -> bytes:
    return DATASETS[name][1]()[:SLICE]


if __name__ == "__main__":
    for name, (kind, _) in DATASETS.items():
        data = load(name)
        print(f"{name:16} {kind:30} {len(data):>9}  {struct.unpack('<8B', data[:8].ljust(8, b'?'))}")
