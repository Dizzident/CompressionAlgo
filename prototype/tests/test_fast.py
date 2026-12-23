"""The fast engine in fast/fast.c must give back exactly what it was given, on every path it has.

It is built once for the session. The test is skipped if libsais hasn't been fetched (fast/fetch.sh)
or the C compiler or libzstd is missing.
"""

import math
import os
import random
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

FAST = Path(__file__).resolve().parent.parent / "fast"


def build(out, *flags):
    if not (FAST / "lib/libsais/src/libsais.c").exists() or not shutil.which("cc"):
        pytest.skip("libsais not fetched (fast/fetch.sh) or no C compiler")
    cmd = ["cc", "-O2", *flags, "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}/lib/libsais/include",
           "-Wno-unknown-pragmas", str(FAST / "fast.c"), str(FAST / "lib/libsais/src/libsais.c"), "-o", str(out),
           "-lzstd", "-lm"]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode:
        pytest.skip("could not build the fast engine: " + built.stderr[-500:])
    return out


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    return build(tmp_path_factory.mktemp("fast") / "fast", "-march=native")


@pytest.fixture(scope="session")
def plain_binary(tmp_path_factory):
    """Without the vector code, for an older processor, and without fused multiply-add: it must round alike."""
    return build(tmp_path_factory.mktemp("plain") / "fast", "-march=x86-64-v3", "-ffp-contract=off", "-DDC_PLAIN")


def text(n: int) -> bytes:
    rng = random.Random(7)
    words = ["the", "of", "and", "compression", "engine", "record", "Grid", "value", "x86", "data"]
    out = []
    while sum(map(len, out)) < n:
        out.append(" ".join(rng.choice(words) for _ in range(rng.randint(3, 12))) + ".\n")
    return "".join(out).encode()[:n]


def csv_numbers(rows: int) -> bytes:
    rng = random.Random(3)
    lines, t, p = ['"time","p (mbar)","T (degC)","rh (%)","m**3"'], 0, 990.0
    for i in range(rows):
        t += 10
        p += rng.gauss(0, 0.05)
        temp = 5 + 10 * math.sin(i / 50) + rng.gauss(0, 0.2)
        lines.append(f"01.01.2009 {t // 3600 % 24:02d}:{t // 60 % 60:02d}:00,{p:.2f},{temp:.2f},{rng.randint(20, 100)},"
                     f"{-0.0 if i % 97 == 0 else rng.random():.3f}")
    lines.append("a line without numbers, and 1.2.3, -0, 007, 12345678901234")
    return "\n".join(lines).encode()


def sine16(n: int) -> bytes:
    return struct.pack(f"<{n}h", *(round(9000 * math.sin(i * 0.01) + 3000 * math.sin(i * 0.137)) for i in range(n)))


def channels32(n: int, c: int) -> bytes:
    rng = np.random.default_rng(5)
    base = np.cumsum(rng.normal(0, 30, n)).astype(np.int64)
    cols = [base * (k + 1) // 2 + rng.integers(-20, 20, n) for k in range(c)]
    return np.stack(cols, 1).astype("<i4").tobytes()


def image_rgb(w: int, h: int) -> bytes:
    """Smooth shapes and a little noise, like a photograph."""
    rng = np.random.default_rng(4)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    base = 100 + 60 * np.sin(x / 37) * np.cos(y / 23) + 0.2 * x
    rgb = np.stack([base, base * 0.8 + 30 * np.sin(y / 11), 255 - base], axis=-1) + rng.normal(0, 2, (h, w, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8).tobytes()


def decimals(n: int, size: int) -> bytes:
    rng = random.Random(11)
    v = [round(1000 + i * 0.01 + rng.gauss(0, 0.5), 2) for i in range(n)]
    for i in rng.sample(range(n), n // 200):
        v[i] = rng.choice([float("nan"), -0.0, math.pi * i, 1e300 if size == 8 else 1e30, float("inf"), 0.1 + 0.2])
    return struct.pack(f"<{n}{'d' if size == 8 else 'f'}", *v) + b"tail"


def records(n: int) -> bytes:
    rng = random.Random(2)
    out = bytearray()
    for i in range(n):
        out += struct.pack("<HIB", i % 65536, 100000 + i * 3, rng.randint(0, 3)) + b"REC"
    return bytes(out)


def star_records(n: int) -> bytes:
    """Records of 28 bytes, like a star catalog: two doubles whose low bytes are noise, then small
    fields that change slowly."""
    rng = random.Random(6)
    out, ra, dec, mag = bytearray(), 0.0, 0.3, 500
    for i in range(n):
        ra += rng.random() * 1e-4
        dec += rng.gauss(0, 1e-3)
        mag = max(0, min(1500, mag + rng.randint(-40, 40)))
        out += struct.pack("<ddHHfI", ra, dec, mag, i % 7, round(rng.gauss(0, 0.01), 3), 0x2524 + (i % 3))
    return bytes(out)


def byte_runs(n: int) -> bytes:
    """Runs of every byte value, in an order that repeats with changes: many symbols, high ranks."""
    rng = random.Random(5)
    order = list(range(256))
    out = bytearray()
    while len(out) < n:
        if rng.random() < 0.3:
            i, j = rng.randrange(256), rng.randrange(256)
            order[i], order[j] = order[j], order[i]
        for b in order[: rng.randint(1, 256)]:
            out += bytes([b]) * rng.choice((1, 1, 2, 3, 70))
    return bytes(out[:n])


CASES = {
    "empty": b"",
    "one byte": b"x",
    "small": b"abcabcabc" * 50,
    "text": text(300_000),
    "csv numbers": csv_numbers(6000),
    "audio-like": sine16(200_000),
    "related channels": channels32(20_000, 6),
    "rgb image": image_rgb(400, 300),
    "float64 decimals": decimals(60_000, 8),
    "float32 decimals": decimals(60_000, 4),
    "records": records(40_000),
    "star records": star_records(30_000),
    "random": random.Random(9).randbytes(200_000),
    "random, twice": random.Random(8).randbytes(150_000) * 2,
    "one value": b"\0" * 100_000,
    "every byte in runs": byte_runs(300_000),
}


# ---------------------------------------------------------------- data with a hidden origin
# Each of these was made by a process that the engine finds and undoes. The second number is the most
# that the packed size may be, as a part of the data: without the undoing it would be far more.
def hidden_colors(w: int, h: int) -> bytes:
    """RGB rounded from whole numbers of luma and chroma, with some pixels clipped."""
    rng = np.random.default_rng(12)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    luma = np.round(120 + 70 * np.sin(x / 41) * np.cos(y / 29) + rng.normal(0, 2, (h, w)))
    cb = np.round(20 * np.sin(x / 60 + y / 90) + rng.normal(0, 0.7, (h, w)))
    cr = np.round(25 * np.cos(x / 80 - y / 70) + rng.normal(0, 0.7, (h, w)))
    rgb = np.stack([luma + 1.402 * cr, luma - 0.344136 * cb - 0.714136 * cr, luma + 1.772 * cb], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).tobytes()


def hidden_spectra(blocks: int) -> bytes:
    """Sound made of overlapping blocks, each the transform of whole numbers times a smooth curve."""
    m = 1024
    rng = np.random.default_rng(13)
    n, k = np.arange(m), np.arange(m)
    window = np.sin(np.pi / 2 * np.sin(np.pi * (n + 0.5) / (2 * m)) ** 2)
    level = np.interp(k, [0, 100, 500, 1024], [115, 100, 88, 82]).astype(int)
    step = 32768 * np.sqrt(m / 2) * 10 ** (7 * (level - 255) / 256)
    basis = np.sqrt(2 / m) * np.cos(np.pi / m * np.outer(n + 0.5, k + 0.5))
    out = np.zeros((blocks + 1) * m)
    for b in range(blocks):
        q = np.round(rng.laplace(0, np.where(k < 500, 2.5 * np.exp(-k / 200), 0)))
        v = basis @ (q * step)
        half = m // 2
        rising = np.concatenate([v[half:], -v[: half - 1 : -1]])
        falling = np.concatenate([-v[half - 1 :: -1], -v[:half]])
        out[b * m : (b + 1) * m] += rising * window
        out[(b + 1) * m : (b + 2) * m] += falling * window[::-1]
    return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()


def computed_columns(rows: int) -> bytes:
    """Two measured columns and three that were computed from them, as 32-bit floats of two places."""
    rng = np.random.default_rng(14)
    a = np.round(10 + 8 * np.sin(np.arange(rows) / 300) + np.cumsum(rng.normal(0, 0.05, rows)), 2)
    b = np.round(60 + 20 * np.cos(np.arange(rows) / 170) + rng.normal(0, 1.5, rows), 2)
    c = np.round(6.1 * np.exp(0.06 * a), 2)
    d = np.round(c * b / 100, 2)
    return np.stack([a, b, c, d, np.round(c - d, 2)], 1).astype("<f4").tobytes()


def with_gaps(n: int) -> bytes:
    """Three sensors of few steps, scaled up: most values never occur."""
    rng = np.random.default_rng(15)
    raw = np.cumsum(np.round(rng.normal(0, 60, (n, 3))).astype(int), 0) % [1500, 1700, 1900]
    return np.round(raw * 137.37).astype("<i4").tobytes()


def deflate(data: bytes, level: int, wbits: int = -15, mem: int = 8, strategy: int = 0, flush: int = 0) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, wbits, mem, strategy)
    if not flush:
        return c.compress(data) + c.flush()
    return b"".join(c.compress(data[i : i + flush]) + c.flush(zlib.Z_SYNC_FLUSH) for i in range(0, len(data), flush)) + c.flush()


def archive(levels, **how) -> bytes:
    """Files deflated one by one, with a little between them."""
    out = bytearray(b"not a known header")
    for i, level in enumerate(levels):
        body = CASES["text"][i * 9000 : i * 9000 + 30_000 + 1000 * i] + CASES["csv numbers"][i * 5000 : i * 5000 + 20_000]
        out += b"name%03d" % i + struct.pack("<I", len(body)) + deflate(body, level, **how) + struct.pack("<I", zlib.crc32(body))
    return bytes(out)


def lzw(pixels: bytes, bits: int, block: int, fresh: int, spare: bool) -> bytes:
    """LZW as small pictures have it: the symbol size, blocks with their lengths, and a 0."""
    clear, acc, fill, data = 1 << bits, 0, 0, bytearray()

    def put(code, width):
        nonlocal acc, fill
        acc |= code << fill
        fill += width
        while fill >= 8:
            data.append(acc & 255)
            acc >>= 8
            fill -= 8

    table, width, size, codes = {}, bits + 1, clear + 2, 0
    put(clear, width)
    prefix = pixels[:1]
    code = lambda p: p[0] if len(p) == 1 else table[p]
    for i in range(1, len(pixels) + 1):
        grown = prefix + pixels[i : i + 1]
        if i < len(pixels) and grown in table:
            prefix = grown
            continue
        put(code(prefix), width)
        codes += 1
        if size == 1 << width and width < 12:
            width += 1
        if i == len(pixels):
            break
        if size < 4096:
            table[grown] = size
        if size <= 4096:
            size += 1
        prefix = pixels[i : i + 1]
        if codes == fresh:
            put(clear, width)
            table, width, size, codes = {}, bits + 1, clear + 2, 0
    put(clear + 1, width)
    if fill:
        data.append(acc & 255)
    if spare:
        data.append(0)
    blocks = b"".join(bytes([len(data[i : i + block])]) + data[i : i + block] for i in range(0, len(data), block))
    return bytes([bits]) + blocks + b"\0"


def pictures() -> bytes:
    rng = np.random.default_rng(16)
    out = bytearray()
    for i, (block, fresh, spare) in enumerate([(255, 3839, False), (254, 3837, True), (255, 100, False), (200, 10**9, True)]):
        y, x = np.mgrid[0:120, 0:200]
        px = ((x // 9 + y // 7 + rng.integers(0, 2, x.shape)) % 40).astype(np.uint8).tobytes()
        out += b"picture %d," % i + lzw(px, 6 + i % 3, block, fresh, spare) + b";"
    return bytes(out)


def relative_fields(n: int, mark: int, size: int, order: str) -> bytes:
    """Noise with fields that say how far away one of a few places is, each after the byte `mark`."""
    rng = random.Random(17)
    targets = [rng.randrange(n * 12) for _ in range(150)]
    out = bytearray()
    for _ in range(n):
        out += bytes(rng.choices(range(0x40, 0x60), k=rng.randint(3, 9)))
        out.append(mark)
        out += ((rng.choice(targets) - len(out)) % (1 << 8 * size)).to_bytes(size, order)
    return bytes(out)


CASES["relative fields"] = relative_fields(20_000, 0xC3, 4, "little")
CASES["relative fields, high byte first"] = relative_fields(20_000, 0x11, 4, "big")
def spaced_lines(n: int) -> bytes:
    """Words with the space between them written as a number, the same all along a line."""
    rng = random.Random(18)
    words = ["".join(rng.choices("etaoinshrdlucmfw", k=rng.randint(2, 7))) for _ in range(2000)]
    out = []
    for i in range(n):
        gap = rng.randint(2000, 4800)
        out.append("[" + "".join(f"({rng.choice(words)}){-gap}" for _ in range(rng.randint(8, 16))) + "]TJ")
    return "\n".join(out).encode()


def number_table(n: int) -> bytes:
    """Rows of numbers that change little from one to the next, with -0, 007 and long ones among them."""
    rng = random.Random(19)
    x, y, out = 5000, 90000, []
    for i in range(n):
        x += rng.randint(-3, 3)
        y += rng.randint(-20, 20)
        odd = rng.choice(["-0", "007", "-0.00", "123456789012345", "1.2.3", "."]) if i % 50 == 0 else str(i % 7)
        out.append(f"{x // 100}.{x % 100:02d}  {y // 1000}.{y % 1000:03d} {odd}")
    return "\n".join(out).encode()


CASES["spaced lines"] = spaced_lines(3000)
CASES["number table"] = number_table(9000)
def chained(n: int, order: str, width: int, pad: int, seed: int = 20) -> bytes:
    """Records of a made-up format: a kind, the length, numbers, strings of few and of many values."""
    rng = random.Random(seed)
    names = [("".join(rng.choices("ABCDEFGHJKLMNP", k=rng.randint(4, 24)))).encode() for _ in range(60)]
    out = bytearray()
    for i in range(n):
        pick = rng.randrange(60)
        note = "".join(rng.choices("abcdefghij klm", k=rng.randint(3, 20))).encode()
        body = struct.pack("<IiHB", rng.getrandbits(32), math.floor(rng.randrange(50000) * 777.123 + 0.5), pick * 7, i % 5)
        body += bytes([len(names[pick])]) + names[pick] + bytes([len(note)]) + note
        kind = 0x51
        if i % 211 == 5:
            kind, body = 0x07, rng.randbytes(rng.randint(0, 40))
        rec = bytes([kind]) + len(body).to_bytes(width, order) + body
        out += rec + bytes(-len(rec) % pad)
    return bytes(out)


CASES["chained records"] = chained(8000, "big", 2, 4)
CASES["chained records, low byte first"] = chained(8000, "little", 3, 1)
CASES["chained records, cut"] = chained(4000, "little", 2, 2)[:-17]
CASES["chained records, damaged"] = (lambda d: d[:90_000] + b"\xff\xff\xff" + d[90_003:])(chained(4000, "big", 2, 1))
def prose(n: int, extra: bytes = b"", seed: int = 21) -> bytes:
    """Common words in every spelling, among names, digits and bytes that the codes are made of."""
    rng = random.Random(seed)
    known = b"the and that of to with was which when they could never people house before water little time".split()
    out = bytearray()
    while len(out) < n:
        w = rng.choice(known)
        k = rng.random()
        if k < 0.1:
            w = w.capitalize()
        elif k < 0.13:
            w = w.upper()
        elif k < 0.16:
            w = w[:1] + w[1:].title()
        elif k < 0.22:
            w = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz", k=rng.randint(1, 40)))
        elif k < 0.25 and extra:
            w = bytes(rng.choices(extra, k=3))
        out += w + rng.choice([b" ", b" ", b" ", b", ", b".\n", b"", b"-", b"9"])
    return bytes(out[:n])


CASES["prose"] = prose(200_000)
CASES["prose with all high bytes"] = prose(200_000, bytes(range(128, 256)))
CASES["prose, short"] = prose(1_100)
CASES["prose, cut in a word"] = prose(50_000)[:-2] + b"Th"
def machine(n: int, seed: int = 22) -> bytes:
    """Instructions of a made-up machine: what follows depends on bytes at fixed distances, not on the last ones."""
    rng = random.Random(seed)
    out = bytearray()
    regs = [rng.randrange(8) for _ in range(4)]
    while len(out) < n:
        op = rng.choice([0x8B, 0x89, 0x03, 0x3B, 0xFF, 0xE9, 0x74])
        out.append(op)
        if op in (0x8B, 0x89, 0x03, 0x3B):
            regs = regs[1:] + [regs[0] if rng.random() < 0.7 else rng.randrange(8)]
            out.append(0x40 | regs[-1] << 3 | regs[1])
            out.append(4 * rng.randrange(12))
        elif op == 0xFF:
            out += bytes([0x15]) + struct.pack("<I", 0x401000 + 4 * int(rng.paretovariate(0.6)) % 4096)
        elif op == 0xE9:
            out += struct.pack("<i", rng.randrange(-3000, 3000))
        else:
            out.append(rng.randrange(2, 60))
    return bytes(out[:n])


def letters(n: int, values: bytes, seed: int = 23) -> bytes:
    """Few values, of which each leans on the two before it."""
    rng = random.Random(seed)
    lean = {(a, b): rng.choices(range(1, 6), k=len(values)) for a in values for b in values}
    out = bytearray(values[:2])
    while len(out) < n:
        out.append(rng.choices(values, lean[out[-2], out[-1]])[0])
    return bytes(out)


CASES["machine code"] = machine(200_000)
CASES["machine code, 64 KB"] = machine(1 << 16)
CASES["machine code, 64 KB and 1"] = machine((1 << 16) + 1)
CASES["four letters"] = letters(150_000, b"ACGT")
CASES["three high values"] = letters(150_000, b"\x00\x80\xff")
CASES["four letters, twice"] = letters(60_000, b"ACGT") * 2
CASES["five letters"] = letters(100_000, b"ACGTN")
for size in (1, 2, 5, 7, 8, 9, 31):
    CASES[f"code, {size} bytes"] = machine(size)
CASES["hidden colors"] = hidden_colors(768, 512)
CASES["hidden spectra"] = hidden_spectra(60)
CASES["computed columns"] = computed_columns(12_000)
CASES["values with gaps"] = with_gaps(20_000)
CASES["deflated, level 1 to 9"] = archive([1, 2, 3, 4, 5, 6, 7, 8, 9])
CASES["deflated, less memory"] = archive([6, 6, 9], mem=5)
CASES["deflated, fixed codes"] = archive([6] * 4, strategy=zlib.Z_FIXED)
CASES["deflated, Huffman only"] = archive([6] * 3, strategy=zlib.Z_HUFFMAN_ONLY)
CASES["deflated, flushed"] = archive([6, 1], flush=7000)
CASES["deflated and stored"] = archive([6, 0, 6, 0])
CASES["deflated twice"] = archive([6]) + deflate(archive([6, 9]) * 2, 6) + b"end"
CASES["deflated, cut"] = archive([6, 6])[:-9000]
CASES["deflated, damaged"] = archive([6])[:9000] + b"?" + archive([6])[9001:]
CASES["lzw pictures"] = pictures()

MOST = {
    "chained records": 0.39, "chained records, low byte first": 0.39,
    "spaced lines": 0.161,
    "relative fields": 0.55, "relative fields, high byte first": 0.55,
    "hidden colors": 0.31, "hidden spectra": 0.22, "computed columns": 0.12, "values with gaps": 0.35,
    "deflated, level 1 to 9": 0.35, "deflated, flushed": 0.5, "deflated twice": 0.5, "lzw pictures": 0.5,
}


@pytest.mark.parametrize("name", list(MOST))
def test_origin_is_found(binary, tmp_path, name):
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[name])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True)
    assert packed.stat().st_size < MOST[name] * len(CASES[name])


@pytest.mark.skipif(not shutil.which("7z"), reason="7z makes deflate streams of least cost")
@pytest.mark.parametrize("level", ["5", "9"])
def test_least_cost_deflate(binary, tmp_path, level):
    plain, packed, back = tmp_path / "plain", tmp_path / "packed", tmp_path / "back"
    data = CASES["csv numbers"] + CASES["text"]
    plain.write_bytes(data)
    archive_path = tmp_path / "a.zip"
    subprocess.run(["7z", "a", "-tzip", f"-mx={level}", str(archive_path), str(plain)], check=True, capture_output=True)
    subprocess.run([str(binary), "c", str(archive_path), str(packed)], check=True, capture_output=True)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True)
    assert back.read_bytes() == archive_path.read_bytes()
    assert packed.stat().st_size < 0.85 * archive_path.stat().st_size


@pytest.mark.parametrize("name", list(CASES))
def test_round_trip(binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True)
    assert back.read_bytes() == data
    assert packed.stat().st_size <= len(data) + 16
    if name == "random, twice":
        assert packed.stat().st_size < len(data) * 0.6


# The bwt path has two coders, and picks one by trial; each is forced here in turn.
@pytest.mark.parametrize("coder", ["0", "1"])
@pytest.mark.parametrize("name", ["small", "text", "csv numbers", "random, twice", "one value", "every byte in runs"])
def test_bwt_coders(binary, tmp_path, name, coder):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    env = dict(os.environ, FAST_DC=coder)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, env=env)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True)
    assert back.read_bytes() == data


# A file that one build made must come back from another, in both directions.
@pytest.mark.parametrize("name", list(CASES))
def test_other_build(binary, plain_binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other in ((binary, plain_binary), (plain_binary, binary)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True)
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True)
        assert back.read_bytes() == data
