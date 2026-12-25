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
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

FAST = Path(__file__).resolve().parent.parent / "fast"
sys.path.insert(0, str(FAST))
import forge  # noqa: E402


def build(out, *flags, source=FAST / "fast.c"):
    if not (FAST / "lib/libsais/src/libsais.c").exists() or not shutil.which("cc"):
        pytest.skip("libsais not fetched (fast/fetch.sh) or no C compiler")
    cmd = ["cc", "-O2", *flags, "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}/lib/libsais/include",
           "-Wno-unknown-pragmas", str(source), str(FAST / "lib/libsais/src/libsais.c"), "-o", str(out),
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


@pytest.fixture(scope="session")
def parted_binary(tmp_path_factory):
    """Codes even short data in many parts, which go on from copies of the predictor."""
    return build(tmp_path_factory.mktemp("parted") / "fast", "-march=native", "-DLN_SPLIT=20000", "-DLN_PART=8192", "-DGRID_LEAST=600")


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


def trips(rows: int) -> bytes:
    """A table whose total is a sum of three columns, and whose rate is a ratio of two."""
    rng = random.Random(5)
    out, miles = ["miles,minutes,fare,tip,tolls,total,rate"], 3.0
    for _ in range(rows):
        miles = abs(miles + rng.gauss(0, 2)) + 0.3
        minutes, fare = miles * rng.uniform(2, 6) + 3, 2.5 + 2.7 * miles + rng.uniform(0, 4)
        tip, tolls = rng.choice([0, 0, rng.uniform(1, 9)]), rng.choice([0, 0, 0, 5.76])
        out.append(f"{miles:.2f},{minutes:.1f},{fare:.2f},{tip:.2f},{tolls:.2f},{round(fare, 2) + round(tip, 2) + round(tolls, 2):.2f},{fare / minutes:.4f}")
    return "\n".join(out).encode()


def orders(rows: int, quoted: bool = False) -> bytes:
    """A table in which the customer's number settles four other columns, among numbers that nothing settles. As text, or as JSON on one line."""
    rng = random.Random(6)
    word = lambda k: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(k)).title()
    known = {rng.randint(10000, 99999): (word(6), word(9), f"{word(5)} Street {rng.randint(1, 200)}", word(7)) for _ in range(400)}
    out = []
    for i in range(rows):
        key = rng.choice(list(known))
        name, family, street, town = known[key]
        if quoted:
            out.append(f'{{"no":{i},"customer":{key},"sum":{rng.randint(100, 99999)},"name":"{name}","code":{rng.randint(100, 999)},"family":"{family}","street":"{street}","n":{rng.randint(0, 99)},"town":"{town}"}}')
        else:
            out.append(f"{i},{key},{rng.randint(100, 99999)},{name},{rng.randint(100, 999)},{family},{street},{rng.randint(0, 99)},{town}")
    return ("[" + ",".join(out) + "]" if quoted else "\n".join(out)).encode()


def nations(count: int, years: int) -> bytes:
    """Smooth series, one country after another: a line through the last values nearly gives the next."""
    rng = random.Random(8)
    out = []
    for k in range(count):
        people, growth = rng.uniform(1e5, 1e8), rng.uniform(0, 0.03)
        for y in range(years):
            growth += rng.gauss(0, 0.0004)
            people *= 1 + growth
            out.append(f"Country {k},C{k:03d},{1960 + y},{people:.0f}")
    return "\n".join(out).encode()


def flags(rows: int, kinds: int) -> bytes:
    """Two numbers, and a category spread over columns of 0 and 1: by its bytes this is as smooth as a picture."""
    rng = random.Random(11)
    high, kind, out = 2500, 0, []
    for _ in range(rows):
        high = max(0, high + round(rng.gauss(0, 10)))
        kind = rng.randrange(kinds)
        out.append(";".join(map(str, [high, rng.randrange(360)] + [int(kind == j) for j in range(kinds)])))
    return "\n".join(out).encode()


def even_rows(rows: int) -> bytes:
    """Numbers in rows of about the same length, like text wrapped to a width."""
    rng = random.Random(12)
    walks, out = [1500, 2700, 400, 3100, 4300], []
    for _ in range(rows):
        walks = [max(0, w + round(rng.gauss(0, s))) for w, s in zip(walks, (3, 10, 1, 40, 10))]
        out.append(" ".join(map(str, [*walks, rng.randrange(5), rng.randrange(5), walks[0] + walks[2], rng.randrange(360)])))
    return "\n".join(out).encode()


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


def rounded_twice(form: str, steps: int = 200) -> bytes:
    """Temperatures on a grid of 30 by 50, read in tenths of a degree. Stored in hundredths, cut off; or as floats, from Kelvin."""
    rng = np.random.default_rng(16)
    y, x = np.mgrid[0:30, 0:50]
    t = np.arange(steps)[:, None, None]
    warm = 280 + 12 * np.sin(x / 9 + t / 20) + 8 * np.cos(y / 5 - t / 31) + rng.normal(0, 0.4, (steps, 30, 50))
    if form[1] == "f":
        return b"units: degC" + (np.round(warm, 1) - 273.15).astype(form).tobytes()
    return b"units: degK, scale 0.01 " * 60 + np.floor(np.round(warm, 1).astype(np.float32) * np.float32(100)).astype(form).tobytes() + b"the end" * 30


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


def wrapped(n: int, widths: list[int], end: str = "\n", seed: int = 23, accents: bool = False) -> bytes:
    """Paragraphs of prose, each part wrapped to a width of its own. A width of 0: not wrapped."""
    rng = random.Random(seed)
    words = " ".join(prose(n, seed=seed).decode("latin1").split()).encode("ascii", "ignore").decode().split()
    if accents:
        words = [w.replace("e", "\u00e9").replace("'", "\u2019") if rng.random() < 0.3 else w for w in words]
    out, k = [], 0
    for width in widths:
        part = words[k:k + len(words) // len(widths)]
        k += len(part)
        while part:
            m = rng.randint(20, 150)
            line = ""
            for w in part[:m]:
                if line and width and len(line) + 1 + len(w) > width:
                    out.append(line + end)
                    line = w
                else:
                    line += " " * bool(line) + w
            out.append(line + end + end)
            part = part[m:]
    return "".join(out).encode()


CASES["wrapped"] = wrapped(300_000, [72])
CASES["wrapped, not"] = wrapped(300_000, [0])
CASES["wrapped by many hands"] = wrapped(500_000, [60, 0, 78, 66], " \r\n")
CASES["wrapped, with accents"] = wrapped(300_000, [70], "\r\n", accents=True)
CASES["wrapped, every byte used"] = wrapped(100_000, [72]) + bytes(range(256)) * 2


def page(rows: int, width: int, seed: int = 31) -> bytes:
    """Strokes in black on white, with rough edges: rows of bits."""
    r = random.Random(seed)
    out = bytearray(rows * width)
    for _ in range(rows // 2):
        x, y, slope, thick, height = r.randrange(width * 8), r.randrange(rows), r.uniform(-1, 1), r.randrange(2, 9), r.randrange(10, 40)
        for k in range(height):
            left = int(x + k * slope + r.random())
            for b in range(left, left + thick):
                if y + k < rows and 0 <= b < width * 8:
                    out[(y + k) * width + b // 8] |= 128 >> b % 8
    return bytes(out)


def survey(rows: int, questions: int, seed: int = 32) -> bytes:
    """Chained records, one for each answer of a table: which question it is says most about the answer.
    What stands between them says nothing."""
    r = random.Random(seed)
    likes = [[r.randrange(1, 60) for _ in range(3)] for _ in range(questions)]
    out = bytearray()
    for i in range(rows):
        for q in range(questions):
            out += bytes([5, 0, 9, 0]) + i.to_bytes(2, "little") + bytes([q, 0, r.randrange(40), 0]) + bytes([r.choice(likes[q]) if r.random() < .9 else 0, 0, 0])
    return bytes(out)


def hidden_units(rows: int, head: int = 28, noise: bool = False, seed: int = 41) -> bytes:
    """Records with floats that are whole numbers of a unit: two of 8 bytes, one of them with a few -0.0, NaN and
    values far off, and one of 4. With noise, the same without any unit."""
    r = random.Random(seed)
    out, at = bytearray(r.randbytes(head)), 0
    a, b, c = math.pi / 648000, 0.0254 / 7, 1 / 3600
    for i in range(rows):
        at += r.randrange(3000)
        deep = r.randrange(-9_000_000, 9_000_000)
        odd = {0: -0.0, 1: math.nan, 2: 1e12 + 1 / 3}.get(r.randrange(400))
        x, y, z = at * a, deep * b if odd is None else odd, r.randrange(-4000, 4000) * c
        if noise:
            x, y, z = r.gauss(1, 0.2), r.gauss(0, 5), r.gauss(0, 1)
        out += struct.pack("<dd2shf", x, y, b"AG"[r.randrange(2):][:1] + b"0", r.randrange(600, 900), z)
    return bytes(out) + b"end"


CASES["hidden units"] = hidden_units(12_000)
CASES["hidden units, no header"] = hidden_units(3_000, 0)
CASES["hidden units, none"] = hidden_units(6_000, noise=True)
CASES["hidden unit, one column"] = b"".join(struct.pack("<f", round(4000 * math.sin(i / 90)) * 0.0174532925) for i in range(40_000))
def scans(rows: int, width: int, count: int, seed: int = 43) -> bytes:
    """Pictures of 12 bits in words of 16, each with a black margin, so that all of them begin with nearly nothing."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:width]
    fy, fx = np.meshgrid(np.fft.fftfreq(rows), np.fft.rfftfreq(width), indexing="ij")
    out = []
    for _ in range(count):
        texture = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (rows, width))) / (0.01 + np.hypot(fy, fx)) ** 1.5, (rows, width))
        body = np.exp(-(((y - rows / 2) / (rows / 3.2)) ** 8) - ((x - width / 2) / (width / 2.6)) ** 8)
        out.append(np.round(body * (900 + 250 * texture / texture.std()).clip(0, 4000) + np.abs(rng.normal(0, 1.5, body.shape))).astype("<u2").tobytes())
    return b"".join(out)


def readings(kind: str) -> tuple[bytes, int]:
    """Data that is made of words, and how long they are."""
    if kind == "sound":
        t = np.arange(150_000)
        rng = np.random.default_rng(44)
        return np.round(6000 * np.sin(t / 9) + 3000 * np.sin(t / 23.7) + rng.normal(0, 20, t.size)).astype("<i2").tobytes(), 2
    if kind == "picture":
        return scans(400, 300, 1), 2
    if kind == "table":
        return computed_columns(8_000), 4
    return decimals(30_000, 8)[:240_000], 8


CASES["source code"] = b"".join((Path(__file__).parent.parent / "fast" / f).read_bytes() for f in ("fast.c", "dc.h", "chain.h", "lapped.h", "lattice.h", "undeflate.h"))   # takes the slim predictor
for rows in (90, 260, 500, 1000, 1030):                    # few enough that a thousandth of them is none
    CASES[f"values with gaps, {rows}"] = with_gaps(rows)
    CASES[f"values with gaps, {rows}, high byte first"] = np.frombuffer(with_gaps(rows), "<i4").astype(">i4").tobytes()
def values(rows: int, kind: str, seed: int = 61) -> bytes:
    """Text that holds values, as tables, logs and records do."""
    rng = random.Random(seed)
    names = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(3, 12))).title() for _ in range(300)]
    out, level = [], 40.0
    for i in range(rows):
        level += rng.gauss(0, 0.3)
        name = names[int(rng.paretovariate(1.1)) % 300]
        match kind:
            case "table": out.append(f"{i},{name},{level:.2f},{rng.choice(['yes', 'no'])},{rng.randrange(10**6)},{names[i // 40 % 300]}\n")
            case "log": out.append(f"2024-03-{1 + i // 9000:02d} {i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d},{rng.randrange(1000):03d} INFO [{name}-{i % 7}] took {rng.randrange(90)} ms for 10.0.{i % 4}.{rng.randrange(256)}\n")
            case "json": out.append(f'{{"id": {i}, "name": "{name}", "at": [{level:.6f}, {-level / 3:.6f}], "tags": ["{names[i % 11]}"], "ok": {rng.choice(["true", "false"])}}},\r\n')
            case "floats": out.append(f"{i % 500}\t{struct.unpack('<f', struct.pack('<f', level / 7))[0]!r}\t{struct.unpack('<f', struct.pack('<f', rng.random()))[0]!r}\n")
            case "sums":                                          # with signs, zeros in front, decimals, and more digits than 64 bits hold
                a, b = rng.randrange(-500, 9000), rng.randrange(10**5)
                out.append(f"{i + 98:06d} {name} {a} {b} {a - b} {a / 100:.2f} {(a + b) / 100:.2f} x{a + b + 1:09d} {10**19 + i * 7} {'9' * (i % 60)}{i} -{i}\n")
            case "digits": out.append(f"{rng.randrange(10 ** rng.randrange(1, 99))}.{rng.randrange(10 ** 45)}{'.' * (i % 4)}{'-' * (i % 50)}\n")
    return "".join(out).encode()


for kind in ("table", "log", "json", "floats", "digits", "sums"):
    CASES[f"values, {kind}"] = values(5000, kind)                # above 64 KB, where windows decide
    CASES[f"values, {kind}, short"] = values(300, kind)          # below, where both ways are tried
    CASES[f"values, {kind}, cut"] = values(4000, kind)[7:-9]
CASES["values, other letters"] = values(4000, "table").replace(b"e", "é".encode()).replace(b"o", b"\xff")
CASES["values, one line"] = values(4000, "table").replace(b"\n", b";")


def tables(count: int, widths: tuple[int, ...], seed: int = 71) -> bytes:
    """Tables one after another, each with records of another length, as programs hold them."""
    rng, out = random.Random(seed), []
    for t in range(count):
        w = widths[t % len(widths)]
        kinds, base = [rng.randrange(5) for _ in range(w)], rng.randbytes(w)
        for i in range(rng.randrange(120, 500)):
            r = bytearray(base)
            r[0:4] = struct.pack("<I", 0x401000 + i * 16 + t * 65536)
            for k in range(4, w):
                if kinds[k] == 0: r[k] = rng.choice(base[:3])
                elif kinds[k] == 1 and not i % 9: base = base[:k] + rng.randbytes(1) + base[k + 1:]
                elif kinds[k] == 2: r[k] = r[k - 1] ^ i & 3
            out.append(bytes(r))
    return b"".join(out)


def pairs(n: int, seed: int = 73) -> bytes:
    """Code in which each instruction has 2 or 4 bytes: a few forms, with registers and short distances in them."""
    rng = random.Random(seed)
    forms = [rng.randrange(1 << 16) & 0xF800 for _ in range(24)]
    out, last = [], 0
    for _ in range(n // 2):
        f = forms[int(rng.paretovariate(1.2)) % 24]
        last = rng.choice((last, rng.randrange(8)))
        out.append(f | last << 3 | rng.randrange(8) | (rng.randrange(4) << 6 if f & 0x800 else 0))
        if not f >> 12: out.append(0xF000 | rng.randrange(256))
    return struct.pack(f">{len(out)}H", *out)


def packed_samples(n: int, seed: int = 74) -> bytes:
    """Two channels of 12 bits, three bytes for each pair of samples. Nearly every byte is one that a text could have."""
    rng = random.Random(seed)
    out, now, speed = bytearray(), [850.0, 862.0], [0.0, 0.0]
    for _ in range(n):
        for k in (0, 1):
            speed[k] = 0.9 * speed[k] + rng.gauss(0, 1.5) - 0.02 * (now[k] - 856)
            now[k] = min(max(now[k] + speed[k], 801), 890)
        a, b = (round(v) for v in now)
        out += bytes((a & 255, a >> 8 | b >> 8 << 4, b & 255))
    return bytes(out)


CASES["samples of 12 bits"], CASES["samples of 12 bits, short"] = packed_samples(100000), packed_samples(9000)
for _k in (3, 20, 48):               # short text, for which only some of the ways are tried
    CASES[f"prose, {_k} KB"], CASES[f"wrapped, {_k} KB"] = prose(_k << 10), wrapped(_k << 10, [72])
    CASES[f"csv, {_k} KB"], CASES[f"code, {_k} KB"] = csv_numbers(40 * _k)[: _k << 10], (CASES["source code"] * 9)[: _k << 10]
CASES["zeros, then code"] = bytes(70_000) + machine(200_000)    # what a window sees at the start says nothing of the rest
CASES["columns that add up"], CASES["columns that add up, short"], CASES["columns of series"] = trips(5000), trips(400), nations(120, 60)
for form in ("<i2", ">i2", ">i4", "<f4", "<f8"):
    CASES[f"rounded twice, {form}"] = rounded_twice(form)
CASES["rounded twice, short"] = rounded_twice("<i2", 6)
# A few of these are below zero: as numbers without a sign they are nearly 2^64 away from the rest.
CASES["rounded twice, some missing"] = np.where(np.arange(20000) % 997 == 5, -9999, np.round(np.sin(np.arange(20000) / 300) * 40) * 97 + 9000).astype("<i8").tobytes()
CASES["columns of 0 and 1"], CASES["rows of one length"] = flags(4000, 60), even_rows(10000)
CASES["columns with a key"], CASES["columns with a key, short"], CASES["columns with a key, json"] = orders(5000), orders(600), orders(4000, True)
CASES["tables"], CASES["tables, short"] = tables(40, (24, 12, 40, 72, 9)), tables(3, (24, 16))
CASES["tables, wide"], CASES["tables, cut"] = tables(12, (256, 2, 255, 300)), tables(30, (24, 48))[5:-3]
CASES["pairs"], CASES["pairs, short"], CASES["pairs, odd start"] = pairs(200000), pairs(9000), b"?" + pairs(120000)
CASES["pairs and tables"] = pairs(90000) + tables(20, (24, 12)) + machine(90000)
CASES["scans"] = scans(256, 256, 2)
CASES["table, then code"] = b"".join(b"0x%04X\t0x%04X\t#CJK UNIFIED IDEOGRAPH\n" % (i, i * 7 % 65536) for i in range(3000)) + CASES["source code"] * 2
CASES["page"] = page(1500, 200)
CASES["page, cut"] = page(900, 61)[:-7]
CASES["survey"] = survey(60, 200)
CASES["machine code"] = machine(200_000)
CASES["machine code, 64 KB"] = machine(1 << 16)
CASES["machine code, 64 KB and 1"] = machine((1 << 16) + 1)
CASES["four letters"] = letters(150_000, b"ACGT")
CASES["three high values"] = letters(150_000, b"\x00\x80\xff")
CASES["four letters, twice"] = letters(60_000, b"ACGT") * 2
CASES["five letters"] = letters(100_000, b"ACGTN")
for size in (1, 2, 5, 7, 8, 9, 31):
    CASES[f"code, {size} bytes"] = machine(size)


def photo(w: int, h: int, channels: int, top: int = 255, few: int = 0, seed: int = 5) -> np.ndarray:
    """Something like a photograph: smooth light, edges and grain, in channels that go together, up to the value `top`."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    light = sum(a * np.sin(f * x + g * y + p) for a, f, g, p in rng.uniform([.03, 2, 2, 0], [.12, 30, 30, 6], (6, 4))) + .5
    for cx, cy, r, d in rng.uniform([0, 0, .05, -.3], [1, 1, .3, .3], (8, 4)):
        light += d * ((x - cx) ** 2 + (y - cy) ** 2 < r * r)
    out = np.stack([light * rng.uniform(.7, 1.1) + rng.normal(0, .006, (h, w)) for _ in range(channels)], -1)
    out = np.clip(out * top, 0, top).round()
    return np.round(out / few) * few if few else out


CASES["photo"] = photo(300, 220, 3).astype("u1").tobytes()
CASES["photo, gray"] = photo(400, 300, 1).astype("u1").tobytes()
CASES["photo, gray, few values"] = photo(400, 300, 1, few=17).astype("u1").tobytes()
CASES["photo, from its second color"] = photo(300, 220, 3).astype("u1").tobytes()[1:]
CASES["photo, 4 channels"] = photo(200, 200, 4).astype("u1").tobytes()
CASES["photo, 16 bits"] = photo(300, 200, 1, 65535).astype("<u2").tobytes()
CASES["photo, 3 x 16 bits"] = photo(200, 150, 3, 65535).astype("<u2").tobytes()
CASES["photo, 12 bits"] = photo(300, 200, 1, 4095).astype("<u2").tobytes()
CASES["photo, narrow"] = photo(17, 6000, 1).astype("u1").tobytes()
CASES["photo, one row"] = photo(60000, 1, 1).astype("u1").tobytes()


def changing_rows(n: int) -> bytes:
    """Numbers in rows, of a length that changes on the way, each somewhat above the one in the row before."""
    rng, out = random.Random(21), bytearray()
    while len(out) < n:
        kinds = [rng.choice([1, 2, 4]) for _ in range(rng.randint(2, 7))]
        row = [rng.randrange(1 << 8 * k) for k in kinds]
        for _ in range(rng.randint(20, 900)):
            row = [(v + rng.choice([0, 0, 1, 1, 3, rng.randrange(40)])) % (1 << 8 * k) for v, k in zip(row, kinds)]
            out += b"".join(v.to_bytes(k, "little") for v, k in zip(row, kinds))
    return bytes(out[:n])


CASES["changing rows"] = changing_rows(150_000)
CASES["changing rows, long"] = changing_rows(2_300_000)                        # from 2 MB on, by several threads
CASES["log, long"] = b"".join(b"%d host%d GET /item/%d?s=%d %d\n" % (1_600_000_000 + i * 7 % 900_001, i * i % 13, i * 37 % 4099, i % 6, 200 + i % 3) for i in range(56_000))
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
    "tables": 0.148, "tables, short": 0.15, "tables, wide": 0.13, "pairs and tables": 0.37,      # 0.169, 0.176, 0.173 and 0.475 with contexts for text
    "columns that add up": 0.12, "columns that add up, short": 0.17, "columns of series": 0.085,      # 0.126, 0.191 and 0.091 without forecast.h
    "rounded twice, <i2": 0.305, "rounded twice, >i2": 0.305, "rounded twice, >i4": 0.152, "rounded twice, <f4": 0.152, "rounded twice, <f8": 0.077,
    "rounded twice, short": 0.35,      # 0.500, 0.341, 0.248, 0.182, 0.104 and 0.530 without rank.h
    "columns of 0 and 1": 0.0247, "rows of one length": 0.145,      # 0.0257, taken for a picture, and 0.205, taken for wrapped text
    "columns with a key": 0.115, "columns with a key, short": 0.248, "columns with a key, json": 0.066,      # 0.130, 0.260 and 0.074 without relate.h
    "samples of 12 bits": 0.26,      # 0.332 while it was taken for text
    "prose, 3 KB": 0.38, "prose, 20 KB": 0.315, "wrapped, 20 KB": 0.325, "csv, 3 KB": 0.14, "csv, 20 KB": 0.104, "code, 20 KB": 0.26, "code, 48 KB": 0.23,
    "zeros, then code": 0.31,
    "values, sums": 0.096, "values, sums, short": 0.122,      # 0.110 and 0.131 without arith.h
    "values, table": 0.118, "values, log": 0.06, "values, json": 0.06, "values, floats": 0.17, "values, floats, short": 0.18,
    "chained records": 0.39, "chained records, low byte first": 0.39,
    "hidden units": 0.32, "hidden unit, one column": 0.055, "spaced lines": 0.161, "page": 0.024, "survey": 0.085,
    "relative fields": 0.55, "relative fields, high byte first": 0.55,
    "hidden colors": 0.31, "hidden spectra": 0.22, "computed columns": 0.12, "values with gaps": 0.35,
    "deflated, level 1 to 9": 0.35, "deflated, flushed": 0.5, "deflated twice": 0.5, "lzw pictures": 0.5,
}


@pytest.mark.parametrize("name", list(MOST))
def test_origin_is_found(binary, tmp_path, name):
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[name])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
    assert packed.stat().st_size < MOST[name] * len(CASES[name])


@pytest.mark.parametrize("kind", ["sound", "picture", "table", "decimals"])
def test_order_and_place_of_bytes_are_free(binary, tmp_path, kind):
    """The same numbers take the same room with the high byte first, or after a header of any length."""
    data, w = readings(kind)
    head = bytes(range(65, 91)) * 3
    ways = {"plain": data, "swapped": np.frombuffer(data, f"<u{w}").astype(f">u{w}").tobytes()}
    ways |= {f"after {k}": head[:k] + data for k in (1, 3, w, 4 * w, 5 * w + 1)}
    ways["swapped after 7"] = head[:7] + ways["swapped"]
    size = {}
    for name, d in ways.items():
        src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
        src.write_bytes(d)
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60)
        subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=60)
        assert back.read_bytes() == d
        size[name] = packed.stat().st_size
    slack = 1.02 if kind != "table" else 1.22                # a row of a header still costs a small table something
    assert max(size.values()) < slack * size["plain"] + 120, size


def test_predictor_fits_all_of_the_data(binary, tmp_path):
    """Trials read small windows. What they show must not decide for the rest: a table before source code, or
    pictures that all begin with a black margin."""
    size = {}
    for name, d in {"table": CASES["table, then code"][: -2 * len(CASES["source code"])], "code": CASES["source code"] * 2,
                    "both": CASES["table, then code"], "scan": scans(256, 256, 1), "scans": scans(256, 256, 2)}.items():
        src, packed = tmp_path / "in", tmp_path / "packed"
        src.write_bytes(d)
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60)
        size[name] = packed.stat().st_size
    assert size["both"] < 1.05 * (size["table"] + size["code"]), size
    assert size["scans"] < 2.05 * size["scan"], size


def test_line_breaks_are_free(binary, tmp_path):
    size = {}
    for name in ("wrapped", "wrapped, not"):
        src, packed = tmp_path / "in", tmp_path / "packed"
        src.write_bytes(CASES[name])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
        size[name] = packed.stat().st_size
    assert size["wrapped"] < 1.01 * size["wrapped, not"]


@pytest.mark.skipif(not shutil.which("7z"), reason="7z makes deflate streams of least cost")
@pytest.mark.parametrize("level", ["5", "9"])
def test_least_cost_deflate(binary, tmp_path, level):
    plain, packed, back = tmp_path / "plain", tmp_path / "packed", tmp_path / "back"
    data = CASES["csv numbers"] + CASES["text"]
    plain.write_bytes(data)
    archive_path = tmp_path / "a.zip"
    subprocess.run(["7z", "a", "-tzip", f"-mx={level}", str(archive_path), str(plain)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "c", str(archive_path), str(packed)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == archive_path.read_bytes()
    assert packed.stat().st_size < 0.85 * archive_path.stat().st_size


@pytest.mark.parametrize("name", list(CASES))
def test_round_trip(binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == data
    assert packed.stat().st_size <= len(data) + 16
    if name == "random, twice":
        assert packed.stat().st_size < len(data) * 0.6


def test_short_pieces(binary, tmp_path):
    """Whatever is done to the data on the way, storing it when nothing helps has to store what was given. Short pieces of a formula
    in words of 32 bits, cut anywhere, look as if turning the words round helps, and then it doesn't."""
    t = np.arange(1 << 18, dtype=np.int64)
    whole = ((3 * t ** 3 - 50 * t ** 2 + 7 * t - 9) & 0xFFFFFFFF).astype("<u4").tobytes()
    rng = random.Random(51)
    spots = [(99931, 10309), (762948, 9471)]          # these two came back wrong once
    spots += [(rng.randrange(len(whole) - 80000), int(4096 * 2 ** (rng.random() * 4))) for _ in range(150)]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    for at, size in spots:
        src.write_bytes(whole[at:at + size])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
        subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=30)
        assert back.read_bytes() == whole[at:at + size], (at, size)
        assert packed.stat().st_size <= size + 16, (at, size)


def test_made_up_data(binary):
    """Random structure of every kind. `python fast/forge.py` runs far more of it."""
    assert forge.run(str(binary), 240, 101) == []


@pytest.mark.parametrize("width, values", [(1, 120), (1, 200), (1, 250), (2, 300), (2, 40000)])
def test_many_values_with_gaps(binary, tmp_path, width, values):
    """Their ranks have to fit the words that they are kept in: more than 128 don't fit a signed byte, counted from 0."""
    rng = np.random.default_rng(52)
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    for rows in (300, 700, 1023, 1024, 5000, 20000, 60000):
        known = np.sort(rng.choice(1 << 8 * width, values, False)) - (1 << 8 * width - 1)
        at = np.clip(np.cumsum(rng.normal(0, values / 60, rows)) + values / 2, 0, values - 1).astype(int)
        x = known[at].astype(f"<i{width}")
        for data in (x.tobytes(), np.stack([x, rng.integers(0, 1 << 8 * width, rows).astype(f"<u{width}").view(x.dtype)], 1).tobytes()):
            src.write_bytes(data)
            subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
            subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=30)
            assert back.read_bytes() == data, rows


def test_coder_between_close_bounds(tmp_path):
    """The coder's bounds can come to lie close together on both sides of a multiple of 2^32. A byte has to pass there too."""
    source = tmp_path / "close.c"
    source.write_text("""
#include "coder.h"
int main(void) {
    for (int r = 1; r < 2048; r++) for (int byte = 0; byte < 256; byte += 5) {
        uint8_t b[256] = {0};
        const uint64_t x1 = (7ull << 32) - 1 - r / 2, x2 = x1 + r;
        if ((x1 ^ x2) >> 32 == 0) continue;
        Coder c, d;
        coder_init_enc(&c, b);
        c.x1 = x1; c.x2 = x2;
        code_byte(&c, byte);
        for (int k = 0; k < 6; k++) code_byte(&c, 37 * k);
        code(&c, 1, 900);
        coder_init_dec(&d, b, coder_finish(&c));
        d.x1 = x1; d.x2 = x2;
        if (code_byte(&d, 0) != byte) return 1;
        for (int k = 0; k < 6; k++) if (code_byte(&d, 0) != 37 * k) return 2;
        if (!code(&d, 0, 900)) return 3;
    }
    return 0;
}""")
    if not shutil.which("cc"):
        pytest.skip("no C compiler")
    subprocess.run(["cc", "-O1", f"-I{FAST}", str(source), "-o", str(tmp_path / "close")], check=True, capture_output=True)
    assert subprocess.run([str(tmp_path / "close")], timeout=60).returncode == 0


def test_damage_is_noticed(binary, tmp_path):
    """The stream has a checksum, so the decoder never hands out wrong bytes as if they were right."""
    data = CASES["text"]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
    whole = packed.read_bytes()
    for at in (len(whole) // 3, len(whole) // 2, len(whole) - 40):
        packed.write_bytes(whole[:at] + bytes([whole[at] ^ 8]) + whole[at + 1:])
        r = subprocess.run([str(binary), "d", str(packed), str(back)], capture_output=True, timeout=30)
        assert r.returncode == 1 and not back.exists(), at


# The bwt path has two coders, and picks one by trial; each is forced here in turn.
@pytest.mark.parametrize("coder", ["0", "1"])
@pytest.mark.parametrize("name", ["small", "text", "csv numbers", "random, twice", "one value", "every byte in runs"])
def test_bwt_coders(binary, tmp_path, name, coder):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    env = dict(os.environ, FAST_DC=coder)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, env=env)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == data


# A file that one build made must come back from another, in both directions.
@pytest.mark.parametrize("name", list(CASES))
def test_other_build(binary, plain_binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other in ((binary, plain_binary), (plain_binary, binary)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
        assert back.read_bytes() == data


@pytest.mark.parametrize("name", list(CASES))
def test_parts(binary, parted_binary, tmp_path, name):
    """How many parts there are is up to the encoder, and how many threads to each machine."""
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for pack, unpack in ((16, 1), (3, 16)):
        subprocess.run([str(parted_binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(pack)))
        subprocess.run([str(parted_binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(unpack)))
        assert back.read_bytes() == data


def test_long_program(binary, plain_binary, tmp_path):
    """Over 2 MB the byte predictor has larger tables, and is coded in parts. Programs are what it is for: here, the two builds themselves."""
    data = binary.read_bytes() + plain_binary.read_bytes()
    assert len(data) > 3 << 20
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other, pack, unpack in ((binary, plain_binary, 1, 16), (plain_binary, binary, 16, 1)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(pack)))
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(unpack)))
        assert back.read_bytes() == data


@pytest.mark.parametrize("start", [b"FST1", b"FST3", b"FST9", b"FS", b""])
def test_other_versions_are_refused(binary, tmp_path, start):
    """An older version's stream isn't damaged, and the message says so."""
    packed, back = tmp_path / "packed", tmp_path / "back"
    packed.write_bytes(start + bytes(range(60)) * (len(start) == 4))
    r = subprocess.run([str(binary), "d", str(packed), str(back)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and not back.exists()
    assert ("older version" in r.stderr) == (start in (b"FST1", b"FST3"))


def test_numbers_in_text_with_any_row_end(tmp_path):
    """The table of numbers in a text has a row for each byte of one kind. The search once chose the digit 7, which numbers hold too, so the
    decoder counted other rows than the encoder. The search seldom does that, so here the coder is called with every byte."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n), *const back = malloc(n + 32);
    int wrong = 0;
    for (int k = 0; k < 512; k++) {
        const int R = k >> 1;
        g_threads = k & 1 ? 4 : 1;                    // the numbers are coded in segments, as many as there are threads
        Buf b = {0};
        text_encode(in, n, R, &b);
        jmp_buf fault;
        volatile int bad = 1;
        memset(back, 0, n);
        if (!setjmp(fault)) { g_fault = &fault; Rd r = {b.p, b.n, 0}; text_decode(&r, back, n); bad = memcmp(in, back, n) != 0; }
        g_fault = NULL;
        if (bad) printf("%d ", R), wrong++;
        free(b.p);
    }
    return wrong > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    rng = random.Random(3)
    lines = [f"{rng.randint(-999, 999)};{rng.random() * 90:.2f} x{rng.randint(0, 99):03d}-{rng.randint(10**15, 10**16)}.7" for _ in range(300)]
    for name, data in {"rows": "\n".join(lines).encode(), "csv": csv_numbers(300), "text": text(3000), "digits": b"7" * 50 + b"-.7-7.7" * 60}.items():
        (tmp_path / "in").write_bytes(data)
        for junk in ("0", "85"):
            env = dict(os.environ, MALLOC_PERTURB_=junk, GLIBC_TUNABLES=f"glibc.malloc.perturb={junk}")
            r = subprocess.run([str(exe), str(tmp_path / "in")], capture_output=True, text=True, timeout=60, env=env)
            assert r.returncode == 0, (name, junk, "not restored with these bytes at the end of rows: " + r.stdout, r.stderr[-300:])


def test_every_list_in_both_directions(tmp_path):
    """The byte predictor has five lists of contexts, and each can code from the end to the start. The search takes most of them seldom, so here
    all of them code data of many lengths, alone and in parts. The race that chooses keeps what it made of short data, which has to come back too."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
static int wrong(const uint8_t *in, int64_t n, int list, uint8_t *back) {
    Buf b = {0};
    put_u64(&b, READ_LAST + list);
    mix_encode(in, n, list, &b);
    jmp_buf fault;
    volatile int bad = 1;
    memset(back, 0, n);
    if (!setjmp(fault)) { g_fault = &fault; Rd r = {b.p, b.n, 0}; bwt_decode(&r, back, n); bad = memcmp(in, back, n) != 0; }
    g_fault = NULL;
    if (bad) printf("%lld bytes, list %d, %d threads; ", (long long)n, list, g_threads);
    free(b.p);
    return bad;
}
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t all;
    uint8_t *const in = slurp(argv[1], &all), *const back = malloc(all + 32);
    static const int64_t size[] = {1, 2, 3, 4, 7, 255, 256, 257, 1000, 4096, 5000, 16383, 16384, 16385, 70001};
    int bad = 0;
    for (g_threads = 1; g_threads <= 4; g_threads += 3) {
        for (int k = 0; k < 15; k++) for (int64_t at = 0; at + size[k] <= all; at += all / 2 + 1) {
            bad += wrong(in + at, size[k], mix_list(in + at, size[k]), back);          // the first call takes what the race kept
            for (int list = 0; list < 2 * LN_LISTS; list++) bad += wrong(in + at, size[k], list, back);
        }
        for (int list = 1; list < 2 * LN_LISTS; list += 4) bad += wrong(in, all, list, back);
    }
    g_threads = 1;
    const int one = mix_list(in, all);
    g_threads = 4;
    if (mix_list(in, all) != one) { printf("the choice depends on the threads; "); bad++; }
    if (argc > 2 && one < LN_LISTS) { printf("not backward but %d; ", one); bad++; }
    return bad > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    rng = random.Random(8)
    known = [rng.randbytes(3) for _ in range(3000)]             # what follows from the last byte of each number can be known only backward
    ahead = b"".join(rng.randbytes(1) + known[k] + bytes([k % 251, k // 251]) for k in (rng.randrange(3000) for _ in range(400_000)))
    for name, data, more in (("backward", ahead, ["b"]), ("text", text(2_200_000), []), ("mixed", csv_numbers(20_000) + rng.randbytes(300_000) + ahead[:1_800_000], [])):
        (tmp_path / "in").write_bytes(data)
        done = subprocess.run([exe, tmp_path / "in", *more], stdout=subprocess.PIPE, text=True, timeout=300)
        assert done.returncode == 0, f"{name}: {done.stdout[:300]}"


def test_trials_are_the_same_on_all_threads(tmp_path):
    """Trials take quicker coders. The threads that help once didn't know that something was a trial, so its size, and with it the choice, depended
    on which thread got the work."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n);
    static const int width[] = {2, 4, 8};
    int bad = 0;
    for (int w = 0; w < 3; w++) for (int segments = 1; segments <= 8; segments += 7) {
        Plan pl = {PATH_NUM};
        pl.num.w = width[w]; pl.num.c = 1; pl.num.p = 2; pl.num.S = segments;
        int64_t one = 0;
        for (int k = 0; k < 40; k++) {
            g_threads = k ? 4 : 1; g_trial = 1;
            Buf b = {0};
            num_encode(in, n, pl.num, &b);
            if (!k) one = b.n; else if (b.n != one) { bad++; printf("%d bytes wide, %d segments: %lld and %lld; ", width[w], segments, (long long)one, (long long)b.n); break; }
            free(b.p);
        }
    }
    return bad > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    (tmp_path / "in").write_bytes(np.cumsum(np.random.default_rng(4).normal(size=6000)).astype("<f8").tobytes())
    done = subprocess.run([exe, tmp_path / "in"], stdout=subprocess.PIPE, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[:300]


def test_parts_are_cheap(binary, tmp_path):
    """Each part starts from what the first one learned, so many threads take little more than one."""
    for name, most in {"changing rows, long": 1.04, "log, long": 1.04, "photo, gray": 1.05, "photo": 1.05}.items():
        size = []
        for threads in (1, 16):
            (tmp_path / "in").write_bytes(CASES[name])
            subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "packed")], check=True, capture_output=True, timeout=60, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
            size.append((tmp_path / "packed").stat().st_size)
        assert size[1] < most * size[0], (name, size)


def packed_runs(seed: int) -> bytes:
    """Streams of long runs, some between other bytes, with other settings each time."""
    rng = random.Random(seed)
    out = b""
    for _ in range(rng.randint(1, 3)):
        longest, share = rng.choice([700, 700, 4000, 40000]), rng.choice([0.5, 0.8, 0.97, 1])
        size, plain = rng.randint(20000, 900000), b""
        while len(plain) < size:
            plain += bytes([rng.choice(b"\0\0 a\xff")]) * rng.randint(1, longest) if rng.random() < share else rng.randbytes(rng.randint(1, 60))
        packer = zlib.compressobj(rng.randint(1, 9), zlib.DEFLATED, -15, rng.randint(1, 9), rng.choice([0, 0, 1, 2, 2, 3, 4]))
        for at in range(0, len(plain), step := rng.randint(3000, 200000)):
            out += packer.compress(plain[at:at + step])
            if rng.random() < 0.3:
                out += packer.flush(zlib.Z_SYNC_FLUSH)
        out += packer.flush() + rng.randbytes(9)
    return out


def test_packed_runs(binary, tmp_path):
    """Matches that reach far beyond what was looked at wrote outside of a buffer, and those that reach beyond a block
    made choices by memory that was never written, so that some streams didn't come back. Found by a PDF file."""
    for seed in range(60):
        (tmp_path / "in").write_bytes(packed_runs(seed))
        assert forge.fault(str(binary), tmp_path / "in", 20) == "", seed


def test_streams_of_no_use(binary, tmp_path):
    """A stream of many small blocks that no packer's habit fits was unpacked anew from each block: 16 s for 400 KB."""
    rng = random.Random(4)
    packer = zlib.compressobj(9, zlib.DEFLATED, -15, 1, zlib.Z_HUFFMAN_ONLY)
    out = b""
    for _ in range(3000):
        out += packer.compress(b"".join(bytes([rng.choice(b"\0\0\0\0 a")]) * rng.randint(1, 400) for _ in range(5))) + packer.flush(zlib.Z_SYNC_FLUSH)
    (tmp_path / "in").write_bytes(out)
    assert forge.fault(str(binary), tmp_path / "in", 8) == ""


def test_streams_on_other_builds(binary, plain_binary, tmp_path):
    """Runs that begin right before a block's end, in streams packed without matches. There the vector code could take a match that
    doesn't exist, and the plain code didn't, so 1 in 7 of these didn't come back on a processor of the other kind. Found by the port to Rattle."""
    for seed in range(80):
        rng, plain = random.Random(seed), b""
        while len(plain) < 30000:
            plain += bytes(min(255, int(rng.expovariate(0.03))) for _ in range(rng.randint(60, 300))) + bytes([rng.randrange(256)]) * rng.randint(40, 90)
        packer = zlib.compressobj(9, zlib.DEFLATED, -15, rng.randint(1, 3), zlib.Z_HUFFMAN_ONLY)
        (tmp_path / "in").write_bytes(packer.compress(plain) + packer.flush())
        assert forge.fault(str(binary), tmp_path / "in", 20, str(plain_binary)) == "", seed
        assert forge.fault(str(plain_binary), tmp_path / "in", 20, str(binary)) == "", seed


def test_nearest_match_is_not_itself(binary, tmp_path):
    """Where zlib starts afresh, its matches differ from what is expected. The search for the nearest one could find the string itself,
    and took that for none: 57,062 bytes in place of 43,362. Found by the port to Rattle, whose arithmetic is checked."""
    plain = csv_numbers(9000)
    packer = zlib.compressobj(6, zlib.DEFLATED, -15)
    data = b"".join(packer.compress(plain[i:i + 20000]) + packer.flush(zlib.Z_FULL_FLUSH) for i in range(0, len(plain), 20000)) + packer.flush()
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True)
    assert back.read_bytes() == data
    assert packed.stat().st_size < 46000


def test_records_of_a_head_alone(binary, tmp_path):
    """Records without a field: the decoder put the end of the head before the length, so none of these came back. Found by made-up data in a checked build."""
    rng = random.Random(6)
    for n in (2100, 2734):
        records = [rng.choice((b"\xa5\x21\x04\0", b"\0\0\0\0")) + b"\x03\0\0\0" for _ in range(n)]
        (tmp_path / "in").write_bytes(bytes.fromhex("f6716237c037e335d481a1703e8e3790") + b"".join(records))    # one record of another kind settles the padding
        assert forge.fault(str(binary), tmp_path / "in", 20) == "", n


def test_variations(binary, plain_binary):
    """Pieces of all the cases above, cut and damaged, on both builds. `python fast/forge.py` runs far more of them."""
    assert forge.run(str(binary), 100, 102, limit=30, kind="varied") == []
    assert forge.run(str(binary), 60, 103, limit=30, other=str(plain_binary), kind="chained") == []


@pytest.mark.parametrize("width", [200, 290, 600])
def test_records_with_many_columns(binary, tmp_path, width):
    """A column beyond the 256th that decides a later one: its number was cut to 8 bits, and what had been packed could not be unpacked."""
    g, n = np.random.default_rng(3), 1500
    x = (g.integers(0, 256, width) + np.round(g.normal(0, 1.5, (n, width)))).astype(int)
    x = (np.where(g.random((n, width)) < 0.3, g.integers(0, 256, (n, width)), x) & 255).astype(np.uint8)
    a = g.integers(0, 40, n)
    f, out = (a * 37 + 11) % 251, []
    for i in range(n):
        b = x[i].tobytes()
        body = b[:-6] + bytes([a[i], a[i] * 7 & 255]) + b[-6:] + bytes([f[i], f[i] * 3 & 255]) + b[:5]
        out.append(b"\x51" + len(body).to_bytes(2, "big") + body)
    (tmp_path / "in").write_bytes(b"".join(out))
    assert forge.fault(str(binary), tmp_path / "in", 30) == ""


def test_damaged_streams_are_refused(binary, tmp_path):
    """What is damaged must end in an error, soon, on every path: no crash, no endless loop, and no output that differs."""
    rng = random.Random(9)
    env = dict(os.environ, OMP_NUM_THREADS="2")

    def one(job):
        k, name = job
        src, packed = tmp_path / f"in{k}", tmp_path / f"packed{k}"
        src.write_bytes(CASES[name])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60, env=env)
        whole, faults = packed.read_bytes(), []
        for t, (where, value, way) in enumerate(plan[name]):
            d = bytearray(whole)
            at = min(len(d) - 1, 9 + int(where ** 4 * len(d)))                     # more often near the start, where the settings are
            if way < 6:
                d[at] = value
            elif way < 8:
                del d[at:]
            else:
                d[at:at] = bytes([value]) * 3
            bad, back = tmp_path / f"bad{k}-{t}", tmp_path / f"back{k}-{t}"
            bad.write_bytes(d)
            r = subprocess.run([str(binary), "d", str(bad), str(back)], capture_output=True, timeout=30, env=env)
            if r.returncode < 0 or (r.returncode == 0 and back.read_bytes() != CASES[name]):
                faults.append((name, t, r.returncode))
        return faults

    plan = {name: [(rng.random(), rng.randrange(256), rng.randrange(10)) for _ in range(6)] for name in CASES}
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(one, enumerate(CASES)), []) == []
