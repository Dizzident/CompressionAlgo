"""Made-up data for testing the fast engine: every kind that it has a path for, in random shapes, joined and cut at random.

The real files of the benchmark are nearly all 1 MiB and well formed, and faults hid behind that: some short or odd inputs came back
wrong. Run it as `python fast/forge.py ENGINE COUNT [SEED [OTHER [KIND]]]`, where ENGINE is a build of fast.c. Every input is packed in one
process and restored in another, by OTHER if that is given and not "": a build for other processors. KIND makes only one kind of data, such as
`chained`, `wide` or `varied`. It prints what failed, and `make(seed, number, KIND)` gives such an input again.
"""

import os
import subprocess
import sys
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MOST = 400_000


def column(g: np.random.Generator, n: int) -> np.ndarray:
    """One channel of a table."""
    size = float(2 ** g.uniform(0, 20))
    t = np.arange(n)
    match int(g.integers(0, 13)):
        case 0: return np.cumsum(g.normal(0, size ** 0.5, n))
        case 1: return size * np.sin(t * g.uniform(0.001, 3) + 1) + g.normal(0, g.uniform(0, 3), n)
        case 2: return t * g.integers(1, 99) + g.integers(0, 1 << 20)
        case 3: return np.sort(g.integers(0, int(size) + 2, n))
        case 4: return g.integers(0, int(size) + 2, n)
        case 5: return walk(g, np.sort(g.integers(-32768, 32768, int(g.integers(2, 3000)))), n)       # values with gaps
        case 6: return np.zeros(n) + g.integers(-5, 300)
        case 7: return (3.0 * t ** 3 - 50.0 * t ** 2 + 7.0 * t) % 2 ** 31
        case 8: return np.repeat(g.integers(0, 1000, n // 7 + 1), 7)[:n]
        case 9: return g.integers(0, 2, n) * int(size)
        case 10: return walk(g, np.sort(g.choice(256, int(g.integers(100, 256)), False)) - 128, n)    # the same, in a byte
        case 11: return np.where(g.random(n) < 0.02, g.integers(-1 << 30, 1 << 30, n), np.cumsum(g.integers(-2, 3, n)))
        case _: return np.round(size * g.standard_normal(n))


def walk(g, values: np.ndarray, n: int) -> np.ndarray:
    m = len(values)
    return values[np.clip(np.cumsum(g.normal(0, m / 60, n)) + m / 2, 0, m - 1).astype(int)]


def table(g, size: int) -> bytes:
    count = int(g.integers(1, 9))
    widths = [int(g.choice([1, 2, 2, 4, 4, 8])) for _ in range(count)]
    if g.random() < 0.6:
        widths = [widths[0]] * count
    n = max(2, size // sum(widths))
    out, before = [], None
    for w in widths:
        x = column(g, n)
        if before is not None and g.random() < 0.35:      # computed from the column before
            x = before * g.integers(-3, 4) + (before % 1000) ** 2 * g.integers(0, 2) + g.integers(-9, 9)
        before = x
        order = "<" if g.random() < 0.75 else ">"
        if g.random() < 0.2 and w >= 4:
            cells = (x * float(g.choice([0.01, 0.1, 1 / 3, np.pi / 648000, 1 / 64, 1e-6]))).astype(f"{order}f{w}")
        else:
            whole = np.nan_to_num(x).astype(np.int64) & ((1 << 8 * w) - 1 if w < 8 else -1)
            cells = whole.view(np.uint64).astype(f"{order}u{w}")
        out.append(np.frombuffer(cells.tobytes(), np.uint8).reshape(n, w))
    return np.hstack(out).tobytes()


def picture(g, size: int) -> bytes:
    planes, width, w = int(g.choice([1, 1, 3, 4])), int(g.integers(17, 700)), int(g.choice([1, 1, 2]))
    y, x = np.mgrid[0:max(3, size // (width * planes * w)), 0:width]
    p = np.stack([60 * np.sin(x / g.uniform(3, 90) + y / g.uniform(3, 90)) + g.normal(0, g.uniform(0, 6), x.shape) + 90 for _ in range(planes)], 2)
    if w == 1:
        return p.clip(0, 255).astype("u1").tobytes()
    return (p * g.integers(1, 200)).clip(0, 65535).astype(g.choice(["<u2", ">u2"])).tobytes()


def words(g, size: int) -> bytes:
    known = [bytes(g.integers(97, 123, int(g.integers(2, 9)), dtype=np.uint8)) for _ in range(300)]
    return b" ".join(known[k] for k in (g.pareto(1.1, size // 5) * 3).astype(int) % 300)


def numbers_as_text(g, size: int) -> bytes:
    n = max(3, size // 30)
    columns = [(column(g, n), int(g.integers(0, 5))) for _ in range(int(g.integers(1, 5)))]
    return b"\n".join(b",".join(b"%.*f" % (d, x[i] / 10 ** d) for x, d in columns) for i in range(n))


def page(g, size: int) -> bytes:
    width = int(g.integers(9, 260))
    dots = np.cumsum(g.normal(0, 1, (max(2, size // width), width * 8)), 1) > 0
    return np.packbits(dots ^ (g.random(dots.shape) < 0.01), 1).tobytes()


def letters(g, size: int) -> bytes:
    return bytes(g.choice(np.frombuffer(b"ACGT", np.uint8)[:int(g.integers(1, 5))], size))


def noise(g, size: int) -> bytes:
    return g.bytes(size)


def runs(g, size: int) -> bytes:
    return b"".join(bytes([int(g.integers(0, 256))]) * int(g.integers(1, 400)) for _ in range(size // 200 + 1))


def deflated(g, size: int) -> bytes:
    """Streams as in archives, documents and PNG files, of long runs above all, with other bytes between them."""
    out = b""
    for _ in range(int(g.integers(1, 6))):
        plain = b"".join(PLAIN[int(g.integers(0, len(PLAIN)))](g, int(size * 2 ** g.uniform(-2, 3))) for _ in range(int(g.integers(1, 4))))
        packer = zlib.compressobj(int(g.integers(0, 10)), zlib.DEFLATED, int(g.choice([-15, -15, 15, 31, -9])), int(g.integers(1, 10)), int(g.choice([0, 0, 0, 1, 2, 3, 4])))
        for at in range(0, len(plain), step := int(g.integers(1000, 1 << 20))):
            out += packer.compress(plain[at:at + step])
            if g.random() < 0.3:
                out += packer.flush(int(g.choice([zlib.Z_SYNC_FLUSH, zlib.Z_FULL_FLUSH])))
        out += packer.flush()
        if g.random() < 0.3:
            out = out[:-int(g.integers(1, 40))]              # cut off
        out += g.bytes(int(g.integers(0, 30))) + (words(g, 200) if g.random() < 0.5 else b"")
    return out


PLAIN = [table, picture, words, numbers_as_text, page, letters, runs, runs, runs]


def chained(g, size: int) -> bytes:
    """Records that say how long they are, of a few kinds: some lack bytes that the others have, and some are built in another way."""
    before, wide, big = int(g.integers(1, 5)), int(g.integers(1, 4)), int(g.integers(0, 2))
    pad, less = int(g.choice([1, 2, 4, 8])), int(g.integers(0, 3)) * int(g.integers(0, 6))
    kinds = g.integers(0, 256, int(g.integers(1, 5)))
    lacks = np.where(np.arange(len(kinds)) > 0, g.integers(0, 5, len(kinds)), 0)
    fields = [int(k) for k in g.choice([0, 1, 2, 4, 4, 8], int(g.integers(0, 7)))]                      # 0 is a string
    names = [bytes(g.integers(97, 123, int(k)).astype(np.uint8)) for k in g.integers(1, 20, int(g.choice([3, 40, 400])))]
    few = g.integers(0, 1 << 31, int(g.integers(1, 40)))
    step, odd, zeros = float(g.uniform(8, 5000)), float(g.choice([0, 0.01, 0.08])), float(g.choice([0, 0.3]))
    out, i = [], 0
    total = 0
    while total < size and i < 60_000:
        k = int(g.integers(0, len(kinds))) if g.random() < 0.3 else 0
        body = b""
        for j, f in enumerate(fields):
            if f == 0:
                name = names[int(g.integers(0, len(names)))]
                body += bytes([len(name)]) + name
            else:
                v = [i, int(few[i * (j + 1) % len(few)]), int(step * int(g.integers(0, 9000))), int(g.integers(0, 1 << 31))][j % 4]
                body += (0 if g.random() < zeros else v).to_bytes(8, "little")[:f]
        body = body[int(lacks[k]):]
        if g.random() < odd:
            body = g.bytes(int(g.integers(0, 40)))
        length = max(0, len(body) + before + wide - less) if less else len(body)
        head = bytes([int(kinds[k])]) + bytes(before - 1)
        r = head + (length % 256 ** wide).to_bytes(wide, "big" if big else "little") + body
        whole = -(-(before + wide + length) // pad) * pad
        r = (r + bytes(max(0, whole - len(r))))[:whole] if whole >= len(head) + wide else r
        out.append(r)
        total += len(r)
        i += 1
    return b"".join(out)


def wide(g, size: int) -> bytes:
    """Records that say how long they are, with up to 700 bytes each: a column may decide one that is hundreds of bytes away."""
    width, few, noise = int(g.integers(60, 700)), int(g.integers(2, 60)), float(g.uniform(0, 0.5))
    n = max(300, min(2500, size // width))
    x = g.integers(0, 256, width) + np.round(g.normal(0, float(g.uniform(0.2, 3)), (n, width))).astype(int)
    x = np.where(g.random((n, width)) < noise, g.integers(0, 256, (n, width)), x) & 255
    for _ in range(int(g.integers(1, 5))):                                                              # what decides, and what is decided
        a, first = g.integers(0, few, n), int(g.choice([0, width // 2]))
        i, j = (int(k) for k in np.sort(g.integers(first, width - 1, 2)))
        x[:, i], x[:, i + 1] = a, a * 7 & 255
        x[:, j] = (a * 37 + 11) % 251
        if g.random() < 0.7:
            x[:, j + 1] = x[:, j] * 3 & 255
    order = "big" if g.random() < 0.5 else "little"
    names = [bytes([k]) + g.integers(97, 123, k).astype(np.uint8).tobytes() for k in map(int, g.integers(1, 12, 50))]
    tail = [names[int(k)] for k in g.integers(0, 50, n)]                                                # so they aren't all of the same length
    return b"".join(b"\x51" + (width + len(t)).to_bytes(2, order) + r.tobytes() + t for r, t in zip(x.astype(np.uint8), tail))


def varied(g, size: int) -> bytes:
    """A piece of what the tests are made of, which has a case for every path, with some of it cut, damaged, repeated or replaced."""
    if not CORPUS:
        with LOCK:
            if not CORPUS:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
                import test_fast
                CORPUS.extend(sorted((name, data) for name, data in test_fast.CASES.items() if len(data) > 1000))
    data = CORPUS[int(g.integers(0, len(CORPUS)))][1]
    if g.random() < 0.7:
        length = min(len(data), int(len(data) * 2 ** g.uniform(-4, 0)))
        at = int(g.integers(0, len(data) - length + 1))
        data = data[at:at + length]
    for _ in range(int(g.choice([0, 0, 1, 1, 2, 5]))):
        at = int(g.integers(0, len(data)))
        length = min(len(data) - at, int(2 ** g.uniform(0, 14)))
        match int(g.integers(0, 6)):
            case 0: data = data[:at] + data[at + length:]
            case 1: data = data[:at] + g.bytes(length) + data[at + length:]
            case 2: data = data[:at] + data[at:at + length] + data[at:]
            case 3: data = data[:at] + bytes([g.integers(0, 256)]) + data[at + 1:]
            case 4: data = data[:at] + bytes(length) + data[at + length:]
            case _: data = data[:at] + CORPUS[int(g.integers(0, len(CORPUS)))][1][:length] + data[at:]
        data = data or b"?"
    return data


def field(g, n: int, known: list[bytes]) -> list[bytes]:
    """One column of a table in text, in one of the ways that programs write values."""
    x, places = column(g, n), int(g.integers(0, 18))
    x = np.nan_to_num(x)
    match int(g.integers(0, 16)):
        case 0: return [b"%d" % int(v) for v in x]
        case 1: return [b"%.*f" % (places, v / 10 ** (places // 3)) for v in x]
        case 2: return [b"%r" % float(np.float32(v / 7)) for v in x]                      # the nearest double of a float
        case 3: return [str(np.float32(v / 7)).encode() for v in x]
        case 4: return [b"%.*g" % (places + 1, v * 10.0 ** int(g.integers(-40, 40))) for v in x]
        case 5: return [b"%0*d" % (places + 1, abs(int(v))) for v in x]
        case 6: return [b"%s%d" % (known[0], i) for i in range(n)]
        case 7: return [known[int(k) % len(known)] for k in g.pareto(1.1, n) * 3]
        case 8: return [b'"%s"' % known[int(k) % len(known)].title() for k in g.integers(0, len(known), n)]
        case 9: return [b"2024-%02d-%02d %02d:%02d:%02d" % (1 + i // 2500 % 12, 1 + i // 90 % 28, i // 60 % 24, i % 60, int(v) % 60) for i, v in enumerate(x)]
        case 10: return [b"%d.%d.%d.%d" % tuple(g.integers(0, 256, 4)) for _ in range(n)]
        case 11: return [g.bytes(int(g.integers(1, 12))).hex().encode() for _ in range(n)]
        case 12: return [bytes(g.integers(48, 58, int(g.integers(1, 100)), dtype=np.uint8)) for _ in range(n)]   # longer than a token
        case 13: return [b"." * int(g.integers(0, 60)) + b"%d." % int(v) for v in x]
        case 14: return [(b"" if g.random() < 0.5 else b"-0.0") for _ in range(n)]
        case _: return [b"_".join(known[int(k)] for k in g.integers(0, len(known), int(g.integers(1, 9)))) for _ in range(n)]


def values(g, size: int) -> bytes:
    """Tables, logs and records in text."""
    known = [bytes(g.integers(97, 123, int(g.integers(1, 14)), dtype=np.uint8)) for _ in range(int(g.choice([2, 30, 900])))]
    if g.random() < 0.2:
        known += ["\u00e9t\u00e9".encode(), "\u6771\u4eac".encode(), b"\xff\xfe"]
    count = int(g.integers(1, 9))
    n = max(2, size // (count * 9))
    columns = [field(g, n, known) for _ in range(count)]
    end = [b"\n", b"\n", b"\n", b"\r\n", b";", b"\n\n"][int(g.integers(0, 6))]
    match int(g.integers(0, 4)):
        case 0 | 1: out = end.join([b",", b"\t", b" ", b", ", b"|"][int(g.integers(0, 5)) if i == 0 else 0].join(r) for i, r in enumerate(zip(*columns)))
        case 2: out = b"[" + (b"," + end).join(b"{" + b", ".join(b'"%s": %s' % (known[j % len(known)], c) for j, c in enumerate(r)) + b"}" for r in zip(*columns)) + b"]"
        case _: out = end.join(b"[%s] %s: %s" % (r[0], known[i % 3 % len(known)], b" ".join(c if g.random() < 0.9 else b"" for c in r[1:])) for i, r in enumerate(zip(*columns)))
    return out[:size] + (end if g.random() < 0.5 else b"")


CORPUS: list[tuple[str, bytes]] = []
LOCK = threading.Lock()
def related(g, size: int) -> bytes:
    """Rows of text whose fields follow from others: by a key, by a sum, a product or a ratio, or as in the row before. Some are empty, huge or no numbers."""
    end = b"\n" if g.random() < 0.8 else b"}"
    sep = [b",", b",", b"\t", b";", b"|", b" ", b'","', b'": "'][int(g.integers(0, 8))]
    ways = g.integers(0, 10, int(g.integers(1, 40)))
    names = [bytes(g.integers(97, 123, int(g.integers(0, 12)), dtype=np.uint8)) for _ in range(int(g.integers(2, 200)))]
    scale, places, gaps, odd = 10.0 ** g.integers(-3, 22, len(ways)), g.integers(0, 12, len(ways)), g.choice([0, 0, 0.02, 0.3]), g.choice([0, 0, 0.002, 0.05])
    pairs = [[names[int(k)] for k in g.integers(0, len(names), len(names))] for _ in ways]
    out, total, last, cells = [], 0, np.zeros(len(ways)), []
    while total < size:
        key, now, row = int(g.integers(0, len(names))), np.zeros(len(ways)), []
        for c, way in enumerate(ways):
            a, b = (now[int(k)] for k in g.integers(0, c + 1, 2)) if g.random() < 0.05 else (now[c - 1], now[c // 2])
            v = [None, None, last[c] + 1, last[c] + g.normal() * scale[c] / 100, g.normal() * scale[c], a + b, a * b, a / b if b else 0, last[c], -a][way]
            if way == 0:
                cell = names[key]
            elif way == 1:
                cell = pairs[c][key]
            else:
                now[c] = v if abs(v) < 1e300 else 0
                cell = b"%.*f" % (int(places[c]), now[c]) if abs(now[c]) < 1e25 else b"%g" % now[c]
            if g.random() < gaps:
                cell = b""
            if g.random() < odd:
                cell = [b"nan", b"-", b"9" * int(g.integers(1, 400)), b"0." + b"0" * 60 + b"1", b"-0", b"1e308", b"\xff\x00", end][int(g.integers(0, 8))]
            row.append(cell)
        last = now
        cells = row if not cells or g.random() > 0.02 else cells       # now and then the whole row again
        out.append(sep.join(cells) + end)
        total += len(out[-1])
    return b"".join(out)[:size]


def rounded(g, size: int) -> bytes:
    """Numbers that were rounded twice, or whose values leave gaps for another reason, in words of every form, with other data around them."""
    form = str(g.choice(["<i2", ">i2", "<u2", ">u2", "<i4", ">i4", "<f4", ">f4", "<i8", "<f8", ">f8"]))
    across, step = int(g.choice([1, 1, 2, 3, 40, 97])), 10.0 ** g.uniform(-2.5, 0.3)
    n = max(across, size // int(form[2]))
    x = np.cumsum(g.normal(0, step, (n // across + 1, across)), 0) + np.sin(np.arange(across) / 7) * step * 9 + g.choice([0, 0, 20, 280])
    match int(g.integers(0, 5)):
        case 0: y = np.floor(np.round(x, 1).astype(np.float32) * np.float32(100))
        case 1: y = np.round((np.round(x * 1.8 + 32) - 32) / 1.8 * 10)
        case 2: y = np.round(x * 9) * int(g.integers(3, 90))
        case 3: y = np.round(np.exp(np.round(x * 4) / 40) * 50)
        case _: y = np.round(x, 1) if form[1] == "f" else np.round(x * 100)
    y = np.where(g.random(y.shape) < g.choice([0, 0, 0.001, 0.05]), g.choice([-9999, 32767, 0]), y)
    if form[1] != "f":
        y = np.clip(y, np.iinfo(form).min, np.iinfo(form).max // 2 * 2 if form[2] != "8" else 2.0**62)
    around = [bytes(g.integers(0, 256, int(g.choice([0, 0, 1, 3, 700, 5000])), dtype=np.uint8)) for _ in range(2)]
    with np.errstate(all="ignore"):
        return around[0] + np.nan_to_num(y).astype(form).tobytes()[: n * int(form[2]) - int(g.integers(0, 3))] + around[1]


KINDS = [rounded, rounded, related, related, table, table, table, table, picture, words, numbers_as_text, page, letters, noise, runs, deflated, deflated, chained, chained, varied, varied, values, values, values, wide]


def make(seed: int, number: int, kind: str = "") -> bytes:
    """Input `number` of a seed: of all kinds, or of one, whole and long enough for the paths that need 16 KB."""
    g = np.random.default_rng([seed, number])
    if kind:
        with np.errstate(all="ignore"):
            return globals()[kind](g, int(20000 * 2 ** g.uniform(0, 3)))
    out = b""
    with np.errstate(all="ignore"):
        for _ in range(int(g.choice([1, 1, 1, 2, 3]))):
            out += KINDS[int(g.integers(0, len(KINDS)))](g, int(300 * 2 ** g.uniform(0, 9.3)))
    if g.random() < 0.3:
        out = g.bytes(int(g.integers(1, 60))) + out
    if g.random() < 0.4:
        out = out[int(g.integers(0, 9)):len(out) - int(g.integers(0, 9))]
    return out[:MOST]


def fault(engine: str, file: Path, limit: int, other: str = "") -> str:
    """Compresses and restores in two processes, where memory that was never written holds other values, so a choice that depends on it shows.
    `other` restores, if it is given: a build for another processor has to read the same stream."""
    packed, back = file.with_suffix(".packed"), file.with_suffix(".back")
    try:
        for step, source, target, junk in (("c", file, packed, "85"), ("d", packed, back, "202")):
            env = dict(os.environ, OMP_NUM_THREADS="1", MALLOC_PERTURB_=junk, GLIBC_TUNABLES=f"glibc.malloc.perturb={junk}")
            r = subprocess.run([other or engine if step == "d" else engine, step, source, target], capture_output=True, text=True, timeout=limit, env=env)
            if r.returncode:
                return f"{step}: exit {r.returncode} {r.stderr[-1500:]}".strip()
        return "" if back.read_bytes() == file.read_bytes() else "wrong bytes"
    except subprocess.TimeoutExpired:
        return "no end"
    finally:
        packed.unlink(missing_ok=True)
        back.unlink(missing_ok=True)


def run(engine: str, count: int, seed: int, workers: int = 4, limit: int = 15, other: str = "", kind: str = "") -> list[tuple[int, int, str]]:
    """The number, size and fault of each input that didn't come back."""
    with tempfile.TemporaryDirectory() as folder:
        def one(number: int) -> tuple[int, int, str]:
            file = Path(folder) / str(number)
            file.write_bytes(data := make(seed, number, kind))
            why = fault(engine, file, limit, other)
            file.unlink()
            return number, len(data), why
        with ThreadPoolExecutor(workers) as pool:
            return [r for r in pool.map(one, range(count)) if r[2]]


if __name__ == "__main__":
    engine, count, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
    other, kind = (sys.argv[4:] + ["", ""])[:2]
    failed = run(engine, count, seed, other=other, kind=kind)
    print(f"seed {seed}: {count} inputs{f' of {kind}' if kind else ''}, {len(failed)} failed")
    for number, size, why in failed:
        print(f"  make({seed}, {number}), {size} bytes: {why}")
    sys.exit(bool(failed))
