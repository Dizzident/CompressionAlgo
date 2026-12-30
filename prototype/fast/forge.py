"""Made-up data for testing the fast engine: every kind that it has a path for, in random shapes, joined and cut at random.

The real files of the benchmark are nearly all 1 MiB and well formed, and faults hid behind that: some short or odd inputs came back
wrong. Run it as `python fast/forge.py ENGINE COUNT [SEED [OTHER [KIND]]]`, where ENGINE is a build of fast.c. Every input is packed in one
process and restored in another, by OTHER if that is given and not "": a build for other processors. KIND makes only one kind of data, such as
`chained`, `wide`, `calls`, `linked`, `printed`, `spelled`, `two_bytes`, `cosines`, `scanned`, `marked`, `video`, `sorted_blocks`, `colors`, `drawn`, `varied` or `long`, which is 2 to 4 MiB and packed and restored
by several threads. It prints what failed, and `make(seed, number, KIND)` gives such an input again.
"""

import base64
import bisect
import bz2
import io
import os
import struct
import subprocess
import sys
import tempfile
import threading
import zipfile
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


def repeated(g, size: int) -> bytes:
    """Noise in which some stretches come again, near or far, short or long. Some of them run into themselves."""
    out = bytearray(noise(g, max(64, size // 4)))
    while len(out) < size:
        if g.random() < 0.5:
            out += noise(g, int(2 ** g.uniform(0, 12)))
        else:
            start = len(out) - int(2 ** g.uniform(0, np.log2(len(out))))
            for i in range(int(2 ** g.uniform(2, 11))):
                out.append(out[start + i])
    return bytes(out)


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


def with_noise(g, size: int) -> bytes:
    """Streams of zlib and bzip2 that hold logs, and in them some thousand bytes of noise now and then, as an archive of texts holds small pictures."""
    acts, now, out = [b"GET /index", b"GET /static/app.js", b"POST /api/v1/items", b"PUT /api/v1/user"], 1_700_000_000, bytearray()
    for _ in range(int(g.integers(1, 4))):
        long, every, part, text = int(5 * size * 2 ** g.uniform(0, 4)), int(100_000 * 2 ** g.uniform(0, 2)), int(2_100 * 2 ** g.uniform(0, 1.5)), bytearray()
        while len(text) < long:
            for step, node, act, says, took in zip(*(x.tolist() for x in (g.integers(0, 3, every // 40), g.exponential(12, every // 40).astype(int), g.integers(0, 4, every // 40), g.choice([200, 200, 304, 404], every // 40), g.exponential(500, every // 40).astype(int)))):
                now += step
                text += b"%d node-%02d %s %d %d\n" % (now, min(node, 59), acts[act], says, took)
            if g.random() < 0.8: text += g.bytes(part)
        out += g.bytes(int(g.integers(0, 300)))
        if g.random() < 0.3: out += bz2.compress(bytes(text), int(g.choice([1, 9])))
        else:
            packer, step = zlib.compressobj(int(g.choice([1, 6, 9])), zlib.DEFLATED, int(g.choice([15, -15, 31]))), int(g.choice([7_000, 1 << 30]))
            for at in range(0, len(text), step): out += packer.compress(bytes(text[at : at + step]))
            out += packer.flush()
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


def marked(g, size: int) -> bytes:
    """Streams with a checksum and lengths behind each, after a mark, and LZW streams between them. Some begin with the last byte of such a number, as their first one says how wide the symbols are."""
    order, count, lengths, mark = str(g.choice(["<", ">"])), int(g.integers(3, 40)), int(g.integers(0, 3)), g.bytes(4)
    form, ahead, out = int(g.choice([-15, 15])), g.random() < 0.3, bytearray(g.bytes(int(g.integers(0, 60))))
    for _ in range(count):
        near = g.random() < 0.4 and (order == ">" or not lengths)      # with the lowest byte first, a length ends with 0
        plain, level = words(g, int(g.integers(300, 2 * size // count + 600))), int(g.choice([1, 6, 9]))
        for k in range(1000):                            # until a number ends with 2 to 8
            text = plain + (b" " * k if lengths == 2 else b" %d" % k)
            if near and lengths != 1 and not 2 <= (len(text) & 255 if lengths else struct.pack(order + "I", zlib.crc32(text))[-1]) <= 8: continue
            packer = zlib.compressobj(level, zlib.DEFLATED, form)
            stream = packer.compress(text) + packer.flush()
            numbers = struct.pack(order + "I" * (lengths + 1), zlib.crc32(text), *[len(stream), len(text)][:lengths])
            if not near or 2 <= numbers[-1] <= 8: break
        out += mark + numbers + stream if ahead else stream + mark + numbers
        if g.random() < 0.3 or near and not ahead:
            bits = numbers[-1] if near and 2 <= numbers[-1] <= 8 else int(g.integers(2, 9))
            drawn = lzw((g.integers(0, 1 << bits, int(g.integers(200, 3000))) // int(g.integers(1, 4))).astype(np.uint8).tobytes(), bits, 255, int(g.choice([100, 3837, 10**9])), bool(g.integers(0, 2)))
            out += drawn[near and numbers[-1] == bits and not ahead:]
        out += g.bytes(int(g.integers(0, 12))) if g.random() < 0.5 else b""
    return bytes(out)


def archives(g, size: int) -> bytes:
    """Zip files, with checksums and lengths before or after each file and again in the list at the end; now and then damaged."""
    class Pipe(io.RawIOBase):                            # can't be gone back in, so the lengths come after the data
        def writable(self): return True
        def write(self, more): held.extend(bytes(more)); return len(more)
    held, files, seek = bytearray(), int(g.choice([2, 3, 4, 10, 60])), io.BytesIO()
    after = bool(g.integers(0, 2))
    with zipfile.ZipFile(Pipe() if after else seek, "w") as z:
        for i in range(files):
            entry = zipfile.ZipInfo("abcdefgh"[:int(g.integers(1, 9))] * int(g.integers(1, 4)) + str(i), (2026, int(g.integers(1, 13)), 1, int(g.integers(0, 24)), 0, 0))
            entry.compress_type = zipfile.ZIP_STORED if g.random() < 0.1 else zipfile.ZIP_DEFLATED
            z.writestr(entry, PLAIN[int(g.integers(0, len(PLAIN)))](g, int(g.integers(1, 2 + 2 * size // files))), compresslevel=int(g.integers(1, 10)))
    out = bytes(held) if after else seek.getvalue()
    if g.random() < 0.2:
        out = out[:int(g.integers(len(out) // 2, len(out)))]
    if g.random() < 0.2:
        damaged = bytearray(out)
        for at in g.integers(0, len(out), int(g.integers(1, 9))):
            damaged[at] ^= int(g.integers(1, 256))
        out = bytes(damaged)
    return out + (out[:int(g.integers(0, len(out)))] if g.random() < 0.1 else b"")


def pictures(g, size: int) -> bytes:
    """Pictures as PNG and others pack them: rows as differences from their neighbors, deflated, and often cut into pieces with a few bytes between them."""
    out = b""
    for _ in range(int(g.integers(1, 4))):
        deep, wide = int(g.choice([1, 2, 3, 3, 4, 4, 6, 8])), int(g.integers(5, 700))
        rows = max(int(size * 2 ** g.uniform(-1, 3)) // (wide * deep), int(g.integers(1, 40)))
        y, x, c = np.mgrid[0:rows, 0:wide, 0:deep]
        px = 128 + g.uniform(0, 90) * np.sin(y / g.uniform(5, 200) + c) + g.uniform(0, 90) * np.cos(x / g.uniform(5, 200) - c)
        if g.random() < 0.6:
            px += g.normal(0, g.uniform(0.2, 9), px.shape)
        for _ in range(int(g.integers(0, 20))):
            px[int(g.integers(0, rows)):, int(g.integers(0, wide)):][:int(g.integers(1, 90)), :int(g.integers(1, 90))] = g.integers(0, 256, deep)
        v = np.clip(px, 0, 255).astype(np.uint8).reshape(rows, wide * deep).astype(int)
        left, above, corner = np.zeros_like(v), np.zeros_like(v), np.zeros_like(v)
        left[:, deep:], above[1:], corner[1:, deep:] = v[:, :-deep], v[:-1], v[:-1, :-deep]
        a, b, d = abs(above - corner), abs(left - corner), abs(left + above - 2 * corner)
        near = np.where((a <= b) & (a <= d), left, np.where(b <= d, above, corner))
        ways = g.choice(int(g.integers(1, 6)), rows) if g.random() < 0.8 else g.choice(int(g.integers(1, 256)), rows)     # sometimes none that there is
        plain = b"".join(bytes([w]) + ((v[i] - (0, left[i], above[i], (left[i] + above[i]) // 2, near[i])[w % 5]) & 255).astype(np.uint8).tobytes() for i, w in enumerate(ways.tolist()))
        plain += g.bytes(int(g.integers(0, 50))) if g.random() < 0.2 else b""
        packer = zlib.compressobj(int(g.integers(1, 10)), zlib.DEFLATED, int(g.choice([-15, 15, 15, 15])), int(g.integers(7, 10)), int(g.choice([0, 0, 1, 1, 1, 2, 3])))
        stream = packer.compress(plain) + packer.flush()
        if g.random() < 0.7:
            mark, sizes = g.bytes(4), [int(g.integers(1, 20000)) for _ in range(int(g.choice([1, 1, 2, 5])))]
            between, at, k = int(g.choice([8, 8, 8, 4, 0, 12, 2, 6, 16, 5])), 0, 0
            while at < len(stream):
                out += mark + stream[at:at + sizes[k % len(sizes)]] + g.bytes(between)
                at, k = at + sizes[k % len(sizes)], k + 1
        else:
            out += stream
        if g.random() < 0.15:
            out = out[:-int(g.integers(1, len(out)))]        # cut off
        elif g.random() < 0.1:
            at = int(g.integers(0, len(out)))
            out = out[:at] + g.bytes(3) + out[at + 3:]       # damaged
        out += g.bytes(int(g.integers(0, 30)))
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


# Where a word holds a distance: a size that says which kind it is, high byte first, the units, and the bits, from the low end. No processor has the first.
WORDS = [(4, 0, 2, 3, 24), (4, 0, 2, 0, 24), (4, 1, 2, 0, 24), (4, 0, 2, 0, 26), (4, 0, 2, 2, 24), (4, 1, 2, 2, 24), (4, 1, 2, 0, 16), (4, 0, 2, 5, 19),
         (4, 0, 2, 0, 16), (2, 0, 1, 0, 0), (2, 0, 1, 12, 20), (6, 1, 1, 0, 32), (8, 0, 0, 0, 0), (8, 0, 0, 0, 0),
         (12, 0, 12, 0, 0)]


def calls(g, size: int) -> bytes:
    """Something like a program: words that repeat, and calls that say how far away one of a few places is, in some of the bits of a word. Some
    calls lie across each other or are cut off, as they do in data that isn't a program, and then changing one can change what the next looks like."""
    size = max(size, 64)
    pool = g.integers(0, 256, (int(2 ** g.uniform(3, 10)), 4), dtype=np.uint8)
    b = bytearray(pool[(g.pareto(0.8, size // 4 + 2) * 4).astype(np.int64) % len(pool)].tobytes()[:size])
    for _ in range(int(g.choice([1, 1, 2, 3]))):
        width, high, unit, low, bits = WORDS[int(g.integers(0, len(WORDS)))]
        places = np.sort(g.integers(0, size, int(2 ** g.uniform(2, 9))))
        mark, step = int(g.integers(0, 2 ** 32)), int(g.choice([4, 4, 2, 2, 1]))
        start = 0x17 | (1 + mark % 31) << 7
        at = 0
        while (at := at + step * int(1 + g.exponential(2 ** g.uniform(1, 6)))) + 12 <= size:
            far = int(places[int(g.pareto(1) * 3) % len(places)]) - at >> unit
            if width == 2 and not low:                       # two words of 2 bytes, 11 bits in each
                word = (0xF000 | far >> 11 & 0x7FF) | (0xF800 | far & 0x7FF) << 16
            elif width == 2:                                 # its bits are in another order
                word = 0xEF | (far >> 19 & 1) << 31 | (far & 0x3FF) << 21 | (far >> 10 & 1) << 20 | (far >> 11 & 0xFF) << 12
            elif width == 6:
                b[at:at + 2] = b"\xc0\xe5"
                word, at = far & 0xFFFFFFFF, at + 2
            elif width == 8:                                 # 20 bits in one word and 12 in the next, which may be the first of another such pair
                if g.random() < 0.3:
                    b[at:at + 4] = (start | int(g.integers(0, 2 ** 20)) << 12).to_bytes(4, "little")
                    at, far = at + 4, far - 4
                top = far + 0x800 & 0xFFFFF000
                word = start | top
                b[at + 4:at + 8] = (start | mark % 31 + 1 << 15 | (far - top & 0xFFF) << 20).to_bytes(4, "little")
            elif width == 12:                                # a page of 4 KB, and then a call
                page = (at + (far << unit) + 0x40000 >> 12) - (at >> 12)
                word = 0x90000000 | (page & 3) << 29 | (page >> 2 & 0x7FFFF) << 5 | mark & 3
                b[at + 4:at + 8] = (0x94000000 | (int(places[int(g.pareto(1) * 3) % len(places)]) - at - 4 >> 2 & 0x3FFFFFF)).to_bytes(4, "little")
            else:
                field = (1 << bits) - 1 << low
                word = mark & ~field & 0xFFFFFFFF | far << low & field
            b[at:at + 4] = word.to_bytes(4, "big" if high else "little")
            if g.random() < 0.02:
                b[at + 2:at + 6] = b[at:at + 4]              # one across the other
    return bytes(b[:size])


def linked(g, size: int) -> bytes:
    """Lists of parts that lie one after the other: records that say how long they are, how far back their head is, and where a part starts and
    how long it is; a table that lists the same sorted; and rows with a begin and an end. In between is something like a program."""
    order, unit = str(g.choice(["little", "little", "big"])), int(g.choice([1, 2, 4, 16, 16, 32]))
    n = max(8, size // int(g.integers(30, 120)))
    lengths = (g.pareto(1.2, n) * 40 + 1).astype(np.int64) % 60000 // int(g.choice([1, 2, 4])) + 1
    starts, at = [], int(g.integers(0, 5000))
    for length in lengths:
        starts.append(at)
        at = (at + int(length) + unit - 1) // unit * unit + (int(g.integers(0, 3000)) if g.random() < 0.05 else 0)
    parts = list(zip(starts, map(int, lengths)))
    if g.random() < 0.3:
        parts = [parts[int(k)] for k in g.permutation(n)]
    word = lambda v: (int(v) & 0xFFFFFFFF).to_bytes(4, order)
    out, listed = bytearray(calls(g, int(g.integers(64, 6000)))), []
    out += bytes(-len(out) % 4)
    front = bool(g.integers(0, 2))
    if front:                                                # the table comes first, and is filled in later
        table = len(out)
        out += bytes(8 * n)
    relative, head = bool(g.integers(0, 4)), len(out)
    known = [g.bytes(4 * int(g.integers(0, 9))) for _ in range(int(g.integers(1, 40)))]
    for start, length in parts:
        if g.random() < 0.01:                                # a new head
            head = len(out)
            out += word(16) + word(0) + g.bytes(12)
        place = len(out)
        rest = known[int(g.pareto(1) * 4) % len(known)]
        listed.append((start, place))
        out += word(12 + len(rest)) + word(place + 4 - head) + word(start - (place + 8) if relative else start) + word(length) + rest
    out += word(0)
    rows = b"".join(word(a) + word(b) for a, b in sorted(listed))
    if front:
        out[table:table + 8 * n] = rows
    else:
        out += rows
    for start, length in sorted(parts):
        out += word(start) + word(start + length if n & 1 else length) + (word(start // 7 * 4) if n & 2 else b"")
    if g.random() < 0.3:
        at = int(g.integers(0, len(out)))
        out[at:at + int(g.integers(0, 9))] = g.bytes(int(g.integers(0, 9)))
    return bytes(out[:size * 4])


def printed(g, size: int) -> bytes:
    """Numbers as a program prints them that shows more digits than they have: of 32 or 64 bits, in one form or several, some of them a step or a few
    beside a short number, some with other digits altogether."""
    n = size // 20 + 8
    single = bool(g.integers(0, 2))
    digits, scale = int(g.integers(1, 8)), 10.0 ** g.integers(-3, 9)
    x = np.round(np.cumsum(g.normal(0, 1, n)) * scale / 100, digits) if g.integers(0, 2) else np.round(g.normal(0, scale, n), digits)
    if g.random() < 0.3:
        x[g.integers(0, n, n // 9 + 1)] = g.choice([0.0, -0.0, 1e22, 1e-7, 5e-324, 1.7976931348623157e308, 9007199254740993.0, np.inf, np.nan], n // 9 + 1)
    x = x.astype(np.float32) if single else x
    if not single and g.random() < 0.6:                      # as sums leave them
        steps = np.where(g.random(n) < g.choice([0.02, 0.3]), g.integers(-6, 7, n), 0)
        x = np.array([np.nextafter(v, np.inf * s) if abs(s) == 1 else v + s * np.spacing(v) if s and np.isfinite(v) else v for v, s in zip(x, steps)])
    odd = g.random(n) < g.choice([0, 0.01, 0.4])
    x = np.where(odd, g.normal(0, scale, n), x)
    forms = [lambda v: repr(float(v)), lambda v: "%.17g" % v, lambda v: "%.*g" % (int(g.integers(8, 18)), v), lambda v: "%.8f" % v, lambda v: "%.15f" % v,
             lambda v: "%.*f" % (int(g.integers(1, 23)), v), lambda v: "%.9e" % v, lambda v: "%.9g" % v]
    form = forms[int(g.integers(0, len(forms)))]
    spare = forms[int(g.integers(0, len(forms)))] if g.random() < 0.3 else form
    between = [", ", ",", "\n", " ", "],[", ";\t", "\u0001", "-"][int(g.integers(0, 8))]
    out = between.join((spare if g.random() < 0.1 else form)(v) for v in x).encode()
    if g.random() < 0.3:                                     # every byte occurs, so none is left to mark with
        out = bytes(range(256)) + out
    return out


def spelled(g, size: int) -> bytes:
    """A text with bytes spelled out in it: in base64 or hexadecimal digits, in a row, in lines or as a list; and with what only looks like that."""
    phrase = lambda: words(g, int(g.integers(5, 200)))
    def bytes_of(n: int) -> bytes:
        return [lambda: g.bytes(n), lambda: zlib.compress(words(g, 4 * n))[:n], lambda: words(g, n), lambda: bytes(n), lambda: bytes(g.integers(0, 5, n, dtype=np.uint8)),
                lambda: base64.b64encode(words(g, n))[:n], lambda: g.integers(0, 3000, n // 4 + 1).astype("<i4").tobytes()[:n]][int(g.integers(0, 7))]()
    width = int(g.choice([64, 76, 60, 0, 32, 20, 129, 48])) * int(g.choice([1, 1, 2]))
    line = [b"\n", b"\r\n", b"\\n", b"\n    ", b'" +\n  "', b"\\\n", b"\n" + b" " * 47, b"\n" + b" " * 48][int(g.integers(0, 8))]
    between = [b", ", b",", b", 0x", b"\\x", b" ", b":", b"h, 0", b"-"][int(g.integers(0, 8))]
    kind, small, out = int(g.integers(0, 5)), int(2 ** g.uniform(3, 9)), []
    while size > 0:
        n = int(small * 2 ** g.uniform(-1, 4)) + 1
        if kind == 0 or (kind == 4 and g.integers(0, 2)):
            t = base64.b64encode(bytes_of(n))
            t = t.rstrip(b"=") if g.random() < 0.3 else t
            t = t[:len(t) - int(g.integers(0, 4))] if g.random() < 0.2 else t
        elif kind == 1:
            t = bytes_of(n).hex().encode()
            t = t.upper() if small & 1 else t
        elif kind == 2:                                      # a list, whose lines have as many as fit
            h = bytes_of(n).hex()
            t = between.join(h[i:i + 2].encode() for i in range(0, len(h), 2))
        elif kind == 3:                                      # and what isn't bytes: proteins, names, digits
            a = [b"ACDEFGHIKLMNPQRSTVWY", b"ZN9QtPrivate25MetaTypeInterfaceWrapperI10QByteArrayE", b"0123456789", b"ab"][int(g.integers(0, 4))]
            t = (a * (n // len(a) + 1))[:n] if small & 2 else bytes(np.frombuffer(a, np.uint8)[g.integers(0, len(a), n)])
        else:
            t = phrase()
        step = width if kind != 2 else max(1, width // (2 + len(between))) * (2 + len(between))
        if step and g.random() < 0.9:
            t = line.join(t[i:i + step] for i in range(0, len(t), step))
        if g.random() < 0.05 and len(t) > 4:                 # one letter is wrong
            at = int(g.integers(0, len(t)))
            t = t[:at] + g.bytes(1) + t[at + 1:]
        out.append([b'"', b"", b"<data>", b"0x"][int(g.integers(0, 4))] + t + [b'",\n', b"==\n", b"\n", b" ", b"/" * 3][int(g.integers(0, 5))] + (phrase() if g.random() < 0.6 else b""))
        size -= len(out[-1])
    return b"".join(out)


def far_back(g, size: int) -> bytes:
    """New words and numbers in lines of a few kinds, each of which names them again after the same number of words. Some words are very long, or not of letters, and some lines break the rule."""
    letters = [b"0123456789", b"0123456789.-", b"abcdefghijklmnopqrstuvwxyz_", b"ABCDEF0123456789", bytes(range(0xc0, 0xf8)), b"ab"][int(g.integers(0, 6))]
    longest, rare = int(2 ** g.uniform(1, 5)), g.random() * 0.1
    gaps = [b", ", b" ", b"(", b") ", b"  ", b"\t", b";", b"=#", b"      ", b"'',(", b"\0", b"/"]
    def new() -> bytes:
        n = int(g.integers(1, longest + 1)) if g.random() > 0.002 else int(2 ** g.uniform(5, 14))
        return bytes(np.frombuffer(letters, np.uint8)[g.integers(0, len(letters), n)])
    kinds = [[(b"" if g.random() < 0.5 else b"KEY%d" % g.integers(0, 40), int(2 ** g.uniform(0, 3 if g.random() < 0.8 else 12)) if g.random() < 0.6 else 0, gaps[int(g.integers(0, len(gaps)))])
              for _ in range(int(g.integers(1, 12)))] for _ in range(int(g.integers(1, 7)))]
    said, out, length, end = [], [], 0, [b"\n", b"\r\n", b";\n", b" "][int(g.integers(0, 4))]
    while length < size:
        for name, back, gap in kinds[int(g.integers(0, len(kinds)))]:
            word = said[-back] if 0 < back <= len(said) and g.random() > rare else new()
            said.append(word)
            out.append(name + gap + word + gap[::-1])
            length += len(out[-1])
        out.append(end if g.random() > 0.01 else g.bytes(int(g.integers(0, 40))))
    return b"".join(out)[:size]


def totals(g, size: int) -> bytes:
    """Tables of numbers in text, where some columns follow from others: exactly, as the sum or the difference of two that may
    stand far apart or in the last row, or nearly, as they rise together. Some rows are exceptions."""
    n = int(g.choice([3, 5, 8, 20, 60, 127, 128, 129, 140]))
    points = [int(g.choice([0, 0, 0, 1, 2, 5, 12])) for _ in range(n)]
    if g.random() < 0.6:
        points = [points[0]] * n
    large = [int(2 ** g.uniform(1, 58 if g.random() < 0.2 else 30)) for _ in range(n)]
    how = [str(g.choice(["new", "new", "walk", "sum", "less", "copy", "balance", "rises", "grows", "still"])) for _ in range(n)]
    a, b = ([int(g.integers(0, k)) if k else 0 for k in range(n)] for _ in range(2))
    rare, wide = g.choice([0, 0, 0.01, 0.2]), int(g.choice([0, 0, 6, 11, 21]))
    gap, end = [b",", b" ", b"\t", b", ", b" | ", b";-", b"x"][int(g.integers(0, 7))], [b"\n", b"\r\n", b"}", b"},\n{", b"}\n", b""][int(g.integers(0, 6))]
    names = [b'"k%d":' % k if g.random() < 0.8 else b"" for k in range(n)] if g.random() < 0.3 else [b""] * n
    row, out, length = [int(g.integers(0, x + 1)) for x in large], [], 0
    while length < size:
        last, row = row, []
        for k in range(n):
            if not k or how[k] in ("new", "walk", "still"):
                v = last[k] if how[k] == "still" else last[k] + int(g.integers(-9, 99)) if how[k] == "walk" else int(g.integers(-large[k] // 9, large[k] + 1))
            else:
                x, y = row[a[k]], row[b[k]]
                v = {"sum": x + y, "less": x - y, "copy": x, "balance": last[k] + x, "rises": last[k] + x - last[a[k]] + int(g.integers(-3, 4)),
                     "grows": last[k] * x // (last[a[k]] or 1) + int(g.integers(-3, 4))}[how[k]]
            row.append(v if abs(v) < 10 ** 24 else int(g.integers(0, 99)))
        cells = []
        for k in range(n):
            if g.random() < rare:
                cells.append([b"", b"n/a", b"0", b"-", b"1.2.3", b"%d" % g.integers(0, 99), b"9" * int(g.integers(17, 45))][int(g.integers(0, 7))])
                continue
            t = str(abs(row[k])).rjust(points[k] + 1, "0")
            t = ("-" if row[k] < 0 else "") + (t[:-points[k]] + "." + t[-points[k]:] if points[k] else t)
            cells.append(t.rjust(wide).encode())
        out.append(gap.join(x + c for x, c in zip(names, cells)) + end)
        length += len(out[-1])
        if g.random() < 0.005:
            out.append(g.bytes(int(g.integers(0, 60))))
    return b"".join(out)[:size]


def padded(g, size: int) -> bytes:
    """Records of a fixed length with parts that come a fixed number of times, whose lines are filled up with blanks or zeros. Now and then a line is missing, or a part more is there."""
    size, wide, parts = size * 4, int(g.choice([0, 24, 40, 80, 200])), int(g.integers(1, 12))
    fill, end = [b" ", b"0", b"\t"][int(g.integers(0, 3))], [b"\n", b"\r\n", b""][int(g.integers(0, 3))]
    rare, names = g.choice([0, 0, 0.002, 0.05]), [b"".join(letters(g, int(g.integers(2, 14))) for _ in range(2)) for _ in range(int(g.integers(3, 9)))]
    out, length, k = [], 0, 0
    while length < size:
        lines = [b"<rec %06d>" % k]
        for _ in range(parts + int(g.random() < rare)):
            lines += [n + b"%d" % g.integers(0, 10 ** (i % 4)) if i % 2 else n for i, n in enumerate(names)]
        lines.append(b"</rec>")
        text = b"".join(x.ljust(wide, fill) + end for x in lines if g.random() >= rare / 4)
        out.append(text)
        length += len(text)
        k += 1
    return b"".join(out)[:size]


def coarse(g, size: int) -> bytes:
    """Sound of few and far values in words of 2, 3 or 4 bytes, whole or as floats, in one channel or two that are nearly the same, behind a header."""
    n, form = size // 4, str(g.choice(["<f4", "<i4", "<i2", ">i4", "<f8"]))
    t, x = np.arange(n) / 11_025, np.zeros(n)
    for _ in range(int(g.integers(1, 9))):
        x += np.exp(-t * g.uniform(0, 3)) * np.sin(2 * np.pi * g.uniform(50, 4000) * t + g.uniform(0, 6)) * g.uniform(0.2, 1)
    v = np.round(np.round(x / (np.abs(x).max() + 1e-9) * g.choice([3, 30, 120, 250, 4000]) + g.normal(0, g.choice([0, 0.4, 3]), n)) * g.choice([1, 7.9, 53.76, 256]))
    if g.random() < 0.5:
        v = np.stack([v, np.round(v * g.choice([1, 1, 0.98, 0.5]) + g.normal(0, g.choice([0, 0.3, 2]), n))], 1).reshape(-1)
    v = np.clip(v, -32768, 32767)
    return g.bytes(int(g.choice([0, 0, 1, 44, 58]))) + (v / 32768 if "f" in form else v * 65536 if "4" in form else v).astype(form).tobytes()


def two_bytes(g, size: int) -> bytes:
    """Text of two bytes a character, in other data: whole, or as strings that zeros, lengths and flags part, at even and at odd places."""
    form = ["<u2", ">u2"][int(g.integers(0, 2))]
    letters_from = int(g.choice([97, 97, 97, 0x430, 0x3B1, 0x5D0, 0x4E00, 0xAC00]))
    def of_text(n: int) -> bytes:
        c = np.frombuffer(words(g, n)[:n], np.uint8).astype(np.uint16)
        c = np.where((c >= 97) & (c < 123), c - 97 + letters_from, c)
        odd = g.random(len(c)) < g.choice([0, 0, 0.01, 0.2])
        return np.where(odd, g.integers(0, 65536, len(c)), c).astype(form).tobytes()
    kind, out = int(g.integers(0, 4)), []
    if kind == 0:
        return [b"\xff\xfe", b"", b"?", bytes(3)][int(g.integers(0, 4))] + of_text(size // 2)
    pool = [g.bytes(int(g.integers(1, 40))) for _ in range(20)]
    while size > 0:
        t = of_text(int(2 ** g.uniform(1, 9)))
        head = [b"", len(t).to_bytes(2, "little") + b"\1\0", bytes([len(t) & 255]), b""][kind]
        tail = [b"", bytes(2 + 2 * int(g.integers(0, 3))), bytes(int(g.integers(0, 2))), bytes(2 * int(g.integers(0, 20)))][kind]
        out.append(head + t + tail + (pool[int(g.integers(0, 20))] if g.random() < 0.2 else b""))
        size -= len(out[-1])
    return b"".join(out)


# How the colors of a picture of cosines take turns: blocks of the first color across and down in each group, then for each block its color and its pair of tables.
GROUPS = [(2, 2, (0, 0, 0, 0, 1, 2), (0, 0, 0, 0, 1, 1)), (1, 1, (0, 1, 2), (0, 1, 1)), (2, 1, (0, 0, 1, 2), (0, 0, 1, 1)), (1, 2, (0, 0, 1, 2), (0, 0, 1, 1)),
          (1, 1, (0,), (0,)), (1, 1, (0, 1, 2), (0, 0, 0)), (2, 2, (0, 0, 0, 0, 1, 2), (0, 0, 0, 0, 0, 0)),
          (1, 1, (0, 1, 2, 3), (0, 1, 1, 0)), (2, 2, (0, 0, 0, 0, 1, 2, 3, 3, 3, 3), (0, 0, 0, 0, 1, 1, 0, 0, 0, 0)), (1, 1, (0, 1, 2, 3), (0, 0, 0, 0))]     # black is as fine as the first
ORDER = sorted(range(64), key=lambda i: (i // 8 + i % 8, i // 8 if (i // 8 + i % 8) % 2 else -(i // 8)))


def code_table(symbols) -> tuple[bytes, dict]:
    """Codes for symbols by how often each comes: the table as it is stored, and the code and length of each."""
    values, count = np.unique(np.asarray(symbols), return_counts=True)
    share = count / (count.sum() + 1)
    length = np.clip(np.ceil(-np.log2(share)), 1, 16).astype(int)
    while (2.0 ** -length).sum() >= 1:                       # the code of all ones stays free
        length[np.argmin(length + (length == 16) * 99)] += 1
    codes, code, at = {}, 0, 0
    for i in np.lexsort((-count, length)):
        code <<= int(length[i]) - at
        at = int(length[i])
        codes[int(values[i])] = (code, at)
        code += 1
    return bytes(np.bincount(length, minlength=17)[1:17].astype(np.uint8)) + bytes(codes), codes


def cosine_codes(blocks: np.ndarray, kind, every: int = 0, fill: int = 1) -> tuple[list[bytes], bytes]:
    """Blocks of 64 whole numbers, in the order of ORDER and of the stream, as Huffman codes; with a mark after `every` groups. Gives the tables and the codes."""
    n, last, items = len(kind[2]), [0, 0, 0, 0], []
    for i, b in enumerate(blocks.tolist()):
        if i % n == 0 and every and i and i // n % every == 0:
            items.append(None)
            last = [0, 0, 0, 0]
        color, table = kind[2][i % n], kind[3][i % n]
        d, last[color] = b[0] - last[color], b[0]
        items.append((2 * table, abs(d).bit_length(), d))
        run = 0
        for v in b[1:]:
            if v:
                while run > 15:
                    items.append((2 * table + 1, 0xF0, 0))
                    run -= 16
                items.append((2 * table + 1, run << 4 | abs(v).bit_length(), v))
                run = 0
            else:
                run += 1
        if run:
            items.append((2 * table + 1, 0, 0))
    made = [code_table([x[1] for x in items if x and x[0] == t] or [0]) for t in range(4 if max(kind[3]) else 2)]
    out, bits, marks = b"", [], 0
    for x in items + [None]:
        if x:
            code, long = made[x[0]][1][x[1]]
            bits.append(format(code, f"0{long}b"))
            if size := x[1] & 15:
                bits.append(format(x[2] if x[2] > 0 else x[2] + (1 << size) - 1, f"0{size}b"))
            continue
        whole = "".join(bits)
        end = marks == (len(blocks) // n - 1) // every if every else True
        whole += (str(fill) if end else "1") * (-len(whole) % 8)
        out += int("1" + whole, 2).to_bytes(len(whole) // 8 + 1, "big")[1:].replace(b"\xff", b"\xff\0")
        if not end:
            out += bytes([255, 0xD0 + marks % 8])
        bits, marks = [], marks + 1
    return [t for t, _ in made], out


def cosine_passes(blocks: np.ndarray, kind, across: int, script, cut: tuple[int, int] = (0, 0), head: bytes = b"\xff\xda\0\x08\1\1\0\1\5\2") -> bytes:
    """The same blocks in several passes, each with its own table before it. script: the color (3: all by turns), the first and the last number, the bits that come later, and whether
    it is a further bit of numbers that were there. cut: how many of the first color's columns and rows only fill up a group."""
    n, down = len(kind[2]), len(blocks) // len(kind[2]) // across
    first = [[] for _ in range(max(kind[2]) + 1)]
    for c in range(len(first)):
        w, h = (kind[0], kind[1]) if not c else (1, 1)
        for y in range(down * h - (cut[1] if not c else 0)):
            for x in range(across * w - (cut[0] if not c else 0)):
                first[c].append((y // h * across + x // w) * n + kind[2].index(c) + (y % h * w + x % w if not c else 0))
    all_of = blocks.tolist()
    out = b""
    for color, low_at, high_at, low, more in script:
        items: list = []                                     # the table, the symbol and what comes behind it
        if not low_at:
            last = [0, 0, 0, 0]
            for i in range(len(all_of)) if color == 3 else first[color]:
                v, c = all_of[i][0] >> low, kind[2][i % n]
                if more:
                    items.append((None, 0, str(v & 1)))
                    continue
                d, last[c] = v - last[c], v
                size = abs(d).bit_length()
                items.append((kind[3][i % n] if color == 3 else 0, size, format(d if d > 0 else d + (1 << size) - 1, f"0{size}b") if size else ""))
        else:
            run, waiting = 0, ""

            def flush():
                nonlocal run, waiting
                if run:
                    size = run.bit_length() - 1
                    items.append((0, size << 4, (format(run - (1 << size), f"0{size}b") if size else "") + waiting))
                run, waiting = 0, ""

            for i in first[color]:
                b = [(abs(v) >> low, v < 0) for v in all_of[i][low_at : high_at + 1]]
                new = [k for k, (a, _) in enumerate(b) if (a == 1 if more else a)]
                zeros, mine = 0, ""
                for k, (a, minus) in enumerate(b):
                    if not a:
                        zeros += 1
                        continue
                    while zeros > 15 and new and k <= new[-1]:
                        flush()
                        items.append((0, 0xF0, mine))
                        zeros, mine = zeros - 16, ""
                    if more and a > 1:
                        mine += str(a & 1)
                        continue
                    flush()
                    size = a.bit_length()
                    items.append((0, zeros << 4 | size, (str(int(not minus)) if more else format((1 << size) - 1 - a if minus else a, f"0{size}b")) + mine))
                    zeros, mine = 0, ""
                if zeros or mine:
                    run, waiting = run + 1, waiting + mine
                    if run == 0x7FFF or len(waiting) > 937:
                        flush()
            flush()
        made = {t: code_table([x[1] for x in items if x[0] == t]) for t in sorted({x[0] for x in items if x[0] is not None})}
        whole = "".join((format(made[t][1][s][0], f"0{made[t][1][s][1]}b") if t is not None else "") + bits for t, s, bits in items)
        whole += "1" * (-len(whole) % 8)
        codes = int("1" + whole, 2).to_bytes(len(whole) // 8 + 1, "big")[1:].replace(b"\xff", b"\xff\0")
        out += b"".join(b"\xff\xc4\0" + bytes([len(t) + 3 & 255, k]) + t for k, (t, _) in made.items()) + head + codes
    return out + b"\xff\xd9"


def pass_script(g, colors: int) -> list[tuple[int, int, int, int, int]]:
    """A sequence of passes as encoders use them."""
    low = int(g.integers(0, 2))
    script = [(c, 0, 0, low, 0) for c in ([3] if colors == 1 or g.random() < 0.6 else range(colors))]
    fine, turns = [], [0] + [int(c) for c in g.permutation(range(1, colors))]
    parts: list = []
    for c in turns:
        bits, split = int(g.integers(0, 4)), int(g.choice([0, 0, 2, 5, 8]))
        parts.append([(c, a, b, bits, 0) for a, b in ([(1, split), (split + 1, 63)] if split else [(1, 63)])])
        fine += [(c, 1, 63, k, 1) for k in reversed(range(bits))]
    if g.random() < 0.5 and len(parts[0]) > 1:
        parts.append([parts[0].pop()])                       # the rest of the first color comes behind the others
    script += [p for part in parts for p in part]
    if low:
        fine[int(g.integers(0, len(fine) + 1)) : 0] = [(s[0], 0, 0, 0, 1) for s in script if not s[1]]
    return script + fine


def cosine_blocks(planes: list[np.ndarray], kind, steps: np.ndarray) -> np.ndarray:
    """Pictures, one for each color with sides that are multiples of 8, as rounded cosines in the order of the stream."""
    m = np.cos((2 * np.arange(8) + 1) * np.arange(8)[:, None] * np.pi / 16) * np.where(np.arange(8) == 0, np.sqrt(1 / 8), 0.5)[:, None]
    done = []
    for k, px in enumerate(planes):
        high, wide = px.shape[0] // 8, px.shape[1] // 8
        b = m @ (px.reshape(high, 8, wide, 8).swapaxes(1, 2) - 128.0) @ m.T
        done.append(np.rint(b.reshape(high, wide, 64)[:, :, ORDER] / steps[int(k in (1, 2))]).astype(int))
    across, down = done[0].shape[1] // kind[0], done[0].shape[0] // kind[1]
    y, x = np.mgrid[0:down, 0:across]
    turns = [done[c][y * kind[1] + (j - kind[2].index(c)) // kind[0], x * kind[0] + (j - kind[2].index(c)) % kind[0]] if c in (0, 3) else done[c][y, x] for j, c in enumerate(kind[2])]
    v = np.stack(turns, axis=2).reshape(-1, 64)
    return np.concatenate([np.clip(v[:, :1], -1023, 1023), np.clip(v[:, 1:], -1023, 1023)], axis=1)


def with_tables(tables: list[bytes], codes: bytes, steps, apart: int = 5, between: bytes = b"\xff\xda\0\x0c\3\1\0\2\x11\3\x11\0\x3f\0", in_turns: bool = True) -> bytes:
    """Steps, tables and codes one after the other, much as in a JPEG file."""
    order = range(len(tables)) if in_turns or len(tables) < 4 else (0, 2, 1, 3)
    lists = b"".join(b"\xff\xdb\0\x43" + bytes([i]) + bytes(np.asarray(s, dtype=np.uint8)) for i, s in enumerate(steps))
    return lists + b"".join((b"\xff\xc4\0" + bytes([len(tables[t]) & 255, t])[:apart])[-apart:] + tables[t] for t in order) + between + codes + b"\xff\xd9"


def plan(g, high: int, wide: int, paper: float, ink: float, letters: np.ndarray, soft: float, seed: int) -> np.ndarray:
    """A drawing: paper, with lines, frames, areas and letters in ink, some of them many times. `letters` is shared, so that they come again."""
    g = np.random.default_rng(seed)
    v = np.full((high, wide), paper)
    for _ in range(int(g.integers(0, 30))):
        a, b, r, way = int(g.integers(0, high)), int(g.integers(0, wide)), int(2 ** g.uniform(1, 7)), int(g.integers(0, 6))
        tone = ink if g.random() < 0.8 else float(g.integers(0, 256))
        if way == 0: v[a : a + int(g.integers(1, 3))] = tone
        elif way == 1: v[:, b : b + int(g.integers(1, 3))] = tone
        elif way == 2: v[a : a + r, b : b + 3 * r] = tone
        elif way == 3: v[np.arange(high), np.clip(b + np.arange(high) * int(g.integers(-9, 10)) // 8, 0, wide - 1)] = tone
        elif way == 4: v[:: int(g.choice([8, 16, 24, 11]))] = tone
        else:
            for k in range(b, min(b + 6 * r, wide - 8), 8):
                if a + 9 < high: v[a : a + 9, k : k + 6] = np.where(letters[int(g.integers(0, len(letters)))], tone, v[a : a + 9, k : k + 6])
    return v + g.normal(0, soft, v.shape) * (g.random(v.shape) < 0.1)


def plans(g, size: int) -> bytes:
    """Drawings in blocks of cosines: the finer numbers follow from the coarser ones, and many blocks come again. Some are in four colors."""
    return cosines(g, size, len(GROUPS), g.random() < 0.8)


def cosines(g, size: int, kinds: int = 7, drawn_ones: bool = False) -> bytes:
    """Pictures as cameras and web pages have them: blocks of cosines, rounded and in Huffman codes. Now and then cut off, damaged, without the steps, or twice."""
    out = b""
    for _ in range(int(g.choice([1, 1, 2]))):
        kind = GROUPS[int(g.integers(0, kinds))]
        groups = max(int(size * 2 ** g.uniform(-1, 1)) // (40 * len(kind[2])), 4)
        across = int(g.integers(2, max(3, min(groups // 2, 90))))
        down = max(groups // across, 1)
        planes = []
        for k in range(max(kind[2]) + 1):
            high, wide = 8 * down * (kind[1] if k in (0, 3) else 1), 8 * across * (kind[0] if k in (0, 3) else 1)
            y, x = np.mgrid[0:high, 0:wide]
            px = 128 + g.uniform(0, 90) * np.sin(y / g.uniform(5, 200) + k) + g.uniform(0, 90) * np.cos(x / g.uniform(5, 200) - k) + g.normal(0, g.uniform(0.1, 20), y.shape)
            for _ in range(int(g.integers(0, 12))):
                px[int(g.integers(0, high)):, int(g.integers(0, wide)):][:int(g.integers(1, 90)), :int(g.integers(1, 90))] = g.integers(0, 256)
            planes.append(np.clip(px, 0, 255))
        if drawn_ones:
            letters, soft, tones = g.random((int(g.integers(2, 30)), 9, 6)) < 0.4, float(g.choice([0, 0, 3, 20])), g.choice([0, 255, 40, 128, 200, 240], 2)
            planes = [plan(g, *px.shape, *(tones if k in (0, 3) or g.random() < 0.5 else (128, 128)), letters, soft, int(g.integers(1 << 30)) if not k else 7) for k, px in enumerate(planes)]
        rough = np.add.outer(np.arange(8), np.arange(8)).ravel()[ORDER]
        steps = np.clip(np.rint((g.uniform(1, 16, (2, 1)) + g.uniform(0, 8, (2, 1)) * rough + g.uniform(0, 3, (2, 64)))), 1, 255)
        blocks = cosine_blocks(planes, kind, steps)
        if g.random() < 0.15:
            blocks = blocks[:len(blocks) - int(g.integers(0, across)) * len(kind[2])]      # the last row isn't full
        if g.random() < 0.1:
            blocks = np.where(g.random(blocks.shape) < 0.02, g.integers(-1023, 1024, blocks.shape), blocks)
        if g.random() < 0.4 and len(blocks) % (across * len(kind[2])) == 0:
            cut = (int(g.integers(0, kind[0])), int(g.integers(0, kind[1])))
            lists = b"".join(b"\xff\xdb\0\x43" + bytes([i]) + bytes(s.astype(np.uint8)) for i, s in enumerate(steps))
            one = lists + cosine_passes(blocks, kind, across, pass_script(g, max(kind[2]) + 1), cut)
            if g.random() < 0.15:
                one = bytearray(one)
                one[int(g.integers(0, len(one)))] = int(g.integers(0, 256))
            out += bytes(one[: int(g.integers(1, len(one)))] if g.random() < 0.15 else one) + g.bytes(int(g.integers(0, 40)))
            continue
        tables, codes = cosine_codes(blocks, kind, int(g.choice([0, 0, 0, across, 1, int(g.integers(1, 60))])), int(g.integers(0, 2)))
        if g.random() < 0.15:
            steps = steps[:int(g.integers(0, 2))] if g.random() < 0.5 else g.integers(0, 256, (2, 64))    # not there, or others
        one = with_tables(tables, codes, steps, int(g.choice([5, 5, 1, 0])), g.bytes(int(g.integers(0, 30))) if g.random() < 0.3 else b"\xff\xda\0\x08\1\1\0\0\x3f\0", bool(g.integers(0, 2)))
        if g.random() < 0.15:
            one = one[:int(g.integers(len(one) // 2, len(one)))]
        if g.random() < 0.15:
            damaged = bytearray(one)
            for at in g.integers(0, len(one), int(g.integers(1, 9))):
                damaged[at] ^= int(g.integers(1, 256))
            one = bytes(damaged)
        out += (words(g, 300) if g.random() < 0.3 else g.bytes(int(g.integers(0, 60)))) + one * int(g.choice([1, 1, 1, 2]))
    return out


def long(g, size: int) -> bytes:
    """Enough for several threads, which go on from what the first of them learned: thousands of short sentences, again and again in a new order. They fill the
    tables, so what one side knows and the other doesn't is asked for soon. It is still rare: a fault of that kind lost 1 of 300 such inputs, number 226 of seed 7002. `size` is left out."""
    most, count, length = int(g.integers(2 << 20, 4 << 20)), int(g.integers(4000, 9000)), int(g.integers(16, 60))
    source = [words, calls, page, related, values][int(g.integers(0, 5))](g, int(g.integers(400_000, 1_000_000)))
    lengths = g.integers(length // 2, length * 2, count)
    said = [source[s:s + n] for s, n in zip(g.integers(0, len(source) - 2 * length, count), lengths)]
    out = bytearray(b"".join(said[k] for k in g.integers(0, count, int(most / lengths.mean()) + 1)))
    for at in g.integers(0, len(out), int(len(out) * 10 ** g.uniform(-4, -3))):       # and not always the same
        out[at] = int(g.integers(0, 256))
    return bytes(out)


def waves(g, rows: int) -> np.ndarray:
    """Rows of sound in whole numbers of 2 to 4 bytes, with either end first, in 1 to 8 channels, as bytes. Low bits may always be the same, as where 16 bits were written as 24, but for a few words."""
    c, w = int(g.choice([1, 2, 2, 2, 3, 6, 8])), int(g.choice([2, 3, 3, 3, 4]))
    bits = int(g.choice([8 * w, min(24, 8 * w), 16, int(g.integers(8, 8 * w + 1))]))
    t = np.arange(rows)
    common = sum(np.sin(t * 10 ** g.uniform(-3, 0) + g.uniform(0, 6)) * g.uniform(0.1, 1) for _ in range(3))
    alike = g.random() < 0.6
    x = np.stack([(common if alike else np.sin(t * 10 ** g.uniform(-3, 0))) * g.uniform(0, 1) + g.normal(0, 10 ** g.uniform(-5, -0.5), rows) for _ in range(c)], 1)
    x *= g.random(c) > 0.1                               # some channels are silent
    if g.random() < 0.3:                                 # and all of them for a time
        a = int(g.integers(0, rows))
        x[a:a + rows // 3] = 0
    top = 1 << bits - 1
    v = np.clip(np.rint(x / max(1e-9, np.abs(x).max()) * top * 2 ** -g.uniform(0, bits / 2)), -top, top - 1).astype(np.int64)
    free = 8 * w - bits
    v = v << free | (int(g.integers(0, 1 << free)) if g.random() < 0.4 else 0)
    if g.random() < 0.3:
        for _ in range(int(g.integers(1, 6))):
            v[int(g.integers(0, rows)), int(g.integers(0, c))] ^= 1 << int(g.integers(0, 8 * w - 1))
    b = v.astype("<i8")[:, :, None].view(np.uint8)[:, :, :w]
    return (b[:, :, ::-1] if g.random() < 0.4 else b).reshape(rows, c * w)


def sound(g, size: int) -> bytes:
    """Sound behind a head of any length, with a tail or a cut at the end."""
    b = waves(g, max(16, size // 6))[:max(16, size // 2)].tobytes()
    return g.bytes(int(g.choice([0, 0, 44, 46, 68, int(g.integers(1, 80))]))) + b[:len(b) - int(g.integers(0, 9))] + g.bytes(int(g.choice([0, 0, int(g.integers(1, 60))])))


def without_gaps(x: np.ndarray, bits: int, order: int) -> bytes:
    """Samples of 10, 12 or 14 bits as cameras write them. order: the high bits first, or the low ones; the first so in words of 2 or 4 bytes that are turned round, and the second in such of 4; the upper
    8 bits of each of 4 or 2 and then what is left of all, or for 12 bits, between them."""
    if order > 4:
        k, z = 2 if bits == 12 else 4, bits - 8
        few = x.astype(np.uint32).reshape(-1, k)
        rest = sum((few[:, i] & (1 << z) - 1) << z * i for i in range(k))
        b = np.concatenate([few >> z, np.stack([rest >> 8 * j for j in range(k * z // 8)], 1)], 1).astype(np.uint8)
        return (b[:, [0, 2, 1]] if order == 6 else b).tobytes()
    low = order in (1, 4)
    b = np.unpackbits(x.astype("<u2").reshape(-1, 1).view(np.uint8), axis=1, bitorder="little")[:, :bits]
    b = np.packbits((b if low else b[:, ::-1]).reshape(-1), bitorder="little" if low else "big")
    return b.reshape(-1, (1, 1, 2, 4, 4)[order])[:, ::-1].tobytes()


def moved(g, size: int) -> bytes:
    """Numbers that wander, a few letters or none, and numbers again: from there on they stand at other places, or are of another width."""
    out = bytearray()
    while len(out) < size:
        step, wide, count = int(g.choice([2, 5, 10, 60, 2000])), str(g.choice(["<i2", "<i4", "<i4", ">i4", "<i8"])), int(size / 16 * 2 ** g.uniform(0, 3))
        steps = g.integers(-step, step + 1, count)
        if g.random() < 0.5: steps = g.choice(steps[:5], count)
        out += np.cumsum(steps).astype(wide).tobytes() + g.integers(97, 123, int(g.integers(0, 40)), dtype=np.uint8).tobytes()
    return bytes(out)


def alike(g, size: int) -> bytes:
    """Long records of which each is the one before but for a number or two, now and then for a letter, and some megabytes of them at times: nearly every byte is certain, and then one isn't."""
    text = bytearray(words(g, int(100 * 2 ** g.uniform(0, 6))))
    places, digits, out = sorted(int(x) for x in g.integers(0, len(text) + 1, int(g.integers(1, 4)))), int(g.integers(1, 9)), bytearray()
    for i in range(int(max(3, min(size * 2 ** g.uniform(2, 7), 6_000_000) // len(text)))):
        if g.random() < 0.002: text[int(g.integers(0, len(text)))] ^= int(g.integers(1, 256))
        last = 0
        for k, at in enumerate(places):
            out += text[last:at] + b"%0*d" % (digits, i * 7 if k == 1 else int(g.integers(0, 10**digits)))
            last = at
        out += text[last:] + b"\n"
    return bytes(out)


def video(g, size: int, camera: bool = False) -> bytes:
    """Frames of a picture that moves, in one of the forms in which files hold them, often with a mark or sound between them. Frames are looked for from 128 KB on,
    so it is longer than asked for. camera: also in the forms in which cameras write."""
    form, bits = str(g.choice(["420"] * 5 + ["422", "422", "nv12", "nv16", "444", "grey", "uyvy", "yuyv", "bgr", "bgra", "words of uyvy", "words of bgr"] + ["mosaic", "tight grey", "tight mosaic", "tight mosaic", "tight uyvy", "tight bgr"] * camera)), int(g.choice([8, 8, 8, 9, 10, 12] + [16] * camera))
    if form[:5] == "words": bits = 10
    if form[:5] == "tight": bits = int(g.choice([10, 12, 14]))
    h, w = 2 * int(g.integers(g.choice([8, 40, 60]), 120)), 2 * int(g.integers(40, 150))
    if form[:5] == "tight": w = w // 16 * 16
    pixel = {"420": 1.5, "nv12": 1.5, "422": 2, "nv16": 2, "uyvy": 2, "yuyv": 2, "444": 3, "bgr": 3, "bgra": 4, "grey": 1, "words of uyvy": 1.4, "words of bgr": 2,
             "mosaic": 1, "tight grey": 0.8, "tight mosaic": 0.8, "tight uyvy": 1.6, "tight bgr": 2.4}[form] * (1 if bits == 8 else 2)
    much = (140_000 + size % 200_000) * (4 if bits == 16 or form[:5] == "tight" else 1)     # samples that use all bits are looked for in more data only
    if much > 400_000 and pixel * h * w > 40_000 and g.random() < 0.15: much = 4_300_000
    frames = max(2, round(much / (pixel * h * w)))
    y, x = np.mgrid[0:h + 80, 0:w + 80]
    whole = [128 + sum(g.uniform(2, 30) * np.sin(x / g.uniform(2, 90) + y / g.uniform(-90, 90) + g.uniform(0, 6)) for _ in range(4)) * much for much in (1, 0.3, 0.3)]
    for _ in range(int(g.integers(0, 9))):
        a, b = int(g.integers(0, h)), int(g.integers(0, w))
        whole[0][a:a + h // 3, b:b + w // 4] += g.uniform(-60, 60)
    (down, across), grain, still, black = g.integers(-3, 4, 2) * int(g.integers(0, 3)), g.choice([0, 0.5, 1, 2, 4]), g.random() < 0.15, int(g.choice([0, 0, 0, 1, frames // 2]))
    order, way = str(g.choice(["<u2", "<u2", ">u2"])) if bits > 8 else "u1", int(g.integers(0, 5))
    zeros, wider, swap, low, spare = min(int(g.choice([0, 0, 2, 16 - bits])), 16 - bits) if bits > 8 else 0, g.choice([1, 1, 1, 1.17, 1.6, 4]), g.random() < 0.5, int(g.choice([0, 2])), int(g.choice([0, 0, 1, 3]))
    way_of_bits = int(g.integers(0, 7 if bits == 12 else 6)) if camera else 0
    mark, last, out = g.bytes(int(g.integers(1, 40))), b"", g.bytes(int(g.integers(0, 90)))
    tones = waves(g, frames * 1700)
    for t in range(frames):
        a, b = (40 + t * down) % 80, (40 + t * across) % 80
        p = [q[a:a + h, b:b + w] + g.normal(0, grain, (h, w)) if t >= black else np.full((h, w), 16.0 if q is whole[0] else 128.0) for q in whole]
        if still:                                        # all but a part of it is as in the first frame
            p = [q[:h, :w] + (np.add.outer(np.arange(h), np.arange(w)) < 40) * (t % 7) * 9 for q in whole]
        l, u, v = (np.clip(np.round(np.round(q * (1 << bits - 8) / wider) * wider), 0, (1 << bits) - 1).astype("<u4") << zeros for q in p)      # some values may never occur
        if form[:5] == "words":                          # three samples in 32 bits. The rows may be longer than the picture
            row = np.stack([np.where(np.arange(w) % 2, v, u), l] if form == "words of uyvy" else [l, u, v], 2).reshape(h, -1) >> zeros
            row = np.pad(row, ((0, 0), (0, -row.shape[1] % (3 if form == "words of bgr" else 96))))
            word = ((row[:, ::3] | row[:, 1::3] << 10 | row[:, 2::3] << 20) << low | spare << (0 if low else 30)).astype(">u4" if swap else "<u4")
        if form[-6:] == "mosaic":                        # one color at each place of a cell of 2 x 2
            l[::2, ::2], l[1::2, 1::2] = (l[::2, ::2] + 2 * u[::2, ::2]) // 4, (l[1::2, 1::2] + v[1::2, 1::2]) // 3
        if form[:5] == "tight":                          # no bits between the samples
            row = {"uyvy": lambda: np.stack([np.where(np.arange(w) % 2, v, u), l], 2), "bgr": lambda: np.stack([v, l, u], 2)}.get(form[6:], lambda: l)() >> zeros
            tight = np.frombuffer(without_gaps(row, bits, way_of_bits), np.uint8)
        l, u, v = (q.astype(order) for q in (l, u, v))
        match form:
            case "420" | "422":
                planes = [l] + [c[:: 2 if form == "420" else 1, ::2] for c in (u, v)]
            case "nv12":
                planes = [l, np.stack([u[::2, ::2], v[::2, ::2]], 2)]
            case "nv16":
                planes = [l, np.stack([u[:, ::2], v[:, ::2]], 2)]
            case "uyvy" | "yuyv":
                planes = [np.stack([np.where(np.arange(w) % 2, v, u), l][::1 if form == "uyvy" else -1], 2)]
            case "words of uyvy" | "words of bgr":
                planes = [word]
            case "tight grey" | "tight mosaic" | "tight uyvy" | "tight bgr":
                planes = [tight]
            case "bgr" | "bgra":
                planes = [np.stack([v, l, u, np.full_like(l, 255)][:len(form)], 2)]
            case _:
                planes = [l, u, v] if form == "444" else [l]
        last = last if last and g.random() < 0.1 else b"".join(q.tobytes() for q in planes)     # some come twice
        out += last + (b"", mark, mark + bytes([t % 256, t // 256]), mark + tones[t * 1700:(t + 1) * 1700 - t % 2].tobytes(), g.bytes(t % 5))[way]
    return out


def camera(g, size: int) -> bytes:
    """Video whose samples may use all 16 bits, or have no gaps between them, or one color at each place. Only by name, as the others stay what they are then."""
    return video(g, size, True)


# How fax machines write a run of white or black points: 0 to 63, then 64 to 1728 in steps of 64, and 1792 to 2560 for both.
RUNS = [
    ("00110101 000111 0111 1000 1011 1100 1110 1111 10011 10100 00111 01000 001000 000011 110100 110101 101010 101011 0100111 0001100 0001000 0010111 "
    "0000011 0000100 0101000 0101011 0010011 0100100 0011000 00000010 00000011 00011010 00011011 00010010 00010011 00010100 00010101 00010110 00010111 "
    "00101000 00101001 00101010 00101011 00101100 00101101 00000100 00000101 00001010 00001011 01010010 01010011 01010100 01010101 00100100 00100101 "
    "01011000 01011001 01011010 01011011 01001010 01001011 00110010 00110011 00110100 11011 10010 010111 0110111 00110110 00110111 01100100 01100101 "
    "01101000 01100111 011001100 011001101 011010010 011010011 011010100 011010101 011010110 011010111 011011000 011011001 011011010 011011011 010011000 "
    "010011001 010011010 011000 010011011").split(),
    ("0000110111 010 11 10 011 0011 0010 00011 000101 000100 0000100 0000101 0000111 00000100 00000111 000011000 0000010111 0000011000 0000001000 "
    "00001100111 00001101000 00001101100 00000110111 00000101000 00000010111 00000011000 000011001010 000011001011 000011001100 000011001101 000001101000 "
    "000001101001 000001101010 000001101011 000011010010 000011010011 000011010100 000011010101 000011010110 000011010111 000001101100 000001101101 "
    "000011011010 000011011011 000001010100 000001010101 000001010110 000001010111 000001100100 000001100101 000001010010 000001010011 000000100100 "
    "000000110111 000000111000 000000100111 000000101000 000001011000 000001011001 000000101011 000000101100 000001011010 000001100110 000001100111 "
    "0000001111 000011001000 000011001001 000001011011 000000110011 000000110100 000000110101 0000001101100 0000001101101 0000001001010 0000001001011 "
    "0000001001100 0000001001101 0000001110010 0000001110011 0000001110100 0000001110101 0000001110110 0000001110111 0000001010010 0000001010011 "
    "0000001010100 0000001010101 0000001011010 0000001011011 0000001100100 0000001100101").split(),
]
LONG_RUNS = ("00000001000 00000001100 00000001101 000000010010 000000010011 000000010100 000000010101 000000010110 000000010111 000000011100 000000011101 "
    "000000011110 000000011111").split()
SIDES = {-3: "0000010", -2: "000010", -1: "010", 0: "1", 1: "011", 2: "000011", 3: "0000011"}


def fax(points: np.ndarray, ahead: bool = False, end: bool = True) -> str:
    """The bits of a black and white picture as fax machines write it (T.6). `ahead`: runs are written out at once if passing by the row above leads to that anyway, as some programs do."""
    def run(color: int, n: int) -> str:
        out = ""
        while n >= 2624:
            out, n = out + LONG_RUNS[12], n - 2560
        if n >= 1792:
            out, n = out + LONG_RUNS[(n - 1792) // 64], n % 64
        elif n >= 64:
            out, n = out + RUNS[color][63 + n // 64], n % 64
        return out + RUNS[color][n]

    out, wide = [], points.shape[1]
    above: list[int] = []

    def after(changes: list[int], x: int, c: int) -> int:                        # the index of the first change beyond x to the other color
        i = bisect.bisect_right(changes, x)
        return i + (i % 2 != c)

    def at(changes: list[int], i: int) -> int:
        return changes[i] if i < len(changes) else wide

    for row in points:
        now = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8)]))).tolist()
        a, color = -1, 0
        while a < wide:
            i, j = after(above, a, color), after(now, a, color)
            b1, b2, a1, a2 = at(above, i), at(above, i + 1), at(now, j), at(now, j + 1)
            side = a1 - b1
            if b2 < a1:
                k, many = i + 2, 1
                while ahead and at(above, k + 1) < a1 and many < 6:
                    k, many = k + 2, many + 1
                if not ahead or (many < 6 and abs(a1 - at(above, k)) <= 3):
                    out.append("0001")
                    a = b2
                    continue
                side = 9
            if abs(side) <= 3:
                out.append(SIDES[side])
                a, color = a1, 1 - color
            else:
                out.append("001" + run(color, a1 - max(a, 0)) + run(1 - color, a2 - a1))
                a = a2
        above = now
    return "".join(out) + ("000000000001" * 2 if end else "")


def scanned(g: np.random.Generator, size: int) -> bytes:
    """Pictures of black and white points within text that says how large they are, as rows of bits or as a fax. Now and then damaged, cut off, twice, or of another size than the text says.
    Only by name, as the others stay what they are then."""
    out, before = bytearray(), []
    form, ahead, gap = int(g.integers(0, 4)), bool(g.integers(0, 2)), int(g.integers(0, 3))
    share = float(g.choice([0, 0.5, 1]))
    while len(out) < 4 * size:
        if before and g.random() < 0.1:
            out += before[int(g.integers(0, len(before)))]
            continue
        wide = int(2 ** g.uniform(0, 11 if g.random() < 0.9 else 14))
        high = int(2 ** g.uniform(0, 7))
        kind = int(g.integers(0, 5))
        if kind == 0:
            points = np.zeros((high, wide), bool)
        elif kind == 1:
            points = g.random((high, wide)) < g.random()
        elif kind == 2:                                   # upright strokes that lean a little
            row = np.cumsum(g.random(wide) < 2 ** g.uniform(-8, -1)) % 2 > 0
            lean = g.uniform(-0.5, 0.5)
            points = np.array([np.roll(row, int(y * lean)) for y in range(high)]).reshape(high, wide)
        else:                                             # blots
            points = np.zeros((high, wide), bool)
            for _ in range(int(g.integers(1, 40))):
                y, x, r = int(g.integers(0, high)), int(g.integers(0, wide)), int(g.integers(1, 12))
                points[max(0, y - r):y + r, max(0, x - r):x + r * int(g.integers(1, 5))] = True
            points ^= g.random((high, wide)) < 0.002
        if g.random() < share:
            bits = fax(points, ahead if g.random() < 0.95 else not ahead, g.random() < 0.9)
            bits += ("0" if g.random() < 0.95 else "1") * (-len(bits) % 8)
            data = bytearray(int(bits or "0", 2).to_bytes((len(bits) + 7) // 8, "big"))
        else:
            data = bytearray(np.packbits(points ^ (form % 2 > 0), axis=1).tobytes())
        odd = g.random()
        if odd < 0.05 and data:
            data[int(g.integers(0, len(data)))] ^= 1 << int(g.integers(0, 8))
        elif odd < 0.1:
            data = data[:int(g.integers(0, len(data) + 1))]
        elif odd < 0.13:
            high += int(g.integers(-2, 3))
        elif odd < 0.16:                                  # another one follows without a word
            data += data[:int(g.integers(0, len(data) + 1))]
        head = [b"\nBI\n/W %d\n/H %d\n/IM true\n/BPC 1\nID ", b"picture of %d by %d points:\n", b"<< /Type 7 /Width %d /Height %d /K -1 >>\r\nstream\r\n", b"P4\n%d %d\n"][form] % (wide, high)
        piece = head + bytes(data) + [b"\nEI Q\nBT 12.3 0 Td (some words) Tj\n", b" \n", b"\r\nendstream\r\n", b"\nand so on, "][form]
        if g.random() < 0.2:
            piece += words(g, 40 + int(g.integers(0, 400)))
        if len(before) < 20:
            before.append(piece)
        out += piece + b"." * gap
    return bytes(out)


KINDS = [repeated, rounded, rounded, related, related, table, table, table, table, picture, words, numbers_as_text, page, letters, noise, runs, deflated, deflated, chained, chained, varied, varied, values, values, values, wide, calls, calls, linked, linked, printed, spelled, two_bytes, pictures, pictures, archives, cosines, video, sound, sound]


def sensor(g, size: int) -> bytes:
    """One picture as the sensor of a camera saw it, among other data, as raw photos hold it. It is longer than asked for. Only by name, as the others stay what they are then."""
    bits = int(g.choice([8, 10, 12, 14, 16]))
    form = str(g.choice(["as it is", "high byte first", "at the top", "tight"])) if 8 < bits < 16 else "as it is"
    w, samples = 16 * int(g.integers(20, 90)), (560_000 + size % 500_000) * 8 // (bits if form == "tight" or bits == 8 else 16)
    h = samples // w // 2 * 2 + 2
    y, x = np.mgrid[0:h, 0:w]
    light, red, blue = (sum(g.uniform(2, 30) * np.sin(x / g.uniform(9, 300) + y / g.uniform(-300, 300) + g.uniform(0, 6)) for _ in range(4)) for _ in range(3))
    for _ in range(int(g.integers(0, 9))):
        a, b = int(g.integers(0, h)), int(g.integers(0, w))
        light[a:a + h // 3, b:b + w // 4] += g.uniform(-60, 60)
    green, grain = int(g.integers(0, 2)), g.choice([0, 0.3, 1, 2, 4])
    m = 128 + light
    m[green::2, ::2], m[1 - green::2, 1::2] = g.uniform(0.3, 0.9) * m[green::2, ::2] + 0.2 * red[green::2, ::2], g.uniform(0.2, 0.9) * m[1 - green::2, 1::2] + 0.2 * blue[1 - green::2, 1::2]
    m += g.normal(0, 1, (h, w)) * grain * np.sqrt(np.clip(m, 1, 255) / 128)
    if g.random() < 0.3: m[:, :2 * int(g.integers(1, 20))] = g.uniform(0, 30)            # columns that no light gets to
    m = np.clip(np.round(m * 2.0 ** (bits - 8)), 0, (1 << bits) - 1).astype("<u2")
    if form == "at the top": m <<= 16 - bits
    if g.random() < 0.3 and bits > 8:                        # all samples have zeros at the bottom, but for some
        m &= 0xFFFC << (16 - bits if form == "at the top" else 0) & 0xFFFF
        some = g.random((h, w)) < g.choice([1e-5, 1e-4, 9e-4, 3e-3])
        m[some] |= int(g.integers(1, 4)) << (16 - bits if form == "at the top" else 0)
    body = without_gaps(m, bits, int(g.integers(0, 7 if bits == 12 else 6))) if form == "tight" else m.astype("u1" if bits == 8 else ">u2" if form == "high byte first" else "<u2").tobytes()
    other = lambda: (g.bytes, bytes, lambda n: bytes(g.integers(97, 123, n, dtype=np.uint8)))[int(g.integers(0, 3))](int(g.integers(0, 1 << int(g.integers(3, 17)))))
    if g.random() < 0.15: body = body[:len(body) // 2] + other() + body[len(body) // 2:]
    return other() + body + other()


def copied(g: np.random.Generator, size: int) -> bytes:
    """Stretches that were there before, as they were or with changes, between new data. In blocks of 20 KB most come from an earlier block. Only by name, as the others stay what they are then."""
    out = bytearray()
    while len(out) < 8 * size:
        if len(out) < 3000 or g.random() < 0.35:
            out += KINDS[int(g.integers(0, len(KINDS)))](g, int(300 * 2 ** g.uniform(0, 7)))[:40_000]
            continue
        n = int(40 * 2 ** g.uniform(0, 11))
        at = int(g.integers(0, len(out)))
        piece = bytearray(out[at:at + n])
        if g.random() < 0.15:                             # it goes on in itself
            piece = bytearray((bytes(out[-int(g.integers(1, 9000)):]) * (n // 100 + 1))[:n])
        for _ in range(int(g.integers(0, 4)) if g.random() < 0.4 else 0):
            piece[int(g.integers(0, len(piece)))] ^= 1 << int(g.integers(0, 8))
        out += piece
    return bytes(out)


def own_block(g: np.random.Generator, text: bytes) -> tuple[str, int]:
    """One block of bzip2 as no known packer would write it: tables, the choice between them, and which of equal rows it names are left to chance. Returns its bits and its sum."""
    run, i = bytearray(), 0
    while i < len(text):
        j = i
        while j < len(text) and j - i < 255 and text[j] == text[i]:
            j += 1
        run += text[i:min(j, i + 4)] + (bytes([j - i - 4]) if j - i >= 4 else b"")
        i = j
    twice, n = bytes(run) * 2, len(run)
    order = sorted(range(n), key=lambda k: twice[k:k + n])
    same = [r for r, k in enumerate(order) if twice[k:k + n] == run]
    used = sorted(set(run))
    recent, symbols, zeros = list(used), [], 0
    for k in order + [None]:
        at = recent.index(twice[k + n - 1]) if k is not None else -1
        if at == 0:
            zeros += 1
            continue
        while zeros:
            symbols.append(1 - zeros % 2)
            zeros = (zeros - 1) // 2
        symbols.append(at + 1 if at > 0 else len(used) + 1)
        if at > 0:
            recent.insert(0, recent.pop(at))
    alpha, tables, spans = len(used) + 2, int(g.integers(2, 7)), (len(symbols) + 49) // 50
    pick, picks, recent = [int(t) for t in g.integers(0, tables, spans)], "", list(range(tables))
    for t in pick:
        at = recent.index(t)
        picks += "1" * at + "0"
        recent.insert(0, recent.pop(at))
    codes, lengths = [], ""
    for _ in range(tables):
        least = max(1, (alpha - 1).bit_length())
        length = [least + int(x) for x in (g.integers(0, 4, alpha) if g.random() < 0.7 else np.zeros(alpha, int))]
        now, code, value = length[0], [""] * alpha, 0
        lengths += f"{now:05b}"
        for v in range(alpha):
            lengths += "10" * (length[v] - now) + "11" * (now - length[v]) + "0"
            now = length[v]
        for l in range(1, 21):
            for v in range(alpha):
                if length[v] == l:
                    code[v] = f"{value:0{l}b}"
                    value += 1
            value *= 2
        codes.append(code)
    total = 0xFFFFFFFF
    for b in text:
        total ^= b << 24
        for _ in range(8):
            total = (total << 1 ^ (0x04C11DB7 if total >> 31 else 0)) & 0xFFFFFFFF
    total ^= 0xFFFFFFFF
    groups = [any(b >> 4 == h for b in used) for h in range(16)]
    names = "".join("01"[x] for x in groups) + "".join("01"[16 * h + l in used] for h in range(16) if groups[h] for l in range(16))
    data = "".join(codes[pick[k // 50]][v] for k, v in enumerate(symbols))
    return f"{0x314159265359:048b}{total:032b}0{same[int(g.integers(0, len(same)))]:024b}{names}{tables:03b}{spans:015b}{picks}{lengths}{data}", total


def own_stream(g, text: bytes) -> bytes:
    """Such blocks, of any length, as a whole stream, which Python can read."""
    bits, total = "", 0
    while text:
        n = int(g.integers(1, 2500))
        one, s = own_block(g, text[:n])
        bits, total, text = bits + one, ((total << 1 | total >> 31) & 0xFFFFFFFF) ^ s, text[n:]
    bits += f"{0x177245385090:048b}{total:032b}"
    bits += "0" * (-len(bits) % 8)
    return b"BZh" + b"%d" % g.integers(1, 10) + int(bits, 2).to_bytes(len(bits) // 8, "big")


def sorted_blocks(g, size: int) -> bytes:
    """Streams of bzip2, by its own library and by the packer above, one behind the other or with something between them, whole, cut or damaged. Only by name, too."""
    out = b""
    for _ in range(int(g.integers(1, 7))):
        n = int(size * 2 ** g.uniform(-4, 4))
        text = b"".join(PLAIN[int(g.integers(0, len(PLAIN)))](g, n) for _ in range(int(g.integers(1, 4))))
        text = [text, text, bytes(int(n * 2 ** g.uniform(0, 8))), (text[:int(g.integers(1, 40))] or b"x") * int(g.integers(1, 3000)), b""][int(g.integers(0, 5))]
        one = own_stream(g, text[:int(2 ** g.uniform(0, 13))]) if g.random() < 0.3 else bz2.compress(text, int(g.integers(1, 10)))
        way = int(g.integers(0, 8))
        if way == 0:
            one = one[int(g.integers(0, len(one))):]
        elif way == 1:
            one = one[:int(g.integers(0, len(one)))]
        elif way == 2:
            one = bytearray(one)
            one[int(g.integers(0, len(one)))] ^= 1 << int(g.integers(0, 8))
        out += bytes(one) + (b"", b"", g.bytes(int(g.integers(0, 12))), words(g, 400), deflated(g, 2000))[int(g.integers(0, 5))]
    return out


def drawn(g, size: int) -> bytes:
    """Pictures as programs draw them, with pixels of 1 to 4 bytes: grounds, boxes, discs, and letters from a small alphabet. Some have few rows, or long ones, or one that is as short as rows can be; some break off, change their row, or lie behind a header or among others. Only by name, too."""
    out = b""
    for _ in range(int(g.integers(1, 4))):
        pix = int(g.integers(1, 5))
        w = [int(2 ** g.uniform(3, 10)), int(2 ** g.uniform(12, 14.1)), int(g.integers(1, 20))][int(g.choice([0, 0, 0, 0, 1, 2]))]
        h = int(np.clip(2 ** g.uniform(2, 9), 1, 600_000 // (w * pix) + 1))
        y, x = np.mgrid[:h, :w]
        v = np.full((h, w), int(g.integers(0, 256)))
        letters = g.integers(0, 256, (int(g.integers(2, 40)), 9, 6)) * (g.random((1, 9, 6)) < 0.5)
        for _ in range(int(g.integers(0, 40))):
            a, b, r = int(g.integers(0, h)), int(g.integers(0, w)), int(2 ** g.uniform(1, 7))
            tone, way = int(g.integers(0, 256)), int(g.integers(0, 4))
            if way == 0: v[a:a + r, b:b + 3 * r] = tone
            elif way == 1: v[np.hypot(y - a, x - b) < r] = tone
            elif way == 2: v[a:a + r, b:b + r] += (np.arange(v[a:a + r, b:b + r].shape[1]) // int(g.integers(1, 9)))[None]      # a gradient
            else:
                for k in range(b, min(b + 6 * r, w - 6), 7):
                    if a + 9 < h: v[a:a + 9, k:k + 6] = letters[int(g.integers(0, len(letters)))]
        if g.random() < 0.2: v = v + (g.random(v.shape) < g.uniform(0, 0.1)) * g.integers(0, 256, v.shape)
        table = g.integers(0, 256, (256, pix), dtype=np.uint8) if g.random() < 0.5 else np.arange(256)[:, None].repeat(pix, 1).astype(np.uint8)
        b = table[v.astype(int) % 256].reshape(h, -1).tobytes()
        way = int(g.integers(0, 6))
        if way == 0: b = b[:int(g.integers(1, len(b) + 1))]
        elif way == 1: b = b[:len(b) // 3] + b[len(b) // 3 + int(g.integers(1, 9)):]                # from here on the row begins elsewhere
        elif way == 2: b = g.bytes(int(g.integers(1, 200))) + b
        elif way == 3 and len(b) > 1: b = zlib.compress(b"".join(b"\0" + b[k:k + w * pix] for k in range(0, len(b), w * pix)), int(g.integers(1, 10)))      # as in a PNG file
        out += b
    return out


def colors(g, size: int) -> bytes:
    """Pictures whose pixels are few different words of 1, 3 or 4 bytes, in any order of the colors: bare, behind a header, or in rows as PNG has them, and those within a zip. Only by name, too."""
    out = b""
    for _ in range(int(g.integers(1, 4))):
        w, h = int(2 ** g.uniform(4, 9.5)), int(2 ** g.uniform(4, 9))
        k, pix = int(2 ** g.uniform(1, [8, 13][int(g.integers(0, 2))])), int(g.choice([1, 3, 3, 3, 4]))
        k = min(k, 256) if pix == 1 else k
        way = int(g.integers(0, 4))
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        if way == 0:                                         # soft, with noise
            v = np.sin(x * g.uniform(0, 0.1) + 1) + np.cos(y * g.uniform(0, 0.1)) + g.normal(0, g.uniform(0, 0.2), (h, w))
        elif way == 1:                                       # areas of one color, and thin lines
            v = np.zeros((h, w))
            for _ in range(int(g.integers(1, 30))):
                a, b = int(g.integers(0, h)), int(g.integers(0, w))
                v[a:a + int(g.integers(1, 90)), b:b + int(g.integers(1, 90))] = g.random()
        elif way == 2:
            v = g.random((h, w))
        else:                                                # the same again and again
            v = np.tile(g.random((8, 8)), (h // 8 + 1, w // 8 + 1))[:h, :w]
        index = ((v - v.min()) / (np.ptp(v) + 1e-9) * (k - 1)).astype(int)
        if g.random() < 0.3:                                 # under rows of another kind, which pass for a header
            top = int(g.integers(1, h // 2 + 1))
            index[:top] = g.integers(0, k, (top, w)) if g.random() < 0.7 else 0
        table = g.integers(0, 256, (k, pix), dtype=np.uint8) if g.random() < 0.6 else (np.arange(k)[:, None] * g.integers(1, 9, pix) % 256).astype(np.uint8)
        if pix == 1:
            table = g.permutation(256)[:k].astype(np.uint8)[:, None]
        if pix == 4 and g.random() < 0.7:
            table[:, 3] = 255
        rows = table[index].reshape(h, -1)
        shape = int(g.integers(0, 4))
        if shape == 0:
            one = rows.tobytes()
        elif shape == 1:
            one = g.bytes(int(g.integers(1, 200))) + rows.tobytes() + g.bytes(int(g.integers(0, 9)))
        else:
            raw, above, ways = rows.astype(np.int16), np.zeros(rows.shape[1], np.int16), g.integers(0, 5, h) if g.random() < 0.5 else np.full(h, int(g.integers(0, 5)))
            lines = []
            for line, f in zip(raw, ways):
                left, corner = np.concatenate([np.zeros(pix, np.int16), line[:-pix]]), np.concatenate([np.zeros(pix, np.int16), above[:-pix]])
                e = left + above - corner
                a, b, c = abs(e - left), abs(e - above), abs(e - corner)
                near = np.where((a <= b) & (a <= c), left, np.where(b <= c, above, corner))
                lines.append(bytes([f]) + ((line - [0, left, above, (left + above) // 2, near][f]) % 256).astype(np.uint8).tobytes())
                above = line
            one = zlib.compress(b"".join(lines), int(g.integers(1, 10)))
            if shape == 3:
                box = io.BytesIO()
                with zipfile.ZipFile(box, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr("a", one)
                    z.writestr("b", words(g, 3000))
                one = box.getvalue()
        out += one
    return out[:4 * MOST]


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


def fault(engine: str, file: Path, limit: int, other: str = "", threads: tuple[int, int] = (1, 1)) -> str:
    """Compresses and restores in two processes, where memory that was never written holds other values, so a choice that depends on it shows.
    `other` restores, if it is given: a build for another processor has to read the same stream. `threads`: for packing and for restoring."""
    packed, back = file.with_suffix(".packed"), file.with_suffix(".back")
    try:
        for step, source, target, junk, team in (("c", file, packed, "85", threads[0]), ("d", packed, back, "202", threads[1])):
            env = dict(os.environ, OMP_NUM_THREADS=str(team), MALLOC_PERTURB_=junk, GLIBC_TUNABLES=f"glibc.malloc.perturb={junk}")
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
            why = fault(engine, file, limit, other, (2 + number % 8, 1 + number // 8 % 9) if kind == "long" else (1 + number % 5, 1 + number // 5 % 5) if kind == "copied" else (1, 1))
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
