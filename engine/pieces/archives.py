"""Made-up archives: data that holds streams as zip, PNG and GIF pack them."""

import base64
import struct
import zlib

ARCHIVE = b"an archive"
SPELT = b"it says:"


def spelt(r):
    """A text in which bytes are spelled out in base64 or hexadecimal digits, in lines or as lists, and strings of 16 bits a character."""
    out, line, between = [SPELT], r.choice([b"\n", b"\r\n", b"\\n", b"\n    ", b'" +\n  "', b"\\\n", b"\n" + b" " * 47]), r.choice([b", ", b", 0x", b"\\x", b" ", b":", b"h, 0"])
    wide, width = r.random() < 0.3, r.choice([64, 76, 60, 32, 20, 128, 48])
    for _ in range(r.randrange(1, 12)):
        x = r.choice([r.randbytes, lambda n: prose(r, n)])(int(2 ** r.uniform(5, 11)))
        way = r.randrange(4)
        if wide:
            t = "".join(chr(b) if b < 128 or way else chr(b * 9) for b in prose(r, len(x))).encode("utf-16-be" if way == 1 else "utf-16-le")
        elif way < 2:
            t = base64.b64encode(x)
            t = t.rstrip(b"=") if r.random() < 0.3 else t[: len(t) - r.randrange(5)]
        else:
            t = x.hex().encode() if r.random() < 0.5 else x.hex().upper().encode()
        step = width
        if way == 3 and not wide:
            t, step = between.join(t[i : i + 2] for i in range(0, len(t), 2)), max(1, width // (2 + len(between))) * (2 + len(between))
        if not wide and r.random() < 0.8:
            t = line.join(t[i : i + step] for i in range(0, len(t), step))
        out += [t, r.choice([b"", b"\n", b'",\n', b"==\n", b"\0\0"]), prose(r, r.choice([0, 3, 40, 900]))]
    return b"".join(out)


def archive(r):
    """Texts packed as in zip files, PNG pictures and GIFs, each with a few bytes before it and behind it that a decoder can partly foretell."""
    out, mark = bytearray(ARCHIVE), r.choice([b"PK\7\x08", b"PK\3\4", r.randbytes(4)])
    again, order, size = r.randrange(5), r.sample(range(3), 3), None
    for _ in range(r.choice([1, 2, 3, 5, 12, 20])):
        out += r.randbytes(r.randrange(r.choice([1, 9, 40])))
        kind = r.randrange(8)
        if kind == 0:
            m = r.randrange(2, 9)
            text = bytes(b & (1 << m) - 1 for b in prose(r, r.randrange(20, 9000)))
            out += lzw(text, m, r.choice([0, 0, 0, r.randrange(5, 3000)]), r.choice([255, 255, 254, r.randrange(1, 256)]), r.random() < 0.2)
            continue
        text = drawn(r, size) if kind == 1 else prose(r, r.choice([100, 1000, 9000, 40000]) * r.randrange(1, 11) // 10)
        if kind == 1:
            size = r.choice([size, None])
        c = zlib.compressobj(r.choice([6, 6, 9, 1, r.randrange(10)]), zlib.DEFLATED, -15, r.choice([8, 8, 9, r.randrange(1, 10)]), r.choice([0, 0, 0, 0, 1, 2, 3, 4]))
        s = c.compress(text) + c.flush()
        whole = s
        if kind in (1, 2) and len(s) > 600 and r.random() < 0.8:  # in pieces, with what may stand between them
            sign, gap, rest, step = r.randbytes(4), r.choice([8, 4, 0, 12, 2, 6, 16]), s, r.choice([256, 1000, 3000, 8192])
            s = sign + rest[:step]
            rest = rest[step:]
            while rest:
                k = r.choice([step, step, r.randrange(step + 1)])
                s += r.randbytes(gap) + sign + rest[:k]
                rest = rest[k:]
        out += s
        if again and r.random() < 0.95:
            numbers = [zlib.crc32(text), len(whole), len(text)]
            out += mark + b"\0" * (again - 1) + b"".join(struct.pack("<I", numbers[k]) for k in order[: 1 + again % 3])
    return bytes(out + r.randbytes(r.randrange(20)))


def prose(r, n):
    words, out = [bytes(r.choices(b"abcdefghijklmnopqrstuvwxyz", k=r.randrange(1, 9))) for _ in range(r.choice([5, 60, 800]))], b""
    if r.random() < 0.2:
        return b"\0" * n if r.random() < 0.3 else r.randbytes(n // 9) * 9
    while len(out) < n:
        out += b" ".join(r.choices(words, k=20)) + b"\n"
    return out[:n]


def drawn(r, size):
    """A picture whose rows were stored as differences, each in one of five ways. A few bytes may follow."""
    width, pixel = size or (r.choice([17, 64, 100, 300, 1500]), r.choice([1, 2, 3, 4, 6, 8]))
    width = max(width // pixel, 3) * pixel
    above, out = bytes(width), bytearray()
    ways = r.choice([[0, 1, 2, 3, 4], [1], [4], [0, 2], [3, 4]])
    for _ in range(r.randrange(8, 40) if r.random() < 0.1 else r.randrange(16500, 40000) // (width + 1)):
        row = bytes((a + b + r.randrange(-3, 4)) // 2 & 255 for a, b in zip(above, bytes([128] * pixel) + above))
        way, line = r.choice(ways), bytearray()
        for i, v in enumerate(row):
            a, b, c = (row[i - pixel], above[i], above[i - pixel]) if i >= pixel else (0, above[i], 0)
            p = a + b - c
            near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            line.append(v - [0, a, b, (a + b) // 2, near][way] & 255)
        out += bytes([way]) + line
        above = row
    return bytes(out) + (b"" if r.random() < 0.7 else bytes(r.randrange(width)))


def lzw(text, m, every, block, spare):
    """As GIF has it: the bits of a symbol, and blocks of codes with their length in front."""
    clear = 1 << m
    acc, fill, width, following, table, codes, out = clear, m + 1, m + 1, clear + 2, {}, 0, bytearray()
    prefix = text[0]
    for at in range(1, len(text) + 1):
        if at < len(text) and (prefix, text[at]) in table:
            prefix = table[prefix, text[at]]
            continue
        acc |= prefix << fill
        fill += width
        codes += 1
        if at < len(text):
            if following < 4096:
                table[prefix, text[at]] = following
            prefix = text[at]
        if following <= 4096:
            if following == 1 << width and width < 12:
                width += 1
            following += 1
        if codes == every and at < len(text):
            acc |= clear << fill
            fill += width
            table, width, following, codes = {}, m + 1, clear + 2, 0
        while fill >= 8:
            out.append(acc & 255)
            acc >>= 8
            fill -= 8
    acc |= clear + 1 << fill
    fill += width
    out += acc.to_bytes((fill + 7) // 8, "little") + bytes(spare)
    return bytes([m]) + b"".join(bytes([len(out[i : i + block])]) + out[i : i + block] for i in range(0, len(out), block)) + b"\0"
