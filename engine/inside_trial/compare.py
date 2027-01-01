"""compare.py FROM TO COUNT: tests engine/inside with COUNT made-up blocks for each seed from FROM to TO. Stops at the first difference.

Blocks that hold each other in all the ways that are ported, whole and damaged, go through `unpack` of prototype/fast/fast.c and of engine/inside. Both
have to give the same data, or refuse the block for the same reason. Where only the checksum is wrong, the block gets the right one and goes through
both once more, so what comes out of damaged data is compared too. Some blocks may take only so much memory.

Set TMPDIR if /tmp is small, and C to a program that an earlier run left there, to save the minutes that building it takes.
CFLAGS adds to C's options: with -DFAST_SWITCHES, C heeds its switches for experiments, such as FAST_DEBUG=1.
RATTLE may name a driver that is there already, and FAST the folder of another version of the C code.
HIDDEN is how many of 100 blocks hold a picture whose colors come from hidden planes (see lattice.h), which is slow to pack; without it, that is 3.
LINES is how many of 100 blocks are text with a made-up table, 5 without it, and RECORDS, TOKENS, RANKED and ASKED are the weights of the paths of records, tokens,
ranks and pictures of few colors, 2 without them, and SHAPES that of vectors and of triangles, 1 without it.
ARCHIVES is how many of 100 blocks have packed streams in them, 5 without it, CHAINED how many hold records that say how long they are, 5 without it, and
WAVED how many hold pictures of cosines, 5 without it, FILMED how many are films, 5 without it, COUNTED how many are text with counters, 5 without it, and SHAPED how many hold vectors or triangles outermost, 5 without it.
The last line says how often a part was packed in each way, and how many pictures C did find such planes in."""

import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/inside_trial/inside_trial")
sys.path[1:1] = [str(ROOT / "engine" / "tables_trial"), str(ROOT / "engine" / "pieces")]
from archives import ARCHIVE, SPELT, archive, spelt  # noqa: E402
from chained import chain_changed, chained  # noqa: E402
from frames import frame, width  # noqa: E402
from pieces import FAST, build, films_made, once, unsort_checked  # noqa: E402

M = (1 << 64) - 1
PORTED = ["STORE", "BYTES", "NUM", "GRID", "BWT", "CUT", "TURN", "FEW", "BITS", "RANKS", "UNIT", "REL", "JUMPS", "LINKS", "DIFF", "WORDS", "WRAP", "DECIMALS", "TEXT", "CM", "OPEN", "PIECES", "MIDDLE", "SPELLED", "CHAIN", "TOKENS", "COSINES", "VIDEO", "SORTED", "POINTS", "ASKED", "VECTORS", "CORNERS", "COUNTERS"]
EDGE = 5  # the depth of the bytes around rows, which are only stored, sorted or foretold
coders = None  # the C program, which waits for data to code
reached = {}  # how often a part was packed in each way
records = set()  # the data of records that `chained` made
counting = set()  # text with numbers that go by the ones before them
recolored = {}  # films whose colors come from another one: what unpacking them takes, their first notes, tables and lists, and that film
filmed = {}  # films: what unpacking them takes, their first notes, those of sound, their frames, and what lies between
tight = []  # how much memory the outermost vectors or triangles of a block take beside its own
waved = {}  # data with pictures of cosines: what is left without them, and the notes that say what they were
dotted = {}  # the same for pictures of black and white points


def put(v, r=None):
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    out.append(v)
    if r and r.random() < 0.01:  # longer than it has to be
        out[-1] |= 128
        out += bytes([128] * r.randrange(3)) + b"\0"
    return bytes(out)


def odd(r, v):
    """Mostly v, but now and then another number: one beside it, or one at the edge of what fits."""
    if r.random() < 0.997:
        return v
    return r.choice([0, 1, max(v - 1, 0), v + 1, 2 * v, 127, 128, (1 << 26) - 1, 1 << 26, (1 << 26) + 1, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, 1 << 31, 1 << 32, (1 << 32) + v, 1 << 40, (1 << 63) - 1, 1 << 63, M, r.randrange(1 << 64)])


def stored(r, data, depth, inner):
    return data if r.random() < 0.997 else data[: r.randrange(len(data) + 1)]


def cut(r, data, depth, inner):
    n = len(data)
    count = min(r.choice([1, 2, 2, 3, 5, 9, 1023, 1024, 1025]), n) if r.random() < 0.98 else 0
    ends = sorted(r.sample(range(1, n), count - 1)) + [n] if count else []
    out, at = [put(odd(r, count), r)], 0
    for end in ends:
        piece = packed(r, data[at:end], 0, True)
        out += [put(odd(r, end - at), r), put(odd(r, len(piece)), r), piece]
        at = end
    return b"".join(out)


def turn(r, data, depth, inner):
    w, swap, skip = r.choice([2, 3, 4, 8]), r.randrange(2), 0
    if r.random() < 0.7:
        skip = r.randrange(min(w, len(data) + 1))
    if ARCHIVE in data and r.random() < 0.8:  # so that its streams are still there, one deeper
        swap = 0
    front, d = data[:skip], bytearray(data[skip:])
    if swap:
        for i in range(0, len(d) - w + 1, w):
            d[i : i + w] = d[i : i + w][::-1]
    return put(odd(r, w), r) + put(odd(r, swap | (r.random() < 0.01) << 1), r) + put(odd(r, skip), r) + packed(r, bytes(d) + front, depth + 1, inner)


def coded(r, path, parameter, data):
    """What a coder of fast.c makes of the data, or now and then anything."""
    if r.random() < 0.1:
        return r.randbytes(r.randrange(len(data) + 9))
    return asked(path, parameter, data)


def asked(path, parameter, data):
    coders.stdin.write(struct.pack("<III", path, parameter, len(data)) + data)
    coders.stdin.flush()
    return coders.stdout.read(struct.unpack("<I", coders.stdout.read(4))[0])


def repeats(r, data, depth, inner):
    return coded(r, 1, 0, data)


def sorts(r, data, depth, inner):
    return coded(r, 4, r.randrange(1 << 32), data)


def moved(r, path, data, depth, inner):
    """Data with places instead of distances, and what says so in front of it."""
    got = asked(path, r.randrange(1 << 32), data)
    head, data = got[1 : len(got) - len(data)], got[len(got) - len(data) :]
    if r.random() < 0.1:
        head = hurt(r, bytearray(head))
    return head + packed(r, data, depth, inner)


def vectors(r, data, depth, inner):
    """Data with runs of vectors, without their last numbers."""
    got = asked(31, r.randrange(1 << 32), data) if data else b""
    if not got:
        return r.randbytes(9)
    head, changed_data = got[: len(got) - len(data)], got[len(got) - len(data) :]
    reached["runs of vectors"] = reached.get("runs of vectors", 0) + 1
    if depth == 0:
        i = count = 0
        while head[i] >= 128:
            count, i = count | (head[i] & 127) << 7 * i, i + 1
        tight.append(24 * (count | head[i] << 7 * i) + 6 * len(data))
    if r.random() < 0.1:
        head = hurt(r, bytearray(head))
    return head + packed(r, changed_data, depth, inner)


def corners(r, data, depth, inner):
    """Data with lists of triangles: where they are, a byte for each corner, the other bytes of large numbers, and all else."""
    got = asked(32, r.randrange(1 << 32), data) if data else b""
    if not got:
        return r.randbytes(9)
    need, i, parts = struct.unpack_from("<I", got)[0], 4, []
    while i < len(got):
        size = struct.unpack_from("<I", got, i)[0]
        parts.append(got[i + 4 : i + 4 + size])
        i += 4 + size
    head, code, far, rest = parts
    reached["triangles"] = reached.get("triangles", 0) + 1
    reached["triangles with large numbers"] = reached.get("triangles with large numbers", 0) + (len(far) > 0)
    if depth == 0:
        tight.append(need + 6 * max(len(code), len(far), len(rest)))
    if r.random() < 0.1:
        head = hurt(r, bytearray(head))
    if r.random() < 0.1:  # any byte may stand for a corner, but most of these lead to numbers that are too large
        code = bytearray(code)
        for _ in range(r.choice([1, 1, 3])):
            code[r.randrange(len(code))] = r.choice([r.randrange(30), r.randrange(256), 191, 192, 254, 255])
        code = bytes(code)
    if far and r.random() < 0.1:
        far = hurt(r, bytearray(far))
    if r.random() < 0.02:  # more than is asked for
        far += r.randbytes(r.randrange(1, 5))
    out = head + put(odd(r, len(far)), r) + packed(r, code, depth + 1, inner)
    return out + (packed(r, far, depth + 1, inner) if far else b"") + (packed(r, rest, depth, inner) if rest else b"")


def lines(r, data, depth, inner):
    return coded(r, 5, r.randrange(1 << 32), data)


def columns(r, data, depth, inner):
    return coded(r, 6, r.randrange(1 << 32), data)


def tokens(r, data, depth, inner):
    if r.random() < 0.05:  # any answers, or any byte that parts fields
        got = r.randbytes(r.randrange(2 * len(data) + 9))
        return put(r.choice([0, 9, 10, 44, 48, 97, 200, 255, 256]), r) + put(len(got), r) + got
    return asked(17, 0, data)


def places(r, data, depth, inner):
    return moved(r, 8, data, 4, inner)


def jumps(r, data, depth, inner):
    return moved(r, 19, data, 4, inner)


def links(r, data, depth, inner):
    return moved(r, 20, data, 3, inner)


def told(r, path, data, depth, inner):
    """Text that is written another way, and what says so in front of it, with its length."""
    got = asked(path, r.randrange(1 << 32), data)
    if not got:
        return r.randbytes(5)
    m = struct.unpack("<I", got[:4])[0]
    head, text = got[5 : len(got) - m], got[len(got) - m :]
    if r.random() < 0.1:
        head = hurt(r, bytearray(head))
    if r.random() < 0.1:
        text = hurt(r, bytearray(text))
    return head + put(odd(r, len(text)), r) + packed(r, text, depth, inner)


def amounts(r, data, depth, inner):
    return told(r, 9, data, 4, inner)


def counters(r, data, depth, inner):
    """Text whose numbers are stored as how far they are from what a rule for their place says. Its length stands between the marks and the rules."""
    got = asked(33, r.randrange(1 << 32), data)
    if not got:
        return r.randbytes(9)
    m = struct.unpack_from("<I", got)[0]
    head, text = got[5 : len(got) - m], got[len(got) - m :]
    ends = [i + 1 for i, b in enumerate(head[:40]) if b < 128][:4]
    kind = 0
    for i in range(ends[0]):
        kind |= (head[i] & 127) << 7 * i
    front, rules = head[: ends[2]], head[ends[3] :]
    assert len(rules) == 5 * (kind // 3)
    if r.random() < 0.1:
        front = hurt(r, bytearray(front))
    if r.random() < 0.1:
        rules = hurt(r, bytearray(rules))
    if r.random() < 0.1:
        text = hurt(r, bytearray(text))
    return front + put(odd(r, len(text)), r) + rules + packed(r, text, depth, inner)


def words(r, data, depth, inner):
    return told(r, 11, data, 3, inner)


def breaks(r, data, depth, inner):
    """Text without the line breaks that a program put there. Its length stands between the mark and the rules."""
    got = asked(13, r.randrange(1 << 32), data)
    if not got:
        return r.randbytes(5)
    m, rules = struct.unpack("<I", got[:4])[0], 2 * ((len(data) + 65535) // 65536)
    mark, by, text = got[5:6], got[len(got) - m - rules : len(got) - m], got[len(got) - m :]
    if r.random() < 0.1:
        by = r.randbytes(rules)
    if r.random() < 0.1:
        mark = put(r.choice([0, 9, 10, 13, 31, 32, 33, r.randrange(1 << 64)]))
    if r.random() < 0.1:
        text = hurt(r, bytearray(text))
    return mark + put(odd(r, len(text)), r) + by + packed(r, text, 2, inner)


def decimals(r, data, depth, inner):
    return told(r, 21, data, depth, inner)


def sound(r, data, depth, inner, deeper):
    """Sound that a lossy codec made of blocks, with as many samples as fit. It is made up, and so are the samples that no block covers."""
    n = len(data)
    head = min(r.choice([0, 0, 1, 50]), n)
    many = (n - head) // 2
    coders.stdin.write(struct.pack("<IIII", 2, r.randrange(1 << 32), 4, many))
    coders.stdin.flush()
    got = coders.stdout.read(struct.unpack("<I", coders.stdout.read(4))[0])
    left, got = int.from_bytes(got[:4], "little"), got[4:]
    if r.random() < 0.02:
        got = hurt(r, bytearray(got))
    reached["sound in sound"] = max(reached.get("sound in sound", 0), 18 - deeper)
    return put(0, r) + put(odd(r, head), r) + got + packed(r, data[:head] + data[head + 2 * many :], EDGE, inner) + numbers(r, bytes(2 * left), depth, inner, deeper - 1)


def opened(r, data, depth, inner):
    """Data with packed streams in it, taken apart. Says itself which path that is: 23 if there are pictures, streams in pieces, or numbers that follow from the streams."""
    got = asked(7, 0, data)
    if not got:
        return put(r.choice([7, 23]), r) + r.randbytes(9)
    path, head, parts = apart(got)
    reached[f"streams by path {path}"] = reached.get(f"streams by path {path}", 0) + 1
    reached["pictures in streams"] = reached.get("pictures in streams", 0) + len(parts) - 3
    return put(path, r) + with_parts(r, head, parts, depth + 1, inner, depth or 1)


def apart(got):
    """A path's number, what stands in front of its parts, and the parts."""
    path, size = struct.unpack_from("<II", got)
    head, i, parts = got[8 : 8 + size], 8 + size, []
    while i < len(got):
        n = struct.unpack_from("<I", got, i)[0]
        parts.append(got[i + 4 : i + 4 + n])
        i += 4 + n
    return path, head, parts


def with_parts(r, head, parts, depth, inner, own=None):
    """The first part may stand less deep than the others: `own`."""
    if r.random() < 0.3:
        head = hurt(r, bytearray(head))
    out = [head]
    for k, part in enumerate(parts):
        if r.random() < 0.02:
            part = hurt(r, bytearray(part)) if part else r.randbytes(9)
        out.append(put(odd(r, len(part)), r))
        if part:
            deep = own if own and not k else depth
            if deep < depth:
                reached["rests as deep as their data"] = reached.get("rests as deep as their data", 0) + 1
            inside = packed(r, part, deep, inner)
            out += [put(odd(r, len(inside)), r), inside]
    return b"".join(out)


def spells(r, data, depth, inner):
    """With runs of symbols taken out, or of characters of 16 bits."""
    if not data:
        return r.randbytes(9)
    _, head, parts = apart(asked(22, r.randrange(1 << 32), data))
    return with_parts(r, head, parts, 0, inner)


def chains(r, data, depth, inner):
    """Records in columns, as C's packer takes them apart."""
    got = asked(10, 0, data) if data else b""
    if not got:
        return r.randbytes(9)
    reached["records that C took apart"] = reached.get("records that C took apart", 0) + 1
    return chain_parts(r, got, inner)


def chain_parts(r, got, inner):
    """The head, the words, the strings and what isn't built like the others, each as another path packs it, and the coded columns."""
    _, head, parts = apart(got)
    if r.random() < 0.2:
        head = hurt(r, bytearray(head))
    out = [head]
    for part in parts[:3]:
        if r.random() < 0.02:
            part = hurt(r, bytearray(part)) if part else r.randbytes(9)
        out.append(put(odd(r, len(part)), r))
        if part:
            out.append(packed(r, part, 4, inner))
    code = parts[3]
    if r.random() < 0.2:
        code = hurt(r, bytearray(code))
    return b"".join(out) + code


def waves(r, path=24):
    """Data with made-up pictures of cosines, or of black and white points."""
    got = asked(path, r.randrange(1 << 32), b"")
    n = struct.unpack_from("<I", got)[0]
    left = struct.unpack_from("<I", got, 4 + n)[0]
    data = got[4 : 4 + n]
    (waved if path == 24 else dotted)[data] = got[8 + n : 8 + n + left], got[8 + n + left :]
    return data


def points(r, data, depth, inner):
    return cosines(r, data, depth, inner, dotted, "pictures of points")


def cosines(r, data, depth, inner, known=waved, name="pictures of cosines"):
    """Without the pictures, which stand behind the rest."""
    if data not in known:
        return r.randbytes(9)
    rest, notes = known[data]
    reached[name] = reached.get(name, 0) + 1
    inside = packed(r, rest, depth, inner) if rest else b""
    if r.random() < 0.1:
        notes = hurt(r, bytearray(notes))
    return put(odd(r, len(rest)), r) + put(odd(r, len(inside)), r) + inside + notes


def movie(r):
    """A made-up film. What lies between its frames may be another one, or anything else that has a path of its own."""
    data = r.choice([lambda: b"", lambda: b"", lambda: b"", lambda: waves(r), lambda: waves(r, 29), lambda: archive(r), lambda: spelt(r), lambda: noise(r, r.randrange(3000))])()
    for _ in range(r.choice([1, 1, 1, 1, 2, 2, 3, r.randrange(1, 20)])):
        got = asked(27, r.randrange(1 << 32), data)
        n, need, form, odds, frames, low, others = struct.unpack_from("<7I", got)
        data, i = got[28 : 28 + n], 28 + n
        notes = []
        for size in (form, odds, low, others):
            notes.append(got[i : i + size])
            i += size
        kinds, parts = [], []
        for _ in range(frames):
            gap, kind, size = struct.unpack_from("<3I", got, i)
            kinds.append((gap, kind, got[i + 12 : i + 12 + size]))
            i += 12 + size
        for _ in range(2):
            size = struct.unpack_from("<I", got, i)[0]
            parts.append(got[i + 4 : i + 4 + size])
            i += 4 + size
        filmed[data] = need, *notes, kinds, parts
        while r.random() < 0.3:  # another one whose colors come from it. That one can't have others from it, but that is left to the two programs
            got = asked(1027, r.randrange(1 << 32), data)
            if not got:
                break
            i, of = 0, []
            for _ in range(3):
                size = struct.unpack_from("<I", got, i)[0]
                of.append(got[i + 4 : i + 4 + size])
                i += 4 + size
            need = len(of[1]) + max((filmed.get(data) or recolored.get(data))[0], struct.unpack_from("<I", got, i)[0])
            recolored[of[2]] = need, of[0], of[1], data
            data = of[2]
    return data


def colored(r, data, depth, inner):
    """What is said of the larger film, the tables and lists, and the smaller film."""
    _, notes, part, smaller = recolored[data]
    reached["films with colors from smaller ones"] = reached.get("films with colors from smaller ones", 0) + 1
    if r.random() < 0.05:
        notes = hurt(r, bytearray(notes))
    if r.random() < 0.05:
        part = hurt(r, bytearray(part)) or b"\0"
    inside = packed(r, part, depth, inner)
    return b"\5" + notes + put(odd(r, len(part)), r) + put(odd(r, len(inside)), r) + inside + put(27 if r.random() < 0.995 else 0, r) + films(r, smaller, depth, inner)


def films(r, data, depth, inner):
    """The notes, the frames, what their samples have beside that, and what lies between them, in one or two streams."""
    if data in recolored:
        return colored(r, data, depth, inner)
    if data not in filmed:
        return r.randbytes(9)
    _, form, odds, low, others, frames, parts = filmed[data]
    reached["films"] = reached.get("films", 0) + 1
    if r.random() < 0.05:
        form = hurt(r, bytearray(form))
    if r.random() < 0.05:
        odds = hurt(r, bytearray(odds))
    out, packs = [form], []
    for gap, kind, body in frames:
        if kind == 3:
            reached["frames packed in another way"] = reached.get("frames packed in another way", 0) + 1
            body = packed(r, body, depth, inner) if r.random() < 0.995 else put(27, r) + b"\0" + put(len(body) + 1, r) + put(0, r) + body
        elif kind and r.random() < 0.01:
            body = hurt(r, bytearray(body))
        out += [put(odd(r, gap), r), put(odd(r, 2 * len(body) + (kind & 1)), r)]
        packs.append(body)
    out += packs
    if low:
        reached["films with bits put aside"] = reached.get("films with bits put aside", 0) + 1
        inside = packed(r, low, depth, inner)
        out += [put(odd(r, len(inside)), r), inside]
    if others:
        reached["films with samples that no table has"] = reached.get("films with samples that no table has", 0) + 1
        others = hurt(r, bytearray(others)) if r.random() < 0.05 else others
    out += [others, odds]
    for part in parts:
        if part:
            inside = packed(r, part, depth, inner)
            out += [put(odd(r, len(inside)), r), inside]
    return b"".join(out)


def begun(r, data, depth, inner):
    """With a made-up block in front of some bit, C's or any bytes."""
    if not data:
        return b"\0" * r.randrange(4)
    bit = r.randrange(8 * len(data))
    at, low = bit >> 3, (1 << (bit & 7)) - 1
    if r.random() < 0.5:
        x = asked(25, bit, data)
        k, x = struct.unpack_from("<I", x)[0], x[4:]
    else:
        front = r.randbytes(r.choice([0, 1, 5, 300, 300, 33791, 33792, 33793]))
        k, x = len(front), data[:at] + front + bytes([data[at] & ~low | r.randrange(low + 1)]) + data[at + 1 :]
    return put(odd(r, bit), r) + put(odd(r, data[at] & low), r) + put(odd(r, k), r) + packed(r, x, 0, inner)


def few(r, data, depth, inner):
    values = sorted(set(data))[:4] or [65]
    if r.random() < 0.03:
        values = values[: r.randrange(1, len(values) + 1)] + [7] * r.randrange(3)
    stream = coded(r, 12, 0, data if len(set(data)) <= 4 else bytes(values[b % len(values)] for b in data))
    return put(odd(r, len(values)), r) + bytes(values) + put(odd(r, len(stream)), r) + stream


def bits(r, data, depth, inner):
    row = r.choice([8, 9, 1024, r.randrange(8, 1025), r.choice([20, 33, 100])])
    stream = coded(r, 14, row, data)
    return put(r.choice([0, 7, 1025]) if r.random() < 0.003 else odd(r, row), r) + put(odd(r, len(stream)), r) + stream


def questions(r, data, depth, inner):
    """A picture of few colors, in rows of any length. Some streams are for fewer bits a color than the data has."""
    row = r.choice([80, 81, 65536, r.randrange(80, 65537), r.randrange(80, 300), r.randrange(80, 300)])
    deep = max(1, max(data, default=0).bit_length())
    deep = r.choice([deep, deep, deep, r.randrange(1, 9)])
    stream = coded(r, 30, row | deep << 17, bytes(b & (1 << deep) - 1 for b in data))
    return put(r.choice([0, 79, 65537]) if r.random() < 0.003 else odd(r, row), r) + put(r.choice([0, 9]) if r.random() < 0.003 else odd(r, deep), r) + put(odd(r, len(stream)), r) + stream


def ranks(r, data, depth, inner):
    colors = r.random() < 0.4  # words of 1, 3 or 4 bytes, whose values may stand in any order
    n, w = len(data), r.choice([1, 3, 3, 4] if colors else [2, 2, 4, 8, 3])
    own = colors and (w == 1 or r.random() < 0.8)
    swap, order, head = r.randrange(2), r.randrange(3), r.randrange(min(n, 12) + 1)
    if own or w == 3:
        swap, order = 0, 3 if own else 0
    if r.random() < 0.05:  # any form, with ranks and values that fit it, so that nothing but the form can be refused
        w, swap, order = r.choice([1, 2, 3, 3, 4, 5, 8]), r.randrange(2), r.randrange(4)
        own = order == 3
        reached["ranks of any form"] = reached.get("ranks of any form", 0) + 1
    words = (n - head) // w if r.random() < 0.7 else r.randrange((n - head) // w + 1)
    top = 1 << (8 * w - 1)

    def key(at):
        x = int.from_bytes(data[at : at + w], "big" if swap else "little")
        return x if order in (0, 3) else x ^ top if order == 1 or not x & top else 2 * top - 1 - x

    keys = [key(head + i * w) for i in range(words)]
    values = sorted(set(keys)) or [r.randrange(1 << 8 * w if own else 1 << 64)]
    if own:
        r.shuffle(values)
    if r.random() < 0.02:  # some ranks have no value then
        del values[r.randrange(1, len(values) + 1) :]
    del values[1 << 16 :]  # a rank has 2 bytes at most
    place = {v: i for i, v in enumerate(values)}
    many = len(values) > 256
    t = b"".join(place.get(k, r.randrange(1 << 16 if many else 256)).to_bytes(2 if many else 1, "little") for k in keys)
    if own:
        listed, numbers = b"".join(v.to_bytes(w, "little") for v in values), []
        if r.random() < 0.01:
            listed = listed[: r.randrange(len(listed) + 1)]
    else:
        listed = coded(r, 18, 0, b"".join(struct.pack("<Q", b - a - 1) for a, b in zip(values, values[1:])))
        numbers = [values[0] if r.random() < 0.98 else r.randrange(1 << 64), len(listed)]
    numbers = [w << 3 | order << 1 | swap, head, words, len(values), *numbers]
    if r.random() < 0.01:
        numbers[0] = r.randrange(80)
    if r.random() < 0.003:
        numbers[3] = r.choice([0, 255, 256, 257, 65535, 65536, 65537])
    edge = data[:head] + data[head + words * w :]
    deep = 2 if depth < 2 else 3
    name = f"ranks of {w} bytes{' in an order of their own' if own else ''}{' at depth 2' if depth == 2 else ''}"
    reached[name] = reached.get(name, 0) + 1
    return b"".join(put(odd(r, v), r) for v in numbers) + listed + packed(r, t, deep, inner) + packed(r, edge, deep, inner)


def bits_of(u):
    return int.from_bytes(struct.pack("<d", u), "little")


def unit(r):
    """The bits of a unit: an everyday one, one at the edge of what floats are, or now and then no unit at all."""
    if r.random() < 0.002:
        return r.choice([0, 1 << 63, bits_of(-0.5), 0x7FF << 52, (0x7FF << 52) + 1, M, 1 << 51 | 0x7FF << 52])
    if r.random() < 0.2:
        return r.choice([1, 2, (1 << 52) - 1, 1 << 52, (0x7FF << 52) - 1, r.randrange(1, 0x7FF << 52)])
    return bits_of(r.choice([1.0, 0.1, 0.01, 0.001, 100.0, 1000.0, 1 / 3, 1 / 1024, 1e-300, 1e300, 1e-45, 1e38, 2.0 ** r.randrange(-1074, 1024), r.random() + 1e-9]))


def units(r, data, depth, inner):
    """Records with columns of floats. The whole numbers are made up, so what comes out has little to do with the data."""
    n = len(data)
    alone = r.random() < 0.3
    size = r.choice([4, 8]) if alone else r.choice([4, 5, 8, 12, 16, 17, 24, 32, 511, 512, r.randrange(4, 513)])
    head = r.choice([0, 0, r.randrange(min(n + 1, size))])
    cols, at = [], 0
    while not cols or (not alone and len(cols) < 33 and r.random() < 0.8):
        w = size if alone else r.choice([4, 4, 8])
        gap = 0 if alone else r.choice([0, 0, 0, 1, 4, r.randrange(9)])
        if at + gap + w > size:
            if not cols:
                size, cols, at = 8, [], 0
                continue
            break
        nb = r.choice([1, 1, 2, 2, 3, 4, 8, r.randrange(1, 9)])
        top = r.randrange(max((1 << (8 * r.randrange(1, nb + 1))) - 2, 1))
        low = r.choice([0, r.randrange(1000), r.randrange(1 << r.randrange(1, 65))])  # as it is sent: 0, -1, 1, -2, ...
        cols.append((at + gap, w, nb, r.randrange(2), r.randrange(2), r.randrange(2), low, top, unit(r)))
        at += gap + w
    main, raws, sides = [], [], []
    for _ in range((n - head) // size):
        at = 0
        for c in cols:
            main.append(r.randbytes(c[0] - at))
            v = r.randrange(1 << (8 * c[2])) if r.random() < 0.02 else c[7] + r.choice([1, 2, 2]) if r.random() < 0.2 else r.randrange(min(c[7] + 1, r.choice([100, 1 << 64])))
            v &= (1 << (8 * c[2])) - 1
            main.append(v.to_bytes(c[2], "little" if alone else "big"))
            if c[4]:
                (sides if alone else main).append(bytes([r.choice([0, 0, 1, 255, r.randrange(256)])]))
            if v == c[7] + 2:
                x = r.choice([0.0, 1.0, r.random(), r.random() * 1e6, r.random() * 1e16, 1e15, -1e15, 0.5, 1.5, 2.5, float("inf"), float("nan")])
                raws.append(r.randbytes(c[1]) if r.random() < 0.3 else struct.pack("<f" if c[1] == 4 else "<d", x))
            at = c[0] + c[1]
        main.append(r.randbytes(size - at))
    d = b"".join(main + sides + raws) + data[:head] + data[head + (n - head) // size * size :]
    if r.random() < 0.01:
        d = d[: r.randrange(len(d) + 1)] if r.random() < 0.5 else d + b"more"
    out = [put(odd(r, v), r) for v in (size, head, len(cols), len(d))]
    for at, w, nb, step, off, div, low, top, u in cols:
        form = div << 4 | w | step << 1 | off
        if r.random() < 0.002:
            form = r.randrange(1 << 40)
        out += [put(odd(r, v), r) for v in (at, form, nb, low, top)] + [u.to_bytes(8, "little")]
    return b"".join(out) + packed(r, d, 2, inner)


def numbers(r, data, depth, inner, deeper=17):
    """A table, or sound. Its rows are made up, so only the bytes around them are those of the data. Sound holds a table in its turn, at most 16 times."""
    if deeper and (r.random() < 0.3 or deeper < 14 and r.random() < 0.97):
        return sound(r, data, depth, inner, deeper)
    n, columns, (dec, w) = len(data), r.choice([1, 1, 2, 3, 4, 5, 8, 33, 64]), width(r)
    head = min(r.choice([0, 0, 1, 50]), n)
    rows = (n - head) // (w * columns) * w * columns
    edge = data[:head] + data[head + rows :]
    return frame(r, n, head, w, columns, dec, lambda m: packed(r, edge, EDGE, inner), lambda v: put(odd(r, v) if r.random() < 0.05 else v, r))


def other_map(r, rows):
    """The same hidden planes with another number in front, near the largest or the least that is allowed."""
    found, i = [], 1
    for _ in range(18):  # 12 of the map, and for each plane the least value and how many there are
        v = s = 0
        while rows[i] >= 128:
            v, s, i = v | (rows[i] & 127) << s, s + 7, i + 1
        v, i = v | rows[i] << s, i + 1
        found.append(v)
    k = r.randrange(18)
    if k < 12:
        found[k] = (1 << 32) + r.choice([-2, -1, 0, 0, 1, 2])
    elif k % 2:
        found[k] = r.choice([0, 1, 4095, 4096, 4096, 4097])
    else:
        found[k] = (1 << 21) + r.choice([-2, -1, 0, 0, 1, 2])
    reached["other maps"] = reached.get("other maps", 0) + 1
    return rows[:1] + b"".join(map(put, found)) + rows[i:]


def pictures(r, data, depth, inner):
    """A picture of the data, whatever it is."""
    n, wide, count = len(data), r.choice([1, 1, 2]), r.choice([1, 2, 3, 3, 3, 4])
    planes = has_planes(data)
    if planes:
        at = data.index(HIDDEN) + len(HIDDEN)
        wide, count, head, width = 1, 3, at + 2, int.from_bytes(data[at : at + 2], "little")
    else:
        head = min(r.choice([0, 0, 1, 50]), n)
        width = r.choice([1, 2, 7, 16, 33, 64, 200, max((n - head) // (wide * count), 1), 5000]) if r.random() < 0.95 else r.choice([32768, 32769])
    parts, row = r.choice([1, 1, 2, 5, 64]), width * count * wide
    end = head + (n - head) // row * row
    edge = data[:head] + data[end:]
    rows = coded(r, 3, width - 1 | count - 1 << 20 | wide - 1 << 22 | parts - 1 << 23, data[head:end])
    if planes and rows[:1] == b"\1":
        reached["pictures with hidden planes"] = reached.get("pictures with hidden planes", 0) + 1
        if r.random() < 0.3:
            rows = other_map(r, rows)
    return b"".join(put(odd(r, v), r) for v in (width, count, wide, parts, head)) + packed(r, edge, EDGE, inner) + rows


def packed(r, data, depth=0, inner=False):
    """One of the ways to pack the data, by a path that is allowed here, or now and then one that isn't."""
    ways = [(0, stored)]
    if depth >= EDGE and r.random() < 0.97:
        ways = [(0, stored), (4, sorts)]
    elif r.random() < min(0.7, len(data) / 5000 + 0.002):  # its tables take 2 MB, and there may be a thousand pieces
        ways += [(1, repeats), (4, sorts), (4, sorts)] + [(5, lines)] * 3 + [(6, columns)] * int(os.environ.get("RECORDS") or 2) + [(17, tokens)] * (int(os.environ.get("TOKENS") or 2) if data else 0) + [(12, few)] * (3 if len(set(data)) <= 4 else 1) + [(14, bits)] * 2 + [(30, questions)] * int(os.environ.get("ASKED") or 2) + [(2, numbers)] * 3 + [(3, pictures)] * (30 if has_planes(data) else 3)
    if (depth == 0 and not inner and data) or r.random() < 0.01:
        ways += [(26, cut)] * 3
    if depth < 2 or r.random() < 0.01:
        ways += [(16, turn)] * (8 if depth == 0 and ARCHIVE in data else 1)
        if r.random() < min(0.7, len(data) / 5000 + 0.002):
            ways += [(13, breaks)] * 2
        if r.random() < min(0.7, len(data) / 5000 + 0.002):
            ways += [(15, units)] * 2
    if (depth < 3 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(18, ranks)] * int(os.environ.get("RANKED") or 2)
    if (depth < 4 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(8, places), (19, jumps), (9, amounts)] + [(20, links)] * (3 if len(data) >= 40 else 0)
    if (depth < 3 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(11, words)] * 2
    if (depth == 0 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(25, begun)] * int(os.environ.get("BEGUN") or 2)
    if (depth < 2 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(33, counters)] * (30 if data in counting else 3) + [(21, decimals)] * 3 + [(22, spells)] * (int(os.environ.get("SPELT") or 1) * (6 if SPELT in data else 1))
    if (depth < 2 or r.random() < 0.01) and r.random() < min(0.7, len(data) / 5000 + 0.002):
        ways += [(31, vectors), (32, corners)] * int(os.environ.get("SHAPES") or 1)
    if (depth < 4 or r.random() < 0.01) and (data in records or r.random() < 0.002):
        ways += [(10, chains)] * 60
    if (depth < 2 or r.random() < 0.01) and (data in waved or r.random() < 0.002):
        ways += [(24, cosines)] * 60
    if (depth < 2 or r.random() < 0.01) and (data in dotted or r.random() < 0.002):
        ways += [(29, points)] * 60
    if (depth < 2 or r.random() < 0.01) and (data in filmed or data in recolored or r.random() < 0.002):
        ways += [(27, films)] * (60 if data in filmed or data in recolored else 1)
    if (depth < 2 or r.random() < 0.01) and (ARCHIVE in data or r.random() < 0.002):
        ways += [(7, opened)] * int(os.environ.get("OPENED") or 30)
    path, way = r.choice(ways if data else [w for w in ways if w[1] is not cut])
    name = way.__name__ + (" within a stream" if depth == 1 and way in (decimals, spells, counters) else "")
    reached[name] = reached.get(name, 0) + 1
    if way is opened:
        return opened(r, data, depth, inner)
    return put(path if r.random() < 0.997 else r.choice([26, 27, 29, 0, 1, 200, r.randrange(1 << 64)]), r) + way(r, data, depth, inner)


def share(name, r, usual):
    """True in so many cases of 100 as the environment says, or usually."""
    return 100 * r.random() < float(os.environ.get(name) or usual)


def forged(r):
    waved.clear()
    dotted.clear()
    filmed.clear()
    recolored.clear()
    tight.clear()
    if share("CHAINED", r, 5):
        data = chained(r)
        records.add(data)
    elif share("WAVED", r, 5):
        data = waves(r, 24 if r.random() < 0.7 else 29)
        if r.random() < 0.3:  # the pictures are there once the bytes of words were turned round
            w, d = r.choice([2, 3, 4, 8]), data
            data = b"".join(d[i : i + w][::-1] for i in range(0, len(d) - w + 1, w)) + d[len(d) // w * w :]
    elif share("FILMED", r, 5):
        data = movie(r)
    elif share("COUNTED", r, 5):
        data = asked(1033, r.randrange(1 << 32), bytes(r.randrange(1, r.choice([30, 3000, 40000]))))
        counting.add(data)
    else:
        data = spelt(r) if share("SPELLED", r, 4) else archive(r) if share("ARCHIVES", r, 5) else hidden(r) if share("HIDDEN", r, 3) else noise(r, r.choice([0, 1, 2, 3, 30, 31, 32, 33, 100, 1000, 5000, r.randrange(20000)]))
    n = len(data)
    if share("LINES", r, 5):  # text with a table of any numbers
        got = asked(5, r.randrange(1 << 32), b"")
        n = struct.unpack("<I", got[:4])[0]
        reached["lines of any kind"] = reached.get("lines of any kind", 0) + 1
        block = put(odd(r, n), r) + r.randbytes(4) + put(5, r) + got[4:]
    elif share("SPELLED", r, 4):  # runs of any style
        got = asked(22, r.randrange(1 << 32), b"")
        n = struct.unpack_from("<I", got)[0]
        reached["runs of any style"] = reached.get("runs of any style", 0) + 1
        _, head, parts = apart(got[4:])
        block = put(odd(r, n), r) + r.randbytes(4) + put(22, r) + with_parts(r, head, parts, 0, False)
    elif share("CHAINED", r, 5):  # any table of columns
        got = asked(10, r.randrange(1 << 32), b"")
        n = struct.unpack_from("<I", got)[0]
        reached["columns of any kind"] = reached.get("columns of any kind", 0) + 1
        block = put(odd(r, n), r) + r.randbytes(4) + put(10, r) + chain_parts(r, got[4:], False)
    elif share("SHAPED", r, 5) and data:  # vectors or triangles for sure
        path, way = r.choice([(31, vectors), (32, corners)])
        block = put(odd(r, n), r) + r.randbytes(4) + put(path, r) + way(r, data, 0, False)
    else:
        block = put(odd(r, n), r) + r.randbytes(4) + packed(r, data)
    if r.random() < 0.3:
        block = hurt(r, bytearray(block))
    most = (1 << 63) - 1
    if r.random() < 0.4:  # behind the 40 MiB and 2 n that every block takes, there have to be 6 n, and what the paths take that hold others is near these
        room = r.choice([0, 1, n, 6 * n - 1, 6 * n, 6 * n + 1, 7 * n - 1, 7 * n, 7 * n + 1, 8 * n, 9 * n, 6 * n + r.randrange(4 * n + 100), 6 * n + r.randrange(4 * n + 100), 6 * n + 8 * r.randrange(n + 1),
                         73727, 73728, 73728 + r.randrange(4 * n + 100), 6 * n + r.randrange(400000)])
        if data in recolored and r.random() < 0.7:
            room = recolored[data][0] + r.choice([-1, 0, 1, r.randrange(2 * n + 1), 6 * n, 1 << 22])
        if data in filmed and r.random() < 0.7:  # what the frames take is far more, and what lies between them comes on top
            room = filmed[data][0] + r.choice([-1, 0, 1, len(filmed[data][3]), r.randrange(2 * n + 1), 6 * n, 1 << 22])
        if tight and r.random() < 0.7:  # just what the outermost vectors or triangles take, if their parts are stored as they are
            room = max(tight[0], 6 * n) + r.choice([-1, 0, 1])
        most = (40 << 20) + 2 * n + max(room, 0)
    return struct.pack("<Q", most) + block


def noise(r, n):
    kind = r.randrange(5)
    if kind == 0:
        return r.randbytes(n)
    if kind == 1:
        return bytes(r.choices(b"ACGT"[: r.randrange(1, 5)], k=n))
    if kind == 2:
        return bytes((i * 7 >> 3) & 255 for i in range(n))
    if kind == 3:  # lines of numbers
        places, columns, out = r.choice([0, 0, 1, 2, 5]), r.randrange(1, 9), b""
        now = [r.randrange(-(10 ** r.randrange(1, 9)), 10 ** r.randrange(1, 9)) for _ in range(columns)]
        while len(out) < n:
            now = [v + r.randrange(-9, 10) for v in now]
            out += r.choice([" ", ", ", "\t"]).join(f"{v / 10**places:0{r.choice([1, 1, 1, 4])}.{places}f}" for v in now[: r.choice([columns, columns, r.randrange(columns + 1)])]).encode() + b"\n"
        return out[:n]
    row, line, out = r.choice([20, 33, 100, r.randrange(8, 300)]), 0, b""
    while len(out) < n:  # a picture of black and white, each row much like the one above it
        for _ in range(r.randrange(3)):
            a, b = sorted(r.randrange(8 * row + 1) for _ in range(2))
            line ^= (1 << b) - (1 << a)
        out += line.to_bytes(row, "big")
    return out[:n]


HIDDEN = b"a picture with hidden planes"


def has_planes(data):
    """Is this what `hidden` made? Where places took the place of distances, the width may be another one."""
    at = data.find(HIDDEN) + len(HIDDEN)
    return HIDDEN in data and 129 <= int.from_bytes(data[at : at + 2], "little") <= 200


def hidden(r):
    """Red, green and blue as they come from brightness and two colors, which may have been stored at half the width and height. C sees that from 16384 pixels on."""
    width, rows = r.choice([129, 160, 200]), r.randrange(130, 150)
    half, sharp, tint = r.random() < 0.6, r.choice([0.7, 1, 2]), r.choice([0.15, 0.25, 0.4])
    kr, kb = r.choice([(0.299, 0.114), (0.2126, 0.0722)])

    def plane(step, spread):
        above, all_of_it = [r.gauss(0, spread) for _ in range(width)], []
        for _ in range(rows):
            left, line = above[0], []
            for x in range(width):
                left = (left + above[x]) / 2 + r.gauss(0, step)
                line.append(min(max(left, -110), 110))
            all_of_it.append(line)
            above = line
        return [[round(v) for v in line] for line in all_of_it]

    py, px, one, four = r.randrange(2), r.randrange(2), r.randrange(3), r.randrange(4)

    def between(p, i, x):
        """A color's value where only every other row and column was stored: at the others, a mean of the nearest ones."""
        i0, x0 = max(i - (i ^ py & 1) % 2, 0), max(x - (x ^ px & 1) % 2, 0)
        i1, x1 = min(i + (i ^ py & 1) % 2, rows - 1), min(x + (x ^ px & 1) % 2, width - 1)
        if one == 2:
            return p[i0][x0]
        if i0 == i1 or x0 == x1:
            return p[i0][x0] + p[i1][x1] + one >> 1
        return p[i0][x0] + p[i0][x1] + p[i1][x0] + p[i1][x1] + four >> 2

    y, b, d = plane(sharp, 30), plane(tint, 20), plane(tint, 20)
    out = bytearray(HIDDEN + width.to_bytes(2, "little"))
    for i in range(rows):
        for x in range(width):
            light, u, v = y[i][x] + 128, *((between(b, i, x), between(d, i, x)) if half else (b[i][x], d[i][x]))
            red, blue = light + 2 * (1 - kr) * v, light + 2 * (1 - kb) * u
            green = light - (2 * kr * (1 - kr) * v + 2 * kb * (1 - kb) * u) / (1 - kr - kb)
            out += bytes(min(max(round(c), 0), 255) for c in (red, green, blue))
    return bytes(out)


def hurt(r, out):
    at, way = r.randrange(len(out)), r.randrange(5)
    if r.random() < 0.5:  # near the front, where the numbers are
        at = r.randrange(min(len(out), 24))
    if way == 0:
        out[at] ^= 1 << r.randrange(8)
    if way == 1:
        del out[at:]
    if way == 2:
        out += r.randbytes(r.randrange(1, 12))
    if way == 3:
        del out[at : at + r.choice([1, 2, 8, 50])]
    if way == 4:
        out[at:at] = r.randbytes(r.choice([1, 2, 8, 50]))
    return bytes(out)


def changed(text):
    """fast.c, but `unpack` refuses the paths that aren't ported, and gives the right checksum."""
    head = "static void decompress_body(Rd *r, uint8_t *out, int64_t n, int depth) {\n    const int64_t held = g_held;\n    must(++g_deep <= DEEPEST && n <= LONGEST);\n    const int64_t path = (int64_t)get_u64(r);\n"
    text = once(text, head, head + f"    must({' || '.join(f'path == PATH_{p}' for p in PORTED)});\n")
    text = once(text, "    if (check_sum(out, n) != sum) { free(out); return -2; }\n", "    if (check_sum(out, n) != sum) { g_sum = check_sum(out, n); free(out); return -2; }\n")
    text = chain_changed(text, (FAST / "chain.h").read_text())
    text = once(text, "static int unpack(", "static uint32_t g_sum;\nstatic int unpack(")
    text = once(text, "static int open_encode(", "static int g_parts_stored;         // the parts are left as they are\nstatic int open_encode(")
    jobs = "sd_pack(job, jobs);"
    text = once(text, jobs, f"if (g_parts_stored) for (int k = 0; k < jobs; k++) put(&job[k].out, job[k].in, job[k].n); else {jobs}")
    inner = "compress_inner(part[k].p, part[k].n, part[0].n + part[1].n + part[2].n, &coded, NULL, 0);"
    text = once(text, inner, f"if (g_parts_stored) put(&coded, part[k].p, part[k].n); else {inner}")
    text = once(text, "if (ok && (small ||", "if (ok && !g_parts_stored && (small ||")
    return films_made(unsort_checked(text))


def run(command, cases, folder):
    (folder / "cases").write_bytes(b"".join(struct.pack("<I", len(c) - 8) + c for c in cases))
    options = {"ASAN_OPTIONS": "detect_leaks=0:allocator_may_return_null=1"}  # what a decoder holds is lost where the data is damaged
    p = subprocess.run([command, folder / "cases", folder / "out"], capture_output=True, text=True, env={**os.environ, **options})
    assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.returncode, p.stderr[-3000:])
    out, i, got = (folder / "out").read_bytes(), 0, []
    while i < len(out):
        code, n = struct.unpack_from("<iI", out, i)
        got.append((code, out[i + 8 : i + 8 + n]))
        i += 8 + n
    assert len(got) == len(cases)
    return got


def number_end(d):
    i = 0
    while i < min(len(d), 9) and d[i] >= 128:
        i += 1
    return i + 1


def both(c, cases, folder, tally):
    """Compares the two on these blocks, and returns those that lack only the right checksum, with it."""
    again = []
    for case, (code, data), (code2, data2) in zip(cases, run(c, cases, folder), run(RATTLE, cases, folder)):
        same = code == code2 and (code == -2 or data == data2)
        if not (same or (code == -5 and code2 == -1)):  # C asks for all of the memory at once, and is told that there isn't as much
            (folder.parent / "different").write_bytes(case)
            raise SystemExit(f"C says {code}, {len(data)} bytes, and Rattle {code2}, {len(data2)} bytes: {case[:8].hex()} {case[8:60].hex(' ')}, {len(case)} bytes, in {folder.parent}/different")
        tally[code] = tally.get(code, 0) + 1
        if code == 0:
            at = 12 + number_end(case[8:])
            path = case[at] if at < len(case) else -1  # -1: an empty block needs none
            tally["paths"] = tally.get("paths", {})
            tally["paths"][path] = tally["paths"].get(path, 0) + 1
        if code == -2:
            i = 8 + number_end(case[8:])
            again.append(case[:i] + data + case[i + 4 :])
    return again


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/inside_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(delete=False) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        c = Path(os.environ.get("C") or Path(tmp) / "inside")
        if not c.exists():
            build(Path(__file__).parent / "inside.c", c, changed)
        global coders
        coders = subprocess.Popen([c, "code"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        one, two = {}, {}
        for seed in range(first, last + 1):
            r = random.Random(seed)
            again = both(c, [forged(r) for _ in range(count)], folder, one)
            assert not both(c, again, folder, two)
        coders.stdin.close()
        assert coders.wait() == 0
    shutil.rmtree(tmp)
    print(f"C and Rattle agree on {sum(v for v in one.values() if isinstance(v, int))} blocks: {one.get(-1, 0) + one.get(-5, 0)} refused, and {one.get(-2, 0)} that needed only the right checksum; with it they give the same {two.get(0, 0)}")
    print("Restored, by the outermost path: " + ", ".join(f"{k} {v}" for k, v in sorted(two.get("paths", {}).items())))
    print("Parts: " + ", ".join(f"{k} {reached[k]}" for k in sorted(reached)))


main()
