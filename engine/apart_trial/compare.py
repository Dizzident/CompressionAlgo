"""compare.py FROM TO COUNT [FILE...]: for each seed from FROM to TO, takes COUNT made-up files apart as paths 20, 21 and 22 do, with the port and with links.h, decimals.h and spelled.h of
prototype/fast. Both have to find the same and to make the same of it, and the port has to restore it. Then it does that with the files, if any. Stops at the first difference.

In one thing C may differ: spelled.h may write notes of path 22 that are up to 8 bytes longer for each list that it tried and didn't take. How often that happened is printed. TMPDIR says
where the files go; see engine/pieces/pieces.py for FAST, C, CFLAGS and RATTLE."""

import base64
import collections
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import ROOT, once, programs  # noqa: E402


def kept(text):
    """fast.c, but with g_as_is what is within a path is stored. Of the data as it was, which path 22 may pack too, this makes something longer, and counts it."""
    text = once(text, "static void compress_layer(", "static int g_as_is;\nstatic void compress_layer(")
    head = "static void compress_body(const uint8_t *in, int64_t n, Buf *out, Plan *chosen, int depth) {\n"
    return once(text, head, head + "    if (g_as_is) { put_u64(out, PATH_STORE); put(out, in, n); if (g_spelled >= SP_DEEP) { g_as_is++; put(out, in, n); put(out, in, n); } return; }\n")


# Records with fields that follow from others: path 20


def chain(rnd):
    """Records that say how long they are, with fields that point back, on, or to where the last one ended, and maybe a table of them elsewhere."""
    big, count, out, rows = rnd.random() < 0.3, rnd.choice([20, 40, 200, 1500]), bytearray(), []
    put = lambda *v: struct.pack((">" if big else "<") + f"{len(v)}I", *(x % 2**32 for x in v))
    base, end, way, lengths = rnd.randrange(1 << 20), 1 << 21, rnd.randrange(4), [4 * rnd.randint(3, 12) for _ in range(rnd.randint(1, 20))]
    for _ in range(count):
        size, long = 16 * rnd.randint(1, 60), rnd.choice(lengths)
        if way:
            end += rnd.choice([0, 0, 0, 16, 5])
        at = len(out) + 8
        first, second = [(at - base, size), (end - at, size), (end, size), (rnd.randrange(1 << 24), 7)][way]
        rows.append((end, len(out)))
        out += put(long, at + rnd.choice([0, 0, 0, 4]), first, second) + rnd.choice([rnd.randbytes, bytes])(long - 12)
        end += size
    if rnd.random() < 0.6:
        rnd.shuffle(rows) if rnd.random() < 0.3 else rows.sort()
        out += b"".join(put(a, b) for a, b in rows)
    return bytes(out)


def rows(rnd):
    """Rows of a fixed size, as a list of parts has them: names, places, sizes."""
    fields, count, big = rnd.randint(3, 6), rnd.choice([30, 100, 700, 3000]), rnd.random() < 0.3
    kinds = [rnd.choice(["place", "size", "same", "count", "noise", "end", "few"]) for _ in range(fields)]
    place, size, out, up = rnd.randrange(1 << 16), 0, bytearray(), 1 << rnd.choice([0, 0, 2, 4, 12])
    for i in range(count):
        place = -(-(place + size) // up) * up
        size = rnd.choice([rnd.randrange(1, 5000), 24, 4 * rnd.randrange(1, 90)])
        value = {"place": place, "size": size, "same": 77, "count": i * 3, "noise": rnd.getrandbits(32), "end": place + size, "few": rnd.choice([1, 2, 6])}
        out += struct.pack((">" if big else "<") + f"{fields}I", *(value[k] % 2**32 for k in kinds))
    return bytes(out)


def binary(rnd):
    out = bytearray(rnd.randbytes(rnd.choice([0, 4, 100, 3001])))
    for _ in range(rnd.choice([1, 1, 2, 6])):
        out += rnd.choice([chain, chain, rows])(rnd) + rnd.choice([rnd.randbytes, bytes])(rnd.choice([0, 2, 40, 900]))
    if rnd.random() < 0.2:
        for _ in range(rnd.randint(1, 5)):
            out[rnd.randrange(len(out))] ^= 1 << rnd.randrange(8)
    return bytes(out)


# Numbers with more digits than say something: path 21


def single(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def numbers(rnd):
    how, sep = rnd.choice(["single", "single", "sum", "places", "digits", "short", "mixed", "steps"]), rnd.choice([",", "\n", ", ", ";", " ", "\t", "~^`|", "](\n"])
    digits, top, long, places, wide = rnd.randint(1, 9), 10 ** rnd.randint(0, 9), rnd.randint(8, 17), rnd.randint(1, 22), rnd.random() < 0.5
    odd, out = rnd.choice([0, 0, 0.1, 0.6]), []
    for _ in range(rnd.choice([20, 100, 3000, 20000])):
        x = round(rnd.random() * top, digits) if rnd.random() > 0.02 else rnd.choice([0.0, 1.0, 0.5, 1e-7, 123456789012345678.5, 1e18])
        y = x if wide else single(x)
        if how == "steps" and x > 0:
            x = struct.unpack("<d", struct.pack("<q", struct.unpack("<q", struct.pack("<d", x))[0] + rnd.randint(-6, 6)))[0]
        s = {"single": repr(single(x)), "sum": repr(x + 0.1 + 0.2), "places": f"{y:.{places}f}", "digits": f"{y:.{long}g}", "short": repr(x), "steps": repr(x)}.get(how)
        s = s or rnd.choice([repr(single(x)), repr(x), f"{x:.6f}", str(int(x)), "a1.5", "1.2.3", "00.5", ".5", "5.", "x"])
        out.append("-" * (rnd.random() < 0.1) + (repr(rnd.random()) if rnd.random() < odd else s))
    return (rnd.choice(["", "head\n", "x" * 700]) + sep.join(out)).encode()


# Text that spells out bytes, or has 16 bits a character: path 22

WORDS = """the of and to in is that for it was with as his on be at by this had not are but from or have an they which one you were all her she there would their we him been has when who will no more
if out so up said what its about than into them can only other time new some could these two may first then do any like my now over such our man me even most made after also did many off before must
Error Value index store Table request name=value id="x" {return;} function()""".split()


def words(rnd, n):
    s = ""
    while len(s) < n:
        s += rnd.choice(WORDS) + rnd.choice([" ", " ", " ", ", ", ".\n"])
    return s[:n].encode()


def content(rnd, n):
    return rnd.choice([rnd.randbytes, lambda n: words(rnd, n), lambda n: bytes(rnd.choice(b"ACGT\0\1\2\xff") for _ in range(n)), lambda n: bytes(i * 7 // 5 & 255 for i in range(n))])(n)


def sixty_four(rnd, n):
    s, w = base64.b64encode(content(rnd, n)), rnd.choice([0, 0, 64, 76, 60, 20, 7])
    s = rnd.choice([b"\n", b"\r\n", b"\\n", b'"\n"', b"\\\n    ", b" "]).join(s[i : i + w] for i in range(0, len(s), w)) if w else s
    return s + rnd.choice([b"", b"", b"==", b"Q", b"Zz"])


def digits(rnd, n):
    s, w = content(rnd, n).hex(), rnd.choice([0, 64, 32, 61])
    s = s.upper() if rnd.random() < 0.4 else s
    return ("\n".join(s[i : i + w] for i in range(0, len(s), w)) if w else s).encode()


def listed(rnd, n):
    form, sep = rnd.choice([("0x%02x", ", "), ("0x%02X", ","), ("%02x", " "), ("\\x%02x", ""), ("%02x", ":"), ("0x%02x", ",\t"), ("&#x%02x", ";")])
    s, w = [form % b for b in content(rnd, n)], rnd.choice([0, 8, 12, 16])
    return ((sep + rnd.choice(["\n", "\n  ", "\r\n\t"])).join(sep.join(s[i : i + w]) for i in range(0, n, w)) if w else sep.join(s)).encode()


def wide(rnd, n):
    s = words(rnd, n).decode()
    if rnd.random() < 0.3:
        s = "".join(chr(rnd.randrange(0x390, 0x3D0)) if c in "aeiou" else c for c in s)
    if rnd.random() < 0.5:
        s = s.replace("\n", "\0")
    if rnd.random() < 0.2:
        s = "".join(c if rnd.random() < 0.97 else chr(rnd.randrange(0x4E00, 0x9000)) for c in s)
    return rnd.choice([b"", b"\0", b"\3\0\1\0"]) + s.encode(rnd.choice(["utf-16-le", "utf-16-le", "utf-16-be"]))


def named(rnd, n):
    return b"".join(w.capitalize() for w in words(rnd, n).split())


def text(rnd):
    kinds = [sixty_four, digits, listed, wide]
    kind, out = rnd.choice([*kinds, None]), []
    for _ in range(rnd.choice([1, 2, 5, 40])):
        out.append(words(rnd, rnd.choice([0, 3, 30, 300, 3000])))
        k = kind if kind and rnd.random() < 0.85 else rnd.choice([*kinds, words, named, content])
        out.append(k(rnd, rnd.choice([10, 60, 100, 130, 400, 800, 3000, 20000]) + rnd.randrange(9)))
        if rnd.random() < 0.1:
            out[-1] = out[-1][:-1]
    return b"".join(out)


def answers(program, names):
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:max_malloc_fill_size=100000000:malloc_fill_byte=255", OMP_NUM_THREADS="1")
    r = subprocess.run([str(program), *names], capture_output=True, text=True, env=env, timeout=1800)
    if r.returncode:
        sys.exit(f"{program}: exit {r.returncode}\n{r.stderr[-3000:]}")
    return [a.splitlines() for a in r.stdout.split("done\n")[:-1]]


def main(first, last, count, *files):
    c, rattle = programs("apart", kept)
    found, longer = collections.Counter(), 0

    def compare(names, where):
        nonlocal longer
        a, b = answers(c, names), answers(rattle, names)
        assert len(a) == len(b) == len(names)
        for name, x, y in zip(names, a, b):
            for u, v in zip(x, y):
                p, q = u.split(), v.split()
                if p[0] == q[0] == "22" and p[3] != q[3] and 0 < int(p[3].split(":")[0]) - int(q[3].split(":")[0]) <= 8 * int(p[1]):
                    longer, p[3] = longer + 1, q[3]
                if p != q:
                    break
                found[p[0]] += 1
            else:
                if len(x) == len(y):
                    continue
            if "KEEP" in os.environ:
                Path(os.environ["KEEP"]).write_bytes(Path(name).read_bytes())
            sys.exit(f"{where}, {name}: C and here\n" + "\n".join(x) + "\n--\n" + "\n".join(y))

    with tempfile.TemporaryDirectory() as folder:
        for seed in range(first, last + 1):
            rnd, names = random.Random(seed), []
            for i in range(count):
                make = [binary, numbers, text][i % 3]
                names.append(f"{folder}/{i}.{make.__name__}")
                Path(names[-1]).write_bytes(make(rnd))
            compare(names, f"seed {seed}")
    for i in range(0, len(files), 50):
        compare(files[i : i + 50], "files")
    all_of_them = (last - first + 1) * count + len(files)
    print(f"{all_of_them} files: C and the port take the same apart, and all came back: {', '.join(f'{n} by path {p}' for p, n in sorted(found.items()))}; C's notes were longer {longer} times")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]), *sys.argv[4:])
