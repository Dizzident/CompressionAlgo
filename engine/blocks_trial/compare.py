"""compare.py FROM TO COUNT: tests engine/blocks with made-up archives, COUNT for each seed from FROM to TO. Stops at the first difference.

First the tables: whole, damaged, cut and swapped archives, as one file or in parts, go through `unpack_file` of prototype/fast/blocks.h and through
engine/blocks. Both have to find the same blocks, or refuse the archive for the same reason. C stops after its checks of the table, and prints it.
Then the data: archives of blocks that hold their data as it is or in pieces, some with stretches that are copied from earlier in the file, damaged in eight ways, are restored by both. The undamaged files have to come
back, and of the others nothing but the file as it was, or the same reason from both.

Set TMPDIR if /tmp is small, and C to a program that an earlier run left there, to save the minutes that building it takes.
RATTLE may name a driver that is there already, and FAST the folder of another version of the C code."""

import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")
RATTLE = Path(os.environ.get("RATTLE") or ROOT / "bazel-bin/engine/blocks_trial/blocks_trial")
K, M = 0x9E3779B97F4A7C15, (1 << 64) - 1
DAMAGE = ["undamaged", "a bit flipped", "cut", "longer", "bytes taken out", "bytes put in", "parts swapped", "a part missing", "a part cut"]


def check_sum(p):
    h = [len(p), 1, 2, 3]

    def step(a, w):
        a = (a ^ w) * K & M
        return a ^ a >> 32

    whole = len(p) // 32 * 32
    for i in range(0, whole, 8):
        h[i // 8 % 4] = step(h[i // 8 % 4], int.from_bytes(p[i : i + 8], "little"))
    for b in p[whole:]:
        h[0] = step(h[0], b)
    for k in range(1, 4):
        h[0] = step(h[0], h[k])
    return (h[0] & 0xFFFFFFFF).to_bytes(4, "little")


def put(v, r=None):
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    out.append(v)
    if r and r.random() < 0.02:  # longer than it has to be
        out[-1] |= 128
        out += bytes([128] * r.randrange(3)) + b"\0"
    return bytes(out)


def get(d, i):
    v = s = 0
    while i < len(d) and s < 64:
        v |= (d[i] & 127) << s
        i, s = i + 1, s + 7
        if d[i - 1] < 128:
            break
    return v, i


class Coder:
    """Writes what coder64 reads: 64-bit bounds, chances of 12 bits."""

    def __init__(self):
        self.a, self.b, self.out, self.chances = 0, M, bytearray(), [[2048] * 64 for _ in range(3)]

    def bit(self, p, want):
        middle = self.a + ((self.b - self.a) >> 12) * p
        if want:
            self.b = middle
        else:
            self.a = middle + 1
        while self.a >> 32 == self.b >> 32:
            self.out += (self.b >> 32).to_bytes(4, "big")
            self.a, self.b = self.a << 32 & M, (self.b << 32 & M) + 0xFFFFFFFF

    def number(self, k, v):
        """Its length in bits along a tree of counters, then the bits below the first."""
        p, node, size = self.chances[k], 1, v.bit_length()
        for i in range(5, -1, -1):
            b, c = size >> i & 1, p[node]
            self.bit(min(max(c, 32), 4064), b)
            p[node] = c + (4096 - c) // 16 if b else c - c // 16
            node = node * 2 + b
        for i in range(size - 2, -1, -1):
            self.bit(2048, v >> i & 1)

    def close(self):
        for k in range(1, 9):  # as few bytes as say it
            v = -(-self.a >> 64 - 8 * k) << 64 - 8 * k
            if v <= self.b:
                return bytes(self.out) + (v >> 64 - 8 * k).to_bytes(k, "big")


def listed(copies, total):
    """The list of a block's copies: how many, the checksum of what is copied, and for each the bytes in front, its length less one, and how much farther before its source is than the last."""
    c, was = Coder(), 0
    for gap, n, apart in copies:
        for k, v in enumerate((gap, n - 1, 2 * (apart - was) if apart >= was else 2 * (was - apart) - 1)):
            c.number(k, v)
        was = apart
    return put(len(copies)) + total.to_bytes(4, "little") + c.close()


def folded(total, more):
    return ((total << 7 & 0xFFFFFFFF) + (total >> 25)) * 0x9E3779B1 & 0xFFFFFFFF ^ more


def cuts(r, n, count):
    """Where the blocks of n bytes begin and end: equally far apart, or anywhere."""
    if r.random() < 0.3 or not count <= n < 1 << 62:
        return [n * k // count for k in range(count + 1)]
    return [0, *sorted(r.sample(range(1, n), count - 1)), n]


def least(n):
    """The least MiB that a block of n bytes may claim."""
    return ((40 << 20) + 2 * n + (0 if n > 1 << 26 else 6 * n) >> 20) + 1


def forged(r):
    """An archive whose blocks hold noise, with numbers that are often at the edge of what is allowed."""
    count = r.choice([1, 2, 2, 3, 3, 4, 5, 8, 9, 16, 17, r.randrange(2, 200)])
    longest = r.choice([1, 3, 100, 20000, 1 << 20, 1 << 25, 1 << 26, (1 << 26) + 1, 1 << 28, 1 << 29, (1 << 29) + 1, 1 << 30])
    n = max(1, r.randrange(count * longest // 2, count * longest + 1)) if r.random() < 0.9 else count * longest
    if r.random() < 0.02:
        n = r.choice([count - 1, count, 0, 1 << 63, M, 1 << 62])
    blocks, sums = [], []
    ends = cuts(r, n, count)
    for k in range(count):
        want = ends[k + 1] - ends[k]
        if r.random() < 0.002:
            want += r.choice([-1, 1])
        if r.random() < 0.002:
            want = r.choice([0, 1 << 26, 1 << 29, (1 << 29) + 1, 1 << 63, M])
        # Some have a list of copies, and then hold less than they stand for, perhaps nothing.
        copies = r.randbytes(r.choice([1, 2, 6, 30, 200])) if r.random() < 0.3 else b""
        span, own = want, r.randbytes(4)
        if copies:
            want = r.choice([0, 0, 1, want, want, r.randrange(max(want, 0) + 1)])
            if r.random() < 0.004:
                want = span + 1
            if r.random() < 0.004:
                span = r.choice([0, span + 1, span + (1 << 32), 1 << 63, M])
        inside = put(max(want, 0), r) + own + r.randbytes(r.choice([0, 0, 1, 2, 5, 20, 40, r.randrange(300)]))
        if want < 5000 and r.random() < 0.0005:  # packed to 1 MiB more than it holds, or almost, or over that
            inside += r.randbytes(want + (1 << 20) + r.randrange(-1, 2) - len(inside))
        size = len(inside)
        if r.random() < 0.003:
            size = r.choice([0, 4, 5, size + 1, 1 << 63, M, 1 << 40, (1 << 63) - 1])
        few = min(least(max(want, 0)), 1 << 20)
        mib = r.choice([few, few, few + 1 if few < 1 << 20 else few, 1 << 20, r.randrange(few, (1 << 20) + 1)])
        if r.random() < 0.003:
            mib = r.choice([few - 1, few - 1, 0, 1, 32, (1 << 20) + 1, r.randrange(1 << 21), 1 << 32, 1 << 63, M])
        long = len(copies)
        if r.random() < 0.003:
            long = r.choice([0, 1, long + 1, 1 << 25, (1 << 25) + 1, 1 << 40, 1 << 63, M])
        mark = check_sum(copies) if r.random() < 0.9 else r.randbytes(4)
        front = put(size, r) + put(mib, r) + put(long, r) + (put(max(span, 0), r) + mark if long else b"")
        blocks.append(front + copies + inside)
        sums.append(own + (mib & 0xFFFFFFFF).to_bytes(4, "little") + ((max(span, 0) & 0xFFFFFFFF).to_bytes(4, "little") + mark if long else bytes(8)))
    end = check_sum(b"".join(sums if r.random() < 0.98 else sums[:-1]))
    way = r.randrange(12)
    if way == 0 and count > 2:
        a, b = r.sample(range(count), 2)
        blocks[a], blocks[b] = blocks[b], blocks[a]
    if way == 1:
        k = r.randrange(count)
        blocks[k:k] = [blocks[k]]
    if way == 2 and count > 1:
        del blocks[r.randrange(count)]
    out = bytearray(b"FSTB" + put(n, r) + b"".join(blocks) + (put(0, r) if r.random() < 0.99 else b"") + end)
    if way == 3:
        out[r.randrange(min(len(out), 40))] = r.choice([0, 1, 127, 128, 255, r.randrange(256)])
    if way == 4 and r.random() < 0.3:
        out = bytearray(b"FSTB" + r.randbytes(r.randrange(60)))
    return hurt(r, out, way - 4 if 5 <= way <= 9 else 0)


def hurt(r, out, way):
    at = r.randrange(len(out))
    if way == 1:
        out[at] ^= 1 << r.randrange(8)
    if way == 2:
        del out[at:]
    if way == 3:
        out += r.randbytes(r.randrange(1, 12))
    if way == 4:
        del out[at : at + r.choice([1, 2, 8, 50])]
    if way == 5:
        out[at:at] = r.randbytes(r.choice([1, 2, 8, 50]))
    return bytes(out)


def write(r, name, packed, way, split):
    """As one file or in parts, which are damaged in the ways 6 to 8. What the parts are together, or None if one is missing."""
    if not split:
        name.write_bytes(packed)
        return packed
    size = max(1, r.choice([1, 2, 7, 30, 100, 1000, 5000, 20000]), len(packed) // 1200)
    parts = [packed[a : a + size] for a in range(0, len(packed), size)] or [b""]
    k = r.randrange(len(parts))
    if way == 6:
        other = r.randrange(len(parts))
        parts[k], parts[other] = parts[other], parts[k]
    if way == 7:
        parts[k] = None
    if way == 8:
        parts[k] = parts[k][: r.randrange(max(len(parts[k]), 1))]
    for k, p in enumerate(parts, 1):
        if p is not None:
            Path(f"{name}.{k:03}").write_bytes(p)
    return None if None in parts else b"".join(parts)


def build(to):
    """`unpack_file` of the present blocks.h, stopped after its checks of the table, with checks for memory and undefined behavior."""
    src = to.parent / "src"
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir()
    for f in [*FAST.glob("*.h"), *FAST.glob("*.c")]:
        shutil.copy(f, src)
    text = (src / "blocks.h").read_text()

    def change(old, new):
        nonlocal text
        assert text.count(old) == 1, f"blocks.h has changed, so compare.py has to: {old}"
        text = text.replace(old, new)

    last = "    if (len - pos != 4 || sum != check_sum((const uint8_t *)sums, blocks * 16)) return fb_fault(-2);\n"
    change(last, last + """    if (g_tables) {
    printf("%lld bytes in %lld blocks:", (long long)n, (long long)blocks);
    for (int64_t k = 0; k < blocks; k++) printf(" %lld+%lld holds %lld at %lld+%lld sum %u mib %lld list %lld mark %u", (long long)of[k].at, (long long)(of[k].end - of[k].at), (long long)of[k].is, (long long)(of[k].place + of[k].list), (long long)of[k].size, sums[4 * k], (long long)of[k].takes, (long long)of[k].list, sums[4 * k + 3]);
    puts(""); free(of); free(sums); fb_close(&f);
    return 0;
    }
""")
    change("static int fb_fault(int fault) {\n", "static int g_tables = 1;\nstatic int fb_fault(int fault) {\n")
    change("static int fb_fault(int fault) {\n", 'static int fb_fault(int fault) {\n    printf("%d\\n", fault); return 1;\n')
    first = '    if (len < 4 || memcmp(first, "FSTB", 4)) {\n'
    change(first, first + "        fb_close(&f); return fb_fault(-1);\n")
    change('            fprintf(stderr, "%s is missing", part);\n', '            printf("missing %d\\n", in->parts + 1); return 0;\n')
    (src / "blocks.h").write_text(text)
    (src / "tables.c").write_text('#define main fast_main\n#include "fast.c"\n#undef main\n'
        'int main(int argc, char **argv) {\n    bwtcm_tables(); reccm_tables(); grid_tables(); df_init(); cs_tables(); g_threads = 2;\n'
        '    g_tables = argc < 2 || strcmp(argv[1], "-r");\n'
        '    if (g_tables) for (int k = 1; k < argc; k++) unpack_file(argv[k], "/dev/null");\n'
        '    else for (int k = 2; k + 1 < argc; k += 2) {\n'
        '        g_room.used = g_room.next = 0; g_room.busy = g_room.waiting = g_room.off = 0;      // as in a new process\n'
        '        if (!unpack_file(argv[k], argv[k + 1])) puts("ok");\n    }\n    return 0;\n}\n')
    sais = next(f / "lib/libsais" for f in (FAST, ROOT / "prototype" / "fast") if (f / "lib/libsais").exists())
    subprocess.run(["nice", "cc", "-O1", "-fsanitize=address,undefined", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{sais}/include", "-Wno-unknown-pragmas", "-w",
                    src / "tables.c", sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def lines(command, args, each):
    out = []
    for a in range(0, len(args), each):
        p = subprocess.run([*command, *args[a : a + each]], capture_output=True, text=True, env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"})
        assert p.returncode == 0 and "runtime error" not in p.stderr, (command, p.stderr[-2000:])
        out += p.stdout.splitlines()
    return out


def tables(r, count, folder, c):
    names = []
    for q in range(count):
        name, split, way = folder / str(q), r.random() < 0.5, r.choice([0, 0, 0, 6, 7, 8])
        whole = write(r, name, forged(r), way, split)
        first = Path(f"{name}.001").exists()
        if first and r.random() < 0.2:  # something else that is called like a later part
            Path(f"{name}.{len(list(folder.glob(f'{q}.*'))) + r.choice([1, 2, 3, 2000]):03}").write_bytes(b"other")
        if split and whole is None and not list(folder.glob(f"{q}.*")):
            continue
        names.append(f"{name}.001" if first and r.random() < 0.3 else str(name))
    a, b = lines([c], names, 500), lines([RATTLE], names, 500)
    assert len(a) == len(b) == len(names), (len(a), len(b), len(names))
    others = 0
    for name, x, y in zip(names, a, b):
        # C calls a length of 2^63 or more damage, and so a file that ends within a list's checksum. Here both are an end that is missing.
        if (x, y) == ("-2", "-4"):
            others += 1
        else:
            assert x == y, f"{name}: C says {x[:200]}, and Rattle {y[:200]}"
    good = sum(" bytes in " in x for x in a)
    return good, len(a) - good, others


def held(r, d):
    """The data of a block, as it is or in pieces."""
    if len(d) < 2 or r.random() < 0.5:
        return b"\0" + d
    ends = sorted(r.sample(range(1, len(d)), min(r.choice([1, 1, 2, 5]), len(d) - 1))) + [len(d)]
    pieces = [d[a:b] for a, b in zip([0, *ends], ends)]
    return put(26) + put(len(pieces)) + b"".join(put(len(p)) + put(len(p) + 1) + b"\0" + p for p in pieces)


def data(r, count, folder, c):
    tasks = []
    for q in range(count):
        blocks = r.choice([2, 2, 3, 4, 7, 16, 40])
        file = bytearray(r.randbytes(r.randrange(blocks, blocks * r.choice([2, 50, 3000, 9000]))))
        n, sums, insides, memory, lists, body = len(file), b"", [], [], [], b""
        ends = cuts(r, n, blocks)
        for k in range(blocks):
            d, copies, total, last, at = b"", [], 0, ends[k], ends[k]
            while r.random() < 0.7 and at < ends[k + 1]:
                at += r.choice([0, r.randrange(ends[k + 1] - at)])
                if at < 4096:
                    break
                apart, long = r.choice([4096, at, r.randrange(4096, at + 1)]), r.randrange(1, ends[k + 1] - at + 1)
                more = own = 0
                while more < long:
                    some = min(long - more, apart, 65536)
                    file[at + more : at + more + some] = piece = file[at + more - apart : at + more - apart + some]
                    own, more = folded(own, int.from_bytes(check_sum(piece), "little")), more + some
                total = folded(total, own)
                copies.append((at - last, long, apart))
                d += file[last:at]
                last = at = at + long
            d += file[last : ends[k + 1]]
            insides.append(put(len(d)) + check_sum(d) + held(r, d))
            memory.append(r.choice([least(len(d)), 48, 300]))
            lists.append(listed(copies, total) if copies else b"")
            front = put(len(insides[-1])) + put(memory[-1]) + put(len(lists[-1]))
            span, mark = ends[k + 1] - ends[k], check_sum(lists[-1])
            body += front + (put(span) + mark if copies else b"") + lists[-1] + insides[-1]
            sums += check_sum(d) + memory[-1].to_bytes(4, "little") + (span.to_bytes(4, "little") + mark if copies else bytes(8))
        file = bytes(file)
        packed = b"FSTB" + put(n) + body + b"\0" + check_sum(sums)
        way = r.randrange(9)
        whole = write(r, folder / str(q), hurt(r, bytearray(packed), way), way, way > 5 or r.random() < 0.5)
        if whole is None and not list(folder.glob(f"{q}.*")):  # the only part is missing
            continue
        tasks.append((q, 0 if whole == packed else way, file, whole, [n, *memory, *lists, *insides]))
    names = [str(folder / f"{q}{end}") for q, *_ in tasks for end in ("", ".out")]
    theirs = lines([c, "-r"], [n.replace(".out", ".c") for n in names], 800)
    got = lines([RATTLE, "-r"], names, 800)
    assert len(got) == len(theirs) == len(tasks), (len(got), len(theirs), len(tasks))
    tally = {}
    for line, other, (q, way, file, whole, bare) in zip(got, theirs, tasks):
        out, by_c = folder / f"{q}.out", folder / f"{q}.c"
        assert line == other or (other, line) == ("-2", "-4"), f"{folder}/{q}, {DAMAGE[way]}: C says {other}, and Rattle {line}"
        assert out.exists() == by_c.exists() == (line == "ok") and (line != "ok" or out.read_bytes() == by_c.read_bytes()), f"{folder}/{q}: other files"
        came = out.read_bytes() if out.exists() else None
        assert came is None or came == file, f"{q}, {DAMAGE[way]}: something else came out"
        assert came == file or way, f"{q}: refused an undamaged archive: {line}"
        assert "DIFFER" not in line and "un" not in line and "long" not in line, line
        if came is not None and whole is not None:  # no other number, and no other data
            n, i = get(whole, 4)
            takes, lists, insides = [], [], []
            while True:
                size, i = get(whole, i)
                if not size:
                    break
                mib, i = get(whole, i)
                long, i = get(whole, i)
                if long:
                    i = get(whole, i)[1] + 4
                takes.append(mib)
                lists.append(whole[i : i + long])
                insides.append(whole[i + long : i + long + size])
                i += long + size
            assert [n, *takes, *lists, *insides] == bare, f"{q}, {DAMAGE[way]}: unnoticed"
        if came is not None and way:
            way = 9
        tally[way] = tally.get(way, 0) + 1
    return tally


def main():
    first, last, count = map(int, sys.argv[1:])
    if "RATTLE" not in os.environ:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/blocks_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as tmp:
        c = Path(os.environ.get("C") or Path(tmp) / "tables")
        if not c.exists():
            build(c)
        good = bad = others = 0
        tally = {}
        for seed in range(first, last + 1):
            r = random.Random(seed)
            for what in (tables, data):
                folder = Path(tmp) / f"{what.__name__}{seed}"
                folder.mkdir()
                if what is tables:
                    a, b, o = tables(r, count, folder, c)
                    good, bad, others = good + a, bad + b, others + o
                else:
                    for way, n in data(r, count, folder, c).items():
                        tally[way] = tally.get(way, 0) + n
                shutil.rmtree(folder)
    print(f"tables: C and Rattle agree on all {good + bad} archives, {good} accepted and {bad} refused, {others} of these for another reason")
    names = [*DAMAGE, "came back, with the same numbers, but written otherwise"]
    print("data: " + "; ".join(f"{names[w]} {tally[w]}" for w in sorted(tally)) + ". The undamaged ones came back, and " + ("of the others all but the last kind" if 9 in tally else "all others") + " were refused")


main()
