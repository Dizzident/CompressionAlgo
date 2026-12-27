"""compare.py SEED COUNT [FILE...]: packs COUNT made-up files and the given ones with `fast c` of engine/fast, and restores each with that program and with the one of prototype/fast. Both have to
give the file. C packs them too, and both have to restore that as well. Where it takes path 0, 1, 12 or 14 for a block, and Rattle the same, what is in the block has to be the same, and so with path 4 where both foretell the
data by the same last bytes. Each file is packed for 1 to 9 threads, by both.

RATTLE and C name the two programs. Without RATTLE it is built, and C is compiled into TMPDIR. FAST is the folder of another version of the C code."""

import collections
import importlib.util
import os
import random
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(ROOT / "engine" / "pieces"), str(ROOT / "engine" / "tables_trial")]
from archives import archive  # noqa: E402

SPEC = importlib.util.spec_from_file_location("tables", ROOT / "engine/tables_trial/compare.py")
TABLES = importlib.util.module_from_spec(SPEC)
SHAPES = importlib.util.spec_from_file_location("pictures", ROOT / "engine/pictured_trial/compare.py")
PICTURES = importlib.util.module_from_spec(SHAPES)
OTHERS = importlib.util.spec_from_file_location("rewritten", ROOT / "engine/rewritten_trial/compare.py")
REWRITTEN = importlib.util.module_from_spec(OTHERS)
SPEC.loader.exec_module(TABLES)
SHAPES.loader.exec_module(PICTURES)
OTHERS.loader.exec_module(REWRITTEN)

FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")
SAME = {0, 1, 12, 14}


def number(data, at):
    value = shift = 0
    while True:
        value |= (data[at] & 127) << shift
        shift += 7
        at += 1
        if data[at - 1] < 128:
            return value, at


def blocks(packed):
    """For each block how long its data is, their checksum, what is inside, and how many MiB it says that it takes, or 0 where it stands alone."""
    if packed[:4] == b"FST5":
        n, at = number(packed, 4)
        return [(n, packed[at : at + 4], packed[at + 4 :], 0)]
    assert packed[:4] == b"FSTB", packed[:4]
    _, at = number(packed, 4)
    count, at = number(packed, at)
    out = []
    for _ in range(count):
        long, at = number(packed, at)
        mib, at = number(packed, at)
        n, i = number(packed, at)
        out.append((n, packed[i : i + 4], packed[i + 4 : at + long], mib))
        at += long
    assert at + 4 == len(packed)
    return out


def lined(rnd):
    """Lines of numbers in many forms, of which each follows from the one above, with some words, holes and odd ones."""
    cols, end, by = [], rnd.choice(["\n", "\n", "\r\n", ";\n", ". "]), rnd.choice([",", "\t", " ", "; ", "|"])
    for _ in range(rnd.randrange(1, 12)):
        cols.append([rnd.randrange(-9000, 90000), rnd.choice([1, 7, 90]), rnd.randrange(4), rnd.choice([0, 0, 0, 5]), rnd.choice([0, 0.01, 0.1])])
    if len(cols) > 3 and rnd.random() < 0.4:
        cols[2][1] = 0
    out, names = [], ["one", "two", "none", "NaN"]
    for t in range(rnd.choice([100, 1500, 8000])):
        line = []
        for c in cols:
            v = c[0] = c[0] + (rnd.randint(-c[1], c[1]) if c[1] else cols[0][1])
            text = f"{'-' * (v < 0)}{abs(v) // 10 ** c[2]:0{c[3]}d}" + (f".{abs(v) % 10 ** c[2]:0{c[2]}d}" if c[2] else "")
            line.append(rnd.choice(["", "-0", "1e5", "0001", "123456789012", *names]) if rnd.random() < c[4] else text)
        out.append(by.join(line + ([rnd.choice(names)] if cols[0][2] else [])) + end)
    return "".join(out).encode()


def made(rnd):
    """Noise, few values with and without order, rows of bits, one value alone, what is foretold by the last bytes: words, a table, records, stretches from before, archives, some within others, tables of numbers, and pictures, as they are and as PNG files."""
    n = rnd.choice([rnd.randrange(0, 40), rnd.randrange(0, 5000), rnd.randrange(16000, 70000), rnd.randrange(70000, 400000)])
    kind = rnd.randrange(34)
    if kind > 31:
        return "lined", lined(rnd)
    if kind > 24:
        return REWRITTEN.made(rnd)
    if kind > 20:
        shape, d = PICTURES.picture(rnd)
        return ("PNG", PICTURES.png(rnd, shape, d)) if kind > 22 else ("pixels", d)
    if kind > 17:
        return "numbers", b"".join(TABLES.table(rnd)[28:] for _ in range(rnd.choice([1, 1, 1, 2])))
    if kind > 13:
        out = archive(rnd)
        if kind == 17:
            c = zlib.compressobj(rnd.choice([6, 9, 1]), zlib.DEFLATED, -15)
            out = rnd.randbytes(9) + c.compress(out) + c.flush() + archive(rnd)
        return "archive", out
    if kind == 0:
        return "noise", rnd.randbytes(n)
    if kind < 3:
        values = rnd.sample(range(256), rnd.randrange(1, 6))
        return f"{len(values)} values", bytes(rnd.choices(values, weights=[rnd.random() + 0.05 for _ in values], k=n))
    if kind == 3:
        out, a = bytearray(), 0
        for _ in range(n):
            a = (a * 3 + rnd.choice([0, 0, 0, 1, 2])) % 4
            out.append(b"ACGT"[a])
        return "letters", bytes(out)
    if kind < 7:
        long = rnd.choice([8, 9, 13, 64, 100, 216, 255, 1024, rnd.randrange(8, 1025)])
        full, row, out = rnd.random() < 0.3, bytearray(long), bytearray()
        for _ in range(max(1, n // long)):
            if rnd.random() < 0.1:
                row = bytearray([255 if full else 0]) * long
            for _ in range(rnd.randrange(3)):
                x = rnd.randrange(long)
                row[x] = rnd.choice([0, 255, rnd.randrange(256), row[x] >> 1, row[x] << 1 & 255])
            out += row
        return "rows", bytes(out)
    if kind == 7:
        return "one value", bytes([rnd.choice([0, 255, 65])]) * n
    n, out = n * rnd.choice([1, 1, 1, 8]), bytearray()
    if kind < 10:
        words = [bytes(rnd.choices(b"etaoinshrdlu", k=rnd.randrange(1, 9))) for _ in range(rnd.randrange(5, 500))]
        while len(out) < n:
            out += rnd.choice(words[: rnd.randrange(1, len(words) + 1)]) + rnd.choice([b" ", b" ", b" ", b", ", b".\n"])
        return "words", bytes(out[:n])
    if kind < 12:
        run = [rnd.randrange(1 << rnd.randrange(1, 40)) for _ in range(rnd.randrange(1, 20))]
        step, end = [rnd.choice([0, 1, rnd.randrange(1000)]) for _ in run], rnd.choice([",", "\t", ";", "|"])
        while len(out) < n:
            run = [a + b * (rnd.random() < 0.9) for a, b in zip(run, step)]
            out += (end.join(map(str, run)) + "\n").encode()
        return "table", bytes(out[:n])
    if kind == 12:
        long = rnd.randrange(2, 300)
        row = bytearray(rnd.randbytes(long))
        while len(out) < n:
            for _ in range(rnd.randrange(1 + long // 4)):
                row[rnd.randrange(long)] = rnd.randrange(256)
            out += row
        return "records", bytes(out[:n])
    out += rnd.randbytes(100)
    while len(out) < n:
        at, long = rnd.randrange(len(out)), rnd.randrange(1, 2000)
        out += out[at : at + long] + rnd.randbytes(rnd.randrange(3))
    return "stretches", bytes(out[:n])


def programs(folder):
    rattle, c = os.environ.get("RATTLE"), os.environ.get("C")
    if not rattle:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/fast"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
        rattle = ROOT / "bazel-bin/engine/fast/fast"
    if not c:
        sais, c = ROOT / "prototype/fast/lib/libsais", folder / "fast_c"
        subprocess.run(["nice", "cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-D_GNU_SOURCE", f"-I{FAST}", f"-I{sais}/include", "-w", FAST / "fast.c",
                        sais / "src/libsais.c", "-o", c, "-lzstd", "-lm"], check=True)
    return rattle, c


def main():
    rnd, count, given = random.Random(int(sys.argv[1])), int(sys.argv[2]), sys.argv[3:]
    tally, bad, sizes, kinds = collections.Counter(), 0, [0, 0, 0], {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rattle, c = programs(folder)
        file, ours, theirs, back = (folder / x for x in ("file", "ours", "theirs", "back"))

        def run(*args, threads=1):
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
            return subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=1800, env=env)

        def restored(packed, whose, data):
            wrong = []
            for who, program in (("Rattle", rattle), ("C", c)):
                back.unlink(missing_ok=True)
                r = run(program, "d", packed, back)
                if r.returncode or back.read_bytes() != data:
                    wrong.append(f"{whose} not restored by {who}: {r.stderr.strip()}")
            return wrong

        for name, data in [(f, None) for f in given] + [made(rnd) for _ in range(count)]:
            data = Path(name).read_bytes() if data is None else data
            file.write_bytes(data)
            wrong = []
            jobs = rnd.randrange(1, 10)
            r = run(rattle, "c", file, ours, jobs)
            if r.returncode:
                wrong.append(f"not packed: {r.stderr.strip()}")
            else:
                wrong += restored(ours, "Rattle's", data)
                r = run(c, "c", file, theirs, threads=jobs)
                if r.returncode:
                    wrong.append(f"not packed by C: {r.stderr.strip()}")
                else:
                    wrong += restored(theirs, "C's", data)
                    one = len(data), ours.stat().st_size, theirs.stat().st_size
                    sizes = [a + b for a, b in zip(sizes, one)]
                    kinds[name] = [a + b for a, b in zip(kinds.get(name, (0, 0, 0)), one)]
                    mine, other = blocks(ours.read_bytes()), blocks(theirs.read_bytes())
                    tally.update(f"path {number(b[2], 0)[0]}" for b in mine)
                    for a, b in zip(mine, other):
                        path, at = number(a[2], 0)
                        opened = [number(x[2], 0)[0] in (7, 23) for x in (a, b)]
                        if a[0] == b[0] and opened[0] != opened[1]:
                            tally["unpacked only by " + ("Rattle" if opened[0] else "C")] += 1
                            if opened[1]:
                                print(f"{name}, {len(data)} bytes: C unpacks a block to {len(b[2])} bytes, Rattle packs it to {len(a[2])} by path {path}")
                        last = path == 4 and number(a[2], at)[0] > 2 and a[2][: at + 1] == b[2][: at + 1]
                        if a[0] == b[0] and (last or path in SAME and path == number(b[2], 0)[0]):
                            tally[f"path {path} in both"] += 1
                            if a[:3] != b[:3]:
                                wrong.append(f"other bytes than C by path {path}")
            if wrong:
                bad += 1
                print(f"{name}, {len(data)} bytes, {jobs} threads:", *wrong)
    print(f"{len(given) + count} files, {bad} bad; {sizes[0]:,} bytes to {sizes[1]:,}, by C {sizes[2]:,}")
    print(", ".join(f"{k}: {n}" for k, n in sorted(tally.items())))
    if count:
        print("; ".join(f"{k}: {a:,} to {b:,}, by C {c:,}" for k, (a, b, c) in sorted(kinds.items()) if k not in given))
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
