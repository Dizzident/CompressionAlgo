"""compare.py FROM TO COUNT: for each seed, COUNT made-up files of records that say how long they are, packed with `fast c` of engine/fast and with that of prototype/fast, and restored by both from both.
Says which of the two took path 10, and compares the sizes. How the records are built is drawn: what stands before the length, how long that is, which of its bytes comes first, what it counts, and
what a record's length is a multiple of; and so are the fields, the kinds that lack some of them, records that are built in other ways, and what stands behind the last one.

RATTLE and C name the two programs. Without RATTLE it is built, and C is compiled into TMPDIR. FAST is the folder of another version of the C code. SAY=1 prints each file."""

import collections
import importlib.util
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pack", ROOT / "engine/pack_trial/compare.py")
PACK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACK)


def field(rnd, count):
    """A field: for each of `count` records its bytes."""
    kind = rnd.choices(range(9), [2, 3, 3, 3, 3, 0.2, 1, 1, 1])[0]
    if kind == 0:  # noise
        n = rnd.randrange(1, 5)
        return [rnd.randbytes(n) for _ in range(count)]
    if kind == 1:  # a number that counts up
        n, step, big, v, out = rnd.randrange(1, 5), rnd.choice([0, 1, 1, 3, 1000]), rnd.random() < 0.5, rnd.randrange(1 << 20), []
        for _ in range(count):
            v += step * (rnd.random() < 0.9)
            out.append((v % 256**n).to_bytes(n, "big" if big else "little"))
        return out
    if kind == 2:  # a number on a hidden step, now and then off by a little
        c, b, top, off = rnd.uniform(9, 5000), rnd.uniform(-1e6, 1e6), rnd.choice([300, 5000, 90000]), rnd.choice([0, 0.01, 0.2])
        return [(int(rnd.randrange(top) * c + b) + (rnd.randint(-9, 9) if rnd.random() < off else 0)).to_bytes(4, "little", signed=True) for _ in range(count)]
    if kind < 5:  # strings with their length in front, from a list or not
        words = [bytes(rnd.choices(b"abcdefgh XYZ019.-", k=rnd.randrange(1, rnd.choice([4, 30, 90])))) for _ in range(rnd.choice([2, 9, 200, 3000]))]
        words = [bytes([len(w)]) + w for w in words]
        return rnd.choices(words, k=count)
    if kind == 5:  # empty strings among others
        return [bytes([k]) + b"q" * k for k in rnd.choices([0, 1, 7], [rnd.choice([1, 9]), 3, 3], k=count)]
    words = [rnd.randbytes(rnd.choice([1, 2, 6, 40, 300]))] * 1  # few values, all of one length
    words += [rnd.randbytes(len(words[0])) for _ in range(rnd.choice([0, 1, 5, 100, 254, 255, 400]))]
    return rnd.choices(words, k=count)


def made(rnd):
    count = rnd.choice([200, 256, 300, 1000, 3000, 3000, 6000, 6000])
    before, wide, big, rounds = rnd.randrange(1, 5), rnd.randrange(1, 4), rnd.random() < 0.5, rnd.choice([1, 1, 2, 4, 8])
    fields, room = [], (255, 4000, 4000)[wide - 1]
    for _ in range(rnd.randrange(1, rnd.choice([6, 12, 40]))):
        x = field(rnd, count)
        if max(map(len, x)) < room or rnd.random() < 0.03:  # now and then a record is too long for the bytes of its length
            fields.append(x)
            room -= max(map(len, x))
    for i in range(1, len(fields)):  # some follow from others
        if rnd.random() < 0.2:
            at, to = rnd.randrange(i), {}
            fields[i] = [to.setdefault(x, y) for x, y in zip(fields[at], fields[i])]
    kinds = [bytes([rnd.randrange(256)]) for _ in range(rnd.choice([1, 1, 2, 5]))]
    lacks = {k: rnd.choice([0, 0, 1, 2, 3]) if k != kinds[0] else 0 for k in kinds}
    more, odd, out = rnd.choice([0, 0, rnd.randrange(rounds)]), rnd.choice([0, 0, 0.01, 0.05, 0.2]), []
    follow = rnd.choice([0, 5, 200])  # whether records come again
    old = 0
    for i in range(count):
        old = i if not follow or rnd.random() < 1 / follow or i < 9 else old + 1 if old + 1 < i else i
        kind = rnd.choices(kinds, [20] + [3] * (len(kinds) - 1))[0]
        head = kind + bytes([7, i % 3, i % 251][: before - 1])
        inner = b"".join(f[old % count] for f in fields)[lacks[kind] :]
        if rnd.random() < odd:
            inner = rnd.randbytes(rnd.randrange(60))
        n = min(len(inner) + more, 256**wide - 1)
        x = head + n.to_bytes(wide, "big" if big else "little") + inner
        x = x[: before + wide + n].ljust(before + wide + n, b"\0")
        out.append(x + bytes(-len(x) % rounds))
    return b"".join(out) + rnd.randbytes(rnd.choice([0, 0, 1, 90]))


def main():
    first, last, count = map(int, sys.argv[1:4])
    tally, sizes, bad, seen = collections.Counter(), collections.Counter(), 0, 0
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rattle, c = PACK.programs(folder)
        file, back = folder / "file", folder / "back"

        def run(*args):
            return subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=600, env=dict(os.environ, OMP_NUM_THREADS="1"))

        for seed in range(first, last + 1):
            rnd = random.Random(seed)
            for k in range(count):
                data, wrong, paths = made(rnd), [], []
                file.write_bytes(data)
                for who, how in ((rattle, ["c", "-v"]), (c, ["c"])):
                    packed = folder / f"packed{len(paths)}"
                    r = run(who, *how, file, packed)
                    if r.returncode or "fault" in r.stdout + r.stderr:
                        wrong.append(f"packing with {who}: {r.stdout[-300:]}{r.stderr[-300:]}")
                        if r.returncode:
                            break
                    for other in (rattle, c):
                        back.unlink(missing_ok=True)
                        r = run(other, "d", packed, back)
                        if r.returncode or back.read_bytes() != data:
                            wrong.append(f"{packed.name} not restored by {other}: {r.stderr[-200:]}")
                    paths.append((packed.stat().st_size, {PACK.number(b[2], 0)[0] for b in PACK.blocks(packed.read_bytes())}))
                seen += 1
                if len(paths) == 2:
                    (a, p), (b, q) = paths
                    way = ("both" if 10 in q else "only Rattle") if 10 in p else "only C" if 10 in q else "none"
                    tally[way] += 1
                    sizes[way, "Rattle"] += a
                    sizes[way, "C"] += b
                    if os.environ.get("SAY"):
                        print(f"seed {seed}, file {k}: {len(data)} bytes, Rattle {a} by {sorted(p)}, C {b} by {sorted(q)}, {way}", flush=True)
                if wrong:
                    bad += 1
                    print(f"seed {seed}, file {k}, {len(data)} bytes: {'; '.join(wrong)}", flush=True)
    for way in sorted(tally):
        print(f"path 10 by {way}: {tally[way]} files, {sizes[way, 'Rattle']} bytes, by C {sizes[way, 'C']}")
    print(f"{seen} files of records, {bad} bad")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
