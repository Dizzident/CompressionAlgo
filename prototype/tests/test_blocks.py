"""Files of any size (fast/blocks.h): cut into blocks, split into parts, and restored by whoever has room for them.

The engine is built with tiny blocks here, so that small files go the way of large ones.
"""

import os
import random
import shutil
import struct
import subprocess
import zlib

import numpy as np
import pytest
from test_fast import APART, FAST, archive, build, cosines, deflate, forge, in_passes, photo, prose, sine16, sum_of

BLOCK = 20_000


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """Blocks of 20 KB, parts from 100 bytes on, and streams are entered in their middle from 8 KB on."""
    return build(tmp_path_factory.mktemp("small") / "fast", "-march=native", f"-DFILE_BLOCK={BLOCK}", "-DFILE_PART=100", "-DMI_FROM=8192")


@pytest.fixture(scope="session")
def usual(tmp_path_factory):
    """As it is, but streams are entered in their middle from 8 KB on, and not only from 4 MB on."""
    return build(tmp_path_factory.mktemp("usual") / "fast", "-march=native", "-DMI_FROM=8192")


@pytest.fixture(scope="session")
def capped(tmp_path_factory):
    """Holds little: 60 KB of opened streams, and 4,000 blocks of a picture."""
    return build(tmp_path_factory.mktemp("capped") / "fast", "-march=native", "-DOPEN_CAP=60000", "-DCS_ROOM=4000")


@pytest.fixture(scope="session")
def pieces(tmp_path_factory):
    """Holds as little, but begins a new piece where that is used up."""
    return build(tmp_path_factory.mktemp("pieces") / "fast", "-march=native", "-DOPEN_CAP=60000", "-DOPEN_PIECE=5000", "-DMI_FROM=8192")


def run(binary, *args, threads: int | None = None, **how):
    """On so many threads, or as OMP_NUM_THREADS says, or 3."""
    return subprocess.run([binary, *map(str, args)], capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, OMP_NUM_THREADS=str(threads or os.environ.get("OMP_NUM_THREADS") or 3)), **how)


def there_and_back(binary, folder, data: bytes, *size, threads: int | None = None) -> bytes:
    """Packs and restores data in this folder. Returns the packed file, joined if it has parts."""
    (folder / "in").write_bytes(data)
    packed = run(binary, "c", folder / "in", folder / "packed", *size, threads=threads)
    assert packed.returncode == 0, packed.stderr
    again = run(binary, "d", folder / "packed", folder / "out", threads=threads)
    assert again.returncode == 0, again.stderr
    assert (folder / "out").read_bytes() == data
    return b"".join(p.read_bytes() for p in sorted(folder.glob("packed*")))


def number(b: bytes, at: int):
    v = s = 0
    while b[at] > 127:
        v, s, at = v | (b[at] & 127) << s, s + 7, at + 1
    return v | b[at] << s, at + 1


def as_number(v: int) -> bytes:
    out = b""
    while v > 127:
        out, v = out + bytes([v & 127 | 128]), v >> 7
    return out + bytes([v])


def blocks_of(packed: bytes):
    """The length of the file, and of each block how much memory it says it takes, the part of the file it makes up (0: what it holds), its list of copies and what it holds."""
    assert packed[:4] == b"FSTB"
    n, at = number(packed, 4)
    out = []
    while True:
        size, at = number(packed, at)
        if not size:
            assert at + 4 == len(packed)
            return n, out
        mib, at = number(packed, at)
        long, at = number(packed, at)
        span = 0
        if long:
            span, at = number(packed, at)
            assert packed[at:at + 4] == sum_of(packed[at + 4:at + 4 + long])
            at += 4
        out.append((mib, span, packed[at:at + long], packed[at + long:at + long + size]))
        at += long + size


def joined(n: int, blocks) -> bytes:
    out, sums = b"FSTB" + as_number(n), b""
    for mib, span, copies, body in blocks:
        out += as_number(len(body)) + as_number(mib) + as_number(len(copies))
        if copies:
            out += as_number(span) + sum_of(copies) + copies
        out += body
        sums += body[number(body, 0)[1]:][:4] + struct.pack("<II", mib, span) + (sum_of(copies) if copies else bytes(4))
    return out + b"\0" + sum_of(sums)


@pytest.fixture(scope="session")
def mixed() -> bytes:
    rng = random.Random(1)
    return prose(70_000) + rng.randbytes(45_000) + sine16(30_000) + archive([6, 9]) + bytes(50_000)


@pytest.mark.parametrize("size", [0, 1, BLOCK - 1, BLOCK, BLOCK * 3 // 2 - 1, BLOCK * 3 // 2, BLOCK * 2, BLOCK * 5 // 2, BLOCK * 4 + 1])
def test_sizes_about_a_block(small, tmp_path, size):
    packed = there_and_back(small, tmp_path, prose(100_000)[:size])
    assert packed[:4] == (b"FST5" if size < BLOCK * 3 // 2 else b"FSTB")


def test_blocks_are_as_with_one_thread(small, tmp_path, mixed):
    """What is written must not depend on which block is done first."""
    kept = {}
    for threads in (1, 2, 5, 16):
        folder = tmp_path / str(threads)
        folder.mkdir()
        kept[threads] = there_and_back(small, folder, mixed, threads=threads)
    assert len(set(kept.values())) == 1


@pytest.mark.parametrize("size", [100, 999, 4096, "10K", "1M"])
def test_parts(small, tmp_path, mixed, size):
    whole, split = tmp_path / "whole", tmp_path / "split"
    whole.mkdir(), split.mkdir()
    packed = there_and_back(small, whole, mixed)
    assert there_and_back(small, split, mixed, size) == packed
    parts = sorted(split.glob("packed.*"))
    most = {"10K": 10 << 10, "1M": 1 << 20}.get(size, size)
    assert len(parts) == -(-len(packed) // most) and parts[0].name == "packed.001"
    assert {p.stat().st_size for p in parts[:-1]} <= {most}
    assert run(small, "d", split / "packed.001", split / "out2").returncode == 0           # by the name of the first part
    assert (split / "out2").read_bytes() == mixed
    (split / "joined").write_bytes(packed)                                      # joined by hand
    assert run(small, "d", split / "joined", split / "out3").returncode == 0
    assert (split / "out3").read_bytes() == mixed


def test_a_small_file_in_parts(small, tmp_path):
    there_and_back(small, tmp_path, random.Random(2).randbytes(3000), 1000)
    assert len(list(tmp_path.glob("packed.*"))) == 4


def test_more_than_999_parts(small, tmp_path):
    there_and_back(small, tmp_path, random.Random(3).randbytes(110_000), 100)
    names = {p.name for p in tmp_path.glob("packed.*")}
    assert {"packed.999", "packed.1000"} <= names


def refused(binary, folder, *args, says: str = ""):
    """It says so, writes nothing, leaves no other files behind, and an older file stays."""
    old = folder / "out"
    old.write_bytes(b"older")
    before = sorted(p.name for p in folder.iterdir())
    r = run(binary, *args)
    assert r.returncode == 1 and says in r.stderr, r.stderr
    assert old.read_bytes() == b"older"
    assert sorted(p.name for p in folder.iterdir()) == before


def test_faulty_parts(small, tmp_path, mixed):
    there_and_back(small, tmp_path, mixed, 9000)
    parts = sorted(tmp_path.glob("packed.*"))
    assert len(parts) > 6
    go = lambda says: refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says=says)  # noqa: E731
    third, fourth, last = parts[2].read_bytes(), parts[3].read_bytes(), parts[-1].read_bytes()
    parts[2].unlink()
    go("packed.003 is missing")
    parts[2].write_bytes(fourth)
    parts[3].write_bytes(third)                                                  # the wrong way round
    go("")
    parts[2].write_bytes(third)
    parts[3].write_bytes(fourth)
    parts[-1].unlink()
    go("last part")
    parts[-1].write_bytes(last)
    broken = bytearray(third)
    broken[4000] ^= 16
    parts[2].write_bytes(broken)
    go("checksum")
    parts[2].write_bytes(third)
    assert run(small, "d", tmp_path / "packed", tmp_path / "out").returncode == 0


def test_older_parts_are_not_mixed_in(small, tmp_path, mixed):
    there_and_back(small, tmp_path, mixed, 9000)
    refused(small, tmp_path, "c", tmp_path / "in", tmp_path / "packed", 20000, says="older")


def test_a_file_and_parts_of_the_same_name(small, tmp_path, mixed):
    """Parts of a new version were written beside the older packed file, and restoring by that name gave the older one, without a word."""
    (tmp_path / "in").write_bytes(mixed)
    (tmp_path / "packed").write_bytes(b"an older version")
    refused(small, tmp_path, "c", tmp_path / "in", tmp_path / "packed", 9000, says="there is an older")
    (tmp_path / "packed").unlink()
    there_and_back(small, tmp_path, mixed, 9000)
    assert run(small, "c", tmp_path / "out", tmp_path / "packed").returncode == 0      # the other way round there are both
    r = run(small, "d", tmp_path / "packed", tmp_path / "back")
    assert r.returncode == 0 and "there are parts of a" in r.stderr and (tmp_path / "back").read_bytes() == mixed


def test_files_that_only_look_like_parts(small, tmp_path, mixed):
    """log.2024 beside log.001 to log.003 isn't a part of them. It was said that log.004 is missing."""
    there_and_back(small, tmp_path, mixed, 9000)
    other = tmp_path / "packed.2024"
    other.write_bytes(b"something else")
    r = run(small, "d", tmp_path / "packed", tmp_path / "out")
    assert r.returncode == 0 and (tmp_path / "out").read_bytes() == mixed, r.stderr
    parts = sorted(p for p in tmp_path.glob("packed.*") if p != other)
    gone = parts[-1].read_bytes()
    parts[-1].unlink()                                   # now it may be one, so the message names both
    refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says=f"{parts[-1].name} is missing, unless {other} is something else")
    parts[-1].write_bytes(gone)
    for p in parts:
        p.unlink()
    refused(small, tmp_path, "c", tmp_path / "in", tmp_path / "packed", 20000, says=f"there is {other}")


def test_writing_that_fails(tmp_path):
    """Parts never take the place of a file that came while they were written, and then none of them stays. And when writing fails, no block goes on waiting for the turn of one that has given up:
    that could hang the program, once in more than 770 runs, so what wakes them is looked at here."""
    (tmp_path / "fails.c").write_text("""#define main fast_main
#include "fast.c"
#undef main
static int says(const char *name, const char *what) { char t[64] = {0}; FILE *f = fopen(name, "rb"); if (!f) return !what; const size_t n = fread(t, 1, 63, f); fclose(f); return what && n == strlen(what) && !memcmp(t, what, n); }
int main(void) {
    static uint8_t t[2500];
    FbOut o;
    if (!fb_create(&o, "P", 1000) || !fb_add(&o, t, sizeof t)) return 1;
    FILE *f = fopen("P.002", "wb"); fputs("mine", f); fclose(f);
    if (fb_finish(&o, 1)) { puts("it says that all is well"); return 1; }
    if (!says("P.001", NULL) || !says("P.002", "mine") || !says("P.003", NULL)) { puts("wrong files"); return 1; }
    FbOut none = {.fd = -1, .plain = 1};
    Buf held[2] = {{0}}, b = {0};
    FbQueue q = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, held, 0, 2, &none, 0, 0, NULL};
    put(&b, t, 100);
    fb_put(&q, 0, b);
    if (!q.bad || !g_room.off) { puts("blocks go on waiting"); return 1; }
    puts("right");
    return 0;
}
""")
    build(tmp_path / "fails", "-march=native", "-w", f"-I{FAST}", source=tmp_path / "fails.c")
    empty = tmp_path / "empty"
    empty.mkdir()
    r = subprocess.run([tmp_path / "fails"], cwd=empty, capture_output=True, text=True, timeout=60)
    assert r.stdout == "right\n", (r.stdout, r.stderr)
    assert [p.name for p in empty.iterdir()] == ["P.002"]


@pytest.mark.parametrize("size", ["0", "99", "-5", "12X", "K", "5MM", "99999999999T"])
def test_sizes_that_are_none(small, tmp_path, size):
    (tmp_path / "in").write_bytes(b"text")
    refused(small, tmp_path, "c", tmp_path / "in", tmp_path / "packed", size, says="parts")


def test_every_end_and_every_damage(small, tmp_path, mixed):
    packed = there_and_back(small, tmp_path, mixed)
    rng = random.Random(4)
    for k in range(60):
        some = bytearray(packed)
        if k % 2:
            some[rng.randrange(4, len(some)) if k % 4 == 1 else rng.randrange(4, 40)] ^= 1 << rng.randrange(8)
        else:
            del some[rng.randrange(len(some)):]
        (tmp_path / "packed").write_bytes(some)
        refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out")


def test_blocks_in_another_order(small, tmp_path):
    """Two blocks change places, checksums and all: each is sound, but the file isn't."""
    data = random.Random(5).randbytes(BLOCK * 3)
    packed = there_and_back(small, tmp_path, data)

    n, blocks = blocks_of(packed)
    assert joined(n, blocks) == packed and len(blocks) == 3
    end = packed[-4:]
    (tmp_path / "packed").write_bytes(joined(n, [blocks[1], blocks[0], blocks[2]])[:-4] + end)
    refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


def test_a_wrong_number_for_the_memory(small, tmp_path):
    """Each block says how much memory it takes, and by that it is decided how many are restored at once. Restoring keeps to its limit only if the number is right, so
    a changed one is refused. Found by the port to Rattle: no checksum covered it."""
    data = random.Random(6).randbytes(BLOCK * 3)
    packed = there_and_back(small, tmp_path, data)

    n, blocks = blocks_of(packed)
    assert len(blocks) == 3
    for k, (mib, *others) in enumerate(blocks):
        assert mib > 0
        for wrong in (0, 1, 127, 16383, 1 << 20, (1 << 63) - 1):
            if wrong != mib:
                some = list(blocks)
                some[k] = (wrong & 0xFFFFFFFF, *others)
                (tmp_path / "packed").write_bytes(joined(n, some)[:-4] + packed[-4:])
                refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


@pytest.mark.parametrize("mib, other, fits", [(0, 80, False), (72, 80, False), (73, 80, False), (77, 80, False), (139, 80, False), (141, 80, True), (900, 80, True), (900, 0, False), (900, 72, False)])
def test_a_block_keeps_to_the_memory_that_it_names(small, tmp_path, mib, other, fits):
    """How many blocks are restored at once goes by what they say, so a block that takes more than that is damaged. These are made up: the first holds 68 MiB while it is restored.
    On top of that come 40 MiB, twice the block, and 6 bytes for each of its bytes that it may work with: 140 MiB. Those weren't added at first, and what it holds was enough.
    And no packer says 72 MiB or less for a block of 4 MiB, since it works with that much on each way."""
    n = 4 << 20
    data = bytes(n)
    first, second = b"\x19\0\0\0" * 17 + b"\0" + data, b"\0" + data
    blocks = [as_number(n) + sum_of(data) + body for body in (first, second)]
    (tmp_path / "packed").write_bytes(joined(2 * n, [(m, 0, b"", b) for b, m in zip(blocks, (mib, other))]))
    if fits:
        r = subprocess.run([small, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60)
        assert r.returncode == 0 and (tmp_path / "out").read_bytes() == data * 2, r
    else:
        refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


def test_two_predictors_count_as_memory(tmp_path):
    """Where data of up to 128 KB asks for a second opinion, restoring takes the tables of two predictors, and only one was counted: a block of 128 KB said 34.6 MB, and they take up to
    36.2 MB. Real data doesn't fill them, and passed it by 0.3 MB at the most. Found by the port to Rattle."""
    source = tmp_path / "claims.c"
    source.write_text(r"""
#define main fast_main
#include "fast.c"
#undef main
int main(void) {
    for (int64_t n = 64; n <= LONGEST_BLOCK; n += n < 1 << 18 ? 64 : n / 8) {
        const int64_t takes = (OP_FOR(n) ? 2 : 1) * ln_takes(n, n) + 2 * n + (4500ll << 10);        // the program itself takes 4.4 MB
        if (takes > fb_takes(n)) { printf("%lld bytes take %lld and say %lld", (long long)n, (long long)takes, (long long)fb_takes(n)); return 1; }
    }
    return 0;
}
""")
    r = subprocess.run([build(tmp_path / "claims", "-w", "-march=native", f"-I{FAST}", source=source)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout


def test_value_lists_count_as_held(small, tmp_path):
    """The lists of values that a table's columns take didn't count, so a made-up file of 53 MB took 5 GB to restore. This one has 64 lists of a million values,
    in seven layers of 64 MiB. An older version asks for 960 MiB beside the block, which it doesn't get here, and says so. Found by the port to Rattle."""
    n, columns, mib = 64 << 20, 64, 1000
    table = b"\2\1" + as_number(columns) + b"\0\x40\0\0" + b"\0" + b"\0"
    table += (as_number(n // columns) + b"\0" + as_number(3000) + b"\xff" * 3000) * columns + bytes(1000)
    block = as_number(n) + bytes(4) + b"\x19\0\0\0" * 7 + table
    (tmp_path / "packed").write_bytes(joined(2 * n, [(mib, 0, b"", block)] * 2))
    r = subprocess.run(["bash", "-c", 'ulimit -v 1000000; exec "$0" d "$1" "$2"', small, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "checksum" in r.stderr and not (tmp_path / "out").exists(), r


def test_tables_with_many_columns_take_what_they_say(tmp_path_factory, tmp_path):
    """Tables for tokens grow, and the forecasts of numbers did too, for up to 4,096 columns. All of it was counted, but the C library keeps what is freed once a large piece was given back,
    and tables that grow leave holes in it: blocks that say 96 MiB took 99.6. Found by the port to Rattle."""
    folder = tmp_path_factory.mktemp("wide")
    subprocess.run(["gcc", "-O2", "-o", folder / "peak", FAST / "peak.c"], check=True)
    rng = random.Random(200_000)
    values = [rng.randrange(1000, 10**6) for _ in range(200_000)]
    lines = []
    for _ in range(5):                                     # in each column a new word, and a value that moves a little
        values = [abs(v + rng.randint(-300, 300)) for v in values]
        lines.append(",".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5)) + f",{v}" for v in values) + "\n")
    data = "".join(lines)[:12_700_000].encode()
    binary = build(folder / "fast", "-march=native", "-DTK_ALWAYS", f"-DFILE_BLOCK={len(data) // 2 + 1000}")
    packed = there_and_back(binary, tmp_path, data, threads=1)

    n, blocks = blocks_of(packed)
    assert len(blocks) == 2 and all(body[number(body, 0)[1] + 4] == 17 for _, _, _, body in blocks), [body[:12] for *_, body in blocks]
    r = subprocess.run([folder / "peak", binary, "d", tmp_path / "packed", tmp_path / "out"], env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, check=True)
    took = int(r.stderr.split("peak ")[1].split()[0]) / 1024
    assert took <= max(mib for mib, *_ in blocks), (took, [mib for mib, *_ in blocks])


def test_words_count_as_memory(tmp_path_factory, tmp_path):
    """The path for tokens keeps every word that it sees, and nobody counted them: blocks of numbers that are all different took up to three times what they said. Found by the port to Rattle."""
    binary = build(tmp_path_factory.mktemp("mib4") / "fast", "-march=native", "-DFILE_BLOCK=4194304")
    numbers = random.Random(4).sample(range(10**6), 10**6)
    lines = [b"%06d\n" % v for v in numbers]
    data = b"".join(lines)[: 4 << 20] + b"".join(lines[::-1])[: 4 << 20]
    packed = there_and_back(binary, tmp_path, data)

    n, blocks = blocks_of(packed)
    assert (n, len(blocks)) == (len(data), 2)
    for mib, _, _, body in blocks:
        path = number(body, 0)[1] + 4
        assert body[path] == 17 and mib >= 75, (body[path], mib)               # 65 without the words
    (tmp_path / "packed").write_bytes(joined(n, [(70, *blocks[0][1:]), blocks[1]]))
    refused(binary, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


def test_into_a_pipe_and_through_a_link(small, tmp_path, mixed):
    there_and_back(small, tmp_path, mixed)
    r = subprocess.run([small, "d", tmp_path / "packed", "/dev/stdout"], stdout=subprocess.PIPE, timeout=300)
    assert r.returncode == 0 and r.stdout == mixed
    (tmp_path / "real").write_bytes(b"old")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert run(small, "d", tmp_path / "packed", tmp_path / "link").returncode == 0
    assert (tmp_path / "link").is_symlink() and (tmp_path / "real").read_bytes() == mixed


@pytest.mark.parametrize("wide, channels", [(1300, 3), (1400, 3), (3900, 3), (3000, 4), (9000, 1)])
def test_wide_pictures_are_seen_as_such(usual, tmp_path, wide, channels):
    """Rows were only looked for up to 4096 values, so that a photo with more than 1365 pixels in three colors was coded as any bytes."""
    data = photo(wide, 400, channels).astype("u1").tobytes()
    packed = there_and_back(usual, tmp_path, data)
    at = 4
    while packed[at] > 127:
        at += 1
    assert packed[at + 5] in (3, 27)                                          # as a picture, or as a film of one
    assert 8 * len(packed) < 2.9 * len(data)


def test_what_is_no_file(small, tmp_path):
    for name in (tmp_path / "none", tmp_path):
        refused(small, tmp_path, "c", name, tmp_path / "out")
        refused(small, tmp_path, "d", name, tmp_path / "out")


def chapters(n: int, everywhere: int) -> bytes:
    """Lines as in a program: most words come again only nearby, and so many everywhere. The engine's own source stood here before, so each change of it changed what these tests saw."""
    rng = random.Random(8)

    def word() -> str:
        return "".join(rng.choice("etaoinshrdlucmfwyp") for _ in range(rng.randint(2, 9)))

    common, out = [word() for _ in range(everywhere)], []
    while sum(map(len, out)) < n:
        words = common + [word() for _ in range(300)]
        shapes = [[rng.choice(words) + rng.choice((" ", " ", "(", ", ", " = ", "->")) for _ in range(rng.randint(4, 14))] for _ in range(60)]
        lines = []
        for _ in range(500):
            line = list(shapes[int(60 * rng.random() ** 2)])
            for _ in range(rng.randint(0, 3)):
                line[rng.randrange(len(line))] = rng.choice(words) + (" " if rng.random() < 0.5 else str(rng.randrange(1000)))
            lines.append("    " * rng.randint(0, 3) + "".join(line) + ";\n")
        out.append("".join(lines))
    return "".join(out).encode()[:n]


CODE = chapters(480_000, 500)


@pytest.mark.parametrize("level", [1, 6, 9])
@pytest.mark.parametrize("start", [5000, 5001, 9999])
def test_from_the_middle_of_a_stream(usual, tmp_path, level, start):
    """A file may begin anywhere in a deflate stream, as the parts of a split archive do. It is opened from the next block of the stream on.

    Nobody knows the text before, so not much is gained on a short one; but if it weren't opened it would be stored, and it counts as opened only if that saves a 64th."""
    stream = deflate(chapters(480_000, 200), level, mem=6)[start:]
    assert len(there_and_back(usual, tmp_path, stream)) < len(stream) - len(stream) // 64


@pytest.fixture(scope="session")
def long_blocks(tmp_path_factory):
    return build(tmp_path_factory.mktemp("long") / "fast", "-march=native", "-DFILE_BLOCK=40000", "-DMI_FROM=8192")


@pytest.mark.parametrize("how", ["1", "6", "9", "long blocks", "flushed", "fixed", "stored", "two", "many", "broken"])
def test_blocks_within_a_stream(long_blocks, tmp_path, how):
    """The packer follows the stream from one block of the file into the next, and so knows the text that the next one refers to."""
    if how == "flushed":
        data = deflate(CODE, 6, mem=6, flush=30_000)
    elif how == "fixed":
        data = deflate(CODE, 6, mem=6, strategy=zlib.Z_FIXED)
    elif how == "stored":
        data = b"".join(deflate(CODE[k : k + 90_000] + random.Random(k).randbytes(20_000), 6, mem=6) for k in range(0, 400_000, 90_000))
    elif how == "two":
        data = deflate(CODE[:300_000], 9, mem=5) + b"between" * 50 + deflate(CODE[300_000:], 1, mem=5)
    elif how == "many":
        data = b"".join(b"%07d" % k + deflate(CODE[k : k + 25_000], 6, mem=4) for k in range(0, 600_000, 25_000))
    elif how == "broken":
        data = bytearray(deflate(CODE, 6, mem=6))
        data[60_000] ^= 255
        data = bytes(data)
    else:
        data = deflate(CODE, int(how), mem=6) if how.isdigit() else deflate(CODE, 6)
    packed = there_and_back(long_blocks, tmp_path, data, threads=4)
    assert packed[:4] == b"FSTB"
    if how in ("1", "6", "9", "two"):
        assert len(packed) < len(data) * 0.8


def test_no_cut_behind_the_text_that_is_put_in_front(tmp_path):
    """Where a block begins within a stream, the 32 KB of text before are put in front, and the stream is opened. But numbers are unlike the packed data behind them. The packer cut in between, as
    where a table ends in a program, and then the stream had lost its beginning again: 34 MB of a 170 MB file were stored for that."""
    binary = build(tmp_path / "fast", "-march=native", "-DFILE_BLOCK=400000", "-DMI_FROM=8192", "-DCU_EACH=20000", "-DCU_SURE=1000")
    rng = random.Random(1)
    data = zlib.compress("".join(f"{rng.randrange(10**6):06d}\n" for _ in range(300_000)).encode(), 6)
    assert len(there_and_back(binary, tmp_path, data, threads=4)) < 0.83 * len(data)         # it was 0.90


def test_much_is_opened_only_up_to_a_limit(capped, usual, tmp_path):
    """Whoever restores a file has to hold what its streams unpack to."""
    data = b"".join(b"%06d" % k + deflate(prose(40_000, seed=k), 6) for k in range(6))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    assert len(there_and_back(capped, a, data)) > len(there_and_back(usual, b, data)) * 1.2


def streams(many: int, long: int = 40_000) -> bytes:
    return b"".join(b"%06d" % k + deflate(prose(long, seed=k), 6) for k in range(many))


def parts_of(packed: bytes) -> int:
    """How many pieces the only block has: after the marker, the length, the checksum and the path."""
    at = 4
    while packed[at] > 127:
        at += 1
    return packed[at + 6] if packed[at + 5] == 26 else 1


def test_pieces_open_what_one_could_not(capped, pieces, usual, tmp_path):
    """Where the texts take all the room that they may, a new piece begins, with all of the room."""
    data = streams(6)
    size = {}
    for name, binary in {"capped": capped, "pieces": pieces, "usual": usual}.items():
        (tmp_path / name).mkdir()
        packed = there_and_back(binary, tmp_path / name, data)
        size[name] = len(packed)
        assert parts_of(packed) == (6 if name == "pieces" else 1)
    assert size["pieces"] < size["capped"] * 0.85
    assert there_and_back(pieces, tmp_path, streams(1)) == there_and_back(usual, tmp_path, streams(1))


@pytest.mark.parametrize("start", [3000, 3001, 20_000])
def test_pieces_from_the_middle_of_a_stream(pieces, tmp_path, start):
    """The first piece may begin within a stream."""
    there_and_back(pieces, tmp_path, streams(5)[start:])


@pytest.fixture(scope="session")
def larger_pieces(tmp_path_factory):
    return build(tmp_path_factory.mktemp("larger") / "fast", "-march=native", "-DOPEN_CAP=400000", "-DOPEN_PIECE=20000", "-DMI_FROM=8192")


@pytest.mark.parametrize("how", ["alone", "between noise", "from its middle", "twice"])
def test_a_stream_with_more_text_than_a_piece_may_hold(larger_pieces, tmp_path, how):
    """One stream, whose text is several times what may be held. Pieces end and begin within it, and all of it is opened."""
    packer, text, stream = zlib.compressobj(6, zlib.DEFLATED, -15), prose(2_000_000, seed=9), b""
    for at in range(0, len(text), 4000):               # in many short blocks, as a piece can only begin with one of them
        stream += packer.compress(text[at : at + 4000]) + packer.flush(zlib.Z_BLOCK)
    stream += packer.flush()
    data = {"alone": stream, "between noise": random.Random(5).randbytes(7001) + stream + random.Random(6).randbytes(60_000), "from its middle": stream[5001:], "twice": stream + b"between" + stream}[how]
    noise = 67_001 if how == "between noise" else 0
    packed = there_and_back(larger_pieces, tmp_path, data)
    if how == "from its middle":                       # there the text before it isn't known, and what is copied from it stays wrong for long
        assert len(packed) < 0.97 * len(data)
    else:
        assert parts_of(packed) > 4
        assert len(packed) - noise < 0.8 * (len(data) - noise)


def test_streams_too_long_for_any_piece(pieces, tmp_path):
    """They stay closed if they have too few blocks to be cut at, and must not keep it busy."""
    there_and_back(pieces, tmp_path, streams(4, 90_000) + streams(4, 30_000))


def test_pieces_with_faults(pieces, tmp_path):
    """Pieces within pieces, none at all, and every sort of damage: refused, never followed."""
    packed = there_and_back(pieces, tmp_path, streams(6))
    at = 4
    while packed[at] > 127:
        at += 1
    body = at + 5
    assert packed[body] == 26
    inner = packed[body + 2 :]
    for hurt in (packed[:body] + bytes([26, 2]) + packed[body:], packed[:body] + bytes([26, 0]) + inner, packed[:body] + bytes([26, 1]) + inner, packed[:body] + bytes([26, 7]) + inner,
                 packed[:body] + bytes([26]) * 3000):
        (tmp_path / "packed").write_bytes(hurt)
        refused(pieces, tmp_path, "d", tmp_path / "packed", tmp_path / "out")
    rng = random.Random(9)
    for k in range(60):
        some = bytearray(packed)
        some[rng.randrange(body, len(some)) if k % 2 else rng.randrange(body, body + 12)] ^= 1 << rng.randrange(8)
        (tmp_path / "packed").write_bytes(some)
        refused(pieces, tmp_path, "d", tmp_path / "packed", tmp_path / "out")


@pytest.mark.parametrize("kind", ["rows", "passes"])
def test_large_pictures_are_left(capped, usual, tmp_path, kind):
    data = cosines(80, 90) if kind == "rows" else in_passes(80, 90, script=APART)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    assert len(there_and_back(capped, a, data)) > len(there_and_back(usual, b, data))


@pytest.mark.skipif(not shutil.which("systemd-run"), reason="needs systemd to limit the memory")
def test_restored_in_little_memory(usual, tmp_path):
    """16 threads must not take what 16 blocks need if there isn't that much."""
    try_ = ["systemd-run", "--user", "--scope", "-q", "-p", "MemorySwapMax=0", "-p"]
    if subprocess.run([*try_, "MemoryMax=100M", "true"], capture_output=True).returncode:
        pytest.skip("no limits here")
    rng = random.Random(6)
    words = [rng.randbytes(rng.randrange(3, 9)) for _ in range(5000)]
    data = b"".join(rng.choices(words, k=26_000_000 // 6)) * 8
    (tmp_path / "in").write_bytes(data)
    assert run(usual, "c", tmp_path / "in", tmp_path / "packed", threads=8).returncode == 0
    r = subprocess.run([*try_, "MemoryMax=700M", usual, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="16"), timeout=600)
    assert r.returncode == 0, r.stderr
    assert zlib.crc32((tmp_path / "out").read_bytes()) == zlib.crc32(data)


def test_made_up_files(small):
    """Every kind of made-up data, in blocks. `python fast/forge.py` runs far more of it."""
    assert forge.run(str(small), 150, 501, limit=60) == []
    assert forge.run(str(small), 60, 502, limit=60, kind="archives") == []


def test_a_stream_of_text_with_noise_is_not_cut_short(larger_pieces):
    """A piece ended within a stream, since its text was too long. In that text stood some noise, so it was searched for packed data, and as there was none, the mark that said where the piece
    ends was taken back, though it was the mark of the data around it. The rest of the file was lost: packing said nothing, and restoring refused. 172 of 300 such files were. The port to Rattle found it."""
    assert forge.run(str(larger_pieces), 40, 504, limit=60, kind="with_noise") == []


def test_made_up_archives_in_pieces(pieces):
    assert forge.run(str(pieces), 120, 503, limit=60, kind="archives") == []


def scan(slices: int, high: int, wide: int) -> np.ndarray:
    """A volume as from a scanner: soft shapes that change from slice to slice, around 0, in air of -1000, with noise."""
    rng = np.random.default_rng(5)
    z, y, x = np.mgrid[0:slices, 0:high, 0:wide].astype("f4")
    v = np.zeros((slices, high, wide), "f4")
    for _ in range(24):
        a, b, c, r = rng.uniform(0, slices), rng.uniform(.2, .8) * high, rng.uniform(.2, .8) * wide, rng.uniform(9, 30)
        v += rng.uniform(-90, 90) / (1 + np.exp(((z - a) ** 2 + (y - b) ** 2 + (x - c) ** 2) ** .5 - r))
    body = ((y / high - .5) / .45) ** 2 + ((x / wide - .5) / .42) ** 2 < 1
    return np.where(body, v + rng.normal(0, 6, v.shape), -1000 + rng.normal(0, 3, v.shape)).round().astype("<i2")


@pytest.mark.parametrize("slices, order", [(1, "<"), (1, ">"), (24, "<"), (24, ">")])
def test_a_sign_costs_nothing_in_pictures(usual, tmp_path, slices, order):
    """-1 and 0 are as far apart as can be for who takes them for 65535 and 0. Whole scans took 15% more, and weren't seen as films of slices, which take a third less again."""
    v = scan(slices, 240, 320) if slices > 1 else scan(1, 480, 640)
    head = bytes(range(100, 188)) * 4
    without = (v.astype("i4") + 1100).astype(order + "u2")
    signed, plain = (len(there_and_back(usual, tmp_path, head + a.astype(order + t).tobytes())) for a, t in ((v, "i2"), (without, "u2")))
    assert signed < 1.03 * plain + 300, (signed, plain)


def weather(first: float, step: float, noise: float) -> np.ndarray:
    """A field on a grid, as weather services keep them: whole numbers times a step, more than a first value."""
    y, x = np.mgrid[0:361, 0:720]
    v = sum(np.sin(x * a + y * b + c) * d for a, b, c, d in ((.02, .03, 1, 9), (.05, -.04, 2, 4), (.11, .09, 0, 1.5), (-.3, .2, 3, .4))) + np.random.default_rng(3).normal(0, noise, x.shape)
    return first + np.round((v - v.min()) / step) * step


@pytest.mark.parametrize("order, before, behind", [("<f4", 0, 0), (">f4", 3, 50)])
def test_fields_of_floats_that_were_whole_numbers(usual, tmp_path, order, before, behind):
    """Nothing in the bytes shows that the floats lie one step apart. They took 269,953 bytes as floats."""
    data = bytes(range(before)) + weather(233.4521, 2 ** -9, .02).astype(order).tobytes() + b"~" * behind
    assert len(there_and_back(usual, tmp_path, data)) < 225_000


def test_floats_whose_bytes_look_like_lengths(usual, tmp_path):
    """They were packed as records that say how long they are, or by their last bytes, and nothing else was tried: 196,659 bytes."""
    assert len(there_and_back(usual, tmp_path, weather(215.3, .01, .03).astype("<f4").tobytes())) < 170_000


def test_no_more_is_held_than_was_counted(tmp_path_factory, tmp_path):
    """A block says how much memory it takes, and isn't restored if it takes more. Of the bytes around these floats the packer counted less than what was held with them."""
    log, rng = build(tmp_path_factory.mktemp("log") / "fast", "-march=native", "-DHELD_LOG"), np.random.default_rng(6)
    y, x = np.mgrid[0:150, 0:1000]
    v = ((rng.normal(0, 9, x.shape).round() + 3 * np.sin(x / 700 + y / 900)) * 0.00484 * (1 + 0.003 * rng.normal(0, 1, 1000))).astype("<f4")
    sky = ((v.view("<u4").astype("<u8") + (1 << 13)) >> 14 << 14).astype("<u4").tobytes()
    file, wrong = tmp_path / "in", {}
    for name, data in [("sky", sky + rng.bytes(400_000)), *((f"{kind} {k}", forge.make(77, k, kind)) for kind in ("", "calibrated", "scans", "archives", "varied", "values", "camera") for k in range(8))]:
        file.write_bytes(data)
        if more := forge.uncounted(str(log), file):
            wrong[name] = more
    assert wrong == {}


@pytest.mark.parametrize("order, before", [("<f4", 1), (">f4", 2880)])
def test_a_picture_of_the_sky(usual, tmp_path, order, before):
    """Counts, times a step that differs a little for each column, less a background that changes slowly, rounded to 9 bits, with stars and without some pixels. It has to come near to what the counts take."""
    rng, high, wide = np.random.default_rng(5), 200, 1000
    y, x = np.mgrid[0:high, 0:wide]
    count = rng.normal(0, 9, (high, wide)).round()
    for a, b, power in zip(rng.integers(20, high - 20, 30), rng.integers(20, wide - 20, 30), rng.uniform(1, 5, 30)):
        near = np.s_[a - 9:a + 9, b - 9:b + 9]
        count[near] += np.round(10 ** power * np.exp(-((y[near] - a) ** 2 + (x[near] - b) ** 2) / 9))
    v = ((count + 3 * np.sin(x / 700 + y / 900)) * 0.00484 * (1 + 0.003 * rng.normal(0, 1, wide))).astype("<f4")
    v[:5, 100:200] = 0
    bits = ((v.view("<u4").astype("<u8") + (1 << 13)) >> 14 << 14).astype("<u4")
    data = rng.bytes(before) + bits.astype(order.replace("f", "u")).tobytes() + bytes(700)
    counts = len(there_and_back(usual, tmp_path, count.clip(-32768, 32767).astype("<i2").tobytes()))
    assert len(there_and_back(usual, tmp_path, data)) < 1.12 * counts + before + 6000        # a step for each column and the background take about 5,000


def test_a_recording_that_looks_like_a_picture(usual, tmp_path):
    """Differences in frames of 64 bytes, as seismographs write them, each as 1 or 2 bytes. They take 6.3 bits a byte by the last bytes, and 6.7 as the picture that the trials saw: that was taken for noise, which nothing helps."""
    rng, out, t = np.random.default_rng(1), bytearray(), 0
    for k in range(146):
        row = bytearray(b"%06d  STATION01" % k + bytes([7, 218, 0, 0, k // 60, k % 60, 0, 0, 0, 44, 1, 0])).ljust(64, b"\0")
        while len(row) < 4096:
            key, body = 0, bytearray()
            for _ in range(15):
                d = (rng.standard_normal(4) * (45 + 200 * abs(np.sin(t / 997)) ** 6)).round().astype("i4")
                one = bool(abs(d).max() < 128)
                key, t = key << 2 | 2 - one, t + 4
                body += d.astype(">i1").tobytes() if one else d[:2].astype(">i2").tobytes()
            row += key.to_bytes(4, "big") + body
        out += row
    assert len(there_and_back(usual, tmp_path, bytes(out))) < 485_000       # 503,749 as a picture
