"""Files of any size (fast/blocks.h): cut into blocks, split into parts, and restored by whoever has room for them.

The engine is built with tiny blocks here, so that small files go the way of large ones.
"""

import os
import random
import shutil
import subprocess
import zlib

import pytest
from test_fast import APART, FAST, archive, build, cosines, deflate, forge, in_passes, photo, prose, sine16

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


def run(binary, *args, threads: int = 3, **how):
    return subprocess.run([binary, *map(str, args)], capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, OMP_NUM_THREADS=str(threads)), **how)


def there_and_back(binary, folder, data: bytes, *size, threads: int = 3) -> bytes:
    """Packs and restores data in this folder. Returns the packed file, joined if it has parts."""
    (folder / "in").write_bytes(data)
    packed = run(binary, "c", folder / "in", folder / "packed", *size, threads=threads)
    assert packed.returncode == 0, packed.stderr
    again = run(binary, "d", folder / "packed", folder / "out", threads=threads)
    assert again.returncode == 0, again.stderr
    assert (folder / "out").read_bytes() == data
    return b"".join(p.read_bytes() for p in sorted(folder.glob("packed*")))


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

    def number(at):
        v = s = 0
        while True:
            v |= (packed[at] & 127) << s
            s += 7
            at += 1
            if packed[at - 1] < 128:
                return v, at

    _, at = number(4)
    count, at = number(at)
    blocks = []
    for _ in range(count):
        start = at
        size, at = number(at)
        _, at = number(at)
        at += size
        blocks.append(packed[start:at])
    head = packed[:len(packed) - 4 - sum(map(len, blocks))]
    assert head + b"".join(blocks) + packed[-4:] == packed
    (tmp_path / "packed").write_bytes(head + blocks[1] + blocks[0] + blocks[2] + packed[-4:])
    refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


def test_a_wrong_number_for_the_memory(small, tmp_path):
    """Each block says how much memory it takes, and by that it is decided how many are restored at once. Restoring keeps to its limit only if the number is right, so
    a changed one is refused. Found by the port to Rattle: no checksum covered it."""
    data = random.Random(6).randbytes(BLOCK * 3)
    packed = there_and_back(small, tmp_path, data)

    def number(at):
        v = s = 0
        while True:
            v |= (packed[at] & 127) << s
            s += 7
            at += 1
            if packed[at - 1] < 128:
                return v, at

    _, at = number(4)
    count, at = number(at)
    assert count == 3
    for _ in range(count):
        size, at = number(at)
        mib, end = number(at)
        assert mib > 0
        for wrong in (b"\0", b"\1", b"\x7f", b"\xff\x7f", b"\x80\x80\x40", b"\xff" * 8 + b"\x7f"):
            if wrong != packed[at:end]:
                (tmp_path / "packed").write_bytes(packed[:at] + wrong + packed[end:])
                refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")
        at = end + size
    assert at + 4 == len(packed)


@pytest.mark.parametrize("mib, other, fits", [(0, 80, False), (64, 80, False), (65, 80, False), (69, 80, False), (131, 80, False), (133, 80, True), (900, 80, True), (900, 0, False), (900, 64, False)])
def test_a_block_keeps_to_the_memory_that_it_names(small, tmp_path, mib, other, fits):
    """How many blocks are restored at once goes by what they say, so a block that takes more than that is damaged. These are made up: the first holds 68 MiB while it is restored.
    On top of that come 32 MiB, twice the block, and 6 bytes for each of its bytes that it may work with: 132 MiB. Those weren't added at first, and 69 were enough.
    And no packer says 64 MiB or less for a block of 4 MiB, since it works with that much on each way."""
    from test_fast import sum_of

    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    n = 4 << 20
    data = bytes(n)
    first, second = b"\x19\0\0\0" * 17 + b"\0" + data, b"\0" + data
    blocks = [number(n) + sum_of(data) + body for body in (first, second)]
    table = b"".join(number(len(b)) + number(m) + b for b, m in zip(blocks, (mib, other)))
    end = sum_of(sum_of(data) * 2 + mib.to_bytes(4, "little") + other.to_bytes(4, "little"))
    (tmp_path / "packed").write_bytes(b"FSTB" + number(2 * n) + number(2) + table + end)
    if fits:
        r = subprocess.run([small, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60)
        assert r.returncode == 0 and (tmp_path / "out").read_bytes() == data * 2, r
    else:
        refused(small, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


def test_value_lists_count_as_held(small, tmp_path):
    """The lists of values that a table's columns take didn't count, so a made-up file of 53 MB took 5 GB to restore. This one has 64 lists of a million values,
    in seven layers of 64 MiB. An older version asks for 960 MiB beside the block, which it doesn't get here, and says so. Found by the port to Rattle."""
    from test_fast import sum_of

    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    n, columns, mib = 64 << 20, 64, 1000
    table = b"\2\1" + number(columns) + b"\0\x40\0\0" + b"\0" + b"\0"
    table += (number(n // columns) + b"\0" + number(3000) + b"\xff" * 3000) * columns + bytes(1000)
    block = number(n) + bytes(4) + b"\x19\0\0\0" * 7 + table
    end = sum_of(bytes(8) + mib.to_bytes(4, "little") * 2)
    (tmp_path / "packed").write_bytes(b"FSTB" + number(2 * n) + number(2) + (number(len(block)) + number(mib) + block) * 2 + end)
    r = subprocess.run(["bash", "-c", 'ulimit -v 1000000; exec "$0" d "$1" "$2"', small, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "checksum" in r.stderr and not (tmp_path / "out").exists(), r


def test_words_count_as_memory(tmp_path_factory, tmp_path):
    """The path for tokens keeps every word that it sees, and nobody counted them: blocks of numbers that are all different took up to three times what they said. Found by the port to Rattle."""
    from test_fast import sum_of

    binary = build(tmp_path_factory.mktemp("mib4") / "fast", "-march=native", "-DFILE_BLOCK=4194304")
    numbers = random.Random(4).sample(range(10**6), 10**6)
    data = b"".join(b"%06d\n" % v for v in numbers)[: 4 << 20] * 2
    packed = there_and_back(binary, tmp_path, data)

    def number(at):
        v = s = 0
        while packed[at] > 127:
            v, s, at = v | (packed[at] & 127) << s, s + 7, at + 1
        return v | packed[at] << s, at + 1

    (n, at), blocks = number(4), []
    count, at = number(at)
    assert (n, count) == (len(data), 2)
    for _ in range(count):
        size, at = number(at)
        mib, begin = number(at)
        path = number(begin)[1] + 4
        assert packed[path] == 17 and mib >= 75, (packed[path], mib)               # 65 without the words
        blocks.append((at, begin, mib))
        at = begin + size
    at, begin, _ = blocks[0]
    end = sum_of(sum_of(data[: 4 << 20]) * 2 + b"".join(m.to_bytes(4, "little") for m in (70, blocks[1][2])))
    (tmp_path / "packed").write_bytes(packed[:at] + bytes([70]) + packed[begin:-4] + end)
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
    assert packed[at + 5] == 3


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


def test_streams_too_long_for_any_piece(pieces, tmp_path):
    """They stay closed, and must not keep it busy."""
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


def test_made_up_archives_in_pieces(pieces):
    assert forge.run(str(pieces), 120, 503, limit=60, kind="archives") == []
