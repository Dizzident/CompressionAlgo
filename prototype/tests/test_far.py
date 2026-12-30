"""Stretches of a large file that were in an earlier block already (fast/far.h). They are copied when the file is restored."""

import os
import random
import subprocess
from pathlib import Path

import pytest
from test_blocks import blocks_of, joined, number, refused, run, there_and_back
from test_fast import FAST, build, forge

BLOCK = 20_000
TINY = ["-march=native", f"-DFILE_BLOCK={BLOCK}", "-DFILE_PART=100", "-DMI_FROM=8192", "-DFR_WINDOW=(1<<18)"]


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    return build(tmp_path_factory.mktemp("tiny") / "fast", *TINY)


@pytest.fixture(scope="session")
def few(tmp_path_factory):
    """Its blocks have at most three copies. From 100 KB away on, they are 5,000 bytes long at least."""
    return build(tmp_path_factory.mktemp("few") / "fast", *TINY, "-DFR_MOST=3", "-DFR_FAR=100000", "-DFR_LEAST_FAR=5000")


def noise(seed: int, n: int) -> bytes:
    return random.Random(seed).randbytes(n)


A, B, C = noise(1, 90_000), noise(2, 30_000), noise(3, 7_000)
FILES = {
    "twice": (A + B + A, 1.02 * 120_000),
    "the end is a copy": (A + A, 1.03 * 90_000),
    "all of a block is a copy": (A + A[:80_000] + B + A[5_000:85_000] + C, 1.02 * 127_000),
    "over and over": (C * 60, 1.35 * 21_000),                          # it begins in the first block, and what a block holds itself isn't taken out
    "short period": (noise(4, 100) * 6_000 + A, 1.05 * 90_000),
    "one byte": (A + bytes(500_000) + B + bytes(500_000), 1.02 * 120_000),
    "pieces": (A + b"".join(A[k:k + 1_500] + noise(k, 300) for k in range(0, 88_000, 1_700)), 1.10 * (90_000 + 52 * 300)),
    "too short": (A + b"".join(A[k:k + 400] + noise(k, 300) for k in range(0, 88_000, 1_700)), 1.02 * (90_000 + 52 * 700)),
    "changed here and there": (A + b"".join(A[k:k + 4_999] + b"x" for k in range(0, 90_000, 5_000)), 1.03 * 90_000),
    "copies of copies": (A + C + A[20_000:70_000] + C + (A + C + A[20_000:70_000])[60_000:140_000] + B, 1.03 * 127_000),
}


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("name", FILES)
def test_what_was_in_an_earlier_block(tiny, few, tmp_path, name, threads):
    data, most = FILES[name]
    packed = there_and_back(tiny, tmp_path, data, threads=threads)
    assert len(packed) < most
    n, blocks = blocks_of(packed)
    assert joined(n, blocks) == packed and n == len(data)
    assert any(copies for _, _, copies, _ in blocks) == (name not in ("too short", "one byte"))
    again = there_and_back(few, tmp_path, data, threads=threads)
    assert all(number(copies, 0)[0] <= 3 for _, _, copies, _ in blocks_of(again)[1] if copies)
    assert run(tiny, "d", tmp_path / "packed", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


def test_the_same_on_any_number_of_threads(tiny, tmp_path):
    data = b"".join(d for d, _ in FILES.values())
    (tmp_path / "in").write_bytes(data)
    for t in (1, 2, 7, 16):
        assert run(tiny, "c", tmp_path / "in", tmp_path / f"p{t}", threads=t).returncode == 0
        assert (tmp_path / f"p{t}").read_bytes() == (tmp_path / "p1").read_bytes()
        assert run(tiny, "d", tmp_path / "p1", tmp_path / "out", threads=t).returncode == 0 and (tmp_path / "out").read_bytes() == data


def test_copies_into_a_pipe(tiny, tmp_path):
    """Nothing can be read again from there, so the file is made in another place first. That leaves nothing behind."""
    data = FILES["pieces"][0] * 3
    there_and_back(tiny, tmp_path, data)
    (tmp_path / "tmp").mkdir()
    r = subprocess.run([tiny, "d", tmp_path / "packed", "/dev/stdout"], stdout=subprocess.PIPE, timeout=300, env=dict(os.environ, TMPDIR=str(tmp_path / "tmp")))
    assert r.returncode == 0 and r.stdout == data and not list((tmp_path / "tmp").iterdir())
    r = subprocess.run([tiny, "d", tmp_path / "packed", "/dev/stdout"], capture_output=True, timeout=300, env=dict(os.environ, TMPDIR=str(tmp_path / "none")))
    assert r.returncode == 1 and not r.stdout


def test_lists_that_are_damaged_or_made_up(tiny, tmp_path):
    """With their checksums set right again. Whatever a list says, no place outside of the file is read or written, and nothing wrong is kept."""
    data = FILES["pieces"][0] + FILES["copies of copies"][0]
    n, blocks = blocks_of(there_and_back(tiny, tmp_path, data))
    rng = random.Random(3)
    (tmp_path / "out").unlink()
    wrong = 0
    for _ in range(150):
        some = list(blocks)
        k = rng.choice([i for i, b in enumerate(blocks) if b[2]])
        mib, span, copies, body = some[k]
        how = rng.randrange(5)
        if how < 3:
            copies = bytearray(copies)
            for _ in range(rng.randrange(1, 4)):
                copies[rng.randrange(len(copies))] = rng.randrange(256)
            copies = bytes(copies)
        elif how == 3:
            copies = copies[:rng.randrange(1, len(copies))]
        else:
            span += rng.choice([-1, 1, 1000, -1000])
        some[k] = (mib, span, copies, body)
        (tmp_path / "packed").write_bytes(joined(n, some))
        r = run(tiny, "d", tmp_path / "packed", tmp_path / "out")
        if r.returncode:
            assert r.returncode == 1 and "checksum" in r.stderr and not (tmp_path / "out").exists(), r
            wrong += 1
        else:
            assert (tmp_path / "out").read_bytes() == data
            (tmp_path / "out").unlink()
    assert wrong > 100
    (tmp_path / "packed").write_bytes(joined(n, blocks[:-1]))
    refused(tiny, tmp_path, "d", tmp_path / "packed", tmp_path / "out", says="checksum")


FAULTS = {
    "a wrong place": ("(FrCopy){a, a - apart, b - a}", "(FrCopy){a, a - apart - 1, b - a}"),
    "a byte too many": ("        i = done = b;\n", "        i = done = b;\n        if (l->some == 1) l->c[0].n++;\n"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_check_finds_a_wrong_copy(tmp_path, fault):
    """`c --check` compares the copies too."""
    text, (old, new) = (FAST / "far.h").read_text(), FAULTS[fault]
    assert text.count(old) == 1
    (tmp_path / "src").mkdir()
    for f in FAST.iterdir():
        if f.suffix in (".c", ".h"):
            (tmp_path / "src" / f.name).write_bytes(f.read_bytes())
    (tmp_path / "src" / "far.h").write_text(text.replace(old, new))
    bad = build(tmp_path / "bad", *TINY, "-w", source=tmp_path / "src" / "fast.c")
    (tmp_path / "in").write_bytes(FILES["twice"][0])
    assert run(bad, "c", tmp_path / "in", tmp_path / "wrong").returncode == 0
    assert run(bad, "d", tmp_path / "wrong", tmp_path / "out").returncode == 1 and not (tmp_path / "out").exists()
    r = run(bad, "c", "--check", tmp_path / "in", tmp_path / "packed")
    assert r.returncode == 1 and "doesn't give this file again" in r.stderr and not (tmp_path / "packed").exists()


def test_check_with_copies(tiny, tmp_path):
    for name in ("pieces", "over and over", "the end is a copy"):
        (tmp_path / "in").write_bytes(FILES[name][0])
        r = run(tiny, "c", "--check", tmp_path / "in", tmp_path / "packed")
        assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("checked", [True, False], ids=["as it is", "without the checksums of pages"])
def test_the_source_of_a_copy_that_changes_while_it_is_packed(tmp_path, checked):
    """An earlier place is read again to compare it. If it isn't what it was when it was packed, a copy from there would be wrong. In this packer every such page looks changed, and what stands
    there now is just what would make the comparison say yes. Without the checksums of pages, such a file can't be restored."""
    text = (FAST / "far.h").read_text()
    # What is read the first time differs from what stands there later: one byte in each page
    old = "    if (!fb_get(r->f, r->w + (was - keep), r->w1 - was, was)) return 0;\n"
    assert text.count(old) == 1
    text = text.replace(old, old + "    for (int64_t p = was; p < r->w1 && p < 90000; p += 4096) r->w[p - keep] ^= 1;\n")
    if not checked:
        old = "r->sums[p >> r->page] == check_sum("
        assert text.count(old) == 1
        text = text.replace(old, "1 | check_sum(")
    (tmp_path / "src").mkdir()
    for f in FAST.iterdir():
        if f.suffix in (".c", ".h"):
            (tmp_path / "src" / f.name).write_bytes(f.read_bytes())
    (tmp_path / "src" / "far.h").write_text(text)
    late = build(tmp_path / "late", *TINY, "-w", source=tmp_path / "src" / "fast.c")
    data = A + noise(9, 500_000) + A                         # so long that A isn't held any more when it comes again
    (tmp_path / "in").write_bytes(data)
    assert run(late, "c", tmp_path / "in", tmp_path / "packed").returncode == 0
    first = bytearray(data)
    for p in range(0, 90_000, 4096):
        first[p] ^= 1
    r = run(late, "d", tmp_path / "packed", tmp_path / "out")
    if checked:
        assert r.returncode == 0 and (tmp_path / "out").read_bytes() == first
    else:
        assert r.returncode == 1


def test_the_list_counts_as_memory(tiny, tmp_path):
    """The memory that a block states has room for its list."""
    data = b"".join(noise(5, 60_000)[k:k + 1_100] + noise(k, 40) for k in random.Random(6).choices(range(58_000), k=3_000))
    data = noise(5, 60_000) + data
    n, blocks = blocks_of(there_and_back(tiny, tmp_path, data))
    for mib, span, copies, body in blocks:
        held = number(body, 0)[0]
        assert mib << 20 >= (32 << 20) + 8 * held + (number(copies, 0)[0] * 72 if copies else 0)


def test_made_up_files_with_copies(tiny, few):
    assert forge.run(str(tiny), 150, 511, limit=60, kind="copied") == []
    assert forge.run(str(few), 100, 512, limit=60, kind="copied", other=str(tiny)) == []


@pytest.fixture(scope="session")
def changing(tmp_path_factory):
    """The file that it reads changes at a call of pread() that the test names."""
    return build(tmp_path_factory.mktemp("changing") / "fast", *TINY, "-include", str(Path(__file__).with_name("changing.h")))


@pytest.mark.parametrize("change", ["x 20000 5000 520000 5000", "x 20000 5000", "x 520000 5000", "s 300000", "s 700000"], ids=["both alike", "the first", "the copy", "shorter", "longer"])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_file_that_changes_while_it_is_packed(changing, tiny, tmp_path, change, threads):
    """What is said to be packed comes back: each byte as it was or as it became. Earlier bytes are read again before they are named as the source of a copy, and by then they may be others."""
    old = noise(11, 500_000) + noise(11, 500_000)[:100_000]
    source, kept, changed = tmp_path / "in", 0, 0
    for at in range(1, 400):
        source.write_bytes(old)
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), CHANGE_AT=str(at), CHANGE=change, CHANGE_FILE=str(source))
        r = subprocess.run([changing, "c", source, tmp_path / "packed"], capture_output=True, text=True, timeout=300, env=env)
        if "[changed]" not in r.stderr: break
        changed += 1
        if r.returncode:
            assert r.stderr.replace("[changed]", "").strip(), at                              # it says why
            continue
        kept += 1
        assert run(tiny, "d", tmp_path / "packed", tmp_path / "out").returncode == 0, at
        new, out = source.read_bytes(), (tmp_path / "out").read_bytes()
        assert len(out) in (len(old), len(new)), at
        assert all(out[k:k + 1000] in (old[k:k + 1000], new[k:k + 1000]) or all(b in pair for b, *pair in zip(out[k:k + 1000], old[k:k + 1000], new[k:k + 1000])) for k in range(0, len(out), 1000)), at
    assert changed >= 10 and (kept or change[0] == "s")


def test_lists_that_wait_are_counted(tmp_path):
    """A block that takes all the memory there is may go ahead alone, but not while the lists of blocks that are done wait for their copies."""
    source = tmp_path / "room.c"
    source.write_text("""
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include "room.h"
static volatile int in;
static void *large(void *x) { room_enter(1000, 2); in = 1; room_leave(1000, 0); return x; }
int main(void) {
    pthread_t t;
    g_room.most = 1000;
    room_enter(300, 0); room_enter(300, 1);
    room_leave_list(300, 100); room_leave_list(300, 200);
    if (g_room.used != 300) return 1;
    pthread_create(&t, NULL, large, NULL);
    usleep(200000); if (in) return 2;                 // two lists wait
    room_list_gone(100);
    usleep(200000); if (in) return 3;                 // one does
    room_list_gone(200);
    pthread_join(t, NULL);
    if (g_room.used || g_room.lists || g_room.busy) return 4;
    room_enter(5000, 3);                              // alone, it goes ahead however much it takes
    return 0;
}""")
    subprocess.run(["cc", "-O1", "-w", f"-I{FAST}", str(source), "-o", str(tmp_path / "room"), "-lpthread"], check=True, capture_output=True)
    assert subprocess.run([str(tmp_path / "room")], timeout=60).returncode == 0
