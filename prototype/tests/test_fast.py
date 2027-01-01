"""The fast engine in fast/fast.c must give back exactly what it was given, on every path it has.

It is built once for the session. The test is skipped if libsais hasn't been fetched (fast/fetch.sh)
or the C compiler or libzstd is missing.
"""

import ast
import base64
import bz2
import lzma
import math
import io
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import zipfile
import textwrap
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

FAST = Path(__file__).resolve().parent.parent / "fast"
sys.path.insert(0, str(FAST))
import forge  # noqa: E402


def build(out, *flags, source=FAST / "fast.c"):
    if not (FAST / "lib/libsais/src/libsais.c").exists() or not shutil.which("cc"):
        pytest.skip("libsais not fetched (fast/fetch.sh) or no C compiler")
    cmd = ["cc", "-O2", *flags, "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{FAST}/lib/libsais/include",
           "-Wno-unknown-pragmas", str(source), str(FAST / "lib/libsais/src/libsais.c"), "-o", str(out),
           "-lzstd", "-lm"]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode and "zstd" in built.stderr:
        pytest.skip("libzstd is missing: " + built.stderr[-500:])
    assert not built.returncode, "could not build the fast engine: " + built.stderr[-1500:]        # this was skipped once, so that a test which never ran looked fine
    return out


@pytest.fixture(scope="session")
def binary(tmp_path_factory):
    return build(tmp_path_factory.mktemp("fast") / "fast", "-march=native")


@pytest.fixture(scope="session", params=["halves", "plain"])
def other_binary(request, tmp_path_factory):
    """For an older processor, once with vectors of half the length, and once without the vector code and without fused multiply-add: both must round and choose alike."""
    return build(tmp_path_factory.mktemp(request.param) / "fast", "-march=x86-64-v3", *(["-ffp-contract=off", "-DDC_PLAIN"] if request.param == "plain" else []))


@pytest.fixture(scope="session")
def tight_binary(tmp_path_factory):
    """Every buffer for coded data begins with next to nothing, so each has to get longer, and whoever keeps to its old place reads what was freed."""
    return build(tmp_path_factory.mktemp("tight") / "fast", "-march=native", "-DCODER_SMALL")


@pytest.fixture(scope="session")
def parted_binary(tmp_path_factory):
    """Codes even short data in many parts, which go on from copies of the predictor."""
    return build(tmp_path_factory.mktemp("parted") / "fast", "-march=native", "-DLN_SPLIT=20000", "-DLN_PART=8192", "-DGRID_LEAST=600", "-DCS_BAND=9000")


@pytest.fixture(scope="session")
def cutting_binary(tmp_path_factory):
    """Cuts blocks of 24 KB on, for next to nothing, where the packer would do so from 3 MB on and to save 64 KB."""
    return build(tmp_path_factory.mktemp("cutting") / "fast", "-march=native", "-DCU_EACH=(24<<10)", "-DCU_SURE=200")


def test_the_sorting_library_keeps_to_its_memory(tmp_path):
    """Version 2.9.1 didn't, for 4 of these texts, and so the packer broke off about once in 200 runs on one file."""
    if not (FAST / "lib/libsais/src/libsais.c").exists() or not shutil.which("cc"):
        pytest.skip("libsais not fetched (fast/fetch.sh) or no C compiler")
    subprocess.run(["cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-w", f"-I{FAST}/lib/libsais/include", f"-I{FAST}/lib/libsais/src",
                    str(Path(__file__).with_name("sorting.c")), "-o", str(tmp_path / "sorting")], check=True)
    sorted_ = subprocess.run([tmp_path / "sorting", "1", "130", "200", "7", "7", "8"], capture_output=True, text=True, timeout=600)
    assert sorted_.stdout.splitlines()[-1] == "0 wrong, 0 bytes outside"


def test_sorted_data_comes_back_at_any_address(tmp_path):
    """The sorting library writes two bytes at a time. Where a piece of a block began at an odd address, that was undefined behavior, though harmless on x86. Found by the port to Rattle."""
    (tmp_path / "odd.c").write_text("""#define main fast_main
#include "fast.c"
#undef main
int main(void) {
    bwtcm_tables();
    uint8_t in[5000], out[5004];
    for (int n = 0; n <= 5000; n += n < 40 ? 1 : 827) for (int at = 0; at < 4; at++) {
        for (int i = 0; i < n; i++) in[i] = (uint8_t)("abcab"[(i * 7 + i / 13) % 5] + (i % 97 == 0));
        memset(out, 0xC3, sizeof out);
        Buf b = {0}; Rd r = {0};
        bwt_encode_raw(in, n, &b);
        r.p = b.p; r.n = b.n;
        bwt_decode_raw(&r, out + at, n);
        if (memcmp(in, out + at, (size_t)n) || out[at + n] != 0xC3 || (at && out[at - 1] != 0xC3)) { printf("%d bytes at %d are wrong\\n", n, at); return 1; }
        free(b.p);
    }
    puts("all came back");
    return 0;
}
""")
    build(tmp_path / "odd", "-march=native", "-w", f"-I{FAST}", "-fsanitize=alignment", "-fno-sanitize-recover=all", source=tmp_path / "odd.c")
    r = subprocess.run([tmp_path / "odd"], capture_output=True, text=True, timeout=120)
    assert r.stdout == "all came back\n", (r.stdout, r.stderr[-500:])


@pytest.mark.parametrize("how", [["-march=native"], ["-march=x86-64-v3"], ["-march=x86-64-v3", "-DDC_PLAIN", "-ffp-contract=off"], ["-march=native", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]],
                         ids=["whole", "halves", "plain", "sanitized"])
def test_second_opinions(tmp_path, how):
    """Of 2 KB to 128 KB, another list of contexts learns the same data and has a say. Both sides have to know the same after that, of the list that codes, and at each length around these two."""
    build(tmp_path / "parts", "-w", f"-I{FAST}", *how, source=Path(__file__).with_name("parts.c"))
    r = subprocess.run([tmp_path / "parts", "opinions", "24" if "sanitize" in "".join(how) else "60"], capture_output=True, text=True, timeout=1500, env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0"))
    m = re.fullmatch(r"(\d+) pieces, (\d+) with a second opinion, 0 lost, 0 tables differ, (\d+) of 1000 bytes with it", r.stdout.strip())
    assert m and not r.returncode, (r.stdout, r.stderr[-900:])
    assert int(m[2]) > int(m[1]) // 2 and int(m[3]) < 1000, r.stdout


@pytest.mark.parametrize("name", ["words", "records"])
def test_short_data_gets_a_second_opinion(binary, other_binary, tmp_path, name):
    """It is asked for when all of a file is packed, not only in the tests of its own. It has to save something there, and each version of the engine restores what the others packed."""
    g = random.Random(5)
    words = ["".join(g.choice("etaoinshrdlu") for _ in range(g.randint(2, 9))) for _ in range(900)]
    data = (" ".join(g.choice(words[: 1 + g.randrange(900)]) + g.choice(["", "", "", ",", ".\n"]) for _ in range(9000)).encode() if name == "words"
            else b"".join(struct.pack("<HBBIHh", i * 3 & 65535, g.choice((1, 2, 7)), i % 5, 70000 + g.randrange(300) * 4, g.randrange(50), g.randrange(-9, 9)) for i in range(5000)))
    alone = build(tmp_path / "alone", "-march=native", "-DOP_BYTES=0")
    assert packed_size(binary, tmp_path, data) < packed_size(alone, tmp_path, data)
    for one, other in ((binary, other_binary), (other_binary, binary)):
        (tmp_path / "in").write_bytes(data)
        subprocess.run([one, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True)
        subprocess.run([other, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True)
        assert (tmp_path / "back").read_bytes() == data


def test_both_sides_know_the_same_when_threads_go_on(tmp_path):
    """Each thread goes on from what the first part of long data has taught. The packer learned the last byte of that part a little later than the one who restores, after a table of matches
    had been copied to a larger one. So the two tables differed in a few places, and 3 of 1,000 pieces over 2 MB couldn't be restored. The port to Rattle found it.
    What the packer finds out and then doesn't use has to be gone as well: later it left behind what ends a row, where it had decided against the numbers near to the last ones.
    The two lists of contexts for pictures weren't tried here at first."""
    if not (FAST / "lib/libsais/src/libsais.c").exists() or not shutil.which("cc"):
        pytest.skip("libsais not fetched (fast/fetch.sh) or no C compiler")
    subprocess.run(["cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-w", f"-I{FAST}", f"-I{FAST}/lib/libsais/include", str(Path(__file__).with_name("parts.c")),
                    str(FAST / "lib/libsais/src/libsais.c"), "-o", str(tmp_path / "parts"), "-lzstd", "-lm"], check=True)
    compared = subprocess.run([tmp_path / "parts", "40"], capture_output=True, text=True, timeout=600)
    on, last = compared.stdout.splitlines()[-2:]
    assert last == "420 pieces, 0 lost, 0 tables differ", compared.stdout
    assert min(int(x) for x in re.findall(r" (\d+)(?:,|$)", on)) > 0, on         # each part that a text can switch on was


def test_threads_judge_a_damaged_file_alike(binary, tmp_path):
    """A sorted block told where 17 places of the text stand. If one after the first was wrong, some numbers of threads didn't see it and others did, so a check with 16 could pass for a
    file that 2 can't restore. Now it tells the one place that is needed. Found while sorting was ported to Rattle."""
    r = random.Random(1)
    words = [bytes(32 + r.randrange(200) for _ in range(1 + r.randrange(7))) for _ in range(7)]
    (tmp_path / "in").write_bytes(b"".join(r.choice(words) for _ in range(400_000))[:1_300_000])
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=120)
    packed = (tmp_path / "packed").read_bytes()
    assert packed[11:13] == b"\4\0", "this data was to be sorted"
    for at in range(11, 41, 2):
        (tmp_path / "damaged").write_bytes(packed[:at] + bytes([packed[at] ^ 1]) + packed[at + 1:])
        ends = [subprocess.run([binary, "d", tmp_path / "damaged", tmp_path / "out"], capture_output=True, timeout=120, env={**os.environ, "OMP_NUM_THREADS": str(threads)}).returncode
                for threads in (1, 2, 3, 8)]
        assert ends == [1] * 4, (at, ends)


def molecules(n: int) -> bytes:
    """Text with tables of numbers in it, as chemical files have them."""
    r = random.Random(5)
    out, size = [], 0
    while size < n:
        atoms = r.randrange(12, 60)
        part = [f"{len(out) + 1}\n  made-up 0{r.randrange(10**7):07d}2D\n\n{atoms:3d}{atoms:3d}  0  0  0  0  0  0  0  0999 V2000\n"]
        part += [f"{r.gauss(4, 2):10.4f}{r.gauss(0, 2):10.4f}    0.0000 {r.choice('CCCCCHHHHNOS')}   0  0  0  0  0  0  0  0  0  0  0  0\n" for _ in range(atoms)]
        part += [f"{a:3d}{r.randrange(1, atoms + 1):3d}{r.choice((1, 1, 1, 2)):3d}  0  0  0  0\n" for a in range(1, atoms + 1)]
        part.append(f"M  END\n> <NUMBER>\n{r.randrange(10**6)}\n\n> <WEIGHT>\n{r.uniform(100, 600):.3f}\n\n$$$$\n")
        out.append("".join(part))
        size += len(out[-1])
    return "".join(out).encode()[:n]


def noise_with(repeats: list[tuple[int, int, int]], n: int) -> bytes:
    """n bytes of noise. Each (at, length, back) is a stretch that repeats what was so far back."""
    out = bytearray(random.Random(11).randbytes(n))
    for at, length, back in repeats:
        for i in range(at, min(n, at + length)):
            out[i] = out[i - back]
    return bytes(out)


def test_finds_that_are_thrown_away_take_no_time(binary, tmp_path):
    """Path 24: codes that end behind the next table are the rest of the tables. For each of up to 300 such finds in a row, the steps were searched for in 128 KB before it was thrown away: 14 s for this 1.1 MB. Found by the forge."""
    data = forge.make(6100, 286, "copied")
    assert zlib.crc32(data) == 3409210218, "the forge gives another file now, so this one has to be found anew"
    (tmp_path / "in").write_bytes(data)
    ask = "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, capture_output=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime)"
    took = subprocess.run([sys.executable, "-c", ask, binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout
    assert float(took) < 5
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=120)
    assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("step, folded, most", [(8, False, 0.54), (20, False, 0.72), (8, True, 0.55), (20, True, 0.72)])
@pytest.mark.parametrize("n", [50_000, 1_000_000])
def test_signals_through_all_values(binary, tmp_path, step, folded, most, n):
    """A signal that wanders through all values has each as often as the others, and holds no repeats. So it passed for noise and was stored, though each byte is near the one before."""
    walk = np.cumsum(np.random.default_rng(step).integers(-step, step + 1, n))
    if folded: walk = np.where(walk % 510 > 254, 509 - walk % 510, walk % 510)
    data = walk.astype(np.uint8).tobytes()
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=120)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=120)
    assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "packed").stat().st_size < n * (most if n > 100_000 else most + 0.05)


def test_little_that_holds_much_takes_no_time(binary, tmp_path):
    """Path 28: a few hundred bytes of bzip2 may hold 180 MB. To pack all of that took 16 s, and could only save those bytes. Here it was 8 s."""
    data = np.random.default_rng(3).bytes(250_000) + b"".join(bz2.compress(bytes([k]) * 40_000_000) + b"between" for k in range(4)) + np.random.default_rng(4).bytes(250_000)
    (tmp_path / "in").write_bytes(data)
    ask = "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, capture_output=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime)"
    took = subprocess.run([sys.executable, "-c", ask, binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout
    assert float(took) < 3
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=120)
    assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("repeats, n", [
    ([], 200_000), ([(150_000, 900, 149_000)], 200_000), ([(150_000, 900, 1)], 200_000), ([(70_000 + 500 * k, 20, 7_000) for k in range(200)], 200_000),
    ([(199_000, 1_000, 199_000)], 200_000), ([(40_000, 40_000, 40_000), (80_000, 60_000, 3)], 200_000), ([(900_000 + 1000 * k, 300, 899_999 - 31 * k) for k in range(90)], 1_000_000),
])
def test_repeats_in_noise(binary, tmp_path, repeats, n):
    """Path 1: what is noise but for its repeats, such as files that are packed already, is stored without them. It takes a few bytes to tell of each."""
    data = noise_with(repeats, n)
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == data
    assert packed.stat().st_size <= n - sum(length for _, length, _ in repeats) + 7 * len(repeats) + 40


def test_a_file_far_longer_than_its_data_is_not_read(binary, tmp_path):
    """What doesn't get smaller is stored, so a packed file is hardly longer than its data. One that says otherwise was read whole before it was looked at: this one has 2 GB."""
    with open(tmp_path / "packed", "wb") as f:
        f.write(b"FST5" + bytes([100]) + bytes(5))
        f.truncate(2 << 30)
    r = subprocess.run(["bash", "-c", 'ulimit -v 1000000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "not a stream of ours" in r.stderr and not (tmp_path / "out").exists(), r


def test_long_text_is_packed_the_same_way_every_time(binary, tmp_path):
    """Long text is tried in windows on several threads. Helper threads didn't know what the main one knew of the data, so it was chance which way won: this text
    took 539,692 bytes or 624,452, and one real file 877,976 or 1,105,830."""
    data = molecules(9_000_000)
    (tmp_path / "in").write_bytes(data)
    env, seen = dict(os.environ, OMP_NUM_THREADS="8"), set()
    for _ in range(8):
        subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "packed")], check=True, capture_output=True, timeout=120, env=env)
        seen.add((tmp_path / "packed").read_bytes())
    assert len(seen) == 1
    subprocess.run([str(binary), "d", str(tmp_path / "packed"), str(tmp_path / "back")], check=True, capture_output=True, timeout=120, env=env)
    assert (tmp_path / "back").read_bytes() == data


def text(n: int) -> bytes:
    rng = random.Random(7)
    words = ["the", "of", "and", "compression", "engine", "record", "Grid", "value", "x86", "data"]
    out = []
    while sum(map(len, out)) < n:
        out.append(" ".join(rng.choice(words) for _ in range(rng.randint(3, 12))) + ".\n")
    return "".join(out).encode()[:n]


def csv_numbers(rows: int) -> bytes:
    rng = random.Random(3)
    lines, t, p = ['"time","p (mbar)","T (degC)","rh (%)","m**3"'], 0, 990.0
    for i in range(rows):
        t += 10
        p += rng.gauss(0, 0.05)
        temp = 5 + 10 * math.sin(i / 50) + rng.gauss(0, 0.2)
        lines.append(f"01.01.2009 {t // 3600 % 24:02d}:{t // 60 % 60:02d}:00,{p:.2f},{temp:.2f},{rng.randint(20, 100)},"
                     f"{-0.0 if i % 97 == 0 else rng.random():.3f}")
    lines.append("a line without numbers, and 1.2.3, -0, 007, 12345678901234")
    return "\n".join(lines).encode()


def trips(rows: int) -> bytes:
    """A table whose total is a sum of three columns, and whose rate is a ratio of two."""
    rng = random.Random(5)
    out, miles = ["miles,minutes,fare,tip,tolls,total,rate"], 3.0
    for _ in range(rows):
        miles = abs(miles + rng.gauss(0, 2)) + 0.3
        minutes, fare = miles * rng.uniform(2, 6) + 3, 2.5 + 2.7 * miles + rng.uniform(0, 4)
        tip, tolls = rng.choice([0, 0, rng.uniform(1, 9)]), rng.choice([0, 0, 0, 5.76])
        out.append(f"{miles:.2f},{minutes:.1f},{fare:.2f},{tip:.2f},{tolls:.2f},{round(fare, 2) + round(tip, 2) + round(tolls, 2):.2f},{fare / minutes:.4f}")
    return "\n".join(out).encode()


def orders(rows: int, quoted: bool = False) -> bytes:
    """A table in which the customer's number settles four other columns, among numbers that nothing settles. As text, or as JSON on one line."""
    rng = random.Random(6)
    word = lambda k: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(k)).title()
    known = {rng.randint(10000, 99999): (word(6), word(9), f"{word(5)} Street {rng.randint(1, 200)}", word(7)) for _ in range(400)}
    out = []
    for i in range(rows):
        key = rng.choice(list(known))
        name, family, street, town = known[key]
        if quoted:
            out.append(f'{{"no":{i},"customer":{key},"sum":{rng.randint(100, 99999)},"name":"{name}","code":{rng.randint(100, 999)},"family":"{family}","street":"{street}","n":{rng.randint(0, 99)},"town":"{town}"}}')
        else:
            out.append(f"{i},{key},{rng.randint(100, 99999)},{name},{rng.randint(100, 999)},{family},{street},{rng.randint(0, 99)},{town}")
    return ("[" + ",".join(out) + "]" if quoted else "\n".join(out)).encode()


def nations(count: int, years: int) -> bytes:
    """Smooth series, one country after another: a line through the last values nearly gives the next."""
    rng = random.Random(8)
    out = []
    for k in range(count):
        people, growth = rng.uniform(1e5, 1e8), rng.uniform(0, 0.03)
        for y in range(years):
            growth += rng.gauss(0, 0.0004)
            people *= 1 + growth
            out.append(f"Country {k},C{k:03d},{1960 + y},{people:.0f}")
    return "\n".join(out).encode()


def flags(rows: int, kinds: int) -> bytes:
    """Two numbers, and a category spread over columns of 0 and 1: by its bytes this is as smooth as a picture."""
    rng = random.Random(11)
    high, kind, out = 2500, 0, []
    for _ in range(rows):
        high = max(0, high + round(rng.gauss(0, 10)))
        kind = rng.randrange(kinds)
        out.append(";".join(map(str, [high, rng.randrange(360)] + [int(kind == j) for j in range(kinds)])))
    return "\n".join(out).encode()


def even_rows(rows: int) -> bytes:
    """Numbers in rows of about the same length, like text wrapped to a width."""
    rng = random.Random(12)
    walks, out = [1500, 2700, 400, 3100, 4300], []
    for _ in range(rows):
        walks = [max(0, w + round(rng.gauss(0, s))) for w, s in zip(walks, (3, 10, 1, 40, 10))]
        out.append(" ".join(map(str, [*walks, rng.randrange(5), rng.randrange(5), walks[0] + walks[2], rng.randrange(360)])))
    return "\n".join(out).encode()


def sine16(n: int) -> bytes:
    return struct.pack(f"<{n}h", *(round(9000 * math.sin(i * 0.01) + 3000 * math.sin(i * 0.137)) for i in range(n)))


def channels32(n: int, c: int) -> bytes:
    rng = np.random.default_rng(5)
    base = np.cumsum(rng.normal(0, 30, n)).astype(np.int64)
    cols = [base * (k + 1) // 2 + rng.integers(-20, 20, n) for k in range(c)]
    return np.stack(cols, 1).astype("<i4").tobytes()


def image_rgb(w: int, h: int) -> bytes:
    """Smooth shapes and a little noise, like a photograph."""
    rng = np.random.default_rng(4)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    base = 100 + 60 * np.sin(x / 37) * np.cos(y / 23) + 0.2 * x
    rgb = np.stack([base, base * 0.8 + 30 * np.sin(y / 11), 255 - base], axis=-1) + rng.normal(0, 2, (h, w, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8).tobytes()


def decimals(n: int, size: int) -> bytes:
    rng = random.Random(11)
    v = [round(1000 + i * 0.01 + rng.gauss(0, 0.5), 2) for i in range(n)]
    for i in rng.sample(range(n), n // 200):
        v[i] = rng.choice([float("nan"), -0.0, math.pi * i, 1e300 if size == 8 else 1e30, float("inf"), 0.1 + 0.2])
    return struct.pack(f"<{n}{'d' if size == 8 else 'f'}", *v) + b"tail"


def records(n: int) -> bytes:
    rng = random.Random(2)
    out = bytearray()
    for i in range(n):
        out += struct.pack("<HIB", i % 65536, 100000 + i * 3, rng.randint(0, 3)) + b"REC"
    return bytes(out)


def star_records(n: int) -> bytes:
    """Records of 28 bytes, like a star catalog: two doubles whose low bytes are noise, then small
    fields that change slowly."""
    rng = random.Random(6)
    out, ra, dec, mag = bytearray(), 0.0, 0.3, 500
    for i in range(n):
        ra += rng.random() * 1e-4
        dec += rng.gauss(0, 1e-3)
        mag = max(0, min(1500, mag + rng.randint(-40, 40)))
        out += struct.pack("<ddHHfI", ra, dec, mag, i % 7, round(rng.gauss(0, 0.01), 3), 0x2524 + (i % 3))
    return bytes(out)


def byte_runs(n: int) -> bytes:
    """Runs of every byte value, in an order that repeats with changes: many symbols, high ranks."""
    rng = random.Random(5)
    order = list(range(256))
    out = bytearray()
    while len(out) < n:
        if rng.random() < 0.3:
            i, j = rng.randrange(256), rng.randrange(256)
            order[i], order[j] = order[j], order[i]
        for b in order[: rng.randint(1, 256)]:
            out += bytes([b]) * rng.choice((1, 1, 2, 3, 70))
    return bytes(out[:n])


CASES = {
    "empty": b"",
    "one byte": b"x",
    "small": b"abcabcabc" * 50,
    "text": text(300_000),
    "csv numbers": csv_numbers(6000),
    "audio-like": sine16(200_000),
    "related channels": channels32(20_000, 6),
    "rgb image": image_rgb(400, 300),
    "float64 decimals": decimals(60_000, 8),
    "float32 decimals": decimals(60_000, 4),
    "records": records(40_000),
    "star records": star_records(30_000),
    "random": random.Random(9).randbytes(200_000),
    "random, twice": random.Random(8).randbytes(150_000) * 2,
    "one value": b"\0" * 100_000,
    "every byte in runs": byte_runs(300_000),
}


# ---------------------------------------------------------------- data with a hidden origin
# Each of these was made by a process that the engine finds and undoes. The second number is the most
# that the packed size may be, as a part of the data: without the undoing it would be far more.
def hidden_colors(w: int, h: int) -> bytes:
    """RGB rounded from whole numbers of luma and chroma, with some pixels clipped."""
    rng = np.random.default_rng(12)
    y, x = np.mgrid[0:h, 0:w].astype(float)
    luma = np.round(120 + 70 * np.sin(x / 41) * np.cos(y / 29) + rng.normal(0, 2, (h, w)))
    cb = np.round(20 * np.sin(x / 60 + y / 90) + rng.normal(0, 0.7, (h, w)))
    cr = np.round(25 * np.cos(x / 80 - y / 70) + rng.normal(0, 0.7, (h, w)))
    rgb = np.stack([luma + 1.402 * cr, luma - 0.344136 * cb - 0.714136 * cr, luma + 1.772 * cb], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8).tobytes()


def hidden_spectra(blocks: int) -> bytes:
    """Sound made of overlapping blocks, each the transform of whole numbers times a smooth curve."""
    m = 1024
    rng = np.random.default_rng(13)
    n, k = np.arange(m), np.arange(m)
    window = np.sin(np.pi / 2 * np.sin(np.pi * (n + 0.5) / (2 * m)) ** 2)
    level = np.interp(k, [0, 100, 500, 1024], [115, 100, 88, 82]).astype(int)
    step = 32768 * np.sqrt(m / 2) * 10 ** (7 * (level - 255) / 256)
    basis = np.sqrt(2 / m) * np.cos(np.pi / m * np.outer(n + 0.5, k + 0.5))
    out = np.zeros((blocks + 1) * m)
    for b in range(blocks):
        q = np.round(rng.laplace(0, np.where(k < 500, 2.5 * np.exp(-k / 200), 0)))
        v = basis @ (q * step)
        half = m // 2
        rising = np.concatenate([v[half:], -v[: half - 1 : -1]])
        falling = np.concatenate([-v[half - 1 :: -1], -v[:half]])
        out[b * m : (b + 1) * m] += rising * window
        out[(b + 1) * m : (b + 2) * m] += falling * window[::-1]
    return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()


def computed_columns(rows: int) -> bytes:
    """Two measured columns and three that were computed from them, as 32-bit floats of two places."""
    rng = np.random.default_rng(14)
    a = np.round(10 + 8 * np.sin(np.arange(rows) / 300) + np.cumsum(rng.normal(0, 0.05, rows)), 2)
    b = np.round(60 + 20 * np.cos(np.arange(rows) / 170) + rng.normal(0, 1.5, rows), 2)
    c = np.round(6.1 * np.exp(0.06 * a), 2)
    d = np.round(c * b / 100, 2)
    return np.stack([a, b, c, d, np.round(c - d, 2)], 1).astype("<f4").tobytes()


def with_gaps(n: int) -> bytes:
    """Three sensors of few steps, scaled up: most values never occur."""
    rng = np.random.default_rng(15)
    raw = np.cumsum(np.round(rng.normal(0, 60, (n, 3))).astype(int), 0) % [1500, 1700, 1900]
    return np.round(raw * 137.37).astype("<i4").tobytes()


def rounded_twice(form: str, steps: int = 200) -> bytes:
    """Temperatures on a grid of 30 by 50, read in tenths of a degree. Stored in hundredths, cut off; or as floats, from Kelvin."""
    rng = np.random.default_rng(16)
    y, x = np.mgrid[0:30, 0:50]
    t = np.arange(steps)[:, None, None]
    warm = 280 + 12 * np.sin(x / 9 + t / 20) + 8 * np.cos(y / 5 - t / 31) + rng.normal(0, 0.4, (steps, 30, 50))
    if form[1] == "f":
        return b"units: degC" + (np.round(warm, 1) - 273.15).astype(form).tobytes()
    return b"units: degK, scale 0.01 " * 60 + np.floor(np.round(warm, 1).astype(np.float32) * np.float32(100)).astype(form).tobytes() + b"the end" * 30


def deflate(data: bytes, level: int, wbits: int = -15, mem: int = 8, strategy: int = 0, flush: int = 0) -> bytes:
    c = zlib.compressobj(level, zlib.DEFLATED, wbits, mem, strategy)
    if not flush:
        return c.compress(data) + c.flush()
    return b"".join(c.compress(data[i : i + flush]) + c.flush(zlib.Z_SYNC_FLUSH) for i in range(0, len(data), flush)) + c.flush()


def archive(levels, **how) -> bytes:
    """Files deflated one by one, with a little between them."""
    out = bytearray(b"not a known header")
    for i, level in enumerate(levels):
        body = CASES["text"][i * 9000 : i * 9000 + 30_000 + 1000 * i] + CASES["csv numbers"][i * 5000 : i * 5000 + 20_000]
        out += b"name%03d" % i + struct.pack("<I", len(body)) + deflate(body, level, **how) + struct.pack("<I", zlib.crc32(body))
    return bytes(out)


def drawing(rows: int, wide: int, deep: int, grain: float = 1.5, seed: int = 5) -> np.ndarray:
    """A picture: a sky with some grain, and boxes of one color. Each row holds `wide` pixels of `deep` bytes."""
    g = np.random.default_rng(seed)
    y, x, c = np.mgrid[0:rows, 0:wide, 0:deep]
    px = 90 + 60 * np.sin(y / 70 + c) + 40 * np.cos(x / 90 - c) + g.normal(0, grain, (rows, wide, deep))
    for _ in range(12):
        top, left = int(g.integers(0, rows)), int(g.integers(0, wide))
        px[top : top + rows // 5, left : left + wide // 6] = g.integers(0, 256, deep)
    return np.clip(px, 0, 255).astype(np.uint8).reshape(rows, wide * deep)


def as_differences(px: np.ndarray, deep: int, ways) -> bytes:
    """Rows as PNG and others store them: a byte that says which way, then each byte less what that way expects."""
    v = px.astype(int)
    left, above, corner = np.zeros_like(v), np.zeros_like(v), np.zeros_like(v)
    left[:, deep:], above[1:], corner[1:, deep:] = v[:, :-deep], v[:-1], v[:-1, :-deep]
    p = left + above - corner
    a, b, c = abs(p - left), abs(p - above), abs(p - corner)
    nearest = np.where((a <= b) & (a <= c), left, np.where(b <= c, above, corner))
    expected = [np.zeros_like(v), left, above, (left + above) // 2, nearest]
    return b"".join(bytes([w]) + ((v[i] - expected[w][i]) & 255).astype(np.uint8).tobytes() for i, w in enumerate(ways[i % len(ways)] for i in range(len(v))))


def in_pieces(stream: bytes, sizes, mark: bytes = b"DATA", between: int = 8) -> bytes:
    """A stream cut up, with the same four bytes before each piece, and a length and a checksum or the like between them."""
    out, at, k = bytearray(b"some header that says nothing"), 0, 0
    while at < len(stream):
        piece = stream[at : at + sizes[k % len(sizes)]]
        out += struct.pack(">I", len(piece)) + mark + piece + struct.pack(">I", zlib.crc32(mark + piece)) if between == 8 else mark + piece + bytes(between)
        at, k = at + len(piece), k + 1
    return bytes(out) + b"the end of it"


def pictures() -> bytes:
    rng = np.random.default_rng(16)
    out = bytearray()
    for i, (block, fresh, spare) in enumerate([(255, 3839, False), (254, 3837, True), (255, 100, False), (200, 10**9, True)]):
        y, x = np.mgrid[0:120, 0:200]
        px = ((x // 9 + y // 7 + rng.integers(0, 2, x.shape)) % 40).astype(np.uint8).tobytes()
        out += b"picture %d," % i + forge.lzw(px, 6 + i % 3, block, fresh, spare) + b";"
    return bytes(out)


def solids(n: int, seed: int = 5) -> bytes:
    """Like a file of a drawing program: all coordinates are new, but each kind of line names them again after the same number of words."""
    rng, out = random.Random(seed), []
    for _ in range(n):
        a, b, c, d = (f"{rng.randrange(100)}.{rng.randrange(100_000):05d}" for _ in range(4))
        out.append((f"POINT({a},{b},{c}) LINE({b},{a},{c}) END({c},{b})\n", f"ARC({a},{d}) FACE({d},{a},{b},{b},{d})\n", f"EDGE({a},{b}) LOOP({a};{b};{c};{a}) SIDE({c})\n",
                    f"PLANE({d}) AXIS({c},{d},{a}) TURN({a},{c})\n")[rng.randrange(4)])
    return "".join(out).encode()


def relative_fields(n: int, mark: int, size: int, order: str) -> bytes:
    """Noise with fields that say how far away one of a few places is, each after the byte `mark`."""
    rng = random.Random(17)
    targets = [rng.randrange(n * 12) for _ in range(150)]
    out = bytearray()
    for _ in range(n):
        out += bytes(rng.choices(range(0x40, 0x60), k=rng.randint(3, 9)))
        out.append(mark)
        out += ((rng.choice(targets) - len(out)) % (1 << 8 * size)).to_bytes(size, order)
    return bytes(out)




class Pipe(io.RawIOBase):
    """What can't be gone back in: then an archive has the checksum and the lengths after the data."""

    def __init__(self):
        self.all = bytearray()

    def writable(self):
        return True

    def write(self, more):
        self.all += bytes(more)
        return len(more)


def zipped(files: int, after: bool = False, seed: int = 3, stored: float = 0.1) -> bytes:
    """An archive of small files, with their checksums and lengths before or after each, and all of them again at the end."""
    rng, out, text = random.Random(seed), Pipe() if after else io.BytesIO(), CASES["text"] + CASES["csv numbers"]
    with zipfile.ZipFile(out, "w") as z:
        for i in range(files):
            at = rng.randrange(len(text) - 4000)
            entry = zipfile.ZipInfo(rng.choice(["", "some/", "some/where/else/"]) + "name" * rng.randrange(1, 5) + str(i), (2026, 1 + i % 12, 3, i % 24, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED if rng.random() < stored else zipfile.ZIP_DEFLATED
            z.writestr(entry, text[at : at + rng.randrange(20, 4000)])
    return bytes(out.all) if after else out.getvalue()


CASES["archive"], CASES["archive, lengths after the data"], CASES["archive, three files"] = zipped(60), zipped(60, True), zipped(3, stored=0)
CASES["archive, cut off"], CASES["archive, twice"] = zipped(60)[:-2500], zipped(40) + zipped(40, True)
CASES["archive, wrong checksums"] = (lambda d: b"PK\1\2".join(e[:12] + b"\1\2\3\4" + e[16:] if i % 7 == 3 else e for i, e in enumerate(d.split(b"PK\1\2"))))(zipped(60))
CASES["archive, out of order"] = (lambda d: b"PK\3\4".join(d[:1] + d[1:][::-1]))(zipped(60, stored=0).split(b"PK\3\4"))
EVERY_WAY = (0, 1, 2, 3, 4, 4, 2, 1, 1, 3)
CASES["picture, packed"] = zlib.compress(as_differences(drawing(300, 400, 3), 3, EVERY_WAY), 6)
CASES["picture, in pieces"] = in_pieces(zlib.compress(as_differences(drawing(300, 400, 4), 4, (4,)), 9), [8192])
CASES["picture, in odd pieces"] = in_pieces(deflate(as_differences(drawing(260, 500, 1), 1, (1, 2)), 9, 15, 9, zlib.Z_FILTERED), [5000, 5000, 900, 7001])
CASES["picture, in pieces with little between"] = in_pieces(deflate(as_differences(drawing(200, 300, 3), 3, (3, 4)), 6), [4096], between=0)
CASES["picture, in pieces, cut off"] = in_pieces(zlib.compress(as_differences(drawing(300, 400, 3), 3, EVERY_WAY), 6), [8192])[:-30_000]
CASES["picture, in pieces, damaged"] = (lambda d: d[:90_000] + b"\xff\xff\xff" + d[90_003:])(CASES["picture, in pieces"])
CASES["picture, packed as runs"] = deflate(as_differences(drawing(300, 400, 3, 0), 3, (1, 4)), 6, 15, 8, zlib.Z_RLE)
CASES["picture, for its bytes alone"] = deflate(as_differences(drawing(150, 200, 3), 3, (4, 1)), 6, 15, 8, zlib.Z_HUFFMAN_ONLY)
CASES["picture, almost nothing in it"] = zlib.compress(as_differences(np.repeat(drawing(100, 40, 4, 0), 20, axis=0).repeat(8, axis=1), 4, (2, 2, 1)), 9)
CASES["pictures, several"] = b"".join(zlib.compress(as_differences(drawing(r, w, c, seed=r), c, EVERY_WAY), 6) + b"next" for r, w, c in ((120, 200, 3), (90, 200, 3), (100, 128, 4), (64, 300, 1)))
CASES["text in pieces"] = in_pieces(zlib.compress(CASES["text"] + CASES["csv numbers"], 6), [3000])
CASES["pieces of nothing"] = in_pieces(random.Random(8).randbytes(60_000), [4096])
def colored(rows: int, width: int, count: int, pix: int, empty: int = 0) -> np.ndarray:
    """A soft picture with some grain, in `count` steps that have colors of `pix` bytes in any order, or as numbers of 16 bits (pix = 0). The first rows may be empty."""
    g = np.random.default_rng(5)
    y, x = np.mgrid[:rows, :width]
    v = np.sin(x / 37 + np.sin(y / 23)) + np.cos(y / 31 - x / 90) + g.normal(0, 0.012, (rows, width))
    steps = ((v - v.min()) / (np.ptp(v) + 1e-9) * (count - 1)).astype(int)
    steps[:empty] = 0
    if not pix: return steps.astype("<u2")
    table = g.permutation(256)[:count, None].astype(np.uint8) if pix == 1 else g.integers(0, 256, (count, pix), dtype=np.uint8)
    if pix == 4: table[:, 3] = 255
    return table[steps].reshape(rows, -1)


def drawn(rows: int, width: int, pix: int, seed: int = 7) -> np.ndarray:
    """A window as programs draw it: a plain ground, boxes with borders, discs, and lines of text from an alphabet of 30 letters. The edges are soft. With pix = 1 each color is its number."""
    g = np.random.default_rng(seed)
    v = np.zeros((rows, width))
    y, x = np.mgrid[:rows, :width]
    letters = g.random((30, 9, 6)) * (g.random((30, 9, 6)) < 0.45)
    for _ in range(max(3, rows * width // 9000)):
        a, b, h, w = int(g.integers(0, rows)), int(g.integers(0, width)), int(g.integers(12, 90)), int(g.integers(30, 260))
        shade = int(g.integers(1, 6)) / 8
        v[a:a + h, b:b + w] = shade + 0.1
        v[a + 1:a + h - 1, b + 1:b + w - 1] = shade
        for top in range(a + 3, min(a + h, rows) - 12, 13):
            for left in range(b + 4, min(b + w, width) - 8, 7):
                if g.random() < 0.8: v[top:top + 9, left:left + 6] = np.maximum(shade, letters[int(g.integers(0, 30))])
    for _ in range(max(1, rows * width // 40000)):
        r, a, b = g.uniform(5, 40), g.uniform(0, rows), g.uniform(0, width)
        part = np.clip(r - np.hypot(y - a, x - b), 0, 1)
        v = v * (1 - part) + part * int(g.integers(1, 8)) / 8
    steps = np.clip(v * 255, 0, 255).astype(np.uint8)
    if pix == 1: return g.permutation(256).astype(np.uint8)[steps // 6]
    out = np.stack([steps, 255 - steps // 2, steps // 3 + 60, np.full_like(steps, 255)][:pix], axis=-1)
    return out.reshape(rows, -1)


def mixed_with(source: bytes, share: float, n: int = 150_000, seed: int = 3) -> bytes:
    """Stretches of a text, each followed by some bytes of noise and a number: no text any more, but best told by what tells of text."""
    r, out, at = random.Random(seed), bytearray(), 0
    while len(out) < n:
        k = r.randrange(200, 3000)
        out += source[at:at + k] + r.randbytes(int(k * share)) + bytes([0, r.randrange(256), 0, r.randrange(256)])
        at += k
    return bytes(out)


def end_and_block() -> bytes:
    """A block of bzip2 that ends on a whole byte, without what a stream begins with; the mark of a stream's end; and where its sum would be, the next block. The packer took the start of that for the sum."""
    end = bytes.fromhex("177245385090")
    for k in range(1, 400):
        packed = bz2.compress(b"What a stream of bzip2 ends with is no whole number of bytes long, mostly. " * 3 + bytes(range(k % 200)))
        if (at := packed.find(end)) > 0:
            return packed[4:at] + end + packed[4:at]
    raise AssertionError("no block ends on a whole byte")


def under_noise(pix: int) -> bytes:
    """Colors in rising order, but noise in the first 31 rows, which look like a header of 62 KB. That was longer than the windows on which the numbered colors are tried, and memory was written past its end."""
    steps, k = colored(700, 1000, 900, 0).astype(int), np.arange(900)
    steps[:31] = np.random.default_rng(3).integers(0, 900, (31, 1000))
    table = np.stack([k * 7 & 255, k >> 4 & 255, k >> 8] + [k * 0 + 255] * (pix == 4), 1).astype(np.uint8)
    return table[steps].tobytes()


def cosines(rows: int, across: int, kind: int = 0, every: int = 0, seed: int = 5, grain: float = 3, least: int = 3, fill: int = 1, lists: int = 2, cut: int = 0, draw=None, **how) -> bytes:
    """A picture as cameras store them: blocks of cosines, rounded to steps, in Huffman codes. `rows` and `across` count its groups of blocks."""
    group, draw = forge.GROUPS[kind], draw or drawing
    planes = [draw(8 * rows * (group[1] if k in (0, 3) else 1), 8 * across * (group[0] if k in (0, 3) else 1), 1, grain, seed + k).astype(float) for k in range(max(group[2]) + 1)]
    rough = np.add.outer(np.arange(8), np.arange(8)).ravel()[forge.ORDER]
    steps = np.array([least + 2 * rough, least + 1 + 4 * rough])
    blocks = forge.cosine_blocks(planes, group, steps)
    tables, codes = forge.cosine_codes(blocks[: len(blocks) - cut * len(group[2])], group, every, fill)
    return forge.with_tables(tables, codes, steps[:lists], **how)


def planned(ink: float = 20, copies: int = 1):
    """In place of drawing(): a plan with lines, frames and letters in two tones, of which a part comes `copies` times below itself."""
    def draw(rows: int, wide: int, deep: int, grain: float, seed: int) -> np.ndarray:
        letters = np.random.default_rng(9).random((20, 9, 6)) < 0.4
        part = rows // copies // 8 * 8
        return np.tile(np.clip(forge.plan(None, part, wide, 240, ink, letters, 0, seed), 0, 255).astype(np.uint8), (copies + 1, 1))[:rows]
    return draw


CASES["cosines"] = cosines(20, 24)
CASES["cosines, a plan"] = cosines(40, 50, 4, draw=planned())
CASES["cosines, a plan in colors"] = cosines(24, 36, 0, draw=planned(90))
CASES["cosines, a plan without its steps"] = cosines(40, 50, 4, draw=planned(), lists=0)
CASES["cosines, a plan with parts that come again"] = cosines(48, 50, 4, draw=planned(copies=4))
CASES["cosines, four colors"] = cosines(24, 30, 7)
CASES["cosines, four colors, two half as fine"] = cosines(16, 20, 8) + cosines(20, 24)      # the second one was missed too, since the first took all of the time there is for looking
CASES["cosines, four colors, one pair of tables"] = cosines(24, 30, 9)
CASES["cosines, a plan in four colors"] = cosines(24, 30, 8, draw=planned())
CASES["cosines, colors as fine"] = cosines(24, 30, 1)
CASES["cosines, colors half as wide"] = cosines(24, 30, 2, fill=0)
CASES["cosines, colors half as high"] = cosines(24, 30, 3, seed=6)
CASES["cosines, gray"] = b"some words before it" + cosines(40, 50, 4) + b"and after it"
CASES["cosines, one pair of tables"] = cosines(20, 24, 5) + cosines(20, 24, 6)
CASES["cosines, tables in another order"] = cosines(20, 24, in_turns=False, apart=0, between=b"")
CASES["cosines, with marks"] = cosines(20, 24, every=24) + cosines(12, 20, 1, every=7)
CASES["cosines, a mark after each group"] = cosines(12, 20, 1, every=1)
CASES["cosines, last row not full"] = cosines(20, 24, cut=11)
CASES["cosines, steps not there"] = cosines(20, 24, lists=0) + cosines(20, 24, lists=1, seed=8)
CASES["cosines, steps of one"] = cosines(10, 12, least=1, grain=30)
CASES["cosines, cut off"] = cosines(20, 24)[:-900]
CASES["cosines, damaged"] = (lambda d: d[:-3000] + b"\xff\xff\xff" + d[-2997:])(cosines(20, 24))
CASES["cosines, twice"] = cosines(20, 24) + b"the same again" + cosines(20, 24) + cosines(18, 24, seed=9)
CASES["cosines, in several bands"] = cosines(96, 60, 1, grain=9, least=1)
CASES["cosines, almost nothing in it"] = cosines(60, 60, grain=0, least=60)
CASES["cosines, very small"] = cosines(4, 4) + cosines(2, 5, 1)
CASES["cosines, in an archive"] = (lambda f: (lambda z: [z.writestr("a%d" % k, d, k % 2 * 8) for k, d in enumerate((cosines(20, 24), cosines(20, 30, 1), CASES["text"], cosines(9, 24)))] and z.close() or f.getvalue())(zipfile.ZipFile(f, "w")))(io.BytesIO())
CASES["cosines, two after the same tables"] = (lambda a, b, t: a + b[b.index(t) + len(t):])(*[cosines(20, 24, seed=s) for s in (5, 5)], b"\xff\xda\0\x0c\3\1\0\2\x11\3\x11\0\x3f\0")    # without the first, the rest looks like a picture again
CASES["cosines, tables of nothing"] = (b"\0\1\5" + bytes(13) + bytes(range(6)) + bytes(9)) * 3000
USUAL_PASSES = [(3, 0, 0, 1, 0), (0, 1, 5, 2, 0), (2, 1, 63, 1, 0), (1, 1, 63, 1, 0), (0, 6, 63, 2, 0), (0, 1, 63, 1, 1), (3, 0, 0, 0, 1), (2, 1, 63, 0, 1), (1, 1, 63, 0, 1), (0, 1, 63, 0, 1)]
APART = [(0, 0, 0, 1, 0), (1, 0, 0, 1, 0), (2, 0, 0, 1, 0), (0, 1, 63, 1, 0), (0, 1, 63, 0, 1), (0, 0, 0, 0, 1), (1, 0, 0, 0, 1), (2, 0, 0, 0, 1), (1, 1, 2, 0, 0), (1, 3, 63, 0, 0), (2, 1, 2, 0, 0), (2, 3, 63, 0, 0)]
def in_passes(rows: int, across: int, kind: int = 0, script=USUAL_PASSES, cut=(0, 0), seed: int = 5, grain: float = 3, least: int = 3, change=lambda b: b) -> bytes:
    """The same kind of picture, but stored in several passes: first a rough one, then more of it. See forge.cosine_passes."""
    group = forge.GROUPS[kind]
    planes = [drawing(8 * rows * (group[1] if not k else 1), 8 * across * (group[0] if not k else 1), 1, grain, seed + k).astype(float) for k in range(max(group[2]) + 1)]
    rough = np.add.outer(np.arange(8), np.arange(8)).ravel()[forge.ORDER]
    steps = np.array([least + 2 * rough, least + 1 + 4 * rough])
    colors = [p for p in script if p[0] in (3, *group[2])]
    lists = b"".join(b"\xff\xdb\0\x43" + bytes([i]) + bytes(s.astype(np.uint8)) for i, s in enumerate(steps))
    return lists + forge.cosine_passes(change(forge.cosine_blocks(planes, group, steps)), group, across, colors, cut)


CASES["cosines in passes"] = in_passes(20, 24)
CASES["cosines in passes, colors as fine"] = in_passes(24, 30, 1)
CASES["cosines in passes, last groups not full"] = in_passes(20, 24, cut=(1, 1)) + in_passes(20, 25, 2, cut=(1, 0), seed=6) + in_passes(21, 24, 3, cut=(0, 1), seed=7)
CASES["cosines in passes, gray"] = b"some words before it" + in_passes(40, 50, 4) + b"and after it"
CASES["cosines in passes, one table"] = in_passes(20, 24, 6) + in_passes(20, 24, 5)
CASES["cosines in passes, each color apart"] = in_passes(20, 24, script=APART) + in_passes(20, 25, script=APART, cut=(1, 1), seed=8) + in_passes(24, 30, 1, script=APART)
CASES["cosines in passes, starts that nearly fit"] = in_passes(40, 50, script=APART, seed=90) + in_passes(30, 40, 1, script=APART, seed=70)
CASES["cosines in passes, almost nothing in it"] = in_passes(50, 60, 1, grain=0, least=60)
CASES["cosines in passes, long runs of empty blocks"] = in_passes(190, 180, 4, grain=0, least=60, change=lambda b: b * (np.arange(len(b))[:, None] % 33_000 < 40))
CASES["cosines in passes, bits that wait"] = in_passes(24, 30, 1, least=2, grain=6, change=lambda b: b * 2)     # no number is 1, so nothing is new in the last passes
CASES["cosines in passes, numbers too large"] = in_passes(20, 24, change=lambda b: np.where(np.arange(64) == 1, np.sign(b) * 1500, b))
CASES["cosines in passes, cut off"] = in_passes(20, 24)[:-1500]
CASES["cosines in passes, damaged"] = (lambda d: d[:-3000] + b"\xff\xff\xff" + d[-2997:])(in_passes(20, 24))
CASES["cosines in passes, twice"] = in_passes(20, 24) + b"the same again" + in_passes(20, 24) + cosines(18, 24, seed=9)
CASES["cosines in passes, in several bands"] = in_passes(60, 60, 1, grain=9, least=1)
CASES["cosines in passes, very small"] = in_passes(6, 6) + in_passes(3, 12, 1)


def written(g, wide: int, high: int, lines: int = 0) -> np.ndarray:
    """A page of made-up letters as a scanner sees it: strokes 3 points thick, with rough edges. Without lines: one letter."""
    page = np.zeros((high, wide), bool)
    letters = [np.kron(g.random((5, 4)) < 0.5, np.ones((5, 4), bool)) for _ in range(20)]
    for y in range(4, high - 28, 36) if lines else [2]:
        for x in range(4, wide - 20, 20) if lines else [2]:
            if g.random() < 0.8:
                part = page[y:y + 25, x:x + 16]
                part |= letters[int(g.integers(0, 20))][:part.shape[0], :part.shape[1]]
    edge = page ^ np.roll(page, 1, 0) | page ^ np.roll(page, 1, 1)
    return page ^ (edge & (g.random(page.shape) < 0.15))


def as_bytes(bits: str) -> bytes:
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def scan_pages(count: int, wide: int, high: int, ahead: bool = False, packed: bool = True, end: bool = True, seed: int = 3, margin: int = 0) -> bytes:
    """A document with scanned pages, or with scanned letters if they are small, packed as a fax or not."""
    g, out = np.random.default_rng(seed), b"%PDF, or something like it\n"
    for k in range(count):
        points = written(g, wide + (0 if wide > 100 else int(g.integers(0, 30))), high, wide > 100)
        points = np.pad(points, ((0, 0), (0, margin)))
        data = as_bytes(forge.fax(points, ahead, end)) if packed else np.packbits(~points, axis=1).tobytes()
        out += b"%d 0 obj << /Length %d /Width %d /Height %d /K -1 >>\nstream\n" % (k + 7, len(data), points.shape[1], points.shape[0]) + data + b"\nendstream\nendobj\n"
    return out


CASES["fax"] = scan_pages(2, 600, 400)
CASES["fax, runs written at once"] = scan_pages(3, 500, 300, True)
CASES["fax, without a mark at the end"] = scan_pages(2, 600, 300, end=False)
CASES["fax, small"] = scan_pages(60, 20, 30) + scan_pages(60, 20, 30, True)
CASES["fax, cut off"] = scan_pages(2, 600, 400)[:-2000]
CASES["fax, damaged"] = (lambda d: d[:-2500] + b"\xff\xff\xff" + d[-2497:])(scan_pages(2, 600, 400))
CASES["fax, twice"] = scan_pages(1, 600, 400) * 2 + scan_pages(1, 600, 400, seed=9)
CASES["fax, wide runs"] = scan_pages(1, 9000, 40)
CASES["fax, of nothing"] = b"40 empty rows of 1200 and as many of 3 points\n" + as_bytes(forge.fax(np.zeros((40, 1200), bool))) + b"\nor of black ones, 40 of 1200\n" + as_bytes(forge.fax(np.ones((40, 1200), bool))) + b"\n" + scan_pages(1, 600, 200)
CASES["fax, strips without a word between them"] = b"rows of 600 points, in strips of 64:\n" + b"".join(as_bytes(forge.fax(written(np.random.default_rng(k), 600, 64, 1))) for k in range(9)) + b"\nthat was all\n"
CASES["fax, last byte filled with ones"] = (lambda d: b"600 by 400 points\n" + int(d + "1" * (-len(d) % 8), 2).to_bytes((len(d) + 7) // 8, "big") + b"\nthat was all\n")(forge.fax(written(np.random.default_rng(4), 600, 400, 1)))
CASES["rows of bits in text"] = scan_pages(200, 20, 30, packed=False)
CASES["rows of bits in text, and faxes"] = scan_pages(90, 20, 30, packed=False) + scan_pages(90, 20, 30)
CASES["rows of bits in text, within a stream"] = b"PK" + zlib.compress(scan_pages(200, 20, 30, packed=False), 6) + b"and more"
CASES["scanned, made up"] = forge.make(51, 134, "scanned")      # one of its faxes has a run of no length within a row, which nobody writes, and it came back without
CASES["relative fields"] = relative_fields(20_000, 0xC3, 4, "little")
CASES["relative fields, high byte first"] = relative_fields(20_000, 0x11, 4, "big")
CASES["words as far back as before"] = solids(2_000)
def spaced_lines(n: int) -> bytes:
    """Words with the space between them written as a number, the same all along a line."""
    rng = random.Random(18)
    words = ["".join(rng.choices("etaoinshrdlucmfw", k=rng.randint(2, 7))) for _ in range(2000)]
    out = []
    for i in range(n):
        gap = rng.randint(2000, 4800)
        out.append("[" + "".join(f"({rng.choice(words)}){-gap}" for _ in range(rng.randint(8, 16))) + "]TJ")
    return "\n".join(out).encode()


def number_table(n: int) -> bytes:
    """Rows of numbers that change little from one to the next, with -0, 007 and long ones among them."""
    rng = random.Random(19)
    x, y, out = 5000, 90000, []
    for i in range(n):
        x += rng.randint(-3, 3)
        y += rng.randint(-20, 20)
        odd = rng.choice(["-0", "007", "-0.00", "123456789012345", "1.2.3", "."]) if i % 50 == 0 else str(i % 7)
        out.append(f"{x // 100}.{x % 100:02d}  {y // 1000}.{y % 1000:03d} {odd}")
    return "\n".join(out).encode()


CASES["spaced lines"] = spaced_lines(3000)
CASES["number table"] = number_table(9000)
def chained(n: int, order: str, width: int, pad: int, seed: int = 20) -> bytes:
    """Records of a made-up format: a kind, the length, numbers, strings of few and of many values."""
    rng = random.Random(seed)
    names = [("".join(rng.choices("ABCDEFGHJKLMNP", k=rng.randint(4, 24)))).encode() for _ in range(60)]
    out = bytearray()
    for i in range(n):
        pick = rng.randrange(60)
        note = "".join(rng.choices("abcdefghij klm", k=rng.randint(3, 20))).encode()
        body = struct.pack("<IiHB", rng.getrandbits(32), math.floor(rng.randrange(50000) * 777.123 + 0.5), pick * 7, i % 5)
        body += bytes([len(names[pick])]) + names[pick] + bytes([len(note)]) + note
        kind = 0x51
        if i % 211 == 5:
            kind, body = 0x07, rng.randbytes(rng.randint(0, 40))
        rec = bytes([kind]) + len(body).to_bytes(width, order) + body
        out += rec + bytes(-len(rec) % pad)
    return bytes(out)


CASES["chained records"] = chained(8000, "big", 2, 4)
CASES["chained records, low byte first"] = chained(8000, "little", 3, 1)
CASES["chained records, cut"] = chained(4000, "little", 2, 2)[:-17]
CASES["chained records, damaged"] = (lambda d: d[:90_000] + b"\xff\xff\xff" + d[90_003:])(chained(4000, "big", 2, 1))
def prose(n: int, extra: bytes = b"", seed: int = 21) -> bytes:
    """Common words in every spelling, among names, digits and bytes that the codes are made of."""
    rng = random.Random(seed)
    known = b"the and that of to with was which when they could never people house before water little time".split()
    out = bytearray()
    while len(out) < n:
        w = rng.choice(known)
        k = rng.random()
        if k < 0.1:
            w = w.capitalize()
        elif k < 0.13:
            w = w.upper()
        elif k < 0.16:
            w = w[:1] + w[1:].title()
        elif k < 0.22:
            w = bytes(rng.choices(b"abcdefghijklmnopqrstuvwxyz", k=rng.randint(1, 40)))
        elif k < 0.25 and extra:
            w = bytes(rng.choices(extra, k=3))
        out += w + rng.choice([b" ", b" ", b" ", b", ", b".\n", b"", b"-", b"9"])
    return bytes(out[:n])


CASES["prose"] = prose(200_000)
CASES["prose with all high bytes"] = prose(200_000, bytes(range(128, 256)))
CASES["prose, short"] = prose(1_100)
CASES["prose, cut in a word"] = prose(50_000)[:-2] + b"Th"
def machine(n: int, seed: int = 22) -> bytes:
    """Instructions of a made-up machine: what follows depends on bytes at fixed distances, not on the last ones."""
    rng = random.Random(seed)
    out = bytearray()
    regs = [rng.randrange(8) for _ in range(4)]
    while len(out) < n:
        op = rng.choice([0x8B, 0x89, 0x03, 0x3B, 0xFF, 0xE9, 0x74])
        out.append(op)
        if op in (0x8B, 0x89, 0x03, 0x3B):
            regs = regs[1:] + [regs[0] if rng.random() < 0.7 else rng.randrange(8)]
            out.append(0x40 | regs[-1] << 3 | regs[1])
            out.append(4 * rng.randrange(12))
        elif op == 0xFF:
            out += bytes([0x15]) + struct.pack("<I", 0x401000 + 4 * int(rng.paretovariate(0.6)) % 4096)
        elif op == 0xE9:
            out += struct.pack("<i", rng.randrange(-3000, 3000))
        else:
            out.append(rng.randrange(2, 60))
    return bytes(out[:n])


def letters(n: int, values: bytes, seed: int = 23) -> bytes:
    """Few values, of which each leans on the two before it."""
    rng = random.Random(seed)
    lean = {(a, b): rng.choices(range(1, 6), k=len(values)) for a in values for b in values}
    out = bytearray(values[:2])
    while len(out) < n:
        out.append(rng.choices(values, lean[out[-2], out[-1]])[0])
    return bytes(out)


def wrapped(n: int, widths: list[int], end: str = "\n", seed: int = 23, accents: bool = False) -> bytes:
    """Paragraphs of prose, each part wrapped to a width of its own. A width of 0: not wrapped."""
    rng = random.Random(seed)
    words = " ".join(prose(n, seed=seed).decode("latin1").split()).encode("ascii", "ignore").decode().split()
    if accents:
        words = [w.replace("e", "\u00e9").replace("'", "\u2019") if rng.random() < 0.3 else w for w in words]
    out, k = [], 0
    for width in widths:
        part = words[k:k + len(words) // len(widths)]
        k += len(part)
        while part:
            m = rng.randint(20, 150)
            line = ""
            for w in part[:m]:
                if line and width and len(line) + 1 + len(w) > width:
                    out.append(line + end)
                    line = w
                else:
                    line += " " * bool(line) + w
            out.append(line + end + end)
            part = part[m:]
    return "".join(out).encode()


def two_hands() -> bytes:
    """Prose with accents and then prose without, each wrapped to 72 characters. The rule changes after 64 KiB, and there stands a word with accents that begins a line after a short one."""
    out = b""
    for line in wrapped(200_000, [72], accents=True).splitlines(keepends=True):
        if len(out) + len(line) > 65536 - 200:
            break
        out += line
    while 65534 - len(out) > 60:                                  # so short that the next word would have fitted
        out += b"so he said " * 4 + b"no\n"
    out += b"y" * (65533 - len(out)) + b"\n"
    line = "\u00e9" * 5 + " it was the best of times and it was the worst of times and it was wisdom"
    assert len(out) == 65534 and len(line) >= 72
    return out + (line[:70].rstrip().ljust(72, "x") + "\n").encode() + wrapped(200_000, [72], seed=24)


CASES["wrapped"] = wrapped(300_000, [72])
CASES["wrapped, not"] = wrapped(300_000, [0])
CASES["wrapped by many hands"] = wrapped(500_000, [60, 0, 78, 66], " \r\n")
CASES["wrapped, with accents"] = wrapped(300_000, [70], "\r\n", accents=True)
CASES["wrapped by two hands"] = two_hands()
CASES["wrapped, every byte used"] = wrapped(100_000, [72]) + bytes(range(256)) * 2


def page(rows: int, width: int, seed: int = 31) -> bytes:
    """Strokes in black on white, with rough edges: rows of bits."""
    r = random.Random(seed)
    out = bytearray(rows * width)
    for _ in range(rows // 2):
        x, y, slope, thick, height = r.randrange(width * 8), r.randrange(rows), r.uniform(-1, 1), r.randrange(2, 9), r.randrange(10, 40)
        for k in range(height):
            left = int(x + k * slope + r.random())
            for b in range(left, left + thick):
                if y + k < rows and 0 <= b < width * 8:
                    out[(y + k) * width + b // 8] |= 128 >> b % 8
    return bytes(out)


def survey(rows: int, questions: int, seed: int = 32) -> bytes:
    """Chained records, one for each answer of a table: which question it is says most about the answer.
    What stands between them says nothing."""
    r = random.Random(seed)
    likes = [[r.randrange(1, 60) for _ in range(3)] for _ in range(questions)]
    out = bytearray()
    for i in range(rows):
        for q in range(questions):
            out += bytes([5, 0, 9, 0]) + i.to_bytes(2, "little") + bytes([q, 0, r.randrange(40), 0]) + bytes([r.choice(likes[q]) if r.random() < .9 else 0, 0, 0])
    return bytes(out)


def hidden_units(rows: int, head: int = 28, noise: bool = False, seed: int = 41) -> bytes:
    """Records with floats that are whole numbers of a unit: two of 8 bytes, one of them with a few -0.0, NaN and
    values far off, and one of 4. With noise, the same without any unit."""
    r = random.Random(seed)
    out, at = bytearray(r.randbytes(head)), 0
    a, b, c = math.pi / 648000, 0.0254 / 7, 1 / 3600
    for i in range(rows):
        at += r.randrange(3000)
        deep = r.randrange(-9_000_000, 9_000_000)
        odd = {0: -0.0, 1: math.nan, 2: 1e12 + 1 / 3}.get(r.randrange(400))
        x, y, z = at * a, deep * b if odd is None else odd, r.randrange(-4000, 4000) * c
        if noise:
            x, y, z = r.gauss(1, 0.2), r.gauss(0, 5), r.gauss(0, 1)
        out += struct.pack("<dd2shf", x, y, b"AG"[r.randrange(2):][:1] + b"0", r.randrange(600, 900), z)
    return bytes(out) + b"end"


CASES["hidden units"] = hidden_units(12_000)
CASES["hidden units, no header"] = hidden_units(3_000, 0)
CASES["hidden units, none"] = hidden_units(6_000, noise=True)
CASES["hidden unit, one column"] = b"".join(struct.pack("<f", round(4000 * math.sin(i / 90)) * 0.0174532925) for i in range(40_000))
def scans(rows: int, width: int, count: int, seed: int = 43) -> bytes:
    """Pictures of 12 bits in words of 16, each with a black margin, so that all of them begin with nearly nothing."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:width]
    fy, fx = np.meshgrid(np.fft.fftfreq(rows), np.fft.rfftfreq(width), indexing="ij")
    out = []
    for _ in range(count):
        texture = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (rows, width))) / (0.01 + np.hypot(fy, fx)) ** 1.5, (rows, width))
        body = np.exp(-(((y - rows / 2) / (rows / 3.2)) ** 8) - ((x - width / 2) / (width / 2.6)) ** 8)
        out.append(np.round(body * (900 + 250 * texture / texture.std()).clip(0, 4000) + np.abs(rng.normal(0, 1.5, body.shape))).astype("<u2").tobytes())
    return b"".join(out)


def readings(kind: str) -> tuple[bytes, int]:
    """Data that is made of words, and how long they are."""
    if kind == "sound":
        t = np.arange(150_000)
        rng = np.random.default_rng(44)
        return np.round(6000 * np.sin(t / 9) + 3000 * np.sin(t / 23.7) + rng.normal(0, 20, t.size)).astype("<i2").tobytes(), 2
    if kind == "picture":
        return scans(400, 300, 1), 2
    if kind == "table":
        return computed_columns(8_000), 4
    return decimals(30_000, 8)[:240_000], 8


CASES["source code"] = b"".join((Path(__file__).parent.parent / "fast" / f).read_bytes() for f in ("fast.c", "dc.h", "chain.h", "lapped.h", "lattice.h", "undeflate.h"))   # takes the slim predictor
for rows in (90, 260, 500, 1000, 1030):                    # few enough that a thousandth of them is none
    CASES[f"values with gaps, {rows}"] = with_gaps(rows)
    CASES[f"values with gaps, {rows}, high byte first"] = np.frombuffer(with_gaps(rows), "<i4").astype(">i4").tobytes()
def values(rows: int, kind: str, seed: int = 61) -> bytes:
    """Text that holds values, as tables, logs and records do."""
    rng = random.Random(seed)
    names = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randrange(3, 12))).title() for _ in range(300)]
    out, level = [], 40.0
    for i in range(rows):
        level += rng.gauss(0, 0.3)
        name = names[int(rng.paretovariate(1.1)) % 300]
        match kind:
            case "table": out.append(f"{i},{name},{level:.2f},{rng.choice(['yes', 'no'])},{rng.randrange(10**6)},{names[i // 40 % 300]}\n")
            case "log": out.append(f"2024-03-{1 + i // 9000:02d} {i // 3600 % 24:02d}:{i // 60 % 60:02d}:{i % 60:02d},{rng.randrange(1000):03d} INFO [{name}-{i % 7}] took {rng.randrange(90)} ms for 10.0.{i % 4}.{rng.randrange(256)}\n")
            case "json": out.append(f'{{"id": {i}, "name": "{name}", "at": [{level:.6f}, {-level / 3:.6f}], "tags": ["{names[i % 11]}"], "ok": {rng.choice(["true", "false"])}}},\r\n')
            case "floats": out.append(f"{i % 500}\t{struct.unpack('<f', struct.pack('<f', level / 7))[0]!r}\t{struct.unpack('<f', struct.pack('<f', rng.random()))[0]!r}\n")
            case "sums":                                          # with signs, zeros in front, decimals, and more digits than 64 bits hold
                a, b = rng.randrange(-500, 9000), rng.randrange(10**5)
                out.append(f"{i + 98:06d} {name} {a} {b} {a - b} {a / 100:.2f} {(a + b) / 100:.2f} x{a + b + 1:09d} {10**19 + i * 7} {'9' * (i % 60)}{i} -{i}\n")
            case "digits": out.append(f"{rng.randrange(10 ** rng.randrange(1, 99))}.{rng.randrange(10 ** 45)}{'.' * (i % 4)}{'-' * (i % 50)}\n")
    return "".join(out).encode()


for kind in ("table", "log", "json", "floats", "digits", "sums"):
    CASES[f"values, {kind}"] = values(5000, kind)                # above 64 KB, where windows decide
    CASES[f"values, {kind}, short"] = values(300, kind)          # below, where both ways are tried
    CASES[f"values, {kind}, cut"] = values(4000, kind)[7:-9]
CASES["values, other letters"] = values(4000, "table").replace(b"e", "é".encode()).replace(b"o", b"\xff")
CASES["values, one line"] = values(4000, "table").replace(b"\n", b";")


def tables(count: int, widths: tuple[int, ...], seed: int = 71) -> bytes:
    """Tables one after another, each with records of another length, as programs hold them."""
    rng, out = random.Random(seed), []
    for t in range(count):
        w = widths[t % len(widths)]
        kinds, base = [rng.randrange(5) for _ in range(w)], rng.randbytes(w)
        for i in range(rng.randrange(120, 500)):
            r = bytearray(base)
            r[0:4] = struct.pack("<I", 0x401000 + i * 16 + t * 65536)
            for k in range(4, w):
                if kinds[k] == 0: r[k] = rng.choice(base[:3])
                elif kinds[k] == 1 and not i % 9: base = base[:k] + rng.randbytes(1) + base[k + 1:]
                elif kinds[k] == 2: r[k] = r[k - 1] ^ i & 3
            out.append(bytes(r))
    return b"".join(out)


def pairs(n: int, seed: int = 73) -> bytes:
    """Code in which each instruction has 2 or 4 bytes: a few forms, with registers and short distances in them."""
    rng = random.Random(seed)
    forms = [rng.randrange(1 << 16) & 0xF800 for _ in range(24)]
    out, last = [], 0
    for _ in range(n // 2):
        f = forms[int(rng.paretovariate(1.2)) % 24]
        last = rng.choice((last, rng.randrange(8)))
        out.append(f | last << 3 | rng.randrange(8) | (rng.randrange(4) << 6 if f & 0x800 else 0))
        if not f >> 12: out.append(0xF000 | rng.randrange(256))
    return struct.pack(f">{len(out)}H", *out)


def packed_samples(n: int, seed: int = 74) -> bytes:
    """Two channels of 12 bits, three bytes for each pair of samples. Nearly every byte is one that a text could have."""
    rng = random.Random(seed)
    out, now, speed = bytearray(), [850.0, 862.0], [0.0, 0.0]
    for _ in range(n):
        for k in (0, 1):
            speed[k] = 0.9 * speed[k] + rng.gauss(0, 1.5) - 0.02 * (now[k] - 856)
            now[k] = min(max(now[k] + speed[k], 801), 890)
        a, b = (round(v) for v in now)
        out += bytes((a & 255, a >> 8 | b >> 8 << 4, b & 255))
    return bytes(out)


CASES["samples of 12 bits"], CASES["samples of 12 bits, short"] = packed_samples(100000), packed_samples(9000)
for _k in (3, 20, 48):               # short text, for which only some of the ways are tried
    CASES[f"prose, {_k} KB"], CASES[f"wrapped, {_k} KB"] = prose(_k << 10), wrapped(_k << 10, [72])
    CASES[f"csv, {_k} KB"], CASES[f"code, {_k} KB"] = csv_numbers(40 * _k)[: _k << 10], (CASES["source code"] * 9)[: _k << 10]
CASES["zeros, then code"] = bytes(70_000) + machine(200_000)    # what a window sees at the start says nothing of the rest
CASES["columns that add up"], CASES["columns that add up, short"], CASES["columns of series"] = trips(5000), trips(400), nations(120, 60)
for form in ("<i2", ">i2", ">i4", "<f4", "<f8"):
    CASES[f"rounded twice, {form}"] = rounded_twice(form)
CASES["rounded twice, short"] = rounded_twice("<i2", 6)
# A few of these are below zero: as numbers without a sign they are nearly 2^64 away from the rest.
CASES["rounded twice, some missing"] = np.where(np.arange(20000) % 997 == 5, -9999, np.round(np.sin(np.arange(20000) / 300) * 40) * 97 + 9000).astype("<i8").tobytes()
CASES["columns of 0 and 1"], CASES["rows of one length"] = flags(4000, 60), even_rows(10000)
CASES["columns with a key"], CASES["columns with a key, short"], CASES["columns with a key, json"] = orders(5000), orders(600), orders(4000, True)
CASES["tables"], CASES["tables, short"] = tables(40, (24, 12, 40, 72, 9)), tables(3, (24, 16))
CASES["tables, wide"], CASES["tables, cut"] = tables(12, (256, 2, 255, 300)), tables(30, (24, 48))[5:-3]
CASES["pairs"], CASES["pairs, short"], CASES["pairs, odd start"] = pairs(200000), pairs(9000), b"?" + pairs(120000)
CASES["pairs and tables"] = pairs(90000) + tables(20, (24, 12)) + machine(90000)
CASES["scans"] = scans(256, 256, 2)
CASES["table, then code"] = b"".join(b"0x%04X\t0x%04X\t#CJK UNIFIED IDEOGRAPH\n" % (i, i * 7 % 65536) for i in range(3000)) + CASES["source code"] * 2
CASES["page"] = page(1500, 200)
CASES["page, cut"] = page(900, 61)[:-7]
CASES["survey"] = survey(60, 200)
CASES["machine code"] = machine(200_000)
CASES["machine code, 64 KB"] = machine(1 << 16)
CASES["machine code, 64 KB and 1"] = machine((1 << 16) + 1)
CASES["four letters"] = letters(150_000, b"ACGT")
CASES["three high values"] = letters(150_000, b"\x00\x80\xff")
CASES["four letters, twice"] = letters(60_000, b"ACGT") * 2
CASES["five letters"] = letters(100_000, b"ACGTN")
for size in (1, 2, 5, 7, 8, 9, 31):
    CASES[f"code, {size} bytes"] = machine(size)


def photo(w: int, h: int, channels: int, top: int = 255, few: int = 0, seed: int = 5) -> np.ndarray:
    """Something like a photograph: smooth light, edges and grain, in channels that go together, up to the value `top`."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    light = sum(a * np.sin(f * x + g * y + p) for a, f, g, p in rng.uniform([.03, 2, 2, 0], [.12, 30, 30, 6], (6, 4))) + .5
    for cx, cy, r, d in rng.uniform([0, 0, .05, -.3], [1, 1, .3, .3], (8, 4)):
        light += d * ((x - cx) ** 2 + (y - cy) ** 2 < r * r)
    out = np.stack([light * rng.uniform(.7, 1.1) + rng.normal(0, .006, (h, w)) for _ in range(channels)], -1)
    out = np.clip(out * top, 0, top).round()
    return np.round(out / few) * few if few else out


CASES["photo"] = photo(300, 220, 3).astype("u1").tobytes()
CASES["photo, gray"] = photo(400, 300, 1).astype("u1").tobytes()
CASES["photo, gray, few values"] = photo(400, 300, 1, few=17).astype("u1").tobytes()
CASES["photo, from its second color"] = photo(300, 220, 3).astype("u1").tobytes()[1:]
CASES["photo, 4 channels"] = photo(200, 200, 4).astype("u1").tobytes()
CASES["photo, 16 bits"] = photo(300, 200, 1, 65535).astype("<u2").tobytes()
CASES["photo, 3 x 16 bits"] = photo(200, 150, 3, 65535).astype("<u2").tobytes()
CASES["photo, 12 bits"] = photo(300, 200, 1, 4095).astype("<u2").tobytes()
CASES["photo, narrow"] = photo(17, 6000, 1).astype("u1").tobytes()
CASES["photo, one row"] = photo(60000, 1, 1).astype("u1").tobytes()


def changing_rows(n: int) -> bytes:
    """Numbers in rows, of a length that changes on the way, each somewhat above the one in the row before."""
    rng, out = random.Random(21), bytearray()
    while len(out) < n:
        kinds = [rng.choice([1, 2, 4]) for _ in range(rng.randint(2, 7))]
        row = [rng.randrange(1 << 8 * k) for k in kinds]
        for _ in range(rng.randint(20, 900)):
            row = [(v + rng.choice([0, 0, 1, 1, 3, rng.randrange(40)])) % (1 << 8 * k) for v, k in zip(row, kinds)]
            out += b"".join(v.to_bytes(k, "little") for v, k in zip(row, kinds))
    return bytes(out[:n])


def kinds_of_records(n: int) -> bytes:
    """Records of several kinds and lengths, each led by its kind, as in the tables of names of compiled programs."""
    rng, out = random.Random(5), bytearray()
    words = [bytes(rng.choice(b"abcdefghijklmnoprstuvw") for _ in range(rng.randint(3, 9))) for _ in range(300)]
    for _ in range(n):
        kind = rng.choice((1, 1, 1, 7, 8, 10, 10, 12, 12, 12, 3))
        if kind == 1:
            name = b"/".join(rng.choice(words) for _ in range(rng.randint(1, 3)))
            out += b"\1" + len(name).to_bytes(2, "big") + name
        elif kind == 3:
            out += b"\3" + rng.choice((rng.randrange(256), rng.getrandbits(32))).to_bytes(4, "big")
        else:
            out += bytes([kind]) + (rng.randrange(1, 400).to_bytes(2, "big") if kind > 8 else b"") + rng.randrange(1, n).to_bytes(2, "big")
    return bytes(out)


CASES["kinds of records"] = kinds_of_records(6000)
CASES["changing rows"] = changing_rows(150_000)
CASES["changing rows, long"] = changing_rows(2_300_000)                        # from 2 MB on, by several threads
CASES["log, long"] = b"".join(b"%d host%d GET /item/%d?s=%d %d\n" % (1_600_000_000 + i * 7 % 900_001, i * i % 13, i * 37 % 4099, i % 6, 200 + i % 3) for i in range(56_000))
CASES["hidden colors"] = hidden_colors(768, 512)
CASES["hidden spectra"] = hidden_spectra(60)
CASES["computed columns"] = computed_columns(12_000)
CASES["values with gaps"] = with_gaps(20_000)
CASES["deflated, level 1 to 9"] = archive([1, 2, 3, 4, 5, 6, 7, 8, 9])
CASES["deflated, less memory"] = archive([6, 6, 9], mem=5)
CASES["deflated, fixed codes"] = archive([6] * 4, strategy=zlib.Z_FIXED)
CASES["deflated, Huffman only"] = archive([6] * 3, strategy=zlib.Z_HUFFMAN_ONLY)
CASES["deflated, flushed"] = archive([6, 1], flush=7000)
CASES["deflated and stored"] = archive([6, 0, 6, 0])
CASES["deflated twice"] = archive([6]) + deflate(archive([6, 9]) * 2, 6) + b"end"
CASES["deflated, cut"] = archive([6, 6])[:-9000]
CASES["deflated, damaged"] = archive([6])[:9000] + b"?" + archive([6])[9001:]
CASES["colors, 3 bytes behind a header"] = b"P6 700 300 " + colored(300, 700, 900, 3).tobytes() + b"end"
CASES["colors, 4 bytes"] = colored(300, 700, 400, 4).tobytes()
CASES["colors, 1 byte"] = colored(1100, 1000, 200, 1).tobytes()
CASES["colors, few of 3 bytes"] = colored(200, 300, 40, 3).tobytes()
CASES["bzip2, an end and then a block"] = end_and_block()
CASES["drawn, numbers of colors"] = drawn(300, 611, 1).tobytes()
CASES["numbers as text between noise"] = mixed_with(csv_numbers(9000), 0.02)
CASES["drawn, 3 bytes"] = drawn(260, 419, 3).tobytes()
CASES["drawn, 4 bytes"] = drawn(260, 407, 4).tobytes()
CASES["drawn, small"] = drawn(70, 150, 1).tobytes()
CASES["drawn, behind a header"] = bytes(range(77)) + drawn(200, 500, 3).tobytes() + b"end"
CASES["drawn, wide rows"] = drawn(24, 16384, 4).tobytes()       # the longest rows there are
CASES["drawn, wider rows"] = drawn(24, 16385, 4).tobytes()
CASES["colors, under rows of noise"], CASES["colors, under rows of noise, 4 bytes"] = under_noise(3), under_noise(4)
CASES["colors, in packed rows"] = zlib.compress(b"".join(b"\0" + r.tobytes() for r in colored(300, 700, 900, 3, 100)), 6)
CASES["lzw pictures"] = pictures()


def program(n: int, seed: int = 5, size: int = 2) -> bytes:
    """Instructions of a made-up processor: a few kinds are common, a register is often the one used last, and all routines end alike."""
    rng = random.Random(seed)
    kinds = [rng.randrange(256) for _ in range(24)]
    out, reg = bytearray(), 0
    while len(out) < n:
        for _ in range(rng.randint(4, 30)):
            k = min(int(rng.expovariate(0.25)), 23)
            reg = reg if rng.random() < 0.5 else rng.randrange(8)
            low = reg << 5 | (k * 3 + rng.randrange(2) * reg) & 31
            out += bytes([low, kinds[k]]) if size == 2 else bytes([low, rng.randrange(4) * 8, reg, kinds[k]])
        out += bytes([0x70, 0x47, 0x10, 0xB5])
    return bytes(out[:n])


def calls(kind: str, n: int, seed: int = 11) -> bytes:
    """A program with calls of its functions, some of them called often. How far away they are is in some of the bits of a word."""
    rng = random.Random(seed)
    b = bytearray(program(n, seed, 2 if kind in ("thumb", "riscv") else 4))
    starts = [rng.randrange(n // 4) * 4 for _ in range(max(8, n // 600))]
    at = 0
    while (at := at + 4 * min(1 + int(rng.expovariate(0.07)), 60)) + 8 <= len(b):
        far = starts[min(int(rng.expovariate(8 / len(starts))), len(starts) - 1)] - at
        if kind == "arm":
            b[at:at + 4] = struct.pack("<I", 0xEB000000 | far >> 2 & 0xFFFFFF)
        elif kind == "arm64":
            b[at:at + 4] = struct.pack("<I", 0x94000000 | far >> 2 & 0x3FFFFFF)
        elif kind == "arm64 pages":                          # a page of 4 KB, and a call
            page = (far + at + 0x40000 >> 12) - (at >> 12)
            b[at:at + 8] = struct.pack("<II", 0x90000000 | (page & 3) << 29 | (page >> 2 & 0x7FFFF) << 5, 0x94000000 | (far - 4) >> 2 & 0x3FFFFFF)
        elif kind == "power":
            b[at:at + 4] = struct.pack("<I", 0x48000001 | far & 0x3FFFFFC)
        elif kind == "power, high byte first":
            b[at:at + 4] = struct.pack(">I", 0x48000001 | far & 0x3FFFFFC)
        elif kind == "mips, high byte first":
            b[at:at + 4] = struct.pack(">I", 0x04110000 | far >> 2 & 0xFFFF)
        elif kind == "thumb":
            b[at:at + 4] = struct.pack("<HH", 0xF000 | far >> 12 & 0x7FF, 0xF800 | far >> 1 & 0x7FF)
        elif kind == "riscv":
            v = far >> 1
            b[at:at + 4] = struct.pack("<I", 0xEF | (v >> 19 & 1) << 31 | (v & 0x3FF) << 21 | (v >> 10 & 1) << 20 | (v >> 11 & 0xFF) << 12)
        elif kind == "riscv, two words":
            high = far + 0x800 & 0xFFFFF000
            b[at:at + 8] = struct.pack("<II", 0x97 | high, 0x80E7 | (far - high & 0xFFF) << 20)
        else:                                                # s390: 4 bytes, in units of 2
            b[at:at + 6] = b"\xc0\xe5" + struct.pack(">i", far >> 1)
    return bytes(b[:n])


CALLS = ["arm", "arm64", "arm64 pages", "power", "power, high byte first", "mips, high byte first", "thumb", "riscv",
         "riscv, two words", "s390"]
for _kind in CALLS:
    CASES[f"calls, {_kind}"] = calls(_kind, 60_000)
CASES["calls, thumb, long"] = calls("thumb", 300_000)
CASES["calls, riscv, both kinds"] = calls("riscv", 90_000) + calls("riscv, two words", 90_000)
def parts(kind: str, n: int = 900, seed: int = 12) -> bytes:
    """What lists the functions of a program, as compilers write it: records that say how long they are, how far back their head is, where a function
    starts and how long it is, with a sorted table of them before. Or rows with a begin and an end, or with a length and a begin."""
    rng, order = random.Random(seed), ">" if "high" in kind else "<"
    funcs, at = [], 4096
    for _ in range(n):
        size = 1 + int(rng.expovariate(1 / 150))
        funcs.append((at, size))
        at = at + size + 15 & ~15 if "rows" not in kind or "end" in kind else at + size + 1
    if "rows" in kind:
        other = [at + 8 * k for k in range(n)]
        rng.shuffle(other)
        return program(40_000, seed) + b"".join(struct.pack(order + "3I", a, a + s, o) if "end" in kind else struct.pack(order + "2I", s, a) for (a, s), o in zip(funcs, other))
    known = [rng.randbytes(4 * rng.randrange(1, 9)) for _ in range(30)]
    shuffled = rng.sample(funcs, n) if "any order" in kind else funcs
    first = 4096 + 8 * n
    records, listed, head = bytearray(), [], first
    for start, size in shuffled:
        place = first + len(records)
        if rng.random() < 0.02:
            head = place
            records += struct.pack(order + "2I", 12, 0) + rng.randbytes(8)
            place += 16
        rest = known[min(int(rng.expovariate(0.2)), 29)]
        listed.append((start - 4096, place - 4096))
        records += struct.pack(order + "2IiI", 12 + len(rest), place + 4 - head, start - (place + 8), size) + rest
    table = b"".join(struct.pack(order + "2I", *row) for row in sorted(listed))
    return program(4096, seed) + table + bytes(records) + bytes(4) + program(2000, seed + 1)


PARTS = ["records", "records, high byte first", "records in any order", "rows with an end", "rows with an end, high byte first", "rows with a size"]
for _kind in PARTS:
    CASES[f"parts, {_kind}"] = parts(_kind)
CASES["parts, two lists"] = parts("records", 300) + parts("records, high byte first", 300, 13) + parts("rows with an end", 300, 14)
CASES["parts, cut"] = parts("records")[1:-9]


def sentences(n: int) -> str:
    """Text whose words come from a list, as many as fit in n characters."""
    rng, some = random.Random(12), "the of and to in is that for it with as was on be by at this from or which one all when more value field window error file".split()
    out = []
    while sum(map(len, out)) + len(out) < n:
        out.append(rng.choice(some) + rng.choice(["", "", "", "", ",", ".\n"]))
    return " ".join(out)[:n]


def printed(form: str, n: int = 9000) -> bytes:
    """Rows of numbers with few digits, printed with more than they have."""
    rng = np.random.default_rng(31)
    walk = np.cumsum(rng.normal(0, 0.3, (n, 3)), 0) + [20, 400, 3]
    x = np.stack([np.round(walk[:, k], digits) for k, digits in enumerate((2, 1, 3))], 1)
    single = lambda v: float(np.float32(v))
    write = {
        "17 digits": lambda v: "%.17g" % v, "15 places": lambda v: "%.15f" % v, "of 32 bits": lambda v: repr(single(v)), "of 32 bits, 9 digits": lambda v: "%.9g" % single(v),
        "of 32 bits, 8 places": lambda v: "%.8f" % single(v), "a step off": lambda v: repr(float(np.nextafter(v, 1e9))) if int(v * 1000) % 4 == 0 else repr(float(v)),
        "steps off": lambda v: repr(float(v) + [0, 0, 1, -1, 2, -2, 9][int(v * 1000) % 7] * float(np.spacing(v))), "some others": lambda v: "%.17g" % (v if int(v * 1000) % 5 else v / 3),
        "mostly others": lambda v: "%.17g" % (v / 3 if int(v * 1000) % 5 else v)}[form]
    return "".join(f'{{"id":{i},"at":[{write(a)}, {write(b)}],"h":{write(c)}}}\n' for i, (a, b, c) in enumerate(x)).encode()


PRINTED = ["17 digits", "15 places", "of 32 bits", "of 32 bits, 9 digits", "of 32 bits, 8 places", "a step off", "steps off", "some others", "mostly others"]
for _kind in PRINTED:
    CASES[f"printed, {_kind}"] = printed(_kind)
CASES["printed, short"], CASES["printed, every byte used"] = printed("17 digits", 9), printed("of 32 bits", 3000) + bytes(range(256))


def spelled(form: str, count: int = 12, size: int = 5000) -> bytes:
    """Text in which bytes are spelled out: those of a program or a picture, which repeat, but not at each place in the same letters."""
    known, rng, out = machine(count * size), random.Random(8), []
    for i in range(count):
        b = known[i * size : (i + 1) * size - i]
        rows = lambda t, w, end: end.join(t[j : j + w] for j in range(0, len(t), w))
        h, b64 = b.hex(), base64.b64encode(b).decode()
        out.append(sentences(rng.randrange(300, 900)) + {
            "base64": lambda: f"url(data:font/x;base64,{b64})", "base64 in lines": lambda: f"\n{rows(b64, 76, chr(10))}\n", "base64 with a margin": lambda: f"\n    {rows(b64, 64, chr(13) + chr(10) + '    ')}\n",
            "base64 without an end": lambda: f"'{b64.rstrip('=')[:-1]}'", "hex": lambda: f"<{h}>", "large hex in lines": lambda: f"\n{rows(h.upper(), 60, chr(10))}\n", "list": lambda: "{" + ", ".join(f"0x{v:02x}" for v in b) + "};",
            "list in lines": lambda: "{\n  " + rows("".join(f"0x{v:02X}," for v in b), 60, "\n  ") + "\n};", "escapes": lambda: '"' + "".join(f"\\x{v:02x}" for v in b) + '"',
            "in itself": lambda: base64.b64encode(f"<svg {sentences(200)} {b64}>".encode()).decode()}[form]())
    return "\n".join(out).encode()


SPELLED = ["base64", "base64 in lines", "base64 with a margin", "base64 without an end", "hex", "large hex in lines", "list", "list in lines", "escapes", "in itself"]
for _kind in SPELLED:
    CASES[f"spelled, {_kind}"] = spelled(_kind)
CASES["a packed picture in text"] = sentences(400_000).encode() + zlib.compress(b"".join(b"\0" + r.tobytes() for r in colored(60, 100, 90, 3)), 9) + sentences(3000).encode()
CASES["a packed picture in text in a stream"] = b"PK" + zlib.compress(CASES["a packed picture in text"], 6)
CASES["spelled, short"], CASES["spelled, many short"] = spelled("base64", 1, 150), spelled("base64", 300, 100)
CASES["spelled, damaged"] = (lambda d: d[:9000] + b"?" + d[9001:30000] + d[30001:])(spelled("base64 in lines"))
CASES["spelled, not: protein"] = b"".join(b">P%05d\n" % i + b"".join(bytes(np.random.default_rng(i * 40 + k).choice(np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", np.uint8), 60)) + b"\n" for k in range(9)) for i in range(150))
CASES["spelled, not: names"] = b"\0".join(b"_ZN9QtPrivate25QMetaTypeInterfaceWrapperI%d%sE24IsConstexprConstructibleMetaTypeInterfaceWrapperFunctionOfTheTypeWithTheNumber%dEv" % (i % 90, b"QList" * (i % 3), i * i) for i in range(600))
CASES["spelled, not: digits"] = b"".join(b"%d%d\n" % (10**39 + i * 7919, 10**39 + i * i) for i in range(1500))


def half_bytes(width: int = 700, rows: int = 300) -> bytes:
    """A picture of 16 levels in hexadecimal digits, one for each dot, so that a byte has two dots in it."""
    dots = photo(width, rows, 1).astype(float).ravel()
    levels = np.argsort(np.argsort(dots, kind="stable"), kind="stable") * 16 // len(dots)     # each as often as the others
    return b"%!PS\n<" + "".join("%x" % v for v in levels).encode() + b">\nshowpage\n"


def glyphs(count: int = 500) -> bytes:
    """Pages with lines of text as the numbers of their letters in a font, in hexadecimal, and with drawings: many short runs, each of which would need a note."""
    t, rng = sentences(count * 60), random.Random(14)
    lines = [b"%d.%03d %d.%03d Td <%s> Tj\n" % (*(rng.randrange(m) for m in (90, 1000, 800, 1000)), "".join("%04X" % (ord(c) - 23) for c in t[i * 60 : i * 60 + rng.randrange(35, 60)]).encode()) for i in range(count)]
    return b"".join(line + b"".join(b"%d.%02d %d.%02d l\n" % tuple(rng.randrange(m) for m in (500, 100, 700, 100)) for _ in range(12)) for line in lines)


CASES["spelled, half bytes"], CASES["spelled, not: glyphs"] = half_bytes(), glyphs()


def two_bytes(form: str, order: str = "utf-16-le") -> bytes:
    """Text of two bytes a character, alone or in a program."""
    t, code = sentences(90_000), machine(150_000)
    parts = [t[i : i + 40 + i % 97] for i in range(0, len(t) - 140, 137)]
    greek = str.maketrans("abcdefghijklmnopqrstuvwxyz", "αβψδεφγηιξκλμνοπ;ρστθωςχυζ")
    return {
        "text": lambda: t.encode(order), "text at an odd place": lambda: b"?" + t.encode(order), "another alphabet": lambda: t.translate(greek).encode(order), "some other signs": lambda: t.replace("is", "是 ").replace("value", "😀").encode(order),
        "messages": lambda: code + b"".join(struct.pack("<HH", 2 * len(p) + 8, 1) + (p + "\r\n").encode(order) + bytes(2 + len(p) * 2 % 4) for p in parts) + code[:9000],
        "strings": lambda: code + b"".join(bytes([len(p) & 127]) + p.encode(order) + bytes([i & 1]) for i, p in enumerate(parts)) + code[:9000],
        "halves": lambda: (t + "\ud800 \udc00\udc00 \ud800" + t).encode(order, "surrogatepass")}[form]()


TWO_BYTES = ["text", "text at an odd place", "another alphabet", "some other signs", "messages", "strings", "halves"]
for _kind in TWO_BYTES:
    CASES[f"two bytes, {_kind}"], CASES[f"two bytes, {_kind}, high byte first"] = two_bytes(_kind), two_bytes(_kind, "utf-16-be")
CASES["two bytes, short"], CASES["two bytes, cut"] = two_bytes("text")[:300], two_bytes("text")[:50_001]
# In a stream that is opened first, as pages and drawings are stored: a level deeper
ZIPPED = ["spelled, base64", "spelled, base64 in lines", "spelled, in itself", "two bytes, text, high byte first", "two bytes, strings"]
for _kind in ZIPPED:
    CASES[f"zipped, {_kind}"] = zlib.compress(CASES[_kind], 6)
CASES["zipped, a zipped file spelled in a page"] = zlib.compress(b"<svg><image href='data:image/x;base64," + base64.b64encode(zlib.compress(CASES["spelled, base64"], 9)) + b"'/></svg>\n", 6)


def sorted_streams(form: str) -> tuple[bytes, bytes]:
    """Streams of bzip2, and the text in them."""
    rng, g = random.Random(8), np.random.default_rng(8)
    t = b"\n".join(b"%d %s %s" % (k * 7, rng.choice([b"opened", b"closed", b"moved"]), rng.randbytes(3).hex().encode()) for k in range(18_000))
    one = lambda text, level=9: bz2.compress(text, level)
    return {"one block": lambda: (one(t), t), "blocks of 100 KB": lambda: (one(t, 1), t), "two": lambda: (one(t[:200_000]) + b"between" + one(t[200_000:], 1), t),
            "from its middle": lambda: (one(t, 1)[9_999:], t[100_000:]), "without its end": lambda: (one(t, 1)[:-9_999], t[:300_000]), "one bit is wrong": lambda: (damaged(one(t, 1), 40_000), t),
            "by another packer": lambda: (forge.own_stream(g, t[:20_000]), t[:20_000]), "zeros": lambda: (one(bytes(3_000_000) + t[:50_000]), bytes(3_000_000) + t[:50_000]),
            "it repeats as a whole": lambda: (one(b"abcabd" * 3000) + one(t[:60_000]), t[:60_000]), "noise": lambda: (one(g.bytes(60_000)) + one(t[:60_000]), g.bytes(60_000) + t[:60_000]),
            "in a table": lambda: (table[:40_000] + one(t) + table[40_000:80_000], t)}[form]()


def damaged(data: bytes, at: int) -> bytes:
    return data[:at] + bytes([data[at] ^ 4]) + data[at + 1:]


table = b"".join(struct.pack("<IHH", i * 24 + i * i % 19, i % 40, 1 << i % 5) for i in range(10_000))
SORTED = ["one block", "blocks of 100 KB", "two", "from its middle", "without its end", "one bit is wrong", "by another packer", "zeros", "it repeats as a whole", "noise", "in a table"]
for _kind in SORTED:
    CASES[f"sorted, {_kind}"] = sorted_streams(_kind)[0]
CASES["calls, first a head"] = b"head of 10" + calls("thumb", 50_001)

def made_words(rng: random.Random, n: int) -> list[str]:
    parts = [a + b for a in "bdfgklmnprst" for b in "aeiou"]
    return ["".join(rng.choices(parts, k=rng.randrange(1, 5))) for _ in range(n)]


def sales(rows: int, quoted: bool, seed: int = 8) -> bytes:
    """A table with free text, an amount, and names that mostly are those of the row above. Quoted, the first two may have commas in them; otherwise these are semicolons, and tabs part the columns."""
    rng = random.Random(seed)
    words, out = made_words(rng, 900), []
    names, same = made_words(rng, 900), {}
    def mostly(column, new): same[column] = new if column not in same or rng.random() < 0.2 else same[column]; return same[column]
    for k in range(rows):
        what = "".join(rng.choice(words) + rng.choice([" ", " ", ", ", " - ", "; "]) for _ in range(rng.randrange(1, 9))) + rng.choice(words)
        amount = f"{rng.randrange(100, 9_000_000):,}"
        row = [str(70_000 + 3 * k), what, *(mostly(c, rng.choice(names)) for c in range(4)), amount, *(mostly(c, rng.choice(names)) for c in range(4, 8))]
        out.append(",".join(f'"{v}"' if "," in v else v for v in row) if quoted else "\t".join(v.replace(",", ";") for v in row))
    return ("\n".join(out) + "\n").encode()


CASES["sales, quoted"], CASES["sales, by tabs"] = sales(1500, True), sales(1500, False)


def counted_parts(paragraphs: int, along: int, seed: int = 9) -> bytes:
    """Text in lines of a fixed length, in which each paragraph counts its parts: 1. so 2. and so on. A count may go on anywhere in a line. With `along` 0 the counts are drawn by chance."""
    rng, out = random.Random(seed), []
    words = made_words(rng, 700)
    for _ in range(paragraphs):
        first = rng.randrange(1, 60)
        out.append(" ".join(f"{first + k if along else rng.randrange(first, first + 60)}. {' '.join(rng.choices(words, k=rng.randrange(1, 4)))}" for k in range(60)))
    return "\n\n".join(textwrap.fill(p, 80) for p in out).encode()


CASES["counted on"], CASES["counted by chance"] = counted_parts(80, 1), counted_parts(80, 0)


def notes(lines: int, seed: int = 12) -> bytes:
    """Names and numbers of which hardly any come back. Sorting takes less of a small window, compared with last bytes, than of all of it."""
    rng = random.Random(seed)
    names = ["".join(rng.choices("abcdefghilmnoprstu", k=rng.randrange(3, 9))) for _ in range(6000)]
    return "".join(f"{rng.choice(names)}, {rng.choice(names)}; {rng.random():.6f} {rng.choice(names)}={rng.randrange(10**9)}\n" for _ in range(lines)).encode()


CASES["notes"] = notes(3200)


def bumpy(across: int, down: int, wide: int, before: bytes = b"", seed: int = 10, jumps: bool = False) -> tuple[bytes, bytes, bytes]:
    """A surface with hills: where its corners are, which way it faces there, and its triangles, in an order that jumps from strip to strip. Its corners are counted as they are first named."""
    rng, height = np.random.default_rng(seed), lambda x, y: 3 * np.sin(x / 7) + 2 * np.cos(y / 5) + np.sin((x + y) / 11)
    faces = []
    for row in range(down - 1):
        for x in range(across - 1):
            a, b, c, d = row * across + x, row * across + x + 1, (row + 1) * across + x, (row + 1) * across + x + 1
            faces += [(a, b, c), (c, b, d)] if (row + x) % 3 else [(a, b, d), (a, d, c)]
    strips = [faces[i:i + 60] for i in range(0, len(faces), 60)]
    faces = np.array([t for i in rng.permutation(len(strips)) for t in strips[i]])
    corners, first = np.unique(faces.ravel(), return_index=True)
    old = corners[np.argsort(first)]                              # the corner that each new number stands for
    number = np.zeros(across * down, np.int64)
    number[old] = np.arange(len(old))
    x, y = (old % across).astype(np.float64), (old // across).astype(np.float64)
    noise = rng.normal(0, 0.01, (3, len(old)))
    place = np.stack([x + noise[0], y + noise[1], height(x, y) + noise[2]], 1)
    way = np.stack([-3 / 7 * np.cos(x / 7) + noise[0], 2 / 5 * np.sin(y / 5) + noise[1], np.ones(len(old))], 1)
    way = (way / np.sqrt((way**2).sum(1))[:, None]).astype("<f4")
    if jumps:                                                     # some numbers are never used
        number += number // 50
    named = number[faces].astype(f"<u{wide}")
    return place.astype("<f4").tobytes(), way.tobytes(), b"".join(before + t.tobytes() for t in named) if before else named.tobytes()


def surfaces(wide: int, before: bytes = b"") -> bytes:
    """Three of them in a file, with two bytes more or less in between so that nothing lies at a multiple of twelve."""
    parts = [bumpy(40 + 9 * i, 50, wide, before, seed=20 + i, jumps=i == 2) for i in range(3)]
    return b"three surfaces\0\1" + b"".join(p for p, _, _ in parts) + b"".join(w for _, w, _ in parts) + b"\0\0".join(t for _, _, t in parts) + bytes(range(40))


def turning(n: int, seed: int = 11) -> bytes:
    """Records of 44 bytes with a time, how a joint is turned as four numbers whose squares add up to 1, and three small numbers."""
    rng, t = np.random.default_rng(seed), np.arange(n) / 30
    q = np.stack([np.sin(t), np.cos(t / 2), 0.5 * np.sin(t / 3 + 1), 1 + 0.2 * np.cos(t)], 1) + rng.normal(0, 0.05, (n, 4))
    rows = np.zeros(n, np.dtype([("time", "<f8"), ("turned", "<f4", 4), ("small", "<i4", 3), ("end", "<f8")]))
    rows["time"], rows["turned"], rows["small"], rows["end"] = t, q / np.sqrt((q**2).sum(1))[:, None], rng.integers(0, 9, (n, 3)), rng.normal(size=n)
    return rows.tobytes()


def positions(rows: int, seed: int) -> bytes:
    """Where a slow instrument was, every other second: floats of 32 bits with six decimals, so in the last places they change by few different steps."""
    rng, out = random.Random(seed), []
    lat, lon, deep, north, east = -49.5, 144.25, 310.5, 3e-5, -6e-5
    for i in range(rows):
        north, east = north + rng.gauss(0, 1.2e-7), east + rng.gauss(0, 1.2e-7)
        lat, lon, deep = lat + north, lon + east, max(0, deep + rng.choice((-0.25, 0, 0, 0, 0.25, 0.5)))
        s = 2 * i
        out.append("%02d:%02d:%02d  %11.6f %11.6f %8.2f\n" % (s // 3600 % 24, s // 60 % 60, s % 60, np.float32(lat), np.float32(lon), deep))
    return "".join(out).encode()


def drawn_as_text(points: int, seed: int) -> bytes:
    """What a program for drawings writes: each thing has a number, one more than the last, and says which ones it is made of, mostly the last few."""
    rng, out, x, y = random.Random(seed), ["DATA;\n"], 12.5, -3.25
    for i in range(points):
        k, x, y = 10 + 3 * i, x + rng.choice((0.125, 0.5, -0.25)), y + rng.choice((0.375, 0.125, -0.5))
        out.append(f"#{k}=POINT('',({x:.6g},{y:.6g},0.));\n#{k + 1}=CORNER('',#{k});\n#{k + 2}=EDGE('',#{k + 1},#{k - 2 if i else 10},.T.);\n")
    return "".join(out).encode()


def turned_by_hand(rows: int, seed: int) -> bytes:
    """How far a dish on its slow way across the sky was turned, for a computer that reads one row each second."""
    rng, a, b = random.Random(seed), 184215302, 61240771
    out = []
    for i in range(rows):
        a, b = a + 4178 + rng.randint(-1, 1), b - 2093 + rng.randint(-1, 1)
        out.append(f"{41000 + i} {a / 1e6:.6f} {b / 1e6:.6f} {rng.randint(0, 3)}\n")
    return "".join(out).encode()


CASES["positions"], CASES["positions, short"] = positions(4000, 2), positions(1500, 1)
CASES["drawing"], CASES["drawing, short"], CASES["turned by hand"] = drawn_as_text(6000, 3), drawn_as_text(500, 4), turned_by_hand(6000, 5)
CASES["surfaces"], CASES["surfaces, short numbers"], CASES["surfaces, each with a 3"] = surfaces(4), surfaces(2), surfaces(4, b"\3")
CASES["joints that turn"] = turning(4000)
CASES["surface, small"] = b"\1\2\3" + b"".join(bumpy(20, 25, 4, seed=30)[::-1])      # test_damaged_bytes_lead_nowhere() takes 30 KB of each


MOST = {
    "positions": 0.0147, "positions, short": 0.0185,      # 0.0191 and 0.0217 where each digit was foretold without the steps between numbers
    "drawing": 0.0068, "drawing, short": 0.0125, "turned by hand": 0.0245,      # 0.0123, 0.0175 and 0.0262 without counters.h
    "notes": 0.36,      # 0.389 where windows ruled out the predictor of last bytes
    "surfaces": 0.305, "surfaces, short numbers": 0.43, "surfaces, each with a 3": 0.3, "joints that turn": 0.41,     # 0.374, 0.499, 0.401 and 0.464 without vectors and triangles
    "drawn, numbers of colors": 0.04, "drawn, 3 bytes": 0.016, "drawn, 4 bytes": 0.012, "drawn, small": 0.107,      # 0.054, 0.0188, 0.0143 and 0.1185 without the neighbors of pixels
    "numbers as text between noise": 0.15,      # 0.169 where two windows had to choose between sorting and last bytes
    "tables": 0.148, "tables, short": 0.15, "tables, wide": 0.13, "pairs and tables": 0.37,      # 0.169, 0.176, 0.173 and 0.475 with contexts for text
    "columns that add up": 0.12, "columns that add up, short": 0.17, "columns of series": 0.085,      # 0.126, 0.191 and 0.091 without forecast.h
    "rounded twice, <i2": 0.305, "rounded twice, >i2": 0.305, "rounded twice, >i4": 0.152, "rounded twice, <f4": 0.152, "rounded twice, <f8": 0.077,
    "rounded twice, short": 0.35,      # 0.500, 0.341, 0.248, 0.182, 0.104 and 0.530 without rank.h
    "columns of 0 and 1": 0.0247, "rows of one length": 0.145,      # 0.0257, taken for a picture, and 0.205, taken for wrapped text
    "columns with a key": 0.115, "columns with a key, short": 0.248, "columns with a key, json": 0.066,      # 0.130, 0.260 and 0.074 without relate.h
    "samples of 12 bits": 0.26,      # 0.332 while it was taken for text
    "prose, 3 KB": 0.38, "prose, 20 KB": 0.315, "wrapped, 20 KB": 0.325, "csv, 3 KB": 0.14, "csv, 20 KB": 0.104, "code, 20 KB": 0.26, "code, 48 KB": 0.23,
    "zeros, then code": 0.31,
    "cosines, a plan": 0.32, "cosines, a plan in colors": 0.26, "cosines, a plan without its steps": 0.35, "cosines, a plan in four colors": 0.28,      # 0.46, 0.38, 0.45 and 0.49 without drawn.h
    "cosines, a plan with parts that come again": 0.2,      # 0.44 without it, and 0.23 if blocks aren't copied
    "cosines, four colors": 0.7, "cosines, four colors, two half as fine": 0.65,      # 0.96 and 0.77 when only three were known
    "cosines in passes, starts that nearly fit": 0.60,      # 0.89 while the first start was taken that fits the first passes
    "values, sums": 0.096, "values, sums, short": 0.122,      # 0.110 and 0.131 without arith.h
    "values, table": 0.118, "values, log": 0.06, "values, json": 0.06, "values, floats": 0.17, "values, floats, short": 0.18,
    "chained records": 0.39, "chained records, low byte first": 0.39,
    "hidden units": 0.32, "hidden unit, one column": 0.055, "spaced lines": 0.161, "page": 0.024, "survey": 0.085,
    "relative fields": 0.55, "relative fields, high byte first": 0.55,
    "hidden colors": 0.31, "hidden spectra": 0.22, "computed columns": 0.12, "values with gaps": 0.35,
    "deflated, level 1 to 9": 0.35, "deflated, flushed": 0.5, "deflated twice": 0.5, "lzw pictures": 0.5,
}


@pytest.mark.parametrize("name", list(MOST))
def test_origin_is_found(binary, tmp_path, name):
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[name])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
    assert packed.stat().st_size < MOST[name] * len(CASES[name])


@pytest.mark.parametrize("kind", ["sound", "picture", "table", "decimals"])
def test_order_and_place_of_bytes_are_free(binary, tmp_path, kind):
    """The same numbers take the same room with the high byte first, or after a header of any length."""
    data, w = readings(kind)
    head = bytes(range(65, 91)) * 3
    ways = {"plain": data, "swapped": np.frombuffer(data, f"<u{w}").astype(f">u{w}").tobytes()}
    ways |= {f"after {k}": head[:k] + data for k in (1, 3, w, 4 * w, 5 * w + 1)}
    ways["swapped after 7"] = head[:7] + ways["swapped"]
    size = {}
    for name, d in ways.items():
        src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
        src.write_bytes(d)
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60)
        subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=60)
        assert back.read_bytes() == d
        size[name] = packed.stat().st_size
    slack = 1.02 if kind != "table" else 1.22                # a row of a header still costs a small table something
    assert max(size.values()) < slack * size["plain"] + 120, size


def test_predictor_fits_all_of_the_data(binary, tmp_path):
    """Trials read small windows. What they show must not decide for the rest: a table before source code, or
    pictures that all begin with a black margin."""
    size = {}
    for name, d in {"table": CASES["table, then code"][: -2 * len(CASES["source code"])], "code": CASES["source code"] * 2,
                    "both": CASES["table, then code"], "scan": scans(256, 256, 1), "scans": scans(256, 256, 2)}.items():
        src, packed = tmp_path / "in", tmp_path / "packed"
        src.write_bytes(d)
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60)
        size[name] = packed.stat().st_size
    assert size["both"] < 1.05 * (size["table"] + size["code"]), size
    assert size["scans"] < 2.05 * size["scan"], size


def test_line_breaks_are_free(binary, tmp_path):
    size = {}
    for name in ("wrapped", "wrapped, not"):
        src, packed = tmp_path / "in", tmp_path / "packed"
        src.write_bytes(CASES[name])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
        size[name] = packed.stat().st_size
    assert size["wrapped"] < 1.01 * size["wrapped, not"]


@pytest.mark.skipif(not shutil.which("7z"), reason="7z makes deflate streams of least cost")
@pytest.mark.parametrize("level", ["5", "9"])
def test_least_cost_deflate(binary, tmp_path, level):
    plain, packed, back = tmp_path / "plain", tmp_path / "packed", tmp_path / "back"
    data = CASES["csv numbers"] + CASES["text"]
    plain.write_bytes(data)
    archive_path = tmp_path / "a.zip"
    subprocess.run(["7z", "a", "-tzip", f"-mx={level}", str(archive_path), str(plain)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "c", str(archive_path), str(packed)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == archive_path.read_bytes()
    assert packed.stat().st_size < 0.85 * archive_path.stat().st_size


@pytest.mark.parametrize("name", list(CASES))
def test_round_trip(binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == data
    assert packed.stat().st_size <= len(data) + 16
    if name == "random, twice":
        assert packed.stat().st_size < len(data) * 0.6


def test_short_pieces(binary, tmp_path):
    """Whatever is done to the data on the way, storing it when nothing helps has to store what was given. Short pieces of a formula
    in words of 32 bits, cut anywhere, look as if turning the words round helps, and then it doesn't."""
    t = np.arange(1 << 18, dtype=np.int64)
    whole = ((3 * t ** 3 - 50 * t ** 2 + 7 * t - 9) & 0xFFFFFFFF).astype("<u4").tobytes()
    rng = random.Random(51)
    spots = [(99931, 10309), (762948, 9471)]          # these two came back wrong once
    spots += [(rng.randrange(len(whole) - 80000), int(4096 * 2 ** (rng.random() * 4))) for _ in range(150)]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    for at, size in spots:
        src.write_bytes(whole[at:at + size])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
        subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=30)
        assert back.read_bytes() == whole[at:at + size], (at, size)
        assert packed.stat().st_size <= size + 16, (at, size)


def test_made_up_data(binary):
    """Random structure of every kind. `python fast/forge.py` runs far more of it."""
    assert forge.run(str(binary), 240, 101) == []


@pytest.mark.parametrize("width, values", [(1, 120), (1, 200), (1, 250), (2, 300), (2, 40000)])
def test_many_values_with_gaps(binary, tmp_path, width, values):
    """Their ranks have to fit the words that they are kept in: more than 128 don't fit a signed byte, counted from 0."""
    rng = np.random.default_rng(52)
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    for rows in (300, 700, 1023, 1024, 5000, 20000, 60000):
        known = np.sort(rng.choice(1 << 8 * width, values, False)) - (1 << 8 * width - 1)
        at = np.clip(np.cumsum(rng.normal(0, values / 60, rows)) + values / 2, 0, values - 1).astype(int)
        x = known[at].astype(f"<i{width}")
        for data in (x.tobytes(), np.stack([x, rng.integers(0, 1 << 8 * width, rows).astype(f"<u{width}").view(x.dtype)], 1).tobytes()):
            src.write_bytes(data)
            subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
            subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=30)
            assert back.read_bytes() == data, rows


def test_coder_between_close_bounds(tmp_path):
    """The coder's bounds can come to lie close together on both sides of a multiple of 2^32. A byte has to pass there too."""
    source = tmp_path / "close.c"
    source.write_text("""
#include "coder.h"
int main(void) {
    for (int r = 1; r < 2048; r++) for (int byte = 0; byte < 256; byte += 5) {
        const uint64_t x1 = (7ull << 32) - 1 - r / 2, x2 = x1 + r;
        if ((x1 ^ x2) >> 32 == 0) continue;
        Coder c, d;
        coder_init_enc(&c, 256);
        c.x1 = x1; c.x2 = x2;
        code_byte(&c, byte);
        for (int k = 0; k < 6; k++) code_byte(&c, 37 * k);
        code(&c, 1, 900);
        const int64_t n = coder_finish(&c);
        coder_init_dec(&d, c.out, n);
        d.x1 = x1; d.x2 = x2;
        if (code_byte(&d, 0) != byte) return 1;
        for (int k = 0; k < 6; k++) if (code_byte(&d, 0) != 37 * k) return 2;
        if (!code(&d, 0, 900)) return 3;
        free(c.out);
    }
    return 0;
}""")
    if not shutil.which("cc"):
        pytest.skip("no C compiler")
    subprocess.run(["cc", "-O1", f"-I{FAST}", str(source), "-o", str(tmp_path / "close")], check=True, capture_output=True)
    assert subprocess.run([str(tmp_path / "close")], timeout=60).returncode == 0


def test_a_sure_answer_between_close_bounds(tmp_path):
    """A sure answer leaves the other one less than a 1,800th of the range. Where the bounds are closer than 2^24, that was nothing at all, and the other answer couldn't be told."""
    source = tmp_path / "sure.c"
    source.write_text("""
#include "coder.h"
int main(void) {
    uint64_t seed = 12345;
    for (int t = 0; t < 100000; t++) {
        uint32_t p[24]; int bit[24], sure[24]; Coder c, d;
        #define RND() (seed = seed * 6364136223846793005ull + 1442695040888963407ull, seed >> 33)
        const uint64_t top = (RND() & 0xffff) + 1, x1 = (top << 32) - 1 - (RND() >> (RND() % 31)), x2 = (top << 32) + (RND() >> (RND() % 31));
        coder_init_enc(&c, 256);
        c.x1 = x1; c.x2 = x2;
        for (int i = 0; i < 24; i++) {
            sure[i] = RND() & 1; bit[i] = RND() % 3 != 0; p[i] = 1 + (uint32_t)(RND() % (sure[i] ? 9300 : 4095));
            if (sure[i]) code_sure(&c, bit[i], p[i]); else code(&c, bit[i], (int)p[i]);
        }
        const int64_t n = coder_finish(&c);
        coder_init_dec(&d, c.out, n);
        d.x1 = x1; d.x2 = x2;
        for (int i = 0; i < 24; i++) if ((sure[i] ? code_sure(&d, 0, p[i]) : code(&d, 0, (int)p[i])) != bit[i]) return 1;
        free(c.out);
    }
    return 0;
}""")
    if not shutil.which("cc"):
        pytest.skip("no C compiler")
    subprocess.run(["cc", "-O1", f"-I{FAST}", str(source), "-o", str(tmp_path / "sure"), "-lm"], check=True, capture_output=True)
    assert subprocess.run([str(tmp_path / "sure")], timeout=60).returncode == 0


def packed_size(binary, tmp_path, data: bytes, threads: int = 1) -> int:
    """What it takes, after it has come back whole."""
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for way, a, b in (("c", src, packed), ("d", packed, back)):
        subprocess.run([str(binary), way, str(a), str(b)], check=True, capture_output=True, timeout=60, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    assert back.read_bytes() == data
    return packed.stat().st_size


@pytest.mark.parametrize("seed,fixed,count,most", [(4, 3000, 1500, 5700), (5, 1000, 3000, 8500)])
def test_records_that_differ_in_one_number(binary, tmp_path, seed, fixed, count, most):
    """A match breaks at the same field of each record. Its 6 digits are 20 bits of news, and nothing else is: at first the break itself cost 10 more, and each megabyte of what is all but certain 88 bytes."""
    rng = np.random.default_rng(seed)
    words = [bytes(rng.integers(97, 123, int(k)).astype(np.uint8)) for k in rng.integers(2, 9, 400)]
    text = b" ".join(words[i] for i in rng.integers(0, 400, fixed // 6))
    half = len(text) // 2
    data = b"".join(b"<r>" + text[:half] + b"<id>%06d</id>" % rng.integers(0, 10**6) + text[half:] + b"</r>\n" for _ in range(count))
    assert packed_size(binary, tmp_path, data) < most


@pytest.mark.parametrize("n,at,step", [(126838, 68454, 5), (24547, 10801, 5), (44210, 13500, 5), (60000, 24000, 7), (90000, 50000, 3)])
@pytest.mark.parametrize("seed", range(4))
def test_rows_that_move_by_a_byte(binary, tmp_path, n, at, step, seed):
    """Numbers that go on after a few letters stand at other places then. The windows of the trial see whole numbers, so the plan for numbers was taken for all, and that took up to 6 times as much."""
    rng = np.random.default_rng(100 * seed + step)
    steps = rng.integers(-step, step + 1, 5)
    first, rest = (np.cumsum(rng.choice(steps, m)).astype("<i4").tobytes() for m in (at, n - at))
    apart = packed_size(binary, tmp_path, first) + packed_size(binary, tmp_path, rest)
    assert packed_size(binary, tmp_path, first + b"and so on"[: 1 + 2 * seed] + rest) < 1.5 * apart + 200


@pytest.mark.parametrize("first,again", [(20, 9), (25, 6), (17, 5)])
def test_noise_that_comes_again_after_long(binary, tmp_path, first, again):
    """What nothing foretells but its repeat, far back in the same block: the table of places held no more than the last 17 MiB."""
    data = np.random.default_rng(first).integers(0, 256, first << 20, np.uint8).tobytes()
    assert packed_size(binary, tmp_path, data + data[: again << 20], threads=4) < len(data) + 1000


def test_damage_is_noticed(binary, tmp_path):
    """The stream has a checksum, so the decoder never hands out wrong bytes as if they were right."""
    data = CASES["text"]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
    whole = packed.read_bytes()
    for at in (len(whole) // 3, len(whole) // 2, len(whole) - 40):
        packed.write_bytes(whole[:at] + bytes([whole[at] ^ 8]) + whole[at + 1:])
        r = subprocess.run([str(binary), "d", str(packed), str(back)], capture_output=True, timeout=30)
        assert r.returncode == 1 and not back.exists(), at


# The bwt path has two coders, and picks one by trial; each is forced here in turn.
@pytest.mark.parametrize("coder", ["0", "1"])
@pytest.mark.parametrize("name", ["small", "text", "csv numbers", "random, twice", "one value", "every byte in runs"])
def test_bwt_coders(binary, tmp_path, name, coder):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    env = dict(os.environ, FAST_DC=coder)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, env=env)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
    assert back.read_bytes() == data


# A file that one build made must come back from another, in both directions.
@pytest.mark.parametrize("name", list(CASES))
def test_other_build(binary, other_binary, tmp_path, name):
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other in ((binary, other_binary), (other_binary, binary)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
        assert back.read_bytes() == data


@pytest.mark.parametrize("size", [1e4, 1e6, 1e7])
def test_a_computed_column_on_other_builds(binary, other_binary, tmp_path, size):
    """The third column is the product of the first two, rounded. Its predictor computes with floats, and a build that rounds a product and a sum only once found other numbers than one that
    rounds twice: what one had packed couldn't be restored by the other. Found by the port to Rattle, with numbers of about 10^6."""
    draw = np.random.default_rng(3)
    a, b = (np.round(size * (1 + 0.3 * np.sin(np.cumsum(draw.normal(0, 0.02, 40_000))) + 0.001 * draw.normal(0, 1, 40_000)), 1) for _ in range(2))
    data = np.stack([a, b, np.round(a * b, 1)], axis=1).astype("<f8").tobytes()
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other in ((binary, other_binary), (other_binary, binary)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120)
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120)
        assert back.read_bytes() == data


@pytest.mark.parametrize("name", list(CASES))
def test_parts(binary, parted_binary, tmp_path, name):
    """How many parts there are is up to the encoder, and how many threads to each machine."""
    data = CASES[name]
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for pack, unpack in ((16, 1), (3, 16)):
        subprocess.run([str(parted_binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(pack)))
        subprocess.run([str(parted_binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(unpack)))
        assert back.read_bytes() == data


def two_kinds(share: float, per_row: int, step: int, seed: int, n: int = 600_000) -> bytes:
    """Rows of numbers near to those of the row before, and commands as a program has them, in turns. `share`: of the rows."""
    rng, parts, left = np.random.default_rng(seed), [], n
    while left > 0:
        size = int(rng.integers(8000, 60000))
        if rng.random() < share:
            rows = np.cumsum(rng.integers(-step, step + 1, (size // (4 * per_row), per_row)), axis=0) + rng.integers(0, 1 << 20, per_row)
            parts.append(rows.astype("<u4").tobytes())
        else:
            forms = [bytes(rng.integers(0, 256, rng.integers(1, 4)).tolist()) for _ in range(60)]
            often = 1 / np.arange(1, 61)
            which, registers = rng.choice(60, size // 3, p=often / often.sum()), rng.integers(0, 256, 24)
            one, far, to = rng.integers(0, 24, size // 3), rng.random(size // 3) < 0.2, rng.integers(0, 1 << 14, size // 3)
            code = b"".join(forms[which[i]] + bytes([registers[one[i]]]) + (int(to[i]).to_bytes(4, "little") if far[i] else b"") for i in range(size // 3))
            parts.append(code[:size])
        left -= size
    return b"".join(parts)


def test_a_close_race_goes_on(binary, tmp_path):
    """After 16 KB two lists of contexts are a few bytes apart, and the one that was ahead took up to 5.4% more for all of it."""
    total = took = 0
    for seed in (46, 60, 87):
        data = two_kinds(0.86, 2, 2000, seed)
        (tmp_path / "in").write_bytes(data)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, stdout=subprocess.DEVNULL)
        assert (tmp_path / "back").read_bytes() == data
        total, took = total + len(data), took + (tmp_path / "packed").stat().st_size
    assert took < 0.405 * total                                       # 0.4137 before, and now 0.3964


def test_a_bet_on_tokens_is_checked(binary, tmp_path):
    """Path 17: tokens learn slowly, so where they come near the predictor of last bytes on 32 KB, they were taken to win in the end. This table took 36,136 bytes for it, 14% more than by last
    bytes, and a real drawing 11% more. The second text is such a bet that is won, by 24%."""
    for kind, i, crc, most in ("totals", 29, 2924804103, 33_000), ("stepped", 358, 1728127497, 14_000):
        g = np.random.default_rng([77, i])
        data = getattr(forge, kind)(g, int(g.integers(100_000, 300_000)))
        assert zlib.crc32(data) == crc, "the forge gives another file now, so this one has to be found anew"
        (tmp_path / "in").write_bytes(data)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, stdout=subprocess.DEVNULL)
        assert (tmp_path / "back").read_bytes() == data
        assert (tmp_path / "packed").stat().st_size < most


@pytest.mark.parametrize("extra, told", [("", False), ("\u00e4\u00f6\u00fc\u00df", True), ("".join(map(chr, range(0x400, 0x460))), True)])
def test_the_bytes_for_words_are_told_only_if_needed(binary, tmp_path, extra, told):
    """Codes for words are bytes that the text doesn't use. In plain text these are always the same ones, but 16 bytes said so each time."""
    data = (sentences(2000) + extra * 3 + sentences(2000)).encode()
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, stdout=subprocess.DEVNULL)
    assert (tmp_path / "back").read_bytes() == data
    packed = (tmp_path / "packed").read_bytes()
    assert (bytes([255] * 5) in packed) == told


@pytest.mark.parametrize("n, most", [(400, 4_750), (3_000, 31_000), (60_000, 590_000)])
def test_words_that_stand_as_far_back_as_before(binary, other_binary, tmp_path, n, most):
    """Path 4: a word is foretold by how many words ago it last stood, as these numbers repeat where the words are new. Without that, 3,000 lines took 32,985 bytes. The longest is packed in parts."""
    data = solids(n)
    (tmp_path / "in").write_bytes(data)
    for threads in (1, 8):
        assert not on(threads, binary, "c", tmp_path / "in", tmp_path / "packed")
        assert (tmp_path / "packed").stat().st_size < most
        assert not on(threads, other_binary, "c", tmp_path / "in", tmp_path / "other")
        for packed in ("packed", "other"):
            for by, back in ((binary, 1), (other_binary, 3)):
                assert not on(back, by, "d", tmp_path / packed, tmp_path / "back")
                assert (tmp_path / "back").read_bytes() == data, (threads, packed, back)


def census(rows: int, kind: str, seed: int = 5) -> bytes:
    """Lines of 48 counts, and 24 more that follow from them: each the difference of two that stand far before it, or a balance: the last
    row's and a count of this one. kind "none": without those 24."""
    draw = np.random.default_rng(seed)
    base = draw.integers(10_000, 90_000, (rows, 24))
    less = (base * draw.uniform(0.1, 0.9, (rows, 24))).astype(int)
    more = {"none": base[:, :0], "differences": base - less, "balances": np.cumsum(base, axis=0)}[kind]
    return b"".join(b",".join(b"%d" % v for v in row) + b"\n" for row in np.concatenate([base, less, more], axis=1))


@pytest.mark.parametrize("kind", ["differences", "balances"])
def test_numbers_that_follow_from_others_far_before(binary, other_binary, tmp_path, kind):
    """Path 4: a total, a difference or a balance takes next to nothing, however far apart the numbers stand. The packer finds which follow from which, and says so."""
    data, plain = census(300, kind), census(300, "none")
    sizes = size_of(binary, tmp_path, plain), size_of(binary, tmp_path, data)
    assert sizes[1] < 1.08 * sizes[0], sizes
    for one, other in ((binary, other_binary), (other_binary, binary)):
        assert not on(1, one, "c", tmp_path / "in", tmp_path / "packed")
        assert not on(3, other, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == data


def test_commas_in_quotes_are_no_columns(binary, tmp_path):
    """Path 4 compares a field with the one above it. Commas in free text or in an amount made more fields of a row, so all that followed was compared with the wrong ones."""
    sizes = [size_of(binary, tmp_path, CASES[name]) for name in ("sales, by tabs", "sales, quoted")]
    assert sizes[1] < 1.1 * sizes[0], sizes               # 1.16 without columns.h, and 1.06 with it


def test_numbers_go_on_anywhere_in_a_line(binary, tmp_path):
    """Path 4: a number was foretold only from those at the same place in the rows before it. The moves of a game or the objects of a file go on wherever they stand."""
    sizes = [size_of(binary, tmp_path, CASES[name]) for name in ("counted by chance", "counted on")]
    assert sizes[0] - sizes[1] > 4300, sizes              # 3851 without it, for 4,800 numbers


def track(rows: int, companion: bool, seed: int = 6) -> bytes:
    """Points of a drawing, among other lines: each moves on by almost as much as the last, or its second number rises with the first, which moves at random."""
    rng, draw = random.Random(seed), np.random.default_rng(seed)
    words = some_words(rng, 40_000).split()
    x, y = 228_115 + np.cumsum(13.5 + draw.normal(0, 1, rows)), 182_651 + np.cumsum(draw.normal(0, 1, rows))
    if companion:
        x = 228_115 + np.cumsum(draw.normal(0, 400, rows))
        y = x - 45_000 + np.cumsum(draw.normal(0, 0.1, rows))
    out = []
    for a, b in zip(x.tolist(), y.tolist()):
        out.append(b"POINT('%s', (%.2f, %.2f), .F.);\n" % (rng.choice(words), a, b))
        if rng.random() < 0.3:
            out.append(b"/* %s */\n" % b" ".join(rng.choices(words, k=rng.randint(2, 9))))
    return b"".join(out)


def schedule(rows: int, seed: int = 6) -> bytes:
    """A log in which three fields run through the same values again and again, each at its own pace, among numbers that come at random."""
    rng = random.Random(seed)
    words, runs = (b"open", b"shut", b"late"), [[rng.randrange(10_000) for _ in range(k)] for k in (41, 57, 73)]
    out = []
    for k in range(rows):
        a, b, c = (r[k % len(r)] for r in runs)
        out.append(b"%d: at %d.%02d, unit %d, %s to %d in %d\n" % (rng.randrange(1000), a % 100, a // 100, b, rng.choice(words), c, rng.randrange(1000)))
        if rng.random() < 0.05:
            out.append(b"  nothing to report\n")
    return b"".join(out)


@pytest.mark.parametrize("rows, most", [(600, 2_300), (6_000, 17_800)])
def test_values_that_come_after_the_same_ones(binary, other_binary, tmp_path, rows, most):
    """Path 4: what comes next in such a field follows from the values before it there, though other numbers stand in between. Without that, it took 2,345 and 18,374 bytes. Then both
    keys went by the words of the line, and the field behind the word that changes was looked for after the wrong values: 2,383 and 19,114."""
    data = schedule(rows)
    size = size_of(binary, tmp_path, data)
    assert size < most, size
    for one, other in ((binary, other_binary), (other_binary, binary)):
        assert not on(1, one, "c", tmp_path / "in", tmp_path / "packed")
        assert not on(3, other, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("companion, most", [(False, 50_500), (True, 56_000)])
def test_numbers_near_to_what_is_expected(binary, other_binary, tmp_path, companion, most):
    """Path 4: no relation foretells these numbers exactly, but the last row, its step or a companion column says about where they lie. Without that, it took 51,563 and 73,213 bytes."""
    data = track(6_000, companion)
    assert size_of(binary, tmp_path, data) < most
    for one, other in ((binary, other_binary), (other_binary, binary)):
        assert not on(1, one, "c", tmp_path / "in", tmp_path / "packed")
        assert not on(3, other, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == data


def regular_log(step: int, item: int, items: int, hosts: int, pages: int, codes: int) -> bytes:
    """62,000 lines in which every number follows from the line's."""
    return b"".join(b"%d host%d GET /item/%d?s=%d %d\n" % (1_500_000_000 + k * step, k * k % hosts, k * item % items, k % pages, 200 + k % codes) for k in range(62_000))


@pytest.mark.parametrize("log, most", [(None, 1_900), ((11, 41, 5000, 7, 6, 3), 1_600), ((13, 31, 3001, 13, 7, 2), 1_400), ((7, 37, 1000, 13, 5, 3), 1_300)])
def test_a_regular_log_takes_next_to_nothing(binary, tmp_path, log, most):
    """Path 4: nearly every byte of these logs is known, so a few wrong guesses decide what they take. A long match was asked first even where a sum said something else and was right:
    2,943, 2,197, 2,147 and 2,536 bytes. Words foretold by distances that changed each time made it up to 5,350."""
    data = regular_log(*log) if log else CASES["log, long"]
    for threads in (1, 16):
        (tmp_path / "in").write_bytes(data)
        assert not on(threads, binary, "c", tmp_path / "in", tmp_path / "packed")
        assert (tmp_path / "packed").stat().st_size < most, threads
        assert not on(3, binary, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == data


def padded_folders(folders: int, places: int) -> bytes:
    """A map in folders with as many places each, and lines that are all filled up with blanks to 80 letters."""
    r, out = random.Random(5), []
    for k in range(folders):
        x, y = r.randrange(60 * 10**6, 99 * 10**6), r.randrange(10**7, 6 * 10**7)
        out += [b"<Folder>", b"<name>Run %05d </name>" % (k * 7), b"<open>0</open>", b"<longitude>-%d.%06d</longitude>" % divmod(x, 10**6), b"<latitude>%d.%06d</latitude>" % divmod(y, 10**6)]
        for j in range(places):
            out += [b"<Placemark>", b"<styleUrl>#style</styleUrl>", b"<Polygon>", b"<coordinates>"]
            out += [b"-%d.%05d,%d.%05d,%d" % (x // 10**6, (x // 10 + a * 4000 + j * 7) % 10**5, y // 10**6, (y // 10 + b * 4000) % 10**5, 15000 + j * 500) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            out += [b"</coordinates>", b"</Polygon>", b"</Placemark>"]
        out.append(b"</Folder>")
    return b"".join(line.ljust(80) + b"\n" for line in out)


def test_folders_end_where_the_last_ones_did(binary, other_binary, tmp_path):
    """Path 4: whether another place follows or the folder ends is seen neither from the bytes before, which are blanks, nor from the longest match. The distance to the last folder's end knows
    it, once it is kept for being right at such bytes. This took 11,225 bytes on one thread and 12,912 on 16."""
    data = padded_folders(500, 9)
    (tmp_path / "in").write_bytes(data)
    for one, other in ((binary, other_binary), (other_binary, binary)):
        for threads, most in ((1, 10_900), (16, 12_600)):
            assert not on(threads, one, "c", tmp_path / "in", tmp_path / "packed")
            assert (tmp_path / "packed").stat().st_size < most, threads
            assert not on(3, other, "d", tmp_path / "packed", tmp_path / "back")
            assert (tmp_path / "back").read_bytes() == data


def padded_walls(count: int) -> bytes:
    """Four sides to each of `count` walls, as maps have them in XML, in lines that are filled up to 80 letters. The same lines come every 15, but for the numbers."""
    rng, out = random.Random(6), []
    for k in range(count):
        west, east = (f"{rng.uniform(-105.3, -105.2):.8g}" for _ in range(2))
        south, north = (f"{rng.uniform(39.9, 40):.7g}" for _ in range(2))
        top, around = f"{rng.uniform(1600, 1800):.2f}", [(west, south), (east, south), (east, north), (west, north)]
        out += ["<Placemark>", f"<name>wall {k}</name>", "<styleUrl>#wall</styleUrl>", "<MultiGeometry>"]
        for one, two in zip(around, around[1:] + around[:1]):
            out += ["<Polygon>", "<extrude>0</extrude>", "<altitudeMode>absolute</altitudeMode>", "<outerBoundaryIs>", "<LinearRing>", "<coordinates>"]
            out += [f"{x},{y},{z}" for (x, y), z in zip((one, two, two, one, one), ("-999", "-999", top, top, "-999"))]
            out += ["</coordinates>", "</LinearRing>", "</outerBoundaryIs>", "</Polygon>"]
        out += ["</MultiGeometry>", "</Placemark>"]
    return "".join(line.ljust(80) + "\n" for line in out).encode()


def test_padded_lines_are_read_like_rows_of_pixels(binary, other_binary, tmp_path):
    """Lines of one length pass for rows of a picture, and are packed with that list of contexts. The distances that are kept for being right at dear bytes have to be asked there, too.
    Without them this took 11,268 bytes on one thread and 11,526 on 16."""
    data = padded_walls(600)
    (tmp_path / "in").write_bytes(data)
    for one, other in ((binary, other_binary), (other_binary, binary)):
        for threads in 1, 16:
            assert not on(threads, one, "c", tmp_path / "in", tmp_path / "packed")
            assert (tmp_path / "packed").stat().st_size < 10_400, threads
            assert not on(3, other, "d", tmp_path / "packed", tmp_path / "back")
            assert (tmp_path / "back").read_bytes() == data


def tones(loud: float, noise: float) -> bytes:
    """Nine tones that fade away, in two channels: the second is `loud` times as loud as the first."""
    g, t = np.random.default_rng(3), np.arange(70_000) / 48_000
    x = np.zeros(len(t))
    for _ in range(9):
        at, f = g.uniform(0, t[-1] * 0.8), g.uniform(200, 3000)
        u = np.clip(t - at, 0, None)
        x += np.where(t > at, g.uniform(800, 6000) * np.exp(-u * g.uniform(3, 20)) * np.sin(2 * np.pi * f * u), 0)
    return np.stack([np.round(x + g.normal(0, noise, len(t))), np.round(x * loud + g.normal(0, noise, len(t)))], 1).astype("<i2").tobytes()


@pytest.mark.parametrize("loud, noise, most", [(1, 0.3, 42_000), (1, 2, 70_500), (0.98, 0.3, 42_000)])
def test_two_channels_that_are_nearly_one(binary, tmp_path, loud, noise, most):
    """Path 2: two channels that say the same are better taken as one, with more of the samples before. They were recognized as two and taken as such without a trial, for 44,350 and 72,320 bytes.
    The third one, as a single channel, was taken for sound that a lossy codec had put out, and nobody asked whether that pays: 57,433 bytes."""
    assert size_of(binary, tmp_path, tones(loud, noise)) < most


@pytest.mark.parametrize("fall, form, most", [(0.05, "<f4", 28_000), (0.6, "<f4", 21_000), (0.6, "<i4", 20_000)])
def test_coarse_sound_in_long_words_is_no_picture(binary, tmp_path, fall, form, most):
    """Path 18: a bell that once was sampled with 8 bits, in words of 4 bytes. It has so few values that it was taken for colors, without asking whether they do better in order of size, as numbers.
    That took 58,768, 30,030 and 29,439 bytes. The port to Rattle found it."""
    g, t = np.random.default_rng(9), np.arange(95_000) / 11_025
    x = np.zeros(len(t))
    for f in (110, 223, 361, 520, 811, 1290):
        x += np.exp(-t * fall * g.uniform(0.5, 1.5)) * np.sin(2 * np.pi * f * t + g.uniform(0, 6)) * g.uniform(0.4, 1)
    v = np.round(np.round(x / np.abs(x).max() * 120 + g.normal(0, 0.4, len(t))) * 53.76)
    assert size_of(binary, tmp_path, (v / 32768 if form == "<f4" else v * 65536).astype(form).tobytes()) < most


def files_that_come_again(size: int, seed: int = 4) -> bytes:
    """Like an archive of programs: 60 files of 2 to 90 KB in any order, most of them several times, with a few bytes changed here and there."""
    rng = random.Random(seed)
    program = part_of_a_program("code") + part_of_a_program("a table")
    files, out, length = [], [], 0
    for _ in range(60):
        n = rng.randrange(2000, 90_000)
        at = rng.randrange(len(program) - n)
        files.append(program[at:at + n])
    while length < size:
        f = bytearray(rng.choice(files))
        for _ in range(rng.randrange(4)):
            at = rng.randrange(len(f) - 40)
            f[at:at + rng.randrange(1, 40)] = rng.randbytes(rng.randrange(1, 40))
        out.append(bytes(f))
        length += len(f)
    return b"".join(out)[:size]


def on(threads: int, *command) -> int:
    return subprocess.run([str(c) for c in command], capture_output=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": str(threads)}).returncode


def test_parts_are_told_of_each_other(binary, other_binary, tmp_path):
    """Threads code long data in parts, and none sees what the others have, so what came again in another part was learned anew: this took 3.4 times as much on 16 threads as on
    one, and 1.8 times on 3. Now the packer names those places. Any number of threads restores them."""
    data = files_that_come_again(12_000_000)
    (tmp_path / "in").write_bytes(data)
    sizes = {}
    for threads in (1, 3, 16):
        assert not on(threads, binary, "c", tmp_path / "in", tmp_path / f"by {threads}")
        sizes[threads] = (tmp_path / f"by {threads}").stat().st_size
        for by, back in ((binary, 1), (other_binary, 2), (binary, 7), (other_binary, 16)):
            assert not on(back, by, "d", tmp_path / f"by {threads}", tmp_path / "back")
            assert (tmp_path / "back").read_bytes() == data, (threads, back)
    assert sizes[3] < 1.02 * sizes[1] and sizes[16] < 1.2 * sizes[1], sizes
    assert not on(16, other_binary, "c", tmp_path / "in", tmp_path / "other")
    assert (tmp_path / "other").read_bytes() == (tmp_path / "by 16").read_bytes(), "another processor names other places"


def outlines(size: int, seed: int = 5) -> bytes:
    """Like a map for a globe viewer: outlines of 100 points each, and most are one of the last few again, now and then with some points moved."""
    rng = random.Random(seed)

    def point() -> str:
        return (f"          -{rng.randrange(60, 130)}.{rng.randrange(10**12):012d},{rng.randrange(20, 50)}.{rng.randrange(10**12):012d},"
                f"{rng.randrange(1000)}.{rng.randrange(1000):03d}\n")
    kept, out, length = [[point() for _ in range(100)] for _ in range(6)], [], 0
    while length < size:
        one = list(rng.choice(kept))
        if rng.random() < .15:
            for _ in range(rng.randrange(1, 4)):
                one[rng.randrange(100)] = point()
            kept[rng.randrange(6)] = one
        out.append("<outline>\n" + "".join(one) + "</outline>\n")
        length += len(out[-1])
    return "".join(out).encode()[:size]


def test_parts_are_not_told_what_they_have_themselves(binary, tmp_path):
    """Stretches were named though a part's own matches covered nearly all of them. A real map took 73,721 bytes on 8 threads, and takes 55,108 now;
    this one took 8% more on 4 threads than on one, and 13% more on 16."""
    data = outlines(12_000_000)
    (tmp_path / "in").write_bytes(data)
    sizes = {}
    for threads in (1, 4, 16):
        assert not on(threads, binary, "c", tmp_path / "in", tmp_path / "packed")
        sizes[threads] = (tmp_path / "packed").stat().st_size
        assert not on(3, binary, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == data
    assert sizes[4] < 1.04 * sizes[1] and sizes[16] < 1.09 * sizes[1], sizes


def test_damage_to_what_parts_are_told(parted_binary, tmp_path):
    """A place that isn't there yet would make threads wait for each other for good, and one outside of all parts would be read. So each is looked at, and all numbers of threads
    come to the same end."""
    data = files_that_come_again(400_000)
    (tmp_path / "in").write_bytes(data)
    assert not on(16, parted_binary, "c", tmp_path / "in", tmp_path / "packed")
    packed = (tmp_path / "packed").read_bytes()
    rng = random.Random(9)
    for _ in range(60):
        bad = bytearray(packed)
        for _ in range(rng.choice((1, 1, 3))):
            bad[rng.randrange(12, len(bad))] ^= 1 << rng.randrange(8)
        (tmp_path / "damaged").write_bytes(bad)
        ends = [on(threads, parted_binary, "d", tmp_path / "damaged", tmp_path / "out") for threads in (1, 3, 16)]
        assert ends == [1] * 3, ends


def test_parts_take_the_memory_that_the_block_names(binary, tmp_path):
    """All parts that are told of each other are open at once, each with a predictor of its own, even on one thread. That isn't within the 6 bytes for each byte that all paths may take."""
    (tmp_path / "in").write_bytes(files_that_come_again(66_000_000))                       # 3 blocks, of 22 MB
    assert not on(16, binary, "c", tmp_path / "in", tmp_path / "packed")
    packed, at, named = (tmp_path / "packed").read_bytes(), 4, []

    def number():
        nonlocal at
        v = shift = 0
        while True:
            at += 1
            v |= (packed[at - 1] & 127) << shift
            shift += 7
            if packed[at - 1] < 128:
                return v

    number()
    while size := number():
        mib, listed = number(), number()
        named.append(mib)
        if listed:                                                                         # what is copied from earlier blocks
            number()
            at += 4 + listed
        at += size
    ask = "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, capture_output=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)"
    r = subprocess.run([sys.executable, "-I", "-c", ask, binary, "d", tmp_path / "packed", tmp_path / "back"], env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True,
                       check=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == (tmp_path / "in").read_bytes()
    assert int(r.stdout) >> 10 <= max(named) <= 700, (r.stdout, named)


def test_a_cut_stream_that_comes_twice(binary, tmp_path):
    """Packed streams are opened where they are whole, and what lies between them is packed by itself. Here the first copy lacks its beginning, so only the second was opened, and nobody
    saw that it was the first one again: 1,206,662 bytes, for 1,300,000. Found while the packer was ported to Rattle."""
    stream = zlib.compress(some_words(random.Random(5), 400_000), 6)[:700_000]
    data = (stream * 2)[100_000:]
    (tmp_path / "in").write_bytes(data)
    assert not on(4, binary, "c", tmp_path / "in", tmp_path / "packed") and not on(1, binary, "d", tmp_path / "packed", tmp_path / "back")
    assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "packed").stat().st_size < 705_000


def test_curves_that_come_again_far_away(binary, tmp_path):
    """Numbers and pictures are foretold from what is next to them. Tables of curves in a program came again some 100 KB away, which the windows that chose didn't show, and took twice what they do as bytes."""
    draw = np.random.default_rng(12)
    def table():
        rows = int(draw.integers(200, 400))                  # all of the same height would be a film
        steps = np.cumsum(draw.normal(0, 3, (rows, 256)), axis=1) + np.cumsum(draw.normal(0, 2, (rows, 1)), axis=0)
        return np.clip(128 + steps, 0, 255).astype(np.uint8).tobytes()
    tables = [table() for _ in range(5)]
    data = b"".join(tables[k] for k in (0, 1, 2, 3, 4, 2, 0, 4, 1, 3, 0, 2))
    (tmp_path / "in").write_bytes(data)
    assert not on(4, binary, "c", tmp_path / "in", tmp_path / "packed") and not on(1, binary, "d", tmp_path / "packed", tmp_path / "back")
    assert (tmp_path / "back").read_bytes() == data
    (tmp_path / "in").write_bytes(b"".join(tables))
    assert not on(4, binary, "c", tmp_path / "in", tmp_path / "once")
    once, all_ = (tmp_path / "once").stat().st_size, (tmp_path / "packed").stat().st_size
    assert all_ < once * 1.3, (once, all_)


def test_a_picture_whose_rows_are_as_they_are(binary, tmp_path):
    """Half of the PNG files on one system undo nothing: way 0 before each row. Those weren't taken for pictures, so the photo inside was packed like any bytes. Found by the port to Rattle."""
    draw, wide, high = np.random.default_rng(6), 480, 360
    y, x = np.mgrid[:high, :wide]
    photo = np.stack([128 + 60 * np.sin(x / (31 + 7 * c)) * np.cos(y / (23 + 5 * c)) + 25 * np.sin((x + y) / 11) for c in range(3)], axis=2) + draw.normal(0, 1.5, (high, wide, 1))
    pixels = np.clip(photo, 0, 255).astype(np.uint8).reshape(high, -1)
    (tmp_path / "bare").write_bytes(pixels.tobytes())
    (tmp_path / "in").write_bytes(b"before" + zlib.compress(np.concatenate([np.zeros((high, 1), np.uint8), pixels], axis=1).tobytes(), 9) + b"behind")
    size = {}
    for name in ("bare", "in"):
        assert not on(4, binary, "c", tmp_path / name, tmp_path / "packed") and not on(1, binary, "d", tmp_path / "packed", tmp_path / "back")
        assert (tmp_path / "back").read_bytes() == (tmp_path / name).read_bytes()
        size[name] = (tmp_path / "packed").stat().st_size
    assert size["in"] < size["bare"] + 2000, size


@pytest.mark.parametrize("name", [n for n in CASES if len(CASES[n]) >= 24 << 10])
def test_cut_into_pieces(binary, cutting_binary, tmp_path, name):
    """Where a block is cut is up to the packer: any other version restores it."""
    (tmp_path / "in").write_bytes(CASES[name])
    subprocess.run([cutting_binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == CASES[name]


def number_at(b: bytes, at: int):
    v = shift = 0
    while True:
        v, shift, at = v | (b[at] & 127) << shift, shift + 7, at + 1
        if b[at - 1] < 128:
            return v, at


def way(packed: Path):
    """The first way that a file of one block was packed in, and what follows."""
    b = packed.read_bytes()
    assert b[:4] == b"FST5"
    _, at = number_at(b, 4)
    return b[at + 4], b[at + 5:]


def part_of_a_program(kind: str) -> bytes:
    rng = random.Random(3)
    if kind == "code":
        return calls("arm64", 1_600_000)
    if kind == "a table":
        return b"".join(struct.pack("<IIHH", i * 24 + rng.randrange(20), rng.randrange(1 << 14) * 8, rng.randrange(40), 1 << rng.randrange(5)) for i in range(140_000))
    words = [bytes(rng.choice(b"etaoinshrdlu") for _ in range(rng.randrange(4, 12))) for _ in range(3000)]
    return b"".join(b"_ZN%d%s%d%sEv\0" % (len(a), a, len(b), b) for a, b in ((rng.choice(words), rng.choice(words)) for _ in range(70_000)))


@pytest.mark.parametrize("first, second", [("code", "a table"), ("a table", "names"), ("names", "code")])
def test_unlike_parts_are_packed_apart(binary, other_binary, tmp_path, first, second):
    """As one block they got one predictor for both. Every build cuts at the same place.
    Pieces come one after the other, so on several threads they would take longer than one block does: there it isn't cut."""
    alone_on = {t: {**os.environ, "OMP_NUM_THREADS": str(t)} for t in (1, 8)}
    parts = [part_of_a_program(first), part_of_a_program(second)]
    alone = 0
    for part in parts:
        (tmp_path / "in").write_bytes(part)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300, env=alone_on[1])
        alone += (tmp_path / "packed").stat().st_size
    (tmp_path / "in").write_bytes(b"".join(parts))
    for b, name in ((binary, "packed"), (other_binary, "other")):
        subprocess.run([b, "c", tmp_path / "in", tmp_path / name], check=True, capture_output=True, timeout=600, env=alone_on[1])
    assert (tmp_path / "packed").read_bytes() == (tmp_path / "other").read_bytes()
    assert way(tmp_path / "packed")[0] == 26, "packed as one"
    assert (tmp_path / "packed").stat().st_size < alone * 1.005
    subprocess.run([other_binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=600)
    assert (tmp_path / "back").read_bytes() == b"".join(parts)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=600, env=alone_on[8])
    assert way(tmp_path / "packed")[0] != 26, "cut, though eight threads have to wait for each other then"
    subprocess.run([other_binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=600)
    assert (tmp_path / "back").read_bytes() == b"".join(parts)


def size_of(binary, tmp_path, data: bytes) -> int:
    """What it takes, if it comes back."""
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data
    return (tmp_path / "packed").stat().st_size


def some_words(rng, n: int, words=[]) -> bytes:
    if not words:
        same = random.Random(9)                             # not rng: then the words, and so the data of all tests, were those of the test that ran first
        words += [bytes(same.choice(b"etaoinshrdlu") for _ in range(same.randrange(3, 9))) for _ in range(4000)]
    return b" ".join(rng.choice(words) for _ in range(n))


def test_unlike_parts_with_packed_streams_are_packed_apart(binary, tmp_path):
    """Streams are opened piece by piece. When that came first, one stream in 32 MB was enough, and nothing was cut: a part of an archive took 20% more."""
    rng = random.Random(8)
    data = part_of_a_program("names") + b"".join(zlib.compress(some_words(rng, 3000), 6) for _ in range(6)) + part_of_a_program("code")
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert way(tmp_path / "packed")[0] == 26 and (tmp_path / "packed").stat().st_size < 805_877 * .93       # that is what it took as one
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("before, behind", [(0, 0), (0, 40_000), (40_000, 0)])
def test_no_cut_within_a_packed_stream(binary, cutting_binary, tmp_path, before, behind):
    """The first part of the stream is one line over and over, so its bytes are unlike those that follow. Cut there, the rest couldn't be opened, and all took up to 54% more."""
    rng = random.Random(8)
    table = part_of_a_program("a table")[:40_000]
    data = table[:before] + zlib.compress((some_words(rng, 150) + b"\n") * 2000 + some_words(rng, 30_000), 6) + table[:behind]
    (tmp_path / "in").write_bytes(data)
    for b, name in ((binary, "whole"), (cutting_binary, "cut")):
        subprocess.run([b, "c", tmp_path / "in", tmp_path / name], check=True, capture_output=True, timeout=300)
        subprocess.run([binary, "d", tmp_path / name, tmp_path / "back"], check=True, capture_output=True, timeout=300)
        assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "cut").stat().st_size < (tmp_path / "whole").stat().st_size * 1.01


@pytest.mark.parametrize("lines", [500, 1000, 2000, 4000])
def test_no_cut_within_the_first_block_of_a_stream(binary, cutting_binary, tmp_path, lines):
    """The packer sees that a stream goes on behind a cut if a block of it lies before. Where the cut was in the first block it saw nothing, and the rest of the stream was stored: 44% more."""
    rng = random.Random(8)
    data = part_of_a_program("a table")[:40_000] + zlib.compress((some_words(rng, 150) + b"\n") * lines + some_words(rng, 30_000), 6)
    (tmp_path / "in").write_bytes(data)
    for b, name in ((binary, "whole"), (cutting_binary, "cut")):
        subprocess.run([b, "c", tmp_path / "in", tmp_path / name], check=True, capture_output=True, timeout=300)
        subprocess.run([binary, "d", tmp_path / name, tmp_path / "back"], check=True, capture_output=True, timeout=300)
        assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "cut").stat().st_size < (tmp_path / "whole").stat().st_size * 1.01


@pytest.mark.parametrize("kind", ["log", "codes", "measurements", "few symbols"])
def test_text_in_a_stream_is_packed_like_any_other(binary, tmp_path, kind):
    """The ways for text, for numbers with needless digits and for few symbols were tried for a file only, and not for what a stream held: some zipped tables took 78% more than they do now."""
    rng = random.Random(8)
    text = {"log": lambda: b"\n".join(b"%d %s %06x" % (k * 7, rng.choice([b"opened", b"closed", b"moved"]), rng.randrange(1 << 24)) for k in range(12_000)),
            "codes": lambda: b"".join(b"0x%02X\t0x%04X\t# %s\n" % (k & 255, k * 3 + rng.randrange(3), rng.choice([b"LETTER", b"DIGIT", b"SIGN"])) for k in range(12_000)),
            "measurements": lambda: b"".join(b"%.17g,%.17g\n" % (rng.randrange(10**6) / 1000, rng.randrange(10**5) / 100) for _ in range(8_000)),
            "few symbols": lambda: bytes(rng.choice(b"ACGT") for _ in range(200_000))}[kind]()
    sizes = []
    for data in text, zlib.compress(text, 6), bz2.compress(text, 9):
        (tmp_path / "in").write_bytes(data)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
        subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
        assert (tmp_path / "back").read_bytes() == data
        sizes.append((tmp_path / "packed").stat().st_size)
    assert sizes[1] <= sizes[0] * 1.02 + 1200                # with notes on where that packer chose otherwise
    assert sizes[2] <= sizes[0] * 1.02 + 200


@pytest.mark.parametrize("pix,packed,empty,much", [(3, False, 0, 1.15), (4, False, 0, 1.15), (1, False, 0, 1.15), (3, True, 0, 1.15), (4, True, 0, 1.15), (1, True, 0, 1.15), (3, True, 300, 1.35), (4, True, 300, 1.2)])
def test_colors_in_any_order(binary, tmp_path, pix, packed, empty, much):
    """The colors of a map say nothing about which are close, but the picture does. Numbered in that order it takes about as much as the same picture of plain numbers, and took 1.4 to 1.8 times as much.
    With an empty top, whose pixels look the same for any width, the width was wrong too."""
    shape = (1200, 1000, 200) if pix == 1 else (600, 700, 900)
    picture, numbers = colored(*shape, pix, empty), colored(*shape, 0, empty)
    data = zlib.compress(b"".join(b"\0" + row.tobytes() for row in picture), 6) if packed else picture.tobytes()
    assert size_of(binary, tmp_path, data) < much * size_of(binary, tmp_path, numbers.tobytes()) + pix * shape[2] + 300


def test_colors_within_an_archive(binary, tmp_path):
    """There the picture lies one level deeper than in a file of its own, where most searches are over. Level 1, since the others begin with a block that isn't packed, and such streams aren't opened yet."""
    picture = zlib.compress(b"".join(b"\0" + row.tobytes() for row in colored(600, 700, 900, 3)), 6)
    words = some_words(random.Random(3), 60_000)
    box = io.BytesIO()
    with zipfile.ZipFile(box, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("map.png", b"\x89PNG" + picture); z.writestr("notes.txt", words)
    alone = size_of(binary, tmp_path, colored(600, 700, 900, 0).tobytes()) + size_of(binary, tmp_path, words)
    assert size_of(binary, tmp_path, box.getvalue()) < 1.1 * alone + 3 * 900 + 1500


@pytest.mark.parametrize("within", [False, True])
def test_a_packed_picture_in_much_text(binary, tmp_path, within):
    """The two were taken for text, which the picture is only a hundredth of, and it stayed packed: 25% more. In a file of its own, and in a stream."""
    text = b"".join(b"  <row id=%d>\n    <name>%s</name>\n    <state>open</state>\n  </row>\n" % (k, w) for k, w in enumerate(some_words(random.Random(7), 26_000).split()))
    picture = zlib.compress(b"".join(b"\0" + row.tobytes() for row in colored(90, 250, 250, 3)), 9)
    assert 15_000 < len(picture) < len(text) / 90
    data = text + picture + text[:5000]
    if within: data = b"PK" + zlib.compress(data, 6)
    assert size_of(binary, tmp_path, data) < size_of(binary, tmp_path, text) + size_of(binary, tmp_path, picture) + 700



@pytest.mark.parametrize("ahead", [False, True])
def test_scanned_pages_are_opened(binary, tmp_path, ahead):
    """What a fax machine packs is a third smaller when it is opened. There are two ways to write one, and programs that make documents use both."""
    data = scan_pages(3, 1200, 900, ahead)
    out = packed_size(binary, tmp_path, data)
    assert (tmp_path / "packed").read_bytes()[4:].find(b"stream") < 0
    assert out < len(data) * 0.72, out                      # 0.93 while it stayed packed


def test_small_scanned_letters_share_what_is_learned(binary, tmp_path):
    """Letters of a page, each a picture of its own with its size in the text before it: 200 of them took 4,237 bytes as part of the text."""
    out = packed_size(binary, tmp_path, scan_pages(200, 20, 30, packed=False))
    assert out < 4000, out


def names_in_two_bytes(count: int = 3000) -> bytes:
    """A list with names in Cyrillic letters. The two numbers before some of them happen to be a width of up to 16 points and as many rows as the name has letters."""
    rng = random.Random(4)
    out = []
    for k in range(count):
        name = "".join(rng.choice("абвгдежзиклмнопрстуфхцчшыюя") for _ in range(rng.randint(8, 20)))
        sizes = (rng.randint(9, 16), len(name)) if k % 3 == 1 else (rng.randint(0, 23), rng.randint(0, 59))
        out.append('{"id": %d, "born": "%02d:%02d", "name": "%s", "state": "open"},\n' % (k, *sizes, name))
    return "".join(out).encode()


def test_words_of_two_bytes_a_letter_are_no_pictures(tmp_path):
    """Names in Cyrillic letters after two numbers passed for small pictures, 32 of 1000 here, and taking them out made a file 3% larger. Real pictures between the same words are found."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n);
    const PtList l = pt_find(in, n);
    printf("%lld", (long long)l.n);
    return 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    names = names_in_two_bytes()
    for data, count in (names, 0), (names[:50_000] + scan_pages(200, 20, 30, packed=False) + names[50_000:], 200):
        (tmp_path / "in").write_bytes(data)
        found = int(subprocess.run([exe, tmp_path / "in"], check=True, capture_output=True, text=True, timeout=60).stdout)
        assert (found == 0) if not count else (count * 0.9 < found <= count), found


def test_large_scans_are_packed_in_parts(binary, tmp_path):
    """Each part has a predictor of its own, so that several threads can work on them. What comes out is the same on any number of threads."""
    data = scan_pages(5, 500, 3000, seed=8, margin=4500)
    sizes, packed = [], []
    for threads in 1, 4:
        sizes.append(packed_size(binary, tmp_path, data, threads)); packed.append((tmp_path / "packed").read_bytes())
    assert packed[0] == packed[1]
    assert sizes[0] < len(data) * 0.7, sizes

@pytest.mark.parametrize("seed, most", [(271, 9900), (225, 8500), (161, 8420)])
def test_short_tables_are_tried_in_full(binary, tmp_path, seed, most):
    """Two ways for text are close on short windows, and below 96 KB there was no longer one to decide. They took 10,148, 8,639 and 8,553 bytes."""
    g = np.random.default_rng(seed)
    columns, rows = int(g.integers(6, 22)), int(g.integers(150, 500))
    wide = g.integers(6, 11, columns)
    values = np.stack([10.0 ** g.uniform(2, w - 2) * np.exp(np.cumsum(g.normal(0, g.choice([0.002, 0.01, 0.05]), rows))) for w in wide], 1).round().astype(int)
    table = "".join(f"{1950 + i / 12:10.3f}" + "".join(f"{x:{w + 1}d}" for x, w in zip(row, wide)) + "\n" for i, row in enumerate(values))
    assert size_of(binary, tmp_path, table.encode()) < most


@pytest.mark.parametrize("seed", [100, 146, 223])
def test_quiet_sound_is_no_picture_of_cosines(binary, tmp_path, seed):
    """Where sound fades out, some 80 of its bytes pass for one now and then, and even take a bit less so. But to take them out shifts all that follows, which made such sounds up to 22% larger."""
    g, n = np.random.default_rng(seed), 150_000
    channels, wide, loud, t = int(g.integers(1, 5)), int(g.choice([2, 3, 4])), 2 ** g.uniform(1, 9), np.arange(150_000)
    fade = np.clip(np.abs(t / n - g.uniform(0.2, 0.8)) * g.uniform(2, 8), 0, 1)
    x = np.stack([loud * fade * np.sin(t / g.uniform(5, 80) + i) + g.normal(0, g.uniform(0.2, 3), n) * fade for i in range(channels)], 1).round().astype("<i4")
    size_of(binary, tmp_path, x.view(np.uint8).reshape(n, channels, 4)[:, :, :wide].tobytes())
    packed = (tmp_path / "packed").read_bytes()
    at = 4
    while packed[at] & 128: at += 1
    assert packed[:4] == b"FST5" and packed[at + 5] != 24    # behind the length and a checksum comes the path


@pytest.mark.parametrize("form", SORTED)
def test_blocks_of_bzip2_are_opened(binary, tmp_path, form):
    """They were stored as they are. The text of a block that is damaged or cut stays packed, and the others are opened."""
    sizes = []
    for data in sorted_streams(form)[::-1]:
        (tmp_path / "in").write_bytes(data)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
        subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
        assert (tmp_path / "back").read_bytes() == data
        sizes.append((tmp_path / "packed").stat().st_size)
    left = {"from its middle": 25_000, "without its end": 25_000, "one bit is wrong": 25_000, "by another packer": 2_000, "in a table": 9_000}.get(form, 200)       # what stays packed, and the table
    assert sizes[1] <= sizes[0] * 1.03 + left


@pytest.mark.parametrize("before, behind", [(1, 0), (0, 1), (1, 1)])
def test_streams_that_repeat_at_an_end(binary, tmp_path, before, behind):
    """Numbers pass for a packed stream here and there, and are told from one by their bytes, which aren't like noise. Nor are those of a stream where the text repeats: a first version looked at the
    beginning only, and left such streams packed."""
    rng = random.Random(8)
    line = (some_words(rng, 150) + b"\n") * 1200
    data = zlib.compress(line * before + some_words(rng, 400_000) + line * behind, 6)
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "packed").stat().st_size < 0.9 * len(data)


def test_two_windows_do_not_decide_for_long_data(binary, tmp_path):
    """From 8 MB on, two windows were coded both ways to foresee what suits all of it. Here they lie in lists of names, and the rest is records: those made sorting look better, and one
    archive of 32 MB took 25% more. What isn't text goes to the predictor now, which did better on 110 of 110 long files and parts of archives."""
    names, records = part_of_a_program("names"), part_of_a_program("a table")
    data = bytearray((records * 6)[:9_000_000])
    for k in (1, 5):
        at = len(data) * k // 8 - 60_000
        data[at:at + 230_000] = names[k // 5 * 230_000:][:230_000]
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "packed").stat().st_size < 1_027_560 * .95                    # what it took by sorting
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data


def test_a_stream_right_behind_a_cut_is_opened(binary, tmp_path):
    """The bytes change where the stream begins, and the best cut by them was a few bytes behind that. Then the stream couldn't be opened, and one archive took 23% more."""
    rng = random.Random(8)
    stream = zlib.compress(some_words(rng, 900_000), 6)
    data = part_of_a_program("a table") + b"\x1f\x8b\x08\0\0\0\0\0\2\3" + stream[2:-4] + bytes(8)
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "packed").stat().st_size < len(stream) * .9
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data


def test_sentences_that_come_back_are_not_parted(binary, tmp_path):
    """What the messages of a program say in four languages, each behind the English ones. The letters of each language are others, and that made a cut look good. But then all the
    English was learned twice: such archives took up to 35% more."""
    rng = random.Random(8)
    english = [some_words(rng, rng.randrange(5, 30)) for _ in range(9000)]
    data = bytearray()
    for first in (0x80, 0xA0, 0xC0, 0xE0):
        words = [bytes(rng.randrange(first, first + 12) for _ in range(rng.randrange(3, 9))) for _ in range(2000)]
        for e in english:
            data += e + b"\0" + b" ".join(rng.choice(words) for _ in range(rng.randrange(2, 9))) + b"\0"
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert way(tmp_path / "packed")[0] != 26, "cut"
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data


@pytest.mark.parametrize("stray", [0, .6])
def test_targets_called_from_far_apart_are_found(binary, tmp_path, stray):
    """20,000 functions, each called two or three times from anywhere in 3 MB. A sample of windows saw nearly all of them once, so nothing seemed to repeat. And no other
    byte may be taken for one that stands before a distance, though by chance some look a little like it."""
    rng = random.Random(5)
    n = 3_000_000
    b = bytearray(program(n, 5, 4).replace(b"\xe8", b"\xe9"))
    starts = [rng.randrange(n) for _ in range(20_000)]
    at = 0
    while (at := at + 5 + rng.randrange(80)) + 5 <= n:
        b[at:at + 5] = b"\xe8" + (rng.randbytes(4) if rng.random() < stray else struct.pack("<i", rng.choice(starts) - at - 5))
    (tmp_path / "in").write_bytes(b)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    path, rest = way(tmp_path / "packed")
    assert path == 8 and rest[:4] == bytes([4, 0, 1, 0])                   # 4 bytes, the low one first
    assert [c for c in range(256) if rest[5 + (c >> 3)] >> (c & 7) & 1] == [0xE8]
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == b


def test_long_program(binary, other_binary, tmp_path):
    """Over 2 MB the byte predictor has larger tables, and is coded in parts. Programs are what it is for: here, the two builds themselves."""
    data = binary.read_bytes() + other_binary.read_bytes()
    assert len(data) > 3 << 20
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    for one, other, pack, unpack in ((binary, other_binary, 1, 16), (other_binary, binary, 16, 1)):
        subprocess.run([str(one), "c", str(src), str(packed)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(pack)))
        subprocess.run([str(other), "d", str(packed), str(back)], check=True, capture_output=True, timeout=120, env=dict(os.environ, OMP_NUM_THREADS=str(unpack)))
        assert back.read_bytes() == data


@pytest.mark.parametrize("start", [b"FST1", b"FST4", b"FST9", b"FS", b""])
def test_other_versions_are_refused(binary, tmp_path, start):
    """An older version's stream isn't damaged, and the message says so."""
    packed, back = tmp_path / "packed", tmp_path / "back"
    packed.write_bytes(start + bytes(range(60)) * (len(start) == 4))
    r = subprocess.run([str(binary), "d", str(packed), str(back)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and not back.exists()
    assert ("older version" in r.stderr) == (start in (b"FST1", b"FST4"))


def test_numbers_in_text_with_any_row_end(tmp_path):
    """The table of numbers in a text has a row for each byte of one kind. The search once chose the digit 7, which numbers hold too, so the
    decoder counted other rows than the encoder. The search seldom does that, so here the coder is called with every byte."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n), *const back = malloc(n + 32);
    int wrong = 0;
    for (int k = 0; k < 512; k++) {
        const int R = k >> 1;
        g_threads = k & 1 ? 4 : 1;                    // the numbers are coded in segments, as many as there are threads
        Buf b = {0};
        text_encode(in, n, R, &b);
        jmp_buf fault;
        volatile int bad = 1;
        memset(back, 0, n);
        if (!setjmp(fault)) { g_fault = &fault; Rd r = {b.p, b.n, 0}; text_decode(&r, back, n); bad = memcmp(in, back, n) != 0; }
        g_fault = NULL;
        if (bad) printf("%d ", R), wrong++;
        free(b.p);
    }
    return wrong > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    rng = random.Random(3)
    lines = [f"{rng.randint(-999, 999)};{rng.random() * 90:.2f} x{rng.randint(0, 99):03d}-{rng.randint(10**15, 10**16)}.7" for _ in range(300)]
    for name, data in {"rows": "\n".join(lines).encode(), "csv": csv_numbers(300), "text": text(3000), "digits": b"7" * 50 + b"-.7-7.7" * 60}.items():
        (tmp_path / "in").write_bytes(data)
        for junk in ("0", "85"):
            env = dict(os.environ, MALLOC_PERTURB_=junk, GLIBC_TUNABLES=f"glibc.malloc.perturb={junk}")
            r = subprocess.run([str(exe), str(tmp_path / "in")], capture_output=True, text=True, timeout=60, env=env)
            assert r.returncode == 0, (name, junk, "not restored with these bytes at the end of rows: " + r.stdout, r.stderr[-300:])


def test_every_list_in_both_directions(tmp_path):
    """The byte predictor has five lists of contexts, and each can code from the end to the start. The search takes most of them seldom, so here
    all of them code data of many lengths, alone and in parts. The race that chooses keeps what it made of short data, which has to come back too."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
static int wrong(const uint8_t *in, int64_t n, int list, uint8_t *back) {
    Buf b = {0};
    put_u64(&b, READ_LAST + list);
    mix_encode(in, n, list, &b);
    jmp_buf fault;
    volatile int bad = 1;
    memset(back, 0, n);
    if (!setjmp(fault)) { g_fault = &fault; Rd r = {b.p, b.n, 0}; bwt_decode(&r, back, n); bad = memcmp(in, back, n) != 0; }
    g_fault = NULL;
    if (bad) printf("%lld bytes, list %d, %d threads; ", (long long)n, list, g_threads);
    free(b.p);
    return bad;
}
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t all;
    uint8_t *const in = slurp(argv[1], &all), *const back = malloc(all + 32);
    static const int64_t size[] = {1, 2, 3, 4, 7, 255, 256, 257, 1000, 4096, 5000, 16383, 16384, 16385, 70001};
    int bad = 0;
    for (g_threads = 1; g_threads <= 4; g_threads += 3) {
        for (int k = 0; k < 15; k++) for (int64_t at = 0; at + size[k] <= all; at += all / 2 + 1) {
            bad += wrong(in + at, size[k], mix_list(in + at, size[k]), back);          // the first call takes what the race kept
            for (int list = 0; list < 2 * LN_LISTS; list++) bad += wrong(in + at, size[k], list, back);
        }
        for (int list = 1; list < 2 * LN_LISTS; list += 4) bad += wrong(in, all, list, back);
    }
    g_threads = 1;
    const int one = mix_list(in, all);
    g_threads = 4;
    if (mix_list(in, all) != one) { printf("the choice depends on the threads; "); bad++; }
    if (argc > 2 && argv[2][0] == 'b' && one < LN_LISTS) { printf("not backward but %d; ", one); bad++; }
    if (argc > 2) {                                        // and what the race has chosen from a part of the data is not much worse than any
        int64_t takes[2 * LN_LISTS], least = INT64_MAX;
        for (int list = 0; list < 2 * LN_LISTS; list++) { Buf b = {0}; mix_encode(in, all, list, &b); takes[list] = b.n; if (b.n < least) least = b.n; free(b.p); }
        if (takes[one] * 100 > least * 108) { printf("list %d takes %lld bytes and the best one %lld; ", one, (long long)takes[one], (long long)least); bad++; }
    }
    return bad > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    rng = random.Random(8)
    known = [rng.randbytes(3) for _ in range(3000)]             # either end tells the rest. A list that takes 10% more was chosen here, as others were out after 2 KB
    ahead = b"".join(rng.randbytes(1) + known[k] + bytes([k % 251, k // 251]) for k in (rng.randrange(3000) for _ in range(400_000)))
    high = [[rng.randrange(32) << 3 for _ in range(3)] for _ in range(3000)]        # the last two bytes tell the high bits of the three before, whose low bits are noise. So the start tells little of the end: 19% more
    behind = b"".join(bytes([h | rng.getrandbits(3) for h in high[k]] + [k % 251, k // 251]) for k in (rng.randrange(3000) for _ in range(460_000)))
    for name, data, more in (("backward", behind, ["b"]), ("either", ahead, ["e"]), ("text", text(2_200_000), []), ("mixed", csv_numbers(20_000) + rng.randbytes(300_000) + ahead[:1_800_000], [])):
        (tmp_path / "in").write_bytes(data)
        done = subprocess.run([exe, tmp_path / "in", *more], stdout=subprocess.PIPE, text=True, timeout=300)
        assert done.returncode == 0, f"{name}: {done.stdout[:300]}"


def test_trials_are_the_same_on_all_threads(tmp_path):
    """Trials take quicker coders. The threads that help once didn't know that something was a trial, so its size, and with it the choice, depended
    on which thread got the work."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    bwtcm_tables(); reccm_tables(); grid_tables(); df_init();
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n);
    static const int width[] = {2, 4, 8};
    int bad = 0;
    for (int w = 0; w < 3; w++) for (int segments = 1; segments <= 8; segments += 7) {
        Plan pl = {PATH_NUM};
        pl.num.w = width[w]; pl.num.c = 1; pl.num.p = 2; pl.num.S = segments;
        int64_t one = 0;
        for (int k = 0; k < 40; k++) {
            g_threads = k ? 4 : 1; g_trial = 1;
            Buf b = {0};
            num_encode(in, n, pl.num, &b);
            if (!k) one = b.n; else if (b.n != one) { bad++; printf("%d bytes wide, %d segments: %lld and %lld; ", width[w], segments, (long long)one, (long long)b.n); break; }
            free(b.p);
        }
    }
    return bad > 0;
}
""")
    exe = build(tmp_path / "try", "-march=native", f"-I{FAST}", source=tmp_path / "try.c")
    (tmp_path / "in").write_bytes(np.cumsum(np.random.default_rng(4).normal(size=6000)).astype("<f8").tobytes())
    done = subprocess.run([exe, tmp_path / "in"], stdout=subprocess.PIPE, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[:300]


def to_be_loaded(n: int, seed: int = 6) -> bytes:
    """A program as a list of pieces: where each goes, its length, and 16 bytes."""
    p = program(n, seed)
    return b"".join(struct.pack(">IH", 0x1000 + i, 16) + p[i:i + 16] for i in range(0, n - 15, 16))


def names(n: int, seed: int = 8) -> bytes:
    """A library's table of names: numbers and offsets, then words with zeros after them."""
    rng = random.Random(seed)
    words = ("get set value name window size state time event button list item text file view image color string type "
             "number point").split()
    out, at = bytearray(), 0
    while len(out) < n:
        w = "_".join(rng.choice(words) for _ in range(rng.randint(1, 3))).encode()
        at += len(w) + 1
        out += struct.pack("<HHIHHI", rng.choice([1, 1, 1, 5, 9]), rng.randrange(4), at, rng.choice([0, 0, 16, 32]),
                           len(out) >> 4 & 0xFFFF, rng.randrange(12)) + w + bytes(4 - len(w) % 4)
    return bytes(out[:n])


@pytest.mark.parametrize("data, share", [
    (program(1000), 0.75), (program(3000), 0.75), (program(3000, 9, 4), 0.7),   # took zstd's word for it, 1.0 of xz
    (to_be_loaded(20000), 0.7), (to_be_loaded(60000), 0.7),                     # chained records: 0.83 and 0.76
    (names(30000), 0.67), (names(90000), 0.64),                                 # words as codes: 0.70 and 0.66
    (with_gaps(260), 1.0),                                                      # numbers: more than with xz
])
def test_predictor_gets_its_chance(binary, tmp_path, data, share):
    """Ways that were taken without asking the predictor of last bytes, so that small programs came out larger than with xz."""
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=30)
    assert back.read_bytes() == data
    assert packed.stat().st_size <= share * len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))


@pytest.mark.parametrize("kind, share", [
    ("arm", 0.765), ("arm64", 0.765), ("arm64 pages", 0.73), ("power", 0.755), ("power, high byte first", 0.745),
    ("mips, high byte first", 0.762), ("thumb", 0.782), ("riscv", 0.79), ("riscv, two words", 0.75), ("s390", 0.757)])
def test_distances_in_words(binary, tmp_path, kind, share):
    """Calls say how far away a function is, in some of a word's bits. The limits lie halfway to what it takes to code them as they are."""
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[f"calls, {kind}"])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
    assert packed.stat().st_size <= share * len(lzma.compress(src.read_bytes(), preset=9))


@pytest.mark.parametrize("kind, share", [
    ("records", 0.600), ("records, high byte first", 0.596), ("records in any order", 0.659), ("rows with an end", 0.754),
    ("rows with an end, high byte first", 0.765), ("rows with a size", 0.759)])
def test_fields_from_the_last_record(binary, tmp_path, kind, share):
    """A part starts where the last one ended, and a sorted table repeats what the records say. The limits lie halfway to coding them as they are."""
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[f"parts, {kind}"])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30)
    assert packed.stat().st_size <= share * len(lzma.compress(src.read_bytes(), preset=9))


@pytest.mark.parametrize("name, share", [
    ("printed, 17 digits", 0.372), ("printed, 15 places", 0.406), ("printed, of 32 bits", 0.315), ("printed, of 32 bits, 9 digits", 0.360), ("printed, of 32 bits, 8 places", 0.381),
    ("printed, some others", 0.403), ("printed, mostly others", 0.402), ("spelled, base64", 0.667), ("spelled, base64 in lines", 0.688), ("spelled, base64 with a margin", 0.685),
    ("spelled, base64 without an end", 0.672), ("spelled, hex", 0.712), ("spelled, large hex in lines", 0.687), ("spelled, list", 0.636), ("spelled, list in lines", 0.599), ("spelled, escapes", 0.672),
    ("spelled, in itself", 0.779), ("two bytes, text, high byte first", 0.719), ("two bytes, text at an odd place", 0.719), ("two bytes, some other signs", 0.727), ("two bytes, messages", 0.737),
    ("two bytes, strings", 0.743), ("spelled, half bytes", 0.693), ("spelled, not: glyphs", 0.720), ("spelled, not: protein", 0.960), ("spelled, not: names", 0.430), ("spelled, not: digits", 0.331)])
def test_text_that_says_less_than_it_shows(binary, tmp_path, name, share):
    """Needless digits, bytes spelled out in letters, letters that take two bytes. The limits lie halfway to coding the text as it is; what isn't such text stays as it was."""
    src, packed = tmp_path / "in", tmp_path / "packed"
    src.write_bytes(CASES[name])
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30, env=dict(os.environ, OMP_NUM_THREADS="1"))
    assert packed.stat().st_size <= share * len(lzma.compress(CASES[name], preset=9))


@pytest.mark.parametrize("name", ZIPPED)
def test_text_that_says_less_than_it_shows_in_a_stream(binary, tmp_path, name):
    """Such text was looked for in the file only, and not in what a stream held: a zipped drawing with a picture in it took 862,974 bytes, and 421,572 when it wasn't zipped."""
    sizes = []
    for data in CASES[name], CASES[f"zipped, {name}"]:
        src, packed = tmp_path / "in", tmp_path / "packed"
        src.write_bytes(data)
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=30, env=dict(os.environ, OMP_NUM_THREADS="1"))
        sizes.append(packed.stat().st_size)
    assert sizes[1] <= sizes[0] * 1.02 + 60


def test_floats_as_the_c_library_prints_them(tmp_path):
    """The decoder prints numbers itself, so that the digits are the same on any machine. They have to be those of printf, and the numbers those of strtod."""
    source = tmp_path / "floats.c"
    source.write_text(r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void *got(void *p) { return p; }
#include "decimals.h"
static uint64_t s = 88172645463325252ull;
static uint64_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
int main(void) {
    pthread_once(&dc_once, dc_tables);
    long read = 0, printed = 0, wrong = 0;
    for (int i = 0; i < 400000; i++) {
        DcNumber x = {next() % DC_TEN[1 + next() % 18], 1 + (int)(next() % 22)};
        if (!(i & 7)) x.m = (next() % 100000 << next() % 40) % DC_TEN[18];                 // often halfway between two floats
        char t[80], g[80];
        uint8_t u[DC_ROOM], v[DC_ROOM];
        u[dc_write(x, u)] = 0;
        for (int wide = 0; wide < 2; wide++) {
            const DcFloat w = dc_float(x, wide);
            const double d = wide ? strtod((char *)u, NULL) : (double)strtof((char *)u, NULL);
            if (!wide && d < 1.2e-38) continue;
            read++;
            if (d != ldexp((double)w.m, w.e)) { wrong++; continue; }
            const DcForm f = dc_form((int)(next() % DC_STYLES));
            const int n = dc_print(w, f, v);
            v[n] = 0;
            if (!n) continue;
            printed++;
            if (f.style == 2) snprintf(t, sizeof t, "%.*f", f.digits, d);
            else {
                int q = f.digits;
                if (!f.style) for (q = 15; q < 17; q++) { snprintf(t, sizeof t, "%.*g", q, d); if (strtod(t, NULL) == d) break; }
                snprintf(g, sizeof g, "%.*e", q - 1, d);
                const int after = q - 1 - atoi(strchr(g, 'e') + 1);
                snprintf(t, sizeof t, "%.*f", after > 0 ? after : 0, d);
                char *z = t + strlen(t);
                while (z[-1] == '0') *--z = 0;
                if (z[-1] == '.') { *z++ = '0'; *z = 0; }
            }
            wrong += strcmp(t, (char *)v) != 0;
            DcNumber y;
            wrong += dc_short(w, wide, &y) && !dc_same(dc_float(y, wide), w);
        }
    }
    printf("%ld read, %ld printed, %ld wrong", read, printed, wrong);
    return wrong || read < 700000 || printed < 300000;
}
""")
    program = build(tmp_path / "floats", f"-I{FAST}", "-Wno-unused-function", source=source)
    done = subprocess.run([str(program)], timeout=60, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_fields_that_follow(tmp_path):
    """Every way in which a field can follow from the last record has to come back, for records of any length and rows of any size, whatever they hold."""
    source = tmp_path / "follow.c"
    source.write_text(r"""
#include <math.h>
#include "coder.h"
#include "links.h"
#include <assert.h>
static uint64_t s = 88172645463325252ull;
static uint32_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
int main(void) {
    enum { N = 60000 };
    static uint8_t a[N], b[N];
    static LkChain found[LK_CHAINS];
    long changed[LK_WAYS] = {0};
    for (int round = 0; round < 3000; round++) {
        LkChain c = {.at = next() % 50 * 4, .big = round & 1, .step = round % 3 ? 0 : (int)(2 + next() % 5) * 4};
        for (int i = 0; i < N; i++) a[i] = (uint8_t)(round & 4 ? next() : next() % 3);
        int64_t p = c.at;
        const int64_t most = 2 + next() % 400;
        while (c.count < most && p + 600 < N) {
            const uint32_t L = 12 + next() % 100 / 4 * 4;
            if (!c.step) lk_put(a + p, L, c.big);
            p += c.step ? c.step : 4 + L;
            c.count++;
        }
        c.end = p;
        const int fields = lk_fields(&c), way = round % LK_WAYS;
        for (int k = 0; k < fields; k++) c.f[k] = (LkField){(uint8_t)(next() % LK_VOTED), (uint8_t)(next() % fields), (uint8_t)(next() % LK_ROUNDS)};
        c.f[0].way = (uint8_t)way;
        if (way == 6) { c.f[0].of = 1; if (c.f[1].way == 6) c.f[1].way = 5; }
        c.by = (int)(next() % LK_FIELDS); c.to = next(); c.from = next();
        c.table = p + 4; c.rows = c.step ? 0 : next() % 100;
        memcpy(b, a, N);
        assert(lk_sound(a, N, &c));
        if (c.rows) lk_table(b, &c, 0);
        lk_chain(b, &c, 0);
        for (int i = 0; i < N; i++) changed[way] += a[i] != b[i];
        assert(lk_sound(b, N, &c));
        lk_chain(b, &c, 1);
        if (c.rows) lk_table(b, &c, 1);
        assert(!memcmp(a, b, N));
        // What was found has to lie apart, or it couldn't be undone.
        const int n = round % 5 ? N : (int)(next() % 3000), many = lk_find(a, n, found);
        for (int i = 0; i < many; i++) {
            const LkChain *const x = &found[i];
            assert(x->at >= 0 && x->end <= n && lk_sound(a, n, x) && x->table + 8 * x->rows <= n);
            for (int j = 0; j < many; j++) {
                const LkChain *const y = &found[j];
                assert(i == j || x->at >= y->end || y->at >= x->end);
                assert(!x->rows || x->table >= y->end || y->at >= x->table + 8 * x->rows);
                assert(i == j || !x->rows || !y->rows || x->table >= y->table + 8 * y->rows || y->table >= x->table + 8 * x->rows);
            }
        }
    }
    int idle = 0;
    for (int k = 1; k < LK_WAYS; k++) if (changed[k] < 10000) { printf("way %d changed only %ld bytes; ", k, changed[k]); idle = 1; }
    return idle;
}
""")
    program = build(tmp_path / "follow", f"-I{FAST}", "-Wno-unused-function", source=source)
    done = subprocess.run([str(program)], timeout=100, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_no_helper_replaces_another():
    """Two helpers here were once called the same, and the tests that used the first got the second."""
    for file in Path(__file__).parent.glob("*.py"):
        names = [d.name for d in ast.parse(file.read_text()).body if isinstance(d, (ast.FunctionDef, ast.ClassDef))]
        assert len(names) == len(set(names)), file


def test_numbers_by_place_in_any_form(tmp_path):
    """Whatever rules the places have, lines of numbers have to come back: with signs, zeros in front and at the end, more digits than fit, and bytes of all kinds between. What comes back takes no more room
    than it has, also from damaged data, which may be refused."""
    source = tmp_path / "counters.c"
    source.write_text(r"""
#include <assert.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static jmp_buf refuse;
static void must(int ok) { if (!ok) longjmp(refuse, 1); }
static void *got(void *p) { assert(p); return p; }
#include "numtext.h"
#include "counters.h"
static uint64_t x = 88172645463325252ull;
static uint64_t rnd(uint64_t n) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x % n; }
int main(void) {
    enum { N = 6000 };
    static uint8_t d[N], t[N + 64];
    static NfState s;
    static const char AB[] = "0123456789--..  ,;:/\n\r\"ab_xE#$=(\t";
    static long came = 0, refused = 0, taken = 0, smaller = 0, by[NF_OPS] = {0};
    for (int round = 0; round < 6000; round++) {
        const int64_t n = 1 + (int64_t)rnd(N);
        const int kind = (int)rnd(4);
        int64_t v[8] = {0}, step[8], k = 0;
        for (int i = 0; i < 8; i++) step[i] = (int64_t)rnd(1u << rnd(20)) - (int64_t)rnd(1u << rnd(12));
        while (k < n) {
            if (!kind || !rnd(12)) { for (int i = 1 + (int)rnd(30); i-- && k < n;) d[k++] = (uint8_t)(rnd(40) ? AB[rnd(sizeof AB - 1)] : rnd(256)); continue; }
            for (int i = 0; i < 1 + round % 8 && k < n; i++) {
                char w[400];
                v[i] += rnd(9) ? step[i] : (int64_t)rnd(1000) - 500;
                if (!rnd(300)) v[i] = (int64_t)rnd(1ull << (1 + rnd(62))) * (rnd(2) ? 1 : -1);
                const int form = (int)(rnd(20) ? (uint64_t)i % 5 : rnd(5));
                const int len = !form ? sprintf(w, "%lld", (long long)v[i]) : form == 1 ? sprintf(w, "%.*f", rnd(3) ? 2 : (int)rnd(19), (double)v[i] / 100) : form == 2 ? sprintf(w, "%0*lld", 1 + (int)rnd(2) * 7, (long long)v[i])
                    : form == 3 ? sprintf(w, "%g", (double)v[i] / 64) : sprintf(w, "-%d.%s", (int)rnd(3), rnd(2) ? "0" : "");
                for (int j = 0; j < len && k < n; j++) d[k++] = (uint8_t)w[j];
                if (k < n) d[k++] = (uint8_t)(rnd(30) ? " ,:/"[kind] : AB[rnd(sizeof AB - 1)]);
            }
            if (k < n) d[k++] = '\n';
        }
        uint8_t has[256] = {0};
        for (int64_t i = 0; i < n; i++) has[d[i]] = 1;
        int a = -1, b = -1;
        for (int c = 255; c > 0; c--) if (!has[c] && !nt_digit(c) && c != '-') { if (a < 0) a = c; else if (b < 0) b = c; }
        NfRules found[NF_KINDS];
        double takes[NF_KINDS], saves[NF_KINDS];
        nf_find(d, n, found, takes, saves);
        for (int w = 0; w < NF_KINDS; w++) {
            NfRules r = found[w];
            if (!r.rules || rnd(2)) {                    // others than it would choose
                if (b < 0) continue;
                r = (NfRules){.rules = 1 + (int)rnd(NF_RULES), .kind = w, .mark = a, .minus = b};
                nf_begin(&s, w);
                int prev = '\n';
                for (int64_t i = 0; i < n; i++) {
                    if (!nf_starts(d, n, i, prev)) { nf_byte(&s, prev = d[i]); continue; }
                    nf_place(&s, NULL);
                    NfNumber x;
                    const int k = nf_read(d + i, n - i, &x);
                    i += (k ? k : nf_rough(d + i)) - 1;
                    prev = d[i]; s.last = '0';
                }
                if (!s.ids) continue;
                for (int i = 0; i < r.rules; i++) r.rule[i] = (NfRule){s.key[rnd((uint64_t)s.ids)], (uint8_t)(1 + rnd(NF_OPS - 1))};
            }
            const int64_t m = nf_encode(&r, &s, d, n, t);
            if (m < 0) continue;
            assert(m <= n);
            for (int i = 0; i < r.rules; i++) by[r.rule[i].op]++;
            uint8_t *const in = malloc((size_t)m + 1), *const back = malloc((size_t)n + 1);
            memcpy(in, t, (size_t)m);
            if (setjmp(refuse)) { printf("refused what it wrote, round %d\n", round); return 1; }
            nf_decode(&r, &s, in, m, back, n);
            if (memcmp(back, d, (size_t)n)) { printf("wrong bytes, round %d\n", round); return 1; }
            came++; smaller += m < n;
            for (int damage = 0; damage < 6; damage++) {
                memcpy(in, t, (size_t)m);
                for (int i = 1 + (int)rnd(4); i--;) in[rnd((uint64_t)m)] = (uint8_t)(rnd(3) ? AB[rnd(sizeof AB - 1)] : rnd(2) ? r.mark : r.minus);
                NfRules q = r;
                if (!rnd(3)) { q.rule[rnd((uint64_t)q.rules)].op = (uint8_t)rnd(NF_OPS); q.kind = (int)rnd(NF_KINDS); if (!rnd(4)) q.mark = (int)rnd(256); if (!rnd(4)) q.minus = (int)rnd(256); }
                const int64_t less = rnd(4) ? n : 1 + (int64_t)rnd((uint64_t)n);
                uint8_t *const room = malloc((size_t)less);
                if (!setjmp(refuse)) { nf_decode(&q, &s, in, m, room, less); taken++; } else refused++;
                free(room);
            }
            free(in); free(back);
        }
    }
    printf("%ld came back, %ld of them smaller; %ld damaged ones refused, %ld not\n", came, smaller, refused, taken);
    return came < 3000 || smaller < 1500 || refused < 5000 || by[1] < 1000 || by[2] < 1000 || by[3] < 1000 || by[4] < 1000;
}
""")
    program = build(tmp_path / "counters", f"-I{FAST}", "-Wno-unused-function", source=source)
    done = subprocess.run([str(program)], timeout=200, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_vectors_and_triangles_in_any_form(tmp_path):
    """Vectors of length 1 and lists of triangles have to come back for every width and every distance from one to the next, whatever the bytes say, also where runs lie
    across each other. What is found has to lie within the data. And made-up bytes for corners may be refused, but must not lead out of the tables."""
    source = tmp_path / "vectors.c"
    source.write_text(r"""
#include "coder.h"
#include <assert.h>
#include "vectors.h"
#include "corners.h"
static uint64_t s = 88172645463325252ull;
static uint32_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
static float one(void) { return (float)((int)(next() % 2001) - 1000) / 1000; }
int main(void) {
    enum { N = 50000 };
    static uint8_t a[N], b[N], c[N];
    static UvRun u[UV_RUNS];
    static CnRun t[CN_RUNS];
    long changed = 0, vectors = 0, far = 0, refused = 0, followed = 0, listed = 0, grids = 0;
    for (int round = 0; round < 3000; round++) {
        const int n = 300 + (int)(next() % (N - 300));
        for (int i = 0; i < n; i++) a[i] = (uint8_t)(round & 1 ? next() : next() % 3 ? 0 : 255);
        UvRun r[5];
        for (int i = 0; i < 5; i++) {
            const int k = 2 + (int)(next() % 3), step = 4 * k + (int)(next() % (UV_FAR - 4 * k + 1));
            r[i] = (UvRun){next() % (n - 16), 1, step, k};
            r[i].count = 1 + next() % ((n - 4 * k - r[i].at) / step + 1);
            assert(uv_sound(&r[i], n));
            if (round & 2) for (int64_t j = 0; j < r[i].count; j++) {        // real ones, some of them turned into something else
                float v[4]; double all = 0;
                for (int m = 0; m < k; m++) v[m] = one(), all += (double)v[m] * v[m];
                for (int m = 0; m < k; m++) v[m] = (float)(v[m] / sqrt(all + 1e-9));
                if (next() % 20) memcpy(a + r[i].at + j * step, v, 4 * (size_t)k);
            }
        }
        memcpy(b, a, n);
        for (int i = 0; i < 5; i++) uv_run(b, &r[i], 0);
        for (int i = 0; i < n; i++) changed += a[i] != b[i];
        for (int i = 5; i--;) uv_run(b, &r[i], 1);
        assert(!memcmp(a, b, n));
        const int many = uv_find(a, n, u);
        for (int i = 0; i < many; i++) { assert(uv_sound(&u[i], n)); assert(!i || u[i].at >= u[i - 1].at); vectors += u[i].count; uv_run(b, &u[i], 0); }
        for (int i = many; i--;) uv_run(b, &u[i], 1);
        assert(!memcmp(a, b, n));
    }
    for (int round = 0; round < 3000; round++) {
        const int wide = round & 1 ? 4 : 2, step = 3 * wide + (int)(next() % 5), n = 3000 + (int)(next() % (N - 3000));
        const uint32_t size = 4 + next() % (round % 7 ? 2000 : 60000);
        CnRun r = {next() % 100, 0, 0, wide, step};
        r.count = (n - 3 * wide - r.at) / step + 1;
        r.size = wide == 4 && round % 11 == 1 && 3 * r.count > 4000 ? (uint32_t)(3 * r.count) : size < 3 * r.count ? size : (uint32_t)(3 * r.count);
        for (int i = 0; i < n; i++) a[i] = (uint8_t)next();
        uint32_t top = 0, was[3] = {0, 1, 2};
        for (int64_t i = 0; i < r.count; i++) for (int k = 0; k < 3; k++) {
            const uint32_t how = next() % 8;
            uint32_t v = round % 3 == 0 ? next() % r.size : how < 3 ? was[next() % 3] : how < 6 ? top + next() % 3 : top - next() % 50;
            if (next() % 700 == 0) v = (uint32_t)k;                          // so that some start again from 0, 1 and 2
            v %= r.size;
            if (v > top) top = v;
            was[next() % 3] = v;
            cn_put(a + r.at + i * step + k * wide, wide, v);
        }
        const uint32_t across = 10 + next() % 50;
        const int grid = round % 4 == 3 && (r.count / 2 / (across - 1) + 2) * across <= r.size;
        if (grid) for (int64_t i = 0; i < r.count; i++) {                          // a surface, row by row
            const uint32_t q = (uint32_t)(i / 2 + i / 2 / (across - 1)), t[2][3] = {{q, q + 1, q + across}, {q + across, q + 1, q + across + 1}};
            for (int k = 0; k < 3; k++) cn_put(a + r.at + i * step + k * wide, wide, t[i & 1][k]);
            grids++;
        }
        assert(cn_sound(&r, n));
        const int64_t corners = 3 * r.count, gap = step - 3 * wide;
        uint8_t *const code = malloc(corners), *const rest = malloc(4 * corners), *const between = malloc(gap * r.count + 1);       // no longer than allowed, for the sanitizers
        CnState st = {.v = calloc(r.size, sizeof(CnVertex))};
        CnBytes y = {code, rest, code + corners, rest + 4 * corners};
        assert(cn_run(a, &r, &st, &y, 0, NULL) && y.code == code + corners);
        const int64_t fars = y.far - rest;
        far += fars;
        for (int64_t i = 0; i + 1 < r.count; i++) memcpy(between + i * gap, a + r.at + i * step + 3 * wide, gap);
        memcpy(b, a, n);
        memset(b + r.at, 0, cn_end(&r) - r.at);
        y = (CnBytes){code, rest, code + corners, rest + fars};
        const uint8_t *next_one = between;
        assert(cn_run(b, &r, &st, &y, 1, &next_one) && !memcmp(a, b, n));
        assert(y.code == code + corners && y.far == rest + fars && next_one == between + gap * (r.count - 1));
        for (int i = 0; i < 20; i++) code[next() % corners] = (uint8_t)next();
        y = (CnBytes){code, rest, code + corners, rest + fars};
        next_one = between;
        const int ok = cn_run(c, &r, &st, &y, 1, &next_one);
        refused += !ok; followed += ok;
        free(code); free(rest); free(between); free(st.v);
        const int many = cn_find(a, n, t);
        for (int i = 0; i < many; i++) { assert(cn_sound(&t[i], n)); assert(!i || t[i].at >= cn_end(&t[i - 1])); listed += t[i].count; }
    }
    printf("changed %ld, vectors %ld, far %ld, refused %ld, followed %ld, listed %ld of %ld", changed, vectors, far, refused, followed, listed, grids);
    return !(changed > 1000000 && vectors > 1000 && far > 1000000 && refused > 100 && followed > 100 && grids > 100000 && listed * 5 > grids);     // two of ten steps can be found, and random bytes between them hide the third
}
""")
    program = build(tmp_path / "vectors", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", f"-I{FAST}", "-Wno-unused-function", source=source)
    done = subprocess.run([str(program)], timeout=300, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr[-1500:]


def test_every_shape_of_words(tmp_path):
    """Every shape, range and choice of words has to come back from any bytes, also where a word is cut off or half of it was taken."""
    source = tmp_path / "shapes.c"
    source.write_text(r"""
#include "jumps.h"
#include <assert.h>
static uint64_t s = 88172645463325252ull;
static uint32_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
int main(void) {
    enum { N = 40000 };                                       // pages have to change too
    static uint8_t a[N], b[N];
    static Jump j;
    long changed[JP_COUNT] = {0};
    for (int shape = 0; shape < JP_COUNT; shape++) for (int bits = 2; bits <= jp_width(&JP_SHAPES[shape]); bits++) for (int round = 0; round < 60; round++) {
        const int n = round < 40 ? round : N - round;
        for (int i = 0; i < n; i++) a[i] = round & 1 ? (uint8_t)next() : (uint8_t)(next() % 5 * 0x33);   // of all kinds, and with many words alike
        if (shape == JP_PAIR) for (int i = 0; i + 8 <= n; i += 10) { a[i] = 0x97; a[i + 1] &= 0xf0; a[i + 4] = 0xe7; a[i + 5] &= 0x7f; a[i + 5] |= 0x80; a[i + 6] &= 0xf0; }
        j.shape = shape; j.bits = bits;
        for (int c = 0; c < JP_CLASSES / 8; c++) j.is[c] = round % 3 ? (uint8_t)next() : 255;
        memcpy(b, a, sizeof a);
        jp_apply(b, n, &j, 0);
        for (int i = 0; i < n; i++) changed[shape] += a[i] != b[i];
        jp_apply(b, n, &j, 1);
        assert(!memcmp(a, b, sizeof a));
        // and what was found must fit what is written: at most JP_MOST shapes, with some class in each
        if (bits == 2 && n >= 64) {
            Jump found[JP_MOST];
            double rate = 0;
            const int many = jp_discover(a, n, found, &rate, 0);
            assert(many >= 0 && many <= JP_MOST);
        }
    }
    int idle = 0;                                             // each shape has changed something, or this would show nothing
    for (int k = 0; k < JP_COUNT; k++) if (changed[k] < 10000) { printf("shape %d changed only %ld bytes; ", k, changed[k]); idle = 1; }
    return idle;
}
""")
    program = build(tmp_path / "shapes", f"-I{FAST}", "-Wno-unused-function", source=source)
    done = subprocess.run([str(program)], timeout=60, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_words_across_two_rules(tmp_path):
    """Each stretch of a text has its own rule for where lines end. Taking the breaks out measured a word by the rule where it began, and putting them back changed to the next rule within
    it. If one counts characters and the other bytes, a break could come back at another place. That lost a real kind of file: accented text, followed by plain text.
    Found by reading for the port to Rattle. Here a stretch is 64 bytes instead of 64 KiB, so that there are many borders."""
    source = tmp_path / "rules.c"
    source.write_text(r"""
#define WR_PART 64
#include <stdio.h>
#include <setjmp.h>
#include <stdlib.h>
#include "coder.h"
#define SWITCH(name) ((const char *)0)
#include "wrap.h"
static uint64_t s = 88172645463325252ull;
static uint32_t next(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 20); }
int main(void) {
    enum { ROUNDS = 400000, MOST = 400 };
    long lost = 0, taken = 0;
    for (int round = 0; round < ROUNDS; round++) {
        uint8_t in[MOST], out[MOST], back[MOST + 1];
        WrRule rules[MOST / WR_PART + 1];
        const int n = 1 + (int)(next() % MOST), form = (int)(next() % 4), wide = (int)(next() % 3), accents = (int)(next() % 8);
        for (int i = 0; i < n;) {                             // words, spaces, breaks of one form and sometimes of another
            const uint32_t w = next() % 12;
            if (w < 8) for (uint32_t k = 1 + next() % 9; k && i < n; k--) { if (next() % 8 < (uint32_t)accents && i + 1 < n) { in[i++] = 0xc3; in[i++] = 0xa9; } else in[i++] = 'a'; }
            else { const char *f = w == 8 ? "\n" : WR_FORM[form]; const int l = w == 8 ? 1 : WR_LEN[form]; for (int k = 0; k < l && i < n; k++) in[i++] = (uint8_t)f[k]; }
            if (i < n && next() % 8) in[i++] = ' ';
        }
        for (int k = 0; k <= MOST / WR_PART; k++) rules[k] = (WrRule){(uint8_t)(form | (wide == 2 ? next() & 1 : (uint32_t)wide) << 2), (uint8_t)(next() % 6 ? 10 + next() % 30 : 0)};
        const int64_t m = wr_take(rules, 1, in, n, out);
        jmp_buf fault;
        back[n] = 77;
        for (int i = 0; i < n; i++) taken += in[i] == '\n';
        for (int64_t i = 0; i < m; i++) taken -= out[i] == '\n';
        if (setjmp(fault)) lost++;
        else { g_fault = &fault; wr_put(rules, 1, out, m, back, n); lost += memcmp(in, back, (size_t)n) || back[n] != 77; }
        g_fault = NULL;
    }
    printf("%ld lost, %ld breaks taken out", lost, taken);
    return lost || taken < ROUNDS / 8;                            // without breaks taken out, this would show nothing
}
""")
    program = build(tmp_path / "rules", f"-I{FAST}", "-w", source=source)
    done = subprocess.run([str(program)], timeout=60, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_parts_are_cheap(binary, tmp_path):
    """Each part starts from what the first one learned, so many threads take little more than one."""
    for name, most in {"changing rows, long": 1.04, "log, long": 1.04, "photo, gray": 1.05, "photo": 1.05}.items():
        size = []
        for threads in (1, 16):
            (tmp_path / "in").write_bytes(CASES[name])
            subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "packed")], check=True, capture_output=True, timeout=60, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
            size.append((tmp_path / "packed").stat().st_size)
        assert size[1] < most * size[0], (name, size)


def packed_runs(seed: int) -> bytes:
    """Streams of long runs, some between other bytes, with other settings each time."""
    rng = random.Random(seed)
    out = b""
    for _ in range(rng.randint(1, 3)):
        longest, share = rng.choice([700, 700, 4000, 40000]), rng.choice([0.5, 0.8, 0.97, 1])
        size, plain = rng.randint(20000, 900000), b""
        while len(plain) < size:
            plain += bytes([rng.choice(b"\0\0 a\xff")]) * rng.randint(1, longest) if rng.random() < share else rng.randbytes(rng.randint(1, 60))
        packer = zlib.compressobj(rng.randint(1, 9), zlib.DEFLATED, -15, rng.randint(1, 9), rng.choice([0, 0, 1, 2, 2, 3, 4]))
        for at in range(0, len(plain), step := rng.randint(3000, 200000)):
            out += packer.compress(plain[at:at + step])
            if rng.random() < 0.3:
                out += packer.flush(zlib.Z_SYNC_FLUSH)
        out += packer.flush() + rng.randbytes(9)
    return out


def test_packed_runs(binary, tmp_path):
    """Matches that reach far beyond what was looked at wrote outside of a buffer, and those that reach beyond a block
    made choices by memory that was never written, so that some streams didn't come back. Found by a PDF file."""
    for seed in range(60):
        (tmp_path / "in").write_bytes(packed_runs(seed))
        assert forge.fault(str(binary), tmp_path / "in", 20) == "", seed


def test_streams_of_no_use(binary, tmp_path):
    """A stream of many small blocks that no packer's habit fits was unpacked anew from each block: 16 s for 400 KB."""
    rng = random.Random(4)
    packer = zlib.compressobj(9, zlib.DEFLATED, -15, 1, zlib.Z_HUFFMAN_ONLY)
    out = b""
    for _ in range(3000):
        out += packer.compress(b"".join(bytes([rng.choice(b"\0\0\0\0 a")]) * rng.randint(1, 400) for _ in range(5))) + packer.flush(zlib.Z_SYNC_FLUSH)
    (tmp_path / "in").write_bytes(out)
    assert forge.fault(str(binary), tmp_path / "in", 8) == ""


@pytest.mark.parametrize("name", sorted(CASES))
def test_no_buffer_is_too_short(binary, tight_binary, tmp_path, name):
    """How much room odd data takes when coded isn't known, so each buffer for it gets longer when it has to. Whether all do shows if they have to every time."""
    src = tmp_path / "in"
    src.write_bytes(CASES[name])
    for b in (binary, tight_binary):
        subprocess.run([str(b), "c", str(src), str(tmp_path / b.parent.name)], check=True, capture_output=True, timeout=120)
    assert (tmp_path / binary.parent.name).read_bytes() == (tmp_path / tight_binary.parent.name).read_bytes()
    subprocess.run([str(binary), "d", str(tmp_path / binary.parent.name), str(tmp_path / "back")], check=True, capture_output=True, timeout=120)
    assert (tmp_path / "back").read_bytes() == CASES[name]


def test_long_narrow_picture_in_a_short_stream(binary, tmp_path):
    """300,000 rows of one pixel each, in a stream of 22 KB, whose ways to store a row follow each other in every order. The notes on them take four times the stream, and were
    written past the end of their buffer. Found by the port to Rattle, which asked how much a coder may write."""
    order = [0, 0, 1, 0, 2, 0, 3, 0, 4, 1, 1, 2, 1, 3, 1, 4, 2, 2, 3, 2, 4, 3, 3, 4, 4]       # each pair once
    assert len({(a, b) for a, b in zip(order, order[1:] + order[:1])}) == 25
    data = zlib.compress(b"".join(bytes([w]) + bytes(16) for w in order) * 12000, 9)
    assert len(data) < 1 << 15
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60)
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True, capture_output=True, timeout=60)
    assert back.read_bytes() == data


def test_streams_on_other_builds(binary, other_binary, tmp_path):
    """Runs that begin right before a block's end, in streams packed without matches. There the vector code could take a match that
    doesn't exist, and the plain code didn't, so 1 in 7 of these didn't come back on a processor of the other kind. Found by the port to Rattle."""
    for seed in range(80):
        rng, plain = random.Random(seed), b""
        while len(plain) < 30000:
            plain += bytes(min(255, int(rng.expovariate(0.03))) for _ in range(rng.randint(60, 300))) + bytes([rng.randrange(256)]) * rng.randint(40, 90)
        packer = zlib.compressobj(9, zlib.DEFLATED, -15, rng.randint(1, 3), zlib.Z_HUFFMAN_ONLY)
        (tmp_path / "in").write_bytes(packer.compress(plain) + packer.flush())
        assert forge.fault(str(binary), tmp_path / "in", 20, str(other_binary)) == "", seed
        assert forge.fault(str(other_binary), tmp_path / "in", 20, str(binary)) == "", seed


def test_nearest_match_is_not_itself(binary, tmp_path):
    """Where zlib starts afresh, its matches differ from what is expected. The search for the nearest one could find the string itself,
    and took that for none: 57,062 bytes in place of 43,362. Found by the port to Rattle, whose arithmetic is checked."""
    plain = csv_numbers(9000)
    packer = zlib.compressobj(6, zlib.DEFLATED, -15)
    data = b"".join(packer.compress(plain[i:i + 20000]) + packer.flush(zlib.Z_FULL_FLUSH) for i in range(0, len(plain), 20000)) + packer.flush()
    src, packed, back = tmp_path / "in", tmp_path / "packed", tmp_path / "back"
    src.write_bytes(data)
    subprocess.run([str(binary), "c", str(src), str(packed)], check=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    subprocess.run([str(binary), "d", str(packed), str(back)], check=True)
    assert back.read_bytes() == data
    assert packed.stat().st_size < 46000


def test_the_shape_of_records(binary, tmp_path):
    """Which bytes were 0 and what kinds of bytes came tells where in a record this is, also where no two in a row are as long. Without that it took 20438 bytes."""
    (tmp_path / "in").write_bytes(CASES["kinds of records"])
    subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "out")], check=True, timeout=30)
    assert (tmp_path / "out").stat().st_size < 20_200


def test_records_of_a_head_alone(binary, tmp_path):
    """Records without a field: the decoder put the end of the head before the length, so none of these came back. Found by made-up data in a checked build."""
    rng = random.Random(6)
    for n in (2100, 2734):
        records = [rng.choice((b"\xa5\x21\x04\0", b"\0\0\0\0")) + b"\x03\0\0\0" for _ in range(n)]
        (tmp_path / "in").write_bytes(bytes.fromhex("f6716237c037e335d481a1703e8e3790") + b"".join(records))    # one record of another kind settles the padding
        assert forge.fault(str(binary), tmp_path / "in", 20) == "", n


def test_variations(binary, other_binary):
    """Pieces of all the cases above, cut and damaged, on both builds. `python fast/forge.py` runs far more of them."""
    assert forge.run(str(binary), 100, 102, limit=30, kind="varied") == []
    assert forge.run(str(binary), 60, 103, limit=30, other=str(other_binary), kind="chained") == []
    assert forge.run(str(binary), 120, 81, limit=30, other=str(other_binary), kind="linked") == []
    for kind in "scanned", "marked", "by_other_writers", "few_colors", "moved", "alike", "printed", "spelled", "two_bytes", "cosines", "sorted_blocks", "colors", "surfaces", "stepped", "counted":
        assert forge.run(str(binary), 80, 33, limit=30, other=str(other_binary), kind=kind) == []
    # An early version changed words that lie across each other in an order that couldn't be undone, and lost two of these.
    assert forge.run(str(binary), 120, 71, limit=30, other=str(other_binary), kind="calls") == []
    assert forge.run(str(binary), 60, 72, limit=30, other=str(other_binary), kind="scans") == []
    assert forge.run(str(binary), 60, 73, limit=30, other=str(other_binary), kind="calibrated") == []


@pytest.mark.parametrize("shared", [False, True])
def test_a_checksum_may_end_with_the_first_byte_of_a_stream(binary, tmp_path, shared):
    """An LZW stream begins with how wide its symbols are. The decoder needs that before it knows the checksums that follow from the streams, so a byte that is both has to be kept. It wasn't, and such a
    file was packed without a word and couldn't be restored. The proof that this way of packing can be undone had asked for it. No test had."""
    rng, out = random.Random(5), bytearray(b"made up ")
    names = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(2, 9))) for _ in range(300)]
    for k in range(40):
        while True:
            text = " ".join(rng.choices(names, k=300)).encode()
            if k != 6 or zlib.crc32(text) >> 24 == 8:
                break
        packer = zlib.compressobj(6, zlib.DEFLATED, -15)
        out += packer.compress(text) + packer.flush() + b"PK\7\1" + struct.pack("<I", zlib.crc32(text))
        if k == 6:
            out += forge.lzw(bytes(rng.randint(0, 40) for _ in range(1500)), 8, 255, 10**9, False)[shared:]
        out += b"some bytes %d " % k
    (tmp_path / "in").write_bytes(out)
    assert forge.fault(str(binary), tmp_path / "in", 20) == ""
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "small"], check=True)
    assert (tmp_path / "small").stat().st_size < 0.4 * len(out)         # and the streams were opened


LZW_WRITERS = {
    "blocks that end after a whole code": lambda g, x: forge.lzw_loosely(g, x, 4, 254, True),
    "short blocks of narrow and of wide codes": lambda g, x: forge.lzw_loosely(g, x, 4, 40, True, every=400),
    "shorter strings now and then": lambda g, x: forge.lzw_loosely(g, x, 4, shorter=0.02),
    "fresh starts anywhere": lambda g, x: forge.lzw_loosely(g, x, 4, fresh=0.004),
    "the newest of equal strings": lambda g, x: forge.lzw_loosely(g, x, 4, shorter=0.02, newest=True),
    "a symbol for each code": lambda g, x: forge.lzw_loosely(g, x, 4, single=True, every=14),
    "only runs": lambda g, x: forge.lzw_runs(x, 4),
}


@pytest.mark.parametrize("way", LZW_WRITERS)
def test_pictures_of_other_writers_are_opened(binary, tmp_path, way):
    """Not every program that writes LZW takes the longest string that it knows, or begins afresh only when its table is full. What each does is told by its habit, and by notes where it differs."""
    g = np.random.default_rng(3)
    rows = np.zeros((300, 400), np.uint8)
    for _ in range(300):
        y, x = int(g.integers(0, 300)), int(g.integers(0, 400))
        rows[y:y + int(g.integers(1, 30)), x:x + int(g.integers(1, 60))] = g.integers(0, 14)
    files = {}
    for name, packed in ("bare", rows.tobytes()), ("other", LZW_WRITERS[way](g, rows.tobytes())):
        (tmp_path / "in").write_bytes(b"GIF" + packed + b";")
        assert forge.fault(str(binary), tmp_path / "in", 20) == ""
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "small"], check=True)
        files[name] = (tmp_path / "small").stat().st_size
    assert files["other"] < 1.1 * files["bare"] + 200


def test_many_fresh_starts(binary, tmp_path):
    """The table of strings is emptied by counting how often, and that count is only 12 bits wide."""
    g = np.random.default_rng(4)
    x = np.repeat(g.integers(0, 14, 30_000), g.integers(1, 9, 30_000)).astype(np.uint8).tobytes()
    (tmp_path / "in").write_bytes(b"GIF" + forge.lzw_loosely(g, x, 4, every=9) + b";")
    assert forge.fault(str(binary), tmp_path / "in", 20) == ""
    sizes = []
    for name in "in", "bare":
        if name == "bare": (tmp_path / name).write_bytes(x)
        subprocess.run([binary, "c", tmp_path / name, tmp_path / "small"], check=True)
        sizes.append((tmp_path / "small").stat().st_size)
    assert sizes[0] < 1.05 * sizes[1] + 200


def test_pictures_of_few_colors(binary, tmp_path):
    """There a pixel is mostly the color at its left or above it, so that is asked first, and only then what color it is."""
    g = np.random.default_rng(5)
    rows = np.zeros((500, 600), np.uint8)
    for _ in range(250):
        y, x, c, d = int(g.integers(0, 500)), int(g.integers(0, 600)), int(g.integers(3, 60)), int(g.integers(3, 200))
        rows[y:y + c, x:x + d], rows[y + 1:y + c - 1, x + 1:x + d - 1] = g.integers(0, 9), g.integers(0, 9)
    (tmp_path / "in").write_bytes(rows.tobytes())
    assert forge.fault(str(binary), tmp_path / "in", 20) == ""
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "small"], check=True)
    assert (tmp_path / "small").stat().st_size < 1400


@pytest.mark.parametrize("after", [False, True])
def test_checksums_and_lengths_cost_nothing(binary, tmp_path, after):
    """What an archive says of its files follows from them. So it is hardly larger than one where all of that is 0, though each of the 200 files has 12 such bytes twice."""
    data, sizes = zipped(200, after, stored=0), []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        said = [struct.pack("<III", f.CRC, f.compress_size, f.file_size) for f in z.infolist()]
    blank = data
    for numbers in said:
        blank = blank.replace(numbers, bytes(12))
    assert sum(a != b for a, b in zip(data, blank)) > 200 * 2 * 7
    for i, d in enumerate((data, blank)):
        (tmp_path / "in").write_bytes(d)
        subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / f"out{i}")], check=True, capture_output=True, timeout=60)
        subprocess.run([str(binary), "d", str(tmp_path / f"out{i}"), str(tmp_path / "back")], check=True, capture_output=True, timeout=60)
        assert (tmp_path / "back").read_bytes() == d
        sizes.append((tmp_path / f"out{i}").stat().st_size)
    assert sizes[0] <= sizes[1] + 150, sizes             # for 4,800 bytes of numbers


def test_an_archive_that_lists_its_files_in_another_order(binary, tmp_path):
    """The numbers in the list at its end are those of any stream then, not of the next one. Which one it is took 4 bytes for each file. How far it lies from the next takes less than 2."""
    data, sizes = zipped(300, False, stored=0), []
    end = data.rindex(b"PK\5\6")
    first = data.index(b"PK\1\2")
    listed = [b"PK\1\2" + entry for entry in data[first:end].split(b"PK\1\2")[1:]]
    assert len(listed) == 300
    for seed in 0, 1, 2:
        order = list(range(300))
        if seed:
            random.Random(seed).shuffle(order)
        mixed = data[:first] + b"".join(listed[k] for k in order) + data[end:]
        assert len(mixed) == len(data)
        (tmp_path / "in").write_bytes(mixed)
        assert forge.fault(str(binary), tmp_path / "in", 20) == ""
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "small"], check=True, timeout=60)
        sizes.append((tmp_path / "small").stat().st_size)
    names_and_places = 300 * 2.5                          # these are in another order too
    assert max(sizes[1:]) < sizes[0] + 300 * 2 + names_and_places, sizes


@pytest.mark.parametrize("name, sizes", [("whole", [1 << 30]), ("pieces", [8192]), ("odd pieces", [5000, 5000, 900, 7001])])
@pytest.mark.parametrize("deep", [1, 3, 4])
@pytest.mark.parametrize("strategy", [zlib.Z_DEFAULT_STRATEGY, zlib.Z_FILTERED, zlib.Z_RLE])
def test_a_packed_picture_costs_as_much_as_its_pixels(binary, tmp_path, name, sizes, deep, strategy):
    """However it was packed: what is added is the way of each row, what stood between the pieces, and how its packer chose, which is about 1% at most."""
    env = dict(os.environ, OMP_NUM_THREADS="1")          # on more, pictures are coded in bands, and come out larger
    px = drawing(300, 400, deep)
    packed = in_pieces(deflate(as_differences(px, deep, EVERY_WAY), 9, 15, 8, strategy), sizes)
    sizes_of = []
    for i, data in enumerate((packed, px.tobytes())):
        (tmp_path / "in").write_bytes(data)
        subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / f"out{i}")], check=True, capture_output=True, timeout=60, env=env)
        subprocess.run([str(binary), "d", str(tmp_path / f"out{i}"), str(tmp_path / "back")], check=True, capture_output=True, timeout=60)
        assert (tmp_path / "back").read_bytes() == data
        sizes_of.append((tmp_path / f"out{i}").stat().st_size)
    pieces = (len(packed) // 5000 if name != "whole" else 0) + 1
    assert sizes_of[0] <= sizes_of[1] * 1.015 + 300 + 11 * pieces, (sizes_of, len(packed))


def test_pieces_closer_together_than_what_lies_between_them(binary, tmp_path):
    """The four bytes before a stream may come again by chance, twice within a few bytes. Pieces of it then lay across each other, and one of 400 archives couldn't be unpacked."""
    stream = deflate(CASES["text"][:30_000], 6)
    for gap, second in [(g, h) for g in (4, 8, 12) for h in range(0, 14, 3)]:
        data = b"some of itDATA" + stream[:3000] + bytes(gap) + b"DATA" + bytes(second) + b"DATA" + stream[3000:] + b"and the rest"
        (tmp_path / "in").write_bytes(data)
        subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "packed")], check=True, capture_output=True, timeout=60)
        subprocess.run([str(binary), "d", str(tmp_path / "packed"), str(tmp_path / "back")], check=True, capture_output=True, timeout=60)
        assert (tmp_path / "back").read_bytes() == data, (gap, second)
    assert forge.run(str(binary), 60, 9300, limit=30, other=str(binary), kind="archives") == []


def test_columns_are_not_broken_by_places(binary, tmp_path):
    """The four bytes of a number that grows evenly, less their place, often come twice, as the targets of calls do. Changing them breaks the columns, and took 45% more."""
    t = np.arange(1 << 18, dtype=np.int64)
    data = ((3 * t ** 3 - 50 * t ** 2 + 7 * t - 9) & 0xFFFFFFFF).astype("<u4").tobytes()
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "p"], check=True, capture_output=True)
    subprocess.run([binary, "d", tmp_path / "p", tmp_path / "out"], check=True, capture_output=True)
    assert (tmp_path / "out").read_bytes() == data
    assert (tmp_path / "p").stat().st_size < 0.55 * len(data)


@pytest.mark.parametrize("width", [200, 290, 600])
def test_records_with_many_columns(binary, tmp_path, width):
    """A column beyond the 256th that decides a later one: its number was cut to 8 bits, and what had been packed could not be unpacked."""
    g, n = np.random.default_rng(3), 1500
    x = (g.integers(0, 256, width) + np.round(g.normal(0, 1.5, (n, width)))).astype(int)
    x = (np.where(g.random((n, width)) < 0.3, g.integers(0, 256, (n, width)), x) & 255).astype(np.uint8)
    a = g.integers(0, 40, n)
    f, out = (a * 37 + 11) % 251, []
    for i in range(n):
        b = x[i].tobytes()
        body = b[:-6] + bytes([a[i], a[i] * 7 & 255]) + b[-6:] + bytes([f[i], f[i] * 3 & 255]) + b[:5]
        out.append(b"\x51" + len(body).to_bytes(2, "big") + body)
    (tmp_path / "in").write_bytes(b"".join(out))
    assert forge.fault(str(binary), tmp_path / "in", 30) == ""


def test_damaged_bytes_lead_nowhere(parted_binary, tmp_path):
    """The bytes of each packed file that come first, one after the other, and then any: whatever is changed, nothing outside of the buffers may be read or written. A number below 0 was held only
    against how large it may be, and a damaged fax was read from in front of an array. Six tries for each case had shown it, by luck."""
    parts = ["-DLN_SPLIT=20000", "-DLN_PART=8192", "-DGRID_LEAST=600", "-DCS_BAND=9000"]                 # as in parted_binary
    hurt = build(tmp_path / "hurt", "-march=native", "-w", f"-I{FAST}", "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", *parts, source=Path(__file__).with_name("hurt.c"))
    env = dict(os.environ, OMP_NUM_THREADS="1", ASAN_OPTIONS="detect_leaks=0:allocator_may_return_null=1:max_allocation_size_mb=2000:quarantine_size_mb=8")

    def pack(job):
        k, data = job
        (tmp_path / f"in{k}").write_bytes(data[:30_000])
        subprocess.run([parted_binary, "c", tmp_path / f"in{k}", tmp_path / f"packed{k}"], check=True, capture_output=True, env=env)
        return str(tmp_path / f"packed{k}")

    with ThreadPoolExecutor(4) as pool:
        (tmp_path / "list").write_text("\n".join(pool.map(pack, enumerate(CASES.values()))) + "\n")
        runs = [("1", "1", "60"), ("2", "6000"), ("3", "6000"), ("4", "6000")]
        for r in pool.map(lambda a: subprocess.run([hurt, tmp_path / "list", *a], capture_output=True, text=True, env=env, timeout=1500), runs):
            assert r.returncode == 0, r.stdout[-500:] + r.stderr[-1500:]


def test_damaged_streams_are_refused(binary, tmp_path):
    """What is damaged must end in an error, soon, on every path: no crash, no endless loop, and no output that differs."""
    rng = random.Random(9)
    env = dict(os.environ, OMP_NUM_THREADS="2")

    def one(job):
        k, name = job
        src, packed = tmp_path / f"in{k}", tmp_path / f"packed{k}"
        src.write_bytes(CASES[name])
        subprocess.run([str(binary), "c", str(src), str(packed)], check=True, capture_output=True, timeout=60, env=env)
        whole, faults = packed.read_bytes(), []
        for t, (where, value, way) in enumerate(plan[name]):
            d = bytearray(whole)
            at = min(len(d) - 1, 9 + int(where ** 4 * len(d)))                     # more often near the start, where the settings are
            if way < 6:
                d[at] = value
            elif way < 8:
                del d[at:]
            else:
                d[at:at] = bytes([value]) * 3
            bad, back = tmp_path / f"bad{k}-{t}", tmp_path / f"back{k}-{t}"
            bad.write_bytes(d)
            r = subprocess.run([str(binary), "d", str(bad), str(back)], capture_output=True, timeout=30, env=env)
            if r.returncode < 0 or (r.returncode == 0 and back.read_bytes() != CASES[name]):
                faults.append((name, t, r.returncode))
        return faults

    plan = {name: [(rng.random(), rng.randrange(256), rng.randrange(10)) for _ in range(6)] for name in CASES}
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(one, enumerate(CASES)), []) == []


@pytest.mark.parametrize("wide, sixteenths, seed", [(2304, 4, 1), (2304, 5, 7), (2304, 6, 10), (3000, 4, 2), (3000, 5, 3), (3000, 6, 2), (2500, 4, 8), (2500, 6, 11), (2304, 8, 1)])
def test_a_picture_followed_by_something_else(binary, tmp_path, wide, sixteenths, seed):
    """Small windows may show only the picture. What is chosen by them must not cost several times what both parts take by themselves. One way for both does cost up to 27% more here,
    and the picture's way for both, which was chosen in all but the last of these, 3.3 times as much."""
    rng = random.Random(seed)
    long = (1 << 20) * sixteenths // 16
    picture = drawing(long // (wide * 2) + 1, wide, 2, 0.3).astype(np.uint8).tobytes()[:long]
    words = [bytes(rng.choices(range(100, 108), k=rng.randrange(5, 30))) for _ in range(300)]
    rest = bytearray()
    while len(rest) < (1 << 20) - long:
        rest += rng.choice(words) + bytes([rng.randrange(4)])
    size = {}
    for name, data in {"picture": picture, "rest": bytes(rest), "both": picture + rest}.items():
        (tmp_path / "in").write_bytes(data)
        subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True)
        subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], check=True, capture_output=True)
        assert (tmp_path / "out").read_bytes() == data
        size[name] = (tmp_path / "packed").stat().st_size
    assert size["both"] < 1.5 * (size["picture"] + size["rest"]), size


def sum_of(data):
    """check_sum() of fast.c"""
    k, most = 0x9E3779B97F4A7C15, (1 << 64) - 1

    def step(a, w):
        a = (a ^ w) * k & most
        return a ^ a >> 32

    h, whole = [len(data), 1, 2, 3], len(data) // 32 * 32
    for i in range(0, whole, 8):
        h[i // 8 % 4] = step(h[i // 8 % 4], int.from_bytes(data[i:i + 8], "little"))
    for b in data[whole:]:
        h[0] = step(h[0], b)
    for other in h[1:]:
        h[0] = step(h[0], other)
    return (h[0] & 0xFFFFFFFF).to_bytes(4, "little")


@pytest.mark.parametrize("levels", [1, 63, 64, 3000, 100_000])
@pytest.mark.parametrize("kind", ["middle", "middle, 25 in two bytes", "middle and decimals", "decimals, 21 in two bytes", "links, 20 in two bytes"])
def test_paths_that_hold_each_other(binary, tmp_path, kind, levels):
    """Made-up files in which each path holds the next. Only so many may do that: 3000 of them filled the stack, and the program crashed. Found by the port to Rattle."""
    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    n = 64
    if kind.startswith("middle and"):                      # each pair makes a text of one byte more
        n = levels + 10
        body = b"".join(b"\x19\0\0\0" + b"\x15\0\0" + number(n - 1 - i) for i in range(levels)) + b"\0" + bytes(n - levels)
    elif kind.startswith("middle"):
        body = (b"\x99\0" if "two" in kind else b"\x19") + b"\0\0\0"
        body = body * levels + b"\0" + bytes(n)
    elif kind.startswith("decimals"):
        n = levels + 10
        body = b"".join(b"\x95\0" + b"\0\0" + number(n - 1 - i) for i in range(levels)) + b"\0" + bytes(n - levels)
    else:
        body = (b"\x94\0" + b"\1\0\1\2\0") * levels + b"\0" + bytes(n)
    (tmp_path / "packed").write_bytes(b"FST5" + number(n) + sum_of(bytes(n)) + body)
    r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60)
    if "decimals" not in kind and levels < 64:         # and the one that they hold in the end makes 64
        assert r.returncode == 0 and (tmp_path / "out").read_bytes() == bytes(n)
    else:
        assert r.returncode == 1 and not (tmp_path / "out").exists(), r


@pytest.mark.parametrize("kind", ["one picture of 1 GiB", "three pictures of 100 MiB", "60 layers of 32 MiB"])
def test_layers_that_hold_too_much_together(binary, tmp_path, kind):
    """Each layer of a block was limited by itself, so a made-up file of 1 MB could fill 64 GB with pictures. The packer opens no more than 192 MiB of streams, and all layers together
    hold about 1.6 GB at the most. Found by the port to Rattle. The limit here is for older versions: they get the memory refused, and say so."""
    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    def zeros(n):                                          # as rows of bits
        return b"\x0e\x08" + number(n // 3000) + bytes(n // 3000)

    n, most = 32 << 20, 1_900_000
    if kind == "60 layers of 32 MiB":
        body = b"\x19\0\0\0" * 60 + zeros(n)
    else:
        each, count = (1 << 30, 1) if "one" in kind else (100 << 20, 3)
        most = 1_000_000 if count == 1 else 270_000
        inner = zeros(each)
        body = b"\x17\0\0\0" + number(count) + b"\0\0\0\0" + (number(each) + number(len(inner)) + inner) * count
    (tmp_path / "packed").write_bytes(b"FST5" + number(n) + bytes(4) + body)
    r = subprocess.run(["bash", "-c", 'ulimit -v "$0"; exec "$1" d "$2" "$3"', str(most), binary, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "not a stream of ours" in r.stderr and not (tmp_path / "out").exists(), r


@pytest.mark.parametrize("wide", [1 << 20, (1 << 15) + 1])
def test_rows_wider_than_any_picture(binary, tmp_path, wide):
    """What a picture's row takes to work with didn't depend on how much data there is, so a file of 490 bytes with 12 blocks filled 2 GB. Found by the port to Rattle.
    The limit here is for older versions: they get the memory refused, and say so."""
    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    (tmp_path / "packed").write_bytes(b"FST5\5" + sum_of(bytes(5)) + b"\3" + number(wide) + b"\4\1\1\0" + b"\0" + bytes(5) + bytes(8))
    r = subprocess.run(["bash", "-c", 'ulimit -v 200000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "not a stream of ours" in r.stderr and not (tmp_path / "out").exists(), r


def test_the_first_part_is_short(binary, tmp_path):
    """Long data is restored by many threads, and each begins with what the first part taught. A made-up file could make that part nearly all of a block, and 48 MB then took 3 GB.
    Found by the port to Rattle. The packer here is built to write a first part of 4 MiB, where half a MiB is allowed, and several parts however little they take."""
    other = build(tmp_path / "other", "-march=native", "-DLN_FIRST=2", "-DLN_FIRSTMOST=(4<<20)", "-DLN_BEARS=1")
    (tmp_path / "in").write_bytes(CASES["columns with a key"] * (9_000_000 // len(CASES["columns with a key"])))
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    subprocess.run([other, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=120, env=env)
    subprocess.run([other, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=120, env=env)
    assert (tmp_path / "back").read_bytes() == (tmp_path / "in").read_bytes()
    r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=120, text=True, env=env)
    assert r.returncode == 1 and "not a stream of ours" in r.stderr, r


def test_only_the_last_fields_are_remembered(tmp_path):
    """The predictor that finds relations between columns kept all fields of a table, at 9 bytes each, which can be 9 times as much as the data. Now it keeps the last million. This build
    keeps 4,096, so that short data gets beyond them. Found by the port to Rattle."""
    few = build(tmp_path / "few", "-march=native", "-DRL_KEEP=12")
    for name in ("columns with a key", "columns with a key, short", "columns with a key, json"):
        for threads in ("1", "4"):
            data = CASES[name] * (3_000_000 // len(CASES[name]) if threads == "4" else 1)
            (tmp_path / "in").write_bytes(data)
            env = {**os.environ, "OMP_NUM_THREADS": threads}
            subprocess.run([few, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=120, env=env)
            subprocess.run([few, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=120, env=env)
            assert (tmp_path / "back").read_bytes() == data, (name, threads)


def test_edges_hold_no_rows(binary, tmp_path):
    """The bytes around the rows of a picture or a table could be a picture or a table again, 60 levels deep, and each level held its own bytes. The packer never wrote that.
    Now they are stored, sorted or foretold by the bytes before them. Found by the port to Rattle."""
    picture = b"\3\x08\4\1\1\0"                # rows of 32 bytes, so that 5 bytes hold none and all are at the edge
    ends = []
    for edge in (b"\0" + bytes(5), picture + b"\0" + bytes(5) + bytes(8)):
        (tmp_path / "packed").write_bytes(b"FST5\5" + sum_of(bytes(5)) + picture + edge + bytes(8))
        r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True)
        ends.append((r.returncode, "not a stream of ours" in r.stderr))
    assert ends == [(0, False), (1, True)] and (tmp_path / "out").read_bytes() == bytes(5)


def test_differences_need_a_number_before_them(binary, tmp_path):
    """Numbers in text may be stored as what they differ by from the last one at such a place. A made-up file named a difference where no number had been, and got whatever the memory held.
    And the text with differences could be three times as long as the data, which no block's claim for memory covers. Both found by the port to Rattle."""
    says = []
    for text, n in ((b"x" * 17 + b"a5a\0" + b"1", 21), (b"x" * 17 + b"abc\0" + b"1", 21), (b"x" * 21, 20), (b"x" * 22, 20)):
        packed = b"\x09\1\0\0" + bytes(32) + bytes([len(text), 0]) + text
        (tmp_path / "packed").write_bytes(b"FST5" + bytes([n]) + b"\1\2\3\4" + packed)
        r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True)
        says.append((r.returncode, "checksum" in r.stderr, "not a stream of ours" in r.stderr))
    assert says == [(1, True, False), (1, False, True)] * 2


def test_one_wide_line_does_not_widen_the_table(binary, tmp_path):
    """The numbers of a text make a table, with a column for the first of each line, one for the second and so on. A single line with 64 numbers made it 64 wide for all lines, however short,
    so 2 MB of text took 238 MiB to restore, and a block could have taken 16 GiB. Found by the port to Rattle."""
    g = np.random.default_rng(38)
    walks = np.cumsum(g.normal(0, 0.5, (9000, 12)), axis=0) + np.linspace(300, 1500, 12) + g.normal(0, 0.25, (9000, 12))
    lines = [",".join(f"{v:.2f}" for v in row) + "\n" for row in walks]
    short = "-\n" * (1 << 18)
    data = (short + "".join(lines[:4500]) + ",".join(["1"] * 64) + "\n" + "".join(lines[4500:]) + short).encode()
    (tmp_path / "text").write_bytes(data)
    most = []
    for step, source, target in (("c", "text", "packed"), ("d", "packed", "back")):
        # by a small process of its own, since one that was started from here would begin with what this one holds
        ask = "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, capture_output=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10)"
        r = subprocess.run([sys.executable, "-I", "-c", ask, binary, step, tmp_path / source, tmp_path / target], env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, check=True)
        most.append(int(r.stdout))
    assert (tmp_path / "back").read_bytes() == data
    assert most[0] < 150 and most[1] < 6 * len(data) / (1 << 20) + 32, most


def test_numbers_in_text_have_to_fit(binary, tmp_path):
    """Made-up streams of numbers in text: with a table larger than the text, and with a text that ends too soon, so that the rest would have been what the memory held."""
    (tmp_path / "raw.c").write_text("""#define main fast_main
#include "fast.c"
#undef main
int main(int argc, char **argv) {                        // raw TEXT COLUMNS LENGTH: the text as it is, a table of zeros, and a length that may be wrong
    bwtcm_tables();
    static uint8_t in[1 << 16], zeros[1 << 20];
    FILE *f = fopen(argv[1], "rb");
    const int64_t k = (int64_t)fread(in, 1, sizeof in, f);
    const int columns = atoi(argv[2]);
    int64_t rows = 1;
    for (int64_t i = 0; i < k; i++) rows += in[i] == '\\n';
    Buf b = {0};
    put(&b, "FST5", 4); put_u64(&b, (uint64_t)atoll(argv[3])); put(&b, "\\1\\2\\3\\4", 4);
    put_u64(&b, PATH_TEXT); put_u64(&b, '\\n'); put_u64(&b, 1 + 1); put_u64(&b, (uint64_t)columns);
    for (int c = 0; c < columns; c++) { put_u64(&b, 1); put_u64(&b, 0); }
    put_u64(&b, (uint64_t)k);
    bwt_encode_raw(in, k, &b);
    if (columns) num_encode(zeros, rows * columns * 4, (NumCfg){4, columns, 2, 1, 0}, &b);
    fwrite(b.p, 1, (size_t)b.n, stdout);
    return 0;
}
""")
    build(tmp_path / "raw", "-march=native", "-w", f"-I{FAST}", source=tmp_path / "raw.c")

    def restore(n, columns, text):
        (tmp_path / "plain").write_bytes(text)
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        (tmp_path / "packed").write_bytes(subprocess.run([tmp_path / "raw", tmp_path / "plain", str(columns), str(n)], capture_output=True, check=True, env=env).stdout)
        r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True)
        return r.returncode, "checksum" in r.stderr, "not a stream of ours" in r.stderr

    lines = b"ab\n" * 200                               # 201 rows, no numbers
    assert restore(600, 0, lines) == (1, True, False)
    assert restore(601, 0, lines) == (1, False, True)    # one byte short
    assert restore(599, 0, lines) == (1, False, True)    # one too many
    assert restore(600, 2, lines) == (1, True, False)    # 402 numbers of at most 428
    assert restore(600, 3, lines) == (1, False, True)


def test_no_more_exceptions_than_values(binary, tmp_path):
    """A table of numbers with decimals names the values that aren't. All could be the same one, so there could be more of them than values, and each took 12 bytes. Found by the port to Rattle."""
    says = []
    for exceptions in (1, 2):
        table = b"\2\4\1\0\1\0\1" + bytes([exceptions]) + (b"\0" + bytes(4)) * exceptions + b"\0\0d" + bytes(100)
        (tmp_path / "packed").write_bytes(b"FST5\4" + b"\1\2\3\4" + table)
        r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=60, text=True)
        says.append((r.returncode, "checksum" in r.stderr, "not a stream of ours" in r.stderr))
    assert says == [(1, True, False), (1, False, True)]


def one_block(text: bytes, zeros: int) -> bytes:
    """A zip-style stream of a single block with fixed codes: the text by its cheapest tokens, as careful packers do it, and then zeros."""
    lengths = [(3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 1), (13, 1), (15, 1), (17, 1), (19, 2), (23, 2), (27, 2), (31, 2), (35, 3), (43, 3), (51, 3), (59, 3),
               (67, 4), (83, 4), (99, 4), (115, 4), (131, 5), (163, 5), (195, 5), (227, 5), (258, 0)]
    distances = [(1, 0), (2, 0), (3, 0), (4, 0)] + [(1 + (2 + k % 2 << k // 2 - 1), k // 2 - 1) for k in range(4, 30)]
    slot = {n: max(k for k in range(29) if lengths[k][0] <= n) for n in range(3, 259)}

    def far(d):
        return max(k for k in range(30) if distances[k][0] <= d)

    def symbol(y):
        return f"{48 + y:08b}" if y < 144 else f"{256 + y:09b}" if y < 256 else f"{y - 256:07b}" if y < 280 else f"{y - 88:08b}"

    def number(value, bits):                                      # these stand the other way round
        return format(value, f"0{bits}b")[::-1] if bits else ""

    def match(n, d):
        k, j = slot[n], far(d)
        return symbol(257 + k) + number(n - lengths[k][0], lengths[k][1]) + f"{j:05b}" + number(d - distances[j][0], distances[j][1])

    before, near = {}, []                                         # the nearest match of each length
    for p in range(len(text)):
        best, found = 2, []
        for q in reversed(before.get(text[p:p + 3], [])):
            if p - q > 32768:
                break
            n = 3
            while n < 258 and p + n < len(text) and text[q + n] == text[p + n]:
                n += 1
            if n > best and p + n <= len(text):
                found.append((n, p - q))
                best = n
        before.setdefault(text[p:p + 3], []).append(p)
        near.append(found)
    cost, pick = [0] * (len(text) + 1), [None] * len(text)
    for p in reversed(range(len(text))):
        cost[p], low = cost[p + 1] + len(symbol(text[p])), 3
        for most, d in near[p]:
            for n in range(low, most + 1):
                c = cost[p + n] + len(match(n, d))
                if c < cost[p]:
                    cost[p], pick[p] = c, (n, d)
            low = most + 1
    bits, p = ["1", "10"], 0
    while p < len(text):
        bits.append(match(*pick[p]) if pick[p] else symbol(text[p]))
        p += pick[p][0] if pick[p] else 1
    bits = "".join(bits) + symbol(0) + match(258, 1) * (zeros // 258) + symbol(256)
    bits += "0" * (-len(bits) % 8)
    return int(bits[::-1], 2).to_bytes(len(bits) // 8, "little")


def test_a_stream_of_one_block(binary, tmp_path):
    """Most programs end a block of a zip-style stream early, but one may hold everything. To say which tokens a careful packer takes, both sides look at the text of a block at once, at 56 bytes
    for each byte. So a file of 300 KB took 2.2 GB to restore, more than the 2 GB that we promise. Found by the port to Rattle."""
    start, data = prose(40_000, seed=5), b""
    for stream in (deflate(start, 6), one_block(start, 12_000_000)):       # fixed codes are looked for only behind a usual stream
        text = zlib.decompress(stream, -15)
        data += b"\x1f\x8b\x08" + bytes(5) + b"\2\3" + stream + zlib.crc32(text).to_bytes(4, "little") + len(text).to_bytes(4, "little")
    (tmp_path / "in").write_bytes(data)
    most = []
    for step, source, target in (("c", "in", "packed"), ("d", "packed", "back")):
        ask = "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True, capture_output=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10)"
        r = subprocess.run([sys.executable, "-I", "-c", ask, binary, step, tmp_path / source, tmp_path / target], env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, check=True)
        most.append(int(r.stdout))
    assert (tmp_path / "back").read_bytes() == data
    assert (tmp_path / "packed").stat().st_size < len(data) / 5     # so it was opened, and the memory is what that takes
    assert most[0] < 250 and most[1] < 150, most


def test_a_piece_with_more_text_than_its_length_allows(binary, tmp_path):
    """The packer opens streams until their texts are 192 MiB long, and may end a piece of the data there. By then it had gone by the length of all the data, but the decoder by that of the
    piece. So an archive with streams that hold over 32 times their length, and then one that didn't fit any more, was packed and then refused. Found by reading for the port to Rattle."""
    rng = random.Random(1)

    def much(n):
        out = bytearray(rng.randbytes(4000))
        while len(out) < n:
            length = rng.randint(75, 225)
            at = len(out) - rng.randint(length, min(len(out), 30000))
            out += out[at:at + length]
            out.append(rng.randrange(256))
        return bytes(out[:n])

    start, data, opened = much(8 << 20), b"", 0
    while len(data) < 4_500_000:
        text = rng.randbytes(50) + start[50:]
        data += rng.randbytes(20) + deflate(text, 6)
        opened += len(text)
    assert 32 * len(data) + 4096 < opened < 192 << 20
    data += rng.randbytes(20) + deflate(start * 7 + start[:4 << 20], 6) + rng.randbytes(5 << 20)
    (tmp_path / "in").write_bytes(data)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "packed").stat().st_size < 7_000_000              # so they were opened
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == data


def test_files_that_say_they_hold_much(binary, tmp_path):
    """Three ways of packing took what a file says of its own size: 512 columns for each of 3 million records, 6 million empty blocks of a camera picture in 8 KB, and 100 million notes
    on a stream of LZW in 53 KB. The first two filled more than 2 GB, and the third 767 MB. Found by reading for the port to Rattle. The limit here is for older versions."""
    maker = build(tmp_path / "made_up", "-march=native", "-w", f"-I{FAST}", source=Path(__file__).with_name("made_up.c"))
    says = []
    for what in (["chain", 4000, 1000, 4], ["chain", 1 << 25, 400_000, 512], ["cosines", 1 << 25, 100_000, 2, 1], ["cosines", 1 << 25, 6_291_456, 2, 1], ["lzw", 1 << 30, 100_000_000]):
        subprocess.run([maker, what[0], tmp_path / "packed", *map(str, what[1:])], check=True, capture_output=True, timeout=120)
        r = subprocess.run(["bash", "-c", 'ulimit -v 700000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "back"], capture_output=True, timeout=60, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
        says.append("restored" if r.returncode == 0 else "refused" if "not a stream of ours" in r.stderr else "wrong checksum" if "checksum" in r.stderr else r.stderr)
    assert says == ["wrong checksum", "refused", "restored", "refused", "refused"]      # the first and the third say no more than there is


@pytest.mark.parametrize("what", ["nothing", "gap", "pieces"])
def test_pieces_that_no_stream_has(binary, tmp_path, what):
    """A stream may lie in pieces, as in a PNG. A made-up file could say that a negative number of bytes lies between them, or that there are 67 million pieces, which took 1 GB
    before it was refused. Found by reading for the port to Rattle. The packer here is built to write such numbers."""
    text = (FAST / "fast.c").read_text()

    def change(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    if what == "gap":
        change("cut->gap = (int)fl_num(m, c, 0, cut->gap);", "if (c->dec) cut->gap = (int)fl_num(m, c, 0, cut->gap); else fl_num(m, c, 0, 0xffffffffll);")
    if what == "pieces":
        change("const int64_t pieces = fl_num(m, c, 1, cut->n);", "const int real = cut->n; if (!c->dec) cut->n = INT32_MAX / 32; const int64_t pieces = fl_num(m, c, 1, cut->n); if (!c->dec) cut->n = real;")
        change("for (int64_t k = 0; k < pieces; k++) {\n        if (k == cut->cap)", "for (int64_t k = 0; k < (c->dec ? pieces : cut->n); k++) {\n        if (k == cut->cap)")
        change("    cut->n = (int)pieces;\n}\n", "    if (!c->dec) for (int64_t k = cut->n; k < pieces; k++) code_p(c, 1, &m->flag[1], 4);\n    else cut->n = (int)pieces;\n}\n")
    if what != "nothing":                                          # and it has to write what it would refuse
        start = text.index("static void cut_notes(")
        at = text.index("must(pieces > 1", start)
        text = text[:at] + "if (c->dec) " + text[at:]
    (tmp_path / "other.c").write_text(text)
    other = build(tmp_path / "other", "-march=native", "-w", f"-I{FAST}", source=tmp_path / "other.c")
    stream = zlib.compress(sentences(300_000).encode(), 6)
    data = b"\x89PNG\r\n\x1a\n" + b"A" * 60
    for k in range(0, len(stream), 8192):
        piece = b"IDAT" + stream[k:k + 8192]
        data += (len(piece) - 4).to_bytes(4, "big") + piece + zlib.crc32(piece).to_bytes(4, "big")
    (tmp_path / "in").write_bytes(data + b"end of the data" * 10)
    subprocess.run([other, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=60)
    r = subprocess.run(["bash", "-c", 'ulimit -v 700000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "back"], capture_output=True, timeout=60, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    if what == "nothing":
        assert r.returncode == 0 and (tmp_path / "back").read_bytes() == (tmp_path / "in").read_bytes(), r
    else:
        assert r.returncode == 1 and "not a stream of ours" in r.stderr and not (tmp_path / "back").exists(), r


@pytest.mark.parametrize("size", [3_000, 300_000], ids=["one block", "several"])
def test_check_after_packing(tmp_path, size):
    """`c --check` restores what it packed in another process, and keeps it only if that gives the file again. The second packer here has a fault: it packs one wrong byte."""
    data = (sentences(size) * 2)[:size].encode()
    (tmp_path / "in").write_bytes(data)
    good = build(tmp_path / "good", "-march=native", "-w", "-DFILE_BLOCK=65536")
    text = (FAST / "blocks.h").read_text()
    for old, new in [("        compress(in, n, &out, NULL);\n", "        in[n / 2] ^= 1;\n        compress(in, n, &out, NULL);\n"),
                     ("            s[0] = pack(in, m, &p->p, &b, NULL);\n", "            in[m / 2] ^= k == 2;\n            s[0] = pack(in, m, &p->p, &b, NULL);\n")]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    shutil.copytree(FAST, tmp_path / "src", ignore=lambda d, names: [n for n in names if not n.endswith((".c", ".h"))])
    (tmp_path / "src" / "blocks.h").write_text(text)
    bad = build(tmp_path / "bad", "-march=native", "-w", "-DFILE_BLOCK=65536", source=tmp_path / "src" / "fast.c")

    def pack(engine, *args):
        return subprocess.run([engine, "c", *args], capture_output=True, timeout=120, text=True, cwd=tmp_path)

    assert pack(good, "in", "plain").returncode == 0 and pack(good, "--check", "in", "packed").returncode == 0
    packed = (tmp_path / "packed").read_bytes()
    assert packed == (tmp_path / "plain").read_bytes()
    assert pack(good, "--check", "in", "split", "1024").returncode == 0
    names = sorted(tmp_path.glob("split.*"))
    assert b"".join(n.read_bytes() for n in names) == packed
    before = set(tmp_path.iterdir())
    assert pack(bad, "in", "wrong").returncode == 0                # it says that all is well
    assert (tmp_path / "wrong").read_bytes() != packed
    for args in [("packed",), ("new",), ("other", "1024")]:
        r = pack(bad, "--check", "in", *args)
        assert r.returncode == 1 and "doesn't give this file again" in r.stderr, r
    assert (tmp_path / "packed").read_bytes() == packed            # the older one is still there, and nothing else is left
    assert set(tmp_path.iterdir()) == before | {tmp_path / "wrong"}
    assert "can be checked" in pack(good, "--check", "in", "/dev/null").stderr


def test_records_with_empty_strings(binary, tmp_path):
    """An empty string of a record takes one byte, and restoring took another 12 for it, which nobody counted: a block of 32 MiB that said 224 MiB took 283. No made-up packed file is
    needed for that. Found by reading for the port to Rattle."""
    rng = random.Random(1)
    fields = 94
    pool = [bytes([k]) + bytes(rng.choices(range(97, 123), k=k)) for k in (1, 2, 3) for _ in range(300)]
    own = [rng.sample(pool, 60) for _ in range(fields)]
    block = bytearray()
    while len(block) < 1 << 24:
        kind = 7 if rng.random() < 0.45 else 8 + rng.randrange(2)
        if kind == 7:
            body = b"".join(o[int(60 * rng.random() ** 2)] if rng.random() < 0.93 else rng.choice(pool) for o in own)
        else:
            body = bytes(kind % 2 * (fields - 1)) + rng.choice(pool) + bytes((1 - kind % 2) * (fields - 1))
        block += bytes([kind]) + struct.pack("<H", len(body)) + body
    (tmp_path / "in").write_bytes(block)
    # On one thread, since each part more takes a predictor of its own, which is counted and has a test of its own
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"})
    # the version before needs 194,000 here, and this one 120,000
    r = subprocess.run(["bash", "-c", 'ulimit -v 155000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "back"], capture_output=True, timeout=300, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0 and (tmp_path / "back").read_bytes() == block, r


def test_large_picture_that_is_nearly_empty(binary, tmp_path):
    """The packer held the squares of the first color against a limit, and restoring those of all three. The limit went by the bytes, so a scanned page of 22 million pixels, whose colors
    begin in passes of their own, was packed without a complaint and never came back. Found by the port to Rattle."""
    picture = in_passes(330, 330, script=APART, grain=0, least=60, change=lambda b: b * (np.arange(len(b))[:, None] % 33_000 < 40))
    assert 4 * 330 * 330 < len(picture) / 2 + (1 << 19) < 6 * 330 * 330
    (tmp_path / "in").write_bytes(picture)
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "packed").stat().st_size < len(picture) / 50              # as numbers, so that it says something
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "out"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "out").read_bytes() == picture


def test_pieces_count_as_memory(binary, tmp_path):
    """Each block says how much memory it takes, and as many are restored at once as fit into 2 GB together. A stream in pieces of one byte takes 40 bytes for each of them, and these
    weren't counted: such a block said 289 MiB and took 427. Found by reading for the port to Rattle. The packer here is built to write such a file, as the one before did."""
    text = (FAST / "fast.c").read_text()
    for old, new in [("CUT_MEAN = 64", "CUT_MEAN = 0"), ("+ pieces * (int64_t)sizeof(CutPiece) + (rules ? ", "+ (0 ? ")]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (tmp_path / "other.c").write_text(text)
    other = build(tmp_path / "other", "-march=native", "-w", f"-I{FAST}", source=tmp_path / "other.c")
    rng = random.Random(5)
    words = [bytes(rng.randrange(97, 123) for _ in range(rng.randrange(3, 9))) for _ in range(5000)]
    block = bytearray()
    for k in range(40):                                            # with numbers that follow from the streams, so that each run between them is noted
        body = b" ".join(rng.choice(words) for _ in range(300))
        s = deflate(body, 6)
        block += b"entry %d" % k + s + b"PK\x07\x08" + struct.pack("<III", zlib.crc32(body), len(s), len(body))
    long = deflate(b" ".join(rng.choice(words) for _ in range(2_100_000)), 6)
    mark, first = bytes([1, 0xAB, 0xCD, 0xEF]), 8000
    pieces = np.empty((len(long) - first, 5), dtype=np.uint8)
    pieces[:, :4], pieces[:, 4] = list(mark), np.frombuffer(long[first:], dtype=np.uint8)
    block += b"a long one" + mark + long[:first] + pieces.tobytes()
    assert 30 << 20 < len(block) < 1 << 25
    block += rng.randbytes((1 << 25) - len(block))
    (tmp_path / "in").write_bytes(bytes(block) * 2)
    subprocess.run([other, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "packed").stat().st_size < 10_000_000       # so the pieces were joined
    r = subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], capture_output=True, timeout=300, text=True)
    assert r.returncode == 1 and not (tmp_path / "back").exists(), r
    subprocess.run([binary, "c", tmp_path / "in", tmp_path / "packed"], check=True, capture_output=True, timeout=300)
    subprocess.run([binary, "d", tmp_path / "packed", tmp_path / "back"], check=True, capture_output=True, timeout=300)
    assert (tmp_path / "back").read_bytes() == (tmp_path / "in").read_bytes()


@pytest.mark.parametrize("length", [(1 << 30) + 1, 1 << 31, 1 << 34, 1 << 40, (1 << 63) - 1])
@pytest.mark.parametrize("path", [b"\x0c\4ACGT", b"\x0e\x08"], ids=["few values", "rows of bits"])
def test_lengths_that_no_block_has(binary, tmp_path, path, length):
    """A byte of zeros may stand for thousands of symbols, so a made-up file of 1 MB that said it holds 16 GB went on until the memory was full. Nothing over 1 GiB is ever packed
    at once. Found by the port to Rattle. The limit here keeps an older version from doing that to the machine of whoever runs this."""
    def number(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    (tmp_path / "packed").write_bytes(b"FST5" + number(length) + bytes(4) + path + number(1_000_000) + bytes(1_000_000))
    r = subprocess.run(["bash", "-c", 'ulimit -v 4000000; exec "$0" d "$1" "$2"', binary, tmp_path / "packed", tmp_path / "out"], capture_output=True, timeout=30, text=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 1 and "not a stream of ours" in r.stderr and not (tmp_path / "out").exists(), r


@pytest.mark.parametrize("flags", [("-march=native",), ("-march=x86-64-v3",), ("-march=x86-64-v3", "-DDC_PLAIN", "-ffp-contract=off")], ids=["native", "halves", "plain"])
def test_compiled_in_two_parts(binary, tmp_path, flags):
    """The predictor of the last bytes may come from another compiler than the rest (lastbytes.c). The archives have to be the same, byte for byte, and either program restores them."""
    def compiled(compiler, source, *more):
        out = tmp_path / f"{compiler}-{source.stem}.o"
        done = subprocess.run([compiler, "-O2", *flags, *more, "-w", f"-I{FAST}/lib/libsais/include", "-c", str(source), "-o", str(out)], capture_output=True, text=True)
        assert not done.returncode, done.stderr[-1500:]
        return str(out)

    rest = [compiled("cc", FAST / "fast.c", "-DAPART", "-fopenmp", "-DLIBSAIS_OPENMP"), compiled("cc", FAST / "lib/libsais/src/libsais.c", "-fopenmp", "-DLIBSAIS_OPENMP")]
    others = []
    for compiler in filter(shutil.which, ("cc", "clang")):
        others.append(tmp_path / f"by-{compiler}")
        subprocess.run(["cc", "-fopenmp", *rest, compiled(compiler, FAST / "lastbytes.c"), "-o", str(others[-1]), "-lzstd", "-lm"], check=True, capture_output=True)
    dice = random.Random(5)
    source = (FAST / "fast.c").read_bytes()
    program = Path(binary).read_bytes()
    table = b"".join(struct.pack("<HIBf", k % 700, 1000 + 7 * k, dice.choice(b"abc"), math.sin(k / 50) * 40) for k in range(20_000))
    rows = "".join(f"{k},{dice.randrange(900)},{k * 3 + 17},{dice.choice(('north', 'south', 'east'))},{dice.random():.3f}\n" for k in range(9_000)).encode()
    picture = bytes(min(255, max(0, int(128 + 60 * math.sin(x / 40) + 50 * math.cos(y / 25) + dice.randrange(9)))) for y in range(300) for x in range(400))
    kinds = {"text": source[:400_000], "short text": source[:30_000], "program": program[:500_000], "short program": program[60_000:90_000], "table": table, "rows": rows, "picture": picture, "tiny": source[:700], "all": source[:50_000] + program[:50_000] + table[:50_000]}
    for name, data in kinds.items():
        (tmp_path / "in").write_bytes(data)
        subprocess.run([str(binary), "c", str(tmp_path / "in"), str(tmp_path / "one")], check=True, capture_output=True)
        for other in others:
            subprocess.run([str(other), "c", str(tmp_path / "in"), str(tmp_path / "two")], check=True, capture_output=True)
            assert (tmp_path / "one").read_bytes() == (tmp_path / "two").read_bytes(), f"{name}, {other.name}"
            subprocess.run([str(other), "d", str(tmp_path / "one"), str(tmp_path / "back")], check=True, capture_output=True)
            assert (tmp_path / "back").read_bytes() == data, f"{name}, {other.name}"


def test_first_rows_that_take_more_than_all(binary, tmp_path):
    """Trials of a picture take away what the first row of each sample costs, since all of the data has only one. In four rows of 7,936 bytes, the first took more than all four, so the length of what had been written
    fell below 0, and the next byte went in front of the buffer. The data is made up (forge.py, colors), with all that isn't needed for this set to 0."""
    data = lzma.decompress(Path(__file__).with_name("long_rows.xz").read_bytes())
    (tmp_path / "in").write_bytes(data)
    for threads in (1, 8):
        assert forge.fault(str(binary), tmp_path / "in", 60, threads=(threads, 1)) == ""


def test_no_sum_out_of_range(tmp_path):
    """Steps between 64-bit words wrap around, and C leaves that open for signed numbers. Floats with both signs, as where -9999 stands for what is missing, have such steps.
    The search for where rows begin took the plain difference, in three places. Called alone, as few inputs get there."""
    (tmp_path / "try.c").write_text("""
#define main engine
#include "fast.c"
#undef main
int main(int argc, char **argv) {
    int64_t n;
    uint8_t *const in = slurp(argv[1], &n);
    NumCfg g = {.w = 8, .c = atoi(argv[2])};
    const int64_t at = row_start(in, n, g);
    return at < 0 || at > n;
}
""")
    exe = build(tmp_path / "try", "-march=native", "-O1", "-w", f"-I{FAST}", "-fsanitize=signed-integer-overflow", "-fno-sanitize-recover=all", source=tmp_path / "try.c")
    g = np.random.default_rng(6)
    for across in (2, 3, 7):                                 # measurements with one decimal, and a few that are missing
        x = np.round(np.cumsum(g.normal(0, 0.3, (5000, across)), axis=0) + np.arange(across) * 2 + 20, 1)
        (tmp_path / "in").write_bytes(np.where(g.random(x.shape) < 0.03, -9999, x).tobytes())
        done = subprocess.run([exe, tmp_path / "in", str(across)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-400:]
