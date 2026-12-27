"""Uncompressed video, alone or with sound (fast/video.h, venc.h, vid.h, frames.h, between.h): found by what its samples are like, and given back exactly.

The videos are made here: a picture that moves, with some grain, in the forms that files hold them in.
"""

import os
import struct
import subprocess
import zlib

import numpy as np
import pytest
from test_blocks import run, there_and_back
from test_fast import build, forge

VIDEO = 27                        # the number of the path
FORMS = ["420", "422", "444", "gray", "nv12", "uyvy", "yuyv", "bgr", "bgra"]


@pytest.fixture(scope="session")
def fast(tmp_path_factory):
    """As it is, but small data is searched for all forms, and not only from 1 MiB on."""
    return build(tmp_path_factory.mktemp("video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072")


@pytest.fixture(scope="session")
def tight(tmp_path_factory):
    """Blocks of 200 KB, those of video 800 KB, and buffers for coded data that begin with next to nothing."""
    return build(tmp_path_factory.mktemp("tight_video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072", "-DFILE_BLOCK=200000", "-DFILM_BLOCK=800000", "-DCODER_SMALL")


@pytest.fixture(scope="session")
def long(tmp_path_factory):
    """Blocks are long from 256 KiB on, and not only from 64 MiB on: only video may be in such a one, and restoring it may hold no more than the block says."""
    return build(tmp_path_factory.mktemp("long_video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072", "-DFILE_BLOCK=160000", "-DFILM_BLOCK=1000000", "-DLONGEST_BLOCK=262144")


@pytest.fixture(scope="session")
def plain(tmp_path_factory):
    """For processors without AVX-512, where other code decodes the samples: with AVX2, and without any vectors in it."""
    make = lambda name, *how: build(tmp_path_factory.mktemp(name) / "fast", *how, "-ffp-contract=off", "-DVF_SMALL_WHOLE=131072")
    return make("half_as_wide", "-march=x86-64-v3"), make("no_vectors", "-march=x86-64-v3", "-DVK_PLAIN")


def scene(frames: int, w: int, h: int, bits: int = 8, grain: float = 1.0, seed: int = 1):
    """The planes of each frame, all of full size: noise as in nature, where large things have more contrast than small ones, some boxes on it, and it moves."""
    g = np.random.default_rng(seed)
    far, rows, cols = 64, h + 128, w + 128
    down, across = np.fft.fftfreq(rows)[:, None], np.fft.rfftfreq(cols)[None]
    fall = 1 / np.maximum(np.hypot(down, across), 0.004) ** 1.3
    whole = [np.fft.irfft2(np.fft.rfft2(g.normal(0, 1, (rows, cols))) * fall, (rows, cols)) for _ in range(3)]
    whole = [p / p.std() * spread for p, spread in zip(whole, (38, 9, 9))]
    for _ in range(12):
        a, b, light = int(g.integers(0, rows - 20)), int(g.integers(0, cols - 20)), g.uniform(-50, 50)
        for p, much in zip(whole, (1, 0.3, -0.3)): p[a:a + rows // 4, b:b + cols // 6] += light * much
    out = []
    for t in range(frames):
        a, b = (3 * t) % far, (5 * t) % far
        planes = [128 + p[a:a + h, b:b + w] + g.normal(0, grain * much, (h, w)) for p, much in zip(whole, (1, 0.4, 0.4))]
        out.append([np.clip(np.round(p * (1 << bits - 8)), 0, (1 << bits) - 1).astype("<u2" if bits > 8 else np.uint8) for p in planes])
    return out


def lay(planes, form: str) -> bytes:
    """A frame as files hold it."""
    y, u, v = planes
    h, w = y.shape
    if form == "gray": return y.tobytes()
    if form == "444": return y.tobytes() + u.tobytes() + v.tobytes()
    if form == "422": return y.tobytes() + u[:, ::2].tobytes() + v[:, ::2].tobytes()
    if form == "420": return y.tobytes() + u[::2, ::2].tobytes() + v[::2, ::2].tobytes()
    if form == "nv12": return y.tobytes() + np.stack([u[::2, ::2], v[::2, ::2]], 2).tobytes()
    if form in ("uyvy", "yuyv"):
        color = np.empty_like(y)
        color[:, ::2], color[:, 1::2] = u[:, ::2], v[:, ::2]
        return np.stack([color, y] if form == "uyvy" else [y, color], 2).tobytes()
    return np.stack([v, y, u] + [np.full_like(y, 255)] * (form == "bgra"), 2).tobytes()


def path(packed: bytes) -> int:
    """The first path of a file that is one block: after the name of the format come its length and a checksum."""
    assert packed[:4] == b"FST5"
    at = 4
    while packed[at] & 128: at += 1
    return packed[at + 5]


def frames_of(packed: bytes) -> int:
    """How many frames were found in a file that is one block: before that number come the planes, the bits, the layout, the size of the picture, that of a frame, what is left of rows, and of each plane three more."""
    assert path(packed) == VIDEO
    at = 4
    while packed[at] & 128: at += 1
    planes, at = number(packed, at + 6)
    for _ in range(6 + 3 * planes): _, at = number(packed, at)
    return number(packed, at)[0]


@pytest.mark.parametrize("form", FORMS)
def test_each_form_is_found(fast, tmp_path, form):
    frames = [lay(f, form) for f in scene(8, 320, 176)]
    marked = there_and_back(fast, tmp_path, b"some header\n" + b"".join(b"FRAME\n" + f for f in frames))
    assert path(marked) == VIDEO
    assert path(there_and_back(fast, tmp_path, b"".join(frames))) == VIDEO            # and without any mark


@pytest.mark.parametrize("form,bits", [("420", 9), ("420", 10), ("422", 10), ("444", 10), ("420", 12)])
def test_samples_of_two_bytes(fast, tmp_path, form, bits):
    for at in (0, 1):                                    # the frames begin at an even place, or at an odd one
        data = b"x" * at + b"".join(lay(f, form) for f in scene(6, 256, 144, bits))
        assert path(there_and_back(fast, tmp_path, data)) == VIDEO


def test_samples_of_fourteen_bits(fast, tmp_path):
    """Whether they are found or not."""
    for form in ("420", "444", "gray"):
        there_and_back(fast, tmp_path, b"".join(lay(f, form) for f in scene(6, 256, 144, 14)))


@pytest.mark.parametrize("w,h", [(321, 177), (322, 178), (319, 200), (352, 145), (200, 330), (1500, 34)])
def test_odd_sizes(fast, tmp_path, w, h):
    for form in ("420", "422", "444"):
        there_and_back(fast, tmp_path, b"head" + b"".join(lay(f, form) + b"mark" for f in scene(6, w, h)))


def test_cut_anywhere(fast, tmp_path):
    frames = [lay(f, "420") for f in scene(9, 320, 176)]
    data, one = b"".join(b"FRAME\n" + f for f in frames), len(frames[0]) + 6
    for a, b in ((0, len(data) - one // 2), (one // 2, len(data)), (1, len(data) - 1), (one - 7, 3 * one + 5), (0, one), (0, 2 * one)):
        there_and_back(fast, tmp_path, data[a:b])


def test_sound_between_the_frames(fast, tmp_path):
    """It is taken out and packed as one, and the frames as if it weren't there."""
    t = np.arange(48_000) / 48_000
    left, right = np.sin(2700 * t) * 9000 + np.sin(5100 * t) * 3000, np.sin(2705 * t + 1) * 8000
    sound = np.stack([left, right], 1).astype("<i2").tobytes()
    frames = [lay(f, "420") for f in scene(12, 320, 176)]
    alone, piece = b"".join(frames), 1600 * 4
    both = b"".join(f + b"01wb" + sound[k * piece:(k + 1) * piece] + b"00dc" for k, f in enumerate(frames))
    packed = there_and_back(fast, tmp_path, both)
    assert path(packed) == VIDEO
    least = len(there_and_back(fast, tmp_path, alone)) + len(there_and_back(fast, tmp_path, sound[:12 * piece]))
    assert len(packed) < 1.02 * least + 300


def test_frames_that_stand_still_take_nothing(fast, tmp_path):
    f = [b"FRAME\n" + lay(p, "420") for p in scene(3, 320, 176, grain=4)]
    moving = len(there_and_back(fast, tmp_path, b"".join(f)))
    standing = len(there_and_back(fast, tmp_path, f[0] * 5 + f[1] * 20 + f[2] * 5))
    assert standing < moving + 200


@pytest.mark.parametrize("between", ["nothing", "a mark", "a mark and sound"])
def test_films_with_black_frames(fast, tmp_path, between):
    """A black frame has no edges, so it can't be seen where it begins. But the film goes on behind it, and what is around frames tells where they are."""
    first, second = ([lay(f, "420") for f in scene(12, 352, 288, seed=s)] for s in (1, 2))
    black = bytes([16]) * (352 * 288) + bytes([128]) * (352 * 144)
    sound = (np.sin(np.arange(200_000) * 0.05) * 9000 + np.random.default_rng(1).normal(0, 30, 200_000)).astype("<i2").tobytes()
    for film in (first + [black] * 6 + second, [black] * 5 + first + [black] * 2 + second + [black] * 5):
        data, at = [], 0
        for k, f in enumerate(film):
            much = 4 * (700 + 7919 * k % 300) if between == "a mark and sound" and k % 3 else 0
            data.append((b"01wb" + sound[at:at + much] if much else b"") + (b"" if between == "nothing" else b"00db" + struct.pack("<I", len(f))) + f)
            at += much
        assert frames_of(there_and_back(fast, tmp_path, b"".join(data))) == len(film)


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("bar", [8, 80])
def test_black_bars_at_the_sides(fast, tmp_path, bar, bits):
    """The edge that can be seen isn't where rows begin. With samples of two bytes, one frame that is some samples off had sound in it, and then none of them was packed as video."""
    sound = (np.sin(np.arange(200_000) * 0.05) * 9000 + np.random.default_rng(1).normal(0, 30, 200_000)).astype("<i2").tobytes()
    film, data, at = [], [], 0
    for y, u, v in scene(12, 480, 272, bits):
        for p, black in ((y, 16), (u, 128), (v, 128)): p[:, :bar] = p[:, -bar:] = black << bits - 8
        film.append(lay((y, u, v), "420"))
    for k, f in enumerate(film):
        much = 4 * (700 + 7919 * k % 300)
        data.append(b"01wb" + sound[at:at + much] + b"00db" + struct.pack("<I", len(f)) + f)
        at += much
    for whole in (b"".join(film), b"FRAME\n".join(film), b"".join(data)):
        packed = there_and_back(fast, tmp_path, whole)
        assert frames_of(packed) == len(film)
    assert len(packed) < len(there_and_back(fast, tmp_path, b"".join(film))) + len(there_and_back(fast, tmp_path, sound[:at])) + 500


def test_the_last_frame_ends_with_the_data(fast, tmp_path):
    """Nothing is behind it that is unlike its last row, and if all frames are taken for some samples off, it doesn't fit in."""
    for w, h in ((320, 176), (352, 288)):
        film = [lay(f, "420") for f in scene(24, w, h, grain=3)]
        side = [np.roll(np.frombuffer(f, np.uint8), 8).tobytes() for f in film]           # pictures that seem to begin some samples later, as their edge is there
        for frames, least in (film, 24), (side, 24), (film[:8] + side[8:], 23):            # if the edge moves in the middle, and nothing lies between frames, the last one may be left over
            assert frames_of(there_and_back(fast, tmp_path, b"FRAME\n".join(frames))) == 24
            assert least <= frames_of(there_and_back(fast, tmp_path, b"".join(frames))) <= 24


@pytest.mark.parametrize("form,bits,w,h,frames", [("420", 8, 848, 480, 3), ("420", 8, 352, 288, 5), ("420", 10, 320, 176, 5), ("422", 8, 320, 176, 5), ("444", 10, 256, 144, 5), ("gray", 8, 640, 352, 5), ("420", 12, 321, 177, 5)])
def test_other_processors(fast, plain, tmp_path, form, bits, w, h, frames):
    """Each restores what the others have packed. Large frames, smaller ones, and those that hardly change are coded in different ways."""
    moving = [lay(f, form) for f in scene(frames, w, h, bits)]
    data = b"".join(moving + [moving[-1][:9000] + moving[-2][9000:12000] + moving[-1][12000:]] + moving[-1:])
    engines = (fast, *plain)
    for one in engines:
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines:
            assert run(other, "d", tmp_path / "packed", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


def test_clips_of_other_sizes_in_one_file(fast, tmp_path):
    """What a first video leaves is searched for another."""
    clips = [b"".join(b"FRAME\n" + lay(f, "420") for f in scene(n, w, h, grain=3, seed=s)) for n, w, h, s in ((12, 640, 352, 1), (6, 1280, 720, 2))]
    apart = sum(len(there_and_back(fast, tmp_path, c)) for c in clips)
    assert len(there_and_back(fast, tmp_path, clips[0] + b"next" * 128 + clips[1])) < 1.02 * apart + 500


def test_the_packed_file_is_the_same_with_any_number_of_threads(fast, tight, tmp_path):
    """From two on, as for other data."""
    data = b"".join(lay(f, "420") + b"mark" * (k % 3) for k, f in enumerate(scene(40, 320, 176)))
    for binary in (fast, tight):
        assert len({there_and_back(binary, tmp_path, data, threads=t) for t in (2, 5, 16)}) == 1


def test_blocks_of_video(tight, tmp_path):
    """They are longer, and begin where frames do. A file may hold other data before it, after it, and in the middle."""
    frames = [b"FRAME\n" + lay(f, "420") for f in scene(60, 320, 176)]
    noise = np.random.default_rng(1).bytes(700_000)
    film = b"".join(frames)
    alone = there_and_back(tight, tmp_path, film)
    assert alone[:4] == b"FSTB" and len(alone) < 0.6 * len(film)
    for data in (noise + film, film + noise, film[:3_000_000] + noise + film[3_000_000:], film[:1_000_000] + noise[:90_000] + film[1_000_000:]):
        there_and_back(tight, tmp_path, data)


@pytest.mark.parametrize("nearly", ["rows", "table", "steps", "noise"])
def test_what_only_looks_like_video(fast, tmp_path, nearly):
    """Whatever takes it, it comes back, and doesn't get larger than it was."""
    g = np.random.default_rng(3)
    f = np.concatenate([np.stack(p[:1]) for p in scene(8, 320, 176)])
    data = {"rows": g.permutation(f.reshape(-1, 320)), "table": np.cumsum(g.integers(-3, 4, (3000, 160), dtype=np.int16), 0, dtype=np.int16),
            "steps": np.arange(600_000) // 320 % 251, "noise": g.integers(0, 256, 600_000)}[nearly]
    raw = data.astype(np.uint8 if nearly != "table" else "<i2").tobytes()
    assert len(there_and_back(fast, tmp_path, raw)) < len(raw) + 40


@pytest.mark.parametrize("frames", [2, 3, 4])
def test_few_frames_as_large_as_a_block(tight, tmp_path, frames):
    """Three frames of 4K with 10 bits were cut into blocks of one frame each, since less was left than what is looked at to find frames at the end."""
    data = b"".join(b"FRAME\n" + lay(f, "420") for f in scene(frames, 400, 304))
    assert path(there_and_back(tight, tmp_path, data)) == VIDEO


def test_damaged_video(fast, tight, tmp_path):
    """An error, or the data. Never other data, a crash, or a program that doesn't end."""
    g = np.random.default_rng(5)
    sound = (np.sin(np.arange(40_000) * 0.05) * 9000).astype("<i2").tobytes()
    data = b"".join(b"FRAME\n" + lay(f, "420") + sound[k * 5000:(k + 1) * 5000] for k, f in enumerate(scene(14, 320, 176)))
    for binary in (fast, tight):
        packed = there_and_back(binary, tmp_path, data)
        for k in range(120):
            bad = bytearray(packed)
            at = int(g.integers(4, 400 if k % 2 else len(bad)))
            if k % 5 == 0: del bad[at:]
            elif k % 5 == 1: bad[at:at] = g.bytes(3)
            else: bad[at] ^= int(g.integers(1, 256))
            (tmp_path / "bad").write_bytes(bad)
            (tmp_path / "out").unlink(missing_ok=True)
            back = run(binary, "d", tmp_path / "bad", tmp_path / "out", threads=1 + k % 4)
            assert back.returncode in (0, 1), back.returncode
            assert back.returncode or (tmp_path / "out").read_bytes() == data


def test_restoring_takes_little_memory(tight, fast, tmp_path):
    """The frames that others need are few, whatever the length of the film."""
    data = b"".join(b"FRAME\n" + lay(f, "420") for f in scene(80, 640, 352))
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO
    used = subprocess.run(["/usr/bin/env", "python3", "-c", "import resource, subprocess, sys; subprocess.run(sys.argv[1:], check=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)",
                           str(fast), "d", str(tmp_path / "packed"), str(tmp_path / "out")], capture_output=True, text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    assert int(used.stdout) << 10 < len(data) + len(packed) + (40 << 20)


def number(b: bytes, at: int):
    """A number of the format, and where the next thing begins: 7 bits in each byte, the lowest first."""
    v = k = 0
    while True:
        v, k, at = v | (b[at] & 127) << k, k + 7, at + 1
        if b[at - 1] < 128: return v, at


def as_number(v: int) -> bytes:
    out = bytearray()
    while v > 127: out.append(v & 127 | 128); v >>= 7
    return bytes(out) + bytes([v])


def check_sum(p: bytes) -> int:
    """check_sum() of fast.c"""
    h, most = [len(p), 1, 2, 3], (1 << 64) - 1
    mix = lambda a, w: (x := (a ^ w) * 0x9E3779B97F4A7C15 & most) ^ x >> 32
    whole = len(p) // 32 * 32
    for i in range(0, whole, 8): h[i // 8 % 4] = mix(h[i // 8 % 4], int.from_bytes(p[i:i + 8], "little"))
    for c in p[whole:]: h[0] = mix(h[0], c)
    for k in (1, 2, 3): h[0] = mix(h[0], h[k])
    return h[0] & 0xFFFFFFFF


def blocks_of(packed: bytes):
    """What stands before the blocks, and of each its size, how many MiB it says that restoring takes, and what it holds."""
    assert packed[:4] == b"FSTB"
    count, at = number(packed, number(packed, 4)[1])
    head, out = packed[:at], []
    for _ in range(count):
        m, at = number(packed, at)
        mib, at = number(packed, at)
        out.append((number(packed, at)[0], mib, packed[at:at + m]))
        at += m
    return head, out


def joined(head: bytes, blocks) -> bytes:
    sums = [struct.unpack_from("<I", b, number(b, 0)[1])[0] for _, _, b in blocks] + [mib for _, mib, _ in blocks]
    return head + b"".join(as_number(len(b)) + as_number(mib) + b for _, mib, b in blocks) + struct.pack("<I", check_sum(struct.pack(f"<{len(sums)}I", *sums)))


def test_each_byte_of_a_frame_belongs_to_one_sample(fast, tmp_path):
    """A made-up file can say that two planes are at the same place. Then other bytes belong to none, and kept what stood in the memory before. Here that is most likely 0, and the
    checksum is made to fit."""
    planes = scene(8, 320, 176)
    data = b"".join(lay(f, "420") for f in planes)
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO
    begin = number(packed, 4)[1] + 5                     # behind the length, the checksum and the path
    v, at = [], begin
    for _ in range(7 + 9):
        one, at = number(packed, at)
        v.append(one)
    size, quarter = 320 * 176, 320 * 176 // 4
    assert v[0] == 3 and v[2] & 3 == 3 and v[3:5] == [320, 176] and [v[7], v[10], v[13]] == [0, size, size + quarter]
    write = lambda v, out: packed[:begin - 5] + struct.pack("<I", check_sum(out)) + packed[begin - 1:begin] + b"".join(map(as_number, v)) + packed[at:]
    assert write(v, data) == packed
    same = b"".join(y.tobytes() + b[::2, ::2].tobytes() + bytes(quarter) for y, _, b in planes)
    (tmp_path / "bad").write_bytes(write(v[:13] + [size] + v[14:], same))
    assert run(fast, "d", tmp_path / "bad", tmp_path / "out").returncode == 1


def test_frames_that_are_closer_together_than_they_seem(fast, tmp_path):
    """The finder looks at 9 places first, and there the frames are further apart than anywhere else. So there are more of them than it had made room for, and it wrote past the end."""
    w, h, frames = 256, 64, 100
    g = np.random.default_rng(0)
    planes = scene(1, w, h, grain=0)[0]
    picture, near, gaps = lay(planes, "bgra"), w, [w] * frames
    for k in range(9):
        i = int(frames * .985 * k / 8)
        for j in range(max(0, i - 2), min(frames, i + 3)): gaps[j] = near + 14 * w + 40 * k
    there_and_back(fast, tmp_path, b"".join(picture + g.bytes(gap) for gap in gaps))


def test_a_long_block_holds_no_more_than_it_says(long, tmp_path):
    """By that goes how many threads restore it. The packer counts exactly what is held, also for what lies between the frames. A made-up file that says less comes to an end there."""
    film = b"".join(b"FRAME\n" + lay(f, "420") for f in scene(40, 320, 176))
    text = b"".join(b"%d is a number, and %d is another\n" % (k * 7919 % 10007, k) for k in range(40_000))
    data = film + zlib.compress(text) + bytes(range(256)) * 300 + text[:200_000] + film[:-1000]
    packed = there_and_back(long, tmp_path, data)
    head, blocks = blocks_of(packed)
    assert joined(head, blocks) == packed
    refused = 0
    for k, (size, mib, b) in enumerate(blocks):
        least = ((32 << 20) + (2 if size > 1 << 18 else 8) * size >> 20) + 1
        assert mib >= least
        for says in {least - 1, mib - 1, least} - {mib} if size > 1 << 18 else {least - 1}:
            (tmp_path / "bad").write_bytes(joined(head, blocks[:k] + [(size, says, b)] + blocks[k + 1:]))
            (tmp_path / "out").unlink(missing_ok=True)
            back = run(long, "d", tmp_path / "bad", tmp_path / "out")
            assert back.returncode == 1 or (says >= least and (tmp_path / "out").read_bytes() == data), (k, size, mib, says)     # some say more than they take
            refused += back.returncode and says >= least
    assert refused > 2                                   # where that much was held, and not by the first look
    (tmp_path / "bad").write_bytes(joined(head, [(size, 1 << 20, b) for size, _, b in blocks]))       # one that says much takes longer
    assert run(long, "d", tmp_path / "bad", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


def test_made_up_videos(fast):
    """`python fast/forge.py ENGINE COUNT SEED "" video` runs far more of them."""
    assert forge.run(str(fast), 60, 801, limit=60, kind="video") == []
