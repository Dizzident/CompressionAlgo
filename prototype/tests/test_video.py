"""Uncompressed video, alone or with sound (fast/video.h, venc.h, vid.h, frames.h, between.h): found by what its samples are like, and given back exactly.

The videos are made here: a picture that moves, with some grain, in the forms that files hold them in.
"""

import os
import struct
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_blocks import blocks_of, joined, run, there_and_back
from test_fast import build, forge

VIDEO = 27                        # the number of the path
FORMS = ["420", "422", "444", "gray", "nv12", "nv16", "uyvy", "yuyv", "bgr", "bgra"]
WORDS = {"v210": ("uyvy", 0, 0, 0), "r210": ("rgb", 1, 0, 0), "dpx": ("rgb", 1, 2, 0), "x2rgb10": ("bgr", 0, 0, 0), "x2rgb10 with two ones": ("bgr", 0, 0, 3), "v410": ("bgr", 0, 2, 0)}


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
def switched(tmp_path_factory):
    """VIDEO_ALWAYS packs whatever looks like a film as one, and VIDEO_NEVER nothing."""
    return build(tmp_path_factory.mktemp("switched_video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072", "-DFAST_SWITCHES")


@pytest.fixture(scope="session")
def doubting(tmp_path_factory):
    """Each film is packed after the usual paths, and only as long as it takes no more than they did."""
    return build(tmp_path_factory.mktemp("doubting_video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072", "-DVIDEO_DOUBTS=1")


@pytest.fixture(scope="session")
def plain(tmp_path_factory):
    """For processors without AVX-512, where other code decodes the samples: with AVX2, and without any vectors in it."""
    make = lambda name, *how: build(tmp_path_factory.mktemp(name) / "fast", *how, "-ffp-contract=off", "-DVF_SMALL_WHOLE=131072")
    return make("half_as_wide", "-march=x86-64-v3"), make("no_vectors", "-march=x86-64-v3", "-DVK_PLAIN")


@pytest.fixture(scope="session")
def checked(tmp_path_factory):
    """Whatever is made in a quick way while restoring is made by the plain code too. If they differ, there is an error."""
    return build(tmp_path_factory.mktemp("checked_video") / "fast", "-march=native", "-DVF_SMALL_WHOLE=131072", "-DV_CHECK")


def test_a_film_comes_back_at_any_limit_of_memory(tmp_path):
    """The packer has to refuse whatever the restorer wouldn't be allowed the memory for. It didn't count the tables of a film whose samples take few of the 256 values, which are 330 KB. So close to the limit
    it wrote an archive that nobody could restore. The proof that films come back found that. Here a film of 2.3 MB is packed at 90 limits, from what is far too little on."""
    limited = build(tmp_path / "limited", "-march=native", "-DHOLD_ROOM=(atoll(getenv(\"ROOM\")))", "-DFILE_BLOCK=1048576", "-DFILM_BLOCK=2097152")
    g = np.random.default_rng(5)
    down, across = np.mgrid[0:240, 0:320].astype(np.float32)
    frames = []
    for t in range(10):
        x, y = across + 3 * t, down + t
        light = np.sin(x / 31 + y / 43) + np.sin(x / 17 - y / 29) * 0.5 + np.sin(x * y / 9000) * 0.4
        color = np.stack([light * 0.22 * much + 0.5 + g.normal(0, 0.008, light.shape) for much in (1, 0.9, 0.8)], -1)
        frames.append(np.rint(np.clip(np.rint(color * 60), 0, 60) * 255 / 60).astype(np.uint8).tobytes())
    data = b"".join(frames)
    (tmp_path / "in").write_bytes(data)

    def at(room):
        env, packed, back = dict(os.environ, ROOM=str(room), OMP_NUM_THREADS="2"), tmp_path / f"{room}.packed", tmp_path / f"{room}.back"
        if subprocess.run([limited, "c", tmp_path / "in", packed], env=env, capture_output=True).returncode: return "refused"
        r = subprocess.run([limited, "d", packed, back], env=env, capture_output=True)
        return "back" if not r.returncode and back.read_bytes() == data else f"lost with {room}: {r.stderr[-90:]}"

    with ThreadPoolExecutor(4) as pool: ends = list(pool.map(at, range(-18_400_000, -9_400_000, 100_000)))
    assert set(ends) == {"refused", "back"}, sorted(set(ends))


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


def stretched(film, w: int, h: int, nx: int, ny: int) -> list:
    """A film that was made larger on its way, as cameras and broadcasters do it: from nx - 1 columns to nx, and from ny - 1 rows to ny, each sample as the mean of the two that are nearest, by how near they are.
    So there are samples of nx x ny kinds in turn. Some are as they were, and others smoother."""
    way = lambda n, many: (np.arange(n) * max(many - 1, 1) // many, (np.arange(n) * max(many - 1, 1) % many / many))
    (y, down), (x, across) = way(h, ny), way(w, nx)
    out = []
    for f in film:
        planes = []
        for p in f:
            q = p.astype(float)
            q = q[y] * (1 - down)[:, None] + q[np.minimum(y + 1, h - 1)] * down[:, None]
            planes.append(np.round(q[:, x] * (1 - across) + q[:, np.minimum(x + 1, w - 1)] * across).astype(p.dtype))
        out.append(planes)
    return out


def with_a_patch(film) -> list:
    """After the third frame only a part of it changes. Those are few samples, which are coded in one state. But it's so wide that all lines of a band are in it at once, each 4 samples behind the one above."""
    out = film[:3]
    for f in film[3:]:
        now = [p.copy() for p in out[-1]]
        for p, q in zip(now, f): p[32:128, 16:240] = q[32:128, 16:240]
        out.append(now)
    return out


def mosaic(planes) -> np.ndarray:
    """What the sensor of a camera sees: one color at each place of a cell of 2 x 2, and the first plane at two of them."""
    y, u, v = planes
    m = y.copy()
    m[::2, ::2], m[1::2, 1::2] = y[::2, ::2] // 4 + u[::2, ::2] // 2, y[1::2, 1::2] // 3 + v[1::2, 1::2] // 3
    return m


def seen(frames: int, w: int, h: int, bits: int) -> list:
    """A scene for mosaics: it moves by an even number of rows. By an odd one, a place has the same color only two frames later, and if that never changes, two frames are taken for one."""
    return scene(2 * frames, w, h, bits)[::2]


def by_a_camera(film, form: str) -> list:
    """The same film as a camera makes it in full color: the sensor saw one of them at each place, and the others there are means of the neighbors that saw them. Red, green and blue, or for the forms with fewer
    columns of color what these give together, and by how much two of them differ from it."""
    def around(p):
        p = np.pad(p, 1, mode="reflect")
        rows = p[:-2] + 2 * p[1:-1] + p[2:]
        return rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]
    half, out = 1 << int(max(p.max() for f in film for p in f)).bit_length() - 1, []        # 128 with 8 bits, 512 with 10
    for f in film:
        m = mosaic(f).astype(int)
        y, x = np.indices(m.shape) % 2
        red, green, blue = (np.where(at, m, (around(m * at) + around(at) // 2) // around(at)) for at in (y & x, y ^ x, 1 - (y | x)))
        planes = [red, green, blue]
        if form in ("422", "nv16", "uyvy", "yuyv", "v210"):
            light = (2 * red + 5 * green + blue + 4) // 8
            planes = [light] + [(c + np.pad(c, ((0, 0), (0, 1)), mode="edge")[:, 1:] + 1) // 2 for c in (half + (blue - light) // 2, half + (red - light) // 2)]
        out.append([p.astype(f[0].dtype) for p in planes])
    return out


def lay(planes, form: str) -> bytes:
    """A frame as files hold it."""
    y, u, v = planes
    h, w = y.shape
    if form == "gray": return y.tobytes()
    if form == "mosaic": return mosaic(planes).tobytes()
    if form[:5] == "tight": return forge.without_gaps(mosaic(planes), *map(int, form.split()[1:]))
    if form in ("444", "gbrp"): return y.tobytes() + u.tobytes() + v.tobytes()
    if form == "422": return y.tobytes() + u[:, ::2].tobytes() + v[:, ::2].tobytes()
    if form == "420": return y.tobytes() + u[::2, ::2].tobytes() + v[::2, ::2].tobytes()
    if form == "nv12": return y.tobytes() + np.stack([u[::2, ::2], v[::2, ::2]], 2).tobytes()
    if form == "nv16": return y.tobytes() + np.stack([u[:, ::2], v[:, ::2]], 2).tobytes()
    if form in ("uyvy", "yuyv"):
        color = np.empty_like(y)
        color[:, ::2], color[:, 1::2] = u[:, ::2], v[:, ::2]
        return np.stack([color, y] if form == "uyvy" else [y, color], 2).tobytes()
    return np.stack([v, y, u] + [np.full_like(y, 255)] * (form == "bgra"), 2).tobytes()


def in_words(planes, form: str) -> bytes:
    """Samples of 10 bits, three to a word of 32, as capture cards and film scanners write them: which come in turn, whether the high byte is first, from which bit on, and the two bits that are left.
    A row of v210 has a number of bytes that 128 divides."""
    turn, swap, low, spare = WORDS[form]
    y, u, v = (p.astype("<u4") for p in planes)
    h, w = y.shape
    if turn == "uyvy":
        x = np.zeros((h, (w + 47) // 48 * 48 * 2), "<u4")
        x[:, 1:2 * w:2], x[:, 0:2 * w:4], x[:, 2:2 * w:4] = y, u[:, ::2], v[:, ::2]
    else: x = np.stack([y, u, v] if turn == "bgr" else [v, u, y], 2).reshape(h, -1)
    word = (x[:, ::3] | x[:, 1::3] << 10 | x[:, 2::3] << 20) << low | spare << (0 if low else 30)
    return word.astype(">u4" if swap else "<u4").tobytes()


def path(packed: bytes) -> int:
    """The first path of a file that is one block: after the name of the format come its length and a checksum."""
    assert packed[:4] == b"FST5"
    at = 4
    while packed[at] & 128: at += 1
    return packed[at + 5]


def found(packed: bytes) -> tuple[int, int, int, int]:
    """How many planes a frame has, its width and height, and how many frames were found in a file that is one block: before the last number come the planes, the bits, the layout, how two bytes make
    a sample or four of them three, which values each plane has, how many samples have others, the size of the picture, that of a frame, what is left of rows, and of each plane three more."""
    assert path(packed) == VIDEO
    at = 4
    while packed[at] & 128: at += 1
    planes, at = number(packed, at + 6)
    _, at = number(packed, at)
    layout, at = number(packed, at)
    how = 0
    if layout >> 2 == 2: how, at = number(packed, at)
    maps = 0
    for _ in range(planes if how < 18 or how > 21 else 0):       # from 18 on, the lowest bits of 16 are packed by themselves; from 22 on, samples have no gaps between them
        used, at = number(packed, at)
        maps += used > 0
        if used < 2: continue
        _, at = number(packed, at)
        while used > 1:
            _, at = number(packed, at)
            more, at = number(packed, at)
            used -= more
    if maps and layout >> 2 == 2 and not 2 <= how < 18: _, at = number(packed, at)        # how many samples are odd ones
    w, at = number(packed, at)
    h, at = number(packed, at)
    for _ in range(2 + 3 * planes): _, at = number(packed, at)
    return planes, w, h, number(packed, at)[0]


def frames_of(packed: bytes) -> int: return found(packed)[3]


def cells_of(packed: bytes):
    """The film that colors were made from: how many pixels share a sample of its other two planes, across and down, the size of the picture, and the number of frames. None if the colors are packed as they are."""
    assert path(packed) == VIDEO
    at = 4
    while packed[at] & 128: at += 1
    planes, at = number(packed, at + 6)
    if planes != 5: return None
    fewer, at = number(packed, at)
    alpha, at = number(packed, at)
    w, at = number(packed, at)
    h, at = number(packed, at)
    for _ in range(4 + (4 if alpha else 3) + 5): _, at = number(packed, at)      # the length of a frame, what is left of a row, its length, that of a pixel; where the colors are; the sizes of the tables
    return 1 + (fewer >> 1), 1 + (fewer & 1), w, h, number(packed, at)[0]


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


@pytest.mark.parametrize("order", ["<u2", ">u2"])
@pytest.mark.parametrize("form", FORMS)
def test_samples_that_use_all_sixteen_bits(fast, tmp_path, form, order):
    """Scans of film, or gray from a camera at a microscope. No bit is always the same, so none tells where samples begin: what is noise does. The lowest bits are packed by themselves, and take
    what they take. What lies between the frames may have an odd length. Which byte of a sample comes first is clear in real films, but not always in this scene, where the high byte changes by 11
    from one sample to the next: a wrong guess costs 1%."""
    film = scene(14, 320, 176, 16)
    whole = [np.frombuffer(lay(f, form), "<u2").astype(order).tobytes() for f in film]
    less = there_and_back(fast, tmp_path, b"".join(lay([p >> 2 for p in f], form) for f in film))
    for between in (b"", b"00dc" + bytes(4), b"FRAME"):
        packed = there_and_back(fast, tmp_path, b"head" * bool(between) + b"".join(between + f for f in whole))
        assert frames_of(packed) == len(film)
        assert len(packed) < 1.02 * len(less) + sum(map(len, whole)) // 8 + 600


@pytest.mark.parametrize("form", ["420", "bgr", "gray"])
def test_all_sixteen_bits_in_a_large_file(tight, tmp_path, form):
    """The same if it has to be found before the file is cut into blocks. Those of other files are too short for a frame of 4K."""
    film = scene(14, 320, 176, 16)
    less = there_and_back(tight, tmp_path, b"".join(b"mark" + lay([p >> 2 for p in f], form) for f in film))
    whole = b"".join(b"mark" + lay(f, form) for f in film)
    assert len(there_and_back(tight, tmp_path, whole)) < 1.02 * len(less) + len(whole) // 8 + 600


def test_a_fourth_channel_that_never_changes(fast, tmp_path):
    """RGBA with 16 bits to a sample, where A is always the same. Its lowest bits take nothing, but in the trial they counted like all others: so the film seemed to be 5% larger, and the usual paths got it.
    There is more of it than 16 MiB, so only the trial decides."""
    film = scene(17, 480, 272, 16, 12)
    three, four = (there_and_back(fast, tmp_path, b"".join(b"mark" + lay(f, form) for f in film)) for form in ("bgr", "bgra"))
    assert len(four) < 1.01 * len(three)


def test_low_bits_that_are_no_noise(fast, tmp_path):
    """Sixteen bits that were made from eight: half of the picture has a low byte of 0 or 255, and the other half is new. It comes back, whatever takes it."""
    film = [[p.copy() for p in f] for f in scene(14, 320, 176, 16)]
    for f in film:
        for p in f: p[:, :160] = (p[:, :160] >> 8) * 256 + (p[:, :160] >> 15) * 255
    for form in ("420", "bgr", "gray"): there_and_back(fast, tmp_path, b"".join(lay(f, form) for f in film))


@pytest.mark.parametrize("bits,order", [(bits, order) for bits in (10, 12, 14) for order in range(7 if bits == 12 else 6)])
def test_samples_without_gaps(fast, tmp_path, bits, order):
    """As cameras write what their sensors see, and networks carry pixels: no bit is always the same, and no byte belongs to one sample. They take as much as if each had two bytes of its own."""
    for form, between in ("mosaic", b"00dc" + bytes(4)), (["gray", "uyvy", "bgr"][order % 3], [b"", b"FRAME"][order % 2]):
        film = (seen if form == "mosaic" else scene)(14, 320, 176, bits)
        whole = [np.frombuffer(lay(f, form), "<u2") for f in film]
        same = there_and_back(fast, tmp_path, b"".join(between + x.tobytes() for x in whole))
        packed = there_and_back(fast, tmp_path, b"".join(between + forge.without_gaps(x, bits, order) for x in whole))
        assert frames_of(packed) == len(film)
        assert len(packed) < 1.01 * len(same) + 600


@pytest.mark.parametrize("form,bits,order,w,h,frames", [("mosaic", 12, 0, 320, 176, 5), ("mosaic", 10, 5, 320, 176, 6), ("uyvy", 10, 3, 320, 176, 3), ("uyvy", 12, 1, 160, 96, 9), ("bgr", 14, 1, 160, 96, 6), ("gray", 12, 4, 160, 96, 9)])
def test_short_films_without_gaps(fast, tmp_path, form, bits, order, w, h, frames):
    """A few frames, or many small ones: less data than these were looked for in once (four times VF_SMALL_WHOLE)."""
    film = (seen if form == "mosaic" else scene)(frames, w, h, bits)
    whole = [np.frombuffer(lay(f, form), "<u2") for f in film]
    data = b"".join(b"mark" + forge.without_gaps(x, bits, order) for x in whole)
    assert 1 << 17 < len(data) < 1 << 19
    same, packed = there_and_back(fast, tmp_path, b"".join(b"mark" + x.tobytes() for x in whole)), there_and_back(fast, tmp_path, data)
    assert frames_of(packed) == frames
    assert len(packed) < 1.01 * len(same) + 600


@pytest.mark.parametrize("form,order", [("420", "<u2"), ("gray", ">u2"), ("bgr", "<u2")])
def test_short_films_that_use_all_sixteen_bits(fast, tmp_path, form, order):
    """The same for samples whose lowest bits are noise."""
    film = scene({"420": 4, "gray": 6, "bgr": 3}[form], 160 if form == "bgr" else 256, 144, 16)       # (a single plane tells less than three)
    data = b"".join(b"mark" + np.frombuffer(lay(f, form), "<u2").astype(order).tobytes() for f in film)
    assert 1 << 17 < len(data) < 1 << 19
    less, packed = there_and_back(fast, tmp_path, b"".join(b"mark" + lay([p >> 2 for p in f], form) for f in film)), there_and_back(fast, tmp_path, data)
    assert frames_of(packed) == len(film)
    assert len(packed) < 1.02 * len(less) + len(data) // 8 + 600


@pytest.mark.parametrize("form,bits,order", [("mosaic", 12, 0), ("mosaic", 10, 5), ("uyvy", 10, 3), ("bgr", 14, 1)])
def test_samples_without_gaps_in_a_large_file(tight, tmp_path, form, bits, order):
    """They have to be found before the file is cut into blocks. Those of other files are too short for a frame of 4K."""
    film = [np.frombuffer(lay(f, form), "<u2") for f in (seen if form == "mosaic" else scene)(14, 320, 176, bits)]
    same = there_and_back(tight, tmp_path, b"".join(b"mark" + x.tobytes() for x in film))
    assert len(there_and_back(tight, tmp_path, b"".join(b"mark" + forge.without_gaps(x, bits, order) for x in film))) < 1.02 * len(same) + 600


@pytest.mark.parametrize("bits", [8, 10, 12, 16])
def test_one_color_at_each_place(switched, tmp_path, monkeypatch, bits):
    """Neighbors in such a picture aren't alike, but those at the corners and two farther on are. It's one plane, and not two or four. Only then it's tried if one for each place of a cell takes less."""
    film = seen(14, 320, 176, bits)
    for between in (b"", b"00dc" + bytes(4)):
        data = b"".join(between + lay(f, "mosaic") for f in film)
        monkeypatch.setenv("FOUR", "0")
        one = there_and_back(switched, tmp_path, data)
        assert found(one) == (1, 320, 176, len(film))
        monkeypatch.delenv("FOUR")
        best = there_and_back(switched, tmp_path, data)
        assert found(best) in ((1, 320, 176, len(film)), (4, 160, 88, len(film))) and len(best) <= len(one)


def sound_of(n: int) -> bytes:
    t = np.arange(n)
    return (np.stack([np.sin(t * 0.0353) * 9000 + np.sin(t * 0.0668) * 3000, np.sin(t * 0.0354 + 1) * 8000], 1) + np.random.default_rng(1).normal(0, 20, (n, 2))).astype("<i2").tobytes()


@pytest.mark.parametrize("between", ["nothing", "a mark", "sound of any length"])
@pytest.mark.parametrize("form", list(WORDS))
def test_three_samples_in_a_word(fast, tmp_path, form, between):
    """They are found by the two bits of each word that are always the same. It takes no more than if each sample had two bytes of its own. Behind sound that isn't a number of words long,
    words begin at other places."""
    film, sound, at, data = scene(10, 320, 176, 10), sound_of(60_000), 0, [b"a header of 38 bytes, or some more\n"]
    for k, f in enumerate(film):
        much = 4 * (1500 + 7919 * k % 500) + k % 3 if between.startswith("sound") else 0
        data.append({"nothing": b"", "a mark": b"00dc" + struct.pack("<I", 12345)}.get(between, b"01wb" + sound[at:at + much] + b"00dc") + in_words(f, form))
        at += much
    packed = there_and_back(fast, tmp_path, b"".join(data))
    assert frames_of(packed) == len(film)
    if between == "nothing":
        alone = there_and_back(fast, tmp_path, b"".join(lay(f, "422" if form == "v210" else "444") for f in film))
        assert len(packed) < 1.03 * len(alone) + 200


@pytest.mark.parametrize("form", list(WORDS))
def test_words_that_seem_to_begin_elsewhere(fast, tmp_path, form):
    """The edge of the picture is some samples off, so frames seem to begin there. But the mark before each doesn't look like such words, so there is one place only where all of them do."""
    film = [in_words([np.roll(p, 24, 1) for p in f], form) for f in scene(12, 336, 176, 10)]
    assert frames_of(there_and_back(fast, tmp_path, b"".join(b"00dc\0\0\x10\0" + f for f in film))) == len(film)


@pytest.mark.parametrize("bits,zeros,order", [(10, 6, "<u2"), (10, 6, ">u2"), (10, 0, ">u2"), (12, 4, "<u2"), (12, 2, ">u2"), (8, 8, "<u2"), (8, 2, "<u2")])
@pytest.mark.parametrize("form", ["420", "nv12", "nv16", "yuyv", "bgr"])
def test_zeros_at_the_bottom_and_the_high_byte_first(fast, tmp_path, form, bits, zeros, order):
    """Hardware puts 10 bits into the upper part of 16. No bit that is always 0 costs anything, wherever it is."""
    film = scene(8, 320, 176, bits)
    plain = [lay([p.astype("<u2") for p in f], form) for f in film]
    data = [np.frombuffer(f, "<u2").__lshift__(zeros).astype(order).tobytes() for f in plain]
    packed = there_and_back(fast, tmp_path, b"head" + b"".join(b"mark" + f for f in data))
    assert path(packed) == VIDEO
    alone = there_and_back(fast, tmp_path, b"head" + b"".join(b"mark" + f for f in (plain if bits > 8 else [lay(f, form) for f in film])))
    assert len(packed) < 1.03 * len(alone) + 300


def test_values_that_never_occur(fast, tmp_path):
    """Levels that were stretched leave some out, and so do 8 bits that are kept as 10. Each plane by itself: colors are often made anew from those around them, and then have all."""
    film = scene(10, 320, 176, grain=3)
    plain = len(there_and_back(fast, tmp_path, b"".join(lay(f, "420") for f in film)))
    wider = [[np.clip(np.round((p.astype(int) - 16) * 255 / 219), 0, 255).astype(np.uint8) for p in f] for f in film]
    assert len(there_and_back(fast, tmp_path, b"".join(lay(f, "420") for f in wider))) < 1.01 * plain
    ten = [[f[0].astype("<u2") * 4] + [np.clip(p.astype("<u2") * 4 + np.roll(p, 1, 1) % 4, 0, 1023).astype("<u2") for p in f[1:]] for f in film]
    mixed, only = there_and_back(fast, tmp_path, b"".join(lay(f, "420") for f in ten)), there_and_back(fast, tmp_path, b"".join(f[0].tobytes() for f in film))
    assert path(mixed) == VIDEO
    colors = there_and_back(fast, tmp_path, b"".join(p[::2, ::2].tobytes() for f in ten for p in f[1:]))
    assert len(mixed) < 1.03 * (len(only) + len(colors))


@pytest.mark.parametrize("order", ["<u2", ">u2"])
@pytest.mark.parametrize("form", ["420", "nv12", "nv16", "yuyv"])
def test_colors_with_more_bits_than_the_first_plane(fast, tmp_path, form, order):
    """8 bits that were made 10 for hardware: the low bytes of the first plane are always 0, those of the colors aren't. So the colors alone tell which byte is the low one."""
    film = scene(8, 320, 176)
    ten = [lay([f[0].astype("<u2") * 4] + g[1:], form) for f, g in zip(film, scene(8, 320, 176, 10))]
    packed = there_and_back(fast, tmp_path, b"".join((np.frombuffer(f, "<u2") << 6).astype(order).tobytes() for f in ten))
    assert path(packed) == VIDEO and frames_of(packed) == len(film)
    assert len(packed) < 1.01 * len(there_and_back(fast, tmp_path, b"".join(ten))) + 100


def a_page(rows: int, g) -> np.ndarray:
    """Black letters on white, made of strokes that stand and lie."""
    page = np.full((rows, 480), 235, int)
    letters = []
    for _ in range(26):
        one = np.full((11, 7), 235, int)
        for x in g.choice([0, 3, 5], int(g.integers(1, 3)), replace=False): one[int(g.integers(0, 4)):, x] = 16; one[int(g.integers(0, 4)):, x + 1] = 120
        for y in g.choice([0, 5, 10], int(g.integers(1, 3)), replace=False): one[y, :int(g.integers(4, 8))] = 40
        letters.append(one)
    for line in range(20, rows - 20, 18):
        for x in range(30, int(g.integers(200, 450)), 9):
            if g.random() < 0.85: page[line:line + 11, x:x + 7] = letters[int(g.integers(26))]
    return page


def pages(form: str) -> bytes:
    """Nine frames of a page of text that stands still, but for one letter."""
    page = a_page(400, np.random.default_rng(4))
    page[0:14] = 90; page[386:] = 190
    film = []
    for k in range(9):
        now = page.copy(); now[200:211, 40 + 9 * k:47 + 9 * k] = 30
        ten = 1 if form not in WORDS else 4
        film.append([(now * ten).astype(np.uint8 if ten == 1 else "<u2")] + [np.full(now.shape, 128 * ten, np.uint8 if ten == 1 else "<u2")] * 2)
    return b"head" + b"".join((in_words if form in WORDS else lay)(f, form) for f in film)


@pytest.mark.parametrize("threads", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("form,least", [("uyvy", 3_135), ("bgr", 3_338), ("bgra", 3_431), ("v210", 4_300), ("r210", 4_134)])
def test_pages_that_stand_still(fast, switched, tmp_path, monkeypatch, form, least, threads):
    """A page of text has edges everywhere, but none around it. The frames are as far apart as the page comes again. The film takes the least, on any number of threads, but for uyvy
    and v210: there the usual paths make 2,788 and 3,975 bytes. (Else they make 3.9 to 4.8 KB.) As films, those two have to stay as small as they were."""
    data = pages(form)
    packed = there_and_back(fast, tmp_path, data, threads=threads)
    usual = {"uyvy": 2_788, "v210": 3_975}.get(form)
    assert len(packed) < 1.005 * (usual or least)
    if usual:
        monkeypatch.setenv("VIDEO_ALWAYS", "1")
        packed = there_and_back(switched, tmp_path, data, threads=threads)
        assert len(packed) < 1.005 * least
    assert frames_of(packed) == 9


def with_bars(planes, above: int, below: int, black=(16, 128, 128)):
    """Black rows above and below the picture, as in a wide film that fills a screen of 16 to 9."""
    more = planes[0].dtype.type(4 if planes[0].itemsize == 2 else 1)
    return [np.concatenate([np.full((above, p.shape[1]), b * more, p.dtype), p, np.full((below, p.shape[1]), b * more, p.dtype)]) for p, b in zip(planes, black)]


@pytest.mark.parametrize("mark", [b"", b"FRAME\n"])
@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("form", ["420", "422", "nv12", "444"])
def test_black_bars(fast, tmp_path, form, bits, mark):
    """Three of four rows are seen, so in 4:2:0 as many as all others of a frame together. The frames that are found have the black rows too, and not the visible ones as one plane of 4:2:2."""
    film = [lay(with_bars(f, 24, 24), form) for f in scene(8, 320, 144, bits)]
    packed = there_and_back(fast, tmp_path, (b"some header\n" if mark else b"") + b"".join(mark + f for f in film))
    assert found(packed)[1:] == (320, 192, 8)


@pytest.mark.parametrize("bits,w,h,above,below", [(8, 480, 272, 34, 34), (8, 480, 272, 60, 8), (8, 480, 272, 8, 60), (8, 640, 360, 45, 45), (10, 640, 360, 45, 45)])
def test_a_mark_between_black_bars(fast, tmp_path, bits, w, h, above, below):
    """Three planes of red, green and blue: the picture begins in each of them after black rows, and only the bytes between two frames say which one is the first."""
    film = []
    for k, (y, u, v) in enumerate(scene(8, w, h - above - below, bits)):
        top = (1 << bits) - 1
        planes = [np.clip(p, 0, top).astype(y.dtype) for p in (y.astype(int), y.astype(int) + u - top // 2, y.astype(int) + v - top // 2)]
        film.append(b"NK mark" + struct.pack("<IIQ", k, 7 * k, 1 << 40 | k) + lay(with_bars(planes, above, below, (0, 0, 0)), "444"))
    packed = there_and_back(fast, tmp_path, b"some header of a file\n" + b"".join(film))
    assert found(packed) == (3, w, h, 8)


def test_black_at_each_quarter(switched, tmp_path, monkeypatch):
    """Of a file with 12 frames, each quarter ends where a frame does. If black rows are there, a look at such places alone finds nothing, and the film gets cut into blocks that don't begin with a frame."""
    monkeypatch.setenv("FILE_BLOCK", "4000000")
    film = [lay(with_bars(f, 280, 280, (0, 0, 0)), "bgr") for f in scene(12, 960, 240)]
    packed = there_and_back(switched, tmp_path, b"".join(film))
    assert packed[:4] == b"FST5" and found(packed)[1:] == (960, 800, 12)


@pytest.mark.parametrize("ten", [1, 4])
@pytest.mark.parametrize("form", ["420", "nv12", "yuyv", "bgr"])
def test_pages_that_scroll(fast, tmp_path, form, ten):
    """What is seen comes again a bit earlier in each frame, but the bars above and below don't move. Whatever is made of that, it has to come back."""
    long, film = a_page(900, np.random.default_rng(5)), []
    for k in range(14):
        now = long[31 * k:31 * k + 400].copy(); now[:14] = 90; now[386:] = 190
        film.append(lay([(now * ten).astype(np.uint8 if ten == 1 else "<u2")] + [np.full(now.shape, 128 * ten, np.uint8 if ten == 1 else "<u2")] * 2, form))
    there_and_back(fast, tmp_path, b"".join(film)), there_and_back(fast, tmp_path, b"head" + b"mark".join(film))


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


def after(kind: str, k: int) -> int:
    """How many pieces of sound lie behind frame k. Programs write it in pieces of the same length, and as many as it takes, so there is none behind most frames of some films."""
    return {"every second frame": k % 2, "two of five": k % 5 in (1, 3), "every fifth frame": k % 5 == 4, "one or two": 1 + k % 2}[kind]


def with_sound(frames, kind: str, piece: int, sound: bytes, marks: bool = False) -> bytes:
    data, at = [b"RIFF or something else"], 0
    for k, f in enumerate(frames):
        data.append((b"00db" + struct.pack("<I", len(f)) if marks else b"") + f)
        for _ in range(int(after(kind, k))):
            data.append((b"01wb" + struct.pack("<I", piece) if marks else b"") + sound[at:at + piece])
            at += piece
    return b"".join(data)


def loud(n: int, size: int = 2, c: int = 2, level: float = 0.3) -> bytes:
    """n samples of sound that is as loud as music, in words of so many bytes."""
    t, g = np.arange(n), np.random.default_rng(6)
    x = np.stack([sum(np.sin(t * f * (1 + 0.001 * k) + k) for f in (0.031, 0.0523, 0.117, 0.29)) / 4 for k in range(c)], 1) * level + g.normal(0, 0.02 * level, (n, c))
    return np.round(x * (1 << 31)).astype("<i4").reshape(-1, 1).view(np.uint8)[:, 4 - size:].tobytes()


@pytest.mark.parametrize("marks", [False, True])
@pytest.mark.parametrize("kind", ["every second frame", "two of five", "every fifth frame", "one or two"])
@pytest.mark.parametrize("form", ["420", "nv12", "uyvy", "bgr"])
def test_sound_between_some_of_the_frames(fast, tmp_path, form, kind, marks):
    """So frames aren't evenly apart, and what comes again at the usual distance are several frames with all that lies between them."""
    frames, sound = [lay(f, form) for f in scene(20, 352, 288, grain=2)], loud(100_000)
    packed = there_and_back(fast, tmp_path, with_sound(frames, kind, 4096 * 2, sound, marks))
    planes, w, h, many = found(packed)
    assert (planes, w, h) == (3, 352, 288) and many >= 19
    pieces = sum(int(after(kind, k)) for k in range(20))
    apart = len(there_and_back(fast, tmp_path, b"".join(frames))) + len(there_and_back(fast, tmp_path, sound[:pieces * 8192]))
    assert len(packed) < 1.02 * apart + 1500


@pytest.mark.parametrize("bar", [0, 24])
@pytest.mark.parametrize("sound", ["silence", "quiet", "loud", "24 bits"])
@pytest.mark.parametrize("kind", ["every second frame", "two of five"])
def test_sound_between_some_frames_of_words(fast, tmp_path, kind, sound, bar):
    """Silence looks like words of three samples, too, and so do black rows. But all pieces between sound have as many bytes, or twice as many."""
    made = {"silence": bytes(400_000), "quiet": loud(100_000, level=0.0002), "loud": loud(100_000), "24 bits": loud(100_000, 3)}[sound]
    film = scene(15, 336, 200, 10)
    for f in film:
        for p, black in zip(f, (64, 512, 512)): p[:bar] = p[200 - bar:] = black
    packed = there_and_back(fast, tmp_path, with_sound([in_words(f, "v210") for f in film], kind, 6 * 1024, made, marks=True))
    assert frames_of(packed) >= 14 and found(packed)[2] >= 200 - 2 * bar


@pytest.mark.parametrize("size", [1, 8, 24, 25])
def test_marks_of_any_length_between_samples_of_two_bytes(fast, tmp_path, size):
    """With an odd one, every second frame begins at an odd place."""
    film = [lay(f, "422") for f in scene(12, 320, 176, 10)]
    assert frames_of(there_and_back(fast, tmp_path, b"".join(b"1234567890abcdefghijklmnop"[:size] + f for f in film))) == len(film)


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


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("bar", [0, 5, 40])
def test_planes_of_red_green_and_blue(fast, tmp_path, bar, bits):
    """Black rows above and below hide where one plane ends and the next begins, but all three have the same detail. A video without colors has one plane, even if black rows lie between its frames."""
    w, h, most = 320, 240, (1 << bits) - 1
    colors, gray = [], []
    for y, u, v in scene(8, w, h, bits):
        y, u, v = (p.astype(int) for p in (y, u, v))
        half = 1 << bits - 1
        planes = [np.clip(p, 0, most) for p in (y, y + (u - half) * 3 // 2, y + (v - half) * 3 // 2)]
        for p in planes: p[:bar] = p[h - bar:] = 0
        planes = [p.astype("<u2" if bits > 8 else np.uint8).tobytes() for p in planes]
        colors.append(b"".join(planes)); gray.append(planes[0])
    for mark in (b"", b"FRAME\n"):
        planes, wide, high, frames = found(there_and_back(fast, tmp_path, mark.join(colors)))
        assert (planes, wide, high) == (3, w, h) and frames >= 7            # (a mark between black rows may hide which plane is the first)
        assert found(there_and_back(fast, tmp_path, mark.join(gray))) == (1, w, h, 8)


@pytest.mark.parametrize("bits", [8, 10])
@pytest.mark.parametrize("bar", [6, 32, 60])
@pytest.mark.parametrize("form", ["420", "422", "nv12"])
def test_black_rows_above_and_below(fast, tmp_path, form, bar, bits):
    """As films have them. Between the last row of one plane and the first one of the next there is nothing to see then."""
    w, h, frames = 640, 352, []
    for y, u, v in scene(8, w, h, bits):
        for p, black in ((y, 16), (u, 128), (v, 128)): p[:bar] = p[h - bar:] = black << bits - 8
        frames.append(lay((y, u, v), form))
    assert found(there_and_back(fast, tmp_path, b"".join(frames))) == (3, w, h, 8)


def test_the_first_frame_twice(fast, tmp_path):
    """What a prediction looks at is chosen for many frames, by the second one. That tells nothing if it is the first one again, so it has to be chosen later."""
    frames = [lay(p, "420") for p in scene(12, 640, 352)]
    once, twice = (len(there_and_back(fast, tmp_path, b"".join(f))) for f in (frames, frames[:1] + frames))
    assert twice < once * 1.01


def test_other_inputs_after_a_cut(fast, plain, tmp_path):
    """A picture with much grain, and then one that was made from half as many columns, so that others of the samples nearby tell the most."""
    w, h = 640, 352
    sharp, wide = scene(6, w, h, grain=4), []
    for planes in scene(6, w // 2, h, grain=4, seed=2):
        wide.append([np.stack([p, (p.astype(int) + np.roll(p, -1, 1) + 1) // 2], 2).reshape(h, w).astype(np.uint8) for p in planes])
    parts = [b"".join(lay(p, "422") for p in f) for f in (sharp, wide)]
    alone, film = [len(there_and_back(fast, tmp_path, p)) for p in parts], there_and_back(fast, tmp_path, b"".join(parts))
    assert len(film) < sum(alone) * 1.01
    (tmp_path / "in.fast").write_bytes(film)
    for other in plain:
        done = run(other, "d", tmp_path / "in.fast", tmp_path / "out")
        assert done.returncode == 0 and (tmp_path / "out").read_bytes() == b"".join(parts)


def test_the_last_frame_ends_with_the_data(fast, tmp_path):
    """Nothing is behind it that is unlike its last row, and if all frames are taken for some samples off, it doesn't fit in."""
    for w, h in ((320, 176), (352, 288)):
        film = [lay(f, "420") for f in scene(24, w, h, grain=3)]
        side = [np.roll(np.frombuffer(f, np.uint8), 8).tobytes() for f in film]           # pictures that seem to begin some samples later, as their edge is there
        for frames, least in (film, 24), (side, 24), (film[:8] + side[8:], 23):            # if the edge moves in the middle, and nothing lies between frames, the last one may be left over
            assert frames_of(there_and_back(fast, tmp_path, b"FRAME\n".join(frames))) == 24
            assert least <= frames_of(there_and_back(fast, tmp_path, b"".join(frames))) <= 24


@pytest.mark.parametrize("form,bits,w,h,frames", [("420", 8, 848, 480, 3), ("420", 8, 352, 288, 5), ("420", 10, 320, 176, 5), ("422", 8, 320, 176, 5), ("444", 10, 256, 144, 5), ("gray", 8, 640, 352, 5), ("420", 12, 321, 177, 5), ("bgr", 8, 600, 352, 4), ("422", 16, 320, 176, 6),
                                                    ("mosaic", 8, 320, 176, 6), ("a gain for each", 12, 320, 176, 8), ("tight 10 0", 10, 320, 176, 10), ("tight 12 5", 12, 320, 176, 8), ("tight 14 3", 14, 320, 176, 7), ("sum", 8, 320, 176, 7), ("sum 422", 8, 333, 176, 7)])
def test_other_processors(fast, plain, tmp_path, form, bits, w, h, frames):
    """Each restores what the others have packed. Large frames, smaller ones, and those that hardly change are coded in different ways."""
    moving = [f.tobytes() for f in filmed(frames, w, h, bits, (2, 4), 1.3, gain=((1.9, 1.0), (1.0, 1.5)))] if form == "a gain for each" else [colored(f, form, "bgra") if form[:3] == "sum" else lay(f, form) for f in scene(frames, w, h, bits)]
    data = b"".join(moving + [moving[-1][:9000] + moving[-2][9000:12000] + moving[-1][12000:]] + moving[-1:])
    engines = (fast, *plain)
    for one in engines:
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines:
            assert run(other, "d", tmp_path / "packed", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


@pytest.mark.parametrize("w,h", [(320, 176), (333, 131), (176, 209)])
@pytest.mark.parametrize("bits", [8, 10, 12, 16])
@pytest.mark.parametrize("form", FORMS)
def test_quick_ways_make_what_the_plain_code_makes(fast, checked, tmp_path, form, bits, w, h):
    """Units of a frame by vectors, and lines whose planes take turns. Sizes that leave a part of a unit, of a vector or of a group of samples have their own ends. The data ends with the last line."""
    if form in ("uyvy", "yuyv"): w &= ~1
    data = b"".join(lay(f, form) for f in scene(6, w, h, bits))
    packed = there_and_back(fast, tmp_path, data)
    (tmp_path / "packed").write_bytes(packed)
    done = run(checked, "d", tmp_path / "packed", tmp_path / "out")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out").read_bytes() == data
    assert there_and_back(checked, tmp_path, data) == packed


LARGER = [("420", 8, 352, 288, 8, 4, 1, 0.386), ("420", 8, 848, 480, 4, 3, 3, 0.316), ("422", 8, 320, 176, 8, 3, 1, 0.3354), ("444", 10, 256, 144, 6, 1, 3, 0.2525), ("gray", 12, 640, 352, 6, 4, 4, 0.4152),
          ("nv12", 8, 480, 270, 6, 2, 2, 0.2578), ("420", 10, 960, 544, 4, 8, 1, 0.3273), ("bgr", 8, 640, 352, 4, 4, 1, 0.2956), ("422", 10, 848, 480, 3, 1, 4, 0.2945), ("uyvy", 8, 640, 360, 4, 6, 2, 0.2396), ("mosaic", 12, 640, 352, 6, 4, 1, 0.4732)]


@pytest.mark.parametrize("form,bits,w,h,frames,nx,ny,most", LARGER)
def test_a_film_that_was_made_larger(fast, tmp_path, form, bits, w, h, frames, nx, ny, most):
    """What its samples have in common with their neighbors depends on where they are, and so do their weights. most: how much of the data is left, half way between that and what it takes without."""
    data = b"".join(lay(f, form) for f in stretched(scene(frames, w, h, bits, 1.5), w, h, nx, ny))
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO and len(packed) < most * len(data)


@pytest.mark.parametrize("before,most", [("a scene", 0.3586), ("a title", 0.2258)])
def test_a_film_that_was_made_larger_after(fast, tmp_path, before, most):
    """Its places are looked for where it begins, and not only at the start of the data."""
    w, h = 640, 352
    film = [lay(f, "422") for f in stretched(scene(8, w, h, 8, 1.5), w, h, 4, 1)]
    first = [lay(f, "422") for f in scene(6, w, h, 8, 1.5, seed=3)] if before == "a scene" else [lay(scene(1, w, h, 8, 0.3, seed=5)[0], "422")] * 6
    both, *alone = (len(there_and_back(fast, tmp_path, b"".join(f))) for f in (first + film, first, film))
    assert both < 1.01 * sum(alone) and both < most * sum(map(len, first + film)), (both, alone)


@pytest.mark.parametrize("form,w,h,most", [("422", 640, 352, 0.3356), ("uyvy", 640, 352, 0.3356), ("444", 320, 176, 0.3496)])
def test_rows_of_colors_that_come_twice(fast, tmp_path, form, w, h, most):
    """So films with half as many of them become others with all."""
    film = [[p if k == 0 else np.repeat(p, 2, 0)[:h] for k, p in enumerate(f)] for f in scene(5 if w > 400 else 8, w, h, grain=1 if w > 400 else 2)]
    data = b"".join(lay(f, form) for f in film)
    assert len(there_and_back(fast, tmp_path, data)) < most * len(data)


CAMERA = [("bgr", 12, 640, 352, 4, 0.328), ("bgr", 8, 640, 352, 5, 0.233), ("444", 10, 640, 352, 4, 0.237), ("gbrp", 10, 322, 178, 8, 0.214), ("422", 10, 640, 352, 5, 0.202),
          ("422", 12, 334, 202, 8, 0.321), ("uyvy", 10, 640, 352, 5, 0.202), ("nv16", 8, 640, 352, 6, 0.208), ("v210", 10, 672, 352, 5, 0.298)]


@pytest.mark.parametrize("form,bits,w,h,frames,most", CAMERA)
def test_colors_that_a_camera_made_up(fast, tmp_path, form, bits, w, h, frames, most):
    """What a color has in common with the others around it depends on the place, and reaches as far as the camera looked. most: how much of the data is left, half way between that and what it takes without."""
    data = b"".join(in_words(f, form) if form in WORDS else lay(f, form) for f in by_a_camera(scene(frames, w, h, bits), form))
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO and len(packed) < most * len(data)


@pytest.mark.parametrize("form,bits,w,h,frames,most", [("bgr", 12, 640, 352, 4, 0.2987), ("bgr", 8, 640, 352, 5, 0.2131), ("gbrp", 10, 322, 178, 8, 0.1999), ("422", 12, 334, 202, 8, 0.2953), ("422", 10, 640, 352, 5, 0.1868)])
def test_units_are_sorted_by_what_their_places_change(fast, tmp_path, form, bits, w, h, frames, most):
    """A unit takes the set of weights that is best for it with the changes that come by place, and not without them. most: half way between what the data takes so and what it takes otherwise."""
    data = b"".join(lay(f, form) for f in by_a_camera(scene(frames, w, h, bits), form))
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO and len(packed) < most * len(data)


@pytest.mark.parametrize("form,bits,w,h", [("bgr", 8, 640, 352), ("bgr", 12, 322, 178), ("444", 10, 258, 162), ("422", 10, 322, 178), ("422", 8, 848, 480), ("uyvy", 12, 334, 180), ("nv16", 8, 336, 200), ("v210", 10, 336, 176)])
def test_such_colors_on_other_processors(fast, plain, checked, tmp_path, form, bits, w, h):
    """The samples around in the planes before, in frames of all sizes, and in some with few samples. Of a line with half as many samples the vectors hold two."""
    film = with_a_patch(by_a_camera(scene(6, w, h, bits), form))
    data = b"".join(in_words(f, form) if form in WORDS else lay(f, form) for f in film)
    engines = (fast, *plain, checked)
    for k, one in enumerate(engines[:3]):
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines[:k] + engines[k + 1:]:
            done = run(other, "d", tmp_path / "packed", tmp_path / "out")
            assert done.returncode == 0 and (tmp_path / "out").read_bytes() == data, (k, done.stderr)


@pytest.mark.parametrize("form,bits,w,h", [("420", 8, 353, 209), ("420", 10, 352, 240), ("422", 10, 320, 240), ("v210", 10, 336, 180), ("444", 8, 257, 161), ("bgr", 8, 320, 240)])
def test_archives_do_not_depend_on_what_memory_held(fast, tmp_path, form, bits, w, h):
    """glibc fills memory that it hands out with what MALLOC_PERTURB_ says, and a longer environment moves the stack. A choice that goes by a number which nobody wrote differs from run to run then."""
    film = with_a_patch(by_a_camera(scene(6, w, h, bits), form) if form != "420" else stretched(scene(6, w, h, bits), w, h, 2, 2))
    (tmp_path / "film").write_bytes(b"".join(in_words(f, form) if form in WORDS else lay(f, form) for f in film))
    made = set()
    for k in range(5):
        env = dict(os.environ, MALLOC_PERTURB_=str(51 * k), PADDING="x" * (977 * k), OMP_NUM_THREADS="2")
        subprocess.run([str(fast), "c", str(tmp_path / "film"), str(tmp_path / "packed")], check=True, capture_output=True, env=env)
        made.add((tmp_path / "packed").read_bytes())
    assert len(made) == 1 and path(made.pop()) == VIDEO


@pytest.mark.parametrize("nx,ny", [(4, 1), (2, 2), (1, 4), (3, 2), (8, 2)])
@pytest.mark.parametrize("form,bits,w,h", [("420", 8, 848, 480), ("420", 8, 353, 209), ("422", 10, 320, 176), ("uyvy", 8, 332, 180), ("444", 12, 257, 161), ("gray", 8, 640, 352), ("bgr", 8, 320, 176)])
def test_larger_films_on_other_processors(fast, plain, checked, tmp_path, form, bits, w, h, nx, ny):
    """Weights by place, in frames of all sizes, and in some with few samples."""
    film = with_a_patch(stretched(scene(6, w, h, bits, 1.5), w, h, nx, ny))
    data = b"".join(lay(f, form) for f in film)
    engines = (fast, *plain, checked)
    for k, one in enumerate(engines[:3]):
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines[:k] + engines[k + 1:]:
            done = run(other, "d", tmp_path / "packed", tmp_path / "out")
            assert done.returncode == 0 and (tmp_path / "out").read_bytes() == data, (k, done.stderr)


@pytest.mark.parametrize("w,h", [(336, 176), (340, 131)])
@pytest.mark.parametrize("form", [*WORDS, "tight 10 0", "tight 10 1", "tight 10 2", "tight 10 3", "tight 10 4", "tight 10 5", "tight 12 0", "tight 12 1", "tight 12 4", "tight 12 5", "tight 14 0", "tight 14 3"])
def test_quick_ways_to_pack_samples(fast, checked, plain, tmp_path, form, w, h):
    """Samples without bytes of their own are put together again by vectors as well. What the plain code packed is restored by them, and the other way round."""
    bits = 10 if form in WORDS else int(form.split()[1])
    if form == "v210": w = 336
    if form[-1] in "34": w &= ~15                       # those have words of 4 bytes, which a line has to fill
    data = b"".join(in_words(f, form) if form in WORDS else lay(f, form) for f in scene(8, w, h & ~1 if form[:5] == "tight" else h, bits))
    for one in (fast, plain[1]):
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in (checked, *plain, fast):
            assert run(other, "d", tmp_path / "packed", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


def test_clips_of_other_sizes_in_one_file(fast, tmp_path):
    """What a first video leaves is searched for another."""
    clips = [b"".join(b"FRAME\n" + lay(f, "420") for f in scene(n, w, h, grain=3, seed=s)) for n, w, h, s in ((12, 640, 352, 1), (6, 1280, 720, 2))]
    apart = sum(len(there_and_back(fast, tmp_path, c)) for c in clips)
    assert len(there_and_back(fast, tmp_path, clips[0] + b"next" * 128 + clips[1])) < 1.02 * apart + 500


def test_the_packed_file_is_the_same_with_any_number_of_threads(fast, tight, tmp_path):
    """From two on, as for other data."""
    data = b"".join(lay(f, "420") + b"mark" * (k % 3) for k, f in enumerate(scene(40, 320, 176)))
    sensor_ = marked(filmed(12, 320, 176, 12, (2, 4), 1.3, gain=((1.9, 1.0), (1.0, 1.5))))
    fewer = with_dots([colored(f, "parts", "bgr") for f in scene(30, 320, 176)])
    larger = b"".join(lay(f, "422") for f in stretched(scene(20, 320, 176), 320, 176, 4, 2))
    camera = b"".join(lay(f, "422") for f in by_a_camera(scene(20, 320, 176, 10), "422"))
    for binary, data in ((fast, data), (tight, data), (fast, sensor_), (tight, sensor_), (fast, fewer), (tight, fewer), (fast, larger), (tight, larger), (fast, camera), (tight, camera)):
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


def pointer(sizes, times: int, steps: int, arms: int) -> bytes:
    """An animated mouse pointer: at each moment a picture of a wheel in each size, and after so many steps its arms stand where they stood."""
    out = [b"Xcur" + bytes(60)]
    for k in range(times):
        for size in sizes:
            y, x = (np.mgrid[:size, :size] + 0.5) / size * 2 - 1
            far, way = np.hypot(x, y), np.arctan2(y, x) * arms + 2 * np.pi * (k % steps) / steps
            opaque = np.round(255 * ((0.85 - far) * size / 2).clip(0, 1) * ((far - 0.35) * size / 2).clip(0, 1) * (0.675 + 0.325 * np.cos(way)))
            colors = [np.round(opaque * much * (0.6 + 0.4 * (0.5 + 0.5 * np.cos(way)) * far)) for much in (0.95, 0.55, 0.2)]
            out.append(np.array([36, 0xFFFD0002, size, 1, size, size, size // 2, size // 2, 16], "<u4").tobytes() + np.stack(colors + [opaque], 2).astype(np.uint8).tobytes())
    return b"".join(out)


def test_small_pictures_that_come_again(fast, switched, tight, long, tmp_path, monkeypatch):
    """The rows of such a set are all equally long, so it's found as a film, and a part of it is far smaller as one. But the usual paths see all that comes again, and made 29 KB of it against 47 KB.
    The same between the frames of a film, and in a stream that is opened."""
    data = pointer((24, 32, 48, 64), 60, 12, 8)
    least = len(there_and_back(fast, tmp_path, data))
    with monkeypatch.context() as m:
        m.setenv("VIDEO_NEVER", "1")
        assert least <= len(there_and_back(switched, tmp_path, data)) < 30_000
    assert len(there_and_back(fast, tmp_path, zlib.compress(data, 6))) < least + 1000
    film = b"".join(lay(f, "420") for f in scene(8, 320, 176))
    assert len(there_and_back(fast, tmp_path, film + data + film)) < 2 * len(there_and_back(fast, tmp_path, film)) + least + 1000
    for other in (tight, long): there_and_back(other, tmp_path, film + data + film)


def from_few(frames: int, w: int, h: int, scenes: int) -> bytes:
    """A film in red, green and blue, made from 4:2:0 by whole numbers, as programs do it. It's smooth, with a little noise in the colors, and shows something else after some frames."""
    g, out = np.random.default_rng(9), [b"head, of 12 "]
    for k in range(scenes):
        for planes in scene(frames // scenes, w, h, seed=1 + k * frames // scenes):
            y, u, v = (p.astype(float) for p in planes)
            for _ in range(4): y, u, v = ((p + np.roll(p, 1, 0) + np.roll(p, 1, 1) + np.roll(np.roll(p, 1, 0), 1, 1)) / 4 for p in (y, u, v))
            u, v = (np.repeat(np.repeat(np.round(p + g.normal(0, 1, p.shape))[::2, ::2], 2, 0), 2, 1)[:h, :w].astype(int) - 128 for p in (u, v))
            y = 298 * (np.round(y).astype(int) - 16) + 128
            out.append(np.stack([np.clip(c >> 8, 0, 255) for c in (y + 409 * v, y - 100 * u - 208 * v, y + 516 * u)], 2).astype(np.uint8).tobytes())
    return b"".join(out)


def moved(form: str, frames: int, w: int, h: int, down: int, across: int, sprinkled: float = 0) -> bytes:
    """A photo that moves as a whole, by so many rows and columns in each frame. sprinkled: the share of samples that are one more, here and there."""
    g, ten = np.random.default_rng(5), 10 if form in WORDS else 8
    large, out = scene(1, w + across * frames, h + down * frames, ten)[0], [b"head"]
    for t in range(frames):
        planes = [p[down * t:down * t + h, across * t:across * t + w].copy() for p in large]
        for p in planes: p[g.random(p.shape) < sprinkled] += 1
        out.append((in_words if form in WORDS else lay)(planes, form))
    return b"".join(out)


def sky(w: int, h: int, bits: int, order: int) -> bytes:
    """One frame and a quarter of the next one: a slope with some grain, and a fourth value that never changes, without gaps. Its rows look like small frames, too narrow for any estimate."""
    g, top = np.random.default_rng(1), (1 << bits) - 1
    y, x = np.mgrid[:h, :w].astype(float)
    planes = [0.7 * top + 2 * y - 0.6 * x + g.normal(0, 24, (h, w)), 0.55 * top - 0.8 * y + g.normal(0, 12, (h, w)), 0.45 * top + 0.4 * x + g.normal(0, 12, (h, w))]
    one = forge.without_gaps(np.stack([np.full((h, w), top)] + [np.clip(p, 0, top) for p in planes], 2).astype("<u2").reshape(-1), bits, order)
    return one + one[:len(one) // 4]


KINDS = {"a page in v210": lambda: pages("v210"), "a page in r210": lambda: pages("r210"), "a page in bgr": lambda: pages("bgr"),
         "a pointer that comes again": lambda: pointer((24, 32, 48, 64), 60, 12, 8), "a pointer of six sizes": lambda: pointer((24, 30, 36, 48, 72, 96), 60, 10, 12),
         "a pointer of two sizes": lambda: pointer((48, 96), 60, 10, 8), "a pointer of one size": lambda: pointer((48,), 60, 60, 5),
         "a photo that pans": lambda: moved("bgr", 12, 336, 192, 0, 2), "a photo that moves both ways": lambda: moved("uyvy", 12, 336, 192, 3, 5), "colors that were made from fewer samples": lambda: from_few(8, 320, 176, 2),
         "a sky without gaps": lambda: sky(352, 200, 12, 0), "a film in bgr": lambda: b"".join(lay(f, "bgr") + b"mark" for f in scene(8, 320, 176))}


@pytest.mark.parametrize("threads", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_better_of_both_ways(switched, tmp_path, monkeypatch, kind, threads):
    """As a film, or by the usual paths? For three of these it depends on the number of threads. No estimate may decide against the better one, however sure it seems: once a film of 4 KB took 26 KB on two threads,
    a pointer of 38 KB 75 KB on three, and a photo that pans 221 KB instead of 103 KB on four."""
    data, sizes = KINDS[kind](), {}
    for how in ("VIDEO_ALWAYS", "VIDEO_NEVER", "VIDEO_AS_IT_IS"):
        with monkeypatch.context() as m:
            m.setenv(how, "1")
            sizes[how] = len(there_and_back(switched, tmp_path, data, threads=threads))
    assert sizes["VIDEO_AS_IT_IS"] <= 1.001 * min(sizes["VIDEO_ALWAYS"], sizes["VIDEO_NEVER"]), sizes


@pytest.mark.parametrize("threads", [1, 3, 8])
def test_a_film_that_ends_when_it_gets_longer(doubting, fast, tmp_path, threads):
    """The usual paths go first, and the film only as far as it takes less. It must be all of it or nothing, whatever the threads are doing at that moment."""
    films = [b"".join(lay(f, form) + between for f in scene(frames, 320, 176, bits)) for form, bits, frames, between in
             (("420", 8, 12, b""), ("bgr", 8, 5, b"mark"), ("444", 10, 4, b""), ("nv16", 8, 30, b"00dc"), ("gray", 8, 9, b""))]
    for data in films:
        assert len(there_and_back(doubting, tmp_path, data, threads=threads)) <= len(there_and_back(fast, tmp_path, data, threads=threads))
    for data in (pointer((24, 32, 48, 64), 60, 12, 8), pages("r210"), from_few(8, 320, 176, 2), np.random.default_rng(1).integers(0, 7, 400_000, np.uint8).tobytes()):
        there_and_back(doubting, tmp_path, data, threads=threads)


@pytest.mark.parametrize("zeros", [200_000, 2_400_000])
@pytest.mark.parametrize("row", [56, 168, 1000])
def test_a_table_after_many_zeros(fast, tmp_path, row, zeros):
    """Every row that the search for frames looks at is black, so none is unlike the others. (It once divided by the distance between those that are.)"""
    table = np.cumsum(np.random.default_rng(row).integers(-2, 3, (600_000 // row, row)), 0).astype(np.uint8)
    there_and_back(fast, tmp_path, bytes(zeros) + table.tobytes())
    there_and_back(fast, tmp_path, table.tobytes() + bytes(zeros) + table.tobytes())


@pytest.mark.parametrize("frames", [2, 3, 4])
def test_few_frames_as_large_as_a_block(tight, tmp_path, frames):
    """Three frames of 4K with 10 bits were cut into blocks of one frame each, since less was left than what is looked at to find frames at the end."""
    data = b"".join(b"FRAME\n" + lay(f, "420") for f in scene(frames, 400, 304))
    assert path(there_and_back(tight, tmp_path, data)) == VIDEO


def sensor(w: int, h: int, bits: int, green: int = 0, seed: int = 3, grain: float = 0.6) -> np.ndarray:
    """One picture as a camera's sensor saw it. Green is at the first place of a cell and the last one, or at the other two. Under daylight, it's twice as bright there as at the places of red and blue."""
    y, u, v = (p.astype(float) for p in scene(1, w, h, 14, grain, seed)[0])
    half = 1 << 13
    m = y.copy()
    m[green::2, ::2], m[1 - green::2, 1::2] = 0.45 * y[green::2, ::2] + 0.5 * (u[green::2, ::2] - half), 0.35 * y[1 - green::2, 1::2] + 0.5 * (v[1 - green::2, 1::2] - half)
    m = np.clip(np.round(m * 2.0 ** (bits - 14)), 0, (1 << bits) - 1).astype("<u2")
    return m if bits > 8 else m.astype(np.uint8)


def beside(g, n: int) -> bytes:
    """What else such a file holds: a head, tables, and a small copy that is packed already."""
    return b"II*\0" + bytes(200) + np.arange(300, dtype="<u4").tobytes() + g.bytes(n)


SENSORS = {"8 bits": 8, "10 bits": 10, "12 bits": 12, "14 bits": 14, "16 bits": 16, "high byte first": 14, "at the top": 12, "12 bits, no gaps": 12, "10 bits, no gaps": 10, "14 bits, no gaps": 14}


def written(x: np.ndarray, form: str) -> bytes:
    """Its samples as files hold them."""
    if "no gaps" in form: return forge.without_gaps(x, SENSORS[form], {12: 0, 10: 5, 14: 1}[SENSORS[form]])
    if form == "high byte first": return x.astype(">u2").tobytes()
    return (x << 4 if form == "at the top" else x).tobytes()


@pytest.mark.parametrize("green", [0, 1])
@pytest.mark.parametrize("form", list(SENSORS))
def test_one_picture_of_a_sensor(switched, tmp_path, monkeypatch, form, green):
    """Raw photos. There is no second frame, and neighbors have other colors, so that only samples two farther on and two rows farther down are alike. Each place of a cell becomes a plane of its own."""
    g = np.random.default_rng(7)
    w, h = 1184, 1000 if "no gaps" in form else 802
    data = beside(g, 5000) + written(sensor(w, h, SENSORS[form], green), form) + beside(g, 9001)
    packed = there_and_back(switched, tmp_path, data)
    planes, across, down, frames = found(packed)
    assert (planes, across, frames) == (4, w // 2, 1) and h // 2 - 2 <= down <= h // 2
    monkeypatch.setenv("VIDEO_NEVER", "1")
    assert len(packed) < 0.99 * len(there_and_back(switched, tmp_path, data))


def test_a_picture_with_some_odd_samples(fast, tmp_path):
    """Cameras put the mean of four neighbors where a place of the sensor is dead. Then a few samples have two bits more than all others. They are told apart, so that it takes as little as without them."""
    x = sensor(1184, 802, 12) << 2
    odd = x.copy()
    g = np.random.default_rng(1)
    y, z = g.integers(2, 800, 60), g.integers(2, 1182, 60)
    odd[y, z] = (x[y - 2, z].astype(int) + x[y + 2, z] + x[y, z - 2] + x[y, z + 2]) // 4 | 1
    clean = there_and_back(fast, tmp_path, beside(g, 5000) + x.tobytes())
    assert found(clean) == (4, 592, 401, 1)
    assert len(there_and_back(fast, tmp_path, beside(g, 5000) + odd.tobytes())) < len(clean) + 60 * 8


def test_a_noisy_film_is_not_one_picture(fast, tmp_path):
    """Where noise takes most of the room, it hardly helps to have seen the frame before, as if all of them were parts of one picture. But a picture would go on where the next part begins."""
    g = np.random.default_rng(5)
    film = [np.clip(np.round(mosaic(f) + g.normal(0, 80, (352, 640))), 0, 4095).astype("<u2") for f in scene(28, 640, 352, 12, 0.5)[::2]]
    assert frames_of(there_and_back(fast, tmp_path, b"".join(b"mark" + f.tobytes() for f in film))) == len(film)


def filmed(frames: int, w: int, h: int, bits: int, step: tuple, fall: float = 1.0, grain: float = 0.5, light: float = 1.0, gain=((1, 1), (1, 1)), seed: int = 1) -> list:
    """What a sensor sees while the camera moves by `step` rows and samples from frame to frame. fall: how much less contrast small things have than large ones, from 1 on as in nature. light: how much of the
    range of values is in use. gain: what each color was multiplied by afterwards, so that some values never occur in it."""
    g = np.random.default_rng(seed)
    far = 64
    down, across = np.fft.fftfreq(h + 2 * far)[:, None], np.fft.rfftfreq(w + 2 * far)[None]
    much = 1 / np.maximum(np.hypot(down, across), 0.004) ** fall
    whole = [np.fft.irfft2(np.fft.rfft2(g.normal(0, 1, (h + 2 * far, w + 2 * far))) * much, (h + 2 * far, w + 2 * far)) for _ in range(3)]
    whole = [128 + p / p.std() * spread for p, spread in zip(whole, (30, 9, 9))]
    out = []
    for t in range(frames):
        a, b = step[0] * t % far, step[1] * t % far
        y, u, v = (p[a:a + h, b:b + w] + g.normal(0, grain * m, (h, w)) for p, m in zip(whole, (1, 0.4, 0.4)))
        m = y.copy()
        m[::2, ::2], m[1::2, 1::2] = y[::2, ::2] / 4 + u[::2, ::2] / 2, y[1::2, 1::2] / 3 + v[1::2, 1::2] / 3
        m = np.round(np.clip(m * light, 0, 255) * 2.0 ** (bits - 8) / np.max(gain))
        out.append(np.clip(np.round(m * np.tile(gain, (h // 2, w // 2))), 0, (1 << bits) - 1).astype("<u2" if bits > 8 else np.uint8))
    return out


def marked(film) -> bytes:
    """With 32 bytes before each frame, which aren't alike."""
    g = np.random.default_rng(7)
    return b"".join(g.bytes(32) + f.tobytes() for f in film)


@pytest.mark.parametrize("w,h,frames,bits,step,most", [(480, 270, 10, 10, (0, 6), 0.218), (480, 270, 10, 12, (0, 6), 0.337), (640, 360, 6, 10, (2, 4), 0.237), (640, 360, 6, 12, (2, 4), 0.36)])
def test_a_sensor_that_sees_fine_detail(fast, tmp_path, w, h, frames, bits, step, most):
    """Samples side by side differ as much as two colors do then, and nothing comes back at the same place: rows of 483 instead of 480 seemed to fit better, and frames were cut in the middle."""
    data = marked(filmed(frames, w, h, bits, step))
    packed = there_and_back(fast, tmp_path, data)
    planes, W, H, many = found(packed)
    assert planes * W * H == w * h and W in (w, w // 2) and many == frames, (planes, W, H, many)
    assert len(packed) < most * len(data)


@pytest.mark.parametrize("bits,light,lamp", [(10, 1 / 32, 0), (10, 1 / 32, 1), (12, 1 / 32, 1), (12, 1 / 64, 0), (14, 1 / 64, 1)])
def test_a_dark_film_of_a_sensor(fast, tmp_path, bits, light, lamp):
    """Sensors count light, so in the dark all numbers are small. If each other byte is 0, that's a sample of two bytes all the same, and one bright lamp changes neither where frames are nor what small steps are worth."""
    film = filmed(10, 480, 270, bits, (2, 4), 1.1, 4, light)
    dark = marked(film)
    if lamp:
        for k, x in enumerate(film): x[40 + k:52 + k, 100:112] = (1 << bits) - 1
    packed = there_and_back(fast, tmp_path, marked(film))
    planes, W, H, many = found(packed)
    assert planes * W * H == 480 * 270 and W in (240, 480) and many == 10, (planes, W, H, many)
    assert not lamp or len(packed) < 1.07 * len(there_and_back(fast, tmp_path, dark))


@pytest.mark.parametrize("w,h,frames", [(480, 270, 10), (640, 360, 6)])
def test_a_gain_for_each_color(fast, tmp_path, w, h, frames):
    """Cameras multiply colors by numbers of their own, and then some values never occur in one that occur in others. Each color has its list of those that do, if each is a plane."""
    one, own = (there_and_back(fast, tmp_path, marked(filmed(frames, w, h, 12, (2, 4), 1.3, gain=gain))) for gain in (((1.9, 1.9), (1.9, 1.9)), ((1.9, 1.0), (1.0, 1.5))))
    assert found(own)[:3] == (4, w // 2, h // 2)
    assert len(own) < 1.04 * len(one)


@pytest.mark.parametrize("fall,step,grain,apart", [(1.3, (1, 3), 0.25, 0.05), (1.3, (1, 1), 1, 0.05), (1.7, (2, 4), 0.25, 0.05), (2.2, (1, 1), 1, 0.03), (2.2, (1, 1), 0.5, 0.05)])
def test_one_plane_or_four_for_a_sensor(switched, tmp_path, monkeypatch, fall, step, grain, apart):
    """Tried on a part of the film. Four planes are better for most films by some hundredths, but not for all. apart: by how much the two ways differ at least, without which this says nothing."""
    data, size = marked(filmed(8, 480, 270, 12, step, fall, grain)), {}
    for four in ("0", "1", None):
        if four: monkeypatch.setenv("FOUR", four)
        else: monkeypatch.delenv("FOUR")
        size[four] = len(there_and_back(switched, tmp_path, data))
    assert abs(size["0"] - size["1"]) > apart * size["0"] and size[None] == min(size.values()), size


@pytest.mark.parametrize("form,bits", [("uyvy", 10), ("uyvy", 12), ("bgr", 10), ("mosaic", 10), ("mosaic", 12)])
def test_words_between_frames_that_could_be_samples(fast, tmp_path, form, bits):
    """One of four words of anything has no more bits than samples do. Right before a frame or after it, that seemed to be a part of it, so that all else was one sample off: colors were taken for others then."""
    w, h = (480, 272) if form == "mosaic" else (320, 176)
    frames = [lay(f, form) for f in (seen(10, w, h, bits) if form == "mosaic" else scene(8, w, h, bits))]
    g = np.random.default_rng(1)
    never, may = (there_and_back(fast, tmp_path, b"".join(mark() + f for f in frames)) for mark in (lambda: b"\xff" * 24, lambda: g.bytes(24)))
    assert found(may) == found(never)
    assert len(may) < len(never) + 24 * len(frames) + 200


def colored(planes, how: str, form: str) -> bytes:
    """A frame in red, green and blue, as programs make it from a film whose two other planes have a sample for each cell of 2 x 2 or (422) 2 x 1 pixels, or (444) for each pixel. parts: each part is rounded, and then added. sum: all is added first.
    full: brightness is taken as it is, and isn't stretched. 709: with other weights. form: the order of the colors, or gbrp for planes."""
    y, u, v = (p.astype(int) for p in planes)
    h, w = y.shape
    down, across = 1 if "422" in how or "444" in how else 2, 1 if "444" in how else 2
    u, v = (np.repeat(np.repeat(p[::down, ::across], down, 0), across, 1)[:h, :w] - 128 for p in (u, v))
    part = lambda much, x: (much * x + 32768) >> 16
    if "full" in how: r, g, b = y + part(91881, v), y - part(22554, u) - part(46802, v), y + part(116130, u)
    elif "parts" in how:
        rv, gu, gv, bu = (117489, 13975, 34925, 138438) if "709" in how else (104597, 25675, 53279, 132201)
        y = part(76309, y - 16)
        r, g, b = y + part(rv, v), y - part(gu, u) - part(gv, v), y + part(bu, u)
    else:
        rv, gu, gv, bu = (459, 55, 136, 541) if "709" in how else (409, 100, 208, 516)
        y = 298 * (y - 16) + 128
        r, g, b = (y + rv * v) >> 8, (y - gu * u - gv * v) >> 8, (y + bu * u) >> 8
    r, g, b = (np.clip(c, 0, 255).astype(np.uint8) for c in (r, g, b))
    if form == "gbrp": return g.tobytes() + b.tobytes() + r.tobytes()
    a = np.full_like(r, 255)
    return np.stack({"bgr": [b, g, r], "rgb": [r, g, b], "bgra": [b, g, r, a], "argb": [a, r, g, b]}[form], 2).tobytes()


DIGITS = "0e11131519110e 040c040404040e 0e11010204081f 1f02040201110e 02060a121f0202 1f101e0101110e 0608101e11110e 1f010204080808 0e11110e11110e 0e11110f01020c 00000400040000".split()      # 0 to 9 and a colon: rows of 5 dots


def shown(text: str, size: int):
    """How much of each pixel the digits of a clock cover. Their edges are soft, as programs draw them."""
    dots = np.hstack([[[int(d[2 * y:2 * y + 2], 16) >> 5 - x & 1 for x in range(6)] for y in range(7)] for d in (DIGITS[10 if c == ":" else int(c)] for c in text)])
    a = np.pad(np.kron(dots, np.ones((size, size))), 1)
    return (a + np.roll(a, 1, 0) + np.roll(a, 1, 1) + np.roll(a, (1, 1), (0, 1))) / 4


def drawn_over(frame: bytes, form: str, w: int, h: int, what: str, k: int) -> bytes:
    """Frame k with something over it whose colors were never made from fewer samples: a number that stays, a clock, or a logo that lets some of the picture through."""
    rows = np.frombuffer(frame, np.uint8).reshape((3, h, w) if form == "gbrp" else (h, w, -1)).copy()
    y, x, cover, colors = (11, 231, np.full((40, 71), 0.6), (200, 102, 51)) if what == "a logo" else (141, 25, shown("12:34:56" if what == "a number" else f"00:00:{k:02d}", 3), (235, 235, 235))
    for c, light in enumerate(colors):
        p = rows[c] if form == "gbrp" else rows[:, :, c + (form == "argb")]
        part = p[y:y + cover.shape[0], x:x + cover.shape[1]]
        part[:] = np.round(part * (1 - cover) + light * cover)
    return rows.tobytes()


def with_dots(frames) -> bytes:
    """Some bytes of each frame are otherwise: the same ones in most frames, and others in the rest."""
    g, out = np.random.default_rng(7), []
    same = g.integers(0, len(frames[0]), 60)
    for k, f in enumerate(frames):
        b = np.frombuffer(f, np.uint8).copy()
        b[same if k % 4 else g.integers(0, len(b), 90)] ^= 85
        out.append(b"00dc" + b.tobytes())
    return b"".join(out)


@pytest.mark.parametrize("form", ["bgr", "rgb", "bgra", "argb", "gbrp"])
@pytest.mark.parametrize("how", ["parts", "sum", "full", "parts 709", "sum 709", "parts 422", "sum 422"])
def test_colors_that_were_made_from_fewer_samples(fast, tmp_path, how, form):
    """Then the film is packed that they were made from, and takes no more than that one does. Nothing says how they were made."""
    film = scene(8, 320, 176)
    packed, was = (there_and_back(fast, tmp_path, b"head" + b"mark".join(frames)) for frames in ([colored(f, how, form) for f in film], [lay(f, "422" if "422" in how else "420") for f in film]))
    assert cells_of(packed) == (2, 1 if "422" in how else 2, 320, 176, 8)
    assert len(packed) < 1.01 * len(was) + 500


@pytest.mark.parametrize("w,h", [(321, 177), (322, 178), (319, 200), (352, 145), (200, 330)])
@pytest.mark.parametrize("form", ["bgr", "argb"])
def test_such_colors_in_pictures_of_odd_sizes(fast, tmp_path, form, w, h):
    """The last cell of a row then has one pixel across, and those of the last row have one down."""
    film = scene(8, w, h)
    packed, was = (there_and_back(fast, tmp_path, b"mark".join(frames)) for frames in ([colored(f, "parts", form) for f in film], [lay(f, "420") for f in film]))
    assert cells_of(packed) == (2, 2, w, h, 8)
    assert len(packed) < 1.02 * len(was) + 500


@pytest.mark.parametrize("many", [735, 800, 1600, 1764, 1920])
@pytest.mark.parametrize("form", ["bgr", "rgb", "bgra", "argb", "gbrp"])
def test_sound_between_such_colors(fast, tmp_path, form, many):
    """What lies between frames is easily taken for some rows of theirs. No cells are in it, so these tell where the picture ends, and where each frame begins. Samples of sound for each frame, of two channels."""
    film, sound = scene(10, 320, 176), loud(12 * many)
    frames, was = ([lay_(f) for f in film] for lay_ in (lambda f: colored(f, "parts", form), lambda f: lay(f, "420")))
    packed = there_and_back(fast, tmp_path, b"".join(b"00db" + f + b"01wb" + sound[k * 4 * many:(k + 1) * 4 * many] for k, f in enumerate(frames)))
    assert cells_of(packed) == (2, 2, 320, 176, 10)
    apart = len(there_and_back(fast, tmp_path, b"mark".join(was))) + len(there_and_back(fast, tmp_path, sound[:10 * 4 * many]))
    assert len(packed) < 1.02 * apart + 1000


@pytest.mark.parametrize("pan", [(0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 3, 4, 7, 8, 10, 9)], ids=["evenly", "unevenly"])
@pytest.mark.parametrize("what", ["a number", "a clock", "a logo"])
@pytest.mark.parametrize("form", ["bgr", "argb", "gbrp"])
def test_such_colors_with_something_drawn_over_them(switched, tmp_path, monkeypatch, form, what, pan):
    """Letters with soft edges and logos have colors of their own, also in the middle of a cell. The film below them is packed all the same, and beside it what comes out otherwise. A logo's edges may stand out more than those of the frames."""
    film = scene(11, 320, 176)
    data = b"mark".join(drawn_over(colored(film[at], "parts", form), form, 320, 176, what, k) for k, at in enumerate(pan))
    packed = there_and_back(switched, tmp_path, data)
    assert cells_of(packed) == (2, 2, 320, 176, 8)
    monkeypatch.setenv("COLORS_AS_THEY_ARE", "1")
    assert len(packed) < 0.7 * len(there_and_back(switched, tmp_path, data))


def test_a_page_with_a_photo_that_has_colors_of_its_own(switched, tmp_path, monkeypatch):
    """The page stands still, and so does what is on it. The colors of the large picture were made from fewer samples, and those of the photo weren't. But the photo's bytes are the same in each frame, so they count once, and not for all frames."""
    page = a_page(400, np.random.default_rng(4))
    h, w = page.shape
    planes = [page] + [np.full(page.shape, 128, np.uint8) for _ in range(2)]
    for p, of in zip(planes, scene(1, 280, 160, seed=2)[0]): p[224:384, 24:304] = of
    photo = np.stack(scene(1, 80, 60, grain=3)[0], 2)
    film = []
    for k in range(9):
        now = page.copy(); now[200:211, 40 + 9 * k:47 + 9 * k] = 30
        f = np.frombuffer(colored([now, *planes[1:]], "parts", "bgr"), np.uint8).reshape(h, w, 3).copy()
        f[61:121, w - 121:w - 41] = photo
        film.append(f.tobytes())
    monkeypatch.setenv("VIDEO_ALWAYS", "1")              # (the usual paths are better for so few frames)
    packed = there_and_back(switched, tmp_path, b"head" + b"".join(film))
    assert cells_of(packed) == (2, 2, w, h, 9)
    monkeypatch.setenv("COLORS_AS_THEY_ARE", "1")
    assert len(packed) < 0.8 * len(there_and_back(switched, tmp_path, b"head" + b"".join(film)))


def test_colors_that_were_not_made_from_fewer_samples(fast, switched, tmp_path):
    """They are packed as they are, and so are colors with noise of their own. Where most cells are alike by chance, it isn't tried in vain either."""
    g = np.random.default_rng(3)
    film = scene(8, 320, 176)
    full = [colored(f, "full 444", "bgr") for f in film]
    noisy = [np.clip(np.frombuffer(colored(f, "sum", "bgr"), np.uint8) + g.integers(-1, 2, 320 * 176 * 3), 0, 255).astype(np.uint8).tobytes() for f in film]
    for frames in (full, noisy):
        packed = there_and_back(fast, tmp_path, b"mark".join(frames))
        assert cells_of(packed) is None and found(packed) == (3, 320, 176, 8)


def test_two_pictures_in_one_file(fast, tmp_path):
    """What lies beside the first one may hold another. The second begins at an odd place, so in most of the data either one or the other has its bytes in the right order."""
    g = np.random.default_rng(2)
    a, b = (beside(g, 5000) + sensor(1184, 802, 12, 0, seed).tobytes() for seed in (3, 4))
    one, two = there_and_back(fast, tmp_path, a), there_and_back(fast, tmp_path, b)
    assert found(one)[3] == found(two)[3] == 1
    assert len(there_and_back(fast, tmp_path, a + g.bytes(20_001) + b)) < 1.01 * (len(one) + len(two)) + 20_001


def photo(form: str, w: int, h: int, bits: int = 8, grain: float = 1.0, seed: int = 1) -> bytes:
    """One picture with 1 to 4 samples for each pixel, side by side."""
    planes = scene(1, w, h, bits, grain, seed)[0]
    through = (np.add.outer(np.arange(h), np.arange(w)) >> 3 & (1 << bits) - 1).astype(planes[0].dtype)
    return np.stack([*planes, through][:{"gray": 1, "pairs": 2, "bgr": 3, "bgra": 4}[form]], 2).tobytes()


@pytest.mark.parametrize("head,tail", [(0, 0), (54, 0), (1078, 777)])
@pytest.mark.parametrize("form,bits,w,h", [("gray", 8, 900, 700), ("pairs", 8, 700, 500), ("bgr", 8, 640, 480), ("bgr", 8, 1361, 1013), ("bgra", 8, 612, 460), ("pairs", 12, 640, 480), ("bgr", 12, 512, 400), ("bgra", 10, 500, 333)])
def test_a_photo_is_a_film_of_one_frame(fast, switched, tmp_path, monkeypatch, form, bits, w, h, head, tail):
    """It takes less than by the path for pictures, which had them all, and a small part of the time to restore."""
    g = np.random.default_rng(head)
    data = beside(g, head) + photo(form, w, h, bits) + beside(g, tail)
    packed = there_and_back(fast, tmp_path, data)
    planes, across, down, frames = found(packed)
    assert (planes, across, frames) == ({"gray": 1, "pairs": 2, "bgr": 3, "bgra": 4}[form], w, 1) and h <= down < h + 9          # (some of what lies before it and after it may pass for rows)
    monkeypatch.setenv("VIDEO_NEVER", "1")
    assert len(packed) < len(there_and_back(switched, tmp_path, data))


@pytest.mark.parametrize("form", ["pairs", "bgr"])
@pytest.mark.parametrize("order", ["<u2", ">u2"])
def test_a_photo_whose_samples_take_few_values(switched, tmp_path, monkeypatch, form, order):
    """Samples of 10 bits that were made larger for 16: other paths rank them first, and the picture is one level deeper then, where no film may be. So the film goes by the samples as they are."""
    fewer = np.frombuffer(photo(form, 640, 480, 10), np.uint16).astype(np.uint32)
    data = b"some bytes" + (fewer * 65535 // 1023).astype(order).tobytes()
    packed = there_and_back(switched, tmp_path, data)
    monkeypatch.setenv("VIDEO_NEVER", "1")
    assert len(packed) < len(there_and_back(switched, tmp_path, data))
    if order == "<u2": assert found(packed) == ({"pairs": 2, "bgr": 3}[form], 640, 480, 1)            # (else the bytes are turned round first, one level above it)


@pytest.mark.parametrize("what", ["the same leaves", "few colors", "noise"])
def test_a_picture_that_is_no_photo(fast, switched, tmp_path, monkeypatch, what):
    """Where the same things come again and again, the path for pictures takes less, as it learns them. Then the film isn't taken, whether parts of the picture say so or both ways are tried."""
    g = np.random.default_rng(7)
    w, h = 960, 720
    if what == "noise": data = g.integers(0, 256, w * h * 3).astype(np.uint8).tobytes()
    else:
        leaf = np.clip(128 + 60 * np.sin(np.add.outer(np.arange(24) / 3, np.arange(24) / 5)) + g.normal(0, 9, (24, 24)), 0, 255)[:, :, None] * (0.6, 0.9, 0.4)
        page = np.full((h, w, 3), 240.0)
        for _ in range(900):
            y, x = int(g.integers(0, h - 24)), int(g.integers(0, w - 24))
            page[y:y + 24, x:x + 24] = leaf if what == "the same leaves" else np.array([(250, 40, 40), (30, 60, 200), (20, 160, 60), (240, 240, 240)])[g.integers(0, 4)]
        data = page.astype(np.uint8).tobytes()
    packed = there_and_back(fast, tmp_path, data)
    monkeypatch.setenv("VIDEO_NEVER", "1")
    assert len(packed) <= len(there_and_back(switched, tmp_path, data)) + 2


@pytest.mark.parametrize("form,bits,w,h", [("gray", 8, 700, 401), ("pairs", 8, 401, 333), ("bgr", 8, 533, 401), ("bgra", 8, 401, 303), ("bgr", 16, 401, 303)])
def test_photos_on_other_processors(fast, plain, checked, tmp_path, form, bits, w, h):
    data = b"head" + photo(form, w, h, bits)
    engines = (fast, *plain, checked)
    for k, one in enumerate(engines[:3]):
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines[:k] + engines[k + 1:]:
            done = run(other, "d", tmp_path / "packed", tmp_path / "out")
            assert done.returncode == 0 and (tmp_path / "out").read_bytes() == data, (k, done.stderr)


def test_a_picture_that_holds_a_copy_of_itself(switched, tmp_path, monkeypatch):
    """Not found by a part of it: the usual paths may take half as much then."""
    x = sensor(1184, 802, 12)
    data = beside(np.random.default_rng(3), 5000) + x.tobytes() + x[::-1].tobytes() + x[1::-1].tobytes()
    packed = there_and_back(switched, tmp_path, data)
    monkeypatch.setenv("VIDEO_NEVER", "1")
    assert len(packed) <= len(there_and_back(switched, tmp_path, data)) + 40


@pytest.mark.parametrize("bits,wide", [(12, 1184), (8, 2000)])
def test_a_picture_of_more_than_one_block(tight, tmp_path, bits, wide):
    """Each block holds some of its rows. It isn't cut as a film is."""
    data = beside(np.random.default_rng(4), 5000) + sensor(wide, 1602, bits).tobytes()
    assert len(blocks_of(there_and_back(tight, tmp_path, data))[1]) > 3


def test_damaged_video(fast, tight, tmp_path):
    """An error, or the data. Never other data, a crash, or a program that doesn't end."""
    g = np.random.default_rng(5)
    sound = (np.sin(np.arange(40_000) * 0.05) * 9000).astype("<i2").tobytes()
    data = b"".join(b"FRAME\n" + lay(f, "420") + sound[k * 5000:(k + 1) * 5000] for k, f in enumerate(scene(14, 320, 176)))
    words = b"".join(in_words(f, "v210") + sound[k * 5000:(k + 1) * 5000] for k, f in enumerate(scene(8, 320, 176, 10)))
    wide = b"".join(lay([np.round(p * 1.17).astype(">u2") * 5 for p in f], "yuyv") for f in scene(8, 320, 176))
    full = b"".join(lay(f, "420") + b"mark!" for f in scene(8, 320, 176, 16))
    close = b"".join(b"mark" + lay(f, "tight 12 2") for f in scene(8, 320, 176, 12))
    of_sensor = sensor(640, 900, 12) << 2
    of_sensor[300:340, 77] |= 1
    gains = marked(filmed(8, 320, 176, 12, (2, 4), 1.3, gain=((1.9, 1.0), (1.0, 1.5))))
    fewer = with_dots([colored(f, "sum", "argb") for f in scene(8, 320, 176)])
    camera, full_color = (b"".join(lay(f, form) for f in by_a_camera(scene(8, 320, 176, 10), form)) for form in ("422", "444"))
    one, larger = photo("bgr", 512, 400), (np.frombuffer(photo("bgr", 512, 400, 10), np.uint16).astype(np.uint32) * 65535 // 1023).astype(np.uint16).tobytes()
    for binary, data in ((fast, data), (tight, data), (fast, words), (fast, wide), (fast, full), (fast, close), (fast, of_sensor.tobytes()), (fast, gains), (fast, fewer), (tight, fewer), (fast, camera), (fast, full_color), (fast, one), (fast, larger)):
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


@pytest.mark.parametrize("form", ["420", "colors made from 420"])
def test_restoring_takes_little_memory(tight, fast, tmp_path, form):
    """The frames that others need are few, whatever the length of the film. Those that colors were made from are restored where the colors belong, so they take nothing besides."""
    data = b"".join(b"FRAME\n" + (lay(f, "420") if form == "420" else colored(f, "parts", "bgra")) for f in scene(80, 640, 352))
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


@pytest.mark.parametrize("form,bits,up", [("bgr", 10, 6), ("bgr", 12, 4), ("uyvy", 10, 6), ("yuyv", 12, 4)])
def test_wide_words_in_a_large_file(tight, tmp_path, form, bits, up):
    """Before a large file is cut into blocks, it's tried whether it holds a film. That took words with their bits at the top as if all 16 counted, and cut the film into blocks with no whole frame in them."""
    film = scene(14, 320, 176, bits)
    low, high = (there_and_back(tight, tmp_path, b"".join(b"mark" + lay([p << z for p in f], form) for f in film)) for z in (0, up))
    assert len(high) < 1.005 * len(low) + 200


def test_frames_of_fifty_megabytes(fast, tmp_path):
    """A film of 4K with three words of 16 bits to a pixel. A look of 128 MiB holds 2.7 of its frames, from which nobody can tell how long they are, and then it was cut into blocks that hold less than one."""
    data = b"".join(b"mark" + lay([p << 4 for p in f], "bgr") for f in scene(4, 3840, 2160, 12))
    packed = there_and_back(fast, tmp_path, data)
    assert packed[:4] == b"FST5" and frames_of(packed) == 4 and len(packed) < len(data) * 0.6


def test_each_byte_of_a_frame_belongs_to_one_sample(fast, tmp_path):
    """A made-up file can say that two planes are at the same place. Then other bytes belong to none, and kept what stood in the memory before. Here that is most likely 0, and the
    checksum is made to fit."""
    planes = scene(8, 320, 176)
    data = b"".join(lay(f, "420") for f in planes)
    packed = there_and_back(fast, tmp_path, data)
    assert path(packed) == VIDEO
    begin = number(packed, 4)[1] + 5                     # behind the length, the checksum and the path
    v, at = [], begin
    for _ in range(3 + 3 + 4 + 9):                       # planes, bits, form; a map of values for each plane; width, height, bytes, padding; the place, line and step of each plane
        one, at = number(packed, at)
        v.append(one)
    size, quarter = 320 * 176, 320 * 176 // 4
    assert v[0] == 3 and v[2] & 3 == 3 and v[3:8] == [0, 0, 0, 320, 176] and [v[10], v[13], v[16]] == [0, size, size + quarter]
    write = lambda v, out: packed[:begin - 5] + struct.pack("<I", check_sum(out)) + packed[begin - 1:begin] + b"".join(map(as_number, v)) + packed[at:]
    assert write(v, data) == packed
    same = b"".join(y.tobytes() + b[::2, ::2].tobytes() + bytes(quarter) for y, _, b in planes)
    (tmp_path / "bad").write_bytes(write(v[:16] + [size] + v[17:], same))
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


@pytest.mark.parametrize("bits,frames,kind", [(8, 40, ""), (16, 20, ""), (8, 40, "made larger"), (10, 16, "422 of a camera"), (10, 12, "444 of a camera")])
def test_a_long_block_holds_no_more_than_it_says(long, tmp_path, bits, frames, kind):
    """By that goes how many threads restore it. The packer counts exactly what is held, also for what lies between the frames, and the lowest bits of 16. A made-up file that says less comes to an end there."""
    form, film = kind[:3] if kind[4:] == "of a camera" else "420", scene(frames, 320, 176, bits)
    film = b"".join(b"FRAME\n" + lay(f, form) for f in (by_a_camera(film, form) if form != "420" else stretched(film, 320, 176, 4, 1) if kind else film))
    text = b"".join(b"%d is a number, and %d is another\n" % (k * 7919 % 10007, k) for k in range(40_000))
    data = film + zlib.compress(text) + bytes(range(256)) * 300 + text[:200_000] + film[:-1000]
    packed = there_and_back(long, tmp_path, data)
    head, blocks = blocks_of(packed)
    assert joined(head, blocks) == packed
    refused = 0
    for k, (mib, _, _, b) in enumerate(blocks):
        size = number(b, 0)[0]
        least = ((32 << 20) + (2 if size > 1 << 18 else 8) * size >> 20) + 1
        assert mib >= least
        for says in {least - 1, mib - 1, least} - {mib} if size > 1 << 18 else {least - 1}:
            (tmp_path / "bad").write_bytes(joined(head, blocks[:k] + [(says, 0, b"", b)] + blocks[k + 1:]))
            (tmp_path / "out").unlink(missing_ok=True)
            back = run(long, "d", tmp_path / "bad", tmp_path / "out")
            assert back.returncode == 1 or (says >= least and (tmp_path / "out").read_bytes() == data), (k, size, mib, says)     # some say more than they take
            refused += back.returncode and says >= least
    assert refused > 2                                   # where that much was held, and not by the first look
    (tmp_path / "bad").write_bytes(joined(head, [(1 << 20, 0, b"", b) for _, _, _, b in blocks]))       # one that says much takes longer
    assert run(long, "d", tmp_path / "bad", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


@pytest.fixture(scope="module")
def limited(tmp_path_factory):
    """Restoring may take eight times the size of a block and ROOM, which is less than nothing here. It's always more than a gigabyte else."""
    return build(tmp_path_factory.mktemp("limited_video") / "fast", "-march=native", "-DHOLD_ROOM=(atoll(getenv(\"ROOM\")))", "-DFILE_BLOCK=1048576", "-DFILM_BLOCK=2097152")


@pytest.mark.parametrize("form,bits,frames", [("444", 10, 2), ("422", 10, 3), ("bgr", 8, 4), ("444", 10, 4), ("v210", 10, 5), ("bgr", 8, 1), ("bgr", 16, 1)])
def test_a_film_of_a_camera_at_any_limit_of_memory(limited, tmp_path, form, bits, frames):
    """What goes by places takes memory of its own, and both sides count it alike: whatever is packed comes back within the same limit, and anything else is refused. The usual paths didn't ask, as there is always
    enough for them. So where a film had too little room and was cut into two blocks for them, they wrote what couldn't be restored. The last two films are longer than one block."""
    from concurrent.futures import ThreadPoolExecutor
    w, h = 672 if form == "v210" else 640, 352
    data = b"".join(lay(f, form) for f in by_a_camera(scene(frames, w, h, bits), form))
    (tmp_path / "in").write_bytes(data)

    def at(room):
        env, packed, back = dict(os.environ, ROOM=str(room), OMP_NUM_THREADS="2"), tmp_path / f"{room}.packed", tmp_path / f"{room}.back"
        r = subprocess.run([limited, "c", tmp_path / "in", packed], env=env, capture_output=True)
        if r.returncode: return "refused" if r.returncode == 1 else f"broke with {room}: {r.returncode}"
        r = subprocess.run([limited, "d", packed, back], env=env, capture_output=True)
        return "back" if not r.returncode and back.read_bytes() == data else f"lost with {room}: {r.stderr[-90:]}"

    with ThreadPoolExecutor(3) as pool: ends = list(pool.map(at, range(-8 * len(data), len(data), len(data) // 3)))
    assert set(ends) == {"refused", "back"}, sorted(set(ends))
    assert ends == sorted(ends, reverse=True)            # with more memory, nothing is refused that was packed with less


def test_made_up_videos(fast):
    """`python fast/forge.py ENGINE COUNT SEED "" video` runs far more of them."""
    assert forge.run(str(fast), 60, 801, limit=60, kind="video") == [] and forge.run(str(fast), 40, 802, limit=60, kind="camera") == [] and forge.run(str(fast), 30, 803, limit=60, kind="colored_film") == [] and forge.run(str(fast), 40, 804, limit=60, kind="larger_film") == []
    assert forge.run(str(fast), 40, 805, limit=60, kind="camera_film") == []
