"""Uncompressed sound of 16, 24 and 32 bits (fast.c: PATH_NUM, PATH_TURN; sound.h, turn.h): found by what its samples are like, and given back exactly.

The sound is made here: some notes that fade and come again, with a little noise, in several channels.
"""

import numpy as np
import pytest
from test_blocks import run, there_and_back
from test_fast import build


@pytest.fixture(scope="session")
def fast(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sound") / "fast", "-march=native")


@pytest.fixture(scope="session")
def others(tmp_path_factory):
    """For processors without AVX-512, once with fused multiply-add and once without: both must round and choose alike."""
    make = lambda name, *how: build(tmp_path_factory.mktemp(name) / "fast", "-march=x86-64-v3", *how)
    return make("half_as_wide"), make("plain", "-ffp-contract=off", "-DDC_PLAIN")


def music(n: int, c: int, bits: int, seed: int = 1, alike: float = 0.7, noise: float = 3e-5) -> np.ndarray:
    """n samples of c channels, as whole numbers of so many bits."""
    g, t, out = np.random.default_rng(seed), np.arange(n), np.zeros((n, c))
    for _ in range(14):
        pitch, begin, fade = g.uniform(0.01, 0.35), int(g.integers(0, max(n * 3 // 4, 1))), g.uniform(3000, 40_000)
        note = np.where(t >= begin, np.exp(-(t - begin).clip(0) / fade) * np.sin(pitch * t + g.uniform(0, 6)), 0) * g.uniform(0.02, 0.12)
        out += note[:, None] * (alike + (1 - alike) * g.uniform(-1, 1, c))
    return np.round((out + g.normal(0, noise, (n, c))) * ((1 << bits - 1) - 1)).clip(-(1 << bits - 1), (1 << bits - 1) - 1).astype(np.int64)


def as_bytes(x: np.ndarray, size: int, order: str = "<") -> bytes:
    """Whole numbers of 2, 3 or 4 bytes, the low byte first or the high one."""
    b = x.astype("<i8").reshape(-1, 1).view(np.uint8).reshape(-1, 8)[:, :size]
    return (b if order == "<" else b[:, ::-1]).tobytes()


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("c", [1, 2, 6])
def test_24_bits_at_any_place(fast, tmp_path, c, order):
    """It takes as much wherever it begins and whichever byte is first, and not much more than what is noise in it."""
    x = music(240_000 // c, c, 24)
    data, sizes = as_bytes(x, 3, order), []
    for before in (0, 1, 2, 44):
        sizes.append(len(there_and_back(fast, tmp_path, bytes(before) + data)))
    noise = x.size * np.log2(3e-5 * 2 ** 23 * 4.13) / 8       # as normally spread values with this deviation take at least
    assert max(sizes) < 1.01 * min(sizes) + 300 and max(sizes) < 1.2 * noise


@pytest.mark.parametrize("size,bits,low", [(3, 16, 8), (4, 24, 8), (4, 16, 16), (2, 12, 4), (4, 24, 0)])
@pytest.mark.parametrize("order", ["<", ">"])
def test_bits_that_never_change(fast, tmp_path, size, bits, low, order):
    """Sound of fewer bits than its words have takes no more than in words that fit."""
    x = music(100_000, 2, bits)
    fits = len(there_and_back(fast, tmp_path, as_bytes(x, bits + 7 >> 3)))
    wide = len(there_and_back(fast, tmp_path, b"a header of 34 bytes or some more." + as_bytes(x << low, size, order)))
    assert wide < (1.02 if low else 1.06) * fits + 300         # (words of 32 bits that use the lower 24 are rare, and take a bit more)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("bits,size,order", [(16, 2, "<"), (16, 3, ">"), (24, 3, "<")])
def test_which_of_two_channels_comes_first(fast, tmp_path, bits, size, order, threads):
    """After a header with an odd number of samples, right would be paired with the left of the time after. That took 5% more in one piece."""
    x = as_bytes(music(100_000, 2, bits) << 8 * size - bits, size, order)
    fits = len(there_and_back(fast, tmp_path, x, threads=threads))
    for before in (size, 3 * size, 11 * size): assert len(there_and_back(fast, tmp_path, b"a header of 34 bytes or some more."[:before] + x, threads=threads)) < 1.002 * fits + 100


@pytest.mark.parametrize("bits,size,order", [(16, 3, "<"), (24, 3, ">"), (16, 4, "<")])
def test_three_channels(fast, tmp_path, bits, size, order):
    """Each is told from its own samples, however long the words are and wherever they begin. It took up to 45% more."""
    x = music(40_000, 3, bits, seed=3)
    fits = len(there_and_back(fast, tmp_path, as_bytes(x, bits // 8)))
    for before in (0, 1, 5):
        assert len(there_and_back(fast, tmp_path, b"noise"[:before] + as_bytes(x << 8 * size - bits, size, order))) < 1.02 * fits + 300


def test_other_low_bits_in_each_channel(fast, tmp_path):
    """One of 16 bits, one of 20 and one of 24, and the constant bits aren't 0 everywhere. Some samples don't keep to it."""
    x = music(80_000, 3, 24)
    x[:, 0] = x[:, 0] >> 8 << 8 | 0x35
    x[:, 1] = x[:, 1] >> 4 << 4
    plain = len(there_and_back(fast, tmp_path, as_bytes(x, 3)))
    for at in ([0, 40_000, 79_999], range(0, 80_000, 700)):      # one of them is in the middle, where the packer looks first
        y = x.copy()
        y[list(at), 0] += 3
        y[[k + 1 for k in at if k + 1 < 80_000], 1] ^= 6
        assert len(there_and_back(fast, tmp_path, as_bytes(y, 3))) < plain + 300 + 12 * len(at)


@pytest.mark.parametrize("size", [2, 3, 4])
def test_channels_that_are_silent(fast, tmp_path, size):
    x = music(60_000, 6, 8 * min(size, 3))
    x[:, 3] = 0; x[:, 5] = -1; x[20_000:40_000] = 0
    data = as_bytes(x, size)
    assert len(there_and_back(fast, tmp_path, data)) < 0.3 * len(data)


@pytest.mark.parametrize("size", [2, 3, 4])
def test_loud_noise_in_the_middle(fast, tmp_path, size):
    """What the shape of the words is mustn't be judged by a place where all shapes look alike."""
    x = music(400_000, 2, 8 * min(size, 3), alike=0.999)
    calm = len(there_and_back(fast, tmp_path, as_bytes(x, size)))
    g = np.random.default_rng(3)
    x[190_000:210_000] = g.integers(-(1 << 8 * min(size, 3) - 1), 1 << 8 * min(size, 3) - 1, (20_000, 2))
    assert len(there_and_back(fast, tmp_path, as_bytes(x, size))) < calm + 1.3 * 40_000 * min(size, 3)


@pytest.mark.parametrize("cut", [1, 2, 3, 5, 7, 11, 4099])
def test_cut_anywhere(fast, tmp_path, cut):
    data = as_bytes(music(30_000, 2, 24), 3)
    there_and_back(fast, tmp_path, data[cut:]), there_and_back(fast, tmp_path, data[:-cut]), there_and_back(fast, tmp_path, data[:cut])


@pytest.mark.parametrize("kind", ["all values", "the least and the largest", "one of 2 MB", "steps"])
@pytest.mark.parametrize("size", [3, 4])
def test_unusual_values(fast, tmp_path, kind, size):
    g, top = np.random.default_rng(5), 1 << 8 * size - 1
    x = {"all values": lambda: g.integers(-top, top, (100_000, 2)), "the least and the largest": lambda: np.where(g.random((100_000, 2)) < 0.5, -top, top - 1),
         "one of 2 MB": lambda: np.full((300_000, 2), 0x123456), "steps": lambda: np.arange(200_000).reshape(-1, 2) * 77 % (2 * top) - top}[kind]()
    data = as_bytes(x, size)
    assert len(there_and_back(fast, tmp_path, data)) < len(data) + 200


@pytest.mark.parametrize("size,order", [(2, "<"), (3, "<"), (3, ">"), (4, "<")])
def test_any_processor_and_any_threads(fast, others, tmp_path, size, order):
    data = b"head" + as_bytes(music(150_000, 2, 8 * min(size, 3)), size, order)
    assert len({there_and_back(fast, tmp_path, data, threads=t) for t in (2, 5, 16)}) == 1
    engines = (fast, *others)
    for one in engines:
        (tmp_path / "packed").write_bytes(there_and_back(one, tmp_path, data))
        for other in engines:
            assert run(other, "d", tmp_path / "packed", tmp_path / "out").returncode == 0 and (tmp_path / "out").read_bytes() == data


@pytest.mark.parametrize("size,low", [(3, 0), (3, 8), (4, 8)])
def test_damaged_sound(fast, tmp_path, size, low):
    """It is refused, or comes back as it was."""
    data = as_bytes(music(20_000, 3, 8 * size - low) << low, size)
    packed, g = there_and_back(fast, tmp_path, data), np.random.default_rng(7)
    for k in range(150):
        bad = bytearray(packed)
        at = int(g.integers(4, 90 if k % 3 else len(bad)))
        bad[at] = int(g.integers(256)) if k % 2 else bad[at] ^ 1 << int(g.integers(8))
        (tmp_path / "bad").write_bytes(bad if k % 10 else bad[:at])
        done = run(fast, "d", tmp_path / "bad", tmp_path / "out")
        assert done.returncode >= 0 and (done.returncode or (tmp_path / "out").read_bytes() == data)
