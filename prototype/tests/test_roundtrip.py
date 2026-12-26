"""Every predictor, in every configuration it offers, must give back exactly what it was given."""

import math
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import compress, decompress  # noqa: E402
from engine.codec import ALL_BACKENDS, Candidate, opened  # noqa: E402
from engine.predictors import BY_ID, PREDICTORS, Shape, analyze  # noqa: E402


def sine16(n: int) -> bytes:
    return struct.pack(f"<{n}h", *(round(9000 * math.sin(i * 0.01) + 3000 * math.sin(i * 0.137)) for i in range(n)))


def image_rgb(w: int, h: int) -> bytes:
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack([(x * 3 + y) % 256, (x + y * 2) % 256, (x * y // 7) % 256], axis=-1)
    return rgb.astype(np.uint8).tobytes()


def lfsr_bytes(n: int) -> bytes:
    state, out = 0x9E3779B97F4A7C15, bytearray()
    for _ in range(n):
        byte = 0
        for k in range(8):
            byte |= (state & 1) << k
            fb = (state ^ (state >> 1) ^ (state >> 3) ^ (state >> 4)) & 1
            state = (state >> 1) | (fb << 63)
        out.append(byte)
    return bytes(out)


def lcg_bytes(n: int) -> bytes:
    x, out = 12345, []
    for _ in range(n):
        out.append(x)
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
    return struct.pack(f"<{n}I", *out)


INPUTS = {
    "empty": b"",
    "one byte": b"x",
    "constant": b"\x00" * 5000,
    "text": (b"the quick brown fox jumps over the lazy dog. " * 200)[:7001],
    "random": random.Random(7).randbytes(6000),
    "sine16": sine16(5000),
    "image": image_rgb(64, 40),
    "dna": bytes(random.Random(3).choice(b"ACGT") for _ in range(4000)),
    "floats": np.cumsum(np.random.default_rng(1).normal(size=1500)).tobytes(),
    "mt19937": random.Random(42).randbytes(8192),
    "lfsr": lfsr_bytes(3000),
    "lcg": lcg_bytes(2000),
    "odd length": sine16(1001)[:-1] + b"!",
    "records": b"name,x,y\n" + b"".join(f"r{i},{i * 7 % 13},{i / 3:.2f}\n".encode() for i in range(300))
    + b"odd,row\n,,,\n\nr300,1,2",
}


@pytest.mark.parametrize("name", list(INPUTS))
def test_every_predictor_round_trips(name):
    data = INPUTS[name]
    an = analyze(data)
    for predictor in PREDICTORS:
        for cfg in predictor.configs(data, an):
            enc = predictor.encode(data, cfg)
            if enc is None:
                continue
            cand = Candidate(predictor, cfg, *enc)
            cand.code(ALL_BACKENDS)
            for backends in [(0,), (0, 1), (0, 2)]:
                blob = cand.blob(len(data), backends)
                assert opened(blob) == data, f"{predictor.name} {predictor.describe(cfg)} {backends}"


@pytest.mark.parametrize("name", list(INPUTS))
def test_engine_round_trips(name):
    data = INPUTS[name]
    assert decompress(compress(data)) == data


def test_generators_are_found():
    for name, predictor in [("mt19937", "mt19937"), ("lfsr", "lfsr"), ("lcg", "lcg")]:
        data = INPUTS[name]
        m = next(m for m in PREDICTORS if m.name == predictor)
        assert m.configs(data, analyze(data)), name
    assert len(compress(INPUTS["mt19937"])) < 3000


def test_grid_with_wild_numbers():
    """A few wild numbers side by side, too few to raise the scale: near them every guess is so far off that none weighs anything."""
    g = np.random.default_rng(1)
    x = np.cumsum(g.integers(-3, 4, (400, 64)), axis=1) + np.arange(400)[:, None]
    x[50:53, 20:26] = g.integers(-(2**31), 2**31 - 1, (3, 6))
    data = x.astype("<i4").tobytes()
    grid = next(m for m in PREDICTORS if m.name == "grid")
    header, streams = grid.encode(data, (Shape(4, 1, 0), 64, 0, 16384))
    assert grid.decode(header, streams, len(data)) == data


@pytest.mark.parametrize("name", ["piecewise", "waves"])
def test_streams_from_before(name):
    """These two were packed with pow(), cos() and sin() at first, under other numbers."""
    data, before = INPUTS["sine16"], {"piecewise": 8, "waves": 10}[name]
    cfg = {"piecewise": (Shape(2, 1, 0), 64, 3), "waves": (Shape(2, 1, 0), 4)}[name]
    old = BY_ID[before]
    if name == "waves":
        sent, old.sent = old.sent, lambda p: p
    try:
        cand = Candidate(old, cfg, *old.encode(data, cfg))
    finally:
        if name == "waves":
            old.sent = sent
    cand.code(ALL_BACKENDS)
    blob = cand.blob(len(data), ALL_BACKENDS)
    assert blob[0] == before and opened(blob) == data
    assert name not in [m.name for m in PREDICTORS if m.id == before]


def test_damage_is_noticed():
    """`compress` adds a checksum, so that no wrong bytes are handed out as if they were right. The bit that says so used to switch it off when it was damaged."""
    data = INPUTS["sine16"]
    blob = compress(data)
    assert decompress(blob) == data
    for whole in (blob, compress(b"hello")):                       # the second is stored as it is
        for bit in range(8):
            with pytest.raises(Exception):  # noqa: B017  whatever it stumbles over, it said so
                decompress(bytes([whole[0] ^ 1 << bit]) + whole[1:])
    for at in range(0, len(blob), max(1, len(blob) // 60)):
        hurt = blob[:at] + bytes([blob[at] ^ 4]) + blob[at + 1:]
        try:
            back = decompress(hurt)
        except Exception:  # noqa: BLE001  whatever it stumbles over, it said so
            continue
        assert back == data, at
