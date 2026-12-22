"""Every model, in every configuration it offers, must give back exactly what it was given."""

import math
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import compress, decompress  # noqa: E402
from engine.codec import ALL_BACKENDS, Candidate  # noqa: E402
from engine.models import MODELS, analyze  # noqa: E402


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
def test_every_model_round_trips(name):
    data = INPUTS[name]
    an = analyze(data)
    for model in MODELS:
        for cfg in model.configs(data, an):
            enc = model.encode(data, cfg)
            if enc is None:
                continue
            cand = Candidate(model, cfg, *enc)
            cand.code(ALL_BACKENDS)
            for backends in [(0,), (0, 1), (0, 2)]:
                blob = cand.blob(len(data), backends)
                assert decompress(blob) == data, f"{model.name} {model.describe(cfg)} {backends}"


@pytest.mark.parametrize("name", list(INPUTS))
def test_engine_round_trips(name):
    data = INPUTS[name]
    assert decompress(compress(data)) == data


def test_generators_are_found():
    for name, model in [("mt19937", "mt19937"), ("lfsr", "lfsr"), ("lcg", "lcg")]:
        data = INPUTS[name]
        m = next(m for m in MODELS if m.name == model)
        assert m.configs(data, analyze(data)), name
    assert len(compress(INPUTS["mt19937"])) < 3000
