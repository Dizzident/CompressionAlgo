"""Builds native/coder.c on first use and wraps its kernels for numpy arrays."""

import ctypes
import os
import subprocess
from pathlib import Path

import numpy as np

_SOURCE = Path(__file__).resolve().parent.parent / "native" / "coder.c"
_LIBRARY = _SOURCE.with_suffix(".so")


def _load() -> ctypes.CDLL:
    if not _LIBRARY.exists() or _LIBRARY.stat().st_mtime < _SOURCE.stat().st_mtime:
        partial = _LIBRARY.with_name(f".coder.{os.getpid()}.so")
        subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(partial), str(_SOURCE), "-lm"], check=True)
        partial.replace(_LIBRARY)
    lib = ctypes.CDLL(str(_LIBRARY))
    p, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.cm_encode.argtypes = [p, i64, p, i64, i32]
    lib.cm_encode.restype = i64
    lib.cm_decode.argtypes = [p, i64, p, i64, i32]
    lib.cm_decode.restype = i32
    lib.lpc_decode.argtypes = [p, p, i64, p, p, i32, i64, i32, i32]
    lib.lpc_decode.restype = None
    lib.med_decode.argtypes = [p, p, i64, i64, i32, i32]
    lib.med_decode.restype = None
    lib.ibwt.argtypes = [p, i64, i64, i64, p]
    lib.ibwt.restype = i32
    lib.mtf_encode.argtypes = [p, p, i64]
    lib.mtf_encode.restype = None
    lib.mtf_decode.argtypes = [p, p, i64]
    lib.mtf_decode.restype = None
    lib.lfsr_generate.argtypes = [p, i64, p, i32, i64]
    lib.lfsr_generate.restype = None
    lib.grid_encode.argtypes = [p, i64, i64, i32, i64, i64, i32, p, p, i64, p, i64, i32]
    lib.grid_encode.restype = i64
    lib.grid_decode.argtypes = [p, i64, p, i64, i64, i32, i64, i64, i32, p, p, i64, i32]
    lib.grid_decode.restype = i32
    return lib


_lib = _load()

# The mixers' learning rates. Encoder and decoder must use the same ones.
CM_RATE = 16  # the general coder's starting rate, in eighths; it settles towards 3
GRID_RATE = 4


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


def cm_encode(data: bytes) -> bytes | None:
    """Context-mixing arithmetic coding, or None if the output would be longer than the input."""
    src = np.frombuffer(data, np.uint8)
    cap = len(data) + 8
    out = np.empty(cap, np.uint8)
    n = _lib.cm_encode(_ptr(src), len(data), _ptr(out), cap, CM_RATE)
    if n == -2:
        raise MemoryError("cm_encode")
    return None if n < 0 else out[:n].tobytes()


def cm_decode(payload: bytes, n: int) -> bytes:
    src = np.frombuffer(payload, np.uint8)
    out = np.empty(n, np.uint8)
    if _lib.cm_decode(_ptr(src), len(payload), _ptr(out), n, CM_RATE) != 0:
        raise MemoryError("cm_decode")
    return out.tobytes()


def lpc_decode(res: np.ndarray, coef: np.ndarray, shift: np.ndarray, order: int, block: int, bits: int,
               signed: bool) -> np.ndarray:
    res = np.ascontiguousarray(res, np.int64)
    coef = np.ascontiguousarray(coef, np.int32)
    shift = np.ascontiguousarray(shift, np.int8)
    out = np.empty_like(res)
    _lib.lpc_decode(_ptr(res), _ptr(out), len(res), _ptr(coef), _ptr(shift), order, block, bits, int(signed))
    return out


def med_decode(res: np.ndarray, width: int, bits: int, signed: bool) -> np.ndarray:
    res = np.ascontiguousarray(res, np.int64)
    out = np.empty_like(res)
    _lib.med_decode(_ptr(res), _ptr(out), len(res), width, bits, int(signed))
    return out


def ibwt(last: bytes, sentinel: int, primary: int) -> bytes:
    src = np.frombuffer(last, np.uint8)
    out = np.empty(len(last), np.uint8)
    if _lib.ibwt(_ptr(src), len(last), sentinel, primary, _ptr(out)) != 0:
        raise ValueError("not a valid BWT")
    return out.tobytes()


def mtf_encode(data: bytes) -> bytes:
    src = np.frombuffer(data, np.uint8)
    out = np.empty(len(data), np.uint8)
    _lib.mtf_encode(_ptr(src), _ptr(out), len(data))
    return out.tobytes()


def mtf_decode(data: bytes) -> bytes:
    src = np.frombuffer(data, np.uint8)
    out = np.empty(len(data), np.uint8)
    _lib.mtf_decode(_ptr(src), _ptr(out), len(data))
    return out.tobytes()


def lfsr_generate(seed_bits: np.ndarray, taps: list[int], n: int) -> np.ndarray:
    bits = np.zeros(n, np.uint8)
    L = len(seed_bits)
    bits[:L] = seed_bits[:n]
    t = np.asarray(taps, np.int32)
    _lib.lfsr_generate(_ptr(bits), n, _ptr(t), len(t), L)
    return bits


def grid_encode(x: np.ndarray, width: int, channels: int, lo: int, hi: int, shift: int, coef: np.ndarray,
                csh: np.ndarray, brows: int) -> bytes | None:
    """Codes samples in [lo, hi], in rows of `width` pixels of `channels` samples, or None if too long.

    coef holds 27 least-squares weights for each block of `brows` rows and each channel, and csh
    the right shift that scales each set.
    """
    x = np.ascontiguousarray(x, np.int64)
    coef = np.ascontiguousarray(coef, np.int32)
    csh = np.ascontiguousarray(csh, np.int8)
    cap = 8 * len(x) + 64
    out = np.empty(cap, np.uint8)
    n = _lib.grid_encode(_ptr(x), len(x), width, channels, lo, hi, shift, _ptr(coef), _ptr(csh), brows,
                         _ptr(out), cap, GRID_RATE)
    if n == -2:
        raise MemoryError("grid_encode")
    return None if n < 0 else out[:n].tobytes()


def grid_decode(payload: bytes, n: int, width: int, channels: int, lo: int, hi: int, shift: int,
                coef: np.ndarray, csh: np.ndarray, brows: int) -> np.ndarray:
    src = np.frombuffer(payload, np.uint8)
    coef = np.ascontiguousarray(coef, np.int32)
    csh = np.ascontiguousarray(csh, np.int8)
    out = np.zeros(n, np.int64)
    if _lib.grid_decode(_ptr(src), len(payload), _ptr(out), n, width, channels, lo, hi, shift, _ptr(coef),
                        _ptr(csh), brows, GRID_RATE) != 0:
        raise MemoryError("grid_decode")
    return out
