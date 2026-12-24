"""Byte-level helpers: variable-length integers, and the views of data as words that predictors share."""

import numpy as np


def uvarint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def pack_ints(*values: int) -> bytes:
    return b"".join(uvarint(v) for v in values)


class Reader:
    def __init__(self, buf: bytes, pos: int = 0):
        self.buf, self.pos = buf, pos

    def int(self) -> int:
        n = shift = 0
        while True:
            b = self.buf[self.pos]
            self.pos += 1
            n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                return n

    def ints(self, count: int) -> list[int]:
        return [self.int() for _ in range(count)]

    def bytes(self, count: int) -> bytes:
        out = self.buf[self.pos:self.pos + count]
        self.pos += count
        return out


# ---------------------------------------------------------------- words
# Data is read as rows of `c` channels of `w`-byte little-endian words, after `o` leading bytes.
# Words of two or more bytes are signed, and single bytes are unsigned.

def is_signed(w: int) -> bool:
    return w >= 2


def word_dtype(w: int, signed: bool | None = None) -> np.dtype:
    signed = is_signed(w) if signed is None else signed
    return np.dtype(f"<{'i' if signed else 'u'}{w}")


def split_words(data: bytes, w: int, c: int, o: int):
    """Returns the leading bytes, an int64 array of shape (rows, c), and the trailing bytes."""
    o = min(o, len(data))
    body = data[o:]
    rows = len(body) // (w * c)
    X = np.frombuffer(body, word_dtype(w), count=rows * c).astype(np.int64).reshape(rows, c)
    return data[:o], X, body[rows * w * c:]


def join_words(head: bytes, X: np.ndarray, tail: bytes, w: int) -> bytes:
    return head + X.astype(word_dtype(w)).tobytes() + tail


def rows_of(n: int, w: int, c: int, o: int) -> tuple[int, int]:
    """The number of rows of words, and of trailing bytes, in data of n bytes."""
    o = min(o, n)
    rows = (n - o) // (w * c)
    return rows, n - o - rows * w * c


def wrap_signed(v: np.ndarray, bits: int) -> np.ndarray:
    if bits >= 64:
        return v
    half = np.int64(1 << (bits - 1))
    return ((v + half) & np.int64((1 << bits) - 1)) - half


def wrap_data(v: np.ndarray, w: int) -> np.ndarray:
    """Reduces to the range of a word: signed for two or more bytes, unsigned for one."""
    if is_signed(w):
        return wrap_signed(v, 8 * w)
    return v & np.int64((1 << (8 * w)) - 1)


def zigzag(r: np.ndarray, w: int) -> np.ndarray:
    """Maps a signed residual of w bytes to an unsigned word, small magnitudes first."""
    z = ((r << np.int64(1)) ^ (r >> np.int64(63))).view(np.uint64)
    if w < 8:
        z = z & np.uint64((1 << (8 * w)) - 1)
    return z


def unzigzag(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.uint64)
    return (z >> np.uint64(1)).astype(np.int64) ^ -(z & np.uint64(1)).astype(np.int64)


def to_planes(u: np.ndarray, w: int) -> list[bytes]:
    """Splits unsigned words into w streams, one for each byte of the word."""
    b = u.astype(np.dtype(f"<u{w}")).view(np.uint8).reshape(-1, w)
    return [np.ascontiguousarray(b[:, k]).tobytes() for k in range(w)]


def from_planes(planes: list[bytes], w: int, rows: int) -> np.ndarray:
    b = np.empty((rows, w), np.uint8)
    for k in range(w):
        b[:, k] = np.frombuffer(planes[k], np.uint8, count=rows)
    return b.view(np.dtype(f"<u{w}")).reshape(rows).astype(np.uint64)


def residual_streams(R: np.ndarray, w: int) -> list[bytes]:
    """Byte planes of each channel's zigzagged residual."""
    out = []
    for ch in range(R.shape[1]):
        out += to_planes(zigzag(R[:, ch], w), w)
    return out


def residual_from(streams: list[bytes], w: int, rows: int, c: int) -> np.ndarray:
    R = np.empty((rows, c), np.int64)
    for ch in range(c):
        R[:, ch] = unzigzag(from_planes(streams[ch * w:(ch + 1) * w], w, rows))
    return R
