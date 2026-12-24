"""The predictors. Each turns data into a small header and a list of byte streams, and back.

A predictor never has to be right: whatever it fails to predict goes into a residual stream, so
decoding is exact for any input. A better predictor only makes the streams more compressible.
"""

import math
import random
import zlib
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import native
from .container import (Reader, from_planes, is_signed, join_words, pack_ints, residual_from,
                        residual_streams, rows_of, split_words, to_planes, word_dtype, wrap_data,
                        wrap_signed)


@dataclass(frozen=True)
class Shape:
    """How to read data as words: w bytes a word, c channels a row, after o leading bytes."""
    w: int
    c: int
    o: int

    def __str__(self) -> str:
        return f"{8 * self.w}-bit x{self.c}" + (f" +{self.o}" if self.o else "")


@dataclass
class Analysis:
    shapes: list[Shape]          # the likeliest ways to read the data as words, best first
    byte_lags: list[int]         # strong periods of the bytes, such as a record or a row of pixels


class Predictor:
    id: int
    name: str
    family: str
    codes_itself = False  # True if the predictor brings its own entropy coder
    coded_streams: frozenset = frozenset()  # indices of streams that come out already coded

    def configs(self, data: bytes, an: Analysis) -> list:
        raise NotImplementedError

    def encode(self, data: bytes, cfg) -> tuple[bytes, list[bytes]] | None:
        raise NotImplementedError

    def decode(self, header: bytes, streams: list[bytes], n: int) -> bytes:
        raise NotImplementedError

    def describe(self, cfg) -> str:
        return str(cfg) if cfg is not None else ""


# ================================================================ statistical
class Identity(Predictor):
    id, name, family = 1, "identity", "statistical"

    def configs(self, data, an):
        return [None]

    def encode(self, data, cfg):
        return b"", [data]

    def decode(self, header, streams, n):
        return streams[0]


# ================================================================ re-encodings
class Dna(Predictor):
    """Rewrites every byte as four bases, A C G T, one byte each: the 'DNA' idea."""
    id, name, family = 2, "dna", "re-encoding"
    BASES = np.frombuffer(b"ACGT", np.uint8)

    def configs(self, data, an):
        return [None]

    def encode(self, data, cfg):
        b = np.frombuffer(data, np.uint8)
        pairs = np.stack([(b >> s) & 3 for s in (6, 4, 2, 0)], axis=1).reshape(-1)
        return b"", [self.BASES[pairs].tobytes()]

    def decode(self, header, streams, n):
        lookup = np.zeros(256, np.uint8)
        lookup[self.BASES] = np.arange(4, dtype=np.uint8)
        q = lookup[np.frombuffer(streams[0], np.uint8)].reshape(-1, 4)
        return ((q[:, 0] << 6) | (q[:, 1] << 4) | (q[:, 2] << 2) | q[:, 3]).astype(np.uint8).tobytes()


class Alphabet(Predictor):
    """Data that uses at most 16 distinct bytes, packed at 1, 2 or 4 bits a symbol."""
    id, name, family = 3, "alphabet", "re-encoding"

    def configs(self, data, an):
        k = len(np.unique(np.frombuffer(data, np.uint8))) if data else 0
        return [None] if 0 < k <= 16 else []

    def encode(self, data, cfg):
        b = np.frombuffer(data, np.uint8)
        table, codes = np.unique(b, return_inverse=True)
        bits = next(x for x in (1, 2, 4) if (1 << x) >= len(table))
        per = 8 // bits
        padded = np.zeros(-(-len(codes) // per) * per, np.uint8)
        padded[:len(codes)] = codes
        groups = padded.reshape(-1, per)
        packed = np.zeros(len(groups), np.uint8)
        for k in range(per):
            packed |= groups[:, k] << np.uint8(bits * (per - 1 - k))
        return pack_ints(bits, len(table)) + table.tobytes(), [packed.tobytes()]

    def decode(self, header, streams, n):
        r = Reader(header)
        bits, k = r.ints(2)
        table = np.frombuffer(r.bytes(k), np.uint8)
        per = 8 // bits
        packed = np.frombuffer(streams[0], np.uint8)
        codes = np.stack([(packed >> np.uint8(bits * (per - 1 - j))) & np.uint8((1 << bits) - 1)
                          for j in range(per)], axis=1).reshape(-1)[:n]
        return table[codes].tobytes()

    def describe(self, cfg):
        return "packed symbols"


class Bwt(Predictor):
    """The Burrows-Wheeler transform, which sorts each byte by what follows it, then optionally MTF."""
    id, name, family = 4, "bwt", "re-encoding"

    def configs(self, data, an):
        return [0, 1] if data else []

    @staticmethod
    def transform(data: bytes) -> tuple[bytes, int]:
        n = len(data)
        s = np.concatenate([np.frombuffer(data, np.uint8).astype(np.int64) + 1, [0]])
        N = n + 1
        rank, k = s.copy(), 1
        while True:
            key = rank * (N + 1) + np.roll(rank, -k)
            order = np.argsort(key, kind="stable")
            sk = key[order]
            rank = np.empty(N, np.int64)
            rank[order] = np.concatenate([[0], np.cumsum(sk[1:] != sk[:-1])])
            if rank[order[-1]] == N - 1:
                break
            k *= 2
        last = s[(order - 1) % N]
        sentinel = int(np.flatnonzero(last == 0)[0])
        return (last[last != 0] - 1).astype(np.uint8).tobytes(), sentinel

    def encode(self, data, cfg):
        last, sentinel = self.transform(data)
        return pack_ints(cfg, sentinel), [native.mtf_encode(last) if cfg else last]

    def decode(self, header, streams, n):
        mtf, sentinel = Reader(header).ints(2)
        last = native.mtf_decode(streams[0]) if mtf else streams[0]
        return native.ibwt(last, sentinel, sentinel)

    def describe(self, cfg):
        return "BWT + MTF" if cfg else "BWT"


class Records(Predictor):
    """Records split by one byte into fields by another, coded column by column.

    The separators come from the content: pairs of frequent bytes for which at least 90% of records
    hold the same number of fields. Those records go out one stream per column, each field ended by
    the record separator. The rest, and any bytes after the last separator, are kept whole.
    """
    id, name, family = 16, "records", "structure"

    def configs(self, data, an):
        sample = np.frombuffer(data[:1 << 16], np.uint8)
        freq = np.bincount(sample, minlength=256)
        frequent = [int(v) for v in np.argsort(-freq, kind="stable")[:16] if freq[v] >= 8]
        seen = {f: np.concatenate([[0], np.cumsum(sample == f)]) for f in frequent}
        found = []
        for r in np.flatnonzero(freq >= 8).tolist():  # any byte that occurs often enough can end records
            ends = np.flatnonzero(sample == r)
            for f in frequent:
                if f == r:
                    continue
                per = np.diff(seen[f][np.concatenate([[0], ends])])  # separators f in each record
                values, counts = np.unique(per, return_counts=True)
                k, share = int(values[counts.argmax()]), counts.max() / len(per)
                if k >= 1 and share >= 0.9:
                    found.append((share * math.log2(k + 2), r, f))
        return [(r, f) for _, r, f in sorted(found, reverse=True)[:3]]

    def encode(self, data, cfg):
        r, f = cfg
        R, F = bytes([r]), bytes([f])
        records = data.split(R)
        tail = records.pop()  # the bytes after the last record separator
        fields = [x.split(F) for x in records]
        if not fields:
            return None
        lengths, counts = np.unique([len(x) for x in fields], return_counts=True)
        k = int(lengths[counts.argmax()])
        regular = [x for x in fields if len(x) == k]
        odd = [i for i, x in enumerate(fields) if len(x) != k]
        columns = [b"".join(x[j] + R for x in regular) for j in range(k)]
        rest = b"".join(records[i] + R for i in odd) + tail
        gaps = np.diff(np.array([-1] + odd)) - 1
        return pack_ints(r, f, k, len(odd)), columns + [rest, pack_ints(*gaps.tolist())]

    def decode(self, header, streams, n):
        r, f, k, nodd = Reader(header).ints(4)
        R, F = bytes([r]), bytes([f])
        columns = [s.split(R)[:-1] for s in streams[:k]]
        pieces = streams[k].split(R, nodd)
        odd_records, tail = pieces[:nodd], pieces[nodd] if nodd < len(pieces) else b""
        gaps = Reader(streams[k + 1]).ints(nodd)
        nregular = len(columns[0])
        out, j, nxt, o = [], 0, 0, 0
        odd_at = set()
        pos = -1
        for g in gaps:
            pos += g + 1
            odd_at.add(pos)
        for i in range(nregular + nodd):
            if i in odd_at:
                out.append(odd_records[o])
                o += 1
            else:
                out.append(F.join(col[j] for col in columns))
                j += 1
        return b"".join(x + R for x in out) + tail

    def describe(self, cfg):
        return f"records split by {bytes([cfg[0]])!r}, fields by {bytes([cfg[1]])!r}"


class WordPredictor(Predictor):
    """A predictor over words. The leading and trailing bytes that are not whole rows go in stream 0."""
    max_w = 8

    def shapes(self, an: Analysis) -> list[Shape]:
        return [s for s in an.shapes if s.w <= self.max_w]

    def encode(self, data, cfg):
        shape = cfg[0]
        head, X, tail = split_words(data, shape.w, shape.c, shape.o)
        if len(X) < 16:
            return None
        out = self.encode_words(X, shape, cfg[1:])
        if out is None:
            return None
        header, streams = out
        return pack_ints(shape.w, shape.c, shape.o) + header, [head + tail] + streams

    def decode(self, header, streams, n):
        r = Reader(header)
        w, c, o = r.ints(3)
        shape = Shape(w, c, o)
        rows, _ = rows_of(n, w, c, o)
        X = self.decode_words(r, streams[1:], shape, rows)
        o = min(o, n)
        return join_words(streams[0][:o], X, streams[0][o:], w)

    def describe(self, cfg):
        return " ".join([str(cfg[0])] + [str(x) for x in cfg[1:]])


class Shuffle(WordPredictor):
    """Splits words into byte planes, with no prediction: Blosc's shuffle."""
    id, name, family = 5, "shuffle", "re-encoding"

    def configs(self, data, an):
        return [(s,) for s in self.shapes(an) if s.w > 1]

    def encode_words(self, X, shape, params):
        out = []
        for ch in range(shape.c):
            out += to_planes(X[:, ch].astype(word_dtype(shape.w)).view(word_dtype(shape.w, False)), shape.w)
        return b"", out

    def decode_words(self, r, streams, shape, rows):
        X = np.empty((rows, shape.c), np.int64)
        for ch in range(shape.c):
            u = from_planes(streams[ch * shape.w:(ch + 1) * shape.w], shape.w, rows)
            X[:, ch] = u.astype(word_dtype(shape.w, False)).view(word_dtype(shape.w)).astype(np.int64)
        return X


# ================================================================ local expressions
class Delta(WordPredictor):
    """Fixed polynomial predictors: order k predicts that the k-th difference is zero."""
    id, name, family = 6, "delta", "local polynomial"

    def configs(self, data, an):
        return [(s, k) for s in self.shapes(an) for k in (1, 2, 3)]

    def encode_words(self, X, shape, params):
        (k,) = params
        R = X
        for _ in range(k):
            R = np.diff(R, axis=0, prepend=np.zeros((1, shape.c), np.int64))
        return pack_ints(k), residual_streams(wrap_signed(R, 8 * shape.w), shape.w)

    def decode_words(self, r, streams, shape, rows):
        k = r.int()
        X = residual_from(streams, shape.w, rows, shape.c)
        for _ in range(k):
            X = wrap_signed(np.cumsum(X, axis=0), 8 * shape.w)
        return wrap_data(X, shape.w)

    def describe(self, cfg):
        return f"{cfg[0]}, order {cfg[1]}"


class Xor(WordPredictor):
    """XOR with the previous word, as Gorilla does for floating-point series."""
    id, name, family = 7, "xor", "local polynomial"

    def configs(self, data, an):
        return [(s,) for s in self.shapes(an) if s.w in (4, 8)]

    def encode_words(self, X, shape, params):
        U = X.astype(word_dtype(shape.w)).view(word_dtype(shape.w, False)).astype(np.uint64)
        R = U ^ np.concatenate([np.zeros((1, shape.c), np.uint64), U[:-1]])
        out = []
        for ch in range(shape.c):
            out += to_planes(R[:, ch], shape.w)
        return b"", out

    def decode_words(self, r, streams, shape, rows):
        X = np.empty((rows, shape.c), np.int64)
        for ch in range(shape.c):
            u = np.bitwise_xor.accumulate(from_planes(streams[ch * shape.w:(ch + 1) * shape.w], shape.w, rows))
            X[:, ch] = u.astype(word_dtype(shape.w, False)).view(word_dtype(shape.w)).astype(np.int64)
        return X


class Piecewise(WordPredictor):
    """A polynomial of degree d for every segment of B samples, like NeaTS, and the exact residual."""
    id, name, family = 17, "piecewise", "local polynomial"
    max_w = 4

    def configs(self, data, an):
        return [(s, B, d) for s in self.shapes(an) for B in (16, 64, 256) for d in (1, 2, 3)]

    @staticmethod
    def basis(B: int, d: int) -> np.ndarray:
        # Products, and no powers: a product is rounded the same on any machine, and pow() isn't.
        t = (np.arange(B, dtype=np.float64) - (B - 1) / 2) / B
        terms = [np.ones(B)]
        for _ in range(d):
            terms.append(terms[-1] * t)
        return np.stack(terms, axis=1)

    @staticmethod
    def evaluate(coef: np.ndarray, V: np.ndarray) -> np.ndarray:
        # Term by term, so that the sum is done in the same order everywhere.
        acc = np.zeros((coef.shape[0], V.shape[0]), np.float64)
        for j in range(V.shape[1]):
            acc += coef[:, j:j + 1].astype(np.float64) * V[:, j]
        return np.rint(acc).reshape(-1).astype(np.int64)

    def fit(self, x: np.ndarray, B: int, d: int) -> np.ndarray:
        m = len(x)
        full = m // B
        V = self.basis(B, d)
        coefs = []
        if full:
            sol = np.linalg.lstsq(V, x[:full * B].reshape(full, B).T.astype(np.float64), rcond=None)[0].T
            coefs.append(sol)
        if m - full * B:
            sol = np.linalg.lstsq(V[:m - full * B], x[full * B:].astype(np.float64), rcond=None)[0]
            coefs.append(sol[None, :])
        return np.concatenate(coefs).astype(np.float32)

    def predict(self, coef: np.ndarray, m: int, B: int, d: int) -> np.ndarray:
        full = m // B
        V = self.basis(B, d)
        parts = []
        if full:
            parts.append(self.evaluate(coef[:full], V))
        if m - full * B:
            parts.append(self.evaluate(coef[full:full + 1], V[:m - full * B]))
        return np.concatenate(parts)

    def encode_words(self, X, shape, params):
        B, d = params
        R = np.empty_like(X)
        coef_streams = []
        for ch in range(shape.c):
            coef = self.fit(X[:, ch], B, d)
            pred = self.predict(coef, len(X), B, d)
            R[:, ch] = wrap_signed(X[:, ch] - pred, 8 * shape.w)
            coef_streams.append(coef.tobytes())
        return pack_ints(B, d), residual_streams(R, shape.w) + coef_streams

    def decode_words(self, r, streams, shape, rows):
        B, d = r.ints(2)
        R = residual_from(streams, shape.w, rows, shape.c)
        X = np.empty_like(R)
        for ch in range(shape.c):
            coef = np.frombuffer(streams[shape.c * shape.w + ch], np.float32).reshape(-1, d + 1)
            X[:, ch] = wrap_data(R[:, ch] + self.predict(coef, rows, B, d), shape.w)
        return X

    def describe(self, cfg):
        return f"{cfg[0]}, degree {cfg[2]} every {cfg[1]}"


# ================================================================ waves and recurrences
class PiecewiseBefore(Piecewise):
    """What was packed before 2026-12-24, with pow(): decoded only, and right only where numpy rounds as it did then."""
    id = 8

    @staticmethod
    def basis(B: int, d: int) -> np.ndarray:
        t = (np.arange(B, dtype=np.float64) - (B - 1) / 2) / B
        return np.stack([t ** j for j in range(d + 1)], axis=1)


class Lpc(WordPredictor):
    """Linear prediction from the last p samples, refit every block: x[t] = sum a_j x[t-j] + r[t].

    A sum of k sinusoids obeys such a recurrence exactly with p = 2k, so this is Prony's method
    made adaptive. The coefficients are integers, so decoding is exact.
    """
    id, name, family = 9, "lpc", "wave / recurrence"
    max_w = 4
    BLOCK = 4096

    def configs(self, data, an):
        return [(s, p) for s in self.shapes(an) for p in (2, 8, 32)]

    def fit(self, x: np.ndarray, p: int):
        m, B = len(x), self.BLOCK
        nb = -(-m // B)
        A = sliding_window_view(np.concatenate([np.zeros(p, np.int64), x]), p)[:m, ::-1]
        coef = np.zeros((nb, p), np.int32)
        shift = np.zeros(nb, np.int8)
        pred = np.empty(m, np.int64)
        for b in range(nb):
            s, e = b * B, min(m, (b + 1) * B)
            sol = np.linalg.lstsq(A[s:e].astype(np.float64), x[s:e].astype(np.float64), rcond=None)[0]
            top = float(np.max(np.abs(sol))) if p else 0.0
            sh = 14 if top < 1 else max(0, 14 - math.ceil(math.log2(top + 1e-9)))
            q = np.clip(np.round(sol * (1 << sh)), -32768, 32767).astype(np.int64)
            coef[b], shift[b] = q, sh
            pred[s:e] = (A[s:e] @ q) >> sh
        return coef, shift, pred

    def encode_words(self, X, shape, params):
        (p,) = params
        R = np.empty_like(X)
        side = []
        for ch in range(shape.c):
            coef, shift, pred = self.fit(X[:, ch], p)
            R[:, ch] = wrap_signed(X[:, ch] - pred, 8 * shape.w)
            side += [coef.astype("<i2").tobytes(), shift.tobytes()]
        return pack_ints(p), residual_streams(R, shape.w) + side

    def decode_words(self, r, streams, shape, rows):
        p = r.int()
        R = residual_from(streams, shape.w, rows, shape.c)
        X = np.empty_like(R)
        base = shape.c * shape.w
        for ch in range(shape.c):
            coef = np.frombuffer(streams[base + 2 * ch], "<i2").astype(np.int32)
            shift = np.frombuffer(streams[base + 2 * ch + 1], np.int8)
            X[:, ch] = native.lpc_decode(R[:, ch], coef, shift, p, self.BLOCK, 8 * shape.w, is_signed(shape.w))
        return X

    def describe(self, cfg):
        return f"{cfg[0]}, order {cfg[1]}"


class Waves(WordPredictor):
    """One expression for the whole signal: a constant plus k sinusoids, fitted by Gauss-Newton."""
    id, name, family = 18, "waves", "wave / recurrence"
    max_w = 2
    each = 4  # numbers for each sinusoid: the cosine and the sine of its step, and the weights of both

    def configs(self, data, an):
        return [(s, k) for s in self.shapes(an) if s.w == 2 and s.c <= 2 for k in (1, 4, 16)]

    @staticmethod
    def turns(c: float, s: float, m: int) -> tuple[np.ndarray, np.ndarray]:
        """The cosines and sines of 0, 1, .. m - 1 steps, from those of one, by turning what there is so far.

        Only sums and products: they are rounded the same on any machine, and cos() and sin() are not.
        """
        C, S = np.empty(m), np.empty(m)
        C[:1], S[:1] = 1.0, 0.0
        c, s, n = float(c), float(s), 1
        while n < m:
            k = min(n, m - n)
            C[n:n + k] = C[:k] * c - S[:k] * s
            S[n:n + k] = C[:k] * s + S[:k] * c
            c, s = c * c - s * s, 2 * c * s
            n *= 2
        return C, S

    def curve(self, params: np.ndarray, m: int) -> np.ndarray:
        y = np.full(m, params[0])
        for i in range(1, len(params), self.each):
            c, s, a, b = params[i:i + 4]
            C, S = self.turns(c, s, m)
            y += a * C + b * S
        return y

    @staticmethod
    def sent(params: np.ndarray) -> np.ndarray:
        """The constant and each step, cosine weight and sine weight, as curve() wants them."""
        waves = params[1:].reshape(-1, 3)
        w = np.stack([np.cos(waves[:, 0]), np.sin(waves[:, 0]), waves[:, 1], waves[:, 2]], axis=1)
        return np.concatenate([params[:1], w.reshape(-1)])

    def fit(self, x: np.ndarray, k: int) -> np.ndarray:
        m = len(x)
        xf = x.astype(np.float64)
        spec = np.abs(np.fft.rfft(xf - xf.mean()))
        peaks = [i for i in np.argsort(-spec[1:-1]) + 1 if spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]]
        chosen: list[int] = []
        for i in peaks:
            if all(abs(i - j) > 2 for j in chosen):
                chosen.append(int(i))
            if len(chosen) == k:
                break
        omegas = []
        for i in chosen:
            a, b, c = spec[i - 1], spec[i], spec[i + 1]
            denom = a - 2 * b + c
            offset = 0.5 * (a - c) / denom if denom else 0.0
            omegas.append(2 * math.pi * (i + offset) / m)
        params = np.zeros(1 + 3 * len(omegas))
        params[0] = xf.mean()
        params[1::3] = omegas
        best, best_err = params.copy(), np.inf
        t_all = np.arange(m, dtype=np.float64)
        for it in range(10):
            q = len(omegas)
            cols = 1 + 2 * q + (q if it else 0)
            JtJ = np.zeros((cols, cols))
            Jtr = np.zeros(cols)
            err = 0.0
            for s in range(0, m, 1 << 16):
                t = t_all[s:s + (1 << 16)]
                J = [np.ones_like(t)]
                pred = np.full_like(t, params[0])
                dw = []
                for i in range(q):
                    omega, a, b = params[1 + 3 * i:4 + 3 * i]
                    co, si = np.cos(omega * t), np.sin(omega * t)
                    J += [co, si]
                    pred += a * co + b * si
                    dw.append((b * co - a * si) * t / m)
                if it:
                    J += dw
                J = np.stack(J, axis=1)
                res = xf[s:s + len(t)] - pred
                err += float(res @ res)
                JtJ += J.T @ J
                Jtr += J.T @ res
            if err < best_err:
                best, best_err = params.copy(), err
            elif it > 1:
                break
            step = np.linalg.lstsq(JtJ, Jtr, rcond=None)[0]
            params[0] += step[0]
            for i in range(q):
                params[2 + 3 * i] += step[1 + 2 * i]
                params[3 + 3 * i] += step[2 + 2 * i]
                if it:
                    params[1 + 3 * i] += step[1 + 2 * q + i] / m
        return best

    def encode_words(self, X, shape, params):
        (k,) = params
        R = np.empty_like(X)
        side = []
        for ch in range(shape.c):
            p = self.sent(self.fit(X[:, ch], k))
            R[:, ch] = wrap_signed(X[:, ch] - np.rint(self.curve(p, len(X))).astype(np.int64), 16)
            side.append(p.tobytes())
        return pack_ints(k), residual_streams(R, shape.w) + side

    def decode_words(self, r, streams, shape, rows):
        r.int()
        R = residual_from(streams, shape.w, rows, shape.c)
        X = np.empty_like(R)
        for ch in range(shape.c):
            p = np.frombuffer(streams[shape.c * shape.w + ch], np.float64)
            X[:, ch] = wrap_data(R[:, ch] + np.rint(self.curve(p, rows)).astype(np.int64), shape.w)
        return X

    def describe(self, cfg):
        return f"{cfg[0]}, {cfg[1]} sinusoids"


# ================================================================ two-dimensional structure
class WavesBefore(Waves):
    """What was packed before 2026-12-24, with cos() and sin(): decoded only, and right only where numpy rounds as it did then."""
    id = 10

    def curve(self, params: np.ndarray, m: int) -> np.ndarray:
        t = np.arange(m, dtype=np.float64)
        y = np.full(m, params[0])
        for i in range(1, len(params), 3):
            omega, a, b = params[i:i + 3]
            y += a * np.cos(omega * t) + b * np.sin(omega * t)
        return y


class Image(WordPredictor):
    """Rows of W samples, each predicted from its left, upper and upper-left neighbors (LOCO-I)."""
    id, name, family = 11, "image", "2-D structure"
    max_w = 4

    def configs(self, data, an):
        out = []
        for s in self.shapes(an):
            pixel = s.w * s.c
            widths = [lag // pixel for lag in an.byte_lags if lag % pixel == 0 and lag // pixel >= 4][:3]
            for W in widths:
                out.append((s, W, 0))
                if s.c in (3, 4) and s.w == 1:
                    out.append((s, W, 1))
        return out

    @staticmethod
    def predict(x: np.ndarray, W: int) -> np.ndarray:
        m = len(x)
        pred = np.zeros(m, np.int64)
        pred[1:min(W, m)] = x[:min(W, m) - 1]
        if m > W:
            i = np.arange(W, m)
            a, b, c = x[i - 1], x[i - W], x[i - W - 1]
            mx, mn = np.maximum(a, b), np.minimum(a, b)
            p = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
            first = i % W == 0
            p[first] = b[first]
            pred[W:] = p
        return pred

    def encode_words(self, X, shape, params):
        W, green = params
        X = X.copy()
        if green:
            X[:, 0] = wrap_data(X[:, 0] - X[:, 1], shape.w)
            X[:, 2] = wrap_data(X[:, 2] - X[:, 1], shape.w)
        R = np.empty_like(X)
        for ch in range(shape.c):
            R[:, ch] = wrap_signed(X[:, ch] - self.predict(X[:, ch], W), 8 * shape.w)
        return pack_ints(W, green), residual_streams(R, shape.w)

    def decode_words(self, r, streams, shape, rows):
        W, green = r.ints(2)
        R = residual_from(streams, shape.w, rows, shape.c)
        X = np.empty_like(R)
        for ch in range(shape.c):
            X[:, ch] = native.med_decode(R[:, ch], W, 8 * shape.w, is_signed(shape.w))
        if green:
            X[:, 0] = wrap_data(X[:, 0] + X[:, 1], shape.w)
            X[:, 2] = wrap_data(X[:, 2] + X[:, 1], shape.w)
        return X

    def describe(self, cfg):
        return f"{cfg[0]}, rows of {cfg[1]}" + (", minus green" if cfg[2] else "")


def signed_int(v: int) -> int:
    """Maps a signed integer to an unsigned one for pack_ints, small magnitudes first."""
    return 2 * v if v >= 0 else -2 * v - 1


def unsigned_int(u: int) -> int:
    return u // 2 if u % 2 == 0 else -(u + 1) // 2


class Grid(WordPredictor):
    """Rows of W pixels, coded by native.grid_encode: blended predictors and neighborhood contexts.

    Three channels or four can first go through a reversible color transform: 1 gives G, R-G, B-G,
    and 2 gives YCoCg-R. The predictor brings its own entropy coder, so its stream is stored as it is.
    """
    id, name, family = 15, "grid", "2-D structure"
    max_w = 4
    codes_itself = True
    coded_streams = frozenset({1})  # stream 0 is the leading and trailing bytes, 2 and 3 the weights

    BLOCKS = (16384, 65536)  # pixels a set of least-squares weights covers; the encoder tries each

    def configs(self, data, an):
        layouts = []
        for cfg in BY_ID[11].configs(data, an):
            if cfg[2]:
                continue
            shape, W = cfg[0], cfg[1]
            for rct in ((0, 1, 2) if shape.c in (3, 4) and shape.w == 1 else (0,)):
                layouts.append((shape, W, rct))
        # A layout without its start offset, which only matters at the beginning of the data.
        def key(layout):
            shape, W, rct = layout
            return Shape(shape.w, shape.c, shape.o % shape.w), W, rct

        keys = list(dict.fromkeys(key(layout) for layout in layouts))
        if len(keys) > 2:
            # Rank on a sample from the middle, where a header is unlikely, then try the best two
            # with each start found for them and each block size.
            start = max(0, len(data) // 2 - (1 << 17)) // 64 * 64
            probe = data[start:start + (1 << 18)]
            scored = []
            for k in keys:
                enc = self.encode(probe, (*k, self.BLOCKS[0]))
                if enc is not None:
                    scored.append((len(enc[0]) + sum(map(len, enc[1])), len(scored), k))
            best = {k for *_, k in sorted(scored, key=lambda t: t[:2])[:2]}
            layouts = [layout for layout in layouts if key(layout) in best]
        return [(*layout, block) for layout in layouts for block in self.BLOCKS]

    @staticmethod
    def forward(X: np.ndarray, rct: int) -> np.ndarray:
        if rct == 0:
            return X
        X = X.copy()
        R, G, B = X[:, 0].copy(), X[:, 1].copy(), X[:, 2].copy()
        if rct == 1:
            X[:, 0], X[:, 1], X[:, 2] = G, R - G, B - G
        else:
            co = R - B
            t = B + (co >> 1)
            cg = G - t
            X[:, 0], X[:, 1], X[:, 2] = t + (cg >> 1), co, cg
        return X

    @staticmethod
    def inverse(X: np.ndarray, rct: int) -> np.ndarray:
        if rct == 0:
            return X
        X = X.copy()
        a, b, c = X[:, 0].copy(), X[:, 1].copy(), X[:, 2].copy()
        if rct == 1:
            X[:, 0], X[:, 1], X[:, 2] = b + a, a, c + a
        else:
            t = a - (c >> 1)
            G = c + t
            B = t - (b >> 1)
            X[:, 0], X[:, 1], X[:, 2] = B + b, G, B
        return X

    # The same causal neighbors, in the same order, as g_off in native/coder.c.
    OFFSETS = [(0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2), (-2, 0), (-1, -2), (-1, 2), (-2, -1), (-2, 1),
               (0, -3), (-2, -2), (-2, 2), (-3, 0), (0, -4), (-1, -3), (-1, 3), (-3, -1), (-3, 1), (-2, -3),
               (-2, 3), (-3, -2), (-3, 2), (-4, 0)]
    TERMS = len(OFFSETS) + 3

    def fit(self, Y: np.ndarray, W: int, C: int, brows: int) -> tuple[np.ndarray, np.ndarray]:
        """Least-squares weights for each block of rows and channel, quantized to integers."""
        m = len(Y)
        rows = -(-m // W)
        padded = np.zeros((rows * W, C), np.int64)
        padded[:m] = Y
        padded[m:] = Y[-1] if m else 0
        planes = padded.reshape(rows, W, C)
        nblocks = -(-rows // brows)
        coef = np.zeros((nblocks, C, self.TERMS), np.int32)
        csh = np.zeros((nblocks, C), np.int8)
        for k in range(C):
            P = np.pad(planes[:, :, k], 4, mode="edge")
            terms = [P[4 + dy:4 + dy + rows, 4 + dx:4 + dx + W] for dy, dx in self.OFFSETS]
            if k > 0:
                Q = np.pad(planes[:, :, k - 1], 3, mode="edge")
                terms += [Q[3:3 + rows, 3:3 + W], Q[3:3 + rows, 2:2 + W], Q[2:2 + rows, 3:3 + W]]
            for b in range(nblocks):
                r0, r1 = b * brows, min(rows, (b + 1) * brows)
                A = np.stack([t[r0:r1].ravel() for t in terms], axis=1).astype(np.float64)
                y = planes[r0:r1, :, k].ravel().astype(np.float64)
                sol = np.linalg.lstsq(A, y, rcond=None)[0]
                top = float(np.max(np.abs(sol)))
                sh = 14 if top < 1 else max(0, 14 - math.ceil(math.log2(top + 1e-9)))
                coef[b, k, :len(sol)] = np.clip(np.round(sol * (1 << sh)), -32768, 32767)
                csh[b, k] = sh
        return coef, csh

    def encode_words(self, X, shape, params):
        W, rct, block = params
        Y = self.forward(X, rct)
        lo, hi = int(Y.min()), int(Y.max())
        # Measure activity at about 12 bits of the range that most samples use, so that a few
        # outliers, such as a header read as pixels, do not coarsen it.
        q = np.quantile(Y, [0.001, 0.999])
        shift = max(0, int(q[1] - q[0]).bit_length() - 12)
        brows = max(1, -(-block // W))
        coef, csh = self.fit(Y, W, shape.c, brows)
        out = native.grid_encode(Y.reshape(-1), W, shape.c, lo, hi, shift, coef, csh, brows)
        if out is None:
            return None
        header = pack_ints(W, rct, signed_int(lo), signed_int(hi), shift, brows)
        return header, [out, coef.astype("<i2").tobytes(), csh.tobytes()]

    def decode_words(self, r, streams, shape, rows):
        W, rct, lo, hi, shift, brows = r.ints(6)
        lo, hi = unsigned_int(lo), unsigned_int(hi)
        coef = np.frombuffer(streams[1], "<i2").astype(np.int32)
        csh = np.frombuffer(streams[2], np.int8)
        y = native.grid_decode(streams[0], rows * shape.c, W, shape.c, lo, hi, shift, coef, csh, brows)
        return self.inverse(y.reshape(rows, shape.c), rct)

    def describe(self, cfg):
        return f"{cfg[0]}, rows of {cfg[1]}" + ["", ", G R-G B-G", ", YCoCg"][cfg[2]] + f", weights per {cfg[3]} px"


# ================================================================ generators
def berlekamp_massey(bits: np.ndarray) -> tuple[int, int]:
    """The shortest linear recurrence over GF(2) that generates the bits, as (length, polynomial)."""
    C = B = 1
    L, m, R = 0, 1, 0
    for i, s in enumerate(bits.tolist()):
        R = (R << 1) | s
        if (C & R).bit_count() & 1:
            T = C
            C ^= B << m
            if 2 * L <= i:
                L, B, m = i + 1 - L, T, 1
            else:
                m += 1
        else:
            m += 1
    return L, C


class Lfsr(Predictor):
    """A linear recurrence over the bits, found by Berlekamp-Massey from the first 16,384 bits."""
    id, name, family = 12, "lfsr", "generator"
    PROBE = 16384

    def configs(self, data, an):
        bits = np.unpackbits(np.frombuffer(data[:self.PROBE // 8], np.uint8), bitorder="little")
        if len(bits) < 256:
            return []
        L, C = berlekamp_massey(bits)
        return [(L, C)] if L <= len(bits) // 8 else []

    def encode(self, data, cfg):
        L, C = cfg
        bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
        taps = [j for j in range(1, L + 1) if (C >> j) & 1]
        made = native.lfsr_generate(bits[:L], taps, len(bits))
        residual = np.packbits(bits ^ made, bitorder="little").tobytes()
        seed = np.packbits(bits[:L], bitorder="little").tobytes()
        return pack_ints(L, len(taps), *taps), [seed, residual]

    def decode(self, header, streams, n):
        r = Reader(header)
        L, count = r.ints(2)
        taps = r.ints(count)
        seed = np.unpackbits(np.frombuffer(streams[0], np.uint8), bitorder="little")[:L]
        made = native.lfsr_generate(seed, taps, 8 * n)
        residual = np.unpackbits(np.frombuffer(streams[1], np.uint8), bitorder="little")[:8 * n]
        return np.packbits(made ^ residual, bitorder="little").tobytes()

    def describe(self, cfg):
        return f"recurrence of length {cfg[0]}"


def untemper(y: np.ndarray) -> np.ndarray:
    """Inverts MT19937's output tempering, which gives back its internal state."""
    y = y.astype(np.uint64)
    y ^= y >> np.uint64(18)
    y ^= (y << np.uint64(15)) & np.uint64(0xEFC60000)
    r = y.copy()
    for _ in range(5):
        r = y ^ ((r << np.uint64(7)) & np.uint64(0x9D2C5680))
    y = r & np.uint64(0xFFFFFFFF)
    r = y.copy()
    for _ in range(3):
        r = y ^ (r >> np.uint64(11))
    return r & np.uint64(0xFFFFFFFF)


class Mt19937(Predictor):
    """The Mersenne Twister: 624 outputs give its whole state, and so every later output."""
    id, name, family = 13, "mt19937", "generator"
    STATE = 624

    def predict(self, state: np.ndarray, count: int) -> bytes:
        rng = random.Random()
        rng.setstate((3, tuple(int(v) for v in state) + (self.STATE,), None))
        return rng.randbytes(4 * count)

    def configs(self, data, an):
        words = np.frombuffer(data, "<u4", count=len(data) // 4)
        if len(words) < 2 * self.STATE:
            return []
        guess = np.frombuffer(self.predict(untemper(words[:self.STATE]), 64), "<u4")
        return [None] if np.count_nonzero(guess == words[self.STATE:self.STATE + 64]) >= 32 else []

    def encode(self, data, cfg):
        count = len(data) // 4
        words = np.frombuffer(data, "<u4", count=count)
        made = np.frombuffer(self.predict(untemper(words[:self.STATE]), count - self.STATE), "<u4")
        residual = (words[self.STATE:] ^ made).tobytes()
        return b"", [data[:4 * self.STATE], residual, data[4 * count:]]

    def decode(self, header, streams, n):
        count = n // 4
        state = untemper(np.frombuffer(streams[0], "<u4"))
        made = np.frombuffer(self.predict(state, count - self.STATE), "<u4")
        rest = (np.frombuffer(streams[1], "<u4") ^ made).tobytes()
        return streams[0] + rest + streams[2]

    def describe(self, cfg):
        return "state from 624 outputs"


class Lcg32(Predictor):
    """A 32-bit linear congruential generator, x' = a x + c mod 2^32, solved from three outputs."""
    id, name, family = 14, "lcg", "generator"

    @staticmethod
    def run(x0: int, a: int, c: int, count: int) -> np.ndarray:
        out = np.empty(count, np.uint32)
        x = x0
        for i in range(count):
            out[i] = x
            x = (a * x + c) & 0xFFFFFFFF
        return out

    def configs(self, data, an):
        words = np.frombuffer(data, "<u4", count=len(data) // 4).astype(np.int64)
        if len(words) < 64:
            return []
        d0 = int(words[1] - words[0]) & 0xFFFFFFFF
        d1 = int(words[2] - words[1]) & 0xFFFFFFFF
        if d0 % 2 == 0:
            return []
        a = d1 * pow(d0, -1, 1 << 32) & 0xFFFFFFFF
        c = (int(words[1]) - a * int(words[0])) & 0xFFFFFFFF
        made = self.run(int(words[0]), a, c, 64)
        return [(a, c)] if np.count_nonzero(made == words[:64]) >= 60 else []

    def encode(self, data, cfg):
        a, c = cfg
        count = len(data) // 4
        words = np.frombuffer(data, "<u4", count=count)
        residual = (words ^ self.run(int(words[0]), a, c, count))[1:].tobytes()
        return pack_ints(a, c), [data[:4], residual, data[4 * count:]]

    def decode(self, header, streams, n):
        a, c = Reader(header).ints(2)
        count = n // 4
        made = self.run(int.from_bytes(streams[0], "little"), a, c, count)
        words = made[1:] ^ np.frombuffer(streams[1], "<u4")
        return streams[0] + words.tobytes() + streams[2]

    def describe(self, cfg):
        return f"a={cfg[0]}, c={cfg[1]}"


PREDICTORS: list[Predictor] = [Identity(), Dna(), Alphabet(), Bwt(), Records(), Shuffle(), Delta(), Xor(), Piecewise(),
                       Lpc(), Waves(), Image(), Grid(), Lfsr(), Mt19937(), Lcg32()]
BY_ID = {m.id: m for m in [*PREDICTORS, PiecewiseBefore(), WavesBefore()]}


# ================================================================ analysis
def byte_lags(data: bytes, count: int = 8, longest: int = 16384) -> list[int]:
    """The strongest periods of the bytes, by autocorrelation."""
    if len(data) < 64:
        return []
    x = np.frombuffer(data, np.uint8).astype(np.float64)
    x -= x.mean()
    size = 1 << (2 * len(x) - 1).bit_length()
    f = np.fft.rfft(x, size)
    ac = np.fft.irfft(f * np.conj(f), size)[:min(longest, len(x) // 2) + 2]
    if ac[0] <= 0:
        return []
    lags = [l for l in range(2, len(ac) - 1) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > 0]
    return sorted(lags, key=lambda l: -ac[l])[:count]


def body_start(data: bytes, shape: Shape, limit: int = 1 << 18) -> int:
    """Where data that fits the shape begins, after leading bytes that don't fit it, or 0 if none.

    A row costs about the bit length of its first difference. A leading byte costs about 3 bits,
    which is what the context-mixing coder spends on a header. The start minimizes the total.
    """
    _, X, _ = split_words(data[:limit], shape.w, shape.c, shape.o)
    if len(X) < 256:
        return 0
    d = np.abs(np.diff(X, axis=0, prepend=X[:1]).astype(np.float64))
    cost = (np.log2(1 + d) + 1).sum(axis=1)  # bits for each row
    per_row = 3 * shape.w * shape.c
    gain = np.concatenate([[0], np.cumsum(cost - per_row)])  # bits saved by leaving rows [0, j) out
    j = int(np.argmax(gain[:len(X) - 128]))
    after = cost[j:j + 128].mean()
    if j < 4 or gain[j] < 8 * 256 or after > 0.75 * per_row:
        return 0
    # Leading bytes can end in a run that is cheap either way, such as zeros, and then more of the
    # header. Move past rows far outside what the body does, while they come close together.
    top = d.max(axis=1)
    outlier = 8 * np.quantile(top[len(top) // 2:], 0.99) + 16
    for row in np.flatnonzero(top[j:] > outlier) + j:
        if row - j > 1024:
            break
        j = int(row) + 1
    return shape.o + j * shape.w * shape.c


def analyze(data: bytes, keep: int = 4, sample: int = 1 << 18) -> Analysis:
    """Finds how to read the data as words by trying many shapes on a sample with a cheap coder."""
    lags = byte_lags(data)
    strides = sorted({1, 2, 3, 4, 6, 8, 12, 16, *lags})
    shapes = {Shape(w, s // w, o) for s in strides for w in (1, 2, 4, 8)
              if s % w == 0 and s // w <= 64 for o in range(w)}
    probe = data[:sample]
    scored = []
    delta = BY_ID[6]
    for shape in shapes:
        out = delta.encode(probe, (shape, 1))
        if out is not None:
            scored.append((sum(len(zlib.compress(s, 1)) for s in out[1]), shape.w * shape.c, shape.w, shape))
    scored.sort(key=lambda x: x[:3])
    found = []
    for *_, shape in scored[:keep]:
        found.append(shape)
        # The same shape after a header, if the data only starts to fit it later.
        start = body_start(data, shape)
        if start:
            found.append(Shape(shape.w, shape.c, start))
    return Analysis(shapes=found, byte_lags=lags)
