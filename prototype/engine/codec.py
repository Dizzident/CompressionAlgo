"""The container, the back ends, and the search that picks a predictor for each input.

A compressed blob is:
    uvarint n, byte predictor id, uvarint header length, header,
    uvarint stream count, and for each stream: byte back end, uvarint raw length,
    uvarint payload length, payload.
Every byte of it counts in the sizes we report.

What `compress` returns also has 128 added to its first byte, and at its end the data's CRC-32, highest
byte first. `decompress` refuses data that doesn't match it, and still reads blobs without one.
"""

import zlib
from dataclasses import dataclass, field

from . import native
from .container import Reader, uvarint
from .predictors import BY_ID, PREDICTORS, Analysis, Predictor, analyze

STORE, DEFLATE, CM = 0, 1, 2
BACKEND_NAMES = {STORE: "store", DEFLATE: "deflate", CM: "cm"}
ALL_BACKENDS = (STORE, DEFLATE, CM)
IDENTITY = 1  # the identity predictor's id
STORED = 0    # a first byte that no predictor has: the rest of the blob is the data, stored as it is
CHECKED = 128 # added to the first byte if a checksum of the data ends the blob
ZIP_BACKENDS = (STORE, DEFLATE)


def deflate(data: bytes) -> bytes:
    # Level 9 with zlib's default memory level, as zip uses. Raw deflate: the container has lengths.
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(data) + c.flush()


def inflate(payload: bytes) -> bytes:
    return zlib.decompress(payload, -15)


def code_stream(data: bytes, backend: int) -> bytes | None:
    if backend == STORE:
        return data
    if backend == DEFLATE:
        return deflate(data)
    return native.cm_encode(data)


def decode_stream(backend: int, payload: bytes, n: int) -> bytes:
    if backend == STORE:
        return payload
    if backend == DEFLATE:
        return inflate(payload)
    return native.cm_decode(payload, n)


@dataclass
class Candidate:
    """A predictor with one configuration, and its streams coded by every back end."""
    predictor: Predictor
    cfg: object
    header: bytes
    streams: list[bytes]
    coded: list[dict[int, bytes]] = field(default_factory=list)

    def code(self, backends) -> None:
        for i, s in enumerate(self.streams):
            if i == len(self.coded):
                self.coded.append({})
            for b in self.allowed(i, backends):
                if b not in self.coded[i]:
                    out = code_stream(s, b)
                    if out is not None:
                        self.coded[i][b] = out

    def blob(self, n: int, backends) -> bytes:
        parts = [bytes([self.predictor.id]), uvarint(n), uvarint(len(self.header)), self.header,
                 uvarint(len(self.streams))]
        chosen = []
        for i, s in enumerate(self.streams):
            b, payload = min(((b, p) for b, p in self.coded[i].items() if b in self.allowed(i, backends)),
                             key=lambda x: len(x[1]))
            chosen.append(b)
            parts += [bytes([b]), uvarint(len(s)), uvarint(len(payload)), payload]
        if self.predictor.id == IDENTITY and chosen == [STORE]:
            # Data that nothing shrinks: one byte that says so, then the data as it is.
            return bytes([STORED]) + self.streams[0]
        return b"".join(parts)

    def backends_used(self, backends) -> set[str]:
        return {BACKEND_NAMES[min(((b, p) for b, p in c.items() if b in self.allowed(i, backends)),
                                  key=lambda x: len(x[1]))[0]]
                for i, c in enumerate(self.coded)}

    def allowed(self, i: int, backends) -> tuple:
        # A stream that the predictor already coded is only stored.
        return (STORE,) if i in self.predictor.coded_streams else tuple(backends)


def proxy_size(streams: list[bytes]) -> int:
    return sum(len(zlib.compress(s, 1)) for s in streams)


def candidates(data: bytes, predictors: list[Predictor] = PREDICTORS, keep: int = 2,
               an: Analysis | None = None) -> dict[str, list[Candidate]]:
    """For each predictor, its best `keep` configurations by a cheap proxy, not yet coded."""
    an = an or analyze(data)
    out: dict[str, list[Candidate]] = {}
    for predictor in predictors:
        scored = []
        for cfg in predictor.configs(data, an):
            enc = predictor.encode(data, cfg)
            if enc is None:
                continue
            header, streams = enc
            scored.append((proxy_size(streams) + len(header), len(scored), Candidate(predictor, cfg, header, streams)))
        scored.sort(key=lambda x: x[:2])
        if scored:
            out[predictor.name] = [c for *_, c in scored[:keep]]
    return out


def compress(data: bytes, backends=ALL_BACKENDS, predictors: list[Predictor] = PREDICTORS) -> bytes:
    best = None
    for group in candidates(data, predictors).values():
        for cand in group:
            cand.code(backends)
            blob = cand.blob(len(data), backends)
            if best is None or len(blob) < len(best):
                best = blob
    return sealed(best, data)


def sealed(blob: bytes, data: bytes) -> bytes:
    return bytes([blob[0] | CHECKED]) + blob[1:] + zlib.crc32(data).to_bytes(4, "big")


def decompress(blob: bytes) -> bytes:
    """What `compress` packed. Without the mark of a checksum it is refused: that is one bit, and if it were damaged, nothing would be checked."""
    if not blob[0] & CHECKED:
        raise ValueError("there is no checksum")
    out = opened(bytes([blob[0] & ~CHECKED]) + blob[1:-4])
    if zlib.crc32(out).to_bytes(4, "big") != blob[-4:]:
        raise ValueError("the data doesn't match its checksum")
    return out


def opened(blob: bytes) -> bytes:
    """What a candidate's blob holds, before `sealed` has given it a checksum."""
    if blob[0] == STORED:
        return blob[1:]
    r = Reader(blob, 1)
    predictor = BY_ID[blob[0]]
    n = r.int()
    header = r.bytes(r.int())
    streams = []
    for _ in range(r.int()):
        backend = r.bytes(1)[0]
        raw = r.int()
        streams.append(decode_stream(backend, r.bytes(r.int()), raw))
    out = predictor.decode(header, streams, n)
    if len(out) != n:
        raise ValueError(f"{predictor.name} decoded {len(out)} bytes, not {n}")
    return out
