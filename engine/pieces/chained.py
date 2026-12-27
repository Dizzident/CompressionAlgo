"""Made-up records that say how long they are, and what path 10's sources need so that a trial can make more of them."""

import math
import struct

from pieces import once


def chained(r):
    """Records of a few kinds: strings, counters, numbers on a hidden step, words that come again, and bytes that another column decides."""
    before, wide, order, up = r.randrange(1, 5), r.randrange(1, 4), r.choice(["little", "big"]), r.choice([1, 1, 2, 4, 8])
    less, kinds, fields = before + wide if r.random() < 0.7 else r.randrange(before + wide + 1), [r.randrange(256) for _ in range(r.choice([1, 1, 2, 4]))], []
    for _ in range(r.randrange(1, 8)):
        names = [bytes(r.choices(b"etaoinshr_./", k=r.randrange(1, 12))) for _ in range(r.choice([3, 40, 700]))]
        size = r.choice([2, 2, 4, 6])
        words = [r.randbytes(size) for _ in range(r.choice([2, 6, 201]))]
        fields.append((r.choice(["string", "string", "count", "step", "word", "word", "decided", "noise", "slow"]), names, words, r.uniform(9, 90000), r.randrange(1 << 20)))
    lacks = {k: r.randrange(3) for k in kinds[1:]}
    out, counts, slow, about = [], [0] * len(fields), [0] * len(fields), r.random() * 0.02
    for i in range(r.randrange(256, 256 + int(2 ** r.uniform(3, 11)))):
        if r.random() < about:  # not built like the others
            n = r.randrange(40)
            rec = r.randbytes(before) + n.to_bytes(wide, order) + r.randbytes(n)
            out.append(rec + bytes(-len(rec) % up))
            continue
        kind = kinds[int(len(kinds) * r.random() ** 2)]
        pick = r.randrange(1 << 30)
        body = b""
        for k, (what, names, words, step, base) in enumerate(fields):
            if what == "string":
                s = names[int(len(names) * r.random() ** 2)]
                body += bytes([len(s)]) + s
            elif what == "count":
                counts[k] += r.choice([1, 1, 1, 2, 300])
                body += struct.pack("<I", counts[k] & 0xFFFFFFFF)
            elif what == "step":
                body += struct.pack("<I", math.floor(base + step * r.randrange(1 << 14)) + (r.random() < 0.01) & 0xFFFFFFFF)
            elif what == "word":
                body += words[pick % len(words)]
            elif what == "decided":
                body += words[pick % len(words) // 2]
            elif what == "noise":
                body += r.randbytes(3)
            else:
                slow[k] = slow[k] if r.random() < 0.9 else r.randrange(256)
                body += bytes([slow[k], 7])
        front = bytes([kind]) + bytes([i & 255, 0, 1][: before - 1])
        body = body[lacks.get(kind, 0) :]
        n = before + wide + len(body) + lacks.get(kind, 0) - less
        if n >= 256**wide:
            n, body = 5, b"12345"
        rec = front + n.to_bytes(wide, order) + body
        out.append(rec + bytes(-len(rec) % up))
    return b"".join(out) + r.randbytes(r.choice([0, 0, 7]))


def chain_changed(text, chain):
    """fast.c with this chain.h in it. It looks for shorter chains, leaves the parts as they are if it is told to, and takes any key columns, see chained.h."""
    chain = once(chain, "n < 16384 ? 0 : ch_find(", "n < 1024 ? 0 : ch_find(")
    chain = once(chain, "        if (!c->dec) key = ch_key(t, g, m, with);\n", "        if (!c->dec) key = g_chain == 2 ? chain_with(t, g, with) : ch_key(t, g, m, with);\n")
    chain = once(chain, "        if (pass) for (int b = 9, v = *lagp,", "        if (pass && g_chain == 2) *lagp = chain_lag();\n        if (pass) for (int b = 9, v = *lagp,")
    chain = once(chain, "    const int64_t was = g_held;\n    put_u64(out, n);\n", "    if (g_chain) { g_blob_at = out->n; put(&g_blobs[g_blob++], p, n); return; }\n    const int64_t was = g_held;\n    put_u64(out, n);\n")
    chain = once(chain, "static float CH_LOG[", 'static int g_chain, g_blob;            // 1: the parts are kept apart, 2: and any key\nstatic int64_t g_blob_at;\nstatic Buf g_blobs[3];\nstatic int chain_with(const ChTable *t, const ChGram *g, uint8_t *with), chain_lag(void);\nstatic float CH_LOG[')
    return once(text, '#include "chain.h"\n', chain.replace("#pragma once\n", ""))
