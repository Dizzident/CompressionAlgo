"""Makes the word lists of words.h, each from a folder of plain texts.

    uv run --with numpy python -I make_words.py FOLDER PROSE > words_prose.h
    uv run --with numpy python -I make_words.py FOLDER TECH > words_tech.h

Words are grouped by the words that stand beside them, so that a group is roughly a part of speech. The first byte of a
word's code is its group. PROSE is from 67 books of Project Gutenberg, none of them in the benchmark or by Dickens.
TECH is from the manuals, documentation and C headers of a Linux system, without those of projects in the benchmark.
"""
import glob
import re
import sys
from collections import Counter

import numpy as np

ONES, K = 8, 108
REAL = b"be bad add dead bed face fact fed feed beef cab dad deaf fade ad".split()   # the rest is mostly hexadecimal


def learn(folder: str) -> tuple[list[bytes], list[list[bytes]]]:
    share, books, texts = Counter(), Counter(), []
    for path in sorted(glob.glob(folder + "/*.txt")):
        text = open(path, "rb").read()
        if b"*** START" in text:
            text = text[text.find(b"*** START"):text.find(b"*** END")]
        tokens = [w.lower() if w[:1].isupper() and (len(w) == 1 or w[1:].islower()) else w
                  for w in re.findall(rb'[A-Za-z]+|[.,;:!?"]', text)]
        texts.append(tokens)
        for w, k in Counter(tokens).items():
            share[w] += k / len(tokens)
            books[w] += 1
    words = sorted((w for w in share if 2 <= len(w) < 24 and w.islower() and books[w] >= 2
                    and not (len(w) < 5 and set(w) <= set(b"abcdef") and w not in REAL)),
                   key=lambda w: (-share[w] * (len(w) - 1), w))
    two = words[ONES:ONES + K * K]
    assert len(two) == K * K
    index = {w: i for i, w in enumerate(two)}
    beside = {w: i for i, (w, _) in enumerate(share.most_common(250))}
    seen = np.zeros((len(two), 500), np.float32)
    for tokens in texts:
        for before, w, after in zip(tokens, tokens[1:], tokens[2:]):
            j = index.get(w)
            if j is not None:
                if before in beside:
                    seen[j, beside[before]] += 1
                if after in beside:
                    seen[j, 250 + beside[after]] += 1
    p = np.sqrt((seen + 8 * seen.sum(0) / seen.sum()) / (seen.sum(1, keepdims=True) + 8))
    u, s, _ = np.linalg.svd(p - p.mean(0), full_matrices=False)
    y = u[:, :30] * s[:30]

    def split(ix: np.ndarray, parts: int) -> list[np.ndarray]:
        """Equal groups, cut again and again across the direction in which the words differ most."""
        if parts == 1:
            return [ix]
        q = next(q for q in (2, 3, 5, 7) if parts % q == 0)
        _, _, vt = np.linalg.svd(y[ix] - y[ix].mean(0), full_matrices=False)
        order = ix[np.argsort((y[ix] - y[ix].mean(0)) @ vt[0], kind="stable")]
        return [g for half in np.array_split(order, q) for g in split(half, parts // q)]

    return words[:ONES], [[two[i] for i in sorted(g)] for g in split(np.arange(len(two)), K)]


ones, groups = learn(sys.argv[1])
print("// Made by make_words.py: words with codes of one byte, then the groups of words with codes of two.")
print(f"static const char WORDS_{sys.argv[2]}[] =")
for g in [ones, *groups]:
    print('    "' + b" ".join(g).decode() + ' "')
print("    ;")
