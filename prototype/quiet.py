"""Speeds count only from runs in which other programs left the processor alone."""

import os
import sys
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")


def ticks() -> tuple[int, int]:
    """How long the processor's threads worked so far, and how long there was."""
    v = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    return sum(v) - v[3] - v[4], sum(v)         # neither idle nor waiting for a disk


def ours() -> float:
    """What this program and those that it has started and waited for took of it."""
    return sum(os.times()[:4]) * os.sysconf("SC_CLK_TCK")


def undisturbed(run: Callable[[], T], tries: int = 200, most: float = 6) -> tuple[T, float]:
    """What `run` returns, from a run that others hardly disturbed, and how much of the processor they used meanwhile, in percent: `most`, if it goes well. After so many tries, the least disturbed one counts."""
    best: tuple[T, float] | None = None
    for i in range(tries):
        (busy, all_), mine = ticks(), ours()
        result = run()
        (busy2, all2), mine2 = ticks(), ours()
        others = max(0.0, 100 * (busy2 - busy - (mine2 - mine)) / max(1, all2 - all_))
        if best is None or others < best[1]:
            best = result, others
        if others <= most:
            break
        if i % 20 == 0:
            print(f"others use {others:.0f}% of the processor, so that's done again", file=sys.stderr, flush=True)
        time.sleep(3)
    assert best
    return best
