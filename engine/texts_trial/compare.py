"""compare.py FROM TO COUNT: tests engine/differences, engine/words, engine/wraps, engine/decimals and engine/counters against paths 9, 11, 13, 21
and 33 of prototype/fast/fast.c, with path 0 within. What is compared, and the settings: see engine/pieces/pieces.py."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import compare, once  # noqa: E402


def one_within(text):
    """fast.c, but within these paths it knows only path 0."""
    return once(text, "    must(depth < IN_EDGE || path == PATH_STORE || path == PATH_BWT);",
                "    must(path == PATH_STORE || (g_deep < 2 && (path == PATH_DIFF || path == PATH_WORDS || path == PATH_WRAP || path == PATH_DECIMALS || path == PATH_COUNTERS)));")


compare("texts", one_within)
