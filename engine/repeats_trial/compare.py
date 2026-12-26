"""compare.py FROM TO COUNT: tests engine/repeats against repeats_decode of prototype/fast/repeats.h.
What is compared, and the settings: see engine/pieces/pieces.py."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import compare  # noqa: E402

compare("repeats")
