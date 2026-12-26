"""compare.py FROM TO COUNT: tests engine/columns against cm_decode of prototype/fast/fast.c, that is path 6.
What is compared, and the settings: see engine/pieces/pieces.py."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import compare  # noqa: E402

compare("columns")
