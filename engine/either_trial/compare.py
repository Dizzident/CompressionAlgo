"""compare.py FROM TO COUNT: tests engine/either, and with it the crates that it uses, against bwt_decode of prototype/fast/fast.c.
What is compared, and the settings: see engine/pieces/pieces.py."""

import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import compare, unsort_checked  # noqa: E402

compare("either", unsort_checked)
