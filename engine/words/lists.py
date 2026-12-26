"""lists.py: writes src/prose.rt and src/technical.rt, the lists of words of prototype/fast/words_prose.h and words_tech.h. Each number holds 12 letters of 5 bits,
the first one in the lowest bits: 1 to 26, or 0 for the end of a word."""

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name, header, what in ("prose", "words_prose.h", "Common words of prose"), ("technical", "words_tech.h", "Common words of technical writing"):
    text = "".join(re.findall(r'"([^"]*)"', (HERE.parents[1] / "prototype/fast" / header).read_text().split("=", 1)[1]))
    assert set(text) <= set("abcdefghijklmnopqrstuvwxyz ") and text.endswith(" ") and text.count(" ") == 8 + 108 * 108
    letters = [0 if c == " " else ord(c) - 96 for c in text]
    packed = [sum(c << 5 * k for k, c in enumerate(letters[i : i + 12])) for i in range(0, len(letters), 12)]
    rows = "\n".join("    " + ", ".join(map(str, packed[i : i + 7])) + "," for i in range(0, len(packed), 7))
    (HERE / "src" / f"{name}.rt").write_text(f"//! {what}, made by lists.py: 12 letters in each number, 5 bits each.\n\npub const LIST: [u64; {len(packed)}] = [\n{rows}\n];\n")
