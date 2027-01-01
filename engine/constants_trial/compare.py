"""compare.py: tests all tables of numbers that the crates have as C has them. A proof can't say whether they are right: a spec takes its table from the code, or says it once more.

The C side prints those of prototype/fast, as they are when it packs or restores. This reads the ones of the crates in their source files, and compares every number.
A table that it doesn't know is a fault, too, so that no new one is forgotten. FAST is the folder of another version of the C code, see engine/pieces/pieces.py."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "pieces"))
from pieces import FAST, ROOT, build  # noqa: E402

# Only for packing, where a wrong number costs size and no data, or of the engine in Python, which prototype/port.py compares.
OTHERS = {"fitted", "found", "habit", "mosaics", "rewritten", "tabled", "unpack"}
TABLE = re.compile(r"^(?:pub )?(?:const|static) (\w+): \[(\w+); \w+\] = \[(.*?)\];", re.S | re.M)


def ours():
    """The tables of the crates, by the crate's name and theirs, with the type of their numbers."""
    tables = {}
    for file in sorted((ROOT / "engine").glob("*/src/*.rt")):
        crate = file.parts[-3]
        if crate in OTHERS or crate.endswith("_trial"):
            continue
        for name, kind, body in TABLE.findall(file.read_text()):
            name = {"prose": "PROSE", "technical": "TECHNICAL"}.get(file.stem, name)
            numbers = [int(x.replace("_", ""), 0) for x in re.sub(r"//.*", "", body).replace("\n", " ").split(",") if x.strip()]
            assert (crate, name) not in tables
            tables[crate, name] = kind, numbers
    return tables


def words(numbers):
    """12 letters of 5 bits in each number, and a 0 behind each word."""
    letters = "".join(chr(96 + (x >> 5 * k & 31)) for x in numbers for k in range(12))
    return letters.rstrip("`").split("`")


def theirs():
    """The C side's, and those that are within a function there."""
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "constants"
        build(Path(__file__).with_name("constants.c"), program)
        lines = subprocess.run([program], capture_output=True, text=True, check=True, env=dict(os.environ, ASAN_OPTIONS="detect_leaks=0")).stdout.splitlines()
    tables = {tuple(line.split()[:2]): line.split()[2:] for line in lines}
    assert len(tables) == len(lines)
    drawn = (FAST / "drawn.h").read_text()
    for name, there in ("HALF", "H[9]"), ("FAR", "FAR[24]"):
        (body,) = re.findall(re.escape(there) + r" = \{(.*?)\};", drawn)
        tables["drawn", name] = body.split(",")
    (body,) = re.findall(r"FAR\[64\] __attribute__\(\(aligned\(64\)\)\) = \{(.*?)\};", (FAST / "lastcm.h").read_text(), re.S)
    tables["beats", "FAR"] = body.split(",")
    tables["last", "FIELD"] = [int(65536 * (1 - 1 / (1.5 + k))) for k in range(32)]  # as lastcm.h has it, where the runs of LN_FIELD begin
    return tables


def main():
    here, there = ours(), theirs()
    wrong = [f"{' '.join(t)}: only {'here' if t in here else 'in constants.c'}" for t in sorted(here.keys() ^ there.keys())]
    count = 0
    for t in sorted(here.keys() & there.keys()):
        kind, a = here[t]
        b = there[t]
        if t[0] == "words" and t[1] != "USUAL":
            a = words(a)
        else:
            b = [int(x) % 2 ** int(kind[1:]) if kind[0] == "u" else int(x) for x in b]
        count += len(a)
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            wrong.append(f"{' '.join(t)}: number {at} is {a[at:at + 1]} here and {b[at:at + 1]} in C, of {len(a)} and {len(b)}")
    if wrong:
        sys.exit("\n".join(wrong))
    print(f"C and Rattle have the same {count} numbers and words in {len(here)} tables of {len({c for c, _ in here})} crates")


if __name__ == "__main__":
    main()
