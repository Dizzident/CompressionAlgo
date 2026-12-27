"""compare.py SEED COUNT [FILE...]: finds the packed streams in COUNT made-up archives and in the given files, by `found` and by C. Each stream of deflate has to be at the same place, as long,
with as long a text and by the same packer as in C. Only whether one of up to 100 bytes is worth its notes may differ, since C counts these by 4 bytes. The driver also restores each file from its parts, which has to give the file.

RATTLE and C name the two programs. Without RATTLE it is built, and C is compiled into TMPDIR, with -DFAST_SWITCHES. FAST is the folder of another version of the C code."""

import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(1, str(ROOT / "engine" / "pieces"))
from archives import archive  # noqa: E402

FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")


def programs(folder):
    rattle, c = os.environ.get("RATTLE"), os.environ.get("C")
    if not rattle:
        subprocess.run(["nice", "bazel", "build", "--jobs=4", "//engine/found_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
        rattle = ROOT / "bazel-bin/engine/found_trial/found_trial"
    if not c:
        sais, c = ROOT / "prototype/fast/lib/libsais", folder / "fast_c"
        subprocess.run(["nice", "cc", "-O2", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", "-DFAST_SWITCHES", "-D_GNU_SOURCE", f"-I{FAST}", f"-I{sais}/include", "-w", FAST / "fast.c",
                        sais / "src/libsais.c", "-o", c, "-lzstd", "-lm"], check=True)
    return rattle, c


def main():
    rnd, count, given = random.Random(int(sys.argv[1])), int(sys.argv[2]), sys.argv[3:]
    bad = streams = pictures = few = 0
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        rattle, c = programs(folder)

        def said(*args):
            r = subprocess.run([str(a) for a in args], capture_output=True, text=True, errors="replace", timeout=1800, env=os.environ | {"FAST_DEBUG": "1"})
            return r.returncode, r.stdout + r.stderr

        def found(text):
            return re.findall(r"^  stream at (\d+): (\d+) bytes, text (\d+), habit (\d+)", text, re.M)

        for name in given + [None] * count:
            file = folder / "file"
            file.write_bytes(Path(name).read_bytes() if name else archive(rnd))
            wrong, ours = said(rattle, file)
            _, theirs = said(c, "c", file, folder / "packed")
            theirs = theirs.split("  opened: ")[0]  # what follows are the streams in the texts
            mine, other = found(ours), found(theirs)
            streams += len(mine)
            short = [x for x in set(mine) ^ set(other) if int(x[1]) <= 100]
            few += len(short)
            mine, other = ([x for x in y if x not in short] for y in (mine, other))
            pictures += int((re.findall(r"(\d+) pictures of", ours) or [0])[0])
            if wrong or mine != other:
                bad += 1
                print(f"{name or 'an archive'}, {file.stat().st_size} bytes: {ours[-300:] if wrong else 'other streams'}; only in C {sorted(set(other) - set(mine))[:4]}, only here {sorted(set(mine) - set(other))[:4]}")
    print(f"{len(given) + count} files, {bad} not the same; {streams} streams of deflate, {pictures} pictures; of the short ones {few} were taken only by one")
    sys.exit(bad > 0)


main()
