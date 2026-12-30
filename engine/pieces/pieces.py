"""What the trials of engine/either and engine/repeats have in common, and engine/lapped's in part: compare.py FROM TO COUNT compares COUNT made-up pieces of data for each seed from
FROM to TO, and stops at the first difference.

The C side, which is made_up.h and the trial's own C file, packs each piece with the present code of prototype/fast. Then the unpacking there and the
trial's crate restore it, whole and damaged. They have to give the same bytes and to read as many, or both to refuse.

TMPDIR says where the files go, and FILES may name files to take pieces of. C and RATTLE may name programs that are there already: an earlier run leaves
the C side in TMPDIR if C names a file that isn't there. BIG=1 makes large pieces, FAST is the folder of another version of the C code, and CFLAGS adds to C's options."""

import atexit
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAST = Path(os.environ.get("FAST") or ROOT / "prototype" / "fast")
spent = {}


def once(text, old, new):
    assert text.count(old) == 1, f"fast.c has changed, so this has to: {old}"
    return text.replace(old, new)


def unsort_checked(text):
    """fast.c, but undoing the sort refuses what no sort gives, see unsort.h."""
    return once(text, "must(!libsais_unbwt_omp(", "must(!unsort_checked(")


def films_made(text):
    """fast.c, but filmed.h says which frames of a film are packed in another way. And a film is refused unless each byte of its frames belongs to one sample, or to what is left of a row, and
    to nothing else, as engine/films has it: C takes such notes, and gives what malloc() had there. Where C checks that itself, its video.h stays as it is."""
    video = (FAST / "video.h").read_text()
    if "*const taken = " not in video:
        video = once(video, "    must(bits <= 8 * wide);\n", "    must(bits <= 8 * wide && (planes == 3 || !(form & 3)));\n")
        pad = "    if (pad) must(l.line[0] * H <= bytes && l.line[0] >= pad);\n"
        video = once(video, pad, "")
        video = once(video, "    const int frames = (int)get_in(r, 2, n / bytes), group = ", pad + """    int64_t all = (int64_t)pad * H; uint8_t *const taken = got(calloc((size_t)bytes, 1)); int twice = 0;
    for (int k = 0; k < planes; k++) {
        all += (int64_t)size[k][0] * size[k][1] * wide;
        for (int y = 0; y < size[k][1]; y++) for (int x = 0; x < size[k][0]; x++) for (int b = 0; b < wide; b++) twice |= taken[l.at[k] + y * l.line[k] + (int64_t)x * l.dx[k] + b]++;
    }
    if (pad) for (int y = 0; y < H; y++) for (int b = 0; b < pad; b++) twice |= taken[(y + 1) * l.line[0] - pad + b]++;
    free(taken);
    must(all == bytes && !twice);
    const int frames = (int)get_in(r, 2, n / bytes), group = """)
    return once(text, '#include "video.h"\n', '#include "vid.h"\n#include "venc.h"\n#define v_plain v_plain_usual\n' + video + "\n#undef v_plain\n")


def build(source, to, change=lambda text: text, options=("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined")):
    """The C side from `source`, which includes fast.c, with checks for memory and undefined behavior. `change` changes the text of fast.c."""
    with tempfile.TemporaryDirectory() as src:
        src = Path(src)
        for f in [*FAST.glob("*.h"), *FAST.glob("*.c"), *Path(__file__).parent.glob("*.h"), source]:
            assert not (src / f.name).exists(), f"{f} has the name of another file, rename the one in engine/"
            shutil.copy(f, src)
        (src / "fast.c").write_text(change((FAST / "fast.c").read_text()))
        sais = ROOT / "prototype/fast/lib/libsais"  # no commit has it, see prototype/fast/fetch.sh
        subprocess.run(["nice", "cc", *options, "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{sais}/include", "-w", *os.environ.get("CFLAGS", "").split(),
                        src / source.name, sais / "src/libsais.c", "-o", to, "-lzstd", "-lm"], check=True)


def programs(name, change=lambda text: text):
    """The two programs of a trial, built if they aren't there."""
    c = Path(os.environ.get("C") or Path(tempfile.gettempdir()) / f"{name}_{os.getpid()}")
    if not c.exists():
        build(ROOT / f"engine/{name}_trial/{name}.c", c, change)
        if "C" not in os.environ:
            atexit.register(c.unlink)
    if "RATTLE" in os.environ:
        return c, Path(os.environ["RATTLE"])
    subprocess.run(["nice", "bazel", "build", "--jobs=4", f"//engine/{name}_trial"], cwd=ROOT, check=True, stderr=subprocess.DEVNULL)
    return c, ROOT / f"bazel-bin/engine/{name}_trial/{name}_trial"


def run(*args):
    """Memory that C doesn't set is full of ones, so that using it is noticed."""
    env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:max_malloc_fill_size=100000000:malloc_fill_byte=255", OMP_NUM_THREADS="1")
    t = time.time()
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env, timeout=1800)
    spent[str(args[0]).split("/")[-1]] = spent.get(str(args[0]).split("/")[-1], 0) + time.time() - t
    if r.returncode:
        sys.exit(f"{args}: exit {r.returncode}\n{r.stderr[-3000:]}")


def cases(d):
    """How long each piece was, and what it is packed as."""
    i = 0
    while i < len(d):
        size, n, _ = struct.unpack_from("<3I", d, i)
        yield n, d[i + 12 : i + 12 + size]
        i += 12 + size


def hurt(r, case):
    n, d = case
    d = bytearray(d)
    way = r.randrange(10)
    if way in (0, 1, 2) and d:
        d[r.randrange(len(d))] ^= 1 << r.randrange(8)
    if way == 3 and d:
        d[r.randrange(min(len(d), 12))] = r.choice([0, 1, 2, 63, 64, 65, 127, 128, 255, r.randrange(256)])
    if way == 4:
        del d[r.randrange(len(d) + 1) :]
    if way == 5 and len(d) > 12:
        at = r.randrange(8, len(d))
        d[at:] = r.randbytes(len(d) - at)
    if way == 6 and d:
        at = r.randrange(len(d))
        d[at : at + 4] = r.randbytes(len(d[at : at + 4]))
    if way == 7:
        n = r.choice([0, 1, 2, n + 1, max(n - 1, 0), r.randrange(n + 1), 2 * n if n < 1 << 21 else n + 4096])
    if way == 8:  # two stretches change places
        i, j, k = sorted(r.randrange(len(d) + 1) for _ in range(3))
        d[i:k] = d[j:k] + d[i:j]
    if way == 9 and d:
        at = r.randrange(len(d))
        d[at : at + r.randrange(3)] = r.randbytes(r.randrange(3))
    return n, d


def pack(case):
    n, d = case
    return struct.pack("<3I", len(d), n, 0) + bytes(d)


def compare(name, change=lambda text: text):
    """What compare.py of the trial `name` does. `change` makes the C code that it is compared with from the text of fast.c."""
    first, last, count = map(int, sys.argv[1:])
    files = os.environ.get("FILES", "").split()
    c, rattle = programs(name, change)
    total = size = refused = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for seed in range(first, last + 1):
            run(c, "make", seed, count, tmp / "whole", *files)
            r = random.Random(seed)
            all_of_them = list(cases((tmp / "whole").read_bytes()))
            damaged = [hurt(r, case) for case in all_of_them] + list(cases((tmp / "whole.wrong").read_bytes()))
            (tmp / "hurt").write_bytes(b"".join(map(pack, damaged)))
            right = (tmp / "whole.right").read_bytes()
            for what, of in ("whole", all_of_them), ("hurt", damaged):
                run(c, "back", tmp / what, tmp / "c")
                run(rattle, tmp / what, tmp / "rattle")
                a, b = (tmp / "c").read_bytes(), (tmp / "rattle").read_bytes()
                i = j = k = 0
                wrong = ""
                for case, (n, d) in enumerate(of):
                    long = 5 + n if a[i] else 1
                    if a[i : i + long] != b[k : k + (5 + n if b[k] else 1)]:
                        at = next((x for x in range(min(long, 5 + n if b[k] else 1)) if a[i + x] != b[k + x]), -1)
                        wrong = f"case {case} (n {n}, {len(d)} bytes packed): C {a[i]}, here {b[k]}, first difference at byte {at - 5}"
                        break
                    if what == "whole":
                        if a[i] != 1 or a[i + 5 : i + 5 + n] != right[j + 4 : j + 4 + n]:
                            wrong = f"case {case} doesn't come back"
                            break
                        j += 4 + n
                    elif not a[i]:
                        refused += 1
                    i, k = i + long, k + (5 + n if b[k] else 1)
                if wrong:
                    keep = Path(os.environ.get("TMPDIR", "/tmp")) / f"{name}_{seed}_{what}"
                    keep.write_bytes((tmp / what).read_bytes())
                    sys.exit(f"seed {seed}, {what}: {wrong}; see {keep}")
                total += len(of)
                size += len(a)
    print(f"seeds {first} to {last}: {total} pieces agree, half or more of them damaged; {size} bytes. Of the damaged ones {refused} were refused. Seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in spent.items()))
