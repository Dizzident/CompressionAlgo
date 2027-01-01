"""The wide set: files that the engine was never tuned on, to tell whether what it gained on the 25 datasets carries over.

    uv run python wide.py fetch             # the files of wide_list.py, up to the first MiB of each, into corpus/wide
    uv run python wide.py overlap           # which share text with data that the engine was tuned, trained or tested on
    uv run python wide.py run [-j JOBS]     # sizes with the fast engine and general compressors, all restored and compared,
                                            # and for the 25 datasets too (fast/bench.py writes those files); also each one's peak memory
    uv run python wide.py paq [-j JOBS]     # sizes with paq8px -9L: two minutes and 4 GB for each file, compressed only
    uv run python wide.py speed             # how fast ours is on each kind of file, after fast/bench.py. Best on a machine that does nothing else
    uv run python wide.py race              # how fast each of the tools is, all measured alike
    uv run python wide.py report            # results/WIDE.md, and the grid of all files in the README

The list was written before anything was measured. The SHA-256 of each file is pinned in wide.lock.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import datasets
from fetch_corpus import tls_context
from quiet import undisturbed
from wide_list import FILES

HERE = Path(__file__).resolve().parent
WIDE = HERE / "corpus" / "wide"
LOCK = HERE / "wide.lock"
RESULTS = HERE / "results" / "wide.json"
REPORT = HERE / "results" / "WIDE.md"
README = HERE.parent / "README.md"
SLICE = 1 << 20
MOST = 80 << 20                 # of a download
ENGINE = HERE / "fast" / "fast"
PEAK = HERE / "fast" / "lib" / "bin" / "peak"     # fast/bench.py builds it
SLICES = HERE / "fast" / "slices"
BSC = HERE / "opponents" / "libbsc" / "out" / "bsc"
PAQ = HERE / "opponents" / "paq8px" / "out" / "paq8px"

# {i} the input, {o} the archive, {b} what comes back
TOOLS = {
    "fast": ("{engine} c {i} {o}", "{engine} d {o} {b}"),
    "zstd -19": ("zstd -q -f -19 --single-thread {i} -o {o}", "zstd -q -f -d {o} -o {b}"),
    "xz -9e": ("xz -9e -T1 -k -c {i} > {o}", "xz -d -c {o} > {b}"),
    "brotli -q 11": ("brotli -f -q 11 -w 24 {i} -o {o}", "brotli -f -d {o} -o {b}"),
    "bzip2 -9": ("bzip2 -9 -k -c {i} > {o}", "bzip2 -d -c {o} > {b}"),
    "bsc -e2": ("{bsc} e {i} {o} -e2", "{bsc} d {o} {b}"),
    "bsc -e2 -r -s": ("{bsc} e {i} {o} -e2 -r -s", "{bsc} d {o} {b}"),
}


def names() -> list[str]:
    """The files that are there."""
    return [f[0] for f in FILES if (WIDE / f[0] / "data").exists()]


def old_names() -> list[str]:
    """The datasets that the engine was built on, as fast/bench.py writes them."""
    return [n for n in datasets.DATASETS if n not in datasets.SYNTHETIC and (SLICES / f"{n}.bin").exists()]


def place(name: str) -> Path:
    return SLICES / f"{name}.bin" if name in datasets.DATASETS else WIDE / name / "data"


def take(raw: bytes, how: str) -> bytes:
    if how == "":
        return raw[:SLICE]
    if how == "book":           # without Project Gutenberg's license, which the engine has seen in other books
        start = raw.index(b"\n", raw.index(b"*** START OF TH")) + 1
        return raw[start:raw.index(b"*** END OF TH")][:SLICE]
    if how.startswith("zip:"):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            member = next(m for m in z.namelist() if ("/" + m.lower()).endswith("/" + how[4:].lower()))
            with z.open(member) as f:
                return f.read(SLICE)
    if how in ("gz", "tar.gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            return f.read(SLICE)
    if how in ("ppm", "pgm"):
        return subprocess.run(["ffmpeg", "-v", "error", "-f", "png_pipe", "-i", "-", "-f", "image2pipe", "-vcodec", how, "-"],
                              input=raw, check=True, capture_output=True).stdout[:SLICE]
    raise ValueError(how)


def fetch() -> None:
    lock = dict(line.split()[::-1] for line in LOCK.read_text().splitlines()) if LOCK.exists() else {}
    cache: dict[str, bytes] = {}
    failed = []
    for name, _, url, how in FILES:
        target = WIDE / name / "data"
        if not target.exists():
            try:
                if url not in cache:
                    headers = {"User-Agent": "compression-prototype", **({} if how else {"Range": f"bytes=0-{SLICE - 1}"})}
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60, context=tls_context()) as r:
                        raw = r.read(MOST if how else SLICE)
                    if how.startswith("zip:"):
                        cache[url] = raw
                data = take(cache.get(url, b"") or raw, how)
            except (OSError, StopIteration, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile, EOFError, zlib.error) as e:
                failed.append(f"{name}: {type(e).__name__} {e}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if lock.get(name, digest) != digest:
            sys.exit(f"{name}: SHA-256 {digest} does not match wide.lock")
        lock[name] = digest
    LOCK.write_text("".join(f"{lock[n]}  {n}\n" for n in sorted(lock)))
    print(f"{len(names())} of {len(FILES)} files, {sum((WIDE / n / 'data').stat().st_size for n in names()):,} bytes")
    for f in failed:
        print("  not fetched:", f)


def overlap() -> None:
    """Which share of each file's 32-byte strings, taken every 32 bytes, stands anywhere in data used before."""
    size = 32
    wanted: dict[bytes, list[str]] = {}
    count = {}
    for n in names():
        data = (WIDE / n / "data").read_bytes()
        parts = {data[i:i + size] for i in range(0, len(data) - size, size)}
        parts = {p for p in parts if len(set(p)) > 8}
        count[n] = len(parts)
        for p in parts:
            wanted.setdefault(p, []).append(n)
    first = {p[:8] for p in wanted}
    found: dict[str, set] = {}
    where: dict[str, dict[str, int]] = {}
    lib = HERE / "fast" / "lib"
    old = [p for d in (HERE / "fast" / "slices", *(lib / x for x in ("born/in", "born/in32", "born/out", "h2", "hd", "interf/held", "books2", "tech", "progs", "x86/out")))
           if d.is_dir() for p in sorted(d.rglob("*")) if p.is_file()]
    for path in old:
        data = path.read_bytes()
        for i in range(len(data) - size + 1):
            if data[i:i + 8] in first and (p := data[i:i + size]) in wanted:
                for n in wanted[p]:
                    found.setdefault(n, set()).add(p)
                    where.setdefault(n, {}).setdefault(path.name, 0)
                    where[n][path.name] += 1
    print(f"{len(old)} older files")
    for n in names():
        share = len(found.get(n, ())) / max(1, count[n])
        if share > 0.002:
            print(f"{n:20} {share:6.1%}", sorted(where[n], key=lambda k: -where[n][k])[:4])


def load() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def store(more: dict) -> None:
    r = load()
    for tool, sizes in more.items():
        r.setdefault(tool, {}).update(sizes)
    text = json.dumps(r, indent=1, sort_keys=True)
    RESULTS.write_text(re.sub(r"\[\s+([\d.]+),\s+([\d.]+)\s+\]", r"[\1, \2]", text) + "\n")     # the two figures for memory on one line


def measure(job: tuple[str, str]) -> tuple[str, int | str, list[float]]:
    """The size, or what went wrong, and the peak memory in MiB for packing and for restoring."""
    tool, name = job
    memory = []
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as d:
        paths = {"i": place(name), "o": f"{d}/o", "b": f"{d}/b", "engine": ENGINE, "bsc": BSC}
        for step, command in zip(("compress", "restore"), TOOLS[tool]):
            try:
                done = subprocess.run(f"{PEAK} {command.format(**paths)}", shell=True, capture_output=True, env=env, timeout=600)
            except subprocess.TimeoutExpired:
                return name, f"{step}: no end", []
            if done.returncode:
                return name, f"{step}: exit {done.returncode}", []
            memory.append(round(int(re.findall(rb"peak (\d+) KiB", done.stderr)[-1]) / 1024, 1))
        if Path(f"{d}/b").read_bytes() != place(name).read_bytes():
            return name, "wrong bytes", []
        return name, Path(f"{d}/o").stat().st_size, memory


# paq8px unpacks every stream inside this PDF. It was stopped after 52 minutes, with 24 KB written.
TOO_SLOW = {"paper.pdf"}


def paq(name: str) -> tuple[str, int]:
    with tempfile.TemporaryDirectory(dir=HERE / "opponents" / "tmp") as d:
        (Path(d) / "in").write_bytes((WIDE / name / "data").read_bytes())
        subprocess.run(["nice", "-n", "19", str(PAQ), "-9L", "in", "o"], cwd=d, check=True, capture_output=True)
        return name, (Path(d) / "o").stat().st_size


GROUPS = {
    "text in natural languages": ("text",), "Calgary corpus": ("Calgary",), "code and markup": ("code", "JSON", "YAML", "SQL", "SVG", "base64"),
    "logs": ("log",), "tables as text": ("CSV", "table: Unicode", "sorted"), "databases and grids": ("database", "table: Parquet", "grid"),
    "programs": ("program",), "pictures and measurements in rows": ("picture", "pictures", "heights", "satellite", "telescope", "medical"),
    "sound and signals": ("sound", "signal"), "biology": ("DNA", "gene", "protein"),
    "shapes, fonts, weights": ("3D", "laser", "font", "neural"), "already compressed": ("compressed",),
}


# For the speeds, by what people would call the files. The first that fits counts. Both sets are in it, since what a file is made of decides, and not who has seen it.
SPEED_KINDS = {
    "Text, books": ("text", "Calgary: b", "Calgary: n", "Calgary: t", "Calgary: U", "sorted"),
    "Source code": ("code", "source code", "Calgary: C", "Calgary: L", "Calgary: P", "SQL"),
    "JSON, YAML, XML, SVG": ("JSON", "YAML", "markup", "SVG", "base64"),
    "Logs": ("log",),
    "CSV and other tables as text": ("CSV", "table: Unicode", "table: weather"),
    "Databases, spreadsheets": ("database", "table: Parquet", "grid", "spreadsheet"),
    "Programs": ("program", "executable", "Calgary: V", "Calgary: M"),
    "Photos and pictures, not packed": ("picture", "image", "satellite", "telescope", "medical", "heights"),
    "Pictures, packed (PNG, JPEG)": ("compressed: PNG", "compressed: JPEG"),
    "Archives, documents (zip, tar.gz, PDF)": ("compressed", "already compressed", "document"),
    "Sound": ("sound", "audio"),
    "Measurements, signals": ("sensor", "floats", "signal", "Calgary: seismic", "laser"),
    "DNA, genes, proteins": ("DNA", "gene", "protein"),
    "3D shapes, fonts, neural weights": ("3D", "font", "neural"),
}


def speed(threads: int, runs: int, times: int = 8, only: str = "") -> None:
    """How fast our engine is on each kind of file: one file after the other on one thread, and many at once. The fastest run counts, since other programs only slow it, and only
    runs that they hardly disturbed.
    `only` names one kind to measure again, or "All"."""
    kind = {f[0]: f[1] for f in FILES} | {n: datasets.DATASETS[n][0] for n in old_names()}
    every = {n: next(k for k, starts in SPEED_KINDS.items() if kind[n].startswith(starts)) for n in names() + old_names()}
    others, rows = load()["speed"]["others"] if only else 0.0, load()["speed"]["kinds"] if only else {}
    for k in [only] if only else [*SPEED_KINDS, "All"]:
        files = [str(place(n)) for n in every if k in (every[n], "All")]
        row = {"files": len(files)}
        for t, many in ((1, files), (threads, files * max(times, -(-4 * threads // len(files))))):
            best = [0.0, 0.0]
            for _ in range(runs):
                last, by_others = undisturbed(lambda: subprocess.run([ENGINE, "batch", str(t), *many], env=dict(os.environ, OMP_WAIT_POLICY="passive"), check=True, capture_output=True, text=True).stdout.splitlines()[-1])
                others = max(others, round(by_others, 1))
                m = re.search(r": (\d+) -> (\d+) bytes, compress ([\d.]+) MB/s, decompress ([\d.]+) MB/s, all ok", last)
                best = [max(best[0], float(m[3])), max(best[1], float(m[4]))]
                if t == 1:
                    row |= {"input": int(m[1]), "size": int(m[2])}
            row["one" if t == 1 else "many"] = best
        rows[k] = row
        print(k, row, flush=True)
    store({"speed": {"threads": threads, "runs": runs, "others": others, "kinds": rows}})


def race(threads: int, runs: int, times: int = 16) -> None:
    """How fast each tool is on the 25 datasets, sixteen times over: each file has a process of its own, with one thread, and as many run at once as the processor has threads. The time to start them counts."""
    files = [place(n) for n in old_names()]
    size = times * sum(f.stat().st_size for f in files)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    rows = {}
    for tool, steps in TOOLS.items():
        best, others = [0.0, 0.0], 0.0
        with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
            jobs = [{"i": f, "o": f"{d}/{k}.{i}.o", "b": f"{d}/{k}.{i}.b", "engine": ENGINE, "bsc": BSC} for k in range(times) for i, f in enumerate(files)]
            for way, step in enumerate(steps):
                lines = "\0".join(step.format(**j) for j in jobs).encode()

                def once() -> float:
                    start = time.perf_counter()
                    subprocess.run(["xargs", "-0", "-n1", f"-P{threads}", "sh", "-c"], input=lines, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                    return size / 1e6 / (time.perf_counter() - start)

                for _ in range(runs):
                    mbs, by_others = undisturbed(once, tries=20)
                    best[way], others = max(best[way], round(mbs, 3)), max(others, round(by_others, 1))
            assert all(Path(j["b"]).read_bytes() == j["i"].read_bytes() for j in jobs[:len(files)])
        rows[tool] = {"mbs": best, "others": others}
        print(tool, rows[tool], flush=True)
    store({"race": {"threads": threads, "runs": runs, "tools": rows}})


def speed_table(r: dict) -> list[str]:
    """For the README: our own speeds, by kind of file, and on large files."""
    s, whole = r["speed"], json.loads((HERE / "results" / "fast.json").read_text())["memory"]["whole"]
    t = s["threads"]
    md = ["### Speed for each kind of file", "",
          f"In MB/s (millions of bytes of the original for each second), for the 126 files of the tables below, of up to 1 MiB each. \"One at a time\" is on one thread, \"many at once\" on {t}. "
          f"Measured by `wide.py speed` on a Ryzen 7 9800X3D, the fastest of {s['runs']} runs. Other programs used up to {s['others']:.0f}% of the processor meanwhile."
          + (f" **Both tables are from commit {s['of']}**, not from the present version." if "of" in s else ""), "",
          "| Kind of file | Files | Packed to | Compress, one at a time | Restore, one at a time | Compress, many at once | Restore, many at once |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in [*SPEED_KINDS, "All"]:
        v = s["kinds"][k]
        md.append(f"| {k if k != 'All' else '**All**'} | {v['files']} | {100 * v['size'] / v['input']:.0f}% | " + " | ".join(f"{x:.0f}" if x >= 10 else f"{x:.1f}" for x in v["one"] + v["many"]) + " |")
    md += ["", f"One large file, on {t} threads:", "", "| File | What it is | Size, MB | Packed to | Compress, MB/s | Restore, MB/s |", "|---|---|---:|---:|---:|---:|"]
    for n, v in whole.items():
        v = v[f"fast, {t}"]
        md.append(f"| {n} | {datasets.DATASETS[n if n in datasets.DATASETS else 'jena.csv'][0]} | {v['input'] / 1e6:.0f} | {100 * v['size'] / v['input']:.0f}% | "
                  f"{v['input'] / 1e6 / v['compress_s']:.0f} | {v['input'] / 1e6 / v['decompress_s']:.0f} |")
    return md + [""]


def group(kind: str) -> str:
    return next(g for g, starts in GROUPS.items() if kind.startswith(starts))


def report() -> None:
    r, kind = load(), {f[0]: f[1] for f in FILES}
    ours, best = r["fast"], r["paq8px -9L"]
    rivals = [t for t in TOOLS if t != "fast"]
    every = [n for n in names() if all(isinstance(r[t].get(n), int) for t in TOOLS)]
    both = [n for n in every if n in best]
    if missing := set(names()) - set(every) | set(names()) - set(both) - TOO_SLOW:
        print("not measured by every tool:", *sorted(missing))
    pct = lambda a, b: f"{100 * (a / b - 1):+.1f}%"
    middle = lambda ratios: f"{100 * (statistics.median(ratios) - 1):+.1f}%"
    # the 25 datasets that the engine was built on
    old = json.loads((HERE / "results" / "fast.json").read_text())["rows"]
    opp = {o["name"]: min(o["opponents"].values()) for o in json.loads((HERE / "results" / "opponents.json").read_text())["rows"]}
    old = {n: (ours[n], opp[n]) for n in old if n in opp and n not in datasets.SYNTHETIC}
    a, b = sum(v[0] for v in old.values()), sum(v[1] for v in old.values())
    x, y = sum(ours[n] for n in both), sum(best[n] for n in both)
    md = ["# The wide set: files that the engine was not built on", "",
          "Generated by `wide.py`. The engine was tuned on 25 datasets for months. These files were picked by kind, and the list "
          "([wide_list.py](../wide_list.py)) was written down, before any was measured. They are only scored, **never tuned on**: whoever works on a "
          "weak spot that shows here takes other files of that kind. Up to the first MiB of each is used.", "",
          f"{len(every)} files, {sum((WIDE / n / 'data').stat().st_size for n in every):,} bytes. Every general compressor restored every file, and "
          "each result was compared with the original. paq8px only compressed them"
          + "".join(f", and not {n}: it was stopped there after 52 minutes" for n in every if n not in both) + ".", "",
          "## Against paq8px", "", "| | Files | Ours | paq8px | Total | Middle file | We are smaller on |", "|---|---:|---:|---:|---:|---:|---:|",
          f"| The 25 datasets | {len(old)} | {a:,} | {b:,} | {pct(a, b)} | {middle([v[0] / v[1] for v in old.values()])} | {sum(v[0] < v[1] for v in old.values())} |",
          f"| **The wide set** | {len(both)} | {x:,} | {y:,} | **{pct(x, y)}** | **{middle([ours[n] / best[n] for n in both])}** | {sum(ours[n] < best[n] for n in both)} |", "",
          "paq8px is v218 at `-9L`; on the 25 datasets it is the better one of `-9L` and `-9LT`.", "",
          "## Against general compressors", "", "| | Size | Ours is | We are smaller on |", "|---|---:|---:|---:|"]
    x = sum(ours[n] for n in every)
    for t in sorted(rivals, key=lambda t: sum(r[t][n] for n in every)):
        md.append(f"| {t} | {sum(r[t][n] for n in every):,} | {pct(x, sum(r[t][n] for n in every))} | {sum(ours[n] < r[t][n] for n in every)} |")
    least = {n: min((r[t][n], t) for t in rivals) for n in every}
    md += [f"| the best of them for each file | {sum(v[0] for v in least.values()):,} | {pct(x, sum(v[0] for v in least.values()))} | {sum(ours[n] < least[n][0] for n in every)} |", "",
           "## By kind", "", "| Kind | Files | Ours | against the best general one | against paq8px |", "|---|---:|---:|---:|---:|"]
    for g in GROUPS:
        ns = [n for n in every if group(kind[n]) == g]
        o = sum(ours[n] for n in ns)
        md.append(f"| {g} | {len(ns)} | {o:,} | {pct(o, sum(least[n][0] for n in ns))} | {pct(sum(ours[n] for n in ns if n in best), sum(best[n] for n in ns if n in best))} |")
    md += ["", "## Every file", "", "| File | Kind | Bytes | Ours | Best general one | | against it | paq8px | against it |", "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for n in sorted(every, key=lambda n: ours[n] / best.get(n, 1)):
        them = f"{best[n]:,} | {pct(ours[n], best[n])}" if n in best else "too slow | "
        md.append(f"| {n} | {kind[n]} | {(WIDE / n / 'data').stat().st_size:,} | {ours[n]:,} | {least[n][0]:,} | {least[n][1]} | {pct(ours[n], least[n][0])} | {them} |")
    at = md.index("## By kind")
    md[at:at] = memory_table(every, r)
    REPORT.write_text("\n".join(md) + "\n")
    olds = [n for n in old_names() if n in opp]
    text, start, end = README.read_text(), "<!-- grid: written by prototype/wide.py report -->\n", "<!-- end of grid -->"
    if start in text:
        tables = summary(every, olds, r, opp) + speed_table(r) + grid(f"New files: {len(every)} that the engine never saw while it was built", every, kind, r, best)
        tables += grid(f"The {len(olds)} datasets that it was built on", olds, {n: datasets.DATASETS[n][0] for n in olds}, r, opp)
        README.write_text(text[: text.index(start) + len(start)] + "\n" + "\n".join(tables) + text[text.index(end):])
    print("\n".join(md[: md.index("## Every file")]))


def memory_table(files: list[str], r: dict) -> list[str]:
    """Peak memory of each tool: the middle file, and the one that needs most."""
    md = ["## Memory", "", "The most that a process had at any time, in MiB, on one thread. Each file is 1 MiB at most; [FAST.md](FAST.md) has whole files, and more threads.", "",
          "| | Compress, middle file | most | on | Decompress, middle file | most | on |", "|---|---:|---:|---|---:|---:|---|"]
    for t in TOOLS:
        m = {n: v for n, v in r.get("memory", {}).get(t, {}).items() if n in files}
        if len(m) == len(files):
            top = [max(m, key=lambda n: m[n][i]) for i in (0, 1)]
            md.append(f"| {'**Ours**' if t == 'fast' else t} | " + " | ".join(f"{statistics.median(v[i] for v in m.values()):.0f} | {m[top[i]][i]:.0f} | {top[i]}" for i in (0, 1)) + " |")
    return md + [""]


# MB/s of paq8px each way, one file at a time. The others' come from `race`.
SPEED_PAQ = 0.008


def summary(new: list[str], old: list[str], r: dict, opp: dict) -> list[str]:
    """Each tool's total over the new files and the old ones, and how ours compares."""
    pct = lambda a, b: f"{100 * (a / b - 1):+.1f}%"
    size = {t: (sum(r[t][n] for n in new), sum(r[t][n] for n in old)) for t in TOOLS}
    paq = r["paq8px -9L"]
    size["paq8px -9L"] = (sum(paq[n] for n in new if n in paq), sum(opp[n] for n in old))
    a, b = size["fast"]
    against = {t: a for t in size} | {"paq8px -9L": sum(r["fast"][n] for n in new if n in paq)}
    few = {"paq8px -9L": "".join(f" (without {n})" for n in new if n not in paq)}
    mbs = {t: [f"{v:,.0f}" for v in x["mbs"]] for t, x in r["race"]["tools"].items()} | {"paq8px -9L": [str(SPEED_PAQ)] * 2}
    md = [f"| | {len(new)} new files, bytes | Ours against it | The {len(old)} it was built on, bytes | Ours against it | Compress, MB/s | Decompress, MB/s |",
          "|---|---:|---:|---:|---:|---:|---:|",
          f"| Original | {sum(place(n).stat().st_size for n in new):,} | | {sum(place(n).stat().st_size for n in old):,} | | | |",
          f"| **Ours** (fast engine) | **{a:,}** | | **{b:,}** | | {mbs['fast'][0]} | {mbs['fast'][1]} |"]
    for t in sorted((t for t in size if t != "fast"), key=lambda t: size[t][0]):
        md.append(f"| {t} | {size[t][0]:,}{few.get(t, '')} | {pct(against[t], size[t][0])} | {size[t][1]:,} | {pct(b, size[t][1])} | {mbs[t][0]} | {mbs[t][1]} |")
    return md + [""]


def grid(title: str, files: list[str], kind: dict, r: dict, best: dict) -> list[str]:
    """A table of the files, those where we do best against paq8px first."""
    pct = lambda a, b: f"{100 * (a / b - 1):+.1f}%"
    fast = {"zstd": ["zstd -19"], "brotli": ["brotli -q 11"], "xz": ["xz -9e"], "bzip2": ["bzip2 -9"], "bsc": ["bsc -e2", "bsc -e2 -r -s"]}
    size = {n: place(n).stat().st_size for n in files}
    cell = {n: {t: min(r[k][n] for k in ks) for t, ks in fast.items()} for n in files}
    md = [f"### {title}", "", "| File | What it is | Original | **Ours** | " + " | ".join(fast) + " | paq8px | Ours against the best fast one | Ours against paq8px |",
          "|---|---|" + "---:|" * (len(fast) + 5)]
    row = lambda name, what, o, us, c, p, low, against: (f"| {name} | {what} | {o:,} | **{us:,}** | " + " | ".join(f"{c[t]:,}" for t in fast)
                                                         + f" | {p if isinstance(p, str) else f'{p:,}'} | {pct(us, low)} | {against} |")
    for n in sorted(files, key=lambda n: r["fast"][n] / best.get(n, 1)):
        md.append(row(n, kind[n], size[n], r["fast"][n], cell[n], best.get(n, "too slow"), min(cell[n].values()), pct(r["fast"][n], best[n]) if n in best else ""))
    total = {t: sum(cell[n][t] for n in files) for t in fast}
    md.append(row("**All**", f"{len(files)} files", sum(size.values()), sum(r["fast"][n] for n in files), total,
                  f"{sum(best.get(n, 0) for n in files):,}" + "".join(f" (without {n})" for n in files if n not in best),
                  sum(min(cell[n].values()) for n in files), pct(sum(r["fast"][n] for n in files if n in best), sum(best[n] for n in files if n in best))))
    return md + [""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fetch", "overlap", "run", "paq", "speed", "race", "report"])
    p.add_argument("-j", type=int, default=4)
    p.add_argument("--only", help="a tool of `run`")
    p.add_argument("--runs", type=int, default=3, help="of `speed` and `race`")
    p.add_argument("--again", default="", help="of `speed`: one kind, or All, to be measured again")
    a = p.parse_args()
    if a.what == "fetch":
        fetch()
    elif a.what == "overlap":
        overlap()
    elif a.what == "run":
        with ThreadPoolExecutor(a.j) as pool:
            for tool in TOOLS:
                if a.only and tool != a.only:
                    continue
                all_ = list(pool.map(measure, [(tool, n) for n in names() + old_names()]))
                sizes = {n: s for n, s, _ in all_}
                store({tool: sizes, "memory": {tool: {n: m for n, _, m in all_ if m}}})
                print(f"{tool:16} {sum(s for s in sizes.values() if isinstance(s, int)):>12,}", {n: s for n, s in sizes.items() if isinstance(s, str)} or "", flush=True)
    elif a.what == "paq":
        have = load().get("paq8px -9L", {})
        with ThreadPoolExecutor(a.j) as pool:
            for job in as_completed([pool.submit(paq, n) for n in names() if n not in have and n not in TOO_SLOW]):
                name, size = job.result()
                store({"paq8px -9L": {name: size}})
                print(f"{name:20} {size:>9,}", flush=True)
    elif a.what == "speed":
        speed(os.cpu_count(), a.runs, only=a.again)
    elif a.what == "race":
        race(os.cpu_count(), a.runs)
    else:
        report()


if __name__ == "__main__":
    main()
