"""The wide set: files that the engine was never tuned on, to tell whether what it gained on the 25 datasets carries over.

    uv run python wide.py fetch             # the files of wide_list.py, up to the first MiB of each, into corpus/wide
    uv run python wide.py overlap           # which share text with data that the engine was tuned, trained or tested on
    uv run python wide.py run [-j JOBS]     # sizes with the fast engine and general compressors, all restored and compared,
                                            # and for the 25 datasets too (fast/bench.py writes those files)
    uv run python wide.py paq [-j JOBS]     # sizes with paq8px -9L: two minutes and 4 GB for each file, compressed only
    uv run python wide.py report            # results/WIDE.md, and the grid of all files in the README

The list was written before anything was measured. The SHA-256 of each file is pinned in wide.lock.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import datasets
from fetch_corpus import tls_context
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
    RESULTS.write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")


def measure(job: tuple[str, str]) -> tuple[str, str, int | str]:
    """The size, or what went wrong."""
    tool, name = job
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as d:
        paths = {"i": place(name), "o": f"{d}/o", "b": f"{d}/b", "engine": ENGINE, "bsc": BSC}
        for step, command in zip(("compress", "restore"), TOOLS[tool]):
            try:
                code = subprocess.run(command.format(**paths), shell=True, capture_output=True, env=env, timeout=600).returncode
            except subprocess.TimeoutExpired:
                code = "no end"
            if code:
                return tool, name, f"{step}: exit {code}"
        if Path(f"{d}/b").read_bytes() != place(name).read_bytes():
            return tool, name, "wrong bytes"
        return tool, name, Path(f"{d}/o").stat().st_size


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
    old = {n: (v["size"], opp[n]) for n, v in old.items() if n in opp and n not in datasets.SYNTHETIC}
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
    REPORT.write_text("\n".join(md) + "\n")
    olds = [n for n in old_names() if n in opp]
    text, start, end = README.read_text(), "<!-- grid: written by prototype/wide.py report -->\n", "<!-- end of grid -->"
    if start in text:
        tables = summary(every, olds, r, opp) + grid(f"New files: {len(every)} that the engine never saw while it was built", every, kind, r, best)
        tables += grid(f"The {len(olds)} datasets that it was built on", olds, {n: datasets.DATASETS[n][0] for n in olds}, r, opp)
        README.write_text(text[: text.index(start) + len(start)] + "\n" + "\n".join(tables) + text[text.index(end):])
    print("\n".join(md[: md.index("## Every file")]))


# MB/s compressing and decompressing, all measured alike: the 25 datasets sixteen times over, as single-thread processes on 16 threads,
# while other work took about a third of the machine (FINDINGS.md). paq8px: one file at a time.
SPEED = {"fast": ("80-83", "122-132"), "bsc -e2 -r -s": ("142", "192"), "bsc -e2": ("175", "197"), "bzip2 -9": ("165", "348"), "xz -9e": ("41", "742"),
         "brotli -q 11": ("7", "1,323"), "zstd -19": ("56", "2,631"), "paq8px -9L": ("0.008", "0.008")}


def summary(new: list[str], old: list[str], r: dict, opp: dict) -> list[str]:
    """Each tool's total over the new files and the old ones, and how ours compares."""
    pct = lambda a, b: f"{100 * (a / b - 1):+.1f}%"
    size = {t: (sum(r[t][n] for n in new), sum(r[t][n] for n in old)) for t in TOOLS}
    paq = r["paq8px -9L"]
    size["paq8px -9L"] = (sum(paq[n] for n in new if n in paq), sum(opp[n] for n in old))
    a, b = size["fast"]
    against = {t: a for t in size} | {"paq8px -9L": sum(r["fast"][n] for n in new if n in paq)}
    few = {"paq8px -9L": "".join(f" (without {n})" for n in new if n not in paq)}
    md = [f"| | {len(new)} new files, bytes | Ours against it | The {len(old)} it was built on, bytes | Ours against it | Compress, MB/s | Decompress, MB/s |",
          "|---|---:|---:|---:|---:|---:|---:|",
          f"| Original | {sum(place(n).stat().st_size for n in new):,} | | {sum(place(n).stat().st_size for n in old):,} | | | |",
          f"| **Ours** (fast engine) | **{a:,}** | | **{b:,}** | | {SPEED['fast'][0]} | {SPEED['fast'][1]} |"]
    for t in sorted((t for t in size if t != "fast"), key=lambda t: size[t][0]):
        md.append(f"| {t} | {size[t][0]:,}{few.get(t, '')} | {pct(against[t], size[t][0])} | {size[t][1]:,} | {pct(b, size[t][1])} | {SPEED[t][0]} | {SPEED[t][1]} |")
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
    p.add_argument("what", choices=["fetch", "overlap", "run", "paq", "report"])
    p.add_argument("-j", type=int, default=4)
    p.add_argument("--only", help="a tool of `run`")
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
                sizes = {n: s for _, n, s in pool.map(measure, [(tool, n) for n in names() + old_names()])}
                store({tool: sizes})
                print(f"{tool:16} {sum(s for s in sizes.values() if isinstance(s, int)):>12,}", {n: s for n, s in sizes.items() if isinstance(s, str)} or "", flush=True)
    elif a.what == "paq":
        have = load().get("paq8px -9L", {})
        with ThreadPoolExecutor(a.j) as pool:
            for job in as_completed([pool.submit(paq, n) for n in names() if n not in have and n not in TOO_SLOW]):
                name, size = job.result()
                store({"paq8px -9L": {name: size}})
                print(f"{name:20} {size:>9,}", flush=True)
    else:
        report()


if __name__ == "__main__":
    main()
