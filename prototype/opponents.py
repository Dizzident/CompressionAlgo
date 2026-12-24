"""Measures the strongest known compressors on the same datasets as bench.py, and checks ours again.

    sh fetch_opponents.sh                          # once: download and build paq8px and cmix
    uv run python opponents.py run paq8px -j 4     # 3.5 GB each
    uv run python opponents.py run cmix -j 1       # 18 GB each, and over 2 hours a MiB each way
    uv run python opponents.py run ours -j 8
    uv run python opponents.py report              # results/opponents.json and results/OPPONENTS.md

Every archive, ours too, is decompressed by a new process, and the SHA-256 of what comes back is
compared with the input's. Each finished measurement is kept in opponents/runs/, so a run that stops
can be started again, and the tools can run side by side.

The opponents read headers, and have special predictors for images and audio that only a header turns
on. So where a specialist in specialists.py was told the layout, they also get the data a second
time with a PPM, PBM or WAV header in front, and the smaller archive counts. Ours gets no header.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import DATASETS, SYNTHETIC, load

HERE = Path(__file__).resolve().parent
TOOLS_DIR = HERE / "opponents"
RUNS = TOOLS_DIR / "runs"
TIMING = TOOLS_DIR / "timing"
RESULTS = HERE / "results"
PAQ = TOOLS_DIR / "paq8px" / "out" / "paq8px"
CMIX = TOOLS_DIR / "cmix" / "cmix"
CMIX_DICT = TOOLS_DIR / "cmix" / "dictionary" / "english.dic"

OURS_C = "import sys; from engine import compress; open(sys.argv[2], 'wb').write(compress(open(sys.argv[1], 'rb').read()))"
OURS_D = "import sys; from engine import decompress; open(sys.argv[2], 'wb').write(decompress(open(sys.argv[1], 'rb').read()))"

# A setting: (command to compress src into arc, command to decompress arc into out).
SETTINGS = {
    "ours": (lambda s, a: [sys.executable, "-c", OURS_C, s, a], lambda a, o: [sys.executable, "-c", OURS_D, a, o]),
    # LSTM on, at level 9: on the first MiB of dickens, -12L gave the same bytes with 4 times the memory.
    "paq8px -9L": (lambda s, a: [PAQ, "-9L", s, a], lambda a, o: [PAQ, "-d", a, o]),
    # And pre-trained with paq8px's English word lists, which are not counted in its size.
    "paq8px -9LT": (lambda s, a: [PAQ, "-9LT", s, a], lambda a, o: [PAQ, "-d", a, o]),
    # With cmix's English dictionary, which is not counted in its size either.
    "cmix": (lambda s, a: [CMIX, "-c", CMIX_DICT, s, a], lambda a, o: [CMIX, "-d", CMIX_DICT, a, o]),
}
TOOLS = {"ours": ["ours"], "paq8px": ["paq8px -9L", "paq8px -9LT"], "cmix": ["cmix"]}
# T pre-trains paq8px's text predictors, so it runs only where there is text. Elsewhere it was within
# 0.01% of -9L: on cubic, noisy-sine, two-sines and lfsr64.
WITH_TEXT = {"dickens", "webster", "reymont", "xml", "samba", "mozilla", "ooffice", "sum", "nci", "osdb",
             "kennedy.xls", "jena.csv"}


def wav(data: bytes) -> bytes:
    """A WAV header for mono 16-bit samples at 44.1 kHz."""
    return (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16) + b"data" + struct.pack("<I", len(data)))


def ppm(width: int):
    return lambda data: f"P6\n{width} {len(data) // (3 * width)}\n255\n".encode()


# The headers that turn on an image or audio predictor, where a specialist was given the layout too.
# 16-bit images get none, since neither tool has a predictor for them.
LAYOUTS = {"kodim23": ppm(768), "kodim01": ppm(768), "ptt5": lambda data: b"P4\n1728 2376\n",
           **{n: wav for n in ("audio-tonal", "audio-noisy", "temperature", "two-sines", "noisy-sine")}}


def run(cmd: list, log: Path, cwd: Path, env: dict) -> tuple[float, float, int, int]:
    """Runs cmd; returns its seconds, its CPU seconds over all its threads, its peak memory in MB and
    its exit status."""
    start = time.time()
    with open(log, "wb") as out:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, cwd=cwd, env=env)
        _, status, usage = os.wait4(proc.pid, 0)
    return (time.time() - start, usage.ru_utime + usage.ru_stime, usage.ru_maxrss // 1024,
            os.waitstatus_to_exitcode(status))


def measure(setting: str, variant: str, name: str) -> dict:
    data = load(name)
    if variant == "layout":
        data = LAYOUTS[name](data) + data
    digest = hashlib.sha256(data).hexdigest()
    compress, decompress = SETTINGS[setting]
    (TOOLS_DIR / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="opp-", dir=TOOLS_DIR / "tmp") as d:
        tmp = Path(d)
        src, arc, out = tmp / "in.bin", tmp / "archive", tmp / "out.bin"
        src.write_bytes(data)
        # Each tool runs in the job's folder, on short relative names: with long paths, paq8px -9LT
        # garbles the path of its english.emb while decompressing, and writes nothing.
        env = {**os.environ, "PYTHONPATH": str(HERE)}
        c_s, c_cpu, c_mb, c_rc = run(compress(src.name, arc.name), tmp / "c.log", tmp, env)
        size = arc.stat().st_size if arc.exists() else None
        d_s, d_cpu, d_mb, d_rc = run(decompress(arc.name, out.name), tmp / "d.log", tmp, env)
        back = hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else None
        log = (tmp / "c.log").read_bytes().decode(errors="replace")
        failure = None if back == digest else {
            "exit": [c_rc, d_rc], "output_bytes": out.stat().st_size if out.exists() else None,
            "log": (tmp / "d.log").read_bytes().decode(errors="replace")[-2000:]}
    blocks = [line.strip() for line in log.replace("\r", "\n").splitlines() if "|" in line and "bytes [" in line]
    return {"setting": setting, "variant": variant, "name": name, "input": len(data), "sha256": digest,
            "size": size, "verified": back == digest and c_rc == 0 and d_rc == 0,
            "compress_s": round(c_s, 1), "decompress_s": round(d_s, 1), "compress_cpu": round(c_cpu, 1),
            "decompress_cpu": round(d_cpu, 1), "peak_mb": max(c_mb, d_mb),
            "blocks": blocks, **({"failure": failure} if failure else {})}


def record_path(base: Path, setting: str, variant: str, name: str) -> Path:
    return base / setting.replace(" ", "_") / f"{name}.{variant}.json"


def job(base: Path, setting: str, variant: str, name: str) -> None:
    path = record_path(base, setting, variant, name)
    if path.exists():
        return
    r = measure(setting, variant, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1) + "\n")
    print(f"{setting:12} {variant:6} {name:15} {r['size']!s:>9}  verified {r['verified']}  "
          f"{r['compress_s']}s + {r['decompress_s']}s  {r['peak_mb']} MB", flush=True)


def jobs_for(tool: str, names: list[str]) -> list[tuple[str, str, str]]:
    out = []
    for name in names:
        for setting in TOOLS[tool]:
            if setting.endswith("T") and name not in WITH_TEXT:
                continue
            variants = ["raw"] if tool == "ours" else (["layout"] if tool == "cmix" and name in LAYOUTS
                                                       else ["raw", "layout"] if name in LAYOUTS else ["raw"])
            out += [(setting, v, name) for v in variants]
    return out


def report() -> None:
    records = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*/*.json"))]
    ours = {r["name"]: r for r in json.loads((RESULTS / "results.json").read_text())}
    mainstream = {r["name"]: r for r in json.loads((RESULTS / "specialists.json").read_text())}
    # The smaller of each setting's variants, among those that came back exactly.
    best: dict[str, dict[str, dict]] = {}
    for r in records:
        if r["verified"]:
            cur = best.setdefault(r["name"], {}).get(r["setting"])
            if cur is None or r["size"] < cur["size"]:
                best[r["name"]][r["setting"]] = r
    failed = [f"{r['setting']} {r['variant']} {r['name']}" for r in records if not r["verified"]]
    opponents = [s for s in SETTINGS if s != "ours"]
    rows = []
    for name in DATASETS:
        got = best.get(name, {})
        if "ours" not in got:
            continue
        theirs = {s: got[s]["size"] for s in opponents if s in got}
        top = min(theirs, key=theirs.get) if theirs else None
        m = mainstream[name]
        rows.append({"name": name, "kind": DATASETS[name][0], "input": got["ours"]["input"],
                     "ours": got["ours"]["size"], "ours_bench": ours[name]["full"]["size"],
                     "mainstream": [m["best"], m["tools"][m["best"]]], "opponents": theirs, "best": top,
                     "variants": {s: got[s]["variant"] for s in theirs},
                     "seconds": {s: [got[s]["compress_s"], got[s]["decompress_s"]] for s in got}})
    (RESULTS / "opponents.json").write_text(json.dumps({"rows": rows, "failed": failed}, indent=1) + "\n")

    def pct(a: int, b: int) -> str:
        return f"{100 * (a - b) / b:+.1f}%"

    shown = [s for s in opponents if any(s in r["opponents"] for r in rows)]
    cell = lambda r, s: f"{r['opponents'][s]:,}{'*' if r['variants'][s] == 'layout' else ''}" if s in r["opponents"] else ""
    lines = ["# Against the strongest known compressors", "",
             "Generated by `opponents.py` on the same datasets as `bench.py`: up to the first MiB of each, in bytes.",
             "Each size is of an archive that a new process decompressed, ours too, and whose output matched",
             "the input's SHA-256. Archives that failed this are left out.",
             f"Failed round trips: {', '.join(failed) or 'none'}.", "",
             "- **mainstream best**: the best of zip, bz2, xz, zstd, brotli, 7-Zip PPMd, FLAC and JPEG XL "
             "(`SPECIALISTS.md`).",
             "- **paq8px** v218 with its LSTM, at level 9; level 12 gave the same bytes on dickens. **T** adds "
             "pre-training on its English word lists. It has one fix, to how it finds those lists: without it, "
             "-9LT archives sometimes failed to decompress (`fetch_opponents.sh`).",
             *(["- **cmix** v21, with its English dictionary. The word lists and the dictionary are not counted."]
               if "cmix" in shown else
               ["- **cmix** is not in the table. It needs 18 GB and over 2 hours a MiB each way: its first MiB "
                "of dickens had not finished after 28 minutes."]),
             "- **\\*** marks a size where the tool did better with a PPM, PBM or WAV header in front, which "
             "turns on its image or audio predictor. Ours never gets a header.", "",
             f"| Dataset | Kind | mainstream best | {' | '.join(shown)} | ours | ours vs mainstream | ours vs best known |",
             "|---|---|---:|" + "---:|" * len(shown) + "---:|---:|---:|"]
    for r in rows:
        vs = pct(r["ours"], r["opponents"][r["best"]]) if r["best"] else ""
        lines.append(f"| {r['name']} | {r['kind']} | {r['mainstream'][0]} {r['mainstream'][1]:,} "
                     f"| {' | '.join(cell(r, s) for s in shown)} | {r['ours']:,} "
                     f"| {pct(r['ours'], r['mainstream'][1])} | {vs} |")
    real = [r for r in rows if r["name"] not in SYNTHETIC and r["best"]]
    if real:
        won = [r for r in real if r["ours"] <= r["opponents"][r["best"]]]
        near = [r for r in real if r["ours"] <= 1.005 * r["opponents"][r["best"]]]
        total = lambda key: sum(key(r) for r in real)
        at = next(i for i, line in enumerate(lines) if line.startswith("Failed round trips")) + 2
        lines[at:at] = [f"**Real-world datasets: ours is smallest on {len(won)} of {len(real)}, and within 0.5% "
                      f"of the best known on {len(near)}.** In total over them: ours {total(lambda r: r['ours']):,}, "
                      f"the best known for each {total(lambda r: r['opponents'][r['best']]):,}, the mainstream best "
                      f"for each {total(lambda r: r['mainstream'][1]):,}.", ""]
    timed = [json.loads(p.read_text()) for p in sorted(TIMING.glob("*/*.json"))]
    timed = [r for r in timed if r["verified"]]
    if timed:
        names = sorted({r["name"] for r in timed}, key=list(DATASETS).index)
        lines += ["", "## Time", "",
                  f"One job at a time, with no other job of ours running, on {', '.join(names)}. Seconds for "
                  "each MiB: wall clock, and CPU time summed over all threads, which other load changes less.", "",
                  "| | compress | compress, CPU | decompress | decompress, CPU | peak memory |",
                  "|---|---:|---:|---:|---:|---:|"]
        for s in SETTINGS:
            have = [r for r in timed if r["setting"] == s]
            if have:
                mib = sum(r["input"] for r in have) / 2 ** 20
                per = lambda k: f"{sum(r[k] for r in have) / mib:,.1f}"
                lines.append(f"| {s} | {per('compress_s')} | {per('compress_cpu')} | {per('decompress_s')} "
                             f"| {per('decompress_cpu')} | {max(r['peak_mb'] for r in have):,} MB |")
    mismatch = [r["name"] for r in rows if r["ours"] != r["ours_bench"]]
    lines += ["", f"Datasets where ours differs from `results.json`: {', '.join(mismatch) or 'none'}.", ""]
    (RESULTS / "OPPONENTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("tool", nargs="?", choices=list(TOOLS))
    p.add_argument("names", nargs="*")
    p.add_argument("-j", type=int, default=1)
    p.add_argument("--real", action="store_true", help="only the real-world datasets")
    p.add_argument("--timing", action="store_true", help="one job at a time, kept apart for the time table")
    p.add_argument("--setting", help="only this setting of the tool, such as 'paq8px -9L'")
    p.add_argument("--variant", choices=["raw", "layout"], help="only this input")
    a = p.parse_args()
    if a.command == "report":
        return report()
    names = a.names or [n for n in DATASETS if n not in SYNTHETIC] + [n for n in DATASETS if n in SYNTHETIC]
    if a.real:
        names = [n for n in names if n not in SYNTHETIC]
    # Timing runs one job at a time, so that the jobs don't slow each other.
    base, workers = (TIMING, 1) if a.timing else (RUNS, a.j)
    with ThreadPoolExecutor(workers) as pool:
        todo = [j for j in jobs_for(a.tool, names) if a.setting in (None, j[0]) and a.variant in (None, j[1])]
        for f in [pool.submit(job, base, *j) for j in todo]:
            f.result()


if __name__ == "__main__":
    main()
