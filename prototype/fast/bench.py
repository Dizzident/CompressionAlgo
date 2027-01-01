"""Benchmarks the fast engine against zstd at the same speed and against the best known compressor.

    ./fast/fetch.sh
    uv run python fast/bench.py             # build, then measure and write results/FAST.md
    uv run python fast/bench.py --zstd      # also measure zstd levels 1-12 again

The fast engine is measured two ways. `bench1` codes each dataset on one thread, decodes it in the
same process and compares the bytes. `batch` codes the 25 real datasets sixteen times over on all
threads at once, decodes them and compares them: its wall-clock rate is the engine's throughput on
this machine. zstd is measured with its own benchmark on one thread, at each level from 1 to 12, and
the baseline takes the smallest output of a level that keeps 100 MB/s both ways.

Memory is the most that a process had at any time, input and output included, as the system counts it:
for each dataset on one thread, and for whole files on one thread and on all, next to other compressors.
`peak.c` starts the programs, since Python would add its own memory to that of small ones.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import datasets  # noqa: E402
from quiet import undisturbed  # noqa: E402

SLICES = HERE / "slices"
BINARY = HERE / "fast"
PEAK = HERE / "lib" / "bin" / "peak"
DOWNLOADS = ROOT / "corpus" / "downloads"
BSC = ROOT / "opponents" / "libbsc" / "out" / "bsc"
RESULTS = ROOT / "results"
ZSTD_JSON = RESULTS / "zstd_levels.json"
FLOOR = 100.0  # MB/s, both ways
others: list[float] = []        # what other programs used of the processor in each run that counts


def build():
    """With Clang, if it is there, for the predictor of the last bytes (lastbytes.c), which takes it 8% fewer cycles. It is the same program either way, and it makes the same archives."""
    clang = shutil.which("clang")
    with tempfile.TemporaryDirectory() as d:
        apart = [str(Path(d) / "lastbytes.o")] if clang else []
        if clang:
            subprocess.run([clang, "-O3", "-march=native", "-Wno-everything", "-c", str(HERE / "lastbytes.c"), "-o", *apart], check=True)
        cmd = ["cc", "-O3", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", *(["-DAPART"] if clang else []), f"-I{HERE}/lib/libsais/include",
               "-Wno-unknown-pragmas", str(HERE / "fast.c"), *apart, str(HERE / "lib/libsais/src/libsais.c"), "-o", str(BINARY),
               "-lzstd", "-lm"]
        subprocess.run(cmd, check=True)
    PEAK.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", str(HERE / "peak.c"), "-o", str(PEAK)], check=True)


def peak(cmd: list, threads: int, out: Path | None = None) -> tuple[int, float]:
    """Runs a program; its peak memory in KiB, and its seconds."""
    def run():
        with open(out or os.devnull, "wb") as f:
            return subprocess.run([str(PEAK), *map(str, cmd)], env=dict(os.environ, OMP_NUM_THREADS=str(threads)), stdout=f, stderr=subprocess.PIPE)
    p, by_others = undisturbed(run)
    others.append(by_others)
    if p.returncode:
        raise RuntimeError(f"{cmd}: exit {p.returncode}: {p.stderr[-300:]!r}")
    kib, seconds = re.findall(rb"peak (\d+) KiB ([\d.]+) s", p.stderr)[-1]
    return int(kib), float(seconds)


def memory(path: Path, threads: int, tool: str = "fast") -> dict:
    """Peak memory in MiB for packing and for restoring a file, which has to come back as it was."""
    with tempfile.TemporaryDirectory(dir=SLICES) as d:
        o, b = Path(d) / "o", Path(d) / "b"
        pack, back = {
            "fast": (([BINARY, "c", path, o], None), ([BINARY, "d", o, b], None)),
            "zstd -19": ((["zstd", "-q", "-f", "-19", f"-T{threads}", path, "-o", o], None), (["zstd", "-q", "-f", "-d", o, "-o", b], None)),
            "xz -9e": ((["xz", "-9e", f"-T{threads}", "-k", "-c", path], o), (["xz", "-d", f"-T{threads}", "-c", o], b)),
            "bsc -e2": (([BSC, "e", path, o, "-e2"], None), ([BSC, "d", o, b], None)),
        }[tool]
        c, d_ = peak(pack[0], threads, pack[1]), peak(back[0], threads, back[1])
        if b.read_bytes() != path.read_bytes():
            raise RuntimeError(f"{tool}: {path.name} came back wrong")
        return {"input": path.stat().st_size, "size": o.stat().st_size, "compress_mib": round(c[0] / 1024, 1), "decompress_mib": round(d_[0] / 1024, 1),
                "compress_s": round(c[1], 3), "decompress_s": round(d_[1], 3)}


def whole_files() -> list[Path]:
    """The files that the slices were cut from, as they are."""
    to = SLICES / "whole"
    to.mkdir(parents=True, exist_ok=True)
    for z in [*sorted(DOWNLOADS.glob("silesia-*.zip")), DOWNLOADS / "jena_climate.csv.zip"]:
        if z.exists():
            with zipfile.ZipFile(z) as f:
                member = max(f.infolist(), key=lambda m: m.file_size)
                name = z.name.removeprefix("silesia-").removesuffix(".zip")
                if not (to / name).exists() or (to / name).stat().st_size != member.file_size:
                    (to / name).write_bytes(f.read(member))
    return sorted(to.iterdir(), key=lambda p: -p.stat().st_size)


def memory_report(real: list[str], mem: dict, threads: int) -> list[str]:
    each, whole = mem["datasets"], mem["whole"]
    c, d = sorted(v["compress_mib"] for v in each.values()), sorted(v["decompress_mib"] for v in each.values())
    md = ["## Memory", "", "The most that a process had at any time, in MiB, with the input and the output, which are both held in memory as a whole.", "",
          f"On the {len(each)} datasets of up to 1 MiB, on one thread: **{c[0]:.0f} to {c[-1]:.0f} MiB to compress**, {c[len(c) // 2]:.0f} for the middle one, and "
          f"**{d[0]:.0f} to {d[-1]:.0f} to decompress**, {d[len(d) // 2]:.0f} for the middle one. The table above has each.", "",
          f"On whole files, on one thread and on {threads}:", "",
          f"| File | Size, MiB | compress, 1 thread | compress, {threads} threads | decompress, 1 thread | decompress, {threads} threads |", "|---|---:|---:|---:|---:|---:|"]
    for n, v in whole.items():
        a, b = v["fast, 1"], v[f"fast, {threads}"]
        md.append(f"| {n} | {a['input'] / 2**20:.1f} | {a['compress_mib']:,.0f} | {b['compress_mib']:,.0f} | {a['decompress_mib']:,.0f} | {b['decompress_mib']:,.0f} |")
    md += ["", f"Next to other compressors, on the largest of these ({next(iter(whole))}):", "", "| | Threads | Output | compress | decompress |", "|---|---:|---:|---:|---:|"]
    for k, v in next(iter(whole.values())).items():
        tool, t = k.rsplit(", ", 1)
        md.append(f"| {tool} | {t} | {v['size']:,} | {v['compress_mib']:,.0f} | {v['decompress_mib']:,.0f} |")
    return md


def write_slices() -> list[str]:
    SLICES.mkdir(exist_ok=True)
    names = list(datasets.DATASETS)
    for name in names:
        path = SLICES / f"{name}.bin"
        data = datasets.load(name)
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    return names


def zstd_levels(names: list[str]) -> dict:
    out = {}
    for name in names:
        txt = subprocess.run(["zstd", "-b1", "-e12", "-i1", str(SLICES / f"{name}.bin")], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True).stdout
        rows, last = {}, None
        for line in txt.replace("\r", "\n").splitlines():
            m = re.search(r"->\s+(\d+) \(x[\d.]+\),\s+([\d.]+) MB/s, +([\d.]+) MB/s", line)
            if m:
                last = [float(x) for x in m.groups()]
            m2 = re.match(r"\s*(\d+)#", line)
            if m2 and last:
                rows[m2.group(1)] = last
                last = None
        out[name] = rows
    return out


def parse(lines: str) -> dict:
    rows = {}
    for line in lines.splitlines():
        p = line.split()
        if len(p) >= 8 and p[0].endswith(".bin"):
            rows[p[0][:-4]] = {"input": int(p[1]), "size": int(p[2]), "compress_mbs": float(p[3]),
                               "decompress_mbs": float(p[5]), "verified": p[7] == "ok", "path": " ".join(p[8:])}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zstd", action="store_true", help="measure zstd again")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--runs", type=int, default=3,
                    help="batch runs; the fastest of each direction counts, since other load only slows them")
    args = ap.parse_args()
    if not args.no_build:
        build()
    names = write_slices()
    real = [n for n in names if n not in datasets.SYNTHETIC]
    if args.zstd or not ZSTD_JSON.exists():
        ZSTD_JSON.write_text(json.dumps(zstd_levels(real), indent=1) + "\n")
    zstd = json.loads(ZSTD_JSON.read_text())
    opp = {r["name"]: r for r in json.loads((RESULTS / "opponents.json").read_text())["rows"]}

    env = dict(os.environ, OMP_WAIT_POLICY="passive")
    one = subprocess.run([str(BINARY), "bench1", *[str(SLICES / f"{n}.bin") for n in names]], env=env,
                         stdout=subprocess.PIPE, text=True)
    rows = parse(one.stdout)
    files = [str(SLICES / f"{n}.bin") for n in real] * 16
    through = {"threads": args.threads, "runs": args.runs, "compress_mbs": 0.0, "decompress_mbs": 0.0,
               "verified": True}
    for _ in range(args.runs):
        done, by_others = undisturbed(lambda: subprocess.run([str(BINARY), "batch", str(args.threads), *files], env=env, stdout=subprocess.PIPE, text=True))
        others.append(by_others)
        batch = done.stdout.strip().splitlines()[-1]
        m = re.search(r"compress ([\d.]+) MB/s, decompress ([\d.]+) MB/s, (.*)", batch)
        through["compress_mbs"] = max(through["compress_mbs"], float(m.group(1)))
        through["decompress_mbs"] = max(through["decompress_mbs"], float(m.group(2)))
        through["verified"] &= m.group(3) == "all ok"

    mem = {"datasets": {n: memory(SLICES / f"{n}.bin", 1) for n in real}, "whole": {}}
    for i, path in enumerate(whole_files()):
        jobs = [("fast", 1), ("fast", args.threads)] + ([(t, k) for t in ("zstd -19", "xz -9e", "bsc -e2") for k in (1, args.threads)] if not i else [])
        mem["whole"][path.name] = {f"{t}, {k}": memory(path, k, t) for t, k in jobs}

    table, tot = [], {"fast": 0, "zstd": 0, "best": 0, "ours": 0}
    for n in real:
        r, o = rows[n], opp[n]
        fit = [v for v in zstd[n].values() if v[1] >= FLOOR and v[2] >= FLOOR]
        z = int(min(v[0] for v in fit)) if fit else None
        best = min(o["opponents"].values())
        tot["fast"] += r["size"]
        tot["zstd"] += z or 0
        tot["best"] += best
        tot["ours"] += o["ours"]
        table.append((n, r, z, best, o["ours"]))
    failed = [n for n in names if not rows.get(n, {}).get("verified")]
    (RESULTS / "fast.json").write_text(json.dumps({"rows": rows, "throughput": through, "memory": mem, "failed": failed},
                                                  indent=1) + "\n")

    pct = lambda a, b: f"{100 * (a / b - 1):+.1f}%"
    md = ["# The fast engine", "",
          "Generated by `fast/bench.py`. `fast` is [fast/fast.c](../fast/fast.c); zstd@100 is zstd at the level",
          f"that gives the smallest output while keeping {FLOOR:.0f} MB/s both ways on one thread; best known is",
          "paq8px ([OPPONENTS.md](OPPONENTS.md)); ours is the Python engine.", "",
          f"Failed round trips: {', '.join(failed) or 'none'}.", "",
          f"Throughput, all {len(real)} real datasets sixteen times over on {through['threads']} threads, the fastest "
          f"of {through['runs']} runs: "
          f"compress {through['compress_mbs']:.1f} MB/s, decompress {through['decompress_mbs']:.1f} MB/s"
          f"{'' if through['verified'] else ', SOME ROUND TRIPS FAILED'}. "
          f"Other programs used {statistics.median(others):.0f}% of the processor meanwhile in the median run.", "",
          "| Dataset | fast | path | zstd@100 | best known | ours | fast vs zstd@100 | fast vs best | "
          "compress MB/s, 1 thread | decompress MB/s, 1 thread | compress, MiB of memory | decompress, MiB |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r, z, best, ours in table:
        md.append(f"| {n} | {r['size']:,} | {r['path']} | {z:,} | {best:,} | {ours:,} | {pct(r['size'], z)} | "
                  f"{pct(r['size'], best)} | {r['compress_mbs']:.0f} | {r['decompress_mbs']:.0f} | "
                  f"{mem['datasets'][n]['compress_mib']:.0f} | {mem['datasets'][n]['decompress_mib']:.0f} |")
    md.append(f"| **total** | **{tot['fast']:,}** | | {tot['zstd']:,} | {tot['best']:,} | {tot['ours']:,} | "
              f"**{pct(tot['fast'], tot['zstd'])}** | **{pct(tot['fast'], tot['best'])}** | | | | |")
    if mem["whole"]:
        md += [""] + memory_report(real, mem, args.threads)
    (RESULTS / "FAST.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
