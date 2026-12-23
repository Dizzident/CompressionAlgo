"""Benchmarks the fast engine against zstd at the same speed and against the best known compressor.

    ./fast/fetch.sh
    uv run python fast/bench.py             # build, then measure and write results/FAST.md
    uv run python fast/bench.py --zstd      # also measure zstd levels 1-12 again

The fast engine is measured two ways. `bench1` codes each dataset on one thread, decodes it in the
same process and compares the bytes. `batch` codes the 25 real datasets sixteen times over on all
threads at once, decodes them and compares them: its wall-clock rate is the engine's throughput on
this machine. zstd is measured with its own benchmark on one thread, at each level from 1 to 12, and
the baseline takes the smallest output of a level that keeps 100 MB/s both ways.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import datasets  # noqa: E402

SLICES = HERE / "slices"
BINARY = HERE / "fast"
RESULTS = ROOT / "results"
ZSTD_JSON = RESULTS / "zstd_levels.json"
FLOOR = 100.0  # MB/s, both ways
load = os.getloadavg()[0]


def build():
    cmd = ["cc", "-O3", "-march=native", "-fopenmp", "-DLIBSAIS_OPENMP", f"-I{HERE}/lib/libsais/include",
           "-Wno-unknown-pragmas", str(HERE / "fast.c"), str(HERE / "lib/libsais/src/libsais.c"), "-o", str(BINARY),
           "-lzstd", "-lm"]
    subprocess.run(cmd, check=True)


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
        batch = subprocess.run([str(BINARY), "batch", str(args.threads), *files], env=env, stdout=subprocess.PIPE,
                               text=True).stdout.strip().splitlines()[-1]
        m = re.search(r"compress ([\d.]+) MB/s, decompress ([\d.]+) MB/s, (.*)", batch)
        through["compress_mbs"] = max(through["compress_mbs"], float(m.group(1)))
        through["decompress_mbs"] = max(through["decompress_mbs"], float(m.group(2)))
        through["verified"] &= m.group(3) == "all ok"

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
    (RESULTS / "fast.json").write_text(json.dumps({"rows": rows, "throughput": through, "failed": failed},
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
          f"Other programs were running too: the machine's load was {load:.0f} before the benchmark began.", "",
          "| Dataset | fast | path | zstd@100 | best known | ours | fast vs zstd@100 | fast vs best | "
          "compress MB/s, 1 thread | decompress MB/s, 1 thread |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r, z, best, ours in table:
        md.append(f"| {n} | {r['size']:,} | {r['path']} | {z:,} | {best:,} | {ours:,} | {pct(r['size'], z)} | "
                  f"{pct(r['size'], best)} | {r['compress_mbs']:.0f} | {r['decompress_mbs']:.0f} |")
    md.append(f"| **total** | **{tot['fast']:,}** | | {tot['zstd']:,} | {tot['best']:,} | {tot['ours']:,} | "
              f"**{pct(tot['fast'], tot['zstd'])}** | **{pct(tot['fast'], tot['best'])}** | | |")
    (RESULTS / "FAST.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
