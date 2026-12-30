"""Writes every number and table of the two papers from the files that hold the results, so that none is typed by hand.

    python3 papers/figures.py           # writes papers/generated/
    python3 papers/figures.py --check   # exits with 1 if that would change anything, or if a paper uses what isn't there

Run it before every push to main: papers/README.md says what else to look at.
"""

import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "generated"
RESULTS = ROOT / "prototype" / "results"
sys.path.insert(0, str(ROOT / "prototype"))
sys.dont_write_bytecode = True
import wide  # noqa: E402  the groups of files, and which datasets are the old ones

PAPERS = {"proofs": HERE / "proofs" / "paper.tex", "compression": HERE / "compression" / "paper.tex"}
CARRIERS = ("kodim04.png", "taxi.parquet")      # the two new files that carry our total against paq8px
NAMES = {"fast": "This engine", "paq8px -9L": "paq8px v218", "bsc -e2 -r -s": "bsc -e2 -r -s", "bsc -e2": "bsc -e2", "xz -9e": "xz -9e", "brotli -q 11": "brotli -q 11",
         "bzip2 -9": "bzip2 -9", "zstd -19": "zstd -19"}


def pct(a: float, b: float, digits: int = 1) -> str:
    return f"${100 * (a / b - 1):+.{digits}f}$\\%"


def less(a: float, b: float, digits: int = 0) -> str:
    """How much smaller a is than b, for a sentence that says so. If that is no longer true, the sentence has to change."""
    assert a < b, "the papers say that ours is smaller here"
    return f"{100 * (1 - a / b):.{digits}f}\\%"


def more(a: float, b: float) -> str:
    """How much larger a is than b, for a sentence that says so. If that is no longer true, the sentence has to change."""
    assert a > b, "the papers say that ours is larger here"
    return f"{100 * (a / b - 1):.1f}\\%"


def num(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def safe(s: str) -> str:
    return re.sub(r"([&%#_])", r"\\\1", s)


def table(spec: str, head: list[str], rows: list[list[str]], rule_before_last: bool = False) -> str:
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\hline", " & ".join(head) + r" \\", "\\hline"]
    for i, r in enumerate(rows):
        if rule_before_last and i == len(rows) - 1:
            lines.append("\\hline")
        lines.append(" & ".join(r) + r" \\")
    return "\n".join([*lines, "\\hline", "\\end{tabular}", ""])


def files_and_speed(m: dict, t: dict) -> None:
    r = json.loads((RESULTS / "wide.json").read_text())
    kinds = {f[0]: f[1] for f in wide.FILES}
    new = [n for n in wide.names() if all(isinstance(r[k].get(n), int) for k in wide.TOOLS)]
    paq = r["paq8px -9L"]
    both = [n for n in new if n in paq]
    opp = {o["name"]: min(o["opponents"].values()) for o in json.loads((RESULTS / "opponents.json").read_text())["rows"]}
    old = [n for n in wide.old_names() if n in opp]
    ours = r["fast"]
    size = lambda ns: sum(wide.place(n).stat().st_size for n in ns)
    total = lambda k, ns: sum(r[k][n] for n in ns)
    most = [n for n in both if n not in CARRIERS]
    m |= {"WideFiles": len(new), "WideBoth": len(both), "WideRaw": f"{size(new) / 1e6:.0f}", "WideOurs": num(total("fast", new)), "WidePaq": num(sum(paq[n] for n in both)),
          "WideUnderPaq": less(sum(ours[n] for n in both), sum(paq[n] for n in both), 1), "WideOverPaqWithout": more(sum(ours[n] for n in most), sum(paq[n] for n in most)),
          "WideMedian": f"{100 * (statistics.median(ours[n] / paq[n] for n in both) - 1):.0f}\\%", "WideLarger": sum(ours[n] > paq[n] for n in both),
          "WideLessBsc": less(total("fast", new), total("bsc -e2 -r -s", new)), "WideLessZstd": less(total("fast", new), total("zstd -19", new)),
          "OldFiles": len(old), "OldRaw": f"{size(old) / 1e6:.0f}", "OldOurs": num(total("fast", old)), "OldLessPaq": less(total("fast", old), sum(opp[n] for n in old)),
          "OldLessBsc": less(total("fast", old), total("bsc -e2 -r -s", old))}
    rows = []
    for k in sorted([*wide.TOOLS, "paq8px -9L"], key=lambda k: sum(r[k].get(n, 0) for n in new)):
        a = sum(paq[n] for n in both) if k.startswith("paq") else total(k, new)
        b = sum(opp[n] for n in old) if k.startswith("paq") else total(k, old)
        mine = sum(ours[n] for n in both) if k.startswith("paq") else total("fast", new)
        rows.append([NAMES[k] + ("$^a$" if k.startswith("paq") else ""), num(a), "" if k == "fast" else pct(mine, a), num(b), "" if k == "fast" else pct(total("fast", old), b)])
    t["totals"] = table("lrrrr", ["", "New, bytes", "Ours", "Tuned on, bytes", "Ours"], rows)

    rivals = [k for k in wide.TOOLS if k != "fast"]
    rows = []
    for g in wide.GROUPS:
        ns = [n for n in new if wide.group(kinds[n]) == g]
        rows.append([safe(g), str(len(ns)), pct(total("fast", ns), sum(min(r[k][n] for k in rivals) for n in ns)), pct(sum(ours[n] for n in ns if n in paq), sum(paq[n] for n in ns if n in paq))])
    t["kinds"] = table("lrrr", ["Kind", "Files", f"Best fast one of {len(rivals)}", "paq8px"], rows)

    race = {k: v["mbs"] for k, v in r["race"]["tools"].items()}
    s = r["speed"]
    fmt = lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}"
    rows = [[safe(k), str(s["kinds"][k]["files"]), f"{100 * s['kinds'][k]['size'] / s['kinds'][k]['input']:.0f}\\%", *map(fmt, s["kinds"][k]["one"] + s["kinds"][k]["many"])] for k in [*wide.SPEED_KINDS, "All"]]
    t["speed"] = table("lrrrrrr", ["Kind", "Files", "Size", "Pack, 1", "Restore, 1", f"Pack, {s['threads']}", f"Restore, {s['threads']}"], rows, True)
    m |= {"SpeedPackMany": fmt(s["kinds"]["All"]["many"][0]), "SpeedRestoreMany": fmt(s["kinds"]["All"]["many"][1]), "SpeedPackOne": fmt(s["kinds"]["All"]["one"][0]),
          "SpeedRestoreOne": fmt(s["kinds"]["All"]["one"][1]), "SpeedThreads": s["threads"],
          "RacePack": f"{race['fast'][0]:.0f}", "RaceRestore": f"{race['fast'][1]:.0f}", "RaceBscPack": f"{race['bsc -e2 -r -s'][0] / race['fast'][0]:.1f}",
          "RaceBscRestore": f"{race['bsc -e2 -r -s'][1] / race['fast'][1]:.1f}", "RaceZstdRestore": f"{race['zstd -19'][1] / race['fast'][1]:.0f}",
          "SpeedVsPaq": num(round(s["kinds"]["All"]["one"][0] / wide.SPEED_PAQ, -2).__int__())}


def whole_files(m: dict, t: dict) -> None:
    """From the table in FINDINGS.md, which is where these are kept."""
    text = (ROOT / "prototype" / "FINDINGS.md").read_text()
    part = text[text.index("### Whole files, not slices"):]
    rows, sums = [], [0, 0, 0]
    for line in part.splitlines():
        c = [x.strip(" *") for x in line.split("|")[1:-1]]
        if len(c) == 7 and re.fullmatch(r"[\d,]+", c[3]):
            v = [int(x.replace(",", "")) for x in c[3:6]]
            if c[0] == "All":
                assert sums == v, ("the table in FINDINGS.md doesn't add up", sums, v)
                m |= {"WholeFiles": len(rows), "WholeOverPaq": more(v[0], v[2]), "WholeLessBsc": less(v[0], v[1]), "WholeRaw": c[2]}
                rows.append(["All", "", c[2], num(v[0]), pct(v[0], v[1]), pct(v[0], v[2])])
                break
            sums = [a + b for a, b in zip(sums, v)]
            rows.append([safe(c[0]), safe(c[1]), c[2], num(v[0]), pct(v[0], v[1]), pct(v[0], v[2])])
    t["whole"] = table("llrrrr", ["File", "What it is", "MB", "Ours, bytes", "bsc", "paq8px -8"], rows, True)


def video(m: dict, t: dict) -> None:
    """From the report of video.py, which has compared every frame."""
    part = (RESULTS / "VIDEO.md").read_text().split("Clips that it may be tuned on")[0]
    rows, wins = [], 0
    for line in part.splitlines():
        c = [x.strip(" *") for x in line.split("|")[1:-1]]
        if len(c) == 12 and re.fullmatch(r"\d+", c[2]):
            cell = [x.replace("%", r"\%").replace("–", "--") for x in c]
            form = re.search(r"(\d+p|4K)(.*)", c[1])
            shape = safe(form[1] + form[2].replace(" camera master", "")) if form else ""
            against = "$" + c[9].replace("%", r"$\%")
            if c[0] == "All":
                m |= {"VideoClips": len(rows), "VideoWins": wins, "VideoLess": c[9].strip("-").replace("%", r"\%"), "VideoRaw": f"{int(c[2]) / 1000:.0f}"}
                rows.append(["All", "", c[2], *cell[3:9], against, ""])
                break
            wins += c[9].startswith("-")
            rows.append([safe(c[0]), shape, c[2], *cell[3:9], against, f"{c[11]} / {c[10]}"])
    t["video"] = table("llrrrrrrrrr", ["Clip", "Format", "MB", "Ours", "FFV1", "H.264", "H.265", "VP9", "AV1", "To best", "Frames/s"], rows, True)


def faults(m: dict, t: dict) -> None:
    with open(HERE / "faults.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"loss": "Data lost on the same machine", "loss elsewhere": "Data lost on another machine", "memory limit": "Restoring takes more memory than promised", "memory safety": "Reads or writes outside of the data",
             "wrong output": "Damaged data gives bytes left from other data", "crash": "Crash", "arithmetic": "Overflow", "undefined behavior": "Undefined behavior without effect here", "size": "Larger files than need be", "time": "Minutes instead of seconds"}
    n = Counter((r["class"], r["trigger"]) for r in rows)
    assert {r["class"] for r in rows} == set(names) and {r["trigger"] for r in rows} == {"ordinary", "crafted"}
    out = [[names[c], *(str(n[c, k] or "--") for k in ("ordinary", "crafted")), str(n[c, "ordinary"] + n[c, "crafted"])] for c in names]
    by = Counter(r["trigger"] for r in rows)
    t["faults"] = table("lrrr", ["What the fault does", "Ordinary data", "Crafted data", "All"], out + [["All", str(by["ordinary"]), str(by["crafted"]), str(len(rows))]], True)
    m |= {"Faults": len(rows), "FaultsOrdinary": by["ordinary"], "FaultsCrafted": by["crafted"], "FaultsPython": sum(r["part"].startswith("Python") for r in rows),
          "FaultsPublished": sum(r["published"] == "yes" for r in rows), "FaultsLoss": sum(r["class"] in ("loss", "loss elsewhere") and r["trigger"] == "ordinary" for r in rows),
          "FaultsLossHere": sum(r["class"] == "loss" for r in rows), "FaultsLossHerePublished": sum(r["class"] == "loss" and r["published"] == "yes" and r["trigger"] == "ordinary" for r in rows),
          "FaultsMemory": sum(r["class"] == "memory limit" for r in rows)}


def span(text: str) -> set[int]:
    """'0 to 5, 7 to 9, 11' as a set."""
    out: set[int] = set()
    for a, b in re.findall(r"(\d+)(?: to (\d+))?", text):
        out |= set(range(int(a), int(b or a) + 1))
    return out


def port(m: dict) -> None:
    """How far the port is, from its README and its files."""
    text = (ROOT / "engine" / "README.md").read_text()
    paths = re.findall(r"^\| (\d+), [A-Z]+ \|.*\| ([^|]+) \|$", text, re.M)
    assert [int(p) for p, _ in paths] == list(range(len(paths))), "the table of paths in engine/README.md"
    said = re.search(r"packs so far by paths ([\d to,and]+)", text)
    assert said, "engine/README.md doesn't say 'packs so far by paths ...'"
    packs = span(said[1])
    lines = {"src": 0, "specs": 0, "proofs": 0}
    crates = 0
    for d in sorted((ROOT / "engine").iterdir()):
        if d.name.endswith("_trial") or not (d / "BUILD.bazel").exists():
            continue
        crates += 1
        for k in lines:
            for f in (d / k).rglob("*.rt" if k == "src" else "*.antt"):
                lines[k] += sum(1 for x in f.read_text().splitlines() if x.strip())
    c = sum(1 for f in (ROOT / "prototype" / "fast").glob("*.[ch]") for x in f.read_text().splitlines() if x.strip())
    named = re.findall(r"\bPATH_[A-Z]+ = (\d+)", re.search(r"enum \{ PATH_STORE = 0.*?\};", (ROOT / "prototype" / "fast" / "fast.c").read_text(), re.S)[0])
    assert [int(x) for x in named] == list(range(len(named))), "the numbers of the paths in fast.c"
    back = [re.search(rf"From {v} (\d+) of the (\d+) come back", text) for v in ("33a82ec", "the present version")]
    assert all(back) and back[0][2] == back[1][2], "engine/README.md doesn't say 'From 33a82ec ... of the ... come back' and 'From the present version ...'"
    m |= {"PortPieces": back[0][2], "PortOld": back[0][1], "PortNew": back[1][1], "WaysC": len(named), "Ways": len(paths), "WaysProved": sum("not proved" not in w for _, w in paths), "WaysUnproved": sum("not proved" in w for _, w in paths), "WaysPacked": len(packs), "Crates": crates,
          "LinesCode": f"{lines['src'] / 1000:.0f}{{,}}000", "LinesSpecs": f"{lines['specs'] / 1000:.0f}{{,}}000", "LinesProofs": f"{lines['proofs'] / 1000:.0f}{{,}}000", "LinesC": f"{c / 1000:.0f}{{,}}000"}


def problems(m: dict, t: dict) -> list[str]:
    """What LaTeX would complain about, as far as that can be seen without it."""
    bad, keys = [], set(re.findall(r"@\w+\{([^,]+),", (HERE / "refs.bib").read_text()))
    for name, file in PAPERS.items():
        text = re.sub(r"(?<!\\)%.*", "", file.read_text())
        body = re.sub(r"\\verb\|[^|]*\|", "", text)
        bad += [f"{name}: \\{x} isn't defined" for x in sorted(set(re.findall(r"\\((?:Wide|Old|Speed|Whole|Video|Fault|Way|Crate|Line)[A-Za-z]*)", body))) if x not in m]
        bad += [f"{name}: no table {x}" for x in re.findall(r"\\input\{\.\./generated/(\w+)\}", body) if x not in t and x != "numbers"]
        bad += [f"{name}: {x} isn't in refs.bib" for c in re.findall(r"\\cite\{([^}]+)\}", body) for x in c.split(",") if x.strip() not in keys]
        labels = re.findall(r"\\label\{([^}]+)\}", body)
        bad += [f"{name}: no label {x}" for x in re.findall(r"\\ref\{([^}]+)\}", body) if x not in labels]
        open_ = []
        for how, env in re.findall(r"\\(begin|end)\{(\w+\*?)\}", body):
            if how == "begin":
                open_.append(env)
            elif not open_ or open_.pop() != env:
                bad.append(f"{name}: \\end{{{env}}} without its beginning")
        bad += [f"{name}: {e} isn't ended" for e in open_]
        braces = re.sub(r"\\[{}]", "", body)
        if braces.count("{") != braces.count("}"):
            bad.append(f"{name}: {braces.count('{')} braces are opened and {braces.count('}')} closed")
        if re.search(r"\bmodel(s|ed|ing)?\b", re.sub(r"\\cite\{[^}]*\}", "", body)):
            bad.append(f"{name}: says 'model', where this project says 'predictor'")
    return bad


def main() -> None:
    m: dict = {}
    t: dict = {}
    files_and_speed(m, t)
    whole_files(m, t)
    video(m, t)
    faults(m, t)
    port(m)
    files = {"numbers": "% Written by papers/figures.py\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())}
    files |= {k: "% Written by papers/figures.py\n" + v for k, v in t.items()}
    bad = problems(m, t)
    if "--check" in sys.argv:
        bad += [f"generated/{k}.tex is out of date" for k, v in files.items() if not (OUT / f"{k}.tex").exists() or (OUT / f"{k}.tex").read_text() != v]
    else:
        OUT.mkdir(exist_ok=True)
        for k, v in files.items():
            (OUT / f"{k}.tex").write_text(v)
        print(files["numbers"])
    print("\n".join(bad) or "No problems found")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
